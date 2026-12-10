"""RTX 4090 spike & benchmark for Tencent WeMM-Embedding-Omni (0.9B / 3B).

Verifies all three omnimodal embedding paths (text, audio, silent video) into
the shared 512d Matryoshka L2-normalized float32 vector space, measures VRAM
and clip throughput, and prints cosine similarity matrices on synthesized
acoustic and silent visual fixtures.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import torch

from foleymatch.config import AppConfig, MODEL_VARIANTS
from foleymatch.embedder import WeMMEmbedder


def _synthesize_footsteps(sr: int = 96000, duration_s: float = 4.0) -> np.ndarray:
    """Rhythmic percussive broadband footsteps/impacts (stereo)."""
    rng = np.random.default_rng(42)
    n = int(sr * duration_s)
    mono = np.zeros(n, dtype=np.float32)
    t_step = np.arange(int(0.08 * sr), dtype=np.float32) / sr
    env = np.exp(-t_step / 0.014)
    # 7 crisp rhythmic impacts spaced ~0.5s apart
    for idx in range(7):
        onset = int((0.25 + idx * 0.52) * sr)
        if onset + len(env) >= n:
            break
        burst = rng.standard_normal(len(env)).astype(np.float32)
        thump = np.sin(2.0 * math.pi * 115.0 * t_step).astype(np.float32)
        hit = (0.75 * burst + 0.45 * thump) * env
        mono[onset : onset + len(env)] += hit
    peak = np.max(np.abs(mono)) + 1e-8
    mono = 0.85 * mono / peak
    return np.stack([mono, mono * 0.95], axis=1)


def _synthesize_rain(sr: int = 48000, duration_s: float = 4.0) -> np.ndarray:
    """Continuous filtered steady noise resembling rainfall (stereo)."""
    rng = np.random.default_rng(7)
    n = int(sr * duration_s)
    # Simple pink-ish spectrum via FFT 1/sqrt(f) shaping
    white = rng.standard_normal((n, 2)).astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    scale = np.ones_like(freqs, dtype=np.float32)
    nonzero = freqs > 80.0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero] / 400.0)
    scale[freqs < 80.0] = 0.1
    shaped = np.fft.irfft(np.fft.rfft(white, axis=0) * scale[:, None], n=n, axis=0).astype(np.float32)
    # Add light droplet clicks
    for _ in range(180):
        pos = int(rng.integers(0, n - 400))
        ch = int(rng.integers(0, 2))
        t = np.arange(400, dtype=np.float32) / sr
        shaped[pos : pos + 400, ch] += 0.25 * np.exp(-t / 0.002) * np.sin(2 * math.pi * rng.uniform(1800, 4200) * t)
    peak = np.max(np.abs(shaped)) + 1e-8
    return (0.65 * shaped / peak).astype(np.float32)


def _synthesize_chord(sr: int = 48000, duration_s: float = 4.0) -> np.ndarray:
    """Sustained harmonic C-major musical chord (mono)."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    chord = (
        0.40 * np.sin(2.0 * math.pi * 261.63 * t)
        + 0.30 * np.sin(2.0 * math.pi * 329.63 * t)
        + 0.25 * np.sin(2.0 * math.pi * 392.00 * t)
        + 0.20 * np.sin(2.0 * math.pi * 523.25 * t)
        + 0.10 * np.sin(2.0 * math.pi * 783.99 * t)
    ).astype(np.float32)
    attack = np.minimum(1.0, t / 0.15)
    release = np.minimum(1.0, (duration_s - t) / 0.35)
    return (0.75 * chord * attack * release).astype(np.float32)


def _synthesize_silent_rain_video(path: Path, width: int = 320, height: int = 240, fps: int = 12, duration_s: float = 4.0) -> None:
    """Generate a synthetic silent H.264 MP4 depicting falling rain in a dark storm."""
    rng = np.random.default_rng(123)
    num_frames = int(fps * duration_s)
    num_drops = 140
    drop_x = rng.integers(0, width, size=num_drops)
    drop_y = rng.integers(0, height, size=num_drops)
    drop_speed = rng.integers(14, 28, size=num_drops)

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        for fidx in range(num_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            # Dark stormy blue-grey sky gradient
            sky_grad = np.linspace(18, 52, height, dtype=np.uint8)[:, None]
            img[:, :, 0] = sky_grad // 2
            img[:, :, 1] = sky_grad
            img[:, :, 2] = np.clip(sky_grad.astype(np.int32) + 35, 0, 255).astype(np.uint8)

            # Occasional lightning flash frame
            if fidx in (18, 19):
                img = np.clip(img.astype(np.int32) + 120, 0, 255).astype(np.uint8)

            # Falling diagonal rain streaks
            for i in range(num_drops):
                y0 = int((drop_y[i] + fidx * drop_speed[i]) % height)
                x0 = int((drop_x[i] - fidx * 3) % width)
                for dy in range(10):
                    yy = (y0 + dy) % height
                    xx = (x0 - dy // 3) % width
                    img[yy, xx] = (185, 210, 235)

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)


def run_variant_spike(variant: str, work_dir: Path, audio_paths: dict[str, Path], video_path: Path) -> dict:
    print(f"\n=== Spike: WeMM-Embedding-Omni ({variant} -> {MODEL_VARIANTS[variant]}) ===")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    config = AppConfig(model_variant=variant, embedding_dim=512, device="cuda")
    embedder = WeMMEmbedder(config, lazy=True)

    t0 = time.perf_counter()
    embedder.load()
    load_s = time.perf_counter() - t0
    status = embedder.status()
    print(f"Loaded in {load_s:.2f}s | GPU: {status['gpu_name']} | VRAM alloc: {status['vram_allocated_mb']} MB")

    # 1. Text embeddings
    text_queries = [
        "sharp percussive footsteps knocking impacts",
        "heavy continuous rain falling outdoors",
        "sustained harmonic musical piano chord",
    ]
    t_txt0 = time.perf_counter()
    text_vecs = embedder.embed_text(text_queries)
    txt_s = time.perf_counter() - t_txt0
    assert text_vecs.shape == (len(text_queries), 512), f"Bad text shape: {text_vecs.shape}"
    assert text_vecs.dtype == np.float32
    txt_norms = np.linalg.norm(text_vecs, axis=1)
    assert np.allclose(txt_norms, 1.0, atol=1e-4), f"Text norms not unit: {txt_norms}"

    # 2. Audio embeddings (file + samples + sliced region from >30s file)
    audio_names = ["footsteps", "rain", "chord"]
    audio_vecs = []
    for name in audio_names:
        v = embedder.embed_audio_file(audio_paths[name])
        assert v.shape == (512,) and v.dtype == np.float32
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4
        audio_vecs.append(v)
    audio_mat = np.stack(audio_vecs, axis=0)

    # Verify embed_audio_samples consistency with embed_audio_file
    raw_rain, rain_sr = sf.read(str(audio_paths["rain"]), dtype="float32")
    rain_from_samples = embedder.embed_audio_samples(raw_rain, rain_sr)
    sample_vs_file_cos = float(rain_from_samples @ audio_mat[1])
    assert sample_vs_file_cos > 0.999, f"Sample vs file mismatch: {sample_vs_file_cos}"

    # Verify sub-region slicing on 35s audio file stays <=25s cleanly
    sliced_vec = embedder.embed_audio_file(audio_paths["long35s"], start_ms=5000, end_ms=25000)
    assert sliced_vec.shape == (512,) and abs(float(np.linalg.norm(sliced_vec)) - 1.0) < 1e-4

    # 3. Silent video embeddings (full + sub-range)
    t_vid0 = time.perf_counter()
    video_full = embedder.embed_video_file(video_path, use_audio=False)
    vid_s = time.perf_counter() - t_vid0
    assert video_full.shape == (512,) and video_full.dtype == np.float32
    assert abs(float(np.linalg.norm(video_full)) - 1.0) < 1e-4

    video_slice = embedder.embed_video_file(video_path, start_s=0.5, end_s=2.5, use_audio=False)
    assert video_slice.shape == (512,) and abs(float(np.linalg.norm(video_slice)) - 1.0) < 1e-4
    vid_full_vs_slice = float(video_full @ video_slice)

    # 4. Audio throughput benchmark (10 clips after warmup)
    bench_clips = [raw_rain for _ in range(10)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_bench0 = time.perf_counter()
    for clip in bench_clips:
        _ = embedder.embed_audio_samples(clip, rain_sr)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    bench_s = time.perf_counter() - t_bench0
    clips_per_sec = len(bench_clips) / bench_s

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else None
    )

    # Cosine similarity matrices
    text_audio_sim = (text_vecs @ audio_mat.T).tolist()
    video_audio_sim = (video_full @ audio_mat.T).tolist()
    video_text_sim = (video_full @ text_vecs.T).tolist()

    print(f"Peak VRAM: {peak_vram_mb} MB | Text(3): {txt_s:.2f}s | Video(4s silent): {vid_s:.2f}s")
    print(f"Audio throughput: {clips_per_sec:.2f} clips/s ({bench_s / len(bench_clips) * 1000:.1f} ms/clip)")
    print(f"Samples-vs-file cosine: {sample_vs_file_cos:.6f} | Video full-vs-slice cosine: {vid_full_vs_slice:.4f}")
    print("\nText -> Audio cosine similarity (rows=queries, cols=[footsteps, rain, chord]):")
    for q, row in zip(text_queries, text_audio_sim):
        print(f"  {q[:42]:<42} -> [{', '.join(f'{x:+.4f}' for x in row)}]")
    print("Silent Rain Video -> Audio [footsteps, rain, chord]:", [round(x, 4) for x in video_audio_sim])
    print("Silent Rain Video -> Text  [footsteps, rain, chord]:", [round(x, 4) for x in video_text_sim])

    embedder.unload()

    return {
        "variant": variant,
        "model_id": MODEL_VARIANTS[variant],
        "load_s": round(load_s, 2),
        "peak_vram_mb": peak_vram_mb,
        "audio_clips_per_sec": round(clips_per_sec, 2),
        "audio_ms_per_clip": round(bench_s / len(bench_clips) * 1000.0, 1),
        "video_encode_s": round(vid_s, 2),
        "sample_vs_file_cos": round(sample_vs_file_cos, 6),
        "video_full_vs_slice_cos": round(vid_full_vs_slice, 4),
        "text_audio_sim": [[round(x, 4) for x in row] for row in text_audio_sim],
        "video_audio_sim": [round(x, 4) for x in video_audio_sim],
        "video_text_sim": [round(x, 4) for x in video_text_sim],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Spike & benchmark WeMM-Embedding-Omni on RTX 4090.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["0.9b"],
        choices=list(MODEL_VARIANTS.keys()),
        help="Model variants to benchmark.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA runtime: {torch.version.cuda}")

    with tempfile.TemporaryDirectory(prefix="foleymatch-spike-") as tmp:
        work_dir = Path(tmp)
        audio_paths = {
            "footsteps": work_dir / "footsteps_96k.wav",
            "rain": work_dir / "rain_48k.wav",
            "chord": work_dir / "chord_48k.wav",
            "long35s": work_dir / "long_35s.wav",
        }
        sf.write(audio_paths["footsteps"], _synthesize_footsteps(96000, 4.0), 96000, subtype="PCM_24")
        sf.write(audio_paths["rain"], _synthesize_rain(48000, 4.0), 48000, subtype="PCM_24")
        sf.write(audio_paths["chord"], _synthesize_chord(48000, 4.0), 48000, subtype="PCM_24")
        sf.write(audio_paths["long35s"], _synthesize_rain(48000, 35.0), 48000, subtype="PCM_16")

        video_path = work_dir / "silent_storm.mp4"
        _synthesize_silent_rain_video(video_path)

        results = [run_variant_spike(v, work_dir, audio_paths, video_path) for v in args.variants]

    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
