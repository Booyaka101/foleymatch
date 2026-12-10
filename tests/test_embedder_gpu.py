"""GPU integration smoke tests for WeMMEmbedder and AppConfig."""

from __future__ import annotations

import math
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
import torch

from foleymatch.config import AppConfig, MODEL_VARIANTS
from foleymatch.embedder import (
    DEFAULT_TEXT_QUERY_INSTRUCTION,
    DEFAULT_VIDEO_QUERY_INSTRUCTION,
    EmbedderProtocol,
    WeMMEmbedder,
)


def test_config_defaults_and_validation(tmp_path: Path) -> None:
    cfg = AppConfig(db_path=tmp_path / "vault.duckdb")
    assert cfg.model_variant == "auto"
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 12_000_000_000:
        assert cfg.resolved_model_variant == "3b"
        assert cfg.resolved_model_id == MODEL_VARIANTS["3b"]
        assert cfg.resolved_audio_batch_size == 8
    else:
        assert cfg.resolved_model_variant == "0.9b"
        assert cfg.resolved_model_id == MODEL_VARIANTS["0.9b"]
    assert cfg.resolved_index_path == tmp_path / "vault.usearch"
    assert cfg.resolved_uploads_dir == tmp_path / "uploads"
    assert cfg.demos_dir is None
    assert cfg.embedding_dim == 512
    assert cfg.max_region_s == 25.0
    assert cfg.max_region_ms == 25000

    cfg_cpu_auto = AppConfig(
        db_path=tmp_path / "vcpu.duckdb",
        model_variant="auto",
        device="cpu",
        demos_dir=tmp_path / "demos",
    )
    assert cfg_cpu_auto.resolved_model_variant == "0.9b"
    assert cfg_cpu_auto.resolved_model_id == MODEL_VARIANTS["0.9b"]
    assert cfg_cpu_auto.resolved_audio_batch_size == 1
    assert cfg_cpu_auto.demos_dir == tmp_path / "demos"

    cfg_09b = AppConfig(db_path=tmp_path / "v09b.duckdb", model_variant="0.9b", audio_batch_size=4)
    assert cfg_09b.resolved_model_variant == "0.9b"
    assert cfg_09b.resolved_model_id == MODEL_VARIANTS["0.9b"]
    assert cfg_09b.resolved_audio_batch_size == 4

    cfg_3b = AppConfig(db_path=tmp_path / "v3b.duckdb", model_variant="3b")
    assert cfg_3b.resolved_model_variant == "3b"
    assert cfg_3b.resolved_model_id == MODEL_VARIANTS["3b"]

    with pytest.raises(ValueError):
        AppConfig(model_variant="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AppConfig(audio_batch_size=0)
    with pytest.raises(ValueError):
        AppConfig(embedding_dim=300)
    with pytest.raises(ValueError):
        AppConfig(max_region_s=31.0)


@pytest.fixture(scope="module")
def wemm_embedder() -> WeMMEmbedder:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available for WeMM GPU integration test.")
    emb = WeMMEmbedder(AppConfig(model_variant="0.9b", embedding_dim=512, device="cuda"), lazy=True)
    assert isinstance(emb, EmbedderProtocol)
    emb.load()
    yield emb
    emb.unload()


def test_gpu_omnimodal_embeddings_shared_512d_space(wemm_embedder: WeMMEmbedder, tmp_path: Path) -> None:
    # 1. Text
    texts = ["footsteps walking on gravel", "steady rain falling outside", "musical piano chord"]
    text_vecs = wemm_embedder.embed_text(texts)
    assert text_vecs.shape == (3, 512)
    assert text_vecs.dtype == np.float32
    assert np.isfinite(text_vecs).all()
    assert np.allclose(np.linalg.norm(text_vecs, axis=1), 1.0, atol=1e-4)

    # 2. Audio (96kHz/24-bit WAV + raw samples + region slice)
    sr = 96000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    tone = 0.5 * np.sin(2.0 * math.pi * 440.0 * t)
    wav_path = tmp_path / "tone_96k.wav"
    sf.write(wav_path, np.stack([tone, tone], axis=1), sr, subtype="PCM_24")

    v_file = wemm_embedder.embed_audio_file(wav_path)
    v_slice = wemm_embedder.embed_audio_file(wav_path, start_ms=500, end_ms=2500)
    v_samples = wemm_embedder.embed_audio_samples(tone, sr)

    for vec in (v_file, v_slice, v_samples):
        assert vec.shape == (512,)
        assert vec.dtype == np.float32
        assert np.isfinite(vec).all()
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    # Same signal via file vs samples should align closely
    assert float(v_file @ v_samples) > 0.99

    # 3. Silent MP4 video
    mp4_path = tmp_path / "silent_clip.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width = 160
        stream.height = 120
        stream.pix_fmt = "yuv420p"
        for i in range(25):
            frame_arr = np.full((120, 160, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    v_vid = wemm_embedder.embed_video_file(mp4_path, use_audio=False)
    v_vid_slice = wemm_embedder.embed_video_file(mp4_path, start_s=0.5, end_s=2.0, use_audio=False)
    for vec in (v_vid, v_vid_slice):
        assert vec.shape == (512,)
        assert vec.dtype == np.float32
        assert np.isfinite(vec).all()
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    # Status reports live CUDA telemetry
    st = wemm_embedder.status()
    assert st["loaded"] is True
    assert st["cuda_available"] is True
    assert st["embedding_dim"] == 512
    assert st["audio_batch_size"] >= 1
    assert st["gpu_name"]


def test_gpu_embed_audio_batch_matches_single_and_instructions(wemm_embedder: WeMMEmbedder) -> None:
    assert "video" in DEFAULT_VIDEO_QUERY_INSTRUCTION.lower()
    assert "sound" in DEFAULT_TEXT_QUERY_INSTRUCTION.lower()

    empty = wemm_embedder.embed_audio_batch([], [])
    assert empty.shape == (0, 512)
    assert empty.dtype == np.float32

    rng = np.random.default_rng(7)
    clips = [
        (0.4 * np.sin(2.0 * math.pi * 330.0 * (np.arange(16000, dtype=np.float32) / 16000.0))).astype(np.float32),
        (0.25 * rng.standard_normal(48000 * 3)).astype(np.float32),
        (0.5 * np.sin(2.0 * math.pi * 880.0 * (np.arange(44100 * 6, dtype=np.float32) / 44100.0))).astype(np.float32),
    ]
    srs = [16000, 48000, 44100]

    batch_vecs = wemm_embedder.embed_audio_batch(clips, srs, batch_size=3)
    assert batch_vecs.shape == (3, 512)
    assert batch_vecs.dtype == np.float32
    assert np.isfinite(batch_vecs).all()
    assert np.allclose(np.linalg.norm(batch_vecs, axis=1), 1.0, atol=1e-4)

    for idx, (clip, sr) in enumerate(zip(clips, srs)):
        single = wemm_embedder.embed_audio_samples(clip, sr)
        cos = float(batch_vecs[idx] @ single)
        assert cos > 0.99, f"Batched vs single cosine drift on clip {idx}: {cos:.5f}"

    # Verify instructed text embedding runs cleanly
    v_instr = wemm_embedder.embed_text(["heavy rain"], instruction=DEFAULT_TEXT_QUERY_INSTRUCTION)
    assert v_instr.shape == (1, 512)
    assert abs(float(np.linalg.norm(v_instr[0])) - 1.0) < 1e-4
