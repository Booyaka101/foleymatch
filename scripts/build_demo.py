"""Build a persistent, ready-to-play FoleyMatch v2 demo workspace.

Creates D:\\Repos\\ideas\\foleymatch\\demo_workspace (gitignored) containing:
  - demo_workspace/sfx/              (500 stratified real ESC-50 WAVs + LICENSE.txt)
  - demo_workspace/sample_videos/    (5 real silent Wikimedia Commons MP4s)
  - demo_workspace/demo_vault.duckdb (+ .usearch, indexed with batched WeMM-3B)
  - demo_workspace/sample_outputs/
      - rain_street_spotted.mp4
      - fireworks_night_spotted.mp4
      - campfire_flames_spotted.mp4  (queried with [0.0s, 3.5s] A-B trim)
      - rain_street_bundle.zip       (REAPER .rpp w/ Ref Video Track 1, FCPXML, 48kHz stem, LICENSES_USED.txt)
  - demo_workspace/demo_manifest.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch

from foleymatch.config import AppConfig
from foleymatch.embedder import WeMMEmbedder
from foleymatch.exporter import SpotLayer, export_bundle_zip, export_muxed_mp4
from foleymatch.motion import detect_video_motion, probe_video_info
from foleymatch.ranker import HybridRanker, SearchRequest
from foleymatch.store import FoleyStore

DEFAULT_SOURCE_ROOT = Path(r"C:\Users\cbosc\AppData\Local\Temp\foleymatch-real-bench")
DEFAULT_DEMO_ROOT = Path(__file__).resolve().parent.parent / "demo_workspace"


def _copy_demo_assets(source_root: Path, demo_root: Path) -> tuple[Path, Path]:
    src_sfx = source_root / "sfx"
    src_videos = source_root / "videos"
    if not src_sfx.is_dir():
        raise FileNotFoundError(f"Source SFX directory not found: {src_sfx}")
    if not src_videos.is_dir():
        raise FileNotFoundError(f"Source videos directory not found: {src_videos}")

    dst_sfx = demo_root / "sfx"
    dst_videos = demo_root / "sample_videos"
    dst_sfx.mkdir(parents=True, exist_ok=True)
    dst_videos.mkdir(parents=True, exist_ok=True)

    existing_wavs = list(dst_sfx.rglob("*.wav"))
    if len(existing_wavs) < 500:
        print(f"Copying real ESC-50 SFX corpus from {src_sfx} -> {dst_sfx} ...", flush=True)
        shutil.copytree(src_sfx, dst_sfx, dirs_exist_ok=True)
    else:
        print(f"Using existing {len(existing_wavs)} WAVs in {dst_sfx}", flush=True)

    copied_vids = 0
    for vid in sorted(src_videos.glob("*.mp4")):
        dst = dst_videos / vid.name
        if not dst.exists() or dst.stat().st_size != vid.stat().st_size:
            shutil.copy2(vid, dst)
            copied_vids += 1
    print(f"Sample videos ready in {dst_videos} ({len(list(dst_videos.glob('*.mp4')))} MP4s, {copied_vids} copied)", flush=True)
    return dst_sfx, dst_videos


def _verify_muxed_mp4(path: Path) -> dict[str, Any]:
    with av.open(str(path)) as container:
        v_streams = container.streams.video
        a_streams = container.streams.audio
        if not v_streams:
            raise RuntimeError(f"No video stream in {path}")
        if not a_streams:
            raise RuntimeError(f"No audio stream in {path}")

        v_frames = sum(1 for _ in container.decode(video=0))
    with av.open(str(path)) as container:
        chunks: list[np.ndarray] = []
        sr = int(container.streams.audio[0].codec_context.sample_rate)
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray().astype(np.float32)
            chunks.append(arr.reshape(-1))
    if not chunks:
        raise RuntimeError(f"Audio stream decoded 0 samples in {path}")
    audio = np.concatenate(chunks)
    rms = float(np.sqrt(np.mean(audio * audio)))
    peak = float(np.max(np.abs(audio)))
    if rms < 1e-4 or peak < 1e-3:
        raise RuntimeError(f"Audio stream in {path} appears silent (rms={rms:.6f}, peak={peak:.6f})")
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "video_frames": v_frames,
        "audio_sample_rate": sr,
        "audio_samples": int(audio.size),
        "audio_rms": round(rms, 5),
        "audio_peak": round(peak, 5),
    }


def _verify_bundle_zip(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        rpp_name = next((n for n in names if n.endswith(".rpp")), None)
        xml_name = next((n for n in names if n.endswith(".fcpxml")), None)
        wav_name = next((n for n in names if n.endswith(".wav")), None)
        lic_name = next((n for n in names if n.endswith("LICENSES_USED.txt")), None)
        if not all([rpp_name, xml_name, wav_name, lic_name]):
            raise RuntimeError(f"Bundle ZIP {path} missing expected artifacts: {names}")
        rpp_text = zf.read(rpp_name).decode("utf-8", errors="replace")
        xml_text = zf.read(xml_name).decode("utf-8", errors="replace")
        has_ref_video_rpp = "<SOURCE VIDEO" in rpp_text
        has_video_spine_xml = 'hasVideo="1"' in xml_text
        if not has_ref_video_rpp or not has_video_spine_xml:
            raise RuntimeError(
                f"Bundle ZIP video links missing: rpp_ref_video={has_ref_video_rpp}, fcpxml_video={has_video_spine_xml}"
            )
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "entries": names,
        "has_reaper_ref_video": has_ref_video_rpp,
        "has_fcpxml_video_spine": has_video_spine_xml,
    }


def build_demo(
    source_root: Path = DEFAULT_SOURCE_ROOT,
    demo_root: Path = DEFAULT_DEMO_ROOT,
    *,
    force_reindex: bool = False,
    batch_size: int | None = None,
) -> dict[str, Any]:
    demo_root.mkdir(parents=True, exist_ok=True)
    sfx_dir, videos_dir = _copy_demo_assets(source_root, demo_root)
    outputs_dir = demo_root / "sample_outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    db_path = demo_root / "demo_vault.duckdb"
    idx_path = db_path.with_suffix(".usearch")
    if force_reindex:
        for p in (db_path, idx_path, Path(str(db_path) + ".wal")):
            if p.exists():
                p.unlink()

    cfg = AppConfig(
        db_path=db_path,
        index_path=idx_path,
        demos_dir=videos_dir,
        model_variant="3b",
        audio_batch_size=batch_size,
        embedding_dim=512,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    cfg.ensure_dirs()

    embedder = WeMMEmbedder(cfg, lazy=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    embedder.load()
    load_s = time.perf_counter() - t_load0

    with FoleyStore(cfg.db_path, index_path=cfg.resolved_index_path, embedding_dim=cfg.embedding_dim) as store:
        last_log = [0]

        def _progress(info: dict[str, Any]) -> None:
            proc = int(info.get("processed", 0))
            total = int(info.get("total", 0))
            if proc - last_log[0] >= 50 or proc == total:
                last_log[0] = proc
                print(
                    f"  [demo index 3b bs={cfg.resolved_audio_batch_size}] {proc}/{total} files "
                    f"(indexed={info.get('indexed')}, unchanged={info.get('unchanged')}, skipped={info.get('skipped')})",
                    flush=True,
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_idx0 = time.perf_counter()
        idx_summary = store.index_directory(
            sfx_dir,
            embedder,
            max_region_ms=cfg.max_region_ms,
            batch_size=cfg.resolved_audio_batch_size,
            progress_callback=_progress,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        index_s = time.perf_counter() - t_idx0

        stats = store.get_stats()
        regions_per_sec = float(stats["region_count"]) / index_s if index_s > 0 else 0.0
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else None
        )
        print(
            f"\nDemo vault ready: {stats['file_count']} files, {stats['region_count']} regions "
            f"in {index_s:.2f}s ({regions_per_sec:.2f} reg/s, batch_size={cfg.resolved_audio_batch_size}, "
            f"peak VRAM={peak_vram_mb} MB)",
            flush=True,
        )

        ranker = HybridRanker(store, embedder)
        rendered: list[dict[str, Any]] = []

        # 1. Rain street spotted MP4 + full DAW bundle ZIP
        rain_vid = videos_dir / "rain_street_silent.mp4"
        rain_info = probe_video_info(rain_vid)
        rain_motion = detect_video_motion(rain_vid)
        rain_hits = ranker.search(
            SearchRequest(
                video_path=rain_vid,
                video_weight=1.0,
                text_weight=0.0,
                bm25_weight=0.0,
                top_k=5,
            )
        )
        rain_layers = [
            SpotLayer(
                region_id=rain_hits[0].region_id,
                offset_ms=0,
                gain_db=-1.0,
                fade_in_ms=40,
                fade_out_ms=60,
                name="Rain_Primary",
            ),
            SpotLayer(
                region_id=rain_hits[1].region_id,
                offset_ms=1000,
                gain_db=-5.5,
                fade_in_ms=80,
                fade_out_ms=80,
                name="Rain_Layer2",
            ),
        ]
        rain_mp4 = export_muxed_mp4(
            store,
            rain_layers,
            rain_vid,
            outputs_dir / "rain_street_spotted.mp4",
            total_duration_ms=int(rain_info["duration_ms"]),
        )
        rain_zip = export_bundle_zip(
            store,
            rain_layers,
            outputs_dir / "rain_street_bundle.zip",
            project_name="Rain_Street_FoleyMatch",
            total_duration_ms=int(rain_info["duration_ms"]),
            fps=float(rain_info["fps"] or 24.0),
            video_path=rain_vid,
        )
        rendered.append(
            {
                "video": rain_vid.name,
                "motion_events": len(rain_motion["events"]),
                "top_hits": [
                    {"filename": h.filename, "score": h.vector_score, "ucs": h.ucs_category}
                    for h in rain_hits[:3]
                ],
                "mp4_verify": _verify_muxed_mp4(rain_mp4),
                "bundle_verify": _verify_bundle_zip(rain_zip),
            }
        )

        # 2. Fireworks night spotted MP4 (second layer aligned to motion peak)
        fw_vid = videos_dir / "fireworks_night_silent.mp4"
        fw_info = probe_video_info(fw_vid)
        fw_motion = detect_video_motion(fw_vid)
        fw_hits = ranker.search(
            SearchRequest(
                video_path=fw_vid,
                video_weight=1.0,
                text_weight=0.0,
                bm25_weight=0.0,
                top_k=5,
            )
        )
        # Pick strongest visual impact after 500ms if available so layer 2 accentuates the burst.
        later_events = [e for e in fw_motion["events"] if int(e["time_ms"]) >= 500]
        peak_offset_ms = (
            int(max(later_events, key=lambda e: float(e["strength"]))["time_ms"])
            if later_events
            else 1000
        )
        fw_layers = [
            SpotLayer(
                region_id=fw_hits[0].region_id,
                offset_ms=0,
                gain_db=-1.0,
                fade_in_ms=25,
                fade_out_ms=60,
                name="Fireworks_Bed",
            ),
            SpotLayer(
                region_id=fw_hits[1].region_id,
                offset_ms=min(peak_offset_ms, max(0, int(fw_info["duration_ms"]) - 1500)),
                gain_db=-2.5,
                fade_in_ms=20,
                fade_out_ms=60,
                name="Fireworks_PeakHit",
            ),
        ]
        fw_mp4 = export_muxed_mp4(
            store,
            fw_layers,
            fw_vid,
            outputs_dir / "fireworks_night_spotted.mp4",
            total_duration_ms=int(fw_info["duration_ms"]),
        )
        rendered.append(
            {
                "video": fw_vid.name,
                "motion_events": len(fw_motion["events"]),
                "peak_layer_offset_ms": fw_layers[1].offset_ms,
                "top_hits": [
                    {"filename": h.filename, "score": h.vector_score, "ucs": h.ucs_category}
                    for h in fw_hits[:3]
                ],
                "mp4_verify": _verify_muxed_mp4(fw_mp4),
            }
        )

        # 3. Campfire flames spotted MP4 using [0.0s, 3.5s] A-B range
        cf_vid = videos_dir / "campfire_flames_silent.mp4"
        cf_info = probe_video_info(cf_vid)
        cf_motion = detect_video_motion(cf_vid)
        cf_hits = ranker.search(
            SearchRequest(
                video_path=cf_vid,
                video_start_s=0.0,
                video_end_s=3.5,
                video_weight=1.0,
                text_weight=0.0,
                bm25_weight=0.0,
                top_k=5,
            )
        )
        cf_layers = [
            SpotLayer(
                region_id=cf_hits[0].region_id,
                offset_ms=0,
                gain_db=-1.0,
                fade_in_ms=40,
                fade_out_ms=60,
                name="Campfire_Primary",
            ),
            SpotLayer(
                region_id=cf_hits[1].region_id,
                offset_ms=1000,
                gain_db=-5.0,
                fade_in_ms=80,
                fade_out_ms=80,
                name="Campfire_Layer2",
            ),
        ]
        cf_mp4 = export_muxed_mp4(
            store,
            cf_layers,
            cf_vid,
            outputs_dir / "campfire_flames_spotted.mp4",
            total_duration_ms=int(cf_info["duration_ms"]),
        )
        rendered.append(
            {
                "video": cf_vid.name,
                "ab_range_s": [0.0, 3.5],
                "motion_events": len(cf_motion["events"]),
                "top_hits": [
                    {"filename": h.filename, "score": h.vector_score, "ucs": h.ucs_category}
                    for h in cf_hits[:3]
                ],
                "mp4_verify": _verify_muxed_mp4(cf_mp4),
            }
        )

    embedder.unload()

    manifest = {
        "demo_root": str(demo_root),
        "db_path": str(db_path),
        "model_variant": cfg.resolved_model_variant,
        "model_id": cfg.resolved_model_id,
        "audio_batch_size": cfg.resolved_audio_batch_size,
        "load_s": round(load_s, 2),
        "index_s": round(index_s, 2),
        "regions_per_sec": round(regions_per_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "file_count": int(stats["file_count"]),
        "region_count": int(stats["region_count"]),
        "ucs_category_count": len(stats.get("ucs_categories", [])),
        "index_summary": idx_summary,
        "rendered_outputs": rendered,
    }
    manifest_path = demo_root / "demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved demo manifest to {manifest_path}", flush=True)
    for item in rendered:
        v = item["mp4_verify"]
        print(
            f"  OK {v['file']}: {v['video_frames']} video frames, "
            f"{v['audio_sample_rate']}Hz AAC ({v['audio_samples']} samples, rms={v['audio_rms']}) | "
            f"#1 {item['top_hits'][0]['filename']} ({item['top_hits'][0]['score']:+.4f})",
            flush=True,
        )
        if "bundle_verify" in item:
            b = item["bundle_verify"]
            print(
                f"  OK {b['file']}: {len(b['entries'])} entries "
                f"(REAPER Ref Video={b['has_reaper_ref_video']}, FCPXML Video Spine={b['has_fcpxml_video_spine']})",
                flush=True,
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build persistent FoleyMatch demo_workspace.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--demo-root", type=Path, default=DEFAULT_DEMO_ROOT)
    parser.add_argument("--force-reindex", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    build_demo(
        source_root=args.source_root,
        demo_root=args.demo_root,
        force_reindex=args.force_reindex,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
