"""Real-world FoleyMatch benchmark comparing WeMM-Embedding-Omni 0.9B vs 3B.

Evaluates on a real multi-class SFX directory (e.g., stratified 500-file ESC-50 subset)
and real silent Wikimedia Commons videos:
  1. Batched GPU audio throughput via embed_audio_batch() (B=1 vs B=8 vs B=16) and peak VRAM
  2. Full FoleyStore indexing throughput + DB persistence
  3. Pure silent-video-to-SFX cosine retrieval (bm25_weight=0.0, zero filename leakage)
     comparing uninstructed vs DEFAULT_VIDEO_QUERY_INSTRUCTION
  4. 10 natural-language text-to-SFX queries in pure vector mode (bm25_weight=0.0)
     comparing uninstructed vs DEFAULT_TEXT_QUERY_INSTRUCTION, plus hybrid (bm25_weight=0.25)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch

from foleymatch.config import AppConfig, MODEL_VARIANTS
from foleymatch.embedder import (
    DEFAULT_TEXT_QUERY_INSTRUCTION,
    DEFAULT_VIDEO_QUERY_INSTRUCTION,
    WeMMEmbedder,
)
from foleymatch.ranker import HybridRanker, SearchRequest
from foleymatch.store import FoleyStore

# Expected ESC-50 ground-truth classes for the 5 real silent Wikimedia Commons videos
DEFAULT_VIDEO_EXPECTED_CLASS: dict[str, str] = {
    "campfire_flames_silent.mp4": "crackling_fire",
    "fireworks_night_silent.mp4": "fireworks",
    "ocean_waves_silent.mp4": "sea_waves",
    "rain_street_silent.mp4": "rain",
    "train_passing_silent.mp4": "train",
}

# 10 real natural-language text queries paired with their ground-truth ESC-50 class
DEFAULT_TEXT_QUERIES: list[tuple[str, str]] = [
    ("heavy rain pouring on street", "rain"),
    ("wooden door knocking", "door_wood_knock"),
    ("glass shattering", "glass_breaking"),
    ("crackling campfire flames", "crackling_fire"),
    ("ocean waves crashing", "sea_waves"),
    ("footsteps walking", "footsteps"),
    ("keyboard typing", "keyboard_typing"),
    ("thunderstorm rumbling", "thunderstorm"),
    ("clock ticking", "clock_tick"),
    ("dog barking", "dog"),
]


def _extract_gt_class(file_path: str) -> str:
    """Derive ground-truth ESC-50 class from parent directory name."""
    return Path(file_path).parent.name


def _format_hits(hits: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "filename": h.filename,
            "gt_class": _extract_gt_class(h.file_path),
            "pack": h.pack,
            "score": round(float(h.score), 4),
            "vector_score": round(float(h.vector_score), 4),
            "bm25_score": round(float(h.bm25_score), 4),
            "duration_ms": int(h.duration_ms),
        }
        for h in hits
    ]


def _format_vector_hits(store: FoleyStore, pairs: list[tuple[int, float]]) -> list[dict[str, Any]]:
    if not pairs:
        return []
    regions = store.get_regions([rid for rid, _ in pairs])
    out: list[dict[str, Any]] = []
    for rid, sim in pairs:
        reg = regions.get(rid)
        if not reg:
            continue
        out.append(
            {
                "filename": str(reg["filename"]),
                "gt_class": _extract_gt_class(str(reg["file_path"])),
                "pack": str(reg["pack"]),
                "score": round(float(sim), 4),
                "vector_score": round(float(sim), 4),
                "bm25_score": 0.0,
                "duration_ms": int(reg["duration_ms"]),
            }
        )
    return out


def _score_accuracy(rows: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    evaluated = [r for r in rows if r.get("expected_class")]
    total = len(evaluated)
    top1 = sum(1 for r in evaluated if r["top1_hit"])
    top5 = sum(1 for r in evaluated if r["top5_hit"])
    p5_hits = sum(r.get("p5_hits", 0) for r in evaluated)
    p5_slots = total * top_k
    return {
        "evaluated": total,
        "top1_hits": top1,
        "top5_hits": top5,
        "top1_acc": round(top1 / total, 4) if total else 0.0,
        "top5_acc": round(top5 / total, 4) if total else 0.0,
        "p5_hits": p5_hits,
        "p5_slots": p5_slots,
        "p5": round(p5_hits / p5_slots, 4) if p5_slots else 0.0,
    }


def _benchmark_batched_audio_throughput(
    embedder: WeMMEmbedder,
    sfx_dir: Path,
    batch_sizes: list[int],
    clip_limit: int = 500,
) -> dict[str, Any]:
    wavs = sorted(sfx_dir.rglob("*.wav"))[:clip_limit]
    clips: list[Any] = []
    srs: list[int] = []
    for p in wavs:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        clips.append(data.mean(axis=1))
        srs.append(int(sr))

    # Warm up 1 clip before timing
    embedder.embed_audio_batch(clips[:1], srs[:1], batch_size=1)

    results: dict[str, Any] = {}
    for bs in batch_sizes:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        vecs = embedder.embed_audio_batch(clips, srs, batch_size=bs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else None
        res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1) if torch.cuda.is_available() else None
        rps = len(clips) / dt if dt > 0 else 0.0
        results[f"batch_{bs}"] = {
            "batch_size": bs,
            "clips": len(clips),
            "shape": list(vecs.shape),
            "elapsed_s": round(dt, 2),
            "clips_per_sec": round(rps, 2),
            "peak_vram_alloc_mb": alloc_mb,
            "peak_vram_reserved_mb": res_mb,
        }
        print(
            f"  [batch_size={bs}] {len(clips)} WAVs in {dt:.2f}s ({rps:.2f} clips/s) | "
            f"peak VRAM alloc={alloc_mb} MB (reserved={res_mb} MB)",
            flush=True,
        )
    return results


def _eval_video_mode(
    store: FoleyStore,
    embedder: WeMMEmbedder,
    videos: list[Path],
    instruction: str | None,
    label: str,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    print(f"\n--- Silent Video -> SFX (PURE VECTOR, {label}) ---", flush=True)
    for vid in videos:
        expected = DEFAULT_VIDEO_EXPECTED_CLASS.get(vid.name)
        t0 = time.perf_counter()
        qvec = embedder.embed_video_file(vid, use_audio=False, instruction=instruction)
        pairs = store.search_vector(qvec, limit=top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        formatted = _format_vector_hits(store, pairs)
        classes = [h["gt_class"] for h in formatted]
        top1_hit = bool(expected and classes and classes[0] == expected)
        top5_hit = bool(expected and expected in classes[:top_k])
        p5_hits = sum(1 for c in classes[:top_k] if expected and c == expected)
        rows.append(
            {
                "video": vid.name,
                "expected_class": expected,
                "latency_ms": round(dt_ms, 1),
                "top1_hit": top1_hit,
                "top5_hit": top5_hit,
                "p5_hits": p5_hits,
                "top_hits": formatted,
            }
        )
        print(
            f"  VIDEO: {vid.name} ({dt_ms:.0f} ms) "
            f"[expected={expected} | Top1={'HIT' if top1_hit else 'MISS'} P@5={p5_hits}/{top_k}]",
            flush=True,
        )
        for rank, h in enumerate(formatted, 1):
            mark = "*" if expected and h["gt_class"] == expected else " "
            print(
                f"   {mark}#{rank} [{h['vector_score']:+.4f}] {h['filename']}  [class={h['gt_class']}]",
                flush=True,
            )
    acc = _score_accuracy(rows, top_k=top_k)
    print(
        f"  => Video Accuracy ({label}): "
        f"Top-1 {acc['top1_hits']}/{acc['evaluated']} ({acc['top1_acc']*100:.1f}%), "
        f"Top-5 {acc['top5_hits']}/{acc['evaluated']} ({acc['top5_acc']*100:.1f}%), "
        f"P@5 {acc['p5_hits']}/{acc['p5_slots']} ({acc['p5']*100:.1f}%)",
        flush=True,
    )
    return rows, acc


def _eval_text_mode(
    store: FoleyStore,
    embedder: WeMMEmbedder,
    text_queries: list[tuple[str, str]],
    instruction: str | None,
    label: str,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    print(f"\n--- Text -> SFX (10 Queries, PURE VECTOR, {label}) ---", flush=True)
    for query, expected in text_queries:
        t0 = time.perf_counter()
        qvec = embedder.embed_text([query], instruction=instruction)[0]
        pairs = store.search_vector(qvec, limit=top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        formatted = _format_vector_hits(store, pairs)
        classes = [h["gt_class"] for h in formatted]
        top1_hit = bool(classes and classes[0] == expected)
        top5_hit = expected in classes[:top_k]
        p5_hits = sum(1 for c in classes[:top_k] if c == expected)
        rows.append(
            {
                "query": query,
                "expected_class": expected,
                "latency_ms": round(dt_ms, 1),
                "top1_hit": top1_hit,
                "top5_hit": top5_hit,
                "p5_hits": p5_hits,
                "top_hits": formatted,
            }
        )
        print(
            f"  QUERY: {query!r} (expected={expected}) -> "
            f"Top1={'HIT' if top1_hit else 'MISS'} P@5={p5_hits}/{top_k} | "
            f"#1 {formatted[0]['gt_class']}:{formatted[0]['filename']} ({formatted[0]['vector_score']:+.3f})",
            flush=True,
        )
    acc = _score_accuracy(rows, top_k=top_k)
    print(
        f"  => Text Accuracy ({label}): "
        f"Top-1 {acc['top1_hits']}/{acc['evaluated']} ({acc['top1_acc']*100:.1f}%), "
        f"Top-5 {acc['top5_hits']}/{acc['evaluated']} ({acc['top5_acc']*100:.1f}%), "
        f"P@5 {acc['p5_hits']}/{acc['p5_slots']} ({acc['p5']*100:.1f}%)",
        flush=True,
    )
    return rows, acc


def benchmark_variant(
    variant: str,
    sfx_dir: Path,
    videos: list[Path],
    work_dir: Path,
    text_queries: list[tuple[str, str]],
    top_k: int = 5,
    reuse_db: bool = False,
    batch_sizes: list[int] | None = None,
) -> dict[str, Any]:
    print(f"\n{'=' * 78}", flush=True)
    print(f"BENCHMARK: variant={variant} ({MODEL_VARIANTS[variant]})", flush=True)
    print(f"{'=' * 78}", flush=True)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    db_path = work_dir / f"bench_{variant.replace('.', '')}.duckdb"
    idx_path = db_path.with_suffix(".usearch")
    if not reuse_db:
        for p in (db_path, idx_path, Path(str(db_path) + ".wal")):
            if p.exists():
                p.unlink()

    config = AppConfig(
        db_path=db_path,
        index_path=idx_path,
        model_variant=variant,  # type: ignore[arg-type]
        embedding_dim=512,
        device="cuda",
    )
    embedder = WeMMEmbedder(config, lazy=True)

    t_load0 = time.perf_counter()
    embedder.load()
    load_s = time.perf_counter() - t_load0

    batch_bench: dict[str, Any] = {}
    if batch_sizes:
        print(f"\n--- Batched Audio Throughput on 500 ESC-50 WAVs [{variant}] ---", flush=True)
        batch_bench = _benchmark_batched_audio_throughput(embedder, sfx_dir, batch_sizes=batch_sizes)

    store = FoleyStore(db_path=config.db_path, index_path=config.resolved_index_path, embedding_dim=512)

    last_log = [0]

    def _progress(info: dict[str, Any]) -> None:
        proc = int(info.get("processed", 0))
        total = int(info.get("total", 0))
        if proc - last_log[0] >= 50 or proc == total:
            last_log[0] = proc
            print(
                f"  [index {variant}] {proc}/{total} files "
                f"(indexed={info.get('indexed')}, skipped={info.get('skipped')})",
                flush=True,
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_idx0 = time.perf_counter()
    summary = store.index_directory(
        sfx_dir,
        embedder,
        max_region_ms=config.max_region_ms,
        progress_callback=_progress,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    index_s = time.perf_counter() - t_idx0

    stats = store.get_stats()
    region_count = int(stats["region_count"])
    file_count = int(stats["file_count"])
    skipped_count = int(stats["skipped_count"])
    regions_per_sec = region_count / index_s if index_s > 0 else 0.0

    # 1. Silent Video -> SFX: uninstructed vs DEFAULT_VIDEO_QUERY_INSTRUCTION
    vid_uninst, vid_uninst_acc = _eval_video_mode(
        store, embedder, videos, instruction=None, label=f"{variant}, instruction=None", top_k=top_k
    )
    vid_inst, vid_inst_acc = _eval_video_mode(
        store,
        embedder,
        videos,
        instruction=DEFAULT_VIDEO_QUERY_INSTRUCTION,
        label=f"{variant}, instructed",
        top_k=top_k,
    )

    # 2. Text -> SFX: uninstructed vs DEFAULT_TEXT_QUERY_INSTRUCTION + HybridRanker reference
    txt_uninst, txt_uninst_acc = _eval_text_mode(
        store, embedder, text_queries, instruction=None, label=f"{variant}, instruction=None", top_k=top_k
    )
    txt_inst, txt_inst_acc = _eval_text_mode(
        store,
        embedder,
        text_queries,
        instruction=DEFAULT_TEXT_QUERY_INSTRUCTION,
        label=f"{variant}, instructed",
        top_k=top_k,
    )

    ranker = HybridRanker(store, embedder)
    text_hybrid_results: list[dict[str, Any]] = []
    for query, expected in text_queries:
        hits_hyb = ranker.search(SearchRequest(text=query, text_weight=1.0, bm25_weight=0.25, top_k=top_k))
        fh = _format_hits(hits_hyb)
        h_classes = [h["gt_class"] for h in fh]
        text_hybrid_results.append(
            {
                "query": query,
                "expected_class": expected,
                "top1_hit": bool(h_classes and h_classes[0] == expected),
                "top5_hit": expected in h_classes[:top_k],
                "p5_hits": sum(1 for c in h_classes[:top_k] if c == expected),
                "top_hits": fh,
            }
        )
    text_hybrid_acc = _score_accuracy(text_hybrid_results, top_k=top_k)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else None
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else None
    )

    store.close()
    embedder.unload()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = {
        "variant": variant,
        "model_id": MODEL_VARIANTS[variant],
        "load_s": round(load_s, 2),
        "file_count": file_count,
        "region_count": region_count,
        "skipped_count": skipped_count,
        "index_s": round(index_s, 2),
        "regions_per_sec": round(regions_per_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
        "batched_audio_throughput": batch_bench,
        "index_summary": summary,
        "video_uninstructed_accuracy": vid_uninst_acc,
        "video_instructed_accuracy": vid_inst_acc,
        "text_uninstructed_accuracy": txt_uninst_acc,
        "text_instructed_accuracy": txt_inst_acc,
        "text_hybrid_accuracy": text_hybrid_acc,
        "video_uninstructed": vid_uninst,
        "video_instructed": vid_inst,
        "text_uninstructed": txt_uninst,
        "text_instructed": txt_inst,
        "text_hybrid": text_hybrid_results,
    }
    print(
        f"\nSUMMARY [{variant}]: {file_count} files, {region_count} regions, "
        f"store.index={index_s:.1f}s ({regions_per_sec:.2f} reg/s), "
        f"peak VRAM alloc={peak_vram_mb} MB (reserved={peak_reserved_mb} MB)",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-world SFX + silent video benchmark for FoleyMatch.")
    parser.add_argument("--sfx-dir", type=Path, required=True, help="Directory of real SFX audio files.")
    parser.add_argument("--videos-dir", type=Path, required=True, help="Directory of silent MP4 query videos.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Temp directory for benchmark DBs and report.")
    parser.add_argument("--variants", nargs="+", default=["0.9b", "3b"], choices=["0.9b", "3b"])
    parser.add_argument("--batch-sizes", nargs="*", type=int, default=[8, 16], help="Batch sizes for embed_audio_batch benchmark.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--reuse-db", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in args.videos_dir.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm"})
    if not videos:
        raise SystemExit(f"No videos found in {args.videos_dir}")

    report = {
        "sfx_dir": str(args.sfx_dir),
        "videos": [v.name for v in videos],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "video_instruction": DEFAULT_VIDEO_QUERY_INSTRUCTION,
        "text_instruction": DEFAULT_TEXT_QUERY_INSTRUCTION,
        "results": [],
    }
    for variant in args.variants:
        report["results"].append(
            benchmark_variant(
                variant=variant,
                sfx_dir=args.sfx_dir,
                videos=videos,
                work_dir=args.work_dir,
                text_queries=DEFAULT_TEXT_QUERIES,
                top_k=args.top_k,
                reuse_db=args.reuse_db,
                batch_sizes=list(args.batch_sizes) if args.batch_sizes else None,
            )
        )

    out_path = args.json_out or (args.work_dir / "real_benchmark_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
