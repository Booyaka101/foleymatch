"""Command-line interface for FoleyMatch indexing, hybrid search, export, and web studio."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from foleymatch.config import AppConfig
from foleymatch.embedder import WeMMEmbedder
from foleymatch.exporter import (
    SpotLayer,
    export_bundle_zip,
    export_fcpxml,
    export_mixed_stem,
    export_muxed_mp4,
    export_reaper_rpp,
    export_wav_slice,
)
from foleymatch.motion import detect_video_motion
from foleymatch.ranker import HybridRanker, SearchRequest
from foleymatch.store import FoleyStore


def _build_config(args: argparse.Namespace) -> AppConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "db", None):
        overrides["db_path"] = Path(args.db)
    if getattr(args, "model", None):
        overrides["model_variant"] = args.model
    if getattr(args, "device", None):
        overrides["device"] = args.device
    if getattr(args, "host", None):
        overrides["host"] = args.host
    if getattr(args, "port", None) is not None:
        overrides["port"] = int(args.port)
    if getattr(args, "max_region_s", None) is not None:
        overrides["max_region_s"] = float(args.max_region_s)
    if getattr(args, "demos_dir", None):
        overrides["demos_dir"] = Path(args.demos_dir)
    if getattr(args, "batch_size", None) is not None:
        overrides["audio_batch_size"] = int(args.batch_size)
    if getattr(args, "index_dtype", None):
        overrides["index_dtype"] = args.index_dtype
    cfg = AppConfig.from_env(**overrides)
    cfg.ensure_dirs()
    return cfg


def _requested_index_dtype(args: argparse.Namespace) -> str | None:
    cli_dtype = getattr(args, "index_dtype", None)
    if cli_dtype:
        return str(cli_dtype).strip().lower()
    env_dtype = os.environ.get("FOLEYMATCH_INDEX_DTYPE")
    if env_dtype and env_dtype.strip():
        return env_dtype.strip().lower()
    return None


def _open_store(cfg: AppConfig, *, requested_dtype: str | None = None) -> FoleyStore:
    store = FoleyStore(
        cfg.db_path,
        index_path=cfg.resolved_index_path,
        embedding_dim=cfg.embedding_dim,
        dtype=requested_dtype,
    )
    if requested_dtype is not None and store.index_dtype != requested_dtype:
        print(
            f"Warning: existing vault index uses dtype={store.index_dtype!r}, "
            f"ignoring requested index dtype={requested_dtype!r}. "
            f"Run 'foleymatch repack --db \"{cfg.db_path}\" --dtype {requested_dtype}' to convert it.",
            file=sys.stderr,
        )
    return store


def _cmd_index(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    target_dir = Path(args.directory).resolve()
    if not target_dir.exists():
        print(f"Error: directory does not exist: {target_dir}", file=sys.stderr)
        return 2

    embedder = WeMMEmbedder(cfg, lazy=True)

    def _on_progress(event: dict[str, Any]) -> None:
        if args.json:
            return
        phase = event.get("phase")
        if phase == "indexing":
            processed = event.get("processed", 0)
            total = event.get("total", 0)
            current = Path(str(event.get("current_file", ""))).name
            print(f"[{processed + 1}/{total}] {current}", flush=True)

    with _open_store(cfg, requested_dtype=_requested_index_dtype(args)) as store:
        summary = store.index_directory(
            target_dir,
            embedder,
            max_region_ms=cfg.max_region_ms,
            overlap_ms=int(round(cfg.region_overlap_s * 1000.0)),
            batch_size=cfg.resolved_audio_batch_size,
            progress_callback=_on_progress,
        )
        stats = store.get_stats()

    payload = {"summary": summary, "stats": stats}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Indexed {summary['indexed']} file(s) ({summary['regions_indexed']} regions), "
            f"{summary['unchanged']} unchanged, {summary['skipped']} skipped, "
            f"{summary['removed']} removed."
        )
        print(
            f"Vault totals: {stats['file_count']} files, {stats['region_count']} regions "
            f"across {stats['pack_count']} pack(s) ({cfg.db_path})."
        )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    if not (args.text or args.video or args.audio or args.similar is not None):
        print(
            "Error: provide at least one query input (--text, --video, --audio, or --similar).",
            file=sys.stderr,
        )
        return 2

    cfg = _build_config(args)
    needs_embedder = bool(args.text or args.video or args.audio)
    embedder = WeMMEmbedder(cfg, lazy=True) if needs_embedder else None
    env_w = max(0.0, min(1.0, float(args.envelope_weight)))
    energy_curve: list[dict[str, Any]] | None = None
    if args.video and env_w > 0.0:
        try:
            energy_curve = detect_video_motion(
                Path(args.video),
                start_s=args.video_start,
                end_s=args.video_end,
            ).get("energy_curve")
        except Exception as exc:
            print(f"Warning: motion envelope extraction failed: {exc}", file=sys.stderr)
            energy_curve = None

    request = SearchRequest(
        text=args.text,
        video_path=Path(args.video) if args.video else None,
        video_start_s=args.video_start,
        video_end_s=args.video_end,
        audio_path=Path(args.audio) if args.audio else None,
        audio_start_ms=args.audio_start_ms,
        audio_end_ms=args.audio_end_ms,
        similar_region_id=args.similar,
        video_weight=args.video_weight,
        text_weight=args.text_weight,
        bm25_weight=args.bm25_weight,
        energy_curve=energy_curve,
        envelope_weight=env_w,
        target_impact_ms=args.target_impact_ms,
        min_duration_ms=args.min_duration_ms,
        max_duration_ms=args.max_duration_ms,
        pack_filter=args.pack,
        ucs_category=args.ucs,
        sample_rate_min=args.min_sr,
        top_k=args.top,
    )

    with _open_store(cfg, requested_dtype=_requested_index_dtype(args)) as store:
        ranker = HybridRanker(store, embedder=embedder)
        hits = ranker.search(request)

    if args.json:
        print(json.dumps([hit.to_dict() for hit in hits], indent=2))
        return 0

    if not hits:
        print("No matching sound regions found.")
        return 0

    for rank, hit in enumerate(hits, start=1):
        bit_label = f"{hit.bit_depth}-bit" if hit.bit_depth else hit.subtype
        sr_khz = hit.sample_rate / 1000.0
        ucs_label = f" | ucs={hit.ucs_category}" if hit.ucs_category else ""
        env_label = f", env={hit.envelope_score:.3f}" if (env_w > 0.0 or hit.envelope_score > 0.0) else ""
        align_label = (
            f" | offset={hit.recommended_offset_ms}ms (peak={hit.transient_peak_ms}ms)"
            if hit.recommended_offset_ms is not None
            else ""
        )
        print(
            f"{rank:2d}. [#{hit.region_id}] score={hit.score:.4f} "
            f"(vec={hit.vector_score:.3f}, bm25={hit.bm25_score:.3f}{env_label}) | "
            f"{hit.filename} [{hit.start_ms}-{hit.end_ms}ms, {hit.duration_ms}ms] | "
            f"{sr_khz:g}kHz {bit_label} | pack={hit.pack}{ucs_label}{align_label}"
        )
    return 0


def _load_layers_from_args(args: argparse.Namespace) -> list[SpotLayer]:
    if args.layers_json:
        raw = json.loads(Path(args.layers_json).read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("--layers-json must contain a non-empty JSON array of layer objects")
        return [
            SpotLayer(
                region_id=int(item["region_id"]),
                offset_ms=int(item.get("offset_ms", 0)),
                gain_db=float(item.get("gain_db", 0.0)),
                semitones=float(item.get("semitones", 0.0)),
                trim_start_ms=int(item.get("trim_start_ms", 0)),
                trim_end_ms=(
                    int(item["trim_end_ms"]) if item.get("trim_end_ms") is not None else None
                ),
                name=item.get("name"),
                mute=bool(item.get("mute", False)),
                fade_in_ms=int(item.get("fade_in_ms", 10)),
                fade_out_ms=int(item.get("fade_out_ms", 10)),
                target_impact_ms=(
                    int(item["target_impact_ms"])
                    if item.get("target_impact_ms") is not None
                    else None
                ),
            )
            for item in raw
        ]
    if args.region is not None:
        return [
            SpotLayer(
                region_id=int(args.region),
                offset_ms=int(args.offset_ms),
                gain_db=float(args.gain_db),
                semitones=float(args.semitones),
                trim_start_ms=int(args.trim_start_ms),
                trim_end_ms=args.trim_end_ms,
                fade_in_ms=int(args.fade_in_ms),
                fade_out_ms=int(args.fade_out_ms),
                target_impact_ms=getattr(args, "target_impact_ms", None),
            )
        ]
    raise ValueError("Specify either --region <id> or --layers-json <path>")


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    layers = _load_layers_from_args(args)
    out_path = Path(args.out).resolve()
    video_path = Path(args.video).resolve() if args.video else None

    with _open_store(cfg) as store:
        fmt = args.format
        if fmt == "wav-slice":
            first = layers[0]
            result = export_wav_slice(
                store,
                first.region_id,
                out_path,
                trim_start_ms=first.trim_start_ms,
                trim_end_ms=first.trim_end_ms,
            )
        elif fmt == "mixed-stem":
            result = export_mixed_stem(
                store,
                layers,
                out_path,
                total_duration_ms=args.total_duration_ms,
            )
        elif fmt == "muxed-mp4":
            if video_path is None:
                print("Error: --video <path> is required for --format muxed-mp4.", file=sys.stderr)
                return 2
            result = export_muxed_mp4(
                store,
                layers,
                video_path,
                out_path,
                total_duration_ms=args.total_duration_ms,
            )
        elif fmt == "reaper-rpp":
            result = export_reaper_rpp(
                store,
                layers,
                out_path,
                project_name=args.project_name,
                fps=args.fps,
                video_path=video_path,
                video_duration_ms=args.total_duration_ms,
            )
        elif fmt == "fcpxml":
            result = export_fcpxml(
                store,
                layers,
                out_path,
                project_name=args.project_name,
                fps=args.fps,
                total_duration_ms=args.total_duration_ms,
                video_path=video_path,
            )
        elif fmt == "bundle-zip":
            result = export_bundle_zip(
                store,
                layers,
                out_path,
                total_duration_ms=args.total_duration_ms,
                project_name=args.project_name,
                fps=args.fps,
                video_path=video_path,
            )
        else:
            print(f"Error: unsupported export format: {fmt}", file=sys.stderr)
            return 2

    print(f"Exported {args.format} -> {result}")
    return 0


def _cmd_repack(args: argparse.Namespace) -> int:
    overrides: dict[str, Any] = {}
    if getattr(args, "db", None):
        overrides["db_path"] = Path(args.db)
    cfg = AppConfig.from_env(**overrides)
    if not cfg.db_path.is_file():
        print(f"Error: vault database does not exist: {cfg.db_path}", file=sys.stderr)
        return 2
    with _open_store(cfg, requested_dtype=None) as store:
        result = store.repack_index(args.dtype, save=True)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Repacked index {result['previous_dtype']} -> {result['index_dtype']} "
            f"({result['vector_count']} vector(s), "
            f"{result['previous_index_bytes']} -> {result['index_bytes']} bytes)."
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from foleymatch.server import create_app

    cfg = _build_config(args)
    with _open_store(cfg, requested_dtype=_requested_index_dtype(args)) as store:
        app = create_app(config=cfg, store=store)
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foleymatch",
        description="Local video-to-foley audio retrieval and DAW export engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_index = sub.add_parser("index", help="Index an audio folder recursively into DuckDB + USearch.")
    p_index.add_argument("directory", help="Root audio library folder to scan and index.")
    p_index.add_argument("--db", help="Path to DuckDB vault file.")
    p_index.add_argument(
        "--model",
        choices=("auto", "0.9b", "3b"),
        help="WeMM model variant (default: auto, picks 3b on >=12GB VRAM else 0.9b).",
    )
    p_index.add_argument("--device", help="Torch device override (e.g. cuda, cpu).")
    p_index.add_argument("--batch-size", type=int, help="GPU audio embedding batch size override.")
    p_index.add_argument("--max-region-s", type=float, help="Max region length in seconds (<=29.5).")
    p_index.add_argument(
        "--index-dtype",
        choices=("f32", "f16", "i8"),
        help="USearch HNSW vector scalar quantization dtype (default: f32).",
    )
    p_index.add_argument("--json", action="store_true", help="Output summary as JSON.")
    p_index.set_defaults(func=_cmd_index)

    # search
    p_search = sub.add_parser("search", help="Search indexed SFX regions by text, silent video, or audio.")
    p_search.add_argument("--text", help="Text query.")
    p_search.add_argument("--video", help="Path to silent video clip (MP4/MOV/WEBM).")
    p_search.add_argument("--video-start", type=float, help="Video trim start in seconds.")
    p_search.add_argument("--video-end", type=float, help="Video trim end in seconds.")
    p_search.add_argument("--audio", help="Path to reference audio file.")
    p_search.add_argument("--audio-start-ms", type=int, help="Reference audio start in ms.")
    p_search.add_argument("--audio-end-ms", type=int, help="Reference audio end in ms.")
    p_search.add_argument("--similar", type=int, help="Find similar indexed regions to this region ID.")
    p_search.add_argument("--top", type=int, default=10, help="Number of results to return.")
    p_search.add_argument("--db", help="Path to DuckDB vault file.")
    p_search.add_argument(
        "--model",
        choices=("auto", "0.9b", "3b"),
        help="WeMM model variant (default: auto, picks 3b on >=12GB VRAM else 0.9b).",
    )
    p_search.add_argument("--device", help="Torch device override.")
    p_search.add_argument("--video-weight", type=float, default=0.7, help="Weight for video embedding.")
    p_search.add_argument("--text-weight", type=float, default=0.3, help="Weight for text embedding.")
    p_search.add_argument("--bm25-weight", type=float, default=0.25, help="Weight for BM25 lexical fusion.")
    p_search.add_argument(
        "--envelope-weight",
        type=float,
        default=0.0,
        help="Weight for video-to-audio RMS envelope ZNCC reranking (0.0-1.0).",
    )
    p_search.add_argument(
        "--target-impact-ms",
        type=int,
        help="Target visual impact timestamp (ms) for transient-peak alignment.",
    )
    p_search.add_argument(
        "--index-dtype",
        choices=("f32", "f16", "i8"),
        help="Expected USearch HNSW scalar dtype (warns if existing vault differs).",
    )
    p_search.add_argument("--min-duration-ms", type=int, help="Minimum region duration filter (ms).")
    p_search.add_argument("--max-duration-ms", type=int, help="Maximum region duration filter (ms).")
    p_search.add_argument("--pack", help="Filter by pack name.")
    p_search.add_argument("--ucs", help="Filter by UCS category (e.g. DOORS, RAIN, FOOTSTEPS).")
    p_search.add_argument("--min-sr", type=int, help="Minimum sample rate filter (Hz).")
    p_search.add_argument("--json", action="store_true", help="Output hits as JSON.")
    p_search.set_defaults(func=_cmd_search)

    # export
    p_export = sub.add_parser(
        "export",
        help="Export WAV slices, mixed stems, muxed MP4, REAPER .rpp, FCPXML, or ZIP bundles.",
    )
    p_export.add_argument("--region", type=int, help="Single region ID to export.")
    p_export.add_argument("--layers-json", help="Path to JSON array of SpotLayer definitions.")
    p_export.add_argument(
        "--format",
        required=True,
        choices=("wav-slice", "mixed-stem", "muxed-mp4", "reaper-rpp", "fcpxml", "bundle-zip"),
        help="Export artifact format.",
    )
    p_export.add_argument("--out", required=True, help="Output file path.")
    p_export.add_argument("--video", help="Reference video path (required for muxed-mp4; optional for RPP/FCPXML/ZIP).")
    p_export.add_argument("--db", help="Path to DuckDB vault file.")
    p_export.add_argument("--offset-ms", type=int, default=0, help="Single-region offset in ms.")
    p_export.add_argument(
        "--target-impact-ms",
        type=int,
        help="Align clip peak transient onset directly to this video impact timestamp (ms).",
    )
    p_export.add_argument("--gain-db", type=float, default=0.0, help="Single-region gain in dB.")
    p_export.add_argument("--semitones", type=float, default=0.0, help="Single-region pitch shift in semitones.")
    p_export.add_argument("--trim-start-ms", type=int, default=0, help="Trim start offset within region (ms).")
    p_export.add_argument("--trim-end-ms", type=int, help="Trim end offset within region (ms).")
    p_export.add_argument("--fade-in-ms", type=int, default=10, help="Equal-power fade-in duration in ms.")
    p_export.add_argument("--fade-out-ms", type=int, default=10, help="Equal-power fade-out duration in ms.")
    p_export.add_argument("--total-duration-ms", type=int, help="Target mix/timeline duration in ms.")
    p_export.add_argument("--project-name", default="FoleyMatch_Export", help="DAW project name.")
    p_export.add_argument("--fps", type=float, default=24.0, help="Timeline frame rate.")
    p_export.set_defaults(func=_cmd_export)

    # repack
    p_repack = sub.add_parser(
        "repack",
        help="Convert an existing vault USearch index to f32, f16, or i8 scalar quantization.",
    )
    p_repack.add_argument(
        "--dtype",
        required=True,
        choices=("f32", "f16", "i8"),
        help="Target USearch scalar quantization dtype.",
    )
    p_repack.add_argument("--db", help="Path to DuckDB vault file.")
    p_repack.add_argument("--json", action="store_true", help="Output repack summary as JSON.")
    p_repack.set_defaults(func=_cmd_repack)

    # serve
    p_serve = sub.add_parser("serve", help="Run the FoleyMatch local studio web UI and API server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port.")
    p_serve.add_argument("--db", help="Path to DuckDB vault file.")
    p_serve.add_argument("--demos-dir", help="Optional directory containing local demo video clips.")
    p_serve.add_argument(
        "--model",
        choices=("auto", "0.9b", "3b"),
        help="WeMM model variant (default: auto, picks 3b on >=12GB VRAM else 0.9b).",
    )
    p_serve.add_argument("--device", help="Torch device override.")
    p_serve.add_argument(
        "--index-dtype",
        choices=("f32", "f16", "i8"),
        help="USearch HNSW vector scalar quantization dtype (default: f32).",
    )
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
