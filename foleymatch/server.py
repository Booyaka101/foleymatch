"""FastAPI backend for FoleyMatch Studio.

Provides vault statistics, UCS category taxonomy, background batched incremental
indexing with progress polling, multimodal hybrid search (text, silent video,
reference audio, Find Similar audio-to-audio), visual motion-onset detection,
demo clip loading, RFC 7233 HTTP Range streaming for video and audio regions,
video-linked DAW/stem/MP4/bundle exports, and serves the offline studio UI.
"""

from __future__ import annotations

import hashlib
import mimetypes
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from foleymatch import __version__
from foleymatch.config import AppConfig
from foleymatch.embedder import EmbedderProtocol, WeMMEmbedder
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

STATIC_DIR = Path(__file__).resolve().parent / "static"

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
ALLOWED_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3", ".m4a"}
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")

VIDEO_MIME_BY_EXT: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}


class IndexRequestPayload(BaseModel):
    directory: str = Field(..., min_length=1)


class RepackRequestPayload(BaseModel):
    dtype: Literal["f32", "f16", "i8"]


class SpotLayerPayload(BaseModel):
    region_id: int
    offset_ms: int = 0
    gain_db: float = 0.0
    semitones: float = 0.0
    trim_start_ms: int = 0
    trim_end_ms: int | None = None
    name: str | None = None
    mute: bool = False
    fade_in_ms: int = Field(default=10, ge=0, le=5000)
    fade_out_ms: int = Field(default=10, ge=0, le=5000)
    target_impact_ms: int | None = Field(default=None, ge=0)


class ExportRequestPayload(BaseModel):
    format: Literal["wav-slice", "mixed-stem", "reaper-rpp", "fcpxml", "bundle-zip", "muxed-mp4"]
    project_name: str = "FoleyMatch_Export"
    total_duration_ms: int | None = None
    fps: float = Field(default=24.0, gt=0.0, le=120.0)
    upload_id: str | None = None
    layers: list[SpotLayerPayload] = Field(..., min_length=1)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_project_name(name: str) -> str:
    cleaned = SAFE_NAME_RE.sub("_", name.strip()).strip("_")
    return cleaned[:80] or "FoleyMatch_Export"


def _pretty_demo_label(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"_silent$", "", stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").replace("-", " ").strip().title() or filename


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse an HTTP Range header (`bytes=start-end`) into inclusive (start, end)."""
    header = range_header.strip()
    if not header.lower().startswith("bytes="):
        raise ValueError("Unsupported range unit")
    spec = header[6:].split(",", 1)[0].strip()
    if "-" not in spec:
        raise ValueError("Malformed byte range")
    start_str, end_str = spec.split("-", 1)

    if start_str == "":
        suffix = int(end_str)
        if suffix <= 0:
            raise ValueError("Non-positive suffix length")
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str != "" else file_size - 1

    if start < 0 or end < start or start >= file_size:
        raise ValueError("Range outside file bounds")
    end = min(end, file_size - 1)
    return start, end


def _iter_file_slice(path: Path, start: int, length: int, chunk_size: int = 65536) -> Iterator[bytes]:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            data = fh.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _range_file_response(
    path: Path,
    request: Request,
    media_type: str,
    *,
    cache_control: str = "private, max-age=3600",
) -> Response:
    """Serve a local file with full HTTP 200 / 206 Partial Content Range support."""
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")

    file_size = path.stat().st_size
    if file_size == 0:
        raise HTTPException(status_code=404, detail="Media file is empty")

    range_header = request.headers.get("range")
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": cache_control,
    }

    if not range_header:
        headers = {**base_headers, "Content-Length": str(file_size)}
        return StreamingResponse(
            _iter_file_slice(path, 0, file_size),
            status_code=200,
            media_type=media_type,
            headers=headers,
        )

    try:
        start, end = _parse_range_header(range_header, file_size)
    except ValueError:
        return Response(
            status_code=416,
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    length = end - start + 1
    headers = {
        **base_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(length),
    }
    return StreamingResponse(
        _iter_file_slice(path, start, length),
        status_code=206,
        media_type=media_type,
        headers=headers,
    )


def _save_upload_file(upload: UploadFile, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as out_fh:
        shutil.copyfileobj(upload.file, out_fh)
    return dest_path


class _IndexJobTracker:
    """Thread-safe tracker for background incremental indexing jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "job_id": None,
            "status": "idle",
            "directory": None,
            "total_files": 0,
            "processed_files": 0,
            "indexed_files": 0,
            "indexed_regions": 0,
            "unchanged_files": 0,
            "skipped_files": 0,
            "removed_files": 0,
            "current_file": "",
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, directory: str) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                raise HTTPException(
                    status_code=409,
                    detail="An indexing job is already running",
                )
            job_id = uuid.uuid4().hex[:12]
            self._state = {
                "job_id": job_id,
                "status": "running",
                "directory": directory,
                "total_files": 0,
                "processed_files": 0,
                "indexed_files": 0,
                "indexed_regions": 0,
                "unchanged_files": 0,
                "skipped_files": 0,
                "removed_files": 0,
                "current_file": "",
                "error": None,
                "started_at": _utc_now_iso(),
                "finished_at": None,
            }
            return dict(self._state)

    def on_progress(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._state["total_files"] = int(event.get("total", self._state["total_files"]))
            self._state["processed_files"] = int(event.get("processed", self._state["processed_files"]))
            self._state["indexed_files"] = int(event.get("indexed", self._state["indexed_files"]))
            self._state["indexed_regions"] = int(
                event.get("regions_indexed", self._state["indexed_regions"])
            )
            self._state["unchanged_files"] = int(event.get("unchanged", self._state["unchanged_files"]))
            self._state["skipped_files"] = int(event.get("skipped", self._state["skipped_files"]))
            self._state["removed_files"] = int(event.get("removed", self._state["removed_files"]))
            self._state["current_file"] = str(event.get("current_file", ""))

    def complete(self, summary: dict[str, Any]) -> None:
        with self._lock:
            self._state["status"] = "completed"
            self._state["total_files"] = int(summary.get("total", self._state["total_files"]))
            self._state["processed_files"] = int(summary.get("processed", self._state["processed_files"]))
            self._state["indexed_files"] = int(summary.get("indexed", self._state["indexed_files"]))
            self._state["indexed_regions"] = int(
                summary.get("regions_indexed", self._state["indexed_regions"])
            )
            self._state["unchanged_files"] = int(summary.get("unchanged", self._state["unchanged_files"]))
            self._state["skipped_files"] = int(summary.get("skipped", self._state["skipped_files"]))
            self._state["removed_files"] = int(summary.get("removed", self._state["removed_files"]))
            self._state["current_file"] = ""
            self._state["finished_at"] = _utc_now_iso()

    def fail(self, error_message: str) -> None:
        with self._lock:
            self._state["status"] = "failed"
            self._state["error"] = error_message
            self._state["finished_at"] = _utc_now_iso()


def _resolve_uploaded_video(uploads_dir: Path, upload_registry: dict[str, Path], upload_id: str) -> Path:
    if not SAFE_ID_RE.match(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload_id format")
    cached = upload_registry.get(upload_id)
    if cached is not None and cached.is_file():
        return cached
    for ext in ALLOWED_VIDEO_EXTS:
        candidate = uploads_dir / f"{upload_id}{ext}"
        if candidate.is_file():
            upload_registry[upload_id] = candidate
            return candidate
    raise HTTPException(status_code=404, detail=f"Uploaded video not found: {upload_id}")


def _resolve_demo_video_path(demos_dir: Path | None, filename: str) -> Path:
    if demos_dir is None or not demos_dir.is_dir():
        raise HTTPException(status_code=404, detail="No demos directory configured")
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid demo filename")
    base = demos_dir.resolve()
    target = (base / filename).resolve()
    if target.parent != base or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Demo clip not found: {filename}")
    if target.suffix.lower() not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported demo video extension: {target.suffix}")
    return target


def _ensure_cached_region_wav(store: FoleyStore, cache_dir: Path, region_id: int) -> Path:
    region = store.get_region(region_id)
    if region is None:
        raise HTTPException(status_code=404, detail=f"Region {region_id} not found")

    start_ms = int(region["start_ms"])
    end_ms = int(region["end_ms"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_wav = cache_dir / f"region_{region_id}_{start_ms}_{end_ms}.wav"
    if cached_wav.is_file() and cached_wav.stat().st_size > 44:
        return cached_wav

    tmp_wav = cache_dir / f"region_{region_id}_{uuid.uuid4().hex[:8]}.tmp.wav"
    try:
        export_wav_slice(store, region_id, tmp_wav)
        tmp_wav.replace(cached_wav)
    except Exception as exc:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to prepare region audio: {exc}") from exc
    return cached_wav


def _run_index_worker(
    store: FoleyStore,
    embedder: EmbedderProtocol,
    tracker: _IndexJobTracker,
    target_dir: Path,
    cfg: AppConfig,
) -> None:
    try:
        summary = store.index_directory(
            target_dir,
            embedder,
            max_region_ms=cfg.max_region_ms,
            overlap_ms=int(round(cfg.region_overlap_s * 1000.0)),
            batch_size=cfg.resolved_audio_batch_size,
            progress_callback=tracker.on_progress,
        )
        tracker.complete(summary)
    except Exception as exc:
        tracker.fail(str(exc))


def _store_uploaded_video_file(
    video: UploadFile,
    uploads_dir: Path,
    upload_registry: dict[str, Path],
) -> tuple[str, Path]:
    ext = Path(video.filename or "").suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format {ext!r}. Allowed: {sorted(ALLOWED_VIDEO_EXTS)}",
        )
    upload_id = uuid.uuid4().hex[:16]
    dest = _save_upload_file(video, uploads_dir / f"{upload_id}{ext}")
    upload_registry[upload_id] = dest
    return upload_id, dest


def create_app(
    config: AppConfig | None = None,
    store: FoleyStore | None = None,
    embedder: EmbedderProtocol | None = None,
) -> FastAPI:
    """Create and wire the FoleyMatch FastAPI application."""
    cfg = config or AppConfig.from_env()
    cfg.ensure_dirs()

    active_store = store or FoleyStore(
        cfg.db_path,
        index_path=cfg.resolved_index_path,
        embedding_dim=cfg.embedding_dim,
        dtype=cfg.index_dtype,
    )
    active_embedder: EmbedderProtocol = embedder or WeMMEmbedder(cfg, lazy=True)
    ranker = HybridRanker(active_store, embedder=active_embedder)

    uploads_dir = cfg.resolved_uploads_dir
    uploads_dir.mkdir(parents=True, exist_ok=True)
    region_cache_dir = uploads_dir / "_region_cache"
    region_cache_dir.mkdir(parents=True, exist_ok=True)

    upload_registry: dict[str, Path] = {}
    motion_cache: dict[str, dict[str, Any]] = {}
    job_tracker = _IndexJobTracker()

    app = FastAPI(
        title="FoleyMatch Studio API",
        version=__version__,
        description="Local video-to-SFX omnimodal retrieval and audition workstation",
    )
    app.state.config = cfg
    app.state.store = active_store
    app.state.embedder = active_embedder
    app.state.ranker = ranker

    # Static UI Routes with Clean Cache Headers
    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return serve_static("index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> Response:
        return Response(status_code=204)

    @app.get("/static/{asset_path:path}", include_in_schema=False)
    def serve_static(asset_path: str) -> FileResponse:
        base = STATIC_DIR.resolve()
        target = (base / asset_path).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Static asset not found")
        mime_type, _ = mimetypes.guess_type(str(target))
        if target.suffix.lower() == ".html":
            mime_type = "text/html; charset=utf-8"
        return FileResponse(
            target,
            media_type=mime_type or "application/octet-stream",
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    # Vault Stats, UCS Categories & Model Telemetry
    @app.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        stats = active_store.get_stats()
        if "ucs_categories" not in stats:
            stats["ucs_categories"] = active_store.list_ucs_categories()
        model_info = dict(active_embedder.status())
        if "variant" not in model_info:
            model_info["variant"] = model_info.get("model_variant", cfg.resolved_model_variant)
        return {
            **stats,
            "model": model_info,
        }

    # Demo Clips Quick-Load Endpoints
    @app.get("/api/demos")
    def api_list_demos() -> dict[str, Any]:
        demos_dir = cfg.demos_dir
        if demos_dir is None or not demos_dir.is_dir():
            return {"demos_dir": None, "demos": []}
        items: list[dict[str, Any]] = []
        for entry in sorted(demos_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.suffix.lower() in ALLOWED_VIDEO_EXTS:
                items.append(
                    {
                        "filename": entry.name,
                        "label": _pretty_demo_label(entry.name),
                        "size_bytes": entry.stat().st_size,
                    }
                )
        return {"demos_dir": str(demos_dir), "demos": items}

    @app.post("/api/demos/{filename}/load")
    def api_load_demo(filename: str) -> dict[str, Any]:
        demo_path = _resolve_demo_video_path(cfg.demos_dir, filename)
        digest = hashlib.sha1(str(demo_path).encode("utf-8")).hexdigest()[:12]
        upload_id = f"demo_{digest}"
        upload_registry[upload_id] = demo_path
        return {
            "upload_id": upload_id,
            "filename": demo_path.name,
            "video_url": f"/api/video/{upload_id}",
        }

    # Standalone Video Upload (allows immediate motion detection before search)
    @app.post("/api/video/upload")
    def api_upload_video(video: UploadFile = File(...)) -> dict[str, Any]:
        upload_id, saved_path = _store_uploaded_video_file(video, uploads_dir, upload_registry)
        return {
            "upload_id": upload_id,
            "filename": video.filename or saved_path.name,
            "video_url": f"/api/video/{upload_id}",
        }

    # Visual Motion-Onset & Scene-Cut Detection
    @app.post("/api/video/{upload_id}/motion")
    def api_video_motion(upload_id: str) -> dict[str, Any]:
        video_path = _resolve_uploaded_video(uploads_dir, upload_registry, upload_id)
        if upload_id in motion_cache:
            return motion_cache[upload_id]
        try:
            result = detect_video_motion(video_path)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Motion analysis failed: {exc}") from exc
        motion_cache[upload_id] = result
        return result

    # Sibling Regions for Multi-Take Stepper
    @app.get("/api/file/{file_id}/regions")
    def api_file_regions(file_id: int) -> dict[str, Any]:
        regions = active_store.get_file_regions(file_id)
        if not regions:
            raise HTTPException(status_code=404, detail=f"No regions found for file {file_id}")
        enriched = []
        for idx, reg in enumerate(regions):
            item = dict(reg)
            item["audio_url"] = f"/api/region/{reg['region_id']}/audio"
            item["sibling_count"] = len(regions)
            item["take_index"] = idx + 1
            enriched.append(item)
        return {"file_id": file_id, "regions": enriched}

    # Incremental Folder Indexing
    @app.post("/api/index", status_code=202)
    def api_start_index(payload: IndexRequestPayload) -> JSONResponse:
        target_dir = Path(payload.directory).expanduser().resolve()
        if not target_dir.exists() or not target_dir.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Directory does not exist: {payload.directory}",
            )

        initial = job_tracker.start(str(target_dir))
        thread = threading.Thread(
            target=_run_index_worker,
            args=(active_store, active_embedder, job_tracker, target_dir, cfg),
            name=f"foleymatch-index-{initial['job_id']}",
            daemon=True,
        )
        thread.start()
        return JSONResponse(status_code=202, content=initial)

    @app.get("/api/index/status")
    def api_index_status() -> dict[str, Any]:
        return job_tracker.snapshot()

    @app.post("/api/index/repack")
    def api_repack_index(payload: RepackRequestPayload) -> dict[str, Any]:
        if job_tracker.snapshot()["status"] == "running":
            raise HTTPException(
                status_code=409,
                detail="Cannot repack index while an indexing job is running",
            )
        try:
            return active_store.repack_index(payload.dtype, save=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Repack failed: {exc}") from exc

    # Hybrid Multimodal Search (+ Find Similar + UCS Filter)
    @app.post("/api/search")
    def api_search(
        text: str | None = Form(default=None),
        video: UploadFile | None = File(default=None),
        audio: UploadFile | None = File(default=None),
        upload_id: str | None = Form(default=None),
        similar_region_id: int | None = Form(default=None),
        start_s: float | None = Form(default=None),
        end_s: float | None = Form(default=None),
        video_weight: float = Form(default=0.7),
        bm25_weight: float = Form(default=0.25),
        envelope_weight: float = Form(default=0.0),
        target_impact_ms: int | None = Form(default=None),
        min_duration_ms: int | None = Form(default=None),
        max_duration_ms: int | None = Form(default=None),
        pack: str | None = Form(default=None),
        ucs_category: str | None = Form(default=None),
        sample_rate_min: int | None = Form(default=None),
        limit: int = Form(default=25),
    ) -> dict[str, Any]:
        clean_text = text.strip() if text else None
        has_video_upload = video is not None and bool(video.filename)
        has_audio_upload = audio is not None and bool(audio.filename)

        if (
            not clean_text
            and not has_video_upload
            and not upload_id
            and not has_audio_upload
            and similar_region_id is None
        ):
            raise HTTPException(
                status_code=400,
                detail="Provide at least one query modality: text, video, upload_id, audio, or similar_region_id",
            )

        resolved_upload_id: str | None = None
        video_path: Path | None = None
        if has_video_upload and video is not None:
            resolved_upload_id, video_path = _store_uploaded_video_file(video, uploads_dir, upload_registry)
        elif upload_id:
            resolved_upload_id = upload_id
            video_path = _resolve_uploaded_video(uploads_dir, upload_registry, upload_id)

        temp_audio_path: Path | None = None
        if has_audio_upload and audio is not None:
            ext = Path(audio.filename or "").suffix.lower() or ".wav"
            if ext not in ALLOWED_AUDIO_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported audio format {ext!r}. Allowed: {sorted(ALLOWED_AUDIO_EXTS)}",
                )
            temp_audio_path = uploads_dir / f"_ref_{uuid.uuid4().hex[:12]}{ext}"
            _save_upload_file(audio, temp_audio_path)

        clamped_video_w = max(0.0, min(1.0, float(video_weight)))
        clamped_bm25_w = max(0.0, min(1.0, float(bm25_weight)))
        clamped_env_w = max(0.0, min(1.0, float(envelope_weight)))
        clamped_limit = max(1, min(200, int(limit)))
        text_w = max(0.0, 1.0 - clamped_video_w) if video_path is not None else 1.0

        energy_curve: list[dict[str, Any]] | None = None
        if video_path is not None and clamped_env_w > 0.0:
            if resolved_upload_id and resolved_upload_id in motion_cache and start_s is None and end_s is None:
                energy_curve = motion_cache[resolved_upload_id].get("energy_curve")
            else:
                try:
                    mot = detect_video_motion(video_path, start_s=start_s, end_s=end_s)
                    energy_curve = mot.get("energy_curve")
                    if resolved_upload_id and start_s is None and end_s is None:
                        motion_cache[resolved_upload_id] = mot
                except Exception:
                    energy_curve = None

        t0 = time.perf_counter()
        try:
            req = SearchRequest(
                text=clean_text,
                video_path=video_path,
                video_start_s=start_s,
                video_end_s=end_s,
                audio_path=temp_audio_path,
                similar_region_id=similar_region_id,
                video_weight=clamped_video_w,
                text_weight=text_w,
                bm25_weight=clamped_bm25_w,
                energy_curve=energy_curve,
                envelope_weight=clamped_env_w,
                target_impact_ms=target_impact_ms,
                min_duration_ms=min_duration_ms,
                max_duration_ms=max_duration_ms,
                pack_filter=pack.strip() if pack and pack.strip() else None,
                ucs_category=ucs_category.strip() if ucs_category and ucs_category.strip() else None,
                sample_rate_min=sample_rate_min,
                top_k=clamped_limit,
            )
            hits = ranker.search(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if temp_audio_path is not None and temp_audio_path.exists():
                temp_audio_path.unlink(missing_ok=True)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        serialized_hits = []
        for hit in hits:
            item = hit.to_dict()
            item["audio_url"] = f"/api/region/{hit.region_id}/audio"
            serialized_hits.append(item)

        return {
            "upload_id": resolved_upload_id,
            "video_url": f"/api/video/{resolved_upload_id}" if resolved_upload_id else None,
            "query_summary": {
                "text": clean_text,
                "has_video": video_path is not None,
                "has_audio": has_audio_upload,
                "similar_region_id": similar_region_id,
                "ucs_category": ucs_category,
                "start_s": start_s,
                "end_s": end_s,
                "video_weight": clamped_video_w,
                "bm25_weight": clamped_bm25_w,
                "envelope_weight": clamped_env_w,
                "target_impact_ms": target_impact_ms,
            },
            "elapsed_ms": elapsed_ms,
            "hits": serialized_hits,
        }

    # Range-Streamed Video & Region Audio
    @app.get("/api/video/{upload_id}")
    def api_stream_video(upload_id: str, request: Request) -> Response:
        video_path = _resolve_uploaded_video(uploads_dir, upload_registry, upload_id)
        media_type = VIDEO_MIME_BY_EXT.get(video_path.suffix.lower(), "application/octet-stream")
        return _range_file_response(video_path, request, media_type)

    @app.get("/api/region/{region_id}/audio")
    def api_stream_region_audio(region_id: int, request: Request) -> Response:
        wav_path = _ensure_cached_region_wav(active_store, region_cache_dir, region_id)
        return _range_file_response(wav_path, request, "audio/wav")

    # Export Artifacts (WAV Slice, Mixed Stem, REAPER RPP, FCPXML, Bundle ZIP, Muxed MP4)
    @app.post("/api/export")
    def api_export(payload: ExportRequestPayload) -> FileResponse:
        for layer in payload.layers:
            if active_store.get_region(layer.region_id) is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Region {layer.region_id} not found",
                )

        video_path: Path | None = None
        if payload.upload_id:
            video_path = _resolve_uploaded_video(uploads_dir, upload_registry, payload.upload_id)
        if payload.format == "muxed-mp4" and video_path is None:
            raise HTTPException(
                status_code=400,
                detail="muxed-mp4 export requires a valid upload_id referencing a loaded video clip",
            )

        spot_layers = [
            SpotLayer(
                region_id=layer.region_id,
                offset_ms=layer.offset_ms,
                gain_db=layer.gain_db,
                semitones=layer.semitones,
                trim_start_ms=layer.trim_start_ms,
                trim_end_ms=layer.trim_end_ms,
                name=layer.name,
                mute=layer.mute,
                fade_in_ms=layer.fade_in_ms,
                fade_out_ms=layer.fade_out_ms,
                target_impact_ms=layer.target_impact_ms,
            )
            for layer in payload.layers
        ]

        safe_name = _sanitize_project_name(payload.project_name)
        tmp_dir = Path(tempfile.mkdtemp(prefix="foleymatch_export_"))
        cleanup = BackgroundTask(shutil.rmtree, tmp_dir, True)

        try:
            if payload.format == "wav-slice":
                first = spot_layers[0]
                out_path = tmp_dir / f"{safe_name}_region_{first.region_id}.wav"
                export_wav_slice(
                    active_store,
                    first.region_id,
                    out_path,
                    trim_start_ms=first.trim_start_ms,
                    trim_end_ms=first.trim_end_ms,
                )
                media_type = "audio/wav"

            elif payload.format == "mixed-stem":
                out_path = tmp_dir / f"{safe_name}_mixed_48k.wav"
                export_mixed_stem(
                    active_store,
                    spot_layers,
                    out_path,
                    total_duration_ms=payload.total_duration_ms,
                    sample_rate=48000,
                    fps=payload.fps,
                )
                media_type = "audio/wav"

            elif payload.format == "reaper-rpp":
                out_path = tmp_dir / f"{safe_name}.rpp"
                export_reaper_rpp(
                    active_store,
                    spot_layers,
                    out_path,
                    project_name=safe_name,
                    fps=payload.fps,
                    video_path=video_path,
                    video_duration_ms=payload.total_duration_ms,
                )
                media_type = "text/plain; charset=utf-8"

            elif payload.format == "fcpxml":
                out_path = tmp_dir / f"{safe_name}.fcpxml"
                export_fcpxml(
                    active_store,
                    spot_layers,
                    out_path,
                    project_name=safe_name,
                    fps=payload.fps,
                    total_duration_ms=payload.total_duration_ms,
                    video_path=video_path,
                )
                media_type = "application/xml; charset=utf-8"

            elif payload.format == "bundle-zip":
                out_path = tmp_dir / f"{safe_name}_bundle.zip"
                export_bundle_zip(
                    active_store,
                    spot_layers,
                    out_path,
                    total_duration_ms=payload.total_duration_ms,
                    project_name=safe_name,
                    fps=payload.fps,
                    video_path=video_path,
                )
                media_type = "application/zip"

            elif payload.format == "muxed-mp4":
                assert video_path is not None
                out_path = tmp_dir / f"{safe_name}_spotted.mp4"
                export_muxed_mp4(
                    active_store,
                    spot_layers,
                    video_path,
                    out_path,
                    total_duration_ms=payload.total_duration_ms,
                )
                media_type = "video/mp4"

            else:
                raise HTTPException(status_code=400, detail=f"Unsupported export format: {payload.format}")

        except HTTPException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc

        return FileResponse(
            out_path,
            media_type=media_type,
            filename=out_path.name,
            background=cleanup,
        )

    return app
