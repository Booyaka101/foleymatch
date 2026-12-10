"""Hybrid multi-modal ranker fusing WeMM dense vector similarity with BM25 and metadata filters."""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from foleymatch.embedder import (
    DEFAULT_TEXT_QUERY_INSTRUCTION,
    DEFAULT_VIDEO_QUERY_INSTRUCTION,
)
from foleymatch.store import FoleyStore


@dataclass(slots=True)
class SearchRequest:
    text: str | None = None
    video_path: str | Path | None = None
    video_start_s: float | None = None
    video_end_s: float | None = None
    audio_path: str | Path | None = None
    audio_start_ms: int | None = None
    audio_end_ms: int | None = None
    similar_region_id: int | None = None
    video_weight: float = 0.7
    text_weight: float = 0.3
    audio_weight: float = 1.0
    bm25_weight: float = 0.25
    min_duration_ms: int | None = None
    max_duration_ms: int | None = None
    pack_filter: str | None = None
    ucs_category: str | None = None
    sample_rate_min: int | None = None
    top_k: int = 20
    use_query_instructions: bool = True
    video_instruction: str | None = None
    text_instruction: str | None = None


@dataclass(slots=True)
class SearchHit:
    region_id: int
    file_id: int
    file_path: str
    filename: str
    pack: str
    ucs_tokens: list[str]
    start_ms: int
    end_ms: int
    duration_ms: int
    sample_rate: int
    channels: int
    subtype: str
    bit_depth: int | None
    peak_dbfs: float
    lufs_approx: float
    spectral_centroid_hz: float
    transient_density: float
    waveform_peaks: list[float] = field(default_factory=list)
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    license_file: str | None = None
    license_id: int | None = None
    ucs_category: str | None = None
    cat_id: str | None = None
    bwf_meta: dict[str, Any] = field(default_factory=dict)
    sibling_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[0]
    arr = arr.reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_bm25(raw_score: float, k_sat: float = 1.5) -> float:
    """Smooth bounded normalization mapping raw BM25 scores into [0.0, 1.0)."""
    if raw_score <= 0.0:
        return 0.0
    return float(raw_score / (raw_score + k_sat))


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


def _passes_filters(region: dict[str, Any], req: SearchRequest) -> bool:
    duration_ms = int(region["duration_ms"])
    if req.min_duration_ms is not None and duration_ms < int(req.min_duration_ms):
        return False
    if req.max_duration_ms is not None and duration_ms > int(req.max_duration_ms):
        return False
    if req.pack_filter:
        if str(region["pack"]).strip().lower() != req.pack_filter.strip().lower():
            return False
    if req.ucs_category:
        reg_cat = str(region.get("ucs_category") or "").strip().lower()
        if reg_cat != req.ucs_category.strip().lower():
            return False
    if req.sample_rate_min is not None and int(region["sample_rate"]) < int(req.sample_rate_min):
        return False
    return True


class HybridRanker:
    """Fuses video/text/audio/similar-region dense embeddings with BM25 and audio filters."""

    def __init__(self, store: FoleyStore, embedder: Any | None = None) -> None:
        self.store = store
        self.embedder = embedder

    def _build_query_vector(self, request: SearchRequest) -> np.ndarray | None:
        text_clean = request.text.strip() if request.text else ""
        has_video = request.video_path is not None
        has_audio = request.audio_path is not None
        has_similar = request.similar_region_id is not None
        has_text = bool(text_clean)

        if not (has_video or has_audio or has_similar or has_text):
            raise ValueError(
                "SearchRequest requires at least one of text, video_path, audio_path, or similar_region_id"
            )

        if self.embedder is None and (has_video or has_audio):
            raise RuntimeError("An embedder is required for video or audio similarity search")

        weighted_vecs: list[tuple[float, np.ndarray]] = []

        if has_similar:
            sim_vec = self.store.get_region_vector(int(request.similar_region_id))  # type: ignore[arg-type]
            if sim_vec is None:
                raise KeyError(
                    f"Region ID {request.similar_region_id} vector not found in index"
                )
            weighted_vecs.append((max(0.0, float(request.audio_weight)), _normalize_vector(sim_vec)))

        if has_video and self.embedder is not None:
            v_kwargs: dict[str, Any] = {
                "start_s": request.video_start_s,
                "end_s": request.video_end_s,
                "use_audio": False,
            }
            if request.use_query_instructions and _supports_kwarg(
                self.embedder.embed_video_file, "instruction"
            ):
                v_kwargs["instruction"] = (
                    request.video_instruction
                    if request.video_instruction is not None
                    else DEFAULT_VIDEO_QUERY_INSTRUCTION
                )
            v_vec = self.embedder.embed_video_file(request.video_path, **v_kwargs)
            weighted_vecs.append((max(0.0, float(request.video_weight)), _normalize_vector(v_vec)))

        if has_audio and self.embedder is not None:
            a_vec = self.embedder.embed_audio_file(
                request.audio_path,
                start_ms=request.audio_start_ms,
                end_ms=request.audio_end_ms,
            )
            weighted_vecs.append((max(0.0, float(request.audio_weight)), _normalize_vector(a_vec)))

        if has_text and self.embedder is not None:
            t_kwargs: dict[str, Any] = {}
            if request.use_query_instructions and _supports_kwarg(
                self.embedder.embed_text, "instruction"
            ):
                t_kwargs["instruction"] = (
                    request.text_instruction
                    if request.text_instruction is not None
                    else DEFAULT_TEXT_QUERY_INSTRUCTION
                )
            t_vec = self.embedder.embed_text([text_clean], **t_kwargs)
            t_weight = (
                max(0.0, float(request.text_weight))
                if (has_video or has_audio or has_similar)
                else 1.0
            )
            weighted_vecs.append((t_weight, _normalize_vector(t_vec)))

        if not weighted_vecs:
            return None

        total_w = sum(w for w, _ in weighted_vecs)
        if total_w <= 1e-12:
            fused = np.mean([v for _, v in weighted_vecs], axis=0)
        else:
            fused = np.zeros_like(weighted_vecs[0][1], dtype=np.float32)
            for w, v in weighted_vecs:
                fused += (w / total_w) * v
        return _normalize_vector(fused)

    def search(self, request: SearchRequest) -> list[SearchHit]:
        """Execute hybrid dense + BM25 search with deterministic post-filtering."""
        top_k = max(1, int(request.top_k))
        candidate_limit = max(120, top_k * 8)

        query_vec = self._build_query_vector(request)
        vector_scores: dict[int, float] = {}
        if query_vec is not None:
            for rid, sim in self.store.search_vector(query_vec, limit=candidate_limit):
                vector_scores[rid] = float(sim)

        text_clean = request.text.strip() if request.text else ""
        bm25_raw_scores: dict[int, float] = {}
        if text_clean:
            for rid, raw in self.store.search_bm25(text_clean, limit=candidate_limit):
                bm25_raw_scores[rid] = float(raw)

        candidate_ids = set(vector_scores.keys()) | set(bm25_raw_scores.keys())
        if not candidate_ids:
            return []

        # In Find Similar mode, omit the seed region itself when other regions exist.
        if (
            request.similar_region_id is not None
            and len(candidate_ids) > 1
            and int(request.similar_region_id) in candidate_ids
        ):
            candidate_ids.discard(int(request.similar_region_id))

        regions_by_id = self.store.get_regions(candidate_ids)

        bm25_w = min(1.0, max(0.0, float(request.bm25_weight)))
        use_vector = query_vec is not None
        use_bm25 = bool(text_clean)

        hits: list[SearchHit] = []
        for rid, region in regions_by_id.items():
            if not _passes_filters(region, request):
                continue
            v_score = vector_scores.get(rid, 0.0)
            b_norm = _normalize_bm25(bm25_raw_scores.get(rid, 0.0))

            if use_vector and use_bm25:
                final_score = (1.0 - bm25_w) * v_score + bm25_w * b_norm
            elif use_vector:
                final_score = v_score
            else:
                final_score = b_norm

            hits.append(
                SearchHit(
                    region_id=int(region["region_id"]),
                    file_id=int(region["file_id"]),
                    file_path=str(region["file_path"]),
                    filename=str(region["filename"]),
                    pack=str(region["pack"]),
                    ucs_tokens=list(region["ucs_tokens"]),
                    start_ms=int(region["start_ms"]),
                    end_ms=int(region["end_ms"]),
                    duration_ms=int(region["duration_ms"]),
                    sample_rate=int(region["sample_rate"]),
                    channels=int(region["channels"]),
                    subtype=str(region["subtype"]),
                    bit_depth=region["bit_depth"],
                    peak_dbfs=float(region["peak_dbfs"]),
                    lufs_approx=float(region["lufs_approx"]),
                    spectral_centroid_hz=float(region["spectral_centroid_hz"]),
                    transient_density=float(region["transient_density"]),
                    waveform_peaks=list(region["waveform_peaks"]),
                    score=round(float(final_score), 6),
                    vector_score=round(float(v_score), 6),
                    bm25_score=round(float(b_norm), 6),
                    license_file=region["license_path"],
                    license_id=region["license_id"],
                    ucs_category=region.get("ucs_category"),
                    cat_id=region.get("cat_id"),
                    bwf_meta=dict(region.get("bwf_meta") or {}),
                    sibling_count=int(region.get("sibling_count", 1)),
                )
            )

        hits.sort(
            key=lambda h: (-h.score, -h.vector_score, -h.bm25_score, h.region_id)
        )
        return hits[:top_k]


def hybrid_search(
    store: FoleyStore,
    embedder: Any | None,
    request: SearchRequest,
) -> list[SearchHit]:
    """Convenience functional wrapper around HybridRanker."""
    return HybridRanker(store, embedder).search(request)
