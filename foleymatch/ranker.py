"""Hybrid multi-modal ranker fusing WeMM dense vector similarity with BM25 and metadata filters."""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from foleymatch.embedder import (
    DEFAULT_TEXT_QUERY_INSTRUCTION,
    DEFAULT_VIDEO_QUERY_INSTRUCTION,
)
from foleymatch.splitter import (
    compute_audio_rms_envelope,
    detect_audio_transient_peak_ms,
    read_audio_file,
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
    energy_curve: Sequence[dict[str, Any]] | Sequence[float] | None = None
    envelope_weight: float = 0.25
    envelope_max_lag_ratio: float = 0.25
    target_impact_ms: int | None = None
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
    envelope_score: float = 0.0
    envelope_lag_ms: int = 0
    transient_peak_ms: int | None = None
    recommended_offset_ms: int | None = None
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


def _resample_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 1D float64 array to target_len points."""
    n = int(arr.shape[0])
    if n == 0 or target_len <= 0:
        return np.zeros(max(0, target_len), dtype=np.float64)
    if n == target_len:
        return arr.astype(np.float64, copy=False)
    if n == 1:
        return np.full(target_len, float(arr[0]), dtype=np.float64)
    src_x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    return np.interp(dst_x, src_x, arr.astype(np.float64, copy=False))


def _extract_video_energy_curve(
    energy_curve: Sequence[dict[str, Any]] | Sequence[float] | None,
) -> tuple[np.ndarray, float]:
    """Parse detect_video_motion energy_curve dicts or float sequence into (values, duration_ms)."""
    if energy_curve is None:
        return np.zeros(0, dtype=np.float64), 0.0
    items = list(energy_curve)
    if not items:
        return np.zeros(0, dtype=np.float64), 0.0
    if isinstance(items[0], dict):
        times: list[float] = []
        vals: list[float] = []
        for item in items:
            if not isinstance(item, dict) or "energy" not in item:
                continue
            vals.append(float(item["energy"]))
            if "time_s" in item:
                times.append(float(item["time_s"]))
        if not vals:
            return np.zeros(0, dtype=np.float64), 0.0
        arr = np.asarray(vals, dtype=np.float64)
        dur_ms = 0.0
        if len(times) >= 2:
            dur_ms = max(0.0, (times[-1] - times[0]) * 1000.0)
        return arr, dur_ms
    arr = np.asarray(items, dtype=np.float64).reshape(-1)
    return arr, 0.0


def normalized_envelope_xcorr(
    video_curve: Sequence[dict[str, Any]] | Sequence[float] | np.ndarray,
    audio_envelope: Sequence[float] | np.ndarray,
    *,
    max_lag_ratio: float = 0.25,
) -> tuple[float, int]:
    """Compute normalized zero-mean cross-correlation (ZNCC) between video energy and audio RMS.

    Searches lags in ``[-max_lag, +max_lag]`` to capture shape fidelity under temporal lag.
    Positive lag indicates the audio RMS peak occurs later than the video energy peak.
    Returns ``(best_corr, best_lag_bins)`` with ``best_corr`` in ``[-1.0, 1.0]``.
    """
    if isinstance(video_curve, np.ndarray):
        v_raw = video_curve.astype(np.float64).reshape(-1)
    else:
        v_raw, _ = _extract_video_energy_curve(video_curve)
    a_raw = np.asarray(audio_envelope, dtype=np.float64).reshape(-1)

    if v_raw.size < 2 or a_raw.size < 2:
        return 0.0, 0
    if not np.all(np.isfinite(v_raw)) or not np.all(np.isfinite(a_raw)):
        return 0.0, 0

    n = max(16, min(128, max(int(v_raw.size), int(a_raw.size))))
    v = _resample_1d(v_raw, n)
    a = _resample_1d(a_raw, n)

    if float(np.std(v)) < 1e-8 or float(np.std(a)) < 1e-8:
        return 0.0, 0

    ratio = min(0.45, max(0.0, float(max_lag_ratio)))
    max_lag = min(n // 2 - 1, int(round(n * ratio)))
    min_overlap = max(4, n // 2)

    best_corr = -1.0
    best_obj = -2.0
    best_lag = 0

    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            v_seg = v[: n - lag]
            a_seg = a[lag:]
        else:
            v_seg = v[-lag:]
            a_seg = a[: n + lag]
        if v_seg.size < min_overlap:
            continue

        v0 = v_seg - float(np.mean(v_seg))
        a0 = a_seg - float(np.mean(a_seg))
        denom = float(np.linalg.norm(v0) * np.linalg.norm(a0))
        if denom < 1e-10:
            continue
        corr = float(np.clip(float(np.dot(v0, a0)) / denom, -1.0, 1.0))
        # Mild zero-lag tie-breaker keeps identical shape at zero shift ahead of shifted copies.
        lag_penalty = 0.02 * (abs(lag) / max(1, max_lag)) if max_lag > 0 else 0.0
        obj = corr - lag_penalty
        if obj > best_obj:
            best_obj = obj
            best_corr = corr
            best_lag = lag

    if best_obj < -1.5:
        return 0.0, 0
    return round(float(best_corr), 6), int(best_lag)


def _extract_region_rms_envelope(region: dict[str, Any], num_bins: int) -> np.ndarray:
    """Return a candidate region's RMS envelope from DuckDB cache, falling back to audio decode."""
    cached = region.get("rms_envelope")
    if isinstance(cached, (list, tuple, np.ndarray)) and len(cached) >= 2:
        try:
            arr = np.asarray(cached, dtype=np.float64).reshape(-1)
            if arr.size >= 2 and np.all(np.isfinite(arr)):
                return _resample_1d(arr, num_bins).astype(np.float32)
        except (TypeError, ValueError):
            pass
    try:
        audio_2d, sr, _ = read_audio_file(
            region["file_path"],
            start_ms=int(region["start_ms"]),
            end_ms=int(region["end_ms"]),
        )
        return compute_audio_rms_envelope(audio_2d, sr, num_bins=num_bins)
    except Exception:
        peaks = region.get("waveform_peaks") or []
        if not peaks:
            return np.zeros(num_bins, dtype=np.float32)
        return _resample_1d(np.asarray(peaks, dtype=np.float64), num_bins).astype(np.float32)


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
        env_w = min(1.0, max(0.0, float(request.envelope_weight)))
        use_vector = query_vec is not None
        use_bm25 = bool(text_clean)

        video_curve, video_curve_dur_ms = _extract_video_energy_curve(request.energy_curve)
        use_envelope = video_curve.size >= 2 and env_w > 0.0
        env_bins = max(16, min(128, int(video_curve.size))) if use_envelope else 0

        hits: list[SearchHit] = []
        for rid, region in regions_by_id.items():
            if not _passes_filters(region, request):
                continue
            v_score = vector_scores.get(rid, 0.0)
            b_norm = _normalize_bm25(bm25_raw_scores.get(rid, 0.0))

            if use_vector and use_bm25:
                base_score = (1.0 - bm25_w) * v_score + bm25_w * b_norm
            elif use_vector:
                base_score = v_score
            else:
                base_score = b_norm

            env_score = 0.0
            env_lag_ms = 0
            if use_envelope:
                audio_env = _extract_region_rms_envelope(region, env_bins)
                corr, lag_bins = normalized_envelope_xcorr(
                    video_curve,
                    audio_env,
                    max_lag_ratio=request.envelope_max_lag_ratio,
                )
                env_score = max(0.0, float(corr))
                ref_dur_ms = (
                    video_curve_dur_ms
                    if video_curve_dur_ms > 0.0
                    else float(max(1, int(region["duration_ms"])))
                )
                env_lag_ms = int(round(lag_bins * (ref_dur_ms / max(1, env_bins))))
                final_score = (1.0 - env_w) * base_score + env_w * env_score
            else:
                final_score = base_score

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
                    envelope_score=round(float(env_score), 6),
                    envelope_lag_ms=env_lag_ms,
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
        top_hits = hits[:top_k]

        if request.target_impact_ms is not None:
            target_ms = max(0, int(request.target_impact_ms))
            for hit in top_hits:
                try:
                    audio_2d, sr, _ = read_audio_file(
                        hit.file_path,
                        start_ms=hit.start_ms,
                        end_ms=hit.end_ms,
                    )
                    peak_ms, _ = detect_audio_transient_peak_ms(audio_2d, sr)
                    peak_int = int(round(peak_ms))
                    hit.transient_peak_ms = peak_int
                    hit.recommended_offset_ms = max(0, target_ms - peak_int)
                except Exception:
                    hit.transient_peak_ms = 0
                    hit.recommended_offset_ms = target_ms

        return top_hits


def hybrid_search(
    store: FoleyStore,
    embedder: Any | None,
    request: SearchRequest,
) -> list[SearchHit]:
    """Convenience functional wrapper around HybridRanker."""
    return HybridRanker(store, embedder).search(request)
