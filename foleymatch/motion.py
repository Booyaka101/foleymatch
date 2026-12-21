"""Deterministic ego-motion-compensated visual impact, ROI slicing, and scene-cut detection."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import av
import numpy as np
from scipy import ndimage, signal

from foleymatch.splitter import windows_safe_path


@dataclass(slots=True)
class EgoMotionEstimate:
    dx: float
    dy: float
    magnitude: float
    confidence: float
    applied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MotionEvent:
    time_s: float
    time_ms: int
    strength: float
    kind: str  # "impact" | "scene_cut"
    peak_frame: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    roi: dict[str, float] | None = None
    ego_shift: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ROIEventSlice:
    event_index: int
    kind: str
    peak_time_s: float
    peak_time_ms: int
    peak_frame: int
    start_s: float
    end_s: float
    strength: float
    roi: dict[str, float]
    pixel_box: tuple[int, int, int, int]
    ego_shift: dict[str, float]
    frames: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "event_index": self.event_index,
            "kind": self.kind,
            "peak_time_s": self.peak_time_s,
            "peak_time_ms": self.peak_time_ms,
            "peak_frame": self.peak_frame,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "strength": self.strength,
            "roi": dict(self.roi),
            "pixel_box": list(self.pixel_box),
            "ego_shift": dict(self.ego_shift),
        }
        if self.frames is not None:
            data["frame_shape"] = list(self.frames.shape)
        return data


def probe_video_info(video_path: str | Path) -> dict[str, Any]:
    """Probe basic video stream properties (width, height, fps, duration_ms, codec) via PyAV."""
    safe = windows_safe_path(video_path)
    with av.open(safe) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            raise ValueError(f"No video stream found in {video_path}")
        stream = v_streams[0]
        width = int(stream.width or 1920)
        height = int(stream.height or 1080)
        avg_rate = stream.average_rate or stream.guessed_rate
        fps = float(avg_rate) if avg_rate and float(avg_rate) > 0 else 24.0

        duration_s = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_s = float(container.duration) / float(av.time_base)

        if duration_s <= 0.0:
            # Fallback: count frames if container lacks duration header.
            frame_count = 0
            for _ in container.decode(stream):
                frame_count += 1
            duration_s = frame_count / fps if frame_count > 0 else 1.0

        return {
            "width": width,
            "height": height,
            "fps": round(fps, 4),
            "duration_s": round(duration_s, 4),
            "duration_ms": max(1, int(round(duration_s * 1000.0))),
            "codec_name": str(stream.codec_context.name or ""),
        }


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Fast L1 spatial edge magnitude (|dF/dx| + |dF/dy|) on downscaled luma frame."""
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return gx + gy


def _parabolic_peak_offset(v_prev: float, v_curr: float, v_next: float) -> float:
    """Sub-pixel 1D parabolic peak refinement clamped to [-0.5, 0.5]."""
    denom = v_prev - 2.0 * v_curr + v_next
    if abs(denom) < 1e-12:
        return 0.0
    offset = 0.5 * (v_prev - v_next) / denom
    return float(max(-0.5, min(0.5, offset)))


def _build_overlap_mask(shape: tuple[int, int], dx: float, dy: float) -> np.ndarray:
    """Build valid interior mask excluding newly uncovered border strips after warping."""
    h, w = shape
    margin_y = min(max(0, int(math.ceil(abs(dy))) + 2), max(0, h // 4))
    margin_x = min(max(0, int(math.ceil(abs(dx))) + 2), max(0, w // 4))
    mask = np.zeros((h, w), dtype=bool)
    mask[margin_y : h - margin_y, margin_x : w - margin_x] = True
    if not np.any(mask):
        mask[:, :] = True
    return mask


def _estimate_and_warp_pair(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    max_shift_ratio: float = 0.22,
    hann_window: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, EgoMotionEstimate]:
    """Estimate rigid camera translation via regularized 2D phase correlation and warp prev_gray.

    Returns ``(fg_diff, warped_prev, valid_mask, estimate)``. If warping does not reduce the
    median background residual (e.g. static camera or hard scene cut), falls back cleanly to
    zero shift so localized foreground impacts and scene cuts remain unattenuated.
    """
    h, w = prev_gray.shape
    raw_diff = np.abs(curr_gray - prev_gray)
    full_mask = np.ones((h, w), dtype=bool)
    zero_est = EgoMotionEstimate(dx=0.0, dy=0.0, magnitude=0.0, confidence=0.0, applied=False)

    if h < 4 or w < 4:
        return raw_diff, prev_gray, full_mask, zero_est

    if float(np.std(prev_gray)) < 1e-4 or float(np.std(curr_gray)) < 1e-4:
        return raw_diff, prev_gray, full_mask, zero_est

    win = hann_window if hann_window is not None else np.outer(np.hanning(h), np.hanning(w))
    p_win = (prev_gray.astype(np.float64) - float(np.mean(prev_gray))) * win
    c_win = (curr_gray.astype(np.float64) - float(np.mean(curr_gray))) * win

    f_prev = np.fft.rfft2(p_win)
    f_curr = np.fft.rfft2(c_win)
    cross = f_curr * np.conj(f_prev)
    cross_mag = np.abs(cross)
    peak_mag = float(np.max(cross_mag))
    if peak_mag < 1e-12:
        return raw_diff, prev_gray, full_mask, zero_est

    reg = 1e-3 * peak_mag + 1e-9
    corr = np.fft.irfft2(cross / (cross_mag + reg), s=(h, w))

    max_dy = max(1, min(h // 2 - 1, int(round(h * max_shift_ratio))))
    max_dx = max(1, min(w // 2 - 1, int(round(w * max_shift_ratio))))

    # Extract only valid candidate shift lags [-max_dy..+max_dy] x [-max_dx..+max_dx].
    y_indices = np.concatenate((np.arange(0, max_dy + 1), np.arange(h - max_dy, h)))
    x_indices = np.concatenate((np.arange(0, max_dx + 1), np.arange(w - max_dx, w)))
    sub_corr = corr[np.ix_(y_indices, x_indices)]

    flat_idx = int(np.argmax(sub_corr))
    sub_y, sub_x = divmod(flat_idx, sub_corr.shape[1])
    py = int(y_indices[sub_y])
    px = int(x_indices[sub_x])
    peak_val = float(corr[py, px])

    # Sub-pixel parabolic refinement around peak.
    off_y = _parabolic_peak_offset(
        float(corr[(py - 1) % h, px]),
        peak_val,
        float(corr[(py + 1) % h, px]),
    )
    off_x = _parabolic_peak_offset(
        float(corr[py, (px - 1) % w]),
        peak_val,
        float(corr[py, (px + 1) % w]),
    )

    signed_dy = (py - h if py > h // 2 else py) + off_y
    signed_dx = (px - w if px > w // 2 else px) + off_x
    magnitude = math.hypot(signed_dx, signed_dy)

    std_corr = float(np.std(sub_corr))
    psr = (peak_val - float(np.mean(sub_corr))) / max(std_corr, 1e-9)
    confidence = float(np.clip(psr / 12.0, 0.0, 1.0))

    if magnitude < 0.15:
        return raw_diff, prev_gray, full_mask, EgoMotionEstimate(
            dx=0.0,
            dy=0.0,
            magnitude=0.0,
            confidence=round(confidence, 4),
            applied=False,
        )

    warped_prev = ndimage.shift(
        prev_gray.astype(np.float32),
        shift=(signed_dy, signed_dx),
        order=3,
        mode="nearest",
    ).astype(np.float32, copy=False)
    np.clip(warped_prev, 0.0, 1.0, out=warped_prev)

    valid_mask = _build_overlap_mask((h, w), signed_dx, signed_dy)
    comp_diff = np.abs(curr_gray - warped_prev)

    # Validate against robust background median error so scene cuts are never suppressed.
    med_raw = float(np.median(raw_diff[valid_mask]))
    med_comp = float(np.median(comp_diff[valid_mask]))
    p70_raw = float(np.percentile(raw_diff[valid_mask], 70))
    p70_comp = float(np.percentile(comp_diff[valid_mask], 70))

    improved_median = med_raw > 1e-4 and med_comp < 0.88 * med_raw and (med_raw - med_comp) > 0.002
    improved_p70 = p70_raw > 1e-3 and p70_comp < 0.85 * p70_raw and (p70_raw - p70_comp) > 0.004
    if not (improved_median or improved_p70):
        return raw_diff, prev_gray, full_mask, EgoMotionEstimate(
            dx=round(signed_dx, 4),
            dy=round(signed_dy, 4),
            magnitude=round(magnitude, 4),
            confidence=round(confidence, 4),
            applied=False,
        )

    est = EgoMotionEstimate(
        dx=round(signed_dx, 4),
        dy=round(signed_dy, 4),
        magnitude=round(magnitude, 4),
        confidence=round(confidence, 4),
        applied=True,
    )
    return comp_diff, warped_prev, valid_mask, est


def estimate_ego_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    max_shift_ratio: float = 0.22,
) -> EgoMotionEstimate:
    """Estimate rigid global camera translation (dx, dy) between two grayscale frames."""
    _, _, _, est = _estimate_and_warp_pair(
        prev_gray,
        curr_gray,
        max_shift_ratio=max_shift_ratio,
    )
    return est


def compensate_frame_pair(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    max_shift_ratio: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, EgoMotionEstimate]:
    """Compensate global camera ego-motion and return foreground diff, warped prev, valid mask, estimate."""
    return _estimate_and_warp_pair(
        prev_gray,
        curr_gray,
        max_shift_ratio=max_shift_ratio,
    )


def localize_foreground_roi(
    fg_diff: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    padding_ratio: float = 0.08,
) -> dict[str, float] | None:
    """Localize the dominant foreground motion bounding box normalized to [0.0, 1.0]."""
    h, w = fg_diff.shape
    if h == 0 or w == 0:
        return None

    masked = fg_diff.astype(np.float64, copy=True)
    if valid_mask is not None:
        masked[~valid_mask] = 0.0

    smooth = ndimage.gaussian_filter(masked, sigma=1.0)
    if valid_mask is not None:
        smooth[~valid_mask] = 0.0

    active_vals = smooth[valid_mask] if valid_mask is not None else smooth.reshape(-1)
    if active_vals.size == 0:
        return None
    peak = float(np.max(active_vals))
    if peak < 0.03:
        return None

    threshold = max(0.05, float(np.percentile(active_vals, 92)), 0.35 * peak)
    binary = smooth >= threshold
    if not np.any(binary):
        binary = smooth >= (0.5 * peak)

    labeled, num_features = ndimage.label(binary)
    if num_features <= 0:
        return None

    comp_energies: list[tuple[int, float]] = []
    for comp_id in range(1, num_features + 1):
        comp_energy = float(np.sum(smooth[labeled == comp_id]))
        comp_energies.append((comp_id, comp_energy))
    comp_energies.sort(key=lambda item: -item[1])
    top_energy = comp_energies[0][1]
    keep_ids = {cid for cid, eng in comp_energies if eng >= 0.25 * top_energy}

    selected_mask = np.isin(labeled, list(keep_ids))
    ys, xs = np.nonzero(selected_mask)
    if ys.size == 0 or xs.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    pad = max(0.0, float(padding_ratio))
    box_w = (x1 - x0 + 1) / float(w)
    box_h = (y1 - y0 + 1) / float(h)
    pad_x = box_w * pad
    pad_y = box_h * pad

    nx0 = max(0.0, (x0 / float(w)) - pad_x)
    ny0 = max(0.0, (y0 / float(h)) - pad_y)
    nx1 = min(1.0, ((x1 + 1) / float(w)) + pad_x)
    ny1 = min(1.0, ((y1 + 1) / float(h)) + pad_y)

    return {
        "x": round(nx0, 4),
        "y": round(ny0, 4),
        "w": round(max(1.0 / w, nx1 - nx0), 4),
        "h": round(max(1.0 / h, ny1 - ny0), 4),
    }


def _roi_to_pixel_box(
    roi: dict[str, float] | None,
    width: int,
    height: int,
    *,
    padding_ratio: float = 0.0,
) -> tuple[int, int, int, int]:
    """Convert a normalized ROI dict to clamped pixel bounds (x0, y0, x1, y1)."""
    if roi is None:
        return 0, 0, max(1, int(width)), max(1, int(height))

    pad = max(0.0, float(padding_ratio))
    rx = float(roi.get("x", 0.0))
    ry = float(roi.get("y", 0.0))
    rw = float(roi.get("w", 1.0))
    rh = float(roi.get("h", 1.0))

    x0 = int(math.floor(max(0.0, rx - rw * pad) * width))
    y0 = int(math.floor(max(0.0, ry - rh * pad) * height))
    x1 = int(math.ceil(min(1.0, rx + rw + rw * pad) * width))
    y1 = int(math.ceil(min(1.0, ry + rh + rh * pad) * height))

    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(x0 + 1, min(width, x1))
    y1 = max(y0 + 1, min(height, y1))
    return x0, y0, x1, y1


def crop_frame_roi(
    frame: np.ndarray,
    roi: dict[str, float] | None,
    *,
    padding_ratio: float = 0.0,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop an (H, W) or (H, W, C) video frame to a normalized ROI box."""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    x0, y0, x1, y1 = _roi_to_pixel_box(roi, width, height, padding_ratio=padding_ratio)
    return frame[y0:y1, x0:x1], (x0, y0, x1, y1)


def _compute_event_window_bounds(
    energy: np.ndarray,
    timestamps: Sequence[float],
    peak_idx: int,
    threshold: float,
    *,
    max_before_s: float = 0.5,
    max_after_s: float = 1.0,
    duration_s: float = 0.0,
) -> tuple[float, float]:
    """Expand a detected peak index into local temporal [start_s, end_s] bounds."""
    n_steps = int(energy.shape[0])
    peak_t = float(timestamps[peak_idx + 1])

    lo = peak_idx
    while lo > 0 and energy[lo - 1] >= threshold and (peak_t - float(timestamps[lo])) <= max_before_s:
        lo -= 1
    hi = peak_idx
    while hi + 1 < n_steps and energy[hi + 1] >= threshold and (float(timestamps[hi + 2]) - peak_t) <= max_after_s:
        hi += 1

    start_s = float(timestamps[lo])
    end_s = float(timestamps[min(len(timestamps) - 1, hi + 1)])
    if end_s <= start_s:
        step_dt = (
            float(timestamps[peak_idx + 1] - timestamps[peak_idx])
            if peak_idx + 1 < len(timestamps)
            else 0.1
        )
        end_s = start_s + max(0.05, step_dt)
    if duration_s > 0.0:
        end_s = min(duration_s, end_s)
    return round(max(0.0, start_s), 4), round(max(start_s, end_s), 4)


def detect_video_motion(
    video_path: str | Path,
    *,
    sample_fps: float = 12.0,
    max_events: int = 12,
    start_s: float | None = None,
    end_s: float | None = None,
    compensate_ego_motion: bool = True,
    roi_padding: float = 0.08,
) -> dict[str, Any]:
    """Detect visual impact/action peaks, localized ROIs, and scene cuts on a silent video clip.

    Algorithm:
      1. Decode at ~12 fps, downscale to 160x90 grayscale float32 [0, 1].
      2. Optionally estimate and subtract global camera ego-motion via regularized 2D FFT
         phase correlation + sub-pixel parabolic refinement before foreground energy extraction.
      3. Compute per-step foreground global_flux, 95th-percentile local_impulse, and edge_flux
         on the valid overlapping interior region.
      4. Robust MAD z-score + half-wave onset derivative -> scipy.signal.find_peaks.
      5. Distinguish hard scene cuts from localized action impacts and extract normalized ROIs.
    """
    safe = windows_safe_path(video_path)
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    src_frame_indices: list[int] = []

    with av.open(safe) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            raise ValueError(f"No video stream found in {video_path}")
        stream = v_streams[0]
        avg_rate = stream.average_rate or stream.guessed_rate
        src_fps = float(avg_rate) if avg_rate and float(avg_rate) > 0 else 24.0
        stride = max(1, int(round(src_fps / max(1.0, float(sample_fps)))))

        duration_s = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_s = float(container.duration) / float(av.time_base)

        frame_idx = 0
        for frame in container.decode(stream):
            curr_idx = frame_idx
            take = (curr_idx % stride) == 0
            if frame.pts is not None and stream.time_base is not None:
                ts = float(frame.pts * stream.time_base)
            else:
                ts = curr_idx / src_fps
            frame_idx += 1

            if start_s is not None and ts < start_s:
                continue
            if end_s is not None and ts > end_s:
                break
            if not take:
                continue

            gray_frame = frame.reformat(width=160, height=90, format="gray")
            arr = gray_frame.to_ndarray().astype(np.float32) * (1.0 / 255.0)
            frames.append(arr)
            timestamps.append(ts)
            src_frame_indices.append(curr_idx)

    if duration_s <= 0.0:
        duration_s = (timestamps[-1] + (stride / src_fps)) if timestamps else 0.0

    if len(frames) < 2:
        return {
            "events": [],
            "energy_curve": [
                {"time_s": round(t, 4), "energy": 0.0} for t in timestamps
            ],
            "ego_motion": [],
            "ego_compensated": bool(compensate_ego_motion),
            "duration_s": round(duration_s, 4),
            "fps": round(src_fps, 4),
        }

    eff_fps = max(1.0, src_fps / float(stride))
    n_steps = len(frames) - 1
    global_flux = np.zeros(n_steps, dtype=np.float64)
    local_impulse = np.zeros(n_steps, dtype=np.float64)
    p80_diff = np.zeros(n_steps, dtype=np.float64)
    edge_flux = np.zeros(n_steps, dtype=np.float64)

    fg_diffs: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    ego_estimates: list[EgoMotionEstimate] = []
    hann_win = np.outer(np.hanning(frames[0].shape[0]), np.hanning(frames[0].shape[1]))

    prev_gray = frames[0]
    prev_grad = _gradient_magnitude(prev_gray)
    for idx in range(n_steps):
        curr_gray = frames[idx + 1]
        curr_grad = _gradient_magnitude(curr_gray)

        if compensate_ego_motion:
            fg_diff, warped_prev, valid_mask, ego_est = _estimate_and_warp_pair(
                prev_gray,
                curr_gray,
                hann_window=hann_win,
            )
            ref_grad = _gradient_magnitude(warped_prev) if ego_est.applied else prev_grad
        else:
            fg_diff = np.abs(curr_gray - prev_gray)
            valid_mask = np.ones(curr_gray.shape, dtype=bool)
            ego_est = EgoMotionEstimate(dx=0.0, dy=0.0, magnitude=0.0, confidence=0.0, applied=False)
            ref_grad = prev_grad

        valid_diff = fg_diff[valid_mask]
        grad_diff = np.abs(curr_grad - ref_grad)
        edge_mask = ndimage.binary_erosion(valid_mask, iterations=1) if ego_est.applied else valid_mask
        if not np.any(edge_mask):
            edge_mask = valid_mask

        global_flux[idx] = float(np.mean(valid_diff))
        local_impulse[idx] = float(np.percentile(valid_diff, 95))
        p80_diff[idx] = float(np.percentile(valid_diff, 80))
        edge_flux[idx] = float(np.mean(grad_diff[edge_mask]))

        fg_diffs.append(fg_diff)
        valid_masks.append(valid_mask)
        ego_estimates.append(ego_est)

        prev_gray = curr_gray
        prev_grad = curr_grad

    energy = 0.45 * global_flux + 0.35 * local_impulse + 0.20 * edge_flux
    max_energy = float(np.max(energy)) if energy.size else 0.0
    max_local = float(np.max(local_impulse)) if local_impulse.size else 0.0

    # Build normalized 0..1 energy curve for UI sparkline overlay and envelope reranking.
    curve_norm = (energy / max_energy) if max_energy > 1e-6 else np.zeros_like(energy)
    energy_curve = [
        {"time_s": round(float(timestamps[i + 1]), 4), "energy": round(float(curve_norm[i]), 4)}
        for i in range(n_steps)
    ]
    ego_motion_series = [
        {
            "time_s": round(float(timestamps[i + 1]), 4),
            "dx": ego_estimates[i].dx,
            "dy": ego_estimates[i].dy,
            "magnitude": ego_estimates[i].magnitude,
            "applied": ego_estimates[i].applied,
        }
        for i in range(n_steps)
    ]

    # Guard static or pure camera-pan videos so interpolation shimmer never triggers false impacts.
    if max_energy < 0.015 or (compensate_ego_motion and max_local < 0.055 and max_energy < 0.03):
        return {
            "events": [],
            "energy_curve": energy_curve,
            "ego_motion": ego_motion_series,
            "ego_compensated": bool(compensate_ego_motion),
            "duration_s": round(duration_s, 4),
            "fps": round(src_fps, 4),
        }

    median_e = float(np.median(energy))
    mad = float(np.median(np.abs(energy - median_e)))
    scale = 1.4826 * mad
    if scale < 1e-4:
        # Static background with rare sudden hits -> MAD can be 0; use std/range fallback.
        scale = max(float(np.std(energy)), 0.01)

    z = (energy - median_e) / (scale + 1e-6)
    onset = np.maximum(0.0, np.diff(z, prepend=z[0]))
    score = 0.5 * np.maximum(0.0, z) + 0.5 * onset

    min_dist = max(1, int(round(0.35 * eff_fps)))
    peaks, _ = signal.find_peaks(score, height=1.2, prominence=0.75, distance=min_dist)

    # Also catch an impact right on frame 1 (t=step 0) when score[0] is a clear spike.
    if n_steps >= 2 and score[0] >= 1.5 and score[0] > score[1] + 0.5:
        if peaks.size == 0 or peaks[0] >= min_dist:
            peaks = np.concatenate(([0], peaks))

    raw_events: list[MotionEvent] = []
    for p in peaks:
        p_idx = int(p)
        kind = (
            "scene_cut"
            if (global_flux[p_idx] > 0.22 and p80_diff[p_idx] > 0.18)
            else "impact"
        )
        # Filter residual sub-pixel pan shimmer that lacks meaningful foreground contrast.
        if kind == "impact" and local_impulse[p_idx] < 0.06:
            continue

        t_s = float(timestamps[p_idx + 1])
        ev_threshold = max(0.15 * float(energy[p_idx]), median_e + scale)
        ev_start_s, ev_end_s = _compute_event_window_bounds(
            energy,
            timestamps,
            p_idx,
            ev_threshold,
            duration_s=duration_s,
        )
        roi = (
            localize_foreground_roi(
                fg_diffs[p_idx],
                valid_masks[p_idx],
                padding_ratio=roi_padding,
            )
            if kind == "impact"
            else None
        )
        ego = ego_estimates[p_idx]
        raw_events.append(
            MotionEvent(
                time_s=round(t_s, 4),
                time_ms=max(0, int(round(t_s * 1000.0))),
                strength=round(float(score[p_idx]), 4),
                kind=kind,
                peak_frame=int(src_frame_indices[p_idx + 1]),
                start_s=ev_start_s,
                end_s=ev_end_s,
                roi=roi,
                ego_shift={"dx": ego.dx, "dy": ego.dy},
            )
        )

    # Keep top max_events by strength, returned in chronological order.
    raw_events.sort(key=lambda ev: -ev.strength)
    selected = raw_events[: max(1, int(max_events))]
    selected.sort(key=lambda ev: ev.time_s)

    return {
        "events": [ev.to_dict() for ev in selected],
        "energy_curve": energy_curve,
        "ego_motion": ego_motion_series,
        "ego_compensated": bool(compensate_ego_motion),
        "duration_s": round(duration_s, 4),
        "fps": round(src_fps, 4),
    }


def slice_roi_events(
    video_path: str | Path,
    *,
    events: Sequence[dict[str, Any]] | None = None,
    sample_fps: float = 12.0,
    max_events: int = 12,
    padding_ratio: float = 0.1,
    pre_roll_s: float = 0.15,
    post_roll_s: float = 0.35,
    include_scene_cuts: bool = False,
    include_frames: bool = False,
    compensate_ego_motion: bool = True,
) -> list[ROIEventSlice]:
    """Slice detected visual motion events into localized spatial ROIs and temporal windows.

    When ``include_frames=True``, decodes the video in one pass and attaches cropped RGB
    frame stacks ``(T, H_roi, W_roi, 3)`` for each localized event slice.
    """
    info = probe_video_info(video_path)
    width = int(info["width"])
    height = int(info["height"])
    fps = float(info["fps"])
    duration_s = float(info["duration_s"])

    if events is None:
        motion = detect_video_motion(
            video_path,
            sample_fps=sample_fps,
            max_events=max_events,
            compensate_ego_motion=compensate_ego_motion,
        )
        raw_events = list(motion["events"])
    else:
        raw_events = list(events)

    slices: list[ROIEventSlice] = []
    for idx, ev in enumerate(raw_events):
        kind = str(ev.get("kind", "impact"))
        if kind == "scene_cut" and not include_scene_cuts:
            continue
        peak_t = float(ev["time_s"])
        peak_ms = int(ev.get("time_ms", round(peak_t * 1000.0)))
        peak_frame = int(ev.get("peak_frame") if ev.get("peak_frame") is not None else round(peak_t * fps))

        ev_start = float(ev["start_s"]) if ev.get("start_s") is not None else peak_t
        ev_end = float(ev["end_s"]) if ev.get("end_s") is not None else peak_t
        win_start = max(0.0, min(ev_start, peak_t - max(0.0, float(pre_roll_s))))
        win_end = min(duration_s, max(ev_end, peak_t + max(0.0, float(post_roll_s))))
        if win_end <= win_start:
            win_end = min(duration_s, win_start + 1.0 / max(1.0, fps))

        roi = ev.get("roi") or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
        pixel_box = _roi_to_pixel_box(roi, width, height, padding_ratio=padding_ratio)
        ego_shift = dict(ev.get("ego_shift") or {"dx": 0.0, "dy": 0.0})

        slices.append(
            ROIEventSlice(
                event_index=idx,
                kind=kind,
                peak_time_s=round(peak_t, 4),
                peak_time_ms=peak_ms,
                peak_frame=peak_frame,
                start_s=round(win_start, 4),
                end_s=round(win_end, 4),
                strength=float(ev.get("strength", 0.0)),
                roi={
                    "x": round(pixel_box[0] / float(width), 4),
                    "y": round(pixel_box[1] / float(height), 4),
                    "w": round((pixel_box[2] - pixel_box[0]) / float(width), 4),
                    "h": round((pixel_box[3] - pixel_box[1]) / float(height), 4),
                },
                pixel_box=pixel_box,
                ego_shift=ego_shift,
            )
        )

    if not include_frames or not slices:
        return slices

    max_end = max(sl.end_s for sl in slices)
    buckets: list[list[np.ndarray]] = [[] for _ in slices]
    safe = windows_safe_path(video_path)
    with av.open(safe) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            return slices
        stream = v_streams[0]
        stride = max(1, int(round(fps / max(1.0, float(sample_fps)))))
        f_idx = 0
        for frame in container.decode(stream):
            take = (f_idx % stride) == 0
            if frame.pts is not None and stream.time_base is not None:
                ts = float(frame.pts * stream.time_base)
            else:
                ts = f_idx / fps
            f_idx += 1

            if ts > max_end + (1.0 / max(1.0, fps)):
                break
            if not take:
                continue

            rgb: np.ndarray | None = None
            for s_idx, sl in enumerate(slices):
                if sl.start_s <= ts <= sl.end_s:
                    if rgb is None:
                        rgb = frame.to_ndarray(format="rgb24")
                    x0, y0, x1, y1 = sl.pixel_box
                    buckets[s_idx].append(rgb[y0:y1, x0:x1].copy())

    for sl, cropped_list in zip(slices, buckets, strict=True):
        if cropped_list:
            sl.frames = np.stack(cropped_list, axis=0)
    return slices
