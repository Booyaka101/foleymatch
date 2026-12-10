"""Deterministic visual motion-onset and scene-cut detection for silent video clips."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
from scipy import signal

from foleymatch.splitter import windows_safe_path


@dataclass(slots=True)
class MotionEvent:
    time_s: float
    time_ms: int
    strength: float
    kind: str  # "impact" | "scene_cut"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def detect_video_motion(
    video_path: str | Path,
    *,
    sample_fps: float = 12.0,
    max_events: int = 12,
    start_s: float | None = None,
    end_s: float | None = None,
) -> dict[str, Any]:
    """Detect visual impact/action peaks and scene cuts on a silent video clip.

    Algorithm:
      1. Decode at ~12 fps, downscale to 160x90 grayscale float32 [0, 1].
      2. Compute per-step global_flux, 95th-percentile local_impulse, and edge_flux.
      3. Robust MAD z-score + half-wave onset derivative -> scipy.signal.find_peaks.
      4. Distinguish hard scene cuts from localized action impacts.
    """
    safe = windows_safe_path(video_path)
    frames: list[np.ndarray] = []
    timestamps: list[float] = []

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
            take = (frame_idx % stride) == 0
            if frame.pts is not None and stream.time_base is not None:
                ts = float(frame.pts * stream.time_base)
            else:
                ts = frame_idx / src_fps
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

    if duration_s <= 0.0:
        duration_s = (timestamps[-1] + (stride / src_fps)) if timestamps else 0.0

    if len(frames) < 2:
        return {
            "events": [],
            "energy_curve": [
                {"time_s": round(t, 4), "energy": 0.0} for t in timestamps
            ],
            "duration_s": round(duration_s, 4),
            "fps": round(src_fps, 4),
        }

    eff_fps = max(1.0, src_fps / float(stride))
    n_steps = len(frames) - 1
    global_flux = np.zeros(n_steps, dtype=np.float64)
    local_impulse = np.zeros(n_steps, dtype=np.float64)
    p80_diff = np.zeros(n_steps, dtype=np.float64)
    edge_flux = np.zeros(n_steps, dtype=np.float64)

    prev_gray = frames[0]
    prev_grad = _gradient_magnitude(prev_gray)
    for idx in range(n_steps):
        curr_gray = frames[idx + 1]
        curr_grad = _gradient_magnitude(curr_gray)
        diff = np.abs(curr_gray - prev_gray)

        global_flux[idx] = float(np.mean(diff))
        local_impulse[idx] = float(np.percentile(diff, 95))
        p80_diff[idx] = float(np.percentile(diff, 80))
        edge_flux[idx] = float(np.mean(np.abs(curr_grad - prev_grad)))

        prev_gray = curr_gray
        prev_grad = curr_grad

    energy = 0.45 * global_flux + 0.35 * local_impulse + 0.20 * edge_flux
    max_energy = float(np.max(energy)) if energy.size else 0.0

    # Build normalized 0..1 energy curve for UI sparkline overlay.
    curve_norm = (energy / max_energy) if max_energy > 1e-6 else np.zeros_like(energy)
    energy_curve = [
        {"time_s": round(float(timestamps[i + 1]), 4), "energy": round(float(curve_norm[i]), 4)}
        for i in range(n_steps)
    ]

    # Guard completely static videos so floating-point noise never triggers false impacts.
    if max_energy < 0.015:
        return {
            "events": [],
            "energy_curve": energy_curve,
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
        t_s = float(timestamps[p_idx + 1])
        kind = (
            "scene_cut"
            if (global_flux[p_idx] > 0.22 and p80_diff[p_idx] > 0.18)
            else "impact"
        )
        raw_events.append(
            MotionEvent(
                time_s=round(t_s, 4),
                time_ms=max(0, int(round(t_s * 1000.0))),
                strength=round(float(score[p_idx]), 4),
                kind=kind,
            )
        )

    # Keep top max_events by strength, returned in chronological order.
    raw_events.sort(key=lambda ev: -ev.strength)
    selected = raw_events[: max(1, int(max_events))]
    selected.sort(key=lambda ev: ev.time_s)

    return {
        "events": [ev.to_dict() for ev in selected],
        "energy_curve": energy_curve,
        "duration_s": round(duration_s, 4),
        "fps": round(src_fps, 4),
    }
