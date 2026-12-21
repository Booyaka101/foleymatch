"""Unit tests for visual motion-onset and scene-cut detection on silent MP4 clips."""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path

import av
import numpy as np
from scipy import ndimage

from foleymatch.motion import (
    compensate_frame_pair,
    crop_frame_roi,
    detect_video_motion,
    estimate_ego_motion,
    probe_video_info,
    slice_roi_events,
)


def _write_synthetic_silent_mp4(
    out_path: Path,
    *,
    num_frames: int = 72,
    fps: int = 24,
    impact_frame: int | None = 24,
    scene_cut_frame: int | None = 48,
) -> Path:
    """Create a real silent H.264 MP4 with optional localized impact and full-frame scene cut."""
    width, height = 160, 90
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)

        for i in range(num_frames):
            base_val = 200 if (scene_cut_frame is not None and i >= scene_cut_frame) else 30
            img = np.full((height, width, 3), base_val, dtype=np.uint8)
            if impact_frame is not None and impact_frame <= i < impact_frame + 3:
                # Localized high-contrast hit (~12% of frame area, not a full-frame scene cut).
                img[28:62, 60:100, :] = 245
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return out_path


def test_detect_video_motion_impact_and_scene_cut(tmp_path: Path) -> None:
    mp4 = _write_synthetic_silent_mp4(
        tmp_path / "action_test.mp4",
        num_frames=72,
        fps=24,
        impact_frame=24,  # t = 1.0s
        scene_cut_frame=48,  # t = 2.0s
    )
    info = probe_video_info(mp4)
    assert info["width"] == 160
    assert info["height"] == 90
    assert abs(info["fps"] - 24.0) < 0.1
    assert 2900 <= info["duration_ms"] <= 3100
    assert info["codec_name"] == "h264"

    result = detect_video_motion(mp4)
    assert result["duration_s"] >= 2.8
    assert len(result["energy_curve"]) > 10

    events = result["events"]
    impacts = [e for e in events if e["kind"] == "impact"]
    cuts = [e for e in events if e["kind"] == "scene_cut"]

    assert any(abs(e["time_s"] - 1.0) <= 0.25 for e in impacts), f"Expected impact ~1.0s, got {events}"
    assert any(abs(e["time_s"] - 2.0) <= 0.25 for e in cuts), f"Expected scene_cut ~2.0s, got {events}"


def test_detect_video_motion_static_video_returns_empty(tmp_path: Path) -> None:
    mp4 = _write_synthetic_silent_mp4(
        tmp_path / "static_test.mp4",
        num_frames=48,
        fps=24,
        impact_frame=None,
        scene_cut_frame=None,
    )
    result = detect_video_motion(mp4)
    assert result["events"] == []
    assert result["duration_s"] >= 1.8
    assert result["ego_compensated"] is True


def _make_textured_canvas(height: int = 180, width: int = 320) -> np.ndarray:
    """Create a rich deterministic multi-scale textured luma canvas for ego-motion tests."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    tex = (
        95.0
        + 35.0 * np.sin(2.0 * np.pi * xx / 29.0) * np.cos(2.0 * np.pi * yy / 23.0)
        + 25.0 * np.sin(2.0 * np.pi * (xx + yy) / 17.0)
        + 15.0 * (((xx.astype(np.int32) // 12) + (yy.astype(np.int32) // 12)) % 2)
    )
    return np.clip(tex, 15, 220).astype(np.uint8)


def _write_panning_mp4(
    out_path: Path,
    *,
    num_frames: int = 60,
    fps: int = 24,
    impact_frame: int | None = None,
    impact_box: tuple[int, int, int, int] = (96, 36, 128, 68),
) -> Path:
    """Create a silent H.264 MP4 with continuous camera pan + handheld jitter and optional hit."""
    width, height = 160, 90
    canvas = _make_textured_canvas(height=height + 80, width=width + 160)
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)

        for i in range(num_frames):
            # Smooth horizontal pan + handheld vertical/horizontal oscillation.
            cx = int(round(16 + i * 1.5 + 3.0 * np.sin(i * 0.7)))
            cy = int(round(28 + 3.0 * np.cos(i * 0.6)))
            crop = canvas[cy : cy + height, cx : cx + width]
            img = np.stack([crop, crop, crop], axis=2)

            if impact_frame is not None and impact_frame <= i < impact_frame + 3:
                x0, y0, x1, y1 = impact_box
                img[y0:y1, x0:x1, :] = 250

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return out_path


def test_estimate_ego_motion_subpixel_accuracy_and_compensation() -> None:
    canvas = _make_textured_canvas(160, 240).astype(np.float32) / 255.0
    prev = canvas[20:110, 30:190]
    true_dx, true_dy = 3.5, -2.25
    curr = ndimage.shift(prev, shift=(true_dy, true_dx), order=3, mode="nearest").astype(np.float32)

    est = estimate_ego_motion(prev, curr)
    assert est.applied is True
    assert abs(est.dx - true_dx) <= 0.35
    assert abs(est.dy - true_dy) <= 0.35

    fg_diff, _, valid_mask, _ = compensate_frame_pair(prev, curr)
    raw_med = float(np.median(np.abs(curr - prev)[valid_mask]))
    comp_med = float(np.median(fg_diff[valid_mask]))
    assert comp_med < raw_med * 0.15


def test_ego_motion_suppresses_panning_and_handheld_jitter(tmp_path: Path) -> None:
    mp4 = _write_panning_mp4(tmp_path / "handheld_pan_only.mp4", num_frames=60, fps=24, impact_frame=None)

    comp = detect_video_motion(mp4, compensate_ego_motion=True)
    assert comp["ego_compensated"] is True
    assert any(step["applied"] and step["magnitude"] > 0.5 for step in comp["ego_motion"])
    assert comp["events"] == [], f"Expected zero false events on pan-only clip, got {comp['events']}"


def test_ego_motion_isolates_localized_impact_and_slices_roi(tmp_path: Path) -> None:
    impact_box = (96, 36, 128, 68)  # x in [0.60, 0.80], y in [0.40, 0.76]
    mp4 = _write_panning_mp4(
        tmp_path / "handheld_pan_with_hit.mp4",
        num_frames=72,
        fps=24,
        impact_frame=24,  # t = 1.0s
        impact_box=impact_box,
    )

    result = detect_video_motion(mp4, compensate_ego_motion=True)
    impacts = [e for e in result["events"] if e["kind"] == "impact"]
    assert len(impacts) >= 1, f"Expected localized impact during camera pan, got {result['events']}"
    hit = min(impacts, key=lambda e: abs(e["time_s"] - 1.0))
    assert abs(hit["time_s"] - 1.0) <= 0.2
    assert hit["peak_frame"] is not None and abs(hit["peak_frame"] - 24) <= 4
    assert hit["roi"] is not None
    roi = hit["roi"]
    assert 0.45 <= roi["x"] <= 0.70
    assert 0.25 <= roi["y"] <= 0.50
    assert roi["w"] < 0.45 and roi["h"] < 0.55

    slices = slice_roi_events(mp4, events=[hit], padding_ratio=0.05, include_frames=True)
    assert len(slices) == 1
    sl = slices[0]
    assert sl.frames is not None
    assert sl.frames.ndim == 4 and sl.frames.shape[0] >= 1 and sl.frames.shape[3] == 3
    assert sl.frames.shape[1] < 90 and sl.frames.shape[2] < 160
    assert sl.start_s <= sl.peak_time_s <= sl.end_s

    cropped, box = crop_frame_roi(np.zeros((90, 160, 3), dtype=np.uint8), roi)
    assert cropped.shape[:2] == (box[3] - box[1], box[2] - box[0])


def test_static_constant_single_frame_and_tiny_frames_no_nan(tmp_path: Path) -> None:
    # 1. Constant-frame video produces zero events and strictly finite energy_curve
    const_mp4 = _write_synthetic_silent_mp4(
        tmp_path / "constant.mp4",
        num_frames=24,
        fps=24,
        impact_frame=None,
        scene_cut_frame=None,
    )
    res_const = detect_video_motion(const_mp4, compensate_ego_motion=True)
    assert res_const["events"] == []
    assert res_const["energy_curve"]
    assert all(math.isfinite(pt["energy"]) and pt["energy"] == 0.0 for pt in res_const["energy_curve"])

    # 2. Single-frame video returns cleanly with zero events and zero ROI slices
    one_mp4 = _write_synthetic_silent_mp4(
        tmp_path / "single_frame.mp4",
        num_frames=1,
        fps=24,
        impact_frame=None,
        scene_cut_frame=None,
    )
    res_one = detect_video_motion(one_mp4, compensate_ego_motion=True)
    assert res_one["events"] == []
    assert slice_roi_events(one_mp4, include_frames=True) == []

    # 3. Direct tiny frame inputs to estimate_ego_motion never raise or emit NaN
    for h, w in ((1, 1), (2, 2), (3, 3)):
        a = np.arange(h * w, dtype=np.float32).reshape(h, w) / max(1, h * w - 1)
        est = estimate_ego_motion(a, np.flip(a))
        assert est.applied is False
        assert math.isfinite(est.dx) and math.isfinite(est.dy) and math.isfinite(est.confidence)
