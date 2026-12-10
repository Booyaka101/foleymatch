"""Unit tests for visual motion-onset and scene-cut detection on silent MP4 clips."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from foleymatch.motion import detect_video_motion, probe_video_info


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
