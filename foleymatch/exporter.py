"""Lossless WAV slicing, 48kHz/24-bit mixdown, REAPER RPP, FCPXML v1.10, muxed MP4, and ZIP bundles."""

from __future__ import annotations

import math
import re
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import av
import numpy as np
import soundfile as sf
from scipy import signal

from foleymatch.motion import probe_video_info
from foleymatch.splitter import (
    detect_audio_transient_peak_ms,
    read_audio_file,
    windows_safe_path,
)
from foleymatch.store import FoleyStore

_LOSSLESS_WAV_SUBTYPES: frozenset[str] = frozenset(
    {"PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}
)
_MP4_STREAM_COPY_CODECS: frozenset[str] = frozenset({"h264", "hevc", "mpeg4", "av1"})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(slots=True)
class SpotLayer:
    region_id: int
    offset_ms: int = 0
    gain_db: float = 0.0
    semitones: float = 0.0
    trim_start_ms: int = 0
    trim_end_ms: int | None = None
    name: str | None = None
    mute: bool = False
    fade_in_ms: int = 10
    fade_out_ms: int = 10
    target_impact_ms: int | None = None


@dataclass(slots=True)
class TransientAlignment:
    """Result of aligning an SFX layer's peak transient onset to a video impact frame."""

    layer: SpotLayer
    target_impact_ms: int
    target_frame: int | None
    audio_transient_ms: float
    confidence: float
    offset_ms: int
    trim_start_ms: int
    residual_ms: float


def _sanitize_filename(name: str, fallback: str = "export") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name.strip()).strip("._")
    return cleaned or fallback


def _require_region(store: FoleyStore, region_id: int) -> dict[str, Any]:
    region = store.get_region(int(region_id))
    if region is None:
        raise KeyError(f"Region ID {region_id} not found in store")
    return region


def _resolve_slice_bounds_ms(
    region: dict[str, Any],
    trim_start_ms: int = 0,
    trim_end_ms: int | None = None,
) -> tuple[int, int]:
    """Resolve region-relative trim offsets into absolute source-file millisecond bounds."""
    reg_start = int(region["start_ms"])
    reg_end = int(region["end_ms"])
    reg_dur = max(1, reg_end - reg_start)

    rel_start = max(0, min(reg_dur - 1, int(trim_start_ms)))
    rel_end = reg_dur if trim_end_ms is None else max(rel_start + 1, min(reg_dur, int(trim_end_ms)))
    return reg_start + rel_start, reg_start + rel_end


def detect_region_transient_peak_ms(
    store: FoleyStore,
    region_id: int,
    *,
    trim_start_ms: int = 0,
    trim_end_ms: int | None = None,
) -> tuple[float, float]:
    """Detect the primary peak transient onset (ms relative to trimmed clip start) for a region."""
    region = _require_region(store, region_id)
    abs_start_ms, abs_end_ms = _resolve_slice_bounds_ms(
        region,
        trim_start_ms=trim_start_ms,
        trim_end_ms=trim_end_ms,
    )
    audio_2d, src_sr, _ = read_audio_file(
        region["file_path"],
        start_ms=abs_start_ms,
        end_ms=abs_end_ms,
    )
    return detect_audio_transient_peak_ms(audio_2d, src_sr)


def compute_transient_alignment(
    store: FoleyStore,
    layer: SpotLayer,
    impact_time_ms: int | None = None,
    *,
    impact_frame: int | None = None,
    fps: float | None = None,
    snap_to_frame: bool = False,
) -> TransientAlignment:
    """Align a SpotLayer so its audio peak transient onset lands directly on a visual impact frame.

    When the clip's transient peak occurs later than ``impact_time_ms``, timeline offset is clamped
    to 0 ms and ``trim_start_ms`` is advanced proportionally so the transient still hits on frame.
    """
    if impact_frame is not None and fps is not None and fps > 0.0:
        resolved_frame: int | None = max(0, int(impact_frame))
        target_ms = int(round(resolved_frame * 1000.0 / float(fps)))
    elif impact_time_ms is not None:
        raw_target_ms = max(0, int(impact_time_ms))
        if snap_to_frame and fps is not None and fps > 0.0:
            resolved_frame = max(0, int(round(raw_target_ms * float(fps) / 1000.0)))
            target_ms = int(round(resolved_frame * 1000.0 / float(fps)))
        else:
            resolved_frame = (
                max(0, int(round(raw_target_ms * float(fps) / 1000.0)))
                if (fps is not None and fps > 0.0)
                else None
            )
            target_ms = raw_target_ms
    else:
        raise ValueError("Specify either impact_time_ms or (impact_frame and fps)")

    region = _require_region(store, layer.region_id)
    abs_start_ms, abs_end_ms = _resolve_slice_bounds_ms(
        region,
        trim_start_ms=layer.trim_start_ms,
        trim_end_ms=layer.trim_end_ms,
    )
    slice_dur_ms = max(1, abs_end_ms - abs_start_ms)

    audio_2d, src_sr, _ = read_audio_file(
        region["file_path"],
        start_ms=abs_start_ms,
        end_ms=abs_end_ms,
    )
    raw_peak_ms, confidence = detect_audio_transient_peak_ms(audio_2d, src_sr)
    playrate = 2.0 ** (float(layer.semitones) / 12.0)
    played_peak_ms = raw_peak_ms / playrate

    desired_offset = float(target_ms) - played_peak_ms
    new_trim_start = int(layer.trim_start_ms)
    if desired_offset >= 0.0:
        new_offset_ms = int(round(desired_offset))
        effective_hit_ms = new_offset_ms + played_peak_ms
    else:
        # Advance clip trim_start_ms when pre-roll exceeds target impact time.
        new_offset_ms = 0
        trim_advance_src = int(round((-desired_offset) * playrate))
        max_advance = max(0, slice_dur_ms - 10)
        applied_advance = min(max_advance, max(0, trim_advance_src))
        new_trim_start = int(layer.trim_start_ms) + applied_advance
        effective_hit_ms = max(0.0, played_peak_ms - (applied_advance / playrate))

    aligned_layer = replace(
        layer,
        offset_ms=new_offset_ms,
        trim_start_ms=new_trim_start,
        target_impact_ms=None,
    )
    residual = round(effective_hit_ms - float(target_ms), 3)
    return TransientAlignment(
        layer=aligned_layer,
        target_impact_ms=target_ms,
        target_frame=resolved_frame,
        audio_transient_ms=round(played_peak_ms, 3),
        confidence=confidence,
        offset_ms=new_offset_ms,
        trim_start_ms=new_trim_start,
        residual_ms=residual,
    )


def align_layer_to_impact(
    store: FoleyStore,
    layer: SpotLayer,
    impact_time_ms: int | None = None,
    *,
    impact_frame: int | None = None,
    fps: float | None = None,
    snap_to_frame: bool = False,
) -> SpotLayer:
    """Return a copy of ``layer`` aligned by its audio peak transient onset to an impact frame."""
    return compute_transient_alignment(
        store,
        layer,
        impact_time_ms,
        impact_frame=impact_frame,
        fps=fps,
        snap_to_frame=snap_to_frame,
    ).layer


def align_layers_to_motion_events(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    events: Sequence[dict[str, Any]],
    *,
    fps: float | None = None,
    snap_to_frame: bool = True,
    include_scene_cuts: bool = False,
) -> list[TransientAlignment]:
    """Align a sequence of SpotLayers to chronological visual motion impact events."""
    candidates = [
        ev for ev in events if include_scene_cuts or str(ev.get("kind", "impact")) == "impact"
    ]
    if not candidates:
        candidates = list(events)
    if not candidates:
        raise ValueError("No motion events available for transient alignment")

    results: list[TransientAlignment] = []
    for idx, layer in enumerate(layers):
        ev = candidates[idx % len(candidates)]
        ev_frame = ev.get("peak_frame")
        ev_ms = int(ev.get("time_ms", round(float(ev.get("time_s", 0.0)) * 1000.0)))
        results.append(
            compute_transient_alignment(
                store,
                layer,
                impact_time_ms=ev_ms,
                impact_frame=int(ev_frame) if (ev_frame is not None and snap_to_frame and fps) else None,
                fps=fps,
                snap_to_frame=snap_to_frame,
            )
        )
    return results


def _resolve_spot_layers(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    *,
    fps: float | None = None,
) -> list[SpotLayer]:
    """Resolve any SpotLayers that request automatic transient-peak impact alignment."""
    resolved: list[SpotLayer] = []
    for layer in layers:
        if layer.target_impact_ms is not None and not layer.mute:
            resolved.append(
                align_layer_to_impact(
                    store,
                    layer,
                    impact_time_ms=layer.target_impact_ms,
                    fps=fps,
                    snap_to_frame=fps is not None,
                )
            )
        else:
            resolved.append(layer)
    return resolved


def _ensure_stereo(audio_2d: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel audio array (samples, ch) to stereo (samples, 2)."""
    if audio_2d.ndim == 1:
        return np.stack([audio_2d, audio_2d], axis=1)
    ch = audio_2d.shape[1]
    if ch == 2:
        return audio_2d
    if ch == 1:
        return np.repeat(audio_2d, 2, axis=1)
    left = np.mean(audio_2d[:, 0::2], axis=1, dtype=np.float32)
    right = np.mean(audio_2d[:, 1::2], axis=1, dtype=np.float32)
    return np.stack([left, right], axis=1)


def _resample_varispeed(
    audio_stereo: np.ndarray,
    src_sr: int,
    target_sr: int,
    semitones: float,
) -> np.ndarray:
    """Resample and varispeed pitch-shift deterministically via scipy.signal.resample_poly."""
    playrate = 2.0 ** (float(semitones) / 12.0)
    ratio = float(target_sr) / (float(src_sr) * playrate)
    if abs(ratio - 1.0) < 1e-6:
        return audio_stereo.astype(np.float32, copy=False)

    frac = Fraction(ratio).limit_denominator(256)
    up, down = max(1, frac.numerator), max(1, frac.denominator)
    resampled = signal.resample_poly(audio_stereo, up=up, down=down, axis=0)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _apply_equal_power_fades(
    audio_stereo: np.ndarray,
    sample_rate: int,
    fade_in_ms: int = 10,
    fade_out_ms: int = 10,
) -> np.ndarray:
    """Apply smooth equal-power de-click fades at clip edges."""
    n_samples = int(audio_stereo.shape[0])
    if n_samples < 4 or (fade_in_ms <= 0 and fade_out_ms <= 0):
        return audio_stereo

    out = audio_stereo.copy()
    if fade_in_ms > 0:
        n_in = min(n_samples // 2, int(round(fade_in_ms * sample_rate / 1000.0)))
        if n_in > 1:
            curve = np.sin(np.linspace(0.0, math.pi * 0.5, n_in, dtype=np.float32))[:, None]
            out[:n_in] *= curve
    if fade_out_ms > 0:
        n_out = min(n_samples // 2, int(round(fade_out_ms * sample_rate / 1000.0)))
        if n_out > 1:
            curve = np.cos(np.linspace(0.0, math.pi * 0.5, n_out, dtype=np.float32))[:, None]
            out[-n_out:] *= curve
    return out


def _apply_peak_limiter(stereo: np.ndarray, ceiling_dbfs: float = -0.3) -> np.ndarray:
    """Smooth peak limiter preventing digital clipping while preserving clean dynamics."""
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak <= ceiling or peak <= 1e-12:
        return stereo

    knee = ceiling * 0.85
    mag = np.abs(stereo)
    sign = np.sign(stereo)
    over = mag > knee
    limited = stereo.copy()
    excess = (mag[over] - knee) / max(ceiling - knee, 1e-6)
    limited[over] = sign[over] * (knee + (ceiling - knee) * np.tanh(excess))
    final_peak = float(np.max(np.abs(limited)))
    if final_peak > ceiling:
        limited *= ceiling / final_peak
    return limited.astype(np.float32, copy=False)


def _fps_to_rational_rate(fps: float) -> Fraction:
    """Convert a float FPS into a standard rational frame rate (preserving NTSC rates)."""
    val = float(fps) if fps and float(fps) > 0 else 24.0
    if abs(val - 23.976) < 0.01:
        return Fraction(24000, 1001)
    if abs(val - 29.97) < 0.01:
        return Fraction(30000, 1001)
    if abs(val - 59.94) < 0.01:
        return Fraction(60000, 1001)
    return Fraction(val).limit_denominator(1001)


def _video_stream_rate(in_v: Any, fallback_fps: float) -> Fraction:
    raw_rate = getattr(in_v, "average_rate", None) or getattr(in_v, "guessed_rate", None)
    if raw_rate is not None and 0 < float(raw_rate) <= 240.0:
        return Fraction(raw_rate).limit_denominator(100_000)
    return _fps_to_rational_rate(fallback_fps)


def render_mixed_stem_array(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    *,
    total_duration_ms: int | None = None,
    sample_rate: int = 48_000,
    clamp_to_duration: bool = False,
    fps: float | None = None,
) -> np.ndarray:
    """Render multi-layer spotted SFX mixdown into a peak-limited float32 stereo array."""
    resolved_layers = _resolve_spot_layers(store, layers, fps=fps)
    target_sr = int(sample_rate)
    rendered: list[tuple[int, np.ndarray]] = []
    target_frames = (
        int(round(max(0, total_duration_ms) * target_sr / 1000.0))
        if total_duration_ms is not None
        else 0
    )
    max_end_frame = target_frames

    for layer in resolved_layers:
        if layer.mute:
            continue
        region = _require_region(store, layer.region_id)
        abs_start_ms, abs_end_ms = _resolve_slice_bounds_ms(
            region,
            trim_start_ms=layer.trim_start_ms,
            trim_end_ms=layer.trim_end_ms,
        )
        audio_2d, src_sr, _ = read_audio_file(
            region["file_path"],
            start_ms=abs_start_ms,
            end_ms=abs_end_ms,
        )
        stereo = _ensure_stereo(audio_2d)
        processed = _resample_varispeed(stereo, src_sr, target_sr, layer.semitones)
        processed = _apply_equal_power_fades(
            processed,
            target_sr,
            fade_in_ms=max(0, int(layer.fade_in_ms)),
            fade_out_ms=max(0, int(layer.fade_out_ms)),
        )
        gain_lin = float(10.0 ** (float(layer.gain_db) / 20.0))
        processed = processed * gain_lin

        offset_frame = max(0, int(round(int(layer.offset_ms) * target_sr / 1000.0)))
        end_frame = offset_frame + processed.shape[0]
        if not clamp_to_duration:
            max_end_frame = max(max_end_frame, end_frame)
        rendered.append((offset_frame, processed))

    if clamp_to_duration and target_frames > 0:
        final_frames = target_frames
    else:
        final_frames = max_end_frame if max_end_frame > 0 else max(1, int(round(0.1 * target_sr)))

    mix = np.zeros((final_frames, 2), dtype=np.float32)
    for offset_frame, clip in rendered:
        if offset_frame >= final_frames:
            continue
        end_frame = min(final_frames, offset_frame + clip.shape[0])
        if end_frame > offset_frame:
            mix[offset_frame:end_frame] += clip[: end_frame - offset_frame]

    return _apply_peak_limiter(mix, ceiling_dbfs=-0.3)


def export_wav_slice(
    store: FoleyStore,
    region_id: int,
    out_path: str | Path,
    *,
    trim_start_ms: int = 0,
    trim_end_ms: int | None = None,
) -> Path:
    """Export one lossless WAV region slice preserving native source sample rate and bit depth."""
    region = _require_region(store, region_id)
    abs_start_ms, abs_end_ms = _resolve_slice_bounds_ms(region, trim_start_ms, trim_end_ms)

    audio_2d, sample_rate, subtype = read_audio_file(
        region["file_path"],
        start_ms=abs_start_ms,
        end_ms=abs_end_ms,
    )
    out_subtype = subtype if subtype.upper() in _LOSSLESS_WAV_SUBTYPES else "PCM_24"

    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(windows_safe_path(dest), audio_2d, sample_rate, subtype=out_subtype, format="WAV")
    return dest


def export_mixed_stem(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    out_path: str | Path,
    *,
    total_duration_ms: int | None = None,
    sample_rate: int = 48_000,
    fps: float | None = None,
) -> Path:
    """Render multi-layer spotted SFX mixdown to 48kHz stereo 24-bit WAV with peak limiting."""
    mix = render_mixed_stem_array(
        store,
        layers,
        total_duration_ms=total_duration_ms,
        sample_rate=sample_rate,
        fps=fps,
    )
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(windows_safe_path(dest), mix, int(sample_rate), subtype="PCM_24", format="WAV")
    return dest


def export_muxed_mp4(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    video_path: str | Path,
    out_path: str | Path,
    *,
    total_duration_ms: int | None = None,
    sample_rate: int = 48_000,
    audio_bitrate: int = 192_000,
) -> Path:
    """Mux reference video (lossless stream-copy when MP4-compatible) + 48kHz stereo AAC mixdown."""
    vid_path = Path(video_path).resolve()
    if not vid_path.is_file():
        raise FileNotFoundError(f"Reference video not found: {vid_path}")

    vid_info = probe_video_info(vid_path)
    target_ms = int(total_duration_ms) if total_duration_ms is not None else int(vid_info["duration_ms"])
    target_sr = int(sample_rate)
    resolved_layers = _resolve_spot_layers(store, layers, fps=float(vid_info["fps"]))

    mix_stereo = render_mixed_stem_array(
        store,
        resolved_layers,
        total_duration_ms=target_ms,
        sample_rate=target_sr,
        clamp_to_duration=True,
    )

    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    with av.open(windows_safe_path(vid_path), mode="r") as in_c:
        in_v_streams = [s for s in in_c.streams if s.type == "video"]
        if not in_v_streams:
            raise ValueError(f"No video stream in {vid_path}")
        in_v = in_v_streams[0]
        codec_name = str(in_v.codec_context.name or "").lower()
        can_stream_copy = codec_name in _MP4_STREAM_COPY_CODECS

        with av.open(windows_safe_path(dest), mode="w", options={"movflags": "+faststart"}) as out_c:
            if can_stream_copy:
                out_v = out_c.add_stream_from_template(in_v)
            else:
                rate = _video_stream_rate(in_v, float(vid_info["fps"]))
                out_v = out_c.add_stream("libx264", rate=rate)
                out_v.width = int(in_v.width or vid_info["width"])
                out_v.height = int(in_v.height or vid_info["height"])
                out_v.pix_fmt = "yuv420p"
                out_tb = Fraction(rate.denominator, rate.numerator)
                out_v.time_base = out_tb
                out_v.codec_context.time_base = out_tb

            out_a = out_c.add_stream("aac", rate=target_sr, layout="stereo")
            out_a.bit_rate = int(audio_bitrate)

            # 1. Mux video stream (zero-loss packet copy for H.264/HEVC/AV1/MPEG4).
            if can_stream_copy:
                for pkt in in_c.demux(in_v):
                    if pkt.dts is None:
                        continue
                    pkt.stream = out_v
                    out_c.mux(pkt)
            else:
                # Rescale input PTS into the encoder timebase so VP9/MKV millisecond
                # timestamps never stretch output duration across mismatched timebases.
                first_pts_s: float | None = None
                last_out_pts: int | None = None
                for frame_idx, frame in enumerate(in_c.decode(in_v)):
                    reformatted = frame.reformat(
                        width=out_v.width,
                        height=out_v.height,
                        format="yuv420p",
                    )
                    if frame.pts is not None and in_v.time_base is not None:
                        ts_s = float(frame.pts * in_v.time_base)
                        if first_pts_s is None:
                            first_pts_s = ts_s
                        scaled_pts = int(round(max(0.0, ts_s - first_pts_s) / float(out_tb)))
                    else:
                        scaled_pts = frame_idx
                    if last_out_pts is not None and scaled_pts <= last_out_pts:
                        scaled_pts = last_out_pts + 1
                    reformatted.pts = scaled_pts
                    reformatted.time_base = out_tb
                    last_out_pts = scaled_pts
                    for pkt in out_v.encode(reformatted):
                        out_c.mux(pkt)
                for pkt in out_v.encode(None):
                    out_c.mux(pkt)

            # 2. Encode and mux 48kHz stereo planar float32 audio to AAC.
            frame_size = int(out_a.codec_context.frame_size or 1024)
            total_samples = int(mix_stereo.shape[0])
            audio_tb = Fraction(1, target_sr)
            cursor = 0
            while cursor < total_samples:
                end = min(total_samples, cursor + frame_size)
                chunk = mix_stereo[cursor:end]
                if chunk.shape[0] < frame_size:
                    pad = np.zeros((frame_size - chunk.shape[0], 2), dtype=np.float32)
                    chunk = np.concatenate([chunk, pad], axis=0)
                planar = np.ascontiguousarray(chunk.T, dtype=np.float32)
                aframe = av.AudioFrame.from_ndarray(planar, format="fltp", layout="stereo")
                aframe.sample_rate = target_sr
                aframe.pts = cursor
                aframe.time_base = audio_tb
                for pkt in out_a.encode(aframe):
                    out_c.mux(pkt)
                cursor += frame_size

            for pkt in out_a.encode(None):
                out_c.mux(pkt)

    return dest


def _reaper_source_tag(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".flac":
        return "FLAC"
    if ext == ".ogg":
        return "VORBIS"
    if ext == ".mp3":
        return "MP3"
    return "WAVE"


def _escape_rpp_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _rpp_guid(seed: str) -> str:
    return "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, seed)).upper() + "}"


def export_reaper_rpp(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    out_path: str | Path,
    *,
    project_name: str = "FoleyMatch_Export",
    fps: float = 24.0,
    video_path: str | Path | None = None,
    video_duration_ms: int | None = None,
) -> Path:
    """Write a REAPER .rpp project with optional Track 1 reference video and spotted audio items."""
    proj_fps = float(fps)
    vid_info: dict[str, Any] | None = None
    resolved_video: Path | None = None
    if video_path is not None:
        resolved_video = Path(video_path).resolve()
        if resolved_video.is_file():
            try:
                vid_info = probe_video_info(resolved_video)
                proj_fps = float(vid_info["fps"])
            except Exception:
                vid_info = None

    lines: list[str] = [
        '<REAPER_PROJECT 0.1 "7.0/win64" 1700000000',
        "  RIPPLE 0",
        "  GROUPOVERRIDE 0 0 0",
        "  AUTOXFADE 129",
        "  SAMPLERATE 48000 0 0",
        "  TEMPO 120 4 4",
        "  NOTES 0 2",
        f"    |FoleyMatch Project: {project_name}",
        f"    |Frame Rate: {proj_fps:.3f} fps",
        "  >",
    ]

    # Track 1: Reference Video when provided.
    if resolved_video is not None:
        vid_dur_ms = (
            int(video_duration_ms)
            if video_duration_ms is not None
            else int(vid_info["duration_ms"]) if vid_info else 5000
        )
        vid_len_s = max(0.1, vid_dur_ms / 1000.0)
        vid_str = str(resolved_video)
        lines.extend(
            [
                "  <TRACK",
                '    NAME "Reference Video"',
                "    VOLPAN 1.000000 0.000000 -1 -1 1",
                "    MUTESOLO 0 0 0",
                "    ISBUS 0 0",
                "    <ITEM",
                "      POSITION 0.000000",
                "      SNAPOFFS 0.000000",
                f"      LENGTH {vid_len_s:.6f}",
                "      LOOP 0",
                "      MUTE 0",
                "      SOFFS 0.000000",
                "      PLAYRATE 1.000000 1 0.000000 -1 0 0.002500",
                "      VOLPAN 1.000000 0.000000 1.000000 -1.000000",
                f"      IGUID {_rpp_guid(f'vid-item-{vid_str}')}",
                f"      GUID {_rpp_guid(f'vid-take-{vid_str}')}",
                f'      NAME "{_escape_rpp_string(resolved_video.name)}"',
                "      <SOURCE VIDEO",
                f'        FILE "{_escape_rpp_string(vid_str)}"',
                "      >",
                "    >",
                "  >",
            ]
        )

    aligned_layers = _resolve_spot_layers(store, layers, fps=proj_fps)
    for idx, layer in enumerate(aligned_layers, start=1):
        region = _require_region(store, layer.region_id)
        abs_start_ms, abs_end_ms = _resolve_slice_bounds_ms(
            region,
            trim_start_ms=layer.trim_start_ms,
            trim_end_ms=layer.trim_end_ms,
        )
        playrate = 2.0 ** (float(layer.semitones) / 12.0)
        source_dur_s = max(0.001, (abs_end_ms - abs_start_ms) / 1000.0)
        played_len_s = source_dur_s / playrate
        position_s = max(0.0, float(layer.offset_ms) / 1000.0)
        soffs_s = max(0.0, float(abs_start_ms) / 1000.0)
        fade_in_s = max(0.0, float(layer.fade_in_ms) / 1000.0)
        fade_out_s = max(0.0, float(layer.fade_out_ms) / 1000.0)
        vol_lin = float(10.0 ** (float(layer.gain_db) / 20.0))
        mute_flag = 1 if layer.mute else 0
        track_name = layer.name or f"Foley {idx} - {Path(region['filename']).stem}"
        source_path = str(Path(region["file_path"]).resolve())
        src_tag = _reaper_source_tag(source_path)

        lines.extend(
            [
                "  <TRACK",
                f'    NAME "{_escape_rpp_string(track_name)}"',
                "    VOLPAN 1.000000 0.000000 -1 -1 1",
                f"    MUTESOLO {mute_flag} 0 0",
                "    ISBUS 0 0",
                "    <ITEM",
                f"      POSITION {position_s:.6f}",
                "      SNAPOFFS 0.000000",
                f"      LENGTH {played_len_s:.6f}",
                "      LOOP 0",
                f"      MUTE {mute_flag}",
                f"      FADEIN 1 {fade_in_s:.6f} 0 1 0 0",
                f"      FADEOUT 1 {fade_out_s:.6f} 0 1 0 0",
                f"      SOFFS {soffs_s:.6f}",
                f"      PLAYRATE {playrate:.6f} 0 0.000000 -1 0 0.002500",
                f"      VOLPAN {vol_lin:.6f} 0.000000 1.000000 -1.000000",
                f"      IGUID {_rpp_guid(f'item-{idx}-{layer.region_id}-{layer.offset_ms}')}",
                f"      GUID {_rpp_guid(f'take-{idx}-{layer.region_id}-{layer.offset_ms}')}",
                f'      NAME "{_escape_rpp_string(region["filename"])}"',
                f"      <SOURCE {src_tag}",
                f'        FILE "{_escape_rpp_string(source_path)}"',
                "      >",
                "    >",
                "  >",
            ]
        )

    lines.append(">")
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def _ms_to_rational(ms: float, timescale: int = 48_000) -> str:
    """Format milliseconds as an exact FCPXML rational time string (e.g. '24000/48000s')."""
    ticks = max(0, int(round(float(ms) * timescale / 1000.0)))
    if ticks == 0:
        return "0s"
    return f"{ticks}/{timescale}s"


def _fps_to_frame_duration(fps: float) -> str:
    rate = _fps_to_rational_rate(max(1.0, float(fps)))
    return f"{rate.denominator}/{rate.numerator}s"


def export_fcpxml(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    out_path: str | Path,
    *,
    project_name: str = "FoleyMatch_Export",
    fps: float = 24.0,
    total_duration_ms: int | None = None,
    video_path: str | Path | None = None,
) -> Path:
    """Write a DaVinci Resolve / Premiere FCPXML v1.10 timeline (with optional video spine)."""
    fcpxml = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(fcpxml, "resources")

    vid_width, vid_height = 1920, 1080
    seq_fps = float(fps)
    vid_dur_ms: int | None = None
    resolved_video: Path | None = None
    if video_path is not None:
        resolved_video = Path(video_path).resolve()
        if resolved_video.is_file():
            try:
                vinfo = probe_video_info(resolved_video)
                vid_width = int(vinfo["width"])
                vid_height = int(vinfo["height"])
                seq_fps = float(vinfo["fps"])
                vid_dur_ms = int(vinfo["duration_ms"])
            except Exception:
                vid_dur_ms = total_duration_ms or 5000

    frame_dur = _fps_to_frame_duration(seq_fps)
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{vid_height}p{int(round(seq_fps))}",
            "frameDuration": frame_dur,
            "width": str(vid_width),
            "height": str(vid_height),
        },
    )

    next_asset_num = 2
    video_asset_id: str | None = None
    if resolved_video is not None:
        video_asset_id = f"r{next_asset_num}"
        next_asset_num += 1
        v_asset = ET.SubElement(
            resources,
            "asset",
            {
                "id": video_asset_id,
                "name": resolved_video.stem,
                "start": "0s",
                "duration": _ms_to_rational(vid_dur_ms or 5000),
                "hasVideo": "1",
                "format": "r1",
            },
        )
        ET.SubElement(
            v_asset,
            "media-rep",
            {
                "kind": "original-media",
                "src": resolved_video.as_uri(),
            },
        )

    aligned_layers = _resolve_spot_layers(store, layers, fps=seq_fps)
    resolved_layers: list[tuple[SpotLayer, dict[str, Any], int, int, str]] = []
    asset_id_by_path: dict[str, str] = {}
    max_end_ms = float(max(total_duration_ms or 0, vid_dur_ms or 0))

    for layer in aligned_layers:
        if layer.mute:
            continue
        region = _require_region(store, layer.region_id)
        abs_start_ms, abs_end_ms = _resolve_slice_bounds_ms(
            region,
            trim_start_ms=layer.trim_start_ms,
            trim_end_ms=layer.trim_end_ms,
        )
        file_path = str(Path(region["file_path"]).resolve())
        if file_path not in asset_id_by_path:
            asset_id = f"r{next_asset_num}"
            next_asset_num += 1
            asset_id_by_path[file_path] = asset_id

            full_dur_ms = max(abs_end_ms, int(region["end_ms"]))
            try:
                info = sf.info(windows_safe_path(file_path))
                if info.samplerate > 0 and info.frames > 0:
                    full_dur_ms = int(round(info.frames * 1000.0 / info.samplerate))
            except Exception:
                pass

            asset_el = ET.SubElement(
                resources,
                "asset",
                {
                    "id": asset_id,
                    "name": Path(file_path).stem,
                    "start": "0s",
                    "duration": _ms_to_rational(full_dur_ms),
                    "hasAudio": "1",
                    "audioSources": "1",
                    "audioChannels": str(int(region["channels"])),
                    "audioRate": str(int(region["sample_rate"])),
                },
            )
            ET.SubElement(
                asset_el,
                "media-rep",
                {
                    "kind": "original-media",
                    "src": Path(file_path).as_uri(),
                },
            )
        else:
            asset_id = asset_id_by_path[file_path]

        playrate = 2.0 ** (float(layer.semitones) / 12.0)
        played_dur_ms = max(1.0, (abs_end_ms - abs_start_ms) / playrate)
        max_end_ms = max(max_end_ms, float(layer.offset_ms) + played_dur_ms)
        resolved_layers.append((layer, region, abs_start_ms, abs_end_ms, asset_id))

    if max_end_ms <= 0.0:
        max_end_ms = 1000.0

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", {"name": "FoleyMatch Exports"})
    project = ET.SubElement(event, "project", {"name": project_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": _ms_to_rational(max_end_ms),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    if video_asset_id is not None and resolved_video is not None:
        spine_container = ET.SubElement(
            spine,
            "asset-clip",
            {
                "ref": video_asset_id,
                "name": resolved_video.stem,
                "offset": "0s",
                "start": "0s",
                "duration": _ms_to_rational(vid_dur_ms or max_end_ms),
                "format": "r1",
            },
        )
    else:
        spine_container = ET.SubElement(
            spine,
            "gap",
            {
                "name": "Foley Timeline",
                "offset": "0s",
                "duration": _ms_to_rational(max_end_ms),
                "start": "0s",
            },
        )

    for lane_idx, (layer, region, abs_start_ms, abs_end_ms, asset_id) in enumerate(
        resolved_layers, start=1
    ):
        playrate = 2.0 ** (float(layer.semitones) / 12.0)
        source_dur_ms = max(1.0, float(abs_end_ms - abs_start_ms))
        played_dur_ms = max(1.0, source_dur_ms / playrate)
        clip_name = layer.name or region["filename"]

        clip_el = ET.SubElement(
            spine_container,
            "asset-clip",
            {
                "ref": asset_id,
                "lane": str(-lane_idx),
                "name": clip_name,
                "offset": _ms_to_rational(max(0, layer.offset_ms)),
                "start": _ms_to_rational(abs_start_ms),
                "duration": _ms_to_rational(played_dur_ms),
            },
        )
        if abs(float(layer.gain_db)) > 1e-4:
            ET.SubElement(clip_el, "adjust-volume", {"amount": f"{float(layer.gain_db):.2f}dB"})
        if abs(float(layer.semitones)) > 1e-4:
            tmap = ET.SubElement(clip_el, "timeMap")
            ET.SubElement(tmap, "timept", {"time": "0s", "value": "0s", "interp": "linear"})
            ET.SubElement(
                tmap,
                "timept",
                {
                    "time": _ms_to_rational(played_dur_ms),
                    "value": _ms_to_rational(source_dur_ms),
                    "interp": "linear",
                },
            )
        marker_text = (
            f"FoleyMatch Region #{region['region_id']} | Pack: {region['pack']} | "
            f"Rate: {region['sample_rate']}Hz"
        )
        ET.SubElement(
            clip_el,
            "marker",
            {
                "start": _ms_to_rational(abs_start_ms),
                "duration": "1/48000s",
                "value": marker_text,
            },
        )

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"

    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(full_xml, encoding="utf-8")
    return dest


def build_licenses_ledger(
    store: FoleyStore,
    region_ids: Sequence[int],
    out_path: str | Path | None = None,
) -> str:
    """Build LICENSES_USED.txt ledger with per-file attribution and unique license texts."""
    seen_regions: set[int] = set()
    attributions: list[dict[str, Any]] = []
    unique_licenses: dict[str, dict[str, Any]] = {}

    for rid in region_ids:
        rid_int = int(rid)
        if rid_int in seen_regions:
            continue
        seen_regions.add(rid_int)
        region = _require_region(store, rid_int)
        lic = store.get_license(int(region["file_id"]))
        attributions.append(
            {
                "region_id": rid_int,
                "filename": region["filename"],
                "pack": region["pack"],
                "file_path": region["file_path"],
                "start_ms": region["start_ms"],
                "end_ms": region["end_ms"],
                "license_path": lic["license_path"] if lic else "None discovered in pack tree",
            }
        )
        if lic is not None and lic["sha256"] not in unique_licenses:
            unique_licenses[lic["sha256"]] = lic

    lines: list[str] = [
        "FOLEYMATCH LICENSES_USED LEDGER",
        "=" * 72,
        "",
        "EXPORTED AUDIO REGIONS & ATTRIBUTION",
        "-" * 72,
    ]
    for item in attributions:
        lines.append(
            f"- Region #{item['region_id']} | {item['filename']} "
            f"[{item['start_ms']}ms - {item['end_ms']}ms]"
        )
        lines.append(f"  Pack:    {item['pack']}")
        lines.append(f"  Source:  {item['file_path']}")
        lines.append(f"  License: {item['license_path']}")

    lines.extend(["", "BUNDLED LICENSE TEXTS", "-" * 72])
    if not unique_licenses:
        lines.append(
            "No LICENSE, EULA, or README files were discovered in the indexed source directories."
        )
    else:
        for idx, lic in enumerate(unique_licenses.values(), start=1):
            lines.extend(
                [
                    "",
                    f"[License #{idx}] {lic['license_path']}",
                    f"Pack Root: {lic['pack_root']}",
                    "~" * 72,
                    lic["license_text"],
                    "~" * 72,
                ]
            )

    text = "\n".join(lines).rstrip() + "\n"
    if out_path is not None:
        dest = Path(out_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    return text


def export_bundle_zip(
    store: FoleyStore,
    layers: Sequence[SpotLayer],
    out_path: str | Path,
    *,
    total_duration_ms: int | None = None,
    project_name: str = "FoleyMatch_Export",
    fps: float = 24.0,
    video_path: str | Path | None = None,
) -> Path:
    """Create a complete ZIP bundle containing WAV slices, 48kHz mixdown, RPP, FCPXML, and licenses."""
    if not layers:
        raise ValueError("Cannot export bundle with zero layers")

    resolved_fps = float(fps)
    if video_path is not None and Path(video_path).is_file():
        try:
            resolved_fps = float(probe_video_info(video_path)["fps"])
        except Exception:
            pass
    aligned_layers = _resolve_spot_layers(store, layers, fps=resolved_fps)

    safe_proj = _sanitize_filename(project_name, fallback="FoleyMatch_Export")
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="foleymatch_bundle_") as tmp_dir:
        tmp = Path(tmp_dir)
        slices_dir = tmp / "slices"
        slices_dir.mkdir(parents=True, exist_ok=True)

        files_to_zip: list[tuple[Path, str]] = []
        for idx, layer in enumerate(aligned_layers, start=1):
            region = _require_region(store, layer.region_id)
            stem = _sanitize_filename(Path(region["filename"]).stem, fallback=f"region_{layer.region_id}")
            slice_name = f"{idx:02d}_{stem}_r{layer.region_id}.wav"
            slice_path = export_wav_slice(
                store,
                layer.region_id,
                slices_dir / slice_name,
                trim_start_ms=layer.trim_start_ms,
                trim_end_ms=layer.trim_end_ms,
            )
            files_to_zip.append((slice_path, f"slices/{slice_name}"))

        mix_path = export_mixed_stem(
            store,
            aligned_layers,
            tmp / f"{safe_proj}_mix_48k_24bit.wav",
            total_duration_ms=total_duration_ms,
        )
        files_to_zip.append((mix_path, mix_path.name))

        rpp_path = export_reaper_rpp(
            store,
            aligned_layers,
            tmp / f"{safe_proj}.rpp",
            project_name=project_name,
            fps=resolved_fps,
            video_path=video_path,
            video_duration_ms=total_duration_ms,
        )
        files_to_zip.append((rpp_path, rpp_path.name))

        fcpxml_path = export_fcpxml(
            store,
            aligned_layers,
            tmp / f"{safe_proj}.fcpxml",
            project_name=project_name,
            fps=resolved_fps,
            total_duration_ms=total_duration_ms,
            video_path=video_path,
        )
        files_to_zip.append((fcpxml_path, fcpxml_path.name))

        ledger_path = tmp / "LICENSES_USED.txt"
        build_licenses_ledger(store, [layer.region_id for layer in aligned_layers], out_path=ledger_path)
        files_to_zip.append((ledger_path, "LICENSES_USED.txt"))

        with zipfile.ZipFile(windows_safe_path(dest), mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for src_file, arcname in files_to_zip:
                zf.write(windows_safe_path(src_file), arcname=arcname)

    return dest
