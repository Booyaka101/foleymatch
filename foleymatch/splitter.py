"""Deterministic audio discovery, RMS silence splitting, MIR extraction, and license discovery."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy import signal

from foleymatch.metadata import UCS_CATSHORT_MAP, extract_audio_metadata

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3"}
)
DEFAULT_MAX_REGION_MS: int = 25_000
DEFAULT_OVERLAP_MS: int = 2_000
DEFAULT_WAVEFORM_POINTS: int = 120
DEFAULT_RMS_ENVELOPE_BINS: int = 64

_SUBTYPE_BIT_DEPTH: dict[str, int] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}

_LICENSE_PREFIXES: tuple[str, ...] = ("license", "licence", "eula", "readme")
_TOKEN_SPLIT_RE = re.compile(r"[_\-\s./\\()\[\],;:+]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


class AudioScanError(RuntimeError):
    """Raised when an audio file is corrupt, empty, or unreadable."""


@dataclass(slots=True)
class DiscoveredLicense:
    license_path: str
    pack_root: str
    license_text: str
    sha256: str


@dataclass(slots=True)
class RegionMetadata:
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
    rms_envelope: list[float] = field(default_factory=list)


@dataclass(slots=True)
class AudioFileScan:
    file_path: str
    filename: str
    pack: str
    sha256: str
    file_size: int
    mtime_ns: int
    sample_rate: int
    channels: int
    subtype: str
    bit_depth: int | None
    duration_ms: int
    ucs_tokens: list[str]
    license: DiscoveredLicense | None
    regions: list[RegionMetadata]
    ucs_category: str | None = None
    cat_id: str | None = None
    bwf_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SkippedFile:
    file_path: str
    reason: str


def windows_safe_path(path: str | Path) -> str:
    """Return an OS-safe path string, applying \\\\?\\ prefix for long Windows paths."""
    resolved = Path(path).resolve()
    raw = str(resolved)
    if os.name == "nt" and len(raw) >= 240 and not raw.startswith("\\\\?\\"):
        if raw.startswith("\\\\"):
            return "\\\\?\\UNC\\" + raw.lstrip("\\")
        return "\\\\?\\" + raw
    return raw


def normalize_path_str(path: str | Path) -> str:
    """Return a canonical normalized absolute path string for database keys."""
    return str(Path(path).resolve())


def subtype_to_bit_depth(subtype: str | None) -> int | None:
    """Map soundfile subtype strings like 'PCM_24' to integer bit depth."""
    if not subtype:
        return None
    upper = subtype.upper()
    if upper in _SUBTYPE_BIT_DEPTH:
        return _SUBTYPE_BIT_DEPTH[upper]
    match = re.search(r"(\d+)", upper)
    return int(match.group(1)) if match else None


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(windows_safe_path(path), "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_audio_files(root_dir: str | Path) -> list[Path]:
    """Recursively discover supported audio files sorted deterministically."""
    root = Path(root_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Audio root directory not found: {root}")
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTENSIONS else []

    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(windows_safe_path(root)):
        dirnames.sort()
        filenames.sort()
        clean_dir = dirpath
        if clean_dir.startswith("\\\\?\\UNC\\"):
            clean_dir = "\\\\" + clean_dir[8:]
        elif clean_dir.startswith("\\\\?\\"):
            clean_dir = clean_dir[4:]
        base = Path(clean_dir)
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                found.append(base / name)
    found.sort(key=lambda p: str(p).lower())
    return found


def find_nearest_license(
    file_path: str | Path,
    root_dir: str | Path,
    cache: dict[Path, DiscoveredLicense | None] | None = None,
) -> DiscoveredLicense | None:
    """Walk up from file_path's directory to root_dir for LICENSE*, EULA*, or README*."""
    file_p = Path(file_path).resolve()
    root_p = Path(root_dir).resolve()
    if root_p.is_file():
        root_p = root_p.parent

    current = file_p.parent
    visited: list[Path] = []
    found_license: DiscoveredLicense | None = None

    while True:
        if cache is not None and current in cache:
            found_license = cache[current]
            break

        visited.append(current)
        candidate = _find_license_in_dir(current)
        if candidate is not None:
            try:
                text = candidate.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                text = ""
            if text:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                found_license = DiscoveredLicense(
                    license_path=normalize_path_str(candidate),
                    pack_root=normalize_path_str(current),
                    license_text=text,
                    sha256=digest,
                )
                break

        if current == root_p or current.parent == current:
            break
        try:
            current.relative_to(root_p)
        except ValueError:
            break
        current = current.parent

    if cache is not None:
        for directory in visited:
            cache[directory] = found_license
    return found_license


def _find_license_in_dir(directory: Path) -> Path | None:
    """Find best matching LICENSE*, EULA*, or README* file in one directory."""
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return None

    best_rank = len(_LICENSE_PREFIXES) + 1
    best_path: Path | None = None
    for entry in entries:
        if not entry.is_file():
            continue
        stem_lower = entry.stem.lower()
        name_lower = entry.name.lower()
        for rank, prefix in enumerate(_LICENSE_PREFIXES):
            if stem_lower.startswith(prefix) or name_lower.startswith(prefix):
                # Prefer plain text/markdown over binary files if tied.
                ext_bonus = 0 if entry.suffix.lower() in {"", ".txt", ".md", ".rtf"} else 1
                score = rank * 2 + ext_bonus
                if score < best_rank * 2:
                    best_rank = rank
                    best_path = entry
                break
    return best_path


def tokenize_text(text: str) -> list[str]:
    """Tokenize filenames, paths, and queries deterministically with camelCase splitting."""
    if not text:
        return []
    expanded = _CAMEL_SPLIT_RE.sub(" ", text)
    raw_tokens = _TOKEN_SPLIT_RE.split(expanded)
    tokens: list[str] = []
    for raw in raw_tokens:
        tok = raw.strip().lower()
        if not tok:
            continue
        tokens.append(tok)
    return tokens


def extract_ucs_tokens(file_path: str | Path, root_dir: str | Path | None = None) -> list[str]:
    """Extract normalized filename, folder, and UCS category tokens."""
    path = Path(file_path).resolve()
    parts: list[str] = []
    if root_dir is not None:
        root = Path(root_dir).resolve()
        try:
            rel = path.relative_to(root)
            parts.extend(rel.parts[:-1])
        except ValueError:
            if path.parent.name:
                parts.append(path.parent.name)
    elif path.parent.name:
        parts.append(path.parent.name)
    parts.append(path.stem)

    seen: set[str] = set()
    result: list[str] = []
    for part in parts:
        for tok in tokenize_text(part):
            if tok not in seen:
                seen.add(tok)
                result.append(tok)
            ucs_entry = UCS_CATSHORT_MAP.get(tok.upper())
            if ucs_entry is not None:
                for mapped in ucs_entry[1]:
                    if mapped not in seen:
                        seen.add(mapped)
                        result.append(mapped)
    return result


def infer_pack_name(file_path: str | Path, root_dir: str | Path) -> str:
    """Infer pack name from top-level folder under root_dir (or root folder name)."""
    path = Path(file_path).resolve()
    root = Path(root_dir).resolve()
    if root.is_file():
        return root.parent.name or "default"
    try:
        rel = path.relative_to(root)
        if len(rel.parts) > 1:
            return rel.parts[0]
    except ValueError:
        pass
    return root.name or "default"


def read_audio_file(
    file_path: str | Path,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> tuple[np.ndarray, int, str]:
    """Decode audio file (optionally sliced) as float32 array of shape (samples, channels).

    Returns (audio_f32_2d, sample_rate, subtype).
    Raises AudioScanError on corrupt, 0-byte, or unsupported files.
    """
    safe = windows_safe_path(file_path)
    try:
        size = os.path.getsize(safe)
    except OSError as exc:
        raise AudioScanError(f"Unable to stat file: {exc}") from exc
    if size <= 0:
        raise AudioScanError("Empty 0-byte audio file")

    try:
        info = sf.info(safe)
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        subtype = str(info.subtype or "PCM_16")
        if sr <= 0 or total_frames <= 0:
            raise AudioScanError("Audio stream contains zero frames or invalid sample rate")

        start_frame = 0 if start_ms is None else max(0, int(round(start_ms * sr / 1000.0)))
        end_frame = (
            total_frames
            if end_ms is None
            else min(total_frames, int(round(end_ms * sr / 1000.0)))
        )
        if end_frame <= start_frame:
            raise AudioScanError(
                f"Invalid slice bounds [{start_ms}, {end_ms}] for {total_frames} frames"
            )

        with sf.SoundFile(safe, mode="r") as snd:
            snd.seek(start_frame)
            frames_to_read = end_frame - start_frame
            data = snd.read(frames=frames_to_read, dtype="float32", always_2d=True)
        if data.size == 0:
            raise AudioScanError("Decoded audio buffer is empty")
        return np.ascontiguousarray(data, dtype=np.float32), sr, subtype
    except AudioScanError:
        raise
    except Exception as sf_exc:
        return _read_audio_via_pyav(safe, start_ms=start_ms, end_ms=end_ms, cause=sf_exc)


def _read_audio_via_pyav(
    safe_path: str,
    start_ms: int | None,
    end_ms: int | None,
    cause: Exception,
) -> tuple[np.ndarray, int, str]:
    """Fallback decoder using PyAV for codecs not handled by libsndfile."""
    try:
        import av  # type: ignore[import-untyped]
    except Exception as exc:
        raise AudioScanError(f"soundfile failed ({cause}) and PyAV unavailable ({exc})") from cause

    try:
        chunks: list[np.ndarray] = []
        sample_rate = 0
        with av.open(safe_path) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioScanError("No audio stream found")
            stream = audio_streams[0]
            for frame in container.decode(stream):
                sample_rate = int(frame.sample_rate)
                arr = frame.to_ndarray()
                # PyAV planar audio has shape (channels, samples); packed has (1, samples*ch).
                if arr.ndim == 2:
                    if frame.format.is_planar:
                        arr = arr.T
                    else:
                        ch = frame.layout.nb_channels
                        arr = arr.reshape(-1, ch)
                elif arr.ndim == 1:
                    arr = arr[:, None]
                arr = _normalize_pcm_to_float32(arr)
                chunks.append(arr)
        if not chunks or sample_rate <= 0:
            raise AudioScanError("PyAV decoded zero audio frames")
        audio = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        total_frames = audio.shape[0]
        s_idx = 0 if start_ms is None else max(0, int(round(start_ms * sample_rate / 1000.0)))
        e_idx = (
            total_frames
            if end_ms is None
            else min(total_frames, int(round(end_ms * sample_rate / 1000.0)))
        )
        if e_idx <= s_idx:
            raise AudioScanError("Invalid audio slice bounds after PyAV decode")
        return np.ascontiguousarray(audio[s_idx:e_idx], dtype=np.float32), sample_rate, "FLOAT"
    except AudioScanError:
        raise
    except Exception as exc:
        raise AudioScanError(f"Failed to decode audio: {cause}; PyAV fallback: {exc}") from exc


def _normalize_pcm_to_float32(arr: np.ndarray) -> np.ndarray:
    """Convert integer PCM arrays from PyAV to [-1.0, 1.0] float32."""
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32, copy=False)
    info = np.iinfo(arr.dtype)
    scale = float(max(abs(info.min), abs(info.max)))
    return arr.astype(np.float32) / scale


def split_audio_bounds(
    mono: np.ndarray,
    sample_rate: int,
    max_region_ms: int = DEFAULT_MAX_REGION_MS,
    overlap_ms: int = DEFAULT_OVERLAP_MS,
) -> list[tuple[int, int]]:
    """Compute timestamped regions [(start_ms, end_ms), ...] each <= max_region_ms."""
    total_frames = int(mono.shape[0])
    duration_ms = max(1, int(round(total_frames * 1000.0 / sample_rate)))

    if duration_ms <= max_region_ms:
        return [_trim_short_clip_bounds(mono, sample_rate, duration_ms)]

    # Compute RMS energy envelope: 50ms window, 25ms hop.
    win_samples = max(1, int(round(0.050 * sample_rate)))
    hop_samples = max(1, int(round(0.025 * sample_rate)))
    hop_ms = hop_samples * 1000.0 / sample_rate

    rms_db = _compute_rms_envelope_db(mono, win_samples, hop_samples)
    if rms_db.size == 0:
        return _hard_chunk_bounds(0, duration_ms, max_region_ms, overlap_ms)

    peak_rms_db = float(np.max(rms_db))
    if peak_rms_db <= -80.0:
        # Near-silent long recording: deterministic hard chunks.
        return _hard_chunk_bounds(0, duration_ms, max_region_ms, overlap_ms)

    # Adaptive silence threshold: catches quiet pauses between SFX takes.
    silence_thresh_db = max(-62.0, min(-40.0, peak_rms_db - 36.0))
    active = rms_db > silence_thresh_db

    # Convert active mask into raw [start_ms, end_ms] islands.
    raw_islands = _mask_to_intervals_ms(active, hop_ms, duration_ms)
    if not raw_islands:
        return _hard_chunk_bounds(0, duration_ms, max_region_ms, overlap_ms)

    # Merge micro-gaps (< 250ms) when merged span stays <= max_region_ms.
    merged: list[tuple[int, int]] = []
    merge_gap_ms = 250
    for start_ms, end_ms in raw_islands:
        if not merged:
            merged.append((start_ms, end_ms))
            continue
        prev_start, prev_end = merged[-1]
        if (start_ms - prev_end) < merge_gap_ms and (end_ms - prev_start) <= max_region_ms:
            merged[-1] = (prev_start, end_ms)
        else:
            merged.append((start_ms, end_ms))

    # Apply gentle 50ms head/tail padding without overlapping neighbors or exceeding max_region_ms.
    pad_ms = 50
    padded: list[tuple[int, int]] = []
    for idx, (s_ms, e_ms) in enumerate(merged):
        low_bound = 0 if idx == 0 else merged[idx - 1][1]
        high_bound = duration_ms if idx == len(merged) - 1 else merged[idx + 1][0]
        new_s = max(low_bound, s_ms - pad_ms)
        new_e = min(high_bound, e_ms + pad_ms)
        if new_e - new_s > max_region_ms and (e_ms - s_ms) <= max_region_ms:
            new_s, new_e = s_ms, e_ms
        if new_e > new_s:
            padded.append((int(new_s), int(new_e)))

    # Hard-chunk any remaining continuous island exceeding max_region_ms with overlap.
    final_bounds: list[tuple[int, int]] = []
    for s_ms, e_ms in padded:
        if (e_ms - s_ms) <= max_region_ms:
            final_bounds.append((s_ms, e_ms))
        else:
            final_bounds.extend(_hard_chunk_bounds(s_ms, e_ms, max_region_ms, overlap_ms))

    return final_bounds or _hard_chunk_bounds(0, duration_ms, max_region_ms, overlap_ms)


def _trim_short_clip_bounds(
    mono: np.ndarray,
    sample_rate: int,
    duration_ms: int,
) -> tuple[int, int]:
    """Trim dead leading/trailing silence (<-65 dBFS) on short clips with 50ms safety pad."""
    win_samples = max(1, int(round(0.020 * sample_rate)))
    hop_samples = max(1, int(round(0.010 * sample_rate)))
    rms_db = _compute_rms_envelope_db(mono, win_samples, hop_samples)
    if rms_db.size == 0:
        return (0, duration_ms)
    active_idx = np.flatnonzero(rms_db > -65.0)
    if active_idx.size == 0:
        return (0, duration_ms)

    hop_ms = hop_samples * 1000.0 / sample_rate
    start_ms = max(0, int(math.floor(active_idx[0] * hop_ms)) - 50)
    end_ms = min(duration_ms, int(math.ceil((active_idx[-1] + 2) * hop_ms)) + 50)
    if end_ms - start_ms < 20:
        return (0, duration_ms)
    return (start_ms, end_ms)


def _compute_rms_envelope_db(
    mono: np.ndarray,
    win_samples: int,
    hop_samples: int,
) -> np.ndarray:
    """Vectorized short-time RMS energy in dBFS."""
    n = int(mono.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n < win_samples:
        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
        return np.array([20.0 * math.log10(max(rms, 1e-6))], dtype=np.float32)

    sq = np.square(mono.astype(np.float64, copy=False))
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    starts = np.arange(0, n - win_samples + 1, hop_samples, dtype=np.int64)
    ends = starts + win_samples
    mean_sq = np.maximum((csum[ends] - csum[starts]) / float(win_samples), 1e-12)
    return (10.0 * np.log10(mean_sq)).astype(np.float32)


def _mask_to_intervals_ms(
    active: np.ndarray,
    hop_ms: float,
    duration_ms: int,
) -> list[tuple[int, int]]:
    """Convert boolean active frame mask to millisecond [start, end] intervals."""
    padded = np.concatenate(([False], active, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    intervals: list[tuple[int, int]] = []
    for s_idx, e_idx in zip(starts, ends):
        s_ms = max(0, int(math.floor(s_idx * hop_ms)))
        e_ms = min(duration_ms, int(math.ceil((e_idx + 1) * hop_ms)))
        if e_ms > s_ms:
            intervals.append((s_ms, e_ms))
    return intervals


def _hard_chunk_bounds(
    start_ms: int,
    end_ms: int,
    max_region_ms: int,
    overlap_ms: int,
) -> list[tuple[int, int]]:
    """Hard-chunk a continuous interval into <= max_region_ms spans with overlap."""
    step = max(1000, max_region_ms - min(overlap_ms, max_region_ms // 2))
    chunks: list[tuple[int, int]] = []
    cursor = start_ms
    while cursor < end_ms:
        chunk_end = min(end_ms, cursor + max_region_ms)
        chunks.append((int(cursor), int(chunk_end)))
        if chunk_end >= end_ms:
            break
        cursor += step
    return chunks


def compute_region_mir(
    audio_2d: np.ndarray,
    sample_rate: int,
    start_ms: int,
    end_ms: int,
    subtype: str,
    waveform_points: int = DEFAULT_WAVEFORM_POINTS,
    rms_envelope_bins: int = DEFAULT_RMS_ENVELOPE_BINS,
) -> RegionMetadata:
    """Compute deterministic MIR features and peak envelope for an audio region."""
    channels = int(audio_2d.shape[1]) if audio_2d.ndim == 2 else 1
    mono = audio_2d.mean(axis=1, dtype=np.float64) if audio_2d.ndim == 2 else audio_2d.astype(np.float64)

    peak = float(np.max(np.abs(audio_2d))) if audio_2d.size else 0.0
    peak_dbfs = round(max(-120.0, 20.0 * math.log10(max(peak, 1e-6))), 3)

    lufs_approx = round(_compute_k_weighted_lufs(mono, sample_rate), 3)
    centroid_hz = round(_compute_spectral_centroid(mono, sample_rate), 2)
    transient_density = round(_compute_transient_density(mono, sample_rate), 3)
    peaks = _compute_waveform_peaks(mono, waveform_points)
    rms_arr = compute_audio_rms_envelope(mono, sample_rate, num_bins=rms_envelope_bins)
    rms_env = [round(float(v), 6) for v in rms_arr.tolist()]

    return RegionMetadata(
        start_ms=int(start_ms),
        end_ms=int(end_ms),
        duration_ms=max(1, int(end_ms - start_ms)),
        sample_rate=int(sample_rate),
        channels=channels,
        subtype=subtype,
        bit_depth=subtype_to_bit_depth(subtype),
        peak_dbfs=peak_dbfs,
        lufs_approx=lufs_approx,
        spectral_centroid_hz=centroid_hz,
        transient_density=transient_density,
        waveform_peaks=peaks,
        rms_envelope=rms_env,
    )


def _compute_k_weighted_lufs(mono: np.ndarray, sample_rate: int) -> float:
    """Approximate ITU-R BS.1770 K-weighted integrated loudness in LUFS."""
    if mono.size == 0:
        return -120.0
    try:
        # Stage 1: RLB high-pass (~38 Hz) + Stage 2: mild high-shelf pre-emphasis (~1.5 kHz, +4 dB).
        nyq = sample_rate * 0.5
        if nyq > 100.0:
            hp_sos = signal.butter(2, min(38.0 / nyq, 0.95), btype="highpass", output="sos")
            filtered = signal.sosfilt(hp_sos, mono)
        else:
            filtered = mono
        # High-shelf biquad at 1500 Hz (+4 dB) when sample_rate >= 8000.
        if sample_rate >= 8000:
            b, a = _high_shelf_biquad(1500.0, 4.0, sample_rate)
            filtered = signal.lfilter(b, a, filtered)
    except Exception:
        filtered = mono

    mean_sq = float(np.mean(np.square(filtered)))
    if mean_sq <= 1e-12:
        return -120.0
    return max(-120.0, -0.691 + 10.0 * math.log10(mean_sq))


def _high_shelf_biquad(freq_hz: float, gain_db: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook high-shelf biquad coefficients for K-weighting."""
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sample_rate)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / math.sqrt(2.0)
    sqrt_a_2_alpha = 2.0 * math.sqrt(a_lin) * alpha

    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + sqrt_a_2_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - sqrt_a_2_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + sqrt_a_2_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - sqrt_a_2_alpha

    return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])


def _compute_spectral_centroid(mono: np.ndarray, sample_rate: int) -> float:
    """Compute energy-weighted mean spectral centroid in Hz."""
    n = int(mono.shape[0])
    if n < 32:
        return 0.0
    n_fft = min(2048, 1 << (n.bit_length() - 1))
    hop = max(1, n_fft // 2)
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    total_weighted = 0.0
    total_mag = 0.0
    # Cap analyzed frames to keep long 96kHz clips fast while remaining deterministic.
    max_frames = 256
    frame_starts = np.arange(0, max(1, n - n_fft + 1), hop, dtype=np.int64)
    if frame_starts.size > max_frames:
        indices = np.linspace(0, frame_starts.size - 1, max_frames, dtype=np.int64)
        frame_starts = frame_starts[indices]

    for s in frame_starts:
        frame = mono[s : s + n_fft]
        if frame.size < n_fft:
            frame = np.pad(frame, (0, n_fft - frame.size))
        mag = np.abs(np.fft.rfft(frame * window))
        mag_sum = float(np.sum(mag))
        if mag_sum > 1e-9:
            total_weighted += float(np.dot(freqs, mag))
            total_mag += mag_sum
    if total_mag <= 1e-9:
        return 0.0
    return total_weighted / total_mag


def _compute_transient_density(mono: np.ndarray, sample_rate: int) -> float:
    """Estimate transient/onset rate (onsets per second) from positive RMS flux."""
    duration_s = mono.shape[0] / float(sample_rate)
    if duration_s <= 0.02:
        return 0.0
    win = max(1, int(round(0.015 * sample_rate)))
    hop = max(1, int(round(0.005 * sample_rate)))
    env_db = _compute_rms_envelope_db(mono, win, hop)
    if env_db.size < 4:
        return 0.0
    diff = np.maximum(0.0, np.diff(env_db.astype(np.float64)))
    if float(np.max(diff)) < 3.0:
        return 0.0
    # Require >= 6 dB sharp upward jump and >= 60ms refractory distance between transients.
    min_dist = max(1, int(round(0.060 / (hop / float(sample_rate)))))
    threshold = max(6.0, float(np.mean(diff) + 2.0 * np.std(diff)))
    peaks, _ = signal.find_peaks(diff, height=threshold, distance=min_dist)
    return float(peaks.size) / duration_s


def _compute_waveform_peaks(mono: np.ndarray, num_points: int = DEFAULT_WAVEFORM_POINTS) -> list[float]:
    """Compute downsampled normalized peak envelope in [0.0, 1.0] for canvas rendering."""
    n = int(mono.shape[0])
    if n == 0 or num_points <= 0:
        return []
    abs_mono = np.abs(mono)
    points = min(num_points, n)
    edges = np.linspace(0, n, points + 1, dtype=np.int64)
    peaks: list[float] = []
    for i in range(points):
        lo, hi = int(edges[i]), int(edges[i + 1])
        val = float(np.max(abs_mono[lo:hi])) if hi > lo else 0.0
        peaks.append(round(min(1.0, max(0.0, val)), 4))
    return peaks


def compute_audio_rms_envelope(
    samples: np.ndarray,
    sample_rate: int,
    num_bins: int = 64,
) -> np.ndarray:
    """Compute a deterministic fixed-length RMS amplitude envelope for an audio clip."""
    del sample_rate  # Kept in signature for caller symmetry with audio DSP helpers.
    bins = max(1, int(num_bins))
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(bins, dtype=np.float32)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    n = int(mono.shape[0])
    if n == 0:
        return np.zeros(bins, dtype=np.float32)

    if n < bins:
        raw = np.abs(mono)
        src_x = np.linspace(0.0, 1.0, n, dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, bins, dtype=np.float64)
        return np.interp(dst_x, src_x, raw).astype(np.float32)

    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    sq = np.square(mono)
    env = np.zeros(bins, dtype=np.float32)
    for i in range(bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi > lo:
            env[i] = float(math.sqrt(float(np.mean(sq[lo:hi]))))
    return env


def detect_audio_transient_peak_ms(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 16.0,
    hop_ms: float = 5.0,
) -> tuple[float, float]:
    """Locate the primary transient onset peak in ms via spectral flux + RMS attack envelope.

    Returns ``(peak_time_ms, confidence)`` where ``confidence`` is in ``[0.0, 1.0]``.
    """
    sr = max(1, int(sample_rate))
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    n = int(mono.shape[0])
    if n < 8:
        return 0.0, 0.0

    peak_amp = float(np.max(np.abs(mono)))
    if peak_amp < 1e-6:
        return 0.0, 0.0

    # Target ~16 ms STFT window rounded to a power of two, and ~5 ms hop.
    target_win = max(32, int(round(frame_ms * sr / 1000.0)))
    n_fft = 1 << max(5, int(math.ceil(math.log2(target_win))))
    n_fft = min(n_fft, 4096)
    if n < n_fft:
        n_fft = max(16, 1 << max(4, n.bit_length() - 1))
    hop = max(1, min(n_fft // 2, int(round(hop_ms * sr / 1000.0))))

    starts = np.arange(0, max(1, n - n_fft + 1), hop, dtype=np.int64)
    if starts.size < 2:
        peak_sample = int(np.argmax(np.abs(mono)))
        return round(peak_sample * 1000.0 / sr, 3), 1.0

    window = np.hanning(n_fft)
    n_frames = int(starts.size)
    rms_env = np.zeros(n_frames, dtype=np.float64)
    flux = np.zeros(n_frames, dtype=np.float64)
    prev_mag: np.ndarray | None = None

    for idx, s in enumerate(starts):
        seg = mono[int(s) : int(s) + n_fft]
        if seg.size < n_fft:
            seg = np.pad(seg, (0, n_fft - seg.size))
        rms_env[idx] = math.sqrt(float(np.mean(np.square(seg))) + 1e-18)
        mag = np.abs(np.fft.rfft(seg * window))
        if prev_mag is not None:
            flux[idx] = float(np.sum(np.maximum(0.0, mag - prev_mag)))
        else:
            flux[idx] = float(np.sum(mag)) * 0.5
        prev_mag = mag

    # Positive RMS attack derivative captures sharp envelope rises cleanly.
    attack = np.maximum(0.0, np.diff(rms_env, prepend=0.0))

    max_flux = float(np.max(flux))
    max_attack = float(np.max(attack))
    max_rms = float(np.max(rms_env))
    flux_norm = (flux / max_flux) if max_flux > 1e-12 else np.zeros_like(flux)
    attack_norm = (attack / max_attack) if max_attack > 1e-12 else np.zeros_like(attack)
    rms_norm = (rms_env / max_rms) if max_rms > 1e-12 else np.zeros_like(rms_env)

    # Combine spectral flux and attack derivative, modulated by local loudness so
    # tiny noise-floor clicks never outrank the main foley impact transient.
    energy_gate = np.clip(0.25 + 0.75 * np.sqrt(rms_norm), 0.0, 1.0)
    onset_curve = (0.55 * flux_norm + 0.45 * attack_norm) * energy_gate

    best_idx = int(np.argmax(onset_curve))
    best_val = float(onset_curve[best_idx])
    mean_val = float(np.mean(onset_curve))
    confidence = float(np.clip((best_val - mean_val) / max(best_val, 1e-9), 0.0, 1.0))

    # Refine peak timestamp within the winning analysis frame's local attack window.
    frame_start = int(starts[best_idx])
    frame_end = min(n, frame_start + n_fft)
    local_seg = np.abs(mono[frame_start:frame_end])
    if local_seg.size > 0:
        local_max = float(np.max(local_seg))
        if local_max > 1e-6:
            # First sample in the winning frame reaching 70% of the local transient crest.
            hit_rel = int(np.argmax(local_seg >= 0.70 * local_max))
            peak_sample = frame_start + hit_rel
        else:
            peak_sample = frame_start
    else:
        peak_sample = frame_start

    peak_ms = max(0.0, peak_sample * 1000.0 / float(sr))
    return round(peak_ms, 3), round(confidence, 4)


def analyze_audio_file(
    file_path: str | Path,
    root_dir: str | Path,
    *,
    max_region_ms: int = DEFAULT_MAX_REGION_MS,
    overlap_ms: int = DEFAULT_OVERLAP_MS,
    waveform_points: int = DEFAULT_WAVEFORM_POINTS,
    license_cache: dict[Path, DiscoveredLicense | None] | None = None,
    precomputed_sha256: str | None = None,
) -> tuple[AudioFileScan, np.ndarray]:
    """Analyze one audio file, returning (AudioFileScan, full_audio_f32_2d).

    Returning the decoded float32 audio buffer lets the indexing pipeline immediately
    slice region audio for embedding without decoding the same WAV twice.
    """
    path = Path(file_path).resolve()
    safe = windows_safe_path(path)
    try:
        stat = os.stat(safe)
    except OSError as exc:
        raise AudioScanError(f"Cannot stat audio file: {exc}") from exc
    if stat.st_size <= 0:
        raise AudioScanError("Empty 0-byte audio file")

    sha256 = precomputed_sha256 or compute_file_sha256(path)
    audio_2d, sample_rate, subtype = read_audio_file(path)
    total_frames, channels = audio_2d.shape
    duration_ms = max(1, int(round(total_frames * 1000.0 / sample_rate)))
    mono = audio_2d.mean(axis=1, dtype=np.float32)

    bounds = split_audio_bounds(
        mono,
        sample_rate,
        max_region_ms=max_region_ms,
        overlap_ms=overlap_ms,
    )

    regions: list[RegionMetadata] = []
    for start_ms, end_ms in bounds:
        s_frame = max(0, int(round(start_ms * sample_rate / 1000.0)))
        e_frame = min(total_frames, max(s_frame + 1, int(round(end_ms * sample_rate / 1000.0))))
        region_slice = audio_2d[s_frame:e_frame]
        regions.append(
            compute_region_mir(
                region_slice,
                sample_rate=sample_rate,
                start_ms=start_ms,
                end_ms=end_ms,
                subtype=subtype,
                waveform_points=waveform_points,
            )
        )

    license_info = find_nearest_license(path, root_dir, cache=license_cache)
    meta = extract_audio_metadata(path, root_dir)
    ucs_tokens = extract_ucs_tokens(path, root_dir)
    seen_tok = set(ucs_tokens)
    for mtok in meta.search_tokens():
        if mtok not in seen_tok:
            seen_tok.add(mtok)
            ucs_tokens.append(mtok)
    pack = infer_pack_name(path, root_dir)

    scan = AudioFileScan(
        file_path=normalize_path_str(path),
        filename=path.name,
        pack=pack,
        sha256=sha256,
        file_size=int(stat.st_size),
        mtime_ns=int(stat.st_mtime_ns),
        sample_rate=int(sample_rate),
        channels=int(channels),
        subtype=subtype,
        bit_depth=subtype_to_bit_depth(subtype),
        duration_ms=duration_ms,
        ucs_tokens=ucs_tokens,
        license=license_info,
        regions=regions,
        ucs_category=meta.ucs_category,
        cat_id=meta.cat_id,
        bwf_meta=meta.to_dict(),
    )
    return scan, audio_2d


def scan_directory_metadata(
    root_dir: str | Path,
    *,
    max_region_ms: int = DEFAULT_MAX_REGION_MS,
    overlap_ms: int = DEFAULT_OVERLAP_MS,
    waveform_points: int = DEFAULT_WAVEFORM_POINTS,
) -> tuple[list[AudioFileScan], list[SkippedFile]]:
    """Scan all supported audio files under root_dir, collecting corrupt files safely."""
    files = discover_audio_files(root_dir)
    scans: list[AudioFileScan] = []
    skipped: list[SkippedFile] = []
    license_cache: dict[Path, DiscoveredLicense | None] = {}

    for path in files:
        try:
            scan, _ = analyze_audio_file(
                path,
                root_dir,
                max_region_ms=max_region_ms,
                overlap_ms=overlap_ms,
                waveform_points=waveform_points,
                license_cache=license_cache,
            )
            scans.append(scan)
        except Exception as exc:
            skipped.append(SkippedFile(file_path=normalize_path_str(path), reason=str(exc)))
    return scans, skipped


def iter_region_audio(
    audio_2d: np.ndarray,
    sample_rate: int,
    regions: Iterable[RegionMetadata],
) -> list[np.ndarray]:
    """Slice mono float32 region arrays from a decoded audio buffer for embedding."""
    total_frames = int(audio_2d.shape[0])
    mono = audio_2d.mean(axis=1, dtype=np.float32) if audio_2d.ndim == 2 else audio_2d
    clips: list[np.ndarray] = []
    for region in regions:
        s_frame = max(0, int(round(region.start_ms * sample_rate / 1000.0)))
        e_frame = min(total_frames, max(s_frame + 1, int(round(region.end_ms * sample_rate / 1000.0))))
        clips.append(np.ascontiguousarray(mono[s_frame:e_frame], dtype=np.float32))
    return clips
