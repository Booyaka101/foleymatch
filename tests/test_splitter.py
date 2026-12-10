"""Unit tests for deterministic audio splitting, MIR extraction, and license discovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from foleymatch.splitter import (
    analyze_audio_file,
    discover_audio_files,
    extract_ucs_tokens,
    find_nearest_license,
    scan_directory_metadata,
)


def _synth_tone_burst(
    sr: int,
    duration_s: float,
    freq_hz: float,
    amp: float = 0.5,
    channels: int = 2,
) -> np.ndarray:
    t = np.arange(int(round(sr * duration_s)), dtype=np.float32) / float(sr)
    env = np.minimum(1.0, np.minimum(t * 40.0, (duration_s - t) * 40.0))
    wave = (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return np.stack([wave] * channels, axis=1)


def test_split_long_multiburst_96k_24bit_wav(tmp_path: Path) -> None:
    sr = 96_000
    silence = np.zeros((int(sr * 3.0), 2), dtype=np.float32)
    burst = _synth_tone_burst(sr, duration_s=6.0, freq_hz=880.0, amp=0.6, channels=2)
    # 4 bursts (6s each) + 5 silences (3s each) = 39s total (> 25s).
    audio = np.concatenate(
        [silence, burst, silence, burst, silence, burst, silence, burst, silence],
        axis=0,
    )
    pack_dir = tmp_path / "Sonniss_Footsteps"
    pack_dir.mkdir(parents=True)
    wav_path = pack_dir / "FEET_Gravel_Walk_01.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_24")

    scan, decoded = analyze_audio_file(wav_path, tmp_path)
    assert decoded.shape[1] == 2
    assert scan.sample_rate == 96_000
    assert scan.channels == 2
    assert scan.subtype == "PCM_24"
    assert scan.bit_depth == 24
    assert scan.pack == "Sonniss_Footsteps"
    assert len(scan.regions) == 4

    for reg in scan.regions:
        assert 0 <= reg.start_ms < reg.end_ms <= scan.duration_ms
        assert reg.duration_ms <= 25_000
        assert 5_500 <= reg.duration_ms <= 6_500
        assert reg.peak_dbfs > -10.0
        assert reg.lufs_approx > -30.0
        assert 700.0 <= reg.spectral_centroid_hz <= 1100.0
        assert len(reg.waveform_peaks) == 120
        assert max(reg.waveform_peaks) > 0.4


def test_continuous_long_file_hard_chunks_with_overlap(tmp_path: Path) -> None:
    sr = 48_000
    rng = np.random.default_rng(42)
    # 33s continuous rain-like noise -> must hard-chunk at 25s with 2s overlap.
    noise = (0.25 * rng.standard_normal((sr * 33, 1))).astype(np.float32)
    wav_path = tmp_path / "RAIN_Continuous_Heavy.wav"
    sf.write(str(wav_path), noise, sr, subtype="PCM_24")

    scan, _ = analyze_audio_file(wav_path, tmp_path, max_region_ms=25_000, overlap_ms=2_000)
    assert len(scan.regions) == 2
    r0, r1 = scan.regions
    assert r0.start_ms == 0
    assert r0.end_ms == 25_000
    assert r1.start_ms == 23_000
    assert r1.end_ms == 33_000
    assert all(r.duration_ms <= 25_000 for r in scan.regions)


def test_short_clip_trims_dead_silence_and_computes_transients(tmp_path: Path) -> None:
    sr = 48_000
    # 1.5s silence + 3 sharp percussive impulses + 1.5s silence = ~3.6s clip.
    head = np.zeros((int(sr * 1.5), 1), dtype=np.float32)
    imp = _synth_tone_burst(sr, duration_s=0.05, freq_hz=1200.0, amp=0.9, channels=1)
    gap = np.zeros((int(sr * 0.2), 1), dtype=np.float32)
    audio = np.concatenate([head, imp, gap, imp, gap, imp, head], axis=0)
    wav_path = tmp_path / "IMPT_Wood_Knocks.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")

    scan, _ = analyze_audio_file(wav_path, tmp_path)
    assert len(scan.regions) == 1
    reg = scan.regions[0]
    assert reg.start_ms >= 1_300
    assert reg.end_ms <= 2_300
    assert reg.transient_density > 0.5


def test_license_discovery_and_corrupt_file_resilience(tmp_path: Path) -> None:
    root_readme = tmp_path / "README.txt"
    root_readme.write_text("Root fallback readme text", encoding="utf-8")

    pack_a = tmp_path / "PackA" / "Sub"
    pack_a.mkdir(parents=True)
    (tmp_path / "PackA" / "LICENSE.txt").write_text("PackA Royalty Free License", encoding="utf-8")
    (tmp_path / "PackA" / "README.md").write_text("PackA Readme", encoding="utf-8")

    pack_b = tmp_path / "PackB"
    pack_b.mkdir(parents=True)

    valid_a = pack_a / "DOOR_MetalSlam_01.wav"
    sf.write(str(valid_a), _synth_tone_burst(48_000, 0.5, 440.0), 48_000, subtype="PCM_24")

    valid_b = pack_b / "WIND_DesertHowl.flac"
    sf.write(str(valid_b), _synth_tone_burst(48_000, 0.6, 300.0), 48_000, format="FLAC")

    empty_corrupt = pack_b / "corrupt_zero.wav"
    empty_corrupt.write_bytes(b"")

    garbage_corrupt = pack_b / "corrupt_header.wav"
    garbage_corrupt.write_bytes(b"NOT_A_REAL_RIFF_WAV_FILE_1234567890")

    discovered = discover_audio_files(tmp_path)
    assert len(discovered) == 4

    lic_a = find_nearest_license(valid_a, tmp_path)
    assert lic_a is not None
    assert "PackA Royalty Free License" in lic_a.license_text
    assert lic_a.license_path.endswith("LICENSE.txt")

    lic_b = find_nearest_license(valid_b, tmp_path)
    assert lic_b is not None
    assert "Root fallback readme text" in lic_b.license_text

    tokens = extract_ucs_tokens(valid_a, tmp_path)
    assert "door" in tokens
    assert "metal" in tokens
    assert "slam" in tokens

    scans, skipped = scan_directory_metadata(tmp_path)
    assert len(scans) == 2
    assert len(skipped) == 2
    skipped_names = {Path(item.file_path).name for item in skipped}
    assert skipped_names == {"corrupt_zero.wav", "corrupt_header.wav"}
