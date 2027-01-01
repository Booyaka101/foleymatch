"""Unit tests for WAV slice export, 48kHz mixdown, REAPER RPP, FCPXML, licenses, and ZIP bundles."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from foleymatch.cli import _build_config, build_parser, main as cli_main
from foleymatch.exporter import (
    SpotLayer,
    align_layer_to_impact,
    align_layers_to_motion_events,
    build_licenses_ledger,
    compute_transient_alignment,
    detect_audio_transient_peak_ms,
    detect_region_transient_peak_ms,
    export_bundle_zip,
    export_fcpxml,
    export_mixed_stem,
    export_muxed_mp4,
    export_reaper_rpp,
    export_wav_slice,
    render_mixed_stem_array,
)
from foleymatch.motion import detect_video_motion
from foleymatch.splitter import analyze_audio_file
from foleymatch.store import FoleyStore


def _setup_indexed_store(tmp_path: Path) -> tuple[FoleyStore, list[int]]:
    pack_dir = tmp_path / "Sonniss_Vault"
    pack_dir.mkdir(parents=True)
    (pack_dir / "LICENSE.txt").write_text(
        "Sonniss GDC Royalty-Free Sound Effects License\nNo redistribution of raw files.",
        encoding="utf-8",
    )

    # 96 kHz / 24-bit stereo source.
    sr_hi = 96_000
    t_hi = np.arange(sr_hi * 2, dtype=np.float32) / float(sr_hi)
    wave_hi = np.stack(
        [0.6 * np.sin(2.0 * np.pi * 440.0 * t_hi), 0.5 * np.sin(2.0 * np.pi * 660.0 * t_hi)],
        axis=1,
    )
    wav_hi = pack_dir / "FOLE_MetalHit_96k.wav"
    sf.write(str(wav_hi), wave_hi, sr_hi, subtype="PCM_24")

    # 44.1 kHz / 16-bit mono source.
    sr_lo = 44_100
    t_lo = np.arange(sr_lo, dtype=np.float32) / float(sr_lo)
    wave_lo = (0.7 * np.sin(2.0 * np.pi * 220.0 * t_lo)).astype(np.float32)[:, None]
    wav_lo = pack_dir / "IMPT_Thud_44k.wav"
    sf.write(str(wav_lo), wave_lo, sr_lo, subtype="PCM_16")

    store = FoleyStore(tmp_path / "export_test.duckdb")
    region_ids: list[int] = []
    for idx, wav in enumerate((wav_hi, wav_lo)):
        scan, _ = analyze_audio_file(wav, tmp_path)
        vecs = np.zeros((len(scan.regions), 512), dtype=np.float32)
        vecs[:, idx] = 1.0
        _, rids = store.upsert_file_and_regions(scan, vecs, root_dir=tmp_path)
        region_ids.extend(rids)
    store.save()
    return store, region_ids


def test_lossless_wav_slice_preserves_96k_24bit(tmp_path: Path) -> None:
    store, rids = _setup_indexed_store(tmp_path)
    try:
        out_wav = tmp_path / "exports" / "slice_96k.wav"
        export_wav_slice(store, rids[0], out_wav, trim_start_ms=250, trim_end_ms=1250)

        info = sf.info(str(out_wav))
        assert info.samplerate == 96_000
        assert info.channels == 2
        assert info.subtype == "PCM_24"
        assert abs(info.frames - 96_000) <= 256
    finally:
        store.close()


def test_mixed_stem_varispeed_limiting_and_mute(tmp_path: Path) -> None:
    store, rids = _setup_indexed_store(tmp_path)
    try:
        layers = [
            SpotLayer(
                region_id=rids[0],
                offset_ms=0,
                gain_db=12.0,  # Intentionally hot to verify peak limiting prevents clipping.
                semitones=12.0,  # +1 octave -> half duration (~1.0s).
                trim_start_ms=0,
                trim_end_ms=2000,
                name="High Metal",
            ),
            SpotLayer(
                region_id=rids[1],
                offset_ms=500,
                gain_db=6.0,
                semitones=0.0,
                name="Low Thud",
            ),
            SpotLayer(
                region_id=rids[1],
                offset_ms=2500,
                gain_db=0.0,
                mute=True,
                name="Muted Layer",
            ),
        ]
        out_mix = tmp_path / "exports" / "mix_48k.wav"
        export_mixed_stem(store, layers, out_mix, total_duration_ms=2000)

        info = sf.info(str(out_mix))
        assert info.samplerate == 48_000
        assert info.channels == 2
        assert info.subtype == "PCM_24"
        assert info.frames == 96_000  # 2.0s at 48kHz (muted layer at 2.5s ignored).

        audio, _ = sf.read(str(out_mix), dtype="float32")
        peak = float(np.max(np.abs(audio)))
        assert 0.5 < peak <= 0.97  # Cleanly limited under -0.3 dBFS ceiling.
    finally:
        store.close()


def test_reaper_rpp_fcpxml_licenses_and_bundle_zip(tmp_path: Path) -> None:
    store, rids = _setup_indexed_store(tmp_path)
    try:
        layers = [
            SpotLayer(
                region_id=rids[0],
                offset_ms=500,
                gain_db=-3.0,
                semitones=-2.0,
                trim_start_ms=100,
                trim_end_ms=1100,
                name="Metal Cue",
            ),
            SpotLayer(
                region_id=rids[1],
                offset_ms=1200,
                gain_db=1.5,
                semitones=0.0,
                name="Thud Cue",
            ),
        ]

        # REAPER .rpp
        rpp_path = export_reaper_rpp(store, layers, tmp_path / "scene.rpp", project_name="Scene01")
        rpp_text = rpp_path.read_text(encoding="utf-8")
        assert rpp_text.startswith("<REAPER_PROJECT ")
        assert rpp_text.count("<TRACK") == 2
        assert "POSITION 0.500000" in rpp_text
        assert "SOFFS 0.100000" in rpp_text
        assert "PLAYRATE 0.890899" in rpp_text
        assert "VOLPAN 0.707946" in rpp_text
        assert "<SOURCE WAVE" in rpp_text

        # DaVinci / Premiere FCPXML
        xml_path = export_fcpxml(store, layers, tmp_path / "scene.fcpxml", project_name="Scene01")
        raw_xml = xml_path.read_text(encoding="utf-8")
        assert "<!DOCTYPE fcpxml>" in raw_xml
        xml_no_doctype = raw_xml.replace("<!DOCTYPE fcpxml>\n", "")
        root = ET.fromstring(xml_no_doctype)
        assert root.tag == "fcpxml"
        assert root.attrib["version"] == "1.10"
        assets = root.findall("./resources/asset")
        assert len(assets) == 2
        clips = root.findall(".//asset-clip")
        assert len(clips) == 2
        assert clips[0].find("adjust-volume") is not None
        assert clips[0].find("timeMap") is not None
        assert clips[0].find("marker") is not None

        # LICENSES_USED.txt ledger (deduplicates shared Sonniss license).
        ledger = build_licenses_ledger(store, rids, out_path=tmp_path / "LICENSES_USED.txt")
        assert "FOLE_MetalHit_96k.wav" in ledger
        assert "IMPT_Thud_44k.wav" in ledger
        assert ledger.count("[License #") == 1
        assert "Sonniss GDC Royalty-Free Sound Effects License" in ledger

        # Complete ZIP bundle.
        zip_path = export_bundle_zip(store, layers, tmp_path / "scene_bundle.zip", project_name="Scene01")
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            names = set(zf.namelist())
            assert "LICENSES_USED.txt" in names
            assert "Scene01.rpp" in names
            assert "Scene01.fcpxml" in names
            assert "Scene01_mix_48k_24bit.wav" in names
            assert len([n for n in names if n.startswith("slices/") and n.endswith(".wav")]) == 2
    finally:
        store.close()


def test_cli_export_wav_slice(tmp_path: Path) -> None:
    store, rids = _setup_indexed_store(tmp_path)
    db_path = store.db_path
    store.close()

    out_wav = tmp_path / "cli_slice.wav"
    rc = cli_main(
        [
            "export",
            "--db",
            str(db_path),
            "--region",
            str(rids[0]),
            "--format",
            "wav-slice",
            "--out",
            str(out_wav),
        ]
    )
    assert rc == 0
    assert out_wav.is_file()
    assert sf.info(str(out_wav)).samplerate == 96_000


def test_cli_model_variant_auto_and_explicit(tmp_path: Path) -> None:
    parser = build_parser()
    db_arg = str(tmp_path / "cli_model.duckdb")

    for cmd in (
        ["index", str(tmp_path), "--db", db_arg],
        ["index", str(tmp_path), "--db", db_arg, "--model", "auto"],
        ["search", "--text", "rain", "--db", db_arg, "--model", "auto"],
        ["serve", "--db", db_arg, "--model", "auto"],
    ):
        args = parser.parse_args(cmd)
        cfg = _build_config(args)
        assert cfg.model_variant == "auto"

    for explicit in ("0.9b", "3b"):
        args = parser.parse_args(["serve", "--db", db_arg, "--model", explicit])
        cfg = _build_config(args)
        assert cfg.model_variant == explicit
        assert cfg.resolved_model_variant == explicit

    # Verify v2 CLI flags (--demos-dir, --similar, --ucs, --index-dtype, --target-impact-ms, muxed-mp4).
    serve_args = parser.parse_args(["serve", "--db", db_arg, "--demos-dir", str(tmp_path), "--index-dtype", "i8"])
    serve_cfg = _build_config(serve_args)
    assert serve_cfg.demos_dir == tmp_path
    assert serve_cfg.index_dtype == "i8"
    search_args = parser.parse_args(["search", "--similar", "1", "--ucs", "DOORS", "--db", db_arg])
    assert search_args.similar == 1 and search_args.ucs == "DOORS"
    export_args = parser.parse_args(
        ["export", "--region", "1", "--format", "reaper-rpp", "--out", str(tmp_path / "a.rpp"), "--target-impact-ms", "1000"]
    )
    assert export_args.target_impact_ms == 1000


def _make_short_silent_mp4(path: Path, frames: int = 48, fps: int = 24) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = 160
        stream.height = 90
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)
        for i in range(frames):
            rgb = np.full((90, 160, 3), (i * 5) % 255, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            vf.pts = i
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return path


def test_video_linked_rpp_fcpxml_muxed_mp4_and_fades(tmp_path: Path) -> None:
    store, rids = _setup_indexed_store(tmp_path)
    try:
        silent_mp4 = _make_short_silent_mp4(tmp_path / "ref_scene.mp4", frames=48, fps=24)
        layers = [
            SpotLayer(
                region_id=rids[0],
                offset_ms=0,
                gain_db=-1.0,
                fade_in_ms=25,
                fade_out_ms=30,
                name="Metal Bed",
            ),
            SpotLayer(
                region_id=rids[1],
                offset_ms=400,
                gain_db=0.0,
                fade_in_ms=15,
                fade_out_ms=15,
                name="Impact Hit",
            ),
        ]

        # Video-linked REAPER .rpp (Track 1 = Reference Video + FADEIN/FADEOUT).
        rpp_path = export_reaper_rpp(
            store,
            layers,
            tmp_path / "video_scene.rpp",
            project_name="VidScene",
            video_path=silent_mp4,
        )
        rpp_text = rpp_path.read_text(encoding="utf-8")
        assert rpp_text.count("<TRACK") == 3
        assert 'NAME "Reference Video"' in rpp_text
        assert "<SOURCE VIDEO" in rpp_text
        assert "FADEIN 1 0.025000 0 1 0 0" in rpp_text
        assert "FADEOUT 1 0.030000 0 1 0 0" in rpp_text

        # Video-linked FCPXML v1.10 (video asset + spine asset-clip + audio lanes).
        xml_path = export_fcpxml(
            store,
            layers,
            tmp_path / "video_scene.fcpxml",
            project_name="VidScene",
            video_path=silent_mp4,
        )
        raw_xml = xml_path.read_text(encoding="utf-8").replace("<!DOCTYPE fcpxml>\n", "")
        root = ET.fromstring(raw_xml)
        video_assets = [a for a in root.findall("./resources/asset") if a.attrib.get("hasVideo") == "1"]
        assert len(video_assets) == 1
        spine_video_clip = root.find(".//spine/asset-clip")
        assert spine_video_clip is not None
        assert len(spine_video_clip.findall("./asset-clip")) == 2

        # Muxed MP4 (stream-copied H.264 video + encoded 48kHz stereo AAC audio).
        out_mp4 = export_muxed_mp4(store, layers, silent_mp4, tmp_path / "spotted.mp4")
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
        with av.open(str(out_mp4)) as check_c:
            v_streams = [s for s in check_c.streams if s.type == "video"]
            a_streams = [s for s in check_c.streams if s.type == "audio"]
            assert len(v_streams) == 1
            assert len(a_streams) == 1
            assert a_streams[0].sample_rate == 48_000
            v_frames = sum(1 for _ in check_c.decode(v_streams[0]))
            assert v_frames == 48

        with av.open(str(out_mp4)) as check_a:
            a_stream = [s for s in check_a.streams if s.type == "audio"][0]
            chunks = [f.to_ndarray() for f in check_a.decode(a_stream)]
            assert chunks
            audio_arr = np.concatenate(chunks, axis=-1)
            assert float(np.max(np.abs(audio_arr))) > 0.05  # Non-silent AAC mixdown.
    finally:
        store.close()


def _write_delayed_transient_wav(
    path: Path,
    *,
    duration_s: float = 1.2,
    transient_s: float = 0.35,
    sr: int = 48_000,
) -> Path:
    """Create a deterministic SFX WAV with low-level room tone and a sharp burst at transient_s."""
    rng = np.random.default_rng(123)
    n = int(round(duration_s * sr))
    sig = (0.008 * rng.standard_normal(n)).astype(np.float32)
    onset = int(round(transient_s * sr))
    burst_len = int(round(0.18 * sr))
    t = np.arange(burst_len, dtype=np.float32) / float(sr)
    env = np.exp(-t * 28.0)
    burst = 0.85 * env * (
        0.6 * np.sin(2.0 * np.pi * 420.0 * t) + 0.4 * rng.standard_normal(burst_len).astype(np.float32)
    )
    end = min(n, onset + burst_len)
    sig[onset:end] += burst[: end - onset]
    sf.write(str(path), sig[:, None], sr, subtype="PCM_24")
    return path


def test_transient_peak_alignment_matches_visual_impact_frame(tmp_path: Path) -> None:
    pack_dir = tmp_path / "ImpactPack"
    pack_dir.mkdir(parents=True)
    hit_wav = _write_delayed_transient_wav(
        pack_dir / "IMPT_DelayedSlam_48k.wav",
        duration_s=1.2,
        transient_s=0.35,
        sr=48_000,
    )

    store = FoleyStore(tmp_path / "align_test.duckdb")
    try:
        scan, audio_2d = analyze_audio_file(hit_wav, tmp_path)
        vecs = np.zeros((len(scan.regions), 512), dtype=np.float32)
        vecs[:, 0] = 1.0
        _, rids = store.upsert_file_and_regions(scan, vecs, root_dir=tmp_path)
        rid = rids[0]

        # 1. Raw transient peak detection on clip with 350 ms pre-roll.
        raw_peak_ms, conf = detect_audio_transient_peak_ms(audio_2d, 48_000)
        assert abs(raw_peak_ms - 350.0) <= 20.0, f"Expected transient ~350ms, got {raw_peak_ms}ms"
        assert conf >= 0.5

        reg_peak_ms, _ = detect_region_transient_peak_ms(store, rid)
        # Note: analyze_audio_file may trim leading silence if below -42 dBFS; verify relative consistency.
        assert reg_peak_ms > 100.0

        # 2. Align to visual impact frame 24 at 24 fps (target = 1000 ms).
        base_layer = SpotLayer(region_id=rid, offset_ms=0, fade_in_ms=5, fade_out_ms=5)
        align = compute_transient_alignment(store, base_layer, impact_frame=24, fps=24.0)
        assert align.target_impact_ms == 1000
        assert align.target_frame == 24
        assert align.offset_ms == int(round(1000.0 - align.audio_transient_ms))
        assert align.offset_ms < 950  # Strictly earlier than naive clip-start alignment (1000 ms).

        mix = render_mixed_stem_array(store, [align.layer], total_duration_ms=2000, sample_rate=48_000)
        mix_peak_ms, _ = detect_audio_transient_peak_ms(mix, 48_000)
        assert abs(mix_peak_ms - 1000.0) <= 25.0, f"Aligned mix peak landed at {mix_peak_ms}ms vs 1000ms"

        # 3. Early impact edge case: target_ms < audio_transient_ms advances trim_start_ms instead of negative offset.
        early_target = max(40, int(reg_peak_ms * 0.4))
        early_align = compute_transient_alignment(store, base_layer, impact_time_ms=early_target)
        assert early_align.offset_ms == 0
        assert early_align.trim_start_ms > 0
        early_mix = render_mixed_stem_array(store, [early_align.layer], total_duration_ms=1200, sample_rate=48_000)
        early_peak_ms, _ = detect_audio_transient_peak_ms(early_mix, 48_000)
        assert abs(early_peak_ms - early_target) <= 25.0

        # 4. Pitch-shifted varispeed (+12 semitones = 2x speed halves played transient offset).
        pitched_layer = SpotLayer(region_id=rid, semitones=12.0)
        pitched_align = compute_transient_alignment(store, pitched_layer, impact_time_ms=1000)
        assert abs(pitched_align.audio_transient_ms - (reg_peak_ms / 2.0)) <= 2.0
        assert pitched_align.offset_ms > align.offset_ms

        # 5. Automatic alignment via SpotLayer.target_impact_ms in REAPER RPP & FCPXML exports.
        auto_layer = SpotLayer(region_id=rid, target_impact_ms=1000)
        rpp_path = export_reaper_rpp(store, [auto_layer], tmp_path / "aligned.rpp", fps=24.0)
        expected_pos = f"POSITION {align.offset_ms / 1000.0:.6f}"
        assert expected_pos in rpp_path.read_text(encoding="utf-8")

        # 6. End-to-end alignment from detect_video_motion events.
        silent_mp4 = tmp_path / "impact_ref.mp4"
        with av.open(str(silent_mp4), mode="w") as container:
            stream = container.add_stream("libx264", rate=24)
            stream.width = 160
            stream.height = 90
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, 24)
            for i in range(60):
                img = np.full((90, 160, 3), 25, dtype=np.uint8)
                if i >= 24:
                    # Sharp visual impact onset at frame 24 with smooth exponential fade.
                    fade = float(np.exp(-(i - 24) * 0.35))
                    val = int(round(25 + 220 * fade))
                    if val > 30:
                        img[25:65, 55:105, :] = val
                vf = av.VideoFrame.from_ndarray(img, format="rgb24")
                vf.pts = i
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode(None):
                container.mux(pkt)
        mot = detect_video_motion(silent_mp4)
        aligned_list = align_layers_to_motion_events(
            store, [base_layer], mot["events"], fps=mot["fps"], snap_to_frame=True
        )
        assert len(aligned_list) == 1
        assert aligned_list[0].target_frame == 24
        assert abs(aligned_list[0].target_impact_ms - 1000) <= 50
        direct_layer = align_layer_to_impact(store, base_layer, impact_time_ms=1000)
        assert direct_layer.offset_ms == align.offset_ms
    finally:
        store.close()


def _make_vp9_webm(
    path: Path,
    *,
    fps: Fraction = Fraction(30, 1),
    frames: int = 60,
    flash_frame: int | None = 36,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="webm") as container:
        stream = container.add_stream("libvpx-vp9", rate=fps)
        stream.width = 160
        stream.height = 90
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            img = np.full((90, 160, 3), 24, dtype=np.uint8)
            if flash_frame is not None and i >= flash_frame:
                fade = float(np.exp(-(i - flash_frame) * 0.4))
                val = round(24 + 225 * fade)
                if val > 30:
                    img[20:70, 50:110, :] = val
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return path


def _probe_stream_duration_s(path: Path) -> tuple[float, int, str]:
    with av.open(str(path)) as container:
        vs = next(s for s in container.streams if s.type == "video")
        codec = str(vs.codec_context.name or "")
        dur = (
            float(vs.duration * vs.time_base)
            if (vs.duration is not None and vs.time_base is not None)
            else float(container.duration) / float(av.time_base)
        )
        count = sum(1 for _ in container.decode(vs))
        return dur, count, codec


@pytest.mark.parametrize(
    ("fps", "frames"),
    [
        (Fraction(30, 1), 60),
        (Fraction(30000, 1001), 60),
        (Fraction(60, 1), 60),
    ],
)
def test_export_muxed_mp4_webm_pts_rescaling_duration(
    tmp_path: Path,
    fps: Fraction,
    frames: int,
) -> None:
    store, rids = _setup_indexed_store(tmp_path)
    try:
        webm_path = _make_vp9_webm(
            tmp_path / f"clip_{fps.numerator}_{fps.denominator}.webm",
            fps=fps,
            frames=frames,
            flash_frame=None,
        )
        expected_dur_s = float(frames / fps)
        out_mp4 = export_muxed_mp4(
            store,
            [SpotLayer(region_id=rids[0], offset_ms=0)],
            webm_path,
            tmp_path / f"out_{fps.numerator}_{fps.denominator}.mp4",
        )
        dur_s, out_frames, codec = _probe_stream_duration_s(out_mp4)
        assert codec == "h264"
        assert out_frames == frames
        frame_tol_s = (1.5 / float(fps))
        assert abs(dur_s - expected_dur_s) <= frame_tol_s, (
            f"Expected duration ~{expected_dur_s:.3f}s ({frames}f @ {fps}), got {dur_s:.3f}s"
        )
    finally:
        store.close()


def test_mixed_stem_and_muxed_mp4_fps_snap_parity(tmp_path: Path) -> None:
    pack_dir = tmp_path / "SnapPack"
    pack_dir.mkdir(parents=True)
    wav_path = _write_delayed_transient_wav(
        pack_dir / "IMPT_Snap_48k.wav",
        duration_s=1.0,
        transient_s=0.30,
        sr=48_000,
    )
    webm_path = _make_vp9_webm(tmp_path / "snap_30.webm", fps=Fraction(30, 1), frames=60, flash_frame=36)

    with FoleyStore(tmp_path / "snap.duckdb") as store:
        scan, _ = analyze_audio_file(wav_path, tmp_path)
        vec = np.zeros((len(scan.regions), 512), dtype=np.float32)
        vec[:, 0] = 1.0
        _, rids = store.upsert_file_and_regions(scan, vec, root_dir=tmp_path)

        # Off-grid target_impact_ms (1012ms) snaps identically to frame 30 (1000ms) at 30fps.
        layer = SpotLayer(region_id=rids[0], target_impact_ms=1012)
        mix_30 = render_mixed_stem_array(store, [layer], total_duration_ms=2000, sample_rate=48_000, fps=30.0)
        mix_unsnapped = render_mixed_stem_array(store, [layer], total_duration_ms=2000, sample_rate=48_000)

        peak_30, _ = detect_audio_transient_peak_ms(mix_30, 48_000)
        peak_unsnapped, _ = detect_audio_transient_peak_ms(mix_unsnapped, 48_000)
        assert abs(peak_30 - 1000.0) <= 20.0
        assert peak_unsnapped >= peak_30

        mp4_path = export_muxed_mp4(store, [layer], webm_path, tmp_path / "snap_out.mp4", total_duration_ms=2000)
        with av.open(str(mp4_path)) as c:
            a_stream = next(s for s in c.streams if s.type == "audio")
            chunks = [f.to_ndarray() for f in c.decode(a_stream)]
            aac_arr = np.concatenate(chunks, axis=-1).T
        peak_mp4, _ = detect_audio_transient_peak_ms(aac_arr, 48_000)
        assert abs(peak_mp4 - peak_30) <= 5.0


def test_cli_repack_search_envelope_impact_and_dtype_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import foleymatch.cli as cli_mod

    pack_dir = tmp_path / "CliPack"
    pack_dir.mkdir(parents=True)
    hit_wav = _write_delayed_transient_wav(
        pack_dir / "STEP_CliImpact_48k.wav",
        duration_s=1.2,
        transient_s=0.35,
        sr=48_000,
    )
    webm_path = _make_vp9_webm(tmp_path / "clip_30.webm", fps=Fraction(30, 1), frames=60, flash_frame=36)
    db_path = tmp_path / "cli_vault.duckdb"

    rng = np.random.default_rng(7)
    unit = rng.standard_normal(512).astype(np.float32)
    unit /= np.linalg.norm(unit)

    class _StubWeMM:
        def __init__(self, cfg, lazy=True):
            self.config = cfg

        def embed_video_file(self, path, **_kwargs):
            return unit

        def embed_text(self, texts, **_kwargs):
            return np.stack([unit for _ in texts], axis=0)

    monkeypatch.setattr(cli_mod, "WeMMEmbedder", _StubWeMM)

    with FoleyStore(db_path, dtype="f32") as store:
        scan, _ = analyze_audio_file(hit_wav, tmp_path)
        vecs = np.stack([unit for _ in scan.regions], axis=0)
        store.upsert_file_and_regions(scan, vecs, root_dir=tmp_path)
        store.save()

    # 1. Repack missing vault fails cleanly without creating an empty DB.
    missing_db = tmp_path / "does_not_exist.duckdb"
    assert cli_main(["repack", "--db", str(missing_db), "--dtype", "i8"]) == 2
    assert not missing_db.exists()
    capsys.readouterr()

    # 2. Repack f32 -> i8 via CLI JSON output.
    rc = cli_main(["repack", "--db", str(db_path), "--dtype", "i8", "--json"])
    assert rc == 0
    repack_out = json.loads(capsys.readouterr().out)
    assert repack_out["previous_dtype"] == "f32"
    assert repack_out["index_dtype"] == "i8"
    assert repack_out["vector_count"] >= 1
    assert repack_out["index_bytes"] < repack_out["previous_index_bytes"]

    # 2. Search with --video, --envelope-weight, --target-impact-ms, and mismatched --index-dtype warning.
    rc = cli_main(
        [
            "search",
            "--db",
            str(db_path),
            "--video",
            str(webm_path),
            "--envelope-weight",
            "0.35",
            "--target-impact-ms",
            "1200",
            "--index-dtype",
            "f32",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "foleymatch repack" in captured.err
    hits = json.loads(captured.out)
    assert len(hits) == 1
    assert "envelope_score" in hits[0]
    assert hits[0]["transient_peak_ms"] is not None
    assert hits[0]["recommended_offset_ms"] is not None
    assert hits[0]["recommended_offset_ms"] == max(0, 1200 - hits[0]["transient_peak_ms"])

    # 3. Text output mode prints env= and offset= when requested, and clamps offset >= 0.
    rc = cli_main(
        [
            "search",
            "--db",
            str(db_path),
            "--video",
            str(webm_path),
            "--envelope-weight",
            "0.35",
            "--target-impact-ms",
            "10",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "env=" in text_out
    assert "offset=0ms" in text_out


