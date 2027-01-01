"""FastAPI backend tests for FoleyMatch Studio v2 using real synthesized WAV/MP4 fixtures."""

from __future__ import annotations

import io
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Sequence

import av
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import foleymatch
from foleymatch.config import AppConfig
from foleymatch.exporter import detect_audio_transient_peak_ms
from foleymatch.server import create_app
from foleymatch.store import FoleyStore


class DeterministicTestEmbedder:
    """Fast deterministic EmbedderProtocol implementation for API unit tests."""

    def __init__(self, embedding_dim: int = 512) -> None:
        self._dim = embedding_dim

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return "tencent/WeMM-Embedding-Omni-3B"

    @property
    def is_loaded(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_variant": "3b",
            "configured_model_variant": "auto",
            "embedding_dim": self._dim,
            "audio_batch_size": 8,
            "device": "cuda",
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "loaded": True,
            "cuda_available": True,
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "vram_allocated_mb": 6420.0,
            "vram_reserved_mb": 6670.0,
            "vram_total_mb": 24576.0,
        }

    def _unit_vec(self, seed_values: list[float]) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for i, val in enumerate(seed_values):
            vec[i % self._dim] += float(val)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            vec[0] = 1.0
            return vec
        return (vec / norm).astype(np.float32)

    def embed_text(self, texts: Sequence[str], *, instruction: str | None = None) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            is_footstep = 1.0 if any(k in lower for k in ("footstep", "boot", "gravel", "step", "feet")) else 0.1
            is_rain = 1.0 if any(k in lower for k in ("rain", "storm", "water", "noise")) else 0.1
            is_metal = 1.0 if any(k in lower for k in ("metal", "latch", "clang", "door")) else 0.1
            rows.append(self._unit_vec([is_footstep, is_rain, is_metal, 0.25]))
        return np.stack(rows, axis=0)

    def embed_audio_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        instruction: str | None = None,
    ) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        peak = float(np.max(np.abs(arr)) + 1e-12)
        crest = peak / rms
        zcr = float(np.mean(np.abs(np.diff(np.signbit(arr)))))
        is_impulsive = min(2.0, crest / 4.0)
        is_noisy = min(2.0, zcr * 4.0)
        is_tonal = max(0.1, 1.5 - is_noisy)
        return self._unit_vec([is_impulsive, is_noisy, is_tonal, 0.25])

    def embed_audio_batch(
        self,
        clips: Sequence[np.ndarray],
        sample_rates: Sequence[int] | int,
        *,
        batch_size: int | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        if not clips:
            return np.zeros((0, self._dim), dtype=np.float32)
        rates = [sample_rates] * len(clips) if isinstance(sample_rates, int) else list(sample_rates)
        return np.stack([self.embed_audio_samples(c, sr) for c, sr in zip(clips, rates)], axis=0)

    def embed_audio_file(
        self,
        path: str | Path,
        *,
        start_ms: float | None = None,
        end_ms: float | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        return self.embed_audio_samples(mono, sr)

    def embed_video_file(
        self,
        path: str | Path,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        use_audio: bool = False,
        max_frames: int | None = None,
        fps: float | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        frame_count = 0
        mean_luma = 0.0
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                rgb = frame.to_ndarray(format="rgb24")
                mean_luma += float(rgb.mean()) / 255.0
                frame_count += 1
                if frame_count >= 4:
                    break
        if frame_count == 0:
            raise ValueError("Video had no decodable frames")
        avg_luma = mean_luma / frame_count
        return self._unit_vec([1.0 + avg_luma * 0.2, 0.2, 0.3, 0.25])


def _write_synth_wav(path: Path, samples: np.ndarray, sample_rate: int = 96000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sample_rate, subtype="PCM_24")


def _write_silent_mp4(path: Path, duration_s: float = 2.0, fps: int = 12) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 160, 120
    total_frames = max(6, int(round(duration_s * fps)))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for idx in range(total_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            x0 = int((idx / total_frames) * (width - 30))
            # Flash bright impulse midway so motion detector has a crisp impact event
            if idx == total_frames // 2:
                img[15:105, 20:140, :] = 245
            else:
                img[40:80, x0 : x0 + 30, 0] = 220
                img[40:80, x0 : x0 + 30, 1] = 160
                img[40:80, x0 : x0 + 30, 2] = 40
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture()
def api_env(tmp_path: Path) -> dict[str, Any]:
    sfx_root = tmp_path / "sfx_vault"
    pack_dir = sfx_root / "Sonniss_TestPack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    (pack_dir / "LICENSE.txt").write_text(
        "Sonniss GDC Royalty-Free License (Test Fixture). Commercial use permitted. No AI training.",
        encoding="utf-8",
    )

    demos_dir = tmp_path / "sample_videos"
    demos_dir.mkdir(parents=True, exist_ok=True)
    demo_video = _write_silent_mp4(demos_dir / "campfire_flames_silent.mp4", duration_s=2.0, fps=12)

    sr = 96000
    rng = np.random.default_rng(42)

    # 1) UCS-named footsteps clip (1.4s, 96kHz 24-bit stereo)
    t_step = np.linspace(0, 1.4, int(sr * 1.4), endpoint=False, dtype=np.float32)
    step_mono = np.zeros_like(t_step)
    for onset in (0.15, 0.55, 0.95):
        idx = int(onset * sr)
        burst_len = int(0.06 * sr)
        env = np.exp(-np.linspace(0, 8, burst_len, dtype=np.float32))
        step_mono[idx : idx + burst_len] += 0.7 * env * rng.standard_normal(burst_len).astype(np.float32)
    _write_synth_wav(
        pack_dir / "FEETHmn_Gravel_Boot_01.wav",
        np.stack([step_mono, step_mono * 0.95], axis=1),
        sr,
    )

    # 2) UCS-named rain noise clip (2.2s, 96kHz 24-bit stereo)
    rain_len = int(sr * 2.2)
    rain_l = 0.25 * rng.standard_normal(rain_len).astype(np.float32)
    rain_r = 0.25 * rng.standard_normal(rain_len).astype(np.float32)
    _write_synth_wav(
        pack_dir / "RAINHvy_Rain_Steady_02.wav",
        np.stack([rain_l, rain_r], axis=1),
        sr,
    )

    # 3) UCS-named metal door latch clip (1.0s, 96kHz 24-bit mono)
    t_metal = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    metal = 0.6 * np.exp(-t_metal * 4.0) * (
        np.sin(2 * np.pi * 880 * t_metal) + 0.4 * np.sin(2 * np.pi * 1760 * t_metal)
    )
    _write_synth_wav(pack_dir / "DOORMetl_Latch_Clang_03.wav", metal.astype(np.float32), sr)

    # 4) Corrupt 0-byte file to verify graceful skipping
    (pack_dir / "CORRUPT_Empty_04.wav").write_bytes(b"")

    video_path = _write_silent_mp4(tmp_path / "scene_boots.mp4", duration_s=2.0, fps=12)

    cfg = AppConfig(
        db_path=tmp_path / "vault.duckdb",
        index_path=tmp_path / "vault.usearch",
        uploads_dir=tmp_path / "uploads",
        demos_dir=demos_dir,
        device="cpu",
    )
    store = FoleyStore(cfg.db_path, index_path=cfg.resolved_index_path, embedding_dim=cfg.embedding_dim)
    embedder = DeterministicTestEmbedder(embedding_dim=cfg.embedding_dim)
    app = create_app(config=cfg, store=store, embedder=embedder)

    with TestClient(app) as client:
        yield {
            "client": client,
            "store": store,
            "sfx_root": sfx_root,
            "pack_dir": pack_dir,
            "video_path": video_path,
            "demo_video": demo_video,
            "ref_wav": pack_dir / "FEETHmn_Gravel_Boot_01.wav",
        }
    store.close()


def _wait_for_index(client: TestClient, timeout_s: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get("/api/index/status")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("Indexing job did not finish before timeout")


def test_static_ui_and_cache_headers(api_env: dict[str, Any]) -> None:
    client: TestClient = api_env["client"]

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "FoleyMatch" in r_root.text
    assert "no-cache" in r_root.headers.get("cache-control", "")

    assert client.get("/favicon.ico").status_code == 204

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "no-cache" in r_js.headers.get("cache-control", "")
    assert "const FPS = 24" not in r_js.text
    assert "meta.fx_name" in r_js.text
    assert "state.videoFps" in r_js.text
    assert "envelope_weight" in r_js.text
    assert "envelope_score" in r_js.text
    assert "transient_peak_ms" in r_js.text
    assert "recommended_offset_ms" in r_js.text
    assert "target_impact_ms" in r_js.text

    assert 'id="envelope-weight"' in r_root.text
    assert client.app.version == foleymatch.__version__

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "no-cache" in r_css.headers.get("cache-control", "")


def test_index_stats_ucs_similar_and_search_modalities(api_env: dict[str, Any]) -> None:
    client: TestClient = api_env["client"]

    r0 = client.get("/api/stats")
    assert r0.status_code == 200
    s0 = r0.json()
    assert s0["file_count"] == 0
    assert s0["model"]["embedding_dim"] == 512
    assert s0["index_dtype"] == "f32"

    r_idx = client.post("/api/index", json={"directory": str(api_env["sfx_root"])})
    assert r_idx.status_code == 202
    final_status = _wait_for_index(client)
    assert final_status["status"] == "completed", final_status
    assert final_status["indexed_files"] == 3
    assert final_status["skipped_files"] == 1

    s1 = client.get("/api/stats").json()
    assert s1["file_count"] == 3
    assert s1["region_count"] >= 3
    assert s1["skipped_count"] == 1
    assert any(p["pack"] == "Sonniss_TestPack" for p in s1["packs"])
    assert isinstance(s1["ucs_categories"], list) and len(s1["ucs_categories"]) >= 2

    # Empty search rejected
    assert client.post("/api/search", data={}).status_code == 400

    # Text search + UCS fields
    r_text = client.post(
        "/api/search",
        data={"text": "gravel boot footsteps", "bm25_weight": "0.35", "limit": "10"},
    )
    assert r_text.status_code == 200
    top_hit = r_text.json()["hits"][0]
    assert top_hit["filename"] == "FEETHmn_Gravel_Boot_01.wav"
    assert top_hit["sample_rate"] == 96000
    assert top_hit["ucs_category"] is not None
    assert top_hit["license_file"] and "LICENSE.txt" in top_hit["license_file"]
    assert isinstance(top_hit["waveform_peaks"], list) and len(top_hit["waveform_peaks"]) > 10

    # UCS category filter
    rain_cat = next(c["category"] for c in s1["ucs_categories"] if "RAIN" in c["category"].upper())
    r_ucs = client.post("/api/search", data={"text": "sound", "ucs_category": rain_cat})
    assert r_ucs.status_code == 200
    ucs_hits = r_ucs.json()["hits"]
    assert len(ucs_hits) == 1
    assert ucs_hits[0]["filename"] == "RAINHvy_Rain_Steady_02.wav"

    # Find Similar (audio-to-audio via stored USearch vector)
    r_sim = client.post("/api/search", data={"similar_region_id": str(top_hit["region_id"])})
    assert r_sim.status_code == 200
    sim_hits = r_sim.json()["hits"]
    assert len(sim_hits) >= 1

    # Sibling regions endpoint
    r_file_regs = client.get(f"/api/file/{top_hit['file_id']}/regions")
    assert r_file_regs.status_code == 200
    fregs = r_file_regs.json()["regions"]
    assert len(fregs) >= 1
    assert fregs[0]["audio_url"] == f"/api/region/{fregs[0]['region_id']}/audio"

    # Video upload + search + reuse upload_id
    video_bytes = api_env["video_path"].read_bytes()
    r_vid = client.post(
        "/api/search",
        data={"start_s": "0.2", "end_s": "1.5", "video_weight": "0.8", "bm25_weight": "0.15"},
        files={"video": ("scene_boots.mp4", video_bytes, "video/mp4")},
    )
    assert r_vid.status_code == 200
    body_vid = r_vid.json()
    assert body_vid["upload_id"] is not None
    assert len(body_vid["hits"]) >= 1

    r_reuse = client.post(
        "/api/search",
        data={
            "upload_id": body_vid["upload_id"],
            "text": "rain",
            "min_duration_ms": "1800",
            "max_duration_ms": "3000",
        },
    )
    assert r_reuse.status_code == 200
    assert r_reuse.json()["hits"][0]["filename"] == "RAINHvy_Rain_Steady_02.wav"

    # Reference WAV upload search
    ref_bytes = api_env["ref_wav"].read_bytes()
    r_aud = client.post("/api/search", files={"audio": ("ref.wav", ref_bytes, "audio/wav")})
    assert r_aud.status_code == 200
    assert len(r_aud.json()["hits"]) >= 1


def test_demos_motion_and_range_streaming(api_env: dict[str, Any]) -> None:
    client: TestClient = api_env["client"]

    client.post("/api/index", json={"directory": str(api_env["sfx_root"])})
    assert _wait_for_index(client)["status"] == "completed"

    # List & load demo clip + path traversal rejection
    r_demos = client.get("/api/demos")
    assert r_demos.status_code == 200
    demos = r_demos.json()["demos"]
    assert len(demos) == 1
    assert demos[0]["filename"] == "campfire_flames_silent.mp4"
    assert demos[0]["label"] == "Campfire Flames"

    r_bad_demo = client.post("/api/demos/..%5Csecret.mp4/load")
    assert r_bad_demo.status_code in (400, 404)

    r_load = client.post("/api/demos/campfire_flames_silent.mp4/load")
    assert r_load.status_code == 200
    upload_id = r_load.json()["upload_id"]
    assert r_load.json()["video_url"] == f"/api/video/{upload_id}"

    # Motion detection endpoint
    r_mot = client.post(f"/api/video/{upload_id}/motion")
    assert r_mot.status_code == 200
    mot = r_mot.json()
    assert "events" in mot and "energy_curve" in mot
    assert mot["ego_compensated"] is True
    assert isinstance(mot["ego_motion"], list)
    assert mot["duration_s"] > 0

    # Video search with motion envelope cross-correlation reranking + target impact alignment
    r_env_search = client.post(
        "/api/search",
        data={
            "upload_id": upload_id,
            "text": "gravel",
            "envelope_weight": "0.3",
            "target_impact_ms": "1000",
            "limit": "5",
        },
    )
    assert r_env_search.status_code == 200
    env_body = r_env_search.json()
    assert env_body["query_summary"]["envelope_weight"] == pytest.approx(0.3)
    assert env_body["query_summary"]["target_impact_ms"] == 1000
    env_hits = env_body["hits"]
    assert env_hits
    assert "envelope_score" in env_hits[0]
    assert env_hits[0]["transient_peak_ms"] is not None
    assert env_hits[0]["recommended_offset_ms"] is not None

    # Video Range streaming (200, 206, 416)
    demo_bytes = api_env["demo_video"].read_bytes()
    v_full = client.get(f"/api/video/{upload_id}")
    assert v_full.status_code == 200
    assert v_full.headers.get("accept-ranges") == "bytes"
    assert v_full.content == demo_bytes

    v_part = client.get(f"/api/video/{upload_id}", headers={"Range": "bytes=0-1023"})
    assert v_part.status_code == 206
    assert v_part.headers["content-range"] == f"bytes 0-1023/{len(demo_bytes)}"
    assert v_part.content == demo_bytes[:1024]

    assert client.get(f"/api/video/{upload_id}", headers={"Range": "bytes=99999999-999999999"}).status_code == 416

    # Audio region Range streaming (200 + 206)
    hits = client.post("/api/search", data={"text": "gravel"}).json()["hits"]
    region_id = hits[0]["region_id"]
    a_full = client.get(f"/api/region/{region_id}/audio")
    assert a_full.status_code == 200
    assert a_full.content[:4] == b"RIFF"

    a_part = client.get(f"/api/region/{region_id}/audio", headers={"Range": "bytes=44-555"})
    assert a_part.status_code == 206
    assert a_part.headers["content-range"] == f"bytes 44-555/{len(a_full.content)}"
    assert a_part.content == a_full.content[44:556]


def test_export_all_six_formats_including_muxed_mp4(api_env: dict[str, Any], tmp_path: Path) -> None:
    client: TestClient = api_env["client"]

    client.post("/api/index", json={"directory": str(api_env["sfx_root"])})
    assert _wait_for_index(client)["status"] == "completed"

    # Upload video via standalone endpoint
    r_up = client.post(
        "/api/video/upload",
        files={"video": ("scene_boots.mp4", api_env["video_path"].read_bytes(), "video/mp4")},
    )
    assert r_up.status_code == 200
    upload_id = r_up.json()["upload_id"]

    hits = client.post("/api/search", data={"text": "gravel"}).json()["hits"]
    assert len(hits) >= 2
    r1, r2 = hits[0]["region_id"], hits[1]["region_id"]

    layers = [
        {
            "region_id": r1,
            "offset_ms": 150,
            "gain_db": -1.5,
            "semitones": 0.0,
            "trim_start_ms": 0,
            "trim_end_ms": 800,
            "fade_in_ms": 15,
            "fade_out_ms": 20,
        },
        {
            "region_id": r2,
            "offset_ms": 500,
            "gain_db": -6.0,
            "semitones": -2.0,
            "trim_start_ms": 100,
            "trim_end_ms": 900,
            "fade_in_ms": 10,
            "fade_out_ms": 15,
        },
    ]

    # 1) Lossless WAV slice (96kHz)
    res_slice = client.post("/api/export", json={"format": "wav-slice", "project_name": "scene01", "layers": [layers[0]]})
    assert res_slice.status_code == 200
    data_s, sr_s = sf.read(io.BytesIO(res_slice.content))
    assert sr_s == 96000 and len(data_s) > 0

    # 2) 48kHz Mixed Stem
    res_mix = client.post(
        "/api/export",
        json={"format": "mixed-stem", "project_name": "scene01", "total_duration_ms": 2000, "layers": layers},
    )
    assert res_mix.status_code == 200
    data_m, sr_m = sf.read(io.BytesIO(res_mix.content), always_2d=True)
    assert sr_m == 48000 and data_m.shape[1] == 2

    # 3) Video-linked REAPER .rpp with FADEIN/FADEOUT and Reference Video Track 1
    res_rpp = client.post(
        "/api/export",
        json={"format": "reaper-rpp", "project_name": "scene01", "fps": 24.0, "upload_id": upload_id, "layers": layers},
    )
    assert res_rpp.status_code == 200
    assert "<REAPER_PROJECT" in res_rpp.text
    assert "<SOURCE VIDEO" in res_rpp.text
    assert "FADEIN" in res_rpp.text and "FADEOUT" in res_rpp.text

    # 4) Video-linked DaVinci FCPXML
    res_xml = client.post(
        "/api/export",
        json={"format": "fcpxml", "project_name": "scene01", "fps": 24.0, "upload_id": upload_id, "layers": layers},
    )
    assert res_xml.status_code == 200
    root = ET.fromstring(res_xml.text)
    assert root.tag == "fcpxml"
    assert 'hasVideo="1"' in res_xml.text

    # 5) Bundle ZIP including LICENSES_USED.txt
    res_zip = client.post(
        "/api/export",
        json={"format": "bundle-zip", "project_name": "scene01", "upload_id": upload_id, "layers": layers},
    )
    assert res_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res_zip.content), "r") as zf:
        names = zf.namelist()
        assert any(name.endswith("LICENSES_USED.txt") for name in names), names
        assert any(name.endswith(".rpp") for name in names), names
        assert any(name.endswith(".fcpxml") for name in names), names
        assert any(name.endswith(".wav") for name in names), names

    # 6) Muxed Spotted MP4 (requires upload_id; verify real video + non-silent AAC audio via PyAV)
    assert client.post("/api/export", json={"format": "muxed-mp4", "layers": layers}).status_code == 400

    res_mp4 = client.post(
        "/api/export",
        json={"format": "muxed-mp4", "project_name": "scene01", "upload_id": upload_id, "layers": layers},
    )
    assert res_mp4.status_code == 200
    assert res_mp4.headers["content-type"] == "video/mp4"
    mp4_path = tmp_path / "exported_spotted.mp4"
    mp4_path.write_bytes(res_mp4.content)
    with av.open(str(mp4_path)) as container:
        assert len(container.streams.video) == 1
        assert len(container.streams.audio) == 1
        v_frames = sum(1 for _ in container.decode(video=0))
        container.seek(0)
        a_peak = 0.0
        a_samples = 0
        for a_frame in container.decode(audio=0):
            arr = a_frame.to_ndarray()
            a_samples += arr.size
            a_peak = max(a_peak, float(np.max(np.abs(arr))))
        assert v_frames >= 6
        assert a_samples > 0
        assert a_peak > 0.01


def test_api_repack_and_mixed_stem_fps_parity(api_env: dict[str, Any], tmp_path: Path) -> None:
    client: TestClient = api_env["client"]
    client.post("/api/index", json={"directory": str(api_env["sfx_root"])})
    assert _wait_for_index(client)["status"] == "completed"

    # Reject invalid dtype and verify f32 -> i8 -> f32 repack reporting byte sizes.
    assert client.post("/api/index/repack", json={"dtype": "int4"}).status_code == 422

    r_i8 = client.post("/api/index/repack", json={"dtype": "i8"})
    assert r_i8.status_code == 200
    body_i8 = r_i8.json()
    assert body_i8["previous_dtype"] == "f32"
    assert body_i8["index_dtype"] == "i8"
    assert body_i8["vector_count"] >= 3
    assert body_i8["index_bytes"] < body_i8["previous_index_bytes"]
    assert client.get("/api/stats").json()["index_dtype"] == "i8"

    r_f32 = client.post("/api/index/repack", json={"dtype": "f32"})
    assert r_f32.status_code == 200
    assert r_f32.json()["index_dtype"] == "f32"

    # Verify mixed-stem and muxed-mp4 snap target_impact_ms identically via payload.fps.
    webm_path = tmp_path / "api_clip_30.webm"
    with av.open(str(webm_path), mode="w", format="webm") as c:
        st = c.add_stream("libvpx-vp9", rate=30)
        st.width = 160
        st.height = 90
        st.pix_fmt = "yuv420p"
        for i in range(60):
            img = np.full((90, 160, 3), 20 if i != 30 else 235, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for p in st.encode(vf):
                c.mux(p)
        for p in st.encode(None):
            c.mux(p)

    r_up = client.post(
        "/api/video/upload",
        files={"video": ("api_clip_30.webm", webm_path.read_bytes(), "video/webm")},
    )
    assert r_up.status_code == 200
    upload_id = r_up.json()["upload_id"]
    mot = client.post(f"/api/video/{upload_id}/motion").json()
    assert abs(mot["fps"] - 30.0) < 0.05

    hits = client.post("/api/search", data={"text": "gravel"}).json()["hits"]
    layer = {"region_id": hits[0]["region_id"], "target_impact_ms": 1012}

    r_mix = client.post(
        "/api/export",
        json={
            "format": "mixed-stem",
            "project_name": "parity",
            "total_duration_ms": 2000,
            "fps": mot["fps"],
            "layers": [layer],
        },
    )
    assert r_mix.status_code == 200
    mix_arr, mix_sr = sf.read(io.BytesIO(r_mix.content), always_2d=True)

    r_mp4 = client.post(
        "/api/export",
        json={
            "format": "muxed-mp4",
            "project_name": "parity",
            "total_duration_ms": 2000,
            "fps": mot["fps"],
            "upload_id": upload_id,
            "layers": [layer],
        },
    )
    assert r_mp4.status_code == 200
    mp4_path = tmp_path / "parity.mp4"
    mp4_path.write_bytes(r_mp4.content)
    with av.open(str(mp4_path)) as c:
        vs = c.streams.video[0]
        dur_s = float(vs.duration * vs.time_base)
        assert abs(dur_s - 2.0) <= (1.5 / 30.0)
        a_chunks = [f.to_ndarray() for f in c.decode(audio=0)]
        aac_arr = np.concatenate(a_chunks, axis=-1).T

    peak_mix, _ = detect_audio_transient_peak_ms(mix_arr, mix_sr)
    peak_mp4, _ = detect_audio_transient_peak_ms(aac_arr, 48_000)
    assert abs(peak_mix - peak_mp4) <= 5.0
