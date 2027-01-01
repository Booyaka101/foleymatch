"""Unit tests for FoleyStore (DuckDB + USearch + BM25) and HybridRanker."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Sequence

import duckdb
import numpy as np
import pytest
import soundfile as sf

import foleymatch.ranker as ranker_mod
from foleymatch.ranker import HybridRanker, SearchRequest, normalized_envelope_xcorr
from foleymatch.splitter import compute_audio_rms_envelope, detect_audio_transient_peak_ms
from foleymatch.store import FoleyStore, IndexQuantizationConfig


class _DeterministicTestEmbedder:
    """Deterministic 512d unit-test embedder separating spectral/keyword clusters."""

    embedding_dim = 512

    def __init__(self) -> None:
        self.batch_calls = 0
        self.last_text_instruction: str | None = None
        self.last_video_instruction: str | None = None

    def _basis(self, slot: int) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        vec[slot % self.embedding_dim] = 1.0
        return vec

    def embed_text(self, texts: Sequence[str], *, instruction: str | None = None) -> np.ndarray:
        self.last_text_instruction = instruction
        rows = []
        for text in texts:
            low = text.lower()
            if "rain" in low or "water" in low:
                rows.append(self._basis(1))
            elif "footstep" in low or "gravel" in low or "step" in low:
                rows.append(self._basis(2))
            elif "metal" in low or "door" in low:
                rows.append(self._basis(3))
            else:
                rows.append(self._basis(0))
        return np.stack(rows, axis=0)

    def embed_audio_samples(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        # Classify by dominant spectral frequency so distinct acoustic clips map to distinct axes.
        mono = samples.mean(axis=1) if samples.ndim == 2 else samples
        n = min(len(mono), 16384)
        spec = np.abs(np.fft.rfft(mono[:n]))
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
        dom_hz = float(freqs[int(np.argmax(spec))]) if spec.size else 0.0
        if dom_hz < 350.0:
            return self._basis(1)  # low-freq rain/rumble
        if dom_hz < 900.0:
            return self._basis(2)  # mid-freq gravel footsteps
        return self._basis(3)  # high-freq metal door

    def embed_audio_batch(
        self,
        clips: Sequence[np.ndarray],
        sample_rates: Sequence[int] | int,
        *,
        batch_size: int | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        self.batch_calls += 1
        srs = [sample_rates] * len(clips) if isinstance(sample_rates, int) else list(sample_rates)
        return np.stack(
            [self.embed_audio_samples(c, sr) for c, sr in zip(clips, srs)],
            axis=0,
        )

    def embed_audio_file(
        self,
        path: str | Path,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> np.ndarray:
        audio, sr = sf.read(str(path), dtype="float32")
        return self.embed_audio_samples(audio, sr)

    def embed_video_file(
        self,
        path: str | Path,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        use_audio: bool = False,
        instruction: str | None = None,
    ) -> np.ndarray:
        self.last_video_instruction = instruction
        name = Path(path).name.lower()
        if "metal" in name or "door" in name:
            return self._basis(3)
        if "rain" in name:
            return self._basis(1)
        return self._basis(2)


def _write_sine_wav(path: Path, freq_hz: float, duration_s: float, sr: int = 96_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_24")


def test_incremental_indexing_persistence_and_cleanup(tmp_path: Path) -> None:
    lib = tmp_path / "library"
    pack_weather = lib / "WeatherPack"
    pack_foley = lib / "FoleyPack"
    pack_weather.mkdir(parents=True)
    pack_foley.mkdir(parents=True)
    (pack_weather / "LICENSE.txt").write_text("WeatherPack CC0 License", encoding="utf-8")

    rain_wav = pack_weather / "RAIN_GentleLoop.wav"
    step_wav = pack_foley / "FEET_Gravel_Step_01.wav"
    door_wav = pack_foley / "DOOR_Metal_Latch.wav"
    corrupt_wav = pack_foley / "broken_empty.wav"

    _write_sine_wav(rain_wav, freq_hz=200.0, duration_s=2.0, sr=96_000)
    _write_sine_wav(step_wav, freq_hz=600.0, duration_s=0.6, sr=48_000)
    _write_sine_wav(door_wav, freq_hz=1500.0, duration_s=1.2, sr=96_000)
    corrupt_wav.write_bytes(b"")

    db_path = tmp_path / "vault.duckdb"
    embedder = _DeterministicTestEmbedder()

    # Pass 1: initial index.
    with FoleyStore(db_path) as store:
        summary1 = store.index_directory(lib, embedder)
        assert summary1["total"] == 4
        assert summary1["processed"] == summary1["total"]
        assert summary1["indexed"] == 3
        assert summary1["unchanged"] == 0
        assert summary1["skipped"] == 1
        assert summary1["removed"] == 0

        stats = store.get_stats()
        assert stats["file_count"] == 3
        assert stats["region_count"] == 3
        assert stats["skipped_count"] == 1
        assert stats["pack_count"] == 2

    # Pass 2: reopen from disk, verify zero re-indexing when unchanged.
    with FoleyStore(db_path) as store:
        summary2 = store.index_directory(lib, embedder)
        assert summary2["total"] == 4
        assert summary2["processed"] == summary2["total"]
        assert summary2["indexed"] == 0
        assert summary2["unchanged"] == 3
        assert summary2["skipped"] == 1

        # Modify rain_wav content and remove door_wav.
        _write_sine_wav(rain_wav, freq_hz=220.0, duration_s=2.5, sr=96_000)
        door_wav.unlink()

        summary3 = store.index_directory(lib, embedder)
        assert summary3["total"] == 3
        assert summary3["processed"] == summary3["total"]
        assert summary3["indexed"] == 1
        assert summary3["unchanged"] == 1
        assert summary3["removed"] == 1

        stats3 = store.get_stats()
        assert stats3["file_count"] == 2
        assert stats3["region_count"] == 2
        assert stats3["vector_count"] == 2

        # Verify license linkage survived modification.
        rain_file = store.get_file_by_path(rain_wav)
        assert rain_file is not None
        lic = store.get_license(rain_file["file_id"])
        assert lic is not None
        assert "WeatherPack CC0 License" in lic["license_text"]


def test_hybrid_ranker_modalities_and_filters(tmp_path: Path) -> None:
    lib = tmp_path / "sfx"
    _write_sine_wav(lib / "Weather" / "RAIN_Roof_01.wav", freq_hz=180.0, duration_s=3.0, sr=96_000)
    _write_sine_wav(lib / "Foley" / "FEET_Gravel_01.wav", freq_hz=550.0, duration_s=0.5, sr=48_000)
    _write_sine_wav(lib / "Foley" / "DOOR_Metal_01.wav", freq_hz=1800.0, duration_s=1.4, sr=96_000)

    db_path = tmp_path / "rank.duckdb"
    embedder = _DeterministicTestEmbedder()

    with FoleyStore(db_path) as store:
        store.index_directory(lib, embedder)
        ranker = HybridRanker(store, embedder=embedder)

        # Text hybrid search (vector + BM25).
        text_hits = ranker.search(SearchRequest(text="gravel footsteps", top_k=5))
        assert text_hits
        assert text_hits[0].filename == "FEET_Gravel_01.wav"
        assert text_hits[0].bm25_score > 0.0
        assert text_hits[0].vector_score > 0.9
        hit_dict = text_hits[0].to_dict()
        assert "waveform_peaks" in hit_dict
        assert hit_dict["bit_depth"] == 24

        # Silent video + text weighted fusion.
        fake_video = tmp_path / "scene_metal_door.mp4"
        fake_video.write_bytes(b"stub-path-only")
        video_hits = ranker.search(
            SearchRequest(
                video_path=fake_video,
                text="heavy slam",
                video_weight=0.8,
                text_weight=0.2,
                top_k=3,
            )
        )
        assert video_hits[0].filename == "DOOR_Metal_01.wav"

        # Reference audio search.
        ref_audio = tmp_path / "ref_rain.wav"
        _write_sine_wav(ref_audio, freq_hz=200.0, duration_s=0.4, sr=48_000)
        audio_hits = ranker.search(SearchRequest(audio_path=ref_audio, top_k=3))
        assert audio_hits[0].filename == "RAIN_Roof_01.wav"

        # Metadata filters: pack_filter, min_duration_ms, sample_rate_min.
        filtered = ranker.search(
            SearchRequest(
                text="door",
                pack_filter="Foley",
                min_duration_ms=1000,
                max_duration_ms=2000,
                sample_rate_min=96_000,
                top_k=5,
            )
        )
        assert len(filtered) == 1
        assert filtered[0].filename == "DOOR_Metal_01.wav"
        assert filtered[0].ucs_category == "DOORS"
        assert embedder.batch_calls >= 1
        assert embedder.last_text_instruction is not None
        assert embedder.last_video_instruction is not None

        # UCS category listing & filtering.
        cats = {c["category"] for c in store.list_ucs_categories()}
        assert {"RAIN", "FOOTSTEPS", "DOORS"}.issubset(cats)
        ucs_only = ranker.search(SearchRequest(text="sound", ucs_category="RAIN", top_k=5))
        assert ucs_only and all(h.ucs_category == "RAIN" for h in ucs_only)

        # Stored vector retrieval + Find Similar (excludes seed region itself).
        seed_hit = text_hits[0]
        vec = store.get_region_vector(seed_hit.region_id)
        assert vec is not None and vec.shape == (512,)
        file_regions = store.get_file_regions(seed_hit.file_id)
        assert len(file_regions) == 1
        sim_hits = HybridRanker(store, embedder=None).search(
            SearchRequest(similar_region_id=seed_hit.region_id, top_k=5)
        )
        assert sim_hits and all(h.region_id != seed_hit.region_id for h in sim_hits)


def _write_shaped_wav(path: Path, env_fn, freq_hz: float = 600.0, duration_s: float = 1.0, sr: int = 48_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    env = np.asarray(env_fn(t), dtype=np.float32)
    sig = (env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), sig[:, None], sr, subtype="PCM_24")


def test_envelope_xcorr_reranker_shape_and_lag_fidelity(tmp_path: Path) -> None:
    # 1. Direct unit tests for ZNCC shape & lag fidelity.
    t_grid = np.linspace(0.0, 1.0, 40, dtype=np.float64)
    pulse = np.exp(-((t_grid - 0.30) / 0.06) ** 2) + 0.8 * np.exp(-((t_grid - 0.70) / 0.06) ** 2)
    shifted = np.exp(-((t_grid - 0.38) / 0.06) ** 2) + 0.8 * np.exp(-((t_grid - 0.78) / 0.06) ** 2)
    crescendo = np.linspace(0.0, 1.0, 40, dtype=np.float64)

    corr_exact, lag_exact = normalized_envelope_xcorr(pulse, pulse)
    assert corr_exact > 0.99 and lag_exact == 0

    corr_lag, lag_bins = normalized_envelope_xcorr(pulse, shifted, max_lag_ratio=0.25)
    assert corr_lag > 0.95 and lag_bins > 0

    corr_mismatch, _ = normalized_envelope_xcorr(pulse, crescendo)
    assert corr_mismatch < 0.45

    corr_flat, lag_flat = normalized_envelope_xcorr(pulse, np.ones(40))
    assert corr_flat == 0.0 and lag_flat == 0

    # 2. End-to-end HybridRanker reranking with identical semantic embeddings (same freq = 600 Hz).
    lib = tmp_path / "env_sfx"
    # Candidate A: double-pulse envelope matching the video energy curve (with slight lag).
    _write_shaped_wav(
        lib / "Foley" / "STEP_DoublePulse_01.wav",
        lambda t: 0.03 + 0.85 * np.exp(-((t - 0.34) / 0.05) ** 2) + 0.70 * np.exp(-((t - 0.74) / 0.05) ** 2),
        freq_hz=600.0,
    )
    # Candidate B: slow late crescendo mismatched against the double-pulse video curve.
    _write_shaped_wav(
        lib / "Foley" / "STEP_LateSwell_02.wav",
        lambda t: 0.03 + 0.85 * (t**3),
        freq_hz=600.0,
    )

    video_energy_curve = [
        {"time_s": round(float(ts), 4), "energy": round(float(val), 4)}
        for ts, val in zip(t_grid, pulse, strict=True)
    ]

    db_path = tmp_path / "env_rank.duckdb"
    embedder = _DeterministicTestEmbedder()
    with FoleyStore(db_path) as store:
        store.index_directory(lib, embedder)
        ranker = HybridRanker(store, embedder=embedder)

        # Backwards compatible default (no energy_curve -> envelope_score stays 0.0).
        plain_hits = ranker.search(SearchRequest(text="step", top_k=5))
        assert len(plain_hits) == 2
        assert all(h.envelope_score == 0.0 for h in plain_hits)

        # With energy_curve + envelope_weight, matching double-pulse outranks late swell.
        reranked = ranker.search(
            SearchRequest(
                text="step",
                energy_curve=video_energy_curve,
                envelope_weight=0.4,
                target_impact_ms=1000,
                top_k=5,
            )
        )
        assert len(reranked) == 2
        assert reranked[0].filename == "STEP_DoublePulse_01.wav"
        assert reranked[0].envelope_score > 0.85
        assert reranked[0].envelope_score > reranked[1].envelope_score + 0.35
        assert reranked[0].transient_peak_ms is not None
        assert reranked[0].recommended_offset_ms is not None
        assert reranked[0].recommended_offset_ms < 1000


def test_usearch_i8_quantization_and_f32_backwards_compatibility(tmp_path: Path) -> None:
    lib = tmp_path / "quant_sfx"
    _write_sine_wav(lib / "Weather" / "RAIN_Quant_01.wav", freq_hz=200.0, duration_s=1.0, sr=48_000)
    _write_sine_wav(lib / "Foley" / "FEET_Quant_02.wav", freq_hz=600.0, duration_s=1.0, sr=48_000)
    _write_sine_wav(lib / "Foley" / "DOOR_Quant_03.wav", freq_hz=1600.0, duration_s=1.0, sr=48_000)

    # Create dense pseudo-random deterministic vectors to verify quantized cosine recall and size.
    rng = np.random.default_rng(99)
    dense_vecs = rng.standard_normal((3, 512)).astype(np.float32)
    dense_vecs /= np.linalg.norm(dense_vecs, axis=1, keepdims=True)

    class _DenseEmbedder(_DeterministicTestEmbedder):
        def embed_audio_samples(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
            mono = samples.mean(axis=1) if samples.ndim == 2 else samples
            spec = np.abs(np.fft.rfft(mono[: min(len(mono), 16384)]))
            freqs = np.fft.rfftfreq(min(len(mono), 16384), d=1.0 / float(sample_rate))
            dom_hz = float(freqs[int(np.argmax(spec))]) if spec.size else 0.0
            if dom_hz < 350.0:
                return dense_vecs[0]
            if dom_hz < 900.0:
                return dense_vecs[1]
            return dense_vecs[2]

    embedder = _DenseEmbedder()
    db_f32 = tmp_path / "vault_f32.duckdb"
    db_i8 = tmp_path / "vault_i8.duckdb"

    with FoleyStore(db_f32) as store_f32:
        assert store_f32.index_dtype == "f32"
        store_f32.index_directory(lib, embedder)
        assert store_f32.get_stats()["index_dtype"] == "f32"
        f32_top = store_f32.search_vector(dense_vecs[1], limit=3)

    qcfg = IndexQuantizationConfig(dtype="i8", connectivity=16, expansion_add=64, expansion_search=32)
    with FoleyStore(db_i8, quantization=qcfg) as store_i8:
        assert store_i8.index_dtype == "i8"
        store_i8.index_directory(lib, embedder)
        assert store_i8.get_stats()["index_dtype"] == "i8"
        i8_top = store_i8.search_vector(dense_vecs[1], limit=3)
        assert i8_top[0][0] == f32_top[0][0]
        assert i8_top[0][1] > 0.98

        # Stored quantized vector retrieval + Find Similar works cleanly.
        stored_vec = store_i8.get_region_vector(i8_top[0][0])
        assert stored_vec is not None and stored_vec.shape == (512,)
        assert float(np.dot(stored_vec, dense_vecs[1])) > 0.98

    f32_size = db_f32.with_suffix(".usearch").stat().st_size
    i8_size = db_i8.with_suffix(".usearch").stat().st_size
    assert i8_size < f32_size

    # Reopen persisted i8 index without explicit dtype arg: auto-detects 'i8'.
    with FoleyStore(db_i8) as reopened_i8:
        assert reopened_i8.index_dtype == "i8"
        res = reopened_i8.search_vector(dense_vecs[2], limit=1)
        assert res and res[0][1] > 0.98

    # Reopen existing f32 index cleanly (backwards compatibility), then repack in-place to i8.
    with FoleyStore(db_f32) as reopened_f32:
        assert reopened_f32.index_dtype == "f32"
        before_top = reopened_f32.search_vector(dense_vecs[0], limit=1)
        repack_info = reopened_f32.repack_index("i8", save=True)
        assert repack_info["previous_dtype"] == "f32"
        assert repack_info["index_dtype"] == "i8"
        assert repack_info["vector_count"] == 3
        assert repack_info["previous_index_bytes"] == f32_size
        assert repack_info["index_bytes"] < f32_size
        after_top = reopened_f32.search_vector(dense_vecs[0], limit=1)
        assert after_top[0][0] == before_top[0][0]
        assert after_top[0][1] > 0.98

    # Validation checks on invalid / conflicting quantization arguments.
    with pytest.raises(ValueError):
        IndexQuantizationConfig(dtype="int4")
    with pytest.raises(ValueError):
        FoleyStore(tmp_path / "bad.duckdb", dtype="f32", quantization=IndexQuantizationConfig(dtype="i8"))


def test_silent_audio_reranker_empty_i8_reload_and_repack_rollback(tmp_path: Path) -> None:
    # 1. Silent audio candidate and non-finite curves remain finite with zero NaN/div-by-zero
    silent = np.zeros((24_000, 2), dtype=np.float32)
    peak_ms, conf = detect_audio_transient_peak_ms(silent, 48_000)
    assert peak_ms == 0.0 and conf == 0.0
    env = compute_audio_rms_envelope(silent, 48_000, num_bins=64)
    assert env.shape == (64,) and np.all(env == 0.0)
    corr_s, lag_s = normalized_envelope_xcorr(np.linspace(0.0, 1.0, 32), env)
    assert corr_s == 0.0 and lag_s == 0
    corr_nan, lag_nan = normalized_envelope_xcorr(
        np.array([0.0, float("nan"), 1.0, 0.5]),
        np.linspace(0.0, 1.0, 32),
    )
    assert corr_nan == 0.0 and lag_nan == 0

    lib = tmp_path / "silent_lib"
    lib.mkdir(parents=True, exist_ok=True)
    sf.write(str(lib / "SILENT_Test_01.wav"), silent, 48_000, subtype="PCM_16")
    db_silent = tmp_path / "silent.duckdb"
    embedder = _DeterministicTestEmbedder()
    with FoleyStore(db_silent, dtype="i8") as store:
        store.index_directory(lib, embedder)
        ranker = HybridRanker(store, embedder=embedder)
        hits = ranker.search(
            SearchRequest(
                text="silent",
                energy_curve=[{"time_s": i * 0.1, "energy": float(i == 5)} for i in range(10)],
                envelope_weight=0.5,
                target_impact_ms=500,
                top_k=5,
            )
        )
        assert len(hits) == 1
        assert math.isfinite(hits[0].score)
        assert hits[0].envelope_score == 0.0
        assert hits[0].transient_peak_ms == 0
        assert hits[0].recommended_offset_ms == 500

    # 2. Empty i8 index persists and reloads with dtype='i8'
    db_empty = tmp_path / "empty_i8.duckdb"
    with FoleyStore(db_empty, embedding_dim=16, dtype="i8") as empty_st:
        assert empty_st.index_dtype == "i8"
        empty_st.save()
    with FoleyStore(db_empty, embedding_dim=16) as reloaded_empty:
        assert reloaded_empty.index_dtype == "i8"
        assert reloaded_empty.get_stats()["vector_count"] == 0

    # 3. repack_index rolls back cleanly on save failure without corrupting memory or disk
    db_rb = tmp_path / "rollback.duckdb"
    rng = np.random.default_rng(123)
    vec = rng.standard_normal(16).astype(np.float32)
    vec /= np.linalg.norm(vec)
    with FoleyStore(db_rb, embedding_dim=16, dtype="f32") as st_rb:
        st_rb._index.add(1, vec)
        st_rb.save()
        orig_bytes = st_rb.index_path.read_bytes()
        orig_path = st_rb.index_path
        st_rb.index_path = tmp_path / "missing_dir" / "fail.usearch"
        with pytest.raises((OSError, RuntimeError)):
            st_rb.repack_index("i8", save=True)
        assert st_rb.index_dtype == "f32"
        assert st_rb.search_vector(vec, limit=1)[0][0] == 1
        st_rb.index_path = orig_path
        assert orig_path.read_bytes() == orig_bytes


def test_duckdb_rms_envelope_cache_legacy_fallback_and_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    lib = tmp_path / "cache_sfx"
    _write_shaped_wav(
        lib / "Foley" / "STEP_Cached_01.wav",
        lambda t: 0.04 + 0.85 * np.exp(-((t - 0.30) / 0.05) ** 2),
        freq_hz=600.0,
    )
    _write_shaped_wav(
        lib / "Foley" / "STEP_Slow_02.wav",
        lambda t: 0.04 + 0.85 * (t**3),
        freq_hz=600.0,
    )

    t_grid = np.linspace(0.0, 1.0, 40, dtype=np.float64)
    pulse = np.exp(-((t_grid - 0.30) / 0.05) ** 2)
    curve = [{"time_s": float(ts), "energy": float(v)} for ts, v in zip(t_grid, pulse, strict=True)]

    db_path = tmp_path / "cached_env.duckdb"
    embedder = _DeterministicTestEmbedder()
    with FoleyStore(db_path) as store:
        store.index_directory(lib, embedder)
        region_rows = store._conn.execute("SELECT region_id, rms_envelope FROM regions").fetchall()
        assert len(region_rows) == 2
        for _rid, raw_env in region_rows:
            parsed = json.loads(raw_env)
            assert isinstance(parsed, list) and len(parsed) == 64

        # Envelope reranking must read cached DuckDB envelopes without hitting disk.
        def _forbid_read(*_args, **_kwargs):
            raise AssertionError("read_audio_file should not be called when rms_envelope is cached")

        monkeypatch.setattr(ranker_mod, "read_audio_file", _forbid_read)
        ranker = HybridRanker(store, embedder=embedder)
        hits = ranker.search(
            SearchRequest(
                text="step",
                energy_curve=curve,
                envelope_weight=0.5,
                top_k=5,
            )
        )
        assert hits[0].filename == "STEP_Cached_01.wav"
        assert hits[0].envelope_score > 0.85

    # Legacy DB without rms_envelope column migrates idempotently and falls back to read_audio_file.
    legacy_db = tmp_path / "legacy.duckdb"
    conn = duckdb.connect(str(legacy_db))
    conn.execute(
        """
        CREATE TABLE licenses (
            license_id INTEGER PRIMARY KEY, license_path VARCHAR UNIQUE NOT NULL,
            pack_root VARCHAR NOT NULL, sha256 VARCHAR NOT NULL, license_text VARCHAR NOT NULL
        );
        CREATE TABLE files (
            file_id INTEGER PRIMARY KEY, file_path VARCHAR UNIQUE NOT NULL,
            filename VARCHAR NOT NULL, pack VARCHAR NOT NULL, root_dir VARCHAR NOT NULL,
            sha256 VARCHAR NOT NULL, file_size BIGINT NOT NULL, mtime_ns BIGINT NOT NULL,
            sample_rate INTEGER NOT NULL, channels INTEGER NOT NULL, subtype VARCHAR NOT NULL,
            bit_depth INTEGER, duration_ms INTEGER NOT NULL, ucs_tokens VARCHAR NOT NULL,
            license_id INTEGER, indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE regions (
            region_id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, region_index INTEGER NOT NULL,
            start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, duration_ms INTEGER NOT NULL,
            sample_rate INTEGER NOT NULL, channels INTEGER NOT NULL, subtype VARCHAR NOT NULL,
            bit_depth INTEGER, peak_dbfs DOUBLE NOT NULL, lufs_approx DOUBLE NOT NULL,
            spectral_centroid_hz DOUBLE NOT NULL, transient_density DOUBLE NOT NULL,
            waveform_peaks VARCHAR NOT NULL
        );
        """
    )
    wav_path = lib / "Foley" / "STEP_Cached_01.wav"
    conn.execute(
        """
        INSERT INTO files (file_id, file_path, filename, pack, root_dir, sha256, file_size,
                           mtime_ns, sample_rate, channels, subtype, bit_depth, duration_ms, ucs_tokens)
        VALUES (1, ?, 'STEP_Cached_01.wav', 'Foley', ?, 'abc', 100, 1, 48000, 1, 'PCM_24', 24, 1000, '["step"]')
        """,
        [str(wav_path.resolve()), str(lib.resolve())],
    )
    conn.execute(
        """
        INSERT INTO regions (region_id, file_id, region_index, start_ms, end_ms, duration_ms,
                             sample_rate, channels, subtype, bit_depth, peak_dbfs, lufs_approx,
                             spectral_centroid_hz, transient_density, waveform_peaks)
        VALUES (1, 1, 0, 0, 1000, 1000, 48000, 1, 'PCM_24', 24, -1.0, -12.0, 600.0, 1.0, '[]')
        """
    )
    conn.close()

    monkeypatch.undo()
    read_calls = 0
    real_read = ranker_mod.read_audio_file

    def _counting_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(ranker_mod, "read_audio_file", _counting_read)
    with FoleyStore(legacy_db) as legacy_store:
        vec = np.zeros(512, dtype=np.float32)
        vec[2] = 1.0
        legacy_store._index.add(1, vec)
        reg = legacy_store.get_region(1)
        assert reg is not None and reg["rms_envelope"] == []
        legacy_hits = HybridRanker(legacy_store, embedder=embedder).search(
            SearchRequest(text="step", energy_curve=curve, envelope_weight=0.5, top_k=5)
        )
        assert legacy_hits and legacy_hits[0].envelope_score > 0.85
        assert read_calls == 1

    # Explicit dtype mismatch warning on existing vault (without auto_repack).
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="foleymatch.store"), FoleyStore(db_path, dtype="i8") as mismatch_store:
        assert mismatch_store.index_dtype == "f32"
    assert any("dtype='f32'" in rec.message and "dtype='i8'" in rec.message for rec in caplog.records)

    # Batch embedding fallback logs a warning instead of failing silently.
    class _FailingBatchEmbedder(_DeterministicTestEmbedder):
        def embed_audio_batch(self, clips, sample_rates, *, batch_size=None, instruction=None):
            raise RuntimeError("simulated batch OOM")

    db_fb = tmp_path / "fallback.duckdb"
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="foleymatch.store"), FoleyStore(db_fb) as fb_store:
        summary = fb_store.index_directory(lib, _FailingBatchEmbedder(), batch_size=4)
        assert summary["indexed"] == 2
    assert any("Batch audio embedding failed" in rec.message for rec in caplog.records)
