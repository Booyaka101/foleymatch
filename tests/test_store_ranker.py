"""Unit tests for FoleyStore (DuckDB + USearch + BM25) and HybridRanker."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf

from foleymatch.ranker import HybridRanker, SearchRequest
from foleymatch.store import FoleyStore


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
