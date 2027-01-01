"""DuckDB metadata store, USearch HNSW cosine vector index, and deterministic BM25 search."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import duckdb
import numpy as np
from usearch.index import Index as USearchIndex
from usearch.index import ScalarKind

from foleymatch.config import VALID_INDEX_DTYPES
from foleymatch.splitter import (
    DEFAULT_MAX_REGION_MS,
    DEFAULT_OVERLAP_MS,
    AudioFileScan,
    DiscoveredLicense,
    analyze_audio_file,
    compute_file_sha256,
    discover_audio_files,
    iter_region_audio,
    normalize_path_str,
    tokenize_text,
)

DEFAULT_EMBEDDING_DIM: int = 512
DEFAULT_INDEX_DTYPE: str = "f32"

logger = logging.getLogger(__name__)

_SCALAR_KIND_TO_DTYPE: dict[ScalarKind, str] = {
    ScalarKind.F32: "f32",
    ScalarKind.F16: "f16",
    ScalarKind.I8: "i8",
}


def _normalize_index_dtype(dtype: str) -> str:
    """Validate and normalize a USearch scalar quantization dtype string."""
    cleaned = str(dtype).strip().lower()
    if cleaned not in VALID_INDEX_DTYPES:
        raise ValueError(
            f"Unsupported USearch index dtype {dtype!r}; expected one of {VALID_INDEX_DTYPES}"
        )
    return cleaned


def _scalar_kind_to_dtype(kind: Any) -> str:
    """Convert a USearch ScalarKind enum (or string) into canonical dtype label."""
    if isinstance(kind, ScalarKind) and kind in _SCALAR_KIND_TO_DTYPE:
        return _SCALAR_KIND_TO_DTYPE[kind]
    name = str(getattr(kind, "name", kind)).strip().lower()
    if name in VALID_INDEX_DTYPES:
        return name
    return DEFAULT_INDEX_DTYPE


def _detect_persisted_index_dtype(index_path: Path) -> str | None:
    """Inspect a persisted .usearch index header to detect its scalar dtype."""
    if not index_path.exists() or index_path.stat().st_size == 0:
        return None
    try:
        meta = USearchIndex.metadata(str(index_path))
        if isinstance(meta, dict) and "kind_scalar" in meta:
            return _scalar_kind_to_dtype(meta["kind_scalar"])
    except Exception:
        return None
    return None


@dataclass(frozen=True, slots=True)
class IndexQuantizationConfig:
    """Explicit USearch HNSW scalar quantization and graph construction configuration."""

    dtype: str = DEFAULT_INDEX_DTYPE
    connectivity: int = 16
    expansion_add: int = 128
    expansion_search: int = 64

    def __post_init__(self) -> None:
        norm_dtype = _normalize_index_dtype(self.dtype)
        object.__setattr__(self, "dtype", norm_dtype)
        if int(self.connectivity) < 2:
            raise ValueError(f"connectivity must be >= 2, got {self.connectivity}")
        if int(self.expansion_add) < 1:
            raise ValueError(f"expansion_add must be >= 1, got {self.expansion_add}")
        if int(self.expansion_search) < 1:
            raise ValueError(f"expansion_search must be >= 1, got {self.expansion_search}")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS licenses (
    license_id INTEGER PRIMARY KEY,
    license_path VARCHAR UNIQUE NOT NULL,
    pack_root VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    license_text VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    file_id INTEGER PRIMARY KEY,
    file_path VARCHAR UNIQUE NOT NULL,
    filename VARCHAR NOT NULL,
    pack VARCHAR NOT NULL,
    root_dir VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    file_size BIGINT NOT NULL,
    mtime_ns BIGINT NOT NULL,
    sample_rate INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    subtype VARCHAR NOT NULL,
    bit_depth INTEGER,
    duration_ms INTEGER NOT NULL,
    ucs_tokens VARCHAR NOT NULL,
    ucs_category VARCHAR,
    cat_id VARCHAR,
    bwf_meta VARCHAR,
    license_id INTEGER,
    indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS regions (
    region_id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL,
    region_index INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    sample_rate INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    subtype VARCHAR NOT NULL,
    bit_depth INTEGER,
    peak_dbfs DOUBLE NOT NULL,
    lufs_approx DOUBLE NOT NULL,
    spectral_centroid_hz DOUBLE NOT NULL,
    transient_density DOUBLE NOT NULL,
    waveform_peaks VARCHAR NOT NULL,
    rms_envelope VARCHAR
);

CREATE TABLE IF NOT EXISTS skipped_files (
    file_path VARCHAR PRIMARY KEY,
    root_dir VARCHAR NOT NULL,
    reason VARCHAR NOT NULL,
    skipped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def _l2_normalize_vector(vec: np.ndarray, expected_dim: int) -> np.ndarray:
    """Validate shape and L2-normalize a 1D float32 embedding vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != expected_dim:
        raise ValueError(f"Expected embedding dim {expected_dim}, got {arr.shape[0]}")
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return np.ascontiguousarray(arr, dtype=np.float32)


def _parse_json_float_list(raw: str | None) -> list[float]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [float(v) for v in parsed]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return []


def _row_to_region_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    """Convert a joined region+file+license SQL row into the standard public dict."""
    (
        region_id,
        file_id,
        region_index,
        start_ms,
        end_ms,
        duration_ms,
        sample_rate,
        channels,
        subtype,
        bit_depth,
        peak_dbfs,
        lufs_approx,
        spectral_centroid_hz,
        transient_density,
        waveform_peaks_json,
        rms_envelope_json,
        file_path,
        filename,
        pack,
        ucs_tokens_json,
        ucs_category,
        cat_id,
        bwf_meta_json,
        license_id,
        license_path,
        sibling_count,
    ) = row
    bwf_meta: dict[str, Any] = {}
    if bwf_meta_json:
        try:
            parsed = json.loads(bwf_meta_json)
            if isinstance(parsed, dict):
                bwf_meta = parsed
        except json.JSONDecodeError:
            pass
    return {
        "region_id": int(region_id),
        "file_id": int(file_id),
        "region_index": int(region_index),
        "file_path": str(file_path),
        "filename": str(filename),
        "pack": str(pack),
        "start_ms": int(start_ms),
        "end_ms": int(end_ms),
        "duration_ms": int(duration_ms),
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "subtype": str(subtype),
        "bit_depth": int(bit_depth) if bit_depth is not None else None,
        "peak_dbfs": float(peak_dbfs),
        "lufs_approx": float(lufs_approx),
        "spectral_centroid_hz": float(spectral_centroid_hz),
        "transient_density": float(transient_density),
        "waveform_peaks": _parse_json_float_list(waveform_peaks_json),
        "rms_envelope": _parse_json_float_list(rms_envelope_json),
        "ucs_tokens": json.loads(ucs_tokens_json) if ucs_tokens_json else [],
        "ucs_category": str(ucs_category) if ucs_category else None,
        "cat_id": str(cat_id) if cat_id else None,
        "bwf_meta": bwf_meta,
        "license_id": int(license_id) if license_id is not None else None,
        "license_path": str(license_path) if license_path is not None else None,
        "sibling_count": int(sibling_count) if sibling_count is not None else 1,
    }


_REGION_SELECT_SQL = """
SELECT
    r.region_id,
    r.file_id,
    r.region_index,
    r.start_ms,
    r.end_ms,
    r.duration_ms,
    r.sample_rate,
    r.channels,
    r.subtype,
    r.bit_depth,
    r.peak_dbfs,
    r.lufs_approx,
    r.spectral_centroid_hz,
    r.transient_density,
    r.waveform_peaks,
    r.rms_envelope,
    f.file_path,
    f.filename,
    f.pack,
    f.ucs_tokens,
    f.ucs_category,
    f.cat_id,
    f.bwf_meta,
    f.license_id,
    l.license_path,
    (SELECT COUNT(*) FROM regions r2 WHERE r2.file_id = f.file_id) AS sibling_count
FROM regions r
JOIN files f ON f.file_id = r.file_id
LEFT JOIN licenses l ON l.license_id = f.license_id
"""


class FoleyStore:
    """Thread-safe DuckDB + USearch vector store with deterministic Okapi BM25 search."""

    def __init__(
        self,
        db_path: str | Path,
        index_path: str | Path | None = None,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        *,
        dtype: str | None = None,
        quantization: IndexQuantizationConfig | None = None,
        auto_repack: bool = False,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path = (
            Path(index_path).resolve()
            if index_path is not None
            else self.db_path.with_suffix(".usearch")
        )
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = int(embedding_dim)
        self._lock = threading.RLock()

        if quantization is not None and dtype is not None:
            norm_dt = _normalize_index_dtype(dtype)
            if norm_dt != quantization.dtype:
                raise ValueError(
                    f"Conflicting dtype={dtype!r} and quantization.dtype={quantization.dtype!r}"
                )
        explicit_quant = quantization is not None or dtype is not None
        requested_q = (
            quantization
            if quantization is not None
            else IndexQuantizationConfig(dtype=dtype or DEFAULT_INDEX_DTYPE)
        )

        self._conn = duckdb.connect(str(self.db_path))
        self._conn.execute(_SCHEMA_SQL)
        # Idempotent schema migrations for pre-existing vaults.
        self._conn.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS ucs_category VARCHAR")
        self._conn.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS cat_id VARCHAR")
        self._conn.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS bwf_meta VARCHAR")
        self._conn.execute("ALTER TABLE regions ADD COLUMN IF NOT EXISTS rms_envelope VARCHAR")

        has_existing_index = self.index_path.exists() and self.index_path.stat().st_size > 0
        persisted_dtype = _detect_persisted_index_dtype(self.index_path) if has_existing_index else None
        active_dtype = persisted_dtype if (has_existing_index and persisted_dtype is not None) else requested_q.dtype

        self._quantization = IndexQuantizationConfig(
            dtype=active_dtype,
            connectivity=requested_q.connectivity,
            expansion_add=requested_q.expansion_add,
            expansion_search=requested_q.expansion_search,
        )
        self._index = self._build_index(self._quantization)
        if has_existing_index:
            self._index.load(str(self.index_path))
            loaded_dtype = _scalar_kind_to_dtype(self._index.dtype)
            if loaded_dtype != self._quantization.dtype:
                self._quantization = IndexQuantizationConfig(
                    dtype=loaded_dtype,
                    connectivity=self._quantization.connectivity,
                    expansion_add=self._quantization.expansion_add,
                    expansion_search=self._quantization.expansion_search,
                )
            if explicit_quant and requested_q.dtype != self._quantization.dtype:
                if auto_repack:
                    self.repack_index(requested_q, save=True)
                else:
                    logger.warning(
                        "Existing USearch index %s uses dtype=%r; requested dtype=%r was not applied. "
                        "Use repack_index(%r, save=True) or 'foleymatch repack --dtype %s' to convert it.",
                        self.index_path,
                        self._quantization.dtype,
                        requested_q.dtype,
                        requested_q.dtype,
                        requested_q.dtype,
                    )

        # Cached in-memory BM25 structures, rebuilt lazily after mutations.
        self._bm25_dirty = True
        self._bm25_docs: list[tuple[int, list[int], Counter[str], int]] = []
        self._bm25_df: dict[str, int] = {}
        self._bm25_avgdl: float = 1.0
        self._bm25_vocab: tuple[str, ...] = ()

    def _build_index(self, qcfg: IndexQuantizationConfig) -> USearchIndex:
        return USearchIndex(
            ndim=self.embedding_dim,
            metric="cos",
            dtype=qcfg.dtype,
            connectivity=qcfg.connectivity,
            expansion_add=qcfg.expansion_add,
            expansion_search=qcfg.expansion_search,
        )

    @property
    def index_dtype(self) -> str:
        """Active USearch scalar quantization dtype ('f32', 'f16', or 'i8')."""
        return self._quantization.dtype

    @property
    def quantization(self) -> IndexQuantizationConfig:
        """Active USearch quantization and HNSW configuration."""
        return self._quantization

    def repack_index(
        self,
        target: str | IndexQuantizationConfig,
        *,
        save: bool = True,
    ) -> dict[str, Any]:
        """Rebuild the in-memory and persisted USearch index with a new scalar dtype (e.g. 'i8')."""
        target_q = (
            target
            if isinstance(target, IndexQuantizationConfig)
            else IndexQuantizationConfig(
                dtype=_normalize_index_dtype(target),
                connectivity=self._quantization.connectivity,
                expansion_add=self._quantization.expansion_add,
                expansion_search=self._quantization.expansion_search,
            )
        )
        with self._lock:
            prev_dtype = self._quantization.dtype
            prev_bytes = self.index_path.stat().st_size if self.index_path.exists() else 0
            new_index = self._build_index(target_q)
            keys = [int(k) for k in self._index.keys]
            repacked = 0
            for key in keys:
                vec = self.get_region_vector(key)
                if vec is not None:
                    new_index.add(key, vec)
                    repacked += 1
            if save:
                tmp_path = self.index_path.with_name(
                    f"{self.index_path.name}.repack.{os.getpid()}.tmp"
                )
                try:
                    new_index.save(str(tmp_path))
                    os.replace(tmp_path, self.index_path)
                except Exception:
                    try:
                        if tmp_path.exists():
                            tmp_path.unlink()
                    except OSError:
                        pass
                    raise
            self._index = new_index
            self._quantization = target_q
            index_bytes = self.index_path.stat().st_size if self.index_path.exists() else 0
            return {
                "previous_dtype": prev_dtype,
                "index_dtype": self._quantization.dtype,
                "vector_count": repacked,
                "previous_index_bytes": int(prev_bytes),
                "index_bytes": int(index_bytes),
            }

    def __enter__(self) -> "FoleyStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def save(self) -> None:
        """Persist USearch index to disk and checkpoint DuckDB."""
        with self._lock:
            self._index.save(str(self.index_path))
            self._conn.execute("CHECKPOINT")

    def close(self) -> None:
        """Persist vector index and close DuckDB connection."""
        with self._lock:
            try:
                self._index.save(str(self.index_path))
            finally:
                self._conn.close()

    def _next_id(self, table: str, col: str) -> int:
        row = self._conn.execute(f"SELECT COALESCE(MAX({col}), 0) + 1 FROM {table}").fetchone()
        return int(row[0]) if row else 1

    def _upsert_license(self, lic: DiscoveredLicense | None) -> int | None:
        if lic is None:
            return None
        existing = self._conn.execute(
            "SELECT license_id, sha256 FROM licenses WHERE license_path = ?",
            [lic.license_path],
        ).fetchone()
        if existing is not None:
            lic_id, existing_sha = int(existing[0]), str(existing[1])
            if existing_sha != lic.sha256:
                self._conn.execute(
                    """
                    UPDATE licenses
                    SET pack_root = ?, sha256 = ?, license_text = ?
                    WHERE license_id = ?
                    """,
                    [lic.pack_root, lic.sha256, lic.license_text, lic_id],
                )
            return lic_id

        lic_id = self._next_id("licenses", "license_id")
        self._conn.execute(
            """
            INSERT INTO licenses (license_id, license_path, pack_root, sha256, license_text)
            VALUES (?, ?, ?, ?, ?)
            """,
            [lic_id, lic.license_path, lic.pack_root, lic.sha256, lic.license_text],
        )
        return lic_id

    def _remove_vectors(self, region_ids: Iterable[int]) -> None:
        for rid in region_ids:
            try:
                self._index.remove(int(rid))
            except Exception:
                pass

    def get_file_by_path(self, file_path: str | Path) -> dict[str, Any] | None:
        """Look up an indexed file row by canonical path."""
        norm = normalize_path_str(file_path)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT file_id, file_path, filename, pack, root_dir, sha256,
                       file_size, mtime_ns, sample_rate, channels, subtype,
                       bit_depth, duration_ms, ucs_tokens, ucs_category,
                       cat_id, bwf_meta, license_id
                FROM files
                WHERE file_path = ?
                """,
                [norm],
            ).fetchone()
            if row is None:
                return None
            return {
                "file_id": int(row[0]),
                "file_path": str(row[1]),
                "filename": str(row[2]),
                "pack": str(row[3]),
                "root_dir": str(row[4]),
                "sha256": str(row[5]),
                "file_size": int(row[6]),
                "mtime_ns": int(row[7]),
                "sample_rate": int(row[8]),
                "channels": int(row[9]),
                "subtype": str(row[10]),
                "bit_depth": int(row[11]) if row[11] is not None else None,
                "duration_ms": int(row[12]),
                "ucs_tokens": json.loads(row[13]) if row[13] else [],
                "ucs_category": str(row[14]) if row[14] else None,
                "cat_id": str(row[15]) if row[15] else None,
                "bwf_meta": json.loads(row[16]) if row[16] else {},
                "license_id": int(row[17]) if row[17] is not None else None,
            }

    def upsert_file_and_regions(
        self,
        scan: AudioFileScan,
        embeddings: np.ndarray,
        root_dir: str | Path = "",
    ) -> tuple[int, list[int]]:
        """Insert or replace one audio file, its timestamped regions, and their vectors."""
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb[None, :]
        if emb.shape != (len(scan.regions), self.embedding_dim):
            raise ValueError(
                f"Embeddings shape {emb.shape} does not match "
                f"({len(scan.regions)}, {self.embedding_dim})"
            )

        norm_vectors = np.stack(
            [_l2_normalize_vector(emb[i], self.embedding_dim) for i in range(len(scan.regions))],
            axis=0,
        )
        root_str = normalize_path_str(root_dir) if root_dir else ""
        ucs_json = json.dumps(scan.ucs_tokens, ensure_ascii=False)
        bwf_json = json.dumps(scan.bwf_meta, ensure_ascii=False) if scan.bwf_meta else "{}"

        with self._lock:
            license_id = self._upsert_license(scan.license)
            existing = self._conn.execute(
                "SELECT file_id FROM files WHERE file_path = ?",
                [scan.file_path],
            ).fetchone()

            if existing is not None:
                file_id = int(existing[0])
                old_region_rows = self._conn.execute(
                    "SELECT region_id FROM regions WHERE file_id = ?",
                    [file_id],
                ).fetchall()
                old_region_ids = [int(r[0]) for r in old_region_rows]
                self._remove_vectors(old_region_ids)
                self._conn.execute("DELETE FROM regions WHERE file_id = ?", [file_id])
                self._conn.execute(
                    """
                    UPDATE files
                    SET filename = ?, pack = ?, root_dir = ?, sha256 = ?,
                        file_size = ?, mtime_ns = ?, sample_rate = ?, channels = ?,
                        subtype = ?, bit_depth = ?, duration_ms = ?,
                        ucs_tokens = ?, ucs_category = ?, cat_id = ?, bwf_meta = ?,
                        license_id = ?, indexed_at = now()
                    WHERE file_id = ?
                    """,
                    [
                        scan.filename,
                        scan.pack,
                        root_str,
                        scan.sha256,
                        scan.file_size,
                        scan.mtime_ns,
                        scan.sample_rate,
                        scan.channels,
                        scan.subtype,
                        scan.bit_depth,
                        scan.duration_ms,
                        ucs_json,
                        scan.ucs_category,
                        scan.cat_id,
                        bwf_json,
                        license_id,
                        file_id,
                    ],
                )
            else:
                file_id = self._next_id("files", "file_id")
                self._conn.execute(
                    """
                    INSERT INTO files (
                        file_id, file_path, filename, pack, root_dir, sha256,
                        file_size, mtime_ns, sample_rate, channels, subtype,
                        bit_depth, duration_ms, ucs_tokens, ucs_category,
                        cat_id, bwf_meta, license_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        file_id,
                        scan.file_path,
                        scan.filename,
                        scan.pack,
                        root_str,
                        scan.sha256,
                        scan.file_size,
                        scan.mtime_ns,
                        scan.sample_rate,
                        scan.channels,
                        scan.subtype,
                        scan.bit_depth,
                        scan.duration_ms,
                        ucs_json,
                        scan.ucs_category,
                        scan.cat_id,
                        bwf_json,
                        license_id,
                    ],
                )

            # Clear any previous skipped record if this file now indexed cleanly.
            self._conn.execute("DELETE FROM skipped_files WHERE file_path = ?", [scan.file_path])

            region_ids: list[int] = []
            next_rid = self._next_id("regions", "region_id")
            for idx, region in enumerate(scan.regions):
                rid = next_rid + idx
                region_ids.append(rid)
                self._conn.execute(
                    """
                    INSERT INTO regions (
                        region_id, file_id, region_index, start_ms, end_ms,
                        duration_ms, sample_rate, channels, subtype, bit_depth,
                        peak_dbfs, lufs_approx, spectral_centroid_hz,
                        transient_density, waveform_peaks, rms_envelope
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        rid,
                        file_id,
                        idx,
                        region.start_ms,
                        region.end_ms,
                        region.duration_ms,
                        region.sample_rate,
                        region.channels,
                        region.subtype,
                        region.bit_depth,
                        region.peak_dbfs,
                        region.lufs_approx,
                        region.spectral_centroid_hz,
                        region.transient_density,
                        json.dumps(region.waveform_peaks),
                        json.dumps(region.rms_envelope) if region.rms_envelope else None,
                    ],
                )
                self._index.add(rid, norm_vectors[idx])

            self._bm25_dirty = True
            return file_id, region_ids

    def record_skipped_file(
        self,
        file_path: str | Path,
        reason: str,
        root_dir: str | Path = "",
    ) -> None:
        """Log a corrupt or unreadable audio file without aborting indexing."""
        norm = normalize_path_str(file_path)
        root_str = normalize_path_str(root_dir) if root_dir else ""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO skipped_files (file_path, root_dir, reason, skipped_at)
                VALUES (?, ?, ?, now())
                ON CONFLICT (file_path) DO UPDATE
                SET root_dir = excluded.root_dir,
                    reason = excluded.reason,
                    skipped_at = excluded.skipped_at
                """,
                [norm, root_str, str(reason)],
            )

    def remove_missing_files(
        self,
        root_dir: str | Path,
        existing_paths: set[str],
    ) -> int:
        """Remove indexed files under root_dir that no longer exist on disk."""
        root_str = normalize_path_str(root_dir)
        prefix = root_str.rstrip("\\/") + os.sep
        norm_existing = {p.lower() for p in existing_paths}

        with self._lock:
            rows = self._conn.execute(
                "SELECT file_id, file_path, root_dir FROM files"
            ).fetchall()
            to_delete: list[tuple[int, str]] = []
            for fid, fpath, froot in rows:
                f_str = str(fpath)
                in_root = (
                    str(froot).lower() == root_str.lower()
                    or f_str.lower().startswith(prefix.lower())
                )
                if in_root and f_str.lower() not in norm_existing:
                    to_delete.append((int(fid), f_str))

            for fid, f_str in to_delete:
                r_rows = self._conn.execute(
                    "SELECT region_id FROM regions WHERE file_id = ?",
                    [fid],
                ).fetchall()
                self._remove_vectors([int(r[0]) for r in r_rows])
                self._conn.execute("DELETE FROM regions WHERE file_id = ?", [fid])
                self._conn.execute("DELETE FROM files WHERE file_id = ?", [fid])
                self._conn.execute("DELETE FROM skipped_files WHERE file_path = ?", [f_str])

            # Also clean skipped_files under root_dir that no longer exist on disk.
            skipped_rows = self._conn.execute(
                "SELECT file_path, root_dir FROM skipped_files"
            ).fetchall()
            for spath, sroot in skipped_rows:
                s_str = str(spath)
                in_root = (
                    str(sroot).lower() == root_str.lower()
                    or s_str.lower().startswith(prefix.lower())
                )
                if in_root and s_str.lower() not in norm_existing:
                    self._conn.execute("DELETE FROM skipped_files WHERE file_path = ?", [s_str])

            if to_delete:
                self._bm25_dirty = True
            return len(to_delete)

    def get_stats(self) -> dict[str, Any]:
        """Return vault statistics for CLI and Web UI."""
        with self._lock:
            file_count = int(self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            region_count = int(self._conn.execute("SELECT COUNT(*) FROM regions").fetchone()[0])
            skipped_count = int(
                self._conn.execute("SELECT COUNT(*) FROM skipped_files").fetchone()[0]
            )
            total_duration_ms = int(
                self._conn.execute("SELECT COALESCE(SUM(duration_ms), 0) FROM regions").fetchone()[0]
            )
            packs = self.list_packs()
            ucs_categories = self.list_ucs_categories()
            return {
                "file_count": file_count,
                "region_count": region_count,
                "pack_count": len(packs),
                "packs": packs,
                "ucs_categories": ucs_categories,
                "skipped_count": skipped_count,
                "total_duration_ms": total_duration_ms,
                "vector_count": int(len(self._index)),
                "db_path": str(self.db_path),
                "index_path": str(self.index_path),
                "embedding_dim": self.embedding_dim,
                "index_dtype": self.index_dtype,
            }

    def _list_grouped_counts(
        self,
        column: str,
        key_name: str,
        *,
        include_duration: bool,
        non_empty_only: bool,
        order_sql: str,
    ) -> list[dict[str, Any]]:
        where_sql = f"WHERE f.{column} IS NOT NULL AND f.{column} <> ''" if non_empty_only else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    f.{column},
                    COUNT(DISTINCT f.file_id) AS file_count,
                    COUNT(r.region_id) AS region_count,
                    COALESCE(SUM(r.duration_ms), 0) AS total_duration_ms
                FROM files f
                LEFT JOIN regions r ON r.file_id = f.file_id
                {where_sql}
                GROUP BY f.{column}
                ORDER BY {order_sql}
                """
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item: dict[str, Any] = {
                    key_name: str(r[0]),
                    "file_count": int(r[1]),
                    "region_count": int(r[2]),
                }
                if include_duration:
                    item["total_duration_ms"] = int(r[3])
                out.append(item)
            return out

    def list_packs(self) -> list[dict[str, Any]]:
        """List indexed sound packs with file/region counts and duration."""
        return self._list_grouped_counts(
            "pack", "pack", include_duration=True, non_empty_only=False, order_sql="f.pack ASC"
        )

    def list_ucs_categories(self) -> list[dict[str, Any]]:
        """List discovered UCS categories with file and region counts."""
        return self._list_grouped_counts(
            "ucs_category",
            "category",
            include_duration=False,
            non_empty_only=True,
            order_sql="region_count DESC, f.ucs_category ASC",
        )

    def _query_regions(self, clause_sql: str, params: Sequence[Any]) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(f"{_REGION_SELECT_SQL} {clause_sql}", list(params)).fetchall()
            return [_row_to_region_dict(row) for row in rows]

    def get_file_regions(self, file_id: int) -> list[dict[str, Any]]:
        """Return all timestamped regions belonging to file_id in chronological order."""
        return self._query_regions(
            "WHERE r.file_id = ? ORDER BY r.region_index ASC, r.start_ms ASC",
            [int(file_id)],
        )

    def get_region_vector(self, region_id: int) -> np.ndarray | None:
        """Retrieve the stored 512d L2-normalized embedding for region_id from USearch."""
        with self._lock:
            key = int(region_id)
            try:
                if key not in self._index:
                    return None
                raw = self._index.get(key)
            except Exception:
                return None
            if raw is None:
                return None
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            if arr.shape[0] != self.embedding_dim:
                return None
            return _l2_normalize_vector(arr, self.embedding_dim)

    def get_region(self, region_id: int) -> dict[str, Any] | None:
        """Fetch full region + parent file + license metadata by region_id."""
        rows = self._query_regions("WHERE r.region_id = ?", [int(region_id)])
        return rows[0] if rows else None

    def get_regions(self, region_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        """Batch-fetch region metadata dicts keyed by region_id."""
        ids = [int(r) for r in region_ids]
        if not ids:
            return {}
        placeholders = ", ".join("?" for _ in ids)
        return {
            item["region_id"]: item
            for item in self._query_regions(f"WHERE r.region_id IN ({placeholders})", ids)
        }

    def get_license(self, file_id: int) -> dict[str, Any] | None:
        """Return the discovered license record linked to file_id, or None."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT l.license_id, l.license_path, l.pack_root, l.sha256, l.license_text
                FROM files f
                JOIN licenses l ON l.license_id = f.license_id
                WHERE f.file_id = ?
                """,
                [int(file_id)],
            ).fetchone()
            if row is None:
                return None
            return {
                "license_id": int(row[0]),
                "license_path": str(row[1]),
                "pack_root": str(row[2]),
                "sha256": str(row[3]),
                "license_text": str(row[4]),
            }

    def get_skipped_files(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recently logged corrupt/skipped audio files."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT file_path, root_dir, reason, skipped_at
                FROM skipped_files
                ORDER BY skipped_at DESC, file_path ASC
                LIMIT ?
                """,
                [int(limit)],
            ).fetchall()
            return [
                {
                    "file_path": str(r[0]),
                    "root_dir": str(r[1]),
                    "reason": str(r[2]),
                    "skipped_at": str(r[3]),
                }
                for r in rows
            ]

    def search_vector(self, vec: np.ndarray, limit: int = 50) -> list[tuple[int, float]]:
        """Search USearch HNSW cosine index, returning [(region_id, cosine_sim), ...]."""
        with self._lock:
            size = len(self._index)
            if size == 0 or limit <= 0:
                return []
            query = _l2_normalize_vector(vec, self.embedding_dim)
            k = min(int(limit), size)
            matches = self._index.search(query, k)
            keys = np.asarray(matches.keys, dtype=np.int64).reshape(-1)
            distances = np.asarray(matches.distances, dtype=np.float32).reshape(-1)

            results: list[tuple[int, float]] = []
            for key, dist in zip(keys, distances):
                # USearch cosine distance = 1 - cos_sim.
                sim = float(max(-1.0, min(1.0, 1.0 - float(dist))))
                results.append((int(key), sim))
            results.sort(key=lambda item: (-item[1], item[0]))
            return results

    def _ensure_bm25_cache(self) -> None:
        if not self._bm25_dirty:
            return
        file_rows = self._conn.execute(
            """
            SELECT file_id, filename, pack, ucs_tokens, ucs_category, cat_id, bwf_meta
            FROM files
            ORDER BY file_id ASC
            """
        ).fetchall()
        reg_rows = self._conn.execute(
            "SELECT file_id, region_id FROM regions ORDER BY file_id ASC, region_id ASC"
        ).fetchall()
        regions_by_file: dict[int, list[int]] = defaultdict(list)
        for fid, rid in reg_rows:
            regions_by_file[int(fid)].append(int(rid))

        docs: list[tuple[int, list[int], Counter[str], int]] = []
        df: dict[str, int] = defaultdict(int)
        total_len = 0

        for fid, filename, pack, ucs_json, ucs_category, cat_id, bwf_json in file_rows:
            fid_int = int(fid)
            rids = regions_by_file.get(fid_int, [])
            if not rids:
                continue
            tokens: list[str] = []
            tokens.extend(tokenize_text(str(filename)))
            tokens.extend(tokenize_text(str(pack)))
            if ucs_category:
                tokens.extend(tokenize_text(str(ucs_category)))
            if cat_id:
                tokens.extend(tokenize_text(str(cat_id)))
            if ucs_json:
                try:
                    tokens.extend(str(t).lower() for t in json.loads(ucs_json))
                except json.JSONDecodeError:
                    pass
            if bwf_json:
                try:
                    bwf = json.loads(bwf_json)
                    if isinstance(bwf, dict):
                        for k in ("fx_name", "description", "designer", "library", "ucs_subcategory"):
                            if bwf.get(k):
                                tokens.extend(tokenize_text(str(bwf[k])))
                        for kw in bwf.get("keywords", []):
                            tokens.extend(tokenize_text(str(kw)))
                except json.JSONDecodeError:
                    pass
            tf = Counter(tokens)
            dl = sum(tf.values())
            total_len += dl
            for term in tf:
                df[term] += 1
            docs.append((fid_int, rids, tf, dl))

        self._bm25_docs = docs
        self._bm25_df = dict(df)
        self._bm25_avgdl = (total_len / len(docs)) if docs else 1.0
        self._bm25_vocab = tuple(sorted(df.keys()))
        self._bm25_dirty = False

    def search_bm25(
        self,
        query: str,
        limit: int = 50,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[int, float]]:
        """Deterministic Okapi BM25 over filename, pack, folder, and UCS tokens."""
        query_tokens = tokenize_text(query)
        if not query_tokens or limit <= 0:
            return []

        with self._lock:
            self._ensure_bm25_cache()
            n_docs = len(self._bm25_docs)
            if n_docs == 0:
                return []

            # Expand query tokens with prefix matches when exact term is missing.
            weighted_terms: list[tuple[str, float]] = []
            seen_terms: set[str] = set()
            for qtok in query_tokens:
                if qtok in self._bm25_df:
                    if qtok not in seen_terms:
                        weighted_terms.append((qtok, 1.0))
                        seen_terms.add(qtok)
                elif len(qtok) >= 3:
                    for vocab_term in self._bm25_vocab:
                        if vocab_term.startswith(qtok) and vocab_term not in seen_terms:
                            weighted_terms.append((vocab_term, 0.65))
                            seen_terms.add(vocab_term)

            if not weighted_terms:
                return []

            scored_regions: list[tuple[int, float]] = []
            for _fid, region_ids, tf, dl in self._bm25_docs:
                score = 0.0
                for term, weight in weighted_terms:
                    freq = tf.get(term, 0)
                    if freq <= 0:
                        continue
                    doc_freq = self._bm25_df[term]
                    idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                    denom = freq + k1 * (1.0 - b + b * (dl / self._bm25_avgdl))
                    score += weight * idf * ((freq * (k1 + 1.0)) / denom)
                if score > 0.0:
                    for rid in region_ids:
                        scored_regions.append((rid, float(score)))

            scored_regions.sort(key=lambda item: (-item[1], item[0]))
            return scored_regions[: int(limit)]

    def index_directory(
        self,
        root_dir: str | Path,
        embedder: Any,
        *,
        max_region_ms: int = DEFAULT_MAX_REGION_MS,
        overlap_ms: int = DEFAULT_OVERLAP_MS,
        batch_size: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Incrementally index all supported audio files under root_dir."""
        return index_directory(
            self,
            root_dir,
            embedder,
            max_region_ms=max_region_ms,
            overlap_ms=overlap_ms,
            batch_size=batch_size,
            progress_callback=progress_callback,
        )


def _embed_region_clips(
    embedder: Any,
    clips: list[np.ndarray],
    sample_rate: int,
    embedding_dim: int,
) -> np.ndarray:
    """Embed one or more mono region arrays using the embedder contract."""
    vectors: list[np.ndarray] = []
    for clip in clips:
        vec = embedder.embed_audio_samples(clip, sample_rate)
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0]
        vectors.append(_l2_normalize_vector(arr, embedding_dim))
    return np.stack(vectors, axis=0)


def _flush_pending_batch(
    store: FoleyStore,
    embedder: Any,
    pending: list[tuple[AudioFileScan, list[np.ndarray]]],
    root: Path,
    eff_batch_size: int,
    summary: dict[str, Any],
) -> None:
    """Embed and persist a cross-file batch of decoded audio clips cleanly."""
    if not pending:
        return
    use_batch = callable(getattr(embedder, "embed_audio_batch", None)) and eff_batch_size > 1
    if use_batch:
        flat_clips: list[np.ndarray] = []
        flat_srs: list[int] = []
        counts: list[int] = []
        for scan, clips in pending:
            flat_clips.extend(clips)
            flat_srs.extend([scan.sample_rate] * len(clips))
            counts.append(len(clips))
        try:
            batch_vecs = np.asarray(
                embedder.embed_audio_batch(flat_clips, flat_srs, batch_size=eff_batch_size),
                dtype=np.float32,
            )
            if batch_vecs.ndim == 1:
                batch_vecs = batch_vecs[None, :]
            cursor = 0
            for (scan, _clips), count in zip(pending, counts):
                file_vecs = batch_vecs[cursor : cursor + count]
                cursor += count
                _, region_ids = store.upsert_file_and_regions(scan, file_vecs, root_dir=root)
                summary["indexed"] += 1
                summary["regions_indexed"] += len(region_ids)
                summary["processed"] += 1
            pending.clear()
            return
        except Exception as exc:
            # Fall back to isolated per-file embedding so one failing clip cannot taint others.
            logger.warning(
                "Batch audio embedding failed for %d file(s) (%s); falling back to per-file embedding.",
                len(pending),
                exc,
            )

    for scan, clips in pending:
        try:
            embeddings = _embed_region_clips(embedder, clips, scan.sample_rate, store.embedding_dim)
            _, region_ids = store.upsert_file_and_regions(scan, embeddings, root_dir=root)
            summary["indexed"] += 1
            summary["regions_indexed"] += len(region_ids)
        except Exception as exc:
            store.record_skipped_file(scan.file_path, str(exc), root_dir=root)
            summary["skipped"] += 1
        finally:
            summary["processed"] += 1
    pending.clear()


def index_directory(
    store: FoleyStore,
    root_dir: str | Path,
    embedder: Any,
    *,
    max_region_ms: int = DEFAULT_MAX_REGION_MS,
    overlap_ms: int = DEFAULT_OVERLAP_MS,
    batch_size: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Shared SHA-256 resumable incremental indexing pipeline with cross-file GPU batching."""
    root = Path(root_dir).resolve()
    audio_files = discover_audio_files(root)
    existing_paths = {normalize_path_str(p) for p in audio_files}

    cfg = getattr(embedder, "config", None)
    configured_bs = getattr(cfg, "resolved_audio_batch_size", None)
    if configured_bs is None:
        configured_bs = getattr(cfg, "audio_batch_size", None)
    has_batch_api = callable(getattr(embedder, "embed_audio_batch", None))
    if batch_size is not None:
        eff_batch_size = max(1, int(batch_size))
    elif configured_bs is not None:
        eff_batch_size = max(1, int(configured_bs))
    else:
        eff_batch_size = 8 if has_batch_api else 1

    summary: dict[str, Any] = {
        "root_dir": str(root),
        "total": len(audio_files),
        "processed": 0,
        "indexed": 0,
        "unchanged": 0,
        "skipped": 0,
        "removed": 0,
        "regions_indexed": 0,
    }

    def emit(phase: str, current_file: str = "") -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": phase,
                    "current_file": current_file,
                    **summary,
                }
            )

    emit("scanning")
    license_cache: dict[Path, DiscoveredLicense | None] = {}
    pending: list[tuple[AudioFileScan, list[np.ndarray]]] = []
    pending_clip_count = 0

    for path in audio_files:
        norm_path = normalize_path_str(path)
        emit("indexing", norm_path)
        try:
            sha256 = compute_file_sha256(path)
            existing = store.get_file_by_path(norm_path)
            if existing is not None and existing["sha256"] == sha256:
                summary["unchanged"] += 1
                summary["processed"] += 1
                continue

            scan, audio_2d = analyze_audio_file(
                path,
                root,
                max_region_ms=max_region_ms,
                overlap_ms=overlap_ms,
                license_cache=license_cache,
                precomputed_sha256=sha256,
            )
            clips = iter_region_audio(audio_2d, scan.sample_rate, scan.regions)
            pending.append((scan, clips))
            pending_clip_count += len(clips)

            if pending_clip_count >= eff_batch_size:
                _flush_pending_batch(store, embedder, pending, root, eff_batch_size, summary)
                pending_clip_count = 0
        except Exception as exc:
            store.record_skipped_file(norm_path, str(exc), root_dir=root)
            summary["skipped"] += 1
            summary["processed"] += 1

    if pending:
        _flush_pending_batch(store, embedder, pending, root, eff_batch_size, summary)

    summary["removed"] = store.remove_missing_files(root, existing_paths)
    store.save()
    emit("done")
    return summary
