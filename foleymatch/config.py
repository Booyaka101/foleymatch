"""Configuration for FoleyMatch."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ModelVariant = Literal["auto", "0.9b", "3b"]
ResolvedModelVariant = Literal["0.9b", "3b"]
IndexDtype = Literal["f32", "f16", "i8"]

VALID_INDEX_DTYPES: tuple[str, ...] = ("f32", "f16", "i8")

MODEL_VARIANTS: dict[str, str] = {
    "0.9b": "tencent/WeMM-Embedding-Omni-0.9B",
    "3b": "tencent/WeMM-Embedding-Omni-3B",
}

AUTO_3B_MIN_VRAM_GB: float = 12.0
# 12 GB in decimal bytes (12e9 ~= 11.18 GiB), cleanly above 8-10 GB cards while
# accommodating 12 GB GPUs whose Windows WDDM driver reports ~11.9-12.0 GiB.
AUTO_3B_MIN_VRAM_BYTES: int = int(AUTO_3B_MIN_VRAM_GB * 1_000_000_000)


def detect_cuda_total_vram_bytes(device: str = "cuda") -> int | None:
    """Return total CUDA VRAM in bytes for the target device, or None if unavailable."""
    if not str(device).lower().startswith("cuda"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        dev_idx = 0
        if ":" in device:
            try:
                dev_idx = int(device.split(":", 1)[1])
            except ValueError:
                dev_idx = 0
        props = torch.cuda.get_device_properties(dev_idx)
        return int(props.total_memory)
    except Exception:
        return None


def resolve_model_variant(variant: str, device: str = "cuda") -> ResolvedModelVariant:
    """Resolve 'auto' to '3b' when CUDA total VRAM >= 12 GB and '0.9b' otherwise."""
    if variant == "0.9b":
        return "0.9b"
    if variant == "3b":
        return "3b"
    if variant == "auto":
        total_vram = detect_cuda_total_vram_bytes(device)
        if total_vram is not None and total_vram >= AUTO_3B_MIN_VRAM_BYTES:
            return "3b"
        return "0.9b"
    valid = ", ".join(["auto", *sorted(MODEL_VARIANTS)])
    raise ValueError(f"Unsupported model_variant {variant!r}; expected one of: {valid}")


def resolve_audio_batch_size(batch_size: int | None, device: str = "cuda") -> int:
    """Resolve audio embedding batch size (8 on CUDA >= 12 GB, 4 on CUDA < 12 GB, 1 on CPU)."""
    if batch_size is not None:
        bs = int(batch_size)
        if bs < 1:
            raise ValueError(f"audio_batch_size must be >= 1, got {batch_size}")
        return bs
    if not str(device).lower().startswith("cuda"):
        return 1
    total_vram = detect_cuda_total_vram_bytes(device)
    if total_vram is None:
        return 1
    return 8 if total_vram >= AUTO_3B_MIN_VRAM_BYTES else 4

VALID_MATRYOSHKA_DIMS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)

DEFAULT_DATA_DIR = Path.home() / ".foleymatch"


@dataclass
class AppConfig:
    """Application configuration for indexing, embedding, storage, and serving."""

    db_path: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "vault.duckdb")
    index_path: Path | None = None
    uploads_dir: Path | None = None
    demos_dir: Path | None = None

    model_variant: ModelVariant = "auto"
    model_id: str | None = None
    embedding_dim: int = 512
    index_dtype: IndexDtype = "f32"
    audio_batch_size: int | None = None

    max_region_s: float = 25.0
    region_overlap_s: float = 2.0
    audio_sample_rate: int = 16000

    video_max_frames: int = 16
    video_sample_fps: float = 1.0

    device: str = "cuda"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    local_files_only: bool = False

    host: str = "127.0.0.1"
    port: int = 8765

    def __post_init__(self) -> None:
        self.db_path = Path(self.db_path)
        if self.index_path is not None:
            self.index_path = Path(self.index_path)
        if self.uploads_dir is not None:
            self.uploads_dir = Path(self.uploads_dir)
        if self.demos_dir is not None:
            self.demos_dir = Path(self.demos_dir)

        if self.audio_batch_size is not None:
            self.audio_batch_size = int(self.audio_batch_size)
            if self.audio_batch_size < 1:
                raise ValueError(f"audio_batch_size must be >= 1, got {self.audio_batch_size}")

        if self.model_id is None and self.model_variant != "auto" and self.model_variant not in MODEL_VARIANTS:
            valid = ", ".join(["auto", *sorted(MODEL_VARIANTS)])
            raise ValueError(f"Unsupported model_variant {self.model_variant!r}; expected one of: {valid}")

        if self.embedding_dim not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(
                f"Unsupported embedding_dim {self.embedding_dim}; "
                f"expected one of {VALID_MATRYOSHKA_DIMS}"
            )

        norm_index_dtype = str(self.index_dtype).strip().lower()
        if norm_index_dtype not in VALID_INDEX_DTYPES:
            raise ValueError(
                f"Unsupported index_dtype {self.index_dtype!r}; "
                f"expected one of {VALID_INDEX_DTYPES}"
            )
        self.index_dtype = norm_index_dtype  # type: ignore[assignment]

        if not (1.0 <= self.max_region_s <= 29.5):
            raise ValueError(
                f"max_region_s must be between 1.0 and 29.5 (under WeMM's 30s Whisper chunk), "
                f"got {self.max_region_s}"
            )

        if not (0.0 <= self.region_overlap_s < self.max_region_s):
            raise ValueError(
                f"region_overlap_s must be in [0, max_region_s), got {self.region_overlap_s}"
            )

        if self.audio_sample_rate != 16000:
            raise ValueError(f"WeMM audio encoder requires 16000 Hz, got {self.audio_sample_rate}")

        if not (1 <= self.video_max_frames <= 64):
            raise ValueError(f"video_max_frames must be in [1, 64], got {self.video_max_frames}")

        if self.video_sample_fps <= 0:
            raise ValueError(f"video_sample_fps must be positive, got {self.video_sample_fps}")

    @property
    def resolved_audio_batch_size(self) -> int:
        """Effective audio batch size (auto: 8 on CUDA >=12 GB, 4 on CUDA <12 GB, 1 on CPU)."""
        return resolve_audio_batch_size(self.audio_batch_size, self.device)

    @property
    def resolved_model_variant(self) -> ResolvedModelVariant:
        """Concrete model variant ('3b' or '0.9b') after resolving 'auto' against GPU VRAM."""
        return resolve_model_variant(self.model_variant, self.device)

    @property
    def resolved_model_id(self) -> str:
        """Hugging Face model ID or local path to load."""
        if self.model_id:
            return self.model_id
        return MODEL_VARIANTS[self.resolved_model_variant]

    @property
    def resolved_index_path(self) -> Path:
        """Path to the persisted USearch HNSW cosine index."""
        if self.index_path is not None:
            return self.index_path
        return self.db_path.with_suffix(".usearch")

    @property
    def resolved_uploads_dir(self) -> Path:
        """Directory used by the web server to store uploaded query videos/audio."""
        if self.uploads_dir is not None:
            return self.uploads_dir
        return self.db_path.parent / "uploads"

    @property
    def max_region_ms(self) -> int:
        """Maximum audio region length in milliseconds."""
        return int(round(self.max_region_s * 1000.0))

    def ensure_dirs(self) -> None:
        """Create parent directories for database, index, and uploads if missing."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.resolved_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.resolved_uploads_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, **overrides: object) -> AppConfig:
        """Build an AppConfig honoring FOLEYMATCH_* environment variables."""
        kwargs: dict[str, object] = {}
        if env_db := os.environ.get("FOLEYMATCH_DB"):
            kwargs["db_path"] = Path(env_db)
        if env_index := os.environ.get("FOLEYMATCH_INDEX"):
            kwargs["index_path"] = Path(env_index)
        if env_variant := os.environ.get("FOLEYMATCH_MODEL_VARIANT"):
            kwargs["model_variant"] = env_variant
        if env_model_id := os.environ.get("FOLEYMATCH_MODEL_ID"):
            kwargs["model_id"] = env_model_id
        if env_dim := os.environ.get("FOLEYMATCH_EMBEDDING_DIM"):
            kwargs["embedding_dim"] = int(env_dim)
        if env_index_dtype := os.environ.get("FOLEYMATCH_INDEX_DTYPE"):
            kwargs["index_dtype"] = env_index_dtype.strip().lower()
        if env_bs := os.environ.get("FOLEYMATCH_AUDIO_BATCH_SIZE"):
            kwargs["audio_batch_size"] = int(env_bs)
        if env_demos := os.environ.get("FOLEYMATCH_DEMOS_DIR"):
            kwargs["demos_dir"] = Path(env_demos)
        if env_device := os.environ.get("FOLEYMATCH_DEVICE"):
            kwargs["device"] = env_device
        if env_host := os.environ.get("FOLEYMATCH_HOST"):
            kwargs["host"] = env_host
        if env_port := os.environ.get("FOLEYMATCH_PORT"):
            kwargs["port"] = int(env_port)
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)  # type: ignore[arg-type]
