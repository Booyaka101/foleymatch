"""Omnimodal embedding module powered by Tencent WeMM-Embedding-Omni.

All three modalities (text, audio, silent video) map into the same L2-normalized
Matryoshka float32 embedding space (default 512d).
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from foleymatch.config import AppConfig

logger = logging.getLogger(__name__)

# Use SoundFile + PyAV media backend by default on Windows to avoid TorchCodec
# shared-FFmpeg DLL mismatch issues while preserving exact decoding behavior.
os.environ.setdefault("WEMM_MEDIA_DECODER", "fallback")

# Empirically verified asymmetric query instructions for WeMM-Embedding-Omni
# against instruction-free audio vault embeddings (see docs/benchmarks).
DEFAULT_VIDEO_QUERY_INSTRUCTION: str = "Find an audio clip that matches the sound of this video."
DEFAULT_TEXT_QUERY_INSTRUCTION: str = "Find a sound effect matching the query."


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Protocol implemented by WeMMEmbedder (and test doubles in unit tests)."""

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of returned L2-normalized float32 embeddings."""
        ...

    @property
    def model_id(self) -> str:
        """Active model identifier."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Whether model weights are currently loaded in memory."""
        ...

    def status(self) -> dict[str, Any]:
        """Return runtime status metadata (model, device, GPU, VRAM)."""
        ...

    def embed_text(
        self,
        texts: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed text strings into shape (N, embedding_dim) float32 L2-normalized array."""
        ...

    def embed_audio_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed a single audio waveform into shape (embedding_dim,) float32 L2-normalized array."""
        ...

    def embed_audio_file(
        self,
        path: str | Path,
        *,
        start_ms: float | None = None,
        end_ms: float | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed an audio file (or millisecond region) into shape (embedding_dim,) float32 array."""
        ...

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
        """Embed a video file (or second range) into shape (embedding_dim,) float32 array."""
        ...


def _collate_audio_batch(
    prepared_items: Sequence[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, Any]:
    """Collate single-sample processor.prepare() dicts into a right-padded batch."""
    if len(prepared_items) == 1:
        return prepared_items[0]

    import torch

    max_len = max(int(item["input_ids"].shape[-1]) for item in prepared_items)
    keys = list(prepared_items[0].keys())
    collated: dict[str, Any] = {}

    for key in keys:
        vals = [item[key] for item in prepared_items]
        first = vals[0]
        if not isinstance(first, torch.Tensor):
            collated[key] = vals
            continue

        if key == "input_ids":
            padded = []
            for t in vals:
                pad_n = max_len - int(t.shape[-1])
                if pad_n > 0:
                    fill = torch.full((t.shape[0], pad_n), pad_token_id, dtype=t.dtype)
                    t = torch.cat([t, fill], dim=-1)
                padded.append(t)
            collated[key] = torch.cat(padded, dim=0)
        elif key == "attention_mask":
            padded = []
            for t in vals:
                pad_n = max_len - int(t.shape[-1])
                if pad_n > 0:
                    fill = torch.zeros((t.shape[0], pad_n), dtype=t.dtype)
                    t = torch.cat([t, fill], dim=-1)
                padded.append(t)
            collated[key] = torch.cat(padded, dim=0)
        elif key == "position_ids":
            # Shape is (3, 1, seq_len) -> right-pad seq_len with 0 and concat along batch dim 1.
            padded = []
            for t in vals:
                pad_n = max_len - int(t.shape[-1])
                if pad_n > 0:
                    fill = torch.zeros((*t.shape[:-1], pad_n), dtype=t.dtype)
                    t = torch.cat([t, fill], dim=-1)
                padded.append(t)
            cat_dim = 1 if first.ndim == 3 else 0
            collated[key] = torch.cat(padded, dim=cat_dim)
        else:
            collated[key] = torch.cat(vals, dim=0)

    return collated


def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise RuntimeError("Model produced empty or non-finite embedding vector.")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not math.isfinite(norm):
        raise RuntimeError("Model produced zero-norm embedding vector.")
    return (arr / norm).astype(np.float32, copy=False)


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("Audio samples must be a 1D or 2D array, got scalar.")
    if arr.ndim == 2:
        # soundfile yields (num_frames, num_channels); torchaudio yields (num_channels, num_frames).
        if arr.shape[0] <= 16 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Audio samples must be 1D or 2D, got shape {arr.shape}.")
    arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Audio samples cannot be empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Audio samples contain NaN or Inf values.")
    return arr


def _resample_mono(waveform: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive, got {src_rate} -> {dst_rate}.")
    if src_rate == dst_rate:
        return np.ascontiguousarray(waveform, dtype=np.float32)
    try:
        import torch
        from torchaudio.functional import resample as ta_resample

        tensor = torch.from_numpy(waveform).unsqueeze(0)
        resampled = ta_resample(tensor, int(src_rate), int(dst_rate)).squeeze(0).numpy()
        return np.ascontiguousarray(resampled, dtype=np.float32)
    except Exception:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(src_rate), int(dst_rate))
        up = int(dst_rate) // divisor
        down = int(src_rate) // divisor
        resampled = resample_poly(waveform, up, down)
        return np.ascontiguousarray(resampled, dtype=np.float32)


def _read_audio_region(
    path: Path,
    *,
    start_ms: float | None = None,
    end_ms: float | None = None,
) -> tuple[np.ndarray, int]:
    """Decode an audio file slice into (mono_float32, native_sample_rate).

    Uses soundfile first for fast sample-accurate WAV/FLAC/OGG/AIFF seeking and
    falls back to PyAV for MP3/M4A or container formats soundfile cannot open.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {path}")

    start_s = 0.0 if start_ms is None else max(0.0, float(start_ms) / 1000.0)
    end_s = None if end_ms is None else float(end_ms) / 1000.0
    if end_s is not None and end_s <= start_s:
        raise ValueError(f"Invalid audio region [{start_ms}, {end_ms}] ms.")

    try:
        import soundfile as sf

        with sf.SoundFile(str(path)) as handle:
            sr = int(handle.samplerate)
            total_frames = len(handle)
            if total_frames <= 0 or sr <= 0:
                raise ValueError(f"Audio file has no readable frames: {path}")
            start_frame = min(total_frames, max(0, int(round(start_s * sr))))
            if end_s is None:
                stop_frame = total_frames
            else:
                stop_frame = min(total_frames, max(start_frame, int(round(end_s * sr))))
            frame_count = stop_frame - start_frame
            if frame_count <= 0:
                raise ValueError(
                    f"Requested audio region [{start_ms}, {end_ms}] ms is outside file duration "
                    f"({total_frames / sr * 1000.0:.1f} ms)."
                )
            handle.seek(start_frame)
            data = handle.read(frames=frame_count, dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype(np.float32, copy=False)
            return mono, sr
    except Exception as sf_err:
        # Fall back to PyAV for formats such as MP3/AAC/M4A if soundfile rejected it.
        if isinstance(sf_err, (FileNotFoundError, ValueError)):
            # Re-raise explicit range errors or empty file errors; only retry format errors.
            if "Requested audio region" in str(sf_err) or "Invalid audio region" in str(sf_err):
                raise
        try:
            return _read_audio_region_pyav(path, start_s=start_s, end_s=end_s)
        except Exception as av_err:
            raise RuntimeError(
                f"Failed to decode audio file {path} via soundfile ({sf_err}) and PyAV ({av_err})."
            ) from av_err


def _read_audio_region_pyav(
    path: Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> tuple[np.ndarray, int]:
    import av

    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {path}")
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        sr = int(stream.codec_context.sample_rate)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
        cursor_s = 0.0

        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                pts_s = (
                    float(resampled.pts * resampled.time_base)
                    if resampled.pts is not None and resampled.time_base is not None
                    else cursor_s
                )
                dur_s = len(arr) / float(sr)
                frame_end_s = pts_s + dur_s
                cursor_s = frame_end_s

                if frame_end_s <= start_s:
                    continue
                if end_s is not None and pts_s >= end_s:
                    break

                lo = max(0, int(round((start_s - pts_s) * sr)))
                hi = len(arr) if end_s is None else min(len(arr), int(round((end_s - pts_s) * sr)))
                if hi > lo:
                    chunks.append(arr[lo:hi].copy())
            if end_s is not None and cursor_s >= end_s:
                break

        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
            if arr.size:
                chunks.append(arr.copy())

    if not chunks:
        raise ValueError(f"Decoded audio region is empty for {path}")
    return np.concatenate(chunks, axis=0), sr


def _decode_video_frames_pyav(
    path: Path,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    max_frames: int = 16,
    fps: float = 1.0,
) -> tuple[list[Any], list[float], float]:
    """Decode RGB PIL frames within [start_s, end_s] using PyAV (silent-safe).

    Returns (frames, relative_timestamps, effective_sample_fps).
    """
    import av
    from PIL import Image

    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {path}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    begin_s = 0.0 if start_s is None else max(0.0, float(start_s))
    stop_s = None if end_s is None else float(end_s)
    if stop_s is not None and stop_s <= begin_s:
        raise ValueError(f"Invalid video range [{start_s}, {end_s}] s.")

    decoded: list[tuple[float, Any]] = []
    source_fps = 0.0

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if stream.average_rate:
            source_fps = float(stream.average_rate)
        elif stream.guessed_rate:
            source_fps = float(stream.guessed_rate)

        time_base = float(stream.time_base) if stream.time_base is not None else 0.0
        frame_idx = 0
        for frame in container.decode(stream):
            if frame.pts is not None and time_base > 0:
                ts = float(frame.pts * time_base)
            elif source_fps > 0:
                ts = frame_idx / source_fps
            else:
                ts = float(frame_idx)
            frame_idx += 1

            if ts + 1e-6 < begin_s:
                continue
            if stop_s is not None and ts > stop_s + 1e-6:
                break

            rgb = frame.to_ndarray(format="rgb24")
            decoded.append((max(0.0, ts - begin_s), Image.fromarray(rgb)))

    if not decoded:
        raise ValueError(
            f"No video frames decoded from {path} in range [{begin_s}, {stop_s}] s."
        )

    count = len(decoded)
    if source_fps <= 0:
        span = decoded[-1][0] - decoded[0][0]
        source_fps = (count - 1) / span if count > 1 and span > 0 else max(fps, 1.0)

    step = max(1, int(round(source_fps / fps)))
    indices = list(range(0, count, step))
    if len(indices) > max_frames:
        if max_frames == 1:
            indices = [count // 2]
        else:
            indices = [
                int(round(i * (count - 1) / (max_frames - 1)))
                for i in range(max_frames)
            ]

    # Deduplicate while preserving strictly non-decreasing timestamps.
    selected_indices: list[int] = []
    for idx in indices:
        clamped = min(count - 1, max(0, idx))
        if not selected_indices or clamped != selected_indices[-1]:
            selected_indices.append(clamped)

    frames = [decoded[i][1] for i in selected_indices]
    timestamps: list[float] = []
    last_ts = 0.0
    for i in selected_indices:
        ts = float(decoded[i][0])
        if not math.isfinite(ts) or ts < last_ts:
            ts = last_ts
        timestamps.append(ts)
        last_ts = ts

    return frames, timestamps, float(fps)


class WeMMEmbedder:
    """Production omnimodal embedder backed by Tencent WeMM-Embedding-Omni.

    Lazy-loads weights on first embedding call (or via explicit `.load()`),
    executes on CUDA in bfloat16 with SDPA attention, and returns L2-normalized
    float32 Matryoshka vectors in a shared 512d space across text, audio, and video.
    """

    def __init__(self, config: AppConfig | None = None, *, lazy: bool = True) -> None:
        self.config = config or AppConfig()
        self._lock = threading.RLock()
        self._model: Any = None
        self._processor: Any = None
        self._device: Any = None
        if not lazy:
            self.load()

    @property
    def embedding_dim(self) -> int:
        return self.config.embedding_dim

    @property
    def model_id(self) -> str:
        return self.config.resolved_model_id

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _resolve_dtype(self) -> Any:
        import torch

        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        key = self.config.dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported dtype {self.config.dtype!r}")
        return mapping[key]

    def load(self) -> None:
        """Load the WeMM processor and model onto the configured device."""
        with self._lock:
            if self.is_loaded:
                return

            import torch
            from transformers import AutoModel, AutoProcessor

            requested_device = self.config.device
            if requested_device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested for WeMMEmbedder, but torch.cuda.is_available() is False. "
                    "Verify your NVIDIA driver and CUDA-enabled PyTorch installation."
                )

            device = torch.device(requested_device)
            dtype = self._resolve_dtype()
            model_id = self.config.resolved_model_id

            logger.info(
                "Loading WeMM model %s on %s (dtype=%s, attn=%s, dim=%d)",
                model_id,
                device,
                dtype,
                self.config.attn_implementation,
                self.config.embedding_dim,
            )

            processor = AutoProcessor.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=self.config.local_files_only,
            )
            model = AutoModel.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=self.config.local_files_only,
                dtype=dtype,
                attn_implementation=self.config.attn_implementation,
            )
            model = model.to(device).eval()

            self._processor = processor
            self._model = model
            self._device = device

    def unload(self) -> None:
        """Release model references and clear CUDA cache."""
        with self._lock:
            self._model = None
            self._processor = None
            self._device = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        """Return model, device, and GPU telemetry for diagnostics and UI."""
        cuda_available = False
        gpu_name: str | None = None
        vram_allocated_mb: float | None = None
        vram_reserved_mb: float | None = None
        vram_total_mb: float | None = None

        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                dev_idx = 0
                if self._device is not None and self._device.type == "cuda" and self._device.index is not None:
                    dev_idx = int(self._device.index)
                gpu_name = torch.cuda.get_device_name(dev_idx)
                vram_allocated_mb = round(torch.cuda.memory_allocated(dev_idx) / (1024 * 1024), 1)
                vram_reserved_mb = round(torch.cuda.memory_reserved(dev_idx) / (1024 * 1024), 1)
                props = torch.cuda.get_device_properties(dev_idx)
                vram_total_mb = round(props.total_memory / (1024 * 1024), 1)
        except Exception:
            pass

        return {
            "model_id": self.model_id,
            "model_variant": self.config.resolved_model_variant,
            "configured_model_variant": self.config.model_variant,
            "embedding_dim": self.embedding_dim,
            "audio_batch_size": self.config.resolved_audio_batch_size,
            "device": str(self._device) if self._device is not None else self.config.device,
            "dtype": self.config.dtype,
            "attn_implementation": self.config.attn_implementation,
            "loaded": self.is_loaded,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "vram_allocated_mb": vram_allocated_mb,
            "vram_reserved_mb": vram_reserved_mb,
            "vram_total_mb": vram_total_mb,
        }

    def _run_forward_batch(self, inputs: dict[str, Any]) -> np.ndarray:
        import torch

        moved = {
            key: value.to(self._device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            output = self._model(**moved, dimension=self.config.embedding_dim)
            embeddings = output.embeddings
        arr = embeddings.detach().float().cpu().numpy()
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rows = [_l2_normalize_1d(row) for row in arr]
        return np.stack(rows, axis=0).astype(np.float32, copy=False)

    def _run_forward(self, inputs: dict[str, Any]) -> np.ndarray:
        return self._run_forward_batch(inputs)[0]

    def embed_text(
        self,
        texts: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed a sequence of text strings into shape (N, embedding_dim) float32 array."""
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        with self._lock:
            self.load()
            vectors: list[np.ndarray] = []
            for text in text_list:
                cleaned = text.strip()
                if not cleaned:
                    raise ValueError("Cannot embed empty or whitespace-only text.")
                kwargs: dict[str, Any] = {}
                if instruction:
                    kwargs["instruction"] = instruction
                inputs = self._processor(text=cleaned, **kwargs)
                vectors.append(self._run_forward(inputs))
            return np.stack(vectors, axis=0).astype(np.float32, copy=False)

    def embed_text_single(
        self,
        text: str,
        *,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Convenience wrapper returning a single 1D (embedding_dim,) float32 vector."""
        return self.embed_text([text], instruction=instruction)[0]

    def _prepare_mono_16k(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        mono = _to_mono_float32(samples)
        target_sr = self.config.audio_sample_rate
        mono_16k = _resample_mono(mono, int(sample_rate), target_sr)

        max_samples = int(round(self.config.max_region_s * target_sr))
        if mono_16k.shape[0] > max_samples:
            logger.debug(
                "Truncating audio clip from %.2fs to max_region_s=%.2fs",
                mono_16k.shape[0] / target_sr,
                self.config.max_region_s,
            )
            mono_16k = mono_16k[:max_samples]
        return mono_16k

    def embed_audio_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed raw audio samples (resampled to 16 kHz mono, <= max_region_s) into (embedding_dim,)."""
        mono_16k = self._prepare_mono_16k(samples, sample_rate)
        sample = {
            "text": "",
            "media": [{"type": "audio", "array": mono_16k}],
            "instruction": instruction or "",
        }
        with self._lock:
            self.load()
            inputs = self._processor.prepare(sample)
            return self._run_forward(inputs)

    def embed_audio_batch(
        self,
        clips: Sequence[np.ndarray],
        sample_rates: Sequence[int] | int,
        *,
        batch_size: int | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed multiple raw audio clips in right-padded GPU microbatches with OOM halving fallback.

        Args:
            clips: Sequence of 1D or 2D audio arrays.
            sample_rates: Single sample rate shared by all clips, or a sequence matching len(clips).
            batch_size: Optional override; defaults to config.resolved_audio_batch_size.
            instruction: Optional instruction string (default empty for instruction-free audio docs).

        Returns:
            Float32 L2-normalized array of shape (len(clips), embedding_dim).
        """
        clip_list = list(clips)
        if not clip_list:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        if isinstance(sample_rates, int):
            sr_list = [int(sample_rates)] * len(clip_list)
        else:
            sr_list = [int(sr) for sr in sample_rates]
            if len(sr_list) != len(clip_list):
                raise ValueError(
                    f"sample_rates length ({len(sr_list)}) must match clips length ({len(clip_list)})."
                )

        cur_bs = self.config.resolved_audio_batch_size if batch_size is None else int(batch_size)
        if cur_bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        waveforms = [
            self._prepare_mono_16k(clip, sr)
            for clip, sr in zip(clip_list, sr_list)
        ]
        instr = instruction or ""

        import torch

        with self._lock:
            self.load()
            tokenizer = getattr(self._processor, "tokenizer", None)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            pad_token_id = int(pad_id) if pad_id is not None else 248044

            out_batches: list[np.ndarray] = []
            idx = 0
            total = len(waveforms)
            while idx < total:
                chunk = waveforms[idx : idx + cur_bs]
                try:
                    prepared = [
                        self._processor.prepare(
                            {
                                "text": "",
                                "media": [{"type": "audio", "array": w}],
                                "instruction": instr,
                            }
                        )
                        for w in chunk
                    ]
                    collated = _collate_audio_batch(prepared, pad_token_id)
                    vecs = self._run_forward_batch(collated)
                    out_batches.append(vecs)
                    idx += len(chunk)
                except RuntimeError as exc:
                    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                        "out of memory" in str(exc).lower()
                    )
                    if not is_oom or cur_bs <= 1:
                        raise
                    next_bs = max(1, cur_bs // 2)
                    logger.warning(
                        "CUDA OOM during embed_audio_batch (batch_size=%d); retrying with batch_size=%d",
                        cur_bs,
                        next_bs,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_bs = next_bs

            return np.concatenate(out_batches, axis=0).astype(np.float32, copy=False)

    def embed_audio_file(
        self,
        path: str | Path,
        *,
        start_ms: float | None = None,
        end_ms: float | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed an audio file (or millisecond region) into shape (embedding_dim,) float32."""
        audio_path = Path(path)
        mono, sr = _read_audio_region(audio_path, start_ms=start_ms, end_ms=end_ms)
        return self.embed_audio_samples(mono, sr, instruction=instruction)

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
        """Embed a video file (silent frames by default) into shape (embedding_dim,) float32."""
        video_path = Path(path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        effective_max_frames = int(max_frames or self.config.video_max_frames)
        effective_fps = float(fps or self.config.video_sample_fps)

        if use_audio:
            if start_s is not None or end_s is not None:
                raise ValueError(
                    "Sub-range slicing (start_s/end_s) is only supported for silent video (use_audio=False)."
                )
            with self._lock:
                self.load()
                kwargs: dict[str, Any] = {"video": str(video_path), "use_audio_in_video": True}
                if instruction:
                    kwargs["instruction"] = instruction
                inputs = self._processor(**kwargs)
                return self._run_forward(inputs)

        frames, timestamps, sample_fps = _decode_video_frames_pyav(
            video_path,
            start_s=start_s,
            end_s=end_s,
            max_frames=effective_max_frames,
            fps=effective_fps,
        )

        # WeMM requires max_frames in video dict to be an even integer in 2..profile.max_frames
        # when passed via processor(video=dict), OR prepare() accepts any 1..max_frames list directly.
        sample = {
            "text": "",
            "media": [
                {
                    "type": "video",
                    "frames": frames,
                    "frame_timestamps": timestamps,
                    "sample_fps": sample_fps,
                }
            ],
            "instruction": instruction or "",
        }
        with self._lock:
            self.load()
            inputs = self._processor.prepare(sample)
            return self._run_forward(inputs)
