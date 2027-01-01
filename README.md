<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
    <img alt="FoleyMatch: Local silent-video-to-SFX retrieval and audition workstation on WeMM-Embedding-Omni, DuckDB, and USearch." src=".github/assets/banner-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="#quickstart"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" /><img alt="Quickstart" src=".github/assets/btn-1-light.svg" height="34" /></picture></a>&nbsp;&nbsp;<a href="https://github.com/Booyaka101/foleymatch/releases/tag/v0.3.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" /><img alt="Release v0.3.0" src=".github/assets/btn-2-light.svg" height="34" /></picture></a>&nbsp;&nbsp;<a href="#pipeline"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" /><img alt="Architecture" src=".github/assets/btn-3-light.svg" height="34" /></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/foleymatch/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/foleymatch/ci.yml?branch=main&amp;style=flat-square&amp;label=CI&amp;labelColor=181816&amp;color=1f6f4a" /></a>
  <a href="https://github.com/Booyaka101/foleymatch/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/Booyaka101/foleymatch?style=flat-square&amp;label=Release&amp;labelColor=181816&amp;color=c24d2c" /></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-5c5a54?style=flat-square&amp;labelColor=181816&amp;color=5c5a54" /></a>
  <a href="LICENSE"><img alt="Apache-2.0 License" src="https://img.shields.io/badge/License-Apache--2.0-5c5a54?style=flat-square&amp;labelColor=181816&amp;color=5c5a54" /></a>
  <a href="https://github.com/sponsors/Booyaka101"><img alt="Sponsor" src="https://img.shields.io/badge/Sponsor-Booyaka101-c24d2c?style=flat-square&amp;labelColor=181816&amp;color=c24d2c" /></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#keyboard-shortcuts">Shortcuts</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>&nbsp;&middot;&nbsp;<a href="#support">Support</a>
</p>

FoleyMatch is a 100% local, offline video-to-SFX omnimodal retrieval and audition workstation built for audio post-production and game audio on Windows 11 and NVIDIA GPUs (tested on RTX 4090). Drop a silent video clip (or click a preloaded Demo Clip), inspect detected visual impact peaks, retrieve matching sound effects from your own high-resolution WAV/FLAC/OGG/AIFF libraries, arrange up to 3 layered foley tracks on a draggable timeline synced in real time via Web Audio, and export playable spotted MP4s, lossless 24-bit/96kHz slices, 48kHz mixed stems, video-linked REAPER `.rpp` projects, DaVinci Resolve `.fcpxml` timelines, and license bundles.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
    <img alt="FoleyMatch CLI workflow replay" src=".github/assets/demo-light.svg" width="100%" />
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Quickstart

### Prerequisites

- Windows 11 (x64) with an NVIDIA GPU and recent CUDA driver (verified on RTX 4090, 24 GB VRAM)
- Python 3.11+

### One-Click Windows Launchers

- **Your Own SFX Library**: Double-click `launch_foleymatch.bat` (runs `scripts\setup_windows.ps1` automatically on first run if `.venv` is missing, starts `foleymatch serve`, waits for `/api/stats`, and opens `http://127.0.0.1:8765`).
- **Interactive 500-Clip Demo Studio**: Run `python scripts/build_demo.py` once (or double-click `launch_demo.bat` if `demo_workspace` is already built) to launch FoleyMatch preloaded with 500 real indexed ESC-50 WAVs and 5 clickable silent Wikimedia Commons video clips.

### Manual Setup (PowerShell)

```powershell
cd D:\Repos\ideas\foleymatch
.\scripts\setup_windows.ps1
```

Or step by step:

```powershell
cd D:\Repos\ideas\foleymatch
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch first (cu128 for RTX 40/50 series)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install FoleyMatch and pinned transformers/sentence-transformers dependencies
pip install -e ".[dev]"

# Verify CUDA availability
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### First Studio Session

```powershell
foleymatch serve --host 127.0.0.1 --port 8765 --demos-dir "D:\Repos\ideas\foleymatch\demo_workspace\sample_videos"
```

Open `http://127.0.0.1:8765` in Chromium, Edge, or Firefox:

1. Pick a clip in the **Demo Clips** strip or drag and drop a silent `.mp4`/`.mov`/`.webm` file. FoleyMatch immediately detects visual impact hits (amber ticks) and scene cuts (cyan ticks) on the scrubber.
2. Adjust A-B loop handles (`I`/`O`) and click **Match Video Scene** (or click any **UCS** category chip).
3. Use `Up`/`Down` to audition waveforms, click `~ Sim` (`R`) for instant audio-to-audio Find Similar, step through multi-variation takes with `< Take i/N >`, or click `Info` to inspect embedded BWF/iXML tags.
4. Click **Auto-Spot** or press `1`/`2`/`3` (`S`) to spot sounds into the **3-Slot Foley Timeline & Rack**. Drag clip blocks horizontally to adjust offset, drag clip edges to trim, tweak gain/pitch/fade-in/fade-out/mute/solo, or click **Snap** to align to the nearest visual hit.
5. Export directly via **Spotted MP4**, **WAV Slice**, **48k Stem**, **REAPER .rpp**, **FCPXML**, or **Bundle ZIP**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
    <img alt="FoleyMatch 5-stage omnimodal retrieval pipeline" src=".github/assets/pipeline-light.svg" width="100%" />
  </picture>
</p>

- **Shared Omnimodal Retrieval Space (Batched & Instructed)**: Uses `tencent/WeMM-Embedding-Omni-3B` and `0.9B` (Apache 2.0) in `bfloat16` with PyTorch SDPA on CUDA to embed silent video frames, text prompts, and audio clips into the same 512-dimensional L2-normalized Matryoshka vector space. Defaults to `model_variant="auto"` (`3b` on CUDA GPUs with >= 12 GB VRAM, `0.9b` otherwise), uses asymmetric query instructions for silent video and text retrieval, and batches GPU audio indexing (`audio_batch_size=8` on >= 12 GB VRAM, 5.2x to 7.1x faster with automatic OOM halving fallback).
- **BWF (`bext`), `iXML`, `LIST-INFO` & UCS v8.2.1 Metadata**: Streaming pure-Python RIFF and 64-bit RF64 (`ds64`) parser extracts embedded Soundminer/BaseHead/Sonniss metadata (`CATID`, `FXName`, `Description`, `Keywords`, `Designer`, `Library`) and maps 55+ official UCS v8.2.1 category prefixes (`iXML > bext > LIST-INFO > UCS filename`) directly into DuckDB BM25 search and UI filter chips.
- **Deterministic Multi-Variation Splitting**: Automatically splits long SFX files (> 25s) along silence/RMS valleys into timestamped regions (<= 25s to stay safely within WeMM's 30s Whisper feature window), falling back to 25s chunks with 2s overlap for continuous ambiences. Extracts MIR metadata (duration, sample rate, channels, bit depth, peak dBFS, K-weighted LUFS, spectral centroid, transient density, and 120-point canvas waveform peaks).
- **Ego-Motion-Compensated ROI Event Slicing & Transient-Peak Frame Alignment**: Fast deterministic PyAV + NumPy + SciPy detector estimates and subtracts global camera translation via regularized 2D phase correlation before foreground energy extraction (preventing false triggers from panning or handheld jitter), extracts localized spatial ROI event slices (`slice_roi_events`), and aligns matched SFX clips directly by their audio peak transient onset (spectral flux + attack envelope peak) onto the visual motion-impulse peak frame (`align_layer_to_impact`, `SpotLayer.target_impact_ms`).
- **Envelope Cross-Correlation Reranker & Optional USearch `i8` Quantization**: Blends normalized zero-mean cross-correlation (ZNCC with lag search) between a video event's `energy_curve` and cached 64-bin DuckDB RMS envelopes into `HybridRanker` (falling back to audio decode for legacy vaults), and supports optional USearch `i8` / `f16` scalar quantization (`IndexQuantizationConfig`, `--index-dtype i8`, `FOLEYMATCH_INDEX_DTYPE=i8`, `foleymatch repack --dtype i8`, and `POST /api/index/repack`) with full backwards compatibility for existing `f32` indexes.
- **Pro Offline Dark-Mode Studio UI**: Zero external CDN dependencies. Includes a **Demo Clips** quick-load strip, silent video A-B loop player with dynamic video FPS frame step, **Env** ZNCC sync weight slider, result card `env`/`pk`/`off` sync badges, clickable Canvas waveforms, one-click **Find Similar** (<5 ms stored-vector audio-to-audio), **Sibling-Take Stepper** (`< Take i/N >`), expandable **BWF/iXML Metadata Inspector**, **UCS Category Filter Chips**, and an interactive **3-Slot Multi-Track Draggable Timeline** (transient-locked Auto-Spot/Snap, drag clips to offset, drag edges to trim, per-slot fade-in/fade-out ms, mute/solo, live output meter).
- **Playable Video & Pro DAW/NLE Export**: Exports **Spotted MP4** (zero-loss video packet stream-copy for MP4-compatible codecs, PTS-rescaled H.264 transcode for WebM/VP9/etc., + 48kHz stereo 192k AAC mixed foley via PyAV), lossless native-rate WAV slices, 48kHz stereo 24-bit mixed stems with equal-power fades and frame-snapped `target_impact_ms`, video-linked REAPER `.rpp` projects (Reference Video on Track 1 + `FADEIN`/`FADEOUT` audio items), DaVinci Resolve FCPXML v1.10 timelines with video spine + attached audio lanes, and `.zip` bundles containing `LICENSES_USED.txt`.

> [!NOTE]
> **Sonniss & Commercial SFX Non-Training Compliance**: FoleyMatch strictly performs **local read-only retrieval indexing** over your sound libraries. It never trains, fine-tunes, distills, or uploads your audio files, nor does it generate synthetic audio derived from your library. All embeddings stay local in your DuckDB/USearch vault. During folder indexing, FoleyMatch walks up parent directories to discover the nearest `LICENSE*`, `EULA*`, or `README*` file for each pack and links it to every indexed region, compiling `LICENSES_USED.txt` automatically inside `bundle-zip` exports.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Keyboard Shortcuts

Soundminer/REAPER-style transport and spotting controls built into the offline studio UI:

| Keys | Action |
| --- | --- |
| <kbd>Space</kbd> | Play / Pause Video + Web Audio Rack |
| <kbd>I</kbd> / <kbd>O</kbd> | Set A-B Loop In / Out at Playhead |
| <kbd>Left</kbd> / <kbd>Right</kbd> | Frame Step -1f / +1f (video FPS) |
| <kbd>Up</kbd> / <kbd>Down</kbd> | Navigate Results + Auto-Audition |
| <kbd>1</kbd> / <kbd>2</kbd> / <kbd>3</kbd> | Spot Selected Result to Slot 1, 2, or 3 |
| <kbd>S</kbd> | Spot Selected Result to Next Slot |
| <kbd>R</kbd> | Find Similar Audio on Selected Result |
| <kbd>L</kbd> | Toggle A-B Loop Mode |
| <kbd>?</kbd> | Toggle Shortcut Reference Modal |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Telemetry

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
    <img alt="FoleyMatch RTX 4090 measured benchmarks" src=".github/assets/metrics-light.svg" width="100%" />
  </picture>
</p>

Measured via `scripts/bench_real_corpus.py` on Windows 11 + NVIDIA RTX 4090 (24 GB VRAM, `bfloat16`, PyTorch SDPA, 512d Matryoshka vectors) indexing **500 real ESC-50 WAVs** (10 clips x 50 foley/environmental classes) and querying with **5 real silent Wikimedia Commons MP4 clips** (audio tracks stripped, `audio_streams=0`) plus **10 natural-language text prompts**:

| Metric | `0.9b` (`WeMM-Embedding-Omni-0.9B`) | `3b` (`WeMM-Embedding-Omni-3B`, default on >= 12 GB VRAM) |
| --- | --- | --- |
| Batched Indexing Throughput (`B=8`, default) | 17.67 clips/s (28.3 s, 6.36x vs `B=1`) | **13.50 clips/s (37.0 s, 5.23x vs `B=1`)** |
| Batched Indexing Throughput (`B=16`) | 26.94 clips/s (18.6 s, 9.69x vs `B=1`) | **18.27 clips/s (27.4 s, 7.08x vs `B=1`)** |
| Peak CUDA VRAM (`B=8` / `B=16`) | 2.13 GB / 2.26 GB | 6.83 GB / 6.86 GB |
| Silent Video -> WAV Pure Vector (`bm25=0.0`, instructed) | Top-1 4/5 (80%), Top-5 5/5 (100%) | **Top-1 5/5 (100%), Top-5 5/5 (100%), P@5 84.0%** |
| 10-Query Text -> WAV Pure Vector (`bm25=0.0`, instructed) | Top-1 10/10 (100%), P@5 96.0% | **Top-1 10/10 (100%), P@5 98.0%** |
| 10-Query Text -> WAV Hybrid (`bm25=0.25`) | Top-1 10/10 (100%), Top-5 10/10 (100%) | **Top-1 10/10 (100%), Top-5 10/10 (100%)** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Reference

<details>
<summary><strong>CLI Workflow (index, search, export, repack, serve)</strong></summary>

### 1. Index an SFX Library

```powershell
# Uses model_variant="auto" (3b on >=12 GB CUDA GPUs, 0.9b otherwise) and batched GPU encoding
foleymatch index "D:\SFX\Sonniss_GDC_2024" --db "$env:USERPROFILE\.foleymatch\vault.duckdb"

# Optional explicit model, batch size, or USearch scalar quantization overrides
foleymatch index "D:\SFX\Sonniss_GDC_2024" --model 3b --batch-size 16 --index-dtype i8
```

Re-running `foleymatch index` on the same directory incrementally skips unchanged files based on SHA-256 hashes and logs any 0-byte or corrupt files without halting batch runs.

### 2. Search via CLI (Text, Silent Video, Reference Audio, or Find Similar)

```powershell
# Text query with optional UCS category filter
foleymatch search --text "heavy rain pouring on street" --ucs RAIN --top 10

# Silent video scene query with A-B window, RMS envelope ZNCC reranking, and impact alignment
foleymatch search --video "D:\Cuts\scene_04_silent.webm" --video-start 0.0 --video-end 3.5 --envelope-weight 0.35 --target-impact-ms 1200 --top 10

# Instant (<5 ms) audio-to-audio Find Similar using stored USearch vector
foleymatch search --similar 42 --top 10

# Convert an existing f32 vault index to i8 or f16 quantization in place
foleymatch repack --dtype i8 --json
```

### 3. Export via CLI

```powershell
# Playable Spotted MP4 (stream-copied video + 48kHz stereo AAC mixed foley)
foleymatch export --region 42 --format muxed-mp4 --video "D:\Cuts\scene_04_silent.mp4" --out "D:\Cuts\scene_04_spotted.mp4"

# Video-linked REAPER .rpp or complete license bundle .zip
foleymatch export --region 42 --format bundle-zip --video "D:\Cuts\scene_04_silent.mp4" --out "D:\Cuts\scene_04_bundle.zip"
```

Supported `--format` values: `wav-slice`, `mixed-stem`, `muxed-mp4`, `reaper-rpp`, `fcpxml`, `bundle-zip`. Use `--target-impact-ms` to align a clip's peak transient onset directly to a video impact timestamp, or `--layers-json` for multi-track exports.

### 4. Launch the Local Studio Web UI

```powershell
foleymatch serve --host 127.0.0.1 --port 8765 --demos-dir "D:\Repos\ideas\foleymatch\demo_workspace\sample_videos"
```

</details>

<details>
<summary><strong>Architecture & Repository Layout</strong></summary>

```text
foleymatch/
  config.py      AppConfig dataclass, env overrides, auto/0.9b/3b VRAM routing, batch sizing
  embedder.py    WeMMEmbedder (CUDA bfloat16 + SDPA, batched audio, query instructions -> 512d)
  metadata.py    Streaming pure-Python RIFF/RF64 bext/iXML/LIST-INFO parser + UCS v8.2.1 table
  motion.py      Deterministic PyAV + NumPy + SciPy visual impact and scene-cut detector
  splitter.py    Recursive audio discovery, <=25s RMS valley splitting, MIR & license scan
  store.py       Thread-safe DuckDB + USearch HNSW cosine store + BWF/UCS BM25 + batched indexing
  ranker.py      HybridRanker fusing video/text/audio/similar vectors + BM25 + UCS/pack filters
  exporter.py    Muxed MP4, lossless WAV slice, 48kHz mixdown w/ fades, REAPER .rpp, FCPXML, ZIP
  server.py      FastAPI app factory, HTTP 206 Range streaming, motion/demos/regions/export API
  cli.py         CLI entry point (index, search, export, repack, serve)
  static/        Zero-CDN offline studio UI (index.html, styles.css, app.js)
scripts/
  setup_windows.ps1     Automated Windows 11 .venv + CUDA PyTorch setup script
  bench_real_corpus.py  Real-world 500-file ESC-50 + 5 silent video benchmark harness
  build_demo.py         Builds ready-to-play gitignored demo_workspace/ with muxed examples
  spike_wemm.py         RTX 4090 omnimodal embedding smoke benchmark
launch_foleymatch.bat   Double-click Windows launcher for FoleyMatch Studio
launch_demo.bat         Double-click Windows launcher preloaded with demo_workspace
```

</details>

<details>
<summary><strong>REST API Endpoints</strong></summary>

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the offline studio UI (`index.html`) |
| `GET` | `/api/stats` | Indexed file/region counts, packs, UCS categories, skipped count, active model/GPU telemetry |
| `GET` | `/api/demos` | Lists video clips available in configured `demos_dir` |
| `POST` | `/api/demos/{filename}/load` | Registers a demo clip as an `upload_id` for immediate playback and matching |
| `POST` | `/api/video/upload` | Uploads a silent reference video and returns `upload_id` + `video_url` |
| `POST` | `/api/video/{upload_id}/motion` | Detects visual impact peaks and scene cuts (`events`, `energy_curve`, `duration_s`, `fps`) |
| `GET` | `/api/file/{file_id}/regions` | Returns all chronological regions for a multi-variation file (sibling-take stepper) |
| `POST` | `/api/index` | Starts background batched incremental folder indexing (`{"directory": "..."}`) |
| `GET` | `/api/index/status` | Polls active/latest indexing job progress |
| `POST` | `/api/index/repack` | Repacks persisted USearch index to `f32`, `f16`, or `i8` (`{"dtype": "i8"}`) |
| `POST` | `/api/search` | Multimodal hybrid search (text, video/`upload_id`, ref audio, `similar_region_id`, `ucs_category`, filters) |
| `GET` | `/api/video/{upload_id}` | Streams uploaded/demo reference video with HTTP `200`/`206` Range support |
| `GET` | `/api/region/{region_id}/audio` | Streams cached region WAV with HTTP `200`/`206` Range support |
| `POST` | `/api/export` | Exports `muxed-mp4`, `wav-slice`, `mixed-stem`, `reaper-rpp`, `fcpxml`, or `bundle-zip` |

</details>

<details>
<summary><strong>Environment Variables (FOLEYMATCH_*)</strong></summary>

| Variable | Description |
| --- | --- |
| `FOLEYMATCH_DB` | Path to DuckDB vault file (default: `~/.foleymatch/vault.duckdb`) |
| `FOLEYMATCH_INDEX` | Path to USearch HNSW cosine index (default: `<db>.usearch`) |
| `FOLEYMATCH_MODEL_VARIANT` | `auto`, `0.9b`, or `3b` |
| `FOLEYMATCH_MODEL_ID` | Hugging Face model ID or local path override |
| `FOLEYMATCH_EMBEDDING_DIM` | Matryoshka dimension: `64`, `128`, `256`, `512` (default), `1024`, or `2048` |
| `FOLEYMATCH_INDEX_DTYPE` | USearch scalar quantization dtype: `f32` (default), `f16`, or `i8` |
| `FOLEYMATCH_AUDIO_BATCH_SIZE` | Audio embedding batch size override (default: `8` on CUDA >= 12 GB, `4` on < 12 GB, `1` on CPU) |
| `FOLEYMATCH_DEMOS_DIR` | Optional directory containing local demo video clips |
| `FOLEYMATCH_DEVICE` | Torch device override (default: `cuda`) |
| `FOLEYMATCH_HOST` | Studio server bind host (default: `127.0.0.1`) |
| `FOLEYMATCH_PORT` | Studio server bind port (default: `8765`) |

</details>

<details>
<summary><strong>Testing & Verification</strong></summary>

Run the full test suite inside `.venv`:

```powershell
.\.venv\Scripts\pytest -v
```

Test modules:

- `tests/test_metadata.py`: RIFF/RF64 (`ds64`) `bext`, `iXML`, `LIST-INFO` chunk parsing and UCS v8.2.1 prefix resolution.
- `tests/test_motion.py`: Visual impact onset and hard scene-cut detection via PyAV + NumPy + SciPy.
- `tests/test_splitter.py`: Multi-variation WAV splitting, > 35s chunking, MIR features, license discovery, 0-byte corrupt file handling.
- `tests/test_store_ranker.py`: DuckDB + USearch persistence, batched incremental indexing, UCS filtering, Find Similar, and instructed hybrid ranking.
- `tests/test_exporter.py`: Lossless 96kHz/24-bit WAV slicing, 48kHz multi-layer mixing with equal-power fades, video-linked REAPER `.rpp` & DaVinci `.fcpxml`, PyAV muxed MP4, and `LICENSES_USED.txt` ZIP bundles.
- `tests/test_api.py`: FastAPI `TestClient` end-to-end checks for `/api/stats`, `/api/demos`, `/api/video/{id}/motion`, `/api/file/{id}/regions`, `/api/index`, `/api/search` (text/video/audio/similar/UCS), HTTP `206` Range streaming, and all 6 `/api/export` formats.
- `tests/test_embedder_gpu.py`: Live RTX 4090 CUDA smoke test for `WeMMEmbedder` across text, batched audio, and silent video.

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Support

If FoleyMatch saves time in your sound library workflow, you can support maintenance via [GitHub Sponsors](https://github.com/sponsors/Booyaka101). Licensed under the [Apache License 2.0](LICENSE).
