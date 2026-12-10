# Changelog

All notable changes to FoleyMatch are documented in this file.

## [0.1.0] - 2026-12-10

### Added
- **Omnimodal Retrieval Engine (`foleymatch/embedder.py`, `foleymatch/config.py`)**:
  - Local CUDA `bfloat16` + SDPA inference on `tencent/WeMM-Embedding-Omni-3B` and `0.9B` (512d Matryoshka L2-normalized shared space for silent video, text, and audio).
  - Automatic VRAM routing (`model_variant="auto"` selects `3b` on >= 12 GB CUDA GPUs and `0.9b` otherwise).
  - Right-padded batched GPU audio embedding (`embed_audio_batch`) with CUDA OOM halving fallback, delivering 5.23x-7.08x speedup on RTX 4090.
  - Empirically verified asymmetric query instructions (`DEFAULT_VIDEO_QUERY_INSTRUCTION` and `DEFAULT_TEXT_QUERY_INSTRUCTION`), achieving 100% Top-1 on silent video (5/5) and text (10/10) pure-vector retrieval against a 500-file ESC-50 corpus.
- **Deterministic Indexing, Metadata & Motion Pipeline (`metadata.py`, `motion.py`, `splitter.py`, `store.py`, `ranker.py`)**:
  - Pure-Python RIFF/RF64 (`ds64`) streaming parser for Broadcast Wave (`bext`), `iXML`, and `LIST-INFO` chunks plus 55+ official UCS v8.2.1 `CatShort` prefixes.
  - RMS silence-valley splitting keeping all indexed regions <= 25s (with 2s overlap hard-chunk fallback), K-weighted LUFS/peak/centroid/transient MIR extraction, 120-point waveform peak envelopes, nearest `LICENSE*`/`EULA*`/`README*` discovery, and corrupt/0-byte file resilience.
  - Thread-safe DuckDB + USearch HNSW cosine store with SHA-256 resumable incremental indexing, deletion cleanup, cross-file batched indexing, stored-vector audio-to-audio similarity lookup, and deterministic Okapi BM25 over filenames, folders, BWF/iXML fields, and UCS tokens.
  - Deterministic PyAV + NumPy/SciPy visual motion-onset and scene-cut detector (`detect_video_motion`) for silent video clips.
- **Pro DAW/NLE & Video Export (`foleymatch/exporter.py`, `foleymatch/cli.py`)**:
  - Lossless native-rate/bit-depth WAV region slices, 48kHz stereo 24-bit peak-limited multi-layer varispeed mixdowns with equal-power de-click fades, video-linked REAPER `.rpp` projects (Reference Video Track 1 + `FADEIN`/`FADEOUT`), DaVinci Resolve / Premiere FCPXML v1.10 timelines with video spine + audio lanes, PyAV stream-copy + 48kHz 192k AAC muxed MP4 (`export_muxed_mp4`), `LICENSES_USED.txt` ledgers, and complete ZIP bundles.
  - Full CLI (`foleymatch index|search|export|serve`) with `--model auto|0.9b|3b`, `--similar`, `--ucs`, `--demos-dir`, and `--format muxed-mp4`.
- **Offline Studio Web UI & Windows Launchers (`server.py`, `static/*`, `launch_foleymatch.bat`, `launch_demo.bat`, `scripts/setup_windows.ps1`)**:
  - Zero-CDN dark-mode FastAPI + Web Audio studio with RFC 7233 HTTP 206 Range streaming, interactive 3-lane draggable waveform timeline, motion-onset ticks with Snap to Hit / Auto-Spot, Find Similar (`~ Sim`), sibling-take stepper, UCS filter chips, BWF/iXML metadata inspector, keyboard-first transport, Demo Clips strip, and one-click Spotted MP4 export.
