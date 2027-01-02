# Changelog

All notable changes to FoleyMatch are documented in this file.

## [0.4.0] - 2027-01-02

### Added
- **Booyaka v3 Design System & Light/Dark Themes (`foleymatch/static/index.html`, `foleymatch/static/styles.css`, `foleymatch/static/app.js`)**:
  - Replaced the legacy dark theme with Pure Paper (light) and Crisp Obsidian (dark) palettes using Signal Terracotta accents and zero CDN dependencies.
  - Added theme persistence under `localStorage["booyaka:theme"]`, `prefers-color-scheme` fallback, same-origin iframe `postMessage` sync, and `?embed=1` chrome hiding.
  - Rebuilt the studio around Shell B workbench layout: 46px top instrument bar with Match / Index Library mode tabs, left control rail (`01 / Video Source`, `02 / Query & Weights`, `03 / Options` with sticky footer actions), hairline metric ledger (`Results`, `Top Score`, `Hits`, `A-B Span`, `Slots`, `FPS`), slide-over Folder Indexer drawer, and shortcuts popover.
  - Synced waveform, playhead, level meter, motion energy curve, and timeline lane colors to live CSS tokens via `getThemePalette()` with automatic redraw on theme change or resize.
  - Added `Ctrl+Enter` (match/search), `/` (focus query), `?` (shortcuts), `Esc` (close drawer/popover), and the `Auto-audition on arrow keys` option toggle.

### Fixed
- **Initial Telemetry LED Class & Filter Layout (`foleymatch/static/index.html`, `foleymatch/static/styles.css`)**:
  - Aligned the initial `#gpu-led` class with `.telem-dot.led-idle`.
  - Retained wider duration filter inputs (`68px` columns in `.filter-grid`) and full-span `Info` button layout in `.hit-actions`.

## [0.3.0] - 2027-01-01

### Added
- **Studio UI Parity for Transient/Envelope Sync (`foleymatch/static/index.html`, `foleymatch/static/styles.css`, `foleymatch/static/app.js`)**:
  - Added the Envelope Sync weight slider (`envelope_weight`) in the search bar and result card badges for `envelope_score`, `transient_peak_ms`, and `recommended_offset_ms` when present.
  - Updated Auto-Spot and Snap to align the clip's transient peak onset to the target visual impact peak, keeping pitch adjustments transient-locked, forwarding `target_impact_ms` on `/api/export`, and clearing locks on manual drag, offset, or trim-start edits.
  - Awaited motion detection on demo clip load so dynamic FPS, energy curve, and target impact timestamps are ready for initial search, and cleared stale sync metadata when stepping sibling takes.
- **CLI & API Repack / Envelope Search Parity (`foleymatch/cli.py`, `foleymatch/server.py`, `foleymatch/store.py`)**:
  - Added `--envelope-weight`, `--target-impact-ms`, and `--index-dtype` flags to `foleymatch search`; when `--video` and `--envelope-weight > 0` are set, `detect_video_motion` populates `SearchRequest.energy_curve` and text output prints `env=`, `offset=`, and `peak=`.
  - Added `foleymatch repack --dtype f32|f16|i8 [--json]` (guarding against missing vault databases) and `POST /api/index/repack` (returning 409 during active indexing jobs), plus `previous_index_bytes` in `FoleyStore.repack_index`.
  - Warned when explicit `--index-dtype` or `FOLEYMATCH_INDEX_DTYPE` differs from an existing vault's persisted dtype across `index`, `search`, and `serve`, while avoiding spurious warnings when no explicit dtype is passed.
  - Added `envelope_weight` and `target_impact_ms` to `/api/search` `query_summary` and logged a warning on batch-embedding fallback in `foleymatch/store.py`.
- **Persisted DuckDB RMS Envelopes (`foleymatch/splitter.py`, `foleymatch/store.py`, `foleymatch/ranker.py`)**:
  - Added idempotent migration `ALTER TABLE regions ADD COLUMN IF NOT EXISTS rms_envelope VARCHAR`, storing 64-bin float RMS envelopes during indexing alongside `waveform_peaks`.
  - Updated `_extract_region_rms_envelope` to resample cached `rms_envelope` directly before falling back to `read_audio_file` for legacy unmigrated rows.

### Fixed
- **Studio BWF FXName & Dynamic Video FPS (`foleymatch/static/app.js`, `foleymatch/static/index.html`)**:
  - Fixed BWF inspector FXName lookup to read `meta.fx_name` (falling back to `meta.fxname`, `meta.title`, or `hit.filename`).
  - Replaced hardcoded `const FPS = 24` with `state.videoFps` populated from `/api/video/{upload_id}/motion` across frame counters, `-1f`/`+1f` stepping, and `/api/export` payloads.
- **MP4 Transcode PTS Rescaling & Frame-Snap Parity (`foleymatch/exporter.py`, `foleymatch/server.py`)**:
  - Rescaled decoded frame timestamps from `in_v.time_base` into `out_v.time_base` with a monotonic guard in `export_muxed_mp4`'s `libx264` transcode path, sharing `_fps_to_rational_rate` with `_fps_to_frame_duration` (preserving 23.976, 29.97, and 59.94 NTSC rates).
  - Added optional `fps` parameter to `render_mixed_stem_array` and `export_mixed_stem` and forwarded `fps=payload.fps` in `server.py` so mixed-stem and muxed-mp4 snap `target_impact_ms` identically.
- **FastAPI Version Sync (`foleymatch/server.py`)**:
  - Synced FastAPI `version` to `foleymatch.__version__` instead of hardcoded `"2.0.0"`.

## [0.2.0] - 2026-12-21

### Added
- **Ego-Motion-Compensated ROI Event Slicing (`foleymatch/motion.py`)**:
  - Added Hann-windowed, soft-regularized 2D FFT phase correlation with sub-pixel parabolic peak refinement and median background residual validation (`estimate_ego_motion`, `compensate_frame_pair`) so global camera panning and handheld jitter no longer trigger false SFX events while preserving hard scene cuts and localized foreground hits.
  - Added foreground bounding-box localization (`localize_foreground_roi`, `crop_frame_roi`), `peak_frame` / `start_s` / `end_s` / `roi` / `ego_shift` fields on `MotionEvent`, `ego_motion` telemetry on `detect_video_motion`, and `slice_roi_events` for spatial-temporal ROI event slicing with optional cropped RGB frame stacks.
- **Transient-Peak Frame Alignment (`foleymatch/splitter.py`, `foleymatch/exporter.py`, `foleymatch/ranker.py`, `foleymatch/cli.py`, `foleymatch/server.py`)**:
  - Added `detect_audio_transient_peak_ms` combining normalized positive spectral flux and short-window RMS attack derivative modulated by local loudness to locate the primary audio impact peak onset.
  - Added `detect_region_transient_peak_ms`, `compute_transient_alignment`, `align_layer_to_impact`, `align_layers_to_motion_events`, and optional `SpotLayer.target_impact_ms` (plus CLI `--target-impact-ms` and API `target_impact_ms`) to align matched SFX clips directly to visual motion-impulse peak frames with varispeed `semitones` awareness and automatic `trim_start_ms` advance when pre-roll exceeds the target impact timestamp.
  - Populated `SearchHit.transient_peak_ms` and `SearchHit.recommended_offset_ms` when `SearchRequest.target_impact_ms` is supplied.
- **Video `energy_curve` vs Audio RMS Envelope ZNCC Reranker (`foleymatch/splitter.py`, `foleymatch/ranker.py`, `foleymatch/server.py`)**:
  - Added `compute_audio_rms_envelope` and `normalized_envelope_xcorr` computing normalized zero-mean cross-correlation (ZNCC) across bounded temporal lags (`envelope_max_lag_ratio`) between a video event's `energy_curve` and candidate SFX RMS envelopes, blended cleanly into `HybridRanker.search` while preserving backwards compatibility.
- **Optional USearch `i8` Scalar Quantization (`foleymatch/store.py`, `foleymatch/config.py`, `foleymatch/cli.py`, `foleymatch/server.py`)**:
  - Added `IndexQuantizationConfig`, `FoleyStore(..., dtype=..., quantization=..., auto_repack=...)`, `FoleyStore.repack_index(...)`, `AppConfig.index_dtype` (`FOLEYMATCH_INDEX_DTYPE`), and `--index-dtype f32|f16|i8` CLI options.
  - Auto-detected persisted `.usearch` index scalar dtype via `USearchIndex.metadata` to keep existing float32 indexes and persisted `i8` indexes backwards compatible.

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
