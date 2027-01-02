/* FoleyMatch Pro Studio Client - Offline Web Audio & Video Foley Workstation */
(() => {
  "use strict";

  // Application State
  const state = {
    stats: null,
    demos: [],
    activeDemoFilename: null,
    videoFile: null,
    videoObjectUrl: null,
    uploadId: null,
    videoDuration: 0,
    videoFps: 24,
    abIn: 0,
    abOut: 0,
    loopEnabled: true,
    motionEvents: [],
    motionCurve: [],
    refAudioFile: null,
    activeUcsCategory: "",
    similarRegionId: null,
    similarSourceName: "",
    hits: [],
    selectedHitIndex: -1,
    expandedBwfRegionIds: new Set(),
    fileRegionsCache: new Map(), // file_id -> regions[]
    audition: {
      regionId: null,
      sourceNode: null,
      startedAtCtx: 0,
      startOffsetSec: 0,
      durationSec: 0,
      rafId: null,
    },
    slots: [
      createEmptySlot(0),
      createEmptySlot(1),
      createEmptySlot(2),
    ],
    rackPlayback: {
      active: false,
      nodes: [],
      startedAtCtx: 0,
      baseTimeSec: 0,
      standalone: false,
    },
    audioCtx: null,
    masterGain: null,
    analyser: null,
    audioBufferCache: new Map(), // region_id -> AudioBuffer
    indexPollTimer: null,
  };

  function createEmptySlot(index) {
    return {
      index,
      hit: null,
      offset_ms: 0,
      gain_db: 0,
      semitones: 0,
      trim_start_ms: 0,
      trim_end_ms: 0,
      fade_in_ms: 10,
      fade_out_ms: 10,
      target_impact_ms: null,
      mute: false,
      solo: false,
    };
  }

  // DOM References
  const el = {
    vaultBadge: document.getElementById("vault-badge"),
    gpuLed: document.getElementById("gpu-led"),
    vaultStatsText: document.getElementById("vault-stats-text"),
    gpuStatusText: document.getElementById("gpu-status-text"),
    tabWorkbench: document.getElementById("tab-workbench"),
    themeToggle: document.getElementById("theme-toggle"),
    iconSun: document.getElementById("icon-sun"),
    iconMoon: document.getElementById("icon-moon"),

    mResults: document.getElementById("m-results"),
    mTopScore: document.getElementById("m-top-score"),
    mMotionHits: document.getElementById("m-motion-hits"),
    mAbSpan: document.getElementById("m-ab-span"),
    mSlots: document.getElementById("m-slots"),
    mFps: document.getElementById("m-fps"),

    optAutoAudition: document.getElementById("opt-auto-audition"),
    optIndexDtype: document.getElementById("opt-index-dtype"),
    optEmbedDim: document.getElementById("opt-embed-dim"),

    searchForm: document.getElementById("search-form"),
    searchText: document.getElementById("search-text"),
    videoWeight: document.getElementById("video-weight"),
    videoWeightVal: document.getElementById("video-weight-val"),
    bm25Weight: document.getElementById("bm25-weight"),
    bm25WeightVal: document.getElementById("bm25-weight-val"),
    envelopeWeight: document.getElementById("envelope-weight"),
    envelopeWeightVal: document.getElementById("envelope-weight-val"),
    minDurS: document.getElementById("min-dur-s"),
    maxDurS: document.getElementById("max-dur-s"),
    packFilter: document.getElementById("pack-filter"),
    btnSearch: document.getElementById("btn-search"),

    btnToggleIndexer: document.getElementById("btn-toggle-indexer"),
    btnShortcuts: document.getElementById("btn-shortcuts"),
    shortcutsModal: document.getElementById("shortcuts-modal"),
    btnCloseShortcuts: document.getElementById("btn-close-shortcuts"),
    indexerDrawer: document.getElementById("indexer-drawer"),
    drawerScrim: document.getElementById("drawer-scrim"),
    drawerVaultStat: document.getElementById("drawer-vault-stat"),
    drawerIndexStat: document.getElementById("drawer-index-stat"),
    indexDirInput: document.getElementById("index-dir-input"),
    btnStartIndex: document.getElementById("btn-start-index"),
    btnCloseIndexer: document.getElementById("btn-close-indexer"),
    indexProgressFill: document.getElementById("index-progress-fill"),
    indexStateLabel: document.getElementById("index-state-label"),
    indexCountsLabel: document.getElementById("index-counts-label"),
    indexCurrentFile: document.getElementById("index-current-file"),

    demoStrip: document.getElementById("demo-strip"),
    demoChips: document.getElementById("demo-chips"),
    videoFilename: document.getElementById("video-filename"),
    motionCountPill: document.getElementById("motion-count-pill"),
    videoFileInput: document.getElementById("video-file-input"),
    btnClearVideo: document.getElementById("btn-clear-video"),
    videoDropzone: document.getElementById("video-dropzone"),
    videoPlayerWrap: document.getElementById("video-player-wrap"),
    videoEl: document.getElementById("video-el"),
    abInReadout: document.getElementById("ab-in-readout"),
    abOutReadout: document.getElementById("ab-out-readout"),
    videoTimecode: document.getElementById("video-timecode"),
    abTrack: document.getElementById("ab-track"),
    motionEnergyCanvas: document.getElementById("motion-energy-canvas"),
    motionTicksLayer: document.getElementById("motion-ticks-layer"),
    abSelection: document.getElementById("ab-selection"),
    abPlayhead: document.getElementById("ab-playhead"),
    abHandleIn: document.getElementById("ab-handle-in"),
    abHandleOut: document.getElementById("ab-handle-out"),
    btnFrameBack: document.getElementById("btn-frame-back"),
    btnPlayPause: document.getElementById("btn-play-pause"),
    btnFrameFwd: document.getElementById("btn-frame-fwd"),
    btnLoopToggle: document.getElementById("btn-loop-toggle"),
    btnAutoSpot: document.getElementById("btn-auto-spot"),
    btnMatchVideo: document.getElementById("btn-match-video"),

    resultsMeta: document.getElementById("results-meta"),
    similarModePill: document.getElementById("similar-mode-pill"),
    ucsStrip: document.getElementById("ucs-strip"),
    ucsChips: document.getElementById("ucs-chips"),
    resultsList: document.getElementById("results-list"),
    refAudioInput: document.getElementById("ref-audio-input"),
    refAudioBadge: document.getElementById("ref-audio-badge"),

    masterMeter: document.getElementById("master-meter"),
    btnAuditionRack: document.getElementById("btn-audition-rack"),
    btnStopAudio: document.getElementById("btn-stop-audio"),
    btnExportMp4: document.getElementById("btn-export-mp4"),
    timelineRuler: document.getElementById("timeline-ruler"),
    timelineLanes: document.getElementById("timeline-lanes"),
    timelinePlayhead: document.getElementById("timeline-playhead"),
    rackSlots: document.getElementById("rack-slots"),
    toast: document.getElementById("toast"),
  };

  // Theme Persistence & Canvas Palette Sync (Booyaka v3)
  function readStorage(k) {
    try { return window.localStorage.getItem(k); } catch (_) { return null; }
  }

  function writeStorage(k, v) {
    try { window.localStorage.setItem(k, v); } catch (_) {}
  }

  function currentTheme() {
    const t = document.documentElement.dataset.theme;
    if (t === "dark" || t === "light") return t;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function getThemePalette() {
    const cs = getComputedStyle(document.documentElement);
    const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    return {
      bg: pick("--bg", "#0c0c0d"),
      surface: pick("--surface", "#131315"),
      canvasBg: pick("--canvas-bg", "#0c0c0d"),
      canvasFade: pick("--canvas-fade", "rgba(12, 12, 13, 0.62)"),
      border: pick("--border", "rgba(255, 255, 255, 0.08)"),
      borderStrong: pick("--border-strong", "rgba(255, 255, 255, 0.15)"),
      ink: pick("--ink", "#f4f4f6"),
      accent: pick("--accent", "#f06a43"),
      accentSoft: pick("--accent-soft", "rgba(240, 106, 67, 0.18)"),
      forest: pick("--forest", "#34d399"),
      ochre: pick("--ochre", "#fbbf24"),
      ochreSoft: pick("--ochre-soft", "rgba(251, 191, 36, 0.18)"),
      crimson: pick("--crimson", "#f87171"),
      steel: pick("--steel", "#60a5fa"),
    };
  }

  function syncThemeUI() {
    const dark = currentTheme() === "dark";
    if (el.iconSun) el.iconSun.classList.toggle("hidden", !dark);
    if (el.iconMoon) el.iconMoon.classList.toggle("hidden", dark);
    if (el.themeToggle) {
      el.themeToggle.title = dark ? "Switch to Pure Paper (light)" : "Switch to Crisp Obsidian (dark)";
    }
  }

  function broadcastTheme(theme) {
    document.querySelectorAll("iframe").forEach((frame) => {
      if (frame.contentWindow) {
        try {
          frame.contentWindow.postMessage({ type: "booyaka:theme", theme }, window.location.origin);
        } catch (_) {}
      }
    });
  }

  function redrawThemedCanvases() {
    renderMotionOverlay();
    renderMultiTrackTimeline();
    el.resultsList.querySelectorAll(".hit-card").forEach((card) => {
      const idx = Number(card.dataset.hitIndex);
      const hit = state.hits[idx];
      const canvas = card.querySelector(".hit-wave-wrap canvas");
      if (canvas && hit) {
        drawWaveformCanvas(canvas, hit.waveform_peaks, null);
      }
    });
  }

  function applyTheme(next, persist = true) {
    if (next !== "dark" && next !== "light") return;
    document.documentElement.dataset.theme = next;
    if (persist) writeStorage("booyaka:theme", next);
    syncThemeUI();
    broadcastTheme(next);
    requestAnimationFrame(redrawThemedCanvases);
  }

  function initThemeSync() {
    const saved = readStorage("booyaka:theme");
    if (saved === "dark" || saved === "light") {
      document.documentElement.dataset.theme = saved;
    }
    syncThemeUI();

    window.addEventListener("message", (ev) => {
      if (ev.origin !== window.location.origin) return;
      const data = ev.data;
      if (data && data.type === "booyaka:theme" && (data.theme === "dark" || data.theme === "light")) {
        applyTheme(data.theme, true);
      }
    });

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const onChange = () => {
        if (!readStorage("booyaka:theme")) {
          syncThemeUI();
          requestAnimationFrame(redrawThemedCanvases);
        }
      };
      if (mq.addEventListener) mq.addEventListener("change", onChange);
    }
  }

  function updateMetricLedger() {
    if (el.mResults) el.mResults.textContent = String(state.hits.length);
    if (el.mTopScore) {
      el.mTopScore.textContent = state.hits.length > 0
        ? `${(Number(state.hits[0].score || 0) * 100).toFixed(1)}%`
        : "-";
    }
    if (el.mMotionHits) el.mMotionHits.textContent = String(state.motionEvents.length);
    if (el.mAbSpan) {
      const span = Math.max(0, (state.abOut || 0) - (state.abIn || 0));
      el.mAbSpan.textContent = `${span.toFixed(3)}s`;
    }
    if (el.mSlots) {
      const active = state.slots.filter((s) => s.hit !== null).length;
      el.mSlots.textContent = `${active}/3`;
    }
    if (el.mFps) el.mFps.textContent = String(formatFps(getVideoFps()));
  }

  // Utilities
  let toastTimer = null;
  function showToast(msg, isError = false) {
    el.toast.textContent = msg;
    el.toast.classList.toggle("toast-err", isError);
    el.toast.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 3400);
  }

  function formatTimecode(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const mins = Math.floor(sec / 60);
    const rem = sec % 60;
    const whole = Math.floor(rem);
    const ms = Math.round((rem - whole) * 1000);
    return (
      String(mins).padStart(2, "0") +
      ":" +
      String(whole).padStart(2, "0") +
      "." +
      String(Math.min(999, ms)).padStart(3, "0")
    );
  }

  function formatDuration(ms) {
    if (!Number.isFinite(ms)) return "0.00s";
    return (ms / 1000).toFixed(2) + "s";
  }

  function dbToGain(db) {
    return Math.pow(10, db / 20);
  }

  function semitonesToRate(st) {
    return Math.pow(2, st / 12);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getVideoFps() {
    const fps = Number(state.videoFps);
    return Number.isFinite(fps) && fps > 0 ? fps : 24;
  }

  function formatFps(fps) {
    return Number(fps.toFixed(3));
  }

  function computeTransientAlignedOffsetMs(hit, targetImpactMs, semitones = 0) {
    const target = Math.max(0, Math.round(Number(targetImpactMs) || 0));
    if (hit && hit.transient_peak_ms !== null && hit.transient_peak_ms !== undefined) {
      const playedPeak = Number(hit.transient_peak_ms) / semitonesToRate(semitones);
      return Math.max(0, Math.round(target - playedPeak));
    }
    if (hit && hit.recommended_offset_ms !== null && hit.recommended_offset_ms !== undefined) {
      return Math.max(0, Math.round(Number(hit.recommended_offset_ms)));
    }
    return target;
  }

  function getTimelineDurationMs() {
    let maxMs = state.videoDuration > 0 ? Math.round(state.videoDuration * 1000) : 6000;
    for (const s of state.slots) {
      if (!s.hit) continue;
      const rate = semitonesToRate(s.semitones);
      const span = Math.max(50, (s.trim_end_ms || s.hit.duration_ms || 1000) - (s.trim_start_ms || 0));
      const endMs = (s.offset_ms || 0) + Math.round(span / rate);
      if (endMs > maxMs) maxMs = endMs;
    }
    return Math.max(2000, maxMs);
  }

  // Web Audio Engine
  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioCtx();
      state.masterGain = state.audioCtx.createGain();
      state.masterGain.gain.value = 0.92;
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 256;
      state.masterGain.connect(state.analyser);
      state.analyser.connect(state.audioCtx.destination);
      startMeterLoop();
    }
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume();
    }
    return state.audioCtx;
  }

  async function loadRegionAudioBuffer(regionId) {
    if (state.audioBufferCache.has(regionId)) {
      return state.audioBufferCache.get(regionId);
    }
    const ctx = ensureAudioContext();
    const res = await fetch(`/api/region/${regionId}/audio`);
    if (!res.ok) throw new Error(`Audio fetch failed (${res.status})`);
    const arrBuf = await res.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrBuf);
    state.audioBufferCache.set(regionId, decoded);
    return decoded;
  }

  function startMeterLoop() {
    const canvas = el.masterMeter;
    const g = canvas.getContext("2d");
    const data = new Uint8Array(state.analyser.frequencyBinCount);

    function draw() {
      state.analyser.getByteTimeDomainData(data);
      let peak = 0;
      for (let i = 0; i < data.length; i++) {
        const v = Math.abs(data[i] - 128) / 128;
        if (v > peak) peak = v;
      }
      const w = canvas.width;
      const h = canvas.height;
      const pal = getThemePalette();
      g.fillStyle = pal.canvasBg;
      g.fillRect(0, 0, w, h);

      const levelW = Math.min(w, Math.round(peak * w * 1.6));
      if (levelW > 0) {
        const grad = g.createLinearGradient(0, 0, w, 0);
        grad.addColorStop(0, pal.forest);
        grad.addColorStop(0.75, pal.ochre);
        grad.addColorStop(1, pal.crimson);
        g.fillStyle = grad;
        g.fillRect(0, 1, levelW, h - 2);
      }

      g.fillStyle = pal.borderStrong;
      for (let x = 16; x < w; x += 16) g.fillRect(x, 0, 1, h);
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  // Single-Hit Audition
  function stopHitAudition() {
    if (state.audition.sourceNode) {
      try {
        state.audition.sourceNode.stop();
        state.audition.sourceNode.disconnect();
      } catch (_) {}
      state.audition.sourceNode = null;
    }
    if (state.audition.rafId) {
      cancelAnimationFrame(state.audition.rafId);
      state.audition.rafId = null;
    }
    const prevId = state.audition.regionId;
    state.audition.regionId = null;
    if (prevId !== null) {
      const card = el.resultsList.querySelector(`.hit-card[data-region-id="${prevId}"]`);
      if (card) {
        card.classList.remove("playing");
        const btn = card.querySelector(".btn-audition");
        if (btn) btn.textContent = "Play";
        const canvas = card.querySelector(".hit-wave-wrap canvas");
        const hit = state.hits.find((h) => h.region_id === prevId);
        if (canvas && hit) drawWaveformCanvas(canvas, hit.waveform_peaks, null);
      }
    }
  }

  async function auditionHit(hit, startFraction = 0) {
    const isSame = state.audition.regionId === hit.region_id && startFraction === 0;
    stopHitAudition();
    if (isSame) return;

    try {
      const ctx = ensureAudioContext();
      const buffer = await loadRegionAudioBuffer(hit.region_id);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(state.masterGain);

      const offsetSec = Math.max(0, Math.min(buffer.duration - 0.01, buffer.duration * startFraction));
      state.audition.regionId = hit.region_id;
      state.audition.sourceNode = src;
      state.audition.startedAtCtx = ctx.currentTime;
      state.audition.startOffsetSec = offsetSec;
      state.audition.durationSec = buffer.duration;

      const card = el.resultsList.querySelector(`.hit-card[data-region-id="${hit.region_id}"]`);
      if (card) {
        card.classList.add("playing");
        const btn = card.querySelector(".btn-audition");
        if (btn) btn.textContent = "Stop";
      }

      src.onended = () => {
        if (state.audition.sourceNode === src) stopHitAudition();
      };

      src.start(0, offsetSec);

      const tick = () => {
        if (state.audition.regionId !== hit.region_id) return;
        const elapsed = ctx.currentTime - state.audition.startedAtCtx;
        const posFrac = (state.audition.startOffsetSec + elapsed) / Math.max(0.01, state.audition.durationSec);
        if (card) {
          const canvas = card.querySelector(".hit-wave-wrap canvas");
          if (canvas) drawWaveformCanvas(canvas, hit.waveform_peaks, Math.min(1, posFrac));
        }
        if (posFrac < 1) {
          state.audition.rafId = requestAnimationFrame(tick);
        }
      };
      state.audition.rafId = requestAnimationFrame(tick);
    } catch (err) {
      showToast(`Audition failed: ${err.message}`, true);
    }
  }

  // Multi-Layer 3-Slot Web Audio Sync (with Fade In / Fade Out envelopes)
  function isSlotAudible(slot) {
    if (!slot.hit) return false;
    const anySolo = state.slots.some((s) => s.hit && s.solo);
    if (anySolo) return slot.solo && !slot.mute;
    return !slot.mute;
  }

  function stopRackAudio() {
    for (const item of state.rackPlayback.nodes) {
      try {
        item.src.stop();
        item.src.disconnect();
        item.gain.disconnect();
      } catch (_) {}
    }
    state.rackPlayback.nodes = [];
    state.rackPlayback.active = false;
    state.rackPlayback.standalone = false;
  }

  function updateLiveSlotGains() {
    if (!state.rackPlayback.active || !state.audioCtx) return;
    const now = state.audioCtx.currentTime;
    for (const item of state.rackPlayback.nodes) {
      const slot = state.slots[item.slotIndex];
      const audible = isSlotAudible(slot);
      const target = audible ? dbToGain(slot.gain_db) : 0.0;
      item.gain.gain.cancelScheduledValues(now);
      item.gain.gain.setTargetAtTime(target, now, 0.012);
    }
  }

  async function startRackAudioFrom(baseTimeSec, standalone = false) {
    stopRackAudio();
    const occupied = state.slots.filter((s) => s.hit !== null);
    if (occupied.length === 0) return;

    const ctx = ensureAudioContext();
    const buffers = await Promise.all(
      occupied.map(async (slot) => ({
        slot,
        buffer: await loadRegionAudioBuffer(slot.hit.region_id),
      }))
    );

    if (!standalone && el.videoEl.paused) return;

    const now = ctx.currentTime;
    state.rackPlayback.active = true;
    state.rackPlayback.standalone = standalone;
    state.rackPlayback.startedAtCtx = now;
    state.rackPlayback.baseTimeSec = baseTimeSec;

    for (const { slot, buffer } of buffers) {
      const rate = semitonesToRate(slot.semitones);
      const trimStartSec = Math.max(0, (slot.trim_start_ms || 0) / 1000);
      const trimEndRaw = slot.trim_end_ms > 0 ? slot.trim_end_ms / 1000 : buffer.duration;
      const trimEndSec = Math.min(buffer.duration, Math.max(trimStartSec + 0.02, trimEndRaw));
      const sourceSpanSec = trimEndSec - trimStartSec;
      const timelineDurationSec = sourceSpanSec / rate;
      const slotStartOnTimeline = (slot.offset_ms || 0) / 1000;
      const slotEndOnTimeline = slotStartOnTimeline + timelineDurationSec;

      if (baseTimeSec >= slotEndOnTimeline) continue;

      let when = now;
      let bufOffset = trimStartSec;
      let playSourceDur = sourceSpanSec;
      let remainingTimelineDur = timelineDurationSec;

      if (baseTimeSec < slotStartOnTimeline) {
        when = now + (slotStartOnTimeline - baseTimeSec);
      } else {
        const intoSlotTimeline = baseTimeSec - slotStartOnTimeline;
        const intoSource = intoSlotTimeline * rate;
        bufOffset = trimStartSec + intoSource;
        playSourceDur = Math.max(0.01, trimEndSec - bufOffset);
        remainingTimelineDur = playSourceDur / rate;
      }

      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.playbackRate.value = rate;

      const gain = ctx.createGain();
      const targetGain = isSlotAudible(slot) ? dbToGain(slot.gain_db) : 0.0;
      const fadeInSec = Math.min(remainingTimelineDur * 0.45, Math.max(0, (slot.fade_in_ms || 0) / 1000));
      const fadeOutSec = Math.min(remainingTimelineDur * 0.45, Math.max(0, (slot.fade_out_ms || 0) / 1000));

      if (targetGain > 0 && fadeInSec > 0.002 && baseTimeSec <= slotStartOnTimeline + 0.01) {
        gain.gain.setValueAtTime(0.0001, when);
        gain.gain.linearRampToValueAtTime(targetGain, when + fadeInSec);
      } else {
        gain.gain.setValueAtTime(targetGain, when);
      }
      if (targetGain > 0 && fadeOutSec > 0.002) {
        const fadeOutStart = Math.max(when + fadeInSec, when + remainingTimelineDur - fadeOutSec);
        gain.gain.setValueAtTime(targetGain, fadeOutStart);
        gain.gain.linearRampToValueAtTime(0.0001, when + remainingTimelineDur);
      }

      src.connect(gain);
      gain.connect(state.masterGain);
      src.start(when, bufOffset, playSourceDur);
      state.rackPlayback.nodes.push({ slotIndex: slot.index, src, gain });
    }
  }

  // Canvas Waveform Drawing
  function drawWaveformCanvas(canvas, peaks, playheadFrac = null, options = {}) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(60, Math.round(rect.width || canvas.width || 195));
    const cssH = Math.max(18, Math.round(rect.height || canvas.height || 40));
    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }
    const g = canvas.getContext("2d");
    g.save();
    g.scale(dpr, dpr);

    const pal = getThemePalette();
    if (!options.transparentBg) {
      g.fillStyle = pal.canvasBg;
      g.fillRect(0, 0, cssW, cssH);
      g.strokeStyle = pal.borderStrong;
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(0, cssH / 2);
      g.lineTo(cssW, cssH / 2);
      g.stroke();
    } else {
      g.clearRect(0, 0, cssW, cssH);
    }

    const arr = Array.isArray(peaks) && peaks.length > 0 ? peaks : [];
    if (arr.length === 0) {
      g.restore();
      return;
    }

    const trimStartFrac = options.trimStartFrac ?? 0;
    const trimEndFrac = options.trimEndFrac ?? 1;
    const startIdx = Math.floor(trimStartFrac * arr.length);
    const endIdx = Math.max(startIdx + 1, Math.ceil(trimEndFrac * arr.length));
    const slice = options.cropToTrim ? arr.slice(startIdx, endIdx) : arr;
    const barW = cssW / Math.max(1, slice.length);
    const midY = cssH / 2;
    const primaryColor = options.waveColor || pal.steel;

    for (let i = 0; i < slice.length; i++) {
      const frac = i / slice.length;
      const amp = Math.max(0.04, Math.min(1.0, Number(slice[i]) || 0));
      const halfH = amp * (cssH * 0.44);
      const x = i * barW;
      const beforePlay = playheadFrac !== null && frac <= playheadFrac;
      g.fillStyle = beforePlay ? pal.accent : primaryColor;
      g.fillRect(x, midY - halfH, Math.max(1, barW - 0.6), halfH * 2);
    }

    // Draw fade-in / fade-out wedges if provided
    if (options.fadeInFrac > 0) {
      const fw = Math.min(cssW * 0.45, options.fadeInFrac * cssW);
      g.fillStyle = pal.canvasFade;
      g.beginPath();
      g.moveTo(0, 0);
      g.lineTo(fw, 0);
      g.lineTo(0, cssH);
      g.closePath();
      g.fill();
    }
    if (options.fadeOutFrac > 0) {
      const fw = Math.min(cssW * 0.45, options.fadeOutFrac * cssW);
      g.fillStyle = pal.canvasFade;
      g.beginPath();
      g.moveTo(cssW, 0);
      g.lineTo(cssW - fw, 0);
      g.lineTo(cssW, cssH);
      g.closePath();
      g.fill();
    }

    if (playheadFrac !== null) {
      const px = playheadFrac * cssW;
      g.fillStyle = pal.ink;
      g.fillRect(px - 1, 0, 2, cssH);
    }
    g.restore();
  }

  // Stats, UCS Categories & Demo Clips
  async function fetchStats() {
    try {
      const res = await fetch("/api/stats");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.stats = data;

      el.vaultStatsText.textContent = `${data.file_count} files / ${data.region_count} regions`;
      const m = data.model || {};
      const gpuLabel = m.gpu_name ? m.gpu_name.replace("NVIDIA GeForce ", "") : (m.device || "CPU");
      const activeVariant = m.variant || m.model_variant || "";
      const variantLabel = activeVariant ? `WeMM-${activeVariant}` : "WeMM";
      el.gpuStatusText.textContent = `${variantLabel} | ${gpuLabel}`;
      if (el.vaultBadge && m.model_id) {
        const modeNote = m.configured_model_variant ? ` (config: ${m.configured_model_variant})` : "";
        el.vaultBadge.title = `Model: ${m.model_id}${modeNote} | Device: ${gpuLabel}`;
      }
      el.gpuLed.className = "telem-dot " + (data.region_count > 0 ? "led-ready" : "led-busy");
      const dtype = data.index_dtype || "f32";
      const dim = m.embedding_dim || 512;
      if (el.drawerVaultStat) el.drawerVaultStat.textContent = `${data.file_count} files / ${data.region_count} regions`;
      if (el.drawerIndexStat) el.drawerIndexStat.textContent = `${dim}d / ${dtype}`;
      if (el.optIndexDtype) el.optIndexDtype.textContent = dtype;
      if (el.optEmbedDim) el.optEmbedDim.textContent = `${dim}d`;
      updateMetricLedger();

      // Pack filter
      const prevPack = el.packFilter.value;
      const packs = Array.isArray(data.packs) ? data.packs : [];
      el.packFilter.innerHTML = `<option value="">All Packs (${packs.length})</option>`;
      for (const p of packs) {
        const name = typeof p === "string" ? p : (p.pack || p.name || "");
        if (!name) continue;
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        el.packFilter.appendChild(opt);
      }
      if (prevPack) el.packFilter.value = prevPack;

      // UCS Category Chips
      renderUcsChips(Array.isArray(data.ucs_categories) ? data.ucs_categories : []);
    } catch (_) {
      el.gpuLed.className = "telem-dot led-err";
      el.gpuStatusText.textContent = "Server offline";
    }
  }

  function renderUcsChips(categories) {
    if (!categories || categories.length === 0) {
      el.ucsStrip.classList.add("hidden");
      return;
    }
    el.ucsStrip.classList.remove("hidden");
    el.ucsChips.innerHTML = "";

    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "chip-btn" + (state.activeUcsCategory === "" ? " active" : "");
    allBtn.textContent = "All";
    allBtn.addEventListener("click", () => {
      state.activeUcsCategory = "";
      renderUcsChips(categories);
      if (state.hits.length > 0 || el.searchText.value.trim() || state.uploadId) {
        executeSearch({ includeVideo: Boolean(state.uploadId || state.videoFile) });
      }
    });
    el.ucsChips.appendChild(allBtn);

    categories.slice(0, 18).forEach((entry) => {
      const cat = typeof entry === "string" ? entry : (entry.ucs_category || entry.category || "");
      const count = typeof entry === "object" ? (entry.region_count ?? entry.file_count ?? "") : "";
      if (!cat) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn" + (state.activeUcsCategory === cat ? " active" : "");
      btn.textContent = count !== "" ? `${cat} (${count})` : cat;
      btn.addEventListener("click", () => {
        state.activeUcsCategory = state.activeUcsCategory === cat ? "" : cat;
        renderUcsChips(categories);
        if (el.searchText.value.trim() || state.uploadId || state.videoFile || state.similarRegionId) {
          executeSearch({ includeVideo: Boolean(state.uploadId || state.videoFile) });
        } else {
          // Run pure UCS browse search using the category name
          el.searchText.value = state.activeUcsCategory.toLowerCase();
          executeSearch({ includeVideo: false });
        }
      });
      el.ucsChips.appendChild(btn);
    });
  }

  async function fetchDemos() {
    try {
      const res = await fetch("/api/demos");
      if (!res.ok) return;
      const data = await res.json();
      state.demos = Array.isArray(data.demos) ? data.demos : [];
      renderDemoStrip();
    } catch (_) {}
  }

  function renderDemoStrip() {
    if (!state.demos.length) {
      el.demoStrip.classList.add("hidden");
      return;
    }
    el.demoStrip.classList.remove("hidden");
    el.demoChips.innerHTML = "";
    for (const demo of state.demos) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn chip-demo" + (state.activeDemoFilename === demo.filename ? " active" : "");
      btn.textContent = demo.label || demo.filename;
      btn.title = `Load demo clip ${demo.filename} and auto-match`;
      btn.addEventListener("click", () => loadDemoClip(demo.filename));
      el.demoChips.appendChild(btn);
    }
  }

  async function loadDemoClip(filename) {
    try {
      showToast(`Loading demo clip: ${filename}...`);
      const res = await fetch(`/api/demos/${encodeURIComponent(filename)}/load`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      if (state.videoObjectUrl) {
        URL.revokeObjectURL(state.videoObjectUrl);
        state.videoObjectUrl = null;
      }
      state.videoFile = null;
      state.activeDemoFilename = filename;
      state.uploadId = data.upload_id;
      state.videoFps = 24;
      state.motionEvents = [];
      state.motionCurve = [];
      renderDemoStrip();

      el.videoEl.src = data.video_url;
      el.videoEl.muted = true;
      el.videoFilename.textContent = data.filename;
      el.videoDropzone.classList.add("hidden");
      el.videoPlayerWrap.classList.remove("hidden");
      el.btnClearVideo.disabled = false;
      el.btnFrameBack.disabled = false;
      el.btnFrameFwd.disabled = false;
      el.btnMatchVideo.disabled = false;
      el.btnAutoSpot.disabled = false;

      // Detect motion first so videoFps, energy_curve, and target_impact_ms are warm for search.
      await fetchVideoMotion(data.upload_id);
      await executeSearch({ includeVideo: true });
    } catch (err) {
      showToast(`Demo load failed: ${err.message}`, true);
    }
  }

  // Motion-Onset Detection & Scrubber Overlay
  async function fetchVideoMotion(uploadId) {
    if (!uploadId) return;
    try {
      const res = await fetch(`/api/video/${encodeURIComponent(uploadId)}/motion`, { method: "POST" });
      if (!res.ok) return;
      const data = await res.json();
      if (state.uploadId !== uploadId) return;
      const detectedFps = Number(data.fps);
      if (Number.isFinite(detectedFps) && detectedFps > 0) {
        state.videoFps = detectedFps;
      }
      state.motionEvents = Array.isArray(data.events) ? data.events : [];
      state.motionCurve = Array.isArray(data.energy_curve) ? data.energy_curve : [];
      updateVideoTimelineUI();
      renderMotionOverlay();
    } catch (_) {}
  }

  function renderMotionOverlay() {
    el.motionTicksLayer.innerHTML = "";
    const dur = state.videoDuration || (state.motionEvents.length ? Math.max(...state.motionEvents.map((e) => e.time_s)) + 0.5 : 0);

    if (state.motionEvents.length > 0) {
      el.motionCountPill.textContent = `${state.motionEvents.length} hits`;
      el.motionCountPill.classList.remove("hidden");
    } else {
      el.motionCountPill.classList.add("hidden");
    }

    // Draw energy curve
    const canvas = el.motionEnergyCanvas;
    const rect = el.abTrack.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width || 520));
    const h = Math.max(18, Math.round(rect.height || 24));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, w, h);
    if (state.motionCurve.length > 1) {
      const pal = getThemePalette();
      const vals = state.motionCurve.map((v) =>
        typeof v === "object" && v !== null ? Number(v.energy) || 0 : Number(v) || 0
      );
      const maxVal = Math.max(0.01, ...vals);
      g.fillStyle = pal.ochreSoft;
      g.beginPath();
      g.moveTo(0, h);
      vals.forEach((val, idx) => {
        const x = (idx / (vals.length - 1)) * w;
        const y = h - (Math.max(0, val) / maxVal) * (h * 0.85);
        g.lineTo(x, y);
      });
      g.lineTo(w, h);
      g.closePath();
      g.fill();
    }

    updateMetricLedger();
    if (dur <= 0) return;

    for (const ev of state.motionEvents) {
      const pct = Math.max(0, Math.min(100, (ev.time_s / dur) * 100));
      const tick = document.createElement("div");
      tick.className = `motion-tick kind-${ev.kind || "impact"}`;
      tick.style.left = `${pct}%`;
      const label = ev.kind === "scene_cut" ? "Scene Cut" : "Impact Hit";
      tick.title = `${label} @ ${Number(ev.time_s).toFixed(2)}s (strength ${Number(ev.strength || 0).toFixed(2)}) - click to seek`;
      tick.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        el.videoEl.currentTime = ev.time_s;
        updateVideoTimelineUI();
        if (!el.videoEl.paused) startRackAudioFrom(ev.time_s, false);
      });
      el.motionTicksLayer.appendChild(tick);
    }
  }

  function findStrongestImpactMs(withinAB = true) {
    const events = state.motionEvents.filter((ev) => {
      if (!withinAB || state.videoDuration <= 0) return true;
      return ev.time_s >= state.abIn && ev.time_s <= state.abOut;
    });
    const impacts = events.filter((ev) => ev.kind !== "scene_cut");
    const pool = impacts.length > 0 ? impacts : events;
    if (pool.length === 0) return Math.round((el.videoEl.currentTime || 0) * 1000);
    let best = pool[0];
    for (const ev of pool) {
      if ((ev.strength || 0) > (best.strength || 0)) best = ev;
    }
    return Math.round(best.time_ms ?? best.time_s * 1000);
  }

  function findNearestImpactMs(currentMs) {
    if (state.motionEvents.length === 0) return currentMs;
    let nearest = state.motionEvents[0];
    let bestDist = Infinity;
    for (const ev of state.motionEvents) {
      const ms = Math.round(ev.time_ms ?? ev.time_s * 1000);
      const dist = Math.abs(ms - currentMs);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = ev;
      }
    }
    return Math.round(nearest.time_ms ?? nearest.time_s * 1000);
  }

  // Folder Indexer (Slide-Over Drawer)
  function setIndexerOpen(open) {
    el.indexerDrawer.classList.toggle("open", open);
    el.indexerDrawer.setAttribute("aria-hidden", String(!open));
    if (el.drawerScrim) el.drawerScrim.classList.toggle("hidden", !open);
    if (el.tabWorkbench) {
      el.tabWorkbench.classList.toggle("active", !open);
      el.tabWorkbench.setAttribute("aria-selected", String(!open));
    }
    el.btnToggleIndexer.classList.toggle("active", open);
    el.btnToggleIndexer.setAttribute("aria-selected", String(open));
  }

  async function triggerIndex() {
    const dir = el.indexDirInput.value.trim();
    if (!dir) {
      showToast("Enter a folder path containing audio files.", true);
      return;
    }
    el.btnStartIndex.disabled = true;
    try {
      const res = await fetch("/api/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ directory: dir }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderIndexStatus(data);
      showToast("Incremental indexing started.");
      startIndexPolling();
    } catch (err) {
      showToast(`Index failed: ${err.message}`, true);
      el.btnStartIndex.disabled = false;
    }
  }

  function renderIndexStatus(st) {
    const status = st.status || "idle";
    const total = st.total_files || 0;
    const processed = st.processed_files || 0;
    const regions = st.indexed_regions || 0;
    const skipped = st.skipped_files || 0;
    const unchanged = st.unchanged_files || 0;

    let pct = 0;
    if (status === "completed") pct = 100;
    else if (total > 0) pct = Math.min(100, Math.round((processed / total) * 100));

    el.indexProgressFill.style.width = `${pct}%`;
    el.indexStateLabel.textContent = `Status: ${status}${st.error ? " (" + st.error + ")" : ""}`;
    el.indexCountsLabel.textContent = `${processed} / ${total} files | ${regions} regions | ${unchanged} unchanged | ${skipped} skipped`;
    el.indexCurrentFile.textContent = st.current_file || "";
    el.btnStartIndex.disabled = status === "running";
  }

  function startIndexPolling() {
    if (state.indexPollTimer) clearInterval(state.indexPollTimer);
    state.indexPollTimer = setInterval(async () => {
      try {
        const res = await fetch("/api/index/status");
        if (!res.ok) return;
        const st = await res.json();
        renderIndexStatus(st);
        if (st.status !== "running") {
          clearInterval(state.indexPollTimer);
          state.indexPollTimer = null;
          await fetchStats();
          if (st.status === "completed") {
            showToast(`Indexing complete: ${st.indexed_regions || 0} regions ready.`);
          } else if (st.status === "failed") {
            showToast(`Indexing failed: ${st.error || "Unknown error"}`, true);
          }
        }
      } catch (_) {}
    }, 650);
  }

  // Video Dropzone, Upload & Looping Player
  async function loadLocalVideoFile(file) {
    if (!file) return;
    if (state.videoObjectUrl) URL.revokeObjectURL(state.videoObjectUrl);
    state.videoFile = file;
    state.activeDemoFilename = null;
    state.uploadId = null;
    state.videoFps = 24;
    state.motionEvents = [];
    state.motionCurve = [];
    renderDemoStrip();
    renderMotionOverlay();

    state.videoObjectUrl = URL.createObjectURL(file);
    el.videoEl.src = state.videoObjectUrl;
    el.videoEl.muted = true;
    el.videoFilename.textContent = file.name;
    el.videoDropzone.classList.add("hidden");
    el.videoPlayerWrap.classList.remove("hidden");
    el.btnClearVideo.disabled = false;
    el.btnFrameBack.disabled = false;
    el.btnFrameFwd.disabled = false;
    el.btnMatchVideo.disabled = false;
    el.btnAutoSpot.disabled = false;

    showToast(`Loaded silent reference: ${file.name}`);

    // Pre-upload to server to get upload_id and detect visual motion hits right away
    try {
      const fd = new FormData();
      fd.append("video", file, file.name);
      const res = await fetch("/api/video/upload", { method: "POST", body: fd });
      if (res.ok) {
        const data = await res.json();
        if (state.videoFile === file && data.upload_id) {
          state.uploadId = data.upload_id;
          fetchVideoMotion(data.upload_id);
        }
      }
    } catch (_) {}
  }

  function clearVideo() {
    el.videoEl.pause();
    stopRackAudio();
    if (state.videoObjectUrl) {
      URL.revokeObjectURL(state.videoObjectUrl);
      state.videoObjectUrl = null;
    }
    state.videoFile = null;
    state.activeDemoFilename = null;
    state.uploadId = null;
    state.videoDuration = 0;
    state.videoFps = 24;
    state.abIn = 0;
    state.abOut = 0;
    state.motionEvents = [];
    state.motionCurve = [];
    renderDemoStrip();
    renderMotionOverlay();

    el.videoEl.removeAttribute("src");
    el.videoEl.load();
    el.videoFilename.textContent = "No clip loaded";
    el.videoDropzone.classList.remove("hidden");
    el.videoPlayerWrap.classList.add("hidden");
    el.btnClearVideo.disabled = true;
    el.btnFrameBack.disabled = true;
    el.btnFrameFwd.disabled = true;
    el.btnMatchVideo.disabled = true;
    el.btnAutoSpot.disabled = true;
    el.btnPlayPause.textContent = "Play";
    updateVideoTimelineUI();
    renderMultiTrackTimeline();
  }

  function updateVideoTimelineUI() {
    const dur = state.videoDuration || 0;
    const cur = el.videoEl.currentTime || 0;
    const fps = getVideoFps();
    const frame = Math.floor(cur * fps);

    el.abInReadout.textContent = `${state.abIn.toFixed(3)}s`;
    el.abOutReadout.textContent = `${state.abOut.toFixed(3)}s`;
    el.videoTimecode.textContent = `${formatTimecode(cur)} / ${formatTimecode(dur)} | F:${String(frame).padStart(3, "0")} | ${formatFps(fps)}fps`;

    if (dur <= 0) {
      el.abSelection.style.left = "0%";
      el.abSelection.style.width = "100%";
      el.abHandleIn.style.left = "0%";
      el.abHandleOut.style.left = "100%";
      el.abPlayhead.style.left = "0%";
    } else {
      const inPct = (state.abIn / dur) * 100;
      const outPct = (state.abOut / dur) * 100;
      const curPct = Math.min(100, Math.max(0, (cur / dur) * 100));

      el.abSelection.style.left = `${inPct}%`;
      el.abSelection.style.width = `${Math.max(0.5, outPct - inPct)}%`;
      el.abHandleIn.style.left = `${inPct}%`;
      el.abHandleOut.style.left = `${outPct}%`;
      el.abPlayhead.style.left = `${curPct}%`;
    }

    updateRackPlayheadPosition(cur * 1000);
    updateMetricLedger();
  }

  function updateRackPlayheadPosition(currentMs) {
    const totalMs = getTimelineDurationMs();
    const lanesRect = el.timelineLanes.getBoundingClientRect();
    const trackWidth = Math.max(100, lanesRect.width - 26);
    const frac = Math.max(0, Math.min(1, currentMs / totalMs));
    el.timelinePlayhead.style.left = `${26 + frac * trackWidth}px`;
  }

  function bindABScrubber() {
    let dragging = null;
    function clientXToTime(clientX) {
      const rect = el.abTrack.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      return frac * (state.videoDuration || 0);
    }

    el.abHandleIn.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      dragging = "in";
      el.abHandleIn.setPointerCapture(e.pointerId);
    });
    el.abHandleOut.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      dragging = "out";
      el.abHandleOut.setPointerCapture(e.pointerId);
    });
    el.abTrack.addEventListener("pointerdown", (e) => {
      if (state.videoDuration <= 0) return;
      dragging = "playhead";
      const t = clientXToTime(e.clientX);
      el.videoEl.currentTime = t;
      updateVideoTimelineUI();
      if (!el.videoEl.paused) startRackAudioFrom(t, false);
    });
    window.addEventListener("pointermove", (e) => {
      if (!dragging || state.videoDuration <= 0) return;
      const t = clientXToTime(e.clientX);
      if (dragging === "in") {
        state.abIn = Math.max(0, Math.min(state.abOut - 0.1, t));
        if (el.videoEl.currentTime < state.abIn) el.videoEl.currentTime = state.abIn;
      } else if (dragging === "out") {
        state.abOut = Math.min(state.videoDuration, Math.max(state.abIn + 0.1, t));
        if (el.videoEl.currentTime > state.abOut) el.videoEl.currentTime = state.abOut;
      } else if (dragging === "playhead") {
        el.videoEl.currentTime = t;
      }
      updateVideoTimelineUI();
    });
    window.addEventListener("pointerup", () => {
      if (dragging === "playhead" && !el.videoEl.paused) {
        startRackAudioFrom(el.videoEl.currentTime, false);
      }
      dragging = null;
    });
  }

  function toggleVideoPlayback() {
    if (!state.videoFile && !state.uploadId) {
      if (state.rackPlayback.active) {
        stopRackAudio();
        el.btnPlayPause.textContent = "Play";
      } else {
        startRackAudioFrom(0, true);
        el.btnPlayPause.textContent = "Pause";
      }
      return;
    }

    if (el.videoEl.paused) {
      if (el.videoEl.currentTime < state.abIn || el.videoEl.currentTime >= state.abOut - 0.03) {
        el.videoEl.currentTime = state.abIn;
      }
      el.videoEl.play().then(() => {
        el.btnPlayPause.textContent = "Pause";
        startRackAudioFrom(el.videoEl.currentTime, false);
      }).catch((err) => showToast(`Playback blocked: ${err.message}`, true));
    } else {
      el.videoEl.pause();
      stopRackAudio();
      el.btnPlayPause.textContent = "Play";
    }
  }

  function startVideoSyncLoop() {
    function frameTick() {
      if (!el.videoEl.paused && state.videoDuration > 0) {
        const cur = el.videoEl.currentTime;
        if (state.loopEnabled && state.abOut > state.abIn && cur >= state.abOut) {
          el.videoEl.currentTime = state.abIn;
          startRackAudioFrom(state.abIn, false);
        }
        updateVideoTimelineUI();
      } else if (state.rackPlayback.active && state.rackPlayback.standalone && state.audioCtx) {
        const elapsedSec = state.audioCtx.currentTime - state.rackPlayback.startedAtCtx;
        updateRackPlayheadPosition((state.rackPlayback.baseTimeSec + elapsedSec) * 1000);
      }
      requestAnimationFrame(frameTick);
    }
    requestAnimationFrame(frameTick);
  }

  // Search API (Text, Silent Video, Ref Audio, Find Similar, UCS Filter)
  async function executeSearch({ includeVideo = true, similarRegionId = null, similarSourceName = "" } = {}) {
    const text = el.searchText.value.trim();
    const isSimilar = similarRegionId !== null;
    const hasVideo = !isSimilar && includeVideo && (state.videoFile !== null || state.uploadId !== null);
    const hasAudio = !isSimilar && state.refAudioFile !== null;

    if (!isSimilar && !text && !hasVideo && !hasAudio) {
      showToast("Enter a text query, load a video clip, or pick a reference WAV.", true);
      return;
    }

    if (isSimilar) {
      state.similarRegionId = similarRegionId;
      state.similarSourceName = similarSourceName || `Region #${similarRegionId}`;
      el.similarModePill.textContent = `Similar: ${state.similarSourceName} (x)`;
      el.similarModePill.classList.remove("hidden");
    } else {
      state.similarRegionId = null;
      state.similarSourceName = "";
      el.similarModePill.classList.add("hidden");
    }

    const fd = new FormData();
    if (isSimilar) {
      fd.append("similar_region_id", String(similarRegionId));
      fd.append("bm25_weight", "0.0");
    } else {
      if (text) fd.append("text", text);
      if (hasVideo) {
        if (state.uploadId) {
          fd.append("upload_id", state.uploadId);
        } else if (state.videoFile) {
          fd.append("video", state.videoFile, state.videoFile.name);
        }
        if (state.videoDuration > 0) {
          fd.append("start_s", state.abIn.toFixed(3));
          fd.append("end_s", state.abOut.toFixed(3));
        }
      }
      if (hasAudio) {
        fd.append("audio", state.refAudioFile, state.refAudioFile.name);
      }
      fd.append("video_weight", (Number(el.videoWeight.value) / 100).toFixed(2));
      fd.append("bm25_weight", (Number(el.bm25Weight.value) / 100).toFixed(2));
      fd.append("envelope_weight", (Number(el.envelopeWeight.value) / 100).toFixed(2));
      if (hasVideo && state.motionEvents.length > 0) {
        fd.append("target_impact_ms", String(findStrongestImpactMs(true)));
      }
    }

    if (el.minDurS.value !== "") {
      fd.append("min_duration_ms", String(Math.round(Number(el.minDurS.value) * 1000)));
    }
    if (el.maxDurS.value !== "") {
      fd.append("max_duration_ms", String(Math.round(Number(el.maxDurS.value) * 1000)));
    }
    if (el.packFilter.value) {
      fd.append("pack", el.packFilter.value);
    }
    if (state.activeUcsCategory) {
      fd.append("ucs_category", state.activeUcsCategory);
    }
    fd.append("limit", "25");

    el.btnSearch.disabled = true;
    el.btnMatchVideo.disabled = true;
    el.resultsMeta.textContent = "Searching...";

    try {
      const res = await fetch("/api/search", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      if (data.upload_id && !state.uploadId) {
        state.uploadId = data.upload_id;
        fetchVideoMotion(data.upload_id);
      }

      state.hits = Array.isArray(data.hits) ? data.hits : [];
      state.selectedHitIndex = state.hits.length > 0 ? 0 : -1;
      el.resultsMeta.textContent = `${state.hits.length} hits | ${Number(data.elapsed_ms || 0).toFixed(0)} ms`;
      renderResults();
    } catch (err) {
      el.resultsMeta.textContent = "Error";
      showToast(`Search failed: ${err.message}`, true);
    } finally {
      el.btnSearch.disabled = false;
      el.btnMatchVideo.disabled = !(state.videoFile || state.uploadId);
    }
  }

  async function stepSiblingTake(hitIdx, delta) {
    const hit = state.hits[hitIdx];
    if (!hit) return;
    try {
      let siblings = state.fileRegionsCache.get(hit.file_id);
      if (!siblings) {
        const res = await fetch(`/api/file/${hit.file_id}/regions`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        siblings = Array.isArray(data.regions) ? data.regions : [];
        state.fileRegionsCache.set(hit.file_id, siblings);
      }
      if (siblings.length <= 1) return;
      const curPos = Math.max(0, siblings.findIndex((r) => r.region_id === hit.region_id));
      const nextPos = (curPos + delta + siblings.length) % siblings.length;
      const nextReg = siblings[nextPos];
      state.hits[hitIdx] = {
        ...hit,
        ...nextReg,
        envelope_score: 0,
        transient_peak_ms: null,
        recommended_offset_ms: null,
        sibling_count: siblings.length,
        _takeIndex: nextPos + 1,
      };
      renderResults();
      auditionHit(state.hits[hitIdx], 0);
    } catch (err) {
      showToast(`Take stepper error: ${err.message}`, true);
    }
  }

  function buildBwfInspectorHtml(hit) {
    const meta = hit.bwf_meta && typeof hit.bwf_meta === "object" ? hit.bwf_meta : {};
    const fields = [
      ["CATID", hit.cat_id || meta.cat_id || "-"],
      ["UCS Category", hit.ucs_category || meta.ucs_category || "-"],
      ["FXName", meta.fx_name || meta.fxname || meta.title || hit.filename],
      ["Designer", meta.designer || meta.originator || "-"],
      ["Library", meta.library || hit.pack || "-"],
      ["Loudness", `${Number(hit.lufs_approx ?? 0).toFixed(1)} LUFS / ${Number(hit.peak_dbfs ?? 0).toFixed(1)} dBFS`],
      ["Centroid", `${Math.round(hit.spectral_centroid_hz || 0)} Hz`],
      ["Keywords", Array.isArray(meta.keywords) ? meta.keywords.join(", ") : (meta.keywords || "-")],
      ["Description", meta.description || meta.comment || "-"],
    ];
    return `
      <div class="bwf-inspector mono">
        ${fields
          .map(
            ([k, v]) => `
          <div class="bwf-field">
            <span class="bwf-key">${escapeHtml(k)}</span>
            <span class="bwf-val" title="${escapeHtml(v)}">${escapeHtml(v)}</span>
          </div>`
          )
          .join("")}
      </div>
    `;
  }

  function renderResults() {
    stopHitAudition();
    if (state.hits.length === 0) {
      updateMetricLedger();
      el.resultsList.innerHTML = `
        <div class="empty-state card">
          <span class="idle-eyebrow">No Matches</span>
          <p class="empty-title">No matching regions found</p>
          <p class="empty-sub">Try clearing the UCS chip, broadening duration filters, or indexing an SFX library folder.</p>
        </div>
      `;
      return;
    }

    updateMetricLedger();
    el.resultsList.innerHTML = "";
    state.hits.forEach((hit, idx) => {
      const card = document.createElement("article");
      card.className = "hit-card" + (idx === state.selectedHitIndex ? " selected" : "");
      card.dataset.regionId = String(hit.region_id);
      card.dataset.hitIndex = String(idx);

      const srKhz = hit.sample_rate
        ? `${(hit.sample_rate / 1000).toFixed(hit.sample_rate % 1000 === 0 ? 0 : 1)} kHz`
        : "? kHz";
      const bitStr = hit.bit_depth ? `${hit.bit_depth}-bit` : "PCM";
      const chStr = hit.channels === 1 ? "Mono" : `${hit.channels || 2}ch`;
      const scorePct = Math.max(0, Math.min(100, Math.round((hit.score || 0) * 100)));
      const licBadge = hit.license_file
        ? `<span class="badge badge-lic" title="${escapeHtml(hit.license_file)}">LIC</span>`
        : "";
      const ucsBadge = hit.ucs_category
        ? `<span class="badge badge-ucs">${escapeHtml(hit.ucs_category)}</span>`
        : "";
      const takeTotal = Number(hit.sibling_count || 1);
      const takeCur = hit._takeIndex || (Number(hit.region_index ?? 0) + 1);
      const takeStepperHtml =
        takeTotal > 1
          ? `<span class="take-stepper mono" title="Cycle sibling takes from this multi-variation WAV">
               <button type="button" class="btn-take-prev">&lt;</button>
               <span>Take ${takeCur}/${takeTotal}</span>
               <button type="button" class="btn-take-next">&gt;</button>
             </span>`
          : "";
      const hasEnvScore = hit.envelope_score !== undefined && hit.envelope_score !== null && Number(hit.envelope_score) > 0;
      const envBadge = hasEnvScore
        ? `<span class="badge badge-env mono" title="RMS envelope ZNCC score">env:${Number(hit.envelope_score).toFixed(2)}</span>`
        : "";
      const peakBadge = hit.transient_peak_ms !== undefined && hit.transient_peak_ms !== null
        ? `<span class="badge badge-sync mono" title="Detected audio transient peak onset">pk:${Math.round(Number(hit.transient_peak_ms))}ms</span>`
        : "";
      const offsetBadge = hit.recommended_offset_ms !== undefined && hit.recommended_offset_ms !== null
        ? `<span class="badge badge-sync mono" title="Recommended timeline offset aligned to target impact">off:${Math.round(Number(hit.recommended_offset_ms))}ms</span>`
        : "";
      const isExpanded = state.expandedBwfRegionIds.has(hit.region_id);

      card.innerHTML = `
        <div class="hit-main-row">
          <div class="hit-info">
            <div class="hit-title-row">
              <span class="rank-num mono">#${idx + 1}</span>
              <span class="hit-filename" title="${escapeHtml(hit.file_path || hit.filename)}">${escapeHtml(hit.filename)}</span>
            </div>
            <div class="hit-badges">
              <span class="badge badge-pack">${escapeHtml(hit.pack || "Library")}</span>
              ${ucsBadge}
              <span class="badge badge-tech mono">${srKhz} / ${bitStr} / ${chStr} / ${formatDuration(hit.duration_ms)}</span>
              ${licBadge}
              ${envBadge}
              ${peakBadge}
              ${offsetBadge}
              ${takeStepperHtml}
            </div>
            <div class="score-row mono">
              <div class="score-bar-track"><div class="score-bar-fill" style="width:${scorePct}%"></div></div>
              <span>${(Number(hit.score || 0) * 100).toFixed(1)}%</span>
              <span>vec:${Number(hit.vector_score || 0).toFixed(2)}</span>
              <span>bm25:${Number(hit.bm25_score || 0).toFixed(2)}</span>
            </div>
          </div>
          <div class="hit-wave-wrap" title="Click anywhere on waveform to audition">
            <canvas width="195" height="40"></canvas>
          </div>
          <div class="hit-actions">
            <button type="button" class="bar-btn bar-btn-xs btn-audition">Play</button>
            <button type="button" class="bar-btn bar-btn-xs btn-similar" title="Find acoustically similar SFX (R)">~ Sim</button>
            <button type="button" class="bar-btn bar-btn-xs bar-btn-primary btn-spot">+ Spot</button>
            <button type="button" class="bar-btn bar-btn-xs btn-info" title="Inspect BWF / iXML / UCS metadata">${isExpanded ? "Hide" : "Info"}</button>
          </div>
        </div>
        ${isExpanded ? buildBwfInspectorHtml(hit) : ""}
      `;

      card.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        selectHitIndex(idx, false);
      });

      const waveWrap = card.querySelector(".hit-wave-wrap");
      const canvas = card.querySelector(".hit-wave-wrap canvas");
      card.querySelector(".btn-audition").addEventListener("click", () => {
        selectHitIndex(idx, false);
        auditionHit(hit, 0);
      });
      waveWrap.addEventListener("click", (e) => {
        selectHitIndex(idx, false);
        const rect = waveWrap.getBoundingClientRect();
        const frac = Math.max(0, Math.min(0.98, (e.clientX - rect.left) / Math.max(1, rect.width)));
        auditionHit(hit, frac);
      });
      card.querySelector(".btn-similar").addEventListener("click", () => {
        selectHitIndex(idx, false);
        executeSearch({ includeVideo: false, similarRegionId: hit.region_id, similarSourceName: hit.filename });
      });
      card.querySelector(".btn-spot").addEventListener("click", () => {
        selectHitIndex(idx, false);
        spotHitToRack(hit);
      });
      card.querySelector(".btn-info").addEventListener("click", () => {
        if (state.expandedBwfRegionIds.has(hit.region_id)) {
          state.expandedBwfRegionIds.delete(hit.region_id);
        } else {
          state.expandedBwfRegionIds.add(hit.region_id);
        }
        renderResults();
      });

      const btnPrevTake = card.querySelector(".btn-take-prev");
      const btnNextTake = card.querySelector(".btn-take-next");
      if (btnPrevTake) btnPrevTake.addEventListener("click", () => stepSiblingTake(idx, -1));
      if (btnNextTake) btnNextTake.addEventListener("click", () => stepSiblingTake(idx, 1));

      el.resultsList.appendChild(card);
      requestAnimationFrame(() => drawWaveformCanvas(canvas, hit.waveform_peaks, null));
    });
  }

  function selectHitIndex(idx, autoAudition = false) {
    if (state.hits.length === 0) return;
    const clamped = Math.max(0, Math.min(state.hits.length - 1, idx));
    state.selectedHitIndex = clamped;
    el.resultsList.querySelectorAll(".hit-card").forEach((c, i) => {
      c.classList.toggle("selected", i === clamped);
      if (i === clamped) c.scrollIntoView({ block: "nearest" });
    });
    if (autoAudition) {
      auditionHit(state.hits[clamped], 0);
    }
  }

  // Interactive Multi-Track Timeline (Draggable Blocks + Trim Handles)
  function renderMultiTrackTimeline() {
    const totalMs = getTimelineDurationMs();

    // Ruler marks
    el.timelineRuler.innerHTML = "";
    const stepMs = totalMs <= 4000 ? 500 : totalMs <= 12000 ? 1000 : 2000;
    for (let ms = 0; ms <= totalMs; ms += stepMs) {
      const mark = document.createElement("span");
      mark.className = "ruler-mark";
      mark.style.left = `${(ms / totalMs) * 100}%`;
      mark.textContent = `${(ms / 1000).toFixed(stepMs < 1000 ? 1 : 0)}s`;
      el.timelineRuler.appendChild(mark);
    }

    const pal = getThemePalette();
    const waveColors = [pal.accent, pal.steel, pal.forest];
    const laneEls = el.timelineLanes.querySelectorAll(".timeline-lane");

    state.slots.forEach((slot, idx) => {
      const laneTrack = laneEls[idx]?.querySelector(".lane-track");
      if (!laneTrack) return;
      laneTrack.innerHTML = "";
      if (!slot.hit) return;

      const durMs = Math.max(100, Math.round(slot.hit.duration_ms || 1000));
      const trimStart = Math.max(0, slot.trim_start_ms || 0);
      const trimEnd = Math.min(durMs, slot.trim_end_ms || durMs);
      const rate = semitonesToRate(slot.semitones);
      const clipSpanMs = Math.max(40, (trimEnd - trimStart) / rate);

      const leftPct = Math.max(0, Math.min(99, (slot.offset_ms / totalMs) * 100));
      const widthPct = Math.max(1.5, Math.min(100 - leftPct, (clipSpanMs / totalMs) * 100));

      const block = document.createElement("div");
      block.className = `clip-block slot-c${idx}` + (!isSlotAudible(slot) ? " clip-muted" : "");
      block.style.left = `${leftPct}%`;
      block.style.width = `${widthPct}%`;
      block.title = `${slot.hit.filename} | Drag to move offset, drag edges to trim`;

      const canvas = document.createElement("canvas");
      const label = document.createElement("span");
      label.className = "clip-label mono";
      label.textContent = slot.hit.filename;

      const trimL = document.createElement("div");
      trimL.className = "clip-trim-handle clip-trim-l";
      trimL.title = "Drag to adjust Trim Start";

      const trimR = document.createElement("div");
      trimR.className = "clip-trim-handle clip-trim-r";
      trimR.title = "Drag to adjust Trim End";

      block.appendChild(canvas);
      block.appendChild(label);
      block.appendChild(trimL);
      block.appendChild(trimR);
      laneTrack.appendChild(block);

      requestAnimationFrame(() => {
        drawWaveformCanvas(canvas, slot.hit.waveform_peaks, null, {
          transparentBg: true,
          waveColor: waveColors[idx],
          cropToTrim: true,
          trimStartFrac: trimStart / durMs,
          trimEndFrac: trimEnd / durMs,
          fadeInFrac: (slot.fade_in_ms || 0) / clipSpanMs,
          fadeOutFrac: (slot.fade_out_ms || 0) / clipSpanMs,
        });
      });

      // Drag handlers (Move offset or Trim L/R)
      const startDrag = (mode, e) => {
        e.stopPropagation();
        e.preventDefault();
        const trackRect = laneTrack.getBoundingClientRect();
        const startX = e.clientX;
        const initOffset = slot.offset_ms;
        const initTrimS = slot.trim_start_ms;
        const initTrimE = slot.trim_end_ms || durMs;

        const onMove = (mv) => {
          const dxPx = mv.clientX - startX;
          const dxMs = Math.round((dxPx / Math.max(1, trackRect.width)) * totalMs);
          if (mode === "move") {
            slot.offset_ms = Math.max(0, Math.min(totalMs - 50, initOffset + dxMs));
            slot.target_impact_ms = null;
          } else if (mode === "trim-l") {
            const deltaSrc = Math.round(dxMs * rate);
            const nextTrimS = Math.max(0, Math.min(initTrimE - 50, initTrimS + deltaSrc));
            const appliedSrc = nextTrimS - initTrimS;
            slot.trim_start_ms = nextTrimS;
            slot.offset_ms = Math.max(0, initOffset + Math.round(appliedSrc / rate));
            slot.target_impact_ms = null;
          } else if (mode === "trim-r") {
            const deltaSrc = Math.round(dxMs * rate);
            slot.trim_end_ms = Math.max(initTrimS + 50, Math.min(durMs, initTrimE + deltaSrc));
          }
          renderMultiTrackTimeline();
          syncSlotReadoutsOnly(idx);
        };

        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          renderRackSlots();
          if (state.rackPlayback.active && !el.videoEl.paused) {
            startRackAudioFrom(el.videoEl.currentTime, false);
          }
        };

        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      };

      block.addEventListener("pointerdown", (e) => startDrag("move", e));
      trimL.addEventListener("pointerdown", (e) => startDrag("trim-l", e));
      trimR.addEventListener("pointerdown", (e) => startDrag("trim-r", e));
    });

    updateRackPlayheadPosition((el.videoEl.currentTime || 0) * 1000);
  }

  function syncSlotReadoutsOnly(idx) {
    const slot = state.slots[idx];
    const card = el.rackSlots.children[idx];
    if (!card || !slot) return;
    const vo = card.querySelector(".val-offset");
    const io = card.querySelector(".in-offset");
    const vt = card.querySelector(".val-trim");
    if (vo) vo.textContent = `${slot.offset_ms} ms`;
    if (io) io.value = String(slot.offset_ms);
    if (vt) vt.textContent = `${slot.trim_start_ms}-${slot.trim_end_ms} ms`;
  }

  // 3-Slot Rack Spotting & Controls
  function spotHitToRack(hit, explicitSlotIndex = null, explicitOffsetMs = null, targetImpactMs = null) {
    let targetIdx = explicitSlotIndex;
    if (targetIdx === null || targetIdx < 0 || targetIdx > 2) {
      targetIdx = state.slots.findIndex((s) => s.hit === null);
      if (targetIdx === -1) targetIdx = 2;
    }
    const slot = state.slots[targetIdx];
    slot.hit = hit;
    slot.offset_ms = explicitOffsetMs !== null ? explicitOffsetMs : Math.round((el.videoEl.currentTime || 0) * 1000);
    slot.gain_db = 0;
    slot.semitones = 0;
    slot.trim_start_ms = 0;
    slot.trim_end_ms = Math.max(50, Math.round(hit.duration_ms || 1000));
    slot.fade_in_ms = 10;
    slot.fade_out_ms = 10;
    slot.target_impact_ms = targetImpactMs !== null && targetImpactMs !== undefined
      ? Math.max(0, Math.round(Number(targetImpactMs)))
      : null;
    slot.mute = false;
    slot.solo = false;

    renderRackSlots();
    renderMultiTrackTimeline();
    loadRegionAudioBuffer(hit.region_id).catch(() => {});
    const lockNote = slot.target_impact_ms !== null ? ` (hit @ ${slot.target_impact_ms} ms)` : "";
    showToast(`Spotted "${hit.filename}" to Slot ${targetIdx + 1} @ ${slot.offset_ms} ms${lockNote}.`);
  }

  function renderRackSlots() {
    el.rackSlots.innerHTML = "";
    const maxOffsetMs = Math.max(10000, getTimelineDurationMs());
    updateMetricLedger();

    state.slots.forEach((slot) => {
      const card = document.createElement("div");
      card.className =
        "slot-card" +
        (slot.hit ? " occupied" : "") +
        (slot.mute ? " muted" : "") +
        (slot.solo ? " soloed" : "");

      const durMs = slot.hit ? Math.max(100, Math.round(slot.hit.duration_ms || 1000)) : 1000;
      const disabledAttr = slot.hit ? "" : "disabled";

      card.innerHTML = `
        <div class="slot-top">
          <div class="slot-id-group">
            <span class="slot-index c${slot.index} mono">${slot.index + 1}</span>
            ${
              slot.hit
                ? `<span class="slot-source-name" title="${escapeHtml(slot.hit.filename)}">${escapeHtml(slot.hit.filename)}</span>`
                : `<span class="slot-source-empty">Empty Slot (Press 1-3 or + Spot)</span>`
            }
          </div>
          <div class="slot-ms-btns">
            <button type="button" class="btn-ms btn-snap ${slot.target_impact_ms !== null ? "active-lock" : ""}" title="${slot.target_impact_ms !== null ? `Transient-locked to impact @ ${slot.target_impact_ms} ms (click to re-snap)` : "Snap slot transient onset to nearest visual motion hit"}" ${disabledAttr}>Snap</button>
            <button type="button" class="btn-ms btn-mute ${slot.mute ? "active-mute" : ""}" title="Mute Slot" ${disabledAttr}>M</button>
            <button type="button" class="btn-ms btn-solo ${slot.solo ? "active-solo" : ""}" title="Solo Slot" ${disabledAttr}>S</button>
            <button type="button" class="btn-ms btn-clear" title="Clear Slot" ${disabledAttr}>x</button>
          </div>
        </div>

        <div class="slot-controls-grid">
          <div class="param-row">
            <div class="param-label-line">
              <span>Offset</span>
              <span class="mono val-offset">${slot.offset_ms} ms</span>
            </div>
            <input class="in-offset" type="range" min="0" max="${maxOffsetMs}" step="10" value="${slot.offset_ms}" ${disabledAttr} />
          </div>

          <div class="param-row">
            <div class="param-label-line">
              <span>Gain</span>
              <span class="mono val-gain">${slot.gain_db >= 0 ? "+" : ""}${slot.gain_db.toFixed(1)} dB</span>
            </div>
            <input class="in-gain" type="range" min="-24" max="12" step="0.5" value="${slot.gain_db}" ${disabledAttr} />
          </div>

          <div class="param-row">
            <div class="param-label-line">
              <span>Pitch</span>
              <span class="mono val-pitch">${slot.semitones >= 0 ? "+" : ""}${slot.semitones.toFixed(1)} st</span>
            </div>
            <input class="in-pitch" type="range" min="-12" max="12" step="0.5" value="${slot.semitones}" ${disabledAttr} />
          </div>

          <div class="param-row">
            <div class="param-label-line">
              <span>Fade In</span>
              <span class="mono val-fin">${slot.fade_in_ms} ms</span>
            </div>
            <input class="in-fin" type="range" min="0" max="250" step="5" value="${slot.fade_in_ms}" ${disabledAttr} />
          </div>

          <div class="param-row">
            <div class="param-label-line">
              <span>Fade Out</span>
              <span class="mono val-fout">${slot.fade_out_ms} ms</span>
            </div>
            <input class="in-fout" type="range" min="0" max="250" step="5" value="${slot.fade_out_ms}" ${disabledAttr} />
          </div>

          <div class="param-row">
            <div class="param-label-line">
              <span>Trim</span>
              <span class="mono val-trim">${slot.trim_start_ms}-${slot.trim_end_ms}</span>
            </div>
            <div style="display:flex; gap:3px;">
              <input class="in-trim-start" type="range" min="0" max="${Math.max(50, durMs - 50)}" step="10" value="${slot.trim_start_ms}" title="Trim Start (ms)" ${disabledAttr} />
              <input class="in-trim-end" type="range" min="50" max="${durMs}" step="10" value="${slot.trim_end_ms || durMs}" title="Trim End (ms)" ${disabledAttr} />
            </div>
          </div>
        </div>
      `;

      const btnSnap = card.querySelector(".btn-snap");
      const btnMute = card.querySelector(".btn-mute");
      const btnSolo = card.querySelector(".btn-solo");
      const btnClear = card.querySelector(".btn-clear");
      const inOffset = card.querySelector(".in-offset");
      const inGain = card.querySelector(".in-gain");
      const inPitch = card.querySelector(".in-pitch");
      const inFin = card.querySelector(".in-fin");
      const inFout = card.querySelector(".in-fout");
      const inTrimStart = card.querySelector(".in-trim-start");
      const inTrimEnd = card.querySelector(".in-trim-end");

      const valOffset = card.querySelector(".val-offset");
      const valGain = card.querySelector(".val-gain");
      const valPitch = card.querySelector(".val-pitch");
      const valFin = card.querySelector(".val-fin");
      const valFout = card.querySelector(".val-fout");
      const valTrim = card.querySelector(".val-trim");

      btnSnap.addEventListener("click", () => {
        if (state.motionEvents.length === 0) {
          showToast("No motion hits detected on video yet.", true);
          return;
        }
        const anchorMs = slot.target_impact_ms !== null && slot.target_impact_ms !== undefined
          ? slot.target_impact_ms
          : slot.offset_ms;
        const peakMs = findNearestImpactMs(anchorMs);
        slot.target_impact_ms = peakMs;
        slot.offset_ms = computeTransientAlignedOffsetMs(slot.hit, peakMs, slot.semitones);
        renderRackSlots();
        renderMultiTrackTimeline();
        showToast(`Snapped Slot ${slot.index + 1} transient to hit @ ${peakMs} ms (offset ${slot.offset_ms} ms).`);
      });

      btnMute.addEventListener("click", () => {
        slot.mute = !slot.mute;
        renderRackSlots();
        renderMultiTrackTimeline();
        updateLiveSlotGains();
      });

      btnSolo.addEventListener("click", () => {
        slot.solo = !slot.solo;
        renderRackSlots();
        renderMultiTrackTimeline();
        updateLiveSlotGains();
      });

      btnClear.addEventListener("click", () => {
        state.slots[slot.index] = createEmptySlot(slot.index);
        renderRackSlots();
        renderMultiTrackTimeline();
        if (state.rackPlayback.active) {
          startRackAudioFrom(el.videoEl.currentTime || 0, state.rackPlayback.standalone);
        }
      });

      inOffset.addEventListener("input", () => {
        slot.offset_ms = Number(inOffset.value);
        slot.target_impact_ms = null;
        valOffset.textContent = `${slot.offset_ms} ms`;
        renderMultiTrackTimeline();
      });
      inOffset.addEventListener("change", () => {
        if (state.rackPlayback.active && !el.videoEl.paused) startRackAudioFrom(el.videoEl.currentTime, false);
      });

      inGain.addEventListener("input", () => {
        slot.gain_db = Number(inGain.value);
        valGain.textContent = `${slot.gain_db >= 0 ? "+" : ""}${slot.gain_db.toFixed(1)} dB`;
        updateLiveSlotGains();
      });

      inPitch.addEventListener("input", () => {
        slot.semitones = Number(inPitch.value);
        valPitch.textContent = `${slot.semitones >= 0 ? "+" : ""}${slot.semitones.toFixed(1)} st`;
        if (slot.target_impact_ms !== null && slot.target_impact_ms !== undefined && slot.hit) {
          slot.offset_ms = computeTransientAlignedOffsetMs(slot.hit, slot.target_impact_ms, slot.semitones);
          valOffset.textContent = `${slot.offset_ms} ms`;
          inOffset.value = String(slot.offset_ms);
        }
        renderMultiTrackTimeline();
      });
      inPitch.addEventListener("change", () => {
        if (state.rackPlayback.active && !el.videoEl.paused) startRackAudioFrom(el.videoEl.currentTime, false);
      });

      inFin.addEventListener("input", () => {
        slot.fade_in_ms = Number(inFin.value);
        valFin.textContent = `${slot.fade_in_ms} ms`;
        renderMultiTrackTimeline();
      });
      inFout.addEventListener("input", () => {
        slot.fade_out_ms = Number(inFout.value);
        valFout.textContent = `${slot.fade_out_ms} ms`;
        renderMultiTrackTimeline();
      });

      const updateTrim = () => {
        let s = Number(inTrimStart.value);
        let e = Number(inTrimEnd.value);
        if (s >= e - 40) {
          s = Math.max(0, e - 40);
          inTrimStart.value = String(s);
        }
        if (s !== slot.trim_start_ms) {
          slot.target_impact_ms = null;
        }
        slot.trim_start_ms = s;
        slot.trim_end_ms = e;
        valTrim.textContent = `${s}-${e}`;
        renderMultiTrackTimeline();
      };
      inTrimStart.addEventListener("input", updateTrim);
      inTrimEnd.addEventListener("input", updateTrim);

      el.rackSlots.appendChild(card);
    });
  }

  // Export Actions (includes Spotted MP4 + Video-linked DAW Projects + Fades)
  async function triggerExport(format) {
    const activeLayers = state.slots
      .filter((s) => isSlotAudible(s))
      .map((s) => ({
        region_id: s.hit.region_id,
        offset_ms: s.offset_ms,
        gain_db: s.gain_db,
        semitones: s.semitones,
        trim_start_ms: s.trim_start_ms,
        trim_end_ms: s.trim_end_ms || s.hit.duration_ms,
        fade_in_ms: s.fade_in_ms,
        fade_out_ms: s.fade_out_ms,
        ...(s.target_impact_ms !== null && s.target_impact_ms !== undefined
          ? { target_impact_ms: Math.max(0, Math.round(Number(s.target_impact_ms))) }
          : {}),
      }));

    if (activeLayers.length === 0) {
      showToast("Spot at least one audible SFX region to the rack before exporting.", true);
      return;
    }

    if (format === "muxed-mp4" && !state.uploadId) {
      showToast("Load a silent video clip before exporting a Spotted MP4.", true);
      return;
    }

    const rawName = state.activeDemoFilename || (state.videoFile ? state.videoFile.name : "foleymatch_scene");
    const baseName = rawName.replace(/\.[^.]+$/, "");

    const payload = {
      format,
      project_name: baseName,
      total_duration_ms: state.videoDuration > 0 ? Math.round(state.videoDuration * 1000) : null,
      fps: getVideoFps(),
      upload_id: state.uploadId,
      layers: activeLayers,
    };

    showToast(`Exporting ${format}...`);
    try {
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          detail = errJson.detail || detail;
        } catch (_) {}
        throw new Error(detail);
      }

      const blob = await res.blob();
      const cd = res.headers.get("Content-Disposition") || "";
      const match = cd.match(/filename="?([^"]+)"?/i);
      const extMap = {
        "muxed-mp4": "_spotted.mp4",
        "wav-slice": ".wav",
        "mixed-stem": "_mixed_48k.wav",
        "reaper-rpp": ".rpp",
        "fcpxml": ".fcpxml",
        "bundle-zip": "_bundle.zip",
      };
      const filename = match ? match[1] : `${baseName}${extMap[format] || ".bin"}`;

      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      showToast(`Downloaded ${filename}`);
    } catch (err) {
      showToast(`Export failed: ${err.message}`, true);
    }
  }

  // Event & Keyboard Transport Wiring
  function bindEvents() {
    el.videoWeight.addEventListener("input", () => {
      el.videoWeightVal.textContent = `${el.videoWeight.value}%`;
    });
    el.bm25Weight.addEventListener("input", () => {
      el.bm25WeightVal.textContent = `${el.bm25Weight.value}%`;
    });
    el.envelopeWeight.addEventListener("input", () => {
      el.envelopeWeightVal.textContent = `${el.envelopeWeight.value}%`;
    });

    el.searchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      executeSearch({ includeVideo: true });
    });

    el.btnMatchVideo.addEventListener("click", () => executeSearch({ includeVideo: true }));

    el.btnAutoSpot.addEventListener("click", () => {
      if (state.hits.length === 0) {
        showToast("Run a search first to Auto-Spot a retrieved SFX.", true);
        return;
      }
      const chosen = state.hits[Math.max(0, state.selectedHitIndex)] || state.hits[0];
      const peakMs = findStrongestImpactMs(true);
      const alignedOffset = computeTransientAlignedOffsetMs(chosen, peakMs, 0);
      spotHitToRack(chosen, null, alignedOffset, peakMs);
    });

    el.similarModePill.addEventListener("click", () => {
      state.similarRegionId = null;
      state.similarSourceName = "";
      el.similarModePill.classList.add("hidden");
      if (state.uploadId || el.searchText.value.trim()) {
        executeSearch({ includeVideo: Boolean(state.uploadId || state.videoFile) });
      }
    });

    // Theme toggle
    if (el.themeToggle) {
      el.themeToggle.addEventListener("click", () => {
        applyTheme(currentTheme() === "dark" ? "light" : "dark", true);
      });
    }

    // Shortcuts popover
    const toggleShortcuts = (show) => {
      const next = show !== undefined ? show : el.shortcutsModal.classList.contains("hidden");
      el.shortcutsModal.classList.toggle("hidden", !next);
    };
    el.btnShortcuts.addEventListener("click", () => toggleShortcuts());
    el.btnCloseShortcuts.addEventListener("click", () => toggleShortcuts(false));

    // Indexer Drawer (Slide-Over)
    el.btnToggleIndexer.addEventListener("click", () => {
      setIndexerOpen(!el.indexerDrawer.classList.contains("open"));
    });
    if (el.tabWorkbench) {
      el.tabWorkbench.addEventListener("click", () => setIndexerOpen(false));
    }
    if (el.vaultBadge) {
      el.vaultBadge.addEventListener("click", () => setIndexerOpen(true));
    }
    if (el.drawerScrim) {
      el.drawerScrim.addEventListener("click", () => setIndexerOpen(false));
    }
    el.btnCloseIndexer.addEventListener("click", () => setIndexerOpen(false));
    el.btnStartIndex.addEventListener("click", triggerIndex);

    window.addEventListener("resize", () => {
      requestAnimationFrame(redrawThemedCanvases);
    });

    // Video Dropzone & Input
    el.videoDropzone.addEventListener("click", () => el.videoFileInput.click());
    el.videoDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        el.videoFileInput.click();
      }
    });
    el.videoDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      el.videoDropzone.classList.add("drag-over");
    });
    el.videoDropzone.addEventListener("dragleave", () => {
      el.videoDropzone.classList.remove("drag-over");
    });
    el.videoDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      el.videoDropzone.classList.remove("drag-over");
      const file = e.dataTransfer?.files?.[0];
      if (file) loadLocalVideoFile(file);
    });
    el.videoFileInput.addEventListener("change", () => {
      const file = el.videoFileInput.files?.[0];
      if (file) loadLocalVideoFile(file);
      el.videoFileInput.value = "";
    });
    el.btnClearVideo.addEventListener("click", clearVideo);

    // Video Metadata & Transport
    el.videoEl.addEventListener("loadedmetadata", () => {
      state.videoDuration = Number.isFinite(el.videoEl.duration) ? el.videoEl.duration : 0;
      state.abIn = 0;
      state.abOut = state.videoDuration;
      updateVideoTimelineUI();
      renderMotionOverlay();
      renderMultiTrackTimeline();
      renderRackSlots();
    });

    el.videoEl.addEventListener("ended", () => {
      if (state.loopEnabled && state.videoDuration > 0) {
        el.videoEl.currentTime = state.abIn;
        el.videoEl.play().then(() => startRackAudioFrom(state.abIn, false)).catch(() => {});
      } else {
        stopRackAudio();
        el.btnPlayPause.textContent = "Play";
      }
    });

    el.btnPlayPause.addEventListener("click", toggleVideoPlayback);
    const stepFrame = (deltaFrames) => {
      if (state.videoDuration <= 0) return;
      el.videoEl.pause();
      stopRackAudio();
      el.btnPlayPause.textContent = "Play";
      el.videoEl.currentTime = Math.max(0, Math.min(state.videoDuration, el.videoEl.currentTime + deltaFrames / getVideoFps()));
      updateVideoTimelineUI();
    };
    el.btnFrameBack.addEventListener("click", () => stepFrame(-1));
    el.btnFrameFwd.addEventListener("click", () => stepFrame(1));
    el.btnLoopToggle.addEventListener("click", () => {
      state.loopEnabled = !state.loopEnabled;
      el.btnLoopToggle.classList.toggle("active", state.loopEnabled);
      el.btnLoopToggle.classList.toggle("is-active", state.loopEnabled);
    });

    // Click Timeline Ruler to seek video
    el.timelineRuler.addEventListener("pointerdown", (e) => {
      const rect = el.timelineRuler.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const targetSec = (frac * getTimelineDurationMs()) / 1000;
      if (state.videoDuration > 0) {
        el.videoEl.currentTime = Math.min(state.videoDuration, targetSec);
        updateVideoTimelineUI();
        if (!el.videoEl.paused) startRackAudioFrom(el.videoEl.currentTime, false);
      } else {
        updateRackPlayheadPosition(targetSec * 1000);
      }
    });

    // Reference Audio Input
    el.refAudioInput.addEventListener("change", () => {
      const file = el.refAudioInput.files?.[0] || null;
      state.refAudioFile = file;
      if (file) {
        el.refAudioBadge.textContent = `Ref: ${file.name} (x)`;
        el.refAudioBadge.classList.remove("hidden");
        executeSearch({ includeVideo: false });
      }
      el.refAudioInput.value = "";
    });
    el.refAudioBadge.addEventListener("click", () => {
      state.refAudioFile = null;
      el.refAudioBadge.classList.add("hidden");
    });

    // Rack Audition & Export Buttons
    el.btnAuditionRack.addEventListener("click", () => {
      if (state.videoFile || state.uploadId) {
        el.videoEl.currentTime = state.abIn;
        el.videoEl.play().then(() => {
          el.btnPlayPause.textContent = "Pause";
          startRackAudioFrom(state.abIn, false);
        }).catch(() => {});
      } else {
        startRackAudioFrom(0, true);
      }
    });
    el.btnStopAudio.addEventListener("click", () => {
      el.videoEl.pause();
      stopHitAudition();
      stopRackAudio();
      el.btnPlayPause.textContent = "Play";
    });

    document.querySelectorAll("[data-export]").forEach((btn) => {
      btn.addEventListener("click", () => triggerExport(btn.dataset.export));
    });

    // Keyboard-First Soundminer / REAPER Transport + Booyaka v3 Shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        toggleShortcuts(false);
        setIndexerOpen(false);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (!el.btnMatchVideo.disabled) {
          executeSearch({ includeVideo: true });
        } else if (!el.btnSearch.disabled) {
          executeSearch({ includeVideo: false });
        }
        return;
      }
      const tag = document.activeElement?.tagName;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;

      if (e.key === "/") {
        e.preventDefault();
        el.searchText.focus();
        el.searchText.select();
      } else if (e.key === "?") {
        e.preventDefault();
        toggleShortcuts();
      } else if (e.code === "Space") {
        e.preventDefault();
        toggleVideoPlayback();
      } else if (e.key === "i" || e.key === "I") {
        if (state.videoDuration > 0) {
          state.abIn = Math.max(0, Math.min(state.abOut - 0.1, el.videoEl.currentTime));
          updateVideoTimelineUI();
          showToast(`Set A-B In to ${state.abIn.toFixed(2)}s`);
        }
      } else if (e.key === "o" || e.key === "O") {
        if (state.videoDuration > 0) {
          state.abOut = Math.min(state.videoDuration, Math.max(state.abIn + 0.1, el.videoEl.currentTime));
          updateVideoTimelineUI();
          showToast(`Set A-B Out to ${state.abOut.toFixed(2)}s`);
        }
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepFrame(1);
      } else if (e.key === "ArrowUp") {
        if (state.hits.length > 0) {
          e.preventDefault();
          const autoAud = !el.optAutoAudition || el.optAutoAudition.checked;
          selectHitIndex(Math.max(0, state.selectedHitIndex - 1), autoAud);
        }
      } else if (e.key === "ArrowDown") {
        if (state.hits.length > 0) {
          e.preventDefault();
          const autoAud = !el.optAutoAudition || el.optAutoAudition.checked;
          selectHitIndex(Math.min(state.hits.length - 1, state.selectedHitIndex + 1), autoAud);
        }
      } else if (e.key === "1" || e.key === "2" || e.key === "3") {
        const hit = state.hits[Math.max(0, state.selectedHitIndex)];
        if (hit) {
          e.preventDefault();
          spotHitToRack(hit, Number(e.key) - 1);
        }
      } else if (e.key === "s" || e.key === "S") {
        const hit = state.hits[Math.max(0, state.selectedHitIndex)];
        if (hit) {
          e.preventDefault();
          spotHitToRack(hit);
        }
      } else if (e.key === "r" || e.key === "R") {
        const hit = state.hits[Math.max(0, state.selectedHitIndex)];
        if (hit) {
          e.preventDefault();
          executeSearch({ includeVideo: false, similarRegionId: hit.region_id, similarSourceName: hit.filename });
        }
      } else if (e.key === "l" || e.key === "L") {
        state.loopEnabled = !state.loopEnabled;
        el.btnLoopToggle.classList.toggle("active", state.loopEnabled);
        el.btnLoopToggle.classList.toggle("is-active", state.loopEnabled);
      }
    });

    bindABScrubber();
  }

  // Bootstrap
  function init() {
    initThemeSync();
    bindEvents();
    renderRackSlots();
    renderMultiTrackTimeline();
    updateVideoTimelineUI();
    updateMetricLedger();
    startVideoSyncLoop();
    fetchStats();
    fetchDemos();
  }

  init();
})();
