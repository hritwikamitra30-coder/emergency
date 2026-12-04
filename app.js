(() => {
  "use strict";

  // ---- DOM References ----
  const el = {
    recordBtn: document.getElementById("recordBtn"),
    recordBtnLabel: document.getElementById("recordBtnLabel"),
    wisprDictateBtn: document.getElementById("wisprDictateBtn"),
    wisprStatusPill: document.getElementById("wisprStatusPill"),
    micRingWrap: document.getElementById("micRingWrap"),
    captureStatePill: document.getElementById("captureStatePill"),
    timerDisplay: document.getElementById("timerDisplay"),
    speechSupportNote: document.getElementById("speechSupportNote"),
    waveformCanvas: document.getElementById("waveformCanvas"),

    metricPeakDb: document.getElementById("metricPeakDb"),
    metricCentroid: document.getElementById("metricCentroid"),
    metricVariance: document.getElementById("metricVariance"),
    metricWpm: document.getElementById("metricWpm"),
    barLoudness: document.getElementById("barLoudness"),
    barPitch: document.getElementById("barPitch"),
    barTremor: document.getElementById("barTremor"),
    barPace: document.getElementById("barPace"),

    audioFileInput: document.getElementById("audioFileInput"),
    recordedAudioWrap: document.getElementById("recordedAudioWrap"),
    recordedAudioPlayer: document.getElementById("recordedAudioPlayer"),
    transcriptInput: document.getElementById("transcriptInput"),
    clearInputBtn: document.getElementById("clearInputBtn"),
    audioAttachHint: document.getElementById("audioAttachHint"),
    analyzeBtn: document.getElementById("analyzeBtn"),

    wordSignalSummary: document.getElementById("wordSignalSummary"),
    wordTokensWrap: document.getElementById("wordTokensWrap"),

    autoRespondToggle: document.getElementById("autoRespondToggle"),
    autoSpeakToggle: document.getElementById("autoSpeakToggle"),
    engineSettingsBtn: document.getElementById("engineSettingsBtn"),
    engineStatusDot: document.getElementById("engineStatusDot"),
    engineBadgeText: document.getElementById("engineBadgeText"),
    resultEnginePill: document.getElementById("resultEnginePill"),

    emptyState: document.getElementById("emptyState"),
    resultsWrap: document.getElementById("resultsWrap"),
    urgencyBanner: document.getElementById("urgencyBanner"),
    urgencyLevelTag: document.getElementById("urgencyLevelTag"),
    categoryTitle: document.getElementById("categoryTitle"),
    callRecommendation: document.getElementById("callRecommendation"),
    urgencyScoreValue: document.getElementById("urgencyScoreValue"),
    acousticScorePill: document.getElementById("acousticScorePill"),
    semanticScorePill: document.getElementById("semanticScorePill"),
    toneLabel: document.getElementById("toneLabel"),
    toneSummary: document.getElementById("toneSummary"),
    toneCueList: document.getElementById("toneCueList"),
    urgencyBadgeTitle: document.getElementById("urgencyBadgeTitle"),
    toneOpeningText: document.getElementById("toneOpeningText"),
    emergencyNumbersWrap: document.getElementById("emergencyNumbersWrap"),

    speakingBadge: document.getElementById("speakingBadge"),
    ttsStyleLabel: document.getElementById("ttsStyleLabel"),
    voiceSelect: document.getElementById("voiceSelect"),
    voiceSpeedSelect: document.getElementById("voiceSpeedSelect"),
    speakTestBtn: document.getElementById("speakTestBtn"),
    speakPlayBtn: document.getElementById("speakPlayBtn"),
    speakPauseBtn: document.getElementById("speakPauseBtn"),
    speakStopBtn: document.getElementById("speakStopBtn"),
    stepProgressLabel: document.getElementById("stepProgressLabel"),
    stepsList: document.getElementById("stepsList"),
    warningsBox: document.getElementById("warningsBox"),
    doNotDoList: document.getElementById("doNotDoList"),
    disclaimerText: document.getElementById("disclaimerText"),

    settingsDialog: document.getElementById("settingsDialog"),
    closeSettingsBtn: document.getElementById("closeSettingsBtn"),
    saveSettingsBtn: document.getElementById("saveSettingsBtn"),
    useWisprToggle: document.getElementById("useWisprToggle"),
    wisprKeyInput: document.getElementById("wisprKeyInput"),
    useGeminiToggle: document.getElementById("useGeminiToggle"),
    geminiKeyInput: document.getElementById("geminiKeyInput"),
    geminiModelInput: document.getElementById("geminiModelInput"),
  };

  const canvasCtx = el.waveformCanvas.getContext("2d");

  // ---- Application State ----
  const state = {
    isRecording: false,
    mediaStream: null,
    mediaRecorder: null,
    audioChunks: [],
    audioBlob: null,
    audioBase64: null,
    audioMimeType: null,
    wavBase64: null,
    audioUrl: null,
    audioCtx: null,
    analyser: null,
    rafId: null,
    timerId: null,
    recordStartMs: 0,
    lastSpeechActivityMs: 0,
    voiceActiveMs: 0,
    hasVoiceStarted: false,
    silenceAutoTriggered: false,
    recognition: null,
    recognitionEndedPromise: null,
    finalTranscript: "",
    interimTranscript: "",
    rmsSamples: [],
    centroidSamples: [],
    peakDbMax: -60,
    acousticMetrics: { hasAudio: false },
    lastResult: null,
    wordDebounceId: null,
    dictateAutoAnalyzeId: null,
    wisprArmed: false,
    serverGeminiConfigured: false,
    serverWisprConfigured: false,
    neuralTtsAvailable: false,
    neuralVoices: [],
    defaultNeuralVoice: "en-US-AvaMultilingualNeural",
    engineSettings: {
      useWisprFlow: true,
      wisprApiKey: "",
      useGemini: true,
      geminiApiKey: "",
      geminiModel: "gemini-2.5-flash",
    },
    tts: {
      speaking: false,
      paused: false,
      queue: [],
      queueIdx: 0,
      pauseTimerId: null,
      voices: [],
      activeAudioEl: null,
      activeAudioUrl: null,
      prefetchMap: new Map(),
      runId: 0,
    },
  };

  const SCENARIOS = {
    cardiac: {
      transcript:
        "Please help! My dad is clutching his chest, saying there is crushing pressure spreading to his left arm and he can barely catch his breath!",
      acousticMetrics: {
        hasAudio: true,
        peakDb: -8.5,
        avgRms: 0.24,
        energyVariance: 0.036,
        spectralCentroidHz: 1890,
        speechRateWpm: 188,
        durationSec: 6.4,
      },
    },
    fire: {
      transcript:
        "There is a grease fire flaring up on the stove and thick smoke is filling the kitchen, what do I do right now?",
      acousticMetrics: {
        hasAudio: true,
        peakDb: -11.2,
        avgRms: 0.19,
        energyVariance: 0.025,
        spectralCentroidHz: 1640,
        speechRateWpm: 165,
        durationSec: 5.1,
      },
    },
    bleeding: {
      transcript:
        "Someone slipped on broken glass and has a deep cut on their forearm, there is a lot of blood and it won't stop bleeding!",
      acousticMetrics: {
        hasAudio: true,
        peakDb: -13.0,
        avgRms: 0.17,
        energyVariance: 0.031,
        spectralCentroidHz: 1520,
        speechRateWpm: 158,
        durationSec: 5.8,
      },
    },
    panic: {
      transcript:
        "I can't calm down, my heart is racing, I'm hyperventilating and feel dizzy like I'm having a panic attack.",
      acousticMetrics: {
        hasAudio: true,
        peakDb: -22.5,
        avgRms: 0.09,
        energyVariance: 0.034,
        spectralCentroidHz: 1320,
        speechRateWpm: 72,
        durationSec: 6.0,
      },
    },
    burn: {
      transcript:
        "I accidentally touched a hot baking tray and have a small minor burn on two fingers, the skin is red and stinging.",
      acousticMetrics: {
        hasAudio: true,
        peakDb: -26.0,
        avgRms: 0.06,
        energyVariance: 0.005,
        spectralCentroidHz: 820,
        speechRateWpm: 118,
        durationSec: 5.2,
      },
    },
  };

  // ---- Utilities ----
  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function formatDuration(ms) {
    const totalSec = Math.floor(ms / 1000);
    const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const secs = String(totalSec % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  }

  function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    const chunkSize = 0x8000;
    let binary = "";
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }

  // ---- Wispr Flow 16kHz Mono 16-bit PCM WAV Encoder ----
  function encodeFloat32To16BitWavBuffer(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // Byte rate
    view.setUint16(32, 2, true); // Block align
    view.setUint16(34, 16, true); // Bits per sample
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
      const s = clamp(samples[i], -1, 1);
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return buffer;
  }

  async function convertAudioBufferTo16kWavBase64(decodedBuffer) {
    const targetRate = 16000;
    const frameCount = Math.max(1, Math.ceil(decodedBuffer.duration * targetRate));
    const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OfflineCtx) return null;

    const offline = new OfflineCtx(1, frameCount, targetRate);
    const src = offline.createBufferSource();
    src.buffer = decodedBuffer;
    src.connect(offline.destination);
    src.start(0);

    const rendered = await offline.startRendering();
    const channelData = rendered.getChannelData(0);
    const wavBuf = encodeFloat32To16BitWavBuffer(channelData, targetRate);
    return arrayBufferToBase64(wavBuf);
  }

  async function blobTo16kWavBase64(blob) {
    try {
      const arrBuf = await blob.arrayBuffer();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      const ctx = new AudioCtx();
      const decoded = await ctx.decodeAudioData(arrBuf.slice(0));
      await ctx.close();
      return await convertAudioBufferTo16kWavBase64(decoded);
    } catch {
      return null;
    }
  }

  function drawIdleWaveform() {
    const { width, height } = el.waveformCanvas;
    canvasCtx.clearRect(0, 0, width, height);
    canvasCtx.fillStyle = "#09101a";
    canvasCtx.fillRect(0, 0, width, height);
    canvasCtx.strokeStyle = "#1e293b";
    canvasCtx.lineWidth = 1.5;
    canvasCtx.beginPath();
    canvasCtx.moveTo(0, height / 2);
    canvasCtx.lineTo(width, height / 2);
    canvasCtx.stroke();
  }

  function updateTelemetryDisplay(metrics) {
    if (!metrics || !metrics.hasAudio) {
      el.metricPeakDb.textContent = "— dB";
      el.metricCentroid.textContent = "— Hz";
      el.metricVariance.textContent = "—";
      el.metricWpm.textContent = "— WPM";
      el.barLoudness.style.width = "0%";
      el.barPitch.style.width = "0%";
      el.barTremor.style.width = "0%";
      el.barPace.style.width = "0%";
      return;
    }

    const peakDb = Number(metrics.peakDb ?? -45);
    const centroid = Number(metrics.spectralCentroidHz ?? 600);
    const variance = Number(metrics.energyVariance ?? 0);
    const wpm = Number(metrics.speechRateWpm ?? 0);

    el.metricPeakDb.textContent = `${peakDb.toFixed(1)} dB`;
    el.metricCentroid.textContent = `${Math.round(centroid)} Hz`;
    el.metricVariance.textContent = variance.toFixed(3);
    el.metricWpm.textContent = wpm > 0 ? `${Math.round(wpm)} WPM` : "— WPM";

    el.barLoudness.style.width = `${clamp(((peakDb + 50) / 45) * 100, 4, 100)}%`;
    el.barPitch.style.width = `${clamp(((centroid - 450) / 1800) * 100, 4, 100)}%`;
    el.barTremor.style.width = `${clamp((variance / 0.045) * 100, 4, 100)}%`;
    el.barPace.style.width = `${wpm > 0 ? clamp(((wpm - 50) / 160) * 100, 6, 100) : 0}%`;
  }

  function updateEngineBadge() {
    const wisprApiActive =
      state.engineSettings.useWisprFlow &&
      (Boolean(state.engineSettings.wisprApiKey) || state.serverWisprConfigured);
    const geminiActive =
      state.engineSettings.useGemini &&
      (Boolean(state.engineSettings.geminiApiKey) || state.serverGeminiConfigured);

    el.engineStatusDot.classList.toggle("gemini", geminiActive || wisprApiActive);
    if (wisprApiActive && geminiActive) {
      el.engineBadgeText.textContent = "Wispr API + Gemini AI";
    } else if (wisprApiActive) {
      el.engineBadgeText.textContent = "Wispr Flow API + Local AI";
    } else if (geminiActive) {
      el.engineBadgeText.textContent = `Gemini Audio (${state.engineSettings.geminiModel})`;
    } else {
      el.engineBadgeText.textContent = "Wispr Dictate + Local AI";
    }

    el.wisprStatusPill.textContent = wisprApiActive
      ? "Wispr Flow: 16kHz API Active"
      : "Wispr Flow: Dictation Ready";
  }

  // ---- Health & Neural Voice Ranking ----
  async function checkServerHealth() {
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) return;
      const data = await resp.json();
      state.serverGeminiConfigured = Boolean(data.geminiConfigured);
      state.serverWisprConfigured = Boolean(data.wisprConfigured);
      state.neuralTtsAvailable = Boolean(data.neuralTtsAvailable);
      state.neuralVoices = Array.isArray(data.neuralVoices) ? data.neuralVoices : [];
      if (data.defaultNeuralVoice) {
        state.defaultNeuralVoice = data.defaultNeuralVoice;
      }
      if (data.defaultModel) {
        state.engineSettings.geminiModel = data.defaultModel;
        el.geminiModelInput.value = data.defaultModel;
      }
      updateEngineBadge();
      populateVoices();
    } catch {
      // Ignore health check failure
    }
  }

  function scoreVoiceNaturalness(voice) {
    const name = (voice.name || "").toLowerCase();
    const lang = (voice.lang || "").toLowerCase();
    let score = 0;

    if (lang.startsWith("en")) score += 30;
    if (name.includes("online (natural)") || name.includes("neural")) score += 120;
    else if (name.includes("natural")) score += 95;
    if (name.includes("aria") || name.includes("jenny") || name.includes("sonia") || name.includes("guy")) score += 35;
    if (name.includes("google")) score += 75;
    if (name.includes("samantha") || name.includes("enhanced") || name.includes("premium") || name.includes("ava")) score += 65;
    if (!voice.localService) score += 20;
    if (name.includes("espeak") || name.includes("mobile")) score -= 20;
    return score;
  }

  function populateVoices() {
    const voices = "speechSynthesis" in window ? window.speechSynthesis.getVoices() : [];
    const ranked = voices
      .map((voice, idx) => ({ voice, idx, score: scoreVoiceNaturalness(voice) }))
      .sort((a, b) => b.score - a.score);

    state.tts.voices = voices;
    const prev = el.voiceSelect.value;
    el.voiceSelect.innerHTML = "";

    if (state.neuralTtsAvailable && state.neuralVoices.length) {
      state.neuralVoices.forEach((nv) => {
        const opt = document.createElement("option");
        opt.value = `neural:${nv.id}`;
        opt.textContent = `✨ AI Neural • ${nv.label}`;
        el.voiceSelect.appendChild(opt);
      });
    }

    ranked.forEach(({ voice, idx, score }) => {
      const opt = document.createElement("option");
      opt.value = `browser:${idx}`;
      const tag = score >= 120 ? "★ Neural" : score >= 75 ? "★ Natural" : "Browser";
      opt.textContent = `${tag} • ${voice.name} (${voice.lang})`;
      el.voiceSelect.appendChild(opt);
    });

    if (!el.voiceSelect.options.length) {
      el.speakPlayBtn.disabled = true;
      el.speakTestBtn.disabled = true;
      el.ttsStyleLabel.textContent = "Speech output unavailable.";
      return;
    }

    el.speakPlayBtn.disabled = false;
    el.speakTestBtn.disabled = false;

    const hasPrev = Array.from(el.voiceSelect.options).some((o) => o.value === prev);
    if (prev && hasPrev) {
      el.voiceSelect.value = prev;
    } else if (state.neuralTtsAvailable && state.defaultNeuralVoice) {
      el.voiceSelect.value = `neural:${state.defaultNeuralVoice}`;
    } else if (ranked.length) {
      el.voiceSelect.value = `browser:${ranked[0].idx}`;
    }
  }

  function playGentleCueChime() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      const now = ctx.currentTime;

      const playTone = (freq, startOffset, duration) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + startOffset);
        gain.gain.setValueAtTime(0.0001, now + startOffset);
        gain.gain.exponentialRampToValueAtTime(0.06, now + startOffset + 0.04);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + startOffset + duration);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + startOffset);
        osc.stop(now + startOffset + duration + 0.02);
      };

      playTone(523.25, 0, 0.16);
      playTone(659.25, 0.11, 0.22);
      setTimeout(() => ctx.close().catch(() => {}), 500);
    } catch {
      // Non-blocking cue
    }
  }

  // ---- Live Word-by-Word Signal Rendering ----
  function renderWordAnalysis(wordAnalysis, wordSummary) {
    el.wordTokensWrap.innerHTML = "";
    const items = wordAnalysis || [];
    if (!items.length) {
      el.wordSignalSummary.textContent = "0 words • waiting for speech";
      const emptyMsg = document.createElement("span");
      emptyMsg.className = "muted-text";
      emptyMsg.textContent = "Spoken words will highlight here in real time by urgency & emergency category.";
      el.wordTokensWrap.appendChild(emptyMsg);
      return;
    }

    const total = wordSummary?.totalWords ?? items.length;
    const triggers = wordSummary?.triggerCount ?? 0;
    el.wordSignalSummary.textContent = `${total} words • ${triggers} urgency/category cue${triggers === 1 ? "" : "s"}`;

    items.forEach((item) => {
      const chip = document.createElement("span");
      chip.className = "word-chip";
      chip.dataset.role = item.role || "neutral";
      chip.title = item.reason || "Context word";
      chip.textContent = item.word;
      el.wordTokensWrap.appendChild(chip);
    });
  }

  async function refreshLiveWordAnalysis(text) {
    const trimmed = (text || "").trim();
    if (!trimmed) {
      renderWordAnalysis([], { totalWords: 0, triggerCount: 0 });
      return;
    }
    try {
      const resp = await fetch("/api/analyze-words", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript: trimmed }),
      });
      if (!resp.ok) return;
      const data = await resp.json();
      renderWordAnalysis(data.wordAnalysis, data.wordSummary);
    } catch {
      // Ignore transient live word check error
    }
  }

  function scheduleWordAnalysis(text) {
    if (state.wordDebounceId) clearTimeout(state.wordDebounceId);
    state.wordDebounceId = setTimeout(() => {
      refreshLiveWordAnalysis(text);
    }, 140);
  }

  // ---- Spoken Control Voice Commands ----
  function handleVoiceControlCommand(text) {
    const clean = (text || "").toLowerCase().replace(/[^a-z\s]/g, "").trim();
    if (!clean) return false;

    if (clean === "stop speaking" || clean === "stop audio" || clean === "be quiet") {
      stopSpeaking();
      el.audioAttachHint.textContent = "Voice command executed: stopped AI voice.";
      return true;
    }
    if (clean === "pause" || clean === "pause audio" || clean === "pause speaking") {
      if (state.tts.speaking && !state.tts.paused) el.speakPauseBtn.click();
      return true;
    }
    if (clean === "resume" || clean === "resume audio" || clean === "continue") {
      if (state.tts.speaking && state.tts.paused) el.speakPauseBtn.click();
      return true;
    }
    if (clean === "repeat" || clean === "repeat solution" || clean === "say again") {
      if (state.lastResult) speakSolution(state.lastResult);
      return true;
    }
    if (clean === "clear" || clean === "reset") {
      el.clearInputBtn.click();
      return true;
    }
    return false;
  }

  // ---- Audio Recording + Real-Time Acoustic Analysis ----
  function computeVariance(values) {
    if (!values.length) return 0;
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const sqDiff = values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / values.length;
    return Math.sqrt(sqDiff);
  }

  function startAcousticLoop() {
    const analyser = state.analyser;
    const sampleRate = state.audioCtx.sampleRate;
    const timeData = new Float32Array(analyser.fftSize);
    const freqData = new Uint8Array(analyser.frequencyBinCount);
    const binHz = sampleRate / analyser.fftSize;

    const tick = () => {
      if (!state.isRecording) return;

      analyser.getFloatTimeDomainData(timeData);
      analyser.getByteFrequencyData(freqData);

      let sumSq = 0;
      let peak = 0;
      for (let i = 0; i < timeData.length; i++) {
        const v = timeData[i];
        sumSq += v * v;
        const av = Math.abs(v);
        if (av > peak) peak = av;
      }
      const rms = Math.sqrt(sumSq / timeData.length);
      const peakDb = peak > 1e-5 ? 20 * Math.log10(peak) : -60;
      if (peakDb > state.peakDbMax) state.peakDbMax = peakDb;
      state.rmsSamples.push(rms);

      if (rms > 0.025) {
        state.lastSpeechActivityMs = Date.now();
        if (Date.now() - state.recordStartMs > 300) {
          state.hasVoiceStarted = true;
        }
      }

      let weightedSum = 0;
      let magSum = 0;
      for (let i = 1; i < freqData.length; i++) {
        const mag = freqData[i];
        if (mag > 6) {
          weightedSum += i * binHz * mag;
          magSum += mag;
        }
      }
      const centroid = magSum > 0 ? weightedSum / magSum : 0;
      if (centroid > 100 && rms > 0.015) {
        state.centroidSamples.push(centroid);
      }

      // Draw live waveform
      const { width, height } = el.waveformCanvas;
      canvasCtx.fillStyle = "#09101a";
      canvasCtx.fillRect(0, 0, width, height);
      canvasCtx.lineWidth = 2;
      canvasCtx.strokeStyle = peakDb > -14 ? "#ef4444" : peakDb > -24 ? "#f59e0b" : "#38bdf8";
      canvasCtx.beginPath();

      const sliceWidth = width / timeData.length;
      let x = 0;
      for (let i = 0; i < timeData.length; i++) {
        const y = ((timeData[i] + 1) / 2) * height;
        if (i === 0) canvasCtx.moveTo(x, y);
        else canvasCtx.lineTo(x, y);
        x += sliceWidth;
      }
      canvasCtx.stroke();

      const elapsedSec = Math.max(0.5, (Date.now() - state.recordStartMs) / 1000);
      const words = el.transcriptInput.value.trim()
        ? el.transcriptInput.value.trim().split(/\s+/).length
        : 0;
      const liveWpm = words > 0 ? (words / elapsedSec) * 60 : 0;

      const avgRms = state.rmsSamples.reduce((a, b) => a + b, 0) / state.rmsSamples.length;
      const avgCentroid = state.centroidSamples.length
        ? state.centroidSamples.reduce((a, b) => a + b, 0) / state.centroidSamples.length
        : 700;
      const variance = computeVariance(state.rmsSamples.slice(-45));

      state.acousticMetrics = {
        hasAudio: true,
        peakDb: state.peakDbMax,
        avgRms,
        energyVariance: variance,
        spectralCentroidHz: avgCentroid,
        speechRateWpm: liveWpm,
        durationSec: elapsedSec,
      };
      updateTelemetryDisplay(state.acousticMetrics);

      // Auto-Respond on Voice Pause once speech is heard (even if browser STT is offline and server STT will decode WAV)
      const speechDetected = words >= 2 || state.hasVoiceStarted;
      if (
        el.autoRespondToggle.checked &&
        !state.silenceAutoTriggered &&
        speechDetected &&
        elapsedSec >= 2.0 &&
        Date.now() - state.lastSpeechActivityMs > 1750
      ) {
        state.silenceAutoTriggered = true;
        stopRecording();
        return;
      }

      state.rafId = requestAnimationFrame(tick);
    };

    state.rafId = requestAnimationFrame(tick);
  }

  function startSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      el.speechSupportNote.textContent =
        "Browser live STT unavailable — capturing 16kHz audio for local Windows/Wispr transcription.";
      return;
    }

    const rec = new SpeechRec();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = navigator.language || "en-US";

    state.finalTranscript = "";
    state.interimTranscript = "";

    let resolveEnd = null;
    state.recognitionEndedPromise = new Promise((resolve) => {
      resolveEnd = resolve;
    });

    rec.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const text = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          state.finalTranscript = `${state.finalTranscript} ${text}`.trim();
        } else {
          interim += text;
        }
      }
      state.interimTranscript = interim.trim();
      state.lastSpeechActivityMs = Date.now();
      state.hasVoiceStarted = true;
      const combined = `${state.finalTranscript} ${state.interimTranscript}`.trim();
      if (combined) {
        el.transcriptInput.value = combined;
        scheduleWordAnalysis(combined);
      }
    };

    rec.onerror = (event) => {
      if (event.error !== "aborted" && event.error !== "no-speech") {
        el.speechSupportNote.textContent =
          "Live browser STT offline — server will transcribe your recorded voice automatically.";
      }
    };

    rec.onend = () => {
      if (resolveEnd) resolveEnd();
    };

    try {
      rec.start();
      state.recognition = rec;
    } catch {
      state.recognition = null;
      if (resolveEnd) resolveEnd();
    }
  }

  async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      el.speechSupportNote.textContent =
        "Microphone capture is unavailable here — click Wispr Flow Dictate, upload audio, or type below.";
      return;
    }

    stopSpeaking();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });

      state.mediaStream = stream;
      state.audioChunks = [];
      state.rmsSamples = [];
      state.centroidSamples = [];
      state.peakDbMax = -60;
      state.audioBase64 = null;
      state.audioMimeType = null;
      state.wavBase64 = null;
      state.hasVoiceStarted = false;
      state.silenceAutoTriggered = false;
      state.lastSpeechActivityMs = Date.now();
      state.recognitionEndedPromise = null;
      el.transcriptInput.value = "";
      renderWordAnalysis([], { totalWords: 0, triggerCount: 0 });

      const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioContextCtor();
      const source = state.audioCtx.createMediaStreamSource(stream);
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 2048;
      source.connect(state.analyser);

      const preferredTypes = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
      const supportedType = preferredTypes.find(
        (t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)
      );
      state.mediaRecorder = supportedType
        ? new MediaRecorder(stream, { mimeType: supportedType })
        : new MediaRecorder(stream);

      state.mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
      };

      state.mediaRecorder.onstop = async () => {
        if (!state.audioChunks.length) return;
        const mimeType = state.mediaRecorder.mimeType || "audio/webm";
        const blob = new Blob(state.audioChunks, { type: mimeType });
        state.audioBlob = blob;
        state.audioMimeType = mimeType.split(";")[0];

        if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
        state.audioUrl = URL.createObjectURL(blob);
        el.recordedAudioPlayer.src = state.audioUrl;
        el.recordedAudioWrap.hidden = false;
        el.audioAttachHint.textContent = `Voice captured (${(blob.size / 1024).toFixed(1)} KB) — transcribing & analyzing every word...`;

        // Allow SpeechRecognition a short window to flush its final transcript
        if (state.recognitionEndedPromise) {
          await Promise.race([
            state.recognitionEndedPromise,
            new Promise((r) => setTimeout(r, 420)),
          ]);
        }

        const buf = await blob.arrayBuffer();
        state.audioBase64 = arrayBufferToBase64(buf);
        state.wavBase64 = await blobTo16kWavBase64(blob);

        const spokenNow = el.transcriptInput.value.trim();
        if (handleVoiceControlCommand(spokenNow)) return;
        await runAnalysis();
      };

      state.isRecording = true;
      state.recordStartMs = Date.now();
      state.mediaRecorder.start(250);

      el.recordBtn.classList.add("is-recording");
      el.recordBtn.setAttribute("aria-pressed", "true");
      el.recordBtnLabel.textContent = "Listening... (Tap to Stop)";
      el.micRingWrap.classList.add("is-recording");
      el.captureStatePill.textContent = "Listening...";
      el.captureStatePill.classList.add("pill--recording");

      el.timerDisplay.textContent = "00:00";
      state.timerId = setInterval(() => {
        el.timerDisplay.textContent = formatDuration(Date.now() - state.recordStartMs);
      }, 250);

      startSpeechRecognition();
      startAcousticLoop();
    } catch (err) {
      el.speechSupportNote.textContent = `Microphone permission denied or unavailable (${err.message}).`;
    }
  }

  function stopRecording() {
    if (!state.isRecording) return;
    state.isRecording = false;

    if (state.rafId) cancelAnimationFrame(state.rafId);
    if (state.timerId) clearInterval(state.timerId);

    if (state.recognition) {
      try {
        state.recognition.stop();
      } catch {
        // Ignore stop error
      }
      state.recognition = null;
    }

    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
    }

    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }

    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
    }

    el.recordBtn.classList.remove("is-recording");
    el.recordBtn.setAttribute("aria-pressed", "false");
    el.recordBtnLabel.textContent = "Start Voice Command";
    el.micRingWrap.classList.remove("is-recording");
    el.captureStatePill.textContent = "Captured";
    el.captureStatePill.classList.remove("pill--recording");
  }

  // ---- Uploaded Audio File Acoustic Analysis + 16kHz WAV ----
  async function handleAudioFileUpload(file) {
    if (!file) return;
    stopRecording();
    stopSpeaking();

    el.captureStatePill.textContent = "Decoding Audio...";
    const arrayBuffer = await file.arrayBuffer();
    state.audioBase64 = arrayBufferToBase64(arrayBuffer);
    state.audioMimeType = file.type || "audio/wav";
    state.wavBase64 = null;

    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = URL.createObjectURL(file);
    el.recordedAudioPlayer.src = state.audioUrl;
    el.recordedAudioWrap.hidden = false;

    try {
      const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioContextCtor();
      const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
      state.wavBase64 = await convertAudioBufferTo16kWavBase64(decoded);
      const channel = decoded.getChannelData(0);
      const durationSec = decoded.duration;

      const hop = Math.max(256, Math.floor(decoded.sampleRate * 0.04));
      const frameRms = [];
      let peak = 0;
      let totalZcr = 0;
      let voicedFrames = 0;

      for (let start = 0; start < channel.length; start += hop) {
        const end = Math.min(channel.length, start + hop);
        let sumSq = 0;
        let zcr = 0;
        for (let i = start; i < end; i++) {
          const s = channel[i];
          sumSq += s * s;
          const absS = Math.abs(s);
          if (absS > peak) peak = absS;
          if (i > start && (channel[i - 1] >= 0) !== (s >= 0)) zcr++;
        }
        const rms = Math.sqrt(sumSq / Math.max(1, end - start));
        frameRms.push(rms);
        if (rms > 0.02) {
          totalZcr += (zcr / Math.max(1, end - start)) * decoded.sampleRate * 0.5;
          voicedFrames++;
        }
      }

      const avgRms = frameRms.reduce((a, b) => a + b, 0) / Math.max(1, frameRms.length);
      const peakDb = peak > 1e-5 ? 20 * Math.log10(peak) : -55;
      const energyVariance = computeVariance(frameRms);
      const estCentroid = voicedFrames > 0 ? clamp(totalZcr / voicedFrames, 500, 2400) : 750;

      const words = el.transcriptInput.value.trim()
        ? el.transcriptInput.value.trim().split(/\s+/).length
        : 0;
      const speechRateWpm = words > 0 && durationSec > 0 ? (words / durationSec) * 60 : 120;

      state.acousticMetrics = {
        hasAudio: true,
        peakDb,
        avgRms,
        energyVariance,
        spectralCentroidHz: estCentroid,
        speechRateWpm,
        durationSec,
      };
      updateTelemetryDisplay(state.acousticMetrics);

      const { width, height } = el.waveformCanvas;
      canvasCtx.fillStyle = "#09101a";
      canvasCtx.fillRect(0, 0, width, height);
      canvasCtx.strokeStyle = "#38bdf8";
      canvasCtx.lineWidth = 1.5;
      canvasCtx.beginPath();
      const step = Math.max(1, Math.floor(channel.length / width));
      for (let x = 0; x < width; x++) {
        const sample = channel[x * step] || 0;
        const y = ((sample + 1) / 2) * height;
        if (x === 0) canvasCtx.moveTo(x, y);
        else canvasCtx.lineTo(x, y);
      }
      canvasCtx.stroke();

      await ctx.close();
      el.captureStatePill.textContent = "File Loaded";
      el.audioAttachHint.textContent = `Uploaded "${file.name}" (${durationSec.toFixed(1)}s) — ready for Wispr Flow & tone analysis.`;
    } catch {
      state.acousticMetrics = {
        hasAudio: true,
        peakDb: -22,
        avgRms: 0.1,
        energyVariance: 0.015,
        spectralCentroidHz: 1100,
        speechRateWpm: 125,
        durationSec: 4.0,
      };
      updateTelemetryDisplay(state.acousticMetrics);
      el.captureStatePill.textContent = "File Attached";
      el.audioAttachHint.textContent = `Attached "${file.name}". Type a transcript or configure Wispr Flow API key in Settings.`;
    }

    await runAnalysis();
  }

  // ---- Backend Triage API Call & Rendering ----
  async function runAnalysis() {
    const transcript = el.transcriptInput.value.trim();
    if (!transcript && !state.acousticMetrics.hasAudio && !state.audioBase64) {
      el.audioAttachHint.textContent = "Please speak a voice command, use Wispr Flow Dictate, or enter a description first.";
      el.transcriptInput.focus();
      return;
    }

    if (handleVoiceControlCommand(transcript)) return;

    el.analyzeBtn.disabled = true;
    el.analyzeBtn.textContent = "Analyzing Words & Tone...";
    el.resultEnginePill.textContent = "Analyzing...";

    try {
      const payload = {
        transcript,
        acousticMetrics: state.acousticMetrics,
        useWisprFlow: state.engineSettings.useWisprFlow,
        wisprApiKey: state.engineSettings.wisprApiKey || undefined,
        wavBase64: state.wavBase64 || undefined,
        useGemini: state.engineSettings.useGemini,
        geminiApiKey: state.engineSettings.geminiApiKey || undefined,
        geminiModel: state.engineSettings.geminiModel || undefined,
        audioBase64: state.audioBase64 || undefined,
        audioMimeType: state.audioMimeType || undefined,
      };

      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const result = await resp.json();
      if (!resp.ok) {
        throw new Error(result.error || "Analysis failed");
      }

      state.lastResult = result;
      renderResult(result);

      if (el.autoSpeakToggle.checked) {
        playGentleCueChime();
        speakSolution(result);
      }
    } catch (err) {
      el.resultEnginePill.textContent = "Error";
      el.audioAttachHint.textContent = `Could not complete triage: ${err.message}`;
    } finally {
      el.analyzeBtn.disabled = false;
      el.analyzeBtn.textContent = "Analyze & Respond Now";
    }
  }

  function renderResult(data) {
    el.emptyState.hidden = true;
    el.resultsWrap.hidden = false;

    const providerMap = {
      "wispr-flow-api": " • Wispr Flow API",
      "windows-local-stt": " • Local Voice STT",
    };
    const providerTag = providerMap[data.transcriptionProvider] || "";
    el.resultEnginePill.textContent = `${data.engine || "local"}${providerTag}`;

    if (data.transcript) {
      el.transcriptInput.value = data.transcript;
      el.audioAttachHint.textContent = `Captured command: "${data.transcript}"`;
    }
    renderWordAnalysis(data.wordAnalysis, data.wordSummary);

    el.urgencyBanner.setAttribute("data-level", data.urgencyLevel || "MODERATE");
    el.urgencyLevelTag.textContent = `${data.urgencyLevel || "MODERATE"} URGENCY`;
    el.categoryTitle.textContent = data.category?.title || "Emergency Assessment";
    el.callRecommendation.textContent = data.callRecommendation || "";
    el.urgencyScoreValue.textContent = String(data.urgencyScore ?? 0);

    const ac = data.acoustic || {};
    el.acousticScorePill.textContent = `Acoustic: ${ac.acousticScore ?? "—"}/100`;
    el.semanticScorePill.textContent = `Content: ${data.semanticScore ?? "—"}/100`;

    el.toneLabel.textContent = ac.toneLabel || "Neutral";
    el.toneSummary.textContent = ac.toneSummary || "";

    el.toneCueList.innerHTML = "";
    (ac.cues || []).forEach((cue) => {
      const li = document.createElement("li");
      li.textContent = cue;
      el.toneCueList.appendChild(li);
    });

    el.urgencyBadgeTitle.textContent = data.urgencyBadge || "";
    el.toneOpeningText.textContent = data.toneAdaptiveOpening || "";

    el.emergencyNumbersWrap.innerHTML = "";
    (data.emergencyNumbers || []).forEach((num) => {
      const a = document.createElement("a");
      a.className = "num-chip";
      a.href = `tel:${num}`;
      a.textContent = `Call ${num}`;
      el.emergencyNumbersWrap.appendChild(a);
    });

    const tts = data.audioOutput?.tts || {};
    const selectedVoiceOpt = el.voiceSelect.options[el.voiceSelect.selectedIndex];
    const voiceTitle = selectedVoiceOpt ? selectedVoiceOpt.textContent.split("•").pop().trim() : "Natural Voice";
    el.ttsStyleLabel.textContent = `${tts.style || "Natural"} • ${voiceTitle}`;

    el.stepsList.innerHTML = "";
    (data.steps || []).forEach((stepText, idx) => {
      const li = document.createElement("li");
      li.dataset.stepIndex = String(idx);
      const badge = document.createElement("span");
      badge.className = "step-num";
      badge.textContent = String(idx + 1);
      const span = document.createElement("span");
      span.textContent = stepText;
      li.appendChild(badge);
      li.appendChild(span);
      el.stepsList.appendChild(li);
    });

    el.stepProgressLabel.textContent = `${(data.steps || []).length} steps ready`;

    el.doNotDoList.innerHTML = "";
    const warnings = data.doNotDo || [];
    el.warningsBox.hidden = warnings.length === 0;
    warnings.forEach((w) => {
      const li = document.createElement("li");
      li.textContent = w;
      el.doNotDoList.appendChild(li);
    });

    const notes = [data.disclaimer, data.wisprNote, data.fallbackReason].filter(Boolean);
    el.disclaimerText.textContent = notes.join(" • ");
  }

  // ---- Improved Natural AI Voice Sequencer ----
  function highlightStep(stepIndex) {
    const items = el.stepsList.querySelectorAll("li");
    items.forEach((item, idx) => {
      item.classList.toggle("is-spoken-active", idx === stepIndex);
    });
  }

  function setSpeakingUi(isSpeaking, isPaused = false) {
    state.tts.speaking = isSpeaking;
    state.tts.paused = isPaused;
    el.speakingBadge.classList.toggle("is-speaking", isSpeaking && !isPaused);
    el.speakPauseBtn.disabled = !isSpeaking;
    el.speakStopBtn.disabled = !isSpeaking;
    el.speakPauseBtn.textContent = isPaused ? "Resume" : "Pause";
    el.speakPlayBtn.textContent = isSpeaking ? "Replay" : "Play AI Voice";
  }

  function stopSpeaking() {
    state.tts.runId += 1;
    if (state.tts.pauseTimerId) {
      clearTimeout(state.tts.pauseTimerId);
      state.tts.pauseTimerId = null;
    }
    if (state.tts.activeAudioEl) {
      state.tts.activeAudioEl.pause();
      state.tts.activeAudioEl.src = "";
      state.tts.activeAudioEl = null;
    }
    if (state.tts.activeAudioUrl) {
      URL.revokeObjectURL(state.tts.activeAudioUrl);
      state.tts.activeAudioUrl = null;
    }
    state.tts.prefetchMap.clear();
    state.tts.queue = [];
    state.tts.queueIdx = 0;
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    highlightStep(-1);
    setSpeakingUi(false, false);
    if (state.lastResult) {
      el.stepProgressLabel.textContent = `${(state.lastResult.steps || []).length} steps ready`;
    }
  }

  async function fetchNeuralTtsBlob(text, neuralVoiceId, rate) {
    const resp = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, voice: neuralVoiceId, rate }),
    });
    if (!resp.ok) throw new Error("Neural TTS request failed");
    return await resp.blob();
  }

  function prefetchNeuralSegment(idx, neuralVoiceId, rate, runId) {
    if (idx >= state.tts.queue.length || state.tts.prefetchMap.has(idx)) return;
    const item = state.tts.queue[idx];
    const p = fetchNeuralTtsBlob(item.text, neuralVoiceId, rate).catch(() => null);
    state.tts.prefetchMap.set(idx, p);
    p.then(() => {
      if (state.tts.runId !== runId) state.tts.prefetchMap.delete(idx);
    });
  }

  function speakSegmentWithBrowserTts(item, ttsParams, browserVoiceIdx, runId) {
    if (!("speechSynthesis" in window)) {
      stopSpeaking();
      return;
    }
    const utterance = new SpeechSynthesisUtterance(item.text);
    const speedMultiplier = Number(el.voiceSpeedSelect.value || 1.0);
    utterance.rate = clamp(Number(ttsParams.rate || 1.0) * speedMultiplier, 0.78, 1.25);
    utterance.pitch = clamp(Number(ttsParams.pitch || 1.01), 0.85, 1.15);

    if (browserVoiceIdx !== null && state.tts.voices[browserVoiceIdx]) {
      utterance.voice = state.tts.voices[browserVoiceIdx];
    }

    utterance.onend = () => {
      if (!state.tts.speaking || state.tts.runId !== runId) return;
      state.tts.queueIdx += 1;
      const pauseMs = Number(item.pauseMs ?? 200);
      state.tts.pauseTimerId = setTimeout(() => {
        speakNextSegment(ttsParams);
      }, pauseMs);
    };
    utterance.onerror = () => {
      if (state.tts.runId === runId) stopSpeaking();
    };
    window.speechSynthesis.speak(utterance);
  }

  async function speakNextSegment(ttsParams) {
    const runId = state.tts.runId;
    if (!state.tts.speaking || state.tts.queueIdx >= state.tts.queue.length) {
      stopSpeaking();
      return;
    }

    const idx = state.tts.queueIdx;
    const item = state.tts.queue[idx];
    highlightStep(item.stepIndex);
    if (item.stepIndex >= 0 && state.lastResult?.steps) {
      el.stepProgressLabel.textContent = `AI Voice speaking step ${item.stepIndex + 1} of ${state.lastResult.steps.length}`;
    } else {
      el.stepProgressLabel.textContent = item.label || "AI Voice speaking...";
    }

    const selected = el.voiceSelect.value || "";
    const speedMultiplier = Number(el.voiceSpeedSelect.value || 1.0);
    const effectiveRate = clamp(Number(ttsParams.rate || 1.0) * speedMultiplier, 0.78, 1.25);

    if (selected.startsWith("neural:")) {
      const neuralVoiceId = selected.slice("neural:".length);
      try {
        prefetchNeuralSegment(idx + 1, neuralVoiceId, effectiveRate, runId);
        let blobPromise = state.tts.prefetchMap.get(idx);
        if (!blobPromise) {
          blobPromise = fetchNeuralTtsBlob(item.text, neuralVoiceId, effectiveRate);
        }
        const blob = await blobPromise;
        state.tts.prefetchMap.delete(idx);

        if (!state.tts.speaking || state.tts.runId !== runId) return;
        if (!blob) throw new Error("Empty neural audio");

        if (state.tts.activeAudioUrl) {
          URL.revokeObjectURL(state.tts.activeAudioUrl);
        }
        const url = URL.createObjectURL(blob);
        state.tts.activeAudioUrl = url;
        const audio = new Audio(url);
        state.tts.activeAudioEl = audio;

        audio.onended = () => {
          if (!state.tts.speaking || state.tts.runId !== runId) return;
          state.tts.queueIdx += 1;
          const pauseMs = Number(item.pauseMs ?? 180);
          state.tts.pauseTimerId = setTimeout(() => {
            speakNextSegment(ttsParams);
          }, pauseMs);
        };
        audio.onerror = () => {
          if (state.tts.runId === runId) {
            speakSegmentWithBrowserTts(item, ttsParams, 0, runId);
          }
        };
        await audio.play();
        return;
      } catch {
        if (!state.tts.speaking || state.tts.runId !== runId) return;
      }
    }

    const browserIdx = selected.startsWith("browser:") ? Number(selected.slice("browser:".length)) : 0;
    speakSegmentWithBrowserTts(item, ttsParams, browserIdx, runId);
  }

  function speakSolution(result) {
    if (!result) return;
    stopSpeaking();

    const segments = result.audioOutput?.segments;
    if (Array.isArray(segments) && segments.length) {
      state.tts.queue = segments.map((seg, i) => ({
        text: seg.text,
        stepIndex: typeof seg.stepIndex === "number" ? seg.stepIndex : -1,
        pauseMs: seg.pauseMs ?? 180,
        label: i === 0 ? "AI Voice responding..." : "Safety reminder...",
      }));
    } else {
      state.tts.queue = [
        {
          text: result.audioOutput?.script || result.summary || "",
          stepIndex: -1,
          pauseMs: 180,
          label: "AI Voice speaking...",
        },
      ];
    }

    state.tts.queueIdx = 0;
    setSpeakingUi(true, false);
    speakNextSegment(result.audioOutput?.tts || {});
  }

  function previewSelectedVoice() {
    stopSpeaking();
    playGentleCueChime();
    state.tts.queue = [
      {
        text: "Hi, I'm your PulseVoice assistant. Take a slow breath — I'm listening and ready to guide you clearly.",
        stepIndex: -1,
        pauseMs: 0,
        label: "Previewing AI Voice...",
      },
    ];
    state.tts.queueIdx = 0;
    setSpeakingUi(true, false);
    speakNextSegment({ rate: 1.0, pitch: 1.01 });
  }

  // ---- Event Listeners ----
  el.recordBtn.addEventListener("click", () => {
    if (state.isRecording) stopRecording();
    else startRecording();
  });

  el.wisprDictateBtn.addEventListener("click", () => {
    stopRecording();
    stopSpeaking();
    state.wisprArmed = true;
    el.wisprDictateBtn.classList.add("is-armed");
    el.transcriptInput.focus();
    el.captureStatePill.textContent = "Wispr Flow Ready";
    el.audioAttachHint.textContent =
      "Cursor is inside the box — activate your Wispr Flow dictation hotkey now. Auto-analysis will start as soon as dictation finishes.";
  });

  el.transcriptInput.addEventListener("input", () => {
    const val = el.transcriptInput.value;
    scheduleWordAnalysis(val);

    // If Wispr Flow desktop or typing inserts words while not mic-recording, auto-respond after pause
    if (!state.isRecording && el.autoRespondToggle.checked) {
      if (state.dictateAutoAnalyzeId) clearTimeout(state.dictateAutoAnalyzeId);
      const wordCount = val.trim() ? val.trim().split(/\s+/).length : 0;
      if (wordCount >= 2) {
        state.dictateAutoAnalyzeId = setTimeout(() => {
          state.wisprArmed = false;
          el.wisprDictateBtn.classList.remove("is-armed");
          runAnalysis();
        }, 1100);
      }
    }
  });

  el.audioFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleAudioFileUpload(file);
  });

  el.clearInputBtn.addEventListener("click", () => {
    stopRecording();
    stopSpeaking();
    if (state.dictateAutoAnalyzeId) clearTimeout(state.dictateAutoAnalyzeId);
    state.wisprArmed = false;
    el.wisprDictateBtn.classList.remove("is-armed");
    el.transcriptInput.value = "";
    state.audioBase64 = null;
    state.audioMimeType = null;
    state.wavBase64 = null;
    state.acousticMetrics = { hasAudio: false };
    el.recordedAudioWrap.hidden = true;
    el.captureStatePill.textContent = "Ready";
    el.timerDisplay.textContent = "00:00";
    el.audioAttachHint.textContent =
      'Voice commands supported: speak emergency OR say "repeat", "pause", "stop speaking", "clear".';
    renderWordAnalysis([], { totalWords: 0, triggerCount: 0 });
    updateTelemetryDisplay({ hasAudio: false });
    drawIdleWaveform();
  });

  el.analyzeBtn.addEventListener("click", () => {
    if (state.dictateAutoAnalyzeId) clearTimeout(state.dictateAutoAnalyzeId);
    if (state.isRecording) stopRecording();
    else runAnalysis();
  });

  document.querySelectorAll(".chip-btn[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-scenario");
      const scenario = SCENARIOS[key];
      if (!scenario) return;

      stopRecording();
      stopSpeaking();
      if (state.dictateAutoAnalyzeId) clearTimeout(state.dictateAutoAnalyzeId);
      state.audioBase64 = null;
      state.audioMimeType = null;
      state.wavBase64 = null;
      el.recordedAudioWrap.hidden = true;

      el.transcriptInput.value = scenario.transcript;
      state.acousticMetrics = { ...scenario.acousticMetrics };
      updateTelemetryDisplay(state.acousticMetrics);
      el.captureStatePill.textContent = "Scenario Loaded";
      el.audioAttachHint.textContent = "Loaded simulated vocal telemetry + transcript for quick testing.";
      runAnalysis();
    });
  });

  el.speakTestBtn.addEventListener("click", previewSelectedVoice);
  el.speakPlayBtn.addEventListener("click", () => {
    if (state.lastResult) speakSolution(state.lastResult);
  });

  el.speakPauseBtn.addEventListener("click", () => {
    if (!state.tts.speaking) return;
    if (state.tts.activeAudioEl) {
      if (state.tts.paused) {
        state.tts.activeAudioEl.play().catch(() => {});
        setSpeakingUi(true, false);
      } else {
        state.tts.activeAudioEl.pause();
        setSpeakingUi(true, true);
      }
      return;
    }
    if (!("speechSynthesis" in window)) return;
    if (state.tts.paused) {
      window.speechSynthesis.resume();
      setSpeakingUi(true, false);
    } else {
      window.speechSynthesis.pause();
      setSpeakingUi(true, true);
    }
  });

  el.speakStopBtn.addEventListener("click", stopSpeaking);

  el.engineSettingsBtn.addEventListener("click", () => {
    el.useWisprToggle.checked = state.engineSettings.useWisprFlow;
    el.wisprKeyInput.value = state.engineSettings.wisprApiKey;
    el.useGeminiToggle.checked = state.engineSettings.useGemini;
    el.geminiKeyInput.value = state.engineSettings.geminiApiKey;
    el.geminiModelInput.value = state.engineSettings.geminiModel;
    el.settingsDialog.showModal();
  });

  el.closeSettingsBtn.addEventListener("click", () => el.settingsDialog.close());

  el.saveSettingsBtn.addEventListener("click", () => {
    state.engineSettings.useWisprFlow = el.useWisprToggle.checked;
    state.engineSettings.wisprApiKey = el.wisprKeyInput.value.trim();
    state.engineSettings.useGemini = el.useGeminiToggle.checked;
    state.engineSettings.geminiApiKey = el.geminiKeyInput.value.trim();
    state.engineSettings.geminiModel = el.geminiModelInput.value.trim() || "gemini-2.5-flash";
    updateEngineBadge();
    el.settingsDialog.close();
  });

  // ---- Init ----
  drawIdleWaveform();
  updateTelemetryDisplay({ hasAudio: false });
  populateVoices();
  if ("speechSynthesis" in window) {
    window.speechSynthesis.onvoiceschanged = populateVoices;
  }
  checkServerHealth();
})();
