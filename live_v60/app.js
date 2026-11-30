const $ = (id) => document.getElementById(id);
const canvas = $('waveform');
const ctx = canvas.getContext('2d');
const melCanvas = $('melSpectrum');
const melCtx = melCanvas.getContext('2d', { alpha: false });
const CHUNK_SECONDS = 0.5;
const REQUEST_TIMEOUT_MS = 4000;
const CAPTURE_VERSION = 'pool-v3';
const MEL_FFT_SIZE = 2048;
const MEL_HOP_SIZE = 1024;
const MEL_BANDS = 64;
const MEL_HISTORY_SECONDS = 3;
const MEL_FMIN = 50;
const MEL_FMAX = 7500;
const MAX_REPLAY_BYTES = 512 * 1024 * 1024;
const V6_CHECKPOINT = '747c9c22d38d69f8220111c15241a21d391b733fcc6c9cf5e5d37e8b5ac0090c';
const PROVISIONAL_THRESHOLD = 0.289;
function isSelectedModel(m) {
  return m?.status === 'ready' && m.application_id === 'local-drone-detector'
    && m.protocol_version === 2 && m.model_id === 'CNN_V6.0' && m.model_version === '6.0'
    && m.stage === 'FULL' && m.variant === 'D4'
    && m.run_id === 'cnn_v60_run_20261130T082246Z'
    && m.checkpoint_sha256 === V6_CHECKPOINT && m.parameter_count > 0
    && m.score_kind === 'raw_logit' && m.policy_id === 'v6-clip-validation-candidate-v1'
    && m.threshold_selected === true
    && m.frontend_threshold_status === 'CLIP_VALIDATION_THRESHOLD'
    && m.smoothing_windows === 0
    && m.window_samples === 7936 && m.cadence_seconds === 0.496
    && m.validation_eligible === false && m.experimental_activation === true && m.test_access === false;
}
function updateModelUI(m) {
  state.selectedModel = m;
  const threshold = Number(m.frontend_candidate_threshold).toFixed(3);
  $('systemText').textContent = 'CNN V6.0 D4 · EXPERIMENTAL CANDIDATE';
  $('activeModelName').textContent = 'CNN V6.0 · D4';
  $('activeModelDetails').textContent = `Run ${m.run_id} · ${Number(m.parameter_count).toLocaleString()} parameters · threshold ${threshold} raw logit · experimental`;
  $('modelEvidenceActive').textContent = 'V6.0 D4 · CLIP-SELECTED THRESHOLD';
  $('modelEvidenceStatus').textContent = `Threshold ${threshold} raw logit was selected on clip-level validation predictions. Live window behavior and false-alarm performance are not established; treat threshold crossings as candidates, not confirmed detections.`;
  $('thresholdValue').textContent = `${threshold} raw logit · clip-selected candidate`;
  $('cadenceValue').textContent = `${m.cadence_seconds} sec · per-window decision`;
}
const state = {
  active: false, epoch: 0, stream: null, context: null, source: null,
  sourceMode: 'microphone', audioElement: null, replayUrl: null,
  sourceMode: 'microphone', audioElement: null, replayUrl: null,
  processor: null, samples: new Float32Array(0), sampleRate: 0,
  requestBusy: false, controller: null, sessionId: null, ownerToken: null, nextSequence: 0,
  expectedSourceFrame: null, gapPending: false, lastAudioBlockAt: 0, captureWatchdog: null,
  points: new Float32Array(240), pointMin: new Float32Array(240), pointMax: new Float32Array(240),
  pointAt: 239, waveBucketSamples: 0, waveBucketMin: Infinity, waveBucketMax: -Infinity,
  capturedAudio: null, mel: null,
  revision: 0, captureBlocks: 0, captureDrops: 0, resets: 0, completedRequests: 0, lastDrawAt: 0,
  recentResets: [],
  recording: null, savingRecording: false, recordingStartPromise: null,
  recordingFinishPromise: null, stopping: false,
  trace: [], captureSettings: null, sessionStartedAt: 0, selectedModel: null,
  samplesSourceFrame: null, ambientLogActive: false, ambientLogWindows: 0,
  speakLabels: true, lastSpokenLabel: null,
};
if (!('speechSynthesis' in window) || typeof window.SpeechSynthesisUtterance !== 'function') {
  state.speakLabels = false;
  $('speakLabels').checked = false;
  $('speakLabels').disabled = true;
}

function speakResult(label, { force = false } = {}) {
  if (!state.speakLabels || !('speechSynthesis' in window)
      || typeof window.SpeechSynthesisUtterance !== 'function'
      || !['Drone candidate', 'No drone pattern', 'No drone detected'].includes(label)) return;
  if (!force && state.lastSpokenLabel === label) return;
  const utterance = new SpeechSynthesisUtterance(label);
  utterance.lang = 'en-US';
  utterance.rate = 1;
  utterance.pitch = 1;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
  state.lastSpokenLabel = label;
}

function drawWave() {
  const box = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(box.width * dpr) || canvas.height !== Math.round(box.height * dpr)) {
    canvas.width = Math.round(box.width * dpr); canvas.height = Math.round(box.height * dpr);
  }
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h); ctx.strokeStyle = '#cbd5da'; ctx.lineWidth = Math.max(1, dpr);
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  ctx.strokeStyle = state.active ? '#3f63d4' : '#7d8c95'; ctx.lineWidth = 1.9 * dpr;
  ctx.beginPath();
  if (state.capturedAudio?.length) {
    const samples = state.capturedAudio, bins = state.points.length;
    for (let i = 0; i < bins; i++) {
      const start = Math.floor(i * samples.length / bins);
      const end = Math.max(start + 1, Math.floor((i + 1) * samples.length / bins));
      let low = 1, high = -1;
      for (let j = start; j < end; j++) {
        low = Math.min(low, samples[j]); high = Math.max(high, samples[j]);
      }
      const x = i / (bins - 1) * w;
      ctx.moveTo(x, h / 2 - high * h * 0.42);
      ctx.lineTo(x, h / 2 - low * h * 0.42);
    }
  } else {
    for (let i = 0; i < state.points.length; i++) {
      const index = (state.pointAt + 1 + i) % state.points.length;
      const x = i / (state.points.length - 1) * w;
      ctx.moveTo(x, h / 2 - state.pointMax[index] * h * 0.86);
      ctx.lineTo(x, h / 2 - state.pointMin[index] * h * 0.86);
    }
  }
  ctx.stroke();
}
function showCapturedAudio(audio = null) {
  state.capturedAudio = audio;
  const captured = Boolean(audio?.length);
  $('waveformMode').textContent = captured ? 'CAPTURED CLIP · 10 SEC' : '10 SEC HISTORY';
  $('waveform').setAttribute('aria-label', captured
    ? 'Full 10-second captured microphone audio waveform' : 'Live microphone capture waveform');
  $('levelReadout').textContent = captured ? '10.0 sec' : '— dB';
  drawWave();
}
function hzToHtkMel(hz) { return 2595 * Math.log10(1 + hz / 700); }
function htkMelToHz(mel) { return 700 * (10 ** (mel / 2595) - 1); }
function createMelState(sampleRate) {
  const halfBins = MEL_FFT_SIZE / 2 + 1;
  const highHz = Math.min(MEL_FMAX, sampleRate * 0.49);
  const lowMel = hzToHtkMel(MEL_FMIN), highMel = hzToHtkMel(highHz);
  const edges = Array.from({ length: MEL_BANDS + 2 }, (_, i) =>
    htkMelToHz(lowMel + (highMel - lowMel) * i / (MEL_BANDS + 1)));
  const weights = new Float32Array(MEL_BANDS * halfBins);
  for (let band = 0; band < MEL_BANDS; band++) {
    const left = edges[band], center = edges[band + 1], right = edges[band + 2];
    for (let bin = 0; bin < halfBins; bin++) {
      const hz = bin * sampleRate / MEL_FFT_SIZE;
      const triangle = hz < center ? (hz - left) / (center - left) : (right - hz) / (right - center);
      if (triangle > 0) weights[band * halfBins + bin] = triangle * 2 / (right - left);
    }
  }
  return {
    sampleRate, halfBins, weights, hann: Float32Array.from({ length: MEL_FFT_SIZE }, (_, i) =>
      0.5 - 0.5 * Math.cos(2 * Math.PI * i / (MEL_FFT_SIZE - 1))),
    frame: new Float32Array(MEL_FFT_SIZE), writeAt: 0, samplesSeen: 0, sinceFrame: 0,
    real: new Float32Array(MEL_FFT_SIZE), imag: new Float32Array(MEL_FFT_SIZE),
    powers: new Float64Array(MEL_BANDS), historyFrames: Math.ceil(sampleRate * MEL_HISTORY_SECONDS / MEL_HOP_SIZE),
    history: new Float32Array(Math.ceil(sampleRate * MEL_HISTORY_SECONDS / MEL_HOP_SIZE) * MEL_BANDS),
    historyAt: 0, historyCount: 0,
  };
}
function melFrame(mel) {
  const { frame, writeAt, hann, real, imag } = mel;
  for (let i = 0; i < MEL_FFT_SIZE; i++) {
    real[i] = frame[(writeAt + i) % MEL_FFT_SIZE] * hann[i]; imag[i] = 0;
  }
  for (let i = 1, j = 0; i < MEL_FFT_SIZE; i++) {
    let bit = MEL_FFT_SIZE >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }
  for (let size = 2; size <= MEL_FFT_SIZE; size <<= 1) {
    const half = size >> 1, angle = -2 * Math.PI / size;
    for (let start = 0; start < MEL_FFT_SIZE; start += size) {
      for (let offset = 0; offset < half; offset++) {
        const wr = Math.cos(angle * offset), wi = Math.sin(angle * offset);
        const even = start + offset, odd = even + half;
        const tr = real[odd] * wr - imag[odd] * wi;
        const ti = real[odd] * wi + imag[odd] * wr;
        real[odd] = real[even] - tr; imag[odd] = imag[even] - ti;
        real[even] += tr; imag[even] += ti;
      }
    }
  }
  let peakDb = -Infinity;
  for (let band = 0; band < MEL_BANDS; band++) {
    let power = 0, offset = band * mel.halfBins;
    for (let bin = 0; bin < mel.halfBins; bin++) {
      const magnitude = real[bin] * real[bin] + imag[bin] * imag[bin];
      power += mel.weights[offset + bin] * magnitude;
    }
    mel.powers[band] = power;
    peakDb = Math.max(peakDb, 10 * Math.log10(Math.max(power, 1e-12)));
  }
  const historyOffset = mel.historyAt * MEL_BANDS;
  for (let band = 0; band < MEL_BANDS; band++) {
    const db = 10 * Math.log10(Math.max(mel.powers[band], 1e-12));
    mel.history[historyOffset + band] = peakDb < -90 ? 0 : Math.max(0, Math.min(1, (db - peakDb + 48) / 48));
  }
  mel.historyAt = (mel.historyAt + 1) % mel.historyFrames;
  mel.historyCount = Math.min(mel.historyCount + 1, mel.historyFrames);
}
function drawMelSpectrum() {
  const mel = state.mel;
  if (!mel) return;
  if (melCanvas.width !== mel.historyFrames || melCanvas.height !== MEL_BANDS) {
    melCanvas.width = mel.historyFrames; melCanvas.height = MEL_BANDS;
  }
  const image = melCtx.createImageData(mel.historyFrames, MEL_BANDS);
  const firstEmpty = mel.historyFrames - mel.historyCount;
  for (let x = firstEmpty; x < mel.historyFrames; x++) {
    const sourceFrame = (mel.historyAt - mel.historyCount + x - firstEmpty + mel.historyFrames) % mel.historyFrames;
    for (let band = 0; band < MEL_BANDS; band++) {
      const intensity = mel.history[sourceFrame * MEL_BANDS + band];
      const row = MEL_BANDS - 1 - band, pixel = (row * mel.historyFrames + x) * 4;
      image.data[pixel] = Math.round(232 - 176 * intensity);
      image.data[pixel + 1] = Math.round(239 - 153 * intensity);
      image.data[pixel + 2] = Math.round(243 - 63 * intensity);
      image.data[pixel + 3] = 255;
    }
  }
  melCtx.putImageData(image, 0, 0);
  drawMelGrid();
}
function drawMelGrid() {
  melCtx.save();
  melCtx.strokeStyle = 'rgba(70, 96, 112, 0.12)'; melCtx.lineWidth = 0.5;
  melCtx.beginPath();
  for (let x = 0.5; x < melCanvas.width; x += melCanvas.width / 5) {
    melCtx.moveTo(x, 0); melCtx.lineTo(x, melCanvas.height);
  }
  for (let y = 0.5; y < melCanvas.height; y += melCanvas.height / 4) {
    melCtx.moveTo(0, y); melCtx.lineTo(melCanvas.width, y);
  }
  melCtx.stroke(); melCtx.restore();
}
function resetMelSpectrum() {
  state.mel = null;
  melCanvas.width = 240; melCanvas.height = MEL_BANDS;
  melCtx.fillStyle = '#e8eff3'; melCtx.fillRect(0, 0, melCanvas.width, melCanvas.height);
  drawMelGrid();
  $('melStatus').textContent = '50–7,500 Hz';
  melCanvas.setAttribute('aria-label', 'Live microphone Mel spectrogram; relative energy across 64 bands over the last 3 seconds. Visualization only, separate from detector input.');
}
function processMelAudio(block) {
  if (!state.mel || state.mel.sampleRate !== state.sampleRate) {
    state.mel = createMelState(state.sampleRate);
    $('melStatus').textContent = '50–7,500 Hz';
  }
  const mel = state.mel;
  let updated = false;
  for (let i = 0; i < block.length; i++) {
    mel.frame[mel.writeAt] = block[i];
    mel.writeAt = (mel.writeAt + 1) % MEL_FFT_SIZE;
    mel.samplesSeen++;
    mel.sinceFrame++;
    if (mel.samplesSeen >= MEL_FFT_SIZE && mel.sinceFrame >= MEL_HOP_SIZE) {
      mel.sinceFrame = 0; melFrame(mel); updated = true;
    }
  }
  if (updated) drawMelSpectrum();
}
function setMessage(text, error = false) {
  $('message').textContent = text;
  if (error) $('message').dataset.error = 'true'; else delete $('message').dataset.error;
}
function showError(title, note) {
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  state.lastSpokenLabel = null;
  $('result').dataset.state = 'error'; $('resultOverline').textContent = 'INPUT NEEDS ATTENTION';
  $('resultText').textContent = title; $('resultNote').textContent = note;
}
function render(data, requestMs) {
  $('latency').textContent = `LAST READ · ${Math.round(requestMs)} ms`;
  if (data.recovered) {
    $('result').dataset.state = 'idle'; $('resultOverline').textContent = 'AUDIO RESET';
    $('resultText').textContent = 'No drone detected';
    $('resultNote').textContent = 'A capture gap reset the audio window. Waiting for fresh audio before a new decision.';
  }
  if (data.status === 'standby') {
    $('result').dataset.state = data.reason === 'quiet' ? 'idle' : 'clear';
    $('resultOverline').textContent = data.reason === 'quiet' ? 'NO SCORE · QUIET INPUT' : 'NO SCORE AVAILABLE';
    $('resultText').textContent = data.reason === 'quiet' ? 'Quiet input' : 'No current decision';
    $('resultNote').textContent = data.reason === 'quiet'
      ? `Input ${Number(data.window_rms_dbfs).toFixed(1)} dBFS · below the ${Number(data.quiet_gate_dbfs).toFixed(0)} dBFS quiet gate. CNN not scored.`
      : 'No score is available for this audio window.';
    $('scoreValue').textContent = '—';
  } else if (data.status === 'score_only') {
    const score = Number(data.raw_score);
    $('scoreValue').textContent = score.toFixed(3);
    const threshold = Number(state.selectedModel?.frontend_candidate_threshold ?? PROVISIONAL_THRESHOLD);
    const drone = score >= threshold;
    $('result').dataset.state = drone ? 'drone' : 'clear';
    $('resultOverline').textContent = drone ? 'PROVISIONAL DRONE PATTERN' : 'PROVISIONAL NO-DRONE PATTERN';
    $('resultText').textContent = drone ? 'Drone candidate' : 'No drone pattern';
    const probability = Number.isFinite(Number(data.probability)) ? `${(Number(data.probability) * 100).toFixed(1)}% probability · ` : '';
    $('resultNote').textContent = `${probability}raw logit ${score.toFixed(3)} · threshold ${threshold.toFixed(3)} · per-window candidate · provisional`;
  } else if (data.status === 'warming_up' || data.status === 'buffering') {
    $('result').dataset.state = 'idle'; $('resultOverline').textContent = 'LISTENING · NO DECISION YET';
    $('resultText').textContent = 'Listening…';
    $('resultNote').textContent = data.status === 'buffering'
      ? 'Building a fresh audio window. The label updates when its score is ready.'
      : 'Fresh audio is needed before the next decision.';
    $('scoreValue').textContent = Number.isFinite(data.raw_score) ? Number(data.raw_score).toFixed(3) : '—';
  } else if (data.status === 'scored') {
    $('result').dataset.state = data.drone ? 'drone' : 'clear';
    $('resultOverline').textContent = data.drone ? 'PROVISIONAL DRONE PATTERN' : 'PROVISIONAL NO-DRONE PATTERN';
    $('resultText').textContent = data.drone ? 'Drone candidate' : 'No drone pattern';
    $('resultNote').textContent = `${(Number(data.probability) * 100).toFixed(1)}% probability · raw logit ${Number(data.score).toFixed(3)} · threshold ${Number(data.threshold).toFixed(3)} · per-window candidate · provisional`;
    $('scoreValue').textContent = Number(data.score).toFixed(3);
  }
  speakResult($('resultText').textContent);
}
async function stop({ preserveMessage = false } = {}) {
  if (state.stopping) return;
  state.stopping = true;
  updateRecordButton();
  if (state.recordingStartPromise) await state.recordingStartPromise;
  if (state.recording) await stopRecording('Recording saved because monitoring stopped.');
  else if (state.recordingFinishPromise) await state.recordingFinishPromise;
  const sessionId = state.sessionId, ownerToken = state.ownerToken;
  const hadAmbientLog = state.ambientLogActive;
  state.ambientLogActive = false;
  state.epoch++; state.active = false; state.sessionId = null;
  if (state.mel?.historyCount) {
    $('melStatus').textContent = '50–7,500 Hz';
    melCanvas.setAttribute('aria-label', 'Paused live microphone Mel spectrogram; relative energy across 64 bands over up to the last 3 seconds. Visualization only, separate from detector input.');
  }
  state.expectedSourceFrame = null; state.samplesSourceFrame = null; state.gapPending = false;
  state.ownerToken = null;
  if (sessionId && ownerToken) fetch('/api/session/stop', { method: 'POST', keepalive: true,
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sessionId, owner_token: ownerToken }) }).catch(() => {});
  state.controller?.abort(); state.controller = null; state.requestBusy = false;
  clearTimeout(state.captureWatchdog); state.captureWatchdog = null;
  if (state.processor?.port) {
    state.processor.port.postMessage({ type: 'stop' });
    state.processor.port.onmessage = null;
  }
  state.processor?.disconnect(); state.processor = null;
  state.source?.disconnect(); state.source = null;
  state.stream?.getTracks().forEach((track) => track.stop()); state.stream = null;
  state.audioElement?.pause();
  if (state.audioElement) { state.audioElement.removeAttribute('src'); state.audioElement.load(); }
  state.audioElement = null;
  if (state.replayUrl) URL.revokeObjectURL(state.replayUrl);
  state.replayUrl = null;
  if (state.context) state.context.close(); state.context = null; state.samples = new Float32Array(0);
  const wasReplay = state.sourceMode === 'file';
  state.sourceMode = 'microphone';
  $('micDot').classList.remove('on'); $('micLabel').textContent = 'MICROPHONE OFF';
  $('latency').textContent = 'MONITOR PAUSED'; $('sampleRate').textContent = '— Hz';
  $('waveformMode').textContent = wasReplay ? 'WAV REPLAY · PAUSED' : '10 SEC HISTORY';
  $('waveform').setAttribute('aria-label', wasReplay ? 'Waveform from paused local WAV replay' : 'Live microphone capture waveform');
  $('startButton').disabled = false; $('startButton').querySelector('span:last-child').textContent = 'Start monitoring';
  $('stopButton').disabled = true;
  updateRecordButton();
  updateAmbientControls();
  $('ambientNoDroneConfirm').checked = false;
  if (hadAmbientLog) $('ambientLogStatus').textContent = `Ambient score log closed locally with the monitor session · ${state.ambientLogWindows.toLocaleString()} window records.`;
  if (!preserveMessage) setMessage(wasReplay
    ? 'WAV replay stopped. Scores already produced remain available in the session trace.'
    : 'Audio is processed locally. Optional microphone recordings stay on this computer.');
  state.stopping = false;
  updateReplayControls();
  updateRecordButton();
  drawWave();
}
function resetCapture(reason) {
  if (state.recording) {
    void stopRecording('Recording saved up to an audio gap. Restart recording after capture is stable.');
  }
  state.revision++; state.resets++;
  state.recentResets.push(performance.now());
  if (state.recentResets.length > 8) state.recentResets.shift();
  state.samples = new Float32Array(0);
  state.samplesSourceFrame = null;
  state.expectedSourceFrame = null;
  state.gapPending = true;
  $('result').dataset.state = 'clear'; $('resultOverline').textContent = 'PROVISIONAL NO-DRONE STATUS';
  $('resultText').textContent = 'No drone detected';
  $('resultNote').textContent = `${reason} Waiting for fresh audio before the next decision.`;
}
function checkCaptureHealth(epoch) {
  if (!state.active || epoch !== state.epoch) return;
  if (state.recentResets.length === 8 && performance.now() - state.recentResets[0] < 10000) {
    stop({ preserveMessage: true });
    showError('Audio stream is unstable', 'Repeated audio gaps prevented a decision. Check the input and start a fresh session.');
    setMessage('Input stopped after repeated gaps. No reliable decision is available.', true);
    return;
  }
  if (performance.now() - state.lastAudioBlockAt > 2500) {
    const replaying = state.sourceMode === 'file';
    stop({ preserveMessage: true });
    showError(replaying ? 'WAV replay stopped' : 'Microphone stream stopped', replaying
      ? 'No fresh audio blocks are arriving. Choose the WAV again and retry.'
      : 'No fresh audio blocks are arriving. Check the selected input and press Start monitoring again.');
    setMessage(replaying ? 'WAV replay stopped before completion.' : 'Microphone capture stopped and was reset.', true);
    return;
  }
  state.captureWatchdog = setTimeout(() => checkCaptureHealth(epoch), 1000);
}
async function releaseClaim(sessionId, ownerToken) {
  if (!sessionId || !ownerToken) return;
  try {
    await fetch('/api/session/stop', { method: 'POST', keepalive: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, owner_token: ownerToken }) });
  } catch (_) { /* The service also expires abandoned ownership. */ }
}
function updateRecordButton() {
  const durationInput = $('recordDurationMinutes');
  const minutes = Number(durationInput.value);
  const validDuration = Number.isInteger(minutes) && minutes >= 1 && minutes <= 480;
  durationInput.disabled = !state.active || Boolean(state.recording || state.savingRecording || state.stopping);
  $('recordButton').disabled = !state.active || state.sourceMode !== 'microphone' || state.savingRecording || state.stopping
    || (!state.recording && !validDuration);
  $('recordButton').textContent = state.recording ? 'Stop & save'
    : state.savingRecording ? 'Preparing recording…'
      : `Record for ${validDuration ? minutes : 10} min`;
  $('recordButton').setAttribute?.('aria-pressed', String(Boolean(state.recording)));
}
function updateReplayControls() {
  const input = $('replayFile'), button = $('replayButton');
  if (!input || !button) return;
  const replaying = state.active && state.sourceMode === 'file';
  input.disabled = state.active || state.stopping;
  button.disabled = state.stopping || (!replaying && (!input.files?.[0] || state.active));
  button.textContent = replaying ? 'Stop replay' : state.sourceMode === 'file' && state.active ? 'Replaying WAV…' : 'Replay WAV';
}
async function finishReplay(epoch) {
  clearTimeout(state.captureWatchdog);
  while (state.active && epoch === state.epoch) {
    if (!state.requestBusy && state.samples.length) await sendAudio({ flush: true });
    if (!state.requestBusy && !state.samples.length) break;
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
  if (!state.active || epoch !== state.epoch) return;
  await stop({ preserveMessage: true });
  $('resultOverline').textContent = 'WAV REPLAY COMPLETE';
  $('resultNote').textContent = 'Replay finished. Download the session trace to inspect the provisional window scores.';
  $('latency').textContent = 'REPLAY COMPLETE';
  $('replayProgress').value = 1;
  $('replayStatus').textContent = 'Replay complete. The selected file stayed on this computer; scores are available in the session trace.';
  setMessage('WAV replay complete. No audio file was uploaded or saved by replay.');
}
function formatRecordingTime(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainder = total % 60;
  return [hours, minutes, remainder].map((part) => String(part).padStart(2, '0')).join(':');
}
async function beginLongRecording() {
  const durationMinutes = Number($('recordDurationMinutes').value);
  if (!Number.isInteger(durationMinutes) || durationMinutes < 1 || durationMinutes > 480) {
    $('recordDurationMinutes').setCustomValidity('Enter a duration from 1 to 480 minutes.');
    $('recordDurationMinutes').reportValidity();
    return;
  }

  state.savingRecording = true;
  $('recordingStatus').textContent = 'Checking local storage and preparing the recording…';
  updateRecordButton();
  showCapturedAudio();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch('/api/diagnostic-recording/start', {
      method: 'POST', signal: controller.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample_rate: state.sampleRate,
        duration_seconds: durationMinutes * 60,
        session_id: state.sessionId,
        owner_token: state.ownerToken,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Recording could not be started.');
    state.recording = {
      id: result.recording_id,
      filename: result.filename,
      sampleRate: state.sampleRate,
      sessionId: state.sessionId,
      ownerToken: state.ownerToken,
      targetFrames: state.sampleRate * durationMinutes * 60,
      capturedFrames: 0,
      buffer: new Float32Array(state.sampleRate * 60),
      bufferAt: 0,
      sequence: 0,
      queuedFrames: 0,
      uploadedFrames: 0,
      uploadQueue: Promise.resolve(),
      uploadError: null,
      lastStatusSecond: -1,
    };
    $('recordingStatus').textContent = `Recording 00:00:00 of ${formatRecordingTime(durationMinutes * 60)} · audio is being saved locally.`;
  } catch (error) {
    $('recordingStatus').textContent = `Recording could not start: ${error.message || 'local service unavailable'}. Check the monitor and free disk space.`;
  } finally {
    clearTimeout(timeout);
    state.savingRecording = false;
    updateRecordButton();
  }
}
async function toggleRecording() {
  if (state.recording) {
    await stopRecording('Recording stopped and saved.');
    return;
  }
  if (!state.active || state.savingRecording || state.recordingStartPromise || state.stopping) return;
  state.recordingStartPromise = beginLongRecording();
  try {
    await state.recordingStartPromise;
  } finally {
    state.recordingStartPromise = null;
    updateRecordButton();
  }
}
function enqueueRecordingChunk(recording, samples) {
  if (!samples.length || recording.uploadError) return;
  const sequence = recording.sequence++;
  recording.queuedFrames += samples.length;
  if (recording.queuedFrames > recording.sampleRate * 180) {
    recording.uploadError = 'Local saving fell more than 3 minutes behind capture.';
    return;
  }
  recording.uploadQueue = recording.uploadQueue.then(async () => {
    if (recording.uploadError) return;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 60000);
    try {
      const response = await fetch('/api/diagnostic-recording/chunk', {
        method: 'POST', signal: controller.signal,
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Sample-Rate': String(recording.sampleRate),
          'X-Session-ID': recording.sessionId,
          'X-Session-Token': recording.ownerToken,
          'X-Recording-ID': recording.id,
          'X-Chunk-Sequence': String(sequence),
        },
        body: samples.buffer,
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'A recording chunk could not be saved.');
      recording.uploadedFrames += samples.length;
    } catch (error) {
      recording.uploadError = error.message || 'The local recording connection was interrupted.';
    } finally {
      clearTimeout(timeout);
      recording.queuedFrames -= samples.length;
    }
  });
}
function flushRecordingBuffer(recording) {
  if (!recording.bufferAt) return;
  const samples = recording.buffer.slice(0, recording.bufferAt);
  recording.bufferAt = 0;
  enqueueRecordingChunk(recording, samples);
}
async function finishLongRecording(recording, note) {
  state.savingRecording = true;
  $('recordingStatus').textContent = 'Finishing and saving the local WAV…';
  updateRecordButton();
  try {
    flushRecordingBuffer(recording);
    await recording.uploadQueue;
    const response = await fetch('/api/diagnostic-recording/finish', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        recording_id: recording.id,
        session_id: recording.sessionId,
        owner_token: recording.ownerToken,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Recording could not be finalized.');
    const savedNote = recording.uploadError
      ? `Saved partial audio · ${recording.uploadError}`
      : note;
    $('recordingStatus').textContent = `${savedNote} ${result.filename} · ${formatRecordingTime(result.duration_seconds)} saved on this computer.`;
  } catch (error) {
    $('recordingStatus').textContent = `Save could not be confirmed: ${error.message || 'local service unavailable'}. Any uploaded audio remains as a partial WAV in the local recordings folder.`;
  } finally {
    state.savingRecording = false;
    updateRecordButton();
  }
}
function stopRecording(note = 'Recording stopped and saved.') {
  if (state.recordingFinishPromise) return state.recordingFinishPromise;
  const recording = state.recording;
  if (!recording) return Promise.resolve();
  state.recording = null;
  state.recordingFinishPromise = finishLongRecording(recording, note).finally(() => {
    state.recordingFinishPromise = null;
    updateRecordButton();
  });
  updateRecordButton();
  return state.recordingFinishPromise;
}
function collectRecording(block) {
  const recording = state.recording;
  if (!recording) return;
  if (recording.uploadError) {
    void stopRecording(`Recording stopped early. ${recording.uploadError}`);
    return;
  }

  let sourceAt = 0;
  while (sourceAt < block.length && recording.capturedFrames < recording.targetFrames) {
    const count = Math.min(
      block.length - sourceAt,
      recording.buffer.length - recording.bufferAt,
      recording.targetFrames - recording.capturedFrames,
    );
    recording.buffer.set(block.subarray(sourceAt, sourceAt + count), recording.bufferAt);
    recording.bufferAt += count;
    recording.capturedFrames += count;
    sourceAt += count;
    if (recording.bufferAt === recording.buffer.length) flushRecordingBuffer(recording);
  }

  const elapsed = Math.floor(recording.capturedFrames / recording.sampleRate);
  if (elapsed !== recording.lastStatusSecond) {
    recording.lastStatusSecond = elapsed;
    $('recordingStatus').textContent = `Recording ${formatRecordingTime(elapsed)} of ${formatRecordingTime(recording.targetFrames / recording.sampleRate)} · saving locally as it runs.`;
  }
  if (recording.capturedFrames >= recording.targetFrames) {
    void stopRecording('Recording duration reached.');
  }
}
function appendAudio(block, sourceFrame) {
  collectRecording(block);
  processMelAudio(block);
  const waveformBucketSamples = Math.max(1, Math.floor(state.sampleRate * 10 / state.points.length));
  for (let i = 0; i < block.length; i++) {
    const sample = block[i];
    state.waveBucketMin = Math.min(state.waveBucketMin, sample);
    state.waveBucketMax = Math.max(state.waveBucketMax, sample);
    state.waveBucketSamples++;
    if (state.waveBucketSamples >= waveformBucketSamples) {
      state.pointAt = (state.pointAt + 1) % state.points.length;
      state.pointMin[state.pointAt] = state.waveBucketMin;
      state.pointMax[state.pointAt] = state.waveBucketMax;
      state.points[state.pointAt] = sample;
      state.waveBucketSamples = 0;
      state.waveBucketMin = Infinity;
      state.waveBucketMax = -Infinity;
    }
  }
  let merged;
  if (state.samples.length + block.length > Math.ceil(state.sampleRate * 1.1)) {
    resetCapture('Audio fell behind inference. Discarding stale samples and warming up again.');
    merged = block.slice();
  } else {
    merged = new Float32Array(state.samples.length + block.length);
    merged.set(state.samples); merged.set(block, state.samples.length);
  }
  if (state.samplesSourceFrame === null) state.samplesSourceFrame = sourceFrame;
  state.samples = merged;
  let peak = 0;
  for (const sample of block) peak = Math.max(peak, Math.abs(sample));
  if (!state.capturedAudio) $('levelReadout').textContent = `${(20 * Math.log10(Math.max(peak, 1e-7))).toFixed(0)} dB`;
  if (!state.capturedAudio && performance.now() - state.lastDrawAt >= 80) {
    state.lastDrawAt = performance.now(); drawWave();
  }
  if (!state.requestBusy && state.samples.length >= Math.round(state.sampleRate * CHUNK_SECONDS)) sendAudio();
}
async function sendAudio({ flush = false } = {}) {
  if (!state.active || state.requestBusy) return;
  const epoch = state.epoch, revision = state.revision, chunkSize = Math.round(state.sampleRate * CHUNK_SECONDS);
  if (state.samples.length < chunkSize && !(flush && state.samples.length)) return;
  const count = Math.min(state.samples.length, chunkSize);
  const chunk = state.samples.slice(0, count), sourceFrame = state.samplesSourceFrame;
  state.samples = state.samples.slice(count);
  if (state.samplesSourceFrame !== null) state.samplesSourceFrame += count;
  if (state.gapPending) { state.nextSequence++; state.gapPending = false; }
  const sequence = state.nextSequence++, controller = new AbortController();
  state.controller = controller; state.requestBusy = true;
  const timeout = setTimeout(() => controller.abort(new Error('Detector request timed out.')), REQUEST_TIMEOUT_MS);
  try {
    const started = performance.now();
    const response = await fetch('/api/audio', { method: 'POST', signal: controller.signal, cache: 'no-store',
      headers: { 'Content-Type': 'application/octet-stream', 'X-Sample-Rate': String(state.sampleRate),
        'X-Session-ID': state.sessionId, 'X-Session-Token': state.ownerToken,
        'X-Chunk-Sequence': String(sequence), 'X-Capture-Drops': String(state.captureDrops),
        ...(sourceFrame === null ? {} : { 'X-Source-Frame': String(sourceFrame) }) }, body: chunk.buffer });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Detector returned ${response.status}`);
    if (data.score_log_error && state.ambientLogActive) {
      state.ambientLogActive = false;
      $('ambientLogStatus').textContent = data.score_log_error;
      updateAmbientControls();
    }
    const completedAt = performance.now();
    const windows = data.window_trace || [data];
    if (!state.ambientLogActive) windows.forEach((result, index) => state.trace.push({
      elapsed_seconds: Number(((completedAt - state.sessionStartedAt) / 1000).toFixed(3)),
      sequence, window_in_chunk: index, source_sample_rate: state.sampleRate,
      chunk_seconds: CHUNK_SECONDS,
      request_ms: Number((completedAt - started).toFixed(1)),
      status: result.status, reason: result.reason || null,
      window_rms_dbfs: result.window_rms_dbfs ?? null,
      raw_logit: result.raw_score ?? null, threshold: result.threshold ?? null,
      raw_vote: result.raw_vote ?? null, votes: result.votes ?? [],
      votes_required: result.votes_required ?? 0, drone: result.drone ?? null,
      generation: result.generation ?? data.generation ?? null,
      recovered: Boolean(result.recovered || data.recovered),
      recovery_reasons: result.recovery_reasons || data.recovery_reasons || [],
      dropped_frames: state.captureDrops,
    }));
    if (state.ambientLogActive) state.ambientLogWindows += windows.filter(
      (result) => Number.isFinite(result.window_rms_dbfs)).length;
    if (windows.length && !state.ambientLogActive) $('traceButton').disabled = false;
    if (epoch === state.epoch && state.active) {
      state.completedRequests++;
      if (revision === state.revision) render(data, performance.now() - started);
    }
  } catch (error) {
    if (epoch === state.epoch && state.active) {
      resetCapture(error.name === 'AbortError' ? 'Inference timed out. Waiting for a fresh audio window.' : 'Connection lost. Restart the local detector and try again.');
      showError('Connection interrupted', error.message || 'Restart the local detector and try again.');
      setMessage('The local model did not respond. Capture has been reset.', true);
    }
  } finally {
    clearTimeout(timeout);
    if (epoch === state.epoch) {
      state.requestBusy = false; state.controller = null;
      if (state.active && state.samples.length >= Math.round(state.sampleRate * CHUNK_SECONDS)) sendAudio();
    }
  }
}
async function start(mode = 'microphone') {
  const isReplay = mode === 'file';
  const file = isReplay ? $('replayFile').files?.[0] : null;
  if (isReplay && (!file || !file.name.toLowerCase().endsWith('.wav') || file.size > MAX_REPLAY_BYTES)) {
    $('replayStatus').textContent = 'Choose a WAV file smaller than 512 MiB, then replay it.';
    return;
  }
  resetMelSpectrum();
  $('startButton').disabled = true; $('replayButton').disabled = true;
  setMessage(isReplay ? 'Opening the selected WAV locally…' : 'Requesting microphone access…'); const epoch = ++state.epoch;
  let device = null;
  try {
    const health = await fetch('/api/health', { cache: 'no-store' });
    if (epoch !== state.epoch) return;
    if (!health.ok) throw new Error('The local CNN service is not ready. Relaunch with start_detector.bat.');
    const model = await health.json();
    if (!isSelectedModel(model)) throw new Error('The running detector does not match the verified local CNN package. Relaunch with start_detector.bat.');
    updateModelUI(model);
    if (isReplay) {
      state.replayUrl = URL.createObjectURL(file);
      state.audioElement = new Audio();
      state.audioElement.preload = 'metadata';
      state.audioElement.src = state.replayUrl;
      await new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(new Error('The WAV could not be opened. Check that it is a supported PCM or float WAV.')), 12000);
        state.audioElement.addEventListener('loadedmetadata', () => { clearTimeout(timeout); resolve(); }, { once: true });
        state.audioElement.addEventListener('error', () => { clearTimeout(timeout); reject(new Error('The browser could not read this WAV format. Try a standard PCM WAV.')); }, { once: true });
        state.audioElement.load();
      });
    } else {
      device = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false }, video: false });
      if (epoch !== state.epoch) { device.getTracks().forEach((track) => track.stop()); return; }
      state.stream = device;
    }
    state.sourceMode = mode;
    state.trace = [];
    state.sessionStartedAt = performance.now();
    state.captureSettings = isReplay
      ? { input_type: 'local_wav_replay', file_name: file.name, file_size_bytes: file.size,
        duration_seconds: Number.isFinite(state.audioElement.duration) ? state.audioElement.duration : null }
      : device.getAudioTracks()[0]?.getSettings?.() || {};
    $('traceButton').disabled = true;
    const sessionId = crypto.randomUUID();
    state.sessionId = sessionId; state.nextSequence = 0;
    state.expectedSourceFrame = null; state.gapPending = false;
    state.samplesSourceFrame = null;
    state.recentResets = [];
    const claim = await fetch('/api/session/start', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }) });
    const claimData = await claim.json();
    if (epoch !== state.epoch) {
      await releaseClaim(sessionId, claimData.owner_token);
      device?.getTracks().forEach((track) => track.stop());
      return;
    }
    if (!claim.ok) throw new Error(claimData.error || 'Another monitor tab owns the microphone session.');
    state.ownerToken = claimData.owner_token;
    state.context = new AudioContext(); await state.context.resume();
    if (epoch !== state.epoch) return;
    if (state.context.state !== 'running') throw new Error('The audio engine did not start. Press Start monitoring again.');
    await state.context.audioWorklet.addModule(`/live/audio-capture-worklet.js?v=${CAPTURE_VERSION}`);
    if (epoch !== state.epoch) return;
    if (!isReplay) {
      const track = device.getAudioTracks()[0];
      if (!track || track.readyState !== 'live') throw new Error('No active microphone input is available. Check the selected device and try again.');
      track.addEventListener('ended', () => {
        if (epoch !== state.epoch || !state.active) return;
        stop({ preserveMessage: true });
        showError('Microphone disconnected', 'Reconnect or re-enable the input, then start monitoring again.');
        setMessage('Microphone input ended. No more audio is being analyzed.', true);
      }, { once: true });
    }
    state.context.addEventListener('statechange', () => {
      if (epoch !== state.epoch || !state.active || state.context?.state === 'running') return;
      stop({ preserveMessage: true });
      showError('Audio capture paused', 'The browser audio engine was interrupted. Start monitoring again to rebuild a fresh window.');
      setMessage('Audio capture was interrupted and has been reset.', true);
    });
    state.sampleRate = state.context.sampleRate;
    state.source = isReplay
      ? state.context.createMediaElementSource(state.audioElement)
      : state.context.createMediaStreamSource(device);
    state.processor = new AudioWorkletNode(state.context, 'mono-capture', {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      channelCount: 1, channelCountMode: 'explicit',
    });
    const processor = state.processor;
    processor.port.onmessage = (event) => {
      const block = event.data;
      if (block?.type !== 'audio-block') return;
      const samples = block.samples instanceof Float32Array ? block.samples : new Float32Array(block.samples);
      const recycle = () => processor.port.postMessage({ type: 'recycle', buffer: samples.buffer }, [samples.buffer]);
      if (!state.active || epoch !== state.epoch) { recycle(); return; }
      state.lastAudioBlockAt = performance.now();
      state.captureBlocks++;
      const ageSeconds = state.context.currentTime - (block.sourceFrame + samples.length) / state.sampleRate;
      if (ageSeconds > 0.5) {
        const staleEndFrame = block.sourceFrame + samples.length;
        const lostFrames = state.expectedSourceFrame === null
          ? (block.droppedFrames || 0) + samples.length
          : Math.max(block.droppedFrames || 0, staleEndFrame - state.expectedSourceFrame);
        state.captureDrops += lostFrames;
        state.expectedSourceFrame = staleEndFrame;
        if (!state.gapPending) resetCapture('Discarding delayed audio. Waiting for fresh microphone input.');
        recycle(); return;
      }
      if (block.droppedFrames > 0 || (state.expectedSourceFrame !== null && block.sourceFrame !== state.expectedSourceFrame)) {
        state.captureDrops += block.droppedFrames || Math.max(0, block.sourceFrame - state.expectedSourceFrame);
        resetCapture('The mic stream skipped audio. Rebuilding a fresh raw-score window needs about 0.5 sec of uninterrupted input. If this keeps repeating, check the mic and keep this tab active.');
      }
      state.expectedSourceFrame = block.sourceFrame + samples.length;
      try { appendAudio(samples, block.sourceFrame); } finally { recycle(); }
    };
    state.processor.addEventListener?.('processorerror', () => {
      if (epoch !== state.epoch || !state.active) return;
      stop({ preserveMessage: true });
      showError('Microphone processing stopped', 'The browser audio worklet failed. Press Start monitoring to create a fresh capture session.');
      setMessage('Browser microphone processing stopped and was reset.', true);
    }, { once: true });
    state.source.connect(state.processor); state.processor.connect(state.context.destination); state.active = true;
    updateRecordButton();
    updateAmbientControls();
    state.lastAudioBlockAt = performance.now();
    state.captureWatchdog = setTimeout(() => checkCaptureHealth(epoch), 2500);
    $('micDot').classList.add('on'); $('micLabel').textContent = isReplay ? 'LOCAL WAV REPLAY' : 'MICROPHONE LIVE'; $('latency').textContent = 'BUILDING FIRST DECISION';
    $('sampleRate').textContent = `${state.sampleRate.toLocaleString()} Hz`;
    $('waveformMode').textContent = isReplay ? 'WAV REPLAY · LIVE HISTORY' : '10 SEC HISTORY';
    $('waveform').setAttribute('aria-label', isReplay ? 'Waveform from local WAV replay' : 'Live microphone capture waveform');
    $('result').dataset.state = 'clear';
    $('resultOverline').textContent = 'LISTENING · NO DECISION YET'; $('resultText').textContent = 'Listening…';
    $('resultNote').textContent = 'Preparing the first 0.496-second window. The label updates with each provisional score.';
    $('startButton').querySelector('span:last-child').textContent = 'Monitoring'; $('stopButton').disabled = false;
    if (isReplay) {
      $('replayProgress').value = 0;
      $('replayTime').textContent = `${formatRecordingTime(0)} / ${formatRecordingTime(state.audioElement.duration)}`;
      state.audioElement.addEventListener('timeupdate', () => {
        if (!state.active || state.sourceMode !== 'file') return;
        const duration = Number.isFinite(state.audioElement?.duration) ? state.audioElement.duration : 0;
        const current = state.audioElement?.currentTime || 0;
        $('replayProgress').value = duration ? Math.min(1, current / duration) : 0;
        $('replayTime').textContent = `${formatRecordingTime(current)} / ${formatRecordingTime(duration)}`;
      });
      state.audioElement.addEventListener('ended', () => finishReplay(epoch), { once: true });
      $('replayStatus').textContent = `Replaying ${file.name} locally at normal speed. Keep this tab open until replay finishes.`;
      setMessage('WAV audio is sent to this computer’s local detector. No audio leaves this computer or is saved again.');
      await state.audioElement.play();
    } else {
      setMessage('Listening continuously. Optional microphone recordings are saved only on this computer.');
    }
    updateReplayControls();
  } catch (error) {
    if (epoch === state.epoch) {
      await stop({ preserveMessage: true });
      const title = isReplay ? 'WAV replay unavailable' : 'Microphone unavailable';
      showError(title, error.message || (isReplay ? 'Choose a supported local WAV file and try again.' : 'Check microphone permissions and try again.'));
      setMessage(error.message || (isReplay ? 'The selected WAV could not be replayed.' : 'Microphone access is required.'), true);
      if (isReplay) $('replayStatus').textContent = `${title}: ${error.message || 'Select a supported WAV and retry.'}`;
    }
  }
}
fetch('/api/health', { cache: 'no-store' }).then((r) => r.ok ? r.json() : Promise.reject()).then((m) => {
  if (isSelectedModel(m)) {
    updateModelUI(m);
  } else throw new Error('CNN selection mismatch');
}).catch(() => {
  $('systemText').textContent = 'MODEL SERVICE UNAVAILABLE';
  showError('Model service unavailable', 'Start the local V6.0 monitor with start_detector.bat, then refresh this page.');
  setMessage('Relaunch the V6.0 local monitor to load the selected model.', true);
});
window.addEventListener('resize', drawWave);
window.addEventListener('pagehide', () => stop({ preserveMessage: true }));
$('startButton').addEventListener('click', start);
$('replayFile').addEventListener('change', () => {
  const file = $('replayFile').files?.[0];
  $('replayStatus').textContent = !file
    ? 'Choose a WAV to replay it through the selected local CNN at normal speed. Replay scores are exploratory, not independent evaluation.'
    : file.size > MAX_REPLAY_BYTES
      ? 'This file exceeds the 512 MiB replay limit. Choose a smaller WAV.'
      : `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MiB · audio stays on this computer.`;
  updateReplayControls();
});
$('replayButton').addEventListener('click', () => {
  if (state.active && state.sourceMode === 'file') {
    void stop();
    $('replayStatus').textContent = 'WAV replay stopped. Download the session trace to inspect scores already produced.';
    return;
  }
  void start('file');
});
$('stopButton').addEventListener('click', () => { stop(); $('result').dataset.state = 'idle'; $('resultOverline').textContent = 'MONITOR STOPPED'; $('resultText').textContent = 'No active decision'; $('resultNote').textContent = 'Monitoring stopped. Start monitoring to analyze nearby sound.'; $('latency').textContent = 'WAITING FOR AUDIO'; });
$('speakLabels').addEventListener('change', () => {
  state.speakLabels = $('speakLabels').checked;
  if (!state.speakLabels) {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    state.lastSpokenLabel = null;
    return;
  }
  speakResult($('resultText').textContent, { force: true });
});
$('recordButton').addEventListener('click', toggleRecording);
$('recordDurationMinutes').addEventListener('input', () => {
  $('recordDurationMinutes').setCustomValidity('');
  updateRecordButton();
});
window.addEventListener('beforeunload', (event) => {
  if (!state.recording) return;
  event.preventDefault();
  event.returnValue = '';
});

function updateAmbientControls() {
  const available = state.active && state.sourceMode === 'microphone';
  const logging = available && state.ambientLogActive;
  $('ambientLogButton').disabled = !available || logging || !$('ambientNoDroneConfirm').checked;
  $('stopAmbientLogButton').disabled = !logging;
  $('ambientNoDroneConfirm').disabled = !state.active || logging;
}
async function toggleAmbientLog() {
  if (!state.active || !state.sessionId || !state.ownerToken) return;
  if (state.ambientLogActive) {
    $('stopAmbientLogButton').disabled = true;
    try {
      const response = await fetch('/api/score-log/stop', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: state.sessionId, owner_token: state.ownerToken }) });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Could not stop the local score log.');
      state.ambientLogActive = false;
      $('ambientLogStatus').textContent = result.status === 'saved'
        ? `Saved ${result.window_records.toLocaleString()} score records locally · ${result.filename}. No audio was saved.`
        : 'No active ambient log was found. Check that a complete session file was saved locally.';
    } catch (error) {
      state.ambientLogActive = false;
      $('ambientLogStatus').textContent = `Could not confirm log closure: ${error.message || 'connection interrupted'}. Stop monitoring and check whether the local log has a complete end record.`;
    } finally { updateAmbientControls(); }
    return;
  }
  if (!$('ambientNoDroneConfirm').checked) return;
  $('ambientLogButton').disabled = true;
  try {
    const response = await fetch('/api/score-log/start', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: state.sessionId, owner_token: state.ownerToken,
        confirmed_ambient_only: true, threshold_selected: true,
        environment_label: $('environmentLabel').value.trim() }) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Could not start the local score log.');
    state.ambientLogActive = true; state.ambientLogWindows = 0;
    state.trace = []; $('traceButton').disabled = true;
    $('ambientLogStatus').textContent = `Logging timestamped scores locally · ${result.filename}. No audio is saved. Keep this tab open for the collection period.`;
  } catch (error) {
    $('ambientLogStatus').textContent = `Ambient log did not start: ${error.message || 'local service unavailable'}. Monitoring continues without logging.`;
  } finally { updateAmbientControls(); }
}
$('ambientLogButton').addEventListener('click', toggleAmbientLog);
$('stopAmbientLogButton').addEventListener('click', toggleAmbientLog);
$('ambientNoDroneConfirm').addEventListener('change', updateAmbientControls);
updateReplayControls();
drawWave();
resetMelSpectrum();
// Bounded numerical diagnostics only; microphone samples are never exposed here.
window.detectorDiagnostics = () => ({ captureVersion: CAPTURE_VERSION, sampleRate: state.sampleRate,
  captureBlocks: state.captureBlocks, droppedFrames: state.captureDrops, resets: state.resets,
  completedRequests: state.completedRequests, queuedSamples: state.samples.length, active: state.active,
  captureSettings: state.captureSettings, trace: state.trace.slice() });

function downloadTrace() {
  const selected = state.selectedModel || {};
  const report = {
    application: 'Local drone detector',
    model: selected,
    captured_at: new Date().toISOString(), sample_rate: state.sampleRate,
    capture_settings: state.captureSettings,
    capture_summary: { blocks: state.captureBlocks, dropped_frames: state.captureDrops,
      resets: state.resets, completed_requests: state.completedRequests },
    windows: state.trace,
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url;
  link.download = `${(selected.model_id || 'cnn').toLowerCase()}-session-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
  link.click();
  URL.revokeObjectURL(url);
}
$('traceButton').addEventListener('click', downloadTrace);
