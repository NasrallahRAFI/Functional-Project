const $ = (id) => document.getElementById(id);
const CHUNK_SECONDS = 0.496;
const WAVE_POINTS = 240;
const SPECTRUM_COLUMNS = 60;
const MAX_PENDING_CHUNKS = 4;
const state = {
  ready: false,
  active: false,
  stream: null,
  context: null,
  source: null,
  processor: null,
  silentGain: null,
  analyser: null,
  sampleRate: 0,
  sessionId: null,
  ownerToken: null,
  sequence: 0,
  expectedFrame: null,
  pending: new Float32Array(0),
  pendingStartFrame: null,
  queue: [],
  requestBusy: false,
  points: Array.from({ length: WAVE_POINTS }, () => ({ min: 0, max: 0 })),
  pointAt: 0,
  spectrum: Array.from({ length: SPECTRUM_COLUMNS }, () => new Float32Array(64)),
  spectrumAt: 0,
  spectrumState: null,
  lastSpectrumAt: 0,
  lastBlockAt: 0,
  lastScoreAt: 0,
};

function setMessage(message, error = false) {
  $('message').textContent = message;
  $('message').dataset.state = error ? 'error' : '';
}

function setMonitorState(kind, label, latency, resultState = 'clear') {
  $('micDot').dataset.state = kind;
  $('micLabel').textContent = label;
  $('latency').textContent = latency;
  $('result').dataset.state = resultState;
}

function resizeCanvas(canvas, context) {
  const bounds = canvas.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.round(bounds.width * dpr);
  const height = Math.round(bounds.height * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width: bounds.width, height: bounds.height };
}

function drawWave() {
  const canvas = $('waveform');
  const context = canvas.getContext('2d');
  const bounds = resizeCanvas(canvas, context);
  if (!bounds) return;
  const { width, height } = bounds;
  context.clearRect(0, 0, width, height);
  context.strokeStyle = '#cbd5da';
  context.lineWidth = 1;
  for (const y of [height * 0.25, height * 0.75]) {
    context.beginPath();
    context.moveTo(0, y + 0.5);
    context.lineTo(width, y + 0.5);
    context.stroke();
  }
  context.strokeStyle = '#365fce';
  context.lineWidth = 2.2;
  context.lineJoin = 'round';
  context.beginPath();
  for (let i = 0; i < state.points.length; i += 1) {
    const point = state.points[(state.pointAt + i) % state.points.length];
    const x = (i / Math.max(1, WAVE_POINTS - 1)) * width;
    const y1 = height / 2 - Math.max(-1, Math.min(1, point.max)) * height * 0.44;
    const y2 = height / 2 - Math.max(-1, Math.min(1, point.min)) * height * 0.44;
    context.moveTo(x, y1);
    context.lineTo(x, y2);
  }
  context.stroke();
}

function makeSpectrumState() {
  const sampleRate = state.sampleRate;
  const fftSize = state.analyser.fftSize;
  const binHz = sampleRate / fftSize;
  const bands = [];
  for (let band = 0; band < 64; band += 1) {
    const lowHz = 100 * (8000 / 100) ** (band / 64);
    const highHz = 100 * (8000 / 100) ** ((band + 1) / 64);
    const low = Math.max(1, Math.floor(lowHz / binHz));
    const high = Math.max(low + 1, Math.ceil(highHz / binHz));
    bands.push([low, high]);
  }
  return { bands, bins: new Float32Array(fftSize / 2) };
}

function spectrumColor(value) {
  const t = Math.max(0, Math.min(1, value));
  const low = [236, 243, 247];
  const high = [55, 99, 201];
  const eased = t * (0.72 + 0.28 * t);
  const c = low.map((n, i) => Math.round(n + (high[i] - n) * eased));
  return `rgb(${c[0]} ${c[1]} ${c[2]})`;
}

function drawSpectrum(now) {
  if (state.active && state.analyser && now - state.lastSpectrumAt >= 50) {
    state.lastSpectrumAt = now;
    if (!state.spectrumState) state.spectrumState = makeSpectrumState();
    const { bands, bins } = state.spectrumState;
    state.analyser.getFloatFrequencyData(bins);
    const column = new Float32Array(64);
    for (let band = 0; band < bands.length; band += 1) {
      const [low, high] = bands[band];
      let sum = 0;
      let count = 0;
      for (let i = low; i < Math.min(high, bins.length); i += 1) {
        sum += Number.isFinite(bins[i]) ? bins[i] : -100;
        count += 1;
      }
      const db = count ? sum / count : -100;
      column[63 - band] = Math.max(0, Math.min(1, (db + 92) / 68));
    }
    state.spectrum[state.spectrumAt] = column;
    state.spectrumAt = (state.spectrumAt + 1) % SPECTRUM_COLUMNS;
  }
  const canvas = $('melSpectrum');
  const context = canvas.getContext('2d', { alpha: false });
  const bounds = resizeCanvas(canvas, context);
  if (bounds) {
    const { width, height } = bounds;
    const columnWidth = width / SPECTRUM_COLUMNS;
    const rowHeight = height / 64;
    for (let col = 0; col < SPECTRUM_COLUMNS; col += 1) {
      const samples = state.spectrum[(state.spectrumAt + col) % SPECTRUM_COLUMNS];
      for (let row = 0; row < 64; row += 1) {
        context.fillStyle = spectrumColor(samples[row]);
        context.fillRect(col * columnWidth, row * rowHeight, Math.ceil(columnWidth) + 0.5, Math.ceil(rowHeight) + 0.5);
      }
    }
  }
  requestAnimationFrame(drawSpectrum);
}

function addWaveformBlock(samples) {
  const stride = Math.max(1, Math.floor(samples.length / 12));
  for (let start = 0; start < samples.length; start += stride) {
    const end = Math.min(samples.length, start + stride);
    let min = 1;
    let max = -1;
    for (let i = start; i < end; i += 1) {
      const value = samples[i];
      if (value < min) min = value;
      if (value > max) max = value;
    }
    state.points[state.pointAt] = { min, max };
    state.pointAt = (state.pointAt + 1) % state.points.length;
  }
  let peak = 0;
  for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
  $('levelReadout').textContent = `${(20 * Math.log10(Math.max(peak, 1e-7))).toFixed(0)} dBFS`;
  if (performance.now() - state.lastBlockAt > 0) drawWave();
}

function enqueueAudio(samples, sourceFrame) {
  const merged = new Float32Array(state.pending.length + samples.length);
  merged.set(state.pending);
  merged.set(samples, state.pending.length);
  if (state.pendingStartFrame === null) state.pendingStartFrame = sourceFrame;
  state.pending = merged;
  const chunkSize = Math.max(1, Math.round(state.sampleRate * CHUNK_SECONDS));
  while (state.pending.length >= chunkSize) {
    const chunk = state.pending.slice(0, chunkSize);
    state.queue.push({ samples: chunk, sourceFrame: state.pendingStartFrame });
    state.pending = state.pending.slice(chunkSize);
    state.pendingStartFrame += chunkSize;
  }
  if (state.queue.length > MAX_PENDING_CHUNKS) {
    const dropped = state.queue.length - MAX_PENDING_CHUNKS;
    state.queue.splice(0, dropped);
    state.sessionResetPending = true;
    $('resultNote').textContent = 'The detector fell behind the microphone. It is rebuilding a fresh three-second window.';
  }
  void drainQueue();
}

async function restartServerWindow() {
  if (!state.sessionId || !state.ownerToken) return;
  await fetch('/api/session/stop', {
    method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: state.sessionId, owner_token: state.ownerToken }),
  }).catch(() => {});
  state.sessionId = crypto.randomUUID();
  const response = await fetch('/api/session/start', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, cache: 'no-store',
    body: JSON.stringify({ session_id: state.sessionId }),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The local detector could not restart its audio window.');
  state.ownerToken = data.owner_token;
  state.sequence = 0;
  state.sessionResetPending = false;
}

async function drainQueue() {
  if (state.requestBusy || !state.active) return;
  state.requestBusy = true;
  try {
    while (state.queue.length && state.active) {
      if (state.sessionResetPending) await restartServerWindow();
      const item = state.queue.shift();
      const response = await fetch('/api/audio', {
        method: 'POST', cache: 'no-store',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Sample-Rate': String(state.sampleRate),
          'X-Session-ID': state.sessionId,
          'X-Session-Token': state.ownerToken,
          'X-Chunk-Sequence': String(state.sequence++),
          'X-Source-Frame': String(item.sourceFrame),
        },
        body: item.samples.buffer,
      });
      const data = await response.json();
      if (!state.active) break;
      if (!response.ok) throw new Error(data.error || `Detector returned ${response.status}.`);
      state.lastScoreAt = performance.now();
      if (data.status === 'warming_up') {
        setMonitorState('live', 'MICROPHONE LIVE', 'BUILDING FIRST WINDOW', 'warming');
        $('resultOverline').textContent = 'EXPERIMENTAL V6.0 STATUS';
        $('resultText').textContent = 'Listening…';
        $('resultNote').textContent = `Building a fresh three-second window · ${data.window_seconds.toFixed(1)} / ${data.required_seconds.toFixed(1)} sec.`;
      } else {
        const probability = Number(data.probability);
        const threshold = Number(data.threshold);
        const detected = probability >= threshold;
        $('result').dataset.state = detected ? 'positive' : 'clear';
        $('resultOverline').textContent = detected ? 'EXPERIMENTAL CANDIDATE' : 'EXPERIMENTAL V6.0 STATUS';
        $('resultText').textContent = detected ? 'Drone detected' : 'No Drone detected';
        $('resultNote').textContent = `Rolling ${data.window_seconds.toFixed(1)} sec window · ${data.inference_ms.toFixed(0)} ms inference · experimental threshold.`;
        $('scoreValue').textContent = `${(probability * 100).toFixed(1)}% probability · logit ${Number(data.logit).toFixed(3)}`;
        $('latency').textContent = `${data.inference_ms.toFixed(0)} ms INFERENCE`;
        setMonitorState('live', 'MICROPHONE LIVE', $('latency').textContent, detected ? 'positive' : 'clear');
      }
    }
  } catch (error) {
    $('result').dataset.state = 'error';
    $('resultOverline').textContent = 'LOCAL DETECTOR ERROR';
    $('resultText').textContent = 'Monitoring paused';
    $('resultNote').textContent = error.message || 'The local detector stopped accepting microphone audio.';
    setMessage('Audio capture stopped. Check the local service, then start monitoring again.', true);
    await stopMonitor({ preserveMessage: true });
  } finally {
    state.requestBusy = false;
  }
}

async function startMonitor() {
  if (state.active) return;
  if (!state.ready) {
    setMessage('The local V6.0 model is not ready. Start the local service, then refresh this page.', true);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    setMessage('This browser does not support live microphone monitoring. Open this page in a current desktop browser.', true);
    return;
  }
  $('startButton').disabled = true;
  $('startButton').querySelector('span:last-child').textContent = 'Connecting…';
  setMessage('Allow microphone access when your browser asks. Audio stays on this device.');
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      video: false,
    });
    state.context = new AudioContext();
    if (state.context.state !== 'running') await state.context.resume();
    if (state.context.state !== 'running') throw new Error('The browser audio engine did not start. Press Start monitoring again.');
    state.sampleRate = state.context.sampleRate;
    state.sessionId = crypto.randomUUID();
    const sessionResponse = await fetch('/api/session/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, cache: 'no-store',
      body: JSON.stringify({ session_id: state.sessionId }),
    });
    const session = await sessionResponse.json();
    if (!sessionResponse.ok) throw new Error(session.error || 'The local detector could not start a session.');
    state.ownerToken = session.owner_token;
    await state.context.audioWorklet.addModule('/audio-capture-worklet.js?v=v60-live-1');
    state.source = state.context.createMediaStreamSource(state.stream);
    state.analyser = state.context.createAnalyser();
    state.analyser.fftSize = 2048;
    state.analyser.smoothingTimeConstant = 0.2;
    state.spectrumState = makeSpectrumState();
    state.processor = new AudioWorkletNode(state.context, 'mono-capture', {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      channelCount: 1, channelCountMode: 'explicit',
    });
    state.silentGain = state.context.createGain();
    state.silentGain.gain.value = 0;
    state.source.connect(state.analyser);
    state.source.connect(state.processor);
    state.processor.connect(state.silentGain);
    state.silentGain.connect(state.context.destination);
    state.processor.port.onmessage = (event) => {
      const block = event.data;
      if (block?.type !== 'audio-block') return;
      const samples = block.samples instanceof Float32Array ? block.samples : new Float32Array(block.samples);
      const recycle = () => state.processor?.port.postMessage({ type: 'recycle', buffer: samples.buffer }, [samples.buffer]);
      if (!state.active) { recycle(); return; }
      state.lastBlockAt = performance.now();
      if (block.droppedFrames > 0 || (state.expectedFrame !== null && block.sourceFrame !== state.expectedFrame)) {
        state.queue.length = 0;
        state.pending = new Float32Array(0);
        state.pendingStartFrame = null;
        state.sessionResetPending = true;
        $('resultNote').textContent = 'A microphone capture gap occurred. Waiting for a fresh three-second window.';
      }
      state.expectedFrame = block.sourceFrame + samples.length;
      addWaveformBlock(samples);
      enqueueAudio(samples, block.sourceFrame);
      recycle();
    };
    state.stream.getAudioTracks().forEach((track) => track.addEventListener('ended', () => {
      if (!state.active) return;
      setMessage('The microphone disconnected. Reconnect it and start monitoring again.', true);
      void stopMonitor({ preserveMessage: true });
    }, { once: true }));
    state.active = true;
    state.expectedFrame = null;
    state.pending = new Float32Array(0);
    state.pendingStartFrame = null;
    state.queue.length = 0;
    state.sequence = 0;
    state.sessionResetPending = false;
    $('sampleRate').textContent = `${state.sampleRate.toLocaleString()} Hz`;
    $('result').dataset.state = 'warming';
    $('resultOverline').textContent = 'EXPERIMENTAL V6.0 STATUS';
    $('resultText').textContent = 'Listening…';
    $('resultNote').textContent = 'Building the first rolling three-second window.';
    $('startButton').querySelector('span:last-child').textContent = 'Monitoring';
    $('stopButton').disabled = false;
    setMonitorState('live', 'MICROPHONE LIVE', 'BUILDING FIRST WINDOW', 'warming');
    setMessage('Audio stays on this device. Nothing is recorded.');
  } catch (error) {
    await stopMonitor({ preserveMessage: true });
    $('result').dataset.state = 'error';
    $('resultOverline').textContent = 'MICROPHONE UNAVAILABLE';
    $('resultText').textContent = 'Could not start monitoring';
    $('resultNote').textContent = error.message || 'Allow microphone access, then press Start monitoring again.';
    setMonitorState('error', 'MICROPHONE OFF', 'WAITING FOR AUDIO', 'error');
    setMessage(error.name === 'NotAllowedError'
      ? 'Microphone permission is blocked. Allow it in the browser address-bar controls and try again.'
      : (error.message || 'Check the microphone connection and try again.'), true);
  } finally {
    $('startButton').disabled = false;
    $('startButton').querySelector('span:last-child').textContent = 'Start monitoring';
  }
}

async function stopMonitor({ preserveMessage = false } = {}) {
  const wasActive = state.active;
  state.active = false;
  if (state.processor) {
    state.processor.port.postMessage({ type: 'stop' });
    state.processor.disconnect();
    state.processor = null;
  }
  state.source?.disconnect();
  state.analyser?.disconnect();
  state.silentGain?.disconnect();
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  state.source = null;
  state.analyser = null;
  state.silentGain = null;
  if (state.context) await state.context.close().catch(() => {});
  state.context = null;
  if (state.sessionId && state.ownerToken) {
    await fetch('/api/session/stop', {
      method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: state.sessionId, owner_token: state.ownerToken }),
    }).catch(() => {});
  }
  state.sessionId = null;
  state.ownerToken = null;
  state.pending = new Float32Array(0);
  state.pendingStartFrame = null;
  state.queue.length = 0;
  state.expectedFrame = null;
  state.sampleRate = 0;
  $('stopButton').disabled = true;
  $('startButton').disabled = false;
  $('startButton').querySelector('span:last-child').textContent = 'Start monitoring';
  if (wasActive) {
    $('sampleRate').textContent = '— Hz';
    setMonitorState('ready', 'MICROPHONE OFF', 'MONITOR STOPPED', 'clear');
    $('resultOverline').textContent = 'EXPERIMENTAL V6.0 STATUS';
    $('resultText').textContent = 'No Drone detected';
    $('resultNote').textContent = 'Monitoring stopped. Start monitoring to analyze nearby sound.';
    if (!preserveMessage) setMessage('Microphone stopped. No audio was saved.');
  }
}

async function checkHealth() {
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    if (!response.ok) throw new Error('The local model service is unavailable.');
    const health = await response.json();
    state.ready = health.status === 'ready';
    const model = health.model;
    $('systemText').textContent = `CNN V6.0 D4 ready. Experimental probability threshold ${(model.threshold * 100).toFixed(2)} percent.`;
    $('activeModelName').textContent = `CNN V6.0 · ${model.winner}`;
    $('activeModelDetails').textContent = `Run ${model.run_id} · experimental local live monitor · clip-selected threshold ${(model.threshold * 100).toFixed(2)}%`;
    $('thresholdValue').textContent = `${Number(model.threshold).toFixed(6)} probability · clip-level selection`;
    $('checkpointHash').textContent = model.checkpoint_sha256;
    $('micDot').dataset.state = 'ready';
    $('latency').textContent = 'LOCAL MODEL READY';
    setMessage('Audio stays on this device. Nothing is recorded.');
  } catch (error) {
    state.ready = false;
    $('micDot').dataset.state = 'error';
    $('latency').textContent = 'LOCAL MODEL OFFLINE';
    $('systemText').textContent = 'The local V6.0 model is unavailable.';
    setMessage('Start the V6.0 local monitor, then refresh this page.', true);
  }
}

$('startButton').addEventListener('click', () => void startMonitor());
$('stopButton').addEventListener('click', () => void stopMonitor());
window.addEventListener('resize', drawWave);
window.addEventListener('pagehide', () => { void stopMonitor({ preserveMessage: true }); });
drawWave();
requestAnimationFrame(drawSpectrum);
void checkHealth();
