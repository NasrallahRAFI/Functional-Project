const $ = (id) => document.getElementById(id);
const form = $('uploadForm');
const input = $('audioFile');
const dropZone = $('dropZone');
const button = $('scoreButton');
let selectedFile = null;

function setMessage(text, state = '') {
  const node = $('message');
  node.textContent = text;
  node.dataset.state = state;
}

function useFile(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith('.wav')) {
    selectedFile = null;
    input.value = '';
    button.disabled = true;
    setMessage('Choose a WAV file. Other formats are not accepted.', 'error');
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    selectedFile = null;
    input.value = '';
    button.disabled = true;
    setMessage('This file is larger than 50 MB. Choose a smaller WAV clip.', 'error');
    return;
  }
  selectedFile = file;
  $('fileLabel').textContent = file.name;
  $('fileDetail').textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · ready to analyze`;
  button.disabled = false;
  setMessage('The clip is ready. Analysis runs locally and the audio is not saved.');
}

input.addEventListener('change', () => useFile(input.files?.[0]));
dropZone.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    input.click();
  }
});
for (const eventName of ['dragenter', 'dragover']) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.dataset.dragging = 'true';
  });
}
for (const eventName of ['dragleave', 'drop']) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    delete dropZone.dataset.dragging;
  });
}
dropZone.addEventListener('drop', (event) => useFile(event.dataTransfer?.files?.[0]));

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!selectedFile) return;
  button.disabled = true;
  button.dataset.loading = 'true';
  button.textContent = 'Analyzing…';
  $('resultPanel').dataset.state = 'loading';
  $('resultTitle').textContent = 'Listening to the full sample';
  $('resultMessage').textContent = 'The WAV is decoded and scored in memory on this computer.';
  setMessage('Analyzing. Longer clips can take a few seconds on CPU.');
  try {
    const body = new FormData();
    body.append('audio', selectedFile, selectedFile.name);
    const response = await fetch('/api/predict', { method: 'POST', body, cache: 'no-store' });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'The model could not score this clip.');
    const positive = result.label === 'Drone';
    const pct = result.probability * 100;
    const thresholdPct = result.threshold * 100;
    $('resultPanel').dataset.state = positive ? 'positive' : 'negative';
    $('resultTitle').textContent = result.label;
    $('resultMessage').textContent = positive
      ? 'The model score meets or exceeds the validation-selected threshold.'
      : 'The model score is below the validation-selected threshold.';
    $('probability').textContent = `${pct.toFixed(1)}%`;
    $('meterFill').style.width = `${Math.max(0, Math.min(100, pct))}%`;
    $('meterThreshold').style.left = `${thresholdPct}%`;
    $('meterThreshold').title = `Threshold ${thresholdPct.toFixed(2)}%`;
    $('thresholdLabel').textContent = `Threshold ${thresholdPct.toFixed(2)}%`;
    $('clipDetails').textContent = `${result.audio.duration_seconds.toFixed(2)} sec · ${result.audio.sample_rate_hz.toLocaleString()} Hz · ${result.audio.channels} channel${result.audio.channels === 1 ? '' : 's'}`;
    setMessage(`Finished scoring ${selectedFile.name}. The audio has been discarded from memory.`);
  } catch (error) {
    $('resultPanel').dataset.state = 'error';
    $('resultTitle').textContent = 'Check the WAV and try again';
    $('resultMessage').textContent = error.message;
    setMessage(error.message, 'error');
  } finally {
    button.disabled = !selectedFile;
    button.removeAttribute('data-loading');
    button.innerHTML = 'Analyze clip <span aria-hidden="true">↗</span>';
  }
});

fetch('/api/health', { cache: 'no-store' })
  .then(async (response) => {
    if (!response.ok) throw new Error('Local model service is unavailable');
    const health = await response.json();
    $('healthDot').dataset.state = 'ready';
    $('healthText').textContent = 'LOCAL MODEL READY';
    $('thresholdLabel').textContent = `Threshold ${(health.model.threshold * 100).toFixed(2)}%`;
    $('meterThreshold').style.left = `${health.model.threshold * 100}%`;
    $('checkpointHash').textContent = health.model.checkpoint_sha256;
  })
  .catch(() => {
    $('healthDot').dataset.state = 'offline';
    $('healthText').textContent = 'START LOCAL SERVICE';
    setMessage('The local model service is not running. Launch the V6.0 clip scorer and refresh this page.', 'error');
  });
