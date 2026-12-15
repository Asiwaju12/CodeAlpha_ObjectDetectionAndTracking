import { ObjectDetector, FilesetResolver } from '@mediapipe/tasks-vision';
import './style.css';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');
const ui = {
  cameraBtn: $('cameraBtn'), stopBtn: $('stopBtn'), videoInput: $('videoInput'), empty: $('emptyState'),
  statusPill: $('statusPill'), statusText: $('statusText'), sourceLabel: $('sourceLabel'), fpsLabel: $('fpsLabel'),
  frameLabel: $('frameLabel'), trackLabel: $('trackLabel'), objectCount: $('objectCount'), trackCount: $('trackCount'),
  inferenceTime: $('inferenceTime'), framesProcessed: $('framesProcessed'), detectionList: $('detectionList'),
  detectionBadge: $('detectionBadge'), confidenceSlider: $('confidenceSlider'), confidenceValue: $('confidenceValue'),
  trackingToggle: $('trackingToggle'), confidenceToggle: $('confidenceToggle'), viewerHint: $('viewerHint')
};

let detector;
let stream;
let rafId;
let running = false;
let frameNumber = 0;
let lastFrameAt = 0;
let fps = 0;
let tracks = [];
let nextTrackId = 1;
let currentSource = 'camera';
let inferenceSamples = [];
let latestDetections = [];
const MAX_TRACK_DISTANCE = 90;
const TRACK_TTL = 9;

function setStatus(text, state = '') {
  ui.statusText.textContent = text;
  ui.statusPill.classList.toggle('is-ready', state === 'ready');
  ui.statusPill.classList.toggle('is-loading', state === 'loading');
}

let detectorPromise;

function describeLoadError(error, stage) {
  if (error instanceof Error) return new Error(`${stage}: ${error.name}: ${error.message}`, { cause: error });
  if (error && typeof error.type === 'string') {
    const targetError = error.target?.error || error.currentTarget?.error;
    const detail = targetError?.message || targetError?.code || 'The browser reported a resource-loading event without an Error message.';
    return new Error(`${stage}: browser "${error.type}" event. ${detail}`);
  }
  return new Error(`${stage}: ${String(error || 'Unknown loading error')}`);
}

async function loadModel() {
  if (detector) return detector;
  if (detectorPromise) return detectorPromise;

  detectorPromise = (async () => {
    setStatus('LOADING MODEL', 'loading');
    ui.viewerHint.textContent = 'Loading the detection engine and model. The first load may take a moment.';

    // Download the model explicitly so HTTP/network failures are reported clearly.
    const modelUrl = 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite';
    let modelAssetBuffer;
    try {
      const response = await fetch(modelUrl);
      if (!response.ok) throw new Error(`Model download returned HTTP ${response.status} ${response.statusText}`);
      modelAssetBuffer = new Uint8Array(await response.arrayBuffer());
      if (!modelAssetBuffer.length) throw new Error('The model download was empty.');
    } catch (error) {
      throw describeLoadError(error, 'Downloading EfficientDet-Lite0 model');
    }

    const wasmSources = [
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm',
      'https://unpkg.com/@mediapipe/tasks-vision@0.10.35/wasm'
    ];
    let lastError;

    for (const wasmBase of wasmSources) {
      try {
        ui.viewerHint.textContent = 'Starting the computer-vision runtime…';
        const vision = await FilesetResolver.forVisionTasks(wasmBase);
        const modelOptions = {
          baseOptions: { modelAssetBuffer, delegate: 'CPU' },
          runningMode: 'VIDEO',
          scoreThreshold: Number(ui.confidenceSlider.value) / 100,
          maxResults: 30
        };

        try {
          detector = await ObjectDetector.createFromOptions(vision, {
            ...modelOptions,
            baseOptions: { ...modelOptions.baseOptions, delegate: 'GPU' }
          });
        } catch (gpuError) {
          console.warn('GPU delegate unavailable; retrying on CPU:', gpuError);
          detector = await ObjectDetector.createFromOptions(vision, modelOptions);
        }

        setStatus('MODEL READY', 'ready');
        ui.viewerHint.textContent = 'Model ready. Start the camera or choose a video file. Processing stays in this browser.';
        return detector;
      } catch (error) {
        lastError = describeLoadError(error, `Initialising MediaPipe from ${wasmBase}`);
        console.error(lastError);
      }
    }

    throw lastError || new Error('Could not initialise the MediaPipe runtime from either CDN.');
  })();

  try {
    return await detectorPromise;
  } catch (error) {
    detectorPromise = null;
    detector = undefined;
    setStatus('MODEL LOAD FAILED');
    ui.viewerHint.textContent = error?.message || 'The detection model could not load. Check your internet connection and retry.';
    throw error;
  }
}
function resetTracking() {
  tracks = [];
  nextTrackId = 1;
  frameNumber = 0;
  inferenceSamples = [];
  ui.framesProcessed.textContent = '0';
  ui.frameLabel.textContent = 'FRAME 000000';
}

function resizeCanvas() {
  if (!video.videoWidth || !video.videoHeight) return;
  const rect = video.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawOverlay(latestDetections);
}

function matchTracks(detections) {
  tracks.forEach(track => { track.missed += 1; });
  const candidates = [];
  detections.forEach((detection, detectionIndex) => {
    const cx = detection.box.originX + detection.box.width / 2;
    const cy = detection.box.originY + detection.box.height / 2;
    tracks.forEach(track => {
      if (track.category !== detection.category) return;
      const distance = Math.hypot(cx - track.cx, cy - track.cy);
      if (distance < MAX_TRACK_DISTANCE) candidates.push({ detectionIndex, track, distance });
    });
  });
  candidates.sort((a, b) => a.distance - b.distance);
  const assignedDetections = new Set();
  const assignedTracks = new Set();
  candidates.forEach(({ detectionIndex, track }) => {
    if (assignedDetections.has(detectionIndex) || assignedTracks.has(track.id)) return;
    const detection = detections[detectionIndex];
    const box = detection.box;
    track.cx = box.originX + box.width / 2;
    track.cy = box.originY + box.height / 2;
    track.missed = 0;
    track.score = detection.score;
    assignedDetections.add(detectionIndex);
    assignedTracks.add(track.id);
    detection.trackId = track.id;
  });
  detections.forEach((detection, index) => {
    if (assignedDetections.has(index)) return;
    const box = detection.box;
    const track = { id: nextTrackId++, category: detection.category, cx: box.originX + box.width / 2, cy: box.originY + box.height / 2, missed: 0, score: detection.score };
    tracks.push(track);
    detection.trackId = track.id;
  });
  tracks = tracks.filter(track => track.missed <= TRACK_TTL);
  return detections;
}

function drawOverlay(detections) {
  const rect = video.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;
  ctx.clearRect(0, 0, width, height);
  if (!video.videoWidth || !video.videoHeight) return;
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  const drawnWidth = video.videoWidth * scale;
  const drawnHeight = video.videoHeight * scale;
  const offsetX = (width - drawnWidth) / 2;
  const offsetY = (height - drawnHeight) / 2;
  detections.forEach((detection, index) => {
    const b = detection.box;
    const x = offsetX + b.originX * scale;
    const y = offsetY + b.originY * scale;
    const w = b.width * scale;
    const h = b.height * scale;
    const hue = (detection.trackId * 67 + 145) % 360;
    const color = `hsl(${hue} 72% 66%)`;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    const showId = ui.trackingToggle.checked ? `  #${detection.trackId}` : '';
    const showScore = ui.confidenceToggle.checked ? `  ${Math.round(detection.score * 100)}%` : '';
    const label = `${detection.category}${showId}${showScore}`;
    ctx.font = '600 11px "DM Mono", monospace';
    const labelWidth = ctx.measureText(label).width + 14;
    ctx.fillStyle = color;
    ctx.fillRect(x, Math.max(0, y - 24), labelWidth, 22);
    ctx.fillStyle = '#101b19';
    ctx.fillText(label, x + 7, Math.max(0, y - 9));
  });
}

function renderDetectionList(detections) {
  ui.detectionBadge.textContent = String(detections.length);
  if (!detections.length) {
    ui.detectionList.innerHTML = '<div class="list-empty">No objects in this frame.<br /><span>Keep the subject in view to detect it.</span></div>';
    return;
  }
  ui.detectionList.innerHTML = detections.slice(0, 12).map(d => `
    <div class="detection-item">
      <span class="detection-swatch" style="--swatch:hsl(${(d.trackId * 67 + 145) % 360} 72% 66%)"></span>
      <span class="detection-name">${escapeHtml(d.category)}<small>TRACK #${d.trackId}</small></span>
      <strong>${Math.round(d.score * 100)}%</strong>
    </div>`).join('');
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
}

function processFrame(now) {
  if (!running || video.paused || video.ended) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    const start = performance.now();
    try {
      const result = detector.detectForVideo(video, now);
      const threshold = Number(ui.confidenceSlider.value) / 100;
      latestDetections = matchTracks(result.detections
        .filter(d => d.categories?.[0]?.score >= threshold)
        .map(d => ({ box: d.boundingBox, category: d.categories[0].categoryName, score: d.categories[0].score })));
      const elapsed = performance.now() - start;
      inferenceSamples.push(elapsed);
      if (inferenceSamples.length > 20) inferenceSamples.shift();
      ui.inferenceTime.textContent = `${Math.round(inferenceSamples.reduce((a, b) => a + b, 0) / inferenceSamples.length)}`;
      frameNumber += 1;
      ui.framesProcessed.textContent = frameNumber.toLocaleString();
      ui.frameLabel.textContent = `FRAME ${String(frameNumber).padStart(6, '0')}`;
      ui.objectCount.textContent = String(latestDetections.length);
      ui.trackCount.textContent = String(new Set(latestDetections.map(d => d.trackId)).size);
      ui.trackLabel.textContent = `${tracks.filter(t => t.missed === 0).length} ACTIVE TRACKS`;
      renderDetectionList(latestDetections);
      drawOverlay(latestDetections);
      if (lastFrameAt) {
        const instantFps = 1000 / Math.max(1, now - lastFrameAt);
        fps = fps ? fps * 0.82 + instantFps * 0.18 : instantFps;
        ui.fpsLabel.textContent = `${fps.toFixed(0)} FPS`;
      }
      lastFrameAt = now;
      lastVideoTime = video.currentTime;
    } catch (error) {
      console.error('Frame processing failed:', error);
      setStatus('PROCESSING ERROR');
      stopSession(false);
      return;
    }
  }
  rafId = requestAnimationFrame(processFrame);
}
let lastVideoTime = -1;

function getErrorMessage(error) {
  if (error && typeof error.message === 'string' && error.message.trim()) return error.message;
  if (error && typeof error.name === 'string' && error.name.trim()) return error.name;
  if (typeof error === 'string' && error.trim()) return error;

  // Some browser/media APIs surface an Event instead of an Error.
  if (error && typeof error.type === 'string') {
    const mediaError = error.target?.error || error.currentTarget?.error;
    if (mediaError) {
      return `Media event "${error.type}" (code ${mediaError.code || 'unknown'}): ${mediaError.message || 'The browser could not read the media stream.'}`;
    }
    return `Browser event "${error.type}" occurred during camera startup. Check the camera permission and browser console for details.`;
  }

  return 'The browser did not provide additional error details. Check camera permission and browser console.';
}

async function startCamera() {
  let startupStage = 'checking browser camera support';
  try {
    stopSession(false);
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera access is unavailable. Open the deployed HTTPS site in a supported browser and allow camera access in site settings.');
    }

    // Request camera access directly from the button click, before awaiting model loading.
    // This allows the browser permission prompt to appear immediately.
    startupStage = 'requesting camera permission';
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false
      });
    } catch (cameraError) {
      if (cameraError?.name === 'NotAllowedError' || cameraError?.name === 'SecurityError') throw cameraError;
      console.warn('Preferred camera request failed; trying the default camera:', cameraError);
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }

    currentSource = 'camera';
    video.srcObject = stream;

    startupStage = 'loading object detection model';
    await loadModel();

    startupStage = 'starting camera video playback';
    await video.play();
    beginSession('LIVE CAMERA');
  } catch (error) {
    console.error(`Camera startup failed while ${startupStage}:`, error, {
      startupStage,
      secureContext: window.isSecureContext,
      mediaDevicesAvailable: Boolean(navigator.mediaDevices),
      getUserMediaAvailable: Boolean(navigator.mediaDevices?.getUserMedia),
      permissionState: await navigator.permissions?.query?.({ name: 'camera' }).then(result => result.state).catch(() => 'unavailable'),
      videoReadyState: video.readyState
    });
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    if (video.srcObject) video.srcObject = null;

    const name = error?.name || '';
    const detail = getErrorMessage(error);
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      ui.viewerHint.textContent = 'Camera access is blocked. In Chrome, open the site controls beside the address, set Camera to Allow, then reload. Also check your computer privacy settings.';
    } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      ui.viewerHint.textContent = 'No camera was found on this device. Connect a camera or choose a local video file.';
    } else if (name === 'NotReadableError' || name === 'TrackStartError') {
      ui.viewerHint.textContent = 'The camera is busy or unavailable. Close other apps or tabs using it, then try again.';
    } else {
      ui.viewerHint.textContent = `Camera startup failed while ${startupStage}: ${detail}`;
    }
    setStatus('CAMERA UNAVAILABLE');
    ui.cameraBtn.disabled = false;
    ui.stopBtn.disabled = true;
  }
}
async function loadVideo(file) {
  if (!file) return;
  stopSession(false);
  await loadModel();
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.loop = true;
  video.muted = true;
  currentSource = 'file';
  await video.play();
  beginSession('LOCAL VIDEO');
}

function beginSession(label) {
  if (rafId) cancelAnimationFrame(rafId);
  running = false;
  resetTracking();
  ui.empty.classList.add('hidden');
  ui.sourceLabel.textContent = label;
  ui.stopBtn.disabled = false;
  ui.cameraBtn.disabled = currentSource === 'camera';
  ui.cameraBtn.textContent = currentSource === 'camera' ? 'Camera active' : 'Start camera';
  ui.viewerHint.textContent = currentSource === 'camera' ? 'Live camera is active. Move objects through the frame to see detections and tracking IDs.' : 'Video loaded. Tracking IDs are matched across frames; use Stop to end the session.';
  setStatus('DETECTING', 'ready');
  running = true;
  lastVideoTime = -1;
  lastFrameAt = 0;
  resizeCanvas();
  rafId = requestAnimationFrame(processFrame);
}

function stopSession(showEmpty = true) {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  if (video.srcObject) video.srcObject = null;
  video.pause();
  if (currentSource === 'file' && video.src) {
    URL.revokeObjectURL(video.src);
    video.removeAttribute('src');
    video.load();
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  latestDetections = [];
  tracks = [];
  ui.objectCount.textContent = '0';
  ui.trackCount.textContent = '0';
  ui.trackLabel.textContent = '0 ACTIVE TRACKS';
  ui.inferenceTime.textContent = '—';
  ui.detectionBadge.textContent = '0';
  ui.detectionList.innerHTML = '<div class="list-empty">Nothing detected yet.<br /><span>Objects will appear here as they enter the frame.</span></div>';
  ui.stopBtn.disabled = true;
  ui.cameraBtn.disabled = false;
  ui.cameraBtn.innerHTML = '<span class="camera-icon">◉</span> Start camera';
  ui.sourceLabel.textContent = 'NO INPUT';
  ui.fpsLabel.textContent = '— FPS';
  if (showEmpty) {
    ui.empty.classList.remove('hidden');
    setStatus(detector ? 'MODEL READY' : 'MODEL NOT LOADED', detector ? 'ready' : '');
    ui.viewerHint.textContent = 'Allow camera access when prompted, or choose a local video file. Processing happens locally in your browser.';
  }
}

ui.cameraBtn.addEventListener('click', startCamera);
ui.stopBtn.addEventListener('click', () => stopSession(true));
ui.videoInput.addEventListener('change', event => loadVideo(event.target.files?.[0]).catch(error => {
  console.error(error);
  ui.viewerHint.textContent = `Could not open this video: ${error.message}`;
}));
ui.confidenceSlider.addEventListener('input', () => {
  ui.confidenceValue.textContent = `${ui.confidenceSlider.value}%`;
  if (detector) detector.setOptions({ scoreThreshold: Number(ui.confidenceSlider.value) / 100 });
});
ui.trackingToggle.addEventListener('change', () => drawOverlay(latestDetections));
ui.confidenceToggle.addEventListener('change', () => drawOverlay(latestDetections));
window.addEventListener('resize', resizeCanvas);
window.addEventListener('beforeunload', () => { if (stream) stream.getTracks().forEach(track => track.stop()); });

loadModel().catch(() => {});