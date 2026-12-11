import * as THREE from "three";
import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

// ---------------------------------------------------------------------------
// Configuration & Constants
// ---------------------------------------------------------------------------
const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const STATES = {
  IDLE: "idle",
  MAGIC_READY: "magic_ready",
  EMERGING: "emerging",
  ACTIVE: "active",
  COLLAPSING: "collapsing",
};

const COOLDOWN_MS = 650;
const HAND_LOSS_GRACE_MS = 1600;
const EMERGE_DURATION_S = 0.78;
const COLLAPSE_DURATION_S = 0.52;
const BUTTERFLY_SETTLE_MS = 700;
const DRAW_PAUSE_GRACE_FRAMES = 8;

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// ---------------------------------------------------------------------------
// DOM Elements
// ---------------------------------------------------------------------------
const appShell = document.getElementById("app");
const stageViewport = document.getElementById("stage-viewport");
const videoEl = document.getElementById("webcam");
const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d");
const overlay2d = document.getElementById("overlay-2d");
const overlayCtx = overlay2d.getContext("2d");
const webglCanvas = document.getElementById("webgl-canvas");
const previewCanvas = document.getElementById("preview-canvas");

const stageOverlay = document.getElementById("stage-overlay");
const loadingSpinner = document.getElementById("loading-spinner");
const overlayTitle = document.getElementById("overlay-title");
const overlayDesc = document.getElementById("overlay-desc");
const btnRetryCam = document.getElementById("btn-retry-cam");

const magicBadge = document.getElementById("magic-badge");
const magicBadgeText = document.getElementById("magic-badge-text");
const palmHint = document.getElementById("palm-hint");

const btnRecord = document.getElementById("btn-record");
const recLabel = document.getElementById("rec-label");
const recTimer = document.getElementById("rec-timer");
const recLivePill = document.getElementById("rec-live-pill");
const recLiveTimer = document.getElementById("rec-live-timer");

const btnLandmarks = document.getElementById("btn-landmarks");
const btnHideUi = document.getElementById("btn-hide-ui");
const btnShowUi = document.getElementById("btn-show-ui");
const btnFullscreen = document.getElementById("btn-fullscreen");
const toastEl = document.getElementById("toast");

const activeModeLabel = document.getElementById("active-mode-label");
const sectionPreview = document.getElementById("section-preview");
const sectionBrush = document.getElementById("section-brush");
const steps3d = document.getElementById("steps-3d");
const stepsDraw = document.getElementById("steps-draw");

const previewStateLabel = document.getElementById("preview-state-label");
const previewObjectName = document.getElementById("preview-object-name");
const previewFps = document.getElementById("preview-fps");

const brushColorHex = document.getElementById("brush-color-hex");
const swatchButtons = Array.from(document.querySelectorAll("[data-color]"));
const sizeButtons = Array.from(document.querySelectorAll("[data-size]"));
const btnUndo = document.getElementById("btn-undo");
const btnReset3d = document.getElementById("btn-reset-3d");
const btnClear = document.getElementById("btn-clear");

const trackingPill = document.getElementById("tracking-pill");
const teleHands = document.getElementById("tele-hands");
const teleGesture = document.getElementById("tele-gesture");
const teleFacing = document.getElementById("tele-facing");
const teleStrokes = document.getElementById("tele-strokes");

const modeButtons = Array.from(document.querySelectorAll("[data-mode]"));
const aspectButtons = Array.from(document.querySelectorAll("[data-aspect-btn]"));
const gestureStepEls = Array.from(document.querySelectorAll("[data-step]"));
const drawStepEls = Array.from(document.querySelectorAll("[data-draw-step]"));

// ---------------------------------------------------------------------------
// One-Euro Filter (low jitter at rest, low lag in motion)
// ---------------------------------------------------------------------------
class LowPassFilter {
  constructor(alpha) {
    this.alpha = alpha;
    this.initialized = false;
    this.s = 0;
  }
  filter(value, alpha) {
    if (alpha !== undefined) this.alpha = alpha;
    if (!this.initialized) {
      this.initialized = true;
      this.s = value;
      return value;
    }
    this.s = this.alpha * value + (1 - this.alpha) * this.s;
    return this.s;
  }
  reset() {
    this.initialized = false;
  }
}

class OneEuroFilter {
  constructor(minCutoff = 1.6, beta = 0.04, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xFilter = new LowPassFilter(1);
    this.dxFilter = new LowPassFilter(1);
    this.lastTime = null;
  }
  alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / Math.max(dt, 1e-4));
  }
  filter(value, timestampSec) {
    if (this.lastTime === null) {
      this.lastTime = timestampSec;
      return this.xFilter.filter(value, 1);
    }
    const dt = Math.max(timestampSec - this.lastTime, 1e-3);
    this.lastTime = timestampSec;
    const prev = this.xFilter.initialized ? this.xFilter.s : value;
    const dx = (value - prev) / dt;
    const edx = this.dxFilter.filter(dx, this.alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    return this.xFilter.filter(value, this.alpha(cutoff, dt));
  }
  reset() {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTime = null;
  }
}

// ---------------------------------------------------------------------------
// Application & Finger-Drawing State
// ---------------------------------------------------------------------------
const appState = {
  mode: "earth", // "earth" | "robot" | "draw"
  aspect: "16:9", // "16:9" | "9:16"
  showGuide: false,
  uiHidden: false,
  state: STATES.IDLE,
  stateEnteredAt: performance.now(),
  lastTransitionAt: 0,
  lastHandSeenAt: 0,
  fistStreak: 0,
  palmStreak: 0,
  activeHandIndex: 0,
  hasAnchor: false,
  anchorNdcX: 0,
  anchorNdcY: 0,
  anchorScale: 1,
  anchorVelX: 0,
};

const drawState = {
  color: "#BE5CA9",
  width: 10,
  strokes: [], // { points: [{u, v}], color, width }
  batchStrokes: [], // strokes waiting for butterfly launch on finish
  currentStroke: null,
  pointerU: 0.5,
  pointerV: 0.5,
  pointerVisible: false,
  penMode: "paused", // "drawing" | "hover" | "paused"
  drawStreak: 0,
  hoverStreak: 0,
  pauseGraceFrames: 0,
  pendingButterflyAt: 0,
  eraserActive: false,
  eraserErasing: false,
  eraserU: 0.5,
  eraserV: 0.5,
  eraserRadiusPx: 54,
  prevEraserPxX: 0,
  prevEraserPxY: 0,
  hasPrevEraser: false,
  eraserCooldownUntil: 0,
};

const filterX = new OneEuroFilter(1.8, 0.055, 1.0);
const filterY = new OneEuroFilter(1.8, 0.055, 1.0);
const filterS = new OneEuroFilter(1.2, 0.02, 1.0);
const drawFilterX = new OneEuroFilter(2.6, 0.085, 1.0);
const drawFilterY = new OneEuroFilter(2.6, 0.085, 1.0);
const eraserFilterX = new OneEuroFilter(2.2, 0.065, 1.0);
const eraserFilterY = new OneEuroFilter(2.2, 0.065, 1.0);
const dualMidXFilter = new OneEuroFilter(2.0, 0.05, 1.0);
const dualMidYFilter = new OneEuroFilter(2.0, 0.05, 1.0);
const dualSpanFilter = new OneEuroFilter(1.6, 0.03, 1.0);
const dualRollFilter = new OneEuroFilter(1.8, 0.04, 1.0);

const art3d = {
  active: false,
  visible: false,
  streak: 0,
  dropGrace: 0,
  startMidX: 0,
  startMidY: 0,
  startSpan: 0.4,
  startRoll: 0,
  basePosX: 0,
  basePosY: 0,
  baseRotX: 0,
  baseRotY: 0,
  baseRotZ: 0,
  baseScale: 1,
  targetPos: new THREE.Vector3(0, 0, 0.25),
  targetRotX: 0,
  targetRotY: 0,
  targetRotZ: 0,
  targetScale: 1,
  leftPx: null,
  rightPx: null,
};

let handLandmarker = null;
let lastVideoTime = -1;
let latestResults = null;

// Recording state
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;
let recordStartMs = 0;
let recordTimerId = null;
const recordCanvas = document.createElement("canvas");
const recordCtx = recordCanvas.getContext("2d");

// FPS counter
let fpsFrames = 0;
let fpsLastTime = performance.now();
let currentFps = 60;

// ---------------------------------------------------------------------------
// Geometry & Multi-Landmark Hand Classification (With Hysteresis)
// ---------------------------------------------------------------------------
function dist3(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z || 0) - (b.z || 0);
  return Math.hypot(dx, dy, dz);
}

function jointAngleDeg(a, b, c) {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = (a.z || 0) - (b.z || 0);
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = (c.z || 0) - (b.z || 0);
  const m1 = Math.hypot(v1x, v1y, v1z) || 1e-6;
  const m2 = Math.hypot(v2x, v2y, v2z) || 1e-6;
  const dot = (v1x * v2x + v1y * v2y + v1z * v2z) / (m1 * m2);
  return (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI;
}

/**
 * Classifies hand pose using all 5 digits + 3D palm normal,
 * plus separate start/hold thresholds for continuous fingertip drawing.
 */
function classifyHand(landmarks, handednessLabel) {
  const wrist = landmarks[0];
  const indexMcp = landmarks[5];
  const middleMcp = landmarks[9];
  const ringMcp = landmarks[13];
  const pinkyMcp = landmarks[17];

  const palmCenter = {
    x: (wrist.x + indexMcp.x + middleMcp.x + ringMcp.x + pinkyMcp.x) / 5,
    y: (wrist.y + indexMcp.y + middleMcp.y + ringMcp.y + pinkyMcp.y) / 5,
    z: ((wrist.z || 0) + (indexMcp.z || 0) + (middleMcp.z || 0) + (ringMcp.z || 0) + (pinkyMcp.z || 0)) / 5,
  };

  const palmSize = Math.max(dist3(wrist, middleMcp), 0.04);
  const palmWidth = Math.max(dist3(indexMcp, pinkyMcp), 0.03);

  const fingerDefs = [
    [5, 6, 7, 8],     // index
    [9, 10, 11, 12],  // middle
    [13, 14, 15, 16], // ring
    [17, 18, 19, 20], // pinky
  ];

  const extendedFlags = [];
  const curledFlags = [];
  const tipReaches = [];
  const pipReaches = [];
  const mcpReaches = [];
  const pipAngles = [];
  let opennessSum = 0;

  for (const [mcpIdx, pipIdx, dipIdx, tipIdx] of fingerDefs) {
    const mcp = landmarks[mcpIdx];
    const pip = landmarks[pipIdx];
    const dip = landmarks[dipIdx];
    const tip = landmarks[tipIdx];

    const tipWrist = dist3(tip, wrist);
    const pipWrist = dist3(pip, wrist);
    const mcpWrist = dist3(mcp, wrist);
    const tipPalm = dist3(tip, palmCenter);
    const pipAngle = jointAngleDeg(mcp, pip, dip);
    const dipAngle = jointAngleDeg(pip, dip, tip);

    const isStraight =
      tipWrist > pipWrist * 1.07 &&
      pipAngle > 128 &&
      dipAngle > 124 &&
      tipPalm > palmSize * 0.82;

    const isCurled =
      (tipWrist < pipWrist * 1.12 || pipAngle < 120) &&
      tipPalm < palmSize * 1.12;

    extendedFlags.push(isStraight);
    curledFlags.push(isCurled);
    tipReaches.push(tipWrist);
    pipReaches.push(pipWrist);
    mcpReaches.push(mcpWrist);
    pipAngles.push(pipAngle);

    const ratio = Math.max(0, Math.min(1, (tipPalm / palmSize - 0.55) / 0.95));
    opennessSum += ratio;
  }

  const [indexUp, middleUp, ringUp, pinkyUp] = extendedFlags;
  const mainExtended = extendedFlags.filter(Boolean).length;
  const mainCurled = curledFlags.filter(Boolean).length;

  const thumbMcp = landmarks[2];
  const thumbIp = landmarks[3];
  const thumbTip = landmarks[4];
  const thumbSpan = dist3(thumbTip, pinkyMcp) / palmWidth;
  const thumbAngle = jointAngleDeg(thumbMcp, thumbIp, thumbTip);
  const thumbExtended =
    thumbSpan > 1.18 &&
    thumbAngle > 135 &&
    dist3(thumbTip, indexMcp) > palmWidth * 0.55;
  const thumbCurled =
    thumbSpan < 1.05 || dist3(thumbTip, palmCenter) < palmSize * 0.85;

  const totalExtended = mainExtended + (thumbExtended ? 1 : 0);
  const totalCurled = mainCurled + (thumbCurled ? 1 : 0);
  const openness = opennessSum / 4;

  // 3D Palm Orientation
  const v1 = {
    x: indexMcp.x - wrist.x,
    y: indexMcp.y - wrist.y,
    z: (indexMcp.z || 0) - (wrist.z || 0),
  };
  const v2 = {
    x: pinkyMcp.x - wrist.x,
    y: pinkyMcp.y - wrist.y,
    z: (pinkyMcp.z || 0) - (wrist.z || 0),
  };
  const nx = v1.y * v2.z - v1.z * v2.y;
  const ny = v1.z * v2.x - v1.x * v2.z;
  const nz = v1.x * v2.y - v1.y * v2.x;
  const nLen = Math.hypot(nx, ny, nz) || 1e-6;
  const normZ = nz / nLen;

  const expectedSign = handednessLabel === "Left" ? 1 : -1;
  const facingScore = normZ * expectedSign;
  const isPalmFacing = Math.abs(normZ) > 0.38 && facingScore > 0.24;

  const isFist =
    mainCurled >= 4 || (mainCurled >= 3 && totalCurled >= 4 && mainExtended === 0);
  const isOpenPalm =
    mainExtended >= 4 || (mainExtended >= 3 && totalExtended >= 4 && openness > 0.72);

  // Robust Index Pointing with Schmitt-trigger start vs hold thresholds
  const [idxReach, midReach, ringReach, pinkyReach] = tipReaches;
  const idxPipReach = pipReaches[0];
  const idxMcpReach = mcpReaches[0];
  const idxPipAngle = pipAngles[0];

  const isIndexDrawStart =
    idxReach > idxPipReach * 1.05 &&
    idxReach > idxMcpReach * 1.24 &&
    idxPipAngle > 118 &&
    idxReach > midReach * 1.13 &&
    idxReach > ringReach * 1.18 &&
    idxReach > pinkyReach * 1.18 &&
    !ringUp &&
    !pinkyUp &&
    mainExtended <= 2;

  const isIndexDrawHold =
    idxReach > idxMcpReach * 1.06 &&
    idxReach > idxPipReach * 0.94 &&
    idxReach > midReach * 1.03 &&
    idxReach > ringReach * 1.06 &&
    !ringUp &&
    !pinkyUp &&
    mainExtended <= 2 &&
    !isFist;

  const isTwoFingerHover =
    indexUp &&
    middleUp &&
    !ringUp &&
    !pinkyUp &&
    midReach > ringReach * 1.15;

  let label = "Neutral";
  if (isFist) label = "Closed fist";
  else if (isIndexDrawStart || isIndexDrawHold) label = "Index point";
  else if (isTwoFingerHover) label = "Two fingers";
  else if (isOpenPalm) label = isPalmFacing ? "Open palm" : "Open (back)";

  return {
    palmCenter,
    palmSize,
    isFist,
    isOpenPalm,
    isPalmFacing,
    isIndexDrawStart,
    isIndexDrawHold,
    isTwoFingerHover,
    openness,
    totalExtended,
    label,
  };
}

function projectLandmarkToStage(lx, ly) {
  const stageW = stageViewport.clientWidth || 1280;
  const stageH = stageViewport.clientHeight || 720;
  const vw = videoEl.videoWidth || 1280;
  const vh = videoEl.videoHeight || 720;

  const scale = Math.max(stageW / vw, stageH / vh);
  const dispW = vw * scale;
  const dispH = vh * scale;
  const offsetX = (dispW - stageW) * 0.5;
  const offsetY = (dispH - stageH) * 0.5;

  const mirroredX = 1 - lx;
  const px = mirroredX * dispW - offsetX;
  const py = ly * dispH - offsetY;

  const u = px / stageW;
  const v = py / stageH;
  const ndcX = u * 2 - 1;
  const ndcY = 1 - v * 2;

  return { px, py, u, v, ndcX, ndcY, stageW, stageH };
}

function stageUvToWorld(u, v, targetZ = 0.25) {
  const ndcX = u * 2 - 1;
  const ndcY = 1 - v * 2;
  const distToCam = camera.position.z - targetZ;
  const halfH = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * distToCam;
  const halfW = halfH * camera.aspect;
  return new THREE.Vector3(ndcX * halfW, ndcY * halfH, targetZ);
}

// ---------------------------------------------------------------------------
// Finger Air-Drawing Renderer (Double-pass luminous glow + Palm Chalk Eraser)
// ---------------------------------------------------------------------------
function renderAllStrokes() {
  const w = drawCanvas.width;
  const h = drawCanvas.height;
  drawCtx.clearRect(0, 0, w, h);

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = w / dpr;
  const cssH = h / dpr;

  drawCtx.save();
  drawCtx.scale(dpr, dpr);

  const list = drawState.currentStroke
    ? [...drawState.strokes, drawState.currentStroke]
    : drawState.strokes;

  for (const stroke of list) {
    const pts = stroke.points;
    if (!pts || pts.length === 0) continue;

    const glowColor = stroke.color === "#4D3A4D" ? "#BE5CA9" : stroke.color;

    if (pts.length === 1) {
      drawCtx.save();
      drawCtx.fillStyle = stroke.color;
      drawCtx.shadowColor = glowColor;
      drawCtx.shadowBlur = stroke.width * 1.8;
      drawCtx.beginPath();
      drawCtx.arc(pts[0].u * cssW, pts[0].v * cssH, stroke.width * 0.5, 0, Math.PI * 2);
      drawCtx.fill();
      drawCtx.restore();
      continue;
    }

    const tracePath = () => {
      drawCtx.beginPath();
      drawCtx.moveTo(pts[0].u * cssW, pts[0].v * cssH);
      for (let i = 1; i < pts.length - 1; i += 1) {
        const xc = ((pts[i].u + pts[i + 1].u) * 0.5) * cssW;
        const yc = ((pts[i].v + pts[i + 1].v) * 0.5) * cssH;
        drawCtx.quadraticCurveTo(pts[i].u * cssW, pts[i].v * cssH, xc, yc);
      }
      const last = pts[pts.length - 1];
      drawCtx.lineTo(last.u * cssW, last.v * cssH);
    };

    // Pass 1: Soft Luminous Glow Halo
    drawCtx.save();
    drawCtx.strokeStyle = glowColor;
    drawCtx.lineWidth = stroke.width * 1.15;
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
    drawCtx.shadowColor = glowColor;
    drawCtx.shadowBlur = stroke.width * 1.85;
    tracePath();
    drawCtx.stroke();
    drawCtx.restore();

    // Pass 2: Bright Crisp Inner Core
    drawCtx.save();
    drawCtx.strokeStyle = stroke.color === "#4D3A4D" ? "#4D3A4D" : "#FFFFFF";
    drawCtx.globalAlpha = stroke.color === "#4D3A4D" ? 0.95 : 0.65;
    drawCtx.lineWidth = Math.max(2, stroke.width * 0.45);
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
    tracePath();
    drawCtx.stroke();
    drawCtx.restore();
  }

  drawCtx.restore();
}

function finishActiveStroke(now = performance.now()) {
  if (drawState.currentStroke) {
    if (drawState.currentStroke.points.length >= 2) {
      drawState.strokes.push(drawState.currentStroke);
      drawState.batchStrokes.push(drawState.currentStroke);
      drawState.pendingButterflyAt = now + BUTTERFLY_SETTLE_MS;
    } else if (drawState.currentStroke.points.length === 1) {
      drawState.strokes.push(drawState.currentStroke);
    }
    drawState.currentStroke = null;
    teleStrokes.textContent = String(drawState.strokes.length);
    renderAllStrokes();
  }
}

function undoLastStroke() {
  if (art3d.visible) exit3DArtMode();
  if (drawState.currentStroke) {
    drawState.currentStroke = null;
  } else if (drawState.strokes.length > 0) {
    const popped = drawState.strokes.pop();
    const bIdx = drawState.batchStrokes.indexOf(popped);
    if (bIdx >= 0) drawState.batchStrokes.splice(bIdx, 1);
  }
  if (drawState.batchStrokes.length === 0) drawState.pendingButterflyAt = 0;
  teleStrokes.textContent = String(drawState.strokes.length);
  renderAllStrokes();
}

function clearAllStrokes() {
  exit3DArtMode();
  drawState.currentStroke = null;
  drawState.strokes = [];
  drawState.batchStrokes = [];
  drawState.pendingButterflyAt = 0;
  teleStrokes.textContent = "0";
  renderAllStrokes();
  butterflySwarm.clear();
}

// ---------------------------------------------------------------------------
// 3D Extruded Glowing Drawing Sculpture & Dual-Hand Rotation
// ---------------------------------------------------------------------------
const drawingPivotGroup = new THREE.Group();
drawingPivotGroup.rotation.order = "YXZ";
drawingPivotGroup.visible = false;
const drawingMeshGroup = new THREE.Group();
drawingPivotGroup.add(drawingMeshGroup);

function clear3DMeshes() {
  while (drawingMeshGroup.children.length > 0) {
    const child = drawingMeshGroup.children.pop();
    child.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
    });
  }
}

function enter3DArtMode() {
  if (drawState.strokes.length === 0) return;
  clear3DMeshes();

  // Compute centroid across all drawn strokes so 3D sculpture pivots cleanly at its center
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  const worldStrokes = drawState.strokes.map((s, sIdx) => {
    const zOffset = (sIdx - (drawState.strokes.length - 1) * 0.5) * 0.045;
    const pts3 = s.points.map((p) => {
      const wp = stageUvToWorld(p.u, p.v, 0.25 + zOffset);
      if (wp.x < minX) minX = wp.x;
      if (wp.x > maxX) maxX = wp.x;
      if (wp.y < minY) minY = wp.y;
      if (wp.y > maxY) maxY = wp.y;
      return wp;
    });
    return { pts3, color: s.color, width: s.width };
  });

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const center = new THREE.Vector3(cx, cy, 0.25);

  for (const ws of worldStrokes) {
    const localPts = ws.pts3.map((p) => p.sub(center));
    if (localPts.length === 0) continue;

    const baseColor = new THREE.Color(ws.color);
    const lum = baseColor.r * 0.299 + baseColor.g * 0.587 + baseColor.b * 0.114;
    const haloColor = lum < 0.28 ? new THREE.Color("#BE5CA9") : baseColor.clone();
    const coreColor = baseColor.clone().lerp(new THREE.Color("#FFFFFF"), lum < 0.28 ? 0.32 : 0.55);

    const coreR = ws.width * 0.0042;
    const haloR = ws.width * 0.0112;
    const auraR = ws.width * 0.021;

    const coreMat = new THREE.MeshStandardMaterial({
      color: coreColor,
      emissive: haloColor,
      emissiveIntensity: 1.35,
      roughness: 0.22,
      metalness: 0.15,
    });
    const haloMat = new THREE.MeshBasicMaterial({
      color: haloColor,
      transparent: true,
      opacity: 0.52,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const auraMat = new THREE.MeshBasicMaterial({
      color: haloColor,
      transparent: true,
      opacity: 0.18,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const strokeGroup = new THREE.Group();
    if (localPts.length === 1) {
      const p = localPts[0];
      const c = new THREE.Mesh(new THREE.SphereGeometry(coreR * 1.4, 12, 10), coreMat);
      const h = new THREE.Mesh(new THREE.SphereGeometry(haloR * 1.4, 12, 10), haloMat);
      const a = new THREE.Mesh(new THREE.SphereGeometry(auraR * 1.4, 12, 10), auraMat);
      c.position.copy(p);
      h.position.copy(p);
      a.position.copy(p);
      strokeGroup.add(a, h, c);
    } else {
      // Dedup nearly identical points so TubeGeometry never sees zero-length segments
      const clean = [localPts[0]];
      for (let i = 1; i < localPts.length; i += 1) {
        if (localPts[i].distanceTo(clean[clean.length - 1]) > 0.004) {
          clean.push(localPts[i]);
        }
      }
      if (clean.length === 1) continue;

      const curve =
        clean.length === 2
          ? new THREE.LineCurve3(clean[0], clean[1])
          : new THREE.CatmullRomCurve3(clean, false, "catmullrom", 0.5);
      const segs = clean.length === 2 ? 4 : Math.min(200, Math.max(8, clean.length * 2));

      const coreMesh = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, coreR, 8, false), coreMat);
      const haloMesh = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, haloR, 6, false), haloMat);
      const auraMesh = new THREE.Mesh(
        new THREE.TubeGeometry(curve, Math.max(6, Math.floor(segs * 0.65)), auraR, 5, false),
        auraMat
      );
      strokeGroup.add(auraMesh, haloMesh, coreMesh);
    }

    drawingMeshGroup.add(strokeGroup);
  }

  drawingPivotGroup.position.copy(center);
  drawingPivotGroup.rotation.set(0, 0, 0);
  drawingPivotGroup.scale.setScalar(1);
  drawingPivotGroup.visible = true;

  art3d.visible = true;
  art3d.basePosX = center.x;
  art3d.basePosY = center.y;
  art3d.baseRotX = 0;
  art3d.baseRotY = 0;
  art3d.baseRotZ = 0;
  art3d.baseScale = 1;
  art3d.targetPos.copy(center);
  art3d.targetRotX = 0;
  art3d.targetRotY = 0;
  art3d.targetRotZ = 0;
  art3d.targetScale = 1;

  drawCanvas.style.visibility = "hidden";
}

function exit3DArtMode() {
  art3d.active = false;
  art3d.visible = false;
  art3d.streak = 0;
  art3d.dropGrace = 0;
  art3d.leftPx = null;
  art3d.rightPx = null;
  drawingPivotGroup.visible = false;
  clear3DMeshes();
  drawCanvas.style.visibility = "visible";
  updateStateUi();
}

function distPointToSegment(px, py, ax, ay, bx, by) {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  if (lenSq < 1e-4) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / lenSq));
  const cx = ax + abx * t;
  const cy = ay + aby * t;
  return Math.hypot(px - cx, py - cy);
}

/**
 * Erases only the stroke portions touched by the swept palm circle,
 * splitting intact segments cleanly and emitting chalkboard dust.
 */
function eraseStrokesAlongSweep(ax, ay, bx, by, radiusPx, stageW, stageH) {
  if (drawState.strokes.length === 0) return false;

  const minX = Math.min(ax, bx) - radiusPx - 24;
  const maxX = Math.max(ax, bx) + radiusPx + 24;
  const minY = Math.min(ay, by) - radiusPx - 24;
  const maxY = Math.max(ay, by) + radiusPx + 24;

  const nextStrokes = [];
  let erasedAny = false;
  let dustQuota = 18;

  for (const stroke of drawState.strokes) {
    const pts = stroke.points;
    if (!pts || pts.length === 0) continue;

    let sMinX = Infinity;
    let sMaxX = -Infinity;
    let sMinY = Infinity;
    let sMaxY = -Infinity;
    for (const p of pts) {
      const px = p.u * stageW;
      const py = p.v * stageH;
      if (px < sMinX) sMinX = px;
      if (px > sMaxX) sMaxX = px;
      if (py < sMinY) sMinY = py;
      if (py > sMaxY) sMaxY = py;
    }

    if (sMaxX < minX || sMinX > maxX || sMaxY < minY || sMinY > maxY) {
      nextStrokes.push(stroke);
      continue;
    }

    const dense = [];
    for (let i = 0; i < pts.length; i += 1) {
      const curr = pts[i];
      if (i === 0) {
        dense.push(curr);
        continue;
      }
      const prev = pts[i - 1];
      const segPx = Math.hypot((curr.u - prev.u) * stageW, (curr.v - prev.v) * stageH);
      const steps = Math.min(24, Math.ceil(segPx / 5));
      for (let s = 1; s <= steps; s += 1) {
        const t = s / steps;
        dense.push({
          u: prev.u + (curr.u - prev.u) * t,
          v: prev.v + (curr.v - prev.v) * t,
        });
      }
    }

    const hitRadius = radiusPx + stroke.width * 0.35;
    let activeRun = [];

    for (const pt of dense) {
      const px = pt.u * stageW;
      const py = pt.v * stageH;
      const d = distPointToSegment(px, py, ax, ay, bx, by);
      if (d <= hitRadius) {
        erasedAny = true;
        if (dustQuota > 0 && Math.random() < 0.45) {
          chalkDust.emit(stageUvToWorld(pt.u, pt.v, 0.2), stroke.color);
          dustQuota -= 1;
        }
        if (activeRun.length >= 2) {
          nextStrokes.push({
            points: activeRun,
            color: stroke.color,
            width: stroke.width,
          });
        }
        activeRun = [];
      } else {
        activeRun.push(pt);
      }
    }

    if (activeRun.length >= 2 || (dense.length === 1 && activeRun.length === 1)) {
      nextStrokes.push({
        points: activeRun,
        color: stroke.color,
        width: stroke.width,
      });
    }
  }

  if (erasedAny) {
    drawState.strokes = nextStrokes;
    const validSet = new Set(nextStrokes);
    drawState.batchStrokes = drawState.batchStrokes.filter((s) => validSet.has(s));
    if (drawState.batchStrokes.length === 0) {
      drawState.pendingButterflyAt = 0;
    }
    teleStrokes.textContent = String(drawState.strokes.length);
    renderAllStrokes();
  }

  return erasedAny;
}

// ---------------------------------------------------------------------------
// 3D Iridescent Butterfly Swarm (Spawns automatically when drawing finishes)
// ---------------------------------------------------------------------------
function createButterflyWingTexture(variant = 0) {
  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");

  ctx.clearRect(0, 0, size, size);

  const grad = ctx.createRadialGradient(20, 128, 10, 140, 120, 200);
  if (variant === 0) {
    grad.addColorStop(0, "rgba(77, 58, 77, 0.96)");
    grad.addColorStop(0.35, "rgba(190, 92, 169, 0.95)");
    grad.addColorStop(0.72, "rgba(213, 156, 197, 0.92)");
    grad.addColorStop(1, "rgba(255, 165, 130, 0.95)");
  } else {
    grad.addColorStop(0, "rgba(77, 58, 77, 0.96)");
    grad.addColorStop(0.35, "rgba(232, 116, 97, 0.94)");
    grad.addColorStop(0.72, "rgba(213, 156, 197, 0.92)");
    grad.addColorStop(1, "rgba(34, 211, 238, 0.92)");
  }

  ctx.fillStyle = grad;

  ctx.beginPath();
  ctx.moveTo(4, 126);
  ctx.bezierCurveTo(38, 32, 185, 12, 236, 48);
  ctx.bezierCurveTo(246, 96, 188, 134, 6, 138);
  ctx.closePath();
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(4, 134);
  ctx.bezierCurveTo(132, 134, 196, 166, 164, 224);
  ctx.bezierCurveTo(126, 248, 36, 224, 4, 144);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = "rgba(77, 58, 77, 0.55)";
  ctx.lineWidth = 3;
  const veins = [
    [6, 126, 195, 58],
    [6, 128, 212, 92],
    [6, 132, 162, 118],
    [6, 138, 146, 186],
    [6, 140, 102, 216],
  ];
  for (const [x1, y1, x2, y2] of veins) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.quadraticCurveTo((x1 + x2) * 0.5, (y1 + y2) * 0.48, x2, y2);
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
  const spots = [
    [212, 56, 6],
    [214, 82, 5],
    [192, 104, 4],
    [146, 205, 5],
    [114, 218, 4],
  ];
  for (const [sx, sy, sr] of spots) {
    ctx.beginPath();
    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

class ButterflySwarm {
  constructor(parentScene, spriteTex) {
    this.group = new THREE.Group();
    parentScene.add(this.group);

    this.wingMats = [
      new THREE.MeshBasicMaterial({
        map: createButterflyWingTexture(0),
        transparent: true,
        opacity: 0.96,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
      new THREE.MeshBasicMaterial({
        map: createButterflyWingTexture(1),
        transparent: true,
        opacity: 0.96,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    ];

    this.bodyMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#4D3A4D"),
      roughness: 0.35,
      metalness: 0.3,
    });

    this.wingGeo = new THREE.PlaneGeometry(0.24, 0.24);
    this.wingGeo.translate(0.12, 0, 0);

    this.bodyGeo = new THREE.CapsuleGeometry(0.014, 0.11, 4, 8);
    this.bodyGeo.rotateX(Math.PI * 0.5);

    this.butterflies = [];
    this.maxButterflies = 28;

    this.dustCount = 240;
    this.dustPos = new Float32Array(this.dustCount * 3);
    this.dustVel = new Float32Array(this.dustCount * 3);
    this.dustLife = new Float32Array(this.dustCount);
    this.dustCol = new Float32Array(this.dustCount * 3);
    const palette = [
      new THREE.Color("#BE5CA9"),
      new THREE.Color("#D59CC5"),
      new THREE.Color("#E87461"),
      new THREE.Color("#FFFFFF"),
    ];
    for (let i = 0; i < this.dustCount; i += 1) {
      const c = palette[i % palette.length];
      this.dustCol[i * 3] = c.r;
      this.dustCol[i * 3 + 1] = c.g;
      this.dustCol[i * 3 + 2] = c.b;
      this.dustPos[i * 3 + 1] = 999;
    }
    this.dustGeo = new THREE.BufferGeometry();
    this.dustGeo.setAttribute("position", new THREE.BufferAttribute(this.dustPos, 3));
    this.dustGeo.setAttribute("color", new THREE.BufferAttribute(this.dustCol, 3));
    this.dustMat = new THREE.PointsMaterial({
      size: 0.065,
      map: spriteTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.dustPoints = new THREE.Points(this.dustGeo, this.dustMat);
    this.dustPoints.frustumCulled = false;
    this.group.add(this.dustPoints);
    this.dustCursor = 0;
  }

  emitDust(pos, count = 4) {
    for (let k = 0; k < count; k += 1) {
      const i = this.dustCursor;
      this.dustCursor = (this.dustCursor + 1) % this.dustCount;
      this.dustPos[i * 3] = pos.x + (Math.random() - 0.5) * 0.08;
      this.dustPos[i * 3 + 1] = pos.y + (Math.random() - 0.5) * 0.08;
      this.dustPos[i * 3 + 2] = pos.z + (Math.random() - 0.5) * 0.08;
      this.dustVel[i * 3] = (Math.random() - 0.5) * 0.45;
      this.dustVel[i * 3 + 1] = 0.15 + Math.random() * 0.4;
      this.dustVel[i * 3 + 2] = (Math.random() - 0.5) * 0.45;
      this.dustLife[i] = 1.0;
    }
  }

  spawnFromStrokes(strokes) {
    const allPts = [];
    for (const s of strokes) {
      for (const p of s.points) allPts.push(p);
    }
    if (allPts.length === 0) return;

    const spawnCount = Math.min(14, Math.max(8, Math.round(allPts.length / 8)));
    for (let i = 0; i < spawnCount; i += 1) {
      if (this.butterflies.length >= this.maxButterflies) {
        const oldest = this.butterflies.shift();
        this.group.remove(oldest.mesh);
      }

      const sample = allPts[Math.floor((i / spawnCount) * allPts.length)];
      const spawnZ = 0.15 + Math.random() * 0.5;
      const worldStart = stageUvToWorld(sample.u, sample.v, spawnZ);

      const mesh = new THREE.Group();
      mesh.add(new THREE.Mesh(this.bodyGeo, this.bodyMat));

      const mat = this.wingMats[i % this.wingMats.length].clone();
      const wingR = new THREE.Mesh(this.wingGeo, mat);
      wingR.rotation.x = Math.PI * 0.5;

      const wingL = new THREE.Mesh(this.wingGeo, mat);
      wingL.rotation.x = Math.PI * 0.5;
      wingL.scale.x = -1;

      const pivotR = new THREE.Group();
      pivotR.add(wingR);
      const pivotL = new THREE.Group();
      pivotL.add(wingL);

      mesh.add(pivotL, pivotR);
      mesh.position.copy(worldStart);
      mesh.scale.setScalar(0.01);
      this.group.add(mesh);

      const angle = Math.random() * Math.PI * 2;
      const baseScale = 0.72 + Math.random() * 0.58;
      this.butterflies.push({
        mesh,
        pivotL,
        pivotR,
        mat,
        age: 0,
        lifetime: 7.5 + Math.random() * 2.5,
        phase: Math.random() * Math.PI * 2,
        flapSpeed: 12 + Math.random() * 5,
        baseScale,
        vel: new THREE.Vector3(
          Math.cos(angle) * (0.35 + Math.random() * 0.45),
          0.35 + Math.random() * 0.45,
          (Math.random() - 0.5) * 0.45
        ),
        wanderSeed: Math.random() * 100,
      });

      this.emitDust(worldStart, 10);
    }
  }

  clear() {
    for (const b of this.butterflies) {
      this.group.remove(b.mesh);
    }
    this.butterflies = [];
  }

  update(dt, t) {
    for (let i = this.butterflies.length - 1; i >= 0; i -= 1) {
      const b = this.butterflies[i];
      b.age += dt;
      if (b.age >= b.lifetime) {
        this.group.remove(b.mesh);
        this.butterflies.splice(i, 1);
        continue;
      }

      const sw = b.wanderSeed;
      b.vel.x += Math.sin(t * 1.9 + sw) * 0.75 * dt;
      b.vel.y += (Math.cos(t * 2.3 + sw) * 0.55 + 0.08) * dt;
      b.vel.z += Math.sin(t * 1.5 + sw * 1.3) * 0.65 * dt;

      if (Math.abs(b.mesh.position.x) > 2.4) b.vel.x -= Math.sign(b.mesh.position.x) * 1.2 * dt;
      if (b.mesh.position.y > 1.7) b.vel.y -= 1.0 * dt;
      if (b.mesh.position.y < -1.4) b.vel.y += 1.2 * dt;
      if (b.mesh.position.z > 1.8 || b.mesh.position.z < -0.6) b.vel.z *= 0.92;

      b.vel.clampLength(0.25, 1.15);
      b.mesh.position.addScaledVector(b.vel, dt);

      const lookTarget = b.mesh.position.clone().add(b.vel);
      b.mesh.lookAt(lookTarget);
      b.mesh.rotateX(0.32);

      const flap = Math.sin(t * b.flapSpeed + b.phase) * 0.95 + 0.15;
      b.pivotR.rotation.z = flap;
      b.pivotL.rotation.z = -flap;

      const fadeIn = Math.min(1, b.age / 0.35);
      const fadeOut = Math.min(1, (b.lifetime - b.age) / 1.1);
      b.mesh.scale.setScalar(b.baseScale * fadeIn * (0.4 + 0.6 * fadeOut));
      b.mat.opacity = 0.95 * fadeIn * fadeOut;

      if (Math.random() < 0.25) {
        this.emitDust(b.mesh.position, 1);
      }
    }

    let dustDirty = false;
    for (let i = 0; i < this.dustCount; i += 1) {
      if (this.dustLife[i] > 0) {
        this.dustLife[i] -= dt * 0.85;
        this.dustPos[i * 3] += this.dustVel[i * 3] * dt;
        this.dustPos[i * 3 + 1] += this.dustVel[i * 3 + 1] * dt;
        this.dustPos[i * 3 + 2] += this.dustVel[i * 3 + 2] * dt;
        if (this.dustLife[i] <= 0) {
          this.dustPos[i * 3 + 1] = 999;
        }
        dustDirty = true;
      }
    }
    if (dustDirty) {
      this.dustGeo.attributes.position.needsUpdate = true;
    }
  }
}

// ---------------------------------------------------------------------------
// Procedural Textures for 3D Earth & Particles
// ---------------------------------------------------------------------------
function hash2(x, y) {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise2(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm3(x, y, z, octaves = 5) {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i += 1) {
    const n1 = valueNoise2(x * freq + z * 1.7, y * freq - z * 1.3);
    const n2 = valueNoise2(y * freq - x * 0.9, z * freq + x * 1.1);
    sum += amp * ((n1 + n2) * 0.5);
    freq *= 2.05;
    amp *= 0.5;
  }
  return sum;
}

function createEarthTextures() {
  const w = 1024;
  const h = 512;

  const colorCanvas = document.createElement("canvas");
  colorCanvas.width = w;
  colorCanvas.height = h;
  const cCtx = colorCanvas.getContext("2d");
  const cImg = cCtx.createImageData(w, h);

  const roughCanvas = document.createElement("canvas");
  roughCanvas.width = w;
  roughCanvas.height = h;
  const rCtx = roughCanvas.getContext("2d");
  const rImg = rCtx.createImageData(w, h);

  const cloudCanvas = document.createElement("canvas");
  cloudCanvas.width = w;
  cloudCanvas.height = h;
  const clCtx = cloudCanvas.getContext("2d");
  const clImg = clCtx.createImageData(w, h);

  for (let py = 0; py < h; py += 1) {
    const v = py / (h - 1);
    const lat = (0.5 - v) * Math.PI;
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);
    const absLat = Math.abs(v - 0.5) * 2;

    for (let px = 0; px < w; px += 1) {
      const u = px / w;
      const lon = u * Math.PI * 2;
      const sx = cosLat * Math.cos(lon);
      const sy = sinLat;
      const sz = cosLat * Math.sin(lon);

      const continent = fbm3(sx * 1.9 + 3.1, sy * 1.9 + 1.4, sz * 1.9 + 2.2, 5);
      const detail = fbm3(sx * 6.5 + 8.0, sy * 6.5 + 2.0, sz * 6.5 + 4.0, 4);
      const elevation = continent * 0.82 + detail * 0.18;

      const idx = (py * w + px) * 4;
      const iceThreshold = 0.82 - detail * 0.08;

      if (absLat > iceThreshold) {
        cImg.data[idx] = 232;
        cImg.data[idx + 1] = 242;
        cImg.data[idx + 2] = 250;
        cImg.data[idx + 3] = 255;
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = 185;
        rImg.data[idx + 3] = 255;
      } else if (elevation < 0.515) {
        const depth = Math.max(0, Math.min(1, (0.515 - elevation) / 0.22));
        cImg.data[idx] = Math.round(18 - depth * 12);
        cImg.data[idx + 1] = Math.round(108 - depth * 64);
        cImg.data[idx + 2] = Math.round(178 - depth * 72);
        cImg.data[idx + 3] = 255;
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = 55;
        rImg.data[idx + 3] = 255;
      } else {
        const hNorm = Math.min(1, (elevation - 0.515) / 0.25);
        const moisture = fbm3(sx * 3.4 + 14.0, sy * 3.4 + 5.0, sz * 3.4 + 9.0, 3);
        let r = 42;
        let g = 128;
        let b = 74;

        if (hNorm > 0.65) {
          r = 128 + hNorm * 68;
          g = 122 + hNorm * 68;
          b = 118 + hNorm * 72;
        } else if (absLat < 0.42 && moisture < 0.46) {
          r = 178 - hNorm * 30;
          g = 148 - hNorm * 30;
          b = 96 - hNorm * 22;
        } else {
          r = 34 + hNorm * 45;
          g = 112 + moisture * 44;
          b = 64 + hNorm * 24;
        }

        cImg.data[idx] = Math.min(255, Math.round(r));
        cImg.data[idx + 1] = Math.min(255, Math.round(g));
        cImg.data[idx + 2] = Math.min(255, Math.round(b));
        cImg.data[idx + 3] = 255;
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = 215;
        rImg.data[idx + 3] = 255;
      }

      const cloudN = fbm3(sx * 3.8 + 20.0, sy * 2.9 + 11.0, sz * 3.8 + 6.0, 4);
      const cloudAlpha = Math.max(0, Math.min(1, (cloudN - 0.50) * 3.1));
      clImg.data[idx] = 242;
      clImg.data[idx + 1] = 248;
      clImg.data[idx + 2] = 255;
      clImg.data[idx + 3] = Math.round(cloudAlpha * 215);
    }
  }

  cCtx.putImageData(cImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);
  clCtx.putImageData(clImg, 0, 0);

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;

  const cloudMap = new THREE.CanvasTexture(cloudCanvas);
  cloudMap.colorSpace = THREE.SRGBColorSpace;
  cloudMap.wrapS = THREE.RepeatWrapping;

  return { map, roughnessMap, cloudMap };
}

function createParticleSpriteTexture() {
  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, "rgba(255, 255, 255, 1)");
  g.addColorStop(0.28, "rgba(255, 240, 255, 0.85)");
  g.addColorStop(0.65, "rgba(190, 92, 169, 0.28)");
  g.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(c);
}

// ---------------------------------------------------------------------------
// 3D Object Builders (Earth, Procedural AI Robot, Shaders & Magic FX)
// ---------------------------------------------------------------------------
function buildEarthGroup(textures) {
  const group = new THREE.Group();

  const earthGeo = new THREE.SphereGeometry(0.62, 64, 48);
  const earthMat = new THREE.MeshStandardMaterial({
    map: textures.map,
    roughnessMap: textures.roughnessMap,
    roughness: 0.85,
    metalness: 0.08,
  });
  const earthMesh = new THREE.Mesh(earthGeo, earthMat);
  earthMesh.rotation.z = THREE.MathUtils.degToRad(23.4);
  group.add(earthMesh);

  const cloudGeo = new THREE.SphereGeometry(0.642, 48, 36);
  const cloudMat = new THREE.MeshStandardMaterial({
    map: textures.cloudMap,
    transparent: true,
    opacity: 0.86,
    depthWrite: false,
    roughness: 0.9,
  });
  const cloudMesh = new THREE.Mesh(cloudGeo, cloudMat);
  earthMesh.add(cloudMesh);

  const atmoGeo = new THREE.SphereGeometry(0.695, 48, 36);
  const atmoMat = new THREE.ShaderMaterial({
    uniforms: {
      uColorInner: { value: new THREE.Color("#22d3ee") },
      uColorOuter: { value: new THREE.Color("#BE5CA9") },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewPos;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uColorInner;
      uniform vec3 uColorOuter;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      void main() {
        vec3 viewDir = normalize(vViewPos);
        float fresnel = pow(1.0 - max(0.0, dot(vNormal, viewDir)), 2.8);
        vec3 col = mix(uColorInner, uColorOuter, fresnel * 0.45);
        gl_FragColor = vec4(col, fresnel * 0.9);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.FrontSide,
  });
  group.add(new THREE.Mesh(atmoGeo, atmoMat));

  const ringGeo = new THREE.RingGeometry(0.84, 0.885, 96);
  const ringMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColorA: { value: new THREE.Color("#22d3ee") },
      uColorB: { value: new THREE.Color("#BE5CA9") },
    },
    vertexShader: `
      varying vec3 vPos;
      void main() {
        vPos = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      varying vec3 vPos;
      void main() {
        float angle = atan(vPos.y, vPos.x);
        float wave = 0.5 + 0.5 * sin(angle * 4.0 - uTime * 2.6);
        float pulse = 0.55 + 0.45 * sin(angle * 2.0 + uTime * 1.4);
        vec3 col = mix(uColorA, uColorB, wave * 0.65);
        gl_FragColor = vec4(col, pulse * 0.62);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ringMesh = new THREE.Mesh(ringGeo, ringMat);
  ringMesh.rotation.x = THREE.MathUtils.degToRad(72);
  ringMesh.rotation.y = THREE.MathUtils.degToRad(18);
  group.add(ringMesh);

  const orbitCount = 96;
  const orbitPos = new Float32Array(orbitCount * 3);
  const orbitCol = new Float32Array(orbitCount * 3);
  const c1 = new THREE.Color("#22d3ee");
  const c2 = new THREE.Color("#BE5CA9");
  const c3 = new THREE.Color("#D59CC5");

  for (let i = 0; i < orbitCount; i += 1) {
    const a = (i / orbitCount) * Math.PI * 2;
    const rad = 0.80 + (i % 7) * 0.032;
    const tilt = ((i % 5) - 2) * 0.055;
    orbitPos[i * 3] = Math.cos(a) * rad;
    orbitPos[i * 3 + 1] = tilt;
    orbitPos[i * 3 + 2] = Math.sin(a) * rad;

    const pick = i % 3 === 0 ? c1 : i % 3 === 1 ? c2 : c3;
    orbitCol[i * 3] = pick.r;
    orbitCol[i * 3 + 1] = pick.g;
    orbitCol[i * 3 + 2] = pick.b;
  }
  const orbitGeo = new THREE.BufferGeometry();
  orbitGeo.setAttribute("position", new THREE.BufferAttribute(orbitPos, 3));
  orbitGeo.setAttribute("color", new THREE.BufferAttribute(orbitCol, 3));
  const orbitMat = new THREE.PointsMaterial({
    size: 0.034,
    vertexColors: true,
    transparent: true,
    opacity: 0.88,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const orbitPoints = new THREE.Points(orbitGeo, orbitMat);
  orbitPoints.rotation.z = THREE.MathUtils.degToRad(16);
  group.add(orbitPoints);

  group.userData = {
    earthMesh,
    cloudMesh,
    ringMesh,
    ringMat,
    atmoMat,
    orbitPoints,
  };
  return group;
}

function buildRobotGroup() {
  const root = new THREE.Group();

  const silverMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#e3e7f0"),
    metalness: 0.78,
    roughness: 0.22,
  });
  const violetMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#7B4B94"),
    metalness: 0.55,
    roughness: 0.28,
  });
  const darkTrimMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#362836"),
    metalness: 0.65,
    roughness: 0.35,
  });
  const visorMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#140F16"),
    metalness: 0.3,
    roughness: 0.08,
  });
  const cyanGlowMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#22d3ee"),
    emissive: new THREE.Color("#22d3ee"),
    emissiveIntensity: 2.2,
    roughness: 0.2,
  });
  const sunsetGlowMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color("#BE5CA9"),
    emissive: new THREE.Color("#BE5CA9"),
    emissiveIntensity: 1.6,
    roughness: 0.25,
  });

  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.36, 0);

  const headShell = new THREE.Mesh(new THREE.SphereGeometry(0.28, 36, 28), silverMat);
  headShell.scale.set(1.12, 0.94, 0.98);
  headGroup.add(headShell);

  const crest = new THREE.Mesh(
    new THREE.TorusGeometry(0.29, 0.028, 16, 48, Math.PI),
    violetMat
  );
  crest.position.y = 0.02;
  headGroup.add(crest);

  const visor = new THREE.Mesh(
    new THREE.SphereGeometry(
      0.245,
      32,
      24,
      Math.PI * 0.5 - Math.PI * 0.36,
      Math.PI * 0.72,
      Math.PI * 0.28,
      Math.PI * 0.44
    ),
    visorMat
  );
  visor.position.set(0, -0.01, 0.048);
  visor.scale.set(1.06, 0.92, 0.95);
  headGroup.add(visor);

  const eyeGeo = new THREE.CapsuleGeometry(0.028, 0.038, 8, 16);
  const leftEye = new THREE.Mesh(eyeGeo, cyanGlowMat);
  leftEye.position.set(-0.088, 0.015, 0.258);
  const rightEye = new THREE.Mesh(eyeGeo, cyanGlowMat);
  rightEye.position.set(0.088, 0.015, 0.258);
  headGroup.add(leftEye, rightEye);

  for (const side of [-1, 1]) {
    const ear = new THREE.Mesh(
      new THREE.CylinderGeometry(0.068, 0.068, 0.055, 24),
      violetMat
    );
    ear.rotation.z = Math.PI * 0.5;
    ear.position.set(side * 0.31, 0, 0);
    headGroup.add(ear);

    const stem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.01, 0.014, 0.14, 12),
      silverMat
    );
    stem.position.set(side * 0.18, 0.26, -0.02);
    stem.rotation.z = -side * 0.25;
    headGroup.add(stem);

    const tip = new THREE.Mesh(new THREE.SphereGeometry(0.026, 16, 16), cyanGlowMat);
    tip.position.set(side * 0.20, 0.33, -0.02);
    headGroup.add(tip);
  }

  root.add(headGroup);

  const bodyGroup = new THREE.Group();
  bodyGroup.position.set(0, -0.06, 0);

  const neck = new THREE.Mesh(
    new THREE.CylinderGeometry(0.075, 0.095, 0.12, 20),
    darkTrimMat
  );
  neck.position.y = 0.21;
  bodyGroup.add(neck);

  const torso = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.21, 0.18, 16, 28),
    silverMat
  );
  torso.scale.set(1.06, 1.0, 0.88);
  bodyGroup.add(torso);

  const armor = new THREE.Mesh(
    new THREE.CylinderGeometry(0.225, 0.19, 0.18, 28),
    violetMat
  );
  armor.position.y = 0.07;
  armor.scale.set(1.04, 1, 0.88);
  bodyGroup.add(armor);

  const coreOuter = new THREE.Mesh(
    new THREE.TorusGeometry(0.066, 0.014, 14, 32),
    cyanGlowMat
  );
  coreOuter.position.set(0, 0.05, 0.185);
  const coreCenter = new THREE.Mesh(
    new THREE.SphereGeometry(0.036, 18, 18),
    sunsetGlowMat
  );
  coreCenter.position.set(0, 0.05, 0.185);
  bodyGroup.add(coreOuter, coreCenter);

  const skirt = new THREE.Mesh(
    new THREE.CylinderGeometry(0.16, 0.11, 0.11, 24),
    darkTrimMat
  );
  skirt.position.y = -0.24;
  bodyGroup.add(skirt);

  const thrusterRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.145, 0.016, 14, 36),
    cyanGlowMat
  );
  thrusterRing.rotation.x = Math.PI * 0.5;
  thrusterRing.position.y = -0.31;
  bodyGroup.add(thrusterRing);

  const leftArm = new THREE.Group();
  leftArm.position.set(-0.28, 0.06, 0);
  const rightArm = new THREE.Group();
  rightArm.position.set(0.28, 0.06, 0);

  for (const [arm, side] of [
    [leftArm, -1],
    [rightArm, 1],
  ]) {
    const shoulder = new THREE.Mesh(new THREE.SphereGeometry(0.065, 18, 18), violetMat);
    const forearm = new THREE.Mesh(new THREE.CapsuleGeometry(0.048, 0.14, 10, 18), silverMat);
    forearm.position.set(side * 0.02, -0.14, 0.02);
    forearm.rotation.z = side * 0.18;
    const handPad = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), darkTrimMat);
    handPad.position.set(side * 0.04, -0.25, 0.03);
    const palmGlow = new THREE.Mesh(new THREE.SphereGeometry(0.026, 12, 12), cyanGlowMat);
    palmGlow.position.set(side * 0.04, -0.26, 0.06);
    arm.add(shoulder, forearm, handPad, palmGlow);
  }

  bodyGroup.add(leftArm, rightArm);
  root.add(bodyGroup);

  root.userData = {
    headGroup,
    leftEye,
    rightEye,
    leftArm,
    rightArm,
    thrusterRing,
    coreCenter,
    nextBlinkAt: 2.0,
    blinkProgress: 0,
  };
  return root;
}

function buildHandOrb() {
  const group = new THREE.Group();

  const orbMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0 },
      uColA: { value: new THREE.Color("#E87461") },
      uColB: { value: new THREE.Color("#BE5CA9") },
      uColC: { value: new THREE.Color("#4D3A4D") },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewPos;
      varying vec3 vLocal;
      void main() {
        vLocal = position;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mv.xyz;
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uOpacity;
      uniform vec3 uColA;
      uniform vec3 uColB;
      uniform vec3 uColC;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      varying vec3 vLocal;
      void main() {
        vec3 viewDir = normalize(vViewPos);
        float fres = pow(1.0 - max(0.0, dot(vNormal, viewDir)), 1.9);
        float swirl = 0.5 + 0.5 * sin(vLocal.x * 9.0 + uTime * 4.2) * cos(vLocal.y * 9.0 - uTime * 3.1);
        vec3 col = mix(uColC, uColB, swirl);
        col = mix(col, uColA, fres);
        float alpha = (0.28 + fres * 0.72) * uOpacity;
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  group.add(new THREE.Mesh(new THREE.SphereGeometry(0.36, 32, 24), orbMat));

  const ringMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color("#D59CC5"),
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const orbRing = new THREE.Mesh(new THREE.RingGeometry(0.42, 0.455, 64), ringMat);
  group.add(orbRing);

  group.visible = false;
  group.userData = { orbMat, ringMat, orbRing };
  return group;
}

function buildEmergeBurstFx() {
  const group = new THREE.Group();

  const shockMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color("#22d3ee"),
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const shockRing = new THREE.Mesh(new THREE.RingGeometry(0.28, 0.36, 64), shockMat);
  group.add(shockRing);

  const shockMat2 = new THREE.MeshBasicMaterial({
    color: new THREE.Color("#BE5CA9"),
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const shockRing2 = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.27, 64), shockMat2);
  group.add(shockRing2);

  const raysGroup = new THREE.Group();
  const rayMat = new THREE.ShaderMaterial({
    uniforms: {
      uAlpha: { value: 0 },
      uColorA: { value: new THREE.Color("#D59CC5") },
      uColorB: { value: new THREE.Color("#BE5CA9") },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uAlpha;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      varying vec2 vUv;
      void main() {
        float radialFade = (1.0 - vUv.y);
        float edgeFade = sin(vUv.x * 3.14159265);
        vec3 col = mix(uColorB, uColorA, vUv.y);
        gl_FragColor = vec4(col, radialFade * edgeFade * uAlpha);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  for (let i = 0; i < 8; i += 1) {
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 1.35), rayMat);
    plane.geometry.translate(0, 0.675, 0);
    plane.rotation.z = (i / 8) * Math.PI * 2;
    plane.rotation.x = ((i % 3) - 1) * 0.28;
    raysGroup.add(plane);
  }
  group.add(raysGroup);

  group.visible = false;
  group.userData = { shockRing, shockMat, shockRing2, shockMat2, raysGroup, rayMat };
  return group;
}

class MagicParticleSystem {
  constructor(spriteTex, count = 520) {
    this.count = count;
    this.active = false;
    this.mode = "burst";
    this.elapsed = 0;
    this.duration = 0.7;

    this.positions = new Float32Array(count * 3);
    this.velocities = new Float32Array(count * 3);
    this.starts = new Float32Array(count * 3);
    this.colors = new Float32Array(count * 3);

    const palette = [
      new THREE.Color("#E87461"),
      new THREE.Color("#BE5CA9"),
      new THREE.Color("#D59CC5"),
      new THREE.Color("#22d3ee"),
    ];

    for (let i = 0; i < count; i += 1) {
      const col = palette[i % palette.length];
      this.colors[i * 3] = col.r;
      this.colors[i * 3 + 1] = col.g;
      this.colors[i * 3 + 2] = col.b;
    }

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute("color", new THREE.BufferAttribute(this.colors, 3));

    this.material = new THREE.PointsMaterial({
      size: 0.085,
      map: spriteTex,
      vertexColors: true,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.visible = false;
    this.points.frustumCulled = false;
  }

  triggerBurst(origin) {
    this.active = true;
    this.mode = "burst";
    this.elapsed = 0;
    this.duration = 0.85;
    this.points.position.copy(origin);
    this.points.visible = true;

    for (let i = 0; i < this.count; i += 1) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const speed = 1.4 + Math.random() * 2.8;

      this.positions[i * 3] = (Math.random() - 0.5) * 0.08;
      this.positions[i * 3 + 1] = (Math.random() - 0.5) * 0.08;
      this.positions[i * 3 + 2] = (Math.random() - 0.5) * 0.08;

      this.velocities[i * 3] = Math.sin(phi) * Math.cos(theta) * speed;
      this.velocities[i * 3 + 1] = Math.sin(phi) * Math.sin(theta) * speed + 0.35;
      this.velocities[i * 3 + 2] = Math.cos(phi) * speed * 0.6;
    }
    this.geometry.attributes.position.needsUpdate = true;
  }

  triggerCollapse(origin, radius = 0.72) {
    this.active = true;
    this.mode = "collapse";
    this.elapsed = 0;
    this.duration = COLLAPSE_DURATION_S;
    this.points.position.copy(origin);
    this.points.visible = true;

    for (let i = 0; i < this.count; i += 1) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = radius * (0.45 + Math.random() * 0.75);

      const sx = Math.sin(phi) * Math.cos(theta) * r;
      const sy = Math.sin(phi) * Math.sin(theta) * r;
      const sz = Math.cos(phi) * r;

      this.starts[i * 3] = sx;
      this.starts[i * 3 + 1] = sy;
      this.starts[i * 3 + 2] = sz;

      this.positions[i * 3] = sx;
      this.positions[i * 3 + 1] = sy;
      this.positions[i * 3 + 2] = sz;
    }
    this.geometry.attributes.position.needsUpdate = true;
  }

  update(dt, targetOrigin) {
    if (!this.active) return;
    this.elapsed += dt;
    const t = Math.min(1, this.elapsed / this.duration);

    if (targetOrigin) {
      this.points.position.lerp(targetOrigin, 0.35);
    }

    if (this.mode === "burst") {
      const drag = Math.pow(0.18, dt);
      for (let i = 0; i < this.count; i += 1) {
        this.positions[i * 3] += this.velocities[i * 3] * dt;
        this.positions[i * 3 + 1] += this.velocities[i * 3 + 1] * dt;
        this.positions[i * 3 + 2] += this.velocities[i * 3 + 2] * dt;
        this.velocities[i * 3] *= drag;
        this.velocities[i * 3 + 1] *= drag;
        this.velocities[i * 3 + 2] *= drag;
      }
      this.material.opacity = (1 - t) * (1 - t);
    } else {
      const easeIn = t * t;
      const swirlAngle = t * Math.PI * 2.6;
      const cosA = Math.cos(swirlAngle);
      const sinA = Math.sin(swirlAngle);
      const shrink = 1 - easeIn;

      for (let i = 0; i < this.count; i += 1) {
        const sx = this.starts[i * 3];
        const sy = this.starts[i * 3 + 1];
        const sz = this.starts[i * 3 + 2];
        const rx = sx * cosA - sz * sinA;
        const rz = sx * sinA + sz * cosA;
        this.positions[i * 3] = rx * shrink;
        this.positions[i * 3 + 1] = sy * shrink;
        this.positions[i * 3 + 2] = rz * shrink;
      }
      this.material.opacity = Math.sin(t * Math.PI) * 0.95 + (1 - t) * 0.25;
    }

    this.geometry.attributes.position.needsUpdate = true;

    if (t >= 1) {
      this.active = false;
      this.points.visible = false;
      this.material.opacity = 0;
    }
  }
}

class ChalkDustSystem {
  constructor(parentScene, spriteTex, count = 360) {
    this.count = count;
    this.cursor = 0;
    this.positions = new Float32Array(count * 3);
    this.velocities = new Float32Array(count * 3);
    this.colors = new Float32Array(count * 3);
    this.life = new Float32Array(count);

    for (let i = 0; i < count; i += 1) {
      this.positions[i * 3 + 1] = 999;
    }

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute("color", new THREE.BufferAttribute(this.colors, 3));

    this.material = new THREE.PointsMaterial({
      size: 0.09,
      map: spriteTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    parentScene.add(this.points);
  }

  emit(worldPos, hexColor = "#FFFFFF") {
    const col = new THREE.Color(hexColor);
    const chalkMix = new THREE.Color("#F8F3F3");
    for (let n = 0; n < 3; n += 1) {
      const i = this.cursor;
      this.cursor = (this.cursor + 1) % this.count;

      this.positions[i * 3] = worldPos.x + (Math.random() - 0.5) * 0.14;
      this.positions[i * 3 + 1] = worldPos.y + (Math.random() - 0.5) * 0.14;
      this.positions[i * 3 + 2] = worldPos.z + (Math.random() - 0.5) * 0.12;

      this.velocities[i * 3] = (Math.random() - 0.5) * 0.55;
      this.velocities[i * 3 + 1] = 0.08 + Math.random() * 0.25;
      this.velocities[i * 3 + 2] = (Math.random() - 0.5) * 0.3;

      const mixed = col.clone().lerp(chalkMix, 0.35 + Math.random() * 0.45);
      this.colors[i * 3] = mixed.r;
      this.colors[i * 3 + 1] = mixed.g;
      this.colors[i * 3 + 2] = mixed.b;
      this.life[i] = 0.7 + Math.random() * 0.45;
    }
    this.geometry.attributes.color.needsUpdate = true;
  }

  update(dt) {
    let dirty = false;
    for (let i = 0; i < this.count; i += 1) {
      if (this.life[i] > 0) {
        this.life[i] -= dt;
        this.velocities[i * 3 + 1] -= 0.42 * dt;
        this.velocities[i * 3] *= Math.pow(0.25, dt);
        this.positions[i * 3] += this.velocities[i * 3] * dt;
        this.positions[i * 3 + 1] += this.velocities[i * 3 + 1] * dt;
        this.positions[i * 3 + 2] += this.velocities[i * 3 + 2] * dt;
        if (this.life[i] <= 0) {
          this.positions[i * 3 + 1] = 999;
        }
        dirty = true;
      }
    }
    if (dirty) {
      this.geometry.attributes.position.needsUpdate = true;
    }
  }
}

// ---------------------------------------------------------------------------
// Three.js Main Stage Scene & Mini Preview
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({
  canvas: webglCanvas,
  alpha: true,
  antialias: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 100);
camera.position.set(0, 0, 5.0);

const ambientLight = new THREE.AmbientLight("#d4c8d8", 1.0);
const keyLight = new THREE.DirectionalLight("#ffe6d8", 2.2);
keyLight.position.set(2.8, 3.6, 4.2);
const rimLight = new THREE.PointLight("#22d3ee", 3.2, 10);
rimLight.position.set(-2.4, 1.4, 2.2);
const bounceLight = new THREE.PointLight("#BE5CA9", 2.2, 9);
bounceLight.position.set(1.6, -2.0, 2.5);
scene.add(ambientLight, keyLight, rimLight, bounceLight);

const earthTextures = createEarthTextures();
const spriteTexture = createParticleSpriteTexture();

const hologramRoot = new THREE.Group();
scene.add(hologramRoot, drawingPivotGroup);

const earthObj = buildEarthGroup(earthTextures);
const robotObj = buildRobotGroup();
robotObj.visible = false;
hologramRoot.add(earthObj, robotObj);

const handOrb = buildHandOrb();
const emergeFx = buildEmergeBurstFx();
const particles = new MagicParticleSystem(spriteTexture, 520);
const butterflySwarm = new ButterflySwarm(scene, spriteTexture);
const chalkDust = new ChalkDustSystem(scene, spriteTexture, 360);
scene.add(handOrb, emergeFx, particles.points);

const palmWorldPos = new THREE.Vector3(0, 0, 0);
const objectWorldPos = new THREE.Vector3(0, 0.45, 0);
const currentWorldPos = new THREE.Vector3(0, 0.45, 0);

// Mini Preview
const previewRenderer = new THREE.WebGLRenderer({
  canvas: previewCanvas,
  alpha: true,
  antialias: true,
});
previewRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
previewRenderer.outputColorSpace = THREE.SRGBColorSpace;

const previewScene = new THREE.Scene();
const previewCam = new THREE.PerspectiveCamera(40, 240 / 104, 0.1, 30);
previewCam.position.set(0, 0.08, 2.65);

const pAmb = new THREE.AmbientLight("#d8ccd8", 1.15);
const pKey = new THREE.DirectionalLight("#ffe8dc", 2.2);
pKey.position.set(2, 3, 3);
const pRim = new THREE.PointLight("#BE5CA9", 2.4, 8);
pRim.position.set(-2, 1, 2);
previewScene.add(pAmb, pKey, pRim);

const previewEarth = buildEarthGroup(earthTextures);
const previewRobot = buildRobotGroup();
previewRobot.visible = false;
previewScene.add(previewEarth, previewRobot);

function syncResize() {
  const w = stageViewport.clientWidth || 1280;
  const h = stageViewport.clientHeight || 720;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  overlay2d.width = w;
  overlay2d.height = h;

  drawCanvas.width = Math.round(w * dpr);
  drawCanvas.height = Math.round(h * dpr);
  renderAllStrokes();

  const pw = previewCanvas.clientWidth || 246;
  const ph = previewCanvas.clientHeight || 104;
  previewRenderer.setSize(pw, ph, false);
  previewCam.aspect = pw / ph;
  previewCam.updateProjectionMatrix();
}

const resizeObserver = new ResizeObserver(syncResize);
resizeObserver.observe(stageViewport);
window.addEventListener("resize", syncResize);

// ---------------------------------------------------------------------------
// UI Controls & Mode Switching
// ---------------------------------------------------------------------------
let toastTimeout = null;
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toastEl.hidden = true;
  }, 3400);
}

function setMode(nextMode) {
  appState.mode = nextMode;
  appShell.setAttribute("data-mode", nextMode);

  const isDraw = nextMode === "draw";
  const isEarth = nextMode === "earth";

  if (isDraw) {
    appState.state = STATES.IDLE;
    hologramRoot.visible = false;
    handOrb.visible = false;
    emergeFx.visible = false;
  }
  drawState.eraserActive = false;
  drawState.eraserErasing = false;
  drawState.hasPrevEraser = false;

  earthObj.visible = isEarth;
  robotObj.visible = nextMode === "robot";
  previewEarth.visible = isEarth;
  previewRobot.visible = nextMode === "robot";

  sectionPreview.hidden = isDraw;
  sectionBrush.hidden = false;
  steps3d.hidden = isDraw;
  stepsDraw.hidden = !isDraw;

  const modeNames = { earth: "Earth", robot: "Robot", draw: "Draw" };
  activeModeLabel.textContent = modeNames[nextMode];
  previewObjectName.textContent = isEarth ? "Planet Earth" : "KRE8 Bot";

  for (const btn of modeButtons) {
    const active = btn.dataset.mode === nextMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", String(active));
  }

  updateStateUi();
  requestAnimationFrame(syncResize);
}

function setAspect(nextAspect) {
  appState.aspect = nextAspect;
  appShell.setAttribute("data-aspect", nextAspect);
  for (const btn of aspectButtons) {
    btn.classList.toggle("is-active", btn.dataset.aspectBtn === nextAspect);
  }
  requestAnimationFrame(syncResize);
}

function setUiHidden(hidden) {
  appState.uiHidden = hidden;
  appShell.setAttribute("data-ui-hidden", String(hidden));
  requestAnimationFrame(syncResize);
}

function updateStateUi() {
  if (art3d.active) {
    magicBadge.setAttribute("data-state", "rotate3d");
    magicBadgeText.textContent = "2-Hand 3D Rotate (Move Left/Right/Up/Down)";
    palmHint.hidden = true;
    for (const el of drawStepEls) {
      el.classList.toggle("is-current", el.dataset.drawStep === "paused");
    }
    return;
  }

  if (drawState.eraserActive) {
    magicBadge.setAttribute("data-state", "erase");
    magicBadgeText.textContent = drawState.eraserErasing
      ? "Erasing like chalk"
      : "Rub palm to erase";
    palmHint.hidden = true;
    for (const el of drawStepEls) {
      el.classList.toggle("is-current", el.dataset.drawStep === "erase");
    }
    return;
  }

  if (drawState.penMode === "drawing") {
    magicBadge.setAttribute("data-state", "drawing");
    magicBadgeText.textContent = "Drawing with fingertip";
    palmHint.hidden = true;
    for (const el of drawStepEls) {
      el.classList.toggle("is-current", el.dataset.drawStep === "drawing");
    }
    for (const el of gestureStepEls) {
      el.classList.toggle("is-current", el.dataset.step === "drawing");
    }
    return;
  }

  if (appState.mode === "draw") {
    magicBadge.setAttribute("data-state", drawState.penMode);
    magicBadgeText.textContent =
      drawState.penMode === "hover" ? "Cursor hover" : "Point index finger to draw";
    palmHint.hidden = true;
    for (const el of drawStepEls) {
      el.classList.toggle("is-current", el.dataset.drawStep === drawState.penMode);
    }
    return;
  }

  const st = appState.state;
  magicBadge.setAttribute("data-state", st);

  const labels = {
    [STATES.IDLE]: "Fist for 3D · Index to draw",
    [STATES.MAGIC_READY]: "MAGIC READY",
    [STATES.EMERGING]: "Summoning hologram",
    [STATES.ACTIVE]: "Hologram active",
    [STATES.COLLAPSING]: "Collapsing",
  };
  magicBadgeText.textContent = labels[st] || "Fist for 3D · Index to draw";

  const previewLabels = {
    [STATES.IDLE]: "Standby",
    [STATES.MAGIC_READY]: "Charged",
    [STATES.EMERGING]: "Emerging",
    [STATES.ACTIVE]: "Live",
    [STATES.COLLAPSING]: "Dissolving",
  };
  previewStateLabel.textContent = previewLabels[st] || "Standby";

  for (const el of gestureStepEls) {
    el.classList.toggle("is-current", el.dataset.step === st);
  }
}

for (const btn of modeButtons) {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
}

for (const btn of aspectButtons) {
  btn.addEventListener("click", () => setAspect(btn.dataset.aspectBtn));
}

for (const swatch of swatchButtons) {
  swatch.addEventListener("click", () => {
    drawState.color = swatch.dataset.color;
    brushColorHex.textContent = swatch.dataset.color;
    for (const s of swatchButtons) {
      s.classList.toggle("is-active", s === swatch);
    }
  });
}

for (const sBtn of sizeButtons) {
  sBtn.addEventListener("click", () => {
    drawState.width = Number(sBtn.dataset.size);
    for (const b of sizeButtons) {
      b.classList.toggle("is-active", b === sBtn);
    }
  });
}

btnUndo.addEventListener("click", undoLastStroke);
btnReset3d.addEventListener("click", exit3DArtMode);
btnClear.addEventListener("click", clearAllStrokes);

btnLandmarks.addEventListener("click", () => {
  appState.showGuide = !appState.showGuide;
  btnLandmarks.setAttribute("aria-pressed", String(appState.showGuide));
  if (!appState.showGuide) {
    overlayCtx.clearRect(0, 0, overlay2d.width, overlay2d.height);
  }
});

btnHideUi.addEventListener("click", () => setUiHidden(true));
btnShowUi.addEventListener("click", () => setUiHidden(false));

btnFullscreen.addEventListener("click", async () => {
  try {
    if (!document.fullscreenElement) {
      await document.documentElement.requestFullscreen();
    } else {
      await document.exitFullscreen();
    }
  } catch {
    showToast("Fullscreen unavailable in this browser window");
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "h" || e.key === "H") setUiHidden(!appState.uiHidden);
  if (e.key === "Escape" && appState.uiHidden) setUiHidden(false);
  if (e.key === "f" || e.key === "F") btnFullscreen.click();
  if (e.key === "z" || e.key === "Z") undoLastStroke();
  if (e.key === "r" || e.key === "R") exit3DArtMode();
  if (e.key === "c" || e.key === "C") clearAllStrokes();
});

// ---------------------------------------------------------------------------
// Synchronized Reel Recording (Webcam + Drawing + 3D + Butterflies -> WebM)
// ---------------------------------------------------------------------------
function formatTime(ms) {
  const totalSec = Math.floor(ms / 1000);
  const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const s = String(totalSec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function getSupportedMimeType() {
  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function startRecording() {
  if (!window.MediaRecorder) {
    showToast("MediaRecorder is not supported in this browser");
    return;
  }

  const isVertical = appState.aspect === "9:16";
  recordCanvas.width = isVertical ? 720 : 1280;
  recordCanvas.height = isVertical ? 1280 : 720;

  const stream = recordCanvas.captureStream(30);
  const mimeType = getSupportedMimeType();
  const options = mimeType
    ? { mimeType, videoBitsPerSecond: 6_000_000 }
    : { videoBitsPerSecond: 6_000_000 };

  recordedChunks = [];
  mediaRecorder = new MediaRecorder(stream, options);

  mediaRecorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) recordedChunks.push(ev.data);
  };

  mediaRecorder.onstop = () => {
    const blob = new Blob(recordedChunks, { type: mimeType || "video/webm" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, "-");
    a.href = url;
    a.download = `aircanvas-${appState.mode}-${appState.aspect.replace(":", "x")}-${stamp}.webm`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    showToast("Recording saved as WebM");
  };

  mediaRecorder.start(200);
  isRecording = true;
  recordStartMs = performance.now();
  btnRecord.classList.add("is-recording");
  recLabel.textContent = "Stop";
  recLivePill.hidden = false;

  recordTimerId = setInterval(() => {
    const t = formatTime(performance.now() - recordStartMs);
    recTimer.textContent = t;
    recLiveTimer.textContent = t;
  }, 250);
}

function stopRecording() {
  if (!isRecording || !mediaRecorder) return;
  isRecording = false;
  clearInterval(recordTimerId);
  btnRecord.classList.remove("is-recording");
  recLabel.textContent = "Record";
  recTimer.textContent = "00:00";
  recLiveTimer.textContent = "00:00";
  recLivePill.hidden = true;
  mediaRecorder.stop();
}

btnRecord.addEventListener("click", () => {
  if (isRecording) stopRecording();
  else startRecording();
});

function compositeRecordingFrame() {
  if (!isRecording || videoEl.readyState < 2) return;
  const rw = recordCanvas.width;
  const rh = recordCanvas.height;
  const vw = videoEl.videoWidth || 1280;
  const vh = videoEl.videoHeight || 720;

  const scale = Math.max(rw / vw, rh / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const dx = (rw - dw) * 0.5;
  const dy = (rh - dh) * 0.5;

  recordCtx.save();
  recordCtx.clearRect(0, 0, rw, rh);
  recordCtx.translate(rw, 0);
  recordCtx.scale(-1, 1);
  recordCtx.drawImage(videoEl, dx, dy, dw, dh);
  recordCtx.restore();

  if (!art3d.visible) {
    recordCtx.drawImage(drawCanvas, 0, 0, rw, rh);
  }
  if (appState.showGuide) {
    recordCtx.drawImage(overlay2d, 0, 0, rw, rh);
  }
  recordCtx.drawImage(webglCanvas, 0, 0, rw, rh);
}

// ---------------------------------------------------------------------------
// 2D Overlay (Skeleton Guide, Fingertip Cursor & Chalk Eraser Pad)
// ---------------------------------------------------------------------------
function drawOverlay(hands) {
  overlayCtx.clearRect(0, 0, overlay2d.width, overlay2d.height);

  if (art3d.active && art3d.leftPx && art3d.rightPx) {
    overlayCtx.save();
    overlayCtx.setLineDash([6, 6]);
    overlayCtx.lineWidth = 1.75;
    overlayCtx.strokeStyle = "rgba(190, 92, 169, 0.72)";
    overlayCtx.beginPath();
    overlayCtx.moveTo(art3d.leftPx.px, art3d.leftPx.py);
    overlayCtx.lineTo(art3d.rightPx.px, art3d.rightPx.py);
    overlayCtx.stroke();

    overlayCtx.setLineDash([]);
    for (const pt of [art3d.leftPx, art3d.rightPx]) {
      overlayCtx.beginPath();
      overlayCtx.arc(pt.px, pt.py, 14, 0, Math.PI * 2);
      overlayCtx.fillStyle = "rgba(213, 156, 197, 0.30)";
      overlayCtx.fill();
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeStyle = "#BE5CA9";
      overlayCtx.stroke();
    }
    overlayCtx.restore();
  }

  if (drawState.eraserActive && (drawState.strokes.length > 0 || appState.mode === "draw")) {
    const ex = drawState.eraserU * overlay2d.width;
    const ey = drawState.eraserV * overlay2d.height;
    const er = drawState.eraserRadiusPx;

    overlayCtx.save();
    overlayCtx.beginPath();
    overlayCtx.arc(ex, ey, er, 0, Math.PI * 2);
    overlayCtx.fillStyle = drawState.eraserErasing
      ? "rgba(255, 255, 255, 0.34)"
      : "rgba(255, 255, 255, 0.20)";
    overlayCtx.fill();

    overlayCtx.setLineDash([6, 5]);
    overlayCtx.lineWidth = 2;
    overlayCtx.strokeStyle = drawState.eraserErasing ? "#BE5CA9" : "#4D3A4D";
    overlayCtx.stroke();

    overlayCtx.setLineDash([]);
    overlayCtx.beginPath();
    overlayCtx.arc(ex, ey, Math.max(4, er * 0.14), 0, Math.PI * 2);
    overlayCtx.fillStyle = "rgba(77, 58, 77, 0.45)";
    overlayCtx.fill();
    overlayCtx.restore();
  }

  if (drawState.pointerVisible) {
    const cx = drawState.pointerU * overlay2d.width;
    const cy = drawState.pointerV * overlay2d.height;
    const r = Math.max(6, drawState.width * 0.65);

    overlayCtx.save();
    overlayCtx.beginPath();
    overlayCtx.arc(cx, cy, r, 0, Math.PI * 2);
    if (drawState.penMode === "drawing") {
      overlayCtx.shadowColor = drawState.color === "#4D3A4D" ? "#BE5CA9" : drawState.color;
      overlayCtx.shadowBlur = 14;
      overlayCtx.fillStyle = drawState.color;
      overlayCtx.globalAlpha = 0.88;
      overlayCtx.fill();
      overlayCtx.globalAlpha = 1;
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeStyle = "#FFFFFF";
      overlayCtx.stroke();
    } else if (appState.mode === "draw") {
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeStyle = "#4D3A4D";
      overlayCtx.stroke();
      overlayCtx.beginPath();
      overlayCtx.arc(cx, cy, 2.5, 0, Math.PI * 2);
      overlayCtx.fillStyle = drawState.color;
      overlayCtx.fill();
    }
    overlayCtx.restore();
  }

  if (!appState.showGuide || !hands.length) return;

  for (let hIdx = 0; hIdx < hands.length; hIdx += 1) {
    const { landmarks, info } = hands[hIdx];
    const isPrimary = hIdx === appState.activeHandIndex;
    const strokeCol = info.isFist || info.isIndexDrawHold
      ? "rgba(190, 92, 169, 0.9)"
      : info.isOpenPalm && info.isPalmFacing
        ? "rgba(77, 58, 77, 0.9)"
        : "rgba(255, 255, 255, 0.65)";

    overlayCtx.lineWidth = isPrimary ? 2 : 1.25;
    overlayCtx.strokeStyle = strokeCol;

    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = projectLandmarkToStage(landmarks[a].x, landmarks[a].y);
      const pb = projectLandmarkToStage(landmarks[b].x, landmarks[b].y);
      overlayCtx.beginPath();
      overlayCtx.moveTo(pa.px, pa.py);
      overlayCtx.lineTo(pb.px, pb.py);
      overlayCtx.stroke();
    }

    const palmProj = projectLandmarkToStage(info.palmCenter.x, info.palmCenter.y);
    overlayCtx.beginPath();
    overlayCtx.arc(palmProj.px, palmProj.py, isPrimary ? 6 : 4, 0, Math.PI * 2);
    overlayCtx.fillStyle = strokeCol;
    overlayCtx.fill();
  }
}

// ---------------------------------------------------------------------------
// State Machine, Continuous Fingertip Drawing, Chalk Eraser & Butterflies
// ---------------------------------------------------------------------------
function transitionTo(nextState, now) {
  if (appState.state === nextState) return;
  const prevState = appState.state;
  appState.state = nextState;
  appState.stateEnteredAt = now;
  appState.lastTransitionAt = now;

  if (prevState === STATES.COLLAPSING && nextState === STATES.IDLE) {
    drawState.eraserCooldownUntil = now + 480;
  }

  if (nextState === STATES.EMERGING) {
    particles.triggerBurst(palmWorldPos);
  } else if (nextState === STATES.COLLAPSING) {
    particles.triggerCollapse(currentWorldPos, 0.72 * appState.anchorScale);
  }

  updateStateUi();
}

function triggerPendingButterflies(forceNow = false, now = performance.now()) {
  if (drawState.batchStrokes.length === 0) return;
  if (drawState.penMode === "drawing") return;
  if (forceNow || (drawState.pendingButterflyAt > 0 && now >= drawState.pendingButterflyAt)) {
    butterflySwarm.spawnFromStrokes(drawState.batchStrokes);
    drawState.batchStrokes = [];
    drawState.pendingButterflyAt = 0;
  }
}

function handlePalmEraser(eraseHand, now) {
  if (!eraseHand || !eraseHand.info.isOpenPalm) {
    if (drawState.eraserActive || drawState.eraserErasing) {
      drawState.eraserActive = false;
      drawState.eraserErasing = false;
      drawState.hasPrevEraser = false;
      updateStateUi();
    } else {
      drawState.hasPrevEraser = false;
    }
    return;
  }

  const { landmarks, info } = eraseHand;
  const palmProj = projectLandmarkToStage(info.palmCenter.x, info.palmCenter.y);
  const wristProj = projectLandmarkToStage(landmarks[0].x, landmarks[0].y);
  const midMcpProj = projectLandmarkToStage(landmarks[9].x, landmarks[9].y);
  const palmSpanPx = Math.hypot(midMcpProj.px - wristProj.px, midMcpProj.py - wristProj.py);

  const tSec = now * 0.001;
  const smoothU = eraserFilterX.filter(palmProj.u, tSec);
  const smoothV = eraserFilterY.filter(palmProj.v, tSec);
  const currPxX = smoothU * palmProj.stageW;
  const currPxY = smoothV * palmProj.stageH;
  const radiusPx = Math.max(36, Math.min(115, palmSpanPx * 0.72));

  const wasActive = drawState.eraserActive;
  const wasErasing = drawState.eraserErasing;

  drawState.eraserActive = true;
  drawState.eraserU = smoothU;
  drawState.eraserV = smoothV;
  drawState.eraserRadiusPx = radiusPx;

  let erasedNow = false;
  if (drawState.hasPrevEraser && drawState.strokes.length > 0) {
    const moveDist = Math.hypot(
      currPxX - drawState.prevEraserPxX,
      currPxY - drawState.prevEraserPxY
    );
    if (moveDist >= 1.4) {
      erasedNow = eraseStrokesAlongSweep(
        drawState.prevEraserPxX,
        drawState.prevEraserPxY,
        currPxX,
        currPxY,
        radiusPx,
        palmProj.stageW,
        palmProj.stageH
      );
    }
  }

  drawState.eraserErasing = erasedNow;
  drawState.prevEraserPxX = currPxX;
  drawState.prevEraserPxY = currPxY;
  drawState.hasPrevEraser = true;

  if (!wasActive || wasErasing !== erasedNow) {
    updateStateUi();
  }
}

function handleFingerDrawing(drawHand, now) {
  if (!drawHand) {
    if (drawState.penMode === "drawing") {
      drawState.pauseGraceFrames += 1;
      if (drawState.pauseGraceFrames < DRAW_PAUSE_GRACE_FRAMES) {
        return;
      }
      finishActiveStroke(now);
    }
    drawState.drawStreak = 0;
    drawState.hoverStreak = 0;
    drawState.pointerVisible = false;
    if (drawState.penMode !== "paused") {
      drawState.penMode = "paused";
      updateStateUi();
    }
    return;
  }

  const { landmarks, info } = drawHand;
  const tipProj = projectLandmarkToStage(landmarks[8].x, landmarks[8].y);
  const tSec = now * 0.001;

  const smoothU = drawFilterX.filter(tipProj.u, tSec);
  const smoothV = drawFilterY.filter(tipProj.v, tSec);

  drawState.pointerU = smoothU;
  drawState.pointerV = smoothV;

  const currentlyDrawing = drawState.penMode === "drawing";
  const wantsDraw = currentlyDrawing ? info.isIndexDrawHold : info.isIndexDrawStart;
  const wantsHover = appState.mode === "draw" && info.isTwoFingerHover;
  const explicitStop = info.isFist || (info.isOpenPalm && info.isPalmFacing);

  drawState.drawStreak = wantsDraw ? drawState.drawStreak + 1 : 0;
  drawState.hoverStreak = wantsHover ? drawState.hoverStreak + 1 : 0;

  let nextPen = drawState.penMode;

  if (currentlyDrawing) {
    if (wantsDraw) {
      drawState.pauseGraceFrames = 0;
      nextPen = "drawing";
    } else if (drawState.hoverStreak >= 3) {
      drawState.pauseGraceFrames = 0;
      nextPen = "hover";
    } else if (explicitStop) {
      drawState.pauseGraceFrames += 2;
      if (drawState.pauseGraceFrames >= 4) nextPen = "paused";
    } else {
      drawState.pauseGraceFrames += 1;
      if (drawState.pauseGraceFrames >= DRAW_PAUSE_GRACE_FRAMES) {
        nextPen = "paused";
      }
    }
  } else {
    drawState.pauseGraceFrames = 0;
    if (drawState.drawStreak >= 2) {
      nextPen = "drawing";
    } else if (drawState.hoverStreak >= 2) {
      nextPen = "hover";
    } else {
      nextPen = "paused";
    }
  }

  drawState.pointerVisible =
    nextPen === "drawing" || (appState.mode === "draw" && nextPen === "hover");

  if (nextPen !== drawState.penMode) {
    if (drawState.penMode === "drawing") {
      finishActiveStroke(now);
    }
    drawState.penMode = nextPen;
    if (nextPen === "drawing") {
      drawState.pendingButterflyAt = 0;
      drawState.currentStroke = {
        points: [{ u: smoothU, v: smoothV }],
        color: drawState.color,
        width: drawState.width,
      };
      renderAllStrokes();
    } else if (explicitStop) {
      triggerPendingButterflies(true, now);
    }
    updateStateUi();
  } else if (drawState.penMode === "drawing" && drawState.currentStroke) {
    drawState.pendingButterflyAt = 0;
    const pts = drawState.currentStroke.points;
    const prev = pts[pts.length - 1];
    const dxPx = (smoothU - prev.u) * tipProj.stageW;
    const dyPx = (smoothV - prev.v) * tipProj.stageH;
    if (Math.hypot(dxPx, dyPx) >= 2.2) {
      pts.push({ u: smoothU, v: smoothV });
      renderAllStrokes();
    }
  }
}

function wrapAngleDiff(a) {
  let d = a;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

function handleDualHand3DRotate(hands, now) {
  const readyForDual =
    hands.length === 2 &&
    drawState.strokes.length > 0 &&
    drawState.penMode !== "drawing" &&
    (appState.mode === "draw" ||
      (appState.state === STATES.IDLE &&
        !hands[0].info.isFist &&
        !hands[1].info.isFist &&
        !hands[0].info.isIndexDrawStart &&
        !hands[1].info.isIndexDrawStart));

  if (!readyForDual) {
    if (art3d.active) {
      art3d.dropGrace += 1;
      if (art3d.dropGrace < 5) return true;
      art3d.active = false;
      art3d.streak = 0;
      art3d.dropGrace = 0;
      art3d.leftPx = null;
      art3d.rightPx = null;
      art3d.basePosX = art3d.targetPos.x;
      art3d.basePosY = art3d.targetPos.y;
      art3d.baseRotX = art3d.targetRotX;
      art3d.baseRotY = art3d.targetRotY;
      art3d.baseRotZ = art3d.targetRotZ;
      art3d.baseScale = art3d.targetScale;
      updateStateUi();
    } else {
      art3d.streak = 0;
    }
    return false;
  }

  art3d.dropGrace = 0;
  art3d.streak += 1;

  const p0 = projectLandmarkToStage(hands[0].info.palmCenter.x, hands[0].info.palmCenter.y);
  const p1 = projectLandmarkToStage(hands[1].info.palmCenter.x, hands[1].info.palmCenter.y);
  const left = p0.ndcX <= p1.ndcX ? p0 : p1;
  const right = p0.ndcX <= p1.ndcX ? p1 : p0;

  art3d.leftPx = { px: left.px, py: left.py };
  art3d.rightPx = { px: right.px, py: right.py };

  const tSec = now * 0.001;
  const midX = dualMidXFilter.filter((left.ndcX + right.ndcX) * 0.5, tSec);
  const midY = dualMidYFilter.filter((left.ndcY + right.ndcY) * 0.5, tSec);
  const span = dualSpanFilter.filter(
    Math.max(0.16, Math.hypot(right.ndcX - left.ndcX, right.ndcY - left.ndcY)),
    tSec
  );
  const roll = dualRollFilter.filter(
    Math.atan2(right.ndcY - left.ndcY, right.ndcX - left.ndcX),
    tSec
  );

  if (!art3d.active && art3d.streak >= 3) {
    if (!art3d.visible) {
      enter3DArtMode();
    }
    art3d.active = true;
    art3d.startMidX = midX;
    art3d.startMidY = midY;
    art3d.startSpan = span;
    art3d.startRoll = roll;
    updateStateUi();
  }

  if (art3d.active) {
    const dx = midX - art3d.startMidX;
    const dy = midY - art3d.startMidY;
    const dRoll = wrapAngleDiff(roll - art3d.startRoll);

    art3d.targetRotY = art3d.baseRotY + dx * Math.PI * 1.65;
    art3d.targetRotX = art3d.baseRotX - dy * Math.PI * 1.45;
    art3d.targetRotZ = art3d.baseRotZ + dRoll * 0.9;
    art3d.targetPos.set(
      art3d.basePosX + dx * 0.95,
      art3d.basePosY + dy * 0.65,
      0.25
    );
    art3d.targetScale = THREE.MathUtils.clamp(
      art3d.baseScale * (span / art3d.startSpan),
      0.55,
      2.2
    );
  }

  return art3d.active;
}

function processHandResults(results, now) {
  const lmList = results?.landmarks || [];
  const handednessList = results?.handednesses || [];

  const hands = lmList.map((landmarks, idx) => {
    const label = handednessList[idx]?.[0]?.categoryName || "Left";
    const info = classifyHand(landmarks, label);
    return { landmarks, label, info };
  });

  teleHands.textContent = `${hands.length} of 2`;
  trackingPill.textContent = hands.length > 0 ? "Active" : "Waiting";
  trackingPill.setAttribute("data-active", String(hands.length > 0));

  if (hands.length === 0) {
    teleGesture.textContent = "None";
    teleFacing.textContent = "No";
    palmHint.hidden = true;
    appState.fistStreak = 0;
    appState.palmStreak = 0;

    handleFingerDrawing(null, now);
    handlePalmEraser(null, now);
    handleDualHand3DRotate([], now);

    if (
      appState.mode !== "draw" &&
      (appState.state === STATES.ACTIVE || appState.state === STATES.EMERGING) &&
      now - appState.lastHandSeenAt > HAND_LOSS_GRACE_MS
    ) {
      transitionTo(STATES.IDLE, now);
      appState.hasAnchor = false;
    } else if (
      appState.mode !== "draw" &&
      appState.state === STATES.MAGIC_READY &&
      now - appState.lastHandSeenAt > 450
    ) {
      transitionTo(STATES.IDLE, now);
      appState.hasAnchor = false;
    }

    drawOverlay([]);
    return;
  }

  if (handleDualHand3DRotate(hands, now)) {
    handleFingerDrawing(null, now);
    handlePalmEraser(null, now);
    teleGesture.textContent = "2-Hand 3D";
    teleFacing.textContent = "Both";
    palmHint.hidden = true;
    drawOverlay(hands);
    return;
  }

  let drawHand = null;
  for (const h of hands) {
    if (drawState.penMode === "drawing" ? h.info.isIndexDrawHold : h.info.isIndexDrawStart) {
      drawHand = h;
      break;
    }
  }
  if (!drawHand && appState.mode === "draw") {
    drawHand = hands.find((h) => h.info.isTwoFingerHover) || null;
  }
  if (art3d.visible && drawState.penMode === "drawing") {
    exit3DArtMode();
  }
  handleFingerDrawing(drawHand, now);

  if (appState.mode === "draw") {
    const eraseHand =
      drawState.penMode !== "drawing"
        ? hands.find((h) => h !== drawHand && h.info.isOpenPalm) || null
        : null;
    if (art3d.visible && eraseHand && drawState.strokes.length > 0) {
      exit3DArtMode();
    }
    handlePalmEraser(eraseHand, now);

    const primary = drawHand || eraseHand || hands[0];
    teleGesture.textContent = primary.info.label;
    teleFacing.textContent = primary.info.isPalmFacing ? "Yes" : "No";
    palmHint.hidden = true;
    drawOverlay(hands);
    return;
  }

  const nonDrawHands = hands.filter((h) => h !== drawHand);
  const candidateList = nonDrawHands.length > 0 ? nonDrawHands : hands;

  let chosen = candidateList[0];
  if (candidateList.length === 2) {
    const h0 = candidateList[0].info;
    const h1 = candidateList[1].info;
    if (appState.state === STATES.IDLE || appState.state === STATES.MAGIC_READY) {
      if (h1.isOpenPalm && h1.isPalmFacing && !(h0.isOpenPalm && h0.isPalmFacing)) {
        chosen = candidateList[1];
      } else if (h1.isFist && !h0.isFist && appState.state === STATES.IDLE) {
        chosen = candidateList[1];
      }
    }
  }

  let eraseHand3d = null;
  if (drawState.strokes.length > 0 && drawState.penMode !== "drawing") {
    if (appState.state === STATES.IDLE && now >= drawState.eraserCooldownUntil) {
      eraseHand3d = hands.find((h) => h !== drawHand && h.info.isOpenPalm) || null;
    } else if (appState.state === STATES.ACTIVE) {
      eraseHand3d = hands.find((h) => h !== chosen && h !== drawHand && h.info.isOpenPalm) || null;
    }
  }
  handlePalmEraser(eraseHand3d, now);

  appState.activeHandIndex = hands.indexOf(chosen);
  appState.lastHandSeenAt = now;

  const info = chosen.info;
  teleGesture.textContent = drawHand && drawState.penMode === "drawing"
    ? "Index point"
    : info.label;
  teleFacing.textContent = info.isPalmFacing ? "Yes" : "No";

  if (chosen === drawHand && (drawState.penMode === "drawing" || info.isIndexDrawStart)) {
    palmHint.hidden = true;
    drawOverlay(hands);
    return;
  }

  palmHint.hidden = !(
    appState.state === STATES.MAGIC_READY &&
    info.isOpenPalm &&
    !info.isPalmFacing
  );

  const proj = projectLandmarkToStage(info.palmCenter.x, info.palmCenter.y);
  const tSec = now * 0.001;
  const prevX = appState.anchorNdcX;

  const smoothX = filterX.filter(proj.ndcX, tSec);
  const smoothY = filterY.filter(proj.ndcY, tSec);

  const wristProj = projectLandmarkToStage(chosen.landmarks[0].x, chosen.landmarks[0].y);
  const midMcpProj = projectLandmarkToStage(chosen.landmarks[9].x, chosen.landmarks[9].y);
  const palmPx = Math.hypot(midMcpProj.px - wristProj.px, midMcpProj.py - wristProj.py);
  const rawScale = THREE.MathUtils.clamp((palmPx / proj.stageH) * 5.8, 0.58, 1.55);
  const smoothScale = filterS.filter(rawScale, tSec);

  appState.anchorVelX = smoothX - prevX;
  appState.anchorNdcX = smoothX;
  appState.anchorNdcY = smoothY;
  appState.anchorScale = smoothScale;
  appState.hasAnchor = true;

  const targetZ = (smoothScale - 1.0) * 1.1;
  const distToCam = camera.position.z - targetZ;
  const halfH = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * distToCam;
  const halfW = halfH * camera.aspect;

  palmWorldPos.set(smoothX * halfW, smoothY * halfH, targetZ);

  appState.fistStreak = info.isFist ? appState.fistStreak + 1 : 0;
  appState.palmStreak = info.isOpenPalm && info.isPalmFacing ? appState.palmStreak + 1 : 0;

  const cooldownReady = now - appState.lastTransitionAt > COOLDOWN_MS;

  if (appState.state === STATES.IDLE) {
    if (appState.fistStreak >= 3) {
      transitionTo(STATES.MAGIC_READY, now);
    }
  } else if (appState.state === STATES.MAGIC_READY) {
    if (appState.palmStreak >= 2 && cooldownReady) {
      transitionTo(STATES.EMERGING, now);
    } else if (!info.isFist && !info.isOpenPalm && now - appState.stateEnteredAt > 900) {
      if (info.openness > 0.35 && info.openness < 0.65 && appState.fistStreak === 0) {
        transitionTo(STATES.IDLE, now);
      }
    }
  } else if (appState.state === STATES.EMERGING) {
    if ((now - appState.stateEnteredAt) / 1000 >= EMERGE_DURATION_S) {
      transitionTo(STATES.ACTIVE, now);
    }
  } else if (appState.state === STATES.ACTIVE) {
    if (appState.fistStreak >= 3 && cooldownReady) {
      transitionTo(STATES.COLLAPSING, now);
    }
  } else if (appState.state === STATES.COLLAPSING) {
    if ((now - appState.stateEnteredAt) / 1000 >= COLLAPSE_DURATION_S) {
      transitionTo(info.isFist ? STATES.MAGIC_READY : STATES.IDLE, now);
    }
  }

  drawOverlay(hands);
}

// ---------------------------------------------------------------------------
// Main Animation Loop
// ---------------------------------------------------------------------------
let prevFrameTime = performance.now();

function animate(now) {
  requestAnimationFrame(animate);

  const dt = Math.min((now - prevFrameTime) * 0.001, 0.05);
  prevFrameTime = now;
  const t = now * 0.001;

  fpsFrames += 1;
  if (now - fpsLastTime >= 500) {
    currentFps = Math.round((fpsFrames * 1000) / (now - fpsLastTime));
    previewFps.textContent = `${currentFps} fps`;
    fpsFrames = 0;
    fpsLastTime = now;
  }

  if (handLandmarker && videoEl.readyState >= 2 && videoEl.currentTime !== lastVideoTime) {
    lastVideoTime = videoEl.currentTime;
    try {
      latestResults = handLandmarker.detectForVideo(videoEl, now);
      processHandResults(latestResults, now);
    } catch (err) {
      console.warn("Hand detection frame skipped:", err);
    }
  }

  triggerPendingButterflies(false, now);

  if (art3d.visible) {
    drawingPivotGroup.position.lerp(art3d.targetPos, 0.2);
    drawingPivotGroup.rotation.x = THREE.MathUtils.lerp(
      drawingPivotGroup.rotation.x,
      art3d.targetRotX,
      0.22
    );
    drawingPivotGroup.rotation.y = THREE.MathUtils.lerp(
      drawingPivotGroup.rotation.y,
      art3d.targetRotY,
      0.22
    );
    drawingPivotGroup.rotation.z = THREE.MathUtils.lerp(
      drawingPivotGroup.rotation.z,
      art3d.targetRotZ,
      0.22
    );
    const nextS = THREE.MathUtils.lerp(drawingPivotGroup.scale.x, art3d.targetScale, 0.2);
    drawingPivotGroup.scale.setScalar(nextS);
  }

  const st = appState.state;
  const elapsedState = (now - appState.stateEnteredAt) * 0.001;

  if (appState.mode !== "draw") {
    const hoverOffset = 0.56 * appState.anchorScale + Math.sin(t * 2.4) * 0.045;
    objectWorldPos.set(palmWorldPos.x, palmWorldPos.y + hoverOffset, palmWorldPos.z);

    if (st === STATES.EMERGING) {
      const p = Math.min(1, elapsedState / EMERGE_DURATION_S);
      const easeOutBack = 1 + 2.1 * Math.pow(p - 1, 3) + 1.1 * Math.pow(p - 1, 2);
      currentWorldPos.lerpVectors(palmWorldPos, objectWorldPos, Math.min(1, p * 1.15));
      hologramRoot.position.copy(currentWorldPos);
      hologramRoot.scale.setScalar(Math.max(0.01, easeOutBack * appState.anchorScale));
      hologramRoot.visible = true;

      emergeFx.visible = true;
      emergeFx.position.copy(palmWorldPos);
      const fx = emergeFx.userData;
      const ringScale = 0.4 + p * 3.8 * appState.anchorScale;
      fx.shockRing.scale.setScalar(ringScale);
      fx.shockMat.opacity = (1 - p) * 0.85;
      fx.shockRing2.scale.setScalar(0.3 + p * 2.9 * appState.anchorScale);
      fx.shockMat2.opacity = (1 - p) * 0.72;
      fx.raysGroup.rotation.z = t * 1.6;
      fx.rayMat.uniforms.uAlpha.value = Math.sin(p * Math.PI) * 0.65;
    } else if (st === STATES.ACTIVE) {
      emergeFx.visible = false;
      currentWorldPos.lerp(objectWorldPos, 0.24);
      hologramRoot.position.copy(currentWorldPos);
      hologramRoot.scale.lerp(
        new THREE.Vector3(appState.anchorScale, appState.anchorScale, appState.anchorScale),
        0.22
      );
      hologramRoot.visible = true;
    } else if (st === STATES.COLLAPSING) {
      emergeFx.visible = false;
      const p = Math.min(1, elapsedState / COLLAPSE_DURATION_S);
      const shrink = Math.max(0.001, (1 - p) * (1 - p));
      currentWorldPos.lerp(palmWorldPos, 0.16);
      hologramRoot.position.copy(currentWorldPos);
      hologramRoot.scale.setScalar(shrink * appState.anchorScale);
      hologramRoot.rotation.y += dt * 9.0;
      hologramRoot.visible = p < 0.94;
    } else {
      emergeFx.visible = false;
      hologramRoot.visible = false;
    }

    if (st === STATES.MAGIC_READY && appState.hasAnchor) {
      handOrb.visible = true;
      handOrb.position.copy(palmWorldPos);
      const pulse = 1 + Math.sin(t * 5.2) * 0.08;
      handOrb.scale.setScalar(appState.anchorScale * pulse);
      handOrb.userData.orbMat.uniforms.uTime.value = t;
      handOrb.userData.orbMat.uniforms.uOpacity.value = THREE.MathUtils.lerp(
        handOrb.userData.orbMat.uniforms.uOpacity.value,
        0.92,
        0.2
      );
      handOrb.userData.ringMat.opacity = 0.45 + 0.25 * Math.sin(t * 4.0);
      handOrb.userData.orbRing.rotation.x = Math.sin(t * 1.8) * 0.55;
      handOrb.userData.orbRing.rotation.y = t * 1.4;
    } else {
      handOrb.visible = false;
      handOrb.userData.orbMat.uniforms.uOpacity.value = 0;
    }
  }

  for (const earth of [earthObj, previewEarth]) {
    if (!earth.visible) continue;
    const ud = earth.userData;
    ud.earthMesh.rotation.y += dt * 0.34;
    ud.cloudMesh.rotation.y += dt * 0.11;
    ud.ringMat.uniforms.uTime.value = t;
    ud.orbitPoints.rotation.y -= dt * 0.42;
  }

  for (const robot of [robotObj, previewRobot]) {
    if (!robot.visible) continue;
    const ud = robot.userData;
    robot.position.y = Math.sin(t * 2.6) * 0.035;

    if (robot === robotObj) {
      const targetRotY = THREE.MathUtils.clamp(appState.anchorVelX * 14, -0.42, 0.42);
      const targetRotZ = THREE.MathUtils.clamp(-appState.anchorVelX * 5, -0.2, 0.2);
      robot.rotation.y = THREE.MathUtils.lerp(robot.rotation.y, targetRotY + Math.sin(t * 0.9) * 0.14, 0.1);
      robot.rotation.z = THREE.MathUtils.lerp(robot.rotation.z, targetRotZ, 0.1);
    } else {
      robot.rotation.y = Math.sin(t * 0.95) * 0.36;
    }

    ud.headGroup.rotation.z = Math.sin(t * 1.5) * 0.06;
    ud.headGroup.rotation.x = Math.sin(t * 1.1) * 0.05;

    const waveBoost = st === STATES.EMERGING ? 0.55 : 0;
    ud.leftArm.rotation.z = -0.12 + Math.sin(t * 2.8) * 0.14;
    ud.rightArm.rotation.z = 0.12 - Math.sin(t * 2.8) * 0.14 + waveBoost * Math.sin(t * 10);
    ud.thrusterRing.scale.setScalar(1 + Math.sin(t * 7.0) * 0.07);

    if (t >= ud.nextBlinkAt) {
      ud.blinkProgress += dt * 8.5;
      const blinkScale = Math.max(0.08, Math.abs(Math.cos(ud.blinkProgress * Math.PI)));
      ud.leftEye.scale.y = blinkScale;
      ud.rightEye.scale.y = blinkScale;
      if (ud.blinkProgress >= 1) {
        ud.blinkProgress = 0;
        ud.leftEye.scale.y = 1;
        ud.rightEye.scale.y = 1;
        ud.nextBlinkAt = t + 2.4 + Math.random() * 2.6;
      }
    }
  }

  rimLight.position.set(currentWorldPos.x - 1.6, currentWorldPos.y + 0.8, currentWorldPos.z + 2.0);
  particles.update(dt, st === STATES.COLLAPSING ? palmWorldPos : null);
  butterflySwarm.update(dt, t);
  chalkDust.update(dt);

  renderer.render(scene, camera);
  compositeRecordingFrame();
  if (!sectionPreview.hidden) {
    previewRenderer.render(previewScene, previewCam);
  }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
async function initCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Webcam API is unavailable. Serve over localhost or HTTPS.");
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 60, min: 30 },
    },
    audio: false,
  });

  videoEl.srcObject = stream;
  await new Promise((resolve) => {
    videoEl.onloadedmetadata = () => resolve();
  });
  await videoEl.play();
}

async function initHandLandmarker() {
  if (handLandmarker) return;
  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
    });
  } catch {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
    });
  }
}

async function bootstrap() {
  stageOverlay.hidden = false;
  loadingSpinner.hidden = false;
  btnRetryCam.hidden = true;
  overlayTitle.textContent = "Starting AirCanvas 4.0";
  overlayDesc.textContent = "Requesting camera access and loading MediaPipe Hand Landmarker.";

  try {
    await initCamera();
    overlayDesc.textContent = "Loading real-time hand tracking model.";
    await initHandLandmarker();
    syncResize();
    btnRecord.disabled = false;
    stageOverlay.hidden = true;
    updateStateUi();
  } catch (err) {
    loadingSpinner.hidden = true;
    btnRetryCam.hidden = false;
    overlayTitle.textContent = "Camera or model unavailable";

    if (err.name === "NotAllowedError") {
      overlayDesc.textContent =
        "Camera permission was denied. Allow webcam access in your browser address bar and try again.";
    } else if (err.name === "NotFoundError") {
      overlayDesc.textContent =
        "No webcam was detected. Connect a camera and try again.";
    } else {
      overlayDesc.textContent =
        err.message || "Make sure you run this app via VS Code Live Server (localhost) in Chrome.";
    }
  }
}

btnRetryCam.addEventListener("click", bootstrap);

setMode("earth");
setAspect("16:9");
syncResize();
requestAnimationFrame(animate);
bootstrap();
