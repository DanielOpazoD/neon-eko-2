import { patientKey, probeKey } from '@/simulator/core/acquisitionKeys';
import {
  AI_CLASS_LA,
  AI_INPUT_SIZE,
  sectorCropBox,
  sectorVisibleFraction,
  type SectorCropBox,
} from '@/simulator/ai/aiConstants';
import { segmentGrayscale128 } from '@/simulator/ai/mobileEchoUnet';
import {
  AiBullseyeStrainCache,
  AVC_PHASE_TOLERANCE,
  FLOW_INPUT_SIZE,
  downsample128To96,
  extractLvWallKnotsFromMask,
  interpolateStrainAtPhase,
  isStrainApicalView,
  isTriplaneStrainView,
  strainColorRgb,
  strainCubic,
  type BeatStrainResult,
  type BullseyeStrainSummary,
  type KnotPt,
  type StrainApicalView,
  type TriplaneStrainView,
} from '@/simulator/ai/echoStrainMath';
import { StrainWorkerClient } from '@/simulator/ai/strainWorkerClient';
import { classifyGlsStrain, strainViewLabel } from '@/simulator/ai/aiReportTypes';
import { clearLiveAiSnapshot, publishLiveAiSnapshot } from '@/ui/aiLiveSnapshots';
import type { SimOutput } from '@/simulator/core/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import { imageStrainOn, type SimStore } from '@/app/store';
import { canvasFont } from '../canvasFonts';
import { ecgLayoutOf } from '../ecgTrace';
import { computeGrayscaleBarGeometry } from './grayscaleBar';
import { requestOverlayRedraw } from './overlayDraw';

const M = AI_INPUT_SIZE; // 128
const S = FLOW_INPUT_SIZE; // 96
const STEP_MIN_MS = 35;
const STEP_MIN_PHASE = 0.065;
const ED_PHASE_WINDOW = 0.06;
const VIEW_PROBE_INTERVAL_MS = 450;
const WAITING_ED_PROBE_COOLDOWN_MS = 35;
const MIN_WRAP_SAMPLES = 5;
const MIN_WRAP_MAX_PHASE = 0.58;
const MAX_BEAT_SAMPLES = 18;
const FORESHORTENING_STRAIN_DEG = 12;
const FORESHORTENING_STRAIN_A5C_DEG = 16;
const CARD_W = 252;
const CARD_H = 118;

const SEG_CURVE_COLORS = [
  '#f43f5e',
  '#fb923c',
  '#facc15',
  '#34d399',
  '#38bdf8',
  '#a78bfa',
] as const;

interface StrainRecording {
  view: StrainApicalView;
  ejectionEnd: number;
  beatIndex: number;
  aspectX: number;
  liveKnots: KnotPt[];
  liveSegPct: [number, number, number, number, number, number];
  sampleCount: number;
  lastPhase: number;
  maxPhase: number;
  lastStepMs: number;
  finishing: boolean;
}

interface AiStrainOverlayState {
  inCanvas: HTMLCanvasElement | null;
  inCtx: CanvasRenderingContext2D | null;
  buf128: Float32Array;
  buf96: Float32Array;
  worker: StrainWorkerClient;
  ctxKey: string;
  studyKey: string;
  sessionEpoch: number;
  lastSampledFrameId: number;
  lastProbeMs: number;
  status: 'idle' | 'non-apical' | 'foreshortened' | 'waiting-ed' | 'recording' | 'ready';
  pendingView: StrainApicalView | null;
  recording: StrainRecording | null;
  result: BeatStrainResult | null;
  bullseye: AiBullseyeStrainCache;
}

const strainWorker = new StrainWorkerClient();

const strainState: AiStrainOverlayState = {
  inCanvas: null,
  inCtx: null,
  buf128: new Float32Array(M * M),
  buf96: new Float32Array(S * S),
  worker: strainWorker,
  ctxKey: '',
  studyKey: '',
  sessionEpoch: -1,
  lastSampledFrameId: -1,
  lastProbeMs: -Infinity,
  status: 'idle',
  pendingView: null,
  recording: null,
  result: null,
  bullseye: new AiBullseyeStrainCache(),
};

function publishStrainReportSnapshot(
  studyKey: string,
  sessionEpoch: number,
  res: BeatStrainResult,
  be: BullseyeStrainSummary,
): void {
  // Exclude A5C from clinical GLS summary per ASE/EACVI triplane convention
  if (!isTriplaneStrainView(res.view)) return;
  const viewsAcquired: TriplaneStrainView[] =
    be.viewsAcquired.length > 0 ? [...be.viewsAcquired] : [res.view];
  const viewCount = Math.max(1, Math.min(3, viewsAcquired.length)) as 1 | 2 | 3;
  const glsPct = viewCount >= 2 && be.meanGlsPct !== null ? be.meanGlsPct : res.glsPct;
  const segments: Record<number, number> = {};
  for (const [segId, val] of be.segments) {
    if (segId >= 1 && segId <= 16 && Number.isFinite(val)) {
      segments[segId] = Math.round(val * 10) / 10;
    }
  }
  publishLiveAiSnapshot({
    kind: 'strain',
    studyKey,
    sessionEpoch,
    glsPct: Math.round(glsPct * 10) / 10,
    viewCount,
    viewsAcquired,
    primaryView: res.view,
    layer: res.layer,
    segments,
    modelVersion: 'EchoFlowNet-Int8 v2',
    capturedAt: new Date().toISOString(),
  });
}

strainWorker.setCallbacks({
  onStepped: (ev) => {
    if (ev.ctxKey !== strainState.ctxKey || !strainState.recording) return;
    strainState.recording.liveKnots = ev.knots;
    strainState.recording.liveSegPct = ev.segPct;
    strainState.recording.sampleCount = ev.sampleCount;
    requestOverlayRedraw();
  },
  onFinished: (ev) => {
    if (ev.ctxKey !== strainState.ctxKey) return;
    strainState.recording = null;
    if (ev.result) {
      strainState.result = ev.result;
      strainState.status = 'ready';
      if (isTriplaneStrainView(ev.result.view)) {
        strainState.bullseye.record(strainState.studyKey, ev.result);
        const be = strainState.bullseye.getBullseye(strainState.studyKey);
        publishStrainReportSnapshot(strainState.studyKey, strainState.sessionEpoch, ev.result, be);
      }
    } else {
      strainState.status = 'waiting-ed';
    }
    requestOverlayRedraw();
  },
});

function nowClockMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/** Reset live speckle-tracking strain state and 16-region bull's-eye cache (on toggle off or exam entry). */
export function resetAiStrainOverlay(): void {
  const alreadyIdle =
    strainState.status === 'idle' &&
    strainState.ctxKey === '' &&
    strainState.studyKey === '' &&
    strainState.recording === null &&
    strainState.result === null &&
    !strainState.worker.isBusy();
  if (alreadyIdle) return;
  strainState.worker.reset();
  strainState.ctxKey = '';
  strainState.studyKey = '';
  strainState.sessionEpoch = -1;
  strainState.lastSampledFrameId = -1;
  strainState.lastProbeMs = -Infinity;
  strainState.status = 'idle';
  strainState.pendingView = null;
  strainState.recording = null;
  strainState.result = null;
  strainState.bullseye.reset();
  clearLiveAiSnapshot('strain');
}

/** Terminate the dedicated Auto-Strain WebWorker cleanly when `DisplayCanvas` unmounts. */
export function disposeAiStrainOverlay(): void {
  resetAiStrainOverlay();
  strainState.worker.dispose();
}

function ensureInputCanvas(): boolean {
  if (typeof document === 'undefined') return false;
  if (!strainState.inCanvas) {
    const c = document.createElement('canvas');
    c.width = M;
    c.height = M;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;
    strainState.inCanvas = c;
    strainState.inCtx = ctx;
  }
  return Boolean(strainState.inCtx);
}

/** Sample rendered display pixels strictly inside `crop`, un-flipping horizontally when `invertLR` is active. */
function sampleCropGray128(
  sourceCanvas: HTMLCanvasElement,
  crop: SectorCropBox,
  invertLR: boolean,
  out128: Float32Array,
): void {
  const ctx = strainState.inCtx!;
  ctx.imageSmoothingEnabled = true;
  ctx.clearRect(0, 0, M, M);
  ctx.drawImage(sourceCanvas, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, M, M);
  const rgba = ctx.getImageData(0, 0, M, M).data;
  for (let y = 0; y < M; y++) {
    const row = y * M;
    for (let x = 0; x < M; x++) {
      const dstX = invertLR ? M - 1 - x : x;
      const o = (row + x) * 4;
      out128[row + dstX] = (0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!) / 255;
    }
  }
}

export function formatStrainValue(pct: number): string {
  const rounded = Math.round(pct * 10) / 10;
  const abs = Math.abs(rounded).toFixed(1).replace('.', ',');
  if (rounded < -0.05) return `−${abs}%`;
  if (rounded > 0.05) return `+${abs}%`;
  return `0,0%`;
}

/** ASE/EACVI 2025 GLS classification: <= −18% normal (emerald), −16%..−18% borderline (amber), > −16% reduced (rose). */
export function glsStatusColor(glsPct: number): string {
  if (glsPct <= -18.0) return '#34d399';
  if (glsPct <= -16.0) return '#fbbf24';
  return '#fb7185';
}

function drawStatusPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  tone: 'info' | 'active' | 'warn',
  x: number,
  bottomY: number,
): void {
  ctx.save();
  ctx.font = canvasFont(10.5, 'mono');
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const padL = 20;
  const padR = 10;
  const h = 22;
  const y = Math.max(6, bottomY - h);
  const w = Math.ceil(padL + ctx.measureText(text).width + padR);
  ctx.fillStyle = 'rgba(8, 12, 20, 0.82)';
  ctx.strokeStyle =
    tone === 'active'
      ? 'rgba(52, 211, 153, 0.45)'
      : tone === 'warn'
        ? 'rgba(251, 191, 36, 0.45)'
        : 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') ctx.roundRect(x, y, w, h, 5);
  else ctx.rect(x, y, w, h);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = tone === 'active' ? '#34d399' : tone === 'warn' ? '#fbbf24' : '#94a3b8';
  ctx.beginPath();
  ctx.arc(x + 10, y + h / 2, 3, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#e2e8f0';
  ctx.fillText(text, x + padL, y + h / 2 + 0.5);
  ctx.restore();
}

/** Keep tangents continuous even where the ribbon changes colour. */
function traceSpline(ctx: CanvasRenderingContext2D, points: KnotPt[], start = 0, end = points.length - 1): void {
  ctx.beginPath();
  if (!points.length) return;
  ctx.moveTo(points[start]!.x, points[start]!.y);
  for (let i = start; i < end; i++) {
    const { c1, c2, b } = strainCubic(points, i);
    ctx.bezierCurveTo(c1.x, c1.y, c2.x, c2.y, b.x, b.y);
  }
}

/** Paint the color-coded 6-segment myocardial strain ribbon along the 37 tracked knots on the 2D sector. */
function drawStrainRibbon(
  ctx: CanvasRenderingContext2D,
  knots01: readonly KnotPt[],
  segPct: readonly [number, number, number, number, number, number],
  crop: SectorCropBox,
  invertLR: boolean,
  sector: SimOutput['sector'],
): void {
  if (knots01.length < 37) return;
  const toX = (nx: number) => crop.sx + (invertLR ? 1 - nx : nx) * crop.sw;
  const toY = (ny: number) => crop.sy + ny * crop.sh;
  const points = knots01.map((p) => ({ x: toX(p.x), y: toY(p.y) }));

  ctx.save();
  ctx.beginPath();
  ctx.rect(sector.x, sector.y, sector.width, sector.height);
  ctx.clip();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (let seg = 0; seg < 6; seg++) {
    const [r, g, b] = strainColorRgb(segPct[seg]!);
    traceSpline(ctx, points, seg * 6, (seg + 1) * 6);
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.56)`;
    ctx.lineWidth = 7.0;
    ctx.stroke();

    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.94)`;
    ctx.lineWidth = 2.1;
    ctx.stroke();
  }

  ctx.fillStyle = 'rgba(248, 250, 252, 0.88)';
  for (let seg = 0; seg <= 6; seg++) {
    const p = points[seg * 6]!;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.1, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Draw crisp color-only compact ASE/EACVI AHA-17 polar bull's-eye (`R = 42 px`):
 *  - Basal ring (1..6): 0.76–1.00 R
 *  - Mid ring (7..12): 0.50–0.76 R
 *  - Apical ring (13..16): 0.20–0.50 R
 *  - Center cap (17): 0–0.20 R neutral slate (excluded from regional strain quantification per ASE/EACVI 2015)
 * Zero crammed interior numbers on the 42 px thumbnail (numeric labels render cleanly at 12 px inside
 * the large R = 112 px SVG bull's-eye in the report).
 */
export function drawMiniBullseye(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  segments: ReadonlyMap<number, number>,
): void {
  const rCap = radius * 0.20;
  const rAp = radius * 0.50;
  const rMid = radius * 0.76;
  const rBas = radius;

  const drawWedge = (rIn: number, rOut: number, a0: number, a1: number, val: number | undefined) => {
    ctx.beginPath();
    ctx.arc(cx, cy, rOut, a0, a1);
    ctx.arc(cx, cy, rIn, a1, a0, true);
    ctx.closePath();
    if (val !== undefined) {
      const [r, g, b] = strainColorRgb(val);
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.92)`;
    } else {
      ctx.fillStyle = 'rgba(30, 41, 59, 0.70)';
    }
    ctx.fill();
    ctx.strokeStyle = 'rgba(8, 12, 20, 0.92)';
    ctx.lineWidth = 1.1;
    ctx.stroke();
  };

  const sixStep = Math.PI / 3;
  const basalOrder = [1, 2, 3, 4, 5, 6] as const;
  const midOrder = [7, 8, 9, 10, 11, 12] as const;
  for (let i = 0; i < 6; i++) {
    const center = -Math.PI / 2 - i * sixStep;
    const a0 = center - sixStep / 2;
    const a1 = center + sixStep / 2;
    drawWedge(rMid, rBas, a0, a1, segments.get(basalOrder[i]!));
    drawWedge(rAp, rMid, a0, a1, segments.get(midOrder[i]!));
  }

  const fourStep = Math.PI / 2;
  const apicalOrder = [13, 14, 15, 16] as const;
  for (let i = 0; i < 4; i++) {
    const center = -Math.PI / 2 - i * fourStep;
    drawWedge(rCap, rAp, center - fourStep / 2, center + fourStep / 2, segments.get(apicalOrder[i]!));
  }

  // Segment 17 (apical cap): neutral slate center per ASE/EACVI 2015
  ctx.beginPath();
  ctx.arc(cx, cy, rCap, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
  ctx.lineWidth = 0.9;
  ctx.stroke();

  // Crisp subtle outer contour
  ctx.beginPath();
  ctx.arc(cx, cy, rBas, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
  ctx.lineWidth = 0.9;
  ctx.stroke();
}

/** Draw the compact translucent clinical Auto-Strain GLS card (header + 6-segment curves + clean mini bull's-eye). */
function drawStrainCard(
  ctx: CanvasRenderingContext2D,
  res: BeatStrainResult,
  livePhase: number,
  bullseye: BullseyeStrainSummary,
  x: number,
  bottomY: number,
  compact: boolean,
): void {
  const isTriplane = isTriplaneStrainView(res.view);
  const nViews = isTriplane ? bullseye.viewsAcquired.length : 0;
  const displayGls =
    nViews >= 2 && bullseye.meanGlsPct !== null
      ? bullseye.meanGlsPct
      : res.glsPct;
  const viewTag =
    nViews >= 3
      ? '3P'
      : nViews === 2
        ? bullseye.viewsAcquired.map((v) => v.toUpperCase()).join('+')
        : res.view.toUpperCase();

  const provenance = isTriplane ? strainViewLabel(nViews) : 'A5C exploratoria';
  if (compact) {
    const label = nViews === 3 || !isTriplane ? provenance : `GLS · ${provenance}`;
    drawStatusPill(ctx, `${label} ${formatStrainValue(displayGls)} · AVC · ${res.layer}`, 'active', x, bottomY);
    return;
  }

  const W = CARD_W;
  const H = CARD_H;
  const y = Math.max(6, bottomY - H);

  ctx.save();
  ctx.fillStyle = 'rgba(8, 12, 20, 0.86)';
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.34)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') ctx.roundRect(x, y, W, H, 7);
  else ctx.rect(x, y, W, H);
  ctx.fill();
  ctx.stroke();

  const hdrY = y + 13;
  const glsClass = classifyGlsStrain(displayGls);
  const statusHex = glsStatusColor(displayGls);
  ctx.fillStyle = statusHex;
  ctx.beginPath();
  ctx.arc(x + 11, hdrY, 3.2, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = canvasFont(11, 'mono');
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f8fafc';
  const glsPrefix = !isTriplane ? 'Strain' : nViews >= 3 ? 'GLS 3P' : nViews === 2 ? 'GLS 2P' : 'GLS';
  const glsText = `${glsPrefix} ${formatStrainValue(displayGls)}`;
  ctx.fillText(glsText, x + 19, hdrY + 0.5);

  const glsTextW = ctx.measureText(glsText).width;
  ctx.font = canvasFont(9, 'mono');
  ctx.fillStyle = statusHex;
  ctx.fillText(glsClass.shortLabel, x + 25 + glsTextW, hdrY + 0.5);

  ctx.font = canvasFont(9.5, 'mono');
  ctx.textAlign = 'right';
  ctx.fillStyle = '#94a3b8';
  ctx.fillText(viewTag, x + W - 8, hdrY + 0.5);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.beginPath();
  ctx.moveTo(x + 8, y + 23);
  ctx.lineTo(x + W - 8, y + 23);
  ctx.stroke();

  const gx = x + 10;
  const gy = y + 31;
  const gw = isTriplane ? 132 : W - 20;
  const gh = 69;
  const values = res.segmentCurvesPct.flat();
  const yMaxPct = Math.max(5, ...values) + 1;
  const yMinPct = Math.min(-26, ...values) - 1;
  const first = res.phases[0]!;
  const span = res.phases[res.phases.length - 1]! - first;
  const mapX = (ph: number) => gx + Math.max(0, Math.min(1, (ph - first) / span)) * gw;
  const mapY = (pct: number) =>
    gy + Math.max(0, Math.min(1, (yMaxPct - pct) / (yMaxPct - yMinPct))) * gh;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  ctx.moveTo(gx, mapY(0));
  ctx.lineTo(gx + gw, mapY(0));
  ctx.stroke();

  // ASE/EACVI adult normal threshold line (−18 %) so clinicians immediately see normal vs reduced shortening
  ctx.setLineDash([2, 3]);
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.34)';
  ctx.beginPath();
  ctx.moveTo(gx, mapY(-18));
  ctx.lineTo(gx + gw, mapY(-18));
  ctx.stroke();
  ctx.setLineDash([]);

  const traceCurve = (values: number[]) =>
    traceSpline(ctx, res.phases.map((ph, i) => ({ x: mapX(ph), y: mapY(values[i]!) })));
  for (let s = 0; s < 6; s++) {
    traceCurve(res.segmentCurvesPct[s]!);
    ctx.strokeStyle = SEG_CURVE_COLORS[s]!;
    ctx.globalAlpha = 0.80;
    ctx.lineWidth = 1.25;
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  traceCurve(res.glsCurvePct);
  ctx.setLineDash([3, 2]);
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 1.65;
  ctx.stroke();
  ctx.setLineDash([]);

  // The curves include post-systolic shortening. Mark the reporting event separately.
  const avcX = mapX(res.ejectionEnd);
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.8)';
  ctx.beginPath();
  ctx.moveTo(avcX, gy);
  ctx.lineTo(avcX, gy + gh);
  ctx.stroke();
  ctx.font = canvasFont(8, 'mono');
  ctx.fillStyle = '#fbbf24';
  ctx.textAlign = 'left';
  ctx.fillText('AVC', avcX + 2, gy + 2);
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText(`${provenance} · ${res.layer}`, gx, y + H - 6);

  const wrapped = ((livePhase % 1) + 1) % 1;
  const cxPhase = mapX(wrapped < first ? wrapped + 1 : wrapped);
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  ctx.moveTo(cxPhase, gy);
  ctx.lineTo(cxPhase, gy + gh);
  ctx.stroke();

  ctx.font = canvasFont(8, 'mono');
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(148, 163, 184, 0.68)';
  ctx.fillText('0%', gx, mapY(0) - 5);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.78)';
  ctx.fillText('Ref −18%', gx, mapY(-18) + 9);

  // A5C is exploratory. Its trace must not inherit a map from earlier apical views.
  if (isTriplane) drawMiniBullseye(ctx, x + W - 51, y + 69, 42, bullseye.segments);
  ctx.restore();
}

/**
 * Draw real-time, strictly pixel-only Auto-Strain GLS overlay (`EchoFlowNet-Int8 v2` off-main-thread Worker
 * + `MobileEchoUNet` ED seeding) directly over the 2D apical sector. Zero simulator ground-truth access;
 * strictly disabled in exam mode.
 */
export function drawAiStrainLayer(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
): void {
  if (!imageStrainOn(st) || st.mode === 'exam') {
    resetAiStrainOverlay();
    return;
  }

  if (
    hud.acquisition &&
    ((hud.acquisition.caseId !== undefined && hud.acquisition.caseId !== st.caseId) ||
      (hud.acquisition.sessionEpoch !== undefined && hud.acquisition.sessionEpoch !== st.sessionEpoch))
  ) {
    resetAiStrainOverlay();
    return;
  }

  const m = hud.sector;
  if (m.width < 32 || m.height < 32) return;

  const acq = hud.acquisition ?? null;
  const settings = acq?.settings ?? st.settings;
  const probe = acq?.probe ?? st.probe;
  const patient = acq?.patient ?? st.patient;

  const ecg = st.ui.showEcg ? ecgLayoutOf(hud, modality) : null;
  const ecgTop = ecg ? ecg.y : hud.height - 8;
  const frozenClear = hud.frozen ? 44 : 8;
  const rawBottomY = Math.min(m.y + m.height - 6, ecgTop - frozenClear);
  const tgcActive = settings.tgcDb.some((db) => db !== 0);
  const gsBar = computeGrayscaleBarGeometry(m, hud.width, m.height, tgcActive, settings.dynamicRangeDb);
  const gsClearBottom = gsBar.visible ? gsBar.by + gsBar.bh + 18 : 0;
  let cardX = 10;
  let compact = hud.width < 460 || m.height < 260 || rawBottomY < CARD_H + 6;
  if (!compact && gsBar.visible && rawBottomY - CARD_H < gsClearBottom) {
    if (hud.width >= gsBar.bx + 44 + CARD_W + 130) {
      cardX = gsBar.bx + 44;
    } else {
      compact = true;
    }
  }
  const cardBottomY = Math.max(compact ? 30 : CARD_H + 6, rawBottomY);

  if (modality !== '2d') {
    strainState.worker.reset();
    strainState.recording = null;
    strainState.status = 'idle';
    strainState.pendingView = null;
    clearLiveAiSnapshot('strain');
    drawStatusPill(ctx, 'Strain · Solo 2D apical', 'info', cardX, cardBottomY);
    return;
  }

  // Wide surveys otherwise squeeze the LV laterally in the square flow grid.
  // Keep a centred 6:5 window, with exactly the same mapping for the ribbon.
  const sectorBox = sectorCropBox(m);
  const sw = Math.min(sectorBox.sw, Math.round(1.2 * sectorBox.sh));
  const crop = { ...sectorBox, sw, sx: sectorBox.sx + (sectorBox.sw - sw) / 2 };
  const aspectX = crop.sw / Math.max(1, crop.sh);
  const studyKey = `${st.caseId}|${st.sessionEpoch}|${st.anatomy}`;
  const ctxKey = [
    studyKey,
    probeKey(probe),
    patientKey(patient),
    settings.depthCm,
    settings.sectorDeg,
    settings.zoom.toFixed(2),
    settings.zoom > 1.001 ? settings.focusCm.toFixed(1) : '0',
    m.apexY.toFixed(1),
    m.pxPerCm.toFixed(2),
    `${crop.sx},${crop.sy},${crop.sw},${crop.sh}`,
  ].join('|');

  if (studyKey !== strainState.studyKey) {
    strainState.worker.reset();
    strainState.studyKey = studyKey;
    strainState.sessionEpoch = st.sessionEpoch;
    strainState.bullseye.reset();
    clearLiveAiSnapshot('strain');
  }
  if (ctxKey !== strainState.ctxKey) {
    strainState.worker.reset();
    strainState.ctxKey = ctxKey;
    strainState.lastProbeMs = -Infinity;
    strainState.status = 'idle';
    strainState.pendingView = null;
    strainState.recording = null;
    strainState.result = null;
    clearLiveAiSnapshot('strain');
  }

  // Freezing mid-beat drops any partial recording & cancels pending worker replies
  if (hud.frozen && strainState.recording) {
    strainState.worker.reset();
    strainState.recording = null;
    strainState.status = 'idle';
    strainState.pendingView = null;
  }

  const liveAcqSynced =
    !acq ||
    (probeKey(acq.probe) === probeKey(st.probe) &&
      patientKey(acq.patient) === patientKey(st.patient) &&
      acq.settings.depthCm === st.settings.depthCm &&
      acq.settings.sectorDeg === st.settings.sectorDeg &&
      Math.abs(acq.settings.zoom - st.settings.zoom) < 1e-3 &&
      (st.settings.zoom <= 1.001 || Math.abs(acq.settings.focusCm - st.settings.focusCm) < 1e-2));

  const nowMs = nowClockMs();
  const canSample =
    !hud.frozen &&
    !st.presetAnim &&
    liveAcqSynced &&
    hud.frameId !== strainState.lastSampledFrameId &&
    Boolean(sourceCanvas) &&
    sourceCanvas!.width >= crop.sx + crop.sw &&
    sourceCanvas!.height >= crop.sy + crop.sh &&
    ensureInputCanvas();

  if (canSample && !strainState.result) {
    const phase = hud.phase >= 0 && hud.phase < 1 ? hud.phase : ((hud.phase % 1) + 1) % 1;
    // Freeze the landmark with the ED frame. At completion the HUD belongs
    // to the next beat, whose ejection time can differ (especially in AF).
    const marks = acq?.phaseMarks ?? st.phaseMarks;
    const ejectionEnd = marks?.ejectionEnd;
    // Aim for the frame nearest MVC. At QRS onset the closing leaflets
    // can still shift the inferred basal endpoints by several pixels.
    const halfFrame = 0.5 / Math.max(1, hud.cadenceHz * hud.rrS);
    const edStart = Math.max(0, (marks?.mitralClose ?? 0) - Math.min(halfFrame, 0.015));
    const nearEd = phase >= edStart && phase < edStart + ED_PHASE_WINDOW &&
      ejectionEnd !== undefined && ejectionEnd > phase && ejectionEnd < 1;
    const rec = strainState.recording;

    if (!rec) {
      const cooldown =
        strainState.status === 'waiting-ed' && nearEd
          ? WAITING_ED_PROBE_COOLDOWN_MS
          : VIEW_PROBE_INTERVAL_MS;
      if (nowMs - strainState.lastProbeMs >= cooldown) {
        strainState.lastSampledFrameId = hud.frameId;
        sampleCropGray128(sourceCanvas!, crop, Boolean(m.invertLR), strainState.buf128);
        const cov = sectorVisibleFraction(m, sectorBox);
        const segment = (gray: Float32Array) => segmentGrayscale128(gray, crop, m.pxPerCm, false, cov, {
          apexX: (m.x ?? 0) + m.apexX,
          apexY: (m.y ?? 0) + m.apexY,
          depthCm: m.depthCm,
          pxPerCm: m.pxPerCm,
        });
        const seg = segment(strainState.buf128);
        strainState.lastProbeMs = nowClockMs();
        if (!isStrainApicalView(seg.viewClass) || seg.viewConfidence < 0.45) {
          strainState.status = 'non-apical';
          strainState.pendingView = null;
          clearLiveAiSnapshot('strain');
        } else {
          const fsThr =
            seg.viewClass === 'a5c' ? FORESHORTENING_STRAIN_A5C_DEG : FORESHORTENING_STRAIN_DEG;
          const foreshortened =
            seg.foreshorteningDeg !== null && seg.foreshorteningDeg >= fsThr;
          if (!isTriplaneStrainView(seg.viewClass) || foreshortened) {
            clearLiveAiSnapshot('strain');
          }
          if (foreshortened) {
            strainState.status = 'foreshortened';
            strainState.pendingView = seg.viewClass;
          } else if (!nearEd) {
            strainState.status = 'waiting-ed';
            strainState.pendingView = seg.viewClass;
          } else {
            let knots0 = extractLvWallKnotsFromMask(seg.mask, aspectX);
            if (!knots0 && !settings.neuralRefiner && seg.lvPixels > 0 && seg.myoPixels > 0) {
              // Unrefined speckle can obscure a thin wall. Retry ED segmentation
              // once with darker midtones, keeping the original pixels for flow.
              const retry = segment(strainState.buf128.map(v => v ** 1.15));
              strainState.lastProbeMs = nowClockMs();
              if (retry.viewClass === seg.viewClass && retry.viewConfidence >= 0.45 &&
                  retry.foreshorteningDeg !== null && retry.foreshorteningDeg < fsThr) {
                // Either segmentation can veto an atrial crossing.
                for (let i = 0; i < retry.mask.length; i++) {
                  if (seg.mask[i] === AI_CLASS_LA) retry.mask[i] = AI_CLASS_LA;
                }
                knots0 = extractLvWallKnotsFromMask(retry.mask, aspectX);
              }
            }
            if (knots0) {
              downsample128To96(strainState.buf128, strainState.buf96);
              strainState.recording = {
                view: seg.viewClass,
                ejectionEnd,
                beatIndex: hud.beatIndex,
                aspectX,
                liveKnots: knots0,
                liveSegPct: [0, 0, 0, 0, 0, 0],
                sampleCount: 1,
                lastPhase: phase,
                maxPhase: phase,
                lastStepMs: nowMs,
                finishing: false,
              };
              strainState.status = 'recording';
              strainState.pendingView = seg.viewClass;
              strainState.worker.start({
                ctxKey,
                frameId: hud.frameId,
                view: seg.viewClass,
                phase,
                ejectionEnd,
                aspectX,
                knots0,
                frame96: strainState.buf96,
              });
            } else {
              strainState.status = 'waiting-ed';
              strainState.pendingView = seg.viewClass;
            }
          }
        }
      }
    } else if (!rec.finishing) {
      const prevPhase = rec.lastPhase;
      const wrapped = hud.beatIndex !== rec.beatIndex || phase < prevPhase - 0.35;
      // Bypass ordinary decimation for the closest frame(s) at closure.
      const gap = Math.abs(phase - rec.ejectionEnd);
      const nearAvc = phase > prevPhase && gap <= AVC_PHASE_TOLERANCE &&
        gap < Math.abs(prevPhase - rec.ejectionEnd);
      const progressed = phase - prevPhase >= STEP_MIN_PHASE;
      const due = nowMs - rec.lastStepMs >= STEP_MIN_MS;

      const nextBeat = hud.beatIndex === rec.beatIndex + 1;
      if (nextBeat && nearEd && rec.sampleCount >= MIN_WRAP_SAMPLES &&
          rec.maxPhase >= Math.max(MIN_WRAP_MAX_PHASE, rec.ejectionEnd + AVC_PHASE_TOLERANCE)) {
        strainState.lastSampledFrameId = hud.frameId;
        sampleCropGray128(sourceCanvas!, crop, Boolean(m.invertLR), strainState.buf128);
        downsample128To96(strainState.buf128, strainState.buf96);
        rec.finishing = true;
        strainState.worker.finish({
          ctxKey,
          phase,
          frameId: hud.frameId,
          frame96: strainState.buf96,
        });
      } else if (wrapped && !(nextBeat && phase < edStart)) {
        strainState.worker.reset();
        strainState.recording = null;
        strainState.status = 'waiting-ed';
      } else if (nearAvc || (progressed && due && rec.sampleCount < MAX_BEAT_SAMPLES)) {
        strainState.lastSampledFrameId = hud.frameId;
        sampleCropGray128(sourceCanvas!, crop, Boolean(m.invertLR), strainState.buf128);
        downsample128To96(strainState.buf128, strainState.buf96);
        rec.lastPhase = phase;
        if (phase > rec.maxPhase) rec.maxPhase = phase;
        rec.lastStepMs = nowClockMs();
        strainState.worker.step({
          ctxKey,
          frameId: hud.frameId,
          phase,
          frame96: strainState.buf96,
        });
      }
    }
  }

  if (strainState.result) {
    const res = strainState.result;
    const interp = interpolateStrainAtPhase(res, hud.phase);
    drawStrainRibbon(ctx, interp.knots01, interp.segPct, crop, Boolean(m.invertLR), m);
    const be = strainState.bullseye.getBullseye(studyKey);
    drawStrainCard(ctx, res, hud.phase, be, cardX, cardBottomY, compact);
    return;
  }

  if (strainState.recording) {
    const rec = strainState.recording;
    const invS = 1 / S;
    const knots01 = rec.liveKnots.map((p) => ({ x: (p.x + 0.5) * invS, y: (p.y + 0.5) * invS }));
    drawStrainRibbon(ctx, knots01, rec.liveSegPct, crop, Boolean(m.invertLR), m);
    drawStatusPill(ctx, `Strain ${rec.view.toUpperCase()} · Rastreo…`, 'active', cardX, cardBottomY);
    return;
  }

  if (strainState.status === 'foreshortened') {
    drawStatusPill(ctx, 'Strain · Ápex acortado (ajustar plano)', 'warn', cardX, cardBottomY);
  } else if (strainState.status === 'non-apical') {
    drawStatusPill(ctx, 'Strain · Ir a vista apical (A4C/A2C/A3C)', 'info', cardX, cardBottomY);
  } else if (strainState.status === 'waiting-ed' && strainState.pendingView) {
    drawStatusPill(
      ctx,
      `Strain ${strainState.pendingView.toUpperCase()} · Esperando latido…`,
      'active',
      cardX,
      cardBottomY,
    );
  } else if (hud.frozen) {
    drawStatusPill(ctx, 'Strain · Reanude 1 latido en 2D apical', 'info', cardX, cardBottomY);
  } else {
    drawStatusPill(ctx, 'Strain · Analizando plano…', 'info', cardX, cardBottomY);
  }
}
