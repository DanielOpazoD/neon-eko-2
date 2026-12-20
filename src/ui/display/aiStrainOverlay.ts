import { patientKey, probeKey } from '@/simulator/core/acquisitionKeys';
import {
  AI_INPUT_SIZE,
  sectorCropBox,
  sectorVisibleFraction,
  segmentGrayscale128,
  type SectorCropBox,
} from '@/simulator/ai/mobileEchoUnet';
import {
  AiBullseyeStrainCache,
  FLOW_INPUT_SIZE,
  advanceStrainKnots,
  downsample128To96,
  extractLvWallKnotsFromMask,
  finalizeBeatStrainFromTrajectories,
  interpolateStrainAtPhase,
  isStrainApicalView,
  isTriplaneStrainView,
  measureSegmentLengths,
  strainColorRgb,
  type BeatStrainResult,
  type BullseyeStrainSummary,
  type KnotPt,
  type StrainApicalView,
} from '@/simulator/ai/echoStrainFlow';
import type { SimOutput } from '@/simulator/core/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import { imageStrainOn, type SimStore } from '@/app/store';
import { canvasFont } from '../canvasFonts';
import { ecgLayoutOf } from '../ecgTrace';
import { computeGrayscaleBarGeometry } from './grayscaleBar';

const M = AI_INPUT_SIZE; // 128
const S = FLOW_INPUT_SIZE; // 96
const STEP_MIN_MS = 35;
const STEP_MIN_PHASE = 0.065;
const ED_PHASE_WINDOW = 0.12;
const VIEW_PROBE_INTERVAL_MS = 450;
const WAITING_ED_PROBE_COOLDOWN_MS = 160;
const MIN_WRAP_SAMPLES = 5;
const MIN_WRAP_MAX_PHASE = 0.58;
const MAX_BEAT_SAMPLES = 18;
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
  viewConf: number;
  rawKnots: KnotPt[][];
  len0: [number, number, number, number, number, number];
  phases: number[];
  prevBufIdx: 0 | 1;
  maxPhase: number;
  lastStepMs: number;
}

interface AiStrainOverlayState {
  inCanvas: HTMLCanvasElement | null;
  inCtx: CanvasRenderingContext2D | null;
  buf128: Float32Array;
  buf96: [Float32Array, Float32Array];
  ctxKey: string;
  studyKey: string;
  lastSampledFrameId: number;
  lastProbeMs: number;
  status: 'idle' | 'non-apical' | 'waiting-ed' | 'recording' | 'ready';
  pendingView: StrainApicalView | null;
  recording: StrainRecording | null;
  result: BeatStrainResult | null;
  bullseye: AiBullseyeStrainCache;
}

const strainState: AiStrainOverlayState = {
  inCanvas: null,
  inCtx: null,
  buf128: new Float32Array(M * M),
  buf96: [new Float32Array(S * S), new Float32Array(S * S)],
  ctxKey: '',
  studyKey: '',
  lastSampledFrameId: -1,
  lastProbeMs: -Infinity,
  status: 'idle',
  pendingView: null,
  recording: null,
  result: null,
  bullseye: new AiBullseyeStrainCache(),
};

function nowClockMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/** Reset live speckle-tracking strain state and 17-segment bull's-eye cache (on toggle off or exam entry). */
export function resetAiStrainOverlay(): void {
  strainState.ctxKey = '';
  strainState.studyKey = '';
  strainState.lastSampledFrameId = -1;
  strainState.lastProbeMs = -Infinity;
  strainState.status = 'idle';
  strainState.pendingView = null;
  strainState.recording = null;
  strainState.result = null;
  strainState.bullseye.reset();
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

function glsStatusColor(glsPct: number): string {
  if (glsPct <= -14.5) return '#34d399';
  if (glsPct <= -11.0) return '#fbbf24';
  return '#fb7185';
}

function drawStatusPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  tone: 'info' | 'active',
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
  ctx.strokeStyle = tone === 'active' ? 'rgba(52, 211, 153, 0.45)' : 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') ctx.roundRect(x, y, w, h, 5);
  else ctx.rect(x, y, w, h);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = tone === 'active' ? '#34d399' : '#94a3b8';
  ctx.beginPath();
  ctx.arc(x + 10, y + h / 2, 3, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#e2e8f0';
  ctx.fillText(text, x + padL, y + h / 2 + 0.5);
  ctx.restore();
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

  ctx.save();
  ctx.beginPath();
  ctx.rect(sector.x, sector.y, sector.width, sector.height);
  ctx.clip();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (let seg = 0; seg < 6; seg++) {
    const [r, g, b] = strainColorRgb(segPct[seg]!);
    const k0 = seg * 6;
    const k1 = k0 + 6;
    ctx.beginPath();
    ctx.moveTo(toX(knots01[k0]!.x), toY(knots01[k0]!.y));
    for (let k = k0 + 1; k <= k1; k++) {
      ctx.lineTo(toX(knots01[k]!.x), toY(knots01[k]!.y));
    }
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.56)`;
    ctx.lineWidth = 7.0;
    ctx.stroke();

    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.94)`;
    ctx.lineWidth = 2.1;
    ctx.stroke();
  }

  ctx.fillStyle = 'rgba(248, 250, 252, 0.88)';
  for (let seg = 0; seg <= 6; seg++) {
    const p = knots01[seg * 6]!;
    ctx.beginPath();
    ctx.arc(toX(p.x), toY(p.y), 2.1, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Draw compact ASE/EACVI 17-segment AHA polar bull's-eye:
 *  - Basal ring (1..6): 1 Anterior (12h), 2 AntSept (10h), 3 InfSept (8h), 4 Inferior (6h), 5 InfLat (4h), 6 AntLat (2h)
 *  - Mid ring (7..12): same angular layout
 *  - Apical ring (13..16): 13 Ant (12h), 14 Sept (9h), 15 Inf (6h), 16 Lat (3h)
 *  - Center cap: 17 Apex
 */
function drawMiniBullseye(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  segments: ReadonlyMap<number, number>,
): void {
  const rCap = radius * 0.25;
  const rAp = radius * 0.52;
  const rMid = radius * 0.76;
  const rBas = radius;

  const drawWedge = (
    rIn: number,
    rOut: number,
    a0: number,
    a1: number,
    val: number | undefined,
    radialBias = 0.5,
  ) => {
    ctx.beginPath();
    ctx.arc(cx, cy, rOut, a0, a1);
    ctx.arc(cx, cy, rIn, a1, a0, true);
    ctx.closePath();
    if (val !== undefined) {
      const [r, g, b] = strainColorRgb(val);
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.90)`;
    } else {
      ctx.fillStyle = 'rgba(30, 41, 59, 0.68)';
    }
    ctx.fill();
    ctx.strokeStyle = 'rgba(8, 12, 20, 0.85)';
    ctx.lineWidth = 0.9;
    ctx.stroke();

    if (val !== undefined && rOut - rIn >= 8) {
      const midA = 0.5 * (a0 + a1);
      const midR = rIn + (rOut - rIn) * radialBias;
      const tx = cx + Math.cos(midA) * midR;
      const ty = cy + Math.sin(midA) * midR;
      ctx.font = canvasFont(6.6);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = val <= -13 ? '#f8fafc' : '#0f172a';
      ctx.fillText(String(Math.round(val)), tx, ty + 0.3);
    }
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
    const isHoriz = i === 1 || i === 3;
    drawWedge(
      rCap,
      rAp,
      center - fourStep / 2,
      center + fourStep / 2,
      segments.get(apicalOrder[i]!),
      isHoriz ? 0.58 : 0.5,
    );
  }

  const v17 = segments.get(17);
  ctx.beginPath();
  ctx.arc(cx, cy, rCap, 0, Math.PI * 2);
  if (v17 !== undefined) {
    const [r, g, b] = strainColorRgb(v17);
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.94)`;
  } else {
    ctx.fillStyle = 'rgba(30, 41, 59, 0.72)';
  }
  ctx.fill();
  ctx.strokeStyle = 'rgba(8, 12, 20, 0.85)';
  ctx.lineWidth = 0.9;
  ctx.stroke();
  if (v17 !== undefined) {
    ctx.font = canvasFont(6.6);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = v17 <= -13 ? '#f8fafc' : '#0f172a';
    ctx.fillText(String(Math.round(v17)), cx, cy + 0.3);
  }
}

/** Draw the compact translucent clinical Auto-Strain GLS card (header + 6-segment curves + 17-segment bull's-eye). */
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

  if (compact) {
    drawStatusPill(ctx, `GLS ${formatStrainValue(displayGls)} · ${viewTag}`, 'active', x, bottomY);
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
  ctx.fillStyle = glsStatusColor(displayGls);
  ctx.beginPath();
  ctx.arc(x + 11, hdrY, 3.2, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = canvasFont(11, 'mono');
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f8fafc';
  const glsPrefix = nViews >= 3 ? 'GLS 3P' : nViews === 2 ? 'GLS 2P' : 'GLS';
  ctx.fillText(`${glsPrefix} ${formatStrainValue(displayGls)}`, x + 19, hdrY + 0.5);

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
  const gw = 132;
  const gh = 74;
  const yMaxPct = 5;
  const yMinPct = -26;
  const mapX = (ph: number) => gx + Math.max(0, Math.min(1, ph)) * gw;
  const mapY = (pct: number) =>
    gy + Math.max(0, Math.min(1, (yMaxPct - pct) / (yMaxPct - yMinPct))) * gh;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  ctx.moveTo(gx, mapY(0));
  ctx.lineTo(gx + gw, mapY(0));
  ctx.stroke();

  ctx.setLineDash([2, 3]);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
  ctx.beginPath();
  ctx.moveTo(gx, mapY(-20));
  ctx.lineTo(gx + gw, mapY(-20));
  ctx.stroke();
  ctx.setLineDash([]);

  const T = res.phases.length;
  for (let s = 0; s < 6; s++) {
    const curve = res.segmentCurvesPct[s]!;
    ctx.beginPath();
    for (let t = 0; t < T; t++) {
      const px = mapX(res.phases[t]!);
      const py = mapY(curve[t]!);
      if (t === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = SEG_CURVE_COLORS[s]!;
    ctx.globalAlpha = 0.80;
    ctx.lineWidth = 1.25;
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  ctx.beginPath();
  for (let t = 0; t < T; t++) {
    const px = mapX(res.phases[t]!);
    const py = mapY(res.glsCurvePct[t]!);
    if (t === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.setLineDash([3, 2]);
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 1.65;
  ctx.stroke();
  ctx.setLineDash([]);

  const cxPhase = mapX(((livePhase % 1) + 1) % 1);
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
  ctx.fillText('−20%', gx, mapY(-20) + 9);

  drawMiniBullseye(ctx, x + W - 51, y + 69, 42, bullseye.segments);
  ctx.restore();
}

/**
 * Draw real-time, strictly pixel-only Auto-Strain GLS overlay (`EchoFlowNet-Int8` + `MobileEchoUNet` ED seeding)
 * directly over the 2D apical sector. Zero simulator ground-truth access; strictly disabled in exam mode.
 */
export function drawAiStrainLayer(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
): void {
  // Defensive exam & toggle guard (even if invoked directly outside overlayDraw)
  if (!imageStrainOn(st)) {
    resetAiStrainOverlay();
    return;
  }

  // Drop stale in-flight frames belonging to a previous case/session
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

  // Always key off the frame's own acquisition metadata (never future live store state before worker renders)
  const acq = hud.acquisition ?? null;
  const settings = acq?.settings ?? st.settings;
  const probe = acq?.probe ?? st.probe;
  const patient = acq?.patient ?? st.patient;

  // Safe bottom-left anchor strictly above ECG trace, frozen quick-measure strip, and grayscale bar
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
    strainState.recording = null;
    strainState.status = 'idle';
    strainState.pendingView = null;
    drawStatusPill(ctx, 'Strain · Solo 2D apical', 'info', cardX, cardBottomY);
    return;
  }

  const crop: SectorCropBox = sectorCropBox(m);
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
    strainState.studyKey = studyKey;
    strainState.bullseye.reset();
  }
  if (ctxKey !== strainState.ctxKey) {
    strainState.ctxKey = ctxKey;
    // Do NOT reset lastSampledFrameId here so a stale already-painted frame can never re-seed the new ctxKey
    strainState.lastProbeMs = -Infinity;
    strainState.status = 'idle';
    strainState.pendingView = null;
    strainState.recording = null;
    strainState.result = null;
  }

  // Freezing mid-beat drops any partial recording so unfreezing never bridges across stale beats
  if (hud.frozen && strainState.recording) {
    strainState.recording = null;
    strainState.status = 'idle';
    strainState.pendingView = null;
  }

  // Skip live sampling while an in-flight worker frame lags behind a pending live probe/settings change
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
    liveAcqSynced &&
    hud.frameId !== strainState.lastSampledFrameId &&
    Boolean(sourceCanvas) &&
    sourceCanvas!.width >= crop.sx + crop.sw &&
    sourceCanvas!.height >= crop.sy + crop.sh &&
    ensureInputCanvas();

  if (canSample && !strainState.result) {
    const phase = ((hud.phase % 1) + 1) % 1;
    const rec = strainState.recording;

    if (!rec) {
      const nearEd = phase < ED_PHASE_WINDOW;
      const cooldown = strainState.status === 'waiting-ed' && nearEd
        ? WAITING_ED_PROBE_COOLDOWN_MS
        : VIEW_PROBE_INTERVAL_MS;
      if (nowMs - strainState.lastProbeMs >= cooldown) {
        strainState.lastSampledFrameId = hud.frameId;
        sampleCropGray128(sourceCanvas!, crop, Boolean(m.invertLR), strainState.buf128);
        const cov = sectorVisibleFraction(m, crop);
        const seg = segmentGrayscale128(strainState.buf128, crop, m.pxPerCm, false, cov, {
          apexX: (m.x ?? 0) + m.apexX,
          apexY: (m.y ?? 0) + m.apexY,
          depthCm: m.depthCm,
          pxPerCm: m.pxPerCm,
        });
        const afterMs = nowClockMs();
        strainState.lastProbeMs = afterMs;
        if (!isStrainApicalView(seg.viewClass) || seg.viewConfidence < 0.45) {
          strainState.status = 'non-apical';
          strainState.pendingView = null;
        } else if (!nearEd) {
          strainState.status = 'waiting-ed';
          strainState.pendingView = seg.viewClass;
        } else {
          const knots0 = extractLvWallKnotsFromMask(seg.mask);
          if (knots0) {
            downsample128To96(strainState.buf128, strainState.buf96[0]);
            strainState.recording = {
              view: seg.viewClass,
              viewConf: seg.viewConfidence,
              rawKnots: [knots0],
              len0: measureSegmentLengths(knots0),
              phases: [phase],
              prevBufIdx: 0,
              maxPhase: phase,
              lastStepMs: afterMs,
            };
            strainState.status = 'recording';
            strainState.pendingView = seg.viewClass;
          } else {
            strainState.status = 'waiting-ed';
            strainState.pendingView = seg.viewClass;
          }
        }
      }
    } else {
      const prevPhase = rec.phases[rec.phases.length - 1]!;
      const wrapped = phase < prevPhase - 0.35;
      const progressed = phase - prevPhase >= STEP_MIN_PHASE;
      const due = nowMs - rec.lastStepMs >= STEP_MIN_MS;

      if (wrapped && rec.rawKnots.length >= MIN_WRAP_SAMPLES && rec.maxPhase >= MIN_WRAP_MAX_PHASE) {
        strainState.lastSampledFrameId = hud.frameId;
        const nextIdx: 0 | 1 = rec.prevBufIdx === 0 ? 1 : 0;
        sampleCropGray128(sourceCanvas!, crop, Boolean(m.invertLR), strainState.buf128);
        downsample128To96(strainState.buf128, strainState.buf96[nextIdx]);
        const lastKnots = advanceStrainKnots(
          rec.rawKnots[rec.rawKnots.length - 1]!,
          strainState.buf96[rec.prevBufIdx],
          strainState.buf96[nextIdx],
        );
        rec.rawKnots.push(lastKnots);
        rec.phases.push(1.0);
        const done = finalizeBeatStrainFromTrajectories(rec.rawKnots, rec.phases, rec.view, true);
        strainState.recording = null;
        if (done) {
          strainState.result = done;
          strainState.status = 'ready';
          if (isTriplaneStrainView(done.view)) {
            strainState.bullseye.record(studyKey, done);
          }
        } else {
          strainState.status = 'waiting-ed';
        }
      } else if (wrapped) {
        strainState.recording = null;
        strainState.status = 'waiting-ed';
      } else if (progressed && due && rec.rawKnots.length < MAX_BEAT_SAMPLES) {
        strainState.lastSampledFrameId = hud.frameId;
        const nextIdx: 0 | 1 = rec.prevBufIdx === 0 ? 1 : 0;
        sampleCropGray128(sourceCanvas!, crop, Boolean(m.invertLR), strainState.buf128);
        downsample128To96(strainState.buf128, strainState.buf96[nextIdx]);
        const nextKnots = advanceStrainKnots(
          rec.rawKnots[rec.rawKnots.length - 1]!,
          strainState.buf96[rec.prevBufIdx],
          strainState.buf96[nextIdx],
        );
        rec.rawKnots.push(nextKnots);
        rec.phases.push(phase);
        rec.prevBufIdx = nextIdx;
        if (phase > rec.maxPhase) rec.maxPhase = phase;
        // Record completion timestamp AFTER neural pass so back-to-back frames respect cooldown
        rec.lastStepMs = nowClockMs();
      }
    }
  }

  // Render completed beat strain ribbon + sleek clinical card (zero allocations in bull's-eye cache)
  if (strainState.result) {
    const res = strainState.result;
    const interp = interpolateStrainAtPhase(res, hud.phase);
    drawStrainRibbon(ctx, interp.knots01, interp.segPct, crop, Boolean(m.invertLR), m);
    const be = strainState.bullseye.getBullseye(studyKey);
    drawStrainCard(ctx, res, hud.phase, be, cardX, cardBottomY, compact);
    return;
  }

  // Render live in-progress tracking ribbon + concise status pill (zero per-frame trajectory cloning)
  if (strainState.recording) {
    const rec = strainState.recording;
    const curKnots = rec.rawKnots[rec.rawKnots.length - 1]!;
    const invS = 1 / S;
    const knots01 = curKnots.map((p) => ({ x: p.x * invS, y: p.y * invS }));
    const curLens = measureSegmentLengths(curKnots);
    const liveSegPct: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
    for (let s = 0; s < 6; s++) {
      const l0 = rec.len0[s]!;
      liveSegPct[s] = l0 > 1e-3 ? Math.max(-45, Math.min(20, ((curLens[s]! - l0) / l0) * 100)) : 0;
    }
    drawStrainRibbon(ctx, knots01, liveSegPct, crop, Boolean(m.invertLR), m);
    drawStatusPill(ctx, `Strain ${rec.view.toUpperCase()} · Rastreo…`, 'active', cardX, cardBottomY);
    return;
  }

  if (strainState.status === 'non-apical') {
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
