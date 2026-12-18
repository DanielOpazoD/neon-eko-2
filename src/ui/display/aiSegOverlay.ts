import { probeKey } from '@/simulator/core/acquisitionKeys';
import {
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  AI_VIEW_LABELS,
  AiBeatTracker,
  AiFacTracker,
  sectorCropBox,
  sectorVisibleFraction,
  segmentGrayscale96,
  type AiBeatSummary,
  type AiFacSummary,
  type AiSegmentationResult,
  type SectorCropBox,
} from '@/simulator/ai/mobileEchoUnet';
import type { SimOutput } from '@/simulator/core/protocol';
import type { AcquisitionSettings, ImagingModality } from '@/simulator/renderer/types';
import type { SimStore } from '@/app/store';
import { canvasFont } from '../canvasFonts';
import { computeGrayscaleBarGeometry } from './grayscaleBar';

const S = AI_INPUT_SIZE;
const LIVE_INFERENCE_INTERVAL_MS = 120;

export interface AiPoint {
  x: number;
  y: number;
}

export interface AiSmoothContours {
  lvEndo: AiPoint[];
  lvEpi: AiPoint[];
  laEndo: AiPoint[];
  rvEndo: AiPoint[];
  raEndo: AiPoint[];
}

export interface AiReadoutBadge {
  /** Complete single-line clinical summary (backwards-compatible string). */
  text: string;
  /** Compact first line (`IA · Vista · 98%`) for 2-line stacked layout when horizontal space is tight. */
  header: string;
  /** Optional progressive metric tokens (`['VI 95 mL', 'FE ~60%', 'AI 12,1 cm²', 'VD 14,3 cm²']`) for line 2. */
  metrics: string[];
  tone: 'high' | 'mid' | 'low';
}

interface AiOverlayState {
  inCanvas: HTMLCanvasElement | null;
  inCtx: CanvasRenderingContext2D | null;
  inBuf: Float32Array;
  outCanvas: HTMLCanvasElement | null;
  outCtx: CanvasRenderingContext2D | null;
  outImg: ImageData | null;
  lastRunMs: number;
  lastHud: SimOutput | null;
  lastFrameKey: string;
  lastGeomKey: string;
  lastFacCtxKey: string;
  lastResult: AiSegmentationResult | null;
  lastContours: AiSmoothContours | null;
  lastBeat: AiBeatSummary | null;
  lastFac: AiFacSummary | null;
  tracker: AiBeatTracker;
  facTracker: AiFacTracker;
}

const aiState: AiOverlayState = {
  inCanvas: null,
  inCtx: null,
  inBuf: new Float32Array(S * S),
  outCanvas: null,
  outCtx: null,
  outImg: null,
  lastRunMs: -Infinity,
  lastHud: null,
  lastFrameKey: '',
  lastGeomKey: '',
  lastFacCtxKey: '',
  lastResult: null,
  lastContours: null,
  lastBeat: null,
  lastFac: null,
  tracker: new AiBeatTracker(),
  facTracker: new AiFacTracker(),
};

/** Reset cached AI inference state and rolling beat EF/FAC history (e.g., when toggled off or entering exam mode). */
export function resetAiSegOverlay(): void {
  aiState.lastRunMs = -Infinity;
  aiState.lastHud = null;
  aiState.lastFrameKey = '';
  aiState.lastGeomKey = '';
  aiState.lastFacCtxKey = '';
  aiState.lastResult = null;
  aiState.lastContours = null;
  aiState.lastBeat = null;
  aiState.lastFac = null;
  aiState.tracker.reset();
  aiState.facTracker.reset();
}

function ensureCanvases(): boolean {
  if (typeof document === 'undefined') return false;
  if (!aiState.inCanvas) {
    const c = document.createElement('canvas');
    c.width = S;
    c.height = S;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;
    aiState.inCanvas = c;
    aiState.inCtx = ctx;
  }
  if (!aiState.outCanvas) {
    const c = document.createElement('canvas');
    c.width = S;
    c.height = S;
    const ctx = c.getContext('2d');
    if (!ctx) return false;
    aiState.outCanvas = c;
    aiState.outCtx = ctx;
    aiState.outImg = new ImageData(S, S);
  }
  return Boolean(aiState.inCtx && aiState.outCtx && aiState.outImg);
}

/** Paint silky translucent all-chamber fills onto the 96x96 offscreen surface (sharp borders are vector splines). */
function paintSoftFillToSurface(mask: Uint8Array, img: ImageData): void {
  const data = img.data;
  data.fill(0);
  for (let i = 0; i < S * S; i++) {
    const cls = mask[i]!;
    if (cls === 0) continue;
    const o = i * 4;
    if (cls === AI_CLASS_LV) {
      data[o] = 56;
      data[o + 1] = 189;
      data[o + 2] = 248;
      data[o + 3] = 24;
    } else if (cls === AI_CLASS_MYO) {
      data[o] = 52;
      data[o + 1] = 211;
      data[o + 2] = 153;
      data[o + 3] = 20;
    } else if (cls === AI_CLASS_LA) {
      data[o] = 251;
      data[o + 1] = 191;
      data[o + 2] = 36;
      data[o + 3] = 20;
    } else if (cls === AI_CLASS_RV) {
      data[o] = 167;
      data[o + 1] = 139;
      data[o + 2] = 250;
      data[o + 3] = 22;
    } else if (cls === AI_CLASS_RA) {
      data[o] = 251;
      data[o + 1] = 113;
      data[o + 2] = 133;
      data[o + 3] = 18;
    }
  }
}

/**
 * Extract the dominant closed boundary loop of a binary region on the 96x96 mask using oriented
 * pixel-grid edges (with deterministic rightmost-turn saddle resolution), map into display coordinates,
 * and apply 3-pass closed Laplacian smoothing so contours render as smooth clinical splines.
 */
export function extractSmoothContour(
  mask: Uint8Array,
  inside: (cls: number) => boolean,
  crop: SectorCropBox,
): AiPoint[] {
  const stride = S + 1;
  const edges = new Map<number, number[]>();
  const addEdge = (a: number, b: number) => {
    const list = edges.get(a);
    if (list) list.push(b);
    else edges.set(a, [b]);
  };
  const at = (x: number, y: number): boolean =>
    x >= 0 && x < S && y >= 0 && y < S && inside(mask[y * S + x]!);

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      if (!at(x, y)) continue;
      if (!at(x, y - 1)) addEdge(y * stride + x, y * stride + (x + 1));
      if (!at(x + 1, y)) addEdge(y * stride + (x + 1), (y + 1) * stride + (x + 1));
      if (!at(x, y + 1)) addEdge((y + 1) * stride + (x + 1), (y + 1) * stride + x);
      if (!at(x - 1, y)) addEdge((y + 1) * stride + x, y * stride + x);
    }
  }

  /** At a 2-edge saddle vertex, pick the sharpest right turn (keeping inside on the right) to prevent figure-8 merges. */
  const pickNext = (prevKey: number, currKey: number, outs: number[]): number => {
    if (outs.length === 1) return outs.pop()!;
    const py = Math.floor(prevKey / stride),
      px = prevKey - py * stride;
    const cy = Math.floor(currKey / stride),
      cx = currKey - cy * stride;
    const idx0 = cx - px,
      idy0 = cy - py;
    const rx = -idy0,
      ry = idx0;
    for (let i = 0; i < outs.length; i++) {
      const nk = outs[i]!;
      const ny = Math.floor(nk / stride),
        nx = nk - ny * stride;
      if (nx - cx === rx && ny - cy === ry) {
        outs.splice(i, 1);
        return nk;
      }
    }
    return outs.pop()!;
  };

  let bestLoop: number[] = [];
  for (const [startKey, outs] of edges) {
    while (outs.length > 0) {
      const loop: number[] = [startKey];
      let prev = startKey;
      let curr = outs.pop()!;
      let guard = 0;
      while (curr !== startKey && guard++ < S * S * 4) {
        loop.push(curr);
        const nextList = edges.get(curr);
        if (!nextList || nextList.length === 0) break;
        const nxt = pickNext(prev, curr, nextList);
        prev = curr;
        curr = nxt;
      }
      if (curr === startKey && loop.length > bestLoop.length) {
        bestLoop = loop;
      }
    }
  }

  if (bestLoop.length < 6) return [];

  const sx = crop.sw / S;
  const sy = crop.sh / S;
  let pts: AiPoint[] = bestLoop.map((k) => {
    const gy = Math.floor(k / stride);
    const gx = k - gy * stride;
    return { x: crop.sx + gx * sx, y: crop.sy + gy * sy };
  });

  for (let pass = 0; pass < 3; pass++) {
    const n = pts.length;
    const next: AiPoint[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const prev = pts[(i - 1 + n) % n]!;
      const cur = pts[i]!;
      const nxt = pts[(i + 1) % n]!;
      next[i] = {
        x: 0.25 * prev.x + 0.5 * cur.x + 0.25 * nxt.x,
        y: 0.25 * prev.y + 0.5 * cur.y + 0.25 * nxt.y,
      };
    }
    pts = next;
  }
  return pts;
}

/** Extract smoothed LV, epicardial, LA, RV, and RA vector contours from a 96x96 mask. */
export function extractAiContours(mask: Uint8Array, crop: SectorCropBox): AiSmoothContours {
  return {
    lvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LV, crop),
    lvEpi: extractSmoothContour(mask, (c) => c === AI_CLASS_LV || c === AI_CLASS_MYO, crop),
    laEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LA, crop),
    rvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_RV, crop),
    raEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_RA, crop),
  };
}

function strokeSmoothLoop(
  ctx: CanvasRenderingContext2D,
  pts: readonly AiPoint[],
  color: string,
  lineWidth: number,
  dash?: readonly number[],
): void {
  if (pts.length < 6) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(pts[0]!.x, pts[0]!.y);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i]!.x, pts[i]!.y);
  ctx.closePath();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  if (dash) ctx.setLineDash([...dash]);
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.52)';
  ctx.lineWidth = lineWidth + 1.5;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  ctx.restore();
}

const fmtArea = (cm2: number): string => cm2.toFixed(1).replace('.', ',');

/** Build the concise Spanish clinical badge purely from pixel-only MobileEchoUNet v2 output. */
export function formatAiReadout(
  res: AiSegmentationResult | null,
  beat: AiBeatSummary | null,
  modality: ImagingModality,
  fac: AiFacSummary | null = null,
): AiReadoutBadge {
  if (modality === 'color' || modality === 'cmm') {
    const header = 'IA · Solo en B-mode 2D';
    return { text: header, header, metrics: [], tone: 'low' };
  }
  if (!res) {
    const header = 'IA · Analizando…';
    return { text: header, header, metrics: [], tone: 'low' };
  }
  const viewConfPct = Math.round(res.viewConfidence * 100);
  const segConfPct = Math.round(res.confidence * 100);
  const viewLabel = AI_VIEW_LABELS[res.viewClass] ?? 'Vista';

  if (res.viewClass === 'other' || res.viewConfidence < 0.45) {
    const header = `IA · Conf ${viewConfPct}%`;
    return { text: header, header, metrics: [], tone: 'low' };
  }

  // Non-segmented acoustic views (PLAX, PSAX Ao, Subcostal, Supraesternal): honest neural view recognition only
  if (res.segMode === 'view-only') {
    const header = `IA · ${viewLabel} · ${viewConfPct}%`;
    return {
      text: header,
      header,
      metrics: [],
      tone: res.viewConfidence >= 0.75 ? 'high' : 'mid',
    };
  }

  if (res.confidence < 0.5) {
    const header = `IA · ${viewLabel} · Conf ${segConfPct}%`;
    return { text: header, header, metrics: [], tone: 'low' };
  }

  const tone: 'high' | 'mid' = res.confidence >= 0.75 ? 'high' : 'mid';
  const header = `IA · ${viewLabel} · ${segConfPct}%`;

  if (res.segMode === 'rv-focused' && res.rvAreaCm2 !== null) {
    const metrics: string[] = [`VD ${fmtArea(res.rvAreaCm2)} cm²`];
    if (fac) metrics.push(`FAC ~${Math.round(fac.facPct)}%`);
    if (res.raAreaCm2 !== null) metrics.push(`AD ${fmtArea(res.raAreaCm2)} cm²`);
    return {
      text: [`IA · ${viewLabel}`, ...metrics, `${segConfPct}%`].join(' · '),
      header,
      metrics,
      tone,
    };
  }

  if (res.segMode === 'psax' && res.lvAreaCm2 !== null) {
    const metrics: string[] = [`VI ${fmtArea(res.lvAreaCm2)} cm²`];
    if (fac) metrics.push(`FAC ~${Math.round(fac.facPct)}%`);
    return {
      text: [`IA · ${viewLabel}`, ...metrics, `${segConfPct}%`].join(' · '),
      header,
      metrics,
      tone,
    };
  }

  if (res.lvVolumeMl !== null) {
    const metrics: string[] = [`VI ${Math.round(res.lvVolumeMl)} mL`];
    if (beat) metrics.push(`FE ~${Math.round(beat.efPct)}%`);
    if (res.laAreaCm2 !== null) metrics.push(`AI ${fmtArea(res.laAreaCm2)} cm²`);
    if (res.viewClass === 'a4c' && res.rvAreaCm2 !== null) {
      metrics.push(`VD ${fmtArea(res.rvAreaCm2)} cm²`);
    }
    return {
      text: [`IA · ${viewLabel}`, ...metrics, `${segConfPct}%`].join(' · '),
      header,
      metrics,
      tone,
    };
  }

  const fallback = `IA · ${viewLabel} · ${viewConfPct}%`;
  return { text: fallback, header: fallback, metrics: [], tone: 'mid' };
}

/** Fit progressive metric tokens (`['VI 95 mL', 'FE ~60%', ...]`) cleanly within `maxTextW` px. */
function fitTokensToWidth(
  ctx: CanvasRenderingContext2D,
  tokens: readonly string[],
  maxTextW: number,
): string {
  for (let keep = tokens.length; keep >= 1; keep--) {
    const s = tokens.slice(0, keep).join(' · ');
    if (ctx.measureText(s).width <= maxTextW) return s;
  }
  return truncateToWidth(ctx, tokens[0] ?? '', maxTextW);
}

function truncateToWidth(ctx: CanvasRenderingContext2D, text: string, maxTextW: number): string {
  if (ctx.measureText(text).width <= maxTextW) return text;
  let end = text.length;
  while (end > 4 && ctx.measureText(`${text.slice(0, end)}…`).width > maxTextW) end--;
  return `${text.slice(0, end)}…`;
}

function drawAiBadge(
  ctx: CanvasRenderingContext2D,
  badge: AiReadoutBadge,
  hud: SimOutput,
  roomMode: boolean,
  settings: AcquisitionSettings,
): void {
  const padL = 20;
  const padR = 9;
  const padMetricX = 9;
  const singleH = 22;
  const stackedH = 38;
  const r = 6;

  // Measure live DOM top-left (.img-seg) and top-right (.hud-tr) obstacles in canvas coordinates
  let x = 10;
  let y = roomMode ? 76 : hud.sector.height < 260 ? 44 : 48;
  let hudTrLeft = hud.width - 10;
  let hudTrBottom = 0;

  if (typeof document !== 'undefined') {
    const segEl = document.querySelector('.img-seg');
    const wrapEl = segEl?.closest('.display-wrap');
    if (segEl && wrapEl) {
      const sr = segEl.getBoundingClientRect();
      const wr = wrapEl.getBoundingClientRect();
      if (wr.height > 0 && wr.width > 0 && sr.height > 0) {
        const bottomCanvasY = ((sr.bottom - wr.top) / wr.height) * hud.height;
        if (Number.isFinite(bottomCanvasY) && bottomCanvasY > 20) {
          y = Math.round(bottomCanvasY + 6);
        }
        const trEl = wrapEl.querySelector('.hud-tr');
        if (trEl) {
          const tr = trEl.getBoundingClientRect();
          if (tr.width > 0 && tr.height > 0) {
            hudTrLeft = ((tr.left - wr.left) / wr.width) * hud.width;
            hudTrBottom = ((tr.bottom - wr.top) / wr.height) * hud.height;
          }
        }
      }
    }
  }

  ctx.save();
  ctx.font = canvasFont(10.5, 'mono');
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';

  // Compute safe right ceiling: stay strictly clear of the blue probe orientation dot at sector apex AND .hud-tr
  const checkBudget = (boxX: number, boxY: number, boxH: number): number => {
    let rightLimit = hud.width - 10;
    if (boxY < hudTrBottom + 6) {
      rightLimit = Math.min(rightLimit, hudTrLeft - 10);
    }
    const nearApexDot =
      hud.sector.apexX > boxX + 120 &&
      boxY < hud.sector.apexY + 34 &&
      boxY + boxH > hud.sector.apexY - 12;
    if (nearApexDot) {
      rightLimit = Math.min(rightLimit, hud.sector.apexX - 22);
    }
    return Math.max(116, rightLimit - boxX);
  };

  // Avoid left grayscale calibration wedge / active TGC strip whenever wrapped .img-seg pushes badge downward
  const tgcActive = settings.tgcDb.some((db) => db !== 0);
  const gbar = computeGrayscaleBarGeometry(
    hud.sector,
    hud.width,
    hud.sector.height,
    tgcActive,
    settings.dynamicRangeDb,
  );
  const shiftForLeftRail = (boxY: number, boxH: number): number => {
    if (gbar.visible && boxY + boxH > gbar.by - 6 && boxY < gbar.by + gbar.bh + 22) {
      return Math.max(10, Math.ceil(gbar.bx + gbar.bw + 12));
    }
    if (tgcActive && boxY + boxH > 84 && boxY < hud.sector.height - 60) {
      return 34;
    }
    return 10;
  };

  // Decide single-line vs compact 2-line clinical glass card
  const singleTextW = ctx.measureText(badge.text).width;
  const singleBoxW = Math.ceil(padL + singleTextW + padR);
  const singleX = shiftForLeftRail(y, singleH);
  const singleMaxW = checkBudget(singleX, y, singleH);
  const useStacked = badge.metrics.length > 0 && singleBoxW > singleMaxW;

  const h = useStacked ? stackedH : singleH;
  // Clamp vertically inside the active sector band without ever jumping back up onto .img-seg
  y = Math.min(Math.max(4, hud.sector.height - h - 4), y);
  x = shiftForLeftRail(y, h);
  const maxW = checkBudget(x, y, h);

  let line1 = '';
  let line2 = '';
  let w = 0;

  if (useStacked) {
    line1 = truncateToWidth(ctx, badge.header, Math.max(60, maxW - padL - padR));
    ctx.font = canvasFont(10, 'mono');
    line2 = fitTokensToWidth(ctx, badge.metrics, Math.max(60, maxW - padMetricX * 2));
    const w2 = ctx.measureText(line2).width + padMetricX * 2;
    ctx.font = canvasFont(10.5, 'mono');
    const w1 = padL + ctx.measureText(line1).width + padR;
    w = Math.min(maxW, Math.ceil(Math.max(w1, w2)));
  } else {
    line1 = truncateToWidth(ctx, badge.text, Math.max(60, maxW - padL - padR));
    w = Math.min(maxW, Math.ceil(padL + ctx.measureText(line1).width + padR));
  }

  ctx.fillStyle = 'rgba(8, 12, 20, 0.80)';
  ctx.strokeStyle =
    badge.tone === 'high'
      ? 'rgba(56, 189, 248, 0.38)'
      : badge.tone === 'mid'
        ? 'rgba(251, 191, 36, 0.36)'
        : 'rgba(148, 163, 184, 0.24)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
  ctx.fill();
  ctx.stroke();

  const row1Y = useStacked ? y + 11.5 : y + h / 2;
  ctx.fillStyle = badge.tone === 'high' ? '#34d399' : badge.tone === 'mid' ? '#fbbf24' : '#94a3b8';
  ctx.beginPath();
  ctx.arc(x + 10, row1Y, 3, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = canvasFont(10.5, 'mono');
  ctx.fillStyle = badge.tone === 'low' ? '#cbd5e1' : '#f1f5f9';
  ctx.fillText(line1, x + padL, row1Y + 0.5);

  if (useStacked && line2) {
    ctx.font = canvasFont(10, 'mono');
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(line2, x + padMetricX, y + 27.5);
  }
  ctx.restore();
}

/**
 * Draw real-time, strictly pixel-only MobileEchoUNet v2 multi-chamber contours & 14-view readout over the 2D sector.
 * Reads ONLY the rendered B-mode display canvas pixels (never `hud.structure` or simulator ground truth).
 */
export function drawAiSegLayer(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
): void {
  const acq = hud.frozen && hud.acquisition ? hud.acquisition : null;
  const settings = acq?.settings ?? st.settings;

  if (modality === 'color' || modality === 'cmm') {
    resetAiSegOverlay();
    const badge = formatAiReadout(null, null, modality, null);
    drawAiBadge(ctx, badge, hud, st.ui.roomMode, settings);
    return;
  }

  const m = hud.sector;
  if (m.width < 32 || m.height < 32) return;
  const crop: SectorCropBox = sectorCropBox(m);
  const sectorCov = sectorVisibleFraction(m, crop);
  const geomKey = `${st.caseId}|${st.sessionEpoch}|${m.invertLR ? 1 : 0}|${modality}|${crop.sx},${crop.sy},${crop.sw},${crop.sh}|${m.pxPerCm.toFixed(2)}`;
  const frameKey = `${geomKey}|${hud.frameId}`;
  const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const geomChanged = geomKey !== aiState.lastGeomKey;
  const frameChanged = frameKey !== aiState.lastFrameKey;
  const paintedNewHud = hud !== aiState.lastHud;
  const shouldInfer =
    Boolean(sourceCanvas) &&
    sourceCanvas!.width >= crop.sx + crop.sw &&
    sourceCanvas!.height >= crop.sy + crop.sh &&
    (aiState.lastResult === null ||
      geomChanged ||
      (hud.frozen && (frameChanged || paintedNewHud)) ||
      (!hud.frozen && frameChanged && nowMs - aiState.lastRunMs >= LIVE_INFERENCE_INTERVAL_MS));

  const probe = acq?.probe ?? st.probe;
  // Exclude invertLR (mirror-invariant in v2) so flipping L/R while live or frozen preserves rolling EF/FAC;
  // use live st.settings.zoom matching FrameCompositor's frozen zoom scan-conversion.
  const baseCtxKey = `${st.caseId}|${st.sessionEpoch}|${probeKey(probe)}|${settings.depthCm}|${settings.sectorDeg}|${st.settings.zoom.toFixed(2)}|${modality}`;

  if (shouldInfer && ensureCanvases()) {
    const inCtx = aiState.inCtx!;
    inCtx.imageSmoothingEnabled = true;
    inCtx.clearRect(0, 0, S, S);
    inCtx.drawImage(sourceCanvas!, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, S, S);
    const rgba = inCtx.getImageData(0, 0, S, S).data;
    const buf = aiState.inBuf;
    for (let i = 0; i < S * S; i++) {
      const o = i * 4;
      buf[i] = (0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!) / 255;
    }
    const res = segmentGrayscale96(buf, crop, m.pxPerCm, Boolean(m.invertLR), sectorCov);
    aiState.lastResult = res;
    aiState.lastContours = res.segMode === 'view-only' ? null : extractAiContours(res.mask, crop);
    aiState.lastHud = hud;
    aiState.lastGeomKey = geomKey;
    aiState.lastFrameKey = frameKey;
    aiState.lastRunMs = nowMs;

    // Key LV beat tracker strictly on baseCtxKey so transient a4c<->a2c or single-frame dips never wipe 2.4 s EF history
    const beatVol =
      res.segMode === 'apical-bi' || res.segMode === 'apical-lv' ? res.lvVolumeMl : null;
    aiState.lastBeat = hud.frozen
      ? aiState.tracker.summary(baseCtxKey)
      : aiState.tracker.push(baseCtxKey, hud.timeS, beatVol, res.confidence);

    // Key FAC tracker by baseCtxKey + mode (rv-focused vs psax), keeping active FAC key on transient view-only dips
    if (res.segMode === 'rv-focused' || res.segMode === 'psax') {
      const facKey = `${baseCtxKey}|${res.segMode}`;
      aiState.lastFacCtxKey = facKey;
      const facArea = res.segMode === 'rv-focused' ? res.rvAreaCm2 : res.lvAreaCm2;
      aiState.lastFac = hud.frozen
        ? aiState.facTracker.summary(facKey)
        : aiState.facTracker.push(facKey, hud.timeS, facArea, res.confidence);
    } else if (aiState.lastFacCtxKey.startsWith(`${baseCtxKey}|`)) {
      aiState.lastFac = hud.frozen
        ? aiState.facTracker.summary(aiState.lastFacCtxKey)
        : aiState.facTracker.push(aiState.lastFacCtxKey, hud.timeS, null, 0);
    } else {
      aiState.lastFacCtxKey = '';
      aiState.lastFac = null;
    }

    paintSoftFillToSurface(res.mask, aiState.outImg!);
    aiState.outCtx!.putImageData(aiState.outImg!, 0, 0);
  }

  const res = aiState.lastResult;
  const contours = aiState.lastContours;
  if (res && res.segMode !== 'view-only' && aiState.outCanvas && res.confidence >= 0.25) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.x, m.y, m.width, m.height);
    ctx.clip();
    const alpha =
      res.confidence >= 0.5
        ? 0.94
        : Math.max(0.22, 0.22 + 0.72 * ((res.confidence - 0.25) / 0.25));
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(aiState.outCanvas, res.crop.sx, res.crop.sy, res.crop.sw, res.crop.sh);
    if (contours) {
      strokeSmoothLoop(ctx, contours.lvEpi, 'rgba(52, 211, 153, 0.78)', 1.5, [5, 3]);
      strokeSmoothLoop(ctx, contours.raEndo, 'rgba(251, 113, 133, 0.86)', 1.6);
      strokeSmoothLoop(ctx, contours.rvEndo, 'rgba(167, 139, 250, 0.92)', 1.75);
      strokeSmoothLoop(ctx, contours.laEndo, 'rgba(251, 191, 36, 0.88)', 1.65);
      strokeSmoothLoop(ctx, contours.lvEndo, 'rgba(56, 189, 248, 0.96)', 1.9);
    }
    ctx.restore();
  }

  const beat = hud.frozen ? aiState.tracker.summary(baseCtxKey) : aiState.lastBeat;
  const facKey =
    res && (res.segMode === 'rv-focused' || res.segMode === 'psax')
      ? `${baseCtxKey}|${res.segMode}`
      : aiState.lastFacCtxKey.startsWith(`${baseCtxKey}|`)
        ? aiState.lastFacCtxKey
        : '';
  const fac = hud.frozen ? (facKey ? aiState.facTracker.summary(facKey) : null) : aiState.lastFac;
  const badge = formatAiReadout(res, beat, modality, fac);
  drawAiBadge(ctx, badge, hud, st.ui.roomMode, settings);
}
