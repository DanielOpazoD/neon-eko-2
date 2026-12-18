import { probeKey } from '@/simulator/core/acquisitionKeys';
import {
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_INPUT_SIZE,
  AiBeatTracker,
  sectorCropBox,
  segmentGrayscale96,
  type AiBeatSummary,
  type AiSegmentationResult,
  type SectorCropBox,
} from '@/simulator/ai/mobileEchoUnet';
import type { SimOutput } from '@/simulator/core/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { SimStore } from '@/app/store';
import { canvasFont } from '../canvasFonts';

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
  lastResult: AiSegmentationResult | null;
  lastContours: AiSmoothContours | null;
  lastBeat: AiBeatSummary | null;
  tracker: AiBeatTracker;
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
  lastResult: null,
  lastContours: null,
  lastBeat: null,
  tracker: new AiBeatTracker(),
};

/** Reset cached AI inference state and rolling beat EF history (e.g., when toggled off or entering exam mode). */
export function resetAiSegOverlay(): void {
  aiState.lastRunMs = -Infinity;
  aiState.lastHud = null;
  aiState.lastFrameKey = '';
  aiState.lastGeomKey = '';
  aiState.lastResult = null;
  aiState.lastContours = null;
  aiState.lastBeat = null;
  aiState.tracker.reset();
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

/** Paint silky translucent chamber fills onto the 96x96 offscreen surface (sharp borders are vector splines). */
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
  // Map start vertex key -> array of outgoing end vertex keys (max 2 at saddle corners)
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
      // Oriented clockwise around inside pixels so chained edges form closed outer boundaries
      if (!at(x, y - 1)) addEdge(y * stride + x, y * stride + (x + 1));
      if (!at(x + 1, y)) addEdge(y * stride + (x + 1), (y + 1) * stride + (x + 1));
      if (!at(x, y + 1)) addEdge((y + 1) * stride + (x + 1), (y + 1) * stride + x);
      if (!at(x - 1, y)) addEdge((y + 1) * stride + x, y * stride + x);
    }
  }

  /** At a 2-edge saddle vertex, pick the sharpest right turn (keeping inside on the right) to prevent figure-8 merges. */
  const pickNext = (prevKey: number, currKey: number, outs: number[]): number => {
    if (outs.length === 1) return outs.pop()!;
    const py = Math.floor(prevKey / stride), px = prevKey - py * stride;
    const cy = Math.floor(currKey / stride), cx = currKey - cy * stride;
    const idx0 = cx - px, idy0 = cy - py;
    // Right turn relative to incoming (idx0, idy0) in screen coords (+x right, +y down) is (-idy0, idx0)
    const rx = -idy0, ry = idx0;
    for (let i = 0; i < outs.length; i++) {
      const nk = outs[i]!;
      const ny = Math.floor(nk / stride), nx = nk - ny * stride;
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

  // Map grid vertices to display canvas coordinates
  const sx = crop.sw / S;
  const sy = crop.sh / S;
  let pts: AiPoint[] = bestLoop.map((k) => {
    const gy = Math.floor(k / stride);
    const gx = k - gy * stride;
    return { x: crop.sx + gx * sx, y: crop.sy + gy * sy };
  });

  // 3-pass closed Laplacian smoothing (0.25 prev + 0.50 cur + 0.25 next) keeps vertex count bounded & silky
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

/** Extract smoothed LV endocardial, LV epicardial, and LA endocardial vector contours from a 96x96 mask. */
export function extractAiContours(mask: Uint8Array, crop: SectorCropBox): AiSmoothContours {
  return {
    lvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LV, crop),
    lvEpi: extractSmoothContour(mask, (c) => c === AI_CLASS_LV || c === AI_CLASS_MYO, crop),
    laEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LA, crop),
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
  // Subtle dark halo keeps contours crisp over bright specular pericardium & hypertrophic walls
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.52)';
  ctx.lineWidth = lineWidth + 1.5;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  ctx.restore();
}

/** Build the concise Spanish clinical badge string purely from pixel-only MobileEchoUNet output. */
export function formatAiReadout(
  res: AiSegmentationResult | null,
  beat: AiBeatSummary | null,
  modality: ImagingModality,
): { text: string; tone: 'high' | 'mid' | 'low' } {
  if (modality === 'color' || modality === 'cmm') {
    return { text: 'IA · Solo en B-mode 2D', tone: 'low' };
  }
  if (!res) {
    return { text: 'IA · Analizando…', tone: 'low' };
  }
  const confPct = Math.round(res.confidence * 100);
  if (res.confidence < 0.5 || res.lvVolumeMl === null) {
    return { text: `IA · Conf ${confPct}% · vista apical 2D`, tone: 'low' };
  }
  const parts: string[] = [`IA · VI ${Math.round(res.lvVolumeMl)} mL`];
  if (beat) parts.push(`FE ~${Math.round(beat.efPct)}%`);
  if (res.laAreaCm2 !== null) parts.push(`AI ${res.laAreaCm2.toFixed(1).replace('.', ',')} cm²`);
  parts.push(`${confPct}%`);
  return {
    text: parts.join(' · '),
    tone: res.confidence >= 0.75 ? 'high' : 'mid',
  };
}

function drawAiBadge(
  ctx: CanvasRenderingContext2D,
  text: string,
  tone: 'high' | 'mid' | 'low',
  hud: SimOutput,
  roomMode: boolean,
): void {
  const x = 10;
  // Sit cleanly below .img-seg (adapts dynamically to roomMode case title & wrapped narrow rows)
  let y = roomMode ? 76 : hud.sector.height < 260 ? 44 : 48;
  if (typeof document !== 'undefined') {
    const segEl = document.querySelector('.img-seg');
    const wrapEl = segEl?.closest('.display-wrap');
    if (segEl && wrapEl) {
      const sr = segEl.getBoundingClientRect();
      const wr = wrapEl.getBoundingClientRect();
      if (wr.height > 0 && sr.height > 0) {
        const bottomCanvasY = ((sr.bottom - wr.top) / wr.height) * hud.height;
        if (Number.isFinite(bottomCanvasY) && bottomCanvasY > 24 && bottomCanvasY < hud.sector.height - 30) {
          y = Math.round(bottomCanvasY + 6);
        }
      }
    }
  }
  ctx.save();
  ctx.font = canvasFont(10.5, 'mono');
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  const tw = ctx.measureText(text).width;
  const padL = 20;
  const padR = 9;
  const w = Math.ceil(padL + tw + padR);
  const h = 22;
  const r = 6;

  // Dark clinical glass pill (guarded roundRect fallback for older browsers/test mocks)
  ctx.fillStyle = 'rgba(8, 12, 20, 0.78)';
  ctx.strokeStyle =
    tone === 'high'
      ? 'rgba(56, 189, 248, 0.38)'
      : tone === 'mid'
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

  // Status dot
  ctx.fillStyle = tone === 'high' ? '#34d399' : tone === 'mid' ? '#fbbf24' : '#94a3b8';
  ctx.beginPath();
  ctx.arc(x + 10, y + h / 2, 3, 0, Math.PI * 2);
  ctx.fill();

  // Crisp tabular readout
  ctx.fillStyle = tone === 'low' ? '#cbd5e1' : '#f1f5f9';
  ctx.fillText(text, x + padL, y + h / 2 + 0.5);
  ctx.restore();
}

/**
 * Draw real-time, strictly pixel-only MobileEchoUNet LV/Myo/LA contours and clinical readout over the 2D sector.
 * Reads ONLY the rendered B-mode display canvas pixels (never `hud.structure` or simulator ground truth).
 */
export function drawAiSegLayer(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
): void {
  if (modality === 'color' || modality === 'cmm') {
    resetAiSegOverlay();
    const { text, tone } = formatAiReadout(null, null, modality);
    drawAiBadge(ctx, text, tone, hud, st.ui.roomMode);
    return;
  }

  const m = hud.sector;
  if (m.width < 32 || m.height < 32) return;
  const crop: SectorCropBox = sectorCropBox(m);
  const geomKey = `${st.caseId}|${st.sessionEpoch}|${m.invertLR ? 1 : 0}|${modality}|${crop.sx},${crop.sy},${crop.sw},${crop.sh}|${m.pxPerCm.toFixed(2)}`;
  const frameKey = `${geomKey}|${hud.frameId}`;
  const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const geomChanged = geomKey !== aiState.lastGeomKey;
  const frameChanged = frameKey !== aiState.lastFrameKey;
  // Fresh SimOutput reference arrives right after drawImage paints frozen display remaps (gain/DR/TGC/invertLR)
  const paintedNewHud = hud !== aiState.lastHud;
  const shouldInfer =
    Boolean(sourceCanvas) &&
    sourceCanvas!.width >= crop.sx + crop.sw &&
    sourceCanvas!.height >= crop.sy + crop.sh &&
    (aiState.lastResult === null ||
      geomChanged ||
      (hud.frozen && (frameChanged || paintedNewHud)) ||
      (!hud.frozen && frameChanged && nowMs - aiState.lastRunMs >= LIVE_INFERENCE_INTERVAL_MS));

  const acq = hud.frozen && hud.acquisition ? hud.acquisition : null;
  const probe = acq?.probe ?? st.probe;
  const settings = acq?.settings ?? st.settings;
  const ctxKey = `${st.caseId}|${st.sessionEpoch}|${probeKey(probe)}|${settings.depthCm}|${settings.sectorDeg}|${settings.zoom.toFixed(2)}|${m.invertLR ? 1 : 0}|${modality}`;

  if (shouldInfer && ensureCanvases()) {
    const inCtx = aiState.inCtx!;
    inCtx.imageSmoothingEnabled = true;
    inCtx.clearRect(0, 0, S, S);
    inCtx.drawImage(sourceCanvas!, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, S, S);
    const rgba = inCtx.getImageData(0, 0, S, S).data;
    const buf = aiState.inBuf;
    // Standard Rec.601 luminance handles gray, sepia, blue, or any clinical B-mode tint map cleanly
    for (let i = 0; i < S * S; i++) {
      const o = i * 4;
      buf[i] = (0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!) / 255;
    }
    const res = segmentGrayscale96(buf, crop, m.pxPerCm);
    aiState.lastResult = res;
    aiState.lastContours = extractAiContours(res.mask, crop);
    aiState.lastHud = hud;
    aiState.lastGeomKey = geomKey;
    aiState.lastFrameKey = frameKey;
    aiState.lastRunMs = nowMs;

    aiState.lastBeat = hud.frozen
      ? aiState.tracker.summary(ctxKey)
      : aiState.tracker.push(ctxKey, hud.timeS, res.lvVolumeMl, res.confidence);

    paintSoftFillToSurface(res.mask, aiState.outImg!);
    aiState.outCtx!.putImageData(aiState.outImg!, 0, 0);
  }

  const res = aiState.lastResult;
  const contours = aiState.lastContours;
  if (res && aiState.outCanvas && res.confidence >= 0.25) {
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
      // Silky HiDPI clinical vector splines (epicardium -> LA -> LV endocardium on top)
      strokeSmoothLoop(ctx, contours.lvEpi, 'rgba(52, 211, 153, 0.78)', 1.5, [5, 3]);
      strokeSmoothLoop(ctx, contours.laEndo, 'rgba(251, 191, 36, 0.88)', 1.65);
      strokeSmoothLoop(ctx, contours.lvEndo, 'rgba(56, 189, 248, 0.96)', 1.9);
    }
    ctx.restore();
  }

  const beat = hud.frozen ? aiState.tracker.summary(ctxKey) : aiState.lastBeat;
  const { text, tone } = formatAiReadout(res, beat, modality);
  drawAiBadge(ctx, text, tone, hud, st.ui.roomMode);
}
