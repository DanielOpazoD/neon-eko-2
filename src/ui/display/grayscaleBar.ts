import {
  CLINICAL_GREY_CURVE,
  HIGH_CONTRAST_GAMMA,
  S_CURVE_MIX,
  vividGrayCurve,
} from '@/simulator/renderer/postprocess/grayCurves';
import { tintGrayFloat } from '@/simulator/renderer/postprocess/tintMap';
import type { AcquisitionSettings } from '@/simulator/renderer/types';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import { canvasFont } from '../canvasFonts';

export interface GrayscaleBarGeometry {
  visible: boolean;
  bx: number;
  by: number;
  bw: number;
  bh: number;
  drLabel: string;
}

/** Evaluates the active console B-mode gray curve (0..1 → 0..255) identically to `applyConsole`. */
export function evaluateGrayMap(norm: number, grayMap: AcquisitionSettings['grayMap']): number {
  const y = norm <= 0 ? 0 : norm >= 1 ? 1 : norm;
  if (grayMap === 'vivid') {
    return vividGrayCurve(y) * 255;
  }
  if (grayMap === 'clinical') {
    return ((Math.pow(1 + CLINICAL_GREY_CURVE, y) - 1) / CLINICAL_GREY_CURVE) * 255;
  }
  if (grayMap === 's-curve') {
    const s = y * y * (3 - 2 * y);
    return (y * (1 - S_CURVE_MIX) + s * S_CURVE_MIX) * 255;
  }
  if (grayMap === 'high-contrast') {
    return Math.pow(y, HIGH_CONTRAST_GAMMA) * 255;
  }
  return y * 255;
}

/**
 * Samples `steps` vertical RGB entries from bottom (black, 0) to top (peak white/tint, 1)
 * matching the live gray-map transfer curve and clinical chroma tint map.
 */
export function sampleGrayscaleRamp(
  steps: number,
  grayMap: AcquisitionSettings['grayMap'],
  tintMap: AcquisitionSettings['tintMap'],
): [number, number, number][] {
  const n = Math.max(2, Math.floor(steps));
  const out: [number, number, number][] = [];
  const rgb: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const norm = i / (n - 1);
    const gray = evaluateGrayMap(norm, grayMap);
    tintGrayFloat(gray, tintMap, rgb);
    out.push([rgb[0], rgb[1], rgb[2]]);
  }
  return out;
}

/**
 * Computes layout for the clinical grayscale calibration wedge on the left margin of 2D/Color
 * frames. Hidden automatically on compact viewports or when the user TGC curve is active on the
 * left edge.
 */
export function computeGrayscaleBarGeometry(
  sector: SectorMapping,
  width: number,
  sectorH: number,
  tgcActive: boolean,
  dynamicRangeDb: number,
): GrayscaleBarGeometry {
  const drLabel = `${Math.round(dynamicRangeDb)} dB`;
  if (tgcActive || width < 420 || sectorH < 320) {
    return { visible: false, bx: 0, by: 0, bw: 0, bh: 0, drLabel };
  }
  const bw = 7;
  const bh = Math.min(112, Math.max(76, Math.round(sectorH * 0.16)));
  const bx = 14;
  // Sit below the top-left HUD (~82px) and comfortably above the lower sector wing & ECG band.
  const minTop = Math.max(88, Math.round(sector.apexY + 34));
  const maxTop = Math.max(minTop, sectorH - bh - 76);
  const by = Math.min(maxTop, Math.max(minTop, Math.round(sector.apexY + sector.depthCm * sector.pxPerCm * 0.22)));
  return { visible: true, bx, by, bw, bh, drLabel };
}

type RampCanvas = HTMLCanvasElement | OffscreenCanvas;
type RampContext2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

const GRAY_RAMP_CACHE_MAX = 4;
const grayRampCache = new Map<string, RampCanvas>();

function createOffscreenRamp(w: number, h: number): { canvas: RampCanvas; ctx: RampContext2D } | null {
  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext('2d');
      if (ctx) return { canvas, ctx };
    } catch {
      // Fall back to HTMLCanvasElement if OffscreenCanvas 2D is unavailable.
    }
  }
  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (ctx) return { canvas, ctx };
  }
  return null;
}

function drawCachedGrayscaleRamp(
  ctx: CanvasRenderingContext2D,
  bx: number,
  by: number,
  bw: number,
  bh: number,
  grayMap: AcquisitionSettings['grayMap'],
  tintMap: AcquisitionSettings['tintMap'],
): boolean {
  if (typeof ctx.drawImage !== 'function' || bw <= 0 || bh <= 0) return false;
  const key = `${bw}|${bh}|${grayMap}|${tintMap}`;
  let cached = grayRampCache.get(key);
  if (cached) {
    // Refresh LRU order
    grayRampCache.delete(key);
    grayRampCache.set(key, cached);
  } else {
    const cw = Math.ceil(bw);
    const ch = Math.ceil(bh);
    const offscreen = createOffscreenRamp(cw, ch);
    if (!offscreen) return false;
    const ramp = sampleGrayscaleRamp(bh, grayMap, tintMap);
    for (let py = 0; py < bh; py++) {
      // Top of bar = peak white (index bh - 1), bottom = black (index 0)
      const c = ramp[bh - 1 - py]!;
      offscreen.ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
      offscreen.ctx.fillRect(0, py, bw, 1);
    }
    cached = offscreen.canvas;
    grayRampCache.set(key, cached);
    if (grayRampCache.size > GRAY_RAMP_CACHE_MAX) {
      const oldestKey = grayRampCache.keys().next().value;
      if (oldestKey !== undefined) grayRampCache.delete(oldestKey);
    }
  }
  ctx.drawImage(cached, bx, by);
  return true;
}

/** Draws a clinical B-mode luminance & tint calibration bar with 25/50/75% reference ticks. */
export function drawGrayscaleBar(
  ctx: CanvasRenderingContext2D,
  sector: SectorMapping,
  width: number,
  sectorH: number,
  settings: AcquisitionSettings,
): void {
  const tgcActive = settings.tgcDb.some((db) => db !== 0);
  const g = computeGrayscaleBarGeometry(sector, width, sectorH, tgcActive, settings.dynamicRangeDb);
  if (!g.visible) return;

  if (!drawCachedGrayscaleRamp(ctx, g.bx, g.by, g.bw, g.bh, settings.grayMap, settings.tintMap)) {
    const ramp = sampleGrayscaleRamp(g.bh, settings.grayMap, settings.tintMap);
    for (let py = 0; py < g.bh; py++) {
      // Top of bar = peak white (index bh - 1), bottom = black (index 0)
      const c = ramp[g.bh - 1 - py]!;
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
      ctx.fillRect(g.bx, g.by + py, g.bw, 1);
    }
  }

  // Dark outer backing keeps the calibration wedge legible even over bright zoomed myocardium
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.82)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(g.bx - 1.5, g.by - 1.5, g.bw + 3, g.bh + 3);
  // Crisp 1px clinical border and quartile calibration ticks
  ctx.strokeStyle = 'rgba(180, 198, 220, 0.44)';
  ctx.lineWidth = 1;
  ctx.strokeRect(g.bx - 0.5, g.by - 0.5, g.bw + 1, g.bh + 1);
  ctx.strokeStyle = 'rgba(180, 198, 220, 0.52)';
  for (const frac of [0.25, 0.5, 0.75]) {
    const ty = Math.round(g.by + frac * g.bh) + 0.5;
    ctx.beginPath();
    ctx.moveTo(g.bx + g.bw + 1, ty);
    ctx.lineTo(g.bx + g.bw + (frac === 0.5 ? 4.5 : 3), ty);
    ctx.stroke();
  }

  // Subtle DR label beneath the bar with dark halo so it stays crisp over zoomed tissue
  ctx.save();
  ctx.font = canvasFont(9, 'mono');
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3;
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.9)';
  ctx.strokeText(g.drLabel, g.bx - 1, g.by + g.bh + 6);
  ctx.fillStyle = 'rgba(196, 210, 228, 0.84)';
  ctx.fillText(g.drLabel, g.bx - 1, g.by + g.bh + 6);
  ctx.restore();
}
