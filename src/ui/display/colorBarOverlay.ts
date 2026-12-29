import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type { ImagingModality } from '@/simulator/renderer/types';
import { colorMap } from '@/simulator/renderer/postprocess/colorMap';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import { canvasFont } from '../canvasFonts';

export interface ColorBarGeometry {
  bx: number;
  by: number;
  side: 'left' | 'right';
  horizontal: boolean;
  bw: number;
  velW: number;
  bh: number;
  scale: number;
  baseline: number;
  vTop: number;
  vBot: number;
  yZero: number;
  showZeroLabel: boolean;
  topLabel: string;
  botLabel: string;
  topDirLabel: 'hacia' | 'desde';
  botDirLabel: 'hacia' | 'desde';
}

export function formatColorBarVelocity(v: number): string {
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;
}

/** Pure layout & scale computation for the Color Doppler / CMM velocity legend bar. */
export function computeColorBarGeometry(
  modality: ImagingModality,
  color: ColorSettings,
  sector: SectorMapping,
  width: number,
  sectorH: number,
  rightX: number,
  inward: boolean,
  hudTopClearY = 0,
): ColorBarGeometry {
  const scale = Math.max(0.01, color.scaleMps);
  const baseline = color.baselineShiftMps;
  const vTop = baseline + scale;
  const vBot = baseline - scale;
  const bw = color.showVariance ? 12 : 9;
  const velW = color.showVariance ? 8 : 9;
  const topPad = color.showVariance ? 16 : 8;
  const bottomPad = 18;
  const visibleApexY = Math.max(14, sector.apexY);
  const compact = modality === 'cmm';
  const preferredHeight = compact ? Math.min(92, Math.max(58, sectorH - 180)) : 104;
  const aboveHud = Math.max(visibleApexY + (compact ? 26 : 42), hudTopClearY + topPad);
  const horizontal = sectorH - bottomPad - aboveHud < 44;
  const side = horizontal && sectorH - hudTopClearY < 24 ? 'left' : 'right';
  const clearTop = aboveHud;
  const bh = horizontal ? (color.showVariance ? 10 : 7) :
    Math.min(preferredHeight, Math.max(1, sectorH - clearTop - bottomPad));
  const preferredTop = compact ? Math.max(154, sectorH - bh - 26) : 128;
  const by = horizontal ? sectorH - bh - 15 :
    Math.max(clearTop, Math.min(preferredTop, sectorH - bh - bottomPad));
  const horizontalWidth = Math.min(100, Math.max(66, Math.floor(width * 0.32)));
  // Keep the vertical Color bar, its left velocity labels (~42 px), and its right-side baseline
  // grip triangle (+8 px) clear of the depth ruler across desktop/tablet/narrow viewports:
  // - inward ruler (ticks left of rightX): extra 14 px clearance when canvas width >= 520 px;
  //   on narrow mobile canvases (< 520 px) retain compact rightX - 30 to avoid intruding on the cone.
  // - outward ruler (ticks/numerals in [rightX, rightX + 36]): stay at width - 18 when enough
  //   room exists to the right of the numerals; otherwise tuck cleanly left of rightX (rightX - 20).
  let bx: number;
  if (horizontal) {
    bx = side === 'right' ? width - horizontalWidth - 12 : 12;
  } else if (inward) {
    const inset = width >= 520 ? 44 : 30;
    bx = Math.max(4, rightX - inset - bw);
  } else {
    const rightSlotBx = width - 18 - bw;
    bx = rightSlotBx - 42 >= rightX + 38 ? rightSlotBx : Math.max(4, rightX - 20 - bw);
  }
  const zeroFrac = Math.max(0, Math.min(1, vTop / (2 * scale)));
  const yZero = by + zeroFrac * bh;
  const showZeroLabel = Math.abs(baseline) >= 0.03 && yZero > by + 32 && yZero < by + bh - 32;

  return {
    bx,
    by,
    side,
    horizontal,
    bw: horizontal ? horizontalWidth : bw,
    velW,
    bh,
    scale,
    baseline,
    vTop,
    vBot,
    yZero,
    showZeroLabel,
    topLabel: formatColorBarVelocity(vTop),
    botLabel: formatColorBarVelocity(vBot),
    topDirLabel: color.invert ? 'desde' : 'hacia',
    botDirLabel: color.invert ? 'hacia' : 'desde',
  };
}

export interface ColorBarControlState {
  id: 'color-baseline' | 'color-scale';
  dragging: boolean;
}

export function drawTransientPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  anchorX: number,
  anchorY: number,
  align: 'left' | 'right' | 'center',
  canvasW: number,
  minY: number,
  maxY: number,
): void {
  ctx.save();
  ctx.font = canvasFont(10, 'mono');
  const tw = ctx.measureText(text).width;
  const padX = 6;
  const w = Math.ceil(tw) + padX * 2;
  const h = 18;
  const r = 4;
  let left =
    align === 'right' ? anchorX - w : align === 'center' ? anchorX - w / 2 : anchorX;
  left = Math.max(4, Math.min(canvasW - w - 4, left));
  const top = Math.max(minY, Math.min(maxY - h, Math.round(anchorY - h / 2)));
  ctx.fillStyle = 'rgba(10, 16, 24, 0.9)';
  ctx.strokeStyle = 'rgba(110, 231, 183, 0.72)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left + r, top);
  ctx.lineTo(left + w - r, top);
  ctx.quadraticCurveTo(left + w, top, left + w, top + r);
  ctx.lineTo(left + w, top + h - r);
  ctx.quadraticCurveTo(left + w, top + h, left + w - r, top + h);
  ctx.lineTo(left + r, top + h);
  ctx.quadraticCurveTo(left, top + h, left, top + h - r);
  ctx.lineTo(left, top + r);
  ctx.quadraticCurveTo(left, top, left + r, top);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#e6fff3';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, left + padX, top + h / 2 + 0.5);
  ctx.restore();
}

/** Stroke a thin black halo before filling a color-bar label so text remains crisp over zoomed bright myocardium. */
function drawColorBarText(ctx: CanvasRenderingContext2D, text: string, x: number, y: number): void {
  const prevJoin = ctx.lineJoin;
  const prevWidth = ctx.lineWidth;
  const prevStroke = ctx.strokeStyle;
  ctx.lineJoin = 'round';
  ctx.lineWidth = 2.8;
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.9)';
  ctx.strokeText(text, x, y);
  ctx.fillText(text, x, y);
  ctx.lineJoin = prevJoin;
  ctx.lineWidth = prevWidth;
  ctx.strokeStyle = prevStroke;
}

type RampCanvas = HTMLCanvasElement | OffscreenCanvas;
type RampContext2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

const COLOR_RAMP_CACHE_MAX = 4;
const colorRampCache = new Map<string, RampCanvas>();

function createOffscreenColorRamp(w: number, h: number): { canvas: RampCanvas; ctx: RampContext2D } | null {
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

function paintHorizontalColorRamp(
  ctx: RampContext2D,
  ox: number,
  oy: number,
  g: ColorBarGeometry,
  color: ColorSettings,
  rgb: [number, number, number],
): void {
  for (let x = 0; x < g.bw; x++) {
    const v = g.vBot + ((x + 0.5) / g.bw) * 2 * g.scale;
    colorMap(v, g.scale, 0, false, rgb, g.baseline, color.palette);
    ctx.fillStyle = `rgb(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])})`;
    ctx.fillRect(ox + x, oy, 1, 7);
    if (color.showVariance) {
      colorMap(v, g.scale, 0.85, true, rgb, g.baseline, color.palette);
      ctx.fillStyle = `rgb(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])})`;
      ctx.fillRect(ox + x, oy + 7, 1, g.bh - 7);
    }
  }
}

function paintVerticalColorRamp(
  ctx: RampContext2D,
  ox: number,
  oy: number,
  g: ColorBarGeometry,
  color: ColorSettings,
  rgb: [number, number, number],
): void {
  for (let py = 0; py < g.bh; py++) {
    const frac = (py + 0.5) / g.bh;
    const v = g.vTop - frac * 2 * g.scale;
    if (Math.abs(v) < 0.025 * g.scale) {
      ctx.fillStyle = '#05070a';
      ctx.fillRect(ox, oy + py, g.bw, 1);
    } else {
      colorMap(v, g.scale, 0, false, rgb, g.baseline, color.palette);
      ctx.fillStyle = `rgb(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])})`;
      ctx.fillRect(ox, oy + py, g.velW, 1);
      if (color.showVariance) {
        colorMap(v, g.scale, 0.85, true, rgb, g.baseline, color.palette);
        ctx.fillStyle = `rgb(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])})`;
        ctx.fillRect(ox + g.velW, oy + py, g.bw - g.velW, 1);
      }
    }
  }
}

function drawCachedColorRamp(
  ctx: CanvasRenderingContext2D,
  g: ColorBarGeometry,
  color: ColorSettings,
  rgb: [number, number, number],
): boolean {
  if (typeof ctx.drawImage !== 'function' || g.bw <= 0 || g.bh <= 0) return false;
  const key = `${g.horizontal ? 1 : 0}|${g.bw}|${g.bh}|${g.velW}|${g.scale}|${g.baseline}|${color.invert ? 1 : 0}|${color.showVariance ? 1 : 0}|${color.palette ?? ''}`;
  let cached = colorRampCache.get(key);
  if (cached) {
    // Refresh LRU order
    colorRampCache.delete(key);
    colorRampCache.set(key, cached);
  } else {
    const offscreen = createOffscreenColorRamp(Math.ceil(g.bw), Math.ceil(g.bh));
    if (!offscreen) return false;
    if (g.horizontal) {
      paintHorizontalColorRamp(offscreen.ctx, 0, 0, g, color, rgb);
    } else {
      paintVerticalColorRamp(offscreen.ctx, 0, 0, g, color, rgb);
    }
    cached = offscreen.canvas;
    colorRampCache.set(key, cached);
    if (colorRampCache.size > COLOR_RAMP_CACHE_MAX) {
      const oldestKey = colorRampCache.keys().next().value;
      if (oldestKey !== undefined) colorRampCache.delete(oldestKey);
    }
  }
  const prevSmooth = ctx.imageSmoothingEnabled;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(cached, g.bx, g.by);
  ctx.imageSmoothingEnabled = prevSmooth;
  return true;
}

/** Draw the physical Color Doppler / CMM velocity & variance legend bar directly from `colorMap`. */
export function drawColorBar(
  ctx: CanvasRenderingContext2D,
  modality: ImagingModality,
  color: ColorSettings,
  sector: SectorMapping,
  width: number,
  sectorH: number,
  rightX: number,
  inward: boolean,
  hudTopClearY = 0,
  activeControl: ColorBarControlState | null = null,
): void {
  const g = computeColorBarGeometry(
    modality,
    color,
    sector,
    width,
    sectorH,
    rightX,
    inward,
    hudTopClearY,
  );
  const rgb: [number, number, number] = [0, 0, 0];
  const scaleLit = activeControl?.id === 'color-scale';
  const baseLit = activeControl?.id === 'color-baseline';
  const dragging = Boolean(activeControl?.dragging);
  if (g.horizontal) {
    // Keep the signed Nyquist limits in the narrow margin above the M-mode strip.
    // A short second row, when enabled, still shows the variance palette.
    if (!drawCachedColorRamp(ctx, g, color, rgb)) {
      paintHorizontalColorRamp(ctx, g.bx, g.by, g, color, rgb);
    }
    // Dark outer backing + subtle border so the horizontal CMM bar stays crisp even over zoomed bright myocardium.
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.82)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(g.bx - 1.5, g.by - 1.5, g.bw + 3, g.bh + 3);
    ctx.strokeStyle = scaleLit
      ? dragging
        ? '#6ee7b7'
        : 'rgba(110, 231, 183, 0.78)'
      : 'rgba(185, 195, 208, 0.45)';
    ctx.lineWidth = scaleLit && dragging ? 1.5 : 1;
    ctx.strokeRect(g.bx - 0.5, g.by - 0.5, g.bw + 1, g.bh + 1);
    ctx.lineWidth = 1;
    const zeroX = g.bx + g.bw * (-g.vBot / (2 * g.scale));
    ctx.fillStyle = baseLit ? (dragging ? '#6ee7b7' : '#a7f3d0') : '#06080c';
    ctx.fillRect(
      zeroX - (baseLit ? 1 : 0.5),
      baseLit ? g.by - 3 : g.by,
      baseLit ? 2 : 1.5,
      baseLit ? g.bh + 6 : g.bh,
    );
    ctx.fillStyle = scaleLit ? '#ecfdf5' : '#cfd8e4';
    ctx.font = canvasFont(9, 'mono');
    ctx.textBaseline = 'middle';
    const labelsY = g.by + g.bh + 6;
    ctx.textAlign = 'left';
    drawColorBarText(ctx, g.botLabel, g.bx, labelsY);
    ctx.textAlign = 'right';
    drawColorBarText(ctx, g.topLabel, g.bx + g.bw, labelsY);
    ctx.textAlign = 'center';
    drawColorBarText(ctx, 'm/s', g.bx + g.bw / 2, labelsY);
    ctx.textAlign = 'left';
    if (dragging) {
      const sign = g.baseline >= 0 ? '+' : '−';
      const pill = scaleLit
        ? `Nyquist ±${g.scale.toFixed(2)} m/s`
        : `Base ${sign}${Math.abs(g.baseline).toFixed(2)} m/s`;
      drawTransientPill(ctx, pill, g.bx + g.bw / 2, g.by - 12, 'center', width, 4, sectorH - 4);
    }
    return;
  }

  if (!drawCachedColorRamp(ctx, g, color, rgb)) {
    paintVerticalColorRamp(ctx, g.bx, g.by, g, color, rgb);
  }

  ctx.strokeStyle = 'rgba(0, 0, 0, 0.82)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(g.bx - 1.5, g.by - 1.5, g.bw + 3, g.bh + 3);
  ctx.strokeStyle = scaleLit
    ? dragging
      ? '#6ee7b7'
      : 'rgba(110, 231, 183, 0.8)'
    : 'rgba(185, 195, 208, 0.45)';
  ctx.lineWidth = scaleLit && dragging ? 1.5 : 1;
  ctx.strokeRect(g.bx - 0.5, g.by - 0.5, g.bw + 1, g.bh + 1);
  ctx.strokeStyle = baseLit ? (dragging ? '#6ee7b7' : '#a7f3d0') : '#d7e0ea';
  ctx.lineWidth = baseLit ? 2 : 1;
  ctx.beginPath();
  ctx.moveTo(g.bx - (baseLit ? 6 : 3), g.yZero);
  ctx.lineTo(g.bx + g.bw + (baseLit ? 5 : 2), g.yZero);
  ctx.stroke();
  if (baseLit) {
    // Minimalist tactile grip triangle on the outer right side (clear of left velocity/direction labels)
    const tx = g.bx + g.bw + 6;
    ctx.fillStyle = dragging ? '#6ee7b7' : '#a7f3d0';
    ctx.beginPath();
    ctx.moveTo(tx - 3, g.yZero);
    ctx.lineTo(tx + 2, g.yZero - 3.5);
    ctx.lineTo(tx + 2, g.yZero + 3.5);
    ctx.closePath();
    ctx.fill();
  }
  ctx.lineWidth = 1;

  const prevBase = ctx.textBaseline;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = scaleLit ? '#ecfdf5' : '#cfd8e4';
  ctx.font = canvasFont(10, 'mono');
  const labelX = g.bx - 6;
  ctx.textAlign = 'right';
  drawColorBarText(ctx, g.topLabel, labelX, g.by + 5);
  drawColorBarText(ctx, g.botLabel, labelX, g.by + g.bh - 5);
  if (g.showZeroLabel) {
    ctx.fillStyle = baseLit ? '#a7f3d0' : '#b2bfd0';
    drawColorBarText(ctx, '0', labelX, g.yZero);
  }
  ctx.fillStyle = '#9aa8ba';
  ctx.font = canvasFont(9.5);
  const dirOff = g.bh >= 56 ? 20 : Math.min(15, Math.floor(g.bh * 0.34));
  if (g.bh >= 44) {
    drawColorBarText(ctx, g.topDirLabel, labelX, g.by + dirOff);
    drawColorBarText(ctx, g.botDirLabel, labelX, g.by + g.bh - dirOff);
  }
  drawColorBarText(ctx, 'm/s', g.bx + g.bw, g.by + g.bh + 12);
  if (color.showVariance) {
    ctx.fillStyle = '#7ce0a8';
    ctx.font = canvasFont(8.5, 'mono');
    ctx.textAlign = 'center';
    drawColorBarText(ctx, 'V', g.bx + g.velW + (g.bw - g.velW) / 2, g.by - 7);
  }
  if (dragging) {
    const sign = g.baseline >= 0 ? '+' : '−';
    const pill = scaleLit
      ? `Nyquist ±${g.scale.toFixed(2)} m/s`
      : `Base ${sign}${Math.abs(g.baseline).toFixed(2)} m/s`;
    const pillY = scaleLit ? g.by + g.bh / 2 : g.yZero;
    drawTransientPill(ctx, pill, g.bx - 50, pillY, 'right', width, 6, sectorH - 6);
  }
  ctx.textBaseline = prevBase;
  ctx.textAlign = 'left';
  ctx.font = canvasFont(11);
}
