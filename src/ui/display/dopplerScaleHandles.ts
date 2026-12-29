import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import type { SimOutput } from '@/simulator/core/protocol';
import type { ColorSettings } from '@/simulator/doppler/color/colorSettings';
import {
  PW_HPRF_MAX_SCALE_MPS,
  SPECTRAL_SCALE_RANGE,
  type SpectralModality,
} from '@/simulator/doppler/spectral/spectralSettings';
import { isSpectralModality } from '@/simulator/renderer/modality';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { ImagingModality } from '@/simulator/renderer/types';
import { computeColorBarGeometry, type ColorBarGeometry } from './colorBarOverlay';

export type DopplerScaleControlId =
  | 'spectral-baseline'
  | 'spectral-scale'
  | 'color-baseline'
  | 'color-scale';

export interface ActiveDopplerControl {
  id: DopplerScaleControlId;
  dragging: boolean;
}

export interface DopplerScaleHit {
  id: DopplerScaleControlId;
  horizontal: boolean;
  bar?: ColorBarGeometry;
}

/** Width (px) of the right-hand velocity axis hit column on spectral strips (fits 8-char "100 cm/s" pills at 12 px mono). */
export const SPECTRAL_SCALE_COL_PX = 72;
/** Left margin (px) extending from the vertical Color bar to cover its velocity labels (+0.68 / −0.68). */
export const COLOR_BAR_LABEL_LEFT_PX = 46;
/** Vertical drag distance (px) that doubles or halves the spectral Doppler scale. */
export const SPECTRAL_SCALE_PX_PER_OCTAVE = 110;
/** Drag distance (px) that doubles or halves the Color / CMM Nyquist scale. */
export const COLOR_SCALE_PX_PER_OCTAVE = 90;
export const COLOR_SCALE_MIN_MPS = 0.15;
export const COLOR_SCALE_MAX_MPS = 1.2;

/** Shared depth-ruler edge position used identically by `overlayDraw` and Color bar hit-testing. */
export function sectorDepthRulerEdge(
  sector: Pick<SectorMapping, 'apexX' | 'depthCm' | 'pxPerCm' | 'sectorRad'>,
  width: number,
): { rightX: number; inward: boolean } {
  const half = sector.sectorRad / 2;
  const rightX = Math.min(
    width - 6,
    sector.apexX + sector.depthCm * sector.pxPerCm * Math.sin(half) + 10,
  );
  return { rightX, inward: rightX + 24 > width };
}

/** Read the top-right HUD clearance CSS custom property shared between overlay rendering and hit-testing. */
export function readHudTopClearY(canvas: HTMLCanvasElement | null): number {
  const raw = canvas?.parentElement?.style.getPropertyValue('--hud-tr-b');
  return raw ? Number(raw) || 0 : 0;
}

/** Screen Y coordinate of the zero velocity baseline inside a spectral strip. */
export function spectralZeroY(strip: {
  y: number;
  height: number;
  topValue: number;
  bottomValue: number;
}): number {
  const span = strip.topValue - strip.bottomValue;
  return span > 1e-6
    ? strip.y + Math.max(0, Math.min(1, strip.topValue / span)) * strip.height
    : strip.y + strip.height / 2;
}

/** Maximum baseline shift (±80% of scale, matching `DopplerTab` and `ImageQuickBar`). */
export function maxSpectralBaselineShift(scaleMps: number): number {
  return Math.max(0.02, Math.round(Math.max(0.01, scaleMps) * 80) / 100);
}

/** Maximum Color/CMM baseline shift (±80% of scale, matching `DopplerTab`). */
export function maxColorBaselineShift(scaleMps: number): number {
  return Math.round(Math.max(0.01, scaleMps) * 80) / 100;
}

/**
 * Hit-test interactive Doppler baseline and velocity scale controls on the ultrasound canvas:
 * - Color / CMM: Color bar zero tick (live + frozen postprocess) and Color bar scale (live only).
 * - PW / CW / TDI: horizontal zero baseline across the strip and right-hand velocity axis (live only).
 */
export function hitTestDopplerScaleControl(
  pt: { x: number; y: number },
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'sector' | 'strip' | 'width' | 'height'>,
  liveModality: ImagingModality,
  liveColor: ColorSettings,
  hudTopClearY = 0,
  hitRadiusPx = 10,
): DopplerScaleHit | null {
  const acq = hud.frozen && hud.acquisition ? hud.acquisition : null;
  const modality: ImagingModality = acq ? acq.modality : liveModality;
  const color: ColorSettings = acq ? resolveFrozenColorSettings(acq.color, liveColor) : liveColor;

  if (modality === 'color' || modality === 'cmm') {
    const { rightX, inward } = sectorDepthRulerEdge(hud.sector, hud.width);
    const g = computeColorBarGeometry(
      modality,
      color,
      hud.sector,
      hud.width,
      hud.sector.height,
      rightX,
      inward,
      hudTopClearY,
    );
    if (g.horizontal) {
      const inBox =
        pt.x >= g.bx - 6 &&
        pt.x <= g.bx + g.bw + 6 &&
        pt.y >= g.by - 8 &&
        pt.y <= g.by + g.bh + 14;
      if (!inBox) return null;
      const zeroX = g.bx + g.bw * (-g.vBot / (2 * g.scale));
      const baseHalf = Math.min(Math.max(10, hitRadiusPx * 0.65), Math.max(8, g.bw * 0.24));
      if (Math.abs(pt.x - zeroX) <= baseHalf) {
        return { id: 'color-baseline', horizontal: true, bar: g };
      }
      if (!hud.frozen) {
        return { id: 'color-scale', horizontal: true, bar: g };
      }
      // Frozen: color scale is acquisition-only, so grabbing anywhere on the bar shifts baseline.
      if (pt.y <= g.by + g.bh + 6) {
        return { id: 'color-baseline', horizontal: true, bar: g };
      }
      return null;
    }

    const inBox =
      pt.x >= g.bx - COLOR_BAR_LABEL_LEFT_PX &&
      pt.x <= g.bx + g.bw + 8 &&
      pt.y >= g.by - 8 &&
      pt.y <= g.by + g.bh + 14;
    if (!inBox) return null;
    const baseHalf = Math.min(Math.max(11, hitRadiusPx * 0.65), Math.max(11, g.bh * 0.21));
    if (Math.abs(pt.y - g.yZero) <= baseHalf) {
      return { id: 'color-baseline', horizontal: false, bar: g };
    }
    if (!hud.frozen) {
      return { id: 'color-scale', horizontal: false, bar: g };
    }
    // Frozen: allow dragging directly on the color bar gradient to re-wrap the postprocess baseline.
    if (pt.x >= g.bx - 12 && pt.y >= g.by && pt.y <= g.by + g.bh) {
      return { id: 'color-baseline', horizontal: false, bar: g };
    }
    return null;
  }

  if (!hud.frozen && isSpectralModality(modality) && hud.strip.kind === 'spectral') {
    const strip = hud.strip;
    if (
      pt.x < strip.x ||
      pt.x > strip.x + strip.width ||
      pt.y < strip.y ||
      pt.y > strip.y + strip.height
    ) {
      return null;
    }
    const scaleLeft = strip.x + strip.width - SPECTRAL_SCALE_COL_PX;
    if (pt.x >= scaleLeft) {
      return { id: 'spectral-scale', horizontal: false };
    }
    const zY = spectralZeroY(strip);
    const baseHalf = Math.max(10, hitRadiusPx * 0.65);
    if (Math.abs(pt.y - zY) <= baseHalf) {
      return { id: 'spectral-baseline', horizontal: false };
    }
  }

  return null;
}

/** Appropriate CSS resize cursor for a hovered or dragged Doppler baseline/scale control. */
export function dopplerScaleCursor(hit: Pick<DopplerScaleHit, 'horizontal'> | null): string {
  if (!hit) return '';
  return hit.horizontal ? 'ew-resize' : 'ns-resize';
}

/** Compute next spectral baseline shift from vertical drag (`+dy` moves baseline downward 1:1). */
export function spectralBaselineFromDrag(
  modality: SpectralModality,
  startBaselineMps: number,
  dyPx: number,
  stripHeightPx: number,
  scaleMps: number,
): number {
  const h = Math.max(1, stripHeightPx);
  const raw = startBaselineMps + (dyPx / h) * (2 * Math.max(0.01, scaleMps));
  const maxShift = maxSpectralBaselineShift(scaleMps);
  const clamped = Math.max(-maxShift, Math.min(maxShift, raw));
  const step = modality === 'cw' ? 0.05 : 0.01;
  const snapped = Math.round(clamped / step) * step;
  const bounded = Math.max(-maxShift, Math.min(maxShift, snapped));
  const clean = Math.round(bounded * 100) / 100;
  return Object.is(clean, -0) ? 0 : clean;
}

/**
 * Compute next spectral velocity scale (and safely clamped baseline) from vertical drag:
 * dragging UP (`dy < 0`) raises velocity scale; dragging DOWN (`dy > 0`) lowers it.
 */
export function spectralScaleFromDrag(
  modality: SpectralModality,
  startScaleMps: number,
  startBaselineMps: number,
  dyPx: number,
  maxScaleMps: number,
  hprf = false,
): { scaleMps: number; baselineShiftMps: number } {
  const range = SPECTRAL_SCALE_RANGE[modality];
  const minScale = modality === 'cw' ? range.min : Math.min(range.min, maxScaleMps);
  const hiCap = modality === 'pw' && hprf ? PW_HPRF_MAX_SCALE_MPS : range.max;
  const maxScale = modality === 'cw' ? hiCap : Math.min(hiCap, maxScaleMps);
  const raw = startScaleMps * Math.pow(2, -dyPx / SPECTRAL_SCALE_PX_PER_OCTAVE);
  const step = modality === 'tdi' ? 0.01 : modality === 'pw' ? 0.05 : 0.1;
  const scaleMps =
    raw >= maxScale - 1e-6
      ? Math.round(maxScale * 100) / 100
      : raw <= minScale + 1e-6
        ? Math.round(minScale * 100) / 100
        : Math.round(Math.max(minScale, Math.min(maxScale, Math.round(raw / step) * step)) * 100) /
          100;
  const maxShift = maxSpectralBaselineShift(scaleMps);
  const baselineShiftMps =
    Math.round(Math.max(-maxShift, Math.min(maxShift, startBaselineMps)) * 100) / 100;
  return {
    scaleMps,
    baselineShiftMps: Object.is(baselineShiftMps, -0) ? 0 : baselineShiftMps,
  };
}

/**
 * Compute next Color/CMM baseline shift from drag along the bar axis (1:1 tracking of zero tick):
 * - Vertical bar: dragging DOWN (`+dy`) raises `baselineShiftMps` (moves `yZero` down).
 * - Horizontal bar: dragging RIGHT (`+dx`) lowers `baselineShiftMps` (moves `zeroX` right).
 */
export function colorBaselineFromDrag(
  startBaselineMps: number,
  deltaPx: number,
  barSpanPx: number,
  scaleMps: number,
  horizontal = false,
): number {
  const span = Math.max(1, barSpanPx);
  const sign = horizontal ? -1 : 1;
  const raw = startBaselineMps + sign * (deltaPx / span) * (2 * Math.max(0.01, scaleMps));
  const maxShift = maxColorBaselineShift(scaleMps);
  const clamped = Math.max(-maxShift, Math.min(maxShift, raw));
  const clean = Math.round(clamped * 100) / 100;
  return Object.is(clean, -0) ? 0 : clean;
}

/**
 * Compute next Color/CMM Nyquist velocity scale from drag:
 * - Vertical bar: dragging UP (`dy < 0`) increases Nyquist scale; DOWN (`dy > 0`) lowers it.
 * - Horizontal bar: dragging RIGHT (`dx > 0`) increases Nyquist scale; LEFT (`dx < 0`) lowers it.
 */
export function colorScaleFromDrag(
  startScaleMps: number,
  startBaselineMps: number,
  deltaPx: number,
  maxScaleMps: number,
  horizontal = false,
): { scaleMps: number; baselineShiftMps: number } {
  const hi = Math.max(COLOR_SCALE_MIN_MPS, Math.min(COLOR_SCALE_MAX_MPS, maxScaleMps));
  const lo = Math.min(COLOR_SCALE_MIN_MPS, hi);
  const dirDelta = horizontal ? deltaPx : -deltaPx;
  const raw = startScaleMps * Math.pow(2, dirDelta / COLOR_SCALE_PX_PER_OCTAVE);
  const scaleMps = Math.round(Math.max(lo, Math.min(hi, raw)) * 100) / 100;
  const maxShift = maxColorBaselineShift(scaleMps);
  const baselineShiftMps =
    Math.round(Math.max(-maxShift, Math.min(maxShift, startBaselineMps)) * 100) / 100;
  return {
    scaleMps,
    baselineShiftMps: Object.is(baselineShiftMps, -0) ? 0 : baselineShiftMps,
  };
}

/** Compact transient readout badge shown only while actively dragging a baseline or scale control. */
export function formatDopplerDragChip(
  id: DopplerScaleControlId,
  modality: ImagingModality,
  scaleMps: number,
  baselineShiftMps: number,
): string {
  if (id === 'color-scale') return `Nyquist ±${scaleMps.toFixed(2)} m/s`;
  if (id === 'color-baseline') {
    const sign = baselineShiftMps >= 0 ? '+' : '−';
    return `Base ${sign}${Math.abs(baselineShiftMps).toFixed(2)} m/s`;
  }
  const isCw = modality === 'cw';
  if (id === 'spectral-scale') {
    return isCw
      ? `Escala ±${scaleMps.toFixed(2)} m/s`
      : `Escala ±${Math.round(scaleMps * 100)} cm/s`;
  }
  const sign = baselineShiftMps >= 0 ? '+' : '−';
  return isCw
    ? `Base ${sign}${Math.abs(baselineShiftMps).toFixed(2)} m/s`
    : `Base ${sign}${Math.round(Math.abs(baselineShiftMps) * 100)} cm/s`;
}
