import { formatAtrialSize, measurementValueText } from '../format';
import { phaseFlowAngleDeg, specFor } from '@/simulator/measurements/contourMath';
import { examClosed, modePolicy } from '@/app/modePolicy';
import { markerLabel, structureLabel, type ReviewMarker } from '@/app/review';
import {
  flowAngleBadgeOn,
  imageAiSegOn,
  imageAnatomyLabelsOn,
  imageSegmentsOn,
  imageStrainOn,
  useSegmentOrientation,
  type SimStore,
} from '@/app/store';
import {
  drawAiSegLayerLazy,
  drawAiStrainLayerLazy,
  resetAiSegOverlayIfLoaded,
  resetAiStrainOverlayIfLoaded,
} from './aiOverlayBridge';
import { classifyDopplerAngle, type DopplerAngleQuality } from '@/education/technique';
import { resolveFrozenColorSettings, resolveFrozenDisplaySettings } from '@/simulator/core/acquisitionKeys';
import { ammEndpointsPx, type AmmHandleId } from '@/simulator/core/anatomicalMmode';
import type { AnatomicalMmodeLine, GateInfo, SimOutput, StripInfo } from '@/simulator/core/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import { clampColorBox, clampCursorTheta, clampGateDepth } from '@/simulator/renderer/beamGeometry';
import { depthLimitedPulsedAcquisition, spectralRange } from '@/simulator/doppler/spectral/spectralSettings';
import { reprojectGeometry } from '@/simulator/measurements/geometry';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import {
  hasGate,
  isSpectralModality,
  isStripModality,
  MODALITIES,
  modalityLabel,
} from '@/simulator/renderer/modality';
import { tgcAtDepth } from '@/simulator/renderer/postprocess/grayCurves';
import { cwFocusDiamond, orientationMarker, polarToPixel, type SectorMapping } from '@/simulator/renderer/scanConvert';
import { canvasFont } from '../canvasFonts';
import { ecgLayoutOf, ecgTracePoints, ecgX, respirationTracePoints } from '../ecgTrace';
import { computeColorBarGeometry, drawColorBar, drawTransientPill } from './colorBarOverlay';
import type { ProbePill } from './canvasProbeControl';
import {
  COLOR_BAR_LABEL_LEFT_PX,
  formatDopplerDragChip,
  readHudTopClearY,
  sectorDepthRulerEdge,
  SPECTRAL_SCALE_COL_PX,
  spectralZeroY,
  type ActiveDopplerControl,
} from './dopplerScaleHandles';
import { computeGrayscaleBarGeometry, drawGrayscaleBar } from './grayscaleBar';
import { colorBoxCornerPixels, type ColorBoxHandleId } from './colorBoxHandles';
import { editableVertexCount, isDenseAutoContour } from './measurementEdit';
import { splitWrappedStripSegments, type StripSweep } from './measurementGeometry';
import { measurementGeometryOn } from './measurementPlacement';
import { pisaTargetFor } from '@/clinical/pisa';
import { pisaPreview, type LivePreview } from './measurementPreview';
import {
  drawAnatomyLabelsLayer,
  drawPickedRegion,
  drawSegmentLayer,
  drawStructureOutline,
} from './rasterLayers';

/** Where an image marker sits on the current display: strip markers keep their pixel, sector markers reproject. */

/**
 * The label a value chip on the image carries: the console's abbreviation of a protocol measurement («E», «TD E»,
 * «e′ sept»), as a scanner prints it beside the caliper. The study's measurement list titles its rows with it too, the
 * full name on hover; the report and «Copiar resumen» keep the full name. A free caliper keeps its own label.
 */
export function chipLabel(ms: { label: string; measurementId?: string | null }): string {
  return (ms.measurementId ? getMeasurementSpec(ms.measurementId)?.shortLabel : undefined) ?? ms.label;
}

let overlayRedraw: (() => void) | null = null;
let composingForExport = false;
let probePillVisible = false;

/** The display registers how to redraw its overlay, so a saved image can be composed from a redrawn one. */
export function registerOverlayRedraw(redraw: () => void): () => void {
  overlayRedraw = redraw;
  return () => {
    if (overlayRedraw === redraw) overlayRedraw = null;
  };
}

/** Request an immediate overlay repaint (used when off-main-thread AI workers deliver fresh results). */
export function requestOverlayRedraw(): void {
  overlayRedraw?.();
}

/**
 * Run `compose` over the overlay as a saved or exported image shows it, then redraw it for the screen. The technique
 * dots are feedback for the moment of measuring: in the study's images and the printed report they had no legend.
 */
export function withExportOverlay<T>(compose: () => T, clipFrame = false): T {
  // Keep the direct, single-copy video path unless transient probe feedback needs removing.
  if (clipFrame && !probePillVisible) return compose();
  composingForExport = true;
  try {
    overlayRedraw?.();
    return compose();
  } finally {
    composingForExport = false;
    overlayRedraw?.();
  }
}

/**
 * Colour of the technique dot before a value on the image: amber when the technique check warns, red when it rejects
 * the measurement, none when it is adequate or not graded. Practice modes only: the exam does not grade technique on
 * screen, as the report and the measurement list do not.
 */
export function chipTechniqueDot(
  ms: { technique?: { findings: readonly { level: 'ok' | 'warn' | 'invalid' }[] } | null },
  showViewFeedback: boolean,
): string | null {
  const f = showViewFeedback ? ms.technique?.findings : undefined;
  if (!f) return null;
  return f.some((x) => x.level === 'invalid') ? '#f87171' : f.some((x) => x.level === 'warn') ? '#fbbf24' : null;
}

/**
 * The peak gradient (4v²) stored with a velocity measurement: `gradientMmHg` on a caliper, TR and AR Vmax, and
 * `peakGradientMmHg` on the auto LVOT peak velocity (HOCM, CW). Read it through `cwPeakGradientMmHg` to show it.
 */
export function velocityPeakGradientMmHg(ms: { kind: string; derived?: Record<string, number> }): number | undefined {
  return ms.derived?.gradientMmHg ?? (ms.kind === 'velocity' ? ms.derived?.peakGradientMmHg : undefined);
}

/**
 * The peak gradient a velocity reports, by the one rule the image chip, the study list and «Copiar resumen» share: the
 * TR gradient for the RVSP and the AR, aortic or dynamic LVOT peak gradient are read from CW beside the velocity, as a
 * scanner's calc results print «V / PG». None on PW inflow, TDI or colour M-mode (no transvalvular jet), nor below
 * 1 mmHg.
 */
export function cwPeakGradientMmHg(ms: {
  kind: string;
  modality?: string;
  derived?: Record<string, number>;
}): number | undefined {
  const g = velocityPeakGradientMmHg(ms);
  return ms.kind === 'velocity' && ms.modality === 'cw' && g !== undefined && g >= 1 ? g : undefined;
}

/** « · ΔP n mmHg» after a CW velocity chip's value (`cwPeakGradientMmHg`), or nothing. */
export function velocityGradientChipText(ms: {
  kind: string;
  modality?: string;
  derived?: Record<string, number>;
}): string {
  const g = cwPeakGradientMmHg(ms);
  return g === undefined ? '' : ` · ΔP ${g.toFixed(0)} mmHg`;
}

export function markerScreenPosition(
  mk: ReviewMarker,
  m: SectorMapping,
): { x: number; y: number } {
  if (mk.strip || !mk.captureSector) return { x: mk.x, y: mk.y };
  return reprojectGeometry([{ x: mk.x, y: mk.y }], mk.captureSector, m)[0] ?? { x: mk.x, y: mk.y };
}

/** The probe-index dot's place on a sector (shared with the cut map; kept exported here for existing importers). */
export { cwFocusDiamond, orientationMarker };

/**
 * The line over the top-left of a Doppler or M-mode strip: the console's parameters only, with the mode named as the
 * mode bar names it («PW  50 mm/s  PRF 6.1 kHz  WF 8 cm/s», «M  50 mm/s»). The 200 ms ticks, the velocity axis and the
 * gate on the sector already show the time scale, the velocity scale and the gate depth.
 */
export function stripHeaderText(
  strip: Pick<
    StripInfo,
    'kind' | 'sweepSpeedMmPerS' | 'prfHz' | 'wallFilterMps' | 'hprfActive' | 'anatomical' | 'anatomicalAngleDeg'
  >,
  modality: string,
): string {
  const sweep = `${strip.sweepSpeedMmPerS ?? '—'} mm/s`;
  if (strip.kind === 'm-mode') {
    if (strip.anatomical) {
      const ang = Math.round(strip.anatomicalAngleDeg ?? 0);
      const deg = ang > 0 ? `+${ang}°` : `${ang}°`;
      return `AMM  ${sweep}  ${deg}`;
    }
    return `${modalityLabel(modality)}  ${sweep}`;
  }
  const tag = strip.hprfActive ? 'HPRF' : modalityLabel(modality);
  const prf = strip.prfHz ? `  PRF ${(strip.prfHz / 1000).toFixed(1)} kHz` : '';
  const wf = strip.wallFilterMps === undefined ? '—' : Math.round(strip.wallFilterMps * 100);
  return `${tag}  ${sweep}${prf}  WF ${wf} cm/s`;
}

export interface SpectralAxisTick {
  valueMps: number;
  frac: number; // 0 = top of strip, 1 = bottom of strip
  label: string;
}

export interface MmodeDepthTick {
  depthCm: number;
  frac: number; // 0 = top of strip, 1 = bottom of strip
  major: boolean;
  label?: string;
}

/**
 * Clinical 1 cm minor / 5 cm major depth ticks for M-mode & Color M-mode strips, matching the 2D
 * sector depth ruler and tagging the first major tick with `cm` for immediate scale readability.
 */
export function computeMmodeDepthTicks(bottomDepthCm: number): MmodeDepthTick[] {
  if (!(bottomDepthCm > 0)) return [];
  const ticks: MmodeDepthTick[] = [];
  const maxD = Math.floor(bottomDepthCm + 1e-6);
  let labeledFirstMajor = false;
  for (let d = 1; d <= maxD; d++) {
    const major = d % 5 === 0;
    const label = major ? (!labeledFirstMajor ? `${d} cm` : `${d}`) : undefined;
    if (major) labeledFirstMajor = true;
    ticks.push({ depthCm: d, frac: Math.max(0, Math.min(1, d / bottomDepthCm)), major, label });
  }
  return ticks;
}

const ASE_CMPS_STEPS = [5, 10, 20, 25, 50, 100, 200] as const;
const ASE_MPS_STEPS = [0.2, 0.25, 0.5, 1, 1.5, 2, 3, 4] as const;

/**
 * ASE-standard spectral velocity axis ticks anchored strictly at 0 (baseline), so shifting the
 * baseline or depth-limiting PRF always keeps `0` locked on the baseline with clean clinical steps.
 */
export function computeSpectralTicks(
  topValueMps: number,
  bottomValueMps: number,
  useCmps: boolean,
): SpectralAxisTick[] {
  const spanMps = topValueMps - bottomValueMps;
  if (!(spanMps > 1e-6)) return [];
  const scale = useCmps ? 100 : 1;
  const top = topValueMps * scale;
  const bottom = bottomValueMps * scale;
  const steps = useCmps ? ASE_CMPS_STEPS : ASE_MPS_STEPS;
  let step = steps[steps.length - 1]!;
  for (const candidate of steps) {
    const count = Math.floor(top / candidate) - Math.ceil(bottom / candidate) + 1;
    if (count <= 7) {
      step = candidate;
      break;
    }
  }
  const kMin = Math.ceil(bottom / step - 1e-6);
  const kMax = Math.floor(top / step + 1e-6);
  const ticks: SpectralAxisTick[] = [];
  for (let k = kMax; k >= kMin; k--) {
    const val = k * step;
    const valueMps = val / scale;
    const frac = (topValueMps - valueMps) / spanMps;
    if (frac < -1e-4 || frac > 1 + 1e-4) continue;
    const text = useCmps
      ? `${Math.round(val)}`
      : Math.abs(val) < 1e-6
        ? '0'
        : // up to two decimals, so the 0.25 m/s step reads 0.25 / 0.75, not 0.3 / 0.8
          String(Number(val.toFixed(2)));
    ticks.push({ valueMps, frac: Math.max(0, Math.min(1, frac)), label: text });
  }
  if (ticks.length > 0) {
    ticks[0] = { ...ticks[0]!, label: `${ticks[0]!.label} ${useCmps ? 'cm/s' : 'm/s'}` };
  }
  return ticks;
}

export interface ActiveMeasurementHandle {
  measurementId: string;
  vertexIndex: number;
  dragging: boolean;
}

export interface MeasurementChipDeleteTarget {
  measurementId: string;
  left: number;
  top: number;
  right: number;
  bottom: number;
  chipLeft: number;
  chipTop: number;
  chipRight: number;
  chipBottom: number;
}

export interface ChipBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface ValueChipBounds {
  left?: number;
  top?: number;
  right?: number;
  bottom?: number;
}

export interface ValueChipLayoutOptions {
  /** Safe clamping box inside the canvas (e.g. reserving strip right-edge velocity scale & ECG). */
  bounds?: ValueChipBounds;
  /** Geometry/UI obstacle boxes to avoid covering (traced spectral VTI envelope, peak crosses, strip header). */
  obstacles?: readonly ChipBox[];
  /** Prefer placing the chip below the anchor first (e.g. downward spectral jets below zero baseline). */
  preferBelow?: boolean;
}

export const VALUE_CHIP_HEIGHT = 20;
export const VALUE_CHIP_CLOSE_WIDTH = 18;
/** Right-hand margin reserved for strip axis scale ticks/labels (px). */
export const SPECTRAL_CHIP_RIGHT_MARGIN_PX = SPECTRAL_SCALE_COL_PX + 6;
export const MMODE_CHIP_RIGHT_MARGIN_PX = 46;
/** The technique dot before a chip's value: 6 px across, then a 4 px gap to the text. */
const CHIP_DOT_RADIUS = 3;
const CHIP_DOT_SPACE = 2 * CHIP_DOT_RADIUS + 4;

/** Right-edge pixel margin to keep strip measurement chips clear of velocity/depth axis ticks & labels. */
export function stripRightScaleMargin(stripKind: StripInfo['kind']): number {
  if (stripKind === 'spectral') return SPECTRAL_CHIP_RIGHT_MARGIN_PX;
  if (stripKind === 'm-mode') return MMODE_CHIP_RIGHT_MARGIN_PX;
  return 2;
}

function trimDenseVtiPoints(
  pts: readonly { x: number; y: number }[],
  baselineY: number | undefined,
): readonly { x: number; y: number }[] {
  if (pts.length <= 24 || baselineY === undefined) return pts;
  const idxFirst = pts.findIndex((p) => Math.abs(p.y - baselineY) > 1.5);
  if (idxFirst < 0) return pts;
  const first = Math.max(0, idxFirst - 1);
  let last = pts.length - 1;
  for (let i = pts.length - 1; i >= idxFirst; i--) {
    if (Math.abs(pts[i]!.y - baselineY) > 1.5) {
      last = Math.min(pts.length - 1, i + 1);
      break;
    }
  }
  return pts.slice(first, last + 1);
}

/**
 * Build tight avoidance boxes around a traced spectral VTI envelope (split into unwrapped strip
 * segments and up to 3 vertical excursion bands per segment) so value chips land in free dark
 * space beside or beyond the curve instead of covering the peak apex.
 */
export function buildSpectralEnvelopeObstacles(
  geometry: readonly { x: number; y: number }[],
  baselineY: number,
  strip?: StripSweep,
  padPx = 5,
): ChipBox[] {
  if (geometry.length < 2) return [];
  const activePts = trimDenseVtiPoints(geometry, baselineY);
  const segments = strip ? splitWrappedStripSegments(activePts, strip, true) : [activePts];
  const boxes: ChipBox[] = [];
  for (const seg of segments) {
    if (seg.length < 2) continue;
    let segXMin = Infinity;
    let segXMax = -Infinity;
    let segYMin = Infinity;
    let segYMax = -Infinity;
    for (const p of seg) {
      if (p.x < segXMin) segXMin = p.x;
      if (p.x > segXMax) segXMax = p.x;
      if (p.y < segYMin) segYMin = p.y;
      if (p.y > segYMax) segYMax = p.y;
    }
    const spanY = segYMax - segYMin;
    if (spanY < 18) {
      boxes.push({
        left: segXMin - padPx,
        top: segYMin - padPx,
        right: segXMax + padPx,
        bottom: segYMax + padPx,
      });
      continue;
    }
    const bands = 3;
    for (let k = 0; k < bands; k++) {
      const bTop = segYMin + (spanY * k) / bands;
      const bBot = segYMin + (spanY * (k + 1)) / bands;
      let minX = Infinity;
      let maxX = -Infinity;
      for (const p of seg) {
        if (p.y >= bTop - 1e-6 && p.y <= bBot + 1e-6) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
        }
      }
      for (let i = 0; i + 1 < seg.length; i++) {
        const a = seg[i]!;
        const b = seg[i + 1]!;
        const dy = b.y - a.y;
        if (Math.abs(dy) <= 1e-6) continue;
        for (const yPlane of [bTop, bBot]) {
          const t = (yPlane - a.y) / dy;
          if (t >= 0 && t <= 1) {
            const ix = a.x + t * (b.x - a.x);
            if (ix < minX) minX = ix;
            if (ix > maxX) maxX = ix;
          }
        }
      }
      if (Number.isFinite(minX)) {
        boxes.push({
          left: minX - padPx,
          top: bTop - (k === 0 ? padPx : 0),
          right: maxX + padPx,
          bottom: bBot + (k === bands - 1 ? padPx : 0),
        });
      }
    }
  }
  return boxes;
}

export interface VerticalExcursionCaliper {
  /** Subtle horizontal level guide segments connecting endpoints to the vertical shaft. */
  guides: { x: number; y: number }[][];
  /** Vertical excursion caliper shaft at `x` spanning between `y0` and `y1`. */
  shaft: { x: number; y0: number; y1: number };
  /** Horizontal end-cap ticks at both vertical extremes of the shaft. */
  caps: [{ x0: number; x1: number; y: number }, { x0: number; x1: number; y: number }];
}

/**
 * Compute clinical vertical excursion caliper geometry for M-mode TAPSE / MAPSE measurements:
 * preserves the two editable endpoints `(p0, p1)` while projecting them via horizontal guides
 * onto a pure vertical excursion shaft (at `xMid`, or at `p1.x` if the beat wraps across the sweep).
 */
export function computeVerticalExcursionCaliper(
  p0: { x: number; y: number },
  p1: { x: number; y: number },
  strip?: StripSweep,
): VerticalExcursionCaliper {
  const directSegs = strip ? splitWrappedStripSegments([p0, p1], strip, false) : [[p0, p1]];
  const wrapped = directSegs.length > 1;
  const guides: { x: number; y: number }[][] = [];
  let xShaft: number;
  if (wrapped && strip) {
    xShaft = p1.x;
    const guideSegs = splitWrappedStripSegments([p0, { x: p1.x, y: p0.y }], strip, false);
    for (const seg of guideSegs) {
      if (seg.length >= 2) guides.push(seg);
    }
  } else {
    xShaft = (p0.x + p1.x) / 2;
    if (Math.abs(p0.x - xShaft) >= 1) guides.push([p0, { x: xShaft, y: p0.y }]);
    if (Math.abs(p1.x - xShaft) >= 1) guides.push([p1, { x: xShaft, y: p1.y }]);
  }
  const capHalf = 4.5;
  return {
    guides,
    shaft: { x: xShaft, y0: p0.y, y1: p1.y },
    caps: [
      { x0: xShaft - capHalf, x1: xShaft + capHalf, y: p0.y },
      { x0: xShaft - capHalf, x1: xShaft + capHalf, y: p1.y },
    ],
  };
}

function boxOverlapArea(a: ChipBox, b: ChipBox, pad = 0): number {
  const ox = Math.min(a.right, b.right + pad) - Math.max(a.left, b.left - pad);
  if (ox <= 0) return 0;
  const oy = Math.min(a.bottom, b.bottom + pad) - Math.max(a.top, b.top - pad);
  return oy > 0 ? ox * oy : 0;
}

function localObstacleSpanAtY(
  obstacles: readonly ChipBox[],
  anchorX: number,
  yTop: number,
  yBot: number,
): { left: number; right: number } | null {
  let clusterL = anchorX - 14;
  let clusterR = anchorX + 14;
  let found = false;
  for (let pass = 0; pass < obstacles.length; pass++) {
    let grew = false;
    for (const o of obstacles) {
      if (o.top >= yBot + 2 || o.bottom <= yTop - 2) continue;
      if (o.left <= clusterR + 6 && o.right >= clusterL - 6) {
        const nextL = found ? Math.min(clusterL, o.left) : o.left;
        const nextR = found ? Math.max(clusterR, o.right) : o.right;
        if (!found || nextL < clusterL - 1e-6 || nextR > clusterR + 1e-6) {
          clusterL = nextL;
          clusterR = nextR;
          found = true;
          grew = true;
        }
      }
    }
    if (!grew) break;
  }
  return found ? { left: clusterL, right: clusterR } : null;
}

/** Compute screen layout for a measurement value chip and its optional right-hand × delete button. */
export function computeValueChipLayout(
  textWidth: number,
  x: number,
  y: number,
  canvasW: number,
  canvasH: number,
  closable: boolean,
  placed?: ChipBox[],
  options?: ValueChipLayoutOptions,
): { chip: ChipBox; close: ChipBox | null } {
  const closeW = closable ? VALUE_CHIP_CLOSE_WIDTH : 0;
  const w = Math.ceil(textWidth) + 12 + closeW;
  const h = VALUE_CHIP_HEIGHT;
  const minLeft = options?.bounds?.left ?? 2;
  const minTop = options?.bounds?.top ?? 2;
  const maxRight = options?.bounds?.right ?? canvasW - 2;
  const maxBottom = options?.bounds?.bottom ?? canvasH - 2;
  const maxLeft = Math.max(minLeft, maxRight - w);
  const maxTop = Math.max(minTop, maxBottom - h);
  const hardPlaced = placed ?? [];
  const obstacles = options?.obstacles ?? [];
  const preferBelow = Boolean(options?.preferBelow);

  const gap = 8;
  const yAbove = y - h - 6;
  const yBelow = y + 8;
  const yMid = y - h / 2;
  const primaryY = preferBelow
    ? yBelow + h <= maxBottom
      ? yBelow
      : yAbove
    : yAbove >= minTop
      ? yAbove
      : yBelow;
  const secondaryY = primaryY === yAbove ? yBelow : yAbove;

  const candidates: Array<{ rawLeft: number; rawTop: number; bias: number }> = [];
  const seen = new Set<string>();
  const addCandidate = (rawLeft: number, rawTop: number, bias: number) => {
    const k = `${Math.round(rawLeft)},${Math.round(rawTop)}`;
    if (seen.has(k)) return;
    seen.add(k);
    candidates.push({ rawLeft, rawTop, bias });
  };

  // Primary anchor slots (right, left flip, centered, middle-flank, opposite side)
  addCandidate(x + gap, primaryY, 0);
  addCandidate(x - gap - w, primaryY, 1.5);
  addCandidate(x - w / 2, primaryY, 2.5);
  addCandidate(x + gap, yMid, 3);
  addCandidate(x - gap - w, yMid, 3.5);
  addCandidate(x + gap, secondaryY, 5);
  addCandidate(x - gap - w, secondaryY, 5.5);
  addCandidate(x - w / 2, secondaryY, 6);

  // Flank candidates around local obstacle clusters (e.g. traced spectral VTI envelope bands)
  if (obstacles.length > 0) {
    const yLevels: number[] = [primaryY, yMid, secondaryY];
    if (preferBelow) {
      yLevels.push(yBelow + h + 3);
      for (let step = 1; step <= 5; step++) yLevels.push(y - step * (h + 4) - 4);
    } else {
      yLevels.push(yAbove - h - 3);
      for (let step = 1; step <= 5; step++) yLevels.push(y + 8 + step * (h + 3));
    }
    for (let idx = 0; idx < yLevels.length; idx++) {
      const yc = yLevels[idx]!;
      if (yc < minTop - 2 || yc > maxTop + 2) continue;
      const span = localObstacleSpanAtY(obstacles, x, yc, yc + h);
      if (!span) continue;
      const stepBias = 1.5 + idx * 0.4;
      addCandidate(span.right + 6, yc, stepBias);
      addCandidate(span.left - 6 - w, yc, stepBias + 0.5);
    }
    // Clear-sky fallback beyond the full vertical extent of the local obstacle column
    // (e.g. narrow viewports where a wide CW VTI chip cannot fit beside either flank of a deep jet)
    let colTop = Infinity;
    let colBot = -Infinity;
    for (const o of obstacles) {
      if (o.left <= x + 40 && o.right >= x - 40 && o.bottom >= minTop && o.top <= maxBottom) {
        if (o.top > minTop + 18 && o.top < colTop) colTop = o.top;
        if (o.bottom > colBot) colBot = o.bottom;
      }
    }
    const clearYs: number[] = [];
    if (Number.isFinite(colTop) && colTop - h - 4 >= minTop) clearYs.push(colTop - h - 4);
    if (Number.isFinite(colBot) && colBot + 4 <= maxTop) clearYs.push(colBot + 4);
    if (minTop + 2 <= maxTop) clearYs.push(minTop + 2);
    for (const cy of clearYs) {
      addCandidate(x + gap, cy, 8);
      addCandidate(x - gap - w, cy, 8.5);
      addCandidate(maxLeft, cy, 9);
      addCandidate(minLeft, cy, 9.5);
    }
  }

  // Vertical & horizontal stack nudges around already-placed chips (and frozen quick-measure bar)
  if (hardPlaced.length > 0) {
    const baseCount = candidates.length;
    for (let i = 0; i < baseCount; i++) {
      const base = candidates[i]!;
      const colLeft = Math.max(minLeft, Math.min(maxLeft, Math.round(base.rawLeft)));
      let downTop = Math.max(minTop, Math.min(maxTop, Math.round(base.rawTop)));
      let upTop = downTop;
      for (let attempt = 0; attempt < 6; attempt++) {
        const hitDown = hardPlaced.find(
          (r) =>
            colLeft < r.right + 2 &&
            colLeft + w > r.left - 2 &&
            downTop < r.bottom + 2 &&
            downTop + h > r.top - 2,
        );
        if (hitDown) {
          downTop = hitDown.bottom + 3;
          if (downTop <= maxTop) {
            addCandidate(colLeft, downTop, base.bias + 1 + attempt * 0.5);
            if (obstacles.length > 0) {
              const span = localObstacleSpanAtY(obstacles, x, downTop, downTop + h);
              if (span) {
                addCandidate(span.right + 6, downTop, base.bias + 1.2 + attempt * 0.5);
                addCandidate(span.left - 6 - w, downTop, base.bias + 1.6 + attempt * 0.5);
              }
            }
          }
          addCandidate(hitDown.right + 4, base.rawTop, base.bias + 2 + attempt * 0.5);
          addCandidate(hitDown.left - 4 - w, base.rawTop, base.bias + 2.4 + attempt * 0.5);
        }
        const hitUp = hardPlaced.find(
          (r) =>
            colLeft < r.right + 2 &&
            colLeft + w > r.left - 2 &&
            upTop < r.bottom + 2 &&
            upTop + h > r.top - 2,
        );
        if (hitUp) {
          upTop = hitUp.top - h - 3;
          if (upTop >= minTop) {
            addCandidate(colLeft, upTop, base.bias + 1.2 + attempt * 0.5);
            if (obstacles.length > 0) {
              const span = localObstacleSpanAtY(obstacles, x, upTop, upTop + h);
              if (span) {
                addCandidate(span.right + 6, upTop, base.bias + 1.4 + attempt * 0.5);
                addCandidate(span.left - 6 - w, upTop, base.bias + 1.8 + attempt * 0.5);
              }
            }
          }
        }
        if (!hitDown && !hitUp) break;
      }
    }
  }

  let bestBox: ChipBox | null = null;
  let bestScore = Infinity;
  for (const cand of candidates) {
    const left = Math.max(minLeft, Math.min(maxLeft, Math.round(cand.rawLeft)));
    const top = Math.max(minTop, Math.min(maxTop, Math.round(cand.rawTop)));
    const box: ChipBox = { left, top, right: left + w, bottom: top + h };
    let placedOverlap = 0;
    for (const p of hardPlaced) placedOverlap += boxOverlapArea(box, p, 2);
    let obstacleOverlap = 0;
    for (const o of obstacles) obstacleOverlap += boxOverlapArea(box, o, 2);
    const clampShift = Math.abs(left - cand.rawLeft) + Math.abs(top - cand.rawTop);
    const nearestX = Math.max(box.left, Math.min(x, box.right));
    const nearestY = Math.max(box.top, Math.min(y, box.bottom));
    const anchorDist = Math.hypot(nearestX - x, nearestY - y);
    const score =
      placedOverlap * 10_000 +
      obstacleOverlap * 2_000 +
      clampShift * 4 +
      anchorDist * 0.45 +
      cand.bias;
    if (score < bestScore) {
      bestScore = score;
      bestBox = box;
    }
  }

  const chip: ChipBox = bestBox ?? {
    left: Math.max(minLeft, Math.min(maxLeft, Math.round(x + gap))),
    top: Math.max(minTop, Math.min(maxTop, Math.round(primaryY))),
    right: Math.max(minLeft, Math.min(maxLeft, Math.round(x + gap))) + w,
    bottom: Math.max(minTop, Math.min(maxTop, Math.round(primaryY))) + h,
  };
  const close: ChipBox | null = closable
    ? { left: chip.right - closeW, top: chip.top, right: chip.right, bottom: chip.bottom }
    : null;
  return { chip, close };
}

/** Hit-test the topmost measurement chip × button at screen point `p`. */
export function hitTestMeasurementChipDelete(
  p: { x: number; y: number },
  targets: readonly MeasurementChipDeleteTarget[],
  padPx = 3,
): string | null {
  for (let i = targets.length - 1; i >= 0; i--) {
    const t = targets[i]!;
    if (
      p.x >= t.left - padPx &&
      p.x <= t.right + padPx &&
      p.y >= t.top - padPx &&
      p.y <= t.bottom + padPx
    ) {
      return t.measurementId;
    }
  }
  return null;
}

export function drawOverlay(
  canvas: HTMLCanvasElement,
  hud: SimOutput,
  st: SimStore,
  pending: { x: number; y: number }[],
  lassoDraft: { x: number; y: number }[] = [],
  livePreview: LivePreview | null = null,
  activeHandle: ActiveMeasurementHandle | null = null,
  colorBoxHover: ColorBoxHandleId | 'move' | null = null,
  arrowDraft: { x0: number; y0: number; x1: number; y1: number } | null = null,
  hoveredDeleteId: string | null = null,
  outDeleteTargets?: MeasurementChipDeleteTarget[],
  ammHover: AmmHandleId | null = null,
  activeDopplerControl: ActiveDopplerControl | null = null,
  sourceCanvas: HTMLCanvasElement | null = null,
  probePill: ProbePill | null = null,
): void {
  if (outDeleteTargets) outDeleteTargets.length = 0;
  const dopplerControl = composingForExport ? null : activeDopplerControl;
  const { ui, activeTool, measurements, reviewMarkers } = st;
  // The console may already be ahead of this frame. Draw the same ray and box as its CutMap,
  // including when reviewing older acquisitions which kept out-of-sector coordinates.
  const m = hud.sector;
  const acq = hud.acquisition ?? st;
  const { modality, settings, spectral, anatomicalMmode } = acq;
  const cursorTheta = clampCursorTheta(acq.cursorThetaRad, m.sectorRad);
  const gateDepth = clampGateDepth(hud.gate?.trackedDepthCm ?? acq.gateDepthCm, m.depthCm);
  const acqColor = modality === 'color' ? clampColorBox(acq.color, m.sectorRad, m.depthCm) : acq.color;
  const color =
    hud.frozen && hud.acquisition ? resolveFrozenColorSettings(acqColor, st.color) : acqColor;
  const displaySettings =
    hud.frozen && hud.acquisition ? resolveFrozenDisplaySettings(settings, st.settings) : settings;
  const dpr = window.devicePixelRatio || 1;
  const W = hud.width,
    H = hud.height;
  if (canvas.width !== W * dpr || canvas.height !== H * dpr) {
    canvas.width = W * dpr;
    canvas.height = H * dpr;
  }
  let ctx = overlayCtxCache.get(canvas) ?? null;
  if (!ctx) {
    ctx = canvas.getContext('2d');
    if (ctx) overlayCtxCache.set(canvas, ctx);
  }
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (imageSegmentsOn(st)) drawSegmentLayer(ctx, hud, st);
  else useSegmentOrientation.getState().set(null, false);
  if (imageAiSegOn(st)) drawAiSegLayerLazy(ctx, sourceCanvas, hud, st, modality, requestOverlayRedraw);
  else resetAiSegOverlayIfLoaded();
  if (imageStrainOn(st)) drawAiStrainLayerLazy(ctx, sourceCanvas, hud, st, modality, requestOverlayRedraw);
  else resetAiStrainOverlayIfLoaded();
  if (imageAnatomyLabelsOn(st)) drawAnatomyLabelsLayer(ctx, hud, st);
  if (modePolicy(st.mode).hintsEnabled) drawStructureOutline(ctx, hud);
  ctx.font = canvasFont(11);
  ctx.textBaseline = 'middle';
  const sectorH = m.height;
  const half = m.sectorRad / 2;
  // Sub-pixel anti-aliased sector framing bevel + curved phased-array footprint cap
  drawSectorFrameBevel(ctx, m, W, sectorH);
  const { rightX, inward } = sectorDepthRulerEdge(m, W);
  // Respect the actual sector depth ruler edge (both outward ticks and inward "5 cm" numerals).
  const rulerClearRight = inward ? Math.max(40, rightX - 44) : Math.max(40, rightX - 4);
  // Clinical depth ruler (decision 200/201): 0.5 cm micro-ticks, 1 cm minor ticks, 5 cm major ticks
  const dir = inward ? -1 : 1;
  ctx.font = canvasFont(10, 'mono');
  ctx.textAlign = inward ? 'right' : 'left';
  ctx.lineWidth = 1;
  const showHalfCm = m.pxPerCm >= 18;
  let labeledFirstMajor = false;
  for (let halfSteps = 1; halfSteps <= Math.round(m.depthCm * 2); halfSteps++) {
    const d = halfSteps * 0.5;
    const isWhole = halfSteps % 2 === 0;
    if (!isWhole && !showHalfCm) continue;
    const y = Math.round(m.apexY + d * m.pxPerCm) + 0.5;
    if (y < 6) continue;
    if (y > sectorH - 2) break;
    const major = isWhole && Math.round(d) % 5 === 0;
    ctx.strokeStyle = major
      ? 'rgba(245, 176, 56, 0.92)'
      : isWhole
        ? 'rgba(245, 168, 48, 0.56)'
        : 'rgba(245, 168, 48, 0.28)';
    const len = major ? 8 : isWhole ? 4.5 : 2.5;
    ctx.beginPath();
    ctx.moveTo(rightX, y);
    ctx.lineTo(rightX + dir * len, y);
    ctx.stroke();
    if (major) {
      const showUnit = !labeledFirstMajor && (!inward || modality === '2d');
      const label = showUnit ? `${Math.round(d)} cm` : `${Math.round(d)}`;
      labeledFirstMajor = true;
      const lx = rightX + dir * 11;
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.88)';
      ctx.strokeText(label, lx, y);
      ctx.fillStyle = 'rgba(251, 198, 92, 0.94)';
      ctx.fillText(label, lx, y);
      ctx.restore();
    }
  }
  ctx.textAlign = 'left';
  ctx.font = canvasFont(11);
  // Refined clinical dual-chevron focal zone caret
  const fy = m.apexY + settings.focusCm * m.pxPerCm;
  if (fy >= 6 && fy < sectorH) {
    ctx.save();
    ctx.fillStyle = '#ffc857';
    ctx.beginPath();
    ctx.moveTo(rightX - 1.5, fy);
    ctx.lineTo(rightX - 8.5, fy - 4.2);
    ctx.lineTo(rightX - 6.8, fy);
    ctx.lineTo(rightX - 8.5, fy + 4.2);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
  // Crisp probe-index orientation marker with subtle clinical halo
  const mark = orientationMarker(m);
  ctx.save();
  ctx.fillStyle = 'rgba(92, 200, 255, 0.22)';
  ctx.beginPath();
  ctx.arc(mark.x, mark.y, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#6ad1ff';
  ctx.beginPath();
  ctx.arc(mark.x, mark.y, 3.6, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(218, 244, 255, 0.72)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
  if (modality === '2d' || modality === 'color') {
    drawGrayscaleBar(ctx, m, W, sectorH, displaySettings);
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, W, sectorH);
  ctx.clip();
  // A zero TGC curve carries no information about gain compensation.
  if (displaySettings.tgcDb.some((db) => db !== 0)) {
    ctx.strokeStyle = 'rgba(92,200,255,0.5)';
    ctx.beginPath();
    for (let i = 0; i <= 20; i++) {
      const d = (i / 20) * m.depthCm;
      const y = m.apexY + d * m.pxPerCm;
      const db = tgcAtDepth(displaySettings, d);
      const x = 14 + (db / 15) * 10;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  if (modality === 'color') {
    drawArcBox(
      ctx,
      m,
      color.boxThetaMinRad,
      color.boxThetaMaxRad,
      color.boxRMinCm,
      color.boxRMaxCm,
      colorBoxHover === 'move' ? 'rgba(116, 240, 176, 0.96)' : 'rgba(110, 224, 170, 0.72)',
      !hud.frozen,
      colorBoxHover,
    );
  }
  ctx.restore();
  let colorBarGeom: ReturnType<typeof computeColorBarGeometry> | null = null;
  if (modality === 'color' || modality === 'cmm') {
    const hudTopClearY = readHudTopClearY(canvas);
    colorBarGeom = computeColorBarGeometry(modality, color, m, W, sectorH, rightX, inward, hudTopClearY);
    const barControl =
      dopplerControl &&
      (dopplerControl.id === 'color-baseline' || dopplerControl.id === 'color-scale')
        ? { id: dopplerControl.id, dragging: dopplerControl.dragging }
        : null;
    drawColorBar(ctx, modality, color, m, W, sectorH, rightX, inward, hudTopClearY, barControl);
  }
  let stripHeaderRight = 0;
  if (isStripModality(modality)) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, W, sectorH);
    ctx.clip();
    if (modality === 'm-mode' && anatomicalMmode?.enabled) {
      drawAnatomicalMmodeCursor(ctx, m, anatomicalMmode, !hud.frozen, ammHover);
    } else {
      const p0 = polarToPixel(m, 0.3, cursorTheta);
      const p1 = polarToPixel(m, m.depthCm, cursorTheta);
      ctx.strokeStyle = MODALITIES[modality].strip === 'm-mode' ? '#5cc8ff' : '#ffc857';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (hasGate(modality)) {
      const g0 = polarToPixel(m, gateDepth - spectral.gateLengthCm / 2, cursorTheta);
      const g1 = polarToPixel(m, gateDepth + spectral.gateLengthCm / 2, cursorTheta);
      ctx.strokeStyle = '#ffc857';
      ctx.lineWidth = 2;
      const nx = -(g1.y - g0.y),
        ny = g1.x - g0.x;
      const nl = Math.hypot(nx, ny) || 1;
      for (const g of [g0, g1]) {
        ctx.beginPath();
        ctx.moveTo(g.x - (nx / nl) * 6, g.y - (ny / nl) * 6);
        ctx.lineTo(g.x + (nx / nl) * 6, g.y + (ny / nl) * 6);
        ctx.stroke();
      }
      // HPRF physical range-ambiguity ghost sample-volume brackets along the PW beam
      if (modality === 'pw' && spectral.hprf) {
        const hprfAcq = depthLimitedPulsedAcquisition(
          gateDepth,
          spectral.gateLengthCm,
          settings.frequencyMHz,
          spectral.scaleMps,
          undefined,
          true,
        );
        if (hprfAcq.ghostDepthsCm.length > 0) {
          ctx.strokeStyle = 'rgba(255, 200, 87, 0.65)';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([2, 2]);
          for (const rGhost of hprfAcq.ghostDepthsCm) {
            const gh0 = polarToPixel(m, rGhost - spectral.gateLengthCm / 2, cursorTheta);
            const gh1 = polarToPixel(m, rGhost + spectral.gateLengthCm / 2, cursorTheta);
            for (const gh of [gh0, gh1]) {
              ctx.beginPath();
              ctx.moveTo(gh.x - (nx / nl) * 4.5, gh.y - (ny / nl) * 4.5);
              ctx.lineTo(gh.x + (nx / nl) * 4.5, gh.y + (ny / nl) * 4.5);
              ctx.stroke();
            }
          }
          ctx.setLineDash([]);
          const tag = polarToPixel(m, hprfAcq.ghostDepthsCm[0]!, cursorTheta);
          ctx.fillStyle = 'rgba(255, 200, 87, 0.85)';
          ctx.font = canvasFont(9, 'mono');
          ctx.fillText('HPRF', tag.x + 8, tag.y);
          ctx.font = canvasFont(11);
        }
      }
      ctx.lineWidth = 1;
    } else if (modality === 'cw') {
      // the CW focus (`spectralFocusCm`): a small diamond on the line where the click set it
      const d = cwFocusDiamond(m, gateDepth, cursorTheta);
      ctx.strokeStyle = '#ffc857';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      d.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.closePath();
      ctx.stroke();
      ctx.lineWidth = 1;
    }
    ctx.restore();
    const angleBadge = resolveFlowAngleBadge(st, modality, hud.gate);
    if (angleBadge) {
      // Smoothly pull the θ badge proximal to deeper PW/TDI gates (ramp 4.0 → 7.5 cm, zero abrupt jump)
      // and clamp anchorDepth into the visible sector band (preserving beam coupling under 2× zoom
      // and clearing top HUD controls on compact viewports).
      const pullFrac = Math.max(0, Math.min(1, (gateDepth - 4.0) / 3.5));
      const desiredProximal = Math.min(gateDepth - 2.4, m.depthCm * 0.42);
      const rawDepth = hasGate(modality)
        ? gateDepth + pullFrac * (desiredProximal - gateDepth)
        : m.depthCm * 0.52;
      const cosT = Math.max(0.25, Math.cos(cursorTheta));
      const minTopY = Math.max(m.apexY + 18, W <= 700 ? 78 : 50);
      const pxStep = Math.max(1e-3, m.pxPerCm * cosT);
      const minVisibleDepth = Math.max(0.5, (minTopY - m.apexY) / pxStep);
      const maxVisibleDepth = Math.max(minVisibleDepth, (sectorH - 18 - m.apexY) / pxStep);
      const anchorDepth = Math.max(minVisibleDepth, Math.min(maxVisibleDepth, rawDepth));
      const anchor = polarToPixel(m, anchorDepth, cursorTheta);
      drawAngleBadge(
        ctx,
        angleBadge.angleDeg,
        angleBadge.quality,
        anchor.x,
        anchor.y,
        W,
        Math.max(14, m.apexY),
        sectorH,
        m.apexX,
        rulerClearRight,
      );
    }
    const strip = hud.strip;
    if (strip.kind !== null && strip.width > 0) {
      // Crisp 1px clinical duplex bezel hairline in the gutter between upper 2D sector and lower strip
      const divY = strip.y >= 1 ? Math.floor(strip.y) - 0.5 : 0.5;
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 172, 200, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(strip.x, divY);
      ctx.lineTo(strip.x + strip.width, divY);
      ctx.stroke();
      ctx.restore();
    }
    if (strip.kind === 'spectral') {
      const useCmpsAxis = Boolean(strip.aliasing);
      const specScaleLit = dopplerControl?.id === 'spectral-scale';
      const specBaseLit = dopplerControl?.id === 'spectral-baseline';
      const draggingSpectral = Boolean(
        !hud.frozen && (specScaleLit || specBaseLit) && dopplerControl?.dragging,
      );
      const liveRange = draggingSpectral ? spectralRange(st.spectral) : null;
      const stripTopVal = liveRange ? liveRange.vMax : strip.topValue;
      const stripBotVal = liveRange ? liveRange.vMin : strip.bottomValue;
      const ticks = computeSpectralTicks(stripTopVal, stripBotVal, useCmpsAxis);
      const scaleLeft = strip.x + strip.width - SPECTRAL_SCALE_COL_PX;
      if (specScaleLit) {
        ctx.save();
        ctx.fillStyle = dopplerControl.dragging
          ? 'rgba(110, 231, 183, 0.12)'
          : 'rgba(110, 231, 183, 0.06)';
        ctx.fillRect(scaleLeft, strip.y, SPECTRAL_SCALE_COL_PX, strip.height);
        ctx.strokeStyle = dopplerControl.dragging
          ? 'rgba(110, 231, 183, 0.72)'
          : 'rgba(110, 231, 183, 0.35)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(scaleLeft + 0.5, strip.y);
        ctx.lineTo(scaleLeft + 0.5, strip.y + strip.height);
        ctx.stroke();
        ctx.restore();
      }
      // Pre-measure top-left spectral header pill so ASE baseline ticks and stripObstacles use its exact width.
      ctx.font = canvasFont(10.5, 'mono');
      const headerText = stripHeaderText(strip, modality);
      const htw = Math.ceil(ctx.measureText(headerText).width);
      const badgeX = strip.x + 5;
      const badgeY = strip.y + 3;
      const badgeW = htw + 12;
      const badgeH = 17;
      stripHeaderRight = badgeX + badgeW;

      // Pre-measure right-edge velocity pills so dashed hairlines stop cleanly left of the widest pill too.
      ctx.font = canvasFont(10, 'mono');
      let minPillX = scaleLeft;
      for (const tick of ticks) {
        const tw = Math.ceil(ctx.measureText(tick.label).width);
        minPillX = Math.min(minPillX, W - 9 - tw - 3);
      }
      const hairlineRight = Math.min(scaleLeft, minPillX - 2);

      // Subtle horizontal velocity calibration hairlines at major non-zero ticks (GE/Philips clinical style),
      // stopping left of both scaleLeft and the widest velocity pill so lines never cross tick labels.
      ctx.save();
      ctx.setLineDash([2, 6]);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
      ctx.lineWidth = 1;
      for (const tick of ticks) {
        if (Math.abs(tick.valueMps) < 1e-6) continue;
        const y = strip.y + strip.height * tick.frac;
        ctx.beginPath();
        ctx.moveTo(strip.x, y);
        ctx.lineTo(hairlineRight, y);
        ctx.stroke();
      }
      ctx.restore();
      // ASE time-scale calibration ticks directly on the zero baseline (200 ms minor, 1000 ms major),
      // drawn before the right-edge velocity pills, cleared behind the header pill if baseline sits near top,
      // and stopped left of the scale column.
      const cols200ms = strip.secondsPerColumn > 0 ? 0.2 / strip.secondsPerColumn : 0;
      const zeroY = spectralZeroY({
        y: strip.y,
        height: strip.height,
        topValue: stripTopVal,
        bottomValue: stripBotVal,
      });
      // Crisp HiDPI sub-pixel-aligned vector zero baseline spanning the full strip width so it stays
      // razor-sharp across fractional baseline shifts and remains unbroken over right-ruler feathering.
      if (stripTopVal >= -1e-6 && stripBotVal <= 1e-6) {
        const { y: baseLineY, lineWidth: baseLineW } = alignSpectralBaselineY(
          zeroY,
          strip.y,
          strip.height,
          dpr,
        );
        ctx.save();
        ctx.setLineDash([]);
        ctx.strokeStyle = 'rgba(114, 208, 126, 0.68)';
        ctx.lineWidth = baseLineW;
        ctx.beginPath();
        ctx.moveTo(strip.x, baseLineY);
        ctx.lineTo(strip.x + strip.width, baseLineY);
        ctx.stroke();
        ctx.restore();
      }
      if (cols200ms > 4) {
        const tickMinX = zeroY - 5 <= badgeY + badgeH ? badgeX + badgeW + 2 : strip.x;
        const tickMaxX = hairlineRight - 2;
        for (let k = 1; k * cols200ms < strip.width; k++) {
          const x = strip.x + k * cols200ms;
          if (x <= tickMinX) continue;
          if (x >= tickMaxX) break;
          const major = k % 5 === 0;
          const halfTick = major ? 4.5 : 2.2;
          ctx.strokeStyle = major ? 'rgba(165,220,175,0.62)' : 'rgba(130,190,145,0.34)';
          ctx.beginPath();
          ctx.moveTo(x, zeroY - halfTick);
          ctx.lineTo(x, zeroY + halfTick);
          ctx.stroke();
        }
      }
      // Right-edge velocity ticks and dark-glass contrast pills, strictly above the ECG band and its
      // frozen playhead triangle (ey - 7 .. ey - 1) when visible. Non-zero ticks whose true velocity
      // coordinate lies behind that band keep their tick mark but omit a displaced label so the linear
      // scale never bunches (e.g. -125/-150 or -4/-6); the zero baseline label is always preserved.
      const ecgTop = ui.showEcg ? ecgLayoutOf(hud, modality).y : strip.y + strip.height;
      const ecgBottomLimit = ui.showEcg
        ? Math.min(strip.y + strip.height - 8, ecgTop - 15)
        : strip.y + strip.height - 8;
      ctx.font = canvasFont(10, 'mono');
      ctx.textAlign = 'right';
      const zeroTick = ticks.find((t) => Math.abs(t.valueMps) < 1e-6);
      const zeroPillTop = zeroTick
        ? Math.min(ecgBottomLimit, Math.max(strip.y + 8, strip.y + strip.height * zeroTick.frac)) - 7.5
        : Infinity;
      let lastPillBottom = -Infinity;
      for (const tick of ticks) {
        const y = strip.y + strip.height * tick.frac;
        const isZero = Math.abs(tick.valueMps) < 1e-6;
        // Right-edge calibration tick mark
        ctx.strokeStyle = specScaleLit
          ? isZero
            ? 'rgba(167, 243, 208, 0.95)'
            : 'rgba(167, 243, 208, 0.72)'
          : isZero
            ? 'rgba(130,210,145,0.78)'
            : 'rgba(154,164,181,0.52)';
        ctx.beginPath();
        ctx.moveTo(W - 5, y);
        ctx.lineTo(W, y);
        ctx.stroke();
        if (ui.showEcg && !isZero && y > ecgTop - 11) continue;
        const labelY = Math.min(ecgBottomLimit, Math.max(strip.y + 8, y));
        const pillH = 14;
        const pillY = labelY - pillH / 2 - 0.5;
        const overlapsZero =
          zeroPillTop < Infinity && pillY < zeroPillTop + pillH + 1 && pillY + pillH + 1 > zeroPillTop;
        if (!isZero && (pillY < lastPillBottom + 1 || overlapsZero)) {
          continue;
        }
        const tw = Math.ceil(ctx.measureText(tick.label).width);
        const pillW = tw + 6;
        const pillX = W - 9 - tw - 3;
        ctx.fillStyle = 'rgba(7, 11, 16, 0.78)';
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 3);
        ctx.fill();
        ctx.fillStyle = specScaleLit ? '#e6fff3' : isZero ? '#b7e4c2' : '#d5dde8';
        ctx.fillText(tick.label, W - 9, labelY);
        lastPillBottom = pillY + pillH;
      }
      // Top-left spectral parameter pill matching M-mode/AMM/CMM strip chrome
      ctx.textAlign = 'left';
      ctx.font = canvasFont(10.5, 'mono');
      ctx.fillStyle = 'rgba(7, 11, 16, 0.78)';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(badgeX, badgeY, badgeW, badgeH, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(headerText, badgeX + 6, badgeY + badgeH / 2 + 0.5);
      if (specBaseLit) {
        ctx.save();
        ctx.strokeStyle = dopplerControl.dragging
          ? 'rgba(110, 231, 183, 0.96)'
          : 'rgba(134, 239, 172, 0.72)';
        ctx.lineWidth = dopplerControl.dragging ? 2 : 1.5;
        ctx.beginPath();
        ctx.moveTo(strip.x, zeroY);
        ctx.lineTo(scaleLeft, zeroY);
        ctx.stroke();
        // Minimalist vertical double-chevron grip centered on the baseline
        const gx = strip.x + Math.round((scaleLeft - strip.x) * 0.5);
        ctx.fillStyle = dopplerControl.dragging ? '#6ee7b7' : '#a7f3d0';
        ctx.beginPath();
        ctx.moveTo(gx, zeroY - 7);
        ctx.lineTo(gx - 3.5, zeroY - 2.5);
        ctx.lineTo(gx + 3.5, zeroY - 2.5);
        ctx.closePath();
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(gx, zeroY + 7);
        ctx.lineTo(gx - 3.5, zeroY + 2.5);
        ctx.lineTo(gx + 3.5, zeroY + 2.5);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      if (draggingSpectral && dopplerControl) {
        const pill = formatDopplerDragChip(
          dopplerControl.id,
          modality,
          st.spectral.scaleMps,
          st.spectral.baselineShiftMps,
        );
        const pillY = specBaseLit ? zeroY : strip.y + strip.height / 2;
        const transientMaxY = ui.showEcg ? Math.min(strip.y + strip.height - 6, ecgTop - 8) : strip.y + strip.height - 6;
        drawTransientPill(
          ctx,
          pill,
          hairlineRight - 6,
          pillY,
          'right',
          W,
          strip.y + 4,
          transientMaxY,
        );
      }
      ctx.font = canvasFont(11);
    } else if (strip.kind === 'm-mode') {
      const mTicks = computeMmodeDepthTicks(strip.bottomValue);
      // Subtle horizontal 5 cm depth guides across the M-mode/CMM strip (dashed so leaflets stay unobstructed)
      ctx.save();
      ctx.setLineDash([2, 6]);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
      ctx.lineWidth = 1;
      for (const tick of mTicks) {
        if (!tick.major) continue;
        const y = strip.y + tick.frac * strip.height;
        ctx.beginPath();
        ctx.moveTo(strip.x, y);
        ctx.lineTo(strip.x + strip.width - 28, y);
        ctx.stroke();
      }
      ctx.restore();
      // Right-edge 1 cm minor / 5 cm major depth scale ticks and contrast-backed labels
      const ecgBottomLimit = ui.showEcg
        ? Math.min(strip.y + strip.height - 8, ecgLayoutOf(hud, modality).y - 8)
        : strip.y + strip.height - 8;
      ctx.font = canvasFont(10, 'mono');
      ctx.textAlign = 'right';
      for (const tick of mTicks) {
        const y = strip.y + tick.frac * strip.height;
        ctx.strokeStyle = tick.major ? 'rgba(245, 158, 11, 0.85)' : 'rgba(245, 158, 11, 0.45)';
        ctx.beginPath();
        ctx.moveTo(W - (tick.major ? 8 : 4), y);
        ctx.lineTo(W, y);
        ctx.stroke();
        if (tick.label) {
          const labelY = Math.min(ecgBottomLimit, Math.max(strip.y + 8, y));
          const tw = Math.ceil(ctx.measureText(tick.label).width);
          const pillW = tw + 6;
          const pillH = 14;
          const pillX = W - 12 - tw - 3;
          const pillY = labelY - pillH / 2 - 0.5;
          ctx.fillStyle = 'rgba(7, 11, 16, 0.74)';
          ctx.beginPath();
          ctx.roundRect(pillX, pillY, pillW, pillH, 3);
          ctx.fill();
          ctx.fillStyle = '#fbbf24';
          ctx.fillText(tick.label, W - 12, labelY);
        }
      }
      ctx.textAlign = 'left';
      ctx.font = canvasFont(10.5, 'mono');
      const mHeader = stripHeaderText(strip, modality);
      const mtw = Math.ceil(ctx.measureText(mHeader).width);
      const badgeX = strip.x + 5;
      const badgeY = strip.y + 3;
      const badgeW = mtw + 12;
      const badgeH = 17;
      stripHeaderRight = badgeX + badgeW;
      // ASE time-scale calibration ticks along the top of the M-mode/CMM strip (200 ms minor, 1000 ms major),
      // starting past the header badge so tick lines never poke behind the pill edge.
      const cols200ms = strip.secondsPerColumn > 0 ? 0.2 / strip.secondsPerColumn : 0;
      if (cols200ms > 4) {
        const tickMinX = badgeX + badgeW + 2;
        for (let k = 1; k * cols200ms < strip.width; k++) {
          const x = strip.x + k * cols200ms;
          if (x <= tickMinX) continue;
          const major = k % 5 === 0;
          const len = major ? 6 : 3;
          ctx.strokeStyle = major ? 'rgba(165,220,175,0.62)' : 'rgba(130,190,145,0.34)';
          ctx.beginPath();
          ctx.moveTo(x, strip.y + 1);
          ctx.lineTo(x, strip.y + 1 + len);
          ctx.stroke();
        }
      }
      ctx.fillStyle = 'rgba(7, 11, 16, 0.78)';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(badgeX, badgeY, badgeW, badgeH, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(mHeader, badgeX + 6, badgeY + badgeH / 2 + 0.5);
      ctx.font = canvasFont(11);
    } else if (hud.frozen && hud.acquisition?.stripAcquisitionId != null) {
      ctx.fillStyle = '#9aa4b5';
      ctx.fillText('La tira de esta adquisición ya no está disponible.', 12, strip.y + 24);
    }
  }
  if (ui.showPhysics) {
    ctx.strokeStyle = 'rgba(92,200,255,0.25)';
    const lines = Number(hud.stats['lines'] ?? 0);
    const n = Math.max(8, Math.min(48, Math.round(lines / 4)));
    for (let i = 0; i <= n; i++) {
      const th = -half + (m.sectorRad * i) / n;
      const p1 = polarToPixel(m, m.depthCm, th);
      ctx.beginPath();
      ctx.moveTo(m.apexX, m.apexY);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(255,200,87,0.6)';
    drawArc(ctx, m, settings.focusCm - 1.5, -half, half);
    drawArc(ctx, m, settings.focusCm + 1.5, -half, half);
    ctx.fillStyle = '#ffc857';
    ctx.fillText('zona focal', m.apexX - 30, m.apexY + (settings.focusCm + 2.2) * m.pxPerCm);
  }
  if (ui.showEcg && hud.ecg.length > 3) {
    const layout = ecgLayoutOf(hud, modality);
    const { y: ey, height: eh } = layout;
    if (hud.frozen) {
      // the cine buffer as a band on the ECG and the frame shown as a playhead (decision 190)
      const x0 = ecgX(hud.cineWindow.startS, layout);
      const x1 = ecgX(hud.cineWindow.endS, layout);
      ctx.fillStyle = 'rgba(255,200,87,0.09)';
      // on a strip's sweep the band may run past the right edge and on from the left (decision 231)
      if (x1 >= x0) ctx.fillRect(x0, ey, Math.max(1, x1 - x0), eh);
      else {
        ctx.fillRect(x0, ey, layout.x0 + layout.width - x0, eh);
        ctx.fillRect(layout.x0, ey, Math.max(1, x1 - layout.x0), eh);
      }
    }
    const ecgLines = ecgTracePoints(hud.ecg, layout);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    // Subtle CRT/OLED phosphor bloom beneath the ECG core trace
    ctx.strokeStyle = 'rgba(72, 224, 138, 0.24)';
    ctx.lineWidth = 3.6;
    ctx.beginPath();
    for (const line of ecgLines)
      line.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();
    ctx.strokeStyle = '#5ee396';
    ctx.lineWidth = 1.35;
    ctx.stroke();
    // the breathing phase during free breathing, inspiration up, in the displayed frame's own acquisition; not amber,
    // which marks the cine band, the playhead and the sweep head
    if (hud.acquisition?.patient.respiration === 'free-breathing') {
      const respLines = respirationTracePoints(hud.ecg, layout);
      ctx.strokeStyle = 'rgba(186, 230, 253, 0.6)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const line of respLines)
        line.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.stroke();
      if (respLines.length) {
        ctx.font = canvasFont(8, 'mono');
        ctx.textAlign = 'left';
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(0,0,0,0.8)';
        ctx.strokeText('Resp', layout.x0 + 2, ey + 5);
        ctx.fillStyle = 'rgba(186, 230, 253, 0.75)';
        ctx.fillText('Resp', layout.x0 + 2, ey + 5);
      }
    }
    ctx.restore();
    ctx.lineWidth = 1;
    ctx.fillStyle = '#ffc857';
    if (hud.frozen) {
      const px = Math.round(ecgX(hud.cineWindow.frameS, layout));
      ctx.fillRect(px - 1, ey - 2, 2, eh + 2);
      ctx.beginPath();
      ctx.moveTo(px - 5, ey - 7);
      ctx.lineTo(px + 5, ey - 7);
      ctx.lineTo(px, ey - 1);
      ctx.closePath();
      ctx.fill();
    } else {
      const headX = layout.sweep ? Math.round(ecgX(layout.headS, layout)) : W - 9;
      ctx.fillStyle = 'rgba(255, 200, 87, 0.85)';
      ctx.fillRect(headX, ey + 2, 1.5, eh - 4);
    }
  }
  ctx.lineWidth = 1.5;
  // the value chips first and every caliper over them: with the 12 px minimum of the design review a chip could cover
  // a cross of another measurement, or of its own after a zoom
  const stripBaselineY =
    hud.strip.kind === 'spectral' && hud.strip.topValue > hud.strip.bottomValue
      ? hud.strip.y +
        Math.max(
          0,
          Math.min(1, hud.strip.topValue / (hud.strip.topValue - hud.strip.bottomValue)),
        ) *
          hud.strip.height
      : undefined;
  // each measurement on the acquisition it was taken on, and nowhere else (measurementGeometryOn)
  const shown: { ms: (typeof measurements)[number]; geometry: { x: number; y: number }[] }[] = [];
  for (const ms of measurements) {
    const sameModality =
      ms.modality === modality ||
      (ms.modality === '2d' && modality === 'color') ||
      (ms.modality === 'color' && modality === '2d');
    const geometry = sameModality ? measurementGeometryOn(ms, hud) : null;
    if (geometry) shown.push({ ms, geometry });
  }
  const showEditCues =
    hud.frozen &&
    activeTool === 'none' &&
    !st.teachingPointerOn &&
    !ui.reviewMode &&
    !examClosed(st);
  const focusedId = activeHandle?.measurementId ?? null;
  const isVerticalExcursionOf = (
    ms: (typeof measurements)[number],
    geomLen: number,
  ): boolean =>
    hud.strip.kind === 'm-mode' &&
    ms.kind === 'linear' &&
    geomLen === 2 &&
    (ms.measurementId === 'tapse' ||
      ms.measurementId === 'mapse' ||
      ms.label === 'Excursión (modo M)');
  for (const { ms, geometry } of shown) {
    const dimmed = focusedId !== null && focusedId !== ms.id;
    ctx.save();
    if (dimmed) ctx.globalAlpha = 0.45;
    drawGeometry(
      ctx,
      geometry,
      ms.kind,
      '#ffc857',
      ms.kind === 'vti' ? stripBaselineY : undefined,
      ms.captureStrip ? hud.strip : undefined,
      ms.kind === 'vti',
      ms.measurementId === 'rvot-acceleration-time',
      isVerticalExcursionOf(ms, geometry.length),
      isDenseAutoContour(ms),
    );
    if (showEditCues) {
      const count = editableVertexCount(ms);
      if (count > 0) {
        for (let vi = 0; vi < count && vi < geometry.length; vi++) {
          const isHot =
            activeHandle &&
            activeHandle.measurementId === ms.id &&
            activeHandle.vertexIndex === vi;
          if (isHot) continue;
          const pt = geometry[vi]!;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 4.4, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(255, 224, 140, 0.52)';
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
      }
    }
    if (activeHandle && activeHandle.measurementId === ms.id) {
      const pt = geometry[activeHandle.vertexIndex];
      if (pt) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, activeHandle.dragging ? 8.5 : 7, 0, Math.PI * 2);
        ctx.fillStyle = activeHandle.dragging
          ? 'rgba(92, 200, 255, 0.28)'
          : 'rgba(92, 200, 255, 0.16)';
        ctx.fill();
        ctx.strokeStyle = '#5cc8ff';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    }
    ctx.restore();
  }
  const placedChips: ChipBox[] = [];
  // Reserve the bottom-left frozen quick-measure / phase bar slot so spectral/2D chips (e.g. Vmax VAo)
  // never hide underneath `.frozen-measure` or `.chamber-phase-bar` (`left: 10px; bottom: 44px`).
  if (
    hud.frozen &&
    !composingForExport &&
    !examClosed(st) &&
    st.activeTool === 'none' &&
    (modality === '2d' || modality === 'color' || modePolicy(st.mode).showViewFeedback)
  ) {
    placedChips.push(readBottomLeftOverlayBox(canvas, W, H, hud.strip.kind !== null));
  }
  const stripObstacles: ChipBox[] = [];
  const sectorObstacles: ChipBox[] = [];
  if (modality === '2d' || modality === 'color') {
    const gsGeom = computeGrayscaleBarGeometry(
      m,
      W,
      sectorH,
      displaySettings.tgcDb.some((db) => db !== 0),
      displaySettings.dynamicRangeDb,
    );
    if (gsGeom.visible) {
      sectorObstacles.push({
        left: 0,
        top: Math.max(0, gsGeom.by - 4),
        right: gsGeom.bx + gsGeom.bw + 26,
        bottom: gsGeom.by + gsGeom.bh + 18,
      });
    }
  }
  if (colorBarGeom) {
    if (colorBarGeom.horizontal) {
      sectorObstacles.push({
        left: Math.max(0, colorBarGeom.bx - 6),
        top: Math.max(0, colorBarGeom.by - 16),
        right: Math.min(W, colorBarGeom.bx + colorBarGeom.bw + 6),
        bottom: Math.min(sectorH, colorBarGeom.by + colorBarGeom.bh + 16),
      });
    } else {
      sectorObstacles.push({
        left: Math.max(0, colorBarGeom.bx - COLOR_BAR_LABEL_LEFT_PX),
        top: Math.max(0, colorBarGeom.by - 14),
        right: Math.min(W, colorBarGeom.bx + colorBarGeom.bw + 4),
        bottom: Math.min(sectorH, colorBarGeom.by + colorBarGeom.bh + 18),
      });
    }
  }
  const isMeasurementOnStrip = (
    ms: (typeof measurements)[number],
    geometry: readonly { x: number; y: number }[],
  ): boolean => {
    const last = geometry[geometry.length - 1];
    return hud.strip.kind !== null && (Boolean(ms.captureStrip) || (last !== undefined && last.y >= hud.strip.y));
  };
  for (const { ms, geometry } of shown) {
    if (isMeasurementOnStrip(ms, geometry)) continue;
    if (ms.kind === 'linear' && geometry.length === 2) {
      const a = geometry[0]!;
      const b = geometry[1]!;
      const dist = Math.hypot(b.x - a.x, b.y - a.y);
      const steps = Math.max(1, Math.min(24, Math.ceil(dist / 10)));
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const px = a.x + (b.x - a.x) * t;
        const py = a.y + (b.y - a.y) * t;
        const pad = i === 0 || i === steps ? 6 : 5;
        sectorObstacles.push({ left: px - pad, top: py - pad, right: px + pad, bottom: py + pad });
      }
    } else if ((ms.kind === 'volume' || ms.kind === 'area') && geometry.length >= 3) {
      // Sample the full endocardial perimeter (<= 24 points) + annular closing chord so chamber chips
      // (VTD Simpson, Área AI/AD, FAC VD) stay clear of both landmark crosses and contour edges.
      const n = geometry.length;
      const step = Math.max(1, Math.floor((n - 1) / 23));
      for (let i = 0; i < n; i += step) {
        const pt = geometry[i]!;
        const pad = i === 0 || i === n - 1 ? 6 : 4;
        sectorObstacles.push({ left: pt.x - pad, top: pt.y - pad, right: pt.x + pad, bottom: pt.y + pad });
      }
      const lastPt = geometry[n - 1]!;
      sectorObstacles.push({ left: lastPt.x - 6, top: lastPt.y - 6, right: lastPt.x + 6, bottom: lastPt.y + 6 });
      const apex = farthestContourVertex(geometry);
      sectorObstacles.push({ left: apex.x - 6, top: apex.y - 6, right: apex.x + 6, bottom: apex.y + 6 });
      const a = geometry[0]!;
      for (let k = 1; k <= 4; k++) {
        const t = k / 5;
        const px = a.x + (lastPt.x - a.x) * t;
        const py = a.y + (lastPt.y - a.y) * t;
        sectorObstacles.push({ left: px - 4, top: py - 4, right: px + 4, bottom: py + 4 });
      }
    } else {
      for (const pt of geometry) {
        sectorObstacles.push({ left: pt.x - 6, top: pt.y - 6, right: pt.x + 6, bottom: pt.y + 6 });
      }
    }
  }
  if (hud.strip.kind !== null) {
    // Protect the measured top-left strip parameter pill (`PW / HPRF / CW / TDI / AMM / CMM`) from chip overlap
    const headerProtectRight = stripHeaderRight > 0 ? stripHeaderRight + 4 : hud.strip.x + 230;
    stripObstacles.push({
      left: hud.strip.x,
      top: hud.strip.y,
      right: Math.min(hud.strip.x + hud.strip.width, headerProtectRight),
      bottom: hud.strip.y + 22,
    });
    for (const { ms, geometry } of shown) {
      if (ms.kind === 'vti' && stripBaselineY !== undefined && geometry.length >= 2) {
        stripObstacles.push(
          ...buildSpectralEnvelopeObstacles(
            geometry,
            stripBaselineY,
            ms.captureStrip ? hud.strip : undefined,
            5,
          ),
        );
      } else {
        for (const pt of geometry) {
          if (pt.y >= hud.strip.y) {
            stripObstacles.push({
              left: pt.x - 5,
              top: pt.y - 5,
              right: pt.x + 5,
              bottom: pt.y + 5,
            });
          }
        }
        if (isVerticalExcursionOf(ms, geometry.length)) {
          const cal = computeVerticalExcursionCaliper(
            geometry[0]!,
            geometry[1]!,
            ms.captureStrip ? hud.strip : undefined,
          );
          stripObstacles.push({
            left: cal.shaft.x - 5,
            top: Math.min(cal.shaft.y0, cal.shaft.y1) - 5,
            right: cal.shaft.x + 5,
            bottom: Math.max(cal.shaft.y0, cal.shaft.y1) + 5,
          });
        }
      }
    }
  }
  const allowChipDelete = !ui.reviewMode && !examClosed(st);
  const gradeTechnique = modePolicy(st.mode).showViewFeedback && !composingForExport;
  for (const { ms, geometry } of shown) {
    if (!composingForExport && modality === 'color' && activeHandle?.dragging &&
        activeHandle.measurementId === ms.id && geometry.length === 2) {
      const target = pisaTargetFor(ms.measurementId);
      if (target) {
        const preview = pisaPreview(target, geometry[0]!, geometry[1]!, hud, st);
        preview.anchor = geometry[activeHandle.vertexIndex]!;
        drawLivePreview(ctx, preview, hud.strip, true);
        continue; // The live value replaces the saved chip during the drag.
      }
    }
    let anchor = geometry[geometry.length - 1];
    if (ms.kind === 'vti' && geometry.length > 2 && stripBaselineY !== undefined) {
      let bestDist = -1;
      for (const q of geometry) {
        const d = Math.abs(q.y - stripBaselineY);
        if (d > bestDist) {
          bestDist = d;
          anchor = q;
        }
      }
    }
    if (anchor) {
      const dimmed = focusedId !== null && focusedId !== ms.id;
      const onStrip = isMeasurementOnStrip(ms, geometry);
      let chipOptions: ValueChipLayoutOptions | undefined;
      if (onStrip) {
        const rightLimit =
          Math.min(W, hud.strip.x + hud.strip.width) - stripRightScaleMargin(hud.strip.kind);
        const topLimit = hud.strip.y + 2;
        const bottomLimit =
          ui.showEcg && hud.ecg.length > 3
            ? ecgLayoutOf(hud, modality).y - (hud.frozen ? 11 : 4)
            : H - 2;
        const preferBelow =
          hud.strip.kind === 'spectral' && stripBaselineY !== undefined
            ? Math.abs(anchor.y - stripBaselineY) > 6
              ? anchor.y > stripBaselineY
              : geometry.length >= 2 && geometry[0]!.y < stripBaselineY - 6
            : false;
        chipOptions = {
          bounds: {
            left: hud.strip.x + 2,
            top: topLimit,
            right: Math.max(hud.strip.x + 2, rightLimit),
            bottom: Math.max(topLimit + VALUE_CHIP_HEIGHT, bottomLimit),
          },
          obstacles: stripObstacles,
          preferBelow,
        };
      } else {
        const topFloor = composingForExport ? 6 : 46;
        const topLimit = Math.max(4, Math.min(sectorH - VALUE_CHIP_HEIGHT - 4, topFloor));
        const bottomLimit =
          hud.strip.kind !== null
            ? sectorH - 4
            : ui.showEcg && hud.ecg.length > 3
              ? ecgLayoutOf(hud, modality).y - (hud.frozen ? 11 : 4)
              : sectorH - 4;
        chipOptions = {
          bounds: {
            left: 6,
            top: topLimit,
            right: Math.max(60, Math.min(W - 4, rulerClearRight)),
            bottom: Math.max(topLimit + VALUE_CHIP_HEIGHT, bottomLimit),
          },
          obstacles: sectorObstacles,
        };
      }
      const vmaxText =
        ms.kind === 'vti' && ms.derived?.vmaxMps !== undefined && ms.derived.vmaxMps > 0
          ? ms.modality === 'pw' || ms.modality === 'tdi'
            ? ` · Vmáx ${Math.round(ms.derived.vmaxMps * 100)} cm/s`
            : ` · Vmáx ${ms.derived.vmaxMps.toFixed(2)} m/s`
          : '';
      const gradText =
        ms.kind === 'vti' &&
        ms.modality === 'cw' &&
        ms.derived?.meanGradientMmHg !== undefined &&
        ms.derived.meanGradientMmHg >= 1
          ? ` · ΔPm ${Math.round(ms.derived.meanGradientMmHg)} mmHg`
          : '';
      ctx.save();
      if (dimmed) ctx.globalAlpha = 0.48;
      const chipLayout = drawValueChip(
        ctx,
        ms.measurementId === 'la-volume' && ms.derived?.areaCm2 !== undefined
          ? 'AI · ' + formatAtrialSize(ms.derived.areaCm2, ms.value)
          : ms.measurementId === 'mitral-vti' && ms.derived?.meanGradientMmHg !== undefined
            ? `ΔPm mitral ${ms.derived.meanGradientMmHg.toFixed(1)} mmHg`
            : `${chipLabel(ms)} ${measurementValueText(ms)}${vmaxText}${gradText}${velocityGradientChipText(ms)}`,
        anchor.x,
        anchor.y,
        '#ffc857',
        placedChips,
        allowChipDelete ? { hovered: hoveredDeleteId === ms.id } : undefined,
        chipTechniqueDot(ms, gradeTechnique),
        chipOptions,
      );
      if (allowChipDelete && chipLayout.close && outDeleteTargets) {
        outDeleteTargets.push({
          measurementId: ms.id,
          left: chipLayout.close.left,
          top: chipLayout.close.top,
          right: chipLayout.close.right,
          bottom: chipLayout.close.bottom,
          chipLeft: chipLayout.chip.left,
          chipTop: chipLayout.chip.top,
          chipRight: chipLayout.chip.right,
          chipBottom: chipLayout.chip.bottom,
        });
      }
      ctx.restore();
    }
  }
  if (pending.length) {
    const pendingOnStrip =
      hud.strip.kind !== null &&
      (activeTool === 'vti' ||
        activeTool === 'auto-vti' ||
        activeTool === 'slope' ||
        activeTool === 'time' ||
        activeTool === 'tapse' ||
        (activeTool === 'caliper' && hud.strip.kind === 'm-mode' && pending[0]!.y >= hud.strip.y));
    drawGeometry(
      ctx,
      pending,
      activeTool === 'caliper' || activeTool === 'tapse'
        ? 'linear'
        : activeTool === 'vti' || activeTool === 'simpson' || activeTool === 'area'
          ? 'vti'
          : 'time',
      '#5cc8ff',
      activeTool === 'vti' ? stripBaselineY : undefined,
      pendingOnStrip ? hud.strip : undefined,
      false,
    );
  }
  if (livePreview) drawLivePreview(ctx, livePreview, hud.strip);
  if (hud.frozen && (st.teachingArrows.length > 0 || arrowDraft)) {
    for (const arrow of st.teachingArrows) {
      let x0 = arrow.x0;
      let y0 = arrow.y0;
      let x1 = arrow.x1;
      let y1 = arrow.y1;
      if (!arrow.onStrip && arrow.captureSector) {
        const reproj = reprojectGeometry(
          [
            { x: x0, y: y0 },
            { x: x1, y: y1 },
          ],
          arrow.captureSector,
          m,
        );
        if (reproj.length === 2) {
          x0 = reproj[0]!.x;
          y0 = reproj[0]!.y;
          x1 = reproj[1]!.x;
          y1 = reproj[1]!.y;
        }
      }
      drawTeachingArrow(ctx, x0, y0, x1, y1, false);
    }
    if (arrowDraft && Math.hypot(arrowDraft.x1 - arrowDraft.x0, arrowDraft.y1 - arrowDraft.y0) >= 6) {
      drawTeachingArrow(ctx, arrowDraft.x0, arrowDraft.y0, arrowDraft.x1, arrowDraft.y1, true);
    }
  }
  ctx.lineWidth = 1;
  // review markers (decision 134): numbered, with the structure the model holds under each one.
  if (ui.reviewMode) {
    const tagY = (modality === '2d' || modality === 'color' ? sectorH : H) - 50;
    ctx.fillStyle = '#ff6ad5';
    ctx.fillText(
      st.reviewLinkParentId
        ? `REVISIÓN · punto secundario de ${reviewMarkers.find((x) => x.id === st.reviewLinkParentId)?.n ?? '?'} · Esc termina`
        : 'REVISIÓN',
      12,
      tagY,
    );
  }
  if (ui.reviewMode || reviewMarkers.length) {
    const sel = reviewMarkers.find((x) => x.id === st.reviewSelectedId);
    if (
      sel &&
      sel.space === 'image' &&
      !sel.lasso &&
      !sel.strip &&
      sel.rCm !== null &&
      sel.thetaRad !== null
    )
      drawPickedRegion(ctx, hud, sel);
    for (const mk of reviewMarkers) {
      if (!mk.lasso || mk.lasso.length < 3) continue;
      const on = mk.id === st.reviewSelectedId;
      ctx.beginPath();
      mk.lasso.forEach((q, i) => {
        const px = polarToPixel(m, q.rCm, q.thetaRad);
        if (i === 0) ctx.moveTo(px.x, px.y);
        else ctx.lineTo(px.x, px.y);
      });
      ctx.closePath();
      ctx.fillStyle = on ? 'rgba(255,106,213,0.18)' : 'rgba(255,106,213,0.08)';
      ctx.fill();
      ctx.strokeStyle = on ? '#ff6ad5' : 'rgba(255,106,213,0.7)';
      ctx.lineWidth = on ? 2 : 1.2;
      ctx.stroke();
    }
    if (lassoDraft.length > 1) {
      ctx.beginPath();
      lassoDraft.forEach((q, i) => (i === 0 ? ctx.moveTo(q.x, q.y) : ctx.lineTo(q.x, q.y)));
      ctx.strokeStyle = '#ff6ad5';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.lineWidth = 1;
  }
  // links from each secondary point to its primary (decision 136), under the rings
  for (const mk of reviewMarkers) {
    if (mk.space !== 'image' || !mk.parentId) continue;
    const parent = reviewMarkers.find((x) => x.id === mk.parentId);
    if (!parent || parent.space !== 'image') continue;
    const a = markerScreenPosition(parent, m);
    const b = markerScreenPosition(mk, m);
    ctx.strokeStyle = 'rgba(255,106,213,0.8)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const mk of reviewMarkers) {
    if (mk.space !== 'image') continue;
    const q = markerScreenPosition(mk, m);
    const selected = mk.id === st.reviewSelectedId;
    const radius = mk.parentId ? 7 : 9;
    if (selected) {
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(q.x, q.y, 14, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ff6ad5';
    ctx.fillStyle = 'rgba(20,20,28,0.75)';
    ctx.beginPath();
    ctx.arc(q.x, q.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#ff6ad5';
    ctx.font = `bold ${mk.parentId ? 9 : 11}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText(markerLabel(mk, reviewMarkers), q.x, q.y + 0.5);
    ctx.textAlign = 'left';
    ctx.font = canvasFont(11);
    if (!mk.strip) {
      const note = mk.note.trim();
      const label =
        (mk.lasso ? 'lazo · ' : '') +
        structureLabel(mk.point ? mk.point.structure : mk.structure) +
        (note ? ` — ${note.length > 28 ? `${note.slice(0, 27)}…` : note}` : '');
      const w = ctx.measureText(label).width + 8;
      ctx.fillStyle = 'rgba(20,20,28,0.75)';
      ctx.fillRect(q.x + 12, q.y - 8, w, 16);
      ctx.fillStyle = '#ff6ad5';
      ctx.fillText(label, q.x + 16, q.y);
    }
    ctx.lineWidth = 1;
  }
  const remaining = probePill ? probePill.expires - performance.now() : 0;
  probePillVisible = !composingForExport && !hud.frozen && remaining > 0;
  if (probePillVisible && probePill) {
    ctx.save();
    ctx.globalAlpha = Math.min(1, remaining / 120);
    const bottom = (ui.showEcg ? Math.min(sectorH, ecgLayoutOf(hud, modality).y) : sectorH) - 8;
    drawTransientPill(ctx, probePill.text, W / 2, bottom - 10, 'center', W, 4, bottom);
    ctx.restore();
  }
}

function drawSectorFrameBevel(
  ctx: CanvasRenderingContext2D,
  m: SimOutput['sector'],
  W: number,
  sectorH: number,
): void {
  const half = m.sectorRad / 2;
  const rMax = m.depthCm * m.pxPerCm;
  if (rMax < 24) return;
  const startAngle = Math.PI / 2 - half;
  const endAngle = Math.PI / 2 + half;
  const rCap = Math.min(rMax * 0.06, Math.max(4, 0.34 * m.pxPerCm));
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, W, sectorH);
  ctx.clip();

  // 1) Pure-black outer feather stroke along the radial edges and far arc removes stair-step
  // aliasing from integer scan-converted sector boundaries.
  ctx.beginPath();
  ctx.moveTo(m.apexX, m.apexY);
  ctx.arc(m.apexX, m.apexY, rMax, startAngle, endAngle);
  ctx.closePath();
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.88)';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // 2) Ultra-delicate clinical hairline perimeter so the sector geometry reads crisply in dark rooms.
  ctx.strokeStyle = 'rgba(156, 186, 222, 0.14)';
  ctx.lineWidth = 0.85;
  ctx.stroke();

  // 3) Curved phased-array transducer footprint cap masking the singular apex point cleanly.
  if (m.apexY >= -rCap) {
    ctx.beginPath();
    ctx.moveTo(m.apexX, m.apexY);
    ctx.arc(m.apexX, m.apexY, rCap, startAngle - 0.04, endAngle + 0.04);
    ctx.closePath();
    ctx.fillStyle = '#000000';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(m.apexX, m.apexY, rCap, startAngle, endAngle);
    ctx.strokeStyle = 'rgba(160, 194, 232, 0.32)';
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }
  ctx.restore();
}

function drawArc(
  ctx: CanvasRenderingContext2D,
  m: SimOutput['sector'],
  rCm: number,
  t0: number,
  t1: number,
): void {
  ctx.beginPath();
  const n = 24;
  for (let i = 0; i <= n; i++) {
    const th = t0 + ((t1 - t0) * i) / n;
    const p = polarToPixel(m, rCm, th);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.stroke();
}

function drawArcBox(
  ctx: CanvasRenderingContext2D,
  m: SimOutput['sector'],
  t0: number,
  t1: number,
  r0: number,
  r1: number,
  color: string,
  showHandles = false,
  hover: ColorBoxHandleId | 'move' | null = null,
): void {
  ctx.strokeStyle = color;
  ctx.lineWidth = hover === 'move' ? 1.5 : 1.1;
  ctx.beginPath();
  const n = 16;
  for (let i = 0; i <= n; i++) {
    const p = polarToPixel(m, r0, t0 + ((t1 - t0) * i) / n);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  for (let i = n; i >= 0; i--) {
    const p = polarToPixel(m, r1, t0 + ((t1 - t0) * i) / n);
    ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.stroke();
  if (showHandles) {
    const corners = colorBoxCornerPixels(m, { t0, t1, r0, r1 });
    for (const c of corners) {
      const active = hover === c.id;
      if (active) {
        ctx.beginPath();
        ctx.arc(c.x, c.y, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(102, 224, 160, 0.24)';
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(c.x, c.y, active ? 4.4 : 2.1, 0, Math.PI * 2);
      ctx.fillStyle = active ? '#ffffff' : 'rgba(10, 18, 26, 0.85)';
      ctx.fill();
      ctx.strokeStyle = active ? '#57f2a6' : 'rgba(110, 224, 170, 0.78)';
      ctx.lineWidth = active ? 1.8 : 1.1;
      ctx.stroke();
    }
  }
  ctx.lineWidth = 1;
}

/** High-contrast ephemeral teaching pointer arrow with dark halo for live classroom projection. */
function drawTeachingArrow(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  draft: boolean,
): void {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 4) return;
  const ang = Math.atan2(dy, dx);
  const headLen = Math.min(14, Math.max(9, len * 0.26));
  const spread = 0.44;
  const shaftEndX = x1 - Math.cos(ang) * (headLen * 0.72);
  const shaftEndY = y1 - Math.sin(ang) * (headLen * 0.72);
  const leftX = x1 - Math.cos(ang - spread) * headLen;
  const leftY = y1 - Math.sin(ang - spread) * headLen;
  const rightX = x1 - Math.cos(ang + spread) * headLen;
  const rightY = y1 - Math.sin(ang + spread) * headLen;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  // Dark halo so the arrow reads crisply over both calcified valves and dark blood pools
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.82)';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(shaftEndX, shaftEndY);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(leftX, leftY);
  ctx.lineTo(rightX, rightY);
  ctx.closePath();
  ctx.stroke();

  const fg = draft ? '#7dd3fc' : '#38bdf8';
  ctx.strokeStyle = fg;
  ctx.fillStyle = fg;
  ctx.lineWidth = 2.4;
  if (draft) ctx.setLineDash([5, 3]);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(shaftEndX, shaftEndY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(leftX, leftY);
  ctx.lineTo(rightX, rightY);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/**
 * Whether the points of a measurement are joined by a line: a caliper, an interval, a trace, a contour, and the two-point
 * slope of the colour M-mode Vp (a velocity). A spectral peak has one point and stands alone.
 */
export function geometryJoined(kind: string, points: number): boolean {
  return (
    points >= 2 &&
    (kind === 'linear' || kind === 'time' || kind === 'velocity' || kind === 'vti' || kind === 'volume' || kind === 'area')
  );
}

const overlayCtxCache = new WeakMap<HTMLCanvasElement, CanvasRenderingContext2D>();

interface BottomLeftBoxCache {
  dirty: boolean;
  W: number;
  H: number;
  isStrip: boolean;
  box: ChipBox | null;
  observedEl: Element | null;
  ro: ResizeObserver;
  mo: MutationObserver;
}

const bottomLeftBoxCache = new WeakMap<Element, BottomLeftBoxCache>();

/** Disconnect and purge cached ResizeObserver/MutationObserver entries for a display container on unmount. */
export function disposeBottomLeftOverlayCache(host: Element | null): void {
  if (!host) return;
  const entry = bottomLeftBoxCache.get(host);
  if (!entry) return;
  entry.ro.disconnect();
  entry.mo.disconnect();
  entry.observedEl = null;
  bottomLeftBoxCache.delete(host);
}

/**
 * Measure the mounted bottom-left frozen overlay bar (`.frozen-measure` or `.chamber-phase-bar`) relative
 * to the display canvas so measurement chips reserve its exact live width and wrapped height, falling back
 * cleanly to conservative strip/2D footprints when no DOM host is attached.
 * In real browser DOMs, the rect is cached and invalidated via ResizeObserver + MutationObserver to avoid
 * synchronous layout/reflow during 60 Hz frozen scrubs and caliper drags.
 */
function readBottomLeftOverlayBox(
  canvas: HTMLCanvasElement,
  W: number,
  H: number,
  isStrip: boolean,
): ChipBox {
  const host = canvas.parentElement;
  const fallback: ChipBox = {
    left: 6,
    top: Math.max(0, H - (isStrip ? 78 : 82)),
    right: Math.max(6, Math.min(W - 160, isStrip ? 285 : 380)),
    bottom: H,
  };
  if (!host || typeof host.querySelector !== 'function' || typeof canvas.getBoundingClientRect !== 'function') {
    return fallback;
  }

  const canObserve =
    typeof Element !== 'undefined' &&
    host instanceof Element &&
    typeof ResizeObserver !== 'undefined' &&
    typeof MutationObserver !== 'undefined';

  if (canObserve) {
    let entry = bottomLeftBoxCache.get(host);
    if (!entry) {
      const invalidateAndRepaint = () => {
        created.dirty = true;
        if (!composingForExport && host.classList.contains('frozen')) {
          requestOverlayRedraw();
        }
      };
      const created: BottomLeftBoxCache = {
        dirty: true,
        W: -1,
        H: -1,
        isStrip,
        box: null,
        observedEl: null,
        ro: new ResizeObserver(invalidateAndRepaint),
        mo: new MutationObserver(invalidateAndRepaint),
      };
      created.ro.observe(host);
      created.mo.observe(host, { childList: true, subtree: false });
      bottomLeftBoxCache.set(host, created);
      entry = created;
    }
    if (!entry.dirty && entry.W === W && entry.H === H && entry.isStrip === isStrip) {
      return entry.box ?? fallback;
    }
    const el = host.querySelector('.frozen-measure, .chamber-phase-bar');
    if (el !== entry.observedEl) {
      if (entry.observedEl) entry.ro.unobserve(entry.observedEl);
      if (el) entry.ro.observe(el);
      entry.observedEl = el;
    }
    let measured: ChipBox | null = null;
    if (el && typeof el.getBoundingClientRect === 'function') {
      const er = el.getBoundingClientRect();
      const cr = canvas.getBoundingClientRect();
      if (er.width > 0 && er.height > 0 && cr.width > 0 && cr.height > 0) {
        measured = {
          left: Math.max(0, er.left - cr.left - 4),
          top: Math.max(0, er.top - cr.top - 4),
          right: Math.min(W, er.right - cr.left + 4),
          bottom: H,
        };
      }
    }
    entry.dirty = false;
    entry.W = W;
    entry.H = H;
    entry.isStrip = isStrip;
    entry.box = measured;
    return measured ?? fallback;
  }

  const el = host.querySelector('.frozen-measure, .chamber-phase-bar');
  if (el && typeof el.getBoundingClientRect === 'function') {
    const er = el.getBoundingClientRect();
    const cr = canvas.getBoundingClientRect();
    if (er.width > 0 && er.height > 0 && cr.width > 0 && cr.height > 0) {
      return {
        left: Math.max(0, er.left - cr.left - 4),
        top: Math.max(0, er.top - cr.top - 4),
        right: Math.min(W, er.right - cr.left + 4),
        bottom: H,
      };
    }
  }
  return fallback;
}

/**
 * Find the anatomical apex/roof vertex of an open endocardial contour: the interior point with
 * maximum perpendicular distance from the annular closing chord `pts[0] → pts[last]`, or maximum
 * Euclidean distance from `pts[0]` when the chord is degenerate / closed.
 */
export function farthestContourVertex(pts: readonly { x: number; y: number }[]): { x: number; y: number } {
  const n = pts.length;
  if (n === 0) return { x: 0, y: 0 };
  if (n <= 2) return pts[0]!;
  const a = pts[0]!;
  const b = pts[n - 1]!;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const chordSq = dx * dx + dy * dy;
  let bestIdx = Math.floor(n / 2);
  if (chordSq < 1e-6) {
    let bestDistSq = 0;
    for (let i = 1; i < n - 1; i++) {
      const p = pts[i]!;
      const dSq = (p.x - a.x) * (p.x - a.x) + (p.y - a.y) * (p.y - a.y);
      if (dSq > bestDistSq) {
        bestDistSq = dSq;
        bestIdx = i;
      }
    }
    return pts[bestIdx]!;
  }
  let bestArea = 0;
  for (let i = 1; i < n - 1; i++) {
    const p = pts[i]!;
    const area = Math.abs(dx * (p.y - a.y) - dy * (p.x - a.x));
    if (area > bestArea) {
      bestArea = area;
      bestIdx = i;
    }
  }
  return pts[bestIdx]!;
}

/**
 * Align the spectral zero-velocity baseline to an exact HiDPI device-pixel center so the vector
 * hairline stays razor-sharp at 1×/2×/3× DPR without coarse 1 CSS px snapping on fractional shifts.
 */
export function alignSpectralBaselineY(
  zeroY: number,
  stripY: number,
  stripH: number,
  dpr: number,
): { y: number; lineWidth: number } {
  const safeDpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const devicePx = safeDpr >= 2.5 ? 2 : 1;
  const lineWidth = devicePx / safeDpr;
  const rawY =
    devicePx % 2 === 1
      ? (Math.floor(zeroY * safeDpr) + 0.5) / safeDpr
      : Math.round(zeroY * safeDpr) / safeDpr;
  const halfW = lineWidth * 0.5;
  const minY = stripY + halfW;
  const maxY = Math.max(minY, stripY + stripH - halfW);
  return { y: Math.max(minY, Math.min(maxY, rawY)), lineWidth };
}

export interface CubicSplineSegment {
  cp1: { x: number; y: number };
  cp2: { x: number; y: number };
  end: { x: number; y: number };
}

/**
 * Compute C¹ Fritsch–Carlson monotone cubic Hermite (PCHIP) Bézier segments for an x-monotonic
 * spectral VTI envelope segment. Zero-slope clamping at local extrema and the Fritsch–Carlson circle
 * bound guarantee every Bézier control point (and therefore the entire cubic curve) stays strictly
 * inside `[min(y_i, y_{i+1}), max(y_i, y_{i+1})]` without overshooting envelope peaks or crossing
 * `baselineY`. Returns `null` if fewer than 3 points or not strictly monotonic in `x`.
 */
export function computeMonotoneVtiSpline(
  pts: readonly { x: number; y: number }[],
  baselineY?: number,
): CubicSplineSegment[] | null {
  const n = pts.length;
  if (n < 3) return null;
  for (let i = 0; i < n; i++) {
    const p = pts[i]!;
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
  }
  const firstDx = pts[1]!.x - pts[0]!.x;
  if (!(Math.abs(firstDx) > 1e-6)) return null;
  const dir = firstDx > 0 ? 1 : -1;

  const h = new Float64Array(n - 1);
  const d = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const dx = pts[i + 1]!.x - pts[i]!.x;
    if (!(dx * dir > 1e-6)) return null;
    h[i] = dx;
    d[i] = (pts[i + 1]!.y - pts[i]!.y) / dx;
  }

  const m = new Float64Array(n);
  // Interior knots: weighted harmonic mean (Brodlie / PCHIP), clamped to 0 at local extrema/plateaus
  for (let i = 1; i < n - 1; i++) {
    const dPrev = d[i - 1]!;
    const dCurr = d[i]!;
    if (dPrev * dCurr <= 0) {
      m[i] = 0;
    } else {
      const hPrev = Math.abs(h[i - 1]!);
      const hCurr = Math.abs(h[i]!);
      const w1 = 2 * hCurr + hPrev;
      const w2 = hCurr + 2 * hPrev;
      m[i] = (w1 + w2) / (w1 / dPrev + w2 / dCurr);
    }
  }
  // One-sided shape-preserving endpoint tangents
  const h0 = Math.abs(h[0]!);
  const h1 = Math.abs(h[1]!);
  let m0 = ((2 * h0 + h1) * d[0]! - h0 * d[1]!) / (h0 + h1);
  if (m0 * d[0]! <= 0) m0 = 0;
  else if (Math.abs(m0) > 3 * Math.abs(d[0]!)) m0 = 3 * d[0]!;
  m[0] = m0;

  const hLast = Math.abs(h[n - 2]!);
  const hPrevLast = Math.abs(h[n - 3]!);
  let mLast = ((2 * hLast + hPrevLast) * d[n - 2]! - hLast * d[n - 3]!) / (hLast + hPrevLast);
  if (mLast * d[n - 2]! <= 0) mLast = 0;
  else if (Math.abs(mLast) > 3 * Math.abs(d[n - 2]!)) mLast = 3 * d[n - 2]!;
  m[n - 1] = mLast;

  // Fritsch–Carlson circle condition guarantees strict monotonicity on every sub-interval
  for (let i = 0; i < n - 1; i++) {
    const di = d[i]!;
    if (di === 0) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const alpha = m[i]! / di;
      const beta = m[i + 1]! / di;
      const r2 = alpha * alpha + beta * beta;
      if (r2 > 9) {
        const tau = 3 / Math.sqrt(r2);
        m[i] = tau * alpha * di;
        m[i + 1] = tau * beta * di;
      }
    }
  }

  const out: CubicSplineSegment[] = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[i]!;
    const p1 = pts[i + 1]!;
    const hi = h[i]!;
    const yLo = Math.min(p0.y, p1.y);
    const yHi = Math.max(p0.y, p1.y);
    let cp1y = Math.max(yLo, Math.min(yHi, p0.y + (m[i]! * hi) / 3));
    let cp2y = Math.max(yLo, Math.min(yHi, p1.y - (m[i + 1]! * hi) / 3));
    if (baselineY !== undefined && Number.isFinite(baselineY)) {
      if (p0.y <= baselineY && p1.y <= baselineY) {
        cp1y = Math.min(baselineY, cp1y);
        cp2y = Math.min(baselineY, cp2y);
      } else if (p0.y >= baselineY && p1.y >= baselineY) {
        cp1y = Math.max(baselineY, cp1y);
        cp2y = Math.max(baselineY, cp2y);
      }
    }
    out[i] = {
      cp1: { x: p0.x + hi / 3, y: cp1y },
      cp2: { x: p1.x - hi / 3, y: cp2y },
      end: p1,
    };
  }
  return out;
}

function traceVtiSegmentCurve(
  ctx: CanvasRenderingContext2D,
  seg: readonly { x: number; y: number }[],
  smooth: boolean,
  baselineY?: number,
): void {
  if (seg.length < 2) return;
  const spline = smooth ? computeMonotoneVtiSpline(seg, baselineY) : null;
  if (spline && typeof ctx.bezierCurveTo === 'function') {
    for (const s of spline) {
      ctx.bezierCurveTo(s.cp1.x, s.cp1.y, s.cp2.x, s.cp2.y, s.end.x, s.end.y);
    }
    return;
  }
  for (let i = 1; i < seg.length; i++) ctx.lineTo(seg[i]!.x, seg[i]!.y);
}

function drawGeometry(
  ctx: CanvasRenderingContext2D,
  pts: { x: number; y: number }[],
  kind: string,
  color: string,
  baselineY?: number,
  strip?: StripSweep,
  chronological = kind === 'vti',
  timeBracket = false,
  verticalExcursion = false,
  denseContourOverride?: boolean,
): void {
  if (!pts.length) return;
  const denseVti = kind === 'vti' && pts.length > 24;
  const isContour = kind === 'volume' || kind === 'area';
  const denseVolume =
    isContour && (denseContourOverride !== undefined ? denseContourOverride : pts.length > 20);
  let drawPts: readonly { x: number; y: number }[] = pts;
  let caliperPts: readonly { x: number; y: number }[] = pts;
  if (denseVti) {
    drawPts = trimDenseVtiPoints(pts, baselineY);
    caliperPts = [drawPts[0]!, drawPts[drawPts.length - 1]!];
  } else if (denseVolume) {
    // Auto-traced endocardial contours highlight only the 3 anatomical landmarks (2 annular hinges + true roof/apex).
    caliperPts = [pts[0]!, farthestContourVertex(pts), pts[pts.length - 1]!];
  }
  const smoothVti = kind === 'vti' && drawPts.length >= 4;
  const isVerticalExcursion = verticalExcursion && drawPts.length === 2;
  const isTimeBracket = !isVerticalExcursion && timeBracket && drawPts.length === 2;
  // Clinical AT time-interval caliper: expand [onset, peak] to a 3-point L-bracket BEFORE wrap
  // splitting so wrapped beats split cleanly across right → left at peak velocity without flybacks.
  const polyPts = isTimeBracket
    ? [drawPts[0]!, { x: drawPts[0]!.x, y: drawPts[1]!.y }, drawPts[1]!]
    : drawPts;
  const segments = strip
    ? splitWrappedStripSegments(polyPts, strip, chronological || isTimeBracket)
    : [polyPts];
  // Dense auto-traced spectral envelopes draw a sleek C¹ monotone cubic spline + translucent area
  // fill to the zero baseline, placing caliper crosses only at the active flow boundaries.
  if (kind === 'vti' && drawPts.length >= 2 && baselineY !== undefined) {
    ctx.fillStyle = color === '#ffc857' ? 'rgba(255, 200, 87, 0.14)' : 'rgba(92, 200, 255, 0.14)';
    for (const seg of segments) {
      if (seg.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(seg[0]!.x, baselineY);
      ctx.lineTo(seg[0]!.x, seg[0]!.y);
      traceVtiSegmentCurve(ctx, seg, smoothVti, baselineY);
      ctx.lineTo(seg[seg.length - 1]!.x, baselineY);
      ctx.closePath();
      ctx.fill();
    }
  } else if (denseVolume && drawPts.length >= 5) {
    ctx.beginPath();
    ctx.moveTo(drawPts[0]!.x, drawPts[0]!.y);
    for (const p of drawPts.slice(1)) ctx.lineTo(p.x, p.y);
    ctx.closePath();
    ctx.fillStyle = color === '#ffc857' ? 'rgba(255, 200, 87, 0.11)' : 'rgba(92, 200, 255, 0.12)';
    ctx.fill();
  }
  // calipers as on a scanner (decision 200): a cross at each point and a line between them, both over a dark
  // halo so they read on bright tissue as well as in the cavity
  const crosses = () => {
    ctx.beginPath();
    for (const p of caliperPts) {
      ctx.moveTo(p.x - 4.5, p.y);
      ctx.lineTo(p.x + 4.5, p.y);
      ctx.moveTo(p.x, p.y - 4.5);
      ctx.lineTo(p.x, p.y + 4.5);
    }
    ctx.stroke();
  };
  const cap = ctx.lineCap;
  const join = ctx.lineJoin;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Clinical vertical excursion caliper (TAPSE / MAPSE): editable endpoint crosses at (p0, p1),
  // subtle dashed horizontal level guides to a crisp solid vertical excursion shaft with end ticks/arrows.
  if (isVerticalExcursion) {
    const cal = computeVerticalExcursionCaliper(drawPts[0]!, drawPts[1]!, strip);
    const strokeGuides = () => {
      if (!cal.guides.length) return;
      ctx.beginPath();
      for (const seg of cal.guides) {
        if (seg.length < 2) continue;
        ctx.moveTo(seg[0]!.x, seg[0]!.y);
        for (let i = 1; i < seg.length; i++) ctx.lineTo(seg[i]!.x, seg[i]!.y);
      }
      ctx.stroke();
    };
    const strokeVerticalShaft = () => {
      const { x: sx, y0, y1 } = cal.shaft;
      ctx.beginPath();
      ctx.moveTo(sx, y0);
      ctx.lineTo(sx, y1);
      for (const tick of cal.caps) {
        ctx.moveTo(tick.x0, tick.y);
        ctx.lineTo(tick.x1, tick.y);
      }
      if (Math.abs(y1 - y0) >= 14) {
        const yTop = Math.min(y0, y1);
        const yBot = Math.max(y0, y1);
        ctx.moveTo(sx - 3, yTop + 4.5);
        ctx.lineTo(sx, yTop);
        ctx.lineTo(sx + 3, yTop + 4.5);
        ctx.moveTo(sx - 3, yBot - 4.5);
        ctx.lineTo(sx, yBot);
        ctx.lineTo(sx + 3, yBot - 4.5);
      }
      ctx.stroke();
    };
    // Subtle horizontal level guides (halo + muted dashed stroke)
    if (cal.guides.length) {
      const prevAlpha = ctx.globalAlpha;
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
      ctx.lineWidth = 2.4;
      strokeGuides();
      ctx.globalAlpha = prevAlpha * 0.72;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.1;
      strokeGuides();
      ctx.globalAlpha = prevAlpha;
      ctx.setLineDash([]);
    }
    // Crisp solid vertical excursion shaft + end caps/arrows + editable endpoint crosses
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
    ctx.lineWidth = 3.5;
    crosses();
    ctx.lineWidth = 3.2;
    strokeVerticalShaft();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    crosses();
    ctx.lineWidth = 1.6;
    strokeVerticalShaft();
    ctx.lineCap = cap;
    ctx.lineJoin = join;
    return;
  }

  const joined = geometryJoined(kind, drawPts.length);
  const line = () => {
    ctx.beginPath();
    for (const seg of segments) {
      if (seg.length < 2) continue;
      ctx.moveTo(seg[0]!.x, seg[0]!.y);
      traceVtiSegmentCurve(ctx, seg, smoothVti, baselineY);
    }
    if (isContour && !denseVolume) ctx.closePath();
    ctx.stroke();
  };
  const annularBase = () => {
    if (!denseVolume || drawPts.length < 3) return;
    ctx.beginPath();
    ctx.moveTo(drawPts[drawPts.length - 1]!.x, drawPts[drawPts.length - 1]!.y);
    ctx.lineTo(drawPts[0]!.x, drawPts[0]!.y);
    ctx.stroke();
  };
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
  ctx.lineWidth = denseVti || denseVolume ? 3.2 : 3.5;
  crosses();
  if (joined) line();
  if (denseVolume) annularBase();
  ctx.strokeStyle = color;
  ctx.lineWidth = denseVti || denseVolume ? 1.8 : 1.5;
  crosses();
  if (joined) {
    if (!denseVti && !denseVolume) ctx.setLineDash([5, 4]);
    line();
    ctx.setLineDash([]);
  }
  if (denseVolume) {
    ctx.setLineDash([4, 4]);
    annularBase();
    ctx.setLineDash([]);
  }
  ctx.lineCap = cap;
  ctx.lineJoin = join;
}

/** A measurement's value beside its last point: a small dark chip with the figure in the mono face (decision 200). */
function drawValueChip(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  color: string,
  placed?: ChipBox[],
  closeBtn?: { hovered: boolean },
  dotColor?: string | null,
  options?: ValueChipLayoutOptions,
): { chip: ChipBox; close: ChipBox | null } {
  const font = ctx.font;
  ctx.font = canvasFont(10.5, 'mono');
  const dotW = dotColor ? CHIP_DOT_SPACE : 0;
  const textW = ctx.measureText(text).width + dotW;
  const dpr = window.devicePixelRatio || 1;
  const canvasW = ctx.canvas.width / dpr;
  const canvasH = ctx.canvas.height / dpr;
  const closable = Boolean(closeBtn);
  const layout = computeValueChipLayout(textW, x, y, canvasW, canvasH, closable, placed, options);
  const { chip, close } = layout;
  const w = chip.right - chip.left;
  const h = chip.bottom - chip.top;
  if (placed) placed.push(chip);

  ctx.fillStyle = 'rgba(8, 11, 16, 0.84)';
  ctx.strokeStyle = closeBtn?.hovered ? 'rgba(248, 113, 113, 0.58)' : 'rgba(255, 255, 255, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(chip.left, chip.top, w, h, 5);
  ctx.fill();
  ctx.stroke();

  if (dotColor) {
    ctx.fillStyle = dotColor;
    ctx.beginPath();
    ctx.arc(chip.left + 6 + CHIP_DOT_RADIUS, chip.top + h / 2, CHIP_DOT_RADIUS, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, chip.left + 6 + dotW, chip.top + h / 2 + 0.5);

  if (close) {
    if (closeBtn?.hovered) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.3)';
      ctx.beginPath();
      ctx.roundRect(close.left + 0.5, close.top + 0.5, close.right - close.left - 1, h - 1, [0, 4.5, 4.5, 0]);
      ctx.fill();
    }
    // Subtle divider between measurement value and × button
    ctx.strokeStyle = closeBtn?.hovered ? 'rgba(248, 113, 113, 0.45)' : 'rgba(255, 255, 255, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(close.left + 0.5, close.top + 3.5);
    ctx.lineTo(close.left + 0.5, close.bottom - 3.5);
    ctx.stroke();

    // Crisp vector × glyph centered in the close zone
    const cx = (close.left + close.right) / 2;
    const cy = (close.top + close.bottom) / 2;
    const r = 3.1;
    ctx.strokeStyle = closeBtn?.hovered ? '#fecaca' : 'rgba(226, 232, 240, 0.78)';
    ctx.lineWidth = closeBtn?.hovered ? 1.6 : 1.3;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx - r, cy - r);
    ctx.lineTo(cx + r, cy + r);
    ctx.moveTo(cx + r, cy - r);
    ctx.lineTo(cx - r, cy + r);
    ctx.stroke();
  }

  ctx.font = font;
  return layout;
}

export interface FlowAngleBadgeState {
  angleDeg: number;
  quality: DopplerAngleQuality;
}

/**
 * Resolve the live spectral beam–flow angle badge (rounded angle + clinical quality), or null when
 * hidden or unavailable. When a compatible protocol measurement is armed, CW/TDI show that spec's
 * phase-specific angle and threshold (`maxAngleDeg`); otherwise falls back to whole-beat `flowAngleDeg`.
 */
export function resolveFlowAngleBadge(
  st: Pick<SimStore, 'mode' | 'ui' | 'activeMeasurementId'>,
  modality: ImagingModality,
  gate: Pick<GateInfo, 'flowPresent' | 'flowAngleDeg' | 'phaseAngleDeg'> | null | undefined,
): FlowAngleBadgeState | null {
  if (!flowAngleBadgeOn(st) || !isSpectralModality(modality) || !gate) return null;
  const armed = specFor(st.activeMeasurementId);
  const matchingSpec = armed && armed.modalities.includes(modality) ? armed : undefined;
  const phaseAngle = phaseFlowAngleDeg(matchingSpec, modality, gate);
  const rawAngle =
    phaseAngle !== null
      ? phaseAngle
      : gate.flowPresent && gate.flowAngleDeg !== null && Number.isFinite(gate.flowAngleDeg)
        ? gate.flowAngleDeg
        : null;
  if (rawAngle === null) return null;
  return {
    angleDeg: Math.round(rawAngle),
    quality: classifyDopplerAngle(rawAngle, matchingSpec?.maxAngleDeg),
  };
}

/** Compact color-coded beam–flow angle badge (θ XX°) beside the PW/TDI gate or CW cursor ray. */
function drawAngleBadge(
  ctx: CanvasRenderingContext2D,
  angleDeg: number,
  quality: 'ok' | 'warn' | 'invalid',
  anchorX: number,
  anchorY: number,
  W: number,
  apexY: number,
  sectorH: number,
  apexX: number,
  rulerClearRight: number,
): void {
  const font = ctx.font;
  const textAlign = ctx.textAlign;
  const text = `θ ${angleDeg}°`;
  ctx.font = canvasFont(10.5, 'mono');
  const textW = ctx.measureText(text).width;
  const padX = 6;
  const w = Math.ceil(textW + padX * 2);
  const h = 17;
  // Place outward away from the sector centerline (invariant under invertLR) so the badge avoids
  // crossing central valve leaflets, flipping cleanly if it would touch the left edge or real depth ruler.
  const rightLimit = Math.max(w + 6, Math.min(W - 6, rulerClearRight));
  const preferLeft = anchorX < apexX - 2;
  const fitsLeft = anchorX - 12 - w >= 6;
  const fitsRight = anchorX + 12 + w <= rightLimit;
  const placeLeft = preferLeft ? fitsLeft : !fitsRight && fitsLeft;
  const rawLeft = placeLeft ? anchorX - 12 - w : anchorX + 12;
  const left = Math.max(6, Math.min(rightLimit - w, rawLeft));
  const top = Math.max(apexY + 8, Math.min(sectorH - h - 6, Math.round(anchorY - h / 2)));
  const fg = quality === 'ok' ? '#57d38c' : quality === 'warn' ? '#fbbf24' : '#f87171';
  const border =
    quality === 'ok'
      ? 'rgba(87, 211, 140, 0.42)'
      : quality === 'warn'
        ? 'rgba(251, 191, 36, 0.45)'
        : 'rgba(248, 113, 113, 0.48)';
  ctx.fillStyle = 'rgba(8, 12, 18, 0.78)';
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(left, top, w, h, 4);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = fg;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, left + padX, top + h / 2 + 0.5);
  ctx.font = font;
  ctx.textAlign = textAlign;
}

/** Real-time cyan rubber-band guide and live clinical value chip while placing a measurement. */
function drawLivePreview(
  ctx: CanvasRenderingContext2D,
  preview: LivePreview,
  strip?: StripInfo,
  editing = false,
): void {
  const pts = preview.points;
  if (!pts.length) return;
  const accent = preview.invalid ? '#f87171' : '#5cc8ff';
  ctx.save();
  const arc = preview.hemisphere;
  if (arc && arc.radiusPx > 0) {
    ctx.beginPath();
    ctx.arc(pts[0]!.x, pts[0]!.y, arc.radiusPx, arc.startRad, arc.endRad);
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = 'rgba(165, 225, 255, 0.82)';
    ctx.stroke();
  }
  if (preview.shape === 'span' && pts.length >= 2) {
    const y0 = pts[0]!.y;
    const h = pts[1]!.y - y0;
    const ranges: readonly [number, number][] = preview.spans?.length
      ? preview.spans
      : [[Math.min(pts[0]!.x, pts[1]!.x), Math.max(pts[0]!.x, pts[1]!.x)]];
    ctx.fillStyle = preview.invalid ? 'rgba(248, 113, 113, 0.14)' : 'rgba(92, 200, 255, 0.14)';
    for (const [rx0, rx1] of ranges) {
      const x0 = Math.min(rx0, rx1);
      const x1 = Math.max(rx0, rx1);
      ctx.fillRect(x0, y0, Math.max(1, x1 - x0), h);
    }
    ctx.strokeStyle = preview.invalid ? 'rgba(248, 113, 113, 0.85)' : 'rgba(92, 200, 255, 0.85)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(pts[0]!.x, y0);
    ctx.lineTo(pts[0]!.x, y0 + h);
    ctx.moveTo(pts[1]!.x, y0);
    ctx.lineTo(pts[1]!.x, y0 + h);
    ctx.stroke();
  } else if (preview.shape === 'guide' && pts.length >= 2) {
    ctx.strokeStyle = 'rgba(92, 200, 255, 0.52)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(pts[0]!.x, pts[0]!.y);
    ctx.lineTo(pts[1]!.x, pts[1]!.y);
    ctx.stroke();
  } else if (!editing && pts.length >= 2) {
    const onStrip =
      strip &&
      strip.kind !== null &&
      preview.shape !== 'contour' &&
      pts.every((p) => p.y >= strip.y);
    const segments = onStrip
      ? splitWrappedStripSegments(pts, strip, preview.shape === 'ray')
      : [pts];
    const strokeSegments = () => {
      ctx.beginPath();
      for (const seg of segments) {
        if (seg.length < 2) continue;
        ctx.moveTo(seg[0]!.x, seg[0]!.y);
        for (let i = 1; i < seg.length; i++) ctx.lineTo(seg[i]!.x, seg[i]!.y);
      }
      ctx.stroke();
    };
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.65)';
    ctx.lineWidth = 3;
    ctx.setLineDash([4, 4]);
    strokeSegments();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.4;
    strokeSegments();
    const target = preview.anchor;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(target.x - 4, target.y);
    ctx.lineTo(target.x + 4, target.y);
    ctx.moveTo(target.x, target.y - 4);
    ctx.lineTo(target.x, target.y + 4);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  const previewOnStrip = Boolean(strip && strip.kind !== null && preview.anchor.y >= strip.y);
  const previewOptions: ValueChipLayoutOptions | undefined =
    previewOnStrip && strip
      ? {
          bounds: {
            left: strip.x + 2,
            top: strip.y + 2,
            right: Math.max(
              strip.x + 2,
              strip.x + strip.width - stripRightScaleMargin(strip.kind),
            ),
          },
        }
      : arc ? {
          obstacles: [{
            left: pts[0]!.x - arc.radiusPx - 3, right: pts[0]!.x + arc.radiusPx + 3,
            top: pts[0]!.y - arc.radiusPx - 3, bottom: pts[0]!.y + arc.radiusPx + 3,
          }],
        } : undefined;
  drawValueChip(
    ctx,
    preview.label,
    preview.anchor.x,
    preview.anchor.y,
    accent,
    undefined,
    undefined,
    undefined,
    previewOptions,
  );
  ctx.restore();
}

/**
 * Draws the Adjustable Anatomical M-Mode (AMM) cursor line `p0 -> p1` inside the 2D sector:
 * cyan scan line, subtle 1 cm tick notches, proximal arrow at `p0` (strip top), center pivot ring,
 * and interactive circular rotation handles at `p0`/`p1` when live.
 */
function drawAnatomicalMmodeCursor(
  ctx: CanvasRenderingContext2D,
  m: SectorMapping,
  line: AnatomicalMmodeLine,
  interactive: boolean,
  hover: AmmHandleId | null,
): void {
  const { p0, p1, center, resolved } = ammEndpointsPx(m, line);
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const lenPx = Math.hypot(dx, dy);
  if (lenPx < 2) return;
  const ux = dx / lenPx;
  const uy = dy / lenPx;
  const nx = -uy;
  const ny = ux;

  // Main cyan AMM scan line
  ctx.save();
  ctx.strokeStyle = hover === 'body' ? 'rgba(148, 226, 255, 0.98)' : 'rgba(92, 200, 255, 0.92)';
  ctx.lineWidth = hover === 'body' ? 1.8 : 1.4;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.stroke();
  ctx.setLineDash([]);

  // Subtle 1 cm calibration notches along the scan line (5 cm slightly longer)
  const maxCm = Math.floor(resolved.spanCm - 0.15);
  for (let cm = 1; cm <= maxCm; cm++) {
    const f = cm / resolved.spanCm;
    const tx = p0.x + dx * f;
    const ty = p0.y + dy * f;
    const major = cm % 5 === 0;
    const halfTick = major ? 4.5 : 2.6;
    ctx.strokeStyle = major ? 'rgba(148, 226, 255, 0.85)' : 'rgba(92, 200, 255, 0.52)';
    ctx.lineWidth = major ? 1.3 : 1;
    ctx.beginPath();
    ctx.moveTo(tx - nx * halfTick, ty - ny * halfTick);
    ctx.lineTo(tx + nx * halfTick, ty + ny * halfTick);
    ctx.stroke();
  }

  // Tiny proximal direction arrow near p0 indicating strip top (s = 0 cm)
  const arrowDist = Math.min(lenPx * 0.25, 13);
  const tipX = p0.x + ux * (arrowDist + 4);
  const tipY = p0.y + uy * (arrowDist + 4);
  const baseX = p0.x + ux * (arrowDist - 2);
  const baseY = p0.y + uy * (arrowDist - 2);
  ctx.fillStyle = '#7dd3fc';
  ctx.beginPath();
  ctx.moveTo(tipX, tipY);
  ctx.lineTo(baseX + nx * 3.5, baseY + ny * 3.5);
  ctx.lineTo(baseX - nx * 3.5, baseY - ny * 3.5);
  ctx.closePath();
  ctx.fill();

  // Center pivot ring
  const centerActive = hover === 'center';
  ctx.strokeStyle = centerActive ? '#ffffff' : '#7dd3fc';
  ctx.fillStyle = centerActive ? 'rgba(125, 211, 252, 0.35)' : 'rgba(8, 12, 18, 0.72)';
  ctx.lineWidth = centerActive ? 2 : 1.5;
  ctx.beginPath();
  ctx.arc(center.x, center.y, centerActive ? 5.5 : 4.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Endpoint rotation handles (interactive live frames)
  if (interactive) {
    for (const [id, pt] of [
      ['p0', p0],
      ['p1', p1],
    ] as const) {
      const active = hover === id;
      if (active) {
        ctx.fillStyle = 'rgba(92, 200, 255, 0.28)';
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 9, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = active ? '#ffffff' : '#0b1220';
      ctx.strokeStyle = active ? '#7dd3fc' : '#5cc8ff';
      ctx.lineWidth = active ? 2 : 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, active ? 5.2 : 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
  ctx.restore();
}
