import { polarToPixel, type SectorMapping } from '@/simulator/renderer/scanConvert';

export type ColorBoxHandleId = 'tl' | 'tr' | 'bl' | 'br';

export interface ColorBoxBounds {
  t0: number;
  t1: number;
  r0: number;
  r1: number;
}

export interface ColorBoxCornerPixel {
  id: ColorBoxHandleId;
  x: number;
  y: number;
}

/** Minimum angular width (rad, ~9°) and radial height (cm) when resizing the Color ROI box. */
export const COLOR_BOX_MIN_SPAN_RAD = 0.16;
export const COLOR_BOX_MIN_SPAN_CM = 1.5;
export const COLOR_BOX_MIN_R_CM = 0.5;

/** Compute display pixel coordinates of the 4 polar corners of the Color Doppler ROI box. */
export function colorBoxCornerPixels(
  sector: SectorMapping,
  box: ColorBoxBounds,
): ColorBoxCornerPixel[] {
  const tl = polarToPixel(sector, box.r0, box.t0);
  const tr = polarToPixel(sector, box.r0, box.t1);
  const bl = polarToPixel(sector, box.r1, box.t0);
  const br = polarToPixel(sector, box.r1, box.t1);
  return [
    { id: 'tl', x: tl.x, y: tl.y },
    { id: 'tr', x: tr.x, y: tr.y },
    { id: 'bl', x: bl.x, y: bl.y },
    { id: 'br', x: br.x, y: br.y },
  ];
}

/** Hit-test the 4 Color ROI corner handles in display pixel space. */
export function hitTestColorBoxHandle(
  pt: { x: number; y: number },
  sector: SectorMapping,
  box: ColorBoxBounds,
  radiusPx = 12,
): ColorBoxHandleId | null {
  const corners = colorBoxCornerPixels(sector, box);
  // a finger's wide grab (24 px) would take most of a small box and leave no place to press to move it: no corner grabs
  // beyond a third of the box's shortest side, and never less than the mouse's 12 px
  const at = (id: ColorBoxHandleId) => corners.find((c) => c.id === id)!;
  const gap = (a: ColorBoxHandleId, b: ColorBoxHandleId) => Math.hypot(at(a).x - at(b).x, at(a).y - at(b).y);
  const side = Math.min(gap('tl', 'tr'), gap('bl', 'br'), gap('tl', 'bl'), gap('tr', 'br'));
  let best: ColorBoxHandleId | null = null;
  let bestD = Math.min(radiusPx, Math.max(12, side / 3));
  for (const c of corners) {
    const d = Math.hypot(pt.x - c.x, pt.y - c.y);
    if (d <= bestD) {
      bestD = d;
      best = c.id;
    }
  }
  return best;
}

/** CSS resize cursor matching each polar corner handle (accounts for L/R sector inversion). */
export function colorBoxHandleCursor(
  handle: ColorBoxHandleId,
  invertLR: boolean,
): 'nwse-resize' | 'nesw-resize' {
  const diag = handle === 'tl' || handle === 'br';
  return (invertLR ? !diag : diag) ? 'nwse-resize' : 'nesw-resize';
}

export interface ColorBoxPatch {
  boxThetaMinRad: number;
  boxThetaMaxRad: number;
  boxRMinCm: number;
  boxRMaxCm: number;
}

/**
 * Translate the Color ROI box by `(dt, dr)` inside `[-half, half]` and `[COLOR_BOX_MIN_R_CM, depthCm]`,
 * preserving its angular width and radial height without squashing or inverting bounds at sector edges.
 */
export function moveColorBox(
  startBox: ColorBoxBounds,
  dt: number,
  dr: number,
  sector: Pick<SectorMapping, 'depthCm' | 'sectorRad'>,
): ColorBoxPatch {
  const half = Math.max(0, sector.sectorRad / 2);
  const loT = Math.min(startBox.t0, startBox.t1);
  const hiT = Math.max(startBox.t0, startBox.t1);
  const spanT = Math.min(hiT - loT, 2 * half);
  const t0 = Math.max(-half, Math.min(half - spanT, loT + dt));
  const t1 = t0 + spanT;

  const minR = COLOR_BOX_MIN_R_CM;
  const maxR = Math.max(minR, sector.depthCm);
  const loR = Math.min(startBox.r0, startBox.r1);
  const hiR = Math.max(startBox.r0, startBox.r1);
  const spanR = Math.min(hiR - loR, maxR - minR);
  const r0 = Math.max(minR, Math.min(maxR - spanR, loR + dr));
  const r1 = r0 + spanR;

  return {
    boxThetaMinRad: t0,
    boxThetaMaxRad: t1,
    boxRMinCm: r0,
    boxRMaxCm: r1,
  };
}

/**
 * Center a Color ROI box of size `(2 * halfSpanRad, 2 * halfSpanCm)` at `polar`, clamping the center
 * so the box stays wholly inside `[-half, half]` and `[COLOR_BOX_MIN_R_CM, depthCm]` with its full size intact.
 */
export function centerColorBoxAt(
  polar: { rCm: number; thetaRad: number },
  halfSpanRad: number,
  halfSpanCm: number,
  sector: Pick<SectorMapping, 'depthCm' | 'sectorRad'>,
): ColorBoxPatch {
  const half = Math.max(0, sector.sectorRad / 2);
  const effHalfRad = Math.min(Math.max(0, halfSpanRad), half);
  const cTheta = Math.max(-half + effHalfRad, Math.min(half - effHalfRad, polar.thetaRad));

  const minR = COLOR_BOX_MIN_R_CM;
  const maxR = Math.max(minR, sector.depthCm);
  const effHalfCm = Math.min(Math.max(0, halfSpanCm), (maxR - minR) / 2);
  const cR = Math.max(minR + effHalfCm, Math.min(maxR - effHalfCm, polar.rCm));

  return {
    boxThetaMinRad: cTheta - effHalfRad,
    boxThetaMaxRad: cTheta + effHalfRad,
    boxRMinCm: cR - effHalfCm,
    boxRMaxCm: cR + effHalfCm,
  };
}

/** Resize the Color ROI box cleanly from any dragged polar corner while preserving min span and sector bounds. */
export function resizeColorBoxFromHandle(
  handle: ColorBoxHandleId,
  startBox: ColorBoxBounds,
  curPolar: { rCm: number; thetaRad: number },
  sector: Pick<SectorMapping, 'depthCm' | 'sectorRad'>,
): ColorBoxPatch {
  const half = Math.max(0, sector.sectorRad / 2);
  const minR = COLOR_BOX_MIN_R_CM;
  const maxR = Math.max(minR, sector.depthCm);
  const minSpanT = Math.min(COLOR_BOX_MIN_SPAN_RAD, 2 * half);
  const minSpanR = Math.min(COLOR_BOX_MIN_SPAN_CM, maxR - minR);
  const clampTheta = (th: number) => Math.max(-half, Math.min(half, th));
  const clampR = (r: number) => Math.max(minR, Math.min(maxR, r));

  let t0 = Math.min(startBox.t0, startBox.t1);
  let t1 = Math.max(startBox.t0, startBox.t1);
  let r0 = Math.min(startBox.r0, startBox.r1);
  let r1 = Math.max(startBox.r0, startBox.r1);

  const isLeft = handle === 'tl' || handle === 'bl';
  const isTop = handle === 'tl' || handle === 'tr';

  if (isLeft) {
    t1 = clampTheta(Math.max(t1, -half + minSpanT));
    t0 = clampTheta(Math.min(curPolar.thetaRad, t1 - minSpanT));
  } else {
    t0 = clampTheta(Math.min(t0, half - minSpanT));
    t1 = clampTheta(Math.max(curPolar.thetaRad, t0 + minSpanT));
  }
  if (isTop) {
    r1 = clampR(Math.max(r1, minR + minSpanR));
    r0 = clampR(Math.min(curPolar.rCm, r1 - minSpanR));
  } else {
    r0 = clampR(Math.min(r0, maxR - minSpanR));
    r1 = clampR(Math.max(curPolar.rCm, r0 + minSpanR));
  }

  return {
    boxThetaMinRad: t0,
    boxThetaMaxRad: t1,
    boxRMinCm: r0,
    boxRMaxCm: r1,
  };
}
