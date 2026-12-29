import type { ColorBoxBounds } from '@/simulator/doppler/color/colorDoppler';

/** Both edge rays are sampled, including the tips of a reduced sector. */
export function clampCursorTheta(thetaRad: number, sectorRad: number): number {
  return Math.max(-sectorRad / 2, Math.min(sectorRad / 2, thetaRad));
}

export function clampGateDepth(gateDepthCm: number, depthCm: number): number {
  return Math.max(0.5, Math.min(depthCm, gateDepthCm));
}

/** Resizing limits also give a displaced box a usable footprint if it misses the new sector entirely. */
export const COLOR_BOX_MIN_SPAN_RAD = 0.16;
export const COLOR_BOX_MIN_SPAN_CM = 1.5;
export const COLOR_BOX_MIN_R_CM = 0.5;

function clipSpan(a: number, b: number, lo: number, hi: number, fallback: number): [number, number] {
  const left = Math.max(lo, Math.min(a, b));
  const right = Math.min(hi, Math.max(a, b));
  if (left < right) return [left, right];
  const start = Math.max(lo, Math.min(left, hi - fallback));
  return [start, Math.min(hi, start + fallback)];
}

/** Clip to the acquired footprint. Keep valid narrow ROIs and avoid a copy on the frame path. */
export function clampColorBox<T extends Omit<ColorBoxBounds, 'boxRMinCm'> & { boxRMinCm?: number }>(
  box: T,
  sectorRad: number,
  depthCm: number,
): T {
  const half = sectorRad / 2;
  const { boxThetaMinRad: a, boxThetaMaxRad: b, boxRMinCm: r0 = COLOR_BOX_MIN_R_CM, boxRMaxCm: r1 } = box;
  if (a >= -half && a < b && b <= half && r0 >= COLOR_BOX_MIN_R_CM && r0 < r1 && r1 <= depthCm)
    return box;
  const [boxThetaMinRad, boxThetaMaxRad] = clipSpan(a, b, -half, half, COLOR_BOX_MIN_SPAN_RAD);
  const [boxRMinCm, boxRMaxCm] = clipSpan(r0, r1, COLOR_BOX_MIN_R_CM, depthCm, COLOR_BOX_MIN_SPAN_CM);
  return { ...box, boxThetaMinRad, boxThetaMaxRad, boxRMinCm, boxRMaxCm };
}
