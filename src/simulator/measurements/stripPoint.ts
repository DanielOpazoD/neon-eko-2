import type { SimOutput, StripInfo } from '../core/protocol';

/** What places a strip point in time: the sweep (head column and time) and the seconds each column spans. */
export type StripSweep = Partial<Pick<StripInfo, 'x' | 'width' | 'columns' | 'headColumn' | 'headTimeS' | 'secondsPerColumn'>>;

/**
 * Acquisition time (s) of the strip at `x`: the newest column's centre at the head time, older to the left of the sweep
 * marker and the oldest just right of it. The time wraps on the marker, the head column's left edge: wrapping half a
 * column earlier read the right half of the newest column as the oldest instant (2533 ms back for 466 ms). Null without a
 * sweep (before the first column).
 */
export function stripTimeAtX(strip: StripSweep, x: number): number | null {
  const { columns, width, headColumn, headTimeS, secondsPerColumn } = strip;
  if (headTimeS === undefined || headColumn === undefined || !(columns! > 0) || !(width! > 0) || !(secondsPerColumn! > 0))
    return null;
  const c = ((x - (strip.x ?? 0)) / width!) * columns!;
  const back = (((headColumn - c) % columns!) + columns!) % columns! - 0.5;
  return headTimeS - back * secondsPerColumn!;
}

/** Velocity value (m/s, signed) at a y pixel on a spectral strip. */
export function stripVelocityAtY(
  y: number,
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue'>,
): number {
  return strip.topValue + ((y - strip.y) / strip.height) * (strip.bottomValue - strip.topValue);
}

export function evidenceColumn(hud: Pick<SimOutput, 'strip' | 'stripEvidence'>, x: number): number {
  const { strip, stripEvidence } = hud;
  if (!stripEvidence || !(strip.width > 0)) return -1;
  const index = Math.floor((x - strip.x) * stripEvidence.phase.length / strip.width);
  return Number.isFinite(stripEvidence.phase[index]) ? index : -1;
}

/** Signed physiological velocity, positive toward the probe even with display inversion. */
export function signedVelocityMps(hud: Pick<SimOutput, 'strip' | 'acquisition'>, y: number): number {
  return stripVelocityAtY(y, hud.strip) * (hud.acquisition?.spectral?.invert ? -1 : 1);
}

/** Pulmonary venous S can change direction. Other velocity protocols report speed. */
export function velocityReadingMps(id: string | null | undefined, signedMps: number): number {
  return id === 'pv-s' ? signedMps : Math.abs(signedMps);
}
