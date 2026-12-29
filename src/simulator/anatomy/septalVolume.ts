import { lvNeckGain, lvNeckWeight, lvProfileG, type LvShape } from './lvShape';
import { septalShiftAt } from './lvWall';

const LEVELS = 32,
  ANGLES = 48;
const angles = Float64Array.from({ length: ANGLES }, (_, i) => (2 * Math.PI * (i + 0.5)) / ANGLES);
const cosine = Float64Array.from(angles, (a) => Math.cos(a));
const sine = Float64Array.from(angles, (a) => Math.sin(a));

/** Polar area integration of the SAME angular x displacement used by the classifier.
 * Each ray intersects ((x - neckX - shift)*neckScale)^2 + (y/ratio)^2 = rho^2.
 * Numerical geometry, not a patient-specific compensation coefficient.
 */
export function shiftedProfileVolume(
  sh: LvShape,
  radius: number,
  length: number,
  annulusRadius: number,
  neckX: number,
  shiftCm: number,
  offsets?: Float64Array,
): number {
  const neck = lvNeckGain(sh, radius, annulusRadius);
  let sum = 0;
  for (let z = 0; z < LEVELS; z++) {
    const fraction = (z + 0.5) / LEVELS,
      w = lvNeckWeight(fraction),
      scale = 1 + neck * w;
    const rho = radius * lvProfileG(sh, fraction),
      ox = neckX * w;
    if (shiftCm === 0) {
      sum += (Math.PI * sh.ratio * rho * rho) / scale;
      continue;
    }
    let area = 0;
    for (let a = 0; a < ANGLES; a++) {
      const cx = ox + (offsets ? offsets[z * ANGLES + a]! : septalShiftAt(shiftCm, angles[a]!, fraction));
      const c = cosine[a]!,
        s = sine[a]! / sh.ratio;
      const qa = c * c * scale * scale + s * s,
        qb = c * cx * scale * scale;
      const rr = Math.max(
        0,
        (qb + Math.sqrt(Math.max(0, qb * qb - qa * (cx * cx * scale * scale - rho * rho)))) / qa,
      );
      area += rr * rr;
    }
    sum += (Math.PI * area) / ANGLES;
  }
  return (sum * length) / LEVELS;
}

/** Keep the unflattened profile volume while allowing the septum to change shape. */
export function radiusPreservingSeptalVolume(
  sh: LvShape,
  radius: number,
  length: number,
  annulusRadius: number,
  neckX: number,
  shiftCm: number,
  previousOffsetCm?: number,
): number {
  if (shiftCm <= 0) return radius;
  // The classifier shift is independent of the trial radius. Use the
  // exact same 32 × 48 offsets for every bisection of this pose.
  const offsets = new Float64Array(LEVELS * ANGLES);
  for (let z = 0; z < LEVELS; z++) {
    for (let a = 0; a < ANGLES; a++) {
      offsets[z * ANGLES + a] = septalShiftAt(shiftCm, angles[a]!, (z + 0.5) / LEVELS);
    }
  }
  const target = shiftedProfileVolume(sh, radius, length, annulusRadius, neckX, 0);
  // The cap iteration changes length by millimetres, so its septal
  // correction is close to the preceding one. Predict the same 12-bit
  // interval from dV/dr ≈ 2V/r. Accept only a verified bracket, otherwise
  // fall through to the original bisection (also used for registration).
  if (previousOffsetCm !== undefined) {
    const step = shiftCm / 4096;
    let low = 0, high = 4096, guess = previousOffsetCm / step;
    for (let i = 0; i < 5; i++) {
      const bin = Math.max(low + 1, Math.min(high - 1, Math.round(guess)));
      const r = radius + bin * step;
      const error = shiftedProfileVolume(sh, r, length, annulusRadius, neckX, shiftCm, offsets) - target;
      if (error < 0) low = bin;
      else high = bin;
      if (high - low === 1) return radius + (low + 0.5) * step;
      guess = bin - error * radius / (2 * target * step);
    }
  }
  let lo = radius,
    hi = radius + shiftCm;
  for (let i = 0; i < 12; i++) {
    const mid = (lo + hi) / 2;
    if (shiftedProfileVolume(sh, mid, length, annulusRadius, neckX, shiftCm, offsets) < target) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}
