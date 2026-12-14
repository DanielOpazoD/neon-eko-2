import type { CineBuffer } from '@/simulator/core/cineBuffer';
import { findDopplerTargetFromPolar } from './autoDopplerTarget';

export type AnnularDepthAt = (timeS: number) => number | undefined;

/** Project the visible lateral insertion onto the M-line at the time of each acquired image.
 * Its movement distinguishes the annular band from coexisting free-wall and atrial echoes. */
export function tapseCine(cine: CineBuffer, acquisitionId: number): AnnularDepthAt | undefined {
  const rawPoints: { timeS: number; depthCm: number }[] = [];
  const latest = cine.newest;
  if (!latest) return;
  for (let offset = 1 - cine.length; offset <= 0; offset++) {
    const f = cine.select(offset);
    if (
      !f ||
      latest.timeS - f.timeS > 3.5 ||
      f.acquisition.stripAcquisitionId !== acquisitionId ||
      (f.acquisition.modality !== 'm-mode' && f.acquisition.modality !== 'cmm')
    )
      continue;
    const hinge = findDopplerTargetFromPolar(f.structure, f.spec, 'tapse');
    if (!hinge.ok) continue;
    const angle = hinge.thetaRad - f.acquisition.cursorThetaRad;
    if (Math.abs(hinge.rCm * Math.sin(angle)) > 1.25) continue;
    rawPoints.push({ timeS: f.timeS, depthCm: hinge.rCm * Math.cos(angle) });
  }
  if (rawPoints.length < 5) return;
  const sortedDepths = rawPoints.map((p) => p.depthCm).sort((a, b) => a - b);
  const quantile = (q: number) => {
    const pos = q * (sortedDepths.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sortedDepths[lo]! + (sortedDepths[hi]! - sortedDepths[lo]!) * (pos - lo);
  };
  const mid = 0.5 * (quantile(0.1) + quantile(0.9));
  const points = rawPoints.filter((p) => Math.abs(p.depthCm - mid) <= 2.5);
  if (points.length < 5) return;
  return (timeS) => {
    let a = 0,
      b = points.length - 1;
    while (b - a > 1) {
      const mid = (a + b) >> 1;
      if (points[mid]!.timeS < timeS) a = mid;
      else b = mid;
    }
    const lo = points[a]!,
      hi = points[b]!;
    if (hi.timeS - lo.timeS > 0.22 || timeS < lo.timeS - 0.035 || timeS > hi.timeS + 0.035) return;
    const t = Math.max(0, Math.min(1, (timeS - lo.timeS) / (hi.timeS - lo.timeS || 1)));
    return lo.depthCm + t * (hi.depthCm - lo.depthCm);
  };
}
