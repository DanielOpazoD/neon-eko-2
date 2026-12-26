import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { findDopplerTargetFromPolar } from './autoDopplerTarget';

export type AnnularDepthAt = {
  (timeS: number): number | undefined;
  /** Signed perpendicular distance from the visible insertion to the actual cursor. */
  offsetCm?: (timeS: number) => number | undefined;
};

/** A segmented insertion is only a search region. Require a blood-facing
 * echo in the acquired grey pixels within one scan line and ~2 mm of it. */
function visibleHinge({ display, spec }: CineFrame, theta: number, depth: number): boolean {
  const { lines, samples, sectorRad, depthCm } = spec;
  const line = Math.floor((theta / sectorRad + 0.5) * lines);
  const row = Math.floor(depth * samples / depthCm);
  const radius = Math.ceil(0.22 * samples / depthCm);
  const n = Math.max(1, Math.round(0.15 * samples / depthCm));
  for (let l = Math.max(0, line - 1); l <= Math.min(line + 1, lines - 1); l++) {
    for (let j = Math.max(n, row - radius); j <= Math.min(samples - n, row + radius); j++) {
      const base = l * samples + j;
      let rise = 0;
      for (let k = 0; k < n; k++) rise += display[base + k]! - display[base - k - 1]!;
      if (rise >= 8 * n) return true;
    }
  }
  return false;
}

/** Project the visible lateral insertion onto the M-line at the time of each acquired image.
 * Its movement distinguishes the annular band from coexisting free-wall and atrial echoes. */
export function tapseCine(cine: CineBuffer, acquisitionId: number): AnnularDepthAt | undefined {
  const rawPoints: { timeS: number; depthCm: number; offsetCm: number }[] = [];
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
    const hinge = findDopplerTargetFromPolar(f.structure, f.spec, 'tapse', { tapseHinge: true });
    if (!hinge.ok || (f.display && !visibleHinge(f, hinge.thetaRad, hinge.rCm))) continue;
    const angle = hinge.thetaRad - f.acquisition.cursorThetaRad;
    const offsetCm = hinge.rCm * Math.sin(angle);
    if (Math.abs(offsetCm) > 1.25) continue;
    rawPoints.push({ timeS: f.timeS, depthCm: hinge.rCm * Math.cos(angle), offsetCm });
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
  const points = rawPoints.filter((p, i) => {
    if (Math.abs(p.depthCm - mid) > 2.5) return false;
    const a = rawPoints[i - 1], b = rawPoints[i + 1];
    if (!a || !b || b.timeS - a.timeS > 0.12) return true;
    // A thin insertion can fall between scan lines for a frame and switch to
    // the adjacent wall. Require an isolated spike in both axes to reject it.
    const axialSpike = p.depthCm - Math.max(a.depthCm, b.depthCm) > 0.30 ||
      Math.min(a.depthCm, b.depthCm) - p.depthCm > 0.30;
    return !axialSpike || Math.abs(p.offsetCm - (a.offsetCm + b.offsetCm) / 2) <= 0.15;
  });
  if (points.length < 5) return;
  const interpolate = (timeS: number, key: 'depthCm' | 'offsetCm') => {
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
    return lo[key] + t * (hi[key] - lo[key]);
  };
  const guide: AnnularDepthAt = (t) => interpolate(t, 'depthCm');
  // A segmentation-only cine can supply a coarse depth hint. Registration
  // requires the co-acquired B-mode echoes.
  if (latest.display) guide.offsetCm = (t) => interpolate(t, 'offsetCm');
  return guide;
}
