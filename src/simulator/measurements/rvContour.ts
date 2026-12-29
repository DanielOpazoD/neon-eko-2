import { Structure } from '@/simulator/anatomy/tissue';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import type { Point } from './endocardialBoundary';

/** RVD3 joins the annular midpoint to the RV apex. A straight caliper can
 * cross the septum distally in a crescent-shaped VD, so check the landmarks. */
export function matchesRvLongAxis(
  contour: readonly Point[], a: Point, b: Point, pxPerCm: number,
): boolean {
  if (contour.length < 5 || !(pxPerCm > 0)) return false;
  const first = contour[0]!, last = contour[contour.length - 1]!;
  const base = { x: (first.x + last.x) / 2, y: (first.y + last.y) / 2 };
  const distance = (p: Point, q: Point) => Math.hypot(p.x - q.x, p.y - q.y);
  const tip = contour.reduce((u, v) => distance(v, base) > distance(u, base) ? v : u);
  // Allow two polar cells at the annulus, including the endocardial border.
  const near = (p: Point, q: Point) => distance(p, q) <= 0.35 * pxPerCm;
  return (near(a, base) && near(b, tip)) || (near(b, base) && near(a, tip));
}

export function connectRvApex(
  lumen: Uint8Array,
  structure: Uint8Array,
  {
    lines,
    samples,
    depthCm,
    sectorRad,
  }: Pick<PolarFrameSpec, 'lines' | 'samples' | 'depthCm' | 'sectorRad'>,
) {
  // In a thin RV apex successive blood samples can touch only at a corner. Bridge
  // that one-cell diagonal and narrow trabeculae bounded on both sides by RV blood.
  for (let s = 0; s < samples; s++) {
    let previous = -1;
    const cellWidth = Math.max(depthCm / samples, ((((s + 0.5) * depthCm) / samples) * sectorRad) / lines);
    for (let l = 0; l < lines; l++) {
      const i = l * samples + s;
      if (lumen[i]) {
        if (previous >= 0 && (l - previous - 1) * cellWidth <= 0.35) {
          for (let j = previous + 1; j < l; j++) lumen[j * samples + s] = 1;
        }
        previous = l;
      } else if (structure[i] !== Structure.RvWall) previous = -1;
    }
  }
  // The pointed end of a narrow crescent sometimes falls between scanlines for a
  // depth sample or two. Across a longer closed segment, require the septum and
  // free wall to abut along the entire path between the two measured echoes.
  let lastTip: { line: number; sample: number } | null = null;
  for (let s = 0; s < samples; s++) {
    let left = 0,
      right = lines - 1;
    while (left < lines && !lumen[left * samples + s]) left++;
    if (left === lines) continue;
    while (!lumen[right * samples + s]) right--;
    const beamSpacing = ((((s + 0.5) * depthCm) / samples) * sectorRad) / lines;
    if ((right - left) * beamSpacing > 0.65) break;
    const line = Math.round((left + right) / 2);
    const gap = lastTip
      ? Math.hypot(((s - lastTip.sample) * depthCm) / samples, (line - lastTip.line) * beamSpacing)
      : Infinity;
    if (lastTip && gap <= 1.2) {
      const bridge: number[] = [];
      let previousLine = lastTip.line,
        previousInterface = previousLine;
      for (let n = lastTip.sample + 1; n <= s; n++) {
        let l = Math.round(
          lastTip.line + ((line - lastTip.line) * (n - lastTip.sample)) / (s - lastTip.sample),
        );
        if (gap > 0.35 && n < s) {
          const reach = Math.max(1, Math.ceil(0.2 / beamSpacing));
          let best = Infinity;
          for (let j = Math.max(1, l - reach); j < Math.min(lines - 1, l + reach + 1); j++) {
            if (structure[j * samples + n] !== Structure.RvWall) continue;
            if (
              structure[(j - 1) * samples + n] !== Structure.LvWallSeptal &&
              structure[(j + 1) * samples + n] !== Structure.LvWallSeptal
            )
              continue;
            const distance = Math.abs(l - j);
            if (distance < best) {
              best = distance;
              previousInterface = j;
            }
          }
          if (!Number.isFinite(best)) {
            bridge.length = 0;
            break;
          }
          l = previousInterface;
        }
        for (let j = Math.min(previousLine, l); j <= Math.max(previousLine, l); j++)
          bridge.push(j * samples + n);
        previousLine = l;
      }
      if (
        bridge.every((i) => {
          if (lumen[i]) return true;
          if (structure[i] !== Structure.RvWall && structure[i] !== Structure.LvWallSeptal) return false;
          if (gap <= 0.35) return true;
          const other = structure[i] === Structure.RvWall ? Structure.LvWallSeptal : Structure.RvWall;
          return [-2, -1, 1, 2].some((dl) => structure[i + dl * samples] === other);
        })
      )
        for (const i of bridge) lumen[i] = 1;
    }
    lastTip = { line, sample: s };
  }
}
