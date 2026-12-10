import { Structure } from '@/simulator/anatomy/tissue';
import type { PolarFrameSpec } from '@/simulator/renderer/types';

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
