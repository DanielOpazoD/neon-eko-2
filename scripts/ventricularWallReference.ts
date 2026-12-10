import { Structure } from '../src/simulator/anatomy/tissue';
import { polarToPixel, type SectorMapping } from '../src/simulator/renderer/scanConvert';

type Point = { x: number; y: number };
type Grid = { lines: number; samples: number; sectorRad: number; depthCm: number };

/** Independent references at the two outer walls and the first cavity interface on each beam.
 * Skip valve/atrial edges and inner trabecular surfaces. Distances are to the open trace,
 * so a straight line across a missed apex cannot pass on area agreement alone. */
export function wallDistances(
  structure: Uint8Array,
  grid: Grid,
  sector: SectorMapping,
  chamber: 'lv' | 'rv',
  trace: readonly Point[],
) {
  const { lines, samples, sectorRad, depthCm } = grid;
  const cavity: number[] =
    chamber === 'lv'
      ? [Structure.LvCavity, Structure.PapillaryMuscle]
      : [Structure.RvCavity, Structure.RvPapillary, Structure.ModeratorBand];
  const myocardium: number[] = [
    Structure.LvWallSeptal,
    Structure.LvWallAnterior,
    Structure.LvWallInferior,
    Structure.LvApex,
  ];
  myocardium.push(chamber === 'lv' ? Structure.LvWallLateral : Structure.RvWall);
  const at = (l: number, s: number) => structure[l * samples + s]!;
  const errors: number[] = [];
  function measure(line: number, sample: number) {
    const p = polarToPixel(sector, (sample / samples) * depthCm, (line / lines - 0.5) * sectorRad);
    let nearest = Infinity;
    for (let j = 1; j < trace.length; j++) {
      const a = trace[j - 1]!,
        b = trace[j]!,
        dx = b.x - a.x,
        dy = b.y - a.y;
      const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy || 1)));
      nearest = Math.min(nearest, (p.x - a.x - t * dx) ** 2 + (p.y - a.y - t * dy) ** 2);
    }
    errors.push((10 * Math.sqrt(nearest)) / sector.pxPerCm);
  }
  for (let s = 0; s < samples; s++) {
    let left = 0,
      right = lines - 1;
    while (left < lines && !cavity.includes(at(left, s))) left++;
    while (right >= left && !cavity.includes(at(right, s))) right--;
    if (left > right) continue;
    if (left > 0 && myocardium.includes(at(left - 1, s))) measure(left, s + 0.5);
    if (right + 1 < lines && myocardium.includes(at(right + 1, s))) measure(right + 1, s + 0.5);
  }
  for (let l = 0; l < lines; l++) {
    let s = 0;
    while (s < samples && !cavity.includes(at(l, s))) s++;
    if (s > 0 && s < samples && myocardium.includes(at(l, s - 1))) measure(l + 0.5, s);
  }
  errors.sort((a, b) => a - b);
  const q = (frac: number) => errors[Math.floor(frac * (errors.length - 1))] ?? Infinity;
  return { count: errors.length, p50Mm: q(0.5), p95Mm: q(0.95), maxMm: q(1) };
}
