import type { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { ATTEN_NP_PER_DB, CHEST_WALL_ATTEN_DB, TX_APERTURE_SPREAD } from '../acoustic/acoustics';
import type { PolarFrameSpec } from '../types';
import { beamMarch, beamWindowHalfLines, type LineContext } from './beamMarch';

type Point = { xCm: number; yCm: number };
const NO_ECHO = new Float32Array(0);

/**
 * A missing or stale 2D frame cannot supply the path to a rotated M sample.
 * March the two pencils supporting each bilinear lookup on the frame grid
 * plus their receive apertures. Only the propagation loss and first air
 * boundary are needed here. Full echo formation is reserved for pleural rays.
 * The arrays are scratch. All accessed prefixes are recomputed every pulse.
 */
export class AmmPath {
  private extent = new Int32Array(0);
  private sample = makeSample();
  private attenuation = new Float32Array(0);
  private mineral = new Float32Array(0);
  private doppler = new Float32Array(0);
  private prefix = new Float32Array(0);
  private transmission = new Float32Array(0);
  private structure = new Uint8Array(0);
  private tissue = new Uint8Array(0);

  trace(
    ctx: LineContext,
    spec: PolarFrameSpec,
    p0: Point,
    p1: Point,
    classify: ReturnType<typeof sceneClassifier>,
  ) {
    const { lines, samples, sectorRad, depthCm } = spec;
    if (this.extent.length !== lines) this.extent = new Int32Array(lines);
    if (this.prefix.length !== (lines + 1) * samples) this.prefix = new Float32Array((lines + 1) * samples);
    if (this.transmission.length !== lines * samples) {
      this.attenuation = new Float32Array(lines * samples);
      this.mineral = new Float32Array(lines * samples);
      this.doppler = new Float32Array(lines * samples);
      this.transmission = new Float32Array(lines * samples);
      this.structure = new Uint8Array(lines * samples);
      this.tissue = new Uint8Array(lines * samples);
    }
    const { extent, transmission, tissue, structure, sample, attenuation, mineral } = this;
    const dr = depthCm / samples;
    const dTheta = sectorRad / lines;
    let first = lines, last = -1;
    extent.fill(0);
    for (let i = 0; i < ctx.spec.samples; i++) {
      const t = (i + 0.5) / ctx.spec.samples;
      const x = p0.xCm + t * (p1.xCm - p0.xCm);
      const y = p0.yCm + t * (p1.yCm - p0.yCm);
      const theta = Math.atan2(x, y);
      const pos = ((theta + sectorRad / 2) / sectorRad) * lines - 0.5;
      const left = Math.max(0, Math.min(lines - 1, Math.floor(pos)));
      const right = Math.min(lines - 1, left + 1);
      const r = Math.max(0.05, Math.hypot(x, y));
      const end = Math.min(samples, Math.max(2, Math.floor((r / depthCm) * samples - 0.5) + 2));
      // Mineral aperture has at least one neighbour. One more on each
      // side resolves refraction at the two outermost pencil edges.
      const half = Math.max(
        1,
        beamWindowHalfLines((end - 1.5) * dr, spec.focusCm, dTheta, TX_APERTURE_SPREAD),
        beamWindowHalfLines((end - 0.5) * dr, spec.focusCm, dTheta, TX_APERTURE_SPREAD),
      ) + 1;
      const lo = Math.max(0, left - half), hi = Math.min(lines - 1, right + half);
      first = Math.min(first, lo);
      last = Math.max(last, hi);
      for (let l = lo; l <= hi; l++) extent[l] = Math.max(extent[l]!, end);
    }
    const { origin, lateral, forward } = ctx.beam;
    let hasMineral = false;
    const start = first * samples, stop = (last + 1) * samples;
    tissue.fill(Tissue.None, start, stop);
    for (let li = first; li <= last; li++) {
      const end = extent[li]!;
      if (!end) continue;
      const theta = -sectorRad / 2 + (sectorRad * (li + 0.5)) / lines;
      const c = Math.cos(theta), s = Math.sin(theta);
      const dx = forward.x * c + lateral.x * s;
      const dy = forward.y * c + lateral.y * s;
      const dz = forward.z * c + lateral.z * s;
      const base = li * samples;
      for (let si = 0; si < end; si++) {
        const r = (si + 0.5) * dr;
        const kind = classify(origin.x + r * dx, origin.y + r * dy, origin.z + r * dz, sample);
        const j = base + si;
        tissue[j] = kind ? sample.tissue : Tissue.None;
        structure[j] = kind ? sample.structure : Structure.None;
        if (!kind) continue;
        if (sample.tissue === Tissue.Lung) {
          // A blocked radial path stays blocked behind the pleura, even
          // where the local AMM sample would re-enter heart or chest wall.
          tissue.fill(Tissue.Lung, j + 1, base + end);
          structure.fill(Structure.Lung, j + 1, base + end);
          break;
        }
        const wall = kind !== 2 && (sample.tissue === Tissue.Fat || sample.tissue === Tissue.Muscle)
          ? CHEST_WALL_ATTEN_DB * ctx.windowAttenuation : 0;
        attenuation[j] = ATTEN_NP_PER_DB * (TISSUE_PROPS[sample.tissue]!.attenuation + wall) * ctx.fAtten * dr;
        mineral[j] = sample.mineralFraction;
        if (sample.mineralFraction > 0) hasMineral = true;
      }
    }
    // Zero looks computes only the B-mode path including aperture shadow,
    // edge refraction and mineral. Preserve angular pitch in the sub-sector.
    const count = last + 1 - first;
    if (count > 0) {
      beamMarch(NO_ECHO, NO_ECHO, transmission.subarray(start, stop), tissue.subarray(start, stop),
        attenuation.subarray(start, stop), { ...spec, lines: count, sectorRad: dTheta * count },
        ctx.contact, this.prefix, 0, null, TX_APERTURE_SPREAD, null, null, null, null,
        hasMineral ? {
          fraction: mineral.subarray(start, stop), doppler: this.doppler,
          frequencyMHz: ctx.scene.physics.frequencyMHz, fAtten: ctx.fAtten,
        } : undefined);
    }
    return { spec, transmission, structure, tissue };
  }
}
