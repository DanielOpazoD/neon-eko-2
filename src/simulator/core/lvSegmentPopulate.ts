import { fastAtan2 } from '@/core/noise';
import { heartAnchors } from '@/simulator/anatomy/heartModel';
import { lvSegmentCode } from '@/simulator/anatomy/lvSegments';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { PolarFrame, PolarFrameSpec, Scene } from '@/simulator/renderer/types';

/**
 * Populate `frame.segment` from `frame.structure` and `frame.tissue` when GPU `renderDisplay`
 * skipped the segment texture readback (`needSegments === false`). Matches `classifyLeftVentricle`
 * (or the active `heartClassifier` for volume hearts) bit-for-bit without issuing a second GPU `readPixels`.
 */
export function populateLvSegmentsFromStructure(
  frame: PolarFrame,
  scene: Scene,
  beam: BeamFrame,
  spec: PolarFrameSpec,
): void {
  const seg = frame.segment;
  const structure = frame.structure;
  const tissue = frame.tissue;
  const heart = scene.heart;
  const hf = heart.frame;
  const { lines, samples, sectorRad, depthCm } = spec;
  const dr = depthCm / samples;
  const ox = beam.origin.x - hf.origin.x;
  const oy = beam.origin.y - hf.origin.y;
  const oz = beam.origin.z - hf.origin.z;

  if (scene.heartVolumeGpu || scene.heartClassifier) {
    const cls = scene.heartClassifier;
    if (!cls) {
      seg.fill(0);
      return;
    }
    const ohx = ox * hf.ex.x + oy * hf.ex.y + oz * hf.ex.z;
    const ohy = ox * hf.ey.x + oy * hf.ey.y + oz * hf.ey.z;
    const ohz = ox * hf.ez.x + oy * hf.ez.y + oz * hf.ez.z;
    const q = makeSample();
    for (let li = 0; li < lines; li++) {
      const theta = -sectorRad / 2 + (sectorRad * (li + 0.5)) / lines;
      const ct = Math.cos(theta);
      const sn = Math.sin(theta);
      const dx = beam.forward.x * ct + beam.lateral.x * sn;
      const dy = beam.forward.y * ct + beam.lateral.y * sn;
      const dz = beam.forward.z * ct + beam.lateral.z * sn;
      const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
      const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
      const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
      const row = li * samples;
      for (let si = 0; si < samples; si++) {
        const idx = row + si;
        const st = structure[idx]!;
        if (
          tissue[idx] === Tissue.Myocardium &&
          st >= Structure.LvWallSeptal &&
          st <= Structure.LvApex
        ) {
          const r = (si + 0.5) * dr;
          seg[idx] = cls(ohx + dhx * r, ohy + dhy * r, ohz + dhz * r, q) ? q.segment : 0;
        } else {
          seg[idx] = 0;
        }
      }
    }
    return;
  }

  const hp = scene.heartPose;
  const A = heartAnchors(heart);
  const zAnn = hp.zAnn;
  const invLen = 1 / Math.max(hp.lengthNow, 1);
  const rvA = A.rvAzA;
  const rvP = A.rvAzP;
  const ohx = ox * hf.ex.x + oy * hf.ex.y + oz * hf.ex.z - hp.swingX;
  const ohy = ox * hf.ey.x + oy * hf.ey.y + oz * hf.ey.z;
  const ohz = ox * hf.ez.x + oy * hf.ez.y + oz * hf.ez.z;

  for (let li = 0; li < lines; li++) {
    const theta = -sectorRad / 2 + (sectorRad * (li + 0.5)) / lines;
    const ct = Math.cos(theta);
    const sn = Math.sin(theta);
    const dx = beam.forward.x * ct + beam.lateral.x * sn;
    const dy = beam.forward.y * ct + beam.lateral.y * sn;
    const dz = beam.forward.z * ct + beam.lateral.z * sn;
    const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
    const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
    const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
    const row = li * samples;
    for (let si = 0; si < samples; si++) {
      const idx = row + si;
      const st = structure[idx]!;
      if (
        tissue[idx] === Tissue.Myocardium &&
        st >= Structure.LvWallSeptal &&
        st <= Structure.LvApex
      ) {
        const r = (si + 0.5) * dr;
        const hx = ohx + dhx * r;
        const hy = ohy + dhy * r;
        const hz = ohz + dhz * r;
        const levelFrac = Math.min(1, Math.max(0, (hz - zAnn) * invLen));
        seg[idx] = lvSegmentCode(fastAtan2(hy, hx), levelFrac, rvA, rvP);
      } else {
        seg[idx] = 0;
      }
    }
  }
}
