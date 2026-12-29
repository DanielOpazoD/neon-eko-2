import { add, dot, scale, type Vec3 } from '@/core/vec3';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import {
  classifyHeart,
  computeHeartPose,
  heartAnchors,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import { mitralAnnulusDistance } from '@/simulator/anatomy/mitralValve';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { RA_VESTIBULE_CM } from '@/simulator/doppler/flow-primitives/tissueClutterVelocity';

const diastoles = new WeakMap<BeatTables, { lv: HeartModel['lv']; ed: HeartPose }>();

/** The right atrial vestibule shares the basal RV's velocity. Keep the
 * receiver still through early ejection, then follow the last third of
 * the stroke. Leave a 3 mm margin at the vestibule's distal edge. */
export function annularReference(dz: number, ed: HeartPose, rvTravelCm?: number) {
  return rvTravelCm === undefined
    ? { dz, z: ed.zAnn, rv: false }
    : { dz, z: ed.tvZ + Math.min(RA_VESTIBULE_CM - 0.3, (2 * rvTravelCm) / 3), rv: true };
}

/** Only a basal myocardial gate is tracked. The cursor and its ED depth stay
 * fixed. Move the receive range along that line by the displacement of the
 * annular plane. An oblique beam can still lose the muscle, and a misplaced
 * gate in blood or fat gets no correction. */
export function tdiAnchor(heart: HeartModel, tables: BeatTables, origin: Vec3, dir: Vec3, depth: number) {
  const dz = dot(dir, heart.frame.ez);
  if (dz > -0.75) return;
  const p = torsoToHeart(heart.frame, add(origin, scale(dir, depth)));
  if (p.z < -0.25 || p.z > 2.5) return;
  let cached = diastoles.get(tables);
  if (cached?.lv !== heart.lv) {
    cached = { lv: heart.lv, ed: computeHeartPose(heart, cycleStateAt(tables, 0)) };
    diastoles.set(tables, cached);
  }
  const { ed } = cached;
  const sample = makeSample();
  if (!classifyHeart(heart, ed, p.x, p.y, p.z, sample) || sample.tissue !== Tissue.Myocardium) return;
  // Permit one half-gate of manual displacement around the basal insertion.
  if (sample.structure === Structure.RvWall) {
    const { tvCenter, tvR, rvTapseCm } = heartAnchors(heart);
    const radial = Math.hypot(p.x - tvCenter.x, p.y - tvCenter.y) - tvR;
    if (p.x < tvCenter.x && Math.hypot(radial, p.z - tvCenter.z) <= 1.7)
      return annularReference(dz, ed, rvTapseCm);
  }
  if (
    (sample.structure === Structure.LvWallSeptal || sample.structure === Structure.LvWallLateral) &&
    mitralAnnulusDistance(p.x, p.y, p.z, ed.valves.mitral, 0) <= 1.25
  )
    return annularReference(dz, ed);
}

export function tdiOffset(anchor: ReturnType<typeof tdiAnchor>, pose: HeartPose) {
  if (!anchor) return 0;
  const shift = anchor.rv ? Math.max(0, pose.tvZ - anchor.z) : pose.zAnn - anchor.z;
  return shift / anchor.dz;
}
