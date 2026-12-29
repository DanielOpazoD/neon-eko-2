import { add, dot, radToDeg, scale, sub, type Vec3 } from '@/core/vec3';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose, heartAnchors } from '@/simulator/anatomy/heartModel';
import { mitralAnnulusDistance } from '@/simulator/anatomy/mitralValve';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { annularKinematics } from '@/simulator/cardiac-cycle/materialMotion';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleTissueVelocity } from '@/simulator/doppler/flow-primitives/tissueClutterVelocity';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { annularReference, tdiOffset } from '@/simulator/doppler/spectral/tdiTracking';
import { TDI_CELLS } from '@/simulator/doppler/spectral/tdiGate';
import {
  beamFrameFromPose,
  poseFromControl,
  type BeamFrame,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { beamHalfWidthCm, sliceHalfWidthCm } from '@/simulator/renderer/acoustic/acoustics';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import type { AutoDopplerTargetResult } from './autoDopplerTarget';

type Site = 'septal' | 'lateral' | 'rv';
const gateLengthCm = spectralDefaultsFor('tdi').gateLengthCm;

// Search the current plane at end diastole. The candidate must start in
// basal myocardium and remain its own dominant tissue on the 16 phases
// used by the HUD. Evaluate the same 5 mm receive volume as the sampler.
function locate(
  scene: CineFrame['scene'],
  tables: BeatTables,
  beam: BeamFrame,
  site: Site,
  { depthCm, sectorRad, focusCm } = {
    depthCm: DEFAULT_ACQUISITION.depthCm,
    sectorRad: (DEFAULT_ACQUISITION.sectorDeg * Math.PI) / 180,
    focusCm: DEFAULT_ACQUISITION.focusCm,
  },
) {
  const { heart } = scene;
  const hf = heart.frame;
  if (dot(beam.forward, hf.ez) > -0.75) return;
  const rv = site === 'rv';
  const target = rv ? Structure.RvWall : site === 'septal' ? Structure.LvWallSeptal : Structure.LvWallLateral;
  const A = heartAnchors(heart);
  const ring = rv ? A.tvCenter : A.mvCenter;
  const origin = torsoToHeart(hf, beam.origin);
  const local = (v: Vec3) => ({ x: dot(v, hf.ex), y: dot(v, hf.ey), z: dot(v, hf.ez) });
  const normal = local(beam.normal);
  const poseAt = (phase: number) => computeHeartPose(heart, cycleStateAt(tables, phase));
  const poses = Array.from({ length: 16 }, (_, k) => poseAt(k / 16));
  const ed = poses[0]!;
  const motion = poses.map(() => ({}));
  const { ejectionStartS, ejectionEndS, mitralOpenS, hasAWave, aStartS } = tables.timings;
  const start = rv ? ejectionStartS : mitralOpenS;
  const end = rv ? ejectionEndS : hasAWave ? aStartS : tables.rrS;
  // Locate the phase of maximal basal motion independently of any trial ray.
  let crest = 0,
    maxRate = 0;
  for (let i = 0; i <= 32; i++) {
    const phase = (start + (i / 32) * (end - start)) / tables.rrS;
    const k = annularKinematics(tables, phase);
    const rate = rv ? k.rv.rate : -k.lv.rate;
    if (rate > maxRate) {
      maxRate = rate;
      crest = phase;
    }
  }
  const peak = poseAt(crest);
  const evalScene = { ...scene, heartPose: peak };
  const q = makeSample();
  const at = (p: Vec3, pose: typeof ed) =>
    classifyHeart(heart, pose, p.x, p.y, p.z, q) && q.tissue === Tissue.Myocardium ? q.structure : -1;
  let aligned = false;
  let bestScore = -Infinity;
  let best: { cursorThetaRad: number; gateDepthCm: number } | undefined;
  const angleStep = 0.005;
  const steps = Math.floor(sectorRad / (2 * angleStep));
  for (let i = -steps; i <= steps; i++) {
    const th = i * angleStep,
      ct = Math.cos(th),
      sn = Math.sin(th);
    const dir = add(scale(beam.forward, ct), scale(beam.lateral, sn));
    const d = local(dir);
    if (d.z > -0.75) continue;
    const across = local(sub(scale(beam.lateral, ct), scale(beam.forward, sn)));
    const acc = relativeEchoAmplitude(evalScene, beam.origin, dir, 1, 0.14, RAYLEIGH_REF_MHZ);
    const annulusDepth = (ring.z - origin.z) / d.z;
    const minDepth = Math.ceil((annulusDepth - 2) * 20) / 20;
    const maxDepth = Math.min(depthCm - gateLengthCm / 2, annulusDepth + 0.4);
    for (let r = minDepth; r <= maxDepth; r += 0.05) {
      const p = add(origin, scale(d, r));
      if (site === 'lateral' ? p.x < ring.x : p.x > ring.x) continue;
      const dist = Math.hypot(Math.hypot(p.x - ring.x, p.y - ring.y) - (rv ? A.tvR : A.mvR), p.z - ring.z);
      if (dist > (rv ? 1.45 : 1) || (!rv && mitralAnnulusDistance(p.x, p.y, p.z, ed.valves.mitral, 0) > 1))
        continue;
      if (at(p, ed) !== target) continue;
      const echo = acc(r);
      if (echo < 0.4) continue;
      const anchor = annularReference(d.z, ed, rv ? A.rvTapseCm : undefined);
      const point = (pose: typeof ed) => add(p, scale(d, tdiOffset(anchor, pose)));
      let hits = 0,
        other = 0,
        angle = 90,
        top = 0;
      for (let k = 0; k < poses.length; k++) {
        const pose = poses[k]!;
        const center = point(pose);
        const st = at(center, pose);
        if (st === target) hits++;
        else if (st !== -1) other++;
        const t = (k / poses.length) * tables.rrS;
        if (st === -1 || t < start || t >= end) continue;
        const { vx, vy, vz } = sampleTissueVelocity(
          heart,
          tables,
          k / poses.length,
          center.x,
          center.y,
          center.z,
          st,
          pose.swingX,
          motion[k],
        );
        const speed = Math.hypot(vx, vy, vz);
        if (speed > top) {
          top = speed;
          angle = radToDeg(Math.acos(Math.min(1, Math.abs(vx * d.x + vy * d.y + vz * d.z) / speed)));
        }
      }
      // An aligned gate takes precedence over a brighter oblique one.
      // In a manually steered plane keep the best available ray and its
      // measured angle so the operator still receives technique feedback.
      if (hits < 4 || hits < other || (aligned && angle >= 20)) continue;
      const cells = TDI_CELLS.map((cell) => {
        const depth = r + cell.r.mean * gateLengthCm;
        const u = cell.u.mean * beamHalfWidthCm(depth, focusCm);
        const v = cell.v.mean * sliceHalfWidthCm(depth);
        return add(add(origin, scale(d, depth)), add(scale(across, u), scale(normal, v)));
      });
      const support = (pose: typeof ed, pt: Vec3) => {
        const st = at(add(pt, scale(d, tdiOffset(anchor, pose))), pose);
        return st === target || (rv && st === Structure.RaWall);
      };
      const atPeak = cells.filter((pt) => support(peak, pt)).length;
      const covered = poses.filter((pose) => cells.some((pt) => support(pose, pt))).length;
      // In a thin, swinging RV the centre may only graze S′. Prefer a receiver
      // still intersecting the same tissue after a 2 mm lateral displacement.
      const robust =
        rv && [-0.2, 0.2].every((du) => cells.some((pt) => support(peak, add(pt, scale(across, du)))));
      // Prefer the first centimetre of the free wall when the same
      // moving cuff is accessible over several adjacent depths.
      const score =
        atPeak +
        covered * 3 +
        hits +
        top * 100 -
        angle * 0.35 +
        echo * 4 +
        (robust ? 3 : 0) -
        6 * Math.max(0, dist - 1);
      if ((!aligned && angle < 20) || score > bestScore) {
        aligned = angle < 20;
        bestScore = score;
        best = { cursorThetaRad: th, gateDepthCm: r };
      }
    }
  }
  return best;
}

export function focusRvTdiCursor(scene: CineFrame['scene'], tables: BeatTables, control: ProbeControl) {
  return locate(scene, tables, beamFrameFromPose(poseFromControl(scene.thorax, control)), 'rv');
}

export function focusA4cTdiCursor(
  scene: CineFrame['scene'],
  tables: BeatTables,
  control: ProbeControl,
  side: 'septal' | 'lateral',
) {
  return locate(scene, tables, beamFrameFromPose(poseFromControl(scene.thorax, control)), side);
}

export function tdiCursorInPlane(
  frame: CineFrame,
  target: 'tdi-septal' | 'tdi-lateral' | 'rv-s-prime',
): AutoDopplerTargetResult {
  const site = target === 'rv-s-prime' ? 'rv' : target === 'tdi-septal' ? 'septal' : 'lateral';
  const gate = locate(frame.scene, frame.tables, frame.beam, site, frame.spec);
  if (!gate)
    return {
      ok: false,
      target,
      reason: 'structure-not-visible',
      message:
        site === 'rv'
          ? 'Usa una vista apical enfocada en VD con el anillo tricuspídeo lateral visible.'
          : 'Usa una vista A4C con el anillo mitral visible y bien alineado.',
    };
  const ring = site === 'rv' ? 'tricuspídeo lateral' : 'mitral ' + site;
  return {
    ok: true,
    target,
    modality: 'tdi',
    rCm: gate.gateDepthCm,
    thetaRad: gate.cursorThetaRad,
    gateLengthCm,
    recommendedBaselineShiftMps: 0,
    summary: `Gate TDI en anillo ${ring} (${gate.gateDepthCm.toFixed(1)} cm).`,
  };
}
