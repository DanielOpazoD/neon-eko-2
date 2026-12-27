import { add, dot, scale, sub } from '@/core/vec3';
import { heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { makeSample, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { cwOverlapWidthSq, RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import type { AutoDopplerTargetResult } from './autoDopplerTarget';

/** Find a ray crossing the open mitral tips using the same flow field as colour.
 * Survey the ventricular path as well: a clean PW gate can still have AR elsewhere on its CW line. */
export function mitralCwCursor(frame: CineFrame): AutoDopplerTargetResult {
  const { beam, scene, flow, tables, spec } = frame;
  const hf = scene.heart.frame;
  const phase = (tables.timings.mitralOpenS + tables.timings.eAccelS) / tables.rrS;
  const pose = computeHeartPose(scene.heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const tips = heartToTorso(hf, {
    x: flow.mvCenter.x + pose.swingX,
    y: flow.mvCenter.y,
    z: pose.zAnn + 1,
  });
  const toTips = sub(tips, beam.origin);
  const depth = Math.hypot(dot(toTips, beam.forward), dot(toTips, beam.lateral));
  if (depth + 0.5 >= spec.depthCm) return {
    ok: false, target: 'mitral-cw', reason: 'structure-not-visible',
    message: 'Gradiente mitral no estimable. Aumenta la profundidad para incluir las puntas mitrales.',
  };
  const centre = Math.atan2(dot(toTips, beam.lateral), dot(toTips, beam.forward));
  const origin = torsoToHeart(hf, beam.origin);
  const tissue = makeSample();
  const blood = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  // During prolapse the widening jet can swing across a ray which looks
  // clear when the valve is open. Check it at maximum regurgitant flow.
  const q = tables.mrFlowMlps;
  const peak = flow.mrProlapseGapCm ? q.indexOf(Math.max(...q)) : -1;
  const latePhase = (peak + 0.5) / q.length;
  const latePose = peak >= 0 && q[peak]! > 1
    ? computeHeartPose(scene.heart, cycleStateAt(tables, latePhase, flow.flowPeaks)) : null;
  let best = -Infinity,
    thetaRad = centre,
    overlapping = false;
  const classify = (x: number, y: number, z: number, out: typeof tissue) =>
    classifyHeart(scene.heart, pose, x, y, z, out);
  for (let i = -12; i <= 12; i++) {
    const theta = centre + (i * Math.PI) / 360;
    if (Math.abs(theta) > spec.sectorRad / 2) continue;
    const dir = add(scale(beam.forward, Math.cos(theta)), scale(beam.lateral, Math.sin(theta)));
    const ray = {
      dx: dot(dir, hf.ex),
      dy: dot(dir, hf.ey),
      dz: dot(dir, hf.ez),
      mitral: 0,
      aorticRegurgitation: 0,
    };
    const received = relativeEchoAmplitude(scene, beam.origin, dir, beam.contact, undefined, RAYLEIGH_REF_MHZ);
    let filling = 0,
      regurgitation = 0;
    for (let r = Math.max(1, depth - 6); r <= Math.min(spec.depthCm, depth + 3); r += 0.2) {
      if (received(r) <= 0) break;
      const x = origin.x + r * ray.dx,
        y = origin.y + r * ray.dy,
        z = origin.z + r * ray.dz;
      if (!classify(x, y, z, tissue) || tissue.tissue !== Tissue.Blood) continue;
      sampleFlow(flow, tables, pose, phase, x, y, z, blood, tissue.structure, ray);
      filling = Math.max(filling, ray.mitral);
      regurgitation = Math.max(regurgitation, ray.aorticRegurgitation);
    }
    if (filling < 0.15) continue;
    if (regurgitation > 0.35 * filling) {
      overlapping = true;
      continue;
    }
    let reverse = 0;
    if (latePose) {
      const lateral = add(scale(beam.forward, -Math.sin(theta)), scale(beam.lateral, Math.cos(theta)));
      const lx = dot(lateral, hf.ex), ly = dot(lateral, hf.ey), lz = dot(lateral, hf.ez);
      for (let r = depth; r <= Math.min(spec.depthCm, depth + 4); r += 0.2) {
        if (received(r) <= 0) break;
        // Include both lateral taps of the split-aperture CW pencil.
        const w = 0.55 * Math.sqrt(cwOverlapWidthSq(r, depth));
        for (const u of [-w, 0, w]) {
          const x = origin.x + r * ray.dx + u * lx;
          const y = origin.y + r * ray.dy + u * ly;
          const z = origin.z + r * ray.dz + u * lz;
          if (!classifyHeart(scene.heart, latePose, x, y, z, tissue) || tissue.tissue !== Tissue.Blood) continue;
          sampleFlow(flow, tables, latePose, latePhase, x, y, z, blood, tissue.structure);
          if (blood.present) reverse = Math.max(reverse, blood.vx * ray.dx + blood.vy * ray.dy + blood.vz * ray.dz);
        }
      }
    }
    // Prefer a filling line without a dominant reverse envelope, giving
    // up at most 5% of the inflow score. MR has its own dedicated aim.
    const penalty = 0.05 * Math.min(filling, Math.max(0, reverse - filling));
    const score = filling - regurgitation - 0.003 * Math.abs(i) - penalty;
    if (score > best) {
      best = score;
      thetaRad = theta;
    }
  }
  return Number.isFinite(best)
    ? {
        ok: true,
        target: 'mitral-cw',
        modality: 'cw',
        thetaRad,
        rCm: depth,
        recommendedBaselineShiftMps: 0.6,
        summary: 'Cursor CW alineado con el llenado mitral identificado en color.',
      }
    : {
        ok: false,
        target: 'mitral-cw',
        reason: 'misaligned-view',
        message: overlapping
          ? 'Gradiente mitral no estimable. El haz cruza la insuficiencia aórtica. Busca otro trayecto en color.'
          : 'Gradiente mitral no estimable. Busca en color un trayecto por las puntas mitrales.',
      };
}
