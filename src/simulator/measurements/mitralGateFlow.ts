import { add, dot, normalize, scale } from '@/core/vec3';
import { torsoToHeart, heartDirToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { FLOW_MASK_AR_JET } from '@/simulator/doppler/flow-primitives/flowField';
import { sampleRegurgitantJets } from '@/simulator/doppler/flow-primitives/regurgitantJets';

/** Sample the simulated regurgitant jet across the PW footprint. Its diastolic
 * return can overlap mitral inflow in the same direction, even at the open tips. */
export function mitralGateInterference(frame: CineFrame) {
  const { tables, flow, beam, scene } = frame;
  if (!tables.arFlowMlps.some((q) => q > 1)) return undefined;
  const open = tables.timings.mitralOpenS / tables.rrS;
  const phases = [0, 0.22, 0.46, 0.72, 0.91].map((t) => open + (1 - open) * t);
  const poses = phases.map((phase) =>
    computeHeartPose(scene.heart, cycleStateAt(tables, phase, flow.flowPeaks)),
  );
  return (x: number, y: number) => {
    const ray = normalize(add(scale(beam.forward, y), scale(beam.lateral, x)));
    let vmax = 0;
    for (const dx of [-0.28, 0, 0.28])
      for (const dy of [-0.22, 0, 0.22]) {
        const at = add(beam.origin, add(scale(beam.forward, y + dy), scale(beam.lateral, x + dx)));
        const p = torsoToHeart(scene.heart.frame, at);
        for (const [i, phase] of phases.entries()) {
          const s = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
          sampleRegurgitantJets(flow, tables, poses[i]!, phase, p.x, p.y, p.z, s, FLOW_MASK_AR_JET);
          if (!s.present) continue;
          const v = heartDirToTorso(scene.heart.frame, { x: s.vx, y: s.vy, z: s.vz });
          vmax = Math.max(vmax, Math.abs(dot(ray, v)));
        }
      }
    return vmax;
  };
}
