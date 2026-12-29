import { add, dot, normalize, scale, sub } from '@/core/vec3';
import { torsoToHeart, heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { FLOW_MASK_AR_JET } from '@/simulator/doppler/flow-primitives/flowField';
import { INFLOW_CORE_CM } from '@/simulator/doppler/flow-primitives/jetProfiles';
import { sampleRegurgitantJets } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { MITRAL_INFLOW_GATE_CM } from '@/simulator/doppler/spectral/spectrum';

/** A stationary PW gate has to remain in the leaflet-tip core after annular
 * recoil. Project its distal limit at atrial contraction onto the scan plane.
 * AF and a stenotic dome keep the observed open orifice. */
export function mitralGateCore(frame: CineFrame) {
  const { beam, scene, tables, flow } = frame;
  const tm = tables.timings;
  if (!tm.hasAWave || flow.mvAreaCm2 < 2.2) return undefined;
  const phase = (tm.aStartS + tm.aEndS) / (2 * tables.rrS);
  const late = computeHeartPose(scene.heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const earlyPhase = (tm.mitralOpenS + tm.eAccelS) / tables.rrS;
  const early = computeHeartPose(scene.heart, cycleStateAt(tables, earlyPhase, flow.flowPeaks));
  // The same cursor starts the 4 cm colour M-mode propagation line. Stay
  // at least at the proximal edge of the open tips on E. If a competing
  // AR jet is present, search the shared core back toward the A station.
  const lateTip = late.zAnn + INFLOW_CORE_CM - MITRAL_INFLOW_GATE_CM / 2;
  const point = heartToTorso(scene.heart.frame, {
    x: flow.mvCenter.x + late.swingX,
    y: flow.mvCenter.y,
    z: flow.arEroCm2 > 0 ? lateTip : Math.max(lateTip, early.zAnn + 1.2 + MITRAL_INFLOW_GATE_CM / 2),
  });
  const d = sub(point, beam.origin);
  return { x: dot(d, beam.lateral), y: dot(d, beam.forward) };
}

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
          const pose = poses[i]!;
          sampleRegurgitantJets(flow, tables, pose, phase, p.x - pose.swingX, p.y, p.z, s, FLOW_MASK_AR_JET);
          if (!s.present) continue;
          const v = heartDirToTorso(scene.heart.frame, { x: s.vx, y: s.vy, z: s.vz });
          vmax = Math.max(vmax, Math.abs(dot(ray, v)));
        }
      }
    return vmax;
  };
}
