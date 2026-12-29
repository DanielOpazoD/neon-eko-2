import { add, cross, distance, dot, normalize, radToDeg, scale, sub } from '@/core/vec3';
import {
  classifyHeart,
  computeHeartPose,
  heartAnchors,
  heartDirToTorso,
  heartToTorso,
  torsoToHeart,
} from '@/simulator/anatomy/heartModel';
import { clampToIntercostal } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { RVOT_GATE_CM } from '@/simulator/doppler/spectral/spectrum';
import {
  beamFrameFromPose,
  controlAimingAt,
  poseFromControl,
  type BeamFrame,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { windowFromSkin } from '@/simulator/windows/skinWindow';

/** Find a stationary sample just ventricular to the moving pulmonary annulus.
 * Search along the intersection of the subvalvular plane and the actual slice.
 * The developed outlet and distal trunk have different axes during ejection. */
export function rvotLocator(frame: CineFrame, scene = frame.scene) {
  const { flow, tables } = frame;
  const { heart } = scene;
  const { pulmonaryOpenS: open, pulmonaryCloseS: close } = tables.timings;
  const a = heartAnchors(heart);
  const axis = heartDirToTorso(heart.frame, a.paDir);
  const samples = [0.18, 0.4, 0.7].map((u) => {
    const phase = (open + u * (close - open)) / tables.rrS;
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
    const pv = heartToTorso(heart.frame, {
      x: a.rvotB.x + hp.swingX,
      y: a.rvotB.y,
      z: a.rvotB.z + hp.pvZ,
    });
    return { phase, hp, pv };
  });
  const { hp, pv } = samples[1]!;
  const diaPhase = (close + 0.06) / tables.rrS;
  const diaPose = computeHeartPose(heart, cycleStateAt(tables, diaPhase, flow.flowPeaks));
  const evalScene = { ...scene, heartPose: hp };
  const tissue = makeSample();
  const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  function locate(beam: BeamFrame) {
    const slope = dot(axis, beam.normal);
    const denom = 1 - slope * slope;
    if (denom < 0.25) return;
    const transverse = normalize(cross(beam.normal, axis));
    const inPlane = sub(axis, scale(beam.normal, slope));
    let best;
    for (const depth of [0.4, 0.32, 0.48, 0.55]) {
      const centre = add(pv, scale(axis, -depth));
      const elevation = dot(sub(centre, beam.origin), beam.normal);
      const nearest = add(
        sub(centre, scale(beam.normal, elevation)),
        scale(inPlane, (elevation * slope) / denom),
      );
      for (let i = -9; i <= 9; i++) {
        const target = add(nearest, scale(transverse, i * 0.1));
        const radius = distance(target, centre);
        if (radius > a.rvotR * 0.85) continue;
        const delta = sub(target, beam.origin);
        const dir = normalize(delta);
        const angle = radToDeg(Math.acos(Math.min(1, dot(dir, axis))));
        const cost = Math.max(0, angle - 19.25) * 8 + angle * 0.05 + radius * 2 + Math.abs(depth - 0.4) * 5;
        if (best && cost >= best.cost) continue;
        const cursorThetaRad = Math.atan2(dot(delta, beam.lateral), dot(delta, beam.forward));
        if (Math.abs(cursorThetaRad) > frame.spec.sectorRad / 2 - 0.04) continue;
        const gateDepthCm = distance(target, beam.origin);
        const point = torsoToHeart(heart.frame, target);
        let worst = 0;
        let valid = true;
        for (const s of samples) {
          for (const d of [-RVOT_GATE_CM / 2, RVOT_GATE_CM / 2]) {
            const p = torsoToHeart(heart.frame, add(target, scale(dir, d)));
            if (
              !classifyHeart(heart, s.hp, p.x, p.y, p.z, tissue) ||
              tissue.tissue !== Tissue.Blood ||
              tissue.structure !== Structure.Rvot
            )
              valid = false;
          }
          if (!valid) break;
          sampleFlow(flow, tables, s.hp, s.phase, point.x, point.y, point.z, f, Structure.Rvot);
          const v = heartDirToTorso(heart.frame, { x: f.vx, y: f.vy, z: f.vz });
          if (!f.present || dot(dir, v) <= 0.03) {
            valid = false;
            break;
          }
          worst = Math.max(worst, radToDeg(Math.acos(Math.min(1, dot(dir, normalize(v))))));
        }
        if (!valid || worst >= 20) continue;
        sampleFlow(flow, tables, diaPose, diaPhase, point.x, point.y, point.z, f, Structure.Rvot);
        const pr = Math.hypot(f.vx, f.vy, f.vz);
        const echo = relativeEchoAmplitude(
          evalScene,
          beam.origin,
          dir,
          1,
          0.14,
          RAYLEIGH_REF_MHZ,
        )(gateDepthCm);
        if (echo < 0.45) continue;
        const total = cost + 8 * pr + 12 * Math.max(0, worst - 19.25) + 16 * Math.max(0, 0.85 - echo);
        if (!best || total < best.cost) best = { cost: total, cursorThetaRad, gateDepthCm };
      }
    }
    return best;
  }
  return { locate, evalScene, pv };
}

export function focusRvotPw(
  frame: CineFrame,
  canonical: ProbeControl,
  scoreView?: (control: ProbeControl) => number,
  scene = frame.scene,
) {
  const { heart, thorax } = scene;
  const { locate, evalScene, pv } = rvotLocator(frame, scene);
  const base = beamFrameFromPose(poseFromControl(thorax, canonical));
  const a = heartAnchors(heart);
  const ao = heartToTorso(heart.frame, a.avCenter);
  // Slide within the parasternal window. Keep the aortic root in the
  // short axis while bringing the pulmonary hinge into the same slice.
  const candidates = [];
  const seen = new Set<string>();
  // If the survey is far from the pulmonary axis, allow two more
  // 2 mm slides before giving up. Keep the echo and angle checks.
  for (const j of [-8, -7, -6, -5, -8.5, -9]) {
    if (j < -8 && candidates.length) break;
    for (let i = -5; i <= 2; i++) {
      const skin = clampToIntercostal(thorax, canonical.u + 0.18 * i, canonical.v + 0.4 * j, 0.15);
      const key = [skin.u, skin.v].join();
      if (seen.has(key) || windowFromSkin(skin.u, skin.v) !== 'parasternal') continue;
      seen.add(key);
      const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const forward = normalize(sub(ao, origin));
      const echo = relativeEchoAmplitude(
        evalScene,
        origin,
        forward,
        1,
        0.14,
        RAYLEIGH_REF_MHZ,
      )(distance(origin, ao));
      if (echo < 0.4) continue;
      const root = sub(pv, origin);
      const right = normalize(cross(base.normal, forward));
      const aoNormal = normalize(cross(forward, right));
      if (Math.abs(dot(right, root)) < 1e-4) continue;
      const tilt = dot(aoNormal, root) / dot(right, root);
      for (const frac of [-0.3, 0, 0.3, 0.6, 0.9]) {
        const side = normalize(add(right, scale(aoNormal, frac * tilt)));

        const normal = normalize(cross(forward, side));
        const horizontal = normalize(sub(base.lateral, scale(normal, dot(base.lateral, normal))));
        const aim = normalize(
          add(forward, scale(side, (-dot(horizontal, forward) / dot(horizontal, side)) * 0.64)),
        );
        const control = controlAimingAt(
          thorax,
          skin.u,
          skin.v,
          add(origin, scale(aim, 8)),
          horizontal,
          canonical.pressure,
        );
        const gate = locate(beamFrameFromPose(poseFromControl(thorax, control)));
        if (!gate) continue;
        const cost =
          gate.cost +
          6 * distance(origin, base.origin) +
          4 * Math.max(0, 1.65 - skin.u) +
          Math.abs(tilt * frac) * 10 +
          8 * Math.max(0, 0.8 - echo);
        candidates.push({ control, gate, cost });
      }
    }
  }
  candidates.sort((a, b) => a.cost - b.cost);
  let chosen = candidates[0];
  let bestScore = -1;
  // Re-score only the best acoustically accessible beams against the
  // diagnostic PSAX view, so the learner retains a recognizable short axis.
  if (scoreView)
    for (const c of candidates.slice(0, 5)) {
      const score = scoreView(c.control);
      if (score > bestScore) {
        chosen = c;
        bestScore = score;
      }
      if (score >= 57) break;
    }
  const control = chosen?.control ?? canonical;
  const gate = chosen?.gate ?? locate(base);
  if (!gate) return { control };
  return {
    control,
    minDepthCm: Math.max(12, distance(base.origin, pv) + 4),
    gateDepthCm: gate.gateDepthCm,
    cursorThetaRad: gate.cursorThetaRad,
    gateLengthCm: RVOT_GATE_CM,
  };
}
