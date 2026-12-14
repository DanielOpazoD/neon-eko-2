import { add, cross, distance, dot, normalize, radToDeg, scale, sub } from '@/core/vec3';
import { heartDirToTorso, heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { clampToIntercostal } from '@/simulator/anatomy/thoraxModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import { aorticRegurgitantFrame } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { lvotSectionAt, ventricularBlood } from '@/simulator/doppler/lvotSection';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import {
  beamFrameFromPose,
  controlAimingAt,
  poseFromControl,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import type { AutoDopplerTargetResult } from './autoDopplerTarget';
import { outflowEjectionFrames } from './lvotPwAcquisition';

/**
 * Intercostal apical slide for continuous-wave aortic regurgitation alignment: moves the probe
 * down/laterally within the apical window so the CW beam aligns within ASE's 20° threshold along
 * the aortic valve / AR jet axis while keeping the apical view recognizable and unshadowed.
 */
export function focusArCw(
  frame: CineFrame,
  canonical: ProbeControl,
): { control: ProbeControl; minDepthCm: number } {
  const { flow, tables, scene } = frame;
  const { heart, thorax } = scene;
  const phase = Math.min(0.95, (tables.timings.ejectionEndS + 0.06) / tables.rrS);
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const arFrame = aorticRegurgitantFrame(flow, pose);
  const valveBase = arFrame ? arFrame.centre : flow.avCenter;
  const valve = { x: valveBase.x + pose.swingX, y: valveBase.y, z: valveBase.z };
  const axisHeart = arFrame ? arFrame.axis : flow.avAxis;
  const target = heartToTorso(heart.frame, valve);
  const axis = heartDirToTorso(heart.frame, axisHeart);
  const baseBeam = beamFrameFromPose(poseFromControl(thorax, canonical));
  const centre = add(baseBeam.origin, scale(baseBeam.forward, distance(baseBeam.origin, target)));
  const apex = heartToTorso(heart.frame, { x: 0, y: 0, z: heart.lv.lengthCm });

  let bestCost = Infinity;
  let bestSkin = { u: canonical.u, v: canonical.v };
  for (let i = -12; i <= 12; i++) {
    for (let j = -12; j <= 8; j++) {
      const u = canonical.u + i * 0.25;
      const v = canonical.v + j * 0.25;
      const skin = clampToIntercostal(thorax, u, v, 0.15);
      if (windowFromSkin(skin.u, skin.v) !== 'apical' || Math.abs(skin.u) > 14) continue;
      const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const ray = normalize(sub(target, origin));
      const ang = radToDeg(Math.acos(Math.min(1, Math.abs(dot(ray, axis)))));
      const plane = radToDeg(Math.asin(Math.min(1, Math.abs(dot(ray, baseBeam.normal)))));
      const normal = normalize(sub(baseBeam.normal, scale(ray, dot(baseBeam.normal, ray))));
      const foreshortening = Math.abs(dot(sub(apex, origin), normal));
      const dist = distance(baseBeam.origin, origin);
      // Prioritize bringing the CW ray inside 20° while keeping the apical plane well-scored (>=55).
      const cost =
        3.2 * Math.max(0, ang - 19.0) +
        0.18 * ang +
        0.3 * plane +
        1.45 * dist +
        0.95 * foreshortening;
      if (cost >= bestCost) continue;
      const echo = relativeEchoAmplitude(scene, origin, ray, 1, 0.14, RAYLEIGH_REF_MHZ)(
        distance(origin, target),
      );
      if (echo < 0.55) continue;
      const total = cost + 30 * Math.max(0, 0.8 - echo);
      if (total < bestCost) {
        bestCost = total;
        bestSkin = skin;
      }
    }
  }
  const origin = poseFromControl(thorax, { ...canonical, ...bestSkin }).position;
  const ray = normalize(sub(target, origin));
  const normal = normalize(sub(baseBeam.normal, scale(ray, dot(baseBeam.normal, ray))));
  const d = sub(centre, origin);
  const forward = normalize(sub(d, scale(normal, dot(d, normal))));
  const right = normalize(cross(normal, forward));
  const control = controlAimingAt(
    thorax,
    bestSkin.u,
    bestSkin.v,
    add(origin, scale(forward, 12)),
    right,
    canonical.pressure,
  );
  return { control, minDepthCm: distance(origin, target) + 3 };
}

/** Rank whole CW rays passing from ventricular blood through the acquired aortic root.
 * A native CT can label subannular blood as LV cavity. Its registered hinge still
 * identifies the valve plane; a separate PW sample volume is unnecessary for CW. */
export function aorticCwCursorFromCine(
  cine: CineBuffer,
  reference: CineFrame,
): AutoDopplerTargetResult {
  const failure = (message: string): AutoDopplerTargetResult => ({
    ok: false,
    target: 'av-cw',
    reason: 'structure-not-visible',
    message,
  });
  const frames = outflowEjectionFrames(cine, reference);
  if (!frames) return failure('Adquiere un latido apical estable para seguir la eyección aórtica.');
  const { lines, samples, sectorRad, depthCm } = reference.spec;
  const dr = depthCm / samples;
  const blood = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  let best:
    { score: number; thetaRad: number; rCm: number; angleDeg: number; signalMps: number } | undefined;
  for (let line = 1; line < lines - 1; line++) {
    const thetaRad = ((line + 0.5) / lines - 0.5) * sectorRad;
    let total = 0,
      depth = 0,
      worstAngle = 0,
      visible = 0;
    for (const frame of frames) {
      const ray = add(
        scale(frame.beam.forward, Math.cos(thetaRad)),
        scale(frame.beam.lateral, Math.sin(thetaRad)),
      );
      let lastBlood = -samples,
        peak = 0,
        station = 0,
        angle = 90;
      for (let k = 0; k < samples; k++) {
        const label = frame.structure[line * samples + k]!;
        if (ventricularBlood(label)) lastBlood = k;
        if (label !== Structure.AorticRoot || (k - lastBlood) * dr > 2.5) continue;
        const r = (k + 0.5) * dr;
        const point = torsoToHeart(frame.scene.heart.frame, add(frame.beam.origin, scale(ray, r)));
        const section = lvotSectionAt(frame.flow, frame.scene.heartPose, point);
        if (
          !section ||
          section.axialCm < -0.25 ||
          section.axialCm > 1.8 ||
          section.radialCm > section.radiusCm
        )
          continue;
        sampleFlow(
          frame.flow,
          frame.tables,
          frame.scene.heartPose,
          frame.phase,
          point.x,
          point.y,
          point.z,
          blood,
          label,
        );
        if (!blood.present) continue;
        const velocity = heartDirToTorso(frame.scene.heart.frame, {
          x: blood.vx,
          y: blood.vy,
          z: blood.vz,
        });
        const forward = dot(ray, velocity);
        if (forward <= peak) continue;
        const speed = Math.hypot(velocity.x, velocity.y, velocity.z);
        peak = forward;
        angle = radToDeg(Math.acos(Math.min(1, forward / speed)));
        station = r;
      }
      if (peak > 0.05 && angle <= 30) {
        visible++;
        total += peak;
        depth += station;
        worstAngle = Math.max(worstAngle, angle);
      }
    }
    if (visible < 2) continue;
    const signalMps = total / frames.length;
    const score = signalMps * Math.cos((worstAngle * Math.PI) / 180);
    if (!best || score > best.score)
      best = { score, thetaRad, rCm: depth / visible, angleDeg: worstAngle, signalMps };
  }
  if (!best)
    return failure(
      'El cine no muestra una línea CW que atraviese el tracto y la raíz aórtica durante la eyección.',
    );
  return {
    ok: true,
    target: 'av-cw',
    modality: 'cw',
    thetaRad: best.thetaRad,
    rCm: best.rCm,
    aorticEjection: { angleDeg: best.angleDeg, signalMps: best.signalMps },
    summary: 'CW centrado en la eyección transaórtica.',
  };
}
