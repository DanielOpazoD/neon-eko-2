import { add, cross, distance, dot, normalize, radToDeg, scale, sub, v3 } from '@/core/vec3';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { clampToIntercostal, ribIndexAt } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { TR_CW_SETUP } from '@/simulator/doppler/spectral/spectrum';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleFlow, trRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/flowField';
import {
  beamFrameFromPose,
  controlAimingAt,
  poseFromControl,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

import type { TrWindow } from './types';
import type { AutoDopplerTargetResult } from './autoDopplerTarget';

export interface TrWindowAim {
  control: ProbeControl;
  depthCm: number;
}

// Locate the systolic colour-flow core immediately on the atrial side of the valve.
// Geometry guides the search. Only the subsequently acquired CW spectrum supplies a measurement.
function systolicTrColour(frame: CineFrame) {
  const { scene, tables, flow } = frame;
  const phase = (0.55 * tables.timings.ejectionStartS + 0.45 * tables.timings.ejectionEndS) / tables.rrS;
  const pose = computeHeartPose(scene.heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const trOrig = trRegurgitantOrigin(flow, pose);
  const centre = v3(trOrig.x + pose.swingX, trOrig.y, trOrig.annZ);
  const tissue = makeSample();
  const blood = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
  const samples = [];
  let peak = 0;
  const classify = (x: number, y: number, z: number, out: typeof tissue) =>
    classifyHeart(scene.heart, pose, x, y, z, out);
  for (const depth of [0.12, 0.32, 0.52]) {
    for (let i = -3; i <= 3; i++)
      for (let j = -3; j <= 3; j++) {
        const p = v3(centre.x + 0.18 * i, centre.y + 0.18 * j, centre.z - depth);
        if (!classify(p.x, p.y, p.z, tissue) || tissue.structure !== Structure.RaCavity)
          continue;
        sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, blood, tissue.structure);
        if (!blood.present || blood.vz >= 0) continue;
        const vector = v3(blood.vx, blood.vy, blood.vz);
        const speed = Math.hypot(vector.x, vector.y, vector.z);
        samples.push({ p, vector, speed });
        peak = Math.max(peak, speed);
      }
  }
  let position = v3(),
    direction = v3(),
    total = 0;
  for (const sample of samples) {
    if (sample.speed < 0.88 * peak) continue;
    position = add(position, scale(sample.p, sample.speed));
    direction = add(direction, sample.vector);
    total += sample.speed;
  }
  return {
    seen: peak > 0.2,
    position: heartToTorso(scene.heart.frame, total ? scale(position, 1 / total) : centre),
    direction: heartDirToTorso(scene.heart.frame, total ? normalize(direction) : v3(0, 0, -1)),
  };
}

/** Place a manual-window cursor inside the current sector only when its plane crosses the systolic jet. */
export function trCursorInPlane(frame: CineFrame): AutoDopplerTargetResult {
  const jet = systolicTrColour(frame);
  const offset = sub(jet.position, frame.beam.origin);
  const thetaRad = Math.atan2(dot(offset, frame.beam.lateral), dot(offset, frame.beam.forward));
  const rCm = distance(jet.position, frame.beam.origin);
  const planeOffsetCm = Math.abs(dot(offset, frame.beam.normal));
  const alignCos = Math.min(1, Math.abs(dot(normalize(offset), jet.direction)));
  const alignDeg = (Math.acos(alignCos) * 180) / Math.PI;
  const inSector = rCm <= frame.spec.depthCm && Math.abs(thetaRad) <= frame.spec.sectorRad / 2;
  const inPlane = planeOffsetCm <= 0.45;
  const aligned = alignCos >= Math.cos(Math.PI / 9);
  if (!jet.seen || !inPlane || !inSector || !aligned) {
    let reasonPrefix = '';
    if (jet.seen) {
      if (!aligned) {
        reasonPrefix = `Ángulo haz–chorro IT de ${Math.round(alignDeg)}° (> 20°): `;
      } else if (!inPlane) {
        reasonPrefix = `Chorro IT fuera de plano (${planeOffsetCm.toFixed(1)} cm, ángulo ${Math.round(alignDeg)}°): `;
      } else if (!inSector) {
        reasonPrefix = `Chorro IT fuera del sector visible (${rCm.toFixed(1)} cm, ángulo ${Math.round(alignDeg)}°): `;
      }
    }
    return {
      ok: false,
      target: 'tr-cw',
      reason: 'misaligned-view',
      message: `${reasonPrefix}el plano no recoge el núcleo del chorro tricuspídeo en su dirección. Busca otra ventana con color.`,
    };
  }
  return {
    ok: true,
    target: 'tr-cw',
    modality: 'cw',
    rCm,
    thetaRad,
    recommendedBaselineShiftMps: TR_CW_SETUP.baselineShiftMps,
    summary: 'Cursor CW sobre el chorro sistólico de IT identificado con color.',
  };
}

/** Search intercostal contact and alignment separately in the two actual skin windows. */
export function aimTrWindow(frame: CineFrame, window: TrWindow): TrWindowAim {
  const { heart, thorax } = frame.scene;
  const base = canonicalControl(
    getViewTarget(window === 'apical' ? 'rv-focused' : 'psax-av'),
    heart,
    thorax,
  );
  const lateral = beamFrameFromPose(poseFromControl(thorax, base)).lateral;
  const jet = systolicTrColour(frame);
  let best = { u: base.u, v: base.v },
    bestScore = -Infinity;
  // The parasternal RV inflow is approached at the left sternal border, below the short-axis aortic view.
  const centreV = window === 'parasternal' ? -2.5 : base.v;
  for (let i = -4; i <= 4; i++)
    for (let j = -4; j <= 4; j++) {
      const skin = clampToIntercostal(thorax, base.u + i * 0.75, centreV + j * 0.75, 0.15);
      if (windowFromSkin(skin.u, skin.v) !== window) continue;
      if (window === 'parasternal' && Math.floor(ribIndexAt(thorax, skin.u, skin.v)) > 5) continue;
      const origin = poseFromControl(thorax, { ...base, ...skin }).position;
      const ray = normalize(sub(jet.position, origin));
      const echo = relativeEchoAmplitude(
        frame.scene,
        origin,
        ray,
        1,
        0.18,
        RAYLEIGH_REF_MHZ,
      )(distance(origin, jet.position));
      const alignment = Math.abs(dot(ray, jet.direction));
      const score = alignment * Math.min(1, echo / 0.65) - 0.0005 * (i * i + j * j);
      if (score > bestScore) {
        best = skin;
        bestScore = score;
      }
    }
  const control = controlAimingAt(thorax, best.u, best.v, jet.position, lateral, base.pressure);
  return { control, depthCm: distance(poseFromControl(thorax, control).position, jet.position) };
}

/**
 * Intercostal apical slide for continuous-wave tricuspid regurgitation alignment (`IT / PSVD`):
 * slides smoothly within the clean apical window from a canonical A4C or RV-focused pose to bring
 * the CW ray along the systolic TR jet within ASE's 20° threshold while guarding the surrounding
 * four-chamber / RV-focused sector against rib/lung shadows.
 */
export function focusTrCw(
  frame: CineFrame,
  canonical: ProbeControl,
): { control: ProbeControl; minDepthCm: number; cursorThetaRad: number; gateDepthCm: number } {
  const { heart, thorax } = frame.scene;
  const jet = systolicTrColour(frame);
  const target = jet.position;
  const axis = jet.direction;
  const baseBeam = beamFrameFromPose(poseFromControl(thorax, canonical));
  if (!jet.seen) {
    const off0 = sub(target, baseBeam.origin);
    return {
      control: canonical,
      minDepthCm: distance(baseBeam.origin, target) + 3,
      cursorThetaRad: Math.atan2(dot(off0, baseBeam.lateral), dot(off0, baseBeam.forward)),
      gateDepthCm: distance(target, baseBeam.origin),
    };
  }
  const centre = add(baseBeam.origin, scale(baseBeam.forward, distance(baseBeam.origin, target)));
  const apex = heartToTorso(heart.frame, { x: 0, y: 0, z: heart.lv.lengthCm });
  const nearby = [
    add(target, scale(baseBeam.lateral, -0.75)),
    add(target, scale(baseBeam.lateral, 0.75)),
    // In an RV-focused view the jet can lie well off axis. Sample both
    // sides of the central beam at valve depth so a clear jet cannot
    // conceal a narrow acoustic shadow through the adjacent ventricle.
    centre,
    add(centre, scale(baseBeam.lateral, -1)),
    add(centre, scale(baseBeam.lateral, 1)),
    apex,
  ];

  let bestCost = Infinity;
  let bestSkin = { u: canonical.u, v: canonical.v };
  const evaluate = (u: number, v: number): void => {
    const skin = clampToIntercostal(thorax, u, v, 0.15);
    if (windowFromSkin(skin.u, skin.v) !== 'apical' || Math.abs(skin.u) > 14.5) return;
    const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
    const ray = normalize(sub(target, origin));
    const ang = radToDeg(Math.acos(Math.min(1, Math.abs(dot(ray, axis)))));
    const plane = radToDeg(Math.asin(Math.min(1, Math.abs(dot(ray, baseBeam.normal)))));
    const normal = normalize(sub(baseBeam.normal, scale(ray, dot(baseBeam.normal, ray))));
    const foreshortening = Math.abs(dot(sub(apex, origin), normal));
    const dist = distance(baseBeam.origin, origin);
    const cost =
      6.0 * Math.max(0, ang - 17.5) +
      0.25 * ang +
      0.3 * plane +
      0.85 * dist +
      0.7 * foreshortening;
    if (cost >= bestCost) return;
    const transmission = (p: typeof target) =>
      relativeEchoAmplitude(frame.scene, origin, normalize(sub(p, origin)), 1, 0.14, RAYLEIGH_REF_MHZ)(
        distance(origin, p),
      );
    const echo = transmission(target);
    if (echo < 0.65) return;
    const shadow = nearby.reduce((sum, p) => sum + Math.max(0, 0.72 - transmission(p)), 0);
    const total = cost + 32 * Math.max(0, 0.85 - echo) + 12 * shadow;
    if (total < bestCost) {
      bestCost = total;
      bestSkin = skin;
    }
  };
  for (let i = -9; i <= 7; i++) {
    for (let j = -8; j <= 5; j++) {
      evaluate(canonical.u + i * 0.5, canonical.v + j * 0.5);
    }
  }
  const coarseU = bestSkin.u;
  const coarseV = bestSkin.v;
  for (let i = -2; i <= 2; i++) {
    for (let j = -2; j <= 2; j++) {
      evaluate(coarseU + i * 0.25, coarseV + j * 0.25);
    }
  }
  if (!Number.isFinite(bestCost)) {
    const off0 = sub(target, baseBeam.origin);
    return {
      control: canonical,
      minDepthCm: distance(baseBeam.origin, target) + 3,
      cursorThetaRad: Math.atan2(dot(off0, baseBeam.lateral), dot(off0, baseBeam.forward)),
      gateDepthCm: distance(target, baseBeam.origin),
    };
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
  const bf = beamFrameFromPose(poseFromControl(thorax, control));
  const off = sub(target, bf.origin);
  return {
    control,
    minDepthCm: distance(origin, target) + 3,
    cursorThetaRad: Math.atan2(dot(off, bf.lateral), dot(off, bf.forward)),
    gateDepthCm: distance(target, bf.origin),
  };
}
