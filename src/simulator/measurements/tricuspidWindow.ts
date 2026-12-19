import { add, distance, dot, normalize, scale, sub, v3 } from '@/core/vec3';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { clampToIntercostal, ribIndexAt } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleFlow, trRegurgitantOriginX } from '@/simulator/doppler/flow-primitives/flowField';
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
  const tv = flow.tvCenter;
  const tvX = trRegurgitantOriginX(flow, pose);
  const centre = v3(tvX + pose.swingX, tv.y, tv.z + pose.tvZ);
  const tissue = makeSample();
  const blood = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
  const samples = [];
  let peak = 0;
  const native = flow.anatomy?.classifier?.({
    apparatus: pose,
    motion: { pose, endDiastole: computeHeartPose(scene.heart, cycleStateAt(tables, 0, flow.flowPeaks)) },
  });
  const classify =
    native ?? ((x: number, y: number, z: number, out: typeof tissue) => classifyHeart(scene.heart, pose, x, y, z, out));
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
    recommendedBaselineShiftMps: -0.5,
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
