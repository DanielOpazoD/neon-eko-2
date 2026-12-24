import { add, distance, dot, length, normalize, orthonormalBasis, scale, sub } from '@/core/vec3';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import {
  ventricularBlood,
  insideLvot,
  lvotSectionAt,
  gateInSamAcceleration,
} from '@/simulator/doppler/lvotSection';
import { heartDirToTorso, heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { clampToIntercostal } from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import {
  beamFrameFromPose,
  controlAimingAt,
  poseFromControl,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

export type LvotView = 'a5c' | 'a3c';
export interface LvotGate {
  thetaRad: number;
  depthCm: number;
}
export interface LvotSurveyAim {
  control: ProbeControl;
  pwControl: ProbeControl;
  cwGate: LvotGate;
  gates: LvotGate[];
  cavityAlternates?: LvotGate[];
}
export interface LvotPwSample {
  depthCm: number;
  speedMps: number | null;
  aliased: boolean;
}
export interface LvotSurvey {
  view: LvotView;
  pw: LvotPwSample[];
  windowPeaks?: Record<LvotView, number | null>;
}
export const LVOT_PW_LABELS = ['Cavidad VI', 'TSVI proximal', 'TSVI subaórtico'] as const;

/** Prescribe three anatomical sites below the moving annulus. The spectral acquisitions measure their velocities. */
export function aimLvotSurvey(frame: CineFrame, view: LvotView): LvotSurveyAim {
  const { scene, tables, flow } = frame;
  const { heart, thorax } = scene;
  const { ejectionStartS, ejectionEndS } = tables.timings;
  const phase = (ejectionStartS + 0.74 * (ejectionEndS - ejectionStartS)) / tables.rrS;
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const av = flow.avCenter;
  const annulus = heartToTorso(heart.frame, {
    x: av.x + pose.swingX,
    y: av.y,
    z: av.z + pose.zAnn * ROOT_EXCURSION,
  });
  const axis = heartDirToTorso(heart.frame, flow.avAxis);
  const sites = [1.95, 1.18, 0.62].map((cm) => add(annulus, scale(axis, -cm)));
  const distal = sites[2]!;
  let colourTarget = distal;
  const base = canonicalControl(getViewTarget(view), heart, thorax);
  const baseBeam = beamFrameFromPose(poseFromControl(thorax, base));
  const lateral = baseBeam.lateral;
  const apex = heartToTorso(heart.frame, { x: 0, y: 0, z: heart.lv.lengthCm });
  const mitral = heartToTorso(heart.frame, flow.mvCenter);
  const nearby = [
    add(distal, scale(lateral, -0.8)),
    add(distal, scale(lateral, 0.8)),
    mitral,
    apex,
  ];
  let contact = { u: base.u, v: base.v };
  let bestCost = Infinity;
  // Slide within the apical intercostal window to align with the LVOT axis while penalizing
  // sector-wide rib/lung shadows, plane tilt, and foreshortening so the survey never lands on a rib.
  for (let i = -8; i <= 10; i++) {
    for (let j = -8; j <= 6; j++) {
      const skin = clampToIntercostal(thorax, base.u + i * 0.35, base.v + j * 0.35, 0.15);
      if (windowFromSkin(skin.u, skin.v) !== 'apical' || Math.abs(skin.u) > 13.5) continue;
      const origin = poseFromControl(thorax, { ...base, ...skin }).position;
      const ray = normalize(sub(distal, origin));
      const ang = (Math.acos(Math.min(1, Math.abs(dot(ray, axis)))) * 180) / Math.PI;
      const plane = (Math.asin(Math.min(1, Math.abs(dot(ray, baseBeam.normal)))) * 180) / Math.PI;
      const normal = normalize(sub(baseBeam.normal, scale(ray, dot(baseBeam.normal, ray))));
      const fore = Math.abs(dot(sub(apex, origin), normal));
      const dist = distance(baseBeam.origin, origin);
      const geomCost =
        2.8 * Math.max(0, ang - 19) + 0.2 * ang + 0.35 * plane + 1.1 * dist + 1.2 * fore;
      if (geomCost >= bestCost) continue;
      const transmission = (p: typeof distal) =>
        relativeEchoAmplitude(scene, origin, normalize(sub(p, origin)), 1, 0.14, RAYLEIGH_REF_MHZ)(
          distance(origin, p),
        );
      const echo = transmission(distal);
      if (echo < 0.72) continue;
      const shadow = nearby.reduce((sum, p) => sum + Math.max(0, 0.75 - transmission(p)), 0);
      const total = geomCost + 25 * shadow + 30 * Math.max(0, 0.85 - echo);
      if (total < bestCost) {
        bestCost = total;
        contact = skin;
      }
    }
  }
  // Follow the systolic colour-flow core on the ventricular side of the annulus. Eccentric
  // acceleration can run off the anatomical centreline; this field only positions the cursor.
  const annularPoint = { x: av.x + pose.swingX, y: av.y, z: av.z + pose.zAnn * ROOT_EXCURSION };
  const basis = orthonormalBasis(flow.avAxis);
  const tissue = makeSample();
  const blood = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  const origin = poseFromControl(thorax, { ...base, ...contact }).position;
  let colourScore = 0;
  for (const depth of [0.48, 0.6, 0.72, 0.84]) {
    for (let i = -2; i <= 2; i++) {
      for (let j = -2; j <= 2; j++) {
        const p = add(
          add(annularPoint, scale(flow.avAxis, -depth)),
          add(scale(basis.u, i * 0.12), scale(basis.v, j * 0.12)),
        );
        const visible = classifyHeart(heart, pose, p.x, p.y, p.z, tissue) && tissue.structure === Structure.Lvot;
        if (!visible) continue;
        sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, blood, tissue.structure);
        if (!blood.present) continue;
        const position = heartToTorso(heart.frame, p);
        const velocity = heartDirToTorso(heart.frame, { x: blood.vx, y: blood.vy, z: blood.vz });
        const forward = dot(velocity, normalize(sub(position, origin)));
        const cosine = forward / Math.max(0.01, length(velocity));
        const score = forward * Math.min(1, Math.max(0, 1 - 12 * (0.95 - cosine)));
        if (score > colourScore) {
          colourScore = score;
          colourTarget = position;
        }
      }
    }
  }
  const project = (beam: ReturnType<typeof beamFrameFromPose>, site: typeof distal): LvotGate => {
    const offset = sub(site, beam.origin);
    const x = dot(offset, beam.lateral),
      z = dot(offset, beam.forward);
    return { thetaRad: Math.atan2(x, z), depthCm: Math.hypot(x, z) };
  };
  // PW samples the tract centreline. CW can be steered slightly within the same acoustic
  // window to follow the eccentric colour jet without displacing the upstream PW sample.
  const pwControl = controlAimingAt(thorax, contact.u, contact.v, distal, lateral, base.pressure);
  const pwBeam = beamFrameFromPose(poseFromControl(thorax, pwControl));
  const gates = sites.map((site) => project(pwBeam, site));
  const control = controlAimingAt(thorax, contact.u, contact.v, colourTarget, lateral, base.pressure);
  const cwGate = project(beamFrameFromPose(poseFromControl(thorax, control)), colourTarget);
  return { control, pwControl, cwGate, gates };
}

/** Scan other cavity sites only when the first actual PW reference is folded or missing. */
export function lvotSurveySequence(aim: LvotSurveyAim) {
  return aim.gates.flatMap((gate, index) =>
    (index === 0 ? [gate, ...(aim.cavityAlternates ?? [])] : [gate]).map((site) => ({
      index,
      gate: site,
    })),
  );
}

/** A folded PW spectrum localises acceleration but cannot provide its numerical peak. */
export function pwShowsSubvalvularRise(samples: readonly LvotPwSample[]): boolean {
  if (samples.length !== LVOT_PW_LABELS.length) return false;
  const [cavity, proximal, distal] = samples;
  if (!cavity || !proximal || !distal || cavity.aliased || !(cavity.speedMps && cavity.speedMps > 0))
    return false;
  const accelerated = (site: LvotPwSample) =>
    site.aliased || (site.speedMps !== null && site.speedMps > Math.max(1.3, 1.35 * cavity.speedMps!));
  return accelerated(distal) && (proximal.aliased || proximal.speedMps !== null);
}

export function describeLvotWindows(study: LvotSurvey): string {
  if (!study.windowPeaks) return '';
  const peaks = study.windowPeaks;
  return (['a5c', 'a3c'] as const)
    .map(
      (view) =>
        view.toUpperCase() +
        ' ' +
        (peaks[view] == null ? 'no estimable' : peaks[view].toFixed(2) + ' m/s'),
    )
    .join(' · ');
}

export function describeLvotPw(samples: readonly LvotPwSample[]): string {
  return samples
    .map(
      (s, i) =>
        LVOT_PW_LABELS[i] +
        ' ' +
        (s.aliased ? 'aliasing' : s.speedMps === null ? 'sin señal' : s.speedMps.toFixed(2) + ' m/s'),
    )
    .join(' → ');
}
