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
  const ed = flow.anatomy?.classifier ? computeHeartPose(heart, cycleStateAt(tables, 0)) : null;
  const native =
    ed && flow.anatomy?.classifier?.({ apparatus: pose, motion: { pose, endDiastole: ed } });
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
        const visible = native
          ? native(p.x, p.y, p.z, tissue) &&
            ventricularBlood(tissue.structure) &&
            insideLvot(lvotSectionAt(flow, pose, p))
          : classifyHeart(heart, pose, p.x, p.y, p.z, tissue) && tissue.structure === Structure.Lvot;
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
  const [first, ...cavityAlternates] = ed ? cavityReferences(frame, pwBeam, gates[0]!, ed) : [];
  if (first) gates[0] = first;
  const control = controlAimingAt(thorax, contact.u, contact.v, colourTarget, lateral, base.pressure);
  const cwGate = project(beamFrameFromPose(poseFromControl(thorax, control)), colourTarget);
  return { control, pwControl, cwGate, gates, ...(cavityAlternates.length ? { cavityAlternates } : {}) };
}

function cavityReferences(
  frame: CineFrame,
  pwBeam: ReturnType<typeof beamFrameFromPose>,
  nominal: LvotGate,
  ed: ReturnType<typeof computeHeartPose>,
): LvotGate[] {
  const {
    scene: { heart },
    flow,
    tables,
  } = frame;
  const { ejectionStartS, ejectionEndS } = tables.timings;
  const classifyAt = flow.anatomy?.classifier;
  if (!classifyAt) return [];
  const tissue = makeSample();
  const blood = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
  // The cavity reference for a PW step-up must be systolic forward flow, ahead of the
  // narrowing and clear of diastolic mitral inflow in the actual acoustic plane.
  const phases = [0.25, 0.55, 0.82].map(
    (u) => (ejectionStartS + u * (ejectionEndS - ejectionStartS)) / tables.rrS,
  );
  phases.push(0.61, 0.85);
  const observations = phases.map((ph) => {
    const pose = computeHeartPose(heart, cycleStateAt(tables, ph, flow.flowPeaks));
    const classify = classifyAt({ apparatus: pose, motion: { pose, endDiastole: ed } });
    return { ph, pose, classify, systolic: ph * tables.rrS <= ejectionEndS };
  });
  const candidates: (LvotGate & { score: number })[] = [];
  for (const dTheta of [0, -0.025, 0.025, -0.05, 0.05, -0.075, 0.075]) {
    const thetaRad = nominal.thetaRad + dTheta;
    const ray = add(
      scale(pwBeam.forward, Math.cos(thetaRad)),
      scale(pwBeam.lateral, Math.sin(thetaRad)),
    );
    for (const dr of [0, -0.2, 0.2, -0.4, 0.4]) {
      const depthCm = nominal.depthCm + dr;
      const p = torsoToHeart(heart.frame, add(pwBeam.origin, scale(ray, depthCm)));
      let systolic = 0,
        diastolic = 0,
        clean = true;
      for (const o of observations) {
        if (!o.classify(p.x, p.y, p.z, tissue) || !ventricularBlood(tissue.structure)) {
          clean = false;
          break;
        }
        sampleFlow(flow, tables, o.pose, o.ph, p.x, p.y, p.z, blood, tissue.structure);
        const v = heartDirToTorso(heart.frame, { x: blood.vx, y: blood.vy, z: blood.vz });
        const forward = dot(v, ray);
        if (o.systolic) {
          if (forward <= 0.04 || gateInSamAcceleration(flow, tables, o.pose, o.ph, p, 0.22)) {
            clean = false;
            break;
          }
          systolic += forward;
        } else diastolic = Math.max(diastolic, Math.abs(forward));
      }
      if (!clean) continue;
      const score =
        Math.min(0.8, systolic / 3) - 2 * diastolic - 0.2 * Math.abs(dr) - 2 * Math.abs(dTheta);
      candidates.push({ score, depthCm, thetaRad });
    }
  }
  const ranked: LvotGate[] = [];
  for (const candidate of candidates.sort((a, b) => b.score - a.score)) {
    if (
      ranked.some(
        (g) =>
          Math.hypot(
            g.depthCm - candidate.depthCm,
            nominal.depthCm * (g.thetaRad - candidate.thetaRad),
          ) < 0.19,
      )
    )
      continue;
    ranked.push({ depthCm: candidate.depthCm, thetaRad: candidate.thetaRad });
    if (ranked.length === 4) break;
  }
  return ranked;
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
