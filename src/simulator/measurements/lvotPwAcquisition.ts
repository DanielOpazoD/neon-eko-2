import {
  add,
  cross,
  distance,
  dot,
  normalize,
  orthonormalBasis,
  radToDeg,
  scale,
  sub,
  type Vec3,
} from '@/core/vec3';
import {
  heartToTorso,
  heartDirToTorso,
  torsoToHeart,
  ROOT_EXCURSION,
} from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';

import { clampToIntercostal } from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { mitralRegurgitantOrigin, mrJetInitialDirection } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { beamHalfWidthCm, sliceHalfWidthCm } from '@/simulator/renderer/acoustic/acoustics';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import type { AutoLvotGateResult } from './autoLvotGate';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import {
  beamFrameFromPose,
  controlAimingAt,
  poseFromControl,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { windowFromSkin } from '@/simulator/windows/skinWindow';

import { chamberCineRun, sameCineProbePosition } from './acquisitionPose';

import {
  insideLvot,
  lvotSectionAt,
  gateInSamAcceleration,
  mitralJetOverlapCm,
  LVOT_GATE_LENGTH_CM,
  ventricularBlood,
} from '@/simulator/doppler/lvotSection';

/** The score of a spectral acquisition belongs to the view seen during the traced
 * ejection. A closed valve on the freeze frame may briefly lose its outflow landmarks. */
export function pwViewInEjection(cine: CineBuffer, reference: CineFrame, beat: number) {
  const a = reference.acquisition;
  if (a.modality !== 'pw' || a.stripAcquisitionId === null) return undefined;
  const scores = [];
  for (let offset = 0; offset > -cine.length; offset--) {
    const f = cine.select(offset)!;
    if (f.beatIndex < beat) break;
    const x = f.acquisition,
      view = f.analysis;
    if (
      f.beatIndex !== beat ||
      !view?.probe ||
      x.modality !== 'pw' ||
      x.stripAcquisitionId !== a.stripAcquisitionId ||
      x.modelVersion !== a.modelVersion ||
      x.caseId !== a.caseId ||
      x.sessionEpoch !== a.sessionEpoch ||
      x.anatomy !== a.anatomy ||
      x.spectral.gateLengthCm !== a.spectral.gateLengthCm ||
      Math.abs(x.cursorThetaRad - a.cursorThetaRad) > 1e-4 ||
      Math.abs(x.gateDepthCm - a.gateDepthCm) > 0.005 ||
      !sameCineProbePosition(x.probe, a.probe, true) ||
      !sameCineProbePosition(view.probe, a.probe, true) ||
      f.phase < x.phaseMarks.ejectionStart ||
      f.phase > x.phaseMarks.ejectionEnd
    )
      continue;
    scores.push(view);
  }
  if (scores.length < 3) return undefined;
  const counts = new Map<(typeof scores)[number]['bestViewId'], number>();
  for (const v of scores) counts.set(v.bestViewId, (counts.get(v.bestViewId) ?? 0) + 1);
  const majority = scores
    .filter((v) => counts.get(v.bestViewId)! > scores.length / 2)
    .sort((a, b) => a.score - b.score);
  return majority[Math.floor((majority.length - 1) / 2)];
}

function samEjectionSweep(frame: CineFrame) {
  const { tables, flow, scene, acquisition } = frame;
  if (!flow.lvotObstruction?.dynamic) return [];
  const { ejectionStart, ejectionEnd } = acquisition.phaseMarks;
  return Array.from({ length: 25 }, (_, i) => {
    const phase = ejectionStart + (i / 24) * (ejectionEnd - ejectionStart);
    const pose = computeHeartPose(scene.heart, cycleStateAt(tables, phase, flow.flowPeaks));
    const q = sampleTable(tables.mrFlowMlps, phase);
    const v = sampleTable(tables.mrVelocityMps, phase);
    let mitralJet;
    if (flow.enabled['mr-jet'] !== false && q > 1 && v > 0) {
      const o = mitralRegurgitantOrigin(flow, pose);
      mitralJet = {
        centre: { ...o, x: o.x + pose.swingX },
        radius: Math.sqrt(Math.min(flow.mrEroCm2, q / (100 * v)) / Math.PI),
      };
    }
    return { phase, pose, mitralJet };
  });
}

/** A2 can sweep through a stationary PW gate between the three acquired
 * frames. Check its centre and ends along the outflow axis when aiming,
 * then along the acquired beam when selecting the sample. */
function clearSamGate(
  frame: CineFrame, sweep: ReturnType<typeof samEjectionSweep>, centre: Vec3, axis: Vec3,
): boolean {
  if (sweep.some(({ phase, pose }) =>
    gateInSamAcceleration(frame.flow, frame.tables, pose, phase, centre, LVOT_GATE_LENGTH_CM),
  )) return false;
  const half = scale(axis, LVOT_GATE_LENGTH_CM / 2);
  const gate = [centre, sub(centre, half), add(centre, half)];
  const sample = makeSample();
  return sweep.every(({ pose }) => gate.every(({ x, y, z }) =>
    classifyHeart(frame.scene.heart, pose, x, y, z, sample) && ventricularBlood(sample.structure),
  ));
}

function overlapDuringEjection(
  sweep: ReturnType<typeof samEjectionSweep>, point: Vec3, direction: Vec3, footprintCm: number,
) {
  let overlap = 0;
  for (const { mitralJet } of sweep) {
    if (mitralJet) overlap = Math.max(overlap, mitralJetOverlapCm(point, footprintCm, mitralJet, direction));
  }
  return overlap;
}

// Aim and select the same station midway through the 5–10 mm subannular
// interval. A distal bias in cine scoring can move the gate a full radial
// sample deeper and cost PW headroom at the depth-limited PRF.
const LVOT_PW_STATION_CM = 0.75;

/** A small intercostal slide for guided PW. Preserve the apical imaging plane and place the
 * outflow within the fan; the gate itself will be selected on the subsequently acquired cine. */
export function focusLvotPw(
  frame: CineFrame,
  canonical: ProbeControl,
  intercostal = false,
): { control: ProbeControl; minDepthCm: number; cursorThetaRad: number; gateDepthCm: number } {
  const { flow, tables, scene } = frame;
  const { heart, thorax } = scene;
  const phase = (tables.timings.ejectionStartS + tables.timings.ejectionEndS) / (2 * tables.rrS);
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const valve = {
    x: flow.avCenter.x + pose.swingX,
    y: flow.avCenter.y,
    z: flow.avCenter.z + pose.zAnn * ROOT_EXCURSION,
  };
  const obstructed = flow.lvotObstruction?.dynamic === true;
  const targetStation = obstructed ? 1.5 : LVOT_PW_STATION_CM;
  let core = add(valve, scale(flow.avAxis, -targetStation));
  let direction = flow.avAxis;
  const tissue = makeSample();
  const velocity = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
  const basis = orthonormalBasis(flow.avAxis);
  const sweep = samEjectionSweep(frame);
  const mrDirection = mrJetInitialDirection(flow.mrJetDirRad);
  const radialSteps = obstructed ? 5 : 3;
  let coreScore = -Infinity;
  // Register the plane to a laminar site shared by the displayed lumen and its forward
  // flow. The CT hinge can be offset from the procedural valve by several millimetres.
  for (const depth of obstructed ? [1.3, 1.5, 1.7, 1.9] : [0.55, LVOT_PW_STATION_CM, 0.95, 1.15]) {
    for (let i = -radialSteps; i <= radialSteps; i++)
      for (let j = -radialSteps; j <= radialSteps; j++) {
        const p = add(
          add(valve, scale(flow.avAxis, -depth)),
          add(scale(basis.u, i * 0.16), scale(basis.v, j * 0.16)),
        );
        const hit = classifyHeart(heart, pose, p.x, p.y, p.z, tissue);
        if (!hit || !ventricularBlood(tissue.structure)) continue;
        const section = lvotSectionAt(flow, pose, p);
        if (
          !section ||
          !insideLvot(section, obstructed) ||
          section.axialCm > (obstructed ? -1.15 : -0.45) ||
          section.axialCm < (obstructed ? -2 : -1.1)
        )
          continue;
        sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, velocity, tissue.structure);
        if (!velocity.present) continue;
        const v = { x: velocity.vx, y: velocity.vy, z: velocity.vz };
        const forward = dot(v, flow.avAxis);
        const score =
          Math.log(Math.max(0.01, forward)) -
          0.55 * (section.radialCm / section.radiusCm) ** 2 -
          Math.abs(section.axialCm + targetStation) -
          3 * velocity.dispersion -
          40 * overlapDuringEjection(sweep, p, mrDirection, LVOT_GATE_LENGTH_CM);
        if (forward > 0 && score > coreScore) {
          if (obstructed && !clearSamGate(frame, sweep, p, flow.avAxis)) continue;
          coreScore = score;
          core = p;
          direction = normalize(v);
        }
      }
  }
  const target = heartToTorso(heart.frame, core);
  const axis = heartDirToTorso(heart.frame, direction);
  const base = beamFrameFromPose(poseFromControl(thorax, canonical));
  // Keep the sector centered on the same cardiac landmarks as the apical view.
  const centre = add(base.origin, scale(base.forward, distance(base.origin, target)));
  const apex = heartToTorso(heart.frame, { x: 0, y: 0, z: heart.lv.lengthCm });
  const mitral = heartToTorso(heart.frame, flow.mvCenter);
  const nearby = [
    add(target, scale(base.lateral, -0.45)),
    add(target, scale(base.lateral, 0.45)),
    mitral,
    apex,
  ];
  let contact = { u: canonical.u, v: canonical.v };
  let best = Infinity;
  // An oblique ray crosses the ribs at a different height from its skin contact.
  // Test transmission on the actual path through the thorax.
  for (let i = -12; i <= 12; i++) {
    for (let j = -14; j <= 8; j++) {
      const u = canonical.u + i * 0.25,
        v = canonical.v + j * 0.25;
      const skin = intercostal ? clampToIntercostal(thorax, u, v, 0.15) : { u, v };
      if (windowFromSkin(skin.u, skin.v) !== 'apical' || Math.abs(skin.u) > 14) continue;
      const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const ray = normalize(sub(target, origin));
      const angle = radToDeg(Math.acos(Math.min(1, dot(ray, axis))));
      const plane = radToDeg(Math.asin(Math.min(1, Math.abs(dot(ray, base.normal)))));
      const normal = normalize(sub(base.normal, scale(ray, dot(base.normal, ray))));
      const foreshortening = Math.abs(dot(sub(apex, origin), normal));
      const geometricCost =
        1.1 * Math.max(0, angle - 17) +
        0.12 * angle +
        0.35 * plane +
        1.2 * distance(base.origin, origin) +
        1.6 * foreshortening;
      if (geometricCost >= best) continue;
      const transmission = (p: typeof target) =>
        relativeEchoAmplitude(scene, origin, normalize(sub(p, origin)), 1, 0.14, RAYLEIGH_REF_MHZ)(distance(origin, p));
      const echo = transmission(target);
      if (echo < 0.55) continue;
      const shadow = nearby.reduce((sum, p) => sum + Math.max(0, 0.72 - transmission(p)), 0);
      const penalty = geometricCost + 38 * Math.max(0, 0.8 - echo) + (intercostal ? 12 : 2) * shadow;
      if (penalty < best) {
        best = penalty;
        contact = skin;
      }
    }
  }
  const origin = poseFromControl(thorax, { ...canonical, ...contact }).position;
  const ray = normalize(sub(target, origin));
  const normal = normalize(sub(base.normal, scale(ray, dot(base.normal, ray))));
  const d = sub(centre, origin);
  const forward = normalize(sub(d, scale(normal, dot(d, normal))));
  const right = normalize(cross(normal, forward));
  const control = controlAimingAt(
    thorax,
    contact.u,
    contact.v,
    add(origin, scale(forward, 12)),
    right,
    canonical.pressure,
  );
  const bf = beamFrameFromPose(poseFromControl(thorax, control));
  const off = sub(target, bf.origin);
  return {
    control,
    minDepthCm: distance(origin, target) + 2,
    cursorThetaRad: Math.atan2(dot(off, bf.lateral), dot(off, bf.forward)),
    gateDepthCm: distance(target, bf.origin),
  };
}

/** Distances through connected ventricular blood to a visible outlet deeper in the apical fan.
 * A beam traversing the proximal tract may meet the annulus on the next scan line. */
export function distancesToImagedOutlet(labels: Uint8Array, spec: CineFrame['spec']): Float32Array {
  const { lines, samples, depthCm, sectorRad } = spec;
  const dr = depthCm / samples,
    angle = sectorRad / lines;
  const distances = new Float32Array(labels.length).fill(Infinity);
  for (let s = samples - 1; s >= 0; s--) {
    const diagonal = Math.hypot(dr, (s + 1) * dr * angle);
    for (let l = 0; l < lines; l++) {
      const i = l * samples + s,
        material = labels[i];
      if (material === Structure.AorticRoot || material === Structure.AorticValve) {
        distances[i] = 0;
        continue;
      }
      if (s === samples - 1 || !ventricularBlood(material)) continue;
      const deep = i + 1;
      let d = distances[deep]! + dr;
      if (l > 0) d = Math.min(d, distances[deep - samples]! + diagonal);
      if (l + 1 < lines) d = Math.min(d, distances[deep + samples]! + diagonal);
      distances[i] = d;
    }
  }
  return distances;
}

/** Early, middle and late ejection acquired in the same 2D plane. */
export function outflowEjectionFrames(cine: CineBuffer, reference: CineFrame): CineFrame[] | null {
  const matches = chamberCineRun(cine, reference, true);
  const frames: CineFrame[] = [];
  for (const fraction of [0.18, 0.5, 0.82]) {
    const found = cine.findNearestPhaseOffsetMatching((f) => {
      const { ejectionStart, ejectionEnd } = f.acquisition.phaseMarks;
      return ejectionStart + fraction * (ejectionEnd - ejectionStart);
    }, matches);
    const f = found && cine.select(found.offset);
    if (!f || found.distance > 0.08 || frames.includes(f))
      return null;
    frames.push(f);
  }
  return frames;
}

/** Locate a fixed sample with blood at its centre and ends on early, mid and late ejection.
 * Use the visible aortic outlet on that ray and the hinge of the anatomy actually acquired. */
export function gateFromEjectionCine(
  cine: CineBuffer,
  reference: CineFrame,
  upstream = false,
  excludeGate?: { thetaRad: number; rCm: number },
): AutoLvotGateResult {
  const failure = (message: string): AutoLvotGateResult => ({
    ok: false,
    reason: 'lvot-not-visible',
    message,
  });
  const frames = outflowEjectionFrames(cine, reference);
  if (!frames) return failure('Adquiere un latido con la sonda estable para localizar la muestra durante la eyección.');
  const mid = frames[1]!;
  const obstruction = mid.flow.lvotObstruction;
  const dynamic = obstruction?.dynamic === true;
  const targetStation = dynamic ? (upstream ? 1.8 : 1.5) : upstream ? 1.42 : LVOT_PW_STATION_CM;
  const minStation = dynamic && upstream ? 1.35 : dynamic || upstream ? 1.05 : 0.5;
  const maxStation = dynamic ? (upstream ? 2.05 : 1.95) : upstream ? 1.54 : 1.02;
  // A stationary gate can enter the jet shortly before aortic closure even when
  // the three displayed B-mode samples were clear. Check the full excursion.
  const mrDirection = mrJetInitialDirection(mid.flow.mrJetDirRad);
  const closureSweep = samEjectionSweep(mid);
  const { lines, samples, sectorRad, depthCm } = mid.spec;
  const apicalFrames = frames.filter(
    (f) => f.analysis?.bestViewId === 'a5c' || f.analysis?.bestViewId === 'a3c',
  );
  const viewScore = apicalFrames.reduce((sum, f) => sum + (f.analysis?.score ?? 0), 0) / frames.length;
  const dr = depthCm / samples,
    dth = sectorRad / lines;
  const half = Math.ceil(LVOT_GATE_LENGTH_CM / (2 * dr));
  const outletDistances = dynamic ? distancesToImagedOutlet(mid.structure, mid.spec) : null;
  const blood = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  let tractArea = 0,
    strongest = 0;
  const candidates: {
    gate: Extract<AutoLvotGateResult, { ok: true }>;
    score: number;
    signal: number;
  }[] = [];
  let best: AutoLvotGateResult = failure(
    'Abre el TSVI en una vista apical. El cine debe mostrar una muestra de sangre estable bajo la válvula aórtica.',
  );
  for (let li = 1; li < lines - 1; li++) {
    const theta = (li + 0.5) * dth - sectorRad / 2;
    const ray = add(scale(mid.beam.forward, Math.cos(theta)), scale(mid.beam.lateral, Math.sin(theta)));
    let outlet = Infinity;
    for (let si = samples - 1 - half; si >= half; si--) {
      const ix = li * samples + si,
        label = mid.structure[ix];
      if (label === Structure.AorticValve || label === Structure.AorticRoot) {
        outlet = si;
        continue;
      }
      if (!ventricularBlood(label)) {
        outlet = Infinity;
        continue;
      }
      const visibleDepth = outletDistances ? outletDistances[ix]! : (outlet - si) * dr;
      if (visibleDepth > (dynamic ? 2.65 : upstream ? 2.15 : 1.65)) continue;
      const r = (si + 0.5) * dr;
      const point = torsoToHeart(mid.scene.heart.frame, add(mid.beam.origin, scale(ray, r)));
      const section = lvotSectionAt(mid.flow, mid.scene.heartPose, point);
      if (!section || !insideLvot(section, dynamic)) continue;
      tractArea += r * dr * dth;
      // A repeated acquisition on this probe must interrogate a different 3 mm volume.
      if (excludeGate && Math.hypot(r - excludeGate.rCm, r * (theta - excludeGate.thetaRad)) < LVOT_GATE_LENGTH_CM) continue;
      const station = -section.axialCm;
      if (station < minStation || station > maxStation || visibleDepth < 0.27) continue;
      const radial = section.radialCm / section.radiusCm;
      if (
        radial > 0.78 ||
        !frames.every(
          (f) =>
            ventricularBlood(f.structure[ix - half]) &&
            ventricularBlood(f.structure[ix]) &&
            ventricularBlood(f.structure[ix + half]) &&
            insideLvot(lvotSectionAt(f.flow, f.scene.heartPose, point), dynamic),
        )
      )
        continue;
      let angle = 0,
        peakAngle = 0,
        peakSpeed = 0,
        angle2d = 0,
        signal = 0,
        dispersion = 0,
        present = 0;
      for (const f of frames) {
        sampleFlow(
          f.flow,
          f.tables,
          f.scene.heartPose,
          f.phase,
          point.x,
          point.y,
          point.z,
          blood,
          f.structure[ix],
        );
        const speed = Math.hypot(blood.vx, blood.vy, blood.vz);
        if (!blood.present || speed < 0.05) continue;
        const v = heartDirToTorso(f.scene.heart.frame, { x: blood.vx, y: blood.vy, z: blood.vz });
        const forward = dot(ray, v);
        if (forward <= 0) continue;
        present++;
        signal += forward;
        const instantaneousAngle = radToDeg(Math.acos(Math.min(1, forward / speed)));
        angle = Math.max(angle, instantaneousAngle);
        if (speed > peakSpeed) {
          peakSpeed = speed;
          peakAngle = instantaneousAngle;
        }
        const vInPlane = Math.hypot(dot(v, mid.beam.forward), dot(v, mid.beam.lateral));
        angle2d = Math.max(angle2d, radToDeg(Math.acos(Math.min(1, forward / vInPlane))));
        dispersion = Math.max(dispersion, blood.dispersion);
      }
      if (present < 2 || angle > 30 || dispersion > 0.3) continue;
      // Prefer a central, laminar column. A disturbed distal site yields to a cleaner
      // upstream volume; an off-axis wall pixel must not win merely by its peak speed.
      const mean = signal / present;
      let mitralOverlapCm = 0;
      if (dynamic) {
        const { ex, ey, ez } = mid.scene.heart.frame;
        const axis = { x: dot(ray, ex), y: dot(ray, ey), z: dot(ray, ez) };
        if (!clearSamGate(mid, closureSweep, point, axis)) continue;
        // A clean centre pixel can coexist with a regurgitant jet inside the PW beam.
        // Check the moving coaptation and the emerging jet against the sample's footprint.
        const footprint = Math.hypot(
          LVOT_GATE_LENGTH_CM, beamHalfWidthCm(r, mid.spec.focusCm), sliceHalfWidthCm(r),
        ) / 2;
        mitralOverlapCm = overlapDuringEjection(closureSweep, point, mrDirection, footprint);
      }
      strongest = Math.max(strongest, mean);
      const score =
        Math.log(Math.max(0.02, mean)) -
        radial * radial -
        Math.abs(station - targetStation) * (dynamic || upstream ? 4 : 1.2) -
        1.4 * Math.max(0, visibleDepth - (dynamic ? 2.1 : upstream ? 1.65 : 1.05)) -
        0.15 * Math.max(0, peakAngle - 18) -
        0.025 * angle -
        9 * dispersion - 36 * mitralOverlapCm;
      candidates.push({
        score,
        signal: mean,
        gate: {
          ok: true,
          thetaRad: theta,
          rCm: r,
          distToAvCm: station,
          angle2dDeg: angle2d,
          lvotAreaCm2: 0,
          ejection: {
            angleDeg: peakAngle,
            viewScore,
            signalMps: mean,
            ...(dynamic ? { beforeObstruction: true, mitralOverlapCm } : {}),
          },
        },
      });
    }
  }
  const clearCandidates = dynamic ? candidates.filter(c => !c.gate.ejection?.mitralOverlapCm) : [];
  const eligible = clearCandidates.length ? clearCandidates : candidates;
  if (dynamic) strongest = eligible.reduce((max, c) => Math.max(max, c.signal), 0);
  let bestScore = -Infinity;
  for (const candidate of eligible) {
    if (candidate.signal < 0.86 * strongest || candidate.score <= bestScore) continue;
    bestScore = candidate.score;
    best = candidate.gate;
    best.lvotAreaCm2 = tractArea;
  }
  return best;
}
