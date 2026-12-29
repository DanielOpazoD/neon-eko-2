import { add, cross, distance, dot, normalize, radToDeg, scale, sub } from '@/core/vec3';
import { heartDirToTorso, heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { clampToIntercostal } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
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
import { focusMitralRegurgitation } from '@/simulator/windows/mitralRegurgitationFocus';
import { chamberCineRun } from './acquisitionPose';
import type { AutoDopplerTargetResult } from './autoDopplerTarget';
import { outflowEjectionFrames } from './lvotPwAcquisition';

/**
 * Intercostal apical slide for continuous-wave aortic ejection alignment (`VTI/Vmáx VAo`): slides
 * smoothly within the clean apical window to bring the CW ray along the aortic valve axis within
 * ASE's 20° threshold while guarding the surrounding apical sector against rib/lung shadows.
 */
export function focusAvCw(
  frame: CineFrame,
  canonical: ProbeControl,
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
  // A stenotic stream is still accelerating at the annular plane. Aim
  // just inside the contracted core (0.2–0.95 cm in sampleFlow).
  const target = heartToTorso(heart.frame,
    flow.avAreaCm2 < 2 ? add(valve, scale(flow.avAxis, 0.25)) : valve);
  const axis = heartDirToTorso(heart.frame, flow.avAxis);
  const baseBeam = beamFrameFromPose(poseFromControl(thorax, canonical));
  const centre = add(baseBeam.origin, scale(baseBeam.forward, distance(baseBeam.origin, target)));
  const apex = heartToTorso(heart.frame, { x: 0, y: 0, z: heart.lv.lengthCm });
  const mitral = heartToTorso(heart.frame, flow.mvCenter);
  const nearby = [
    add(target, scale(baseBeam.lateral, -0.75)),
    add(target, scale(baseBeam.lateral, 0.75)),
    mitral,
    apex,
  ];

  let bestCost = Infinity;
  let bestSkin = { u: canonical.u, v: canonical.v };
  const evalScene = { ...scene, heartPose: pose };
  for (let i = -14; i <= 16; i++) {
    for (let j = -16; j <= 8; j++) {
      const u = canonical.u + i * 0.25;
      const v = canonical.v + j * 0.25;
      const skin = clampToIntercostal(thorax, u, v, 0.15);
      if (windowFromSkin(skin.u, skin.v) !== 'apical' || Math.abs(skin.u) > 14.5) continue;
      const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const ray = normalize(sub(target, origin));
      const ang = radToDeg(Math.acos(Math.min(1, Math.abs(dot(ray, axis)))));
      const plane = radToDeg(Math.asin(Math.min(1, Math.abs(dot(ray, baseBeam.normal)))));
      const normal = normalize(sub(baseBeam.normal, scale(ray, dot(baseBeam.normal, ray))));
      const foreshortening = Math.abs(dot(sub(apex, origin), normal));
      const dist = distance(baseBeam.origin, origin);
      const cost =
        5.5 * Math.max(0, ang - 18.8) +
        0.18 * ang +
        0.3 * plane +
        1.05 * dist +
        0.8 * foreshortening;
      if (cost >= bestCost) continue;
      const transmission = (p: typeof target) =>
        relativeEchoAmplitude(evalScene, origin, normalize(sub(p, origin)), 1, 0.14, RAYLEIGH_REF_MHZ)(
          distance(origin, p),
        );
      const echo = transmission(target);
      if (echo < 0.65) continue;
      const shadow = nearby.reduce((sum, p) => sum + Math.max(0, 0.72 - transmission(p)), 0);
      const total = cost + 32 * Math.max(0, 0.85 - echo) + 12 * shadow;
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
  const finalBeam = beamFrameFromPose(poseFromControl(thorax, control));
  const avOff = sub(target, finalBeam.origin);
  return {
    control,
    minDepthCm: distance(finalBeam.origin, target) + 3,
    cursorThetaRad: Math.atan2(dot(avOff, finalBeam.lateral), dot(avOff, finalBeam.forward)),
    gateDepthCm: distance(finalBeam.origin, target),
  };
}

export { focusRvotPw } from './rvotPwAcquisition';

export { focusA4cTdiCursor, focusRvTdiCursor } from './tdiAcquisition';

/**
 * Deterministic A4C mitral CW alignment for significant mitral regurgitation (`mrEroCm2 >= 0.2`):
 * compares the canonical A4C plane against the MR-focused plane (`focusMitralRegurgitation`) across
 * systolic phases and selects the unshadowed pose + CW ray maximizing axial systolic MR jet velocity.
 * Prevents off-plane MR vena contractas (e.g. dilated HFrEF) from rendering as truncated low-velocity daggers.
 */
export function focusA4cMitralCw(
  frame: CineFrame,
  canonical: ProbeControl,
): { control: ProbeControl; cursorThetaRad: number; gateDepthCm: number } | undefined {
  const { flow, tables, scene } = frame;
  if (!(flow.mrEroCm2 >= 0.2)) return undefined;
  const { heart, thorax } = scene;
  const hf = heart.frame;
  const es = tables.timings.ejectionStartS;
  const ee = tables.timings.ejectionEndS;
  const dur = Math.max(0.05, ee - es);
  const prolapse = !!flow.mrProlapseGapCm;
  const fractions = prolapse ? [0.42, 0.68, 0.9] : [0.35, 0.55, 0.75];
  const phs = fractions.map(u => (es + u * dur) / tables.rrS);
  const poses = phs.map((ph) => computeHeartPose(heart, cycleStateAt(tables, ph, flow.flowPeaks)));
  const candidates: ProbeControl[] = [
    canonical,
    focusMitralRegurgitation(canonical, heart, thorax, tables, flow),
  ];
  if (prolapse) {
    // The eccentric P2 jet turns toward the septal wall as it develops.
    // Compare short lateral slides through the same central A4C landmark.
    const base = beamFrameFromPose(poseFromControl(thorax, canonical));
    const centre = add(base.origin, scale(base.forward, distance(base.origin, heartToTorso(hf, flow.mvCenter))));
    for (const du of [0.5, 0.75, 1]) {
      const skin = clampToIntercostal(thorax, canonical.u + du, canonical.v, 0.15);
      if (skin.u > 14 || windowFromSkin(skin.u, skin.v) !== 'apical') continue;
      const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const right = normalize(cross(base.normal, sub(centre, origin)));
      candidates.push(controlAimingAt(thorax, skin.u, skin.v, centre, right, canonical.pressure));
    }
  }
  const s = makeSample();
  const f = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
  let bestScore = -Infinity;
  let best: { control: ProbeControl; cursorThetaRad: number; gateDepthCm: number } | undefined;
  for (let ci = 0; ci < candidates.length; ci++) {
    const ctrl = candidates[ci]!;
    const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
    for (let th = -0.10; th <= 0.101; th += 0.02) {
      const dir = add(scale(beam.forward, Math.cos(th)), scale(beam.lateral, Math.sin(th)));
      const dhx = dir.x * hf.ex.x + dir.y * hf.ex.y + dir.z * hf.ex.z;
      const dhy = dir.x * hf.ey.x + dir.y * hf.ey.y + dir.z * hf.ey.z;
      const dhz = dir.x * hf.ez.x + dir.y * hf.ez.y + dir.z * hf.ez.z;
      const acc = relativeEchoAmplitude(
        { ...scene, heartPose: poses[1]! },
        beam.origin,
        dir,
        1,
        0.16,
        RAYLEIGH_REF_MHZ,
        true,
      );
      let sumV = 0;
      let peakV = 0;
      let peakSpeed = 0;
      let bestR = 10.5;
      for (let pi = 0; pi < phs.length; pi++) {
        const hp = poses[pi]!;
        let mx = 0;
        let mrR = 10.5;
        for (let r = 8.0; r <= 15.5; r += 0.18) {
          if (acc(r) < 0.35) continue;
          const pt = torsoToHeart(hf, add(beam.origin, scale(dir, r)));
          if (!classifyHeart(heart, hp, pt.x, pt.y, pt.z, s) || s.tissue !== Tissue.Blood) continue;
          sampleFlow(flow, tables, hp, phs[pi]!, pt.x, pt.y, pt.z, f, s.structure);
          if (!f.present) continue;
          const away = f.vx * dhx + f.vy * dhy + f.vz * dhz;
          if (away > mx) {
            if (away > peakV) peakSpeed = Math.hypot(f.vx, f.vy, f.vz);
            mx = away;
            mrR = r;
          }
        }
        sumV += mx;
        if (mx > peakV) {
          peakV = mx;
          bestR = mrR;
        }
      }
      // Small preference (+0.15 m/s) for canonical A4C when velocities are tied (e.g. eccentric MVP)
      const angle = peakSpeed > 0 ? radToDeg(Math.acos(Math.min(1, peakV / peakSpeed))) : 90;
      const score = sumV / phs.length + 0.35 * peakV + (ci === 0 ? 0.15 : 0) -
        (prolapse ? 0.15 * Math.max(0, angle - 19) : 0);
      if (peakV >= 2.0 && score > bestScore) {
        bestScore = score;
        best = { control: ctrl, cursorThetaRad: th, gateDepthCm: Math.min(13.5, Math.max(8.0, bestR)) };
      }
    }
  }
  return best;
}

/**
 * Intercostal apical slide for continuous-wave aortic regurgitation alignment: moves the probe
 * down/laterally within the apical window so the CW beam aligns within ASE's 20° threshold along
 * the aortic valve / AR jet axis while keeping the apical view recognizable and unshadowed.
 */
export function focusArCw(
  frame: CineFrame,
  canonical: ProbeControl,
): { control: ProbeControl; minDepthCm: number; cursorThetaRad: number; gateDepthCm: number } {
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
  // Evaluate transmission at the early-diastolic jet, independently of the current cine frame.
  const evalScene = { ...scene, heartPose: pose };
  const baseBeam = beamFrameFromPose(poseFromControl(thorax, canonical));
  const centre = add(baseBeam.origin, scale(baseBeam.forward, distance(baseBeam.origin, target)));
  const apex = heartToTorso(heart.frame, { x: 0, y: 0, z: heart.lv.lengthCm });
  const mitral = heartToTorso(heart.frame, flow.mvCenter);
  const nearby = [
    add(target, scale(baseBeam.lateral, -0.75)),
    add(target, scale(baseBeam.lateral, 0.75)),
    mitral,
    apex,
  ];

  // Score the ray the cursor will actually follow through the mid-diastolic
  // orifice against the early jet axis. Annular travel changes this angle.
  const midDiaPhase = Math.min(0.9, Math.max(phase + 0.14, 0.68));
  const midDiaPose = computeHeartPose(heart, cycleStateAt(tables, midDiaPhase, flow.flowPeaks));
  const midArFrame = aorticRegurgitantFrame(flow, midDiaPose);
  const midTarget = midArFrame
    ? heartToTorso(heart.frame, {
        x: midArFrame.centre.x + midDiaPose.swingX,
        y: midArFrame.centre.y,
        z: midArFrame.centre.z,
      })
    : target;
  let bestCost = Infinity;
  let bestSkin = { u: canonical.u, v: canonical.v };
  for (let i = -12; i <= 12; i++) {
    for (let j = -12; j <= 8; j++) {
      const u = canonical.u + i * 0.25;
      const v = canonical.v + j * 0.25;
      const skin = clampToIntercostal(thorax, u, v, 0.15);
      if (windowFromSkin(skin.u, skin.v) !== 'apical' || Math.abs(skin.u) > 14) continue;
      const origin = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const ray = normalize(sub(midTarget, origin));
      const ang = radToDeg(Math.acos(Math.min(1, Math.abs(dot(ray, axis)))));
      const plane = radToDeg(Math.asin(Math.min(1, Math.abs(dot(ray, baseBeam.normal)))));
      const normal = normalize(sub(baseBeam.normal, scale(ray, dot(baseBeam.normal, ray))));
      const foreshortening = Math.abs(dot(sub(apex, origin), normal));
      const dist = distance(baseBeam.origin, origin);
      // Prioritize bringing the CW ray inside 20° while guarding the surrounding apical sector against rib shadows.
      const cost =
        3.2 * Math.max(0, ang - 19.0) +
        0.18 * ang +
        // Prefer an in-plane slide. Otherwise the two apical windows
        // collapse to the very same skin point and receive path.
        0.6 * plane +
        1.45 * dist +
        0.95 * foreshortening;
      if (cost >= bestCost) continue;
      const transmission = (p: typeof target) =>
        relativeEchoAmplitude(evalScene, origin, normalize(sub(p, origin)), 1, 0.14, RAYLEIGH_REF_MHZ)(
          distance(origin, p),
        );
      const echo = transmission(target);
      if (echo < 0.55) continue;
      const shadow = nearby.reduce((sum, p) => sum + Math.max(0, 0.72 - transmission(p)), 0);
      const total = cost + 30 * Math.max(0, 0.8 - echo) + 10 * shadow;
      if (total < bestCost) {
        bestCost = total;
        bestSkin = skin;
      }
    }
  }
  if (!Number.isFinite(bestCost)) {
    const arOff = sub(midTarget, baseBeam.origin);
    const fwd = dot(arOff, baseBeam.forward);
    const lat = dot(arOff, baseBeam.lateral);
    return {
      control: canonical,
      minDepthCm: distance(baseBeam.origin, target) + 3,
      cursorThetaRad: Math.atan2(lat, fwd),
      gateDepthCm: Math.hypot(fwd, lat),
    };
  }
  const origin = poseFromControl(thorax, { ...canonical, ...bestSkin }).position;
  // Pass the final imaging plane through `midTarget` (keeping the <=19° green intercostal `bestSkin`)
  // so the beam stays in-plane with the AR jet core through mid-to-late diastole for robust PHT.
  const ray = normalize(sub(midTarget, origin));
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
  const finalBeam = beamFrameFromPose(poseFromControl(thorax, control));
  const arOff = sub(midTarget, finalBeam.origin);
  const fwd = dot(arOff, finalBeam.forward);
  const lat = dot(arOff, finalBeam.lateral);
  return {
    control,
    minDepthCm: distance(finalBeam.origin, target) + 3,
    cursorThetaRad: Math.atan2(lat, fwd),
    gateDepthCm: Math.hypot(fwd, lat),
  };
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
    aorticEjection: { angleDeg: best.angleDeg, signalMps: best.signalMps, diastolicAr: false },
    summary: 'CW centrado en la eyección transaórtica.',
  };
}

/** Early, mid and late diastolic frames acquired in the same 2D plane for AR jet CW alignment. */
function diastolicArFrames(cine: CineBuffer, reference: CineFrame): CineFrame[] | null {
  const matches = chamberCineRun(cine, reference, true);
  const frames: CineFrame[] = [];
  for (const fraction of [0.1, 0.32, 0.58]) {
    const found = cine.findNearestPhaseOffsetMatching((f) => {
      const { ejectionEnd } = f.acquisition.phaseMarks;
      return ejectionEnd + fraction * (0.94 - ejectionEnd);
    }, matches);
    const f = found && cine.select(found.offset);
    if (!f || found.distance > 0.1 || frames.includes(f)) return null;
    frames.push(f);
  }
  return frames;
}

/**
 * Rank whole CW rays directly along the diastolic aortic regurgitant jet core (including its AML bend
 * and registered Rodero CT tip axis) instead of systolic ejection. Falls back to systolic `aorticCwCursorFromCine`
 * when no diastolic AR jet is present (so normal cases still place the cursor cleanly over the aortic valve).
 */
export function diastolicArCwCursorFromCine(
  cine: CineBuffer,
  reference: CineFrame,
): AutoDopplerTargetResult {
  const frames = diastolicArFrames(cine, reference);
  if (!frames) return aorticCwCursorFromCine(cine, reference);
  const { lines, samples, sectorRad, depthCm } = reference.spec;
  const dr = depthCm / samples;
  const blood = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  let best:
    | { score: number; thetaRad: number; rCm: number; angleDeg: number; signalMps: number }
    | undefined;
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
      const hf = frame.scene.heart.frame;
      const diastole = {
        dx: dot(ray, hf.ex),
        dy: dot(ray, hf.ey),
        dz: dot(ray, hf.ez),
        mitral: 0,
        aorticRegurgitation: 0,
        arSpeed: 0,
      };
      // Confirm the scanline actually reaches the aortic valve / root downstream of ventricular blood.
      let rootK = -1;
      for (let k = 0; k < samples; k++) {
        const label = frame.structure[line * samples + k]!;
        if (label === Structure.AorticRoot || label === Structure.AorticValve) {
          rootK = k;
          break;
        }
      }
      if (rootK < 0) continue;
      let peak = 0,
        station = 0,
        angle = 90;
      const kMin = Math.max(0, rootK - Math.ceil(3.8 / dr));
      const kMax = Math.min(samples - 1, rootK + Math.ceil(0.6 / dr));
      for (let k = kMin; k <= kMax; k++) {
        const label = frame.structure[line * samples + k]!;
        if (!ventricularBlood(label) && label !== Structure.AorticRoot) continue;
        const r = (k + 0.5) * dr;
        const point = torsoToHeart(hf, add(frame.beam.origin, scale(ray, r)));
        diastole.mitral = 0;
        diastole.aorticRegurgitation = 0;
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
          diastole,
        );
        const arAxial = Math.abs(diastole.aorticRegurgitation);
        if (!blood.present || arAxial < 0.35) continue;
        const speed = diastole.arSpeed && diastole.arSpeed > 0.35
          ? diastole.arSpeed
          : Math.hypot(blood.vx, blood.vy, blood.vz);
        if (arAxial <= peak || !(speed > 0.35)) continue;
        peak = arAxial;
        angle = radToDeg(Math.acos(Math.min(1, arAxial / speed)));
        station = r;
      }
      if (peak >= 0.35 && angle <= 32) {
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
  if (!best) return aorticCwCursorFromCine(cine, reference);
  return {
    ok: true,
    target: 'av-cw',
    modality: 'cw',
    thetaRad: best.thetaRad,
    rCm: best.rCm,
    aorticEjection: { angleDeg: best.angleDeg, signalMps: best.signalMps, diastolicAr: true },
    summary: 'CW centrado en el chorro diastólico de insuficiencia aórtica.',
  };
}
