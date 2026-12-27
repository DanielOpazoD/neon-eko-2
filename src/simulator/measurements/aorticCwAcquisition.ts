import { add, cross, distance, dot, normalize, radToDeg, scale, sub } from '@/core/vec3';
import { heartDirToTorso, heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose, heartAnchors, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { clampToIntercostal } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { sampleFlow, sampleTissueVelocity } from '@/simulator/doppler/flow-primitives/flowField';
import { aorticRegurgitantFrame } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { lvotSectionAt, ventricularBlood } from '@/simulator/doppler/lvotSection';
import { RAYLEIGH_REF_MHZ } from '@/simulator/doppler/spectral/scatteringModel';
import { TDI_CELLS } from '@/simulator/doppler/spectral/tdiGate';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectrum';
import { beamHalfWidthCm, sliceHalfWidthCm } from '@/simulator/renderer/acoustic/acoustics';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import {
  beamFrameFromPose,
  controlAimingAt,
  nudgedControl,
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

/**
 * Intercostal parasternal alignment for RVOT / pulmonary PW (`TAc pulmonar`): steps gently down
 * into the adjacent parasternal intercostal space to cut the beam–PA angle from ~43° to ~20–24°
 * while preserving a clean, well-recognized PSAX-AV plane (`viewScore >= 56`).
 */
export function focusRvotPw(
  frame: CineFrame,
  canonical: ProbeControl,
  scoreView?: (control: ProbeControl) => number,
  sceneOverride?: CineFrame['scene'],
): { control: ProbeControl; minDepthCm: number; cursorThetaRad: number; gateDepthCm: number } {
  const { flow, tables } = frame;
  const scene = sceneOverride ?? frame.scene;
  const { heart, thorax } = scene;
  const A = heartAnchors(heart);
  const phase =
    (tables.timings.pulmonaryOpenS +
      0.4 * (tables.timings.pulmonaryCloseS - tables.timings.pulmonaryOpenS)) /
    tables.rrS;
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const paStj = heartToTorso(heart.frame, {
    x: A.paStj.x,
    y: A.paStj.y,
    z: A.paStj.z + pose.pvZ,
  });
  // Match pulmonaryFlow.ts / greatVessels.ts: proximal paStj translates with pvZ while distal bifurcation paEnd is fixed.
  const paEnd = heartToTorso(heart.frame, A.paEnd);
  const aoPos = heartToTorso(heart.frame, A.avCenter);
  const paDir = normalize(sub(paEnd, paStj));
  const baseBeam = beamFrameFromPose(poseFromControl(thorax, canonical));

  const buildControl = (skin: { u: number; v: number }): ProbeControl => {
    const orig = poseFromControl(thorax, { ...canonical, ...skin }).position;
    // Keep the aortic valve centred in the sector so PSAX-AV plane/centering scores stay >= 65
    // while the inferior intercostal shift cuts the beam–PA angle from ~42° to ~20–23°.
    const fwd = normalize(sub(aoPos, orig));
    const n = normalize(sub(baseBeam.normal, scale(fwd, dot(baseBeam.normal, fwd))));
    const right = normalize(cross(n, fwd));
    return controlAimingAt(thorax, skin.u, skin.v, add(orig, scale(fwd, 10)), right, canonical.pressure);
  };

  const candidates: { ctrl: ProbeControl; ang: number; echo: number; fastCost: number }[] = [];
  const seen = new Set<string>();
  for (const dv of [0, -0.6, -1.0, -1.4, -1.8, -2.2, -2.6, -3.0, -3.4]) {
    // Reserve a short medial slide for refinement, with the same echo
    // checks through both the aortic plane and the pulmonary root.
    for (const du of [0, 0.35, 0.7, 1.05, -0.3]) {
      const skin = clampToIntercostal(thorax, canonical.u + du, canonical.v + dv, 0.15);
      const key = `${Math.round(skin.u * 10)}:${Math.round(skin.v * 10)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      if (windowFromSkin(skin.u, skin.v) !== 'parasternal') continue;
      const orig = poseFromControl(thorax, { ...canonical, ...skin }).position;
      const ray = normalize(sub(paStj, orig));
      const echo = relativeEchoAmplitude(scene, orig, ray, 1, 0.14, RAYLEIGH_REF_MHZ)(
        distance(orig, paStj),
      );
      if (echo < 0.45) continue;
      const aoEcho = relativeEchoAmplitude(
        scene,
        orig,
        normalize(sub(aoPos, orig)),
        1,
        0.14,
        RAYLEIGH_REF_MHZ,
      )(distance(orig, aoPos));
      if (aoEcho < 0.4) continue;
      const ang = radToDeg(Math.acos(Math.min(1, Math.abs(dot(ray, paDir)))));
      const fastCost = 2.5 * Math.max(0, ang - 22) + 0.4 * ang + 20 * Math.max(0, 0.9 - echo);
      candidates.push({ ctrl: buildControl(skin), ang, echo, fastCost });
    }
  }
  candidates.sort((a, b) => a.fastCost - b.fastCost);
  let bestControl = canonical;
  let bestCost = Infinity;
  const shortlist = candidates.filter(c => c.ctrl.u >= canonical.u).slice(0, scoreView ? 10 : 1);
  for (const cand of shortlist) {
    const vs = scoreView ? scoreView(cand.ctrl) : 70;
    if (scoreView && vs < 56) continue;
    const cost = cand.fastCost + 0.45 * Math.max(0, 74 - vs);
    if (cost < bestCost) {
      bestCost = cost;
      bestControl = cand.ctrl;
    }
  }
  // Place the RVOT PW gate strictly in the final imaging plane (never using 3D distance to an
  // out-of-plane PA midpoint that can land in pericardium or PA wall during early/mid systole).
  const pvDur = Math.max(0.05, tables.timings.pulmonaryCloseS - tables.timings.pulmonaryOpenS);
  const sysPhases = [0.22, 0.48, 0.74].map(
    (u) => (tables.timings.pulmonaryOpenS + u * pvDur) / tables.rrS,
  );
  const sysPoses = sysPhases.map((ph) =>
    computeHeartPose(heart, cycleStateAt(tables, ph, flow.flowPeaks)),
  );
  // Centre the sample on the accelerating stream just beyond the valve
  // (~6 mm from the annulus, 13 mm before the STJ), including when the
  // more distal main PA has dilated.
  const earlyRoot = { ...A.rvotB, z: A.rvotB.z + sysPoses[0]!.pvZ };
  function locate(control: ProbeControl) {
    const finalBeam = beamFrameFromPose(poseFromControl(thorax, control));
    const paMidFallback = add(scale(paStj, 0.75), scale(paEnd, 0.25));
    const paOffFallback = sub(paMidFallback, finalBeam.origin);
    const fwd0 = dot(paOffFallback, finalBeam.forward);
    const lat0 = dot(paOffFallback, finalBeam.lateral);
    let bestTh = Math.atan2(lat0, fwd0);
    let bestR = Math.max(2.5, Math.hypot(fwd0, lat0));
    const stjOff = sub(paStj, finalBeam.origin);
    const stjTh = Math.atan2(dot(stjOff, finalBeam.lateral), dot(stjOff, finalBeam.forward));
    const stjR = Math.hypot(dot(stjOff, finalBeam.forward), dot(stjOff, finalBeam.lateral));
    const qSample = makeSample();
    const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const hf = heart.frame;
    const isPaBlood = (
      hp: ReturnType<typeof computeHeartPose>,
      dir: { x: number; y: number; z: number },
      r: number,
      du: number,
      allowRvot = false,
    ) => {
      const pt = torsoToHeart(
        hf,
        add(add(finalBeam.origin, scale(dir, r)), scale(finalBeam.lateral, du)),
      );
      return (
        classifyHeart(heart, hp, pt.x, pt.y, pt.z, qSample) &&
        qSample.tissue === Tissue.Blood &&
        (qSample.structure === Structure.PulmonaryArtery ||
          (allowRvot && qSample.structure === Structure.Rvot))
      );
    };
    let bestGateScore = -Infinity;
    let gateAngle = Infinity;
    let bestFallbackScore = -Infinity;
    let bestCoverage = 0;
    let fbTh = bestTh;
    let fbR = bestR;
    for (let dth = -0.16; dth <= 0.161; dth += 0.015) {
      const th = stjTh + dth;
      const dir = add(scale(finalBeam.forward, Math.cos(th)), scale(finalBeam.lateral, Math.sin(th)));
      const dhx = dir.x * hf.ex.x + dir.y * hf.ex.y + dir.z * hf.ex.z;
      const dhy = dir.x * hf.ey.x + dir.y * hf.ey.y + dir.z * hf.ey.z;
      const dhz = dir.x * hf.ez.x + dir.y * hf.ez.y + dir.z * hf.ez.z;
      for (let r = Math.max(2.5, stjR - 2.3); r <= stjR + 1.81; r += 0.1) {
        let sysHits = 0;
        let clearHits = 0;
        let broadHits = 0;
        for (const hp of sysPoses) {
          if (isPaBlood(hp, dir, r, 0, false)) {
            sysHits++;
            broadHits++;
            if (
              isPaBlood(hp, dir, r - 0.25, 0, false) &&
              isPaBlood(hp, dir, r + 0.25, 0, false) &&
              isPaBlood(hp, dir, r, -0.25, false) &&
              isPaBlood(hp, dir, r, 0.25, false)
            ) {
              clearHits++;
            }
          } else if (isPaBlood(hp, dir, r, 0, true)) {
            broadHits++;
          }
        }
        if (broadHits < 2) continue;
        const ptMid = torsoToHeart(hf, add(finalBeam.origin, scale(dir, r)));
        const midStruct = sysHits >= 2 ? Structure.PulmonaryArtery : Structure.Rvot;
        sampleFlow(flow, tables, sysPoses[1]!, sysPhases[1]!, ptMid.x, ptMid.y, ptMid.z, fs, midStruct);
        const spd = Math.hypot(fs.vx, fs.vy, fs.vz);
        if (spd < 0.08) continue;
        const ax = Math.abs(fs.vx * dhx + fs.vy * dhy + fs.vz * dhz);
        const ang = radToDeg(Math.acos(Math.min(1, ax / spd)));
        // Prefer full 3-phase PA wall clearance, strong centerline axial speed, and low Doppler angle.
        const radial = sub(ptMid, earlyRoot);
        const rho = Math.sqrt(Math.max(0, dot(radial, radial) - dot(radial, A.paDir) ** 2));
        const gateScore =
          clearHits * 4.0 +
          ax * 6.0 -
          Math.max(0, ang - 20) * 0.25 -
          Math.abs(r - (stjR - 1.3)) * 1.5 - rho;
        if (sysHits === 3 && gateScore > bestGateScore) {
          bestGateScore = gateScore;
          gateAngle = ang;
          bestTh = th;
          bestR = r;
        } else if (bestGateScore === -Infinity) {
          // The sample may straddle the PA and RVOT during ejection. A
          // strong jet on two phases cannot compensate for a third in the
          // vessel wall. Compare speed and angle only at equal coverage.
          const fbScore = sysHits * 2.0 + gateScore;
          if (broadHits > bestCoverage || (broadHits === bestCoverage && fbScore > bestFallbackScore)) {
            bestCoverage = broadHits;
            bestFallbackScore = fbScore;
            fbTh = th;
            fbR = r;
          }
        }
      }
    }
    if (bestGateScore === -Infinity && bestFallbackScore > -Infinity) {
      bestTh = fbTh;
      bestR = fbR;
    }
    return {
      gate: {
        control,
        minDepthCm: Math.max(12, distance(finalBeam.origin, paStj) + 4),
        cursorThetaRad: bestTh,
        gateDepthCm: bestR,
      },
      coverage: bestGateScore > -Infinity ? sysPoses.length : bestCoverage,
      gateAngle,
    };
  }

  let best = locate(bestControl);
  const beam = beamFrameFromPose(poseFromControl(thorax, bestControl));
  const offPlane = dot(sub(paStj, beam.origin), beam.normal);
  const toward = offPlane < 0 ? 1 : -1;
  if (best.coverage < sysPoses.length) {
    // A tangential cut can lose the pulmonary lumen as the annulus
    // travels. Tilt towards the STJ, retaining the interspace and the
    // original acoustic/PSAX quality floor. Stop at the first full beat.
    for (let degrees = 1; degrees <= 3; degrees++) {
      const next = nudgedControl(bestControl, toward * degrees, 0);
      if (scoreView && scoreView(next) < 56) continue;
      const trial = locate(next);
      if (trial.coverage > best.coverage) best = trial;
      if (best.coverage === sysPoses.length) break;
    }
  } else if (Math.abs(offPlane) > 0.6 * A.paR) {
    // A tangential slice can contain blood on all three phases yet sample
    // the peripheral shear layer throughout acceleration. Move the plane
    // just inside the laminar core, retaining PSAX landmarks and coverage.
    const excess = Math.abs(offPlane) - 0.6 * A.paR;
    const tilt = Math.min(2, Math.ceil(radToDeg(Math.atan2(excess, distance(beam.origin, paStj)))));
    const next = nudgedControl(bestControl, toward * tilt, 0);
    if (!scoreView || scoreView(next) >= 60) {
      const trial = locate(next);
      if (trial.coverage === best.coverage && trial.gateAngle < best.gateAngle) best = trial;
    }
  }
  if (best.coverage === sysPoses.length && best.gateAngle > 20) {
    // The proximal stream and the main trunk diverge as the pulmonary
    // valve descends. Refine on the moving root's measured velocity, with
    // a small fan back toward the STJ and all three blood samples intact.
    for (const cand of candidates) {
      if (cand.ctrl.u >= canonical.u || cand.ang > 18 || cand.echo < 0.6) continue;
      const ctrl = nudgedControl(cand.ctrl, toward * 2, 0);
      const trial = locate(ctrl);
      if (trial.coverage !== sysPoses.length || trial.gateAngle > 20) continue;
      if (scoreView && scoreView(ctrl) < 60) continue;
      return trial.gate;
    }
  }
  return best.gate;
}

/**
 * Deterministic basal RV free-wall TDI gate locator for `rv-focused`: finds the unshadowed
 * lateral tricuspid annular chord where `RvWall` myocardium remains inside the TDI sample volume
 * (and passes through the exact gate center for valid HUD/technique tracking) with basal axial
 * velocity and minimal Doppler angle across both normal and dilated PH/HFrEF/AR hearts.
 */
export function focusRvTdiCursor(
  scene: CineFrame['scene'],
  tables: BeatTables,
  control: ProbeControl,
): { cursorThetaRad: number; gateDepthCm: number } | undefined {
  const { heart, thorax } = scene;
  const hf = heart.frame;
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  // Match spectralSampler's 16-phase cycle audit so the exact gate center guarantees >= 4/16
  // RvWall hits (preventing `placement: invalid` / undefined `peakFlowStructure` in HUD).
  const poses16 = Array.from({ length: 16 }, (_, k) =>
    computeHeartPose(heart, cycleStateAt(tables, k / 16)),
  );
  const sysPh =
    (tables.timings.ejectionStartS +
      0.45 * Math.max(0.05, tables.timings.ejectionEndS - tables.timings.ejectionStartS)) /
    tables.rrS;
  const sysPose = computeHeartPose(heart, cycleStateAt(tables, sysPh));
  const ivrt = (tables.timings.pulmonaryCloseS + tables.timings.tricuspidOpenS) / (2 * tables.rrS);
  const stroke = [poses16[0]!, sysPose, computeHeartPose(heart, cycleStateAt(tables, ivrt))];
  const evalScene = { ...scene, heartPose: sysPose };
  const qSample = makeSample();
  let bestScore = -Infinity;
  let best: { cursorThetaRad: number; gateDepthCm: number } | undefined;
  let fallbackScore = -Infinity;
  let fallback: { cursorThetaRad: number; gateDepthCm: number } | undefined;
  for (let th = -0.5; th <= -0.18; th += 0.015) {
    const dir = add(scale(beam.forward, Math.cos(th)), scale(beam.lateral, Math.sin(th)));
    const across = sub(scale(beam.lateral, Math.cos(th)), scale(beam.forward, Math.sin(th)));
    const offsets = [scale(dir, 0.2), scale(dir, -0.2), scale(across, 0.2), scale(across, -0.2)];
    const dhx = dir.x * hf.ex.x + dir.y * hf.ex.y + dir.z * hf.ex.z;
    const dhy = dir.x * hf.ey.x + dir.y * hf.ey.y + dir.z * hf.ey.z;
    const dhz = dir.x * hf.ez.x + dir.y * hf.ez.y + dir.z * hf.ez.z;
    const acc = relativeEchoAmplitude(evalScene, beam.origin, dir, 1, 0.14, RAYLEIGH_REF_MHZ);
    for (let r = 9.0; r <= 14.0; r += 0.2) {
      const echo = acc(r);
      if (echo < 0.45) continue;
      let c16 = 0;
      let centerMask = 0;
      const center = add(beam.origin, scale(dir, r));
      const ptSys = torsoToHeart(hf, center);
      for (let pi = 0; pi < 16; pi++) {
        if (
          classifyHeart(heart, poses16[pi]!, ptSys.x, ptSys.y, ptSys.z, qSample) &&
          qSample.structure === Structure.RvWall &&
          qSample.tissue === Tissue.Myocardium
        ) {
          c16++;
          centerMask |= 1 << pi;
        }
      }
      if (c16 < 4) continue;
      let b16 = c16;
      for (let pi = 0; pi < 16; pi++) {
        if (centerMask & (1 << pi)) continue;
        const hp = poses16[pi]!;
        let hit = false;
        for (let dr = -0.3; dr <= 0.301 && !hit; dr += 0.15) {
          for (let du = -0.25; du <= 0.251 && !hit; du += 0.25) {
            if (dr === 0 && du === 0) continue;
            const pt = torsoToHeart(
              hf,
              add(add(beam.origin, scale(dir, r + dr)), scale(beam.lateral, du)),
            );
            if (
              classifyHeart(heart, hp, pt.x, pt.y, pt.z, qSample) &&
              qSample.structure === Structure.RvWall &&
              qSample.tissue === Tissue.Myocardium
            ) {
              hit = true;
            }
          }
        }
        if (hit) b16++;
      }
      if (b16 < 9) continue;
      const tv = sampleTissueVelocity(
        heart,
        tables,
        sysPh,
        ptSys.x,
        ptSys.y,
        ptSys.z,
        Structure.RvWall,
        sysPose.swingX,
      );
      const spd = Math.hypot(tv.vx, tv.vy, tv.vz);
      if (spd < 0.02) continue;
      const ax = Math.abs(tv.vx * dhx + tv.vy * dhy + tv.vz * dhz);
      const ang = radToDeg(Math.acos(Math.min(1, ax / spd)));
      // Two candidates with equal full-beat coverage can have very different
      // support at S′. Weight the fraction still on the RV wall under ±2 mm
      // placement errors as one extra phase, keeping the same fixed cursor.
      const onWall = (p: typeof ptSys) =>
        classifyHeart(heart, sysPose, p.x, p.y, p.z, qSample) &&
        qSample.structure === Structure.RvWall && qSample.tissue === Tissue.Myocardium;
      let supported = onWall(ptSys) ? 1 : 0;
      for (const delta of offsets) if (onWall(torsoToHeart(hf, add(center, delta)))) supported++;
      // The coarse search above admits an isolated hit beyond the actual
      // beam. Check its receiver cells at both ends of the stroke. As the
      // free wall descends, the lateral RA wall just above the same hinge
      // also carries its longitudinal motion. Keep the cursor fixed.
      const spansStroke = stroke.every(pose => TDI_CELLS.some(cell => {
        const depth = r + cell.r.mean * DEFAULT_SPECTRAL.gateLengthCm;
        const u = cell.u.mean * beamHalfWidthCm(depth, DEFAULT_ACQUISITION.focusCm);
        const v = cell.v.mean * sliceHalfWidthCm(depth);
        const pt = torsoToHeart(hf,
          add(add(beam.origin, scale(dir, depth)), add(scale(across, u), scale(beam.normal, v))));
        return classifyHeart(heart, pose, pt.x, pt.y, pt.z, qSample) &&
          qSample.tissue === Tissue.Myocardium &&
          (qSample.structure === Structure.RvWall || qSample.structure === Structure.RaWall);
      }));
      // The sample volume follows the wall over the stroke even when
      // the exact centre leaves it during descent. Once the centre has
      // half a beat of support, favour axial alignment over additional
      // centre hits in diastole. Keep the full-beat volume checks above.
      const score =
        Math.min(b16, 15) * 3.0 + (spansStroke ? 16 : 0) +
        Math.min(c16, poses16.length / 2) + supported / (1 + offsets.length) +
        ax * 220.0 -
        Math.max(0, ang - 19.5) * 2.0 -
        0.12 * ang +
        echo * 3.5;
      if (c16 >= 5 || spansStroke) {
        if (score > bestScore) {
          bestScore = score;
          best = { cursorThetaRad: th, gateDepthCm: r };
        }
      } else if (score > fallbackScore) {
        fallbackScore = score;
        fallback = { cursorThetaRad: th, gateDepthCm: r };
      }
    }
  }
  return best ?? fallback;
}

/**
 * Deterministic basal mitral annular TDI gate locator for `a4c` (septal or lateral): scans the
 * exact 16-phase cardiac cycle so dilated/remodeled ventricles (e.g. HFrEF where the basal septum
 * sits at ~12.5 cm rather than 10.9 cm) keep the TDI sample volume locked squarely inside basal
 * myocardium across the entire beat with minimal Doppler angle and zero dropout.
 */
export function focusA4cTdiCursor(
  scene: CineFrame['scene'],
  tables: BeatTables,
  control: ProbeControl,
  side: 'septal' | 'lateral',
): { cursorThetaRad: number; gateDepthCm: number } | undefined {
  const { heart, thorax } = scene;
  const hf = heart.frame;
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  const targetStruct = side === 'septal' ? Structure.LvWallSeptal : Structure.LvWallLateral;
  const poses16 = Array.from({ length: 16 }, (_, k) =>
    computeHeartPose(heart, cycleStateAt(tables, k / 16)),
  );
  const ePh = Math.min(0.92, (tables.timings.mitralOpenS + 0.85 * tables.timings.eAccelS) / tables.rrS);
  const ePose = computeHeartPose(heart, cycleStateAt(tables, ePh));
  const evalScene = { ...scene, heartPose: ePose };
  const qSample = makeSample();
  const thMin = side === 'septal' ? -0.28 : 0.08;
  const thMax = side === 'septal' ? -0.04 : 0.36;
  let bestScore = -Infinity;
  let best: { cursorThetaRad: number; gateDepthCm: number } | undefined;
  let fallbackScore = -Infinity;
  let fallback: { cursorThetaRad: number; gateDepthCm: number } | undefined;
  for (let th = thMin; th <= thMax; th += 0.015) {
    const dir = add(scale(beam.forward, Math.cos(th)), scale(beam.lateral, Math.sin(th)));
    const dhx = dir.x * hf.ex.x + dir.y * hf.ex.y + dir.z * hf.ex.z;
    const dhy = dir.x * hf.ey.x + dir.y * hf.ey.y + dir.z * hf.ey.z;
    const dhz = dir.x * hf.ez.x + dir.y * hf.ez.y + dir.z * hf.ez.z;
    const acc = relativeEchoAmplitude(evalScene, beam.origin, dir, 1, 0.14, RAYLEIGH_REF_MHZ);
    for (let r = 8.5; r <= 14.5; r += 0.2) {
      const echo = acc(r);
      if (echo < 0.4) continue;
      let c16 = 0;
      let centerMask = 0;
      for (let pi = 0; pi < 16; pi++) {
        const pt0 = torsoToHeart(hf, add(beam.origin, scale(dir, r)));
        if (
          classifyHeart(heart, poses16[pi]!, pt0.x, pt0.y, pt0.z, qSample) &&
          qSample.structure === targetStruct &&
          qSample.tissue === Tissue.Myocardium
        ) {
          c16++;
          centerMask |= 1 << pi;
        }
      }
      if (c16 < 5) continue;
      let b16 = c16;
      for (let pi = 0; pi < 16; pi++) {
        if (centerMask & (1 << pi)) continue;
        const hp = poses16[pi]!;
        let hit = false;
        for (let dr = -0.25; dr <= 0.251 && !hit; dr += 0.125) {
          for (let du = -0.2; du <= 0.201 && !hit; du += 0.2) {
            if (dr === 0 && du === 0) continue;
            const pt = torsoToHeart(
              hf,
              add(add(beam.origin, scale(dir, r + dr)), scale(beam.lateral, du)),
            );
            if (
              classifyHeart(heart, hp, pt.x, pt.y, pt.z, qSample) &&
              qSample.structure === targetStruct &&
              qSample.tissue === Tissue.Myocardium
            ) {
              hit = true;
            }
          }
        }
        if (hit) b16++;
      }
      if (b16 < 11) continue;
      const ptE = torsoToHeart(hf, add(beam.origin, scale(dir, r)));
      // Keep gate in the basal third near the mitral annulus (avoid mid-septal / mid-lateral tapering)
      if (ptE.z > heart.lv.lengthCm * 0.38) continue;
      const tv = sampleTissueVelocity(
        heart,
        tables,
        ePh,
        ptE.x,
        ptE.y,
        ptE.z,
        targetStruct,
        ePose.swingX,
      );
      const spd = Math.hypot(tv.vx, tv.vy, tv.vz);
      if (spd < 0.015) continue;
      const ax = Math.abs(tv.vx * dhx + tv.vy * dhy + tv.vz * dhz);
      // The annular target is longitudinal. Radial recoil can align a more
      // apical cell with the beam for one instant. Require alignment with
      // the LV long axis as well as with the local tissue velocity.
      const ang = radToDeg(Math.acos(Math.min(1, ax / spd, Math.abs(dhz))));
      // Strongly prioritize 15-16/16 full-cycle wall continuity alongside high basal e' velocity and <=18° alignment
      const score =
        b16 * 8.0 +
        c16 * 3.0 +
        ax * 220.0 -
        Math.max(0, ang - 18.0) * 2.5 -
        0.15 * ang +
        echo * 3.0;
      if (b16 >= 14 && c16 >= 10) {
        if (score > bestScore) {
          bestScore = score;
          best = { cursorThetaRad: th, gateDepthCm: r };
        }
      } else if (score > fallbackScore) {
        fallbackScore = score;
        fallback = { cursorThetaRad: th, gateDepthCm: r };
      }
    }
  }
  return best ?? fallback;
}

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
