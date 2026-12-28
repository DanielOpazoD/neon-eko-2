import { heartAnchors, type HeartPose } from '@/simulator/anatomy/heartModel';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { smoothstep } from '@/core/vec3';
import { atrialScale } from '@/simulator/anatomy/classify/atria';
import { PV_OSTIUM_FLARE_CM, PV_RADIUS, PV_REACH, pulmonaryVeinSegment } from '@/simulator/anatomy/pulmonaryVeins';
import type { FlowFieldParams } from './flowField';
import { fadeOut, jetProfile, jetReach, type FlowSample } from './jetProfiles';

/** Scratch for the pulmonary vein being sampled (no allocation per sample). */
const PV_SEG = new Float64Array(6);
const PV_WALL = { nx: 0, ny: 0, nz: 0, d: 0 };
const inferiorOpenings = new WeakMap<HeartPose, Float64Array>();
const mouth = makeSample();

// The inferior veins' geometric anchors can lie over a centimetre inside the
// atrial reservoir. Locate the actual end of each tube once per moving pose.
function inferiorTubeLength(p: FlowFieldParams, hp: HeartPose, i: number, length: number): number {
  let lengths = inferiorOpenings.get(hp);
  if (!lengths) {
    lengths = new Float64Array(2).fill(NaN);
    inferiorOpenings.set(hp, lengths);
  }
  const known = lengths[i - 2]!;
  if (Number.isFinite(known)) return known;
  let lo = 0, hi = 1;
  for (let k = 0; k < 7; k++) {
    const t = (lo + hi) / 2;
    const x = PV_SEG[3]! + (PV_SEG[0]! - PV_SEG[3]!) * t + hp.swingX;
    const y = PV_SEG[4]! + (PV_SEG[1]! - PV_SEG[4]!) * t;
    const z = PV_SEG[5]! + (PV_SEG[2]! - PV_SEG[5]!) * t;
    if (classifyHeart(p.heart, hp, x, y, z, mouth) && mouth.structure === Structure.LaCavity) hi = t;
    else lo = t;
  }
  // The oblique wall opens about half a radius before the axis enters LA.
  // Start decelerating at the upstream rim of the rounded venous sleeve.
  const flare = p.heart.atrialVolumeReference || p.heart.calibratingChambers ? 0 : PV_OSTIUM_FLARE_CM;
  const tube = Math.max(0, length * hi - 0.5 * PV_RADIUS - flare);
  lengths[i - 2] = tube;
  return tube;
}

/** Pulmonary venous flow in the four vein stubs and their ostia (geometry mirrors heartModel's veins). */
export function samplePulmonaryVeins(
  p: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  out: FlowSample,
): void {
  if (p.enabled['pulmonary-vein'] === false) return;
  const pv = p.pulmonaryVeins;
  const la = pv.laCenter,
    lr = pv.laR;
  // quick reject: far from the atrium's sides and back
  if (y > la.y + lr.y * 0.3 + PV_REACH || Math.abs(x - la.x) > lr.x + PV_REACH + 1) return;
  const zTop = la.z - lr.z;
  const zBottom = hp.zAnn + 0.25;
  const czL = (zTop + zBottom) / 2;
  const tm = tables.timings;
  const t = phase * tables.rrS;
  // S: during ventricular systole (annular descent pulls blood into the LA; reverses in severe MR)
  const uS = (t - tm.ejectionStartS + 0.03) / (tm.ejectionEndS - tm.ejectionStartS + 0.08);
  const sWave = uS > 0 && uS < 1 ? Math.pow(Math.sin(Math.PI * uS), 0.9) : 0;
  // D: mirrors the mitral E wave (conduit), read against the nominal beat's E-wave peak so it keeps this beat's
  // respiratory variation in phase with mitral E without being damped when A > E (e.g. impaired relaxation in severe AS).
  const refPeaks = p.venousReferencePeaks ?? p.flowPeaks;
  const qmvMax = refPeaks.mitral;
  const qmvE = refPeaks.mitralE ?? 0;
  const qmvRef = qmvE > 1e-3 && qmvE < 0.98 * qmvMax ? qmvE : qmvMax;
  const inE = t > tm.mitralOpenS && t < tm.mitralOpenS + tm.eAccelS + tm.eDecelS + 0.02;
  const inA = tm.hasAWave && t > tm.aStartS && t < tm.aEndS + 0.03;
  const dWave = inE ? sampleTable(tables.mitralFlowMlps, phase) / (inA ? qmvMax : qmvRef) : 0;
  const arWave = inA ? Math.sin((Math.PI * (t - tm.aStartS)) / (tm.aEndS + 0.03 - tm.aStartS)) : 0;
  const vAlong = pv.sMps * sWave + pv.dMps * dWave - pv.arMps * arWave; // + = into the LA, − = reversal
  if (Math.abs(vAlong) < 0.02) return;
  const rzL = (zBottom - zTop) / 2;
  const bo = atrialScale(hp.laBooster, pv.laReservoir, hp.state.contraction);
  const A = heartAnchors(p.heart);
  PV_WALL.nx = A.laPostN.x;
  PV_WALL.ny = A.laPostN.y;
  PV_WALL.nz = A.laPostN.z;
  PV_WALL.d = A.laPostD;
  const compression = 1 - 1 / (1 + 2 * p.heart.anatomy.pericardium.effusionCm);
  const atrialRef = Boolean(p.heart.atrialVolumeReference);
  const disp = vAlong < -0.22 ? 0.12 : (p.turbulence['pulmonary-vein'] ?? 0.06);
  for (let i = 0; i < 4; i++) {
    // exact same wall-clipped segment as classify/atria.ts & atriaVessels.ts (decisions 143, 330, 337)
    pulmonaryVeinSegment(i, la, lr, bo, czL, rzL, PV_SEG, PV_WALL, atrialRef, compression);
    const ox = PV_SEG[0]!,
      oy = PV_SEG[1]!,
      oz = PV_SEG[2]!;
    const ex = PV_SEG[3]!,
      ey = PV_SEG[4]!,
      ez = PV_SEG[5]!;
    // vein axis from the distal end toward the ostium, extended 1.45 cm smoothly into the LA roof
    const ax = ox - ex,
      ay = oy - ey,
      az = oz - ez;
    const L = Math.hypot(ax, ay, az);
    const ux = ax / L,
      uy = ay / L,
      uz = az / L;
    const dx = x - ex,
      dy = y - ey,
      dz = z - ez;
    const along = dx * ux + dy * uy + dz * uz;
    if (i === 0) {
      // The RUPV turns around the septum into the reservoir. The flow
      // through the mouth retains part of the posterior component.
      const mouthX = 0.18, mouthY = 0.36 * uy;
      let wTube = 0;
      if (along >= 0 && along <= L) {
        const qx = dx - ux * along,
          qy = dy - uy * along,
          qz = dz - uz * along;
        const rhoTube = Math.sqrt(qx * qx + qy * qy + qz * qz);
        const rTube = PV_RADIUS - 0.02;
        if (rhoTube < jetReach(0.84 * rTube, 0)) {
          wTube = jetProfile(rhoTube, 0.84 * rTube, 0) * smoothstep(0, 0.4, along);
        }
      }
      let wPlume = 0;
      const sZ = z - oz;
      if (sZ >= -0.35 && sZ <= 1.45) {
        const sOut = Math.max(0, sZ);
        const cx = ox + mouthX * sOut;
        const cy = oy + mouthY * sOut;
        const rhoPlume = Math.hypot(x - cx, y - cy);
        const rPlume = PV_RADIUS - 0.02 + Math.max(0, sOut - PV_OSTIUM_FLARE_CM) * 0.55;
        if (rhoPlume < jetReach(0.84 * rPlume, sOut)) {
          // Preserve the ostial flux as the right superior vein opens into
          // the atrium. A full-strength expanding column overstates the
          // systolic return in a transverse cut just beyond the sleeve.
          const coreDecay = ((PV_RADIUS - 0.02) / rPlume) ** 2;
          wPlume =
            jetProfile(rhoPlume, 0.84 * rPlume, sOut) *
            coreDecay *
            smoothstep(-0.35, -0.05, sZ) *
            fadeOut(sOut, 0.65, 1.45);
        }
      }
      if (wPlume <= 0 && wTube <= 0) continue;
      const turn = smoothstep(-0.8, -0.12, sZ);
      const tx = ux * (1 - turn) + mouthX * turn,
        ty = uy * (1 - turn) + mouthY * turn,
        tz = uz * (1 - turn) + turn;
      const v = vAlong * Math.max(wTube, wPlume) / Math.hypot(tx, ty, tz);
      out.vx += tx * v;
      out.vy += ty * v;
      out.vz += tz * v;
      out.dispersion = Math.max(out.dispersion, disp);
      out.present = 1;
      continue;
    }
    if (along < 0 || along > L + 1.45) continue;
    const qx = dx - ux * along,
      qy = dy - uy * along,
      qz = dz - uz * along;
    const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
    // Decelerate as the cross section expands into the reservoir. Extending
    // the full-speed inferior stub to its anchor painted a free dot in PLAX.
    const tube = i >= 2 ? inferiorTubeLength(p, hp, i, L) : L;
    const sOut = Math.max(0, along - tube);
    if (sOut >= 1.45) continue;
    const rHalf = PV_RADIUS + sOut * 0.462;
    if (rho >= jetReach(rHalf, sOut)) continue;
    const prof = jetProfile(rho, rHalf, sOut);
    const decay =
      (i >= 2 ? (PV_RADIUS / rHalf) ** 2 : 1 / (1 + sOut / 0.72)) *
      smoothstep(0, 0.4, along) *
      fadeOut(sOut, 0.5, 1.45);
    const v = vAlong * prof * decay;
    out.vx += ux * v;
    out.vy += uy * v;
    out.vz += uz * v;
    out.dispersion = Math.max(out.dispersion, disp);
    out.present = 1;
  }
}
