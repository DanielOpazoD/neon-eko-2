import { heartAnchors, type HeartPose } from '@/simulator/anatomy/heartModel';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { smoothstep } from '@/core/vec3';
import { atrialScale } from '@/simulator/anatomy/classify/atria';
import { PV_RADIUS, PV_REACH, pulmonaryVeinSegment } from '@/simulator/anatomy/pulmonaryVeins';
import type { FlowFieldParams } from './flowField';
import { fadeOut, jetProfile, jetReach, type FlowSample } from './jetProfiles';

/** Scratch for the pulmonary vein being sampled (no allocation per sample). */
const PV_SEG = new Float64Array(6);
const PV_WALL = { nx: 0, ny: 0, nz: 0, d: 0 };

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
  // D: mirrors the mitral E wave (conduit), read against the nominal beat's peak so it keeps this beat's respiratory
  // variation, in phase with mitral E; Ar: atrial contraction reversal
  const qmvMax = (p.venousReferencePeaks ?? p.flowPeaks).mitral;
  const inE = t > tm.mitralOpenS && t < tm.mitralOpenS + tm.eAccelS + tm.eDecelS + 0.02;
  const dWave = inE ? sampleTable(tables.mitralFlowMlps, phase) / qmvMax : 0;
  const inA = tm.hasAWave && t > tm.aStartS && t < tm.aEndS + 0.03;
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
  const disp = vAlong < -0.22 ? 0.12 : (p.turbulence['pulmonary-vein'] ?? 0.06);
  for (let i = 0; i < 4; i++) {
    // exact same wall-clipped segment as classify/atriaVessels.ts (decisions 143, 330, 337)
    pulmonaryVeinSegment(i, la, lr, bo, czL, rzL, PV_SEG, PV_WALL);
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
    if (along < 0 || along > L + 1.45) continue;
    const qx = dx - ux * along,
      qy = dy - uy * along,
      qz = dz - uz * along;
    const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
    const R = along <= L ? PV_RADIUS - 0.02 : PV_RADIUS - 0.02 + (along - L) * 0.55; // spreads into the atrium
    const sOut = Math.max(0, along - L);
    if (rho >= jetReach(0.84 * R, sOut)) continue;
    const prof = jetProfile(rho, 0.84 * R, sOut);
    const decay =
      (along <= L ? 1 : 1 / (1 + (along - L) / 0.72)) *
      smoothstep(0, 0.4, along) *
      fadeOut(along, L + 0.5, L + 1.45);
    const v = vAlong * prof * decay;
    out.vx += ux * v;
    out.vy += uy * v;
    out.vz += uz * v;
    out.dispersion = Math.max(out.dispersion, disp);
    out.present = 1;
  }
}
