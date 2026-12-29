import { heartAnchors, type HeartPose } from '@/simulator/anatomy/heartModel';
import {
  RVOT_INWARD_A,
  RVOT_INWARD_M,
  RVOT_RADIAL_A,
  RVOT_RADIAL_M,
  rvotContractionScale,
} from '@/simulator/anatomy/classify/rightVentricle';
import { rvRadialState } from '@/simulator/anatomy/rv';
import { Structure } from '@/simulator/anatomy/tissue';
import { meanPulmonaryPressureMmHg } from '@/simulator/cardiac-cycle/cycleState';
import { sampleTable, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { lerp, smoothstep } from '@/core/vec3';
import type { FlowFieldParams } from './flowField';
import {
  convergenceWeight,
  fadeOut,
  FAST_JET_SHEAR,
  freeJetCentreline,
  jetProfile,
  type FlowSample,
} from './jetProfiles';

/**
 * Pulsatile profile with a unit disk average. In s = (rho / R)², a descending
 * smoothstep has integral (lo + hi) / 2. The low-flow core and wall layers
 * have areas .42 and .93. Their weights preserve a 4/3 centreline. As bulk
 * velocity rises a flatter systolic plug replaces the core, also with unit
 * integral. Both vanish at the lumen wall.
 */
export function pulmonaryVelocityProfile(relativeRadius: number, blunting = 1): number {
  if (!(relativeRadius < 1)) return 0;
  const r = Math.max(0, relativeRadius);
  const s = r * r;
  const shell = (1 - (4 / 3) * 0.42) / (0.93 - 0.42);
  const core = (4 / 3 - shell) * (1 - smoothstep(0.35, 0.49, s)) +
    shell * (1 - smoothstep(0.86, 1, s));
  const plug = (33 / 32) * (1 - s ** 32);
  return plug + Math.max(0, Math.min(1, blunting)) * (core - plug);
}
const RVOT_INLET_FADE_CM = 2.2;

/**
 * Accumulator for smooth junction-blended evaluation across the 6-segment RVOT → PA tree
 * (zero per-sample heap allocation).
 */
const ACC = {
  wSum: 0,
  vxSum: 0,
  vySum: 0,
  vzSum: 0,
  dispMax: 0,
  blunting: 1,
  branchWeight: 1,
};

function accumulateSegment(
  x: number,
  y: number,
  z: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  rEffA: number,
  rLumB: number,
  flowMlps: number,
  baseDisp: number,
  dilatedDisp: number,
  segment: 'inlet' | 'outlet' | 'root' | 'trunk' | 'branch',
  outlet?: { x: number; y: number; z: number },
  rLumA = rEffA,
): void {
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const L2 = dx * dx + dy * dy + dz * dz;
  if (L2 < 1e-8) return;
  const L = Math.sqrt(L2);
  let ux = dx / L;
  let uy = dy / L;
  let uz = dz / L;

  const px = x - ax;
  const py = y - ay;
  const pz = z - az;
  const t = px * ux + py * uy + pz * uz;

  let axialFade = 1;
  let u = 0;
  let rho = 0;
  let rLum = rLumA;
  let rEff = rEffA;

  if (segment === 'inlet' && t < 0) {
    if (t <= -RVOT_INLET_FADE_CM) return;
    const up = -t;
    axialFade = smoothstep(-RVOT_INLET_FADE_CM, 0, t);
    const qx = px - ux * t;
    const qy = py - uy * t;
    const qz = pz - uz * t;
    rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
    const widen = 1 + 0.25 * up;
    rLum = rLumA * widen;
    rEff = rLum;
  } else {
    const rMax = Math.max(rLumA, rLumB);
    if (t < -rMax * 1.15 || t > L + rMax * 1.15) return;
    const tc = t < 0 ? 0 : t > L ? L : t;
    u = tc / L;
    const qx = px - ux * tc;
    const qy = py - uy * tc;
    const qz = pz - uz * tc;
    rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
    rLum = rLumA + (rLumB - rLumA) * u;
    rEff = rLum;
    if (segment === 'root') {
      // The vena contracta persists farther into dilated sinuses. Expand
      // smoothly from the orifice to the full trunk, inside the wall.
      const expansion = smoothstep(0.1, 0.3, rLumB - rEffA);
      const fraction = smoothstep(0.06 + 0.14 * expansion, 0.64 + 0.3 * expansion, u);
      rEff = Math.min(rLum, rEffA + (rLumB - rEffA) * fraction);
    }
  }

  const dNorm = rho / Math.max(0.15, rLum);
  if (dNorm >= 1) return;

  const rNorm = rho / rEff;
  // The muscular inlet has a broad moving shear layer. Let it flatten
  // toward the pulmonary annulus. Both profiles have unit disk average.
  const developing = segment === 'inlet' ? 1 : segment === 'outlet' ? 1 - smoothstep(0, 0.6, u) : 0;
  const plug = pulmonaryVelocityProfile(rNorm, ACC.blunting);
  const lateral = outlet ? (px - ux * t) / rLum : 0;
  // Carry more momentum around the outside of the bend. The odd lateral
  // term integrates to zero on each disk and fades before the annulus.
  const skew = segment === 'inlet' ? 1 - 0.7 * lateral * (1 - smoothstep(0.55, 0.95, u)) : 1;
  const prof = developing > 0
    ? (plug + developing * ((9 / 8) * (1 - rNorm ** 16) - plug)) * axialFade * skew
    : plug;
  if (prof <= 0) return;

  const areaCm2 = Math.PI * rEff * rEff;
  const speed = (flowMlps / areaCm2 / 100) * prof;

  // Reduce the weight of rounded end caps at joins. The overlapping
  // branch caps must not dilute the trunk upstream of the bifurcation.
  const clearance = 1 - dNorm;
  const cap = outlet ? 1 : 1 - smoothstep(0, 0.6 * rLum, Math.max(-t, t - L));
  const w = ACC.branchWeight * clearance * clearance * clearance * cap;
  if (w <= 0) return;
  if (segment === 'trunk') {
    // Confine the turn to the last fifth of a radius. A longer overlap
    // loses axial flux from the distal trunk, especially in dilated PAs.
    ACC.branchWeight = 1 - smoothstep(0, 0.2 * rLum, L - t) * (1 - smoothstep(0.99, 1, dNorm));
  }
  ACC.wSum += w;
  if (outlet) {
    // Ejection is directed at the pulmonary valve across the broad
    // infundibulum. Retain the moving tract's bend, aligning fully at
    // the annulus. This rotation is independent of the insonation beam.
    // Inner-bend streamlines on the septal side stay tangent to the
    // muscular tract longer than the flow along the outer radius.
    const inner = smoothstep(-0.12, 0.33, lateral);
    const turn = (segment === 'inlet' ? 0.875 : 0.875 + 0.125 * smoothstep(0, L, t))
      * (1 - developing * inner);
    ux += turn * (outlet.x - ux);
    uy += turn * (outlet.y - uy);
    uz += turn * (outlet.z - uz);
    const len = Math.sqrt(ux * ux + uy * uy + uz * uz);
    ux /= len;
    uy /= len;
    uz /= len;
  }
  ACC.vxSum += w * ux * speed;
  ACC.vySum += w * uy * speed;
  ACC.vzSum += w * uz * speed;
  const wallShear = 0.06 * smoothstep(0.62, 1.0, rNorm);
  ACC.dispMax = Math.max(ACC.dispMax, baseDisp + wallShear + dilatedDisp);
}

/**
 * Mass-conserving systolic flow through the anatomical RVOT infundibulum (`rvotA → rvotM → rvotB`),
 * pulmonary root (`rvotB → paStj`), main pulmonary artery trunk (`paStj → paEnd`), and right/left
 * pulmonary artery branches (`paEnd → rpaEnd`, `paEnd → lpaEnd`), mirroring `classifyRightVentricle.ts`
 * and `greatVessels.ts` geometry with the same moving pulmonary base (`hp.pvZ`).
 */
export function samplePulmonarySystolicFlow(
  p: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  out: FlowSample,
): void {
  if (p.enabled['rvot'] === false) return;
  const qpv = sampleTable(tables.pulmonaryFlowMlps, phase);
  if (qpv <= 0) return;

  const A = heartAnchors(p.heart);
  const pvZ = hp.pvZ;
  const s = hp.state.contraction;
  const sEff = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, s) * A.rvRadialScale;
  const cA = rvotContractionScale(sEff, RVOT_INWARD_A);
  const cM = rvotContractionScale(sEff, RVOT_INWARD_M);
  const kA = rvotContractionScale(sEff, RVOT_RADIAL_A);
  const kM = rvotContractionScale(sEff, RVOT_RADIAL_M);
  const baseDisp = p.turbulence['rvot'] ?? 0.04;
  // Mild systolic swirling dispersion in dilated pulmonary trunks (e.g. pulmonary hypertension)
  const dilatedDisp = 0.12 * smoothstep(1.25, 1.65, A.paR);

  // Area-proportional flow split at the PA bifurcation.
  const rpaA = A.rpaR * A.rpaR;
  const lpaA = A.lpaR * A.lpaR;
  const rpaShare = rpaA / Math.max(1e-6, rpaA + lpaA);

  ACC.wSum = 0;
  ACC.branchWeight = 1;
  ACC.vxSum = 0;
  ACC.vySum = 0;
  ACC.vzSum = 0;
  ACC.dispMax = 0;
  // Flow accelerates across the RVOT / leaflet orifice. The orifice
  // is bounded by the infundibulum even in a dilated pulmonary trunk.
  const dilation = smoothstep(0.06, 0.3, A.paR - A.rvotR);
  const root = Math.min(A.rvotR, 0.5 * (A.pvR + A.rvotR));
  ACC.blunting = 0;

  // 1. Proximal RVOT infundibulum (rvotA → rvotM, contracting homogeneously with anterior RV wall & moving with pvZ)
  accumulateSegment(
    x,
    y,
    z,
    A.rvotA.x * cA,
    A.rvotA.y * cA,
    A.rvotA.z + pvZ,
    A.rvotM.x * cM,
    A.rvotM.y * cM,
    A.rvotM.z + pvZ,
    A.rvotRa * kA,
    A.rvotRm * kM,
    qpv,
    baseDisp,
    0,
    'inlet',
    A.paDir,
  );

  // 2. Distal RVOT to pulmonary valve plane (rvotM → rvotB, moving with pvZ)
  accumulateSegment(
    x,
    y,
    z,
    A.rvotM.x * cM,
    A.rvotM.y * cM,
    A.rvotM.z + pvZ,
    A.rvotB.x,
    A.rvotB.y,
    A.rvotB.z + pvZ,
    A.rvotRm * kM,
    root,
    qpv,
    baseDisp,
    0,
    'outlet',
    A.paDir,
  );

  // 3. Pulmonary root / sinuses (rvotB → paStj, moving with pvZ)
  accumulateSegment(
    x,
    y,
    z,
    A.rvotB.x,
    A.rvotB.y,
    A.rvotB.z + pvZ,
    A.paStj.x,
    A.paStj.y,
    A.paStj.z + pvZ,
    root,
    A.paR,
    qpv,
    baseDisp,
    dilatedDisp + 0.15 * dilation,
    'root',
    undefined,
    A.paRootR,
  );

  // The developed flow in the trunk and both branches flattens with
  // rising velocity. All three share the same area-normalised profile.
  const bulk = qpv / (100 * Math.PI * A.paR * A.paR);
  ACC.blunting = 1 - smoothstep(0.49, 0.77, bulk);

  // 4. Main pulmonary artery trunk (paStj + pvZ → fixed bifurcation paEnd)
  accumulateSegment(
    x,
    y,
    z,
    A.paStj.x,
    A.paStj.y,
    A.paStj.z + pvZ,
    A.paEnd.x,
    A.paEnd.y,
    A.paEnd.z,
    A.paR,
    A.paR,
    qpv,
    baseDisp,
    dilatedDisp,
    'trunk',
  );

  // 5. Right pulmonary artery (paEnd → rpaEnd, passing beneath the aortic arch)
  accumulateSegment(
    x,
    y,
    z,
    A.paEnd.x,
    A.paEnd.y,
    A.paEnd.z,
    A.rpaEnd.x,
    A.rpaEnd.y,
    A.rpaEnd.z,
    A.rpaR,
    A.rpaR,
    qpv * rpaShare,
    baseDisp,
    dilatedDisp * 0.6,
    'branch',
  );

  // 6. Left pulmonary artery (paEnd → lpaEnd)
  accumulateSegment(
    x,
    y,
    z,
    A.paEnd.x,
    A.paEnd.y,
    A.paEnd.z,
    A.lpaEnd.x,
    A.lpaEnd.y,
    A.lpaEnd.z,
    A.lpaR,
    A.lpaR,
    qpv * (1 - rpaShare),
    baseDisp,
    dilatedDisp * 0.6,
    'branch',
  );

  if (ACC.wSum > 0) {
    const invW = 1 / ACC.wSum;
    out.vx += ACC.vxSum * invW;
    out.vy += ACC.vySum * invW;
    out.vz += ACC.vzSum * invW;
    out.dispersion = Math.max(out.dispersion, ACC.dispMax);
    out.present = 1;
  }
}

const PR_RISE_S = 0.024;

/**
 * Instantaneous diastolic pulmonary regurgitation (PR) jet velocity (m/s) derived from pulmonary
 * arterial mean/diastolic pressure (`mPAP = 0.61·PASP + 2`, `PADP = RAP + 0.4·(PASP − RAP)`) minus
 * right atrial / RV diastolic pressure via the Bernoulli / Masuyama relation.
 * Strictly zero during RV systolic ejection (`pulmonaryOpenS .. pulmonaryCloseS`).
 */
export function pulmonaryRegurgitationVelocityMps(
  paspMmHg: number,
  rapMmHg: number,
  tables: BeatTables,
  phase: number,
): number {
  const tm = tables.timings;
  const rr = tables.rrS;
  const t = (((phase % 1) + 1) % 1) * rr;
  const dtSinceClose = (((t - tm.pulmonaryCloseS) % rr) + rr) % rr;
  const diaDur = (((tm.pulmonaryOpenS - tm.pulmonaryCloseS) % rr) + rr) % rr;
  if (diaDur <= 0.04 || dtSinceClose >= diaDur) return 0;

  const mPap = meanPulmonaryPressureMmHg(paspMmHg);
  const padp = rapMmHg + Math.max(0, paspMmHg - rapMmHg) * 0.4;
  const vEarly = Math.sqrt(Math.max(0, (mPap - rapMmHg) / 4));
  const vEnd = Math.sqrt(Math.max(0, (padp - rapMmHg) / 4));
  if (vEarly <= 0.05) return 0;

  const u = dtSinceClose / diaDur;
  const phSev = smoothstep(32, 65, paspMmHg);
  // Early-to-end diastolic pressure decay; normal physiologic trace PR tapers faster in late diastole
  const decay = Math.exp(-u / (0.28 + 0.22 * phSev));
  const vRaw = vEnd + (vEarly - vEnd) * decay;
  const traceTaper = phSev >= 0.5 ? 1 : (0.55 + 0.45 * Math.exp(-u / 0.35)) * (0.72 + 0.28 * phSev);
  const envelope =
    smoothstep(0, PR_RISE_S, dtSinceClose) * fadeOut(dtSinceClose, diaDur - 0.022, diaDur);
  return vRaw * traceTaper * envelope;
}

/**
 * Diastolic pulmonary regurgitation (PR) jet into the subpulmonary RVOT (`rvotB → rvotM`) with
 * PA-side hemispheric proximal convergence when pulmonary hypertension is present.
 */
export function samplePulmonaryRegurgitation(
  p: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  out: FlowSample,
  structure?: number,
): void {
  if (p.enabled['rvot'] === false) return;
  const allowJet =
    structure === undefined || structure === Structure.Rvot || structure === Structure.RvCavity;
  const allowPisa = structure === undefined || structure === Structure.PulmonaryArtery;
  if (!allowJet && !allowPisa) return;

  const vPr = pulmonaryRegurgitationVelocityMps(p.paspMmHg, p.rapMmHg, tables, phase);
  if (vPr < 0.08) return;

  const A = heartAnchors(p.heart);
  // The moving annulus separates the two flow domains in both heart classifiers.
  // sampleFlow has already removed the heart's lateral swing.
  const dx = x - A.rvotB.x;
  const dy = y - A.rvotB.y;
  const dz = z - hp.pvZ - A.rvotB.z;
  const paDepth = dx * A.paDir.x + dy * A.paDir.y + dz * A.paDir.z;
  const phSev = smoothstep(32, 65, p.paspMmHg);
  const d2 = dx * dx + dy * dy + dz * dz;
  if (paDepth < 0 ? !allowJet : !allowPisa || phSev <= 0.15 || d2 >= 0.95 ** 2) return;

  const rvotScale = 1 + 1.3 * (A.rvotR / 1.1 - 1);
  // Coaptation reduces the area feeding the regurgitant jet even while
  // the PA–RV gradient sustains a fast centreline. Use the same shrinking
  // orifice for the downstream jet and the upstream convergence field.
  const sinceClosure = ((phase * tables.rrS - tables.timings.pulmonaryCloseS) % tables.rrS + tables.rrS) % tables.rrS;
  // Let the PH jet develop with the velocity rise before it fills the neck.
  const onset = 1 - phSev * fadeOut(sinceClosure, 0, PR_RISE_S);
  const areaFraction = onset * (0.24 + 0.76 * Math.exp(-sinceClosure / 0.11));
  const r0 = (0.11 + 0.16 * phSev) * rvotScale * Math.sqrt(areaFraction);

  if (paDepth >= 0) {
    const d = Math.sqrt(d2);
    if (d <= 0.08) return;
    // Hemispheric convergence is confined to the arterial side of the valve.
    const hemisphere = (vPr * r0 * r0) / (2 * d2 + 3 * r0 * r0);
    const rho = Math.sqrt(Math.max(0, d2 - paDepth * paDepth));
    const conv = hemisphere * fadeOut(d, 0.5, 0.95) * convergenceWeight(rho, paDepth, r0, 0.15, 0.38);
    if (conv > 0) {
      out.vx -= (dx / d) * conv;
      out.vy -= (dy / d) * conv;
      out.vz -= (dz / d) * conv;
      out.dispersion = Math.max(out.dispersion, 0.08 * smoothstep(0, 0.2, conv));
      out.present = 1;
    }
    return;
  }

  // Cross the orifice normal to the valve, then turn into the infundibulum.
  // The oblique tract axis sets the downstream profile only, never the side.
  const turn = smoothstep(0, r0 * (1 + phSev), -paDepth);
  const rx = A.rvotM.x - A.rvotB.x;
  const ry = A.rvotM.y - A.rvotB.y;
  const rz = A.rvotM.z - A.rvotB.z;
  const rLen = Math.hypot(rx, ry, rz) || 1;
  const ux = lerp(-A.paDir.x, rx / rLen, turn);
  const uy = lerp(-A.paDir.y, ry / rLen, turn);
  const uz = lerp(-A.paDir.z, rz / rLen, turn);
  const invLen = 1 / Math.sqrt(ux * ux + uy * uy + uz * uz);
  const along = Math.max(0, (dx * ux + dy * uy + dz * uz) * invLen);
  const maxReach = 1.4 + 2.0 * phSev;
  if (along >= maxReach) return;
  const rho = Math.sqrt(Math.max(0, d2 - along * along));
  // In PH the plume fans out over its first diameter as it turns into the RVOT.
  // Keep the slow shear tail inside the jet radius at the neck, then release it downstream.
  const flare = phSev * Math.min(along, 2 * r0) * fadeOut(along, A.paRootR, 2 * A.paRootR);
  const Rj = r0 + along * (0.17 + 0.1 * phSev) * rvotScale + flare;
  const neck = phSev * fadeOut(along, r0, 2 * r0);
  if (rho * neck > Rj) return;
  const prof = jetProfile(rho, 0.84 * Rj, along, FAST_JET_SHEAR);
  const decay = freeJetCentreline(along, 2 * r0) * fadeOut(along, 0.7 + 1.7 * phSev, maxReach);
  const v = vPr * prof * decay;
  if (v > 0.02) {
    out.vx += ux * invLen * v;
    out.vy += uy * invLen * v;
    out.vz += uz * invLen * v;
    const shear = 0.16 + 0.22 * phSev + (0.08 + 0.12 * phSev) * Math.min(1, rho / Math.max(0.08, Rj));
    out.dispersion = Math.max(out.dispersion, shear);
    out.present = 1;
  }
}
