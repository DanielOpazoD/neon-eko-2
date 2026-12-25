import {
  heartAnchors,
  ROOT_EXCURSION,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import { lvRegionalMotion } from '@/simulator/anatomy/lvGeometry';
import { RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD } from '@/simulator/anatomy/lvSegments';
import { lvCompensationGain } from '@/simulator/anatomy/heartPose';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import type { FlowPeaks } from '@/simulator/cardiac-cycle/flowPeaks';
import { tvShortening } from '@/simulator/anatomy/valveSkirt';
import { smoothstep } from '@/core/vec3';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { RA_ROOF_DESCENT_SHARE } from '@/simulator/anatomy/classify/atria';

/** The right atrial vestibule (cm above the tricuspid annulus): the smooth muscle the ring carries whole (decision 367). */
export const RA_VESTIBULE_CM = 1.5;
/** Share of mitral annular longitudinal descent kept at the fixed LA roof under the pulmonary bifurcation. */
const LA_ROOF_DESCENT_SHARE = 0.15;

/** Structures of the right ventricle, whose tissue moves with the tricuspid annulus. */
const RV_TISSUE = new Set<number>([
  Structure.RvWall,
  Structure.TricuspidAnnulus,
  Structure.RvPapillary,
  Structure.ModeratorBand,
]);

/** Basal annular myocardial cuff thickness (cm) that moves rigidly at full annular velocity before tapering to the fixed apex. */
const BASAL_ANNULAR_CUFF_CM = 0.85;

/** Axial extent (cm) a valve's leaflets sweep from its annulus (mirrors valveClicks.ts). */
const LEAFLET_SWEEP_CM = 1.5;
/** Spatial reach (cm) of valve leaflet clutter velocity around each valve cylinder. */
const LEAFLET_REACH_CM = 0.85;
/** Effective leaflet excursion length (m) scaling d(open)/dt into physiological snap speed (~12–24 cm/s). */
const LEAFLET_EXCURSION_M = 0.012;
/** Peak physiological valve leaflet snap velocity clamp (m/s). */
const LEAFLET_MAX_SPEED_MPS = 0.24;

function clampLeafletSpeed(dOpenDt: number): number {
  const v = dOpenDt * LEAFLET_EXCURSION_M;
  return v > LEAFLET_MAX_SPEED_MPS
    ? LEAFLET_MAX_SPEED_MPS
    : v < -LEAFLET_MAX_SPEED_MPS
      ? -LEAFLET_MAX_SPEED_MPS
      : v;
}

/** Distance (cm) from heart-frame point (px,py,pz) to a valve's leaflet sweep cylinder. */
function valveCylinderDistance(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  ax: number,
  ay: number,
  az: number,
  radius: number,
): number {
  const dx = px - cx;
  const dy = py - cy;
  const dz = pz - cz;
  const t = dx * ax + dy * ay + dz * az;
  const radial = Math.max(0, Math.hypot(dx - ax * t, dy - ay * t, dz - az * t) - radius);
  const axial = t < 0 ? -t : t > LEAFLET_SWEEP_CM ? t - LEAFLET_SWEEP_CM : 0;
  return Math.hypot(radial, axial);
}

/** Normalised longitudinal taper 0 (basal cuff) → 1 (apex) for LV or RV walls. */
function longitudinalLevel(z: number, annulusZ: number, apexZ: number): number {
  return Math.min(
    1,
    Math.max(
      0,
      (z - annulusZ - BASAL_ANNULAR_CUFF_CM) /
        Math.max(1, apexZ - annulusZ - BASAL_ANNULAR_CUFF_CM),
    ),
  );
}

/** Septal (0) → lateral (1) gradient referenced to the mitral annulus centre. */
function mvLateralness(x: number, y: number, mvCx: number, mvCy: number): number {
  const dx = x - mvCx;
  const dy = y - mvCy;
  const rho = Math.hypot(dx, dy);
  return rho > 1e-6 ? 0.5 * (1 + dx / rho) : 0.5;
}

/**
 * Gain of the LV systolic (positive) longitudinal tissue velocity over the derivative of the annular course. That course
 * follows the ejected volume through a 30 ms lag, which flattens its peak: the normal heart read septal s′ 7.0 cm/s
 * (adult reference 8–9) and the HFrEF heart 2.7. The gain gives 8.7 and 3.4. It is a velocity gain only, so the
 * integral of s′ over the ejection exceeds the excursion the image draws by the same 24 %; front-loading the course
 * itself (u → 1 − (1 − u)^k) gave the same s′ with a consistent integral but moved every systolic frame of the image.
 */
export const LV_SYSTOLIC_TDI_GAIN = 1.24;

/** LV longitudinal velocity (fraction of MAPSE per second) that tissue Doppler reads, with the systolic gain. */
function lvTdiLongVel(tables: BeatTables, phase: number): number {
  const v = sampleTable(tables.longitudinalVelocity, phase);
  return v > 0 ? v * LV_SYSTOLIC_TDI_GAIN : v;
}

/**
 * Share of the normal longitudinal excursion an LV wall makes: an akinetic segment is still carried by its neighbours
 * and by the annulus it inserts on, so it keeps a fifth of the excursion (the floor).
 */
const LV_LONG_TETHER_SHARE = 0.2;
function lvLongShare(heart: HeartModel, az: number, level: number): number {
  return (
    LV_LONG_TETHER_SHARE +
    (1 - LV_LONG_TETHER_SHARE) * Math.max(0, Math.min(1, lvRegionalMotion(heart.segAmp, az, level)))
  );
}

/**
 * Heart-frame azimuths where the four-chamber view measures the case's e′: the centres of the basal inferoseptal (AHA 3,
 * 210°) and anterolateral (AHA 6, 30°) segments (lvSegmentCode, septal centre at 180°). The automatic A4C gate lands in
 * the basal wall at AHA 218-219° and 19°, inside both and clear of their 15° borders; the ends of the mitral ring on its
 * own axis (mvCx ∓ mvR at mvCy) lie at AHA 243° and 0°, on the borders of the inferior infarction.
 */
const SEPTAL_CENTRE_AZ = (RV_GROOVE_ANTERIOR_RAD + RV_GROOVE_INFERIOR_RAD) / 2;
const E_PRIME_SEPTAL_AZ = SEPTAL_CENTRE_AZ + Math.PI / 6;
const E_PRIME_LATERAL_AZ = SEPTAL_CENTRE_AZ - (5 * Math.PI) / 6;

/** The shares of the walls where the case's septal and lateral e′ are measured (level 0, the basal ring). */
function lvSiteShares(heart: HeartModel): [number, number] {
  if (!(heart.regionalMeanFrac > 0)) return [1, 1];
  return [lvLongShare(heart, E_PRIME_SEPTAL_AZ, 0), lvLongShare(heart, E_PRIME_LATERAL_AZ, 0)];
}

/**
 * Longitudinal velocity of an LV wall relative to the septal annulus (the septal → lateral e′ gradient), with the
 * regional wall motion. The case declares e′ as the four-chamber view measures it, so the declared values already carry
 * whatever an infarct takes from the walls measured (lvSiteShares): a wall moves at the declared gradient times its share
 * over theirs (interpolated by lateralness), never faster than the gradient. Where those walls are normal, as in the
 * inferior infarction, a wall makes 0.2 + 0.8·motion of the gradient: the akinetic basal inferior wall (amplitude 0.05)
 * 0.24 of it. Without regional motion it is the plain gradient.
 */
function lvLongWall(
  heart: HeartModel,
  lateralness: number,
  ratioDelta: number,
  az: number,
  level: number,
  septalShare: number,
  lateralShare: number,
): number {
  const gradient = 1 + ratioDelta * lateralness;
  if (!(heart.regionalMeanFrac > 0)) return gradient;
  const reference = septalShare + (lateralShare - septalShare) * lateralness;
  return gradient * Math.min(1, lvLongShare(heart, az, level) / reference);
}

/**
 * Instantaneous LV radial cavity expansion rate dR/dt (cm/s; negative during systolic inward contraction) of the walls
 * that move normally. Where regional abnormalities withhold part of the excursion, the normal walls carry it
 * (compensatory hyperkinesia, computeChamberPose) and move lvCompensationGain times faster than the volume alone would
 * move them: in the inferior infarction ×1.3-1.5 through the ejection and the filling.
 */
function lvRadialRateCmps(heart: HeartModel, tables: BeatTables, phase: number): number {
  const dPhase = 0.005;
  const edv = Math.max(1, tables.edvMl);
  const vPlus = Math.max(1, sampleTable(tables.lvVolumeMl, (phase + dPhase) % 1));
  const vMinus = Math.max(1, sampleTable(tables.lvVolumeMl, (phase - dPhase + 1) % 1));
  const rate =
    (heart.lv.rMax * (Math.cbrt(vPlus / edv) - Math.cbrt(vMinus / edv))) /
    (2 * dPhase * Math.max(0.1, tables.rrS));
  return heart.regionalMeanFrac > 0
    ? rate *
        lvCompensationGain(
          heart,
          sampleTable(tables.lvVolumeMl, phase),
          heart.lv.lengthCm - heart.physiology.mapseCm * sampleTable(tables.longitudinal, phase),
        )
    : rate;
}

/**
 * Instantaneous LV isovolumic contraction (IVC) and relaxation (IVR) biphasic annular reshaping
 * transients (cm/s): distinct positive-then-negative pre-ejection IVC spike and smaller post-AVC
 * biphasic IVR deflection delineating S′ from e′ on pulsed-wave TDI while staying well below e′/S′.
 */
export function lvIsoTransientCmps(heart: HeartModel, tables: BeatTables, phase: number): number {
  const t = phase * tables.rrS;
  const tm = tables.timings;
  const ivcDur = Math.max(0.025, tm.ejectionStartS);
  if (t > 0.004 && t < tm.ejectionStartS - 0.002) {
    const u = (t - 0.004) / Math.max(0.015, ivcDur - 0.006);
    const amp = Math.min(4.02, 0.366 * heart.physiology.ePrimeSeptalCmps);
    return amp * Math.sin(2 * Math.PI * u) * Math.pow(Math.sin(Math.PI * u), 0.72);
  }
  if (t > tm.ejectionEndS + 0.004 && t < tm.mitralOpenS - 0.006) {
    const ivrDur = tm.mitralOpenS - tm.ejectionEndS - 0.01;
    if (ivrDur > 0.016) {
      const u = (t - (tm.ejectionEndS + 0.004)) / ivrDur;
      const amp = Math.min(2.8, 0.255 * heart.physiology.ePrimeSeptalCmps);
      return -amp * Math.sin(2 * Math.PI * u) * Math.pow(Math.sin(Math.PI * u), 0.72);
    }
  }
  return 0;
}

/**
 * Instantaneous RV tricuspid annular IVC (myocardial isovolumic acceleration) and IVR biphasic
 * transients (cm/s), driven strictly by right-heart pulmonary/tricuspid valve timings.
 */
export function rvIsoTransientCmps(heart: HeartModel, tables: BeatTables, phase: number): number {
  const t = phase * tables.rrS;
  const tm = tables.timings;
  const ivcDur = Math.max(0.022, tm.pulmonaryOpenS);
  if (t > 0.004 && t < tm.pulmonaryOpenS - 0.002) {
    const u = (t - 0.004) / Math.max(0.015, ivcDur - 0.006);
    const amp = Math.min(4.5, 0.35 * heart.physiology.sPrimeTricuspidCmps);
    return amp * Math.sin(2 * Math.PI * u) * Math.sin(Math.PI * u);
  }
  if (t > tm.pulmonaryCloseS + 0.004 && t < tm.tricuspidOpenS - 0.006) {
    const ivrDur = tm.tricuspidOpenS - tm.pulmonaryCloseS - 0.01;
    if (ivrDur > 0.014) {
      const u = (t - (tm.pulmonaryCloseS + 0.004)) / ivrDur;
      const amp = Math.min(2.8, 0.21 * heart.physiology.sPrimeTricuspidCmps);
      return -amp * Math.sin(2 * Math.PI * u) * Math.sin(Math.PI * u);
    }
  }
  return 0;
}

/**
 * Tissue (myocardial) velocity for TDI and Color wall clutter (m/s, heart frame) at heart-frame
 * point (x, y, z): combines longitudinal annular excursion (preserving basal annular cuff velocity
 * before tapering toward the apex, with IVC/IVR transients) and LV radial systolic contraction /
 * diastolic expansion derived from `tables.lvVolumeMl` (with the normal walls' compensation, lvRadialRateCmps) and
 * modulated by the regional wall motion (`lvRegionalMotion`).
 */
export function sampleTissueVelocity(
  heart: HeartModel,
  tables: BeatTables,
  phase: number,
  x0: number,
  y: number,
  z: number,
  structure = -1,
  swingX = 0,
): { vx: number; vy: number; vz: number } {
  const x = x0 - swingX;
  const A = heartAnchors(heart);
  if (structure === Structure.RaWall) {
    const free = Math.min(1, Math.max(0, (A.tvCenter.x + 0.5 * A.tvR - x) / A.tvR));
    if (free > 0) {
      const annulusZ =
        A.tvCenter.z + heart.physiology.tapseCm * sampleTable(tables.rvLongitudinal, phase);
      const above = Math.min(
        1,
        Math.max(0, (annulusZ - RA_VESTIBULE_CM - z) / (2 * A.raR.z - RA_VESTIBULE_CM)),
      );
      const vRing =
        (heart.physiology.tapseCm *
          sampleTable(tables.rvLongitudinalVelocity, phase) *
          (1 - (1 - RA_ROOF_DESCENT_SHARE) * above)) /
        100;
      const vSeptal = free < 1 ? sampleTissueVelocity(heart, tables, phase, x, y, z).vz : 0;
      return { vx: 0, vy: 0, vz: free * vRing + (1 - free) * vSeptal };
    }
  }
  if (RV_TISSUE.has(structure)) {
    const apexZ = A.rvApexFrac * heart.lv.lengthCm;
    const annulusZ =
      A.tvCenter.z + heart.physiology.tapseCm * sampleTable(tables.rvLongitudinal, phase);
    const rvLevel = longitudinalLevel(z, annulusZ, apexZ);
    const dPhase = 0.004;
    const shortening = (ph: number) =>
      tvShortening(cycleStateAt(tables, ph).contraction, A.rvRadialScale);
    const rate =
      (shortening((phase + dPhase) % 1) - shortening((phase - dPhase + 1) % 1)) /
      (2 * dPhase * tables.rrS);
    const lateral = Math.min(1, Math.max(0, (A.tvCenter.x + A.tvR - x) / (2 * A.tvR)));
    const rvIsoCmps = rvIsoTransientCmps(heart, tables, phase);
    return {
      vx: (2 * A.tvR * rate * lateral * (1 - rvLevel)) / 100,
      vy: 0,
      vz:
        ((heart.physiology.tapseCm * sampleTable(tables.rvLongitudinalVelocity, phase) + rvIsoCmps) *
          (1 - rvLevel)) /
        100,
    };
  }
  const longVel = lvTdiLongVel(tables, phase); // fraction of MAPSE per s
  const mapse = heart.physiology.mapseCm;
  const annulusZ = mapse * sampleTable(tables.longitudinal, phase);
  const level = longitudinalLevel(z, annulusZ, heart.lv.lengthCm);
  const lateralness = mvLateralness(x, y, A.mvCenter.x, A.mvCenter.y);
  const [septalShare, lateralShare] = lvSiteShares(heart);
  const wall = lvLongWall(
    heart,
    lateralness,
    heart.physiology.ePrimeLateralCmps / heart.physiology.ePrimeSeptalCmps - 1,
    Math.atan2(y, x),
    level,
    septalShare,
    lateralShare,
  );

  const isoCmps = lvIsoTransientCmps(heart, tables, phase);
  const vz = ((mapse * longVel + isoCmps) * (1 - level) * wall) / 100; // cm/s → m/s, +z = toward the apex (systole)

  // LV radial contraction / relaxation velocity projected onto (x, y) / rhoLv, scaled by the regional field the
  // classifier draws the wall with (lvRegionalMotion: the endocardium makes that share of the normal excursion, so it
  // moves at that share of the normal speed, outward where dyskinetic), continuous across the segment borders.
  // Tapers smoothly to 0 at the fibrous mitral annulus (levelFrac <= 0) so basal TDI annular velocities remain exact.
  let vx = 0;
  let vy = 0;
  const rhoLv = Math.hypot(x, y);
  if (z > annulusZ - 0.3 && z < heart.lv.lengthCm + 1.2 && rhoLv > 0.2 && rhoLv < heart.lv.rMax * 2.5) {
    const levelFrac = Math.min(1, Math.max(0, (z - annulusZ) / Math.max(1, heart.lv.lengthCm - annulusZ)));
    const radialEnv = smoothstep(0, 0.18, levelFrac) * (1 - 0.55 * levelFrac * levelFrac);
    if (radialEnv > 1e-4) {
      // the field is read only where the case declares regional motion, as the classifier reads it
      const motion =
        heart.regionalMeanFrac > 0 ? lvRegionalMotion(heart.segAmp, Math.atan2(y, x), levelFrac) : 1;
      if (Math.abs(motion) > 1e-4) {
        const vRadMps = (lvRadialRateCmps(heart, tables, phase) * radialEnv * motion) / 100;
        vx = (x / rhoLv) * vRadMps;
        vy = (y / rhoLv) * vRadMps;
      }
    }
  }
  return { vx, vy, vz };
}

/** Precomputed per-frame myocardial and valve-leaflet velocity rates for zero-allocation Color clutter sampling. */
export interface ClutterContext {
  swingX: number;
  annulusZ: number;
  lvLongVelCmps: number;
  /** regional longitudinal shares of the walls where the septal and lateral e′ are measured (lvSiteShares, lvLongWall) */
  lvSeptalShare: number;
  lvLateralShare: number;
  lvIsoCmps: number;
  lvRadialRateCmps: number;
  wallRatioDelta: number;
  rvAnnulusZ: number;
  rvApexZ: number;
  rvLongVelCmps: number;
  rvShortRate: number;
  vMvMps: number;
  vAvMps: number;
  vTvMps: number;
  vPvMps: number;
  anyLeafletActive: boolean;
  mvCx: number;
  mvCy: number;
  mvCz: number;
  mvR: number;
  avCx: number;
  avCy: number;
  avCz: number;
  avAx: number;
  avAy: number;
  avAz: number;
  avR: number;
  tvCx: number;
  tvCy: number;
  tvCz: number;
  tvR: number;
  pvCx: number;
  pvCy: number;
  pvCz: number;
  pvAx: number;
  pvAy: number;
  pvAz: number;
  pvR: number;
  raRz: number;
  laRz: number;
}

/**
 * Precompute frame-constant myocardial and valve opening/closing rates once per Color Doppler update
 * so sampling `vWall` over myocardial/valve ROI texels incurs zero heap allocations and minimal math.
 */
export function prepareClutterContext(
  heart: HeartModel,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  flowPeaks?: FlowPeaks,
): ClutterContext {
  const A = heartAnchors(heart);
  const dPhase = 0.004;
  const inv2Dt = 1 / (2 * dPhase * Math.max(0.1, tables.rrS));
  const sPlus = cycleStateAt(tables, (phase + dPhase) % 1, flowPeaks);
  const sMinus = cycleStateAt(tables, (phase - dPhase + 1) % 1, flowPeaks);
  const rvShortRate =
    (tvShortening(sPlus.contraction, A.rvRadialScale) -
      tvShortening(sMinus.contraction, A.rvRadialScale)) *
    inv2Dt;
  const vMvMps = clampLeafletSpeed((sPlus.mvOpen - sMinus.mvOpen) * inv2Dt);
  const vAvMps = clampLeafletSpeed((sPlus.avOpen - sMinus.avOpen) * inv2Dt);
  const vTvMps = clampLeafletSpeed((sPlus.tvOpen - sMinus.tvOpen) * inv2Dt);
  const vPvMps = clampLeafletSpeed((sPlus.pvOpen - sMinus.pvOpen) * inv2Dt);
  const mapse = heart.physiology.mapseCm;
  const tapse = heart.physiology.tapseCm;
  const [lvSeptalShare, lvLateralShare] = lvSiteShares(heart);
  const wallRatioDelta = heart.physiology.ePrimeLateralCmps / heart.physiology.ePrimeSeptalCmps - 1;
  // Color wall clutter uses true physical MAPSE longitudinal motion (without spectral-TDI LV_SYSTOLIC_TDI_GAIN),
  // mean-centered over the septal→lateral gradient so lateral walls preserve the physiological ratio without
  // overshooting MAPSE and triggering spurious default-WF red wall streaks.
  const lvClutterNorm = Math.max(0.5, 1 + 0.5 * wallRatioDelta);
  return {
    swingX: hp.swingX,
    annulusZ: mapse * sampleTable(tables.longitudinal, phase),
    lvLongVelCmps: (mapse * sampleTable(tables.longitudinalVelocity, phase)) / lvClutterNorm,
    lvSeptalShare,
    lvLateralShare,
    lvIsoCmps: lvIsoTransientCmps(heart, tables, phase),
    lvRadialRateCmps: lvRadialRateCmps(heart, tables, phase),
    wallRatioDelta,
    rvAnnulusZ: A.tvCenter.z + tapse * sampleTable(tables.rvLongitudinal, phase),
    rvApexZ: A.rvApexFrac * heart.lv.lengthCm,
    rvLongVelCmps: tapse * sampleTable(tables.rvLongitudinalVelocity, phase),
    rvShortRate,
    vMvMps,
    vAvMps,
    vTvMps,
    vPvMps,
    anyLeafletActive:
      Math.abs(vMvMps) > 0.005 ||
      Math.abs(vAvMps) > 0.005 ||
      Math.abs(vTvMps) > 0.005 ||
      Math.abs(vPvMps) > 0.005,
    mvCx: A.mvCenter.x,
    mvCy: A.mvCenter.y,
    mvCz: hp.zAnn,
    mvR: A.mvR,
    avCx: A.avCenter.x,
    avCy: A.avCenter.y,
    avCz: A.avCenter.z + hp.zAnn * ROOT_EXCURSION,
    avAx: A.avAxis.x,
    avAy: A.avAxis.y,
    avAz: A.avAxis.z,
    avR: A.avR,
    tvCx: A.tvCenter.x,
    tvCy: A.tvCenter.y,
    tvCz: A.tvCenter.z + hp.tvZ,
    tvR: A.tvR,
    pvCx: A.rvotB.x,
    pvCy: A.rvotB.y,
    pvCz: A.rvotB.z + hp.pvZ,
    pvAx: A.paDir.x,
    pvAy: A.paDir.y,
    pvAz: A.paDir.z,
    pvR: A.pvR,
    raRz: A.raR.z,
    laRz: A.laR.z,
  };
}

function leafletVelocityFromCtx(
  ctx: ClutterContext,
  x: number,
  y: number,
  z: number,
  out: { vx: number; vy: number; vz: number },
): void {
  out.vx = 0;
  out.vy = 0;
  out.vz = 0;
  if (!ctx.anyLeafletActive) return;

  let bestD = LEAFLET_REACH_CM;
  let speed = 0;
  let ax = 0;
  let ay = 0;
  let az = 0;

  if (Math.abs(ctx.vMvMps) > 0.005) {
    const d = valveCylinderDistance(x, y, z, ctx.mvCx, ctx.mvCy, ctx.mvCz, 0, 0, 1, ctx.mvR);
    if (d < bestD) {
      bestD = d;
      speed = ctx.vMvMps;
      ax = 0;
      ay = 0;
      az = 1;
    }
  }
  if (Math.abs(ctx.vAvMps) > 0.005) {
    const d = valveCylinderDistance(
      x,
      y,
      z,
      ctx.avCx,
      ctx.avCy,
      ctx.avCz,
      ctx.avAx,
      ctx.avAy,
      ctx.avAz,
      ctx.avR,
    );
    if (d < bestD) {
      bestD = d;
      speed = ctx.vAvMps;
      ax = ctx.avAx;
      ay = ctx.avAy;
      az = ctx.avAz;
    }
  }
  if (Math.abs(ctx.vTvMps) > 0.005) {
    const d = valveCylinderDistance(x, y, z, ctx.tvCx, ctx.tvCy, ctx.tvCz, 0, 0, 1, ctx.tvR);
    if (d < bestD) {
      bestD = d;
      speed = ctx.vTvMps;
      ax = 0;
      ay = 0;
      az = 1;
    }
  }
  if (Math.abs(ctx.vPvMps) > 0.005) {
    const d = valveCylinderDistance(
      x,
      y,
      z,
      ctx.pvCx,
      ctx.pvCy,
      ctx.pvCz,
      ctx.pvAx,
      ctx.pvAy,
      ctx.pvAz,
      ctx.pvR,
    );
    if (d < bestD) {
      bestD = d;
      speed = ctx.vPvMps;
      ax = ctx.pvAx;
      ay = ctx.pvAy;
      az = ctx.pvAz;
    }
  }

  if (speed !== 0) {
    const w = Math.exp(-((bestD / (LEAFLET_REACH_CM * 0.65)) ** 2));
    const v = speed * w;
    out.vx = ax * v;
    out.vy = ay * v;
    out.vz = az * v;
  }
}

/**
 * Valve leaflet opening/closing snap velocity (m/s, heart frame) at point (x, y, z), driven by
 * the finite-difference time derivatives of `mvOpen`, `avOpen`, `tvOpen`, and `pvOpen`.
 */
export function sampleLeafletVelocity(
  heart: HeartModel,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  flowPeaks?: FlowPeaks,
): { vx: number; vy: number; vz: number } {
  const ctx = prepareClutterContext(heart, tables, hp, phase, flowPeaks);
  const out = { vx: 0, vy: 0, vz: 0 };
  leafletVelocityFromCtx(ctx, x - ctx.swingX, y, z, out);
  return out;
}

const CLUTTER_VEC_TMP = { vx: 0, vy: 0, vz: 0 };

/**
 * Fast zero-allocation axial tissue/valve clutter velocity (+ toward transducer, m/s) for a polar
 * Color Doppler ROI sample, given a precomputed per-frame `ClutterContext`.
 */
export function sampleClutterAxialVelocity(
  ctx: ClutterContext,
  heart: HeartModel,
  x0: number,
  y: number,
  z: number,
  tissue: number,
  structure: number,
  dhx: number,
  dhy: number,
  dhz: number,
): number {
  const x = x0 - ctx.swingX;
  if (tissue === Tissue.Valve) {
    leafletVelocityFromCtx(ctx, x, y, z, CLUTTER_VEC_TMP);
    return -(
      CLUTTER_VEC_TMP.vx * dhx +
      CLUTTER_VEC_TMP.vy * dhy +
      CLUTTER_VEC_TMP.vz * dhz
    );
  }
  if (tissue !== Tissue.Myocardium) return 0;

  let vx = 0;
  let vy = 0;
  let vz = 0;

  if (structure === Structure.LaWall) {
    const above = Math.min(1, Math.max(0, (ctx.annulusZ - z) / Math.max(1, 2 * ctx.laRz)));
    const lat = mvLateralness(x, y, ctx.mvCx, ctx.mvCy);
    const wall = lvLongWall(
      heart,
      lat,
      ctx.wallRatioDelta,
      Math.atan2(y, x),
      0,
      ctx.lvSeptalShare,
      ctx.lvLateralShare,
    );
    const vAnn = ((ctx.lvLongVelCmps + ctx.lvIsoCmps) * wall) / 100;
    vz = vAnn * (1 - (1 - LA_ROOF_DESCENT_SHARE) * above);
    return -(vz * dhz);
  }

  if (structure === Structure.RaWall) {
    const free = Math.min(1, Math.max(0, (ctx.tvCx + 0.5 * ctx.tvR - x) / ctx.tvR));
    if (free > 0) {
      const above = Math.min(
        1,
        Math.max(0, (ctx.rvAnnulusZ - RA_VESTIBULE_CM - z) / (2 * ctx.raRz - RA_VESTIBULE_CM)),
      );
      const vRing = (ctx.rvLongVelCmps * (1 - (1 - RA_ROOF_DESCENT_SHARE) * above)) / 100;
      let vSeptal = 0;
      if (free < 1) {
        const level = longitudinalLevel(z, ctx.annulusZ, heart.lv.lengthCm);
        const lat = mvLateralness(x, y, ctx.mvCx, ctx.mvCy);
        vSeptal = ((ctx.lvLongVelCmps + ctx.lvIsoCmps) * (1 - level) * (1 + ctx.wallRatioDelta * lat)) / 100;
      }
      vz = free * vRing + (1 - free) * vSeptal;
      return -(vz * dhz);
    }
  }

  if (RV_TISSUE.has(structure)) {
    const rvLevel = longitudinalLevel(z, ctx.rvAnnulusZ, ctx.rvApexZ);
    const lateral = Math.min(1, Math.max(0, (ctx.tvCx + ctx.tvR - x) / (2 * ctx.tvR)));
    vx = (2 * ctx.tvR * ctx.rvShortRate * lateral * (1 - rvLevel)) / 100;
    vz = (ctx.rvLongVelCmps * (1 - rvLevel)) / 100;
    return -(vx * dhx + vz * dhz);
  }

  const level = longitudinalLevel(z, ctx.annulusZ, heart.lv.lengthCm);
  const lat = mvLateralness(x, y, ctx.mvCx, ctx.mvCy);
  const wall = lvLongWall(
    heart,
    lat,
    ctx.wallRatioDelta,
    Math.atan2(y, x),
    level,
    ctx.lvSeptalShare,
    ctx.lvLateralShare,
  );
  vz = ((ctx.lvLongVelCmps + ctx.lvIsoCmps) * (1 - level) * wall) / 100;

  const rhoLv = Math.hypot(x, y);
  if (
    z > ctx.annulusZ - 0.3 &&
    z < heart.lv.lengthCm + 1.2 &&
    rhoLv > 0.2 &&
    rhoLv < heart.lv.rMax * 2.5
  ) {
    const levelFrac = Math.min(
      1,
      Math.max(0, (z - ctx.annulusZ) / Math.max(1, heart.lv.lengthCm - ctx.annulusZ)),
    );
    const radialEnv = smoothstep(0, 0.18, levelFrac) * (1 - 0.55 * levelFrac * levelFrac);
    if (radialEnv > 1e-4) {
      const motion =
        heart.regionalMeanFrac > 0 ? lvRegionalMotion(heart.segAmp, Math.atan2(y, x), levelFrac) : 1;
      if (Math.abs(motion) > 1e-4) {
        const vRadMps = (ctx.lvRadialRateCmps * radialEnv * motion) / 100;
        vx = (x / rhoLv) * vRadMps;
        vy = (y / rhoLv) * vRadMps;
      }
    }
  }
  return -(vx * dhx + vy * dhy + vz * dhz);
}
