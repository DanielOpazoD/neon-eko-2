import {
  heartAnchors,
  ROOT_EXCURSION,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import { lvRegionalMotion } from '@/simulator/anatomy/lvGeometry';
import { BASAL_ANNULAR_CUFF_CM, LV_CUFF_CM, longitudinalLag, longitudinalLevel, mvLateralness, tetherShare, basalDisplacement } from '@/simulator/anatomy/basalMotion';
import { HEART_SWING_CM, ventricularShell } from '@/simulator/anatomy/heartPose';
import { MV_D_RATIO, MV_SYSTOLIC_SHORTENING, hingeHeight } from '@/simulator/anatomy/mitralValve';
import { LV_TWIST_APEX_RAD, LV_TWIST_BASE_RAD, LV_TWIST_REF_RADIAL_STRAIN } from '@/simulator/anatomy/classify/leftVentricle';
import { ellipseFactor, lvProfileG, type LvProfileTable } from '@/simulator/anatomy/lvShape';
import { septalShiftAt, wallStretch, wallThicknessAt } from '@/simulator/anatomy/lvWall';
import { annularKinematics, isovolumicMotion, materialSpline } from '@/simulator/cardiac-cycle/materialMotion';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import type { FlowPeaks } from '@/simulator/cardiac-cycle/flowPeaks';
import { tvShortening } from '@/simulator/anatomy/valveSkirt';
import { fastAtan2 } from '@/core/noise';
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

export function lvIsoTransientCmps(heart: HeartModel, tables: BeatTables, phase: number): number {
  return isovolumicMotion(phase * tables.rrS, tables.timings, heart.physiology.ePrimeSeptalCmps, false).rate;
}

export function rvIsoTransientCmps(heart: HeartModel, tables: BeatTables, phase: number): number {
  return isovolumicMotion(phase * tables.rrS, tables.timings, heart.physiology.sPrimeTricuspidCmps, true).rate;
}

interface ShellRates { apex: number; apexRate: number; stretch: number; radius: number; radial: number; thickening: number; shiftA: number; shiftB: number; invDt: number }

/** The shell solver uses bisection. Differentiate on a finite temporal
 * stencil to avoid amplifying its last bit, then reuse it for all cells. */
function shellRates(heart: HeartModel, tables: BeatTables, phase: number): ShellRates {
  const h = 0.003;
  const shell = (p: number, domain?: LvProfileTable) => {
    const vol = sampleTable(tables.lvVolumeMl, p);
    return ventricularShell(heart, {
      lvVolumeMl: vol,
      contraction: (tables.edvMl - vol) / Math.max(1e-6, tables.edvMl - tables.esvMl),
      longitudinal: materialSpline(tables.mitralPlane, tables.mitralPlaneVelocity, tables.rrS, p, tables.chained).position,
    }, domain);
  };
  const a = tables.chained ? Math.max(0.5 / tables.n, phase - h) : phase - h;
  const b = tables.chained ? Math.min(1 - 0.5 / tables.n, phase + h) : phase + h;
  const l = shell(a), r = shell(b, l.prof), inv = 1 / ((b - a) * tables.rrS);
  const za = l.zAnn + l.lengthNow, zb = r.zAnn + r.lengthNow;
  return { apex: (za + zb) / 2, apexRate: (zb - za) * inv,
    stretch: (r.thickK + l.thickK) / 2, radius: (r.rMax + l.rMax) / 2, radial: (r.rMax - l.rMax) * inv,
    thickening: (r.thickK - l.thickK) * inv, shiftA: l.septalShiftCm, shiftB: r.septalShiftCm, invDt: inv };
}

function tissueMotion(heart: HeartModel, tables: BeatTables, phase: number) {
  const a = heartAnchors(heart);
  const k = annularKinematics(tables, phase);
  const { mapseCm, tapseCm } = heart.physiology;
  const b = basalDisplacement(heart, k);
  const { ringContraction: contraction, ringRate: rate } = k;
  return {
    heart, tables, phase, a, b,
    swingRate: heart.anatomy.pericardium.tamponade * HEART_SWING_CM *
      2 * Math.PI * Math.cos(2 * Math.PI * phase) / tables.rrS,
    annulus: mapseCm * k.mitral.position, rvAnnulus: a.tvCenter.z + tapseCm * k.rv.position,
    lv: mapseCm * k.mitral.rate, rv: tapseCm * k.rv.rate,
    rvBasal: tapseCm * k.rv.rate + k.rvIso.rate,
    tvShort: tvShortening(contraction, a.rvRadialScale), tvRate: tvShortening(rate, a.rvRadialScale),
    mvShort: MV_SYSTOLIC_SHORTENING * contraction, mvRate: MV_SYSTOLIC_SHORTENING * rate,
    shell: undefined as ShellRates | undefined,
  };
}

type TissueMotion = ReturnType<typeof tissueMotion>;
type Velocity = { vx: number; vy: number; vz: number };

/** A material ring point preserves its azimuth and normalised radius in
 * the moving skirt. Only its curtain/tilt term changes height relative to
 * the plane. The gate samples muscle, not these fibrous fiducials. */
function hingeVelocity(m: TissueMotion, x: number, y: number, structure: number, out: Velocity) {
  const { a } = m;
  if (structure === Structure.MitralAnnulus) {
    const ax = a.avCenter.x - a.mvCenter.x, ay = a.avCenter.y - a.mvCenter.y;
    const norm = Math.hypot(ax, ay) || 1;
    const ux = ax / norm, uy = ay / norm;
    const shift = a.mvR * MV_D_RATIO;
    const dx = x - a.mvCenter.x - ux * shift * m.mvShort;
    const dy = y - a.mvCenter.y - uy * shift * m.mvShort;
    out.vx = (m.swingRate + m.mvRate * (ux * shift - dx / (1 - m.mvShort))) / 100;
    out.vy = m.mvRate * (uy * shift - dy / (1 - m.mvShort)) / 100;
    out.vz = m.lv * (1 + hingeHeight(1, MV_D_RATIO, 0, ROOT_EXCURSION - 1,
      -dx * uy + dy * ux, dx * ux + dy * uy)) / 100;
  } else {
    const dx = x - a.tvCenter.x - a.tvR * m.tvShort, dy = y - a.tvCenter.y;
    const cos = dx / Math.max(1e-7, Math.hypot(dx, dy));
    out.vx = (m.swingRate + m.tvRate * (a.tvR - dx / (1 - m.tvShort))) / 100;
    out.vy = -m.tvRate * dy / (1 - m.tvShort) / 100;
    out.vz = (m.rv + 0.5 * (m.lv - m.rv) * (1 + cos)) / 100;
  }
}

function tissueVelocityInto(m: TissueMotion, x: number, y: number, z: number, structure: number, out: Velocity) {
  const { heart, a } = m;
  if (structure === Structure.MitralAnnulus || structure === Structure.TricuspidAnnulus)
    return hingeVelocity(m, x, y, structure, out);
  out.vx = m.swingRate / 100;
  out.vy = 0;
  // The vestibule and basal RV share the same moving tricuspid rim.
  // With the septal edge fixed, a material fraction f across the annulus
  // has x = xSeptal − 2·f·R(t). Recover f before differentiating x so a
  // gate straddling the hinge sees one transverse velocity on both sides.
  const rightAtrium = structure === Structure.RaWall;
  const aboveRing = rightAtrium
    ? Math.min(1, Math.max(0, (m.rvAnnulus - RA_VESTIBULE_CM - z) / (2 * a.raR.z - RA_VESTIBULE_CM)))
    : 0;
  if (RV_TISSUE.has(structure) || rightAtrium) {
    const lateral = Math.min(1, Math.max(0, (a.tvCenter.x + a.tvR - x) / (2 * a.tvR * (1 - m.tvShort))));
    const level = rightAtrium ? aboveRing
      : longitudinalLevel(z, a.tvCenter.z + m.b.rv, a.rvApexFrac * heart.lv.lengthCm);
    out.vx += 2 * a.tvR * m.tvRate * lateral * (1 - level) / 100;
    if (!rightAtrium) {
      out.vz = m.rvBasal * (1 - level) / 100;
      return;
    }
  }

  // Annular muscle translates rigidly. Beyond the cuff, differentiate
  // both endpoints of the same longitudinal map used for B-mode.
  const shell = z > m.annulus + 0.5 * BASAL_ANNULAR_CUFF_CM && !rightAtrium && structure !== Structure.LaWall
    ? m.shell ??= shellRates(heart, m.tables, m.phase) : undefined;
  const apex = shell?.apex ?? heart.lv.lengthCm;
  const level = longitudinalLevel(z, m.annulus, apex);
  const lat = mvLateralness(x, y, a.mvCenter.x, a.mvCenter.y);
  const az = fastAtan2(y, x);
  const tether = tetherShare(heart, az, level, lat, m.b.septal, m.b.lateral);
  const baseRate = (m.b.lvRate + m.b.deltaRate * lat) * tether;

  if (structure === Structure.LaWall) {
    const above = Math.min(1, Math.max(0, (m.annulus - z) / Math.max(1, 2 * a.laR.z)));
    out.vz = baseRate * (1 - (1 - LA_ROOF_DESCENT_SHARE) * above) / 100;
    return;
  }
  if (rightAtrium) {
    const free = Math.min(1, Math.max(0, (a.tvCenter.x + 0.5 * a.tvR - x) / a.tvR));
    const ring = m.rvBasal * (1 - (1 - RA_ROOF_DESCENT_SHARE) * aboveRing);
    out.vz = (free * ring + (1 - free) * baseRate * (1 - level)) / 100;
    return;
  }
  const f = Math.max(0, Math.min(1, (z - m.annulus) / Math.max(1, apex - m.annulus)));
  // Differentiate the inverse material label at the same local excursion.
  // A tethered cuff translates with its wall all the way to its apical edge.
  const excursion = (m.b.lv + m.b.delta * lat) * tether + longitudinalLag(m.b, az, level, lat);
  const v = baseRate + longitudinalLag(m.b, az, level, lat, true);
  const inward = heart.lv.lengthCm - apex;
  const span = Math.max(0.1, 0.6 - inward);
  const u = Math.min(1, Math.max(0, 1 + (z - apex) / span));
  const materialLevel = longitudinalLevel(z + inward * u * u, excursion, heart.lv.lengthCm, LV_CUFF_CM);
  const poleRate = shell ? shell.apexRate + Math.max(0, z - apex) * shell.thickening / shell.stretch : 0;
  // Invert the axial derivative of the cap's quadratic displacement.
  const gradient = 2 * inward * u / span;
  const poleShare = u * u + gradient * (span > 0.1 ? u : 1);
  out.vz = (v * (1 - materialLevel) + poleRate * poleShare) / (100 * (1 + gradient));
  // The insertion translates axially. Blend in the shell's radial motion
  // over the outer half of the cuff as a fixed gate samples deeper muscle.
  const radialShare = smoothstep(0.5 * BASAL_ANNULAR_CUFF_CM, BASAL_ANNULAR_CUFF_CM, z - excursion);
  const wall = smoothstep(0, 0.18, f) * radialShare;
  const rho = Math.hypot(x, y);
  if (wall > 0 && rho > 0.2 && rho < heart.lv.rMax * 2.5 && f < 1) {
    const radialShell = shell ?? (m.shell ??= shellRates(heart, m.tables, m.phase));
    const motion = heart.regionalMeanFrac > 0 ? lvRegionalMotion(heart.segAmp, az, f) : 1;
    const profile = lvProfileG(heart.lv.shape, f) * ellipseFactor(heart.lv.shape.ratio, az);
    const endo = (heart.lv.rMax + motion * (radialShell.radius - heart.lv.rMax)) * profile;
    // A layer at constant transmural fraction moves at dR/dt + d(thickness)/dt.
    // Recover its ED depth from the instantaneous wall stretch.
    const depth = Math.min(wallThicknessAt(heart, 1, az, f, motion),
      Math.max(0, rho - endo) / wallStretch(radialShell.stretch, motion));
    const radial = wall * motion * (radialShell.radial * profile + radialShell.thickening * depth);
    const twist = (1 - radialShell.radius / heart.lv.rMax) * motion / LV_TWIST_REF_RADIAL_STRAIN;
    const omega = twist <= 0 || twist >= 1.5 ? 0 :
      -wall * motion * radialShell.radial * (LV_TWIST_BASE_RAD + (LV_TWIST_APEX_RAD - LV_TWIST_BASE_RAD) * f)
      / (heart.lv.rMax * LV_TWIST_REF_RADIAL_STRAIN);
    const shift = (septalShiftAt(radialShell.shiftB, az, f) - septalShiftAt(radialShell.shiftA, az, f)) * radialShell.invDt;
    out.vx += (x / rho * radial - y * omega + wall * shift) / 100;
    out.vy = (y / rho * radial + x * omega) / 100;
  }
}

// Spatial quadrature and sub-cell gradients share one phase. The two
// acceleration samples can retain their own rates without evicting it.
export interface TissueMotionCache { motion?: TissueMotion }
const lastMotion: TissueMotionCache = {};
export function sampleTissueVelocity(
  heart: HeartModel, tables: BeatTables, phase: number,
  x: number, y: number, z: number, structure = -1, swingX = 0,
  cache = lastMotion,
): Velocity {
  let motion = cache.motion;
  if (motion?.phase !== phase || motion.heart !== heart || motion.tables !== tables)
    motion = cache.motion = tissueMotion(heart, tables, phase);
  const out = { vx: 0, vy: 0, vz: 0 };
  tissueVelocityInto(motion, x - swingX, y, z, structure, out);
  return out;
}

/** Precomputed per-frame myocardial and valve-leaflet velocity rates for zero-allocation Color clutter sampling. */
export interface ClutterContext {
  swingX: number;
  annulusZ: number;
  motion: TissueMotion;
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
  const vMvMps = clampLeafletSpeed((sPlus.mvOpen - sMinus.mvOpen) * inv2Dt);
  const vAvMps = clampLeafletSpeed((sPlus.avOpen - sMinus.avOpen) * inv2Dt);
  const vTvMps = clampLeafletSpeed((sPlus.tvOpen - sMinus.tvOpen) * inv2Dt);
  const vPvMps = clampLeafletSpeed((sPlus.pvOpen - sMinus.pvOpen) * inv2Dt);
  return {
    swingX: hp.swingX,
    annulusZ: hp.zAnn,
    motion: tissueMotion(heart, tables, phase),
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

  // Both the CPU field and the alpha channel of the deferred GPU flow
  // texture take this same projected velocity (colorFieldDriver.ts).
  tissueVelocityInto(ctx.motion, x, y, z, structure, CLUTTER_VEC_TMP);
  return -(CLUTTER_VEC_TMP.vx * dhx + CLUTTER_VEC_TMP.vy * dhy + CLUTTER_VEC_TMP.vz * dhz);
}
