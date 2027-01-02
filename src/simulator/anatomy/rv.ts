import { myocardialZ } from './basalMotion';
import { apicalBundleWeight, lvCavityRadius, lvRadialOffsetFactor, type LvProfileTable } from './lvShape';
import { latticeNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import { smax, smin } from './sdf';
import { lvRegionalMotion, regionalCavityOffset } from './lvGeometry';
import { septalApicalShift, septalCrestFactor, septalDChordGapCm, septalDChordRadialCm, septalShoulder, septalShiftAt, wallThicknessAt } from './lvWall';
import { tvShortening, TWO_PI, skirtOffsetAt, tvInflowSdf, type SkirtDesc } from './valveSkirt';
import type { AnchorsCached } from './anchors';
import type { HeartModel } from './heartModel';
import type { ChamberPose } from './heartPose';
import { makeMyoFrame, transportMyoFrame } from './myoFrame';
import type { TissueSample } from './tissue';

/** Scratch buffers shared by the RV helpers (single-threaded classifier). */
/** Scratch of `rvCrescent` for the radii of `rvRadii` (single-threaded, never leaves this module). */
const rvRad = new Float64Array(4);

/** Oblique deep bundles turn into a mostly circumferential superficial sheet.
 * Nominal material angles, before the RV chart's nonuniform shortening. */
export function rvHelixDeg(u: number): number {
  return -12 + 56 * (1 - u) * (1 - u);
}

/**
 * Unroll the crescent to a reference cylinder at a nominal ED radius. A material
 * point at azimuth, TAPSE-corrected height and depth u keeps the same coordinates
 * even when the crescent collapses or stretches nonuniformly. Signed d preserves
 * distinct speckle in the trabeculae inside the endocardial surface.
 */
export function rvMaterialFrame(
  out: TissueSample, m: HeartModel, hp: ChamberPose, A: AnchorsCached,
  x: number, y: number, z: number, z0: number, d: number, fw: number,
): void {
  const r = Math.sqrt(x * x + y * y);
  const u = Math.min(1, Math.max(0, d / fw));
  const r0 = m.lv.rMax + m.lv.ivsd + 0.5 * A.rvT + (d / fw) * m.anatomy.rv.freeWallThicknessCm;
  const apex = A.rvApexFrac * m.lv.lengthCm;
  if (hp.basal) z0 = myocardialZ(z, A.tvCenter.z, apex, hp.basal.rv);
  const span = Math.max(0.5, apex - A.tvCenter.z - hp.tvZ);
  const ls = z > apex - span && z < apex ? span / Math.max(0.5, span + hp.tvZ) : 1;
  // Use the meridional tangent of the free wall on both faces. At a basal
  // fold its radial projection can vanish, where the axial chart ends.
  const nr = (out.nx * x + out.ny * y) / Math.max(1e-7, r);
  const slope = -out.nz * nr / Math.max(0.01, nr * nr);
  const scale = r0 / Math.max(1e-7, r);
  transportMyoFrame(
    out.myo ??= makeMyoFrame(), u, x * scale, y * scale, z0,
    1, 0, Math.max(1e-7, r / r0), ls * Math.sqrt(1 + slope * slope), 0, slope, 0,
    m.atrialVolumeReference || m.calibratingChambers ? undefined : rvHelixDeg(u),
  );
}

/** RV crescent azimuthal profile over u ∈ (0, 1) between the grooves: rounded tips, plateau, fullest at the inflow (A4C direction). */
export function rvAzProfile(rvAzA: number, rvAzP: number, u: number): number {
  const sn = Math.sin(Math.PI * u);
  const uIn = (Math.PI + 0.04 - rvAzA) / (rvAzP - rvAzA);
  const inflow = Math.exp(-((u - uIn) * (u - uIn)) / (2 * 0.18 * 0.18));
  return Math.pow(Math.min(1, Math.max(0, sn) / 0.75), 0.7) * (0.85 + 0.15 * inflow);
}

/**
 * Basal boundary of the RV crescent (z, heart frame) at groove fraction u: the tricuspid plane for the inflow and the
 * body, rising 2.6 cm into the infundibulum over the anterior third. The inflow descends with the annulus (tvZ); the
 * infundibulum with the pulmonary root (pvZ, decision 111). Until decision 133 the whole floor followed the annulus, so
 * the base of the outflow dropped 2 cm with TAPSE and the short axis of the great vessels lost the tract in systole.
 * `off` is the annulus offset above the point (saddle and tilt, decision 138): the floor follows the annulus.
 */
export function rvFloorZ(tvCz: number, tvZ: number, pvZ: number, u: number, off: number): number {
  const uInf = 0.35;
  // Transition longitudinal basal descent smoothly from the pulmonary root (pvZ) across the
  // infundibular junction (u ∈ [0.20, 0.60]) to the tricuspid annulus (tvZ) so PSAX-AV never
  // carves an abrupt 1.4 cm axial step right beside rvotA while remaining bit-identical at ED.
  const wd = Math.min(1, Math.max(0, (u - 0.2) / 0.4));
  const descent = pvZ + (tvZ - pvZ) * wd * wd * (3 - 2 * wd);
  if (u >= uInf) return tvCz + descent + off;
  const w = u / uInf;
  return tvCz + descent + off * w - 2.6 * (1 - w);
}

/**
 * Fraction of the RV crescent's cavity thickness lost at full contraction by a normal right ventricle, at groove
 * fraction u: tapering smoothly from RV_INFUNDIBULAR_RADIAL_CONTRACTION at the anterior infundibulum to
 * RV_BODY_RADIAL_CONTRACTION across the body and inflow (homogeneous bellows-like contraction without focal
 * pinching at the RVOT junction; Geva et al., Circulation 1998; Ho & Nihoyannopoulos, Heart 2006).
 * `rvRadialScale` scales it by the case's systolic function.
 */
export const RV_INFUNDIBULAR_RADIAL_CONTRACTION = 0.3;
export const RV_BODY_RADIAL_CONTRACTION = 0.45;

export function rvRadialContraction(u: number): number {
  const s = Math.min(1, Math.max(0, u / 0.5));
  return (
    RV_INFUNDIBULAR_RADIAL_CONTRACTION +
    (RV_BODY_RADIAL_CONTRACTION - RV_INFUNDIBULAR_RADIAL_CONTRACTION) * s * s * (3 - 2 * s)
  );
}

/** Height (cm) apical of the tricuspid plane down to which the free wall stays at the annulus at ED (decision 243). */
export const RV_HINGE_PLATEAU_CM = 1;
/** Height (cm) over which the free wall leaves the annulus for the crescent at ED (decision 243). */
export const RV_HINGE_CM = 3;
/** Azimuth (rad) beyond the edge of the tricuspid annulus over which the hanging of the free wall fades at ED (decision 243). */
export const RV_HINGE_FADE_RAD = 0.3;

/**
 * How much of the free wall hangs from the tricuspid annulus (decision 243), at height h (cm) apical of the tricuspid
 * plane, `dAz` (rad) from the azimuth of the annulus centre (spanning ±`halfAz`), and systolic radial state `sRad` ∈ [0, 1].
 * At diastole (`sRad = 0`, open leaflets) it matches the calibrated end-diastolic inlet exactly (1 cm plateau, 3 cm ramp,
 * 0.3 rad azimuthal fade); during systole (`sRad → 1`, closed leaflets), the collar shortens smoothly to the annular
 * attachment (0.25 cm plateau, 2.0 cm ramp) and widens azimuthally (0.65 rad) so the basal free wall contracts
 * homogeneously with the rest of the ventricle without a 4 cm rigid shelf or anterolateral cliff.
 */
export function rvHingeWeight(dAz: number, halfAz: number, h: number, sRad: number): number {
  const sc = Math.min(1, Math.max(0, sRad));
  const fade = RV_HINGE_FADE_RAD + 0.35 * sc;
  const plateau = RV_HINGE_PLATEAU_CM * (1 - 0.75 * sc);
  const ramp = RV_HINGE_CM * (1 - 0.3333333333333333 * sc);
  const a = Math.min(1, Math.max(0, (halfAz + fade - dAz) / fade));
  const g = Math.min(1, Math.max(0, (h - plateau) / ramp));
  return a * a * (3 - 2 * a) * (1 - g * g * (3 - 2 * g));
}

/**
 * Distance (cm) from the LV axis to the far edge of a tricuspid annulus of radius R whose centre is `rc` from the axis,
 * along an azimuth `dAz` (rad) from that centre; past the annulus, the distance to where the azimuth is tangent to it.
 */
export function rvHingeRadius(rc: number, R: number, dAz: number): number {
  const sn = rc * Math.sin(dAz);
  return rc * Math.cos(dAz) + Math.sqrt(Math.max(0, R * R - sn * sn));
}

/** Depth (cm) below the tricuspid hinges down to which the inflow column may stand out of the free wall (decision 243). */
export const RV_INFLOW_REACH_CM = 0.5;

/**
 * Slack (cm) of the inflow column beyond the free wall at height h (cm) apical of the hinges (decision 243): 1.5 cm per
 * cm short of RV_INFLOW_REACH_CM, none beyond it, where the wall hanging from the annulus holds the inlet.
 */
export function rvInflowSlack(h: number): number {
  return 1.5 * Math.max(0, RV_INFLOW_REACH_CM - h);
}

/**
 * The tricuspid inflow column held inside the free wall at `rOut` (decision 243): it joins the orifice to the cavity at
 * the hinges and RV_INFLOW_REACH_CM below them stays within the wall.
 */
export function rvInflowSdf(
  x: number,
  y: number,
  z: number,
  tv: SkirtDesc,
  tvZ: number,
  rOut: number,
  smooth = false,
): number {
  const h = z - (tv.cz + skirtOffsetAt(tv, x, y, smooth));
  return Math.max(tvInflowSdf(x, y, z, tv, tvZ), Math.hypot(x, y) - rOut - rvInflowSlack(h));
}

/**
 * Radial state of the right ventricular free wall (0 relaxed, 1 fully contracted) (decision 243): the global contraction,
 * but never more than the excursion of the annulus the wall hangs from over the case's TAPSE, so the wall relaxes with
 * whichever of the two relaxes first. With the contraction alone, which relaxes after the tricuspid annulus has recoiled
 * (0.85 against 0.71 at 0.60 of the normal cycle), the band of free wall hanging from the rising annulus swept inward over
 * a still contracted body in early diastole; with the excursion alone, the fibrillation case, whose annulus is still 30 %
 * displaced when its next beat begins, entered systole with its wall partly contracted (end-diastolic volume 90 mL
 * against 108). Without a TAPSE it is the contraction.
 */
export function rvRadialState(tvZ: number, tapseCm: number, contraction: number): number {
  return tapseCm > 0 ? Math.min(contraction, Math.max(0, tvZ / tapseCm)) : contraction;
}

/** TAPSE of the reference normal heart (cm), against which a case's right ventricular systolic function is scaled. */
export const RV_REFERENCE_TAPSE_CM = 2.2;
/**
 * Radial contraction of a case's right ventricle relative to a normal one, from its TAPSE: (TAPSE / 2.2)^1.5 (decision
 * 220). The cases declare their right ventricular systolic function only through TAPSE and S′, and the free wall that
 * shortens is the one that moves inward. The exponent makes the geometric ejection fraction cross 45 % near a TAPSE of
 * 1.7 cm, the two thresholds of right ventricular dysfunction in the guidelines (Rudski et al., JASE 2010): 47.8 % at
 * 1.8 cm, 41.3 % at 1.6 and 39.0 % at 1.3; with the TAPSE ratio itself the 1.6 cm case read 45.7 %.
 */
export function rvRadialScale(tapseCm: number): number {
  return Math.min(1.2, Math.pow(tapseCm / RV_REFERENCE_TAPSE_CM, 1.5));
}

/**
 * Triangular axial taper of the RV from the tricuspid plane (1) to a rounded apex (0 at zApex); above the plane the
 * infundibulum narrows to 0.85 over 1.5 cm. The narrowing used to be a step at the plane, which descends 2 cm with the
 * annulus in systole: it swept the anterior free wall of the long axis and thinned the crescent there by 0.37 cm at once,
 * the edge where the contraction seemed to end (decision 214).
 */
export function rvAxialTaper(tvPlane: number, zApex: number, z: number): number {
  if (z <= tvPlane) {
    const a = Math.min(1, (tvPlane - z) / 1.5);
    return 1 - 0.15 * a * a * (3 - 2 * a);
  }
  const q = Math.min(1, (z - tvPlane) / Math.max(0.5, zApex - tvPlane));
  // full width through the basal quarter, then a straight taper that rounds off at the apex
  const s = Math.max(0, (q - 0.25) / 0.75);
  return (1 - 0.55 * s) * Math.sqrt(Math.max(0, 1 - s * s * s * s * s));
}

/**
 * RV radii at azimuth/height without trabecular noise: writes [rIn, u, rOut, t] — the inner boundary
 * (LV epicardium + gap, minus septal flattening), the groove fraction u, the outer free-wall endocardium
 * and the cavity thickness t (0 outside the crescent span).
 */
export function rvRadii(
  m: HeartModel,
  A: AnchorsCached,
  prof: LvProfileTable,
  thickK: number,
  zAnn: number,
  lengthNow: number,
  tvZ: number,
  contraction: number,
  septalShiftCm: number,
  rvCollapse: number,
  az: number,
  z: number,
  res: Float64Array,
  radialTvZ = tvZ,
): void {
  const L = m.lv.lengthCm;
  const sh = m.lv.shape;
  const azN = az < 0 ? az + TWO_PI : az;
  const u = (azN - A.rvAzA) / (A.rvAzP - A.rvAzA);
  const levelFrac = Math.min(1, Math.max(0, (z - zAnn) / Math.max(lengthNow, 1)));
  // the LV epicardium as the classifier draws it: a wall that withholds its excursion (lvRegionalMotion) keeps its
  // endocardium out and its thickness, and the crescent rests on it instead of reaching into it
  const motion = m.regionalMeanFrac > 0 ? lvRegionalMotion(m.segAmp, az, levelFrac) : 1;
  const radialFactor = lvRadialOffsetFactor(
    sh,
    prof,
    az,
    m.atrialVolumeReference ? z : Math.max(z, zAnn - 0.09 * lengthNow),
  );
  const rCav =
    lvCavityRadius(sh, prof, az, z) +
    regionalCavityOffset(m.lv, prof.rMax, az, levelFrac, motion) * radialFactor;
  // the septal crest gives its thickness to the ventricle, whose free wall stays (decision 223)
  const wFull = wallThicknessAt(m, thickK, az, levelFrac, motion) * radialFactor;
  // below the tricuspid plane only: above it the space beside the crest is the atrium's (a smooth 0.3 cm step)
  const below = Math.min(1, Math.max(0, (z - (A.tvCenter.z + tvZ - 0.6)) / 0.3));
  const crestLoss = wFull * (1 - septalCrestFactor(az, z - zAnn)) * below * below * (3 - 2 * below);
  const rEpi = rCav + wFull - crestLoss;
  const shift = septalShiftAt(septalShiftCm, az, levelFrac);
  const fineRv = !m.atrialVolumeReference && !m.calibratingChambers;
  const rIn =
    rEpi -
    shift -
    (fineRv
      ? septalShoulder(shift, az) +
        septalApicalShift(septalShiftCm, az, levelFrac) +
        septalDChordRadialCm(septalShiftCm, az, levelFrac)
      : 0) +
    0.05;
  res[0] = rIn;
  res[1] = u;
  // At the two insertion lines the crescent closes. Allow one float precision margin.
  if (u <= 1e-6 || u >= 1 - 1e-6) {
    res[2] = rIn;
    res[3] = 0;
    return;
  }
  const tvPlane = A.tvCenter.z + tvZ;
  const sRad = rvRadialState(radialTvZ, A.rvTapseCm, contraction);
  let rcU = rvRadialContraction(u);
  let hingeS = sRad;
  const zApex = A.rvApexFrac * L;
  const apQ = (z - tvPlane) / Math.max(0.5, zApex - tvPlane);
  if (m.atrialVolumeReference) {
    const sRef = Math.min(1, Math.max(0, (u - 0.15) / 0.35));
    rcU = 0.15 + 0.75 * sRef * sRef * (3 - 2 * sRef);
    hingeS = 0;
  } else if (!m.calibratingChambers) {
    // Preserve an open apical RV lumen at end-systole (PSAX-Apex ES) instead of obliterating the
    // distal crescent to a slit beneath the thickened free wall; exact 0 at ED and basal/mid RV.
    rcU *= 1 - 0.42 * smoothstep(0.73, 0.93, apQ);
  }
  // The D-chord likewise gives its depth to the ventricle and leaves the free wall in place.
  const chordGap = fineRv ? septalDChordGapCm(septalShiftCm, az, levelFrac) : 0;
  const azP = rvAzProfile(A.rvAzA, A.rvAzP, u);
  // Severe pulmonary hypertension (rvT >= 4.5 cm): globular mid-apical RV dilation distal to the
  // tricuspid PISA convergence zone (`apQ > 0.38`) so the RV shares the apex and improves RV/LV
  // balance while keeping basal diameter, TR PISA/CW alignment, and non-PH cases bit-identical.
  // It tapers off before the cap (0.70-0.88): the RV-focused CW line crosses the free wall at
  // apQ 0.82-0.87, and a cap displaced by the full 30 % shortens its myocardial path enough
  // (1.6-5 dB) to compress the TR jet's graded core against its fast edge. The overloaded apex
  // contracts less than the base: part of the dilation (0.10 of 0.35) appears with systole, which
  // keeps the free-wall excursion at 0.87 cm (0.88 without the dilation).
  const phGlob =
    fineRv && A.rvT >= 4.5
      ? 1 + (0.25 + 0.10 * sRad) * smoothstep(0.38, 0.62, apQ) * (1 - smoothstep(0.70, 0.88, apQ))
      : 1;
  let t =
    A.rvT *
    azP *
    rvAxialTaper(tvPlane, zApex, z) *
    phGlob *
    (1 - rcU * sRad * A.rvRadialScale);
  // As the shortened LV widens, the crescent sits at a larger radius.
  // Conserve its sector area (t · (rIn + t/2)) to first order instead
  // of adding blood to the RV as the left wall thickens.
  if (prof.capInwardCm) {
    const widening = 0.5 * (1 - lengthNow / (L - zAnn)) * rCav;
    t -= t * widening / Math.max(1, rIn + chordGap + t);
  }
  if (!m.atrialVolumeReference && sRad > 0) {
    // Above the descending LV base (z < tvCz + 1.25), rIn tracks the narrowing LV epicardium
    // (~0.48 cm systolic pullback) even though the basal anterior RV/RVOT wraps the fixed aortic
    // root rather than the LV cavity; compensate that pullback smoothly over the basal anterior
    // crescent (tapered by azP and smooth ramps at both groove ends) so PSAX-AV ES keeps smooth
    // ~20-25% homogeneous RV/RVOT contraction with zero groove discontinuity, zero systolic
    // outward bulge, and zero change below the systolic tricuspid plane (z >= tvCz + 1.25).
    const zBas = Math.min(1, Math.max(0, (A.tvCenter.z + 1.35 - z) / 1.48));
    const uAnt = Math.min(1, Math.max(0, u / 0.28));
    const uBas = Math.min(1, Math.max(0, (0.84 - u) / 0.32));
    t +=
      1.18 *
      azP *
      sRad *
      A.rvRadialScale *
      (zBas * zBas * (3 - 2 * zBas)) *
      (uAnt * uAnt * (3 - 2 * uAnt)) *
      (uBas * uBas * (3 - 2 * uBas));
  }
  // the free wall hangs from the annulus, which shortens 20 % in systole about its septal edge (decision 243)
  const tvR = A.tvR * (1 - tvShortening(contraction, A.rvRadialScale));
  const tvCx = A.tvCenter.x + (A.tvR - tvR);
  const rc = Math.hypot(tvCx, A.tvCenter.y);
  let dAz = az - Math.atan2(A.tvCenter.y, tvCx);
  dAz = Math.abs(dAz - TWO_PI * Math.round(dAz / TWO_PI));
  const wH = rvHingeWeight(dAz, Math.asin(Math.min(1, tvR / rc)), z - tvPlane, hingeS);
  if (wH > 0) {
    // Round the crease where the tricuspid collar meets the crescent. This
    // leaves the annulus fixed and adds at most 0.35 mm to the transition.
    const delta = rvHingeRadius(rc, tvR, dAz) - rIn - chordGap - crestLoss - t;
    t += wH * (m.atrialVolumeReference || m.calibratingChambers ? Math.max(0, delta) : smax(0, delta, 0.14));
  }
  // tamponade: early-diastolic inward collapse of the anterior/outflow free wall
  if (rvCollapse > 0) {
    const freeWall = Math.sin(Math.PI * u);
    const axial = Math.max(0, 1 - ((z - tvPlane - 0.22 * L) / (0.38 * L)) ** 2);
    t *= 1 - 0.74 * rvCollapse * freeWall * axial;
  }
  res[2] = rIn + chordGap + t + crestLoss;
  res[3] = chordGap + t + crestLoss;
}

/**
 * RV crescent: the cavity lies between the LV epicardium (+ a small gap) and the free-wall endocardium at
 * radial distance rIn + t(az, z): triangular in long axis (widest at the tricuspid plane, rounded apex at
 * rvApexFrac·L), a crescent in short axis whose tips close smoothly at the interventricular grooves, the
 * infundibulum rising above the tricuspid plane in the anterior third, and a coarse trabecular mesh
 * (material coordinates) that fills in the apical third. Writes [signedDistance, rIn, rOut] into `res`.
 */
export function rvCrescent(
  m: HeartModel,
  hp: ChamberPose,
  A: AnchorsCached,
  x: number,
  y: number,
  z: number,
  az: number,
  res: Float64Array,
): void {
  const L = m.lv.lengthCm;
  const zApex = A.rvApexFrac * L;
  const r = Math.hypot(x, y);
  const azN = az < 0 ? az + TWO_PI : az;
  const u0 = (azN - A.rvAzA) / (A.rvAzP - A.rvAzA);
  const outside = u0 <= 1e-6 || u0 >= 1 - 1e-6;
  let dAngA = Math.abs(azN - A.rvAzA);
  if (dAngA > Math.PI) dAngA = TWO_PI - dAngA;
  let dAngP = Math.abs(azN - A.rvAzP);
  if (dAngP > Math.PI) dAngP = TWO_PI - dAngP;
  const isA = dAngA <= dAngP;
  const azEval = outside && !m.atrialVolumeReference ? (isA ? A.rvAzA + 1e-4 : A.rvAzP - 1e-4) : az;
  rvRadii(
    m,
    A,
    hp.prof,
    hp.thickK,
    hp.zAnn,
    hp.lengthNow,
    hp.tvZ,
    hp.state.contraction,
    hp.septalShiftCm,
    hp.rvCollapse,
    azEval,
    z,
    rvRad,
    hp.rvRadialTvZ,
  );
  const rIn = rvRad[0]!,
    u = rvRad[1]!;
  if (outside) {
    if (m.atrialVolumeReference) {
      res[0] = 1e3;
      res[1] = rIn;
      res[2] = rIn;
      return;
    }
    const tvOff = skirtOffsetAt(hp.valves.tv, x, y, !m.atrialVolumeReference);
    const apicalTaper =
      z > 0.25 * L ? 0.12 * Math.min(1, (z - 0.25 * L) / (0.35 * L)) ** 2 : 0;
    const dAng = isA ? dAngA : dAngP;
    const rOutE = rIn + Math.max(0, rvRad[3]! - apicalTaper);
    const dRad = Math.max(rIn - r, r - rOutE, 0);
    const arc = Math.max(r, rIn) * dAng;
    // Steep near-tip ramp (slope 3.5 for first 3.5 mm, unit slope beyond): single rvRadii evaluation at the
    // nearest groove tip stays continuous across both grooves and az = 0 while rounding RvWall tightly (~1.3 mm)
    // without creeping over LV epicardium or letting smin(dRvU, dRvot, 0.6) bleed RvCavity in PSAX-AV.
    const dAz = arc + 2.5 * Math.min(arc, 0.35);
    const zBaseTip = isA
      ? A.tvCenter.z + Math.max(0.25 * hp.pvZ, hp.pvZ) - 0.95
      : Math.max(A.tvCenter.z + tvOff + 0.25 * hp.pvZ, A.tvCenter.z + hp.tvZ + tvOff);
    const dZ = Math.max(0, zBaseTip - z, z - zApex);
    res[0] = Math.max(Math.hypot(dRad, dAz), Math.hypot(dZ, dAz));
    res[1] = rIn;
    res[2] = rIn;
    return;
  }
  let offTv = skirtOffsetAt(hp.valves.tv, x, y, !m.atrialVolumeReference);
  let zBase: number;
  if (m.atrialVolumeReference) {
    zBase =
      u >= 0.35
        ? A.tvCenter.z + hp.tvZ + offTv
        : A.tvCenter.z + hp.pvZ + (hp.tvZ + offTv - hp.pvZ) * (u / 0.35) - 2.6 * (1 - u / 0.35);
  } else {
    // The anterior saddle belongs to the tricuspid hinge. Release its tilt
    // on the way to the pulmonary root, where extrapolating it in full
    // leaves a tongue of basal free wall behind the aortic sinuses.
    offTv *= 1 - smoothstep(1, 3, y - A.tvCenter.y - A.tvR);
    // Keep the basal anterior RV/infundibular floor (u < 0.55) anchored near the aortic/pulmonary root plane
    // during systole (strictly >= ED + 0.25·pvZ so it always descends apically without paradoxical basal motion)
    // while preserving full TAPSE descent across the lateral tricuspid inflow (u >= 0.67, A4C/RV-focused).
    const sRadFloor = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, hp.state.contraction);
    const wdFloor = Math.min(1, Math.max(0, (u - 0.45) / 0.22));
    const descentFloor = hp.pvZ + (hp.tvZ - hp.pvZ) * wdFloor * wdFloor * (3 - 2 * wdFloor);
    const uInfFloor = 0.35 + 0.20 * sRadFloor;
    const zFloorAnalytic =
      u >= uInfFloor
        ? A.tvCenter.z + descentFloor + offTv
        : A.tvCenter.z +
          descentFloor +
          offTv * (u / uInfFloor) -
          Math.min(0.95, 2.6 * (1 - u / uInfFloor));
    const zFloorEd =
      u >= 0.35
        ? A.tvCenter.z + offTv
        : A.tvCenter.z + offTv * (u / 0.35) - Math.min(0.95, 2.6 * (1 - u / 0.35));
    zBase = Math.max(zFloorEd + 0.25 * hp.pvZ, zFloorAnalytic);
  }
  let t = rvRad[3]!;
  // Smooth apical tapering of the RV outer contour; coarse trabeculae live strictly inside the endocardial lumen
  // (`rvTrabecularDepth` in classify/rightVentricle.ts) so the epicardial RV free wall and pericardium stay smooth.
  // Keep the calibrated profile when atrialVolumeReference is set (Rodero CT apparatus baking).
  if (z > 0.25 * L) {
    const w = Math.min(1, (z - 0.25 * L) / (0.35 * L));
    if (m.atrialVolumeReference) {
      const rs = 1 - 0.3 * hp.state.contraction;
      const n =
        latticeNoise3((x / rs) * 1.4 + 3.1, (y / rs) * 1.4 + 9.7, z * 0.9 + 5.3, m.wallNoise) - 0.5;
      t += (0.25 + 0.25 * w) * n - 0.12 * w * w;
    } else {
      t -= 0.12 * w * w;
    }
  }
  const rOut = rIn + Math.max(0, t);
  res[0] = Math.max(rIn - r, r - rOut, zBase - z, z - zApex);
  res[1] = rIn;
  res[2] = rOut;
}

/**
 * Fixed registration and calibration relief in the original spatial chart.
 */
export function rvReferenceTrabecularDepth(z: number, lengthCm: number, az: number): number {
  const L = Math.max(1, lengthCm);
  const w = Math.max(0, Math.min(1, (z - 0.36 * L) / (0.34 * L)));
  const a = az * 0.15915494309189535;
  const t1 = 5 * a + z * 0.24 - 0.25;
  const u1 = Math.abs(t1 - Math.floor(t1 + 0.5)) * 2;
  const t2 = 8 * a - z * 0.29 + 0.15;
  const u2 = Math.abs(t2 - Math.floor(t2 + 0.5)) * 2;
  const t3 = 13 * a + z * 0.19 - 0.35;
  const u3 = Math.abs(t3 - Math.floor(t3 + 0.5)) * 2;
  const c1 = 1 - 2 * u1 * u1 * (3 - 2 * u1);
  const m2 = 1 - u2 * u2 * (3 - 2 * u2);
  const m3 = 1 - u3 * u3 * (3 - 2 * u3);
  return w * (0.28 * Math.max(0, c1) + 0.18 * w * m2 + 0.08 * w * m3);
}

/**
 * One finite oblique strand in the unrolled material chart. The nonuniform
 * centre, length, inclination and breadth depend only on the strand index.
 * Both squared kernels and their first derivatives vanish at their ends.
 */
export function rvStrand(k: number, d: number, f: number): number {
  const seed = k * (k + 4) + 7;
  const a = seed * 0.037;
  const b = seed * 0.083;
  const c = seed * 0.053;
  const u = a - Math.floor(a) - 0.5;
  const v = b - Math.floor(b) - 0.5;
  const w = c - Math.floor(c) - 0.5;
  const axial = (f - 0.71 - 0.29 * v) / (0.31 + 0.10 * w);
  const lateral = (d - 0.28 * u - 0.14 * w * axial) / (0.71 + 0.13 * v);
  const core = Math.max(0, 1 - lateral * lateral);
  const tip = Math.max(0, 1 - axial * axial);
  return (1 + 0.28 * u) * core * core * tip * tip;
}

/** Only the two neighbours can contribute (maximum offset + width < 1).
 * Wrap their indices once per turn to carry the same strand through ±π. */
export function rvStrandPair(az: number, f: number, pitch: number, count: number): number {
  const n = Math.max(1, count);
  const angle = az * 0.15915494309189535 * n + pitch * (f - 0.6);
  const i = Math.floor(angle);
  const k = i - n * Math.floor(i / n);
  const d = angle - i;
  return rvStrand(k, d, f) + rvStrand(k + 1 === n ? 0 : k + 1, d - 1, f);
}

/** A rounded muscle bundle with finite width. Integer winding counts in
 * the calling chart keep each crest continuous across the angular seam. */
export function rvBundle(phase: number): number {
  const u = 2.75 * (phase - Math.floor(phase + 0.5));
  const h = Math.max(0, 1 - u * u);
  return h * h;
}

/** RV relief in cm at end-diastolic height mz. Keep the inflow smooth. */
export function rvTrabecularDepth(mz: number, lengthCm: number, az: number): number {
  const f = mz / Math.max(1, lengthCm);
  if (f <= 0.36) return 0;
  const x = Math.min(1, (f - 0.36) / 0.34);
  const w = x * x * (3 - 2 * x);
  const a = rvStrandPair(az - 0.196, f, 4.85, 15);
  const b = rvStrandPair(az - 0.13, f, -6.65, 21);
  // Raise the crossing bundles at the expense of the intervening grooves.
  // A broader, more longitudinal family fans into the apical free wall.
  const fan = rvStrandPair(az + 0.91, f, -2.8, 11);
  const apical = smoothstep(0.57, 0.69, f) * apicalBundleWeight(az);
  const base = 0.014 + 0.26 * a + 0.196 * b + apical * (0.12 * a * b + 0.10 * fan - 0.08 * a - 0.06 * b);
  // The broad, longitudinal ridges used to merge into a thick smooth
  // sleeve in the inflow plane. Separate them with blood-filled recesses.
  // Branching oblique bundles follow the same shortening material chart
  // and replace part of the old sleeve rather than adding a second layer.
  const angle = az * 0.15915494309189535;
  const transverse = rvBundle(9 * angle + 11.8 * (f - 0.64) + 0.18 * a + 0.45);
  const oblique = rvBundle(14 * angle - 8.3 * (f - 0.62) - 0.13 * b + 0.27);
  const mesh = (0.335 + 0.08 * b) * transverse + (0.18 + 0.08 * fan) * oblique;
  return w * (base + smoothstep(0.49, 0.67, f) * (0.89 - 0.77 * apicalBundleWeight(az)) * (mesh - 0.78 * base));
}

/** Compensate the loss of trabecular volume during shortening. The smooth
 * cap retains at least 32% of the local crescent even at the apical tips. */
export function rvTrabecularInset(mz: number, lengthCm: number, az: number, width: number, e: number): number {
  if (width <= 0) return 0;
  // The ridges stand out most near full radial shortening, while tapering systolic compaction
  // in the distal apical third (`f > 0.70`) so PSAX-Apex ES keeps a clear dark RV lumen instead
  // of obliterating into a solid white cap.
  const apCalm = 1 - 0.55 * smoothstep(0.70, 0.90, mz / Math.max(1, lengthCm));
  const depth = rvTrabecularDepth(mz, lengthCm, az) * (1 + e * apCalm * (0.24 + 0.84 * e * e));
  const maxShare = 0.68 - 0.22 * (1 - apCalm) * smoothstep(0.25, 0.75, e);
  return smin(depth, maxShare * width, 0.08 * width);
}

/** Smooth septomarginal ridge at the moderator band insertion. The two
 * insets together leave at least 12% of the local crescent open. */
export function rvSeptomarginalInset(f: number, az: number, width: number): number {
  if (width <= 0) return 0;
  const u = ((az < 0 ? az + Math.PI : az - Math.PI) - 0.04 + 0.15 * (f - 0.60)) / 0.12;
  const v = (f - 0.56) / 0.32;
  const cu = Math.max(0, 1 - u * u), cv = Math.max(0, 1 - v * v);
  return smin(0.19 * cu * cu * cv * cv, 0.20 * width, 0.02 * width);
}
