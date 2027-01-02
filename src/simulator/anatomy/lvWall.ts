import { smoothstep } from '@/core/vec3';
import { apicalBundleWeight, axialWallFactor } from './lvShape';
import { latticeNoise3 } from '@/core/noise';
import { RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD } from './lvSegments';
import { lvRegionalMotion, segmentAmplitudes } from './lvGeometry';
import type { AnatomyConfig } from '@/cases/schema';
import type { HeartModel } from './heartModel';

/**
 * Share of the septal thickness in the wall at azimuth `az` (rad): 1 on the septum, the wall between the RV insertions
 * `rvAzA` and `rvAzP` (the anteroseptal and inferoseptal walls of lvSegments.ts), 0 on the free wall, and a smoothstep
 * across ±0.2 rad (11.5°) of each insertion. It was 0.5 − 0.5·cos(az), centred on the septum of the A4C: ivsd only at the
 * inferoseptal 180° and lvpwd only at the anterolateral 0°, while the PLAX caliper crosses the anteroseptal wall at
 * 120° and the inferolateral at −60°, where it gave 0.75 and 0.25. HOCM (2.1 / 1.1 cm declared) then measured 1.88 cm of
 * septum and 1.36 cm of posterior wall at the level of the mitral tips in PLAX, SIV/PP 1.38 instead of 1.91.
 * The transition is narrower than the 28° from the anterior insertion to the PLAX (and PSAX) caliper line and the 20°
 * from the inferior insertion to the A4C one. The smoothstep is antisymmetric about each insertion, so the share
 * integrates to the septal arc exactly (meanWallThicknessCm). Translated to GLSL (glslGenerated.ts).
 */
export function septalShare(az: number, rvAzA: number, rvAzP: number): number {
  const d = az - (rvAzA + rvAzP) * 0.5;
  // angular distance from the septal centre, in [0, π]
  const off = Math.abs(d - 2 * Math.PI * Math.floor(d / (2 * Math.PI) + 0.5));
  const t = Math.min(1, Math.max(0, ((rvAzP - rvAzA) * 0.5 + 0.2 - off) / 0.4));
  return t * t * (3 - 2 * t);
}

/**
 * End-diastolic base thickness (cm) averaged around the circumference: the free wall, and the septum over its share of
 * it ((rvAzP − rvAzA) / 2π = 0.33). The shell volume that the systolic thickening conserves is the wall as drawn; with
 * the septal share centred on the A4C the mean was (ivsd + lvpwd) / 2.
 */
export function meanWallThicknessCm(ivsd: number, lvpwd: number): number {
  return (
    lvpwd + ((ivsd - lvpwd) * (RV_GROOVE_INFERIOR_RAD - RV_GROOVE_ANTERIOR_RAD)) / (2 * Math.PI)
  );
}

/**
 * Gain of the low-frequency thickness modulation: the wall varies by up to ±WALL_MODULATION_GAIN / 2 at the base, fading
 * to none at the apical cap. It was 0.28 (±14 %), more than the 12 % the protocol grants SIVd and PPd: at the caliper
 * sites of the 12 cases it moved the drawn wall by −11.4 … +10.8 % (rms 5.8 % over the basal ring), so that an exact
 * caliper could fail a case. At 0.08 (at most ±3.6 % at those sites, rms 1.6 %) it takes under a third of the
 * tolerance and leaves the rest to the caliper. Shared with GLSL (glslHeartChambers.ts).
 */
export const WALL_MODULATION_GAIN = 0.08;
/**
 * Maximum chronic transmural infarct scar thinning fraction (28 %, e.g. 0.90 -> 0.65 cm) applied
 * only when a heart carries chronic fibrotic scar (`scarBackscatterDb > 0`) at akinetic segments
 * (`motion < 0.5`). Leaves the endocardium, cavity volumes, remote viable myocardium, non-scarred
 * hearts, and Rodero CT (`atrialVolumeReference`) 100 % bit-identical. Shared with GLSL.
 */
export const SCAR_WALL_THIN_FRAC = 0.28;

/** Chronic transmural scar thinning factor (1.0 on viable/non-scarred walls & Rodero CT; down to 1 - SCAR_WALL_THIN_FRAC at akinesia). */
export function chronicScarThinFactor(
  scarBackscatterDb: number,
  motion: number,
  reference = false,
): number {
  if (reference || !(scarBackscatterDb > 0)) return 1;
  const scar = Math.min(1, Math.max(0, (0.5 - motion) / 0.4));
  return 1 - SCAR_WALL_THIN_FRAC * scar;
}

/** The polar cap is independent of azimuth. Include the same shared
 * hypertrophy, scar and motion as the wall evaluated at the pole. */
export function apicalThickeningCm(m: HeartModel, thickK: number): number {
  const motion = Math.min(1, m.segAmp[17]!);
  return wallThicknessAt(m, 1, 0, 1, motion) * (wallStretch(thickK, motion) - 1);
}

/** The same through-wall stretch is inverted by the myocardial scatterers. */
export function wallStretch(thickK: number, motion: number): number {
  return Math.max(0.6, 1 + (thickK - 1) * motion);
}

/**
 * Effective end-diastolic PLAX posterior wall thickness (cm) at the standard ASE mitral-tip caliper
 * site (basal inferolateral azimuth −60°, levelFrac ≈ 0.23): exact `anatomy.lv.lvpwdCm` on all
 * non-scarred hearts, and scar-thinned when chronic transmural infarction involves the basal
 * inferolateral wall. Keeps `groundTruth.lv.lvpwdCm`, `measureModel`, `autoPlax`, and learner
 * calipers aligned with the rendered 3D anatomy.
 */
export function effectivePlaxLvpwdCm(anatomy: AnatomyConfig): number {
  const base = anatomy.lv.lvpwdCm;
  if (!(anatomy.lv.scarBackscatterDb > 0) || anatomy.wallMotion.length === 0) return base;
  const amp = segmentAmplitudes(anatomy);
  const levelFrac = Math.min(0.45, 2.0 / Math.max(4, anatomy.lv.lengthEdCm));
  const motion = lvRegionalMotion(amp, -Math.PI / 3, levelFrac);
  return base * chronicScarThinFactor(anatomy.lv.scarBackscatterDb, motion);
}

/**
 * Local LV wall thickness (cm) at azimuth/level: the end-diastolic thickness of the septum (`ivsd`) between the RV
 * insertions and of the free wall (`lvpwd`) elsewhere (`septalShare`), systolic thickening from wall incompressibility,
 * and a low-frequency modulation around the wall.
 *
 * The thickening follows the local radial excursion: `motion` is the share of the normal excursion the wall makes here
 * (`lvRegionalMotion`; `regionalCavityOffset` holds its endocardium back by the rest), and an incompressible wall
 * thickens, to first order, in proportion to how far its endocardium moves in (δt ≈ δr·t/(r + t)), so it gains that share
 * of the normal thickening thickK − 1. An akinetic wall keeps its end-diastolic thickness and its epicardium stays; a
 * dyskinetic one (motion < 0), pushed out, thins. It kept 0.35 + 0.65·amplitude of the thickening: the akinetic
 * mid inferior segment of the inferior infarction (amplitude 0.1) thickened 18 % (0.90 → 1.06 cm at end-systole) with
 * 0.5 mm of endocardial excursion, and its epicardium moved 1.1 mm outward; it now thickens 4.4 % with 0.8 mm (a tenth
 * of the normal walls' 42 % and 8 mm), and its epicardium moves 0.4 mm in.
 */
export function wallThicknessAt(
  m: HeartModel,
  thickK: number,
  az: number,
  levelFrac: number,
  motion: number,
): number {
  const lv = m.lv;
  const sep = septalShare(az, RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD);
  const tBase = lv.lvpwd + (lv.ivsd - lv.lvpwd) * sep;
  // Carry a fraction of concentric hypertrophy into the apical cap.
  // Only the thickness shared by both walls beyond 1 cm contributes,
  // so the pole stays independent of azimuth and of isolated septal bulk.
  const cap = m.atrialVolumeReference || m.calibratingChambers
    ? 0
    : 0.06 * Math.max(0, Math.min(lv.ivsd, lv.lvpwd) - 1) * smoothstep(0.85, 1, levelFrac);
  const fineLv = !m.atrialVolumeReference && !m.calibratingChambers;
  // Physiological distal tapering across the PSAX-APEX ring (levelFrac ~0.76–0.98), strictly 1.0
  // for PLAX/mid walls (<= 0.76) and returning to 1.0 at the polar cap so gCNR, basalDiameters,
  // and A2C mirrored ED arch stay invariant while ED apical wall drops toward physiological ~0.72 cm.
  const apicalThin = fineLv
    ? 1 - 0.24 * (1 - sep) * smoothstep(0.76, 0.84, levelFrac) * (1 - smoothstep(0.92, 0.98, levelFrac))
    : 1;
  // Subtle multi-harmonic mid-LV organic contour (strictly 1.0 at basal/mid <= 0.51, apical cap >= 0.88,
  // and canonical A4C/A2C/PLAX meridians via sin(3*az)/sin(6*az) while breaking PSAX-PM circularity).
  const midOrg = fineLv
    ? 1 + (0.025 * Math.sin(3 * az) + 0.015 * Math.sin(6 * az)) * smoothstep(0.51, 0.64, levelFrac) * (1 - smoothstep(0.74, 0.88, levelFrac))
    : 1;
  const tED = tBase * axialWallFactor(levelFrac, lv.apexT / tBase) * apicalThin * midOrg + cap;
  // low-frequency thickness modulation (at most ±4 % at the base, fading to none at the apical cap)
  const wallMod =
    1 +
    WALL_MODULATION_GAIN *
      (latticeNoise3(
        Math.cos(az) * 1.6 + 7.3,
        Math.sin(az) * 1.6 + 2.1,
        levelFrac * 2.4,
        m.wallNoise,
      ) -
        0.5) *
      (1 - levelFrac * levelFrac);
  return (
    tED *
    wallStretch(thickK, motion) *
    wallMod *
    chronicScarThinFactor(m.anatomy.lv.scarBackscatterDb, motion, Boolean(m.atrialVolumeReference))
  );
}

/** Septal shift toward the LV (cm) at azimuth/level: widens across the interventricular septum to produce a crisp straight-chord D-shape under RV pressure overload. */
export function septalShiftAt(shiftCm: number, az: number, levelFrac: number): number {
  if (shiftCm <= 0) return 0;
  const c = -Math.cos(az); // 1 at the septum (az = π)
  if (c <= 0) return 0;
  const zw = 1 - Math.pow((levelFrac - 0.45) / 0.45, 2);
  if (zw <= 0) return 0;
  const flatBlend = Math.min(1, Math.max(0, (shiftCm - 0.44) / 0.30));
  return shiftCm * c * c * (1 + 1.28 * flatBlend * (1 - c)) * zw;
}

/** Mid-to-apical extension of straight-chord D-sign flattening under severe RV pressure overload
 * (`shiftCm > 0.44`) for `levelFrac ∈ (0.36, 0.96)`, gated on fine analytic anatomy so chamber
 * calibration and basal PLAX ED/ES calipers (`levelFrac <= 0.30`) stay bit-exact while BOTH ED
 * and ES `PSAX-PM` and `PSAX-Apex` show a crisp straight D-shaped septum without shifting systolic
 * A4C TR CW alignment (`sin²(az) = 0` at `az = π`). Mirrored 1:1 in GLSL (`glslGenerated.ts`). */
export function septalApicalShift(shiftCm: number, az: number, levelFrac: number): number {
  if (shiftCm <= 0.44 || levelFrac <= 0.40 || levelFrac >= 0.96) return 0;
  const c = -Math.cos(az);
  if (c <= 0) return 0;
  const flatBlend = Math.min(1, Math.max(0, (shiftCm - 0.44) / 0.30));
  // Pure anteroseptal/inferoseptal shoulder chord straightener in PSAX-PM (levelFrac 0.40..0.60):
  // strictly 0 at az = π (A4C meridian / moderator band / TR CW path) and at levelFrac >= 0.60.
  const s2 = 1 - c * c;
  const pmWin = smoothstep(0.40, 0.48, levelFrac) * (1 - smoothstep(0.55, 0.61, levelFrac));
  const esShoulder = smoothstep(0.62, 0.84, shiftCm) * 1.15 * pmWin * c * c * s2;
  let apExtra = 0;
  if (levelFrac > 0.58) {
    const apT = (levelFrac - 0.58) / 0.38;
    apExtra = shiftCm * c * c * (1 + 1.28 * flatBlend * (1 - c)) * 1.52 * flatBlend * apT * apT * (1 - apT);
  }
  return esShoulder + apExtra;
}

/** Redistribute septal flattening across the true anteroseptal-to-inferoseptal RV-facing arc
 * (midpoint ~132°, zero at tricuspid azimuths ±PI) under severe RV pressure overload so BOTH
 * end-diastole and end-systole show a clear straight flat septal chord ("D-sign"). */
export function septalShoulder(shift: number, az: number): number {
  if (shift <= 0.36) return 0;
  const c = Math.max(0, -Math.cos(az));
  const uSep = Math.max(0, (Math.cos(az - 2.30) - 0.70) / 0.30);
  const u3 = uSep * uSep * uSep;
  // At peak systolic PH mid-cavity shift (> 0.68 cm), moderate the local 132° anteroseptal spike
  // while widening straight-chord flattening across both diastolic (0.36..0.58) and systolic
  // (0.55..0.94) PH regimes; strictly 0 for shift <= 0.36 so basal PLAX calipers stay bit-identical.
  const esTame = 1 - 0.62 * smoothstep(0.68, 0.94, shift);
  return (
    smoothstep(0.55, 0.94, shift) * (c * c * (0.72 * (1 - c) - 0.036) + 0.38 * esTame * u3) +
    smoothstep(0.36, 0.58, shift) * (c * c * (0.48 * (1 - c)) + 0.36 * esTame * u3)
  );
}

/** Center (rad) and half-span (rad) of the radial anteroseptal-to-mid-septal D-chord boost:
 * covers `[1.60, 3.10]` (`azMid = 2.35`, `halfSpan = 0.75`), smoothly zeroing before the A4C
 * inferoseptal meridian (`az = π = 3.1416`, which already carries 100% of `septalShiftAt`) so
 * A4C TR PISA/CW alignment stays bit-identical while PSAX-PM & PSAX-Apex gain a straight chord
 * from the anterior groove (1.60) smoothly into the inferoseptum (π). */
export const SEPTAL_D_CHORD_MID_AZ = 2.35;
export const SEPTAL_D_CHORD_HALF_SPAN = 0.75;
/** True RV-facing septal midpoint (rad) for the orthogonal anterior/inferior ovalization axis. */
export const SEPTAL_D_MID_AZ = 0.5 * (RV_GROOVE_ANTERIOR_RAD + RV_GROOVE_INFERIOR_RAD);

/** Axial window of the D-chord: 0 through the base (PLAX calipers), full at mid level, 0 at the apical cap. */
function septalDChordAxial(levelFrac: number): number {
  if (levelFrac <= 0.30 || levelFrac >= 0.96) return 0;
  return smoothstep(0.30, 0.42, levelFrac) * (1 - smoothstep(0.86, 0.96, levelFrac));
}

/**
 * Septal half of the D-chord (cm, >= 0): what the flattened septum gives up to the right ventricle.
 * `rvRadii` adds it to the crescent, as it does with the septal crest, so the overloaded septum
 * bows away from a free wall that stays against the chest. With the wall following the septum, the
 * anterior RV receded 0.5-0.9 cm from the chest in ejection, and the lung that filled the gap took
 * half of the RVOT signal (PW 0.57 -> 0.28 m/s). Smoothly 0 at the anterior groove (1.60), where
 * the crescent closes.
 */
export function septalDChordGapCm(shiftCm: number, az: number, levelFrac: number): number {
  if (shiftCm <= 0.36) return 0;
  const zw = septalDChordAxial(levelFrac);
  if (zw <= 0) return 0;
  const dSepRaw = az - SEPTAL_D_CHORD_MID_AZ;
  const dSep = dSepRaw - 2 * Math.PI * Math.floor(dSepRaw / (2 * Math.PI) + 0.5);
  if (Math.abs(dSep) >= SEPTAL_D_CHORD_HALF_SPAN) return 0;
  const edGain = smoothstep(0.36, 0.50, shiftCm);
  const esFade = 1 - 0.68 * smoothstep(0.62, 0.86, shiftCm);
  const u = 1 - (dSep / SEPTAL_D_CHORD_HALF_SPAN) * (dSep / SEPTAL_D_CHORD_HALF_SPAN);
  return 0.62 * edGain * esFade * u * u * zw;
}

/**
 * Shared radial D-sign chord flattening (cm, positive = radially inward on the anteroseptal-to-
 * mid-septal arc, negative = gentle volume-conserving outward ovalization on the orthogonal
 * anterior/inferior walls) under severe RV pressure overload (`shiftCm > 0.36`, PH only). Strictly
 * 0 for `levelFrac <= 0.30` (PLAX basal calipers), `>= 0.96` (apical cap), and `az = π` (A4C
 * meridian / TR PISA & CW alignment), and evaluated radially along `(cos(az), sin(az))` in BOTH
 * `lvWallFields` and `rvRadii`. Mirrored 1:1 in `glslHeartChambers.ts`.
 */
export function septalDChordRadialCm(shiftCm: number, az: number, levelFrac: number): number {
  if (shiftCm <= 0.36) return 0;
  const zw = septalDChordAxial(levelFrac);
  if (zw <= 0) return 0;
  const edGain = smoothstep(0.36, 0.50, shiftCm);
  const esFade = 1 - 0.68 * smoothstep(0.62, 0.86, shiftCm);
  const dMidRaw = az - SEPTAL_D_MID_AZ;
  const dMid = dMidRaw - 2 * Math.PI * Math.floor(dMidRaw / (2 * Math.PI) + 0.5);
  const c2 = -Math.cos(2 * dMid);
  const oval = c2 > 0 ? (0.26 * edGain * (0.65 + 0.35 * esFade)) * c2 * c2 : 0;
  return septalDChordGapCm(shiftCm, az, levelFrac) - oval * zw;
}

/** Analytical derivatives `[d/dAz, d/dLevelFrac]` of `septalDChordRadialCm`, then of `septalDChordGapCm`,
 * for the inner and outer surfaces of `rvBandRadiiGradient`. */
export function septalDChordRadialGrad(
  shiftCm: number,
  az: number,
  levelFrac: number,
  out: Float64Array,
): void {
  out.fill(0);
  if (shiftCm <= 0.36 || levelFrac <= 0.30 || levelFrac >= 0.96) return;
  const zUpT = Math.min(1, Math.max(0, (levelFrac - 0.30) / 0.12));
  const zDnT = Math.min(1, Math.max(0, (levelFrac - 0.86) / 0.10));
  const zUp = zUpT * zUpT * (3 - 2 * zUpT);
  const zDn = 1 - zDnT * zDnT * (3 - 2 * zDnT);
  const zw = zUp * zDn;
  if (zw <= 0) return;
  const dZw = (6 * zUpT * (1 - zUpT) / 0.12) * zDn - zUp * (6 * zDnT * (1 - zDnT) / 0.10);
  const edGain = smoothstep(0.36, 0.50, shiftCm);
  const esFade = 1 - 0.68 * smoothstep(0.62, 0.86, shiftCm);
  const dSepRaw = az - SEPTAL_D_CHORD_MID_AZ;
  const dSep = dSepRaw - 2 * Math.PI * Math.floor(dSepRaw / (2 * Math.PI) + 0.5);
  let sep = 0;
  let dSepDeriv = 0;
  if (Math.abs(dSep) < SEPTAL_D_CHORD_HALF_SPAN) {
    const invS2 = 1 / (SEPTAL_D_CHORD_HALF_SPAN * SEPTAL_D_CHORD_HALF_SPAN);
    const u = 1 - dSep * dSep * invS2;
    const k = 0.62 * edGain * esFade;
    sep = k * u * u;
    dSepDeriv = k * (-4 * u * dSep * invS2);
  }
  const dMidRaw = az - SEPTAL_D_MID_AZ;
  const dMid = dMidRaw - 2 * Math.PI * Math.floor(dMidRaw / (2 * Math.PI) + 0.5);
  const c2 = -Math.cos(2 * dMid);
  let oval = 0;
  let dOval = 0;
  if (c2 > 0) {
    const kO = 0.26 * edGain * (0.65 + 0.35 * esFade);
    oval = kO * c2 * c2;
    dOval = kO * 4 * c2 * Math.sin(2 * dMid);
  }
  out[0] = (dSepDeriv - dOval) * zw;
  out[1] = (sep - oval) * dZw;
  out[2] = dSepDeriv * zw;
  out[3] = sep * dZw;
}

/**
 * The septal crest under the membranous septum (decision 223). Beneath the commissure of the non-coronary and right
 * coronary sinuses the muscular septum narrows to the thin membranous septum: by CT 3.0-3.4 mm at 1 mm below it, 4.1-4.7
 * at 2 mm, 6.1-6.9 at 5 mm and 9.7-10.7 at 10 mm (Schamroth Pravda et al., Europace 2024;26:euae109). The model's septum
 * kept its full thickness up to its basal edge, 1.0-1.1 cm right under the aortic annulus. `septalCrestFactor` is the
 * share of the wall thickness kept at azimuth `az` (around the LV axis) and height `zRel` below the mitral annulus: the
 * membranous part (0.2) above SEPTAL_CREST_Z_CM, the CT profile below it (as shares of the thickness 1 cm down), over
 * ±SEPTAL_CREST_HALF_WIDTH around the commissure's azimuth.
 */
export const SEPTAL_CREST_AZ = 2.85;
export const SEPTAL_CREST_HALF_WIDTH = 0.7;
export const SEPTAL_CREST_Z_CM = 0.05;
export function septalCrestFactor(az: number, zRel: number): number {
  let da = Math.abs(az - SEPTAL_CREST_AZ);
  if (da > Math.PI) da = 2 * Math.PI - da;
  if (da >= SEPTAL_CREST_HALF_WIDTH) return 1;
  const cw = Math.cos((da / SEPTAL_CREST_HALF_WIDTH) * (Math.PI / 2));
  const d = zRel - SEPTAL_CREST_Z_CM;
  let f = 1;
  if (d <= 0) f = 0.2;
  else if (d < 0.1) f = 0.2 + 1.1 * d;
  else if (d < 0.2) f = 0.31 + 1.2 * (d - 0.1);
  else if (d < 0.5) f = 0.43 + 0.7 * (d - 0.2);
  else if (d < 1) f = 0.64 + 0.72 * (d - 0.5);
  return 1 - cw * cw * (1 - f);
}

const INV_TAU = 0.15915494309189535;

/** Unit-period C¹ cosine-like polynomial wave in [-1, 1] (zero SPIR-V transcendental expansion). */
function cWave(t: number): number {
  const u = Math.abs(t - Math.floor(t + 0.5)) * 2;
  return 1 - 2 * u * u * (3 - 2 * u);
}

/** Compact C¹ ridge in the unrolled material wall. The wider negative
 * skirt has exactly the same angular integral as the core (1/2.5 of its
 * amplitude). Wrap the displacement, never the individual endpoints. */
export function lvCrest(angle: number, axial: number, invWidth: number): number {
  const d = angle - 2 * Math.PI * Math.floor(angle / (2 * Math.PI) + 0.5);
  const x = d * invWidth;
  const v = Math.max(0, 1 - axial * axial);
  const core = Math.max(0, 1 - x * x);
  const skirt = Math.max(0, 1 - 0.16 * x * x);
  return v * v * (core * core - 0.4 * skirt * skirt);
}

/** Irregular finite muscle bundles. The first two flank the AL and
 * PM shoulders. Opposite obliquities separate the more apical bundles.
 * mz is measured from the resting apex, az has already been untwisted.
 * The negative kernel leaves a short inferoseptal channel between two lips.
 * All terms fade before the pole, where there is no unique azimuth. */
export function lvTrabecularRelief(
  az: number, mz: number, levelFrac: number, coarseCentered: number,
): number {
  if (levelFrac <= 0.45 || levelFrac >= 0.98) return 0;
  // The lateral shoulder stays broad. Fade in the finer forks from the
  // papillary roots to the apical cone, so a fork crossing a ray in
  // systolic twist cannot dominate the radial motion of the compact wall.
  const apical = smoothstep(2 / 3, 0.76, levelFrac) * apicalBundleWeight(az);
  const w = smoothstep(0.54, 0.70, levelFrac) * (1 - smoothstep(0.895, 0.98, levelFrac));
  const ridges =
    0.23 * lvCrest(az + 0.09 - 0.14 * (mz + 3.4), (mz + 2.94) / 1.69, 3.2) +
    0.19 * lvCrest(az + 2.75 + 0.23 * (mz + 3.4), (mz + 3.19) / 1.37, 4.6) +
    0.36 * lvCrest(az - 0.11 + 0.25 * (mz + 1.2), (mz + 1.24) / 1.34, 3.3) +
    0.27 * lvCrest(az + 1.14 - 0.12 * (mz + 1.6), (mz + 1.63) / 1.57, 4.1) +
    0.22 * lvCrest(az - 1.20 - 0.29 * (mz + 1.9), (mz + 1.91) / 1.58, 3.65) -
    0.36 * lvCrest(az + 2.17 - 0.055 * (mz + 1.9), (mz + 1.9) / 1.3, 3.4) +
    0.13 * lvCrest(az - 2.52 + 0.18 * (mz + 1.7), (mz + 1.73) / 1.88, 3.15);
  // Oblique forks carry the two papillary roots into the compact wall.
  // A shorter, finer set crosses the apical bundles. Each crest redistributes
  // the same material from its flanks and fades before the pole.
  const forks =
    0.25 * lvCrest(az - 0.30 - 0.30 * (mz + 3.4), (mz + 2.79) / 1.44, 5.1) +
    0.24 * lvCrest(az + 1.76 - 0.24 * (mz + 3.3), (mz + 2.85) / 1.28, 4.9) +
    0.29 * lvCrest(az + 1.76 + 0.31 * (mz + 3.3), (mz + 2.68) / 1.4, 5.3) +
    0.23 * lvCrest(az + 0.20 + 0.55 * (mz + 1.4), (mz + 1.49) / 1.08, 5.8) +
    0.27 * lvCrest(az - 1.07 - 0.51 * (mz + 1.0), (mz + 1.10) / 1.02, 4.8) +
    0.24 * lvCrest(az - 3.07 - 0.43 * (mz + 1.8), (mz + 1.82) / 1.26, 5.2);
  // Oblique bridges between papillary roots and the distal trabecular
  // network. Short crossing bundles leave different recesses along each
  // meridian. Their axial spacing scales with the ED length, while the
  // primary longitudinal bundles keep their absolute lengths in cm.
  const h = (levelFrac - 0.68) * 8.0;
  const bridges =
    0.22 * lvCrest(az + 0.10 + 0.36 * (h + 0.72), (h + 0.72) / 1.33, 3.9) +
    0.14 * lvCrest(az - 1.16 - 0.44 * (h + 0.45), (h + 0.45) / 1.26, 3.5) +
    0.30 * lvCrest(az + 2.12 - 0.34 * (h + 0.85), (h + 0.85) / 1.02, 3.9) +
    0.27 * lvCrest(az - 3.19 - 0.32 * (h + 0.28), (h + 0.28) / 1.18, 3.3) +
    0.31 * lvCrest(az + 1.08 + 0.41 * (h + 0.08), (h + 0.08) / 1.15, 3.9) +
    0.18 * lvCrest(az - 2.10 + 0.47 * (h - 0.23), (h - 0.23) / 1.20, 4.2);
  const braid = smoothstep(0.465, 0.57, levelFrac) * bridges;
  const distal =
    0.41 * lvCrest(az - 3.18 + 0.43 * (h - 0.76), (h - 0.85) / 1.13, 3.8) +
    0.31 * lvCrest(az + 2.18 - 0.12 * (h - 1.16), (h - 1.22) / 1.22, 2.85) +
    0.34 * lvCrest(az - 1.03 + 0.28 * h, (h - 0.15) / 1.02, 3.7) +
    0.36 * lvCrest(az + 0.05 - 0.30 * (h + 0.10), (h - 0.12) / 1.24, 4.0);
  return 1.14 * braid + w * (smoothstep(0.65, 0.74, levelFrac) * distal + (1.0 + 0.27 * apical) * ridges + 1.12 * apical * forks + 0.145 * coarseCentered);
}

/** Spread the mural end of each cone along its wall. The free tip
 * and the chordal attachment are unchanged. Use depth from the actual
 * endocardium, so a scarred shoulder follows the local excursion. */
export function papillaryShoulder(level: number, depth: number, tangent: number): number {
  const axial = smoothstep(0.36, 0.55, level) * (1 - smoothstep(0.59, 0.72, level));
  const mural = 1 - smoothstep(0.02, 0.53, depth);
  return axial * mural * (0.15 + 0.06 * Math.max(-1, Math.min(1, 2 * tangent)));
}

/**
 * Frozen reference for the original chamber fits and Rodero registration.
 * Multi-scale endocardial trabecular relief (cm, zero-mean, radially monotonic) for the mid-to-apical LV cavity
 * (`levelFrac > 0.45`, keeping the basal/mid PLAX caliper zone `levelFrac <= 0.45` strictly smooth). Evaluates
 * longitudinal/anastomosing muscular ridges in wall-tangent coordinates `(az, mz)` (`∂ridge/∂r ≡ 0` so no detached
 * islands can form along radial rays), weighted stronger on the free and apical walls than on the mid-septum.
 * Mirrored in GLSL (`glslGenerated.ts`).
 */
export function lvReferenceTrabecularRelief(
  az: number,
  mz: number,
  levelFrac: number,
  coarseCentered: number,
): number {
  const u = Math.max(0, Math.min(1, (levelFrac - 0.45) / 0.36));
  if (u <= 0) return 0;
  const w = u * u * (3 - 2 * u);
  const freeShare = 1 - Math.min(1, Math.abs(az) * 0.3183098861837907);
  const freeWeight = 0.72 + 0.46 * (freeShare + 0.48 * w * (1 - freeShare));
  const a = az * INV_TAU;
  const ridge =
    0.128 * cWave(6 * a + mz * 0.22 - 0.25) +
    0.074 * w * cWave(10 * a - mz * 0.28 + 0.14) +
    0.044 * w * cWave(14 * a + mz * 0.19 - 0.33);
  const capT = Math.max(0, Math.min(1, (levelFrac - 0.88) / 0.12));
  const capKeep = 1 - 0.55 * capT * capT * (3 - 2 * capT);
  return w * capKeep * freeWeight * (0.26 * coarseCentered + ridge);
}

/**
 * Longitudinal sulci and C¹-smooth asymmetric multi-headed lobulation (cm) on LV papillary muscles in
 * material coordinates: evaluates purely angular/helical waves (`∂/∂r ≡ 0` outside the smooth inter-papillary
 * transition `my ∈ [-1.05, -0.35]`) so radial rays never carve detached crevices behind akinetic mural
 * shoulders, while giving AL (`my > -0.35`) broader organic ridges and PM (`my < -1.05`) bifid heads.
 * Mirrored in GLSL.
 */
export function papillaryFluting(mx: number, my: number, mz: number): number {
  const tSide = Math.max(0, Math.min(1, (-0.35 - my) / 0.7));
  const sideBias = tSide * tSide * (3 - 2 * tSide);
  const az = mx * mx + my * my > 1e-12 ? Math.atan2(my, mx) : 0;
  const a = az * INV_TAU;
  const primary = cWave((10 + 4 * sideBias) * a + mz * 0.22 - 0.15 + 0.32 * sideBias);
  const bifid = cWave((18 + 6 * sideBias) * a - mz * 0.26 + 0.24 * sideBias);
  return (0.036 + 0.01 * sideBias) * primary + (0.016 + 0.008 * sideBias) * bifid - 0.024;
}


export { PLAX_EDD_Z_CM } from './anatomyConstants';
