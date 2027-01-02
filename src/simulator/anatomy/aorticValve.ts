/**
 * Aortic root profile and semilunar cusps (decision 79), in root coordinates: t along the root axis from the annulus
 * (the plane of the cusp nadirs, positive toward the aorta), r from the axis and φ around it in the e1/e2 basis.
 *
 * Each cusp is a pocket hung from a crown-shaped attachment on the sinus wall: its nadir at the annulus and its two
 * ends at the commissures, just below the sinotubular junction. It is described by one radial profile per azimuth, so a
 * short-axis section crosses it along a curve and a long-axis section along a line. Closed, every profile runs from
 * its attachment to the centre: the belly first inward and slightly toward the ventricle, then up to the bottom of the
 * coaptation zone. Toward the commissures the profiles rise along the edge of the coaptation surfaces, the bands where
 * adjacent cusps press together on the lines from the centre to each commissure (the Y of the short axis). Open, the
 * profiles lie along the sinus wall. Normal geometry: effective height (annulus to the centre of the free margin) ≈ 9 mm,
 * coaptation height 4-5 mm, geometric height > 16 mm.
 *
 * It replaced flat two-segment sheets hinged on a flat ring (decision 46): closed, their straight free edges drew a
 * triangle in every short-axis section instead of a Y, the free margin sat 13.5 mm above the annulus, and a thickness
 * floor made normal cusps 1.2-1.4 mm thick, as bright as the root wall in the long axis.
 */
import type { AnatomyConfig } from '@/cases/schema';
import { acousticCos, acousticSin } from '@/core/acousticTrig';
import { smoothstep } from '@/core/vec3';
import { calcificRelief } from './valveMineral';

/** Aortic root levels along its axis from the annulus (cm): widest sinus, sinotubular waist, start of the tubular ascending aorta. */
export const ROOT_SINUS_T = 0.95;
/**
 * Height (cm) below the annulus at which the outflow tract has narrowed to its own diameter (decision 161): the level at
 * which the measurement protocol takes the LVOT diameter, 0.5 cm proximal to the annulus. The tract used to reach it
 * 1.2 cm below, so at the protocol's level it measured 2.20–2.24 cm against the 2.1 cm of the case, whose flow and
 * stroke volume use the declared diameter: a well-placed caliper overestimated the stroke volume by 13 %.
 */
export const LVOT_TAPER_CM = 0.5;
export const ROOT_STJ_T = 2.0;
export { AORTIC_ROOT_WALL_CM } from './anatomyConstants';
export const ROOT_ASC_T = 3.0;
/** Half thickness of the coaptation surfaces of the closed valve (cm). */
export const AV_COAPT_HALF = 0.02;

/**
 * Effective half-thickness (cm) of the apposed aortic coaptation fin from single-cusp thickness and
 * lunule overlap (0..1): keeps calibrated `AV_COAPT_HALF` (0.20 mm half-width) on pliable valves and
 * widens smoothly up to 0.48 mm half-width (~0.96 mm full closure line) in heavily calcified severe AS.
 * Mirrored in GLSL (`glslGenerated.ts`).
 */
export function aorticCoaptHalf(thickness: number, overlap: number): number {
  const ov = Math.max(0, Math.min(1, overlap));
  const stiff = aorticStiffness(thickness);
  return AV_COAPT_HALF + 0.028 * stiff * ov * ov;
}

/**
 * Calcific stiffness factor (0 normal pliable cusps … 1 heavily calcified rigid AS cusps) from cusp thickness (cm).
 * Zero for all non-AS cases (thickness ≤ 0.14 cm); 1.0 for severe calcific AS (0.25 cm).
 * Mirrored in GLSL (`glslGenerated.ts`).
 */
export function aorticStiffness(thickness: number): number {
  return Math.max(0, Math.min(1, (thickness - 0.14) / 0.1));
}
/** Normal cusp geometry (cm): effective height, coaptation height at the centre, commissure height, belly sag. */
export const AV_EFFECTIVE_HEIGHT = 0.9;
export const AV_COAPTATION_HEIGHT = 0.45;
export const AV_LATERAL_COAPTATION_HEIGHT = 0.59;
export const AV_LATERAL_PROFILE_RADIUS = 0.64;
export const AV_COMMISSURE_HEIGHT = 1.75;
export const AV_BELLY_SAG = 0.15;
/**
 * Shape of the crown-shaped attachment, as a superellipse in (azimuth fraction, height): k = 1 − √(1 − aq^n). With n = 2
 * (a semicircle, decision 79) the attachment reached mid-height 14° from each commissure, so a short-axis cut at the
 * coaptation level met each cusp body between its attachment and the closure line as a 5 mm «V» at the end of every arm
 * of the Y, and a physician reading the image saw folds at the base of the cusps that a real valve does not show. With
 * n = 6 the commissural posts are tall and narrow (the attachment is within 5° of the commissure down to 0.6 cm above the
 * annulus, 2.3° at the free-edge level), the interleaflet triangles narrow to their apex, and the cut shows the Y alone
 * (decision 147).
 */
export const AV_CROWN_EXPONENT = 6;
/**
 * Open cusps hang from the annulus like a slightly tapering cylinder rather than lying on the sinus wall: at the cusp
 * centre the free edge stands at AV_OPEN_EDGE_FRACTION of the annulus radius, at the commissures on the wall. Cusp
 * separation in the long axis ≈ 1.9 cm for a 2.4 cm annulus (normal 1.5–2.6 cm) and a rounded triangular orifice in the
 * short axis, instead of the concentric circle at 0.9 of the sinus radius that a wall-hugging profile drew (decision 147).
 */
export const AV_OPEN_EDGE_FRACTION = 0.8;
/** Gap between an open cusp and the sinus wall at the commissures (cm). */
export const AV_OPEN_WALL_GAP = 0.05;
/** Azimuth (rad, e1/e2 basis) of the centre of cusp 0; the sinus bulges share it. */
export const AV_PHI0 = 0.5;

/** Sweep of a pliable closed cusp toward its neighbour, in radians.
 * Apply the same twist to all three radial profiles and their contact
 * surfaces. Keep the twist on the central free margin, clear of the
 * attached cusp body and commissural posts. It fades before ejection,
 * preserving the 120° spacing, sinus shape and calibrated open area. */
export function aorticLunuleSweep(radius: number, open: number, stiffness: number): number {
  const r = Math.max(0, Math.min(1, radius / 0.24));
  const closed = Math.max(0, 1 - 4 * open);
  return 0.18 * (1 - stiffness) * closed * closed * (1 - r * r * (3 - 2 * r));
}
/**
 * Contraction coefficient of the aortic jet, EOA / GOA: the effective orifice area (the vena contracta that the Doppler
 * and the continuity equation measure) over the geometric one (the orifice the cusps leave, which planimetry traces).
 * The streamlines that converge on the orifice keep converging past it, so the jet is narrower than the hole, by an
 * amount the shape of the valve's inflow sets: in models of patients' stenotic valves 0.85–0.90 for long tapered domes
 * and 0.71–0.76 for flat valves, and in patients 0.94 for doming bicuspid valves against 0.73 for flat ones (Gilon et
 * al., J Am Coll Cardiol 2002;40:1479–86). These cusps converge on their orifice as a dome at every opening (decision
 * 79), so they take the domed value at its low end. The normal case lands beside it on its own: its fully open cusps
 * leave 3.62 cm² for the 3.0 cm² of its Doppler (0.83), so they open to 0.99.
 */
export const AV_CONTRACTION_COEFFICIENT = 0.85;

/**
 * Lumen radius of the outflow tract at height t < 0 below the annulus: from 0.95 of the annulus radius to the tract's
 * own radius over LVOT_TAPER_CM, with zero slope at both ends. The flow field uses it too (decision 161), so the colour
 * and the PW gate see the lumen that is drawn.
 */
export function lvotRadiusAt(avR: number, lvotR: number, t: number): number {
  const u = Math.min(1, Math.max(0, -t / LVOT_TAPER_CM));
  return avR * 0.95 + (lvotR - avR * 0.95) * u * u * (3 - 2 * u);
}

export interface RootProfile {
  avR: number;
  sinusR: number;
  ascR: number;
  lvotR: number;
  count: number;
}

/** The root profile of an anatomy: annulus, widest sinus, tubular aorta and outflow tract radii, and the cusp count. */
export function aorticRootProfile(anatomy: Pick<AnatomyConfig, 'aorta' | 'aorticValve'>): RootProfile {
  return {
    avR: anatomy.aorta.annulusCm / 2,
    sinusR: anatomy.aorta.sinusCm / 2,
    ascR: anatomy.aorta.ascendingCm / 2,
    lvotR: anatomy.aorta.lvotDiameterCm / 2,
    count: anatomy.aorticValve.bicuspid ? 2 : 3,
  };
}

/**
 * Lumen radius of the outflow tract and aortic root at height t and azimuth φ: LVOT (t < 0) → annulus → widest sinus
 * (ROOT_SINUS_T) → sinotubular waist (ROOT_STJ_T) → tubular ascending aorta (ROOT_ASC_T), each piece meeting the next
 * with zero slope, and the sinuses bulging ±6 % at the cusp centres between the annulus and the junction (decision 75).
 */
export function rootRadiusAt(p: RootProfile, t: number, phi: number): number {
  const sinusMax =
    p.sinusR *
    (1 +
      0.06 *
        Math.cos(p.count * (phi - AV_PHI0)) *
        (t > 0 && t < ROOT_STJ_T ? Math.sin((Math.PI * t) / ROOT_STJ_T) : 0));
  const stjR = Math.min(p.ascR, p.sinusR * 0.88);
  if (t < 0) return lvotRadiusAt(p.avR, p.lvotR, t);
  if (t < ROOT_SINUS_T)
    return p.avR + (sinusMax - p.avR) * Math.sin((Math.PI / 2) * (t / ROOT_SINUS_T));
  if (t < ROOT_STJ_T)
    return (
      stjR +
      (sinusMax - stjR) *
        0.5 *
        (1 + Math.cos((Math.PI * (t - ROOT_SINUS_T)) / (ROOT_STJ_T - ROOT_SINUS_T)))
    );
  if (t < ROOT_ASC_T)
    return (
      stjR +
      (p.ascR - stjR) *
        0.5 *
        (1 - Math.cos((Math.PI * (t - ROOT_STJ_T)) / (ROOT_ASC_T - ROOT_STJ_T)))
    );
  return p.ascR;
}

/**
 * Wall only. The calibrated cusp, commissure and orifice profiles still use rootRadiusAt.
 * Close the 5% radial step into the annulus over at most 2.4 mm of the LVOT.
 * Hermite endpoint derivatives are zero on the tract side and match the sinus
 * on the other. Limit the end tangent to <3× the added rise to avoid overshoot.
 * Above the ring, broaden the three sinuses unequally. The odd third harmonic times
 * a twofold modulation changes sign at phi + PI, preserving every diameter.
 */
export function aorticWallOffsetCm(
  avR: number, sinusR: number, count: number, t: number, phi: number,
): number {
  // Blend the ventricular inlet into the narrower outflow tract. Keep
  // both the radius and slope fixed at the 5 mm LVOT caliper station.
  if (t < -LVOT_TAPER_CM) {
    const u = Math.min(1, (-t - LVOT_TAPER_CM) / (1.6 - LVOT_TAPER_CM));
    return 0.12 * avR * u * u * (3 - 2 * u);
  }
  if (t < 0) {
    const rise = (Math.PI / 2) * (sinusR - avR) / ROOT_SINUS_T;
    const span = Math.min(0.24, 0.14 * avR / Math.max(1e-6, rise));
    if (t <= -span) return 0;
    const u = 1 + t / span;
    const slope = span * rise;
    return u * u * (0.05 * avR * (3 - 2 * u) + slope * (u - 1));
  }
  if (count !== 3 || t >= ROOT_STJ_T) return 0;
  const lobe = Math.cos(3 * (phi - AV_PHI0));
  const skew = 0.009 + 0.004 * Math.cos(2 * phi + 0.4);
  const axial = t < ROOT_SINUS_T
    ? Math.sin((Math.PI / 2) * (t / ROOT_SINUS_T))
    : 0.5 * (1 + Math.cos((Math.PI * (t - ROOT_SINUS_T)) / (ROOT_STJ_T - ROOT_SINUS_T)));
  return sinusR * axial * Math.sin(Math.PI * t / ROOT_STJ_T) * skew * lobe;
}

export interface AorticValve {
  count: number;
  eH: number;
  cH: number;
  hComm: number;
  sag: number;
  /** Opening 0 (closed) … 1 (profiles along the sinus wall): the cycle's opening times the case's peak (aorticOpeningForEoa). */
  open: number;
  /** Signed transverse displacement of the mobile cusp bellies (cm). */
  bowCm: number;
  thickness: number;
}

export function buildAorticValve(count: number, open: number, thickness: number, bowCm = 0): AorticValve {
  return {
    count,
    eH: AV_EFFECTIVE_HEIGHT,
    cH: AV_COAPTATION_HEIGHT,
    hComm: AV_COMMISSURE_HEIGHT,
    sag: AV_BELLY_SAG,
    open: Math.max(0, Math.min(1, open)),
    bowCm,
    thickness,
  };
}

/**
 * Mid-systolic partial aortic cusp closure ("mid-systolic notching") during dynamic LVOT
 * obstruction (obstructive HCM with `samSeverity >= 0.4`). Starts smoothly past early-systolic
 * peak ejection (`ejectionProgress > 0.43`, preserving peak-flow EOA planimetry at `u ≈ 0.40`)
 * and dips the cusps transiently inward near `u = 0.60` before late-systolic rebound and closure.
 */
export function hocmAorticNotch(
  samSeverity: number,
  ejectionProgress: number,
  avOpen: number,
): number {
  if (
    !(samSeverity >= 0.4) ||
    !(avOpen > 0.1) ||
    !(ejectionProgress > 0.43) ||
    !(ejectionProgress < 0.86)
  ) {
    return 0;
  }
  const samScale = Math.min(1, (samSeverity - 0.4) / 0.3);
  const rise = smoothstep(0.43, 0.614, ejectionProgress);
  const fall = 1 - smoothstep(0.614, 0.86, ejectionProgress);
  return 0.55 * samScale * rise * fall * smoothstep(0.1, 0.35, avOpen);
}

const CUSP_HZ = 31;
const NOTCH_MULTIPLIER = 1.29;

/** Shortest local period, including the maximum phase modulation rate. */
export function aorticFlutterPeriodS(ejectionS: number, notch: boolean): number {
  const maxHz = CUSP_HZ + 0.7 * 9 / (2 * Math.PI * ejectionS);
  return 1 / (maxHz * (notch ? NOTCH_MULTIPLIER : 1));
}

/** In systole the cusps bend across the jet. An eccentric jet at the
 * HOCM notch deflects the opposed bellies unequally. Use the beat clock
 * once per pose, including for the packed WebGL scene. */
export function aorticBendCm(u: number, seconds: number, notch: number, thickness: number): number {
  if (!(u > 0 && u < 1)) return 0;
  const mobile = (1 - aorticStiffness(thickness)) *
    smoothstep(0, 0.15, u) * (1 - smoothstep(0.82, 1, u));
  const phase = 2 * Math.PI * CUSP_HZ * seconds + 0.7 * Math.sin(9 * u);
  // The two mobile knots sit at 1/3 and 2/3 of the span. Both
  // receive 4f(1-f) = 8/9 of the deflection at the midpoint.
  return (8 / 9) * mobile * (0.024 * Math.sin(phase) + notch * (0.16 + 0.069 * Math.sin(NOTCH_MULTIPLIER * phase)));
}

/** Radial component of the transverse offset at the two belly knots (cm). */
export function aorticBellyOffsetCm(bow: number, phi: number): number {
  // Project onto the jet axis. Integer half-turn reduction and a Q15
  // parabolic cosine keep highp and JS on the same spatial basis without
  // rounding the motion clock. A quarter turn spans round(8192 π/2)
  // angular units. The correction 0.225 x² reduces the maximum error to
  // < 0.0013 of the deflection (under 2 μm at the largest SAM notch).
  const quarter = 12868;
  const phase = Math.abs(Math.floor(phi * 8192) - AV_PHI0 * 8192) % (4 * quarter);
  const angle = Math.min(phase, 4 * quarter - phase);
  const x = Math.floor((Math.min(angle, 2 * quarter - angle) * 32768 + quarter / 2) / quarter);
  const x2 = (x * x + 16384) >> 15;
  const weight = (32768 - x2) * (32768 - ((7373 * x2 + 16384) >> 15));
  // Reduce the Q30 product to the 23 stored fraction bits before scaling.
  return bow * ((angle > quarter ? -1 : 1) * (weight >> 7) / 8388608);
}

/** Coaptation band on the line to a commissure at normalized radius rn = r / wall radius: [bottom, top] heights. */
export function aorticCoaptationBand(av: AorticValve, rn: number): [number, number] {
  const r = Math.max(0, Math.min(1, rn));
  const margin = av.count === 3 ? r * r * r : Math.pow(r, 1.5);
  const topBase = av.eH + (av.hComm - av.eH) * margin;
  if (av.count !== 3) return [topBase - (av.cH * (1 - r) + 0.1 * r), topBase];
  const inner = r <= AV_LATERAL_PROFILE_RADIUS;
  const u = inner
    ? r / AV_LATERAL_PROFILE_RADIUS
    : (r - AV_LATERAL_PROFILE_RADIUS) / (1 - AV_LATERAL_PROFILE_RADIUS);
  const blend = u * u * (3 - 2 * u);
  const height = inner
    ? av.cH + (AV_LATERAL_COAPTATION_HEIGHT - av.cH) * blend
    : AV_LATERAL_COAPTATION_HEIGHT + (0.1 - AV_LATERAL_COAPTATION_HEIGHT) * blend;
  const bottom = topBase - height;
  // Keep bottom identical for cusp-belly & stenotic planimetry invariance, and gate the taller closed
  // coaptation ceiling on pliable valves (1 - stiff) so severe calcific AS keeps full far-field shadowing.
  // At true closure (open = 0), trim topClosed from 1.44 to 1.24 so PLAX ED cusps never show a 10 mm
  // rectangular box, while restoring 1.44 during malcoapted AR diastole (open >= 0.14) to keep AR CW
  // spectral layers invariant.
  const topClosedBase = 1.24 + 0.20 * smoothstep(0.05, 0.14, av.open);
  const topClosed = topClosedBase + (av.hComm - topClosedBase) * Math.pow(r, 1.25);
  const top = topBase + (Math.max(topBase, topClosed) - topBase) * (1 - aorticStiffness(av.thickness));
  return [bottom, top];
}

export function aorticContactBand(
  av: AorticValve,
  root: RootProfile,
  t: number,
  r: number,
  phi: number,
  descent = 0,
): { bottom: number; top: number; restR: number; restT: number; overlap: number } | null {
  const closed = 1 - av.open;
  if (closed <= 0) return null;
  const hingeT = av.hComm - 0.1;
  const hingeR = rootRadiusAt(root, hingeT, phi) - 0.05;
  const restT = Math.max(0, (t - av.open * hingeT) / closed);
  const restR = (r - av.open * hingeR) / closed;
  if (restR < 0) return null;
  const wallR = rootRadiusAt(root, restT, phi);
  if (restR >= wallR * 0.97) return null;
  const [bottom, top] = aorticCoaptationBand(av, restR / wallR);
  // Adjacent cusp edges recoil toward different sinuses as they open. The common
  // lunule loses overlap once their transverse separation exceeds a pliable cusp
  // thickness or once the valve opens past the early-opening transition (preventing
  // closed Y coaptation fins from overlapping open AS rings or malcoapting AR cusps).
  // A mineralised commissure retains a short bridge between the cusp
  // shoulders even in ejection. Taper it to zero before the free margin. It spans
  // 5 mm below the hinge: a 12.5 mm curtain shadowed the cusps in PSAX-AV.
  const fusion = aorticStiffness(av.thickness) * smoothstep(0.24, 0.36, av.open)
    * smoothstep(0.03, 0.23, restR / wallR);
  if (fusion > 0) {
    return { bottom: hingeT - 0.5 * fusion, top: hingeT, restR, restT, overlap: fusion };
  }
  if (t < av.open * hingeT) return null;
  const openGate = Math.max(0, 1 - av.open / 0.24);
  if (openGate <= 0) return null;
  const sepRef = Math.min(0.11, av.thickness);
  const separation = 2 * av.open * Math.max(0, hingeR - restR) * Math.sin(Math.PI / av.count);
  const overlap = openGate * Math.max(0, 1 - separation / Math.max(1e-6, sepRef));
  if (overlap <= 0) return null;
  // At closure the mobile lunules stand up under load. Carry the centre
  // with annular descent, tapering the additional contact to zero at the
  // posts. Separation still takes precedence, including residual leaks.
  const lift = av.count === 3 ? (1 - aorticStiffness(av.thickness)) * smoothstep(0.28, 1.35, descent) : 0;
  const loadedTop = top + 0.80 * lift * (av.hComm - top);
  const contactTop = bottom + (loadedTop - bottom) * overlap * overlap * (3 - 2 * overlap);
  return { bottom: closed * bottom + av.open * hingeT, top: closed * contactTop + av.open * hingeT, restR, restT, overlap };
}

const RN = [1, AV_LATERAL_PROFILE_RADIUS, 0.29, 0];
const prof = new Float64Array(8);
// Material coordinates at closure, paired with the same four points on the moving cusp.
const closedProf = new Float64Array(8);

/**
 * Organic, non-3-fold-symmetric free-margin irregularity, inter-cusp asymmetry, and asymmetric
 * single-commissure calcific fusion (cm) for heavily calcified stenotic aortic cusps (`sOpen > 0`).
 * Combines aperiodic azimuth harmonics (1, 2, 4, 5, 7) on the cusp bodies (±2.2 mm) with localized
 * inward fusion at one commissure (phi ≈ 3.67 rad, −2.6 mm) so the systolic orifice breaks out of an
 * equilateral 3-corner CAD triangle into a realistic eccentric calcific slit/irregular opening across
 * all systolic frames. Leaves normal/closed/AR valves bit-identical and is absorbed into exact
 * EOA = Cc·GOA calibration via full-circle `aorticOrificeAreaCm2` / `aorticOpeningForEoa`.
 * Mirrored 1:1 in GLSL (`glslHeartValves.ts`).
 */
export function aorticStenoticRimOffsetCm(phi: number, aq: number, cuspCount: number): number {
  const w = 1 - aq * aq;
  const s = cuspCount / 3;
  // Asymmetric calcific fusion at one commissure (phi ≈ 3.67 rad, 5 o'clock) to break 3-corner triangle symmetry
  const fuseLobe = Math.max(0, Math.cos(phi * s - 3.67) - 0.55) / 0.45;
  const commFuse = -0.15 * aq * aq * fuseLobe * fuseLobe;
  if (w <= 0) return commFuse;
  // Inter-cusp opening asymmetry: cusp 1 (2-3 o'clock, phi≈2.25) bows convexly outward (+0.15 cm) while indenting
  // obliquely near 4:00 (phi≈3.05) so no vertical column forms at 12-3 o'clock; cusp 2 (7 o'clock) is tightest.
  const asym = 0.145 * Math.cos(phi - 2.25) - 0.068 * Math.cos(phi - 4.71);
  const fb = Math.max(0, Math.cos(phi * s - 3.05));
  const focalBend = -0.085 * (fb * fb * fb - 0.14);
  const scallop =
    0.058 * Math.sin(4 * s * phi - 0.8) +
    0.042 * Math.cos(5 * s * phi + 0.9) +
    0.028 * Math.sin(7 * s * phi - 0.4);
  return commFuse + w * Math.max(-0.22, Math.min(0.22, asym + focalBend + scallop));
}

/**
 * Coarse, aperiodic calcific nodularity in `[0, 1]` along the closed aortic coaptation fins
 * (`aorticContactBand`) for rigid stenotic valves (`stiff > 0`). Thickens and brightens the central
 * coaptation hub and all three Y-arms unevenly right within the closed-diastole PSAX-AV scan plane so
 * severe calcific AS reads as coarse, irregular, heavily calcified closed cusps rather than a smooth
 * thin Mercedes sign, while leaving normal and AR valves (`stiff === 0`) bit-identical.
 * Mirrored 1:1 in GLSL (`glslHeartValves.ts`).
 */
export function aorticCoaptNodule(rFrac: number, phi: number, cuspCount: number): number {
  const rf = Math.max(0, Math.min(1, rFrac));
  const s = cuspCount / 3;
  const hub = Math.max(0, 1 - rf / 0.4);
  const hubMass = hub * hub * (0.72 + 0.28 * acousticCos(phi * s - 1.1));
  const b1 = Math.max(0, 1 - Math.abs(rf - 0.54) / 0.32) * (0.58 + 0.42 * acousticCos(phi * s - 0.4));
  const b2 = Math.max(0, 1 - Math.abs(rf - 0.78) / 0.26) * (0.52 + 0.48 * acousticSin(2 * s * phi + 0.9));
  const crag = 0.76 + 0.24 * acousticSin(7.5 * rf + 2 * s * phi - 0.7);
  const relief = calcificRelief(rf * acousticCos(phi), rf * acousticSin(phi), rf);
  return Math.min(1, Math.max(hubMass, Math.max(b1, 0.88 * b2)) * crag * relief);
}

/**
 * Coarse, aperiodic aortic-face calcific nodularity in `[0, 1]` across the mid-to-distal cusp body
 * (`frac > 0.22`, extending up to the outer sinus aspect of the free margin `frac = 1`). Placed as
 * distinct asymmetric plaques in full-circle `(phi, frac)` space (avoiding periodic 3-fold "beads")
 * and applied strictly on the aortic/sinus face (`signedOut = qx·nr + qz·nt > 0`) of rigid stenotic
 * cusps (`stiff > 0`) so coarse lumpy bosses bulge into the sinuses in BOTH systole and closed diastole
 * without ever encroaching on inner free-edge planimetry GOA or the diastolic AR orifice.
 * Mirrored 1:1 in GLSL (`glslHeartValves.ts`).
 */
export function aorticOutwardNodule(
  frac: number,
  phi: number,
  cuspCount: number,
  aq: number,
): number {
  if (frac <= 0.22) return 0;
  const uLo = Math.min(1, Math.max(0, (frac - 0.22) / 0.16));
  const env = uLo * uLo * (3 - 2 * uLo);
  const s = cuspCount / 3;
  // Three asymmetric, localized calcific plaques on the cusp bodies (leaving clear dark sinus-of-Valsalva
  // blood crescents behind the mid-bellies instead of filling the entire aortic root into a white disk)
  const d1 = Math.max(0, acousticCos(phi * s - 2.95) - 0.30) / 0.70;
  const f1 = Math.max(0, 1 - Math.abs(frac - 0.84) / 0.50);
  const m1 = d1 * d1 * f1 * 1.18;

  const d2 = Math.max(0, acousticCos(phi * s - 4.82) - 0.34) / 0.66;
  const f2 = Math.max(0, 1 - Math.abs(frac - 0.86) / 0.48);
  const m2 = d2 * d2 * f2 * 1.12;

  const d3 = Math.max(0, acousticCos(phi * s - 0.55) - 0.38) / 0.62;
  const f3 = Math.max(0, 1 - Math.abs(frac - 0.78) / 0.48);
  const m3 = d3 * d3 * f3 * 1.04;

  // Heavy asymmetric commissural fusion anchors where the calcified cusps meet the aortic wall
  // (strongest at the fused 5 o'clock & 9:30 commissures, moderate at 1:30 so all 3 cusps anchor cleanly)
  const uComm = Math.min(1, Math.max(0, (aq - 0.38) / 0.42));
  const commEnv = uComm * uComm * (3 - 2 * uComm);
  const cA = Math.max(0, acousticCos(phi * s - 3.65) - 0.16) / 0.84;
  const cB = Math.max(0, acousticCos(phi * s - 5.75) - 0.20) / 0.80;
  const cC = Math.max(0, acousticCos(phi * s - 1.55) - 0.24) / 0.76;
  const commBoss = commEnv * Math.max(1.18 * cA * cA, Math.max(1.08 * cB * cB, 0.94 * cC * cC));

  // Craggy surface modulation so plaques read as irregular nodular calcium rather than smooth cushions
  const crag = 0.78 + 0.22 * acousticSin(5 * s * phi + 6.5 * frac - 1.1) * acousticCos(2 * s * phi - 3.2 * frac);
  const relief = calcificRelief(acousticCos(phi), acousticSin(phi), 1.6 * frac);
  return Math.min(1, env * Math.max(Math.max(m1, m2), Math.max(m3, commBoss)) * crag * relief);
}

/**
 * Open aortic cusp radius (cm) at normalized sector offset `aq ∈ [0, 1]` (0 cusp centre → 1 commissure).
 * For tricuspid valves (`count === 3`), projects a flat-to-gently-curved triangular chord
 * `hangR / cos(aq · π/3 · chordTightness)` smoothly filleted into the sinus wall (`wallR`), yielding the
 * classic echocardiographic open rounded equilateral triangle seated at all 3 commissures instead of a
 * floating concentric inner circle, while preserving PLAX cusp separation and exact EOA = Cc·GOA inversion.
 * Bicuspid valves (`count === 2`) retain an oval fish-mouth contour. Mirrored 1:1 in GLSL (`glslHeartValves.ts`).
 */
export function aorticOpenCuspRadius(
  wallR: number,
  hangR: number,
  aq: number,
  count: number,
  stiff: number,
): number {
  const a = Math.min(1, Math.abs(aq));
  const centreWeight = 1 - a * a;
  const roArch = Math.min(wallR, wallR + (hangR - wallR) * centreWeight);
  if (count !== 3) return roArch;
  const wallLimit = wallR + AV_OPEN_WALL_GAP * 0.75 * a * a;
  const chordAngle = a * (Math.PI / 3) * 0.93;
  const rChord = hangR / Math.cos(chordAngle);
  const k = 0.09 + 0.23 * a * a;
  const diff = rChord - wallLimit;
  const roTri = 0.5 * (rChord + wallLimit - Math.sqrt(diff * diff + k * k));
  const roCurved = roTri + (wallLimit - roTri) * (0.06 + 0.18 * a * a * (1 - a * a));
  return roCurved + (roArch - roCurved) * stiff;
}

/**
 * Spatial mottled calcific heterogeneity in `[0, 1]` inside bulky open stenotic cusp bodies (`sOpen > 0`).
 * Separates discrete bright hydroxyapatite foci (`→ 1`) from darker medium-gray fibrotic stroma (`→ 0`)
 * across radial depth `rr` and azimuth `phi` so thickened cusp tissue anchored to the aortic sinuses reads
 * as coarse mottled calcified valve tissue rather than a solid white painted band.
 * Mirrored 1:1 in GLSL (`glslHeartValves.ts`).
 */
export function aorticPlaqueMottle(rr: number, phi: number, frac: number): number {
  const x = rr * Math.cos(phi);
  const y = rr * Math.sin(phi);
  const g1 = 0.5 + 0.5 * Math.cos(4.6 * x + 3.1 * y + 1.4 * frac - 0.8);
  const g2 = 0.5 + 0.5 * Math.sin(3.4 * x - 5.1 * y + 2.2 * frac + 0.9);
  const g3 = 0.5 + 0.5 * Math.cos(6.2 * x - 2.3 * y - 1.1);
  const peak = g1 * g1 * 0.48 + g2 * g2 * 0.42 + g3 * g3 * 0.28;
  // Break up broad plaque plateaus at ~2 mm without moving the
  // cusp surface or changing the volume of mineral crossed by T11.
  const ridges = 0.16 * Math.sin(27 * x + 18 * y - 9 * frac) + 0.11 * Math.cos(13 * x - 33 * y + 16 * frac);
  const u = Math.min(1, Math.max(0, (peak + ridges - 0.3) / 0.52));
  return u * u * (3 - 2 * u);
}

/** Current profile of a cusp at fraction q ∈ [−1, 1] of its sector (0 = centre, ±1 = commissures), as (r, t) × 4 in `prof`. */
function cuspProfile(av: AorticValve, root: RootProfile, q: number, phi: number): void {
  const aq = Math.min(1, Math.abs(q));
  const k = 1 - Math.sqrt(Math.max(0, 1 - Math.pow(aq, AV_CROWN_EXPONENT)));
  const tAtt = (av.hComm - 0.1) * k;
  const rw = rootRadiusAt(root, tAtt, phi) - 0.02;
  const stiff = aorticStiffness(av.thickness);
  const tTopOpen = Math.max(tAtt, av.hComm - 0.35 - 0.32 * stiff + (0.25 - 0.14 * stiff) * aq * aq);
  const o = av.open;
  // open: at the cusp centre the cusp hangs from the annulus, tapering to the open edge fraction at the free edge;
  // for tricuspid valves (`aorticOpenCuspRadius`) the free margin stretches as a flat-to-gently-rounded equilateral
  // triangle anchored to the sinus wall at all 3 commissures (no floating concentric inner circle), while heavily
  // calcified rigid AS cusps (stiff > 0) dome inward at lower height so canonical PSAX-AV cuts the true restricted
  // stenotic orifice across systole instead of the wide basal funnel.
  const wallTop = rootRadiusAt(root, tTopOpen, phi) - AV_OPEN_WALL_GAP;
  const hangTop = root.avR * AV_OPEN_EDGE_FRACTION;
  const roTop = aorticOpenCuspRadius(wallTop, hangTop, aq, av.count, stiff);
  const tipR = roTop * o;
  const uO = Math.min(1, o / 0.35);
  const sOpen = stiff * uO * uO * (3 - 2 * uO);
  const rimOff = sOpen > 0 ? sOpen * aorticStenoticRimOffsetCm(phi, aq, av.count) : 0;
  // Match the packed highp inputs and displacement. Neither endpoint
  // moves, preserving the attachment and free-edge planimetry.
  const bend = av.bowCm ? Math.fround(aorticBellyOffsetCm(Math.fround(av.bowCm), Math.fround(phi))) : 0;
  // Hoist all loop-invariant cusp terms outside the 4-knot loop (4x faster on CPU & avoids Metal MSL IR bloat).
  const closedCurve = (1 - stiff) * Math.max(0, 1 - o / 0.15);
  const sagClosed = av.sag + 0.035 * closedCurve;
  const dilSmooth =
    av.count === 3 && stiff === 0 && o > 0.5
      ? 0.22 *
        Math.max(0, Math.min(1, (root.sinusR / Math.max(0.5, root.avR) - 1.35) / 0.25)) *
        smoothstep(0.5, 0.9, o)
      : 0;
  const arGate = (1 - stiff) * smoothstep(0.06, 0.16, o) * (1 - smoothstep(0.39, 0.44, o));
  // At residual opening the lateral lunules remain suspended from
  // the posts while the free margins separate. Spread the steep rise
  // around the crown so a meridional slice follows the whole pocket.
  const suspension = arGate * smoothstep(0.36, 0.84, aq);
  const arArc = arGate * (1 - 0.30 * aq * aq) * smoothstep(0.08, 0.48, aq);
  const asCloseLift = stiff * 0.56 * smoothstep(0.06, 0.32, o) * (1 - smoothstep(0.34, 0.42, o));
  const oT = Math.min(1, o + asCloseLift);
  for (let i = 0; i < 4; i++) {
    const rn = RN[i]!;
    const tMid = (av.eH - av.cH) * (1 - rn) - sagClosed * Math.sin(Math.PI * rn) * (1 - aq);
    const [edge] = aorticCoaptationBand(av, rn);
    const rc = rw * rn,
      tc = tMid + (edge - tMid) * k;
    const f = i / 3;
    const fT = f - 0.6 * stiff * f * (1 - f);
    const to = tAtt + (tTopOpen - tAtt) * fT;
    let wallR = rootRadiusAt(root, to, phi) - AV_OPEN_WALL_GAP;
    const hangR = root.avR * (1 - (1 - AV_OPEN_EDGE_FRACTION) * f);
    if (i === 1 && dilSmooth > 0) wallR -= dilSmooth * Math.max(0, wallR - hangR);
    const ro = aorticOpenCuspRadius(wallR, hangR, aq, av.count, stiff);
    let r = rc + (ro - rc) * o;
    if (i === 1 || i === 2) r += bend;
    if (sOpen > 0 && i === 2) r = r + (Math.min(r, tipR + 0.005) - r) * (0.95 * sOpen);
    if (sOpen > 0 && i === 1) r += (Math.min(r, tipR + 0.14) - r) * (0.62 * sOpen);
    if (i === 1 || i === 2) {
      const fold = (1 - stiff) * smoothstep(0.80, 0.95, o);
      r += fold * (Math.min(wallR, rw) - r) * (i === 1 ? 0.76 : 0.52);
    }
    // Preserve the asymmetric calcified belly. Only the free edge
    // converges toward the central stenotic orifice.
    if (rimOff !== 0 && i >= 1) r = Math.max(0.05, r + rimOff * (i === 3 ? 0.31 : f));
    closedProf[i * 2] = rc;
    closedProf[i * 2 + 1] = tc;
    const height = tc + (to - tc) * oT + (i === 3 ? 0.66 * arArc : 0);
    const z = height + (av.hComm - 0.10 - height) * suspension;
    // The attachment follows the sinus. The calibrated radial tip and
    // its projected area remain fixed.
    if (i === 0 && suspension > 0) r = rootRadiusAt(root, z, phi) - 0.02;
    prof[i * 2] = r;
    prof[i * 2 + 1] = z;
  }
}

/** Relative strength of a focal deposit in cusp material coordinates. Restrict
 * the footprint to the basal/middle belly (`frac ∈ [0.09, 0.67]`, strictly 0 at
 * and beyond 0.67 so free-edge planimetry GOA and diastolic AR orifice are
 * untouched). Aligned to AV_PHI0 with multi-frequency phase-offset nodules
 * across belly and azimuth. */
export function cuspCalciumPatch(frac: number, phi: number, cuspCount: number): number {
  const axial = (frac - 0.38) / 0.29;
  const belly = Math.max(0, 1 - axial * axial);
  if (belly <= 0) return 0;
  const env = belly * (2 - belly);
  const p = cuspCount * (phi - AV_PHI0);
  const a1 = 0.5 + 0.5 * Math.cos(p + 0.45 * Math.sin(phi + 0.4));
  const f1 = 0.5 + 0.5 * Math.cos(12.5 * frac - 2.4 + 0.6 * Math.sin(phi));
  const a2 = 0.5 + 0.5 * Math.cos(2 * p - 1.2 + 0.5 * Math.cos(phi - 0.7));
  const f2 = 0.5 + 0.5 * Math.cos(16.5 * frac - 6.6 - 0.5 * Math.cos(phi));
  const a3 = 0.5 + 0.5 * Math.cos(p + 2.1 - 0.6 * Math.sin(2 * phi));
  const f3 = 0.5 + 0.5 * Math.cos(14.0 * frac - 4.7 + 0.4 * Math.sin(2 * phi));
  const peak = Math.max(a1 * f1 * f1, 0.92 * a2 * f2 * f2, 0.85 * a3 * f3 * f3);
  const cuspBias = 0.85 + 0.15 * Math.cos(phi - 0.3);
  return Math.min(1, env * peak * cuspBias * 1.15);
}

/**
 * Mineral content of the rigid cusp matrix and its focal deposits. The footprint follows the
 * material profile (frac, phi), including the outer nodule on the sinus face. Use signed distance
 * from that profile in cm: the outer fibrous support of a large boss is only sparsely mineralized
 * (half the loading at 1.2 mm in stroma, up to 2 mm through a plaque ridge).
 * Neither optical thickness nor brightness determines this fraction.
 */
export function aorticMineralFraction(
  calcium: number,
  stiff: number,
  deposit: number,
  nodule: number,
  signedOut: number,
): number {
  const face = Math.max(0, Math.min(1, 0.4 + signedOut / 0.2));
  const plaque = Math.max(deposit, nodule * face);
  const depth = Math.max(0, signedOut) / (0.12 + 0.08 * Math.max(deposit, nodule));
  return calcium * stiff * (0.11 + 0.56 * plaque) / (1 + depth * depth);
}

// Harmonic mean on like-signed secants. A component turning back at a
// knot has zero slope there. In particular a stiff rim cannot overshoot
// into the calibrated orifice. End slopes are the end secants.
function cuspSlope(a: number, b: number): number {
  return a * b > 0 ? 2 * a * b / (a + b) : 0;
}

const cusp = { r: 0, t: 0, dr: 0, dt: 0 };

/** Hermite interpolation of the moving OR material profile, indexed in
 * thirds. The two interior knots carry the full flutter displacement.
 * No per-sample allocation. Mirrored in avMeridian. */
function cuspAt(points: Float64Array, pos: number, stiff: number): void {
  const i = Math.min(2, Math.floor(pos));
  const u = pos - i;
  for (let axis = 0; axis < 2; axis++) {
    const j = 2 * i + axis;
    const a = points[j]!, b = points[j + 2]!, sec = b - a;
    const left = i === 0 ? sec : cuspSlope(a - points[j - 2]!, sec);
    const right = i === 2 ? sec : cuspSlope(sec, points[j + 4]! - b);
    const c = 3 * sec - 2 * left - right, d = left + right - 2 * sec;
    // Calcification restricts flexion between knots. Blend toward the
    // chord with a bubble whose value and derivative vanish at both ends.
    const blend = 14 * stiff * u * u * (1 - u) * (1 - u);
    const rate = 28 * stiff * u * (1 - u) * (1 - 2 * u);
    const curve = left + u * (c + u * d);
    const value = u === 1 ? b : a + u * (curve + blend * (sec - curve));
    const tangent = left + u * (2 * c + 3 * u * d);
    const slope = tangent + blend * (sec - tangent) + rate * u * (sec - curve);
    if (axis === 0) { cusp.r = value; cusp.dr = slope; }
    else { cusp.t = value; cusp.dt = slope; }
  }
}

/** Result of the last query: distance, fraction along the profile (0 attachment → 1 free end), edge weight, normal in (r, t), signed distance toward the aortic/sinus face (>0 radially outward when open, axially upward when closed), and normalized sector offset `aq`. */
export const aorticHit = { d: 1e3, frac: 0, w: 1, nr: 0, nt: 1, restR: 0, restT: 0, signedOut: 0, aq: 0 };

/**
 * Distance from a point in root coordinates to the cusps; writes `aorticHit` and returns the local half thickness, so
 * the point is inside a cusp when aorticHit.d is below it. Cusps are thickest at the free edge (nodule) and thin out
 * toward the commissures.
 */
export function aorticCuspDistance(
  av: AorticValve,
  root: RootProfile,
  t: number,
  rr: number,
  phi: number,
  registration = false,
): number {
  aorticHit.d = 1e3;
  aorticHit.signedOut = 0;
  aorticHit.aq = 0;
  if (t < -0.5 || t > av.hComm + 0.3) return 0;
  const per = (2 * Math.PI) / av.count;
  let psi = (phi - AV_PHI0) % per;
  if (psi < 0) psi += per;
  if (psi > per / 2) psi -= per;
  const q = psi / (per / 2);
  cuspProfile(av, root, q, phi);
  let ax = prof[0]!,
    az = prof[1]!;
  for (let i = 1; i < 4; i++) {
    const bx = prof[i * 2]!,
      bz = prof[i * 2 + 1]!;
    const ex = bx - ax,
      ez = bz - az;
    const l2 = ex * ex + ez * ez;
    let s = l2 > 0 ? ((rr - ax) * ex + (t - az) * ez) / l2 : 0;
    s = s < 0 ? 0 : s > 1 ? 1 : s;
    // At the common knot evaluate the very same vertex from either segment.
    // Reconstructing b as a + (b - a) can flip the winning normal by one ulp.
    const qx = (s === 1 ? bx : ax + ex * s) - rr,
      qz = (s === 1 ? bz : az + ez * s) - t;
    const d = Math.sqrt(qx * qx + qz * qz);
    if (d < aorticHit.d) {
      aorticHit.d = d;
      aorticHit.frac = (i - 1 + s) / 3;
      const a = (i - 1) * 2;
      aorticHit.restR = closedProf[a]! + s * (closedProf[a + 2]! - closedProf[a]!);
      aorticHit.restT = closedProf[a + 1]! + s * (closedProf[a + 3]! - closedProf[a + 1]!);
      const l = Math.sqrt(l2) || 1;
      const nr = -ez / l;
      const nt = ex / l;
      aorticHit.nr = nr;
      aorticHit.nt = nt;
      // Signed distance toward the aortic/sinus face: (-nr, -nt) points radially outward when open and
      // axially upward into the sinuses when closed, so `qx * nr + qz * nt > 0` strictly tracks the aortic face.
      aorticHit.signedOut = qx * nr + qz * nt;
    }
    ax = bx;
    az = bz;
  }
  // The polygon seeds a bounded projection. Crossing a knot is allowed,
  // leaving the attachment or free margin is not. Keep CT registration
  // on its original mesh, including the material coordinates and normals.
  if (!registration) {
    const stiff = aorticStiffness(av.thickness);
    let pos = aorticHit.frac * 3;
    let best = Infinity;
    for (let j = 0; j <= 3; j++) {
      cuspAt(prof, pos, stiff);
      const x = cusp.r - rr, y = cusp.t - t;
      const d2 = x * x + y * y;
      const l2 = cusp.dr * cusp.dr + cusp.dt * cusp.dt;
      if (d2 >= best || l2 < 1e-14) break;
      best = d2;
      const len = Math.sqrt(l2);
      aorticHit.d = Math.sqrt(d2);
      aorticHit.frac = pos / 3;
      aorticHit.nr = -cusp.dt / len;
      aorticHit.nt = cusp.dr / len;
      aorticHit.signedOut = x * aorticHit.nr + y * aorticHit.nt;
      const step = Math.max(-0.5, Math.min(0.5, (x * cusp.dr + y * cusp.dt) / l2));
      const next = Math.max(0, Math.min(3, pos - step));
      if (Math.abs(next - pos) < 1e-7) break;
      pos = next;
    }
    cuspAt(closedProf, aorticHit.frac * 3, stiff);
    aorticHit.restR = cusp.r;
    aorticHit.restT = cusp.t;
  }
  const aq = Math.abs(q);
  aorticHit.aq = aq;
  aorticHit.w = cuspEdgeWeight(aq);
  const half = cuspHalfThickness(av.thickness, aorticHit.frac, aorticHit.w, aq, registration);
  if (registration) return half;
  const stiff = aorticStiffness(av.thickness);
  const support = smoothstep(0.05, 0.28, av.open) * (1 - smoothstep(0.42, 0.62, av.open));
  const shoulder = smoothstep(0.30, 0.80, aq);
  const fold = support * shoulder * (1 - stiff) * (1 - smoothstep(0.78, 1, aorticHit.frac));
  // Fused posts persist at peak flow. In late systole the calcific
  // shoulders meet on the sinus side of the free margin.
  const posts = (0.24 * shoulder + 0.65 * smoothstep(0.89, 0.99, aq)
    * (1 - smoothstep(1.08, 1.40, rr))) * smoothstep(0.42, 0.53, av.open);
  const recruitment = 1 - smoothstep(0.35, 0.42, av.open) * (1 - posts);
  const bridge = stiff * recruitment * smoothstep(0.14, 0.32, av.open)
    * smoothstep(0.03, 0.25, rr - Math.min(prof[6]!, 0.76 * root.avR))
    * smoothstep(0.24, 0.62, t) * (1 - smoothstep(1.16, 1.58, t));
  // At peak flow the pliable belly is stretched taut between its
  // attachment and its free margin, both of which keep their thickness.
  const taut = (1 - stiff) * smoothstep(0.5, 0.9, av.open)
    * smoothstep(0.12, 0.40, aorticHit.frac) * (1 - smoothstep(0.76, 1, aorticHit.frac));
  return half - 0.011 * taut + 0.026 * fold + bridge * (0.11 + 0.25 * shoulder);
}

/** Weight of a cusp's thickness at |q| of its sector: 1 over its body, fading to 0 at the commissures. */
function cuspEdgeWeight(aq: number): number {
  const tw = (aq - 0.85) / 0.15;
  return aq < 0.85 ? 1 : 1 - tw * tw * (3 - 2 * tw);
}

/**
 * Half thickness (cm) of an aortic cusp at profile fraction `frac` (0 attachment → 1 free edge), edge weight `w`,
 * and normalized sector offset `aq = |q|` (0 cusp centre → 1 commissure). Includes the focal nodule of Arantius
 * (*corpus Arantii*) at the central free margin (`frac → 1`, `aq → 0`). Mirrored in GLSL (`glslGenerated.ts`).
 */
export function cuspHalfThickness(
  thickness: number,
  frac: number,
  w: number,
  aq: number,
  registration?: boolean,
): number {
  const f = Math.max(0, Math.min(1, frac));
  const a = Math.abs(aq);
  const uTip = Math.max(0, Math.min(1, (f - 0.7) / 0.3));
  const uCen = Math.max(0, 1 - (a / 0.34) * (a / 0.34));
  const arantius = 0.022 * uTip * uTip * (3 - 2 * uTip) * uCen * uCen;
  const stiff = aorticStiffness(thickness);
  const commFloor = 0.4 + 0.4 * stiff;
  // Keep the attachment narrow against the sinus wall, then recover
  // support in the belly without changing the free margin or stiff cusps.
  const base = Math.min(1, f / 0.15);
  const reduction = 0.008 - 0.004 * base * base * (3 - 2 * base);
  const support = registration ? 0.011 : 0.011 - reduction * (1 - stiff) * (1 - uTip);
  return (thickness * (0.64 + 0.28 * f) * 0.5 + support + arantius) * (commFloor + (1 - commFloor) * w);
}

/** Azimuths per half sector in the orifice integral: within 0.01 % of the converged area above 0.05 cm² on the 12 cases' roots. */
const ORIFICE_SAMPLES = 64;

/**
 * Geometric orifice area (cm²) the cusps leave, as `aorticCuspDistance` draws them: at each azimuth the lumen is
 * narrowest at the free edge, less the cusp's half thickness there, and that radius swept around the axis is the orifice
 * projected on the root's cross-section. A single short-axis slice through the tips reads 3–6 % more (the free edges
 * rise toward the commissures, so no plane holds them all). The free-edge centreline overstates it by the cusps'
 * thickness: 1.40 against 0.92 cm² in the severe stenosis at its peak (cusps 2.5 mm thick).
 */
export function aorticOrificeAreaCm2(av: AorticValve, root: RootProfile): number {
  if (aorticStiffness(av.thickness) > 0 && av.open > 0) {
    // Asymmetric calcific cusps vary with full azimuth φ: integrate around all 2π.
    const total = ORIFICE_SAMPLES * 2;
    const per = (2 * Math.PI) / av.count;
    let sum = 0;
    for (let i = 0; i < total; i++) {
      const phi = AV_PHI0 + ((i + 0.5) / total) * 2 * Math.PI;
      let psi = (phi - AV_PHI0) % per;
      if (psi < 0) psi += per;
      if (psi > per / 2) psi -= per;
      const q = psi / (per / 2);
      const aq = Math.abs(q);
      cuspProfile(av, root, q, phi);
      const r = prof[6]! - cuspHalfThickness(av.thickness, 1, cuspEdgeWeight(aq), aq);
      if (r > 0) sum += r * r;
    }
    return (Math.PI * sum) / total;
  }
  // the cusps are symmetric about their centres: 2·count half sectors of π/count each, so the area Σ ½ r² dφ is π·mean(r²)
  let sum = 0;
  for (let i = 0; i < ORIFICE_SAMPLES; i++) {
    const q = (i + 0.5) / ORIFICE_SAMPLES;
    const r =
      aorticCuspTip(av, root, q).r - cuspHalfThickness(av.thickness, 1, cuspEdgeWeight(q), q);
    if (r > 0) sum += r * r;
  }
  return (Math.PI * sum) / ORIFICE_SAMPLES;
}

/**
 * Peak opening of the cusps (0 closed … 1 along the sinus wall) for an effective orifice area: the opening whose orifice,
 * contracted by AV_CONTRACTION_COEFFICIENT, is `eoaCm2`, so the 2D, the short axis, the colour jet, the CW and the
 * continuity equation show one valve. The orifice widens monotonically with the opening, so a bisection finds it. Cusps
 * whose full opening leaves less open fully: they then lie along the flow and the contraction fades, so such a valve's
 * own coefficient lies between AV_CONTRACTION_COEFFICIENT and 1 (EOA ≤ GOA in every case: aorticOpening.test.ts).
 *
 * The opening used to be typed per case (anatomy.aorticValve.maxOpeningFraction) and its orifice ignored the Doppler's:
 * the severe stenosis (0.3) left 0.15 cm² for an EOA of 0.78, the moderate one (0.5) 0.56 cm² for 1.05 — severe by
 * planimetry, moderate by continuity — and the artifact case (0.6) 1.04 cm² for 1.15. They now open to 0.58, 0.70 and
 * 0.67, the low-output HFrEF valve to 0.94 and the normal ones to 0.98–1.
 */
export function aorticOpeningForEoa(root: RootProfile, thickness: number, eoaCm2: number): number {
  const goa = eoaCm2 / AV_CONTRACTION_COEFFICIENT;
  const orifice = (open: number): number =>
    aorticOrificeAreaCm2(buildAorticValve(root.count, open, thickness), root);
  if (orifice(1) <= goa) return 1;
  let lo = 0,
    hi = 1;
  for (let i = 0; i < 24; i++) {
    const mid = 0.5 * (lo + hi);
    if (orifice(mid) < goa) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** Free end of a cusp's profile at fraction q of its sector: radius from the axis and height. */
export function aorticCuspTip(
  av: AorticValve,
  root: RootProfile,
  q: number,
): { r: number; t: number } {
  cuspProfile(av, root, q, AV_PHI0 + q * (Math.PI / av.count));
  return { r: prof[6]!, t: prof[7]! };
}
