/**
 * Mitral valve apparatus (decision 76), heart frame: z toward the apex, the hinge plane at the annulus.
 *
 * The annulus is D-shaped: a circle of radius R cut by a straight segment at distance D from the centre on the side
 * facing the aortic valve. That segment is the aortomitral curtain — the fibrous continuity with the aortic root —
 * and the anterior leaflet hangs from it and from a short arc beyond each end (a third of the circumference); the
 * posterior leaflet takes the rest, from commissure to commissure around the back. The saddle rises anteriorly and
 * posteriorly and dips at the commissures, and the anterior part moves with the aortic root rather than with the
 * ventricular base.
 *
 * Closed, the free edges meet on the coaptation line K: on every anteroposterior line (lateral offset u) the point a
 * fixed fraction of the way from the posterior hinge to the anterior one, a curve posterior to the centre. Each
 * leaflet is a fan of fibres converging on a focus on the far side of K — behind it for the anterior leaflet, in
 * front of it for the posterior — so every fibre crosses K once, and that is where its closed free edge ends. Open,
 * the fibres swing away from their focus: the anterior leaflet toward the septum and the outflow tract, its medial
 * part medially; the posterior toward the posterior and lateral walls.
 *
 * It replaced two half-annulus sheets on a circular annulus (decision 46): the anterior hinge then sat inside the
 * outflow tract, 0.6 cm from its axis, so in the parasternal long axis the anterior leaflet hung from nothing; both
 * leaflets seen in the apical four-chamber view were anterior; the closed valve tented 1.2 cm into the ventricle;
 * and the open leaflets swung out of the four-chamber plane.
 */

import { lerp, smoothstep } from '@/core/vec3';
import { fitOpenRotation, OPEN_WALL_GAP_CM, openProfile } from './openLeafletFit';
import { calcificRelief } from './valveMineral';

export interface MitralParams {
  anteriorLeafletLengthCm: number;
  posteriorLeafletLengthCm: number;
  maxOpeningDeg: number;
  thickeningCm: number;
  calcification?: number;
  calcificationPattern?: 'distal' | 'degenerative-basal';
  samSeverity: number;
  prolapse: number;
}

/** Bins per leaflet across its angular span, as seen from its focus. */
export const MV_BINS = 32;
/** Nominal cross-sectional radius of the fibrous ring, before the mural and trigone adjustments. */
export const MITRAL_ANNULUS_RADIUS_CM = 0.11;
/** Basal annular deposit relative to the case's leaflet calcium, in either anatomy. */
export const MITRAL_ANNULUS_CALCIUM_SHARE = 0.15;

export interface MitralLeaflet {
  /** Focus on the anteroposterior axis (v coordinate from the centre). */
  focusV: number;
  /** Direction of the fan's central ray: +1 anterior (û), −1 posterior. */
  axisSign: number;
  /** Half span of ray angles (rad) from the central ray. */
  halfSpan: number;
  /** Per bin: hinge distance from the focus, closed reach from the hinge to K, closed free-edge depth below this fibre's hinge, hinge z (saddle + lift). */
  hinge: Float64Array;
  reach: Float64Array;
  tent: Float64Array;
  hingeZ: Float64Array;
  /** Open profile [a1, z1, a2, z2, a3, z3]: distance along the fibre toward the focus (negative = outward), apical depth. */
  openProf: Float64Array;
  /** Per bin: inward rotation (rad) of the open profile that keeps the open fibre off the ventricular wall (fitOpenLeaflets). */
  openRot: Float64Array;
}

export interface MitralValve {
  cx: number;
  cy: number;
  /** Hinge plane z (annulus). */
  cz: number;
  R: number;
  D: number;
  /** Unit direction from the centre toward the aortic valve. */
  ux: number;
  uy: number;
  saddle: number;
  /** z offset of the anterior (curtain) annulus from the hinge plane: it moves with the aortic root, not the base. */
  lift: number;
  thickness: number;
  open: number;
  /** Fraction of slack taken up between the commissures during filling. */
  fanTension: number;
  /** Coupled displacement of the two margins under rheumatic fusion. */
  domeTension: number;
  /** Extra axial travel of a mobile leaflet swinging through partial opening. */
  axialArc: number;
  /** Apical tether (cm) as a mobile apparatus follows the filling ventricle. */
  preloadCm: number;
  /** Fraction of radial reach carried past the unloaded anterior belly. */
  overhang: number;
  /** Systolic anterior motion: drag demand. Live excursion saturates at full extension. */
  samBlend: number;
  /** True only while aligning the calibrated Rodero CT reference mesh (`m.atrialVolumeReference`). */
  reference?: boolean;
  /** The chamber-volume census and CT registration use their original control polygons. */
  registeredProfile: boolean;
  /** Inflow below the annulus (inflowTaper): inward slope of the outline and the depth where it closes into the cavity profile. */
  inflowSlope: number;
  inflowDepth: number;
  anterior: MitralLeaflet;
  posterior: MitralLeaflet;
}

/**
 * Systolic anterior motion (decision 268). The outflow drags the anterior leaflet toward the septum (`samDrag`), and at a
 * severity of `SAM_CONTACT_SEVERITY` and above the free edge meets the septum. At full extension the wall fit
 * allows contact by rotation around the hinge. Only the registered profile extrapolates beyond full opening.
 * It followed the contraction, which peaks at end-systole, and stopped at 0.8: the leaflet stayed 19–21 mm from the
 * septal muscle through systole.
 */
export const SAM_CONTACT_SEVERITY = 0.6;
export const SAM_MAX_BLEND = 1.2;

/** Load P2 during ejection and release in relaxation. Excursion alone
 * would recreate a hood in diastasis as the leaflets drift together. */
export function mitralProlapseLoad(u = Number.NaN): number {
  return Number.isFinite(u) ? smoothstep(0.14, 0.55, u) * (1 - smoothstep(1, 1.24, u)) : 1;
}

/**
 * Time course of the drag, in ejection times from aortic valve opening (`CycleState.ejectionProgress`). SAM begins with
 * the ejection, at low outflow velocity (Sherrid et al., J Am Coll Cardiol 2000;36:1344–1354), and the drag grows
 * smoothly over its first 0.45 (`SAM_DRAG_RISE`). It begins unloading just before the Doppler's dynamic obstruction
 * peaks at 0.85, and from `SAM_RELEASE_START` the leaflet returns over `SAM_RELEASE` ejection times:
 * as the outflow wanes it lets the leaflet go, and the valve is closed by aortic closure, when the beat tables close the
 * SAM's regurgitant orifice too (cycleModel, 'sam'). Released over 0.4 ejection times from 0.9, the anterior free edge
 * was still 29 mm from the posterior one at aortic closure and coapted 90 ms into isovolumic relaxation: the 2D and the
 * M-mode showed the valve open with no regurgitation in colour or CW, and the end-systolic LV diameter cut the leaflet.
 * Rounded acceleration and braking spread the return without delaying coaptation.
 * The drag followed the aortic opening, √(Q/Qmax), whose slope is infinite as the ejection starts: the tip moved 0.98 cm in
 * the first 1/256 of the cycle of ejection and 2.5 cm in 18 ms (1–3 m/s), a step in M-mode instead of the anterior slope
 * of SAM, and it fell back as steeply as the ejection ended.
 */
export const SAM_DRAG_RISE = 0.45;
export const SAM_RELEASE_START = 0.83;
export const SAM_RELEASE = 1 - SAM_RELEASE_START;

/**
 * Share of the SAM a fibre takes at fraction `q` ∈ (−1, 1) of the anterior fan: the chordae hold the commissures to the
 * tips of the papillary muscles and leave the middle of the leaflet free for the outflow to carry to the septum, as at the
 * A2 scallop in obstructive HCM. Every fibre took the whole blend, and with the contact held into late systole the
 * medial fibres of the HOCM case ran 4.7 mm deep into the posteromedial muscle over the last 30 % of their length; held
 * by their chordae they touch its tip with the free edge, ≤ 1.7 mm deep, while the middle of the leaflet meets the
 * septum. Mirrored in GLSL (`mitralSegOpenness`, glslGenerated.ts).
 */
export function samShare(q: number): number {
  const uPos = Math.max(0, Math.min(1, (q - 0.30) / 0.26));
  return Math.max(0, 1 - q * q) * (1 - uPos * uPos * (3 - 2 * uPos));
}

/**
 * Per-segment mitral openness for segment `seg` (0 basal, 1 mid-body, 2 free edge) at fan fraction `q`:
 * diastolic opening moves all segments together, whereas systolic anterior motion (SAM) bends the A2
 * scallop progressively from basal curtain (`0.18`) through mid-body (`0.64`) to full distal tip contact
 * (`1.0`), tapering to zero on the anterolateral A1 side (`q >= 0.56`) so A4C stays cleanly coapted while
 * preserving PLAX/A3C/M-mode SAM kinematics identically. Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralSegOpenness(open: number, sam: number, q: number, seg: number): number {
  const segW = seg < 0.5 ? 0.18 : seg < 1.5 ? 0.64 : 1.0;
  const uPos = Math.max(0, Math.min(1, (q - 0.30) / 0.26));
  const share = Math.max(0, 1 - q * q) * (1 - uPos * uPos * (3 - 2 * uPos));
  return Math.max(open, sam * share * segW);
}

/**
 * Closed mitral mid-belly arch offset (cm):
 *  - Prolapse (`tent < 0`): convex atrial billowing hood into the LA (`seg = 0, 1`) while the free edge
 *    (`seg = 2`) curves back toward anterior coaptation.
 *  - Pathological apical tethering (`tent > 0.60`, e.g. dilated HFrEF functional MR): secondary-chordal
 *    apical "seagull" concavity bowing the proximal and mid belly toward the LV apex.
 *  - Normal / non-tethered / eccentric volume-overload closed valves (`0 <= tent <= 0.60`): exact 0.
 * Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralClosedArchCm(tent: number, seg: number): number {
  if (seg >= 1.5) return 0;
  // The rounded meridian spreads the belly's deflection over both
  // neighbouring spans. Restore the hood here, keeping its tip fixed.
  if (tent < 0) return tent * (seg < 0.5 ? 1.12 : 2.05);
  if (tent > 0.61) return (tent - 0.61) * (seg < 0.5 ? 1.15 : 1.98);
  return 0;
}

/** How far the outflow has dragged the anterior leaflet toward the septum (0…1) at `u` ejection times from aortic opening. */
export function samDrag(u: number, reference = false): number {
  if (!(u > 0)) return 0;
  if (u < SAM_DRAG_RISE) {
    const s = u / SAM_DRAG_RISE;
    return s * s * (3 - 2 * s);
  }
  const r = reference ? (u - 0.85) / 0.15 : (u - SAM_RELEASE_START) / SAM_RELEASE;
  if (r <= 0) return 1;
  if (r >= 1) return 0;
  if (reference) return 1 - r * r * (3 - 2 * r);
  // Integral of a trapezoidal velocity profile. Zero slopes at both stops,
  // peak normalized speed 1 / (1 - ramp) instead of 1.5.
  const ramp = 0.12;
  const scale = 1 / (1 - ramp);
  if (r < ramp) return 1 - scale * r * r / (2 * ramp);
  if (r > 1 - ramp) return scale * (1 - r) * (1 - r) / (2 * ramp);
  return scale * (1 - r - ramp / 2);
}
/** Linear shortening of the annulus at end systole (area −19 %). */
export const MV_SYSTOLIC_SHORTENING = 0.1;
/** D/R of the D-shaped annulus: anteroposterior diameter ≈ 0.82 of the intercommissural one. */
export const MV_D_RATIO = 0.64;
/** Anterior leaflet arc beyond each end of the straight segment (rad, seen from the centre). */
export const AML_ARC_EXTENSION = 0.35;
/** Closed free edges meet this fraction of the way from the posterior hinge to the anterior one. */
const COAPT = 0.38;
/**
 * Closed profile vertices as fractions of the reach to K and of the depth of the free edge below the hinge: the body
 * descends steadily. A profile that kept the body at the height of its hinge until the last third ([0.02, 0.26, 1])
 * left the bodies of the curtain fibres high, and the apical four-chamber plane, whose hinges are the low commissural
 * points of the saddle, showed the closed valve sagging 6 mm toward the atrium, a prolapse in a normal heart.
 */
export const CLOSED_REACH = [0.36, 0.71, 1];
export const CLOSED_DEPTH = [0.3, 0.62, 1];

const segAngle = (R: number, D: number): number => Math.atan2(Math.sqrt(R * R - D * D), D);

/** v of the coaptation line at lateral offset u. */
function coaptV(u: number, R: number, D: number): number {
  const s = Math.sqrt(Math.max(0, R * R - u * u));
  const vAnt = Math.min(D, s);
  return -s + COAPT * (vAnt + s);
}

const SLIT_HALF_SPAN_FRACTION = 0.48;

/** Distance from a focus (v = fv, u = 0) along a unit direction whose v component is dv to the D-shaped annulus. */
function rayToAnnulus(fv: number, dv: number, R: number, D: number): number {
  const b = fv * dv;
  const sCircle = -b + Math.sqrt(Math.max(0, b * b - fv * fv + R * R));
  if (dv > 1e-9) {
    const sSeg = (D - fv) / dv;
    if (sSeg > 0 && sSeg < sCircle) return sSeg;
  }
  return sCircle;
}

/** Hinge height above the hinge plane at angle theta from the anteroposterior axis: saddle plus the curtain lift. */
export function hingeHeight(
  R: number,
  D: number,
  saddle: number,
  lift: number,
  u: number,
  v: number,
): number {
  const theta = Math.atan2(Math.abs(u), v);
  const onCurtain = Math.max(
    0,
    Math.min(1, (segAngle(R, D) + AML_ARC_EXTENSION - theta) / AML_ARC_EXTENSION),
  );
  return saddle * ((u * u) / (u * u + v * v || 1)) + lift * onCurtain;
}

/** The two fans see the same contact arc from different foci. In the
 * projected annulus v = v0 + k u². Its signed arc length (cm), measured
 * from A2/P2, gives both sides the same shoulder and chordal load. */
function contactArc(R: number, D: number) {
  const theta = segAngle(R, D) + AML_ARC_EXTENSION;
  const end = R * Math.sin(theta), v0 = coaptV(0, R, D);
  const k = (R * Math.cos(theta) - v0) / (end * end);
  const length = (u: number) => 0.5 * u * Math.hypot(1, 2 * k * u) + Math.asinh(2 * k * u) / (4 * k);
  return { v0, k, length, halfLength: length(end) };
}

function buildLeaflet(
  anterior: boolean,
  R: number,
  D: number,
  saddle: number,
  lift: number,
  tentBase: number,
  tetherAL: number,
  tetherPM: number,
  openProf: Float64Array,
  centralAreaCm2: number,
  registeredProfile: boolean,
  arc: ReturnType<typeof contactArc>,
  contact: number,
  depth: number,
  commissuralLoad: number,
  scallop = 0,
  tetherLoad = 0,
  systolicLoad = 0,
): MitralLeaflet {
  const axisSign = anterior ? 1 : -1;
  // foci on the far side of the coaptation line
  // Move the anterior focus behind the tangent at the commissure.
  // Otherwise the outer fibres stop halfway across the posterior fan.
  const focusV = anterior ? -(0.85 + 0.78 * contact) * R : 0.85 * D;
  const theta0 = segAngle(R, D);
  const thetaC = theta0 + AML_ARC_EXTENSION;
  // hinge angle seen from the centre for a ray at angle psi from the fan's central ray
  const hingeOf = (psi: number): { s: number; v: number; u: number; theta: number } => {
    const dv = Math.cos(psi) * axisSign,
      du = Math.sin(psi);
    const s = rayToAnnulus(focusV, dv, R, D);
    const v = focusV + s * dv,
      u = s * du;
    return { s, v, u, theta: Math.atan2(Math.abs(u), v) };
  };
  // the fan spans the rays whose hinge lies on this leaflet's arc of the annulus
  const inArc = (psi: number): boolean => {
    const th = hingeOf(psi).theta;
    return anterior ? th <= thetaC : th >= thetaC;
  };
  let lo = 0,
    hi = Math.PI * 0.999;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    if (inArc(mid)) lo = mid;
    else hi = mid;
  }
  const halfSpan = lo;
  const hinge = new Float64Array(MV_BINS),
    reach = new Float64Array(MV_BINS),
    tent = new Float64Array(MV_BINS),
    hingeZ = new Float64Array(MV_BINS);
  for (let k = 0; k < MV_BINS; k++) {
    const psi = -halfSpan + ((k + 0.5) / MV_BINS) * 2 * halfSpan;
    const h = hingeOf(psi);
    hinge[k] = h.s;
    // closed reach: from the hinge along the ray back toward the focus until the coaptation line
    const dv = Math.cos(psi) * axisSign,
      du = Math.sin(psi);
    const g = (s: number): number => {
      const u = s * du;
      return focusV + s * dv - lerp(coaptV(u, R, D), arc.v0 + arc.k * u * u, contact);
    };
    let a = 0,
      b = h.s;
    const ga = g(a);
    for (let i = 0; i < 40; i++) {
      const m = (a + b) / 2;
      if (Math.sign(g(m)) === Math.sign(ga)) a = m;
      else b = m;
    }
    const sK = (a + b) / 2;
    // In regurgitation the closed tips leave a central, tapered slit. Its width integrates
    // to the effective systolic orifice across the central portion of the coaptation line.
    const gapHalfSpan = SLIT_HALF_SPAN_FRACTION * R;
    const taper = Math.max(0, 1 - ((sK * du) / gapHalfSpan) ** 2);
    const halfWidth = ((3 * centralAreaCm2) / (8 * gapHalfSpan)) * taper;
    reach[k] = Math.max(0.05, h.s - sK - halfWidth / Math.max(0.45, Math.abs(dv)));
    // As the slit closes, redundant tissue either side of P2
    // reaches around A2 without crossing the central flow path.
    const fan = Math.abs(psi / halfSpan);
    reach[k] = reach[k]! + 0.34 * scallop * smoothstep(0.24, 0.57, fan)
      * (1 - smoothstep(0.72, 0.91, fan));
    const hz = hingeHeight(R, D, saddle, lift, h.u, h.v);
    hingeZ[k] = hz;
    // Both leaflets' free edges reach the same height on K: the line between the posterior and anterior hinges on this
    // anteroposterior line, at the coaptation fraction, plus the tenting depth. Measured from each fibre's own hinge,
    // so a curtain lifted with the aortic root steepens the anterior leaflet instead of leaving its edge above the
    // posterior one.
    const uK = sK * du;
    const sP = Math.sqrt(Math.max(0, R * R - uK * uK));
    const zPost = hingeHeight(R, D, saddle, lift, uK, -sP);
    const zLine = zPost + COAPT * (hingeHeight(R, D, saddle, lift, uK, Math.min(D, sP)) - zPost);
    const t = Math.abs(uK) / R;
    // papillary tether: each muscle pulls its half of both leaflets (negative u is the anterolateral side), less toward
    // the commissures, the same at the same point of K for both leaflets so the edges still meet
    const side = Math.max(-1, Math.min(1, uK / R));
    const tether = (tetherAL * (1 - side) + tetherPM * (1 + side)) / 2;
    // A prolapsing posterior leaflet billows most in its central scallop. A normal
    // leaflet (tentBase = 0.35 cm) retains its original coaptation line.
    // A redundant central scallop extends into its neighbours. Taper before
    // the tethered commissures, keeping the registered CT hinge table intact.
    const shoulder = registeredProfile ? Math.min(1, fan / 0.8)
      : Math.min(1, Math.max(0, (fan - 0.38 - 0.29 * scallop) / (0.56 - 0.24 * scallop)));
    const prolapseShare = 1 - shoulder * shoulder * (3 - 2 * shoulder);
    const localTent = 0.35 + (tentBase - 0.35) * prolapseShare;
    const slackZ = zLine + (localTent + tether) * (1 - 0.7 * t * t);
    const along = arc.length(uK) / arc.halfLength;
    const endZ = saddle * Math.sin(thetaC) ** 2;
    // The closing margins descend together up to the commissural chord.
    // Only the last fibres turn back into the saddle.
    const distal = smoothstep(0.55, 0.94, Math.abs(along));
    const loadZ = endZ + (depth + tether + 0.17 * along - endZ) * (1 - along ** 4)
      + commissuralLoad * distal * (0.32 + 0.12 * along);
    // Resolve the papillary load along the entire line of closure. Using
    // fan angle here would displace A2 and P2 by different amounts.
    const central = 1 - smoothstep(0.32, 0.95, t);
    const shoulders = smoothstep(0.42, 0.76, t) * (1 - smoothstep(0.77, 0.90, t));
    tent[k] = lerp(slackZ, loadZ, contact) - hz + 0.46 * tetherLoad * central
      + 0.19 * systolicLoad * shoulders * (1 - smoothstep(0.78, 0.87, fan));
  }
  return {
    focusV,
    axisSign,
    halfSpan,
    hinge,
    reach,
    tent,
    hingeZ,
    openProf,
    openRot: new Float64Array(MV_BINS),
  };
}

/**
 * @param lift z offset of the anterior (curtain) annulus relative to the hinge plane: the aortic root moves half as
 * much as the ventricular base, and the curtain with it.
 * @param tetherAL,tetherPM apical pull (cm) of each papillary muscle on the closed coaptation (papillaryTether).
 * @param ejectionProgress ejection times since the aortic valve opened (CycleState.ejectionProgress), for the SAM drag.
 */
/**
 * Rheumatic mitral leaflet restriction factor (0 for non-rheumatic valves >= 52°, including dilated
 * low-output hearts like HFrEF at 55°; rising toward 1 for severe rheumatic stenosis at 32°). Drives
 * monotonic anterior-leaflet "hockey-stick" doming, posterior-leaflet tethering, and the mechanical
 * opening-snap stop (`rheumaticOpeningCurve`). Automatically mirrored to GPU via `MVL_OPEN` and
 * `MVL_A_PROF_BASE`/`MVL_P_PROF_BASE`.
 */
export function rheumaticDomingFactor(maxOpeningDeg: number): number {
  return Math.min(1, Math.max(0, (52 - maxOpeningDeg) / 22));
}

/**
 * The fused portion of the leaflet reaches its stop early. The compliant remainder
 * follows the full inflow excursion, preserving the small E–F slope. Both Hermite
 * ramps have zero slope at closure and at their stops. This pose value is sent to
 * both renderers (MVL_OPEN), independently of the Doppler effective area and PHT.
 */
export function rheumaticOpeningCurve(open: number, dome: number, reference = false): number {
  if (!(dome > 0)) return open;
  const clamped = Math.max(0, Math.min(1, open));
  if (!(clamped > 0)) return clamped;
  const d = Math.min(1, dome);
  const cap = 1 - 0.46 * d;
  if (reference) {
    // The CT registration mesh was baked with the original opening profile.
    const k = Math.max(0.105, 1 - d);
    return cap * (clamped / (clamped + k * (1 - clamped)));
  }
  const snap = Math.min(1, clamped / 0.6);
  const early = snap * snap * (3 - 2 * snap);
  const full = clamped * clamped * (3 - 2 * clamped);
  // Blend continuously from free motion at 52° to the restricted profile at
  // 32°. At the severe stop, dy/dx ≤ cap × (0.84 × 2.5 + 0.16 × 1.5).
  const restricted = Math.min(1, d / rheumaticDomingFactor(32));
  return cap * ((1 - restricted) * clamped + restricted * (0.84 * early + 0.16 * full));
}

/** Slight variation in jet loading, deterministic on replay. The integer
 * carrier is also the key for reusing diastolic M-mode pulses. */
export const arFlutterCycles = (rrS: number, beatIndex = 0) =>
  Math.max(1, Math.round(37 * rrS) + Math.round(Math.sin(2.4 * beatIndex)));

/**
 * High-frequency diastolic anterior mitral leaflet fluttering (~37 Hz)
 * produced by a severe aortic regurgitant jet impinging on the open AML (`arImpingement > 0`,
 * `mvOpen > 0.15`). Bounded well below `LEAFLET_MAX_MPS = 0.6 m/s` and zero in systole,
 * non-AR cases, and Rodero CT.
 */
export function arLeafletFlutter(
  arImpingement: number,
  mvOpen: number,
  phase: number,
  rrS: number,
  beatIndex = 0,
): number {
  if (!(arImpingement > 0) || !(mvOpen > 0.15)) return 0;
  const t = Math.min(1, (mvOpen - 0.15) / 0.25);
  const openEnv = t * t * (3 - 2 * t);
  const k = arFlutterCycles(rrS, beatIndex);
  // The jet-loaded free edge continues to vibrate during diastasis.
  // Keep the carrier nearly sinusoidal and vary the sideband phase with it.
  const turn = 2 * Math.PI * phase;
  const angle = k * turn + 0.62 * Math.sin(3 * turn + k) + 0.16 * Math.sin(7 * turn);
  const wave = (0.90 + 0.10 * Math.sin(5 * turn)) * Math.sin(angle);
  // A partly unloaded leaflet still oscillates in diastasis. Keep even
  // its largest deflection inside the 1.5 impingement stop.
  return (0.50 - 0.06 * mvOpen) * arImpingement * openEnv * wave;
}

export function buildMitralValve(
  cx0: number,
  cy0: number,
  cz: number,
  R0: number,
  toAortaX: number,
  toAortaY: number,
  p: MitralParams,
  open: number,
  contraction: number,
  lift: number,
  tetherAL = 0,
  tetherPM = 0,
  ejectionProgress = Number.NaN,
  effectiveAreaCm2 = 0,
  reference = false,
  arImpingement = 0,
  calibratingChambers = false,
  meanRegurgitantAreaCm2 = 0,
): MitralValve {
  // The chamber fit integrates the polyline at end systole. Using the
  // dynamic prolapse hood here would move its septal and caval anchors.
  const registeredProfile = reference || calibratingChambers;
  const l = Math.hypot(toAortaX, toAortaY) || 1;
  // systolic annular contraction (area about a fifth smaller at end systole): the fibrous curtain keeps its place and
  // the muscular posterior annulus moves toward it
  const R = R0 * (1 - MV_SYSTOLIC_SHORTENING * contraction);
  const D = R * MV_D_RATIO;
  const shift = (R0 - R) * MV_D_RATIO;
  const cx = cx0 + (toAortaX / l) * shift,
    cy = cy0 + (toAortaY / l) * shift;
  // saddle: the commissures lie 0.3 cm apical of the anterior and posterior horns, and the anterior horn rises with the
  // root in systole — annular height ≈ 11 % of the intercommissural width in diastole and ≈ 15 % in systole (normal
  // 3D values 10.6 ± 3.7 % and 13.5 ± 4.0 %)
  const saddle = 0.3;
  const openScale = (p.maxOpeningDeg * Math.PI) / 180 / 1.22;
  const dome = rheumaticDomingFactor(p.maxOpeningDeg);
  // For a mobile valve, convert inflow to excursion. Near coaptation a
  // longer lever needs less angular travel for the same tip speed. Restore
  // full excursion progressively, keeping the two stops and event times.
  // The fused valve and the registered CT model have their own profiles.
  const stroke = Math.min(contraction, 1 - contraction);
  // Limit the correction to early filling and terminal closure. In slow
  // mid-diastolic filling the equilibrium angle still follows the inflow.
  const u = Math.max(0, Math.min(1, (0.30 - stroke) / 0.20));
  const fastSlope = 0.9 * Math.min(1, 2.4 / p.anteriorLeafletLengthCm);
  const initialSlope = 1 - u * u * (3 - 2 * u) * (1 - fastSlope);
  const excursion = dome > 0 || reference
    ? rheumaticOpeningCurve(open, dome, reference)
    : open * (initialSlope + (1 - initialSlope) * open * open * open);
  // Q/v becomes unreliable as the pressure gradient disappears. A tethered
  // valve still has a residual opening then. Blend from RVol/VTI to the
  // instantaneous slit over the first and last 0.5% of stroke. The open
  // leaflet profile takes over during filling.
  const tGap = Math.max(0, Math.min(1, (stroke - 0.0002) / (0.005 - 0.0002)));
  const gap = reference ? 1 : tGap * tGap * (3 - 2 * tGap);
  // Vertical billowing alone leaves overlapping solid tips at A2/P2. Separate
  // their facing margins across the annulus as the leak recruits. The two
  // rounded ends consume a strip of width 2t in the parabolic opening.
  // Keep the midpoint fixed and preserve the registered CT profile.
  const residual = registeredProfile ? 0 : meanRegurgitantAreaCm2 * (1 - excursion) ** 2;
  let centralAreaCm2 = p.prolapse === 0 && p.samSeverity === 0
    ? effectiveAreaCm2 * gap + residual * (1 - gap) : 0;
  if (p.prolapse > 0 && !registeredProfile && effectiveAreaCm2 > 0) {
    const t = mitralHalfThickness(p.thickeningCm, 1, 1) * mitralTipFeatherScale(p.thickeningCm, 1);
    const gapHalfSpan = SLIT_HALF_SPAN_FRACTION * R;
    const edge = Math.min(1, effectiveAreaCm2 / (t * t));
    // The oblique free edge occupies more of a nascent slit than a
    // horizontal tip. Once the slit clears it, only the rounded ends matter.
    const ends = (8 / 3) * gapHalfSpan * t * edge;
    // As the hood turns back toward A2, its oblique margin and attached
    // chord occupy part of the slit. The allowance vanishes with the gap.
    const returning = Number.isFinite(ejectionProgress) ? smoothstep(1, 1.16, ejectionProgress) : 0;
    centralAreaCm2 = Math.max(effectiveAreaCm2 + ends, ends * Math.hypot(1, p.prolapse))
      + ends * p.prolapse * returning;
  }
  const halfGap = p.prolapse > 0 ? effectiveAreaCm2 / (2 * 1.6 * R) : 0;
  const prolapseLoad = mitralProlapseLoad(ejectionProgress) * (1 - excursion);
  const billow = p.prolapse * prolapseLoad;
  // The redundant belly stays loaded through isovolumic relaxation,
  // after the regurgitant slit has closed.
  const hood = !registeredProfile && Number.isFinite(ejectionProgress)
    ? p.prolapse * (1 - excursion) * smoothstep(0.14, 0.55, ejectionProgress)
      * (1 - smoothstep(1.22, 1.49, ejectionProgress)) : billow;
  const chordalLoad = 0.16 * billow * (1 - contraction * contraction);
  const ar = dome <= 0 ? Math.max(0, Math.min(1.5, arImpingement)) : 0;
  // During partial opening a mobile leaflet sweeps an arc, retaining
  // axial reach as the radial gap falls. Limit this to the free swing
  // between the rapid opening and closing transients. The rheumatic
  // profile is already constrained by its fused commissures.
  const swing = Math.max(0, 1 - ((excursion - 0.39) / 0.39) ** 2);
  const axialArc = registeredProfile || dome > 0 ? 0 : (1 - u * u * (3 - 2 * u)) * swing * swing;
  // As the annulus returns toward the atrium, the papillary heads draw
  // the mobile free margin apically. Follow actual longitudinal position
  // rather than relying on a volume-only correction near end filling.
  // A regurgitant jet impinges on the exposed leaflet during filling.
  // At coaptation the jet must not suppress systolic chordal traction.
  const preload = Math.min(1, Math.max(0, contraction / 0.42));
  const mobility = Math.min(1, Math.max(0, (p.maxOpeningDeg - 55) / 15));
  // Non-rheumatic valves (maxOpeningDeg >= 55°, including HFrEF low-flow tethering) keep
  // elliptical commissural fan unfolding in diastole without altering systolic preloadCm.
  // Mild/moderate basal posterior MAC only partially stiffens the lateral fan.
  const openFanMobility = Math.min(1, Math.max(0, (p.maxOpeningDeg - 44) / 11));
  const shell = p.calcificationPattern === 'degenerative-basal'
    ? mitralAnnulusMacThickCm(p.calcification ?? 0, 1, 1, 0) : 0;
  const fixed = shell > 0 ? 0.35 * smoothstep(0.05, 0.14, shell) : 0;
  const tension = 0.218 * (1 - preload * preload * (3 - 2 * preload));
  const exposed = 1 - (1 - excursion) ** 2;
  const mobileShare = 1 - Math.min(1, 2 * p.prolapse + Math.min(1, 2 * ar) * exposed);
  const slack = Math.max(0, 0.96 * (1 - 0.8 * cz) - tension);
  // Fused chordae tether both margins near closure. The pull subsides
  // as the ventricle shortens or the dome opens under the filling gradient.
  const fusedLoad = 0.48 * (1 - contraction) * dome * (1 - excursion) ** 3;
  const preloadCm = registeredProfile ? 0 : chordalLoad + fusedLoad + mobility *
    (tension * (1 - Math.min(1, p.prolapse + p.samSeverity)) + mobileShare * slack);
  // Early ejection loads the closed belly before the papillary tether
  // relaxes. Ease in and out without moving the end-diastolic insertions.
  const early = Number.isFinite(ejectionProgress)
    ? Math.max(0, 1 - ((ejectionProgress - 0.15) / 0.15) ** 2) : 0;
  const overhang = (0.4 + 0.45 * early * early) * Math.max(0, preloadCm - 0.47);
  const antAngles =
    dome > 0
      ? [
          -0.61 * openScale - 0.5 * dome,
          -0.7 * openScale + 0.06 * dome,
          // Limit the inward curl of the distal third. The early tip polygon
          // recovers its area without widening the whole short-axis cut.
          -0.79 * openScale + (reference ? 0.78 : 0.68) * dome,
        ]
      : [
          (-0.61 + 0.25 * ar) * openScale,
          (-0.7 + 0.12 * ar) * openScale,
          (-0.79 - 0.03 * ar) * openScale,
        ];
  const samBlend = Math.min(
    SAM_MAX_BLEND,
    (p.samSeverity / SAM_CONTACT_SEVERITY) * samDrag(ejectionProgress, reference),
  );
  // Allow up to 4% elastic extension under drag. Fit the loaded profile
  // to the wall before packing it so both renderers use the same contact.
  const strain = registeredProfile ? 0 : 0.04 * Math.min(1, samBlend);
  // With the margin held against the septum the descending annulus
  // shortens the hinge-to-tip chord. Take up this displacement as a
  // bend in the belly (meridianHandles) before fitting the tip to the wall.
  const descent = Math.min(0.31, 0.52 * Math.max(0, cz - 0.39));
  const fold = registeredProfile ? 0 : descent * Math.min(1, samBlend);
  const anteriorProfile = openProfile(antAngles, (1 - fold) * (1 + strain) * p.anteriorLeafletLengthCm / 3);
  if (dome > 0 && !registeredProfile) {
    // Fused tips stop first. The remaining compliant belly bows under
    // early inflow pressure and recoils as the E wave decelerates. Keep
    // the orifice and the calibrated hinge tangent fixed.
    const recoil = smoothstep(0.77, 0.95, open);
    anteriorProfile[2] = anteriorProfile[2]! - dome * (0.035 * open * open + 0.06 * recoil);
  }
  const postAngles =
    dome > 0
      ? [
          -0.61 * openScale * (1 - 0.52 * dome),
          -0.79 * openScale * (1 - 0.88 * dome),
          -0.96 * openScale * (1 - 1.25 * dome),
        ]
      : [-0.61 * openScale, -0.79 * openScale, -0.96 * openScale];
  const sysExtra = p.samSeverity > 0 || dome > 0 ? 0.14 : 0.22;
  const sysCoapt = registeredProfile || p.prolapse > 0
    ? 0.35
    : 0.35 + sysExtra * smoothstep(0.55, 0.85, contraction) * (1 - smoothstep(0.0, 0.08, excursion));
  // During ejection the distal rough zones share a curved line. A
  // prolapsing P2 retains its independent billow behind that line, and
  // lets go of it in relaxation: held until the orifice closed, A2 crossed
  // the last 10 ms of the regurgitant jet.
  const arc = contactArc(R, D);
  const release = Number.isFinite(ejectionProgress) ? smoothstep(0.84, 1, ejectionProgress) : 1;
  const contact = registeredProfile ? 0 : smoothstep(0.25, 0.88, contraction)
    * (1 - smoothstep(0, 0.65, excursion)) * (1 - Math.min(1, samBlend))
    * (1 - Math.min(1, 2 * p.prolapse) * (1 - release))
    * ((dome > 0 || p.prolapse > 0) && Number.isFinite(ejectionProgress) ? 1 - smoothstep(0.98, 1.17, ejectionProgress) : 1);
  // The exposed posterior scallop unfolds under the regurgitant stream.
  const unfolding = registeredProfile ? 0 : 0.27 * smoothstep(0.1, 0.5, ar) * smoothstep(0.55, 0.88, excursion);
  // Release the commissural chords over the first fifth of the excursion, most of it at once: any
  // faster and the lateral margins jump more than 3.8 mm between acquired frames, any slower and
  // the first open frame of a small hypertrophied cavity leaves them in the wall.
  const commissuralLoad = dome > 0 ? 0 : smoothstep(0.20, 0.70, cz) * Math.max(0, 1 - excursion / 0.18) ** 3;
  // These displacements enter the same packed fibre tables read by
  // mvHandles. Keep registration and unloaded diastolic motion intact.
  const systolicLoad = registeredProfile ? 0 : smoothstep(0.42, 0.94, contraction)
    * (1 - smoothstep(0, 0.25, excursion));
  const tetherLoad = p.prolapse > 0 || p.samSeverity > 0 ? 0
    : systolicLoad * smoothstep(0.72, 1, contraction) * smoothstep(0.10, 0.32, meanRegurgitantAreaCm2);
  const lateBillow = registeredProfile || !Number.isFinite(ejectionProgress) ? 0
    : smoothstep(1.03, 1.21, ejectionProgress) * smoothstep(0.12, 0.62, hood);
  const depth = 0.70 + 0.08 * (1 - smoothstep(0.94, 1.3, cz))
    + 0.32 * Math.min(1, ar) + 0.25 * billow;
  return {
    cx,
    cy,
    cz,
    R,
    D,
    ux: toAortaX / l,
    uy: toAortaY / l,
    saddle,
    lift,
    thickness: p.thickeningCm,
    open: excursion,
    // A tethered apparatus can reach its own peak excursion without
    // unfolding the lateral scallops as far as a freely mobile valve.
    fanTension: registeredProfile ? 0 : (1 - fixed) * openFanMobility * smoothstep(0.60, 0.93, excursion),
    // As the LV expands and the papillary origins separate, the fused
    // margins return toward the annular axis during E–F descent.
    domeTension: registeredProfile ? 0 : Math.min(1, dome / rheumaticDomingFactor(32))
      * excursion / 0.58 * smoothstep(0.4, 0.8, contraction),
    axialArc,
    preloadCm,
    // Signed anterior belly deflection. In SAM the free edge releases
    // first and the belly recoils as the ventricle relaxes.
    overhang: overhang - (registeredProfile || !Number.isFinite(ejectionProgress) ? 0
      : p.samSeverity * smoothstep(0.58, 0.93, ejectionProgress)
        * (1 - smoothstep(1.14, 1.43, ejectionProgress)) * (1 - excursion)),
    samBlend,
    reference,
    registeredProfile,
    inflowSlope: 0,
    inflowDepth: 2,
    // normal physiological systolic coaptation depth ~5.2 mm apical of the hinge line (keeping ED bit-exact
    // for basal PLAX calipers while giving realistic systolic A4C/A2C coaptation depth and retaining the closed
    // mitral smile in 3rd-ICS PSAX-MV ES); prolapse billows P2 clearly (> 2 mm) into the LA (`mitralClosedArchCm`).
    anterior: buildLeaflet(
      true,
      R,
      D,
      saddle,
      lift,
      sysCoapt + 0.53 * lateBillow -
        (registeredProfile ? 0.5 * p.prolapse : 0.20 * billow - halfGap),
      tetherAL,
      tetherPM,
      anteriorProfile,
      centralAreaCm2 * (1 - 0.80 * billow * contact),
      registeredProfile,
      arc, contact, depth, commissuralLoad, 0, tetherLoad, systolicLoad,
    ),
    posterior: buildLeaflet(
      false,
      R,
      D,
      saddle,
      lift,
      sysCoapt -
        (registeredProfile ? (reference ? 1.4 : 1.15) * p.prolapse : 1.22 * hood + halfGap),
      tetherAL,
      tetherPM,
      openProfile(postAngles, (p.posteriorLeafletLengthCm + unfolding) / 3),
      centralAreaCm2,
      registeredProfile,
      arc, contact * (1 - Math.min(1, 2 * hood)), depth, commissuralLoad,
      !registeredProfile && Number.isFinite(ejectionProgress) ? smoothstep(0.80, 1, ejectionProgress)
        * smoothstep(0, 0.60, hood) : 0,
      tetherLoad, systolicLoad,
    ),
  };
}

/**
 * Chordal reach per cm of total leaflet length (anterior + posterior): the distance from a papillary tip to the anterior
 * (fibrous) annulus that the chordae and leaflets span without pulling the coaptation toward the apex. Set so that the
 * normal case's longer muscle is just untethered at its longest (early systole, 3.35 cm with leaflets of 2.4 + 1.3 cm).
 * Until decision 225 it was 0.97, measured to the annulus centre from tips 0.6 cm deeper in the ventricle.
 */
export const CHORDAL_REACH_PER_CM = 0.91;

/**
 * Apical pull (cm) of one papillary muscle on the closed leaflets: how far its tip lies beyond the reach of the chordae
 * and leaflets, projected on the long axis. In a remodelled, spherical ventricle the muscles move apically and outward
 * while the chordae keep their length, so the coaptation is dragged into the ventricle (functional MR). Normal tenting
 * height is 5–6 mm and 8–12 mm with functional MR.
 */
export function papillaryTether(
  tipX: number,
  tipY: number,
  tipZ: number,
  cx: number,
  cy: number,
  cz: number,
  p: MitralParams,
): number {
  const dx = tipX - cx,
    dy = tipY - cy,
    dz = tipZ - cz;
  const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const beyond =
    dist - CHORDAL_REACH_PER_CM * (p.anteriorLeafletLengthCm + p.posteriorLeafletLengthCm);
  return beyond > 0 ? (beyond * dz) / dist : 0;
}

/** Finite support (cm) of the valve-cell overlap calculation outside a leaflet. */
export const SHEET_MARGIN_CM = 0.12;

/** Result of the last query: distance, fraction hinge→free edge, leaflet (0 anterior, 1 posterior), weight, fan azimuth q, normal. */
export const mitralHit = { d: 1e3, frac: 0, leaflet: 0, w: 1, q: 0, nx: 0, ny: 0, nz: 1, insetX: 0, insetY: 0 };

const poly = new Float64Array(6);
const fibreLeft = [0, 0, 0], fibreRight = [0, 0, 0], candidate = [0, 0, 0];

function sampleBins(tab: Float64Array, f: number, mv: MitralValve): number {
  const x = Math.max(0, Math.min(MV_BINS - 1, f - 0.5));
  const i = Math.min(MV_BINS - 2, Math.floor(x));
  const w = x - i;
  const a = tab[i]!, b = tab[i + 1]!;
  if (mv.registeredProfile || mv.thickness >= 0.2 || mv.samBlend >= 1) return a * (1 - w) + b * w;
  const left = i === 0 ? 0 : 0.5 * (b - tab[i - 1]!);
  const right = i === MV_BINS - 2 ? 0 : 0.5 * (tab[i + 2]! - a);
  const cubic = a + w * (left + w * (3 * (b - a) - 2 * left - right + w * (left + right - 2 * (b - a))));
  return lerp(cubic, a * (1 - w) + b * w, smoothstep(0, 1, mv.samBlend));
}

/** Fraction of the distal posterior segment present at a fan azimuth: gentle anatomical indentations
 * between P1/P2 and P2/P3 that preserve continuous PSAX-MV fish-mouth closure without dotted gaps. */
export function posteriorTipFraction(q: number): number {
  const offset = (Math.abs(q) - 0.48) / 0.23;
  const shoulder = Math.max(0, 1 - offset * offset);
  return 1 - 0.54 * shoulder * shoulder;
}

/** Distal vertex of a shorter open fibre falls on its last segment. All queries,
 * chordal insertion points and the wall-clearance fit use the same profile. */
function openCoordinate(L: MitralLeaflet, i: number, tipFraction: number): number {
  if (i < 4) return L.openProf[i]!;
  const base = L.openProf[i - 2]!;
  return base + tipFraction * (L.openProf[i]! - base);
}

/** P1 and P3 unfold with P2 under load. Retain the two indentations at
 * the free margin, but don't cut through the entire posterior sheet.
 * These same lengths constrain the wall fit, chordal attachments and GLSL. */
function openFibreScale(q: number, tension: number): number {
  const slack = 0.55 + 0.45 * Math.sqrt(Math.max(0, 1 - q * q));
  return lerp(slack, 1.02, tension * smoothstep(0.2, 0.48, Math.abs(q)));
}

function openPosteriorTip(q: number, tension: number): number {
  return lerp(posteriorTipFraction(q), 1, tension * 0.82);
}

/** Current control polygon in the fibre plane, shared by ray queries, normals and chordal insertions. */
function meridianHandles(mv: MitralValve, L: MitralLeaflet, leaflet: number, q: number, f: number): void {
  const sam = leaflet !== 0 ? 0 : mv.registeredProfile ? mv.samBlend : Math.min(1, mv.samBlend);
  const open = mv.open;
  const reach = sampleBins(L.reach, f, mv);
  const tent = sampleBins(L.tent, f, mv);
  const tipOpenness = mitralSegOpenness(open, sam, q, 2);
  const openScale = openFibreScale(q, leaflet === 1 ? mv.fanTension : 0);
  const tipFraction = leaflet === 1 ? openPosteriorTip(q, mv.fanTension) : 1;
  let rot = tipOpenness > 0 ? sampleBins(L.openRot, f, mv) : 0;
  // Swing through the ventricle as drag builds. At full extension A2
  // follows the fitted septum, while chordal restraint holds its shoulders
  // slightly more apical. Taper both effects away at the commissures.
  const drag = mv.registeredProfile ? 0 : sam * samShare(q);
  if (drag > 0) {
    const restraint = Math.max(0, Math.min(1, (0.44 - mv.cz) / 0.17));
    const shoulder = q * q / (q * q + 0.0025) * restraint;
    // Leave full extension with zero swing slope and fade the free-opening arc under drag.
    rot += drag * (0.8 * (1 - sam) * (1 - sam) + 0.30 * shoulder);
  }
  const cr = Math.cos(rot),
    sr = Math.sin(rot);
  // The fibrous hinge and body move together. Only the distal anterior
  // rough zone can trail past P2. The shorter posterior scallop unloads
  // sooner, with progressively less travel toward its two commissures.
  const shared = Math.min(0.218, mv.preloadCm);
  const mobile = mv.preloadCm - shared;
  const posteriorLoad = shared * Math.min(1, Math.max(0, 2 - 4 * q * q)) +
    Math.min(0.252, mobile) * Math.min(1, Math.max(0, 2 - 12 * q * q));
  for (let i = 0; i < 3; i++) {
    const segOpen = mitralSegOpenness(open, sam, q, i);
    const c = 1 - segOpen;
    const sArc = Math.max(0, Math.min(1, segOpen));
    const uArc = Math.max(0, Math.min(1, (sArc - 0.3) / 0.7));
    const arcBump = uArc * uArc * (1 - uArc) * (1 - uArc);
    const zOpen = mv.reference
      ? segOpen
      : leaflet === 0
        ? segOpen + 1.6 * (1 - drag) * arcBump + 0.16 * mv.axialArc
        : segOpen + 5.8 * arcBump + 0.26 * mv.axialArc;
    const oa = openCoordinate(L, i * 2, tipFraction) * openScale,
      oz = openCoordinate(L, i * 2 + 1, tipFraction) * openScale;
    const arch = mv.registeredProfile && tent < 0 && i < 2
      ? tent * (i === 0 ? 0.58 : 0.74)
      : mitralClosedArchCm(tent, i);
    const czClosed = tent * CLOSED_DEPTH[i]! + (mv.reference ? 0 : arch);
    poly[i * 2] = reach * CLOSED_REACH[i]! * c + (oa * cr + oz * sr) * segOpen;
    const load = leaflet === 0
      ? (i === 2 ? mv.preloadCm : shared) * (1 - segOpen ** 5)
      : posteriorLoad * c * c;
    poly[i * 2 + 1] = czClosed * (1 - zOpen) + (oz * cr - oa * sr) * zOpen +
      load * CLOSED_DEPTH[i]!;
  }
  // Turn down into the contact zone along the last third. The opposing
  // margins lie against one another before the chordal insertions.
  if (!mv.registeredProfile && open < 0.48 && tent > 0) {
    const apposition = smoothstep(0.20, 0.53, mv.cz) * (1 - smoothstep(0, 0.48, open))
      * (1 - Math.min(1, mv.samBlend)) * (leaflet === 0 ? smoothstep(0.37, 0.58, tent) : smoothstep(0, 0.16, tent));
    poly[0] = lerp(poly[0]!, reach * 0.66, apposition);
    poly[2] = lerp(poly[2]!, reach * 1.035, apposition);
    const basal = leaflet === 0 ? 0.26 : -0.12 * smoothstep(0.12, 0.38, Math.abs(q));
    poly[1] = lerp(poly[1]!, basal * poly[5]!, apposition);
    poly[3] = lerp(poly[3]!, (leaflet === 0 ? 0.38 : 0.18) * poly[5]!, apposition);
  }
  // Long, taut secondary chordae replace the short, turned-down
  // apposition zone with a continuous apical tent on both sides.
  if (!mv.registeredProfile && tent > 1 && open < 0.32) {
    const taut = smoothstep(1, 1.35, tent) * (1 - smoothstep(0, 0.32, open));
    poly[0] = lerp(poly[0]!, 0.43 * reach, taut);
    poly[1] = lerp(poly[1]!, 0.19 * poly[5]!, taut);
    poly[2] = lerp(poly[2]!, 0.78 * reach, taut);
    poly[3] = lerp(poly[3]!, 0.56 * poly[5]!, taut);
  }
  // The posterior belly carries the closing load between its mural
  // hinge and the short zone of apposition. Do not move either endpoint.
  if (!mv.registeredProfile && leaflet === 1 && open < 0.48) {
    const load = smoothstep(0.54, 0.86, mv.cz) * (1 - smoothstep(0, 0.48, open)) * (1 - q * q) ** 2;
    poly[0] = poly[0]! - 0.10 * load * reach;
    poly[1] = poly[1]! - 0.12 * load;
    poly[3] = poly[3]! - 0.055 * load;
  }
  // Tension at the rough zone draws the free edge inward. The belly bows
  // around its strut, while the commissural hinges remain continuous.
  if (mv.fanTension > 0) {
    const fan = Math.abs(q);
    const flex = mv.fanTension * (1 - q * q) ** 2;
    // The two shoulders flex under filling load but the commissural
    // insertion and the papillary attachment remain on their trajectories.
    // A2 stays straight towards the septum (EPSS) and the P2 belly stays
    // behind it (M-mode W). Only the free edge of the mural leaflet curls
    // inwards, which with the spread commissures gives the fish-mouth.
    const shoulder = mv.fanTension * smoothstep(0.40, 0.70, fan) * (1 - smoothstep(0.83, 1, fan));
    poly[0] = poly[0]! + shoulder * (leaflet === 0 ? 0.085 : 0.075) + flex * (leaflet === 0 ? 0.19 : 0.08);
    poly[2] = poly[2]! + (leaflet === 0 ? 0.035 : -0.015) * shoulder + flex * (leaflet === 0 ? 0 : -0.035);
    const pull = mv.fanTension * (1 - smoothstep(0.69, 0.95, fan));
    const lateral = smoothstep(0.20, 0.72, fan);
    const flank = mv.fanTension * smoothstep(0.15, 0.42, fan) * (1 - smoothstep(0.58, 0.84, fan));
    poly[2] = poly[2]! + pull * (leaflet === 0 ? 0.08 - 0.10 * lateral : 0.04 * lateral - 0.06)
      + flank * (leaflet === 0 ? 0.05 : 0.04);
    poly[4] = poly[4]! + pull * (leaflet === 0 ? 0.19 * lateral - 0.02 : 0.22 - 0.05 * lateral)
      + flank * (leaflet === 0 ? 0.06 : 0.05);
  }
  // Keep the distal scallops together as the shorter mural fan unfolds.
  if (mv.fanTension > 0 && leaflet === 1) {
    const fan = Math.abs(q);
    const edge = smoothstep(0.48, 0.88, fan);
    const reachZ = 0.085 + 0.09 * smoothstep(1.48, 1.66, mv.R) * (1 - smoothstep(0.01, 0.12, mv.inflowSlope))
      + 0.115 * edge + 0.105 * smoothstep(1.43, 1.65, mv.R) * (1 - posteriorTipFraction(q));
    poly[5] = poly[5]! + mv.fanTension * reachZ;
  }
  if (mv.fanTension > 0) {
    const u = q * q;
    const j = Math.max(0, Math.min(1, (Math.abs(q) - 0.72) / 0.28));
    const seam = mv.fanTension * j * j * j * (10 + j * (6 * j - 15));
    const hinge = sampleBins(L.hinge, f, mv);
    const endV = mv.D * Math.cos(AML_ARC_EXTENSION)
      - Math.sqrt(mv.R * mv.R - mv.D * mv.D) * Math.sin(AML_ARC_EXTENSION);
    const radius = (endV - L.focusV) / (L.axisSign * Math.cos(L.halfSpan));
    // Interpolate the radius in q², constraining the slope so that
    // d(radius * sin(psi))/dq vanishes at the common commissure.
    const slope = -0.5 * L.halfSpan * radius / Math.tan(L.halfSpan);
    // A narrow ventricle supports the belly closer to the hinge.
    const support = smoothstep(0.10, 0.20, mv.inflowSlope);
    // The belly leads the tip during early filling, then relaxes
    // as the annulus returns towards the base.
    const earlyBow = 0.20 * smoothstep(0.96, 1.16, mv.cz);
    // A partially recruited fan has less AP clearance and reaches
    // the commissures earlier. The free edge retains its own trajectory.
    const centre = (endV - L.focusV) * L.axisSign + mv.R * ((leaflet === 0 ? 0.655 : 0.58)
      - (0.8 + 0.21 * support) * (1 - mv.fanTension) * smoothstep(0, 0.5, mv.fanTension)
      - 0.07 * (1 - smoothstep(1.29, 1.34, mv.R))
      + (0.08 + earlyBow) * support * (1 - smoothstep(1.40, 1.65, mv.R)) * mv.fanTension);
    const target = centre + u * ((2 - u) * (radius - centre) - (1 - u) * slope);
    // As the annulus recoils, release the belly before the free
    // edge. The shorter posterior leaflet returns to its hinge first.
    const release = (1 - smoothstep(0.64, 0.74, mv.cz)) * (1 - smoothstep(1.43, 1.65, mv.R));
    const bias = leaflet === 0 ? 0.28 + (1 - mv.fanTension) : 0.72 * (1 - release) + 0.35 * (1 - mv.fanTension);
    const shape = mv.fanTension * (bias + (1 - bias) * smoothstep(0.08 + 0.26 * release, 0.86 - 0.03 * release, Math.abs(q)));
    for (let i = 0; i < 3; i++) {
      const follow = i === 0 ? 0.76 : 1;
      const weight = i === 2 ? mv.fanTension * smoothstep(0.86, 0.99, Math.abs(q)) : lerp(shape * follow, 1, seam);
      poly[2 * i] = lerp(poly[2 * i]!, hinge - (i === 2 ? radius : target), weight);
      poly[2 * i + 1] = lerp(poly[2 * i + 1]!, 0.54 * (i + 1), i === 2 ? weight : seam);
    }
    // The shared arc can undo the wall fit. Where the fitted fibre
    // turns inward past its resting angle, carry that turn into the
    // commissural belly, leaving the hinge and chordal insertion fixed.
    const restAngle = leaflet === 0 ? 0.65 : 0.80;
    const inset = 0.23 * mv.fanTension * smoothstep(0.72, 0.98, Math.abs(q))
      * smoothstep(restAngle, restAngle + 0.15, rot);
    poly[0] = poly[0]! + inset;
    poly[2] = poly[2]! + 0.40 * inset;
  }
  // Roll the basal fibres inwards before the rough zone unfolds.
  // The free edge and the common commissural tangent are unchanged.
  if (leaflet === 0 && mv.fanTension > 0) {
    const roll = mv.fanTension * smoothstep(0.65, 0.9, mv.fanTension) * (1 - smoothstep(0.44, 0.72, Math.abs(q)))
      * (1 - smoothstep(1.43, 1.65, mv.R)) * (1 - smoothstep(0.24, 0.29, mv.inflowSlope));
    // The anterolateral shoulder unfolds towards the fibrous trigone.
    // In a wide ring the chordal fan is already taut transversely.
    const lateral = mv.fanTension * smoothstep(0.06, 0.48, -q) * (1 - smoothstep(0.65, 0.96, -q))
      * (1 - smoothstep(1.42, 1.64, mv.R));
    const compact = 1 - smoothstep(1.29, 1.37, mv.R);
    const shoulder = compact * mv.fanTension * smoothstep(0.02, 0.40, -q) * (1 - smoothstep(0.53, 0.90, -q));
    poly[0] = poly[0]! + 0.14 * roll - (0.31 + 0.42 * compact) * lateral;
    poly[2] = poly[2]! - 0.046 * roll + (0.10 + 0.16 * compact) * lateral - 0.50 * shoulder;
  }
  // In rheumatic disease the restricted posterior scallop follows the
  // anterior dome towards the outflow. The handles have opposite local
  // axes. Restrain both fused tips relative to the bowing bellies so
  // the early opening stays in the inflow path. P2 shortens centrally.
  if (mv.domeTension > 0) {
    const fan = Math.abs(q);
    const pull = mv.domeTension * (1 - smoothstep(0.62, 0.98, fan));
    const central = 1 - smoothstep(0.25, 0.60, fan);
    // Once the opening snap is over the pliable belly of A2 fills towards the
    // outflow while its fused tip is held back: a curved dome instead of a
    // straight-cornered box. Holding the tip back further narrows the throat
    // the jet needs; a fuller belly steepens the slow E–F descent.
    const bow = 1 - smoothstep(0.95, 1.24, mv.cz);
    poly[0] = poly[0]! + pull * (leaflet === 0 ? -0.06 - 0.12 * bow : 0.06);
    poly[2] = poly[2]! + pull * (leaflet === 0 ? -0.11 - 0.2 * bow : 0.13 + 0.05 * central);
    poly[4] = poly[4]! + pull * (leaflet === 0 ? -0.07 + 0.03 * bow : 0.03 + 0.07 * central);
    // Bend the anterior body towards the septum and constrain the
    // opposing belly. Both tips keep the calibrated fused trajectory.
    const dome = pull * smoothstep(0.56, 0.81, mv.cz);
    if (leaflet === 0) {
      poly[0] = poly[0]! - 0.24 * dome;
      poly[2] = poly[2]! - 0.04 * dome * central;
    } else {
      poly[2] = poly[2]! + 0.11 * dome * central;
    }
    if (leaflet === 1) poly[5] = poly[5]! + mv.domeTension * (-0.09 + 0.12 * smoothstep(0, 0.16, fan));
  }
  if (!mv.registeredProfile && leaflet === 1 && tent < 0) {
    // Recurve the redundant scallop back to the opposing margin. The hood shows
    // after mid systole, as the click does, and is complete at end systole; any
    // fuller before and it cuts the eccentric jet short at its origin, any
    // sooner and it carries the mid-systolic orifice onto the annular plane, where
    // a PISA radius drawn into the posterior atrium reads as ventricular.
    const recurve = 0.3 * smoothstep(0.72, 1.00, mv.cz) + 0.7 * smoothstep(1.12, 1.35, mv.cz);
    const hood = smoothstep(0, 0.40, -tent) * (1 - open) * recurve;
    // Separate the two sides of the hood. Its crest sits over the
    // middle of P2, with a broad mural shoulder and a returning edge.
    poly[0] = lerp(poly[0]!, -0.08 * reach, hood);
    poly[2] = lerp(poly[2]!, 0.97 * reach, hood);
    poly[1] = poly[1]! - 0.17 * hood;
    poly[3] = poly[3]! - 0.36 * hood * tent;
    poly[5] = poly[5]! - (1.28 + 0.64 * smoothstep(0.48, 0.66, reach / mv.R)) * hood * tent;
  }
  if (leaflet === 0 && mv.overhang < 0) {
    poly[0] = poly[0]! + 0.58 * mv.overhang * reach;
    poly[1] = poly[1]! - 0.42 * mv.overhang;
    poly[2] = poly[2]! + 0.68 * mv.overhang * reach;
    poly[3] = poly[3]! - 0.86 * mv.overhang;
  }
  if (leaflet === 0 && mv.overhang > 0) {
    // Carry the belly to the coaptation line before the loaded margin
    // turns apically. Leave both the hinge and the tip on their trajectories.
    poly[2] = poly[2]! + mv.overhang * (1 - tipOpenness) ** 2 * reach;
  }
  // SAM pulls the rough zone towards the outflow. P2 follows the
  // proximal A2 belly, not the elongated septal tip.
  if (!mv.registeredProfile && mv.samBlend > 0 && leaflet === 1) {
    const follow = Math.min(1, mv.samBlend) * (1 - smoothstep(0.28, 0.84, Math.abs(q)));
    poly[0] = poly[0]! + 0.24 * follow;
    poly[2] = poly[2]! + 0.38 * follow;
    poly[4] = poly[4]! + 0.42 * follow;
    poly[3] = poly[3]! - 0.17 * follow;
    poly[5] = poly[5]! - 0.19 * follow;
  }
  // Under SAM the tip reaches the septum, but the belly still bows toward
  // coaptation, leaving the proximal outflow tract clear. Take up the slack
  // as the shoulders release, then relax the bow as the annulus descends.
  if (drag > 0) {
    const tension = 0.8 * drag * Math.min(1, Math.max(0, 1 - (mv.cz - 0.4) * 1.8));
    const bend = (mv.cz - 0.49) / 0.11;
    const slack = Math.max(0, 1 - bend * bend);
    const bow = 0.19 + 0.30 * slack * slack;
    poly[2] = poly[2]! + tension * ((2 / 3) * poly[4]! + bow * reach - poly[2]!);
    poly[3] = poly[3]! + tension * ((2 / 3) * poly[5]! - poly[3]!);
    poly[0] = poly[0]! + tension * (0.5 * poly[2]! - poly[0]!);
    poly[1] = poly[1]! + tension * (0.5 * poly[3]! - poly[1]!);
    poly[0] = lerp(poly[0]!, 1.23 * reach, drag);
    poly[1] = lerp(poly[1]!, 0.43 * poly[5]!, drag);
    poly[2] = lerp(poly[2]!, 0.65 * reach, drag);
    poly[3] = lerp(poly[3]!, 0.81 * poly[5]!, drag);
  }
}

// Position and analytic derivative of the last meridional evaluation.
const meridian = { x: 0, z: 0, dx: 0, dz: 0 };

/**
 * Integrate a smoothstep blend of adjacent fibre directions over each pair
 * of thirds. H(t) = 2t³ − t⁴ is twice the primitive of smoothstep on [0,1].
 * The derivative is a convex combination of the three control edges, each
 * of integrated weight one. Thus length cannot exceed the control polygon,
 * hinge and tip stay fixed, and both tangent and curvature are continuous.
 * Blend 45% of the cubic Bézier on the same controls to spread local
 * flexion over the whole meridian. Both curves interpolate the endpoints
 * with identical end tangents. The reference CT keeps its original polygon.
 */
function meridianAt(s: number): void {
  const x = poly[0]!, z = poly[1]!;
  const ax = poly[2]! - 2 * x, az = poly[3]! - 2 * z;
  const bx = poly[4]! - 2 * poly[2]! + x, bz = poly[5]! - 2 * poly[3]! + z;
  const t = s / 3;
  const a = Math.min(1, s * 0.5), b = Math.max(0, (s - 1) * 0.5);
  const h1 = 0.55 * (a * a * a * (2 - a) + Math.max(0, s - 2)) + 0.45 * t * t * (3 - t);
  const h2 = 0.55 * b * b * b * (2 - b) + 0.45 * t * t * t;
  const d1 = 0.55 * a * a * (3 - 2 * a) + 0.45 * t * (2 - t);
  const d2 = 0.55 * b * b * (3 - 2 * b) + 0.45 * t * t;
  meridian.x = s === 3 ? poly[4]! : s * x + h1 * ax + h2 * bx;
  meridian.z = s === 3 ? poly[5]! : s * z + h1 * az + h2 * bz;
  meridian.dx = x + d1 * ax + d2 * bx;
  meridian.dz = z + d1 * az + d2 * bz;
}

function leafletDistance(
  v: number,
  u: number,
  zr0: number,
  mv: MitralValve,
  L: MitralLeaflet,
  leaflet: 0 | 1,
  best: number,
): number {
  const dv = v - L.focusV;
  const rho = Math.hypot(dv, u);
  if (rho < 1e-6) return best;
  const psi = Math.atan2(u, dv * L.axisSign);
  const q = psi / L.halfSpan;
  if (q <= -1 || q >= 1) return best;
  const f = ((q + 1) / 2) * MV_BINS;
  const hingeS = sampleBins(L.hinge, f, mv);
  const zr = zr0 - sampleBins(L.hingeZ, f, mv);
  meridianHandles(mv, L, leaflet, q, f);
  const inw = hingeS - rho;
  // inward direction (toward the focus) in the heart frame
  const ix = -(dv * mv.ux - u * mv.uy) / rho,
    iy = -(dv * mv.uy + u * mv.ux) / rho;
  // Project onto the control hull only to seed the continuous minimizer.
  const p = meridian;
  let minD2 = Infinity, pos = 0, ax = 0, az = 0;
  for (let i = 0; i < 3; i++) {
    const bx = poly[i * 2]!, bz = poly[i * 2 + 1]!;
    const ex = bx - ax, ez = bz - az;
    const l2 = ex * ex + ez * ez;
    const t = Math.max(0, Math.min(1, ((inw - ax) * ex + (zr - az) * ez) / Math.max(1e-10, l2)));
    const qx = ax + ex * t - inw, qz = az + ez * t - zr;
    const d2 = qx * qx + qz * qz;
    if (d2 < minD2) {
      minD2 = d2;
      pos = i + t;
      if (mv.registeredProfile) {
        // Preserve the exact binary64 distance and tangent used by CT
        // registration, without a round trip through the curve parameter.
        p.x = ax + ex * t;
        p.z = az + ez * t;
        p.dx = ex;
        p.dz = ez;
      }
    }
    ax = bx;
    az = bz;
  }
  // Bounded Gauss–Newton along the true curve. Never move off the free edge.
  for (let j = 0; j <= 3 && !mv.registeredProfile; j++) {
    meridianAt(pos);
    if (j === 3) break;
    const dot = (inw - p.x) * p.dx + (zr - p.z) * p.dz;
    const step = dot / Math.max(1e-10, p.dx * p.dx + p.dz * p.dz);
    const next = Math.min(3, Math.max(0, pos + step));
    if (Math.abs(next - pos) < 1e-7) break;
    pos = next;
  }
  const dx = p.x - inw, dz = p.z - zr;
  let d = Math.sqrt(dx * dx + dz * dz);
  let hitQ = q, inset = p.x, dirX = ix, dirY = iy, da = p.dx, depth = p.dz;
  let tx = 0, ty = 0, tz = 0;
  // Preserve the calibrated fusion and septal-contact limits. Unload
  // the transverse correction continuously as A2 comes to its stop.
  const freedom = mv.registeredProfile || mv.thickness >= 0.2 ? 0 : 1 - smoothstep(0, 1, mv.samBlend);
  const refine = freedom > 0;
  if (d < (refine ? 0.28 : 0.48)) {
    const step = (1 - 0.5 * freedom) / MV_BINS;
    const lo = Math.max(-1, q - step), hi = Math.min(1, q + step);
    unspreadPoint(mv, leaflet, lo, pos / 3, fibreLeft);
    unspreadPoint(mv, leaflet, hi, pos / 3, fibreRight);
    tx = fibreRight[0]! - fibreLeft[0]!;
    ty = fibreRight[1]! - fibreLeft[1]!;
    tz = fibreRight[2]! - fibreLeft[2]!;
    // One two-parameter Gauss–Newton correction in the tangent plane.
    // The transverse column is a chord, so dq is in chord widths. At a
    // pinned end solve along the edge. Accept only an actual 3D decrease.
    if (refine) {
      const radial = ix * tx + iy * ty;
      const aa = tx * tx + ty * ty + tz * tz;
      const ab = radial * da + tz * depth;
      const bb = da * da + depth * depth;
      const ra = radial * dx + tz * dz, rb = da * dx + depth * dz;
      const ds = (ab * ra - aa * rb) / Math.max(1e-12, aa * bb - ab * ab);
      const next = Math.max(0, Math.min(3, pos + freedom * Math.max(-0.35, Math.min(0.35, ds))));
      const dq = -(ra + ab * (next - pos)) / Math.max(1e-12, aa);
      const fan = Math.max(-1, Math.min(1, q + freedom * (hi - lo) * Math.max(-2, Math.min(2, dq))));
      // This also writes the candidate meridian and its derivative into
      // the shared scratch object p. Only commit them on improvement.
      unspreadPoint(mv, leaflet, fan, next / 3, candidate);
      const x = candidate[0]! - mv.cx - (mv.ux * v - mv.uy * u);
      const y = candidate[1]! - mv.cy - (mv.uy * v + mv.ux * u);
      const z = candidate[2]! - mv.cz - zr0;
      const trial = Math.sqrt(x * x + y * y + z * z);
      if (trial < d) {
        d = trial;
        pos = next;
        hitQ = fan;
        const angle = fan * L.halfSpan;
        const cos = L.axisSign * Math.cos(angle), sin = Math.sin(angle);
        dirX = -(mv.ux * cos - mv.uy * sin);
        dirY = -(mv.uy * cos + mv.ux * sin);
        inset = p.x;
        da = p.dx;
        depth = p.dz;
      }
    }
  }
  if (d >= best) return best;
  mitralHit.d = d;
  mitralHit.frac = pos / 3;
  mitralHit.leaflet = leaflet;
  mitralHit.w = mitralFanWeight(hitQ, mitralHit.frac, mv.fanTension, freedom);
  mitralHit.q = hitQ;
  mitralHit.nx = -depth * dirX;
  mitralHit.ny = -depth * dirY;
  mitralHit.nz = da;
  mitralHit.insetX = dirX * inset;
  mitralHit.insetY = dirY * inset;
  const den = dirY * tx - dirX * ty;
  if (Math.abs(den) > 1e-6) {
    const k = (mitralHit.nx * tx + mitralHit.ny * ty + da * tz) / den;
    mitralHit.nx -= k * dirY;
    mitralHit.ny += k * dirX;
  }
  return d;
}

/** A taut commissure has no free-edge notch. Away from the hinge and
 * chordal tips, spread the same material over the distended belly. The edge
 * of a pliable leaflet (`freedom` 1) thins over its last 6 % instead of 10 %:
 * the nearest-fibre search moves the hit outwards, and with the old width the
 * short posterior leaflet sank into the blood echo in A2C. */
export function mitralFanWeight(q: number, frac: number, tension: number, freedom: number): number {
  const load = Math.max(0, Math.min(1, tension));
  const seam = smoothstep(0.90 + 0.04 * freedom, 1, Math.abs(q));
  const belly = smoothstep(0.18, 0.52, frac) * (1 - smoothstep(0.76, 1, frac));
  return 1 - seam * (1 - load) - 0.32 * load * belly * (1 - smoothstep(0.43, 0.74, Math.abs(q)));
}

/**
 * Rheumatic mitral calcification field `deposit ∈ [0, 1]` at profile fraction `frac` (0 hinge → 1 free edge),
 * fan azimuth `q ∈ [-1, 1]` (commissures near `±1`), and `leaflet` (0 anterior, 1 posterior).
 * Combines commissural fusion calcification (`|q| ∈ [0.65, 0.95]`), asymmetric distal rough-zone tip nodules,
 * and focal mid-body plaques. The mineral field is zero in the intervening fibrous zones even
 * where the leaflet still has a bright interface. Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralCalciumPatch(frac: number, q: number, leaflet: number): number {
  const f = Math.max(0, Math.min(1, frac));
  const qc = Math.max(-1, Math.min(1, q));
  const aq = Math.abs(qc);
  const isPost = leaflet > 0.5 ? 1 : 0;
  // Confine the mineral core to |q| ∈ [0.65, 0.95]. Fibrous thickening
  // spans the wider fused shoulders without mineralizing the whole body.
  const commSpan = (aq - 0.80) / 0.15;
  const commQ = Math.max(0, 1 - commSpan * commSpan);
  const commFrac = 0.7 + 0.3 * Math.min(1, Math.max(0, (f - 0.06) / 0.45));
  const commAsym = 0.82 + 0.18 * Math.sin(1.9 * qc + 0.7 * isPost);
  const commissure = commQ * commQ * commFrac * commAsym;
  // 2) Distal rough-zone nodular plaques with distinct phases for AML (0) vs PML (1)
  const ph = isPost * 1.85;
  const tipEnv = Math.max(0, Math.min(1, (f - 0.72) / 0.24));
  const tipSmooth = tipEnv * tipEnv * (3 - 2 * tipEnv);
  const tipWave1 = 0.5 + 0.5 * Math.cos(4.6 * qc + 0.35 + ph + 0.45 * Math.sin(5.2 * f));
  const tipWave2 = 0.5 + 0.5 * Math.cos(7.2 * qc - 1.1 - 0.8 * ph + 3.8 * f);
  const w1 = tipWave1 * tipWave1;
  const w2 = tipWave2 * tipWave2;
  const tipNodule = tipSmooth * (0.14 + 0.86 * Math.max(w1 * w1, 0.85 * w2 * w2));
  // 3) Asymmetric mid-belly focal plaques breaking up the PSAX-MV ring while leaving fibrous troughs low
  const midF = (f - (0.34 + 0.1 * isPost)) / 0.22;
  const midEnv = Math.max(0, 1 - midF * midF);
  // The larger anterior plaque spans more of the belly in azimuth.
  // It stays separate from the fused commissure and the opposite nodule.
  const n1q = (qc - (-0.32 + 0.68 * isPost)) / (isPost ? 0.20 : 0.28);
  const n1f = (f - (0.38 + 0.08 * isPost)) / 0.16;
  const n1 = Math.max(0, 1 - n1q * n1q - n1f * n1f);
  const n2q = (qc - (0.28 - 0.14 * isPost)) / 0.18;
  const n2f = (f - (0.26 + 0.18 * isPost)) / 0.15;
  const n2 = Math.max(0, 1 - n2q * n2q - n2f * n2f);
  const midPlaque = 0.9 * Math.max(n1 * n1, 0.82 * n2 * n2) * (0.65 + 0.35 * midEnv);
  return Math.min(1, Math.max(commissure, Math.max(tipNodule, midPlaque)));
}

/** Degenerative calcium extends from the annulus into the leaflet base, predominantly posteriorly; rheumatic calcium forms commissural and nodular plaques. */
export function mitralLeafletCalcium(
  amount: number,
  fraction: number,
  leaflet: number,
  basal: number,
  q: number,
): number {
  if (basal <= 0.5) return amount * (0.17 + 0.83 * mitralCalciumPatch(fraction, q, leaflet));
  const fade = Math.max(0, Math.min(1, (fraction - 0.10) / 0.67));
  const basalWeight = 1 - fade * fade * (3 - 2 * fade);
  const posteriorWeight = 0.55 + 0.45 * leaflet;
  return amount * posteriorWeight * (0.12 + 0.88 * basalWeight);
}

/**
 * Half thickness (cm) of a mitral leaflet at profile fraction `frac` (0 hinge → 1 free edge) and fan edge weight `w`:
 * subtle basal annular wedge (`frac < 0.16`), delicate mid-leaflet clear zone, and thickened distal rough/coaptation
 * zone (`frac > 0.58`) where primary/marginal chordae insert. Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralHalfThickness(thickness: number, frac: number, w: number): number {
  const f = Math.max(0, Math.min(1, frac));
  const h = Math.max(0, 1 - f / 0.16);
  const u = Math.max(0, Math.min(1, (f - 0.58) / 0.42));
  const profile = 0.52 + 0.2 * h * h + 0.58 * u * u * (3.1 - 2.1 * u);
  return (thickness * profile * 0.5 + 0.032) * (0.4 + 0.6 * w);
}

/**
 * Free-margin feathering (`frac > 0.90`) for non-rheumatic analytic mitral leaflets (`!mv.reference`),
 * giving whisper-delicate tips without altering Rodero CT reference valves or rheumatic MS thickened tips.
 * Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralTipFeatherScale(thickness: number, frac: number): number {
  const f = Math.max(0, Math.min(1, frac));
  const thickNorm = Math.max(0, Math.min(1, (thickness - 0.14) / 0.08));
  const e = Math.max(0, Math.min(1, (f - 0.90) / 0.10));
  return 1 - 0.27 * (1 - thickNorm) * e * e * (3 - 2 * e);
}

/**
 * Rheumatic commissural fusion thickening (cm) across the fused anterolateral/posteromedial shoulders
 * (`|q| ∈ [0.68, 0.96]`) in open severe MS (`thickness >= 0.20 && open > 0.1`). Zero on all non-rheumatic
 * and closed valves. Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralCommissuralFusionCm(thickness: number, q: number, open: number): number {
  if (thickness < 0.2 || open <= 0.1) return 0;
  const aq = Math.abs(q);
  const s = (aq - 0.81) / 0.21;
  const lobe = Math.max(0, 1 - s * s);
  const tOpen = Math.min(1, (open - 0.1) / 0.3);
  const tThick = Math.min(1, (thickness - 0.2) / 0.04);
  return (0.084 + 0.026 * q) * tThick * tOpen * lobe * lobe;
}

/**
 * Distance from a heart-frame point to the mitral leaflets. Writes `mitralHit`; returns the local half thickness,
 * so the point is inside a leaflet when mitralHit.d < the returned value.
 */
export function mitralDistance(x: number, y: number, z: number, mv: MitralValve): number {
  mitralHit.d = 1e3;
  const dx = x - mv.cx,
    dy = y - mv.cy;
  const zr0 = z - mv.cz;
  if (zr0 > 3.5 || zr0 < -2.5 || dx * dx + dy * dy > (mv.R + 2.2) * (mv.R + 2.2)) return 0;
  const v = dx * mv.ux + dy * mv.uy;
  const across = -dx * mv.uy + dy * mv.ux;
  const spread = transverseStrain(mv, zr0);
  const pivot = strainPivot(mv);
  const u = (across + pivot * spread) / (1 + spread);
  let best = leafletDistance(v, u, zr0, mv, mv.anterior, 0, Infinity);
  best = leafletDistance(v, u, zr0, mv, mv.posterior, 1, best);
  if (!(best < Infinity)) return 0;
  if (spread > 0 && best < 0.5) {
    const hit = mitralHit;
    // Pull the material point and the surface normal back through the
    // same map as the chordal insertion. The normal is a covector.
    hit.insetX -= mv.uy * (across - u);
    hit.insetY += mv.ux * (across - u);
    const nu = (mv.ux * hit.ny - mv.uy * hit.nx) / (1 + spread);
    hit.nx += mv.uy * spread * nu;
    hit.ny -= mv.ux * spread * nu;
    const slope = (transverseStrain(mv, zr0 + 0.001) - transverseStrain(mv, zr0 - 0.001)) * 500;
    hit.nz -= slope * (u - pivot) * nu;
  }
  const half =
    mitralHalfThickness(mv.thickness, mitralHit.frac, mitralHit.w) *
      (mv.reference ? 1 : mitralTipFeatherScale(mv.thickness, mitralHit.frac)) +
    (mv.reference ? 0 : mitralCommissuralFusionCm(mv.thickness, mitralHit.q, mv.open));
  // The fibrous base fans out as the chordal rough zone thins.
  if (!mv.registeredProfile && mitralHit.d < 0.35) {
    const belly = smoothstep(0, 0.16, mitralHit.frac) * (1 - smoothstep(0.32, 0.82, mitralHit.frac));
    const load = mitralHit.leaflet === 1 ? smoothstep(0.54, 0.86, mv.cz) * (1 - mv.open) : 0;
    const basal = 1 - smoothstep(0.15, 0.43, mitralHit.frac);
    // A stretched basal fan spreads the tissue over a wider ring.
    const support = mitralHit.leaflet === 0 ? (0.047 - 0.027 * smoothstep(1.56, 1.79, mv.R)) * mv.fanTension * basal
      : (0.046 * load + 0.024 * Math.min(1, mv.samBlend)) * belly;
    // The fused margin thickens laterally while the central slit remains mobile.
    const tip = (0.018 * smoothstep(0.26, 0.46, Math.abs(mitralHit.q)) - 0.003)
      * mv.domeTension * smoothstep(0.50, 0.85, mitralHit.frac);
    return half + support + tip + belly * 0.012 * mv.fanTension;
  }
  return half;
}

/**
 * Point of a leaflet's current profile at fraction q ∈ (−1, 1) of its fan (negative = the anterolateral side) and
 * fraction `along` ∈ [0, 1] of its meridian from the hinge (1 = the free edge), in the heart frame.
 */
export function mitralLeafletPoint(
  mv: MitralValve,
  leaflet: 0 | 1,
  q: number,
  along: number,
  out: number[],
): void {
  unspreadPoint(mv, leaflet, q, along, out);
  const u = -(out[0]! - mv.cx) * mv.uy + (out[1]! - mv.cy) * mv.ux;
  const extra = (u - strainPivot(mv)) * transverseStrain(mv, out[2]! - mv.cz);
  out[0] = out[0]! - mv.uy * extra;
  out[1] = out[1]! + mv.ux * extra;
}

function strainPivot(mv: MitralValve): number {
  return mv.R * (0.29 * smoothstep(0, 0.18, mv.inflowSlope)
    + 0.27 * smoothstep(0.18, 0.29, mv.inflowSlope) + 0.28 * (1 - smoothstep(1.27, 1.36, mv.R)));
}

// The mobile fan spreads between the commissural chordae under inflow
// load. Keep the saddle fixed and release the distal anterior margin.
function transverseStrain(mv: MitralValve, z: number): number {
  // In a steeply tapering inflow, extra spread at partial opening
  // forces the wall fit to turn the free edge inward and back out.
  const slack = 0.48 * (1 - smoothstep(0.24, 0.35, mv.inflowSlope)) * (1 - mv.fanTension);
  return mv.fanTension * (0.32 + slack - 0.13 * smoothstep(0.04, 0.29, mv.inflowSlope)
    - 0.04 * smoothstep(0.26, 0.32, mv.inflowSlope))
    * smoothstep(0.30, 1.05, z) * (1 - smoothstep(1.55, 2.25, z));
}

function unspreadPoint(
  mv: MitralValve, leaflet: 0 | 1, q: number, along: number, out: number[],
): void {
  const L = leaflet === 0 ? mv.anterior : mv.posterior;
  const psi = q * L.halfSpan;
  const f = ((q + 1) / 2) * MV_BINS;
  const hingeS = sampleBins(L.hinge, f, mv);
  meridianHandles(mv, L, leaflet, q, f);
  const s = Math.max(0, Math.min(1, along)) * 3;
  if (mv.registeredProfile) {
    const i = Math.min(2, Math.floor(s));
    const a = i === 0 ? 0 : poly[2 * i - 2]!, z = i === 0 ? 0 : poly[2 * i - 1]!;
    meridian.x = a + (poly[2 * i]! - a) * (s - i);
    meridian.z = z + (poly[2 * i + 1]! - z) * (s - i);
  } else {
    meridianAt(s);
  }
  const dv = Math.cos(psi) * L.axisSign,
    du = Math.sin(psi);
  const sd = hingeS - meridian.x;
  const v = L.focusV + sd * dv,
    u = sd * du;
  out[0] = mv.cx + mv.ux * v - mv.uy * u;
  out[1] = mv.cy + mv.uy * v + mv.ux * u;
  out[2] = mv.cz + sampleBins(L.hingeZ, f, mv) + meridian.z;
}

/** Free-edge point of a leaflet at fraction q ∈ (−1, 1) of its fan (negative = the anterolateral side). */
export function mitralFreeEdge(mv: MitralValve, leaflet: 0 | 1, q: number, out: number[]): void {
  mitralLeafletPoint(mv, leaflet, q, 1, out);
}

/** Height (z) of the annulus at the angular position of (x, y) around the valve centre: saddle and curtain lift. */
export function mitralHingeZ(x: number, y: number, mv: MitralValve): number {
  const dx = x - mv.cx,
    dy = y - mv.cy;
  return (
    mv.cz +
    hingeHeight(mv.R, mv.D, mv.saddle, mv.lift, -dx * mv.uy + dy * mv.ux, dx * mv.ux + dy * mv.uy)
  );
}

/** Signed distance (cm, negative inside) to the D-shaped annulus outline projected on the hinge plane. */
export function mitralOutlineSdf(x: number, y: number, mv: MitralValve): number {
  const dx = x - mv.cx,
    dy = y - mv.cy;
  return Math.max(Math.hypot(dx, dy) - mv.R, dx * mv.ux + dy * mv.uy - mv.D);
}

/** Inside the D-shaped annulus outline (hinge plane projection), with a relative margin. */
export function insideMitralOutline(x: number, y: number, mv: MitralValve, margin = 0.98): boolean {
  const dx = x - mv.cx,
    dy = y - mv.cy;
  return (
    dx * dx + dy * dy < mv.R * margin * (mv.R * margin) && dx * mv.ux + dy * mv.uy < mv.D * margin
  );
}

/**
 * Posterior mitral annular calcification (MAC) at the hinge (cm) along the C-shaped posterior
 * mural annulus (`mural = max(0, -qv / R)`) for degenerative-basal cases (`basal >= 0.5`).
 * Zero on anterior curtain, rheumatic/non-calcified valves, and Rodero CT reference hearts.
 * Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralAnnulusMacThickCm(
  calc: number,
  basal: number,
  mural: number,
  uNorm: number,
): number {
  if (basal < 0.5 || calc <= 0 || mural <= 0.18) return 0;
  const t = Math.min(1, (mural - 0.18) / 0.54);
  const arc = t * t * (3 - 2 * t);
  const macScale = Math.min(1, calc / 0.3);
  const nod = 0.72 + 0.28 * Math.cos(3.2 * uNorm + 1.25);
  return 0.13 * macScale * arc * nod;
}

/**
 * MAC spreads over the annular tube beyond its footprint at the leaflet hinge.
 * Use the direction around the cross-section so the boundary has a single
 * radius at each bearing, even at a sharp ridge. Preserve the hinge mechanics.
 */
export function mitralMacShellCm(hinge: number, uNorm: number, radial: number, axial: number): number {
  if (hinge <= 0) return 0;
  const k = 0.18 / Math.max(1e-6, Math.sqrt(radial * radial + axial * axial));
  // Limit radial spread of bulky deposits as the posterior groove fills.
  const shell = Math.min(1.95 * hinge, 0.08 + 0.8 * hinge);
  return shell * calcificRelief(1.45 * uNorm, radial * k, axial * k);
}

/**
 * Local mitral annulus calcification (`extraReflect` 0..0.82): baseline diffuse fibrous share everywhere
 * plus focal posterior C-shaped nodular MAC on degenerative-basal cases. Mirrored in GLSL (`glslGenerated.ts`).
 */
export function mitralAnnulusCalcium(
  calc: number,
  basal: number,
  mural: number,
  uNorm: number,
): number {
  const base = MITRAL_ANNULUS_CALCIUM_SHARE * calc;
  if (basal < 0.5 || calc <= 0 || mural <= 0.18) return base;
  const t = Math.min(1, (mural - 0.18) / 0.54);
  const arc = t * t * (3 - 2 * t);
  const macScale = Math.min(1, calc / 0.3);
  const nod = 0.72 + 0.28 * Math.cos(3.2 * uNorm + 1.25);
  return Math.min(0.85, base + 0.68 * Math.sqrt(macScale) * arc * nod);
}

/** Homogenize the thin MAC shell over the local annular tube, preserving its mineral cross-section.
 * The shell is confined to the posterior mural arc, away from both fibrous trigones. */
export function mitralAnnulusMineralFraction(mural: number, shell: number): number {
  if (shell <= 0) return 0;
  const radius = MITRAL_ANNULUS_RADIUS_CM * (1 - 0.30 * mural * mural);
  const core = radius / (radius + shell);
  return 1 - core * core;
}

/** Signed distance to the fibrous annulus: a tube of radius `tube` around the D curve (saddle and curtain lift included). */
export function mitralAnnulusDistance(
  x: number,
  y: number,
  z: number,
  mv: MitralValve,
  tube: number,
  normal?: { x: number; y: number; z: number; macShellCm?: number },
  macCalc = 0,
  macBasal = 0,
): number {
  const dx = x - mv.cx,
    dy = y - mv.cy;
  const v = dx * mv.ux + dy * mv.uy;
  const u = -dx * mv.uy + dy * mv.ux;
  const R = mv.R,
    D = mv.D;
  const uc = Math.sqrt(R * R - D * D);
  const rho = Math.hypot(u, v) || 1e-6;
  let qu = (u / rho) * R,
    qv = (v / rho) * R;
  const su = Math.max(-uc, Math.min(uc, u));
  if (
    qv > D ||
    (u - su) * (u - su) + (v - D) * (v - D) < (u - qu) * (u - qu) + (v - qv) * (v - qv)
  ) {
    qu = su;
    qv = D;
  }
  const dPlane = Math.hypot(u - qu, v - qv);
  const dzz = z - (mv.cz + hingeHeight(R, D, mv.saddle, mv.lift, qu, qv));
  if (normal) {
    normal.x = (v - qv) * mv.ux - (u - qu) * mv.uy;
    normal.y = (v - qv) * mv.uy + (u - qu) * mv.ux;
    normal.z = dzz;
  }
  // anterolateral & posteromedial fibrous trigones at (±uc, D) thicken the collagenous ring
  const duT = Math.abs(qu) - uc;
  const dvT = qv - D;
  const trig = Math.max(0, 1 - (duT * duT + dvT * dvT) / 0.25);
  // The posterior mural attachment has a narrower fibrous cross-section than
  // the aortomitral curtain. The hinge, saddle height and ring diameter stay fixed.
  const mural = Math.max(0, -qv / R);
  const hinge = mv.reference ? 0 : mitralAnnulusMacThickCm(macCalc, macBasal, mural, qu / R);
  const macAdd = mitralMacShellCm(hinge, qu / R, rho - R, dzz);
  if (normal) normal.macShellCm = macAdd;
  return (
    Math.sqrt(dPlane * dPlane + dzz * dzz) -
    (tube * (1 - 0.30 * mural * mural) + 0.048 * trig * trig + macAdd)
  );
}

/**
 * How far the inflow outline has moved inward at h cm apical of the local hinge (negative h: basal, where the column
 * closes 0.25 cm beyond the hinge). The ventricle's own profile narrows toward the annulus, and the annulus lies behind
 * the long axis; below it the posterior wall runs from the posterior annulus almost parallel to the long axis, and the
 * outline follows a straight line to just inside the profile at its widest level (inflowDepth), then closes.
 */
export function inflowTaper(h: number, mv: MitralValve): number {
  if (h < 0) return h < -0.25 ? 2 * (-h - 0.25) : 0;
  const beyond = h - mv.inflowDepth;
  return mv.inflowSlope * h + (beyond > 0 ? 3 * beyond * beyond : 0);
}

/** Signed distance to the mitral inflow column: the annular outline, narrowing below the hinges (negative inside). */
export function mitralInflowSdf(x: number, y: number, z: number, mv: MitralValve): number {
  return mitralOutlineSdf(x, y, mv) + 0.04 + inflowTaper(z - mitralHingeZ(x, y, mv), mv);
}

/** Open profile of the fibre being fitted, scaled to its length. */
const fibreProf = new Float64Array(6);

/** The taut fan follows an elliptical envelope in annular coordinates (u,v).
 * Intersect each ray from its focus with the far side of the ellipse. The
 * radial travel to that point at mid-belly depth gives the rotation about
 * the hinge. A2 retains its longitudinal swing and the outer fibres turn
 * back toward the shared commissural insertion. The resulting angles go
 * directly to the GPU in the two MVL_*_TAB openRot columns. */
function tetheredRotation(
  mv: MitralValve, L: MitralLeaflet, q: number, du: number, dv: number,
  hinge: number, free: number, clearance: number, mobile: boolean,
): number {
  if (mv.registeredProfile || (mobile && !mv.fanTension)) return free;
  const anterior = L === mv.anterior;
  const fan = Math.abs(q);
  if (!mobile) {
    // A fused valve never reaches the unloaded, fully open profile used
    // by the wall scan. Couple the shoulders to the restricted opening
    // so the AML cannot fold through P3 as the annulus returns.
    // Preserve the central A2/P2 trajectories. Only the flanks of P2
    // and the outer anterior arc are coupled to their fused shoulders.
    // Take up the commissural slack after the centre begins to open.
    const load = smoothstep(0.35, 0.65, mv.open);
    if (anterior) return lerp(free, 0.04 + 0.34 * q * q, load * smoothstep(0.55, 0.80, fan));
    const flank = free + 0.08 * load * smoothstep(0.10, 0.30, fan);
    return lerp(flank, Math.min(free, 0.9), load * smoothstep(0.25, 0.57, fan));
  }
  const width = 1.25 * mv.R, height = 0.744 * mv.R;
  const offset = L.focusV - 0.292 * mv.R;
  const a = (du / width) ** 2 + (dv / height) ** 2;
  const b = offset * dv / (height * height);
  const c = (offset / height) ** 2 - 1;
  const radius = (Math.sqrt(Math.max(0, b * b - a * c)) - b) / a;
  const angle = (anterior ? 0.65 : 0.79) + Math.atan2(hinge - radius, anterior ? 1.32 : 0.91);
  const central = anterior ? 0 : 0.50 * smoothstep(1.42, 1.66, mv.R);
  const belly = lerp(free, angle, lerp(central, 1, smoothstep(0.02, 0.53, fan)));
  const target = lerp(belly, anterior ? 0.66 : 0.80, smoothstep(0.83, 0.98, fan));
  return lerp(free, Math.max(clearance, target), mv.fanTension);
}

/**
 * Turn each open fibre inward at least enough to keep it inside the ventricle with a gap (`fitOpenRotation`): the open
 * profiles are the same angles for every fibre, and without this the posterior leaflet opened through the posterior wall
 * (the wall runs almost parallel to the long axis below the posterior annulus) while its lateral fibres, facing a wall
 * that flares outward, have room to swing. `cavity` is the ventricular cavity's signed distance (negative inside).
 */
export function fitOpenLeaflets(
  mv: MitralValve,
  cavity: (x: number, y: number, z: number) => number,
  mobile: boolean,
): void {
  for (const [L, openness] of [
    [mv.anterior, Math.max(mv.open, mv.samBlend)],
    [mv.posterior, mv.open],
  ] as const) {
    if (openness <= 0) {
      L.openRot.fill(0);
      continue;
    }
    // Chordae take up slack near full excursion. Leave the longer A2
    // free to swing across early filling and release it again on closing.
    // The same fitted fibres drive the sheet, chordal insertions and GPU.
    const restraint = !mobile ? 0 : L === mv.anterior ? 0.23 * mv.open ** 6 :
      0.32 * mv.open ** 4 + 0.35 * mv.axialArc;
    // Release the diastolic blood gap under SAM, allowing 0.1 mm for
    // the angular fit and interpolation. Commissural fibres stay tethered.
    const release = !mv.registeredProfile && L === mv.anterior
      ? (OPEN_WALL_GAP_CM + 0.01) * Math.min(1, mv.samBlend) : 0;
    for (let k = 0; k < MV_BINS; k++) {
      const q = -1 + ((k + 0.5) / MV_BINS) * 2;
      const psi = q * L.halfSpan;
      const dv = Math.cos(psi) * L.axisSign,
        du = Math.sin(psi);
      const hs = L.hinge[k]!;
      const hv = L.focusV + hs * dv,
        hu = hs * du;
      const hx = mv.cx + mv.ux * hv - mv.uy * hu,
        hy = mv.cy + mv.uy * hv + mv.ux * hu;
      const hz = mv.cz + L.hingeZ[k]!;
      // inward (toward the focus) in the heart frame
      const ix = -(mv.ux * dv - mv.uy * du),
        iy = -(mv.uy * dv + mv.ux * du);
      const openScale = openFibreScale(q, L === mv.posterior ? mv.fanTension : 0);
      const tipFraction = L === mv.posterior ? openPosteriorTip(q, mv.fanTension) : 1;
      for (let i = 0; i < 6; i++) fibreProf[i] = openCoordinate(L, i, tipFraction) * openScale;
      // Allow the commissures to spread toward the wall, retaining a
      // thin blood layer at full opening. SAM has its own contact law.
      const spread = 0.23 * mv.fanTension * smoothstep(0.2, 0.60, Math.abs(q));
      const contact = release * samShare(q) + spread;
      const clearance = fitOpenRotation(fibreProf, (a, z) => {
        const extra = (hu - du * a - strainPivot(mv)) * transverseStrain(mv, hz - mv.cz + z);
        return cavity(hx + ix * a - mv.uy * extra, hy + iy * a + mv.ux * extra, hz + z) - contact;
      });
      const free = clearance + restraint * (1 - q * q) * (1 + 0.23 * q);
      L.openRot[k] = tetheredRotation(mv, L, q, du, dv, hs, free, clearance, mobile);
    }
    // neighbouring fibres of one sheet cannot turn independently: smooth across the fan
    const tmp = Float64Array.from(L.openRot);
    for (let k = 0; k < MV_BINS; k++)
      L.openRot[k] = Math.max(
        tmp[k]!,
        0.5 * ((tmp[Math.max(0, k - 1)]! + tmp[Math.min(MV_BINS - 1, k + 1)]!) / 2) + 0.5 * tmp[k]!,
      );
  }
}
