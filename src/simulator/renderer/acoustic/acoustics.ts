import { MITRAL_ANNULUS_CALCIUM_SHARE, MITRAL_ANNULUS_RADIUS_CM } from '@/simulator/anatomy/mitralValve';
import { MYO_HELIX_ENDO_DEG, MYO_HELIX_EPI_DEG } from '@/simulator/anatomy/myoFrame';
import { IAS_FOSSA_EDGE_FROM, IAS_FOSSA_EDGE_TO } from '@/simulator/anatomy/laGeometry';
import { Structure, Tissue, TISSUE_IMPEDANCE_MRAYL, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { acousticCos, acousticSin } from '@/core/acousticTrig';
import { valueNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { ScenePhysics } from '../types';

/**
 * Acoustic constants shared by the CPU tracer and its WebGL2 port (acoustic image formation, decision 52).
 * GLSL receives them as #defines from `acousticDefinesGlsl`, so both backends read the same numbers.
 */

/** Scatterer lattice frequency (cells per cm): 0.4 mm, finer than the PSF, so the speckle cell comes from the PSF. */
export const SCATTER_FREQ = 25;
/** Second lattice term runs at a slightly different scale so the 128-cell lattices never repeat visibly. */
export const SCATTER_FREQ_RATIO = 1.137;
/**
 * (n₁ + n₂ − 1)·PHASOR_NORM has variance ½ when n is 3D smoothstep value noise on uniform bytes:
 * Var(n) = Var(U)·(1 − 2·E[u(1−u)])³ = 0.08399·0.74286³ = 0.034430, so PHASOR_NORM = √(½ / (2·0.034430)).
 * Real and imaginary parts together give E|z|² = 1.
 */
export const PHASOR_NORM = Math.sqrt(0.5 / (2 * 0.03443));
/**
 * The fibre component of myocardial scattering follows beam·fibre alignment. The mid-wall
 * helix runs ~circumferentially around the LV long axis, so backscatter is strongest with the beam
 * across the fibres and drops to the floor (≈ −16 dB) when the beam runs along them — the PSAX
 * lateral-wall dropout. The compact wall's projected area is a separate factor in B-mode.
 */
export const MYO_ANISO_FLOOR = 0.15;
// Pressure is the square root of diffuse power. The floor remains the calibrated
// pressure floor. The angular exponent is an effective fit, not a tissue measurement.
export const MYO_POWER_Q = 1.65;
export function myoFibreGain(beamDotFibre: number): number {
  const p0 = MYO_ANISO_FLOOR * MYO_ANISO_FLOOR;
  const across = Math.max(0, 1 - beamDotFibre * beamDotFibre);
  return Math.sqrt(p0 + (1 - p0) * Math.pow(across, MYO_POWER_Q));
}
// Unresolved fibre orientations at the RV-facing septal surface contribute diffuse
// backscatter even when the apical beam runs along the dominant LV helix.
export const RV_SEPTAL_DIFFUSE_SHARE = 0.96;
export const RV_SEPTAL_DIFFUSE_DEPTH = 0.9;
// Unresolved crossings of trabecular and compact fibres in the RV free wall.
// Their diffuse power adds to that of the dominant fibre at oblique incidence.
export const RV_CROSS_FIBRE_POWER = 1.0;
export function rvSeptalDiffuseGain(fibreGain: number, transmural: number): number {
  const t = Math.min(1, Math.max(0, (transmural - 0.5) / (RV_SEPTAL_DIFFUSE_DEPTH - 0.5)));
  return fibreGain + (RIGHT_WALL_DIFFUSE - fibreGain) * RV_SEPTAL_DIFFUSE_SHARE * t * t * (3 - 2 * t);
}
/** Below this radius from the long axis the circumferential direction is undefined: no fibre response. */
export const MYO_ANISO_RADIAL_EPS = 1e-3;

/**
 * Fibre helix of the LV wall (decision 144): the helix angle from the circumferential direction runs from
 * MYO_HELIX_ENDO_DEG at the endocardium to MYO_HELIX_EPI_DEG at the epicardium (Streeter's ≈ +60° → −60°), so the
 * subendocardial and subepicardial layers are longitudinal and the mid-wall circumferential. Seen from the apex, the
 * beam runs along the fibres of the two edges and across those of the middle, which is why a clinical apical wall is
 * brightest in its middle (CAMUS Good: the endocardial fifth at 0.80–0.84 of the mid-wall grey) where one
 * circumferential direction for the whole wall gave a flat band.
 */
export { MYO_HELIX_ENDO_DEG, MYO_HELIX_EPI_DEG };
/**
 * Angular gain of an LV wall sample: `dphi` is the beam's component along the circumferential direction at the
 * sample (signed), `dz` its component along the long axis and `u` the depth across the wall (0 endocardium,
 * 1 epicardium). Beam across the local fibre → 1; beam along it → the floor.
 */
export function myoHelixGain(dphi: number, dz: number, u: number): number {
  const alpha =
    ((MYO_HELIX_ENDO_DEG + (MYO_HELIX_EPI_DEG - MYO_HELIX_ENDO_DEG) * u) * Math.PI) / 180;
  const c = Math.cos(alpha) * dphi + Math.sin(alpha) * dz;
  return myoFibreGain(c);
}
/**
 * Circumferential-grazing laminar myocardial sheetlet dropout (PSAX 3 & 9 o'clock, subcostal tangential walls):
 * pure 1D Streeter helix (+60° endo -> 0° mid -> -60° epi) gives a 5.25x U-shaped bright-rim/black-core trough
 * when the beam runs tangentially around the LV ring (|dphi| -> 1, dz -> 0). Transmural sheetlet dispersion and
 * tangential wall grazing soften the entire wall uniformly (`dphi⁴` gate leaves PLAX, PSAX 12/6, and apical views
 * where |dphi| -> 0 untouched).
 */
export const MYO_CIRC_GRAZE_BLEND = 0.78;
export const MYO_CIRC_GRAZE_TARGET = 0.36;
export function lvCircumferentialDropout(gMyo: number, dphi: number): number {
  if (!(gMyo >= 0)) return 0;
  const a = Math.abs(dphi);
  if (!(a >= 0)) return gMyo;
  const c = a < 1 ? a : 1;
  const d2 = c * c;
  const blend = MYO_CIRC_GRAZE_BLEND * d2 * d2;
  return gMyo + (MYO_CIRC_GRAZE_TARGET - gMyo) * blend;
}
/**
 * Angular gain of a papillary muscle (decision 265): its fibres run along the muscle, from the ventricular wall to the
 * chordae, roughly along the long axis (heart-frame z), so `dz` (the beam's component along it) sets the response —
 * across the fibres in the short axes, along them from the apex. Until then the muscles took the surface-normal
 * response of tissue without a known fibre direction.
 */
export function papillaryFibreGain(dz: number): number {
  return MYO_ANISO_FLOOR + (1 - MYO_ANISO_FLOOR) * (1 - dz * dz);
}
/** Backscatter heterogeneity: spatial frequency (cycles/cm) and peak-to-peak depth (dB) per tissue. */
export const HETERO_FREQ = 1.6;
export const HETERO_DB_MYO = 6;
/** Compact LV myocardium laminar fiber-sheet heterogeneity (GPU-calibrated vs. 1,200 CAMUS frames). */
export const HETERO_DB_LV_MYO = 8.4;
export const HETERO_DB_LIVER = 6.5;
export const HETERO_DB_MUSCLE = 4;
/** Lobular adipose heterogeneity (dB) on subcutaneous, epicardial, pericardial, and mediastinal fat. */
export const HETERO_DB_FAT = 7.2;
/**
 * Thoracic laminar fascial-septa octave (horizontal chest-wall & mediastinal connective-tissue planes, cycles/cm & dB):
 * elongates septa laterally (0.45×) and compresses across depth (2.1×) on diffuse sigma only (zero specular shift).
 */
export const FASCIA_LAT_SCALE = 0.45;
export const FASCIA_DEPTH_SCALE = 2.1;
export const FAT_FASCIA_FREQ = 2.6;
export const FAT_FASCIA_DB = 5.4;
export const MUSCLE_FASCIA_DB = 4.4;
export const FAT_FASCIA_OFFSET: readonly [number, number, number] = [17.3, 31.7, 8.9];
/** Fine-scale lobular heterogeneity octave for homogeneous salt-and-pepper hepatic parenchyma (cycles/cm, peak-to-peak dB). */
export const LIVER_FINE_FREQ = 4.5;
export const LIVER_FINE_DB = 6;
// Independent short-scale lobular scatter, anchored to hepatic material during breathing.
export const LIVER_LOBULAR_FREQ = 7.2;
export const LIVER_LOBULAR_DB = 11;
// Lobular grains are finer and weaker than muscle bundles. The periportal
// connective sheath scatters strongly even where its curved faces graze the beam.
export const LIVER_GRAIN_SCALE = 0.78;
export const PORTAL_CUFF_DIFFUSE = 2.4;
export const LIVER_FINE_OFFSET: readonly [number, number, number] = [19.3, 7.1, 13.7];
/**
 * Fine-scale laminar second octave for compact LV myocardium (zero-mean, sheet-warped coordinates, cycles/cm & dB):
 * raises myocardial granular contrast (myo_std / Nakagami) toward 1,200 real CAMUS frames without shifting median
 * brightness, and tapers to 0 under hypertrophic/infiltrative disarray (`lvMyoFineDb`) so HOCM never double-stacks.
 */
export const MYO_FINE_FREQ = 4.2;
export const MYO_FINE_DB = 3.6;
export const MYO_FINE_OFFSET: readonly [number, number, number] = [11.7, 23.1, 5.9];
/**
 * Macro-scale myocardial fascicle domain heterogeneity (zero-mean, sheet-warped coordinates, cycles/cm & dB):
 * introduces authentic 1.5 cm regional echo patchiness (raising myocardial std and low-frequency PSD toward 1,200 real
 * CAMUS scans without altering cavity blood), tapering smoothly to 0 under myofiber disarray so HOCM never stacks.
 */
export const MYO_MACRO_FREQ = 0.65;
export const MYO_MACRO_DB = 5.6;
export const MYO_MACRO_OFFSET: readonly [number, number, number] = [29.7, 13.3, 41.9];
/**
 * Subendocardial trabeculae carneae micro-roughness (strictly inside compact LV myocardium `0 <= transmural < 0.30`,
 * zero-mean, isotropic material coordinates): breaks up razor-smooth synthetic endocardial lines with organic ~3 mm
 * trabecular ridge/crypt alternation while leaving anatomical Structure boundaries 100% bit-identical.
 */
export const MYO_TRABEC_DEPTH = 0.3;
export const MYO_TRABEC_FREQ = 3.2;
export const MYO_TRABEC_DB = 6.0;
export const MYO_TRABEC_OFFSET: readonly [number, number, number] = [37.1, 14.9, 28.3];
/** Laminar coherent fiber-bundle glint multiplier on compact LV myocardium (tapering under HOCM disarray). */
export const MYO_GRAIN_SCALE = 1.32;
export const MYO_GRAIN_DISARRAY_SCALE = 1.05;
/**
 * Fallback for legacy samples without a material frame: elongates heterogeneity and coherent grains along the local
 * wall tangent (0.55×) and compresses them transmurally across the wall normal (1.55×) for fibrous striations.
 */
export const MYO_SHEET_TANG_SCALE = 0.55;
export const MYO_SHEET_NORM_SCALE = 1.55;
// Wave 23. The isotropic lattice sets the shortest (normal) scale. A separable
// 5 × 3 low-pass kernel broadens it in the two material tangents. Distances
// are in cm, weights are relative pressures. r118 measures the actual 1/e widths.
// Effective reference half-width across the imaging plane, between the
// 2 mm lens waist and the broader near/far field. Only for material noise.
export const MYO_CARRIER_HALF_CM = 0.3;
export const MYO_CELL_CM = 0.084;
export const MYO_TAP_STEP = 0.96;
export const MYO_FIBRE_INNER = 0.84;
export const MYO_FIBRE_OUTER = 0.48;
export const MYO_SHEET_SIDE = 0.38;
export const MYO_KERNEL_NORM = 0.39;
export const MYO_DISORDER_FREQ = 9;
// Disorganised bundles cluster in ~3 mm domains, above the fine grain scale.
export const SEPTAL_DISARRAY_FREQ = 3.4;
export const SEPTAL_GLINT_PER_DB = 0.18;

/** Blend laminae with independent short-range scatter in the trabecular
 * zone and in disarray. Normalise variance before the existing IB calibration. */
export function myoPatch(laminar: number, granular: number, u: number, wallIb: number, scar: number): number {
  const disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, wallIb);
  const trab = 1 - smoothstep(0, MYO_TRABEC_DEPTH, u);
  const fine = 0.66 * trab + (1 - 0.66 * trab) * 0.84 * disorder;
  const organised = Math.sqrt(1 - fine * fine);
  const strength = (1.25 - 0.50 * disorder - 0.35 * scar) * (1 - 0.18 * smoothstep(0.8, 1, u));
  return 0.5 + strength * (organised * laminar + fine * (granular - 0.5));
}

/** Unresolved sheet interfaces add independent diffuse power. Their projected
 * area falls at grazing incidence. Compact collagen retains a larger, broader
 * response than the disordered hypertrophic wall. */
export function myoSheetGain(g: number, cosine: number, wallIb: number, scar: number, lvDepth: number): number {
  const disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, wallIb);
  const mu2 = Math.min(1, cosine * cosine);
  const sheet = (0.16 + 0.23 * mu2) * (1 - disorder);
  const fibrosis = Math.max(0, Math.min(1, scar)) * (0.22 + 0.94 * mu2);
  // Partial muscle occupancy at the rough LV blood interface. The thinner
  // free wall of the RV already models its individual trabeculae explicitly.
  const fill = lvDepth < 0 ? 1 : 0.67 + 0.33 * smoothstep(0, 0.17, lvDepth);
  return fill * Math.sqrt(g * g * (1 + sheet) + fibrosis);
}

/** Visible sheet area over the compounded beams. The two opposing fibre
 * populations in the septum keep a larger diffuse share at longitudinal
 * incidence. The dense circumferential mid-wall still returns a longitudinal
 * echo even where the endocardial and epicardial interfaces drop out.
 * The argument is mean squared beam-normal cosine, including steered looks. */
export function lvProjectionGain(incidence: number, longAxisCos: number, septal: number, u: number): number {
  const grazing = 1 - smoothstep(0.02, 0.64, incidence);
  const longitudinal = smoothstep(0.6, 0.95, Math.abs(longAxisCos));
  const compact = smoothstep(0, 0.32, u) * (1 - smoothstep(0.68, 1, u));
  // A transverse beam resolves the narrow crest before the sheet fills
  // its footprint. A longitudinal beam integrates the bundle along its length.
  const edge = (1.0 - longitudinal) * (1.0 - smoothstep(0.0, 0.17, u));
  return (1.0 - 0.40 * edge) * (1 - grazing * (0.14 + longitudinal * (0.26 - 0.40 * septal)) +
    (0.26 + 0.14 * septal) * longitudinal * compact);
}

/** Additional loss across grazing sheets. The lateral path grows from apex
 * to base (material z is zero at the apex). Unresolved facets locally lose
 * both diffuse and specular pressure, with the same fascicle patch in every
 * look. A normal beam sees the full interface, even inside a low patch. */
export function lvLocalTransmission(
  incidence: number, longAxisCos: number, u: number, lateral: number, fromApex: number, patch: number,
  relativeThickness: number,
): number {
  const grazing = 1 - smoothstep(0.04, 0.61, incidence);
  const axial = smoothstep(0.65, 0.94, Math.abs(longAxisCos));
  // A thicker compact wall lengthens the grazing path away from the apex.
  // Use the diastolic wall/radius ratio so this weight stays fixed over a beat.
  const compact = smoothstep(0.24, 0.33, relativeThickness);
  const spread = 0.18 - (-0.12 + 0.45 * compact) * smoothstep(0.23, 0.46, fromApex);
  const inner = 1 - smoothstep(0.04, 0.42, u);
  const endo = inner * (1 - smoothstep(0.25, 0.59, patch));
  // Trabecular facets retain a return at grazing incidence near the apex
  // and occupy a larger share of the inner layer in a thin, dilated LV.
  const trab = inner * (1 - compact * smoothstep(0.4, 0.6, fromApex));
  return (1 + spread * lateral * axial * grazing) * (1 - 0.22 * grazing * endo) *
    (1 + (0.42 + 2.35 * (1 - compact)) * trab * axial * grazing);
}

/** Weak, discontinuous microfacets in the first endocardial layer. Use the
 * existing material texture so bright points move with the trabeculae. */
export function endocardialFacetGain(grain: number): number {
  return 0.08 + 0.84 * smoothstep(0.5, 0.85, grain);
}

/** Modulate sparse bundle returns without reseeding or changing their locations. */
export function myoBundleGain(patch: number, wallIb: number): number {
  const disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, wallIb);
  return (0.89 + 0.32 * Math.max(-0.5, Math.min(0.5, patch - 0.5))) * (1 - 0.42 * disorder);
}

/** Fibrosis raises the return of the existing thin akinetic wall. A smooth
 * subendocardial maximum keeps it distinct from the epicardial reflection. */
export function myoScarGain(scarDb: number, scar: number, u: number): number {
  const layer = smoothstep(0, 0.3, u) * (1 - smoothstep(0.45, 0.9, u));
  return Math.pow(10, scarDb * scar * (1 + 0.45 * layer) / 20);
}
/**
 * Excess myocardial backscatter thresholds (1.5 → 3.0 dB linear amplitude) over which hypertrophic/infiltrative
 * myocardium transitions smoothly from uniform elevation to patchy ground-glass myofiber disarray with mid-wall emphasis.
 */
export const MYO_DISARRAY_IB_MIN = Math.pow(10, 1.5 / 20);
export const MYO_DISARRAY_IB_FULL = Math.pow(10, 3.0 / 20);
export function myoDisarrayGain(myoIb: number, heteroNoise: number, transmural: number): number {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return myoIb;
  const r = Math.min(
    1,
    (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN),
  );
  const blend = r * r * (3 - 2 * r);
  const u = Math.max(0, Math.min(1, (heteroNoise - 0.25) / 0.6));
  const mod = 0.55 + 0.9 * u * u * (3 - 2 * u);
  const mid = transmural >= 0 ? Math.max(0, 1 - 4 * (transmural - 0.5) * (transmural - 0.5)) : 0.5;
  const tw = 0.78 + 0.52 * mid;
  const patchy = 1 + (myoIb - 1) * mod * tw;
  return myoIb + (patchy - myoIb) * blend;
}
/**
 * Regional LV myocardial backscatter scaling in asymmetric septal hypertrophy (IVS/PW > 1.3):
 * preserves full myofibrillar disarray backscatter on the hypertrophied septum (`isSeptum > 0.5`)
 * and exact identity on all symmetric/non-HCM hearts (`myoIb <= 1` or `ivsd/lvpwd <= 1.3`), while
 * moderating non-hypertrophied free walls (`LvWallInferior`, `LvWallLateral`, `LvWallAnterior`,
 * `LvApex`, `PapillaryMuscle`) so the normal-thickness posterior wall never outshines the
 * hypertrophied septum in asymmetric HOCM. Mirrored 1:1 in GLSL (`glslGenerated.ts`).
 */
export function lvWallDisarrayIb(
  myoIb: number,
  ivsdCm: number,
  lvpwdCm: number,
  isSeptum: number,
): number {
  if (!(myoIb > 1) || !(lvpwdCm > 0)) return myoIb;
  const ratio = ivsdCm / lvpwdCm;
  if (ratio <= 1.3) return myoIb;
  const asym = Math.min(1, (ratio - 1.3) / 0.4);
  const s = asym * asym * (3 - 2 * asym);
  if (isSeptum > 0.5) return myoIb * (1 + 0.2 * s);
  return 1 + (myoIb - 1) * (1 - 0.42 * s);
}
/** The regional IB exceeds baseline only in asymmetric septal hypertrophy.
 * Modulate the mid-wall independently of the normal sheet texture. Bright
 * domains also carry stronger coherent grains, without changing either face. */
export function septalDisarrayDb(myoIb: number, wallIb: number, u: number, domain: number): number {
  if (myoIb <= MYO_DISARRAY_IB_MIN || wallIb <= myoIb) return 0;
  const asymmetry = smoothstep(0, 0.2, wallIb / myoIb - 1);
  const disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, myoIb);
  const layer = smoothstep(0.1, 0.38, u) * (1 - smoothstep(0.62, 0.9, u));
  return asymmetry * disorder * layer * 23 * (domain - 0.52);
}
/**
 * LV compact myocardial heterogeneity (dB): full laminar fiber-sheet grain (`HETERO_DB_LV_MYO = 8.4 dB`) on normal
 * and concentric-LVH hearts, smoothly tapering back to `HETERO_DB_MYO` (`6 dB`) as hypertrophic/infiltrative
 * myofiber disarray (`myoDisarrayGain`, which reads the same material noise patch) blends in so both never stack in phase.
 */
export function lvMyoHeteroDb(myoIb: number): number {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return HETERO_DB_LV_MYO;
  const r = Math.min(
    1,
    (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN),
  );
  const blend = r * r * (3 - 2 * r);
  return HETERO_DB_LV_MYO + (HETERO_DB_MYO - HETERO_DB_LV_MYO) * blend;
}
/** Fine laminar second-octave amplitude (dB) on compact LV myocardium, tapering cleanly to 0 under myofiber disarray. */
export function lvMyoFineDb(myoIb: number): number {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_FINE_DB;
  const r = Math.min(
    1,
    (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN),
  );
  const blend = r * r * (3 - 2 * r);
  return MYO_FINE_DB * (1 - blend);
}
/** Macro-scale fascicle bundle heterogeneity (dB) on compact LV myocardium, tapering to 0 under myofiber disarray. */
export function lvMyoMacroDb(myoIb: number): number {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_MACRO_DB;
  const r = Math.min(
    1,
    (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN),
  );
  const blend = r * r * (3 - 2 * r);
  return MYO_MACRO_DB * (1 - blend);
}
/** Subendocardial trabecular micro-roughness (dB) inside `0 <= transmural < MYO_TRABEC_DEPTH`, C¹-zero into mid-wall. */
export function lvEndoTrabecularDb(transmural: number, myoIb: number): number {
  if (!(transmural >= 0 && transmural < MYO_TRABEC_DEPTH)) return 0;
  const t = 1 - transmural / MYO_TRABEC_DEPTH;
  const w = t * t * (3 - 2 * t);
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_TRABEC_DB * w;
  const r = Math.min(
    1,
    (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN),
  );
  const blend = r * r * (3 - 2 * r);
  return MYO_TRABEC_DB * w * (1 - 0.6 * blend);
}
/** Coherent sheet-aligned myocardial grain multiplier on compact LV myocardium (tapering gently under disarray). */
export function lvMyoGrainScale(myoIb: number): number {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_GRAIN_SCALE;
  const r = Math.min(
    1,
    (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN),
  );
  const blend = r * r * (3 - 2 * r);
  return MYO_GRAIN_SCALE + (MYO_GRAIN_DISARRAY_SCALE - MYO_GRAIN_SCALE) * blend;
}
/** Display-model range and centre for the material contrast of thin fibrous tissues in cardiac B-mode. */
export const HETERO_DB_CARDIAC_FIBROUS = 12;
export const FIBROUS_CENTRE_DB = -2;
// The RV also scatters across the myocardial fibre helix.
export const RIGHT_WALL_DIFFUSE = 1.5;
export const RIGHT_WALL_OBLIQUE = 1.05;

// RMS surface heights (cm) and unresolved diffuse pressures relative to myocardium.
// These are effective simulation parameters, not histological measurements. The
// thin septal layer has a smaller isotropic component than a free muscular wall.
export const ATRIAL_RMS_CM = 0.0016;
export const IAS_RMS_CM = 0.0008;
export const PERI_RMS_CM = 0.001;
export const PERI_LAMINAR_GAIN = 1.34;
export const DIAPHRAGM_LAMINAR_GAIN = 0.78;
export const RA_DIFFUSE_RMS = 2.25;
export const LA_DIFFUSE_RMS = 1.38;
export const ATRIAL_DIFFUSE_FLOOR = 0.92;
export const IAS_DIFFUSE_FLOOR = 0.44;
export const IAS_LAMINAR_GAIN = 3.65;
export const IAS_LOBE_WIDTH = 0.3;

/** Grazing pressure transfer of the thin interatrial membrane. Use the same
 * moving elliptical taper as classifyAtria. Incidence is mean |n·b|², so
 * a parallel beam (|n·b| ≤ 0.25) loses both diffuse and coherent return. */
export function fossaEchoGain(dy: number, dz: number, incidence: number): number {
  const y = dy / 0.6, z = dz / 0.7;
  const membrane = 1 - smoothstep(IAS_FOSSA_EDGE_FROM, IAS_FOSSA_EDGE_TO, Math.sqrt(y * y + z * z));
  return 1 - 0.775 * membrane * (1 - smoothstep(0.04, 0.15, incidence));
}

/** The coherent reflection of the sac already has a narrow two-way lobe.
 * The distributed collagen return loses projected area more gradually. */
export function pericardialProjectionGain(incidence: number): number {
  return 0.62 + 0.38 * smoothstep(0.15, 0.94, incidence);
}

/** Independent diffuse powers of background and aligned fibres. */
export function laminarDiffuseGain(incidence: number, residual: number, aligned: number): number {
  const sheet = aligned * Math.max(0, Math.min(1, incidence));
  return Math.sqrt(residual * residual + sheet * sheet);
}

/** Pressure from independent isotropic and projected laminar backscatter.
 * Incidence is mean |n·b|² over the steered looks. Add powers before taking RMS. */
export function atrialDiffuseGain(structure: number, incidence: number): number {
  const mu2 = Math.max(0, Math.min(1, incidence));
  if (structure === Structure.InteratrialSeptum) {
    // Thin fibrous lamina: project both transmit and receive. The finite
    // angular width bounds the lobe at normal incidence.
    const projected = mu2 / (IAS_LOBE_WIDTH + (1 - IAS_LOBE_WIDTH) * mu2);
    return laminarDiffuseGain(projected, IAS_DIFFUSE_FLOOR, IAS_LAMINAR_GAIN);
  }
  const floor2 = ATRIAL_DIFFUSE_FLOOR * ATRIAL_DIFFUSE_FLOOR;
  // The lobulated appendage lacks the broad aligned sheet of the free wall.
  // Use the myocardial reference RMS there; preserve the same angular falloff.
  const gain = structure === Structure.LaAppendage ? 1 : structure === Structure.RaWall ? RA_DIFFUSE_RMS : LA_DIFFUSE_RMS;
  return gain * Math.sqrt(floor2 + (1 - floor2) * mu2);
}

/** A zero return selects the conventional interface law for all other tissues. */
export function wallRoughnessCm(tissue: number, structure: number): number {
  if (tissue === Tissue.Pericardium || structure === Structure.Diaphragm) return PERI_RMS_CM;
  if (tissue === Tissue.VesselWall && structure === Structure.DescendingAorta) return ATRIAL_RMS_CM;
  if (tissue !== Tissue.Myocardium) return 0;
  if (structure === Structure.InteratrialSeptum) return IAS_RMS_CM;
  if (structure === Structure.RaWall || structure === Structure.LaWall) return ATRIAL_RMS_CM;
  return 0;
}

// Smooth leaflets lose more of their distributed return at grazing incidence.
export const LEAFLET_DIFFUSE_FLOOR = 0.48;
// Layered fibrous pericardial sac & hemidiaphragm lose diffuse backscatter when grazed parallel to the beam
// (apical lateral walls, PSAX 3/9 o'clock, subcostal oblique sac) while keeping perpendicular posterior pericardium crisp.
export const PERI_DIFFUSE_FLOOR = 0.3;
// Regional pericardial reflection attenuation on dry hearts under longitudinal/apical insonation:
// transverse views (PLAX/PSAX, |dhz| <= 0.60) stay exact 1.0 so posterior pericardium & LA-wall CVIB
// are bit-identical, while longitudinal apical beams (|dhz| >= 0.85) smoothly soften the thin apical
// epicardial fusion cap (`mz in [0.62*L, 0.86*L]`) and deep retro-atrial roof (`mz in [-2.4, -3.4]`,
// leaving shadowed lateral/inferior LA walls at `mz >= -2.4` intact).
// Smoothly restores to 1.0 whenever a pericardial effusion is present (`effusionCm > 0.15`). Mirrored in GLSL.
export const PERI_APEX_GAIN = 0.28;
export const PERI_ATRIAL_GAIN = 0.31;
export function pericardiumRegionalGain(
  mz: number,
  lengthNowCm: number,
  effusionCm: number,
  longAxisCos: number,
): number {
  const a = Math.abs(longAxisCos);
  if (!(a > 0.6)) return 1;
  const uBeam = Math.min(1, (a - 0.6) / 0.25);
  const beamW = uBeam * uBeam * (3 - 2 * uBeam);
  const L = Math.max(4, lengthNowCm);
  const uApex = Math.max(0, Math.min(1, (mz - 0.62 * L) / (0.24 * L)));
  const sApex = uApex * uApex * (3 - 2 * uApex);
  const uAtr = Math.max(0, Math.min(1, (-2.4 - mz) / 1.0));
  const sAtr = uAtr * uAtr * (3 - 2 * uAtr);
  const dry = (1 - (1 - PERI_APEX_GAIN) * sApex) * (1 - (1 - PERI_ATRIAL_GAIN) * sAtr);
  const uEff = Math.max(0, Math.min(1, (effusionCm - 0.15) / 0.35));
  const effKeep = uEff * uEff * (3 - 2 * uEff);
  const target = dry + (1 - dry) * effKeep;
  return 1 + (target - 1) * beamW;
}
// Extracardiac great-vessel walls (aortic arch, ascending aorta, pulmonary artery/RPA, SVC) and thin
// supra-aortic arch branches have softer adventitial specular/diffuse return than the fibrous aortic root,
// avoiding vector-CAD bullseye rings in suprasternal arch and SVC glare behind the RA in subcostal-4C.
export const GREAT_VESSEL_DIFFUSE_SCALE = 0.78;
export const GREAT_VESSEL_SPECULAR_SCALE = 0.4;
// Both sides of the interpolated caval interface represent one reflector.
export const IVC_SPECULAR_SCALE = 1.05;
export const ARCH_BRANCH_DIFFUSE_SCALE = 0.6;
export const ARCH_BRANCH_SPECULAR_SCALE = 0.22;
// Parallel-to-beam lateral walls of the aortic arch, ascending aorta, and supra-aortic trunks soften
// naturally via angle-dependent backscatter while perpendicular arch roof/floor walls remain crisp.
export const GREAT_VESSEL_GRAZING_FLOOR = 0.64;
/** The descending limb belongs to the thorax. Preserve the broadside wall,
 * progressively losing its laminar return parallel to the beam. The thinner
 * pulmonary wall retains less diffuse contrast even at normal incidence. */
export function arterialWallGain(incidence: number, pulmonary: number): number {
  const t = smoothstep(0, 0.7, incidence);
  return pulmonary > 0.5 ? 0.49 + 0.37 * t : 0.32 + 0.68 * t;
}
// Superior mediastinum fibrofatty tissue around the aortic arch lacks flat pectoral fascia striping.
export const SUP_MEDIAST_FASCIA_SCALE = 0.45;
// The thin sternocostal junction partly fills the elevational slice.
// Use the mixed path loss across cartilage and the surrounding muscle.
export const STERNOCOSTAL_ATTEN_DB = 1.2;
export const CRURAL_DIFFUSE_DB = 11.5;

/** One-way loss in dB/cm/MHz before mineral shadowing. Mirrored by GPU passes A and L. */
export function pathAttenuationDb(tissue: Tissue, structure: Structure, inHeart: boolean, windowAttenuation: number): number {
  if (structure === Structure.Sternum && tissue === Tissue.Cartilage) return STERNOCOSTAL_ATTEN_DB;
  const extra = !inHeart && (tissue === Tissue.Fat || tissue === Tissue.Muscle)
    ? CHEST_WALL_ATTEN_DB * windowAttenuation : 0;
  return TISSUE_PROPS[tissue]!.attenuation + extra;
}

/** The thin venous media beyond the atrial roof loses its myocardial
 * sleeve. Fade the wall echo with distance above the valve plane. */
export function venousSleeveGain(mz: number): number {
  return 1 - 0.82 * smoothstep(2.65, 4.2, -mz);
}
// Extracardiac fibromuscular hemidiaphragm (tendon + striated muscle against liver/fat) has softer backscatter and
// specular reflection than the dense cardiac fibrous annulus or lung pleura, preventing bright left-flank PSAX sticks.
export const DIAPHRAGM_DIFFUSE_SCALE = 0.62;
export const DIAPHRAGM_SPECULAR = 0.38;
// Chordae tendineae are longitudinally aligned collagen cylinders: strong backscatter perpendicular to the beam (PLAX)
// and moderated backscatter when grazed axially in apical views (preventing bright mid-cavity dot artifacts).
export const CHORD_DIFFUSE_FLOOR = 0.42;
// Open aortic cusps lie nearly parallel to the apical beam (A3C/A5C systole) where coherent
// specular reflection vanishes; their fibrous bellies retain diffuse return at grazing incidence.
export const AV_GRAZING_DIFFUSE_BOOST = 2.0;
// Open mitral leaflets form an axial funnel in PSAX-MV (diastole) where the beam grazes the anterior
// belly nearly tangentially; closed steeply billowing prolapsing (MVP), SAM, and curved basal posterior
// segments also turn oblique to the beam and retain fibrous grazing diffuse return (central plane only).
export const MV_GRAZING_DIFFUSE_BOOST = 1.95;
export const MV_CLOSED_GRAZING_FLOOR = 0.55;
// Smooth diffuse attenuation applied to the thinner open non-calcified posterior mitral leaflet so
// normal PSAX-MV highlights the anterior leaflet crescent over the delicate posterior arc without
// affecting closed MVP prolapse or calcified rheumatic MS.
export const MV_POST_OPEN_ATTEN = 0.04;
// Closed aortic coaptation lunules retain grazing diffuse visibility (`g²`) so the two 30°-oblique arms of
// the Mercedes-Benz Y match the horizontal arm in PSAX-AV end-diastole without brightening PLAX (|n·d| ≈ 0.95) or systole.
export const AV_CLOSED_GRAZING_FLOOR = 0.34;
// Delicate tricuspid and pulmonary leaflets retain grazing diffuse backscatter after removing septal warp inflation.
export const TV_GRAZING_DIFFUSE_BOOST = 2.45;
export const PV_GRAZING_DIFFUSE_BOOST = 2.05;
/** Coherent (specular) echo at the interface sample: two-regime Kirchhoff/Beckmann law × partition-of-unity tent. */
export const SPECULAR_GAIN = 1.0;
/** Lower bound of |n·d| in the interface window, so grazing interfaces still occupy one sample. */
export const SPECULAR_WINDOW_MIN = 0.15;
/**
 * Partition-of-unity tent normalization: replaces the discontinuous 2-sample boxcar (|sdf| < w, which jumped 2:1
 * in coherent sum between sample-centred and half-sample-centred interfaces, drawing +6 dB Moiré steps along gently
 * curved walls) with `1 − |sdf|/w` while preserving exact post-PSF normal-incidence interface brightness.
 */
export const SPECULAR_TENT_NORM = 1.62;
/** Share of the wavelength-scale Beckmann quasi-specular diffuse skirt (|n·d|^1.5) vs coherent mirror lobe (|n·d|^4). */
export const SPECULAR_SKIRT_SHARE = 0.22;
/**
 * Short-range axial micro-reverberation (layer ringdown / comet-tail) behind hyper-reflective interfaces
 * (pericardium, dense valvular calcium, fibrous root): threshold on central specular amplitude, gains, and decay.
 */
export const SPEC_TAIL_THRESHOLD = 0.36;
export const SPEC_TAIL_GAIN = 0.16;
export const CALC_TAIL_GAIN = 0.26;
export const SPEC_TAIL_DECAY_CM = 0.085;

/**
 * Two-regime Kirchhoff/Beckmann interface echo at signed distance magnitude `absSdf` (cm), incidence cosine `nd`
 * (|n·d| ∈ [0, 1]) and radial step `dr` (cm):
 *  - partition-of-unity linear tent `1 − absSdf / w` eliminates sub-sample 2:1 Moiré banding on curved borders;
 *  - coherent mirror lobe (|n·d|⁴) gives crisp normal-incidence highlights (pericardium, anterior/posterior aorta);
 *  - quasi-specular Beckmann skirt (|n·d|^1.5) preserves continuous organic endocardial/leaflet borders at 35°–75°
 *    incidence while vanishing at 90° (`nd = 0`) so true parallel-wall lateral dropout stays intact.
 */
export function interfaceEcho(absSdf: number, nd: number, dr: number): number {
  const c = Math.max(0, Math.min(1, nd));
  const w = Math.max(c, SPECULAR_WINDOW_MIN) * Math.max(1e-6, dr);
  const tent = absSdf >= 0 ? Math.max(0, 1 - absSdf / w) * SPECULAR_TENT_NORM : 0;
  const c2 = c * c;
  return tent * ((1 - SPECULAR_SKIRT_SHARE) * c2 * c2 + SPECULAR_SKIRT_SHARE * c * Math.sqrt(c));
}

/**
 * Coherent pressure per unit reflection coefficient R of a rough sheet.
 * B₂ᵥ(2θ) = [(1 + cos(2θ))/2]³ = μ⁶ is a smooth two-way directivity
 * with zero back lobe. Gaussian height disorder attenuates the amplitude
 * by exp(−2(khμ)²). Evaluate each look before compounding. The distributed
 * tissue return enters the independent speckle channel, never this lobe.
 */
export function wallInterfaceEcho(absSdf: number, nd: number, dr: number, kh: number): number {
  if (!(kh > 0)) return interfaceEcho(absSdf, nd, dr);
  const mu = Math.min(1, Math.abs(nd));
  const width = Math.max(mu, SPECULAR_WINDOW_MIN) * Math.max(1e-6, dr);
  if (!(absSdf >= 0 && absSdf < width)) return 0;
  const mu2 = mu * mu;
  const phase = kh * mu;
  return (1 - absSdf / width) * SPECULAR_TENT_NORM * mu2 * mu2 * mu2 * Math.exp(-2 * phase * phase);
}

/** Source amplitude of short-range axial micro-reverberation behind strong specular or calcified reflectors. */
export function interfaceTailSource(specular: number, extraReflect: number): number {
  const sp = Math.max(0, specular - SPEC_TAIL_THRESHOLD) * SPEC_TAIL_GAIN;
  const ca =
    Math.max(0, (extraReflect - CALCIUM_ATTEN_THRESHOLD) / (1 - CALCIUM_ATTEN_THRESHOLD)) *
    CALC_TAIL_GAIN;
  return sp + Math.min(CALC_TAIL_GAIN, ca);
}

export const REVERB_WIDTH_CM = 0.12;
/** Effective pressure reflectivities at the proximal face and the aerated interface. */
export const REVERB_DECAY = 0.83;
export const REVERB_GAIN = 0.9;
/**
 * Diffuse reverberation behind the pleura (decision 144): brightest right behind the pleural line and fading with the
 * distance into the lung, as the haze of a real lung does (CAMUS Good: the band 3–9 mm outside the lateral wall at
 * 98, the far background beyond 8 mm from the heart at 79). Until then the floor followed the A-line period, which for
 * a pleura 8 cm deep meant a flat 0.011 for the whole far field: a black band beside the lateral wall.
 */
export const REVERB_DIFFUSE = 0.19;
export const REVERB_DIFFUSE_DECAY_CM = 1.15;
/**
 * The diffuse pleural coda mixes a strong first return with weak, multiply
 * scattered paths. Approximate the latter's second-harmonic pressure by the
 * square of the fundamental survival. Ramp the extra exponent from 0 to 1 over
 * two decay lengths. Only the excess travel past the interface contributes.
 * This modifies the diffuse modulation alone, preserving specular A-lines.
 */
export function pleuralDiffuseModulation(rCm: number, entryCm: number, modulation: number, harm: number): number {
  if (harm <= 0.5 || rCm <= entryCm) return modulation;
  const delay = (rCm - entryCm) / REVERB_DIFFUSE_DECAY_CM;
  return modulation * Math.exp(-delay * smoothstep(0, 2, delay));
}
/** Depth decay (cm) of chest-wall clutter past the pleural line inside the shadowed lung dead zone. */
export const LUNG_CLUTTER_DECAY_CM = 2.5;
/** Attenuation of chest-wall clutter behind the pleura: element directivity × smooth decay past lung entry. */
export function lungClutterDecay(rCm: number, entryCm: number, steerG: number): number {
  return steerG * Math.exp(-Math.max(0, rCm - entryCm) / LUNG_CLUTTER_DECAY_CM);
}
/** Noise that modulates the diffuse reverberation floor: base + amplitude · lattice(line·f, r·f, z). */
export const REVERB_MOD_BASE = 0.4;
export const REVERB_MOD_AMP = 0.6;
export const REVERB_MOD_LINE_FREQ = 0.7;
export const REVERB_MOD_DEPTH_FREQ = 4;
export const REVERB_MOD_Z = 3.1;
/**
 * Radial pleural reverberation streamers & cloudy dirty-shadow modulation behind the pleura:
 * uses physical scan angle θ (invariant across lineDensity/zoom/tier) and slow depth correlation (`0.28` cycles/cm)
 * with exact unit mean (`0.54 + 0.92 * 0.5 = 1.0`) so mean lung reflectance stays CAMUS-calibrated while replacing
 * flat TV static with authentic misty pleural plumes and dark dirty-shadow curtains.
 */
export const REVERB_STREAM_ANGLE_FREQ = 11.0;
export const REVERB_STREAM_DEPTH_FREQ = 0.28;
export const REVERB_STREAM_Z = 14.3;
export const REVERB_STREAM_BASE = 0.54;
export const REVERB_STREAM_AMP = 0.92;
export function reverbEnvMod(fineNoise: number, streamerNoise: number): number {
  const fine = REVERB_MOD_BASE + REVERB_MOD_AMP * Math.max(0, Math.min(1, fineNoise));
  const u = Math.max(0, Math.min(1, (streamerNoise - 0.24) / 0.52));
  const s = u * u * (3 - 2 * u);
  return fine * (REVERB_STREAM_BASE + REVERB_STREAM_AMP * s);
}
/** Reverberation energy is incoherent: a phasor tied to the line (line·f) and the depth (r·SCATTER_FREQ). */
export const REVERB_PHASOR_LINE_FREQ = 0.9;
export const REVERB_PHASOR_RE_A_Z = 17.3;
export const REVERB_PHASOR_RE_B: readonly [number, number, number] = [5.1, 2.3, 29.9];
export const REVERB_PHASOR_IM_A: readonly [number, number, number] = [9.7, 13.1, 41.3];
export const REVERB_PHASOR_IM_B: readonly [number, number, number] = [3.3, 7.7, 53.9];
/**
 * Incidence on the pleura (decision 221). The pleural line and its A-line reverberations are specular: they return to the
 * transducer when the beam meets the pleura square on, and the A-lines are the same echo bouncing between pleura and
 * probe. Both used to be drawn at full strength on every line that entered lung, whatever the angle, so where the lung
 * surface ran along the beam each line's entry depth stepped from the next one's and the replicas at two and three
 * times that depth drew staircases («square-wave zigzags» to a reviewing echocardiographer). The coherent part now
 * follows the renderer's specular power law, |n·d|⁴, using local slopes in both transverse directions;
 * a rough pleura keeps PLEURA_DIFFUSE_FLOOR of its line at grazing incidence, and the diffuse reverberation (the dirty
 * shadow behind the lung) does not depend on it.
 */
export const PLEURA_DIFFUSE_FLOOR = 0.25;
/** Search window (cm) for a neighbouring line's lung entry around this line's: beyond it the surface is a cliff. */
export const PLEURA_SLOPE_WINDOW_CM = 1.5;
/**
 * Cosine of the incidence on the pleura from the change of entry depth `dEntryCm` over the arc `arcCm` between the lines
 * it was taken on (a surface square to the beam changes its depth by nothing across the lines).
 */
export function pleuralIncidenceCos(dEntryCm: number, arcCm: number): number {
  return arcCm / Math.sqrt(arcCm * arcCm + dEntryCm * dEntryCm);
}
/** Coherent share of the pleural echo and its reverberations at incidence cosine `c`: the specular law |n·d|⁴. */
export function pleuralCoherence(c: number): number {
  return c * c * c * c;
}
/** Rough and specular components have uncorrelated phase. Mix powers and
 * convert back to pressure, retaining the grazing floor and unit normal peak. */
export function pleuralPressure(coherence: number): number {
  const floorPower = PLEURA_DIFFUSE_FLOOR * PLEURA_DIFFUSE_FLOOR;
  return Math.sqrt(floorPower + (1 - floorPower) * Math.max(0, Math.min(1, coherence)));
}
/** Calibrated for one fractional-delay primary, with the first reverberation at 2·rp. */
export const PLEURA_BASE = 1.4;
export const PLEURA_AMP = 0.4;
export const PLEURA_LINE_FREQ = 0.8;
export const PLEURA_DEPTH_FREQ = 3;
export const PLEURA_Z = 1;
/**
 * Deep retro-cardiac trans-myocardial phase aberration taper for the pleural specular line:
 * exact 1.0 for superficial anterior lung (2–8 cm) and PLAX posterior lung behind LVPW (8.5–11.0 cm),
 * smoothly attenuating deep retro-atrial lung behind the LA floor in apical views (12–15.5 cm) so it
 * never burns a bright white boomerang upward into the LA wall via the axial PSF. Mirrored in GLSL.
 */
export const PLEURA_FAR_START_CM = 13.4;
export const PLEURA_FAR_SPAN_CM = 2.0;
export const PLEURA_FAR_FLOOR = 0.5;
export function pleuraFarAberration(rCm: number): number {
  if (!(rCm > PLEURA_FAR_START_CM)) return 1;
  const u = Math.min(1, (rCm - PLEURA_FAR_START_CM) / PLEURA_FAR_SPAN_CM);
  return 1 - (1 - PLEURA_FAR_FLOOR) * u * u * (3 - 2 * u);
}

/** Relative diffuse blood amplitude in the calibrated harmonic receive band, before SEC. */
export const BLOOD_HARMONIC_SIGMA = 0.43;
/**
 * Spontaneous echo contrast ("smoke" / SEC) in low-flow stasis chambers (severe mitral stenosis LA/LAA,
 * fibrillating dilated LA, severely hypokinetic dilated LV apex). Purely hemodynamic (no case-ID branches):
 * the underlying flow bends with one seeded lattice field. All additional SEC
 * work stays in pass B. The slower atrial swirl uses one turn per axis.
 */
export const SEC_GAIN = 0.105;
export const SEC_FREQ = 2.6;
/** 4π / 128 and 2π / 128: exact integer multiples of 2π over the 128-unit secShift cycle, so its wrap is seamless. */
export const SEC_DRIFT_X = (4 * Math.PI) / 128;
export const SEC_DRIFT_Y = (2 * Math.PI) / 128;
/**
 * The smoke swirls with the slow blood, so its lattice shift follows simulated time, not the formed frames. Tied to the
 * blood speckle's per-frame shift (2.7 cells) it moved 0.114 cm a formed frame: 0.7 cm/s with colour on (6.5 fps),
 * 3.4 cm/s in 2D (30 fps) and 6.8-10.9 cm/s in a narrow sector (60-96 fps) for the same patient. One cell moves the
 * LV carrier by hypot(SEC_DRIFT_X, SEC_DRIFT_Y) / SEC_FREQ = 0.042 cm. At 95 cells/s the nominal drift is
 * 4.0 cm/s for the LV and 2.5 cm/s in the slower atrial field, independent of frame rate.
 */
export const SEC_SHIFT_CELLS_PER_S = 95;
/** Lattice shift of the smoke's swirl at simulated time `timeS` (s), wrapped on the 128-unit cycle. */
export function secShiftCells(timeS: number): number {
  return (timeS * SEC_SHIFT_CELLS_PER_S) % 128;
}
export const SEC_BASE_FLOOR = 0.06;
export const SEC_LAA_BOOST = 1.15;

/** Stasis increases away from the inflow. The column of slow blood
 * occupying the resolution cell narrows again at the ventricular tip. */
export function secVentricularGain(lvApex: number): number {
  const filling = 0.2 + 0.8 * Math.max(0, Math.min(1, lvApex / 0.70));
  return filling * (1 - 0.45 * smoothstep(0.48, 0.87, lvApex));
}

/**
 * Two transverse shears curl the sheet of aggregates back on itself. At
 * SEC_FREQ the main band spans 2π / 2.6 = 2.42 cm between adjacent crests,
 * with a half-turn along z in 1.68 cm (LV) or 1.78 cm (LA). The faster
 * ventricular stream has a shallower curl and less dense crests. Finer
 * strands share the stream. Integer harmonics of both drift axes keep
 * the 128-cell time wrap continuous in all bands.
 */
export function secFilaments(x: number, y: number, z: number, bend: number, chamber?: Structure): number {
  const lv = chamber === Structure.LvCavity;
  const roll = x + 0.65 * acousticCos(y - 0.33 * z) + 2.1 * bend;
  const eddy = (lv ? 0.72 : 0.68) * z - 1.1 * acousticSin(roll) + 0.45 * acousticCos(y - 0.46 * z) + 6.1 * bend;
  const stream = roll + (lv ? 1.25 : 1.45) * acousticSin(eddy) + 1.5 * bend;
  const shear = acousticCos(y - x + 1.16 * z);
  const coarse = lv ? 0.43 - 0.27 * acousticCos(stream) : 0.53 + 0.37 * acousticSin(stream);
  const middle = acousticCos(3 * stream + 2 * y - 1.42 * z - 1.25 * shear);
  const fine = acousticSin(7 * stream - 3 * y + 1.57 * z + 2.1 * shear);
  const density = Math.max(0, Math.min(1, coarse + 0.075 * middle + 0.055 * fine + 0.22 * bend));
  return SEC_BASE_FLOOR + (1 - SEC_BASE_FLOOR) * density * density;
}
/**
 * Shear dispersal of the smoke (Fase C). Spontaneous echo contrast is red-cell aggregation (rouleaux) in slow blood, and
 * the shear of a brisk flow breaks the aggregates up again: the echogenicity of blood varies over the beat, brightest as
 * flow slows and fading as it accelerates (cyclic variation of blood echogenicity; Shung et al., Ultrasound Med Biol
 * 1992;18:433-439; Paeschke et al., J Am Soc Echocardiogr 1995). SEC_SHEAR_HALF_MLPS is the flow through the chamber at
 * which half the dispersal is reached, SEC_SHEAR_DEPTH the share of the smoke the briskest flow disperses everywhere in it,
 * and SEC_ORIFICE_CLEAR the share it clears where the mitral inflow converges onto the orifice (atrium) or runs down its
 * axis (ventricle), over a Gaussian of SEC_ORIFICE_SIGMA_CM: fresh blood that has not aggregated. Assumed values, not fits.
 */
export const SEC_SHEAR_HALF_MLPS = 180;
export const SEC_SHEAR_DEPTH = 0.45;
export const SEC_ORIFICE_CLEAR = 0.7;
export const SEC_ORIFICE_SIGMA_CM = 1.1;

/**
 * The smoke of a frame: the chambers' stasis (scenePhysics.ts computeChamberStasis) dispersed by the shear of the flows
 * now — the mitral inflow in the atrium, the larger of the inflow and the ejection in the ventricle — and the mitral shear
 * (0–1) that clears it about the inflow. One function for the CPU tracer and the GPU's packed scene.
 */
export function secNow(
  secLa: number,
  secLv: number,
  mitralFlowMlps: number,
  aorticFlowMlps: number,
): { secLa: number; secLv: number; shear: number } {
  const shear = (q: number): number => {
    const f = Math.max(0, q);
    return f / (f + SEC_SHEAR_HALF_MLPS);
  };
  const shMv = shear(mitralFlowMlps);
  const shLv = Math.max(shMv, shear(aorticFlowMlps));
  const c01 = (v: number): number => Math.max(0, Math.min(1, v));
  return {
    secLa: c01(secLa) * (1 - SEC_SHEAR_DEPTH * shMv),
    secLv: c01(secLv) * (1 - SEC_SHEAR_DEPTH * shLv),
    shear: shMv,
  };
}

/** Share of the smoke left at squared distance `d2` (cm²) from the inflow, under mitral shear `shear` (Pass B mirrors it). */
export function secOrificeKeep(shear: number, d2: number): number {
  return 1 - SEC_ORIFICE_CLEAR * shear * Math.exp(-d2 / (2 * SEC_ORIFICE_SIGMA_CM * SEC_ORIFICE_SIGMA_CM));
}
/** Lattice offsets of the heterogeneity noise (material coordinates · HETERO_FREQ + offset). */
export const HETERO_OFFSET: readonly [number, number, number] = [5.3, 1.7, 9.1];
/**
 * Calcified tissue adds bright, nodular backscatter: gain · (base + amp · calciumNodule(lattice(m · freq + offset))).
 * Soft tissue against hydroxyapatite reflects far more than against fibrous tissue; with 1.5 the closed severely
 * stenotic valve read darker than a healthy one (decision 266). `calciumNodule` expands trilinear noise smoothly
 * across [0, 1] while preserving exact symmetry around 0.5 (E = 0.5). With base = 0.26 and amp = 1.28 (mean linear
 * factor = 0.90, peak/valley ratio = 5.9× ≈ 15.4 dB at freq = 6.5 / ~1.5 mm nodules), focal hydroxyapatite nodules
 * stand out cleanly over fibrous cusps while keeping HIGH 3-plane elevation blood cavity spillover bounded.
 */
export const CALCIUM_GAIN = 7.8;
export const CALCIUM_BASE = 0.26;
export const CALCIUM_AMP = 1.28;
export const CALCIUM_FREQ = 6.5;
/** Matrix grains within a nodule, ~0.7 mm apart at the material scale. */
export const CALCIUM_FACET_FREQ = 14.7;
export const CALCIUM_OFFSET: readonly [number, number, number] = [3.3, 1.1, 9.2];

/**
 * THI sees additional loss of coherence at unresolved mineral/stroma
 * interfaces. Model the interface density with the two-phase variance
 * f(1−f). A grazing ray crosses more lateral microfacets in a mixed cell.
 * A solid slab still pays exactly its tabulated bulk loss. This effective
 * thickness is only for B-mode, never the fundamental packet.
 */
export function harmonicMineralFill(fraction: number, incidence: number): number {
  const grazing = Math.max(0, 1 - incidence * incidence);
  return fraction * (1 + (0.22 + 0.62 * grazing) * (1 - fraction));
}

export function calciumNodule(noise: number): number {
  const u = Math.max(0, Math.min(1, (noise - 0.22) / 0.56));
  return u * u * (3 - 2 * u);
}

/** Sparse bright facets amid the lower-amplitude mineral matrix. */
export function calciumFacetGain(fine: number): number {
  const facet = calciumNodule(fine);
  return 0.05 + 2.3 * facet * facet;
}
/**
 * Elevational slice side-plane weights for the 3-plane slice-thickness average (Pass B / sliceRenderer):
 * at ±sliceHalfWidthCm (±FWHM/2 of the fundamental Gaussian beam), fundamental takes 0.25/0.50/0.25 while
 * Tissue Harmonic Imaging's narrower nonlinear p_tx²·p_rx(2f₀) elevational beam (12-depth 3D broadband-COLE
 * cylindrical lens simulation) is even tighter in the near/mid field (`ELEV_SIDE_WEIGHT_THI_NEAR = 0.10`
 * for r ≤ 5.5 cm) and transitions smoothly to `ELEV_SIDE_WEIGHT_THI = 0.15` at focal/far depth (r ≥ 9 cm).
 */
export const ELEV_SIDE_WEIGHT_FUND = 0.25;
export const ELEV_SIDE_WEIGHT_THI = 0.15;
export const ELEV_SIDE_WEIGHT_THI_NEAR = 0.1;
export const ELEV_THI_RAMP_LO_CM = 5.5;
export const ELEV_THI_RAMP_HI_CM = 9.0;
export const HARMONIC_ELEVATION_WIDTH_SCALE = 0.8;
export function elevSideWeight(harm: number): number {
  return harm > 0.5 ? ELEV_SIDE_WEIGHT_THI : ELEV_SIDE_WEIGHT_FUND;
}
/** Depth-aware elevational side-plane weight matching 3D broadband-COLE nonlinear THI focusing. */
export function elevSideWeightAt(harm: number, rCm: number): number {
  if (harm <= 0.5) return ELEV_SIDE_WEIGHT_FUND;
  const t = Math.max(
    0,
    Math.min(1, (rCm - ELEV_THI_RAMP_LO_CM) / (ELEV_THI_RAMP_HI_CM - ELEV_THI_RAMP_LO_CM)),
  );
  const s = t * t * (3 - 2 * t);
  return ELEV_SIDE_WEIGHT_THI_NEAR + (ELEV_SIDE_WEIGHT_THI - ELEV_SIDE_WEIGHT_THI_NEAR) * s;
}
/**
 * The strong scatterers of parenchyma (decision 356): the fraction of the cubes that hold one, and its amplitude over a
 * weak scatterer's. Fitted on the four-chamber view of the normal case against CAMUS Good over six realizations: with
 * the moving Rodero heart the residual grey of the myocardium reads skewness 0.54, excess kurtosis 1.31, std 19.8 and a
 * median of 105 (CAMUS 0.53, 0.95, 19.6 and 100); with the analytic heart 0.38, 0.95, 19.4 and 101.
 */
export const STRONG_SCATTERER_FRACTION = 0.002;
export const STRONG_SCATTERER_GAIN = 22;
/** The slice's elevation profile as a Gaussian: its standard deviation over the slice's half-width (2 / FWHM in σ). */
export const ELEVATION_SIGMA_PER_HALF_WIDTH = 2 / (2 * Math.sqrt(2 * Math.log(2)));
/**
 * Compounding (decision 145): the frame is formed from COMPOUND_LOOKS independent speckle realizations — the same
 * scene, the same coherent echoes, a different scatterer phasor per look — and their envelopes are averaged after
 * detection, as a scanner's spatial or frequency compounding averages looks whose speckle differs. A single look is a
 * Rayleigh envelope with its long tail of dark nulls (log-residual skewness −0.2…−0.35 against +0.1…+0.3 in CAMUS
 * Good); the mean of a few looks keeps the bright grains and fills the nulls. Each look shifts the scatterer lattice by
 * LOOK_SHIFT[k] (lattice units), which decorrelates it fully; the M-mode line keeps one look.
 */
export const COMPOUND_LOOKS = 2;
/** B-mode receiver calibration in units of the band-limited complex reference noise.
 * The input term is a pressure ratio. The electronics after automatic compensation
 * contribute independent noise after the time-gain ramp. At full manual
 * release, the input term recovers the reference single-look noise amplitude. */
export const RECEIVER_CONSTANTS = {
  RX_INPUT_SCALE: 0.195,
  // Input-referred power in units of NOISE_RMS². The noise reject tracks
  // most of the TGC ramp. Its finite rejection leaves a rising deep tail.
  RX_FRONT_POWER: 1.2,
  RX_REJECT_SHARE: 0.925,
  RX_OUTPUT_POWER: 0.12,
  RX_OPEN_SCALE: Math.sqrt(COMPOUND_LOOKS),
  RX_LOOK_SHARE: 1 / COMPOUND_LOOKS,
  RX_LOCAL_POWER_SHARE: 0.375, // fraction of the unobserved look estimated from local power
  RX_LOCAL_RESIDUAL: 0.15,
  RX_HALF_POWER_SNR: 3.5,
  RX_SPECULAR_POWER: 0.01, // −20 dB relative to unity pressure after the automatic ramp
  RX_COHERENT_SNR: 60, // ~18 dB, above which the measured echo dominates the local estimate
  // First-order mean-envelope to RMS correction for the measured look only.
  // The Rayleigh ratio 2/sqrt(pi) is weighted by that look's share of the compound.
  RX_RMS_CORRECTION: (2 / Math.sqrt(Math.PI) - 1) / COMPOUND_LOOKS,
  RX_AXIAL_WEIGHT: 0.25,
  RX_PULSE_EXPONENT: Math.LN2,
  RX_OVERLAP_LO: Math.sqrt(0.1), // −10 dB pressure
  RX_OVERLAP_HI: 0.5, // half amplitude (−6 dB)
  // Linear manual drive at the ends of the reject release (roughly +9.5 to +18 dB).
  RX_RELEASE_START: 3,
  RX_RELEASE_END: 8,
} as const;

export const LOOK_SHIFT: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [61.7, 23.9, 47.3],
  [29.3, 79.1, 13.7],
  [83.9, 41.3, 67.9],
];
/**
 * Flowing blood decorrelation step for M-mode pulses (decision 163; consumed directly by `mmodeScatter.ts` /
 * `sliceRenderer.ts` / `lungEcho.ts` via `line.bloodCells`): 2.7 lattice units per pulse keeps consecutive M-mode
 * columns completely uncorrelated (no horizontal cavity streaks).
 */
export const BLOOD_DECORRELATION_CELLS = 2.7;
/**
 * Smooth per-frame blood-speckle drift on 2D and duplex B-mode frames (lattice cells/frame; supersedes full
 * per-frame decorrelation on 2D frames so intracardiac cavities avoid 15–69 Hz TV-static buzzing while M-mode
 * retains BLOOD_DECORRELATION_CELLS via `mmodeScatter.ts` and SEC smoke retains its own `secShiftCells` swirl).
 */
export const BLOOD_FRAME_STEP_CELLS = 0.08;
/** Lattice shift of the blood's scatterers on 2D/duplex frame `frame` (the lattice repeats every 128 units). */
export function bloodShiftCells(frame: number): number {
  return (frame * BLOOD_FRAME_STEP_CELLS) % 128;
}
/**
 * Bright grains (decision 145): a sparse coherent component of the parenchyma — bundles and sheets that reflect as a
 * unit — on top of the diffuse scatterers. A fully developed speckle is a Rayleigh envelope whose log-residuals skew
 * negative (dark nulls); the clinical myocardium skews positive (+0.1…+0.3 in CAMUS Good) with bright grains over a
 * smoother ground and its variance sits at the 2–4 mm scale (21 against a 5×5 window's 10). The grain field is a
 * lattice at each tissue's grain frequency (`TISSUE_PROPS.grain`, cycles/cm): where it rises above GRAIN_THRESHOLD a
 * coherent echo of up to GRAIN_GAIN × σ is added, the same in every compounding look.
 */
export const GRAIN_GAIN = 4.5;
export const GRAIN_THRESHOLD = 0.72;
export const GRAIN_OFFSET: readonly [number, number, number] = [43.1, 17.7, 61.3];
/** Lattice offsets of the two-term complex scatterer phasor (decision 52); the M-mode line uses the same. */
export const PHASOR_RE_B: readonly [number, number, number] = [37.3, 11.9, 23.7];
export const PHASOR_IM_A: readonly [number, number, number] = [71.1, 53.5, 5.3];
export const PHASOR_IM_B: readonly [number, number, number] = [17.9, 91.1, 43.3];
/** Two-way amplitude loss: 0.23 Np per dB·cm⁻¹·MHz⁻¹ of one-way attenuation, integrated over the sample (decision 89). */
export const ATTEN_NP_PER_DB = 0.23;
/**
 * Effective two-way loss calibration of the access, mineral and TGC maps. It is NOT the absorption
 * coefficient at 2f. The transmit solver below recovers the one-way fundamental optical depth.
 */
export const HARMONIC_ATTEN_FACTOR = 1.2;
/** The attenuation of average soft tissue (dB/cm/MHz, one way) against which shadows and depth are judged. */
export const SOFT_TISSUE_ATTEN_DB = 0.5;
/**
 * Excess one-way attenuation (dB·cm⁻¹·MHz⁻¹) added to superficial chest-wall fat and intercostal muscle
 * at maximum difficult-window attenuation (windowAttenuation = 1). Produces realistic SNR loss with
 * habitus/obesity that rewards lowering transmit frequency and adjusting TGC.
 */
export const CHEST_WALL_ATTEN_DB = 0.85;
/** Frequency (MHz) the attenuation of an acquisition scales with: the transmit frequency, ×1.2 with harmonics. */
export function attenuationFrequencyMHz(frequencyMHz: number, harmonics: boolean): number {
  return frequencyMHz * (harmonics ? HARMONIC_ATTEN_FACTOR : 1);
}
/**
 * Two-way transmission (amplitude) that average soft tissue leaves at a depth for an acquisition: what depth alone does,
 * against which a sample is judged shadowed (decisions 87 and 96).
 */
export function softTissueTransmission(
  depthCm: number,
  frequencyMHz: number,
  harmonics: boolean,
): number {
  return Math.exp(
    -ATTEN_NP_PER_DB *
      SOFT_TISSUE_ATTEN_DB *
      attenuationFrequencyMHz(frequencyMHz, harmonics) *
      depthCm,
  );
}
/** Reflectivity threshold for the bright interface tail only. It does not gate propagation. */
export const CALCIUM_ATTEN_THRESHOLD = 0.28;
/** Mitral annular mineralization threshold at which soft-collagen angular blending reaches zero (decoupled from shadow onset). */
export const MITRAL_SOFT_ANNULUS_CALC_THRESHOLD = 0.4;
/** Attenuation of calcium (dB·cm⁻¹·MHz⁻¹, one way): the model's own `Tissue.Calcium` (decision 251). */
export const CALCIUM_ATTEN_DB = 25;

/** Two passes × ln(10)/20 for amplitude. Keep the original soft-tissue calibration separate. */
export const MINERAL_NP_PER_DB = Math.LN10 / 10;

/** Beer–Lambert excess in two-way amplitude nepers. Thickness is the line integral of the mineral fraction in cm. */
export function mineralAttenNp(thicknessCm: number, frequencyMHz: number): number {
  return MINERAL_NP_PER_DB * CALCIUM_ATTEN_DB * frequencyMHz * thicknessCm;
}

/** Linear apodization of the subrays. At least one neighbouring line shares the edge of a subpixel deposit. */
export function mineralRayWeight(offset: number, radius: number): number {
  return Math.max(0, 1 + Math.max(1, radius) - Math.abs(offset));
}

/** Legacy Wave 20 reflectivity proxy retained for the R25 texture regression only. */
export function calciumAttenDb(extraReflect: number): number {
  const share = Math.max(
    0,
    (extraReflect - CALCIUM_ATTEN_THRESHOLD) / (1 - CALCIUM_ATTEN_THRESHOLD),
  );
  return Math.min(1, share) * CALCIUM_ATTEN_DB;
}
/** Transmission floor: nothing below it is drawn, and the march never underflows. */
export const TRANSMISSION_FLOOR = 1e-4;
/**
 * The echo amplitude every line keeps through the probe–skin coupling `contact` (0..1, already `contactQuality` of the
 * pressure). A phased array fires every line through the whole aperture, so poor coupling dims all lines alike rather
 * than dropping some, as the spectral path scales its amplitude (acousticAccess.ts); floored like the march.
 */
export function contactCoupling(contact: number): number {
  return Math.max(TRANSMISSION_FLOOR, Math.min(1, contact));
}
/** Near-field clutter from the chest wall beneath the probe. */
export const CLUTTER_MAX_CM = 4.5;
export const CLUTTER_DECAY_CM = 0.8;
export const CLUTTER_ARC_DECAY_CM = 1.8;
export const CLUTTER_THI_NEAR_SCALE = 0.38;
export const CLUTTER_HAZE_THI_CAP = 0.55;
export const CLUTTER_FUND_NEAR_SCALE = 1.15;
export const CLUTTER_ARC_FUND_GAIN = 0.32;
export const CLUTTER_ARC_THI_GAIN = 0.11;
export const CLUTTER_ARC_WIDTH = 0.18;
/** Pressure retained on the extra face–wall bounce, before propagation loss. */
export const CLUTTER_BOUNCE_RATIO = 0.35;
/** Effective path length of unresolved harmonic reverberation, in cm of
 * displayed range. Reduced-model assumption, independent of soft-tissue loss. */
export const CLUTTER_PATH_THI_CM = 1.33;
export const CLUTTER_BASE = 0.15;
export const CLUTTER_AMP = 0.5;
export const CLUTTER_MOD_FREQ = 6;
export const CLUTTER_MOD_LINE_FREQ = 0.7;
export const CLUTTER_MOD_DEPTH_FREQ = 5;
/**
 * Smooth 1D angular intercostal acoustic-window multipath modulation (constant along depth r — honors decision 296
 * with zero image-plane islands, exact unit mean): open intercostal lanes stay crisp while rib-edge lanes carry
 * slightly more soft-tissue multipath haze.
 */
export const CLUTTER_WIN_ORIGIN_FREQ = 0.9;
export const CLUTTER_WIN_ANGLE_FREQ = 4.5;
export const CLUTTER_WIN_DEPTH = 0.08;
export const CLUTTER_WIN_OFFSET_Z = 21.7;
export function windowClutterMod(angNoise: number): number {
  return 1 + CLUTTER_WIN_DEPTH * (2 * Math.max(0, Math.min(1, angNoise)) - 1);
}

/**
 * Thin chest-wall screen sampled in torso coordinates. Adjacent lines share the
 * same intercostal layer and the same two-way delay when the probe is still.
 * The effective 3.8 mm correlation length and delay spread are model parameters.
 * Round once here, so CPU and GPU apply identical complex coefficients before
 * the lateral PSF. T11 and the physical ray transmission stay independent.
 */
export function chestWallScreen(
  beam: BeamFrame, theta: number, wallCm: number, physics: ScenePhysics,
): readonly [number, number] {
  const { origin, forward, lateral } = beam;
  const c = Math.cos(theta), s = Math.sin(theta);
  const dx = wallCm * (forward.x * c + lateral.x * s);
  const dy = wallCm * (forward.y * c + lateral.y * s);
  const dz = wallCm * (forward.z * c + lateral.z * s);
  const sample = (depth: number, seed: number) => valueNoise3(
    (origin.x + depth * dx) / 0.38, (origin.y + depth * dy) / 0.38, (origin.z + depth * dz) / 0.38, seed,
  );
  const strength = Math.sqrt(physics.windowAttenuation);
  // Average attenuation across the deep intercostal layer. Residual phase
  // delay is a separate random field at its distal surface.
  const gainDb = 8 * strength * (0.5 * (sample(0.75, physics.seed) + sample(1, physics.seed)) - 0.5);
  const delayUs = 0.12 * strength * (sample(1, physics.seed ^ 0x779) - 0.5);
  const phase = 2 * Math.PI * physics.frequencyMHz * (physics.harmonics ? 2 : 1) * delayUs;
  const gain = Math.pow(10, gainDb / 20);
  return [Math.fround(gain * Math.cos(phase)), Math.fround(gain * Math.sin(phase))];
}

/** Only actual on-axis superficial interfaces can seed a face–wall multiple.
 * The specular pressure already includes SDF coverage, incidence and steering compounding. */
export function chestWallSource(structure: number, specular: number): number {
  return structure === Structure.ChestWall || structure === Structure.Rib || structure === Structure.Sternum
    ? specular : 0;
}

/** Unresolved multipath loses harmonic coherence continuously from the face.
 * A further Gaussian loss after a round trip damps long delays.
 * Leave the measured second and third interface arrivals independent. */
export function chestWallPathSurvival(rCm: number, harm: number): number {
  const path = Math.max(0, rCm / CLUTTER_PATH_THI_CM);
  const excess = Math.max(0, path - 2);
  return harm > 0.5 ? Math.exp(-path - excess * excess) : 1;
}

/** A secondary reflection acquired at the moving myocardium has already
 * built harmonic pressure. Its excess propagation starts at that wall, so
 * add its power separately from the fixed, superficial multipath field. */
export function delayedWallSurvival(rCm: number, harm: number, fraction: number): number {
  const fixed = chestWallPathSurvival(rCm, harm);
  if (harm <= 0.5 || fraction <= 0) return fixed;
  const path = rCm / 7;
  const wall = CLUTTER_BOUNCE_RATIO * fraction * Math.exp(-path * path);
  return Math.sqrt(fixed * fixed + wall * wall);
}

/** Coherent second and third returns from interfaces at r/2 and r/3. Resampling
 * a source at n times its range stretches it over n bins, hence the 1/n weights.
 * Propagation, aperture directivity and coupling are applied once by the march. */
export function chestWallMultiples(rCm: number, harm: number, second: number, third: number): number {
  if (rCm <= 0 || rCm >= CLUTTER_MAX_CM) return 0;
  const gain = harm > 0.5 ? CLUTTER_ARC_THI_GAIN : CLUTTER_ARC_FUND_GAIN;
  const fade = smoothstep(0, CLUTTER_DECAY_CM, CLUTTER_MAX_CM - rCm);
  return gain * fade * Math.exp(-rCm / CLUTTER_ARC_DECAY_CM) *
    (second / 2 + CLUTTER_BOUNCE_RATIO * third / 3);
}

/**
 * M-mode chest-wall reverberation envelope (0 < r < CLUTTER_MAX_CM): combines diffuse exponential decay with
 * concentric multi-layer chest-wall bounce arcs (period ~0.42 × chest wall thickness, fading smoothly to 0 before
 * CLUTTER_MAX_CM). Tissue Harmonic Imaging (harm > 0.5) suppresses superficial near-field reverberations because
 * 2nd-harmonic energy builds nonlinearly past the chest wall (Thomas & Rubin, JASE 1998; Szabo §12.4).
 */
export function chestWallNearEnvelope(rCm: number, chestWallCm: number, harm: number): number {
  if (rCm <= 0 || rCm >= CLUTTER_MAX_CM) return 0;
  const period = Math.max(0.72, Math.min(1.45, 0.42 * chestWallCm));
  const cyc = rCm / period;
  const u = Math.abs(cyc - Math.floor(cyc + 0.5));
  const ramp = Math.max(0, Math.min(1, (rCm - 0.35 * period) / (0.4 * period)));
  const sRamp = ramp * ramp * (3 - 2 * ramp);
  const fade = Math.max(0, Math.min(1, (CLUTTER_MAX_CM - rCm) / 0.8));
  const arc = sRamp * fade * Math.exp(-((u / CLUTTER_ARC_WIDTH) * (u / CLUTTER_ARC_WIDTH)));
  const isHarm = harm > 0.5;
  const baseScale = isHarm ? CLUTTER_THI_NEAR_SCALE : CLUTTER_FUND_NEAR_SCALE;
  const arcGain = isHarm ? CLUTTER_ARC_THI_GAIN : CLUTTER_ARC_FUND_GAIN;
  return (
    Math.exp(-rCm / CLUTTER_DECAY_CM) * baseScale +
    Math.exp(-rCm / CLUTTER_ARC_DECAY_CM) * arcGain * arc
  );
}
/**
 * Diffuse chest-wall clutter amplitude (decision 296). Its incoherent phasors pass through the receive PSF;
 * do not multiply them by a second, coarse image-plane noise envelope. That envelope made stationary
 * 3 mm bright/dark islands in normal blood, unrelated to scatterers, interfaces or the beam response.
 * This is the diffuse source before harmonic path survival. Resolved multiples
 * and spontaneous echo contrast have their own independent sources.
 * 0.05 until decision 312, which stopped the haze recovering through blood and dimming behind myocardium (it carries the
 * wall's loss to the heart's surface and the soft-tissue loss beyond); recalibrated against the four-chamber
 * end-diastolic cavity contrast of CAMUS Good (49 against 33-47).
 */
export const CLUTTER_HAZE = 0.07;
export const CLUTTER_HAZE_THI_LOSS = 0.72;
/** Short paths in the chest wall have little harmonic energy. Limit those
 * returns at their source. Delayed echoes already below the knee retain their
 * calibrated amplitude. The transition has continuous slope across depths. */
export function chestWallDiffuseHaze(rCm: number, chestWallCm: number, harm: number): number {
  const wall = Math.max(0.1, chestWallCm);
  const delay = Math.max(0, rCm - wall);
  const loss = harm > 0.5 ? CLUTTER_HAZE_THI_LOSS : 0.36;
  const envelope = 1 - (loss * delay) / (wall + delay);
  if (harm <= 0.5) return CLUTTER_HAZE * envelope;
  const knee = 0.05;
  const excess = Math.max(0, envelope - (CLUTTER_HAZE_THI_CAP - knee));
  return CLUTTER_HAZE * (envelope - (excess * excess) / (knee + excess));
}
// Assumed length scale for an unresolved secondary return beyond the LV endocardium.
export const LV_WALL_CLUTTER_DECAY_CM = 2;

/**
 * A delayed path that includes moving myocardium acquires a two-way phase 2 k Δr.
 * The chest-wall paths remain fixed. Of two independent unit-power complex fields,
 * only the secondary field mixes with the wall return. The complementary gain keeps
 * their combined expected power at two. A stationary wall gives the original echo.
 */
export function lvWallClutterMix(phase: number, fraction: number, out: { fixed: number; re: number; im: number }): void {
  out.re = 1 + fraction * (Math.cos(phase) - 1);
  out.im = fraction * Math.sin(phase);
  out.fixed = Math.sqrt(Math.max(1, 2 - out.re * out.re - out.im * out.im));
}

export const CLUTTER_FREQ = 25;
export const CLUTTER_LINE_FREQ = 0.9;
export const CLUTTER_RE_A_X = 3.1;
export const CLUTTER_RE_B: readonly [number, number] = [8.3, 1.9];
export const CLUTTER_IM_A: readonly [number, number, number] = [61.7, 5.5, 3.3];
export const CLUTTER_IM_B: readonly [number, number, number] = [21.1, 44.4, 9.9];
/**
 * On-axis two-way sensitivity of the beam at depth r relative to its transmit focus (decision 144). The energy a
 * pulse carries spreads over the beam's width: near the face a focused aperture is as wide as the aperture itself
 * (lateral) and as tall as the element (elevation), and only at the focus does it narrow to its diffraction waist,
 * so the same scatterer sends back less from the near field than from the focus; beyond the focus the beam widens
 * again. Widths are the geometric taper of the aperture towards the focus combined in quadrature with the waist,
 * the two-way amplitude the square root of the width ratio in each direction (energy conserved across the beam,
 * receive focusing following transmit). A scanner's default TGC restores the far side of its default 9 cm focus
 * whatever the transmit focus (`consoleCompensation`), so the focal zone is the brightest band, and leaves the near
 * side to fall, as the images do: CAMUS Good shows the chest wall at 119–138 with the first 2.5 mm
 * at 152 where the renderer, with a beam of constant sensitivity, saturated the first centimetre.
 */
export const FOCUS_HALF_APERTURE_MM = 7;
/** Maximum in-plane steering angle of the two lateral compound looks. */
export const COMPOUND_STEER_RAD = 14 * Math.PI / 180;
export const FOCUS_HALF_ELEVATION_MM = 6.5;
export const FOCUS_WAIST_LATERAL_MM = 2;
export const FOCUS_WAIST_ELEVATION_MM = 2;
/**
 * Depth (cm) of the elevation focus (decision 252). A one-dimensional phased array steers and focuses only in the image
 * plane; across it the slice is focused by the cylindrical lens on the face, at one depth whatever the console's
 * transmit focus. Both the slice thickness and the beam's elevation taper followed the transmit focus, so moving the
 * focus marker thinned the slice where it went. 9 cm, the console's default focus: an adult cardiac lens focuses in
 * the mid field, and the default image does not change (the depth is an assumption; no figure for a given probe here).
 */
export const ELEVATION_FOCUS_CM = 9;
/** Lateral half-width of the transmit beam at depth r (cm): the aperture tapering to the waist at the focus. */
export function beamHalfWidthCm(rCm: number, focusCm: number): number {
  const taper = 1 - rCm / Math.max(1, focusCm);
  return (
    Math.sqrt(
      FOCUS_HALF_APERTURE_MM * FOCUS_HALF_APERTURE_MM * taper * taper +
        FOCUS_WAIST_LATERAL_MM * FOCUS_WAIST_LATERAL_MM,
    ) / 10
  );
}
/**
 * Elevational slice half-width (cm) at depth r: smooth hyperbolic profile of the fixed cylindrical lens
 * tapering from FOCUS_HALF_ELEVATION_MM at the face to FOCUS_WAIST_ELEVATION_MM at ELEVATION_FOCUS_CM
 * (unified with `focusingGain`, decisions 48 and 252).
 */
export function sliceHalfWidthCm(rCm: number): number {
  const taper = 1 - rCm / ELEVATION_FOCUS_CM;
  return (
    Math.sqrt(
      FOCUS_HALF_ELEVATION_MM * FOCUS_HALF_ELEVATION_MM * taper * taper +
        FOCUS_WAIST_ELEVATION_MM * FOCUS_WAIST_ELEVATION_MM,
    ) / 10
  );
}
/** Lateral width ratio of `focusingGain` (waist over width, before the square root): the console's transmit focus. */
export function lateralFocusRatio(rCm: number, focusCm: number): number {
  return FOCUS_WAIST_LATERAL_MM / (beamHalfWidthCm(rCm, focusCm) * 10);
}
/** Elevation width ratio of `focusingGain`: the lens, focused at ELEVATION_FOCUS_CM whatever the transmit focus. */
export function elevationFocusRatio(rCm: number): number {
  return FOCUS_WAIST_ELEVATION_MM / (sliceHalfWidthCm(rCm) * 10);
}
export function focusingGain(rCm: number, focusCm: number): number {
  // across the plane the lens focuses at its own depth (decision 252)
  return Math.sqrt(lateralFocusRatio(rCm, focusCm) * elevationFocusRatio(rCm));
}

/**
 * Exact undepleted-pump step. a1, a2 are one-way amplitude losses α₁Δr, α₂Δr (Np);
 * source is κΔr at unit drive. Evaluate the exponential divided difference from its
 * smaller loss so neither exponent can overflow. At a2 = 2a1 the generated term is
 * source · H1² exp(-a2). The series keeps that limit smooth in shader highp.
 */
export function harmonicStep(h1: number, h2: number, a1: number, a2: number, source: number): [number, number] {
  const t1 = Math.exp(-a1);
  if (a2 === 2 * a1) return [h1 * t1, (h2 + source * h1 * h1) * t1 * t1];
  const x = Math.abs(a2 - 2 * a1);
  const phi = x < 0.01 ? 1 - x * (0.5 - x * (1 / 6 - x / 24)) : (1 - Math.exp(-x)) / x;
  const generated = source * h1 * h1 * Math.exp(-Math.min(2 * a1, a2)) * phi;
  return [h1 * t1, h2 * Math.exp(-a2) + generated];
}

// Reduced-model parameters at unit drive, not calibrated output measurements.
export const THI_COUPLING_PER_CM_MHZ = 0.044;
export const THI_RX_LEAKAGE = 0.003;
export const THI_RX_FLOOR = 0.0017;
export const THI_RX_SENSITIVITY = 1.09;

/**
 * Axial integral of the normalized transmit intensity (waist / lateral width)².
 * A circularized aperture gives 1 / (1 + ((r − focus) / zR)²). Integrating it
 * analytically avoids a second march or a per-segment transcendental in pass L.
 */
export function harmonicSource(pathCm: number, focusCm: number, frequencyMHz: number): number {
  const aperture = FOCUS_HALF_APERTURE_MM / FOCUS_WAIST_LATERAL_MM;
  const zR = Math.max(1, focusCm) / aperture;
  const length = zR * (Math.atan(Math.max(0, pathCm) / zR - aperture) + Math.atan(aperture));
  return THI_COUPLING_PER_CM_MHZ * frequencyMHz * length;
}

/**
 * Tissue losses are linear in frequency. With α₂ = 2α₁, H₂/H₁² increments by ∫κ dr
 * on every segment, even across tissue changes. The exact composition needs only
 * the pencil's optical depth and in-body length, both already computed by pass L.
 * The ray starts at (1, 0). bmodeEchoGain alone supplies the drive² factor.
 *
 * Use the harmonic pressure fraction in the receive band, with residual fundamental
 * leakage and an equivalent input floor in quadrature. This bounds sensitivity
 * on transparent paths and lets the deep harmonic fall below threshold without
 * charging the total path loss again. Contact, mineral and Doppler stay separate.
 */
export function harmonicEchoGain(pencil: number, pathCm: number, focusCm: number, frequencyMHz: number): number {
  const a1 = -Math.log(Math.max(TRANSMISSION_FLOOR, pencil)) / (2 * HARMONIC_ATTEN_FACTOR);
  const [h1, h2] = harmonicStep(1, 0, a1, 2 * a1, harmonicSource(pathCm, focusCm, frequencyMHz));
  const leakage = THI_RX_LEAKAGE * h1;
  return THI_RX_SENSITIVITY * h2 / Math.sqrt(h2 * h2 + leakage * leakage + THI_RX_FLOOR * THI_RX_FLOOR);
}
/**
 * Element directivity of the phased array. Every line of the sector is formed by the same elements, steered: an element
 * of width w sends and hears off its axis as sinc(π·w·sin θ / λ), and the face's obliquity takes a little more (½ + ½ cos θ,
 * between the rigid and the soft baffle), so the echoes of the steepest lines come back weaker than those of the central
 * ones — the darker, noisier edges of every phased-array sector (Szabo, Diagnostic Ultrasound Imaging, 2nd ed., §6.5,
 * §7.3; Wooh & Shi, Ultrasonics 1999;37:121-130). Harmonic imaging hears at twice the transmitted frequency, where the
 * element's pattern is narrower, so its edges fall further: about −4 dB at ±40° in fundamental and −6 dB in harmonic with
 * ELEMENT_WIDTH_MM (an adult cardiac phased array of 80 elements at 0.25 mm pitch, less the kerf: an assumption, not a
 * measured probe). Only the echo is weakened; the receiver noise added after it is not, as on a scanner.
 */
export const ELEMENT_WIDTH_MM = 0.22;
/**
 * π·w/λ of an element at `frequencyMHz` (λ = c / f): the argument of its directivity per unit sin θ.
 * The physical element width depends on the probe's transmit frequency `txFrequencyMHz` (not on `fRx = 2·fTx`):
 * at `txFrequencyMHz <= 2.5 MHz` (adult cardiac phased array, fundamental or THI 2.5→5.0 MHz) width stays
 * bit-for-bit `ELEMENT_WIDTH_MM`; higher-frequency probes (3.5–5.0 MHz) use proportionally narrower elements so
 * harmonic receive at 2·fTx never crosses the first element-factor null (`sinc = 0`) or inverts sign.
 */
export function elementPhaseK(frequencyMHz: number, txFrequencyMHz = 2.5): number {
  const wEff =
    ELEMENT_WIDTH_MM * Math.min(1, Math.pow(2.5 / Math.max(2.5, txFrequencyMHz), 0.7));
  return (Math.PI * wEff * frequencyMHz) / (SPEED_OF_SOUND_MPS / 1000);
}
/** Two-way amplitude of a line steered to sin θ = `sinTheta`: transmit and receive element factors, each with obliquity. */
export function steeringGain(sinTheta: number, kTx: number, kRx: number): number {
  const c = Math.sqrt(Math.max(0, 1 - sinTheta * sinTheta));
  const ob = 0.5 + 0.5 * c;
  const ut = kTx * sinTheta;
  const ur = kRx * sinTheta;
  const et = Math.max(0, Math.abs(ut) < 1e-6 ? 1 : Math.sin(ut) / ut);
  const er = Math.max(0, Math.abs(ur) < 1e-6 ? 1 : Math.sin(ur) / ur);
  return Math.max(0, ob * ob * et * er);
}
/**
 * Thickness of a valve leaflet as the slice sees it (cm; aortic cusps 0.8–1 mm, mitral leaflets 1–2 mm). A leaflet is a
 * membrane thinner than the slice: where the beam meets it edge-on it fills the slice across its whole width and reads
 * as tissue, but where the imaging plane runs along it (its normal along the plane normal) only MEMBRANE_CM of the slice
 * thickness holds tissue and the rest is blood. Point classification cannot tell the two apart: a coaptation surface
 * lying in the long-axis plane read as a bright mass filling the root (decision 147). `membraneWeight` scales the
 * backscatter and interface echo of valve tissue by the fraction of the slice the membrane occupies.
 */
export const MEMBRANE_CM = 0.1;
/** Acoustic calibration of the reference aortic cusp (cm). Scale the
 * intrinsic thin-film pressure with collagen thickness up to this value.
 * Occupied volume is a separate, pitch-dependent factor. */
export const CUSP_REFERENCE_CM = 0.11;
/**
 * A chorda tendinea is a cord thinner than the slice and than the beam (decision 227): its diameter (cm; primary chordae
 * 0.5-1.5 mm) is the classifier's capsule. The classifier gives its samples the cord's axis in place of a surface normal.
 */
export const CORD_CM = 0.09;
/**
 * Fraction of the slice a cord fills: 1 where it crosses the plane (its axis along the plane normal) and its diameter
 * over the slice thickness where it lies in the plane.
 */
export function cordWeight(axisDotPlane: number, sliceHalfWidthCm: number): number {
  const inPlane = Math.sqrt(Math.max(0, 1 - axisDotPlane * axisDotPlane));
  // Finite lateral-beam dilution prevents blazing orphan white dots when a thin chord pierces
  // a short-axis plane perpendicularly (axisDotPlane -> 1), while keeping in-plane filaments exact.
  const effPlane = Math.max(inPlane, 0.85);
  return CORD_CM / (CORD_CM + 2 * sliceHalfWidthCm * effPlane);
}
/**
 * Alignment of a cord's interface echo with the beam: a cylinder reflects back along its surface normal, which is
 * radial, so the echo is strongest with the beam across the cord and none with the beam along it — the sine of the angle
 * between beam and axis, in place of the |n·beam| of a flat interface.
 */
export function cordAlignment(axisDotBeam: number): number {
  return Math.sqrt(Math.max(0, 1 - axisDotBeam * axisDotBeam));
}
/** Pressure reflection coefficient of a plane interface between two impedances. */
export function interfaceReflection(z1: number, z2: number): number {
  return Math.abs(z1 - z2) / (z1 + z2);
}
/**
 * An interface echo against tissue of impedance `zBacking` over the same tissue's echo against lung, the interface the
 * specular scale of 1.0 stands for (decision 333): the ratio of their pressure reflection coefficients.
 */
export function echoOverLung(z: number, zBacking: number, zLung: number): number {
  return Math.min(1, interfaceReflection(z, zBacking) / interfaceReflection(z, zLung));
}
/** Blood gives this fibrous insertion a stronger soft-tissue interface than muscle or leaflet.
 * Keep that upper bound on its coherent echo. Calcium contributes its own backscatter and shadow. */
export const MITRAL_ANNULUS_BLOOD_SPECULAR = echoOverLung(
  TISSUE_IMPEDANCE_MRAYL[Tissue.Fibrous]!,
  TISSUE_IMPEDANCE_MRAYL[Tissue.Blood]!,
  TISSUE_IMPEDANCE_MRAYL[Tissue.Lung]!,
);
/** Soft-collagen angular response fades as the case mineralization increases.
 * Local deposits and the diffuse contribution of occupied tissue are handled separately. */
export function softMitralAnnulusShare(calcification: number): number {
  return 1 - Math.min(1, Math.max(0, calcification / MITRAL_SOFT_ANNULUS_CALC_THRESHOLD));
}
/** Basal leaflet share. Material distance is measured along the fibre from its hinge.
 * Blend across the existing ring radius, then taper over the proximal centimetre of the leaflet. */
export function mitralInsertionShare(distanceCm: number): number {
  const basal = 1 - smoothstep(0, 1, distanceCm);
  return basal * smoothstep(-MITRAL_ANNULUS_RADIUS_CM, MITRAL_ANNULUS_RADIUS_CM, distanceCm);
}
/** Fibromuscular insertion at the surface, dense collagen towards the core of the ring.
 * The signed distance comes from the analytic tube or the registered volume. */
export function mitralAnnulusBackscatter(sdf: number, muscle: number, fibrous: number): number {
  const core = Math.min(1, Math.max(0, -sdf / MITRAL_ANNULUS_RADIUS_CM));
  return muscle + core * (fibrous - muscle);
}
/**
 * Fraction of the slice a membrane fills: 1 when it stands across the plane (|n·N| = 0) and its thickness over the
 * slice thickness (2 × half width) when it lies in the plane.
 */
export function membraneWeight(normalDotPlane: number, sliceHalfWidthCm: number): number {
  const along = Math.abs(normalDotPlane);
  return MEMBRANE_CM / (MEMBRANE_CM + 2 * sliceHalfWidthCm * along);
}

/** Normal CDF (Abramowitz & Stegun 26.2.17, absolute error < 8e-8).
 * Use the same polynomial and the same tails on WebGL2, which lacks erf. */
export function sheetCdf(x: number): number {
  if (x === 0) return 0.5;
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const series = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const tail = 0.3989422804014327 * Math.exp(-0.5 * x * x) * series;
  return x < 0 ? tail : 1 - tail;
}

/** Probability mass between the two faces, in cm. d is measured from the mid-surface. */
export function membraneOccupancy(d: number, h: number, sigmaN: number): number {
  if (h <= 0) return 0;
  const inv = 1 / Math.max(1e-6, sigmaN);
  const offset = Math.abs(d);
  return Math.max(0, Math.min(1, sheetCdf((0.5 * h - offset) * inv) - sheetCdf((-0.5 * h - offset) * inv)));
}

/** The later PSF already spreads the axial/lateral taps. Include just the
 * unresolved interval inside each tap (variance pitch²/12), plus the lens
 * along the unsampled dimension. Side taps receive a local elevation interval. */
export function membraneSigma(ne: number, nb: number, dr: number, dl: number, elevSigma: number): number {
  const lateral2 = Math.max(0, 1 - nb * nb - ne * ne);
  const subcell = (nb * nb * dr * dr + lateral2 * dl * dl) / 12;
  return Math.sqrt(subcell + ne * ne * elevSigma * elevSigma);
}

/** Opposite reflection polarities: |1 − exp(i·2kΔr)|²/2 averaged
 * over a Gaussian receive band (rms fractional bandwidth 0.25). The
 * resolved limit is unity, preserving the single-interface calibration. */
export function membraneFaceGain(deltaR: number, k: number): number {
  const phase = 2 * k * deltaR;
  // 1 − a cos φ = (1 − a) + 2a sin²(φ/2). Evaluating the difference
  // directly loses the near-null return in float32. Range-reduce the
  // half phase modulo π and use the same odd series on both backends.
  if (Math.abs(phase) >= 36) return 1;
  const pi = 3.141592653589793;
  const x = 0.5 * phase - pi * Math.floor(0.5 + 0.5 * phase / pi);
  const z = x * x;
  const sine = x * (1 + z * (-1 / 6 + z * (1 / 120 + z * (-1 / 5040 +
    z * (1 / 362880 + z * (-1 / 39916800 + z / 6227020800))))));
  const u = phase * phase / 32;
  const a = Math.exp(-u);
  const loss = u < 0.01 ? u * (1 - u * (0.5 - u * (1 / 6 - u / 24))) : 1 - a;
  return Math.sqrt(Math.max(0, loss + 2 * a * sine * sine));
}

/** A cylinder intercepts a chord of its circular section. Finite elevation
 * limits how much of the projected fibre can scatter into a single line. */
export function cordOccupancy(sdf: number, diameter: number, ne: number, elevSigma: number): number {
  const radius = 0.5 * diameter;
  const offset = Math.max(0, radius + sdf);
  const section = 2 * Math.sqrt(Math.max(0, radius * radius - offset * offset));
  const excursion = elevSigma * ne;
  // Project length onto the slice, then reduce it by the ratio of
  // diameter to the elevation-broadened diameter (both in cm).
  const projected = Math.sqrt(Math.max(0, 1 - ne * ne) * diameter * diameter /
    Math.max(1e-12, diameter * diameter + excursion * excursion));
  return projected * membraneOccupancy(0, section, elevSigma);
}

/** Broadside return of a short collagen cylinder. The axial integral of a
 * Gaussian packet of tangent scatterers (one quarter wavelength rms,
 * bounded by the local radius) is exp(−2(k σ t·b)²). */
export function cordAngularGain(nb: number, diameter: number, k: number): number {
  const along = Math.min(1, Math.abs(nb));
  const phase = Math.min(1.5707963267948966, 0.5 * Math.abs(k * diameter)) * along;
  return (1 - along * along) * Math.exp(-2 * phase * phase);
}

/** Unresolved collagen power. P is the sample relative to the papillary
 * endpoint, D is the finite segment, both in beam (axial, lateral, elevation)
 * coordinates. Project before finding the closest point: a 3-D SDF alone
 * cannot distinguish a missed scan line from a cord just outside the plane.
 * Integrate an equal-area square approximation of the circular section over
 * the lens and over the unsampled pitch transverse to the projected fibre.
 * The axial/lateral PSF acts later. Steep crossings have little coherent length. */
export function cordBeamPower(
  px: number, py: number, pz: number, dx: number, dy: number, dz: number,
  diameter: number, dr: number, dl: number, lens: number, k: number, contraction: number,
): number {
  const span = dx * dx + dy * dy;
  if (span < 1e-10 || diameter <= 0) return 0;
  const t = Math.min(1, Math.max(0, (px * dx + py * dy) / span));
  const rx = px - t * dx, ry = py - t * dy;
  const gap = Math.sqrt(rx * rx + ry * ry);
  // Match the projected cell variance with a uniform interval. Only its
  // intersection with the fibre contributes here; the PSF spreads it later.
  const pitch = Math.sqrt((dx * dx * dl * dl + dy * dy * dr * dr) / span);
  const width = 0.886226925452758 * diameter;
  const overlap = Math.min(Math.min(width, pitch), 0.5 * (width + pitch) - gap);
  if (overlap <= 0) return 0;
  const fill = (overlap / pitch) * membraneOccupancy(pz - t * dz, width, lens);
  const inv = 1 / Math.sqrt(span + dz * dz);
  const broadside = cordAngularGain(dx * inv, diameter, k);
  const slope = dz * inv * lens / diameter;
  // Collagen scatters throughout filling. Taper the longitudinal return
  // where a stem forks or a branch spreads into the leaflet. The broadside
  // packet adds coherently across its width (pressure proportional to fill),
  // while grazing scatter adds in power. Direct capsule echoes stay separate.
  const tension = smoothstep(0, 0.8, contraction);
  const grazing = (0.31 + 0.16 * tension) * (1 - 0.75 * smoothstep(0.65, 0.90, t));
  const directional = (0.31 + 0.23 * tension) * Math.sqrt(fill);
  const gain = (grazing + (directional - grazing) * broadside) * Math.exp(-21 * slope * slope * slope * slope);
  return fill * gain * gain;
}

/** A thin apposed leaflet occupies only part of the acquired cell. Project the elevational
 * beam width and both in-plane sampling pitches onto its physical surface normal. */
export function coaptationWeight(thickness: number, elevation: number, normalElevation: number,
  normalBeam: number, axialPitch: number, lateralPitch: number): number {
  const lateral = Math.sqrt(Math.max(0, 1 - normalElevation * normalElevation - normalBeam * normalBeam));
  const projected = elevation * Math.abs(normalElevation) + axialPitch * Math.abs(normalBeam) + lateralPitch * lateral;
  return thickness / (thickness + projected);
}
/**
 * Widest half-angle of the beam-attenuation window (rad): near the face the beam is wider than the sector. Until decision
 * 215 the cap was 24 lines, which gave the window a physical width that depended on the line grid — at 1 cm, 0.37 cm in
 * the low tier and 0.21 cm in the high one — so the edge of a rib crossed obliquely by the apical plane shadowed 13 dB
 * more in the high tier at the same path through bone. 0.208 rad is those 24 lines on the calibrated grid (high tier,
 * medium line density, 115 lines per radian), whose images do not change.
 */
export const BEAM_ATTEN_MAX_HALF_ANGLE_RAD = 0.208;
/** Lines the GPU window loop visits on either side: the cap above on the densest grid (high tier, high density: 34). */
export const BEAM_ATTEN_MAX_LINES = 36;
/** Half-width of the beam-attenuation window in lines at depth r (cm), for lines dTheta (rad) apart. */
export function beamAttenWindowLines(rCm: number, focusCm: number, dTheta: number): number {
  return Math.min(
    BEAM_ATTEN_MAX_LINES,
    Math.floor(BEAM_ATTEN_MAX_HALF_ANGLE_RAD / dTheta + 0.5),
    Math.floor(beamHalfWidthCm(rCm, focusCm) / Math.max(BEAM_ATTEN_MIN_ARC_CM, rCm * dTheta) + 0.5),
  );
}
/** Floor of the arc one line spans (cm), so the window at the apex sample stays finite. */
export const BEAM_ATTEN_MIN_ARC_CM = 1e-6;

/**
 * Peak-to-trough ventricular myocardial Cyclic Variation of Integrated Backscatter (dB; Mimbs/Miller/Pérez):
 * viable contracting myocardium peaks in end-diastole (+1.2 dB) and troughs in end-systole (-1.2 dB),
 * centered around 0 dB across the beat so mean myocardial brightness stays CAMUS-calibrated.
 * Akinetic/infarcted segments (`segMotion -> 0`) show blunted cyclic variation; atrial walls (`LaWall`, `RaWall`, `IAS`)
 * and pulmonary vein myocardial sleeves (`PulmonaryVein`) are excluded during ventricular systole.
 */
export const MYO_CVIB_DB = 2.4;
/**
 * Mottley–Miller CVIB longitudinal anisotropy retention factor (0..1):
 * CVIB peaks when the beam is perpendicular to the LV long axis (|dz| = 0, parasternal PLAX/PSAX -> 1.0× full 2.4 dB)
 * and attenuates smoothly along the long axis (|dz| -> 1, apical views -> 0.78× ≈ 1.87 dB) where systolic wall thickening
 * and helical fiber shear partially offset sarcomere backscatter drop.
 */
export const MYO_CVIB_APICAL_RETAIN = 0.78;
/**
 * Streeter–Waldman apical longitudinal cross-sheetlet dispersion backscatter (dB):
 * zero at perpendicular parasternal incidence (|dz| = 0, leaving PLAX/PSAX bit-identical), smoothly adding
 * modest cross-fiber dispersion along longitudinal apical LV walls (|dz| -> 1) so ED stays balanced while
 * Mottley–Miller anisotropic CVIB lifts apical ES walls without altering transmission, Doppler, or tutor limits.
 */
export const MYO_LONG_SHEET_DB = 0.65;

/** Directional weighting factor (MYO_CVIB_APICAL_RETAIN..1) for myocardial CVIB given heart-frame |beam · ez| = `longAxisCos`. */
export function myoCvibAniso(longAxisCos: number): number {
  const a = Math.abs(longAxisCos);
  const c = a > 0 ? (a < 1 ? a : 1) : 0;
  return 1 - (1 - MYO_CVIB_APICAL_RETAIN) * c * c;
}

/**
 * Finite-aperture diffraction recovery for atrial walls (`LaWall`, `RaWall`, `InteratrialSeptum`) shadowed behind
 * thick longitudinal ventricular myocardium in apical views (`|beam · ez| -> 1`):
 *  - Zero effect in PLAX/PSAX/subcostal (`c⁴` -> 0 for `|dz| <= 0.35`);
 *  - Zero effect inside true bone/rib/lung shadows (`transmission <= 0.0005` or `lungShare >= 0.25`);
 *  - Zero change to `frame.transmission`, blood cavities, Doppler sensitivity, or tutor gain/shadow fences;
 *  - Smoothly lifts only shadowed atrial walls (`transmission < softTransmission`) up to `ATRIAL_SHADOW_MAX_GAIN`.
 */
export const ATRIAL_SHADOW_EXP = 0.65;
export const ATRIAL_SHADOW_MAX_GAIN = 3.8;
export const ATRIAL_SHADOW_TR_MIN = 0.0005;
export const ATRIAL_SHADOW_TR_SPAN = 0.0007;
export const ATRIAL_SHADOW_LUNG_MAX = 0.25;

/**
 * Transverse blood-pool posterior acoustic enhancement damping for compact LV myocardium
 * (`LvWallSeptal`..`LvApex`) behind low-attenuation cardiac blood chambers (`transmission > softRef`
 * at transverse incidence `|beam · ez| -> 0` in PLAX/PSAX):
 *  - Exact `1.0` when `transmission <= softRef`, `softRef <= 0`, or NaN;
 *  - Vanishes smoothly along the LV long axis (`(1 - c²)² -> 0`), keeping apical views (A4C/A2C/A3C/A5C)
 *    and CAMUS calibration bit-identical;
 *  - Leaves `frame.transmission`, blood cavities, `Pericardium`/`PosteriorMediastinum` (effusion enhancement),
 *    Doppler sensitivity, and tutor shadow limits untouched;
 *  - Models finite-aperture harmonic buildup deficit in low-B/A blood and dynamic receive apodization so the
 *    parasternal inferolateral/posterior wall stays balanced with the anteroseptal wall without hyperechoic blowout.
 */
export const LV_BLOOD_ENHANCE_EXP = 0.95;
export const LV_BLOOD_ENHANCE_MIN_GAIN = 0.35;

/**
 * Transverse blood-pool enhancement damping for posterior pericardial/mediastinal/pleural structures
 * (`Pericardium`, `PericardialFat`, `PosteriorMediastinum`, `DescendingAorta`, and cardiac-backed `Lung`
 * pleural entry + reverberations) traversed behind low-attenuation intracardiac blood chambers (`wall > 0`
 * and NO prior serous `Tissue.Fluid`) across the parasternal sector (`|dz| <= 0.55` via C¹ smoothstep on `[0.55, 0.87]`):
 *  - Exact `1.0` when `transmission <= softRef`, `softRef <= 0`, or NaN;
 *  - Smoothly vanishes to exact `1.0` for apical views (`|dz| >= 0.87`) so apical CAMUS & MobileEchoUNet calibration stay bit-identical;
 *  - Skipped by callers whenever serous `Tissue.Fluid` (`PericardialEffusion`) lies along the ray, so genuine
 *    posterior acoustic enhancement behind pericardial effusion remains physically intact;
 *  - Leaves `frame.transmission`, intracardiac blood cavities, Doppler sensitivity, and anterior lung curtains untouched.
 */
export const PERI_BLOOD_ENHANCE_EXP = 1.05;
export const PERI_BLOOD_ENHANCE_MIN_GAIN = 0.2;
/**
 * Soft saturation ceiling for posterior acoustic enhancement behind long serous fluid paths (tamponade A2C):
 * keeps full diagnostic fluid enhancement up to `EFFUSION_ENHANCE_KNEE` (4.2x, preserving PLAX/PSAX-PM tamponade
 * enhancement verbatim) and softly compresses extreme longitudinal effusion ratios (14–23x in A2C) so the parietal
 * pericardium and diaphragm stay readable rather than clipping solid white.
 */
export const EFFUSION_ENHANCE_KNEE = 4.2;
export const EFFUSION_ENHANCE_SLOPE = 0.28;

/** At long range only part of the blood-column enhancement remains coherent.
 * Retain half the excess dB on the coherent portion of an axial, dry ray.
 * The pleural line is coherent, the wall and fat also scatter diffusely. */
export function retroAtrialGain(t: number, soft: number, longAxisCos: number, rCm: number, coherentShare: number): number {
  if (!(t > soft && soft > 0)) return 1;
  const axial = smoothstep(0.97, 0.99, Math.abs(longAxisCos));
  return 1 + (Math.sqrt(soft / t) - 1) * coherentShare * axial * smoothstep(11.5, 13.5, rCm);
}

/** Apical myocardial-shadow echo recovery gain for atrial walls/IAS (>= 1.0; exact 1.0 outside apical myo shadow). */
export function atrialMyoShadowGain(
  transmission: number,
  softTransmission: number,
  longAxisCos: number,
  lungShare: number,
  membraneGain: number,
): number {
  if (
    !(transmission > ATRIAL_SHADOW_TR_MIN) ||
    !(softTransmission > transmission) ||
    !(lungShare < ATRIAL_SHADOW_LUNG_MAX)
  ) {
    return 1;
  }
  const a = Math.abs(longAxisCos);
  const c = a > 0 ? (a < 1 ? a : 1) : 0;
  // An end-on beam straddles the thick ventricular wall and neighbouring
  // blood column. Allow the recovered pressure to approach the soft-tissue
  // reference, still subject to the same rib, lung and maximum-gain limits.
  const endOn = smoothstep(0.85, 0.98, c);
  const apical = endOn + (1 - endOn) * c * c * c * c;
  if (apical <= 0) return 1;
  const tGate = Math.min(1, (transmission - ATRIAL_SHADOW_TR_MIN) / ATRIAL_SHADOW_TR_SPAN);
  const smoothGate = tGate * tGate * (3 - 2 * tGate);
  const lungGate = 1 - Math.max(0, lungShare) / ATRIAL_SHADOW_LUNG_MAX;
  const power = ATRIAL_SHADOW_EXP + (1 - ATRIAL_SHADOW_EXP) * endOn;
  const raw = Math.min(ATRIAL_SHADOW_MAX_GAIN, Math.pow(softTransmission / transmission, power));
  // A neighbouring blood path cannot recover the full muscular pressure
  // from the poorly insonated membrane. Keep the through-path unchanged.
  return 1 + (raw - 1) * apical * smoothGate * lungGate * membraneGain;
}

/** Transverse blood-pool enhancement damping for compact LV myocardium (<= 1.0; exact 1.0 outside transverse enhancement). */
export function lvBloodEnhanceGain(
  transmission: number,
  softRef: number,
  longAxisCos: number,
): number {
  if (!(transmission > softRef) || !(softRef > 0)) return 1;
  const a = Math.abs(longAxisCos);
  if (!(a >= 0)) return 1;
  const c = a < 1 ? a : 1;
  const t = 1 - c * c;
  const trans = t * t;
  if (trans <= 0) return 1;
  const raw = Math.max(
    LV_BLOOD_ENHANCE_MIN_GAIN,
    Math.pow(softRef / transmission, LV_BLOOD_ENHANCE_EXP),
  );
  return 1 + (raw - 1) * trans;
}

/** Complement to transverse recovery for B-mode. A long blood column has
 * less attenuation but weaker harmonic buildup than the soft reference.
 * For nearly parallel rays the beam straddles muscle and blood over much
 * of its path. Bound both the bright and dim excursions relative to a
 * mixed path. Reject shadowed rays before this correction and apply the
 * mineral loss independently, leaving Doppler propagation untouched. */
export function lvLongitudinalGain(transmission: number, softRef: number, longAxisCos: number): number {
  if (!(transmission > 0) || !(softRef > 0)) return 1;
  const axial = smoothstep(0.71, 0.95, Math.abs(longAxisCos));
  // Fourth-order soft knee. At full axial alignment the pressure increases
  // monotonically towards 1.86 / 2.75 of the soft-reference pressure.
  const x = 2.75 * transmission / softRef;
  const correction = 1.86 / Math.sqrt(Math.sqrt(1 + x * x * x * x));
  const keep = smoothstep(0.001, 0.004, transmission);
  return 1 + keep * axial * (correction - 1);
}

/** Transverse blood-pool enhancement damping for posterior pericardium/pleura/desc-Ao (<= 1.0; exact 1.0 outside enhancement). */
export function periBloodEnhanceGain(
  transmission: number,
  softRef: number,
  longAxisCos: number,
): number {
  if (!(transmission > softRef) || !(softRef > 0)) return 1;
  const a = Math.abs(longAxisCos);
  if (!(a >= 0)) return 1;
  // Full transverse damping across the entire PLAX/PSAX sector (|dz| <= 0.55, including behind LA & DescAo),
  // C¹-smoothly tapering to 0 across [0.55, 0.87] so apical views & CAMUS/AI calibration remain bit-identical.
  const u = Math.max(0, Math.min(1, (a - 0.55) / 0.32));
  const trans = 1 - u * u * (3 - 2 * u);
  if (trans <= 0) return 1;
  const raw = Math.max(
    PERI_BLOOD_ENHANCE_MIN_GAIN,
    Math.pow(softRef / transmission, PERI_BLOOD_ENHANCE_EXP),
  );
  return 1 + (raw - 1) * trans;
}

/**
 * Transverse blood-pool + far-field diffraction damping for the coherent cardiac-backed pleural line
 * (`wall > 0`, `!seenFluid`): combines `periBloodEnhanceGain` with focus-normalized far-field `focusingGain(r, focus)`
 * (`r > focus`) across PLAX/PSAX (`|dz| <= 0.55`) so deep pleura behind the LA & descending aorta sheds its
 * phantom far-field boost continuously at any focus setting while apical views (`|dz| >= 0.87`) stay exact `1.0`.
 */
export function pleuralBloodEnhanceGain(
  transmission: number,
  softRef: number,
  longAxisCos: number,
  rCm: number,
  focusCm: number,
): number {
  const a = Math.abs(longAxisCos);
  if (!(a >= 0)) return 1;
  const u = Math.max(0, Math.min(1, (a - 0.55) / 0.32));
  const trans = 1 - u * u * (3 - 2 * u);
  if (trans <= 0) return 1;
  const farF =
    rCm > focusCm && focusCm > 0
      ? Math.min(1, focusingGain(rCm, focusCm) / Math.max(1e-6, focusingGain(focusCm, focusCm)))
      : 1;
  const focusTerm = 1 + (farF - 1) * trans;
  return periBloodEnhanceGain(transmission, softRef, longAxisCos) * focusTerm;
}

/**
 * Soft saturation cap for extreme longitudinal fluid-path posterior enhancement (`seenFluid` rays).
 * Exact `1.0` up to `EFFUSION_ENHANCE_KNEE` (leaving PLAX/PSAX-PM tamponade enhancement untouched);
 * softly compresses extreme >4.2x longitudinal effusion columns (e.g. A2C 8 cm effusion path) so
 * parietal pericardium, diaphragm, and liver retain clinical contrast. Mirrored in `glslGenerated.ts`.
 */
export function effusionEnhanceCap(transmission: number, softRef: number): number {
  if (!(transmission > 0) || !(softRef > 0)) return 1;
  const ratio = transmission / softRef;
  if (!(ratio > EFFUSION_ENHANCE_KNEE)) return 1;
  return Math.pow(EFFUSION_ENHANCE_KNEE / ratio, 1 - EFFUSION_ENHANCE_SLOPE);
}

/** Longitudinal cross-sheetlet dispersion backscatter gain on compact LV myocardium (1.0 at |dz|=0). */
export function lvApicalSheetGain(longAxisCos: number): number {
  const a = Math.abs(longAxisCos);
  const c = a > 0 ? (a < 1 ? a : 1) : 0;
  return Math.pow(10, (MYO_LONG_SHEET_DB * c * c) / 20);
}

/** Linear amplitude multiplier from myocardial CVIB given cardiac contraction (0..1) and local wall motion (0..1). */
export function myoCvibGain(contraction: number, segMotion: number): number {
  const c = Math.max(0, Math.min(1, contraction));
  const m = Math.max(0, Math.min(1, segMotion));
  const db = MYO_CVIB_DB * (0.5 - c) * m;
  return Math.pow(10, db / 20);
}

/**
 * Lateral edge refraction shadowing (Szabo §3.6; Kremkau): rays grazing a curved acoustic-speed boundary
 * (vessel wall/blood, fibrous annulus/blood, epicardial fat/pericardium/myocardium) diverge laterally over the
 * tangent arc, casting a subtle 2–4 dB distal edge shadow that multi-angle spatial compounding partially fills in.
 */
export const REFRACT_EDGE_NP_PER_CM = 7.5;
export const REFRACT_MAX_DELTA = 0.16;
export const REFRACT_COMP_SUPPRESS = 0.5;
// The shared transmit aperture retains its calibrated angular spread. Steering
// B-mode receive looks must not change the fundamental Doppler packet (T11).
export const TX_APERTURE_SPREAD = 0.4;
/** Physical saturation ceiling (Np; 0.46 Np ≈ 4.0 dB at comp=0, halved at comp=1) for one grazing interface. */
export const REFRACT_MAX_TOTAL_NP = 0.46;
/** Relaxation rate (Np/cm) of the per-interface refractive budget across non-grazing homogeneous tissue. */
export const REFRACT_DECAY_NP_PER_CM = 0.16;

/** Relative acoustic wave speed (km/s) for soft/collagenous refracting tissues; 0 for non-refracting or shadowed classes. */
export function tissueSpeedRel(tissue: number): number {
  if (tissue === Tissue.Fat) return 1.45;
  if (tissue === Tissue.Fluid) return 1.48;
  if (tissue === Tissue.Blood) return 1.57;
  if (tissue === Tissue.Myocardium) return 1.59;
  if (tissue === Tissue.Muscle || tissue === Tissue.Liver || tissue === Tissue.Skin) return 1.58;
  if (
    tissue === Tissue.VesselWall ||
    tissue === Tissue.Pericardium ||
    tissue === Tissue.Fibrous ||
    tissue === Tissue.Cartilage
  )
    return 1.65;
  return 0;
}

/** Per-sample refractive divergence loss (Np) when a scanline grazes a lateral wave-speed transition. */
export function refractionEdgeLossNp(
  tCur: number,
  tLeft: number,
  tRight: number,
  drCm: number,
  spatialCompound: number,
): number {
  const c0 = tissueSpeedRel(tCur);
  if (c0 <= 0) return 0;
  const cL = tissueSpeedRel(tLeft);
  const cR = tissueSpeedRel(tRight);
  const dL = cL > 0 ? Math.abs(c0 - cL) : 0;
  const dR = cR > 0 ? Math.abs(c0 - cR) : 0;
  const dc = Math.min(REFRACT_MAX_DELTA, Math.max(dL, dR));
  if (dc <= 0) return 0;
  const comp = Math.max(0, Math.min(1, spatialCompound));
  return REFRACT_EDGE_NP_PER_CM * dc * drCm * (1 - REFRACT_COMP_SUPPRESS * comp);
}

/**
 * Sub-frame valve leaflet motion softening during rapid opening/closing snaps in 2D B-mode:
 * phase cancellation softens the coherent specular glint while adding diffuse broadening and a short axial motion trail.
 */
export const VALVE_SNAP_SPEC_DROP = 0.38;
export const VALVE_SNAP_DIFFUSE_BOOST = 0.22;
export const VALVE_SNAP_TRAIL_GAIN = 0.24;

export function valveSnapTrail(tissue: number, snap: number, specular: number): number {
  return tissue === Tissue.Valve && snap > 0 ? VALVE_SNAP_TRAIL_GAIN * snap * specular : 0;
}

/** Transducer piezoelectric ring-down in the near field: exponentially damped concentric arcs fading to 0 at RINGDOWN_CM. */
export const RINGDOWN_CM = 0.95;
export const RINGDOWN_GAIN = 0.15;
export const RINGDOWN_DECAY_CM = 0.34;
export const RINGDOWN_PERIOD_CM = 0.24;
/** THI suppression & lateral array-edge apodization of near-field piezoelectric transducer ring-down. */
export const RINGDOWN_THI_SCALE = 0.96;
export const RINGDOWN_EDGE_TAPER = 0.45;

export function transducerRingdown(rCm: number): number {
  if (rCm < 0 || rCm >= RINGDOWN_CM) return 0;
  const fade = 1 - rCm / RINGDOWN_CM;
  const env = Math.exp(-rCm / RINGDOWN_DECAY_CM) * fade * fade;
  const wave = Math.cos((Math.PI * rCm) / RINGDOWN_PERIOD_CM);
  return RINGDOWN_GAIN * env * (0.28 + 0.72 * wave * wave);
}

/**
 * Near-field transducer ring-down modulation: harmonic bandpass suppression + lateral sector-edge apodization.
 * `lateralFrac` is normalized across sector lines `[-1, +1]` (clamped) for consistent 1:1 CPU↔WebGL2 edge taper.
 */
export function ringdownMod(harm: number, lateralFrac: number): number {
  const f = Math.min(1, Math.abs(lateralFrac));
  return (harm > 0.5 ? RINGDOWN_THI_SCALE : 1) * (1 - RINGDOWN_EDGE_TAPER * f * f);
}

/**
 * A-line pressure relative to one traversal of the measured two-way path. Reuse the
 * tissue integral (including bone and mineral) on each bounce, never the coupling,
 * receiver gain or aperture occlusion. The first reflection is a separate impulse.
 * At most two overlapping pulse envelopes contribute for a resolved pleural depth.
 */
export function pleuralMultiple(rCm: number, entryCm: number, pathT: number, coherence: number): number {
  if (entryCm <= 0 || rCm < 2 * entryCm - 4 * REVERB_WIDTH_CM) return 0;
  const reflection = REVERB_GAIN * Math.sqrt(Math.max(0, Math.min(1, coherence)));
  const roundTrip = REVERB_GAIN * REVERB_DECAY * Math.max(0, Math.min(1, pathT));
  if (roundTrip <= 0) return 0;
  const n = Math.max(2, Math.floor(rCm / entryCm));
  const u = (rCm - n * entryCm) / REVERB_WIDTH_CM;
  const v = (rCm - (n + 1) * entryCm) / REVERB_WIDTH_CM;
  return reflection * Math.pow(roundTrip, n - 1) * (Math.exp(-u * u) + roundTrip * Math.exp(-v * v));
}

/** The first echo comes from the measured crossing. Subsequent bounces
 * walk off the normal with steering, sampling neighbouring pleural facets.
 * Model a small cumulative shortening and loss of aperture overlap, both
 * correlated with the chest-wall phase screen. A normal ray through a
 * uniform window recovers the reference train exactly. */
export function pleuralApertureEcho(
  rCm: number, entryCm: number, pathT: number, coherence: number, sinTheta: number, screenIm: number,
): number {
  const oblique = Math.min(1, sinTheta * sinTheta);
  const walk = oblique * (1 - 0.65 * Math.max(0, Math.min(1, coherence)));
  const rough = Math.min(1, Math.abs(screenIm));
  const extra = Math.max(0, rCm - entryCm);
  const shift = 0.085 * walk * (0.6 + rough) * extra * extra / Math.max(0.1, rCm);
  // A tilted, partially coherent facet spreads the returning bundle
  // laterally with range. Use a Gaussian overlap over a 2 cm aperture
  // on each extra traversal. Normal incidence and the primary echo
  // keep their original gain.
  const spread = 0.25 * entryCm * entryCm * oblique * (1 - Math.max(0, Math.min(1, coherence)));
  const overlap = Math.exp(-1.8 * walk - 1.2 * rough - spread);
  return pleuralMultiple(rCm + shift, entryCm, pathT * overlap, coherence);
}

/** At grazing incidence the footprint extends along the chest wall and
 * cardiophrenic fat before its centre reaches air. The superior mediastinal
 * sleeve also receives off-axis scatter from its lateral pleural reflections.
 * Restrict this path to the extracardiac structures bounding those recesses. */
export function pleuralSupport(structure: number, grazing: number): number {
  if (structure === Structure.SuperiorMediastinum) return 0.9;
  return structure === Structure.ChestWall || structure === Structure.PericardialFat ||
    structure === Structure.Diaphragm ? grazing : 0;
}

/** Delayed diffuse pressure, before coupling and receive directivity.
 * As the beam diverges, a widening footprint collects unresolved returns.
 * Adjacent interfaces contribute a shorter path (half the displayed range
 * in soft tissue). Cap both by the measured pressure to retain shadows.
 * These are effective scattering weights for the simulated aperture. */
export function pleuralRecessPressure(
  rCm: number, t: number, modulation: number, fAtten: number, coverage: number, notchCm: number,
): number {
  const soft = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * rCm);
  // On strong paths the resolved pleural multiples already carry the
  // late energy. Avoid counting it a second time as diffuse scatter.
  const weak = 1 - smoothstep(0.006, 0.016, t);
  // A displaced lingula leaves a shorter air column. Redistribute
  // multiple scattering toward shorter delays as the notch widens.
  const displaced = smoothstep(0, 1, notchCm);
  const late = (0.0035 + 0.0045 * displaced +
    (0.032 - 0.012 * displaced) * smoothstep(10.5, 14.5, rCm)) * soft * weak;
  const adjacent = (0.0027 - 0.0004 * displaced) * coverage * Math.sqrt(soft);
  return Math.min(Math.max(0, t), (late + adjacent) * (0.25 + modulation));
}

/** Weak, diffuse off-axis reverberation behind oblique pleura. Use the
 * correlated streamer field on weak paths along the lateral pleural
 * recess. Basal rays run along the recess and collect a longer tail.
 * Use entrance pressure before coupling. Mineral attenuation remains in t. */
export function pleuralHaze(
  rCm: number, entryCm: number, t: number, coherence: number, modulation: number, longAxisCos: number,
): number {
  const delay = rCm - entryCm;
  // Diffuse paths build up later along the oblique pleural recess.
  // Preserve the short-axis and directly basal codas.
  const axis = Math.abs(longAxisCos);
  const oblique = smoothstep(0.5, 0.75, axis) * (1 - smoothstep(0.87, 0.97, axis));
  const build = smoothstep(0.3 + 0.5 * oblique, 1.6 + 1.4 * oblique, delay) * (1 - smoothstep(11, 16, rCm));
  const rough = (1 - coherence) * smoothstep(0.2, 1.25, modulation);
  const weak = 1 - smoothstep(0.006, 0.016, t);
  const basal = 0.25 + 0.75 * smoothstep(0, 0.4, -longAxisCos);
  return 0.24 * weak * basal * build * rough / (1 + 120 * Math.max(0, t));
}

/** Late returns spend half their delay in bulk tissue. Limit their pressure
 * after that loss, and taper both diffuse returns over one decay length
 * in the far field. The primary and coherent multiples are separate. */
export function pleuralCoda(
  rCm: number, entryCm: number, early: number, modulation: number, attenFrequencyMHz: number,
): number {
  const d = rCm - entryCm;
  if (d <= 0) return 0;
  const path = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * attenFrequencyMHz * d);
  const late = 0.024 * Math.exp(-d / 6.5) * Math.min(2.5, modulation * modulation * Math.sqrt(path));
  const far = smoothstep(PLEURA_FAR_START_CM, PLEURA_FAR_START_CM + REVERB_DIFFUSE_DECAY_CM, rCm);
  return (1 - 0.9 * far) * (path * REVERB_DIFFUSE * Math.exp(-d / REVERB_DIFFUSE_DECAY_CM) * early + late);
}

/** Total pressure for a single ray before separating coherent and random-phase returns. */
export function pleuralReverberation(
  rCm: number, entryCm: number, transmission: number, modulation: number,
  coherence: number, attenFrequencyMHz: number,
): number {
  if (rCm <= entryCm) return 0;
  return transmission * (pleuralMultiple(rCm, entryCm, transmission, coherence) +
    pleuralCoda(rCm, entryCm, modulation, 0, attenFrequencyMHz));
}

export function heteroDb(tissue: number): number {
  return tissue === Tissue.Myocardium
    ? HETERO_DB_MYO
    : tissue === Tissue.Liver
      ? HETERO_DB_LIVER
      : tissue === Tissue.Muscle
        ? HETERO_DB_MUSCLE
        : tissue === Tissue.Fat
          ? HETERO_DB_FAT
          : 0;
}

/**
 * Every acoustic constant the GLSL passes read, by its GLSL name. `acousticDefinesGlsl` emits one `#define` per
 * entry, so a constant added here reaches the shader without editing a second list; `glslParity.test.ts` checks
 * that each define is used by some pass and that no numeric literal is written on both sides.
 */
export const ACOUSTIC_GLSL_CONSTANTS: Readonly<
  Record<string, number | readonly [number, number] | readonly [number, number, number]>
> = {
  SCATTER_FREQ,
  SCATTER_FREQ_RATIO,
  PHASOR_NORM,
  ...RECEIVER_CONSTANTS,
  LOOK_SHIFT_1: LOOK_SHIFT[1]!,
  GRAIN_GAIN,
  GRAIN_THRESHOLD,
  GRAIN_OFFSET,
  MEMBRANE_CM,
  CUSP_REFERENCE_CM,
  MITRAL_ANNULUS_RADIUS_CM,
  MITRAL_ANNULUS_CALCIUM_SHARE,
  MITRAL_ANNULUS_BLOOD_SPECULAR,
  CORD_CM,
  MYO_ANISO_FLOOR,
  MYO_POWER_Q,
  MYO_CARRIER_HALF_CM,
  MYO_CELL_CM,
  MYO_TAP_STEP,
  MYO_FIBRE_INNER,
  MYO_FIBRE_OUTER,
  MYO_SHEET_SIDE,
  MYO_KERNEL_NORM,
  MYO_DISORDER_FREQ,
  RV_SEPTAL_DIFFUSE_SHARE,
  RV_SEPTAL_DIFFUSE_DEPTH,
  RV_CROSS_FIBRE_POWER,
  MYO_ANISO_RADIAL_EPS,
  MYO_HELIX_ENDO_DEG,
  MYO_HELIX_EPI_DEG,
  MYO_CIRC_GRAZE_BLEND,
  MYO_CIRC_GRAZE_TARGET,
  HETERO_FREQ,
  HETERO_DB_MYO,
  HETERO_DB_LV_MYO,
  HETERO_DB_LIVER,
  HETERO_DB_MUSCLE,
  HETERO_DB_FAT,
  FASCIA_LAT_SCALE,
  FASCIA_DEPTH_SCALE,
  FAT_FASCIA_FREQ,
  FAT_FASCIA_DB,
  MUSCLE_FASCIA_DB,
  FAT_FASCIA_OFFSET,
  LIVER_FINE_FREQ,
  LIVER_FINE_DB,
  LIVER_LOBULAR_FREQ,
  LIVER_LOBULAR_DB,
  LIVER_GRAIN_SCALE,
  PORTAL_CUFF_DIFFUSE,
  SEPTAL_DISARRAY_FREQ,
  SEPTAL_GLINT_PER_DB,
  LIVER_FINE_OFFSET,
  MYO_FINE_FREQ,
  MYO_FINE_DB,
  MYO_FINE_OFFSET,
  MYO_MACRO_FREQ,
  MYO_MACRO_DB,
  MYO_MACRO_OFFSET,
  MYO_TRABEC_DEPTH,
  MYO_TRABEC_FREQ,
  MYO_TRABEC_DB,
  MYO_TRABEC_OFFSET,
  MYO_GRAIN_SCALE,
  MYO_GRAIN_DISARRAY_SCALE,
  MYO_SHEET_TANG_SCALE,
  MYO_SHEET_NORM_SCALE,
  MYO_DISARRAY_IB_MIN,
  MYO_DISARRAY_IB_FULL,
  HETERO_DB_CARDIAC_FIBROUS,
  FIBROUS_CENTRE_DB,
  RIGHT_WALL_DIFFUSE,
  RIGHT_WALL_OBLIQUE,
  ATRIAL_RMS_CM,
  IAS_RMS_CM,
  PERI_RMS_CM,
  PERI_LAMINAR_GAIN,
  DIAPHRAGM_LAMINAR_GAIN,
  RA_DIFFUSE_RMS,
  LA_DIFFUSE_RMS,
  ATRIAL_DIFFUSE_FLOOR,
  IAS_DIFFUSE_FLOOR,
  IAS_LAMINAR_GAIN,
  IAS_LOBE_WIDTH,
  LEAFLET_DIFFUSE_FLOOR,
  PERI_DIFFUSE_FLOOR,
  PERI_APEX_GAIN,
  PERI_ATRIAL_GAIN,
  GREAT_VESSEL_DIFFUSE_SCALE,
  GREAT_VESSEL_SPECULAR_SCALE,
  IVC_SPECULAR_SCALE,
  ARCH_BRANCH_DIFFUSE_SCALE,
  ARCH_BRANCH_SPECULAR_SCALE,
  GREAT_VESSEL_GRAZING_FLOOR,
  SUP_MEDIAST_FASCIA_SCALE,
  STERNOCOSTAL_ATTEN_DB,
  CRURAL_DIFFUSE_DB,
  DIAPHRAGM_DIFFUSE_SCALE,
  DIAPHRAGM_SPECULAR,
  CHORD_DIFFUSE_FLOOR,
  AV_GRAZING_DIFFUSE_BOOST,
  AV_CLOSED_GRAZING_FLOOR,
  MV_GRAZING_DIFFUSE_BOOST,
  MV_CLOSED_GRAZING_FLOOR,
  MV_POST_OPEN_ATTEN,
  TV_GRAZING_DIFFUSE_BOOST,
  PV_GRAZING_DIFFUSE_BOOST,
  HETERO_OFFSET,
  SPECULAR_GAIN,
  SPECULAR_WINDOW_MIN,
  SPECULAR_TENT_NORM,
  SPECULAR_SKIRT_SHARE,
  SPEC_TAIL_THRESHOLD,
  SPEC_TAIL_GAIN,
  CALC_TAIL_GAIN,
  SPEC_TAIL_DECAY_CM,
  REVERB_WIDTH_CM,
  REVERB_DECAY,
  REVERB_GAIN,
  REVERB_DIFFUSE,
  REVERB_DIFFUSE_DECAY_CM,
  LUNG_CLUTTER_DECAY_CM,
  REVERB_MOD_BASE,
  REVERB_MOD_AMP,
  REVERB_MOD_LINE_FREQ,
  REVERB_MOD_DEPTH_FREQ,
  REVERB_MOD_Z,
  REVERB_STREAM_ANGLE_FREQ,
  REVERB_STREAM_DEPTH_FREQ,
  REVERB_STREAM_Z,
  REVERB_STREAM_BASE,
  REVERB_STREAM_AMP,
  REVERB_PHASOR_LINE_FREQ,
  REVERB_PHASOR_RE_A_Z,
  REVERB_PHASOR_RE_B,
  REVERB_PHASOR_IM_A,
  REVERB_PHASOR_IM_B,
  PLEURA_BASE,
  PLEURA_AMP,
  PLEURA_DIFFUSE_FLOOR,
  PLEURA_SLOPE_WINDOW_CM,
  PLEURA_LINE_FREQ,
  PLEURA_DEPTH_FREQ,
  PLEURA_Z,
  PLEURA_FAR_START_CM,
  PLEURA_FAR_SPAN_CM,
  PLEURA_FAR_FLOOR,
  BLOOD_HARMONIC_SIGMA,
  SEC_GAIN,
  SEC_FREQ,
  SEC_DRIFT_X,
  SEC_DRIFT_Y,
  SEC_BASE_FLOOR,
  SEC_LAA_BOOST,
  SEC_ORIFICE_CLEAR,
  SEC_ORIFICE_SIGMA_CM,
  CALCIUM_GAIN,
  CALCIUM_BASE,
  CALCIUM_AMP,
  CALCIUM_FREQ,
  CALCIUM_FACET_FREQ,
  CALCIUM_OFFSET,
  ELEV_SIDE_WEIGHT_FUND,
  ELEV_SIDE_WEIGHT_THI,
  ELEV_SIDE_WEIGHT_THI_NEAR,
  ELEV_THI_RAMP_LO_CM,
  ELEV_THI_RAMP_HI_CM,
  PHASOR_RE_B,
  PHASOR_IM_A,
  PHASOR_IM_B,
  ATTEN_NP_PER_DB,
  SOFT_TISSUE_ATTEN_DB,
  CHEST_WALL_ATTEN_DB,
  CALCIUM_ATTEN_THRESHOLD,
  MITRAL_SOFT_ANNULUS_CALC_THRESHOLD,
  CALCIUM_ATTEN_DB,
  MINERAL_NP_PER_DB,
  HARMONIC_ATTEN_FACTOR,
  THI_COUPLING_PER_CM_MHZ,
  THI_RX_LEAKAGE,
  THI_RX_FLOOR,
  THI_RX_SENSITIVITY,
  TRANSMISSION_FLOOR,
  CLUTTER_MAX_CM,
  CLUTTER_DECAY_CM,
  CLUTTER_ARC_DECAY_CM,
  CLUTTER_THI_NEAR_SCALE,
  CLUTTER_HAZE_THI_CAP,
  CLUTTER_FUND_NEAR_SCALE,
  CLUTTER_ARC_FUND_GAIN,
  CLUTTER_ARC_THI_GAIN,
  CLUTTER_ARC_WIDTH,
  CLUTTER_BOUNCE_RATIO,
  CLUTTER_PATH_THI_CM,
  CLUTTER_BASE,
  CLUTTER_AMP,
  CLUTTER_MOD_FREQ,
  CLUTTER_MOD_LINE_FREQ,
  CLUTTER_MOD_DEPTH_FREQ,
  CLUTTER_WIN_ORIGIN_FREQ,
  CLUTTER_WIN_ANGLE_FREQ,
  CLUTTER_WIN_DEPTH,
  CLUTTER_WIN_OFFSET_Z,
  CLUTTER_HAZE,
  CLUTTER_HAZE_THI_LOSS,
  CLUTTER_FREQ,
  CLUTTER_LINE_FREQ,
  CLUTTER_RE_A_X,
  CLUTTER_RE_B,
  CLUTTER_IM_A,
  CLUTTER_IM_B,
  RINGDOWN_CM,
  RINGDOWN_GAIN,
  RINGDOWN_DECAY_CM,
  RINGDOWN_PERIOD_CM,
  RINGDOWN_THI_SCALE,
  RINGDOWN_EDGE_TAPER,
  FOCUS_HALF_APERTURE_MM,
  COMPOUND_STEER_RAD,
  FOCUS_HALF_ELEVATION_MM,
  FOCUS_WAIST_LATERAL_MM,
  FOCUS_WAIST_ELEVATION_MM,
  ELEVATION_FOCUS_CM,
  BEAM_ATTEN_MAX_HALF_ANGLE_RAD,
  BEAM_ATTEN_MAX_LINES,
  BEAM_ATTEN_MIN_ARC_CM,
  REFRACT_EDGE_NP_PER_CM,
  REFRACT_MAX_DELTA,
  REFRACT_COMP_SUPPRESS,
  TX_APERTURE_SPREAD,
  REFRACT_MAX_TOTAL_NP,
  REFRACT_DECAY_NP_PER_CM,
  VALVE_SNAP_SPEC_DROP,
  VALVE_SNAP_DIFFUSE_BOOST,
  VALVE_SNAP_TRAIL_GAIN,
  MYO_CVIB_DB,
  MYO_CVIB_APICAL_RETAIN,
  MYO_LONG_SHEET_DB,
  ATRIAL_SHADOW_EXP,
  ATRIAL_SHADOW_MAX_GAIN,
  ATRIAL_SHADOW_TR_MIN,
  ATRIAL_SHADOW_TR_SPAN,
  ATRIAL_SHADOW_LUNG_MAX,
  LV_BLOOD_ENHANCE_EXP,
  LV_BLOOD_ENHANCE_MIN_GAIN,
  PERI_BLOOD_ENHANCE_EXP,
  PERI_BLOOD_ENHANCE_MIN_GAIN,
  EFFUSION_ENHANCE_KNEE,
  EFFUSION_ENHANCE_SLOPE,
};

/** A number as a GLSL float literal (`1` → `1.0`, `1e-4` → `1e-4`). */
export function glslFloat(v: number): string {
  return Number.isInteger(v) ? `${v}.0` : `${v}`;
}

export function acousticDefinesGlsl(envelopeNorm: number): string {
  const lines = Object.entries(ACOUSTIC_GLSL_CONSTANTS).map(([name, v]) =>
    typeof v === 'number'
      ? `#define ${name} ${glslFloat(v)}`
      : `#define ${name} vec${v.length}(${v.map(glslFloat).join(', ')})`,
  );
  lines.push(`#define ENVELOPE_NORM ${glslFloat(envelopeNorm)}`);
  return lines.join('\n');
}
