import { sdCapsule, sdRoundCone, smin } from './sdf';

/**
 * The atrial appendages' geometry, read by the atria's classifier (classify/atria.ts, classify/atriaVessels.ts) and by
 * the pericardial sac, which holds them at their largest (classify/pericardium.ts). A leaf module: the sac's module is
 * imported by the atria's, which read its wall thicknesses when they load, so it cannot import theirs.
 */

interface Point3 {
  x: number;
  y: number;
  z: number;
}

/** The right atrial appendage (decisions 323, 388, 389): its tip from the aortic valve's centre and its radii (cm). */
export const RAA_TIP_FROM_AV: readonly [number, number, number] = [-2.35, 1.25, -1.55];
/** Legacy RAA tip preserved for `atrialVolumeReference` (Rodero CT atrial volume fit). */
export const RAA_TIP_FROM_AV_REF: readonly [number, number, number] = [-2.7, 1.6, -2.4];
export const RAA_BASE_R_CM = 0.72;
export const RAA_TIP_R_CM = 0.42;
/** Calibrated RAA radii (cm) preserved for `atrialVolumeReference` (Rodero CT atrial volume fit). */
export const RAA_BASE_R_REF_CM = 1.1;
export const RAA_TIP_R_REF_CM = 1.0;

/**
 * Distance (cm) to the right atrial appendage's lumen at radial scale `bo` (decision 323): a round cone from its base on
 * the atrium (`base`, an anchor) to its tip beside the aortic root, placed from the valve's centre `av`.
 */
export function rightAppendageLumen(
  base: Point3,
  av: Point3,
  bo: number,
  x: number,
  y: number,
  z: number,
  ref = false,
): number {
  const tip = ref ? RAA_TIP_FROM_AV_REF : RAA_TIP_FROM_AV;
  return sdRoundCone(
    x,
    y,
    z,
    base.x,
    base.y,
    base.z,
    av.x + tip[0],
    av.y + tip[1],
    av.z + tip[2],
    (ref ? RAA_BASE_R_REF_CM : RAA_BASE_R_CM) * bo,
    (ref ? RAA_TIP_R_REF_CM : RAA_TIP_R_CM) * bo,
  );
}

/**
 * Left atrial appendage origin and axis fractions in LA semi-axis units: anchored at √(0.72² + 0.48²) = 0.865 < 1.0
 * of the radial scale `bo` so the ostium remains open into the cavity throughout diastole even in dilated atria, while
 * angling anterolaterally (Rodero CT atlas x ∈ [0.75, 1.25]) clear of the A5C cut.
 */
export const LAA_BASE_X_FRAC = 0.72;
export const LAA_BASE_Y_FRAC = 0.48;
export const LAA_TIP_DX_FRAC = 0.45;
/** Analytic LAA lateral tip fraction keeping the conical pouch centered in the 61° A2C plane across ED & ES. */
export const LAA_TIP_DX_ANALYTIC_FRAC = 0.57;
export const LAA_TIP_DY_CM = 2.0;
/** Compact analytic LAA anterior reach (cm) keeping A5C clear while preserving an organic conical A2C appendage. */
export const LAA_TIP_DY_ANALYTIC_CM = 2.34;
/** Legacy LAA axial offsets (cm) relative to `czL`, placing the ostium right beside the anterior mitral annulus. */
export const LAA_BASE_Z_OFF_CM = 0.4;
export const LAA_TIP_Z_OFF_CM = 0.9;
/** Legacy uniform LAA capsule radius (cm) preserved for `atrialVolumeReference`. */
export const LAA_R_REF_CM = 0.55;
/** Anatomical analytic LAA profile (cm at `bo = 1`): smooth conical pouch tapering cleanly toward tip. */
export const LAA_BASE_R_CM = 0.74;
export const LAA_TIP_R_CM = 0.61;
/** Smooth-union fillet radius (cm) and LA-wall cutoff distance (cm) for the analytic LA↔LAA ostium shoulder. */
export const LAA_OSTIUM_BLEND_CM = 0.36;
export const LAA_OSTIUM_WALL_CUTOFF_CM = 0.44;

/**
 * Distance (cm) to the left atrial appendage's pouch at radial scale `bo`, its lobes adding `lobe` to the radius: a
 * capsule (reference) or ostium-flared round cone (analytic) on the anterolateral body of the atrium (centre `la`,
 * semi-axes `lr`, height of its centre `czL` now) pointing anteriorly (A2C/PSAX-AV). The lumen is lobed; the epicardium
 * and the sac read the smooth pouch (`lobe` 0).
 */
export function leftAppendageDistance(
  la: Point3,
  lr: Point3,
  czL: number,
  bo: number,
  lobe: number,
  x: number,
  y: number,
  z: number,
  ref = true,
  offset?: Float64Array,
): number {
  if (offset) offset[0] = 0;
  const x0 = la.x + lr.x * bo * LAA_BASE_X_FRAC;
  const y0 = la.y + lr.y * bo * LAA_BASE_Y_FRAC;
  if (ref) {
    return sdCapsule(
      x,
      y,
      z,
      x0,
      y0,
      czL + LAA_BASE_Z_OFF_CM,
      x0 + lr.x * LAA_TIP_DX_FRAC,
      y0 + LAA_TIP_DY_CM,
      czL + LAA_TIP_Z_OFF_CM,
      LAA_R_REF_CM * bo + lobe,
    );
  }
  const lateral = sdRoundCone(
    x,
    y,
    z,
    x0,
    y0,
    czL + LAA_BASE_Z_OFF_CM,
    x0 + lr.x * LAA_TIP_DX_ANALYTIC_FRAC,
    y0 + LAA_TIP_DY_ANALYTIC_CM,
    czL + LAA_TIP_Z_OFF_CM,
    LAA_BASE_R_CM * bo + lobe,
    LAA_TIP_R_CM * bo + lobe,
  );
  // With dilation the lateral lip moves with the chamber, while the
  // medial lip stays closer to the mitral hinge. The overlapping lobes
  // share a continuous mouth and taper with atrial emptying.
  // In a compact atrium the free lip splays laterally instead.
  const spread = bo * (
    Math.min(1.18, Math.max(0, 1.85 * (lr.x - 1.90))) - Math.max(0, 1.75 - lr.x) * 2
  );
  if (spread === 0) return lateral;
  const medial = sdRoundCone(
    x + spread, y, z, x0, y0, czL + LAA_BASE_Z_OFF_CM,
    x0 + lr.x * LAA_TIP_DX_ANALYTIC_FRAC, y0 + LAA_TIP_DY_ANALYTIC_CM, czL + LAA_TIP_Z_OFF_CM,
    LAA_BASE_R_CM * bo + lobe, LAA_TIP_R_CM * bo + lobe,
  );
  const blend = 0.82 * Math.abs(spread);
  if (offset) offset[0] = spread * Math.min(1, Math.max(0, 0.5 + 0.5 * (lateral - medial) / blend));
  return smin(lateral, medial, blend);
}
