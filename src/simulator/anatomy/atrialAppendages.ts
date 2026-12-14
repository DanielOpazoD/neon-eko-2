import { sdCapsule, sdRoundCone } from './sdf';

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
export const RAA_TIP_FROM_AV: readonly [number, number, number] = [-2.7, 1.6, -2.4];
export const RAA_BASE_R_CM = 0.85;
export const RAA_TIP_R_CM = 0.55;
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
  return sdRoundCone(
    x,
    y,
    z,
    base.x,
    base.y,
    base.z,
    av.x + RAA_TIP_FROM_AV[0],
    av.y + RAA_TIP_FROM_AV[1],
    av.z + RAA_TIP_FROM_AV[2],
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
export const LAA_TIP_DY_CM = 2.0;

/**
 * Distance (cm) to the left atrial appendage's pouch at radial scale `bo`, its lobes adding `lobe` to the radius: a
 * capsule on the anterolateral body of the atrium (centre `la`, semi-axes `lr`, height of its centre `czL` now) pointing
 * anteriorly (A2C/PSAX-AV). The lumen is lobed; the epicardium and the sac read the smooth pouch (`lobe` 0).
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
): number {
  const x0 = la.x + lr.x * bo * LAA_BASE_X_FRAC;
  const y0 = la.y + lr.y * bo * LAA_BASE_Y_FRAC;
  return sdCapsule(
    x,
    y,
    z,
    x0,
    y0,
    czL + 0.4,
    x0 + lr.x * LAA_TIP_DX_FRAC,
    y0 + LAA_TIP_DY_CM,
    czL + 0.9,
    0.55 * bo + lobe,
  );
}
