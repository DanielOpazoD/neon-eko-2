/**
 * Pulmonary veins (decision 143): two on each side of the left atrium, running towards the hila — laterally and a
 * little posteriorly, the superior pair also towards the roof — and not backwards. The left ostia sit on the lateral
 * wall behind the appendage (superior) and just posterior of it (inferior), the right ones at the posteromedial corner
 * behind the septum; the ostia ride on the atrial surface as it breathes. Veins that left the flat posterior wall
 * straight backwards lay in every long-axis plane (PLAX, A2C, A3C) and in none of the four-chamber ones, the
 * opposite of an examination. The classifier (`classify/atria.ts`), its GLSL mirror (`glslHeart.ts`) and the venous
 * flow sampler (`flowField.ts`) share this geometry.
 */

import { IAS_LEFT_FACE_CM, IAS_X } from './laGeometry';
import { smax } from './sdf';

/** Angle of each ostium on the atrial section, from the lateral (left) or medial (right) axis towards the posterior wall (rad). */
export const PV_LEFT_SUP_T = 0.0;
export const PV_LEFT_INF_T = 0.2;
export const PV_RIGHT_T = 0.5;
/** Minimum x offset (cm) of right pulmonary vein ostia relative to the interatrial septal face. */
export const PV_RIGHT_IAS_MIN_OFFSET_CM = 0.0;
/**
 * Clamps a right pulmonary vein's ostial x coordinate so dilated atria never place the ostium deep inside
 * the interatrial septum or right atrium while keeping the right superior PV visible in apical four-chamber.
 * Shared with GLSL (`glslGenerated.ts`).
 */
export function rightVeinOstiumX(laX: number, a: number, t: number, xMin: number): number {
  return Math.max(laX - a * Math.cos(t), xMin);
}
/**
 * The right inferior vein runs back toward the septum. Starting its centre
 * directly on the IAS lets the moving rim cross the lumen in systole.
 * Seat the ostium nearly one radius inside LA and ease into that limit
 * as the reservoir expands. Preserve the direction and length of the vein.
 */
export function rightInferiorVeinX(ox: number, septalFace: number): number {
  return smax(ox, septalFace + 0.39, 0.18);
}
/**
 * Height of the two pairs on the atrium (fraction of its half length; negative towards the roof). The inferior pair
 * rose from 0.35 to 0.25 in decision 330: with the atrium's posterior wall on the column the volume fit draws the body
 * shorter, and at 0.35 the left inferior vein's lumen lay 3-6 mm above the posterolateral mitral hinge at end-diastole
 * in four cases, crossing the base's column of `leftAtrialBase.test.ts`. No published distance from the inferior
 * ostia to the mitral annulus was found; the fraction is declared as an assumption.
 */
export const PV_SUP_Z = -0.55;
export const PV_INF_Z = 0.25;
/**
 * Course of each vein from its ostium to its distal end (cm, heart frame: x lateral, y anterior, z towards the apex), in
 * the order of `pulmonaryVeinSegment`: right superior, left superior, right inferior, left inferior. The right veins run
 * medially and backwards, the superior one towards the roof; the left inferior one laterally and a little backwards.
 * The left superior vein runs to the hilum laterally, upwards and a little backwards in the chest (torso (1.6, 0.9, -0.3)
 * cm in the normal case, 1.85 cm long), passing in front of the descending aorta (decision 213). PR 173 lowered its
 * course toward the apex from 1.55 to 0.35 cm (decision 338): it ran 30-38 degrees from the atlas mean and runs 2-17
 * now, in the twelve cases. Before that it ran forwards (torso (2.3, 0.4, 0.5) cm); it used to share the
 * course of the inferior one with a rise towards the roof, and in the chest that went 2.0 cm backwards to the depth of
 * the front of the vertebral body, through the place of the aorta: the heart frame's lateral and basal directions both
 * point backwards in the torso.
 * The right veins follow the four-chamber atlas (decision 322): the direction of each vessel where it was cut, the normal
 * of its border ring, averaged over twenty healthy hearts in the frame of the mitral centre, the LV apex and the tricuspid
 * centre (Rodero et al., PLoS Comput Biol 2021). The right superior vein ran 58° and the right inferior 61° from it,
 * beyond every atlas heart (spread at the 90th percentile 25° and 30°): the superior went backwards instead of forwards
 * behind the superior vena cava, the inferior level instead of towards the base. The left ones were within the atlas
 * (33° and 23°, at its 85th and 45th percentiles; the superior 14° since decision 338). Lengths unchanged then.
 */
/**
 * Analytic course adjustments (cm) for the superior pulmonary veins:
 * - RSPV (`i === 0`) shifts from negative heart x (`-1.49`) to positive heart x (`PV_RIGHT_SUP_X_ANALYTIC = 0.78`),
 *   giving a superior-posterior course clear of the SVC in A4C while interpolating linearly back to `PV_COURSE[0]`
 *   under moderate effusion (`compression` in `(0, 0.5)`) and staying exact under Rodero CT reference.
 * - LSPV (`i === 1`) stays less anterior (`PV_LEFT_SUP_Y_ANALYTIC`) so it clears behind LaWall in A4C.
 */
export const PV_RIGHT_SUP_X_ANALYTIC = 0.78;
export const PV_LEFT_SUP_Y_ANALYTIC = 0.25;
export const PV_COURSE: readonly number[] = [
  -1.49, 1.09, -1.45, 1.63, 0.81, 0.35, -1.0, -0.92, -1.8, 2.2, -0.5, 0.25,
];

/**
 * Course x-component (cm) of pulmonary vein `i`: keeps the right superior vein (`i === 0`) at the medial LA roof
 * (`PV_RIGHT_SUP_X_ANALYTIC`) clear of the SVC in analytic non-effusion hearts while returning identically to
 * `PV_COURSE[0]` (-1.49 cm) under Rodero CT reference (`atrialVolumeReference`) and effusion (`compression >= 0.5`).
 * Shared by `classify/atria.ts`, `pulmonaryVeinsFlow.ts`, and GLSL (`glslHeartChambers.ts` / `glslHeart.ts`).
 */
export function pulmonaryVeinCourseX(
  i: number,
  atrialVolumeReference = false,
  compression = 0,
): number {
  const baseX = PV_COURSE[3 * i]!;
  if (i !== 0 || atrialVolumeReference) return baseX;
  const effW = Math.min(1, Math.max(0, 2 * compression));
  return effW >= 1 ? baseX : PV_RIGHT_SUP_X_ANALYTIC + (baseX - PV_RIGHT_SUP_X_ANALYTIC) * effW;
}

/**
 * Course y-component (cm) of pulmonary vein `i`: keeps the left superior vein (`i === 1`) less anterior
 * (`PV_LEFT_SUP_Y_ANALYTIC`) in analytic non-effusion hearts while returning identically to `PV_COURSE[4]` (0.81 cm)
 * under Rodero CT reference (`atrialVolumeReference`) and moderate-to-severe effusion (`compression >= 0.5`).
 * Shared by `classify/atria.ts`, `pulmonaryVeinsFlow.ts`, and GLSL (`glslHeartChambers.ts` / `glslHeart.ts`).
 */
export function pulmonaryVeinCourseY(
  i: number,
  atrialVolumeReference = false,
  compression = 0,
): number {
  const baseY = PV_COURSE[3 * i + 1]!;
  if (i !== 1 || atrialVolumeReference) return baseY;
  const effW = Math.min(1, Math.max(0, 2 * compression));
  return effW >= 1 ? baseY : PV_LEFT_SUP_Y_ANALYTIC + (baseY - PV_LEFT_SUP_Y_ANALYTIC) * effW;
}
/** Farthest a vein reaches from its ostium (cm): the flow sampler's quick reject. */
export const PV_REACH = Math.max(
  ...[0, 1, 2, 3].map((i) =>
    Math.hypot(PV_COURSE[3 * i]!, PV_COURSE[3 * i + 1]!, PV_COURSE[3 * i + 2]!),
  ),
);
/** Lumen radius (cm); the wall adds PV_WALL_CM in the classifier. */
export const PV_RADIUS = 0.45;
/** Maximum radial flare at a pulmonary vein's junction with the atrial sleeve. */
export const PV_OSTIUM_FLARE_CM = 0.12;
/**
 * The veins' wall (cm, decision 370): thin, and near the ostia the left atrium's myocardial sleeve, so it scatters as
 * myocardium (0.21 at most, with its anisotropy) rather than as an artery's wall (0.55). With 1.2 mm of arterial wall
 * at 11-14 cm the beam filled the 9 mm lumen between two bright lines: the vein's blood read 108-138 of grey against the
 * left atrium's 69-91 in the normal case's four-chamber and great-vessel views, a grey tube where a vein is hard to find.
 */
export const PV_WALL_CM = 0.07;

/**
 * Ostium (o) and distal end (e) of vein `i` (0 right superior, 1 left superior, 2 right inferior, 3 left inferior),
 * written into `out` as [ox, oy, oz, ex, ey, ez] — no allocation, the classifier calls this per sample.
 * `bo` is the atrial radial scale of the moment, `czL`/`rzL` the centre and half length of the atrium along z.
 */
export function pulmonaryVeinSegment(
  i: number,
  la: { x: number; y: number; z: number },
  lr: { x: number; y: number; z: number },
  bo: number,
  czL: number,
  rzL: number,
  out: Float64Array,
  wall?: { nx: number; ny: number; nz: number; d: number },
  atrialVolumeReference = true,
  compression = 0,
  calibratingChambers = false,
): void {
  const sx = i % 2 === 0 ? -1 : 1;
  const sup = i < 2;
  const dzN = sup ? PV_SUP_Z : PV_INF_Z;
  const kz = Math.sqrt(1 - dzN * dzN); // radius of the atrial section at that height
  const t = sx > 0 ? (sup ? PV_LEFT_SUP_T : PV_LEFT_INF_T) : PV_RIGHT_T;
  const a = lr.x * bo * kz,
    b = lr.y * bo * kz;
  const oz = czL + dzN * rzL;
  let tt = t;
  if (wall && sx > 0) {
    // the left veins enter the posterior wall, which stands on the column (decision 330): an ostium the wall plane
    // would leave behind it turns forward along the atrial section, to PV_OSTIUM_AHEAD_CM in front of the plane
    // (decision 337; slid straight forward, it left the atrial surface and its mouth closed in the dilated atria)
    const C = wall.d - PV_OSTIUM_AHEAD_CM - wall.nx * la.x - wall.ny * la.y - wall.nz * oz;
    const P = wall.nx * a,
      Q = -wall.ny * b;
    if (P * Math.cos(t) + Q * Math.sin(t) > C) {
      const R = Math.hypot(P, Q);
      if (R > Math.abs(C)) tt = Math.atan2(Q, P) - Math.acos(C / R);
    }
  }
  let ox =
    sx < 0 && !atrialVolumeReference
      ? rightVeinOstiumX(la.x, a, tt, IAS_X + IAS_LEFT_FACE_CM + PV_RIGHT_IAS_MIN_OFFSET_CM)
      : la.x + sx * a * Math.cos(tt);
  if (i === 2 && !atrialVolumeReference && !calibratingChambers) {
    ox = rightInferiorVeinX(ox, IAS_X + IAS_LEFT_FACE_CM);
  }
  const oy = la.y - b * Math.sin(tt);
  out[0] = ox;
  out[1] = oy;
  out[2] = oz;
  out[3] = ox + pulmonaryVeinCourseX(i, atrialVolumeReference, compression);
  out[4] = oy + pulmonaryVeinCourseY(i, atrialVolumeReference, compression);
  out[5] = oz + PV_COURSE[3 * i + 2]!;
}
/**
 * How far (cm) in front of the posterior wall plane a left pulmonary vein's ostium lies at least (decision 330): the
 * vein's lumen radius, so the mouth opens in the cavity where the body is clipped against the column; moved farther
 * forward, the left inferior vein lay on the posterolateral hinge. The ostium reaches it by turning along the atrial
 * section (decision 337), not by sliding forward off the surface.
 */
export const PV_OSTIUM_AHEAD_CM = PV_RADIUS;
