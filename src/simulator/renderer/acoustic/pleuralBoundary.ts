import { smoothstep } from '@/core/vec3';
import {
  ANTERIOR_CORRIDOR_CM,
  cardiacDiaphragmY,
  DESC_AORTA_R,
  DESC_AORTA_SLEEVE,
  DESC_AORTA_WALL,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  leftLungBorderX,
  liverDomeY,
  rightLungBorderX,
  rightPleuralTurn,
  skinZ,
  superiorMediastinumDistance,
  UNDERSIDE_FAT_CM,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';

/** Transition width and residual coherent return at the fitted fat support. */
export const FAT_SUPPORT_ECHO_BLEND_CM = 0.22;
export const FAT_SUPPORT_ECHO_MIN = 0.195;
/** The lateral right extent, fitted elevation and depth that bound the cardiophrenic transition. */
export const RIGHT_PLEURAL_SUPPORT = {
  lateralRampCm: 0.65,
  lateralEndCm: [1.8, 2.8] as const,
  liftedDomeCm: [0.35, 1.25] as const,
  depthBehindWallCm: [3, 4.4] as const,
};
/** Residual coherent echo at the cranial extrapolation of the posterior aortic cuff. */
export const AORTIC_CUFF_ECHO_MIN = 0.16;
export const AORTIC_CUFF_HEIGHT_BLEND_CM = 0.78;
export const AORTIC_CUFF_REAR_BLEND_CM = 0.75;
export const AORTIC_CUFF_EDGE_BLEND = 0.28;
/** Residual coherent echo along the cranial lateral cylinder of the superior mediastinum (SSN seam). */
export const SUP_MED_ECHO_MIN = 0.14;
export const SUP_MED_Y_LO_CM = 8.0;
export const SUP_MED_Y_HI_CM = 9.2;
export const SUP_MED_EDGE_BLEND = 0.32;
/** Residual coherent echo at the synthetic anterior-corridor depth step inside the cardiac notch (A3C apex needle). */
export const CORRIDOR_ECHO_MIN = 0.14;
export const CORRIDOR_ECHO_EDGE_CM = 0.65;
export const CORRIDOR_ECHO_NOTCH_BLEND_CM = 0.45;
export const CORRIDOR_ECHO_Y_HI_CM = 3.2;

/** Partial-volume transitions where the fitted pleura abuts the caval and
 * pulmonary venous sleeves or the flat posterior limit of the aortic pad.
 * Suppress only their coherent return. The lumen, wall and shadow stay intact.
 * z is relative to the moving posterior column. */
export function retrocardiacEchoWeight(x: number, y: number, z: number): number {
  // Limit both transitions to the posterior mediastinum at atrial height.
  const posterior = smoothstep(8, 10, -z) * (1 - smoothstep(2.5, 4.2, y));
  const veins = smoothstep(-2, -0.5, y) * (1 - smoothstep(1.25, 1.65, Math.abs(x + 2.35)));
  const flank = smoothstep(0.85, 1.15, Math.abs(x - DESC_AORTA_X)) *
    (1 - smoothstep(1.36, 1.68, Math.abs(x - DESC_AORTA_X)));
  const pad = smoothstep(-3.2, -1.9, y) * flank * (1 - smoothstep(0.04, 0.48, Math.abs(z - DESC_AORTA_Z)));
  return 1 - 0.90 * posterior * Math.max(veins, pad);
}

function aorticCuffEchoWeight(t: ThoraxModel, x: number, y: number, z: number): number {
  const height = y - t.descAortaTopY;
  const rear = DESC_AORTA_Z + t.columnShiftCm - z;
  if (height <= 0 || rear <= 0) return 1;
  const radius = DESC_AORTA_R + DESC_AORTA_WALL + DESC_AORTA_SLEEVE;
  const dx = (x - DESC_AORTA_X) / radius;
  const dz = rear / radius;
  const edge = Math.abs(dx * dx + dz * dz - 1);
  const cuff = smoothstep(0, AORTIC_CUFF_HEIGHT_BLEND_CM, height) *
    smoothstep(0, AORTIC_CUFF_REAR_BLEND_CM, rear) * (1 - smoothstep(0, AORTIC_CUFF_EDGE_BLEND, edge));
  return 1 - (1 - AORTIC_CUFF_ECHO_MIN) * cuff;
}

function superiorMediastinumEchoWeight(t: ThoraxModel, x: number, y: number, z: number): number {
  if (y <= SUP_MED_Y_LO_CM) return 1;
  const edge = Math.abs(superiorMediastinumDistance(x, y, z - t.columnShiftCm));
  if (edge >= SUP_MED_EDGE_BLEND) return 1;
  const seam =
    smoothstep(SUP_MED_Y_LO_CM, SUP_MED_Y_HI_CM, y) *
    (1 - smoothstep(0, SUP_MED_EDGE_BLEND, edge));
  return 1 - (1 - SUP_MED_ECHO_MIN) * seam;
}

/**
 * Inside the cardiac notch (`notch > 0`), the anterior pericardial-fat corridor ends on a flat depth plane
 * (`depth = chestWall + ANTERIOR_CORRIDOR_CM`). In apical views (notably A3C at 10:30 o'clock), rays grazing
 * outside the apex hit that synthetic plane nearly perpendicularly and fired a blinding white diagonal needle
 * plus 2x/3x A-line harmonics. The fitted transitions below affect the
 * coherent return, preserving transmission and diffuse reverberation.
 */
function anteriorCorridorEchoWeight(t: ThoraxModel, x: number, y: number, z: number): number {
  if (y >= CORRIDOR_ECHO_Y_HI_CM) return 1;
  const depth = skinZ(t, x, y) - z;
  const behind = depth - t.chestWall;
  const gap = x - rightLungBorderX(t);
  const turn = rightPleuralTurn(y, behind);
  const notch = Math.min(leftLungBorderX(t, y) - x, gap + turn);
  // Model the diffuse fat/pleural transition at the turned right notch
  // as at the existing anterior corridor. A perfectly coherent mirror at
  // this fitted seam projects a spur well beyond the tricuspid hinges.
  const rim = 1 - smoothstep(0.04, 0.24, Math.abs(gap + turn));
  // Behind the atria, partial fat/pleura voxels decorrelate the specular
  // peak as the sac moves. Stay medial to the notch and above the
  // cardiophrenic recess, which has its own fitted contact below.
  const posterior = smoothstep(4, 7, behind) * smoothstep(0, 0.65, notch) *
    (1 - smoothstep(4, 7, Math.abs(x))) * smoothstep(-3.2, -1.9, y) * (1 - smoothstep(0.8, 1.9, y));
  const rightEcho = Math.min(1 - (1 - FAT_SUPPORT_ECHO_MIN) * rim * smoothstep(0, 0.018, turn),
    1 - 0.5 * posterior);
  if (notch <= 0) return rightEcho;
  const dist = Math.abs(depth - (t.chestWall + ANTERIOR_CORRIDOR_CM));
  if (dist >= CORRIDOR_ECHO_EDGE_CM) return rightEcho;
  const seam =
    smoothstep(0, CORRIDOR_ECHO_NOTCH_BLEND_CM, notch) *
    (1 - smoothstep(0, CORRIDOR_ECHO_EDGE_CM, dist)) *
    (1 - smoothstep(CORRIDOR_ECHO_Y_HI_CM - 1.0, CORRIDOR_ECHO_Y_HI_CM, y));
  return Math.min(rightEcho, 1 - (1 - CORRIDOR_ECHO_MIN) * seam);
}

/**
 * The diaphragm fit extends a subcardiac fat support by UNDERSIDE_FAT_CM.
 * A lung entry along the end of that tolerance (or a synthetic mediastinal/corridor seam)
 * is a coarse mixed-tissue transition: its coherent pleural line and mirror A-line multiples
 * fade, while lung transmission and diffuse reverberation still follow the classified tissue.
 */
export function lungBoundaryEchoWeight(t: ThoraxModel, x: number, y: number, z: number, recess = 0): number {
  const cuffEcho = Math.min(
    retrocardiacEchoWeight(x, y, z - t.columnShiftCm),
    aorticCuffEchoWeight(t, x, y, z),
    superiorMediastinumEchoWeight(t, x, y, z),
    anteriorCorridorEchoWeight(t, x, y, z),
  );
  const rightGap = rightLungBorderX(t) - x;
  const notchClearance = Math.min(leftLungBorderX(t, y) - x, -rightGap);
  const p = RIGHT_PLEURAL_SUPPORT;
  const behindWall = rightGap > 0 && rightGap < p.lateralEndCm[1] ? skinZ(t, x, y) - z - t.chestWall : 0;
  if (notchClearance <= 0 && behindWall <= p.depthBehindWallCm[0]) return cuffEcho;
  const residualFat = 1 - recess;
  const dome = liverDomeY(t, x, z);
  const contactY = cardiacDiaphragmY(t, x, z, dome);
  const marginClearance = y - contactY - UNDERSIDE_FAT_CM * residualFat;
  const blend = FAT_SUPPORT_ECHO_BLEND_CM;
  // The fitted right attachment continues lateral to the notch. Its raised soft-tissue limit
  // has a diffuse return, while the shallower chest-wall pleura still reflects coherently.
  const lateral = notchClearance > 0 ? smoothstep(0, blend, notchClearance) :
    smoothstep(0, p.lateralRampCm, rightGap) * (1 - smoothstep(...p.lateralEndCm, rightGap)) *
    smoothstep(...p.depthBehindWallCm, behindWall) * smoothstep(...p.liftedDomeCm, contactY - dome);
  const support = residualFat * lateral * (1 - smoothstep(0, blend, marginClearance));
  return Math.min(cuffEcho, 1 - (1 - FAT_SUPPORT_ECHO_MIN) * support);
}

/** The hit lies between sample centres. Keep the tissue map on its acquisition grid. */
export const PLEURAL_BISECTIONS = 8;
export const PLEURAL_NORMAL_STEP_CM = 0.04;
export const PLEURAL_NORMAL_RANGE_CM = 0.16;

export function refinePleuralRange(r: number, dr: number, isLung: (depth: number) => boolean): number {
  let lo = Math.max(0, r - dr);
  let hi = r;
  for (let i = 0; i < PLEURAL_BISECTIONS; i++) {
    const mid = (lo + hi) * 0.5;
    if (isLung(mid)) hi = mid;
    else lo = mid;
  }
  return (lo + hi) * 0.5;
}

/** |n·b| for a local range graph in the two transverse beam coordinates. */
export function pleuralNormalCos(lateralDelta: number, elevationDelta: number, span: number): number {
  return span / Math.sqrt(span * span + lateralDelta * lateralDelta + elevationDelta * elevationDelta);
}

/** Parallel offsets keep the estimate independent of line density, including at the sector edges.
 * A missing crossing saturates at the end of the local bracket (grazing incidence). */
export function pleuralIncidenceAt(
  range: number,
  isLung: (depth: number, lateral: number, elevation: number) => boolean,
): number {
  const h = PLEURAL_NORMAL_STEP_CM, d = PLEURAL_NORMAL_RANGE_CM;
  const at = (x: number, y: number) =>
    refinePleuralRange(range + d, 2 * d, r => isLung(r, x, y));
  return pleuralNormalCos(at(h, 0) - at(-h, 0), at(0, h) - at(0, -h), 2 * h);
}

/** Two-way PSF. Each Gaussian pressure pattern has its outer cell edge at two sigma. */
export function pleuralRayWeight(offset: number, halfLines: number): number {
  const u = offset / (Math.max(0, halfLines) + 0.5);
  return Math.exp(-4 * u * u);
}
