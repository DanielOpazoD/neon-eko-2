import { smoothstep } from '@/core/vec3';
import {
  cardiacDiaphragmY,
  DESC_AORTA_R,
  DESC_AORTA_SLEEVE,
  DESC_AORTA_WALL,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  leftLungBorderX,
  liverDomeY,
  rightLungBorderX,
  skinZ,
  superiorMediastinumDistance,
  UNDERSIDE_FAT_CM,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';

/** Transition width and residual coherent return at the fitted fat support. */
export const FAT_SUPPORT_ECHO_BLEND_CM = 0.22;
export const FAT_SUPPORT_ECHO_MIN = 0.18;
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
 * The diaphragm fit extends a subcardiac fat support by UNDERSIDE_FAT_CM.
 * A lung entry along the end of that tolerance is a coarse mixed-tissue
 * transition. Its coherent return fades, while lung transmission and
 * diffuse reverberation still follow the classified tissue.
 */
export function lungBoundaryEchoWeight(t: ThoraxModel, x: number, y: number, z: number, recess = 0): number {
  const cuffEcho = Math.min(aorticCuffEchoWeight(t, x, y, z), superiorMediastinumEchoWeight(t, x, y, z));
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
