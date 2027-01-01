import type { HeartModel, HeartPose } from './heartModel';
import { DESC_AORTA_R, descAortaScale } from './thoraxModel';
import {
  AORTIC_BRANCH_SUBSEGS,
  buildAorticArch,
  reconnectAscendingAorta,
  type AorticArchGeometry,
  type AorticPathPoint,
} from './aorticArch';
import {
  compileVascularTube,
  VASCULAR_JOIN_EPS_CM,
  vascularTubeDistance,
  type TubeDistance,
  type VascularTube,
} from './vascularTube';
import { Structure, Tissue, type TissueSample } from './tissue';
import { anchorsCached } from './anchors';
import type { Vec3 } from '@/core/vec3';

export const AORTIC_EXTENSION_WALL_CM = 0.2;
/** Thinner arterial wall (cm) on the three proximal supra-aortic branches (BCA, LCCA, LSA). */
export const AORTIC_BRANCH_WALL_CM = 0.13;
/** Smooth union at the branch ostia, at most 0.6 mm of extra lumen. */
export const AORTIC_OSTIUM_BLEND_CM = 0.24;
/** First segment index belonging to the three supra-aortic arch branches (16 ascending + 32 arch). */
export const AORTIC_ARCH_SEGMENTS_END = 48;
/** 16 ascending and 32 arch segments plus 3 smoothly curved sub-segments per supra-aortic trunk. */
export const AORTIC_EXTENSION_SEGMENTS = AORTIC_ARCH_SEGMENTS_END + 3 * AORTIC_BRANCH_SUBSEGS;
/** The first segments, the ascending aorta: the only ones the plane of the sinotubular junction bounds. */
export const AORTIC_ASCENDING_SEGMENTS = 16;
export interface AorticExtension {
  geometry: AorticArchGeometry;
  tube: VascularTube;
  structures: Uint8Array;
  joinAxis: Vec3;
}
/** Built once as part of the immutable acquisition pose: one anatomy for image, sampling and navigator. */
export function buildAorticExtension(
  heart: HeartModel,
  hp: Pick<HeartPose, 'zAnn' | 'swingX' | 'valves' | 'state'>,
): AorticExtension {
  const geometry = buildAorticArch(
    heart,
    hp,
    (heart.atrialVolumeReference || heart.calibratingChambers ? 1 : DESC_AORTA_R) * descAortaScale(heart, hp.state.aorticPressure),
    anchorsCached(heart),
    true,
  );
  return compileAorticExtension(geometry, anchorsCached(heart).avAxis,
    !heart.atrialVolumeReference && !heart.calibratingChambers);
}

export function registerAorticExtension(
  base: AorticExtension,
  inlet: AorticPathPoint,
  axis: Vec3,
): AorticExtension {
  return compileAorticExtension(reconnectAscendingAorta(base.geometry, inlet, axis), axis, !!base.tube.junction);
}

function compileAorticExtension(geometry: AorticArchGeometry, joinAxis: Vec3, blendOstia: boolean): AorticExtension {
  const paths = [geometry.arch, ...geometry.branches];
  const ids = [
    Structure.AorticArch,
    Structure.BrachiocephalicArtery,
    Structure.LeftCommonCarotid,
    Structure.LeftSubclavian,
  ];
  const structures = new Uint8Array(
    paths.flatMap((path, i) => Array<number>(path.length - 1).fill(ids[i]!)),
  );
  // The extra envelope allows the surrounding thorax to leave mediastinal tissue around the vessel.
  structures.fill(Structure.AscendingAorta, 0, AORTIC_ASCENDING_SEGMENTS);
  const tube = compileVascularTube(paths, AORTIC_EXTENSION_WALL_CM + 0.5);
  if (blendOstia) tube.junction = {
    firstBranch: AORTIC_ARCH_SEGMENTS_END,
    width: AORTIC_OSTIUM_BLEND_CM,
    parentWall: AORTIC_EXTENSION_WALL_CM,
    branchWall: AORTIC_BRANCH_WALL_CM,
  };
  return { geometry, tube, structures, joinAxis };
}

const distance: TubeDistance = { distance: Infinity, nx: 0, ny: 0, nz: 1, segment: -1 };
/** On a miss, sdf is reduced to the distance from the outer vessel wall, for the pleural envelope. */
export function classifyAorticExtension(
  a: AorticExtension,
  x: number,
  y: number,
  z: number,
  out: TissueSample,
): boolean {
  const start = a.geometry.arch[0]!.p,
    axis = a.joinAxis;
  if (!vascularTubeDistance(a.tube, x, y, z, distance)) return false;
  // below the sinotubular junction the root is the vessel: the plane through it perpendicular to the root bounds the
  // ascending segments. It bounded the whole course until the arch came down into the descending aorta below that
  // plane (decision 308), and then cut off the end of the arch.
  if (
    distance.segment < AORTIC_ASCENDING_SEGMENTS &&
    (x - start.x) * axis.x + (y - start.y) * axis.y + (z - start.z) * axis.z < -VASCULAR_JOIN_EPS_CM
  )
    return false;
  const d = distance.distance;
  const wallCm =
    distance.segment >= AORTIC_ARCH_SEGMENTS_END ? AORTIC_BRANCH_WALL_CM : AORTIC_EXTENSION_WALL_CM;
  const outer = a.tube.junction ? distance.outerDistance! : d - wallCm;
  if (outer >= 0) {
    out.sdf = Math.min(out.sdf, outer);
    return false;
  }
  out.tissue = d < 0 ? Tissue.Blood : Tissue.VesselWall;
  out.structure = a.structures[distance.segment]!;
  out.sdf = d < 0 ? d : -Math.min(d, -outer);
  const side = a.tube.junction && d >= 0 && d <= -outer ? -1 : 1;
  out.nx = side * distance.nx;
  out.ny = side * distance.ny;
  out.nz = side * distance.nz;
  out.mx = x;
  out.my = y;
  out.mz = z;
  out.extraReflect = 0;
  out.mineralFraction = 0;
  out.segment = 0;
  out.transmural = -1;
  return true;
}
