import type { classifyChambers } from './classify';
import { setSample } from './classify/context';
import { enterSkipSurfaceNormals, exitSkipSurfaceNormals } from './classify/surfaceGradient';
import { LV_WALL_BASAL_OVERHANG_CM } from './heartFrame';
import type { HeartModel } from './heartModel';
import type { ChamberPose } from './heartPose';
import { AML_ARC_EXTENSION, MV_D_RATIO, mitralHingeZ } from './mitralValve';
import { makeSample, Structure, Tissue, type TissueSample } from './tissue';

export const MITRAL_JUNCTION_SECTORS = 144;
const FULL_TURN = 2 * Math.PI;
// Only the anterior D-edge needs the intermediate azimuths. The original
// 144 entries keep their indexing, including the posterior ring and CT.
export const CURTAIN_HALF_BINS = Math.ceil(Math.acos(MV_D_RATIO) / FULL_TURN * MITRAL_JUNCTION_SECTORS);
export const MITRAL_JUNCTION_SAMPLES = MITRAL_JUNCTION_SECTORS + 2 * CURTAIN_HALF_BINS;
const RADIAL_STEP_CM = 0.06;
interface RadiiCacheEntry {
  heart: HeartModel;
  fine: boolean;
  radii: Float32Array;
  complete: boolean;
}
const radiiByPose = new WeakMap<ChamberPose, RadiiCacheEntry>();
const sectorHit = makeSample();
const directions = Array.from({ length: MITRAL_JUNCTION_SAMPLES }, (_, i) => {
  const bin = i < MITRAL_JUNCTION_SECTORS ? i : i - MITRAL_JUNCTION_SECTORS - CURTAIN_HALF_BINS + 0.5;
  const a = FULL_TURN * bin / MITRAL_JUNCTION_SECTORS;
  return [Math.cos(a), Math.sin(a)] as const;
});

function getRadiiEntry(heart: HeartModel, pose: ChamberPose): RadiiCacheEntry {
  const fine = !heart.atrialVolumeReference && !heart.calibratingChambers;
  let entry = radiiByPose.get(pose);
  if (!entry || entry.heart !== heart || entry.fine !== fine) {
    const radii = new Float32Array(fine ? MITRAL_JUNCTION_SAMPLES : MITRAL_JUNCTION_SECTORS);
    radii.fill(-1);
    entry = { heart, fine, radii, complete: false };
    radiiByPose.set(pose, entry);
  }
  return entry;
}

function computeSectorRadius(
  heart: HeartModel,
  pose: ChamberPose,
  sampleNative: typeof classifyChambers,
  fine: boolean,
  i: number,
  radii: Float32Array,
): number {
  const mv = pose.valves.mitral;
  const [v, u] = directions[i]!;
  const dx = mv.ux * v - mv.uy * u, dy = mv.uy * v + mv.ux * u;
  const r = v > 0 ? Math.min(mv.R, mv.D / v) : mv.R;
  const x = mv.cx + r * dx, y = mv.cy + r * dy;
  const z = mitralHingeZ(x, y, mv);
  // Grazing the root can expose <0.6 mm of supporting wall between blood
  // and the outflow. Resolve that first contact once per pose for both engines.
  const step = fine && r < mv.R ? RADIAL_STEP_CM / 4 : RADIAL_STEP_CM;
  let result = 0;
  for (let distance = step; distance < mv.R; distance += step) {
    const px = x + pose.swingX + distance * dx;
    const py = y + distance * dy;
    const pz = z - distance * mv.saddle / mv.R;
    if (!sampleNative(heart, pose, px, py, pz, sectorHit)) break;
    const structure = sectorHit.structure;
    if (structure === Structure.MitralAnterior || structure === Structure.MitralPosterior ||
        structure === Structure.MitralAnnulus) continue;
    if (sectorHit.tissue === Tissue.Myocardium || sectorHit.tissue === Tissue.Fibrous || sectorHit.tissue === Tissue.VesselWall) {
      // Include the half-bin at a sampled anterior contact. Only atrial
      // and ventricular blood can be filled, never the tract or root.
      result = distance + (fine && r < mv.R ? step * 0.5 : 0);
      break;
    }
    // At the anterior commissure the first radial contact can graze
    // the epicardial side of the AV groove between two wall samples.
    // Stop at the near surface of the fat. Interpolating from zero here
    // leaves an unsupported strip of blood between hinge and myocardium.
    // Only atrial or ventricular blood is eligible for the shared fill.
    if (fine && r < mv.R && structure === Structure.EpicardialFat) {
      result = distance;
      break;
    }
    if (structure !== Structure.LvCavity && structure !== Structure.LaCavity) break;
  }
  radii[i] = result;
  return radii[i]!;
}

function radiusAt(
  entry: RadiiCacheEntry,
  heart: HeartModel,
  pose: ChamberPose,
  sampleNative: typeof classifyChambers,
  i: number,
): number {
  const cached = entry.radii[i]!;
  if (cached >= 0) return cached;
  const prevSkip = enterSkipSurfaceNormals();
  try {
    return computeSectorRadius(heart, pose, sampleNative, entry.fine, i, entry.radii);
  } finally {
    exitSkipSurfaceNormals(prevSkip);
  }
}

/** The junction descends from the saddle towards the native atrial/ventricular wall.
 * Stop at the first supporting tissue in each azimuth. Outflow, fat and other organs
 * interrupt the path. Sampling intrinsic chambers leaves their native contours available. */
export function mitralJunctionRadii(
  heart: HeartModel,
  pose: ChamberPose,
  sampleNative: typeof classifyChambers,
): Float32Array {
  const entry = getRadiiEntry(heart, pose);
  if (!entry.complete) {
    const { radii, fine } = entry;
    const prevSkip = enterSkipSurfaceNormals();
    try {
      for (let i = 0; i < radii.length; i++) {
        if (radii[i]! < 0) computeSectorRadius(heart, pose, sampleNative, fine, i, radii);
      }
    } finally {
      exitSkipSurfaceNormals(prevSkip);
    }
    entry.complete = true;
  }
  return entry.radii;
}

/** Preserve the deeper support when a grazing ray just misses the wall.
 * Ease toward the larger of the adjacent contacts without extrapolating
 * beyond it. The two intervals share their exact midpoint sample. */
export function mitralCurtainReach(a: number, mid: number, b: number, w: number): number {
  const left = w < 0.5 ? a : mid, right = w < 0.5 ? mid : b;
  const u = w < 0.5 ? 2 * w : 2 * w - 1;
  const v = left > right ? u : 1 - u;
  const v3 = v * v * v;
  return Math.max(left, right) - Math.abs(right - left) * v3 * v3;
}

/** Join the annular insertion across ventricular/atrial blood inside its native support.
 * The straight anterior side continues the fibrous curtain. The mural side joins atrial muscle. */
export function joinMitralHinge(
  heart: HeartModel,
  pose: ChamberPose,
  x: number,
  y: number,
  z: number,
  hit: TissueSample,
  sampleNative: typeof classifyChambers,
): void {
  if (hit.structure !== Structure.LvCavity && hit.structure !== Structure.LaCavity) return;
  const mv = pose.valves.mitral;
  if (Math.abs(z - mv.cz) > Math.abs(mv.lift) + mv.saddle + LV_WALL_BASAL_OVERHANG_CM) return;
  const dx = x - mv.cx, dy = y - mv.cy;
  const radius = Math.hypot(dx, dy);
  if (!radius) return;
  const v = (dx * mv.ux + dy * mv.uy) / radius;
  const u = (-dx * mv.uy + dy * mv.ux) / radius;
  const hingeRadius = v > 0 ? Math.min(mv.R, mv.D / v) : mv.R;
  const distance = radius - hingeRadius;
  if (distance <= 0 || distance >= mv.R) return;
  const slope = mv.saddle / mv.R;
  const height = z - mitralHingeZ(x, y, mv) + slope * distance;
  if (Math.abs(height) >= LV_WALL_BASAL_OVERHANG_CM) return;
  const f = (Math.atan2(u, v) / FULL_TURN + 1) * MITRAL_JUNCTION_SECTORS;
  const i = Math.floor(f), w = f - i;
  const entry = getRadiiEntry(heart, pose);
  const a = radiusAt(entry, heart, pose, sampleNative, i % MITRAL_JUNCTION_SECTORS);
  const b = radiusAt(entry, heart, pose, sampleNative, (i + 1) % MITRAL_JUNCTION_SECTORS);
  let reach = a + w * (b - a);
  const middle = i - MITRAL_JUNCTION_SECTORS + CURTAIN_HALF_BINS;
  if (entry.radii.length > MITRAL_JUNCTION_SECTORS && middle >= 0 && middle < 2 * CURTAIN_HALF_BINS) {
    const mid = radiusAt(entry, heart, pose, sampleNative, MITRAL_JUNCTION_SECTORS + middle);
    reach = mitralCurtainReach(a, mid, b, w);
  }
  if (distance > reach) return;
  const front = hingeRadius < mv.R;
  // Surface normal in radial and circumferential directions, including the saddle and curtain lift.
  const theta = Math.atan2(Math.abs(u), v);
  const corner = Math.acos(mv.D / mv.R);
  const curtainLift = theta > corner && theta < corner + AML_ARC_EXTENSION
    ? -Math.sign(u) * mv.lift / AML_ARC_EXTENSION : 0;
  const ringDerivative = front ? mv.D * u / (v * v) : 0;
  const tangent = (2 * mv.saddle * u * v + curtainLift + slope * ringDerivative) / radius;
  const sign = height < 0 ? -1 : 1;
  const restScale = heart.anatomy.mitral.annulusDiameterCm / (2 * mv.R);
  setSample(
    hit, front ? Tissue.Fibrous : Tissue.Myocardium, Math.abs(height) - LV_WALL_BASAL_OVERHANG_CM,
    sign * (slope * dx + tangent * dy) / radius, sign * (slope * dy - tangent * dx) / radius, sign,
    dx * restScale, dy * restScale, height, 0,
    front ? Structure.AortomitralCurtain : Structure.LaWall,
  );
}
