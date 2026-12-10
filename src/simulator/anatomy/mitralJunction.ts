import type { classifyChambers } from './classify';
import { setSample } from './classify/context';
import { LV_WALL_BASAL_OVERHANG_CM } from './heartFrame';
import type { HeartModel } from './heartModel';
import type { ChamberPose } from './heartPose';
import { AML_ARC_EXTENSION, mitralHingeZ } from './mitralValve';
import { makeSample, Structure, Tissue, type TissueSample } from './tissue';

export const MITRAL_JUNCTION_SECTORS = 144;
const FULL_TURN = 2 * Math.PI;
const RADIAL_STEP_CM = 0.06;
const radiiByPose = new WeakMap<ChamberPose, { heart: HeartModel; radii: Float32Array }>();
const directions = Array.from({ length: MITRAL_JUNCTION_SECTORS }, (_, i) => {
  const a = FULL_TURN * i / MITRAL_JUNCTION_SECTORS;
  return [Math.cos(a), Math.sin(a)] as const;
});

/** The junction descends from the saddle towards the native atrial/ventricular wall.
 * Stop at the first supporting tissue in each azimuth. Outflow, fat and other organs
 * interrupt the path. Sampling intrinsic chambers leaves their native contours available. */
export function mitralJunctionRadii(
  heart: HeartModel,
  pose: ChamberPose,
  sampleNative: typeof classifyChambers,
): Float32Array {
  const cached = radiiByPose.get(pose);
  if (cached?.heart === heart) return cached.radii;
  const radii = new Float32Array(MITRAL_JUNCTION_SECTORS);
  const mv = pose.valves.mitral;
  const hit = makeSample();
  for (let i = 0; i < radii.length; i++) {
    const [v, u] = directions[i]!;
    const dx = mv.ux * v - mv.uy * u, dy = mv.uy * v + mv.ux * u;
    const r = v > 0 ? Math.min(mv.R, mv.D / v) : mv.R;
    const x = mv.cx + r * dx, y = mv.cy + r * dy;
    const z = mitralHingeZ(x, y, mv);
    for (let distance = RADIAL_STEP_CM; distance < mv.R; distance += RADIAL_STEP_CM) {
      const px = x + pose.swingX + distance * dx;
      const py = y + distance * dy;
      const pz = z - distance * mv.saddle / mv.R;
      if (!sampleNative(heart, pose, px, py, pz, hit)) break;
      const structure = hit.structure;
      if (structure === Structure.MitralAnterior || structure === Structure.MitralPosterior ||
          structure === Structure.MitralAnnulus) continue;
      if (hit.tissue === Tissue.Myocardium || hit.tissue === Tissue.Fibrous || hit.tissue === Tissue.VesselWall) {
        radii[i] = distance;
        break;
      }
      if (structure !== Structure.LvCavity && structure !== Structure.LaCavity) break;
    }
  }
  radiiByPose.set(pose, { heart, radii });
  return radii;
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
  const bounds = mitralJunctionRadii(heart, pose, sampleNative);
  const a = bounds[i % MITRAL_JUNCTION_SECTORS]!;
  const b = bounds[(i + 1) % MITRAL_JUNCTION_SECTORS]!;
  if (distance > a + w * (b - a)) return;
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
