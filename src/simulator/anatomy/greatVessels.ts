import { anchorsCached, type Anchors } from './anchors';
import { classifyAorticExtension, type AorticExtension } from './aorticExtension';
import { setSample } from './classify/context';
import { PA_ANTERIOR_FAT_CM, PERICARDIUM_CM } from './classify/pericardium';
import type { HeartModel, HeartPose } from './heartModel';
import { sdCapsule, sdRoundCone, smin } from './sdf';
import { Structure, Tissue, type TissueSample } from './tissue';

/** Wall (cm) of the pulmonary trunk and its branches, outside their lumen. */
export const PA_WALL_CM = 0.18;
/** Modest distal taper inside the cylindrical envelope reserved by vascularPlacement. */
export const RPA_DISTAL_SCALE = 0.92;
/** Share of the left branch axis that is drawn. Its rounded tip ends where the perfused calibre does. */
export const LPA_LUMEN_SHARE = 0.9;
/** Fillet at the bifurcation. Kept small, so the carina reads as an edge between the two branches in PSAX-AV. */
export const PA_BIFURCATION_BLEND_CM = 0.1;

/**
 * Signed distance (cm) to the lumen of the pulmonary trunk and its branches: from the valve plane to the sinotubular
 * junction, on to the bifurcation, and the right and left branches. The valve and the junction move with the base
 * (`pvZ`, decision 111); the bifurcation stays.
 */
export function pulmonaryTrunkDistance(
  A: Anchors,
  pvZ: number,
  x: number,
  y: number,
  z: number,
): number {
  const zo = z - pvZ;
  const dPa = Math.min(
    sdRoundCone(
      x,
      y,
      zo,
      A.rvotB.x,
      A.rvotB.y,
      A.rvotB.z,
      A.paStj.x,
      A.paStj.y,
      A.paStj.z,
      A.paRootR,
      A.paR,
    ),
    sdCapsule(
      x,
      y,
      z,
      A.paStj.x,
      A.paStj.y,
      A.paStj.z + pvZ,
      A.paEnd.x,
      A.paEnd.y,
      A.paEnd.z,
      A.paR,
    ),
  );
  const dRpa = sdRoundCone(
    x,
    y,
    z,
    A.paEnd.x,
    A.paEnd.y,
    A.paEnd.z,
    A.rpaEnd.x,
    A.rpaEnd.y,
    A.rpaEnd.z,
    A.rpaR,
    A.rpaR * RPA_DISTAL_SCALE,
  );
  // The right branch turns out of the short-axis plane within a centimetre of its origin, so the plane cut no Y. A slim
  // arm first runs in that plane, back along the lateral side of the root, then rejoins the axis 0.40 of the way along.
  // Both walls stay parallel and the carina stands clear of the trunk. A longer arm would leave the calibre the flow
  // model perfuses (Wave 35A moved the fork itself and left 15 % of the trunk without colour).
  const armX = A.paEnd.x, armY = A.paEnd.y - 2.1 * A.rpaR, armZ = A.paEnd.z - 0.25 * A.rpaR;
  const arm = Math.min(
    sdRoundCone(x, y, z, A.paEnd.x, A.paEnd.y, A.paEnd.z, armX, armY, armZ, 0.5 * A.rpaR, 0.45 * A.rpaR),
    sdRoundCone(
      x, y, z, armX, armY, armZ,
      A.paEnd.x + 0.40 * (A.rpaEnd.x - A.paEnd.x),
      A.paEnd.y + 0.40 * (A.rpaEnd.y - A.paEnd.y),
      A.paEnd.z + 0.40 * (A.rpaEnd.z - A.paEnd.z),
      0.45 * A.rpaR, 0.6 * A.rpaR,
    ),
  );
  const dLpa = sdCapsule(
    x,
    y,
    z,
    A.paEnd.x,
    A.paEnd.y,
    A.paEnd.z,
    A.paEnd.x + LPA_LUMEN_SHARE * (A.lpaEnd.x - A.paEnd.x),
    A.paEnd.y + LPA_LUMEN_SHARE * (A.lpaEnd.y - A.paEnd.y),
    A.paEnd.z + LPA_LUMEN_SHARE * (A.lpaEnd.z - A.paEnd.z),
    A.lpaR,
  );
  return smin(dPa, Math.min(smin(dRpa, arm, 0.2), dLpa), PA_BIFURCATION_BLEND_CM);
}

/** Distance (cm) beyond the epicardium of the pulmonary trunk: its lumen, wall and fat, as the pericardium wraps it. */
export function pulmonaryTrunkEpiDistance(A: Anchors, x: number, y: number, z: number): number {
  return Math.min(
    sdRoundCone(
      x,
      y,
      z,
      A.rvotB.x,
      A.rvotB.y,
      A.rvotB.z,
      A.paStj.x,
      A.paStj.y,
      A.paStj.z,
      A.paRootR + PA_WALL_CM,
      A.paR + PA_WALL_CM,
    ),
    sdCapsule(
      x,
      y,
      z,
      A.paStj.x,
      A.paStj.y,
      A.paStj.z,
      A.paEnd.x,
      A.paEnd.y,
      A.paEnd.z,
      A.paR + PA_WALL_CM,
    ),
  );
}

/**
 * How far (cm) beyond the mediastinal fat in front of the pulmonary trunk a point lies (decision 336): the trunk's
 * epicardial distance less the pericardium and PA_ANTERIOR_FAT_CM, as far as the point lies in front of the trunk's
 * middle along the torso's anterior direction read in the heart frame. The lung keeps outside it.
 */
export function trunkFrontDistance(
  m: HeartModel,
  A: Anchors,
  x: number,
  y: number,
  z: number,
  dPaEpi: number,
): number {
  const F = m.frame;
  const mx = x - 0.5 * (A.rvotB.x + A.paStj.x),
    my = y - 0.5 * (A.rvotB.y + A.paStj.y),
    mz = z - 0.5 * (A.rvotB.z + A.paStj.z);
  const ml = Math.sqrt(mx * mx + my * my + mz * mz);
  const front = ml > 1e-6 ? (mx * F.ex.z + my * F.ey.z + mz * F.ez.z) / ml : 0;
  return dPaEpi - PERICARDIUM_CM - PA_ANTERIOR_FAT_CM * Math.max(0, front);
}

/**
 * The analytic heart's great vessels alone, for a heart that ends where its own vessels were cut (decision 372): the
 * ascending aorta past the sinotubular junction, the arch and its three branches (`aorticExtension.ts`), and the
 * pulmonary trunk with its branches and wall. True on a hit. On a miss `out.sdf` is lowered to the distance from their
 * outer wall, which the thorax keeps mediastinum around, as `classifyHeart` does for the aorta.
 */
export function classifyGreatVessels(
  m: HeartModel,
  hp: HeartPose,
  x: number,
  y: number,
  z: number,
  out: TissueSample,
  aorta: AorticExtension = hp.aorta,
): boolean {
  if (classifyAorticExtension(aorta, x, y, z, out)) return true;
  const A = anchorsCached(m);
  const d = pulmonaryTrunkDistance(A, hp.pvZ, x, y, z);
  if (d < PA_WALL_CM) {
    out.segment = 0;
    out.transmural = -1;
    setSample(
      out,
      d < 0 ? Tissue.Blood : Tissue.VesselWall,
      d < 0 ? d : -Math.min(d, PA_WALL_CM - d),
      x - A.rvotB.x,
      y - A.rvotB.y,
      z - hp.pvZ - A.rvotB.z,
      x,
      y,
      z,
      0,
      Structure.PulmonaryArtery,
    );
    return true;
  }
  // the lung keeps off the trunk and the mediastinal fat in front of it, as around the analytic heart (decision 375)
  out.sdf = Math.min(
    out.sdf,
    d - PA_WALL_CM,
    trunkFrontDistance(m, A, x, y, z, pulmonaryTrunkEpiDistance(A, x, y, z)),
  );
  return false;
}
