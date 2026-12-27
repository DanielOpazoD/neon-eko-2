import { joinMitralHinge } from './mitralJunction';
import { classifyAorticExtension } from './aorticExtension';
import type { TissueSample } from './tissue';
import { anchorsCached } from './anchors';
import type { HeartModel } from './heartModel';
import type { HeartPose, ChamberPose } from './heartPose';
import { ctx } from './classify/context';
import { rootCoordinates } from './classify/root';
import { classifyValves } from './classify/valves';
import { classifyLeftVentricle } from './classify/leftVentricle';
import { classifyAorticRoot } from './classify/aorticRoot';
import { classifyAtria } from './classify/atria';
import { classifyRightVentricle } from './classify/rightVentricle';
import { classifyPericardium, posteriorColumnDistance } from './classify/pericardium';

/**
 * What a miss reports in `out.sdf` when the point lies outside the heart's bounding sphere: on a miss `out.sdf` is the
 * distance (cm) from the point to the outside of the pericardial sac, which the thorax classifier uses to wrap the lungs
 * around the heart (decision 144).
 */
export const FAR_FROM_HEART_CM = 99;

/**
 * Classify a heart-frame point. Writes into `out` and returns true when the point belongs to a
 * cardiac structure (including pericardium/effusion); false when outside the heart.
 *
 * The blocks run in priority order and share a context (`classify/context.ts`): thin structures first
 * (valves, annuli, chordae), then the left ventricle, the aortic root and curtain, the atria and veins, the
 * right ventricle with its outflow, and last the pericardial sac around everything. `gpu/glslHeart.ts`
 * mirrors the same order; `e2e/gpu-equivalence.spec.ts` compares the two.
 */
export function classifyHeart(
  m: HeartModel,
  hp: HeartPose,
  x0: number,
  y: number,
  z: number,
  out: TissueSample,
): boolean {
  out.segment = 0;
  out.mineralFraction = 0;
  out.thinCm = 0;
  if (out.myo) out.myo.u = -1;
  out.sdf = FAR_FROM_HEART_CM;
  if (classifyAorticExtension(hp.aorta, x0, y, z, out)) return true;
  const vascularDistance = out.sdf;
  // the chambers that lie against the ascending aorta read how far its wall is (decision 389)
  ctx.aaOuter = vascularDistance;
  const hit = classifyChambers(m, hp, x0, y, z, out);
  ctx.aaOuter = FAR_FROM_HEART_CM;
  if (!hit) out.sdf = Math.min(out.sdf, vascularDistance);
  // The native CT carries its own junction. Its volume-registration reference must keep
  // the intrinsic chamber boundaries used to fit the native atria and valve apparatus.
  else if (!m.atrialVolumeReference) joinMitralHinge(m, hp, x0 - hp.swingX, y, z, out, classifyChambers);
  return hit;
}

/** Intrinsic chambers used while pulmonary anchors are still being fitted. */
export function classifyChambers(
  m: HeartModel,
  hp: ChamberPose,
  x0: number,
  y: number,
  z: number,
  out: TissueSample,
): boolean {
  out.segment = 0;
  // swinging heart (tamponade): rigid translation of the whole heart inside the pericardial sac
  const x = x0 - hp.swingX;
  const bc = m.boundCenter;
  const bdx = x - bc.x,
    bdy = y - bc.y,
    bdz = z - bc.z;
  if (bdx * bdx + bdy * bdy + bdz * bdz > m.boundRadius * m.boundRadius) {
    out.sdf = FAR_FROM_HEART_CM;
    return false;
  }

  const c = ctx;
  c.m = m;
  c.hp = hp;
  c.A = hp.respiratoryAnchors ?? anchorsCached(m);
  c.x = x;
  c.y = y;
  c.z = z;
  c.out = out;
  const A = c.A;
  c.colDist = posteriorColumnDistance(
    x0,
    y,
    z,
    A.colU.x,
    A.colU.y,
    A.colU.z,
    A.colAorta.x,
    A.colAorta.y,
    A.colAorta.z,
    A.colSpine.x,
    A.colSpine.y,
    A.colSpine.z,
    A.laPostN.x,
    A.laPostN.y,
    A.laPostN.z,
  );
  rootCoordinates(c);
  if (classifyValves(c)) return true;
  if (classifyLeftVentricle(c)) return true;
  if (classifyAorticRoot(c)) return true;
  if (classifyAtria(c)) return true;
  if (classifyRightVentricle(c)) return true;
  if (classifyPericardium(c)) return true;
  return false;
}
