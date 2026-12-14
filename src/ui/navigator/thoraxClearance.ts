import type { HeartClassifier } from '@/simulator/anatomy/sceneClassifier';
import { heartToTorso } from '@/simulator/anatomy/heartFrame';
import { buildHeartMeshes } from '@/simulator/anatomy/heartMesh';
import type { HeartModel, HeartPose } from '@/simulator/anatomy/heartModel';
import {
  leftLungBorderX,
  ribCenterY,
  ribDepth,
  ribIndexAt,
  skinZ,
  STERNUM_BOTTOM_Y_CM,
  STERNUM_HALF_WIDTH_CM,
  STERNUM_TOP_Y_CM,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';
import type { Vec3 } from '@/core/vec3';

/**
 * Shared 3D navigator thorax clearance geometry: keeps the rendered anterior rib cage, sternum,
 * and skin cleanly outside the beating 3D heart across every case (normal, left-lateral decubitus,
 * dilated cardiomyopathy, severe aortic regurgitation) without altering the acoustic physics engine.
 * Also places what the navigator draws on and under the skin from the acoustic thorax model: the
 * rib centre lines and the left lung border.
 */

/** Anteroposterior half-thickness of the rendered ribbon ribs (cm). */
export const RIB_HALF_THICKNESS_CM = 0.16;

/** Minimum visual gap (cm) maintained between the beating epicardium and the inner face of anterior ribs. */
export const MIN_HEART_RIB_GAP_CM = 0.42;

/** Natural subcutaneous depth (cm) of the rendered anterior rib centerline beneath the outer skin. */
export function visualRibDepthCm(t: ThoraxModel): number {
  return Math.min(ribDepth(t) * 0.42, 0.48);
}

/**
 * Smooth anterior chest-wall clearance lift (cm) as a function of lateral torso coordinate `x`.
 * Full lift across the precordium (`x = 0..8 cm`), smoothly tapering to 0 at the mid-axillary flanks
 * so the torso silhouette remains continuous and natural.
 */
export function anteriorLiftAt(t: ThoraxModel, x: number, clearanceCm: number): number {
  if (clearanceCm <= 0) return 0;
  const u = Math.min(1, Math.abs(x) / Math.max(1, t.aw));
  return clearanceCm * Math.pow(Math.max(0, 1 - u * u), 0.55);
}

/** Outer skin Z (cm) for the 3D navigator with optional anterior precordial clearance applied. */
export function visualSkinZ(t: ThoraxModel, x: number, y: number, clearanceCm = 0): number {
  return skinZ(t, x, y) + anteriorLiftAt(t, x, clearanceCm);
}

/**
 * Superellipse point (x, z) on the outer skin surface (`inset = 0`) at angle `theta` (0 = midline),
 * plus its outward unit normal in the transverse plane.
 */
export function skinCrossSection(
  t: ThoraxModel,
  theta: number,
  y: number,
): { x: number; z: number; nx: number; nz: number } {
  const n = t.n;
  const s = Math.sin(theta);
  const c = Math.cos(theta);
  const absS = Math.abs(s);
  const absC = Math.abs(c);
  const p = 2 / n;
  const x = t.aw * Math.sign(s) * Math.pow(absS, p);
  let z = -t.bDepth + t.bDepth * Math.sign(c) * Math.pow(absC, p);
  if (y > 8) z -= 0.12 * (y - 8) * (y - 8);
  if (y < -8) z -= t.abdomenSlope * (-8 - y);
  // Outward transverse normal of superellipse (|x/aw|^n + |(z+b)/b|^n = 1)
  const gx = (Math.sign(s) * Math.pow(Math.max(1e-6, absS), 2 - p)) / Math.max(1, t.aw);
  const gz = (Math.sign(c) * Math.pow(Math.max(1e-6, absC), 2 - p)) / Math.max(1, t.bDepth);
  const gLen = Math.hypot(gx, gz) || 1;
  return { x, z, nx: gx / gLen, nz: gz / gLen };
}

/**
 * Centerline point (x, z) of an anatomical 3D rib at angle `theta` and height `y`:
 * offset inward along the TRUE skin surface normal by `visualRibDepthCm(t)` (so lateral ribs
 * stay uniformly subcutaneous instead of collapsing 2 cm deep into the LV apex) plus smooth
 * anterior clearance lift when needed for anterior/dilated hearts.
 */
export function visualRibPoint(
  t: ThoraxModel,
  theta: number,
  y: number,
  clearanceCm = 0,
): { x: number; z: number } {
  const d = visualRibDepthCm(t);
  const p = skinCrossSection(t, theta, y);
  const x = p.x - p.nx * d;
  const z = p.z - p.nz * d + anteriorLiftAt(t, x, clearanceCm);
  return { x, z };
}

/** Lower edge of the drawn torso skin (cm). */
export const SKIN_BOTTOM_Y_CM = -19;

/** How much the drawn skin narrows toward the waist and the shoulders: its x is scaled by this at height `y`. */
export function skinTaperAt(y: number): number {
  return 1 - 0.06 * Math.max(0, (-y - 6) / 10) - 0.03 * Math.max(0, (y - 9) / 4);
}

/** The rib shafts are drawn from the midline out to this skin angle (rad, ~81°). */
const RIB_THETA_MAX = 1.42;
/** Ribs 8–10 are spread between rib 7 and this height, 1 cm above the lower edge of the drawn skin. */
const FALSE_RIB_FLOOR_Y_CM = SKIN_BOTTOM_Y_CM + 1;

/**
 * Height (cm) of the centre of drawn rib `k` at `xAbs` cm from the midline. Ribs 1–7 are where the image physics puts
 * them (`ribCenterY`, also on the GPU), so the 3D intercostal spaces are the ones that shadow the image. Ribs 8–10, out
 * of the probe's reach lateral to the costal arch, would leave the drawn torso there (their spaces widen 3% per cm), so
 * they are spread evenly below rib 7 instead.
 */
function visualRibCenterY(t: ThoraxModel, k: number, xAbs: number): number {
  if (k <= 7) return ribCenterY(t, k, xAbs);
  const y7 = ribCenterY(t, 7, xAbs);
  return y7 - ((k - 7) * (y7 - FALSE_RIB_FLOOR_Y_CM)) / 3.5;
}

/** Skin angle whose rib centre lies about `xAbs` cm from the midline (inverse of `visualRibPoint`'s x). */
function ribThetaForX(t: ThoraxModel, xAbs: number): number {
  const u = Math.min(0.98, Math.max(0, xAbs / Math.max(1, t.aw - visualRibDepthCm(t))));
  return Math.asin(Math.pow(u, t.n / 2));
}

/**
 * Point of drawn rib `k` at skin angle `theta`: x from the angle (narrowed with the skin toward the waist), y on the
 * rib's centre line at that x plus `liftAt(|x|)`, z under the skin at the rib depth.
 */
function ribPointAt(
  t: ThoraxModel,
  k: number,
  theta: number,
  clearanceCm: number,
  liftAt: (xAbs: number) => number = () => 0,
): Vec3 {
  const x0 = visualRibPoint(t, theta, 0).x; // the rib's x does not depend on its height
  const yAt = (x: number) => visualRibCenterY(t, k, Math.abs(x)) + liftAt(Math.abs(x));
  let x = x0;
  for (let i = 0; i < 3; i++) x = x0 * skinTaperAt(yAt(x));
  const y = yAt(x);
  return { x, y, z: visualRibPoint(t, theta, y, 0).z + anteriorLiftAt(t, x, clearanceCm) };
}

export interface RibCenterline {
  /** Bony shaft, from near the costochondral junction out to the flank. */
  bone: Vec3[];
  /** Costal cartilage, from the sternum (ribs 1–7) or the costal arch (ribs 8–10) out to the bony shaft. */
  cartilage: Vec3[];
}

/**
 * Centre line of drawn rib `k` (1–10) on the patient's left (`side` 1) or right (−1). The cartilages of ribs 5–7 rise
 * toward the sternum only within 2.5 cm of the midline, so lateral to that every true rib is where the image has it.
 * The cartilages of ribs 8–10 sweep up from their bony shafts into the 7th cartilage, the lowest rib joining it most
 * medially, so they nest into a costal arch without crossing.
 */
export function visualRibCenterline(
  t: ThoraxModel,
  k: number,
  side: 1 | -1,
  clearanceCm = 0,
): RibCenterline {
  const cartSplitX = k <= 5 ? 5.4 : k === 6 ? 6.2 : k === 7 ? 7.2 : 7.8 + (k - 7) * 1.1;
  const bone: Vec3[] = [];
  for (let i = 0; i <= 36; i++) {
    const p = ribPointAt(t, k, (side * RIB_THETA_MAX * i) / 36, clearanceCm);
    if (Math.abs(p.x) >= cartSplitX - (k <= 7 ? 0.5 : 0.4)) bone.push(p);
  }
  const cartilage: Vec3[] = [];

  if (k <= 7) {
    // Match the sculpted sternum's lateral border
    const sternalHalfW = k === 1 ? 2.15 : k === 2 ? 1.32 : k <= 5 ? 1.48 : k === 6 ? 1.25 : 0.95;
    const sternalLift = k === 7 ? 1.65 : k === 6 ? 0.75 : k === 5 ? 0.25 : 0;
    const liftAt = (xAbs: number) =>
      sternalLift * Math.pow(Math.min(1, Math.max(0, (2.5 - xAbs) / (2.5 - sternalHalfW))), 1.4);
    const steps = 12;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const th = ribThetaForX(t, sternalHalfW + (cartSplitX - sternalHalfW) * u);
      const p = ribPointAt(t, k, side * th, clearanceCm, liftAt);
      cartilage.push({ x: p.x, y: p.y, z: p.z + 0.04 * (1 - u) });
    }
    return { bone, cartilage };
  }

  const arch7 = visualRibCenterline(t, 7, side, clearanceCm).cartilage;
  const start = bone[0];
  if (!start) return { bone, cartilage };
  const end = arch7[Math.min(arch7.length - 1, 4 + (10 - k) * 3)]!;
  const yEnd = end.y - 0.14 * (k - 7);
  const steps = 6;
  for (let i = 0; i <= steps; i++) {
    const u = i / steps;
    const s = u * u * (3 - 2 * u);
    const x = end.x + (start.x - end.x) * u;
    const y = yEnd + (start.y - yEnd) * Math.pow(s, 0.82);
    const th = ribThetaForX(t, Math.abs(x) / skinTaperAt(y));
    const z = visualRibPoint(t, side * th, y, 0).z + anteriorLiftAt(t, x, clearanceCm);
    cartilage.push({ x, y, z: z + 0.03 * (1 - u) });
  }
  return { bone, cartilage };
}

/** The lung border is drawn on the skin from this height down to its negative (cm). */
const LUNG_BORDER_TOP_Y_CM = 9;

/**
 * The left lung's anterior border (cardiac notch) traced on the drawn skin from y = −9 to 9 cm. Lateral to it the lung
 * lies between the chest wall and the heart and hides it (`isAnteriorLung`); the border has no depth term, so this is
 * its exact projection. It moves medially in inspiration and supine, laterally in left lateral decubitus.
 */
export function leftLungBorderOnSkin(t: ThoraxModel, clearanceCm = 0, stepCm = 0.25): Vec3[] {
  const pts: Vec3[] = [];
  const n = Math.round((2 * LUNG_BORDER_TOP_Y_CM) / stepCm);
  for (let i = 0; i <= n; i++) {
    const y = -LUNG_BORDER_TOP_Y_CM + (2 * LUNG_BORDER_TOP_Y_CM * i) / n;
    const x = leftLungBorderX(t, y);
    pts.push({ x, y, z: visualSkinZ(t, x, y, clearanceCm) });
  }
  return pts;
}

/** Inner (posterior) face Z of the anterior rib cage at torso `(x, y)` for clearance checks. */
export function visualRibInnerZ(t: ThoraxModel, x: number, y: number, clearanceCm = 0): number {
  const ax = Math.min(Math.abs(x) / Math.max(1, t.aw), 0.98);
  const th = Math.asin(Math.pow(ax, t.n / 2)) * (x < 0 ? -1 : 1);
  const p = visualRibPoint(t, th, y, clearanceCm);
  return p.z - RIB_HALF_THICKNESS_CM;
}

/**
 * Computes the minimal anterior thoracic clearance lift (cm, >= 0) directly against the actual
 * filleted & smoothed 3D cardiac meshes across the provided poses (e.g. end-diastole & peak
 * systole) so no vertex of the beating heart or epicardial coronaries ever touches or penetrates
 * the rendered anterior ribs or sternum. Each vertex is also tested moved by every `heartShifts`
 * translation (torso cm), for the heart where another patient state puts it.
 */
export function computeAnteriorRibClearanceCm(
  heart: HeartModel,
  thorax: ThoraxModel,
  poses: HeartPose[],
  classifierFor?: (pose: HeartPose) => HeartClassifier,
  heartShifts: readonly Vec3[] = [],
): number {
  let needed = 0;
  const check = (x: number, y: number, z: number) => {
    // Reserve MIN_HEART_RIB_GAP_CM plus 0.18 cm for finer-grid/coronary relief
    const deficit = z + MIN_HEART_RIB_GAP_CM + 0.18 - visualRibInnerZ(thorax, x, y, 0);
    if (deficit > 0) {
      const liftWeight = Math.max(0.45, anteriorLiftAt(thorax, x, 1));
      needed = Math.max(needed, deficit / liftWeight);
    }
  };

  for (const pose of poses) {
    const groups = buildHeartMeshes(heart, pose, {
      stepCm: 0.48,
      heartClassifier: classifierFor?.(pose),
      thorax,
      includeAorta: false,
      includeCoronaries: false,
    });
    for (const g of groups) {
      if (g.id === 'lv-cavity' || g.id === 'rv-cavity' || g.id === 'la-cavity' || g.id === 'ra-cavity' || g.id === 'valves') continue;
      const pos = g.positions;
      for (let i = 0; i < pos.length; i += 3) {
        const p = heartToTorso(heart.frame, {
          x: pos[i]!,
          y: pos[i + 1]!,
          z: pos[i + 2]!,
        });
        check(p.x, p.y, p.z);
        for (const d of heartShifts) check(p.x + d.x, p.y + d.y, p.z + d.z);
      }
    }
  }
  return Math.min(2.4, Math.max(0, Math.ceil(needed * 20) / 20));
}

/**
 * The navigator's chest-wall lift for a case, the same in every patient state: enough for the heart where the current
 * state puts it and where the rest posture (left lateral decubitus in expiration, the most anterior) puts it, given by
 * `restHeartOffset`. The drawn skin, ribs, window rings and probe then stay put when the posture or the breathing
 * changes, and only the heart moves, by the 1.3 cm the image moves it; a lift recomputed per state followed the heart
 * and cancelled up to 1 cm of that. The states differ only by the heart offset, a translation of the heart frame, so
 * the rest heart is the current mesh moved by the difference: no second heart build.
 */
export function navigatorRibClearanceCm(
  heart: HeartModel,
  thorax: ThoraxModel,
  poses: HeartPose[],
  restHeartOffset: Vec3,
  classifierFor?: (pose: HeartPose) => HeartClassifier,
): number {
  const o = thorax.heartOffset;
  const toRest = { x: restHeartOffset.x - o.x, y: restHeartOffset.y - o.y, z: restHeartOffset.z - o.z };
  const atRest = toRest.x === 0 && toRest.y === 0 && toRest.z === 0;
  return computeAnteriorRibClearanceCm(heart, thorax, poses, classifierFor, atRest ? [] : [toRest]);
}

/**
 * The intercostal space under the probe at skin point (`u`, `v`), as the guidance names it («3.º EIC»): the rib above
 * it is the one the image shadows (`ribIndexAt`), so the tag turns over where the probe crosses a drawn rib. Null above
 * the 1st space and below the 6th (subcostal, suprasternal), where no space is named. Over the sternum it says so: the
 * PLAX slid onto it (u 0.5-1.4) reads 80-100 % shadow and scores 23-25, and the tag named the 3rd space there.
 */
export function intercostalLabel(t: ThoraxModel, u: number, v: number): string | null {
  if (Math.abs(u) < STERNUM_HALF_WIDTH_CM && v > STERNUM_BOTTOM_Y_CM && v < STERNUM_TOP_Y_CM) return 'esternón';
  const k = Math.floor(ribIndexAt(t, u, v));
  return k >= 1 && k <= 6 ? `${k}.º EIC` : null;
}
