import { makeSample, Structure, Tissue } from '../tissue';
import { sdCapsule, sdEllipsoid, sdRoundCone, smax, smin } from '../sdf';
import { ctx, setSample, type ClassifyCtx } from './context';
import { AORTIC_ROOT_WALL_CM } from '../aorticValve';
import {
  DESC_AORTA_MAX_OUTER_R,
  ESOPHAGUS_RX,
  ESOPHAGUS_RZ,
  ESOPHAGUS_Z,
  SPINE_R,
  SPINE_Z,
} from '../thoraxModel';
import { PA_WALL_CM, pulmonaryTrunkDistance, pulmonaryTrunkEpiDistance, trunkFrontDistance } from '../greatVessels';
import { rvCrescent, rvInflowSdf } from '../rv';
import { rootCoordinates } from './root';
import { atrialFields } from './atria';
import { setSurfaceNormal, Surface } from './surfaceGradient';
import { classifyLeftVentricle, lvWallFields } from './leftVentricle';
import { rvLateralThickening, rvFreeWallAt, rvFreeWallNow, rvWallFields } from './rightVentricle';
import { leftAppendageDistance, rightAppendageLumen } from '../atrialAppendages';
import type { AnchorsCached } from '../anchors';
import type { HeartModel } from '../heartModel';
import type { ChamberPose } from '../heartPose';

import { LA_WALL_ANALYTIC_CM, LAA_WALL_CM, RA_WALL_ANALYTIC_CM, RA_WALL_CM } from '../laGeometry';
export { LA_WALL_CM, LA_WALL_ANALYTIC_CM, LAA_WALL_CM, RA_WALL_CM, RA_WALL_ANALYTIC_CM } from '../laGeometry';

/**
 * The mediastinal fat in front of the pulmonary trunk that the lung does not cross (cm; decision 336), straight in front
 * of the trunk and less as the point turns to its sides.
 */
export const PA_ANTERIOR_FAT_CM = 1.0;
/** Thickness (cm) of the pericardium the sac draws outside the epicardium. */
export const PERICARDIUM_CM = 0.12;
/**
 * How far (cm) above the mitral hinge the left ventricle's epicardium reaches for the sac (decision 380), and from how far
 * (cm) beyond the aortic root's wall it ends there: around the root its cap stays, the fill between the root, the atria
 * and the ventricular base.
 */
export const LV_SAC_ABOVE_HINGE_CM = 0.3;
export const LV_SAC_ROOT_KEEP_CM = 1.2;
/**
 * The blend (cm) of the ventricles' epicardium with the atria's, which fills the atrioventricular groove with fat, and how
 * it narrows from AV_GROOVE_BLEND_TOP_CM above the mitral hinge over AV_GROOVE_BLEND_FADE_CM to AV_GROOVE_BLEND_MIN_CM
 * (decision 387). Above the groove the left ventricle's cap kept beside the root (decision 380) still lay 1-2 mm from the
 * left atrium's wall, and the full blend filled the space between them with a band of fat 1-2 mm thick that the
 * five-chamber view drew under the atrium.
 */
export const AV_GROOVE_BLEND_CM = 0.8;
export const AV_GROOVE_BLEND_TOP_CM = 1;
export const AV_GROOVE_BLEND_FADE_CM = 0.5;
export const AV_GROOVE_BLEND_MIN_CM = 0.2;
/** The blend of the atrioventricular groove `h` cm above the mitral hinge (decision 387). Shared with GLSL. */
export function avGrooveBlend(h: number): number {
  const t = Math.min(1, Math.max(0, (h - AV_GROOVE_BLEND_TOP_CM) / AV_GROOVE_BLEND_FADE_CM));
  return Math.max(AV_GROOVE_BLEND_MIN_CM, AV_GROOVE_BLEND_CM * (1 - t));
}

/**
 * Distance (cm) from a heart-frame point to the surface of the posterior column (decision 273): the descending aorta at
 * its largest systolic size, the vertebral body, and the esophagus in front of the spine (`ESOPHAGUS_Z`, `ESOPHAGUS_RX`,
 * `ESOPHAGUS_RZ` in `thoraxModel.ts`). `u` is torso +y (vertical), `a` and `s` lie on the descending-aorta and spine
 * axes, and `pn` is `laPostN` (torso −z, posterior). Keeping the esophagus in the column prevents a large pericardial
 * effusion from invading the esophagus behind the left atrium. Mirrored in `glslGenerated.ts`.
 */
export function posteriorColumnDistance(
  x: number,
  y: number,
  z: number,
  ux: number,
  uy: number,
  uz: number,
  ax: number,
  ay: number,
  az: number,
  sx: number,
  sy: number,
  sz: number,
  pnx: number,
  pny: number,
  pnz: number,
): number {
  const dax = x - ax,
    day = y - ay,
    daz = z - az;
  const ta = dax * ux + day * uy + daz * uz;
  const dA =
    Math.sqrt(Math.max(0, dax * dax + day * day + daz * daz - ta * ta)) - DESC_AORTA_MAX_OUTER_R;
  const dsx = x - sx,
    dsy = y - sy,
    dsz = z - sz;
  const ts = dsx * ux + dsy * uy + dsz * uz;
  const dS = Math.sqrt(Math.max(0, dsx * dsx + dsy * dsy + dsz * dsz - ts * ts)) - SPINE_R;
  // Esophagus elliptic cylinder along u, centred (ESOPHAGUS_Z − SPINE_Z) anterior (−pn) of the spine (ESOPHAGUS_X = 0)
  const ezOff = ESOPHAGUS_Z - SPINE_Z;
  const dex = x - (sx - ezOff * pnx),
    dey = y - (sy - ezOff * pny),
    dez = z - (sz - ezOff * pnz);
  const te = dex * ux + dey * uy + dez * uz;
  const pex = dex - te * ux,
    pey = dey - te * uy,
    pez = dez - te * uz;
  const ezProj = pex * pnx + pey * pny + pez * pnz;
  const ex2 = Math.max(0, pex * pex + pey * pey + pez * pez - ezProj * ezProj);
  const nx2 = ex2 / (ESOPHAGUS_RX * ESOPHAGUS_RX);
  const nz2 = (ezProj * ezProj) / (ESOPHAGUS_RZ * ESOPHAGUS_RZ);
  const k0 = Math.sqrt(nx2 + nz2);
  const k1 = Math.sqrt(
    nx2 / (ESOPHAGUS_RX * ESOPHAGUS_RX) + nz2 / (ESOPHAGUS_RZ * ESOPHAGUS_RZ),
  );
  const dE = k0 > 1e-6 ? (k0 * (k0 - 1)) / k1 : -ESOPHAGUS_RZ;
  return Math.min(dA, Math.min(dS, dE));
}

/** Effusion (cm) the sac holds over the left atrium (decision 255). */
export const OBLIQUE_SINUS_EFFUSION_CM = 0.3;
/** The oblique sinus behind the left atrium along torso posterior (`laPostN`): the fluid thins from its centre plane
 * to OBLIQUE_SINUS_BEHIND behind it, within the atrium's posterior transverse footprint (normalised radius squared
 * from OBLIQUE_SINUS_FOOTPRINT_FROM to OBLIQUE_SINUS_FOOTPRINT_TO). */
export const OBLIQUE_SINUS_BEHIND = 0.6;
export const OBLIQUE_SINUS_FOOTPRINT_FROM = 0.6;
export const OBLIQUE_SINUS_FOOTPRINT_TO = 2.2;
/** Blend (cm) of the parietal layer against the descending aorta, esophagus and vertebral body (decision 383). */
export const PARIETAL_COLUMN_BLEND_CM = 0.2;

/**
 * Signed distance (cm) to the inner face of the still parietal pericardium over an effusion (decision 383):
 * the pre-tabulated still sac `dSac` (which already incorporates both the full effusion and the oblique-sinus
 * thinning behind the left atrium, clearing the full beating+swinging heart envelope across the beat) held off
 * the posterior column (`colDist`: descending aorta, esophagus and vertebral body). Because `dSac` and `colDist`
 * are both fixed in the torso, the parietal sheet stays completely still over the oblique sinus as well as the
 * ventricles, and its outer face (`par = PERICARDIUM_CM`) stays tangent to `colDist = 0` without cutting inside
 * the posterior left atrial wall. Mirrored in `glslGenerated.ts`.
 */
export function parietalSdf(dSac: number, colDist: number): number {
  return smax(dSac, PERICARDIUM_CM - colDist, PARIETAL_COLUMN_BLEND_CM);
}

/**
 * The fibrous pericardium over an effusion is a sac that does not beat: it is tied to the great vessels, the sternum and
 * the diaphragm and barely stretches over a beat, and the heart contracts and swings inside it. The fluid is what lies
 * between the beating epicardium and that still sheet, so its thickness changes with the phase, the parietal line of the
 * M-mode is flat and the swinging heart of tamponade moves inside a sac that stays. The sheet is the end-diastolic
 * heart's envelope pushed out by the declared effusion (decision 383), at the heart's largest, which is when an effusion
 * is measured, with the atria's appendages at theirs (heartEnvelope). The sac used to be rebuilt every sample from the
 * epicardium of the moment and moved with the swing: in the tamponade case the fluid was 2.20 cm thick in every phase on
 * fixed rays from the left ventricle's axis, and the sac's outer face travelled 0.27 cm on the inferior ray and 0.96 cm
 * on the lateral one over the beat. Now the face does not move, and the fluid goes from 2.19 cm at end-diastole to 2.44
 * cm at end-systole on the inferior ray and from 1.88 to 2.84 cm on the lateral one as the heart swings toward it and
 * away. Over the oblique sinus alone, where the layer is reflected onto the left atrium, it rests on the heart and moves
 * with it (`parietalSdf`).
 *
 * The sac is tabulated once per case (anchors.ts) as its radius from the centre of the heart's bounding sphere along
 * PARIETAL_AZ_BINS azimuths (around z, from +x toward +y) by PARIETAL_POLAR_BINS polar angles (from +z, the apex, to −z,
 * poles included), and reconstructed at the point before the swing. In the tamponade case the full-effusion sac is
 * star-shaped from that centre but for one direction that grazes a 0.2 mm crease; the table puts the parietal within
 * 0.6 mm of the analytic surface on the rays from the left ventricle, 1.0-1.3 mm outside it behind the left atrium (the
 * oblique sinus holds 0.4 cm instead of 0.3), and within 0.2-0.5 mm (median) and 4 mm (worst) around the great vessels,
 * where the envelope turns fastest: 1.5 % of the sac's 1 800 mL changes side. The column and the oblique sinus
 * (`parietalSdf`) are applied to it, the sinus resting on the heart of the moment. A read costs about 50 ns on the CPU
 * against the 20 ns of the terms it replaces, within the noise of the 1.8-1.9 µs the classifier takes per sample in the
 * tamponade case.
 */
export const PARIETAL_AZ_BINS = 48;
export const PARIETAL_POLAR_BINS = 25;
export interface ParietalSac {
  /** Centre (heart frame, cm) the directions leave from: the heart's bounding-sphere centre. */
  cx: number;
  cy: number;
  cz: number;
  /** Radius (cm) of the full-effusion sac per direction, `r[j·PARIETAL_AZ_BINS + i]` for polar row j and azimuth i. */
  r: Float64Array;
}

const sacSample = makeSample();
/**
 * The heart's smooth envelope (cm, negative inside) the sac is pushed out from (decision 383): the left ventricle's
 * epicardium, the right ventricle's free wall over its crescent and inflow, the atria at their largest sizes with their
 * appendages, and the outflow tract and the trunk where the pericardium is anchored to them, smoothly united, the
 * ventricles in pose `hp` and the appendages at end-systole. It runs the left ventricle's block for the epicardium the
 * block leaves in the context, whatever it classifies.
 *
 * The atria's bodies are their anchor ellipsoids over their largest sizes: the outer faces their blocks draw are
 * distances only near the wall (their clipping planes and the walls rising from the hinges are bounds of it), and their
 * level set the effusion away lay up to 3.1 cm beyond the true one in the tamponade case, past the right ventricle's
 * inferior wall, where no atrium is. The appendages are a capsule and a round cone, distances at any range, at their largest and
 * without the clips that keep the right one off the atrial floor and the aortic root (they only take from it): their
 * radial scales (atrialScale, appendageScale) are 1 at end-systole and less in every other phase, and the left one hangs
 * lowest then, the atrium at its longest. Without the right one, which reaches past the right side of the aortic root,
 * 0.11-0.90 mL of it, of the right atrium's wall and of the visceral layer over them lay past the inner face of the
 * tamponade case's parietal layer, up to 0.61 cm, in every phase and in five of the six hearts the app's postures and
 * breathing build; none does now, and the sac moves out by up to 2.9 cm (0.07 cm on average) around the appendage. The
 * left one lies within its body's envelope: it moves the sac 1 mm at most.
 */
function heartEnvelope(
  m: HeartModel,
  A: AnchorsCached,
  hp: ChamberPose,
  x: number,
  y: number,
  z: number,
): number {
  const c = ctx;
  c.m = m;
  c.hp = hp;
  c.A = A;
  c.x = x;
  c.y = y;
  c.z = z;
  c.out = sacSample;
  rootCoordinates(c);
  classifyLeftVentricle(c);
  rvCrescent(m, hp, A, x, y, z, c.az, c.rvSdf);
  const fineFw = !m.atrialVolumeReference && !m.calibratingChambers;
  const fw = rvFreeWallAt(
    m.anatomy.rv.freeWallThicknessCm,
    hp.state.contraction,
    z,
    A.tvCenter.z + hp.tvZ,
    A.rvApexFrac * m.lv.lengthCm,
    fineFw,
  );
  const fwBase = rvFreeWallNow(m.anatomy.rv.freeWallThicknessCm, hp.state.contraction);
  const dLvEpi = c.dEllR - c.wallT - c.crestLoss;
  const dRvEpi = smin(c.rvSdf[0]!, rvInflowSdf(x, y, z, hp.valves.tv, hp.tvZ, c.rvSdf[2]!, !m.atrialVolumeReference), 0.3) - fw - rvLateralThickening(c);
  const la = A.laCenter,
    lr = A.laR,
    ra = A.raCenter,
    rar = A.raR;
  // the left atrium's height centre as its block places it (classify/atria.ts) at end-systole, the annulus down the whole
  // MAPSE then (zAnn = mapseCm·longitudinal, longitudinal 1): read from the model, no end-systolic pose built for it
  const czL = (la.z - lr.z + m.physiology.mapseCm + 0.25) / 2;
  const laaWallT = m.atrialVolumeReference ? LAA_WALL_CM : LA_WALL_ANALYTIC_CM;
  const dAppendages = smin(
    leftAppendageDistance(la, lr, czL, 1, 0, x, y, z, Boolean(m.atrialVolumeReference)) - laaWallT,
    rightAppendageLumen(A.raaBase, A.avCenter, 1, x, y, z, Boolean(m.atrialVolumeReference)) - LAA_WALL_CM,
    0.8,
  );
  const outBlend = m.atrialVolumeReference ? 0.8 : 0.5;
  // For large effusions, reflect the visceral & parietal pericardial sac onto the proximal
  // intrapericardial pulmonary root (first 46% of trunk past STJ) rather than wrapping the distal
  // extrapericardial PA/RPA in a wide fluid halo (eliminates the floating PA hook in tamponade A2C).
  const paEpi = m.anatomy.pericardium.effusionCm > 0 && !m.atrialVolumeReference
    ? paReflectionEpiDistance(A, x, y, z)
    : pulmonaryTrunkEpiDistance(A, x, y, z);
  return smin(
    smin(
      smin(dLvEpi, dRvEpi, 0.8),
      smin(
        smin(
          sdEllipsoid(x, y, z, la.x, la.y, la.z, lr.x + 0.25, lr.y + 0.25, lr.z + 0.25),
          sdEllipsoid(x, y, z, ra.x, ra.y, ra.z, rar.x + 0.22, rar.y + 0.22, rar.z + 0.22),
          0.8,
        ),
        dAppendages,
        0.8,
      ),
      0.8,
    ),
    smin(rvotEpiDistance(A, fwBase, x, y, z), paEpi, outBlend),
    outBlend,
  );
}

/**
 * The sac around the outflow tract and the trunk stays where the pericardium is anchored (sternopericardial ligaments in
 * front, the arterial reflection on the trunk) while they descend in systole (decision 111). One envelope stands for the
 * epicardial fat, the pericardium and the effusion here; moved with the tract, the effusion of the tamponade case, which
 * reaches the transducer face in the parasternal views, changed its near field with every beat.
 */
function rvotEpiDistance(
  A: AnchorsCached,
  fw: number,
  x: number,
  y: number,
  z: number,
  rvCollapse = 0,
): number {
  const colY = 1 - 0.18 * rvCollapse;
  const colR = 1 - 0.15 * rvCollapse;
  return sdCapsule(
    x,
    y,
    z,
    A.rvotA.x,
    A.rvotA.y * colY,
    A.rvotA.z,
    A.rvotB.x,
    A.rvotB.y,
    A.rvotB.z,
    A.rvotRa * colR + fw,
  );
}

/**
 * Smooth thinning weight 0..1 of the oblique sinus and superior posterior pericardial reflection behind the left
 * atrium along torso posterior (`A.laPostN`). Decomposing the transverse offset into superior (`A.colU`) and
 * left-right components keeps the full effusion around the inferior/lateral ventricles and right atrium while
 * tapering smoothly up behind the left atrial roof and aortic root where the pericardium reflects onto the
 * pulmonary veins and great vessels.
 */
export function obliqueSinusWeight(x0: number, y: number, z: number, A: AnchorsCached): number {
  const lc = A.laCentroid;
  const lr = A.laR;
  const pn = A.laPostN;
  const u = A.colU;
  const dx = x0 - lc.x;
  const dy = y - lc.y;
  const dz = z - lc.z;
  const post = dx * pn.x + dy * pn.y + dz * pn.z;
  if (post <= 0) return 0;
  const rPost = Math.hypot(pn.x * lr.x, pn.y * lr.y, pn.z * lr.z);
  const behind = post / Math.max(0.5, rPost);
  // Project transverse vector onto torso superior (u) and left-right (perpendicular to both pn and u).
  // The narrow part of the recess ends toward the pulmonary venous reflection.
  // Its superior shoulder blends into the full sac instead of following the
  // entire upper projection of the atrium as a flat shelf.
  const sup = dx * u.x + dy * u.y + dz * u.z;
  const lat2 = Math.max(0, dx * dx + dy * dy + dz * dz - post * post - sup * sup);
  const supNeg = Math.min(0, sup);
  const supExcess = Math.max(0, sup - 1.18);
  const rLat = Math.max(1.2, lr.x);
  const rInf = Math.max(1.0, lr.z);
  const footprint =
    lat2 / (rLat * rLat) + (supNeg * supNeg + 1.7 * supExcess * supExcess) / (rInf * rInf);
  const tb = Math.min(1, Math.max(0, behind / OBLIQUE_SINUS_BEHIND));
  const tf = Math.min(
    1,
    Math.max(
      0,
      (footprint - OBLIQUE_SINUS_FOOTPRINT_FROM) /
        (OBLIQUE_SINUS_FOOTPRINT_TO - OBLIQUE_SINUS_FOOTPRINT_FROM),
    ),
  );
  const wOblique = tb * tb * (3 - 2 * tb) * (1 - tf * tf * (3 - 2 * tf));
  return wOblique;
}

/**
 * Tabulate the still parietal pericardial sac around the heart once per case with an effusion:
 * around the ventricles and free walls it holds the full effusion (`heartEnvelope` at ED + effusion);
 * over the posterior left atrium (oblique sinus, along `A.laPostN`) it blends the sac radius smoothly
 * between the full effusion and the oblique-sinus radius (`OBLIQUE_SINUS_EFFUSION_CM`), staying clear
 * of the beating and swinging heart across all `poses` (ED, ES, and swing extremes). Blending the radii
 * directly with `obliqueSinusWeight` evaluated on the heart surface avoids any radial-cliff discontinuities
 * in the 48×25 spherical table while keeping the parietal sheet 100% still over the beat.
 */
export function buildParietalSac(
  m: HeartModel,
  A: AnchorsCached,
  ed: ChamberPose,
  poses: readonly ChamberPose[] = [ed],
  epicardiumAt?: (hp: ChamberPose, x0: number, y: number, z: number) => number,
): ParietalSac {
  const eff = m.anatomy.pericardium.effusionCm;
  const thin = Math.min(eff, OBLIQUE_SINUS_EFFUSION_CM);
  const reachFull = PERICARDIUM_CM + eff;
  const reachThin = PERICARDIUM_CM + thin;
  // Margin over the bilinear 48×25 table's cell slack so the interpolated still face keeps the full sinus film
  const sinusFilm = PERICARDIUM_CM + thin + 0.12;
  const C = m.boundCenter;
  const r = new Float64Array(PARIETAL_AZ_BINS * PARIETAL_POLAR_BINS);
  const envAt = (dx: number, dy: number, dz: number, t: number): number =>
    heartEnvelope(m, A, ed, C.x + dx * t, C.y + dy * t, C.z + dz * t);
  const heartAt = (dx: number, dy: number, dz: number, t: number): number => {
    const px = C.x + dx * t,
      py = C.y + dy * t,
      pz = C.z + dz * t;
    let dMin = Infinity;
    for (let k = 0; k < poses.length; k++) {
      const d = epicardiumAt!(poses[k]!, px, py, pz);
      if (d < dMin) dMin = d;
    }
    return dMin;
  };
  const findRoot = (
    fn: (t: number) => number,
    tStart: number,
    tMax: number,
  ): number => {
    let t = tStart,
      step = 0,
      f = fn(t);
    while (f < 0 && t < tMax) {
      step = Math.max(0.5 * -f, 0.02);
      t += step;
      f = fn(t);
    }
    let lo = Math.max(tStart, t - step),
      hi = Math.min(tMax, t);
    for (let k = 0; k < 10; k++) {
      const mid = 0.5 * (lo + hi);
      if (fn(mid) < 0) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  };
  for (let j = 0; j < PARIETAL_POLAR_BINS; j++) {
    const phi = (Math.PI * j) / (PARIETAL_POLAR_BINS - 1);
    const pole = j === 0 || j === PARIETAL_POLAR_BINS - 1;
    for (let i = 0; i < PARIETAL_AZ_BINS; i++) {
      // the poles are one direction for every azimuth
      if (pole && i > 0) {
        r[j * PARIETAL_AZ_BINS + i] = r[j * PARIETAL_AZ_BINS]!;
        continue;
      }
      const th = (2 * Math.PI * i) / PARIETAL_AZ_BINS;
      const dx = Math.sin(phi) * Math.cos(th),
        dy = Math.sin(phi) * Math.sin(th),
        dz = Math.cos(phi);
      const rThinEnv = findRoot((t) => envAt(dx, dy, dz, t) - reachThin, 0, m.boundRadius);
      const rFull = findRoot((t) => envAt(dx, dy, dz, t) - reachFull, rThinEnv, m.boundRadius);
      const px = C.x + dx * rThinEnv,
        py = C.y + dy * rThinEnv,
        pz = C.z + dz * rThinEnv;
      const wOblique = epicardiumAt ? obliqueSinusWeight(px, py, pz, A) : 0;
      const rMid = 0.5 * (rThinEnv + rFull);
      const wPa =
        epicardiumAt && !m.atrialVolumeReference
          ? Math.max(
              paArterialReflectionWeight(px, py, pz, A),
              paArterialReflectionWeight(C.x + dx * rMid, C.y + dy * rMid, C.z + dz * rMid, A),
              paArterialReflectionWeight(C.x + dx * rFull, C.y + dy * rFull, C.z + dz * rFull, A),
            )
          : 0;
      const wSup =
        epicardiumAt && !m.atrialVolumeReference
          ? Math.max(
              superiorAorticReflectionWeight(px, py, pz, A),
              superiorAorticReflectionWeight(C.x + dx * rMid, C.y + dy * rMid, C.z + dz * rMid, A),
              superiorAorticReflectionWeight(C.x + dx * rFull, C.y + dy * rFull, C.z + dz * rFull, A),
            )
          : 0;
      const wArterial = Math.max(wPa, wSup);
      const w = Math.max(wOblique, wArterial);
      if (w <= 0) {
        r[j * PARIETAL_AZ_BINS + i] = rFull;
        continue;
      }
      // Over the superior aortic/RPA reflection (`wSup > wOblique`), the fibrous pericardium fuses
      // tightly to the great-vessel adventitia. Leave 1 mm of clearance
      // here and a wider margin for the moving pulmonary trunk.
      const tightSup = wSup > wOblique && wPa <= 0;
      // At the distal pulmonary reflection the trunk leaves the sac.
      // Follow its moving adventitia, keeping clearance over all poses.
      const distalPa = wPa > wOblique && wPa > 0.5;
      const targetFilm = tightSup ? PERICARDIUM_CM + 0.10 : distalPa ? PERICARDIUM_CM + 0.18 : sinusFilm;
      let rSinus = findRoot(
        (t) => heartAt(dx, dy, dz, t) - targetFilm,
        tightSup || distalPa ? 0 : rThinEnv,
        rFull,
      );
      if (wArterial > wOblique) {
        const clearMargin = tightSup ? 0.06 : 0.12;
        const pad = tightSup ? 0.08 : 0.16;
        let rClear = rSinus;
        for (let t = rFull; t > rSinus; t -= 0.08) {
          if (heartAt(dx, dy, dz, t) < targetFilm + clearMargin) {
            rClear = Math.min(rFull, t + pad);
            break;
          }
        }
        rSinus = rClear;
      }
      const extraClear = wArterial > wOblique ? (tightSup ? 0.14 : 0.26) * (wArterial - wOblique) : 0;
      const sinusRadius = Math.min(rFull, rSinus + 0.03 + extraClear);
      r[j * PARIETAL_AZ_BINS + i] = rFull - (rFull - sinusRadius) * w;
    }
  }
  return { cx: C.x, cy: C.y, cz: C.z, r };
}

/**
 * Signed distance (cm, negative inside) to the full-effusion sac at a point before the swing: the distance from the
 * centre less the interpolated radius of its direction, tilted by the slope of the table (first order, as the left
 * ventricle's polar profile, lvShape.ts). Mirrored by `parietalSacDistance` in glslHeartChambers.ts.
 */
export function parietalSacDistance(sac: ParietalSac, x: number, y: number, z: number): number {
  const dx = x - sac.cx,
    dy = y - sac.cy,
    dz = z - sac.cz;
  const rho = Math.sqrt(dx * dx + dy * dy);
  const rad = Math.sqrt(rho * rho + dz * dz);
  const th = rho > 1e-6 ? Math.atan2(dy, dx) : 0;
  const phi = Math.atan2(rho, dz);
  const fi = ((th < 0 ? th + 2 * Math.PI : th) * PARIETAL_AZ_BINS) / (2 * Math.PI);
  const fj = (phi * (PARIETAL_POLAR_BINS - 1)) / Math.PI;
  const i0 = Math.min(PARIETAL_AZ_BINS - 1, Math.floor(fi));
  const i1 = i0 === PARIETAL_AZ_BINS - 1 ? 0 : i0 + 1;
  const j0 = Math.min(PARIETAL_POLAR_BINS - 2, Math.floor(fj));
  const u = fi - i0,
    v = fj - j0;
  const T = sac.r,
    row0 = j0 * PARIETAL_AZ_BINS,
    row1 = row0 + PARIETAL_AZ_BINS;
  const r00 = T[row0 + i0]!,
    r10 = T[row0 + i1]!,
    r01 = T[row1 + i0]!,
    r11 = T[row1 + i1]!;
  const r0 = r00 + (r10 - r00) * u,
    r1 = r01 + (r11 - r01) * u;
  // Round outward ridges between polar rows. Filling inward folds would expand the
  // sac into a neighbouring lung window. Keep those folds and the pole caps interpolatory.
  const mid = v - 0.5;
  let bend0 = 0, bend1 = 0;
  if (mid < 0 && j0 > 0) {
    const previous = row0 - PARIETAL_AZ_BINS;
    bend0 = T[previous + i0]! - 2 * r00 + r01;
    bend1 = T[previous + i1]! - 2 * r10 + r11;
  } else if (mid >= 0 && j0 + 2 < PARIETAL_POLAR_BINS) {
    const next = row1 + PARIETAL_AZ_BINS;
    bend0 = r00 - 2 * r01 + T[next + i0]!;
    bend1 = r10 - 2 * r11 + T[next + i1]!;
  }
  bend0 = Math.min(0, bend0);
  bend1 = Math.min(0, bend1);
  const weight = 0.5 * mid * mid;
  const bend = bend0 + (bend1 - bend0) * u;
  const R = r0 + (r1 - r0) * v + weight * bend;
  // the slope along the azimuth and the polar angle, per unit length of the surface
  const sa =
    ((r10 - r00 + (r11 - r01 - r10 + r00) * v + weight * (bend1 - bend0)) * PARIETAL_AZ_BINS) /
    (2 * Math.PI) /
    (R * Math.max(rho / Math.max(rad, 1e-6), 1e-3));
  const sp = ((r1 - r0 + mid * bend) * (PARIETAL_POLAR_BINS - 1)) / Math.PI / R;
  return (rad - R) / Math.sqrt(1 + Math.min(9, sa * sa + sp * sp));
}

/** The posterior column and parietal sac are fixed before the cardiac swing. */
function columnAt(c: ClassifyCtx): number {
  const { colU: u, colAorta: a, colSpine: s, laPostN: n } = c.A;
  return posteriorColumnDistance(
    c.x + c.hp.swingX, c.y, c.z, u.x, u.y, u.z, a.x, a.y, a.z, s.x, s.y, s.z, n.x, n.y, n.z,
  );
}

function rightAtrialEpi(c: ClassifyCtx): number {
  // The compressible 0.6 mm subepicardial layer recedes under a large
  // effusion. The 1.6 mm muscular wall and annular excursion are unchanged.
  const compression = c.m.atrialVolumeReference || c.m.calibratingChambers
    ? 0 : Math.min(1, c.hp.effusion / 2);
  const t = RA_WALL_CM - (RA_WALL_CM - RA_WALL_ANALYTIC_CM) * compression;
  return Math.min(
    c.m.atrialVolumeReference ? c.raSleeve + t : c.raSleeve - t,
    c.raBody - t, c.raaEpi, c.raColumn - t,
  );
}

function epicardialDistance(c: ClassifyCtx, atria: number, dPaEpi: number): number {
  const { m, hp, A, x, y, z, dEllR, wallT, rvSdf } = c;
  // the epicardium is the outer face of the wall shell; the sac keeps the septum's full thickness where its crest narrows
  // (decision 223), so no hole opens between the root, the crest and the atrium
  const dLvEpi = dEllR - wallT - c.crestLoss;
  // the ventricle's epicardium ends at its base (decision 380): the profile it is the outer face of closes 2-2.5 cm above
  // the mitral hinge, and where no atrium covered that cap the sac held it as fat, 1-1.4 cm thick in the left
  // atrioventricular groove beside the atrium, 3-8 cm³ in the hypertrophic case; around the root the cap stays
  const rootGap = c.rootT > -90 ? c.rootRr - c.rootR : 1e3;
  const dLvSac = smax(
    dLvEpi,
    Math.min(c.zHinge - LV_SAC_ABOVE_HINGE_CM - z, rootGap - LV_SAC_ROOT_KEEP_CM),
    0.2,
  );
  // The right ventricle's epicardium is the outer face of the wall its block draws now (rightVentricle.ts): around the
  // cavity with the outflow tract, which descends with the base, and as thick as the wall is, 35 % more in systole. With
  // the crescent alone and the end-diastolic thickness, the wall covered the visceral pericardium from a contraction of
  // 0.86 in the normal case and of 0.49 with pulmonary hypertension and stood out of the sac in end-systole, on 15 and on
  // 20 of 20 rays through the free wall; over ten phases of the twelve cases 44-391 of ~690 such rays per case met the
  // lung or the fluid. None do now.
  const fw = m.anatomy.rv.freeWallThicknessCm;
  const fineFw = !m.atrialVolumeReference && !m.calibratingChambers;
  const dRvEpi =
    rvSdf[0]! - rvLateralThickening(c) -
    rvFreeWallAt(fw, hp.state.contraction, z, A.tvCenter.z + hp.tvZ, A.rvApexFrac * m.lv.lengthCm, fineFw); // the RV block's cavity, computed just before
  const dRvotEpi = rvotEpiDistance(A, fw, x, y, z, m.atrialVolumeReference ? 0 : hp.rvCollapse);
  // the cardiac silhouette is the smooth union of the epicardial surfaces: the grooves between chambers and
  // the space between outflow and root are filled with epicardial fat, and one pericardium wraps the whole heart
  // the sac lies against the descending aorta, esophagus and vertebral body and does not run into them (decision 273)
  const outBlend = m.atrialVolumeReference ? 0.8 : 0.5;
  const groove = avGrooveBlend(c.zHinge - z) * (m.atrialVolumeReference || m.calibratingChambers || hp.effusion > 0 ? 1 : 0.55);
  const rawEpi = smin(
    smin(smin(dLvSac, dRvEpi, 0.8), atria, groove),
    smin(dRvotEpi, dPaEpi, outBlend),
    outBlend,
  );
  c.rawEpi = rawEpi;
  return smax(rawEpi, PERICARDIUM_CM - c.colDist, 0.2);
}

// The thin visceral reflection follows the free atrial wall into the
// groove. Keep the stationary parietal sheet and ventricular layer intact.
// Include its varying thickness when differentiating the outer surface.
function visceralRelief(c: ClassifyCtx, atria: number): number {
  return c.m.atrialVolumeReference || c.m.calibratingChambers || c.hp.effusion > 0 ? 0 :
    0.04 * Math.max(0, 1 - 3 * (atria - c.rawEpi));
}

export function sacSurface(q: ClassifyCtx, face: number): number {
  const surface = Math.abs(face);
  q.colDist = columnAt(q);
  if (surface === Surface.Parietal) {
    const sac = q.A.parietal!;
    const d = parietalSacDistance(sac, q.x + q.hp.swingX, q.y, q.z);
    return Math.sign(face) * parietalSdf(d, q.colDist);
  }
  rootCoordinates(q);
  lvWallFields(q);
  rvWallFields(q);
  let atria = 1e3;
  if (surface === Surface.Epicardium) {
    atrialFields(q, Surface.Epicardium);
    atria = smin(q.laEpi, rightAtrialEpi(q), 0.8);
  }
  const pa =
    q.hp.effusion > 0 && !q.m.atrialVolumeReference
      ? paReflectionEpiDistance(q.A, q.x, q.y, q.z)
      : pulmonaryTrunkEpiDistance(q.A, q.x, q.y, q.z);
  const epi = epicardialDistance(q, atria, pa);
  return face < 0 ? -epi : epi + visceralRelief(q, atria);
}

/** Intrapericardial proximal pulmonary root epicardium (first 46% past PA STJ) for analytic effusions. */
function paReflectionEpiDistance(A: AnchorsCached, x: number, y: number, z: number): number {
  return Math.min(
    sdRoundCone(
      x, y, z,
      A.rvotB.x, A.rvotB.y, A.rvotB.z,
      A.paStj.x, A.paStj.y, A.paStj.z,
      A.paRootR + PA_WALL_CM, A.paR + PA_WALL_CM,
    ),
    sdCapsule(
      x, y, z,
      A.paStj.x, A.paStj.y, A.paStj.z,
      A.paStj.x + 0.46 * (A.paEnd.x - A.paStj.x),
      A.paStj.y + 0.46 * (A.paEnd.y - A.paStj.y),
      A.paStj.z + 0.46 * (A.paEnd.z - A.paStj.z),
      A.paR + PA_WALL_CM,
    ),
  );
}

/**
 * Smooth thinning weight 0..1 at the superior arterial pericardial reflection over:
 * 1) the distal extrapericardial pulmonary artery trunk, bifurcation, and RPA/LPA branches; and
 * 2) the superior ascending aorta, transverse sinus, and RPA roof (anatomically where the serous
 *    pericardial sac reflects tightly onto the great vessels below the aortic arch, eliminating
 *    non-physiological suprasternal effusion lakes around the aortic arch and proximal ascending
 *    aorta while leaving anterior RVOT, ventricular, atrial, PLAX, A4C, and Subcostal-4C effusions
 *    completely intact).
 */
function paArterialReflectionWeight(x0: number, y: number, z: number, A: AnchorsCached): number {
  let wPa = 0;
  const xGate = Math.min(1, Math.max(0, (x0 - 0.9) / 0.95));
  const yGate = Math.min(1, Math.max(0, (y - 1.6) / 0.9));
  const zGate = Math.min(1, Math.max(0, (1.02 - z) / 1.0));
  if (xGate > 0 && yGate > 0 && zGate > 0) {
    const mx = A.paStj.x + 0.30 * (A.paEnd.x - A.paStj.x);
    const my = A.paStj.y + 0.30 * (A.paEnd.y - A.paStj.y);
    const mz = A.paStj.z + 0.30 * (A.paEnd.z - A.paStj.z);
    const dDist = Math.min(
      sdCapsule(x0, y, z, mx, my, mz, A.paEnd.x, A.paEnd.y, A.paEnd.z, A.paR + 0.2),
      sdCapsule(x0, y, z, A.paEnd.x, A.paEnd.y, A.paEnd.z, A.rpaEnd.x, A.rpaEnd.y, A.rpaEnd.z, A.rpaR + 0.2),
      sdCapsule(x0, y, z, A.paEnd.x, A.paEnd.y, A.paEnd.z, A.lpaEnd.x, A.lpaEnd.y, A.lpaEnd.z, A.lpaR + 0.2),
    );
    const prox = Math.min(1, Math.max(0, (2.8 - dDist) / 1.9));
    const sX = xGate * xGate * (3 - 2 * xGate);
    const sY = yGate * yGate * (3 - 2 * yGate);
    const sZ = zGate * zGate * (3 - 2 * zGate);
    const sP = prox * prox * (3 - 2 * prox);
    wPa = sX * sY * sZ * sP;
  }
  return wPa;
}

function superiorAorticReflectionWeight(x0: number, y: number, z: number, A: AnchorsCached): number {
  let wSup = 0;
  const zSupGate = Math.min(1, Math.max(0, (-0.55 - z) / 0.85));
  if (zSupGate > 0) {
    const post =
      (x0 - A.laCentroid.x) * A.laPostN.x +
      (y - A.laCentroid.y) * A.laPostN.y +
      (z - A.laCentroid.z) * A.laPostN.z;
    const antGate = Math.min(1, Math.max(0, (1.05 - post) / 0.85));
    if (antGate > 0) {
      const sup =
        (x0 - A.avCenter.x) * A.colU.x +
        (y - A.avCenter.y) * A.colU.y +
        (z - A.avCenter.z) * A.colU.z;
      const supGate = Math.min(1, Math.max(0, (sup - 0.1) / 1.1));
      const a0x = A.avCenter.x + 1.2 * A.avAxis.x;
      const a0y = A.avCenter.y + 1.2 * A.avAxis.y;
      const a0z = A.avCenter.z + 1.2 * A.avAxis.z;
      const a1x = A.avCenter.x + 9.5 * A.avAxis.x;
      const a1y = A.avCenter.y + 9.5 * A.avAxis.y;
      const a1z = A.avCenter.z + 9.5 * A.avAxis.z;
      const dAsc = sdCapsule(x0, y, z, a0x, a0y, a0z, a1x, a1y, a1z, A.ascR + 0.45);
      const dRpa = sdCapsule(
        x0, y, z,
        A.paEnd.x, A.paEnd.y, A.paEnd.z,
        A.rpaEnd.x, A.rpaEnd.y, A.rpaEnd.z,
        A.rpaR + 0.45,
      );
      const dGreat = Math.min(dAsc, dRpa);
      const proxGreat = Math.min(1, Math.max(0, (4.2 - dGreat) / 1.9));
      const highSupGate = Math.min(1, Math.max(0, (sup - 0.35) / 1.15));
      const sZ = zSupGate * zSupGate * (3 - 2 * zSupGate);
      const sAnt = antGate * antGate * (3 - 2 * antGate);
      const sSup = supGate * supGate * (3 - 2 * supGate);
      const sP = proxGreat * proxGreat * (3 - 2 * proxGreat);
      const sHigh = highSupGate * highSupGate * (3 - 2 * highSupGate);
      wSup = sZ * sAnt * Math.max(sSup * sP, sHigh);
    }
  }
  return wSup;
}

/** Pericardium & effusion: the outer envelope of all epicardial surfaces. True when the point is in the sac. */
export function classifyPericardium(c: ClassifyCtx): boolean {
  const { m, hp, A, x, y, z, out, nx0, ny0, nz0 } = c;
  const dPaEpi =
    hp.effusion > 0 && !m.atrialVolumeReference
      ? paReflectionEpiDistance(A, x, y, z)
      : pulmonaryTrunkEpiDistance(A, x, y, z);
  const atria = smin(c.laEpi, rightAtrialEpi(c), 0.8);
  const dEpi = epicardialDistance(c, atria, dPaEpi);
  // Beyond the support of the smooth minimum the atria cannot affect its
  // derivative. The extra margin covers the finite stencil at the boundary.
  const surface = atria - c.rawEpi > AV_GROOVE_BLEND_CM + 0.1 ? Surface.Ventricles : Surface.Epicardium;
  // the parietal layer over an effusion is the fixed sac (ParietalSac), read at the point before the tamponade swing: the
  // heart beats and swings inside it, including over the oblique sinus where the still sac clears all cycle extremes.
  const sac = A.parietal;
  const x0 = x + hp.swingX;
  const par =
    hp.effusion > 0 && sac ? parietalSdf(parietalSacDistance(sac, x0, y, z), c.colDist) : 1e3;
  c.parietal = par;
  if (dEpi < 0) {
    setSample(out, Tissue.Fat, dEpi, nx0, ny0, nz0, x, y, z, 0, Structure.EpicardialFat);
    return true;
  }
  const visceral = PERICARDIUM_CM - visceralRelief(c, atria);
  if (dEpi < visceral) {
    setSample(
      out,
      Tissue.Pericardium,
      -Math.min(Math.max(dEpi, 0), visceral - Math.max(dEpi, 0)),
      nx0,
      ny0,
      nz0,
      x,
      y,
      z,
      0,
      Structure.Pericardium,
    );
    setSurfaceNormal(c, sacSurface, dEpi < visceral - dEpi ? -surface : surface);
    return true;
  }
  if (par < 0) {
    // Carry the mediastinal fat along the moving branch vessels where
    // they traverse the reflection. Leave a fluid film against the
    // fixed parietal layer, even at the extremes of cardiac swing.
    if (!m.atrialVolumeReference && par < -PERICARDIUM_CM) {
      const sleeve = Math.max(pulmonaryTrunkDistance(A, hp.pvZ, x, y, z) - PA_WALL_CM - 0.23, par + PERICARDIUM_CM);
      if (sleeve < 0) {
        setSample(out, Tissue.Fat, sleeve, nx0, ny0, nz0, x, y, z, 0, Structure.EpicardialFat);
        return true;
      }
    }
    setSample(
      out,
      Tissue.Fluid,
      Math.max(par, visceral - dEpi),
      nx0,
      ny0,
      nz0,
      x,
      y,
      z,
      0,
      Structure.PericardialEffusion,
    );
    return true;
  }
  if (par < PERICARDIUM_CM) {
    setSample(
      out, Tissue.Pericardium, -Math.min(par, PERICARDIUM_CM - par),
      nx0, ny0, nz0, x0, y, z, 0, Structure.Pericardium,
    );
    setSurfaceNormal(c, sacSurface, par < PERICARDIUM_CM - par ? -Surface.Parietal : Surface.Parietal);
    return true;
  }
  // outside the sac: how far beyond the parietal pericardium, or beyond the wall of the ascending aorta, which leaves
  // the sac — what the thorax classifier needs to wrap the lungs around the heart (decision 144)
  const dSac = Math.min(dEpi - visceral, par - PERICARDIUM_CM);
  const dRoot = c.rootT > -90 ? c.rootRr - c.rootR - AORTIC_ROOT_WALL_CM : dSac;
  // The pericardial reflection turns onto the root at the atrial groove.
  // Round this external contact over one root-wall thickness, so the lung
  // cannot enter the cusp between the two surfaces as the atria empty.
  const dContact = c.rootT > -90 && !m.atrialVolumeReference && !m.calibratingChambers && hp.effusion <= 0
    ? smin(dSac, dRoot, AORTIC_ROOT_WALL_CM) : Math.min(dSac, dRoot);
  // in front of the pulmonary trunk the mediastinum's fat stands between the trunk and the lung, as far as the point lies
  // in front of the trunk's middle, the torso's anterior direction read in the heart frame (decision 336)
  const dTrunkFront = trunkFrontDistance(m, A, x, y, z, dPaEpi);
  out.sdf = Math.min(dContact, dTrunkFront);
  return false;
}
