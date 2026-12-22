import { extremeState, restAorticArch } from '@/simulator/anatomy/anchors';
import { mitralShortAxisControl, type MitralImagingGeometry } from './mitralShortAxis';
import { framePlaxAtrium } from './plaxAtrialFraming';
import type { HeartClassifier } from '@/simulator/anatomy/sceneClassifier';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Tissue } from '@/simulator/anatomy/tissue';
import type { Vec3 } from '@/core/vec3';
import { add, cross, degToRad, dot, normalize, radToDeg, scale, sub, v3 } from '@/core/vec3';
import type { HeartModel } from '@/simulator/anatomy/heartModel';
import type { VolumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { lvProfileG } from '@/simulator/anatomy/lvShape';
import { AV_COAPTATION_HEIGHT, ROOT_SINUS_T } from '@/simulator/anatomy/aorticValve';
import {
  anchorsCached,
  heartDirToTorso,
  heartLandmarks,
  heartToTorso,
} from '@/simulator/anatomy/heartModel';
import {
  clampToIntercostal,
  isAnteriorLung,
  isInRib,
  ribCenterY,
  ribIndexAt,
  skinNormal,
  skinZ,
  snapToIntercostal,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';
import {
  beamFrameFromPose,
  controlAimingAt,
  gripAt,
  nudgedControl,
  poseFromControl,
  probeCompressionCm,
  type BeamFrame,
  type ProbeControl,
} from '@/simulator/probe/pose';

export {
  VIEW_TARGETS,
  buildViewTargets,
  getViewTarget,
  type LandmarkRequirement,
  type ViewTarget,
  type WindowId,
} from './viewDefinitions';
import { getViewTarget, REFERENCE_LV_LENGTH_CM, type ViewTarget } from './viewDefinitions';

export type PresetImagingGeometry = MitralImagingGeometry &
  Partial<Pick<VolumeHeart, 'aorticTipFrame' | 'crux' | 'ivcOffset' | 'leftAtrialCentre' | 'rightAtrialCentre' | 'tricuspidCentre' | 'swings'>>;

export function skinPointOnPlane(
  thorax: ThoraxModel,
  plane: { target: Vec3; normal: Vec3 },
  preferred: { u: number; v: number },
  maxShiftCm = 2.5,
): { u: number; v: number } {
  const n = plane.normal;
  const inSkin = Math.hypot(n.x, n.y);
  if (inSkin < 1e-3) return preferred;
  const dx = n.x / inSkin,
    dy = n.y / inSkin;
  let u = preferred.u,
    v = preferred.v;
  for (let iter = 0; iter < 4; iter++) {
    const p = v3(u, v, skinZ(thorax, u, v));
    const err = dot(n, sub(p, plane.target));
    const t = -err / (n.x * dx + n.y * dy);
    u += dx * t;
    v += dy * t;
  }
  const shift = Math.hypot(u - preferred.u, v - preferred.v);
  if (shift > maxShiftCm) {
    const k = maxShiftCm / shift;
    u = preferred.u + (u - preferred.u) * k;
    v = preferred.v + (v - preferred.v) * k;
  }
  return { u, v };
}

/**
 * Share of the sector's rays (80°, 17 rays) that meet lung before the depth of the view target: what a sonographer
 * sees when choosing between two intercostal spaces. The renderer draws only reverberation behind the pleura.
 */
export function lungOcclusion(thorax: ThoraxModel, control: ProbeControl, target: Vec3): number {
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const reach = dot(sub(target, beam.origin), beam.forward);
  const RAYS = 17;
  let blocked = 0;
  for (let i = 0; i < RAYS; i++) {
    const a = (i / (RAYS - 1) - 0.5) * ((80 * Math.PI) / 180);
    const dir = add(scale(beam.forward, Math.cos(a)), scale(beam.lateral, Math.sin(a)));
    for (let r = 0.25; r < reach; r += 0.25) {
      const p = add(beam.origin, scale(dir, r));
      if (isAnteriorLung(thorax, p.x, p.y, p.z)) {
        blocked++;
        break;
      }
    }
  }
  return blocked / RAYS;
}

/**
 * Share of the left ventricular wall drawn by a probe control that lies behind lung or rib: the mid-wall surface of the
 * resting ventricle, sampled within 0.5 cm of the image plane and inside the 80° sector, with lung or a rib anywhere
 * between the probe and the sample. The renderer shows only reverberation behind the pleura and a bone shadow behind a
 * rib, so this is the wall the image loses. Ribs count since decision 215: the search for the most on-axis apical point
 * otherwise took the space below in the artifact case, where rib shadows left no landmark in sight.
 */
export function ventricleHiddenShare(
  heart: HeartModel,
  thorax: ThoraxModel,
  control: ProbeControl,
  levels = 12,
  azimuths = 48,
): number {
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const { lengthCm: L, rMax, shape } = heart.lv;
  const halfSector = (40 * Math.PI) / 180;
  let seen = 0,
    hidden = 0;
  for (let zi = 1; zi <= levels; zi++) {
    const zeta = zi / (levels + 1);
    const r = rMax * lvProfileG(shape, zeta) + 0.45;
    for (let k = 0; k < azimuths; k++) {
      const phi = (k / azimuths) * 2 * Math.PI;
      const pT = heartToTorso(
        heart.frame,
        v3(r * Math.cos(phi), r * shape.ratio * Math.sin(phi), zeta * L),
      );
      const d = sub(pT, beam.origin);
      if (Math.abs(dot(d, beam.normal)) > 0.5) continue;
      const dep = dot(d, beam.forward);
      if (dep <= 0 || Math.abs(Math.atan2(dot(d, beam.lateral), dep)) > halfSector) continue;
      seen++;
      const len = Math.hypot(d.x, d.y, d.z);
      for (let t = 0.25; t < len; t += 0.25) {
        const q = add(beam.origin, scale(d, t / len));
        if (isAnteriorLung(thorax, q.x, q.y, q.z) || isInRib(thorax, q.x, q.y, q.z)) {
          hidden++;
          break;
        }
      }
    }
  }
  return seen ? hidden / seen : 0;
}

/** Half-height of the probe face across the ribs: the probe stays this far from the rib surfaces (cm). */
const APICAL_FACE_MARGIN_CM = 0.6;
const APICAL_PRESSURE = 0.6;
/** Share of the ventricle lung and ribs may hide in the four- and two-chamber views before the probe leaves the axis (decisions 83, 215). */
const APICAL_LUNG_TOLERANCE = 0.1;

/**
 * The canonical solutions (the apical and subcostal windows, the suprasternal plane and each view's beam), memoised per
 * heart and thorax object. `buildCaseModels` builds both once per patient state and nothing changes them afterwards, so
 * their identity is the whole key: a pair holds at most one solution per view and window, and they go with it. The keys
 * were strings of some thorax fields, the lung border among them, in maps that lived as long as the heart: fed the
 * thorax of each frame in free breathing, every view analysis solved its window again (A4C 29 ms on average against
 * 0.35 ms in expiration, suprasternal 30 against 0.25) and 12 s at the A4C preset left 433 solutions in them.
 */
const canonicalSolutions = new WeakMap<object, WeakMap<ThoraxModel, Map<string, unknown>>>();
let canonicalSolves = 0;

function canonicalSolution<T>(
  anatomy: object,
  thorax: ThoraxModel,
  key: string,
  solve: () => T,
): T {
  let byThorax = canonicalSolutions.get(anatomy);
  if (!byThorax) canonicalSolutions.set(anatomy, (byThorax = new WeakMap()));
  let solutions = byThorax.get(thorax);
  if (!solutions) byThorax.set(thorax, (solutions = new Map()));
  if (solutions.has(key)) return solutions.get(key) as T;
  const solved = solve();
  canonicalSolves++;
  solutions.set(key, solved);
  return solved;
}

/**
 * How many canonical solutions this process has computed: one per view and window for each patient state, as long as
 * the callers pass the models `buildCaseModels` made and not a thorax rebuilt for every frame (tests watch it).
 */
export function canonicalSolveCount(): number {
  return canonicalSolves;
}

/** The apical window: where the probe sits, and whether its planes turn about the long axis (decision 215). */
export interface ApicalWindow {
  u: number;
  v: number;
  onAxis: boolean;
}

/**
 * Where the LV long axis of the apical views meets the mitral level (decision 215), as a share of the way from the axis of
 * the cavity profile (0) to the centre of the mitral annulus (1), which lies 0.9 cm behind it. The guideline draws the long
 * axis from the apex to the mid mitral annulus (Lang et al., JASE 2015), but in this model a four-chamber plane through
 * the mitral centre cut the basal inferior and inferolateral segments (4 and 5) at the base, and one through the cavity
 * axis grazed the aortic root (0.18 % of the sector): halfway, the four apical views show exactly the walls of the
 * guideline's Figure 4.
 */
const APICAL_AXIS_BASE_SHARE = 0.5;

/** The LV long axis of the apical views in the torso (decision 215): from the cavity apex to the middle of its base. */
export function apicalAxis(heart: HeartModel): { apex: Vec3; dir: Vec3 } {
  const apex = heartToTorso(heart.frame, v3(0, 0, heart.lv.lengthCm));
  const mv = anchorsCached(heart).mvCenter;
  const base = heartToTorso(
    heart.frame,
    v3(mv.x * APICAL_AXIS_BASE_SHARE, mv.y * APICAL_AXIS_BASE_SHARE, mv.z),
  );
  return { apex, dir: normalize(sub(base, apex)) };
}

/** Beam origin of a probe at a skin point: pushed under the skin by the apical probe pressure. */
function apicalOrigin(thorax: ThoraxModel, s: { u: number; v: number }): Vec3 {
  return add(
    v3(s.u, s.v, skinZ(thorax, s.u, s.v)),
    scale(skinNormal(thorax, s.u, s.v), -probeCompressionCm(APICAL_PRESSURE)),
  );
}

/**
 * Point of the long axis the apical planes pass through, as a share of the ventricle's length from the apex (decision
 * 215). With the probe on the axis every point gives the same plane; a few degrees off it (the dilated ventricles, 5-11°)
 * a plane through the apex put the whole error at the base, where the four-chamber view cut the basal inferior and
 * inferolateral segments (HFrEF score 96 → 92), and the middle of the cavity shares it between apex and base.
 */
const APICAL_PLANE_PIVOT = 0.5;

/** Depth (cm) within which a rib or lung on a ray of the sector shadows what lies beyond it in an apical view. */
const APICAL_NEAR_FIELD_CM = 4;

/** Share of 33 rays across the 80° sector that meet a rib or lung within the near field of a probe control. */
export function nearFieldBlockedShare(thorax: ThoraxModel, control: ProbeControl): number {
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const RAYS = 33;
  let blocked = 0;
  for (let i = 0; i < RAYS; i++) {
    const a = (i / (RAYS - 1) - 0.5) * ((80 * Math.PI) / 180);
    const dir = add(scale(beam.forward, Math.cos(a)), scale(beam.lateral, Math.sin(a)));
    for (let r = 0.1; r < APICAL_NEAR_FIELD_CM; r += 0.1) {
      const p = add(beam.origin, scale(dir, r));
      if (isInRib(thorax, p.x, p.y, p.z) || isAnteriorLung(thorax, p.x, p.y, p.z)) {
        blocked++;
        break;
      }
    }
  }
  return blocked / RAYS;
}

/**
 * Skin point of an apical view aimed at its own target (the five-chamber and RV-focused views, decision 217): the probe
 * slides within the rib-free band of its intercostal space, up to 1.5 cm along it, to the point from which the fewest rays
 * of the sector meet a rib or lung before 4 cm, the nearest to the apical window among equals. Turned 45° from the
 * four-chamber view, the five-chamber sector crossed the space obliquely and a rib shadowed a quarter of its septal half
 * (the right ventricle) in three cases of four.
 */
function clearedApicalSkin(
  thorax: ThoraxModel,
  window: { u: number; v: number },
  target: Vec3,
  right: Vec3,
): { u: number; v: number } {
  let best = window;
  let bestShare = nearFieldBlockedShare(
    thorax,
    controlAimingAt(thorax, window.u, window.v, target, right, APICAL_PRESSURE),
  );
  let bestDist = 0;
  for (let du = -1.5; du <= 1.5 + 1e-9; du += 0.25)
    for (const dv of [-0.3, 0, 0.3]) {
      const s = clampToIntercostal(thorax, window.u + du, window.v + dv, APICAL_FACE_MARGIN_CM);
      const share = nearFieldBlockedShare(
        thorax,
        controlAimingAt(thorax, s.u, s.v, target, right, APICAL_PRESSURE),
      );
      const dist = Math.hypot(s.u - window.u, s.v - window.v);
      if (share < bestShare - 1e-9 || (Math.abs(share - bestShare) < 1e-9 && dist < bestDist)) {
        best = s;
        bestShare = share;
        bestDist = dist;
      }
    }
  return best;
}

/**
 * The apical views whose planes contain the LV long axis (decision 215). The RV-focused view turned about it too until the
 * review of decision 215 found it: its preset lost the RV, the tricuspid valve and the right atrium, all required.
 */
const TURNS_ABOUT_AXIS: ReadonlySet<string> = new Set(['a4c', 'a2c', 'a3c']);

/**
 * Probe control of an apical view from a skin point (decision 215): the image plane contains the line from the beam origin
 * to the middle of the long axis, turned about it to the view's azimuth (its `planeRight`), and the sector centre leans
 * `sectorAimDeg` off that line inside the plane. The five-chamber view is a tilt, not a turn about the axis, and keeps its
 * target.
 */
export function apicalAxisControl(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  skin: { u: number; v: number },
): ProbeControl {
  const O = apicalOrigin(thorax, skin);
  const ax = apicalAxis(heart);
  const a = normalize(sub(add(ax.apex, scale(ax.dir, APICAL_PLANE_PIVOT * heart.lv.lengthCm)), O));
  const right = canonicalPlane(view, heart).right;
  const rv = normalize(sub(right, scale(a, dot(right, a))));
  const phi = ((view.sectorAimDeg ?? 0) * Math.PI) / 180;
  const fwd = normalize(add(scale(a, Math.cos(phi)), scale(rv, Math.sin(phi))));
  const rgt = normalize(sub(scale(rv, Math.cos(phi)), scale(a, Math.sin(phi))));
  return controlAimingAt(thorax, skin.u, skin.v, add(O, scale(fwd, 10)), rgt, APICAL_PRESSURE);
}

/**
 * Heart-frame point of the line the apical probe followed until decision 215 (decision 139): from 1.2 cm septal and 1.5 cm
 * inferior of the mitral centre through the cavity apex, 15-16° off the long axis. It placed the apex and walls in the
 * sector as CAMUS images show them, and it is still the probe's line where lung or ribs close the window on the axis.
 */
const OFF_AXIS_PROBE_AIM: Vec3 = v3(-1.2, -1.5, 1.5);

/** Where the line from the cavity apex along `out` leaves the chest, with the beam origin pushed under the skin on it. */
function apicalExit(thorax: ThoraxModel, apex: Vec3, out: Vec3): { u: number; v: number } {
  const compress = probeCompressionCm(APICAL_PRESSURE);
  // signed height of the skin point above the beam origin at s cm along the line (positive once outside)
  const above = (s: number): { h: number; u: number; v: number } => {
    const p = add(apex, scale(out, s));
    const q = add(p, scale(skinNormal(thorax, p.x, p.y), compress));
    return { h: q.z - skinZ(thorax, q.x, q.y), u: q.x, v: q.y };
  };
  let lo = 0,
    hi = 0.25;
  while (above(hi).h < 0 && hi < 25) {
    lo = hi;
    hi += 0.25;
  }
  for (let i = 0; i < 24; i++) {
    const mid = (lo + hi) / 2;
    if (above(mid).h < 0) lo = mid;
    else hi = mid;
  }
  const e = above(hi);
  return { u: e.u, v: e.v };
}

/**
 * The skin point of every apical view (decisions 139 and 215). A sonographer finds the apex beat and aims down the
 * ventricle, then rotates the probe in place for the two-, three- and five-chamber views. The probe goes where the line to
 * the cavity apex runs closest to the LV long axis (`apicalAxis`): the rib-free bands of the intercostal space where the
 * axis leaves the chest and of its neighbours, among the points from which lung and ribs hide at most a tenth of the
 * ventricle in the four-chamber view. When the window on the axis is closed — lung and ribs over the apex, the difficult
 * and artifact windows — the probe keeps the placement of decision 139 (the line from `OFF_AXIS_PROBE_AIM`, sliding
 * medially along the space while lung or ribs hide the four- or two-chamber ventricle, decision 83), which is kept unless the
 * on-axis point hides at most 5 % more: in the normal case the probe line now runs 1.5° from the axis instead of 15°.
 */
export function apicalSkinPoint(heart: HeartModel, thorax: ThoraxModel): ApicalWindow {
  return canonicalSolution(heart, thorax, 'apical-window', () => solveApicalSkinPoint(heart, thorax));
}
function solveApicalSkinPoint(heart: HeartModel, thorax: ThoraxModel): ApicalWindow {
  const { apex, dir } = apicalAxis(heart);
  const a4c = getViewTarget('a4c');
  const a2c = getViewTarget('a2c');
  const hiddenA4c = (s: { u: number; v: number }, levels = 12, azimuths = 48): number =>
    ventricleHiddenShare(heart, thorax, apicalAxisControl(a4c, heart, thorax, s), levels, azimuths);
  const hiddenOnAxis = (s: { u: number; v: number }): number =>
    Math.max(
      hiddenA4c(s),
      ventricleHiddenShare(heart, thorax, apicalAxisControl(a2c, heart, thorax, s)),
    );

  // on the axis: the most on-axis rib-free point that leaves the ventricle in sight
  const exit = apicalExit(thorax, apex, scale(dir, -1));
  const angle = (s: { u: number; v: number }): number =>
    Math.acos(Math.min(1, dot(normalize(sub(apex, apicalOrigin(thorax, s))), dir)));
  const k0 = Math.floor(ribIndexAt(thorax, exit.u, exit.v));
  const cands: { u: number; v: number; angle: number }[] = [];
  for (const k of [k0, k0 - 1, k0 + 1])
    for (let du = -4; du <= 2 + 1e-9; du += 0.25) {
      const u = exit.u + du;
      const mid = (ribCenterY(thorax, k, u) + ribCenterY(thorax, k + 1, u)) / 2;
      for (const dv of [0, -0.3, 0.3, -0.6, 0.6]) {
        const s = clampToIntercostal(thorax, u, mid + dv, APICAL_FACE_MARGIN_CM);
        cands.push({ ...s, angle: angle(s) });
      }
    }
  cands.sort((p, q) => p.angle - q.angle);
  let onAxis: { u: number; v: number } | null = null;
  for (const c of cands.slice(0, 80))
    if (hiddenA4c(c, 6, 24) <= APICAL_LUNG_TOLERANCE) {
      onAxis = { u: c.u, v: c.v };
      break;
    }

  // decision 139's placement: the off-axis line, sliding medially while lung or ribs hide the ventricle (decision 83)
  const offExit = apicalExit(
    thorax,
    apex,
    normalize(sub(apex, heartToTorso(heart.frame, OFF_AXIS_PROBE_AIM))),
  );
  let off = clampToIntercostal(thorax, offExit.u, offExit.v, APICAL_FACE_MARGIN_CM);
  const planes = [getViewTarget('a4c'), getViewTarget('a2c')].map((v) => canonicalPlane(v, heart));
  const hiddenOld = (p: { u: number; v: number }): number =>
    Math.max(
      ...planes.map((pl) =>
        ventricleHiddenShare(
          heart,
          thorax,
          controlAimingAt(thorax, p.u, p.v, pl.target, pl.right, APICAL_PRESSURE),
        ),
      ),
    );
  if (hiddenOld(off) > APICAL_LUNG_TOLERANCE) {
    const stops = [off];
    for (let d = 0.5; d <= 4; d += 0.5)
      stops.push(clampToIntercostal(thorax, off.u - d, off.v, APICAL_FACE_MARGIN_CM));
    const hid = stops.map(hiddenOld);
    const tolerated = Math.max(APICAL_LUNG_TOLERANCE, Math.min(...hid) + 0.05);
    off = stops[hid.findIndex((h) => h <= tolerated + 1e-9)]!;
  }

  // each placement judged with its own planes: turned about the axis, or aimed at the views' targets (decision 139)
  return onAxis && hiddenOnAxis(onAxis) <= hiddenOld(off) + 0.05
    ? { ...onAxis, onAxis: true }
    : { u: off.u, v: off.v, onAxis: false };
}

/**
 * Distance from the image plane within which the view engine counts a landmark as seen (`testLandmark`): 0.45 cm plus
 * 0.55 of the landmark's radius.
 */
export function landmarkReachCm(radius: number): number {
  return 0.45 + 0.55 * radius;
}

/**
 * How much nearer the plane the solved subcostal view keeps a required landmark than an optional one: the smallest weight
 * of those tried (1, 1.15, 1.25, 1.3, 1.35) that keeps every required landmark and the mitral valve within reach in the
 * twelve cases. Without it the interatrial septum, which the view requires, fell 13 % beyond.
 */
const REQUIRED_LANDMARK_WEIGHT = 1.35;
/** The subcostal window never climbs above the costal margin (cm, skin coordinate v). */
const COSTAL_MARGIN_V = -8.5;

type Plane = { target: Vec3; right: Vec3; down: Vec3; normal: Vec3 };

/**
 * The subcostal four-chamber view (decision 167). The four-chamber plane of the heart is close to transverse (its normal
 * 0.86 cranial in the normal case) and meets the front of the body 6-8 cm below the sternal notch, above the costal
 * margin: from below the xiphoid it can only be seen tilted. The declared plane through the subxiphoid window, the crux
 * and a point between the RV and the LA stood 30° from it and left the left atrium, the interatrial septum and both
 * atrioventricular valves 1.3-1.9 reaches out of the plane (33-38 points in its own view, the expert panel). A
 * sonographer slides the probe up to the costal margin and tilts it until the four chambers, the septum and both valves
 * show together: the window is where the four-chamber plane leaves the skin, held at or below the costal margin, and
 * the plane through it is the one that keeps the view's landmarks nearest (the largest distance in units of the view
 * engine's reach, minimised), 6-11° from the four-chamber plane in the twelve cases. The beam aims at the crux projected
 * onto it.
 */
export function subcostalFourChamber(
  heart: HeartModel,
  thorax: ThoraxModel,
  volume?: PresetImagingGeometry,
): { u: number; v: number; plane: Plane } {
  const hasVol = Boolean(volume?.swings && volume.leftAtrialCentre && volume.rightAtrialCentre);
  return canonicalSolution(hasVol ? volume! : heart, thorax, 'subcostal-4c', () =>
    solveSubcostalFourChamber(heart, thorax, hasVol ? volume : undefined),
  );
}
function solveSubcostalFourChamber(
  heart: HeartModel,
  thorax: ThoraxModel,
  volume?: PresetImagingGeometry,
): { u: number; v: number; plane: Plane } {
  const view = getViewTarget('subcostal-4c');
  const fourChamber = canonicalPlane(getViewTarget('a4c'), heart);
  const onPlane = skinPointOnPlane(thorax, fourChamber, view.skin, 3.0);
  const u = onPlane.u,
    v = Math.min(COSTAL_MARGIN_V, onPlane.v);
  // the beam leaves the origin the probe pressure pushes under the skin, as controlAimingAt aims it (decision 139)
  const w = add(
    v3(u, v, skinZ(thorax, u, v)),
    scale(skinNormal(thorax, u, v), -probeCompressionCm(0.6)),
  );
  const all = new Map(heartLandmarks(heart).map((l) => [l.id, l]));
  const volLa = volume?.leftAtrialCentre ? v3(...volume.leftAtrialCentre) : null;
  const volRa = volume?.rightAtrialCentre ? v3(...volume.rightAtrialCentre) : null;
  const volTv = volume?.tricuspidCentre ? v3(...volume.tricuspidCentre) : null;
  const volIas = volLa && volRa ? scale(add(volLa, volRa), 0.5) : null;
  // a landmark the view requires weighs more than an optional one: it is kept nearer the plane when not all can be
  const marks = view.requiredLandmarks.map((r) => {
    const l = all.get(r.landmarkId)!;
    const pH =
      r.landmarkId === 'la' && volLa
        ? volLa
        : r.landmarkId === 'ra' && volRa
          ? volRa
          : r.landmarkId === 'ias' && volIas
            ? volIas
            : r.landmarkId === 'tv' && volTv
              ? volTv
              : r.landmarkId === 'rv-inferior' && volTv
                ? v3(l.p.x, volTv.y - 0.35, l.p.z)
                : l.p;
    return {
      d: sub(heartToTorso(heart.frame, pH), w),
      reach: landmarkReachCm(l.radius) / (r.required ? REQUIRED_LANDMARK_WEIGHT : 1),
    };
  });
  const worstAt = (theta: number, phi: number, bound: number): number => {
    const n = v3(Math.sin(theta) * Math.cos(phi), Math.sin(theta) * Math.sin(phi), Math.cos(theta));
    let worst = 0;
    for (const m of marks) {
      worst = Math.max(worst, Math.abs(dot(m.d, n)) / m.reach);
      if (worst >= bound) break;
    }
    return worst;
  };
  const deg = Math.PI / 180;
  let best = { worst: Infinity, theta: 0, phi: 0 };
  for (let t = 0; t <= 180; t += 2)
    for (let f = 0; f < 360; f += 2) {
      const e = worstAt(t * deg, f * deg, best.worst);
      if (e < best.worst) best = { worst: e, theta: t * deg, phi: f * deg };
    }
  const coarse = { ...best };
  for (let dt = -2; dt <= 2; dt += 0.25)
    for (let df = -2; df <= 2; df += 0.25) {
      const e = worstAt(coarse.theta + dt * deg, coarse.phi + df * deg, best.worst);
      if (e < best.worst)
        best = { worst: e, theta: coarse.theta + dt * deg, phi: coarse.phi + df * deg };
    }
  const normal = v3(
    Math.sin(best.theta) * Math.cos(best.phi),
    Math.sin(best.theta) * Math.sin(best.phi),
    Math.cos(best.theta),
  );
  const crux = heartToTorso(heart.frame, view.target);
  const target = sub(crux, scale(normal, dot(sub(crux, w), normal)));
  const down = normalize(sub(target, w));
  const r = cross(down, normal);
  const right = dot(r, heartDirToTorso(heart.frame, view.planeRight)) < 0 ? scale(r, -1) : r;
  return { u, v, plane: { target, right, down, normal: normalize(cross(right, down)) } };
}

/** The acquired plane passes through the real notch and is fitted to the arch: its centre line, the proximal descending
 * aorta and the origins of the supra-aortic trunks (decision 302). Aimed at the crest and the descending junction alone,
 * it kept the descending aorta and the trunks at the edge of the slice. It does not move anatomy or bypass the
 * manubrium/lung classifiers. BSE adult minimum dataset (Robinson et al. 2020, DOI 10.1530/ERP-20-0026): SSN arch and
 * descending aorta.
 */
export function suprasternalPlane(heart: HeartModel, thorax: ThoraxModel) {
  return canonicalSolution(heart, thorax, 'suprasternal', () =>
    solveSuprasternalPlane(heart, thorax),
  );
}
function solveSuprasternalPlane(heart: HeartModel, thorax: ThoraxModel) {
  const landmarks = heartLandmarks(heart);
  const point = (id: string) => heartToTorso(heart.frame, landmarks.find((l) => l.id === id)!.p);
  const descending = point('arch-descending-junction');
  // the arch's centre line from the distal ascending aorta to the proximal descending one (path points 8-48: the
  // ascending tube ends at 16, the crest is 32, the descending junction 48), plus 1.5 cm of descending aorta below it
  const geometry = restAorticArch(heart);
  const path = geometry.arch;
  const along = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48].map((i) =>
    heartToTorso(heart.frame, path[i]!.p),
  );
  along.push({ ...descending, y: descending.y - 1.5 });
  const ascending = along[1]!;
  // what the fit keeps in the plane, with its weight: the arch's centre line, the proximal descending aorta (it runs
  // away from the notch and leaves the slice first) and the origins of the three supra-aortic trunks
  // weights: the arch 1, the proximal descending aorta 3 and the trunks' origins and first centimetre 3; the distal
  // ascending aorta, which no plane through the notch reaches together with the trunks while the root axis points back
  // (docs/LIMITATIONS.md), 0
  const fitted: { p: Vec3; w: number }[] = [
    ...along.map((p, i) => ({ p, w: i < 3 ? 0 : i >= along.length - 3 ? 3 : 1 })),
    { p: { ...descending, y: descending.y - 3 }, w: 3 },
    ...geometry.branches.flatMap((b) => [
      { p: heartToTorso(heart.frame, b[0]!.p), w: 3 },
      { p: heartToTorso(heart.frame, b[Math.min(b.length - 1, 4)]!.p), w: 3 },
    ]),
  ];
  const heartPose = computeHeartPose(heart, extremeState(heart, false));
  const classify = sceneClassifier({ heart, heartPose, thorax }),
    sample = makeSample();
  const deg = Math.PI / 180;
  // the plane through the beam's origin nearest the arch: the normal that minimises the weighted squared distances of
  // the fitted points (a coarse then fine search over the sphere, as for the subcostal four-chamber plane)
  const fitPlane = (origin: Vec3): Vec3 => {
    const offsets = fitted.filter((f) => f.w > 0).map(({ p, w }) => ({ d: sub(p, origin), w }));
    const cost = (theta: number, phi: number): number => {
      const n = v3(
        Math.sin(theta) * Math.cos(phi),
        Math.sin(theta) * Math.sin(phi),
        Math.cos(theta),
      );
      let sum = 0;
      for (const { d, w } of offsets) sum += w * dot(d, n) ** 2;
      return sum;
    };
    let fit = { c: Infinity, theta: 0, phi: 0 };
    for (let t = 0; t <= 180; t += 4)
      for (let f = 0; f < 360; f += 4) {
        const c = cost(t * deg, f * deg);
        if (c < fit.c) fit = { c, theta: t * deg, phi: f * deg };
      }
    const coarse = { ...fit };
    for (let dt = -4; dt <= 4; dt += 0.5)
      for (let df = -4; df <= 4; df += 0.5) {
        const c = cost(coarse.theta + dt * deg, coarse.phi + df * deg);
        if (c < fit.c) fit = { c, theta: coarse.theta + dt * deg, phi: coarse.phi + df * deg };
      }
    return v3(
      Math.sin(fit.theta) * Math.cos(fit.phi),
      Math.sin(fit.theta) * Math.sin(fit.phi),
      Math.cos(fit.theta),
    );
  };
  const originAt = (u: number, v: number): Vec3 =>
    poseFromControl(thorax, { u, v, rotationDeg: 0, tiltDeg: 0, rockDeg: 0, pressure: 0.6 })
      .position;
  // A bounded search inside the notch, analogous to choosing the accessible intercostal space: each point's own plane,
  // and the lung or bone on the way to the fitted points projected into it (what that plane's image would lose). The
  // point used to be chosen on rays to fixed targets, before the plane, and the plane then crossed a clavicle or lung.
  // These are acquisition bounds (cm), not patient-specific notch measurements.
  let best = { cost: Infinity, u: 0, v: 10.5, normal: v3(1, 0, 0), origin: originAt(0, 10.5) };
  for (const u of [0, -0.5, 0.5, -1, 1, -1.5, 1.5])
    for (const v of [10.5, 10, 11]) {
      const origin = originAt(u, v);
      const normal = fitPlane(origin);
      let blocked = 0,
        total = 0;
      for (const { p, w } of fitted) {
        if (w <= 0) continue;
        const inPlane = sub(p, scale(normal, dot(sub(p, origin), normal)));
        const delta = sub(inPlane, origin),
          distance = Math.hypot(delta.x, delta.y, delta.z),
          direction = scale(delta, 1 / distance);
        total += w;
        for (let r = 0.05; r < distance; r += 0.1) {
          const q = add(origin, scale(direction, r));
          classify(q.x, q.y, q.z, sample);
          if (
            sample.tissue === Tissue.Lung ||
            sample.tissue === Tissue.Bone ||
            sample.tissue === Tissue.Spine
          ) {
            blocked += w;
            break;
          }
        }
      }
      const cost = blocked / total + 0.01 * (Math.abs(u) + Math.abs(v - 10.5));
      if (cost < best.cost) best = { cost, u, v, normal, origin };
    }
  const skin = { u: best.u, v: best.v },
    origin = best.origin,
    normal = best.normal;
  // aimed at the arch's centre projected onto that plane, ascending aorta to the left of the screen and descending to
  // the right, as the long axis of the arch is displayed
  const centre = scale(
    along.reduce((a, p) => add(a, p), v3(0, 0, 0)),
    1 / along.length,
  );
  const aim = sub(centre, scale(normal, dot(sub(centre, origin), normal)));
  const across = sub(descending, ascending);
  const right = sub(across, scale(normal, dot(across, normal)));
  const control = controlAimingAt(thorax, skin.u, skin.v, aim, right, 0.6);
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  return { control, target: aim, right: beam.lateral, down: beam.forward, normal: beam.normal };
}

function turnFromApicalFour(viewId: 'a2c' | 'a5c', apical: ProbeControl, onAxis = true): ProbeControl {
  return viewId === 'a2c' ? nudgedControl(apical, 0, -64) : nudgedControl(apical, onAxis ? 8.5 : 10.25, 0);
}

function centrePlax(control: ProbeControl, heart: HeartModel, thorax: ThoraxModel, maxRock: number): ProbeControl {
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  const mid = sub(canonicalPlane(getViewTarget('psax-pm'), heart).target, beam.origin);
  const angle = radToDeg(Math.atan2(dot(mid, beam.lateral), dot(mid, beam.forward)));
  return { ...control, rockDeg: control.rockDeg + Math.max(-maxRock, Math.min(maxRock, angle)) };
}

/** Largest absolute screen angle made by the two sinus walls at their widest station in PLAX. */
function sinusEdgeAngle(control: ProbeControl, heart: HeartModel, thorax: ThoraxModel): number {
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  const a = anchorsCached(heart);
  const sinus = heartToTorso(heart.frame, add(a.avCenter, scale(a.avAxis, ROOT_SINUS_T)));
  const centre = sub(sinus, beam.origin);
  const across = normalize(cross(heartDirToTorso(heart.frame, a.avAxis), beam.normal));
  const angle = (p: Vec3) => Math.abs(radToDeg(Math.atan2(dot(p, beam.lateral), dot(p, beam.forward))));
  const radius = scale(across, a.sinusR);
  return Math.max(angle(add(centre, radius)), angle(sub(centre, radius)));
}

/** Canonical probe control for a view target, computed from the case anatomy (for scoring/ghost only). */
export function canonicalControl(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  volume?: PresetImagingGeometry,
): ProbeControl {
  const beat = heart.referenceBeat;
  if (view.id === 'psax-mv' && beat) {
    return canonicalSolution(volume ?? heart, thorax, 'mitral-leaflets', () => {
      const initial = aimedControl(view, heart, thorax);
      return mitralShortAxisControl({ ...initial, grip: gripAt(initial) }, heart, thorax, beat, volume);
    });
  }
  const aorticTipFrame = volume?.aorticTipFrame;
  if (view.id === 'psax-av' && beat && volume && aorticTipFrame) {
    return canonicalSolution(volume, thorax, 'native-aortic-cusps', () => {
      const pose = computeHeartPose(heart, cycleStateAt(beat, 0));
      const native = aorticTipFrame(pose, AV_COAPTATION_HEIGHT + 0.10);
      if (!native) return canonicalControl(view, heart, thorax);
      const model = canonicalPlane(view, heart);
      const axis = heartDirToTorso(heart.frame, native.axis);
      const normal = dot(axis, model.normal) < 0 ? scale(axis, -1) : axis;
      const right = normalize(sub(model.right, scale(normal, dot(model.right, normal))));
      const target = heartToTorso(heart.frame, native.centre);
      const control = aimedControl(view, heart, thorax, { target, right, normal });
      return { ...control, grip: gripAt(control) };
    });
  }
  if (view.id === 'a2c') {
    // Where lung or ribs close the window on the LV axis (left lateral in inspiration, every supine state), the A4C is
    // aimed at its target from off the axis, and 64° about its central ray swept the plane 0.9-2.7 cm off the apex and
    // 1.5-1.9 cm off the mitral centre: the two-chamber preset, the view's own reference, scored 31-60 in nine cases of
    // ten in inspiration. Turned about the axis from the same window (a swing of the beam, as a sonographer corrects it),
    // 68-97. The probe stays on the window; in supine the A4C's cleared skin point can lie up to 1.5 cm from it.
    const w = apicalSkinPoint(heart, thorax);
    if (!w.onAxis) {
      const control = apicalAxisControl(view, heart, thorax, { u: w.u, v: w.v });
      return { ...control, grip: gripAt(control) };
    }
  }
  if (view.id === 'a2c' || view.id === 'a5c') {
    const apical = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const onAxis = view.id === 'a5c' ? apicalSkinPoint(heart, thorax).onAxis : true;
    return turnFromApicalFour(view.id, apical, onAxis);
  }
  if (view.id === 'psax-pm') {
    // The papillary ring turns from the PLAX in its own space. When the PLAX climbs to keep a dilated root in the sector,
    // the space above lies behind the costal cartilage at the sternal edge: from there the aortic-regurgitation short axis
    // lost 61% of its heart to bone shadow and scored 76; turned from the space below, 3% and 95.
    return nudgedControl(plaxControl(heart, thorax, false), 0, 90);
  }
  if (view.id === 'plax') return plaxControl(heart, thorax, true);
  const control = aimedControl(view, heart, thorax, undefined, volume);
  const adjusted =
    view.id === 'subcostal-ivc' && volume?.ivcOffset
      ? shiftSubcostalIvcControl(view, heart, thorax, control, volume.ivcOffset, volume.rightAtrialCentre)
      : control;
  return { ...adjusted, grip: gripAt(adjusted) };
}

function shiftSubcostalIvcControl(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  control: ProbeControl,
  ivcOffset: readonly [number, number, number],
  rightAtrialCentre?: readonly [number, number, number],
): ProbeControl {
  const a = anchorsCached(heart);
  const axis = normalize(sub(a.ivcB, a.ivcA));
  const mouth = add(a.ivcA, v3(...ivcOffset));
  const target = heartToTorso(heart.frame, add(mouth, scale(axis, 1.7)));
  const right = heartDirToTorso(
    heart.frame,
    dot(axis, view.planeRight) < 0 ? scale(axis, -1) : axis,
  );
  // Solve the subcostal skin point on the CT ostium + RA plane (clamped inside the rib-free subxiphoid
  // corridor) instead of reusing the shifted analytic control.u, so Rodero CT framing stays invariant.
  const basePlane = canonicalPlane(view, heart);
  const raCentre = heartToTorso(
    heart.frame,
    rightAtrialCentre ? v3(...rightAtrialCentre) : a.raCenter,
  );
  const rawN = cross(right, sub(raCentre, target));
  const normal =
    Math.hypot(rawN.x, rawN.y, rawN.z) > 1e-3
      ? normalize(dot(rawN, basePlane.normal) < 0 ? scale(rawN, -1) : rawN)
      : basePlane.normal;
  const onPlane = skinPointOnPlane(thorax, { target, normal }, view.skin, 2.0);
  const u = Math.max(-0.5, Math.min(1.5, onPlane.u));
  const v = Math.min(COSTAL_MARGIN_V, onPlane.v);
  return controlAimingAt(thorax, u, v, target, right, control.pressure);
}

/**
 * The PLAX preset; with `climb` off it stays in the PLAX space even when the far sinus wall leaves the sector. Both are
 * memoised: `framePlaxAtrium` keeps one solution per heart, and in aortic regurgitation, where the two differ, switching
 * between the PLAX and papillary presets solved the framing again each time.
 */
function plaxControl(heart: HeartModel, thorax: ThoraxModel, climb: boolean): ProbeControl {
  return canonicalSolution(heart, thorax, climb ? 'plax' : 'plax|own-space', () => solvePlax(heart, thorax, climb));
}

function solvePlax(heart: HeartModel, thorax: ThoraxModel, climb: boolean): ProbeControl {
  const view = getViewTarget('plax');
  // Rock within the same long-axis plane toward the papillary level. Limit the excursion
  // so the far aortic root remains inside the PLAX sector. Turning the shaft then cuts
  // the mid ventricle in short axis without moving the footprint or changing the tilt.
  let control = centrePlax(aimedControl(view, heart, thorax), heart, thorax, 15.5);
  const edge = sinusEdgeAngle(control, heart, thorax);
  // When the sinus wall extends over one coarse scan line outside the 80° reference sector,
  // try the next higher interspace at the left sternal edge before beginning the manoeuvre
  // (the long axis only: `climb` is off for the papillary short axis turned from it).
  if (climb && edge > 41) {
    const u = 2.2;
    const ribAbove = Math.floor(ribIndexAt(thorax, control.u, control.v));
    const v = (ribCenterY(thorax, ribAbove, u) + ribCenterY(thorax, ribAbove - 1, u)) / 2;
    const plane = canonicalPlane(view, heart);
    const upper = centrePlax(controlAimingAt(thorax, u, v, plane.target, plane.right, control.pressure),
      heart, thorax, 16);
    if (sinusEdgeAngle(upper, heart, thorax) < edge) control = upper;
  }
  // Centre the physical axis of the probe in the part of the mid LV shared by ED
  // and ES. The phased array steers the long-axis sector back toward the root.
  // A quarter-turn then cuts the papillary ring from the same acoustic window.
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  const level = heart.lv.lengthCm / 2 + heart.physiology.mapseCm / 3;
  const mid = sub(heartToTorso(heart.frame, v3(0, 0, level)), beam.origin);
  const steerDeg = -radToDeg(Math.atan2(dot(mid, beam.lateral), dot(mid, beam.forward)));
  const rotation = degToRad(control.rotationDeg);
  const steering = {
    at0: steerDeg * Math.cos(rotation),
    at90: steerDeg * Math.sin(rotation),
    anchor: { u: control.u, v: control.v },
  };
  const plax = { ...control, grip: { ...gripAt(control), steering } };
  return framePlaxAtrium(plax, heart, thorax, heart, () =>
    [false, true].map((systole): HeartClassifier => {
      const hp = computeHeartPose(heart, extremeState(heart, systole));
      return (x, y, z, q) => classifyHeart(heart, hp, x, y, z, q);
    }),
  );
}

function aimedControl(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  plane: Pick<ReturnType<typeof canonicalPlane>, 'target' | 'normal' | 'right'> = canonicalPlane(view, heart),
  volume?: PresetImagingGeometry,
): ProbeControl {
  if (view.window === 'suprasternal') return suprasternalPlane(heart, thorax).control;
  if (view.id === 'subcostal-4c') {
    const sub4 = subcostalFourChamber(heart, thorax, volume);
    return controlAimingAt(thorax, sub4.u, sub4.v, sub4.plane.target, sub4.plane.right, 0.6);
  }
  const preferred = view.skin;
  let skin = preferred;
  if (view.window === 'apical') {
    const w = apicalSkinPoint(heart, thorax);
    skin = { u: w.u, v: w.v };
    // The four- and three-chamber starting planes use the long axis. The RV-focused
    // view has its own target and can slide within the rib-free window.
    if (w.onAxis && TURNS_ABOUT_AXIS.has(view.id))
      return apicalAxisControl(view, heart, thorax, skin);
    skin = clearedApicalSkin(thorax, skin, plane.target, plane.right);
  } else if (view.id === 'plax') {
    skin = skinPointOnPlane(thorax, plane, preferred, 1.5);
  } else if (view.window === 'parasternal') {
    // short-axis planes: a sonographer stays close to the PLAX window (3rd–4th space) and tilts the probe,
    // accepting some obliquity, rather than climbing toward the 2nd space; never over the sternum
    const p = skinPointOnPlane(thorax, plane, preferred, 1.0);
    skin = { u: Math.max(2.2, p.u), v: p.v };
    // The mitral level stays in the PLAX space. From the space above (decision 368) its plane stood 12-18° off the short
    // axis instead of 20-26°, but in nine cases of ten the ribs bounding that narrow space at the sternal edge shadowed
    // 24-53% of the heart's samples (0-11% from the PLAX space), and with the CT heart the leaflet tips fell in that
    // shadow: the preset scored 50-65 in aortic stenosis and regurgitation, mitral stenosis and the normal case, 79-88
    // from below. 1.2 cm lateral in the upper space the shadow stayed (29%); further out the lung covers it. The extra
    // obliquity brings a rim of left atrium into the cut in more cases (12% of the LV and LA samples against 10%), most
    // in tamponade, the one case whose space above was nearly free of shadow (1-4%): 90 and 86 there, now 83 and 79.
    if (view.id === 'psax-av') {
      // The great-vessel level climbs: its plane is perpendicular to the root, which from the PLAX space cuts
      // the outflow tract 1.4 cm below the annulus (the section through the valve stands 12-14° off the axis there) and
      // from the space above cuts the coaptation (0.7-0.8 cm, 0.4-3° off), so stenotic planimetry grades like the EOA.
      // A sonographer climbs when the window allows: above the cardiac notch the left lung covers more of the sector
      // (24% of its rays in the normal cases, 47-65% with lung over the outflow tract in the difficult-window, HFrEF and
      // artifact cases), so the upper space is taken only when it hides at most 30% of the rays to the target
      // (decision 133).
      const up = skinPointOnPlane(thorax, plane, preferred, 3.0);
      const high = snapToIntercostal(thorax, Math.max(2.2, up.u), up.v);
      const aim = (q: { u: number; v: number }): ProbeControl =>
        controlAimingAt(thorax, q.u, q.v, plane.target, plane.right, 0.6);
      if (lungOcclusion(thorax, aim(high), plane.target) <= 0.3) skin = high;
    }
  } else if (view.window === 'subcostal') {
    // slide along the costal margin (never above it) until the plane passes through the window
    const p = skinPointOnPlane(thorax, plane, preferred, 2.0);
    skin = { u: p.u, v: Math.min(COSTAL_MARGIN_V, p.v) };
  }
  // a sonographer always sits in an intercostal space, never on a rib (the subcostal window has none; the apical point
  // is already inside the rib-free band of its space)
  if (view.window !== 'subcostal' && view.window !== 'apical')
    skin = snapToIntercostal(thorax, skin.u, skin.v);
  return controlAimingAt(thorax, skin.u, skin.v, plane.target, plane.right, 0.6);
}

/**
 * Canonical beam frame per (heart, thorax, view), cached: the pose a sonographer would reach for this anatomy. A native
 * heart with its own crux turns its apical presets through it (`controlThroughCrux`, decision 360), and they are scored
 * against that same pose. Scored against the declared planes, the normal Rodero heart's A4C preset sat 7.5° off its own
 * reference, and in pulmonary hypertension the A5C preset turned from it scored 48–55 and tied with A4C, unrecognised.
 */
export function canonicalBeam(
  view: ViewTarget, heart: HeartModel, thorax: ThoraxModel, volume?: PresetImagingGeometry,
): BeamFrame {
  const crux = volume?.crux && (view.id === 'a4c' || view.id === 'a2c' || view.id === 'a5c') ? volume.crux() : null;
  const ivcShift = view.id === 'subcostal-ivc' ? (volume?.ivcOffset ?? null) : null;
  const volSub4 = view.id === 'subcostal-4c' && volume?.swings && volume?.leftAtrialCentre && volume?.rightAtrialCentre;
  const key = view.id === 'psax-mv' || view.id === 'psax-av' || crux || ivcShift || volSub4 ? volume ?? heart : heart;
  return canonicalSolution(key, thorax, `beam|${view.id}`, () =>
    beamFrameFromPose(
      poseFromControl(
        thorax,
        crux
          ? controlThroughCrux(view, heart, thorax, v3(...crux), volume)
          : canonicalControl(view, heart, thorax, volume),
      ),
    ),
  );
}

/**
 * Great-vessel short-axis tilt about the beam axis (degrees). Kept at 0° so the canonical PSAX-AV plane stays
 * perpendicular to the aortic root axis (`avAxis`) and stenotic aortic valve planimetry matches the true geometric
 * orifice area instead of being inflated by obliquity (a 12° tilt inflated severe AS planimetry from 0.97 to 1.17 cm²).
 */
export const PSAX_AV_INFLOW_TILT_DEG = 0;

/** Torso-frame plane basis for a view target (used by tests and the ghost overlay). */
export function canonicalPlane(
  view: ViewTarget,
  heart: HeartModel,
  thorax?: ThoraxModel,
): { target: Vec3; right: Vec3; down: Vec3; normal: Vec3 } {
  if (view.window === 'suprasternal') {
    if (thorax) return suprasternalPlane(heart, thorax);
    const landmarks = heartLandmarks(heart);
    const crest = heartToTorso(heart.frame, landmarks.find((l) => l.id === 'aortic-arch-crest')!.p);
    const descending = heartToTorso(
      heart.frame,
      landmarks.find((l) => l.id === 'arch-descending-junction')!.p,
    );
    const right = normalize(sub(descending, crest));
    const normal = normalize(cross(right, v3(0, 0, -1)));
    return {
      target: scale(add(crest, descending), 0.5),
      right,
      down: cross(normal, right),
      normal,
    };
  }
  // the subcostal four-chamber plane is solved through its window, which needs the thorax (decision 167); without it
  // the declared plane stands in
  if (view.id === 'subcostal-4c' && thorax) return subcostalFourChamber(heart, thorax).plane;
  let targetH = view.scalesWithLvLength
    ? v3(view.target.x, view.target.y, view.target.z * (heart.lv.lengthCm / REFERENCE_LV_LENGTH_CM))
    : view.target;
  let rightH = view.planeRight;
  let downH = view.planeDown;
  if (view.id === 'psax-av') {
    // The short axis of the great vessels is the section perpendicular to the aortic root, cut at the coaptation of the
    // closed cusps: that is what makes the valve a circle with the Y of its commissures. The declared plane stood 32.9°
    // off the root axis, so the section rose from 0.2 to 1.0 cm above the annulus across the root and one side cut the
    // cusp bellies against the sinus wall (decision 133). Normal = root axis; the declared beam direction is kept in
    // the plane. The target sits 0.47 cm above the annulus, just above the bottom of the coaptation zone: the root
    // descends ~1 cm with the base (ROOT_EXCURSION), so a fixed plane cuts the closed valve at the bottom of its
    // coaptation zone at end-diastole (t ≈ 0.47), near its top in early diastole (≈ 0.8) and the open cusps at
    // ≈ 1.4 cm in systole; 0.2 cm higher, early diastole showed only the Y's centre (10 samples in the low-resolution
    // frame) and systole only the commissures. Until decision 139 the target was written 0.35 cm above the annulus and
    // the beam, aimed from the skin point instead of its compressed origin, passed 0.1 cm above it: the same cut,
    // reached by two errors; aimed exactly, the 0.2 mm above the zone's bottom keep the end-diastolic cut inside it.
    const A = anchorsCached(heart);
    const axis = A.avAxis;
    const declaredN = normalize(cross(view.planeRight, view.planeDown));
    const n = dot(axis, declaredN) < 0 ? scale(axis, -1) : axis;
    targetH = add(A.avCenter, scale(axis, AV_COAPTATION_HEIGHT + 0.02));
    downH = normalize(sub(view.planeDown, scale(n, dot(view.planeDown, n))));
    const r = cross(downH, n);
    rightH = dot(r, view.planeRight) < 0 ? scale(r, -1) : r;
  }
  if (view.id === 'subcostal-ivc') {
    // The long axis of the cava is the anatomy this view is defined by, and where the cava runs depends on the case
    // (the right atrium's size and position place its floor): a fixed plane sat 0.5 cm beside the cava and the hepatic
    // vein in the pulmonary hypertension case. The plane contains the cava axis, through a point a third of the way
    // from the junction, and keeps the declared beam direction otherwise (decision 131).
    const A = anchorsCached(heart);
    const along = sub(A.ivcB, A.ivcA);
    targetH = add(A.ivcA, scale(along, 0.3));
    const axis = normalize(along);
    rightH = dot(axis, view.planeRight) < 0 ? scale(axis, -1) : axis;
    downH = normalize(sub(view.planeDown, scale(rightH, dot(view.planeDown, rightH))));
  }
  const target = heartToTorso(heart.frame, targetH);
  const right = heartDirToTorso(heart.frame, rightH);
  const down = heartDirToTorso(heart.frame, downH);
  const n = normalize(
    v3(
      right.y * down.z - right.z * down.y,
      right.z * down.x - right.x * down.z,
      right.x * down.y - right.y * down.x,
    ),
  );
  return { target, right, down, normal: n };
}

/** How close (cm) the four-chamber plane must come to a heart's own crux (decision 360). */
export const CRUX_PLANE_CM = 0.25;

/**
 * A view's preset for a heart that brings its own crux (decision 360): the four-chamber plane, declared on the analytic
 * heart through both atrioventricular valve centres, turned about the LV's long axis by the least angle (in 1° steps,
 * within ±30°) that brings it within CRUX_PLANE_CM of the crux, so that it keeps the axis (no off-axis cut) and passes
 * between the atria at their septum; every other view as declared. The clinical four-chamber view is taken through the
 * crux, which in a real heart lies behind the line between the valve centres. The Rodero heart's lay 7.7 mm off the
 * declared plane, which cut it in front of the septum (18.5 mm between the atria at the crux).
 */
export function controlThroughCrux(
  view: ViewTarget,
  heart: HeartModel,
  thorax: ThoraxModel,
  crux: Vec3 | null,
  volume?: PresetImagingGeometry,
): ProbeControl {
  if (view.id === 'a2c' && !apicalSkinPoint(heart, thorax).onAxis) {
    return canonicalControl(view, heart, thorax, volume);
  }
  if (crux && (view.id === 'a2c' || view.id === 'a5c')) {
    const onAxis = view.id === 'a5c' ? apicalSkinPoint(heart, thorax).onAxis : true;
    return turnFromApicalFour(view.id, controlThroughCrux(getViewTarget('a4c'), heart, thorax, crux), onAxis);
  }
  const declared = canonicalControl(view, heart, thorax, volume);
  if (!crux || view.id !== 'a4c') return declared;
  // the LV's long axis in the heart frame, as `apicalAxis` draws it, and two directions across it
  const apex = v3(0, 0, heart.lv.lengthCm);
  const mv = anchorsCached(heart).mvCenter;
  const dir = normalize(
    sub(v3(mv.x * APICAL_AXIS_BASE_SHARE, mv.y * APICAL_AXIS_BASE_SHARE, mv.z), apex),
  );
  const r0 = normalize(sub(view.planeRight, scale(dir, dot(view.planeRight, dir))));
  const r1 = cross(dir, r0);
  const cruxT = heartToTorso(heart.frame, crux);
  const offPlane = (c: ProbeControl): number => {
    const b = beamFrameFromPose(poseFromControl(thorax, c), 1);
    return Math.abs(dot(sub(cruxT, b.origin), b.normal));
  };
  let best = declared,
    bestOff = offPlane(declared);
  for (let deg = 1; deg <= 30 && bestOff > CRUX_PLANE_CM; deg++)
    for (const sign of [-1, 1]) {
      const a = (sign * deg * Math.PI) / 180;
      const right = add(scale(r0, Math.cos(a)), scale(r1, Math.sin(a)));
      const c = canonicalControl({ ...view, planeRight: right }, heart, thorax);
      const o = offPlane(c);
      if (o < bestOff) {
        bestOff = o;
        best = c;
      }
    }
  return best;
}
