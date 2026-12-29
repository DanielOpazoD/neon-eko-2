import type { CycleState } from '@/simulator/cardiac-cycle/cycleModel';
import { smoothstep } from '@/core/vec3';
import { classifyHeart } from './classify';
import { computeHeartPose } from './heartPose';
import { heartToTorso, torsoToHeart } from './heartFrame';
import { anchorsCached, heartAnchorsKey } from './anchors';
import type { HeartModel, HeartPose } from './heartModel';
import { makeSample, Structure } from './tissue';
import {
  DIAPHRAGM_MAP_N,
  DIAPHRAGM_MAP_NONE_CM,
  NO_DIAPHRAGM_MAP,
  CARDIOPHRENIC_DEPTH_BLEND_CM,
  CARDIOPHRENIC_MEDIAL_BLEND_CM,
  COSTAL_LEFT_START_CM,
  COSTAL_LEFT_END_CM,
  diaphragmY,
  leftLungBorderX,
  liverDomeY,
  rightLungBorderX,
  skinZ,
  type DiaphragmMap,
  type ThoraxModel,
} from './thoraxModel';

/**
 * The right heart rests on the diaphragm (decision 229). The floor of the right atrium, where the inferior vena cava
 * enters it, and the inferior wall of the right ventricle lie on the diaphragm over the liver: that is the subcostal
 * window. The thorax's liver dome is a paraboloid under the right heart, and until decision 229 the heart floated above it
 * (0.5–1.3 cm under the right ventricle and atrium, more to the left), with lung in the gap wherever it lay outside the
 * mediastinum: the subcostal beams crossed a pleura before the heart in 14–16 % of their lines, and the junction of the
 * cava with the atrium was drawn as lung reverberation.
 *
 * The base fit samples the heart in end-diastole on a grid of torso columns (x–z, 1 cm): where the chamber just inside
 * the pericardial sac at the lowest point of a column is the right ventricle or the right atrium, the diaphragm rises to
 * that point; around those columns it falls away by `DIAPHRAGM_FALL` per cm, and the liver dome rules beyond. The grid is
 * sampled bilinearly (`diaphragmMapY`), on the CPU and on the GPU alike.
 *
 * The left ventricle's diaphragmatic face rests there too (decision 262): the fibrous pericardium is fixed to the central
 * tendon and to the muscle of the diaphragm's left side, and the heart's inferior surface is the two ventricles, so its
 * AHA inferior wall lies on it. Until then 2–3 cm of gap separated that wall from the diaphragm, 70–84 % of it lung.
 * Decision 229 had kept it out believing the lowest point of an LV column was its inferolateral wall, which faces the
 * lung; the AHA inferior wall alone brings the same liver into the apical two-chamber and short-axis views, so that was
 * not why.
 */
const RESTING: ReadonlySet<number> = new Set([
  Structure.RvWall,
  Structure.RvCavity,
  Structure.RaWall,
  Structure.RaCavity,
  Structure.LvWallInferior,
]);
const RV_RESTING: ReadonlySet<number> = new Set([Structure.RvWall, Structure.RvCavity]);
const SYSTOLIC_CONTACT_CLEARANCE_CM = 0.1;
/** Veins that leave the heart downward: their tubes are not the heart's underside. */
const DESCENDING: ReadonlySet<number> = new Set([
  Structure.Ivc,
  Structure.HepaticVein,
  Structure.Lung,
]);
/** What lines the sac inside: the chamber above it tells what rests on the diaphragm there. */
const LINING: ReadonlySet<number> = new Set([
  Structure.Pericardium,
  Structure.EpicardialFat,
  Structure.PericardialEffusion,
]);
/**
 * How steeply the diaphragm falls away beside the heart (cm per cm, about 56°): a shape assumption, not a published
 * value. It only has to leave the heart's edge so that the lung keeps the recesses beside it.
 */
export const DIAPHRAGM_FALL = 1.5;
/**
 * Steps of the search for the lowest point of a column (cm): coarse ones up from below — finer than a chamber is tall, so
 * only a sliver of wall at the heart's margin can be stepped over — and fine ones back down.
 */
const COARSE_CM = 1;
const STEP_CM = 0.1;
/** How far from the bounding sphere's centre the fit looks for the right heart's underside (cm). */
const REACH_CM = 10;
const BELOW_CM = 8;
const ABOVE_CM = 2;

export function fitDiaphragmMap(
  heart: HeartModel, state: CycleState, contacts = RESTING, thorax?: ThoraxModel,
): DiaphragmMap {
  const pose = computeHeartPose(heart, state);
  const s = makeSample();
  const heartAt = (x: number, y: number, z: number): number => {
    const h = torsoToHeart(heart.frame, { x, y, z });
    const inside = classifyHeart(heart, pose, h.x + pose.swingX, h.y, h.z, s);
    return inside && !DESCENDING.has(s.structure) ? s.structure : -1;
  };
  // columns near the centre of the heart's bounding sphere (torso frame), searched from below it to a little above it:
  // in the twelve cases, the three positions and both respiratory phases the right heart's underside lies within 7.8 cm
  // of the centre horizontally, from 6.2 cm below it to 0.44 cm above
  const f = heart.frame,
    b = heart.boundCenter,
    R = heart.boundRadius;
  const cx = f.origin.x + f.ex.x * b.x + f.ey.x * b.y + f.ez.x * b.z;
  const cy = f.origin.y + f.ex.y * b.x + f.ey.y * b.y + f.ez.y * b.z;
  const cz = f.origin.z + f.ex.z * b.x + f.ey.z * b.y + f.ez.z * b.z;
  const rest: { x: number; z: number; y: number }[] = [];
  const anteriorLip: { x: number; z: number; y: number }[] = [];
  for (let x = Math.round(cx - REACH_CM); x <= cx + REACH_CM; x++)
    for (let z = Math.round(cz - REACH_CM); z <= cz + REACH_CM; z++) {
      const h2 = R * R - (x - cx) ** 2 - (z - cz) ** 2;
      if (h2 <= 0 || Math.hypot(x - cx, z - cz) > REACH_CM) continue;
      let yb = NaN;
      for (let y = cy - Math.min(BELOW_CM, Math.sqrt(h2)); y < cy + ABOVE_CM; y += COARSE_CM)
        if (heartAt(x, y, z) >= 0) {
          yb = y;
          while (heartAt(x, yb - STEP_CM, z) >= 0) yb -= STEP_CM;
          break;
        }
      if (!Number.isFinite(yb)) continue;
      // the chambers just inside the sac: the right heart rests here if it is among those within half a centimetre of
      // the first (at the junction of the septum with the right ventricle either may come first by a millimetre)
      let first = NaN,
        resting = false;
      for (let d = 0; d < 4.5 && !resting; d += STEP_CM) {
        const st = heartAt(x, yb + d, z);
        if (st < 0 || LINING.has(st)) continue;
        if (Number.isNaN(first)) first = d;
        if (d > first + 0.5) break;
        resting = contacts.has(st);
      }
      if (resting) rest.push({ x, z, y: yb });
      else if (pose.effusion > 0 && Number.isNaN(first) && z > cz && yb < cy) {
        anteriorLip.push({ x, z, y: yb });
      }
    }
  // When a pericardial effusion pushes the parietal sac forward of the RV/RA floor, extend the floor
  // anteriorly across lining-only lip columns while keeping heights clamped to the subcardiac floor
  // and behind the chest wall so the dome never climbs the vertical anterior RV wall into apical views.
  if (pose.effusion > 0 && rest.length && anteriorLip.length) {
    const vertMap = new Map(rest.map((c) => [`${c.x},${c.z}`, c.y]));
    const floorCap = cy - 3.45;
    const behindWall = (x: number, y: number, z: number): boolean =>
      !thorax || skinZ(thorax, x, y) - z >= thorax.chestWall;
    const pass1Map = new Map<string, number>();
    const remaining: typeof anteriorLip = [];
    for (const c of anteriorLip) {
      let nbY = vertMap.get(`${c.x},${c.z - 1}`);
      if (nbY === undefined) {
        const l = vertMap.get(`${c.x - 1},${c.z - 1}`);
        const r = vertMap.get(`${c.x + 1},${c.z - 1}`);
        if (l !== undefined && r !== undefined) nbY = Math.max(l, r);
        else nbY = l ?? r;
      }
      if (nbY === undefined) {
        remaining.push(c);
        continue;
      }
      const y = Math.min(c.y + 0.1, nbY + 1.45, floorCap);
      if (!behindWall(c.x, y, c.z)) continue;
      rest.push({ x: c.x, z: c.z, y });
      pass1Map.set(`${c.x},${c.z}`, y);
    }
    for (const c of remaining) {
      let nbY: number | undefined;
      for (const dx of [-1, 0, 1]) {
        const v = pass1Map.get(`${c.x + dx},${c.z - 1}`);
        if (v !== undefined && (nbY === undefined || v > nbY)) nbY = v;
      }
      if (nbY === undefined) continue;
      const y = Math.min(c.y + 0.1, nbY + 0.35, floorCap);
      if (!behindWall(c.x, y, c.z)) continue;
      rest.push({ x: c.x, z: c.z, y });
    }
  }
  if (!rest.length) return NO_DIAPHRAGM_MAP;
  // the grid, centred on the resting columns, with their heights and the fall around them
  const N = DIAPHRAGM_MAP_N;
  const x0 = Math.round(rest.reduce((a, c) => a + c.x, 0) / rest.length) - N / 2;
  const z0 = Math.round(rest.reduce((a, c) => a + c.z, 0) / rest.length) - N / 2;
  const h = new Float32Array(N * N).fill(DIAPHRAGM_MAP_NONE_CM);
  // Bridge the posterior shoulder of the caval hiatus with the central
  // tendon. The descending vein is excluded from the fit, so without
  // this gentler fall the dome drops steeply at the last RA column.
  // Extend the shallow slope as the heart settles posteriorly. Fit
  // once in torso coordinates for the shared CPU/GPU height map.
  const support = 0.85 + 0.20 * smoothstep(0, 1, -(heart.posturalColumnShiftCm ?? 0));
  const hiatus = heartToTorso(heart.frame, anchorsCached(heart).ivcA);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const posterior = hiatus.z - (z0 + j);
      const tendon = contacts.has(Structure.RaWall)
        ? (1 - smoothstep(0.8, 2.4, Math.abs(x0 + i - hiatus.x))) *
          smoothstep(0.2, 1.6, posterior) * (1 - smoothstep(3.2, 4.9, posterior))
        : 0;
      let best = DIAPHRAGM_MAP_NONE_CM;
      for (const c of rest)
        best = Math.max(best, c.y - (DIAPHRAGM_FALL - support * tendon) * Math.hypot(x0 + i - c.x, z0 + j - c.z));
      h[j * N + i] = best;
    }
  return { x0, z0, h };
}

const DIAPHRAGM_CACHE = new Map<string, DiaphragmMap>();
const DIAPHRAGM_CACHE_MAX = 64;

function cycleStatePoseKey(s: CycleState): unknown[] {
  return [
    s.phase,
    s.timeInBeatS,
    s.rrS,
    s.lvVolumeMl,
    s.edvMl,
    s.esvMl,
    s.contraction,
    s.longitudinal,
    s.rvLongitudinal,
    s.atrialContraction,
    s.atrialHold,
    s.mvOpen,
    s.avOpen,
    s.pvOpen,
    s.tvOpen,
    s.ejectionProgress ?? null,
    s.mrEffectiveAreaCm2 ?? null,
    s.rvRelaxationWindow ?? null,
    s.ivcCollapse ?? null,
    s.material ?? null,
    s.registration ?? null,
    s.aorticPressure,
    s.mitralFlowMlps,
    s.aorticFlowMlps,
  ];
}

function diaphragmCacheKey(
  heart: HeartModel,
  thorax: ThoraxModel,
  endDiastole: HeartPose,
  endSystole: HeartPose,
): string {
  return JSON.stringify([
    heartAnchorsKey(heart),
    Boolean(heart.registrationBeat),
    heart.registrationBeat?.regurgitation ?? null,
    thorax.habitus,
    thorax.window,
    thorax.aw,
    thorax.bDepth,
    thorax.n,
    thorax.chestWall,
    thorax.ribRadius,
    thorax.ribSpacing,
    thorax.rib2Y,
    thorax.ribSlope,
    thorax.lungShiftCm,
    thorax.apicalNotchCm,
    thorax.heartOffset,
    thorax.abdomenSlope,
    thorax.diaphragmRiseCm,
    thorax.diaphragmTravelCm,
    thorax.ivcCollapse,
    thorax.columnShiftCm,
    endDiastole.rvScale,
    endSystole.rvScale,
    cycleStatePoseKey(endDiastole.state),
    cycleStatePoseKey(endSystole.state),
  ]);
}

/** Match the anterior dome to the ventricular contact at end-diastole and end-ejection. */
export function fitMovingDiaphragm(
  heart: HeartModel,
  thorax: ThoraxModel,
  endDiastole: HeartPose,
  endSystole: HeartPose,
): DiaphragmMap {
  const key = diaphragmCacheKey(heart, thorax, endDiastole, endSystole);
  const cached = DIAPHRAGM_CACHE.get(key);
  if (cached) {
    DIAPHRAGM_CACHE.delete(key);
    DIAPHRAGM_CACHE.set(key, cached);
    return cached;
  }
  const base = fitDiaphragmMap(heart, endDiastole.state, RESTING, thorax);
  const systolic = fitDiaphragmMap(heart, endSystole.state, RV_RESTING, thorax);
  const rvScaleEd = endDiastole.rvScale, rvScaleEs = endSystole.rvScale;
  let result: DiaphragmMap;
  if (base === NO_DIAPHRAGM_MAP || systolic === NO_DIAPHRAGM_MAP || rvScaleEd - rvScaleEs < 1e-3) {
    result = base;
  } else {
    const peakThorax = { ...thorax, diaphragmMap: systolic };
    const lift = base.h.map((contact, i) => {
      const x = base.x0 + i % DIAPHRAGM_MAP_N;
      const z = base.z0 + Math.floor(i / DIAPHRAGM_MAP_N);
      const dome = liverDomeY(thorax, x, z);
      const y = Math.max(dome, contact);
      const insideDepth = skinZ(thorax, x, y) - z - thorax.chestWall;
      const margin = Math.min(leftLungBorderX(thorax, y) - x, x - rightLungBorderX(thorax));
      const medial = smoothstep(0, CARDIOPHRENIC_MEDIAL_BLEND_CM, margin);
      const anterior = smoothstep(0, 0.6, insideDepth) *
        (1 - smoothstep(...CARDIOPHRENIC_DEPTH_BLEND_CM, insideDepth));
      const costal = 1 - smoothstep(COSTAL_LEFT_START_CM, COSTAL_LEFT_END_CM, x);
      const contactWeight = smoothstep(-0.9, -0.35, contact - dome);
      const height = diaphragmY(peakThorax, x, z) - SYSTOLIC_CONTACT_CLEARANCE_CM;
      return Math.max(0, height - contact) * medial * anterior * costal * contactWeight;
    });
    result = { ...base, motion: { lift, rvScaleEd, rvScaleEs } };
  }
  if (DIAPHRAGM_CACHE.size >= DIAPHRAGM_CACHE_MAX) {
    const oldest = DIAPHRAGM_CACHE.keys().next().value;
    if (oldest !== undefined) DIAPHRAGM_CACHE.delete(oldest);
  }
  DIAPHRAGM_CACHE.set(key, result);
  return result;
}

export function diaphragmAtRvScale(map: DiaphragmMap, rvScale: number): DiaphragmMap {
  const motion = map.motion;
  if (!motion || rvScale >= motion.rvScaleEd) return map;
  const weight = Math.min(1, (motion.rvScaleEd - rvScale) / (motion.rvScaleEd - motion.rvScaleEs));
  const h = map.h.map((contact, i) => contact + weight * motion.lift[i]!);
  return { x0: map.x0, z0: map.z0, h };
}
