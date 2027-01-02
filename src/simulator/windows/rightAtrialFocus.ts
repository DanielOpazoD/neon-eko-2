import { dot, radToDeg, sub, v3, type Vec3 } from '@/core/vec3';
import {
  classifyHeart,
  computeHeartPose,
  heartDirToTorso,
  heartLandmarks,
  heartToTorso,
  torsoToHeart,
  type HeartModel,
} from '@/simulator/anatomy/heartModel';
import { withSkipSurfaceNormals } from '@/simulator/anatomy/classify/surfaceGradient';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { skirtOffset, skirtWarpScale } from '@/simulator/anatomy/valveSkirt';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleState';
import {
  classifyThorax,
  isAnteriorLung,
  isInRib,
  type DiaphragmMap,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue, TISSUE_PROPS, type TissueSample } from '@/simulator/anatomy/tissue';

/** Heart-frame point classifier used by view-focusing plane searches. */
export type HeartSectionClassifier = (x: number, y: number, z: number, sample: TissueSample) => boolean;
import { extractChamberContour } from '@/simulator/measurements/autoVolume';
import { extractRaContour } from '@/simulator/measurements/autoLaVolume';
import { sliceHalfWidthCm } from '@/simulator/renderer/acoustic/beamWidth';
import { DEFAULT_ACQUISITION, polarSpecFor, type PolarFrameSpec } from '@/simulator/renderer/types';
import {
  beamFrameFromPose,
  nudgedControl,
  poseFromControl,
  steerSectorInPlane,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { landmarkReachCm } from './viewTargets';

const caches = {
  apical: new WeakMap<object, { thorax: ThoraxModel; control: ProbeControl }>(),
  subcostal: new WeakMap<object, { thorax: ThoraxModel; control: ProbeControl }>(),
};

/** Maximum apical foreshortening (deg) accepted when focusing right-heart views (below viewQuality's 15° warning). */
export const MAX_FOCUS_FORESHORTENING_DEG = 14;

/**
 * Initial fixed cursor for a focused RV preset before a cine is available.
 * Intersect the lateral half of the tricuspid saddle with the actual plane,
 * then aim through the midpoint of the observed excursion. This only positions
 * the initial pencil. Live targeting and measurement still use the image.
 */
export function rvTapsePresetCursor(
  control: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
) {
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  const hinge = (phase: number) => {
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const { tv, tvRing: [x, y, z, radius] } = hp.valves;
    const point = (az: number) => {
      const dx = Math.cos(az), dy = Math.sin(az);
      const r = radius / skirtWarpScale(tv, dx, dy);
      const p = v3(x + hp.swingX + r * dx, y + r * dy, z + skirtOffset(tv, az));
      return sub(heartToTorso(heart.frame, p), beam.origin);
    };
    let lo = Math.PI / 2, hi = 3 * Math.PI / 2;
    const side = dot(point(lo), beam.normal);
    if (side * dot(point(hi), beam.normal) > 0) return;
    for (let i = 0; i < 12; i++) {
      const mid = (lo + hi) / 2;
      if (side * dot(point(mid), beam.normal) > 0) lo = mid;
      else hi = mid;
    }
    const p = point((lo + hi) / 2);
    const u = dot(p, beam.lateral), v = dot(p, beam.forward);
    if (v > 0) return { u, v };
  };
  const ed = hinge(0), es = hinge(tables.timings.ejectionEndS / tables.rrS);
  if (ed && es) {
    const cursorThetaRad = Math.atan2(ed.u + es.u, ed.v + es.v);
    const gateDepthCm = ed.u * Math.sin(cursorThetaRad) + ed.v * Math.cos(cursorThetaRad);
    return { cursorThetaRad, gateDepthCm };
  }
}

/**
 * Apical foreshortening angle (deg) matching `viewQuality.ts`:
 * angle between the LV long axis and the imaging plane + 12°/cm of apex out-of-plane distance.
 */
export function apicalForeshorteningDeg(
  heart: HeartModel,
  thorax: ThoraxModel,
  control: ProbeControl,
): number {
  const beam = beamFrameFromPose(poseFromControl(thorax, control));
  const lvAxis = heartDirToTorso(heart.frame, v3(0, 0, 1));
  const axisPlaneAngle = radToDeg(Math.asin(Math.min(1, Math.abs(dot(lvAxis, beam.normal)))));
  const apex = heartToTorso(heart.frame, v3(0, 0, heart.lv.lengthCm - 0.3));
  const apexDist = Math.abs(dot(sub(apex, beam.origin), beam.normal));
  return axisPlaneAngle + apexDist * 12;
}

/** A coarse structure-only apical or subcostal fan (no echo), to compare candidate planes. */
export function heartSectionSampler(
  heart: HeartModel,
  thorax: ThoraxModel,
  window: 'apical' | 'subcostal',
  diaphragm?: DiaphragmMap,
  clipLung = window === 'subcostal',
  fan?: { depthCm: number; sectorDeg: number; lines: number; samples: number },
) {
  const q = makeSample();
  const liverWindow = diaphragm ? { ...thorax, diaphragmMap: diaphragm } : thorax;
  const spec = {
    lines: fan?.lines ?? 80,
    samples: fan?.samples ?? 160,
    depthCm: fan?.depthCm ?? 22,
    sectorRad: ((fan?.sectorDeg ?? 80) * Math.PI) / 180,
  };
  const labels = new Uint8Array(spec.lines * spec.samples);
  const local = (v: Vec3) =>
    [dot(v, heart.frame.ex), dot(v, heart.frame.ey), dot(v, heart.frame.ez)] as const;
  const scan = (c: ProbeControl, classify: HeartSectionClassifier) => withSkipSurfaceNormals(() => {
    const beam = beamFrameFromPose(poseFromControl(thorax, c));
    const o = torsoToHeart(heart.frame, beam.origin),
      lat = local(beam.lateral),
      down = local(beam.forward);
    labels.fill(0);
    for (let l = 0; l < spec.lines; l++) {
      const angle = ((l + 0.5) / spec.lines - 0.5) * spec.sectorRad;
      const s = Math.sin(angle),
        co = Math.cos(angle);
      const dx = lat[0] * s + down[0] * co,
        dy = lat[1] * s + down[1] * co,
        dz = lat[2] * s + down[2] * co;
      const tx = beam.lateral.x * s + beam.forward.x * co,
        ty = beam.lateral.y * s + beam.forward.y * co,
        tz = beam.lateral.z * s + beam.forward.z * co;
      for (let j = 0; j < spec.samples; j++) {
        const r = ((j + 0.5) * spec.depthCm) / spec.samples;
        const inside = classify(o.x + r * dx, o.y + r * dy, o.z + r * dz, q);
        if (clipLung) {
          const x = beam.origin.x + r * tx,
            y = beam.origin.y + r * ty,
            z = beam.origin.z + r * tz;
          // Once a ray hits pleura the display contains reverberation behind it.
          if (
            isAnteriorLung(liverWindow, x, y, z) ||
            (!inside &&
              classifyThorax(liverWindow, x, y, z, q, q.sdf) &&
              q.structure === Structure.Lung)
          )
            break;
        }
        if (inside) labels[l * spec.samples + j] = q.structure;
      }
    }
    return labels;
  });
  return { spec, scan };
}

/** Fan a right-heart apical window about the footprint. Choose the fullest atrial body
 * whose roof, tricuspid insertion and RV inflow are in the same long-axis cut. */
export function focusRightAtrium(
  base: ProbeControl,
  heart: HeartModel,
  thorax: ThoraxModel,
  anatomy: object,
  atEndSystole: () => HeartSectionClassifier,
  window: 'apical' | 'subcostal' = 'apical',
  diaphragm?: DiaphragmMap,
  subcostalPhases?: () => readonly HeartSectionClassifier[],
): ProbeControl {
  const cache = caches[window];
  const saved = cache.get(anatomy);
  if (saved?.thorax === thorax) return saved.control;
  const classify = atEndSystole();
  const { spec, scan } = heartSectionSampler(heart, thorax, window, diaphragm);
  const dr = spec.depthCm / spec.samples;
  const da = spec.sectorRad / spec.lines;
  const areas = new Float64Array(64);
  const measure = (labels: Uint8Array) => {
    areas.fill(0);
    let rightClip = 0;
    for (let i = 0; i < labels.length; i++) {
      const s = labels[i]!;
      areas[s]! += ((i % spec.samples) + 0.5) * dr * dr * da;
      const line = Math.floor(i / spec.samples);
      if (line >= spec.lines - 2 && (s === Structure.LvCavity || s === Structure.LvWallLateral || s === Structure.LvApex)) {
        rightClip++;
      }
    }
    return {
      ra: areas[Structure.RaCavity]!,
      la: areas[Structure.LaCavity]!,
      rv: areas[Structure.RvCavity]!,
      lv: areas[Structure.LvCavity]!,
      mitral: areas[Structure.MitralAnterior]! + areas[Structure.MitralPosterior]!,
      tricuspid: areas[Structure.TricuspidValve]!,
      ias: areas[Structure.InteratrialSeptum]!,
      ao: areas[Structure.AorticRoot]! + areas[Structure.Lvot]!,
      apex: areas[Structure.LvApex]!,
      lvInf: areas[Structure.LvWallInferior]!,
      rightClip,
    };
  };
  const fourChamberScore = (labels: Uint8Array) => {
    const { ra, la, rv, lv, mitral, tricuspid, ias, ao, apex, lvInf, rightClip } = measure(labels);
    // Keep all 4 chambers, LV apex, IAS, and both AV valves cleanly in-plane while rejecting anterior 5-chamber
    // aortic-root cuts and inferior-wall grazing cuts (which otherwise darkened the LV lateral wall and hid the apex).
    const chambers = Math.min(1, ra / 5.5, la / 4.5, rv / 6.0, lv / 7.5);
    const junctions =
      Math.min(1, mitral / 0.22) +
      Math.min(1, tricuspid / 0.22) +
      0.85 * Math.min(1, ias / 0.28);
    return (
      chambers * (
        0.85 * Math.min(15, ra) +
        0.85 * Math.min(14, rv) +
        0.60 * Math.min(15, la) +
        0.85 * Math.min(18, lv) +
        3.6 * junctions +
        1.6 * Math.min(2.5, apex)
      ) -
      0.30 * Math.max(0, lvInf - 4.0) -
      3.8 * ao -
      0.08 * rightClip
    );
  };
  const previousScore = (c: ProbeControl) => {
    const labels = scan(c, classify);
    if (window === 'apical') return extractRaContour(labels, spec)?.areaCm2 ?? 0;
    return fourChamberScore(labels);
  };
  const rotations = window === 'apical' ? [0, -4, 4, -8, 8] : [0, -8, 8, -16, 16, -24, 24];
  const tilts =
    window === 'apical' ? [0, -2, 2, -4, 4] : [0, -5, 5, -10, 10, -15, 15];
  const anglePenalty = window === 'apical' ? 0.06 : 0.010;
  const search = (score: (c: ProbeControl) => number) => {
    const apical = window === 'apical';
    let best: ProbeControl | null = null;
    let bestScore = -Infinity;
    let fallback = base;
    let fallbackForeshortening = Infinity;
    let fallbackScore = -Infinity;
    const consider = (c: ProbeControl, penalty: number) => {
      if (apical) {
        const foreshortening = apicalForeshorteningDeg(heart, thorax, c);
        if (foreshortening > MAX_FOCUS_FORESHORTENING_DEG) {
          if (best === null) {
            if (foreshortening < fallbackForeshortening - 1e-6) {
              fallback = c;
              fallbackForeshortening = foreshortening;
              fallbackScore = score(c) - penalty;
            } else if (Math.abs(foreshortening - fallbackForeshortening) <= 1e-6) {
              const value = score(c) - penalty;
              if (value > fallbackScore) {
                fallback = c;
                fallbackForeshortening = foreshortening;
                fallbackScore = value;
              }
            }
          }
          return;
        }
      }
      const value = score(c) - penalty;
      if (value > bestScore) {
        best = c;
        bestScore = value;
      }
    };
    consider(base, 0);
    for (const rotation of rotations) {
      for (const tilt of tilts) {
        if (!rotation && !tilt) continue;
        consider(nudgedControl(base, tilt, rotation), anglePenalty * (Math.abs(tilt) + Math.abs(rotation)));
      }
    }
    const chosen = best ?? fallback;
    if (window === 'subcostal') {
      // Keep the probe seated centrally on the hepatic dome (preserving perpendicular diaphragm incidence,
      // portal sheath visualization, and abdominal aorta access) while rotating/tilting to eliminate AorticRoot.
      for (const turn of [0, 8, -8, 16, -16]) {
        for (const angle of [0, -5, 5, -10, 10]) {
          if (!turn && !angle) continue;
          const trial = nudgedControl(chosen, angle, turn);
          consider(trial, 0.012 * (Math.abs(angle) + Math.abs(turn)));
        }
      }
    }
    return best ?? fallback;
  };
  let best = search(previousScore);
  const phases = subcostalPhases?.();
  const diastole = phases?.[0];
  if (phases && diastole) {
    const balanced = search((control) => {
      const es = fourChamberScore(scan(control, classify));
      const ed = fourChamberScore(scan(control, diastole));
      return Math.min(es, ed) + 0.2 * Math.max(es, ed);
    });
    const junctionCoverage = (control: ProbeControl) => {
      const coverage = { both: 0, mitral: 0, tricuspid: 0 };
      for (const phase of phases) {
        for (const tilt of [0, 4, -4]) {
          const section = tilt ? nudgedControl(control, tilt, 0) : control;
          const { mitral, tricuspid, ra, la, rv, lv } = measure(scan(section, phase));
          const chambers = Math.min(1, ra / 6, la / 5, rv / 7, lv / 8);
          coverage.both += chambers * Math.min(1, mitral / 0.24, tricuspid / 0.24);
          coverage.mitral += Math.min(1, mitral / 0.24);
          coverage.tricuspid += Math.min(1, tricuspid / 0.24);
        }
      }
      return coverage;
    };
    const initial = junctionCoverage(best);
    const candidate = junctionCoverage(balanced);
    if (candidate.both > initial.both && candidate.mitral >= 0.9 * initial.mitral &&
        candidate.tricuspid >= 0.9 * initial.tricuspid) best = balanced;
  }
  cache.set(anatomy, { thorax, control: best });
  return best;
}

const rvCache = new WeakMap<object, { thorax: ThoraxModel; control: ProbeControl }>();

/** Fraction of the central RV long axis where blood outlines both septal faces. */
function septalSupport(
  labels: Uint8Array,
  spec: Pick<PolarFrameSpec, 'depthCm' | 'sectorRad' | 'samples' | 'lines'>,
  contour: readonly { x: number; y: number }[],
) {
  const radii = contour.map(p => Math.hypot(p.x, p.y));
  const apex = Math.min(...radii), length = Math.max(...radii) - apex;
  const dr = spec.depthCm / spec.samples, da = spec.sectorRad / spec.lines;
  const first = Math.max(0, Math.ceil((apex + 0.17 * length) / dr - 0.5));
  const last = Math.min(spec.samples - 1, Math.floor((apex + 0.81 * length) / dr - 0.5));
  let visible = 0;
  for (let j = first; j <= last; j++) {
    const pitch = (j + 0.5) * dr * da;
    let rv = 0, lv = 0, lastRv = -1, firstLv = spec.lines, septumBeforeLv = -1;
    for (let l = 0; l < spec.lines; l++) {
      const tissue = labels[l * spec.samples + j];
      if (tissue === Structure.RvCavity) { rv++; lastRv = l; }
      if (tissue === Structure.LvCavity) { lv++; firstLv = Math.min(firstLv, l); }
      if (tissue === Structure.LvWallSeptal && firstLv === spec.lines) septumBeforeLv = l;
    }
    if (septumBeforeLv > lastRv && rv * pitch > 0.35 && lv * pitch > 0.4) visible++;
  }
  return visible / Math.max(1, last - first + 1);
}

const a5cCache = new WeakMap<HeartModel, {
  thorax: ThoraxModel; tables: BeatTables; key: string; control: ProbeControl;
}>();
type SurveyFan = { depthCm: number; sectorDeg: number; steerDeg: number };
type CachedSurvey = { thorax: ThoraxModel; key: string; control: ProbeControl };
const sub4cCache = new WeakMap<HeartModel, CachedSurvey>();
const rvSurveyCache = new WeakMap<HeartModel, CachedSurvey>();

export const SUBCOSTAL_FOUR_CHAMBER_FAN = { sectorDeg: 98, steerDeg: 9, depthCm: 19 } as const;

function surveyKey(base: ProbeControl, fan: SurveyFan) {
  return [base.u, base.v, base.tiltDeg, base.rotationDeg, base.rockDeg, base.pressure,
    fan.depthCm, fan.sectorDeg, fan.steerDeg].join('|');
}

/** Solve the tilt at each contact, keeping the named structure on the inflow
 * side of the plane. A secant step accounts for orientation relative to skin
 * and for the change in lever arm as the probe slides. */
function aimAtInflow(base: ProbeControl, thorax: ThoraxModel, point: Vec3, turn: number, offset: number) {
  const distance = (tilt: number) => {
    const b = beamFrameFromPose(poseFromControl(thorax, nudgedControl(base, tilt, turn)));
    return dot(sub(point, b.origin), b.normal);
  };
  const start = distance(0), slope = (distance(2) - start) / 2;
  const tilt = slope > 0.025 ? Math.max(-10, Math.min(10, (offset - start) / slope)) : 0;
  return nudgedControl(base, tilt, turn);
}

/** Two-way amplitude loss (Np, near 2.5 MHz) beyond average soft tissue on the straight ray from the probe to a point. */
function excessLossNp(
  heart: HeartModel, thorax: ThoraxModel, beam: ReturnType<typeof beamFrameFromPose>, target: Vec3,
  section: HeartSectionClassifier,
): number {
  const axis = sub(target, beam.origin);
  const a = dot(axis, beam.lateral), f = dot(axis, beam.forward);
  const reach = Math.hypot(a, f), step = 0.12, q = makeSample();
  let loss = 0;
  for (let r = step / 2; r < reach; r += step) {
    const s = (r * a) / reach, c = (r * f) / reach;
    const x = beam.origin.x + s * beam.lateral.x + c * beam.forward.x;
    const y = beam.origin.y + s * beam.lateral.y + c * beam.forward.y;
    const z = beam.origin.z + s * beam.lateral.z + c * beam.forward.z;
    const p = torsoToHeart(heart.frame, { x, y, z });
    if (!section(p.x, p.y, p.z, q)) classifyThorax(thorax, x, y, z, q, q.sdf);
    loss += (TISSUE_PROPS[q.tissue]!.attenuation - 0.5) * step;
  }
  return 0.58 * loss;
}

/** Atrial lumen (cm²) whose slice edges touch the aortic root. A centre plane that clears the root
 * can still draw it there as a bright ring between the atria, from the sides of the slice. */
function rootOverAtria(heart: HeartModel, thorax: ThoraxModel, spec: FanSpec) {
  const q = makeSample();
  const local = (v: Vec3) => v3(dot(v, heart.frame.ex), dot(v, heart.frame.ey), dot(v, heart.frame.ez));
  const dr = spec.depthCm / spec.samples, da = spec.sectorRad / spec.lines;
  return (steered: ProbeControl, sec: HeartSectionClassifier, labels: Uint8Array) => {
    const beam = beamFrameFromPose(poseFromControl(thorax, steered));
    const o = torsoToHeart(heart.frame, beam.origin);
    const lat = local(beam.lateral), down = local(beam.forward), normal = local(beam.normal);
    let area = 0;
    for (let l = 0; l < spec.lines; l++) {
      const angle = (l + 0.5) * da - spec.sectorRad / 2, sin = Math.sin(angle), cos = Math.cos(angle);
      // Every other sample is enough: the ring is centimetres long.
      for (let j = l & 1; j < spec.samples; j += 2) {
        const s = labels[l * spec.samples + j];
        if (s !== Structure.LaCavity && s !== Structure.RaCavity) continue;
        const r = (j + 0.5) * dr, half = sliceHalfWidthCm(r);
        for (const side of [-half, half]) {
          if (
            sec(
              o.x + r * (lat.x * sin + down.x * cos) + side * normal.x,
              o.y + r * (lat.y * sin + down.y * cos) + side * normal.y,
              o.z + r * (lat.z * sin + down.z * cos) + side * normal.z, q,
            ) && q.tissue !== Tissue.Blood &&
            (q.structure === Structure.AorticRoot || q.structure === Structure.AorticValve ||
              q.structure === Structure.AscendingAorta)
          ) {
            area += 2 * r * dr * da;
            break;
          }
        }
      }
    }
    return area;
  };
}

/** Score the actual subcostal fan at both ends of the beat. Its centre
 * plane may clear the root and still draw a bright ring in atrial blood
 * from the sides of the slice. Test both faces before accepting a slide. */
export function focusAnalyticSubcostalFourChamber(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
  fan: SurveyFan = SUBCOSTAL_FOUR_CHAMBER_FAN,
): ProbeControl {
  const saved = sub4cCache.get(heart);
  const key = surveyKey(base, fan);
  if (saved?.thorax === thorax && saved.key === key) return saved.control;
  const section = (phase: number): HeartSectionClassifier => {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    return (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q);
  };
  const ed = section(0);
  const es = section(tables.timings.ejectionEndS / tables.rrS);
  const { sectorDeg, steerDeg, depthCm } = fan;
  const { spec, scan } = heartSectionSampler(heart, thorax, 'subcostal', undefined, true,
    { depthCm, sectorDeg, lines: 72, samples: 124 });
  const dr = spec.depthCm / spec.samples;
  const da = spec.sectorRad / spec.lines;
  const rootInSlice = rootOverAtria(heart, thorax, spec);
  const evalPlane = (ctrl: ProbeControl) => {
    const steered = steerSectorInPlane(ctrl, steerDeg);
    const scoreOne = (sec: HeartSectionClassifier) => {
      const labels = scan(steered, sec).slice();
      const areas = new Float64Array(64);
      let blockedLines = 0;
      let rightClip = 0, leftClip = 0;
      for (let l = 0; l < spec.lines; l++) {
        let nonZero = 0;
        for (let j = 0; j < spec.samples; j++) {
          const s = labels[l * spec.samples + j]!;
          if (s) {
            nonZero++;
            areas[s]! += (j + 0.5) * dr * dr * da;
            if (l >= spec.lines - 2 && (s === Structure.LvCavity || s === Structure.LvWallLateral || s === Structure.LvApex)) {
              rightClip++;
            }
            if (l < 2 && (s === Structure.RaCavity || s === Structure.RaWall || s === Structure.RvCavity || s === Structure.RvWall)) {
              leftClip++;
            }
          }
        }
        if (l >= spec.lines * 0.15 && l <= spec.lines * 0.85 && nonZero === 0) blockedLines++;
      }
      const ra = areas[Structure.RaCavity]!;
      const la = areas[Structure.LaCavity]!;
      const rv = areas[Structure.RvCavity]!;
      const lv = areas[Structure.LvCavity]!;
      const mitral = areas[Structure.MitralAnterior]! + areas[Structure.MitralPosterior]!;
      const tricuspid = areas[Structure.TricuspidValve]!;
      const ias = areas[Structure.InteratrialSeptum]!;
      const ao = areas[Structure.AorticRoot]! + areas[Structure.AorticValve]! + areas[Structure.Lvot]!;
      const apex = areas[Structure.LvApex]!;
      const lvInf = areas[Structure.LvWallInferior]!;
      const chambers = Math.min(1, ra / 5.0, la / 4.5, rv / 5.5, lv / 7.0);
      const junctions =
        Math.min(1, mitral / 0.22) +
        Math.min(1, tricuspid / 0.22) +
        1.2 * Math.min(1, ias / 0.28);
      const score =
        chambers * (
          0.8 * Math.min(14, ra) +
          0.8 * Math.min(14, rv) +
          0.65 * Math.min(14, la) +
          0.9 * Math.min(18, lv) +
          4.2 * junctions +
          2.0 * Math.min(2.5, apex)
        ) -
        0.35 * Math.max(0, lvInf - 4.0) -
        12.0 * ao -
        2.4 * (leftClip + rightClip) -
        14 * Math.max(0, 1.8 - apex) -
        0.35 * blockedLines;
      return { score, ias, ao, blockedLines, labels };
    };
    const rEd = scoreOne(ed);
    const rEs = scoreOne(es);
    const total = (edScore: number, esScore: number) =>
      Math.min(edScore, esScore) + 0.25 * Math.max(edScore, esScore);
    return {
      score: total(rEd.score, rEs.score),
      /** The score once the slice thickness is charged. It can only fall. */
      thickScore: () => total(
        rEd.score - 80 * rootInSlice(steered, ed, rEd.labels),
        rEs.score - 80 * rootInSlice(steered, es, rEs.labels),
      ),
      minIas: Math.min(rEd.ias, rEs.ias),
      maxAo: Math.max(rEd.ao, rEs.ao),
      maxBlocked: Math.max(rEd.blockedLines, rEs.blockedLines),
    };
  };
  const normal = beamFrameFromPose(poseFromControl(thorax, base)).normal;
  const tv = heartToTorso(heart.frame, heartLandmarks(heart).find(l => l.id === 'tv')!.p);
  const effusion = heart.anatomy.pericardium.effusionCm >= 1;
  let best = base;
  let bestScore = -Infinity;
  const consider = (du: number, dv: number, turn: number, offset: number, pressure = base.pressure) => {
    const contact = { ...base, u: base.u + du, v: Math.min(-7.6, base.v + dv), pressure };
    const cand = aimAtInflow(contact, thorax, tv, turn, offset);
    const beam = beamFrameFromPose(poseFromControl(thorax, cand));
    const swing = radToDeg(Math.acos(Math.min(1, Math.abs(dot(beam.normal, normal)))));
    if (swing > (effusion ? 1.9 : 14)) return;
    const ev = evalPlane(cand);
    if (ev.maxAo > 0.14 || ev.minIas < 0.18) return;
    const penalty = 0.22 * swing + 0.3 * Math.abs(du);
    if (ev.score - penalty <= bestScore) return;
    const score = ev.thickScore() - penalty;
    if (score > bestScore) { best = cand; bestScore = score; }
  };
  for (const du of [-2, -1.5, -1, 0, 1]) {
    for (const turn of effusion ? [0, 1] : [3, 6, 9, 12]) {
      consider(du, 0.5, turn, -1.095);
      consider(du, 0.85, turn, -1.075);
    }
  }
  // A thick or small LV empties onto its inferior wall, where a clockwise cut
  // loses the cavity at end systole. Square the plane to its long axis. A large
  // RV keeps the clockwise cut, which shows its full width.
  if (!effusion && heart.anatomy.rv.basalDiameterCm < 4.5) {
    for (const du of [-1, 0]) for (const turn of [-4, 0]) for (const offset of [-1.1, -0.8]) consider(du, 0.85, turn, offset);
  }
  // At a narrow aperture or with a long LV, lighten the footprint
  // slightly while keeping full coupling and a margin at the apex.
  if (sectorDeg < 90) {
    for (const du of [-2.16, -2.08, -2]) consider(du, 0.24, 10.8, -1.101, 0.36);
  } else if (!effusion && heart.anatomy.lv.eddCm >= 5.6) {
    for (const turn of [3.5, 4]) consider(0.3, 0.52, turn, -1.105, 0.36);
    consider(0.3, 0.65, 4.5, -1.1, 0.36);
  }
  // A large RV brings the lateral wall closer to the probe. Offer a
  // shallower tricuspid offset under the same thick-slice and apex checks.
  if (!effusion && heart.anatomy.rv.basalDiameterCm >= 4.5) {
    consider(-1.5, 0.65, 2, -0.82);
  }
  sub4cCache.set(heart, { thorax, key, control: best });
  return best;
}

export function apicalFiveChamberSurvey(a: HeartModel['anatomy']) {
  // The ascending aorta curves out of this plane 3 cm beyond the valve. A deeper fan shows that grazing exit as a
  // blind U, so the arc crosses the tube while both walls still run side by side, just below the atrial roofs.
  // An effusion holds the root about a centimetre deeper.
  const depthCm = a.lv.eddCm >= 6 && a.la.volumeMl >= 80 ? 16 : a.pericardium.effusionCm >= 1 ? 15.5 : 14.5;
  return { depthCm, sectorDeg: 92, steerDeg: -2 };
}

type FanSpec = Pick<PolarFrameSpec, 'lines' | 'samples' | 'depthCm' | 'sectorRad'>;

/** Four-connected, ordered blood paths. The input contains only blood labels:
 * vessel wall and lumen can share a structure ID, so structure alone is insufficient.
 * Reuse the scratch arrays across phases and candidates. */
export function apicalBloodPath(spec: FanSpec) {
  const { lines, samples: n } = spec;
  const size = lines * n, dr = spec.depthCm / n, da = spec.sectorRad / lines;
  const stage = new Uint8Array(size);
  const clearance = new Float32Array(size);
  const queue = new Int32Array(size);
  const visited = new Uint8Array(size);
  return (blood: Uint8Array, outflow: boolean) => {
    const end = outflow ? 4 : 2;
    // Chamfer distance to the nearest non-lumen sample, in cm. Angular pitch
    // increases with radius. Never wrap the bottom of a ray onto the next ray.
    for (let i = 0; i < size; i++) {
      const s = blood[i];
      const level = s === Structure.LvCavity ? 1
        : !outflow ? (s === Structure.LaCavity ? 2 : 0)
        : s === Structure.Lvot ? 2 : s === Structure.AorticRoot ? 3 : s === Structure.AscendingAorta ? 4 : 0;
      stage[i] = level;
      const j = i % n;
      const dx = (j + 0.5) * dr * da;
      clearance[i] = level ? Math.min(
        j && stage[i - 1] ? clearance[i - 1]! + dr : dr / 2,
        i >= n && stage[i - n] ? clearance[i - n]! + dx : dx / 2,
      ) : 0;
    }
    let seed = -1;
    for (let i = size - 1; i >= 0; i--) {
      if (!stage[i]) continue;
      const j = i % n, dx = (j + 0.5) * dr * da;
      clearance[i] = Math.min(clearance[i]!,
        j < n - 1 && stage[i + 1] ? clearance[i + 1]! + dr : dr / 2,
        i < size - n && stage[i + n] ? clearance[i + n]! + dx : dx / 2);
      if (stage[i] === 1 && (seed < 0 || clearance[i]! > clearance[seed]!)) seed = i;
    }
    let radiusCm = 0, lengthCm = 0, areaCm2 = 0, exitWidthCm = 0;
    if (seed >= 0) {
      // Approximate the widest path by flooding nested erosions. The last pass
      // measures only the reachable distal component, including its thin edges.
      for (const margin of [0.32, 0.24, 0.16, 0.1, 0.06, 0.03, 0]) {
        if (margin && (radiusCm || clearance[seed]! < margin)) continue;
        visited.fill(0);
        queue[0] = seed;
        visited[seed] = 1;
        let count = 1, first = n, last = -1, area = 0, arc = 0;
        const visit = (i: number, level: number) => {
          if (visited[i] || clearance[i]! < margin || (stage[i] !== level && stage[i] !== level + 1)) return;
          visited[i] = 1;
          queue[count++] = i;
        };
        for (let k = 0; k < count; k++) {
          const i = queue[k]!, j = i % n, level = stage[i]!;
          if (level === end) {
            first = Math.min(first, j);
            last = Math.max(last, j);
            area += (j + 0.5) * dr * dr * da;
            if (j === n - 1) arc += (j + 0.5) * dr * da;
          }
          if (j) visit(i - 1, level);
          if (j + 1 < n) visit(i + 1, level);
          if (i >= n) visit(i - n, level);
          if (i + n < size) visit(i + n, level);
        }
        if (last < 0) continue;
        if (margin) radiusCm = margin;
        else {
          areaCm2 = area;
          lengthCm = (last - first + 1) * dr;
          exitWidthCm = arc;
        }
      }
    }
    return { radiusCm, lengthCm, areaCm2, exitWidthCm };
  };
}

/** Optimize the 2D fan only. The Doppler reference stays on the canonical axis. */
export function focusAnalyticApicalFiveChamber(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
  framing = apicalFiveChamberSurvey(heart.anatomy),
): ProbeControl {
  const { depthCm, sectorDeg, steerDeg } = framing;
  const key = JSON.stringify([base, depthCm, sectorDeg, steerDeg]);
  const saved = a5cCache.get(heart);
  if (saved?.thorax === thorax && saved.tables === tables && saved.key === key) return saved.control;
  const t = tables.timings;
  const calcified = heart.anatomy.aorticValve.calcification >= 0.5;
  const section = (time: number): HeartSectionClassifier => {
    const pose = computeHeartPose(heart, cycleStateAt(tables, Math.min(0.99, time / tables.rrS)));
    return (x, y, z, q) => {
      if (!classifyHeart(heart, pose, x, y, z, q)) return false;
      // The orifice of a calcified valve is a few millimetres wide. Demanding it in the cut sent the
      // fan past both atria: follow the outflow through its leaflets, which the image still shows.
      if (calcified && q.structure === Structure.AorticValve) {
        q.structure = Structure.AorticRoot;
        return true;
      }
      if (
        q.tissue !== Tissue.Blood &&
        q.structure !== Structure.MitralAnterior &&
        q.structure !== Structure.MitralPosterior
      ) {
        q.structure = Structure.None;
      }
      return true;
    };
  };
  const systole = section((t.ejectionStartS + t.ejectionEndS) / 2);
  const filling = section(t.mitralOpenS + t.eAccelS);
  const { spec, scan } = heartSectionSampler(heart, thorax, 'apical', undefined, true,
    { depthCm, sectorDeg, lines: 96, samples: 160 });
  const path = apicalBloodPath(spec);
  const dr = depthCm / spec.samples, da = spec.sectorRad / spec.lines;
  const measure = (control: ProbeControl, phase: HeartSectionClassifier) => {
    const blood = scan(control, phase);
    const areas = new Float64Array(64);
    for (let i = 0; i < blood.length; i++) {
      const s = blood[i]!;
      if (s) areas[s]! += ((i % spec.samples) + 0.5) * dr * dr * da;
    }
    return {
      ...path(blood, phase === systole),
      la: areas[Structure.LaCavity]!, ra: areas[Structure.RaCavity]!,
      rv: areas[Structure.RvCavity]!, lv: areas[Structure.LvCavity]!,
      mv: areas[Structure.MitralAnterior]! + areas[Structure.MitralPosterior]!,
    };
  };
  const laTargetCm2 = Math.min(9, Math.max(5.5, 0.16 * heart.anatomy.la.volumeMl));
  const beam = (c: ProbeControl) => beamFrameFromPose(poseFromControl(thorax, c));
  const reference = beam(base);
  const rvMark = heartLandmarks(heart).find(l => l.id === 'rv')!;
  const rvCentre = heartToTorso(heart.frame, rvMark.p), rvReach = landmarkReachCm(rvMark.radius);
  const candidates: { control: ProbeControl; score: number; outflow: number; inflow: number; at: [number, number, number] }[] = [];
  // A lumen narrower than ~3 mm is a graze: the near wall then bridges the aorta inside the slice thickness.
  const calibre = (r: number) => 10 * Math.min(1, r / 0.32) + 45 * Math.min(1, r / 0.16);
  // The open tube: lumen past the junction, its calibre, and the width it still has at the edge of the image.
  const tubeScore = (m: ReturnType<typeof path>) =>
    60 * Math.min(1, m.areaCm2, m.lengthCm) + 60 * Math.min(1, m.areaCm2 / 2.2, m.lengthCm / 1.2) +
    calibre(m.radiusCm) + 130 * Math.min(1, m.exitWidthCm / 1.7);
  const consider = (tilt: number, turn: number, slide: number) => {
    const c = steerSectorInPlane(nudgedControl({ ...base, v: base.v + slide }, tilt, turn), steerDeg);
    const b = beam(c);
    const angle = radToDeg(Math.acos(Math.min(1, Math.abs(dot(reference.normal, b.normal)))));
    if (angle > 6) return;
    const fsh = apicalForeshorteningDeg(heart, thorax, c);
    if (fsh > MAX_FOCUS_FORESHORTENING_DEG) return;
    // A translated footprint can put a rib across an otherwise excellent
    // arterial cut. Check the actual steered sector before accepting it.
    let blocked = 0;
    for (let i = 0; i < 17; i++) {
      const theta = (i / 16 - 0.5) * spec.sectorRad;
      const co = Math.cos(theta), si = Math.sin(theta);
      const dx = b.forward.x * co + b.lateral.x * si;
      const dy = b.forward.y * co + b.lateral.y * si;
      const dz = b.forward.z * co + b.lateral.z * si;
      for (let r = 0.2; r < 4; r += 0.2) {
        const x = b.origin.x + dx * r, y = b.origin.y + dy * r, z = b.origin.z + dz * r;
        if (isInRib(thorax, x, y, z) || isAnteriorLung(thorax, x, y, z)) {
          blocked++;
          break;
        }
      }
    }
    const m = measure(c, systole);
    if (!m.areaCm2) return;
    const e = measure(c, filling);
    const la = Math.min(m.la, e.la), ra = Math.min(m.ra, e.ra);
    const rv = Math.min(m.rv, e.rv), lv = Math.min(m.lv, e.lv);
    const balance = Math.min(1, la / 4.5, ra / 4, rv / 7, lv / 9);
    const laRetention = Math.min(1, la / laTargetCm2);
    const laStarvePenalty = la < 2.5 ? 22 * (2.5 - la) : 0;
    const mvVisible = Math.min(1, e.mv / 0.30);
    const inflow = Math.min(1, e.areaCm2 / 3, e.radiusCm / 0.16);
    const outflow = tubeScore(m);
    const rvOffset = Math.abs(dot(sub(rvCentre, b.origin), b.normal)) / rvReach;
    const score =
      outflow + 44 * balance + 190 * laRetention + 18 * mvVisible - laStarvePenalty +
      20 * Math.min(1, ra / 8) + 7 * Math.min(1, rv / Math.max(10, 0.5 * lv)) +
      50 * inflow - 3 * fsh - 4 * angle - 90 * Math.max(0, rvOffset - 0.94) - 2 * Math.abs(slide) - 2.5 * blocked;
    candidates.push({ control: c, score, outflow, inflow, at: [tilt, turn, slide] });
  };
  for (const slide of [0, -0.5]) {
    for (const turn of [0.5, 2.25, 4, 5.5]) {
      for (const tilt of [-3.5, -2.25, -1, -0.3, 0.3]) consider(tilt, turn, slide);
    }
  }
  // Sample the rim of the six-degree cone, where an effusion can
  // displace the atrium posteriorly relative to the proximal aorta.
  consider(0, 5.6, 0);
  consider(-4.15, 4.3, 0);
  consider(-2.43, 5.4, -0.45);
  consider(-3, 5, -0.3);
  consider(-0.6, 5.7, -0.6);

  // Refine about the best coarse planes: the atrium and the arterial lumen trade off within a fraction of a degree.
  const starts = candidates.sort((a, b) => b.score - a.score).slice(0, 4).map(c => c.at);
  for (const [tilt, turn, slide] of starts) {
    for (const step of [-0.6, 0.6]) {
      consider(tilt + step, turn, slide);
      consider(tilt, turn + step, slide);
      consider(tilt, turn, slide + step / 2);
    }
  }
  // A coarse ray can jump a leaflet. Confirm the best paths at acquisition
  // resolution and only credit the tube supported by both grids. A score
  // can only decrease here, so stop once no remaining candidate can win.
  const fineSpec = polarSpecFor({ ...DEFAULT_ACQUISITION, depthCm, sectorDeg }, 'high');
  const fine = heartSectionSampler(heart, thorax, 'apical', undefined, true, { ...fineSpec, sectorDeg });
  const confirm = apicalBloodPath(fine.spec);
  let best = steerSectorInPlane(base, steerDeg), bestScore = -Infinity;
  for (const candidate of candidates.sort((a, b) => b.score - a.score)) {
    if (candidate.score <= bestScore) break;
    const m = confirm(fine.scan(candidate.control, systole), true);
    if (!m.areaCm2) continue;
    let score = candidate.score - Math.max(0, candidate.outflow - tubeScore(m));
    if (!m.radiusCm) score -= 16;
    if (candidate.inflow && score > bestScore) {
      const e = confirm(fine.scan(candidate.control, filling), false);
      score -= 50 * Math.max(0, candidate.inflow - Math.min(e.areaCm2 / 3, e.radiusCm / 0.16));
    }
    if (score > bestScore) {
      best = candidate.control;
      bestScore = score;
    }
  }
  a5cCache.set(heart, { thorax, tables, key, control: best });
  return best;
}

/** Survey the long RV axis from the adjacent intercostal footprint. The
 * narrower measurement beam below retains its own TAPSE and Doppler aim. */
export function focusAnalyticRightVentricle(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables, fan?: SurveyFan,
): ProbeControl {
  if (fan) {
    const key = surveyKey(base, fan);
    const saved = rvSurveyCache.get(heart);
    if (saved?.thorax === thorax && saved.key === key) return saved.control;
    const { spec, scan } = heartSectionSampler(heart, thorax, 'apical', undefined, true,
      { ...fan, lines: 64, samples: 128 });
    const marks = heartLandmarks(heart);
    const rv = heartToTorso(heart.frame, marks.find(l => l.id === 'rv')!.p);
    const valve = marks.find(l => l.id === 'av')!;
    const av = heartToTorso(heart.frame, valve.p), avReach = landmarkReachCm(valve.radius);
    const rootInSlice = rootOverAtria(heart, thorax, spec);
    const phases = [0, tables.timings.ejectionEndS / tables.rrS].map(phase =>
      computeHeartPose(heart, cycleStateAt(tables, phase)));
    const dr = spec.depthCm / spec.samples, da = spec.sectorRad / spec.lines;
    let best: ProbeControl | undefined;
    let top = -Infinity;
    for (const du of [-0.7, -0.25, 0.1, 0.4, 0.85]) for (const dv of [-0.55, -0.24, 0.18]) for (const turn of [-10, -6, -2, 1]) {
      const contact = { ...base, u: base.u + du, v: base.v + dv };
      const cand = aimAtInflow(contact, thorax, rv, turn, 0.94);
      const short = apicalForeshorteningDeg(heart, thorax, cand);
      if (short > MAX_FOCUS_FORESHORTENING_DEG) continue;
      const ctrl = steerSectorInPlane(cand, fan.steerDeg);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
      // Nearer than this the plane grazes the sinuses, and a solid ring fills the crux between the atria.
      if (Math.abs(dot(sub(av, beam.origin), beam.normal)) < 1.5 * avReach) continue;
      const axis = sub(rv, beam.origin);
      const theta = Math.atan2(dot(axis, beam.lateral), dot(axis, beam.forward));
      let score = -0.35 * short - 2 * Math.abs(dv + 0.38);
      // Require an intercostal path to the RV, including its lateral half.
      for (const offset of [0, -0.12, -0.24, 0.12]) {
        const sn = Math.sin(theta + offset), cs = Math.cos(theta + offset);
        const { origin: o, lateral: l, forward: d } = beam;
        for (let r = 0.25; r < 5; r += 0.14) {
          const x = o.x + r * (sn * l.x + cs * d.x);
          const y = o.y + r * (sn * l.y + cs * d.y);
          const z = o.z + r * (sn * l.z + cs * d.z);
          if (isInRib(thorax, x, y, z) || isAnteriorLung(thorax, x, y, z)) {
            score -= offset === 0 ? 20 : 4;
            break;
          }
        }
      }
      for (const hp of phases) {
        const section: HeartSectionClassifier = (x, y, z, q) => classifyHeart(heart, hp, x, y, z, q);
        const labels = scan(ctrl, section);
        if (labels.includes(Structure.AorticValve)) { score = -Infinity; break; }
        score -= 12 * rootInSlice(ctrl, section, labels);
        // A ray that runs along the free wall or through thick intercostal muscle leaves the cavity in shadow.
        score -= 20 * Math.max(0, excessLossNp(heart, thorax, beam, rv, section) - 0.5);
        // Prefer a blood path over a grazing passage through the septum.
        const ray = Math.floor(spec.lines * (0.5 + theta / spec.sectorRad));
        const reach = Math.hypot(dot(axis, beam.lateral), dot(axis, beam.forward)) / dr;
        for (let l = ray - 1; l <= ray + 1; l++) {
          for (let j = 0; j < reach; j++) {
            const s = labels[l * spec.samples + j]!;
            if (s === Structure.RvCavity) score += 0.55 * dr;
            else if (s >= Structure.LvWallSeptal && s <= Structure.RvWall) score -= 0.70 * dr;
          }
        }
        let area = 0, moment = 0, wall = 0, edge = 0, tv = 0;
        for (let i = 0; i < labels.length; i++) {
          const s = labels[i]!;
          if (!s) continue;
          const line = Math.floor(i / spec.samples);
          const w = (i % spec.samples + 0.5) * dr * dr * da;
          if (s === Structure.RvCavity) { area += w; moment += w * (line + 0.5); }
          if (s === Structure.RvWall) wall += w;
          if (s === Structure.TricuspidValve) tv += w;
          if (s === Structure.AorticRoot || s === Structure.AscendingAorta) score -= 12 * w;
          if ((line < 2 || line >= spec.lines - 2) && s <= Structure.RvWall) edge += dr;
        }
        score += area + 0.5 * Math.min(6, wall) + Math.min(1, tv * 4) - 2 * edge
          - 18 * Math.abs(moment / Math.max(0.01, area * spec.lines) - 0.38);
      }
      if (score > top) { top = score; best = cand; }
    }
    if (best) {
      rvSurveyCache.set(heart, { thorax, key, control: best });
      return best;
    }
  }
  return focusRightVentricle(base, heart, thorax, heart, () => {
    const section = (phase: number): HeartSectionClassifier => {
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      return (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q);
    };
    return [section(0), section(tables.timings.ejectionEndS / tables.rrS)];
  });
}

/** Choose a long diastolic section whose tricuspid hinges and apex remain in view
 * in systole. Compare neighbouring slices in the same physical fan. */
export function focusRightVentricle(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, anatomy: object,
  phases: () => readonly [HeartSectionClassifier, HeartSectionClassifier],
): ProbeControl {
  const saved = rvCache.get(anatomy);
  if (saved?.thorax === thorax) return saved.control;
  const [ed, es] = phases();
  const { spec, scan } = heartSectionSampler(heart, thorax, 'apical', undefined, true);
  const analytic = anatomy === heart;
  const section = (control: ProbeControl) => {
    // scan reuses its buffer. Preserve diastole while measuring systole.
    const edLabels = scan(control, ed).slice();
    let avHits = 0;
    if (analytic) {
      for (let i = 0; i < edLabels.length; i++) {
        if (edLabels[i] === Structure.AorticValve) avHits++;
      }
    }
    const full = extractChamberContour(edLabels, spec, 'rv');
    if (!full || full.cutByDepth) return null;
    const systolicLabels = scan(control, es);
    if (analytic) {
      for (let i = 0; i < systolicLabels.length; i++) {
        if (systolicLabels[i] === Structure.AorticValve) avHits++;
      }
    }
    const empty = extractChamberContour(systolicLabels, spec, 'rv');
    if (!empty || empty.cutByDepth) return null;
    let blockedLeft = 0;
    let rvWallEs = 0, rvWallEd = 0;
    if (analytic) {
      const dr = spec.depthCm / spec.samples;
      const da = spec.sectorRad / spec.lines;
      const leftLines = Math.floor(spec.lines * 0.65);
      for (let l = 0; l < leftLines; l++) {
        let hit = false;
        for (let j = 0; j < spec.samples; j++) {
          const s1 = edLabels[l * spec.samples + j]!;
          const s2 = systolicLabels[l * spec.samples + j]!;
          if (s1 || s2) hit = true;
          if (s1 === Structure.RvWall) rvWallEd += ((j + 0.5) * dr * dr * da);
          if (s2 === Structure.RvWall) rvWallEs += ((j + 0.5) * dr * dr * da);
        }
        if (!hit) blockedLeft++;
      }
    }
    return {
      ed: full.longAxisCm * Math.sqrt(full.areaCm2),
      es: empty.longAxisCm * Math.sqrt(empty.areaCm2),
      edArea: full.areaCm2, esArea: empty.areaCm2,
      septum: analytic ? septalSupport(systolicLabels, spec, empty.contourCm) : 1,
      avHits,
      blockedLeft,
      freeWall: Math.min(rvWallEd, rvWallEs),
    };
  };
  let best: ProbeControl | null = null;
  let bestScore = -Infinity;
  let fallback: ProbeControl | null = null;
  let fallbackForeshortening = Infinity;
  let fallbackScore = -Infinity;
  // Keep the physical apical RV-focused footprint (preserving TAPSE/TDI/TR and moderator-band alignment)
  // while penalizing lung-shadowed RV free wall rays inside the in-place tilt/turn search.
  // A restricted mitral opening or systolic anterior motion brings the
  // competing inflow/outflow interfaces close to the septal side of the
  // beam. Search the wider RV turn in those hearts as in a dilated RV.
  const { mitral, rv } = heart.anatomy;
  const wideTurn = rv.basalDiameterCm >= 4.5 || mitral.samSeverity > 0 || mitral.maxOpeningDeg < 45;
  const turns = analytic && !wideTurn ? [0, -2, 2] : [0, -6, 6];
  // The intermediate anterior cut improves RV coverage except when the
  // bulging basal septum obscures the systolic cavity in obstructive SAM,
  // or on markedly dilated PH RVs where the canonical -6° turn preserves
  // optimal TR CW & lateral tricuspid TDI alignment (`r130`/`r133`).
  const refine =
    analytic && heart.anatomy.mitral.samSeverity === 0 && heart.anatomy.rv.basalDiameterCm < 4.5;
  for (const turn of turns) {
    const plane = (tilt: number) => nudgedControl(base, tilt, turn);
    const centres = analytic ? (refine ? [-4, 0, 2, 4] : [-4, 0, 4]) : [-8, -4, 0, 4, 8];
    const tilts = new Set(centres.flatMap(tilt => [tilt - 4, tilt, tilt + 4]));
    const sections = new Map(Array.from(tilts, tilt => [tilt, section(plane(tilt))]));
    for (const tilt of centres) {
      const centre = sections.get(tilt), left = sections.get(tilt - 4), right = sections.get(tilt + 4);
      if (!centre) continue;
      let score = centre.ed + 0.5 * Math.min(left?.ed ?? 0, right?.ed ?? 0);
      if (analytic) {
        if (!left || !right) continue;
        // ASE RV-focused A4C stays in the four-chamber inflow plane with a ±4° tilt margin clear of the aortic valve (A5C).
        if (left.avHits > 0 || centre.avHits > 0 || right.avHits > 0) continue;
        // Measure both phases on the plane we will actually acquire. Use
        // the adjacent sections to penalise lost coverage once. Also taking
        // the smallest extent favoured short, uniformly tangential cuts when
        // a papillary muscle entered one neighbouring section.
        const edCoverage = Math.min(left.edArea, centre.edArea, right.edArea)
          / Math.max(left.edArea, centre.edArea, right.edArea);
        const esCoverage = Math.min(left.esArea, centre.esArea, right.esArea)
          / Math.max(left.esArea, centre.esArea, right.esArea);
        score = Math.sqrt(centre.ed * centre.es * edCoverage * esCoverage);
        // A tangential plane through solid myocardium can look full on the RV
        // side even when the neighbouring LV blood pool has left the slice.
        const support = Math.min(left.septum, centre.septum, right.septum);
        score *= 0.45 + 0.55 * Math.min(1, support / 0.6);
        score += 0.45 * centre.edArea + 0.2 * centre.esArea;
      }
      const candidate = plane(tilt);
      const foreshortening = apicalForeshorteningDeg(heart, thorax, candidate);
      // Among similarly full sections prefer the more elongated apical cut and discourage extreme
      // out-of-plane tilts (> 7.5°) or lung-shadowed RV free wall rays.
      const excessTilt = Math.max(0, Math.abs(tilt) - 7.5);
      const shadowPenalty = analytic
        ? 0.28 * centre.blockedLeft - 0.35 * Math.min(6, centre.freeWall)
        : 0;
      score -= 0.03 * (Math.abs(tilt) + 1.2 * Math.abs(turn) + (analytic ? foreshortening : 0)) + 0.25 * excessTilt + shadowPenalty;
      if (foreshortening > MAX_FOCUS_FORESHORTENING_DEG) {
        if (
          foreshortening < fallbackForeshortening - 1e-6 ||
          (Math.abs(foreshortening - fallbackForeshortening) <= 1e-6 && score > fallbackScore)
        ) {
          fallback = candidate;
          fallbackForeshortening = foreshortening;
          fallbackScore = score;
        }
        continue;
      }
      if (score > bestScore) { best = candidate; bestScore = score; }
    }
  }
  const chosen = best ?? fallback ?? base;
  rvCache.set(anatomy, { thorax, control: chosen });
  return chosen;
}
