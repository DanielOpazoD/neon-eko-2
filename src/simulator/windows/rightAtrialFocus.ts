import { add, dot, radToDeg, scale, sub, v3, type Vec3 } from '@/core/vec3';
import {
  classifyHeart,
  computeHeartPose,
  heartDirToTorso,
  heartToTorso,
  torsoToHeart,
  type HeartModel,
} from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { skirtOffset, skirtWarpScale } from '@/simulator/anatomy/valveSkirt';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleState';
import {
  clampToIntercostal,
  classifyThorax,
  isAnteriorLung,
  isInRib,
  type DiaphragmMap,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, type TissueSample } from '@/simulator/anatomy/tissue';

/** Heart-frame point classifier used by view-focusing plane searches. */
export type HeartSectionClassifier = (x: number, y: number, z: number, sample: TissueSample) => boolean;
import { extractChamberContour } from '@/simulator/measurements/autoVolume';
import { extractRaContour } from '@/simulator/measurements/autoLaVolume';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import {
  beamFrameFromPose,
  controlAimingAt,
  nudgedControl,
  poseFromControl,
  steerSectorInPlane,
  type ProbeControl,
} from '@/simulator/probe/pose';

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
) {
  const q = makeSample();
  const liverWindow = diaphragm ? { ...thorax, diaphragmMap: diaphragm } : thorax;
  const spec = {
    lines: 80,
    samples: 160,
    depthCm: 22,
    sectorRad: (80 * Math.PI) / 180,
  };
  const labels = new Uint8Array(spec.lines * spec.samples);
  const local = (v: Vec3) =>
    [dot(v, heart.frame.ex), dot(v, heart.frame.ey), dot(v, heart.frame.ez)] as const;
  const scan = (c: ProbeControl, classify: HeartSectionClassifier) => {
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
  };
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

const a5cCache = new WeakMap<object, { thorax: ThoraxModel; control: ProbeControl }>();
const sub4cCache = new WeakMap<object, { thorax: ThoraxModel; control: ProbeControl }>();

/**
 * Tight micro-refinement of the canonical analytic subcostal four-chamber plane (≤ 4°).
 * Preserves the 0° canonical four-chamber plane on dilated hearts (preventing 16–24° off-plane
 * swings into shadow) while allowing a bounded 2–4° nudge only when it strictly improves
 * four-chamber + AV-valve + IAS + apex coverage without adding lung shadowing or aortic intrusion.
 */
export function focusAnalyticSubcostalFourChamber(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
): ProbeControl {
  const saved = sub4cCache.get(heart);
  if (saved?.thorax === thorax) return saved.control;
  const section = (phase: number): HeartSectionClassifier => {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    return (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q);
  };
  const ed = section(0);
  const es = section(tables.timings.ejectionEndS / tables.rrS);
  const { spec, scan } = heartSectionSampler(heart, thorax, 'subcostal');
  const dr = spec.depthCm / spec.samples;
  const da = spec.sectorRad / spec.lines;
  const evalPlane = (ctrl: ProbeControl) => {
    const scoreOne = (sec: HeartSectionClassifier) => {
      const labels = scan(ctrl, sec);
      const areas = new Float64Array(64);
      let blockedLines = 0;
      let rightClip = 0;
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
      const ao = areas[Structure.AorticRoot]! + areas[Structure.Lvot]!;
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
        0.16 * rightClip -
        0.35 * blockedLines;
      return { score, ias, ao, blockedLines };
    };
    const rEd = scoreOne(ed);
    const rEs = scoreOne(es);
    return {
      score: Math.min(rEd.score, rEs.score) + 0.25 * Math.max(rEd.score, rEs.score),
      minIas: Math.min(rEd.ias, rEs.ias),
      maxAo: Math.max(rEd.ao, rEs.ao),
      maxBlocked: Math.max(rEd.blockedLines, rEs.blockedLines),
    };
  };
  const baseEval = evalPlane(base);
  let best = base;
  let bestScore = baseEval.score + 0.15;
  for (const rot of [0, -2, 2, -4, 4]) {
    for (const tilt of [0, -1, 1, -2, 2, -3, 3, -4, 4]) {
      if (!rot && !tilt) continue;
      const cand = nudgedControl(base, tilt, rot);
      const ev = evalPlane(cand);
      if (ev.minIas < Math.min(0.25, baseEval.minIas * 0.9)) continue;
      if (ev.maxAo > Math.min(baseEval.maxAo, 0.05) + 0.08) continue;
      if (ev.maxBlocked > baseEval.maxBlocked + 1) continue;
      const penalized = ev.score - (0.12 * Math.abs(tilt) + 0.25 * Math.abs(rot));
      if (penalized > bestScore) {
        best = cand;
        bestScore = penalized;
      }
    }
  }
  sub4cCache.set(heart, { thorax, control: best });
  return best;
}

/**
 * Analytic 2D apical five-chamber (A5C) plane optimizer.
 * Searches a bounded neighbourhood around `canonicalControl('a5c')` across peak systole and early
 * filling to capture a continuous tubular LVOT → aortic valve → proximal ascending aorta together
 * with a connected left atrium, mitral apparatus, right atrium, and tricuspid valve. Leaves CW,
 * PW, Color, and canonical A5C Doppler axes untouched.
 */
export function focusAnalyticApicalFiveChamber(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
): ProbeControl {
  const saved = a5cCache.get(heart);
  if (saved?.thorax === thorax) return saved.control;
  const t = tables.timings;
  const msPhase = (t.ejectionStartS + 0.5 * (t.ejectionEndS - t.ejectionStartS)) / tables.rrS;
  const epPhase = Math.min(0.92, (t.mitralOpenS + 0.085) / tables.rrS);
  const section = (phase: number): HeartSectionClassifier => {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    return (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q);
  };
  const secMs = section(msPhase);
  const secEp = section(epPhase);
  const { spec, scan } = heartSectionSampler(heart, thorax, 'apical', undefined, true);
  const dr = spec.depthCm / spec.samples;
  const da = spec.sectorRad / spec.lines;
  const areas = new Float64Array(64);
  const areaOf = (labels: Uint8Array) => {
    areas.fill(0);
    let maxAscR = 0;
    let directLines = 0;
    for (let l = 0; l < spec.lines; l++) {
      let sawLv = false;
      let linked = false;
      for (let j = 0; j < spec.samples; j++) {
        const s = labels[l * spec.samples + j]!;
        const r = (j + 0.5) * dr;
        areas[s]! += r * dr * da;
        if (s === Structure.AscendingAorta && r > maxAscR) maxAscR = r;
        if (!linked) {
          if (s === Structure.LvCavity) sawLv = true;
          else if (sawLv && s === Structure.LaCavity) { directLines++; linked = true; }
          else if (sawLv && s !== Structure.MitralAnterior && s !== Structure.MitralPosterior && s !== Structure.Chordae) sawLv = false;
        }
      }
    }
    return {
      lvot: areas[Structure.Lvot]!,
      root: areas[Structure.AorticRoot]!,
      asc: areas[Structure.AscendingAorta]!,
      maxAscR,
      av: areas[Structure.AorticValve]!,
      la: areas[Structure.LaCavity]!,
      ra: areas[Structure.RaCavity]!,
      rv: areas[Structure.RvCavity]!,
      mv: areas[Structure.MitralAnterior]! + areas[Structure.MitralPosterior]!,
      tv: areas[Structure.TricuspidValve]!,
      directLines,
    };
  };
  const nearBlocked = (ctrl: ProbeControl) => {
    const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    let blocked = 0;
    const rays = 17;
    for (let i = 0; i < rays; i++) {
      const a = (i / (rays - 1) - 0.5) * ((80 * Math.PI) / 180);
      const ca = Math.cos(a), sa = Math.sin(a);
      const dx = beam.forward.x * ca + beam.lateral.x * sa;
      const dy = beam.forward.y * ca + beam.lateral.y * sa;
      const dz = beam.forward.z * ca + beam.lateral.z * sa;
      for (let r = 0.2; r < 4.0; r += 0.2) {
        const px = beam.origin.x + dx * r;
        const py = beam.origin.y + dy * r;
        const pz = beam.origin.z + dz * r;
        if (isInRib(thorax, px, py, pz) || isAnteriorLung(thorax, px, py, pz)) {
          blocked++;
          break;
        }
      }
    }
    return blocked / rays;
  };
  const a = heart.anatomy;
  const targetDepth =
    a.lv.eddCm >= 6.0 && a.la.volumeMl >= 80
      ? 18
      : a.pericardium.effusionCm >= 1.0
        ? 17
        : a.la.volumeMl >= 80
          ? 16
          : 15;
  const maxRot = 12;
  let best = steerSectorInPlane(nudgedControl(base, -2.4, 6.0), -2.0);
  let bestScore = -Infinity;
  for (const dt of [-4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6, 0.2]) {
    for (const drDeg of [-4, -2, 0, 2, 4, 6, 8, 10, 12]) {
      if (drDeg > maxRot) continue;
      const cand = nudgedControl(base, dt, drDeg);
      const fsh = apicalForeshorteningDeg(heart, thorax, cand);
      if (fsh > MAX_FOCUS_FORESHORTENING_DEG) continue;
      const m = areaOf(scan(cand, secMs));
      const e = areaOf(scan(cand, secEp));
      const la = Math.min(m.la, e.la);
      const ra = Math.min(m.ra, e.ra);
      const asc = Math.min(m.asc, e.asc);
      const minMaxAscR = Math.min(m.maxAscR, e.maxAscR);
      const openExit = Math.min(1.0, Math.max(0, (minMaxAscR - (targetDepth - 1.0)) / 1.0));
      const nf = nearBlocked(cand);
      const score =
        5.0 * Math.min(2.6, m.lvot) +
        4.0 * Math.min(6.4, m.root) +
        8.2 * Math.min(5.6, m.asc) +
        4.8 * Math.min(4.4, asc) +
        8.5 * openExit +
        8.5 * Math.min(0.55, m.av) +
        5.4 * Math.min(11.5, la) +
        3.5 * Math.min(10.0, ra) +
        0.7 * Math.min(13, m.rv) +
        7.0 * Math.min(1.0, e.mv) +
        7.5 * Math.min(4, e.directLines) +
        2.2 * Math.min(0.65, e.tv) -
        58 * (e.directLines === 0 ? 1 : 0) -
        14 * Math.max(0, 2 - e.directLines) -
        110 * Math.max(0, 1.8 - m.asc) -
        36 * Math.max(0, 3.6 - m.root) -
        44 * Math.max(0, 0.20 - m.av) -
        54 * Math.max(0, 4.2 - la) -
        30 * Math.max(0, 3.5 - ra) -
        18 * Math.max(0, 0.25 - e.mv) -
        30 * nf -
        0.65 * fsh -
        0.55 * Math.abs(drDeg - 6.0) -
        0.35 * Math.abs(dt + 2.4);
      if (score > bestScore) {
        bestScore = score;
        best = steerSectorInPlane(cand, -2.0);
      }
    }
  }
  a5cCache.set(heart, { thorax, control: best });
  return best;
}

export function focusAnalyticRightVentricle(
  base: ProbeControl, heart: HeartModel, thorax: ThoraxModel, tables: BeatTables,
): ProbeControl {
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
    const edLabels = scan(control, ed);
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
    let rvWallEs = 0;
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
      rvWallEs,
    };
  };
  let best: ProbeControl | null = null;
  let bestScore = -Infinity;
  let fallback: ProbeControl | null = null;
  let fallbackForeshortening = Infinity;
  let fallbackScore = -Infinity;
  // Keep the physical apical RV-focused footprint (preserving TAPSE/TDI/TR and moderator-band alignment)
  // while penalizing lung-shadowed RV free wall rays inside the in-place tilt/turn search.
  const baseCandidates: { ctrl: ProbeControl; shiftPenalty: number }[] = [{ ctrl: base, shiftPenalty: 0 }];
  const turns = analytic && heart.anatomy.rv.basalDiameterCm < 4.5 ? [0, -2, 2] : [0, -6, 6];
  for (const { ctrl: startCtrl, shiftPenalty } of baseCandidates) {
  for (const turn of turns) {
    const plane = (tilt: number) => nudgedControl(startCtrl, tilt, turn);
    const tilts = analytic ? [-8, -4, 0, 4, 8] : [-12, -8, -4, 0, 4, 8, 12];
    const sections = tilts.map(tilt => section(plane(tilt)));
    for (let i = 1; i < tilts.length - 1; i++) {
      const centre = sections[i], left = sections[i-1], right = sections[i+1];
      if (!centre) continue;
      const tilt = tilts[i]!;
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
      }
      const candidate = plane(tilt);
      const foreshortening = apicalForeshorteningDeg(heart, thorax, candidate);
      // Among similarly full sections prefer the more elongated apical cut and discourage extreme
      // out-of-plane tilts (> 7.5°) or lung-shadowed RV free wall rays.
      const excessTilt = Math.max(0, Math.abs(tilt) - 7.5);
      const shadowPenalty = analytic
        ? 0.28 * centre.blockedLeft - 0.35 * Math.min(6, centre.rvWallEs)
        : 0;
      score -= 0.03 * (Math.abs(tilt) + 1.2 * Math.abs(turn) + (analytic ? foreshortening : 0)) + 0.25 * excessTilt + shiftPenalty + shadowPenalty;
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
  }
  const chosen = best ?? fallback ?? base;
  rvCache.set(anatomy, { thorax, control: chosen });
  return chosen;
}
