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
  classifyThorax,
  isAnteriorLung,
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
export function heartSectionSampler(heart: HeartModel, thorax: ThoraxModel, window: 'apical' | 'subcostal', diaphragm?: DiaphragmMap) {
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
        if (window === 'subcostal') {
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
    for (let i = 0; i < labels.length; i++) {
      areas[labels[i]!]! += ((i % spec.samples) + 0.5) * dr * dr * da;
    }
    return {
      ra: areas[Structure.RaCavity]!,
      la: areas[Structure.LaCavity]!,
      rv: areas[Structure.RvCavity]!,
      lv: areas[Structure.LvCavity]!,
      mitral: areas[Structure.MitralAnterior]! + areas[Structure.MitralPosterior]!,
      tricuspid: areas[Structure.TricuspidValve]!,
    };
  };
  const fourChamberScore = (labels: Uint8Array) => {
    const { ra, la, rv, lv, mitral, tricuspid } = measure(labels);
    // Keep both AV junctions in the transhepatic cut when the right atrium dominates the section.
    const chambers = Math.min(1, ra / 6, la / 5, rv / 7, lv / 8);
    const junctions = Math.min(1, mitral / 0.25) + Math.min(1, tricuspid / 0.25);
    return chambers * (Math.min(16, ra) + 0.45 * Math.min(16, la, rv, lv) + 3 * junctions);
  };
  const previousScore = (c: ProbeControl) => {
    const labels = scan(c, classify);
    if (window === 'apical') return extractRaContour(labels, spec)?.areaCm2 ?? 0;
    const { ra, la, rv, lv } = measure(labels);
    return Math.min(1, la / 5, rv / 7, lv / 8) * (ra + 0.35 * Math.min(16, la, rv, lv));
  };
  const rotations = window === 'apical' ? [0, -4, 4, -8, 8] : [0, -9, 9, -18, 18, -27, 27];
  const tilts =
    window === 'apical' ? [0, -2, 2, -4, 4] : [0, -5, 5, -10, 10, -15, 15, -20, 20];
  const anglePenalty = window === 'apical' ? 0.06 : 0.012;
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
      // Slide through the liver and re-aim at the same intracardiac target.
      const beam = beamFrameFromPose(poseFromControl(thorax, chosen));
      const target = add(beam.origin, scale(beam.forward, 10));
      for (const du of [-2, 0, 2]) {
        for (const dv of [0, -1.5]) {
          if (!du && !dv) continue;
          const c = controlAimingAt(
            thorax,
            base.u + du,
            base.v + dv,
            target,
            beam.lateral,
            base.pressure,
          );
          for (const angle of [0, -6, 6]) {
            const trial = angle ? nudgedControl(c, angle, 0) : c;
            consider(trial, 0.12 * Math.hypot(du, dv) + 0.012 * Math.abs(angle));
          }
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
  const { spec, scan } = heartSectionSampler(heart, thorax, 'apical');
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
    return {
      ed: full.longAxisCm * Math.sqrt(full.areaCm2),
      es: empty.longAxisCm * Math.sqrt(empty.areaCm2),
      edArea: full.areaCm2, esArea: empty.areaCm2,
      septum: analytic ? septalSupport(systolicLabels, spec, empty.contourCm) : 1,
      avHits,
    };
  };
  let best: ProbeControl | null = null;
  let bestScore = -Infinity;
  let fallback: ProbeControl | null = null;
  let fallbackForeshortening = Infinity;
  let fallbackScore = -Infinity;
  const turns = [0, -6, 6];
  for (const turn of turns) {
    const plane = (tilt: number) => nudgedControl(base, tilt, turn);
    const tilts = [-12, -8, -4, 0, 4, 8, 12];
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
      // out-of-plane tilts (> 7.5°) that push dilated-LA (MS) or thick-septum (HOCM) hearts off RV axis.
      const excessTilt = Math.max(0, Math.abs(tilt) - 7.5);
      score -= 0.035 * (Math.abs(tilt) + Math.abs(turn) + (analytic ? foreshortening : 0)) + 0.25 * excessTilt;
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
  let chosen = best ?? fallback ?? base;
  if (analytic) {
    // Center the RV cavity & free wall cleanly inside the sector (0° plane error) so dilated PH/HFrEF
    // and displaced MS/HOCM right ventricles never clip their free wall against the left sector border.
    const edLabels = scan(chosen, ed);
    let minLine = spec.lines, maxLine = -1;
    for (let l = 0; l < spec.lines; l++) {
      for (let j = 0; j < spec.samples; j++) {
        const s = edLabels[l * spec.samples + j];
        if (s === Structure.RvCavity || s === Structure.RvWall) {
          if (l < minLine) minLine = l;
          if (l > maxLine) maxLine = l;
          break;
        }
      }
    }
    if (maxLine >= minLine && minLine <= 5) {
      const rvMidLine = 0.5 * (minLine + maxLine);
      // Center clipped/edge-hugging RV free walls cleanly inside the left-center (~36% across sector)
      // while leaving already-unclipped hearts untouched so RV TDI / TR CW angles stay aligned.
      const desiredLine = 0.36 * (spec.lines - 1);
      const steerDeg = Math.max(-7.0, Math.min(2.5, ((rvMidLine - desiredLine) / spec.lines) * radToDeg(spec.sectorRad)));
      if (Math.abs(steerDeg) > 0.5) chosen = steerSectorInPlane(chosen, steerDeg);
    }
  }
  rvCache.set(anatomy, { thorax, control: chosen });
  return chosen;
}
