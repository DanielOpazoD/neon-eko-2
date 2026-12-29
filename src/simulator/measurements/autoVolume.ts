import { contourContrast, type ContourContrast } from './contourContrast';
import { connectRvApex } from './rvContour';
import {
  acousticShadowFailure,
  cavityShadowFraction,
  checkDisplayFraming,
  checkSectorFraming,
  MAX_CAVITY_SHADOW_FRACTION,
  type FramingReason,
} from './chamberFraming';
import { endocardialBoundary } from './endocardialBoundary';
import { chamberCineRun, sameCineProbePosition } from './acquisitionPose';
import { fractionalAreaChange, rvVolumeFromAreaMl } from '@/clinical/formulas';
import { Structure } from '@/simulator/anatomy/tissue';
import { maximalBasalChord } from '@/simulator/anatomy/rvDimensions';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import type { FrameAcquisition, PhaseMarks } from '@/simulator/core/protocol';
import { isStripModality } from '@/simulator/renderer/modality';
import {
  computeSectorMapping,
  pixelToPolar,
  type SectorMapping,
} from '@/simulator/renderer/scanConvert';
import type { AcquisitionSettings, PolarFrameSpec } from '@/simulator/renderer/types';
import { cutBySectorDepth, discProfileFromContour, volumeFromProfileMl } from './simpson';
import { OBLIQUE_A2C, showsAorticOutflow } from './simpsonPlane';
import { inPhaseWindow } from './phaseWindow';

export type ChamberId = 'lv' | 'rv';
export type ChamberView = 'a4c' | 'a2c' | 'rv-focused';

/** Endocardial blood + intracavitary structures included inside the traced border (ASE 2015 / 2025). */
const LV_CAVITY_SET = new Set<number>([
  Structure.LvCavity,
  Structure.PapillaryMuscle,
  Structure.Chordae,
]);
const LV_BASE_SET = new Set<number>([
  Structure.MitralAnnulus,
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.LaCavity,
  Structure.AortomitralCurtain,
]);

const RV_CAVITY_SET = new Set<number>([
  Structure.RvCavity,
  Structure.RvPapillary,
  Structure.ModeratorBand,
]);
const RV_BASE_SET = new Set<number>([
  Structure.TricuspidAnnulus,
  Structure.TricuspidValve,
  Structure.RaCavity,
]);

const MIN_CAVITY_AREA_CM2 = 3.0;
const MIN_BASE_SPAN_CM = 1.2;
const MIN_LONG_AXIS_CM = 3.0;
/** Apical orientation guards (base deeper than apex, horizontal annular plane) so PLAX/PSAX are rejected from 2D geometry alone. */
const MIN_APICAL_ALIGNMENT = 0.78;
const MIN_BASE_HORIZONTAL = 0.72;
const MAX_PHASE_DIST = 0.09;

interface RvCaliperCm {
  a: { x: number; y: number };
  b: { x: number; y: number };
  valueCm: number;
}

export interface ExtractedChamberContour {
  chamber: ChamberId;
  areaCm2: number;
  volumeMl: number;
  longAxisCm: number;
  baseSpanCm: number;
  /** Ordered open endocardial contour in un-inverted sector cm: hinge1 -> left wall -> apex -> right wall -> hinge2. */
  contourCm: { x: number; y: number }[];
  cutByDepth: boolean;
  /** Fraction of the non-base cavity perimeter directly bordering lung or rib/sternum shadow (0..1). */
  shadowFraction: number;
  /** RV transverse measurements parallel to the tricuspid plane, and the annulus-to-apex length. */
  rvBasalCm?: RvCaliperCm;
  rvMidCm?: RvCaliperCm;
  rvLongCm?: RvCaliperCm;
}

/**
 * What a frame lacked for an apical trace: the first guard of `traceChamberContour` that stopped it, in the order
 * the guards are evaluated. A name only reports the guard. Its threshold stays where it was.
 */
export type ChamberContourGap =
  /** No usable polar map, or fewer than 24 connected cavity cells. */
  | 'no-cavity'
  /** The largest connected cavity section is under `MIN_CAVITY_AREA_CM2`. */
  | 'small-section'
  /** Fewer than two cavity cells touch the annulus, the leaflets or the atrium. */
  | 'base-contact'
  /** The two hinges lie closer than `MIN_BASE_SPAN_CM`. */
  | 'base-span'
  /** Under `MIN_LONG_AXIS_CM` from the annular midpoint to the farthest cavity point. */
  | 'long-axis'
  /** The apex lies within three scan lines of a lateral sector border. */
  | 'apex-at-border'
  /** The apex does not lie towards the transducer from the annular plane (`MIN_APICAL_ALIGNMENT`). */
  | 'apical-axis'
  /** The annular plane is not horizontal on the image (`MIN_BASE_HORIZONTAL`). */
  | 'base-tilt'
  /** The wall interface cannot be followed from hinge to hinge through the apex, or encloses no volume. */
  | 'outline'
  /** The traced cavity is under 0.8 cm wide or wider than long. */
  | 'proportions'
  /** Lung air or rib/sternum shadow borders a substantial fraction of the non-base cavity perimeter. */
  | 'acoustic-shadow';

/** One pass over a frame: its contour, or the guard that stopped it. */
export type ChamberContourTrace =
  | { ok: true; contour: ExtractedChamberContour }
  | { ok: false; gap: ChamberContourGap };

/** The guard that stopped each frame of the selected pair. A phase that was traced is absent. */
export interface ChamberTraceGaps {
  ed?: ChamberContourGap;
  es?: ChamberContourGap;
}

export interface AutoRvBasalCaliper {
  valueCm: number;
  aPx: { x: number; y: number };
  bPx: { x: number; y: number };
  segmentStructures: number[];
  segmentEndsOutside: [number, number];
}

export type AutoChamberFailureReason =
  | 'no-frame'
  | 'wrong-modality'
  | 'incomplete-cycle'
  | 'chamber-not-visible'
  | 'invalid-contour'
  | typeof OBLIQUE_A2C.reason
  | FramingReason;

export interface AutoChamberVolumeFailure {
  ok: false;
  chamber: ChamberId;
  reason: AutoChamberFailureReason;
  message: string;
  /** With `chamber-not-visible`: what the end-diastolic and end-systolic frames of the pair lacked. */
  missing?: ChamberTraceGaps;
}

export interface AutoChamberFrameSnapshot {
  offset: number;
  frameId: number;
  phase: number;
  timeS: number;
  beatIndex: number;
  volumeMl: number;
  areaCm2: number;
  longAxisCm: number;
  cutByDepth: boolean;
  /** Display-pixel endocardial contour for `sector`. */
  contourPx: { x: number; y: number }[];
  sector: SectorMapping;
  viewId: string | null;
  viewScore: number | null;
  gainScore: number | null;
  borderContrast?: ContourContrast | null;
  acquisition: FrameAcquisition;
  /** Structure ids sampled inside `contourPx` on this frame for technique evaluation. */
  interiorStructures: number[];
}

export interface AutoChamberVolumeSuccess {
  ok: true;
  chamber: ChamberId;
  edvMl: number;
  esvMl: number;
  svMl: number;
  efPct: number;
  edAreaCm2: number;
  esAreaCm2: number;
  facPct: number;
  rrS: number;
  ed: AutoChamberFrameSnapshot;
  es: AutoChamberFrameSnapshot;
  /** RVD1, RVD2 and RVD3 on the same end-diastolic frame. */
  rvBasal?: AutoRvBasalCaliper;
  rvMid?: AutoRvBasalCaliper;
  rvLong?: AutoRvBasalCaliper;
}

export type AutoChamberVolumeResult = AutoChamberVolumeSuccess | AutoChamberVolumeFailure;

/** Shoelace polygon area in cm² from display-pixel vertices and `pxPerCm`. */
export function polygonAreaCm2(
  points: readonly { x: number; y: number }[],
  pxPerCm: number,
): number {
  if (points.length < 3 || !(pxPerCm > 0)) return 0;
  let twice = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const a = points[j]!;
    const b = points[i]!;
    twice += a.x * b.y - b.x * a.y;
  }
  return Math.abs(twice) * 0.5 / (pxPerCm * pxPerCm);
}

/** Map an un-inverted sector-cm contour point to display pixels using `SectorMapping`. */
export function sectorCmToPixel(
  m: SectorMapping,
  p: { x: number; y: number },
): { x: number; y: number } {
  return {
    x: m.apexX + p.x * m.pxPerCm * (m.invertLR ? -1 : 1),
    y: m.apexY + p.y * m.pxPerCm,
  };
}

/** Extract the largest 4-connected cavity component on a polar slice and trace its endocardial border. */
export function extractChamberContour(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  chamber: ChamberId,
): ExtractedChamberContour | null {
  const trace = traceChamberContour(structure, spec, chamber);
  return trace.ok ? trace.contour : null;
}

function stoppedAt(gap: ChamberContourGap): ChamberContourTrace {
  return { ok: false, gap };
}

/**
 * The single pass behind `extractChamberContour`: the same guards in the same order, each rejection carrying the
 * guard that made it. The measurement reads the reason from this pass and never traces a frame twice.
 */
export function traceChamberContour(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  chamber: ChamberId,
): ChamberContourTrace {
  const { lines, samples, sectorRad, depthCm } = spec;
  const total = lines * samples;
  if (structure.length < total || lines < 8 || samples < 16) return stoppedAt('no-cavity');

  const cavSet = chamber === 'lv' ? LV_CAVITY_SET : RV_CAVITY_SET;
  const baseSet = chamber === 'lv' ? LV_BASE_SET : RV_BASE_SET;

  // Open leaflets are internal reflectors. Following their edge would turn a thin
  // slit into a deep notch in the traced chamber wall.
  const lumen = Uint8Array.from(structure.subarray(0, total), id => Number(cavSet.has(id)));
  // Only include leaflet echoes inside the observed lumen. A leaflet crossing the
  // septal signal must not move the endocardium to the far side of that leaflet.
  for (let s = 0; s < samples; s++) {
    let first = 0, last = lines - 1;
    while (first < lines && !lumen[first * samples + s]) first++;
    while (last > first && !lumen[last * samples + s]) last--;
    for (let l = first + 1; l < last; l++) {
      const i = l * samples + s, id = structure[i];
      if (chamber === 'rv' ? id === Structure.TricuspidValve
        : id === Structure.MitralAnterior || id === Structure.MitralPosterior) lumen[i] = 1;
    }
  }
  if (chamber === 'rv') connectRvApex(lumen, structure, spec);

  // 1. Largest 4-connected component in polar grid to discard isolated noise cells.
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let bestCells: number[] = [];
  for (let idx = 0; idx < total; idx++) {
    if (visited[idx] || !lumen[idx]) continue;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = idx;
    visited[idx] = 1;
    const comp: number[] = [];
    while (qHead < qTail) {
      const cur = queue[qHead++]!;
      comp.push(cur);
      const li = Math.floor(cur / samples);
      const si = cur - li * samples;
      if (li > 0) {
        const n = cur - samples;
        if (!visited[n] && lumen[n]) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
      if (li + 1 < lines) {
        const n = cur + samples;
        if (!visited[n] && lumen[n]) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
      if (si > 0) {
        const n = cur - 1;
        if (!visited[n] && lumen[n]) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
      if (si + 1 < samples) {
        const n = cur + 1;
        if (!visited[n] && lumen[n]) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
    }
    if (comp.length > bestCells.length) bestCells = comp;
  }
  if (bestCells.length < 24) return stoppedAt('no-cavity');

  const dr = depthCm / samples;
  const dth = sectorRad / lines;
  const sinTable = new Float64Array(lines);
  const cosTable = new Float64Array(lines);
  for (let li = 0; li < lines; li++) {
    const th = -0.5 * sectorRad + (li + 0.5) * dth;
    sinTable[li] = Math.sin(th);
    cosTable[li] = Math.cos(th);
  }

  let maskCm2 = 0;
  const pts: { x: number; y: number; li: number; si: number }[] = [];
  const basePts: { x: number; y: number; li: number; si: number }[] = [];
  const baseOffsets: readonly [number, number][] = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
    [-1, 1],
    [1, 1],
    [0, 2],
  ];

  for (let k = 0; k < bestCells.length; k++) {
    const idx = bestCells[k]!;
    const li = Math.floor(idx / samples);
    const si = idx - li * samples;
    const r = (si + 0.5) * dr;
    maskCm2 += r * dr * dth;
    const pt = { x: r * sinTable[li]!, y: r * cosTable[li]!, li, si };
    pts.push(pt);
    for (let o = 0; o < baseOffsets.length; o++) {
      const nl = li + baseOffsets[o]![0];
      const ns = si + baseOffsets[o]![1];
      if (nl >= 0 && nl < lines && ns >= 0 && ns < samples && baseSet.has(structure[nl * samples + ns]!)) {
        basePts.push(pt);
        break;
      }
    }
  }

  // The same rejection as before, named by its first cause: a section this small is reported as such
  // even when it also fails to reach the base.
  if (maskCm2 < MIN_CAVITY_AREA_CM2) return stoppedAt('small-section');
  if (basePts.length < 2) return stoppedAt('base-contact');
  const shadowFraction = cavityShadowFraction(structure, spec, bestCells, baseSet);
  if (shadowFraction >= MAX_CAVITY_SHADOW_FRACTION) return stoppedAt('acoustic-shadow');

  // The open leaflets extend down the cavity. A leaflet tip is not an annular
  // insertion: choose opposite lateral margins at the ventricular wall and atrial junction.
  const atrium = chamber === 'lv' ? Structure.LaCavity : Structure.RaCavity;
  const atrialWall = chamber === 'lv' ? Structure.LaWall : Structure.RaWall;
  const annulus = chamber === 'lv' ? Structure.MitralAnnulus : Structure.TricuspidAnnulus;
  const wallHinges = pts.filter(p => {
    if (structure[p.li * samples + p.si] !== (chamber === 'lv' ? Structure.LvCavity : Structure.RvCavity)) return false;
    let wall = false, junction = false;
    for (let dl = -2; dl <= 2; dl++) for (let ds = -2; ds <= 2; ds++) {
      const l = p.li + dl, s = p.si + ds;
      if (l < 0 || l >= lines || s < 0 || s >= samples) continue;
      const id = structure[l * samples + s]!;
      wall ||= id === Structure.LvWallSeptal || id === Structure.LvWallInferior ||
        id === Structure.LvWallAnterior || id === (chamber === 'lv' ? Structure.LvWallLateral : Structure.RvWall);
      junction ||= id === annulus || id === atrium || id === atrialWall || id === Structure.InteratrialSeptum;
    }
    return wall && junction;
  });
  const extremes = (pool: typeof basePts) => {
    let left = pool[0]!, right = left;
    for (const p of pool) {
      if (p.x < left.x) left = p;
      if (p.x > right.x) right = p;
    }
    return [left, right] as const;
  };
  const fallback = extremes(basePts);
  let [h1, h2] = wallHinges.length ? extremes(wallHinges) : fallback;
  if (h2.x - h1.x < MIN_BASE_SPAN_CM) [h1, h2] = fallback;
  // Where visible, use the ring itself to preserve the basal shoulders on either side.
  const ring = [];
  for (let idx = 0; idx < total; idx++) {
    if (structure[idx] !== annulus) continue;
    const li = Math.floor(idx / samples), si = idx % samples, r = (si + 0.5) * dr;
    ring.push({ x: r * sinTable[li]!, y: r * cosTable[li]!, li, si });
  }
  if (ring.length) {
    const [left, right] = extremes(ring);
    const mid = (h1.x + h2.x) / 2;
    if (right.x - left.x >= MIN_BASE_SPAN_CM) {
      h1 = left; h2 = right;
    } else {
      if (left.x < mid - 0.4 && Math.hypot(left.x - h1.x, left.y - h1.y) < 1.4) h1 = left;
      if (right.x > mid + 0.4 && Math.hypot(right.x - h2.x, right.y - h2.y) < 1.4) h2 = right;
    }
  }
  // A stenotic leaflet can hide one hinge. Preserve all directly visible compact
  // wall below that insertion, even when only the opposite ring is resolved.
  const blood = chamber === 'lv' ? Structure.LvCavity : Structure.RvCavity;
  const midX = (h1.x + h2.x) * 0.5;
  const atWall = (id: number) => id === Structure.LvWallSeptal || id === Structure.LvWallAnterior ||
    id === Structure.LvWallInferior || id === (chamber === 'lv' ? Structure.LvWallLateral : Structure.RvWall);
  for (const p of pts) {
    if (structure[p.li * samples + p.si] !== blood) continue;
    const side = p.x < midX ? -1 : 1;
    const h = side < 0 ? h1 : h2;
    if (p.y <= h.y || Math.abs(p.x - h.x) > 0.75 || p.li + side < 0 || p.li + side >= lines) continue;
    if (atWall(structure[(p.li + side) * samples + p.si]!)) {
      if (side < 0) h1 = p;
      else h2 = p;
    }
  }
  const baseSpanCm = Math.hypot(h2.x - h1.x, h2.y - h1.y);
  if (baseSpanCm < MIN_BASE_SPAN_CM) return stoppedAt('base-span');

  const bx = 0.5 * (h1.x + h2.x);
  const by = 0.5 * (h1.y + h2.y);

  // 3. Locate visible apex as the cavity point farthest from the annular midpoint.
  let apex = pts[0]!;
  let longAxisCm = -1;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i]!;
    const d = Math.hypot(p.x - bx, p.y - by);
    if (d > longAxisCm) {
      longAxisCm = d;
      apex = p;
    }
  }
  if (longAxisCm < MIN_LONG_AXIS_CM) return stoppedAt('long-axis');

  // Apical orientation guards: apex must lie inside the sector (not chopped by a lateral border
  // as in PLAX) and shallower than a horizontally oriented AV annular plane.
  if (apex.li <= 2 || apex.li >= lines - 3) return stoppedAt('apex-at-border');
  if ((by - apex.y) / longAxisCm < MIN_APICAL_ALIGNMENT) return stoppedAt('apical-axis');
  if (Math.abs(h2.x - h1.x) / baseSpanCm < MIN_BASE_HORIZONTAL) return stoppedAt('base-tilt');

  const ax = (apex.x - bx) / longAxisCm;
  const ay = (apex.y - by) / longAxisCm;
  const px = -ay;
  const py = ax;

  // Order hinges so h1 lies on the negative perpendicular side and h2 on the positive side.
  if ((h1.x - bx) * px + (h1.y - by) * py > (h2.x - bx) * px + (h2.y - by) * py) {
    [h1, h2] = [h2, h1];
  }

  // Trace the actual blood–wall interface before dividing it into Simpson discs.
  // In particular, preserve the asymmetric RV free wall on both sides of the basal plane.
  const contourCm = endocardialBoundary(bestCells, lines, samples, dth, dr, [h1, h2], apex);
  const prof = discProfileFromContour(contourCm, 1);
  if (!prof) return stoppedAt('outline');
  const maxWidthCm = Math.max(...prof.diametersCm);
  if (maxWidthCm < 0.8 || prof.longAxisCm / maxWidthCm < 0.85) return stoppedAt('proportions');
  const areaCm2 = polygonAreaCm2(contourCm, 1);

  const volumeMl = chamber === 'lv' ? volumeFromProfileMl(prof) : rvVolumeFromAreaMl(areaCm2);
  if (!(volumeMl > 0) || !Number.isFinite(volumeMl)) return stoppedAt('outline');

  // Limit transverse measurements to chords between two visible compact walls.
  let rvBasalCm: RvCaliperCm | undefined, rvMidCm: RvCaliperCm | undefined, rvLongCm: RvCaliperCm | undefined;
  if (chamber === 'rv') {
    const sampleSt = (x: number, y: number): number => {
      const r = Math.hypot(x, y);
      if (r <= 0 || r >= depthCm) return 0;
      const th = Math.atan2(x, y);
      const half = sectorRad / 2;
      if (th < -half || th > half) return 0;
      const li = Math.min(lines - 1, Math.max(0, Math.floor(((th + half) / sectorRad) * lines)));
      const si = Math.min(samples - 1, Math.max(0, Math.floor((r / depthCm) * samples)));
      return structure[li * samples + si] ?? 0;
    };
    const isWall = (st: number) =>
      st === Structure.RvWall ||
      st === Structure.LvWallSeptal ||
      st === Structure.LvWallInferior ||
      st === Structure.LvWallAnterior ||
      st === Structure.Pericardium;
    const isRvLumen = (st: number) =>
      st === Structure.RvCavity ||
      st === Structure.TricuspidValve ||
      st === Structure.Chordae ||
      st === Structure.ModeratorBand ||
      st === Structure.RvPapillary;
    const tx = (h2.x - h1.x) / baseSpanCm;
    const ty = (h2.y - h1.y) / baseSpanCm;
    let nx = -ty;
    let ny = tx;
    if (nx * (apex.x - bx) + ny * (apex.y - by) < 0) {
      nx = -nx;
      ny = -ny;
    }
    rvLongCm = { a: { x: bx, y: by }, b: { x: apex.x, y: apex.y }, valueCm: longAxisCm };
    // Project onto the annular normal so the fractional levels remain correct
    // when the RV apex is displaced laterally.
    const height = (apex.x - bx) * nx + (apex.y - by) * ny;
    const stepCm = 0.025;
    const chordAt = (t: number): RvCaliperCm | undefined => {
      const ox = bx + nx * t;
      const oy = by + ny * t;
      let inRun = false;
      let r0 = 0;
      let cavSamples = 0;
      let widest: { s0: number; s1: number } | null = null;
      for (let s = -4.5; s <= 4.5; s += stepCm) {
        const st = sampleSt(ox + tx * s, oy + ty * s);
        if (isRvLumen(st)) {
          if (!inRun) {
            inRun = true;
            r0 = s;
            cavSamples = 0;
          }
          if (st === Structure.RvCavity) cavSamples++;
        } else if (inRun) {
          if (cavSamples >= 10 && (!widest || s - stepCm - r0 > widest.s1 - widest.s0)) {
            widest = { s0: r0, s1: s - stepCm };
          }
          inRun = false;
        }
      }
      if (inRun && cavSamples >= 10 && (!widest || 4.5 - r0 > widest.s1 - widest.s0)) {
        widest = { s0: r0, s1: 4.5 };
      }
      if (!widest) return;
      const len = widest.s1 - widest.s0;
      if (len < 1.5 || len > 7.5) return;
      // A partially open tricuspid leaflet can run along the basal
      // chord at QRS. Keep transverse crossings, but avoid placing
      // RVD1 along a leaflet instead of across the ventricular cavity.
      if (t < height / 3) {
        let leafletCm = 0;
        for (let s = widest.s0; s <= widest.s1; s += stepCm)
          if (sampleSt(ox + tx * s, oy + ty * s) === Structure.TricuspidValve) leafletCm += stepCm;
        if (leafletCm > 0.15 * len) return;
      }
      // The outer probe can step past a thin RV free wall into lung.
      const wallAt = (s: number) => isWall(sampleSt(ox + tx * s, oy + ty * s));
      if (!wallAt(widest.s0 - 0.06) && !wallAt(widest.s0 - 0.14)) return;
      if (!wallAt(widest.s1 + 0.06) && !wallAt(widest.s1 + 0.14)) return;
      return {
        a: { x: ox + tx * widest.s0, y: oy + ty * widest.s0 },
        b: { x: ox + tx * widest.s1, y: oy + ty * widest.s1 },
        valueCm: len,
      };
    };
    rvBasalCm = maximalBasalChord(height, chordAt, dr);
    rvMidCm = chordAt(height / 2);
  }

  return {
    ok: true,
    contour: {
      chamber,
      areaCm2,
      volumeMl,
      longAxisCm: prof.longAxisCm,
      baseSpanCm,
      contourCm,
      cutByDepth: cutBySectorDepth({ structure, polar: spec }, [chamber === 'lv' ? Structure.LvCavity : Structure.RvCavity]),
      shadowFraction,
      ...(rvBasalCm ? { rvBasalCm } : {}),
      ...(rvMidCm ? { rvMidCm } : {}),
      ...(rvLongCm ? { rvLongCm } : {}),
    },
  };
}

const rvGapDescription: Record<ChamberContourGap, string> = {
  'no-cavity': 'no se distingue la cavidad',
  'small-section': `la sección visible es menor de ${MIN_CAVITY_AREA_CM2} cm²`,
  'base-contact': 'faltan los contactos con la base tricuspídea',
  'base-span': 'las dos inserciones tricuspídeas están demasiado juntas en este corte',
  'long-axis': 'el eje desde el anillo hasta el ápex está acortado',
  'apex-at-border': 'el ápex queda en el borde del sector',
  'apical-axis': 'el eje largo queda oblicuo',
  'base-tilt': 'el plano del anillo queda oblicuo',
  outline: 'el endocardio no forma un contorno completo',
  proportions: 'el corte está acortado o es demasiado estrecho',
  'acoustic-shadow': 'la sombra pulmonar o costal oculta parte del endocardio',
};

function rvTraceGuidance({ ed, es }: ChamberTraceGaps, viewId: string | null): string {
  const findings = ed && ed === es ? [`En TD y TS ${rvGapDescription[ed]}`] : [
    ed && `En TD ${rvGapDescription[ed]}`, es && `En TS ${rvGapDescription[es]}`,
  ].filter(Boolean);
  const action = viewId === 'rv-focused' ? 'Ajusta la inclinación de la sonda' : 'Pasa a la apical enfocada del VD';
  return `${findings.join('. ')}. ${action} hasta incluir el ápex y ambas inserciones tricuspídeas durante todo el latido.`;
}

function pointInPolygon(x: number, y: number, pts: readonly { x: number; y: number }[]): boolean {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const a = pts[i]!;
    const b = pts[j]!;
    if (a.y > y !== b.y > y && x < ((b.x - a.x) * (y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

function sampleInteriorStructures(
  cf: CineFrame,
  sector: SectorMapping,
  contourPx: readonly { x: number; y: number }[],
  grid = 12,
): number[] {
  if (contourPx.length < 3 || cf.structure.length === 0) return [];
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity;
  for (const p of contourPx) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const p = cf.spec;
  const out: number[] = [];
  for (let i = 0; i < grid; i++) {
    for (let j = 0; j < grid; j++) {
      const x = minX + ((i + 0.5) / grid) * (maxX - minX);
      const y = minY + ((j + 0.5) / grid) * (maxY - minY);
      if (!pointInPolygon(x, y, contourPx)) continue;
      const { rCm, thetaRad } = pixelToPolar(sector, x, y);
      if (rCm < 0 || rCm > p.depthCm || Math.abs(thetaRad) > p.sectorRad / 2) continue;
      const li = Math.min(
        p.lines - 1,
        Math.max(0, Math.floor(((thetaRad + p.sectorRad / 2) / p.sectorRad) * p.lines)),
      );
      const si = Math.min(p.samples - 1, Math.max(0, Math.floor((rCm / p.depthCm) * p.samples)));
      out.push(cf.structure[li * p.samples + si] ?? 0);
    }
  }
  return out;
}

/**
 * Automatic end-diastolic & end-systolic LV/RV contour extraction, volume, EF and RV FAC directly
 * from the acquired 2D/Color cine buffer (never reads ground truth).
 */
export function computeAutoChamberVolume(
  cine: CineBuffer,
  displayed: CineFrame | undefined,
  phaseMarks: PhaseMarks,
  displaySize: { width: number; height: number },
  settings: Pick<AcquisitionSettings, 'invertLR' | 'zoom'>,
  chamber: ChamberId,
  expectedView?: ChamberView,
): AutoChamberVolumeResult {
  const chamberLabel = chamber === 'lv' ? 'del VI' : 'del VD';
  const viewHint = chamber === 'lv' ? 'A4C o A2C' : 'apical enfocada en VD o A4C';

  if (!displayed || cine.length === 0) {
    return {
      ok: false,
      chamber,
      reason: 'no-frame',
      message: 'Aún no hay cuadros adquiridos en el cine.',
    };
  }
  const mod = displayed.acquisition.modality;
  if (mod !== '2d' && mod !== 'color') {
    return {
      ok: false,
      chamber,
      reason: 'wrong-modality',
      message: `Cambia a modo 2D (o Color) en una vista apical (${viewHint}) para calcular el volumen automático ${chamberLabel}.`,
    };
  }

  // Pair the onset of contraction with the end of that same systole, in acquisition order.
  // Exclude shadowed/untraceable frames whenever a clean complete beat exists; in free breathing
  // prefer the most recent shadow-free (expiratory) complete beat within the phase window instead of
  // retaining an older inspiratory beat purely for a slightly smaller millisecond phase error.
  type CinePick = { offset: number; frame: CineFrame };
  type FramingResult = ReturnType<typeof checkSectorFraming>;
  const framingCache = new Map<CineFrame, FramingResult>();
  const traceCache = new Map<CineFrame, ChamberContourTrace>();
  const framingOf = (f: CineFrame): FramingResult => {
    let res = framingCache.get(f);
    if (res === undefined && !framingCache.has(f)) {
      res = checkSectorFraming(f, chamber);
      framingCache.set(f, res);
    }
    return res ?? null;
  };
  const traceOf = (f: CineFrame): ChamberContourTrace => {
    let res = traceCache.get(f);
    if (!res) {
      res = traceChamberContour(f.structure, f.spec, chamber);
      traceCache.set(f, res);
    }
    return res;
  };
  const systolicPhase = (frame: CineFrame) => {
    const marks = frame.acquisition.phaseMarks ?? phaseMarks;
    return chamber === 'rv' ? marks.ejectionEnd : marks.endSystole;
  };
  // A small early-filling contour is not an end-systolic acquisition. Apply the
  // same open interval both when choosing a beat and when refining its minimum.
  const isEsCandidate = (frame: CineFrame) => {
    const marks = frame.acquisition.phaseMarks ?? phaseMarks;
    const opens = chamber === 'rv'
      ? marks.tricuspidOpen ?? phaseMarks.tricuspidOpen ?? marks.mitralOpen
      : marks.mitralOpen;
    return frame.phase < opens && Math.abs(frame.phase - systolicPhase(frame)) <= MAX_PHASE_DIST;
  };
  const matchesView = (frame: CineFrame) => !expectedView ||
    (frame.analysis?.bestViewId === expectedView &&
      (!frame.analysis.probe || sameCineProbePosition(frame.analysis.probe, frame.acquisition.probe, true)));
  const inPhase = (f: CineFrame, req: 'ed' | 'es') =>
    inPhaseWindow(req, f.phase, f.acquisition.phaseMarks ?? phaseMarks) === true;
  const freeBreathing = displayed.acquisition.patient.respiration === 'free-breathing';

  const edDist = (phase: number) => Math.min(phase, 1 - phase);

  const phasePair = (matches: (f: CineFrame) => boolean) => {
    type BeatBucket = { beatIndex: number; eds: CinePick[]; ess: CinePick[] };
    const buckets: BeatBucket[] = [];
    const byBeat = new Map<number, BeatBucket>();
    const bucketFor = (beatIndex: number) => {
      let bucket = byBeat.get(beatIndex);
      if (!bucket) {
        bucket = { beatIndex, eds: [], ess: [] };
        byBeat.set(beatIndex, bucket);
        buckets.push(bucket);
      }
      return bucket;
    };
    for (let offset = 1 - cine.length; offset <= 0; offset++) {
      const frame = cine.select(offset)!;
      // Recognition runs every fifth frame. A score carried from a moving probe belongs to the earlier cut.
      if (!matches(frame) || !matchesView(frame)) continue;
      const isEd = inPhase(frame, 'ed');
      const isSameEd = isEd && frame.phase <= MAX_PHASE_DIST;
      const isPreEd = isEd && frame.phase >= 1 - MAX_PHASE_DIST;
      const isEs = isEsCandidate(frame);
      if (!isSameEd && !isPreEd && !isEs) continue;
      if (isPreEd) {
        // Only post-A, pre-QRS frames can initiate the next cardiac cycle (beatIndex + 1).
        bucketFor(frame.beatIndex + 1).eds.push({ offset, frame });
      }
      if (isSameEd || isEs) {
        const bucket = bucketFor(frame.beatIndex);
        if (isSameEd) bucket.eds.push({ offset, frame });
        if (isEs) bucket.ess.push({ offset, frame });
      }
    }

    // Raw best pair (preserving exact legacy phase-error ranking as fallback for error reporting)
    let rawPair: { ed: CinePick; es: CinePick } | undefined;
    let rawBestDist = Infinity;
    type ValidBeat = {
      ed: CinePick;
      es: CinePick;
      phaseErr: number;
      shadow: number;
      bothInPhase: boolean;
    };
    const validBeats: ValidBeat[] = [];

    for (const bucket of buckets) {
      if (bucket.eds.length === 0 || bucket.ess.length === 0) continue;
      // Legacy best raw pair within this beat
      let rawEd: CinePick | undefined;
      for (const ed of bucket.eds) {
        if (!rawEd || edDist(ed.frame.phase) < edDist(rawEd.frame.phase)) rawEd = ed;
      }
      if (rawEd) {
        for (const es of bucket.ess) {
          if (rawEd.offset >= es.offset || rawEd.frame.timeS >= es.frame.timeS) continue;
          const score = edDist(rawEd.frame.phase) + Math.abs(es.frame.phase - systolicPhase(es.frame));
          if (score <= rawBestDist) {
            rawBestDist = score;
            rawPair = { ed: rawEd, es };
          }
        }
      }

      // Valid (fully unclipped across ED/ES windows & shadow-free contour) ED/ES pair within this beat.
      // Keeping beat-level framing symmetric with the intra-beat refinement loop guarantees phasePair
      // prefers a completely unclipped beat over one containing a clipped neighbor frame, while falling
      // back to rawPair (reporting sector-clipped / insufficient-depth honestly) when every beat is clipped.
      let beatHasClipped = false;
      const validEds: { pick: CinePick; shadow: number }[] = [];
      for (const ed of bucket.eds) {
        if (framingOf(ed.frame)) {
          beatHasClipped = true;
          break;
        }
        const tr = traceOf(ed.frame);
        if (tr.ok) validEds.push({ pick: ed, shadow: tr.contour.shadowFraction });
      }
      if (beatHasClipped) continue;
      const validEss: { pick: CinePick; shadow: number }[] = [];
      for (const es of bucket.ess) {
        if (framingOf(es.frame)) {
          beatHasClipped = true;
          break;
        }
        const tr = traceOf(es.frame);
        if (tr.ok) validEss.push({ pick: es, shadow: tr.contour.shadowFraction });
      }
      if (beatHasClipped || validEds.length === 0 || validEss.length === 0) continue;
      let bestBeatPair: ValidBeat | undefined;
      for (const ed of validEds) {
        for (const es of validEss) {
          if (ed.pick.offset >= es.pick.offset || ed.pick.frame.timeS >= es.pick.frame.timeS) continue;
          const phaseErr = edDist(ed.pick.frame.phase) + Math.abs(es.pick.frame.phase - systolicPhase(es.pick.frame));
          const shadow = Math.max(ed.shadow, es.shadow);
          const bothInPhase = inPhase(ed.pick.frame, 'ed') && inPhase(es.pick.frame, 'es');
          if (
            !bestBeatPair ||
            (freeBreathing && shadow + 0.03 < bestBeatPair.shadow) ||
            (!(freeBreathing && bestBeatPair.shadow + 0.03 < shadow) &&
              (bothInPhase !== bestBeatPair.bothInPhase
                ? bothInPhase
                : phaseErr <= bestBeatPair.phaseErr))
          ) {
            bestBeatPair = { ed: ed.pick, es: es.pick, phaseErr, shadow, bothInPhase };
          }
        }
      }
      if (bestBeatPair) validBeats.push(bestBeatPair);
    }

    if (validBeats.length === 0) return rawPair;

    if (freeBreathing) {
      const minShadow = Math.min(...validBeats.map((b) => b.shadow));
      const cleanBand =
        minShadow <= 0.01
          ? validBeats.filter((b) => b.shadow <= 0.01)
          : validBeats.filter((b) => b.shadow <= minShadow + 0.03);
      const inWindow = cleanBand.filter((b) => b.bothInPhase);
      const pool = inWindow.length > 0 ? inWindow : cleanBand;
      const chosen = pool[pool.length - 1]!;
      return { ed: chosen.ed, es: chosen.es };
    }

    let best = validBeats[0]!;
    for (let i = 1; i < validBeats.length; i++) {
      const cur = validBeats[i]!;
      if (
        cur.bothInPhase !== best.bothInPhase
          ? cur.bothInPhase
          : cur.phaseErr <= best.phaseErr
      ) {
        best = cur;
      }
    }
    return { ed: best.ed, es: best.es };
  };
  // A well-sampled beat after the probe has stopped takes precedence over a
  // better-timed ED acquired during the last degree of the approach.
  const measuringA2c = chamber === 'lv' && (expectedView ?? displayed.analysis?.bestViewId) === 'a2c';
  let matcher = chamberCineRun(cine, displayed, chamber === 'rv' || !!expectedView || measuringA2c);
  let pair = phasePair(matcher);
  if (!pair && chamber === 'rv' && !expectedView) {
    matcher = chamberCineRun(cine, displayed);
    pair = phasePair(matcher);
  }
  if (measuringA2c) {
    if (showsAorticOutflow(displayed.structure, displayed.spec)) return { ok: false, chamber, ...OBLIQUE_A2C };
    // The outlet can open into the slice in mid-ejection even if both contour frames look like two chambers.
    if (pair) {
      const cycleBeat = pair.es.frame.beatIndex;
      for (let offset = 1 - cine.length; offset <= 0; offset++) {
        const f = cine.select(offset)!;
        if (f !== displayed && f.beatIndex === cycleBeat && matcher(f) && showsAorticOutflow(f.structure, f.spec)) {
          return { ok: false, chamber, ...OBLIQUE_A2C };
        }
      }
    }
  }
  if (!pair) {
    return {
      ok: false,
      chamber,
      reason: 'incomplete-cycle',
      message: `Deja correr un latido completo en esta vista (${viewHint}) para capturar telediástole y telesístole del mismo latido.`,
    };
  }

  let edFrame = pair.ed.frame;
  let esFrame = pair.es.frame;
  const framing = framingOf(edFrame) ?? framingOf(esFrame);
  if (framing) return { ok: false, chamber, ...framing };
  const edTrace = traceOf(edFrame);
  const esTrace = traceOf(esFrame);
  if (!edTrace.ok || !esTrace.ok) {
    if ((!edTrace.ok && edTrace.gap === 'acoustic-shadow') || (!esTrace.ok && esTrace.gap === 'acoustic-shadow')) {
      return { ok: false, chamber, ...acousticShadowFailure(chamber) };
    }
    // Same pair, same rejection. Each pass already knows which guard stopped it and in which phase.
    const missing: ChamberTraceGaps = {
      ...(edTrace.ok ? {} : { ed: edTrace.gap }),
      ...(esTrace.ok ? {} : { es: esTrace.gap }),
    };
    const viewId =
      (edTrace.ok ? esFrame : edFrame).analysis?.bestViewId ?? displayed.analysis?.bestViewId ?? null;
    return {
      ok: false,
      chamber,
      reason: 'chamber-not-visible',
      message:
        (chamber === 'rv' ? rvTraceGuidance(missing, viewId) : null) ??
        `No se detecta el contorno apical completo ${chamberLabel} en este corte; adquiere un plano apical (${viewHint}) sin cortar el ápex ni el anillo.`,
      missing,
    };
  }
  let edExt = edTrace.contour;
  let esExt = esTrace.contour;
  // Use the actual largest diastolic and smallest systolic cavity in the phase windows.
  // RV area can reach its minimum before a regurgitant LV finishes ejecting.
  const size = (ext: ExtractedChamberContour) => chamber === 'rv' ? ext.areaCm2 : ext.volumeMl;
  // Frames inside the windows the technique check grades come first (ED before ejection, ES from aortic closure to the
  // smallest cavity, ±0.05): the AR ventricle keeps filling through isovolumic contraction, so its largest trace fell
  // at 0.08 and was told to use the cine. Size ranks within each group. Auto LV traces graded out of phase, 10 cases
  // A4C/A2C ED/ES: 10/40 -> 0/40 at 30 and 60 Hz, EDV/ESV changing by 4 mL or less.
  const ranksAbove = (f: CineFrame, ext: ExtractedChamberContour, cur: CineFrame, curExt: ExtractedChamberContour, req: 'ed' | 'es') => {
    if (freeBreathing && ext.shadowFraction > curExt.shadowFraction + 0.03) return false;
    if (freeBreathing && curExt.shadowFraction > ext.shadowFraction + 0.03 && inPhase(f, req) === inPhase(cur, req)) return true;
    return inPhase(f, req) !== inPhase(cur, req)
      ? inPhase(f, req)
      : req === 'ed' ? size(ext) > size(curExt) : size(ext) < size(curExt);
  };
  const cycleBeat = esFrame.beatIndex;
  for (let offset = 1 - cine.length; offset <= 0; offset++) {
    const frame = cine.select(offset)!;
    if (!matcher(frame) || !matchesView(frame) || frame === edFrame || frame === esFrame) continue;
    const isEd = inPhase(frame, 'ed') &&
      ((frame.beatIndex === cycleBeat && frame.phase <= MAX_PHASE_DIST) ||
        (frame.beatIndex === cycleBeat - 1 && frame.phase >= 1 - MAX_PHASE_DIST)) &&
      offset < pair.es.offset &&
      frame.timeS < esFrame.timeS;
    const isEs =
      frame.beatIndex === cycleBeat &&
      isEsCandidate(frame) &&
      offset > pair.ed.offset &&
      frame.timeS > edFrame.timeS;
    if (!isEd && !isEs) continue;
    const clipped = framingOf(frame);
    if (clipped) continue;
    const tr = traceOf(frame);
    if (!tr.ok) continue;
    const ext = tr.contour;
    if (isEd && ranksAbove(frame, ext, edFrame, edExt, 'ed')) { edExt = ext; edFrame = frame; pair.ed = { frame, offset }; }
    if (isEs && ranksAbove(frame, ext, esFrame, esExt, 'es')) { esExt = ext; esFrame = frame; pair.es = { frame, offset }; }
  }
  if (!Number.isFinite(size(edExt)) || !(size(esExt) >= 0 && size(esExt) < size(edExt))) {
    return {
      ok: false,
      chamber,
      reason: 'invalid-contour',
      message: `Revisa los contornos ${chamberLabel}. La cavidad en telesístole debe ser menor que en telediástole.`,
    };
  }

  const W = Math.max(64, displaySize.width);
  const H = Math.max(64, displaySize.height);
  const sectorH = isStripModality(mod) ? Math.round(H * 0.42) : H;

  const buildSnapshot = (
    cf: CineFrame,
    offset: number,
    ext: ExtractedChamberContour,
  ): AutoChamberFrameSnapshot => {
    const sector = computeSectorMapping(cf.spec, W, sectorH, settings.invertLR, settings.zoom);
    const contourPx = ext.contourCm.map((pt) => sectorCmToPixel(sector, pt));
    const interiorStructures = sampleInteriorStructures(cf, sector, contourPx);
    return {
      offset,
      frameId: cf.frameId,
      phase: cf.phase,
      timeS: cf.timeS,
      beatIndex: cycleBeat,
      volumeMl: ext.volumeMl,
      areaCm2: ext.areaCm2,
      longAxisCm: ext.longAxisCm,
      cutByDepth: ext.cutByDepth,
      contourPx,
      sector,
      viewId: cf.analysis?.bestViewId ?? null,
      viewScore: cf.analysis?.score ?? null,
      gainScore: cf.analysis ? Math.round(cf.analysis.components.gain * 100) : null,
      borderContrast: contourContrast(cf, ext.contourCm),
      acquisition: cf.acquisition,
      interiorStructures,
    };
  };

  const ed = buildSnapshot(edFrame, pair.ed.offset, edExt);
  const es = buildSnapshot(esFrame, pair.es.offset, esExt);
  const cropped = checkDisplayFraming(ed.contourPx, ed.sector) ?? checkDisplayFraming(es.contourPx, es.sector);
  if (cropped) return { ok: false, chamber, ...cropped };
  const svMl = ed.volumeMl - es.volumeMl;
  const efPct = (svMl / ed.volumeMl) * 100;
  const facPct = fractionalAreaChange(ed.areaCm2, es.areaCm2);

  const rvCaliper = (caliper: RvCaliperCm): AutoRvBasalCaliper => {
    const aPx = sectorCmToPixel(ed.sector, caliper.a);
    const bPx = sectorCmToPixel(ed.sector, caliper.b);
    const p = edFrame.spec;
    const atPx = (x: number, y: number): number => {
      const { rCm, thetaRad } = pixelToPolar(ed.sector, x, y);
      if (rCm < 0 || rCm > p.depthCm || Math.abs(thetaRad) > p.sectorRad / 2) return 0;
      const li = Math.min(
        p.lines - 1,
        Math.max(0, Math.floor(((thetaRad + p.sectorRad / 2) / p.sectorRad) * p.lines)),
      );
      const si = Math.min(p.samples - 1, Math.max(0, Math.floor((rCm / p.depthCm) * p.samples)));
      return edFrame.structure[li * p.samples + si] ?? 0;
    };
    const along: number[] = [];
    for (let i = 0; i < 24; i++) {
      const frac = (i + 0.5) / 24;
      along.push(atPx(aPx.x + (bPx.x - aPx.x) * frac, aPx.y + (bPx.y - aPx.y) * frac));
    }
    const dx = bPx.x - aPx.x;
    const dy = bPx.y - aPx.y;
    const lenPx = Math.hypot(dx, dy) || 1;
    const ux = (dx / lenPx) * 3;
    const uy = (dy / lenPx) * 3;
    return {
      valueCm: caliper.valueCm,
      aPx,
      bPx,
      segmentStructures: along,
      segmentEndsOutside: [atPx(aPx.x - ux, aPx.y - uy), atPx(bPx.x + ux, bPx.y + uy)],
    };
  };

  return {
    ok: true,
    chamber,
    edvMl: ed.volumeMl,
    esvMl: es.volumeMl,
    svMl,
    efPct,
    edAreaCm2: ed.areaCm2,
    esAreaCm2: es.areaCm2,
    facPct,
    rrS: esFrame.rrS,
    ed,
    es,
    ...(edExt.rvBasalCm ? { rvBasal: rvCaliper(edExt.rvBasalCm) } : {}),
    ...(edExt.rvMidCm ? { rvMid: rvCaliper(edExt.rvMidCm) } : {}),
    ...(edExt.rvLongCm ? { rvLong: rvCaliper(edExt.rvLongCm) } : {}),
  };
}
