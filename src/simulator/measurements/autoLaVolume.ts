import { contourContrast, type ContourContrast } from './contourContrast';
import {
  extractEndocardialWall,
  laplacianSmoothOpen,
  polygonHasSelfIntersection,
  simplifyOpenContour,
  taubinSmoothOpen,
  type Point,
} from './endocardialBoundary';
import { checkDisplayFraming, checkSectorFraming } from './chamberFraming';
import { chamberCineRun } from './acquisitionPose';
import { Structure } from '@/simulator/anatomy/tissue';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import type { FrameAcquisition, PhaseMarks } from '@/simulator/core/protocol';
import { isStripModality } from '@/simulator/renderer/modality';
import {
  computeSectorMapping,
  pixelToPolar,
  type SectorMapping,
} from '@/simulator/renderer/scanConvert';
import type { AcquisitionSettings, PolarFrameSpec } from '@/simulator/renderer/types';
import { polygonAreaCm2, sectorCmToPixel, type AutoChamberFailureReason } from './autoVolume';
import { discProfileFromContour, volumeFromProfileMl } from './simpson';

/**
 * Pure 2D polar left atrial end-systolic volume (ASE/EACVI 2015 method of discs).
 *
 * Traces strictly `Structure.LaCavity` — excluding `Structure.LaAppendage` and
 * `Structure.PulmonaryVein` per ASE guidelines — closing straight across the mitral
 * annular hinge plane at ventricular end-systole (maximal LA volume).
 * Never reads ground truth.
 */

const RA_BASE_SET = new Set<number>([Structure.TricuspidAnnulus, Structure.TricuspidValve, Structure.RvCavity]);
const RA_WALL_SET = new Set<number>([
  Structure.RaWall,
  Structure.InteratrialSeptum,
  Structure.LvWallSeptal,
]);
const LA_WALL_SET = new Set<number>([
  Structure.LaWall,
  Structure.InteratrialSeptum,
  Structure.AortomitralCurtain,
  Structure.LvWallSeptal,
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
]);
const LA_BASE_SET = new Set<number>([
  Structure.MitralAnnulus,
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.LvCavity,
  Structure.AortomitralCurtain,
]);

const MIN_LA_AREA_CM2 = 3.0;
const MIN_LA_BASE_SPAN_CM = 1.1;
const MIN_LA_LONG_AXIS_CM = 2.0;
/** In apical views (A4C/A2C), the LA dome sits deeper than the mitral plane (opposite orientation to LV/RV). */
const MIN_LA_APICAL_ALIGNMENT = 0.72;
const MIN_LA_BASE_HORIZONTAL = 0.65;
const MAX_PHASE_DIST = 0.1;

export interface ExtractedLaContour {
  areaCm2: number;
  volumeMl: number;
  longAxisCm: number;
  baseSpanCm: number;
  /** Ordered open endocardial contour in un-inverted sector cm: hinge1 -> left wall -> roof -> right wall -> hinge2. */
  contourCm: { x: number; y: number }[];
}

export interface AutoLaVolumeSuccess {
  ok: true;
  volumeMl: number;
  areaCm2: number;
  longAxisCm: number;
  cutByDepth: boolean;
  offset: number;
  frameId: number;
  phase: number;
  timeS: number;
  beatIndex: number;
  rrS: number;
  contourPx: { x: number; y: number }[];
  sector: SectorMapping;
  viewId: string | null;
  viewScore: number | null;
  gainScore: number | null;
  borderContrast?: ContourContrast | null;
  acquisition: FrameAcquisition;
  interiorStructures: number[];
}

export interface AutoLaVolumeFailure {
  ok: false;
  reason: AutoChamberFailureReason;
  message: string;
}

export type AutoLaVolumeResult = AutoLaVolumeSuccess | AutoLaVolumeFailure;
export type AutoRaAreaResult = Omit<AutoLaVolumeSuccess, 'volumeMl'> | AutoLaVolumeFailure;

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

/** Extract the apical Left Atrial endocardial contour (excluding LAA & pulmonary veins) from a 2D polar slice. */
type AtrialPolarSpec = Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>;

export function extractLaContour(structure: Uint8Array, spec: AtrialPolarSpec) {
  return extractAtrialContour(structure, spec, 'la');
}

export function extractRaContour(structure: Uint8Array, spec: AtrialPolarSpec) {
  return extractAtrialContour(structure, spec, 'ra');
}

function extractAtrialContour(
  structure: Uint8Array,
  spec: AtrialPolarSpec,
  side: 'la' | 'ra',
): ExtractedLaContour | null {
  const { lines, samples, sectorRad, depthCm } = spec;
  const cavity = side === 'la' ? Structure.LaCavity : Structure.RaCavity;
  const ventricle = side === 'la' ? Structure.LvCavity : Structure.RvCavity;
  const annularBoundary = side === 'la' ? LA_BASE_SET : RA_BASE_SET;
  const total = lines * samples;
  if (structure.length < total || lines < 8 || samples < 16) return null;

  // Largest connected component of the atrial body. Appendages and venous lumens have distinct labels.
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let bestCells: number[] = [];
  for (let idx = 0; idx < total; idx++) {
    if (visited[idx] || structure[idx] !== cavity) continue;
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
        if (!visited[n] && structure[n] === cavity) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
      if (li + 1 < lines) {
        const n = cur + samples;
        if (!visited[n] && structure[n] === cavity) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
      if (si > 0) {
        const n = cur - 1;
        if (!visited[n] && structure[n] === cavity) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
      if (si + 1 < samples) {
        const n = cur + 1;
        if (!visited[n] && structure[n] === cavity) {
          visited[n] = 1;
          queue[qTail++] = n;
        }
      }
    }
    if (comp.length > bestCells.length) bestCells = comp;
  }
  if (bestCells.length < 24) return null;

  const dr = depthCm / samples;
  const dth = sectorRad / lines;
  const sinTable = new Float64Array(lines);
  const cosTable = new Float64Array(lines);
  for (let li = 0; li < lines; li++) {
    const th = -0.5 * sectorRad + (li + 0.5) * dth;
    sinTable[li] = Math.sin(th);
    cosTable[li] = Math.cos(th);
  }

  let areaCm2 = 0;
  const pts: { x: number; y: number; li: number; si: number }[] = [];
  const basePts: { x: number; y: number; li: number; si: number }[] = [];
  // Check shallower/adjacent cells for the mitral annular plane
  const baseOffsets: readonly [number, number][] = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
    [-1, -1],
    [1, -1],
    [0, -2],
  ];

  for (let k = 0; k < bestCells.length; k++) {
    const idx = bestCells[k]!;
    const li = Math.floor(idx / samples);
    const si = idx - li * samples;
    const r = (si + 0.5) * dr;
    areaCm2 += r * dr * dth;
    const pt = { x: r * sinTable[li]!, y: r * cosTable[li]!, li, si };
    pts.push(pt);
    for (let o = 0; o < baseOffsets.length; o++) {
      const nl = li + baseOffsets[o]![0];
      const ns = si + baseOffsets[o]![1];
      if (
        nl >= 0 &&
        nl < lines &&
        ns >= 0 &&
        ns < samples &&
        annularBoundary.has(structure[nl * samples + ns]!)
      ) {
        basePts.push(pt);
        break;
      }
    }
  }
  const ring: typeof pts = [];
  {
    // Closed AV leaflets (tricuspid in dilated RA, posterior mitral billowing in MVP) can sag well
    // below their annular hinges. Prefer the actual fibrous annulus insertions when both sides are
    // visible, otherwise anchor preferentially to inflow boundary cells touching the atrial/septal walls.
    const annulusStruct = side === 'la' ? Structure.MitralAnnulus : Structure.TricuspidAnnulus;
    const wallSet = side === 'la' ? LA_WALL_SET : RA_WALL_SET;
    for (let li = 0; li < lines; li++) for (let si = 0; si < samples; si++) {
      if (structure[li * samples + si] !== annulusStruct) continue;
      const r = (si + 0.5) * dr;
      ring.push({ x: r * sinTable[li]!, y: r * cosTable[li]!, li, si });
    }
    let widest = 0;
    let pair: [typeof pts[number], typeof pts[number]] | undefined;
    for (const a of ring) for (const b of ring) {
      const span = Math.hypot(b.x-a.x, b.y-a.y);
      if (span > widest) { widest = span; pair = [a,b]; }
    }
    let anchoredByRing = false;
    if (pair && widest > MIN_LA_BASE_SPAN_CM) {
      const edges = pair.map(hinge => {
        let nearest = pts[0]!, least = Infinity;
        for (const p of pts) {
          const d = Math.hypot(p.x-hinge.x, p.y-hinge.y);
          if (d < least) { nearest = p; least = d; }
        }
        return { p: nearest, gap: least };
      });
      if (edges.every(e => e.gap < 0.75)) {
        // Prefer the two fibrous insertions even when the closed valve
        // is tethered to the ventricle. Leaflet tips never define the plane.
        basePts.length = 0;
        basePts.push(edges[0]!.p, edges[1]!.p);
        anchoredByRing = true;
      }
    }
    if (!anchoredByRing) {
      // Anchor preferentially to inflow boundary cells touching the atrial / septal walls
      // so the annular hinge never stops inside the atrial lumen on a sagging/prolapsing leaflet.
      const wallBasePts = basePts.filter((p) => {
        for (let dl = -1; dl <= 1; dl++) {
          const nl = p.li + dl;
          if (nl < 0 || nl >= lines) continue;
          const row = nl * samples;
          for (let ds = -1; ds <= 1; ds++) {
            const ns = p.si + ds;
            if (ns < 0 || ns >= samples) continue;
            if (wallSet.has(structure[row + ns]!)) return true;
          }
        }
        return false;
      });
      let maxWallSpan = 0;
      for (let i = 0; i < wallBasePts.length; i++) {
        const a = wallBasePts[i]!;
        for (let j = i + 1; j < wallBasePts.length; j++) {
          const b = wallBasePts[j]!;
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          if (d > maxWallSpan) maxWallSpan = d;
        }
      }
      if (wallBasePts.length >= 2 && maxWallSpan >= MIN_LA_BASE_SPAN_CM) {
        basePts.length = 0;
        basePts.push(...wallBasePts);
      } else if (side === 'la') {
        // No pair of insertions and no opposing wall contacts. The remaining
        // leaflet tips cannot establish a basal plane in a tethered valve.
        return null;
      }
    }
  }
  if (areaCm2 < MIN_LA_AREA_CM2 || basePts.length < 2) return null;

  // 2. Locate the two mitral annular hinges (widest span along the mitral boundary)
  let h1 = basePts[0]!;
  let h2 = basePts[1]!;
  let baseSpanCm = -1;
  for (let i = 0; i < basePts.length; i++) {
    const a = basePts[i]!;
    for (let j = i + 1; j < basePts.length; j++) {
      const b = basePts[j]!;
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d > baseSpanCm) {
        baseSpanCm = d;
        h1 = a;
        h2 = b;
      }
    }
  }
  if (baseSpanCm < MIN_LA_BASE_SPAN_CM) return null;
  if (h1.x > h2.x) [h1, h2] = [h2, h1];

  if (side === 'la' && ring.length) {
    // At low line counts only one hinge may resolve. Anchor each *visible*
    // insertion to the atrial blood cell at the inner edge of its fibrous ring,
    // leaving the wall-based estimate in place on the unresolved side.
    const midX = (h1.x + h2.x) / 2;
    const anchor = (h: typeof h1) => {
      let hinge: typeof h1 | undefined;
      for (const p of ring) {
        if (Math.hypot(h.x - p.x, h.y - p.y) > 0.9) continue;
        if (!hinge || Math.abs(p.x - midX) < Math.abs(hinge.x - midX)) hinge = p;
      }
      if (!hinge) return h;
      const { x, y } = hinge;
      let best = h, gap = 0.75;
      for (const p of pts) {
        if (p.y < y) continue;
        const d = Math.hypot(p.x - x, p.y - y);
        if (d < gap) { best = p; gap = d; }
      }
      return best;
    };
    h1 = anchor(h1);
    h2 = anchor(h2);
    baseSpanCm = Math.hypot(h2.x - h1.x, h2.y - h1.y);
    if (baseSpanCm < MIN_LA_BASE_SPAN_CM) return null;
  }

  const bx = 0.5 * (h1.x + h2.x);
  const by = 0.5 * (h1.y + h2.y);

  // 3. Find the dome opposite the annular plane, favouring height over lateral displacement.
  let roof = pts[0]!;
  let longAxisCm = -1;
  let bestRoof = -Infinity;
  const normalY = Math.abs(h2.x - h1.x) / baseSpanCm;
  const normalX = -(h2.y - h1.y) * Math.sign(h2.x - h1.x) / baseSpanCm;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i]!;
    // A broad or asymmetric atrium can have its farthest corner well off axis.
    const axial = (p.x - bx) * normalX + (p.y - by) * normalY;
    const lateral = Math.abs((p.x - bx) * normalY - (p.y - by) * normalX);
    const rank = axial - 0.20 * lateral;
    if (rank > bestRoof) {
      bestRoof = rank;
      longAxisCm = Math.hypot(p.x - bx, p.y - by);
      roof = p;
    }
  }
  if (longAxisCm < MIN_LA_LONG_AXIS_CM) return null;

  // Apical orientation guards: LA roof sits deeper than a horizontally oriented mitral plane
  // (rejects PLAX where LA lies horizontally behind aortic root & mitral valve).
  if (roof.li <= 2 || roof.li >= lines - 3) return null;
  if ((roof.y - by) / longAxisCm < MIN_LA_APICAL_ALIGNMENT) return null;
  if (Math.abs(h2.x - h1.x) / baseSpanCm < MIN_LA_BASE_HORIZONTAL) return null;

  // Require LV cavity visible shallower than the mitral plane (confirms apical 4C/2C/3C view)
  let lvShallowCount = 0;
  for (let li = 0; li < lines; li++) {
    const base = li * samples;
    for (let si = 0; si < samples; si++) {
      if (structure[base + si] !== ventricle) continue;
      const r = (si + 0.5) * dr;
      if (r * cosTable[li]! < by) lvShallowCount++;
    }
  }
  if (lvShallowCount < 20) return null;

  // Extract the dense open endocardial wall without the 0.20*min(dr, r*dth) micro-clamp,
  // apply atrial annular/septal geometry conditioning, smooth with area-preserving Taubin
  // iterations (hinges fixed), and simplify with Douglas-Peucker to clean editable vertices.
  let wall = extractEndocardialWall(bestCells, lines, samples, dth, dr, [h1, h2], roof);
  if (wall.length < 5) return null;

  // extractEndocardialWall follows blood cells. At the junction their edges may
  // lie inside the tenting funnel. Preserve the chosen fibrous plane exactly.
  if (side === 'la') {
    wall[0] = { x: h1.x, y: h1.y };
    wall[wall.length - 1] = { x: h2.x, y: h2.y };
  }
  const w0 = wall[0]!;
  const w1 = wall[wall.length - 1]!;
  const wallSpan = Math.hypot(w1.x - w0.x, w1.y - w0.y);
  if (wallSpan < MIN_LA_BASE_SPAN_CM * 0.75) return null;
  const wbx = 0.5 * (w0.x + w1.x);
  const wby = 0.5 * (w0.y + w1.y);
  const tx = (w1.x - w0.x) / wallSpan;
  const ty = (w1.y - w0.y) / wallSpan;
  let nx = -ty;
  let ny = tx;
  if (ny < 0) {
    nx = -nx;
    ny = -ny;
  }
  const toUV = (p: Point) => ({
    u: (p.x - wbx) * nx + (p.y - wby) * ny,
    v: (p.x - wbx) * tx + (p.y - wby) * ty,
  });
  const fromUV = (u: number, v: number): Point => ({
    x: wbx + u * nx + v * tx,
    y: wby + u * ny + v * ty,
  });

  const clipLaBasal = (src: Point[]): Point[] => {
    const halfSpan = 0.5 * wallSpan;
    const clipped: Point[] = [src[0]!];
    for (let i = 1; i < src.length - 1; i++) {
      const { u, v } = toUV(src[i]!);
      if (u < 0.05) continue;
      if (u < 0.8 && Math.abs(v) > halfSpan + 1.15 * u) continue;
      clipped.push(src[i]!);
    }
    clipped.push(src[src.length - 1]!);
    return clipped;
  };

  let smoothed: Point[];
  if (side === 'ra') {
    // Identify the anatomical septal side from IAS / LA / IVS centroids relative to RA
    // so both standard and 180°-rotated RA cuts bridge the true septal arm.
    let raSx = 0,
      raSy = 0;
    for (let i = 0; i < pts.length; i++) {
      raSx += pts[i]!.x;
      raSy += pts[i]!.y;
    }
    const raV = toUV({ x: raSx / pts.length, y: raSy / pts.length }).v;
    let iasSx = 0,
      iasSy = 0,
      iasN = 0;
    let leftSx = 0,
      leftSy = 0,
      leftN = 0;
    for (let li = 0; li < lines; li++) {
      const sn = sinTable[li]!;
      const cs = cosTable[li]!;
      const row = li * samples;
      for (let si = 0; si < samples; si++) {
        const st = structure[row + si]!;
        if (st === Structure.InteratrialSeptum) {
          const r = (si + 0.5) * dr;
          iasSx += r * sn;
          iasSy += r * cs;
          iasN++;
        } else if (st === Structure.LaCavity || st === Structure.LvWallSeptal) {
          const r = (si + 0.5) * dr;
          leftSx += r * sn;
          leftSy += r * cs;
          leftN++;
        }
      }
    }
    let septalSign = 1;
    const iasDelta = iasN > 0 ? toUV({ x: iasSx / iasN, y: iasSy / iasN }).v - raV : 0;
    const leftDelta = leftN > 0 ? toUV({ x: leftSx / leftN, y: leftSy / leftN }).v - raV : 0;
    if (Math.abs(iasDelta) > 0.25) {
      septalSign = iasDelta >= 0 ? 1 : -1;
    } else if (Math.abs(leftDelta) > 0.25) {
      septalSign = leftDelta >= 0 ? 1 : -1;
    }

    // Along the anatomical RA septal arm (between hinge and roof), run an O(n) monotone
    // upper-hull bridge in (u, septalSign * v) for local inward concavities up to 0.35 cm.
    const uvs = wall.map(toUV);
    let roofIdx = 0;
    let maxU = -Infinity;
    for (let i = 0; i < uvs.length; i++) {
      if (uvs[i]!.u > maxU) {
        maxU = uvs[i]!.u;
        roofIdx = i;
      }
    }
    const armIndices: number[] = [];
    if (septalSign === 1) {
      for (let i = wall.length - 1; i >= roofIdx; i--) armIndices.push(i);
    } else {
      for (let i = 0; i <= roofIdx; i++) armIndices.push(i);
    }
    let bridgedWall = wall;
    const m = armIndices.length;
    if (m >= 4) {
      const uArr = new Float64Array(m);
      const wArr = new Float64Array(m);
      for (let k = 0; k < m; k++) {
        const uv = uvs[armIndices[k]!]!;
        uArr[k] = uv.u;
        wArr[k] = septalSign * uv.v;
      }
      // Strictly increasing-u monotone subsequence in O(m)
      const mono: number[] = [0];
      for (let k = 1; k < m; k++) {
        const last = mono[mono.length - 1]!;
        if (uArr[k]! > uArr[last]! + 1e-4) {
          mono.push(k);
        } else if (uArr[k]! >= uArr[last]! - 1e-4 && wArr[k]! > wArr[last]!) {
          mono[mono.length - 1] = k;
        }
      }
      // Andrew's O(m) upper convex hull in (u, w)
      const hull: number[] = [];
      for (const idx of mono) {
        while (hull.length >= 2) {
          const a = hull[hull.length - 2]!;
          const b = hull[hull.length - 1]!;
          const cross =
            (uArr[b]! - uArr[a]!) * (wArr[idx]! - wArr[a]!) -
            (wArr[b]! - wArr[a]!) * (uArr[idx]! - uArr[a]!);
          if (cross >= 0) hull.pop();
          else break;
        }
        hull.push(idx);
      }
      const bridged = wall.slice();
      for (let h = 0; h + 1 < hull.length; h++) {
        const a = hull[h]!;
        const b = hull[h + 1]!;
        if (b - a < 2) continue;
        const ua = uArr[a]!;
        const ub = uArr[b]!;
        const wa = wArr[a]!;
        const wb = wArr[b]!;
        const du = ub - ua;
        if (du < 0.25 || du > 3.5 || Math.abs(wb - wa) / du > 1.5) continue;
        // Require monotone axial progression inside the pocket so tight venous/basal pinches never fold
        let monotonePocket = true;
        let maxDip = 0;
        for (let k = a + 1; k < b; k++) {
          const uk = uArr[k]!;
          if (uk < ua - 1e-4 || uk > ub + 1e-4 || uk < uArr[k - 1]! - 0.12) {
            monotonePocket = false;
            break;
          }
          const wh = wa + ((uk - ua) / du) * (wb - wa);
          const dip = wh - wArr[k]!;
          if (dip > maxDip) maxDip = dip;
        }
        if (!monotonePocket || maxDip <= 0) continue;
        const scale = Math.min(1, 0.35 / maxDip);
        for (let k = a + 1; k < b; k++) {
          const uk = uArr[k]!;
          const wh = wa + ((uk - ua) / du) * (wb - wa);
          const dip = wh - wArr[k]!;
          if (dip > 0) {
            bridged[armIndices[k]!] = fromUV(uk, septalSign * (wArr[k]! + scale * dip));
          }
        }
      }
      bridgedWall = bridged;
    }
    smoothed = taubinSmoothOpen(bridgedWall, 4, 0.45, -0.47);
  } else {
    // Smooth the uniformly sampled polar wall first (keeping h1/h2 fixed) so Taubin has
    // uniform spacing, then drop points shallower than or flush with the mitral plane
    // (u < 0.05 cm) and overhanging basal-shelf points (0 < u < 0.80 cm: |v| > span/2 + 1.15 * u)
    // so the LA contour rises cleanly from h1/h2 without shooting horizontally across the basal septum.
    smoothed = clipLaBasal(taubinSmoothOpen(wall, 4, 0.45, -0.47));
  }

  const rRoof = Math.hypot(roof.x, roof.y);
  const dpTol = Math.min(0.08, Math.max(0.045, 0.25 * Math.max(dr, rRoof * dth)));
  const simplifyAnchored = (src: Point[]): Point[] => {
    let bestIdx = 0;
    let maxU = -Infinity;
    for (let i = 1; i < src.length - 1; i++) {
      const { u } = toUV(src[i]!);
      if (u > maxU) {
        maxU = u;
        bestIdx = i;
      }
    }
    if (bestIdx <= 1 || bestIdx >= src.length - 2) return simplifyOpenContour(src, dpTol);
    const left = simplifyOpenContour(src.slice(0, bestIdx + 1), dpTol);
    const right = simplifyOpenContour(src.slice(bestIdx), dpTol);
    return left.concat(right.slice(1));
  };
  let contourCm = simplifyAnchored(smoothed);
  if (polygonHasSelfIntersection(contourCm)) {
    const fallbacks: Point[][] = [
      ...(side === 'ra' ? [taubinSmoothOpen(wall, 4, 0.45, -0.47)] : []),
      laplacianSmoothOpen(wall, 3, 0.35),
      wall,
    ];
    for (const cand of fallbacks) {
      const prepped = side === 'la' ? clipLaBasal(cand) : cand;
      const simplified = simplifyAnchored(prepped);
      if (!polygonHasSelfIntersection(simplified)) {
        contourCm = simplified;
        break;
      }
    }
  }
  const prof = discProfileFromContour(contourCm, 1, 20, side === 'la' ? 'annular-normal' : 'apex');
  if (!prof) return null;

  const volumeMl = volumeFromProfileMl(prof);
  if (!(volumeMl > 0) || !Number.isFinite(volumeMl)) return null;

  return {
    areaCm2: polygonAreaCm2(contourCm, 1),
    volumeMl,
    longAxisCm: prof.longAxisCm,
    baseSpanCm,
    contourCm,
  };
}

/**
 * Automatic end-systolic Left Atrial volume (ASE/EACVI method of discs) directly from the
 * acquired 2D/Color cine buffer on A4C or A2C. Repeat on both planes to derive biplane LA volume
 * and LAVI (mL/m²). Never reads ground truth.
 */
function measureAtrialContour(
  cine: CineBuffer,
  displayed: CineFrame | undefined,
  phaseMarks: PhaseMarks,
  displaySize: { width: number; height: number },
  settings: Pick<AcquisitionSettings, 'invertLR' | 'zoom'>,
  side: 'la' | 'ra',
): AutoLaVolumeResult {
  const right = side === 'ra';
  const target = right ? 'la AD' : 'la AI';
  if (!displayed || cine.length === 0) {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'Aún no hay cuadros adquiridos en el cine.',
    };
  }
  const mod = displayed.acquisition.modality;
  if (mod !== '2d' && (right || mod !== 'color')) {
    return {
      ok: false,
      reason: 'wrong-modality',
      message: right ? 'Adquiere la AD en una vista apical 2D sin color.' : 'Cambia a modo 2D (o Color) en vista apical (A4C o A2C) para medir el volumen de la AI.',
    };
  }

  // In an irregular rhythm each acquired beat has its own valve-opening time.
  const opening = (frame: CineFrame) => {
    const marks = frame.acquisition.phaseMarks ?? phaseMarks;
    return right ? marks.tricuspidOpen ?? marks.ejectionEnd : marks.mitralOpen;
  };
  // Prefer a frame at the held probe angle over a closer valve phase during the approach.
  const pick = (stationary: boolean) => {
    const matches = chamberCineRun(cine, displayed, stationary);
    return cine.findNearestPhaseOffsetMatching(opening, f => matches(f) && f.phase <= opening(f));
  };
  const held = pick(true);
  const esPick = held && held.distance <= MAX_PHASE_DIST ? held : pick(false);
  if (!esPick || esPick.distance > MAX_PHASE_DIST) {
    return {
      ok: false,
      reason: 'incomplete-cycle',
      message:
        right ? 'Adquiere un latido completo con la AD centrada y el techo visible.' : 'Deja correr al menos un latido completo en A4C o A2C para capturar la telesístole (AI máxima).',
    };
  }

  const esFrame = cine.select(esPick.offset);
  if (!esFrame) {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'No se pudo recuperar el cuadro de telesístole del cine.',
    };
  }

  const framing = checkSectorFraming(esFrame, side);
  if (framing) return { ok: false, ...framing };
  const ext = extractAtrialContour(esFrame.structure, esFrame.spec, side);
  if (!ext) {
    return {
      ok: false,
      reason: 'chamber-not-visible',
      message:
        'Centra ' + target + ' hasta ver todo el techo, las dos inserciones del anillo y el ventrículo en la misma vista apical.',
    };
  }

  const W = Math.max(64, displaySize.width);
  const H = Math.max(64, displaySize.height);
  const sectorH = isStripModality(mod) ? Math.round(H * 0.42) : H;
  const sector = computeSectorMapping(esFrame.spec, W, sectorH, settings.invertLR, settings.zoom);
  const contourPx = ext.contourCm.map((pt) => sectorCmToPixel(sector, pt));
  const cropped = checkDisplayFraming(contourPx, sector);
  if (cropped) return { ok: false, ...cropped };
  const interiorStructures = sampleInteriorStructures(esFrame, sector, contourPx);

  return {
    ok: true,
    volumeMl: ext.volumeMl,
    areaCm2: ext.areaCm2,
    longAxisCm: ext.longAxisCm,
    cutByDepth: false,
    offset: esPick.offset,
    frameId: esFrame.frameId,
    phase: esFrame.phase,
    timeS: esFrame.timeS,
    beatIndex: esFrame.beatIndex,
    rrS: esFrame.rrS,
    contourPx,
    sector,
    viewId: esFrame.analysis?.bestViewId ?? null,
    viewScore: esFrame.analysis?.score ?? null,
    gainScore: esFrame.analysis ? Math.round(esFrame.analysis.components.gain * 100) : null,
    borderContrast: contourContrast(esFrame, ext.contourCm),
    acquisition: esFrame.acquisition,
    interiorStructures,
  };
}

export function computeAutoLaVolume(
  cine: CineBuffer, displayed: CineFrame | undefined, marks: PhaseMarks,
  display: { width: number; height: number }, settings: Pick<AcquisitionSettings, 'invertLR' | 'zoom'>,
): AutoLaVolumeResult {
  return measureAtrialContour(cine, displayed, marks, display, settings, 'la');
}

export function computeAutoRaArea(
  cine: CineBuffer, displayed: CineFrame | undefined, marks: PhaseMarks,
  display: { width: number; height: number }, settings: Pick<AcquisitionSettings, 'invertLR' | 'zoom'>,
): AutoRaAreaResult {
  const res = measureAtrialContour(cine, displayed, marks, display, settings, 'ra');
  if (!res.ok) return res;
  const { volumeMl: _volumeMl, ...area } = res;
  return area;
}
