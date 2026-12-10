import { endocardialBoundary } from './endocardialBoundary';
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
  if (side === 'ra') {
    // A closed tricuspid leaflet can sag well below its hinge in a dilated chamber.
    // Prefer the actual fibrous insertions. A single visible ring fragment does
    // not define a plane, so keep the endocardial inflow boundary in that case.
    const ring: typeof pts = [];
    for (let li = 0; li < lines; li++) for (let si = 0; si < samples; si++) {
      if (structure[li * samples + si] !== Structure.TricuspidAnnulus) continue;
      const r = (si + 0.5) * dr;
      ring.push({ x: r * sinTable[li]!, y: r * cosTable[li]!, li, si });
    }
    let widest = 0;
    let pair: [typeof pts[number], typeof pts[number]] | undefined;
    for (const a of ring) for (const b of ring) {
      const span = Math.hypot(b.x-a.x, b.y-a.y);
      if (span > widest) { widest = span; pair = [a,b]; }
    }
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
        basePts.length = 0;
        basePts.push(edges[0]!.p, edges[1]!.p);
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

  const bx = 0.5 * (h1.x + h2.x);
  const by = 0.5 * (h1.y + h2.y);

  // 3. Locate the LA roof (posterior dome) as the LaCavity point farthest from the mitral midpoint
  let roof = pts[0]!;
  let longAxisCm = -1;
  let bestRoof = -Infinity;
  const normalY = Math.abs(h2.x - h1.x) / baseSpanCm;
  const normalX = -(h2.y - h1.y) * Math.sign(h2.x - h1.x) / baseSpanCm;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i]!;
    const d = Math.hypot(p.x - bx, p.y - by);
    // The RA roof lies opposite the tricuspid midpoint. The farthest corner of a
    // broad or asymmetric atrium can point sideways even with a well-exposed roof.
    const axial = (p.x - bx) * normalX + (p.y - by) * normalY;
    const lateral = Math.abs((p.x - bx) * normalY - (p.y - by) * normalX);
    const rank = side === 'ra' ? axial - 0.20 * lateral : d;
    if (rank > bestRoof) {
      bestRoof = rank;
      longAxisCm = d;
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

  // The native polar samples can be much narrower in depth than across adjacent rays.
  // Keep both smoothing and simplification inside a fraction of the narrowest cell at the annulus.
  const edgeTolerance = 0.20 * Math.min(dr, Math.min(Math.hypot(h1.x, h1.y), Math.hypot(h2.x, h2.y)) * dth);
  const contourCm = endocardialBoundary(bestCells, lines, samples, dth, dr, [h1, h2], roof, edgeTolerance);
  const prof = discProfileFromContour(contourCm, 1);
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
  if (mod !== '2d' && mod !== 'color') {
    return {
      ok: false,
      reason: 'wrong-modality',
      message: right ? 'Adquiere la AD en una vista apical 2D o Color.' : 'Cambia a modo 2D (o Color) en vista apical (A4C o A2C) para medir el volumen de la AI.',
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
