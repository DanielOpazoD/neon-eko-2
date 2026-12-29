import { Structure } from '@/simulator/anatomy/tissue';
import { respiratoryDepth } from '@/simulator/cardiac-cycle/respiration';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import { checkDisplayFraming } from './chamberFraming';
import { chamberCineRun } from './acquisitionPose';
import { isStripModality } from '@/simulator/renderer/modality';
import {
  computeSectorMapping,
  pixelToPolar,
  type SectorMapping,
} from '@/simulator/renderer/scanConvert';
import type { AcquisitionSettings, PolarFrameSpec } from '@/simulator/renderer/types';
import { sectorCmToPixel } from './autoVolume';

/**
 * Pure 2D polar Inferior Vena Cava (IVC) automatic lumen measurement (ASE/EACVI Right Heart 2025):
 *  - Locates the subcostal longitudinal IVC (`Structure.Ivc`), orients along its long axis toward
 *    the right atrium (`Structure.RaCavity`), and measures inner-edge to inner-edge perpendicular
 *    diameter 1–2 cm proximal to the IVC–RA junction (avoiding hepatic vein confluence).
 *  - Trims bright B-mode `VesselWall` echoes from `display` so the caliper measures the true
 *    blood lumen in both expiration (`ivc-diameter`) and sniff inspiration (`ivc-diameter-inspiration`).
 *  - Zero ground-truth or view-ID access.
 */

export type IvcMeasurementId = 'ivc-diameter' | 'ivc-diameter-inspiration';

export interface AutoIvcSuccess {
  ok: true;
  measurementId: IvcMeasurementId;
  respiration: FrameAcquisition['patient']['respiration'];
  valueCm: number;
  aPx: { x: number; y: number };
  bPx: { x: number; y: number };
  offset: number;
  frameId: number;
  phase: number;
  timeS: number;
  beatIndex: number;
  rrS: number;
  sector: SectorMapping;
  viewId: string | null;
  viewScore: number | null;
  gainScore: number | null;
  acquisition: FrameAcquisition;
  segmentStructures: number[];
  segmentEndsOutside: [number, number];
}

export interface AutoIvcFailure {
  ok: false;
  reason: 'no-frame' | 'wrong-modality' | 'not-ivc' | 'display-clipped';
  message: string;
}

export type AutoIvcResult = AutoIvcSuccess | AutoIvcFailure;

const BLOOD_SET = new Set<number>([
  Structure.LvCavity,
  Structure.RvCavity,
  Structure.LaCavity,
  Structure.RaCavity,
  Structure.Lvot,
  Structure.AorticRoot,
  Structure.AscendingAorta,
  Structure.Rvot,
  Structure.LaAppendage,
  Structure.RaAppendage,
  Structure.PulmonaryVein,
  Structure.CoronarySinus,
  Structure.DescendingAorta,
  Structure.PulmonaryArtery,
  Structure.Svc,
  Structure.Ivc,
  Structure.HepaticVein,
]);

interface PolarGrid {
  structure: Uint8Array;
  display?: Uint8ClampedArray;
  lines: number;
  samples: number;
  sectorRad: number;
  depthCm: number;
  dr: number;
  dth: number;
  sinTable: Float64Array;
  cosTable: Float64Array;
}

function makeGrid(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): PolarGrid {
  const { lines, samples, sectorRad, depthCm } = spec;
  const dr = depthCm / samples;
  const dth = sectorRad / lines;
  const sinTable = new Float64Array(lines);
  const cosTable = new Float64Array(lines);
  for (let li = 0; li < lines; li++) {
    const th = -0.5 * sectorRad + (li + 0.5) * dth;
    sinTable[li] = Math.sin(th);
    cosTable[li] = Math.cos(th);
  }
  return { structure, display, lines, samples, sectorRad, depthCm, dr, dth, sinTable, cosTable };
}

function polarIndexAtCm(g: PolarGrid, x: number, y: number): number {
  const r = Math.hypot(x, y);
  if (r <= 0 || r >= g.depthCm) return -1;
  const th = Math.atan2(x, y);
  const half = g.sectorRad / 2;
  if (th < -half || th > half) return -1;
  const li = Math.min(g.lines - 1, Math.max(0, Math.floor(((th + half) / g.sectorRad) * g.lines)));
  const si = Math.min(g.samples - 1, Math.max(0, Math.floor((r / g.depthCm) * g.samples)));
  return li * g.samples + si;
}

function sampleAtCm(g: PolarGrid, x: number, y: number): number {
  const idx = polarIndexAtCm(g, x, y);
  return idx >= 0 ? (g.structure[idx] ?? 0) : 0;
}

function sampleDisplayAtCm(g: PolarGrid, x: number, y: number): number {
  if (!g.display) return 0;
  const idx = polarIndexAtCm(g, x, y);
  return idx >= 0 ? (g.display[idx] ?? 0) : 0;
}

function isNonBloodTissue(st: number): boolean {
  return st !== Structure.None && !BLOOD_SET.has(st);
}

/**
 * Trim bright `Tissue.VesselWall` pixels from both ends of a `Structure.Ivc` run using the
 * rendered B-mode grayscale image (zero ground-truth access).
 */
function trimBrightIvcWalls(
  g: PolarGrid,
  ox: number,
  oy: number,
  px: number,
  py: number,
  s0: number,
  s1: number,
  stepCm = 0.02,
): { s0: number; s1: number } {
  if (!g.display || s1 - s0 < 0.25) return { s0, s1 };
  const midVals: number[] = [];
  const lo = s0 + (s1 - s0) * 0.28;
  const hi = s0 + (s1 - s0) * 0.72;
  for (let s = lo; s <= hi; s += 0.04) {
    midVals.push(sampleDisplayAtCm(g, ox + px * s, oy + py * s));
  }
  if (!midVals.length) return { s0, s1 };
  midVals.sort((a, b) => a - b);
  const medianBlood = midVals[Math.floor(midVals.length * 0.5)]!;
  // After pre-log rejection, partial-volume blood near the wall may still
  // exceed the old 48/255 floor. Require at least quarter-scale brightness
  // before trimming. Keep the adaptive threshold for gain and TGC.
  const thr = Math.max(64, Math.min(130, medianBlood + 34));
  // Smooth taper across collapsed inspiratory lumens (0.25..0.50 cm) eliminates step-function jump at 0.45 cm.
  const taper = Math.min(1, Math.max(0, (s1 - s0 - 0.25) / 0.25));
  const maxTrim = Math.min(0.28, (s1 - s0) * 0.35) * taper;

  let a = s0;
  const aLim = s0 + maxTrim;
  while (a + stepCm <= aLim + 1e-6 && sampleDisplayAtCm(g, ox + px * a, oy + py * a) >= thr) a += stepCm;
  let b = s1;
  const bLim = s1 - maxTrim;
  while (b - stepCm >= bLim - 1e-6 && sampleDisplayAtCm(g, ox + px * b, oy + py * b) >= thr) b -= stepCm;
  return b - a >= 0.15 ? { s0: a, s1: b } : { s0, s1 };
}

/**
 * Extract the perpendicular ASE subcostal IVC lumen diameter (1–2 cm proximal to the RA junction,
 * avoiding the hepatic vein confluence) directly from a 2D polar slice.
 */
export function extractIvcDiameter(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): { a: { x: number; y: number }; b: { x: number; y: number }; valueCm: number } | null {
  const { lines, samples } = spec;
  const total = lines * samples;
  if (structure.length < total || lines < 8 || samples < 16) return null;

  const g = makeGrid(structure, spec, display);

  // 1. Largest 4-connected component of Structure.Ivc (allows collapsed inspiratory IVC ≥ 0.45 cm²)
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let bestCells: number[] = [];
  let liverCount = 0;
  let raSx = 0,
    raSy = 0,
    raArea = 0;

  for (let idx = 0; idx < total; idx++) {
    const st = structure[idx]!;
    if (st === Structure.Liver) {
      liverCount++;
    } else if (st === Structure.RaCavity) {
      const li = Math.floor(idx / samples);
      const si = idx - li * samples;
      const r = (si + 0.5) * g.dr;
      const a = r * g.dr * g.dth;
      raSx += r * g.sinTable[li]! * a;
      raSy += r * g.cosTable[li]! * a;
      raArea += a;
    }
    if (visited[idx] || st !== Structure.Ivc) continue;
    let qH = 0;
    let qT = 0;
    queue[qT++] = idx;
    visited[idx] = 1;
    const comp: number[] = [];
    while (qH < qT) {
      const cur = queue[qH++]!;
      comp.push(cur);
      const li = Math.floor(cur / samples);
      const si = cur - li * samples;
      if (li > 0 && !visited[cur - samples] && structure[cur - samples] === Structure.Ivc) {
        visited[cur - samples] = 1;
        queue[qT++] = cur - samples;
      }
      if (li + 1 < lines && !visited[cur + samples] && structure[cur + samples] === Structure.Ivc) {
        visited[cur + samples] = 1;
        queue[qT++] = cur + samples;
      }
      if (si > 0 && !visited[cur - 1] && structure[cur - 1] === Structure.Ivc) {
        visited[cur - 1] = 1;
        queue[qT++] = cur - 1;
      }
      if (si + 1 < samples && !visited[cur + 1] && structure[cur + 1] === Structure.Ivc) {
        visited[cur + 1] = 1;
        queue[qT++] = cur + 1;
      }
    }
    if (comp.length > bestCells.length) bestCells = comp;
  }

  // Must see a meaningful longitudinal IVC segment alongside liver or right atrium
  if (bestCells.length < 30 || (liverCount < 60 && raArea < 0.8)) return null;

  let sx = 0,
    sy = 0,
    sa = 0;
  const pts: { x: number; y: number; li: number; si: number }[] = [];
  for (let k = 0; k < bestCells.length; k++) {
    const idx = bestCells[k]!;
    const li = Math.floor(idx / samples);
    const si = idx - li * samples;
    const r = (si + 0.5) * g.dr;
    const x = r * g.sinTable[li]!;
    const y = r * g.cosTable[li]!;
    const a = r * g.dr * g.dth;
    pts.push({ x, y, li, si });
    sx += x * a;
    sy += y * a;
    sa += a;
  }
  if (sa < 0.45) return null;
  const cx = sx / sa;
  const cy = sy / sa;

  // 2. Principal axis of IVC oriented toward RA cavity (or rightward if RA is out of frame)
  let sxx = 0,
    sxy = 0,
    syy = 0;
  for (const p of pts) {
    const dx = p.x - cx;
    const dy = p.y - cy;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  let ux = Math.cos(ang);
  let uy = Math.sin(ang);
  const dirX = raArea > 0.5 ? raSx / raArea - cx : 1;
  const dirY = raArea > 0.5 ? raSy / raArea - cy : 0;
  if (ux * dirX + uy * dirY < 0) {
    ux = -ux;
    uy = -uy;
  }
  // Perpendicular axis oriented shallow -> deep (py > 0)
  let px = -uy;
  let py = ux;
  if (py < 0) {
    px = -px;
    py = -py;
  }

  let tMin = Infinity,
    tMax = -Infinity,
    sMinAll = Infinity,
    sMaxAll = -Infinity;
  for (const p of pts) {
    const t = (p.x - cx) * ux + (p.y - cy) * uy;
    const s = (p.x - cx) * px + (p.y - cy) * py;
    if (t < tMin) tMin = t;
    if (t > tMax) tMax = t;
    if (s < sMinAll) sMinAll = s;
    if (s > sMaxAll) sMaxAll = s;
  }
  const spanT = tMax - tMin;
  const spanS = sMaxAll - sMinAll;
  // Require longitudinal view of IVC (reject cross-sectional short-axis blobs)
  if (spanT < 2.2 || spanT / Math.max(0.3, spanS) < 1.35) return null;

  // 3. Locate IVC-RA junction along uIvc (`tMax` of IVC component toward RA) and hepatic vein confluence
  let hvTMin = Infinity;
  let hvTMax = -Infinity;
  let hvCount = 0;
  for (let li = 0; li < lines; li++) {
    const base = li * samples;
    for (let si = 0; si < samples; si++) {
      if (structure[base + si] !== Structure.HepaticVein) continue;
      const r = (si + 0.5) * g.dr;
      const x = r * g.sinTable[li]!;
      const y = r * g.cosTable[li]!;
      const t = (x - cx) * ux + (y - cy) * uy;
      if (t < hvTMin) hvTMin = t;
      if (t > hvTMax) hvTMax = t;
      hvCount++;
    }
  }

  // ASE 2025 station: 1.5 cm proximal (caudal) to IVC-RA junction (`tMax`), clear of hepatic vein ostium
  const tTarget = Math.max(tMin + 0.6, tMax - 1.7);
  const tLo = Math.max(tMin + 0.45, tMax - 2.5);
  const tHi = tMax - 0.9;
  if (tHi < tLo) return null;

  const stepCm = 0.02;
  let best: {
    a: { x: number; y: number };
    b: { x: number; y: number };
    valueCm: number;
    score: number;
  } | null = null;

  for (let t = tLo; t <= tHi; t += 0.1) {
    const ox = cx + ux * t;
    const oy = cy + uy * t;

    // Find contiguous Structure.Ivc runs along perpendicular ray
    const runs: { s0: number; s1: number }[] = [];
    let inRun = false;
    let rStart = 0;
    for (let s = -2.6; s <= 2.6; s += stepCm) {
      const st = sampleAtCm(g, ox + px * s, oy + py * s);
      if (st === Structure.Ivc) {
        if (!inRun) {
          inRun = true;
          rStart = s;
        }
      } else if (inRun) {
        runs.push({ s0: rStart, s1: s - stepCm });
        inRun = false;
      }
    }
    if (inRun) runs.push({ s0: rStart, s1: 2.6 });
    if (!runs.length) continue;

    // Pick run closest to vessel centerline (s = 0)
    let run = runs[0]!;
    let bestD = Math.abs(0.5 * (run.s0 + run.s1));
    for (const r of runs) {
      const d = Math.abs(0.5 * (r.s0 + r.s1));
      if (d < bestD) {
        bestD = d;
        run = r;
      }
    }

    // Both outside walls must be solid tissue (Liver/Diaphragm/Mediastinum — NOT HepaticVein or RA blood!)
    const antOut = sampleAtCm(g, ox + px * (run.s0 - 0.16), oy + py * (run.s0 - 0.16));
    const postOut = sampleAtCm(g, ox + px * (run.s1 + 0.16), oy + py * (run.s1 + 0.16));
    if (!isNonBloodTissue(antOut) || !isNonBloodTissue(postOut)) continue;

    // Trim bright vessel wall echoes so caliper sits strictly inner-edge to inner-edge
    const trimmed = trimBrightIvcWalls(g, ox, oy, px, py, run.s0, run.s1, stepCm);
    const len = trimmed.s1 - trimmed.s0;
    if (len < 0.15 || len > 4.2) continue;

    // Mild penalty if right inside the hepatic vein axial band so we prefer clean parallel IVC walls
    const inHvBand = hvCount >= 8 && t >= hvTMin - 0.35 && t <= hvTMax + 0.35;
    const score = -Math.abs(t - tTarget) * 1.4 - (inHvBand ? 1.5 : 0);
    if (!best || score > best.score) {
      best = {
        a: { x: ox + px * trimmed.s0, y: oy + py * trimmed.s0 },
        b: { x: ox + px * trimmed.s1, y: oy + py * trimmed.s1 },
        valueCm: len,
        score,
      };
    }
  }

  if (!best) return null;
  // The hepatic segment curves beyond the tributary. Its global principal axis identifies a
  // longitudinal section, but the two adjacent wall midpoints determine the local perpendicular.
  const mx = (best.a.x + best.b.x) / 2,
    my = (best.a.y + best.b.y) / 2;
  function crossSection(x: number, y: number, nx: number, ny: number) {
    if (sampleAtCm(g, x, y) !== Structure.Ivc) return null;
    let lo = 0,
      hi = 0;
    while (
      lo > -4 &&
      sampleAtCm(g, x + (lo - stepCm) * nx, y + (lo - stepCm) * ny) === Structure.Ivc
    )
      lo -= stepCm;
    while (
      hi < 4 &&
      sampleAtCm(g, x + (hi + stepCm) * nx, y + (hi + stepCm) * ny) === Structure.Ivc
    )
      hi += stepCm;
    if (
      !isNonBloodTissue(sampleAtCm(g, x + (lo - 0.16) * nx, y + (lo - 0.16) * ny)) ||
      !isNonBloodTissue(sampleAtCm(g, x + (hi + 0.16) * nx, y + (hi + 0.16) * ny))
    )
      return null;
    return { lo, hi };
  }
  const mids: { off: number; s: number }[] = [];
  for (const off of [-0.7, -0.45, -0.25, 0.25, 0.45, 0.7]) {
    const edges = crossSection(mx + off * ux, my + off * uy, px, py);
    if (edges) mids.push({ off, s: (edges.lo + edges.hi) / 2 });
  }
  if (mids.length < 3 || !mids.some((m) => m.off < 0) || !mids.some((m) => m.off > 0)) return best;
  const avg = mids.reduce((v, m) => v + m.off, 0) / mids.length;
  const slope =
    mids.reduce((v, m) => v + (m.off - avg) * m.s, 0) /
    mids.reduce((v, m) => v + (m.off - avg) ** 2, 0);
  const norm = Math.hypot(1, slope),
    nx = (px - slope * ux) / norm,
    ny = (py - slope * uy) / norm;
  const edges = crossSection(mx, my, nx, ny);
  if (!edges) return best;
  const { s0, s1 } = trimBrightIvcWalls(g, mx, my, nx, ny, edges.lo, edges.hi, stepCm);
  if (s1 - s0 < 0.15 || s1 - s0 > 4.2) return best;
  return {
    a: { x: mx + nx * s0, y: my + ny * s0 },
    b: { x: mx + nx * s1, y: my + ny * s1 },
    valueCm: s1 - s0,
  };
}

/**
 * Physical-cm outward probe steps beyond an IVC caliper endpoint to clear `Structure.Ivc`'s
 * `0.12 cm` vessel wall plus axial PSF bloom, scaled by the measured segment length `lenCm`
 * so dilated IVCs reach up to `0.34 cm` while short calipers on collapsed sub-centimeter
 * inspiratory IVCs (`lenCm = 0.24–0.34 cm -> 0.15 cm`) stay inside `Structure.Ivc` and warn.
 */
export function ivcProbeStepsCm(lenCm: number): number[] {
  const maxReachCm = Math.min(0.34, Math.max(0.15, 0.28 * lenCm));
  const steps: number[] = [];
  for (const cm of [0.1, 0.16, 0.24]) {
    if (cm < maxReachCm - 0.015) steps.push(cm);
  }
  steps.push(maxReachCm);
  return steps;
}

function sampleSegmentOnFrame(
  cf: CineFrame,
  sector: SectorMapping,
  aPx: { x: number; y: number },
  bPx: { x: number; y: number },
): { along: number[]; ends: [number, number] } {
  const p = cf.spec;
  const atPx = (x: number, y: number): number => {
    const { rCm, thetaRad } = pixelToPolar(sector, x, y);
    if (rCm < 0 || rCm > p.depthCm || Math.abs(thetaRad) > p.sectorRad / 2) return 0;
    const li = Math.min(
      p.lines - 1,
      Math.max(0, Math.floor(((thetaRad + p.sectorRad / 2) / p.sectorRad) * p.lines)),
    );
    const si = Math.min(p.samples - 1, Math.max(0, Math.floor((rCm / p.depthCm) * p.samples)));
    return cf.structure[li * p.samples + si] ?? 0;
  };
  const n = 24;
  const along: number[] = [];
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) / n;
    along.push(atPx(aPx.x + (bPx.x - aPx.x) * t, aPx.y + (bPx.y - aPx.y) * t));
  }
  const dx = bPx.x - aPx.x;
  const dy = bPx.y - aPx.y;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const pxPerCm = sector.pxPerCm || 1;
  const steps = ivcProbeStepsCm(len / pxPerCm);
  const probeBeyond = (x: number, y: number, dirX: number, dirY: number): number => {
    let last = Structure.None;
    for (const cm of steps) {
      const s = atPx(x + dirX * cm * pxPerCm, y + dirY * cm * pxPerCm);
      if (s !== Structure.Ivc && s !== Structure.None) return s;
      last = s;
    }
    return last;
  };
  return {
    along,
    ends: [probeBeyond(aPx.x, aPx.y, -ux, -uy), probeBeyond(bPx.x, bPx.y, ux, uy)],
  };
}

export const FREE_BREATHING_EXPIRATORY_DEPTH_MAX = 0.2;
const FREE_BREATHING_EXPIRATORY_NADIR_MAX = 0.15;
export const FREE_BREATHING_INSPIRATORY_DEPTH_MIN = 0.5;

// Use repeatable inner-wall positions near the largest expiratory or smallest sniff diameter.
// Keeping the second extreme suppresses a single speckle or segmentation outlier.
function respiratoryIvcSample(cine: CineBuffer, reference: CineFrame) {
  const inRun = chamberCineRun(cine, reference);
  const respiration = reference.acquisition.patient.respiration;
  if (respiration === 'free-breathing') {
    const runFrames: CineFrame[] = [];
    for (let offset = 1 - cine.length; offset <= 0; offset++) {
      const f = cine.select(offset)!;
      if (f.timeS <= reference.timeS && f.acquisition.patient.respiration === respiration && inRun(f)) {
        runFrames.push(f);
      }
    }
    const expFrames = runFrames.filter(
      (f) => respiratoryDepth(f.timeS) <= FREE_BREATHING_EXPIRATORY_DEPTH_MAX,
    );
    const hasExpiratoryNadir = expFrames.some(
      (f) => respiratoryDepth(f.timeS) <= FREE_BREATHING_EXPIRATORY_NADIR_MAX,
    );
    if (runFrames.length < 5 || expFrames.length < 2 || !hasExpiratoryNadir) return null;

    // Sample the full available cine run (ensuring expiratory frames are well represented)
    // so an inspiratory reference frame still recovers the true end-expiratory IVC diameter.
    const toSample = new Map<number, CineFrame>();
    const addEvenly = (pool: readonly CineFrame[], maxCount: number) => {
      if (pool.length <= maxCount) {
        for (const f of pool) toSample.set(f.frameId, f);
        return;
      }
      for (let i = 0; i < maxCount; i++) {
        const idx = Math.round((i * (pool.length - 1)) / (maxCount - 1));
        const f = pool[idx]!;
        toSample.set(f.frameId, f);
      }
    };
    addEvenly(runFrames, 16);
    addEvenly(expFrames, 12);

    const candidates: { frame: CineFrame; edges: NonNullable<ReturnType<typeof extractIvcDiameter>> }[] = [];
    const expCandidates: { frame: CineFrame; edges: NonNullable<ReturnType<typeof extractIvcDiameter>> }[] = [];
    for (const frame of toSample.values()) {
      const edges = extractIvcDiameter(frame.structure, frame.spec, frame.display);
      if (!edges) continue;
      const item = { frame, edges };
      candidates.push(item);
      if (respiratoryDepth(frame.timeS) <= FREE_BREATHING_EXPIRATORY_DEPTH_MAX) {
        expCandidates.push(item);
      }
    }
    if (
      candidates.length < 5 ||
      expCandidates.length < 2 ||
      !expCandidates.some((c) => respiratoryDepth(c.frame.timeS) <= FREE_BREATHING_EXPIRATORY_NADIR_MAX)
    ) {
      return null;
    }
    expCandidates.sort((a, b) => a.edges.valueCm - b.edges.valueCm);
    return expCandidates[Math.max(0, expCandidates.length - 2)]!;
  }
  const sampled = new Set<number>();
  const candidates = [];
  for (let bin = 0; bin < 8; bin++) {
    const hit = cine.findNearestPhaseOffsetMatching(bin / 8, (f) =>
      f.timeS <= reference.timeS && f.timeS >= reference.timeS - 1.2 * reference.rrS &&
      f.acquisition.patient.respiration === respiration && inRun(f));
    if (!hit || hit.distance > 0.085) continue;
    const frame = cine.select(hit.offset)!;
    if (sampled.has(frame.frameId)) continue;
    sampled.add(frame.frameId);
    const edges = extractIvcDiameter(frame.structure, frame.spec, frame.display);
    if (edges) candidates.push({ frame, edges });
  }
  if (candidates.length < 5) return null;
  candidates.sort((a, b) => a.edges.valueCm - b.edges.valueCm);
  return candidates[respiration === 'inspiration' ? 1 : candidates.length - 2]!;
}

/**
 * Automatic 2D subcostal IVC lumen measurement from the displayed cine frame. Automatically
 * commits `ivc-diameter-inspiration` during sniff inspiration and `ivc-diameter` otherwise.
 */
export function computeAutoIvc(
  cine: CineBuffer,
  displayed: CineFrame | undefined,
  displaySize: { width: number; height: number },
  settings: Pick<AcquisitionSettings, 'invertLR' | 'zoom'>,
  respiratoryCine = false,
): AutoIvcResult {
  let cf = displayed ?? cine.newest;
  if (!cf || cine.length === 0) {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'Aún no hay cuadros adquiridos en el cine.',
    };
  }
  const mod = cf.acquisition.modality;
  if (mod !== '2d' && mod !== 'color') {
    return {
      ok: false,
      reason: 'wrong-modality',
      message: 'Cambia a modo 2D (o Color) en vista subcostal VCI para medir automáticamente la cava.',
    };
  }

  const sample = respiratoryCine ? respiratoryIvcSample(cine, cf) : null;
  if (respiratoryCine && !sample) return {
    ok: false, reason: 'no-frame',
    message: cf.acquisition.patient.respiration === 'free-breathing'
      ? 'Se necesita cubrir la fase espiratoria del ciclo respiratorio con la cava visible y la sonda estable.'
      : 'Se necesita un ciclo de cava visible con la sonda y la fase respiratoria estables.',
  };
  if (sample) cf = sample.frame;
  const ext = sample?.edges ?? extractIvcDiameter(cf.structure, cf.spec, cf.display);
  if (!ext) {
    return {
      ok: false,
      reason: 'not-ivc',
      message:
        'No se identifica la vena cava inferior en eje largo; adquiere la vista subcostal VCI mostrando hígado y desembocadura en AD.',
    };
  }

  const W = Math.max(64, displaySize.width);
  const H = Math.max(64, displaySize.height);
  const sectorH = isStripModality(mod) ? Math.round(H * 0.42) : H;
  const sector = computeSectorMapping(cf.spec, W, sectorH, settings.invertLR, settings.zoom);
  const aPx = sectorCmToPixel(sector, ext.a);
  const bPx = sectorCmToPixel(sector, ext.b);
  const cropped = checkDisplayFraming([aPx, bPx], sector);
  if (cropped) return { ok: false, ...cropped };
  const sampled = sampleSegmentOnFrame(cf, sector, aPx, bPx);
  const respiration = cf.acquisition.patient.respiration;
  const freeBreathDepth =
    respiration === 'free-breathing' && !respiratoryCine ? respiratoryDepth(cf.timeS) : null;
  if (
    freeBreathDepth !== null &&
    freeBreathDepth > FREE_BREATHING_EXPIRATORY_DEPTH_MAX &&
    freeBreathDepth < FREE_BREATHING_INSPIRATORY_DEPTH_MIN
  ) {
    return {
      ok: false,
      reason: 'no-frame',
      message:
        'Cuadro en fase respiratoria intermedia; espera al final de la espiración o al pico inspiratorio para medir la VCI en respiración libre.',
    };
  }
  const measurementId: IvcMeasurementId =
    respiration === 'inspiration' ||
    (freeBreathDepth !== null && freeBreathDepth >= FREE_BREATHING_INSPIRATORY_DEPTH_MIN)
      ? 'ivc-diameter-inspiration'
      : 'ivc-diameter';

  const found = cine.findFrameOffset(cf.frameId);
  return {
    ok: true,
    measurementId,
    respiration,
    valueCm: ext.valueCm,
    aPx,
    bPx,
    offset: found?.offset ?? 0,
    frameId: cf.frameId,
    phase: cf.phase,
    timeS: cf.timeS,
    beatIndex: cf.beatIndex,
    rrS: cf.rrS,
    sector,
    viewId: cf.analysis?.bestViewId ?? null,
    viewScore: cf.analysis?.score ?? null,
    gainScore: cf.analysis ? Math.round(cf.analysis.components.gain * 100) : null,
    acquisition: cf.acquisition,
    segmentStructures: sampled.along,
    segmentEndsOutside: sampled.ends,
  };
}
