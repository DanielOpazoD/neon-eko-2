import { chamberCineRun, sameCineProbePosition } from './acquisitionPose';
import { assessLvotSweep, type LvotSweep } from './lvotSweep';
import { Structure } from '@/simulator/anatomy/tissue';
import { PLAX_EDD_Z_CM } from '@/simulator/hemodynamics/groundTruth';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import type { FrameAcquisition, PhaseMarks } from '@/simulator/core/protocol';
import { checkDisplayFraming } from './chamberFraming';
import { isStripModality } from '@/simulator/renderer/modality';
import {
  computeSectorMapping,
  pixelToPolar,
  type SectorMapping,
} from '@/simulator/renderer/scanConvert';
import type { AcquisitionSettings, PolarFrameSpec } from '@/simulator/renderer/types';
import { sectorCmToPixel } from './autoVolume';
import { inPhaseWindow } from './phaseWindow';

/**
 * Pure 2D polar Parasternal Long-Axis (PLAX) automatic linear measurements (ASE/EACVI 2015/2019):
 *  - End-Diastole (ED): IVSd (`ivsd`), LVEDD (`lv-edd`), LVPWd (`lvpwd`), Aortic Root Sinuses (`aortic-root`)
 *  - Mid-Systole: LVOT diameter (`lvot-diameter`, ~0.5 cm proximal to aortic annulus, inner-to-inner)
 *  - End-Systole (ES): LVESD (`lv-esd`), LA anteroposterior diameter (`la-ap`)
 *
 * Reads strictly from the acquired 2D/Color polar `structure` and `display` frames in the cine buffer —
 * zero ground-truth access. All returned calipers are editable on their frozen frames.
 */

export type PlaxMeasurementId =
  | 'ivsd'
  | 'lv-edd'
  | 'lvpwd'
  | 'lv-esd'
  | 'lvot-diameter'
  | 'aortic-root'
  | 'la-ap';

export type PlaxPhaseBucket = 'ed' | 'mid-systole' | 'es';

export interface AutoPlaxCaliper {
  measurementId: PlaxMeasurementId;
  phaseBucket: PlaxPhaseBucket;
  valueCm: number;
  /** Caliper endpoints in display pixel coordinates for `sector`. */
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
  /** Sampled structures along the caliper and 3 px beyond each end for exact technique evaluation. */
  segmentStructures: number[];
  segmentEndsOutside: [number, number];
}

export interface AutoPlaxSuccess {
  ok: true;
  calipers: AutoPlaxCaliper[];
  edFrameId: number;
  midSysFrameId: number | null;
  esFrameId: number | null;
  edOffset: number;
  aorticRootClipped?: boolean;
  aorticRootClipSide?: -1 | 1;
  lvotLimit?: LvotLimit;
  lvotSweep?: LvotSweep;
}

export interface AutoPlaxFailure {
  ok: false;
  reason: 'no-frame' | 'wrong-modality' | 'incomplete-cycle' | 'not-plax' | 'no-calipers' | 'display-clipped';
  message: string;
}

export type AutoPlaxResult = AutoPlaxSuccess | AutoPlaxFailure;

const SEPTAL_WALL_SET = new Set<number>([Structure.LvWallSeptal, Structure.LvWallAnterior]);
const POSTERIOR_WALL_SET = new Set<number>([Structure.LvWallInferior, Structure.LvWallLateral]);
const LV_CAVITY_RUN_SET = new Set<number>([
  Structure.LvCavity,
  Structure.Chordae,
  Structure.PapillaryMuscle,
]);
const MITRAL_SET = new Set<number>([Structure.MitralAnterior, Structure.MitralPosterior]);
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
]);

const MAX_PHASE_DIST = 0.1;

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

interface CmPoint {
  x: number;
  y: number;
}

interface CmSegment {
  a: CmPoint;
  b: CmPoint;
  lengthCm: number;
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

/** Sample structure id at un-inverted sector cm coordinates `(x, y)`. */
function sampleAtCm(g: PolarGrid, x: number, y: number): number {
  const idx = polarIndexAtCm(g, x, y);
  return idx >= 0 ? (g.structure[idx] ?? 0) : 0;
}

/** Sample B-mode grayscale brightness (0..255) at un-inverted sector cm coordinates `(x, y)`. */
function sampleDisplayAtCm(g: PolarGrid, x: number, y: number): number {
  if (!g.display) return 0;
  const idx = polarIndexAtCm(g, x, y);
  return idx >= 0 ? (g.display[idx] ?? 0) : 0;
}

function collectPoints(
  g: PolarGrid,
  match: (s: number) => boolean,
): { pts: CmPoint[]; cx: number; cy: number; areaCm2: number } {
  const pts: CmPoint[] = [];
  let sx = 0,
    sy = 0,
    sa = 0;
  for (let li = 0; li < g.lines; li++) {
    const sn = g.sinTable[li]!;
    const cs = g.cosTable[li]!;
    const base = li * g.samples;
    for (let si = 0; si < g.samples; si++) {
      if (!match(g.structure[base + si]!)) continue;
      const r = (si + 0.5) * g.dr;
      const x = r * sn;
      const y = r * cs;
      const a = r * g.dr * g.dth;
      pts.push({ x, y });
      sx += x * a;
      sy += y * a;
      sa += a;
    }
  }
  return {
    pts,
    cx: sa > 0 ? sx / sa : 0,
    cy: sa > 0 ? sy / sa : 0,
    areaCm2: sa,
  };
}

/** Unit vector perpendicular to `(ux, uy)` oriented shallow → deep (`py > 0`). */
function perpDown(ux: number, uy: number): { px: number; py: number } {
  let px = -uy;
  let py = ux;
  if (py < 0) {
    px = -px;
    py = -py;
  }
  return { px, py };
}

/** Find all contiguous runs along a ray `origin + s * dir` matching `pred` for `s ∈ [sMin, sMax]`. */
function rayRuns(
  g: PolarGrid,
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  sMin: number,
  sMax: number,
  stepCm: number,
  pred: (st: number, disp: number) => boolean,
): { s0: number; s1: number }[] {
  const runs: { s0: number; s1: number }[] = [];
  let inRun = false;
  let runStart = 0;
  for (let s = sMin; s <= sMax; s += stepCm) {
    const x = ox + dx * s;
    const y = oy + dy * s;
    const idx = polarIndexAtCm(g, x, y);
    const st = idx >= 0 ? (g.structure[idx] ?? 0) : 0;
    const disp = idx >= 0 && g.display ? (g.display[idx] ?? 0) : 0;
    if (pred(st, disp)) {
      if (!inRun) {
        inRun = true;
        runStart = s;
      }
    } else if (inRun) {
      runs.push({ s0: runStart, s1: s - stepCm });
      inRun = false;
    }
  }
  if (inRun) runs.push({ s0: runStart, s1: sMax });
  return runs;
}

function segFromRay(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  s0: number,
  s1: number,
): CmSegment {
  const a = { x: ox + dx * s0, y: oy + dy * s0 };
  const b = { x: ox + dx * s1, y: oy + dy * s1 };
  return { a, b, lengthCm: Math.abs(s1 - s0) };
}

function isTissue(st: number): boolean {
  return st !== Structure.None && !BLOOD_SET.has(st);
}

/** Estimate the B-mode lumen/vessel-wall brightness cutoff from interior lumen blood cells. */
function estimateWallBrightnessThreshold(
  g: PolarGrid,
  ox: number,
  oy: number,
  px: number,
  py: number,
  s0: number,
  s1: number,
): number {
  if (!g.display) return 256;
  const midVals: number[] = [];
  const lo = s0 + (s1 - s0) * 0.25;
  const hi = s0 + (s1 - s0) * 0.75;
  for (let s = lo; s <= hi; s += 0.05) {
    midVals.push(sampleDisplayAtCm(g, ox + px * s, oy + py * s));
  }
  if (!midVals.length) return 90;
  midVals.sort((a, b) => a - b);
  const medianBlood = midVals[Math.floor(midVals.length * 0.5)]!;
  return Math.max(55, Math.min(135, medianBlood + 38));
}

/**
 * Trim bright fibrous/vessel-wall echoes (`Structure.AorticRoot` with `Tissue.VesselWall` shares
 * the `AorticRoot` structure id with blood lumen) from both ends of a blood-lumen run so inner-edge
 * to inner-edge diameters exclude the ~2.5 mm aortic walls cleanly.
 */
function trimBrightVesselWall(
  g: PolarGrid,
  ox: number,
  oy: number,
  px: number,
  py: number,
  s0: number,
  s1: number,
  maxTrimCm = 0.34,
  stepCm = 0.02,
): { s0: number; s1: number } {
  if (!g.display || s1 - s0 < 1.0) return { s0, s1 };
  const thr = estimateWallBrightnessThreshold(g, ox, oy, px, py, s0, s1);
  let a = s0;
  const aLimit = Math.min(s1 - 0.8, s0 + maxTrimCm);
  while (a < aLimit && sampleDisplayAtCm(g, ox + px * a, oy + py * a) >= thr) {
    a += stepCm;
  }
  let b = s1;
  const bLimit = Math.max(a + 0.8, s1 - maxTrimCm);
  while (b > bLimit && sampleDisplayAtCm(g, ox + px * b, oy + py * b) >= thr) {
    b -= stepCm;
  }
  return { s0: a, s1: b };
}

/**
 * Verify PLAX-like long-axis geometry strictly from the 2D polar structure map (zero view-ID cheating):
 * LV cavity, LA cavity, and aortic root/LVOT must all be visible with LV lateral to the LA/Ao base
 * and the aortic root anterior (shallower) to the left atrium. Uses anatomical chamber centroids for
 * axes so spherical dilated ventricles (HFrEF) and stubby aortic roots never suffer PCA 90° flips.
 */
export function detectPlaxFrameAxes(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): {
  grid: PolarGrid;
  lv: { cx: number; cy: number; areaCm2: number; pts: CmPoint[] };
  la: { cx: number; cy: number; areaCm2: number; pts: CmPoint[] };
  ao: { cx: number; cy: number; areaCm2: number; pts: CmPoint[] };
  ascAo: { cx: number; cy: number; areaCm2: number; pts: CmPoint[] };
  lvot: { cx: number; cy: number; areaCm2: number; pts: CmPoint[] };
  mv: { cx: number; cy: number; areaCm2: number; pts: CmPoint[] };
  uLv: { ux: number; uy: number };
  pLv: { px: number; py: number };
  uAo: { ux: number; uy: number };
  pAo: { px: number; py: number };
} | null {
  const g = makeGrid(structure, spec, display);
  const lv = collectPoints(g, (s) => s === Structure.LvCavity || s === Structure.Chordae);
  const la = collectPoints(g, (s) => s === Structure.LaCavity);
  const ao = collectPoints(g, (s) => s === Structure.AorticRoot);
  const ascAo = collectPoints(g, (s) => s === Structure.AscendingAorta);
  const lvot = collectPoints(g, (s) => s === Structure.Lvot);
  const mv = collectPoints(g, (s) => MITRAL_SET.has(s));

  if (lv.areaCm2 < 4.0 || la.areaCm2 < 1.5 || ao.areaCm2 + lvot.areaCm2 < 0.8) return null;

  const aoRefX = ao.areaCm2 > 0.3 ? ao.cx : lvot.cx;
  const aoRefY = ao.areaCm2 > 0.3 ? ao.cy : lvot.cy;
  // In PLAX, aortic root sits anteriorly (shallower) over the posterior left atrium
  if (la.cy - aoRefY < 0.5) return null;

  // LV and LA must be separated predominantly laterally (rejects apical A4C/A2C/A5C/A3C where LV is shallow of LA)
  const lvToLaX = la.cx - lv.cx;
  const lvToLaY = la.cy - lv.cy;
  const lvToLaDist = Math.hypot(lvToLaX, lvToLaY);
  if (lvToLaDist < 1.8 || Math.abs(lvToLaX) / lvToLaDist < 0.5) return null;

  // Aortic root and LA must lie on the same basal side of LV
  const lvToAoX = aoRefX - lv.cx;
  if (lvToAoX * lvToLaX <= 0) return null;

  // Anatomical LV long axis: from LV cavity centroid toward the mitral/LVOT basal midpoint
  const baseAnchorX =
    lvot.areaCm2 > 0.2 ? 0.5 * (la.cx + lvot.cx) : 0.55 * la.cx + 0.45 * aoRefX;
  const baseAnchorY =
    lvot.areaCm2 > 0.2 ? 0.5 * (la.cy + lvot.cy) : 0.55 * la.cy + 0.45 * aoRefY;
  const lvDx = baseAnchorX - lv.cx;
  const lvDy = baseAnchorY - lv.cy;
  const lvNorm = Math.hypot(lvDx, lvDy);
  if (lvNorm < 1.0) return null;
  const uLv = { ux: lvDx / lvNorm, uy: lvDy / lvNorm };
  const pLv = perpDown(uLv.ux, uLv.uy);

  // Anatomical aortic root / LVOT centerline: LVOT -> AorticRoot (-> AscendingAorta), immune to stubby-root PCA flips
  let aoDx = 0;
  let aoDy = 0;
  if (ao.areaCm2 > 0.25 && lvot.areaCm2 > 0.15) {
    const dx = ao.cx - lvot.cx;
    const dy = ao.cy - lvot.cy;
    const n = Math.hypot(dx, dy);
    if (n > 0.25) {
      aoDx += (dx / n) * 2.0;
      aoDy += (dy / n) * 2.0;
    }
  }
  if (ascAo.areaCm2 > 0.25 && ao.areaCm2 > 0.25) {
    const dx = ascAo.cx - ao.cx;
    const dy = ascAo.cy - ao.cy;
    const n = Math.hypot(dx, dy);
    if (n > 0.25) {
      aoDx += dx / n;
      aoDy += dy / n;
    }
  }
  const aoNorm = Math.hypot(aoDx, aoDy);
  const uAo = aoNorm > 0.2 ? { ux: aoDx / aoNorm, uy: aoDy / aoNorm } : uLv;
  const pAo = perpDown(uAo.ux, uAo.uy);

  return { grid: g, lv, la, ao, ascAo, lvot, mv, uLv, pLv, uAo, pAo };
}

export interface PlaxLvTransectResult {
  ivsd?: CmSegment;
  cavity?: CmSegment;
  lvpwd?: CmSegment;
  /** ED reference for the perpendicular and basal measurement level in systole. */
  transect?: {
    ox: number;
    oy: number;
    /** Position of the visible ED mitral ring projected along the ventricular long axis (cm). */
    edAnnulusCm?: number;
    uLv: { ux: number; uy: number };
    pLv: { px: number; py: number };
  };
}

type LvTransect = NonNullable<PlaxLvTransectResult['transect']>;
const LV_STEP_CM = 0.025;

function longestLvChord(g: PolarGrid, ox: number, oy: number, p: LvTransect['pLv']) {
  const runs = rayRuns(g, ox, oy, p.px, p.py, -5.5, 5.5, LV_STEP_CM, s => LV_CAVITY_RUN_SET.has(s));
  let longest = runs[0];
  for (const r of runs) if (!longest || r.s1 - r.s0 > longest.s1 - longest.s0) longest = r;
  return longest;
}

function mitralRingProjection(g: PolarGrid, uLv: LvTransect['uLv']): number | undefined {
  const ring = collectPoints(g, s => s === Structure.MitralAnnulus);
  if (ring.pts.length < 4) return undefined;
  const coordinates = ring.pts.map(p => p.x * uLv.ux + p.y * uLv.uy).sort((a, b) => a - b);
  return coordinates[Math.floor(coordinates.length / 2)];
}

/** A crossing of the endocardium has blood on the inside and a continuous band of
 * ventricular myocardium on the outside. A single polar cell at the mitral hinge can
 * imitate one wall on the central line and disappear on its immediate neighbours. */
function supportedEsBorder(
  g: PolarGrid, line: LvTransect, s: number, outward: number, wall: ReadonlySet<number>,
): boolean {
  const { ox, oy, pLv, uLv } = line;
  const x = ox + pLv.px * s, y = oy + pLv.py * s;
  const dx = pLv.px * outward, dy = pLv.py * outward;
  const cell = Math.max(g.dr, Math.hypot(x, y) * g.dth);
  const depth = Math.min(0.17, Math.max(0.06, cell));
  for (const cells of [0.75, 1.6, 2.6]) {
    if (!wall.has(sampleAtCm(g, x + dx * cells * depth, y + dy * cells * depth))) return false;
  }
  const neighbour = Math.max(0.12, 1.5 * cell);
  for (const offset of [-neighbour, neighbour]) {
    const nx = x + uLv.ux * offset, ny = y + uLv.uy * offset;
    if (!LV_CAVITY_RUN_SET.has(sampleAtCm(g, nx - dx * 0.22, ny - dy * 0.22)) ||
        !wall.has(sampleAtCm(g, nx + dx * 0.24, ny + dy * 0.24))) return false;
  }
  return true;
}

function supportedEsChord(g: PolarGrid, line: LvTransect, span: { s0: number; s1: number }): boolean {
  return supportedEsBorder(g, line, span.s0, -1, SEPTAL_WALL_SET) &&
    supportedEsBorder(g, line, span.s1, 1, POSTERIOR_WALL_SET);
}

/**
 * Measure ASE PLAX LV linear dimensions (IVSd, LVEDD, LVPWd on ED; or LVESD on ES) along a
 * perpendicular transect PLAX_EDD_Z_CM below the mitral annulus (chordal level, where the truth is taken), or just
 * past the leaflet tips when they reach further toward the apex.
 */
export function extractPlaxLvTransect(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  includeWalls: boolean,
  display?: Uint8ClampedArray,
): PlaxLvTransectResult | null {
  const axes = detectPlaxFrameAxes(structure, spec, display);
  if (!axes) return null;
  const { grid: g, lv, mv } = axes;
  // Keep the ventricular calipers tied to the acquired inflow and outflow. A change
  // of atrial size or framing must not rotate the ventricular measuring line.
  const inflow = mv.pts.length >= 4 ? mv : collectPoints(g, s => s === Structure.MitralAnnulus);
  const outflow = axes.lvot.areaCm2 > 0.2 ? axes.lvot : axes.ao;
  if (inflow.pts.length < 4 || outflow.pts.length < 4) return null;
  const dx = (inflow.cx + outflow.cx) / 2 - lv.cx;
  const dy = (inflow.cy + outflow.cy) / 2 - lv.cy;
  const length = Math.hypot(dx, dy);
  if (length < 1) return null;
  const uLv = { ux: dx / length, uy: dy / length };
  const pLv = perpDown(uLv.ux, uLv.uy);

  // Locate the tip on the apical side of the sampled leaflets. When only the
  // annulus is visible, look immediately on its ventricular side.
  let tip = Infinity,
    hinge = -Infinity;
  for (const p of inflow.pts) {
    const t = (p.x - lv.cx) * uLv.ux + (p.y - lv.cy) * uLv.uy;
    tip = Math.min(tip, t);
    hinge = Math.max(hinge, t);
  }
  const edAnnulusCm = includeWalls ? mitralRingProjection(g, uLv) : undefined;
  // At end-diastole the closed leaflets' apical point is the coaptation, 0.6-1.3 cm below the annulus, where the
  // LV narrows; the truth and ASE (chordal level) sit PLAX_EDD_Z_CM below it. Aiming no higher than that took the
  // 10-case LVEDD at 640x520 from bias -7.2 % (max -13 %, AR) to -1.5 % (max 5 %).
  const ringT = edAnnulusCm !== undefined ? edAnnulusCm - (lv.cx * uLv.ux + lv.cy * uLv.uy) : hinge;
  const tTarget = includeWalls && inflow === mv ? Math.min(tip + 0.15, ringT - PLAX_EDD_Z_CM) : tip - 0.65;

  let lvTMin = Infinity,
    lvTMax = -Infinity;
  for (const p of lv.pts) {
    const t = (p.x - lv.cx) * uLv.ux + (p.y - lv.cy) * uLv.uy;
    if (t < lvTMin) lvTMin = t;
    if (t > lvTMax) lvTMax = t;
  }
  const tLo = Math.max(lvTMin + 0.6, tTarget - 1.1);
  const tHi = Math.min(lvTMax - 0.2, tTarget + 1.1);
  if (tHi < tLo) return null;

  let bestScore = -Infinity;
  let bestResult: PlaxLvTransectResult | null = null;

  const stepCm = LV_STEP_CM;
  for (let t = tLo; t <= tHi; t += 0.1) {
    const ox = lv.cx + uLv.ux * t;
    const oy = lv.cy + uLv.uy * t;

    const cav = longestLvChord(g, ox, oy, pLv);
    if (!cav) continue;
    const transect = { ox, oy, uLv, pLv, edAnnulusCm };
    if (!includeWalls && !supportedEsChord(g, transect, cav)) continue;
    const cavLen = cav.s1 - cav.s0;
    if (cavLen < 1.5) continue;

    // Verify myocardium right outside both endocardial ends (excludes mitral leaflet / open LVOT)
    const antEdge = sampleAtCm(g, ox + pLv.px * (cav.s0 - 0.12), oy + pLv.py * (cav.s0 - 0.12));
    const postEdge = sampleAtCm(g, ox + pLv.px * (cav.s1 + 0.12), oy + pLv.py * (cav.s1 + 0.12));
    if (!SEPTAL_WALL_SET.has(antEdge) || !POSTERIOR_WALL_SET.has(postEdge)) continue;

    // Sub-cell 0.5-crossing refinement along pLv eliminates off-by-one stepCm truncation & polar quantization bias.
    const refineCrossing = (sIn: number, sOut: number, belongs: (id: number) => boolean): number => {
      const fineStep = 0.015;
      const dir = sOut >= sIn ? 1 : -1;
      const span = Math.abs(sOut - sIn);
      let prevS = sIn;
      let prevOcc = polarOccupancy(g, ox + pLv.px * prevS, oy + pLv.py * prevS, belongs);
      if (!Number.isFinite(prevOcc)) return 0.5 * (sIn + sOut);
      for (let d = fineStep; d <= span + fineStep * 0.5; d += fineStep) {
        const curS = sIn + dir * Math.min(d, span);
        const curOcc = polarOccupancy(g, ox + pLv.px * curS, oy + pLv.py * curS, belongs);
        if (!Number.isFinite(curOcc)) break;
        if ((prevOcc >= 0.5 && curOcc < 0.5) || (prevOcc <= 0.5 && curOcc > 0.5)) {
          const frac = (0.5 - prevOcc) / (curOcc - prevOcc);
          return prevS + frac * (curS - prevS);
        }
        prevS = curS;
        prevOcc = curOcc;
      }
      return 0.5 * (sIn + sOut);
    };

    // Trace septal wall directly anterior to cav.s0
    let ivsS0 = cav.s0;
    for (let s = cav.s0 - stepCm; s >= cav.s0 - 3.6; s -= stepCm) {
      const st = sampleAtCm(g, ox + pLv.px * s, oy + pLv.py * s);
      if (SEPTAL_WALL_SET.has(st)) ivsS0 = s;
      else break;
    }
    const isSeptal = (id: number) => SEPTAL_WALL_SET.has(id);
    const ivsInner = refineCrossing(cav.s0 - stepCm, cav.s0, isSeptal);
    const ivsOuter = ivsS0 < cav.s0 ? refineCrossing(ivsS0, ivsS0 - stepCm, isSeptal) : ivsS0;
    const ivsLen = ivsInner - ivsOuter;

    // Trace posterior wall directly posterior to cav.s1 (stops cleanly before pericardium/fat)
    let pwS1 = cav.s1;
    for (let s = cav.s1 + stepCm; s <= cav.s1 + 3.2; s += stepCm) {
      const st = sampleAtCm(g, ox + pLv.px * s, oy + pLv.py * s);
      if (POSTERIOR_WALL_SET.has(st)) pwS1 = s;
      else break;
    }
    const isPost = (id: number) => POSTERIOR_WALL_SET.has(id);
    const pwInner = refineCrossing(cav.s1 + stepCm, cav.s1, isPost);
    const pwOuter = pwS1 > cav.s1 ? refineCrossing(pwS1, pwS1 + stepCm, isPost) : pwS1;
    const pwLen = pwOuter - pwInner;

    if (includeWalls && (ivsLen < 0.4 || pwLen < 0.4)) continue;

    // Prefer proximity to ASE mitral-tip station + full clean wall borders + widest representative cavity span
    const distFromTarget = Math.abs(t - tTarget);
    const score =
      -distFromTarget * 1.1 +
      Math.min(cavLen, 8.0) * 1.15 +
      (ivsLen >= 0.45 && pwLen >= 0.45 ? 1.2 : 0);
    if (score > bestScore) {
      bestScore = score;
      bestResult = {
        cavity: segFromRay(ox, oy, pLv.px, pLv.py, cav.s0, cav.s1),
        ...(includeWalls && ivsLen >= 0.4
          ? { ivsd: segFromRay(ox, oy, pLv.px, pLv.py, ivsOuter, ivsInner) }
          : {}),
        ...(includeWalls && pwLen >= 0.4
          ? { lvpwd: segFromRay(ox, oy, pLv.px, pLv.py, pwInner, pwOuter) }
          : {}),
        transect,
      };
    }
  }

  return bestResult;
}

/** Follow the observed longitudinal descent of the mitral ring, preserving the ED
 * perpendicular. If the ring is unresolved, start at the ED line. Search only the
 * basal half of the systolic cavity for a supported inner-to-inner chord. */
export function extractPlaxLvEsAtTransect(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  transect: LvTransect,
): CmSegment | null {
  const g = makeGrid(structure, spec);
  const lv = collectPoints(g, (s) => s === Structure.LvCavity || s === Structure.Chordae);
  if (!lv.pts.length) return null;
  const { ox, oy, uLv, pLv } = transect;
  const toCentre = Math.max(0, (ox - lv.cx) * uLv.ux + (oy - lv.cy) * uLv.uy);
  const step = Math.max(0.05, g.dr);
  const edStation = transect.edAnnulusCm;
  const esStation = edStation !== undefined ? mitralRingProjection(g, uLv) : undefined;
  const descent = edStation !== undefined && esStation !== undefined ? Math.max(0, edStation - esStation) : 0;
  const matchedStation = Math.min(descent, toCentre);
  const supported: CmSegment[] = [];
  let limit = toCentre;
  for (let shift = matchedStation; shift <= limit; shift += step) {
    const cx = ox - shift * uLv.ux, cy = oy - shift * uLv.uy;
    const cav = longestLvChord(g, cx, cy, pLv);
    if (!cav || cav.s1 - cav.s0 < 1.2) continue;
    if (!supportedEsChord(g, { ox: cx, oy: cy, uLv, pLv }, cav)) continue;
    // Compare lines within two acquired cells of the first supported level. Return an
    // actual measured chord so both handles remain on the same frame and on myocardium.
    if (supported.length === 0) limit = Math.min(toCentre, shift + 2 * Math.max(step, Math.hypot(cx, cy) * g.dth));
    supported.push(segFromRay(cx, cy, pLv.px, pLv.py, cav.s0, cav.s1));
  }
  supported.sort((a, b) => a.lengthCm - b.lengthCm);
  return supported[Math.floor((supported.length - 1) / 2)] ?? null;
}

type LvotLimit = 'tract' | 'annulus' | 'walls' | 'signal' | 'eccentric' | 'moving';
type LvotReading = { segment: CmSegment; limit?: never } | { segment: null; limit: LvotLimit };
type LvotPlane = { x: number; y: number; ux: number; uy: number; px: number; py: number };
const isSubvalvularBlood = (id: number) => id === Structure.Lvot || id === Structure.LvCavity;
const isAorticSide = (id: number) => id === Structure.AorticRoot || id === Structure.AorticValve;

/** Occupancy between the centres of the four acquired polar cells. An unsampled margin cannot close a lumen. */
function polarOccupancy(g: PolarGrid, x: number, y: number, belongs: (id: number) => boolean): number {
  const l = (Math.atan2(x, y) / g.sectorRad + 0.5) * g.lines - 0.5;
  const s = Math.hypot(x, y) / g.dr - 0.5;
  const il = Math.floor(l), is = Math.floor(s);
  if (il < 0 || il + 1 >= g.lines || is < 0 || is + 1 >= g.samples) return NaN;
  const index = il * g.samples + is, fracS = s - is, fracL = l - il;
  const row = (i: number) => (1 - fracS) * Number(belongs(g.structure[i]!)) + fracS * Number(belongs(g.structure[i + 1]!));
  return (1 - fracL) * row(index) + fracL * row(index + g.samples);
}

/** Fit longitudinal distance t against transverse distance s along the subvalvular–aortic interface. */
function fitHinge(points: { s: number; t: number }[], aperture: number) {
  if (points.length < 5 || points[points.length - 1]!.s - points[0]!.s < 0.3 * aperture) return null;
  const meanS = points.reduce((sum, p) => sum + p.s, 0) / points.length;
  const meanT = points.reduce((sum, p) => sum + p.t, 0) / points.length;
  let ss = 0, st = 0;
  for (const p of points) {
    ss += (p.s - meanS) ** 2;
    st += (p.s - meanS) * (p.t - meanT);
  }
  const slope = st / ss;
  return { slope, intercept: meanT - slope * meanS };
}

function acquiredLvotPlane(axes: NonNullable<ReturnType<typeof detectPlaxFrameAxes>>): LvotPlane | null {
  const { grid: g, lvot, ao } = axes;
  const valve = collectPoints(g, s => s === Structure.AorticValve);
  if (valve.pts.length < 6) return null;
  const dx = ao.cx - lvot.cx, dy = ao.cy - lvot.cy;
  const length = Math.hypot(dx, dy);
  if (length < 0.3) return null;
  const ux = dx / length, uy = dy / length;
  const { px, py } = perpDown(ux, uy);
  const offsets = valve.pts.map(p => (p.x - valve.cx) * px + (p.y - valve.cy) * py).sort((a, b) => a - b);
  const first = offsets[0]!, aperture = offsets[offsets.length - 1]! - first;
  if (aperture < 0.9 || aperture > 4) return null;
  const cell = Math.max(g.dr, Math.hypot(valve.cx, valve.cy) * g.dth);
  const open = offsets.some((s, i) => {
    if (i < 2 || i > offsets.length - 2) return false;
    const previous = offsets[i - 1]!;
    const center = ((s + previous) / 2 - first) / aperture;
    return center > 0.2 && center < 0.8 && s - previous >= 2 * cell;
  });
  if (!open) return null;

  // Sample the central lumen, away from the lateral vessel walls. Open cusp tips can extend into
  // the sinus; the boundary between the acquired subvalvular lumen and the aortic side is local.
  const crossings: { s: number; t: number }[] = [];
  const step = 0.02;
  for (let ray = -5; ray <= 5; ray++) {
    const s = 0.32 * aperture * ray / 5;
    const x = valve.cx + s * px, y = valve.cy + s * py;
    const support = (t: number, match: (id: number) => boolean) => polarOccupancy(g, x + t * ux, y + t * uy, match);
    let best: number | undefined;
    let previous = support(-1.55, isAorticSide);
    for (let t = -1.55 + step; t <= 0.36; t += step) {
      const current = support(t, isAorticSide);
      if (previous < 0.5 && current >= 0.5 && support(t - 2 * step, isSubvalvularBlood) > 0.5 &&
        support(t + 3 * step, isAorticSide) > 0.5) {
        const crossing = t - step + step * (0.5 - previous) / (current - previous);
        if (best === undefined || Math.abs(crossing + 0.4) < Math.abs(best + 0.4)) best = crossing;
      }
      previous = current;
    }
    if (best !== undefined) crossings.push({ s, t: best });
  }
  const initial = fitHinge(crossings, aperture);
  if (!initial) return null;
  const residual = (p: { s: number; t: number }) => Math.abs(p.t - initial.intercept - initial.slope * p.s);
  const errors = crossings.map(residual).sort((a, b) => a - b);
  const tolerance = Math.max(cell, 2.5 * errors[Math.floor(errors.length / 2)]!);
  const supported = crossings.filter(p => residual(p) <= tolerance);
  const plane = fitHinge(supported, aperture);
  if (!plane || Math.abs(plane.slope) > 1) return null;
  const squaredError = supported.reduce((sum, p) => sum + (p.t - plane.intercept - plane.slope * p.s) ** 2, 0);
  if (squaredError / supported.length > cell ** 2) return null;
  const scale = Math.hypot(1, plane.slope);
  return {
    x: valve.cx + plane.intercept * ux, y: valve.cy + plane.intercept * uy,
    ux: (ux - plane.slope * px) / scale, uy: (uy - plane.slope * py) / scale,
    px: (px + plane.slope * ux) / scale, py: (py + plane.slope * uy) / scale,
  };
}

function subvalvularEdge(g: PolarGrid, plane: LvotPlane, ox: number, oy: number, sign: number) {
  let previous = polarOccupancy(g, ox, oy, isSubvalvularBlood);
  if (!(previous >= 0.5)) return null;
  const step = 0.02;
  for (let d = step; d <= 2.9; d += step) {
    const s = sign * d;
    const current = polarOccupancy(g, ox + s * plane.px, oy + s * plane.py, isSubvalvularBlood);
    if (!Number.isFinite(current)) return null;
    if (current < 0.5) return sign * (d - step + step * (previous - 0.5) / (previous - current));
    previous = current;
  }
  return null;
}

/** Mesosystolic inner edges on a parallel, strictly ventricular side of the acquired aortic valve plane. */
function readPlaxLvotDiameter(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): LvotReading {
  const axes = detectPlaxFrameAxes(structure, spec, display);
  if (!axes || axes.lvot.pts.length < 6) return { segment: null, limit: 'tract' };
  const plane = acquiredLvotPlane(axes);
  if (!plane) return { segment: null, limit: 'annulus' };
  const { grid: g } = axes, { ux, uy, px, py } = plane;
  // Start at the intended proximal station. A dilated ventricle may merge into the tract here.
  // Move only within the acquired subvalvular band until the tract itself accounts for the lumen.
  for (const distance of [0.42, 0.36, 0.48, 0.30, 0.54, 0.24, 0.60, 0.18, 0.12]) {
    const ox = plane.x - distance * ux, oy = plane.y - distance * uy;
    const a = subvalvularEdge(g, plane, ox, oy, -1), b = subvalvularEdge(g, plane, ox, oy, 1);
    if (a === null || b === null || b - a < 1.3 || b - a > 3.2) continue;
    const at = (s: number) => sampleAtCm(g, ox + s * px, oy + s * py);
    const anterior = at(a - 0.13), posterior = at(b + 0.13);
    if (!SEPTAL_WALL_SET.has(anterior) && anterior !== Structure.AorticRoot) continue;
    if (posterior !== Structure.AorticRoot && posterior !== Structure.MitralAnterior &&
      posterior !== Structure.AortomitralCurtain && posterior !== Structure.MitralAnnulus && posterior !== Structure.LvWallSeptal) continue;
    let tract = 0;
    for (let i = 0; i < 24; i++) if (at(a + (i + 0.5) * (b - a) / 24) === Structure.Lvot) tract++;
    if (tract < 16) continue;
    // Brightness can withhold an unreadable acquisition. It never shifts either endpoint.
    if (display) {
      let min = 255, max = 0;
      for (let s = a - 0.22; s <= b + 0.22; s += 0.04) {
        const gray = sampleDisplayAtCm(g, ox + s * px, oy + s * py);
        min = Math.min(min, gray);
        max = Math.max(max, gray);
      }
      if (max - min < 6) return { segment: null, limit: 'signal' };
    }
    return { segment: segFromRay(ox, oy, px, py, a, b) };
  }
  return { segment: null, limit: 'walls' };
}

export function extractPlaxLvotDiameter(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): CmSegment | null {
  return readPlaxLvotDiameter(structure, spec, display).segment;
}

/** Measure Aortic Root Sinuses of Valsalva maximum perpendicular diameter on end-diastolic PLAX. */
export function extractPlaxAorticRoot(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): CmSegment | null {
  return readPlaxAorticRoot(structure, spec, display).segment;
}

const ROOT_MIN_DIAMETER_CM = 1.8;
const ROOT_MAX_DIAMETER_CM = 5.8;
const ROOT_WALL_TRIM_CM = 0.36;

/** Both endpoints can lie inside the sector while the scan still cuts off the sinus
 * along its long axis. Look for the middle half of the same chord on the terminal
 * scan line before treating a diameter parallel to that edge as the sinus maximum. */
function rootContinuesAtSectorEdge(g: PolarGrid, segment: CmSegment, widest: CmSegment): boolean {
  const { a, b, lengthCm } = segment;
  const side = a.x + b.x >= 0 ? 1 : -1;
  const sin = Math.sin(g.sectorRad / 2), cos = Math.cos(g.sectorRad / 2);
  const clearance = (p: CmPoint) => p.y * sin - side * p.x * cos;
  // Allow a quarter of the observed radius to see the shoulder of the sinus, and
  // at least two native scan lines where lateral resolution is coarser.
  const shoulder = Math.max(lengthCm / 8, 2 * g.dth * Math.max(Math.hypot(a.x, a.y), Math.hypot(b.x, b.y)));
  const line = side > 0 ? g.lines - 1 : 0;
  const distanceAlongEdge = (p: CmPoint) => side * p.x * sin + p.y * cos;
  const from = distanceAlongEdge(a), to = distanceAlongEdge(b);
  const resolution = Math.max(g.dr, g.dth * Math.hypot((a.x + b.x) / 2, (a.y + b.y) / 2));
  const isRoot = (sample: number) => {
    if (sample < 0 || sample >= g.samples) return false;
    const tissue = g.structure[line * g.samples + sample];
    return tissue === Structure.AorticRoot || tissue === Structure.AorticValve;
  };
  const edgeRunAt = (sample: number) => {
    let first = sample, last = sample;
    while (isRoot(first - 1)) first--;
    while (isRoot(last + 1)) last++;
    return { first, last };
  };

  // The largest outer-wall chord can touch the aperture while the wall echoes
  // place the inner-edge caliper more proximally. If the terminal beam still spans
  // that full diameter, the sinus maximum is unresolved across the last scan line.
  const outerDepth = Math.max(Math.hypot(widest.a.x, widest.a.y), Math.hypot(widest.b.x, widest.b.y));
  const outerResolution = Math.max(g.dr, g.dth * outerDepth);
  if (Math.min(clearance(widest.a), clearance(widest.b)) <= outerResolution) {
    const fromWall = distanceAlongEdge(widest.a), toWall = distanceAlongEdge(widest.b);
    const middle = Math.floor((fromWall + toWall) / (2 * g.dr));
    if (isRoot(middle)) {
      const edge = edgeRunAt(middle);
      const low = (edge.first + 0.5) * g.dr, high = (edge.last + 0.5) * g.dr;
      const transverse = (high - low) * Math.abs(toWall - fromWall) / widest.lengthCm;
      const spansWalls = low <= Math.min(fromWall, toWall) + outerResolution &&
        high >= Math.max(fromWall, toWall) - outerResolution;
      if (spansWalls && transverse >= widest.lengthCm - outerResolution) return true;
      // For oblique cuts the projected outer chord underestimates the span.
      // Require root beyond both projected inner edges by a full resolution
      // cell, with the near endpoint still within two cells of the aperture.
      if (Math.min(clearance(a), clearance(b)) <= 2 * resolution && high - low >= lengthCm &&
          low <= Math.min(from, to) - resolution && high >= Math.max(from, to) + resolution) return true;
    }
  }
  const farthest = Math.max(clearance(a), clearance(b));
  if (farthest <= shoulder) {
    return [0.25, 0.5, 0.75].every(f => isRoot(Math.floor((from + f * (to - from)) / g.dr)));
  }

  // A chord pointing across the edge can end close to the last beam even when
  // its opposite endpoint is deep inside. Check whether the sinus still occupies that beam.
  const nearer = Math.min(clearance(a), clearance(b));
  const crossesEdge = farthest - nearer >= lengthCm * Math.SQRT1_2;
  if (crossesEdge && nearer <= shoulder) {
    const aNear = clearance(a) < clearance(b);
    const nearest = aNear ? a : b;
    const r = distanceAlongEdge(nearest);
    const step = Math.max(g.dr, r * g.dth);
    if ([-step, 0, step].every(offset => isRoot(Math.floor((r + offset) / g.dr)))) return true;
  }
  // A wall ending almost at the aperture can leave an oblique strip of lumen
  // on the terminal beam. Resolve that strip separately from beams that follow
  // the longitudinal shoulder or cut almost parallel to the chord.
  if (nearer <= 2.5 * resolution && farthest - nearer >= 0.42 * lengthCm) {
    const aNear = clearance(a) < clearance(b);
    const r = aNear ? from : to;
    const into = aNear ? to - from : from - to;
    const step = Math.sign(into) * Math.max(g.dr, r * g.dth);
    if ([1, 2, 3].every(i => isRoot(Math.floor((r + i * step) / g.dr)))
        && !isRoot(Math.floor((r + 0.62 * into) / g.dr))) return true;
  }

  // A complete but proximal chord can look credible even when the widest part
  // of the sinus lies outside the aperture. Check the root along the terminal beam.
  if (farthest > lengthCm) return false;
  // The ends of a bright wall and the polar mask can differ by an axial bin on
  // either side of the interface. Test continuity on the interior of the chord.
  const endMargin = resolution + 2 * g.dr;
  const first = Math.floor((Math.min(from, to) + endMargin) / g.dr);
  const last = Math.floor((Math.max(from, to) - endMargin) / g.dr);
  if (first > last) return false;
  for (let sample = first; sample <= last; sample++) if (!isRoot(sample)) return false;
  if (Math.abs(to - from) >= lengthCm - resolution) return true;
  const edge = edgeRunAt(first);
  // Both walls are included on the terminal beam. Allow their full permitted
  // brightness trim and one axial bin before accepting a surplus as resolved.
  return (edge.last - edge.first + 1) * g.dr >= lengthCm + 2 * ROOT_WALL_TRIM_CM + g.dr;
}

function readPlaxAorticRoot(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): { segment: CmSegment | null; clipped: boolean; side?: -1 | 1 } {
  const axes = detectPlaxFrameAxes(structure, spec, display);
  if (!axes || axes.ao.pts.length < 10) return { segment: null, clipped: false };
  const { grid: g, ao } = axes;
  let uAo = axes.uAo;
  // When the tract is absent from this cut, the centroid of a partly imaged
  // ascending aorta may point across the vessel. The closed cusps provide the local valve plane.
  if (axes.lvot.areaCm2 <= 0.15) {
    const valve = collectPoints(g, s => s === Structure.AorticValve);
    if (valve.pts.length < 6) return { segment: null, clipped: false };
    let xx = 0, yy = 0, xy = 0;
    for (const pt of valve.pts) {
      const x = pt.x - valve.cx, y = pt.y - valve.cy;
      xx += x * x;
      yy += y * y;
      xy += x * y;
    }
    const separation = Math.hypot(xx - yy, 2 * xy);
    if (separation < 0.5 * (xx + yy)) return { segment: null, clipped: false };
    const tilt = 0.5 * Math.atan2(2 * xy, xx - yy);
    const dx = ao.cx - valve.cx, dy = ao.cy - valve.cy;
    const along = -Math.sin(tilt) * dx + Math.cos(tilt) * dy;
    if (Math.abs(along) < 0.8 * Math.hypot(dx, dy) || Math.abs(along) < g.dr) {
      return { segment: null, clipped: false };
    }
    uAo = { ux: -Math.sign(along) * Math.sin(tilt), uy: Math.sign(along) * Math.cos(tilt) };
  }
  const pAo = perpDown(uAo.ux, uAo.uy);

  let tMin = Infinity,
    tMax = -Infinity;
  for (const p of ao.pts) {
    const t = (p.x - ao.cx) * uAo.ux + (p.y - ao.cy) * uAo.uy;
    if (t < tMin) tMin = t;
    if (t > tMax) tMax = t;
  }
  if (tMax - tMin < 0.5) return { segment: null, clipped: false };

  const stepCm = 0.02;
  let widest: CmSegment | null = null;
  let best: CmSegment | null = null;
  // ASE reads the root leading edge to leading edge: the anterior wall is included,
  // while selection and clipping stay on the inner chord.
  let leading: CmSegment | null = null;
  let clipped = false;
  // Scan through the sinus bulge between aortic annulus and sinotubular junction
  const lo = tMin + 0.25;
  const hi = tMax - 0.15;
  for (let t = lo; t <= hi; t += 0.07) {
    const ox = ao.cx + uAo.ux * t;
    const oy = ao.cy + uAo.uy * t;
    const runs = rayRuns(
      g,
      ox,
      oy,
      pAo.px,
      pAo.py,
      -3.4,
      3.4,
      stepCm,
      (s) => s === Structure.AorticRoot || s === Structure.AorticValve,
    );
    if (!runs.length) continue;
    let run = runs[0]!;
    for (const r of runs) if (r.s1 - r.s0 > run.s1 - run.s0) run = r;

    const outerLength = run.s1 - run.s0;
    const plausible = outerLength >= ROOT_MIN_DIAMETER_CM && outerLength <= ROOT_MAX_DIAMETER_CM + 2 * ROOT_WALL_TRIM_CM;
    if (plausible && (!widest || outerLength > widest.lengthCm + 1e-8)) {
      widest = segFromRay(ox, oy, pAo.px, pAo.py, run.s0, run.s1);
    }

    // Trim bright anterior & posterior aortic root walls (`Tissue.VesselWall` shares `Structure.AorticRoot`)
    const trimmed = trimBrightVesselWall(g, ox, oy, pAo.px, pAo.py, run.s0, run.s1, ROOT_WALL_TRIM_CM, stepCm);
    const len = trimmed.s1 - trimmed.s0;
    if (len < ROOT_MIN_DIAMETER_CM || len > ROOT_MAX_DIAMETER_CM) continue;

    // The ray must leave the root into an acquired cell, or already show a resolved
    // bright wall inside the sector. The edge of the wedge alone cannot close the lumen.
    const observed = (outer: number, inner: number, direction: number) => {
      const outside = outer + direction * stepCm * 1.01;
      const idx = polarIndexAtCm(g, ox + pAo.px * outside, oy + pAo.py * outside);
      if (idx >= 0 && g.structure[idx] !== Structure.AorticRoot && g.structure[idx] !== Structure.AorticValve) return true;
      const radius = Math.hypot(ox + pAo.px * outer, oy + pAo.py * outer);
      return Math.abs(inner - outer) >= Math.max(g.dr, radius * g.dth);
    };
    const cut = !observed(run.s0, trimmed.s0, -1) || !observed(run.s1, trimmed.s1, 1);
    if (!best || len > best.lengthCm + 1e-8 || (Math.abs(len - best.lengthCm) <= 1e-8 && clipped && !cut)) {
      clipped = cut;
      best = segFromRay(ox, oy, pAo.px, pAo.py, trimmed.s0, trimmed.s1);
      leading = segFromRay(ox, oy, pAo.px, pAo.py, run.s0, trimmed.s1);
    }
  }
  if (!best || !widest) return { segment: null, clipped };
  const side = best.a.x + best.b.x >= 0 ? 1 : -1;
  if (rootContinuesAtSectorEdge(g, best, widest)) return { segment: null, clipped: true, side };
  if (!clipped) return { segment: leading ?? best, clipped: false };
  const half = g.sectorRad / 2;
  const theta = (point: CmPoint) => Math.atan2(side * point.x, point.y);
  const lateral = Math.max(theta(best.a), theta(best.b)) >= half - 3 * g.dth;
  return { segment: null, clipped, ...(lateral ? { side } : {}) };
}

/** Measure LA Anteroposterior diameter along the heart AP axis (perpendicular to LV-LA long axis) behind the aortic root on ES PLAX. */
export function extractPlaxLaAp(
  structure: Uint8Array,
  spec: Pick<PolarFrameSpec, 'lines' | 'samples' | 'sectorRad' | 'depthCm'>,
  display?: Uint8ClampedArray,
): CmSegment | null {
  const axes = detectPlaxFrameAxes(structure, spec, display);
  if (!axes || axes.la.pts.length < 16) return null;
  const { grid: g, la, ao, uLv, pLv } = axes;

  let tMin = Infinity,
    tMax = -Infinity;
  for (const p of la.pts) {
    const t = (p.x - la.cx) * uLv.ux + (p.y - la.cy) * uLv.uy;
    if (t < tMin) tMin = t;
    if (t > tMax) tMax = t;
  }
  // Anchor aoT to the portion of the aortic root overlying the LA interior so wide sectors that include
  // long distal ascending-aorta segments (e.g. Rodero 100°) do not pull the station onto the tapered LA tip.
  const tLo = tMin + 0.4;
  const tHi = tMax - 0.4;
  let aoOverSum = 0;
  let aoOverN = 0;
  if (tLo <= tHi) {
    for (const p of ao.pts) {
      const t = (p.x - la.cx) * uLv.ux + (p.y - la.cy) * uLv.uy;
      if (t >= tLo && t <= tHi) {
        aoOverSum += t;
        aoOverN++;
      }
    }
  }
  const rawAoT =
    aoOverN > 0
      ? aoOverSum / aoOverN
      : ao.areaCm2 > 0
        ? (ao.cx - la.cx) * uLv.ux + (ao.cy - la.cy) * uLv.uy
        : 0;
  const aoT = tLo <= tHi ? Math.max(tLo, Math.min(tHi, rawAoT)) : (tMin + tMax) / 2;
  const stepCm = 0.025;
  const lengthWeight = 0.45;
  const candidates: { seg: CmSegment; score: number; distance: number }[] = [];
  let peak = -Infinity;

  for (let t = tMin + 0.25; t <= tMax - 0.25; t += 0.08) {
    const ox = la.cx + uLv.ux * t;
    const oy = la.cy + uLv.uy * t;
    const runs = rayRuns(
      g,
      ox,
      oy,
      pLv.px,
      pLv.py,
      -4.5,
      4.5,
      stepCm,
      (s) => s === Structure.LaCavity,
    );
    if (!runs.length) continue;
    let run = runs[0]!;
    for (const r of runs) if (r.s1 - r.s0 > run.s1 - run.s0) run = r;
    const len = run.s1 - run.s0;
    if (len < 1.8 || len > 7.5) continue;

    // Posterior edge must sit on LA wall / mediastinum / pericardium — or directly abut the
    // descending thoracic aorta in severely dilated LA (classic ASE posterior PLAX landmark).
    const e1 = sampleAtCm(g, ox + pLv.px * (run.s1 + 0.14), oy + pLv.py * (run.s1 + 0.14));
    if (!isTissue(e1) && e1 !== Structure.DescendingAorta) continue;
    // Prefer rays whose anterior edge lies behind the aortic root wall (classic ASE LA AP station)
    const e0 = sampleAtCm(g, ox + pLv.px * (run.s0 - 0.16), oy + pLv.py * (run.s0 - 0.16));
    if (e0 === Structure.None) continue;
    const behindAo =
      e0 === Structure.AorticRoot || e0 === Structure.AscendingAorta || e0 === Structure.LaWall;

    const distance = Math.abs(t - aoT);
    const score = len * lengthWeight + (behindAo ? 1.5 : 0) - distance * 0.6;
    peak = Math.max(peak, score);
    candidates.push({ seg: segFromRay(ox, oy, pLv.px, pLv.py, run.s0, run.s1), score, distance });
  }
  // rayRuns quantizes the two edges to stepCm. Within one length step of the peak,
  // prefer the station nearest the root so a single sample cannot move the caliper
  // to a distant, wider chord of the atrium. Keep both acquired edges unchanged.
  let best: (typeof candidates)[number] | undefined;
  for (const c of candidates) {
    if (peak - c.score > stepCm * lengthWeight) continue;
    if (!best || c.distance < best.distance) best = c;
  }
  return best?.seg ?? null;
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
  const ux = (dx / len) * 3;
  const uy = (dy / len) * 3;
  return {
    along,
    ends: [atPx(aPx.x - ux, aPx.y - uy), atPx(bPx.x + ux, bPx.y + uy)],
  };
}

type PhasePick = { frame: CineFrame; offset: number; distance: number; inWin: boolean };

function plaxFrames(cine: CineBuffer, displayed: CineFrame, fallback: PhaseMarks, frozen: boolean) {
  const matches = chamberCineRun(cine, displayed);
  const displayedIsPreQrs = frozen && displayed.phase >= 1 - MAX_PHASE_DIST;
  const allowedBeat = (beatIndex: number) =>
    !frozen ||
    beatIndex === displayed.beatIndex ||
    (displayedIsPreQrs && beatIndex === displayed.beatIndex + 1);
  const beats = new Map<
    number,
    { edSame?: PhasePick; edPre?: PhasePick; mid?: PhasePick; es?: PhasePick }
  >();
  const betterPick = (cand: PhasePick, prev?: PhasePick) =>
    !prev || (cand.inWin !== prev.inWin ? cand.inWin : cand.distance < prev.distance);

  for (let offset = 0; offset > -cine.length; offset--) {
    const frame = cine.select(offset)!;
    if (!matches(frame)) continue;
    const marks = frame.acquisition.phaseMarks ?? fallback;
    const p = frame.phase;

    // Pre-QRS frames (phase >= 1 - MAX_PHASE_DIST) represent end-diastole for the next cycle (beatIndex + 1).
    if (p >= 1 - MAX_PHASE_DIST) {
      const nextBeat = frame.beatIndex + 1;
      if (allowedBeat(nextBeat)) {
        const picks = beats.get(nextBeat) ?? {};
        const cand: PhasePick = {
          frame,
          offset,
          distance: 1 - p,
          inWin: inPhaseWindow('ed', p, marks) === true,
        };
        if (betterPick(cand, picks.edPre)) picks.edPre = cand;
        beats.set(nextBeat, picks);
      }
    }

    if (!allowedBeat(frame.beatIndex)) continue;
    const mid = marks.ejectionStart + 0.42 * (marks.ejectionEnd - marks.ejectionStart);
    const picks = beats.get(frame.beatIndex) ?? {};
    if (p <= MAX_PHASE_DIST) {
      const cand: PhasePick = {
        frame,
        offset,
        distance: p,
        inWin: inPhaseWindow('ed', p, marks) === true,
      };
      if (betterPick(cand, picks.edSame)) picks.edSame = cand;
    }
    const midDist = Math.abs(p - mid);
    if (midDist <= MAX_PHASE_DIST) {
      const cand: PhasePick = {
        frame,
        offset,
        distance: midDist,
        inWin: inPhaseWindow('mid-systole', p, marks) === true,
      };
      if (betterPick(cand, picks.mid)) picks.mid = cand;
    }
    // Once the mitral valve opens, the LV can already be filling despite proximity to ES.
    if (p <= marks.mitralOpen) {
      const esDist = Math.abs(p - marks.endSystole);
      if (esDist <= MAX_PHASE_DIST) {
        const cand: PhasePick = {
          frame,
          offset,
          distance: esDist,
          inWin: inPhaseWindow('es', p, marks) === true,
        };
        if (betterPick(cand, picks.es)) picks.es = cand;
      }
    }
    beats.set(frame.beatIndex, picks);
  }

  let best:
    | {
        ed: PhasePick;
        es: PhasePick;
        mid?: PhasePick;
        preferredBeat: boolean;
        inCount: number;
        hasMid: boolean;
        sameBeatEd: boolean;
        totalDist: number;
      }
    | null = null;

  for (const { edSame, edPre, mid, es } of beats.values()) {
    if (!es) continue;
    const validSame =
      edSame && edSame.offset < es.offset && edSame.frame.timeS < es.frame.timeS ? edSame : undefined;
    const validPre =
      edPre && edPre.offset < es.offset && edPre.frame.timeS < es.frame.timeS ? edPre : undefined;
    // Prefer a same-beat ED frame inside the ED window (<= 0.04); use a pre-QRS ED frame (>= 0.94)
    // only when no same-beat frame falls inside the window (or when neither is in-window and pre-QRS is closer).
    const ed =
      validSame?.inWin
        ? validSame
        : validPre?.inWin
          ? validPre
          : validSame && validPre
            ? validPre.distance < validSame.distance
              ? validPre
              : validSame
            : validSame ?? validPre;
    if (!ed) continue;
    const validMid =
      mid &&
      mid.offset > ed.offset &&
      mid.offset < es.offset &&
      mid.frame.timeS > ed.frame.timeS &&
      mid.frame.timeS < es.frame.timeS
        ? mid
        : undefined;
    const preferredBeat = displayedIsPreQrs && es.frame.beatIndex === displayed.beatIndex + 1;
    const inCount = (ed.inWin ? 1 : 0) + (validMid?.inWin ? 1 : 0) + (es.inWin ? 1 : 0);
    const hasMid = validMid !== undefined;
    const sameBeatEd = ed.frame.beatIndex === es.frame.beatIndex;
    const totalDist = ed.distance + (validMid?.distance ?? MAX_PHASE_DIST) + es.distance;

    let wins = false;
    if (!best) wins = true;
    else if (preferredBeat !== best.preferredBeat) wins = preferredBeat;
    else if (inCount !== best.inCount) wins = inCount > best.inCount;
    else if (hasMid !== best.hasMid) wins = hasMid;
    else if (sameBeatEd !== best.sameBeatEd) wins = sameBeatEd;
    else if (inCount < 3) wins = totalDist < best.totalDist;

    if (wins) {
      best = { ed, es, mid: validMid, preferredBeat, inCount, hasMid, sameBeatEd, totalDist };
    }
  }
  return best ? { ed: best.ed, es: best.es, mid: best.mid } : null;
}

/**
 * Automatic ASE/EACVI PLAX linear dimensions across ED (IVSd, LVEDD, LVPWd, Aortic Root),
 * mid-systole (LVOT diameter), and ES (LVESD, LA AP) over the acquired 2D/Color cine buffer.
 * Pure 2D image/structure analysis — zero ground-truth access.
 */
export function computeAutoPlaxMeasurements(
  cine: CineBuffer,
  displayed: CineFrame | undefined,
  phaseMarks: PhaseMarks,
  displaySize: { width: number; height: number },
  settings: Pick<AcquisitionSettings, 'invertLR' | 'zoom'>,
  frozen = false,
): AutoPlaxResult {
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
      message: 'Cambia a modo 2D (o Color) en vista PLAX para medir las dimensiones automáticas.',
    };
  }

  const picks = plaxFrames(cine, displayed, phaseMarks, frozen);
  if (!picks) {
    return { ok: false, reason: 'incomplete-cycle',
      message: 'Deja correr un latido en el mismo plano PLAX para medir TD, mesosístole y TS.' };
  }
  const { ed: edPick, mid: midSysPick, es: esPick } = picks;
  const edFrame = edPick.frame, midSysFrame = midSysPick?.frame, esFrame = esPick.frame;

  // Geometry guard strictly from rendered 2D pixels (no viewId cheating)
  if (!detectPlaxFrameAxes(edFrame.structure, edFrame.spec, edFrame.display)) {
    return {
      ok: false,
      reason: 'not-plax',
      message:
        'No se detecta un plano paraesternal eje largo (PLAX) completo con VI, AI y raíz aórtica.',
    };
  }

  const W = Math.max(64, displaySize.width);
  const H = Math.max(64, displaySize.height);
  const sectorH = isStripModality(mod) ? Math.round(H * 0.42) : H;

  const makeCaliper = (
    measurementId: PlaxMeasurementId,
    phaseBucket: PlaxPhaseBucket,
    cf: CineFrame,
    offset: number,
    seg: CmSegment,
  ): AutoPlaxCaliper => {
    const sector = computeSectorMapping(cf.spec, W, sectorH, settings.invertLR, settings.zoom);
    const aPx = sectorCmToPixel(sector, seg.a);
    const bPx = sectorCmToPixel(sector, seg.b);
    const sampled = sampleSegmentOnFrame(cf, sector, aPx, bPx);
    return {
      measurementId,
      phaseBucket,
      valueCm: seg.lengthCm,
      aPx,
      bPx,
      offset,
      frameId: cf.frameId,
      phase: cf.phase,
      timeS: cf.timeS,
      beatIndex: esFrame.beatIndex,
      rrS: esFrame.rrS,
      sector,
      viewId: cf.analysis?.bestViewId ?? null,
      viewScore: cf.analysis?.score ?? null,
      gainScore: cf.analysis ? Math.round(cf.analysis.components.gain * 100) : null,
      acquisition: cf.acquisition,
      segmentStructures: sampled.along,
      segmentEndsOutside: sampled.ends,
    };
  };

  const calipers: AutoPlaxCaliper[] = [];

  // 1. End-diastole: IVSd, LVEDD, LVPWd, Aortic Root
  const edLv = extractPlaxLvTransect(edFrame.structure, edFrame.spec, true, edFrame.display);
  if (edLv?.ivsd) calipers.push(makeCaliper('ivsd', 'ed', edFrame, edPick.offset, edLv.ivsd));
  if (edLv?.cavity) calipers.push(makeCaliper('lv-edd', 'ed', edFrame, edPick.offset, edLv.cavity));
  if (edLv?.lvpwd) calipers.push(makeCaliper('lvpwd', 'ed', edFrame, edPick.offset, edLv.lvpwd));

  const rootReading = readPlaxAorticRoot(edFrame.structure, edFrame.spec, edFrame.display);
  if (rootReading.segment) calipers.push(makeCaliper('aortic-root', 'ed', edFrame, edPick.offset, rootReading.segment));

  // 2. Mid-systole: LVOT diameter (0.5 cm proximal to open AV annulus)
  let lvotLimit: LvotLimit | undefined;
  let lvotSweep: LvotSweep | undefined;
  if (midSysFrame && midSysPick) {
    const reading = readPlaxLvotDiameter(
      midSysFrame.structure,
      midSysFrame.spec,
      midSysFrame.display,
    );
    lvotLimit = reading.limit;
    if (reading.segment && !sameCineProbePosition(midSysFrame.acquisition.probe, displayed.acquisition.probe, true)) {
      lvotLimit = 'moving';
    } else if (reading.segment) {
      lvotSweep = assessLvotSweep(cine, displayed, midSysFrame, reading.segment, f =>
        extractPlaxLvotDiameter(f.structure, f.spec, f.display));
      if (lvotSweep.status === 'eccentric') lvotLimit = 'eccentric';
      else calipers.push(makeCaliper('lvot-diameter', 'mid-systole', midSysFrame, midSysPick.offset, reading.segment));
    }
  }

  // 3. End-systole: keep the acquired ED orientation if one is available.
  const esCavity = edLv?.transect
    ? extractPlaxLvEsAtTransect(esFrame.structure, esFrame.spec, edLv.transect)
    : extractPlaxLvTransect(esFrame.structure, esFrame.spec, false, esFrame.display)?.cavity;
  if (esCavity) {
    calipers.push(makeCaliper('lv-esd', 'es', esFrame, esPick.offset, esCavity));
  }
  const laAp = extractPlaxLaAp(esFrame.structure, esFrame.spec, esFrame.display);
  if (laAp) {
    calipers.push(makeCaliper('la-ap', 'es', esFrame, esPick.offset, laAp));
  }

  if (!calipers.length) {
    return {
      ok: false,
      reason: 'no-calipers',
      message: 'No se pudieron trazar dimensiones válidas sobre este plano PLAX; optimiza la vista.',
    };
  }

  const visible = calipers.filter(c => !checkDisplayFraming([c.aPx, c.bPx], c.sector));
  if (!visible.length) return { ok: false, reason: 'display-clipped', message: 'Reduce el zoom hasta ver los dos extremos de los diámetros y repite la medición.' };
  return {
    ok: true,
    calipers: visible,
    ...(rootReading.clipped ? { aorticRootClipped: true, aorticRootClipSide: rootReading.side } : {}),
    ...(lvotLimit ? { lvotLimit } : {}),
    ...(lvotSweep ? { lvotSweep } : {}),
    edFrameId: edFrame.frameId,
    midSysFrameId: visible.find(c => c.phaseBucket === 'mid-systole')?.frameId ?? null,
    esFrameId: visible.find(c => c.phaseBucket === 'es')?.frameId ?? null,
    edOffset: edPick.offset,
  };
}
