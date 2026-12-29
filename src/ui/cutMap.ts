import { Structure } from '@/simulator/anatomy/tissue';
import { lv16FromCode } from '@/simulator/anatomy/lvSegments';
import {
  IMAGE_ANATOMY_LABELS,
  IMAGE_INFEROLATERAL_ID,
  imageAnatomyLabel,
  STRUCTURE_RGB,
  type Rgb,
} from '@/simulator/anatomy/structurePalette';
import { ammEndpointsPx } from '@/simulator/core/anatomicalMmode';
import type { FrameAcquisition, GateInfo } from '@/simulator/core/protocol';
import { MODALITIES } from '@/simulator/renderer/modality';
import { clampColorBox, clampCursorTheta, clampGateDepth } from '@/simulator/renderer/beamGeometry';
import { cwFocusDiamond, orientationMarker, polarToPixel, type SectorMapping } from '@/simulator/renderer/scanConvert';
import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/spectralSettings';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { windowFromSkin } from '@/simulator/windows/skinWindow';

/**
 * The cut map: the structures the imaging plane passes through, drawn as a colour-coded sector from the
 * frame's own polar structure map (`SimOutput.structure`), so it is the plane of the image by construction —
 * same beam, same phase, same sector, same left–right convention — and never a second plane (decision 141).
 * Pure functions; `CutMapView` puts them on a canvas.
 */
export interface PolarGeometry {
  lines: number;
  samples: number;
  sectorRad: number;
  depthCm: number;
}

/** Sector background: soft tissue the model does not name. Outside the sector the canvas shows its own colour. */
const NONE_RGB: Rgb = [46, 50, 60];
/** The panel behind the map: the outlines and the muted palette lean towards it. */
const INK_RGB: Rgb = [10, 13, 18];
/** The interface's accent (`--accent`): the outline of the structure under the pointer. */
export const ACCENT_RGB: Rgb = [92, 200, 255];

/**
 * The context around the heart: chest wall, bone, lung, the abdomen under the diaphragm, the fat and the mediastinum.
 * Bone, diaphragm and fat were the brightest colours of the map and drew the eye away from the heart.
 */
export const CUT_MAP_CONTEXT: readonly Structure[] = [
  Structure.ChestWall,
  Structure.Rib,
  Structure.Sternum,
  Structure.Spine,
  Structure.Lung,
  Structure.Liver,
  Structure.Stomach,
  Structure.Diaphragm,
  Structure.PericardialFat,
  Structure.EpicardialFat,
  Structure.PosteriorMediastinum,
  Structure.SuperiorMediastinum,
  Structure.Esophagus,
];
/** Relative luminance the context may reach on the map: below the dimmest heart wall (RA wall, Y ≈ 0.11). */
export const CUT_MAP_CONTEXT_MAX_Y = 0.09;

/**
 * The cut map's own palette (decision 202): the shared structure colours, a quarter less saturated and leaning a
 * little towards the panel, so the map reads as a drawing of the interface and not as a poster beside the image.
 * One step beyond decision 202's single muting rule: the context is also dimmed towards the panel down to
 * `CUT_MAP_CONTEXT_MAX_Y`, hue kept, so the heart reads first (the pericardium keeps its bright line). The offline
 * slice maps keep the full colours.
 */
export const CUT_MAP_RGB: Partial<Record<Structure, Rgb>> = Object.fromEntries(
  Object.entries(STRUCTURE_RGB).map(([k, c]) => {
    const m = muted(c);
    return [k, (CUT_MAP_CONTEXT as readonly number[]).includes(Number(k)) ? dimmedTo(m, CUT_MAP_CONTEXT_MAX_Y) : m];
  }),
);

export const CUT_AIR_SHADOW = 255;
/** The name of the samples behind air: on the image they are the lung's (or gastric gas') grey reverberation, not tissue. */
export const AIR_SHADOW_LABEL = 'Aire · reverberación';
/**
 * The samples hidden behind air: a flat dark neutral grey, darker than the unnamed tissue and without the blue cast it
 * had, which read as right-heart blood. The segment map paints them in the same colour.
 */
export const CUT_AIR_SHADOW_RGB: Rgb = [18, 18, 18];

/** First sample of the ray `[base, end)` hidden behind its air interface (`end` when none). */
function airShadowStart(acquired: Uint8Array, base: number, end: number): number {
  let firstAir = end;
  while (firstAir > base && acquired[firstAir - 1] === Structure.Lung) firstAir--;
  if (firstAir > base && acquired[firstAir - 1] === Structure.Stomach) firstAir--;
  return firstAir + 1 < end ? firstAir + 1 : end;
}

/** The marcher fills each ray behind its first air interface with Lung (including
 * rays that enter gastric air). Only the first sample names an acquired surface.
 * Use a display-only value for the blocked tail so no hidden anatomy is implied.
 */
export function sectionStructures(
  acquired: Uint8Array,
  samples: number,
  section: Uint8Array = new Uint8Array(acquired.length),
): Uint8Array {
  section.set(acquired);
  for (let base = 0; base < acquired.length; base += samples) {
    const end = base + samples;
    const shadow = airShadowStart(acquired, base, end);
    if (shadow < end) section.fill(CUT_AIR_SHADOW, shadow, end);
  }
  return section;
}

/** `sectionStructures(acquired, samples)[k]` for one sample, reading only its ray (the image's pointer asks per move). */
export function sectionStructureAt(acquired: Uint8Array, samples: number, k: number): number {
  const base = k - (k % samples);
  return k >= airShadowStart(acquired, base, base + samples) ? CUT_AIR_SHADOW : (acquired[k] ?? 0);
}

/**
 * Context tissues that remain drawn as muted background on the cut map but are never highlighted or named
 * when hovering over the cut map or ultrasound image (`pared torácica`, `grasa pericárdica`, `grasa epicárdica`,
 * `mediastino superior`, `mediastino posterior`).
 */
export const CUT_MAP_SILENT_HOVER: ReadonlySet<number> = new Set<number>([
  Structure.ChestWall,
  Structure.PericardialFat,
  Structure.EpicardialFat,
  Structure.SuperiorMediastinum,
  Structure.PosteriorMediastinum,
]);

/** Whether a cut-map / image sample id should be identified and outlined on pointer hover. */
export function isCutMapHoverable(id: number): boolean {
  return id > 0 && !CUT_MAP_SILENT_HOVER.has(id);
}

/**
 * Delicate small anatomical landmarks & acoustic boundaries preserved verbatim by `despeckleCutMapSection`:
 * valve leaflets, cusps, chordae, papillary muscles, coronaries, veins, appendages, IAS, effusion, bone, and air.
 */
const DESPECKLE_PROTECTED: ReadonlySet<number> = new Set<number>([
  Structure.None,
  CUT_AIR_SHADOW,
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.MitralAnnulus,
  Structure.AorticValve,
  Structure.AortomitralCurtain,
  Structure.TricuspidValve,
  Structure.TricuspidAnnulus,
  Structure.PulmonaryValve,
  Structure.Chordae,
  Structure.PapillaryMuscle,
  Structure.RvPapillary,
  Structure.ModeratorBand,
  Structure.CoronarySinus,
  Structure.PulmonaryVein,
  Structure.HepaticVein,
  Structure.LaAppendage,
  Structure.RaAppendage,
  Structure.InteratrialSeptum,
  Structure.PericardialEffusion,
  Structure.Rib,
  Structure.Sternum,
  Structure.Spine,
  Structure.Lung,
  Structure.Stomach,
]);

/** Maximum 8-connected polar sample count treated as a display/hover micro-island speck. */
export const CUT_MAP_DESPECKLE_MAX_SAMPLES = 3;

const COMP_BUF = new Int32Array(CUT_MAP_DESPECKLE_MAX_SAMPLES + 1);
const NEIGH_IDS = new Uint8Array(16);
const NEIGH_CNT = new Uint8Array(16);

/**
 * If polar sample `k` belongs to an 8-connected micro-island of size <= `CUT_MAP_DESPECKLE_MAX_SAMPLES`
 * (excluding `DESPECKLE_PROTECTED`), populates `COMP_BUF[0..size-1]` and returns the dominant 4-neighbor
 * structure id outside the island (deterministic tie-break by smallest id), plus stores the island size
 * in `lastIslandSize`; otherwise returns `-1`.
 */
let lastIslandSize = 0;

function microIslandReplacementDirect(
  section: Uint8Array,
  lines: number,
  samples: number,
  k: number,
): number {
  const id = section[k] ?? 0;
  if (DESPECKLE_PROTECTED.has(id)) return -1;
  const li0 = (k / samples) | 0;
  const si0 = k - li0 * samples;
  let nearSame = 0;
  for (let dl = -1; dl <= 1; dl++) {
    const nl = li0 + dl;
    if (nl < 0 || nl >= lines) continue;
    const row = nl * samples;
    for (let ds = -1; ds <= 1; ds++) {
      if (dl === 0 && ds === 0) continue;
      const ns = si0 + ds;
      if (ns < 0 || ns >= samples) continue;
      if ((section[row + ns] ?? 0) === id && ++nearSame >= CUT_MAP_DESPECKLE_MAX_SAMPLES) return -1;
    }
  }
  COMP_BUF[0] = k;
  let size = 1;
  for (let head = 0; head < size; head++) {
    const cur = COMP_BUF[head]!;
    const cl = (cur / samples) | 0;
    const cs = cur - cl * samples;
    for (let dl = -1; dl <= 1; dl++) {
      const nl = cl + dl;
      if (nl < 0 || nl >= lines) continue;
      const row = nl * samples;
      for (let ds = -1; ds <= 1; ds++) {
        if (dl === 0 && ds === 0) continue;
        const ns = cs + ds;
        if (ns < 0 || ns >= samples) continue;
        const ni = row + ns;
        if ((section[ni] ?? 0) !== id) continue;
        let seen = false;
        for (let m = 0; m < size; m++) {
          if (COMP_BUF[m] === ni) {
            seen = true;
            break;
          }
        }
        if (seen) continue;
        if (size >= CUT_MAP_DESPECKLE_MAX_SAMPLES) return -1;
        COMP_BUF[size++] = ni;
      }
    }
  }
  return pickDominantNeighbor(section, null, lines, samples, id, size);
}

function microIslandReplacementOnAcquired(
  acquired: Uint8Array,
  lines: number,
  samples: number,
  k: number,
): number {
  const id = sectionStructureAt(acquired, samples, k);
  if (DESPECKLE_PROTECTED.has(id)) return -1;
  const li0 = (k / samples) | 0;
  const si0 = k - li0 * samples;
  let nearSame = 0;
  for (let dl = -1; dl <= 1; dl++) {
    const nl = li0 + dl;
    if (nl < 0 || nl >= lines) continue;
    const row = nl * samples;
    for (let ds = -1; ds <= 1; ds++) {
      if (dl === 0 && ds === 0) continue;
      const ns = si0 + ds;
      if (ns < 0 || ns >= samples) continue;
      if (sectionStructureAt(acquired, samples, row + ns) === id && ++nearSame >= CUT_MAP_DESPECKLE_MAX_SAMPLES)
        return -1;
    }
  }
  COMP_BUF[0] = k;
  let size = 1;
  for (let head = 0; head < size; head++) {
    const cur = COMP_BUF[head]!;
    const cl = (cur / samples) | 0;
    const cs = cur - cl * samples;
    for (let dl = -1; dl <= 1; dl++) {
      const nl = cl + dl;
      if (nl < 0 || nl >= lines) continue;
      const row = nl * samples;
      for (let ds = -1; ds <= 1; ds++) {
        if (dl === 0 && ds === 0) continue;
        const ns = cs + ds;
        if (ns < 0 || ns >= samples) continue;
        const ni = row + ns;
        if (sectionStructureAt(acquired, samples, ni) !== id) continue;
        let seen = false;
        for (let m = 0; m < size; m++) {
          if (COMP_BUF[m] === ni) {
            seen = true;
            break;
          }
        }
        if (seen) continue;
        if (size >= CUT_MAP_DESPECKLE_MAX_SAMPLES) return -1;
        COMP_BUF[size++] = ni;
      }
    }
  }
  return pickDominantNeighbor(null, acquired, lines, samples, id, size);
}

/** Deterministic dominant 4-neighbor outside `COMP_BUF[0..size-1]` (breaks exact ties by smallest id). */
function pickDominantNeighbor(
  section: Uint8Array | null,
  acquired: Uint8Array | null,
  lines: number,
  samples: number,
  id: number,
  size: number,
): number {
  let nUnique = 0;
  for (let m = 0; m < size; m++) {
    const cur = COMP_BUF[m]!;
    const cl = (cur / samples) | 0;
    const cs = cur - cl * samples;
    for (let d = 0; d < 4; d++) {
      const nl = cl + (d === 0 ? -1 : d === 1 ? 1 : 0);
      const ns = cs + (d === 2 ? -1 : d === 3 ? 1 : 0);
      if (nl < 0 || nl >= lines || ns < 0 || ns >= samples) continue;
      const ni = nl * samples + ns;
      const nid = section ? (section[ni] ?? 0) : sectionStructureAt(acquired!, samples, ni);
      if (nid === id) continue;
      let slot = -1;
      for (let u = 0; u < nUnique; u++) {
        if (NEIGH_IDS[u] === nid) {
          slot = u;
          break;
        }
      }
      if (slot >= 0) {
        NEIGH_CNT[slot]!++;
      } else if (nUnique < NEIGH_IDS.length) {
        NEIGH_IDS[nUnique] = nid;
        NEIGH_CNT[nUnique] = 1;
        nUnique++;
      }
    }
  }
  let best = -1;
  let bestScore = -1;
  for (let u = 0; u < nUnique; u++) {
    const nid = NEIGH_IDS[u]!;
    const score = NEIGH_CNT[u]! * 4 + (nid > 0 && nid !== CUT_AIR_SHADOW ? 1 : 0);
    if (score > bestScore || (score === bestScore && (best < 0 || nid < best))) {
      bestScore = score;
      best = nid;
    }
  }
  lastIslandSize = size;
  return best;
}

/**
 * Display-only polar micro-island despeckle: replaces isolated 1–3 sample specks of walls/pericardium/context
 * (such as trabecular RV dots or tangential pericardial grazing fragments) with their dominant 4-neighbor
 * structure so the cut map, pointer hover, and B-mode structure outline stay calm and flicker-free.
 * Replaces every cell of each micro-island uniformly in one pass and breaks exact ties deterministically by
 * smallest id. Never mutates the acquired acoustic structure buffer (`SimOutput.structure`).
 */
export function despeckleCutMapSection(
  section: Uint8Array,
  lines: number,
  samples: number,
  out: Uint8Array = new Uint8Array(section.length),
): Uint8Array {
  out.set(section);
  const total = lines * samples;
  if (total <= 0 || section.length < total) return out;
  for (let k = 0; k < total; k++) {
    if (out[k] !== section[k]) continue;
    const rep = microIslandReplacementDirect(section, lines, samples, k);
    if (rep >= 0) {
      for (let m = 0; m < lastIslandSize; m++) out[COMP_BUF[m]!] = rep;
    }
  }
  return out;
}

const DESPECKLED_SECTION_CACHE = new WeakMap<
  Uint8Array,
  { lines: number; samples: number; clean: Uint8Array }
>();

/**
 * Returns the cached display-only despeckled `sectionStructures` buffer for an acquired `SimOutput.structure`
 * array so `CutMapView` and `rasterLayers` (`drawStructureOutline`) share one pass per frame with zero
 * redundant computation.
 */
export function despeckledSectionFor(
  acquired: Uint8Array,
  lines: number,
  samples: number,
): Uint8Array {
  const hit = DESPECKLED_SECTION_CACHE.get(acquired);
  if (hit && hit.lines === lines && hit.samples === samples) return hit.clean;
  const raw = sectionStructures(acquired, samples);
  const clean = despeckleCutMapSection(raw, lines, samples);
  DESPECKLED_SECTION_CACHE.set(acquired, { lines, samples, clean });
  return clean;
}

/**
 * What the image's pointer at sample `k` names on the map: the drawing's id there, and the bone whose shadow it lies in.
 * Behind air there is no bone shadow to name: the map does not dim it, and the rib the ray crossed earlier is not the cause.
 * Silent context tissues (`CUT_MAP_SILENT_HOVER`) return `{ id: 0, bone: 0 }` so neither the map nor the image highlights them.
 * When `lines` is supplied, isolated 1–3 sample display specks resolve to their dominant neighbor just like `despeckleCutMapSection`.
 */
export function imageHoverAt(
  acquired: Uint8Array,
  samples: number,
  k: number,
  lines?: number,
): { id: number; bone: number } {
  let raw = sectionStructureAt(acquired, samples, k);
  if (lines !== undefined && lines > 1 && acquired.length >= lines * samples) {
    const rep = microIslandReplacementOnAcquired(acquired, lines, samples, k);
    if (rep >= 0) raw = rep;
  }
  const id = isCutMapHoverable(raw) ? raw : 0;
  return { id, bone: id > 0 && id !== CUT_AIR_SHADOW ? boneShadowAt(acquired, samples, k) : 0 };
}

const isBone = (id: number): boolean =>
  id === Structure.Rib || id === Structure.Sternum || id === Structure.Spine;
/**
 * Bone samples a ray must cross before what lies behind it is marked as in its shadow. A ray that only grazes a rib
 * (one sample, as the suprasternal arch's lines do) barely darkens the image, and marking it would overstate.
 */
export const BONE_SHADOW_MIN_SAMPLES = 2;

/**
 * The samples behind bone (display only): for each sample, the first rib (costal cartilage included), sternum or
 * spine its ray crossed, once the ray has crossed at least `BONE_SHADOW_MIN_SAMPLES` bone samples; 0 elsewhere, on
 * the bone itself and on the samples hidden behind air. The image is dark there because bone reflects and absorbs
 * the beam, so the map dims the same samples: the learner sees a rib in the way, not a missing heart. Works on the
 * acquired structure map or on `sectionStructures` of it (the marks agree outside the air shadow).
 */
export function boneShadow(
  structure: Uint8Array,
  samples: number,
  out: Uint8Array = new Uint8Array(structure.length),
): Uint8Array {
  out.fill(0);
  for (let base = 0; base < structure.length; base += samples) {
    let first = 0,
      crossed = 0;
    for (let k = base; k < base + samples; k++) {
      const id = structure[k]!;
      if (isBone(id)) {
        if (!crossed) first = id;
        crossed++;
      } else if (crossed >= BONE_SHADOW_MIN_SAMPLES && id !== CUT_AIR_SHADOW) out[k] = first;
    }
  }
  return out;
}

/** `boneShadow(structure, samples)[k]` for one sample, reading only its ray up to it (the image's pointer asks per move). */
export function boneShadowAt(structure: Uint8Array, samples: number, k: number): number {
  const id = structure[k] ?? 0;
  if (isBone(id) || id === CUT_AIR_SHADOW) return 0;
  let first = 0,
    crossed = 0;
  for (let j = k - (k % samples); j < k; j++) {
    const b = structure[j]!;
    if (!isBone(b)) continue;
    if (!crossed) first = b;
    crossed++;
  }
  return crossed >= BONE_SHADOW_MIN_SAMPLES ? first : 0;
}

/** The hover line's name of a structure, saying which bone shadows it there (`bone` from `boneShadow`, 0 for none). */
export function cutMapHoverText(name: string, bone: number): string {
  if (!name) return '';
  if (bone === Structure.Rib) return `${name} · sombra costal`;
  if (bone === Structure.Sternum) return `${name} · sombra esternal`;
  if (bone === Structure.Spine) return `${name} · sombra vertebral`;
  return name;
}

function muted([r, g, b]: Rgb): Rgb {
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  const mix = (v: number, ink: number) => Math.round((v * 0.75 + lum * 0.25) * 0.88 + ink * 0.12);
  return [mix(r, INK_RGB[0]), mix(g, INK_RGB[1]), mix(b, INK_RGB[2])];
}

/** WCAG relative luminance of an sRGB colour. */
export function relativeLuminance([r, g, b]: Rgb): number {
  const lin = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

/** The colour moved straight towards the panel ink until its luminance is at most `maxY` (unchanged when already). */
function dimmedTo(c: Rgb, maxY: number): Rgb {
  if (relativeLuminance(c) <= maxY) return c;
  const toward = (i: 0 | 1 | 2, t: number) => Math.round(INK_RGB[i] + (c[i] - INK_RGB[i]) * t);
  const at = (t: number): Rgb => [toward(0, t), toward(1, t), toward(2, t)];
  let lo = 0,
    hi = 1;
  for (let i = 0; i < 24; i++) {
    const t = (lo + hi) / 2;
    if (relativeLuminance(at(t)) <= maxY) lo = t;
    else hi = t;
  }
  return at(lo);
}

/** Polar index of the sample nearest to each pixel (−1 outside the sector). */
export function nearestSampleLut(p: PolarGeometry, m: SectorMapping): Int32Array {
  const lut = new Int32Array(m.width * m.height).fill(-1);
  const half = p.sectorRad / 2;
  const invPx = 1 / m.pxPerCm;
  const tanHalf = Math.tan(half);
  for (let y = 0; y < m.height; y++) {
    const dy = y + 0.5 - m.apexY;
    if (dy < 0) continue;
    const xLimit = dy * tanHalf;
    for (let x = 0; x < m.width; x++) {
      let dx = x + 0.5 - m.apexX;
      if (m.invertLR) dx = -dx;
      if (dx > xLimit || dx < -xLimit) continue;
      const r = Math.sqrt(dx * dx + dy * dy) * invPx;
      if (r > p.depthCm) continue;
      const th = Math.atan2(dx, dy);
      if (th < -half || th > half) continue;
      const li = Math.min(
        p.lines - 1,
        Math.max(0, Math.round(((th + half) / p.sectorRad) * p.lines - 0.5)),
      );
      const si = Math.min(
        p.samples - 1,
        Math.max(0, Math.round((r / p.depthCm) * p.samples - 0.5)),
      );
      lut[y * m.width + x] = li * p.samples + si;
    }
  }
  return lut;
}

export interface RegionStat {
  id: Structure;
  count: number;
  /** Pixel centroid of the region. */
  cx: number;
  cy: number;
  /** Vertical extent of the region (rows). */
  minY: number;
  maxY: number;
  /** Horizontal extent of the region (columns), when counted: `placeLabels` then also tries a third of it left and right. */
  minX?: number;
  maxX?: number;
}

/**
 * Counts per-structure pixel footprints and centroids directly on a sector LUT without painting an
 * intermediate RGBA bitmap (used by on-image 2D anatomical labels).
 */
export function computeStructureStats(
  lut: Int32Array,
  structure: Uint8Array,
  width: number,
): RegionStat[] {
  const n = lut.length;
  const count = new Float64Array(256);
  const sx = new Float64Array(256);
  const sy = new Float64Array(256);
  const minY = new Int32Array(256).fill(0x7fffffff);
  const maxY = new Int32Array(256).fill(-1);
  const minX = new Int32Array(256).fill(0x7fffffff);
  const maxX = new Int32Array(256).fill(-1);
  for (let i = 0; i < n; i++) {
    const k = lut[i]!;
    if (k < 0) continue;
    const id = structure[k] ?? 0;
    if (id === 0) continue;
    const y = (i / width) | 0;
    const x = i - y * width;
    count[id]! += 1;
    sx[id]! += x;
    sy[id]! += y;
    if (y < minY[id]!) minY[id] = y;
    if (y > maxY[id]!) maxY[id] = y;
    if (x < minX[id]!) minX[id] = x;
    if (x > maxX[id]!) maxX[id] = x;
  }
  const stats: RegionStat[] = [];
  for (let id = 1; id < 256; id++) {
    const c = count[id]!;
    if (c > 0) {
      stats.push({
        id: id as Structure,
        count: c,
        cx: sx[id]! / c,
        cy: sy[id]! / c,
        minY: minY[id]!,
        maxY: maxY[id]!,
        minX: minX[id]!,
        maxX: maxX[id]!,
      });
    }
  }
  return stats;
}

// These are regions of a continuous tissue or lumen. Individual labels remain
// available to the pointer and the LV segment mode keeps its own colours.
const CONTINUOUS_FILL: Partial<Record<Structure, Structure>> = {
  [Structure.LvWallAnterior]: Structure.LvWallSeptal,
  [Structure.LvWallInferior]: Structure.LvWallSeptal,
  [Structure.LvWallLateral]: Structure.LvWallSeptal,
  [Structure.LvApex]: Structure.LvWallSeptal,
  [Structure.AscendingAorta]: Structure.AorticRoot,
  [Structure.AorticArch]: Structure.AorticRoot,
  [Structure.BrachiocephalicArtery]: Structure.AorticRoot,
  [Structure.LeftCommonCarotid]: Structure.AorticRoot,
  [Structure.LeftSubclavian]: Structure.AorticRoot,
  [Structure.DescendingAorta]: Structure.AorticRoot,
};
/** The map's fill per structure id; samples behind bone take `CUT_MAP_SHADOW_FILL`. */
export const CUT_MAP_FILL: readonly Rgb[] = Array.from({ length: 256 }, (_, id) =>
  id === CUT_AIR_SHADOW
    ? CUT_AIR_SHADOW_RGB
    : CUT_MAP_RGB[CONTINUOUS_FILL[id as Structure] ?? id as Structure] ?? NONE_RGB,
);

/**
 * How far a sample behind bone (`boneShadow`) moves toward the air-shadow grey: the structure stays recognisable by its
 * hue, but reads as darkened, as on the image. The segment map dims by the same amount.
 */
export const BONE_SHADOW_DIM = 0.45;
export const dimBehindBone = (c: Rgb): Rgb => [
  Math.round(c[0] + (CUT_AIR_SHADOW_RGB[0] - c[0]) * BONE_SHADOW_DIM),
  Math.round(c[1] + (CUT_AIR_SHADOW_RGB[1] - c[1]) * BONE_SHADOW_DIM),
  Math.round(c[2] + (CUT_AIR_SHADOW_RGB[2] - c[2]) * BONE_SHADOW_DIM),
];
export const CUT_MAP_SHADOW_FILL: readonly Rgb[] = CUT_MAP_FILL.map((c, id) => (id === CUT_AIR_SHADOW ? c : dimBehindBone(c)));
/** Both fills in one flat table for the painter's inner loop: RGB of id at [id * 3], behind bone at [(256 + id) * 3]. */
const CUT_MAP_FLAT_FILL = new Float64Array(512 * 3);
for (let id = 0; id < 256; id++)
  for (let ch = 0; ch < 3; ch++) {
    CUT_MAP_FLAT_FILL[id * 3 + ch] = CUT_MAP_FILL[id]![ch]!;
    CUT_MAP_FLAT_FILL[(256 + id) * 3 + ch] = CUT_MAP_SHADOW_FILL[id]![ch]!;
  }

const GRAY_CAVITY = new Set<Structure>([
  Structure.LvCavity,
  Structure.RvCavity,
  Structure.LaCavity,
  Structure.RaCavity,
  Structure.Lvot,
  Structure.Rvot,
  Structure.PericardialEffusion,
]);
const GRAY_VESSEL = new Set<Structure>([
  Structure.AorticRoot,
  Structure.AscendingAorta,
  Structure.AorticArch,
  Structure.BrachiocephalicArtery,
  Structure.LeftCommonCarotid,
  Structure.LeftSubclavian,
  Structure.DescendingAorta,
  Structure.PulmonaryArtery,
  Structure.Ivc,
  Structure.Svc,
  Structure.HepaticVein,
  Structure.CoronarySinus,
  Structure.PulmonaryVein,
  Structure.LaAppendage,
  Structure.RaAppendage,
]);
const GRAY_VALVE = new Set<Structure>([
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.MitralAnnulus,
  Structure.Chordae,
  Structure.AorticValve,
  Structure.TricuspidValve,
  Structure.TricuspidAnnulus,
  Structure.PulmonaryValve,
]);
const GRAY_MYO = new Set<Structure>([
  Structure.LvWallSeptal,
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.LvApex,
  Structure.RvWall,
  Structure.ModeratorBand,
  Structure.RvPapillary,
  Structure.InteratrialSeptum,
]);
const GRAY_CONTEXT = new Set<number>(CUT_MAP_CONTEXT);

function grayFillFor(id: number): Rgb {
  if (id === CUT_AIR_SHADOW) return [14, 14, 14];
  const s = id as Structure;
  if (s === Structure.Pericardium) return [228, 232, 238];
  if (GRAY_VALVE.has(s)) return [198, 202, 208];
  if (s === Structure.PapillaryMuscle) return [134, 138, 144];
  if (GRAY_MYO.has(s)) return [114, 118, 124];
  if (s === Structure.LaWall || s === Structure.RaWall) return [96, 100, 106];
  if (GRAY_CAVITY.has(s)) return [22, 24, 28];
  if (GRAY_VESSEL.has(s)) return [32, 35, 40];
  if (GRAY_CONTEXT.has(id)) return [42, 44, 48];
  return [36, 38, 42];
}

/** Ultrasound-like acoustic grayscale palette for the cut map (dark lumens, mid-grey myocardium, bright valves). */
export const CUT_MAP_GRAY_FILL: readonly Rgb[] = Array.from({ length: 256 }, (_, id) => grayFillFor(id));
export const CUT_MAP_GRAY_SHADOW_FILL: readonly Rgb[] = CUT_MAP_GRAY_FILL.map((c, id) =>
  id === CUT_AIR_SHADOW ? c : dimBehindBone(c),
);
const CUT_MAP_GRAY_FLAT_FILL = new Float64Array(512 * 3);
for (let id = 0; id < 256; id++)
  for (let ch = 0; ch < 3; ch++) {
    CUT_MAP_GRAY_FLAT_FILL[id * 3 + ch] = CUT_MAP_GRAY_FILL[id]![ch]!;
    CUT_MAP_GRAY_FLAT_FILL[(256 + id) * 3 + ch] = CUT_MAP_GRAY_SHADOW_FILL[id]![ch]!;
  }

/** The drawing samples four positions per output pixel. A valve can cross a pixel
 * without covering its centre. Area averaging preserves that contribution without
 * assigning the underlying sample to a different structure or discarding thin tissue.
 * With a `shadow` mask (`boneShadow`) the samples behind bone take the dimmed fill.
 */
export class CutMapPainter {
  private readonly coverage: Int32Array;
  private readonly rasterWidth: number;

  constructor(polar: PolarGeometry, private readonly mapping: SectorMapping) {
    this.rasterWidth = mapping.width * 2;
    this.coverage = nearestSampleLut(polar, {
      ...mapping,
      width: this.rasterWidth,
      height: mapping.height * 2,
      apexX: mapping.apexX * 2,
      apexY: mapping.apexY * 2,
      pxPerCm: mapping.pxPerCm * 2,
    });
  }

  paint(
    rgba: Uint8ClampedArray,
    structure: Uint8Array,
    hovered: number | null,
    shadow: Uint8Array | null = null,
    grayscale = false,
  ): void {
    const { width, height } = this.mapping;
    const stride = this.rasterWidth;
    const lut = this.coverage;
    const flat = grayscale ? CUT_MAP_GRAY_FLAT_FILL : CUT_MAP_FLAT_FILL;
    const hovering = hovered !== null;
    for (let y = 0; y < height; y++) {
      let top = y * stride * 2;
      let o = y * width * 4;
      for (let x = 0; x < width; x++, top += 2, o += 4) {
        const a = lut[top]!;
        const b = lut[top + 1]!;
        const c = lut[top + stride]!;
        const d = lut[top + stride + 1]!;
        const alpha = (a >= 0 ? 1 : 0) + (b >= 0 ? 1 : 0) + (c >= 0 ? 1 : 0) + (d >= 0 ? 1 : 0);
        rgba[o + 3] = alpha * 63.75;
        if (!alpha) continue;
        const ia = a < 0 ? -1 : structure[a] ?? 0;
        const ib = b < 0 ? -1 : structure[b] ?? 0;
        const ic = c < 0 ? -1 : structure[c] ?? 0;
        const id = d < 0 ? -1 : structure[d] ?? 0;
        const mixed = ia !== ib || ia !== ic || ia !== id;
        if (hovering && mixed && (ia === hovered || ib === hovered || ic === hovered || id === hovered)) {
          rgba[o] = ACCENT_RGB[0];
          rgba[o + 1] = ACCENT_RGB[1];
          rgba[o + 2] = ACCENT_RGB[2];
          continue;
        }
        // offset into the bone-shadow half of the table; a sample outside the sector counts as unshadowed
        const sa = shadow && a >= 0 && shadow[a] ? 256 : 0;
        const sb = shadow && b >= 0 && shadow[b] ? 256 : 0;
        const sc = shadow && c >= 0 && shadow[c] ? 256 : 0;
        const sd = shadow && d >= 0 && shadow[d] ? 256 : 0;
        const lit = hovering && ia === hovered;
        // the edge of a bone shadow inside one structure is averaged like the edge between two structures
        if (!mixed && sa === sb && sa === sc && sa === sd) {
          // every corner inside the sector, one structure, one fill
          const k = (sa + ia) * 3;
          for (let channel = 0; channel < 3; channel++) {
            const v = flat[k + channel]!;
            rgba[o + channel] = lit ? v + (255 - v) * 0.28 : v;
          }
          continue;
        }
        const ka = ia < 0 ? -1 : (sa + ia) * 3;
        const kb = ib < 0 ? -1 : (sb + ib) * 3;
        const kc = ic < 0 ? -1 : (sc + ic) * 3;
        const kd = id < 0 ? -1 : (sd + id) * 3;
        for (let channel = 0; channel < 3; channel++) {
          const v =
            ((ka < 0 ? 0 : flat[ka + channel]!) +
              (kb < 0 ? 0 : flat[kb + channel]!) +
              (kc < 0 ? 0 : flat[kc + channel]!) +
              (kd < 0 ? 0 : flat[kd + channel]!)) /
            alpha;
          rgba[o + channel] = lit ? v + (255 - v) * 0.28 : v;
        }
      }
    }
  }
}

/**
 * Structures the image pills name and the cut map does not: the LV wall subdivisions, which the map fills as one
 * myocardium (`CONTINUOUS_FILL`), so a name marked a boundary it does not draw («pared lateral» on the PLAX
 * inferolateral wall), and context outside the chambers. The pericardium too: its line is 1–2 px wide, so its long
 * name lay over the wall or the cavity beside it (4% of the «Pericardio» box over the pericardium, the next worst name
 * «Pared VD» 17%; frozen, 10 cases × 13 views at 245 × 176), and the map already draws it bright. The hover line and
 * the segment layer still name them.
 */
const UNNAMED_ON_MAP = new Set<Structure>([
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.Diaphragm,
  Structure.LaAppendage,
  Structure.Pericardium,
]);

/** The name the cut map writes over a structure: the image pill's short name, or none. */
export function cutMapLabel(id: Structure): string | undefined {
  return UNNAMED_ON_MAP.has(id) ? undefined : IMAGE_ANATOMY_LABELS[id];
}

/**
 * The small landmarks the cut map names on a still frozen frame only, under one name each: the mitral leaflets,
 * annulus and chords as «VM», the tricuspid leaflets and annulus as «VT», and the coronary sinus «SC». On the map a
 * leaflet covers 9-60 px and the A2C coronary sinus about 72 px, under the 254 px floor at 295 × 215, so none was ever
 * named; a lower floor live made the valve names toggle 17 times over 15 case-views, as the leaflets move further
 * than a label's hold radius. A frozen frame does not move. Kept separate, the PLAX mitral leaflets were named in 20%
 * of frozen frames; merged, 90%. The hover line still names each part.
 */
const FROZEN_LANDMARK_OF: Partial<Record<Structure, Structure>> = {
  [Structure.MitralAnterior]: Structure.MitralAnterior,
  [Structure.MitralPosterior]: Structure.MitralAnterior,
  [Structure.MitralAnnulus]: Structure.MitralAnterior,
  [Structure.Chordae]: Structure.MitralAnterior,
  [Structure.TricuspidValve]: Structure.TricuspidValve,
  [Structure.TricuspidAnnulus]: Structure.TricuspidValve,
  [Structure.CoronarySinus]: Structure.CoronarySinus,
};
const FROZEN_LANDMARK_LABEL: Partial<Record<Structure, string>> = {
  [Structure.MitralAnterior]: 'VM',
  [Structure.TricuspidValve]: 'VT',
  [Structure.CoronarySinus]: 'SC',
};
/**
 * Landmarks that use the reduced frozen-frame area floor (0.04%, min 15 px): the merged mitral/tricuspid valves and
 * coronary sinus plus the defining anatomical landmarks (papillary muscles, hepatic vein, interatrial septum, LVOT,
 * aortic valve and pulmonary valve).
 */
const FROZEN_LANDMARKS = new Set<Structure>([
  Structure.MitralAnterior,
  Structure.TricuspidValve,
  Structure.CoronarySinus,
  Structure.PapillaryMuscle,
  Structure.HepaticVein,
  Structure.InteratrialSeptum,
  Structure.Lvot,
  Structure.AorticValve,
  Structure.PulmonaryValve,
]);

/** The name the cut map writes over a structure of `frozenLabelIds` on a frozen frame. */
export function frozenCutMapLabel(id: Structure): string | undefined {
  return FROZEN_LANDMARK_LABEL[id] ?? cutMapLabel(id);
}

/** The ids the frozen map names its regions on: `section` with each landmark part under its landmark. Reuses `out`. */
export function frozenLabelIds(section: Uint8Array, out?: Uint8Array): Uint8Array {
  const ids = out && out.length === section.length ? out : new Uint8Array(section.length);
  for (let k = 0; k < section.length; k++) {
    const s = section[k]!;
    ids[k] = FROZEN_LANDMARK_OF[s as Structure] ?? s;
  }
  return ids;
}

/**
 * The area (map pixels) a region needs to be named on a `width × height` map: 0.4% of the map, at least 60 px; on a
 * still frozen frame (not in cine playback, where each frame is placed on its own and they would blink) the landmarks
 * of `frozenLabelIds` need 0.04% (25 px at 295 × 215), at least 15 px. Frozen PLAX, A4C,
 * A2C (10 cases, 10 frames of a beat each, 295 × 215): «VM» named 0 -> 90-98% of frames, «VT» in A4C 0 -> 84%, «SC»
 * in A2C 0 -> 100%; the chambers, vessels and septum named as before (97.6%), 7.1 -> 8.2 names a frame.
 */
export function cutMapLabelFloor(
  width: number,
  height: number,
  frozen: boolean,
): number | ((id: number) => number) {
  const floor = Math.max(60, 0.004 * width * height);
  if (!frozen) return floor;
  const landmark = Math.max(15, 0.0004 * width * height);
  return (id) => (FROZEN_LANDMARKS.has(id as Structure) ? landmark : floor);
}

export interface CutMapLabel {
  id: Structure;
  text: string;
  x: number;
  y: number;
}

/** Side-aligned marginal label with an elbow leader line anchored strictly inside a tissue pixel of `id`. */
export interface CutMapLeaderLabel {
  id: Structure;
  text: string;
  /** Exact interior tissue pixel where the leader dot lands (never blood cavity). */
  ax: number;
  ay: number;
  /** Horizontal bend before reaching the marginal label. */
  elbowX: number;
  /** Marginal text anchor edge (`textAlign: 'left'` on left margin, `'right'` on right margin). */
  lx: number;
  ly: number;
  side: 'left' | 'right';
}

export interface PapillaryClusterAnchor {
  id: Structure;
  text: 'Pap. AL' | 'Pap. PM';
  ax: number;
  ay: number;
  count: number;
}

/**
 * Finds an exact interior pixel belonging to `targetId` within the bounding box, prioritizing pixels surrounded
 * on all 4 sides by the same structure (so leader tips never graze cavity borders) and breaking ties by proximity to `(cx, cy)`.
 */
function findInteriorStructurePixel(
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  height: number,
  targetId: number,
  cx: number,
  cy: number,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
): { x: number; y: number } | null {
  const x0 = Math.max(0, minX);
  const x1 = Math.min(width - 1, maxX);
  const y0 = Math.max(0, minY);
  const y1 = Math.min(height - 1, maxY);
  const match = (x: number, y: number): boolean => {
    if (x < 0 || x >= width || y < 0 || y >= height) return false;
    const k = lut[y * width + x]!;
    return k >= 0 && ids[k] === targetId;
  };
  let bestScore = -1;
  let bestDist = Infinity;
  let bestX = -1;
  let bestY = -1;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (!match(x, y)) continue;
      const support =
        (match(x - 1, y) ? 1 : 0) +
        (match(x + 1, y) ? 1 : 0) +
        (match(x, y - 1) ? 1 : 0) +
        (match(x, y + 1) ? 1 : 0);
      const d = (x - cx) ** 2 + (y - cy) ** 2;
      if (support > bestScore || (support === bestScore && d < bestDist)) {
        bestScore = support;
        bestDist = d;
        bestX = x;
        bestY = y;
      }
    }
  }
  return bestX >= 0 ? { x: bestX, y: bestY } : null;
}

/**
 * Splits `Structure.PapillaryMuscle` pixels into explicit anterolateral (`Pap. AL`) and posteromedial (`Pap. PM`)
 * anchors whenever two spatially separated papillary clusters appear (e.g. PSAX-PM), respecting `invertLR`.
 */
export function splitPapillaryClusters(
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  invertLR = false,
  pxPerCm?: number,
): PapillaryClusterAnchor[] {
  const height = Math.floor(lut.length / width);
  let count = 0;
  let sumX = 0;
  let minX = width;
  let maxX = -1;
  for (let i = 0; i < lut.length; i++) {
    const k = lut[i]!;
    if (k < 0 || ids[k] !== Structure.PapillaryMuscle) continue;
    const x = i % width;
    count++;
    sumX += x;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }
  // Anatomical inter-papillary separation in PSAX-PM (~1.8–3.0 cm -> ~18–30 px on a 245 px CutMap).
  const minSep = pxPerCm && pxPerCm > 0 ? Math.max(12, pxPerCm * 1.15) : Math.max(14, width * 0.075);
  if (count < 14 || maxX - minX < minSep) return [];
  const splitX = sumX / count;
  const left = { count: 0, sx: 0, sy: 0, minX: width, maxX: -1, minY: height, maxY: -1 };
  const right = { count: 0, sx: 0, sy: 0, minX: width, maxX: -1, minY: height, maxY: -1 };
  for (let i = 0; i < lut.length; i++) {
    const k = lut[i]!;
    if (k < 0 || ids[k] !== Structure.PapillaryMuscle) continue;
    const x = i % width;
    const y = (i / width) | 0;
    const b = x < splitX ? left : right;
    b.count++;
    b.sx += x;
    b.sy += y;
    if (x < b.minX) b.minX = x;
    if (x > b.maxX) b.maxX = x;
    if (y < b.minY) b.minY = y;
    if (y > b.maxY) b.maxY = y;
  }
  if (left.count < 6 || right.count < 6) return [];
  // Require a genuine empty spatial gap (>= ~3.5 mm) between clusters so a single contiguous longitudinal papillary never splits.
  const minGap = pxPerCm && pxPerCm > 0 ? Math.max(3, Math.round(pxPerCm * 0.35)) : Math.max(4, Math.round(width * 0.02));
  if (right.minX - left.maxX < minGap) return [];
  const lCx = left.sx / left.count;
  const lCy = left.sy / left.count;
  const rCx = right.sx / right.count;
  const rCy = right.sy / right.count;
  const dx = rCx - lCx;
  // Dual PSAX-PM papillary muscles separate horizontally (never vertically stacked apical fragments).
  if (dx < minSep || Math.abs(rCy - lCy) > dx * 1.1) return [];
  const lPt = findInteriorStructurePixel(
    lut,
    ids,
    width,
    height,
    Structure.PapillaryMuscle,
    lCx,
    lCy,
    left.minX,
    left.maxX,
    left.minY,
    left.maxY,
  );
  const rPt = findInteriorStructurePixel(
    lut,
    ids,
    width,
    height,
    Structure.PapillaryMuscle,
    rCx,
    rCy,
    right.minX,
    right.maxX,
    right.minY,
    right.maxY,
  );
  if (!lPt || !rPt) return [];
  return [
    {
      id: Structure.PapillaryMuscle,
      text: invertLR ? 'Pap. AL' : 'Pap. PM',
      ax: lPt.x,
      ay: lPt.y,
      count: left.count,
    },
    {
      id: Structure.PapillaryMuscle,
      text: invertLR ? 'Pap. PM' : 'Pap. AL',
      ax: rPt.x,
      ay: rPt.y,
      count: right.count,
    },
  ];
}

const LEADER_PRIORITY: readonly Structure[] = [
  Structure.MitralAnterior,
  Structure.AorticValve,
  Structure.TricuspidValve,
  Structure.PulmonaryValve,
  Structure.InteratrialSeptum,
  Structure.CoronarySinus,
  Structure.PapillaryMuscle,
];
const MAX_CUTMAP_LEADER_LABELS = 4;

/**
 * Resolves side-aligned marginal elbow-leader callouts on still frozen cut maps:
 * 1) Splits dual papillary muscles in PSAX-PM into explicit `Pap. AL` / `Pap. PM` callouts (suppressing generic `MP`).
 * 2) Rescues fine landmarks (`VM`, `VAo`, `VT`, `VP`, `TIA`, `SC`, `MP`) dropped from inline placement, anchoring each
 *    pointer strictly inside a real pixel of that structure and stacking labels cleanly in left/right margins.
 */
export function resolveCutMapLeaderCallouts(
  inlineLabels: readonly CutMapLabel[],
  stats: readonly RegionStat[],
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  height: number,
  mapping: Pick<SectorMapping, 'apexX' | 'apexY' | 'sectorRad' | 'pxPerCm' | 'height' | 'width' | 'depthCm' | 'invertLR'>,
  measure: (text: string) => { w: number; h: number },
  obstacles: readonly MapBox[],
  still: boolean,
  invertLR = false,
  gateTagText: string | null = null,
): { inline: CutMapLabel[]; leaders: CutMapLeaderLabel[] } {
  if (!still || width < 90 || height < 60) {
    return { inline: [...inlineLabels], leaders: [] };
  }
  const paps = splitPapillaryClusters(lut, ids, width, invertLR, mapping.pxPerCm);
  const inline = [...inlineLabels];
  const inlineIds = new Set<number>(inline.map((l) => l.id));

  const candidates: { id: Structure; text: string; ax: number; ay: number; prio: number; isPapSplit?: boolean }[] = [];
  for (const p of paps) {
    if (gateTagText && p.text === gateTagText) continue;
    candidates.push({ id: p.id, text: p.text, ax: p.ax, ay: p.ay, prio: 0, isPapSplit: true });
  }
  const statById = new Map<number, RegionStat>(stats.map((s) => [s.id, s]));
  for (let idx = 0; idx < LEADER_PRIORITY.length; idx++) {
    const id = LEADER_PRIORITY[idx]!;
    if (id === Structure.PapillaryMuscle && paps.length === 2) continue;
    if (inlineIds.has(id)) continue;
    const s = statById.get(id);
    const text = frozenCutMapLabel(id);
    if (!s || !text || s.count < 12) continue;
    if (gateTagText && text === gateTagText) continue;
    const pt = findInteriorStructurePixel(
      lut,
      ids,
      width,
      height,
      id,
      s.cx,
      s.cy,
      s.minX ?? 0,
      s.maxX ?? width - 1,
      s.minY,
      s.maxY,
    );
    if (!pt) continue;
    candidates.push({ id, text, ax: pt.x, ay: pt.y, prio: idx + 1 });
  }
  if (!candidates.length) return { inline, leaders: [] };
  candidates.sort((a, b) => a.prio - b.prio);
  const picked = candidates.slice(0, MAX_CUTMAP_LEADER_LABELS);

  // Include every 1 cm minor depth-ruler tick alongside numbered ticks and inline labels so marginal leaders stay clear.
  const minorTickBlockers: MapBox[] = depthRuler(mapping, mapping.depthCm).map((t) => ({
    x0: Math.min(t.x0, t.x1) - 2,
    y0: Math.min(t.y0, t.y1) - 2,
    x1: Math.max(t.x0, t.x1) + 2,
    y1: Math.max(t.y0, t.y1) + 2,
  }));
  const blockers: MapBox[] = [
    ...obstacles,
    ...minorTickBlockers,
    ...inline
      .filter((l) => !(paps.length === 2 && l.id === Structure.PapillaryMuscle))
      .map((l) => {
        const sz = measure(l.text);
        return {
          x0: l.x - sz.w / 2 - 2,
          y0: l.y - sz.h / 2 - 1,
          x1: l.x + sz.w / 2 + 2,
          y1: l.y + sz.h / 2 + 1,
        };
      }),
  ];
  const collides = (a: MapBox, b: MapBox) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
  const free = (box: MapBox) => !blockers.some((b) => collides(box, b));

  const tanHalf = Math.tan(mapping.sectorRad / 2);
  const placedLeaders: (CutMapLeaderLabel & { isPapSplit?: boolean })[] = [];

  const tryPlaceOnSide = (
    c: (typeof picked)[number],
    side: 'left' | 'right',
    minNextY: number,
  ): { leader: CutMapLeaderLabel & { isPapSplit?: boolean }; box: MapBox; nextY: number } | null => {
    const { w, h } = measure(c.text);
    const marginX = side === 'left' ? 5 : width - 5;
    // Never reverse elbow past anchor or let the marginal label overlap the anchor dot.
    if (side === 'left' ? c.ax <= marginX + w + 6 : c.ax >= marginX - w - 6) return null;
    const boxAt = (y: number): MapBox =>
      side === 'left'
        ? { x0: marginX - 2, y0: y - h / 2 - 1, x1: marginX + w + 2, y1: y + h / 2 + 1 }
        : { x0: marginX - w - 2, y0: y - h / 2 - 1, x1: marginX + 2, y1: y + h / 2 + 1 };
    // Also ensure the horizontal leader stem itself does not slice straight across any left depth-ruler numeral.
    const stemClear = (y: number): boolean => {
      if (side !== 'left') return true;
      const stemBox: MapBox = { x0: marginX + w, y0: y - 3, x1: Math.max(marginX + w + 2, c.ax - 3), y1: y + 3 };
      return !obstacles.some((o) => collides(stemBox, o));
    };
    const baseY = Math.max(minNextY, Math.min(height - 10, c.ay));
    let chosenY: number | null = null;
    const stepY = Math.max(4, Math.ceil(h * 0.45));
    for (let d = 0; d <= 56; d += stepY) {
      const tries = d === 0 ? [baseY] : [baseY + d, baseY - d];
      for (const ty of tries) {
        if (ty < Math.max(10, minNextY) || ty > height - 10) continue;
        const b = boxAt(ty);
        if (b.x0 >= 0 && b.x1 <= width && free(b) && stemClear(ty)) {
          chosenY = ty;
          break;
        }
      }
      if (chosenY !== null) break;
    }
    if (chosenY === null) return null;
    const box = boxAt(chosenY);
    const rimOffset = Math.max(0, chosenY - mapping.apexY) * tanHalf;
    const rawElbow =
      side === 'left'
        ? Math.max(marginX + w + 5, Math.min(c.ax - 4, mapping.apexX - rimOffset * 0.72))
        : Math.min(marginX - w - 5, Math.max(c.ax + 4, mapping.apexX + rimOffset * 0.72));
    const elbowX =
      side === 'left'
        ? Math.max(marginX + w + 4, Math.min(c.ax - 2, rawElbow))
        : Math.min(marginX - w - 4, Math.max(c.ax + 2, rawElbow));
    return {
      leader: {
        id: c.id,
        text: c.text,
        ax: c.ax,
        ay: c.ay,
        elbowX,
        lx: marginX,
        ly: chosenY,
        side,
        isPapSplit: c.isPapSplit,
      },
      box,
      nextY: chosenY + h + 3,
    };
  };

  let leftMinY = 12;
  let rightMinY = 12;
  const sorted = [...picked].sort((a, b) => a.ay - b.ay);
  for (const c of sorted) {
    const preferred: 'left' | 'right' = c.ax < mapping.apexX ? 'left' : 'right';
    const fallback: 'left' | 'right' = preferred === 'left' ? 'right' : 'left';
    const hit =
      tryPlaceOnSide(c, preferred, preferred === 'left' ? leftMinY : rightMinY) ??
      tryPlaceOnSide(c, fallback, fallback === 'left' ? leftMinY : rightMinY);
    if (!hit) continue;
    blockers.push(hit.box);
    if (hit.leader.side === 'left') leftMinY = Math.max(leftMinY, hit.nextY);
    else rightMinY = Math.max(rightMinY, hit.nextY);
    placedLeaders.push(hit.leader);
  }

  // Only suppress generic inline 'MP' when BOTH split papillary leaders (`Pap. AL` and `Pap. PM`) actually placed.
  const placedPapCount = placedLeaders.filter((l) => l.isPapSplit).length;
  const finalInline =
    paps.length === 2 && placedPapCount === 2
      ? inline.filter((l) => l.id !== Structure.PapillaryMuscle)
      : inline;
  const finalLeaders: CutMapLeaderLabel[] = (
    placedPapCount === 1 ? placedLeaders.filter((l) => !l.isPapSplit) : placedLeaders
  ).map(({ isPapSplit: _omit, ...rest }) => rest);

  return { inline: finalInline, leaders: finalLeaders };
}

/** The four chambers, named before anything else. */
const CHAMBERS = new Set<Structure>([Structure.LvCavity, Structure.RvCavity, Structure.LaCavity, Structure.RaCavity]);
/** The rest of the blood the view is about, named next: the outflow tracts, the great vessels and caval veins, the effusion. */
const NAMED_FIRST = new Set<Structure>([
  Structure.Lvot,
  Structure.Rvot,
  Structure.AorticRoot,
  Structure.AscendingAorta,
  Structure.AorticArch,
  Structure.DescendingAorta,
  Structure.PulmonaryArtery,
  Structure.Ivc,
  Structure.Svc,
  Structure.HepaticVein,
  Structure.PericardialEffusion,
]);

/**
 * The order in which the cut map names its regions (lower first; `placeLabels` breaks ties by size): the chambers, then
 * the outflow tracts, great vessels and effusion, then the walls, apex, valves, papillary muscles and the other named
 * structures, and the liver last. On the narrow map a large liver or a long «Pericardio» (no longer named) took the
 * place of the chamber the view is about («VI» in PSAX-MV, «VD» in subcostal 4C, «Ápex» in A2C), and in the tamponade
 * mitral short axis, taken from the PLAX space, the effusion, the IVC and the descending aorta took the systolic LV's.
 */
export function cutMapLabelRank(id: Structure): number {
  if (id === Structure.Liver) return 3;
  if (CHAMBERS.has(id)) return 0;
  return NAMED_FIRST.has(id) ? 1 : 2;
}

/** A box on the map (pixels): the space a label takes, or a mark a label must leave clear. */
export interface MapBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * Labels of the regions large enough to name, each on a pixel of its own region (the centroid of a curved
 * wall falls in the cavity), in order of `rank` and largest first within a rank (by size alone without one), and none
 * over another label or over the `obstacles`: a label that would cover one slides along its region (a third of the
 * region's height up or down, then, when the stats carry its width, a third of it left or right, then both at once
 * along the diagonals) before giving up. Regions labelled last time keep their label down to half the size threshold,
 * so a wall that breathes around the threshold does not blink. `ids` is the per-sample id the regions were counted on
 * (the structure map, or the LV segments of `segmentMap.ts`) and `labelOf` names an id (`cutMapLabel` by default).
 * `minPixels` is one threshold for every region, or one per id (`cutMapLabelFloor`).
 */
export function placeLabels(
  stats: RegionStat[],
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  minPixels: number | ((id: number) => number),
  measure: (text: string) => { w: number; h: number },
  keep: ReadonlySet<number> = new Set(),
  labelOf: (id: Structure) => string | undefined = cutMapLabel,
  rank?: (id: Structure) => number,
  obstacles: readonly MapBox[] = [],
): CutMapLabel[] {
  const floor = typeof minPixels === 'number' ? () => minPixels : minPixels;
  const wanted = stats
    .filter(
      (s) => s.count >= (keep.has(s.id) ? floor(s.id) / 2 : floor(s.id)) && labelOf(s.id) !== undefined,
    )
    .sort((a, b) => (rank ? rank(a.id) - rank(b.id) : 0) || b.count - a.count);
  if (!wanted.length) return [];
  const height = lut.length / width;
  // Guard by label text so AHA segment IDs 1..17 (which collide numerically with Structure enum values like
  // MitralAnterior=13, AorticValve=15, TricuspidValve=16, AorticRoot=17) never trigger structure-only logic on `segIds`.
  const isStructureMap = labelOf(Structure.LvCavity) === 'VI';
  // The posterior SVC sliver in apical four-chamber cuts remains inspectable by hover.
  // Use label-sized regions: a few peripheral liver pixels can appear even in RV-focused cuts.
  const svc = isStructureMap ? wanted.findIndex((s) => s.id === Structure.Svc) : -1;
  if (
    svc >= 0 &&
    !wanted.some((s) => s.id === Structure.Liver || s.id === Structure.Ivc) &&
    wanted.filter((s) => CHAMBERS.has(s.id)).length === CHAMBERS.size
  ) wanted.splice(svc, 1);
  const isFrozenLandmarkMode = isStructureMap && typeof minPixels === 'function';
  const isAvAoMap =
    isStructureMap && labelOf(Structure.AorticValve) === 'VAo' && labelOf(Structure.AorticRoot) === 'Ao';
  const avStat = isAvAoMap ? wanted.find((s) => s.id === Structure.AorticValve) : undefined;
  const aoStat = isAvAoMap ? wanted.find((s) => s.id === Structure.AorticRoot) : undefined;
  const aoW = aoStat && aoStat.minX !== undefined && aoStat.maxX !== undefined ? aoStat.maxX - aoStat.minX : 0;
  const aoH = aoStat ? aoStat.maxY - aoStat.minY : 0;
  // Concentric aortic valve inside the circular aortic root (frozen PSAX-AV): VAo's centroid sits within the inner
  // core of Ao on all four sides (never true in long-axis PLAX/A5C/A3C, where the valve sits at one end of the root).
  // Resolving the pair together lets Ao slide around VAo onto a clear rim pixel so VAo is visible alongside Ao.
  const concentricAvAo =
    !!avStat &&
    !!aoStat &&
    aoW > 0 &&
    aoH > 0 &&
    Math.abs(avStat.cx - aoStat.cx) <= aoW * 0.2 &&
    Math.abs(avStat.cy - aoStat.cy) <= aoH * 0.2;

  // one pass over the map: for every wanted region, the pixels nearest to its centroid and to the centroid
  // shifted a third of the region's height up and down, of its width left and right, and both (the fallbacks when the
  // first spot is taken). Without the diagonals, keeping clear of the index dot and the depth numbers cost names: the
  // main structures named fell from 88.8% to 86.8% (frozen, 10 cases × 13 views at 245 × 176)
  const anchors = new Map<number, { ax: number; ay: number; d: number; x: number; y: number }[]>();
  for (const s of wanted) {
    const dy = (s.maxY - s.minY) / 3;
    const offsets: [number, number][] = [
      [0, 0],
      [0, -dy],
      [0, dy],
    ];
    if (s.minX !== undefined && s.maxX !== undefined) {
      const dx = (s.maxX - s.minX) / 3;
      offsets.push([-dx, 0], [dx, 0], [-dx, -dy], [dx, -dy], [-dx, dy], [dx, dy]);
      if (concentricAvAo && (s === aoStat || s === avStat)) {
        const rx = (s.maxX - s.minX) / 2;
        const ry = (s.maxY - s.minY) / 2;
        offsets.push([0, -ry], [0, ry], [-rx, 0], [rx, 0], [-rx, -ry], [rx, -ry], [-rx, ry], [rx, ry]);
      }
    }
    anchors.set(
      s.id,
      offsets.map(([ox, oy]) => ({
        ax: s.cx + ox,
        ay: s.cy + oy,
        d: Infinity,
        x: s.cx + ox,
        y: s.cy + oy,
      })),
    );
  }
  const n = lut.length;
  for (let i = 0; i < n; i++) {
    const k = lut[i]!;
    if (k < 0) continue;
    const list = anchors.get(ids[k] ?? 0);
    if (!list) continue;
    const x = i % width,
      y = (i / width) | 0;
    for (const a of list) {
      const d = (x - a.ax) ** 2 + (y - a.ay) ** 2;
      if (d < a.d) {
        a.d = d;
        a.x = x;
        a.y = y;
      }
    }
  }
  const placed: MapBox[] = [...obstacles];
  const out: CutMapLabel[] = [];
  const boxOf = (x: number, y: number, w: number, h: number): MapBox => ({
    x0: x - w / 2 - 2,
    y0: y - h / 2 - 1,
    x1: x + w / 2 + 2,
    y1: y + h / 2 + 1,
  });
  const collides = (a: MapBox, b: MapBox) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
  const free = (box: MapBox) => !placed.some((p) => collides(box, p));
  const inBounds = (box: MapBox) => box.x0 >= 0 && box.x1 <= width - 1 && box.y0 >= 0 && box.y1 <= height - 1;
  /** True when all four corners of the label's padded box sit inside the curved polar sector (`lut >= 0`). */
  const inSector = (x: number, y: number, w: number, h: number) => {
    const x0 = Math.floor(x - w / 2 - 2);
    const x1 = Math.ceil(x + w / 2 + 2);
    const y0 = Math.floor(y - h / 2 - 1);
    const y1 = Math.ceil(y + h / 2 + 1);
    if (x0 < 0 || x1 >= width || y0 < 0 || y1 >= height) return false;
    return (
      lut[y0 * width + x0]! >= 0 &&
      lut[y0 * width + x1]! >= 0 &&
      lut[y1 * width + x0]! >= 0 &&
      lut[y1 * width + x1]! >= 0
    );
  };
  /** Nearest pixel of `stat` whose box clears `placed`, canvas bounds, an optional companion box, and optionally the curved sector rim. */
  const nearestFreePixel = (
    stat: RegionStat,
    w: number,
    h: number,
    avoid?: MapBox,
    requireSector = false,
  ): { x: number; y: number; box: MapBox } | null => {
    const x0 = Math.max(0, stat.minX ?? 0);
    const x1 = Math.min(width - 1, stat.maxX ?? width - 1);
    const y0 = Math.max(0, stat.minY);
    const y1 = Math.min(height - 1, stat.maxY);
    // Keep thin structures (<= 1500 px, e.g. valves, chords, TIA, concentric Ao rim) pixel-exact so stride
    // never skips a 1–2 px ridge; use independent per-axis strides only on large solid regions.
    const dense = stat.count <= 1500;
    const stepX = dense ? 1 : Math.max(1, Math.floor((x1 - x0) / 80));
    const stepY = dense ? 1 : Math.max(1, Math.floor((y1 - y0) / 80));
    let best: { x: number; y: number; box: MapBox; d: number } | null = null;
    for (let y = y0; y <= y1; y += stepY) {
      const row = y * width;
      for (let x = x0; x <= x1; x += stepX) {
        const k = lut[row + x]!;
        if (k < 0 || ids[k] !== stat.id) continue;
        const d = (x - stat.cx) ** 2 + (y - stat.cy) ** 2;
        if (best && d >= best.d) continue;
        const box = boxOf(x, y, w, h);
        if (!inBounds(box) || !free(box) || (avoid && collides(box, avoid))) continue;
        if (requireSector && !inSector(x, y, w, h)) continue;
        best = { x, y, box, d };
      }
    }
    return best ? { x: best.x, y: best.y, box: best.box } : null;
  };
  const placeOne = (s: RegionStat) => {
    const text = labelOf(s.id)!;
    const { w, h } = measure(text);
    const list = anchors.get(s.id)!;
    let hasFreeAnchor = false;
    // Pass 1: prefer a precomputed anchor whose full padded box stays inside the curved sector arc.
    // Track `hasFreeAnchor` so Pass 2 only slides unblocked rim-overflowing labels inward and never
    // turns into full-region obstacle rescue on live maps (preserving SegmentAnchors stability).
    for (const a of list) {
      const box = boxOf(a.x, a.y, w, h);
      if (!free(box)) continue;
      hasFreeAnchor = true;
      if (!inBounds(box) || !inSector(a.x, a.y, w, h)) continue;
      placed.push(box);
      out.push({ id: s.id, text, x: a.x, y: a.y });
      return true;
    }
    // Pass 2: on structure maps where at least one precomputed anchor is unblocked, slide to the nearest
    // region pixel fully contained inside the curved sector so rim-hugging labels never clip past the arc.
    if (isStructureMap && hasFreeAnchor) {
      const inSecSpot = nearestFreePixel(s, w, h, undefined, true);
      if (inSecSpot) {
        placed.push(inSecSpot.box);
        out.push({ id: s.id, text, x: inSecSpot.x, y: inSecSpot.y });
        return true;
      }
    }
    // Pass 3: fallback for tiny near-apex structures that physically cannot fit all 4 corners inside the apex
    // (prefer canvas-contained anchors before a bare free anchor).
    if (hasFreeAnchor) {
      for (const a of list) {
        const box = boxOf(a.x, a.y, w, h);
        if (free(box) && inBounds(box)) {
          placed.push(box);
          out.push({ id: s.id, text, x: a.x, y: a.y });
          return true;
        }
      }
      for (const a of list) {
        const box = boxOf(a.x, a.y, w, h);
        if (!free(box)) continue;
        placed.push(box);
        out.push({ id: s.id, text, x: a.x, y: a.y });
        return true;
      }
    }
    // On frozen structure maps, recover blocked labels via exact free-pixel search (preferring curved-sector
    // containment first) without disturbing live stabilization or AHA segment maps. Chambers, vessels and
    // defining landmarks retain the out-of-sector fallback; walls recover only when an in-sector pixel exists.
    if (isFrozenLandmarkMode) {
      const allowOutOfSector = (rank && rank(s.id) <= 1) || FROZEN_LANDMARKS.has(s.id);
      const spot =
        nearestFreePixel(s, w, h, undefined, true) ?? (allowOutOfSector ? nearestFreePixel(s, w, h) : null);
      if (spot) {
        placed.push(spot.box);
        out.push({ id: s.id, text, x: spot.x, y: spot.y });
        return true;
      }
    }
    return false;
  };
  const placeConcentricAvAo = () => {
    if (!aoStat || !avStat) return;
    const avText = labelOf(avStat.id)!;
    const aoText = labelOf(aoStat.id)!;
    const avSize = measure(avText);
    const aoSize = measure(aoText);
    const tryPair = (requireSector: boolean): boolean => {
      const seenAv = new Set<number>();
      const avCandidates: { x: number; y: number }[] = [...anchors.get(avStat.id)!];
      if (requireSector) {
        const avInSec = nearestFreePixel(avStat, avSize.w, avSize.h, undefined, true);
        if (avInSec) avCandidates.push({ x: avInSec.x, y: avInSec.y });
      }
      for (const aAv of avCandidates) {
        const avKey = Math.round(aAv.y) * width + Math.round(aAv.x);
        if (seenAv.has(avKey)) continue;
        seenAv.add(avKey);
        const avBox = boxOf(aAv.x, aAv.y, avSize.w, avSize.h);
        if (!free(avBox) || !inBounds(avBox)) continue;
        if (requireSector && !inSector(aAv.x, aAv.y, avSize.w, avSize.h)) continue;
        // Always prefer an in-sector placement for Ao even on the VAo fallback pass.
        for (const aoSecOnly of requireSector ? [true] : [true, false]) {
          for (const aAo of anchors.get(aoStat.id)!) {
            const aoBox = boxOf(aAo.x, aAo.y, aoSize.w, aoSize.h);
            if (!free(aoBox) || !inBounds(aoBox) || collides(avBox, aoBox)) continue;
            if (aoSecOnly && !inSector(aAo.x, aAo.y, aoSize.w, aoSize.h)) continue;
            placed.push(avBox, aoBox);
            out.push(
              { id: aoStat.id, text: aoText, x: aAo.x, y: aAo.y },
              { id: avStat.id, text: avText, x: aAv.x, y: aAv.y },
            );
            return true;
          }
          const aoSpot = nearestFreePixel(aoStat, aoSize.w, aoSize.h, avBox, aoSecOnly);
          if (aoSpot) {
            placed.push(avBox, aoSpot.box);
            out.push(
              { id: aoStat.id, text: aoText, x: aoSpot.x, y: aoSpot.y },
              { id: avStat.id, text: avText, x: aAv.x, y: aAv.y },
            );
            return true;
          }
        }
      }
      return false;
    };
    if (tryPair(true) || tryPair(false)) return;
    // When only one fits in a narrow concentric cut, keep the root label (rank 1) unless VAo alone fits.
    placeOne(aoStat);
    placeOne(avStat);
  };
  if (!rank) {
    // Without a rank function (e.g. on-image anatomy pills sorted by size), resolve the concentric pair
    // right at aoStat's natural position in `wanted` rather than deferring it behind smaller regions.
    for (const s of wanted) {
      if (concentricAvAo && s === avStat) continue;
      if (concentricAvAo && s === aoStat) {
        placeConcentricAvAo();
        continue;
      }
      placeOne(s);
    }
  } else {
    const aoRank = aoStat ? rank(aoStat.id) : 0;
    let avAoDone = !concentricAvAo;
    for (const s of wanted) {
      if (concentricAvAo && (s === aoStat || s === avStat)) continue;
      // Place the concentric (Ao, VAo) pair right after all other rank-0/rank-1 structures so VAo never
      // displaces a chamber or another great vessel / outflow tract (e.g. TSVD in suprasternal arch).
      if (!avAoDone && rank(s.id) > aoRank) {
        placeConcentricAvAo();
        avAoDone = true;
      }
      placeOne(s);
    }
    if (!avAoDone) placeConcentricAvAo();
  }
  return out;
}

/**
 * The labels to draw, in their order of priority, without any that would cover one already kept (decision 188).
 * `placeLabels` keeps each frame free of overlaps, but each label is drawn at the medoid of its places over one beat
 * (decision 181), and two settled on places from different frames can land on each other. The later one is dropped.
 */
export function withoutOverlaps<T extends { text: string; x: number; y: number }>(
  labels: readonly T[],
  measure: (text: string) => { w: number; h: number },
): T[] {
  const kept: T[] = [];
  const boxes: MapBox[] = [];
  for (const l of labels) {
    const { w, h } = measure(l.text);
    const box = {
      x0: l.x - w / 2 - 2,
      y0: l.y - h / 2 - 1,
      x1: l.x + w / 2 + 2,
      y1: l.y + h / 2 + 1,
    };
    if (boxes.some((b) => box.x0 < b.x1 && box.x1 > b.x0 && box.y0 < b.y1 && box.y1 > b.y0))
      continue;
    boxes.push(box);
    kept.push(l);
  }
  return kept;
}

/**
 * Stabilization is a preference for a location, not an anatomical assignment.
 * Keep its centre on the observed structure and clear of `obstacles` and already-placed labels, or hide the label if
 * that structure moved farther than a short local correction could explain.
 */
export function labelsOnCurrentSection(
  labels: readonly CutMapLabel[],
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  pixelsPerCm: number,
  measure: (text: string) => { w: number; h: number },
  obstacles: readonly MapBox[] = [],
): CutMapLabel[] {
  const height = lut.length / width;
  const radius = Math.min(48, Math.max(2, Math.ceil(0.7 * pixelsPerCm)));
  const step = radius > 16 ? 2 : 1;
  const blockers: MapBox[] = [...obstacles];
  const placed: CutMapLabel[] = [];
  for (const label of labels) {
    const box = measure(label.text);
    const halfW = box.w / 2 + 2;
    const halfH = box.h / 2 + 1;
    const left = Math.ceil(halfW);
    const right = width - 1 - left;
    const top = Math.ceil(halfH);
    const bottom = height - 1 - top;
    const x = Math.round(label.x);
    const y = Math.round(label.y);
    const contains = (px: number, py: number) => {
      const sample = lut[py * width + px]!;
      return sample >= 0 && ids[sample] === label.id;
    };
    const boxInSector = (cx: number, cy: number) => {
      const x0 = Math.floor(cx - halfW);
      const x1 = Math.ceil(cx + halfW);
      const y0 = Math.floor(cy - halfH);
      const y1 = Math.ceil(cy + halfH);
      if (x0 < 0 || x1 >= width || y0 < 0 || y1 >= height) return false;
      return (
        lut[y0 * width + x0]! >= 0 &&
        lut[y0 * width + x1]! >= 0 &&
        lut[y1 * width + x0]! >= 0 &&
        lut[y1 * width + x1]! >= 0
      );
    };
    const clearOfBlockers = (cx: number, cy: number) => {
      if (!blockers.length) return true;
      const x0 = cx - halfW;
      const y0 = cy - halfH;
      const x1 = cx + halfW;
      const y1 = cy + halfH;
      for (let i = 0; i < blockers.length; i++) {
        const o = blockers[i]!;
        if (x0 < o.x1 && x1 > o.x0 && y0 < o.y1 && y1 > o.y0) return false;
      }
      return true;
    };
    const accept = (chosen: CutMapLabel) => {
      placed.push(chosen);
      blockers.push({
        x0: chosen.x - halfW,
        y0: chosen.y - halfH,
        x1: chosen.x + halfW,
        y1: chosen.y + halfH,
      });
    };
    const fastOk =
      x >= left && x <= right && y >= top && y <= bottom && contains(x, y) && clearOfBlockers(label.x, label.y);
    if (fastOk && boxInSector(label.x, label.y)) {
      accept(label);
      continue;
    }
    // When the stabilized spot is already valid on its structure & clear of obstacles but overhangs the curved
    // sector rim, cap the inward nudge to a tight local window (<= half-extent + 4 px) so narrow apex labels
    // never pay a full 48 px per-frame scan or jump wildly across diastole/systole.
    const searchRadius = fastOk
      ? Math.min(radius, Math.ceil(Math.max(halfW, halfH)) + 4)
      : radius;
    const searchStep = fastOk ? Math.max(step, 2) : step;
    let closestInSec = searchRadius * searchRadius + 1;
    let anchorInSec: CutMapLabel | undefined;
    let closestAny = searchRadius * searchRadius + 1;
    let anchorAny: CutMapLabel | undefined = fastOk ? label : undefined;
    if (fastOk) closestAny = 0;
    const pyStart = Math.max(top, y - searchRadius);
    const pxStart = Math.max(left, x - searchRadius);
    const py0 = searchStep === 2 && ((pyStart - y) & 1) !== 0 ? pyStart + 1 : pyStart;
    const px0 = searchStep === 2 && ((pxStart - x) & 1) !== 0 ? pxStart + 1 : pxStart;
    const pyEnd = Math.min(bottom, y + searchRadius);
    const pxEnd = Math.min(right, x + searchRadius);
    for (let py = py0; py <= pyEnd; py += searchStep) {
      for (let px = px0; px <= pxEnd; px += searchStep) {
        const d = (px - x) ** 2 + (py - y) ** 2;
        if (d >= closestInSec && d >= closestAny) continue;
        if (!contains(px, py) || !clearOfBlockers(px, py)) continue;
        if (d < closestInSec && boxInSector(px, py)) {
          closestInSec = d;
          anchorInSec = { ...label, x: px, y: py };
        } else if (!fastOk && d < closestAny) {
          closestAny = d;
          anchorAny = { ...label, x: px, y: py };
        }
      }
    }
    const chosen = anchorInSec ?? anchorAny;
    if (chosen) accept(chosen);
  }
  return placed;
}

export interface MapPoint {
  x: number;
  y: number;
}

export interface MapSegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * The acquisition controls the beam marks are drawn from: the displayed frame's, never the live console's. The probe's
 * skin position says whether the window is apical (the gate's name of an LV wall subdivision).
 */
export type BeamAcquisition = Pick<
  FrameAcquisition,
  'modality' | 'cursorThetaRad' | 'gateDepthCm' | 'spectral' | 'color' | 'anatomicalMmode'
> & {
  probe?: Pick<FrameAcquisition['probe'], 'u' | 'v'>;
  settings?: Pick<FrameAcquisition['settings'], 'frequencyMHz'>;
};

/** A name drawn on the map beside a mark, centred at `x, y` (map pixels). */
export interface MapTag {
  text: string;
  x: number;
  y: number;
}

/**
 * The marks the image overlay draws on the beam, placed on the cut map: where the M-mode or Doppler cursor runs, where
 * the PW/TDI sample volume sits, where the colour box lies and which side the probe index points to, so the learner
 * sees which structure they fall on. Map pixels, from the map's own `SectorMapping`.
 */
export interface BeamMarks {
  /** The probe-index dot beside the apex, on the side the image puts it. */
  dot: MapPoint;
  /** The strip cursor from 0.3 cm to the bottom of the sector (M-mode, CMM, PW, CW, TDI), as on the image. */
  line: (MapSegment & { kind: 'm-mode' | 'spectral' }) | null;
  /** The PW/TDI sample volume: one bar across the beam at each end. CW has none: it integrates the whole line. */
  gate: MapSegment[];
  /** CW has a focus but no discrete sample volume. Ambiguous PW gates stay separate from the primary gate. */
  focus?: MapPoint[];
  ghostGates?: MapSegment[];
  /** The colour box outline, closed (the last point repeats the first). Colour mode only, as on the image. */
  box: MapPoint[] | null;
  /**
   * The short name of the structure the PW/TDI sample volume is in, beside the gate (`gateTagText`), when the gate is
   * known and the structure has one. Null otherwise.
   */
  tag: MapTag | null;
}

/**
 * Half-length of a gate bar across the beam. The usual 0.4 cm gate is ~5 px along the beam on the map, so bars wider
 * than that read as a gate and not as a dot.
 */
export const GATE_BAR_HALF_PX = 5;
/** Clear space between the end of a gate bar and the box of the gate's name. */
const GATE_TAG_GAP_PX = 3;
/** Points per arc of the colour box outline (the image's `drawArcBox` uses as many). */
const BOX_ARC_STEPS = 16;

/** The LV wall subdivisions: the map fills them as one myocardium and names one only at an apical TDI site. */
const LV_WALL_SUBDIVISIONS = new Set<number>([
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
]);

/**
 * The structure the PW/TDI sample volume is in, read as the technique check reads it, so the name beside the gate never
 * contradicts the verdict of a measurement: in PW, the subannular blood of the ejection peak when the gate has forward
 * systolic flow (the LVOT check reads that one, and a gate at the LVOT reads «TSVI» even when the annulus carries the
 * valve past it at peak flow); otherwise the structure at the gate at peak flow over the cycle (stable through the beat),
 * then the one on the displayed frame.
 */
export function gateStructure(modality: BeamAcquisition['modality'], gate: GateInfo): number {
  const ejection = modality === 'pw' ? gate.pwEjection?.structure : undefined;
  if (ejection !== undefined && ejection !== Structure.None) return ejection;
  return gate.peakFlowStructure ?? gate.structure;
}

/** The frame's segment channel and its polar grid (a `SimOutput` has both). */
export interface GateSegments {
  segment: Uint8Array;
  polar: PolarGeometry;
}

/**
 * The 16-segment id most samples of the PW/TDI gate carry on the frame's segment channel (samples without a segment
 * left out), or 0 when the channel is empty (live frames without segment or pill consumers, the Rodero heart).
 */
function gateSegment(acq: BeamAcquisition, seg: GateSegments): number {
  const p = seg.polar;
  if (seg.segment.length !== p.lines * p.samples) return 0;
  const half = p.sectorRad / 2;
  const th = clampCursorTheta(acq.cursorThetaRad, p.sectorRad);
  if (!Number.isFinite(th)) return 0;
  const li = Math.min(p.lines - 1, Math.max(0, Math.round(((th + half) / p.sectorRad) * p.lines - 0.5)));
  const at = (r: number) => Math.min(p.samples - 1, Math.max(0, Math.round((r / p.depthCm) * p.samples - 0.5)));
  const gh = Number.isFinite(acq.spectral.gateLengthCm) ? acq.spectral.gateLengthCm / 2 : 0;
  const depth = clampGateDepth(acq.gateDepthCm, p.depthCm);
  const votes = new Map<number, number>();
  for (let si = at(depth - gh), s1 = at(depth + gh); si <= s1; si++) {
    const s = lv16FromCode(seg.segment[li * p.samples + si]!);
    if (s) votes.set(s, (votes.get(s) ?? 0) + 1);
  }
  let best = 0;
  let n = 0;
  for (const [s, c] of votes) if (c > n) [best, n] = [s, c];
  return best;
}

/**
 * The name written beside the PW/TDI gate: the image pill's short name of `gateStructure`, or null when it has none.
 * An LV wall subdivision («P. lat») is named only from an apical window, where it is the TDI site: the map does not
 * draw the subdivisions, and on a PLAX the inferolateral wall was named «pared lateral». With the frame's `segments`,
 * an inferior-wall gate on segment 5 or 11 reads «P. inferolat», as the image pill on that wall does
 * (`imageAnatomyIds`): an A3C TDI gate on segment 5 or 11 read «P. inf» beside a «P. inferolat» pill in 20/20 sites
 * (10 cases), the frame's segment there being 5 or 11 in 19/20. An empty channel keeps «P. inf».
 */
export function gateTagText(
  acq: BeamAcquisition,
  gate: GateInfo,
  segments?: GateSegments,
): string | null {
  if (!MODALITIES[acq.modality]?.gate) return null;
  const id = gateStructure(acq.modality, gate);
  if (LV_WALL_SUBDIVISIONS.has(id) && !(acq.probe && windowFromSkin(acq.probe.u, acq.probe.v) === 'apical'))
    return null;
  if (id === Structure.LvWallInferior && segments) {
    const s = gateSegment(acq, segments);
    if (s === 5 || s === 11) return imageAnatomyLabel(IMAGE_INFEROLATERAL_ID) ?? null;
  }
  return IMAGE_ANATOMY_LABELS[id as Structure] ?? null;
}

/** The box of the map's 11 px labels, roughly, for callers without a canvas (`CutMapView` measures the real one). */
const roughLabelBox = (text: string) => ({ w: text.length * 6.2 + 5, h: 17 });

/**
 * The beam marks of the displayed frame on the map. With the frame's `gate`, the PW/TDI sample volume is named
 * (`tag`): beside the gate, across the beam (along the bars) so it never sits on the cursor line, toward the side of
 * the canvas with more room, and inside the canvas. `measure` gives the box of a label in the map's label font;
 * `segments`, the frame's segment channel, names the inferolateral wall (`gateTagText`).
 */
export function beamMarks(
  m: SectorMapping,
  acq: BeamAcquisition | undefined,
  gate: GateInfo | null = null,
  measure: (text: string) => { w: number; h: number } = roughLabelBox,
  segments?: GateSegments,
): BeamMarks {
  const marks: BeamMarks = { dot: orientationMarker(m), line: null, gate: [], box: null, tag: null };
  if (!acq) return marks;
  const mode = MODALITIES[acq.modality];
  if (!mode) return marks;
  const th = clampCursorTheta(acq.cursorThetaRad, m.sectorRad);
  const depth = clampGateDepth(gate?.trackedDepthCm ?? acq.gateDepthCm, m.depthCm);
  if (acq.modality === 'm-mode' && acq.anatomicalMmode?.enabled) {
    const { p0, p1 } = ammEndpointsPx(m, acq.anatomicalMmode);
    marks.line = { x0: p0.x, y0: p0.y, x1: p1.x, y1: p1.y, kind: 'm-mode' };
  } else if (mode.strip && Number.isFinite(th)) {
    const a = polarToPixel(m, 0.3, th);
    const b = polarToPixel(m, m.depthCm, th);
    marks.line = { x0: a.x, y0: a.y, x1: b.x, y1: b.y, kind: mode.strip };
    const half = acq.spectral.gateLengthCm / 2;
    if (mode.gate && Number.isFinite(depth) && Number.isFinite(half)) {
      const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      const ux = -(b.y - a.y) / len;
      const uy = (b.x - a.x) / len;
      const bars = (centre: number, radius: number) => [centre - half, centre + half].map(r => {
        const g = polarToPixel(m, r, th);
        const nx = ux * radius, ny = uy * radius;
        return { x0: g.x - nx, y0: g.y - ny, x1: g.x + nx, y1: g.y + ny };
      });
      marks.gate = bars(depth, GATE_BAR_HALF_PX);
      if (acq.modality === 'pw' && acq.spectral.hprf) {
        const { ghostDepthsCm } = depthLimitedPulsedAcquisition(
          depth, acq.spectral.gateLengthCm, acq.settings?.frequencyMHz ?? DEFAULT_ACQUISITION.frequencyMHz,
          acq.spectral.scaleMps, undefined, true,
        );
        marks.ghostGates = ghostDepthsCm.flatMap(r => bars(r, 0.75 * GATE_BAR_HALF_PX));
      }
      const text = gate ? gateTagText(acq, gate, segments) : null;
      if (text) marks.tag = gateTag(m, polarToPixel(m, depth, th), ux, uy, text, measure(text));
    } else if (acq.modality === 'cw' && Number.isFinite(depth)) {
      marks.focus = cwFocusDiamond(m, depth, th);
    }
  } else if (mode.colorField && !mode.strip) {
    const { boxThetaMinRad: t0, boxThetaMaxRad: t1, boxRMinCm: r0, boxRMaxCm: r1 } =
      clampColorBox(acq.color, m.sectorRad, m.depthCm);
    if ([t0, t1, r0, r1].every(Number.isFinite)) {
      const box: MapPoint[] = [];
      for (let i = 0; i <= BOX_ARC_STEPS; i++)
        box.push(polarToPixel(m, r0, t0 + ((t1 - t0) * i) / BOX_ARC_STEPS));
      for (let i = BOX_ARC_STEPS; i >= 0; i--)
        box.push(polarToPixel(m, r1, t0 + ((t1 - t0) * i) / BOX_ARC_STEPS));
      box.push(box[0]!);
      marks.box = box;
    }
  }
  return marks;
}

/**
 * Where the gate's name goes: from the gate centre `c` along the bar direction `(ux, uy)` (unit, across the beam), far
 * enough that its box clears the bar's end, toward whichever side has more canvas, then kept inside the canvas.
 */
function gateTag(
  m: SectorMapping,
  c: MapPoint,
  ux: number,
  uy: number,
  text: string,
  box: { w: number; h: number },
): MapTag {
  // how far the canvas reaches from the gate centre along ±u
  const room = (s: number): number => {
    const dx = s * ux,
      dy = s * uy;
    const tx = dx > 1e-9 ? (m.width - c.x) / dx : dx < -1e-9 ? -c.x / dx : Infinity;
    const ty = dy > 1e-9 ? (m.height - c.y) / dy : dy < -1e-9 ? -c.y / dy : Infinity;
    return Math.min(tx, ty);
  };
  const side = room(1) >= room(-1) ? 1 : -1;
  // the box's half-extent along u, so the whole box clears the bar
  const reach = GATE_BAR_HALF_PX + GATE_TAG_GAP_PX + (box.w / 2) * Math.abs(ux) + (box.h / 2) * Math.abs(uy);
  const clamp = (v: number, lo: number, hi: number) => (lo > hi ? (lo + hi) / 2 : Math.min(hi, Math.max(lo, v)));
  return {
    text,
    x: clamp(c.x + side * ux * reach, box.w / 2, m.width - box.w / 2),
    y: clamp(c.y + side * uy * reach, box.h / 2, m.height - box.h / 2),
  };
}

/** Drop any structure label that duplicates the gate tag text or collides with the gate tag or PW/TDI gate bars. */
export function labelsClearOf<T extends MapTag>(
  labels: readonly T[],
  tag: MapTag | null,
  measure: (text: string) => { w: number; h: number },
  gate: readonly MapSegment[] = [],
): T[] {
  let kept = [...labels];
  if (gate.length > 0) {
    let gx0 = Infinity;
    let gy0 = Infinity;
    let gx1 = -Infinity;
    let gy1 = -Infinity;
    for (const seg of gate) {
      if (
        !Number.isFinite(seg.x0) ||
        !Number.isFinite(seg.y0) ||
        !Number.isFinite(seg.x1) ||
        !Number.isFinite(seg.y1)
      ) {
        continue;
      }
      gx0 = Math.min(gx0, seg.x0, seg.x1);
      gy0 = Math.min(gy0, seg.y0, seg.y1);
      gx1 = Math.max(gx1, seg.x0, seg.x1);
      gy1 = Math.max(gy1, seg.y0, seg.y1);
    }
    if (gx0 <= gx1 && gy0 <= gy1) {
      const pad = 2.5;
      gx0 -= pad;
      gy0 -= pad;
      gx1 += pad;
      gy1 += pad;
      kept = kept.filter((l) => {
        const box = measure(l.text);
        const halfW = box.w / 2 + 2;
        const halfH = box.h / 2 + 1;
        return l.x + halfW <= gx0 || l.x - halfW >= gx1 || l.y + halfH <= gy0 || l.y - halfH >= gy1;
      });
    }
  }
  if (!tag) return kept;
  // Avoid printing the same cavity/structure name twice (white structure label + amber PW/TDI gate tag)
  const distinct = kept.filter((l) => l.text !== tag.text);
  return withoutOverlaps<MapTag>([tag, ...distinct], measure).slice(1) as T[];
}

/** A tick of the depth ruler, from the sector's left edge outward; every 5 cm, the depth written beside it. */
export interface RulerTick extends MapSegment {
  /** Right-aligned at `x`, centred on `y`. */
  number: MapTag | null;
}

/**
 * The depth ruler down the left edge of the sector: a tick outward every centimetre, 7 px long every five (with the
 * depth written right-aligned 3 px past its end) and 3.5 px otherwise, down to the bottom of the canvas. With
 * `withUnit` the numbers carry their unit (with the segments numbered, so they are not read as segments).
 */
export function depthRuler(m: SectorMapping, depthCm: number, withUnit = false): RulerTick[] {
  const half = m.sectorRad / 2;
  const ex = -Math.sin(half),
    ey = Math.cos(half);
  const ox = -Math.cos(half),
    oy = -Math.sin(half);
  const ticks: RulerTick[] = [];
  for (let d = 1; d <= depthCm; d++) {
    const len = d % 5 === 0 ? 7 : 3.5;
    const x = m.apexX + ex * d * m.pxPerCm,
      y = m.apexY + ey * d * m.pxPerCm;
    if (y > m.height) break;
    ticks.push({
      x0: x,
      y0: y,
      x1: x + ox * len,
      y1: y + oy * len,
      number:
        d % 5 === 0 ? { text: withUnit ? `${d} cm` : `${d}`, x: x + ox * (len + 3), y: y + oy * (len + 3) } : null,
    });
  }
  return ticks;
}

/** Width of a depth number in the ruler's 12 px JetBrains Mono, whose characters are 0.6 em wide. */
const rulerTextWidth = (text: string) => text.length * 7.2;

/**
 * What the names and the segment numbers keep clear of on the map: the probe-index dot with its 5.5 px halo, drawn over
 * them, and the depth ruler's numbers, which a label's dark halo hid. In PSAX «Pared VD» lay under the dot, and
 * «Hígado» or «Septo» over the «10» or the «5»: 11 names on the dot and 17 on a number (frozen, 10 cases × 13 views at
 * 245 × 176).
 */
export function labelObstacles(m: SectorMapping, depthCm: number, withUnit = false): MapBox[] {
  const dot = orientationMarker(m);
  const boxes: MapBox[] = [{ x0: dot.x - 6, y0: dot.y - 6, x1: dot.x + 6, y1: dot.y + 6 }];
  for (const t of depthRuler(m, depthCm, withUnit)) {
    const n = t.number;
    if (n) {
      boxes.push({
        x0: Math.min(n.x - rulerTextWidth(n.text) - 2, t.x0 - 2, t.x1 - 2),
        y0: Math.min(n.y - 7, t.y0 - 3, t.y1 - 3),
        x1: Math.max(n.x + 2, t.x0 + 2, t.x1 + 2),
        y1: Math.max(n.y + 7, t.y0 + 3, t.y1 + 3),
      });
    }
  }
  return boxes;
}

/**
 * The corners of the image's visible window (its sector canvas, `0..width × 0..height`) on the cut map, clockwise from
 * the top left of the image. The image and the map draw the same plane from the same apex, so one is the other scaled
 * about the apex by the ratio of their px/cm (mirrored if only one of them is inverted).
 */
export function imageWindowOnMap(image: SectorMapping, map: SectorMapping): MapPoint[] {
  const s = map.pxPerCm / image.pxPerCm;
  const sx = image.invertLR === map.invertLR ? s : -s;
  const at = (x: number, y: number): MapPoint => ({
    x: map.apexX + (x - image.apexX) * sx,
    y: map.apexY + (y - image.apexY) * s,
  });
  return [at(0, 0), at(image.width, 0), at(image.width, image.height), at(0, image.height)];
}

/** Points per arc of the sector polygon the zoom window is clipped to. */
const SECTOR_ARC_STEPS = 32;

/**
 * The zoomed image's window on the cut map, clipped to the sector and closed (the last point repeats the first), or null
 * when the image shows the whole sector (zoom 1): the map always draws the full sector with the probe at its apex, and
 * this outline says which part of it the zoomed image shows.
 */
export function zoomWindowOutline(image: SectorMapping, map: SectorMapping): MapPoint[] | null {
  const win = imageWindowOnMap(image, map);
  const x0 = Math.min(win[0]!.x, win[1]!.x),
    x1 = Math.max(win[0]!.x, win[1]!.x),
    y0 = win[0]!.y,
    y1 = win[2]!.y;
  const half = map.sectorRad / 2;
  const sector: MapPoint[] = [{ x: map.apexX, y: map.apexY }];
  for (let i = 0; i <= SECTOR_ARC_STEPS; i++)
    sector.push(polarToPixel(map, map.depthCm, -half + (map.sectorRad * i) / SECTOR_ARC_STEPS));
  const eps = 0.5;
  if (sector.every((p) => p.x >= x0 - eps && p.x <= x1 + eps && p.y >= y0 - eps && p.y <= y1 + eps))
    return null;
  const out = clipConvex(win, sector);
  if (out.length < 3) return null;
  out.push(out[0]!);
  return out;
}

/** Sutherland–Hodgman: the part of the polygon `subject` inside the convex polygon `clip` (either winding). */
function clipConvex(subject: MapPoint[], clip: MapPoint[]): MapPoint[] {
  let area = 0;
  for (let i = 0; i < clip.length; i++) {
    const a = clip[i]!,
      b = clip[(i + 1) % clip.length]!;
    area += a.x * b.y - b.x * a.y;
  }
  const sign = area < 0 ? -1 : 1;
  let out = subject;
  for (let i = 0; i < clip.length && out.length; i++) {
    const a = clip[i]!,
      b = clip[(i + 1) % clip.length]!;
    const side = (p: MapPoint) => sign * ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x));
    const input = out;
    out = [];
    for (let j = 0; j < input.length; j++) {
      const p = input[j]!,
        q = input[(j + 1) % input.length]!;
      const sp = side(p),
        sq = side(q);
      if (sp >= 0) out.push(p);
      if (sp >= 0 !== sq >= 0) {
        const t = sp / (sp - sq);
        out.push({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t });
      }
    }
  }
  return out;
}

/**
 * Separable box blur pass of half-width `radius` (zero-padded outside `[0, bw) x [0, bh)`).
 * Two passes approximate a smooth Gaussian/B-spline kernel that irons out coarse polar nearest-neighbor
 * staircases before extracting the anti-aliased `f = 0.5` iso-contour.
 */
function boxBlurPass(
  src: Float32Array,
  tmp: Float32Array,
  dst: Float32Array,
  bw: number,
  bh: number,
  radius: number,
): void {
  const inv = 1 / (2 * radius + 1);
  // Horizontal pass
  for (let y = 0; y < bh; y++) {
    const row = y * bw;
    let sum = 0;
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx >= 0 && dx < bw) sum += src[row + dx]!;
    }
    tmp[row] = sum * inv;
    for (let x = 1; x < bw; x++) {
      const addX = x + radius;
      const subX = x - radius - 1;
      if (addX < bw) sum += src[row + addX]!;
      if (subX >= 0) sum -= src[row + subX]!;
      tmp[row + x] = sum * inv;
    }
  }
  // Vertical pass
  for (let x = 0; x < bw; x++) {
    let sum = 0;
    for (let dy = -radius; dy <= radius; dy++) {
      if (dy >= 0 && dy < bh) sum += tmp[dy * bw + x]!;
    }
    dst[x] = sum * inv;
    for (let y = 1; y < bh; y++) {
      const addY = y + radius;
      const subY = y - radius - 1;
      if (addY < bh) sum += tmp[addY * bw + x]!;
      if (subY >= 0) sum -= tmp[subY * bw + x]!;
      dst[y * bw + x] = sum * inv;
    }
  }
}

/** Alpha-composite an anti-aliased outline pixel (`rgb`, `a` in `[0, 255]`) over existing `rgba`. */
function blendOutlinePixel(rgba: Uint8ClampedArray, j: number, rgb: Rgb, a: number): void {
  if (a <= 0) return;
  const o = j * 4;
  const dstA = rgba[o + 3]!;
  if (dstA === 0 || a >= 255) {
    rgba[o] = rgb[0];
    rgba[o + 1] = rgb[1];
    rgba[o + 2] = rgb[2];
    rgba[o + 3] = a;
    return;
  }
  const sa = a / 255;
  const da = (dstA / 255) * (1 - sa);
  const outA = sa + da;
  if (outA <= 0) return;
  const inv = 1 / outA;
  rgba[o] = Math.round((rgb[0] * sa + rgba[o]! * da) * inv);
  rgba[o + 1] = Math.round((rgb[1] * sa + rgba[o + 1]! * da) * inv);
  rgba[o + 2] = Math.round((rgb[2] * sa + rgba[o + 2]! * da) * inv);
  rgba[o + 3] = Math.round(outA * 255);
}

// Reusable module-level scratch buffers for `paintStructureOutline` (zero per-frame heap allocations on hover).
let outlineMineBuf = new Uint8Array(0);
let outlineFieldABuf = new Float32Array(0);
let outlineFieldTmpBuf = new Float32Array(0);
let outlineFieldBBuf = new Float32Array(0);

/**
 * The outline of one structure of the frame on a transparent layer the image overlay draws (decision 202):
 * renders a smooth, anti-aliased ~2 px contour along the smoothed `0.5` iso-level of the structure mask so
 * coarse nearest-neighbor polar grids never appear as jagged staircases over the B-mode image, while keeping
 * thin 1–2 px landmarks and narrow necks on larger structures crisp and complete.
 */
export function paintStructureOutline(
  rgba: Uint8ClampedArray,
  lut: Int32Array,
  structure: Uint8Array,
  width: number,
  id: number,
  rgb: Rgb = ACCENT_RGB,
): number {
  const n = lut.length;
  const height = width > 0 ? Math.floor(n / width) : 0;
  if (width <= 0 || height <= 0) return 0;
  if (outlineMineBuf.length < n) outlineMineBuf = new Uint8Array(n);
  const mine = outlineMineBuf;
  mine.fill(0, 0, n);
  // Build binary membership mask + bounding box in one pass
  let count = 0;
  let minX = width;
  let maxX = -1;
  let minY = height;
  let maxY = -1;
  for (let i = 0; i < n; i++) {
    const k = lut[i]!;
    if (k >= 0 && (structure[k] ?? 0) === id) {
      mine[i] = 1;
      count++;
      const y = (i / width) | 0;
      const x = i - y * width;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (count === 0) return 0;

  let interior = 0;
  for (let y = minY; y <= maxY; y++) {
    const row = y * width;
    for (let x = minX; x <= maxX; x++) {
      const i = row + x;
      if (!mine[i]) continue;
      if (
        x > 0 &&
        x < width - 1 &&
        y > 0 &&
        y < height - 1 &&
        mine[i - 1] === 1 &&
        mine[i + 1] === 1 &&
        mine[i - width] === 1 &&
        mine[i + width] === 1
      ) {
        interior++;
      }
    }
  }

  // Tiny masks or razor-thin 1 px structures: crisp binary outline with soft 1-px AA halo.
  if (count < 36 || width < 12 || height < 12 || interior / count < 0.15) {
    let drawn = 0;
    for (let y = minY; y <= maxY; y++) {
      const row = y * width;
      for (let x = minX; x <= maxX; x++) {
        const i = row + x;
        if (!mine[i]) continue;
        const left = x > 0 && mine[i - 1] === 1;
        const right = x < width - 1 && mine[i + 1] === 1;
        const up = y > 0 && mine[i - width] === 1;
        const down = y < height - 1 && mine[i + width] === 1;
        if (left && right && up && down) continue;
        blendOutlinePixel(rgba, i, rgb, 235);
        if (x > 0 && !left) blendOutlinePixel(rgba, i - 1, rgb, 150);
        if (x < width - 1 && !right) blendOutlinePixel(rgba, i + 1, rgb, 150);
        if (y > 0 && !up) blendOutlinePixel(rgba, i - width, rgb, 150);
        if (y < height - 1 && !down) blendOutlinePixel(rgba, i + width, rgb, 150);
        drawn++;
      }
    }
    return drawn;
  }

  // Smooth contour extraction inside the padded bounding box using reusable scratch buffers.
  const smoothThick = interior / count >= 0.45;
  const radius = smoothThick ? 2 : 1;
  const passes = smoothThick ? 2 : 1;
  const pad = radius * passes + 2;
  const bx0 = Math.max(0, minX - pad);
  const by0 = Math.max(0, minY - pad);
  const bx1 = Math.min(width - 1, maxX + pad);
  const by1 = Math.min(height - 1, maxY + pad);
  const bw = bx1 - bx0 + 1;
  const bh = by1 - by0 + 1;
  const boxLen = bw * bh;
  if (outlineFieldABuf.length < boxLen) {
    outlineFieldABuf = new Float32Array(boxLen);
    outlineFieldTmpBuf = new Float32Array(boxLen);
    outlineFieldBBuf = new Float32Array(boxLen);
  }
  const fieldA = outlineFieldABuf;
  const fieldTmp = outlineFieldTmpBuf;
  const fieldB = outlineFieldBBuf;
  fieldA.fill(0, 0, boxLen);
  for (let y = minY; y <= maxY; y++) {
    const srcRow = y * width;
    const dstRow = (y - by0) * bw - bx0;
    for (let x = minX; x <= maxX; x++) {
      if (mine[srcRow + x]) fieldA[dstRow + x] = 1;
    }
  }
  let cur = fieldA;
  let next = fieldB;
  for (let p = 0; p < passes; p++) {
    boxBlurPass(cur, fieldTmp, next, bw, bh, radius);
    const swap = cur;
    cur = next;
    next = swap;
  }
  // Extract anti-aliased ~1.9 px contour at f = 0.5 via signed-distance approximation |f - 0.5| / |grad f|.
  const halfWidth = 0.92;
  let drawn = 0;
  for (let ly = 0; ly < bh; ly++) {
    const wy = by0 + ly;
    const fRow = ly * bw;
    const wRow = wy * width;
    const yUp = ly > 0 ? fRow - bw : fRow;
    const yDn = ly + 1 < bh ? fRow + bw : fRow;
    for (let lx = 0; lx < bw; lx++) {
      const f = cur[fRow + lx]!;
      const fL = lx > 0 ? cur[fRow + lx - 1]! : 0;
      const fR = lx + 1 < bw ? cur[fRow + lx + 1]! : 0;
      const fU = ly > 0 ? cur[yUp + lx]! : 0;
      const fD = ly + 1 < bh ? cur[yDn + lx]! : 0;
      const gx = 0.5 * (fR - fL);
      const gy = 0.5 * (fD - fU);
      const g = Math.hypot(gx, gy);
      const wx = bx0 + lx;
      const wi = wRow + wx;
      let alpha = 0;
      if (g >= 0.02) {
        const dist = Math.abs(f - 0.5) / g;
        const cov = halfWidth + 0.5 - dist;
        if (cov > 0.02) alpha = Math.round(235 * (cov >= 1 ? 1 : cov));
      }
      // Thin-neck fallback: where a 1–2 px bridge/tip on a larger shape blurs below 0.5, preserve the binary edge
      // so contours never break open across narrow wall bridges or tips.
      if (mine[wi] === 1 && f < 0.5 && alpha < 220) {
        const left = wx > 0 && mine[wi - 1] === 1;
        const right = wx < width - 1 && mine[wi + 1] === 1;
        const up = wy > 0 && mine[wi - width] === 1;
        const down = wy < height - 1 && mine[wi + width] === 1;
        if (!(left && right && up && down)) alpha = 225;
      }
      if (alpha <= 0) continue;
      blendOutlinePixel(rgba, wi, rgb, alpha);
      drawn++;
    }
  }
  return drawn;
}
