import { Structure } from '@/simulator/anatomy/tissue';
import { IMAGE_ANATOMY_LABELS, STRUCTURE_RGB, type Rgb } from '@/simulator/anatomy/structurePalette';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import { MODALITIES } from '@/simulator/renderer/modality';
import { orientationMarker, polarToPixel, type SectorMapping } from '@/simulator/renderer/scanConvert';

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
  for (let i = 0; i < n; i++) {
    const k = lut[i]!;
    if (k < 0) continue;
    const id = structure[k] ?? 0;
    if (id === 0) continue;
    const y = (i / width) | 0;
    count[id]! += 1;
    sx[id]! += i % width;
    sy[id]! += y;
    if (y < minY[id]!) minY[id] = y;
    if (y > maxY[id]!) maxY[id] = y;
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
const CUT_MAP_FILL = Array.from({ length: 256 }, (_, id) =>
  id === CUT_AIR_SHADOW
    ? CUT_AIR_SHADOW_RGB
    : CUT_MAP_RGB[CONTINUOUS_FILL[id as Structure] ?? id as Structure] ?? NONE_RGB,
);

/** The drawing samples four positions per output pixel. A valve can cross a pixel
 * without covering its centre. Area averaging preserves that contribution without
 * assigning the underlying sample to a different structure or discarding thin tissue.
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
  ): void {
    const { width, height } = this.mapping;
    const stride = this.rasterWidth;
    const lut = this.coverage;
    for (let y = 0; y < height; y++) {
      let top = y * stride * 2;
      let o = y * width * 4;
      for (let x = 0; x < width; x++, top += 2, o += 4) {
        const a = lut[top]!;
        const b = lut[top + 1]!;
        const c = lut[top + stride]!;
        const d = lut[top + stride + 1]!;
        const alpha = Number(a >= 0) + Number(b >= 0) + Number(c >= 0) + Number(d >= 0);
        rgba[o + 3] = alpha * 63.75;
        if (!alpha) continue;
        const ia = a < 0 ? -1 : structure[a] ?? 0;
        const ib = b < 0 ? -1 : structure[b] ?? 0;
        const ic = c < 0 ? -1 : structure[c] ?? 0;
        const id = d < 0 ? -1 : structure[d] ?? 0;
        const mixed = ia !== ib || ia !== ic || ia !== id;
        if (hovered !== null && mixed && (ia === hovered || ib === hovered || ic === hovered || id === hovered)) {
          rgba[o] = ACCENT_RGB[0];
          rgba[o + 1] = ACCENT_RGB[1];
          rgba[o + 2] = ACCENT_RGB[2];
          continue;
        }
        const ca = CUT_MAP_FILL[ia];
        const cb = CUT_MAP_FILL[ib];
        const cc = CUT_MAP_FILL[ic];
        const cd = CUT_MAP_FILL[id];
        const lit = hovered !== null && ia === hovered;
        for (let channel = 0; channel < 3; channel++) {
          const v = mixed
            ? ((ca?.[channel] ?? 0) + (cb?.[channel] ?? 0) + (cc?.[channel] ?? 0) + (cd?.[channel] ?? 0)) / alpha
            : ca![channel]!;
          rgba[o + channel] = lit ? v + (255 - v) * 0.28 : v;
        }
      }
    }
  }
}

/**
 * Structures the image pills name and the cut map does not: the LV wall subdivisions, which the map fills as one
 * myocardium (`CONTINUOUS_FILL`), so a name marked a boundary it does not draw («pared lateral» on the PLAX
 * inferolateral wall), and context outside the chambers. The hover line and the segment layer still name them.
 */
const UNNAMED_ON_MAP = new Set<Structure>([
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.Diaphragm,
  Structure.LaAppendage,
]);

/** The name the cut map writes over a structure: the image pill's short name, or none. */
export function cutMapLabel(id: Structure): string | undefined {
  return UNNAMED_ON_MAP.has(id) ? undefined : IMAGE_ANATOMY_LABELS[id];
}

export interface CutMapLabel {
  id: Structure;
  text: string;
  x: number;
  y: number;
}

/**
 * Labels of the regions large enough to name, each on a pixel of its own region (the centroid of a curved
 * wall falls in the cavity), largest first, and none over another label: a label that would cover one
 * already placed slides along its region (a third of the region's height up or down) before giving up.
 * Regions labelled last time keep their label down to half the size threshold, so a wall that breathes
 * around the threshold does not blink. `ids` is the per-sample id the regions were counted on (the structure map, or
 * the LV segments of `segmentMap.ts`) and `labelOf` names an id (`cutMapLabel` by default).
 */
export function placeLabels(
  stats: RegionStat[],
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  minPixels: number,
  measure: (text: string) => { w: number; h: number },
  keep: ReadonlySet<number> = new Set(),
  labelOf: (id: Structure) => string | undefined = cutMapLabel,
): CutMapLabel[] {
  const wanted = stats
    .filter(
      (s) => s.count >= (keep.has(s.id) ? minPixels / 2 : minPixels) && labelOf(s.id) !== undefined,
    )
    .sort((a, b) => b.count - a.count);
  if (!wanted.length) return [];
  // one pass over the map: for every wanted region, the pixels nearest to its centroid and to the centroid
  // shifted a third of the region's height up and down (the fallbacks when the first spot is taken)
  const anchors = new Map<number, { ax: number; ay: number; d: number; x: number; y: number }[]>();
  for (const s of wanted) {
    const dy = (s.maxY - s.minY) / 3;
    anchors.set(
      s.id,
      [0, -dy, dy].map((o) => ({ ax: s.cx, ay: s.cy + o, d: Infinity, x: s.cx, y: s.cy + o })),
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
  const placed: { x0: number; y0: number; x1: number; y1: number }[] = [];
  const out: CutMapLabel[] = [];
  for (const s of wanted) {
    const text = labelOf(s.id)!;
    const { w, h } = measure(text);
    for (const a of anchors.get(s.id)!) {
      const box = {
        x0: a.x - w / 2 - 2,
        y0: a.y - h / 2 - 1,
        x1: a.x + w / 2 + 2,
        y1: a.y + h / 2 + 1,
      };
      if (placed.some((p) => box.x0 < p.x1 && box.x1 > p.x0 && box.y0 < p.y1 && box.y1 > p.y0))
        continue;
      placed.push(box);
      out.push({ id: s.id, text, x: a.x, y: a.y });
      break;
    }
  }
  return out;
}

/**
 * The labels to draw, in their order of priority, without any that would cover one already kept (decision 188).
 * `placeLabels` keeps each frame free of overlaps, but the labels are drawn at their mean place over one beat
 * (decision 181), and two that never met in one frame can land on each other once averaged. The later one is dropped.
 */
export function withoutOverlaps<T extends { text: string; x: number; y: number }>(
  labels: readonly T[],
  measure: (text: string) => { w: number; h: number },
): T[] {
  const kept: T[] = [];
  const boxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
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
 * Keep its centre on the observed structure, or hide the label if that structure
 * moved farther than a short local correction could explain.
 */
export function labelsOnCurrentSection(
  labels: readonly CutMapLabel[],
  lut: Int32Array,
  ids: Uint8Array,
  width: number,
  pixelsPerCm: number,
  measure: (text: string) => { w: number; h: number },
): CutMapLabel[] {
  const height = lut.length / width;
  const radius = Math.min(14, Math.max(2, Math.ceil(0.7 * pixelsPerCm)));
  const placed: CutMapLabel[] = [];
  for (const label of labels) {
    const box = measure(label.text);
    const left = Math.ceil(box.w / 2 + 2);
    const right = width - 1 - left;
    const top = Math.ceil(box.h / 2 + 1);
    const bottom = height - 1 - top;
    const x = Math.round(label.x);
    const y = Math.round(label.y);
    const contains = (px: number, py: number) => {
      const sample = lut[py * width + px]!;
      return sample >= 0 && ids[sample] === label.id;
    };
    if (x >= left && x <= right && y >= top && y <= bottom && contains(x, y)) {
      placed.push(label);
      continue;
    }
    let closest = radius * radius + 1;
    let anchor: CutMapLabel | undefined;
    for (let py = Math.max(top, y - radius); py <= Math.min(bottom, y + radius); py++) {
      for (let px = Math.max(left, x - radius); px <= Math.min(right, x + radius); px++) {
        const d = (px - x) ** 2 + (py - y) ** 2;
        if (d >= closest || !contains(px, py)) continue;
        closest = d;
        anchor = { ...label, x: px, y: py };
      }
    }
    if (anchor) placed.push(anchor);
  }
  return withoutOverlaps(placed, measure);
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

/** The acquisition controls the beam marks are drawn from: the displayed frame's, never the live console's. */
export type BeamAcquisition = Pick<
  FrameAcquisition,
  'modality' | 'cursorThetaRad' | 'gateDepthCm' | 'spectral' | 'color'
>;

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
  /** The colour box outline, closed (the last point repeats the first). Colour mode only, as on the image. */
  box: MapPoint[] | null;
}

/**
 * Half-length of a gate bar across the beam. The usual 0.4 cm gate is ~5 px along the beam on the map, so bars wider
 * than that read as a gate and not as a dot.
 */
export const GATE_BAR_HALF_PX = 5;
/** Points per arc of the colour box outline (the image's `drawArcBox` uses as many). */
const BOX_ARC_STEPS = 16;

export function beamMarks(m: SectorMapping, acq: BeamAcquisition | undefined): BeamMarks {
  const marks: BeamMarks = { dot: orientationMarker(m), line: null, gate: [], box: null };
  if (!acq) return marks;
  const mode = MODALITIES[acq.modality];
  if (!mode) return marks;
  const th = acq.cursorThetaRad;
  if (mode.strip && Number.isFinite(th)) {
    const a = polarToPixel(m, 0.3, th);
    const b = polarToPixel(m, m.depthCm, th);
    marks.line = { x0: a.x, y0: a.y, x1: b.x, y1: b.y, kind: mode.strip };
    const half = acq.spectral.gateLengthCm / 2;
    if (mode.gate && Number.isFinite(acq.gateDepthCm) && Number.isFinite(half)) {
      const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      const nx = (-(b.y - a.y) / len) * GATE_BAR_HALF_PX;
      const ny = ((b.x - a.x) / len) * GATE_BAR_HALF_PX;
      for (const r of [acq.gateDepthCm - half, acq.gateDepthCm + half]) {
        const g = polarToPixel(m, r, th);
        marks.gate.push({ x0: g.x - nx, y0: g.y - ny, x1: g.x + nx, y1: g.y + ny });
      }
    }
  } else if (mode.colorField && !mode.strip) {
    const { boxThetaMinRad: t0, boxThetaMaxRad: t1, boxRMinCm: r0, boxRMaxCm: r1 } = acq.color;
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
 * The outline of one structure of the frame on a transparent layer the image overlay draws (decision 202): the
 * pixels of `id` that touch another structure, the outside of the sector or the sector's edge, two pixels wide.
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
  // whether each pixel belongs to the structure, once; then the edges in one pass
  const mine = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (lut[i]! >= 0 && (structure[lut[i]!] ?? 0) === id) mine[i] = 1;
  const paint = (j: number) => {
    const o = j * 4;
    rgba[o] = rgb[0];
    rgba[o + 1] = rgb[1];
    rgba[o + 2] = rgb[2];
    rgba[o + 3] = 235;
  };
  let drawn = 0;
  for (let i = 0; i < n; i++) {
    if (!mine[i]) continue;
    const x = i % width;
    const left = x > 0 && mine[i - 1] === 1;
    const right = x < width - 1 && mine[i + 1] === 1;
    const up = i >= width && mine[i - width] === 1;
    const down = i + width < n && mine[i + width] === 1;
    if (left && right && up && down) continue;
    paint(i);
    if (x > 0) paint(i - 1);
    if (x < width - 1) paint(i + 1);
    if (i >= width) paint(i - width);
    if (i + width < n) paint(i + width);
    drawn++;
  }
  return drawn;
}
