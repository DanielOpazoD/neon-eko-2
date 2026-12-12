import type { ColorBoxBounds, ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import { pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import { polarToPixel, type SectorMapping } from '@/simulator/renderer/scanConvert';
import { tintGrayByte, type TintMapId } from '@/simulator/renderer/postprocess/tintMap';

export const boxEdges = ['distal', 'proximal', 'minAngle', 'maxAngle'] as const;
export type BoxEdge = (typeof boxEdges)[number];
type Raster = Pick<ImageData, 'data' | 'width' | 'height'>;
type Angles = Pick<ColorBoxBounds, 'boxThetaMinRad' | 'boxThetaMaxRad'>;
export interface ColorBoxSample {
  edges: number;
  angles: Angles | null;
}

// For a tinted grayscale pixel, green determines the expected red and blue.
const reference = new Map<TintMapId, Uint8Array>();
function background(tint: TintMapId) {
  let colors = reference.get(tint);
  if (colors) return colors;
  colors = new Uint8Array(512);
  const rgb: [number, number, number] = [0, 0, 0];
  let next = 0;
  for (let g = 0; g <= 255; g++) {
    tintGrayByte(g, tint, rgb);
    while (next <= rgb[1]) {
      colors[2 * next] = rgb[0];
      colors[2 * next + 1] = rgb[2];
      next++;
    }
  }
  reference.set(tint, colors);
  return colors;
}

/** Connected visible colour reaching a box edge from at least 3.5 mm inside.
 * Samples the image before annotations, independently of case, diagnosis and flow direction. */
export function readColorBoxRaster(
  image: Raster,
  sector: SectorMapping,
  box: ColorBoxBounds,
  tint: TintMapId = 'gray',
): ColorBoxSample {
  const colors = background(tint);
  const { boxRMinCm: r0, boxRMaxCm: r1, boxThetaMinRad: t0, boxThetaMaxRad: t1 } = box;
  const scaleX = image.width / sector.width,
    scaleY = image.height / sector.height;
  function isColor(r: number, theta: number) {
    const p = polarToPixel(sector, r, theta);
    const x = Math.floor(p.x * scaleX),
      y = Math.floor(p.y * scaleY);
    if (x < 0 || x >= image.width || y < 0 || y >= image.height) return false;
    const i = (y * image.width + x) * 4,
      g = image.data[i + 1]!;
    return (
      Math.max(
        Math.abs(image.data[i]! - colors[2 * g]!),
        Math.abs(image.data[i + 2]! - colors[2 * g + 1]!),
      ) >= 30
    );
  }
  let found = 0;
  for (const [index, edge] of boxEdges.entries()) {
    const radial = index < 2,
      sign = edge === 'distal' || edge === 'maxAngle' ? -1 : 1;
    const radius = edge === 'distal' ? r1 : r0,
      angle = edge === 'minAngle' ? t0 : t1;
    const length = radial ? radius * (t1 - t0) : r1 - r0;
    const count = Math.max(3, Math.ceil(length / 0.12));
    let run = 0;
    for (let k = 0; k < count; k++) {
      const u = (k + 0.5) / count;
      const r = radial ? radius : r0 + u * (r1 - r0),
        theta = radial ? t0 + u * (t1 - t0) : angle;
      const inward = (d: number) =>
        radial ? isColor(r + sign * d, theta) : isColor(r, theta + (sign * d) / r);
      run = inward(0.08) && inward(0.21) && inward(0.35) ? run + 1 : 0;
      if ((run * length) / count >= 0.24) {
        found |= 1 << index;
        break;
      }
    }
  }
  // Locate the first visible blood signal from either side. A reserve around these sampled
  // bearings protects narrow streams between rays and echoes moving through the beat.
  const columns = Math.max(2, Math.ceil((t1 - t0) / 0.018));
  const bearing = (i: number) => t0 + ((t1 - t0) * i) / columns;
  function occupied(i: number) {
    const theta = bearing(i);
    for (let r = r0 + 0.06; r < r1; r += 0.12) if (isColor(r, theta)) return true;
    return false;
  }
  let left = 0;
  while (left <= columns && !occupied(left)) left++;
  if (left > columns) return { edges: found, angles: null };
  let right = columns;
  while (right > left && !occupied(right)) right--;
  return { edges: found, angles: { boxThetaMinRad: bearing(left), boxThetaMaxRad: bearing(right) } };
}

export function visibleBoxContacts(image: Raster, sector: SectorMapping, box: ColorBoxBounds, tint: TintMapId = 'gray'): number {
  return readColorBoxRaster(image, sector, box, tint).edges;
}

/** An angular fit from actual colour throughout the beat. Keep all previously observed bearings
 * in this plane, use vacant space opposite a clipped side, and widen when both sides carry flow. */
export class LateralColorFraming {
  private plane = '';
  private left = Infinity;
  private right = -Infinity;
  private box = '';
  private since = 0;
  private lastTime = -Infinity;

  observe(plane: string, time: number, rr: number, sample: ColorBoxSample, edges: number,
    box: Angles, sectorRad: number): Angles | null {
    if (plane !== this.plane || time < this.lastTime) {
      this.plane = plane;
      this.box = '';
      this.left = Infinity;
      this.right = -Infinity;
    }
    this.lastTime = time;
    const { boxThetaMinRad: lo, boxThetaMaxRad: hi } = box;
    const window = `${lo}|${hi}`;
    if (window !== this.box) {
      this.box = window;
      this.since = time;
    }
    if (sample.angles) {
      this.left = Math.min(this.left, sample.angles.boxThetaMinRad);
      this.right = Math.max(this.right, sample.angles.boxThetaMaxRad);
    }
    if (!(edges & 12) || this.right < this.left || time - this.since < rr) return null;
    const half = sectorRad / 2, width = hi - lo;
    let min = edges & 4 ? Math.max(-half, lo - 0.18) : lo;
    let max = edges & 8 ? Math.min(half, hi + 0.18) : hi;
    if (!(edges & 8)) max = Math.min(hi, Math.max(min + width, this.right + 0.06));
    if (!(edges & 4)) min = Math.max(lo, Math.min(max - width, this.left - 0.06));
    if (Math.max(lo - min, max - hi) < 0.015) return null;
    return { boxThetaMinRad: min, boxThetaMaxRad: max };
  }
}

/** The same edge must be seen in two distinct colour acquisitions within two beats.
 * Holding the notice across diastole gives the learner time to act. */
export class ColorBoxMonitor {
  private key = '';
  private time = -Infinity;
  private seen = boxEdges.map(() => -Infinity);
  private confirmed = boxEdges.map(() => -Infinity);
  private active = 0;

  observe(key: string, time: number, rr: number, read: () => number): number {
    if (key !== this.key || time < this.time) {
      this.key = key;
      this.time = -Infinity;
      this.seen.fill(-Infinity);
      this.confirmed.fill(-Infinity);
      this.active = 0;
    }
    if (time === this.time) return this.active;
    this.time = time;
    const hits = read(),
      window = 2 * rr;
    this.active = 0;
    for (let i = 0; i < boxEdges.length; i++) {
      if (hits & (1 << i)) {
        if (time - this.seen[i]! <= window) this.confirmed[i] = time;
        this.seen[i] = time;
      }
      if (time - this.confirmed[i]! <= window) this.active |= 1 << i;
    }
    return this.active;
  }
}

/** Only open the contacted edges. Stop at the physical limit for the current Nyquist. */
export function expandedColorBox(
  mask: number,
  c: ColorSettings,
  sector: Pick<SectorMapping, 'depthCm' | 'sectorRad'>,
  frequencyMHz: number,
): Partial<ColorBoxBounds> | null {
  const change: Partial<ColorBoxBounds> = {},
    half = sector.sectorRad / 2;
  if (mask & 1) {
    const end = Math.min(sector.depthCm, c.boxRMaxCm + 1);
    // Keep an operational 1 mm depth step and use the same physical limit as the scanner.
    for (let mm = Math.floor((end + 1e-8) * 10); mm / 10 >= c.boxRMaxCm + 0.15; mm--) {
      if (pulsedAcquisition(mm / 10, frequencyMHz, c.scaleMps).scaleMps === c.scaleMps) {
        change.boxRMaxCm = mm / 10;
        break;
      }
    }
  }
  if (mask & 2 && c.boxRMinCm > 0.65) change.boxRMinCm = Math.max(0.5, c.boxRMinCm - 1);
  if (mask & 4 && c.boxThetaMinRad > -half + 0.015)
    change.boxThetaMinRad = Math.max(-half, c.boxThetaMinRad - 0.1);
  if (mask & 8 && c.boxThetaMaxRad < half - 0.015)
    change.boxThetaMaxRad = Math.min(half, c.boxThetaMaxRad + 0.1);
  return Object.keys(change).length ? change : null;
}

/** What a colour frame's box check is for. The preset box refits itself only in PLAX, live, outside a preset
 * animation and review; only a box the learner placed gets the notice. Otherwise the canvas readback is skipped. */
export function colorBoxCheck(
  s: { colorBoxCustom: boolean; presetAnim: unknown; reviewMode: boolean; targetViewId: string | null | undefined },
  frozen: boolean,
  bestViewId: string | null | undefined,
) {
  const refit = !s.colorBoxCustom && !s.presetAnim && !s.reviewMode && (s.targetViewId === 'plax' || bestViewId === 'plax');
  return { refit, read: s.colorBoxCustom || (!frozen && refit) };
}

/** A small copy of the actual sector, shared by the GPU and CPU display paths. */
export function colorContactReader() {
  let canvas: HTMLCanvasElement | undefined;
  return (
    source: CanvasImageSource,
    sector: SectorMapping & { x: number; y: number },
    box: ColorBoxBounds,
    tint?: TintMapId,
  ) => {
    canvas ??= document.createElement('canvas');
    const scale = Math.min(1, 280 / Math.max(sector.width, sector.height));
    const w = Math.max(1, Math.round(sector.width * scale)),
      h = Math.max(1, Math.round(sector.height * scale));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return { edges: 0, angles: null };
    ctx.drawImage(source, sector.x, sector.y, sector.width, sector.height, 0, 0, w, h);
    return readColorBoxRaster(ctx.getImageData(0, 0, w, h), sector, box, tint);
  };
}
