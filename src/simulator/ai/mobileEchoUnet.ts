import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import { MOBILE_ECHO_UNET_INT8, type QuantizedLayerSpec } from './mobileEchoUnetWeights';

/** Segmentation class indices trained on CAMUS (GE Vivid E95 real human echocardiograms). */
export const AI_CLASS_BG = 0;
export const AI_CLASS_LV = 1;
export const AI_CLASS_MYO = 2;
export const AI_CLASS_LA = 3;

export const AI_INPUT_SIZE = MOBILE_ECHO_UNET_INT8.inputSize; // 96
const S = AI_INPUT_SIZE;
const S2 = S * S;

/** Analytical tight bounding box of the active ultrasound sector fan in canvas pixels. */
export interface SectorCropBox {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

/** Compute the tight display-canvas bounding box enclosing the ultrasound sector (zero ground-truth anatomy). */
export function sectorCropBox(sector: SectorMapping & { x?: number; y?: number }): SectorCropBox {
  const ox = sector.x ?? 0;
  const oy = sector.y ?? 0;
  const half = Math.max(0.05, Math.min(Math.PI * 0.49, sector.sectorRad * 0.5));
  const rPx = Math.max(8, sector.depthCm * sector.pxPerCm);
  const halfW = rPx * Math.sin(half);
  const sx = Math.max(ox, Math.floor(ox + sector.apexX - halfW));
  const ex = Math.min(ox + sector.width, Math.ceil(ox + sector.apexX + halfW));
  const sy = Math.max(oy, Math.floor(oy + sector.apexY));
  const ey = Math.min(oy + sector.height, Math.ceil(oy + sector.apexY + rPx));
  return {
    sx,
    sy,
    sw: Math.max(8, ex - sx),
    sh: Math.max(8, ey - sy),
  };
}

interface DecodedLayer {
  w: Float32Array;
  b: Float32Array;
  cOut: number;
  cIn: number;
  stride: 1 | 2;
}

const B64_LUT = (() => {
  const lut = new Int16Array(128).fill(-1);
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (let i = 0; i < chars.length; i++) lut[chars.charCodeAt(i)] = i;
  return lut;
})();

/** Portable, zero-dependency Base64 → signed Int8 → scaled Float32 decoder (Browser + Worker + Node). */
function decodeInt8Weights(b64: string, scale: number, expectedLen: number): Float32Array {
  const out = new Float32Array(expectedLen);
  let oi = 0;
  let acc = 0;
  let bits = 0;
  for (let i = 0; i < b64.length && oi < expectedLen; i++) {
    const code = b64.charCodeAt(i);
    if (code === 61 /* '=' */) break;
    if (code >= 128) continue;
    const v = B64_LUT[code]!;
    if (v < 0) continue;
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      const u8 = (acc >> bits) & 0xff;
      const i8 = (u8 << 24) >> 24;
      out[oi++] = i8 * scale;
    }
  }
  return out;
}

interface CompiledNet {
  layers: Record<string, DecodedLayer>;
  // Pre-allocated scratch buffers (zero GC churn per live frame)
  s0: Float32Array; // 16 x 96 x 96
  s1dw: Float32Array; // 16 x 48 x 48
  s1: Float32Array; // 24 x 48 x 48
  s2dw: Float32Array; // 24 x 24 x 24
  s2: Float32Array; // 40 x 24 x 24
  s3dw: Float32Array; // 40 x 12 x 12
  s3: Float32Array; // 56 x 12 x 12
  b1dw: Float32Array; // 56 x 12 x 12
  b1: Float32Array; // 72 x 12 x 12
  b2dw: Float32Array; // 72 x 12 x 12
  b2: Float32Array; // 56 x 12 x 12
  c2: Float32Array; // 96 x 24 x 24
  d2dw: Float32Array; // 96 x 24 x 24
  u2: Float32Array; // 40 x 24 x 24
  c1: Float32Array; // 64 x 48 x 48
  d1dw: Float32Array; // 64 x 48 x 48
  u1: Float32Array; // 24 x 48 x 48
  c0: Float32Array; // 40 x 96 x 96
  d0dw: Float32Array; // 40 x 96 x 96
  u0: Float32Array; // 16 x 96 x 96
  logits: Float32Array; // 4 x 96 x 96
  maxProb: Float32Array; // 96 x 96 scratch
  visited: Uint8Array; // 96 x 96 scratch
  queue: Int32Array; // 96 x 96 scratch
}

let cachedNet: CompiledNet | null = null;

function getNet(): CompiledNet {
  if (cachedNet) return cachedNet;
  const layers: Record<string, DecodedLayer> = {};
  for (const spec of MOBILE_ECHO_UNET_INT8.layers as readonly QuantizedLayerSpec[]) {
    const [cOut, cIn, kH, kW] = spec.shape;
    layers[spec.name] = {
      w: decodeInt8Weights(spec.wB64, spec.wScale, cOut * cIn * kH * kW),
      b: Float32Array.from(spec.bias),
      cOut,
      cIn,
      stride: spec.stride,
    };
  }
  const s48 = 48 * 48;
  const s24 = 24 * 24;
  const s12 = 12 * 12;
  cachedNet = {
    layers,
    s0: new Float32Array(16 * S2),
    s1dw: new Float32Array(16 * s48),
    s1: new Float32Array(24 * s48),
    s2dw: new Float32Array(24 * s24),
    s2: new Float32Array(40 * s24),
    s3dw: new Float32Array(40 * s12),
    s3: new Float32Array(56 * s12),
    b1dw: new Float32Array(56 * s12),
    b1: new Float32Array(72 * s12),
    b2dw: new Float32Array(72 * s12),
    b2: new Float32Array(56 * s12),
    c2: new Float32Array(96 * s24),
    d2dw: new Float32Array(96 * s24),
    u2: new Float32Array(40 * s24),
    c1: new Float32Array(64 * s48),
    d1dw: new Float32Array(64 * s48),
    u1: new Float32Array(24 * s48),
    c0: new Float32Array(40 * S2),
    d0dw: new Float32Array(40 * S2),
    u0: new Float32Array(16 * S2),
    logits: new Float32Array(4 * S2),
    maxProb: new Float32Array(S2),
    visited: new Uint8Array(S2),
    queue: new Int32Array(S2),
  };
  return cachedNet;
}

/** 1-channel input -> C_out channels, 3x3 conv, stride 1, pad 1, ReLU6. */
function conv3StemRelu6(x: Float32Array, layer: DecodedLayer, out: Float32Array): void {
  const { w, b, cOut } = layer;
  for (let co = 0; co < cOut; co++) {
    const wOff = co * 9;
    const w00 = w[wOff]!, w01 = w[wOff + 1]!, w02 = w[wOff + 2]!;
    const w10 = w[wOff + 3]!, w11 = w[wOff + 4]!, w12 = w[wOff + 5]!;
    const w20 = w[wOff + 6]!, w21 = w[wOff + 7]!, w22 = w[wOff + 8]!;
    const bias = b[co]!;
    const oBase = co * S2;
    for (let y = 0; y < S; y++) {
      const y0 = y - 1;
      const y2 = y + 1;
      const row = y * S;
      const oRow = oBase + row;
      for (let ix = 0; ix < S; ix++) {
        let sum = bias + x[row + ix]! * w11;
        if (ix > 0) sum += x[row + ix - 1]! * w10;
        if (ix + 1 < S) sum += x[row + ix + 1]! * w12;
        if (y0 >= 0) {
          const r0 = y0 * S;
          sum += x[r0 + ix]! * w01;
          if (ix > 0) sum += x[r0 + ix - 1]! * w00;
          if (ix + 1 < S) sum += x[r0 + ix + 1]! * w02;
        }
        if (y2 < S) {
          const r2 = y2 * S;
          sum += x[r2 + ix]! * w21;
          if (ix > 0) sum += x[r2 + ix - 1]! * w20;
          if (ix + 1 < S) sum += x[r2 + ix + 1]! * w22;
        }
        out[oRow + ix] = sum <= 0 ? 0 : sum >= 6 ? 6 : sum;
      }
    }
  }
}

/** Depthwise 3x3 conv (pad 1, stride 1 or 2) + ReLU6. */
function dwConv3Relu6(
  x: Float32Array,
  hIn: number,
  wIn: number,
  layer: DecodedLayer,
  out: Float32Array,
): void {
  const { w, b, cOut, stride } = layer;
  const hOut = stride === 2 ? hIn >> 1 : hIn;
  const wOut = stride === 2 ? wIn >> 1 : wIn;
  const inArea = hIn * wIn;
  const outArea = hOut * wOut;
  for (let c = 0; c < cOut; c++) {
    const wOff = c * 9;
    const w00 = w[wOff]!, w01 = w[wOff + 1]!, w02 = w[wOff + 2]!;
    const w10 = w[wOff + 3]!, w11 = w[wOff + 4]!, w12 = w[wOff + 5]!;
    const w20 = w[wOff + 6]!, w21 = w[wOff + 7]!, w22 = w[wOff + 8]!;
    const bias = b[c]!;
    const xBase = c * inArea;
    const oBase = c * outArea;
    for (let oy = 0; oy < hOut; oy++) {
      const iy = oy * stride;
      const iy0 = iy - 1;
      const iy2 = iy + 1;
      const r1 = xBase + iy * wIn;
      const oRow = oBase + oy * wOut;
      for (let ox = 0; ox < wOut; ox++) {
        const ix = ox * stride;
        let sum = bias + x[r1 + ix]! * w11;
        if (ix > 0) sum += x[r1 + ix - 1]! * w10;
        if (ix + 1 < wIn) sum += x[r1 + ix + 1]! * w12;
        if (iy0 >= 0) {
          const r0 = xBase + iy0 * wIn;
          sum += x[r0 + ix]! * w01;
          if (ix > 0) sum += x[r0 + ix - 1]! * w00;
          if (ix + 1 < wIn) sum += x[r0 + ix + 1]! * w02;
        }
        if (iy2 < hIn) {
          const r2 = xBase + iy2 * wIn;
          sum += x[r2 + ix]! * w21;
          if (ix > 0) sum += x[r2 + ix - 1]! * w20;
          if (ix + 1 < wIn) sum += x[r2 + ix + 1]! * w22;
        }
        out[oRow + ox] = sum <= 0 ? 0 : sum >= 6 ? 6 : sum;
      }
    }
  }
}

/** Pointwise 1x1 conv with optional ReLU6 activation. */
function pwConv1(
  x: Float32Array,
  area: number,
  layer: DecodedLayer,
  out: Float32Array,
  relu6: boolean,
): void {
  const { w, b, cOut, cIn } = layer;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * area;
    const bias = b[co]!;
    const wRow = co * cIn;
    out.fill(bias, oBase, oBase + area);
    for (let ci = 0; ci < cIn; ci++) {
      const weight = w[wRow + ci]!;
      if (weight === 0) continue;
      const xBase = ci * area;
      for (let i = 0; i < area; i++) {
        out[oBase + i] = out[oBase + i]! + x[xBase + i]! * weight;
      }
    }
    if (relu6) {
      for (let i = oBase; i < oBase + area; i++) {
        const v = out[i]!;
        out[i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
      }
    }
  }
}

/** 2x nearest-neighbor upsampling of `up` concatenated along channels with skip tensor `skip`. */
function upsample2xConcat(
  up: Float32Array,
  cUp: number,
  hUp: number,
  wUp: number,
  skip: Float32Array,
  cSkip: number,
  out: Float32Array,
): void {
  const hOut = hUp << 1;
  const wOut = wUp << 1;
  const inArea = hUp * wUp;
  const outArea = hOut * wOut;
  for (let c = 0; c < cUp; c++) {
    const uBase = c * inArea;
    const oBase = c * outArea;
    for (let y = 0; y < hUp; y++) {
      const uRow = uBase + y * wUp;
      const oRow0 = oBase + (y << 1) * wOut;
      const oRow1 = oRow0 + wOut;
      for (let x = 0; x < wUp; x++) {
        const v = up[uRow + x]!;
        const ox = x << 1;
        out[oRow0 + ox] = v;
        out[oRow0 + ox + 1] = v;
        out[oRow1 + ox] = v;
        out[oRow1 + ox + 1] = v;
      }
    }
  }
  out.set(skip.subarray(0, cSkip * outArea), cUp * outArea);
}

/**
 * Run exact Int8-dequantized MobileEchoUNet forward pass on a normalized 96x96 grayscale image [0..1].
 * Returns a view into the reusable `[4, 96, 96]` CHW logits buffer (do not hold across subsequent calls).
 */
export function runMobileEchoUnetLogits(input96: Float32Array): Float32Array {
  if (input96.length < S2) {
    throw new RangeError(`MobileEchoUNet expected ${S2} input pixels, got ${input96.length}`);
  }
  const net = getNet();
  const L = net.layers;
  conv3StemRelu6(input96, L['stem']!, net.s0);

  dwConv3Relu6(net.s0, 96, 96, L['e1.dw']!, net.s1dw);
  pwConv1(net.s1dw, 48 * 48, L['e1.pw']!, net.s1, true);

  dwConv3Relu6(net.s1, 48, 48, L['e2.dw']!, net.s2dw);
  pwConv1(net.s2dw, 24 * 24, L['e2.pw']!, net.s2, true);

  dwConv3Relu6(net.s2, 24, 24, L['e3.dw']!, net.s3dw);
  pwConv1(net.s3dw, 12 * 12, L['e3.pw']!, net.s3, true);

  dwConv3Relu6(net.s3, 12, 12, L['b1.dw']!, net.b1dw);
  pwConv1(net.b1dw, 12 * 12, L['b1.pw']!, net.b1, true);

  dwConv3Relu6(net.b1, 12, 12, L['b2.dw']!, net.b2dw);
  pwConv1(net.b2dw, 12 * 12, L['b2.pw']!, net.b2, true);

  upsample2xConcat(net.b2, 56, 12, 12, net.s2, 40, net.c2);
  dwConv3Relu6(net.c2, 24, 24, L['d2.dw']!, net.d2dw);
  pwConv1(net.d2dw, 24 * 24, L['d2.pw']!, net.u2, true);

  upsample2xConcat(net.u2, 40, 24, 24, net.s1, 24, net.c1);
  dwConv3Relu6(net.c1, 48, 48, L['d1.dw']!, net.d1dw);
  pwConv1(net.d1dw, 48 * 48, L['d1.pw']!, net.u1, true);

  upsample2xConcat(net.u1, 24, 48, 48, net.s0, 16, net.c0);
  dwConv3Relu6(net.c0, 96, 96, L['d0.dw']!, net.d0dw);
  pwConv1(net.d0dw, 96 * 96, L['d0.pw']!, net.u0, true);

  pwConv1(net.u0, 96 * 96, L['head']!, net.logits, false);
  return net.logits;
}

/** Keep only the largest 4-connected component of `targetClass` in a 96x96 mask (clears stray edge specks). */
function keepLargestComponent(
  mask: Uint8Array,
  targetClass: number,
  minPixels: number,
  visited: Uint8Array,
  queue: Int32Array,
): number {
  visited.fill(0);
  let bestCount = 0;
  let bestPixels: number[] = [];

  for (let i = 0; i < S2; i++) {
    if (mask[i] !== targetClass || visited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    const comp: number[] = [];
    while (head < tail) {
      const idx = queue[head++]!;
      comp.push(idx);
      const y = Math.floor(idx / S);
      const x = idx - y * S;
      if (x > 0 && mask[idx - 1] === targetClass && !visited[idx - 1]) {
        visited[idx - 1] = 1;
        queue[tail++] = idx - 1;
      }
      if (x + 1 < S && mask[idx + 1] === targetClass && !visited[idx + 1]) {
        visited[idx + 1] = 1;
        queue[tail++] = idx + 1;
      }
      if (y > 0 && mask[idx - S] === targetClass && !visited[idx - S]) {
        visited[idx - S] = 1;
        queue[tail++] = idx - S;
      }
      if (y + 1 < S && mask[idx + S] === targetClass && !visited[idx + S]) {
        visited[idx + S] = 1;
        queue[tail++] = idx + S;
      }
    }
    if (comp.length > bestCount) {
      bestCount = comp.length;
      bestPixels = comp;
    }
  }

  for (let i = 0; i < S2; i++) {
    if (mask[i] === targetClass) mask[i] = AI_CLASS_BG;
  }
  if (bestCount >= minPixels) {
    for (let k = 0; k < bestPixels.length; k++) mask[bestPixels[k]!] = targetClass;
    return bestCount;
  }
  return 0;
}

/** Drop distant stray myocardium noise islands while keeping dropout-split myocardial arcs adjacent to LV. */
function cleanMyocardiumComponents(
  mask: Uint8Array,
  minPixels: number,
  visited: Uint8Array,
  queue: Int32Array,
): void {
  visited.fill(0);
  for (let i = 0; i < S2; i++) {
    if (mask[i] !== AI_CLASS_MYO || visited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    const comp: number[] = [];
    let touchesLv = false;
    while (head < tail) {
      const idx = queue[head++]!;
      comp.push(idx);
      const y = Math.floor(idx / S);
      const x = idx - y * S;
      if (
        (x > 0 && mask[idx - 1] === AI_CLASS_LV) ||
        (x + 1 < S && mask[idx + 1] === AI_CLASS_LV) ||
        (y > 0 && mask[idx - S] === AI_CLASS_LV) ||
        (y + 1 < S && mask[idx + S] === AI_CLASS_LV)
      ) {
        touchesLv = true;
      }
      if (x > 0 && mask[idx - 1] === AI_CLASS_MYO && !visited[idx - 1]) {
        visited[idx - 1] = 1;
        queue[tail++] = idx - 1;
      }
      if (x + 1 < S && mask[idx + 1] === AI_CLASS_MYO && !visited[idx + 1]) {
        visited[idx + 1] = 1;
        queue[tail++] = idx + 1;
      }
      if (y > 0 && mask[idx - S] === AI_CLASS_MYO && !visited[idx - S]) {
        visited[idx - S] = 1;
        queue[tail++] = idx - S;
      }
      if (y + 1 < S && mask[idx + S] === AI_CLASS_MYO && !visited[idx + S]) {
        visited[idx + S] = 1;
        queue[tail++] = idx + S;
      }
    }
    if (!touchesLv || comp.length < minPixels) {
      for (let k = 0; k < comp.length; k++) mask[comp[k]!] = AI_CLASS_BG;
    }
  }
}

export interface AiSegmentationResult {
  /** 96x96 cleaned class map (0=bg, 1=LV cavity, 2=LV myocardium, 3=LA cavity). */
  mask: Uint8Array;
  /** Physical crop box on the display canvas corresponding to the 96x96 mask. */
  crop: SectorCropBox;
  /** LV cavity cross-sectional area (cm²), or null if LV not reliably detected. */
  lvAreaCm2: number | null;
  /** LV principal long-axis length (cm), or null if LV not reliably detected. */
  lvLengthCm: number | null;
  /** Single-plane area-length Simpson LV volume (mL), or null if LV not reliably detected. */
  lvVolumeMl: number | null;
  /** LA cavity cross-sectional area (cm²), or null if LA not reliably detected. */
  laAreaCm2: number | null;
  /** Pixel counts after connected-component cleanup. */
  lvPixels: number;
  myoPixels: number;
  laPixels: number;
  /** Honest segmentation confidence in [0, 1] reflecting softmax sharpness & anatomical coherence. */
  confidence: number;
  /** Inference wall time (ms). */
  inferenceMs: number;
}

/**
 * Segment a 96x96 normalized grayscale ultrasound sector `[0..1]` purely from pixels
 * and derive physically calibrated LV/LA clinical metrics using `crop` and `pxPerCm`.
 */
export function segmentGrayscale96(
  input96: Float32Array,
  crop: SectorCropBox,
  pxPerCm: number,
): AiSegmentationResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const net = getNet();
  const logits = runMobileEchoUnetLogits(input96);
  const mask = new Uint8Array(S2);
  const maxProb = net.maxProb;

  for (let i = 0; i < S2; i++) {
    const l0 = logits[i]!;
    const l1 = logits[S2 + i]!;
    const l2 = logits[2 * S2 + i]!;
    const l3 = logits[3 * S2 + i]!;
    let bestC = 0;
    let bestL = l0;
    if (l1 > bestL) {
      bestL = l1;
      bestC = 1;
    }
    if (l2 > bestL) {
      bestL = l2;
      bestC = 2;
    }
    if (l3 > bestL) {
      bestL = l3;
      bestC = 3;
    }
    mask[i] = bestC;
    const e0 = Math.exp(l0 - bestL);
    const e1 = Math.exp(l1 - bestL);
    const e2 = Math.exp(l2 - bestL);
    const e3 = Math.exp(l3 - bestL);
    maxProb[i] = 1 / (e0 + e1 + e2 + e3);
  }

  const lvPixels = keepLargestComponent(mask, AI_CLASS_LV, 20, net.visited, net.queue);
  const laPixels = keepLargestComponent(mask, AI_CLASS_LA, 14, net.visited, net.queue);
  cleanMyocardiumComponents(mask, 12, net.visited, net.queue);
  let myoPixels = 0;
  let fgProbSum = 0;
  let fgCount = 0;
  let lvBorderTouch = 0;

  // Compute physical scale per 96x96 pixel (handles non-square sector crop boxes accurately)
  const safePxPerCm = Number.isFinite(pxPerCm) && pxPerCm > 1e-3 ? pxPerCm : 1;
  const cmPerPxX = crop.sw / S / safePxPerCm;
  const cmPerPxY = crop.sh / S / safePxPerCm;
  const pxAreaCm2 = cmPerPxX * cmPerPxY;

  let lvSumX = 0;
  let lvSumY = 0;
  let laSumX = 0;
  let laSumY = 0;
  let lvMaxY = 0;
  let laMinY = Infinity;
  let lvLumaSum = 0;
  let myoLumaSum = 0;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    const pyCm = (y + 0.5) * cmPerPxY;
    for (let x = 0; x < S; x++) {
      const i = row + x;
      const c = mask[i]!;
      if (c === AI_CLASS_LV) {
        lvSumX += (x + 0.5) * cmPerPxX;
        lvSumY += pyCm;
        if (pyCm > lvMaxY) lvMaxY = pyCm;
        lvLumaSum += input96[i]!;
        fgProbSum += maxProb[i]!;
        fgCount++;
        if (x <= 1 || x >= S - 2 || y <= 1 || y >= S - 2) lvBorderTouch++;
      } else if (c === AI_CLASS_MYO) {
        myoPixels++;
        myoLumaSum += input96[i]!;
        fgProbSum += maxProb[i]!;
        fgCount++;
      } else if (c === AI_CLASS_LA) {
        laSumX += (x + 0.5) * cmPerPxX;
        laSumY += pyCm;
        if (pyCm < laMinY) laMinY = pyCm;
        fgProbSum += maxProb[i]!;
        fgCount++;
      }
    }
  }

  let lvAreaCm2: number | null = null;
  let lvLengthCm: number | null = null;
  let lvWidthCm: number | null = null;
  let lvVolumeMl: number | null = null;
  let lvAxisVert = 0;
  let lvMeanX = 0;
  let lvMeanY = 0;

  if (lvPixels >= 20) {
    lvAreaCm2 = lvPixels * pxAreaCm2;
    const mx = lvSumX / lvPixels;
    const my = lvSumY / lvPixels;
    lvMeanX = mx;
    lvMeanY = my;
    // Principal long-axis orientation of the LV cavity via 2x2 covariance eigenvector in cm
    let cxx = 0;
    let cxy = 0;
    let cyy = 0;
    for (let y = 0; y < S; y++) {
      const row = y * S;
      const cy = (y + 0.5) * cmPerPxY - my;
      for (let x = 0; x < S; x++) {
        if (mask[row + x] !== AI_CLASS_LV) continue;
        const cx = (x + 0.5) * cmPerPxX - mx;
        cxx += cx * cx;
        cxy += cx * cy;
        cyy += cy * cy;
      }
    }
    const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const ux = Math.cos(theta);
    const uy = Math.sin(theta);
    lvAxisVert = Math.abs(uy);
    let minP = Infinity;
    let maxP = -Infinity;
    let minW = Infinity;
    let maxW = -Infinity;
    for (let y = 0; y < S; y++) {
      const row = y * S;
      const cy = (y + 0.5) * cmPerPxY - my;
      for (let x = 0; x < S; x++) {
        if (mask[row + x] !== AI_CLASS_LV) continue;
        const cx = (x + 0.5) * cmPerPxX - mx;
        const proj = cx * ux + cy * uy;
        const perp = -cx * uy + cy * ux;
        if (proj < minP) minP = proj;
        if (proj > maxP) maxP = proj;
        if (perp < minW) minW = perp;
        if (perp > maxW) maxW = perp;
      }
    }
    // Include outer cell half-extents along the axis so length matches true mask span
    const cellSpanLong = Math.abs(ux) * cmPerPxX + Math.abs(uy) * cmPerPxY;
    const cellSpanShort = Math.abs(uy) * cmPerPxX + Math.abs(ux) * cmPerPxY;
    const len = maxP - minP + cellSpanLong;
    const wid = maxW - minW + cellSpanShort;
    if (Number.isFinite(len) && len >= 2.0 && lvAreaCm2 >= 2.5) {
      lvLengthCm = len;
      lvWidthCm = Number.isFinite(wid) && wid > 0.5 ? wid : null;
      // ASE 2015 single-plane area-length / ellipsoidal Simpson volume (cm³ = mL)
      lvVolumeMl = (8 * lvAreaCm2 * lvAreaCm2) / (3 * Math.PI * lvLengthCm);
    }
  }

  const laAreaCm2 = laPixels >= 14 ? laPixels * pxAreaCm2 : null;

  // Honest confidence combining softmax sharpness, myocardium continuity, boundary sanity,
  // and pixel-only endocardial contrast (prevents overconfident U-Net logits on blackout/whiteout frames).
  let confidence = 0;
  if (fgCount > 0 && lvPixels >= 20) {
    const meanProb = fgProbSum / fgCount;
    const probScore = Math.max(0, Math.min(0.98, (meanProb - 0.55) / 0.38));
    // Require surrounding myocardium ring (>= 0.50 on apical views including dilated HFrEF; rejects PLAX/non-apical)
    const myoRatio = myoPixels / Math.max(1, lvPixels);
    const myoScore = Math.max(0, Math.min(1, myoRatio / 0.5));
    const edgeFrac = lvBorderTouch / lvPixels;
    const edgeScore = edgeFrac > 0.14 ? Math.max(0, 1 - (edgeFrac - 0.14) / 0.25) : 1;
    const areaScore =
      lvAreaCm2 !== null && lvAreaCm2 >= 4 && lvAreaCm2 <= 115 ? 1 : 0.45;
    const lvMean = lvLumaSum / lvPixels;
    const myoMean = myoPixels > 0 ? myoLumaSum / myoPixels : 0;
    const deltaLuma = myoMean - lvMean;
    const clamp01 = (v: number) => (v <= 0 ? 0 : v >= 1 ? 1 : v);
    const contrastScore =
      clamp01((deltaLuma - 0.015) / 0.055) *
      clamp01((myoMean - 0.08) / 0.12) *
      (1 - clamp01((lvMean - 0.36) / 0.22));
    // Pure mask-geometry apical orientation & mitral-plane continuity checks (100% pixel-only):
    // Accepts globular DCM (aspect ~1.3), while rejecting PLAX, short-axis PSAX-PM/MV/AV, and subcostal views.
    const axisScore = clamp01((lvAxisVert - 0.62) / 0.22);
    const aspect = lvLengthCm !== null && lvWidthCm !== null ? lvLengthCm / lvWidthCm : 0;
    const aspectScore = clamp01((aspect - 1.05) / 0.25);
    const lenScore = lvLengthCm !== null ? clamp01((lvLengthCm - 3.6) / 1.3) : 0;
    const volScore = lvVolumeMl !== null ? clamp01((lvVolumeMl - 12) / 10) : 0;
    let laGeomScore = 0.45;
    if (laPixels >= 14 && lvLengthCm !== null && lvAreaCm2 !== null && laAreaCm2 !== null) {
      const laMeanX = laSumX / laPixels;
      const laMeanY = laSumY / laPixels;
      const dyLa = laMeanY - lvMeanY;
      const dxLa = Math.abs(laMeanX - lvMeanX);
      const minDy = Math.max(2.6, 0.44 * lvLengthCm);
      const dyScore = clamp01((dyLa - (minDy - 0.8)) / 1.1);
      // Apical LA sits coaxially below LV (dx/dy <= 0.22); off-axis PSAX/PLAX false LA blobs have dx/dy >= 0.30
      const alignScore = dyLa > 1.0 ? clamp01(1 - Math.max(0, dxLa / dyLa - 0.22) / 0.22) : 0.2;
      // Apical LA roof must meet LV mitral base (rejects floating distal or deeply nested non-apical LA regions)
      const gapCm = laMinY - lvMaxY;
      const gapScore =
        gapCm > 0.9
          ? clamp01(1 - (gapCm - 0.9) / 1.4)
          : gapCm < -0.9
            ? clamp01(1 - (-0.9 - gapCm) / 0.9)
            : 1;
      const laRatioScore = laAreaCm2 / Math.max(1, lvAreaCm2) > 2.2 ? 0.25 : 1;
      laGeomScore = dyScore * alignScore * gapScore * laRatioScore;
    }
    confidence = Math.max(
      0,
      Math.min(
        0.98,
        probScore *
          myoScore *
          edgeScore *
          areaScore *
          contrastScore *
          axisScore *
          aspectScore *
          lenScore *
          volScore *
          laGeomScore,
      ),
    );
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return {
    mask,
    crop,
    lvAreaCm2,
    lvLengthCm,
    lvVolumeMl,
    laAreaCm2,
    lvPixels,
    myoPixels,
    laPixels,
    confidence,
    inferenceMs: Math.max(0, t1 - t0),
  };
}

export interface AiBeatSummary {
  edvMl: number;
  esvMl: number;
  efPct: number;
  sampleCount: number;
}

interface BeatSample {
  timeS: number;
  volMl: number;
}

/**
 * Rolling ~2.4 s beat-level EDV / ESV / LVEF estimator fed strictly from pixel-only
 * MobileEchoUNet volumes; resets cleanly on probe/case/view/depth transitions.
 */
export class AiBeatTracker {
  private contextKey = '';
  private samples: BeatSample[] = [];

  reset(): void {
    this.contextKey = '';
    this.samples = [];
  }

  push(contextKey: string, timeS: number, volMl: number | null, confidence: number): AiBeatSummary | null {
    if (contextKey !== this.contextKey) {
      this.contextKey = contextKey;
      this.samples = [];
    }
    if (!Number.isFinite(timeS)) return this.summary(contextKey);
    // Keep strictly monotonic timestamps and evict stale (> 2.4 s) or future (> +0.05 s) samples BEFORE confidence check
    const last = this.samples.length > 0 ? this.samples[this.samples.length - 1]! : null;
    if (last && timeS < last.timeS) {
      this.samples = [];
    } else {
      const cutoff = timeS - 2.4;
      while (this.samples.length > 0 && this.samples[0]!.timeS < cutoff) this.samples.shift();
      while (this.samples.length > 0 && this.samples[this.samples.length - 1]!.timeS > timeS + 0.05) {
        this.samples.pop();
      }
    }
    if (volMl === null || !Number.isFinite(volMl) || confidence < 0.55) {
      return this.summary(contextKey);
    }
    this.samples.push({ timeS, volMl });
    if (this.samples.length > 36) this.samples.splice(0, this.samples.length - 36);
    return this.summary(contextKey);
  }

  summary(contextKey?: string): AiBeatSummary | null {
    if (contextKey !== undefined && contextKey !== this.contextKey) return null;
    const n = this.samples.length;
    if (n < 6) return null;
    const spanS = this.samples[n - 1]!.timeS - this.samples[0]!.timeS;
    if (spanS < 0.55) return null;
    const sorted = this.samples.map((s) => s.volMl).sort((a, b) => a - b);
    const esvMl = sorted[Math.floor((n - 1) * 0.1)]!;
    const edvMl = sorted[Math.floor((n - 1) * 0.9)]!;
    if (!(edvMl > 15) || edvMl <= esvMl + 2) return null;
    const efPct = Math.max(5, Math.min(85, ((edvMl - esvMl) / edvMl) * 100));
    return { edvMl, esvMl, efPct, sampleCount: n };
  }
}
