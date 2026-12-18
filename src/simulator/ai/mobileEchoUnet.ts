import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import {
  MOBILE_ECHO_UNET_INT8,
  type AiViewClass,
  type QuantizedLayerSpec,
} from './mobileEchoUnetWeights';

export type { AiViewClass };

/** 6-class segmentation indices (jointly trained on 1,200 real human CAMUS + EchoTwin HIGH). */
export const AI_CLASS_BG = 0;
export const AI_CLASS_LV = 1;
export const AI_CLASS_MYO = 2;
export const AI_CLASS_LA = 3;
export const AI_CLASS_RV = 4;
export const AI_CLASS_RA = 5;

export const AI_NUM_SEG_CLASSES = MOBILE_ECHO_UNET_INT8.numSegClasses; // 6
export const AI_NUM_VIEW_CLASSES = MOBILE_ECHO_UNET_INT8.viewNames.length; // 14
export const AI_INPUT_SIZE = MOBILE_ECHO_UNET_INT8.inputSize; // 96
const S = AI_INPUT_SIZE;
const S2 = S * S;

/** Concise Spanish clinical labels for the 14 pixel-only neural view classes. */
export const AI_VIEW_LABELS: Readonly<Record<AiViewClass, string>> = {
  plax: 'PLAX',
  'psax-av': 'PSAX Ao',
  'psax-mv': 'PSAX VM',
  'psax-pm': 'PSAX pap.',
  'psax-apex': 'PSAX ápex',
  a4c: 'A4C',
  a5c: 'A5C',
  a2c: 'A2C',
  a3c: 'A3C',
  'rv-focused': 'Apical VD',
  'subcostal-4c': 'Subcostal 4C',
  'subcostal-ivc': 'Subcostal VCI',
  'suprasternal-arch': 'Supraesternal',
  other: 'Indeterminada',
};

export type AiSegmentationMode = 'apical-bi' | 'apical-lv' | 'rv-focused' | 'psax' | 'view-only';

/** Map the neural pixel-only view class to its anatomically valid segmentation display mode. */
export function aiSegModeForView(view: AiViewClass): AiSegmentationMode {
  switch (view) {
    case 'a4c':
    case 'a5c':
    case 'a3c':
      return 'apical-bi';
    case 'a2c':
      return 'apical-lv';
    case 'rv-focused':
      return 'rv-focused';
    case 'psax-pm':
    case 'psax-mv':
    case 'psax-apex':
      return 'psax';
    default:
      return 'view-only';
  }
}

/** Analytical tight bounding box of the active ultrasound sector fan in canvas pixels. */
export interface SectorCropBox {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

/** Analytical visible fraction of the ultrasound sector fan inside `crop` in [0, 1] (detects heavy HD zoom). */
export function sectorVisibleFraction(
  sector: SectorMapping & { x?: number; y?: number },
  crop: SectorCropBox,
): number {
  const half = Math.max(0.05, Math.min(Math.PI * 0.49, sector.sectorRad * 0.5));
  const fullR = Math.max(8, sector.depthCm * sector.pxPerCm);
  const fullW = Math.max(8, 2 * fullR * Math.sin(half));
  return Math.max(0, Math.min(1, Math.min(crop.sh / fullR, crop.sw / fullW)));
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

/** Portable, zero-dependency Base64 → signed Int8 → per-channel scaled Float32 decoder (Browser + Worker + Node). */
function decodeInt8WeightsPerChannel(
  b64: string,
  wScales: readonly number[],
  cOut: number,
  expectedLen: number,
): Float32Array {
  const out = new Float32Array(expectedLen);
  const innerSize = Math.max(1, Math.floor(expectedLen / Math.max(1, cOut)));
  let oi = 0;
  let co = 0;
  let within = 0;
  let scale = wScales[0] ?? 0;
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
      within++;
      if (within === innerSize) {
        within = 0;
        co++;
        scale = wScales[co] ?? 0;
      }
    }
  }
  return out;
}

interface CompiledNetV2 {
  layers: Record<string, DecodedLayer>;
  // Pre-allocated scratch buffers (zero GC churn per live frame)
  s0: Float32Array; // 16 x 96 x 96
  s1dw: Float32Array; // 16 x 48 x 48
  s1: Float32Array; // 32 x 48 x 48
  s2dw: Float32Array; // 32 x 24 x 24
  s2: Float32Array; // 48 x 24 x 24
  s3dw: Float32Array; // 48 x 12 x 12
  s3: Float32Array; // 72 x 12 x 12
  b1dw: Float32Array; // 72 x 12 x 12
  b1: Float32Array; // 96 x 12 x 12
  b2dw: Float32Array; // 96 x 12 x 12
  b2: Float32Array; // 72 x 12 x 12
  viewPool: Float32Array; // 144 ([GAP(72), GMP(72)])
  viewHid: Float32Array; // 48
  viewLogits: Float32Array; // 14
  c2: Float32Array; // 120 x 24 x 24
  d2dw: Float32Array; // 120 x 24 x 24
  u2: Float32Array; // 48 x 24 x 24
  c1: Float32Array; // 80 x 48 x 48
  d1dw: Float32Array; // 80 x 48 x 48
  u1: Float32Array; // 32 x 48 x 48
  c0: Float32Array; // 48 x 96 x 96
  d0dw: Float32Array; // 48 x 96 x 96
  u0: Float32Array; // 20 x 96 x 96
  logits: Float32Array; // 6 x 96 x 96
  mirrorBuf: Float32Array; // 96 x 96 scratch for invertLR
  maxProb: Float32Array; // 96 x 96 scratch
  visited: Uint8Array; // 96 x 96 scratch
  queue: Int32Array; // 96 x 96 scratch
}

let cachedNet: CompiledNetV2 | null = null;

function getNet(): CompiledNetV2 {
  if (cachedNet) return cachedNet;
  const layers: Record<string, DecodedLayer> = {};
  for (const spec of MOBILE_ECHO_UNET_INT8.layers as readonly QuantizedLayerSpec[]) {
    const cOut = spec.shape[0]!;
    const cIn = spec.shape[1]!;
    let totalLen = 1;
    for (let k = 0; k < spec.shape.length; k++) totalLen *= spec.shape[k]!;
    layers[spec.name] = {
      w: decodeInt8WeightsPerChannel(spec.wB64, spec.wScales, cOut, totalLen),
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
    s1: new Float32Array(32 * s48),
    s2dw: new Float32Array(32 * s24),
    s2: new Float32Array(48 * s24),
    s3dw: new Float32Array(48 * s12),
    s3: new Float32Array(72 * s12),
    b1dw: new Float32Array(72 * s12),
    b1: new Float32Array(96 * s12),
    b2dw: new Float32Array(96 * s12),
    b2: new Float32Array(72 * s12),
    viewPool: new Float32Array(144),
    viewHid: new Float32Array(48),
    viewLogits: new Float32Array(AI_NUM_VIEW_CLASSES),
    c2: new Float32Array(120 * s24),
    d2dw: new Float32Array(120 * s24),
    u2: new Float32Array(48 * s24),
    c1: new Float32Array(80 * s48),
    d1dw: new Float32Array(80 * s48),
    u1: new Float32Array(32 * s48),
    c0: new Float32Array(48 * S2),
    d0dw: new Float32Array(48 * S2),
    u0: new Float32Array(20 * S2),
    logits: new Float32Array(AI_NUM_SEG_CLASSES * S2),
    mirrorBuf: new Float32Array(S2),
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

/** Dense linear layer with optional ReLU6 activation (shared-encoder 14-view classifier head). */
function fcLinear(
  x: Float32Array,
  layer: DecodedLayer,
  out: Float32Array,
  relu6: boolean,
): void {
  const { w, b, cOut, cIn } = layer;
  for (let co = 0; co < cOut; co++) {
    let sum = b[co]!;
    const wRow = co * cIn;
    for (let ci = 0; ci < cIn; ci++) {
      sum += x[ci]! * w[wRow + ci]!;
    }
    out[co] = relu6 ? (sum <= 0 ? 0 : sum >= 6 ? 6 : sum) : sum;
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

export interface MobileEchoUnetForwardOutput {
  /** Reusable `[6, 96, 96]` CHW segmentation logits buffer (do not hold across subsequent calls). */
  segLogits: Float32Array;
  /** Reusable `[14]` pixel-only view classifier logits buffer (do not hold across subsequent calls). */
  viewLogits: Float32Array;
}

/**
 * Run exact per-channel Int8-dequantized MobileEchoUNet v2 dual-head forward pass on a normalized 96x96 image [0..1].
 * Returns reusable views into `[6, 96, 96]` segmentation logits and `[14]` view classifier logits.
 */
export function runMobileEchoUnetForward(input96: Float32Array): MobileEchoUnetForwardOutput {
  if (input96.length < S2) {
    throw new RangeError(`MobileEchoUNet v2 expected ${S2} input pixels, got ${input96.length}`);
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

  // Head 2: Shared-encoder [GAP(72), GMP(72)] -> fc1(48, ReLU6) -> fc2(14) pixel-only view recognition
  const b2Area = 12 * 12;
  const invB2 = 1 / b2Area;
  for (let c = 0; c < 72; c++) {
    const base = c * b2Area;
    let sum = 0;
    let mx = -Infinity;
    for (let i = 0; i < b2Area; i++) {
      const v = net.b2[base + i]!;
      sum += v;
      if (v > mx) mx = v;
    }
    net.viewPool[c] = sum * invB2;
    net.viewPool[72 + c] = mx;
  }
  fcLinear(net.viewPool, L['view_fc1']!, net.viewHid, true);
  fcLinear(net.viewHid, L['view_fc2']!, net.viewLogits, false);

  // Head 1: 6-class U-Net decoder (BG, LV, Myo, LA, RV, RA)
  upsample2xConcat(net.b2, 72, 12, 12, net.s2, 48, net.c2);
  dwConv3Relu6(net.c2, 24, 24, L['d2.dw']!, net.d2dw);
  pwConv1(net.d2dw, 24 * 24, L['d2.pw']!, net.u2, true);

  upsample2xConcat(net.u2, 48, 24, 24, net.s1, 32, net.c1);
  dwConv3Relu6(net.c1, 48, 48, L['d1.dw']!, net.d1dw);
  pwConv1(net.d1dw, 48 * 48, L['d1.pw']!, net.u1, true);

  upsample2xConcat(net.u1, 32, 48, 48, net.s0, 16, net.c0);
  dwConv3Relu6(net.c0, 96, 96, L['d0.dw']!, net.d0dw);
  pwConv1(net.d0dw, 96 * 96, L['d0.pw']!, net.u0, true);

  pwConv1(net.u0, 96 * 96, L['head']!, net.logits, false);
  return { segLogits: net.logits, viewLogits: net.viewLogits };
}

/** Backwards-compatible segmentation-logits helper returning `[6, 96, 96]` CHW logits. */
export function runMobileEchoUnetLogits(input96: Float32Array): Float32Array {
  return runMobileEchoUnetForward(input96).segLogits;
}

/** Mirror a 96x96 row-major float grid horizontally into `dst` (for invertLR canonicalization). */
function mirrorFloatGridX(src: Float32Array, dst: Float32Array): void {
  for (let y = 0; y < S; y++) {
    const row = y * S;
    for (let x = 0; x < S; x++) {
      dst[row + (S - 1 - x)] = src[row + x]!;
    }
  }
}

/** Mirror a 96x96 row-major byte mask horizontally in place. */
function mirrorMaskInPlaceX(mask: Uint8Array): void {
  const half = S >> 1;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    for (let x = 0; x < half; x++) {
      const a = row + x;
      const b = row + (S - 1 - x);
      const tmp = mask[a]!;
      mask[a] = mask[b]!;
      mask[b] = tmp;
    }
  }
}

/** Keep only the largest 4-connected component of `targetClass` in a 96x96 mask (zero per-component array churn). */
function keepLargestComponent(
  mask: Uint8Array,
  targetClass: number,
  minPixels: number,
  visited: Uint8Array,
  queue: Int32Array,
): number {
  visited.fill(0);
  let bestCount = 0;
  let bestPixels: Int32Array | null = null;

  for (let i = 0; i < S2; i++) {
    if (mask[i] !== targetClass || visited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    while (head < tail) {
      const idx = queue[head++]!;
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
    if (tail > bestCount) {
      bestCount = tail;
      bestPixels = queue.slice(0, tail);
    }
  }

  for (let i = 0; i < S2; i++) {
    if (mask[i] === targetClass) mask[i] = AI_CLASS_BG;
  }
  if (bestPixels && bestCount >= minPixels) {
    for (let k = 0; k < bestCount; k++) mask[bestPixels[k]!] = targetClass;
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
    let touchesLv = false;
    while (head < tail) {
      const idx = queue[head++]!;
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
    if (!touchesLv || tail < minPixels) {
      for (let k = 0; k < tail; k++) mask[queue[k]!] = AI_CLASS_BG;
    }
  }
}

function clearClass(mask: Uint8Array, targetClass: number): void {
  for (let i = 0; i < S2; i++) {
    if (mask[i] === targetClass) mask[i] = AI_CLASS_BG;
  }
}

export interface AiSegmentationResult {
  /** 96x96 cleaned class map (0=bg, 1=LV, 2=Myo, 3=LA, 4=RV, 5=RA) aligned with the display canvas. */
  mask: Uint8Array;
  /** Physical crop box on the display canvas corresponding to the 96x96 mask. */
  crop: SectorCropBox;
  /** Pixel-only neural 14-class view recognition result. */
  viewClass: AiViewClass;
  /** Calibrated view recognition confidence in [0, 1] (penalized on blackout/whiteout/off-axis). */
  viewConfidence: number;
  /** Active segmentation display mode dispatched from `viewClass`. */
  segMode: AiSegmentationMode;
  /** LV cavity cross-sectional area (cm²), or null if LV not reliably detected. */
  lvAreaCm2: number | null;
  /** LV principal long-axis length (cm) in apical views, or null in short-axis / undetected. */
  lvLengthCm: number | null;
  /** Single-plane area-length Simpson LV volume (mL) in apical views, or null in short-axis / undetected. */
  lvVolumeMl: number | null;
  /** LA cavity cross-sectional area (cm²), or null if not detected or suppressed by view. */
  laAreaCm2: number | null;
  /** RV cavity cross-sectional area (cm²), or null if not detected or suppressed by view. */
  rvAreaCm2: number | null;
  /** RA cavity cross-sectional area (cm²), or null if not detected or suppressed by view. */
  raAreaCm2: number | null;
  /** Pixel counts after connected-component cleanup. */
  lvPixels: number;
  myoPixels: number;
  laPixels: number;
  rvPixels: number;
  raPixels: number;
  /** Honest segmentation confidence in [0, 1] (0 on view-only views like PLAX/PSAX-AV/Subcostal). */
  confidence: number;
  /** Inference wall time (ms). */
  inferenceMs: number;
}

const clamp01 = (v: number): number => (v <= 0 ? 0 : v >= 1 ? 1 : v);

/**
 * Segment a 96x96 normalized grayscale ultrasound sector `[0..1]` purely from pixels,
 * recognize its echocardiographic view across 14 classes, and derive physically calibrated
 * all-chamber clinical metrics using `crop` and `pxPerCm`.
 * When `invertLR` is true, canonicalizes horizontally before neural inference and mirrors the mask back.
 */
export function segmentGrayscale96(
  input96: Float32Array,
  crop: SectorCropBox,
  pxPerCm: number,
  invertLR = false,
  sectorCoverage = 1,
): AiSegmentationResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const net = getNet();
  const feed = invertLR ? (mirrorFloatGridX(input96, net.mirrorBuf), net.mirrorBuf) : input96;
  const { segLogits, viewLogits } = runMobileEchoUnetForward(feed);

  // 1. Pixel-only image quality sanity check (rejects blackout/whiteout gain extremes honestly)
  let sum = 0;
  let sumSq = 0;
  let activeCount = 0;
  let activeSum = 0;
  let brightCount = 0;
  let maxVal = 0;
  for (let i = 0; i < S2; i++) {
    const v = feed[i]!;
    sum += v;
    sumSq += v * v;
    if (v > maxVal) maxVal = v;
    if (v > 0.03) {
      activeCount++;
      activeSum += v;
      if (v > 0.88) brightCount++;
    }
  }
  const mean = sum / S2;
  const std = Math.sqrt(Math.max(0, sumSq / S2 - mean * mean));
  const activeMean = activeCount > 0 ? activeSum / activeCount : 0;
  const satFrac = activeCount > 0 ? brightCount / activeCount : 0;
  // Heavy HD zoom (>= 1.6x) that crops >28% of the sector fan truncates chamber landmarks; attenuate confidence honestly
  const covQuality = sectorCoverage >= 0.72 ? 1 : clamp01((sectorCoverage - 0.42) / 0.3);
  const signalQuality =
    covQuality *
    clamp01((std - 0.04) / 0.08) *
    clamp01((maxVal - 0.16) / 0.18) *
    (1 - clamp01((activeMean - 0.72) / 0.18)) *
    (1 - clamp01((satFrac - 0.55) / 0.3));

  // 2. Head 2 softmax -> pixel-only 14-class view recognition
  let bestViewIdx = 0;
  let bestViewL = viewLogits[0]!;
  for (let k = 1; k < AI_NUM_VIEW_CLASSES; k++) {
    const lv = viewLogits[k]!;
    if (lv > bestViewL) {
      bestViewL = lv;
      bestViewIdx = k;
    }
  }
  let viewExpSum = 0;
  for (let k = 0; k < AI_NUM_VIEW_CLASSES; k++) {
    viewExpSum += Math.exp(viewLogits[k]! - bestViewL);
  }
  const rawViewProb = viewExpSum > 0 ? 1 / viewExpSum : 0;
  const rawViewClass = MOBILE_ECHO_UNET_INT8.viewNames[bestViewIdx] ?? 'other';
  const viewConfidence = Math.max(0, Math.min(0.99, rawViewProb * signalQuality));
  const viewClass: AiViewClass = signalQuality < 0.25 ? 'other' : rawViewClass;
  const segMode = aiSegModeForView(viewClass);

  const mask = new Uint8Array(S2);
  // Non-segmented views (PLAX, PSAX-AV, Subcostal, Suprasternal, Other) emit zero contours + honest view pill
  if (segMode === 'view-only' || viewConfidence < 0.38) {
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      mask,
      crop,
      viewClass,
      viewConfidence,
      segMode: 'view-only',
      lvAreaCm2: null,
      lvLengthCm: null,
      lvVolumeMl: null,
      laAreaCm2: null,
      rvAreaCm2: null,
      raAreaCm2: null,
      lvPixels: 0,
      myoPixels: 0,
      laPixels: 0,
      rvPixels: 0,
      raPixels: 0,
      confidence: 0,
      inferenceMs: Math.max(0, t1 - t0),
    };
  }

  // 3. Head 1 argmax + per-pixel softmax sharpness across all 6 classes
  const maxProb = net.maxProb;
  for (let i = 0; i < S2; i++) {
    const l0 = segLogits[i]!;
    const l1 = segLogits[S2 + i]!;
    const l2 = segLogits[2 * S2 + i]!;
    const l3 = segLogits[3 * S2 + i]!;
    const l4 = segLogits[4 * S2 + i]!;
    const l5 = segLogits[5 * S2 + i]!;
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
    if (l4 > bestL) {
      bestL = l4;
      bestC = 4;
    }
    if (l5 > bestL) {
      bestL = l5;
      bestC = 5;
    }
    mask[i] = bestC;
    const denom =
      Math.exp(l0 - bestL) +
      Math.exp(l1 - bestL) +
      Math.exp(l2 - bestL) +
      Math.exp(l3 - bestL) +
      Math.exp(l4 - bestL) +
      Math.exp(l5 - bestL);
    maxProb[i] = 1 / denom;
  }

  // 4. View-dispatched anatomical chamber gating (prevents cross-view false blobs)
  if (segMode === 'apical-lv') {
    clearClass(mask, AI_CLASS_RV);
    clearClass(mask, AI_CLASS_RA);
  } else if (segMode === 'psax') {
    clearClass(mask, AI_CLASS_LA);
    clearClass(mask, AI_CLASS_RA);
  } else if (viewClass === 'a5c' || viewClass === 'a3c') {
    clearClass(mask, AI_CLASS_RA);
    if (viewClass === 'a3c') clearClass(mask, AI_CLASS_RV);
  }

  // 5. Connected-component cleanup per chamber
  const lvPixels = keepLargestComponent(mask, AI_CLASS_LV, 18, net.visited, net.queue);
  const laPixels = keepLargestComponent(mask, AI_CLASS_LA, 14, net.visited, net.queue);
  const rvPixels = keepLargestComponent(mask, AI_CLASS_RV, 18, net.visited, net.queue);
  const raPixels = keepLargestComponent(mask, AI_CLASS_RA, 14, net.visited, net.queue);
  cleanMyocardiumComponents(mask, 12, net.visited, net.queue);

  // 6. Physical scale & per-chamber measurements (computed in canonical coords; areas/lengths are mirror-invariant!)
  const safePxPerCm = Number.isFinite(pxPerCm) && pxPerCm > 1e-3 ? pxPerCm : 1;
  const cmPerPxX = crop.sw / S / safePxPerCm;
  const cmPerPxY = crop.sh / S / safePxPerCm;
  const pxAreaCm2 = cmPerPxX * cmPerPxY;

  let myoPixels = 0;
  let fgProbSum = 0;
  let fgCount = 0;
  let primaryBorderTouch = 0;
  let lvSumX = 0;
  let lvSumY = 0;
  let lvLumaSum = 0;
  let myoLumaSum = 0;
  let rvLumaSum = 0;
  const primaryClass = segMode === 'rv-focused' ? AI_CLASS_RV : AI_CLASS_LV;

  for (let y = 0; y < S; y++) {
    const row = y * S;
    const pyCm = (y + 0.5) * cmPerPxY;
    for (let x = 0; x < S; x++) {
      const i = row + x;
      const c = mask[i]!;
      if (c === AI_CLASS_BG) continue;
      fgProbSum += maxProb[i]!;
      fgCount++;
      if (c === primaryClass && (x <= 1 || x >= S - 2 || y <= 1 || y >= S - 2)) {
        primaryBorderTouch++;
      }
      if (c === AI_CLASS_LV) {
        lvSumX += (x + 0.5) * cmPerPxX;
        lvSumY += pyCm;
        lvLumaSum += feed[i]!;
      } else if (c === AI_CLASS_MYO) {
        myoPixels++;
        myoLumaSum += feed[i]!;
      } else if (c === AI_CLASS_RV) {
        rvLumaSum += feed[i]!;
      }
    }
  }

  let lvAreaCm2: number | null = lvPixels >= 18 ? lvPixels * pxAreaCm2 : null;
  let lvLengthCm: number | null = null;
  let lvVolumeMl: number | null = null;

  // Single-plane Simpson / area-length LV volume applies strictly to apical long-axis views (not PSAX)
  if (segMode !== 'psax' && lvPixels >= 18 && lvAreaCm2 !== null) {
    const mx = lvSumX / lvPixels;
    const my = lvSumY / lvPixels;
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
    let minP = Infinity;
    let maxP = -Infinity;
    for (let y = 0; y < S; y++) {
      const row = y * S;
      const cy = (y + 0.5) * cmPerPxY - my;
      for (let x = 0; x < S; x++) {
        if (mask[row + x] !== AI_CLASS_LV) continue;
        const cx = (x + 0.5) * cmPerPxX - mx;
        const proj = cx * ux + cy * uy;
        if (proj < minP) minP = proj;
        if (proj > maxP) maxP = proj;
      }
    }
    const cellSpanLong = Math.abs(ux) * cmPerPxX + Math.abs(uy) * cmPerPxY;
    const len = maxP - minP + cellSpanLong;
    if (Number.isFinite(len) && len >= 2.0 && lvAreaCm2 >= 2.5) {
      lvLengthCm = len;
      lvVolumeMl = (8 * lvAreaCm2 * lvAreaCm2) / (3 * Math.PI * lvLengthCm);
    }
  }

  const laAreaCm2 = laPixels >= 14 ? laPixels * pxAreaCm2 : null;
  const rvAreaCm2 = rvPixels >= 18 ? rvPixels * pxAreaCm2 : null;
  const raAreaCm2 = raPixels >= 14 ? raPixels * pxAreaCm2 : null;

  // 7. Honest segmentation confidence combining neural view certainty, softmax sharpness, contrast, and primary chamber sanity
  let confidence = 0;
  const primaryPixels = primaryClass === AI_CLASS_RV ? rvPixels : lvPixels;
  if (fgCount > 0 && primaryPixels >= 18) {
    const meanProb = fgProbSum / fgCount;
    const probScore = clamp01((meanProb - 0.52) / 0.4) * 0.98;
    const edgeFrac = primaryBorderTouch / primaryPixels;
    const edgeScore = edgeFrac > 0.16 ? clamp01(1 - (edgeFrac - 0.16) / 0.25) : 1;
    const viewScore = clamp01((viewConfidence - 0.35) / 0.45);
    let structureScore = 1;
    let contrastScore = signalQuality;
    if (primaryClass === AI_CLASS_LV) {
      const myoRatio = myoPixels / Math.max(1, lvPixels);
      // Thin-walled dilated HFrEF (EDV ~270 mL) has myo/LV ≈ 0.28–0.30 in apical views; PSAX remains >= 0.42
      const minMyoRatio = segMode === 'psax' ? 0.42 : 0.28;
      const myoScore = clamp01(myoRatio / minMyoRatio);
      const lvMean = lvLumaSum / lvPixels;
      const myoMean = myoPixels > 0 ? myoLumaSum / myoPixels : 0;
      const deltaLuma = myoMean - lvMean;
      contrastScore =
        signalQuality *
        clamp01((deltaLuma - 0.015) / 0.055) *
        clamp01((myoMean - 0.07) / 0.12) *
        (1 - clamp01((lvMean - 0.38) / 0.22));
      const areaOk =
        segMode === 'psax'
          ? lvAreaCm2 !== null && lvAreaCm2 >= 2.5 && lvAreaCm2 <= 65
          : lvAreaCm2 !== null && lvAreaCm2 >= 4 && lvAreaCm2 <= 115 && lvVolumeMl !== null && lvVolumeMl >= 12;
      structureScore = myoScore * (areaOk ? 1 : 0.45);
    } else {
      // RV-focused: require clean dark RV cavity vs surrounding tissue
      const rvMean = rvLumaSum / rvPixels;
      contrastScore = signalQuality * (1 - clamp01((rvMean - 0.38) / 0.22));
      const areaOk = rvAreaCm2 !== null && rvAreaCm2 >= 3.5 && rvAreaCm2 <= 85;
      structureScore = areaOk ? 1 : 0.45;
    }
    confidence = Math.max(
      0,
      Math.min(0.98, probScore * viewScore * edgeScore * structureScore * contrastScore),
    );
  }

  // 8. Mirror mask back to display orientation when L/R inversion is active
  if (invertLR) {
    mirrorMaskInPlaceX(mask);
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return {
    mask,
    crop,
    viewClass,
    viewConfidence,
    segMode,
    lvAreaCm2,
    lvLengthCm,
    lvVolumeMl,
    laAreaCm2,
    rvAreaCm2,
    raAreaCm2,
    lvPixels,
    myoPixels,
    laPixels,
    rvPixels,
    raPixels,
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

export interface AiFacSummary {
  edaCm2: number;
  esaCm2: number;
  facPct: number;
  sampleCount: number;
}

interface AreaSample {
  timeS: number;
  areaCm2: number;
}

/**
 * Rolling ~2.4 s beat-level Fractional Area Change (FAC %) estimator for pixel-only
 * RV-focused (RV FAC %) and PSAX short-axis (LV FAC %) views.
 */
export class AiFacTracker {
  private contextKey = '';
  private samples: AreaSample[] = [];

  reset(): void {
    this.contextKey = '';
    this.samples = [];
  }

  push(contextKey: string, timeS: number, areaCm2: number | null, confidence: number): AiFacSummary | null {
    if (contextKey !== this.contextKey) {
      this.contextKey = contextKey;
      this.samples = [];
    }
    if (!Number.isFinite(timeS)) return this.summary(contextKey);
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
    if (areaCm2 === null || !Number.isFinite(areaCm2) || confidence < 0.55) {
      return this.summary(contextKey);
    }
    this.samples.push({ timeS, areaCm2 });
    if (this.samples.length > 36) this.samples.splice(0, this.samples.length - 36);
    return this.summary(contextKey);
  }

  summary(contextKey?: string): AiFacSummary | null {
    if (contextKey !== undefined && contextKey !== this.contextKey) return null;
    const n = this.samples.length;
    if (n < 6) return null;
    const spanS = this.samples[n - 1]!.timeS - this.samples[0]!.timeS;
    if (spanS < 0.55) return null;
    const sorted = this.samples.map((s) => s.areaCm2).sort((a, b) => a - b);
    const esaCm2 = sorted[Math.floor((n - 1) * 0.1)]!;
    const edaCm2 = sorted[Math.floor((n - 1) * 0.9)]!;
    if (!(edaCm2 > 3) || edaCm2 <= esaCm2 + 0.4) return null;
    const facPct = Math.max(5, Math.min(82, ((edaCm2 - esaCm2) / edaCm2) * 100));
    return { edaCm2, esaCm2, facPct, sampleCount: n };
  }
}
