import { simpsonBiplaneVolume, simpsonSinglePlaneVolume } from '@/clinical/formulas';
import {
  AI_CLASS_BG,
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  AI_NUM_QUAL_OUTPUTS,
  AI_NUM_SEG_CLASSES,
  AI_NUM_VIEW_CLASSES,
  AI_VIEW_LABELS,
  aiSegModeForView,
  sectorCropBox,
  sectorVisibleFraction,
  type AiSegmentationMode,
  type AiViewClass,
  type SectorArcGeometry,
  type SectorCropBox,
} from './aiConstants';
import {
  MOBILE_ECHO_UNET_INT8,
  type QuantizedLayerSpec,
} from './mobileEchoUnetWeights';
import { predictPlaxKeypointsFromFeatures, type AiPlaxKeypoints } from './plaxKeypointHead';

export type { AiPlaxKeypoints, PlaxCaliperLine } from './plaxKeypointHead';
export {
  AI_CLASS_BG,
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  AI_NUM_QUAL_OUTPUTS,
  AI_NUM_SEG_CLASSES,
  AI_NUM_VIEW_CLASSES,
  AI_VIEW_LABELS,
  aiSegModeForView,
  sectorCropBox,
  sectorVisibleFraction,
  type AiSegmentationMode,
  type AiViewClass,
  type SectorArcGeometry,
  type SectorCropBox,
};

const S = AI_INPUT_SIZE;
const S2 = S * S;
const SIMPSON_DISCS = 20;

interface DecodedLayer {
  w: Float32Array;
  b: Float32Array;
  cOut: number;
  cIn: number;
  stride: 1 | 2;
  dilation: 1 | 2;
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

interface CompiledNetV3 {
  layers: Record<string, DecodedLayer>;
  // Pre-allocated scratch buffers (zero GC churn per live frame)
  s0: Float32Array; // 16 x 128 x 128
  s1dw: Float32Array; // 16 x 64 x 64
  s1: Float32Array; // 32 x 64 x 64
  s2dw: Float32Array; // 32 x 32 x 32
  s2: Float32Array; // 56 x 32 x 32
  s3dw: Float32Array; // 56 x 16 x 16
  s3: Float32Array; // 96 x 16 x 16
  s4dw: Float32Array; // 96 x 8 x 8
  s4: Float32Array; // 144 x 8 x 8
  b1dw: Float32Array; // 144 x 8 x 8
  b1: Float32Array; // 160 x 8 x 8
  b2dw: Float32Array; // 160 x 8 x 8
  b2: Float32Array; // 128 x 8 x 8
  seGap: Float32Array; // max SE channels = 160
  seHid: Float32Array; // max SE bottleneck = 40
  seGate: Float32Array; // max SE channels = 160
  viewPool: Float32Array; // 256 ([GAP(128), GMP(128)])
  viewHid: Float32Array; // 64
  viewLogits: Float32Array; // 14
  qualLogits: Float32Array; // 3
  c3: Float32Array; // 224 x 16 x 16
  d3dw: Float32Array; // 224 x 16 x 16
  u3: Float32Array; // 80 x 16 x 16
  c2: Float32Array; // 136 x 32 x 32
  d2dw: Float32Array; // 136 x 32 x 32
  u2: Float32Array; // 48 x 32 x 32
  c1: Float32Array; // 80 x 64 x 64
  d1dw: Float32Array; // 80 x 64 x 64
  u1: Float32Array; // 32 x 64 x 64
  c0: Float32Array; // 48 x 128 x 128
  d0dw: Float32Array; // 48 x 128 x 128
  u0: Float32Array; // 20 x 128 x 128
  logits: Float32Array; // 6 x 128 x 128
  mirrorBuf: Float32Array; // 128 x 128 scratch for invertLR
  maxProb: Float32Array; // 128 x 128 scratch
  visited: Uint8Array; // 128 x 128 scratch
  queue: Int32Array; // 128 x 128 scratch
}

let cachedNet: CompiledNetV3 | null = null;

function getNet(): CompiledNetV3 {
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
      dilation: spec.dilation ?? 1,
    };
  }
  const s64 = 64 * 64;
  const s32 = 32 * 32;
  const s16 = 16 * 16;
  const s8 = 8 * 8;
  cachedNet = {
    layers,
    s0: new Float32Array(16 * S2),
    s1dw: new Float32Array(16 * s64),
    s1: new Float32Array(32 * s64),
    s2dw: new Float32Array(32 * s32),
    s2: new Float32Array(56 * s32),
    s3dw: new Float32Array(56 * s16),
    s3: new Float32Array(96 * s16),
    s4dw: new Float32Array(96 * s8),
    s4: new Float32Array(144 * s8),
    b1dw: new Float32Array(144 * s8),
    b1: new Float32Array(160 * s8),
    b2dw: new Float32Array(160 * s8),
    b2: new Float32Array(128 * s8),
    seGap: new Float32Array(160),
    seHid: new Float32Array(40),
    seGate: new Float32Array(160),
    viewPool: new Float32Array(256),
    viewHid: new Float32Array(64),
    viewLogits: new Float32Array(AI_NUM_VIEW_CLASSES),
    qualLogits: new Float32Array(AI_NUM_QUAL_OUTPUTS),
    c3: new Float32Array(224 * s16),
    d3dw: new Float32Array(224 * s16),
    u3: new Float32Array(80 * s16),
    c2: new Float32Array(136 * s32),
    d2dw: new Float32Array(136 * s32),
    u2: new Float32Array(48 * s32),
    c1: new Float32Array(80 * s64),
    d1dw: new Float32Array(80 * s64),
    u1: new Float32Array(32 * s64),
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

/** Depthwise 3x3 conv (pad = dilation, stride 1 or 2, dilation 1 or 2) + ReLU6. */
function dwConv3Relu6(
  x: Float32Array,
  hIn: number,
  wIn: number,
  layer: DecodedLayer,
  out: Float32Array,
): void {
  const { w, b, cOut, stride, dilation } = layer;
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
      const iy0 = iy - dilation;
      const iy2 = iy + dilation;
      const r1 = xBase + iy * wIn;
      const oRow = oBase + oy * wOut;
      for (let ox = 0; ox < wOut; ox++) {
        const ix = ox * stride;
        const ix0 = ix - dilation;
        const ix2 = ix + dilation;
        let sum = bias + x[r1 + ix]! * w11;
        if (ix0 >= 0) sum += x[r1 + ix0]! * w10;
        if (ix2 < wIn) sum += x[r1 + ix2]! * w12;
        if (iy0 >= 0) {
          const r0 = xBase + iy0 * wIn;
          sum += x[r0 + ix]! * w01;
          if (ix0 >= 0) sum += x[r0 + ix0]! * w00;
          if (ix2 < wIn) sum += x[r0 + ix2]! * w02;
        }
        if (iy2 < hIn) {
          const r2 = xBase + iy2 * wIn;
          sum += x[r2 + ix]! * w21;
          if (ix0 >= 0) sum += x[r2 + ix0]! * w20;
          if (ix2 < wIn) sum += x[r2 + ix2]! * w22;
        }
        out[oRow + ox] = sum <= 0 ? 0 : sum >= 6 ? 6 : sum;
      }
    }
  }
}

/** Pointwise 1x1 conv with 4x unrolled spatial accumulation and optional ReLU6 activation. */
function pwConv1(
  x: Float32Array,
  area: number,
  layer: DecodedLayer,
  out: Float32Array,
  relu6: boolean,
): void {
  const { w, b, cOut, cIn } = layer;
  const area4 = area & ~3;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * area;
    const bias = b[co]!;
    const wRow = co * cIn;
    out.fill(bias, oBase, oBase + area);
    for (let ci = 0; ci < cIn; ci++) {
      const weight = w[wRow + ci]!;
      if (weight === 0) continue;
      const xBase = ci * area;
      let i = 0;
      for (; i < area4; i += 4) {
        out[oBase + i] = out[oBase + i]! + x[xBase + i]! * weight;
        out[oBase + i + 1] = out[oBase + i + 1]! + x[xBase + i + 1]! * weight;
        out[oBase + i + 2] = out[oBase + i + 2]! + x[xBase + i + 2]! * weight;
        out[oBase + i + 3] = out[oBase + i + 3]! + x[xBase + i + 3]! * weight;
      }
      for (; i < area; i++) {
        out[oBase + i] = out[oBase + i]! + x[xBase + i]! * weight;
      }
    }
    if (relu6) {
      const end = oBase + area;
      for (let i = oBase; i < end; i++) {
        const v = out[i]!;
        out[i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
      }
    }
  }
}

/** Dense linear layer with optional ReLU6 activation. */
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

/** Squeeze-and-Excitation in-place channel gating: GAP -> fc1(ReLU6) -> fc2(HardSigmoid). */
function seBlockInPlace(
  x: Float32Array,
  channels: number,
  area: number,
  se1: DecodedLayer,
  se2: DecodedLayer,
  gapBuf: Float32Array,
  hidBuf: Float32Array,
  gateBuf: Float32Array,
): void {
  const invArea = 1 / area;
  for (let c = 0; c < channels; c++) {
    const base = c * area;
    let sum = 0;
    for (let i = 0; i < area; i++) sum += x[base + i]!;
    gapBuf[c] = sum * invArea;
  }
  fcLinear(gapBuf, se1, hidBuf, true);
  fcLinear(hidBuf, se2, gateBuf, false);
  for (let c = 0; c < channels; c++) {
    const raw = gateBuf[c]! / 6 + 0.5;
    const g = raw <= 0 ? 0 : raw >= 1 ? 1 : raw;
    const base = c * area;
    for (let i = 0; i < area; i++) {
      x[base + i] = x[base + i]! * g;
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

export interface MobileEchoUnetForwardOutput {
  /** Reusable `[6, 128, 128]` CHW segmentation logits buffer (do not hold across subsequent calls). */
  segLogits: Float32Array;
  /** Reusable `[14]` temperature-calibrated pixel-only view classifier logits buffer. */
  viewLogits: Float32Array;
  /** Reusable `[3]` pixel-only clinical QC logits: `[foreshortening01, imageQuality01, systolicPhase01]`. */
  qualLogits: Float32Array;
  /** Reusable `[48, 32, 32]` decoder stage-2 feature map (consumed by v4 PLAX keypoint head). */
  u2: Float32Array;
  /** Reusable `[56, 32, 32]` encoder stage-2 feature map (consumed by v4 PLAX keypoint head). */
  s2: Float32Array;
}

/**
 * Run exact per-channel Int8-dequantized MobileEchoUNet v3 3-head forward pass on a normalized 128×128 image `[0..1]`.
 * Returns reusable views into `[6, 128, 128]` segmentation logits, `[14]` view logits, and `[3]` clinical QC logits.
 */
export function runMobileEchoUnetForward(input128: Float32Array): MobileEchoUnetForwardOutput {
  if (input128.length < S2) {
    throw new RangeError(`MobileEchoUNet v3 expected ${S2} input pixels, got ${input128.length}`);
  }
  const net = getNet();
  const L = net.layers;

  // 4-stage encoder (128 -> 64 -> 32 -> 16 -> 8) + Squeeze-and-Excitation
  conv3StemRelu6(input128, L['stem']!, net.s0);

  dwConv3Relu6(net.s0, 128, 128, L['e1.dw']!, net.s1dw);
  pwConv1(net.s1dw, 64 * 64, L['e1.pw']!, net.s1, true);

  dwConv3Relu6(net.s1, 64, 64, L['e2.dw']!, net.s2dw);
  pwConv1(net.s2dw, 32 * 32, L['e2.pw']!, net.s2, true);
  seBlockInPlace(net.s2, 56, 32 * 32, L['e2.se1']!, L['e2.se2']!, net.seGap, net.seHid, net.seGate);

  dwConv3Relu6(net.s2, 32, 32, L['e3.dw']!, net.s3dw);
  pwConv1(net.s3dw, 16 * 16, L['e3.pw']!, net.s3, true);
  seBlockInPlace(net.s3, 96, 16 * 16, L['e3.se1']!, L['e3.se2']!, net.seGap, net.seHid, net.seGate);

  dwConv3Relu6(net.s3, 16, 16, L['e4.dw']!, net.s4dw);
  pwConv1(net.s4dw, 8 * 8, L['e4.pw']!, net.s4, true);

  // Dilated bottleneck (b1 d=1 + SE -> b2 d=2 + SE) for full-sector context
  dwConv3Relu6(net.s4, 8, 8, L['b1.dw']!, net.b1dw);
  pwConv1(net.b1dw, 8 * 8, L['b1.pw']!, net.b1, true);
  seBlockInPlace(net.b1, 160, 8 * 8, L['b1.se1']!, L['b1.se2']!, net.seGap, net.seHid, net.seGate);

  dwConv3Relu6(net.b1, 8, 8, L['b2.dw']!, net.b2dw);
  pwConv1(net.b2dw, 8 * 8, L['b2.pw']!, net.b2, true);
  seBlockInPlace(net.b2, 128, 8 * 8, L['b2.se1']!, L['b2.se2']!, net.seGap, net.seHid, net.seGate);

  // Head 2 (14-view recognition) & Head 3 (pixel-only clinical QC): [GAP(128), GMP(128)] -> fc1(64)
  const b2Area = 8 * 8;
  const invB2 = 1 / b2Area;
  for (let c = 0; c < 128; c++) {
    const base = c * b2Area;
    let sum = 0;
    let mx = -Infinity;
    for (let i = 0; i < b2Area; i++) {
      const v = net.b2[base + i]!;
      sum += v;
      if (v > mx) mx = v;
    }
    net.viewPool[c] = sum * invB2;
    net.viewPool[128 + c] = mx;
  }
  fcLinear(net.viewPool, L['view_fc1']!, net.viewHid, true);
  fcLinear(net.viewHid, L['view_fc2']!, net.viewLogits, false);
  fcLinear(net.viewHid, L['qual_fc']!, net.qualLogits, false);

  // Head 1: 4-stage 6-class U-Net decoder (8 -> 16 -> 32 -> 64 -> 128)
  upsample2xConcat(net.b2, 128, 8, 8, net.s3, 96, net.c3);
  dwConv3Relu6(net.c3, 16, 16, L['d3.dw']!, net.d3dw);
  pwConv1(net.d3dw, 16 * 16, L['d3.pw']!, net.u3, true);

  upsample2xConcat(net.u3, 80, 16, 16, net.s2, 56, net.c2);
  dwConv3Relu6(net.c2, 32, 32, L['d2.dw']!, net.d2dw);
  pwConv1(net.d2dw, 32 * 32, L['d2.pw']!, net.u2, true);

  upsample2xConcat(net.u2, 48, 32, 32, net.s1, 32, net.c1);
  dwConv3Relu6(net.c1, 64, 64, L['d1.dw']!, net.d1dw);
  pwConv1(net.d1dw, 64 * 64, L['d1.pw']!, net.u1, true);

  upsample2xConcat(net.u1, 32, 64, 64, net.s0, 16, net.c0);
  dwConv3Relu6(net.c0, 128, 128, L['d0.dw']!, net.d0dw);
  pwConv1(net.d0dw, 128 * 128, L['d0.pw']!, net.u0, true);

  pwConv1(net.u0, 128 * 128, L['head']!, net.logits, false);
  return {
    segLogits: net.logits,
    viewLogits: net.viewLogits,
    qualLogits: net.qualLogits,
    u2: net.u2,
    s2: net.s2,
  };
}

/** Backwards-compatible segmentation-logits helper returning `[6, 128, 128]` CHW logits. */
export function runMobileEchoUnetLogits(input128: Float32Array): Float32Array {
  return runMobileEchoUnetForward(input128).segLogits;
}

/** Mirror a 128×128 row-major float grid horizontally into `dst` (for invertLR canonicalization). */
function mirrorFloatGridX(src: Float32Array, dst: Float32Array): void {
  for (let y = 0; y < S; y++) {
    const row = y * S;
    for (let x = 0; x < S; x++) {
      dst[row + (S - 1 - x)] = src[row + x]!;
    }
  }
}

/** Mirror a 128×128 row-major byte mask horizontally in place. */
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

/** Keep only the largest 4-connected component of `targetClass` in a 128×128 mask. */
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

/** A thin RV apex in A4C can lose a strip of blood to the background
 * class. Recover only a single layer of dark, nonblank samples adjacent
 * to the connected cavity. Stay above its centroid, away from the TV,
 * and leave isolated pixels and extensive acoustic dropout alone. */
function refineRvApex(
  mask: Uint8Array, gray: Float32Array, confidence: Float32Array,
  queue: Int32Array, candidates: Uint8Array, area: number,
): number {
  let sumY = 0;
  for (let i = 0; i < S2; i++) if (mask[i] === AI_CLASS_RV) sumY += Math.floor(i / S);
  const limit = Math.min(S - 1, Math.floor(sumY / area));
  candidates.fill(0);
  let count = 0;
  for (let y = 1; y < limit; y++) {
    for (let i = y * S + 1; i < (y + 1) * S - 1; i++) {
      if (mask[i] !== AI_CLASS_BG || !(gray[i]! > 0 && gray[i]! < 0.125)) continue;
      if (mask[i - 1] === AI_CLASS_RV || mask[i + 1] === AI_CLASS_RV ||
          mask[i - S] === AI_CLASS_RV || mask[i + S] === AI_CLASS_RV) {
        candidates[i] = 1;
        queue[count++] = i;
      }
    }
  }
  if (count > 0.05 * area) return area;
  for (let k = 0; k < count; k++) {
    const i = queue[k]!;
    if (!(candidates[i - 1] || candidates[i + 1] ||
          candidates[i - S - 1] || candidates[i - S] || candidates[i - S + 1] ||
          candidates[i + S - 1] || candidates[i + S] || candidates[i + S + 1])) continue;
    mask[i] = AI_CLASS_RV;
    confidence[i] = Math.min(0.5, 1 - confidence[i]!);
    area++;
  }
  return area;
}

export interface AiSimpson20Profile {
  /** 20 orthogonal disc diameters (cm) ordered strictly from mitral annulus base (0) to apex/roof (19). */
  diametersCm: number[];
  /** Long-axis length (cm). */
  longAxisCm: number;
  /** Single-plane 20-disc Simpson method-of-discs volume (mL). */
  volumeMl: number;
}

/**
 * Compute an ASE/EACVI 20-disc Simpson profile directly from a 128×128 pixel segmentation mask.
 * Disc 0 is anchored at the mitral base and disc 19 at the LV apex (`axisDir = 'up'`) or LA roof (`axisDir = 'down'`),
 * guaranteeing base-to-apex alignment when combining A4C and A2C into true biplane Simpson.
 */
export function computeSimpson20Discs(
  mask: Uint8Array,
  targetClass: number,
  cmPerPxX: number,
  cmPerPxY: number,
  axisDir: 'up' | 'down',
  refAxis?: { ux: number; uy: number },
): AiSimpson20Profile | null {
  let count = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    const py = (y + 0.5) * cmPerPxY;
    for (let x = 0; x < S; x++) {
      if (mask[row + x] !== targetClass) continue;
      count++;
      sumX += (x + 0.5) * cmPerPxX;
      sumY += py;
    }
  }
  if (count < 20) return null;

  const mx = sumX / count;
  const my = sumY / count;
  let cxx = 0;
  let cxy = 0;
  let cyy = 0;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    const cy = (y + 0.5) * cmPerPxY - my;
    for (let x = 0; x < S; x++) {
      if (mask[row + x] !== targetClass) continue;
      const cx = (x + 0.5) * cmPerPxX - mx;
      cxx += cx * cx;
      cxy += cx * cy;
      cyy += cy * cy;
    }
  }
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  let ux = Math.cos(theta);
  let uy = Math.sin(theta);

  // For spherical/wide LA, keep the long axis aligned within 45° of the anatomical mitral-to-LA-roof vector
  if (refAxis) {
    const dot = ux * refAxis.ux + uy * refAxis.uy;
    if (Math.abs(dot) < 0.707) {
      ux = refAxis.ux;
      uy = refAxis.uy;
    }
  }

  // Snap tiny IEEE-754 residuals (e.g., cos(pi/2) = 6.12e-17) so axis-aligned cavities don't split pixel rows
  if (Math.abs(ux) < 1e-9) {
    ux = 0;
    uy = uy < 0 ? -1 : 1;
  } else if (Math.abs(uy) < 1e-9) {
    uy = 0;
    ux = ux < 0 ? -1 : 1;
  }

  // Consistently orient base -> apex (LV: uy < 0) or base -> roof (LA: uy > 0)
  if (axisDir === 'up') {
    if (uy > 1e-4 || (Math.abs(uy) <= 1e-4 && ux < 0)) {
      ux = -ux;
      uy = -uy;
    }
  } else {
    if (uy < -1e-4 || (Math.abs(uy) <= 1e-4 && ux < 0)) {
      ux = -ux;
      uy = -uy;
    }
  }

  const px = -uy;
  const py = ux;
  let minP = Infinity;
  let maxP = -Infinity;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    const cy = (y + 0.5) * cmPerPxY - my;
    for (let x = 0; x < S; x++) {
      if (mask[row + x] !== targetClass) continue;
      const cx = (x + 0.5) * cmPerPxX - mx;
      const proj = cx * ux + cy * uy;
      if (proj < minP) minP = proj;
      if (proj > maxP) maxP = proj;
    }
  }

  const cellLong = Math.hypot(ux * cmPerPxX, uy * cmPerPxY);
  const cellPerp = Math.hypot(px * cmPerPxX, py * cmPerPxY);
  const longAxisCm = maxP - minP + cellLong;
  if (!Number.isFinite(longAxisCm) || longAxisCm < 1.5) return null;

  const perpMin = new Float64Array(SIMPSON_DISCS).fill(Infinity);
  const perpMax = new Float64Array(SIMPSON_DISCS).fill(-Infinity);
  const discHits = new Uint16Array(SIMPSON_DISCS);
  const pOrigin = minP - 0.5 * cellLong;
  const discH = longAxisCm / SIMPSON_DISCS;
  const invDiscH = SIMPSON_DISCS / longAxisCm;
  // Ensure each disc band spans at least ~1.1 pixel widths along the axis so tilted or deep short cavities never pinch
  const halfBand = Math.max(0.5 * discH, 0.55 * cellLong);

  for (let y = 0; y < S; y++) {
    const row = y * S;
    const cy = (y + 0.5) * cmPerPxY - my;
    for (let x = 0; x < S; x++) {
      if (mask[row + x] !== targetClass) continue;
      const cx = (x + 0.5) * cmPerPxX - mx;
      const proj = cx * ux + cy * uy;
      const kMin = Math.max(0, Math.ceil((proj - halfBand - pOrigin) * invDiscH - 0.5));
      const kMax = Math.min(SIMPSON_DISCS - 1, Math.floor((proj + halfBand - pOrigin) * invDiscH - 0.5));
      const s = cx * px + cy * py;
      for (let bin = kMin; bin <= kMax; bin++) {
        if (s < perpMin[bin]!) perpMin[bin] = s;
        if (s > perpMax[bin]!) perpMax[bin] = s;
        discHits[bin] = discHits[bin]! + 1;
      }
    }
  }

  const diametersCm = new Array<number>(SIMPSON_DISCS).fill(0);
  for (let k = 0; k < SIMPSON_DISCS; k++) {
    if (discHits[k]! > 0) {
      diametersCm[k] = perpMax[k]! - perpMin[k]! + cellPerp;
    }
  }
  // Linearly interpolate interior empty bins and ellipsoid-taper any leading/trailing empty bins (deep 22–24 cm short cavities)
  let firstPop = -1;
  let lastPop = -1;
  let prevPop = -1;
  for (let k = 0; k < SIMPSON_DISCS; k++) {
    if (diametersCm[k]! > 0) {
      if (firstPop < 0) firstPop = k;
      lastPop = k;
      if (prevPop >= 0 && k - prevPop > 1) {
        const d0 = diametersCm[prevPop]!;
        const d1 = diametersCm[k]!;
        const gap = k - prevPop;
        for (let m = prevPop + 1; m < k; m++) {
          diametersCm[m] = d0 + ((d1 - d0) * (m - prevPop)) / gap;
        }
      }
      prevPop = k;
    }
  }
  if (firstPop > 0) {
    const dFirst = diametersCm[firstPop]!;
    for (let k = 0; k < firstPop; k++) {
      diametersCm[k] = dFirst * Math.sqrt((k + 0.5) / (firstPop + 0.5));
    }
  }
  if (lastPop >= 0 && lastPop < SIMPSON_DISCS - 1) {
    const dLast = diametersCm[lastPop]!;
    const tailSpan = SIMPSON_DISCS - 0.5 - lastPop;
    for (let k = lastPop + 1; k < SIMPSON_DISCS; k++) {
      diametersCm[k] = dLast * Math.sqrt((SIMPSON_DISCS - 0.5 - k) / tailSpan);
    }
  }

  const volumeMl = simpsonSinglePlaneVolume(diametersCm, longAxisCm);
  if (!Number.isFinite(volumeMl) || volumeMl <= 0) return null;
  return { diametersCm, longAxisCm, volumeMl };
}

export interface AiSegmentationResult {
  /** 128×128 cleaned class map (0=bg, 1=LV, 2=Myo, 3=LA, 4=RV, 5=RA) aligned with the display canvas. */
  mask: Uint8Array;
  /** Physical crop box on the display canvas corresponding to the 128×128 mask. */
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
  /** 20-disc Simpson single-plane LV volume (mL) in apical views, or null in short-axis / undetected. */
  lvVolumeMl: number | null;
  /** 20-disc Simpson LV profile (base -> apex) for automatic biplane A4C+A2C fusion. */
  lvSimpson: AiSimpson20Profile | null;
  /** LA cavity cross-sectional area (cm²), or null if not detected or suppressed by view. */
  laAreaCm2: number | null;
  /** 20-disc Simpson single-plane LA volume (mL) in apical views (null when truncated or unavailable). */
  laVolumeMl: number | null;
  /** 20-disc Simpson LA profile (mitral base -> roof) for automatic biplane LAVI fusion. */
  laSimpson: AiSimpson20Profile | null;
  /** True when pixel-only LA contour hits the deep edge of the ultrasound sector fan (clips LA roof). */
  laTruncated: boolean;
  /** RV cavity cross-sectional area (cm²), or null if not detected or suppressed by view. */
  rvAreaCm2: number | null;
  /** RA cavity cross-sectional area (cm²), or null if not detected or suppressed by view. */
  raAreaCm2: number | null;
  /** Pixel-only Head 3 apical foreshortening estimate in degrees `[0..30]` (apical LV views only; null otherwise). */
  foreshorteningDeg: number | null;
  /** Pixel-only Head 3 acoustic image quality score in `[0..1]`. */
  imageQuality01: number;
  /** Pixel-only Head 3 cardiac systolic phase estimate in `[0..1]` (`0` ≈ ED, `1` ≈ ES). */
  systolicPhase01: number;
  /** Pixel counts after connected-component cleanup. */
  lvPixels: number;
  myoPixels: number;
  laPixels: number;
  rvPixels: number;
  raPixels: number;
  /** Pixel-only MobileEchoUNet v4 PLAX ASE calipers (IVSd, LVEDD, LVPWd, LVOT, Ao Root); non-null strictly on PLAX. */
  plaxKeypoints?: AiPlaxKeypoints | null;
  /** Honest segmentation confidence in [0, 1] (0 on view-only views like PLAX/PSAX-AV/Subcostal). */
  confidence: number;
  /** Inference wall time (ms). */
  inferenceMs: number;
}

const clamp01 = (v: number): number => (v <= 0 ? 0 : v >= 1 ? 1 : v);
const sigmoid = (v: number): number => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, v))));

/**
 * Segment a 128×128 normalized grayscale ultrasound sector `[0..1]` purely from pixels,
 * recognize its echocardiographic view across 14 classes, estimate apical foreshortening & image quality,
 * and derive physically calibrated 20-disc Simpson LV/LA volumes + all-chamber metrics.
 * When `invertLR` is true, canonicalizes horizontally before neural inference and mirrors the mask back.
 */
export function segmentGrayscale128(
  input128: Float32Array,
  crop: SectorCropBox,
  pxPerCm: number,
  invertLR = false,
  sectorCoverage = 1,
  sectorArc?: SectorArcGeometry,
): AiSegmentationResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const net = getNet();
  if (input128.length < S2) {
    throw new RangeError(`MobileEchoUNet v3 expected ${S2} input pixels, got ${input128.length}`);
  }
  const feed = invertLR ? (mirrorFloatGridX(input128, net.mirrorBuf), net.mirrorBuf) : input128;

  // Peak, saturation, active brightness and chamber luminance use unmodified pixels.
  let total = 0, energy = 0, finiteCount = 0;
  let activeCount = 0;
  let activeSum = 0;
  let brightCount = 0;
  let maxVal = 0;
  for (let i = 0; i < S2; i++) {
    const rawV = feed[i]!;
    if (!Number.isFinite(rawV)) continue;
    const v = Math.max(0, Math.min(1, rawV));
    total += v;
    energy += v * v;
    finiteCount++;
    if (v > maxVal) maxVal = v;
    if (v > 0.03) {
      activeCount++;
      activeSum += v;
      if (v > 0.88) brightCount++;
    }
  }

  // The frozen weights and their contrast calibration predate Wave 20. Approximate
  // the earlier near/far noise profile only on the network's 128² input. The
  // radial fit is empirical (8-bit greys, range normalized by crop height).
  // A soft maximum preserves strong echoes. Zero stays zero, and a flat or
  // very low-contrast image must never acquire an artificial radial gradient.
  const modelInput = net.maxProb; // available until the segmentation softmax
  const meanV = finiteCount > 0 ? total / finiteCount : 0;
  const contrast = finiteCount > 0 ? Math.sqrt(Math.max(0, energy / finiteCount - meanV * meanV)) : 0;
  const strength = clamp01((contrast - 0.07) / 0.03);
  // Scale both the profile and its knee with measured frame variance.
  // Bound this correction to keep dim echoes and strong returns distinguishable.
  const profileScale = Math.min(1, Math.max(2 / 3, (contrast / 0.17) ** 2)) / 255;
  const aspect = crop.sw / Math.max(1, crop.sh);
  let sum = 0, sumSq = 0;
  for (let y = 0; y < S; y++) {
    const depth = (y + 0.5) / S;
    for (let x = 0; x < S; x++) {
      const i = y * S + x;
      const rawV = feed[i]!;
      const v = Number.isFinite(rawV) ? Math.max(0, Math.min(1, rawV)) : 0;
      const lateral = ((x + 0.5) / S - 0.5) * aspect;
      const r = Math.sqrt(depth * depth + lateral * lateral);
      const background = strength * profileScale * (48 + 120 * (r - 0.4) ** 2);
      const knee = profileScale * Math.max(4, 25 - 20 * r);
      const residual = background * Math.min(1, v / knee);
      modelInput[i] = Math.min(1, (v ** 8 + residual ** 8) ** (1 / 8));
      sum += modelInput[i]!;
      sumSq += modelInput[i]! ** 2;
    }
  }
  const { segLogits, viewLogits, qualLogits, u2, s2 } = runMobileEchoUnetForward(modelInput);
  const std = Math.sqrt(Math.max(0, sumSq / S2 - (sum / S2) ** 2));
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

  // 2. Head 2 softmax (temperature-calibrated) -> pixel-only 14-class view recognition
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

  // 3. Head 3 clinical QC outputs
  const rawForeshorteningDeg = sigmoid(qualLogits[0]!) * 30;
  const imageQuality01 = clamp01(sigmoid(qualLogits[1]!) * signalQuality);
  const systolicPhase01 = sigmoid(qualLogits[2]!);
  const isApicalLvView =
    viewClass === 'a4c' || viewClass === 'a5c' || viewClass === 'a2c' || viewClass === 'a3c';
  const foreshorteningDeg = isApicalLvView && viewConfidence >= 0.45 ? rawForeshorteningDeg : null;

  const mask = new Uint8Array(S2);
  // Non-segmented views (PLAX, PSAX-AV, Subcostal, Suprasternal, Other) emit zero contours + honest view pill
  // On PLAX, run the lightweight 40K-param v4 keypoint head on frozen u2/s2 features for live pixel-only ASE calipers.
  if (segMode === 'view-only' || viewConfidence < 0.38) {
    const plaxKeypoints =
      viewClass === 'plax' && viewConfidence >= 0.45 && signalQuality >= 0.35
        ? predictPlaxKeypointsFromFeatures(u2, s2, crop, pxPerCm, invertLR)
        : null;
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
      lvSimpson: null,
      laAreaCm2: null,
      laVolumeMl: null,
      laSimpson: null,
      laTruncated: false,
      rvAreaCm2: null,
      raAreaCm2: null,
      foreshorteningDeg: null,
      imageQuality01,
      systolicPhase01,
      lvPixels: 0,
      myoPixels: 0,
      laPixels: 0,
      rvPixels: 0,
      raPixels: 0,
      plaxKeypoints,
      confidence: 0,
      inferenceMs: Math.max(0, t1 - t0),
    };
  }

  // 4. Head 1 argmax + per-pixel softmax sharpness across all 6 classes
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

  // 5. View-dispatched anatomical chamber gating (prevents cross-view false blobs)
  if (segMode === 'apical-lv') {
    clearClass(mask, AI_CLASS_RV);
    clearClass(mask, AI_CLASS_RA);
  } else if (segMode === 'psax') {
    clearClass(mask, AI_CLASS_LA);
    clearClass(mask, AI_CLASS_RA);
  } else if (viewClass === 'a3c') {
    clearClass(mask, AI_CLASS_RA);
    clearClass(mask, AI_CLASS_RV);
  }

  // 6. Connected-component cleanup per chamber (scaled cleanly for 128×128 = 1.78× 96×96 area)
  const MIN_VENT_PX = 30;
  const MIN_ATR_PX = 22;
  const MIN_MYO_PX = 20;
  const lvPixels = keepLargestComponent(mask, AI_CLASS_LV, MIN_VENT_PX, net.visited, net.queue);
  const laPixels = keepLargestComponent(mask, AI_CLASS_LA, MIN_ATR_PX, net.visited, net.queue);
  const rvArea = keepLargestComponent(mask, AI_CLASS_RV, MIN_VENT_PX, net.visited, net.queue);
  const rvPixels = viewClass === 'a4c' && rvArea > 0 && signalQuality >= 0.75
    ? refineRvApex(mask, feed, maxProb, net.queue, net.visited, rvArea) : rvArea;
  const raPixels = keepLargestComponent(mask, AI_CLASS_RA, MIN_ATR_PX, net.visited, net.queue);
  cleanMyocardiumComponents(mask, MIN_MYO_PX, net.visited, net.queue);

  // 7. Physical scale, per-chamber metrics, and pixel-only LA roof truncation check
  const safePxPerCm = Number.isFinite(pxPerCm) && pxPerCm > 1e-3 ? pxPerCm : 1;
  const cmPerPxX = crop.sw / S / safePxPerCm;
  const cmPerPxY = crop.sh / S / safePxPerCm;
  const pxAreaCm2 = cmPerPxX * cmPerPxY;

  let myoPixels = 0;
  let fgProbSum = 0;
  let fgCount = 0;
  let primaryBorderTouch = 0;
  let laDepthTouch = 0;
  let lvSumX = 0;
  let lvSumY = 0;
  let laSumX = 0;
  let laSumY = 0;
  let lvLumaSum = 0;
  let myoLumaSum = 0;
  let rvLumaSum = 0;
  const primaryClass = segMode === 'rv-focused' ? AI_CLASS_RV : AI_CLASS_LV;
  const validSectorArc =
    sectorArc && Number.isFinite(sectorArc.pxPerCm) && sectorArc.pxPerCm > 1e-3 ? sectorArc : null;
  const arcDepthCutoffCm = validSectorArc ? Math.max(2, validSectorArc.depthCm - 0.35) : 0;

  for (let y = 0; y < S; y++) {
    const row = y * S;
    const pyCm = (y + 0.5) * cmPerPxY;
    const dispY = crop.sy + ((y + 0.5) / S) * crop.sh;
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
      } else if (c === AI_CLASS_LA) {
        laSumX += (x + 0.5) * cmPerPxX;
        laSumY += pyCm;
        if (y >= S - 3) {
          laDepthTouch++;
        } else if (validSectorArc) {
          // Canonical x maps back to display x (exact inverse of mirrorFloatGridX under invertLR)
          const dispX = crop.sx + ((invertLR ? S - 0.5 - x : x + 0.5) / S) * crop.sw;
          const rCm =
            Math.hypot(dispX - validSectorArc.apexX, dispY - validSectorArc.apexY) /
            validSectorArc.pxPerCm;
          if (rCm >= arcDepthCutoffCm) laDepthTouch++;
        }
      } else if (c === AI_CLASS_RV) {
        rvLumaSum += feed[i]!;
      }
    }
  }

  const lvAreaCm2: number | null = lvPixels >= MIN_VENT_PX ? lvPixels * pxAreaCm2 : null;
  let lvLengthCm: number | null = null;
  let lvVolumeMl: number | null = null;
  let lvSimpson: AiSimpson20Profile | null = null;

  // 20-disc Simpson LV volume applies strictly to apical long-axis views (not PSAX)
  if (segMode !== 'psax' && lvPixels >= MIN_VENT_PX && lvAreaCm2 !== null && lvAreaCm2 >= 2.5) {
    const prof = computeSimpson20Discs(mask, AI_CLASS_LV, cmPerPxX, cmPerPxY, 'up');
    if (prof && prof.longAxisCm >= 2.0) {
      lvSimpson = prof;
      lvLengthCm = prof.longAxisCm;
      lvVolumeMl = prof.volumeMl;
    }
  }

  const laAreaCm2 = laPixels >= MIN_ATR_PX ? laPixels * pxAreaCm2 : null;
  const laTruncated = isApicalLvView && laPixels >= MIN_ATR_PX && laDepthTouch >= 3;
  let laVolumeMl: number | null = null;
  let laSimpson: AiSimpson20Profile | null = null;

  // 20-disc Simpson LA volume on apical views when the LA roof is cleanly inside the sector
  if (
    isApicalLvView &&
    laPixels >= MIN_ATR_PX &&
    laAreaCm2 !== null &&
    laAreaCm2 >= 2.0 &&
    !laTruncated
  ) {
    let refAxis: { ux: number; uy: number } = { ux: 0, uy: 1 };
    if (lvPixels >= MIN_VENT_PX) {
      const dx = laSumX / laPixels - lvSumX / lvPixels;
      const dy = laSumY / laPixels - lvSumY / lvPixels;
      const d = Math.hypot(dx, dy);
      if (d > 0.5) refAxis = { ux: dx / d, uy: dy / d };
    }
    const laProf = computeSimpson20Discs(mask, AI_CLASS_LA, cmPerPxX, cmPerPxY, 'down', refAxis);
    if (laProf && laProf.longAxisCm >= 1.8) {
      laSimpson = laProf;
      laVolumeMl = laProf.volumeMl;
    }
  }

  const rvAreaCm2 = rvPixels >= MIN_VENT_PX ? rvPixels * pxAreaCm2 : null;
  const raAreaCm2 = raPixels >= MIN_ATR_PX ? raPixels * pxAreaCm2 : null;

  // 8. Honest segmentation confidence combining neural view certainty, softmax sharpness, contrast, and primary chamber sanity
  let confidence = 0;
  const primaryPixels = primaryClass === AI_CLASS_RV ? rvPixels : lvPixels;
  if (fgCount > 0 && primaryPixels >= MIN_VENT_PX) {
    const meanProb = fgProbSum / fgCount;
    const probScore = clamp01((meanProb - 0.52) / 0.4) * 0.98;
    const edgeFrac = primaryBorderTouch / primaryPixels;
    const edgeScore = edgeFrac > 0.16 ? clamp01(1 - (edgeFrac - 0.16) / 0.25) : 1;
    const viewScore = clamp01((viewConfidence - 0.35) / 0.45);
    let structureScore = 1;
    let contrastScore = signalQuality;
    if (primaryClass === AI_CLASS_LV) {
      const myoRatio = myoPixels / Math.max(1, lvPixels);
      // Thin-walled dilated HFrEF (EDV ~270 mL) has myo/LV ≈ 0.26–0.30 in apical views; PSAX remains >= 0.40
      const minMyoRatio = segMode === 'psax' ? 0.40 : 0.26;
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

  // 9. Mirror mask back to display orientation when L/R inversion is active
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
    lvSimpson,
    laAreaCm2,
    laVolumeMl,
    laSimpson,
    laTruncated,
    rvAreaCm2,
    raAreaCm2,
    foreshorteningDeg,
    imageQuality01,
    systolicPhase01,
    lvPixels,
    myoPixels,
    laPixels,
    rvPixels,
    raPixels,
    plaxKeypoints: null,
    confidence,
    inferenceMs: Math.max(0, t1 - t0),
  };
}

/** Backwards-compatible alias for `segmentGrayscale128` (now running at 128×128 native resolution). */
export const segmentGrayscale96 = segmentGrayscale128;

export interface AiBeatSampleMeta {
  lvSimpson?: AiSimpson20Profile | null;
  laVolumeMl?: number | null;
  laSimpson?: AiSimpson20Profile | null;
  laTruncated?: boolean;
  raAreaCm2?: number | null;
}

export interface AiBeatSummary {
  edvMl: number;
  esvMl: number;
  efPct: number;
  sampleCount: number;
  /** End-diastolic 20-disc LV profile (for automatic A4C+A2C biplane Simpson). */
  edLvSimpson: AiSimpson20Profile | null;
  /** End-systolic 20-disc LV profile (for automatic A4C+A2C biplane Simpson). */
  esLvSimpson: AiSimpson20Profile | null;
  /** End-systolic (peak) LA volume (mL) over the beat, or null if truncated/absent. */
  esLaVolMl: number | null;
  /** End-systolic (peak) 20-disc LA profile (for automatic biplane LAVI). */
  esLaSimpson: AiSimpson20Profile | null;
  /** End-systolic (peak) RA area (cm²) over the beat, or null if absent. */
  esRaAreaCm2: number | null;
  /** True if the majority of LA observations during the beat were depth-truncated. */
  laTruncated: boolean;
}

interface BeatSample {
  timeS: number;
  volMl: number;
  lvSimpson: AiSimpson20Profile | null;
  laVolMl: number | null;
  laSimpson: AiSimpson20Profile | null;
  laTruncated: boolean;
  raAreaCm2: number | null;
}

/**
 * Rolling ~2.4 s beat-level EDV / ESV / LVEF + ES LA volume & RA area estimator fed strictly
 * from pixel-only MobileEchoUNet v3 20-disc Simpson outputs; resets cleanly on context transitions.
 */
export class AiBeatTracker {
  private contextKey = '';
  private samples: BeatSample[] = [];

  reset(): void {
    this.contextKey = '';
    this.samples = [];
  }

  push(
    contextKey: string,
    timeS: number,
    volMl: number | null,
    confidence: number,
    meta?: AiBeatSampleMeta,
  ): AiBeatSummary | null {
    if (contextKey !== this.contextKey) {
      this.contextKey = contextKey;
      this.samples = [];
    }
    if (!Number.isFinite(timeS)) return this.summary(contextKey);
    // Keep strictly monotonic timestamps and evict stale (> 2.4 s) samples BEFORE confidence check
    const last = this.samples.length > 0 ? this.samples[this.samples.length - 1]! : null;
    if (last && timeS < last.timeS) {
      this.samples = [];
    } else {
      const cutoff = timeS - 2.4;
      while (this.samples.length > 0 && this.samples[0]!.timeS < cutoff) this.samples.shift();
    }
    if (volMl === null || !Number.isFinite(volMl) || confidence < 0.55) {
      return this.summary(contextKey);
    }
    this.samples.push({
      timeS,
      volMl,
      lvSimpson: meta?.lvSimpson ?? null,
      laVolMl: meta?.laVolumeMl ?? null,
      laSimpson: meta?.laSimpson ?? null,
      laTruncated: Boolean(meta?.laTruncated),
      raAreaCm2: meta?.raAreaCm2 ?? null,
    });
    if (this.samples.length > 42) this.samples.splice(0, this.samples.length - 42);
    return this.summary(contextKey);
  }

  summary(contextKey?: string): AiBeatSummary | null {
    if (contextKey !== undefined && contextKey !== this.contextKey) return null;
    const n = this.samples.length;
    if (n < 6) return null;
    const spanS = this.samples[n - 1]!.timeS - this.samples[0]!.timeS;
    if (spanS < 0.55) return null;
    const byLv = [...this.samples].sort((a, b) => a.volMl - b.volMl);
    const esSample = byLv[Math.floor((n - 1) * 0.1)]!;
    const edSample = byLv[Math.floor((n - 1) * 0.9)]!;
    const esvMl = esSample.volMl;
    const edvMl = edSample.volMl;
    if (!Number.isFinite(edvMl) || !Number.isFinite(esvMl) || esvMl <= 0 || !(edvMl > 15) || edvMl <= esvMl + 2) {
      return null;
    }
    const efPct = Math.max(5, Math.min(85, ((edvMl - esvMl) / edvMl) * 100));

    // Atrial volumes & areas peak at ventricular end-systole (90th percentile over the beat)
    let truncCount = 0;
    const laSamples: BeatSample[] = [];
    const raVals: number[] = [];
    for (const s of this.samples) {
      if (s.laTruncated) truncCount++;
      if (s.laVolMl !== null && Number.isFinite(s.laVolMl) && !s.laTruncated) {
        laSamples.push(s);
      }
      if (s.raAreaCm2 !== null && Number.isFinite(s.raAreaCm2)) {
        raVals.push(s.raAreaCm2);
      }
    }
    const laTruncated = truncCount * 2 >= n;
    let esLaVolMl: number | null = null;
    let esLaSimpson: AiSimpson20Profile | null = null;
    if (!laTruncated && laSamples.length >= 4) {
      laSamples.sort((a, b) => a.laVolMl! - b.laVolMl!);
      const peakLa = laSamples[Math.floor((laSamples.length - 1) * 0.9)]!;
      esLaVolMl = peakLa.laVolMl;
      esLaSimpson = peakLa.laSimpson;
    }
    let esRaAreaCm2: number | null = null;
    if (raVals.length >= 4) {
      raVals.sort((a, b) => a - b);
      esRaAreaCm2 = raVals[Math.floor((raVals.length - 1) * 0.9)]!;
    }

    return {
      edvMl,
      esvMl,
      efPct,
      sampleCount: n,
      edLvSimpson: edSample.lvSimpson,
      esLvSimpson: esSample.lvSimpson,
      esLaVolMl,
      esLaSimpson,
      esRaAreaCm2,
      laTruncated,
    };
  }
}

export interface AiBiplanePlaneRecord {
  timeS: number;
  edLv: AiSimpson20Profile;
  esLv: AiSimpson20Profile;
  esLa: AiSimpson20Profile | null;
}

export interface AiBiplaneSummary {
  edvMl: number;
  esvMl: number;
  efPct: number;
  laVolMl: number | null;
  laviMlM2: number | null;
}

/**
 * Automatic A4C ↔ A2C session cache (90 s TTL, keyed strictly by caseId|sessionEpoch) that upgrades
 * single-plane pixel-only 20-disc Simpson into true ASE/EACVI biplane LVEF (`FEbi`) and biplane LAVI (`LAVIbi`)
 * automatically once the operator scans both A4C and A2C without severe foreshortening.
 */
export class AiBiplaneCache {
  private studyKey = '';
  private a4c: AiBiplanePlaneRecord | null = null;
  private a2c: AiBiplanePlaneRecord | null = null;
  private readonly ttlS = 90;

  reset(): void {
    this.studyKey = '';
    this.a4c = null;
    this.a2c = null;
  }

  record(
    studyKey: string,
    viewClass: AiViewClass,
    timeS: number,
    beat: AiBeatSummary | null,
    confidence: number,
    foreshorteningDeg: number | null,
  ): void {
    if (studyKey !== this.studyKey) {
      this.studyKey = studyKey;
      this.a4c = null;
      this.a2c = null;
    }
    if (!Number.isFinite(timeS)) return;
    if (this.a4c && (timeS < this.a4c.timeS - 8.0 || timeS - this.a4c.timeS > this.ttlS)) this.a4c = null;
    if (this.a2c && (timeS < this.a2c.timeS - 8.0 || timeS - this.a2c.timeS > this.ttlS)) this.a2c = null;

    if (viewClass !== 'a4c' && viewClass !== 'a2c') return;
    if (!beat || !beat.edLvSimpson || !beat.esLvSimpson) return;
    if (confidence < 0.65) return;
    if (foreshorteningDeg !== null && foreshorteningDeg >= 12) return;

    const rec: AiBiplanePlaneRecord = {
      timeS,
      edLv: beat.edLvSimpson,
      esLv: beat.esLvSimpson,
      esLa: beat.laTruncated ? null : beat.esLaSimpson,
    };
    if (viewClass === 'a4c') this.a4c = rec;
    else this.a2c = rec;
  }

  get(studyKey: string, timeS: number, bsaM2: number | null): AiBiplaneSummary | null {
    if (studyKey !== this.studyKey || !this.a4c || !this.a2c) return null;
    if (!Number.isFinite(timeS)) return null;
    if (
      timeS < this.a4c.timeS - 8.0 ||
      timeS < this.a2c.timeS - 8.0 ||
      timeS - this.a4c.timeS > this.ttlS ||
      timeS - this.a2c.timeS > this.ttlS
    ) {
      return null;
    }
    const edvMl = simpsonBiplaneVolume(
      this.a4c.edLv.diametersCm,
      this.a2c.edLv.diametersCm,
      Math.max(this.a4c.edLv.longAxisCm, this.a2c.edLv.longAxisCm),
    );
    const esvMl = simpsonBiplaneVolume(
      this.a4c.esLv.diametersCm,
      this.a2c.esLv.diametersCm,
      Math.max(this.a4c.esLv.longAxisCm, this.a2c.esLv.longAxisCm),
    );
    if (!Number.isFinite(edvMl) || !Number.isFinite(esvMl) || esvMl <= 0 || !(edvMl > 15) || edvMl <= esvMl + 2) {
      return null;
    }
    const efPct = Math.max(5, Math.min(85, ((edvMl - esvMl) / edvMl) * 100));

    let laVolMl: number | null = null;
    if (this.a4c.esLa && this.a2c.esLa) {
      const v = simpsonBiplaneVolume(
        this.a4c.esLa.diametersCm,
        this.a2c.esLa.diametersCm,
        Math.max(this.a4c.esLa.longAxisCm, this.a2c.esLa.longAxisCm),
      );
      if (Number.isFinite(v) && v > 5) laVolMl = v;
    }
    const validBsa = bsaM2 !== null && Number.isFinite(bsaM2) && bsaM2 > 0.5 && bsaM2 < 3.5;
    const laviMlM2 = laVolMl !== null && validBsa ? laVolMl / bsaM2! : null;
    return { edvMl, esvMl, efPct, laVolMl, laviMlM2 };
  }
}

export interface AiFacSummary {
  edaCm2: number;
  esaCm2: number;
  facPct: number;
  sampleCount: number;
  /** End-systolic (peak) RA area (cm²) over the beat in RV-focused views. */
  esRaAreaCm2: number | null;
}

interface AreaSample {
  timeS: number;
  areaCm2: number;
  raAreaCm2: number | null;
}

/**
 * Rolling ~2.4 s beat-level Fractional Area Change (FAC %) estimator for pixel-only
 * RV-focused (RV FAC % + peak ES RA area) and PSAX short-axis (LV FAC %) views.
 */
export class AiFacTracker {
  private contextKey = '';
  private samples: AreaSample[] = [];

  reset(): void {
    this.contextKey = '';
    this.samples = [];
  }

  push(
    contextKey: string,
    timeS: number,
    areaCm2: number | null,
    confidence: number,
    raAreaCm2: number | null = null,
  ): AiFacSummary | null {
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
    }
    if (areaCm2 === null || !Number.isFinite(areaCm2) || confidence < 0.55) {
      return this.summary(contextKey);
    }
    this.samples.push({ timeS, areaCm2, raAreaCm2 });
    if (this.samples.length > 42) this.samples.splice(0, this.samples.length - 42);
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
    if (!Number.isFinite(edaCm2) || !Number.isFinite(esaCm2) || esaCm2 <= 0 || !(edaCm2 > 3) || edaCm2 <= esaCm2 + 0.4) {
      return null;
    }
    const facPct = Math.max(5, Math.min(82, ((edaCm2 - esaCm2) / edaCm2) * 100));

    const raVals = this.samples
      .map((s) => s.raAreaCm2)
      .filter((v): v is number => v !== null && Number.isFinite(v))
      .sort((a, b) => a - b);
    const esRaAreaCm2 = raVals.length >= 4 ? raVals[Math.floor((raVals.length - 1) * 0.9)]! : null;

    return { edaCm2, esaCm2, facPct, sampleCount: n, esRaAreaCm2 };
  }
}

export interface AiPoint {
  x: number;
  y: number;
}

export interface AiSmoothContours {
  lvEndo: AiPoint[];
  lvEpi: AiPoint[];
  laEndo: AiPoint[];
  rvEndo: AiPoint[];
  raEndo: AiPoint[];
}

/**
 * Extract the dominant closed boundary loop of a binary region on the 128×128 mask using oriented
 * pixel-grid edges (with deterministic rightmost-turn saddle resolution), map into display coordinates,
 * and apply 3-pass closed Laplacian smoothing so contours render as smooth clinical splines.
 */
export function extractSmoothContour(
  mask: Uint8Array,
  inside: (cls: number) => boolean,
  crop: SectorCropBox,
): AiPoint[] {
  const stride = S + 1;
  const edges = new Map<number, number[]>();
  const addEdge = (a: number, b: number) => {
    const list = edges.get(a);
    if (list) list.push(b);
    else edges.set(a, [b]);
  };
  const at = (x: number, y: number): boolean =>
    x >= 0 && x < S && y >= 0 && y < S && inside(mask[y * S + x]!);

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      if (!at(x, y)) continue;
      if (!at(x, y - 1)) addEdge(y * stride + x, y * stride + (x + 1));
      if (!at(x + 1, y)) addEdge(y * stride + (x + 1), (y + 1) * stride + (x + 1));
      if (!at(x, y + 1)) addEdge((y + 1) * stride + (x + 1), (y + 1) * stride + x);
      if (!at(x - 1, y)) addEdge((y + 1) * stride + x, y * stride + x);
    }
  }

  /** At a 2-edge saddle vertex, pick the sharpest right turn (keeping inside on the right) to prevent figure-8 merges. */
  const pickNext = (prevKey: number, currKey: number, outs: number[]): number => {
    if (outs.length === 1) return outs.pop()!;
    const py = Math.floor(prevKey / stride),
      px = prevKey - py * stride;
    const cy = Math.floor(currKey / stride),
      cx = currKey - cy * stride;
    const idx0 = cx - px,
      idy0 = cy - py;
    const rx = -idy0,
      ry = idx0;
    for (let i = 0; i < outs.length; i++) {
      const nk = outs[i]!;
      const ny = Math.floor(nk / stride),
        nx = nk - ny * stride;
      if (nx - cx === rx && ny - cy === ry) {
        outs.splice(i, 1);
        return nk;
      }
    }
    return outs.pop()!;
  };

  let bestLoop: number[] = [];
  for (const [startKey, outs] of edges) {
    while (outs.length > 0) {
      const loop: number[] = [startKey];
      let prev = startKey;
      let curr = outs.pop()!;
      let guard = 0;
      while (curr !== startKey && guard++ < S * S * 4) {
        loop.push(curr);
        const nextList = edges.get(curr);
        if (!nextList || nextList.length === 0) break;
        const nxt = pickNext(prev, curr, nextList);
        prev = curr;
        curr = nxt;
      }
      if (curr === startKey && loop.length > bestLoop.length) {
        bestLoop = loop;
      }
    }
  }

  if (bestLoop.length < 6) return [];

  const sx = crop.sw / S;
  const sy = crop.sh / S;
  let pts: AiPoint[] = bestLoop.map((k) => {
    const gy = Math.floor(k / stride);
    const gx = k - gy * stride;
    return { x: crop.sx + gx * sx, y: crop.sy + gy * sy };
  });

  for (let pass = 0; pass < 3; pass++) {
    const n = pts.length;
    const next: AiPoint[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const prev = pts[(i - 1 + n) % n]!;
      const cur = pts[i]!;
      const nxt = pts[(i + 1) % n]!;
      next[i] = {
        x: 0.25 * prev.x + 0.5 * cur.x + 0.25 * nxt.x,
        y: 0.25 * prev.y + 0.5 * cur.y + 0.25 * nxt.y,
      };
    }
    pts = next;
  }
  return pts;
}

/** Extract smoothed LV, epicardial, LA, RV, and RA vector contours from a 128×128 mask. */
export function extractAiContours(mask: Uint8Array, crop: SectorCropBox): AiSmoothContours {
  return {
    lvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LV, crop),
    lvEpi: extractSmoothContour(mask, (c) => c === AI_CLASS_LV || c === AI_CLASS_MYO, crop),
    laEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LA, crop),
    rvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_RV, crop),
    raEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_RA, crop),
  };
}
