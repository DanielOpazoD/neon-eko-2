import {
  REFINER_CHANNELS,
  REFINER_MAX_DELTA,
  REFINER_TEX_H,
  REFINER_TEX_W,
  REFINER_WEIGHTS_TEXELS,
} from './neuralRefinerWeights';

/** Supported real-scanner FiLM tone/texture profiles for EchoRealNet-GL v10. */
export const NEURAL_SCANNER_STYLES = ['vivid', 'epiq', 'pocus'] as const;
export type NeuralScannerStyle = (typeof NEURAL_SCANNER_STYLES)[number];

export function isNeuralScannerStyle(v: unknown): v is NeuralScannerStyle {
  return v === 'vivid' || v === 'epiq' || v === 'pocus';
}

export function neuralStyleIndex(style: NeuralScannerStyle | undefined): 0 | 1 | 2 {
  return style === 'epiq' ? 1 : style === 'pocus' ? 2 : 0;
}

/**
 * Polar-domain 2-level multiscale EchoRealNet-GL v10 sim-to-real micro-refiner:
 * CPU exact mirror + WebGL2 fragment shaders (1:1 FP32 parity within <1e-5).
 *
 * Strictly physics-only polar inputs (zero ground-truth anatomy/segment masks):
 *   ch0 = post-SRI log intensity `y` in [0, 1]
 *   ch1 = normalized depth `si / (S - 1)` in [0, 1]
 *   ch2 = normalized off-axis angle `|2 * li / (L - 1) - 1|` in [0, 1]
 *   ch3 = local 3×3 structural contrast `clamp((max3x3 - min3x3) * 3, 0, 1)`
 *   ch4 = temporal frame-to-frame delta `hasPrev ? clamp(y - y_prev, -0.5, 0.5) : 0`
 *
 * Architecture (8ch MRT, ~3.1K FP32 params packed in 19×56 RGBA32F):
 *   enc1 (5→8, 3×3 d=1) + FiLM(0) → enc2 (8→8, 3×3 d=2) + FiLM(1) → skip
 *   → exact 2×2 avg-pool → bot1 (8→8, 3×3 d=2) + FiLM(2) → bot2 (8→8, 3×3 d=4) + FiLM(3)
 *   → exact 4-tap bilinear up + concat skip → fuse (16→8, 1×1) + FiLM(4)
 *   → dec2 (8→8, 3×3 d=1) + FiLM(5) → head (8→1, 1×1) + per-style scale/bias + softsign residual.
 */

export const REFINER_LEAKY_SLOPE = 0.1;
export const REFINER_WEIGHT_TEX_W = REFINER_TEX_W; // 19
export const REFINER_WEIGHT_TEX_H = REFINER_TEX_H; // 56

const ROW_ENC1 = 0;
const ROW_ENC2 = 8;
const ROW_BOT1 = 16;
const ROW_BOT2 = 24;
const ROW_FUSE = 32;
const ROW_DEC2 = 40;
const ROW_HEAD = 48;
const ROW_FILM = 49; // 49..54 for layers 0..5
const ROW_HEAD_FILM = 55;

export function getRefinerWeightsTexels(): Float32Array {
  return REFINER_WEIGHTS_TEXELS;
}

let scratchSrcCopy = new Float32Array(0);
let scratchFeat = new Float32Array(0);
let scratchHA = new Float32Array(0);
let scratchHB = new Float32Array(0);
let scratchSkip = new Float32Array(0);
let scratchCA = new Float32Array(0);
let scratchCB = new Float32Array(0);
const tapIdx = new Int32Array(9);
const filmG = new Float32Array(8);
const filmB = new Float32Array(8);
const upVec = new Float32Array(8);

function ensureBuf(buf: Float32Array<ArrayBuffer>, len: number): Float32Array<ArrayBuffer> {
  return buf.length >= len ? buf : new Float32Array(len);
}

function loadFilm(W: Float32Array, WT: number, layerIdx: number, styleIdx: number): void {
  const base = ((ROW_FILM + layerIdx) * WT + styleIdx * 4) * 4;
  for (let c = 0; c < 4; c++) {
    filmG[c] = W[base + c]!;
    filmG[4 + c] = W[base + 4 + c]!;
    filmB[c] = W[base + 8 + c]!;
    filmB[4 + c] = W[base + 12 + c]!;
  }
}

function runConv8Film(
  W: Float32Array,
  WT: number,
  src: Float32Array,
  dst: Float32Array,
  lines: number,
  samples: number,
  rowOffset: number,
  dil: number,
  filmLayer: number,
  styleIdx: number,
): void {
  loadFilm(W, WT, filmLayer, styleIdx);
  const maxL = lines - 1;
  const maxS = samples - 1;
  for (let li = 0; li < lines; li++) {
    const lM = li - dil < 0 ? 0 : li - dil;
    const lP = li + dil > maxL ? maxL : li + dil;
    for (let si = 0; si < samples; si++) {
      const sM = si - dil < 0 ? 0 : si - dil;
      const sP = si + dil > maxS ? maxS : si + dil;
      const outBase = (li * samples + si) * 8;
      tapIdx[0] = (lM * samples + sM) * 8;
      tapIdx[1] = (lM * samples + si) * 8;
      tapIdx[2] = (lM * samples + sP) * 8;
      tapIdx[3] = (li * samples + sM) * 8;
      tapIdx[4] = outBase;
      tapIdx[5] = (li * samples + sP) * 8;
      tapIdx[6] = (lP * samples + sM) * 8;
      tapIdx[7] = (lP * samples + si) * 8;
      tapIdx[8] = (lP * samples + sP) * 8;
      for (let o = 0; o < 8; o++) {
        const wRow = (rowOffset + o) * WT * 4;
        let acc = W[wRow + 18 * 4]!;
        for (let tap = 0; tap < 9; tap++) {
          const hi = tapIdx[tap]!;
          const wi0 = wRow + tap * 4;
          const wi1 = wRow + (9 + tap) * 4;
          acc +=
            src[hi]! * W[wi0]! +
            src[hi + 1]! * W[wi0 + 1]! +
            src[hi + 2]! * W[wi0 + 2]! +
            src[hi + 3]! * W[wi0 + 3]! +
            src[hi + 4]! * W[wi1]! +
            src[hi + 5]! * W[wi1 + 1]! +
            src[hi + 6]! * W[wi1 + 2]! +
            src[hi + 7]! * W[wi1 + 3]!;
        }
        const mod = acc * filmG[o]! + filmB[o]!;
        dst[outBase + o] = mod >= 0 ? mod : mod * REFINER_LEAKY_SLOPE;
      }
    }
  }
}

/**
 * Apply EchoRealNet-GL v10 in-place or out-of-place on a polar `(lines × samples)` normalized `[0, 1]` buffer.
 * Exact 1:1 CPU mirror of the WebGL2 multi-pass pipeline (`< 1e-5` FP32 parity).
 */
export function applyNeuralRefinerPolar(
  src: Float32Array,
  dst: Float32Array,
  lines: number,
  samples: number,
  strength: number,
  prevSrc?: Float32Array | null,
  style: NeuralScannerStyle = 'vivid',
): void {
  if (lines <= 0 || samples <= 0) return;
  const n = lines * samples;
  const sClamped = Number.isFinite(strength) ? Math.max(0, Math.min(1, strength)) : 0;
  if (sClamped <= 0 || lines < 3 || samples < 3) {
    if (dst !== src) dst.set(src.subarray(0, n));
    return;
  }

  // Handle in-place (src === dst) identically to out-of-place
  let inSrc = src;
  if (src === dst) {
    scratchSrcCopy = ensureBuf(scratchSrcCopy, n);
    scratchSrcCopy.set(src.subarray(0, n));
    inSrc = scratchSrcCopy;
  }

  const W = REFINER_WEIGHTS_TEXELS;
  const WT = REFINER_WEIGHT_TEX_W;
  const styleIdx = neuralStyleIndex(style);
  const hasPrev = prevSrc !== null && prevSrc !== undefined && prevSrc.length >= n;

  const Lc = (lines + 1) >> 1;
  const Sc = (samples + 1) >> 1;
  const nc = Lc * Sc;

  scratchFeat = ensureBuf(scratchFeat, n * 5);
  scratchHA = ensureBuf(scratchHA, n * REFINER_CHANNELS);
  scratchHB = ensureBuf(scratchHB, n * REFINER_CHANNELS);
  scratchSkip = ensureBuf(scratchSkip, n * REFINER_CHANNELS);
  scratchCA = ensureBuf(scratchCA, nc * REFINER_CHANNELS);
  scratchCB = ensureBuf(scratchCB, nc * REFINER_CHANNELS);

  const feat = scratchFeat;
  const hA = scratchHA;
  const hB = scratchHB;
  const hSkip = scratchSkip;
  const hCA = scratchCA;
  const hCB = scratchCB;

  const maxL = lines - 1;
  const maxS = samples - 1;
  const invMaxL = 1 / Math.max(1, maxL);
  const invMaxS = 1 / Math.max(1, maxS);

  // Step 1: derive 5 physics-only polar channels [y, depth, angle, loc, dt]
  for (let li = 0; li < lines; li++) {
    const lM = li > 0 ? li - 1 : 0;
    const lP = li < maxL ? li + 1 : maxL;
    const ang = Math.abs(-1 + 2 * li * invMaxL);
    const rowM = lM * samples;
    const rowC = li * samples;
    const rowP = lP * samples;
    for (let si = 0; si < samples; si++) {
      const sM = si > 0 ? si - 1 : 0;
      const sP = si < maxS ? si + 1 : maxS;
      const idx = rowC + si;
      const yv = inSrc[idx]!;
      let mn = yv;
      let mx = yv;
      const v0 = inSrc[rowM + sM]!,
        v1 = inSrc[rowM + si]!,
        v2 = inSrc[rowM + sP]!;
      const v3 = inSrc[rowC + sM]!,
        v5 = inSrc[rowC + sP]!;
      const v6 = inSrc[rowP + sM]!,
        v7 = inSrc[rowP + si]!,
        v8 = inSrc[rowP + sP]!;
      if (v0 < mn) mn = v0;
      if (v0 > mx) mx = v0;
      if (v1 < mn) mn = v1;
      if (v1 > mx) mx = v1;
      if (v2 < mn) mn = v2;
      if (v2 > mx) mx = v2;
      if (v3 < mn) mn = v3;
      if (v3 > mx) mx = v3;
      if (v5 < mn) mn = v5;
      if (v5 > mx) mx = v5;
      if (v6 < mn) mn = v6;
      if (v6 > mx) mx = v6;
      if (v7 < mn) mn = v7;
      if (v7 > mx) mx = v7;
      if (v8 < mn) mn = v8;
      if (v8 > mx) mx = v8;
      const locRaw = (mx - mn) * 3;
      const loc = locRaw <= 0 ? 0 : locRaw >= 1 ? 1 : locRaw;
      let dt = 0;
      if (hasPrev) {
        const rawDt = yv - prevSrc![idx]!;
        dt = rawDt < -0.5 ? -0.5 : rawDt > 0.5 ? 0.5 : rawDt;
      }
      const fBase = idx * 5;
      feat[fBase] = yv;
      feat[fBase + 1] = si * invMaxS;
      feat[fBase + 2] = ang;
      feat[fBase + 3] = loc;
      feat[fBase + 4] = dt;
    }
  }

  // Step 2: enc1 (5 -> 8, 3x3 d=1, replicate pad) + FiLM(0) -> hA
  loadFilm(W, WT, 0, styleIdx);
  for (let li = 0; li < lines; li++) {
    const lM = li > 0 ? li - 1 : 0;
    const lP = li < maxL ? li + 1 : maxL;
    for (let si = 0; si < samples; si++) {
      const sM = si > 0 ? si - 1 : 0;
      const sP = si < maxS ? si + 1 : maxS;
      const outBase = (li * samples + si) * 8;
      tapIdx[0] = (lM * samples + sM) * 5;
      tapIdx[1] = (lM * samples + si) * 5;
      tapIdx[2] = (lM * samples + sP) * 5;
      tapIdx[3] = (li * samples + sM) * 5;
      tapIdx[4] = (li * samples + si) * 5;
      tapIdx[5] = (li * samples + sP) * 5;
      tapIdx[6] = (lP * samples + sM) * 5;
      tapIdx[7] = (lP * samples + si) * 5;
      tapIdx[8] = (lP * samples + sP) * 5;
      for (let o = 0; o < 8; o++) {
        const wRow = (ROW_ENC1 + o) * WT * 4;
        let acc = W[wRow + 11 * 4 + 1]!; // bias
        for (let tap = 0; tap < 9; tap++) {
          const fi = tapIdx[tap]!;
          const wi = wRow + tap * 4;
          acc +=
            feat[fi]! * W[wi]! +
            feat[fi + 1]! * W[wi + 1]! +
            feat[fi + 2]! * W[wi + 2]! +
            feat[fi + 3]! * W[wi + 3]!;
        }
        // ch4 weights packed in texels 9 (taps 0..3), 10 (taps 4..7), 11.r (tap 8)
        const w4a = wRow + 9 * 4;
        const w4b = wRow + 10 * 4;
        const w4c = wRow + 11 * 4;
        acc +=
          feat[tapIdx[0]! + 4]! * W[w4a]! +
          feat[tapIdx[1]! + 4]! * W[w4a + 1]! +
          feat[tapIdx[2]! + 4]! * W[w4a + 2]! +
          feat[tapIdx[3]! + 4]! * W[w4a + 3]! +
          feat[tapIdx[4]! + 4]! * W[w4b]! +
          feat[tapIdx[5]! + 4]! * W[w4b + 1]! +
          feat[tapIdx[6]! + 4]! * W[w4b + 2]! +
          feat[tapIdx[7]! + 4]! * W[w4b + 3]! +
          feat[tapIdx[8]! + 4]! * W[w4c]!;
        const mod = acc * filmG[o]! + filmB[o]!;
        hA[outBase + o] = mod >= 0 ? mod : mod * REFINER_LEAKY_SLOPE;
      }
    }
  }

  // Step 3: enc2 (8 -> 8, d=2) + FiLM(1) -> hSkip
  runConv8Film(W, WT, hA, hSkip, lines, samples, ROW_ENC2, 2, 1, styleIdx);

  // Step 4: exact 2x2 avg-pool hSkip (L x S) -> hCA (Lc x Sc)
  for (let cli = 0; cli < Lc; cli++) {
    const l0 = cli * 2;
    const l1 = l0 + 1 < lines ? l0 + 1 : maxL;
    for (let csi = 0; csi < Sc; csi++) {
      const s0 = csi * 2;
      const s1 = s0 + 1 < samples ? s0 + 1 : maxS;
      const i00 = (l0 * samples + s0) * 8;
      const i01 = (l0 * samples + s1) * 8;
      const i10 = (l1 * samples + s0) * 8;
      const i11 = (l1 * samples + s1) * 8;
      const oBase = (cli * Sc + csi) * 8;
      for (let c = 0; c < 8; c++) {
        hCA[oBase + c] = 0.25 * (hSkip[i00 + c]! + hSkip[i01 + c]! + hSkip[i10 + c]! + hSkip[i11 + c]!);
      }
    }
  }

  // Step 5: coarse bottleneck bot1 (d=2) + FiLM(2) -> hCB; bot2 (d=4) + FiLM(3) -> hCA
  runConv8Film(W, WT, hCA, hCB, Lc, Sc, ROW_BOT1, 2, 2, styleIdx);
  runConv8Film(W, WT, hCB, hCA, Lc, Sc, ROW_BOT2, 4, 3, styleIdx);

  // Step 6: exact 4-tap bilinear upsample hCA + 1x1 fuse (16 -> 8) with hSkip + FiLM(4) -> hA
  loadFilm(W, WT, 4, styleIdx);
  const maxLc = Lc - 1;
  const maxSc = Sc - 1;
  for (let li = 0; li < lines; li++) {
    const flRaw = ((li + 0.5) * Lc) / lines - 0.5;
    const fl = flRaw < 0 ? 0 : flRaw > maxLc ? maxLc : flRaw;
    const l0 = Math.floor(fl);
    const l1 = l0 + 1 < Lc ? l0 + 1 : maxLc;
    const wl = fl - l0;
    const oneMinusWl = 1 - wl;
    for (let si = 0; si < samples; si++) {
      const fsRaw = ((si + 0.5) * Sc) / samples - 0.5;
      const fs = fsRaw < 0 ? 0 : fsRaw > maxSc ? maxSc : fsRaw;
      const s0 = Math.floor(fs);
      const s1 = s0 + 1 < Sc ? s0 + 1 : maxSc;
      const ws = fs - s0;
      const oneMinusWs = 1 - ws;
      const c00 = (l0 * Sc + s0) * 8;
      const c01 = (l0 * Sc + s1) * 8;
      const c10 = (l1 * Sc + s0) * 8;
      const c11 = (l1 * Sc + s1) * 8;
      for (let c = 0; c < 8; c++) {
        upVec[c] =
          (hCA[c00 + c]! * oneMinusWs + hCA[c01 + c]! * ws) * oneMinusWl +
          (hCA[c10 + c]! * oneMinusWs + hCA[c11 + c]! * ws) * wl;
      }
      const pBase = (li * samples + si) * 8;
      for (let o = 0; o < 8; o++) {
        const wRow = (ROW_FUSE + o) * WT * 4;
        let acc = W[wRow + 4 * 4]!;
        acc +=
          hSkip[pBase]! * W[wRow]! +
          hSkip[pBase + 1]! * W[wRow + 1]! +
          hSkip[pBase + 2]! * W[wRow + 2]! +
          hSkip[pBase + 3]! * W[wRow + 3]! +
          hSkip[pBase + 4]! * W[wRow + 4]! +
          hSkip[pBase + 5]! * W[wRow + 5]! +
          hSkip[pBase + 6]! * W[wRow + 6]! +
          hSkip[pBase + 7]! * W[wRow + 7]! +
          upVec[0]! * W[wRow + 8]! +
          upVec[1]! * W[wRow + 9]! +
          upVec[2]! * W[wRow + 10]! +
          upVec[3]! * W[wRow + 11]! +
          upVec[4]! * W[wRow + 12]! +
          upVec[5]! * W[wRow + 13]! +
          upVec[6]! * W[wRow + 14]! +
          upVec[7]! * W[wRow + 15]!;
        const mod = acc * filmG[o]! + filmB[o]!;
        hA[pBase + o] = mod >= 0 ? mod : mod * REFINER_LEAKY_SLOPE;
      }
    }
  }

  // Step 7: dec2 (8 -> 8, d=1) + FiLM(5) -> hB
  runConv8Film(W, WT, hA, hB, lines, samples, ROW_DEC2, 1, 5, styleIdx);

  // Step 8: head (8 -> 1, 1x1) + per-style (scale, bias) + softsign bounded residual
  const headRow = ROW_HEAD * WT * 4;
  const hw0 = W[headRow]!,
    hw1 = W[headRow + 1]!,
    hw2 = W[headRow + 2]!,
    hw3 = W[headRow + 3]!;
  const hw4 = W[headRow + 4]!,
    hw5 = W[headRow + 5]!,
    hw6 = W[headRow + 6]!,
    hw7 = W[headRow + 7]!;
  const hb = W[headRow + 8]!;
  const maxD = W[headRow + 9] ?? REFINER_MAX_DELTA;
  const hfBase = (ROW_HEAD_FILM * WT + styleIdx) * 4;
  const headScale = W[hfBase]!;
  const headBias = W[hfBase + 1]!;

  for (let i = 0; i < n; i++) {
    const hi = i * 8;
    const raw =
      (hB[hi]! * hw0 +
        hB[hi + 1]! * hw1 +
        hB[hi + 2]! * hw2 +
        hB[hi + 3]! * hw3 +
        hB[hi + 4]! * hw4 +
        hB[hi + 5]! * hw5 +
        hB[hi + 6]! * hw6 +
        hB[hi + 7]! * hw7 +
        hb) *
        headScale +
      headBias;
    const delta = (maxD * raw) / (1 + Math.abs(raw));
    const out = inSrc[i]! + sClamped * delta;
    dst[i] = out <= 0 ? 0 : out >= 1 ? 1 : out;
  }
}

/** Uniform tables for WebGL2 EchoRealNet-GL v10 passes (verified in cpuGpuParity.test.ts & r62EchoRealNet.test.ts). */
export const REFINER_C1_UNIFORMS = [
  'uLog',
  'uPrevLog',
  'uWeights',
  'uSamples',
  'uLines',
  'uHasPrev',
  'uStyle',
] as const;
export const REFINER_CONV8_UNIFORMS = [
  'uH0',
  'uH1',
  'uWeights',
  'uSamples',
  'uLines',
  'uLayerRow',
  'uDilation',
  'uFilmLayer',
  'uStyle',
] as const;
export const REFINER_DOWN_UNIFORMS = ['uH0', 'uH1', 'uSrcSamples', 'uSrcLines'] as const;
export const REFINER_FUSE_UNIFORMS = [
  'uSkip0',
  'uSkip1',
  'uCoarse0',
  'uCoarse1',
  'uWeights',
  'uSamples',
  'uLines',
  'uCoarseSamples',
  'uCoarseLines',
  'uStyle',
] as const;
export const REFINER_HEAD_UNIFORMS = [
  'uLog',
  'uH0',
  'uH1',
  'uWeights',
  'uStrength',
  'uHarm',
  'uStyle',
] as const;

/** Pass R1 (enc1): derives 5 physics-only polar channels + temporal delta via 5×5 cache, runs 5→8 d=1 + FiLM(0). */
export const GLSL_REFINER_C1_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;
uniform sampler2D uPrevLog;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
uniform int uHasPrev;
uniform int uStyle;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int maxS = uSamples - 1;
  int maxL = uLines - 1;
  float invMaxS = 1.0 / float(max(1, maxS));
  float invMaxL = 1.0 / float(max(1, maxL));

  float p[25];
  for (int dy = -2; dy <= 2; dy++) {
    int ly = clamp(li + dy, 0, maxL);
    for (int dx = -2; dx <= 2; dx++) {
      int sx = clamp(si + dx, 0, maxS);
      p[(dy + 2) * 5 + (dx + 2)] = texelFetch(uLog, ivec2(sx, ly), 0).r;
    }
  }

  vec4 f[9];
  float dt[9];
  int tap = 0;
  for (int dy = -1; dy <= 1; dy++) {
    int nl = clamp(li + dy, 0, maxL);
    float ang = abs(-1.0 + 2.0 * float(nl) * invMaxL);
    for (int dx = -1; dx <= 1; dx++) {
      int ns = clamp(si + dx, 0, maxS);
      float yv = p[(nl - li + 2) * 5 + (ns - si + 2)];
      float mn = yv;
      float mx = yv;
      for (int ky = -1; ky <= 1; ky++) {
        int rOff = (clamp(nl + ky, 0, maxL) - li + 2) * 5;
        for (int kx = -1; kx <= 1; kx++) {
          float v = p[rOff + (clamp(ns + kx, 0, maxS) - si + 2)];
          mn = min(mn, v);
          mx = max(mx, v);
        }
      }
      f[tap] = vec4(yv, float(ns) * invMaxS, ang, clamp((mx - mn) * 3.0, 0.0, 1.0));
      dt[tap] = uHasPrev != 0 ? clamp(yv - texelFetch(uPrevLog, ivec2(ns, nl), 0).r, -0.5, 0.5) : 0.0;
      tap++;
    }
  }

  int fCol = uStyle * 4;
  vec4 fg0 = texelFetch(uWeights, ivec2(fCol, 49), 0);
  vec4 fg1 = texelFetch(uWeights, ivec2(fCol + 1, 49), 0);
  vec4 fb0 = texelFetch(uWeights, ivec2(fCol + 2, 49), 0);
  vec4 fb1 = texelFetch(uWeights, ivec2(fCol + 3, 49), 0);
  vec4 dt03 = vec4(dt[0], dt[1], dt[2], dt[3]);
  vec4 dt47 = vec4(dt[4], dt[5], dt[6], dt[7]);

  float o[8];
  for (int c = 0; c < 8; c++) {
    vec4 w4a = texelFetch(uWeights, ivec2(9, c), 0);
    vec4 w4b = texelFetch(uWeights, ivec2(10, c), 0);
    vec4 w4c = texelFetch(uWeights, ivec2(11, c), 0);
    float acc = w4c.g + dot(dt03, w4a) + dot(dt47, w4b) + dt[8] * w4c.r;
    for (int t = 0; t < 9; t++) {
      acc += dot(f[t], texelFetch(uWeights, ivec2(t, c), 0));
    }
    o[c] = acc;
  }
  vec4 h0 = vec4(o[0], o[1], o[2], o[3]) * fg0 + fb0;
  vec4 h1 = vec4(o[4], o[5], o[6], o[7]) * fg1 + fb1;
  outH0 = mix(h0 * 0.1, h0, greaterThanEqual(h0, vec4(0.0)));
  outH1 = mix(h1 * 0.1, h1, greaterThanEqual(h1, vec4(0.0)));
}
`;

/** Passes enc2 / bot1 / bot2 / dec2: reusable 8→8 dilated 3×3 replicate-padded conv + FiLM + LeakyReLU(0.1). */
export const GLSL_REFINER_CONV8_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
uniform int uLayerRow;
uniform int uDilation;
uniform int uFilmLayer;
uniform int uStyle;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int maxS = uSamples - 1;
  int maxL = uLines - 1;

  vec4 a0[9];
  vec4 a1[9];
  int tap = 0;
  for (int dy = -1; dy <= 1; dy++) {
    int nl = clamp(li + dy * uDilation, 0, maxL);
    for (int dx = -1; dx <= 1; dx++) {
      int ns = clamp(si + dx * uDilation, 0, maxS);
      a0[tap] = texelFetch(uH0, ivec2(ns, nl), 0);
      a1[tap] = texelFetch(uH1, ivec2(ns, nl), 0);
      tap++;
    }
  }

  int fRow = 49 + uFilmLayer;
  int fCol = uStyle * 4;
  vec4 fg0 = texelFetch(uWeights, ivec2(fCol, fRow), 0);
  vec4 fg1 = texelFetch(uWeights, ivec2(fCol + 1, fRow), 0);
  vec4 fb0 = texelFetch(uWeights, ivec2(fCol + 2, fRow), 0);
  vec4 fb1 = texelFetch(uWeights, ivec2(fCol + 3, fRow), 0);

  float o[8];
  for (int c = 0; c < 8; c++) {
    int row = uLayerRow + c;
    float acc = texelFetch(uWeights, ivec2(18, row), 0).r;
    for (int t = 0; t < 9; t++) {
      acc += dot(a0[t], texelFetch(uWeights, ivec2(t, row), 0));
      acc += dot(a1[t], texelFetch(uWeights, ivec2(9 + t, row), 0));
    }
    o[c] = acc;
  }
  vec4 h0 = vec4(o[0], o[1], o[2], o[3]) * fg0 + fb0;
  vec4 h1 = vec4(o[4], o[5], o[6], o[7]) * fg1 + fb1;
  outH0 = mix(h0 * 0.1, h0, greaterThanEqual(h0, vec4(0.0)));
  outH1 = mix(h1 * 0.1, h1, greaterThanEqual(h1, vec4(0.0)));
}
`;

/** Pass down: exact clamped 2×2 average pool of 8ch MRT features into half-res (Lc × Sc). */
export const GLSL_REFINER_DOWN_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform int uSrcSamples;
uniform int uSrcLines;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;

void main() {
  int csi = int(gl_FragCoord.x);
  int cli = int(gl_FragCoord.y);
  int maxS = uSrcSamples - 1;
  int maxL = uSrcLines - 1;
  int s0 = csi * 2;
  int s1 = min(s0 + 1, maxS);
  int l0 = cli * 2;
  int l1 = min(l0 + 1, maxL);

  outH0 = 0.25 * (
    texelFetch(uH0, ivec2(s0, l0), 0) +
    texelFetch(uH0, ivec2(s1, l0), 0) +
    texelFetch(uH0, ivec2(s0, l1), 0) +
    texelFetch(uH0, ivec2(s1, l1), 0)
  );
  outH1 = 0.25 * (
    texelFetch(uH1, ivec2(s0, l0), 0) +
    texelFetch(uH1, ivec2(s1, l0), 0) +
    texelFetch(uH1, ivec2(s0, l1), 0) +
    texelFetch(uH1, ivec2(s1, l1), 0)
  );
}
`;

/** Pass fuse: exact 4-tap manual texelFetch bilinear upsample of coarse 8ch + 1×1 concat fusion (16→8) + FiLM(4). */
export const GLSL_REFINER_FUSE_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uSkip0;
uniform sampler2D uSkip1;
uniform sampler2D uCoarse0;
uniform sampler2D uCoarse1;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
uniform int uCoarseSamples;
uniform int uCoarseLines;
uniform int uStyle;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  ivec2 p = ivec2(si, li);
  vec4 sk0 = texelFetch(uSkip0, p, 0);
  vec4 sk1 = texelFetch(uSkip1, p, 0);

  int maxSc = uCoarseSamples - 1;
  int maxLc = uCoarseLines - 1;
  float fs = clamp(((float(si) + 0.5) * float(uCoarseSamples)) / float(uSamples) - 0.5, 0.0, float(maxSc));
  float fl = clamp(((float(li) + 0.5) * float(uCoarseLines)) / float(uLines) - 0.5, 0.0, float(maxLc));
  int s0 = int(floor(fs));
  int s1 = min(s0 + 1, maxSc);
  float ws = fs - float(s0);
  int l0 = int(floor(fl));
  int l1 = min(l0 + 1, maxLc);
  float wl = fl - float(l0);

  vec4 up0 = mix(
    mix(texelFetch(uCoarse0, ivec2(s0, l0), 0), texelFetch(uCoarse0, ivec2(s1, l0), 0), ws),
    mix(texelFetch(uCoarse0, ivec2(s0, l1), 0), texelFetch(uCoarse0, ivec2(s1, l1), 0), ws),
    wl
  );
  vec4 up1 = mix(
    mix(texelFetch(uCoarse1, ivec2(s0, l0), 0), texelFetch(uCoarse1, ivec2(s1, l0), 0), ws),
    mix(texelFetch(uCoarse1, ivec2(s0, l1), 0), texelFetch(uCoarse1, ivec2(s1, l1), 0), ws),
    wl
  );

  int fCol = uStyle * 4;
  vec4 fg0 = texelFetch(uWeights, ivec2(fCol, 53), 0);
  vec4 fg1 = texelFetch(uWeights, ivec2(fCol + 1, 53), 0);
  vec4 fb0 = texelFetch(uWeights, ivec2(fCol + 2, 53), 0);
  vec4 fb1 = texelFetch(uWeights, ivec2(fCol + 3, 53), 0);

  float o[8];
  for (int c = 0; c < 8; c++) {
    int row = 32 + c;
    float acc = texelFetch(uWeights, ivec2(4, row), 0).r;
    acc += dot(sk0, texelFetch(uWeights, ivec2(0, row), 0));
    acc += dot(sk1, texelFetch(uWeights, ivec2(1, row), 0));
    acc += dot(up0, texelFetch(uWeights, ivec2(2, row), 0));
    acc += dot(up1, texelFetch(uWeights, ivec2(3, row), 0));
    o[c] = acc;
  }
  vec4 h0 = vec4(o[0], o[1], o[2], o[3]) * fg0 + fb0;
  vec4 h1 = vec4(o[4], o[5], o[6], o[7]) * fg1 + fb1;
  outH0 = mix(h0 * 0.1, h0, greaterThanEqual(h0, vec4(0.0)));
  outH1 = mix(h1 * 0.1, h1, greaterThanEqual(h1, vec4(0.0)));
}
`;

/** Pass head: 1×1 head (8→1) + per-style FiLM (scale, bias) + softsign bounded residual into R32F. */
export const GLSL_REFINER_HEAD_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform sampler2D uWeights;
uniform float uStrength;
uniform float uHarm;
uniform int uStyle;
layout(location = 0) out vec4 outRef;

// src/simulator/renderer/postprocess/consolePipeline.ts: harmonicDetail
float harmonicDetail(float physical, float refined) {
  float mid = 4.0 * physical * (1.0 - physical);
  return physical + (refined - physical) * (1.0 - 0.8 * mid * mid * mid);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float y = texelFetch(uLog, p, 0).r;
  vec4 h0 = texelFetch(uH0, p, 0);
  vec4 h1 = texelFetch(uH1, p, 0);
  vec4 w0 = texelFetch(uWeights, ivec2(0, 48), 0);
  vec4 w1 = texelFetch(uWeights, ivec2(1, 48), 0);
  vec4 meta = texelFetch(uWeights, ivec2(2, 48), 0);
  vec4 hf = texelFetch(uWeights, ivec2(uStyle, 55), 0);
  float raw = (dot(h0, w0) + dot(h1, w1) + meta.r) * hf.r + hf.g;
  float delta = (meta.g * raw) / (1.0 + abs(raw));
  float refined = clamp(y + clamp(uStrength, 0.0, 1.0) * delta, 0.0, 1.0);
  outRef = vec4(uHarm > 0.5 ? harmonicDetail(y, refined) : refined, 0.0, 0.0, 1.0);
}
`;
