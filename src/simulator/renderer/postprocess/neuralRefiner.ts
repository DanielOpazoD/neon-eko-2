import {
  computeRefinerFilm,
  createRefinerFilmParams,
  DEFAULT_REFINER_BEAM,
  getDecodedRefinerWeights,
  REFINER_CHANNELS,
  REFINER_MAX_DELTA,
  REFINER_ROW_BOT1,
  REFINER_ROW_BOT2,
  REFINER_ROW_BOT3,
  REFINER_ROW_BOT4,
  REFINER_ROW_ENC1,
  REFINER_ROW_FUSE,
  REFINER_ROW_HEAD,
  REFINER_TEX_H,
  REFINER_TEX_W,
  type DecodedRefinerWeights,
  type RefinerBeamContext,
  type RefinerFilmParams,
} from './neuralRefinerWeights';
import {
  NEURAL_SCANNER_STYLES,
  isNeuralScannerStyle,
  neuralStyleIndex,
  type NeuralScannerStyle,
} from './neuralStyle';

export {
  computeRefinerFilm,
  createRefinerFilmParams,
  DEFAULT_REFINER_BEAM,
  NEURAL_SCANNER_STYLES,
  REFINER_ROW_BOT1,
  REFINER_ROW_BOT2,
  REFINER_ROW_BOT3,
  REFINER_ROW_BOT4,
  isNeuralScannerStyle,
  neuralStyleIndex,
  type NeuralScannerStyle,
  type RefinerBeamContext,
  type RefinerFilmParams,
};

/**
 * EchoRealNet-GL v11 — 16-Channel 4-MRT 8-Pass Polar U-Net + 4-Frame Temporal Ring + Beam FiLM:
 * CPU exact reference mirror + WebGL2 fragment shaders (1:1 FP32 parity within < 1e-5).
 *
 * Strictly physics-only polar inputs (zero ground-truth anatomy/segment masks):
 *   ch0 = post-SRI log intensity `y_t` in [0, 1]
 *   ch1 = normalized depth `si / (S - 1)` in [0, 1]
 *   ch2 = normalized off-axis angle `|2 * li / (L - 1) - 1|` in [0, 1]
 *   ch3 = local 3x3 structural contrast `clamp((max3x3 - min3x3) * 3, 0, 1)`
 *   ch4 = dt1 = valid >= 1 ? clamp(y_t - y_{t-1}, -0.5, 0.5) : 0
 *   ch5 = dt2 = valid >= 2 ? clamp(y_t - y_{t-2}, -0.5, 0.5) : 0
 *   ch6 = dt3 = valid >= 3 ? clamp(y_t - y_{t-3}, -0.5, 0.5) : 0
 *   ch7 = valid / 3.0 in {0, 1/3, 2/3, 1}
 *
 * 8-pass architecture (16ch 4-MRT RGBA32F, 12,343 FP16 params packed in 37x97 RGBA32F):
 *   Pass 1 (enc1): 8->16, 3x3 d=1 + FiLM(0) -> full-res skip
 *   Pass 2 (down): exact replicated-edge 2x2 avg-pool -> half-res A
 *   Pass 3 (bot1): 16->16, 3x3 d=1 + FiLM(1) -> half-res B
 *   Pass 4 (bot2): 16->16, 3x3 d=2 + FiLM(2) -> half-res A
 *   Pass 5 (bot3): 16->16, 3x3 d=4 + FiLM(3) -> half-res B
 *   Pass 6 (bot4): 16->16, 3x3 d=1 + FiLM(4) -> half-res A
 *   Pass 7 (fuse): 4-tap bilinear up + concat skip, 32->16 1x1 + FiLM(5) -> full-res
 *   Pass 8 (head): 16->1 1x1 + per-style scale/bias + softsign bounded residual (native THI, no harmonicDetail)
 */

export const REFINER_LEAKY_SLOPE = 0.1;
export const REFINER_WEIGHT_TEX_W = REFINER_TEX_W; // 37
export const REFINER_WEIGHT_TEX_H = REFINER_TEX_H; // 97

export interface RefinerTemporalInputs {
  readonly prev1?: Float32Array | null;
  readonly prev2?: Float32Array | null;
  readonly prev3?: Float32Array | null;
  readonly valid: 0 | 1 | 2 | 3;
}

/** Decoupled 4-frame pre-refiner history ring (independent of display persistence). */
export interface RefinerHistory {
  frames: [Float32Array, Float32Array, Float32Array, Float32Array];
  cursor: 0 | 1 | 2 | 3;
  valid: 0 | 1 | 2 | 3;
  epoch: number;
  lastFrameId: number;
  lastTimeS: number;
  length: number;
}

export function createRefinerHistory(): RefinerHistory {
  return {
    frames: [new Float32Array(0), new Float32Array(0), new Float32Array(0), new Float32Array(0)],
    cursor: 0,
    valid: 0,
    epoch: 0,
    lastFrameId: -1,
    lastTimeS: NaN,
    length: 0,
  };
}

export function resetRefinerHistory(h: RefinerHistory): void {
  h.valid = 0;
  h.epoch++;
  h.lastFrameId = -1;
  h.lastTimeS = NaN;
}

export function ensureRefinerHistorySize(h: RefinerHistory, length: number): void {
  if (h.length === length && h.frames[0].length === length) return;
  h.frames = [
    new Float32Array(length),
    new Float32Array(length),
    new Float32Array(length),
    new Float32Array(length),
  ];
  h.cursor = 0;
  h.length = length;
  resetRefinerHistory(h);
}

/** Read up to 3 valid predecessor slots from the ring without allocating. */
export function peekRefinerHistory(
  h: RefinerHistory,
  expectedLength: number,
): RefinerTemporalInputs {
  if (h.length !== expectedLength || h.valid === 0) {
    return { prev1: null, prev2: null, prev3: null, valid: 0 };
  }
  const c = h.cursor;
  const v = h.valid;
  return {
    prev1: v >= 1 ? h.frames[(c + 3) & 3]! : null,
    prev2: v >= 2 ? h.frames[(c + 2) & 3]! : null,
    prev3: v >= 3 ? h.frames[(c + 1) & 3]! : null,
    valid: v,
  };
}

/** Commit the newly formed post-SRI polar frame into slot `cursor` and advance the ring once. */
export function commitRefinerHistory(
  h: RefinerHistory,
  preRef: Float32Array,
  length: number,
  frameId: number,
  timeS: number,
): void {
  ensureRefinerHistorySize(h, length);
  h.frames[h.cursor]!.set(preRef.subarray(0, length));
  h.cursor = ((h.cursor + 1) & 3) as 0 | 1 | 2 | 3;
  h.valid = (h.valid < 3 ? h.valid + 1 : 3) as 0 | 1 | 2 | 3;
  h.lastFrameId = frameId;
  h.lastTimeS = timeS;
}

export function getRefinerWeightsTexels(): Float32Array {
  return getDecodedRefinerWeights().convTexels;
}

let scratchSrcCopy = new Float32Array(0);
let scratchFeat = new Float32Array(0);
let scratchSkip = new Float32Array(0);
let scratchCA = new Float32Array(0);
let scratchCB = new Float32Array(0);
let scratchFuse = new Float32Array(0);
const scratchFilm = createRefinerFilmParams();
const tapIdx = new Int32Array(9);
const upVec = new Float32Array(16);

function ensureBuf(buf: Float32Array<ArrayBuffer>, len: number): Float32Array<ArrayBuffer> {
  return buf.length >= len ? buf : new Float32Array(len);
}

function runConv16Film(
  W: Float32Array,
  WT: number,
  src: Float32Array,
  dst: Float32Array,
  lines: number,
  samples: number,
  rowOffset: number,
  dil: number,
  filmLayer: number,
  film: RefinerFilmParams,
): void {
  const fOff = filmLayer * 16;
  const fg = film.gamma;
  const fb = film.beta;
  const maxL = lines - 1;
  const maxS = samples - 1;
  for (let li = 0; li < lines; li++) {
    const lM = li - dil < 0 ? 0 : li - dil;
    const lP = li + dil > maxL ? maxL : li + dil;
    for (let si = 0; si < samples; si++) {
      const sM = si - dil < 0 ? 0 : si - dil;
      const sP = si + dil > maxS ? maxS : si + dil;
      const outBase = (li * samples + si) * 16;
      tapIdx[0] = (lM * samples + sM) * 16;
      tapIdx[1] = (lM * samples + si) * 16;
      tapIdx[2] = (lM * samples + sP) * 16;
      tapIdx[3] = (li * samples + sM) * 16;
      tapIdx[4] = outBase;
      tapIdx[5] = (li * samples + sP) * 16;
      tapIdx[6] = (lP * samples + sM) * 16;
      tapIdx[7] = (lP * samples + si) * 16;
      tapIdx[8] = (lP * samples + sP) * 16;
      for (let o = 0; o < 16; o++) {
        const wRow = (rowOffset + o) * WT * 4;
        let acc = W[wRow + 36 * 4]!;
        for (let tap = 0; tap < 9; tap++) {
          const hi = tapIdx[tap]!;
          const wi0 = wRow + tap * 4;
          const wi1 = wRow + (9 + tap) * 4;
          const wi2 = wRow + (18 + tap) * 4;
          const wi3 = wRow + (27 + tap) * 4;
          acc +=
            src[hi]! * W[wi0]! +
            src[hi + 1]! * W[wi0 + 1]! +
            src[hi + 2]! * W[wi0 + 2]! +
            src[hi + 3]! * W[wi0 + 3]! +
            src[hi + 4]! * W[wi1]! +
            src[hi + 5]! * W[wi1 + 1]! +
            src[hi + 6]! * W[wi1 + 2]! +
            src[hi + 7]! * W[wi1 + 3]! +
            src[hi + 8]! * W[wi2]! +
            src[hi + 9]! * W[wi2 + 1]! +
            src[hi + 10]! * W[wi2 + 2]! +
            src[hi + 11]! * W[wi2 + 3]! +
            src[hi + 12]! * W[wi3]! +
            src[hi + 13]! * W[wi3 + 1]! +
            src[hi + 14]! * W[wi3 + 2]! +
            src[hi + 15]! * W[wi3 + 3]!;
        }
        const mod = acc * fg[fOff + o]! + fb[fOff + o]!;
        dst[outBase + o] = mod >= 0 ? mod : mod * REFINER_LEAKY_SLOPE;
      }
    }
  }
}

/**
 * Apply EchoRealNet-GL v11 in-place or out-of-place on a polar `(lines x samples)` normalized `[0, 1]` buffer.
 * Exact 1:1 CPU mirror of the 8-pass WebGL2 4-MRT pipeline (`< 1e-5` FP32 parity).
 */
export function applyNeuralRefinerPolar(
  src: Float32Array,
  dst: Float32Array,
  lines: number,
  samples: number,
  strength: number,
  temporal?: RefinerTemporalInputs | Float32Array | null,
  style: NeuralScannerStyle = 'vivid',
  beam: RefinerBeamContext = DEFAULT_REFINER_BEAM,
  weightsOverride?: DecodedRefinerWeights,
): void {
  if (lines <= 0 || samples <= 0) return;
  const n = lines * samples;
  const sClamped = Number.isFinite(strength) ? Math.max(0, Math.min(1, strength)) : 0;
  if (sClamped <= 0 || lines < 3 || samples < 3) {
    if (dst !== src) dst.set(src.subarray(0, n));
    return;
  }

  let inSrc = src;
  if (src === dst) {
    scratchSrcCopy = ensureBuf(scratchSrcCopy, n);
    scratchSrcCopy.set(src.subarray(0, n));
    inSrc = scratchSrcCopy;
  }

  const weights = weightsOverride ?? getDecodedRefinerWeights();
  const W = weights.convTexels;
  const WT = REFINER_WEIGHT_TEX_W;
  const film = computeRefinerFilm(style, beam, scratchFilm, weights);

  // Normalize temporal input (supports full RefinerTemporalInputs or legacy single-frame Float32Array)
  let p1: Float32Array | null = null;
  let p2: Float32Array | null = null;
  let p3: Float32Array | null = null;
  let validCnt = 0;
  if (temporal instanceof Float32Array) {
    if (temporal.length >= n) {
      p1 = temporal;
      validCnt = 1;
    }
  } else if (temporal) {
    const vReq = Math.max(0, Math.min(3, temporal.valid | 0));
    if (vReq >= 1 && temporal.prev1 && temporal.prev1.length >= n) {
      p1 = temporal.prev1;
      validCnt = 1;
      if (vReq >= 2 && temporal.prev2 && temporal.prev2.length >= n) {
        p2 = temporal.prev2;
        validCnt = 2;
        if (vReq >= 3 && temporal.prev3 && temporal.prev3.length >= n) {
          p3 = temporal.prev3;
          validCnt = 3;
        }
      }
    }
  }
  const vFrac = validCnt / 3;

  const Lc = (lines + 1) >> 1;
  const Sc = (samples + 1) >> 1;
  const nc = Lc * Sc;

  scratchFeat = ensureBuf(scratchFeat, n * 8);
  scratchSkip = ensureBuf(scratchSkip, n * REFINER_CHANNELS);
  scratchCA = ensureBuf(scratchCA, nc * REFINER_CHANNELS);
  scratchCB = ensureBuf(scratchCB, nc * REFINER_CHANNELS);
  scratchFuse = ensureBuf(scratchFuse, n * REFINER_CHANNELS);

  const feat = scratchFeat;
  const hSkip = scratchSkip;
  const hCA = scratchCA;
  const hCB = scratchCB;
  const hFuse = scratchFuse;

  const maxL = lines - 1;
  const maxS = samples - 1;
  const invMaxL = 1 / Math.max(1, maxL);
  const invMaxS = 1 / Math.max(1, maxS);

  // Build 8 physics-only polar channels: [y_t, depth, |angle|, loc3x3, dt1, dt2, dt3, valid/3]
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
      let dt1 = 0;
      let dt2 = 0;
      let dt3 = 0;
      if (p1) {
        const d = yv - p1[idx]!;
        dt1 = d < -0.5 ? -0.5 : d > 0.5 ? 0.5 : d;
      }
      if (p2) {
        const d = yv - p2[idx]!;
        dt2 = d < -0.5 ? -0.5 : d > 0.5 ? 0.5 : d;
      }
      if (p3) {
        const d = yv - p3[idx]!;
        dt3 = d < -0.5 ? -0.5 : d > 0.5 ? 0.5 : d;
      }
      const fBase = idx * 8;
      feat[fBase] = yv;
      feat[fBase + 1] = si * invMaxS;
      feat[fBase + 2] = ang;
      feat[fBase + 3] = loc;
      feat[fBase + 4] = dt1;
      feat[fBase + 5] = dt2;
      feat[fBase + 6] = dt3;
      feat[fBase + 7] = vFrac;
    }
  }

  // Pass 1 (enc1): 8 -> 16, 3x3 d=1, replicate pad + FiLM(0) -> hSkip
  const fg = film.gamma;
  const fb = film.beta;
  for (let li = 0; li < lines; li++) {
    const lM = li > 0 ? li - 1 : 0;
    const lP = li < maxL ? li + 1 : maxL;
    for (let si = 0; si < samples; si++) {
      const sM = si > 0 ? si - 1 : 0;
      const sP = si < maxS ? si + 1 : maxS;
      const outBase = (li * samples + si) * 16;
      tapIdx[0] = (lM * samples + sM) * 8;
      tapIdx[1] = (lM * samples + si) * 8;
      tapIdx[2] = (lM * samples + sP) * 8;
      tapIdx[3] = (li * samples + sM) * 8;
      tapIdx[4] = (li * samples + si) * 8;
      tapIdx[5] = (li * samples + sP) * 8;
      tapIdx[6] = (lP * samples + sM) * 8;
      tapIdx[7] = (lP * samples + si) * 8;
      tapIdx[8] = (lP * samples + sP) * 8;
      for (let o = 0; o < 16; o++) {
        const wRow = (REFINER_ROW_ENC1 + o) * WT * 4;
        let acc = W[wRow + 18 * 4]!;
        for (let tap = 0; tap < 9; tap++) {
          const fi = tapIdx[tap]!;
          const wi0 = wRow + tap * 4;
          const wi1 = wRow + (9 + tap) * 4;
          acc +=
            feat[fi]! * W[wi0]! +
            feat[fi + 1]! * W[wi0 + 1]! +
            feat[fi + 2]! * W[wi0 + 2]! +
            feat[fi + 3]! * W[wi0 + 3]! +
            feat[fi + 4]! * W[wi1]! +
            feat[fi + 5]! * W[wi1 + 1]! +
            feat[fi + 6]! * W[wi1 + 2]! +
            feat[fi + 7]! * W[wi1 + 3]!;
        }
        const mod = acc * fg[o]! + fb[o]!;
        hSkip[outBase + o] = mod >= 0 ? mod : mod * REFINER_LEAKY_SLOPE;
      }
    }
  }

  // Pass 2 (down): exact replicated-edge 2x2 avg-pool hSkip (L x S) -> hCA (Lc x Sc)
  for (let cli = 0; cli < Lc; cli++) {
    const l0 = cli * 2;
    const l1 = l0 + 1 < lines ? l0 + 1 : maxL;
    for (let csi = 0; csi < Sc; csi++) {
      const s0 = csi * 2;
      const s1 = s0 + 1 < samples ? s0 + 1 : maxS;
      const i00 = (l0 * samples + s0) * 16;
      const i01 = (l0 * samples + s1) * 16;
      const i10 = (l1 * samples + s0) * 16;
      const i11 = (l1 * samples + s1) * 16;
      const oBase = (cli * Sc + csi) * 16;
      for (let c = 0; c < 16; c++) {
        hCA[oBase + c] = 0.25 * (hSkip[i00 + c]! + hSkip[i01 + c]! + hSkip[i10 + c]! + hSkip[i11 + c]!);
      }
    }
  }

  // Passes 3..6: half-res 16->16 bottleneck (bot1 d=1, bot2 d=2, bot3 d=4, bot4 d=1)
  runConv16Film(W, WT, hCA, hCB, Lc, Sc, REFINER_ROW_BOT1, 1, 1, film);
  runConv16Film(W, WT, hCB, hCA, Lc, Sc, REFINER_ROW_BOT2, 2, 2, film);
  runConv16Film(W, WT, hCA, hCB, Lc, Sc, REFINER_ROW_BOT3, 4, 3, film);
  runConv16Film(W, WT, hCB, hCA, Lc, Sc, REFINER_ROW_BOT4, 1, 4, film);

  // Pass 7 (fuse): exact 4-tap bilinear upsample hCA + 1x1 32->16 concat with hSkip + FiLM(5) -> hFuse
  const fOff5 = 5 * 16;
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
      const c00 = (l0 * Sc + s0) * 16;
      const c01 = (l0 * Sc + s1) * 16;
      const c10 = (l1 * Sc + s0) * 16;
      const c11 = (l1 * Sc + s1) * 16;
      for (let c = 0; c < 16; c++) {
        upVec[c] =
          (hCA[c00 + c]! * oneMinusWs + hCA[c01 + c]! * ws) * oneMinusWl +
          (hCA[c10 + c]! * oneMinusWs + hCA[c11 + c]! * ws) * wl;
      }
      const pBase = (li * samples + si) * 16;
      for (let o = 0; o < 16; o++) {
        const wRow = (REFINER_ROW_FUSE + o) * WT * 4;
        let acc = W[wRow + 8 * 4]!;
        for (let c = 0; c < 16; c++) {
          acc += hSkip[pBase + c]! * W[wRow + c]! + upVec[c]! * W[wRow + 16 + c]!;
        }
        const mod = acc * fg[fOff5 + o]! + fb[fOff5 + o]!;
        hFuse[pBase + o] = mod >= 0 ? mod : mod * REFINER_LEAKY_SLOPE;
      }
    }
  }

  // Pass 8 (head): 16->1 1x1 + per-style scale/bias + softsign bounded residual (native THI)
  const headRow = REFINER_ROW_HEAD * WT * 4;
  const hb = W[headRow + 16]!;
  const maxD = W[headRow + 17] || REFINER_MAX_DELTA;
  const headScale = film.headScale;
  const headBias = film.headBias;

  for (let i = 0; i < n; i++) {
    const hi = i * 16;
    let dot = hb;
    for (let c = 0; c < 16; c++) dot += hFuse[hi + c]! * W[headRow + c]!;
    const raw = dot * headScale + headBias;
    const delta = (maxD * raw) / (1 + Math.abs(raw));
    const out = inSrc[i]! + sClamped * delta;
    dst[i] = out <= 0 ? 0 : out >= 1 ? 1 : out;
  }
}

/** Uniform tables for WebGL2 EchoRealNet-GL v11 4-MRT passes (verified in cpuGpuParity.test.ts & r69). */
export const REFINER_C1_UNIFORMS = [
  'uLog',
  'uPrev1',
  'uPrev2',
  'uPrev3',
  'uWeights',
  'uSamples',
  'uLines',
  'uValidCount',
  'uFilmG0',
  'uFilmG1',
  'uFilmG2',
  'uFilmG3',
  'uFilmB0',
  'uFilmB1',
  'uFilmB2',
  'uFilmB3',
] as const;

export const REFINER_CONV16_UNIFORMS = [
  'uH0',
  'uH1',
  'uH2',
  'uH3',
  'uWeights',
  'uSamples',
  'uLines',
  'uLayerRow',
  'uDilation',
  'uFilmG0',
  'uFilmG1',
  'uFilmG2',
  'uFilmG3',
  'uFilmB0',
  'uFilmB1',
  'uFilmB2',
  'uFilmB3',
] as const;

export const REFINER_DOWN_UNIFORMS = ['uH0', 'uH1', 'uH2', 'uH3', 'uSrcSamples', 'uSrcLines'] as const;

export const REFINER_FUSE_UNIFORMS = [
  'uSkip0',
  'uSkip1',
  'uSkip2',
  'uSkip3',
  'uCoarse0',
  'uCoarse1',
  'uCoarse2',
  'uCoarse3',
  'uWeights',
  'uSamples',
  'uLines',
  'uCoarseSamples',
  'uCoarseLines',
  'uFilmG0',
  'uFilmG1',
  'uFilmG2',
  'uFilmG3',
  'uFilmB0',
  'uFilmB1',
  'uFilmB2',
  'uFilmB3',
] as const;

export const REFINER_HEAD_UNIFORMS = [
  'uLog',
  'uH0',
  'uH1',
  'uH2',
  'uH3',
  'uWeights',
  'uStrength',
  'uHeadScale',
  'uHeadBias',
] as const;

/** Pass 1 (enc1): derives 8 physics-only polar channels (+ 3-frame deltas) via 5x5 cache, 8->16 d=1 + FiLM(0) -> 4 MRT. */
export const GLSL_REFINER_C1_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;
uniform sampler2D uPrev1;
uniform sampler2D uPrev2;
uniform sampler2D uPrev3;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
uniform int uValidCount;
uniform vec4 uFilmG0;
uniform vec4 uFilmG1;
uniform vec4 uFilmG2;
uniform vec4 uFilmG3;
uniform vec4 uFilmB0;
uniform vec4 uFilmB1;
uniform vec4 uFilmB2;
uniform vec4 uFilmB3;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;
layout(location = 2) out vec4 outH2;
layout(location = 3) out vec4 outH3;

vec4 enc1Tap4(int r0, int t, vec4 f0, vec4 f1) {
  return vec4(
    dot(f0, texelFetch(uWeights, ivec2(t, r0), 0)) + dot(f1, texelFetch(uWeights, ivec2(9 + t, r0), 0)),
    dot(f0, texelFetch(uWeights, ivec2(t, r0 + 1), 0)) + dot(f1, texelFetch(uWeights, ivec2(9 + t, r0 + 1), 0)),
    dot(f0, texelFetch(uWeights, ivec2(t, r0 + 2), 0)) + dot(f1, texelFetch(uWeights, ivec2(9 + t, r0 + 2), 0)),
    dot(f0, texelFetch(uWeights, ivec2(t, r0 + 3), 0)) + dot(f1, texelFetch(uWeights, ivec2(9 + t, r0 + 3), 0))
  );
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int maxS = uSamples - 1;
  int maxL = uLines - 1;
  float invMaxS = 1.0 / float(max(1, maxS));
  float invMaxL = 1.0 / float(max(1, maxL));
  float vFrac = float(uValidCount) / 3.0;

  vec4 o0 = vec4(
    texelFetch(uWeights, ivec2(18, 0), 0).r,
    texelFetch(uWeights, ivec2(18, 1), 0).r,
    texelFetch(uWeights, ivec2(18, 2), 0).r,
    texelFetch(uWeights, ivec2(18, 3), 0).r
  );
  vec4 o1 = vec4(
    texelFetch(uWeights, ivec2(18, 4), 0).r,
    texelFetch(uWeights, ivec2(18, 5), 0).r,
    texelFetch(uWeights, ivec2(18, 6), 0).r,
    texelFetch(uWeights, ivec2(18, 7), 0).r
  );
  vec4 o2 = vec4(
    texelFetch(uWeights, ivec2(18, 8), 0).r,
    texelFetch(uWeights, ivec2(18, 9), 0).r,
    texelFetch(uWeights, ivec2(18, 10), 0).r,
    texelFetch(uWeights, ivec2(18, 11), 0).r
  );
  vec4 o3 = vec4(
    texelFetch(uWeights, ivec2(18, 12), 0).r,
    texelFetch(uWeights, ivec2(18, 13), 0).r,
    texelFetch(uWeights, ivec2(18, 14), 0).r,
    texelFetch(uWeights, ivec2(18, 15), 0).r
  );

  for (int t = 0; t < 9; t++) {
    int dy = t / 3 - 1;
    int dx = t - (dy + 1) * 3 - 1;
    int nl = clamp(li + dy, 0, maxL);
    int ns = clamp(si + dx, 0, maxS);
    ivec2 np = ivec2(ns, nl);
    float yv = texelFetch(uLog, np, 0).r;
    float mn = yv;
    float mx = yv;
    for (int ky = -1; ky <= 1; ky++) {
      int kl = clamp(nl + ky, 0, maxL);
      for (int kx = -1; kx <= 1; kx++) {
        float v = texelFetch(uLog, ivec2(clamp(ns + kx, 0, maxS), kl), 0).r;
        mn = min(mn, v);
        mx = max(mx, v);
      }
    }
    vec4 f0 = vec4(yv, float(ns) * invMaxS, abs(-1.0 + 2.0 * float(nl) * invMaxL), clamp((mx - mn) * 3.0, 0.0, 1.0));
    float dt1 = uValidCount >= 1 ? clamp(yv - texelFetch(uPrev1, np, 0).r, -0.5, 0.5) : 0.0;
    float dt2 = uValidCount >= 2 ? clamp(yv - texelFetch(uPrev2, np, 0).r, -0.5, 0.5) : 0.0;
    float dt3 = uValidCount >= 3 ? clamp(yv - texelFetch(uPrev3, np, 0).r, -0.5, 0.5) : 0.0;
    vec4 f1 = vec4(dt1, dt2, dt3, vFrac);
    o0 += enc1Tap4(0, t, f0, f1);
    o1 += enc1Tap4(4, t, f0, f1);
    o2 += enc1Tap4(8, t, f0, f1);
    o3 += enc1Tap4(12, t, f0, f1);
  }
  vec4 h0 = o0 * uFilmG0 + uFilmB0;
  vec4 h1 = o1 * uFilmG1 + uFilmB1;
  vec4 h2 = o2 * uFilmG2 + uFilmB2;
  vec4 h3 = o3 * uFilmG3 + uFilmB3;
  outH0 = mix(h0 * 0.1, h0, greaterThanEqual(h0, vec4(0.0)));
  outH1 = mix(h1 * 0.1, h1, greaterThanEqual(h1, vec4(0.0)));
  outH2 = mix(h2 * 0.1, h2, greaterThanEqual(h2, vec4(0.0)));
  outH3 = mix(h3 * 0.1, h3, greaterThanEqual(h3, vec4(0.0)));
}
`;

/** Passes 3..6 (bot1..bot4): reusable 16->16 dilated 3x3 replicate-padded conv + FiLM + LeakyReLU(0.1) -> 4 MRT. */
export const GLSL_REFINER_CONV16_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform sampler2D uH2;
uniform sampler2D uH3;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
uniform int uLayerRow;
uniform int uDilation;
uniform vec4 uFilmG0;
uniform vec4 uFilmG1;
uniform vec4 uFilmG2;
uniform vec4 uFilmG3;
uniform vec4 uFilmB0;
uniform vec4 uFilmB1;
uniform vec4 uFilmB2;
uniform vec4 uFilmB3;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;
layout(location = 2) out vec4 outH2;
layout(location = 3) out vec4 outH3;

float conv16Dot(int row, int t, vec4 v0, vec4 v1, vec4 v2, vec4 v3) {
  return dot(v0, texelFetch(uWeights, ivec2(t, row), 0)) +
    dot(v1, texelFetch(uWeights, ivec2(9 + t, row), 0)) +
    dot(v2, texelFetch(uWeights, ivec2(18 + t, row), 0)) +
    dot(v3, texelFetch(uWeights, ivec2(27 + t, row), 0));
}

vec4 conv16Tap4(int r0, int t, vec4 v0, vec4 v1, vec4 v2, vec4 v3) {
  return vec4(
    conv16Dot(r0, t, v0, v1, v2, v3),
    conv16Dot(r0 + 1, t, v0, v1, v2, v3),
    conv16Dot(r0 + 2, t, v0, v1, v2, v3),
    conv16Dot(r0 + 3, t, v0, v1, v2, v3)
  );
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int maxS = uSamples - 1;
  int maxL = uLines - 1;
  int rBase = uLayerRow;

  vec4 o0 = vec4(
    texelFetch(uWeights, ivec2(36, rBase), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 1), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 2), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 3), 0).r
  );
  vec4 o1 = vec4(
    texelFetch(uWeights, ivec2(36, rBase + 4), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 5), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 6), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 7), 0).r
  );
  vec4 o2 = vec4(
    texelFetch(uWeights, ivec2(36, rBase + 8), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 9), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 10), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 11), 0).r
  );
  vec4 o3 = vec4(
    texelFetch(uWeights, ivec2(36, rBase + 12), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 13), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 14), 0).r,
    texelFetch(uWeights, ivec2(36, rBase + 15), 0).r
  );

  for (int t = 0; t < 9; t++) {
    int dy = t / 3 - 1;
    int dx = t - (dy + 1) * 3 - 1;
    ivec2 np = ivec2(clamp(si + dx * uDilation, 0, maxS), clamp(li + dy * uDilation, 0, maxL));
    vec4 v0 = texelFetch(uH0, np, 0);
    vec4 v1 = texelFetch(uH1, np, 0);
    vec4 v2 = texelFetch(uH2, np, 0);
    vec4 v3 = texelFetch(uH3, np, 0);
    o0 += conv16Tap4(rBase, t, v0, v1, v2, v3);
    o1 += conv16Tap4(rBase + 4, t, v0, v1, v2, v3);
    o2 += conv16Tap4(rBase + 8, t, v0, v1, v2, v3);
    o3 += conv16Tap4(rBase + 12, t, v0, v1, v2, v3);
  }
  vec4 h0 = o0 * uFilmG0 + uFilmB0;
  vec4 h1 = o1 * uFilmG1 + uFilmB1;
  vec4 h2 = o2 * uFilmG2 + uFilmB2;
  vec4 h3 = o3 * uFilmG3 + uFilmB3;
  outH0 = mix(h0 * 0.1, h0, greaterThanEqual(h0, vec4(0.0)));
  outH1 = mix(h1 * 0.1, h1, greaterThanEqual(h1, vec4(0.0)));
  outH2 = mix(h2 * 0.1, h2, greaterThanEqual(h2, vec4(0.0)));
  outH3 = mix(h3 * 0.1, h3, greaterThanEqual(h3, vec4(0.0)));
}
`;

/** Pass 2 (down): exact clamped 2x2 average pool of 16ch 4-MRT features into half-res (Lc x Sc). */
export const GLSL_REFINER_DOWN_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform sampler2D uH2;
uniform sampler2D uH3;
uniform int uSrcSamples;
uniform int uSrcLines;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;
layout(location = 2) out vec4 outH2;
layout(location = 3) out vec4 outH3;

void main() {
  int csi = int(gl_FragCoord.x);
  int cli = int(gl_FragCoord.y);
  int maxS = uSrcSamples - 1;
  int maxL = uSrcLines - 1;
  int s0 = csi * 2;
  int s1 = min(s0 + 1, maxS);
  int l0 = cli * 2;
  int l1 = min(l0 + 1, maxL);
  ivec2 p00 = ivec2(s0, l0);
  ivec2 p10 = ivec2(s1, l0);
  ivec2 p01 = ivec2(s0, l1);
  ivec2 p11 = ivec2(s1, l1);

  outH0 = 0.25 * (texelFetch(uH0, p00, 0) + texelFetch(uH0, p10, 0) + texelFetch(uH0, p01, 0) + texelFetch(uH0, p11, 0));
  outH1 = 0.25 * (texelFetch(uH1, p00, 0) + texelFetch(uH1, p10, 0) + texelFetch(uH1, p01, 0) + texelFetch(uH1, p11, 0));
  outH2 = 0.25 * (texelFetch(uH2, p00, 0) + texelFetch(uH2, p10, 0) + texelFetch(uH2, p01, 0) + texelFetch(uH2, p11, 0));
  outH3 = 0.25 * (texelFetch(uH3, p00, 0) + texelFetch(uH3, p10, 0) + texelFetch(uH3, p01, 0) + texelFetch(uH3, p11, 0));
}
`;

/** Pass 7 (fuse): exact 4-tap manual texelFetch bilinear upsample + 32->16 1x1 concat fusion + FiLM(5) (9 samplers). */
export const GLSL_REFINER_FUSE_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uSkip0;
uniform sampler2D uSkip1;
uniform sampler2D uSkip2;
uniform sampler2D uSkip3;
uniform sampler2D uCoarse0;
uniform sampler2D uCoarse1;
uniform sampler2D uCoarse2;
uniform sampler2D uCoarse3;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
uniform int uCoarseSamples;
uniform int uCoarseLines;
uniform vec4 uFilmG0;
uniform vec4 uFilmG1;
uniform vec4 uFilmG2;
uniform vec4 uFilmG3;
uniform vec4 uFilmB0;
uniform vec4 uFilmB1;
uniform vec4 uFilmB2;
uniform vec4 uFilmB3;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;
layout(location = 2) out vec4 outH2;
layout(location = 3) out vec4 outH3;

float fuseDot(int row, vec4 sk0, vec4 sk1, vec4 sk2, vec4 sk3, vec4 up0, vec4 up1, vec4 up2, vec4 up3) {
  return texelFetch(uWeights, ivec2(8, row), 0).r +
    dot(sk0, texelFetch(uWeights, ivec2(0, row), 0)) +
    dot(sk1, texelFetch(uWeights, ivec2(1, row), 0)) +
    dot(sk2, texelFetch(uWeights, ivec2(2, row), 0)) +
    dot(sk3, texelFetch(uWeights, ivec2(3, row), 0)) +
    dot(up0, texelFetch(uWeights, ivec2(4, row), 0)) +
    dot(up1, texelFetch(uWeights, ivec2(5, row), 0)) +
    dot(up2, texelFetch(uWeights, ivec2(6, row), 0)) +
    dot(up3, texelFetch(uWeights, ivec2(7, row), 0));
}

vec4 fuse4(int r0, vec4 sk0, vec4 sk1, vec4 sk2, vec4 sk3, vec4 up0, vec4 up1, vec4 up2, vec4 up3) {
  return vec4(
    fuseDot(r0, sk0, sk1, sk2, sk3, up0, up1, up2, up3),
    fuseDot(r0 + 1, sk0, sk1, sk2, sk3, up0, up1, up2, up3),
    fuseDot(r0 + 2, sk0, sk1, sk2, sk3, up0, up1, up2, up3),
    fuseDot(r0 + 3, sk0, sk1, sk2, sk3, up0, up1, up2, up3)
  );
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  ivec2 p = ivec2(si, li);
  vec4 sk0 = texelFetch(uSkip0, p, 0);
  vec4 sk1 = texelFetch(uSkip1, p, 0);
  vec4 sk2 = texelFetch(uSkip2, p, 0);
  vec4 sk3 = texelFetch(uSkip3, p, 0);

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
  ivec2 c00 = ivec2(s0, l0);
  ivec2 c10 = ivec2(s1, l0);
  ivec2 c01 = ivec2(s0, l1);
  ivec2 c11 = ivec2(s1, l1);

  vec4 up0 = mix(mix(texelFetch(uCoarse0, c00, 0), texelFetch(uCoarse0, c10, 0), ws), mix(texelFetch(uCoarse0, c01, 0), texelFetch(uCoarse0, c11, 0), ws), wl);
  vec4 up1 = mix(mix(texelFetch(uCoarse1, c00, 0), texelFetch(uCoarse1, c10, 0), ws), mix(texelFetch(uCoarse1, c01, 0), texelFetch(uCoarse1, c11, 0), ws), wl);
  vec4 up2 = mix(mix(texelFetch(uCoarse2, c00, 0), texelFetch(uCoarse2, c10, 0), ws), mix(texelFetch(uCoarse2, c01, 0), texelFetch(uCoarse2, c11, 0), ws), wl);
  vec4 up3 = mix(mix(texelFetch(uCoarse3, c00, 0), texelFetch(uCoarse3, c10, 0), ws), mix(texelFetch(uCoarse3, c01, 0), texelFetch(uCoarse3, c11, 0), ws), wl);

  vec4 h0 = fuse4(80, sk0, sk1, sk2, sk3, up0, up1, up2, up3) * uFilmG0 + uFilmB0;
  vec4 h1 = fuse4(84, sk0, sk1, sk2, sk3, up0, up1, up2, up3) * uFilmG1 + uFilmB1;
  vec4 h2 = fuse4(88, sk0, sk1, sk2, sk3, up0, up1, up2, up3) * uFilmG2 + uFilmB2;
  vec4 h3 = fuse4(92, sk0, sk1, sk2, sk3, up0, up1, up2, up3) * uFilmG3 + uFilmB3;
  outH0 = mix(h0 * 0.1, h0, greaterThanEqual(h0, vec4(0.0)));
  outH1 = mix(h1 * 0.1, h1, greaterThanEqual(h1, vec4(0.0)));
  outH2 = mix(h2 * 0.1, h2, greaterThanEqual(h2, vec4(0.0)));
  outH3 = mix(h3 * 0.1, h3, greaterThanEqual(h3, vec4(0.0)));
}
`;

/** Pass 8 (head): 1x1 16->1 + per-style scale/bias + softsign bounded residual into R32F (native THI, zero midtone choke). */
export const GLSL_REFINER_HEAD_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform sampler2D uH2;
uniform sampler2D uH3;
uniform sampler2D uWeights;
uniform float uStrength;
uniform float uHeadScale;
uniform float uHeadBias;
layout(location = 0) out vec4 outRef;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float y = texelFetch(uLog, p, 0).r;
  vec4 h0 = texelFetch(uH0, p, 0);
  vec4 h1 = texelFetch(uH1, p, 0);
  vec4 h2 = texelFetch(uH2, p, 0);
  vec4 h3 = texelFetch(uH3, p, 0);
  vec4 w0 = texelFetch(uWeights, ivec2(0, 96), 0);
  vec4 w1 = texelFetch(uWeights, ivec2(1, 96), 0);
  vec4 w2 = texelFetch(uWeights, ivec2(2, 96), 0);
  vec4 w3 = texelFetch(uWeights, ivec2(3, 96), 0);
  vec4 meta = texelFetch(uWeights, ivec2(4, 96), 0);
  float dotSum = dot(h0, w0) + dot(h1, w1) + dot(h2, w2) + dot(h3, w3) + meta.r;
  float raw = dotSum * uHeadScale + uHeadBias;
  float delta = (meta.g * raw) / (1.0 + abs(raw));
  outRef = vec4(clamp(y + clamp(uStrength, 0.0, 1.0) * delta, 0.0, 1.0), 0.0, 0.0, 1.0);
}
`;
