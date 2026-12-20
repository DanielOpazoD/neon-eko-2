import {
  getRefinerWeightsTexels,
  REFINER_CHANNELS,
  REFINER_DILATIONS,
  REFINER_MAX_DELTA,
  REFINER_WEIGHT_TEX_H,
  REFINER_WEIGHT_TEX_W,
} from './neuralRefinerWeights';

/**
 * EchoRealNet-GL: polar-domain WebGL2 / CPU neural sim-to-real micro-refiner (`v8_8ch_pure_clean_d2`).
 *
 * Runs strictly on physics-derived post-SRI polar B-mode data `[0, 1]` with 4 input channels:
 *   0: `y` (post-SRI log-compressed intensity in [0, 1])
 *   1: `depth` (`si / (samples - 1)` in [0, 1])
 *   2: `angle` (`|2 * li / (lines - 1) - 1|` in [0, 1])
 *   3: `loc` (`clamp((max3x3(y) - min3x3(y)) * 3.0, 0, 1)`)
 * Zero ground-truth, structure, or anatomical labels are ever read.
 *
 * Exact bit-for-bit identity at `strength <= 0` or grids `< 3×3`. Uses `softsign(x) = x / (1 + |x|)`
 * bounded residual (`±REFINER_MAX_DELTA`) so CPU and WebGL2 match within R16F quantization (`<= 1 u8`).
 */
export const REFINER_LEAKY_SLOPE = 0.1;

let refScratchFeat = new Float32Array(0);
let refScratchA = new Float32Array(0);
let refScratchB = new Float32Array(0);
const tapIdx = new Int32Array(9);

function ensureRefScratch(n: number): void {
  if (refScratchFeat.length < n * 4) refScratchFeat = new Float32Array(n * 4);
  if (refScratchA.length < n * REFINER_CHANNELS) refScratchA = new Float32Array(n * REFINER_CHANNELS);
  if (refScratchB.length < n * REFINER_CHANNELS) refScratchB = new Float32Array(n * REFINER_CHANNELS);
}

/**
 * Apply EchoRealNet-GL polar residual refiner on `src` (`lines × samples`, `[0, 1]`) into `dst`.
 * Safe for both distinct buffers and in-place (`src === dst`) calls.
 */
export function applyNeuralRefinerPolar(
  src: Float32Array,
  dst: Float32Array,
  lines: number,
  samples: number,
  strength: number,
): void {
  if (lines <= 0 || samples <= 0) return;
  const n = lines * samples;
  if (!(strength > 0) || lines < 3 || samples < 3) {
    if (dst !== src) dst.set(src.subarray(0, n));
    return;
  }
  const sClamped = strength >= 1 ? 1 : strength;
  const W = getRefinerWeightsTexels();
  const WT = REFINER_WEIGHT_TEX_W;
  ensureRefScratch(n);

  const feat = refScratchFeat;
  const hA = refScratchA;
  const hB = refScratchB;
  const maxL = lines - 1;
  const maxS = samples - 1;
  const invMaxL = 1 / maxL;
  const invMaxS = 1 / maxS;

  // Step 0: build 4-channel physics-only polar feature map [L, S, 4]
  for (let li = 0; li < lines; li++) {
    const lm = li > 0 ? li - 1 : 0;
    const lp = li < maxL ? li + 1 : maxL;
    const angle = Math.abs(-1 + 2 * li * invMaxL);
    const rM = lm * samples;
    const r0 = li * samples;
    const rP = lp * samples;
    for (let si = 0; si < samples; si++) {
      const sm = si > 0 ? si - 1 : 0;
      const sp = si < maxS ? si + 1 : maxS;
      const v0 = src[rM + sm]!;
      const v1 = src[rM + si]!;
      const v2 = src[rM + sp]!;
      const v3 = src[r0 + sm]!;
      const v4 = src[r0 + si]!;
      const v5 = src[r0 + sp]!;
      const v6 = src[rP + sm]!;
      const v7 = src[rP + si]!;
      const v8 = src[rP + sp]!;
      let mn = v0;
      if (v1 < mn) mn = v1;
      if (v2 < mn) mn = v2;
      if (v3 < mn) mn = v3;
      if (v4 < mn) mn = v4;
      if (v5 < mn) mn = v5;
      if (v6 < mn) mn = v6;
      if (v7 < mn) mn = v7;
      if (v8 < mn) mn = v8;
      let mx = v0;
      if (v1 > mx) mx = v1;
      if (v2 > mx) mx = v2;
      if (v3 > mx) mx = v3;
      if (v4 > mx) mx = v4;
      if (v5 > mx) mx = v5;
      if (v6 > mx) mx = v6;
      if (v7 > mx) mx = v7;
      if (v8 > mx) mx = v8;
      let loc = (mx - mn) * 3;
      if (loc > 1) loc = 1;
      else if (loc < 0) loc = 0;
      const base = (r0 + si) * 4;
      feat[base] = v4;
      feat[base + 1] = si * invMaxS;
      feat[base + 2] = angle;
      feat[base + 3] = loc;
    }
  }

  // Step 1: c1 (4 -> 8, 3x3, dilation=1, replicate pad) + LeakyReLU(0.1) -> hA
  for (let li = 0; li < lines; li++) {
    const lM = li > 0 ? li - 1 : 0;
    const lP = li < maxL ? li + 1 : maxL;
    for (let si = 0; si < samples; si++) {
      const sM = si > 0 ? si - 1 : 0;
      const sP = si < maxS ? si + 1 : maxS;
      tapIdx[0] = (lM * samples + sM) * 4;
      tapIdx[1] = (lM * samples + si) * 4;
      tapIdx[2] = (lM * samples + sP) * 4;
      tapIdx[3] = (li * samples + sM) * 4;
      tapIdx[4] = (li * samples + si) * 4;
      tapIdx[5] = (li * samples + sP) * 4;
      tapIdx[6] = (lP * samples + sM) * 4;
      tapIdx[7] = (lP * samples + si) * 4;
      tapIdx[8] = (lP * samples + sP) * 4;
      const outBase = (li * samples + si) * 8;
      for (let o = 0; o < 8; o++) {
        const wRow = o * WT * 4;
        let acc = W[wRow + 18 * 4]!;
        for (let tap = 0; tap < 9; tap++) {
          const fi = tapIdx[tap]!;
          const wi = wRow + tap * 4;
          acc +=
            feat[fi]! * W[wi]! +
            feat[fi + 1]! * W[wi + 1]! +
            feat[fi + 2]! * W[wi + 2]! +
            feat[fi + 3]! * W[wi + 3]!;
        }
        hA[outBase + o] = acc >= 0 ? acc : acc * REFINER_LEAKY_SLOPE;
      }
    }
  }

  // Steps 2..4: c2 (d=2), c3 (d=2), c4 (d=1) (8 -> 8, 3x3, replicate pad) + LeakyReLU(0.1)
  let cur = hA;
  let nxt = hB;
  for (let layerIdx = 0; layerIdx < 3; layerIdx++) {
    const dil = REFINER_DILATIONS[layerIdx + 1]!;
    const rowOffset = (layerIdx + 1) * 8;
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
              cur[hi]! * W[wi0]! +
              cur[hi + 1]! * W[wi0 + 1]! +
              cur[hi + 2]! * W[wi0 + 2]! +
              cur[hi + 3]! * W[wi0 + 3]! +
              cur[hi + 4]! * W[wi1]! +
              cur[hi + 5]! * W[wi1 + 1]! +
              cur[hi + 6]! * W[wi1 + 2]! +
              cur[hi + 7]! * W[wi1 + 3]!;
          }
          nxt[outBase + o] = acc >= 0 ? acc : acc * REFINER_LEAKY_SLOPE;
        }
      }
    }
    const swap = cur;
    cur = nxt;
    nxt = swap;
  }

  // Step 5: head (8 -> 1, 1x1) + softsign bounded residual + clamp(y + strength * delta, 0, 1)
  const headRow = 32 * WT * 4;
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
  for (let i = 0; i < n; i++) {
    const hi = i * 8;
    const raw =
      cur[hi]! * hw0 +
      cur[hi + 1]! * hw1 +
      cur[hi + 2]! * hw2 +
      cur[hi + 3]! * hw3 +
      cur[hi + 4]! * hw4 +
      cur[hi + 5]! * hw5 +
      cur[hi + 6]! * hw6 +
      cur[hi + 7]! * hw7 +
      hb;
    const delta = (maxD * raw) / (1 + Math.abs(raw));
    const out = feat[i * 4]! + sClamped * delta;
    dst[i] = out <= 0 ? 0 : out >= 1 ? 1 : out;
  }
}

export { REFINER_WEIGHT_TEX_W, REFINER_WEIGHT_TEX_H, getRefinerWeightsTexels };

/** Uniform tables for WebGL2 EchoRealNet-GL passes (verified in cpuGpuParity.test.ts). */
export const REFINER_C1_UNIFORMS = ['uLog', 'uWeights', 'uSamples', 'uLines'] as const;
export const REFINER_CONV8_UNIFORMS = [
  'uH0',
  'uH1',
  'uWeights',
  'uSamples',
  'uLines',
  'uLayerRow',
  'uDilation',
] as const;
export const REFINER_HEAD_UNIFORMS = ['uLog', 'uH0', 'uH1', 'uWeights', 'uStrength'] as const;

/** Pass R1: derives 4 physics-only polar channels on-the-fly via 5×5 local cache and evaluates c1 (4→8, d=1) into MRT RGBA16F. */
export const GLSL_REFINER_C1_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;
uniform sampler2D uWeights;
uniform int uSamples;
uniform int uLines;
layout(location = 0) out vec4 outH0;
layout(location = 1) out vec4 outH1;

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int maxS = uSamples - 1;
  int maxL = uLines - 1;
  float invMaxS = 1.0 / float(max(1, maxS));
  float invMaxL = 1.0 / float(max(1, maxL));

  // Cache 5x5 replicate-padded window of uLog once so border clamping matches PyTorch build_polar_features exactly.
  float p[25];
  for (int dy = -2; dy <= 2; dy++) {
    int ly = clamp(li + dy, 0, maxL);
    for (int dx = -2; dx <= 2; dx++) {
      int sx = clamp(si + dx, 0, maxS);
      p[(dy + 2) * 5 + (dx + 2)] = texelFetch(uLog, ivec2(sx, ly), 0).r;
    }
  }

  vec4 f[9];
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
      f[tap++] = vec4(yv, float(ns) * invMaxS, ang, clamp((mx - mn) * 3.0, 0.0, 1.0));
    }
  }

  float o[8];
  for (int c = 0; c < 8; c++) {
    float acc = texelFetch(uWeights, ivec2(18, c), 0).r;
    for (int t = 0; t < 9; t++) {
      acc += dot(f[t], texelFetch(uWeights, ivec2(t, c), 0));
    }
    o[c] = acc >= 0.0 ? acc : acc * 0.1;
  }
  outH0 = vec4(o[0], o[1], o[2], o[3]);
  outH1 = vec4(o[4], o[5], o[6], o[7]);
}
`;

/** Passes R2/R3/R4: reusable 8→8 dilated 3×3 replicate-padded conv + LeakyReLU(0.1) in MRT RGBA16F. */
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

  float o[8];
  for (int c = 0; c < 8; c++) {
    int row = uLayerRow + c;
    float acc = texelFetch(uWeights, ivec2(18, row), 0).r;
    for (int t = 0; t < 9; t++) {
      acc += dot(a0[t], texelFetch(uWeights, ivec2(t, row), 0));
      acc += dot(a1[t], texelFetch(uWeights, ivec2(9 + t, row), 0));
    }
    o[c] = acc >= 0.0 ? acc : acc * 0.1;
  }
  outH0 = vec4(o[0], o[1], o[2], o[3]);
  outH1 = vec4(o[4], o[5], o[6], o[7]);
}
`;

/** Pass R5: 1×1 head (8→1) + softsign bounded residual into R16F matching applyNeuralRefinerPolar. */
export const GLSL_REFINER_HEAD_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;
uniform sampler2D uH0;
uniform sampler2D uH1;
uniform sampler2D uWeights;
uniform float uStrength;
layout(location = 0) out vec4 outRef;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float y = texelFetch(uLog, p, 0).r;
  vec4 h0 = texelFetch(uH0, p, 0);
  vec4 h1 = texelFetch(uH1, p, 0);
  vec4 w0 = texelFetch(uWeights, ivec2(0, 32), 0);
  vec4 w1 = texelFetch(uWeights, ivec2(1, 32), 0);
  vec4 meta = texelFetch(uWeights, ivec2(2, 32), 0);
  float raw = dot(h0, w0) + dot(h1, w1) + meta.r;
  float delta = (meta.g * raw) / (1.0 + abs(raw));
  outRef = vec4(clamp(y + clamp(uStrength, 0.0, 1.0) * delta, 0.0, 1.0), 0.0, 0.0, 1.0);
}
`;
