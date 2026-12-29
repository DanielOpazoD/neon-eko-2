import {
  APICAL_SEGMENT_SHORT_LABELS,
  APICAL_VIEW_AHA_SEGMENTS,
  AVC_PHASE_TOLERANCE,
  AiBullseyeStrainCache,
  FLOW_INPUT_SIZE,
  STRAIN_KNOTS,
  STRAIN_LAYER,
  downsample128To96,
  extractLvWallKnotsFromMask,
  extractLvWallSeeds128,
  interpolateStrainAtPhase,
  isStrainApicalView,
  isTriplaneStrainView,
  measureSegmentLengths,
  smoothArch,
  strainColorRgb,
  strainCubic,
  type BeatStrainResult,
  type BullseyeStrainSummary,
  type KnotPt,
  type StrainApicalView,
  type TriplaneStrainView,
} from './echoStrainMath';
import { ECHO_FLOW_NET_INT8 } from './echoFlowWeights';

export {
  APICAL_SEGMENT_SHORT_LABELS,
  APICAL_VIEW_AHA_SEGMENTS,
  AVC_PHASE_TOLERANCE,
  AiBullseyeStrainCache,
  FLOW_INPUT_SIZE,
  STRAIN_KNOTS,
  STRAIN_LAYER,
  downsample128To96,
  extractLvWallKnotsFromMask,
  extractLvWallSeeds128,
  interpolateStrainAtPhase,
  isStrainApicalView,
  isTriplaneStrainView,
  measureSegmentLengths,
  strainColorRgb,
  strainCubic,
  type BeatStrainResult,
  type BullseyeStrainSummary,
  type KnotPt,
  type StrainApicalView,
  type TriplaneStrainView,
};

const S = FLOW_INPUT_SIZE;
const S2 = S * S;
const NUM_SEGMENTS = 6;
const SUB_PER_SEG = 6;

interface DecodedFlowLayer {
  w: Float32Array;
  b: Float32Array;
  cOut: number;
  cIn: number;
  k: number;
  stride: number;
  dilation: number;
}

function decodeBase64Bytes(b64: string): Uint8Array {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return Uint8Array.from(Buffer.from(b64, 'base64'));
}

function decodeFlowLayer(spec: {
  readonly cOut: number;
  readonly cIn: number;
  readonly k: number;
  readonly stride: number;
  readonly dilation: number;
  readonly wB64: string;
  readonly wScales: readonly number[];
  readonly bias: readonly number[];
}): DecodedFlowLayer {
  const raw = decodeBase64Bytes(spec.wB64);
  const q = new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const perOut = spec.cIn * spec.k * spec.k;
  const w = new Float32Array(spec.cOut * perOut);
  for (let co = 0; co < spec.cOut; co++) {
    const sc = spec.wScales[co]!;
    const base = co * perOut;
    for (let i = 0; i < perOut; i++) {
      w[base + i] = q[base + i]! * sc;
    }
  }
  return {
    w,
    b: Float32Array.from(spec.bias),
    cOut: spec.cOut,
    cIn: spec.cIn,
    k: spec.k,
    stride: spec.stride,
    dilation: spec.dilation,
  };
}

interface CompiledFlowNet {
  layers: Record<string, DecodedFlowLayer>;
  inp5: Float32Array;
  s1a: Float32Array;
  s1: Float32Array;
  s2a: Float32Array;
  s2: Float32Array;
  b1: Float32Array;
  b2: Float32Array;
  cat2: Float32Array;
  d2a: Float32Array;
  d2: Float32Array;
  cat1: Float32Array;
  d1a: Float32Array;
  d1: Float32Array;
  flow: Float32Array;
}

let cachedFlowNet: CompiledFlowNet | null = null;

function getFlowNet(): CompiledFlowNet {
  if (cachedFlowNet) return cachedFlowNet;
  const layers: Record<string, DecodedFlowLayer> = {};
  for (const [name, spec] of Object.entries(ECHO_FLOW_NET_INT8.layers)) {
    layers[name] = decodeFlowLayer(spec);
  }
  const s48 = 48 * 48;
  const s24 = 24 * 24;
  cachedFlowNet = {
    layers,
    inp5: new Float32Array(5 * S2),
    s1a: new Float32Array(16 * S2),
    s1: new Float32Array(16 * S2),
    s2a: new Float32Array(32 * s48),
    s2: new Float32Array(32 * s48),
    b1: new Float32Array(48 * s24),
    b2: new Float32Array(48 * s24),
    cat2: new Float32Array(80 * s48),
    d2a: new Float32Array(24 * s48),
    d2: new Float32Array(24 * s48),
    cat1: new Float32Array(40 * S2),
    d1a: new Float32Array(16 * S2),
    d1: new Float32Array(16 * S2),
    flow: new Float32Array(2 * S2),
  };
  return cachedFlowNet;
}

function conv2d(
  x: Float32Array,
  hIn: number,
  wIn: number,
  layer: DecodedFlowLayer,
  out: Float32Array,
  relu6: boolean,
): void {
  const { w, b, cOut, cIn, k, stride, dilation } = layer;
  const hOut = stride === 2 ? hIn >> 1 : hIn;
  const wOut = stride === 2 ? wIn >> 1 : wIn;
  const inArea = hIn * wIn;
  const outArea = hOut * wOut;

  if (k === 1) {
    for (let co = 0; co < cOut; co++) {
      const oBase = co * outArea;
      const wBase = co * cIn;
      const bias = b[co]!;
      out.fill(bias, oBase, oBase + outArea);
      for (let ci = 0; ci < cIn; ci++) {
        const wv = w[wBase + ci]!;
        if (wv === 0) continue;
        const iBase = ci * inArea;
        for (let i = 0; i < outArea; i++) {
          out[oBase + i] = out[oBase + i]! + x[iBase + i]! * wv;
        }
      }
      if (relu6) {
        for (let i = 0; i < outArea; i++) {
          const v = out[oBase + i]!;
          out[oBase + i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
        }
      }
    }
    return;
  }

  // Fast single-pass 9-tap 3x3 conv (writes each output pixel ONCE per input channel -> ~6x faster in V8!)
  const pad = dilation;
  const perOut = cIn * 9;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * outArea;
    const wCo = co * perOut;
    out.fill(b[co]!, oBase, oBase + outArea);
    for (let ci = 0; ci < cIn; ci++) {
      const iBase = ci * inArea;
      const wCi = wCo + ci * 9;
      const w00 = w[wCi]!, w01 = w[wCi + 1]!, w02 = w[wCi + 2]!;
      const w10 = w[wCi + 3]!, w11 = w[wCi + 4]!, w12 = w[wCi + 5]!;
      const w20 = w[wCi + 6]!, w21 = w[wCi + 7]!, w22 = w[wCi + 8]!;
      if (stride === 1 && dilation === 1) {
        // Interior [1..hOut-2, 1..wOut-2] completely branchless, 1 read + 1 write of out[]
        for (let oy = 1; oy < hOut - 1; oy++) {
          const r0 = iBase + (oy - 1) * wIn;
          const r1 = iBase + oy * wIn;
          const r2 = iBase + (oy + 1) * wIn;
          const oRow = oBase + oy * wOut;
          for (let ox = 1; ox < wOut - 1; ox++) {
            out[oRow + ox] =
              out[oRow + ox]! +
              x[r0 + ox - 1]! * w00 + x[r0 + ox]! * w01 + x[r0 + ox + 1]! * w02 +
              x[r1 + ox - 1]! * w10 + x[r1 + ox]! * w11 + x[r1 + ox + 1]! * w12 +
              x[r2 + ox - 1]! * w20 + x[r2 + ox]! * w21 + x[r2 + ox + 1]! * w22;
          }
        }
        // Border rows & cols
        for (let oy = 0; oy < hOut; oy++) {
          const isBorderY = oy === 0 || oy === hOut - 1;
          const oRow = oBase + oy * wOut;
          const y0 = oy - 1, y2 = oy + 1;
          const r0 = iBase + y0 * wIn, r1 = iBase + oy * wIn, r2 = iBase + y2 * wIn;
          for (let ox = 0; ox < wOut; ox++) {
            if (!isBorderY && ox > 0 && ox < wOut - 1) {
              ox = wOut - 2;
              continue;
            }
            let s = x[r1 + ox]! * w11;
            if (ox > 0) s += x[r1 + ox - 1]! * w10;
            if (ox + 1 < wIn) s += x[r1 + ox + 1]! * w12;
            if (y0 >= 0) {
              s += x[r0 + ox]! * w01;
              if (ox > 0) s += x[r0 + ox - 1]! * w00;
              if (ox + 1 < wIn) s += x[r0 + ox + 1]! * w02;
            }
            if (y2 < hIn) {
              s += x[r2 + ox]! * w21;
              if (ox > 0) s += x[r2 + ox - 1]! * w20;
              if (ox + 1 < wIn) s += x[r2 + ox + 1]! * w22;
            }
            out[oRow + ox] = out[oRow + ox]! + s;
          }
        }
      } else {
        for (let oy = 0; oy < hOut; oy++) {
          const yc = oy * stride;
          const y0 = yc - pad, y2 = yc + pad;
          const r0 = iBase + y0 * wIn, r1 = iBase + yc * wIn, r2 = iBase + y2 * wIn;
          const oRow = oBase + oy * wOut;
          for (let ox = 0; ox < wOut; ox++) {
            const xc = ox * stride;
            const x0 = xc - pad, x2 = xc + pad;
            let s = x[r1 + xc]! * w11;
            if (x0 >= 0) s += x[r1 + x0]! * w10;
            if (x2 < wIn) s += x[r1 + x2]! * w12;
            if (y0 >= 0) {
              s += x[r0 + xc]! * w01;
              if (x0 >= 0) s += x[r0 + x0]! * w00;
              if (x2 < wIn) s += x[r0 + x2]! * w02;
            }
            if (y2 < hIn) {
              s += x[r2 + xc]! * w21;
              if (x0 >= 0) s += x[r2 + x0]! * w20;
              if (x2 < wIn) s += x[r2 + x2]! * w22;
            }
            out[oRow + ox] = out[oRow + ox]! + s;
          }
        }
      }
    }
    if (relu6) {
      for (let i = 0; i < outArea; i++) {
        const v = out[oBase + i]!;
        out[oBase + i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
      }
    }
  }
}

function upsample2xConcatFlow(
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
 * Run pixel-only Int8-dequantized optical flow on two 96×96 grayscale frames in `[0, 1]`.
 * Returns a reusable `Float32Array(2 * 96 * 96)` buffer: `[0..9215]` = `vx` (px), `[9216..18431]` = `vy` (px).
 */
export function runEchoFlowNet96(i0: Float32Array, i1: Float32Array): Float32Array {
  if (i0.length < S2 || i1.length < S2) {
    throw new RangeError(`EchoFlowNet expected ${S2} pixels per frame, got ${i0.length}/${i1.length}`);
  }
  const net = getFlowNet();
  const inp = net.inp5;
  // Build 5-channel input [I0, I1, I1-I0, gx(I0), gy(I0)] with replicate border padding
  for (let y = 0; y < S; y++) {
    const yM = y > 0 ? y - 1 : 0;
    const yP = y + 1 < S ? y + 1 : S - 1;
    const rM = yM * S;
    const rC = y * S;
    const rP = yP * S;
    for (let x = 0; x < S; x++) {
      const xM = x > 0 ? x - 1 : 0;
      const xP = x + 1 < S ? x + 1 : S - 1;
      const idx = rC + x;
      const v0 = i0[idx]!;
      const v1 = i1[idx]!;
      inp[idx] = v0;
      inp[S2 + idx] = v1;
      inp[2 * S2 + idx] = v1 - v0;
      inp[3 * S2 + idx] = 0.5 * (i0[rC + xP]! - i0[rC + xM]!);
      inp[4 * S2 + idx] = 0.5 * (i0[rP + x]! - i0[rM + x]!);
    }
  }

  const L = net.layers;
  conv2d(inp, S, S, L['e1a']!, net.s1a, true);
  conv2d(net.s1a, S, S, L['e1b']!, net.s1, true);

  conv2d(net.s1, S, S, L['e2a']!, net.s2a, true);
  conv2d(net.s2a, 48, 48, L['e2b']!, net.s2, true);

  conv2d(net.s2, 48, 48, L['e3a']!, net.b1, true);
  conv2d(net.b1, 24, 24, L['e3b']!, net.b2, true);

  upsample2xConcatFlow(net.b2, 48, 24, 24, net.s2, 32, net.cat2);
  conv2d(net.cat2, 48, 48, L['d2a']!, net.d2a, true);
  conv2d(net.d2a, 48, 48, L['d2b']!, net.d2, true);

  upsample2xConcatFlow(net.d2, 24, 48, 48, net.s1, 16, net.cat1);
  conv2d(net.cat1, S, S, L['d1a']!, net.d1a, true);
  conv2d(net.d1a, S, S, L['d1b']!, net.d1, true);

  conv2d(net.d1, S, S, L['head']!, net.flow, false);
  return net.flow;
}

function sampleFlowBilinear(flow: Float32Array, x: number, y: number): [number, number] {
  const cx = Math.max(0, Math.min(S - 1.001, x));
  const cy = Math.max(0, Math.min(S - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(S - 1, x0 + 1);
  const y1 = Math.min(S - 1, y0 + 1);
  const wx = cx - x0;
  const wy = cy - y0;
  const i00 = y0 * S + x0;
  const i01 = y0 * S + x1;
  const i10 = y1 * S + x0;
  const i11 = y1 * S + x1;
  const vx =
    (flow[i00]! * (1 - wx) + flow[i01]! * wx) * (1 - wy) +
    (flow[i10]! * (1 - wx) + flow[i11]! * wx) * wy;
  const vy =
    (flow[S2 + i00]! * (1 - wx) + flow[S2 + i01]! * wx) * (1 - wy) +
    (flow[S2 + i10]! * (1 - wx) + flow[S2 + i11]! * wx) * wy;
  return [vx, vy];
}

/** The inner edge of a thickening cap can move while its bright outer
 * interface stands still. Estimate that edge's shift from the brightness
 * integral over a short axial strip, normalized by wall-to-blood contrast. */
function apicalResidual(
  apex: KnotPt,
  prev: Float32Array,
  cur: Float32Array,
  vy: number,
): number {
  const x = Math.round(apex.x), y = Math.round(apex.y);
  if (x < 2 || x >= S - 2 || y < 0 || y + 8 >= S) return 0;
  let change = 0, contrast = 0;
  for (let col = x - 2; col <= x + 2; col++) {
    const start = y * S + col, end = start + 8 * S;
    for (let i = start; i < end; i += S) change += cur[i]! - prev[i]!;
    contrast += (cur[start]! + prev[start]! - cur[end]! - prev[end]!) / 2;
  }
  if (contrast < 1) return 0; // mean contrast < 0.2, retain the optical estimate
  return 0.75 * (Math.max(-1.5, Math.min(1.5, change / contrast)) - vy);
}

/** The flow net attenuates motion at thin boundaries. Look for a coherent
 * displacement along the local vector, leaving weak/noisy flow alone. */
function supportedFlow(flow: Float32Array, p: KnotPt, radius: number): KnotPt {
  const [vx, vy] = sampleFlowBilinear(flow, p.x, p.y);
  const power = vx * vx + vy * vy;
  let best = power, dx = vx, dy = vy;
  for (let j = -Math.floor(radius); j <= radius; j++) {
    for (let i = -Math.floor(radius); i <= radius; i++) {
      if (i * i + j * j > radius * radius) continue;
      const [x, y] = sampleFlowBilinear(flow, p.x + i, p.y + j);
      const dot = x * vx + y * vy;
      if (dot > best && dot * dot >= 0.65 * power * (x * x + y * y)) {
        best = dot;
        dx = x;
        dy = y;
      }
    }
  }
  const confidence = power / (power + 0.05 ** 2);
  return { x: vx + (dx - vx) * confidence, y: vy + (dy - vy) * confidence };
}

/** Advance the arch in the pixel-only EchoFlowNet field. Smooth displacements,
 * not absolute positions, so a stationary arch never shrinks with frame count. */
export function advanceStrainKnots(
  prevKnots96: readonly KnotPt[],
  prevGray96: Float32Array,
  curGray96: Float32Array,
): KnotPt[] {
  const flow = runEchoFlowNet96(prevGray96, curGray96);
  const mid = (STRAIN_KNOTS - 1) / 2;
  const apex = prevKnots96[mid]!, left = prevKnots96[0]!, right = prevKnots96[2 * mid]!;
  const residual = apicalResidual(apex, prevGray96, curGray96, sampleFlowBilinear(flow, apex.x, apex.y)[1]);
  const deltas = prevKnots96.map((p, k) => {
    // A cut short of the hinge (LVOT/leaflet trim) has a wider base relative
    // to its height. Widen support towards that base, never across the apex.
    const height = (k <= mid ? left : right).y - apex.y;
    const width = Math.abs(right.x - left.x);
    const reach = Math.min(1, Math.max(0, (width / Math.max(1, height) - 0.4) / 0.15));
    const span = Math.abs(k - mid);
    const d = supportedFlow(flow, p, 2 + (1.5 + 5.5 * reach) * span / mid);
    const taper = Math.cos(Math.min(1, span / (SUB_PER_SEG + 1)) * Math.PI / 2);
    d.y += taper * taper * residual;
    return d;
  });
  const motion = smoothArch(deltas, 2);
  return prevKnots96.map((p, k) => {
    const a = motion[k - 1] ?? motion[k]!, b = motion[k]!, c = motion[k + 1] ?? b;
    const w = k === 0 || k === 2 * mid ? 0 : 0.25;
    const dx = b.x + w * (a.x + c.x - 2 * b.x);
    const dy = b.y + w * (a.y + c.y - 2 * b.y);
    return {
      x: Math.max(0.5, Math.min(S - 1.5, p.x + dx)),
      y: Math.max(0.5, Math.min(S - 1.5, p.y + dy)),
    };
  });
}

/**
 * Finalize a recorded raw knot trajectory `[0..T-1]` (in 96×96 flow coordinates) into a full
 * `BeatStrainResult` with physical aspect correction (`aspectX = crop.sw / crop.sh`), diastolic-weighted
 * cyclic drift closure (avoiding systolic shortening attenuation), end-systolic strain at aortic valve closure, and confidence.
 */
export function finalizeBeatStrainFromTrajectories(
  rawKnots: readonly KnotPt[][],
  phases: readonly number[],
  view: StrainApicalView,
  applyCyclicClosure: boolean,
  aspectX: number,
  ejectionEnd: number,
): BeatStrainResult | null {
  const T = rawKnots.length;
  if (T < 4 || T !== phases.length) return null;
  const knots0 = rawKnots[0]!;
  // Select by acquisition time alone. On an exact tie keep the earlier frame,
  // and never substitute a later minimum for a missed valve closure.
  if (!(ejectionEnd > phases[0]! && ejectionEnd < 1)) return null;
  let avcIdx = 0;
  for (let i = 0; i < T; i++) {
    const p = phases[i]!;
    if (!Number.isFinite(p) || (i > 0 && p <= phases[i - 1]!) || rawKnots[i]!.length !== STRAIN_KNOTS) return null;
    if (Math.abs(p - ejectionEnd) < Math.abs(phases[avcIdx]! - ejectionEnd) - 1e-12) avcIdx = i;
  }
  if (!avcIdx || Math.abs(phases[avcIdx]! - ejectionEnd) > AVC_PHASE_TOLERANCE + 1e-12) return null;

  // Reject heavily drifted trajectories (untrackable beat / sudden probe motion)
  let meanDrift = 0;
  const lastRaw = rawKnots[T - 1]!;
  for (let k = 0; k < STRAIN_KNOTS; k++) {
    meanDrift += Math.hypot(lastRaw[k]!.x - knots0[k]!.x, lastRaw[k]!.y - knots0[k]!.y);
  }
  meanDrift /= STRAIN_KNOTS;
  if (applyCyclicClosure && meanDrift > 9.5) return null;

  // Diastolic-weighted cyclic drift closure: power curve (frac^2.2) concentrates drift closure in
  // diastolic recovery rather than linearly attenuating peak end-systolic shortening!
  const closedKnots = rawKnots.map((arr, t) => {
    const elapsed = (phases[t]! - phases[0]!) / (phases[T - 1]! - phases[0]!);
    const w = applyCyclicClosure && T >= 5 ? Math.pow(elapsed, 2.2) : 0;
    // Regularize displacement so both ends of the closed beat retain the exact MYO seed.
    const motion = smoothArch(arr.map((p, k) => ({
      x: p.x - knots0[k]!.x - w * (lastRaw[k]!.x - knots0[k]!.x),
      y: p.y - knots0[k]!.y - w * (lastRaw[k]!.y - knots0[k]!.y),
    })), 3);
    return motion.map((d, k) => ({ x: knots0[k]!.x + d.x, y: knots0[k]!.y + d.y }));
  });

  const len0 = measureSegmentLengths(closedKnots[0]!, aspectX);
  const total0 = len0[0] + len0[1] + len0[2] + len0[3] + len0[4] + len0[5];
  if (total0 < 12) return null;

  const segCurves: [number[], number[], number[], number[], number[], number[]] = [[], [], [], [], [], []];
  const glsCurve: number[] = [];
  for (let t = 0; t < T; t++) {
    const lt = measureSegmentLengths(closedKnots[t]!, aspectX);
    const totalT = lt[0] + lt[1] + lt[2] + lt[3] + lt[4] + lt[5];
    const gls = Math.max(-42, Math.min(15, ((totalT - total0) / total0) * 100));
    glsCurve.push(gls);
    for (let s = 0; s < NUM_SEGMENTS; s++) {
      const eps = len0[s]! > 1e-3 ? ((lt[s]! - len0[s]!) / len0[s]!) * 100 : 0;
      segCurves[s]!.push(Math.max(-45, Math.min(20, eps)));
    }
  }

  const segAtAvc: [number, number, number, number, number, number] = [
    segCurves[0][avcIdx]!,
    segCurves[1][avcIdx]!,
    segCurves[2][avcIdx]!,
    segCurves[3][avcIdx]!,
    segCurves[4][avcIdx]!,
    segCurves[5][avcIdx]!,
  ];

  // Normalize pixel-center knots `(p + 0.5) / 96` into [0, 1] crop space for exact mirror-symmetric overlay rendering
  const invS = 1 / S;
  const knotsByFrame = closedKnots.map((frame) =>
    frame.map((p) => ({ x: (p.x + 0.5) * invS, y: (p.y + 0.5) * invS })),
  );

  const confidence = Math.max(0.25, Math.min(0.98, 1 - Math.max(0, meanDrift - 0.8) / 5.5));

  return {
    view,
    ejectionEnd,
    layer: STRAIN_LAYER,
    glsPct: glsCurve[avcIdx]!,
    segmentPeakPct: segAtAvc,
    segmentCurvesPct: segCurves,
    glsCurvePct: glsCurve,
    phases: [...phases],
    knotsByFrame,
    peakFrameIdx: avcIdx,
    ahaIds: APICAL_VIEW_AHA_SEGMENTS[view],
    segmentLabels: APICAL_SEGMENT_SHORT_LABELS[view],
    confidence,
  };
}

/**
 * Run complete 2D speckle-tracking myocardial strain & GLS computation over a beat of pixel-only
 * 96×96 grayscale frames starting at end-diastole (`frames[0]`), seeded strictly by the pixel-only
 * `MobileEchoUNet` 128×128 ED mask (`edMask128`). Zero simulator ground-truth access.
 */
export function computeBeatStrainFromPixels(
  frames96: readonly Float32Array[],
  phases: readonly number[],
  edMask128: Uint8Array,
  view: StrainApicalView,
  applyCyclicClosure: boolean,
  aspectX: number,
  ejectionEnd: number,
): BeatStrainResult | null {
  if (frames96.length < 4 || frames96.length !== phases.length) return null;
  const knots0 = extractLvWallKnotsFromMask(edMask128, aspectX);
  if (!knots0) return null;

  const T = frames96.length;
  const rawKnots: KnotPt[][] = [knots0.map((p) => ({ x: p.x, y: p.y }))];
  for (let t = 0; t < T - 1; t++) {
    rawKnots.push(advanceStrainKnots(rawKnots[t]!, frames96[t]!, frames96[t + 1]!));
  }
  return finalizeBeatStrainFromTrajectories(rawKnots, phases, view, applyCyclicClosure, aspectX, ejectionEnd);
}
