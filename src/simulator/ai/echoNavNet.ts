import { ECHO_NAV_SWEEP } from './echoNavSweep';
import { ECHO_NAV_NET_INT8 } from './echoNavWeights';

export const NAV_INPUT_SIZE = ECHO_NAV_NET_INT8.inputSize; // 96
const S = NAV_INPUT_SIZE;
const S2 = S * S;

export const NAV_VIEWS = ECHO_NAV_NET_INT8.views;
export type EchoNavViewId = (typeof NAV_VIEWS)[number];

export type NavAxis = 'u' | 'v' | 'rot' | 'tilt' | 'rock';

export interface EchoNavPrediction {
  targetView: EchoNavViewId;
  predictedView: EchoNavViewId;
  viewConfidence: number;
  /** Corrective probe deltas in physical units: u/v in cm, rot/tilt/rock in deg. */
  delta: {
    uCm: number;
    vCm: number;
    rotDeg: number;
    tiltDeg: number;
    rockDeg: number;
  };
  /** Normalized corrective vector in [-1, 1] per axis `[u, v, rot, tilt, rock]`. */
  normDelta: [number, number, number, number, number];
  /** Probability [0, 1] that the current slice is already on-plane for `targetView`. */
  onPlaneProb: number;
  /** Concise Spanish 2-word minimalist UI cue (`ok` = on-plane, `adjust` = off-plane/abstention, `foreshortened` = apical foreshortening). */
  cue: {
    axis: NavAxis | 'ok' | 'adjust' | 'foreshortened';
    sign: -1 | 0 | 1;
    label: string;
    symbol: string;
    magnitude01: number;
  };
  inferenceMs: number;
}

interface DecodedNavLayer {
  w: Float32Array;
  b: Float32Array;
  cOut: number;
  cIn: number;
  kind: string;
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

function decodeNavLayer(spec: Record<string, unknown>): DecodedNavLayer {
  const cOut = Number(spec.cOut);
  const cIn = Number(spec.cIn);
  const kind = String(spec.kind);
  const raw = decodeBase64Bytes(String(spec.wB64));
  const q = new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const scales = spec.wScales as readonly number[];
  const bias = spec.bias as readonly number[];
  const perOut = kind === 'conv2d' ? cIn * 9 : cIn;
  const w = new Float32Array(cOut * perOut);
  for (let co = 0; co < cOut; co++) {
    const sc = scales[co]!;
    const base = co * perOut;
    for (let i = 0; i < perOut; i++) w[base + i] = q[base + i]! * sc;
  }
  return { w, b: Float32Array.from(bias), cOut, cIn, kind };
}

// The pixel-only network predates the current cardiac anatomy and receiver.
// Compare coarse, gain-independent chamber patterns with independent low-res
// sweeps. Keep the original prediction outside the calibrated windows, on
// ambiguous matches and on low-contrast frames. No pose or case inputs.
const sweepCache = new Map<string, Float32Array>();
function normalizeBlocks(x: Float32Array) {
  let mean = 0, energy = 0;
  for (const v of x) mean += v / x.length;
  for (let i = 0; i < x.length; i++) {
    const v = x[i]! - mean;
    x[i] = v;
    energy += v * v;
  }
  const norm = Math.sqrt(energy) || 1;
  for (let i = 0; i < x.length; i++) x[i] = x[i]! / norm;
}

function sweepMatch(gray: Float32Array, view: EchoNavViewId, flip: boolean) {
  if (!(view in ECHO_NAV_SWEEP)) return;
  let refs = sweepCache.get(view);
  if (!refs) {
    refs = Float32Array.from(decodeBase64Bytes(ECHO_NAV_SWEEP[view as keyof typeof ECHO_NAV_SWEEP]));
    for (let j = 0; j < refs.length; j += 64) normalizeBlocks(refs.subarray(j, j + 64));
    sweepCache.set(view, refs);
  }
  const cells = new Float32Array(64);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = Math.floor(y / 12) * 8 + Math.floor(x / 12);
      const v = gray[y * S + (flip ? S - x - 1 : x)]!;
      if (!Number.isFinite(v)) return;
      cells[i] = cells[i]! + v;
    }
  }
  normalizeBlocks(cells);
  // One class per signed direction, plus the central image. Treat different
  // phases and anatomy as alternative appearances of the same movement.
  const scores = new Float32Array(11);
  for (let j = 0; j < refs.length; j += 64) {
    let dot = 0;
    for (let k = 0; k < 64; k++) dot += cells[k]! * refs[j + k]!;
    const i = (j / 64) % scores.length;
    scores[i] = Math.max(scores[i]!, dot);
  }
  const peak = Math.max(...scores);
  const move = scores.indexOf(peak) - 5;
  const mass = scores.map(score => Math.exp((score - peak) / 0.005));
  const sum = mass.reduce((a, b) => a + b, 0);
  // Require a closer match before declaring a plane centred than before
  // suggesting motion. Fade into the model at the edge of the neighbourhood.
  const floor = move === 0 ? 0.96 : 0.93;
  const weight = Math.min(1, Math.max(0, (peak - floor) / 0.03)) / sum;
  return { move, weight, probability: mass[5]! / sum };
}

interface CompiledNavNet {
  layers: Record<string, DecodedNavLayer>;
  inp: Float32Array;
  h1: Float32Array;
  h2: Float32Array;
  h2b: Float32Array;
  h3: Float32Array;
  h3b: Float32Array;
  h4: Float32Array;
  h5: Float32Array;
  vh: Float32Array;
  vl: Float32Array;
  navIn: Float32Array;
  nh: Float32Array;
  no: Float32Array;
  cx: Float32Array;
  cy: Float32Array;
  mirrorBuf: Float32Array;
  hasV5: boolean;
}

let cachedNav: CompiledNavNet | null = null;

function getNavNet(): CompiledNavNet {
  if (cachedNav) return cachedNav;
  const layers: Record<string, DecodedNavLayer> = {};
  for (const [nm, sp] of Object.entries(ECHO_NAV_NET_INT8.layers)) {
    layers[nm] = decodeNavLayer(sp as unknown as Record<string, unknown>);
  }
  const cx = new Float32Array(S2);
  const cy = new Float32Array(S2);
  for (let y = 0; y < S; y++) {
    const ny = -1 + (2 * y) / (S - 1);
    for (let x = 0; x < S; x++) {
      cx[y * S + x] = -1 + (2 * x) / (S - 1);
      cy[y * S + x] = ny;
    }
  }
  const c1Out = layers['c1']!.cOut;
  const c2Out = layers['c2']!.cOut;
  const c3Out = layers['c3']!.cOut;
  const c4Out = layers['c4']!.cOut;
  const c5Out = layers['c5']!.cOut;
  const vhOut = layers['view_fc1']!.cOut;
  const nhOut = layers['nav_fc1']!.cOut;
  const featDim = c5Out * 9;
  const hasV5 = Boolean(layers['c2b'] && layers['c3b']);

  cachedNav = {
    layers,
    inp: new Float32Array(3 * S2),
    h1: new Float32Array(c1Out * 48 * 48),
    h2: new Float32Array(c2Out * 24 * 24),
    h2b: new Float32Array(c2Out * 24 * 24),
    h3: new Float32Array(c3Out * 12 * 12),
    h3b: new Float32Array(c3Out * 12 * 12),
    h4: new Float32Array(c4Out * 6 * 6),
    h5: new Float32Array(featDim),
    vh: new Float32Array(vhOut),
    vl: new Float32Array(NAV_VIEWS.length),
    navIn: new Float32Array(featDim + NAV_VIEWS.length),
    nh: new Float32Array(nhOut),
    no: new Float32Array(6),
    cx,
    cy,
    mirrorBuf: new Float32Array(S2),
    hasV5,
  };
  return cachedNav;
}

function conv3s2Relu6(
  x: Float32Array,
  hIn: number,
  wIn: number,
  l: DecodedNavLayer,
  out: Float32Array,
): void {
  const { w, b, cOut, cIn } = l;
  const hOut = hIn >> 1;
  const wOut = wIn >> 1;
  const inArea = hIn * wIn;
  const outArea = hOut * wOut;
  const perOut = cIn * 9;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * outArea;
    const wCo = co * perOut;
    out.fill(b[co]!, oBase, oBase + outArea);
    for (let ci = 0; ci < cIn; ci++) {
      const iBase = ci * inArea;
      const wCi = wCo + ci * 9;
      for (let ky = 0; ky < 3; ky++) {
        const dy = ky - 1;
        const oy0 = dy < 0 ? 1 : 0;
        const oy1 = Math.min(hOut, (hIn - dy + 1) >> 1);
        for (let kx = 0; kx < 3; kx++) {
          const wv = w[wCi + ky * 3 + kx]!;
          if (wv === 0) continue;
          const dx = kx - 1;
          const ox0 = dx < 0 ? 1 : 0;
          const ox1 = Math.min(wOut, (wIn - dx + 1) >> 1);
          for (let oy = oy0; oy < oy1; oy++) {
            const iRow = iBase + (oy * 2 + dy) * wIn + dx;
            const oRow = oBase + oy * wOut;
            for (let ox = ox0; ox < ox1; ox++) {
              out[oRow + ox] = out[oRow + ox]! + x[iRow + (ox << 1)]! * wv;
            }
          }
        }
      }
    }
    for (let i = 0; i < outArea; i++) {
      const v = out[oBase + i]!;
      out[oBase + i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
    }
  }
}

function conv3s1ResidualRelu6(
  x: Float32Array,
  h: number,
  w: number,
  l: DecodedNavLayer,
  tmp: Float32Array,
): void {
  const { w: wt, b, cOut, cIn } = l;
  const area = h * w;
  const perOut = cIn * 9;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * area;
    const wCo = co * perOut;
    tmp.fill(b[co]!, oBase, oBase + area);
    for (let ci = 0; ci < cIn; ci++) {
      const iBase = ci * area;
      const wCi = wCo + ci * 9;
      for (let ky = 0; ky < 3; ky++) {
        const dy = ky - 1;
        const y0 = dy < 0 ? 1 : 0;
        const y1 = dy > 0 ? h - 1 : h;
        for (let kx = 0; kx < 3; kx++) {
          const wv = wt[wCi + ky * 3 + kx]!;
          if (wv === 0) continue;
          const dx = kx - 1;
          const x0 = dx < 0 ? 1 : 0;
          const x1 = dx > 0 ? w - 1 : w;
          for (let oy = y0; oy < y1; oy++) {
            const iRow = iBase + (oy + dy) * w + dx;
            const oRow = oBase + oy * w;
            for (let ox = x0; ox < x1; ox++) {
              tmp[oRow + ox] = tmp[oRow + ox]! + x[iRow + ox]! * wv;
            }
          }
        }
      }
    }
    for (let i = 0; i < area; i++) {
      const cv = tmp[oBase + i]!;
      tmp[oBase + i] = cv <= 0 ? 0 : cv >= 6 ? 6 : cv;
    }
  }
  const total = cOut * area;
  for (let i = 0; i < total; i++) {
    const sum = x[i]! + tmp[i]!;
    x[i] = sum <= 0 ? 0 : sum >= 6 ? 6 : sum;
  }
}

function linearOp(x: Float32Array, l: DecodedNavLayer, out: Float32Array, relu6: boolean): void {
  const { w, b, cOut, cIn } = l;
  for (let co = 0; co < cOut; co++) {
    let acc = b[co]!;
    const row = co * cIn;
    for (let ci = 0; ci < cIn; ci++) acc += x[ci]! * w[row + ci]!;
    out[co] = relu6 ? (acc <= 0 ? 0 : acc >= 6 ? 6 : acc) : acc;
  }
}

function evalNavReadout(net: CompiledNavNet, clampedIdx: number): void {
  const featDim = net.h5.length;
  net.navIn.fill(0, featDim);
  net.navIn[featDim + clampedIdx] = 1;
  linearOp(net.navIn, net.layers['nav_fc1']!, net.nh, true);
  const head = net.layers['nav_fc2']!;
  const rowStart = head.cOut === NAV_VIEWS.length * 6 ? clampedIdx * 6 : 0;
  const { w, b, cIn } = head;
  for (let o = 0; o < 6; o++) {
    const r = rowStart + o;
    let acc = b[r]!;
    const row = r * cIn;
    for (let ci = 0; ci < cIn; ci++) acc += net.nh[ci]! * w[row + ci]!;
    net.no[o] = acc;
  }
}

function sigmoid(z: number): number {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
}

export function isNavSupportedView(v: string | null | undefined): v is EchoNavViewId {
  return Boolean(v && (NAV_VIEWS as readonly string[]).includes(v));
}

function navWindowFamily(view: EchoNavViewId): 'parasternal' | 'apical' | 'subcostal' | 'suprasternal' {
  if (view === 'plax' || view.startsWith('psax-')) return 'parasternal';
  if (view.startsWith('subcostal-')) return 'subcostal';
  if (view === 'suprasternal-arch') return 'suprasternal';
  return 'apical';
}

/**
 * Exact 1:1 Int8-dequantized EchoNavNet v5 raw forward pass on a 96×96 grayscale sector crop in `[0, 1]`
 * and target view index `0..9`. Strictly pixel-only (zero pose/anatomy ground truth).
 */
export function runEchoNavNetRaw(
  gray96: Float32Array,
  targetViewIdx: number,
): { viewLogits: Float32Array; normDelta: [number, number, number, number, number]; onPlaneLogit: number } {
  if (gray96.length < S2) {
    throw new RangeError(`EchoNavNet expected ${S2} floats, got ${gray96.length}`);
  }
  const net = getNavNet();
  for (let i = 0; i < S2; i++) {
    const v = gray96[i]!;
    net.inp[i] = Number.isFinite(v) ? (v <= 0 ? 0 : v >= 1 ? 1 : v) : 0;
  }
  net.inp.set(net.cx, S2);
  net.inp.set(net.cy, 2 * S2);

  const L = net.layers;
  conv3s2Relu6(net.inp, 96, 96, L['c1']!, net.h1);
  conv3s2Relu6(net.h1, 48, 48, L['c2']!, net.h2);
  if (net.hasV5) conv3s1ResidualRelu6(net.h2, 24, 24, L['c2b']!, net.h2b);
  conv3s2Relu6(net.h2, 24, 24, L['c3']!, net.h3);
  if (net.hasV5) conv3s1ResidualRelu6(net.h3, 12, 12, L['c3b']!, net.h3b);
  conv3s2Relu6(net.h3, 12, 12, L['c4']!, net.h4);
  conv3s2Relu6(net.h4, 6, 6, L['c5']!, net.h5);

  linearOp(net.h5, L['view_fc1']!, net.vh, true);
  linearOp(net.vh, L['view_fc2']!, net.vl, false);

  net.navIn.set(net.h5, 0);
  const safeIdx = Number.isFinite(targetViewIdx) ? Math.trunc(targetViewIdx) : 0;
  const clampedIdx = Math.max(0, Math.min(NAV_VIEWS.length - 1, safeIdx));
  evalNavReadout(net, clampedIdx);

  const normDelta: [number, number, number, number, number] = [
    Math.tanh(net.no[0]!),
    Math.tanh(net.no[1]!),
    Math.tanh(net.no[2]!),
    Math.tanh(net.no[3]!),
    Math.tanh(net.no[4]!),
  ];
  return { viewLogits: Float32Array.from(net.vl), normDelta, onPlaneLogit: net.no[5]! };
}

const NAV_AXES: readonly NavAxis[] = ['u', 'v', 'rot', 'tilt', 'rock'];
const NAV_CUE_MAP: Record<NavAxis, { pos: [string, string]; neg: [string, string] }> = {
  u: { pos: ['Deslizar →', '→'], neg: ['Deslizar ←', '←'] },
  v: { pos: ['Subir sonda', '↑'], neg: ['Bajar sonda', '↓'] },
  rot: { pos: ['Rotar ↻', '↻'], neg: ['Rotar ↺', '↺'] },
  tilt: { pos: ['Inclinar ↑', '↗'], neg: ['Inclinar ↓', '↙'] },
  rock: { pos: ['Angular →', '⇀'], neg: ['Angular ←', '↽'] },
};

export interface BuildNavCueOptions {
  /** Consecutive coherent on-plane frames (when provided, requires >= 2 before promoting to `ok`). */
  onPlaneStreak?: number;
  /** True when classifier strongly disagrees with an explicit target view -> abstain on weak arrows. */
  classifierMismatch?: boolean;
}

/** Map a 5-axis normalized corrective vector + calibrated `onPlaneProb` to a calm minimalist Spanish cue. */
export function buildNavCue(
  d: readonly [number, number, number, number, number],
  onPlaneProb: number,
  prevAxis: NavAxis | 'ok' | 'adjust' | 'foreshortened' | null = null,
  opts?: BuildNavCueOptions,
): EchoNavPrediction['cue'] {
  const onPlaneThr = prevAxis === 'ok' ? 0.50 : 0.62;
  const baseDeadband = prevAxis === 'ok' ? 0.26 : 0.22;
  const deadband = onPlaneProb < 0.35 ? 0.14 : baseDeadband;

  let domIdx = 0;
  let domAbs = Math.abs(d[0]);
  for (let i = 1; i < 5; i++) {
    const a = Math.abs(d[i]!);
    if (a > domAbs) {
      domAbs = a;
      domIdx = i;
    }
  }
  // Gentle axis hysteresis prevents jitter when two corrective axes are nearly tied
  if (prevAxis && prevAxis !== 'ok' && prevAxis !== 'adjust' && prevAxis !== 'foreshortened') {
    const prevIdx = NAV_AXES.indexOf(prevAxis);
    if (prevIdx >= 0) {
      const prevAbs = Math.abs(d[prevIdx]!);
      if (prevAbs >= deadband && domAbs - prevAbs < 0.08) {
        domIdx = prevIdx;
        domAbs = prevAbs;
      }
    }
  }

  if (opts?.classifierMismatch) {
    return { axis: 'adjust', sign: 0, label: 'Ajustar plano', symbol: '↔', magnitude01: 0.25 };
  }
  const streakOk = opts?.onPlaneStreak === undefined || prevAxis === 'ok' || opts.onPlaneStreak >= 2;
  if (onPlaneProb >= onPlaneThr && domAbs < 0.26 && streakOk) {
    return { axis: 'ok', sign: 0, label: 'Plano óptimo', symbol: '✓', magnitude01: 0 };
  }
  if (domAbs < deadband) {
    return { axis: 'adjust', sign: 0, label: 'Ajustar plano', symbol: '↔', magnitude01: 0.25 };
  }
  const axis = NAV_AXES[domIdx]!;
  const sign: -1 | 1 = d[domIdx]! >= 0 ? 1 : -1;
  const [label, symbol] = sign > 0 ? NAV_CUE_MAP[axis].pos : NAV_CUE_MAP[axis].neg;
  return { axis, sign, label, symbol, magnitude01: Math.min(1, domAbs) };
}

/**
 * Predict minimalist 5-axis corrective probe guidance + on-plane probability purely from the displayed 96×96
 * grayscale sector. If `targetView` is omitted or unsupported, targets the network's highest-confidence clinical view.
 * When `invertLR` is true, un-flips the 96×96 crop horizontally so physical probe guidance stays mirror-invariant.
 */
export function predictProbeNavigation(
  gray96: Float32Array,
  targetView?: EchoNavViewId | null,
  invertLR = false,
): EchoNavPrediction {
  if (gray96.length < S2) {
    throw new RangeError(`EchoNavNet expected ${S2} floats, got ${gray96.length}`);
  }
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  // The frozen navigation model was trained on the earlier depth-compensated
  // background. Restore its low-grey distribution on the model input only.
  // The 96² crop has no geometry metadata, so use the nominal 80° fan aspect.
  // Empirical 8-bit calibration. Keep true zero and bypass low-contrast frames
  // so a uniform field cannot acquire a radial cue.
  const feed = getNavNet().mirrorBuf;
  let sum = 0, energy = 0, finiteCount = 0;
  for (let i = 0; i < S2; i++) {
    const rawVal = gray96[i]!;
    if (!Number.isFinite(rawVal)) continue;
    const v = Math.max(0, Math.min(1, rawVal));
    sum += v;
    energy += v * v;
    finiteCount++;
  }
  const mean = finiteCount > 0 ? sum / finiteCount : 0;
  const contrast = finiteCount > 0 ? Math.sqrt(Math.max(0, energy / finiteCount - mean * mean)) : 0;
  const strength = Math.max(0, Math.min(1, (contrast - 0.07) / 0.03));
  for (let y = 0; y < S; y++) {
    const depth = (y + 0.5) / S;
    for (let x = 0; x < S; x++) {
      const rawVal = gray96[y * S + (invertLR ? S - 1 - x : x)]!;
      const v01 = Number.isFinite(rawVal) ? Math.max(0, Math.min(1, rawVal)) : 0;
      const v = 255 * v01;
      const lateral = ((x + 0.5) / S - 0.5) * 1.29;
      const lift = strength * (16 + 8 * (depth * depth + lateral * lateral));
      const lifted = (v + lift * (1 - Math.exp(-v / 8)) * Math.exp(-v / 30)) / 255;
      feed[y * S + x] = Math.max(0, Math.min(1, lifted));
    }
  }

  const initialIdx = targetView ? NAV_VIEWS.indexOf(targetView) : -1;
  const hasExplicitTarget = initialIdx >= 0;
  let raw = runEchoNavNetRaw(feed, hasExplicitTarget ? initialIdx : 0);

  // Softmax view confidence
  let bestIdx = 0;
  let maxL = raw.viewLogits[0]!;
  for (let i = 1; i < NAV_VIEWS.length; i++) {
    if (raw.viewLogits[i]! > maxL) {
      maxL = raw.viewLogits[i]!;
      bestIdx = i;
    }
  }
  let expSum = 0;
  for (let i = 0; i < NAV_VIEWS.length; i++) expSum += Math.exp(raw.viewLogits[i]! - maxL);
  let viewConfidence = expSum > 0 ? 1 / expSum : 0;
  let predictedView = NAV_VIEWS[bestIdx]!;

  // If no valid explicit target view was provided, run the tiny per-view head for the predicted view
  const resolvedView = hasExplicitTarget ? targetView! : predictedView;
  if (!hasExplicitTarget && bestIdx !== 0) {
    const net = getNavNet();
    evalNavReadout(net, bestIdx);
    raw = {
      viewLogits: raw.viewLogits,
      normDelta: [
        Math.tanh(net.no[0]!),
        Math.tanh(net.no[1]!),
        Math.tanh(net.no[2]!),
        Math.tanh(net.no[3]!),
        Math.tanh(net.no[4]!),
      ],
      onPlaneLogit: net.no[5]!,
    };
  }

  const norm = ECHO_NAV_NET_INT8.norm;
  const d = raw.normDelta;
  let onPlaneProb = sigmoid(raw.onPlaneLogit);
  const match = strength > 0 && predictedView === resolvedView
    ? sweepMatch(gray96, resolvedView, invertLR) : undefined;
  if (match && match.weight > 0) {
    // When the net is already confident in a centred image or a strong
    // single-axis displacement, do not let an unfamiliar anatomy redirect it.
    const confidence = Math.max(...d.map(Math.abs));
    const trustCentre = Math.max(0, (onPlaneProb - 0.65) / 0.15);
    // The frozen head calls for motion even on centred apex and arch scans.
    // Fade its veto only for unambiguous central matches in these two sweeps.
    const centreMatch = match.move === 0 && (resolvedView === 'psax-apex' || resolvedView === 'suprasternal-arch');
    const motionWeight = centreMatch ? Math.min(1, (1 - match.weight) / 0.1) : 1;
    const trustMotion = Math.max(0, (confidence - 0.4) / 0.2) * motionWeight;
    const w = strength * match.weight * Math.max(0, 1 - Math.max(trustCentre, trustMotion));
    // The regressor proposes a movement even for centred images. Weight
    // that proposal by the odds of needing a correction when the on-plane
    // head dominates. Off-plane deltas retain their full physical scale.
    const correction = onPlaneProb > 0.5 ? (1 - onPlaneProb) / onPlaneProb : 1;
    onPlaneProb += w * (match.probability - onPlaneProb);
    // The sweep step is 5/8 of the normalized range for slide, tilt
    // and rock, and 20° for rotation. Correct in the opposite direction.
    for (let i = 0; i < d.length; i++) {
      const step = i === 2 ? 20 / norm.rot : 0.625;
      const target = Math.abs(match.move) === i + 1 ? -Math.sign(match.move) * step : 0;
      d[i] = (1 - w) * correction * d[i]! + w * target;
    }
    // A positive tilt from the four-chamber plane enters the five-chamber
    // plane. Preserve the requested target for the corrective instruction.
    if (resolvedView === 'a4c' && match.move === 4 && w > 0.5) {
      predictedView = 'a5c';
      viewConfidence = w;
    }
  }
  const classifierMismatch =
    hasExplicitTarget &&
    navWindowFamily(predictedView) !== navWindowFamily(resolvedView) &&
    viewConfidence >= 0.78;
  const cue = buildNavCue(d, onPlaneProb, null, { classifierMismatch });

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return {
    targetView: resolvedView,
    predictedView,
    viewConfidence,
    delta: {
      uCm: d[0] * norm.u,
      vCm: d[1] * norm.v,
      rotDeg: d[2] * norm.rot,
      tiltDeg: d[3] * norm.tilt,
      rockDeg: d[4] * norm.rock,
    },
    normDelta: d,
    onPlaneProb,
    cue,
    inferenceMs: Math.max(0, t1 - t0),
  };
}

/**
 * Temporal exponential smoother + axis hysteresis for calm, jitter-free live probe guidance cues.
 */
export class EchoNavSmoother {
  private ctxKey = '';
  private delta: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  private onPlane = 0.5;
  private lastAxis: NavAxis | 'ok' | 'adjust' | 'foreshortened' | null = null;
  private onPlaneStreak = 0;
  private primed = false;

  reset(): void {
    this.ctxKey = '';
    this.delta = [0, 0, 0, 0, 0];
    this.onPlane = 0.5;
    this.lastAxis = null;
    this.onPlaneStreak = 0;
    this.primed = false;
  }

  update(ctxKey: string, pred: EchoNavPrediction, alpha = 0.45): EchoNavPrediction {
    const safeDelta: [number, number, number, number, number] = [
      Number.isFinite(pred.normDelta[0]) ? pred.normDelta[0] : 0,
      Number.isFinite(pred.normDelta[1]) ? pred.normDelta[1] : 0,
      Number.isFinite(pred.normDelta[2]) ? pred.normDelta[2] : 0,
      Number.isFinite(pred.normDelta[3]) ? pred.normDelta[3] : 0,
      Number.isFinite(pred.normDelta[4]) ? pred.normDelta[4] : 0,
    ];
    const safeOnPlane = Number.isFinite(pred.onPlaneProb)
      ? Math.max(0, Math.min(1, pred.onPlaneProb))
      : 0.5;
    if (ctxKey !== this.ctxKey || !this.primed) {
      this.ctxKey = ctxKey;
      this.delta = [...safeDelta];
      this.onPlane = safeOnPlane;
      this.lastAxis = null;
      this.onPlaneStreak = 0;
      this.primed = true;
    } else {
      const a = Number.isFinite(alpha) ? Math.max(0.1, Math.min(1, alpha)) : 0.45;
      for (let i = 0; i < 5; i++) {
        this.delta[i] = this.delta[i]! * (1 - a) + safeDelta[i]! * a;
      }
      this.onPlane = this.onPlane * (1 - a) + safeOnPlane * a;
    }
    const maxSmooth = Math.max(
      Math.abs(this.delta[0]),
      Math.abs(this.delta[1]),
      Math.abs(this.delta[2]),
      Math.abs(this.delta[3]),
      Math.abs(this.delta[4]),
    );
    const maxRaw = Math.max(
      Math.abs(safeDelta[0]),
      Math.abs(safeDelta[1]),
      Math.abs(safeDelta[2]),
      Math.abs(safeDelta[3]),
      Math.abs(safeDelta[4]),
    );
    const classifierMismatch =
      navWindowFamily(pred.predictedView) !== navWindowFamily(pred.targetView) &&
      pred.viewConfidence >= 0.78;
    if (!classifierMismatch && safeOnPlane >= 0.62 && this.onPlane >= 0.62 && maxSmooth < 0.26 && maxRaw < 0.30) {
      this.onPlaneStreak++;
    } else {
      this.onPlaneStreak = 0;
    }
    const cue = buildNavCue(this.delta, this.onPlane, this.lastAxis, {
      onPlaneStreak: this.onPlaneStreak,
      classifierMismatch,
    });
    this.lastAxis = cue.axis;
    const norm = ECHO_NAV_NET_INT8.norm;
    return {
      ...pred,
      normDelta: [...this.delta],
      onPlaneProb: this.onPlane,
      delta: {
        uCm: this.delta[0] * norm.u,
        vCm: this.delta[1] * norm.v,
        rotDeg: this.delta[2] * norm.rot,
        tiltDeg: this.delta[3] * norm.tilt,
        rockDeg: this.delta[4] * norm.rock,
      },
      cue,
    };
  }
}
