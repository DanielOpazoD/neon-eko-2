import { SPECTRAL_BINS, spectralRange, type SpectralSettings } from '@/simulator/doppler/spectral/spectrum';
import { ECHO_DOPPLER_NET_INT8 } from './echoDopplerWeights';

export const DOPPLER_NET_BINS = ECHO_DOPPLER_NET_INT8.bins; // 128
export const DOPPLER_NET_COLS = ECHO_DOPPLER_NET_INT8.cols; // 64

interface DecodedDopplerLayer {
  w: Float32Array;
  b: Float32Array;
  cOut: number;
  cIn: number;
  kind: string;
  kh: number;
  kw: number;
  sh: number;
  sw: number;
  k: number;
  d: number;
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

function decodeDopplerLayer(spec: Record<string, unknown>): DecodedDopplerLayer {
  const cOut = Number(spec.cOut);
  const cIn = Number(spec.cIn);
  const kind = String(spec.kind);
  const kh = Number(spec.kh ?? 1);
  const kw = Number(spec.kw ?? 1);
  const sh = Number(spec.sh ?? 1);
  const sw = Number(spec.sw ?? 1);
  const k = Number(spec.k ?? 1);
  const d = Number(spec.d ?? 1);
  const raw = decodeBase64Bytes(String(spec.wB64));
  const q = new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const scales = spec.wScales as readonly number[];
  const bias = spec.bias as readonly number[];
  const perOut = kind === 'conv2d' ? cIn * kh * kw : cIn * k;
  const w = new Float32Array(cOut * perOut);
  for (let co = 0; co < cOut; co++) {
    const sc = scales[co]!;
    const base = co * perOut;
    for (let i = 0; i < perOut; i++) w[base + i] = q[base + i]! * sc;
  }
  return { w, b: Float32Array.from(bias), cOut, cIn, kind, kh, kw, sh, sw, k, d };
}

interface CompiledDopplerNet {
  layers: Record<string, DecodedDopplerLayer>;
  inp: Float32Array;
  b1: Float32Array;
  b2: Float32Array;
  b3: Float32Array;
  b4: Float32Array;
  b5: Float32Array;
  col: Float32Array;
  t1: Float32Array;
  t2: Float32Array;
  t3: Float32Array;
  out: Float32Array;
}

let cachedNet: CompiledDopplerNet | null = null;

function getNet(): CompiledDopplerNet {
  if (cachedNet) return cachedNet;
  const layers: Record<string, DecodedDopplerLayer> = {};
  for (const [nm, sp] of Object.entries(ECHO_DOPPLER_NET_INT8.layers)) {
    layers[nm] = decodeDopplerLayer(sp as unknown as Record<string, unknown>);
  }
  const T = DOPPLER_NET_COLS;
  cachedNet = {
    layers,
    inp: new Float32Array(3 * 128 * T),
    b1: new Float32Array(16 * 64 * T),
    b2: new Float32Array(24 * 32 * T),
    b3: new Float32Array(32 * 16 * T),
    b4: new Float32Array(48 * 8 * T),
    b5: new Float32Array(48 * 4 * T),
    col: new Float32Array(48 * T),
    t1: new Float32Array(48 * T),
    t2: new Float32Array(48 * T),
    t3: new Float32Array(32 * T),
    out: new Float32Array(2 * T),
  };
  return cachedNet;
}

function conv2dSpectral(
  x: Float32Array,
  hIn: number,
  wIn: number,
  l: DecodedDopplerLayer,
  out: Float32Array,
): void {
  const { w, b, cOut, cIn, kh, kw, sh, sw } = l;
  const padH = kh === 3 ? 1 : 0;
  const padW = kw === 3 ? 1 : 0;
  const hOut = kh === 4 ? 1 : hIn >> (sh === 2 ? 1 : 0);
  const wOut = wIn;
  const inArea = hIn * wIn;
  const outArea = hOut * wOut;
  const perOut = cIn * kh * kw;

  for (let co = 0; co < cOut; co++) {
    const oBase = co * outArea;
    const wCo = co * perOut;
    out.fill(b[co]!, oBase, oBase + outArea);
    for (let ci = 0; ci < cIn; ci++) {
      const iBase = ci * inArea;
      const wCi = wCo + ci * kh * kw;
      for (let ky = 0; ky < kh; ky++) {
        const dy = ky - padH;
        const oy0 = dy < 0 ? Math.ceil(-dy / sh) : 0;
        const oy1 = Math.min(hOut, Math.ceil((hIn - dy) / sh));
        for (let kx = 0; kx < kw; kx++) {
          const wv = w[wCi + ky * kw + kx]!;
          if (wv === 0) continue;
          const dx = kx - padW;
          const ox0 = dx < 0 ? -dx : 0;
          const ox1 = Math.min(wOut, wIn - dx);
          for (let oy = oy0; oy < oy1; oy++) {
            const iRow = iBase + (oy * sh + dy) * wIn + dx;
            const oRow = oBase + oy * wOut;
            for (let ox = ox0; ox < ox1; ox++) {
              out[oRow + ox] = out[oRow + ox]! + x[iRow + ox]! * wv;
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

function conv1dTemporal(
  x: Float32Array,
  T: number,
  l: DecodedDopplerLayer,
  out: Float32Array,
  mode: 'relu6' | 'sigmoid',
): void {
  const { w, b, cOut, cIn, k, d } = l;
  const pad = k === 3 ? d : 0;
  const perOut = cIn * k;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * T;
    const wCo = co * perOut;
    out.fill(b[co]!, oBase, oBase + T);
    for (let ci = 0; ci < cIn; ci++) {
      const iBase = ci * T;
      const wCi = wCo + ci * k;
      for (let kk = 0; kk < k; kk++) {
        const wv = w[wCi + kk]!;
        if (wv === 0) continue;
        const dt = kk * d - pad;
        for (let t = 0; t < T; t++) {
          const it = t + dt;
          if (it < 0 || it >= T) continue;
          out[oBase + t] = out[oBase + t]! + x[iBase + it]! * wv;
        }
      }
    }
    if (mode === 'relu6') {
      for (let t = 0; t < T; t++) {
        const v = out[oBase + t]!;
        out[oBase + t] = v <= 0 ? 0 : v >= 6 ? 6 : v;
      }
    } else {
      for (let t = 0; t < T; t++) {
        const z = out[oBase + t]!;
        out[oBase + t] = z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
      }
    }
  }
}

/**
 * Exact 1:1 Int8-dequantized EchoDopplerNet forward pass on a `(128 × 64)` row-major `[bin][col]`
 * spectrogram in `[0, 1]` and exact known baseline fraction `baseFrac = vMax / (vMax - vMin)` in `[0, 1]`.
 * Returns a reusable `Float32Array(2 * 64)` scratch buffer (do not hold across subsequent calls):
 * `[0..63]` = normalized positive envelope `vPos / span`, `[64..127]` = normalized negative envelope `|vNeg| / span`.
 */
export function runEchoDopplerNet128x64(spec128x64: Float32Array, baseFrac: number): Float32Array {
  const H = DOPPLER_NET_BINS;
  const T = DOPPLER_NET_COLS;
  if (spec128x64.length < H * T) {
    throw new RangeError(`EchoDopplerNet expected ${H * T} floats, got ${spec128x64.length}`);
  }
  const net = getNet();
  const area = H * T;
  const bf = Math.max(0, Math.min(1, Number.isFinite(baseFrac) ? baseFrac : 0.5));
  for (let b = 0; b < H; b++) {
    const by01 = b / (H - 1);
    const by = by01 * 2 - 1;
    const rel = bf - by01;
    const row = b * T;
    for (let t = 0; t < T; t++) {
      const idx = row + t;
      const sv = spec128x64[idx]!;
      net.inp[idx] = Number.isFinite(sv) ? (sv <= 0 ? 0 : sv >= 1 ? 1 : sv) : 0;
      net.inp[area + idx] = by;
      net.inp[2 * area + idx] = rel;
    }
  }
  const L = net.layers;
  conv2dSpectral(net.inp, 128, T, L['f1']!, net.b1);
  conv2dSpectral(net.b1, 64, T, L['f2']!, net.b2);
  conv2dSpectral(net.b2, 32, T, L['f3']!, net.b3);
  conv2dSpectral(net.b3, 16, T, L['f4']!, net.b4);
  conv2dSpectral(net.b4, 8, T, L['f5']!, net.b5);
  conv2dSpectral(net.b5, 4, T, L['collapse']!, net.col);
  conv1dTemporal(net.col, T, L['t1']!, net.t1, 'relu6');
  conv1dTemporal(net.t1, T, L['t2']!, net.t2, 'relu6');
  conv1dTemporal(net.t2, T, L['t3']!, net.t3, 'relu6');
  conv1dTemporal(net.t3, T, L['head']!, net.out, 'sigmoid');
  return net.out;
}

/**
 * Predict noise-immune & valve-click-immune positive and negative spectral velocity envelopes (in m/s)
 * for any arbitrary column slice `[c0..c1]` (supporting circular wrap) of EchoTwin's 256-bin envelope strip.
 */
export function inferNeuralSpectralEnvelope(
  strip: Float32Array,
  cols: number,
  c0: number,
  colCount: number,
  wrapped: boolean,
  spectral: SpectralSettings,
): { posMps: Float32Array; negMps: Float32Array } {
  if (
    !Number.isFinite(colCount) ||
    !Number.isFinite(cols) ||
    !Number.isFinite(c0) ||
    colCount <= 0 ||
    cols <= 0
  ) {
    return { posMps: new Float32Array(0), negMps: new Float32Array(0) };
  }
  const safeCols = Math.trunc(cols);
  const safeCount = Math.trunc(colCount);
  const safeC0 = Math.trunc(c0);
  const { vMin, vMax } = spectralRange(spectral);
  const span = Math.max(1e-4, vMax - vMin);
  const baseFrac = vMax / span;
  const H = DOPPLER_NET_BINS;
  const T = DOPPLER_NET_COLS;
  const grid = new Float32Array(H * T);

  const colAt = (k: number) =>
    wrapped
      ? (((safeC0 + k) % safeCols) + safeCols) % safeCols
      : Math.min(safeCols - 1, Math.max(0, safeC0 + k));
  for (let tc = 0; tc < T; tc++) {
    const srcK = safeCount <= 1 ? 0 : Math.min(safeCount - 1, Math.round((tc / (T - 1)) * (safeCount - 1)));
    const col = colAt(srcK);
    const base = col * SPECTRAL_BINS;
    for (let b = 0; b < H; b++) {
      const a = strip[base + b * 2] ?? 0;
      const bVal = strip[base + b * 2 + 1] ?? 0;
      const v = Math.max(Number.isFinite(a) ? a : 0, Number.isFinite(bVal) ? bVal : 0);
      grid[b * T + tc] = v <= 0 ? 0 : v >= 1 ? 1 : v;
    }
  }

  const raw = runEchoDopplerNet128x64(grid, baseFrac);
  const posMps = new Float32Array(safeCount);
  const negMps = new Float32Array(safeCount);
  const wf = spectral.wallFilterMps;

  for (let i = 0; i < safeCount; i++) {
    const ft = safeCount <= 1 ? 0 : (i / (safeCount - 1)) * (T - 1);
    const t0 = Math.floor(ft);
    const t1 = Math.min(T - 1, t0 + 1);
    const wt = ft - t0;
    const pNorm = raw[t0]! * (1 - wt) + raw[t1]! * wt;
    const nNorm = raw[T + t0]! * (1 - wt) + raw[T + t1]! * wt;
    const vp = pNorm > 0.014 ? pNorm * span : 0;
    const vn = nNorm > 0.014 ? nNorm * span : 0;
    posMps[i] = vp > wf && vMax > 0 ? Math.min(vMax, vp) : 0;
    negMps[i] = vn > wf && vMin < 0 ? -Math.min(-vMin, vn) : 0;
  }
  return { posMps, negMps };
}
