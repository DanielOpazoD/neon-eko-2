import type { SectorCropBox } from '@/simulator/ai/mobileEchoUnet';
import { PLAX_KEYPOINT_HEAD_V4_INT8 } from './plaxKeypointWeights';

const H = 32;
const W = 32;
const HW = H * W;
const FEAT_C = 104; // u2 (48ch) + s2 (56ch) from frozen MobileEchoUNet v3.1

export interface PlaxCaliperLine {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  cm: number;
}

export interface AiPlaxKeypoints {
  /** All 8 keypoints in display canvas pixel coordinates. */
  ptsPx: { x: number; y: number }[];
  /** Group visibility probabilities in [0, 1]: [lvTransect, lvot, aoRoot]. */
  visProb: [number, number, number];
  ivsd: PlaxCaliperLine | null;
  lvedd: PlaxCaliperLine | null;
  lvpwd: PlaxCaliperLine | null;
  lvot: PlaxCaliperLine | null;
  aoRoot: PlaxCaliperLine | null;
}

interface DecodedHeadLayer {
  w: Float32Array;
  b: Float32Array;
  cOut: number;
  cIn: number;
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

function decodeLayer(spec: {
  readonly kind: string;
  readonly cOut: number;
  readonly cIn: number;
  readonly k?: number;
  readonly d?: number;
  readonly wB64: string;
  readonly wScales: readonly number[];
  readonly bias: readonly number[];
}): DecodedHeadLayer {
  const k = spec.k ?? 1;
  const d = spec.d ?? 1;
  const raw = decodeBase64Bytes(spec.wB64);
  const q = new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const perOut = spec.kind === 'linear' ? spec.cIn : spec.cIn * k * k;
  const w = new Float32Array(spec.cOut * perOut);
  for (let co = 0; co < spec.cOut; co++) {
    const sc = spec.wScales[co]!;
    const base = co * perOut;
    for (let i = 0; i < perOut; i++) w[base + i] = q[base + i]! * sc;
  }
  return { w, b: Float32Array.from(spec.bias), cOut: spec.cOut, cIn: spec.cIn, k, d };
}

interface CompiledPlaxHead {
  c1: DecodedHeadLayer;
  c2: DecodedHeadLayer;
  c3: DecodedHeadLayer;
  hm: DecodedHeadLayer;
  vis: DecodedHeadLayer;
  inBuf: Float32Array;
  h1: Float32Array;
  h2: Float32Array;
  h3: Float32Array;
  hmOut: Float32Array;
  gap: Float32Array;
  cx: Float32Array;
  cy: Float32Array;
  gx: Float32Array;
  gy: Float32Array;
}

let cachedHead: CompiledPlaxHead | null = null;

function getHead(): CompiledPlaxHead {
  if (cachedHead) return cachedHead;
  const L = PLAX_KEYPOINT_HEAD_V4_INT8.layers;
  const cx = new Float32Array(HW);
  const cy = new Float32Array(HW);
  const gx = new Float32Array(HW);
  const gy = new Float32Array(HW);
  for (let y = 0; y < H; y++) {
    const ny = -1 + (2 * y) / (H - 1);
    const py = (y + 0.5) / H;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      cx[idx] = -1 + (2 * x) / (W - 1);
      cy[idx] = ny;
      gx[idx] = (x + 0.5) / W;
      gy[idx] = py;
    }
  }
  cachedHead = {
    c1: decodeLayer(L.c1),
    c2: decodeLayer(L.c2),
    c3: decodeLayer(L.c3),
    hm: decodeLayer(L.hm_head),
    vis: decodeLayer(L.vis_fc),
    inBuf: new Float32Array((FEAT_C + 2) * HW),
    h1: new Float32Array(48 * HW),
    h2: new Float32Array(48 * HW),
    h3: new Float32Array(32 * HW),
    hmOut: new Float32Array(8 * HW),
    gap: new Float32Array(32),
    cx,
    cy,
    gx,
    gy,
  };
  return cachedHead;
}

function conv2d32(x: Float32Array, layer: DecodedHeadLayer, out: Float32Array, relu6: boolean): void {
  const { w, b, cOut, cIn, k, d } = layer;
  if (k === 1) {
    for (let co = 0; co < cOut; co++) {
      const oBase = co * HW;
      const wBase = co * cIn;
      out.fill(b[co]!, oBase, oBase + HW);
      for (let ci = 0; ci < cIn; ci++) {
        const wv = w[wBase + ci]!;
        if (wv === 0) continue;
        const iBase = ci * HW;
        for (let i = 0; i < HW; i++) out[oBase + i] = out[oBase + i]! + x[iBase + i]! * wv;
      }
      if (relu6) {
        for (let i = 0; i < HW; i++) {
          const v = out[oBase + i]!;
          out[oBase + i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
        }
      }
    }
    return;
  }
  const perOut = cIn * 9;
  for (let co = 0; co < cOut; co++) {
    const oBase = co * HW;
    const wCo = co * perOut;
    out.fill(b[co]!, oBase, oBase + HW);
    for (let ci = 0; ci < cIn; ci++) {
      const iBase = ci * HW;
      const wCi = wCo + ci * 9;
      const w00 = w[wCi]!, w01 = w[wCi + 1]!, w02 = w[wCi + 2]!;
      const w10 = w[wCi + 3]!, w11 = w[wCi + 4]!, w12 = w[wCi + 5]!;
      const w20 = w[wCi + 6]!, w21 = w[wCi + 7]!, w22 = w[wCi + 8]!;
      for (let oy = d; oy < H - d; oy++) {
        const r0 = iBase + (oy - d) * W;
        const r1 = iBase + oy * W;
        const r2 = iBase + (oy + d) * W;
        const oRow = oBase + oy * W;
        for (let ox = d; ox < W - d; ox++) {
          out[oRow + ox] =
            out[oRow + ox]! +
            x[r0 + ox - d]! * w00 + x[r0 + ox]! * w01 + x[r0 + ox + d]! * w02 +
            x[r1 + ox - d]! * w10 + x[r1 + ox]! * w11 + x[r1 + ox + d]! * w12 +
            x[r2 + ox - d]! * w20 + x[r2 + ox]! * w21 + x[r2 + ox + d]! * w22;
        }
      }
      for (let oy = 0; oy < H; oy++) {
        const isBorderY = oy < d || oy >= H - d;
        const y0 = oy - d, y2 = oy + d;
        const r0 = iBase + y0 * W, r1 = iBase + oy * W, r2 = iBase + y2 * W;
        const oRow = oBase + oy * W;
        for (let ox = 0; ox < W; ox++) {
          if (!isBorderY && ox >= d && ox < W - d) {
            ox = W - d - 1;
            continue;
          }
          const x0 = ox - d, x2 = ox + d;
          let s = x[r1 + ox]! * w11;
          if (x0 >= 0) s += x[r1 + x0]! * w10;
          if (x2 < W) s += x[r1 + x2]! * w12;
          if (y0 >= 0) {
            s += x[r0 + ox]! * w01;
            if (x0 >= 0) s += x[r0 + x0]! * w00;
            if (x2 < W) s += x[r0 + x2]! * w02;
          }
          if (y2 < H) {
            s += x[r2 + ox]! * w21;
            if (x0 >= 0) s += x[r2 + x0]! * w20;
            if (x2 < W) s += x[r2 + x2]! * w22;
          }
          out[oRow + ox] = out[oRow + ox]! + s;
        }
      }
    }
    if (relu6) {
      for (let i = 0; i < HW; i++) {
        const v = out[oBase + i]!;
        out[oBase + i] = v <= 0 ? 0 : v >= 6 ? 6 : v;
      }
    }
  }
}

/**
 * Raw Int8 PLAX Keypoint Head forward pass on concatenated `cat([u2(48), s2(56)])` `(104 × 32 × 32)`.
 * Returns 16 normalized `[x0, y0, ..., x7, y7]` coordinates in `[0, 1]` and 3 raw visibility logits.
 */
export function runPlaxKeypointHeadRaw(feat104: Float32Array): {
  coords: Float32Array;
  visLogits: Float32Array;
} {
  if (feat104.length < FEAT_C * HW) {
    throw new RangeError(`PlaxKeypointHead expected ${FEAT_C * HW} floats, got ${feat104.length}`);
  }
  const hd = getHead();
  if (feat104 !== hd.inBuf) {
    hd.inBuf.set(feat104.subarray(0, FEAT_C * HW), 0);
  }
  hd.inBuf.set(hd.cx, FEAT_C * HW);
  hd.inBuf.set(hd.cy, (FEAT_C + 1) * HW);

  conv2d32(hd.inBuf, hd.c1, hd.h1, true);
  conv2d32(hd.h1, hd.c2, hd.h2, true);
  conv2d32(hd.h2, hd.c3, hd.h3, true);
  conv2d32(hd.h3, hd.hm, hd.hmOut, false);

  // 2D spatial soft-argmax on 8 heatmaps (32x32)
  const coords = new Float32Array(16);
  for (let k = 0; k < 8; k++) {
    const base = k * HW;
    let mx = -Infinity;
    for (let i = 0; i < HW; i++) {
      const v = hd.hmOut[base + i]!;
      if (v > mx) mx = v;
    }
    let expSum = 0;
    let sx = 0;
    let sy = 0;
    for (let i = 0; i < HW; i++) {
      const e = Math.exp(hd.hmOut[base + i]! - mx);
      expSum += e;
      sx += e * hd.gx[i]!;
      sy += e * hd.gy[i]!;
    }
    const inv = expSum > 0 ? 1 / expSum : 0;
    coords[k * 2] = sx * inv;
    coords[k * 2 + 1] = sy * inv;
  }

  // Visibility head: GAP(h3) -> Linear(32 -> 3)
  const invHW = 1 / HW;
  for (let c = 0; c < 32; c++) {
    const base = c * HW;
    let sum = 0;
    for (let i = 0; i < HW; i++) sum += hd.h3[base + i]!;
    hd.gap[c] = sum * invHW;
  }
  const visLogits = new Float32Array(3);
  for (let co = 0; co < 3; co++) {
    let acc = hd.vis.b[co]!;
    const wRow = co * 32;
    for (let ci = 0; ci < 32; ci++) acc += hd.gap[ci]! * hd.vis.w[wRow + ci]!;
    visLogits[co] = acc;
  }
  return { coords, visLogits };
}

function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

/**
 * Predict pixel-only PLAX ASE calipers (`IVSd`, `LVEDD`, `LVPWd`, `LVOT`, `Ao Root`) directly from
 * the frozen `MobileEchoUNet v3.1` 32×32 feature maps `u2` (48ch) & `s2` (56ch).
 * Runs in <1.5 ms strictly on PLAX frames; zero ground-truth access.
 */
export function predictPlaxKeypointsFromFeatures(
  u2: Float32Array,
  s2: Float32Array,
  crop: SectorCropBox,
  pxPerCm: number,
  invertLR = false,
): AiPlaxKeypoints | null {
  if (!Number.isFinite(pxPerCm) || pxPerCm <= 1) return null;
  const hd = getHead();
  // Assemble cat([u2(48), s2(56)]) directly into scratch buffer
  hd.inBuf.set(u2.subarray(0, 48 * HW), 0);
  hd.inBuf.set(s2.subarray(0, 56 * HW), 48 * HW);
  const { coords, visLogits } = runPlaxKeypointHeadRaw(hd.inBuf);
  const visProb: [number, number, number] = [
    sigmoid(visLogits[0]!),
    sigmoid(visLogits[1]!),
    sigmoid(visLogits[2]!),
  ];
  const ptsPx: { x: number; y: number }[] = [];
  for (let k = 0; k < 8; k++) {
    const nx = invertLR ? 1 - coords[k * 2]! : coords[k * 2]!;
    const ny = coords[k * 2 + 1]!;
    ptsPx.push({ x: crop.sx + nx * crop.sw, y: crop.sy + ny * crop.sh });
  }
  const mkLine = (i0: number, i1: number, ok: boolean, minCm: number, maxCm: number): PlaxCaliperLine | null => {
    if (!ok) return null;
    const a = ptsPx[i0]!;
    const b = ptsPx[i1]!;
    const cm = Math.hypot(b.x - a.x, b.y - a.y) / pxPerCm;
    if (!Number.isFinite(cm) || cm < minCm || cm > maxCm) return null;
    return { ax: a.x, ay: a.y, bx: b.x, by: b.y, cm };
  };
  const lvOk = visProb[0] >= 0.5;
  const lvotOk = visProb[1] >= 0.5;
  const aoOk = visProb[2] >= 0.5;
  return {
    ptsPx,
    visProb,
    ivsd: mkLine(0, 1, lvOk, 0.35, 3.6),
    lvedd: mkLine(1, 2, lvOk, 2.0, 9.5),
    lvpwd: mkLine(2, 3, lvOk, 0.35, 3.2),
    lvot: mkLine(4, 5, lvotOk, 1.1, 3.8),
    aoRoot: mkLine(6, 7, aoOk, 1.8, 6.5),
  };
}

/** Pixel-only rolling PLAX beat summary retaining end-diastolic (TD) SIV/VI/PP/Ao together and mid-systolic (MS) LVOT. */
export interface AiPlaxBeatSummary {
  phaseTag: 'TD' | 'live';
  ivsdCm: number | null;
  lveddCm: number | null;
  lvpwdCm: number | null;
  aoRootCm: number | null;
  lvotCm: number | null;
  lvotPhaseTag: 'MS' | 'live' | null;
  sampleCount: number;
}

interface PlaxSample {
  timeS: number;
  ivsdCm: number | null;
  lveddCm: number | null;
  lvpwdCm: number | null;
  aoRootCm: number | null;
  lvotCm: number | null;
  lvotVis: number;
  sysPhase01: number | null;
}

const PLAX_WINDOW_S = 2.4;

function median3(a: number, b: number, c: number): number {
  if (a > b) {
    if (b > c) return b;
    return a > c ? c : a;
  }
  if (a > c) return a;
  return b > c ? c : b;
}

/**
 * Strictly pixel-only 2.4 s PLAX beat tracker:
 *  - Detects end-diastole (TD) from the 3-sample moving median peak of pixel-measured LVEDD
 *    (using MobileEchoUNet's pixel-only `systolicPhase01` strictly as a soft tiebreaker so
 *    dilated low-EF hearts like HFrEF still lock reliably onto TD!).
 *  - Retains SIV, DTDVI, PP, and Ao root together from the SAME end-diastolic frame.
 *  - Retains TSVI independently near mid-systole (LVEDD nadir / higher `systolicPhase01`), per ASE/protocol.ts.
 *  - Zero access to `hud.phase`, `truth`, or `beatIndex`.
 */
export class AiPlaxBeatTracker {
  private ctxKey = '';
  private samples: PlaxSample[] = [];
  private cached: AiPlaxBeatSummary | null = null;

  reset(): void {
    this.ctxKey = '';
    this.samples = [];
    this.cached = null;
  }

  summary(ctxKey: string): AiPlaxBeatSummary | null {
    return ctxKey === this.ctxKey ? this.cached : null;
  }

  push(
    ctxKey: string,
    timeS: number,
    kp: AiPlaxKeypoints | null,
    sysPhase01: number | null = null,
  ): AiPlaxBeatSummary | null {
    if (ctxKey !== this.ctxKey) {
      this.ctxKey = ctxKey;
      this.samples = [];
      this.cached = null;
    }
    if (!Number.isFinite(timeS)) return this.cached;
    // Prune older than 2.4 s or backwards time jumps
    const cutoff = timeS - PLAX_WINDOW_S;
    if (this.samples.length > 0 && timeS < this.samples[this.samples.length - 1]!.timeS - 0.5) {
      this.samples = [];
    } else {
      while (this.samples.length > 0 && this.samples[0]!.timeS < cutoff) {
        this.samples.shift();
      }
    }

    if (kp && (kp.lvedd || kp.ivsd || kp.lvpwd || kp.aoRoot || kp.lvot)) {
      this.samples.push({
        timeS,
        ivsdCm: kp.ivsd?.cm ?? null,
        lveddCm: kp.lvedd?.cm ?? null,
        lvpwdCm: kp.lvpwd?.cm ?? null,
        aoRootCm: kp.aoRoot?.cm ?? null,
        lvotCm: kp.lvot?.cm ?? null,
        lvotVis: kp.visProb[1] ?? 0,
        sysPhase01:
          sysPhase01 !== null && Number.isFinite(sysPhase01)
            ? Math.max(0, Math.min(1, sysPhase01))
            : null,
      });
    }

    if (this.samples.length === 0) {
      this.cached = null;
      return null;
    }

    const lvSamples = this.samples.filter((s) => s.lveddCm !== null);
    const spanS =
      lvSamples.length >= 2
        ? lvSamples[lvSamples.length - 1]!.timeS - lvSamples[0]!.timeS
        : 0;

    if (lvSamples.length < 4) {
      const last = this.samples[this.samples.length - 1]!;
      this.cached = {
        phaseTag: 'live',
        ivsdCm: last.ivsdCm,
        lveddCm: last.lveddCm,
        lvpwdCm: last.lvpwdCm,
        aoRootCm: last.aoRootCm,
        lvotCm: last.lvotCm,
        lvotPhaseTag: last.lvotCm !== null ? 'live' : null,
        sampleCount: this.samples.length,
      };
      return this.cached;
    }

    // 3-sample moving median of LVEDD across rolling buffer
    const med: number[] = new Array(lvSamples.length);
    for (let i = 0; i < lvSamples.length; i++) {
      const a = lvSamples[Math.max(0, i - 1)]!.lveddCm!;
      const b = lvSamples[i]!.lveddCm!;
      const c = lvSamples[Math.min(lvSamples.length - 1, i + 1)]!.lveddCm!;
      med[i] = median3(a, b, c);
    }

    let maxMed = -Infinity;
    let minMed = Infinity;
    for (let i = 0; i < med.length; i++) {
      if (med[i]! > maxMed) maxMed = med[i]!;
      if (med[i]! < minMed) minMed = med[i]!;
    }
    const excursionCm = maxMed - minMed;
    const lockedTd = (excursionCm >= 0.20 && lvSamples.length >= 5) || (spanS >= 0.85 && lvSamples.length >= 7);

    if (!lockedTd) {
      const last = this.samples[this.samples.length - 1]!;
      this.cached = {
        phaseTag: 'live',
        ivsdCm: last.ivsdCm,
        lveddCm: last.lveddCm,
        lvpwdCm: last.lvpwdCm,
        aoRootCm: last.aoRootCm,
        lvotCm: last.lvotCm,
        lvotPhaseTag: last.lvotCm !== null ? 'live' : null,
        sampleCount: this.samples.length,
      };
      return this.cached;
    }

    // Choose best TD frame near the moving-median LVEDD maximum (prefer reproducible local peak + lower sysPhase01 tiebreaker)
    let bestTdIdx = 0;
    let bestTdScore = -Infinity;
    for (let i = 0; i < lvSamples.length; i++) {
      const s = lvSamples[i]!;
      if (med[i]! < maxMed - 0.18) continue;
      const isLocalPeak =
        i > 0 &&
        i < lvSamples.length - 1 &&
        med[i]! >= med[i - 1]! - 0.02 &&
        med[i]! >= med[i + 1]! - 0.02;
      const hasFullTriad = s.ivsdCm !== null && s.lvpwdCm !== null ? 0.08 : 0;
      const hasAo = s.aoRootCm !== null ? 0.04 : 0;
      const phaseBonus = s.sysPhase01 !== null ? (1 - s.sysPhase01) * 0.08 : 0;
      const recencyBonus = (i / Math.max(1, lvSamples.length - 1)) * 0.03;
      const score = med[i]! + (isLocalPeak ? 0.06 : 0) + hasFullTriad + hasAo + phaseBonus + recencyBonus;
      if (score > bestTdScore) {
        bestTdScore = score;
        bestTdIdx = i;
      }
    }
    const tdFrame = lvSamples[bestTdIdx]!;

    // Strictly simultaneous TD quartet (SIV, VI, PP, Ao) from the exact same end-diastolic frame (never borrowed across time!)
    const aoRootCm = tdFrame.aoRootCm;

    // Independently retain LVOT at true mid-systole (MS) per ASE 2015: open aortic leaflets during active LV
    // ejection (contraction descending between TD and ES), explicitly avoiding late end-systolic min-LV nadir!
    let msLvotCm: number | null = null;
    let bestMsScore = -Infinity;
    for (let i = 0; i < lvSamples.length; i++) {
      const s = lvSamples[i]!;
      if (s.lvotCm === null || s.lvotVis < 0.55) continue;
      const fracFromMin = excursionCm >= 0.20 ? (med[i]! - minMed) / excursionCm : 0.5;
      // Mid-systolic ejection sits in the active descending contraction phase (not at TD peak >= 0.94 and not at ES nadir <= 0.08)
      const isDescending =
        (i > 0 && med[i]! <= med[i - 1]! + 0.02) &&
        (i < lvSamples.length - 1 ? med[i + 1]! <= med[i]! + 0.04 : true);
      const inMidBand = excursionCm < 0.20 || (fracFromMin >= 0.12 && fracFromMin <= 0.88);
      if (excursionCm >= 0.20 && !inMidBand && !isDescending) continue;
      // Peak around ~55% excursion (mid-systolic open leaflets, phase ~0.18..0.30) + high neural open-leaflet visibility + widest open lumen
      const midCenterScore = 1.0 - Math.abs(fracFromMin - 0.55);
      const descBonus = isDescending ? 0.35 : 0;
      const visScore = s.lvotVis * 0.6;
      // Avoid late end-systole (sysPhase01 > 0.72) when mid-systolic frames (0.15..0.55) are present
      const sysPenalty = s.sysPhase01 !== null && s.sysPhase01 > 0.72 ? -0.35 : 0;
      const lumenBonus = Math.min(0.3, s.lvotCm * 0.08);
      const score = midCenterScore * 0.45 + descBonus + visScore + sysPenalty + lumenBonus;
      if (score > bestMsScore) {
        bestMsScore = score;
        msLvotCm = s.lvotCm;
      }
    }
    let lvotPhaseTag: 'MS' | 'live' | null = msLvotCm !== null ? 'MS' : null;
    if (msLvotCm === null) {
      for (let i = this.samples.length - 1; i >= 0; i--) {
        if (this.samples[i]!.lvotCm !== null) {
          msLvotCm = this.samples[i]!.lvotCm;
          lvotPhaseTag = 'live';
          break;
        }
      }
    }

    this.cached = {
      phaseTag: 'TD',
      ivsdCm: tdFrame.ivsdCm,
      lveddCm: tdFrame.lveddCm,
      lvpwdCm: tdFrame.lvpwdCm,
      aoRootCm,
      lvotCm: msLvotCm,
      lvotPhaseTag,
      sampleCount: this.samples.length,
    };
    return this.cached;
  }
}
