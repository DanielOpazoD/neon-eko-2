import { SPEED_OF_SOUND_MPS } from '@/core/units';
import {
  CLICK_LEVEL,
  CLICK_SPREAD,
  ENVELOPE_EXPONENT,
  envelopeFullPowerFactor,
  envelopeGain,
  envelopeNoiseCeiling,
  SPECTRAL_BINS,
  SPECTRAL_NOISE,
} from '../spectral/spectrum';

/** FFT length for Stereo Overlap-Add complex IFFT synthesis (5.33 ms hop at 48 kHz). */
export const DOPPLER_FFT_SIZE = 1024;
/** Hop size (75% overlap, 4x COLA) = 256 samples (~5.333 ms at 48 kHz). */
export const DOPPLER_HOP_SIZE = 256;
/** Registered AudioWorkletProcessor name. */
export const DOPPLER_WORKLET_PROCESSOR_NAME = 'echotwin-doppler-processor';

/** Equal-power clinical bedside stereo blend (0.98² + 0.20² ≈ 1.00). */
export const WORKLET_STEREO_PRIMARY = 0.98;
export const WORKLET_STEREO_CROSSFEED = 0.2;
/** Gain scaling for deterministic directional valve clicks (bypasses flow wall filter). */
export const WORKLET_CLICK_GAIN = 0.34;

const AUDIO_MAX_HZ = 11500;
const AUDIO_COMPRESS_KNEE_HZ = 7500;
const HISS_POWER = 0.05;
const NOISE_MEAN = SPECTRAL_NOISE / 2;
const MAX_CLICK_VOICES = 8;
const MAX_QUEUED_COLS = 8;

export interface WorkletClickEvent {
  /** Sub-frame offset in seconds from the start of the frame burst. */
  offsetS: number;
  /** Pre-scaled click transient amplitude level (0..1, from `weightToClickLevel`). */
  level: number;
  /** Signed physical direction (-1..+1, +1 = toward probe / Left, -1 = away / Right). */
  direction: number;
}

export interface WorkletBatchPayload {
  type: 'batch';
  columns: Float32Array;
  columnCount: number;
  columnClickWeights: Float32Array;
  burstDurationS: number;
  vMin: number;
  vMax: number;
  f0Hz: number;
  aliasing: boolean;
  prfHz?: number;
  wallFilterMps: number;
  signalPower: number;
  gainDb: number;
  tissue: boolean;
  invert: boolean;
  modality: 'pw' | 'cw' | 'tdi';
  clicks: WorkletClickEvent[];
  reset?: boolean;
}

export interface WorkletControlPayload {
  type: 'silence' | 'stop' | 'resume';
}

export type WorkletMessage = WorkletBatchPayload | WorkletControlPayload;

export interface WorkletFftTables {
  bitRev: Uint16Array;
  cosTable: Float32Array;
  sinTable: Float32Array;
  sqrtHann: Float32Array;
}

/**
 * Builds bit-reversal, twiddle, and power-normalized periodic sqrt(Hann) COLA tables for N = 1024.
 * With 75% overlap (hop = N/4), sum_{m=0..3} sqrtHann[n + m*hop]^2 === 1.0 exactly for every sample,
 * giving zero hop-rate amplitude ripple for stochastic OLA synthesis.
 */
export function buildWorkletFftTables(n = DOPPLER_FFT_SIZE): WorkletFftTables {
  const bits = Math.round(Math.log2(n));
  const bitRev = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }
  const half = n >> 1;
  const cosTable = new Float32Array(half);
  const sinTable = new Float32Array(half);
  for (let k = 0; k < half; k++) {
    const a = (2 * Math.PI * k) / n;
    cosTable[k] = Math.cos(a);
    sinTable[k] = Math.sin(a);
  }
  const sqrtHann = new Float32Array(n);
  const invSqrt2 = Math.SQRT1_2;
  for (let i = 0; i < n; i++) {
    const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / n));
    sqrtHann[i] = Math.sqrt(Math.max(0, hann)) * invSqrt2;
  }
  return { bitRev, cosTable, sinTable, sqrtHann };
}

/**
 * In-place radix-2 Cooley-Tukey Complex IFFT: x[n] = (1/N) * sum_k X[k] * exp(+j 2*pi*k*n/N).
 * When X[k] = X_L[k] + j*X_R[k] with conjugate-symmetric X_L and X_R, `re` receives pure real L[n]
 * and `im` receives pure real R[n] in a single transform with exact Parseval conservation.
 */
export function radix2Ifft(
  re: Float32Array,
  im: Float32Array,
  tables: WorkletFftTables,
): void {
  const n = re.length;
  const { bitRev, cosTable, sinTable } = tables;
  for (let i = 0; i < n; i++) {
    const j = bitRev[i]!;
    if (i < j) {
      const tr = re[i]!;
      re[i] = re[j]!;
      re[j] = tr;
      const ti = im[i]!;
      im[i] = im[j]!;
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const step = n / len;
    for (let i = 0; i < n; i += len) {
      for (let j = 0; j < half; j++) {
        const tw = j * step;
        const wr = cosTable[tw]!;
        const wi = sinTable[tw]!;
        const a = i + j;
        const b = a + half;
        const br = re[b]!;
        const bi = im[b]!;
        const tr = br * wr - bi * wi;
        const ti = br * wi + bi * wr;
        const ar = re[a]!;
        const ai = im[a]!;
        re[a] = ar + tr;
        im[a] = ai + ti;
        re[b] = ar - tr;
        im[b] = ai - ti;
      }
    }
  }
  const invN = 1 / n;
  for (let i = 0; i < n; i++) {
    re[i] = re[i]! * invN;
    im[i] = im[i]! * invN;
  }
}

/** Smooth frequency mapping with soft high-frequency compression above 7.5 kHz and mode-specific floor. */
export function mapWorkletAudibleHz(rawHz: number, maxHz: number, minHz: number): number {
  const absHz = Math.max(0, rawHz);
  if (absHz <= AUDIO_COMPRESS_KNEE_HZ) return Math.max(minHz, Math.min(maxHz, absHz));
  const excess = absHz - AUDIO_COMPRESS_KNEE_HZ;
  const headroom = Math.max(200, maxHz - AUDIO_COMPRESS_KNEE_HZ);
  const compressed = AUDIO_COMPRESS_KNEE_HZ + headroom * (1 - Math.exp(-excess / headroom));
  return Math.max(minHz, Math.min(maxHz, compressed));
}

/**
 * Mode-specific spectral voicing power response H²(f) applied to the flow spectrum (bypassed by clicks):
 * - TDI (`tissue: true`): passes down to 25 Hz (matching 1 cm/s = 32 Hz TDI wall filter), adds subtle
 *   50–250 Hz myocardial bass warmth, and rolls off softly above ~1.3 kHz for a warm myocardial thump.
 * - Blood PW/CW (`tissue: false`): 5th-order Butterworth high-pass wall filter tracking
 *   `f_wf = 2 * f0 * wallFilterMps / c` plus gentle bedside speaker rolloff above 5.5 kHz.
 */
export function workletFlowVoicingPower(
  freqHz: number,
  tissue: boolean,
  wallFilterHz: number,
  aliasingIntensity: number,
  ceilingHz: number,
): number {
  if (!(freqHz > 0)) return 0;
  if (tissue) {
    const fcHp = Math.max(25, wallFilterHz);
    const rHp = freqHz / fcHp;
    const rHp2 = rHp * rHp;
    const rHp4 = rHp2 * rHp2;
    const rHp8 = rHp4 * rHp4;
    const hp = rHp8 / (1 + rHp8);
    // Warm 1.3 kHz 2nd-order Butterworth LP
    const rLp = freqHz / 1300;
    const rLp2 = rLp * rLp;
    const lp = 1 / (1 + rLp2 * rLp2);
    // Subtle myocardial bass body around 50–250 Hz (~+2.2 dB power peak at 115 Hz)
    const logOff = Math.log(Math.max(20, freqHz) / 115) / 0.65;
    const body = 1 + 0.65 * Math.exp(-0.5 * logOff * logOff);
    return hp * lp * body;
  }
  // 5th-order smooth Butterworth high-pass wall filter: (f/fc)^10 / (1 + (f/fc)^10)
  const fcWf = Math.max(55, wallFilterHz);
  const r = freqHz / fcWf;
  const r2 = r * r;
  const r5 = r2 * r2 * r;
  const r10 = r5 * r5;
  const hp = r10 / (1 + r10);
  // Gentle bedside-speaker rolloff above 5.5 kHz (2nd-order Butterworth power)
  const rSpk = freqHz / 5500;
  const rSpk2 = rSpk * rSpk;
  const spkLp = 1 / (1 + rSpk2 * rSpk2);
  // Crisp Nyquist edge presence when PW aliasing wrap is active
  let aliasSheen = 1;
  if (aliasingIntensity > 0.25 && ceilingHz > 400) {
    const blend = Math.min(1, (aliasingIntensity - 0.25) / 0.75);
    const topFrac = Math.max(0, (freqHz - ceilingHz * 0.72) / Math.max(100, ceilingHz * 0.28));
    aliasSheen = 1 + 0.35 * blend * Math.min(1, topFrac);
  }
  return hp * spkLp * aliasSheen;
}

/** Deterministic damped dual-component cardiac valve click waveform at age `tS` seconds. */
export function synthesizeValveClickSample(tS: number, direction: number): number {
  if (tS < 0 || tS > 0.085) return 0;
  const dir = Math.max(-1, Math.min(1, direction));
  // Smooth 0.35 ms attack prevents single-sample DC step while staying razor-sharp
  const attack = tS < 0.00035 ? 0.5 - 0.5 * Math.cos((Math.PI * tS) / 0.00035) : 1;
  // Deterministic 154–172 Hz annular thump (~14 ms decay, zero random phase dropout)
  const thumpHz = 163 + 8 * dir;
  const thump = Math.sin(2 * Math.PI * thumpHz * tS) * Math.exp(-tS / 0.014);
  // Deterministic 980–1450 Hz fibrous leaflet closure/opening snap (~4 ms decay)
  const snapHz = 1140 + 160 * dir;
  const snap =
    (0.65 * Math.sin(2 * Math.PI * snapHz * tS) +
      0.35 * Math.sin(2 * Math.PI * (snapHz * 1.26) * tS)) *
    Math.exp(-tS / 0.004);
  return attack * (0.68 * thump + 0.52 * snap);
}

/** Equal-power subtle directional panning (±30% by physical direction -1..+1, +1 = toward probe = Left). */
export function valveClickStereoPan(direction: number): { panL: number; panR: number } {
  const d = Math.max(-1, Math.min(1, Number.isFinite(direction) ? direction : 0));
  const bias = 0.3 * d;
  return {
    panL: Math.sqrt(0.5 * (1 + bias)),
    panR: Math.sqrt(0.5 * (1 - bias)),
  };
}

/** Equal-power stereo crossfeed coefficients; tightens stereo contrast under strong PW aliasing wrap. */
export function stereoCrossfeedGains(aliasingIntensity: number): { primary: number; crossfeed: number } {
  if (aliasingIntensity <= 0.25) {
    return { primary: WORKLET_STEREO_PRIMARY, crossfeed: WORKLET_STEREO_CROSSFEED };
  }
  const blend = Math.min(1, (aliasingIntensity - 0.25) / 0.75);
  const crossfeed = WORKLET_STEREO_CROSSFEED - 0.14 * blend;
  const primary = Math.sqrt(Math.max(0, 1 - crossfeed * crossfeed));
  return { primary, crossfeed };
}

/** Bilateral click pedestal stripping for a single 256-bin envelope column before flow FFT deposit. */
function stripColumnClickPedestal(
  col: ArrayLike<number>,
  offset: number,
  nBins: number,
  vMax: number,
  span: number,
  wfMps: number,
  gainDb: number,
  clickWeight: number,
  out: Float32Array,
): Float32Array {
  for (let b = 0; b < nBins; b++) out[b] = col[offset + b] ?? 0;
  if (!(clickWeight > 0) || !(span > 0)) return out;
  const scaleMps = span / 2;
  const invSigma = 1 / Math.max(1e-4, CLICK_SPREAD * scaleMps);
  const invExp = 1 / ENVELOPE_EXPONENT;
  const envG = envelopeGain({ gainDb });
  const maxPedestal = clickWeight * CLICK_LEVEL * envG;
  if (!(maxPedestal > 1e-4)) return out;
  const noiseLinear = SPECTRAL_NOISE * envG;
  const posRatios: number[] = [];
  const negRatios: number[] = [];
  let posEligible = 0;
  let negEligible = 0;
  let posSat = 0;
  let negSat = 0;
  let posCoreTotal = 0;
  let negCoreTotal = 0;
  let posCoreAbove = 0;
  let negCoreAbove = 0;
  for (let b = 0; b < nBins; b++) {
    const v = vMax - ((b + 0.5) / nBins) * span;
    if (Math.abs(v) < wfMps) continue;
    const g = Math.exp(-0.5 * (v * invSigma) ** 2);
    if (g < 0.3) continue;
    const isPos = v > 0;
    const isCore = g >= 0.55;
    if (isPos) {
      posEligible++;
      if (isCore) posCoreTotal++;
    } else {
      negEligible++;
      if (isCore) negCoreTotal++;
    }
    const amp = out[b]!;
    if (amp >= 0.999) {
      if (isPos) {
        posSat++;
        if (isCore) posCoreAbove++;
      } else {
        negSat++;
        if (isCore) negCoreAbove++;
      }
      continue;
    }
    const y = amp > 0 ? Math.pow(amp, invExp) : 0;
    if (y > noiseLinear && isCore) {
      if (isPos) posCoreAbove++;
      else negCoreAbove++;
    }
    const ratio = (y - 0.5 * noiseLinear) / g;
    if (isPos) posRatios.push(ratio);
    else negRatios.push(ratio);
  }
  if (posEligible === 0 || negEligible === 0) return out;
  if ((posCoreTotal > 0 && posCoreAbove === 0) || (negCoreTotal > 0 && negCoreAbove === 0)) {
    return out;
  }
  const sideEst = (ratios: number[], eligible: number, sat: number): number => {
    if (ratios.length > 0) {
      ratios.sort((a, b) => a - b);
      const med = ratios[Math.floor(ratios.length * 0.5)]!;
      return Math.max(0, med) + 0.008 * envG;
    }
    return eligible > 0 && sat > eligible * 0.5 ? maxPedestal : 0;
  };
  const est = Math.min(
    maxPedestal,
    Math.max(0, Math.min(sideEst(posRatios, posEligible, posSat), sideEst(negRatios, negEligible, negSat))),
  );
  if (!(est > 1e-4)) return out;
  for (let b = 0; b < nBins; b++) {
    const amp = out[b]!;
    const v = vMax - ((b + 0.5) / nBins) * span;
    if (amp <= 0 || Math.abs(v) < wfMps) continue;
    const g = Math.exp(-0.5 * (v * invSigma) ** 2);
    const y = Math.pow(amp, invExp) - est * g;
    out[b] = y > 0 ? Math.min(1, Math.pow(y, ENVELOPE_EXPONENT)) : 0;
  }
  return out;
}

export interface MappedWorkletSpectrum {
  posPow: Float32Array;
  negPow: Float32Array;
  turbulence: number;
  aliasingIntensity: number;
  ceilingHz: number;
}

/**
 * Maps one 256-bin envelope column directly onto N/2 = 512 positive (toward/Left) and negative
 * (away/Right) FFT power bins with Parseval-exact power accounting, reduced-power receiver physics,
 * mode-specific voicing, and `invert` stereo preservation.
 */
export function mapColumnToFftPower(
  col: ArrayLike<number>,
  colOffset: number,
  params: {
    vMin: number;
    vMax: number;
    f0Hz: number;
    aliasing: boolean;
    prfHz?: number;
    wallFilterMps: number;
    signalPower: number;
    gainDb: number;
    tissue: boolean;
    invert: boolean;
    clickWeight: number;
    sampleRate: number;
  },
  outPos: Float32Array,
  outNeg: Float32Array,
  scratchCol?: Float32Array,
  scratchFull?: Float64Array,
  scratchEcho?: Uint8Array,
): { turbulence: number; aliasingIntensity: number; ceilingHz: number } {
  const halfN = outPos.length;
  outPos.fill(0);
  outNeg.fill(0);
  const { vMin, vMax, f0Hz, aliasing, wallFilterMps, gainDb, tissue, invert, sampleRate } = params;
  const span = vMax - vMin;
  if (!(span > 0) || !(f0Hz > 0) || !Number.isFinite(f0Hz) || !(sampleRate > 0)) {
    return { turbulence: 0, aliasingIntensity: 0, ceilingHz: 3500 };
  }
  const nBins = SPECTRAL_BINS;
  const wfMps = Math.max(0, wallFilterMps);
  const shiftReach = Math.max(1, Math.max(Math.abs(vMax), Math.abs(vMin)) / (span / 2));
  const nyquistHz =
    aliasing && params.prfHz && params.prfHz > 0 ? (params.prfHz / 2) * shiftReach : AUDIO_MAX_HZ;
  const minHz = tissue ? 25 : 55;
  const maxSafeHz = Math.min(AUDIO_MAX_HZ, sampleRate * 0.45);
  const ceilingHz = Math.min(maxSafeHz, Math.max(minHz + 100, nyquistHz));
  const df = sampleRate / (halfN * 2);
  const maxBin = Math.min(halfN - 1, Math.max(1, Math.floor(maxSafeHz / df)));

  const cleanBuf = scratchCol ?? new Float32Array(nBins);
  const clean = stripColumnClickPedestal(
    col,
    colOffset,
    nBins,
    vMax,
    span,
    wfMps,
    gainDb,
    params.clickWeight,
    cleanBuf,
  );

  const scaleMps = span / 2;
  const cutoff = wfMps * 0.85;
  const tissueHalfBin = tissue ? span / (2 * nBins) : 0;
  const echoCutoffMps = cutoff - tissueHalfBin;
  const noiseCutoffMps = tissue
    ? Math.max(cutoff, (minHz * SPEED_OF_SOUND_MPS) / (2 * f0Hz))
    : cutoff;

  const edgeFloor = Math.min((wfMps > 0 ? wfMps : 0.15) + 0.12, 0.75 * scaleMps);
  const shifted = Math.abs(vMax + vMin) > 1e-6 * scaleMps;
  const straddlesZero = vMax > 0 && vMin < 0;
  const nearInside = Math.min(Math.abs(vMin), Math.abs(vMax)) <= edgeFloor;
  const maxEdgeBand = (shifted && nearInside ? 0.1 : 0.18) * scaleMps;
  const topBand = shifted ? Math.min(maxEdgeBand, 0.35 * Math.abs(vMax)) : 0.18 * scaleMps;
  const botBand = shifted ? Math.min(maxEdgeBand, 0.35 * Math.abs(vMin)) : 0.18 * scaleMps;

  const deposit = (vDisp: number, power: number) => {
    const rawFd = (2 * f0Hz * Math.abs(vDisp)) / SPEED_OF_SOUND_MPS;
    const fHz = mapWorkletAudibleHz(rawFd, ceilingHz, minHz);
    const kFloat = fHz / df;
    const vPhys = invert ? -vDisp : vDisp;
    const target = vPhys >= 0 ? outPos : outNeg;
    if (kFloat <= 1) {
      target[1] = target[1]! + power;
      return;
    }
    const k0 = Math.min(maxBin, Math.floor(kFloat));
    const k1 = Math.min(maxBin, k0 + 1);
    const frac = kFloat - k0;
    target[k0] = target[k0]! + power * (1 - frac);
    target[k1] = target[k1]! + power * frac;
  };

  const signalPower = params.signalPower;
  const noiseCeiling = envelopeNoiseCeiling({ gainDb });
  let binMax = 0;
  for (let b = 0; b < nBins; b++) {
    const a = clean[b]!;
    if (a > binMax) binMax = a;
  }

  let activeBins = 0;
  let echoPower = 0;
  let topEdgePower = 0;
  let botEdgePower = 0;

  if (signalPower < 1 && signalPower > 0) {
    const g = envelopeGain({ gainDb });
    const invExp = 1 / ENVELOPE_EXPONENT;
    const echoPeak = binMax > noiseCeiling ? Math.max(0, Math.pow(binMax, invExp) / g - NOISE_MEAN) : 0;
    const kFactor = echoPeak > 0 ? envelopeFullPowerFactor(echoPeak, signalPower) : 1;
    const full = scratchFull ?? new Float64Array(nBins);
    const isEcho = scratchEcho ?? new Uint8Array(nBins);
    let fullMax = 0;
    for (let b = 0; b < nBins; b++) {
      const e = clean[b]!;
      if (e > noiseCeiling) {
        const echo = Math.max(0, Math.pow(e, invExp) / g - NOISE_MEAN) * kFactor;
        const fv = Math.min(1, Math.pow(Math.max(0, (echo + NOISE_MEAN) * g), ENVELOPE_EXPONENT));
        full[b] = fv;
        isEcho[b] = 1;
      } else {
        full[b] = e;
        isEcho[b] = 0;
      }
      if (full[b]! > fullMax) fullMax = full[b]!;
    }
    const fullFloor = Math.max(0.06, fullMax * 0.14);
    const recvFloor = Math.max(0.06, binMax * 0.14);
    let fullTotal = 0;
    let recvTotal = 0;
    // First pass: accumulate totals for compression gain
    for (let b = 0; b < nBins; b++) {
      const v = vMax - ((b + 0.5) / nBins) * span;
      if (Math.abs(v) < (isEcho[b] ? echoCutoffMps : noiseCutoffMps)) continue;
      if (full[b]! > fullFloor) {
        const ex = (full[b]! - fullFloor) / Math.max(1e-4, 1 - fullFloor);
        const p = ex * ex * (isEcho[b] ? 1 : HISS_POWER);
        fullTotal += p;
        if (isEcho[b]) {
          echoPower += p;
          activeBins++;
          if (aliasing && (shifted ? straddlesZero : Math.abs(v) > edgeFloor)) {
            if (vMax - v < topBand && (vMax <= 0 || v > 0)) topEdgePower += p;
            if (v - vMin < botBand && (vMin >= 0 || v < 0)) botEdgePower += p;
          }
        }
      }
      const pres = clean[b]!;
      if (pres > recvFloor) {
        const ex = (pres - recvFloor) / Math.max(1e-4, 1 - recvFloor);
        recvTotal += ex * ex * (isEcho[b] ? signalPower : HISS_POWER);
      }
    }
    const flowScale = 0.24 / Math.sqrt(Math.max(1, fullTotal * 0.35 + 1));
    const hissScale = 0.24 / Math.sqrt(Math.max(1, recvTotal * 0.35 + 1));
    const flowW = signalPower * flowScale * flowScale;
    const hissW = hissScale * hissScale;
    for (let b = 0; b < nBins; b++) {
      const v = vMax - ((b + 0.5) / nBins) * span;
      if (Math.abs(v) < (isEcho[b] ? echoCutoffMps : noiseCutoffMps)) continue;
      let pOut = 0;
      if (isEcho[b] && full[b]! > fullFloor) {
        const ex = (full[b]! - fullFloor) / Math.max(1e-4, 1 - fullFloor);
        pOut += ex * ex * flowW;
      } else if (!isEcho[b] && clean[b]! > recvFloor) {
        const ex = (clean[b]! - recvFloor) / Math.max(1e-4, 1 - recvFloor);
        pOut += ex * ex * HISS_POWER * hissW;
      }
      if (pOut > 0) deposit(v, pOut);
    }
  } else if (signalPower > 0) {
    const floor = Math.max(0.06, binMax * 0.14);
    let totalPower = 0;
    for (let b = 0; b < nBins; b++) {
      const amp = clean[b]!;
      if (amp <= floor) continue;
      const v = vMax - ((b + 0.5) / nBins) * span;
      const isEcho = amp > noiseCeiling;
      if (Math.abs(v) < (isEcho ? echoCutoffMps : noiseCutoffMps)) continue;
      const ex = (amp - floor) / Math.max(1e-4, 1 - floor);
      const p = ex * ex * (isEcho ? 1 : HISS_POWER);
      totalPower += p;
      if (isEcho) {
        echoPower += p;
        activeBins++;
        if (aliasing && (shifted ? straddlesZero : Math.abs(v) > edgeFloor)) {
          if (vMax - v < topBand && (vMax <= 0 || v > 0)) topEdgePower += p;
          if (v - vMin < botBand && (vMin >= 0 || v < 0)) botEdgePower += p;
        }
      }
      deposit(v, p);
    }
    const gScale = 0.24 / Math.sqrt(Math.max(1, totalPower * 0.35 + 1));
    const scale2 = gScale * gScale;
    for (let k = 1; k <= maxBin; k++) {
      outPos[k] = outPos[k]! * scale2;
      outNeg[k] = outNeg[k]! * scale2;
    }
  }

  const occupancy = activeBins / nBins;
  const turbulence = Math.max(0, Math.min(1, (occupancy - 0.06) / 0.35));
  let aliasingIntensity = 0;
  if (aliasing && echoPower > 1e-5) {
    if (shifted) {
      if (straddlesZero && Math.max(Math.abs(vMax), Math.abs(vMin)) > edgeFloor) {
        aliasingIntensity = Math.max(
          0,
          Math.min(1, (2 * Math.sqrt(topEdgePower * botEdgePower)) / echoPower),
        );
      }
    } else {
      const topP = Math.abs(vMax) > edgeFloor ? topEdgePower : 0;
      const botP = Math.abs(vMin) > edgeFloor ? botEdgePower : 0;
      aliasingIntensity = Math.max(0, Math.min(1, (topP + botP) / echoPower));
    }
  }

  // Apply clinical mode voicing & wall filter directly to FFT power spectrum (clicks bypass this!)
  const wfHz = (2 * f0Hz * wfMps) / SPEED_OF_SOUND_MPS;
  for (let k = 1; k <= maxBin; k++) {
    const pP = outPos[k]!;
    const pN = outNeg[k]!;
    if (pP <= 0 && pN <= 0) continue;
    const vResp = workletFlowVoicingPower(k * df, tissue, wfHz, aliasingIntensity, ceilingHz);
    outPos[k] = pP * vResp;
    outNeg[k] = pN * vResp;
  }

  return { turbulence, aliasingIntensity, ceilingHz };
}

interface QueuedSpec {
  posPow: Float32Array;
  negPow: Float32Array;
  turbulence: number;
  aliasingIntensity: number;
  durationS: number;
}

interface ClickVoice {
  active: boolean;
  delaySamples: number;
  ageSamples: number;
  amp: number;
  dir: number;
  panL: number;
  panR: number;
}

/**
 * Pure TypeScript reference implementation of the EchoTwin 256-bin Stereo OLA-IFFT Doppler synthesizer
 * (mirrors `createDopplerWorkletSource()` 1:1 so every DSP invariant is unit-tested directly in Node).
 */
export class DopplerWorkletSynth {
  readonly sampleRate: number;
  private readonly tables: WorkletFftTables;
  private readonly halfN = DOPPLER_FFT_SIZE >> 1;
  private readonly re = new Float32Array(DOPPLER_FFT_SIZE);
  private readonly im = new Float32Array(DOPPLER_FFT_SIZE);
  private readonly olaL = new Float32Array(DOPPLER_FFT_SIZE);
  private readonly olaR = new Float32Array(DOPPLER_FFT_SIZE);
  private readonly readyL = new Float32Array(DOPPLER_HOP_SIZE);
  private readonly readyR = new Float32Array(DOPPLER_HOP_SIZE);
  private readyPos = DOPPLER_HOP_SIZE;

  // Spectral interpolation state
  private prevPos = new Float32Array(this.halfN);
  private prevNeg = new Float32Array(this.halfN);
  private currPos = new Float32Array(this.halfN);
  private currNeg = new Float32Array(this.halfN);
  private prevTurb = 0;
  private currTurb = 0;
  private prevAlias = 0;
  private currAlias = 0;
  private interpT = 1;
  private interpDurS = 0.016;
  private staleS = 0;
  private queue: QueuedSpec[] = [];
  private pool: QueuedSpec[] = [];
  private droppedColumns = 0;

  // Scratch buffers for column mapping
  private readonly scratchCol = new Float32Array(SPECTRAL_BINS);
  private readonly scratchFull = new Float64Array(SPECTRAL_BINS);
  private readonly scratchEcho = new Uint8Array(SPECTRAL_BINS);

  // Deterministic PRNG for random complex IFFT phases & turbulent eddy roughness
  private rng = 0x9e3779b9;

  // 25–65 Hz stochastic turbulent eddy bandpass filter state (2-pole resonator at 45 Hz, Q = 1.6)
  private readonly eddyB0: number;
  private readonly eddyA1: number;
  private readonly eddyA2: number;
  private eddyL1 = 0;
  private eddyL2 = 0;
  private eddyR1 = 0;
  private eddyR2 = 0;

  // Deterministic directional valve click voices
  private readonly clicks: ClickVoice[] = Array.from({ length: MAX_CLICK_VOICES }, () => ({
    active: false,
    delaySamples: 0,
    ageSamples: 0,
    amp: 0,
    dir: 0,
    panL: Math.SQRT1_2,
    panR: Math.SQRT1_2,
  }));

  // Sample-accurate smooth output gate (0 DC pops on silence/freeze/stop)
  private gateGain = 1;
  private gateTarget = 1;
  private readonly gateAlpha: number;
  private lastModalityKey = '';

  constructor(sampleRate = 48000) {
    this.sampleRate = sampleRate;
    this.tables = buildWorkletFftTables(DOPPLER_FFT_SIZE);
    this.gateAlpha = 1 - Math.exp(-1 / (0.012 * sampleRate));
    // 2-pole BPF centered at 45 Hz, Q = 1.6 (passband ~28..62 Hz) for raspy murmur roughness
    const w0 = (2 * Math.PI * 45) / sampleRate;
    const alpha = Math.sin(w0) / (2 * 1.6);
    const invA0 = 1 / (1 + alpha);
    // Normalized so unit-variance uniform noise produces ~0.35 RMS output -> scale for [-1, 1] envelope
    this.eddyB0 = alpha * invA0 * 14;
    this.eddyA1 = -2 * Math.cos(w0) * invA0;
    this.eddyA2 = (1 - alpha) * invA0;
    for (let i = 0; i < MAX_QUEUED_COLS; i++) {
      this.pool.push({
        posPow: new Float32Array(this.halfN),
        negPow: new Float32Array(this.halfN),
        turbulence: 0,
        aliasingIntensity: 0,
        durationS: 0.016,
      });
    }
  }

  getQueueLength(): number {
    return this.queue.length;
  }

  getDroppedCount(): number {
    return this.droppedColumns;
  }

  private nextRand(): number {
    this.rng = (Math.imul(this.rng, 1664525) + 1013904223) >>> 0;
    return this.rng / 4294967296;
  }

  private allocSlot(): QueuedSpec {
    return (
      this.pool.pop() ??
      this.queue.shift() ?? {
        posPow: new Float32Array(this.halfN),
        negPow: new Float32Array(this.halfN),
        turbulence: 0,
        aliasingIntensity: 0,
        durationS: 0.016,
      }
    );
  }

  handleMessage(msg: WorkletMessage): void {
    if (msg.type === 'silence' || msg.type === 'stop') {
      this.gateTarget = 0;
      while (this.queue.length) this.pool.push(this.queue.pop()!);
      this.currPos.fill(0);
      this.currNeg.fill(0);
      this.prevPos.fill(0);
      this.prevNeg.fill(0);
      this.currTurb = 0;
      this.prevTurb = 0;
      this.currAlias = 0;
      this.prevAlias = 0;
      if (msg.type === 'stop') {
        for (const c of this.clicks) c.active = false;
      }
      return;
    }
    if (msg.type === 'resume') {
      this.gateTarget = 1;
      this.staleS = 0;
      return;
    }
    if (msg.type !== 'batch') return;
    this.gateTarget = 1;
    this.staleS = 0;
    const modKey = `${msg.modality}|${msg.tissue ? 1 : 0}|${msg.invert ? 1 : 0}`;
    if (msg.reset || (this.lastModalityKey !== '' && modKey !== this.lastModalityKey)) {
      while (this.queue.length) this.pool.push(this.queue.pop()!);
      this.prevPos.fill(0);
      this.prevNeg.fill(0);
      this.currPos.fill(0);
      this.currNeg.fill(0);
      this.prevTurb = 0;
      this.currTurb = 0;
      this.prevAlias = 0;
      this.currAlias = 0;
      this.interpT = 1;
      for (const c of this.clicks) c.active = false;
    }
    this.lastModalityKey = modKey;

    const count = Math.max(0, Math.min(4, msg.columnCount));
    const perColDur = Math.max(0.002, Math.min(0.06, msg.burstDurationS / Math.max(1, count)));
    for (let i = 0; i < count; i++) {
      if (this.queue.length >= MAX_QUEUED_COLS) {
        const dropped = this.queue.shift()!;
        this.pool.push(dropped);
        this.droppedColumns++;
      }
      const slot = this.allocSlot();
      const stats = mapColumnToFftPower(
        msg.columns,
        i * SPECTRAL_BINS,
        {
          vMin: msg.vMin,
          vMax: msg.vMax,
          f0Hz: msg.f0Hz,
          aliasing: msg.aliasing,
          prfHz: msg.prfHz,
          wallFilterMps: msg.wallFilterMps,
          signalPower: msg.signalPower,
          gainDb: msg.gainDb,
          tissue: msg.tissue,
          invert: msg.invert,
          clickWeight: msg.columnClickWeights[i] ?? 0,
          sampleRate: this.sampleRate,
        },
        slot.posPow,
        slot.negPow,
        this.scratchCol,
        this.scratchFull,
        this.scratchEcho,
      );
      slot.turbulence = stats.turbulence;
      slot.aliasingIntensity = stats.aliasingIntensity;
      slot.durationS = perColDur;
      this.queue.push(slot);
    }

    // Schedule deterministic sub-frame directional valve clicks
    if (msg.clicks && msg.clicks.length > 0) {
      for (let i = 0; i < msg.clicks.length; i++) {
        const ev = msg.clicks[i]!;
        if (!(ev.level > 0)) continue;
        this.scheduleClickVoice(ev.offsetS, ev.level, ev.direction);
      }
    }
  }

  private scheduleClickVoice(offsetS: number, level: number, direction: number): void {
    let target = this.clicks.find((v) => !v.active);
    if (!target) {
      // Steal oldest active voice
      target = this.clicks[0]!;
      for (let i = 1; i < this.clicks.length; i++) {
        if (this.clicks[i]!.ageSamples > target.ageSamples) target = this.clicks[i]!;
      }
    }
    const { panL, panR } = valveClickStereoPan(direction);
    target.active = true;
    target.delaySamples = Math.max(0, Math.round(Math.min(0.08, Math.max(0, offsetS)) * this.sampleRate));
    target.ageSamples = 0;
    target.amp = Math.min(1, level) * WORKLET_CLICK_GAIN;
    target.dir = Math.max(-1, Math.min(1, direction));
    target.panL = panL;
    target.panR = panR;
  }

  private synthesizeHop(): void {
    const hopDtS = DOPPLER_HOP_SIZE / this.sampleRate;
    // Exact time-carrying cursor advance across queued columns so arbitrary 30-60 fps bursts drain at 1:1 real-time
    let dt = hopDtS;
    let advanced = false;
    while (dt > 1e-9) {
      if (this.interpT >= 1) {
        if (this.queue.length === 0) break;
        const next = this.queue.shift()!;
        this.prevPos.set(this.currPos);
        this.prevNeg.set(this.currNeg);
        this.prevTurb = this.currTurb;
        this.prevAlias = this.currAlias;
        this.currPos.set(next.posPow);
        this.currNeg.set(next.negPow);
        this.currTurb = next.turbulence;
        this.currAlias = next.aliasingIntensity;
        this.interpDurS = Math.max(0.002, next.durationS);
        this.interpT = 0;
        this.pool.push(next);
      }
      const remS = (1 - this.interpT) * this.interpDurS;
      if (dt >= remS) {
        dt -= remS;
        this.interpT = 1;
        advanced = true;
      } else {
        this.interpT += dt / this.interpDurS;
        dt = 0;
        advanced = true;
      }
    }
    if (advanced) {
      this.staleS = 0;
    } else if (this.queue.length === 0) {
      this.staleS += hopDtS;
      // If simulator pauses/stalls > 160 ms without sending new frames, decay smoothly to silence
      if (this.staleS > 0.16) {
        const decay = Math.exp(-hopDtS / 0.08);
        for (let k = 1; k < this.halfN; k++) {
          this.currPos[k] = this.currPos[k]! * decay;
          this.currNeg[k] = this.currNeg[k]! * decay;
        }
        this.prevPos.set(this.currPos);
        this.prevNeg.set(this.currNeg);
      }
    }

    const alpha = this.interpT;
    const oneMinusA = 1 - alpha;
    const n = DOPPLER_FFT_SIZE;
    const half = this.halfN;
    const re = this.re;
    const im = this.im;
    re.fill(0);
    im.fill(0);

    // Pack two independent real spectra (L = toward, R = away) into one complex IFFT:
    // Z[k] = X_L[k] + j*X_R[k], Z[N-k] = conj(X_L[k]) + j*conj(X_R[k]).
    // Exact Parseval amplitude: |X[k]| = N * sqrt(0.5 * P[k]).
    const norm = n * Math.SQRT1_2;
    const twoPi = 2 * Math.PI;
    for (let k = 1; k < half; k++) {
      const pL = this.prevPos[k]! * oneMinusA + this.currPos[k]! * alpha;
      const pR = this.prevNeg[k]! * oneMinusA + this.currNeg[k]! * alpha;
      let aL = 0;
      let bL = 0;
      if (pL > 1e-12) {
        const magL = norm * Math.sqrt(pL);
        const phL = this.nextRand() * twoPi;
        aL = magL * Math.cos(phL);
        bL = magL * Math.sin(phL);
      }
      let cR = 0;
      let dR = 0;
      if (pR > 1e-12) {
        const magR = norm * Math.sqrt(pR);
        const phR = this.nextRand() * twoPi;
        cR = magR * Math.cos(phR);
        dR = magR * Math.sin(phR);
      }
      if (aL !== 0 || bL !== 0 || cR !== 0 || dR !== 0) {
        re[k] = aL - dR;
        im[k] = bL + cR;
        const nk = n - k;
        re[nk] = aL + dR;
        im[nk] = -bL + cR;
      }
    }

    radix2Ifft(re, im, this.tables);

    // Overlap-add with power-normalized sqrt(Hann) COLA window
    const win = this.tables.sqrtHann;
    for (let i = 0; i < n; i++) {
      const w = win[i]!;
      this.olaL[i] = this.olaL[i]! + re[i]! * w;
      this.olaR[i] = this.olaR[i]! + im[i]! * w;
    }

    // Drain front hop into output buffer and shift accumulator left by HOP
    const hop = DOPPLER_HOP_SIZE;
    const rem = n - hop;
    for (let i = 0; i < hop; i++) {
      this.readyL[i] = this.olaL[i]!;
      this.readyR[i] = this.olaR[i]!;
    }
    this.olaL.copyWithin(0, hop, n);
    this.olaR.copyWithin(0, hop, n);
    this.olaL.fill(0, rem, n);
    this.olaR.fill(0, rem, n);
    this.readyPos = 0;
  }

  /** Render one stereo audio block (typically 128 samples in WebAudio AudioWorklet). */
  processBlock(outL: Float32Array, outR: Float32Array): void {
    const frames = outL.length;
    const turb = this.prevTurb * (1 - this.interpT) + this.currTurb * this.interpT;
    const alias = this.prevAlias * (1 - this.interpT) + this.currAlias * this.interpT;
    const { primary, crossfeed } = stereoCrossfeedGains(alias);
    const roughDepth =
      0.28 * Math.max(0, (turb - 0.15) / 0.85) + 0.12 * Math.max(0, (alias - 0.25) / 0.75);
    const sr = this.sampleRate;
    const maxClickAge = Math.round(0.085 * sr);

    for (let i = 0; i < frames; i++) {
      if (this.readyPos >= DOPPLER_HOP_SIZE) {
        this.synthesizeHop();
      }
      let fL = this.readyL[this.readyPos]!;
      let fR = this.readyR[this.readyPos]!;
      this.readyPos++;

      // Subtle 25–65 Hz turbulent eddy amplitude roughness on raspy stenotic/regurgitant murmurs
      if (roughDepth > 1e-4) {
        const uL = this.nextRand() * 2 - 1;
        const yL = this.eddyB0 * uL - this.eddyA1 * this.eddyL1 - this.eddyA2 * this.eddyL2;
        this.eddyL2 = this.eddyL1;
        this.eddyL1 = yL;
        const uR = this.nextRand() * 2 - 1;
        const yR = this.eddyB0 * uR - this.eddyA1 * this.eddyR1 - this.eddyA2 * this.eddyR2;
        this.eddyR2 = this.eddyR1;
        this.eddyR1 = yR;
        const mL = 1 + roughDepth * Math.max(-0.85, Math.min(0.85, yL));
        const mR = 1 + roughDepth * Math.max(-0.85, Math.min(0.85, yR));
        fL *= mL;
        fR *= mR;
      }

      // Equal-power clinical bedside stereo blend
      let sL = primary * fL + crossfeed * fR;
      let sR = primary * fR + crossfeed * fL;

      // Deterministic sample-accurate directional valve clicks (bypass flow wall filter!)
      for (let v = 0; v < MAX_CLICK_VOICES; v++) {
        const cv = this.clicks[v]!;
        if (!cv.active) continue;
        if (cv.delaySamples > 0) {
          cv.delaySamples--;
          continue;
        }
        const tS = cv.ageSamples / sr;
        const cSamp = cv.amp * synthesizeValveClickSample(tS, cv.dir);
        sL += cSamp * cv.panL;
        sR += cSamp * cv.panR;
        cv.ageSamples++;
        if (cv.ageSamples > maxClickAge) cv.active = false;
      }

      // Sample-accurate smooth gate ramp (zero DC pops) + gentle soft saturation headroom
      this.gateGain += (this.gateTarget - this.gateGain) * this.gateAlpha;
      const g = this.gateGain;
      sL *= g;
      sR *= g;
      outL[i] = Math.abs(sL) > 0.85 ? Math.tanh(sL * 0.9) / 0.9 : sL;
      outR[i] = Math.abs(sR) > 0.85 ? Math.tanh(sR * 0.9) / 0.9 : sR;
    }
  }
}

/**
 * Generates the self-contained AudioWorkletProcessor JavaScript source for inline `Blob` URL loading
 * (works seamlessly in Vite dev, production builds, and single-file offline bundles with zero extra
 * network assets). Mirrors `DopplerWorkletSynth` bit-for-bit on the dedicated audio rendering thread.
 */
export function createDopplerWorkletSource(): string {
  const noiseCeil0 = envelopeNoiseCeiling({ gainDb: 0 });
  return `
const N = ${DOPPLER_FFT_SIZE};
const HALF_N = ${DOPPLER_FFT_SIZE >> 1};
const HOP = ${DOPPLER_HOP_SIZE};
const SPECTRAL_BINS = ${SPECTRAL_BINS};
const SPEED_OF_SOUND_MPS = ${SPEED_OF_SOUND_MPS};
const AUDIO_MAX_HZ = ${AUDIO_MAX_HZ};
const AUDIO_COMPRESS_KNEE_HZ = ${AUDIO_COMPRESS_KNEE_HZ};
const HISS_POWER = ${HISS_POWER};
const SPECTRAL_NOISE = ${SPECTRAL_NOISE};
const NOISE_MEAN = ${NOISE_MEAN};
const NOISE_CEIL = ${noiseCeil0};
const ENVELOPE_PEAK = 0.9;
const ENVELOPE_EXPONENT = ${ENVELOPE_EXPONENT};
const INV_EXPONENT = 1 / ENVELOPE_EXPONENT;
const CLICK_LEVEL = ${CLICK_LEVEL};
const CLICK_SPREAD = ${CLICK_SPREAD};
const STEREO_PRIMARY = ${WORKLET_STEREO_PRIMARY};
const STEREO_CROSSFEED = ${WORKLET_STEREO_CROSSFEED};
const WORKLET_CLICK_GAIN = ${WORKLET_CLICK_GAIN};
const MAX_CLICK_VOICES = ${MAX_CLICK_VOICES};
const MAX_QUEUED_COLS = ${MAX_QUEUED_COLS};
const TWO_PI = 2 * Math.PI;
const SQRT1_2 = Math.SQRT1_2;

function buildTables() {
  const bits = 10;
  const bitRev = new Uint16Array(N);
  for (let i = 0; i < N; i++) {
    let x = i, r = 0;
    for (let b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
    bitRev[i] = r;
  }
  const cosTable = new Float32Array(HALF_N);
  const sinTable = new Float32Array(HALF_N);
  for (let k = 0; k < HALF_N; k++) {
    const a = (TWO_PI * k) / N;
    cosTable[k] = Math.cos(a);
    sinTable[k] = Math.sin(a);
  }
  const sqrtHann = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const h = 0.5 * (1 - Math.cos((TWO_PI * i) / N));
    sqrtHann[i] = Math.sqrt(h > 0 ? h : 0) * SQRT1_2;
  }
  return { bitRev, cosTable, sinTable, sqrtHann };
}

function radix2Ifft(re, im, tables) {
  const { bitRev, cosTable, sinTable } = tables;
  for (let i = 0; i < N; i++) {
    const j = bitRev[i];
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1;
    const step = N / len;
    for (let i = 0; i < N; i += len) {
      for (let j = 0; j < half; j++) {
        const tw = j * step;
        const wr = cosTable[tw];
        const wi = sinTable[tw];
        const a = i + j;
        const b = a + half;
        const br = re[b], bi = im[b];
        const tr = br * wr - bi * wi;
        const ti = br * wi + bi * wr;
        const ar = re[a], ai = im[a];
        re[a] = ar + tr; im[a] = ai + ti;
        re[b] = ar - tr; im[b] = ai - ti;
      }
    }
  }
  const invN = 1 / N;
  for (let i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
}

function mapAudibleHz(rawHz, maxHz, minHz) {
  const absHz = rawHz > 0 ? rawHz : 0;
  if (absHz <= AUDIO_COMPRESS_KNEE_HZ) return Math.max(minHz, Math.min(maxHz, absHz));
  const excess = absHz - AUDIO_COMPRESS_KNEE_HZ;
  const headroom = Math.max(200, maxHz - AUDIO_COMPRESS_KNEE_HZ);
  const compressed = AUDIO_COMPRESS_KNEE_HZ + headroom * (1 - Math.exp(-excess / headroom));
  return Math.max(minHz, Math.min(maxHz, compressed));
}

function flowVoicingPower(freqHz, tissue, wallFilterHz, aliasingIntensity, ceilingHz) {
  if (!(freqHz > 0)) return 0;
  if (tissue) {
    const fcHp = Math.max(25, wallFilterHz);
    const rHp = freqHz / fcHp;
    const r2 = rHp * rHp;
    const r4 = r2 * r2;
    const r8 = r4 * r4;
    const hp = r8 / (1 + r8);
    const rLp = freqHz / 1300;
    const rLp2 = rLp * rLp;
    const lp = 1 / (1 + rLp2 * rLp2);
    const logOff = Math.log(Math.max(20, freqHz) / 115) / 0.65;
    const body = 1 + 0.65 * Math.exp(-0.5 * logOff * logOff);
    return hp * lp * body;
  }
  const fcWf = Math.max(55, wallFilterHz);
  const r = freqHz / fcWf;
  const r2 = r * r;
  const r5 = r2 * r2 * r;
  const r10 = r5 * r5;
  const hp = r10 / (1 + r10);
  const rSpk = freqHz / 5500;
  const rSpk2 = rSpk * rSpk;
  const spkLp = 1 / (1 + rSpk2 * rSpk2);
  let aliasSheen = 1;
  if (aliasingIntensity > 0.25 && ceilingHz > 400) {
    const blend = Math.min(1, (aliasingIntensity - 0.25) / 0.75);
    const topFrac = Math.max(0, (freqHz - ceilingHz * 0.72) / Math.max(100, ceilingHz * 0.28));
    aliasSheen = 1 + 0.35 * blend * Math.min(1, topFrac);
  }
  return hp * spkLp * aliasSheen;
}

function synthClickSample(tS, dir) {
  if (tS < 0 || tS > 0.085) return 0;
  const attack = tS < 0.00035 ? 0.5 - 0.5 * Math.cos((Math.PI * tS) / 0.00035) : 1;
  const thumpHz = 163 + 8 * dir;
  const thump = Math.sin(TWO_PI * thumpHz * tS) * Math.exp(-tS / 0.014);
  const snapHz = 1140 + 160 * dir;
  const snap =
    (0.65 * Math.sin(TWO_PI * snapHz * tS) + 0.35 * Math.sin(TWO_PI * (snapHz * 1.26) * tS)) *
    Math.exp(-tS / 0.004);
  return attack * (0.68 * thump + 0.52 * snap);
}

function stripPedestal(col, offset, vMax, span, wfMps, clickWeight, out) {
  for (let b = 0; b < SPECTRAL_BINS; b++) out[b] = col[offset + b] || 0;
  if (!(clickWeight > 0) || !(span > 0)) return out;
  const scaleMps = span * 0.5;
  const invSigma = 1 / Math.max(1e-4, CLICK_SPREAD * scaleMps);
  const maxPedestal = clickWeight * CLICK_LEVEL;
  if (!(maxPedestal > 1e-4)) return out;
  const posRatios = [];
  const negRatios = [];
  let posEl = 0, negEl = 0, posSat = 0, negSat = 0;
  let posCoreT = 0, negCoreT = 0, posCoreA = 0, negCoreA = 0;
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
    if (Math.abs(v) < wfMps) continue;
    const g = Math.exp(-0.5 * (v * invSigma) * (v * invSigma));
    if (g < 0.3) continue;
    const isPos = v > 0;
    const isCore = g >= 0.55;
    if (isPos) { posEl++; if (isCore) posCoreT++; } else { negEl++; if (isCore) negCoreT++; }
    const amp = out[b];
    if (amp >= 0.999) {
      if (isPos) { posSat++; if (isCore) posCoreA++; } else { negSat++; if (isCore) negCoreA++; }
      continue;
    }
    const y = amp > 0 ? Math.pow(amp, INV_EXPONENT) : 0;
    if (y > SPECTRAL_NOISE && isCore) { if (isPos) posCoreA++; else negCoreA++; }
    const ratio = (y - 0.5 * SPECTRAL_NOISE) / g;
    if (isPos) posRatios.push(ratio); else negRatios.push(ratio);
  }
  if (posEl === 0 || negEl === 0) return out;
  if ((posCoreT > 0 && posCoreA === 0) || (negCoreT > 0 && negCoreA === 0)) return out;
  const sideEst = (ratios, el, sat) => {
    if (ratios.length > 0) {
      ratios.sort((a, b) => a - b);
      return Math.max(0, ratios[Math.floor(ratios.length * 0.5)]) + 0.008;
    }
    return el > 0 && sat > el * 0.5 ? maxPedestal : 0;
  };
  const est = Math.min(maxPedestal, Math.max(0, Math.min(sideEst(posRatios, posEl, posSat), sideEst(negRatios, negEl, negSat))));
  if (!(est > 1e-4)) return out;
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    const amp = out[b];
    const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
    if (amp <= 0 || Math.abs(v) < wfMps) continue;
    const g = Math.exp(-0.5 * (v * invSigma) * (v * invSigma));
    const y = Math.pow(amp, INV_EXPONENT) - est * g;
    out[b] = y > 0 ? Math.min(1, Math.pow(y, ENVELOPE_EXPONENT)) : 0;
  }
  return out;
}

class EchoTwinDopplerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.tables = buildTables();
    this.re = new Float32Array(N);
    this.im = new Float32Array(N);
    this.olaL = new Float32Array(N);
    this.olaR = new Float32Array(N);
    this.readyL = new Float32Array(HOP);
    this.readyR = new Float32Array(HOP);
    this.readyPos = HOP;
    this.prevPos = new Float32Array(HALF_N);
    this.prevNeg = new Float32Array(HALF_N);
    this.currPos = new Float32Array(HALF_N);
    this.currNeg = new Float32Array(HALF_N);
    this.prevTurb = 0;
    this.currTurb = 0;
    this.prevAlias = 0;
    this.currAlias = 0;
    this.interpT = 1;
    this.interpDurS = 0.016;
    this.staleS = 0;
    this.queue = [];
    this.pool = [];
    for (let i = 0; i < MAX_QUEUED_COLS; i++) {
      this.pool.push({
        posPow: new Float32Array(HALF_N),
        negPow: new Float32Array(HALF_N),
        turbulence: 0,
        aliasingIntensity: 0,
        durationS: 0.016,
      });
    }
    this.scratchCol = new Float32Array(SPECTRAL_BINS);
    this.scratchFull = new Float64Array(SPECTRAL_BINS);
    this.scratchEcho = new Uint8Array(SPECTRAL_BINS);
    this.rng = 0x9e3779b9;
    this.gateGain = 1;
    this.gateTarget = 1;
    this.gateAlpha = 1 - Math.exp(-1 / (0.012 * sampleRate));
    this.lastModalityKey = '';
    const w0 = (TWO_PI * 45) / sampleRate;
    const alpha = Math.sin(w0) / (2 * 1.6);
    const invA0 = 1 / (1 + alpha);
    this.eddyB0 = alpha * invA0 * 14;
    this.eddyA1 = -2 * Math.cos(w0) * invA0;
    this.eddyA2 = (1 - alpha) * invA0;
    this.eddyL1 = 0; this.eddyL2 = 0;
    this.eddyR1 = 0; this.eddyR2 = 0;
    this.clicks = [];
    for (let i = 0; i < MAX_CLICK_VOICES; i++) {
      this.clicks.push({ active: false, delaySamples: 0, ageSamples: 0, amp: 0, dir: 0, panL: SQRT1_2, panR: SQRT1_2 });
    }
    this.port.onmessage = (e) => this.onMsg(e.data);
  }

  nextRand() {
    this.rng = (Math.imul(this.rng, 1664525) + 1013904223) >>> 0;
    return this.rng / 4294967296;
  }

  allocSlot() {
    return this.pool.pop() || this.queue.shift() || {
      posPow: new Float32Array(HALF_N),
      negPow: new Float32Array(HALF_N),
      turbulence: 0,
      aliasingIntensity: 0,
      durationS: 0.016,
    };
  }

  mapColumn(cols, colOffset, msg, clickW, outPos, outNeg) {
    outPos.fill(0);
    outNeg.fill(0);
    const vMin = msg.vMin, vMax = msg.vMax, f0Hz = msg.f0Hz;
    const span = vMax - vMin;
    if (!(span > 0) || !(f0Hz > 0) || !Number.isFinite(f0Hz)) {
      return { turbulence: 0, aliasingIntensity: 0 };
    }
    const wfMps = Math.max(0, msg.wallFilterMps || 0);
    const tissue = Boolean(msg.tissue);
    const invert = Boolean(msg.invert);
    const aliasing = Boolean(msg.aliasing);
    const shiftReach = Math.max(1, Math.max(Math.abs(vMax), Math.abs(vMin)) / (span * 0.5));
    const nyquistHz = aliasing && msg.prfHz > 0 ? (msg.prfHz * 0.5) * shiftReach : AUDIO_MAX_HZ;
    const minHz = tissue ? 25 : 55;
    const maxSafeHz = Math.min(AUDIO_MAX_HZ, sampleRate * 0.45);
    const ceilingHz = Math.min(maxSafeHz, Math.max(minHz + 100, nyquistHz));
    const df = sampleRate / N;
    const maxBin = Math.min(HALF_N - 1, Math.max(1, Math.floor(maxSafeHz / df)));

    const clean = stripPedestal(cols, colOffset, vMax, span, wfMps, clickW, this.scratchCol);
    const scaleMps = span * 0.5;
    const cutoff = wfMps * 0.85;
    const tissueHalfBin = tissue ? span / (2 * SPECTRAL_BINS) : 0;
    const echoCutoffMps = cutoff - tissueHalfBin;
    const noiseCutoffMps = tissue ? Math.max(cutoff, (minHz * SPEED_OF_SOUND_MPS) / (2 * f0Hz)) : cutoff;
    const edgeFloor = Math.min((wfMps > 0 ? wfMps : 0.15) + 0.12, 0.75 * scaleMps);
    const shifted = Math.abs(vMax + vMin) > 1e-6 * scaleMps;
    const straddlesZero = vMax > 0 && vMin < 0;
    const nearInside = Math.min(Math.abs(vMin), Math.abs(vMax)) <= edgeFloor;
    const maxEdgeBand = (shifted && nearInside ? 0.1 : 0.18) * scaleMps;
    const topBand = shifted ? Math.min(maxEdgeBand, 0.35 * Math.abs(vMax)) : 0.18 * scaleMps;
    const botBand = shifted ? Math.min(maxEdgeBand, 0.35 * Math.abs(vMin)) : 0.18 * scaleMps;

    const deposit = (vDisp, power) => {
      const rawFd = (2 * f0Hz * Math.abs(vDisp)) / SPEED_OF_SOUND_MPS;
      const fHz = mapAudibleHz(rawFd, ceilingHz, minHz);
      const kFloat = fHz / df;
      const target = (invert ? -vDisp : vDisp) >= 0 ? outPos : outNeg;
      if (kFloat <= 1) { target[1] += power; return; }
      const k0 = Math.min(maxBin, Math.floor(kFloat));
      const k1 = Math.min(maxBin, k0 + 1);
      const frac = kFloat - k0;
      target[k0] += power * (1 - frac);
      target[k1] += power * frac;
    };

    const signalPower = msg.signalPower;
    let binMax = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) if (clean[b] > binMax) binMax = clean[b];
    let activeBins = 0, echoPower = 0, topEdgePower = 0, botEdgePower = 0;

    if (signalPower < 1 && signalPower > 0) {
      const echoPeak = binMax > NOISE_CEIL ? Math.max(0, Math.pow(binMax, INV_EXPONENT) - NOISE_MEAN) : 0;
      const pClamp = Math.min(1, Math.max(1e-6, signalPower));
      const drawn = Math.min(ENVELOPE_PEAK, Math.max(0, echoPeak));
      const kFactor = echoPeak > 0 ? Math.max(1, ENVELOPE_PEAK / (ENVELOPE_PEAK * pClamp + drawn * (1 - pClamp))) : 1;
      const full = this.scratchFull;
      const isEcho = this.scratchEcho;
      let fullMax = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const e = clean[b];
        if (e > NOISE_CEIL) {
          const echo = Math.max(0, Math.pow(e, INV_EXPONENT) - NOISE_MEAN) * kFactor;
          full[b] = Math.min(1, Math.pow(Math.max(0, echo + NOISE_MEAN), ENVELOPE_EXPONENT));
          isEcho[b] = 1;
        } else {
          full[b] = e;
          isEcho[b] = 0;
        }
        if (full[b] > fullMax) fullMax = full[b];
      }
      const fullFloor = Math.max(0.06, fullMax * 0.14);
      const recvFloor = Math.max(0.06, binMax * 0.14);
      let fullTotal = 0, recvTotal = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (Math.abs(v) < (isEcho[b] ? echoCutoffMps : noiseCutoffMps)) continue;
        if (full[b] > fullFloor) {
          const ex = (full[b] - fullFloor) / Math.max(1e-4, 1 - fullFloor);
          const p = ex * ex * (isEcho[b] ? 1 : HISS_POWER);
          fullTotal += p;
          if (isEcho[b]) {
            echoPower += p; activeBins++;
            if (aliasing && (shifted ? straddlesZero : Math.abs(v) > edgeFloor)) {
              if (vMax - v < topBand && (vMax <= 0 || v > 0)) topEdgePower += p;
              if (v - vMin < botBand && (vMin >= 0 || v < 0)) botEdgePower += p;
            }
          }
        }
        if (clean[b] > recvFloor) {
          const ex = (clean[b] - recvFloor) / Math.max(1e-4, 1 - recvFloor);
          recvTotal += ex * ex * (isEcho[b] ? signalPower : HISS_POWER);
        }
      }
      const flowScale = 0.24 / Math.sqrt(Math.max(1, fullTotal * 0.35 + 1));
      const hissScale = 0.24 / Math.sqrt(Math.max(1, recvTotal * 0.35 + 1));
      const flowW = signalPower * flowScale * flowScale;
      const hissW = hissScale * hissScale;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (Math.abs(v) < (isEcho[b] ? echoCutoffMps : noiseCutoffMps)) continue;
        let pOut = 0;
        if (isEcho[b] && full[b] > fullFloor) {
          const ex = (full[b] - fullFloor) / Math.max(1e-4, 1 - fullFloor);
          pOut += ex * ex * flowW;
        } else if (!isEcho[b] && clean[b] > recvFloor) {
          const ex = (clean[b] - recvFloor) / Math.max(1e-4, 1 - recvFloor);
          pOut += ex * ex * HISS_POWER * hissW;
        }
        if (pOut > 0) deposit(v, pOut);
      }
    } else if (signalPower > 0) {
      const floor = Math.max(0.06, binMax * 0.14);
      let totalPower = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const amp = clean[b];
        if (amp <= floor) continue;
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        const isEcho = amp > NOISE_CEIL;
        if (Math.abs(v) < (isEcho ? echoCutoffMps : noiseCutoffMps)) continue;
        const ex = (amp - floor) / Math.max(1e-4, 1 - floor);
        const p = ex * ex * (isEcho ? 1 : HISS_POWER);
        totalPower += p;
        if (isEcho) {
          echoPower += p; activeBins++;
          if (aliasing && (shifted ? straddlesZero : Math.abs(v) > edgeFloor)) {
            if (vMax - v < topBand && (vMax <= 0 || v > 0)) topEdgePower += p;
            if (v - vMin < botBand && (vMin >= 0 || v < 0)) botEdgePower += p;
          }
        }
        deposit(v, p);
      }
      const gScale = 0.24 / Math.sqrt(Math.max(1, totalPower * 0.35 + 1));
      const scale2 = gScale * gScale;
      for (let k = 1; k <= maxBin; k++) { outPos[k] *= scale2; outNeg[k] *= scale2; }
    }

    const turbulence = Math.max(0, Math.min(1, (activeBins / SPECTRAL_BINS - 0.06) / 0.35));
    let aliasingIntensity = 0;
    if (aliasing && echoPower > 1e-5) {
      if (shifted) {
        if (straddlesZero && Math.max(Math.abs(vMax), Math.abs(vMin)) > edgeFloor) {
          aliasingIntensity = Math.max(0, Math.min(1, (2 * Math.sqrt(topEdgePower * botEdgePower)) / echoPower));
        }
      } else {
        const topP = Math.abs(vMax) > edgeFloor ? topEdgePower : 0;
        const botP = Math.abs(vMin) > edgeFloor ? botEdgePower : 0;
        aliasingIntensity = Math.max(0, Math.min(1, (topP + botP) / echoPower));
      }
    }
    const wfHz = (2 * f0Hz * wfMps) / SPEED_OF_SOUND_MPS;
    for (let k = 1; k <= maxBin; k++) {
      if (outPos[k] <= 0 && outNeg[k] <= 0) continue;
      const vResp = flowVoicingPower(k * df, tissue, wfHz, aliasingIntensity, ceilingHz);
      outPos[k] *= vResp;
      outNeg[k] *= vResp;
    }
    return { turbulence, aliasingIntensity };
  }

  onMsg(msg) {
    if (!msg) return;
    if (msg.type === 'silence' || msg.type === 'stop') {
      this.gateTarget = 0;
      while (this.queue.length) this.pool.push(this.queue.pop());
      this.currPos.fill(0); this.currNeg.fill(0);
      this.prevPos.fill(0); this.prevNeg.fill(0);
      this.currTurb = 0; this.prevTurb = 0;
      this.currAlias = 0; this.prevAlias = 0;
      if (msg.type === 'stop') for (let i = 0; i < MAX_CLICK_VOICES; i++) this.clicks[i].active = false;
      return;
    }
    if (msg.type === 'resume') {
      this.gateTarget = 1;
      this.staleS = 0;
      return;
    }
    if (msg.type !== 'batch') return;
    this.gateTarget = 1;
    this.staleS = 0;
    const modKey = msg.modality + '|' + (msg.tissue ? 1 : 0) + '|' + (msg.invert ? 1 : 0);
    if (msg.reset || (this.lastModalityKey !== '' && modKey !== this.lastModalityKey)) {
      while (this.queue.length) this.pool.push(this.queue.pop());
      this.prevPos.fill(0); this.prevNeg.fill(0);
      this.currPos.fill(0); this.currNeg.fill(0);
      this.prevTurb = 0; this.currTurb = 0;
      this.prevAlias = 0; this.currAlias = 0;
      this.interpT = 1;
      for (let i = 0; i < MAX_CLICK_VOICES; i++) this.clicks[i].active = false;
    }
    this.lastModalityKey = modKey;
    const count = Math.max(0, Math.min(4, msg.columnCount || 0));
    const perColDur = Math.max(0.002, Math.min(0.06, (msg.burstDurationS || 0.033) / Math.max(1, count)));
    for (let i = 0; i < count; i++) {
      if (this.queue.length >= MAX_QUEUED_COLS) this.pool.push(this.queue.shift());
      const slot = this.allocSlot();
      const cw = msg.columnClickWeights ? (msg.columnClickWeights[i] || 0) : 0;
      const stats = this.mapColumn(msg.columns, i * SPECTRAL_BINS, msg, cw, slot.posPow, slot.negPow);
      slot.turbulence = stats.turbulence;
      slot.aliasingIntensity = stats.aliasingIntensity;
      slot.durationS = perColDur;
      this.queue.push(slot);
    }
    if (msg.clicks && msg.clicks.length > 0) {
      for (let i = 0; i < msg.clicks.length; i++) {
        const ev = msg.clicks[i];
        if (!(ev.level > 0)) continue;
        let target = null;
        for (let v = 0; v < MAX_CLICK_VOICES; v++) {
          if (!this.clicks[v].active) { target = this.clicks[v]; break; }
        }
        if (!target) {
          target = this.clicks[0];
          for (let v = 1; v < MAX_CLICK_VOICES; v++) {
            if (this.clicks[v].ageSamples > target.ageSamples) target = this.clicks[v];
          }
        }
        const d = Math.max(-1, Math.min(1, Number.isFinite(ev.direction) ? ev.direction : 0));
        const bias = 0.3 * d;
        target.active = true;
        target.delaySamples = Math.max(0, Math.round(Math.min(0.08, Math.max(0, ev.offsetS || 0)) * sampleRate));
        target.ageSamples = 0;
        target.amp = Math.min(1, ev.level) * WORKLET_CLICK_GAIN;
        target.dir = d;
        target.panL = Math.sqrt(0.5 * (1 + bias));
        target.panR = Math.sqrt(0.5 * (1 - bias));
      }
    }
  }

  synthesizeHop() {
    const hopDtS = HOP / sampleRate;
    let dt = hopDtS;
    let advanced = false;
    while (dt > 1e-9) {
      if (this.interpT >= 1) {
        if (this.queue.length === 0) break;
        const next = this.queue.shift();
        this.prevPos.set(this.currPos);
        this.prevNeg.set(this.currNeg);
        this.prevTurb = this.currTurb;
        this.prevAlias = this.currAlias;
        this.currPos.set(next.posPow);
        this.currNeg.set(next.negPow);
        this.currTurb = next.turbulence;
        this.currAlias = next.aliasingIntensity;
        this.interpDurS = Math.max(0.002, next.durationS);
        this.interpT = 0;
        this.pool.push(next);
      }
      const remS = (1 - this.interpT) * this.interpDurS;
      if (dt >= remS) {
        dt -= remS;
        this.interpT = 1;
        advanced = true;
      } else {
        this.interpT += dt / this.interpDurS;
        dt = 0;
        advanced = true;
      }
    }
    if (advanced) {
      this.staleS = 0;
    } else if (this.queue.length === 0) {
      this.staleS += hopDtS;
      if (this.staleS > 0.16) {
        const decay = Math.exp(-hopDtS / 0.08);
        for (let k = 1; k < HALF_N; k++) { this.currPos[k] *= decay; this.currNeg[k] *= decay; }
        this.prevPos.set(this.currPos);
        this.prevNeg.set(this.currNeg);
      }
    }
    const alpha = this.interpT;
    const oneMinusA = 1 - alpha;
    const re = this.re, im = this.im;
    re.fill(0); im.fill(0);
    const norm = N * SQRT1_2;
    for (let k = 1; k < HALF_N; k++) {
      const pL = this.prevPos[k] * oneMinusA + this.currPos[k] * alpha;
      const pR = this.prevNeg[k] * oneMinusA + this.currNeg[k] * alpha;
      let aL = 0, bL = 0, cR = 0, dR = 0;
      if (pL > 1e-12) {
        const magL = norm * Math.sqrt(pL);
        const phL = this.nextRand() * TWO_PI;
        aL = magL * Math.cos(phL); bL = magL * Math.sin(phL);
      }
      if (pR > 1e-12) {
        const magR = norm * Math.sqrt(pR);
        const phR = this.nextRand() * TWO_PI;
        cR = magR * Math.cos(phR); dR = magR * Math.sin(phR);
      }
      if (aL !== 0 || bL !== 0 || cR !== 0 || dR !== 0) {
        re[k] = aL - dR; im[k] = bL + cR;
        const nk = N - k;
        re[nk] = aL + dR; im[nk] = -bL + cR;
      }
    }
    radix2Ifft(re, im, this.tables);
    const win = this.tables.sqrtHann;
    for (let i = 0; i < N; i++) {
      const w = win[i];
      this.olaL[i] += re[i] * w;
      this.olaR[i] += im[i] * w;
    }
    for (let i = 0; i < HOP; i++) {
      this.readyL[i] = this.olaL[i];
      this.readyR[i] = this.olaR[i];
    }
    this.olaL.copyWithin(0, HOP, N);
    this.olaR.copyWithin(0, HOP, N);
    this.olaL.fill(0, N - HOP, N);
    this.olaR.fill(0, N - HOP, N);
    this.readyPos = 0;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : out[0];
    const frames = outL.length;
    const turb = this.prevTurb * (1 - this.interpT) + this.currTurb * this.interpT;
    const alias = this.prevAlias * (1 - this.interpT) + this.currAlias * this.interpT;
    let primary = STEREO_PRIMARY, crossfeed = STEREO_CROSSFEED;
    if (alias > 0.25) {
      const blend = Math.min(1, (alias - 0.25) / 0.75);
      crossfeed = STEREO_CROSSFEED - 0.14 * blend;
      primary = Math.sqrt(Math.max(0, 1 - crossfeed * crossfeed));
    }
    const roughDepth = 0.28 * Math.max(0, (turb - 0.15) / 0.85) + 0.12 * Math.max(0, (alias - 0.25) / 0.75);
    const maxClickAge = Math.round(0.085 * sampleRate);

    for (let i = 0; i < frames; i++) {
      if (this.readyPos >= HOP) this.synthesizeHop();
      let fL = this.readyL[this.readyPos];
      let fR = this.readyR[this.readyPos];
      this.readyPos++;
      if (roughDepth > 1e-4) {
        const uL = this.nextRand() * 2 - 1;
        const yL = this.eddyB0 * uL - this.eddyA1 * this.eddyL1 - this.eddyA2 * this.eddyL2;
        this.eddyL2 = this.eddyL1; this.eddyL1 = yL;
        const uR = this.nextRand() * 2 - 1;
        const yR = this.eddyB0 * uR - this.eddyA1 * this.eddyR1 - this.eddyA2 * this.eddyR2;
        this.eddyR2 = this.eddyR1; this.eddyR1 = yR;
        fL *= 1 + roughDepth * Math.max(-0.85, Math.min(0.85, yL));
        fR *= 1 + roughDepth * Math.max(-0.85, Math.min(0.85, yR));
      }
      let sL = primary * fL + crossfeed * fR;
      let sR = primary * fR + crossfeed * fL;
      for (let v = 0; v < MAX_CLICK_VOICES; v++) {
        const cv = this.clicks[v];
        if (!cv.active) continue;
        if (cv.delaySamples > 0) { cv.delaySamples--; continue; }
        const cSamp = cv.amp * synthClickSample(cv.ageSamples / sampleRate, cv.dir);
        sL += cSamp * cv.panL;
        sR += cSamp * cv.panR;
        cv.ageSamples++;
        if (cv.ageSamples > maxClickAge) cv.active = false;
      }
      this.gateGain += (this.gateTarget - this.gateGain) * this.gateAlpha;
      const g = this.gateGain;
      sL *= g; sR *= g;
      outL[i] = Math.abs(sL) > 0.85 ? Math.tanh(sL * 0.9) / 0.9 : sL;
      if (outR !== outL) outR[i] = Math.abs(sR) > 0.85 ? Math.tanh(sR * 0.9) / 0.9 : sR;
    }
    return true;
  }
}

registerProcessor('${DOPPLER_WORKLET_PROCESSOR_NAME}', EchoTwinDopplerProcessor);
`;
}
