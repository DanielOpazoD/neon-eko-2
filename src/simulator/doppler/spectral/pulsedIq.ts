import { dopplerVelocityFromShiftHz } from '@/clinical/formulas';
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { hash3 } from '@/core/random';
import { smoothstep } from '@/core/vec3';
import { FAST_JET_SHEAR } from '../flow-primitives/jetProfiles';
import { spreadTissuePower } from './tdiGate';
import { APERTURE_MM } from '@/simulator/probe/transducer';
import {
  wallFilterPower,
  clutterFilterPowerResponse,
  depthLimitedPulsedAcquisition,
  scattererTransitTimeS,
} from './scatteringModel';
import {
  SPECTRAL_BINS,
  SPECTRAL_PACKET_PULSES,
  spectralRange,
  type SpectralSettings,
  type VelocitySample,
} from './spectrum';

/**
 * One contiguous slow-time packet. When `gateDepthCm` is supplied, the intra-packet PRF is
 * physically bounded by the round-trip acoustic travel time to the far edge of the gate
 * (`gateDepthCm + gateLengthCm / 2`), enforcing depth-dependent Nyquist aliasing directly in I/Q
 * (or expanding PRF up to 3× when `hprf = true`).
 */
export function pulsedPacketTiming(
  scaleMps: number,
  frequencyMHz: number,
  count = SPECTRAL_PACKET_PULSES,
  gateDepthCm?: number,
  gateLengthCm = 0,
  hprf = false,
) {
  const effectiveScaleMps =
    gateDepthCm !== undefined && Number.isFinite(gateDepthCm)
      ? depthLimitedPulsedAcquisition(gateDepthCm, gateLengthCm, frequencyMHz, scaleMps, undefined, hprf)
          .effectiveScaleMps
      : scaleMps;
  const prfHz = (4 * frequencyMHz * 1e6 * effectiveScaleMps) / SPEED_OF_SOUND_MPS;
  if (!(prfHz > 0) || !Number.isFinite(prfHz)) throw new Error('Invalid pulsed acquisition');
  return { prfHz, effectiveScaleMps, durationS: count / prfHz };
}

const FFT_256_BITREV = new Uint16Array(SPECTRAL_BINS);
const FFT_256_COS = new Float64Array(SPECTRAL_BINS);
const FFT_256_SIN = new Float64Array(SPECTRAL_BINS);
{
  const n = SPECTRAL_BINS;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    FFT_256_BITREV[i] = j;
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let j = 0; j < half; j++) {
      FFT_256_COS[half + j] = Math.cos(step * j);
      FFT_256_SIN[half + j] = Math.sin(step * j);
    }
  }
}

/** In-place radix-2 complex FFT, forward convention exp(-i 2πkn/N). */
export function complexFft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  if (n !== im.length || n < 2 || n & (n - 1))
    throw new Error('FFT needs equal power-of-two arrays');
  if (n === SPECTRAL_BINS) {
    for (let i = 1; i < n; i++) {
      const j = FFT_256_BITREV[i]!;
      if (i < j) {
        const tr = re[i]!; re[i] = re[j]!; re[j] = tr;
        const ti = im[i]!; im[i] = im[j]!; im[j] = ti;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      for (let start = 0; start < n; start += size) {
        for (let j = 0; j < half; j++) {
          const wr = FFT_256_COS[half + j]!;
          const wi = FFT_256_SIN[half + j]!;
          const a = start + j;
          const b = a + half;
          const rb = re[b]!, ib = im[b]!;
          const tr = wr * rb - wi * ib;
          const ti = wr * ib + wi * rb;
          const ra = re[a]!, ia = im[a]!;
          re[b] = ra - tr;
          im[b] = ia - ti;
          re[a] = ra + tr;
          im[a] = ia + ti;
        }
      }
    }
    return;
  }
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]!; re[i] = re[j]!; re[j] = tr;
      const ti = im[i]!; im[i] = im[j]!; im[j] = ti;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const c = Math.cos((-2 * Math.PI) / size),
      s = Math.sin((-2 * Math.PI) / size);
    const half = size >> 1;
    for (let start = 0; start < n; start += size) {
      let wr = 1,
        wi = 0;
      for (let j = 0; j < half; j++) {
        const a = start + j,
          b = a + half;
        const tr = wr * re[b]! - wi * im[b]!,
          ti = wr * im[b]! + wi * re[b]!;
        re[b] = re[a]! - tr;
        im[b] = im[a]! - ti;
        re[a] = re[a]! + tr;
        im[a] = im[a]! + ti;
        const next = wr * c - wi * s;
        wi = wr * s + wi * c;
        wr = next;
      }
    }
  }
}

export interface IqTone {
  velocityMps: number;
  power: number;
  phaseRad: number;
  /**
   * Optional Gaussian residence duration (s) of the scatterer crossing the finite sample volume.
   * When finite and comparable to packet duration N/PRF, the slow-time envelope naturally produces
   * physical transit-time spectral broadening in the FFT.
   */
  transitTimeS?: number;
  /** Fractional packet centre (0..1) where the scatterer peaks inside the gate; defaults to 0.5. */
  transitCenterFrac?: number;
  /** Optional axial acceleration (m/s²) across the slow-time packet for physical chirp broadening. */
  accelMps2?: number;
}

let envScratch = new Float64Array(SPECTRAL_BINS);

/**
 * Fill `out[0..n-1]` with `exp(-(i - center)^2 * inv2Sig2)` using an exact float64 outward
 * recurrence from the nearest peak sample `k0`, avoiding underflow and replacing 2*N `Math.exp`
 * calls per tone with 4 `Math.exp` calls. Returns the RMS power-preserving normalization factor.
 */
function fillGaussianEnvelope(
  n: number,
  center: number,
  inv2Sig2: number,
  out: Float64Array,
): number {
  const k0 = Math.max(0, Math.min(n - 1, Math.round(center)));
  const d0 = k0 - center;
  const peak = Math.exp(-d0 * d0 * inv2Sig2);
  out[k0] = peak;
  let energy = peak * peak;
  const stepDecay = Math.exp(-2 * inv2Sig2);

  let val = peak;
  let rRight = Math.exp(-(2 * d0 + 1) * inv2Sig2);
  for (let i = k0 + 1; i < n; i++) {
    val *= rRight;
    if (val < 1e-16) {
      out.fill(0, i, n);
      break;
    }
    out[i] = val;
    energy += val * val;
    rRight *= stepDecay;
  }

  val = peak;
  let rLeft = Math.exp((2 * d0 - 1) * inv2Sig2);
  for (let i = k0 - 1; i >= 0; i--) {
    val *= rLeft;
    if (val < 1e-16) {
      out.fill(0, 0, i + 1);
      break;
    }
    out[i] = val;
    energy += val * val;
    rLeft *= stepDecay;
  }

  return Math.sqrt(n / Math.max(1e-6, energy));
}

function synthesizeIqRange(
  tones: readonly IqTone[],
  count: number,
  frequencyMHz: number,
  prfHz: number,
  timeS: number,
  re: Float64Array,
  im: Float64Array,
  chirpThreshold = 0.25,
): void {
  re.fill(0);
  im.fill(0);
  const n = re.length;
  if (n > envScratch.length) envScratch = new Float64Array(n);
  const env = envScratch;
  const dt = 1 / prfHz;
  const packetDurationS = n * dt;
  const halfIdx = 0.5 * (n - 1);
  const twoPi = 2 * Math.PI;
  const dopplerScale = (2 * frequencyMHz * 1e6) / SPEED_OF_SOUND_MPS;

  for (let t = 0; t < count; t++) {
    const tone = tones[t]!;
    if (!(tone.power > 0)) continue;
    const fd = dopplerScale * tone.velocityMps;
    const angle = (twoPi * fd) / prfHz;
    const baseAmp = Math.sqrt(tone.power);
    const accel = tone.accelMps2 ?? 0;
    const useChirp = Math.abs(accel) > chirpThreshold;
    const tau = tone.transitTimeS;
    const useTransit = tau !== undefined && Number.isFinite(tau) && tau > 0 && tau < 3 * packetDurationS;

    if (useChirp) {
      // Exact quadratic phase centred at packet midpoint: v(t_rel) = v + a * t_rel
      const chirpCoeff = (Math.PI * dopplerScale) * accel;
      const chirpStep = chirpCoeff * dt * dt;
      const centerTimeS = timeS + halfIdx * dt;
      const tRel0 = -halfIdx * dt;
      const phi0 =
        tone.phaseRad +
        twoPi * fd * centerTimeS +
        twoPi * fd * tRel0 +
        chirpCoeff * tRel0 * tRel0;
      let ar = baseAmp * Math.cos(phi0);
      let ai = baseAmp * Math.sin(phi0);
      const dphi0 = angle + chirpStep * (1 - 2 * halfIdx);
      let wr = Math.cos(dphi0);
      let wi = Math.sin(dphi0);
      const dr = Math.cos(2 * chirpStep);
      const di = Math.sin(2 * chirpStep);

      if (useTransit) {
        const center = (tone.transitCenterFrac ?? 0.5) * (n - 1);
        const sigmaIdx = Math.max(2.5, (tau * 0.55) / dt);
        const inv2Sig2 = 1 / (2 * sigmaIdx * sigmaIdx);
        const envNorm = fillGaussianEnvelope(n, center, inv2Sig2, env);
        for (let i = 0; i < n; i++) {
          const w = env[i]! * envNorm;
          re[i] = re[i]! + ar * w;
          im[i] = im[i]! + ai * w;
          const nextA = ar * wr - ai * wi;
          ai = ar * wi + ai * wr;
          ar = nextA;
          const nextW = wr * dr - wi * di;
          wi = wr * di + wi * dr;
          wr = nextW;
        }
      } else {
        for (let i = 0; i < n; i++) {
          re[i] = re[i]! + ar;
          im[i] = im[i]! + ai;
          const nextA = ar * wr - ai * wi;
          ai = ar * wi + ai * wr;
          ar = nextA;
          const nextW = wr * dr - wi * di;
          wi = wr * di + wi * dr;
          wr = nextW;
        }
      }
      continue;
    }

    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const phase = tone.phaseRad + twoPi * fd * timeS;
    let ar = baseAmp * Math.cos(phase);
    let ai = baseAmp * Math.sin(phase);
    if (useTransit) {
      // Normalise Gaussian transit envelope to preserve mean scatterer power while broadening spectrum.
      const center = (tone.transitCenterFrac ?? 0.5) * (n - 1);
      const sigmaIdx = Math.max(2.5, (tau * 0.55) / dt);
      const inv2Sig2 = 1 / (2 * sigmaIdx * sigmaIdx);
      const envNorm = fillGaussianEnvelope(n, center, inv2Sig2, env);
      for (let i = 0; i < n; i++) {
        const w = env[i]! * envNorm;
        re[i] = re[i]! + ar * w;
        im[i] = im[i]! + ai * w;
        const next = ar * c - ai * s;
        ai = ar * s + ai * c;
        ar = next;
      }
    } else {
      for (let i = 0; i < n; i++) {
        re[i] = re[i]! + ar;
        im[i] = im[i]! + ai;
        const next = ar * c - ai * s;
        ai = ar * s + ai * c;
        ar = next;
      }
    }
  }
}

/**
 * Complex baseband from discrete slow-time phase increments 2*pi*(2*f0*v/c)/PRF.
 * Aliasing emerges directly from discrete slow-time sampling whenever |v| > c*PRF/(4*f0),
 * finite scatterer dwell time modulates amplitude across the packet for physical transit broadening,
 * and axial acceleration integrates exact quadratic slow-time phase (intra-packet Doppler chirp).
 */
export function synthesizeIq(
  tones: readonly IqTone[],
  frequencyMHz: number,
  prfHz: number,
  timeS: number,
  re: Float64Array,
  im: Float64Array,
): void {
  synthesizeIqRange(tones, tones.length, frequencyMHz, prfHz, timeS, re, im);
}

const PACKET = SPECTRAL_BINS;
/**
 * Long coherent reference packet for the quantitative ensemble (automatic traces).
 * PW captures at most 128 pulses. Padding the FFT to 256 points interpolates
 * the display grid. Only the active dwell determines frequency resolution.
 */
const MAX_SLOW_TIME_WINDOW_S = 0.032;
/**
 * Low-PRF tissue Doppler (`isTdi = true`) uses a Blackman slow-time window (-58 dB sidelobes vs
 * Hann -31.5 dB) with ~95 ms max dwell (≥ 60 pulses; Blackman FWHM ~34 ms) so normal TDI keeps
 * razor-narrow velocity resolution with zero diastasis leakage while low-PRF HFrEF (~650 Hz)
 * stays under ~95 ms instead of over-smoothing e′ and a′ at 148 ms.
 */
const TDI_MAX_SLOW_TIME_WINDOW_S = 0.095;
const TDI_MIN_ACTIVE_PULSES = 60;
const MAX_ACTIVE_PULSES = SPECTRAL_PACKET_PULSES;
const CW_MAX_ACTIVE_SAMPLES = 256;
const MIN_ACTIVE_PULSES = 32;
const REALIZATIONS = 8;

export function activeSamplesFor(fsHz: number, mode: 'cw' | 'pw' | 'tdi'): number {
  const tissue = mode === 'tdi';
  const limit = mode === 'cw' ? CW_MAX_ACTIVE_SAMPLES : MAX_ACTIVE_PULSES;
  const duration = tissue ? TDI_MAX_SLOW_TIME_WINDOW_S : MAX_SLOW_TIME_WINDOW_S;
  return Math.max(tissue ? TDI_MIN_ACTIVE_PULSES : MIN_ACTIVE_PULSES,
    Math.min(limit, Math.round(fsHz * duration)));
}

/** Short overlapping sub-packets for display. The reference PSD already
 * resolves the velocity distribution, so this dwell controls grain, not the
 * linewidth of a rigidly translating wall. Two half-overlapping windows
 * fit the circular sample buffer even at high PRF. */
export function displayPacketSamplesFor(fsHz: number, mode: 'pw' | 'tdi' | 'cw'): number {
  // Continuous sampling allows a longer Hann support. L + L/2 must
  // still fit in one ring, including at the highest CW sampling rate.
  if (mode === 'cw') return 2 * Math.min(Math.floor(PACKET / 3), Math.max(6, Math.round(fsHz * 0.004)));
  const dwell = mode === 'tdi' ? 0.024 : 0.012;
  return 2 * Math.max(6, Math.min(MAX_ACTIVE_PULSES / 2, Math.round(fsHz * dwell / 2)));
}

// 7-point midpoint quadrature of |N(0,1)|: Phi^-1((1 + (k+0.5)/7)/2).
// Eliminates discrete micro-striations while preserving exact modal peak location.
const HALF_NORMAL_QUANTILES = [
  0.08964234601606024, 0.2718802221644888, 0.4637080482311739, 0.6744897501960817,
  0.9208229761614358, 1.2418670193638584, 1.8027428562655142,
] as const;
// Symmetric, unit-variance tissue offsets: preserve both moments of the cell.
const tissueOffsets = [0, -0.34, 0.34, -0.74, 0.74, -1.26, 1.26];
const rms = Math.sqrt(tissueOffsets.reduce((sum, q) => sum + q * q, 0) / tissueOffsets.length);
const TDI_SYMM_QUANTILES = tissueOffsets.map(q => q / rms);
const MICROSCATTERERS = HALF_NORMAL_QUANTILES.length;
const re = new Float64Array(PACKET),
  im = new Float64Array(PACKET);
const tissuePower = new Float64Array(PACKET);
const tonePool: IqTone[] = [];
let smpScratchCap = 0;
let smpAperture = new Float64Array(0);
let smpTau = new Float64Array(0);
let smpBaseAccel = new Float64Array(0);
let smpTurbFill = new Float64Array(0);
let smpPeripheralShare = new Float64Array(0);
let smpSubPower = new Float64Array(0);
function ensureSmpScratch(n: number): void {
  if (n <= smpScratchCap) return;
  smpScratchCap = Math.max(n, 64);
  smpAperture = new Float64Array(smpScratchCap);
  smpTau = new Float64Array(smpScratchCap);
  smpBaseAccel = new Float64Array(smpScratchCap);
  smpTurbFill = new Float64Array(smpScratchCap);
  smpPeripheralShare = new Float64Array(smpScratchCap);
  smpSubPower = new Float64Array(smpScratchCap);
}
const hannCache = new Map<number, { win: Float64Array; power: number }>();
const blackmanCache = new Map<number, { win: Float64Array; power: number }>();
export function hannWindowFor(len: number): { win: Float64Array; power: number } {
  let entry = hannCache.get(len);
  if (!entry) {
    const win = Float64Array.from(
      { length: len },
      (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / len),
    );
    let power = 0;
    for (let i = 0; i < len; i++) power += win[i]! * win[i]!;
    entry = { win, power };
    hannCache.set(len, entry);
  }
  return entry;
}
export function blackmanWindowFor(len: number): { win: Float64Array; power: number } {
  let entry = blackmanCache.get(len);
  if (!entry) {
    const win = Float64Array.from(
      { length: len },
      (_, i) =>
        0.42 -
        0.5 * Math.cos((2 * Math.PI * i) / len) +
        0.08 * Math.cos((4 * Math.PI * i) / len),
    );
    let power = 0;
    for (let i = 0; i < len; i++) power += win[i]! * win[i]!;
    entry = { win, power };
    blackmanCache.set(len, entry);
  }
  return entry;
}

/**
 * IQ → Hann/Blackman window → FFT power → smooth high-pass sampled-frequency wall filter → displayed bins.
 * Depth-dependent PRF cap (`gateDepthCm`) enforces true physical Nyquist aliasing directly during
 * slow-time sampling, and finite sample-volume transit time broadens fast/short-gate echoes naturally.
 */
export function accumulatePulsedSpectrum(
  samples: readonly VelocitySample[],
  s: SpectralSettings,
  frequencyMHz: number,
  seed: number,
  timeS: number,
  out: Float32Array,
  gateDepthCm?: number,
  focusCm = 9,
  isTdi = false,
  shearMps = 0,
): void {
  const { prfHz, effectiveScaleMps } = pulsedPacketTiming(
    s.scaleMps,
    frequencyMHz,
    MAX_ACTIVE_PULSES,
    gateDepthCm,
    s.gateLengthCm,
    Boolean(s.hprf),
  );
  const activePulses = activeSamplesFor(prfHz, isTdi ? 'tdi' : 'pw');
  const activeDurationS = activePulses / prfHz;
  const inverseHalfDwell = 2 / activeDurationS;
  const chirpLimit = 1.73 * SPEED_OF_SOUND_MPS / (2e6 * frequencyMHz * activeDurationS ** 2);
  const { win, power: activeWinPower } = isTdi
    ? blackmanWindowFor(activePulses)
    : hannWindowFor(activePulses);
  const activeRe = activePulses === PACKET ? re : re.subarray(0, activePulses);
  const activeIm = activePulses === PACKET ? im : im.subarray(0, activePulses);
  // Display mapping uses the physical Nyquist span when depth-limited so wrapped bins align with the scale.
  const effectiveSettings =
    effectiveScaleMps < s.scaleMps ? { ...s, scaleMps: effectiveScaleMps } : s;
  const { vMin, vMax } = spectralRange(effectiveSettings),
    span = vMax - vMin;
  out.fill(0);
  // PW and TDI Walsh averaging is a sum of powers of eight orthogonal tone groups
  // (Parseval). Synthesize each tone once in its own group instead of eight
  // times with reversed signs. This is the expectation, not a measurement.
  const packetSeed = seed | 0;
  // A Blackman lobe straddles several FFT cells even for a static target.
  // Bound its frequency by motion over the central part of the packet,
  // including fast reversals. The central 36% of dwell contains about
  // 87% of the Blackman packet's power.
  let tissueSpeed = 0;
  tissuePower.fill(0);
  // Precompute sample-invariant physics once across all 8 Walsh ensembles.
  const nSamples = samples.length;
  ensureSmpScratch(nSamples);
  for (let j = 0; j < nSamples; j++) {
    const p = samples[j]!;
    if (!(p.weight > 0)) continue;
    const depth = p.depthCm ?? gateDepthCm ?? 8;
    smpAperture[j] =
      p.vPerp && depth > 0 ? (Math.abs(p.vPerp) * (APERTURE_MM / 10)) / depth : 0;
    const gateLen = p.gateLengthCm ?? s.gateLengthCm;
    smpTau[j] = scattererTransitTimeS(p.v, p.vPerp ?? 0, depth, p.focusCm ?? focusCm, gateLen);
    const rawAccel = p.accelMps2 ?? 0;
    const baseAccel = isTdi && Math.abs(rawAccel) > chirpLimit
      ? Math.sign(rawAccel) * Math.sqrt(chirpLimit * Math.abs(rawAccel))
      : rawAccel;
    smpBaseAccel[j] = baseAccel;
    const absV = Math.abs(p.v);
    if (isTdi) {
      tissueSpeed = Math.max(
        tissueSpeed,
        absV + 2 * (p.tissueSigmaMps ?? 0) + 0.18 * activeDurationS * Math.abs(baseAccel),
      );
    }
    const dispRamp = Math.min(1, Math.max(0, (p.dispersion - 0.05) / 0.13));
    smpTurbFill[j] = 0.32 + 0.68 * dispRamp * dispRamp * (3 - 2 * dispRamp);
    const peripheralShare = absV > 0.05 ? (p.peripheralPowerFraction ?? 0) : 0;
    smpPeripheralShare[j] = peripheralShare;
    smpSubPower[j] = ((1 - peripheralShare) * p.weight) / MICROSCATTERERS;
  }
  for (let ensemble = 0; ensemble < REALIZATIONS; ensemble++) {
    let ordinal = 0;
    let toneCount = 0;
    for (let j = 0; j < nSamples; j++) {
      const p = samples[j]!;
      if (!(p.weight > 0)) continue;
      const aperture = smpAperture[j]!;
      const tau = smpTau[j]!;
      const baseAccel = smpBaseAccel[j]!;
      const absV = Math.abs(p.v);
      const signV = Math.sign(p.v);
      const hasV = absV > 0.05;
      const turbFill = smpTurbFill[j]!;
      const peripheralShare = smpPeripheralShare[j]!;
      const subPower = smpSubPower[j]!;
      const count = MICROSCATTERERS + (peripheralShare > 0 ? 1 : 0);
      for (let k = 0; k < count; k++) {
        if (ordinal++ % REALIZATIONS !== ensemble) continue;
        const peripheral = k === MICROSCATTERERS;
        // Half-normal deceleration, capped at zero; aperture rays span D/F uniformly.
        const speedDeficit = peripheral
          ? absV * hash3(j, k, 397, packetSeed)
          : Math.min(absV, 0.9 * p.dispersion * turbFill * absV * HALF_NORMAL_QUANTILES[k]!);
        const geometric = aperture * (hash3(j, k, 103, packetSeed) - 0.5);
        // Resolve the coherent tissue population symmetrically about
        // the gate velocity. Slower tethered fibres contribute separately
        // after power accumulation.
        const v =
          isTdi && !peripheral
            ? p.v +
              (p.tissueSigmaMps ?? 0) * TDI_SYMM_QUANTILES[k]! +
              geometric
            : p.v - signV * speedDeficit + geometric;
        const accelScale = hasV ? Math.max(0, Math.min(1.2, v / p.v)) : 1;
        let slot = tonePool[toneCount];
        if (!slot) {
          slot = {
            velocityMps: 0,
            power: 0,
            phaseRad: 0,
            transitTimeS: undefined,
            transitCenterFrac: 0.5,
            accelMps2: 0,
          };
          tonePool[toneCount] = slot;
        }
        slot.velocityMps = v;
        slot.power = peripheral ? peripheralShare * p.weight : subPower;
        slot.phaseRad = 2 * Math.PI * hash3(j, k, 211, packetSeed);
        slot.transitTimeS = tau;
        slot.transitCenterFrac = 0.25 + 0.5 * hash3(j, k, 307, packetSeed);
        // At valve opening a local slope extrapolated over the entire
        // packet can invent a retrograde jet. Bound that chirp at zero
        // unless the gate actually sampled a reversal. Each population
        // still contributes its own signed velocity.
        const accel = baseAccel * accelScale;
        slot.accelMps2 = p.unidirectional
          ? Math.sign(accel) * Math.min(Math.abs(accel), Math.abs(v) * inverseHalfDwell)
          : accel;
        toneCount++;
      }
    }
    // Evaluate expected spectrum at steady packet center `t0 = 0` (eliminating cross-column beat stripes).
    synthesizeIqRange(
      tonePool,
      toneCount,
      frequencyMHz,
      prfHz,
      -activeDurationS / 2,
      activeRe,
      activeIm,
      // A small acceleration is resolvable over a long tissue packet.
      // Applying the blood shortcut here leaves a step on the S′ slopes.
      isTdi ? 0 : 0.25,
    );
    for (let i = 0; i < activePulses; i++) {
      re[i] = re[i]! * win[i]!;
      im[i] = im[i]! * win[i]!;
    }
    if (activePulses < PACKET) {
      re.fill(0, activePulses);
      im.fill(0, activePulses);
    }
    complexFft(re, im);
    for (let k = 0; k < PACKET; k++) tissuePower[k] = tissuePower[k]! + re[k]! * re[k]! + im[k]! * im[k]!;
  }
  const f0Hz = frequencyMHz * 1e6;
  const normDenom = activePulses * activeWinPower;
  if (isTdi && shearMps > 0) {
    // Slow modulation of fibre dispersion across beats, independent
    // of frame rate and of the bulk material trajectory.
    const shear = shearMps * (1 + 0.12 * Math.sin(2 * Math.PI * timeS / 4 + packetSeed));
    spreadTissuePower(tissuePower, re, shear * PACKET / span);
  }
  const finalPower = isTdi && shearMps > 0 ? re : tissuePower;
  for (let k = 0; k < PACKET; k++) {
    const signed = k < PACKET / 2 ? k : k - PACKET;
    // Exact ASE frequency-to-velocity calibration: fd = (signed / N) * PRF -> v = fd * c / (2 * f0).
    const fdHz = (signed / PACKET) * prfHz;
    const sampledVelocity = dopplerVelocityFromShiftHz(fdHz, f0Hz, 1, SPEED_OF_SOUND_MPS);
    const wfGain = isTdi
      ? tissueWallPower(Math.min(Math.abs(sampledVelocity), tissueSpeed), effectiveSettings.wallFilterMps)
      : wallFilterPower(sampledVelocity, effectiveSettings.wallFilterMps);
    if (wfGain <= 0) continue;
    const v = effectiveSettings.invert ? -sampledVelocity : sampledVelocity;
    const b = ((vMax - v) / span) * PACKET - 0.5;
    const floor = Math.floor(b),
      frac = b - floor;
    const power = (finalPower[k]! * wfGain) / normDenom;
    // Baseline is a circular display shift only; it cannot change the wall filter's physical stop band.
    const b0 = ((floor % PACKET) + PACKET) % PACKET,
      b1 = (b0 + 1) % PACKET;
    out[b0] = out[b0]! + power * (1 - frac);
    out[b1] = out[b1]! + power * frac;
  }
}

/** Third-order roll-off keeps low-speed myocardium visible during reversal. */
function tissueWallPower(speed: number, cutoff: number) {
  if (!(cutoff > 0)) return 1;
  const q = (speed / cutoff) ** 2;
  return q * q * q / (1 + q * q * q);
}

/**
 * Unaliased continuous-wave baseband ADC timing covering [-vNyqMps, +vNyqMps] without PRF ceiling.
 * Because CW transmits and receives continuously, there is no round-trip pulse-echo Nyquist limit;
 * the baseband digitizer simply runs fast enough that scatterers inside and beyond the displayed
 * scale do not wrap back onto the opposite channel.
 */
export function continuousWavePacketTiming(
  vNyqMps: number,
  frequencyMHz: number,
  fftSize: number,
): { fsHz: number; vNyqMps: number; durationS: number } {
  const safeVNyq = Math.max(0.1, vNyqMps);
  const fsHz = (4 * frequencyMHz * 1e6 * safeVNyq) / SPEED_OF_SOUND_MPS;
  if (!(fsHz > 0) || !Number.isFinite(fsHz)) throw new Error('Invalid continuous-wave acquisition');
  return { fsHz, vNyqMps: safeVNyq, durationS: fftSize / fsHz };
}

// Integrated velocity deficit of a shear layer. The mixing population
// peaks at half deficit (Beta(4,4)). Entrained blood peaks at 5/7
// (Beta(6,3)). Both have unit mass and feather at *both* ends, so wide
// angular spreads don't paint a step at the slow edge of the jet.
function deficitCdf(x: number, entrained: number): number {
  const x2 = x * x;
  const mixing = 35 + x * (-84 + x * (70 - 20 * x));
  const slow = x2 * (28 + x * (-48 + 21 * x));
  return x2 * x2 * (mixing + entrained * (slow - mixing));
}

/**
 * Expected CW periodogram, in integrated power per displayed velocity bin.
 * The cross terms of independent scatterers vanish in expectation. Integrate
 * the projected cores and the unresolved shear layer directly instead of
 * freezing an eight-realization Monte Carlo draw (and its chance nulls) into
 * the envelope. The overlapping complex measurements are made separately.
 *
 * The receiver downconverts the displayed band before decimation. A source
 * outside it contributes only the part of its distribution inside the band.
 * The active Hann main lobe has RMS width fs/(sqrt(3)·Nactive), irrespective
 * of interpolated FFT length. Approximate that lobe and transit by a Gaussian.
 */
export function accumulateContinuousWaveSpectrum(
  samples: readonly VelocitySample[],
  s: SpectralSettings,
  frequencyMHz: number,
  _seed: number,
  _timeS: number,
  out: Float32Array,
  focusCm = 9,
  /** Full-drive beam-weighted density, kept separate from the trace and audio detector. */
  density?: Float32Array,
  /** Zero-net transfer from coherent to mixed power before clutter rejection. */
  exchange?: Float32Array,
): void {
  out.fill(0);
  density?.fill(0);
  exchange?.fill(0);
  const { vMax, vMin } = spectralRange(s);
  const dv = (vMax - vMin) / PACKET;
  if (!(dv > 0)) return;
  const { fsHz } = continuousWavePacketTiming(s.scaleMps, frequencyMHz, PACKET);
  const n = activeSamplesFor(fsHz, 'cw');
  const resolution = (2 * s.scaleMps) / (Math.sqrt(3) * n);
  const polarity = s.invert ? -1 : 1;
  for (const p of samples) {
    if (!(p.weight > 0)) continue;
    const speed = Math.abs(p.v);
    const perp = Math.abs(p.vPerp ?? 0);
    const depth = Math.max(0.5, p.depthCm ?? 8);
    const tau = scattererTransitTimeS(p.v, perp, depth, p.focusCm ?? focusCm, null);
    const transit = SPEED_OF_SOUND_MPS / (4 * Math.PI * frequencyMHz * 1e6 * tau);
    const aperture = perp * (APERTURE_MM / 10) / (Math.sqrt(12) * depth);
    // Unresolved axial eddies also broaden a perfectly aligned jet.
    const shear = Math.hypot(perp * FAST_JET_SHEAR.growth, 0.012 * speed) * p.dispersion;
    const sigma = Math.sqrt(resolution ** 2 + transit ** 2 + aperture ** 2 + shear ** 2);
    if (speed + 4 * sigma < 0.25 * s.wallFilterMps) continue;
    const centre = (vMax - polarity * p.v) / dv - 0.5;
    const width = sigma / dv;
    // The flow solver supplies the radial velocity contrast at this depth.
    // Combine it with axial dispersion and transit across the pencil. A
    // laminar sample stays a plug, even if observed obliquely.
    const contrast = (p.mixingWidthMps ?? 0) / Math.max(0.1, speed);
    const spread = Math.hypot(p.dispersion, 0.65 * contrast);
    const disturbed = smoothstep(0.04, 0.16, spread);
    const oblique = perp / Math.max(0.1, speed + perp);
    const deficit = (0.78 + 0.19 * smoothstep(0.1, 0.55, spread + oblique)) *
      smoothstep(0.03, 0.27, spread) * speed / dv;
    // Retain a resolved high-speed population even when the surrounding
    // shear layer is fully developed. This is the vena-contracta return.
    const core = 1 - (0.60 * disturbed + 0.16 * smoothstep(0.04, 0.42, spread)) *
      smoothstep(0, 1, deficit);
    const peak = (p.weight * core) / (Math.sqrt(2 * Math.PI) * width);
    const receive = p.cwPowerFactor ?? 1;
    // The trace follows the coherent edge. On the image, transverse
    // mixing redistributes part of its power into the broad population.
    // Retain the near-axis neck where there is little radial contrast.
    const mixed = 0.45 * smoothstep(0, 0.23, contrast) * disturbed * smoothstep(0, 1, deficit);
    const transfer = 0.5 * mixed * (1 - mixed);
    // An intermittent shear layer surrounds even the near-axial neck.
    // Its unresolved velocity fluctuations grow with local jet speed.
    // Keep the total return and the coherent trace detector unchanged.
    const intermittent = 0.27 * smoothstep(0.04, 0.24, spread) * smoothstep(0.4, 1.4, speed);
    const skirt = density && intermittent > 0 ? Math.hypot(2 * width, 0.018 * speed / dv) : 0;
    const broadPeak = skirt ? peak * (width / skirt) : 0;
    // Sample the broad rim to 3.5 of its own standard deviations.
    const traceRadius = 4 * width;
    const radius = skirt ? 3.5 * skirt : traceRadius;
    const lo = Math.max(0, Math.ceil(centre - radius));
    const hi = Math.min(PACKET - 1, Math.floor(centre + radius));
    for (let b = lo; b <= hi; b++) {
      const offset = b - centre;
      const cell = peak * Math.exp(-0.5 * (offset / width) ** 2);
      if (b >= centre - traceRadius && b <= centre + traceRadius) out[b] = out[b]! + cell;
      if (density) {
        const broad = skirt ? broadPeak * Math.exp(-0.5 * (offset / skirt) ** 2) : 0;
        const image = receive * (cell + intermittent * (broad - cell));
        density[b] = density[b]! + (1 - mixed) * image;
        if (exchange) exchange[b] = exchange[b]! - transfer * image;
      }
    }
    if (core === 1) continue;
    const entrained = smoothstep(0.08, 0.81, contrast + oblique + 0.23 * spread);
    const dir = polarity * Math.sign(p.v);
    const end = centre + dir * deficit;
    const first = Math.max(0, Math.round(Math.min(centre, end)));
    const last = Math.min(PACKET - 1, Math.round(Math.max(centre, end)));
    if (last < first) continue;
    const power = p.weight * (1 - core);
    const imagePower = receive * (power + p.weight * core * mixed);
    const transferPower = receive * p.weight * core * transfer;
    // Walk from fast to slow, evaluating each shared bin edge only once.
    let b = dir > 0 ? first : last;
    let x = dir * (b - centre) - 0.5;
    let previous = deficitCdf(Math.max(0, x / deficit), entrained);
    for (let j = first; j <= last; j++, b += dir) {
      x += 1;
      const cumulative = deficitCdf(Math.min(1, x / deficit), entrained);
      const share = cumulative - previous;
      previous = cumulative;
      out[b] = out[b]! + power * share;
      if (density) density[b] = density[b]! + imagePower * share;
      if (exchange) exchange[b] = exchange[b]! + transferPower * share;
    }
  }
  for (let b = 0; b < PACKET; b++) {
    const v = vMax - (b + 0.5) * dv;
    out[b] = out[b]! * clutterFilterPowerResponse(v, s.wallFilterMps);
    if (density) {
      const filter = wallFilterPower(v, s.wallFilterMps);
      density[b] = density[b]! * filter;
      if (exchange) exchange[b] = exchange[b]! * filter;
    }
  }
}
