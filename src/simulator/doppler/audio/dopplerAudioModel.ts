import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { dopplerSignalPowerGain } from '@/simulator/core/acousticOutputModes';
import type { SimOutput, SpectrumAudioBatch } from '@/simulator/core/protocol';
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

/** Number of quadrature bandpass channels per stereo direction (Left = toward, Right = away). */
export const AUDIO_BANDS = 24;

/** Safe audible frequency bounds (Hz) for WebAudio BiquadFilter stability and clinical tone. */
export const AUDIO_MIN_HZ = 85;
export const AUDIO_MAX_HZ = 11500;
/** Frequency (Hz) above which extreme CW jet shifts compress smoothly toward AUDIO_MAX_HZ. */
const AUDIO_COMPRESS_KNEE_HZ = 7500;

export interface DopplerAudioOptions {
  /** The tissue receiver has already filtered the echo before distributing it across velocity bins. */
  tissue?: boolean;
  /** True for pulsed modes (PW/TDI) where frequencies fold across ±PRF/2; false for CW. */
  aliasing?: boolean;
  /**
   * Physical pulse repetition frequency (Hz) for PW/TDI; bounds audible Nyquist pitch to PRF/2, or to the displayed peak
   * when a shifted baseline extends one side of the range past it.
   */
  prfHz?: number;
  /** Wall-filter cutoff velocity (m/s) used to mute low-frequency baseline clutter hum. */
  wallFilterMps?: number;
  /**
   * Factor the console's Doppler power put on the echo power of the column (`dopplerSignalPowerGain` of the acquisition
   * the column was formed at; decision 361). 1, the default, is full power and the calibrated sound.
   */
  signalPower?: number;
  /** Spectral gain (dB) the envelope column was formed with: it sets the brightest bin the receiver noise draws. */
  gainDb?: number;
  /**
   * Physical valve-click intensity for this column (`valveClickSignal().weight`, unscaled by transmit power; 0 in TDI).
   * When present, `clickLevel` comes from this weight via `weightToClickLevel` rather than `occupancyClick`.
   */
  clickWeight?: number;
  /**
   * True when the visual spectral strip is inverted (`spectral.invert`): flips displayed velocity sign before L/R
   * assignment so physical toward-probe flow always stays in Left ear and away-from-probe stays in Right ear.
   */
  invert?: boolean;
  /** Active spectral modality ('pw' | 'cw' | 'tdi') for AudioWorklet / Biquad voicing and transition resets. */
  modality?: 'pw' | 'cw' | 'tdi';
}

export interface DopplerAudioBand {
  /** Bandpass centre frequency (Hz). */
  freqHz: number;
  /** Bandpass Q factor (higher = cleaner tonal laminar whoosh; lower = breathier turbulent hiss). */
  q: number;
  /** Target linear gain for this band (0..1). */
  gain: number;
}

export interface DopplerAudioFrame {
  /** Forward-channel bands (positive displayed velocity -> Left stereo channel). */
  toward: DopplerAudioBand[];
  /** Reverse-channel bands (negative displayed velocity -> Right stereo channel). */
  away: DopplerAudioBand[];
  /** Broadband click transient energy (0..1) when a valve leaflet crosses the sample volume. */
  clickLevel: number;
  /** Estimated spectral turbulence/bandwidth index (0 = narrow laminar, 1 = broadband turbulent). */
  turbulence: number;
  /** Aliasing fold intensity near the ±Nyquist boundary in PW/TDI (0..1). */
  aliasingIntensity: number;
}

/**
 * Maps a raw Doppler shift magnitude (Hz) into the comfortable audible range without folding CW
 * high-velocity jets into WebAudio Nyquist artifacts.
 */
export function mapAudibleDopplerHz(rawHz: number, maxHz = AUDIO_MAX_HZ): number {
  const absHz = Math.max(0, rawHz);
  if (absHz <= AUDIO_COMPRESS_KNEE_HZ) return Math.max(AUDIO_MIN_HZ, Math.min(maxHz, absHz));
  const excess = absHz - AUDIO_COMPRESS_KNEE_HZ;
  const headroom = Math.max(200, maxHz - AUDIO_COMPRESS_KNEE_HZ);
  const compressed = AUDIO_COMPRESS_KNEE_HZ + headroom * (1 - Math.exp(-excess / headroom));
  return Math.max(AUDIO_MIN_HZ, Math.min(maxHz, compressed));
}

/** Band layout of one frame: how a bin's velocity reaches the two nearest bands of its channel. */
interface BandMap {
  bandCenters: Float64Array;
  echoCutoffMps: number;
  noiseCutoffMps: number;
  /** Adds power `p` of a bin displayed at velocity `v` to the bands of its channel (positive → toward). */
  deposit(posPower: Float64Array, negPower: Float64Array, v: number, p: number): void;
}

/** Relative audio floor of the calibrated sound: a bin is heard above max(0.06, 0.14 × the column's brightest bin). */
const audioFloor = (binMax: number): number => Math.max(0.06, binMax * 0.14);
/**
 * Power factor on the bins the receiver noise alone can draw (at or under `envelopeNoiseCeiling`), in both paths: −13 dB,
 * a declared tuning value. The audio floor is relative to the column's brightest bin, so in a column without flow (between
 * the E and A waves, between two jets) it fell under the noise ceiling and the hiss passed as flow, with the most gain of
 * the soft compression: it played about 8 dB under the flow, where the strip, the periodogram of the same Doppler signal,
 * draws it 18–28 dB under (0.1 dB at −10 dB of Doppler power, the flow lost in the hiss). With it the hiss sits about
 * 21 dB under the flow at full power and 11 dB at −10 dB, still rising toward the flow as the power falls. Only echo
 * bins above `envelopeNoiseCeiling` drive occupancy (`turbulence`, `aliasingIntensity`, `occupancyClick`); thermal noise
 * bins keep `HISS_POWER` in band deposit and compression with broadband `qHiss = bandQ(baseBandQ(1, 0), i)` blended by
 * power so silent receiver hiss stays smooth rather than ringing with high-Q comb resonance.
 */
const HISS_POWER = 0.05;
const occupancyTurbulence = (occupancy: number): number =>
  Math.max(0, Math.min(1, (occupancy - 0.06) / 0.35));
const occupancyClick = (occupancy: number, binMax: number): number =>
  occupancy > 0.58 && binMax > 0.35 ? Math.min(1, (occupancy - 0.52) / 0.3) : 0;
/** Unscaled physical valve-click deadzone: trims Gaussian tails without muting reduced-power clicks. */
const CLICK_WEIGHT_DEADZONE = 0.05;
/**
 * Maps an unscaled physical valve-click weight (`valveClickSignal().weight`) and transmit `signalPower`
 * to an audible click transient level (0..1). Deadzone is applied before `Math.sqrt(signalPower)` so
 * reduced-power clicks attenuate smoothly rather than crossing the deadzone early.
 */
export function weightToClickLevel(clickWeight: number, signalPower = 1): number {
  if (!(clickWeight >= CLICK_WEIGHT_DEADZONE) || !(signalPower > 0)) return 0;
  return Math.min(1, clickWeight * 1.4) * Math.sqrt(signalPower);
}
/** Soft power compression preserves quiet diastolic waves while preventing stenotic jets clipping. */
const compressionGain = (totalPower: number): number =>
  0.24 / Math.sqrt(Math.max(1, totalPower * 0.35 + 1));
/** Laminar flows get sharper, more musical bandpass Q; turbulent jets & aliased edges widen Q for harsh hiss. */
const baseBandQ = (turbulence: number, aliasingIntensity: number): number =>
  9.5 - 5.2 * turbulence - 1.8 * aliasingIntensity;
/** Slight Q taper at low frequencies so bandpass response stays warm and responsive. */
const bandQ = (baseQ: number, i: number): number =>
  Math.max(2.2, baseQ * (0.75 + 0.35 * (i / (AUDIO_BANDS - 1))));

/**
 * Velocity distance from 0 m/s below which a Nyquist boundary is ignored for audio aliasing
 * detection: on shifted baselines (e.g. mitral PW [-0.13, +1.07] or LVOT PW [-1.51, +0.19]),
 * the boundary near zero sits right on slow cavity flow / baseline clutter.
 */
function aliasingEdgeFloorMps(wfMps: number, scaleMps: number): number {
  return Math.min((wfMps > 0 ? wfMps : 0.15) + 0.12, 0.75 * scaleMps);
}

/**
 * Edge-band widths for audio aliasing detection on `[vMin, vMax]`:
 * - Unshifted ranges keep the symmetric `0.18 * scaleMps` edge band.
 * - Shifted ranges must straddle 0 m/s (`vMax > 0 && vMin < 0`) and cap each edge band at
 *   `0.35 * |edge|` so slow opposite-direction flow near 0 m/s never bleeds into the boundary;
 *   when the near-zero edge sits inside `edgeFloor`, the band further narrows to `0.10 * scaleMps`
 *   so an unaliased jet on the far side paired with near-zero clutter cannot trigger false wrap.
 */
function aliasingEdgeBands(
  vMin: number,
  vMax: number,
  scaleMps: number,
  edgeFloor: number,
): { shifted: boolean; straddlesZero: boolean; topBand: number; botBand: number } {
  const shifted = Math.abs(vMax + vMin) > 1e-6 * scaleMps;
  const straddlesZero = vMax > 0 && vMin < 0;
  if (!shifted) {
    const band = 0.18 * scaleMps;
    return { shifted: false, straddlesZero, topBand: band, botBand: band };
  }
  const nearEdgeInsideFloor = Math.min(Math.abs(vMin), Math.abs(vMax)) <= edgeFloor;
  const maxBand = (nearEdgeInsideFloor ? 0.1 : 0.18) * scaleMps;
  return {
    shifted: true,
    straddlesZero,
    topBand: Math.min(maxBand, 0.35 * Math.abs(vMax)),
    botBand: Math.min(maxBand, 0.35 * Math.abs(vMin)),
  };
}

/**
 * Compute audio aliasing intensity (0..1) from top and bottom Nyquist-edge power.
 * - On unshifted ranges (both edges at ±scaleMps), ignores boundaries within `aliasingEdgeFloorMps`
 *   of 0 m/s and allows single-edge detection.
 * - On shifted baselines, requires the range to straddle 0 m/s (`vMax > 0 && vMin < 0`) and the
 *   far boundary to clear `aliasingEdgeFloorMps`, then uses the bilateral geometric mean
 *   (`2·√(top·bot)/total`), keeping unidirectional near-zero clutter and same-sign windows at 0
 *   while still detecting genuine wrap across the near-zero boundary (above the wall filter).
 */
function computeAliasingIntensity(
  aliasing: boolean,
  topEdgePower: number,
  botEdgePower: number,
  totalPower: number,
  vMin: number,
  vMax: number,
  scaleMps: number,
  wfMps: number,
): number {
  if (!aliasing || !(totalPower > 1e-5)) return 0;
  const edgeFloor = aliasingEdgeFloorMps(wfMps, scaleMps);
  const shifted = Math.abs(vMax + vMin) > 1e-6 * scaleMps;
  if (shifted) {
    if (!(vMax > 0 && vMin < 0)) return 0;
    if (Math.max(Math.abs(vMax), Math.abs(vMin)) <= edgeFloor) return 0;
    const raw = (2 * Math.sqrt(topEdgePower * botEdgePower)) / totalPower;
    return Math.max(0, Math.min(1, raw));
  }
  const topP = Math.abs(vMax) > edgeFloor ? topEdgePower : 0;
  const botP = Math.abs(vMin) > edgeFloor ? botEdgePower : 0;
  const raw = (topP + botP) / totalPower;
  return Math.max(0, Math.min(1, raw));
}

/**
 * Pure spectral-to-audio quadrature filterbank mapper.
 * Integrates EVERY bin of the 128-bin spectral column (no skipped narrow laminar peaks), maps
 * positive velocities to the forward (left) channel and negative velocities to the reverse (right)
 * channel, enforces depth-dependent PW Nyquist ceiling (f <= PRF/2, extended to the displayed peak by a shifted
 * baseline), and derives turbulence/Q and
 * valve-click transient cues directly from the spectral distribution.
 *
 * Below full power (`opts.signalPower` < 1) the column is heard as a receiver hears it (`reducedPowerFrame`): its
 * echoes quieter by their amplitude, the receiver hiss at its own level, the flow's character that of the full-power
 * column. At full power the sound is the calibrated one, unchanged.
 */
const cleanedColScratch = new Float32Array(SPECTRAL_BINS);
const bandCentersScratch = new Float64Array(AUDIO_BANDS);
const flowPosScratch = new Float64Array(AUDIO_BANDS);
const flowNegScratch = new Float64Array(AUDIO_BANDS);
const hissPosScratch = new Float64Array(AUDIO_BANDS);
const hissNegScratch = new Float64Array(AUDIO_BANDS);

/**
 * Strip the symmetric broadband Gaussian valve-click pedestal injected by `presentSpectralColumn`
 * from a spectral column before feeding the 24 bandpass flow channels so valve transients sound
 * exclusively through the dedicated dual-band click channel without 30 Hz frame-phase flow bursts.
 */
function stripClickPedestal(
  column: ArrayLike<number>,
  vMax: number,
  span: number,
  wfMps: number,
  gainDb: number,
  clickWeight: number | undefined,
): ArrayLike<number> {
  if (!(clickWeight !== undefined && clickWeight > 0) || !(span > 0)) return column;
  const nBins = Math.min(SPECTRAL_BINS, column.length);
  const scaleMps = span / 2;
  const invSigma = 1 / Math.max(1e-4, CLICK_SPREAD * scaleMps);
  const invExp = 1 / ENVELOPE_EXPONENT;
  const envG = envelopeGain({ gainDb });
  // Note: `presentSpectralColumn` auto-normalizes the envelope by `(fullMax + KNEE)/(max + KNEE)`,
  // so `scaledClick` can exceed `clickWeight * signalPower` at reduced power; upper-bound with
  // unscaled `clickWeight * CLICK_LEVEL * envG` while `y > noiseLinear` prevents stripping hiss.
  const maxPedestal = clickWeight * CLICK_LEVEL * envG;
  if (!(maxPedestal > 1e-4)) return column;
  // Receiver noise floor in linear envelope space (`presentSpectralColumn` adds uniform [0, SPECTRAL_NOISE]).
  const noiseLinear = SPECTRAL_NOISE * envG;
  // Estimate the symmetric click pedestal bilaterally (positive vs negative velocities) and take the
  // quieter polarity so a unilateral broadband turbulent CW jet on a shifted baseline is never hollowed out.
  // Because `presentSpectralColumn` adds `clickLevel * g + Uniform[0, SPECTRAL_NOISE]`, the median of
  // `(y - 0.5 * noiseLinear) / g` on the quiet side is an unbiased estimator of `clickLevel` (zero bias at
  // any `signalPower`, preventing leftover click speckles from being amplified in `reducedPowerFrame`).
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
    const amp = column[b] ?? 0;
    // Skip bins saturated at 1.0: their ratio 1/g underestimates the true linear pedestal.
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
    // Include all unsaturated bins (untruncated) so weak reduced-power clicks recover unbiased median A.
    const ratio = (y - 0.5 * noiseLinear) / g;
    if (isPos) posRatios.push(ratio);
    else negRatios.push(ratio);
  }
  // Require both polarities to be observable above the wall filter; on fully one-sided shifted CW
  // ranges we cannot separate a symmetric click pedestal from a unilateral broadband jet.
  if (posEligible === 0 || negEligible === 0) return column;

  // Require BOTH polarities to have at least one core bin strictly above the receiver noise ceiling
  // (`Uniform[0, noiseLinear)` never exceeds `noiseLinear`, and unilateral jets leave the opposite side at 0).
  if ((posCoreTotal > 0 && posCoreAbove === 0) || (negCoreTotal > 0 && negCoreAbove === 0)) {
    return column;
  }

  const sideEst = (ratios: number[], eligible: number, sat: number): number | null => {
    if (ratios.length > 0) {
      ratios.sort((a, b) => a - b);
      const med = ratios[Math.floor(ratios.length * 0.5)]!;
      // Add a small +0.008*envG margin over max(0, median) so weak reduced-power clicks (e.g. -20 dB)
      // and finite-sample Uniform[0, noiseLinear] jitter never leave bins above `envelopeNoiseCeiling`
      // to be amplified by `reducedPowerFrame`.
      return Math.max(0, med) + 0.008 * envG;
    }
    return eligible > 0 && sat > eligible * 0.5 ? maxPedestal : 0;
  };
  const posEst = sideEst(posRatios, posEligible, posSat);
  const negEst = sideEst(negRatios, negEligible, negSat);
  if (posEst === null || negEst === null) return column;
  const est = Math.min(maxPedestal, Math.max(0, Math.min(posEst, negEst)));
  if (!(est > 1e-4)) return column;
  const cleaned = nBins === SPECTRAL_BINS ? cleanedColScratch : new Float32Array(nBins);
  for (let b = 0; b < nBins; b++) {
    const amp = column[b] ?? 0;
    const v = vMax - ((b + 0.5) / nBins) * span;
    if (amp <= 0 || Math.abs(v) < wfMps) {
      cleaned[b] = amp;
      continue;
    }
    const g = Math.exp(-0.5 * (v * invSigma) ** 2);
    const y = Math.pow(amp, invExp) - est * g;
    cleaned[b] = y > 0 ? Math.min(1, Math.pow(y, ENVELOPE_EXPONENT)) : 0;
  }
  return cleaned;
}

export function computeDopplerAudioFrame(
  column: ArrayLike<number> | null,
  vMin: number,
  vMax: number,
  f0Hz: number,
  opts: DopplerAudioOptions = {},
): DopplerAudioFrame {
  const span = vMax - vMin;
  const aliasing = opts.aliasing ?? false;
  // The column is the displayed one, folded into the shifted range, and the channels already follow its sign: the pitch
  // follows it too, up to the displayed peak. A shifted baseline extends one side past ±PRF/2 by the displayed peak over
  // the half span; without a shift the ceiling is exactly PRF/2. (Capped there, the top of a mitral E or LVOT ejection
  // after the auto-scale's shift sounded at one flat pitch.)
  const shiftReach = span > 0 ? Math.max(1, Math.max(Math.abs(vMax), Math.abs(vMin)) / (span / 2)) : 1;
  const nyquistHz = aliasing && opts.prfHz && opts.prfHz > 0 ? (opts.prfHz / 2) * shiftReach : AUDIO_MAX_HZ;
  const ceilingHz = Math.min(AUDIO_MAX_HZ, Math.max(AUDIO_MIN_HZ + 100, nyquistHz));
  const wfMps = Math.max(0, opts.wallFilterMps ?? 0);

  // Maximum displayed velocity magnitude determines the band frequency span on each channel.
  const vPeakSpan = Math.max(Math.abs(vMax), Math.abs(vMin), 0.1);
  const rawMaxHz =
    Number.isFinite(f0Hz) && f0Hz > 0 ? (2 * f0Hz * vPeakSpan) / SPEED_OF_SOUND_MPS : 3500;
  const topFreqHz = mapAudibleDopplerHz(rawMaxHz, ceilingHz);
  const logMin = Math.log(AUDIO_MIN_HZ);
  const logSpan = Math.max(0.2, Math.log(Math.max(AUDIO_MIN_HZ * 1.25, topFreqHz)) - logMin);

  // Quasi-logarithmic frequency centres give fine low-frequency resolution for TDI/venous/mitral
  // flows while covering high-pitched stenotic CW jets smoothly.
  const bandCenters = bandCentersScratch;
  for (let i = 0; i < AUDIO_BANDS; i++) {
    const frac = (i + 0.5) / AUDIO_BANDS;
    bandCenters[i] = Math.exp(logMin + frac * logSpan);
  }
  const invert = opts.invert === true;
  // Keep TDI echoes whose bins straddle the receiver cutoff. The sound
  // lifts slow tissue to AUDIO_MIN_HZ. Piling all the noise below that
  // frequency into the same band would mask weak tissue returns at IVCT.
  const cutoff = wfMps * 0.85;
  const tissueHalfBin = opts.tissue && column?.length ? span / (2 * Math.min(SPECTRAL_BINS, column.length)) : 0;
  const bands: BandMap = {
    bandCenters,
    echoCutoffMps: cutoff - tissueHalfBin,
    noiseCutoffMps: opts.tissue && f0Hz > 0
      ? Math.max(cutoff, AUDIO_MIN_HZ * SPEED_OF_SOUND_MPS / (2 * f0Hz))
      : cutoff,
    deposit(posPower, negPower, v, p) {
      const rawFd = (2 * f0Hz * Math.abs(v)) / SPEED_OF_SOUND_MPS;
      const fHz = mapAudibleDopplerHz(rawFd, ceilingHz);
      const pos = ((Math.log(Math.max(AUDIO_MIN_HZ, fHz)) - logMin) / logSpan) * AUDIO_BANDS - 0.5;
      const i0 = Math.max(0, Math.min(AUDIO_BANDS - 1, Math.floor(pos)));
      const i1 = Math.min(AUDIO_BANDS - 1, i0 + 1);
      const frac = Math.max(0, Math.min(1, pos - i0));
      const target = (invert ? v < 0 : v >= 0) ? posPower : negPower;
      target[i0] = target[i0]! + p * (1 - frac);
      target[i1] = target[i1]! + p * frac;
    },
  };

  const signalPower = opts.signalPower ?? 1;
  const hasColumn = Boolean(column && Number.isFinite(f0Hz) && f0Hz > 0 && span > 0);
  const flowColumn = hasColumn
    ? stripClickPedestal(column!, vMax, span, wfMps, opts.gainDb ?? 0, opts.clickWeight)
    : null;
  if (signalPower < 1 && signalPower > 0 && hasColumn)
    return reducedPowerFrame(
      flowColumn!,
      vMax,
      span,
      aliasing,
      wfMps,
      signalPower,
      opts.gainDb ?? 0,
      bands,
      opts.clickWeight,
    );

  const flowPos = flowPosScratch;
  const flowNeg = flowNegScratch;
  const hissPos = hissPosScratch;
  const hissNeg = hissNegScratch;
  flowPos.fill(0);
  flowNeg.fill(0);
  hissPos.fill(0);
  hissNeg.fill(0);

  let totalPower = 0;
  let echoPower = 0;
  let activeBins = 0;
  let topEdgePower = 0;
  let botEdgePower = 0;
  let binMax = 0;
  const scaleMps = span / 2;

  if (hasColumn && flowColumn) {
    const nBins = Math.min(SPECTRAL_BINS, flowColumn.length);
    for (let b = 0; b < nBins; b++) {
      const amp = flowColumn[b] ?? 0;
      if (amp > binMax) binMax = amp;
    }
    const noiseFloor = audioFloor(binMax);
    const noiseCeiling = envelopeNoiseCeiling({ gainDb: opts.gainDb ?? 0 });
    const edgeFloor = aliasingEdgeFloorMps(wfMps, scaleMps);
    const { shifted, straddlesZero, topBand, botBand } = aliasingEdgeBands(vMin, vMax, scaleMps, edgeFloor);

    for (let b = 0; b < nBins; b++) {
      const amp = flowColumn[b] ?? 0;
      if (amp <= noiseFloor) continue;
      const v = vMax - ((b + 0.5) / nBins) * span;
      const isEcho = amp > noiseCeiling;
      if (Math.abs(v) < (isEcho ? bands.echoCutoffMps : bands.noiseCutoffMps)) continue;

      const excess = (amp - noiseFloor) / Math.max(1e-4, 1 - noiseFloor);
      const p = excess * excess * (isEcho ? 1 : HISS_POWER);
      totalPower += p;

      if (isEcho) {
        echoPower += p;
        activeBins++;
        // In PW/TDI, energy hugging the top/bottom Nyquist fold indicates wrap; shifted ranges
        // require straddling 0 m/s, narrow each edge band to stay clear of slow opposite flow,
        // and rely on the bilateral geometric mean.
        if (aliasing && (shifted ? straddlesZero : Math.abs(v) > edgeFloor)) {
          if (vMax - v < topBand && (vMax <= 0 || v > 0)) topEdgePower += p;
          if (v - vMin < botBand && (vMin >= 0 || v < 0)) botEdgePower += p;
        }
        bands.deposit(flowPos, flowNeg, v, p);
      } else {
        bands.deposit(hissPos, hissNeg, v, p);
      }
    }
  }

  // Bandwidth occupancy distinguishes laminar flow (narrow) from turbulent jets & valve clicks (wide).
  const occupancy = activeBins / SPECTRAL_BINS;
  const clickLevel =
    hasColumn && opts.clickWeight !== undefined
      ? weightToClickLevel(opts.clickWeight, signalPower)
      : occupancyClick(occupancy, binMax);
  const turbulence = occupancyTurbulence(occupancy);
  const aliasingIntensity = computeAliasingIntensity(
    aliasing,
    topEdgePower,
    botEdgePower,
    echoPower,
    vMin,
    vMax,
    scaleMps,
    wfMps,
  );

  // Laminar flows get sharper, more musical bandpass Q; turbulent jets & aliased edges widen Q for
  // authentic harsh blood-scatterer hiss, while thermal receiver hiss keeps broadband Q (~4.3).
  const flowBaseQ = baseBandQ(turbulence, aliasingIntensity);
  const hissBaseQ = baseBandQ(1, 0);
  const toward: DopplerAudioBand[] = new Array(AUDIO_BANDS);
  const away: DopplerAudioBand[] = new Array(AUDIO_BANDS);

  // Soft power compression preserves quiet diastolic waves while preventing stenotic jets clipping.
  const gainScale = compressionGain(totalPower);
  const scale2 = gainScale * gainScale;

  const band = (i: number, flowP: number, hissP: number): DopplerAudioBand => {
    const wFlow = flowP * scale2;
    const wHiss = hissP * scale2;
    const qFlow = bandQ(flowBaseQ, i);
    const qHiss = bandQ(hissBaseQ, i);
    const w = wFlow + wHiss;
    return {
      freqHz: bandCenters[i]!,
      q: w > 0 ? (wFlow * qFlow + wHiss * qHiss) / w : activeBins > 0 ? qFlow : qHiss,
      gain: Math.min(0.45, Math.sqrt(w)),
    };
  };

  for (let i = 0; i < AUDIO_BANDS; i++) {
    toward[i] = band(i, flowPos[i]!, hissPos[i]!);
    away[i] = band(i, flowNeg[i]!, hissNeg[i]!);
  }

  return {
    toward,
    away,
    clickLevel,
    turbulence,
    aliasingIntensity,
  };
}

/** Mean of the receiver noise a bin of the envelope carries before its gain (uniform up to SPECTRAL_NOISE). */
const NOISE_MEAN = SPECTRAL_NOISE / 2;
const fullScratch = new Float64Array(SPECTRAL_BINS);
const echoScratch = new Uint8Array(SPECTRAL_BINS);

/**
 * The sound of an envelope column formed at `signalPower` < 1 of the full transmit power (decision 361), as a receiver
 * with a fixed gain hears it. The envelope renormalises every column through its knee (`presentSpectralColumn`) and the
 * calibrated sound adds a floor relative to the column's peak and a soft compression: a weaker column read as it stands
 * sounded almost as loud as at full power, and its receiver noise, passing a floor set against the weaker peak, counted
 * as flow (the mitral inflow of the normal case went from turbulence 0.50 to 0.98 at −10 dB). Here:
 * - The echoes are the bins above the brightest the noise alone can draw (`envelopeNoiseCeiling`), less the noise's
 *   mean; the knee's renormalisation is undone for them (`envelopeFullPowerFactor`): the full-power column. (Taking only
 *   the envelope's bins, 1.5× that ceiling, left the weak skirts of a fading flow to the hiss, which then grew louder
 *   with the cut: the CW flow sounded 0.6 dB louder at −10 dB than at −6 dB.)
 * - The full-power column is what the calibrated sound reads of the flow: its floor, its occupancy (turbulence, Q, the
 *   valve click), its aliasing and its compression. A laminar flow keeps its character while it stands above the noise.
 * - The flow is heard through those gains at the amplitude its echoes reach the probe with: √signalPower of its
 *   full-power sound, its power falling with the transmit's. The valve click too.
 * - The receiver hiss (the bins under the envelope) is read as the calibrated sound reads the noise of a column, on the
 *   column as presented: masked and compressed by the echoes as the envelope draws them at this power. The knee draws a
 *   column by its echoes' signal-to-noise ratio, so a strong echo still masks the hiss at a reduced power, as it stands
 *   on the screen, and a weak one lets it fill in, up to the level a column without echoes has at full power, which
 *   therefore sounds as it does at full power. The echoes compress it at the power they are heard with: a faint flow
 *   that still stands on the screen no longer squeezes the hiss below what a column without flow lets through, so a
 *   step with flow is never quieter than one without. (Masking it with the full-power column scaled by signalPower, which the
 *   knee has renormalised to the same peak whatever the echo's strength, let the hiss in below −5 dB under any echo:
 *   strong laminar CW columns, their envelope standing at 0.9, grew 2–9 dB louder, and the TDI tone turned to hiss.)
 * Each band takes the Q of what it carries, the flow's or the hiss's, weighted by their powers in it. As signalPower
 * reaches 1 the two columns become the envelope column and the sound the calibrated one.
 */
function reducedPowerFrame(
  column: ArrayLike<number>,
  vMax: number,
  span: number,
  aliasing: boolean,
  wfMps: number,
  signalPower: number,
  gainDb: number,
  bands: BandMap,
  clickWeight?: number,
): DopplerAudioFrame {
  const nBins = Math.min(SPECTRAL_BINS, column.length);
  const g = envelopeGain({ gainDb });
  const echoFloor = envelopeNoiseCeiling({ gainDb });
  /** Level of an envelope bin before compression and gain: echo + click + receiver noise. */
  const level = (e: number): number => Math.pow(e, 1 / ENVELOPE_EXPONENT) / g;
  const envelope = (lvl: number): number =>
    Math.min(1, Math.pow(Math.max(0, lvl * g), ENVELOPE_EXPONENT));

  let binMax = 0;
  for (let b = 0; b < nBins; b++) binMax = Math.max(binMax, column[b] ?? 0);
  const echoPeak = binMax > echoFloor ? Math.max(0, level(binMax) - NOISE_MEAN) : 0;
  const k = echoPeak > 0 ? envelopeFullPowerFactor(echoPeak, signalPower) : 1;

  // the full-power column: the echoes at full power, the knee's renormalisation undone, over the mean of the noise; the
  // bins under the envelope, noise, as they are. The column as presented masks the hiss.
  const full = fullScratch;
  const isEcho = echoScratch;
  let fullMax = 0;
  for (let b = 0; b < nBins; b++) {
    const e = column[b] ?? 0;
    if (e > echoFloor) {
      const echo = Math.max(0, level(e) - NOISE_MEAN) * k;
      full[b] = envelope(echo + NOISE_MEAN);
      isEcho[b] = 1;
    } else {
      full[b] = e;
      isEcho[b] = 0;
    }
    fullMax = Math.max(fullMax, full[b]!);
  }
  const fullFloor = audioFloor(fullMax);
  const receivedFloor = audioFloor(binMax);
  const scaleMps = span / 2;
  const vMin = vMax - span;
  const edgeFloor = aliasingEdgeFloorMps(wfMps, scaleMps);
  const { shifted, straddlesZero, topBand, botBand } = aliasingEdgeBands(vMin, vMax, scaleMps, edgeFloor);

  const flowPos = flowPosScratch;
  const flowNeg = flowNegScratch;
  const hissPos = hissPosScratch;
  const hissNeg = hissNegScratch;
  flowPos.fill(0);
  flowNeg.fill(0);
  hissPos.fill(0);
  hissNeg.fill(0);
  let fullTotal = 0;
  let fullEchoPower = 0;
  let fullActive = 0;
  let fullTopEdge = 0;
  let fullBotEdge = 0;
  let receivedTotal = 0;
  let echoes = 0;
  for (let b = 0; b < nBins; b++) {
    const v = vMax - ((b + 0.5) / nBins) * span;
    if (Math.abs(v) < (isEcho[b] ? bands.echoCutoffMps : bands.noiseCutoffMps)) continue;
    const canEdge = aliasing && (shifted ? straddlesZero : Math.abs(v) > edgeFloor);
    const atTop = canEdge && vMax - v < topBand && (vMax <= 0 || v > 0);
    const atBot = canEdge && v - vMin < botBand && (vMin >= 0 || v < 0);
    // the full-power column as the calibrated sound reads it: occupancy, aliasing, compression and the flow's bands
    if (full[b]! > fullFloor) {
      const excess = (full[b]! - fullFloor) / Math.max(1e-4, 1 - fullFloor);
      // a non-echo bin is hiss, counted at HISS_POWER in compression/bands only, never in turbulence or aliasing
      const p = excess * excess * (isEcho[b] ? 1 : HISS_POWER);
      fullTotal += p;
      if (isEcho[b]) {
        fullEchoPower += p;
        fullActive++;
        if (atTop) fullTopEdge += p;
        if (atBot) fullBotEdge += p;
        echoes++;
        bands.deposit(flowPos, flowNeg, v, p);
      }
    }
    // the column as presented: what masks the hiss, and the hiss's bands; its echoes compress the hiss at the power
    // they are heard with, so a flow that has faded from the sound no longer holds the hiss under it
    const presented = column[b] ?? 0;
    if (presented > receivedFloor) {
      const excess = (presented - receivedFloor) / Math.max(1e-4, 1 - receivedFloor);
      const p = excess * excess * (isEcho[b] ? signalPower : HISS_POWER);
      receivedTotal += p;
      if (!isEcho[b]) bands.deposit(hissPos, hissNeg, v, p);
    }
  }

  const fullOccupancy = fullActive / SPECTRAL_BINS;
  const turbulence = occupancyTurbulence(fullOccupancy);
  const aliasingIntensity = computeAliasingIntensity(
    aliasing,
    fullTopEdge,
    fullBotEdge,
    fullEchoPower,
    vMin,
    vMax,
    scaleMps,
    wfMps,
  );
  const flowBaseQ = baseBandQ(turbulence, aliasingIntensity);
  const hissBaseQ = baseBandQ(1, 0);
  const flowScale = compressionGain(fullTotal);
  const hissScale = compressionGain(receivedTotal);
  // echo power reaches the probe at signalPower of its full-power value: the sound, an amplitude, at its square root
  const flowWeight = signalPower * flowScale * flowScale;
  const hissWeight = hissScale * hissScale;

  const band = (i: number, flowPower: number, hissPower: number): DopplerAudioBand => {
    const wFlow = flowPower * flowWeight;
    const wHiss = hissPower * hissWeight;
    const qFlow = bandQ(flowBaseQ, i);
    const qHiss = bandQ(hissBaseQ, i);
    const w = wFlow + wHiss;
    return {
      freqHz: bands.bandCenters[i]!,
      q: w > 0 ? (wFlow * qFlow + wHiss * qHiss) / w : echoes > 0 ? qFlow : qHiss,
      gain: Math.min(0.45, Math.sqrt(w)),
    };
  };
  const toward: DopplerAudioBand[] = new Array(AUDIO_BANDS);
  const away: DopplerAudioBand[] = new Array(AUDIO_BANDS);
  for (let i = 0; i < AUDIO_BANDS; i++) {
    toward[i] = band(i, flowPos[i]!, hissPos[i]!);
    away[i] = band(i, flowNeg[i]!, hissNeg[i]!);
  }
  return {
    toward,
    away,
    // the click is an echo of the same transmit, heard at its amplitude
    clickLevel:
      clickWeight !== undefined
        ? weightToClickLevel(clickWeight, signalPower)
        : occupancyClick(fullOccupancy, fullMax) * Math.sqrt(signalPower),
    turbulence,
    aliasingIntensity,
  };
}

/**
 * The valve click the sound strikes for one frame: the loudest click level among the click runs (consecutive columns
 * with a click level) that begin in `levels`, the click levels of the strip columns written since the previous frame in
 * time order; 0 when none begins. `before` is the level of the column written just before them: a run it belongs to was
 * struck with the previous frame, so a click across two frames is struck once.
 */
export function clickStrike(levels: ArrayLike<number>, before = 0): number {
  let struck = before > 0;
  let floor = before;
  let strike = 0;
  for (let i = 0; i < levels.length; i++) {
    const level = levels[i]!;
    if (!(level > 0)) {
      struck = false;
      floor = 0;
    } else {
      if (struck) {
        // Allow re-striking when a continuing run rises sharply (e.g. a Gaussian leading tail split
        // across a 30 Hz frame boundary before the peak click).
        if (level >= floor * 2.5) struck = false;
        else if (level < floor) floor = level;
      }
      if (!struck) strike = Math.max(strike, level);
    }
  }
  return strike;
}

/**
 * The valve click struck by the strip columns written since the previous frame (`StripEngine.takeNewColumns`), each
 * column's click level read as the sound reads a column (`computeDopplerAudioFrame`, the frame's acquisition and Doppler
 * power included). When physical `clickWeights` are present, uses `weightToClickLevel` directly; otherwise falls back to
 * `computeDopplerAudioFrame` for backward compatibility.
 */
export function stripClickStrike(
  fresh: {
    before: ArrayLike<number> | null;
    columns: readonly ArrayLike<number>[];
    beforeClickWeight?: number;
    clickWeights?: ArrayLike<number>;
  },
  vMin: number,
  vMax: number,
  f0Hz: number,
  opts: DopplerAudioOptions = {},
): number {
  if (!fresh.columns.length) return 0;
  if (fresh.clickWeights && fresh.clickWeights.length >= fresh.columns.length) {
    if (!Number.isFinite(f0Hz) || !(f0Hz > 0) || !(vMax > vMin)) return 0;
    const signalPower = opts.signalPower ?? 1;
    const levels = new Float64Array(fresh.columns.length);
    for (let i = 0; i < fresh.columns.length; i++) {
      levels[i] = weightToClickLevel(fresh.clickWeights[i]!, signalPower);
    }
    const before =
      fresh.beforeClickWeight !== undefined
        ? weightToClickLevel(fresh.beforeClickWeight, signalPower)
        : 0;
    return clickStrike(levels, before);
  }
  const level = (column: ArrayLike<number>): number =>
    computeDopplerAudioFrame(column, vMin, vMax, f0Hz, opts).clickLevel;
  return clickStrike(fresh.columns.map(level), fresh.before ? level(fresh.before) : 0);
}

/** What the player is given for one frame: the column to hear (null: silence), its velocity range and frequency. */
export interface DopplerAudioInput {
  column: Float32Array | null;
  /**
   * The valve click to strike once (`SimOutput.spectrumClick`); 0 when none, and on a frozen strip; null when no column
   * was written since the previous frame: the click channel goes on as it was.
   */
  clickStrike: number | null;
  vMin: number;
  vMax: number;
  f0Hz: number;
  /** True when the visual spectral strip is inverted so L/R stereo stays anchored to physical probe direction. */
  invert?: boolean;
  /** Sub-frame spectral columns & directional valve clicks for off-main-thread AudioWorklet synthesis. */
  audioBatch?: SpectrumAudioBatch;
  opts: DopplerAudioOptions;
}

/** The fields of a simulator frame the Doppler audio is fed from. */
export type DopplerAudioSource = Pick<
  SimOutput,
  | 'frozen'
  | 'strip'
  | 'spectrumColumn'
  | 'spectrumClick'
  | 'spectrumClickWeight'
  | 'spectrumAudioBatch'
  | 'spectralRange'
  | 'acquisition'
>;

/**
 * The Doppler audio's input from a frame of the simulator, as the app feeds the player: the newest envelope column of a
 * live spectral strip and the valve click struck since the previous frame (a frozen strip makes no sound), its velocity
 * range and transmit frequency, the strip's aliasing,
 * PRF and wall filter, and the Doppler power and spectral gain of the frame's acquisition: the column's echoes reached
 * the probe at that power (decision 361). The acquisition is that of the newest 2D frame of the duplex, at most one 2D
 * frame behind the column after a change of power. Without an acquisition the sound is the full-power one.
 */
export function dopplerAudioInput(out: DopplerAudioSource): DopplerAudioInput {
  const live = !out.frozen && out.strip.kind === 'spectral';
  const acquisition = out.acquisition;
  const modality =
    acquisition?.modality === 'pw' ||
    acquisition?.modality === 'cw' ||
    acquisition?.modality === 'tdi'
      ? acquisition.modality
      : undefined;
  const invert = Boolean(acquisition?.spectral.invert);
  return {
    column: live ? out.spectrumColumn : null,
    clickStrike: live ? (out.spectrumClick ?? null) : 0,
    vMin: out.spectralRange.vMin,
    vMax: out.spectralRange.vMax,
    f0Hz: (out.strip.frequencyMHz ?? 0) * 1e6,
    ...(invert ? { invert: true } : {}),
    ...(live && out.spectrumAudioBatch ? { audioBatch: out.spectrumAudioBatch } : {}),
    opts: {
      ...(modality === 'tdi' ? { tissue: true } : {}),
      ...(modality ? { modality } : {}),
      ...(invert ? { invert: true } : {}),
      aliasing: out.strip.aliasing,
      prfHz: out.strip.prfHz,
      wallFilterMps: out.strip.wallFilterMps,
      signalPower: live && acquisition ? dopplerSignalPowerGain(acquisition) : 1,
      gainDb: acquisition?.spectral.gainDb ?? 0,
      ...(live && out.spectrumClickWeight !== undefined
        ? { clickWeight: out.spectrumClickWeight }
        : {}),
    },
  };
}
