import { aliasVelocity } from '@/clinical/formulas';
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { hash3 } from '@/core/random';
import { APERTURE_MM } from '@/simulator/probe/transducer';
import type { StripTintMapChoice } from '@/simulator/renderer/postprocess/tintMap';
import {
  clutterFilterPowerResponse,
  wallFilterPower,
  depthLimitedPulsedAcquisition,
  transitBroadeningMps,
} from './scatteringModel';

/**
 * Spectral Doppler column generation (spec 62): velocity distribution → histogram over the
 * displayed velocity range, with intrinsic spectral broadening, turbulence broadening, wall
 * filter, aliasing wrap, gain and noise. Deterministic per column index.
 */
export interface SpectralSettings {
  scaleMps: number; // ±Nyquist (before baseline shift)
  baselineShiftMps: number; // positive shifts the baseline down (more room for positive velocities)
  wallFilterMps: number;
  /** Display-only, as `reject`: applied when the strip is painted (`spectralDisplayLevel`), never to the envelope. */
  gainDb: number;
  sweepSpeedMmPerS: number; // 25 / 50 / 100
  gateLengthCm: number; // PW and TDI
  invert: boolean;
  audioOn: boolean;
  volume: number;
  /** Optional High-PRF (HPRF) pulsed Doppler mode: raises Nyquist up to 3× at deep gates with physical range-ambiguity ghost gates. */
  hprf?: boolean;
  /** Postprocess background floor rejection threshold in [0, 0.5] (display-only; never alters envelope/auto-trace). */
  reject?: number;
  /** Independent presentation-only chroma tint for spectral & M-mode strips ('inherit' follows 2D tint). */
  stripTintMap?: StripTintMapChoice;
  /**
   * Transmit power of the spectral Doppler bursts (PW, TDI) or continuous wave (dB re the full drive, −20…0; absent = 0).
   * The square of the relative drive (`dopplerSignalPowerGain`, under the I_SPTA.3 budget the indices give the Doppler)
   * multiplies every echo of the spectrum — the flow, the valve clicks and the diffuse backscatter — against a receiver
   * noise that does not change (`presentSpectralColumn`): the strip on the screen and the envelope that the audio, the
   * auto-trace, the automatic measurements and the aliasing check read lose that signal-to-noise ratio together, and the
   * gain does not recover it. It also sets the Doppler component's MI, TI and I_SPTA.3 (acousticOutputModes.ts). The 2D
   * duplex image above the strip keeps its own power (`AcquisitionSettings.powerDb`).
   */
  powerDb?: number;
}

/** Clinical PW sample lengths, independent of the general-purpose PW preset. */
export const RVOT_GATE_CM = 0.2;
export const MITRAL_INFLOW_GATE_CM = 0.25;

export const DEFAULT_SPECTRAL: SpectralSettings = {
  scaleMps: 1.0,
  baselineShiftMps: 0,
  wallFilterMps: 0.08,
  gainDb: 0,
  sweepSpeedMmPerS: 50,
  gateLengthCm: 0.4,
  invert: false,
  audioOn: false,
  volume: 0.5,
  hprf: false,
  reject: 0,
  stripTintMap: 'inherit',
  powerDb: 0,
};

/** The spectral modes, each with its own velocity settings (decision 230). */
export type SpectralModality = 'pw' | 'cw' | 'tdi';
/** The velocity window, filter and gain, with gate length on a recalled setup. */
export type SpectralVelocitySetup = Pick<
  SpectralSettings,
  'scaleMps' | 'baselineShiftMps' | 'wallFilterMps' | 'gainDb'
> & { gateLengthCm?: number };

/** Both apical routes, including automatic re-aiming, leave 4.8 m/s for TR. */
export const TR_CW_SETUP: Readonly<SpectralVelocitySetup> = {
  scaleMps: 3.5, baselineShiftMps: -1.3, wallFilterMps: 0.16, gainDb: 0,
};

/**
 * What each spectral mode opens with (decision 230). One set of settings used to serve the three modes: continuous wave
 * opened on the ±1 m/s of pulsed wave and cut a 4.7 m/s stenotic jet at 1.00 m/s, and tissue Doppler opened on the same
 * scale, outside its own slider (0.1–0.4 m/s), with an 8 cm/s wall filter that erased the 5–8 cm/s of s′ and a′. Continuous
 * wave opens wide enough for the fastest jets of the cases (aortic stenosis 4.7, mitral regurgitation 4.7–5.2 m/s) with a
 * higher wall filter against the slow flow the whole line crosses; tissue Doppler opens on the tissue velocities (e′ and
 * s′ up to 0.15 m/s) with a wall filter that keeps them. The wall filters are the velocities of typical high-pass
 * frequencies at 2.5 MHz, v = f·c/(2·f₀): about 260 Hz for pulsed wave, 650 Hz for continuous wave and 30 Hz for tissue
 * Doppler — machine presets, not published values. The Doppler tests through the core already set these values by hand.
 */
export const SPECTRAL_MODE_DEFAULTS: Readonly<Record<SpectralModality, SpectralVelocitySetup>> = {
  pw: { scaleMps: 1.0, baselineShiftMps: 0, wallFilterMps: 0.08, gainDb: 0 },
  cw: { scaleMps: 6.0, baselineShiftMps: 0, wallFilterMps: 0.2, gainDb: 0 },
  tdi: { scaleMps: 0.28, baselineShiftMps: 0, wallFilterMps: 0.01, gainDb: 0 },
};

/** The velocity scale each mode's slider offers (m/s, ± Nyquist for pulsed wave and tissue Doppler). */
export const SPECTRAL_SCALE_RANGE: Readonly<
  Record<SpectralModality, { min: number; max: number }>
> = {
  pw: { min: 0.3, max: 2.5 },
  cw: { min: 0.3, max: 7 },
  tdi: { min: 0.1, max: 0.4 },
};

/** Maximum velocity scale (± Nyquist, m/s) offered when PW High-PRF (HPRF) is enabled. */
export const PW_HPRF_MAX_SCALE_MPS = 3.2;

/** The complete spectral settings a mode opens with. */
export function spectralDefaultsFor(m: SpectralModality): SpectralSettings {
  return {
    ...DEFAULT_SPECTRAL,
    ...SPECTRAL_MODE_DEFAULTS[m],
    gateLengthCm: m === 'tdi' ? 0.5 : DEFAULT_SPECTRAL.gateLengthCm,
  };
}

/**
 * Scale-proportional high-pass wall filter (m/s) for a spectral Doppler acquisition (~4.5 % of CW
 * scale clamped to [5, 20] cm/s, ~8 % of PW scale clamped to [6, 8] cm/s, fixed 1 cm/s in TDI).
 * Keeps narrowed CW/PW spectra connected cleanly to baseline 0 while remaining above valve-leaflet
 * and low-velocity myocardial clutter so baseline clutter carpets cannot corrupt VTI or AT traces.
 */
export function recommendedSpectralWallFilterMps(mode: SpectralModality, scaleMps: number): number {
  if (mode === 'tdi') return SPECTRAL_MODE_DEFAULTS.tdi.wallFilterMps;
  const safeScale = Math.max(0.1, scaleMps);
  const raw = mode === 'cw' ? safeScale * 0.045 : safeScale * 0.08;
  const minWf = mode === 'cw' ? 0.05 : 0.06;
  const maxWf = mode === 'cw' ? SPECTRAL_MODE_DEFAULTS.cw.wallFilterMps : SPECTRAL_MODE_DEFAULTS.pw.wallFilterMps;
  return Math.max(minWf, Math.min(maxWf, Math.round(raw * 100) / 100));
}

/**
 * Keep the active wall filter proportional as the CW/PW velocity scale changes, without overriding
 * a custom lower filter or an explicitly disabled (0 m/s) filter. When `prevScaleMps` is supplied:
 * narrowing caps an oversized filter at the new recommendation, widening raises a filter that was
 * tracking the previous recommendation (preventing a one-way downward ratchet back to high scales),
 * and widening never lowers the filter.
 */
export function adaptSpectralWallFilterMps(
  mode: SpectralModality,
  nextScaleMps: number,
  currentWallFilterMps: number,
  prevScaleMps?: number,
): number {
  if (mode === 'tdi' || !(currentWallFilterMps > 0)) return currentWallFilterMps;
  const rec = recommendedSpectralWallFilterMps(mode, nextScaleMps);
  if (prevScaleMps !== undefined) {
    if (Math.abs(nextScaleMps - prevScaleMps) < 1e-6) return currentWallFilterMps;
    if (nextScaleMps > prevScaleMps) {
      const prevRec = recommendedSpectralWallFilterMps(mode, prevScaleMps);
      const wasTracking = Math.abs(currentWallFilterMps - prevRec) <= 0.015;
      return wasTracking && rec > currentWallFilterMps ? rec : currentWallFilterMps;
    }
  }
  return currentWallFilterMps > rec ? rec : currentWallFilterMps;
}

/** The per-mode part of a set of spectral settings. */
export function spectralVelocitySetup(s: SpectralSettings): SpectralVelocitySetup {
  return {
    scaleMps: s.scaleMps,
    baselineShiftMps: s.baselineShiftMps,
    wallFilterMps: s.wallFilterMps,
    gainDb: s.gainDb,
    gateLengthCm: s.gateLengthCm,
  };
}

export const SPECTRAL_BINS = 256;
/** Physical STFT slow-time packet length (pulses) zero-padded into SPECTRAL_BINS for fine vertical rendering. */
export const SPECTRAL_PACKET_PULSES = 128;

/** Velocity range shown: [vMin, vMax] given scale and baseline shift. */
export function spectralRange(s: SpectralSettings): { vMin: number; vMax: number } {
  const lo = -s.scaleMps + s.baselineShiftMps;
  const hi = s.scaleMps + s.baselineShiftMps;
  return { vMin: lo, vMax: hi };
}

export interface VelocitySample {
  /** Relative sensitivity of the imaging aperture to this CW population. */
  cwPowerFactor?: number;
  /** RMS speed of the unresolved shear layer from the sampled 3D jet. */
  mixingWidthMps?: number;
  v: number; // axial velocity m/s (positive = toward the transducer)
  weight: number;
  dispersion: number;
  /** Unresolved intravoxel SD of axial tissue velocity. The cell centres carry intervoxel spread. */
  tissueSigmaMps?: number;
  /** Speed across the beam (m/s) and depth (cm) of the sample: they set its geometric and transit broadening. Omitted: none. */
  vPerp?: number;
  depthCm?: number;
  /** Optional physical beam/gate parameters for transit-time broadening (cm / MHz). */
  focusCm?: number;
  gateLengthCm?: number | null;
  frequencyMHz?: number;
  /** Optional axial blood acceleration (m/s², positive toward transducer) for intra-packet chirp broadening. */
  accelMps2?: number;
  /** The measured PW velocities bracketing the estimate show no reversal. */
  unidirectional?: boolean;
  /** Fraction of PW sample power scattered by slower peripheral blood within the volume (0–1). */
  peripheralPowerFraction?: number;
}

/** Spectral resolution in display bins: fixed physical velocity bandwidth (~0.47% of span) across bin counts. */
const RESOLUTION_BINS = 0.6 * (SPECTRAL_BINS / 128);
/** Turbulent spread (fraction of the sample speed per unit of flow dispersion), drawn toward the baseline only. */
const TURBULENT_SPREAD = 0.9;

/**
 * Standard deviations (m/s) of one sample's spectral line above and below its velocity (decision 96). Above: the spectral
 * resolution, which follows the scale because the pulse repetition frequency does, the geometric broadening of an
 * aperture seen from the sample (Newhouse et al. 1980: a spread of v⊥·D/F in velocity, here uniform, σ = v⊥·D/(F·√12)),
 * and physical transit-time broadening across the finite beam width and range gate.
 * Below, toward the baseline: also the turbulent spread, which fills the spectral window under the envelope instead of
 * lifting it.
 */
export function spectralSpread(
  smp: VelocitySample,
  s: SpectralSettings,
): { up: number; down: number } {
  const { vMin, vMax } = spectralRange(s);
  const resolution = (RESOLUTION_BINS * (vMax - vMin)) / SPECTRAL_BINS;
  const geometric =
    smp.vPerp && smp.depthCm
      ? (Math.abs(smp.vPerp) * (APERTURE_MM / 10)) / (smp.depthCm * Math.sqrt(12))
      : 0;
  const transit =
    smp.depthCm && smp.frequencyMHz
      ? transitBroadeningMps(
          smp.v,
          smp.vPerp ?? 0,
          smp.depthCm,
          smp.focusCm ?? 9,
          smp.frequencyMHz,
          smp.gateLengthCm ?? null,
        )
      : 0;
  const up = Math.hypot(resolution, geometric, transit);
  return { up, down: Math.hypot(up, TURBULENT_SPREAD * smp.dispersion * Math.abs(smp.v)) };
}

/**
 * Raw spectral distribution of one column (SPECTRAL_BINS values, index 0 = vMax at top) before gain and compression.
 * Each sample adds a line with the spread of `spectralSpread` on each side (decisions 87 and 96):
 * - PW (`aliasing`): centred on the depth-limited aliased velocity and summed around the displayed span, so the part of
 *   the distribution that crosses Nyquist reappears at the other end.
 * - CW: centred on the true velocity, and only the part inside the displayed range is drawn.
 */
export function accumulateSpectrum(
  samples: readonly VelocitySample[],
  s: SpectralSettings,
  aliasing: boolean,
  out: Float32Array,
  gateDepthCm?: number,
  frequencyMHz?: number,
): void {
  const effectiveSettings =
    aliasing && gateDepthCm !== undefined && frequencyMHz !== undefined
      ? {
          ...s,
          scaleMps: depthLimitedPulsedAcquisition(
            gateDepthCm,
            s.gateLengthCm,
            frequencyMHz,
            s.scaleMps,
            undefined,
            Boolean(s.hprf),
          ).effectiveScaleMps,
        }
      : s;
  const { vMin, vMax } = spectralRange(effectiveSettings);
  const span = vMax - vMin;
  out.fill(0);
  for (const smp of samples) {
    if (smp.weight <= 0) continue;
    if (Math.abs(smp.v) < effectiveSettings.wallFilterMps) continue; // reject slow clutter before spreading
    let v = effectiveSettings.invert ? -smp.v : smp.v;
    if (aliasing) v = aliasVelocity(v, effectiveSettings.scaleMps, effectiveSettings.baselineShiftMps);
    const spread = spectralSpread(smp, effectiveSettings);
    const centerBin = ((vMax - v) / span) * SPECTRAL_BINS;
    const upBins = (spread.up / span) * SPECTRAL_BINS;
    const downBins = (spread.down / span) * SPECTRAL_BINS;
    // turbulence spreads toward lower speed: bins grow as the displayed velocity falls, so that side is +bins for a flow
    // displayed toward the transducer, and stays so once it aliases (a slower flow wraps to a lower displayed velocity)
    const baselineSide = smp.v >= 0 !== effectiveSettings.invert ? 1 : -1;
    const loSpan = baselineSide > 0 ? upBins : downBins;
    const hiSpan = baselineSide > 0 ? downBins : upBins;
    let lo = Math.floor(centerBin - 3 * loSpan);
    let hi = Math.ceil(centerBin + 3 * hiSpan);
    if (!aliasing) {
      lo = Math.max(0, lo);
      hi = Math.min(SPECTRAL_BINS - 1, hi);
    }
    // the turbulent spread stops at the baseline (decision 246): the velocities in a turbulent jet lie between its own and
    // zero, and reversed ones, weak, only in its mixing layer.
    const zeroBin = (vMax / span) * SPECTRAL_BINS;
    const crossesAt = !aliasing && (zeroBin - centerBin) * baselineSide > 0 ? zeroBin : NaN;
    const weighted = smp.weight;
    // In CW high-velocity turbulent jets, erythrocytes traversing the vena contracta potential core
    // create a crisper outer velocity rim atop the broad turbulent shear fill toward baseline.
    const isCwJetRim = !aliasing && smp.dispersion > 0.22 && Math.abs(smp.v) > 1.2;
    const rimDownBins = isCwJetRim ? Math.min(downBins, Math.max(upBins * 2.1, 1.8)) : downBins;
    for (let b = lo; b <= hi; b++) {
      const o = b + 0.5 - centerBin;
      const towardBaseline = o * baselineSide > 0;
      let w: number;
      if (towardBaseline && (b + 0.5 - crossesAt) * baselineSide > 0) {
        const d0 = (crossesAt - centerBin) / downBins;
        const beyond = (b + 0.5 - crossesAt) / upBins;
        w = Math.exp(-0.5 * (d0 * d0 + beyond * beyond));
      } else if (isCwJetRim && towardBaseline) {
        const dFill = o / downBins;
        const dRim = o / rimDownBins;
        w = 0.62 * Math.exp(-0.5 * dFill * dFill) + 0.38 * Math.exp(-0.5 * dRim * dRim);
      } else {
        const d = o / (towardBaseline ? downBins : upBins);
        w = Math.exp(-0.5 * d * d);
      }
      const k = aliasing ? ((b % SPECTRAL_BINS) + SPECTRAL_BINS) % SPECTRAL_BINS : b;
      out[k] = (out[k] ?? 0) + weighted * w;
    }
  }
  // Apply the baseband high-pass wall filter per velocity bin (matching pulsedIq's FFT-bin wall filter),
  // so high-velocity turbulent tails and aliased wraparound never fill a bright band inside the clutter stopband.
  if (effectiveSettings.wallFilterMps > 0 && span > 0) {
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const val = out[b]!;
      if (val <= 0) continue;
      const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      out[b] = val * clutterFilterPowerResponse(vBin, effectiveSettings.wallFilterMps);
    }
  }
}

/**
 * Valve clicks (decision 103). A leaflet sweeping through the sample volume as its valve opens or closes returns a brief,
 * strong signal over a wide band of velocities, drawn as a vertical line at the event: the marks that bound flows in time,
 * such as the aortic closure and mitral opening that delimit the isovolumic relaxation time in the apical five-chamber
 * view. A click is 1 for a leaflet inside the sample volume; it is drawn at CLICK_LEVEL of the display before gain,
 * independently of the flow in its column (normalised with the column, a weak click in a column without flow became as
 * bright as a strong one). Its duration (`CLICK_SIGMA_S`, Gaussian), level and spread over the scale are declared
 * values: a brief line of a few milliseconds that reaches most of the displayed range.
 */
export const CLICK_SIGMA_S = 0.002;
export const CLICK_LEVEL = 1.5;
export const CLICK_SPREAD = 0.7;
/** Logarithmic display calibration for valve clicks: crisp specular ticks near baseline rather than full-scale bars. */
const DISPLAY_CLICK_LEVEL = 0.4;
const DISPLAY_CLICK_SPREAD = 0.12;
/** Upper bound (m/s) for a gated leaflet transient. CW includes the faster tip. */
export const DISPLAY_CLICK_MAX_SPREAD_MPS = 0.28;

/** Noise floor of a spectral column before gain: each bin adds up to this much, uniformly distributed. */
export const SPECTRAL_NOISE = 0.05;

/**
 * The envelope column (`presentSpectralColumn`): each column is normalised softly by ENVELOPE_PEAK/(max + ENVELOPE_KNEE),
 * its brightest echo `max` against a knee that keeps a column without strong echoes dim, then takes the receiver noise
 * and is stored compressed as min(1, y^ENVELOPE_EXPONENT).
 */
export const ENVELOPE_PEAK = 0.9;
export const ENVELOPE_KNEE = 0.03;
export const ENVELOPE_EXPONENT = 0.7;

/**
 * Gain of the envelope column: 1 at any console gain. The spectral gain only brightens the screen when the strip is
 * painted, so a column acquired before a gain step reads as one acquired after it. Below 0 dB the gain used to scale
 * the envelope and its noise thresholds together: the automatic measurements barely moved from −15 to 0 dB (E 0.793 m/s,
 * A 0.504 → 0.512 m/s, e′ 0.1076 → 0.1081 m/s, CW Vmax 4.151 m/s) and now read the 0 dB values at every gain.
 */
export function envelopeGain(_s?: Pick<SpectralSettings, 'gainDb'>): number {
  return 1;
}

/**
 * How much brighter a full-power transmit draws the echoes of an envelope column whose echoes all reached it at
 * `signalPower` of their full power (decision 361), given the column's brightest echo `echoPeak` as drawn (before
 * compression and gain, noise removed: ENVELOPE_PEAK·p·m/(p·m + ENVELOPE_KNEE) for a full-power brightest echo m).
 * The knee renormalises each column, so a strong column looks nearly the same at any power (factor → 1) and a column
 * without a strong echo carries the whole loss (factor → 1/signalPower): k = (p·m + κ)/(p·(m + κ)), written with the
 * drawn peak instead of m. At least 1.
 */
export function envelopeFullPowerFactor(echoPeak: number, signalPower: number): number {
  const p = Math.min(1, Math.max(1e-6, signalPower));
  const drawn = Math.min(ENVELOPE_PEAK, Math.max(0, echoPeak));
  return Math.max(1, ENVELOPE_PEAK / (ENVELOPE_PEAK * p + drawn * (1 - p)));
}

/**
 * ASE modal-velocity edge fraction on the compressed `power^0.7` envelope buffer for PW/TDI Doppler.
 * Sits on the upper dense modal ridge (~-3.4 dB power), excluding low-intensity intrinsic spectral
 * broadening fringes (Hann window, transit-time, chirp) while preserving full E/A and LVOT peaks.
 */
export const PW_MODAL_EDGE_FRAC = 0.58;

/**
 * ASE outer-edge threshold fraction on the compressed `power^0.7` envelope buffer for CW Doppler.
 * Tracks the crisp outer rim of stenotic/regurgitant jets even in bimodal LVOT+AV spectra while
 * remaining strictly above the noise ceiling across [-8 dB, +8 dB] gain.
 */
export const CW_OUTER_EDGE_FRAC = 0.32;

/** The brightest envelope bin the receiver noise alone can draw at the gain of `s` (0.05^0.7 = 0.123 at 0 dB). */
export function envelopeNoiseCeiling(s: Pick<SpectralSettings, 'gainDb'>): number {
  return Math.pow(SPECTRAL_NOISE * envelopeGain(s), ENVELOPE_EXPONENT);
}

/**
 * Display level above which a bin belongs to the envelope (decision 96): 35% of the column's brightest bin, and 1.5× the
 * brightest the noise can draw at this gain, so a column without flow has no envelope. A floor of 0.12 sat under the
 * noise ceiling (0.123 at 0 dB), and an auto-trace starting from the brightest bin read noise as velocities up to 1.1 m/s.
 */
export function envelopeThreshold(columnMax: number, s: Pick<SpectralSettings, 'gainDb'>): number {
  return Math.max(1.5 * envelopeNoiseCeiling(s), 0.35 * columnMax);
}

/**
 * Noise-safe CW outer-envelope threshold: uses 1.25× the exact noise ceiling (still strictly above
 * every noise-only bin at any gain) and `CW_OUTER_EDGE_FRAC * columnMax` so active CW jets remain
 * gain-invariant from -8 dB to +8 dB.
 */
export function cwEnvelopeThreshold(columnMax: number, s: SpectralSettings): number {
  return Math.max(1.25 * envelopeNoiseCeiling(s), CW_OUTER_EDGE_FRAC * columnMax);
}

/**
 * High-velocity CW outer-envelope threshold: anchors the outer-edge fraction to the high-velocity
 * jet peak (`|v| >= 1.1 m/s`) when a narrower eccentric jet sits beneath a much brighter low-velocity
 * intracavitary band, while staying strictly above the noise ceiling at all gains.
 */
export function cwJetEnvelopeThreshold(
  columnMax: number,
  highVelMax: number,
  s: SpectralSettings,
): number {
  const fullThr = cwEnvelopeThreshold(columnMax, s);
  const noiseCeil = envelopeNoiseCeiling(s);
  if (highVelMax > 1.35 * noiseCeil) {
    return Math.min(fullThr, Math.max(1.25 * noiseCeil, CW_OUTER_EDGE_FRAC * highVelMax));
  }
  return fullThr;
}

/**
 * The spectrum on the screen is an estimate (decision 115). A spectrum estimated from a finite run of echoes has, at each
 * frequency, exponential statistics around the expected power, correlated over the frequency resolution of the estimate and
 * over its duration, and scanners show it on a logarithmic scale. The column on the screen used to be the expected spectrum
 * itself, normalised and compressed almost linearly: a steady laminar flow drew a white band saturated in every column
 * (standard deviation 0.000), the noise floor was independent from column to column (correlation 0.03) and a CW jet showed
 * the fan of its separate velocity samples. The envelope of the machine is still read from the expected spectrum, as
 * decision 96 calibrated it: read on the grain, it followed bright grains past the flow and dark ones inside it.
 *
 * Duration of one estimate (s): as many pulses as the display has bins (the resolution of `spectralSpread`), at the pulse
 * repetition frequency implied by the acquired fundamental and scale: T = BINS·c/(4·f0·scale·activeFraction), including the mean time reserved for B-mode gaps.
 * This is a finite-ensemble grain approximation, not an IQ/FFT estimator. CW uses the equivalent
 * baseband sampling rate required by its displayed velocity span, not a transmit PRF.
 */
export function estimateDurationS(
  s: SpectralSettings,
  frequencyMHz: number,
  activeFraction: number,
): number {
  return (
    (SPECTRAL_PACKET_PULSES * SPEED_OF_SOUND_MPS) / (4 * frequencyMHz * 1e6 * s.scaleMps * activeFraction)
  );
}
/** Frequency extent (display bins) of one speckle cell: finer clinical STFT grain matching display scale. */
const SPECKLE_BINS = 1.9 * RESOLUTION_BINS;
/** Overlapping STFT hop fraction of `estimateDurationS` for isotropic fine ultrasound snow instead of horizontal dashes. */
const SPECKLE_HOP_FRACTION = 0.45;
/** Dynamic range (dB) of the display from black to white, and the level (dB) above a normalised peak of 1 that is white. */
const DISPLAY_RANGE_DB = 42;
const WHITE_DB = 5;
/** The lowest power `displaySpectrum` draws, relative to a normalised peak of 1 (−120 dB). */
const DISPLAY_POWER_FLOOR = 1e-12;
/**
 * The level `displaySpectrum` stores at its lowest power (−1.98): black at any gain up to +83 dB. A strip column not
 * written yet holds it; a zero there, black at 0 dB, would draw the strip ahead of the head grey (67/255 at +12 dB).
 */
export const SPECTRAL_DISPLAY_FLOOR = 1 + (10 * Math.log10(DISPLAY_POWER_FLOOR) - WHITE_DB) / DISPLAY_RANGE_DB;
/** Receiver noise power relative to a normalised peak of 1 (dB): a clean dark floor with sparse clinical snow. */
const NOISE_DB = -38;
/** Fixed quadrature I/Q channel isolation (dB) producing a realistic overgain mirror ghost (display-only). */
export const MIRROR_ISOLATION_DB = -40;
export const MIRROR_ISOLATION_POWER = Math.pow(10, MIRROR_ISOLATION_DB / 10);

/** Bin-direction lattice of the speckle: for every display bin, its five nearest lattice nodes and their Gaussian weights. */
const SPECKLE_NODE_OFFSET = 2;
const SPECKLE_NODES =
  Math.round((SPECTRAL_BINS - 0.5) / SPECKLE_BINS) + 2 * SPECKLE_NODE_OFFSET + 1;
const speckleBinNode = new Int16Array(SPECTRAL_BINS * 5);
const speckleBinWeight = new Float64Array(SPECTRAL_BINS * 5);
const speckleBinInvWb2 = new Float64Array(SPECTRAL_BINS);
for (let b = 0; b < SPECTRAL_BINS; b++) {
  const bCells = (b + 0.5) / SPECKLE_BINS;
  const b0 = Math.round(bCells);
  let wb2 = 0;
  for (let k = 0; k < 5; k++) {
    const e = b0 + k - 2 - bCells;
    const w = Math.exp(-2 * e * e);
    speckleBinNode[b * 5 + k] = b0 + k - 2 + SPECKLE_NODE_OFFSET;
    speckleBinWeight[b * 5 + k] = w;
    wb2 += w * w;
  }
  speckleBinInvWb2[b] = 1 / wb2;
}
const speckleTimeBuf1 = new Float64Array(2 * SPECKLE_NODES);
const speckleTimeBuf2 = new Float64Array(2 * SPECKLE_NODES);
const speckleWt = new Float64Array(5);

/** Lattice rows of complex Gaussian values (re, im per node) at one time index, kept while consecutive columns reuse them. */
const speckleRows = new Map<string, Float64Array>();
function speckleRow(t: number, seed: number, stream: number): Float64Array {
  const key = `${seed}:${stream}:${t}`;
  let row = speckleRows.get(key);
  if (!row) {
    row = new Float64Array(2 * SPECKLE_NODES);
    for (let j = 0; j < SPECKLE_NODES; j++) {
      const node = j - SPECKLE_NODE_OFFSET;
      const u1 = hash3(t, node, stream, seed);
      const u2 = hash3(t, node, stream + 1, seed);
      const r = Math.sqrt(-2 * Math.log(Math.max(1e-12, u1)));
      row[2 * j] = r * Math.cos(2 * Math.PI * u2);
      row[2 * j + 1] = r * Math.sin(2 * Math.PI * u2);
    }
    if (speckleRows.size > 96) speckleRows.delete(speckleRows.keys().next().value as string);
    speckleRows.set(key, row);
  }
  return row;
}

/**
 * Speckle of the estimate over one column: at each bin, the power of a complex Gaussian field, the sum of independent lattice
 * values one estimate apart in time and one speckle cell apart in frequency under a Gaussian kernel of half a cell, normalised
 * to unit mean. `looks = 2` averages two independent complex-Gaussian realizations (Welch 2-look Gamma, k = 2, mean 1.0,
 * CV = 0.71) to reproduce modern clinical spectral display speckle without dead pinholes inside dense flow envelopes while
 * leaving receiver thermal noise at `looks = 1` (exponential, CV = 1.0).
 */
function estimateSpeckleColumn(
  tCells: number,
  seed: number,
  stream: number,
  out: Float64Array,
  looks: 1 | 2 = 1,
): void {
  const t0 = Math.round(tCells);
  let wt2 = 0;
  for (let k = 0; k < 5; k++) {
    const e = t0 + k - 2 - tCells;
    const wk = Math.exp(-2 * e * e);
    speckleWt[k] = wk;
    wt2 += wk * wk;
  }
  const w0 = speckleWt[0]!, w1 = speckleWt[1]!, w2 = speckleWt[2]!, w3 = speckleWt[3]!, w4 = speckleWt[4]!;
  const r0 = speckleRow(t0 - 2, seed, stream);
  const r1 = speckleRow(t0 - 1, seed, stream);
  const r2 = speckleRow(t0, seed, stream);
  const r3 = speckleRow(t0 + 1, seed, stream);
  const r4 = speckleRow(t0 + 2, seed, stream);
  // Separable 1D time convolution over SPECKLE_NODES once, then 5-tap frequency convolution per bin.
  for (let idx = 0; idx < 2 * SPECKLE_NODES; idx++) {
    speckleTimeBuf1[idx] =
      w0 * r0[idx]! + w1 * r1[idx]! + w2 * r2[idx]! + w3 * r3[idx]! + w4 * r4[idx]!;
  }
  const invNorm = 1 / (2 * looks * wt2);
  if (looks === 2) {
    const s0 = speckleRow(t0 - 2, seed, stream + 5);
    const s1 = speckleRow(t0 - 1, seed, stream + 5);
    const s2 = speckleRow(t0, seed, stream + 5);
    const s3 = speckleRow(t0 + 1, seed, stream + 5);
    const s4 = speckleRow(t0 + 2, seed, stream + 5);
    for (let idx = 0; idx < 2 * SPECKLE_NODES; idx++) {
      speckleTimeBuf2[idx] =
        w0 * s0[idx]! + w1 * s1[idx]! + w2 * s2[idx]! + w3 * s3[idx]! + w4 * s4[idx]!;
    }
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const base = b * 5;
      let re = 0, im = 0, re2 = 0, im2 = 0;
      for (let j = 0; j < 5; j++) {
        const i2 = speckleBinNode[base + j]! * 2;
        const w = speckleBinWeight[base + j]!;
        re += w * speckleTimeBuf1[i2]!;
        im += w * speckleTimeBuf1[i2 + 1]!;
        re2 += w * speckleTimeBuf2[i2]!;
        im2 += w * speckleTimeBuf2[i2 + 1]!;
      }
      out[b] = (re * re + im * im + re2 * re2 + im2 * im2) * (invNorm * speckleBinInvWb2[b]!);
    }
  } else {
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const base = b * 5;
      let re = 0, im = 0;
      for (let j = 0; j < 5; j++) {
        const i2 = speckleBinNode[base + j]! * 2;
        const w = speckleBinWeight[base + j]!;
        re += w * speckleTimeBuf1[i2]!;
        im += w * speckleTimeBuf1[i2 + 1]!;
      }
      out[b] = (re * re + im * im) * (invNorm * speckleBinInvWb2[b]!);
    }
  }
}

/**
 * The column the screen shows (decision 115), from the expected spectrum of `accumulateSpectrum` (not modified): softly
 * normalised as the envelope column is, times the speckle of the estimate, plus receiver noise with its own speckle and the
 * valve click, on a logarithmic scale of `DISPLAY_RANGE_DB` at 0 dB of gain and not clamped: below 0 is under black and
 * above 1 over white. The painter adds the console's gain and clamps each bin (`spectralDisplayLevel`), so the strip
 * takes a gain step live and frozen without being acquired again. Clamped at 0 dB, a laminar PW column would lose 63 %
 * of its bins to black, 54 % of all its bins being visible at +12 dB.
 */
const speckleFlow = new Float64Array(SPECTRAL_BINS);
const speckleNoise = new Float64Array(SPECTRAL_BINS);

/**
 * Calibrated receiver-referred spectral display power (no per-column AGC):
 * preserves true temporal contrast (bright peak E/systole vs faint diastasis) and ASE/EACVI CW
 * jet-density severity (faint mild/trace regurgitation vs dense bright severe jets). Maps unit
 * reference power (`raw = 1`) to exact `1.0` while softly compressing extreme >+4 dB cavity bands.
 */
function calibratedDisplayPower(raw: number): number {
  return raw > 0 ? (1.25 * raw) / (1 + 0.25 * raw) : 0;
}

interface AcquiredSpectrum {
  mode: SpectralModality;
  /** TDI quadrature volume relative to the same reference cell used by PW. */
  tdiGateVolume?: number;
  /** Motion bandwidth of a leaflet intersecting the pulsed sample volume. */
  pwClickSpreadMps?: number;
  /** Full-drive periodogram, independent of receiver noise and of the envelope. */
  measured: Float32Array;
  /** Full-drive image power before speckle, allowed to share the output buffer. */
  density?: Float32Array;
  /** A single periodogram or an incoherent pair of overlapping estimates. */
  looks?: 1 | 2;
}

export function displaySpectrum(
  expected: ArrayLike<number>,
  s: SpectralSettings,
  seed: number,
  click: number,
  timeS: number,
  out: Float32Array,
  frequencyMHz: number,
  activeFraction: number,
  addFlowSpeckle = true,
  clickDirection = 0,
  displayPowerScale = 1,
  diffusePower = 0,
  flowSpeckleLooks: 1 | 2 = 2,
  acquisition?: AcquiredSpectrum,
  signalPower = 1,
): void {
  const { vMin, vMax } = spectralRange(s);
  const span = vMax - vMin;
  let max = 0;
  for (let b = 0; b < SPECTRAL_BINS; b++) max = Math.max(max, expected[b] ?? 0);
  // Cap the synthetic receiver noise and legacy speckle duration.
  // Acquired flow has its own physical window and is independent of this noise clock.
  const speckleDurS = Math.min(0.032, estimateDurationS(s, frequencyMHz, activeFraction));
  const tCells = timeS / (SPECKLE_HOP_FRACTION * speckleDurS);
  const liveCw = acquisition?.mode === 'cw';
  // Convert integrated CW cell energy to density at a common receiver
  // bandwidth. Zooming in must not dim the same jet as its bins narrow.
  const displayScale = liveCw ? Math.min(1.8, 4.5 / s.scaleMps) * displayPowerScale : displayPowerScale;
  const noise = Math.pow(10, (acquisition ? -41.5 : NOISE_DB) / 10);
  // Older single-periodogram callers still need a low-PRF bias correction.
  // Live PW and TDI use the two measured powers with no artificial pedestal.
  const single = acquisition && acquisition.looks !== 2 && !liveCw;
  const dwell = single ? estimateDurationS(s, frequencyMHz, 1) : 0;
  const correction = !single ? 0 : acquisition.mode === 'tdi'
    ? 0.045 * Math.min(1, dwell / 0.095)
    : 0.16 * Math.min(1, Math.max(0, (dwell - 0.022) / 0.008));
  const dir = s.invert ? -clickDirection : clickDirection;
  if (addFlowSpeckle && !acquisition) estimateSpeckleColumn(tCells, seed, 17, speckleFlow, flowSpeckleLooks);
  estimateSpeckleColumn(tCells, seed, 29, speckleNoise, 1);
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
    const wfResp = acquisition?.mode === 'tdi' ? 1 :
      acquisition ? wallFilterPower(v, s.wallFilterMps) : clutterFilterPowerResponse(v, s.wallFilterMps);
    let clickLevel = 0;
    if (click > 0 && wfResp > 0) {
      const align = dir === 0 ? 0 : Math.sign(v) * dir;
      const opp = align < 0 ? -align : 0;
      // A PW gate isolates a local leaflet segment. Its reverse return
      // falls by >20 dB for a well projected click, whereas CW integrates
      // the whole leaflet. Leave the physical audio/envelope impulse intact.
      const livePw = acquisition?.mode === 'pw';
      const ampScale = livePw ? Math.exp(-8 * opp) : 1 - (liveCw ? 0.58 : 0.86) * opp;
      const spread = liveCw ? 0.18 : DISPLAY_CLICK_SPREAD;
      // Keep each taper inside its own side of a shifted PW display.
      const limit = livePw
        ? Math.min(acquisition.pwClickSpreadMps ?? DISPLAY_CLICK_MAX_SPREAD_MPS, 0.23 * (v > 0 ? vMax : -vMin))
        : liveCw ? 0.36 : DISPLAY_CLICK_MAX_SPREAD_MPS;
      const physSpreadMps = Math.min(spread * s.scaleMps, limit) * (1 - 0.055 * opp / spread);
      const normV = Math.abs(v) / Math.max(1e-4, physSpreadMps);
      // Super-Gaussian velocity taper keeps valve clicks crisp near the baseline and fading
      // naturally into background rather than painting uniform poles to the display edges.
      const taper = Math.exp(-0.5 * Math.pow(normV, 2.65));
      clickLevel =
        click *
        (liveCw ? 0.64 : acquisition ? 0.85 : DISPLAY_CLICK_LEVEL) *
        ampScale *
        wfResp *
        taper *
        (0.42 + 0.58 * speckleNoise[b]!);
    }
    // A measured look carries its own speckle. Limit leakage through
    // stop-band and out-of-band cells, including the far edge of zoomed CW.
    const useMeasured = addFlowSpeckle && acquisition;
    const reference = acquisition?.density ? signalPower * acquisition.density[b]! : expected[b] ?? 0;
    const rawMeasured = useMeasured
      ? Math.min(8 * reference, signalPower * acquisition.measured[b]!)
      : reference;
    const observed = (1 - correction) * rawMeasured + correction * reference;
    // Boost weak returns from partial tissue coverage only in the wall
    // filter's passband. With the tracked gate on muscle throughout IVRT,
    // amplifying stop-band leakage would brighten the zero-velocity line.
    const tissue = acquisition?.mode === 'tdi' && acquisition.looks === 2;
    const sensitivity = tissue && signalPower > 0
      ? (1 + 0.48 * wallFilterPower(v, s.wallFilterMps) / (0.045 + observed / signalPower))
        / (1 + 0.3 * observed * displayScale / signalPower)
      : 1;
    const flow = calibratedDisplayPower(observed * displayScale * sensitivity);
    let mirrorPower = 0;
    if (max > 0 && wfResp > 0 && span > 0) {
      const bMirror = Math.round(((vMax + v) / span) * SPECTRAL_BINS - 0.5);
      if (bMirror >= 0 && bMirror < SPECTRAL_BINS && bMirror !== b) {
        const oppFlow = calibratedDisplayPower((expected[bMirror] ?? 0) * displayScale);
        if (oppFlow > 0) {
          mirrorPower =
            oppFlow *
            wfResp *
            MIRROR_ISOLATION_POWER *
            (addFlowSpeckle && !acquisition ? speckleFlow[bMirror]! : 1);
        }
      }
    }
    // The local backscatter floor follows the wall filter. The electronic noise floor persists.
    const background = diffusePower > 0 ? diffusePower * wfResp : 0;
    const power =
      flow * (addFlowSpeckle && !acquisition ? speckleFlow[b]! : 1) +
      mirrorPower +
      (noise + background) * speckleNoise[b]! +
      clickLevel;
    const db = 10 * Math.log10(Math.max(DISPLAY_POWER_FLOOR, power));
    out[b] = 1 + (db - WHITE_DB) / DISPLAY_RANGE_DB;
  }
}

/**
 * The level (0 black … 1 white) a stored display bin (`displaySpectrum`, at 0 dB) is drawn at with the spectral gain of
 * the console. Each bin is clamped before the painter interpolates between bins, as when the gain was baked into the
 * acquisition: the PW and TDI strips painted at −6 to +12 dB are those acquired at that gain, pixel for pixel. Gain added
 * after interpolating unclamped bins drew 9–17 % of the pixels up to 53 grey levels away.
 */
export function spectralDisplayLevel(stored: number, gainDb: number): number {
  return Math.min(1, Math.max(0, stored + gainDb / DISPLAY_RANGE_DB));
}

/**
 * Build one spectral column (SPECTRAL_BINS values 0..1, index 0 = vMax at top) from samples: the expected spectrum the envelope
 * of the machine is read from (decisions 96 and 115). `aliasing=false` for CW (Nyquist far above the range → velocities beyond
 * the display leave it). With `display`, it also draws the column the screen shows: the estimate with its grain on a
 * logarithmic scale (`displaySpectrum`), at `timeS`.
 */
export function buildSpectralColumn(
  samples: readonly VelocitySample[],
  s: SpectralSettings,
  columnIndex: number,
  seed: number,
  aliasing: boolean,
  out: Float32Array,
  frequencyMHz: number,
  activeFraction: number,
  click = 0,
  display?: Float32Array,
  timeS = columnIndex * 0.004,
  clickDirection = 0,
): void {
  accumulateSpectrum(samples, s, aliasing, out);
  presentSpectralColumn(
    out,
    s,
    columnIndex,
    seed,
    frequencyMHz,
    activeFraction,
    click,
    display,
    timeS,
    true,
    clickDirection,
  );
}

/**
 * Common calibrated gain, receiver noise, clicks and compression after either spectral estimator.
 *
 * `click` is the valve click at full power and `diffusePower` the display's diffuse backscatter at full power.
 * `signalPower` is the factor the console's Doppler power puts on every echo of the column against the receiver noise
 * (`dopplerSignalPowerGain`, exactly 1 at full power; decision 361). It is applied once, here, to the expected spectrum
 * in `out` before the screen and the envelope read it, and to the click and the diffuse backscatter with it. The noise
 * of both does not change, so a weaker transmit lowers the signal-to-noise ratio of the strip, of the envelope (the
 * audio, the auto-trace, the automatic measurements and the aliasing check) and of the clicks alike, as attenuation does
 * through the envelope's knee. `displayPowerScale` stays the display's calibration of each mode, not a power.
 */
export function presentSpectralColumn(
  out: Float32Array,
  s: SpectralSettings,
  columnIndex: number,
  seed: number,
  frequencyMHz: number,
  activeFraction: number,
  click = 0,
  display?: Float32Array,
  timeS = columnIndex * 0.004,
  addFlowSpeckle = true,
  clickDirection = 0,
  displayPowerScale = 1,
  diffusePower = 0,
  signalPower = 1,
  envelopeClick = click,
  flowSpeckleLooks: 1 | 2 = 2,
  acquisition?: AcquiredSpectrum,
): void {
  // the column's brightest echo at full power: the envelope's knee scales the click as it scales the flow (below)
  let fullMax = 0;
  if (signalPower !== 1) {
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const x = out[b] ?? 0;
      fullMax = Math.max(fullMax, x);
      out[b] = x * signalPower;
    }
  }
  if (display)
    displaySpectrum(
      out,
      s,
      seed,
      click * signalPower,
      timeS,
      display,
      frequencyMHz,
      activeFraction,
      addFlowSpeckle,
      clickDirection,
      displayPowerScale,
      diffusePower * signalPower,
      flowSpeckleLooks,
      acquisition,
      signalPower,
    );
  const { vMin, vMax } = spectralRange(s);
  // A strong, narrow proximal return can dominate the entire CW line.
  // Apply a soft receiver knee to each range-integrated bin before global
  // normalization, retaining the weak outer jet above the receiver floor.
  if (acquisition?.mode === 'cw') {
    const knee = 2 * ENVELOPE_KNEE;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const p = out[b]!;
      out[b] = signalPower > 0 ? p / (1 + p / (knee * signalPower)) : 0;
    }
    fullMax /= 1 + fullMax / knee;
  }
  // The TDI display is calibrated to the average tissue density in the
  // sample. The receiver hears the integrated return. Apply the same
  // volume factor as PW once, before the fixed envelope noise floor.
  if (acquisition?.tdiGateVolume !== undefined) {
    const volume = acquisition.tdiGateVolume;
    for (let b = 0; b < SPECTRAL_BINS; b++) out[b] = out[b]! * volume;
    fullMax *= volume;
  }
  // Normalise softly against an attenuation-aware knee (ENVELOPE_KNEE) without clipping the modal peak at 0 dB,
  // and keep the display gain out of the envelope buffer (the painter applies it to the strip on the screen) so neither
  // the ridge nor the noise ceiling shifts with it.
  let max = 0;
  for (let b = 0; b < SPECTRAL_BINS; b++) max = Math.max(max, out[b] ?? 0);
  const norm = max > 0 ? ENVELOPE_PEAK / (max + ENVELOPE_KNEE) : 0;
  const envGain = envelopeGain(s);
  // The click is an echo of the same transmit: it takes the factor the flow of its column takes, signalPower through
  // the knee (p·(m + κ)/(p·m + κ) for a full-power maximum m). A click-to-flow ratio that moved with the power
  // would change which columns read as clicks while their flow still stands above the noise; without flow the click
  // falls by signalPower into the noise.
  const envClick =
    signalPower === 1
      ? envelopeClick
      : (envelopeClick * signalPower * (fullMax + ENVELOPE_KNEE)) / (max + ENVELOPE_KNEE);
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    const noise = SPECTRAL_NOISE * hash3(b, columnIndex, 3, seed);
    const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
    // a valve click: broadband across the displayed range outside the wall filter, fading toward its ends
    const clickLevel =
      envClick > 0 && Math.abs(v) >= s.wallFilterMps
        ? envClick * CLICK_LEVEL * Math.exp(-0.5 * (v / (CLICK_SPREAD * s.scaleMps)) ** 2)
        : 0;
    const y = ((out[b] ?? 0) * norm + clickLevel + noise) * envGain;
    out[b] = Math.min(1, Math.pow(Math.max(0, y), ENVELOPE_EXPONENT));
  }
}

/**
 * A valve click, not a flow (decision 103): a column bright above its envelope threshold over more than 60% of the displayed
 * range outside the wall filter. Such a column has no envelope to read; a laminar or stenotic flow fills at most one side.
 */
export function isClickColumn(
  col: ArrayLike<number>,
  s: SpectralSettings,
  cw: boolean | 'bilateral-cw' = false,
): boolean {
  const { vMin, vMax } = spectralRange(s);
  const span = vMax - vMin;
  if (!(span > 0)) return false;
  let max = 0;
  for (let b = 0; b < SPECTRAL_BINS; b++) max = Math.max(max, col[b] ?? 0);
  const thr = cw ? cwEnvelopeThreshold(max, s) : envelopeThreshold(max, s);
  let n = 0,
    bright = 0;
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    if (Math.abs(vMax - ((b + 0.5) / SPECTRAL_BINS) * span) < s.wallFilterMps) continue;
    n++;
    if ((col[b] ?? 0) > thr) bright++;
  }
  // With a shifted baseline, a one-sided, filled flow (PW RVOT/LVOT or CW jet) can occupy
  // more than 60 % of the display. A real valve click also excites the opposite visible band.
  const binW = span / SPECTRAL_BINS;
  const binScale = Math.max(1, Math.round(SPECTRAL_BINS / 128));
  const oppositeBand = Math.min(vMax, -vMin) - s.wallFilterMps;
  const directional = Math.max(vMax, -vMin) > 0.6 * span &&
    oppositeBand >= 4 * binScale * binW;
  if (!directional && bright > 0.6 * n) return true;

  // Bilateral broadband click check (catches moderate click tails and shifted-baseline clicks):
  // a valve click radiates contiguously outward from the wall filter on BOTH +v and -v sides
  // simultaneously, unlike real flows (one-sided) or aliased PW caps (detached at Nyquist edge).
  const wfBinOffset = Math.max(1, Math.ceil(s.wallFilterMps / binW));
  const zeroBin = (vMax / span) * SPECTRAL_BINS;
  const posStart = Math.floor(zeroBin) - wfBinOffset;
  const negStart = Math.ceil(zeroBin) + wfBinOffset - 1;
  let posRun = 0;
  let posGap = 0;
  for (let b = posStart; b >= 0; b--) {
    if ((col[b] ?? 0) > thr) {
      posRun = posStart - b + 1;
      posGap = 0;
    } else if (++posGap > binScale) break;
  }
  let negRun = 0;
  let negGap = 0;
  for (let b = negStart; b < SPECTRAL_BINS; b++) {
    if ((col[b] ?? 0) > thr) {
      negRun = b - negStart + 1;
      negGap = 0;
    } else if (++negGap > binScale) break;
  }
  const symReachMps = Math.min(posRun, negRun) * binW;
  const minReachMps = Math.max(4 * binScale * binW, 0.25 * s.scaleMps);
  const oppFrac = oppositeBand < 0.15 ? 0.92 : 0.85;
  const required = directional
    ? Math.max(4 * binScale * binW, Math.min(minReachMps, oppFrac * oppositeBand))
    : minReachMps;
  return symReachMps >= required;
}

/** Column time step (s) and columns per second for the strip width given the sweep speed. */
export function columnsPerSecond(
  sweepMmPerS: number,
  stripWidthPx: number,
  stripWidthMm: number,
): number {
  // strip physical width in mm at the given sweep speed → seconds shown = stripWidthMm / sweep
  const seconds = stripWidthMm / sweepMmPerS;
  return stripWidthPx / seconds;
}
