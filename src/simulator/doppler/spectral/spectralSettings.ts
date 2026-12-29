import { SPEED_OF_SOUND_MPS } from '@/core/units';
import type { StripTintMapChoice } from '@/simulator/renderer/postprocess/tintMap';
import { DUPLEX_BMODE_SHARE, pulsedAcquisition } from '@/simulator/renderer/pulseTiming';

/**
 * Spectral Doppler configuration, defaults, mode ranges, and depth-limited pulsed timing.
 * Kept decoupled from the heavy spectral synthesis/scattering engines so main-thread UI and store
 * slices never pull spectral physics into the initial bundle.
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
  scaleMps: 3.5,
  baselineShiftMps: -1.3,
  wallFilterMps: 0.16,
  gainDb: 0,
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
  const maxWf =
    mode === 'cw' ? SPECTRAL_MODE_DEFAULTS.cw.wallFilterMps : SPECTRAL_MODE_DEFAULTS.pw.wallFilterMps;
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

/** Depth-dependent pulsed Doppler timing and Nyquist ceiling (conventional or HPRF). */
export interface DepthPulsedAcquisition {
  effectiveScaleMps: number;
  maxScaleMps: number;
  prfHz: number;
  maxPrfHz: number;
  nyquistHz: number;
  depthLimited: boolean;
  effectiveDepthCm: number;
  /** True when High-PRF mode is actively firing above the unambiguous round-trip PRF. */
  hprfActive: boolean;
  /** Shallower range-ambiguity ghost sample-volume depths (cm) sampled concurrently in HPRF. */
  ghostDepthsCm: number[];
}

/** Maximum physical HPRF repetition rate (Hz) on clinical cardiac phased-array scanners. */
const HPRF_MAX_HZ = 26000;
/** Maximum HPRF multiplier over unambiguous round-trip PRF (primary + up to 2 shallower ghost gates). */
const HPRF_MAX_MULT = 3;

/**
 * Computes the physical depth-dependent PRF and Nyquist ceiling for a PW/TDI gate centred at
 * `gateDepthCm` with axial length `gateLengthCm`. Moving the gate deeper increases round-trip echo
 * time 2*(z + L_g/2)/c, reducing maxPrfHz and forcing aliasing at progressively lower velocities.
 *
 * When `hprf = true` and `requestedScaleMps` exceeds the unambiguous depth limit, High-PRF fires
 * up to 3× faster (capped at 26 kHz) at the physical cost of range ambiguity: shallower ghost
 * sample volumes appear at `gateDepthCm - k * c / (2 * prfHz)` (`k = 1, 2`).
 */
export function depthLimitedPulsedAcquisition(
  gateDepthCm: number,
  gateLengthCm: number,
  frequencyMHz: number,
  requestedScaleMps: number,
  activeFraction = 1 - DUPLEX_BMODE_SHARE,
  hprf = false,
): DepthPulsedAcquisition {
  const effectiveDepthCm = Math.max(0.5, gateDepthCm + Math.max(0, gateLengthCm) / 2);
  const acq = pulsedAcquisition(effectiveDepthCm, frequencyMHz, requestedScaleMps, activeFraction);
  if (!hprf) {
    return {
      effectiveScaleMps: acq.scaleMps,
      maxScaleMps: acq.maxScaleMps,
      prfHz: acq.prfHz,
      maxPrfHz: acq.maxPrfHz,
      nyquistHz: acq.prfHz / 2,
      depthLimited: requestedScaleMps > acq.maxScaleMps + 1e-4,
      effectiveDepthCm,
      hprfActive: false,
      ghostDepthsCm: [],
    };
  }
  const f0Hz = Math.max(1e5, frequencyMHz * 1e6);
  const hprfCapHz = Math.max(acq.maxPrfHz, Math.min(HPRF_MAX_HZ, acq.maxPrfHz * HPRF_MAX_MULT));
  const maxScaleMps = (hprfCapHz * SPEED_OF_SOUND_MPS) / (4 * f0Hz);
  // Even when HPRF is enabled, stay in single-gate mode until the requested scale exceeds unambiguous PRF,
  // while still reporting the expanded HPRF maxScaleMps so the Escala slider unlocks immediately at any depth.
  if (requestedScaleMps <= acq.maxScaleMps + 1e-4) {
    return {
      effectiveScaleMps: acq.scaleMps,
      maxScaleMps,
      prfHz: acq.prfHz,
      maxPrfHz: hprfCapHz,
      nyquistHz: acq.prfHz / 2,
      depthLimited: false,
      effectiveDepthCm,
      hprfActive: false,
      ghostDepthsCm: [],
    };
  }
  const reqPrfHz = (4 * f0Hz * requestedScaleMps) / SPEED_OF_SOUND_MPS;
  const prfHz = Math.min(reqPrfHz, hprfCapHz);
  const effectiveScaleMps = (prfHz * SPEED_OF_SOUND_MPS) / (4 * f0Hz);
  const rUnambigCm = (SPEED_OF_SOUND_MPS * 100) / (2 * prfHz);
  const ghostDepthsCm: number[] = [];
  for (let k = 1; k < HPRF_MAX_MULT; k++) {
    const rGhost = gateDepthCm - k * rUnambigCm;
    if (rGhost >= 1.2) ghostDepthsCm.push(rGhost);
  }
  return {
    effectiveScaleMps,
    maxScaleMps,
    prfHz,
    maxPrfHz: hprfCapHz,
    nyquistHz: prfHz / 2,
    depthLimited: requestedScaleMps > maxScaleMps + 1e-4,
    effectiveDepthCm,
    hprfActive: prfHz > acq.maxPrfHz + 1e-3,
    ghostDepthsCm,
  };
}
