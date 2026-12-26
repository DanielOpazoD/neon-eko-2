import { SPEED_OF_SOUND_MPS } from '@/core/units';
import type { ImagingModality } from './types';

/** Switching/reverberation allowance per pulse; scanner assumption, not a measured device. */
const LINE_OVERHEAD_S = 0.00002;

/** Mean duplex time budget: scanner assumption, not an explicit gapped pulse schedule. */
export const DUPLEX_BMODE_SHARE = 0.25;

/**
 * M-mode pulse repetition frequency (pulses/s): "around 1000 to 2000 pulses per second" (Anderson B, Echocardiography:
 * The Normal Examination and Echocardiographic Measurements, 3rd ed., ch. 3). The lower bound, because the 2D image
 * above the trace keeps sharing the pulses. The M-mode and colour M-mode traces are formed from it (mmodeStrip.ts), and
 * the transmit schedule fires the line at it (`mlineTimeShare`, `bmodeTimeShare`).
 */
export const MMODE_PRF_HZ = 1000;
/** One cycle of the M-mode thoracic scatterer drift, in transmitted pulses. */
export const MMODE_DRIFT_PULSES = 128;

export function lineTimeS(depthCm: number): number {
  return (2 * (depthCm / 100)) / SPEED_OF_SOUND_MPS + LINE_OVERHEAD_S;
}

/** Share of the transmit time the M-mode line takes: MMODE_PRF_HZ pulses a second, each listening to the image depth. */
export function mlineTimeShare(depthCm: number): number {
  return Math.min(1, MMODE_PRF_HZ * lineTimeS(depthCm));
}

/**
 * Share of the transmit time the 2D image keeps in each modality: the one schedule that the acquisition frame rate
 * (frameRate.ts, the HUD's FR) and the acoustic output (acousticOutputModes.ts, the MI and TI) both read.
 * - 2D and colour: all of it; colour's packets belong to the frame, which the frame rate lengthens by their time.
 * - M-mode: what the line leaves, 1 − MMODE_PRF_HZ·lineTimeS(depth): 77 % at 16 cm.
 * - Colour M-mode, PW, TDI and CW: `DUPLEX_BMODE_SHARE`. The Doppler line fires all the time it is given (decision
 *   212), and so does the colour M-mode line: each column of its trace is formed from its own packet of `COLOR_PACKET`
 *   pulses (cmmColumn.ts), hundreds of columns a second at the usual sweeps, beside the grey line's MMODE_PRF_HZ pulses.
 *   Together they take most of the time, and the 2D is interleaved into it like a duplex image.
 */
export function bmodeTimeShare(modality: ImagingModality, depthCm: number): number {
  switch (modality) {
    case '2d':
    case 'color':
      return 1;
    case 'm-mode':
      return Math.max(0, 1 - mlineTimeShare(depthCm));
    default:
      return DUPLEX_BMODE_SHARE;
  }
}

/** Conventional range-unambiguous Doppler, v_N = c·PRF/(4·f0), without angle correction.
 * f0 is the transmitted fundamental: the B-mode harmonics switch does not double it.
 * HPRF and its range ambiguity are deliberately not represented.
 */
export function pulsedAcquisition(
  depthCm: number,
  frequencyMHz: number,
  requestedScaleMps: number,
  activeFraction = 1,
) {
  const maxPrfHz = 1 / lineTimeS(Math.max(0.1, depthCm));
  const hzPerMps = (4 * Math.max(0.1, frequencyMHz) * 1e6) / SPEED_OF_SOUND_MPS;
  const maxScaleMps = maxPrfHz / hzPerMps;
  const scaleMps = Math.min(maxScaleMps, Math.max(0.01, requestedScaleMps));
  const prfHz = scaleMps * hzPerMps;
  // Intra-packet PRF sets Nyquist. B-mode gaps reduce the mean pulse count, not that PRF.
  return {
    scaleMps,
    maxScaleMps,
    prfHz,
    maxPrfHz,
    meanPrfHz: prfHz * activeFraction,
    activeFraction,
  };
}
