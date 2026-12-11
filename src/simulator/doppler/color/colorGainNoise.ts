import { hash3 } from '@/core/random';
import { glslFloat } from '@/simulator/renderer/acoustic/acoustics';
import type { ColorEstimate } from './kasaiEstimator';

/**
 * Overgain colour noise: the speckle a scanner shows across the colour box once the colour gain lifts the receiver noise
 * over the display gate, which the basic setting «sube la ganancia hasta ver ruido y baja» looks for. The gain is the
 * console's colour gain, `ColorSettings.gainDb`, in dB over its default of 0 dB (the slider spans −20 to +20 dB).
 * Up to COLOR_NOISE_GAIN_ONSET_DB nothing changes, so the default image is the same as without it.
 */
export const COLOR_NOISE_GAIN_ONSET_DB = 8;
/** Colour gain (dB over the default) at which the noise fills its largest share of the box: the top of the slider. */
export const COLOR_NOISE_GAIN_FULL_DB = 20;
/** Largest share of the box's empty resolution cells (outside blood and acoustic shadow) that the noise fills. */
export const COLOR_NOISE_MAX_SHARE = 0.3;
/** Least normalized variance of a noise cell: noise has no coherent Doppler phase, so it carries the variance tag. */
export const COLOR_NOISE_MIN_VARIANCE = 0.6;
/** First of the noise's three hash streams within an update's 64 (the packets of kasaiEstimate use 0–41). */
export const COLOR_NOISE_STREAM = 48;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.min(Math.max((x - edge0) / (edge1 - edge0), 0), 1);
  return t * t * (3 - 2 * t);
}

/**
 * Share of the box's empty resolution cells whose noise passes the gate at a colour gain (dB over the default): none up
 * to +8 dB, then 0.02 at +10, 0.08 at +12, 0.19 at +15 and 0.3 at +20 dB, so the speckle appears sparse and then fills
 * the box. Mirrored in Pass D3 (glslDoppler.ts).
 */
export function colorGainNoiseProbability(gainDb: number): number {
  return smoothstep(COLOR_NOISE_GAIN_ONSET_DB, COLOR_NOISE_GAIN_FULL_DB, gainDb) * COLOR_NOISE_MAX_SHARE;
}

/** Doppler phase (rad, −π to π about the baseline) of a noise cell from a uniform draw: any velocity within ±Nyquist. */
export function colorGainNoisePhase(u: number): number {
  return Math.PI * (2 * u - 1);
}

/** Normalized variance of a noise cell from a uniform draw: COLOR_NOISE_MIN_VARIANCE to 1. */
export function colorGainNoiseVariance(u: number): number {
  return COLOR_NOISE_MIN_VARIANCE + (1 - COLOR_NOISE_MIN_VARIANCE) * u;
}

/** The phase and variance a noise cell shows. */
export interface ColorNoiseCell {
  phase: number;
  variance: number;
}

/**
 * Whether the noise of the 2×2-sample resolution cell holding sample (li, si) passes the gate in one colour update, at
 * the share `probability` (colorGainNoiseProbability); if it does, `out` receives its phase and variance. One draw per
 * cell and per update, from the update's realization and seed as the packets' (core/random.ts hash3), so the noise
 * flickers and nothing holds it from one update to the next. Pass D3 (glslDoppler.ts `emptyCell`) draws the same cell
 * with the same hash (hash3u) and streams.
 */
export function colorGainNoiseAt(
  li: number,
  si: number,
  probability: number,
  estimate: ColorEstimate,
  out: ColorNoiseCell,
): boolean {
  if (!(probability > 0)) return false;
  const cl = li >> 1;
  const cs = si >> 1;
  const stream = ((estimate.realization * 64) >>> 0) + COLOR_NOISE_STREAM;
  const seed = estimate.seed >>> 0;
  if (hash3(cl, cs, stream, seed) >= probability) return false;
  out.phase = colorGainNoisePhase(hash3(cl, cs, stream + 1, seed));
  out.variance = colorGainNoiseVariance(hash3(cl, cs, stream + 2, seed));
  return true;
}

/** The noise's constants for the deferred Doppler shaders (glslDoppler.ts dopplerDefinesGlsl). */
export function colorGainNoiseDefinesGlsl(): string {
  return [
    `#define COLOR_NOISE_GAIN_ONSET_DB ${glslFloat(COLOR_NOISE_GAIN_ONSET_DB)}`,
    `#define COLOR_NOISE_GAIN_FULL_DB ${glslFloat(COLOR_NOISE_GAIN_FULL_DB)}`,
    `#define COLOR_NOISE_MAX_SHARE ${glslFloat(COLOR_NOISE_MAX_SHARE)}`,
    `#define COLOR_NOISE_MIN_VARIANCE ${glslFloat(COLOR_NOISE_MIN_VARIANCE)}`,
    `#define COLOR_NOISE_STREAM ${COLOR_NOISE_STREAM}`,
  ].join('\n');
}
