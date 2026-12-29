import type { AcquisitionSettings } from '../types';

/**
 * Convexity C of the clinical grey map, grey = ((1 + C)^y − 1) / C of the compressed level y (decision 91): exponential
 * in dB, it expands the bright end, as the grey std of CAMUS Good images grows with grey level (decision 90).
 */
export const CLINICAL_GREY_CURVE = 3.5;
/** S-curve grey map: smoothstep weighted against the identity. */
export const S_CURVE_MIX = 0.85;
/** High-contrast grey map exponent. */
export const HIGH_CONTRAST_GAMMA = 1.6;
/** Vivid HD tonal curve transition bounds (deep anechoic cavity toe → expanded myocardial midtones). */
export const VIVID_TOE_LO = 0.26;
export const VIVID_TOE_HI = 0.76;

/**
 * Strictly monotonic C¹ Vivid HD tonal transfer curve (GE Vivid / Philips EPIQ cardiac style):
 * suppresses washed-out blood-pool noise below VIVID_TOE_LO into rich dark charcoal, lifts myocardial
 * mid-low contrast steeply across grey 73–120, and transitions smoothly to linear highlight headroom above
 * VIVID_TOE_HI so bright septa and calcific/pericardial highlights retain internal texture without clipping.
 */
export function vividGrayCurve(y: number): number {
  const c = y <= 0 ? 0 : y >= 1 ? 1 : y;
  const t = Math.max(0, Math.min(1, (c - VIVID_TOE_LO) / (VIVID_TOE_HI - VIVID_TOE_LO)));
  const w = t * t * (3 - 2 * t);
  const toe = c * c;
  return toe + (c - toe) * w;
}

export function tgcAtDepth(
  settings: Pick<AcquisitionSettings, 'tgcDb' | 'depthCm'>,
  r: number,
): number {
  const bands = settings.tgcDb;
  const pos = (r / settings.depthCm) * (bands.length - 1);
  const i0 = Math.max(0, Math.min(bands.length - 1, Math.floor(pos)));
  const i1 = Math.min(bands.length - 1, i0 + 1);
  const t = pos - i0;
  return (bands[i0] ?? 0) * (1 - t) + (bands[i1] ?? 0) * t;
}
