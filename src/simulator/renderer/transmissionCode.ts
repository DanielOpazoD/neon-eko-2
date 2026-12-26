/**
 * 8-bit logarithmic code of the two-way transmission (1e-4..1): u = round(−ln t / TRANS_K · 255).
 * One step is 3.7 % of the value, fine for the shadow thresholds of view analysis and Doppler. Shared by
 * the atlas cache (compact frames) and the GPU console, whose packed read-back carries it (decision 54).
 */
export const TRANS_K = 9.2;
// Four structure banks × fourteen tissue banks. Usually the fundamental
// penetrates further, but at the edge of an off-axis deposit the wider slice
// can reverse the sign. The final bank is an escape to the independent code.
export const STRUCTURE_STRIDE = 64;
export const TISSUE_STRIDE = 18;
export const DOPPLER_DELTA_MAX = 47;
export const DOPPLER_ESCAPE = 55;
/** Inverse of the ID banks in GLSL_CONSOLE_FRAG. The escape returns -1. */
export function packedDopplerCode(structureByte: number, tissueByte: number, bModeCode: number): number {
  const bank = Math.floor(structureByte / STRUCTURE_STRIDE) + 4 * Math.floor(tissueByte / TISSUE_STRIDE);
  if (bank === DOPPLER_ESCAPE) return -1;
  return bModeCode - (bank <= DOPPLER_DELTA_MAX ? bank : DOPPLER_DELTA_MAX - bank);
}

export const TRANS_DECODE = Float32Array.from({ length: 256 }, (_, u) =>
  Math.exp((-u * TRANS_K) / 255),
);

export function encodeTransmission(t: number): number {
  const v = Math.round((-Math.log(Math.max(1e-4, Math.min(1, t))) / TRANS_K) * 255);
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

export function decodeTransmission(u: number): number {
  return Math.exp((-u * TRANS_K) / 255);
}
