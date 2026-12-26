/**
 * 8-bit logarithmic code of the two-way transmission (1e-4..1): u = round(−ln t / TRANS_K · 255).
 * One step is 3.7 % of the value, fine for the shadow thresholds of view analysis and Doppler. Shared by
 * the atlas cache (compact frames) and the GPU console, whose packed read-back carries it (decision 54).
 */
export const TRANS_K = 9.2;
// The console already returns two ID bytes. Store the log-code difference in their
// unused range to avoid another GPU readback. With THI ×1.2, Δcode ≤ ceil(255/6) = 43.
// Four structure banks × twelve tissue banks leave 48 codes for the difference.
export const STRUCTURE_STRIDE = 64;
export const TISSUE_STRIDE = 20;
export const DOPPLER_DELTA_MAX = 47;
/** Inverse of the ID banks in GLSL_CONSOLE_FRAG. No extra texture readback is needed. */
export function packedDopplerCode(structureByte: number, tissueByte: number, bModeCode: number): number {
  return bModeCode - (Math.floor(structureByte / STRUCTURE_STRIDE) + 4 * Math.floor(tissueByte / TISSUE_STRIDE));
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
