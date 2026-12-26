import { createRng, hash3 } from '@/core/random';
import type { Scene } from '../types';
import { SCATTER_FREQ, bloodShiftCells } from './acoustics';
import type { Phasor } from './scatterers';

/**
 * The carrier follows material X at every acquisition. Only unresolved motion has
 * an OU lifetime. These are simulation parameters, not probe measurements.
 */
export const SPECKLE_TAU_S = 0.18;
export const SPECKLE_RESIDUAL_GAIN = 0.10;
export const SPECKLE_CARRIER_GAIN = Math.sqrt(1 - SPECKLE_RESIDUAL_GAIN ** 2);
export const SPECKLE_MODES = 128; // independent complex modes, two looks per RGBA texel

export function speckleRho(dtS: number): number {
  return Math.exp(-Math.abs(dtS) / SPECKLE_TAU_S);
}

/**
 * Random access to the Gaussian process z(t+dt) = ρ z(t) + √(1-ρ²) ξ.
 * Conditioned on both endpoints, the mean is the sum of the endpoint
 * values weighted by sinh(distance from the other end / τ) / sinh(span / τ).
 * Each midpoint contributes an independent normal with conditional variance
 * (1-ρ(half)²)/(1+ρ(half)²), weighted the same way within its half.
 *
 * The two bounding samples 8 s apart have ρ < 5.0e-20. Adjacent blocks
 * share the very same endpoint. Subdivide down to 31 µs or finer, then use
 * the conditional mean between knots. Normalizing the weights preserves
 * unit power even there and for closed cines (both endpoints identical).
 * Nothing depends on the order or number of render calls. The GPU receives
 * the exact same float32 modes, once per acquisition, via packScene.
 */
export function speckleClock(timeS: number, seed: number, periodS?: number): Float32Array {
  const out = new Float32Array(4 * SPECKLE_MODES);
  const span = periodS ?? 8;
  const block = periodS ? 0 : Math.floor(timeS / span);
  let t = timeS - Math.floor(timeS / span) * span;
  let power = 0;
  function add(level: number, index: number, weight: number): void {
    if (!weight) return;
    const rng = createRng(hash3(level, index, level === 0 ? 0 : block, seed) * 4294967296);
    power += weight * weight;
    for (let i = 0; i < out.length; i++) out[i] = out[i]! + rng.gaussian() * weight;
  }
  const denom = Math.sinh(span / SPECKLE_TAU_S);
  const left = Math.sinh((span - t) / SPECKLE_TAU_S) / denom;
  const right = Math.sinh(t / SPECKLE_TAU_S) / denom;
  if (periodS) add(0, 0, left + right);
  else {
    add(0, block, left);
    add(0, block + 1, right);
  }
  let index = 0;
  for (let level = 1, h = span / 2; level <= 18 && t > 0; level++, h /= 2) {
    const rho = speckleRho(h);
    const std = Math.sqrt((1 - rho * rho) / (1 + rho * rho));
    const distance = t < h ? t : 2 * h - t;
    add(level, index, std * Math.sinh(distance / SPECKLE_TAU_S) / Math.sinh(h / SPECKLE_TAU_S));
    index *= 2;
    if (t >= h) {
      index++;
      t -= h;
    }
  }
  const norm = Math.sqrt(0.5 / power);
  for (let i = 0; i < out.length; i++) out[i] = out[i]! * norm;
  return out;
}

export function sceneSpeckleClock(scene: Scene): Float32Array {
  const { timeS, seed } = scene.physics;
  const { timeInBeatS, rrS } = scene.heartPose.state;
  return timeS === undefined || scene.physics.closedBeat
    ? speckleClock(timeInBeatS, seed, rrS) : speckleClock(timeS, seed);
}

/** Live blood drift in cells/s (0.08 cells per 30 Hz reference interval).
 * The legacy frame argument only applies to snapshots without an acquisition clock. */
export function bloodDrift(physics: Scene['physics']): number {
  return bloodShiftCells(physics.timeS === undefined ? physics.bloodFrame ?? 0 : physics.timeS * 30);
}

/**
 * Unit-power complex OU sample at X. Trilinear interpolation with L²-normalized
 * weights keeps variance constant. The three vertex parity bits make all eight
 * adjacent modes distinct. A signed spatial hash avoids coherent offsets.
 * Mirrors speckleResidual in glslPasses.ts.
 */
export function speckleResidual(
  clock: Float32Array,
  xCm: number,
  yCm: number,
  zCm: number,
  look: number,
  out: Phasor,
): void {
  const x = xCm * SCATTER_FREQ, y = yCm * SCATTER_FREQ, z = zCm * SCATTER_FREQ;
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const fx = x - i, fy = y - j, fz = z - k;
  let re = 0, im = 0, power = 0;
  for (let c = 0; c < 8; c++) {
    const dx = c & 1, dy = (c >> 1) & 1, dz = c >> 2;
    const u = i + dx, v = j + dy, w = k + dz;
    const hash = Math.imul(u, 0x8da6b343) ^ Math.imul(v, 0xd8163841) ^ Math.imul(w, 0xcb1ab31f);
    const mode = ((hash >>> 8) & (SPECKLE_MODES - 8)) | (u & 1) | ((v & 1) << 1) | ((w & 1) << 2);
    const offset = 4 * mode + (look & 1) * 2;
    const weight = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz) * (hash < 0 ? -1 : 1);
    re += weight * clock[offset]!;
    im += weight * clock[offset + 1]!;
    power += weight * weight;
  }
  const norm = 1 / Math.sqrt(power);
  out.re = re * norm;
  out.im = im * norm;
}
