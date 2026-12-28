/**
 * Stratify the separable two-way power kernel of sampleVolumeWeight. Compute
 * each cell's centroid and conditional standard deviation once, in units of
 * gate length / lateral beam radius / elevation beam radius respectively.
 * The weight corrects point sampling at the centroid to the cell mean.
 */
function axisCells(count: number, span: number, sigma: number) {
  const steps = 64;
  return Array.from({ length: count }, (_, i) => {
    let mass = 0, first = 0, second = 0;
    for (let j = 0; j < steps; j++) {
      const x = ((i + (j + 0.5) / steps) / count - 0.5) * span;
      const w = Math.exp(-0.5 * (x / sigma) ** 2);
      mass += w;
      first += w * x;
      second += w * x * x;
    }
    const mean = first / mass;
    return {
      mean,
      sd: Math.sqrt(second / mass - mean * mean),
      weight: mass / steps * Math.exp(0.5 * (mean / sigma) ** 2) / count,
    };
  });
}

const axial = axisCells(4, 1.4, 0.3);
export const TDI_LATERAL_SPAN = 2, TDI_ELEVATION_SPAN = 1.8;
const lateral = axisCells(3, TDI_LATERAL_SPAN, 0.5);
const elevation = axisCells(2, TDI_ELEVATION_SPAN, 0.5);
export const TDI_CELLS = axial.flatMap(r => lateral.flatMap(u => elevation.map(v => ({
  r, u, v, weight: r.weight * u.weight * v.weight,
}))));

/** Axial velocity derivatives in normalized gate coordinates. Sample the
 * same tissue at ±1 beam SD to avoid differentiating the blood/wall jump. */
export function tdiGateGradient(
  velocity: (rCm: number, uCm: number, vCm: number) => number,
  lengthCm: number, beamRadiusCm: number, sliceRadiusCm: number,
) {
  const r = 0.3 * lengthCm, u = 0.5 * beamRadiusCm, v = 0.5 * sliceRadiusCm;
  return {
    r: (velocity(r, 0, 0) - velocity(-r, 0, 0)) / 0.6,
    u: velocity(0, u, 0) - velocity(0, -u, 0),
    v: velocity(0, 0, v) - velocity(0, 0, -v),
  };
}

/**
 * For an affine field ∇vᵀΣ_cell∇v plus Var(v at cell centroids) is the
 * gate variance. Neither that resolved spread nor the Blackman resolution
 * enters the sub-cell offsets a second time.
 */
export function tdiCellSigmaMps(
  cell: (typeof TDI_CELLS)[number], gradient: ReturnType<typeof tdiGateGradient>,
): number {
  return Math.hypot(gradient.r * cell.r.sd, gradient.u * cell.u.sd, gradient.v * cell.v.sd);
}

/** Model unresolved differences in shortening and activation within
 * a gate. The axial contribution grows with the sampled length, then
 * saturates as multiple independently tethered bundles enter the gate.
 * The resolved gradient has already been included in tdiCellSigmaMps. */
export function tdiFibreVariance(axial: number, transverse: number, acceleration: number, lengthCm: number) {
  const shortening = (0.21 * lengthCm * axial) ** 2 / (0.5 ** 2 + lengthCm ** 2);
  return shortening + (0.1 * transverse) ** 2 + (0.0025 * acceleration) ** 2;
}

/** Mix tethered fibres into linear power before the wall filter. A
 * triangular kernel with slow:fast widths 3:1 has second moment
 * (3²−3+1)·w²/6 about its mode. Normalize the sampled kernel, including
 * the centre once, and wrap both tails at Nyquist. */
export function spreadTissuePower(src: Float64Array, dst: Float64Array, sigmaBins: number) {
  const n = src.length;
  const fast = Math.min(n / 6, Math.sqrt(6 / 7) * sigmaBins);
  const slow = 3 * fast;
  if (!(slow > 1)) {
    dst.set(src);
    return;
  }
  const mass = (width: number) => {
    const last = Math.ceil(width) - 1;
    return last * (1 - (last + 1) / (2 * width));
  };
  const diffuse = 0.26;
  const scale = diffuse / (1 + mass(slow) + mass(fast));
  // DC and Nyquist have no preferred direction. Share their wings
  // equally, preserving conjugate symmetry for a stationary target.
  for (let k = 0; k < n; k++) {
    dst[k] = (1 - diffuse + scale) * src[k]!;
  }
  for (let j = 1; j < slow; j++) {
    const inner = scale * (1 - j / slow);
    const outer = scale * Math.max(0, 1 - j / fast);
    for (let k = 0; k < n; k++) {
      const offset = k < n / 2 ? j : -j;
      const left = (k - offset) & (n - 1), right = (k + offset) & (n - 1);
      const ambiguous = k === 0 || k === n / 2;
      dst[left] = dst[left]! + src[k]! * (ambiguous ? (inner + outer) / 2 : inner);
      dst[right] = dst[right]! + src[k]! * (ambiguous ? (inner + outer) / 2 : outer);
    }
  }
}
