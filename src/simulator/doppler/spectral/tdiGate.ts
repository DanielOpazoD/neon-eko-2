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
const lateral = axisCells(3, 2, 0.5);
const elevation = axisCells(2, 1.8, 0.5);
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

/** Mix the incoherent fibre population into the linear power spectrum,
 * before the wall filter. A triangular distribution with half-width
 * √6 σ has second moment σ² around the mode. Keep 82% in the coherent
 * band and split the diffuse wings 70:30 toward slower tethered fibres.
 * Wrap at Nyquist to conserve total power. */
export function spreadTissuePower(src: Float64Array, dst: Float64Array, sigmaBins: number) {
  const n = src.length;
  const width = Math.min(n / 2, Math.sqrt(6) * sigmaBins);
  if (!(width > 1)) {
    dst.set(src);
    return;
  }
  const last = Math.ceil(width) - 1;
  // Half of the normalized discrete triangle, including half its centre.
  const area = (last + 0.5) * width - last * (last + 1) / 2;
  dst.fill(0);
  for (let k = 0; k < n; k++) {
    const p = src[k]!;
    const half = 0.09 * p / area;
    dst[k] = dst[k]! + 0.82 * p + half * width;
    const skew = k === 0 || k === n / 2 ? 0 : k < n / 2 ? 0.4 : -0.4;
    for (let j = 1; j <= last; j++) {
      const left = (k - j) & (n - 1);
      const right = (k + j) & (n - 1);
      dst[left] = dst[left]! + (1 + skew) * half * (width - j);
      dst[right] = dst[right]! + (1 - skew) * half * (width - j);
    }
  }
}
