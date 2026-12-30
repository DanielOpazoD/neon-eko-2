export interface CubicSplineSegment {
  cp1: { x: number; y: number };
  cp2: { x: number; y: number };
  end: { x: number; y: number };
}

/**
 * Compute C¹ Fritsch–Carlson monotone cubic Hermite (PCHIP) Bézier segments for an x-monotonic
 * spectral VTI envelope segment. Zero-slope clamping at local extrema and the Fritsch–Carlson circle
 * bound guarantee every Bézier control point (and therefore the entire cubic curve) stays strictly
 * inside `[min(y_i, y_{i+1}), max(y_i, y_{i+1})]` without overshooting envelope peaks or crossing
 * `baselineY`. Returns `null` if fewer than 3 points or not strictly monotonic in `x`.
 */
export function computeMonotoneVtiSpline(
  pts: readonly { x: number; y: number }[],
  baselineY?: number,
): CubicSplineSegment[] | null {
  const n = pts.length;
  if (n < 3) return null;
  for (let i = 0; i < n; i++) {
    const p = pts[i]!;
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
  }
  const firstDx = pts[1]!.x - pts[0]!.x;
  if (!(Math.abs(firstDx) > 1e-6)) return null;
  const dir = firstDx > 0 ? 1 : -1;

  const h = new Float64Array(n - 1);
  const d = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const dx = pts[i + 1]!.x - pts[i]!.x;
    if (!(dx * dir > 1e-6)) return null;
    h[i] = dx;
    d[i] = (pts[i + 1]!.y - pts[i]!.y) / dx;
  }

  const m = new Float64Array(n);
  // Interior knots: weighted harmonic mean (Brodlie / PCHIP), clamped to 0 at local extrema/plateaus
  for (let i = 1; i < n - 1; i++) {
    const dPrev = d[i - 1]!;
    const dCurr = d[i]!;
    if (dPrev * dCurr <= 0) {
      m[i] = 0;
    } else {
      const hPrev = Math.abs(h[i - 1]!);
      const hCurr = Math.abs(h[i]!);
      const w1 = 2 * hCurr + hPrev;
      const w2 = hCurr + 2 * hPrev;
      m[i] = (w1 + w2) / (w1 / dPrev + w2 / dCurr);
    }
  }
  // One-sided shape-preserving endpoint tangents
  const h0 = Math.abs(h[0]!);
  const h1 = Math.abs(h[1]!);
  let m0 = ((2 * h0 + h1) * d[0]! - h0 * d[1]!) / (h0 + h1);
  if (m0 * d[0]! <= 0) m0 = 0;
  else if (Math.abs(m0) > 3 * Math.abs(d[0]!)) m0 = 3 * d[0]!;
  m[0] = m0;

  const hLast = Math.abs(h[n - 2]!);
  const hPrevLast = Math.abs(h[n - 3]!);
  let mLast = ((2 * hLast + hPrevLast) * d[n - 2]! - hLast * d[n - 3]!) / (hLast + hPrevLast);
  if (mLast * d[n - 2]! <= 0) mLast = 0;
  else if (Math.abs(mLast) > 3 * Math.abs(d[n - 2]!)) mLast = 3 * d[n - 2]!;
  m[n - 1] = mLast;

  // Fritsch–Carlson circle condition guarantees strict monotonicity on every sub-interval
  for (let i = 0; i < n - 1; i++) {
    const di = d[i]!;
    if (di === 0) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const alpha = m[i]! / di;
      const beta = m[i + 1]! / di;
      const r2 = alpha * alpha + beta * beta;
      if (r2 > 9) {
        const tau = 3 / Math.sqrt(r2);
        m[i] = tau * alpha * di;
        m[i + 1] = tau * beta * di;
      }
    }
  }

  const out: CubicSplineSegment[] = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[i]!;
    const p1 = pts[i + 1]!;
    const hi = h[i]!;
    const yLo = Math.min(p0.y, p1.y);
    const yHi = Math.max(p0.y, p1.y);
    let cp1y = Math.max(yLo, Math.min(yHi, p0.y + (m[i]! * hi) / 3));
    let cp2y = Math.max(yLo, Math.min(yHi, p1.y - (m[i + 1]! * hi) / 3));
    if (baselineY !== undefined && Number.isFinite(baselineY)) {
      if (p0.y <= baselineY && p1.y <= baselineY) {
        cp1y = Math.min(baselineY, cp1y);
        cp2y = Math.min(baselineY, cp2y);
      } else if (p0.y >= baselineY && p1.y >= baselineY) {
        cp1y = Math.max(baselineY, cp1y);
        cp2y = Math.max(baselineY, cp2y);
      }
    }
    out[i] = {
      cp1: { x: p0.x + hi / 3, y: cp1y },
      cp2: { x: p1.x - hi / 3, y: cp2y },
      end: p1,
    };
  }
  return out;
}
