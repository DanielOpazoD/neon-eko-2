/** An oriented wall element. All vectors are in the heart basis, distances in cm.
 * The reference frame is for sampling the material, the transported frame for
 * interrogating it with the beam. Neither changes a surface or its echo normal.
 */
type Axis = [number, number, number];
export interface MyoFrame {
  u: number;
  m: Axis;
  f0: Axis;
  s0: Axis;
  n0: Axis;
  f: Axis;
  s: Axis;
  n: Axis;
}

export const MYO_HELIX_ENDO_DEG = 60;
export const MYO_HELIX_EPI_DEG = -60;

// Both rotations are bounded by π/3. An identical Horner expansion avoids the
// implementation-dependent error of ES trigonometry without range reduction.
// The first omitted term is at most (π/3)^20 / 20! in the entire wall.
function rotationSeries(start: number): readonly number[] {
  const terms = [1];
  for (let k = 1; k <= 9; k++) {
    const n = 2 * k + start;
    terms.push(-terms[k - 1]! / ((n - 1) * n));
  }
  return terms;
}

export const MYO_COS_SERIES = rotationSeries(0);
export const MYO_SINC_SERIES = rotationSeries(1);

function horner(t: number, series: readonly number[]): number {
  let v = series[series.length - 1]!;
  for (let i = series.length - 2; i >= 0; i--) v = series[i]! + t * v;
  return v;
}

export function myoCos(angle: number): number {
  return horner(angle * angle, MYO_COS_SERIES);
}

export function myoSin(angle: number): number {
  return angle * horner(angle * angle, MYO_SINC_SERIES);
}

/** Each reused TissueSample owns one scratch frame. Negative u means no wall. */
export function makeMyoFrame(): MyoFrame {
  return {
    u: -1, m: [0, 0, 0],
    f0: [0, 1, 0], s0: [0, 0, 1], n0: [1, 0, 0],
    f: [0, 1, 0], s: [0, 0, 1], n: [1, 0, 0],
  };
}

function crossInto(out: Axis, a: Axis, b: Axis): void {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

/**
 * Local deformation of the smooth shell (GLSL transportMyoFrame). e_z is
 * meridional, tangent to the wall even on the sloping cap. In (e_phi, e_z, n)
 * the tangent columns of F are (circumStretch,0,0) and (shear,longStretch,0).
 * Therefore F f0 = (circumStretch cos α + shear sin α, longStretch sin α, 0)
 * and cof(F) n0 = F e_phi × F e_z = circumStretch longStretch n. Normalizing
 * this gives F^{-T} n0 without dividing by det(F) or evaluating a matrix inverse.
 * The through-wall stretch affects the material point, not these directions.
 */
export function transportMyoFrame(
  out: MyoFrame, u: number, mx: number, my: number, mz: number,
  cosTwist: number, sinTwist: number, circumStretch: number, longStretch: number,
  shear: number, slope = 0, slope0 = 0,
  helixDeg = MYO_HELIX_ENDO_DEG + (MYO_HELIX_EPI_DEG - MYO_HELIX_ENDO_DEG) * u,
): void {
  const { m, f0, n0, f, n } = out;
  out.u = u;
  m[0] = mx;
  m[1] = my;
  m[2] = mz;
  const r = Math.sqrt(mx * mx + my * my);
  const x0 = r > 1e-7 ? mx / r : 1, y0 = r > 1e-7 ? my / r : 0;
  const x = cosTwist * x0 - sinTwist * y0, y = sinTwist * x0 + cosTwist * y0;
  const alpha = (helixDeg * Math.PI) / 180;
  const a = myoCos(alpha), b = myoSin(alpha);
  const z0 = 1 / Math.sqrt(1 + slope0 * slope0);
  n0[0] = x0 * z0;
  n0[1] = y0 * z0;
  n0[2] = -slope0 * z0;
  f0[0] = -a * y0 + b * z0 * slope0 * x0;
  f0[1] = a * x0 + b * z0 * slope0 * y0;
  f0[2] = b * z0;
  crossInto(out.s0, n0, f0);

  const z = 1 / Math.sqrt(1 + slope * slope);
  n[0] = x * z;
  n[1] = y * z;
  n[2] = -slope * z;
  const p = circumStretch * a + shear * b, q = longStretch * b;
  const scale = 1 / Math.sqrt(p * p + q * q);
  f[0] = (-p * y + q * z * slope * x) * scale;
  f[1] = (p * x + q * z * slope * y) * scale;
  f[2] = q * z * scale;
  crossInto(out.s, n, f);
}
