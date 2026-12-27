/**
 * Shared phase response for the SEC stream and calcific cusp relief. Native
 * highp sin/cos on ANGLE's Apple software renderer can err by 8e-4. Fold
 * into [-π/2, π/2], splitting π so the first subtraction retains precision
 * at the bounded phases used here. The sine series then has < 7e-10
 * truncation error. A half-turn shift of 0.5 gives cosine.
 */
export function acousticTrig(x: number, shift: number): number {
  const halfTurns = Math.floor(x * 0.3183098861837907 + 0.5 + shift);
  const n = halfTurns - shift;
  const t = (x - n * 3.140625) - n * 0.00096765358979323846;
  const u = t * t;
  let p = 1 / 6227020800;
  p = p * u - 1 / 39916800;
  p = p * u + 1 / 362880;
  p = p * u - 1 / 5040;
  p = p * u + 1 / 120;
  p = p * u - 1 / 6;
  const s = t + t * u * p;
  return halfTurns - 2 * Math.floor(0.5 * halfTurns) > 0.5 ? -s : s;
}

export function acousticSin(x: number): number { return acousticTrig(x, 0); }
export function acousticCos(x: number): number { return acousticTrig(x, 0.5); }
