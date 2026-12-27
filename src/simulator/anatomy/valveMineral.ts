/**
 * Facets in valve material coordinates (cm). Three oblique families of planes
 * fold back at different pitches, so the outline has corners without a step at
 * a fold. The longest ridges survive the lateral PSF, the finer ones break up
 * the echo. Bounded to [0.46, 1.54] so a plaque stays attached to its base.
 */
export function calcificRelief(x: number, y: number, z: number): number {
  const a = 1.4 * x + 1.8 * y - 1.1 * z + 0.37;
  const b = 3.7 * x - 2.1 * y + 2.6 * z + 0.12;
  const c = 2.6 * x + 6.3 * y + 5.2 * z + 0.71;
  return 1 + 0.28 * (4 * Math.abs(a - Math.floor(a) - 0.5) - 1)
    + 0.17 * (4 * Math.abs(b - Math.floor(b) - 0.5) - 1)
    + 0.09 * (4 * Math.abs(c - Math.floor(c) - 0.5) - 1);
}
