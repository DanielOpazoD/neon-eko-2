import { mitralLeafletPoint, type MitralValve } from './mitralValve';
import { skirtTip, type SkirtDesc } from './valveSkirt';

export const CHORD_SEGMENTS = 15;
export const CHORD_STRIDE = 7; // papillary end xyz, leaflet end xyz, radius (cm)

/** Four mitral fans (both leaflets supplied by each papillary) and one anterior
 * tricuspid fan. Each trunk bifurcates. The anterior mitral fans supply a
 * marginal and a deeper rough-zone insertion. The vertices follow today's
 * papillary tips and leaflets in the same phase of the cardiac cycle. */
export function buildChordae(
  mv: MitralValve, tv: SkirtDesc, paps: Float64Array, rvPap: Float64Array, restriction: number,
) {
  const segments = new Float64Array(CHORD_SEGMENTS * CHORD_STRIDE);
  const bounds = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  let offset = 0;
  function segment(start: ArrayLike<number>, end: ArrayLike<number>, radius: number) {
    for (let k = 0; k < 3; k++) {
      const a = start[k]!, b = end[k]!;
      segments[offset+k] = a;
      segments[offset+3+k] = b;
      bounds[k] = Math.min(bounds[k]!, a - radius, b - radius);
      bounds[k+3] = Math.max(bounds[k+3]!, a + radius, b + radius);
    }
    segments[offset+6] = radius;
    offset += CHORD_STRIDE;
  }
  const a = [0, 0, 0], b = [0, 0, 0], fork = [0, 0, 0];
  function bifurcate(pap: ArrayLike<number>, fused: number) {
    // In the restricted rheumatic apparatus the thicker common trunk extends
    // farther toward the leaflets and its separate distal branches are shorter.
    const f = 0.48 + 0.23 * fused;
    for (let k = 0; k < 3; k++) fork[k] = pap[k]! + f * (0.5 * (a[k]! + b[k]!) - pap[k]!);
    segment(pap, fork, 0.052 + 0.025 * fused);
    segment(fork, a, 0.038 + 0.016 * fused);
    segment(fork, b, 0.042 + 0.016 * fused);
  }
  for (const leaflet of [0, 1] as const) {
    for (const side of [-1, 1]) {
      const pap = paps.subarray(side < 0 ? 3 : 11);
      mitralLeafletPoint(mv, leaflet, side * (leaflet === 0 ? 0.20 : 0.48), 1, a);
      mitralLeafletPoint(mv, leaflet, side * (leaflet === 0 ? 0.50 : 0.76), leaflet === 0 ? 0.79 : 1, b);
      bifurcate(pap, restriction);
    }
  }
  skirtTip(tv, tv.zones[0]!, -0.50, a);
  skirtTip(tv, tv.zones[0]!, 0.40, b);
  bifurcate(rvPap.subarray(3), 0);
  return { segments, bounds };
}
