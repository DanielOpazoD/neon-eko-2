import { simpsonSinglePlaneVolume } from '@/clinical/formulas';

/**
 * Method of discs from a traced endocardial contour (spec 16.4). The contour runs from one side of
 * the mitral annulus to the other through the apex (display pixels, any orientation). The long axis
 * goes from the annulus midpoint (first↔last point) to the contour point farthest from it; 20 discs
 * perpendicular to that axis take the width of the contour at each level. LA discs are
 * parallel to the annular plane, using the projected roof height rather than a diagonal.
 */
export interface DiscProfile {
  /** disc diameters (cm) from base to apex */
  diametersCm: number[];
  longAxisCm: number;
  /** annulus midpoint and apex in the input coordinates */
  base: { x: number; y: number };
  apex: { x: number; y: number };
}

/** Expected long axis for foreshortening. The mitral plane moves toward
 * the apex by the case's longitudinal excursion during systole. */
export function lvReferenceLengthCm(
  edLength: number | null, mapseCm: number | undefined, phase: string | undefined,
): number | undefined {
  if (edLength === null) return undefined;
  if (phase !== 'es') return edLength;
  return mapseCm === undefined ? undefined : edLength - mapseCm;
}

/** A double-click near the starting hinge can append one or more points on the
 * closing chord. Walk back over those clicks before using the last point as a
 * second hinge. Leave a short, genuinely open annular chord alone. */
export function openAnnularTrace<T extends { x: number; y: number }>(points: readonly T[]): readonly T[] {
  if (points.length < 5) return points;
  const first = points[0]!;
  const span = (p: T) => Math.hypot(first.x - p.x, first.y - p.y);
  let maxSpan = 0;
  for (const p of points) maxSpan = Math.max(maxSpan, span(p));
  const threshold = 0.15 * maxSpan;
  const last = points.length - 1;
  const lastSpan = span(points[last]!);
  if (lastSpan >= threshold) return points;
  const minHingeSpan = Math.max(threshold, 2 * lastSpan);
  const chordCos = 0.995;
  // A return along the base turns sharply at the opposite hinge. Smooth closed
  // elliptical reference contours have no such hinge and must keep their pole.
  for (let i = last - 1; i >= 3; i--) {
    const p = points[i]!, next = points[i + 1]!;
    const d = span(p);
    const vx = first.x - p.x, vy = first.y - p.y;
    const dx = next.x - p.x, dy = next.y - p.y;
    // Every closing segment must approach the first hinge along the chord,
    // including clicks too close to the start to be the opposite hinge.
    if (span(next) > d || dx * vx + dy * vy < chordCos * Math.hypot(dx, dy) * d) break;
    if (d <= minHingeSpan) continue;
    const prev = points[i - 1]!;
    const ux = p.x - prev.x, uy = p.y - prev.y;
    const dot = ux * vx + uy * vy;
    const scale = Math.hypot(ux, uy) * d;
    if (dot < 0.8 * scale) return points.slice(0, i + 1);
    // Intermediate clicks may subdivide the straight closing chord.
    if (dot < chordCos * scale) break;
  }
  return points;
}

export function discProfileFromContour(
  points: readonly { x: number; y: number }[],
  pxPerCm: number,
  discs = 20,
  axis: 'apex' | 'annular-normal' = 'apex',
): DiscProfile | null {
  points = openAnnularTrace(points);
  if (points.length < 5 || !(pxPerCm > 0)) return null;
  const first = points[0]!,
    last = points[points.length - 1]!;
  const base = { x: (first.x + last.x) / 2, y: (first.y + last.y) / 2 };
  let apex = first;
  let best = -1;
  if (axis === 'annular-normal') {
    const span = Math.hypot(last.x - first.x, last.y - first.y);
    if (span < 1e-6) return null;
    const nx = (first.y - last.y) / span, ny = (last.x - first.x) / span;
    for (const p of points) {
      const h = (p.x - base.x) * nx + (p.y - base.y) * ny;
      if (Math.abs(h) > best) {
        best = Math.abs(h);
        apex = { x: base.x + h * nx, y: base.y + h * ny };
      }
    }
  } else {
    for (const p of points) {
      const d = Math.hypot(p.x - base.x, p.y - base.y);
      if (d > best) {
        best = d;
        apex = p;
      }
    }
  }
  const L = best;
  if (L < 1e-6) return null;
  const ax = (apex.x - base.x) / L,
    ay = (apex.y - base.y) / L; // long axis unit vector
  const px = -ay,
    py = ax; // perpendicular
  // closed polygon: contour + straight base segment
  const poly = [...points, first];
  const diametersCm: number[] = [];
  for (let i = 0; i < discs; i++) {
    const t = ((i + 0.5) / discs) * L;
    const cx = base.x + ax * t,
      cy = base.y + ay * t;
    // intersect the polygon with the line through (cx,cy) along (px,py): solve for s in c + s·p on each edge
    const crossings = axis === 'annular-normal' ? [] as number[] : undefined;
    let sMin = Infinity,
      sMax = -Infinity;
    for (let k = 0; k < poly.length - 1; k++) {
      const a = poly[k]!,
        b = poly[k + 1]!;
      // edge param u ∈ [0,1]: a + u(b−a) = c + s p  → along the axis direction the edge crosses level t
      const aT = (a.x - base.x) * ax + (a.y - base.y) * ay;
      const bT = (b.x - base.x) * ax + (b.y - base.y) * ay;
      if ((aT - t) * (bT - t) > 0 || aT === bT) continue;
      const u = (t - aT) / (bT - aT);
      const ix = a.x + (b.x - a.x) * u,
        iy = a.y + (b.y - a.y) * u;
      const s = (ix - cx) * px + (iy - cy) * py;
      if (crossings && (aT > t) !== (bT > t)) crossings.push(s);
      sMin = Math.min(sMin, s);
      sMax = Math.max(sMax, s);
    }
    // Near an appendage or vein, an LA disc can cross the wall twice before
    // reaching the opposite wall. Measure the continuous atrial body without
    // spanning an intervening layer of tissue or the adjacent side pocket.
    if (crossings && crossings.length > 2) {
      crossings.sort((a, b) => a - b);
      let width = 0;
      for (let k = 1; k < crossings.length; k += 2)
        width = Math.max(width, crossings[k]! - crossings[k - 1]!);
      diametersCm.push(width / pxPerCm);
      continue;
    }
    diametersCm.push(Number.isFinite(sMin) && Number.isFinite(sMax) ? (sMax - sMin) / pxPerCm : 0);
  }
  return { diametersCm, longAxisCm: L / pxPerCm, base, apex };
}

/** Single-plane method-of-discs volume of a traced profile (mL). */
export function volumeFromProfileMl(profile: DiscProfile): number {
  return simpsonSinglePlaneVolume(profile.diametersCm, profile.longAxisCm);
}

/**
 * Whether a structure reaches the deepest samples of the frame, so the sector cuts it (decision 180): a dilated atrium
 * lies past 16 cm in the apical views, and a trace of what shows underestimates its volume by a quarter to a third.
 */
export function cutBySectorDepth(
  hud: { structure: Uint8Array; polar: { lines: number; samples: number } },
  structures: readonly number[],
): boolean {
  const p = hud.polar;
  if (hud.structure.length < p.lines * p.samples) return false;
  for (let li = 0; li < p.lines; li++)
    for (let si = p.samples - 2; si < p.samples; si++)
      if (structures.includes(hud.structure[li * p.samples + si]!)) return true;
  return false;
}
