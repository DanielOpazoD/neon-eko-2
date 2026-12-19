export type Point = { x: number; y: number };

/** Extract the dense 4-connected tissue interface between the two hinges through apex/roof,
 * after one single-footprint smoothing pass around the perimeter. */
export function extractEndocardialWall(
  cells: readonly number[],
  lines: number,
  samples: number,
  dTheta: number,
  dr: number,
  hinges: [Point, Point],
  apexOrRoof: Point,
  maxDeviationCm?: number,
): Point[] {
  const mask = new Uint8Array(lines * samples);
  let shallowest = cells[0]!;
  for (const i of cells) {
    mask[i] = 1;
    if (i % samples < shallowest % samples) shallowest = i;
  }
  const occupied = (l: number, s: number) =>
    l >= 0 && l < lines && s >= 0 && s < samples && mask[l * samples + s] === 1;

  const startL = Math.floor(shallowest / samples),
    startS = shallowest % samples;
  let l = startL,
    s = startS,
    dl = 1,
    ds = 0;
  const boundary: Point[] = [];
  // Grid edges are oriented with the cavity on the right. At a point contact
  // follow that same cell before continuing along the outside perimeter.
  do {
    const theta = (l - lines / 2) * dTheta;
    boundary.push({ x: s * dr * Math.sin(theta), y: s * dr * Math.cos(theta) });
    l += dl;
    s += ds;
    const right = occupied(Math.floor(l + 0.5 * (dl - ds)), Math.floor(s + 0.5 * (ds + dl)));
    const left = occupied(Math.floor(l + 0.5 * (dl + ds)), Math.floor(s + 0.5 * (ds - dl)));
    if (!right) [dl, ds] = [-ds, dl];
    else if (left) [dl, ds] = [ds, -dl];
    if (boundary.length > 4 * cells.length) return [];
  } while (l !== startL || s !== startS || dl !== 1 || ds !== 0);

  // Smooth within a single sampling footprint to remove the polar staircase.
  const n = boundary.length;
  const ring = boundary.map((p, i) => {
    const a = boundary[(i + n - 1) % n]!,
      b = boundary[(i + 1) % n]!;
    const dx = (a.x - 2 * p.x + b.x) / 4, dy = (a.y - 2 * p.y + b.y) / 4;
    const fraction = maxDeviationCm === undefined ? 1 : Math.min(1, maxDeviationCm / (Math.hypot(dx, dy) || 1));
    return { x: p.x + fraction * dx, y: p.y + fraction * dy };
  });
  const nearest = (p: Point, farFrom?: Point) => {
    let best = 0,
      dist = Infinity,
      farDist = -Infinity;
    for (let i = 0; i < n; i++) {
      const q = ring[i]!,
        d = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
      const f = farFrom ? (farFrom.x - q.x) ** 2 + (farFrom.y - q.y) ** 2 : 0;
      if (d < dist - 1e-9 || (Math.abs(d - dist) <= 1e-9 && f > farDist)) {
        best = i;
        dist = d;
        farDist = f;
      }
    }
    return best;
  };
  const midHinge = { x: 0.5 * (hinges[0].x + hinges[1].x), y: 0.5 * (hinges[0].y + hinges[1].y) };
  const first = nearest(hinges[0], hinges[1]),
    last = nearest(hinges[1], hinges[0]),
    top = nearest(apexOrRoof, midHinge);
  if (first === last) return [];
  const forward = (top - first + n) % n <= (last - first + n) % n;
  const wall = [ring[first]!];
  for (let i = first; i !== last; ) {
    i = (i + (forward ? 1 : n - 1)) % n;
    wall.push(ring[i]!);
  }
  return wall;
}

/** Area-preserving open-polyline Taubin smoothing (shrink λ + inflate μ), keeping endpoints fixed. */
export function taubinSmoothOpen(
  points: readonly Point[],
  iterations = 4,
  lambda = 0.45,
  mu = -0.47,
): Point[] {
  const n = points.length;
  if (n < 3) return points.map((p) => ({ x: p.x, y: p.y }));
  let cur = points.map((p) => ({ x: p.x, y: p.y }));
  const step = (src: Point[], weight: number): Point[] => {
    const dst = new Array<Point>(n);
    dst[0] = src[0]!;
    dst[n - 1] = src[n - 1]!;
    for (let i = 1; i < n - 1; i++) {
      const a = src[i - 1]!,
        p = src[i]!,
        b = src[i + 1]!;
      dst[i] = {
        x: p.x + weight * (0.5 * (a.x + b.x) - p.x),
        y: p.y + weight * (0.5 * (a.y + b.y) - p.y),
      };
    }
    return dst;
  };
  for (let iter = 0; iter < iterations; iter++) {
    cur = step(step(cur, lambda), mu);
  }
  return cur;
}

/** Non-inverting open-polyline Laplacian smoothing (convex combination of neighbors), keeping endpoints fixed. */
export function laplacianSmoothOpen(
  points: readonly Point[],
  iterations = 3,
  weight = 0.35,
): Point[] {
  const n = points.length;
  if (n < 3) return points.map((p) => ({ x: p.x, y: p.y }));
  let cur = points.map((p) => ({ x: p.x, y: p.y }));
  for (let iter = 0; iter < iterations; iter++) {
    const dst = new Array<Point>(n);
    dst[0] = cur[0]!;
    dst[n - 1] = cur[n - 1]!;
    for (let i = 1; i < n - 1; i++) {
      const a = cur[i - 1]!,
        p = cur[i]!,
        b = cur[i + 1]!;
      dst[i] = {
        x: p.x + weight * (0.5 * (a.x + b.x) - p.x),
        y: p.y + weight * (0.5 * (a.y + b.y) - p.y),
      };
    }
    cur = dst;
  }
  return cur;
}

/** True if any two non-adjacent edges of the closed polygon `[...points, points[0]]` intersect. */
export function polygonHasSelfIntersection(points: readonly Point[]): boolean {
  const n = points.length;
  if (n < 4) return false;
  const eps = 1e-9;
  const cross = (a: Point, b: Point, c: Point) =>
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  const onSeg = (a: Point, b: Point, p: Point) =>
    p.x >= Math.min(a.x, b.x) - eps &&
    p.x <= Math.max(a.x, b.x) + eps &&
    p.y >= Math.min(a.y, b.y) - eps &&
    p.y <= Math.max(a.y, b.y) + eps;
  for (let i = 0; i < n; i++) {
    const a = points[i]!;
    const b = points[(i + 1) % n]!;
    const aMinX = Math.min(a.x, b.x) - eps;
    const aMaxX = Math.max(a.x, b.x) + eps;
    const aMinY = Math.min(a.y, b.y) - eps;
    const aMaxY = Math.max(a.y, b.y) + eps;
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const c = points[j]!;
      const d = points[(j + 1) % n]!;
      if (
        Math.max(c.x, d.x) < aMinX ||
        Math.min(c.x, d.x) > aMaxX ||
        Math.max(c.y, d.y) < aMinY ||
        Math.min(c.y, d.y) > aMaxY
      ) {
        continue;
      }
      const o1 = cross(a, b, c);
      const o2 = cross(a, b, d);
      const o3 = cross(c, d, a);
      const o4 = cross(c, d, b);
      if (o1 * o2 < -eps && o3 * o4 < -eps) return true;
      if (Math.abs(o1) <= eps && onSeg(a, b, c)) return true;
      if (Math.abs(o2) <= eps && onSeg(a, b, d)) return true;
      if (Math.abs(o3) <= eps && onSeg(c, d, a)) return true;
      if (Math.abs(o4) <= eps && onSeg(c, d, b)) return true;
    }
  }
  return false;
}

/** Douglas-Peucker simplification on an open contour, preserving both endpoints. */
export function simplifyOpenContour(wall: readonly Point[], tolerance: number): Point[] {
  if (wall.length <= 2) return wall.map((p) => ({ x: p.x, y: p.y }));
  const contour = [wall[0]!];
  function append(start: number, end: number) {
    const a = wall[start]!,
      b = wall[end]!,
      dx = b.x - a.x,
      dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    let furthest = -1,
      best = tolerance ** 2;
    for (let i = start + 1; i < end; i++) {
      const q = wall[i]!;
      const t = len2 ? Math.max(0, Math.min(1, ((q.x - a.x) * dx + (q.y - a.y) * dy) / len2)) : 0;
      const d = (q.x - a.x - t * dx) ** 2 + (q.y - a.y - t * dy) ** 2;
      if (d > best) {
        best = d;
        furthest = i;
      }
    }
    if (furthest >= 0) {
      append(start, furthest);
      append(furthest, end);
    } else contour.push(b);
  }
  append(0, wall.length - 1);
  return contour;
}

/** Follow the tissue interface of one four-connected chamber component. The two hinges
 * delimit the valve edge that is replaced by a straight annular closure. */
export function endocardialBoundary(
  cells: readonly number[],
  lines: number,
  samples: number,
  dTheta: number,
  dr: number,
  hinges: [Point, Point],
  apexOrRoof: Point,
  maxDeviationCm?: number,
): Point[] {
  const wall = extractEndocardialWall(cells, lines, samples, dTheta, dr, hinges, apexOrRoof, maxDeviationCm);
  if (wall.length < 2) return [];
  // Keep editable vertices where curvature requires them; straight runs need two endpoints.
  const tolerance = Math.min(maxDeviationCm ?? Infinity, Math.max(dr, Math.hypot(apexOrRoof.x, apexOrRoof.y) * dTheta) * 0.33);
  return simplifyOpenContour(wall, tolerance);
}
