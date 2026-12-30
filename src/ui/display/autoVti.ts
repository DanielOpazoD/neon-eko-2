import type { StripInfo } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import type { VtiSummary } from '@/simulator/measurements/vti';
import {
  envelopePeakIndex, stripDeltaS, stripTimeAtX, stripVelocityAtY, stripYForValue, wrapStripX,
} from './measurementGeometry';
import { computeMonotoneVtiSpline } from './vtiSpline';

type Point = Measurement['geometry'][number];
type Envelope = { velocitiesMps: readonly number[]; x0: number; pixelsPerColumn: number; secondsPerColumn?: number };

/** A relative clock suffices for older strips without an absolute head time. */
export function vtiDeltaS(a: Point, b: Point, strip: StripInfo) {
  return stripDeltaS(a, b, strip.headTimeS === undefined ? { ...strip, headTimeS: 0 } : strip);
}

/** The worker's original samples and summary remain authoritative until an actual edit.
 * Index is proportional to acquisition time even when screen x jumps from right to left. */
export function autoVtiGeometry(trace: Envelope, strip: StripInfo, fullInterval = false) {
  const { velocitiesMps: v, x0, pixelsPerColumn } = trace;
  const point = (i: number, speed: number) => ({
    x: wrapStripX(strip.x + x0 + i * pixelsPerColumn, strip),
    y: stripYForValue(speed, strip),
  });
  const geometry = v.map((speed, i) => point(i, speed));
  const peak = envelopePeakIndex(v);
  if (v.length < 2 || !v[peak] || !v.every(Number.isFinite) || !(pixelsPerColumn > 0)) return null;
  // Preserve a baseline sample at each end, and all of the filling interval on mitral CW.
  const first = fullInterval ? 0 : Math.max(0, v.findIndex(x => x !== 0) - 1);
  const last = fullInterval ? v.length - 1 : Math.min(v.length - 1, v.findLastIndex(x => x !== 0) + 1);
  const indices = new Set([first, Math.round((first + peak) / 2), peak, Math.round((peak + last) / 2), last]);
  const sorted = () => [...indices].sort((a, b) => a - b);
  // Best-first Douglas–Peucker, seeded with the shoulders and crest. On straight
  // stretches split the longest remaining interval instead of bunching the handles.
  while (indices.size < 11) {
    const order = sorted();
    let best = -1, error = 0, longest = 0, middle = 0;
    for (let j = 1; j < order.length; j++) {
      const a = order[j - 1]!, b = order[j]!;
      const dx = (b - a) * pixelsPerColumn, dy = geometry[b]!.y - geometry[a]!.y;
      if (b - a > longest) {
        longest = b - a;
        middle = (a + b) / 2;
      }
      for (let i = Math.floor(a) + 1; i < b; i++) {
        const d = Math.abs(dx * (geometry[i]!.y - geometry[a]!.y) - dy * (i - a) * pixelsPerColumn) / Math.hypot(dx, dy);
        if (d > error) { error = d; best = i; }
      }
    }
    if (indices.size >= 7 && error < 1.5) break;
    if (error > 0.5) indices.add(best);
    else if (longest > 1) indices.add(Math.round(middle));
    else break;
  }
  // A short selection can have fewer than seven distinct columns.
  while (indices.size < 7) {
    const order = sorted();
    let a = first, b = first;
    for (let i = 1; i < order.length; i++) {
      if (order[i]! - order[i - 1]! > b - a) { a = order[i - 1]!; b = order[i]!; }
    }
    indices.add((a + b) / 2);
  }
  const editKnots = sorted().map(i => {
    if (Number.isInteger(i)) return geometry[i]!;
    const a = Math.floor(i);
    return point(i, v[a]! + (i - a) * (v[a + 1]! - v[a]!));
  });
  return {
    geometry, editKnots,
    originalEnvelope: {
      velocitiesMps: [...v],
      secondsPerColumn: trace.secondsPerColumn ?? strip.secondsPerColumn,
      startTimeS: stripTimeAtX(strip, geometry[0]!.x),
    },
  };
}

function cubic(a: number, b: number, c: number, d: number, t: number) {
  const u = 1 - t;
  return u * u * u * a + 3 * t * u * (u * b + t * c) + t * t * t * d;
}

// Four-point Gauss–Legendre integrates both the cubic velocity and its square exactly.
const quadrature = [
  [-0.8611363115940526, 0.34785484513745385], [-0.3399810435848563, 0.6521451548625461],
  [0.3399810435848563, 0.6521451548625461], [0.8611363115940526, 0.34785484513745385],
] as const;

/** Fit once on the continuous time axis. Raster density never enters the integrals. */
export function editedVtiCurve(knots: Point[], strip: StripInfo, includeDiastasis: boolean) {
  if (knots.length < 3 || ![strip.width, strip.height, strip.columns, strip.secondsPerColumn]
    .every(n => Number.isFinite(n) && n > 0)) return null;
  const start = knots[0]!;
  const timed = knots.map(p => ({ x: vtiDeltaS(start, p, strip), y: stripVelocityAtY(p.y, strip) }));
  const segments = computeMonotoneVtiSpline(timed, 0);
  if (!segments) return null;
  const geometry = [start];
  let area = 0, pressure = 0, flowS = 0;
  for (const [i, { cp1, cp2, end }] of segments.entries()) {
    const a = timed[i]!;
    const dt = end.x - a.x;
    if (!(dt > 0)) return null;
    const speed = (t: number) => cubic(a.y, cp1.y, cp2.y, end.y, t);
    const integrate = (lo: number, hi: number) => {
      for (const [node, weight] of quadrature) {
        const v = speed((lo + hi + node * (hi - lo)) / 2);
        const w = dt * weight * (hi - lo) / 2;
        area += Math.abs(v) * w;
        pressure += 4 * v * v * w;
      }
    };
    if (a.y * end.y < 0) {
      // A monotone segment can cross zero only once. Split |v| at the crossing.
      let lo = 0, hi = 1;
      for (let step = 0; step < 40; step++) {
        const mid = (lo + hi) / 2;
        if (speed(mid) * a.y > 0) lo = mid;
        else hi = mid;
      }
      integrate(0, lo);
      integrate(lo, 1);
    } else integrate(0, 1);
    if (includeDiastasis || a.y !== 0 || end.y !== 0) flowS += dt;
    const dx = dt * strip.width / (strip.columns * strip.secondsPerColumn);
    const count = Math.max(8, Math.ceil(dx));
    for (let k = 1; k < count; k++) {
      geometry.push({ x: wrapStripX(knots[i]!.x + dx * k / count, strip), y: stripYForValue(speed(k / count), strip) });
    }
    geometry.push(knots[i + 1]!);
  }
  const peak = envelopePeakIndex(timed.map(p => p.y));
  const vmaxMps = Math.abs(timed[peak]!.y);
  const summary: VtiSummary = {
    vtiCm: 100 * area, vmaxMps, peakGradientMmHg: 4 * vmaxMps ** 2,
    meanGradientMmHg: flowS > 0 ? pressure / flowS : 0,
  };
  return { geometry, summary, peak: knots[peak]!, durationS: timed.at(-1)!.x };
}
