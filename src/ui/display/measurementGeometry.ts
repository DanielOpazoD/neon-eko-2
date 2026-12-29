import type { SimOutput, StripInfo } from '@/simulator/core/protocol';
import { meanGradientOnSegment, type VtiSummary } from '@/simulator/measurements/vti';

/** Linear distance in cm between two sector pixels. */
export function computeLinearCm(
  a: { x: number; y: number },
  b: { x: number; y: number },
  pxPerCm: number,
): number {
  return Math.hypot(a.x - b.x, a.y - b.y) / pxPerCm;
}

/** Vertical excursion in cm between two M-mode strip pixels. */
export function computeMModeExcursionCm(
  a: { x: number; y: number },
  b: { x: number; y: number },
  strip: Pick<StripInfo, 'height' | 'topValue' | 'bottomValue'>,
): number {
  return (Math.abs(a.y - b.y) / strip.height) * Math.abs(strip.bottomValue - strip.topValue);
}

/** What places a strip point in time: the sweep (head column and time) and the seconds each column spans. */
export type StripSweep = Partial<Pick<StripInfo, 'x' | 'width' | 'columns' | 'headColumn' | 'headTimeS' | 'secondsPerColumn'>>;

/**
 * Acquisition time (s) of the strip at `x`: the newest column's centre at the head time, older to the left of the sweep
 * marker and the oldest just right of it. The time wraps on the marker, the head column's left edge: wrapping half a
 * column earlier read the right half of the newest column as the oldest instant (2533 ms back for 466 ms). Null without a
 * sweep (before the first column).
 */
export function stripTimeAtX(strip: StripSweep, x: number): number | null {
  const { columns, width, headColumn, headTimeS, secondsPerColumn } = strip;
  if (headTimeS === undefined || headColumn === undefined || !(columns! > 0) || !(width! > 0) || !(secondsPerColumn! > 0))
    return null;
  const c = ((x - (strip.x ?? 0)) / width!) * columns!;
  const back = (((headColumn - c) % columns!) + columns!) % columns! - 0.5;
  return headTimeS - back * secondsPerColumn!;
}

/**
 * Seconds from strip point `a` to strip point `b` (negative when `b` was acquired first), from their acquisition times.
 * On a frozen sweep the columns right of the marker are older than those left of it: two clicks across the marker read
 * the screen span minus the true interval when counted in pixels (an RR of 928 ms read 1072 ms at 50 mm/s). Pixels × seconds
 * per column without a sweep; the same value on one side of the marker.
 */
export function stripDeltaS(a: { x: number }, b: { x: number }, strip: StripSweep): number {
  const ta = stripTimeAtX(strip, a.x);
  const tb = stripTimeAtX(strip, b.x);
  if (ta === null || tb === null) return (b.x - a.x) * (strip.secondsPerColumn ?? 0);
  return tb - ta;
}

/** Protocol id of the colour M-mode flow propagation velocity, measured with the two-click M-mode caliper. */
export const CMM_VP_ID = 'cmm-vp';

/** Neutral oblique-plane message used during a blind exam (omits view & landmark spoilers). */
export const OBLIQUE_BLIND_MESSAGE =
  'Plano oblicuo para cuantificar el volumen del VI; centra el eje longitudinal y adquiere otro latido.';

/**
 * Slope (cm/s) of a line between two M-mode strip pixels: depth travelled over the time between them. On colour M-mode
 * it is the flow propagation velocity (Vp) of the aliasing front. Null when both points fall in the same column.
 */
export function computeMModeSlopeCmps(
  a: { x: number; y: number },
  b: { x: number; y: number },
  strip: Pick<StripInfo, 'height' | 'topValue' | 'bottomValue' | 'secondsPerColumn'> & StripSweep,
): number | null {
  const dtS = Math.abs(stripDeltaS(a, b, strip));
  if (!(dtS > 0)) return null;
  return computeMModeExcursionCm(a, b, strip) / dtS;
}

/** Velocity value (m/s, signed) at a y pixel on a spectral strip. */
export function stripVelocityAtY(
  y: number,
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue'>,
): number {
  return strip.topValue + ((y - strip.y) / strip.height) * (strip.bottomValue - strip.topValue);
}

/** Pixel y coordinate on a spectral or M-mode strip corresponding to physical value `val`. */
export function stripYForValue(
  val: number,
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue'>,
): number {
  return strip.y + ((val - strip.topValue) / (strip.bottomValue - strip.topValue)) * strip.height;
}

/** Hatle linear-slope conversion factor from deceleration time to pressure half-time (1 − 1/√2 ≈ 0.29). */
export const PHT_FROM_DT_FACTOR = 0.29;

/** Pressure half-time (ms) derived from linear Doppler deceleration time (ms): PHT = 0.29 × DT. */
export function pressureHalfTimeFromDtMs(dtMs: number): number {
  return dtMs * PHT_FROM_DT_FACTOR;
}

/** Whether a protocol measurement id represents a pressure half-time (PHT) rather than a full deceleration time. */
export function isPhtMeasurementId(id: string | null | undefined): boolean {
  return id === 'ar-pht' || id === 'mitral-pht';
}

export { colorPisaAliasingVelocityMps } from '@/clinical/formulas';

/**
 * The linear intercept and DT describe the drawn slope. The measured value is DT,
 * mitral PHT (Hatle), or AR PHT from the exponential decay of pressure ∝ v².
 * The AR fit needs two nonzero velocities on the same side of the baseline.
 */
export function computeDecelerationTime(
  a: { x: number; y: number },
  b: { x: number; y: number },
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue' | 'secondsPerColumn'> & StripSweep,
  measurementId?: string | null,
): { dtMs: number; valueMs: number; peakMps: number; intercept: { x: number; y: number } } | null {
  const peak = stripVelocityAtY(a.y, strip);
  const end = stripVelocityAtY(b.y, strip);
  const v0 = Math.abs(peak);
  const v1 = Math.abs(end);
  // the times of acquisition, so a peak right of the sweep marker and a slope end left of it read their true interval
  const dtSlope = stripDeltaS(a, b, strip);
  if (!(v0 > v1 && dtSlope > 0)) return null;
  if (measurementId === 'ar-pht' && !(peak * end > 0)) return null;
  const extraS = (v1 * dtSlope) / (v0 - v1);
  const yBase = stripYForValue(0, strip);
  const dtMs = (dtSlope + extraS) * 1000;
  const valueMs = measurementId === 'ar-pht'
    ? dtSlope * 1000 * Math.LN2 / (2 * Math.log(v0 / v1))
    : measurementId === 'mitral-pht' ? pressureHalfTimeFromDtMs(dtMs) : dtMs;
  return {
    dtMs,
    valueMs,
    peakMps: v0,
    // placed by time past the slope end: it may fall beyond the sweep marker, on older columns
    intercept: { x: b.x + extraS / strip.secondsPerColumn, y: yBase },
  };
}

/** Resamples a manually clicked spectral VTI polyline onto 1-pixel columns as positive velocities (m/s). */
export function resampleManualVti(
  points: readonly { x: number; y: number }[],
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue'>,
): { sorted: { x: number; y: number }[]; velocitiesMps: number[] } {
  const sorted = [...points].sort((a, b) => a.x - b.x);
  const velocitiesMps: number[] = [];
  if (sorted.length < 2) return { sorted, velocitiesMps };
  const x0 = sorted[0]!.x;
  const x1 = sorted[sorted.length - 1]!.x;
  for (let x = x0; x <= x1; x += 1) {
    let i = 0;
    while (i < sorted.length - 2 && sorted[i + 1]!.x < x) i++;
    const a = sorted[i]!;
    const b = sorted[i + 1]!;
    const t = b.x === a.x ? 0 : (x - a.x) / (b.x - a.x);
    const y = a.y + (b.y - a.y) * t;
    velocitiesMps.push(Math.abs(stripVelocityAtY(y, strip)));
  }
  return { sorted, velocitiesMps };
}

/**
 * Exact continuous piecewise-linear ASE VTI & gradient summary directly over manually clicked
 * spectral vertices `(x, y)`. Avoids 1-pixel endpoint truncation when `x1 - x0` is non-integer,
 * guarantees `VTI (cm) = ∫ |v(cm/s)| · dt(ms) / 1000` is invariant to sweep speed, and orders/integrates
 * vertices by acquisition time via `stripDeltaS` when sweep metadata is present so traces spanning
 * the live sweep wrap remain exact.
 */
export function summarizeManualVti(
  points: readonly { x: number; y: number }[],
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue' | 'secondsPerColumn'> & StripSweep,
  includeDiastasis = false,
): { sorted: { x: number; y: number }[]; summary: VtiSummary } {
  const sorted = [...points].sort((a, b) => {
    const dt = stripDeltaS(b, a, strip);
    return dt !== 0 ? dt : a.x - b.x;
  });
  if (sorted.length < 2) {
    return {
      sorted,
      summary: { vtiCm: 0, vmaxMps: 0, meanGradientMmHg: 0, peakGradientMmHg: 0 },
    };
  }
  const vSigned = sorted.map((pt) => stripVelocityAtY(pt.y, strip));
  let vmaxMps = 0;
  for (const v of vSigned) vmaxMps = Math.max(vmaxMps, Math.abs(v));
  let areaM = 0;
  let gradTimeSum = 0;
  let flowTimeS = 0;
  for (let i = 1; i < sorted.length; i++) {
    const dtS = stripDeltaS(sorted[i - 1]!, sorted[i]!, strip);
    if (!(dtS > 0)) continue;
    const va = vSigned[i - 1]!;
    const vb = vSigned[i]!;
    // Split if the segment crosses the zero baseline so |v(t)| integrates exactly over both triangles
    if ((va > 0 && vb < 0) || (va < 0 && vb > 0)) {
      const f = Math.abs(va) / (Math.abs(va) + Math.abs(vb));
      const dt1 = dtS * f;
      const dt2 = dtS * (1 - f);
      areaM += 0.5 * Math.abs(va) * dt1 + 0.5 * Math.abs(vb) * dt2;
    } else {
      const a = Math.abs(va);
      const b = Math.abs(vb);
      areaM += 0.5 * (a + b) * dtS;
    }
    if (includeDiastasis || va !== 0 || vb !== 0) {
      gradTimeSum += meanGradientOnSegment(va, vb) * dtS;
      flowTimeS += dtS;
    }
  }
  return {
    sorted,
    summary: {
      vtiCm: areaM * 100,
      vmaxMps,
      meanGradientMmHg: flowTimeS > 0 ? gradTimeSum / flowTimeS : 0,
      peakGradientMmHg: 4 * vmaxMps * vmaxMps,
    },
  };
}

/**
 * Whether the armed tool measures at `p` on this frame: the sector for the caliper and Simpson, its strip for the rest.
 * The caliper also measures on an M-mode trace, as on a scanner (LVIDd, IVSd, LA AP, IVC in M-mode). Spectral columns
 * acquired before the last cursor or gate move stay on screen but are not measured: the measurement would be judged
 * against the gate now in effect.
 */
export function toolActsAt(
  tool: string,
  p: { x: number; y: number },
  hud: Pick<SimOutput, 'sector' | 'strip'>,
): boolean {
  const strip = hud.strip;
  const onStrip = strip.kind !== null && p.y >= strip.y && !stripColumnBeforeMove(strip, p.x);
  switch (tool) {
    case 'caliper':
      return p.y < hud.sector.height || (onStrip && strip.kind === 'm-mode');
    case 'simpson':
      return p.y < hud.sector.height;
    case 'velocity':
    case 'vti':
    case 'auto-vti':
    case 'slope':
      return onStrip && strip.kind === 'spectral';
    case 'tapse':
      return onStrip && strip.kind === 'm-mode';
    case 'time':
      return onStrip;
    default:
      return false;
  }
}

/** Seconds between the strip column at `x` and the frozen frame (the newest column), on the strip's sweep. */
function stripAgeS(strip: SimOutput['strip'], x: number): number {
  const col = Math.max(0, Math.min(strip.columns - 1, Math.round(((x - strip.x) / strip.width) * strip.columns)));
  const ageCols = (((strip.headColumn - col) % strip.columns) + strip.columns) % strip.columns;
  return ageCols * strip.secondsPerColumn;
}

/**
 * Whether the strip at `x` was acquired before the cursor or gate took its position (`positionSinceS`): the time at `x`
 * on the sweep, the newest column's centre at the head time (`ecgTimeAtX`), so the boundary falls on a column's edge.
 */
export function stripColumnBeforeMove(strip: SimOutput['strip'], x: number): boolean {
  if (strip.positionSinceS === undefined) return false;
  const t = stripTimeAtX(strip, x);
  return t !== null && t < strip.positionSinceS;
}

/**
 * Seconds from the strip column at `x` back to the 2D frame on screen. Frozen, the cine can show an older frame than
 * the strip's newest column (TD/TS, a click on the ECG, ← →), while the strip stays where it froze: counted from the
 * head instead, an LVIDd column graded at 0.62 of the RR at cine offset −11 (mean error 0.17-0.45 of the RR at offsets
 * −5 to −20). Negative for a column newer than the frame shown.
 */
function stripAgeFromFrameS(hud: Pick<SimOutput, 'strip' | 'timeS'>, x: number): number {
  const lead = hud.strip.headTimeS !== undefined && Number.isFinite(hud.timeS) ? hud.strip.headTimeS - hud.timeS : 0;
  return stripAgeS(hud.strip, x) - lead;
}

/**
 * Cardiac phase (0..1) of the strip column at `x`, counted back from the phase of the frame on screen at its RR; null
 * without a sweep. Against the clock's own phase on frozen PLAX M-mode strips of the 10 cases: mean error 0.002-0.020
 * of the RR, at most 0.06 where the RR varies with breathing (tamponade, MS), at any cine offset.
 */
export function stripColumnPhase(hud: Pick<SimOutput, 'strip' | 'phase' | 'rrS' | 'timeS'>, x: number): number | null {
  const { strip } = hud;
  if (!(strip.width > 0) || !(strip.columns > 0) || !(strip.secondsPerColumn > 0)) return null;
  const p = hud.phase - stripAgeFromFrameS(hud, x) / Math.max(0.35, hud.rrS);
  return ((p % 1) + 1) % 1;
}

/**
 * Resolved chronological range for a two-click spectral `auto-vti` selection on a circular strip.
 * When the two clicks bracket a beat wrapping across the right/left border (`W → 0`) without
 * crossing `headColumn`, `wrapped` is true and `start.x > end.x`. When the two clicks straddle
 * `headColumn` (the discontinuity between newest and oldest columns), `crossesHead` is true.
 */
export interface AutoVtiRange {
  start: { x: number; y: number };
  end: { x: number; y: number };
  dtS: number;
  wrapped: boolean;
  crossesHead: boolean;
}

function forwardArcCrossesHead(startX: number, endX: number, headX: number): boolean {
  return startX <= endX
    ? startX < headX && headX < endX
    : headX > startX || headX < endX;
}

export function resolveAutoVtiRange(
  a: { x: number; y: number },
  b: { x: number; y: number },
  strip: Pick<StripInfo, 'x' | 'width' | 'columns' | 'headColumn' | 'secondsPerColumn'> & StripSweep,
): AutoVtiRange {
  const hasSweep =
    strip.width > 0 &&
    strip.columns > 0 &&
    strip.headColumn !== undefined &&
    strip.secondsPerColumn > 0;
  const headCol = hasSweep ? ((strip.headColumn % strip.columns) + strip.columns) % strip.columns : 0;
  const headX = hasSweep ? strip.x + (headCol / strip.columns) * strip.width : 0;
  const ta = stripTimeAtX(strip, a.x);
  const tb = stripTimeAtX(strip, b.x);
  if (ta !== null && tb !== null) {
    const start = ta <= tb ? a : b;
    const end = ta <= tb ? b : a;
    const dtS = Math.abs(tb - ta);
    const wrapped = start.x > end.x;
    const sweepS = strip.columns * strip.secondsPerColumn;
    // Allow long single-beat wrapped flows (e.g. 550 ms mitral/MR at 100 mm/s -> up to 75% / 750 ms)
    // while still rejecting clicks that straddle headColumn directly (wrap complement > 75% of sweep)
    // and checking explicitly whether headX falls inside the forward circular arc [start.x → end.x].
    const maxWrappedS = Math.min(sweepS * 0.75, Math.max(sweepS * 0.5, 0.75));
    const crossesHead =
      (headCol > 0 && forwardArcCrossesHead(start.x, end.x, headX)) ||
      (wrapped && dtS > maxWrappedS);
    return { start, end, dtS, wrapped: wrapped && !crossesHead, crossesHead };
  }
  const start = a.x <= b.x ? a : b;
  const end = a.x <= b.x ? b : a;
  const dtS = Math.abs(stripDeltaS(start, end, strip));
  const crossesHead = hasSweep && headCol > 0 && forwardArcCrossesHead(start.x, end.x, headX);
  return { start, end, dtS, wrapped: false, crossesHead };
}

/**
 * Splits a strip-space polyline into contiguous screen segments whenever consecutive vertices wrap
 * across the strip's right/left sweep border (`strip.x + strip.width → strip.x`), interpolating the
 * crossing `y` at both edges so neither strokes nor VTI area fills draw a flyback across the sweep bar.
 */
export function splitWrappedStripSegments(
  pts: readonly { x: number; y: number }[],
  strip?: StripSweep | null,
  chronological = false,
): { x: number; y: number }[][] {
  if (!pts.length) return [];
  if (!strip || !(strip.width! > 0) || pts.length < 2) return [pts.map((p) => ({ ...p }))];
  const left = strip.x ?? 0;
  const width = strip.width!;
  const right = left + width;
  const hasSweepTime =
    strip.headTimeS !== undefined &&
    strip.headColumn !== undefined &&
    strip.columns! > 0 &&
    strip.secondsPerColumn! > 0;
  const headCol = hasSweepTime
    ? ((strip.headColumn! % strip.columns!) + strip.columns!) % strip.columns!
    : 0;
  const headX = hasSweepTime ? left + (headCol / strip.columns!) * width : 0;
  const sweepS = hasSweepTime ? strip.columns! * strip.secondsPerColumn! : 0;
  const maxWrapS = hasSweepTime ? Math.min(sweepS * 0.75, Math.max(sweepS * 0.5, 0.75)) : 0;

  const segments: { x: number; y: number }[][] = [[{ ...pts[0]! }]];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1]!;
    const b = pts[i]!;
    const bothInside = a.x >= left && a.x <= right && b.x >= left && b.x <= right;
    let forwardWrap = false;
    let reverseWrap = false;
    if (bothInside) {
      if (hasSweepTime) {
        const ta = stripTimeAtX(strip, a.x);
        const tb = stripTimeAtX(strip, b.x);
        if (ta !== null && tb !== null) {
          if (
            b.x < a.x &&
            ta < tb &&
            tb - ta <= maxWrapS &&
            !(headCol > 0 && forwardArcCrossesHead(a.x, b.x, headX))
          ) {
            forwardWrap = true;
          } else if (
            b.x > a.x &&
            tb < ta &&
            ta - tb <= maxWrapS &&
            !(headCol > 0 && forwardArcCrossesHead(b.x, a.x, headX))
          ) {
            reverseWrap = true;
          }
        }
      } else if (b.x < a.x && a.x - b.x > width * 0.5) {
        forwardWrap = true;
      } else if (!chronological && b.x > a.x && b.x - a.x > width * 0.5) {
        reverseWrap = true;
      }
    }
    if (forwardWrap) {
      const dRight = right - a.x;
      const dLeft = b.x - left;
      const span = dRight + dLeft;
      const yEdge = span > 0 ? a.y + ((b.y - a.y) * dRight) / span : (a.y + b.y) / 2;
      segments[segments.length - 1]!.push({ x: right, y: yEdge });
      segments.push([{ x: left, y: yEdge }, { ...b }]);
    } else if (reverseWrap) {
      const dLeft = a.x - left;
      const dRight = right - b.x;
      const span = dLeft + dRight;
      const yEdge = span > 0 ? a.y + ((b.y - a.y) * dLeft) / span : (a.y + b.y) / 2;
      segments[segments.length - 1]!.push({ x: left, y: yEdge });
      segments.push([{ x: right, y: yEdge }, { ...b }]);
    } else {
      segments[segments.length - 1]!.push({ ...b });
    }
  }
  return segments;
}

/**
 * Estimate which cardiac beat on a frozen Doppler/M-mode strip was clicked so measuring
 * 3–5 consecutive beats in atrial fibrillation assigns distinct beatIndex values for ASE averaging.
 * Averages real acquisition time (`stripTimeAtX`) rather than linear pixel `x` so traces wrapping
 * across `W → 0` never land on `headColumn`, and ignores the extrapolated baseline intercept (`p[2]`)
 * of 3-point deceleration/PHT slopes so long slopes never pull the beat 1–2 cycles backward.
 */
export function estimateStripBeatIndex(
  hud: SimOutput,
  geometry: { x: number; y: number }[],
  kind?: string,
): number {
  const { strip } = hud;
  if (
    !geometry.length ||
    !(strip.width > 0) ||
    !(strip.columns > 0) ||
    !(strip.secondsPerColumn > 0)
  ) {
    return hud.beatIndex;
  }
  const sample = geometry.length === 3 && kind === 'time' ? geometry.slice(0, 2) : geometry;
  let ageS: number;
  if (strip.headTimeS !== undefined) {
    let timeSum = 0;
    let timeCount = 0;
    for (const p of sample) {
      const t = stripTimeAtX(strip, p.x);
      if (t !== null) {
        timeSum += t;
        timeCount++;
      }
    }
    if (timeCount === 0) return hud.beatIndex;
    const meanTimeS = timeSum / timeCount;
    const refTimeS = Number.isFinite(hud.timeS) ? hud.timeS : strip.headTimeS;
    ageS = refTimeS - meanTimeS;
  } else {
    // Without headTimeS, average circular per-point strip age rather than linear pixel x.
    ageS = sample.reduce((acc, p) => acc + stripAgeFromFrameS(hud, p.x), 0) / sample.length;
  }
  const rr = Math.max(0.35, hud.rrS);
  const elapsedInBeatS = Math.max(0, Math.min(1, hud.phase)) * rr;
  if (ageS <= elapsedInBeatS + 0.08) {
    // the frame's own beat, or one after it when the column is newer than the frame shown
    return hud.beatIndex + Math.max(0, Math.floor((elapsedInBeatS - ageS) / rr));
  }
  const beatsAgo = 1 + Math.floor((ageS - elapsedInBeatS) / rr);
  return Math.max(0, hud.beatIndex - beatsAgo);
}

/** Wraps an absolute strip x coordinate into `[strip.x, strip.x + strip.width)` when `strip.width > 0`. */
export function wrapStripX(x: number, strip: Pick<StripInfo, 'x' | 'width'>): number {
  return strip.width > 0
    ? strip.x + ((((x - strip.x) % strip.width) + strip.width) % strip.width)
    : x;
}

/** The column of a traced envelope with the highest speed: where AV Vmax sits on an AV VTI trace. */
export function envelopePeakIndex(velocitiesMps: readonly number[]): number {
  let peakIdx = 0;
  for (let i = 1; i < velocitiesMps.length; i++)
    if (Math.abs(velocitiesMps[i]!) > Math.abs(velocitiesMps[peakIdx]!)) peakIdx = i;
  return peakIdx;
}
