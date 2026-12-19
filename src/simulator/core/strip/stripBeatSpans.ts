export interface BeatSpan {
  beatIndex: number;
  c0: number;
  c1: number;
  maxTimeS: number;
  minPhase: number;
  maxPhase: number;
  /** True when this beat crosses the circular strip wrap boundary (`c0 > c1`, columns `c0..cols-1, 0..c1`). */
  wrapped?: boolean;
}

/** Number of columns in a contiguous or circularly wrapped beat span. */
export function spanLength(span: Pick<BeatSpan, 'c0' | 'c1'>, cols: number): number {
  return span.c0 <= span.c1 ? span.c1 - span.c0 + 1 : cols - span.c0 + span.c1 + 1;
}

/** Column index at chronological offset `offset` (0-based) within a contiguous or wrapped beat span. */
export function spanColAt(span: Pick<BeatSpan, 'c0'>, offset: number, cols: number): number {
  return (span.c0 + offset) % cols;
}

/**
 * Partition written strip columns in chronological order starting after the 2-column sweep gap
 * (`(headCol + 2) % cols`), detecting both contiguous (`c0 <= c1`) and circularly wrapped
 * (`c0 > c1`, crossing `cols - 1 -> 0`) complete beats without ever crossing `headCol`.
 */
export function findSpectralBeatSpans(
  cols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
): BeatSpan[] {
  if (cols <= 2) return [];
  const headCol = ((head % cols) + cols) % cols;
  const startCol = (headCol + 2) % cols;
  const spans: BeatSpan[] = [];
  let cur: BeatSpan | null = null;
  for (let k = 0; k < cols - 2; k++) {
    const c = (startCol + k) % cols;
    const t = stripSampleTime[c] ?? 0;
    if (!(t > 0)) {
      if (cur) {
        spans.push(cur);
        cur = null;
      }
      continue;
    }
    const beat = stripBeatIndex[c] ?? 0;
    const ph = stripPhase[c] ?? 0;
    if (!cur || cur.beatIndex !== beat || t < cur.maxTimeS - 1e-6 || t - cur.maxTimeS > 0.15) {
      if (cur) spans.push(cur);
      cur = { beatIndex: beat, c0: c, c1: c, maxTimeS: t, minPhase: ph, maxPhase: ph };
    } else {
      cur.c1 = c;
      if (cur.c0 > c) cur.wrapped = true;
      if (t > cur.maxTimeS) cur.maxTimeS = t;
      if (ph < cur.minPhase) cur.minPhase = ph;
      if (ph > cur.maxPhase) cur.maxPhase = ph;
    }
  }
  if (cur) spans.push(cur);
  return spans;
}

/**
 * Partition written M-mode columns in chronological order starting after the 2-column sweep gap
 * (`(headCol + 2) % cols`), preserving circularly wrapped beats across `cols - 1 -> 0`.
 * Uses real `stripBeatIndex` when provided, falling back to phase wrap-around (no ground truth).
 */
export function findMmodeBeatSpans(
  cols: number,
  head: number,
  stripPhase: Float32Array,
  stripSampleTime: Float64Array,
  stripBeatIndex?: Uint32Array,
): BeatSpan[] {
  if (cols <= 2) return [];
  const headCol = ((head % cols) + cols) % cols;
  const startCol = (headCol + 2) % cols;
  const spans: BeatSpan[] = [];
  let cur: BeatSpan | null = null;
  let beatCounter = 0;
  let prevPh = -1;
  for (let k = 0; k < cols - 2; k++) {
    const c = (startCol + k) % cols;
    const t = stripSampleTime[c] ?? 0;
    if (!(t > 0)) {
      if (cur) {
        spans.push(cur);
        cur = null;
      }
      prevPh = -1;
      continue;
    }
    const ph = stripPhase[c] ?? 0;
    const beat = stripBeatIndex ? (stripBeatIndex[c] ?? 0) : 0;
    const newBeat = stripBeatIndex
      ? !cur || cur.beatIndex !== beat || t < cur.maxTimeS - 1e-6 || t - cur.maxTimeS > 0.15
      : !cur || (prevPh >= 0 && ph < prevPh - 0.45) || t < cur.maxTimeS - 1e-6 || t - cur.maxTimeS > 0.15;
    if (newBeat) {
      if (cur) spans.push(cur);
      const id = stripBeatIndex ? beat : ++beatCounter;
      cur = { beatIndex: id, c0: c, c1: c, maxTimeS: t, minPhase: ph, maxPhase: ph };
    } else {
      cur!.c1 = c;
      if (cur!.c0 > c) cur!.wrapped = true;
      if (t > cur!.maxTimeS) cur!.maxTimeS = t;
      if (ph < cur!.minPhase) cur!.minPhase = ph;
      if (ph > cur!.maxPhase) cur!.maxPhase = ph;
    }
    prevPh = ph;
  }
  if (cur) spans.push(cur);
  return spans;
}
