export interface BeatSpan {
  beatIndex: number;
  c0: number;
  c1: number;
  maxTimeS: number;
  minPhase: number;
  maxPhase: number;
}

/** Partition written strip columns into contiguous non-wrapping beat segments away from the sweep head. */
export function findSpectralBeatSpans(
  cols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
): BeatSpan[] {
  const headCol = ((head % cols) + cols) % cols;
  const spans: BeatSpan[] = [];
  let cur: BeatSpan | null = null;
  for (let c = 0; c < cols; c++) {
    const t = stripSampleTime[c] ?? 0;
    const atSweep = c === headCol || c === (headCol + 1) % cols;
    if (!(t > 0) || atSweep) {
      if (cur) {
        spans.push(cur);
        cur = null;
      }
      continue;
    }
    const beat = stripBeatIndex[c] ?? 0;
    const ph = stripPhase[c] ?? 0;
    if (!cur || cur.beatIndex !== beat || Math.abs(t - cur.maxTimeS) > 0.15) {
      if (cur) spans.push(cur);
      cur = { beatIndex: beat, c0: c, c1: c, maxTimeS: t, minPhase: ph, maxPhase: ph };
    } else {
      cur.c1 = c;
      if (t > cur.maxTimeS) cur.maxTimeS = t;
      if (ph < cur.minPhase) cur.minPhase = ph;
      if (ph > cur.maxPhase) cur.maxPhase = ph;
    }
  }
  if (cur) spans.push(cur);
  return spans;
}

/** Partition written M-mode columns into contiguous beat spans using phase wrap-around (no ground truth). */
export function findMmodeBeatSpans(
  cols: number,
  head: number,
  stripPhase: Float32Array,
  stripSampleTime: Float64Array,
): BeatSpan[] {
  const headCol = ((head % cols) + cols) % cols;
  const spans: BeatSpan[] = [];
  let cur: BeatSpan | null = null;
  let beatCounter = 0;
  let prevPh = -1;
  for (let c = 0; c < cols; c++) {
    const t = stripSampleTime[c] ?? 0;
    const atSweep = c === headCol || c === (headCol + 1) % cols;
    if (!(t > 0) || atSweep) {
      if (cur) {
        spans.push(cur);
        cur = null;
      }
      prevPh = -1;
      continue;
    }
    const ph = stripPhase[c] ?? 0;
    const wrapped = prevPh >= 0 && ph < prevPh - 0.45;
    const timeJump = cur !== null && Math.abs(t - cur.maxTimeS) > 0.15;
    if (!cur || wrapped || timeJump) {
      if (cur) spans.push(cur);
      beatCounter++;
      cur = { beatIndex: beatCounter, c0: c, c1: c, maxTimeS: t, minPhase: ph, maxPhase: ph };
    } else {
      cur.c1 = c;
      if (t > cur.maxTimeS) cur.maxTimeS = t;
      if (ph < cur.minPhase) cur.minPhase = ph;
      if (ph > cur.maxPhase) cur.maxPhase = ph;
    }
    prevPh = ph;
  }
  if (cur) spans.push(cur);
  return spans;
}
