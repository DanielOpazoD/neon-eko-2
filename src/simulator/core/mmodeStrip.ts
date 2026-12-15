/**
 * M-mode acquisition (decision 84). A clinical M-mode fires its line 1000–2000 times a second and each column of the
 * trace is a millisecond or two of those pulses; the simulator cannot trace a fine line that often, so it keeps the lines
 * it has traced for the current probe, cursor and imaging settings in phase bins of the beat (the heart model is a
 * function of the cycle phase) and forms every column from the lines nearest to its own instant. While the bins fill
 * (the first beats after the cursor or the probe moves) a column is interpolated between the nearest traced lines; once
 * they are full every column is its own instant and no time is dropped.
 */

import { MMODE_PRF_HZ } from '@/simulator/renderer/pulseTiming';

/** Sample length of an M-mode line (cm): a quarter of the axial pulse at 2.5 MHz (0.89 mm) and half a scatterer cell (0.4 mm). */
export const MMODE_SAMPLE_CM = 0.02;

/**
 * M-mode pulse repetition frequency (pulses/s), defined with the rest of the transmit schedule (pulseTiming.ts) so that
 * the trace, the 2D frame rate beside it and the acoustic output read the same pulses.
 */
export { MMODE_PRF_HZ };

/** Slowest rate a strip advances at (Hz): the sweep moves in steps of at most 33 ms whatever the 2D cadence. */
export const STRIP_TICK_HZ = 30;

/**
 * Share of each simulation step that tracing new M-mode lines may take. A strip steps at the 2D cadence or at
 * STRIP_TICK_HZ, whichever is faster (sim.worker.ts), so the budget is sized by that step: with a quarter of the time
 * left to the 2D (colour M-mode, 17 Hz) a frame-sized budget took 70 % of each 33 ms strip tick.
 */
export const MMODE_TRACE_SHARE = 0.4;

export function mmodeLineSamples(depthCm: number): number {
  return Math.max(64, Math.ceil(depthCm / MMODE_SAMPLE_CM));
}

/** Phase bins per beat: the power of two nearest to the columns drawn in one beat, within [128, 2048]. */
export function mmodePhaseBins(columnsPerSecond: number, rrS: number): number {
  const perBeat = Math.max(1, columnsPerSecond * rrS);
  return Math.min(2048, Math.max(128, 2 ** Math.round(Math.log2(perBeat))));
}

/** Pulses that fall into one column: their envelopes are averaged, so receiver noise drops by √n and tissue echoes stay. */
export function mmodePulsesPerColumn(columnsPerSecond: number): number {
  return Math.max(1, Math.round(MMODE_PRF_HZ / Math.max(1, columnsPerSecond)));
}

export interface MmodeLine {
  /** Linear pre-console envelope on the line samples. */
  amp: Float32Array;
  /** Axial blood flow velocity on the frame samples (m/s, + toward the probe, NaN without flow or behind a shadow); colour M-mode only. */
  velocity: Float32Array | null;
  /** Absolute Doppler spectral velocity width σ_v (m/s) combining turbulence and transverse aperture broadening; colour M-mode only. */
  sigmaV?: Float32Array | null;
  /** Relative received power [0..1], including depth SNR and steering (0 behind a shadow), for CMM gain/power gating; colour M-mode only. */
  relTrans?: Float32Array | null;
  /** Axial myocardial/valve tissue clutter velocity (m/s, + toward the probe) for CMM wall-filter clutter flash; colour M-mode only. */
  wallVelocity?: Float32Array | null;
  /** Polar tissue ID per frame sample for CMM gain-driven blooming and blood/clutter class gating; colour M-mode only. */
  tissue?: Uint8Array | null;
  /** True when `relTrans` was already shadow-gated against `DOPPLER_SHADOW_TRANSMISSION` before depth SNR/steering. */
  shadowGated?: boolean;
}

/** Lines traced for one probe pose, cursor and imaging settings, one per phase bin. */
export class MmodeLineCache {
  key = '';
  bins = 0;
  filled = 0;
  /** Moving average of the time to trace one line (ms); −1 until measured. */
  traceMs = -1;
  private lines: (MmodeLine | undefined)[] = [];
  private versions = new Int32Array(0);

  reset(key: string, bins: number): void {
    this.key = key;
    this.bins = bins;
    this.filled = 0;
    this.lines = new Array<MmodeLine | undefined>(bins);
    this.versions = new Int32Array(bins).fill(-1);
  }

  get(bin: number): MmodeLine | undefined {
    return this.lines[((bin % this.bins) + this.bins) % this.bins];
  }

  version(bin: number): number {
    return this.versions[((bin % this.bins) + this.bins) % this.bins] ?? -1;
  }

  set(bin: number, line: MmodeLine, version = 0): void {
    const b = ((bin % this.bins) + this.bins) % this.bins;
    if (!this.lines[b]) this.filled++;
    this.lines[b] = line;
    this.versions[b] = version;
  }

  measure(ms: number): void {
    this.traceMs = this.traceMs < 0 ? ms : this.traceMs + 0.25 * (ms - this.traceMs);
  }

  /** Steps d ≥ 0 from `bin` in direction `dir` to the first traced bin (optionally matching `version`), within `reach` steps; −1 if none. */
  distance(bin: number, dir: 1 | -1, reach: number, version?: number): number {
    for (let d = 0; d <= reach; d++) {
      const idx = bin + dir * d;
      if (this.get(idx) && (version === undefined || this.version(idx) === version)) return d;
    }
    return -1;
  }
}

export interface ColumnSource {
  lo: MmodeLine;
  hi: MmodeLine;
  /** Weight of `hi`. */
  t: number;
  /** Phase bins between the two lines (1 when they are neighbours, and the column is formed at full time resolution). */
  span: number;
}

/**
 * The traced lines a column at `phase` is formed from: the nearest bin at or before its instant and the nearest after it,
 * weighted by phase — the pulses of a column fall between them. When `targetVersion` is provided, prefers interpolating
 * between nearby bins of that same beat version (within a short reach) so partial incremental refreshes never produce
 * sawtooth V−1 / V oscillation between adjacent columns; falls back to earlier cached versions when `targetVersion`
 * has no nearby coverage.
 */
export function columnSource(
  cache: MmodeLineCache,
  phase: number,
  reach: number,
  targetVersion?: number,
): ColumnSource | null {
  const B = cache.bins;
  const pos = (((phase % 1) + 1) % 1) * B;
  const b0 = Math.floor(pos);
  const frac = pos - b0;
  if (targetVersion !== undefined) {
    const vReach = Math.min(reach, 16);
    const vLo = cache.distance(b0, -1, vReach, targetVersion);
    const vHi = cache.distance(b0 + 1, 1, vReach, targetVersion);
    if (vLo >= 0 && vHi >= 0) {
      const span = vLo + 1 + vHi;
      if (span <= 16) {
        return {
          lo: cache.get(b0 - vLo)!,
          hi: cache.get(b0 + 1 + vHi)!,
          t: (vLo + frac) / span,
          span,
        };
      }
    }
    // Only commit to a one-sided targetVersion hold once targetVersion is already established
    // nearby (>= 2 traced bins); on a brand-new R-wave with a single traced bin, fall back cleanly
    // to a smooth older-version bracket (or unversioned dLo/dHi) instead of freezing at t = 0.
    const nearSingle = Math.min(vReach, 4);
    if (
      vLo >= 0 &&
      vLo <= nearSingle &&
      cache.distance(b0 - vLo - 1, -1, vReach, targetVersion) >= 0
    ) {
      const l = cache.get(b0 - vLo)!;
      return { lo: l, hi: l, t: 0, span: vLo + 1 };
    }
    if (
      vHi >= 0 &&
      vHi <= nearSingle &&
      cache.distance(b0 + 1 + vHi + 1, 1, vReach, targetVersion) >= 0
    ) {
      const l = cache.get(b0 + 1 + vHi)!;
      return { lo: l, hi: l, t: 0, span: vHi + 1 };
    }
    const vAt0 = cache.get(b0) ? cache.version(b0) : -1;
    const vAt1 = cache.get(b0 + 1) ? cache.version(b0 + 1) : -1;
    const fallbackVer =
      vAt0 >= 0 && vAt0 !== targetVersion
        ? vAt0
        : vAt1 >= 0 && vAt1 !== targetVersion
          ? vAt1
          : -1;
    if (fallbackVer >= 0) {
      const aLo = cache.distance(b0, -1, vReach, fallbackVer);
      const aHi = cache.distance(b0 + 1, 1, vReach, fallbackVer);
      if (aLo >= 0 && aHi >= 0) {
        const span = aLo + 1 + aHi;
        if (span <= 16) {
          return {
            lo: cache.get(b0 - aLo)!,
            hi: cache.get(b0 + 1 + aHi)!,
            t: (aLo + frac) / span,
            span,
          };
        }
      }
    }
  }
  const dLo = cache.distance(b0, -1, reach);
  const dHi = cache.distance(b0 + 1, 1, reach);
  if (dLo >= 0 && dHi >= 0) {
    const span = dLo + 1 + dHi;
    return { lo: cache.get(b0 - dLo)!, hi: cache.get(b0 + 1 + dHi)!, t: (dLo + frac) / span, span };
  }
  if (dLo >= 0) {
    const l = cache.get(b0 - dLo)!;
    return { lo: l, hi: l, t: 0, span: 2 * reach + 1 };
  }
  if (dHi >= 0) {
    const l = cache.get(b0 + 1 + dHi)!;
    return { lo: l, hi: l, t: 0, span: 2 * reach + 1 };
  }
  return null;
}

/**
 * Bins to trace this step so that every due column has its two neighbouring bins: empty bins are
 * prioritized first, and when `version` is provided any cached bins from an earlier beat table
 * version (`cache.version(b) !== version`) are incrementally refreshed within the remaining budget
 * without clearing the cache. Stale refreshes include the span endpoints when `limit >= 2` so
 * `columnSource(..., version)` brackets the entire tick smoothly in the new version without sawtooth.
 */
export function binsToTrace(
  cache: MmodeLineCache,
  phases: ArrayLike<number>,
  maxTraces: number,
  version?: number,
  phaseVersions?: ArrayLike<number>,
): number[] {
  const B = cache.bins;
  const missing: number[] = [];
  const stale: number[] = [];
  const seen = new Set<number>();
  for (let i = 0; i < phases.length; i++) {
    const b0 = Math.floor((((phases[i]! % 1) + 1) % 1) * B);
    const refreshStale =
      version !== undefined && (phaseVersions === undefined || phaseVersions[i] === version);
    for (const b of [b0, (b0 + 1) % B]) {
      if (seen.has(b)) continue;
      seen.add(b);
      if (!cache.get(b)) missing.push(b);
      else if (refreshStale && cache.version(b) !== version) stale.push(b);
    }
  }
  const pick = (list: number[], limit: number, anchorEnds: boolean): number[] => {
    if (list.length <= limit) return list;
    if (limit <= 0) return [];
    if (limit === 1) return [list[anchorEnds ? list.length - 1 : Math.floor(list.length / 2)]!];
    const out: number[] = [];
    for (let i = 0; i < limit; i++) {
      const idx = anchorEnds
        ? Math.round((i * (list.length - 1)) / (limit - 1))
        : Math.floor(((i + 0.5) * list.length) / limit);
      out.push(list[idx]!);
    }
    return out;
  };
  if (missing.length >= maxTraces) return pick(missing, maxTraces, false);
  if (stale.length === 0) return missing;
  return [...missing, ...pick(stale, maxTraces - missing.length, true)];
}

/**
 * Row weights of a strip `rows` tall showing `samples` line samples: the samples a row covers, weighted by overlap, when
 * rows are coarser than samples; linear interpolation between the two nearest samples otherwise. No row repeats a sample.
 */
export interface RowMap {
  rows: number;
  samples: number;
  taps: number;
  first: Int32Array;
  weights: Float32Array;
}

export function buildRowMap(rows: number, samples: number): RowMap {
  const ratio = samples / rows;
  const taps = ratio >= 1 ? Math.ceil(ratio) + 1 : 2;
  const first = new Int32Array(rows);
  const weights = new Float32Array(rows * taps);
  for (let y = 0; y < rows; y++) {
    if (ratio >= 1) {
      const a = y * ratio,
        b = (y + 1) * ratio;
      const i0 = Math.floor(a);
      first[y] = i0;
      for (let k = 0; k < taps; k++) {
        const i = i0 + k;
        const w = Math.max(0, Math.min(b, i + 1) - Math.max(a, i));
        weights[y * taps + k] = i < samples ? w / ratio : 0;
      }
    } else {
      const c = (y + 0.5) * ratio - 0.5;
      const i0 = Math.max(0, Math.min(samples - 2, Math.floor(c)));
      const t = Math.max(0, Math.min(1, c - i0));
      first[y] = i0;
      weights[y * taps] = 1 - t;
      weights[y * taps + 1] = t;
    }
  }
  return { rows, samples, taps, first, weights };
}
