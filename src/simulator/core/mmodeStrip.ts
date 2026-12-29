/** Live M-mode samples display cell centres on the physiological clock. */
import { aorticCuspTip } from '@/simulator/anatomy/aorticValve';
import { ROOT_EXCURSION } from '@/simulator/anatomy/heartFrame';
import type { HeartPose } from '@/simulator/anatomy/heartPose';
import { mitralFreeEdge } from '@/simulator/anatomy/mitralValve';
import type { PatientState } from '@/simulator/anatomy/thoraxModel';
import { skirtTip } from '@/simulator/anatomy/valveSkirt';
import { axialFwhmMm } from '@/simulator/renderer/acoustic/psf';
import type { Scene, ScenePhysics } from '@/simulator/renderer/types';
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
 * Target CPU share of a live strip tick. A finite budget permits short, motion-limited
 * brackets. Rapid motion always retraces even when that exceeds the target.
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
  /** Structure IDs of the same pulse, before compression and display gain. */
  structure?: Uint8Array;
  /** Linear pre-console envelope on the line samples. */
  amp: Float32Array;
  /** The pencil intersected a left leaflet, its hinge or the aortic root. */
  leftValve?: boolean;
  /** Only a pencil through the root needs the fast cusp sampling clock. */
  aortic?: boolean;
  /** First sample of the reverberant coda behind the pleural surface. */
  codaStart?: number;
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

/** A physical acquisition instant from the clock and the corresponding unquantized scene. */
export interface MmodeInstant {
  timeS: number;
  /** Longitudinal apical pencil resolving annular motion. */
  apical?: boolean;
  /** Shortest period of any fast motion active at this acquisition time. */
  vibrationPeriodS?: number;
  cuspPeriodS?: number;
  flutterCycles?: number;
  phase: number;
  rrS?: number;
  respiration: PatientState['respiration'];
  beatIndex: number;
  tablesVersion: number;
  scene: Scene;
}

/** At 2.5 MHz THI half a pulse spans 0.38 mm. Keep the tighter limit at higher frequencies. */
export function mmodeMotionLimitCm(physics: ScenePhysics): number {
  return Math.min(0.038, axialFwhmMm(physics.frequencyMHz, physics.harmonics) / 20);
}

/**
 * Motion estimate between two actual poses, in cm. The 3D distance bounds every axial
 * projection, including oblique AMM. Sample the mobile portions of both leaflets and
 * the aortic free edge so flutter, SAM and cusp closure participate even at low dV/dt.
 */
export function mmodeMotionCm(
  a: HeartPose,
  b: HeartPose,
  ivcRadiusCm: number,
  thoraxShiftCm = 0,
): number {
  const va = a.valves, vb = b.valves;
  const ta = va.tv, tb = vb.tv;
  const ca = aorticCuspTip(va.aortic, va.root, 0);
  const cb = aorticCuspTip(vb.aortic, vb.root, 0);
  const dz = Math.abs(b.zAnn - a.zAnn);
  let d = Math.max(
    Math.hypot(tb.cx - tb.R - (ta.cx - ta.R), tb.cy - ta.cy, b.tvZ - a.tvZ),
    dz * ROOT_EXCURSION + Math.hypot(cb.r - ca.r, cb.t - ca.t) + Math.abs(vb.aortic.bowCm - va.aortic.bowCm),
    dz + Math.abs(b.rMax - a.rMax) + Math.abs(b.septalShiftCm - a.septalShiftCm),
    ivcRadiusCm * Math.abs(b.ivcWallCollapse - a.ivcWallCollapse),
    2.0 * Math.abs(b.rvCollapse - a.rvCollapse),
    thoraxShiftCm,
  );
  const pa: number[] = [], pb: number[] = [];
  for (const leaf of [0, 1] as const) {
    for (const q of [-0.5, 0, 0.5]) {
      mitralFreeEdge(va.mitral, leaf, q, pa);
      mitralFreeEdge(vb.mitral, leaf, q, pb);
      d = Math.max(d, Math.hypot(pb[0]! - pa[0]!, pb[1]! - pa[1]!, pb[2]! - pa[2]!));
    }
  }
  for (let i = 0; i < ta.zones.length; i++) {
    skirtTip(ta, ta.zones[i]!, 0, pa);
    skirtTip(tb, tb.zones[i]!, 0, pb);
    d = Math.max(d, Math.hypot(pb[0]! - pa[0]!, pb[1]! - pa[1]!, pb[2]! - pa[2]!));
  }
  return d + Math.abs(b.swingX - a.swingX);
}

/** Never span more than 12 ms even in diastasis, or cross a clock discontinuity. */
export const MMODE_MAX_BRACKET_S = 0.012;

function thoraxShift(a: MmodeInstant, b: MmodeInstant): number {
  return (
    Math.abs(a.scene.thorax.lungShiftCm - b.scene.thorax.lungShiftCm) +
    Math.abs(a.scene.thorax.diaphragmRiseCm - b.scene.thorax.diaphragmRiseCm)
  );
}

function sameInterval(a: MmodeInstant, b: MmodeInstant, maxBracketS = MMODE_MAX_BRACKET_S): boolean {
  const dt = b.timeS - a.timeS;
  // A flutter reversal can have identical endpoints. Keep at least four
  // independent acoustic pulses per oscillation, even after a slow tick.
  const period = Math.min(a.vibrationPeriodS ?? Infinity, b.vibrationPeriodS ?? Infinity);
  if (dt > 0.25 * period) return false;
  if (!(dt > 0 && dt <= maxBracketS)) return false;
  if (
    a.beatIndex !== b.beatIndex ||
    a.tablesVersion !== b.tablesVersion ||
    a.respiration !== b.respiration ||
    a.rrS === undefined ||
    a.rrS !== b.rrS ||
    Math.abs(dt - a.rrS * (b.phase - a.phase)) > 1e-8
  ) {
    return false;
  }
  const sa = a.scene;
  const sb = b.scene;
  if (
    (sa.referenceHeart ?? sa.heart) !== (sb.referenceHeart ?? sb.heart) ||
    sa.imageFormation !== sb.imageFormation ||
    sa.physics.timeS !== a.timeS ||
    sb.physics.timeS !== b.timeS
  ) {
    return false;
  }
  if (a.respiration !== 'free-breathing') {
    if (
      sa.thorax.lungShiftCm !== sb.thorax.lungShiftCm ||
      sa.thorax.diaphragmRiseCm !== sb.thorax.diaphragmRiseCm
    ) {
      return false;
    }
  }
  return true;
}

interface StationaryPulse {
  phase: number;
  pose: HeartPose;
  line: MmodeLine;
}

/**
 * Coherent pulse cache for live M-mode. Never blends across beats, RR shifts, table versions,
 * respiratory mode changes, or clock discontinuities. On beat 2+ of strictly stationary
 * held-breath sinus rhythm (identical key, RR, tablesVersion, respiration, heart, thorax),
 * reuses previously traced lines whose stored phase bracket satisfies both the 12 ms and
 * half-pulse motion limits — keeping steady-state live M-mode < 2 ms/tick while preserving
 * exact Wave 27A–27D coherence and sub-pulse adaptive retracing.
 */
export class MmodePulseCache {
  key = '';
  /** Nominal column count and traces accumulated (saturating) for cold-start telemetry. */
  bins = 0;
  filled = 0;
  private last?: { instant: MmodeInstant; line: MmodeLine };
  private beatEntries: StationaryPulse[] = [];
  // Two sinus beats at the same phase can carry different numbers of
  // flutter cycles. Never interpolate their diastolic acoustic returns.
  private readonly flutterEntries = new Map<number, StationaryPulse[]>();
  private beatRefBeat = -1;
  private beatWrapped = false;
  private beatRrS = 0;
  private beatTablesVersion = -1;
  private beatRespiration: PatientState['respiration'] | '' = '';
  private beatRadiusCm = 1;
  private beatLimitCm = 0.038;

  reset(key: string, bins: number): void {
    this.key = key;
    this.bins = bins;
    this.filled = 0;
    this.last = undefined;
    this.clearStationary();
  }

  private clearStationary(): void {
    this.beatEntries = [];
    this.flutterEntries.clear();
    this.beatRefBeat = -1;
    this.beatWrapped = false;
    this.beatRrS = 0;
    this.beatTablesVersion = -1;
    this.beatRespiration = '';
  }

  private stationaryMatches(instant: MmodeInstant): boolean {
    return (
      instant.respiration !== 'free-breathing' &&
      instant.rrS !== undefined &&
      instant.rrS > 0 &&
      instant.tablesVersion === this.beatTablesVersion &&
      instant.respiration === this.beatRespiration &&
      this.beatRrS > 0 &&
      Math.abs(instant.rrS - this.beatRrS) <= 0.15 * this.beatRrS
    );
  }

  private recordStationary(instant: MmodeInstant, line: MmodeLine): void {
    if (instant.respiration === 'free-breathing' || !instant.rrS || instant.rrS <= 0) {
      this.clearStationary();
      return;
    }
    if (!this.stationaryMatches(instant)) {
      this.clearStationary();
      this.beatRefBeat = instant.beatIndex;
      this.beatRrS = instant.rrS;
      this.beatTablesVersion = instant.tablesVersion;
      this.beatRespiration = instant.respiration;
      this.beatRadiusCm = instant.scene.heart.anatomy.ivc.diameterCm / 2;
      this.beatLimitCm = mmodeMotionLimitCm(instant.scene.physics);
    } else if (instant.beatIndex > this.beatRefBeat && this.beatEntries.length >= 16) {
      this.beatWrapped = true;
    }
    let entries = this.beatEntries;
    const cycles = instant.flutterCycles;
    if (cycles) {
      if (!this.flutterEntries.has(cycles)) {
        if (this.flutterEntries.size >= 3) this.flutterEntries.delete(this.flutterEntries.keys().next().value!);
        this.flutterEntries.set(cycles, []);
      }
      entries = this.flutterEntries.get(cycles)!;
    }
    if (entries.length >= 384) return;
    const phase = ((instant.phase % 1) + 1) % 1;
    let lo = 0, hi = entries.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (entries[mid]!.phase < phase) lo = mid + 1;
      else hi = mid;
    }
    if (lo < entries.length && Math.abs(entries[lo]!.phase - phase) < 1e-4) {
      entries[lo] = { phase, pose: instant.scene.heartPose, line };
    } else {
      entries.splice(lo, 0, { phase, pose: instant.scene.heartPose, line });
    }
  }

  private lookupStationary(instant: MmodeInstant, relaxed = false): ColumnSource | null {
    if (!this.beatWrapped || !this.stationaryMatches(instant)) {
      return null;
    }
    const entries = instant.flutterCycles ? this.flutterEntries.get(instant.flutterCycles) : this.beatEntries;
    if (!entries) return null;
    const n = entries.length;
    if (n < 16) return null;
    const phase = ((instant.phase % 1) + 1) % 1;
    let lo = 0, hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (entries[mid]!.phase <= phase) lo = mid + 1;
      else hi = mid;
    }
    const idxLo = lo === 0 ? n - 1 : lo - 1;
    const idxHi = lo === n ? 0 : lo;
    const a = entries[idxLo]!;
    const b = entries[idxHi]!;
    let dPhase = b.phase - a.phase;
    let relPhase = phase - a.phase;
    if (dPhase <= 0) dPhase += 1;
    if (relPhase < 0) relPhase += 1;
    const rrS = instant.rrS!;
    if (relPhase <= 1e-4) return { lo: a.line, hi: a.line, t: 0, span: 1 };
    if (dPhase - relPhase <= 1e-4) return { lo: b.line, hi: b.line, t: 0, span: 1 };
    if (instant.vibrationPeriodS && dPhase * rrS > 0.25 * instant.vibrationPeriodS) return null;
    if ((a.line.aortic || b.line.aortic) && instant.cuspPeriodS && dPhase * rrS > 0.25 * instant.cuspPeriodS) return null;
    // Even on an exhausted tick two annular positions separated by more
    // than one axial pulse would form two peaks after envelope blending.
    const pulse = 2 * this.beatLimitCm;
    if (instant.apical && Math.abs(b.pose.tvZ - a.pose.tvZ) > pulse) return null;
    const t = dPhase > 1e-9 ? Math.max(0, Math.min(1, relPhase / dPhase)) : 0;
    if (dPhase * rrS > (relaxed ? 0.03 : MMODE_MAX_BRACKET_S)) return null;
    const leftValve = a.line.leftValve || b.line.leftValve;
    if (!relaxed || leftValve) {
      const dist = mmodeMotionCm(a.pose, b.pose, this.beatRadiusCm);
      if (leftValve && dist > pulse) return null;
      if (!relaxed && Math.min(t, 1 - t) * dist > this.beatLimitCm) return null;
    }
    return { lo: a.line, hi: b.line, t, span: 1 };
  }

  acquire<T extends MmodeInstant>(
    due: readonly T[],
    dense: boolean,
    trace: (instant: T) => MmodeLine,
    write: (instant: T, source: ColumnSource) => void,
    traceBudgetMs = Infinity,
  ): void {
    const finiteBudget = Number.isFinite(traceBudgetMs);
    const tStart = finiteBudget ? performance.now() : 0;
    for (let i = 0; i < due.length;) {
      const first = due[i]!;
      const overBudget = finiteBudget && performance.now() - tStart >= traceBudgetMs;
      // On beat 2+ of stationary held-breath sinus rhythm, reuse coherent stored pulses without
      // evaluating computeHeartPose or re-tracing the acoustic beam.
      if (!dense && finiteBudget) {
        const cached = this.lookupStationary(first, overBudget);
        if (cached) {
          write(first, cached);
          this.last = undefined;
          this.filled = Math.min(this.filled + 1, this.bins);
          i++;
          continue;
        }
      }
      const left = this.last;
      let j = i;
      if (left && !dense && this.filled >= 4 && i + 1 < due.length) {
        const start = left.instant;
        // Time alone does not bound displacement during opening, recoil
        // or SAM. Even over budget, keep consecutive valve echoes within
        // one pulse so their envelopes overlap instead of leaving dots.
        const limit = (overBudget ? 2 : 1) * mmodeMotionLimitCm(start.scene.physics);
        const radius = start.scene.heart.anatomy.ivc.diameterCm / 2;
        let path = 0, prev = start;
        for (let k = i; k < due.length; k++) {
          const next = due[k]!;
          if (left.line.aortic && next.timeS - start.timeS >
              0.25 * Math.min(start.cuspPeriodS ?? Infinity, next.cuspPeriodS ?? Infinity)) break;
          if (next.timeS <= prev.timeS || !sameInterval(start, next, overBudget ? 0.024 : MMODE_MAX_BRACKET_S)) break;
          if (!overBudget || left.line.leftValve) {
            // A flutter reversal can have equal endpoints despite a large excursion.
            path += mmodeMotionCm(prev.scene.heartPose, next.scene.heartPose, radius, thoraxShift(prev, next));
            if (!(path <= limit)) break;
          } else if (start.apical && Math.abs(next.scene.heartPose.tvZ - start.scene.heartPose.tvZ) > limit) break;
          j = k;
          prev = next;
        }
      }
      const instant = due[j]!;
      const line = trace(instant);
      if (!dense && finiteBudget) this.recordStationary(instant, line);
      if (left) {
        const span = j - i + 1;
        for (; i < j; i++) {
          const mid = due[i]!;
          const t = (mid.timeS - left.instant.timeS) / (instant.timeS - left.instant.timeS);
          write(mid, { lo: left.line, hi: line, t, span });
        }
      }
      write(instant, { lo: line, hi: line, t: 0, span: 1 });
      this.last = { instant, line };
      this.filled = Math.min(this.filled + 1, this.bins);
      i = j + 1;
    }
  }
}

/** Closed-beat phase cache for calibration. Do not use for live acquisition. */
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
  /** Column spacing of the two pulses (or bins on a closed beat), 1 for direct acquisition. */
  span: number;
}

/**
 * Interpolation for an explicitly closed calibration beat. A partial refresh may
 * use a complete bracket of the preceding realization, but never two different
 * versions. Live pulses require the physical clock and use MmodePulseCache.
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
    if (vLo < 0 && vHi < 0) return null;
    // Only hold a version established by two nearby knots. A single new
    // calibration knot can still use a complete previous-version bracket.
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
    return null;
  }
  const dLo = cache.distance(b0, -1, reach);
  const dHi = cache.distance(b0 + 1, 1, reach);
  if (dLo >= 0 && dHi >= 0) {
    const span = dLo + 1 + dHi;
    if (span > 16 || cache.version(b0 - dLo) !== cache.version(b0 + 1 + dHi)) return null;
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
