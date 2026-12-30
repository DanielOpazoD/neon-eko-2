import { loadCaseById } from '@/cases';
import { sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { isTruncatedAutoVolume, type Measurement } from '@/simulator/measurements/types';
import { LEVEL_FACTOR } from './technique';

/**
 * Multi-beat ASE averaging (particularly essential in atrial fibrillation with variable R–R).
 * Excluded IDs use latest-valid resolution instead of multi-beat averaging:
 * - Biplane/chamber volume IDs (`lv-edv-simpson`, `lv-esv-simpson`, `la-volume`, `rv-edv`, `rv-esv`),
 *   where A4C and A2C captures represent orthogonal planes combined by `biplaneVolume()` or single-beat pairs.
 * - `lvot-peak-velocity` (peak dynamic obstruction gradient from the representative beat).
 * - `ivc-diameter` and `ivc-diameter-inspiration` (respiratory-phase measurements paired by `measuredRightAtrialPressure`).
 * - Hepatic waves and abdominal aortic EDV, where a respiratory change or a
 *   change of beam direction can swap polarity and cancel the measured signal.
 */
export const NON_BEAT_AVERAGED_IDS = new Set([
  'lv-edv-simpson',
  'lv-esv-simpson',
  'la-volume',
  'rv-eda',
  'rv-esa',
  'rv-edv',
  'rv-esv',
  'lvot-peak-velocity',
  'ivc-diameter',
  'ivc-diameter-inspiration',
  'hv-s', 'hv-d', 'hv-ar', 'ao-abd-edv',
]);

/** ASE/EACVI guideline cap: average the most recent 3–5 representative consecutive beats. */
export const MAX_ASE_AVG_BEATS = 5;
/** A free-breathing mitral E or PV D: one breath at the fastest case rate (4 s at 108 lpm, 7.2 beats). */
const MAX_RESPIRATORY_BEATS = 8;

export interface MeasurementAggregate {
  measurementId: string;
  label: string;
  units: string;
  kind: Measurement['kind'];
  value: number;
  beatCount: number;
  isAveraged: boolean;
  min: number;
  max: number;
  latest: Measurement;
  beats: Measurement[];
  /**
   * Free-breathing early diastolic inflow over ≥ 2 beats:
   * - Mitral E and pulmonary venous D fall in inspiration: `value` is end-expiratory `max`, variation `100·(max − min)/max`.
   * - Tricuspid E rises in inspiration: `value` is end-expiratory `min`, variation `100·(max − min)/min`.
   */
  respiratoryVariationPct?: number;
}

export function formatAggregateValue(
  kind: Measurement['kind'],
  units: string,
  value: number,
): string {
  const decimals =
    kind === 'time' || kind === 'volume' ? 0 : kind === 'vti' || units === 'cm/s' ? 1 : 2;
  return value.toFixed(decimals);
}

function historicalTrWindow(view: string | null): string {
  if (view === 'a4c' || view === 'rv-focused') return 'apical';
  if (view === 'plax' || view?.startsWith('psax')) return 'parasternal';
  if (view?.startsWith('subcostal')) return 'subcostal';
  return view ?? 'sin ventana';
}

/** True when the technique engine flagged at least one invalid finding on this capture. */
export function hasInvalidTechnique(m: Pick<Measurement, 'technique'>): boolean {
  return Boolean(m.technique?.findings.some((f) => f.level === 'invalid'));
}

/** Measurements are saved in acquisition order. A later study can reuse beat numbers. */
export function currentStudy(ms: readonly Measurement[]): Measurement[] {
  let study: Pick<NonNullable<Measurement['acquisition']>, 'caseId' | 'sessionEpoch' | 'anatomy'> | undefined;
  let firstKnown = ms.length;
  for (let i = ms.length - 1; i >= 0; i--) {
    const a = ms[i]!.acquisition;
    if (!a) continue;
    if (!sameAcquisitionStudy(study, a)) return ms.slice(firstKnown);
    firstKnown = i;
    study = {
      caseId: study?.caseId ?? a.caseId,
      sessionEpoch: study?.sessionEpoch ?? a.sessionEpoch,
      anatomy: study?.anatomy ?? a.anatomy,
    };
  }
  return ms.slice();
}

function groupWindows(ms: Measurement[], keyOf: (m: Measurement) => string) {
  const windows = new Map<string, Measurement[]>();
  for (const m of ms) {
    const key = keyOf(m);
    const group = windows.get(key) ?? [];
    group.push(m);
    windows.set(key, group);
  }
  return windows;
}

const AORTIC_CW_IDS = ['av-vmax', 'av-vti', 'av-mean-gradient'];

/** A saved non-CW attempt may lack technique feedback. A good view alone cannot validate it. */
function invalidAorticAttempt(m: Measurement): Measurement {
  if (hasInvalidTechnique(m)) return m;
  const findings = m.technique?.findings.filter(f => f.code !== 'modality') ?? [];
  return {
    ...m,
    technique: {
      score: (m.technique?.score ?? 1) * LEVEL_FACTOR.invalid,
      findings: [{ code: 'modality', level: 'invalid', message: 'Usa CW para medir el flujo transaórtico.' }, ...findings],
    },
  };
}

/** ASE/EACVI 2017: compare representative velocities across views, then use a
 * single envelope window for Vmax, VTI and mean gradient. A3C and A5C share
 * an apical skin position, so grouping by skin (as for TR) would dilute AS.
 * Without a peak caliper, use traced envelope peaks, then VTI for legacy records. */
function bestAorticWindow(study: Measurement[]): Measurement[] {
  const all = study.filter(m => m.measurementId && AORTIC_CW_IDS.includes(m.measurementId) &&
    Number.isFinite(m.value) && m.value > 0);
  const traces = all.filter(m => m.modality === 'cw');
  // Without a CW window, keep wrong-modality attempts visible for feedback and scoring.
  if (!traces.length) return all.map(invalidAorticAttempt);
  const valid = traces.filter(m => !hasInvalidTechnique(m));
  const pool = valid.length ? valid : traces;
  const windows = groupWindows(pool, m => m.sourceViewId ?? 'unknown');
  for (const id of AORTIC_CW_IDS) {
    let best: MeasurementAggregate | undefined;
    let winner: Measurement[] | undefined;
    for (const group of windows.values()) {
      // A caliper in another window cannot invalidate a peak traced in this one.
      const hasPeak = group.some(m => m.measurementId === 'av-vmax');
      const candidates = id === 'av-vmax' && !hasPeak
        ? group.flatMap(m => {
            const peak = m.derived?.vmaxMps;
            return m.measurementId === 'av-vti' && peak !== undefined && Number.isFinite(peak) && peak > 0
              ? [{ ...m, value: peak }] : [];
          })
        : group.filter(m => m.measurementId === id);
      if (!candidates.length) continue;
      const agg = aggregateGroup(candidates, id);
      if (!best || agg.value > best.value || (agg.value === best.value && agg.beatCount > best.beatCount)) {
        best = agg;
        winner = group;
      }
    }
    if (winner) return winner;
  }
  return [];
}

/** Average the measured integrals of 4v² from the same winning VTI beats.
 * Neither a higher gradient in another window nor a legacy VTI supplies a missing envelope. */
export function aggregateAorticMeanGradient(ms: Measurement[]): MeasurementAggregate | null {
  const traces = aggregateValidProtocolMeasurement(ms, 'av-vti')?.beats ?? [];
  const gradients = traces
    .filter(m => Number.isFinite(m.derived?.meanGradientMmHg) && m.derived!.meanGradientMmHg! >= 0)
    .map(m => ({...m, measurementId: 'av-mean-gradient', value: m.derived!.meanGradientMmHg!, units: 'mmHg'}));
  return gradients.length
    ? aggregateGroup(gradients, 'av-mean-gradient')
    : aggregateValidProtocolMeasurement(ms, 'av-mean-gradient');
}

/**
 * Resolve the representative value for a protocol measurement ID.
 * - Keeps the latest capture per beat, respecting manual Doppler corrections.
 * - Prefers technically valid captures whenever at least one exists.
 * - Averages up to the last 5 distinct beats (`isAveraged = beatCount >= 2`); a free-breathing mitral E or PV D keeps
 *   up to 8 (one breath) and reads its end-expiratory maximum.
 * - Falls back to latest-wins when `beatIndex` is absent or for biplane volume IDs.
 */
export function aggregateProtocolMeasurement(
  ms: Measurement[],
  id: string,
): MeasurementAggregate | null {
  const study = currentStudy(ms);
  const selected = AORTIC_CW_IDS.includes(id) ? bestAorticWindow(study) : study;
  const all = selected.filter((m) => m.measurementId === id && !isTruncatedAutoVolume(m));
  if (all.length === 0) return null;
  if (id === 'tr-vmax') {
    const latestStudy = all[all.length - 1]!.acquisition;
    const inStudy = all.filter((m) => sameAcquisitionStudy(m.acquisition, latestStudy));
    const valid = inStudy.filter((m) => !hasInvalidTechnique(m));
    const pool = valid.length > 0 ? valid : inStudy;
    const windows = groupWindows(pool, m => {
      const pose = m.acquisition?.probe;
      return m.trComparison?.window ?? (pose ? windowFromSkin(pose.u, pose.v) : historicalTrWindow(m.sourceViewId));
    });
    let best: MeasurementAggregate | null = null;
    for (const group of windows.values()) {
      const value = aggregateGroup(group, id);
      const seriesIndex = group.findLastIndex((m) => Boolean(m.trComparison?.beats.length));
      if (seriesIndex >= 0) {
        const series = group[seriesIndex]!;
        const samples = new Map<number | 'single', { speed: number; source: Measurement }>();
        for (const beat of series.trComparison!.beats) {
          samples.set(beat.beatIndex, { speed: beat.speedMps, source: series });
        }
        for (const m of group.slice(seriesIndex + 1)) {
          const key = m.beatIndex ?? 'single';
          samples.delete(key);
          samples.set(key, { speed: m.value, source: m });
        }
        const recent = Array.from(samples.values()).slice(-MAX_ASE_AVG_BEATS);
        const speeds = recent.map((sample) => sample.speed);
        value.value = speeds.reduce((a, b) => a + b, 0) / speeds.length;
        value.beatCount = speeds.length;
        value.isAveraged = speeds.length > 1;
        value.min = Math.min(...speeds);
        value.max = Math.max(...speeds);
        value.latest = recent[recent.length - 1]!.source;
        value.beats = Array.from(new Set(recent.map((sample) => sample.source)));
      }
      if (!best || value.value > best.value) best = value;
    }
    return best;
  }
  return aggregateGroup(all, id);
}

/** A direct caliper outranks a peak moved via its contour. Auto may replace neither. */
function dopplerPriority(m: Measurement): number {
  if (m.kind !== 'vti' && m.measurementId !== 'av-vmax' && m.measurementId !== 'mr-vmax') return 0;
  if (!m.userAssisted) return 2;
  if (!m.userEdited) return 0;
  return m.kind === 'vti' || m.autoVtiId ? 1 : 2;
}

/** Resolve duplicates before averaging, without moving a corrected beat forward on an Auto retry. */
export function distinctBeats(pool: Measurement[], separateViews = false): Measurement[] {
  const byBeat = new Map<number | string, Measurement>();
  for (const m of pool) {
    const beat = typeof m.beatIndex === 'number' && Number.isFinite(m.beatIndex) ? m.beatIndex : 'single';
    const key = separateViews ? `${m.sourceViewId}:${beat}` : beat;
    const previous = byBeat.get(key);
    if (previous && beat !== 'single' && dopplerPriority(previous) > dopplerPriority(m)) continue;
    byBeat.delete(key);
    byBeat.set(key, m);
  }
  return Array.from(byBeat.values());
}

function aggregateGroup(all: Measurement[], id: string): MeasurementAggregate {
  const valid = all.filter((m) => !hasInvalidTechnique(m));
  const candidates = valid.length > 0 ? valid : all;
  if (NON_BEAT_AVERAGED_IDS.has(id)) {
    const last = candidates[candidates.length - 1]!;
    return {
      measurementId: id,
      label: last.label,
      units: last.units,
      kind: last.kind,
      value: last.value,
      beatCount: 1,
      isAveraged: false,
      min: last.value,
      max: last.value,
      latest: last,
      beats: [last],
    };
  }
  // Keep isolated attempts in the worksheet. An earlier short chord must not dilute a later measured sweep.
  const pool = id === 'lvot-diameter' && candidates.some(m => m.lvotDiameterPlane === 'compared')
    ? candidates.filter(m => !m.lvotDiameterPlane || m.lvotDiameterPlane === 'compared')
    : candidates;
  // In free breathing mitral E is read at end-expiration (ASE), where it peaks: the mean of the cycle read the tamponade's
  // expiratory and inspiratory beats [0.75, 0.49] as 0.62 m/s (−17 % against 0.75, 93 pts) and its 35 % fall nowhere.
  // The model modulates E and, with it, the pulmonary venous D (its conduit, in phase with E), so the expiratory E keeps
  // E/A and E/e′ right too, and the expiratory D the S/D ratio (a mean D read the tamponade's 17 % low). Not in atrial
  // fibrillation, where E varies with each RR and ASE averages the beats: the largest of five read high against the AF
  // ensemble mean. A free-breathing run keeps up to one breath (8 beats at the tamponade's 108 lpm): five consecutive
  // beats read its fall at 22-35 %. A run with a held beat among the last eight keeps the usual five.
  const ordered = distinctBeats(pool);
  const caseId = ordered[ordered.length - 1]!.acquisition?.caseId;
  const freeBreathing = (bs: Measurement[]) =>
    (id === 'mitral-e' || id === 'pv-d' || id === 'tricuspid-e') &&
    bs.length >= 2 &&
    bs.every((b) => b.acquisition?.patient?.respiration === 'free-breathing') &&
    !(caseId && loadCaseById(caseId).rhythm.type === 'atrial-fibrillation');
  const wide = ordered.slice(-MAX_RESPIRATORY_BEATS);
  const beats = freeBreathing(wide) ? wide : ordered.slice(-MAX_ASE_AVG_BEATS);
  const respiratory = freeBreathing(beats);
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (const b of beats) {
    sum += b.value;
    if (b.value < min) min = b.value;
    if (b.value > max) max = b.value;
  }
  const newest = beats[beats.length - 1]!;
  const risesInInspiration = id === 'tricuspid-e';
  const respiratoryValue = risesInInspiration ? min : max;
  const respiratoryVariationPct = risesInInspiration
    ? min > 0
      ? (100 * (max - min)) / min
      : 0
    : max > 0
      ? (100 * (max - min)) / max
      : 0;
  return {
    measurementId: id,
    label: newest.label,
    units: newest.units,
    kind: newest.kind,
    value: respiratory ? respiratoryValue : sum / beats.length,
    beatCount: beats.length,
    isAveraged: beats.length >= 2,
    min,
    max,
    latest: newest,
    beats,
    ...(respiratory ? { respiratoryVariationPct } : {}),
  };
}

/**
 * Resolve the representative value for a protocol measurement ID using only technically valid captures.
 * Returns null when all captures in the current study were marked invalid.
 */
export function aggregateValidProtocolMeasurement(
  ms: Measurement[],
  id: string,
): MeasurementAggregate | null {
  // Aortic calculations require CW even on saved captures without technique feedback.
  const requireCw = AORTIC_CW_IDS.includes(id);
  const valid = currentStudy(ms).filter(m => !hasInvalidTechnique(m) && (!requireCw || m.modality === 'cw'));
  return aggregateProtocolMeasurement(valid, id);
}

/** A PW trace can be measured outside the LVOT. Keep that attempt in the worksheet and scoring,
 * but exclude it from forward-flow calculations when the recorded placement check rules it out. */
export function lvotVtiForFlow(measurements: Measurement[]): MeasurementAggregate | null {
  const eligible = currentStudy(measurements).filter(
    (m) => m.measurementId === 'lvot-vti' &&
      !m.technique?.findings.some((f) => f.code === 'placement' && f.level === 'invalid'),
  );
  return aggregateProtocolMeasurement(eligible, 'lvot-vti');
}

/** All protocol measurements that currently span >= 2 distinct valid cardiac beats. */
export function multiBeatAverages(ms: Measurement[]): MeasurementAggregate[] {
  const seen = new Set<string>();
  const out: MeasurementAggregate[] = [];
  for (const m of ms) {
    if (!m.measurementId || seen.has(m.measurementId)) continue;
    seen.add(m.measurementId);
    const agg = aggregateValidProtocolMeasurement(ms, m.measurementId);
    if (agg?.isAveraged) out.push(agg);
  }
  return out;
}
