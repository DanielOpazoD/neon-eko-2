import { MAX_ASE_AVG_BEATS, NON_BEAT_AVERAGED_IDS } from '@/education/multiBeat';
import { sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import type { Measurement } from '@/simulator/measurements/types';
import { windowFromSkin } from '@/simulator/windows/skinWindow';

/**
 * Biplane chamber measurements keep one automatic entry per orthogonal apical view (`a4c` vs `a2c`)
 * so repeating `Simpson · A4C` updates A4C in place without erasing `Simpson · A2C`.
 */
const VIEW_SCOPED_AUTO_IDS = new Set([
  'lv-edv-simpson',
  'lv-esv-simpson',
  'la-volume',
]);

function acousticWindowOf(m: Measurement): string {
  if (m.trComparison?.window) return m.trComparison.window;
  const pose = m.acquisition?.probe;
  if (pose) return windowFromSkin(pose.u, pose.v);
  if (m.sourceViewId === 'a4c' || m.sourceViewId === 'rv-focused') return 'apical';
  if (m.sourceViewId === 'plax' || m.sourceViewId?.startsWith('psax')) return 'parasternal';
  if (m.sourceViewId?.startsWith('subcostal')) return 'subcostal';
  return m.sourceViewId ?? 'unknown';
}

function sameStripBeat(a: Measurement, b: Measurement): boolean {
  const bothFiniteBeats =
    typeof a.beatIndex === 'number' &&
    Number.isFinite(a.beatIndex) &&
    typeof b.beatIndex === 'number' &&
    Number.isFinite(b.beatIndex);
  // Several independently measurable beats can share a single frozen frame.
  if (bothFiniteBeats) return a.beatIndex === b.beatIndex;
  if (
    a.captureStrip?.acquisitionId !== undefined &&
    b.captureStrip?.acquisitionId !== undefined &&
    a.captureStrip.acquisitionId === b.captureStrip.acquisitionId &&
    a.frameId === b.frameId
  ) {
    return true;
  }
  return false;
}

function sameExactFrameEvidence(a: Measurement, b: Measurement): boolean {
  if (a.frameId !== b.frameId) return false;
  if (a.sourceViewId !== b.sourceViewId) return false;
  if (a.captureStrip?.acquisitionId !== b.captureStrip?.acquisitionId) return false;
  if (a.acquisition && b.acquisition && !sameAcquisitionStudy(a.acquisition, b.acquisition)) {
    return false;
  }
  return Math.abs(a.timeS - b.timeS) < 1e-3;
}

export interface MergeMeasurementResult {
  measurements: Measurement[];
  /** True when the incoming automatic measurement replaced an existing entry instead of appending. */
  replaced: boolean;
  /** True when the replaced entry came from the exact same frame/beat (so progress log need not spam). */
  exactFrameDuplicate: boolean;
  /** The incoming measurement, carrying over cached PNG evidence if it matched the exact same frame. */
  record: Measurement;
}

/**
 * Pure measurement-list merge rule for `addMeasurement`:
 * - Manual measurements (`!incoming.userAssisted`) are always appended untouched.
 * - Automatic protocol measurements (`incoming.userAssisted && incoming.measurementId`) never stack
 *   duplicates when the user clicks an auto-measurement button repeatedly:
 *   - View-scoped biplane IDs (`lv-edv-simpson`, `lv-esv-simpson`, `la-volume`) keep one auto entry
 *     per view (`a4c` vs `a2c`) per study.
 *   - In atrial fibrillation, beat-averaged Doppler/M-mode strip IDs keep up to `MAX_ASE_AVG_BEATS` (5)
 *     distinct beats for ASE averaging while replacing any re-capture of the same beat.
 *   - In sinus rhythm (or for 2D / non-beat-averaged IDs), repeating an auto-measurement replaces the
 *     prior auto entry of the same slot in the current study (preserving distinct TR windows in exam mode).
 */
export function mergeAutoMeasurement(
  existing: readonly Measurement[],
  incoming: Measurement,
  isAfib: boolean,
): MergeMeasurementResult {
  if (!incoming.userAssisted || incoming.userEdited || !incoming.measurementId) {
    return {
      measurements: [...existing, incoming],
      replaced: false,
      exactFrameDuplicate: false,
      record: incoming,
    };
  }

  const id = incoming.measurementId;
  const isBeatAveragedStrip =
    isAfib && Boolean(incoming.captureStrip) && !NON_BEAT_AVERAGED_IDS.has(id);

  const sameSlot = (m: Measurement): boolean => {
    if (!m.userAssisted || m.userEdited || m.measurementId !== id) return false;
    if (!sameAcquisitionStudy(m.acquisition, incoming.acquisition)) return false;

    if (VIEW_SCOPED_AUTO_IDS.has(id)) {
      return (m.sourceViewId ?? null) === (incoming.sourceViewId ?? null);
    }

    if (id === 'tr-vmax' && !incoming.trComparison && !m.trComparison) {
      return acousticWindowOf(m) === acousticWindowOf(incoming);
    }

    if (isBeatAveragedStrip) {
      return sameStripBeat(m, incoming);
    }

    return true;
  };

  let replaced = false;
  let exactFrameDuplicate = false;
  let reusedEvidence: Measurement['evidence'] | undefined;

  const kept: Measurement[] = [];
  for (const m of existing) {
    if (sameSlot(m)) {
      replaced = true;
      if (sameExactFrameEvidence(m, incoming)) {
        exactFrameDuplicate = true;
        if (!incoming.evidence && m.evidence) reusedEvidence = m.evidence;
      }
      continue;
    }
    kept.push(m);
  }

  // In AFib multi-beat averaging, cap stored auto beats for this measurementId to MAX_ASE_AVG_BEATS
  // so repeated clicks beyond 5 beats roll the 5-beat ASE window instead of growing unboundedly.
  if (isBeatAveragedStrip) {
    const matchingIndices: number[] = [];
    for (let i = 0; i < kept.length; i++) {
      const m = kept[i]!;
      if (
        m.userAssisted && !m.userEdited &&
        m.measurementId === id &&
        sameAcquisitionStudy(m.acquisition, incoming.acquisition)
      ) {
        matchingIndices.push(i);
      }
    }
    const overflow = matchingIndices.length + 1 - MAX_ASE_AVG_BEATS;
    if (overflow > 0) {
      const drop = new Set(matchingIndices.slice(0, overflow));
      const trimmed = kept.filter((_, idx) => !drop.has(idx));
      kept.length = 0;
      kept.push(...trimmed);
      replaced = true;
    }
  }

  const record = reusedEvidence ? { ...incoming, evidence: reusedEvidence } : incoming;
  kept.push(record);
  return {
    measurements: kept,
    replaced,
    exactFrameDuplicate,
    record,
  };
}
