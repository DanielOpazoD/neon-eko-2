import { aha17Info, type SegmentViewId, type WallMotionId } from '@/clinical/segmentation/catalog';
import {
  computeWmsi, consolidateWallMotion, WALL_MOTION_SCORE_LABELS,
  type SegmentObservation, type WallMotionScore,
} from '@/clinical/segmentation/wallMotion';
import type { WallMotionBeat } from '@/simulator/measurements/wallMotionBeat';

export interface WallMotionReading {
  viewId: SegmentViewId;
  segmentId: WallMotionId;
  score: WallMotionScore | null;
  beat: WallMotionBeat;
}

export const MOTION_VIEWS: readonly SegmentViewId[] =
  ['a4c', 'a2c', 'a3c', 'plax', 'psax-mv', 'psax-pm', 'psax-apex'];

export function segmentLabel(id: WallMotionId): string {
  return `${id} · ${aha17Info(id)!.nameEs}`;
}

export function motionLabel(score: WallMotionScore | null): string {
  return score === null ? 'No evaluable' : `${score} · ${WALL_MOTION_SCORE_LABELS[score].es}`;
}

export function beatLabel(beat: WallMotionBeat): string {
  return `Latido ${beat.beatIndex} · TD #${beat.ed.frameId} · TS #${beat.es.frameId}`;
}

export function wallMotionStudy(readings: readonly WallMotionReading[]) {
  const observations = readings.map(({ segmentId, viewId, score, beat }): SegmentObservation => ({
    model: 'LV_16', source: 'learner', segmentId, viewId, phase: beat.es.phase,
    // These are the reader's declarations. A missing grade confirms neither coverage nor visibility.
    inPlane: score !== null, insonified: score !== null, assessable: score !== null,
    reason: score === null ? 'learner-not-assessable' : null, wallMotionScore: score,
    referenceIds: ['ase-eacvi-chamber-2015'],
  }));
  const assessments = consolidateWallMotion(observations);
  const index = computeWmsi(assessments);
  const rows = assessments.flatMap(a => {
    const entries = readings.filter(r => r.segmentId === a.segmentId);
    if (!entries.length) return [];
    return [{
      id: a.segmentId, name: segmentLabel(a.segmentId), score: a.score, discrepant: a.discrepant, entries,
      result: a.discrepant ? 'Discordante' : motionLabel(a.score),
    }];
  });
  const value = index.value === null ? 'sin calcular' : index.value.toFixed(2).replace('.', ',');
  const heading = `WMSI${index.assessed > 0 && index.assessed < 16 ? ' parcial' : ''} ${value} · ${index.assessed}/16 segmentos puntuados`;
  return { index, heading, rows };
}
