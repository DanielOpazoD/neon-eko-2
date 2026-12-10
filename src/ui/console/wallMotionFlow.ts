import { LV_AHA17, type LvSegmentInfo, type SegmentViewId, type WallMotionId } from '@/clinical/segmentation/catalog';
import type { WallMotionReading } from '@/education/wallMotionStudy';

export type WallMotionSegmentInfo = Omit<LvSegmentInfo, 'id'> & { id: WallMotionId };

/** Eligible AHA-16 LV wall-motion segments visible in a given canonical view. */
export function segmentsInView(view: SegmentViewId): WallMotionSegmentInfo[] {
  return LV_AHA17.filter(
    (s): s is WallMotionSegmentInfo =>
      s.wallMotionEligible && s.canonicalViews.includes(view),
  );
}

/**
 * Picks the next unscored segment in `view` following `currentId` (wrapping around).
 * Returns `''` when all segments in `view` already have a reading (or view has no segments).
 */
export function nextUnscoredSegment(
  view: SegmentViewId,
  readings: readonly Pick<WallMotionReading, 'viewId' | 'segmentId'>[],
  currentId: WallMotionId | '' = '',
): WallMotionId | '' {
  const segs = segmentsInView(view);
  if (segs.length === 0) return '';
  const scored = new Set(readings.filter((r) => r.viewId === view).map((r) => r.segmentId));
  const startIdx = currentId ? segs.findIndex((s) => s.id === currentId) : -1;
  for (let offset = 1; offset <= segs.length; offset++) {
    const candidate = segs[(startIdx + offset) % segs.length]!;
    if (!scored.has(candidate.id as WallMotionId)) {
      return candidate.id as WallMotionId;
    }
  }
  return '';
}

/** Count of scored segments vs total eligible segments in a given canonical view. */
export function viewScoringProgress(
  view: SegmentViewId,
  readings: readonly Pick<WallMotionReading, 'viewId' | 'segmentId'>[],
): { scored: number; total: number } {
  const segs = segmentsInView(view);
  const scoredIds = new Set(readings.filter((r) => r.viewId === view).map((r) => r.segmentId));
  let scored = 0;
  for (const seg of segs) {
    if (scoredIds.has(seg.id as WallMotionId)) scored++;
  }
  return { scored, total: segs.length };
}
