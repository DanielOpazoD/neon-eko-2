/** Wheel events closer than this (ms) are one gesture: a trackpad swipe or pinch, its momentum, or a fast spin. */
export const WHEEL_BURST_MS = 150;
/** Wheel travel (px) worth one full step within a gesture: a 100 px mouse notch or a 48 px Firefox line notch is one. */
export const WHEEL_STEP_PX = 40;

/**
 * A wheel event's travel in px: the vertical delta, or with Shift and no vertical delta the horizontal one (macOS turns
 * Shift+wheel into it); lines count 16 px and pages 100 px. A sideways swipe (vertical delta of 1 or less, under the
 * horizontal one) is 0.
 */
export function wheelDeltaPx(e: Pick<WheelEvent, 'deltaX' | 'deltaY' | 'deltaMode' | 'shiftKey'>): number {
  // a sideways swipe with a pixel of vertical jitter is still sideways
  if (!e.shiftKey && Math.abs(e.deltaY) <= 1 && Math.abs(e.deltaX) > Math.abs(e.deltaY)) return 0;
  const d = e.shiftKey && Math.abs(e.deltaY) < 1e-6 && Math.abs(e.deltaX) > 0 ? e.deltaX : e.deltaY;
  return d * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1);
}

/**
 * The share of one wheel step (3°, Shift 10°, or a 10 % zoom) a wheel travel of `px` makes, `msSincePrev` after the
 * last one: a full step for an event on its own, so a mouse notch of any size keeps the old step; within a gesture,
 * WHEEL_STEP_PX per step and never more than one, so a trackpad's stream of small deltas turns by how far it moves.
 */
export function wheelStepFraction(px: number, msSincePrev: number): number {
  if (!px) return 0;
  if (msSincePrev >= WHEEL_BURST_MS) return Math.sign(px);
  return Math.sign(px) * Math.min(1, Math.abs(px) / WHEEL_STEP_PX);
}
