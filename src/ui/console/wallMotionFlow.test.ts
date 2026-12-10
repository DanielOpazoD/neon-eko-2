import test from 'node:test';
import assert from 'node:assert/strict';
import { nextUnscoredSegment, segmentsInView, viewScoringProgress } from './wallMotionFlow';

test('segmentsInView returns 6 segments for A4C and tracks scoring progress', () => {
  const a4c = segmentsInView('a4c');
  assert.equal(a4c.length, 6);

  const first = a4c[0]!.id;
  const second = a4c[1]!.id;
  const readings = [{ viewId: 'a4c' as const, segmentId: first }];

  assert.deepEqual(viewScoringProgress('a4c', readings), { scored: 1, total: 6 });
  assert.equal(nextUnscoredSegment('a4c', readings, first), second);
});

test('nextUnscoredSegment wraps around and returns empty string when view is complete', () => {
  const a4c = segmentsInView('a4c');
  const first = a4c[0]!.id;
  const last = a4c[a4c.length - 1]!.id;

  // All except first are scored -> starting from last should wrap around to first
  const almostDone = a4c.slice(1).map((s) => ({ viewId: 'a4c' as const, segmentId: s.id }));
  assert.equal(nextUnscoredSegment('a4c', almostDone, last), first);

  // All scored -> returns ''
  const allDone = a4c.map((s) => ({ viewId: 'a4c' as const, segmentId: s.id }));
  assert.equal(nextUnscoredSegment('a4c', allDone, first), '');
});
