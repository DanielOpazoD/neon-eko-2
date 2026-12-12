import assert from 'node:assert/strict';
import test from 'node:test';
import { SegmentAnchors } from './segmentAnchors';

test('scrubbing replaces the settled live labels with those of each frozen frame and resumes live averaging', () => {
  const anchors = new SegmentAnchors();
  const add = (frameId: number, frozen: boolean, id: number) => {
    const frame = { frameId, timeS: frameId * 0.1, rrS: 0.8, frozen };
    assert.ok(anchors.wants('same-probe', frame));
    anchors.add('same-probe', frame, [{ id, text: String(id), x: frameId, y: id }], null);
    assert.equal(anchors.wants('same-probe', frame), false);
  };
  add(1, false, 4);
  add(11, false, 4);
  assert.ok(anchors.view().settled);
  for (const [frameId, id] of [[11, 4], [7, 10], [11, 4]] as const) {
    add(frameId, true, id);
    assert.deepEqual(anchors.view().labels, [{ id, text: String(id), x: frameId, y: id }]);
  }
  add(12, false, 10);
  assert.equal(anchors.view().settled, false);
});

test('a label whose place flips between two parts of its structure settles on one of them, not between', () => {
  const anchors = new SegmentAnchors();
  // three frames at (10, 10) and two at (60, 10): the mean (30, 10) lies on neither part
  const places = [10, 60, 10, 60, 10];
  places.forEach((x, i) => {
    const frame = { frameId: i + 1, timeS: i * 0.2, rrS: 0.8, frozen: false };
    anchors.add('same-probe', frame, [{ id: 3, text: '3', x, y: 10 }], null);
  });
  const view = anchors.view();
  assert.ok(view.settled);
  assert.deepEqual(view.labels, [{ id: 3, text: '3', x: 10, y: 10 }]);
  assert.equal(anchors.view(), view, 'settled: the same view until the layout changes');
});
