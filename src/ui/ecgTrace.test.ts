import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { BREATH_PERIOD_S, INSPIRATION_FRACTION } from '@/simulator/cardiac-cycle/respiration';
import {
  cineOffsetAtX,
  ecgTimeAtX,
  ecgTracePoints,
  ecgX,
  respirationTracePoints,
  type EcgLayout,
} from './ecgTrace';

describe('ECG trace geometry & cine scrubbing', () => {
  it('inverts ecgX and ecgTimeAtX cleanly in sliding-window mode and maps cine offsets', () => {
    const layout: EcgLayout = {
      x0: 10,
      width: 600,
      y: 440,
      height: 30,
      spanS: 3.0,
      headS: 10.0,
    };
    for (const t of [7.0, 8.25, 9.5, 10.0]) {
      const x = ecgX(t, layout);
      assert.ok(Math.abs(ecgTimeAtX(x, layout) - t) < 1e-6);
    }
    // 61 cine frames spanning 7.0..10.0 s: start -> -60, midpoint -> -30, end -> 0
    const win = { startS: 7.0, endS: 10.0 };
    assert.equal(cineOffsetAtX(ecgX(7.0, layout), layout, win, 61), -60);
    assert.equal(cineOffsetAtX(ecgX(8.5, layout), layout, win, 61), -30);
    assert.equal(cineOffsetAtX(ecgX(10.0, layout), layout, win, 61), 0);
    // Out-of-bounds clicks clamp safely to [-(length-1), 0]
    assert.equal(cineOffsetAtX(-50, layout, win, 61), -60);
    assert.equal(cineOffsetAtX(999, layout, win, 61), 0);
  });

  it('splits sweep-mode ECG polylines at the wrap-around head without drawing a horizontal flyback', () => {
    const layout: EcgLayout = {
      x0: 0,
      width: 400,
      y: 450,
      height: 30,
      spanS: 2.0,
      headS: 5.0,
      sweep: { headColumn: 100, columns: 400 },
    };
    // 2 seconds of samples from t=3.05 to t=4.95 every 0.05 s
    const pairs: number[] = [];
    for (let i = 0; i < 39; i++) {
      pairs.push(3.05 + i * 0.05, 0.25);
    }
    const lines = ecgTracePoints(new Float64Array(pairs), layout);
    assert.equal(lines.length, 2, 'Sweep wrapping across right edge should split into 2 polylines');
    // Each polyline must be strictly increasing in x (no flyback segment across the screen)
    for (const line of lines) {
      for (let i = 1; i < line.length; i++) {
        assert.ok(line[i]!.x >= line[i - 1]!.x, 'Polyline segment moved backward in x');
      }
    }
    // Sweep ecgX <-> ecgTimeAtX roundtrip inside the active sweep
    const xSample = ecgX(4.2, layout);
    assert.ok(Math.abs(ecgTimeAtX(xSample, layout) - 4.2) < 1e-6);
    // A point in the right half of the newest column (just left of the marker) is the newest time, not the oldest
    assert.ok(Math.abs(ecgTimeAtX(99.8, layout) - 5.0) < 0.01, `${ecgTimeAtX(99.8, layout)}`);
    assert.ok(ecgTimeAtX(100.2, layout) < 3.01, 'just right of the marker is the oldest column');
  });

  it('draws the breathing phase at the ECG sample columns, inspiration up, in the upper half of the band', () => {
    const layout: EcgLayout = { x0: 10, width: 600, y: 440, height: 30, spanS: 4, headS: 10 };
    // 5 s of samples, the first second outside the window
    const pairs: number[] = [];
    for (let i = 0; i <= 100; i++) pairs.push(5 + i * 0.05, 0.3);
    const ecg = new Float64Array(pairs);
    const ecgLines = ecgTracePoints(ecg, layout);
    const resp = respirationTracePoints(ecg, layout);
    assert.deepEqual(
      resp.map((line) => line.map((p) => p.x)),
      ecgLines.map((line) => line.map((p) => p.x)),
      'same columns as the ECG, nothing outside the window',
    );
    const pts = resp.flat();
    for (const p of pts) assert.ok(p.y >= layout.y - 1e-9 && p.y <= layout.y + layout.height / 2);
    const top = pts.reduce((a, b) => (b.y < a.y ? b : a));
    const bottom = pts.reduce((a, b) => (b.y > a.y ? b : a));
    // end-inspiration at 2·4 + 1.6 = 9.6 s on the band's top edge; end-expiration at 8 s, lower
    const endInspirationS = (2 + INSPIRATION_FRACTION) * BREATH_PERIOD_S;
    assert.ok(Math.abs(ecgTimeAtX(top.x, layout) - endInspirationS) < 1e-6);
    assert.ok(Math.abs(top.y - layout.y) < 1e-9);
    assert.ok(Math.abs(ecgTimeAtX(bottom.x, layout) - 2 * BREATH_PERIOD_S) < 1e-6);
  });

  it('splits the breathing trace at the sweep head as the ECG is split', () => {
    const layout: EcgLayout = {
      x0: 0,
      width: 400,
      y: 450,
      height: 30,
      spanS: 2.0,
      headS: 5.0,
      sweep: { headColumn: 100, columns: 400 },
    };
    const pairs: number[] = [];
    for (let i = 0; i < 39; i++) pairs.push(3.05 + i * 0.05, 0.25);
    const ecg = new Float64Array(pairs);
    const resp = respirationTracePoints(ecg, layout);
    assert.equal(resp.length, 2);
    assert.deepEqual(
      resp.map((line) => line.map((p) => p.x)),
      ecgTracePoints(ecg, layout).map((line) => line.map((p) => p.x)),
    );
  });
});
