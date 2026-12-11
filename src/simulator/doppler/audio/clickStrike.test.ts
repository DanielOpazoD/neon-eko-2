import assert from 'node:assert/strict';
import test from 'node:test';
import { SPECTRAL_BINS } from '@/simulator/doppler/spectral/spectrum';
import { scheduleClick, type ClickParam } from './dopplerAudio';
import { clickStrike, computeDopplerAudioFrame, stripClickStrike } from './dopplerAudioModel';

/** An AudioParam that records its automation. */
function recorder(): ClickParam & { events: Array<[string, ...number[]]> } {
  const events: Array<[string, ...number[]]> = [];
  return {
    events,
    cancelScheduledValues: (t) => events.push(['cancel', t]),
    setValueAtTime: (v, t) => events.push(['set', v, t]),
    setTargetAtTime: (v, t, tau) => events.push(['target', v, t, tau]),
  };
}

test('clickStrike: the loudest click run that begins among the new columns, 0 when none begins', () => {
  assert.equal(clickStrike([]), 0);
  assert.equal(clickStrike([0, 0, 0]), 0);
  assert.equal(clickStrike([0, 1, 0.45, 0]), 1);
  // two runs begin in one frame: one strike, at the louder
  assert.equal(clickStrike([0.3, 0, 0, 0.6, 0]), 0.6);
  // a run struck with the previous frame is not struck again; one that begins after it is
  assert.equal(clickStrike([1, 0, 0], 1), 0);
  assert.equal(clickStrike([1, 1, 1], 0.9), 0);
  assert.equal(clickStrike([1, 0, 0.4, 0], 1), 0.4);
  // the column before belongs to no run: a run at the first new column begins here
  assert.equal(clickStrike([0.7, 0], 0), 0.7);
});

test('seven valve clicks across 30 Hz frames are struck seven times, once each, whatever the phase of the frames', () => {
  // 456 columns of 4.17 ms (1.9 s at 50 mm/s) with seven clicks 1 to 3 columns wide; a frame brings 8 columns
  const levels = new Array<number>(456).fill(0);
  const clicks: Array<[number, number[]]> = [
    [26, [1, 0.45, 0.43]],
    [100, [1, 1]],
    [119, [1, 1]],
    [227, [1, 1]],
    [255, [1]],
    [346, [1, 1]],
    [452, [1, 1]],
  ];
  for (const [at, run] of clicks) run.forEach((l, k) => (levels[at + k] = l));
  const perFrame = 8;
  let newestHeard = 0;
  for (let phase = 0; phase < perFrame; phase++) {
    const param = recorder();
    for (let from = -phase; from < levels.length; from += perFrame) {
      const lo = Math.max(0, from);
      const hi = Math.min(levels.length, from + perFrame);
      if (hi <= lo) continue;
      const strike = clickStrike(levels.slice(lo, hi), lo > 0 ? levels[lo - 1] : 0);
      scheduleClick(param, hi, strike, levels[hi - 1]!);
      if (levels[hi - 1]! > 0) newestHeard++;
    }
    const strikes = param.events.filter((e) => e[0] === 'set');
    assert.equal(strikes.length, clicks.length, `phase ${phase}`);
    assert.ok(strikes.every((e) => e[1]! > 0), `phase ${phase}`);
  }
  // following the newest column of each frame alone, as before, heard a quarter of them
  assert.equal(newestHeard / (perFrame * clicks.length), 0.25);
});

test('scheduleClick: a strike is a one-shot falling within a few ms; between strikes the channel follows the newest column', () => {
  const struck = recorder();
  scheduleClick(struck, 10, 0.5, 1);
  assert.deepEqual(struck.events[0], ['cancel', 10]);
  const [, peak, at] = struck.events[1]!;
  assert.equal(struck.events[1]![0], 'set');
  assert.equal(at, 10);
  assert.ok(Math.abs(peak! - 0.5 * 0.28) < 1e-12);
  const [kind, target, start, tau] = struck.events[2]!;
  assert.equal(kind, 'target');
  assert.equal(target, 0);
  // the click is over (−40 dB) within 25 ms, well inside a 33 ms frame
  assert.ok(start! >= 10 && start! - 10 + 4.6 * tau! < 0.025, `${start} ${tau}`);
  assert.equal(struck.events.length, 3);

  const held = recorder();
  scheduleClick(held, 3, 0, 0.9);
  assert.equal(held.events.length, 2);
  assert.equal(held.events[1]![0], 'target');
  assert.ok(Math.abs(held.events[1]![1]! - 0.9 * 0.28) < 1e-12);

  const quiet = recorder();
  scheduleClick(quiet, 3, 0, 0);
  assert.deepEqual(quiet.events[1]!.slice(0, 3), ['target', 0, 3]);
});

/** The events an AudioParam keeps of a recording: `cancelScheduledValues(t)` drops those scheduled at t or later. */
function kept(events: Array<[string, ...number[]]>): Array<[string, ...number[]]> {
  const live: Array<[string, ...number[]]> = [];
  for (const e of events) {
    if (e[0] !== 'cancel') live.push(e);
    else for (let i = live.length - 1; i >= 0; i--) if (live[i]![2]! >= e[1]!) live.splice(i, 1);
  }
  return live;
}

test('scheduleClick: a frame delivered back to back with a strike (same now) does not cancel it', () => {
  const param = recorder();
  const struckAt = scheduleClick(param, 5, 0.8, 0);
  assert.equal(struckAt, 5);
  // the next frame, handled in the same audio block: it follows after the strike's hold
  assert.equal(scheduleClick(param, 5, 0, 0, struckAt), 5);
  const strike = kept(param.events).filter((e) => e[0] === 'set');
  assert.deepEqual(strike, [['set', 0.8 * 0.28, 5]]);
  const follow = param.events.at(-1)!;
  assert.equal(follow[0], 'target');
  assert.ok(follow[2]! > 5 && follow[2]! < 5.005, `${follow[2]}`);
  // a frame later the channel follows from now, as without a strike
  scheduleClick(param, 5.033, 0, 0.5, struckAt);
  assert.deepEqual(param.events.at(-2), ['cancel', 5.033]);
  assert.deepEqual(param.events.at(-1)!.slice(0, 3), ['target', 0.5 * 0.28, 5.033]);
  // unaware of the strike, the same follow would have cut it before it sounded
  const naive = recorder();
  scheduleClick(naive, 5, 0.8, 0);
  scheduleClick(naive, 5, 0, 0);
  assert.equal(kept(naive.events).filter((e) => e[0] === 'set').length, 0);
});

test('stripClickStrike reads each new column as the sound reads it', () => {
  const vMin = -1;
  const vMax = 1;
  const f0Hz = 2.5e6;
  const opts = { aliasing: true, prfHz: 6000, wallFilterMps: 0.05 };
  // a laminar column: a narrow band of flow; a click column: the whole scale lit
  const laminar = new Float32Array(SPECTRAL_BINS);
  for (let b = 40; b < 46; b++) laminar[b] = 0.8;
  const click = new Float32Array(SPECTRAL_BINS).fill(0.8);
  const level = (c: Float32Array): number => computeDopplerAudioFrame(c, vMin, vMax, f0Hz, opts).clickLevel;
  assert.equal(level(laminar), 0);
  assert.ok(level(click) > 0.9);

  assert.equal(stripClickStrike({ before: null, columns: [] }, vMin, vMax, f0Hz, opts), 0);
  assert.equal(stripClickStrike({ before: null, columns: [laminar, laminar] }, vMin, vMax, f0Hz, opts), 0);
  assert.equal(
    stripClickStrike({ before: laminar, columns: [laminar, click, laminar] }, vMin, vMax, f0Hz, opts),
    level(click),
  );
  // the click began with the previous frame: struck then, not again
  assert.equal(stripClickStrike({ before: click, columns: [click, laminar] }, vMin, vMax, f0Hz, opts), 0);
  // the Doppler power reaches the click as it reaches the sound of its column
  const reduced = { ...opts, signalPower: 0.25 };
  assert.equal(
    stripClickStrike({ before: null, columns: [click] }, vMin, vMax, f0Hz, reduced),
    computeDopplerAudioFrame(click, vMin, vMax, f0Hz, reduced).clickLevel,
  );
});
