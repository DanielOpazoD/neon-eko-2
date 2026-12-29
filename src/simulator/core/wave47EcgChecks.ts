import assert from 'node:assert/strict';
import { makeAfTestCase } from '@/cases/testFixtures';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { ecgSample } from '@/simulator/cardiac-cycle/ecg';
import { baseInput } from './baseInput';
import { ECG_HZ, EcgRing } from './ecgRing';
import { SimulatorCore } from './simulatorCore';

export function runEcgChecks(): void {
  const sinus = { type: 'sinus' as const, heartRateBpm: 60, rrVariabilityPct: 0, pvcProbability: 0 };
  const ring = new EcgRing();
  let timeS = 0;
  for (let i = 0; i < 12; i++) {
    for (const dt of [0.003, 1 / 30, 0.001, 0.017, 0.008]) {
      ring.advance(timeS, 1, dt, timeS + dt, undefined, sinus, 0, 42);
      timeS += dt;
    }
  }
  const samples = ring.extractTail(false, timeS, undefined);
  assert.equal(samples.length / 2, Math.floor(timeS * ECG_HZ));
  for (let i = 0; i < samples.length; i += 2) {
    const t = samples[i]!;
    assert.ok(Math.abs(t - (i / 2 + 1) / ECG_HZ) < 1e-12);
    assert.ok(Math.abs(samples[i + 1]! - ecgSample(t, 1, sinus, 0, 42)) < 1e-10, `ECG drift at ${t}s`);
  }

  const af = makeAfTestCase();
  const clock = new CardiacClock(af.rhythm, af.seed);
  const pre = clock.current;
  const post = clock.advance(pre.rrS);
  assert.notEqual(pre.rrS, post.rrS);
  const core = new SimulatorCore(af, baseInput());
  try {
    // One 100 ms tick straddles the first AF transition, with a partial ECG interval carried in.
    const dt = (pre.rrS - 0.031) / 7;
    for (let i = 0; i < 7; i++) core.step(dt, false);
    const frame = core.step(0.1);
    assert.ok(frame);
    assert.equal(frame.beatIndex, post.beatIndex);
    assert.equal(frame.rrS, post.rrS);
    let before = 0, after = 0;
    for (let i = 0; i < frame.ecg.length; i += 2) {
      const t = frame.ecg[i]!;
      if (t < pre.rrS - 0.031) continue;
      const beat = t < pre.rrS ? pre : post;
      if (beat === pre) before++;
      else after++;
      const expected = ecgSample(t - beat.timeS, beat.rrS, af.rhythm, beat.beatIndex, af.seed);
      assert.ok(Math.abs(frame.ecg[i + 1]! - expected) < 1e-10, `wrong AF beat at ${t}s`);
    }
    assert.ok(before >= 5 && after >= 12);
  } finally {
    core.dispose();
  }

  const boundary = new EcgRing();
  boundary.advance(0.49, 0.5, 0.01, 0.5, undefined, af.rhythm, 3, af.seed, { rrS: 0.72, beatIndex: 4 });
  const tail = boundary.extractTail(false, 0.5, undefined);
  assert.equal(tail[2], 0.5);
  assert.equal(tail[3], ecgSample(0, 0.72, af.rhythm, 4, af.seed));

  // An entire tick can cross a beat before a single ECG sample is due.
  const shortTick = new EcgRing();
  shortTick.advance(0.499, 0.5, 0.002, 0.501, undefined, af.rhythm, 3, af.seed, { rrS: 0.72, beatIndex: 4 });
  shortTick.advance(0.001, 0.72, 0.003, 0.504, undefined, af.rhythm, 4, af.seed);
  const first = shortTick.extractTail(false, 0.504, undefined);
  assert.ok(Math.abs(first[1]! - ecgSample(0.004, 0.72, af.rhythm, 4, af.seed)) < 1e-10);
}
