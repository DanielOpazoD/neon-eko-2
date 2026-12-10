import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_SPECTRAL, SPECTRAL_BINS, spectralRange } from '@/simulator/doppler/spectral/spectrum';
import { checkAorticEnvelope, checkMitralRegurgitationEnvelope, CwSite } from './outflowQuality';

test('CW flags sustained clipping on either calibrated edge, preserving near-edge peaks and isolated valve clicks', () => {
  for (const invert of [true, false]) {
    const settings = { ...DEFAULT_SPECTRAL, scaleMps: 2, baselineShiftMps: 0.4, invert };
    const { vMin, vMax } = spectralRange(settings);
    const bin = (vMax - vMin) / SPECTRAL_BINS;
    const peak = invert ? vMax - 0.5 * bin : vMin + 0.5 * bin;
    const sign = Math.sign(peak);
    const velocities = Array<number>(10).fill(peak);
    const columns = velocities.map(() => Float32Array.of(Math.abs(peak), 0, 0.3, 0, 0, 0));
    const signal = new Float32Array(10 * SPECTRAL_BINS);
    for (let i = 0; i < 10; i++)
      signal.fill(
        0.8,
        i * SPECTRAL_BINS + (invert ? 0 : SPECTRAL_BINS - 3),
        i * SPECTRAL_BINS + (invert ? 3 : SPECTRAL_BINS),
      );
    const check = (values: number[]) => checkAorticEnvelope(signal, columns, 0, values, settings, 0.004);
    assert.equal(check(velocities)?.reason, 'clipped-envelope');
    const below = velocities.map(() => peak - sign * 3 * bin);
    assert.equal(check(below), null);
    below[5] = peak;
    assert.equal(check(below), null);
    signal.fill(1, 4 * SPECTRAL_BINS, 7 * SPECTRAL_BINS);
    below[4] = peak;
    below[6] = peak;
    assert.equal(check(below), null);
  }
});

test('the source of a CW crest must support its speed, sign and time over several columns', () => {
  const settings = { ...DEFAULT_SPECTRAL, scaleMps: 6, baselineShiftMps: -1 };
  const velocities = [-1, -2, -3.8, -4, -4, -3.9, -3, -2];
  const signal = new Float32Array(velocities.length * SPECTRAL_BINS);
  const check = (data: number[][]) =>
    checkAorticEnvelope(
      signal,
      data.map((v) => Float32Array.from(v)),
      0,
      velocities,
      settings,
      0.004,
    );
  const sites = (root: number, lvot: number, la: number) => velocities.map(() => [root, 0, lvot, 0, la, 0]);
  assert.equal(check(sites(4.1, 1.1, 0.3)), null);
  assert.equal(check(sites(3.95, 3.8, 0.3))?.reason, 'subvalvular-flow');
  assert.equal(check(sites(0.9, 0.6, 4.0))?.reason, 'mixed-jet');
  assert.equal(check(sites(0.5, 0.4, 0.2))?.reason, 'unconfirmed-aortic-flow');
  const opposite = sites(4.1, 1.1, 0.3);
  opposite.forEach((p) => (p[5] = 4.5)); // atrial jet travels on the opposite side of the baseline
  opposite[3]![4] = 4.5; // a single coincident sample
  assert.equal(check(opposite), null);
});

test('a sustained proximal crest can contaminate forward CW even when most of the ejection shoulder is aortic', () => {
  const speeds = Array.from({ length: 60 }, (_, i) => (i >= 22 && i < 38 ? 1.63 : 1.4));
  for (const invert of [false, true]) {
    const settings = { ...DEFAULT_SPECTRAL, scaleMps: 2, invert };
    const trace = speeds.map((v) => (invert ? v : -v));
    const signal = new Float32Array(trace.length * SPECTRAL_BINS);
    const sources = speeds.map((v) => Float32Array.of(v, 0, 1.2, 0, 0, 0));
    const check = (dt = 0.003125) => checkAorticEnvelope(signal, sources, 0, trace, settings, dt);
    for (let i = 24; i < 34; i++) sources[i]![CwSite.Proximal] = 1.54;
    assert.equal(check()?.reason, 'subvalvular-flow');
    assert.equal(check(0.001), null); // Same samples cover only 10 ms at this acquisition rate.
    sources[29]![CwSite.Proximal] = 1.2;
    assert.equal(check(), null); // Two brief runs cannot be added together.
    sources[29]![CwSite.Proximal] = 1.54;
    signal.fill(1, 29 * SPECTRAL_BINS, 30 * SPECTRAL_BINS);
    assert.equal(check(), null); // A broadband valve click breaks the run.
    signal.fill(0);
    sources.forEach((source) => {
      source[CwSite.Proximal] = 1.2;
      source[CwSite.Proximal + 1] = 1.6;
    });
    assert.equal(check(), null);
  }
});

test('the CW attributed to MR follows the received systolic atrial edge through spectral inversion', () => {
  const velocities = [-1, -2, -3.8, -4, -4, -3.9, -3, -2];
  const strip = new Float32Array(velocities.length * SPECTRAL_BINS);
  for (const invert of [false, true]) {
    const settings = { ...DEFAULT_SPECTRAL, scaleMps: 6.5, invert };
    const trace = velocities.map((v) => (invert ? -v : v));
    const columns = velocities.map(() => new Float32Array(17));
    const read = () => checkMitralRegurgitationEnvelope(strip, columns, 0, trace, settings, 0.004);
    assert.equal(read()?.reason, 'unconfirmed-mitral-regurgitation');
    for (const c of columns) c[CwSite.LeftAtrium] = 3.9;
    assert.equal(read(), null);
    for (const c of columns) c[CwSite.Proximal] = 4;
    assert.equal(read()?.reason, 'unconfirmed-mitral-regurgitation');
    for (const c of columns) {
      c.fill(0);
      c[CwSite.LeftAtrium + 1] = 4;
    }
    assert.equal(read()?.reason, 'unconfirmed-mitral-regurgitation');
  }
});
