import assert from 'node:assert/strict';
import test from 'node:test';
import { SPECTRAL_BINS, spectralDefaultsFor, spectralRange } from '@/simulator/doppler/spectral/spectrum';
import { autoMeasureArPht } from './autoMeasureSpectral';
import { CwSite } from './outflowQuality';

test('a measured half-gradient needs a continuous aortic CW edge; a confirmed peak survives a dropout', () => {
  const cols = 400;
  const spectral = { ...spectralDefaultsFor('cw'), scaleMps: 6, sweepSpeedMmPerS: 50 as const };
  const { vMin, vMax } = spectralRange(spectral);
  const phase = Float32Array.from({ length: cols }, (_, i) => (i % 200) / 200);
  const beat = Uint32Array.from({ length: cols }, (_, i) => 1 + Math.floor(i / 200));
  const time = Float64Array.from({ length: cols }, (_, i) => i / 200);
  const marks = { ejectionStart: 0.10, ejectionEnd: 0.38, endSystole: 0.38, mitralOpen: 0.43,
    eEnd: 0.68, aStart: 0.8, aEnd: 0.95, hasAWave: true };
  for (const interrupted of [false, true]) {
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const origins = Array.from({ length: cols }, () => new Float32Array(17));
    for (let i = 0; i < cols; i++) {
      const elapsed = phase[i]! - marks.ejectionEnd;
      if (elapsed < 0) continue;
      const velocity = 4 * 2 ** (-elapsed / (2 * 0.185));
      origins[i]![CwSite.AorticRegurgitation + 1] = velocity;
      const loss = interrupted && elapsed > 0.13 && elapsed < 0.27;
      const displayed = loss ? 0.3 * velocity : velocity;
      for (let bin = 0; bin < SPECTRAL_BINS; bin++) {
        const v = vMax - (bin + 0.5) / SPECTRAL_BINS * (vMax - vMin);
        if (v <= displayed && v > displayed - 0.35) strip[i * SPECTRAL_BINS + bin] = 1;
      }
    }
    const result = autoMeasureArPht(strip, cols, cols, 0, phase, beat, time, spectral, marks, 'cw', null, origins);
    assert.ok(result.ok && result.target === 'ar-pht');
    assert.ok(Math.abs(result.vmax.velocityMps - 4) < 0.2);
    if (interrupted) assert.equal(result.pht, null);
    else {
      assert.ok(result.pht && Math.abs(result.pht.phtMs - 185) < 18);
      assert.equal(result.pht.slopeVelocityMps, result.vmax.velocityMps * Math.SQRT1_2);
    }
  }
});

test('AR CW preserves a broad one-sided crest when the baseline shifts towards either edge', () => {
  const cols = 400;
  const phase = Float32Array.from({ length: cols }, (_, i) => (i % 200) / 200);
  const beat = Uint32Array.from({ length: cols }, (_, i) => 1 + Math.floor(i / 200));
  const time = Float64Array.from({ length: cols }, (_, i) => i / 200);
  const marks = { ejectionStart: 0.10, ejectionEnd: 0.38, endSystole: 0.38, mitralOpen: 0.43,
    eEnd: 0.68, aStart: 0.8, aEnd: 0.95, hasAWave: true };
  for (const sign of [1, -1]) {
    const spectral = { ...spectralDefaultsFor('cw'), scaleMps: 2.4, baselineShiftMps: sign * 1.835,
      invert: sign < 0, sweepSpeedMmPerS: 50 };
    const { vMin, vMax } = spectralRange(spectral);
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const origins = Array.from({ length: cols }, () => new Float32Array(17));
    for (let i = 0; i < cols; i++) {
      const elapsed = phase[i]! - marks.ejectionEnd;
      if (elapsed < 0) continue;
      const speed = 3.8 * 2 ** (-elapsed / (2 * 0.185));
      origins[i]![CwSite.AorticRegurgitation + 1] = speed;
      for (let bin = 0; bin < SPECTRAL_BINS; bin++) {
        const v = vMax - (bin + 0.5) * (vMax - vMin) / SPECTRAL_BINS;
        if (sign * v > spectral.wallFilterMps && sign * v <= speed) strip[i * SPECTRAL_BINS + bin] = 1;
      }
    }
    const result = autoMeasureArPht(strip, cols, cols, 0, phase, beat, time, spectral, marks, 'cw', null, origins);
    assert.ok(result.ok && result.target === 'ar-pht');
    assert.ok(Math.abs(result.vmax.velocityMps - sign * 3.8) < 0.06, JSON.stringify(result));
    assert.ok(result.pht && Math.abs(result.pht.phtMs - 185) < 15);
  }
});
