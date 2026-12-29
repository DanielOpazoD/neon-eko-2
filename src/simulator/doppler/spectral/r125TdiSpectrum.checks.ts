import assert from 'node:assert/strict';
import { test } from 'node:test';
import { SpectralPacketStream } from './packetStream';
import { accumulatePulsedSpectrum, activeSamplesFor, pulsedPacketTiming } from './pulsedIq';
import { presentSpectralColumn, SPECTRAL_BINS as N, spectralDefaultsFor, spectralDisplayLevel } from './spectrum';
import { TDI_CELLS, tdiCellSigmaMps, tdiGateGradient } from './tdiGate';

// Independent numerical integral of the truncated two-way beam kernel.
function variance(span: number, sigma: number) {
  let p = 0, m2 = 0;
  for (let k = 0; k < 4096; k++) {
    const x = ((k + 0.5) / 4096 - 0.5) * span;
    const w = Math.exp(-0.5 * (x / sigma) ** 2);
    p += w;
    m2 += x * x * w;
  }
  return m2 / p;
}

function shearSpectrum(gate: number, axial: number, lateral = 0, elevation = 0, scaleMps = spectralDefaultsFor('tdi').scaleMps) {
  const settings = { ...spectralDefaultsFor('tdi'), gateLengthCm: gate, scaleMps };
  const v = (r: number, u: number, w: number) => 0.08 + axial * r + lateral * u + elevation * w;
  const gradient = tdiGateGradient(v, gate, 0.2, 0.2);
  const samples = TDI_CELLS.map(cell => {
    const a = cell.r.mean, b = cell.u.mean, c = cell.v.mean;
    return {
      v: v(a * gate, b * 0.2, c * 0.2),
      weight: cell.weight * Math.exp(-0.5 * ((a / 0.3) ** 2 + (b / 0.5) ** 2 + (c / 0.5) ** 2)),
      dispersion: 0, tissueSigmaMps: tdiCellSigmaMps(cell, gradient),
    };
  });
  const mass = samples.reduce((s, p) => s + p.weight, 0);
  const spatial = samples.reduce((s, p) =>
    s + p.weight * ((p.v - 0.08) ** 2 + p.tissueSigmaMps ** 2), 0) / mass;
  const theory = (axial * gate) ** 2 * variance(1.4, 0.3)
    + (lateral * 0.2) ** 2 * variance(2, 0.5) + (elevation * 0.2) ** 2 * variance(1.8, 0.5);
  assert.ok(Math.abs(spatial - theory) < 0.001 * theory + 1e-15, JSON.stringify({ spatial, theory }));

  // Average independent scatterer phases. Transit broadening is real and
  // gate dependent, so compare each shear with rigid translation at that gate.
  let power = 0, m1 = 0, m2 = 0;
  const column = new Float32Array(N);
  for (let seed = 0; seed < 32; seed++) {
    accumulatePulsedSpectrum(samples, settings, 2.5, seed, 0, column, 9, 9, true);
    for (let b = 0; b < N; b++) {
      const delta = settings.scaleMps * (1 - 2 * (b + 0.5) / N) - 0.08;
      power += column[b]!;
      m1 += column[b]! * delta;
      m2 += column[b]! * delta * delta;
    }
  }
  assert.ok(Math.abs(m1 / power) < 0.0005, 'symmetric broadening must not displace the mode');
  return { variance: m2 / power, theory };
}

test('30C · affine 3D tissue shear adds just the intravoxel variance missing from the resolved gate', () => {
  // The 3.6 mm/s limit was measured at ±20 cm/s. At the new PRF only the
  // Blackman window's own variance changes with the velocity per active bin.
  const windowVariance = (scale: number) => {
    const pulses = activeSamplesFor(pulsedPacketTiming(scale, 2.5).prfHz, 'tdi');
    const secondMoment = (0.5 ** 2 + 4 * 0.08 ** 2) / (2 * 0.42 ** 2 + 0.5 ** 2 + 0.08 ** 2);
    return secondMoment * (2 * scale / pulses) ** 2;
  };
  const extraVariance = windowVariance(spectralDefaultsFor('tdi').scaleMps) - windowVariance(0.2);
  let last = 0, lastSpatial = 0;
  for (const gate of [0.2, 0.4, 0.8]) {
    const rigid = shearSpectrum(gate, 0);
    const mild = shearSpectrum(gate, 0.02);
    const steep = shearSpectrum(gate, 0.04);
    assert.ok(Math.sqrt(shearSpectrum(gate, 0, 0, 0, 0.2).variance) < 0.0036);
    assert.ok(rigid.variance < 0.0036 ** 2 + extraVariance);
    assert.ok(rigid.variance < mild.variance && mild.variance < steep.variance && last < steep.variance);
    assert.ok(mild.variance - rigid.variance > lastSpatial);
    lastSpatial = mild.variance - rigid.variance;
    last = steep.variance;
    for (const q of [mild, steep, shearSpectrum(gate, 0.02, -0.03, 0.04)]) {
      const ratio = (q.variance - rigid.variance) / q.theory;
      assert.ok(Math.abs(ratio - 1) < 0.12, JSON.stringify({ gate, ratio }));
    }
  }
});

test('30C · a small acceleration broadens long tissue packets continuously', () => {
  const column = new Float32Array(N);
  const settings = spectralDefaultsFor('tdi');
  let previous = 0;
  for (const accelMps2 of [0, 0.5, 1, 1.06, 2]) {
    const sample = { v: 0.08, weight: 1, dispersion: 0, accelMps2 };
    accumulatePulsedSpectrum([sample], settings, 2.5, 827, 0, column, 9, 9, true);
    const m2 = column.reduce((sum, p, b) =>
      sum + p * (settings.scaleMps * (1 - 2 * (b + 0.5) / N) - sample.v) ** 2, 0);
    const width = Math.sqrt(m2 / column.reduce((a, b) => a + b, 0));
    assert.ok(width > previous);
    if (accelMps2 === 1.06) assert.ok(width - previous < 0.0001);
    previous = width;
  }
});

test('30C · coherent Blackman grain, time/frequency correlation and display-only null protection', () => {
  const s = spectralDefaultsFor('tdi');
  const fs = pulsedPacketTiming(s.scaleMps, 2.5).prfHz;
  const len = activeSamplesFor(fs, 'tdi'), hop = Math.round(len / 4);
  const window = Array.from({ length: len }, (_, j) => {
    const theta = 2 * Math.PI * j / len;
    return 0.42 - 0.5 * Math.cos(theta) + 0.08 * Math.cos(2 * theta);
  });
  const stream = new SpectralPacketStream();
  const expectation = new Float32Array(N).fill(0.12);
  const frames = Array.from({ length: 360 }, (_, j) =>
    stream.measure(expectation, 'tdi', s, 2.5, j * hop / fs, 827).slice());
  for (const [lag, shift] of [[1, 0], [0, 1], [1, 1], [4, 0]] as const) {
    let re = 0, im = 0, power = 0;
    for (let j = 0; j < len; j++) {
      const p = window[j]! * (window[j - lag * hop] ?? 0);
      re += p * Math.cos(2 * Math.PI * j * shift / N);
      im -= p * Math.sin(2 * Math.PI * j * shift / N);
      power += window[j]! ** 2;
    }
    const theory = (re ** 2 + im ** 2) / power ** 2;
    let x = 0, y = 0, xx = 0, yy = 0, xy = 0, n = 0;
    for (let j = lag; j < frames.length; j++) for (let b = shift; b < N; b++) {
      const a = frames[j]![b]!, c = frames[j - lag]![b - shift]!;
      x += a; y += c; xx += a * a; yy += c * c; xy += a * c; n++;
    }
    const measured = (n * xy - x * y) / Math.sqrt((n * xx - x * x) * (n * yy - y * y));
    assert.ok(Math.abs(x / n - 0.12) < 0.004);
    assert.ok(Math.abs(measured - theory) < 0.025, JSON.stringify({ lag, shift, measured, theory }));
  }

  const display = new Float32Array(N);
  let total = 0, squares = 0, dark = 0, n = 0;
  for (const [j, measured] of frames.entries()) {
    presentSpectralColumn(expectation.slice(), s, j, 827, 2.5, 1, 0, display, j * hop / fs,
      true, 0, 1, 0, 1, 0, 1, { mode: 'tdi', measured });
    for (const x of display) {
      const level = spectralDisplayLevel(x, 0);
      total += level;
      squares += level * level;
      if (level < 40 / 255) dark++;
      n++;
    }
  }
  const sd = Math.sqrt(squares / n - (total / n) ** 2);
  assert.ok(sd > 0.06 && sd < 0.15, JSON.stringify({ sd }));
  assert.equal(dark, 0);
});
