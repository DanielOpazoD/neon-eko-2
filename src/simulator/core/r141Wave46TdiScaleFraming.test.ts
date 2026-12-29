import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { computeDopplerAudioFrame } from '@/simulator/doppler/audio/dopplerAudioModel';
import { tdiPreset } from '@/simulator/doppler/spectral/r125TdiStrip';
import {
  SPECTRAL_BINS, SPECTRAL_SCALE_RANGE, spectralDefaultsFor, type SpectralModality,
} from '@/simulator/doppler/spectral/spectrum';
import { baseInput } from './baseInput';
import { SimulatorCore } from './simulatorCore';
import { recommendStripScale, scaleForRange } from './strip/autoScale';
import { denseWaveRim } from './strip/denseWavePeak';
import type { AcquiredStripCalibration } from './strip/stripCalibration';

function calibration(modality: SpectralModality): AcquiredStripCalibration {
  const { spectral, color, settings, gateDepthCm } = baseInput({ modality });
  return {
    modality, spectral, color, gateDepthCm, depthCm: settings.depthCm,
    frequencyMHz: 2.5, aliasing: modality !== 'cw',
  };
}

test('46 · TDI opens at ±28 cm/s and keeps the full manual range and 5 mm gate', () => {
  const s = spectralDefaultsFor('tdi');
  assert.equal(s.scaleMps, 0.28);
  assert.equal(s.baselineShiftMps, 0);
  assert.equal(s.wallFilterMps, 0.01);
  assert.equal(s.gainDb, 0);
  assert.equal(s.gateLengthCm, 0.5);
  assert.deepEqual(SPECTRAL_SCALE_RANGE.tdi, { min: 0.1, max: 0.4 });
});

test('46 · TDI audio retains an echo straddling the cutoff but excludes sub-cutoff bins and noise', () => {
  const { scaleMps, wallFilterMps } = spectralDefaultsFor('tdi');
  const column = new Float32Array(SPECTRAL_BINS);
  for (const signalPower of [1, 0.1, 0.01]) {
    const audio = (tissue: boolean) => computeDopplerAudioFrame(column, -scaleMps, scaleMps, 2.5e6,
      { tissue, wallFilterMps, signalPower, aliasing: true, clickWeight: 0 });
    for (const sign of [-1, 1]) {
      // The fourth bin from zero spans 0.656–0.875 cm/s at ±28 cm/s.
      const edge = SPECTRAL_BINS / 2 + (sign > 0 ? -4 : 3);
      column.fill(0);
      column[edge + sign] = 0.9;
      column[edge] = 0.1;
      const silent = audio(false);
      assert.deepEqual(audio(true), silent);
      column[edge] = 0.8;
      assert.deepEqual(audio(false), silent);
      const frame = audio(true);
      assert.ok((sign > 0 ? frame.toward : frame.away).some(b => b.gain > 0));
      assert.ok((sign > 0 ? frame.away : frame.toward).every(b => b.gain === 0));
    }
  }
});

test('46 · all TDI targets retain a two-column crest across the ring and ignore isolated spikes', () => {
  const acq = calibration('tdi');
  const marks = {
    ejectionStart: 0.08, ejectionEnd: 0.38, endSystole: 0.38, mitralOpen: 0.44,
    eEnd: 0.72, aStart: 0.8, aEnd: 0.99, hasAWave: true,
  };
  const n = 400;
  const phases = Float32Array.from({ length: n }, (_, i) => ((i + n / 2) % n) / n);
  const times = Float64Array.from(phases, p => 1 + p);
  for (const side of [0, 1]) {
    const ranges = new Float32Array(2 * n);
    const sign = side ? 1 : -1;
    for (let i = 0; i < n; i++) ranges[2 * i + side] = sign * 0.04;
    for (const i of [0, n - 1]) ranges[2 * i + side] = sign * 0.14;
    // The two outliers at the sweep head are a beat apart.
    for (const i of [12, 90, n / 2 - 1, n / 2]) ranges[2 * i + side] = sign * 0.36;
    for (const target of ['all', 'tdi-e-prime', 'rv-s-prime'] as const) {
      const setup = recommendStripScale(target, acq, ranges, phases, times, marks);
      assert.equal(setup?.scaleMps, 0.28);
      assert.equal(setup.baselineShiftMps, 0);
      assert.ok(setup.currentFits && setup.fits);
    }
  }
});

test('46 · TDI respects manual offsets, four interior bins, physical PRF and the slider ceiling', () => {
  const acq = calibration('tdi');
  acq.spectral.baselineShiftMps = 0.08;
  const edge = acq.spectral.scaleMps * (1 - 8 / SPECTRAL_BINS) - acq.spectral.baselineShiftMps;
  const inside = scaleForRange('tdi', edge - 1e-6, 0.03, acq)!;
  const outside = scaleForRange('tdi', edge + 1e-6, 0.03, acq)!;
  assert.ok(inside.currentFits && !outside.currentFits && outside.fits);
  assert.equal(outside.baselineShiftMps, 0);
  assert.equal(acq.spectral.baselineShiftMps, 0.08);
  const clipped = scaleForRange('tdi', 0.38, 0.05, acq)!;
  assert.equal(clipped.scaleMps, 0.4);
  assert.ok(!clipped.fits && !clipped.currentFits);

  acq.gateDepthCm = 25;
  acq.frequencyMHz = 5;
  const deep = scaleForRange('tdi', 0.04, 0.14, acq)!;
  assert.ok(deep.frequencyMHz < acq.frequencyMHz && deep.fits);
  acq.spectral.hprf = true;
  assert.deepEqual(scaleForRange('tdi', 0.04, 0.14, acq), deep);
});

test('46 · PW, HPRF PW and both CW polarities keep their flow-specific framing', () => {
  for (const [mode, hprf, below, above, scaleMps, baselineShiftMps, wallFilterMps] of [
    ['pw', false, 0.1, 0.9, 0.75, 0.5, 0.06],
    ['pw', true, 0.1, 2, 1.5, 1.17, 0.08],
    ['cw', false, 4.2, 0.1, 3, -2.34, 0.14],
    ['cw', false, 0.1, 4.2, 3, 2.34, 0.14],
  ] as const) {
    const acq = calibration(mode);
    acq.gateDepthCm = 11;
    acq.spectral = { ...acq.spectral, hprf, scaleMps: 0.5 };
    assert.deepEqual(scaleForRange(mode, below, above, acq), {
      scaleMps, baselineShiftMps, wallFilterMps, frequencyMHz: 2.5, fits: true, currentFits: false,
    });
  }
});

for (const id of [
  'normal-excellent-window', 'hfref-severe-mr', 'hfpef-concentric-lvh',
  'pulmonary-hypertension-rv', 'hocm-sam', 'mvp-primary-mr',
]) test(`46 · ${id} · TDI framing and e′ septal/lateral and RV S′ after reacquisition`, () => {
  const c = loadCaseById(id);
  const ph = c.physiology;
  const presetCore = new SimulatorCore(c, baseInput({ quality: 'low' }));
  let a4c: ReturnType<typeof tdiPreset>;
  let rvAim: ReturnType<typeof tdiPreset>;
  try {
    presetCore.step(0.025, false);
    a4c = tdiPreset(id, 'a4c', presetCore);
    rvAim = tdiPreset(id, 'rv-focused', presetCore);
  } finally {
    presetCore.dispose();
  }
  for (const site of ['septal', 'lateral', 'rv'] as const) {
    const rv = site === 'rv';
    const aim = rv ? rvAim : a4c;
    const gate = rv ? aim.rvTdi : aim.a4cTdi?.[site];
    assert.ok(gate, site);
    const target = rv ? 'rv-s-prime' : 'tdi-e-prime';
    const expected = rv ? ph.sPrimeTricuspidCmps : site === 'septal' ? ph.ePrimeSeptalCmps : ph.ePrimeLateralCmps;
    const input = baseInput({ modality: 'tdi', probe: aim.control, ...gate, display: { width: 480, height: 380 } });

    // Replay the same beat at the same gate. Measure both rims in the newly sampled
    // spectrum so a change of PRF, bin width or polarity is visible to this test.
    const acquire = () => {
      const core = new SimulatorCore(c, input);
      try {
        for (let i = 0; i < 10; i++) core.step(0.1, false, { render2d: false });
        const all = core.request({ kind: 'autoStripScale', target: 'all' });
        assert.ok(all?.kind === 'autoStripScale' && all.setup);
        assert.deepEqual(core.request({ kind: 'autoStripScale', target }), all);
        const { setup } = all;
        assert.ok(setup.fits && setup.currentFits && setup.scaleMps >= 0.16, site);
        assert.equal(setup.baselineShiftMps, 0);
        assert.equal(setup.wallFilterMps, 0.01);
        const m = core.request({ kind: 'autoMeasureStrip', target });
        assert.ok(m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === target, JSON.stringify(m));
        const speed = m.result.target === 'tdi-e-prime' ? -m.result.ePrime.velocityMps : m.result.sPrime.velocityMps;
        assert.ok(Math.abs(100 * speed / expected - 1) < (rv ? 0.12 : 0.08), JSON.stringify({ site, speed, expected }));
        const { data, head, cols } = core.spectralStrip;
        assert.ok(data && head > 200 && head < cols);
        const rim = (sign: number) => denseWaveRim(data, null, 0, head - 1, input.spectral, sign, true);
        const peak = Math.max(Math.max(...rim(1)), -Math.min(...rim(-1)));
        return { setup, speed, occupancy: peak / input.spectral.scaleMps };
      } finally {
        core.dispose();
      }
    };
    const initial = acquire();
    const { scaleMps, baselineShiftMps, frequencyMHz } = initial.setup;
    const bin = 2 * Math.max(input.spectral.scaleMps, scaleMps) / SPECTRAL_BINS;
    input.spectral = { ...input.spectral, scaleMps, baselineShiftMps };
    input.settings = { ...input.settings, frequencyMHz };
    const adjusted = acquire();
    assert.deepEqual(adjusted.setup, initial.setup, site);
    assert.ok(Math.abs(adjusted.speed - initial.speed) <= bin, site);
    assert.ok(adjusted.occupancy > 0 && adjusted.occupancy <= 0.58, JSON.stringify({ site, adjusted }));
    if (id === 'hfref-severe-mr' && !rv) assert.ok(adjusted.occupancy < 0.4, site);
  }
});
