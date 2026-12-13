import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from './baseInput';
import {
  binsToTrace,
  buildRowMap,
  columnSource,
  MmodeLineCache,
  mmodeLineSamples,
  mmodePhaseBins,
  mmodePulsesPerColumn,
} from './mmodeStrip';
import { SimulatorCore } from './simulatorCore';
import { StripTimeGrid } from './stripTimeGrid';

test('StripTimeGrid emits contiguous cell-centre timestamps across variable frame steps', () => {
  const grid = new StripTimeGrid();
  const cps = 100; // 10 ms per column

  const t1 = grid.advance(1.035, 0.035, cps);
  assert.equal(t1.length, 3);
  assert.ok(Math.abs(t1[0]! - 1.005) < 1e-9);
  assert.ok(Math.abs(t1[1]! - 1.015) < 1e-9);
  assert.ok(Math.abs(t1[2]! - 1.025) < 1e-9);

  // Next step picks up seamlessly from column 3 without dropping or duplicating columns
  const t2 = grid.advance(1.06, 0.025, cps);
  assert.equal(t2.length, 3);
  assert.ok(Math.abs(t2[0]! - 1.035) < 1e-9);
  assert.ok(Math.abs(t2[2]! - 1.055) < 1e-9);

  grid.reset();
  const t3 = grid.advance(5.02, 0.02, cps);
  assert.equal(t3.length, 2);
  assert.ok(Math.abs(t3[0]! - 5.005) < 1e-9);
});

test('MmodeLineCache, columnSource, and binsToTrace handle circular wraparound and trace budgets', () => {
  assert.equal(mmodeLineSamples(16), 800);
  assert.equal(mmodeLineSamples(0.5), 64);
  assert.equal(mmodePhaseBins(200, 1.0), 256);
  assert.equal(mmodePhaseBins(10, 1.0), 128);
  assert.equal(mmodePhaseBins(5000, 1.0), 2048);
  assert.equal(mmodePulsesPerColumn(200), 5);

  const cache = new MmodeLineCache();
  cache.reset('k1', 128);
  assert.equal(columnSource(cache, 0.25, 8), null);

  const lineA = { amp: new Float32Array([1]), velocity: null };
  const lineB = { amp: new Float32Array([2]), velocity: null };
  cache.set(127, lineA);
  cache.set(0, lineB);
  assert.equal(cache.filled, 2);

  // Phase 127.5 / 128 wraps between bin 127 and bin 0 with span = 1 and t = 0.5
  const src = columnSource(cache, 127.5 / 128, 4);
  assert.ok(src);
  assert.equal(src.lo, lineA);
  assert.equal(src.hi, lineB);
  assert.equal(src.span, 1);
  assert.ok(Math.abs(src.t - 0.5) < 1e-6);

  // binsToTrace skips already cached bins (127, 0) and spreads evenly when capped by maxTraces
  const missing = binsToTrace(cache, [0 / 128, 10 / 128, 20 / 128, 30 / 128, 40 / 128], 3);
  assert.equal(missing.length, 3);
  assert.ok(!missing.includes(0) && !missing.includes(127));
});

test('buildRowMap weights form a partition of unity for both downsampling and upsampling', () => {
  for (const [rows, samples] of [
    [120, 800], // downsampling (ratio > 1)
    [300, 120], // upsampling (ratio < 1)
    [200, 200], // 1:1
  ] as const) {
    const map = buildRowMap(rows, samples);
    assert.equal(map.rows, rows);
    assert.equal(map.samples, samples);
    for (let y = 0; y < rows; y++) {
      let sum = 0;
      for (let k = 0; k < map.taps; k++) {
        const w = map.weights[y * map.taps + k]!;
        assert.ok(w >= -1e-7, `negative weight ${w}`);
        sum += w;
      }
      assert.ok(
        Math.abs(sum - 1) < 1e-5,
        `row ${y} weights for (${rows},${samples}) summed to ${sum}`,
      );
    }
  }
});

type StripInternals = {
  modelVersion: number;
  strips: {
    mmode: MmodeLineCache;
    reset(): void;
    readonly spectrumColumn: Float32Array | null;
    readonly spectrumClickWeight: number | undefined;
  };
};

test('StripEngine.reset empties MmodeLineCache and reallocation keeps lastColumn and lastClickWeight paired', () => {
  const core = new SimulatorCore(
    loadCaseById('normal-excellent-window'),
    baseInput({ modality: 'm-mode', display: { width: 160, height: 180 } }),
    { fetchAsset: () => new Promise(() => {}) },
  );
  try {
    const { strips } = core as unknown as StripInternals;
    for (let i = 0; i < 6; i++) core.step(1 / 30);
    assert.ok(core.mmodeStrip && core.mmodeStrip.traced > 0, 'M-mode cache should trace lines');
    assert.ok(strips.mmode.filled > 0 && strips.mmode.bins >= 128 && strips.mmode.key.includes('|analytic|'));

    strips.reset();
    assert.equal(strips.mmode.filled, 0, 'StripEngine.reset must empty MmodeLineCache.filled');
    assert.equal(strips.mmode.bins, 0, 'StripEngine.reset must clear MmodeLineCache.bins');
    assert.equal(strips.mmode.key, '', 'StripEngine.reset must clear MmodeLineCache.key');
    const afterReset = core.mmodeStrip;
    assert.equal(afterReset, null);

    // Stepping resumes tracing cleanly from the emptied cache
    for (let i = 0; i < 4; i++) core.step(1 / 30);
    const resumed = core.mmodeStrip;
    assert.ok(resumed !== null && resumed.traced > 0);
    assert.ok(strips.mmode.filled > 0 && strips.mmode.key.includes('|analytic|'));

    // Reallocation branch (display width change on PW with dt=0 so no new column is written):
    // lastColumn and lastClickWeight must both reset together.
    const pw = baseInput({ modality: 'pw', display: { width: 160, height: 180 } });
    core.setInput(pw);
    for (let i = 0; i < 4; i++) core.step(1 / 30);
    assert.ok(strips.spectrumColumn !== null && strips.spectrumClickWeight !== undefined);
    core.setInput({ ...pw, display: { width: 192, height: 180 } });
    core.step(0);
    assert.equal(strips.spectrumColumn, null, 'reallocation must reset lastColumn');
    assert.equal(strips.spectrumClickWeight, undefined, 'reallocation must reset lastClickWeight');
  } finally {
    core.dispose();
  }
});

test('switching anatomy (analytic <-> rodero) invalidates MmodeLineCache and re-traces M-mode/CMM without breaking frozen frames', () => {
  for (const modality of ['m-mode', 'cmm'] as const) {
    const inp = baseInput({ modality, anatomy: 'analytic', display: { width: 160, height: 180 } });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp, {
      fetchAsset: () => new Promise(() => {}),
    });
    try {
      const internals = core as unknown as StripInternals;
      let out = null;
      for (let i = 0; i < 8; i++) out = core.step(1 / 30) ?? out;
      assert.ok(out && out.strip.kind === 'm-mode');
      assert.ok(core.mmodeStrip && core.mmodeStrip.traced > 0 && core.mmodeStrip.head > 0);
      const acqAnalytic = out.strip.acquisitionId;
      const verAnalytic = internals.modelVersion;
      const keyAnalytic = internals.strips.mmode.key;
      assert.ok(keyAnalytic.includes('|analytic|'), `${modality}: key missing analytic: ${keyAnalytic}`);

      // Live switch analytic -> rodero: bumps modelVersion, empties MmodeLineCache immediately, re-traces with rodero key
      core.setInput({ ...inp, anatomy: 'rodero' });
      assert.equal(internals.modelVersion, verAnalytic + 1, `${modality}: anatomyChanged must bump modelVersion`);
      assert.equal(internals.strips.mmode.filled, 0, `${modality}: live anatomy switch must empty MmodeLineCache`);
      assert.equal(internals.strips.mmode.key, '', `${modality}: live anatomy switch must reset MmodeLineCache key`);

      let roderoOut = null;
      for (let i = 0; i < 6; i++) roderoOut = core.step(1 / 30) ?? roderoOut;
      assert.ok(roderoOut && roderoOut.strip.kind === 'm-mode');
      assert.notEqual(roderoOut.strip.acquisitionId, acqAnalytic, `${modality}: must start a new strip acquisition`);
      assert.ok(core.mmodeStrip && core.mmodeStrip.traced > 0 && core.mmodeStrip.head > 0);
      const keyRodero = internals.strips.mmode.key;
      assert.notEqual(keyRodero, keyAnalytic, `${modality}: MmodeLineCache key must change across anatomy`);
      assert.ok(keyRodero.includes('|rodero|'), `${modality}: key missing rodero: ${keyRodero}`);

      // Switch back rodero -> analytic while live
      core.setInput({ ...inp, anatomy: 'analytic' });
      assert.equal(internals.modelVersion, verAnalytic + 2);
      assert.equal(internals.strips.mmode.filled, 0);
      let backOut = null;
      for (let i = 0; i < 6; i++) backOut = core.step(1 / 30) ?? backOut;
      assert.ok(backOut && backOut.strip.kind === 'm-mode');
      assert.ok(internals.strips.mmode.key.includes('|analytic|'));
      assert.ok(core.mmodeStrip && core.mmodeStrip.traced > 0 && core.mmodeStrip.head > 0);

      // Frozen switch analytic -> rodero: frozen frame & strip stay intact for review, deferred reset fires on unfreeze
      const frozenAcq = backOut.strip.acquisitionId;
      const frozenHead = core.mmodeStrip.head;
      core.setInput({ ...inp, anatomy: 'analytic', frozen: true });
      const frozen0 = core.step(1 / 30);
      assert.ok(frozen0 && frozen0.strip.kind === 'm-mode');
      assert.equal(frozen0.strip.acquisitionId, frozenAcq);

      core.setInput({ ...inp, anatomy: 'rodero', frozen: true });
      assert.equal(internals.modelVersion, verAnalytic + 3);
      const frozenSwitched = core.step(1 / 30);
      assert.ok(frozenSwitched && frozenSwitched.strip.kind === 'm-mode', `${modality}: frozen frame broke on anatomy switch`);
      assert.equal(frozenSwitched.strip.acquisitionId, frozenAcq, `${modality}: frozen strip must not reset while frozen`);
      assert.equal(core.mmodeStrip?.head, frozenHead, `${modality}: frozen strip head must remain intact`);

      // Unfreeze: pending restart empties MmodeLineCache and traces fresh rodero columns
      core.setInput({ ...inp, anatomy: 'rodero', frozen: false });
      let unfrozenOut = null;
      for (let i = 0; i < 6; i++) unfrozenOut = core.step(1 / 30) ?? unfrozenOut;
      assert.ok(unfrozenOut && unfrozenOut.strip.kind === 'm-mode');
      assert.notEqual(unfrozenOut.strip.acquisitionId, frozenAcq, `${modality}: unfreeze must apply deferred strip restart`);
      assert.ok(internals.strips.mmode.key.includes('|rodero|'));
      assert.ok(core.mmodeStrip && core.mmodeStrip.traced > 0 && core.mmodeStrip.head > 0);
    } finally {
      core.dispose();
    }
  }
});
