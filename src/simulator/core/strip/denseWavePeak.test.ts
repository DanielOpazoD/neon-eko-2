import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { denseWaveRim } from './denseWavePeak';

describe('denseWaveRim Rayleigh speckle resilience in TDI', () => {
  const settings = spectralDefaultsFor('tdi');
  const { vMin, vMax } = spectralRange(settings);
  const dv = (vMax - vMin) / SPECTRAL_BINS;
  const binOf = (v: number) => Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.floor((vMax - v) / dv)));
  const velOf = (b: number) => vMax - (b + 0.5) * dv;

  it('recovers the dense tissue band when a Rayleigh speckle dip hits mode (both outer and baseline crestBin)', () => {
    for (const sign of [-1, 1] as const) {
      const step = sign > 0 ? -1 : 1;
      const mode = binOf(sign * 0.11);
      const signal = new Float32Array(SPECTRAL_BINS);
      // Dense band: mode-2..mode+2 above floor = power / sqrt(2) ≈ 0.636 (power = 0.90)
      signal[mode] = 0.9;
      signal[mode - step] = 0.78;
      signal[mode - 2 * step] = 0.7;
      signal[mode + step] = 0.8;
      signal[mode + 2 * step] = 0.68;
      // Low-power skirt outside floor (must never be entered even if bright in display)
      signal[mode + 3 * step] = 0.35;
      signal[mode + 4 * step] = 0.25;

      // Case A: Rayleigh speckle dip at mode, brightest bin on the outer side (mode + step)
      const dispOuter = new Float32Array(SPECTRAL_BINS);
      dispOuter[mode - 2 * step] = 0.72;
      dispOuter[mode - step] = 0.75;
      dispOuter[mode] = 0.18; // deep stochastic dip -> smoothed intensity(mode) < 0.82 * crest
      dispOuter[mode + step] = 0.96;
      dispOuter[mode + 2 * step] = 0.94;
      dispOuter[mode + 3 * step] = 0.95; // bright skirt outside floor
      dispOuter[mode + 4 * step] = 0.95;

      const rimOuter = denseWaveRim(signal, dispOuter, 0, 0, settings, sign, true);
      assert.equal(rimOuter.length, 1);
      assert.equal(
        Math.sign(rimOuter[0]!),
        sign,
        `outer crestBin dip (sign=${sign}) must not collapse column to 0`,
      );
      const expectedOuter = Math.abs(velOf(mode + 2 * step));
      assert.ok(
        Math.abs(Math.abs(rimOuter[0]!) - expectedOuter) <= 1e-6,
        `outer crestBin rim ${rimOuter[0]!.toFixed(4)} should stop at floor edge ${expectedOuter.toFixed(4)} (never skirt)`,
      );

      // Case B: Rayleigh speckle dip at mode, brightest bin on baseline side (mode - step), bright outer bin at mode + step
      const dispBase = new Float32Array(SPECTRAL_BINS);
      dispBase[mode - 2 * step] = 0.92;
      dispBase[mode - step] = 0.96;
      dispBase[mode] = 0.15; // 1-bin speckle dip inside col >= floor
      dispBase[mode + step] = 0.92;
      dispBase[mode + 2 * step] = 0.88;
      dispBase[mode + 3 * step] = 0.95; // skirt outside floor

      const rimBase = denseWaveRim(signal, dispBase, 0, 0, settings, sign, true);
      assert.equal(
        Math.sign(rimBase[0]!),
        sign,
        `baseline crestBin dip (sign=${sign}) must bridge 1-bin dip inside floor instead of returning 0`,
      );
      assert.ok(
        Math.abs(rimBase[0]!) >= Math.abs(velOf(mode - step)) - 1e-6 &&
          Math.abs(rimBase[0]!) <= Math.abs(velOf(mode + 2 * step)) + 1e-6,
        `baseline crestBin rim ${rimBase[0]!.toFixed(4)} must stay within dense band [${Math.abs(velOf(mode - step)).toFixed(4)}, ${Math.abs(velOf(mode + 2 * step)).toFixed(4)}]`,
      );
    }
  });

  it('preserves the absolute crest >= 0.28 floor against pure noise / dim tissue columns', () => {
    const mode = binOf(-0.11);
    const signal = new Float32Array(SPECTRAL_BINS);
    for (let d = -2; d <= 2; d++) signal[mode + d] = 0.85 - Math.abs(d) * 0.05;
    signal[mode + 3] = 0.2; // outside floor

    // Dim display inside the dense band (crest = 0.22 < 0.28), even with bright noise outside floor
    const display = new Float32Array(SPECTRAL_BINS);
    for (let d = -2; d <= 3; d++) display[mode + d] = 0.22;
    display[mode + 4] = 0.95;
    display[mode + 5] = 0.95;

    const rim = denseWaveRim(signal, display, 0, 0, settings, -1, true);
    assert.equal(rim[0], 0, `dim column with crest < 0.28 must return 0, got ${rim[0]}`);
  });

  it('measures pericardial-effusion-tamponade TDI septal and lateral e′ within ±12% of truth across low, medium, and high tiers', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');

    for (const quality of ['low', 'medium', 'high'] as const) {
      const init: SimInput = {
        ...baseInput(),
        modality: '2d',
        quality,
        rendererBackend: 'procedural',
        display: { width: 480, height: 380 },
      };
      const core = new SimulatorCore(c, init);
      try {
        const truth = core.truth;
        const { heart, thorax } = core.models;
        const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
        const inp: SimInput = { ...init, probe: ctrl };
        core.setInput(inp);
        core.step(0.05, false);

        const targets = (['tdi-septal', 'tdi-lateral'] as const).map((target) => {
          const tgt = core.request({ kind: 'autoDopplerTarget', target });
          assert.ok(
            tgt?.kind === 'autoDopplerTarget' && tgt.result.ok,
            `${quality} ${target} target failed: ${JSON.stringify(tgt)}`,
          );
          return { target, thetaRad: tgt.result.thetaRad, rCm: tgt.result.rCm };
        });

        for (let idx = 0; idx < targets.length; idx++) {
          const { target, thetaRad, rCm } = targets[idx]!;
          if (idx > 0) core.setInput({ ...inp, quality: 'low', modality: '2d', frozen: false });
          const tdiInp: SimInput = {
            ...inp,
            quality: 'low',
            modality: 'tdi',
            cursorThetaRad: thetaRad,
            gateDepthCm: rCm,
            spectral: { ...spectralDefaultsFor('tdi'), sweepSpeedMmPerS: 100 },
          };
          core.setInput(tdiInp);
          for (let i = 0; i < 22; i++) core.step(0.10, false, { render2d: false });
          core.step(0.10, true);
          core.setInput({ ...tdiInp, frozen: true });
          core.step(0.05);

          const res = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
          assert.ok(
            res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tdi-e-prime',
            `${quality} ${target} autoMeasureStrip failed: ${JSON.stringify(res)}`,
          );
          const measuredCmps = Math.abs(res.result.ePrime.velocityMps) * 100;
          const truthCmps =
            target === 'tdi-septal' ? truth.mitral.ePrimeSeptalCmps : truth.mitral.ePrimeLateralCmps;
          const relErr = Math.abs(measuredCmps / truthCmps - 1);
          assert.ok(
            relErr <= 0.12,
            `${quality} ${target}: measured ${measuredCmps.toFixed(2)} cm/s vs truth ${truthCmps.toFixed(2)} cm/s (${(relErr * 100).toFixed(1)}%)`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });
});
