import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import type { CaseDefinition } from '@/cases/schema';
import { makeAfTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor, spectralRange, SPECTRAL_BINS } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { autoMeasureMitralInflow } from './autoMeasureSpectral';
import { CwSite } from './outflowQuality';

function coreAtA4c(caseOrId: string | CaseDefinition) {
  const c = typeof caseOrId === 'string' ? loadCaseById(caseOrId) : caseOrId;
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
  const inp: SimInput = {
    ...baseInput(),
    probe: ctrl,
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 640, height: 480 },
  };
  const core = new SimulatorCore(c, inp);
  return { core, inp, truth: computeGroundTruth(c) };
}

describe('Restrictive Grade III sinus mitral A-wave recovery (hfref-severe-mr)', () => {
  it('detects the small sinus A wave and E/A >= 2.0 on hfref-severe-mr across 25/50/100 mm/s sweep speeds', () => {
    for (const sweepSpeedMmPerS of [25, 50, 100] as const) {
      const { core, inp, truth } = coreAtA4c('hfref-severe-mr');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        const pwInp: SimInput = {
          ...inp,
          modality: 'pw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: {
            ...spectralDefaultsFor('pw'),
            baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25,
            sweepSpeedMmPerS,
          },
        };
        core.setInput(pwInp);
        for (let i = 0; i < 47; i++) core.step(0.05);
        core.setInput({ ...pwInp, frozen: true });
        core.step(0.05);

        const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.ok(
          res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow',
          `hfref-severe-mr sweep ${sweepSpeedMmPerS}: expected ok mitral-inflow, got ${JSON.stringify(res)}`,
        );
        assert.notEqual(
          res.result.a,
          null,
          `hfref-severe-mr (sinus 88 bpm, sweep ${sweepSpeedMmPerS}) must recover restrictive A wave`,
        );
        const eAbs = Math.abs(res.result.e.velocityMps);
        const aAbs = Math.abs(res.result.a!.velocityMps);
        const eaRatio = eAbs / aAbs;
        assert.ok(
          eaRatio >= 2.0,
          `hfref-severe-mr (sweep ${sweepSpeedMmPerS}): expected restrictive E/A >= 2.0, got ${eaRatio.toFixed(2)} (E=${eAbs.toFixed(2)}, A=${aAbs.toFixed(2)}, truth=${(truth.mitral.ePeakMps / truth.mitral.aPeakMps!).toFixed(2)})`,
        );
        assert.ok(
          res.result.dt && res.result.dt.dtMs < 175,
          `hfref-severe-mr (sweep ${sweepSpeedMmPerS}): expected short restrictive DT, got ${res.result.dt?.dtMs.toFixed(0)} ms`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('continues to omit the A wave (a === null) in atrial fibrillation', () => {
    const { core, inp } = coreAtA4c(makeAfTestCase());
    try {
      for (let i = 0; i < 18; i++) core.step(0.05);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      const pwInp: SimInput = {
        ...inp,
        modality: 'pw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: {
          ...spectralDefaultsFor('pw'),
          scaleMps: 1.5,
          baselineShiftMps: 0.35,
        },
      };
      core.setInput(pwInp);
      for (let i = 0; i < 50; i++) core.step(0.05);
      core.setInput({ ...pwInp, frozen: true });
      core.step(0.05);

      const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
      assert.ok(
        res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow',
        `AF mitral-inflow should succeed, got ${JSON.stringify(res)}`,
      );
      assert.equal(res.result.a, null, 'Atrial fibrillation must continue returning a === null');
    } finally {
      core.dispose();
    }
  });

  it('resolves a subtle (+0.02 m/s prominence) restrictive sinus A wave while preserving AF, fused-wave, and AR guards', () => {
    const cols = 220;
    const phases = Float32Array.from({ length: cols }, (_, i) => i / cols);
    const times = Float64Array.from(phases, (p) => 1 + p);
    const beats = new Uint32Array(cols).fill(3);
    const settings = { ...spectralDefaultsFor('pw'), baselineShiftMps: 0.25 };
    const { vMax, vMin } = spectralRange(settings);
    const bump = (x: number, mu: number, sigma: number) =>
      Math.exp(-((x - mu) ** 2) / (2 * sigma ** 2));

    const sinusMarks = {
      ejectionStart: 0.08,
      ejectionEnd: 0.42,
      endSystole: 0.48,
      mitralOpen: 0.54,
      eEnd: 0.86,
      aStart: 0.82,
      aEnd: 0.99,
      hasAWave: true,
    };

    // Restrictive filling where E tail sits at ~0.39 m/s and a subtle sinus A wave crests ~0.415 m/s (~0.02 m/s prominence)
    const signal = new Float32Array(cols * SPECTRAL_BINS);
    for (let c = 0; c < cols; c++) {
      const p = phases[c]!;
      const vel =
        p < 0.52
          ? 0
          : 0.95 * bump(p, 0.62, 0.055) +
            0.39 * bump(p, 0.77, 0.055) +
            0.33 * bump(p, 0.90, 0.032);
      if (vel < 0.05) continue;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
        signal[c * SPECTRAL_BINS + b] = bump(v, vel, 0.028);
      }
    }

    const sinus = autoMeasureMitralInflow(
      signal,
      cols,
      cols,
      cols,
      phases,
      beats,
      times,
      settings,
      sinusMarks,
      'pw',
      signal,
    );
    assert.ok(sinus.ok && sinus.target === 'mitral-inflow', JSON.stringify(sinus));
    assert.notEqual(sinus.a, null, 'Subtle restrictive sinus A wave (> 0.015 m/s prominence) should be detected');
    assert.ok(
      Math.abs(sinus.e.velocityMps) / Math.abs(sinus.a!.velocityMps) >= 2.0,
      `Expected restrictive E/A >= 2.0, got ${(Math.abs(sinus.e.velocityMps) / Math.abs(sinus.a!.velocityMps)).toFixed(2)}`,
    );

    // Same signal under AF phase marks (no atrial contraction): A must stay null
    const afMarks = { ...sinusMarks, aStart: 0.99, hasAWave: false };
    const af = autoMeasureMitralInflow(
      signal,
      cols,
      cols,
      cols,
      phases,
      beats,
      times,
      settings,
      afMarks,
      'pw',
      signal,
    );
    assert.ok(af.ok && af.target === 'mitral-inflow', JSON.stringify(af));
    assert.equal(af.a, null, 'AF phase marks must keep A === null');

    // AR contamination in gate must still be rejected
    const origins = Array.from(phases, (p) => {
      const s = new Float32Array(CwSite.MitralOpenPhase + 1);
      if (p >= 0.45) s[CwSite.AorticRegurgitation + 1] = 0.35;
      return s;
    });
    const ar = autoMeasureMitralInflow(
      signal,
      cols,
      cols,
      cols,
      phases,
      beats,
      times,
      settings,
      sinusMarks,
      'pw',
      signal,
      origins,
    );
    assert.ok(!ar.ok && ar.reason === 'aortic-regurgitation', JSON.stringify(ar));

    // Single rising fused E+A wave must still be rejected as fused-waves
    const fusedSignal = new Float32Array(cols * SPECTRAL_BINS);
    for (let c = 0; c < cols; c++) {
      const vel = 0.88 * bump(phases[c]!, 0.86, 0.082);
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
        fusedSignal[c * SPECTRAL_BINS + b] = bump(v, vel, 0.032);
      }
    }
    const fused = autoMeasureMitralInflow(
      fusedSignal,
      cols,
      cols,
      cols,
      phases,
      beats,
      times,
      settings,
      { ...sinusMarks, mitralOpen: 0.69, aStart: 0.78, eEnd: 1.12 },
      'pw',
      fusedSignal,
    );
    assert.ok(!fused.ok && fused.reason === 'fused-waves', JSON.stringify(fused));
  });

  it('rejects speckle jitter on a slow decaying tail or plateau at 2.0 m/s scale without false A waves', () => {
    const cols = 220;
    const phases = Float32Array.from({ length: cols }, (_, i) => i / cols);
    const times = Float64Array.from(phases, (p) => 1 + p);
    const beats = new Uint32Array(cols).fill(4);
    const settings = { ...spectralDefaultsFor('pw'), scaleMps: 2.0, baselineShiftMps: 0.4 };
    const { vMax, vMin } = spectralRange(settings);
    const bin = (vMax - vMin) / SPECTRAL_BINS; // 0.015625 m/s -> 2 * bin = 0.03125 m/s
    const bump = (x: number, mu: number, sigma: number) =>
      Math.exp(-((x - mu) ** 2) / (2 * sigma ** 2));

    const sinusMarks = {
      ejectionStart: 0.08,
      ejectionEnd: 0.42,
      endSystole: 0.48,
      mitralOpen: 0.54,
      eEnd: 0.84,
      aStart: 0.82,
      aEnd: 0.99,
      hasAWave: true,
    };

    // Smoothly decaying E wave into a monotonic slow tail / plateau (~0.36 m/s) with 1-bin
    // speckle/quantization jitter (+bin on alternating columns) and isolated single-column
    // spikes (+0.05 m/s), but NO true atrial contraction wave.
    const signal = new Float32Array(cols * SPECTRAL_BINS);
    for (let c = 0; c < cols; c++) {
      const p = phases[c]!;
      let vel = 0;
      if (p >= 0.53 && p <= 0.96) {
        const base =
          p < 0.62
            ? 1.1 * bump(p, 0.62, 0.04)
            : 0.36 + 0.74 * Math.exp(-((p - 0.62) ** 2) / (2 * 0.055 ** 2));
        // 1-bin jitter across the late plateau + isolated single-column spikes that median3 + 2*bin must reject
        const jitter =
          p >= 0.80 ? (c % 2 === 0 ? bin : 0) + (c === 196 || c === 204 ? 0.05 : 0) : 0;
        vel = base + jitter;
      }
      if (vel < 0.05) continue;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
        signal[c * SPECTRAL_BINS + b] = bump(v, vel, 0.06);
      }
    }

    const res = autoMeasureMitralInflow(
      signal,
      cols,
      cols,
      cols,
      phases,
      beats,
      times,
      settings,
      sinusMarks,
      'pw',
      signal,
    );
    assert.ok(res.ok && res.target === 'mitral-inflow', JSON.stringify(res));
    assert.equal(
      res.a,
      null,
      `Speckle/1-bin jitter on a 2.0 m/s plateau must not trigger a false A wave, got ${JSON.stringify(res.a)}`,
    );
  });
});
