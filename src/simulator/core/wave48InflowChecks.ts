import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { baseInput } from './baseInput';
import { SimulatorCore } from './simulatorCore';

export function runInflowChecks() {
  for (const id of [
    'normal-excellent-window',
    'hfpef-concentric-lvh',
    'inferior-rwma',
    'aortic-stenosis-severe',
    'hocm-sam',
    'mvp-primary-mr',
    'pulmonary-hypertension-rv',
    'hfref-severe-mr',
    'aortic-regurgitation-severe',
  ]) {
    const c = loadCaseById(id);
    const core = new SimulatorCore(c, baseInput());
    try {
      const { heart, tables, thorax } = core.models;
      const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const input = baseInput({ probe, display: { width: 480, height: 380 } });
      core.setInput(input);
      core.step(0.05, false);
      const target = 'mitral-inflow';
      const aim = core.request({ kind: 'autoDopplerTarget', target });
      assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok, id);
      const { gateLengthCm, rCm, thetaRad, recommendedBaselineShiftMps } = aim.result;
      assert.equal(gateLengthCm, 0.25, id);
      const acquire = (cursorThetaRad: number) => {
        core.setInput({
          ...input,
          modality: 'pw',
          cursorThetaRad,
          gateDepthCm: rCm,
          spectral: {
            ...spectralDefaultsFor('pw'),
            gateLengthCm,
            baselineShiftMps: recommendedBaselineShiftMps ?? 0,
          },
        });
        for (let i = 0; i < 11; i++) core.step(0.1, false, { render2d: false });
        const result = core.request({ kind: 'autoMeasureStrip', target });
        assert.equal(result?.kind, 'autoMeasureStrip', id);
        return result.result;
      };
      const signal = acquire(thetaRad);
      assert.ok(
        signal.ok && signal.target === target && signal.a && signal.dt,
        id + ' ' + JSON.stringify(signal),
      );
      const ref = computeGroundTruth(c, tables, { heart }).mitral;
      const e = signal.e.velocityMps,
        a = signal.a.velocityMps;
      for (const [wave, value, expected] of [
        ['E', e, ref.ePeakMps],
        ['A', a, ref.aPeakMps],
        ['DT', signal.dt.dtMs, ref.decelerationTimeMs],
      ] as const) {
        assert.ok(Math.abs(value / expected - 1) <= 0.08, `${id} ${wave} ${value} vs ${expected}`);
      }
      assert.equal(e < a, ref.ePeakMps < ref.aPeakMps, id + ' E/A');
      if (id === 'aortic-regurgitation-severe') {
        // Move the same gate toward the central AR plume and reacquire.
        const mixed = acquire(0);
        assert.ok(!mixed.ok && mixed.reason === 'aortic-regurgitation', JSON.stringify(mixed));
      }
    } finally {
      core.dispose();
    }
  }
}
