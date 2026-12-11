import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { frameBus } from '@/app/frameBus';
import { useSimStore } from '@/app/store';
import type { SimRequest, SimResponse } from '@/simulator/core/protocol';
import { autoOptimizeSpectralScale, autoSpectralGainDb } from './spectralAutoOpt';

describe('spectral Auto (O key / Auto-Escala) gain reset', () => {
  it('resets a spectral gain more than 6 dB off to 0 dB and keeps a small offset', () => {
    assert.equal(autoSpectralGainDb(-18), 0);
    assert.equal(autoSpectralGainDb(18), 0);
    assert.equal(autoSpectralGainDb(-8), 0);
    assert.equal(autoSpectralGainDb(-4), -4);
    assert.equal(autoSpectralGainDb(6), 6);
    assert.equal(autoSpectralGainDb(-6), -6);
    assert.equal(autoSpectralGainDb(0), 0);
  });

  it('applies the gain with the scale only when Auto finds a scale on the strip', async (t) => {
    let setup: Extract<SimResponse, { kind: 'autoStripScale' }>['setup'] = null;
    t.mock.method(frameBus, 'request', async (req: SimRequest) =>
      req.kind === 'autoStripScale' ? { kind: req.kind, setup } : null,
    );
    const sim = useSimStore.getState();
    sim.setModality('cw');
    assert.equal(useSimStore.getState().modality, 'cw');
    const run = async (gainDb: number) => {
      useSimStore.getState().setSpectral({ gainDb, baselineShiftMps: 0 });
      const applied = await autoOptimizeSpectralScale();
      return { applied, spectral: useSimStore.getState().spectral };
    };

    // nothing found on the strip: Auto changes nothing, the gain included
    const none = await run(-18);
    assert.equal(none.applied, false);
    assert.equal(none.spectral.gainDb, -18);

    setup = { scaleMps: 5, baselineShiftMps: -1, frequencyMHz: 2, fits: true, currentFits: false };
    const low = await run(-18);
    assert.equal(low.applied, true);
    assert.equal(low.spectral.gainDb, 0);
    assert.equal(low.spectral.scaleMps, 5);
    assert.equal(low.spectral.baselineShiftMps, -1);

    const fine = await run(-4);
    assert.equal(fine.applied, true);
    assert.equal(fine.spectral.gainDb, -4);
    sim.setModality('2d');
  });
});
