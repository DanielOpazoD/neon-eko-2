import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { acquisitionFrameRate, cadenceHz, formingCadenceSpec } from './frameRate';
import { DEFAULT_ACQUISITION, polarSpecFor } from './types';

describe('HD zoom and the formed-frame cadence', () => {
  const zoomed = { ...DEFAULT_ACQUISITION, zoom: 2 };
  const acq = acquisitionFrameRate(DEFAULT_ACQUISITION);

  it('leaves the HUD frame rate alone', () => {
    assert.equal(acquisitionFrameRate(zoomed), acq);
  });

  it('keeps the cadence of the full sector when the GPU forms the frame', () => {
    const plain = cadenceHz(formingCadenceSpec(DEFAULT_ACQUISITION, 'high', true), acq);
    const zoom2 = cadenceHz(formingCadenceSpec(zoomed, 'high', true), acq);
    assert.equal(zoom2, plain);
    assert.ok(Math.abs(zoom2 - 27.3) < 0.1, `high tier at zoom 2: ${zoom2.toFixed(1)} Hz`);
  });

  it('still charges the zoomed lines on the CPU tracer', () => {
    const zoom2 = cadenceHz(formingCadenceSpec(zoomed, 'medium', false), acq);
    assert.equal(zoom2, cadenceHz(polarSpecFor(zoomed, 'medium'), acq));
    assert.ok(Math.abs(zoom2 - 26.3) < 0.1, `medium tier at zoom 2: ${zoom2.toFixed(1)} Hz`);
  });

  it('forms the zoomed frame with the extra lines on the GPU too', () => {
    assert.ok(polarSpecFor(zoomed, 'high').lines > formingCadenceSpec(zoomed, 'high', true).lines);
  });
});
