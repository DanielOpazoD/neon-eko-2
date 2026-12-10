import assert from 'node:assert/strict';
import { it } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import { showsAorticOutflow } from './simpsonPlane';

it('requires a resolved, continuous section from the LV through the LVOT to the aortic root', () => {
  for (const scale of [1, 2]) {
    const spec = { lines: 32 * scale, samples: 64 * scale, depthCm: 16, sectorRad: 1.4 };
    const slice = new Uint8Array(spec.lines * spec.samples);
    const paint = (id: Structure, from: number, to: number, width = 4) => {
      for (let l = 12 * scale; l < (12 + width) * scale; l++)
        slice.fill(id, l * spec.samples + from * scale, l * spec.samples + to * scale);
    };
    paint(Structure.LvCavity, 16, 29);
    paint(Structure.Lvot, 29, 33);
    paint(Structure.AorticValve, 33, 34);
    paint(Structure.AorticRoot, 34, 42);
    assert.equal(showsAorticOutflow(slice, spec), true);
    paint(Structure.LvWallSeptal, 33, 34);
    assert.equal(showsAorticOutflow(slice, spec), false, 'disconnected root');
    paint(Structure.AorticValve, 33, 34);
    paint(Structure.LaAppendage, 16, 29);
    assert.equal(showsAorticOutflow(slice, spec), false, 'tract does not meet LV blood');
    paint(Structure.LvCavity, 16, 33);
    paint(Structure.Lvot, 32, 33, 1);
    assert.equal(showsAorticOutflow(slice, spec), false, 'tangential tract beside a root');
    paint(Structure.Lvot, 29, 33);
    paint(Structure.DescendingAorta, 34, 42);
    assert.equal(showsAorticOutflow(slice, spec), false, 'another vessel');
  }
});
