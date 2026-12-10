import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import { labelsOnCurrentSection } from './cutMap';

test('stabilized labels stay on the actual structure in each frame', () => {
  const width = 41;
  const height = 40;
  const lut = Int32Array.from({ length: width * height }, (_, i) => i);
  const ids = new Uint8Array(lut.length).fill(Structure.LaCavity);
  const fixed = { id: Structure.MitralAnterior, text: 'VM ant', x: 20, y: 19 };
  const measure = () => ({ w: 12, h: 10 });
  const place = () => labelsOnCurrentSection([fixed], lut, ids, width, 9, measure);
  assert.deepEqual(place(), [], 'a leaflet outside the plane should not be named in the atrium');

  ids[fixed.y * width + fixed.x + 4] = fixed.id;
  assert.deepEqual(place(), [{ ...fixed, x: fixed.x + 4 }]);

  ids[fixed.y * width + fixed.x] = fixed.id;
  assert.deepEqual(place(), [fixed], 'a valid stable location remains fixed');

  ids.fill(Structure.LaCavity);
  ids[3 * width + fixed.x] = fixed.id;
  assert.deepEqual(place(), [], 'the label cannot be displaced outside its own structure');
});
