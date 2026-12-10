import test from 'node:test';
import assert from 'node:assert/strict';
import { venaContractaPlacement } from './mitralVenaContracta';
test('vena contracta requires the visible systolic neck and a transverse caliper', () => {
  const n = { x: 80, y: 60, dx: 0, dy: 1 },
    a = { x: 75, y: 60 },
    b = { x: 85, y: 60 };
  assert.equal(venaContractaPlacement(n, a, b, 20), 'ok');
  assert.equal(venaContractaPlacement(null, a, b, 20), 'unseen');
  assert.equal(venaContractaPlacement(n, { x: 80, y: 55 }, { x: 80, y: 65 }, 20), 'angle');
  for (const y of [40, 84])
    assert.equal(venaContractaPlacement(n, { x: 75, y }, { x: 85, y }, 20), 'site');
});
