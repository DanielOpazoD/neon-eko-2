import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { dialRotationAt } from './RotationDial';

describe('dialRotationAt', () => {
  it('ignores a press on the value in the hub', () => {
    assert.equal(dialRotationAt(-7.3, 0), null);
    assert.equal(dialRotationAt(0, 0), null);
    assert.equal(dialRotationAt(19, 0), null);
    assert.equal(dialRotationAt(-12, 10), null);
  });
  it('reads the ring and the knob as before', () => {
    assert.equal(dialRotationAt(0, -28), 45);
    assert.equal(dialRotationAt(28, 0), 135);
    assert.equal(dialRotationAt(-28, 0), -45);
    assert.equal(dialRotationAt(0, 28), -135);
    // the knob's inner edge (R − 7 = 21) still counts
    assert.equal(dialRotationAt(-21 / Math.SQRT2, -21 / Math.SQRT2), 0);
  });
});
