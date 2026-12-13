import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { dialRotationAt } from './RotationDial';

describe('dialRotationAt', () => {
  it('ignores a press on the value in the hub, out to the ends of a long value', () => {
    assert.equal(dialRotationAt(-7.3, 0, 127), null);
    assert.equal(dialRotationAt(0, 0, 127), null);
    assert.equal(dialRotationAt(19, 0, 127), null);
    assert.equal(dialRotationAt(-12, 10, 127), null);
    // the '-' and the raised '°' of «-135°» reach about 21 units out
    assert.equal(dialRotationAt(-21, 1, -135), null);
    assert.equal(dialRotationAt(21.5, -8, -135), null);
  });
  it('reads the ring and the knob as before', () => {
    assert.equal(dialRotationAt(0, -28, 0), 45);
    assert.equal(dialRotationAt(28, 0, 0), 135);
    assert.equal(dialRotationAt(-28, 0, 0), -45);
    assert.equal(dialRotationAt(0, 28, 0), -135);
    // the knob's inner edge (R − 7 = 21) still counts
    assert.equal(dialRotationAt(-21 / Math.SQRT2, -21 / Math.SQRT2, 0), 0);
  });
  it('checks the knob first, where it overlaps the value box', () => {
    // the knob at 135° sits at (28, 0): its inner edge at (21.5, 0) lies in the value box but still drags
    assert.equal(dialRotationAt(21.5, 0, 135), 135);
    assert.equal(dialRotationAt(21.5, 0, 0), null);
  });
});
