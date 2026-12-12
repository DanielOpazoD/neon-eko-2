import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  COMPAT_MOUSE_WINDOW_MS,
  isCompatMouseEvent,
  isTouchLikePointer,
  TOUCH_HIT_RADIUS_CSS_PX,
  touchHitRadiusPx,
} from './pointerInput';

describe('touch and pen on the image', () => {
  it('routes touch and pen to the pointer path and leaves the mouse on its handlers', () => {
    assert.equal(isTouchLikePointer('touch'), true);
    assert.equal(isTouchLikePointer('pen'), true);
    assert.equal(isTouchLikePointer('mouse'), false);
    // an unknown type keeps the legacy path, which compatibility mouse events still reach
    assert.equal(isTouchLikePointer(''), false);
  });

  it('widens the grab radius for a finger or a pen only', () => {
    assert.equal(touchHitRadiusPx('mouse', 1), undefined);
    assert.equal(touchHitRadiusPx('touch', 1), TOUCH_HIT_RADIUS_CSS_PX);
    assert.equal(touchHitRadiusPx('pen', 1), TOUCH_HIT_RADIUS_CSS_PX);
    // more than the mouse radii (11 px vertex, 12 px colour-box corner)
    assert.ok(TOUCH_HIT_RADIUS_CSS_PX >= 2 * 11);
    // in frame px: a 1272 px box draws a 1024 px frame
    assert.ok(Math.abs(touchHitRadiusPx('touch', 1024 / 1272)! - 24 * (1024 / 1272)) < 1e-9);
    assert.equal(touchHitRadiusPx('touch', 0), TOUCH_HIT_RADIUS_CSS_PX);
  });

  it('drops the compatibility mouse copy of a handled tap', () => {
    assert.equal(isCompatMouseEvent(1000, null), false);
    assert.equal(isCompatMouseEvent(1000, 1000), true);
    assert.equal(isCompatMouseEvent(1000 + COMPAT_MOUSE_WINDOW_MS - 1, 1000), true);
    assert.equal(isCompatMouseEvent(1000 + COMPAT_MOUSE_WINDOW_MS, 1000), false);
    assert.equal(isCompatMouseEvent(900, 1000), false);
  });
});
