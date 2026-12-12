import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  COMPAT_MOUSE_WINDOW_MS,
  isCompatMouseEvent,
  isTouchLikePointer,
  TOUCH_HIT_RADIUS_CSS_PX,
  tapCount,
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

  it('counts a quick tap at the same place as a double tap, as the mouse detail', () => {
    assert.equal(tapCount({ t: 1000, x: 10, y: 10 }, null), 1);
    assert.equal(tapCount({ t: 1200, x: 20, y: 15 }, { t: 1000, x: 10, y: 10 }), 2);
    assert.equal(tapCount({ t: 1400, x: 10, y: 10 }, { t: 1000, x: 10, y: 10 }), 1, 'too slow');
    assert.equal(tapCount({ t: 1100, x: 60, y: 10 }, { t: 1000, x: 10, y: 10 }), 1, 'too far');
  });

  it('leaves the middle of a small colour box to move it, at a finger\'s grab', async () => {
    const { hitTestColorBoxHandle, colorBoxCornerPixels } = await import('./colorBoxHandles');
    const sector = { apexX: 200, apexY: 0, pxPerCm: 20, width: 400, height: 340, sectorRad: Math.PI / 2, depthCm: 16, invertLR: false };
    const box = { t0: -0.1, t1: 0.1, r0: 6, r1: 8 };
    const c = colorBoxCornerPixels(sector, box);
    const mid = { x: c.reduce((s, p) => s + p.x, 0) / 4, y: c.reduce((s, p) => s + p.y, 0) / 4 };
    assert.equal(hitTestColorBoxHandle(mid, sector, box, 24), null, 'the centre moves the box');
    assert.ok(hitTestColorBoxHandle({ x: c[0]!.x + 3, y: c[0]!.y + 3 }, sector, box, 24), 'a corner still grabs');
  });
});
