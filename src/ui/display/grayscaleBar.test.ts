import test from 'node:test';
import assert from 'node:assert/strict';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import {
  computeGrayscaleBarGeometry,
  evaluateGrayMap,
  sampleGrayscaleRamp,
} from './grayscaleBar';

const SPEC: PolarFrameSpec = {
  lines: 128,
  samples: 256,
  sectorRad: Math.PI / 2,
  depthCm: 16,
  focusCm: 8,
  elevationSamples: 1,
};

test('evaluateGrayMap maps [0, 1] monotonically to [0, 255] across all clinical gray curves', () => {
  const maps = ['clinical', 's-curve', 'high-contrast', 'linear'] as const;
  for (const gm of maps) {
    assert.ok(Math.abs(evaluateGrayMap(0, gm) - 0) < 1e-6, `${gm} black point`);
    assert.ok(Math.abs(evaluateGrayMap(1, gm) - 255) < 1e-6, `${gm} white point`);
    let prev = -1;
    for (let i = 0; i <= 32; i++) {
      const val = evaluateGrayMap(i / 32, gm);
      assert.ok(val >= prev - 1e-9, `${gm} non-monotonic at step ${i}`);
      prev = val;
    }
  }
  // Clinical curve is convex (expands highlights, darker mid-tone than linear)
  assert.ok(evaluateGrayMap(0.5, 'clinical') < evaluateGrayMap(0.5, 'linear'));
  // High-contrast gamma > 1 is darker at 0.5 than linear
  assert.ok(evaluateGrayMap(0.5, 'high-contrast') < evaluateGrayMap(0.5, 'linear'));
});

test('sampleGrayscaleRamp reflects tint maps and stays monotonically non-decreasing in luminance', () => {
  const tints = ['gray', 'cool-blue', 'sepia', 'amber'] as const;
  for (const tint of tints) {
    const ramp = sampleGrayscaleRamp(32, 'clinical', tint);
    assert.equal(ramp.length, 32);
    assert.deepEqual(ramp[0], [0, 0, 0]);
    let prevLum = -1;
    for (const [r, g, b] of ramp) {
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      assert.ok(lum >= prevLum - 1, `${tint} luminance dropped`);
      prevLum = lum;
    }
  }
  // Cool-blue mid-tone has more blue than red; sepia/amber have more red than blue
  const coolMid = sampleGrayscaleRamp(17, 'linear', 'cool-blue')[8]!;
  const sepiaMid = sampleGrayscaleRamp(17, 'linear', 'sepia')[8]!;
  assert.ok(coolMid[2] > coolMid[0], 'cool-blue should favor blue channel');
  assert.ok(sepiaMid[0] > sepiaMid[2], 'sepia should favor red channel');
});

test('computeGrayscaleBarGeometry hides on compact frames or active TGC and fits desktop 2D viewports', () => {
  const mDesktop = computeSectorMapping(SPEC, 792, 790, false, 1);
  const gDesktop = computeGrayscaleBarGeometry(mDesktop, 792, 790, false, 70);
  assert.equal(gDesktop.visible, true);
  assert.equal(gDesktop.drLabel, '70 dB');
  assert.ok(gDesktop.by >= 88, 'clears top-left telemetry HUD');
  assert.ok(gDesktop.by + gDesktop.bh < 790 - 50, 'clears bottom ECG band');

  // Hidden when TGC curve is active on the left edge
  assert.equal(computeGrayscaleBarGeometry(mDesktop, 792, 790, true, 70).visible, false);

  // Hidden on compact strip sectors or small viewports
  const mCompact = computeSectorMapping(SPEC, 320, 240, false, 1);
  assert.equal(computeGrayscaleBarGeometry(mCompact, 320, 240, false, 70).visible, false);
});
