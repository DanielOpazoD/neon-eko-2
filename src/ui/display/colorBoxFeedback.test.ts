import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { pixelToPolar } from '@/simulator/renderer/scanConvert';
import { tintGrayByte, type TintMapId } from '@/simulator/renderer/postprocess/tintMap';
import { colorBoxCheck, ColorBoxMonitor, expandedColorBox, LateralColorFraming, readColorBoxRaster, visibleBoxContacts } from './colorBoxFeedback';

const box = {
  ...DEFAULT_COLOR,
  boxRMinCm: 3.5,
  boxRMaxCm: 14.8,
  boxThetaMinRad: -0.46,
  boxThetaMaxRad: 0.38,
};
const sector = {
  width: 240,
  height: 210,
  apexX: 120,
  apexY: 4,
  pxPerCm: 11,
  depthCm: 18,
  sectorRad: 1.74,
  invertLR: false,
};
function raster(paint: (r: number, t: number) => boolean, tint: TintMapId = 'gray') {
  const data = new Uint8ClampedArray(sector.width * sector.height * 4);
  const rgb: [number, number, number] = [0, 0, 0];
  for (let y = 0; y < sector.height; y++)
    for (let x = 0; x < sector.width; x++) {
      const { rCm, thetaRad } = pixelToPolar(sector, x + 0.5, y + 0.5);
      tintGrayByte((x + y) % 256, tint, rgb);
      data.set(paint(rCm, thetaRad) ? [0, 75, 200] : rgb, (y * sector.width + x) * 4);
    }
  return { data, width: sector.width, height: sector.height };
}
test('only a continuous patch reaching the displayed box counts, independently of the B tint', () => {
  for (const tint of ['gray', 'cool-blue', 'sepia', 'amber'] as const) {
    assert.equal(
      visibleBoxContacts(
        raster(() => false, tint),
        sector,
        box,
        tint,
      ),
      0,
    );
    assert.equal(
      visibleBoxContacts(
        raster((r, t) => r > 14 && r <= 14.8 && Math.abs(t) < 0.05, tint),
        sector,
        box,
        tint,
      ),
      1,
    );
  }
  assert.equal(
    visibleBoxContacts(
      raster((r, t) => r > 14.72 && r <= 14.8 && Math.abs(t) < 0.05),
      sector,
      box,
    ),
    0,
  );
  assert.equal(
    visibleBoxContacts(
      raster((r, t) => r > 6 && r < 9 && t > 0.25 && t <= 0.38),
      sector,
      box,
    ),
    8,
  );
  assert.equal(
    visibleBoxContacts(
      raster((r, t) => r >= 3.5 && r < 4.5 && Math.abs(t) < 0.18),
      sector,
      box,
    ),
    2,
  );
  assert.equal(
    visibleBoxContacts(
      raster((r, t) => r > 6 && r < 9 && t >= -0.46 && t < -0.35),
      sector,
      box,
    ),
    4,
  );
});
test('requires distinct color acquisitions, carries through diastole and forgets a change of pose or box', () => {
  const m = new ColorBoxMonitor();
  assert.equal(
    m.observe('a', 1, 1, () => 1),
    0,
  );
  assert.equal(
    m.observe('a', 1, 1, () => {
      throw Error('B-mode repeat');
    }),
    0,
  );
  assert.equal(
    m.observe('a', 1.8, 1, () => 1),
    1,
  );
  assert.equal(
    m.observe('a', 2.3, 1, () => 0),
    1,
  );
  assert.equal(
    m.observe('a', 4, 1, () => 0),
    0,
  );
  assert.equal(
    m.observe('b', 4.1, 1, () => 1),
    0,
  );
});
test('the proposed change opens only the contacted edges and keeps the effective Nyquist', () => {
  assert.deepEqual(expandedColorBox(1, box, sector, 2.5), { boxRMaxCm: 15.8 });
  assert.equal(expandedColorBox(1, { ...box, boxRMaxCm: 15.8 }, sector, 2.5), null);
  assert.deepEqual(expandedColorBox(1, box, { ...sector, depthCm: 15 }, 2.5), { boxRMaxCm: 15 });
  assert.deepEqual(expandedColorBox(6, box, sector, 2.5), {
    boxRMinCm: 2.5,
    boxThetaMinRad: box.boxThetaMinRad - 0.1,
  });
});

test('lateral framing uses a whole beat and keeps opposite-side flow seen in another phase', () => {
  const fixed = { ...box, boxThetaMinRad: -0.29, boxThetaMaxRad: 0.29 };
  const early = readColorBoxRaster(raster((r, t) => r > 6 && r < 9 && t > 0.13 && t < 0.22), sector, fixed);
  const jet = readColorBoxRaster(raster((r, t) => r > 6 && r < 9 && t > -0.30 && t < -0.03), sector, fixed);
  assert.equal(early.edges, 0);
  assert.equal(jet.edges, 4);
  const fit = new LateralColorFraming();
  assert.equal(fit.observe('PLAX', 0, 0.8, early, 0, fixed, sector.sectorRad), null);
  assert.equal(fit.observe('PLAX', 0.3, 0.8, jet, 4, fixed, sector.sectorRad), null);
  const result = fit.observe('PLAX', 0.9, 0.8, jet, 4, fixed, sector.sectorRad);
  assert.ok(result && result.boxThetaMinRad < -0.46 && result.boxThetaMaxRad >= 0.22);
  assert.equal(fit.observe('PLAX', 1, 0.8, jet, 4, result, sector.sectorRad), null);
  assert.equal(fit.observe('new plane', 2, 0.8, jet, 4, fixed, sector.sectorRad), null);
  const moved = fit.observe('new plane', 3, 0.8, jet, 4, fixed, sector.sectorRad);
  assert.ok(moved);
  assert.ok(Math.abs(moved.boxThetaMaxRad - moved.boxThetaMinRad - 0.58) < 1e-9);
  assert.equal(fit.observe('new plane', 0.2, 0.8, jet, 4, fixed, sector.sectorRad), null);
});

test('the canvas is read only when the box check can be used: a placed box, or a live PLAX preset box that refits', () => {
  const preset = { colorBoxCustom: false, presetAnim: null, reviewMode: false, targetViewId: 'a4c' };
  const placed = { ...preset, colorBoxCustom: true };
  // a placed box: the notice is read live and frozen, but never refits
  assert.deepEqual(colorBoxCheck(placed, false, 'a4c'), { refit: false, read: true });
  assert.deepEqual(colorBoxCheck(placed, true, 'plax'), { refit: false, read: true });
  // a preset box refits in PLAX, by target or by the analysed view, only live
  assert.deepEqual(colorBoxCheck(preset, false, 'plax'), { refit: true, read: true });
  assert.deepEqual(colorBoxCheck({ ...preset, targetViewId: 'plax' }, false, 'a4c'), { refit: true, read: true });
  assert.equal(colorBoxCheck(preset, true, 'plax').read, false);
  // elsewhere, during a preset animation or in review the preset box's answer is discarded
  assert.deepEqual(colorBoxCheck(preset, false, 'a4c'), { refit: false, read: false });
  assert.deepEqual(colorBoxCheck(preset, false, undefined), { refit: false, read: false });
  assert.deepEqual(colorBoxCheck({ ...preset, presetAnim: {} }, false, 'plax'), { refit: false, read: false });
  assert.deepEqual(colorBoxCheck({ ...preset, reviewMode: true }, false, 'plax'), { refit: false, read: false });
});
