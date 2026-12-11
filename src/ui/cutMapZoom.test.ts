import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { computeSectorMapping, pixelToPolar, type SectorMapping } from '@/simulator/renderer/scanConvert';
import { imageWindowOnMap, zoomWindowOutline } from './cutMap';

// the console's image (950×888 CSS px, 42 % of it in strip modes) and the navigator's map (295×215), 80° at 16 cm
const spec = { lines: 128, samples: 512, sectorRad: (80 * Math.PI) / 180, depthCm: 16, elevationSamples: 1, focusCm: 9 };
const IMAGE = { width: 950, height: 888 };
const STRIP = { width: 950, height: Math.round(888 * 0.42) };
const map = (invertLR = false) => computeSectorMapping({ ...spec, focusCm: 0 }, 295, 215, invertLR);
const image = (box: { width: number; height: number }, zoom: number, invertLR = false) =>
  computeSectorMapping(spec, box.width, box.height, invertLR, zoom);

/** Cartesian cm on the plane (lateral, axial) of a pixel: polar angles are unstable at the apex. */
const planeCm = (m: SectorMapping, x: number, y: number) => {
  const { rCm, thetaRad } = pixelToPolar(m, x, y);
  return { lat: rCm * Math.sin(thetaRad), ax: rCm * Math.cos(thetaRad) };
};

describe('the zoomed image window on the cut map', () => {
  for (const zoom of [1.5, 2])
    for (const [name, box] of [['2D', IMAGE], ['strip', STRIP]] as const)
      for (const [imgInv, mapInv] of [[false, false], [true, true], [true, false]])
        it(`maps the image corners to the same plane points (${zoom}x, ${name}, invert ${imgInv}/${mapInv})`, () => {
          const img = image(box, zoom, imgInv);
          const m = map(mapInv);
          const win = imageWindowOnMap(img, m);
          const corners = [[0, 0], [box.width, 0], [box.width, box.height], [0, box.height]] as const;
          corners.forEach(([x, y], i) => {
            const want = planeCm(img, x, y);
            const got = planeCm(m, win[i]!.x, win[i]!.y);
            assert.ok(Math.abs(got.lat - want.lat) < 0.05, `corner ${i} lateral ${got.lat} vs ${want.lat}`);
            assert.ok(Math.abs(got.ax - want.ax) < 0.05, `corner ${i} axial ${got.ax} vs ${want.ax}`);
          });
        });

  it('draws nothing at zoom 1: the image shows the whole sector', () => {
    assert.equal(zoomWindowOutline(image(IMAGE, 1), map()), null);
    assert.equal(zoomWindowOutline(image(STRIP, 1), map()), null);
    assert.equal(zoomWindowOutline(image(IMAGE, 1, true), map(true)), null);
  });

  it('keeps the probe on the map: the map is the full sector with its apex inside the panel', () => {
    const m = map();
    assert.ok(m.apexY >= 0 && m.apexY < 30, `apex at y=${m.apexY}`);
    assert.ok(m.apexY + spec.depthCm * m.pxPerCm <= m.height);
  });

  for (const [name, box] of [['2D', IMAGE], ['strip', STRIP]] as const)
    it(`outlines the zoomed window as a closed polygon inside both the sector and the window (2x, ${name})`, () => {
      const img = image(box, 2);
      const m = map();
      const outline = zoomWindowOutline(img, m);
      assert.ok(outline && outline.length >= 5, 'a closed outline');
      assert.deepEqual(outline[0], outline[outline.length - 1]);
      const win = imageWindowOnMap(img, m);
      const tol = 1e-6;
      for (const p of outline) {
        const { rCm, thetaRad } = pixelToPolar(m, p.x, p.y);
        assert.ok(rCm <= spec.depthCm + 0.01, `inside the depth (${rCm})`);
        assert.ok(Math.abs(thetaRad) <= spec.sectorRad / 2 + 1e-3 || rCm < 1e-6, `inside the sector (${thetaRad})`);
        assert.ok(p.x >= win[0]!.x - tol && p.x <= win[1]!.x + tol, 'inside the window laterally');
        assert.ok(p.y >= win[0]!.y - tol && p.y <= win[2]!.y + tol, 'inside the window in depth');
      }
      // the window starts below the apex and ends above the bottom of the sector: it marks a depth band
      const ys = outline.map((p) => p.y);
      assert.ok(Math.min(...ys) > m.apexY + 1);
      assert.ok(Math.max(...ys) < m.apexY + spec.depthCm * m.pxPerCm - 1);
    });
});
