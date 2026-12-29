import assert from 'node:assert/strict';
import { evaluateCapture } from '@/app/measurementCapture';
import { visibleMitralNeck, type MitralNeck } from '../measurements/mitralVenaContracta';
import { getMeasurementSpec } from '../measurements/protocol';
import type { SimOutput } from './protocol';
import { renderColorView, W } from './renderColorView.testSupport';

// Measure the displayed RGB, not the model velocity or the estimated orifice.
// Use three parallel cuts 1.5–2.5 mm beyond coaptation to limit raster jitter.
function colorWidthCm(rgba: Uint8ClampedArray, ppc: number, n: MitralNeck): number {
  const widths = [-0.05, 0, 0.05].map(s => {
    const colored = (t: number) => {
      const x = Math.round(n.x + ppc * (s * n.dx - t * n.dy));
      const y = Math.round(n.y + ppc * (s * n.dy + t * n.dx));
      const p = 4 * (W * y + x);
      const r = rgba[p]!, g = rgba[p + 1]!, b = rgba[p + 2]!;
      return Math.max(r, g, b) - Math.min(r, g, b) >= 15;
    };
    if (!colored(0)) return 0;
    let width = 0.01;
    for (const side of [-1, 1]) {
      for (let i = 1; i <= 100 && colored(side * i / 100); i++) width += 0.01;
    }
    return width;
  });
  return widths.sort((a, b) => a - b)[1]!;
}

export function assertMitralColorCalibration() {
  const mvp = 'mvp-primary-mr';
  for (const [id, view, phase, focus] of [
    [mvp, 'plax', 0.30, false],
    [mvp, 'plax', 0.348, false],
    [mvp, 'a3c', 0.30, false],
    [mvp, 'a4c', 0.30, false],
    ['hfref-severe-mr', 'a4c', 0.30, false],
    ['hfref-severe-mr', 'a4c', 0.30, true],
    ['hocm-sam', 'a4c', 0.38, false],
  ] as const) {
    const { hp, frame, beam, scene, flow, spec, vel, color, sector, rgba, checkDeferredBox } =
      renderColorView(id, view, phase, undefined, focus);
    const f = { spec, beam, scene, flow, structure: frame.structure, colorVel: vel };
    const neck = visibleMitralNeck(f, sector, color);
    const tag = [id, view, phase, focus ? 'focused' : 'canonical'].join(' ');
    assert.ok(neck, tag);
    assert.equal(visibleMitralNeck({ ...f, colorVel: null }, sector, color), null);
    assert.equal(visibleMitralNeck(f, sector, { ...color, boxRMaxCm: 1 }), null);
    const ppc = sector.pxPerCm;
    const width = colorWidthCm(rgba, ppc, neck);
    const expected = 2 * Math.sqrt(hp.state.mrEffectiveAreaCm2! / Math.PI);
    checkDeferredBox();
    // A leaflet intersects the projected neck in the dilated canonical A4C.
    // Limit blooming even there. Measure both flanks on the centred cut.
    assert.ok(width <= 1.2 * expected, `${tag} ${width} vs ${expected} cm`);
    if (id !== 'hfref-severe-mr' || focus)
      assert.ok(width >= 0.8 * expected, `${tag} ${width} vs ${expected} cm`);
    if (view !== 'plax') continue;
    assert.ok(width >= 0.65, `${tag} ${width} cm`);
    if (phase !== 0.30) continue;
    const hud: Pick<SimOutput, 'phase' | 'polar' | 'sector' | 'structure' | 'view' | 'mitralNeck' | 'gate'> = {
      phase, polar: spec, sector: { ...sector, x: 0, y: 0 }, structure: frame.structure,
      view: { bestViewId: view, score: 98 } as SimOutput['view'], mitralNeck: neck, gate: null,
    };
    const o = { x: neck.x - neck.dx * ppc * 0.2, y: neck.y - neck.dy * ppc * 0.2 };
    const bx = sector.apexX - o.x, by = sector.apexY - o.y;
    for (const cm of [0.96, 1.02]) {
      const k = cm * ppc / Math.hypot(bx, by);
      const end = { x: o.x + k * bx, y: o.y + k * by };
      for (const segment of [[o, end], [end, o]] as const) {
        const result = evaluateCapture(getMeasurementSpec('mr-pisa-radius'), hud as SimOutput, 'color', null,
          { segment: [...segment] });
        assert.equal(result?.findings.find(f => f.code === 'placement')?.level, 'ok', tag);
      }
    }
  }
}
