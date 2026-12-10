import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { polygonAreaCm2 } from '@/simulator/measurements/autoVolume';
import { polarToPixel } from '@/simulator/renderer/scanConvert';

const output = process.argv[2];
assert(output, 'Especifica una ruta JSON de salida.');
const baseline = process.argv.includes('--baseline');
type Point = { x: number; y: number };
function contains(p: Point, poly: readonly Point[]) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i]!,
      b = poly[j]!;
    if (a.y > p.y !== b.y > p.y && p.x < a.x + ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y))
      inside = !inside;
  }
  return inside;
}

function acquire(id: string, view: string, depthCm: number, zoom = 1, sectorDeg = 80) {
  const initial = baseInput({ needStructure: true, display: { width: 640, height: 480 } });
  initial.settings = { ...initial.settings, depthCm, zoom, sectorDeg };
  const core = new SimulatorCore(loadCaseById(id), initial);
  try {
    const pose = core.request({ kind: 'canonicalControl', viewId: view });
    assert(pose?.kind === 'canonicalControl');
    core.setInput({ ...initial, probe: pose.control });
    const frames = new Map<number, Pick<SimOutput, 'polar' | 'structure'>>();
    for (let i = 0; i < 19; i++) {
      const f = core.step(0.07);
      assert(f && f.structure.length === f.polar.lines * f.polar.samples);
      frames.set(f.frameId, { polar: f.polar, structure: f.structure.slice() });
      core.recycle(f.rgba);
    }
    const response = core.request({ kind: 'autoLaVolume' });
    assert(response?.kind === 'autoLaVolume');
    const res = response.result;
    if (!res.ok) return { id, view, depthCm, zoom, sectorDeg, reason: res.reason };
    const f = frames.get(res.frameId)!;
    const { lines, samples, sectorRad } = f.polar;
    let intersection = 0,
      mask = 0,
      traced = 0,
      accessory = 0;
    for (let l = 0; l < lines; l++)
      for (let s = 0; s < samples; s++) {
        const r = ((s + 0.5) * depthCm) / samples;
        const weight = (((r * depthCm) / samples) * sectorRad) / lines;
        const p = polarToPixel(res.sector, r, ((l + 0.5) / lines - 0.5) * sectorRad);
        const structure = f.structure[l * samples + s];
        const la = structure === Structure.LaCavity;
        if (la) mask += weight;
        if (!contains(p, res.contourPx)) continue;
        traced += weight;
        if (la) intersection += weight;
        if (structure === Structure.LaAppendage || structure === Structure.PulmonaryVein)
          accessory += weight;
      }
    return {
      id,
      view,
      depthCm,
      zoom,
      sectorDeg,
      frameId: res.frameId,
      cut: res.cutByDepth,
      areaCm2: res.areaCm2,
      volumeMl: res.volumeMl,
      polygonCm2: polygonAreaCm2(res.contourPx, res.sector.pxPerCm),
      maskCm2: mask,
      coverage: intersection / mask,
      precision: intersection / traced,
      accessoryCm2: accessory,
    };
  } finally {
    core.dispose();
  }
}

const rows: ReturnType<typeof acquire>[] = [];
for (const { id } of CASE_INPUTS)
  for (const view of ['a4c', 'a2c']) {
    for (const depth of [12, 16, 18, 20, 22]) {
      rows.push(acquire(id, view, depth));
    }
  }
for (const view of ['a4c', 'a2c']) {
  rows.push(acquire('hfref-severe-mr', view, 8));
  rows.push(acquire('hfref-severe-mr', view, 22, 2));
  rows.push(acquire('hfref-severe-mr', view, 22, 1, 30));
}
await writeFile(output, JSON.stringify(rows, null, 2) + '\n');
console.log(
  rows
    .filter((r) => r.id === 'hfref-severe-mr')
    .map((r) =>
      [
        r.view,
        r.depthCm,
        r.zoom,
        r.sectorDeg,
        r.reason ?? (r.cut ? 'truncada' : 'completa'),
        r.areaCm2?.toFixed(1),
        r.coverage?.toFixed(3),
      ].join(' '),
    )
    .join('\n'),
);
if (!baseline) {
  for (const { id } of CASE_INPUTS)
    for (const view of ['a4c', 'a2c']) {
      const valid = rows.filter((r) => r.id === id && r.view === view && r.frameId);
      assert(
        valid.some((r) => r.depthCm === 18),
        id + ' ' + view + ': sin plano completo a 18 cm',
      );
      for (const r of valid) {
        assert(!r.cut && r.coverage! >= 0.97 && r.precision! >= 0.97, JSON.stringify(r));
        assert.equal(r.accessoryCm2, 0, JSON.stringify(r));
        assert(Math.abs(r.areaCm2! - r.polygonCm2!) < 0.02, JSON.stringify(r));
      }
    }
  assert(rows.filter((r) => r.zoom === 2).every((r) => r.reason === 'display-clipped'));
  assert(rows.filter((r) => r.depthCm <= 12).every((r) => r.reason === 'insufficient-depth'));
}
