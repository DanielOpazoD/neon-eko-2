import { wallDistances } from './ventricularWallReference';
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { polygonAreaCm2 } from '@/simulator/measurements/autoVolume';
import { polarToPixel } from '@/simulator/renderer/scanConvert';

type Point = { x: number; y: number };
function inside(p: Point, polygon: readonly Point[]) {
  let hit = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i]!,
      b = polygon[j]!;
    if (a.y > p.y !== b.y > p.y && p.x < a.x + ((p.y - a.y) * (b.x - a.x)) / (b.y - a.y)) hit = !hit;
  }
  return hit;
}
const output = process.argv[2];
assert(output, 'Especifica un archivo JSON de salida.');
const raw = process.argv[3];
if (raw) mkdirSync(raw, { recursive: true });
const rows = [];
for (const { id } of CASE_INPUTS)
  for (const view of ['a4c', 'a2c', 'rv-focused']) {
    const chamber = view === 'rv-focused' ? 'rv' : 'lv';
    const cavity: number[] =
      chamber === 'rv'
        ? [Structure.RvCavity, Structure.RvPapillary, Structure.ModeratorBand]
        : [Structure.LvCavity, Structure.PapillaryMuscle, Structure.Chordae];
    const input = baseInput({ needStructure: true, display: { width: 640, height: 480 } });
    input.settings = { ...input.settings, depthCm: 16, sectorDeg: 80 };
    const core = new SimulatorCore(loadCaseById(id), input);
    try {
      const pose = core.request({ kind: 'canonicalControl', viewId: view });
      assert(pose?.kind === 'canonicalControl');
      core.setInput({ ...input, probe: pose.control });
      const frames = new Map<number, Pick<SimOutput, 'structure' | 'polar'>>();
      for (let i = 0; i < 29; i++) {
        const f = core.step(0.055);
        assert(f && f.structure.length === f.polar.lines * f.polar.samples);
        frames.set(f.frameId, { polar: f.polar, structure: f.structure.slice() });
        core.recycle(f.rgba);
      }
      const response = core.request({ kind: 'autoChamberVolume', chamber });
      assert(response?.kind === 'autoChamberVolume');
      const result = response.result;
      assert(result.ok, id + ' ' + view + ' ' + (!result.ok && result.reason));
      assert.equal(result.ed.beatIndex, result.es.beatIndex);
      assert(result.ed.timeS < result.es.timeS);
      if (chamber === 'rv') {
        const expected = (100 * (result.ed.areaCm2 - result.es.areaCm2)) / result.ed.areaCm2;
        assert(Math.abs(result.facPct! - expected) < 0.001);
      }
      for (const phase of ['ed', 'es'] as const) {
        const s = result[phase],
          f = frames.get(s.frameId)!;
        const { lines, samples, sectorRad, depthCm } = f.polar;
        if (raw) {
          const prefix = raw + '/' + id + '-' + view + '-' + phase;
          writeFileSync(prefix + '.bin', f.structure);
          writeFileSync(
            prefix + '.json',
            JSON.stringify({ polar: f.polar, sector: s.sector, points: s.contourPx }),
          );
        }
        let intersect = 0,
          mask = 0,
          traced = 0;
        for (let l = 0; l < lines; l++)
          for (let n = 0; n < samples; n++) {
            const r = ((n + 0.5) * depthCm) / samples,
              w = (((r * depthCm) / samples) * sectorRad) / lines;
            const p = polarToPixel(s.sector, r, ((l + 0.5) / lines - 0.5) * sectorRad);
            const blood = cavity.includes(f.structure[l * samples + n]!);
            if (blood) mask += w;
            if (inside(p, s.contourPx)) {
              traced += w;
              if (blood) intersect += w;
            }
          }
        rows.push({
          id,
          view,
          phase,
          frame: s.frameId,
          beat: s.beatIndex,
          time: s.timeS,
          cycle: s.phase,
          wall: wallDistances(f.structure, f.polar, s.sector, chamber, s.contourPx),
          coverage: intersect / mask,
          precision: intersect / traced,
          maskCm2: mask,
          areaCm2: s.areaCm2,
          drawnCm2: polygonAreaCm2(s.contourPx, s.sector.pxPerCm),
          volumeMl: s.volumeMl,
          facPct: result.facPct,
          points: s.contourPx,
        });
      }
    } finally {
      core.dispose();
    }
  }
assert.equal(rows.length, CASE_INPUTS.length * 6);
for (const row of rows) {
  assert(row.wall.count >= 25 && row.wall.p95Mm < 1.5, row.id + ' ' + row.view + ' ' + row.phase);
  assert(Math.abs(row.areaCm2 - row.drawnCm2) < 0.01);
}
writeFileSync(output, JSON.stringify(rows) + '\n');
console.log(
  'Cuadros',
  rows.length,
  'Cobertura mínima',
  Math.min(...rows.map((r) => r.coverage)),
  'Precisión mínima',
  Math.min(...rows.map((r) => r.precision)),
);
