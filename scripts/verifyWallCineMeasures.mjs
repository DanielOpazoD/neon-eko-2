// Run with node --import tsx. Read the actual auto-traces saved on the physical GPU cines.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { listCases } from '../src/cases/index.ts';
import { simpsonBiplaneVolume } from '../src/clinical/formulas/index.ts';
import { discProfileFromContour } from '../src/simulator/measurements/simpson.ts';

const [root] = process.argv.slice(2);
assert(root, 'Indica la carpeta con los cines antes y después.');
const read = (...parts) => JSON.parse(readFileSync(join(root, ...parts, 'captura.json'), 'utf8'));
const rows = [];
const checks = [];
const scores = [];
const overview = [];
function biplane(four, two, phase) {
  const discs = [four, two].map((r) => discProfileFromContour(r[phase].contourPx, r[phase].sector.pxPerCm));
  return simpsonBiplaneVolume(discs[0].diametersCm, discs[1].diametersCm,
    Math.max(discs[0].longAxisCm, discs[1].longAxisCm));
}
for (const { id } of listCases()) {
  for (const anatomy of ['analytic', 'rodero']) {
    const captures = {};
    for (const view of ['a4c', 'a2c', 'rv-focused', 'ra-focused', 'plax']) {
      const key = [id, anatomy, view];
      const a = read('antes', ...key), b = read('despues', ...key);
      assert.equal(a.frames.length, 87);
      for (const field of ['frames', 'settings', 'sector', 'polar', 'ctrl'])
        assert.deepEqual(a[field], b[field], [...key, field].join('/'));
      for (const [metric, result] of Object.entries(b.measurements)) {
        const previous = structuredClone(a.measurements[metric]);
        const current = structuredClone(result);
        // Display brightness contributes to acquisition feedback. Record those scores
        // separately while comparing every value, caliper, phase and pixel of the contours.
        for (const phase of result.ed ? ['ed', 'es'] : ['']) {
          const x = phase ? previous[phase] : previous, y = phase ? current[phase] : current;
          for (const field of ['viewScore', 'gainScore']) {
            if (x[field] !== y[field]) scores.push({ id, anatomy, view, metric, phase, field,
              before: x[field], after: y[field] });
            delete x[field];
            delete y[field];
          }
        }
        assert.deepEqual(previous, current, [...key, metric].join('/'));
        if (result.ok) {
          for (const snapshot of result.ed ? [result.ed, result.es] : [result]) {
            const f = b.frames.find((frame) => frame.id === snapshot.frameId);
            assert.equal(f?.t, snapshot.timeS);
            assert.equal(f?.phase, snapshot.phase);
            assert.ok(snapshot.contourPx.length >= 3);
          }
        }
        checks.push({ id, anatomy, view, metric, ok: result.ok, reason: result.reason });
      }
      captures[view] = b.measurements;
    }
    const four = captures.a4c.vi, two = captures.a2c.vi;
    let vd = captures['rv-focused'].vd;
    let facView = 'rv-focused';
    if (!vd.ok && id === 'mitral-stenosis-severe' && anatomy === 'rodero') {
      facView = 'rv-ra-focused';
      const a = read('rescate-previo', id, anatomy, facView);
      const b = read('rescate-final', id, anatomy, facView);
      assert.deepEqual(a.frames, b.frames);
      assert.deepEqual(a.measurements.vd, b.measurements.vd);
      vd = b.measurements.vd;
    }
    const ai = captures.a4c.ai, ad = captures['ra-focused'].ad;
    assert.ok(vd.ok && ai.ok && ad.ok && four.ok && two.ok, id + '/' + anatomy);
    const ed = biplane(four, two, 'ed'), es = biplane(four, two, 'es');
    rows.push({ id, anatomy, edMl: ed, esMl: es, feviPct: 100 * (1 - es / ed),
      facView, facPct: vd.facPct, aiCm2: ai.areaCm2, adCm2: ad.areaCm2 });

    // Keep the same two-chamber acquisition at 15 Hz on both sides of the framing change.
    const two15 = read('biplano-15hz', id, anatomy, 'a2c').measurements.vi;
    assert.ok(two15.ok);
    const measuredAt = (version) => {
      const { vi, ai, ad } = read(version, id, anatomy, 'a4c').measurements;
      assert.ok(vi.ok, id + '/' + anatomy + '/' + version);
      const edMl = biplane(vi, two15, 'ed'), esMl = biplane(vi, two15, 'es');
      return { edMl, esMl, feviPct: 100 * (1 - esMl / edMl), edFrame: vi.ed.frameId, esFrame: vi.es.frameId,
        aiCm2: ai.ok ? ai.areaCm2 : null, aiRechazo: ai.reason,
        adCm2: ad.ok ? ad.areaCm2 : null, adRechazo: ad.reason };
    };
    overview.push({ id, anatomy, sector80: measuredAt('encuadre-ajustado'), sector100: measuredAt('panoramica-20cm'),
      consolaAnterior: measuredAt('consola-antes'), consolaActual: measuredAt('panoramica-18cm') });
  }
}
writeFileSync(join(root, 'mediciones.json'), JSON.stringify({ rows, checks, scores, overview }, null, 2) + '\n');
console.log(rows.length + ' pares biplanos y ' + checks.length + ' automediciones cotejadas');
