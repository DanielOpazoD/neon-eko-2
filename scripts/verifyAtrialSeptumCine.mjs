// Compare both clinical atrial tracers on identical, unmarked cine frames.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { listCases } from '../src/cases/index.ts';
import { createRequire } from 'node:module';
import { createServer } from 'vite';

const [beforeApical, beforePlax, after, out] = process.argv.slice(2);
const acousticsOnly = process.argv.includes('--acoustics-only');
if (!out) throw Error('Indica las dos adquisiciones basales, la final y la carpeta de resultados.');
const tracks = [], areas = [], consoleResults = [], calipers = [];
function stableBeat(frames, first, last) {
  // Require an observed start and end of a beat inside the stationary interval, after persistence settles.
  for (let i = first + 3; i <= last; i++) {
    if (frames[i].beat === frames[i - 1].beat) continue;
    const indices = [];
    let j = i;
    while (j <= last && frames[j].beat === frames[i].beat) indices.push(j++);
    if (j <= last) return indices;
  }
  throw Error('Falta un latido completo estable.');
}
// Replay in the acquisition browser too: tie-breaking between polar cells can differ in another JS engine.
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright-core');
const server = await createServer({ server: { host: '127.0.0.1', port: 0, watch: null, hmr: false }, logLevel: 'error' });
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/src/simulator/measurements/autoLaVolume.ts');
  for (const { id } of listCases()) for (const anatomy of ['analytic', 'rodero']) for (const view of ['a4c', 'plax']) {
    const roots = [view === 'plax' ? beforePlax : beforeApical, after];
    const folders = roots.map(root => join(root, id, anatomy, view));
    const [a, b] = await Promise.all(folders.map(async f => JSON.parse(await readFile(join(f, 'captura.json'), 'utf8'))));
    for (const field of ['frames', 'ctrl', 'settings', 'quality', 'sector', 'polar', 'device'])
      assert.deepEqual(a[field], b[field], [id, anatomy, view, field].join('/'));
    assert.deepEqual(a.viewStages.map(s => s.degrees), [0, 4, -4, 0]);
    const buffers = acousticsOnly || view === 'a4c' || anatomy === 'analytic'
      ? await Promise.all(folders.map(async f => gunzipSync(await readFile(join(f, 'sectores.gz'))))) : null;
    if (anatomy === 'analytic') assert(buffers[0].equals(buffers[1]), 'El control analítico cambió');
    const { sector, polar } = a;
    const graySize = sector.width * sector.height, polarSize = polar.lines * polar.samples;
    if (acousticsOnly && anatomy === 'rodero') {
      const stride = graySize + polarSize;
      assert.equal(buffers[0].length, stride * a.frames.length);
      assert.equal(buffers[1].length, buffers[0].length);
      for (let i = 0; i < a.frames.length; i++) {
        const start = i * stride + graySize;
        const [previous, current] = buffers.map(raw => raw.subarray(start, start + polarSize));
        assert(previous.equals(current), `Cambió el mapa de tejidos de ${id}/${view}/${i}`);
      }
    }
    const stages = [];
    for (const [stage, s] of a.viewStages.entries()) {
      const t = b.viewStages[stage];
      for (const field of ['first', 'last', 'degrees']) assert.equal(s[field], t[field]);
      for (const f of a.frames.slice(s.first, s.last + 1)) assert.equal(f.tilt, s.degrees);
      const beat = stableBeat(a.frames, s.first, s.last);
      assert.deepEqual(a.frames[s.first].probe, a.frames[s.last].probe);
      if (stage === 3) assert.deepEqual(a.frames[s.last].beam, a.frames[0].beam);
      const nearest = score => beat.reduce((p, q) => score(a.frames[q]) < score(a.frames[p]) ? q : p);
      const ed = nearest(f => Math.min(f.phase, 1 - f.phase));
      const es = nearest(f => Math.abs(f.phase - f.phaseMarks.endSystole));
      stages.push({ stage, tilt: s.degrees, beat, ed, es });
      const key = { caso: id, anatomia: anatomy, etapa: stage, grados: s.degrees };
      if (acousticsOnly) assert.deepEqual(s.result, t.result, `Cambió la automedición de ${id}/${anatomy}/${view}/${stage}`);
      if (view === 'plax') {
        const p = s.result.plax, q = t.result.plax;
        consoleResults.push({ ...key, medida: 'PLAX', antes: p.ok || p.reason, despues: q.ok || q.reason });
        for (const x of p.calipers ?? []) {
          const y = q.calipers?.find(c => c.measurementId === x.measurementId);
          calipers.push({ ...key, medida: x.measurementId, cuadroAntes: x.frameId, cuadroDespues: y?.frameId ?? null,
            antesCm: x.valueCm, despuesCm: y?.valueCm ?? null });
        }
        for (const y of q.calipers ?? []) if (!p.calipers?.some(x => x.measurementId === y.measurementId))
          calipers.push({ ...key, medida: y.measurementId, cuadroAntes: null, cuadroDespues: y.frameId, antesCm: null, despuesCm: y.valueCm });
        continue;
      }
      for (const name of ['ai', 'ad']) {
        const p = s.result[name], q = t.result[name];
        consoleResults.push({ ...key, medida: name, antes: p.ok || p.reason, despues: q.ok || q.reason,
          cuadroAntes: p.frameId, cuadroDespues: q.frameId, areaAntes: p.areaCm2, areaDespues: q.areaCm2 });
        if (q.ok) {
          const j = b.frames.findIndex(f => f.id === q.frameId);
          assert(j >= t.first && j <= t.last, 'La consola usó un cuadro previo a la posición estable');
        }
        const picks = [['TD', ed], ['TS', es]];
        if (p.ok) {
          const i = a.frames.findIndex(f => f.id === p.frameId);
          assert(i >= 0 && i <= s.last);
          picks.push(['Auto previa', i]);
        }
        for (const [phase, i] of picks) {
          const start = i * (graySize + polarSize) + graySize;
          const samples = buffers.map(raw => raw.subarray(start, start + polarSize).toString('base64'));
          const values = await page.evaluate(async ({ samples, polar, name }) => {
            const module = await import('/src/simulator/measurements/autoLaVolume.ts');
            const extract = name === 'ai' ? module.extractLaContour : module.extractRaContour;
            return samples.map(s => extract(Uint8Array.from(atob(s), c => c.charCodeAt(0)), polar)?.areaCm2 ?? null);
          }, { samples, polar, name });
          if (acousticsOnly) assert.equal(values[0], values[1], `Cambió el área ${id}/${name}/${i}`);
          if (phase === 'Auto previa') assert(Math.abs(values[0] - p.areaCm2) < 1e-7, [id, anatomy, stage, name, i, values[0], p.areaCm2].join('/'));
          areas.push({ ...key, fase: phase, cuadro: a.frames[i].id, gradosCuadro: a.frames[i].tilt, tiempoS: a.frames[i].t, fraccion: a.frames[i].phase,
            medida: name, antesCm2: values[0], despuesCm2: values[1] });
        }
      }
    }
    tracks.push({ id, anatomy, view, frames: a.frames.length, stages });
  }
} finally {
  await browser?.close();
  await server.close();
}
const csv = rows => {
  const keys = Object.keys(rows[0]);
  return [keys.join(','), ...rows.map(row => keys.map(k => row[k] ?? '').join(','))].join('\n') + '\n';
};
await Promise.all([
  writeFile(join(out, 'latidos.json'), JSON.stringify(tracks)),
  writeFile(join(out, 'areas.csv'), csv(areas)),
  writeFile(join(out, 'consola.json'), JSON.stringify(consoleResults)),
  writeFile(join(out, 'calibradores-plax.csv'), csv(calipers)),
]);
