/** Re-run the console's contour extractors on identical native polar frames in all four volumes. */
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { extractLaContour, extractRaContour } from '../../src/simulator/measurements/autoLaVolume.ts';

const [reference, variants, keyPath, output] = process.argv.slice(2).map(p => resolve(p));
const key = JSON.parse(readFileSync(keyPath, 'utf8'));
const read = folder => JSON.parse(readFileSync(join(folder, 'captura.json'), 'utf8'));
const result = [];
for (const patient of readdirSync(reference).filter(name => existsSync(join(reference, name, 'rodero/a4c/captura.json')))) {
  for (const model of ['rodero', 'analytic']) {
    const rel = join(patient, model, 'a4c');
    const folder = join(reference, rel);
    const base = read(folder);
    const cases = { original: folder, ...Object.fromEntries(Object.entries(key).map(([k, v]) => [k, join(variants, v, rel)])) };
    const stages = base.viewStages.map(s => {
      const reading = s.result.ai.ok ? s.result.ai : s.result.ad;
      // When the baseline console rejects both atria, keep a documented common
      // displayed frame. This extraction measures geometry, independently of acceptance.
      return { tilt: s.degrees, id: reading.ok ? reading.frameId : base.frames[Math.floor((s.first + s.last) / 2)].id, values: {} };
    });
    for (const [letter, source] of Object.entries(cases)) {
      const capture = read(source);
      const pixels = gunzipSync(readFileSync(join(source, 'sectores.gz')));
      const spec = capture.polar;
      const count = spec.lines * spec.samples;
      const grey = capture.sector.width * capture.sector.height;
      if (pixels.length !== capture.frames.length * (grey + count)) throw Error('Captura incompleta');
      for (const stage of stages) {
        const i = capture.frames.findIndex(f => f.id === stage.id);
        if (i < 0 || capture.frames[i].phase !== base.frames[i].phase) throw Error('El latido cambió');
        const start = i * (grey + count) + grey;
        const polar = pixels.subarray(start, start + count);
        stage.values[letter] = {
          aiCm2: extractLaContour(polar, spec)?.areaCm2 ?? null,
          adCm2: extractRaContour(polar, spec)?.areaCm2 ?? null,
        };
      }
    }
    result.push({ caso: patient, modelo: model, etapas: stages });
  }
}
if (result.length !== 20) throw Error('Faltan casos o anatomías');
writeFileSync(output, JSON.stringify(result, null, 2) + '\n');
