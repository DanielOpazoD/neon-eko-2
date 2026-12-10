/** Export the fitted end-diastolic native labels used to build the research surfaces. */
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gzipSync } from 'node:zlib';

const [project, baseline, output] = process.argv.slice(2).map(path => resolve(path));
if (!project || !baseline || !output) throw new Error('Indica el proyecto, la captura basal y una carpeta de salida.');
const load = name => import(pathToFileURL(join(project, 'src', name + '.ts')).href);
const [{ loadCaseById }, { SimulatorCore }, { baseInput }] = await Promise.all([
  load('cases/index'), load('simulator/core/simulatorCore'), load('simulator/core/baseInput'),
]);
mkdirSync(output, { recursive: true });
const folders = readdirSync(baseline, { withFileTypes: true })
  .filter(entry => entry.isDirectory() && !entry.name.startsWith('.'));

for (const { name: id } of folders) {
  const capture = JSON.parse(readFileSync(join(baseline, id, 'rodero/a4c/captura.json'), 'utf8'));
  const input = baseInput({
    anatomy: 'rodero', settings: capture.settings, patient: capture.patient, probe: capture.frames[0].probe,
  });
  const core = new SimulatorCore(loadCaseById(id), input, {
    fetchAsset: async asset => Uint8Array.from(readFileSync(join(project, 'public', asset))).buffer,
  });
  try {
    await core.roderoReady();
    const native = core.experimental.roderoHeart('rodero', core.heart, core.tables, core.thorax).vh;
    const { dims, voxelMm, mesh, k, gridOrigin, labels } = native.gpu();
    let count = 0;
    let sum = 0;
    for (let index = 0; index < labels.length; index++) {
      if (labels[index] === 33) { count++; sum += index; }
    }
    writeFileSync(join(output, id + '.json'), JSON.stringify({ dims, voxelMm, mesh, k, gridOrigin, count, sum }));
    writeFileSync(join(output, id + '.gz'), gzipSync(labels));
  } finally {
    core.dispose();
  }
}
