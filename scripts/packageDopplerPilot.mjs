// Build the participant kits and their matched private key as one indivisible edition.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash, randomBytes, randomInt, randomUUID } from 'node:crypto';
import { copyFile, lstat, mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';
import { loadCaseById } from '../src/cases/index.ts';
import { csv, responseSheet } from './piloto/hoja.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const templates = path.join(root, 'scripts/piloto');
const edition = 'EKO-' + randomBytes(5).toString('hex').toUpperCase();
const output = path.resolve(process.argv[2] || path.join(root, 'build', 'piloto-' + edition));
const ids = ['normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam', 'hfref-severe-mr', 'inferior-rwma'];
const hash = (data) => createHash('sha256').update(data).digest('hex');

function shuffle(values) {
  const list = [...values];
  for (let i = list.length - 1; i > 0; i--) {
    const j = randomInt(i + 1);
    [list[i], list[j]] = [list[j], list[i]];
  }
  return list;
}

function neutralModels() {
  return shuffle(ids).map((id) => {
    const original = loadCaseById(id);
    assert.equal(original.id, id);
    const neutral = { ...original, id: 'm-' + randomUUID(), title: 'Exploración',
      history: '', learningObjectives: [], requiredViews: [], requiredMeasurements: [],
      references: [], difficulty: 1, impressionTruth: [], expectedDeviations: [] };
    return { original, neutral };
  });
}

function studyPlugin(models) {
  const neutral = models.map((m) => m.neutral);
  return {
    name: 'eko-piloto-ciego', enforce: 'pre',
    transform(source, id) {
      if (id === path.join(root, 'src/main.tsx')) return "import '/scripts/piloto/main.tsx'";
      if (id === path.join(root, 'src/ui/TopBar.tsx')) return "export { TopBar } from '/scripts/piloto/TopBar.tsx'";
      if (id === path.join(root, 'src/ui/GuidancePanel.tsx'))
        return 'export function GuidancePanel(){ return null } export function ExamNotice(){ return null }';
      const inactiveScreen = ['CurriculumScreen','ProgressScreen','ReferencesScreen','ReportScreen','DevPanel','ReviewPanel']
        .find((name) => id === path.join(root, 'src/ui', name + '.tsx'));
      if (inactiveScreen) return 'export function ' + inactiveScreen + '(){return null}';
      if (id === path.join(root, 'src/education/curriculum.ts')) return 'export function evaluateTasks(){return []}';
      if (id === path.join(root, 'src/app/store/educationSlice.ts')) {
        const initial = "caseId: 'normal-excellent-window'";
        assert.ok(source.includes(initial), 'Revisar el caso inicial del simulador');
        return source.replace(initial, 'caseId: ' + JSON.stringify(neutral[0].id));
      }
      if (id === path.join(root, 'src/cases/index.ts')) return [
        'export const CASE_INPUTS = ' + JSON.stringify(neutral) + ';',
        'export function listCases(){return CASE_INPUTS.map(({id,title,difficulty})=>({id,title,difficulty}))}',
        'export function loadCaseById(id){return CASE_INPUTS.find(c=>c.id===id) ?? CASE_INPUTS[0]}',
      ].join('\n');
    },
  };
}

async function nativePair(mode) {
  const versions = {};
  for (const [version, prefix] of [['antes', ''], ['despues', 'ajustes/']]) {
    const prefixPath = path.join(root, 'docs/paso-4', prefix + 'eko', mode, 'principal');
    const metadata = await readFile(prefixPath + '.json');
    const data = JSON.parse(metadata);
    const bytes = await readFile(prefixPath + '.png');
    assert.equal(hash(bytes), data.pngSha256);
    assert.equal(bytes.readUInt32BE(16), data.strip.width);
    assert.equal(bytes.readUInt32BE(20), data.strip.height);
    for (let pos = 8; pos < bytes.length; pos += 12 + bytes.readUInt32BE(pos))
      assert.ok(['IHDR', 'IDAT', 'IEND'].includes(bytes.toString('ascii', pos + 4, pos + 8)), 'PNG con metadatos');
    versions[version] = { data, bytes, source: hash(metadata) };
  }
  const a = versions.antes.data, b = versions.despues.data;
  assert.equal(b.cursorReplay.sourceSha256, versions.antes.source);
  assert.notEqual(a.pngSha256, b.pngSha256);
  for (const field of ['caseId', 'modality', 'seed', 'probe', 'target', 'acquisition', 'strip', 'axes'])
    assert.deepEqual(a[field], b[field], mode + ' ' + field);
  assert.equal(a.caseId, mode === 'pw' ? ids[0] : ids[1]);
  assert.equal(a.modality, mode);
  // A fully recorded cycle bounded on both ends by actual changes of beat in the common time axis.
  const starts = a.axes.beatIndex.flatMap((beat, i, axis) => i > 0 && beat !== axis[i - 1] ? [i] : []);
  assert.ok(starts.length >= 2);
  const start = starts.at(-2);
  return { versions, scale: { width: a.strip.width, height: a.strip.height,
    top: a.strip.topValue, bottom: a.strip.bottomValue, dt: a.strip.secondsPerColumn,
    start, count: starts.at(-1) - start } };
}

await mkdir(path.dirname(output), { recursive: true });
if (await lstat(output).catch((e) => e.code === 'ENOENT' ? null : Promise.reject(e)))
  throw Error('Esta edición ya existe. Elige un directorio nuevo para conservar su clave.');
const staging = await mkdtemp(path.join(path.dirname(output), '.piloto-'));
const temp = await mkdtemp(path.join(tmpdir(), 'eko-piloto-'));
try {
  const models = neutralModels();
  const cases = shuffle(models);
  const offsets = shuffle([0, 1, 2, 3, 4]);
  const pairs = { pw: await nativePair('pw'), cw: await nativePair('cw') };
  const layouts = Array.from({ length: 2 }, () => ({
    order: shuffle(['pw', 'cw']), pw: randomInt(2), cw: randomInt(2),
  }));
  const dist = path.join(temp, 'dist');
  await build({ root, configFile: path.join(root, 'vite.config.ts'),
    define: { 'import.meta.env.VITE_TEST_HOOKS': 'undefined' },
    build: { outDir: dist, emptyOutDir: true, sourcemap: false }, plugins: [studyPlugin(models)] });
  await rename(path.join(dist, 'index.html'), path.join(dist, 'sesion.html'));
  for (const file of ['index.html', 'piloto.css', 'lector.mjs', 'hoja.mjs', 'espectro.mjs'])
    await copyFile(path.join(templates, file), path.join(dist, file));
  const readers = path.join(staging, 'lectores'), coordination = path.join(staging, 'coordinacion');
  await mkdir(readers);
  await mkdir(path.join(coordination, 'hojas'), { recursive: true });
  await copyFile(path.join(templates, 'PROTOCOLO.md'), path.join(coordination, 'PROTOCOLO.md'));
  const key = [['edicion', 'lector', 'bloque', 'orden', 'codigo', 'caso', 'diagnostico', 'modalidad', 'A', 'B', 'sha256_A', 'sha256_B']];
  const checks = [];
  for (let n = 0; n < 4; n++) {
    const reader = 'R' + (n + 1), layout = layouts[Math.floor(n / 2)];
    const publicStudy = { edition, reader, cases: [], pairs: [] };
    for (let j = 0; j < cases.length; j++) {
      const { original, neutral } = cases[(j + offsets[n]) % cases.length];
      const code = reader + '-E' + (j + 1);
      publicStudy.cases.push({ code, model: neutral.id });
      key.push([edition, reader, 'exploracion', j + 1, code, original.id, original.title, 'PW y CW', '', '', '', '']);
    }
    const order = n % 2 ? [...layout.order].reverse() : layout.order;
    const images = path.join(dist, 'tiras');
    await mkdir(images);
    for (const [j, mode] of order.entries()) {
      const code = reader + '-P' + (j + 1), pair = pairs[mode];
      const [left, right] = (layout[mode] + n) % 2 ? ['antes', 'despues'] : ['despues', 'antes'];
      const sides = {};
      for (const [side, version] of [['A', left], ['B', right]]) {
        sides[side] = 'tiras/' + randomUUID() + '.png';
        await writeFile(path.join(dist, sides[side]), pair.versions[version].bytes);
      }
      publicStudy.pairs.push({ code, mode, images: sides, scale: pair.scale });
      key.push([edition, reader, 'comparacion', j + 1, code, pair.versions.antes.data.caseId, '',
        mode.toUpperCase(), left, right, pair.versions[left].data.pngSha256, pair.versions[right].data.pngSha256]);
    }
    await writeFile(path.join(dist, 'lectura.json'), JSON.stringify(publicStudy));
    const blank = responseSheet(publicStudy);
    await writeFile(path.join(dist, 'hoja-en-blanco.csv'), blank);
    await writeFile(path.join(coordination, 'hojas', reader + '.csv'), blank);
    const zip = 'EKO-Piloto-' + reader + '-macOS.zip';
    execFileSync(process.execPath, [path.join(root, 'scripts/packageOffline.mjs'), path.join(readers, zip),
      dist, path.join(templates, 'LEEME.txt')], { stdio: 'inherit' });
    checks.push(hash(await readFile(path.join(readers, zip))) + '  lectores/' + zip);
    await rm(images, { recursive: true });
  }
  await writeFile(path.join(coordination, 'clave.csv'), csv(key), { mode: 0o600 });
  await writeFile(path.join(coordination, 'huellas.sha256'), checks.join('\n') + '\n');
  await rename(staging, output);
  console.log(edition + ' · ' + output);
} finally {
  await rm(staging, { recursive: true, force: true });
  await rm(temp, { recursive: true, force: true });
}
