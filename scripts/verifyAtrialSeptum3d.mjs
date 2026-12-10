// Compare the material at each native LA–RA contact with the fitted production volume.
// Run from the checkout under examination: node --import tsx /path/to/this/script.mjs OUT.json
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gzipSync } from 'node:zlib';

const local = (name) => import(pathToFileURL(resolve('src', name)).href);
const { listCases, loadCaseById } = await local('cases/index.ts');
const { buildCaseModels, REST_PATIENT } = await local('simulator/anatomy/caseModels.ts');
const { cycleStateAt } = await local('simulator/cardiac-cycle/cycleModel.ts');
const { computeHeartPose } = await local('simulator/anatomy/heartPose.ts');
const { atlasMarks } = await local('simulator/anatomy/atlasFrame.ts');
const { loadRoderoVolume } = await local('simulator/anatomy/roderoAsset.ts');
const { volumeHeart } = await local('simulator/anatomy/volumeHeart.ts');
const { meshFrame, bakeApparatus, volumeFields } = await local('simulator/anatomy/volume/volumeFields.ts');
const { analyticAtrialVolumes } = await local('simulator/anatomy/volume/volumeWarps.ts');
const asset = await loadRoderoVolume(async path => Uint8Array.from(await readFile(resolve('public', path))).buffer);
const [out, dump] = process.argv.slice(2).filter(arg => arg !== '--check');
if (!out) throw Error('Indica un archivo JSON de salida.');
const h = asset.header, mesh = meshFrame(h);
const [nx, ny, nz] = h.dims;
const layer = nx * ny;
const rows = [];
for (const { id } of listCases()) {
  const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const ct = volumeHeart(asset, heart, ed);
  const fitted = ct.gpu().labels;
  const native = bakeApparatus(asset, heart, ed, mesh, atlasMarks(heart, ed).frame, ct.cmPerMm);
  const contact = [];
  volumeFields(h, native, () => {
    // Independent six-face test; a diagonal or two close walls across a groove do not qualify.
    for (let z = 1; z < nz - 1; z++) for (let y = 1; y < ny - 1; y++) for (let x = 1; x < nx - 1; x++) {
      const v = z * layer + y * nx + x;
      if (native[v] !== 3 && native[v] !== 4) continue;
      const other = 7 - native[v];
      if ([1, -1, nx, -nx, layer, -layer].some(d => native[v + d] === other)) contact.push(v);
    }
  });
  const counts = new Uint32Array(256);
  for (const label of fitted) counts[label]++;
  const voxelMl = (h.voxelMm * ct.cmPerMm) ** 3;
  rows.push({
    case: id, nativeContactVoxels: contact.length,
    lost: contact.filter(v => fitted[v] !== native[v]).length,
    exterior: contact.filter(v => fitted[v] === 0 || fitted[v] === 254).length,
    targetMl: analyticAtrialVolumes(heart, ed, true),
    fittedMl: { la: counts[33] * voxelMl, ra: counts[34] * voxelMl },
  });
  if (dump && id === 'normal-excellent-window') {
    await writeFile(dump + '.grid.json', JSON.stringify({ h, contact }));
    await writeFile(dump + '.native.gz', gzipSync(native));
    await writeFile(dump + '.fitted.gz', gzipSync(fitted));
  }
}
await writeFile(out, JSON.stringify(rows, null, 2) + '\n');
if (process.argv.includes('--check')) for (const row of rows) {
  assert(row.nativeContactVoxels > 0, row.case);
  assert.equal(row.lost, 0, row.case + ' perdió parte de la pared compartida');
  for (const side of ['la', 'ra']) {
    assert(Math.abs(row.fittedMl[side] - row.targetMl[side]) < 0.3, row.case + '/' + side);
  }
}
