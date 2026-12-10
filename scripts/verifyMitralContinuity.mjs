// Run from the version being examined, with its own CT classifier and material map.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const local = (name) => import(pathToFileURL(resolve('src', name)).href);
const { listCases, loadCaseById } = await local('cases/index.ts');
const { buildCaseModels, REST_PATIENT } = await local('simulator/anatomy/caseModels.ts');
const { cycleStateAt } = await local('simulator/cardiac-cycle/cycleModel.ts');
const { computeHeartPose } = await local('simulator/anatomy/heartPose.ts');
const { mitralFreeEdge } = await local('simulator/anatomy/mitralValve.ts');
const { makeSample } = await local('simulator/anatomy/tissue.ts');
const { loadRoderoVolume } = await local('simulator/anatomy/roderoAsset.ts');
const { volumeHeart, mitralWarpPoint, MITRAL_SECTORS } = await local('simulator/anatomy/volumeHeart.ts');
const asset = await loadRoderoVolume(async (p) => Uint8Array.from(await readFile(resolve('public', p))).buffer);
const rows = [];
for (const { id } of listCases()) {
  const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const ct = volumeHeart(asset, heart, ed);
  const phase = (tables.timings.mitralOpenS + tables.timings.eAccelS) / tables.rrS;
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const warp = ct.mitralWarp(pose);
  const [cx, cy] = warp.centre;
  const heights = [], rimErrors = [];
  let z = 0;
  for (let i = 0; i < MITRAL_SECTORS; i++) z += warp.sectors[4 * i + 1] / MITRAL_SECTORS;
  // A transverse diameter of 0.1 mm at 4.5 mm from the mean native ring.
  for (let i = 0; i < MITRAL_SECTORS; i++) {
    const angle = -Math.PI + (i + 0.5) * 2 * Math.PI / MITRAL_SECTORS;
    const x = Math.cos(angle), y = Math.sin(angle);
    const centre = [cx + 0.005 * x, cy + 0.005 * y, z + 0.45];
    const out = [0, 0, 0];
    mitralWarpPoint(warp, ...centre, ...centre, out);
    heights.push(out[2]);
    const [r, zr, ra, za] = warp.sectors.subarray(4 * i, 4 * i + 4);
    const hinge = [cx + r * x, cy + r * y, zr];
    mitralWarpPoint(warp, ...hinge, ...hinge, out);
    rimErrors.push(Math.hypot(out[0] - warp.centre[2] - ra * x, out[1] - warp.centre[3] - ra * y, out[2] - za));
  }
  const p = [0, 0, 0], sample = makeSample();
  mitralFreeEdge(pose.valves.mitral, 1, 0, p);
  p[0] += pose.swingX;
  const displayed = ct.mitralImagingPoint(pose, p);
  const hit = ct.classifier({ apparatus: pose, motion: { pose, endDiastole: ed } })(...displayed, sample);
  rows.push({ caso: id, fase: phase, saltoCentralMm: 10 * (Math.max(...heights) - Math.min(...heights)),
    errorMaximoBisagraMm: 10 * Math.max(...rimErrors), estructuraEnP2: hit ? sample.structure : 0 });
}
await writeFile(process.argv[2], JSON.stringify(rows, null, 2) + '\n');
