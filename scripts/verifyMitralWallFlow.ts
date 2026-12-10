import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { listCases, loadCaseById } from '../src/cases';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '../src/simulator/anatomy/heartModel';
import { loadRoderoVolume } from '../src/simulator/anatomy/roderoAsset';
import { volumeHeart } from '../src/simulator/anatomy/volumeHeart';
import { makeSample, Structure } from '../src/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '../src/simulator/cardiac-cycle/cycleModel';
import { buildFlowParams } from '../src/simulator/doppler/flow-primitives/flowField';
import { mrWallJetCentre } from '../src/simulator/doppler/flow-primitives/regurgitantJets';

const out = process.argv[2];
assert(out);
await mkdir(out, { recursive: true });
const asset = await loadRoderoVolume(
  async (p) => Uint8Array.from(await readFile(join('public', p))).buffer,
);
const rows = [];
for (const { id } of listCases()) {
  const c = loadCaseById(id);
  if (!c.hemodynamics.regurgitation.mr?.jetDirectionDeg) continue;
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const atlas = volumeHeart(asset, heart, ed);
  for (const anatomy of ['analytic', 'rodero']) {
    const flow = buildFlowParams(
      c,
      heart,
      tables,
      thorax,
      anatomy === 'rodero' ? atlas : undefined,
    );
    const q = makeSample();
    for (let i = 0; i < 32; i++) {
      const phase = (i + 0.5) / 32;
      if (sampleTable(tables.mrFlowMlps, phase) < 0.25 * Math.max(...tables.mrFlowMlps)) continue;
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const ct =
        anatomy === 'rodero'
          ? atlas.classifier({ apparatus: pose, motion: { pose, endDiastole: ed } })
          : null;
      for (let along = 0; along <= 4; along += 0.25) {
        const point = mrWallJetCentre(flow, pose, along);
        if (!point) continue;
        const hit = ct
          ? ct(point.x + pose.swingX, point.y, point.z, q)
          : classifyHeart(heart, pose, point.x + pose.swingX, point.y, point.z, q);
        rows.push({
          id,
          anatomy,
          phase,
          along,
          hitAlong: point.hitAlong,
          label: hit && q.structure === Structure.LaCavity ? 'LaCavity' : 'outside',
        });
      }
    }
  }
}
await writeFile(join(out, 'coanda.json'), JSON.stringify(rows));
for (const id of new Set(rows.map((r) => r.id))) {
  for (const anatomy of ['analytic', 'rodero']) {
    const group = rows.filter((r) => r.id === id && r.anatomy === anatomy);
    console.log(id, anatomy, group.filter((r) => r.label === 'LaCavity').length, '/', group.length);
  }
}
