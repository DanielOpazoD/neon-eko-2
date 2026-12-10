import { readFile, writeFile } from 'node:fs/promises';
import { listCases, loadCaseById } from '../src/cases';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '../src/simulator/anatomy/heartModel';
import { loadRoderoVolume } from '../src/simulator/anatomy/roderoAsset';
import { makeSample, Structure } from '../src/simulator/anatomy/tissue';
import { volumeHeart } from '../src/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '../src/simulator/cardiac-cycle/cycleModel';
import { sampleTable } from '../src/simulator/cardiac-cycle/cycleState';

const [output, cases = ''] = process.argv.slice(2);
if (!output) throw Error('Indica el archivo JSON de salida.');
const model = await loadRoderoVolume(async p => Uint8Array.from(await readFile('public/' + p)).buffer);
const rows = [];
for (const { id } of listCases().filter(c => !cases || cases.split(',').includes(c.id))) {
  const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const es = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
  const closurePhase = tables.timings.pulmonaryCloseS / tables.rrS;
  const closure = computeHeartPose(heart, cycleStateAt(tables, closurePhase));
  const ct = volumeHeart(model, heart, ed);
  for (const anatomy of ['analytic', 'rodero']) {
    const phases = [ed, es, closure].map(pose => {
      const q = makeSample();
      const classify = anatomy === 'rodero' ? ct.classifier({ apparatus: pose, motion: { pose, endDiastole: ed } })
        : (x: number, y: number, z: number, sample: typeof q) => classifyHeart(heart, pose, x, y, z, sample);
      let rv = 0, lv = 0;
      const step = 0.22;
      for (let z = -2; z < 13; z += step) for (let y = -7; y < 9; y += step) for (let x = -12; x < 6; x += step) {
        if (!classify(x, y, z, q)) continue;
        if (q.structure === Structure.RvCavity || q.structure === Structure.RvPapillary || q.structure === Structure.ModeratorBand) rv++;
        if (q.structure === Structure.LvCavity || q.structure === Structure.PapillaryMuscle) lv++;
      }
      return { rvMl: rv * step ** 3, lvMl: lv * step ** 3 };
    });
    rows.push({ id, anatomy, ed: phases[0], es: phases[1], pulmonaryClosure: phases[2],
      expectedPulmonaryClosureStrokeMl: -sampleTable(tables.rvVolumeChangeMl, closurePhase),
      tapseCm: heart.physiology.tapseCm,
      sPrimeCmS: heart.physiology.sPrimeTricuspidCmps });
  }
}
await writeFile(output, JSON.stringify(rows, null, 2) + '\n');
