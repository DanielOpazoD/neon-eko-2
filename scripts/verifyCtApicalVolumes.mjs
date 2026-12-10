// Run with node --import tsx from each checkout to compare the fitted physical volumes.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const local = name => import(pathToFileURL(resolve('src',name)).href);
const { listCases, loadCaseById } = await local('cases/index.ts');
const { loadRoderoVolume } = await local('simulator/anatomy/roderoAsset.ts');
const { volumeHeart } = await local('simulator/anatomy/volumeHeart.ts');
const { computeHeartPose } = await local('simulator/anatomy/heartPose.ts');
const { buildCaseModels, REST_PATIENT } = await local('simulator/anatomy/caseModels.ts');
const { cycleStateAt } = await local('simulator/cardiac-cycle/cycleModel.ts');
const { makeSample } = await local('simulator/anatomy/tissue.ts');
const volume = await loadRoderoVolume(async name => Uint8Array.from(await readFile(resolve('public',name))).buffer);
const rows = [];
for (const { id } of listCases()) {
  const { heart,tables } = buildCaseModels(loadCaseById(id),REST_PATIENT);
  const ed = computeHeartPose(heart,cycleStateAt(tables,0));
  const es = computeHeartPose(heart,cycleStateAt(tables,tables.timings.pulmonaryCloseS/tables.rrS));
  const ct = volumeHeart(volume,heart,ed), gpu = ct.gpu();
  let cells = 0;
  for (const l of gpu.labels) if ([8,32,41,42].includes(l)) cells++;
  const voxelEdMl = cells * (gpu.voxelMm*gpu.k)**3;
  // Use an identical physical sampling grid in both poses, including RV papillary muscle and moderator band.
  const q = makeSample(), step = .32;
  function size(pose){
    const classify = ct.classifier({apparatus:pose,motion:{pose,endDiastole:ed}});
    let n = 0;
    for(let z=-2;z<13;z+=step)for(let y=-7;y<9;y+=step)for(let x=-12;x<6;x+=step){
      if(classify(x,y,z,q) && [7,36,41].includes(q.structure)) n++;
    }
    return n*step**3;
  }
  const edMl=size(ed), esMl=size(es);
  rows.push({caso:id,voxelEdMl,edMl,esMl,strokeMl:edMl-esMl,expectedStrokeMl:heart.rvReferenceEjection.strokeMl});
}
await writeFile(process.argv[2],JSON.stringify(rows,null,2)+'\n');
