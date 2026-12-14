import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '../cardiac-cycle/cycleModel';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose } from './heartModel';
import { loadRoderoVolume } from './roderoAsset';
import { makeSample, Structure } from './tissue';
import { volumeHeart } from './volumeHeart';
import { atlasMarks } from './atlasFrame';
import { fitCtRightVentricle } from './volume/fitRightVentricle';
import { dot, meshFrame, sub, volumeFields } from './volume/volumeFields';

test('the contracting CT posterolateral RV inlet stays continuous just above the tricuspid hinge', async () => {
  const volume = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const es = computeHeartPose(heart, heart.rvReferenceEjection!.state);
  const ct = volumeHeart(volume, heart, ed);
  const { k, mesh } = ct.gpu();
  const tv = sub(volume.header.landmarks.tricuspid, mesh.o);
  const width = heart.anatomy.rv.basalDiameterCm;
  const x = k * dot(tv, mesh.ex) - 0.35 * width;
  const y = k * dot(tv, mesh.ey) - 0.25 * width;
  const hinge = k * dot(tv, mesh.ez);
  const back = ct.toReference(es, ed);

  // Sample material at successive ED heights, following the actual longitudinal
  // movement of each level in systole. The previous map skipped over 2 cm of CT
  // in the first 2.5 mm above the ring in this posterolateral inlet section.
  let previous: { x: number; y: number } | undefined;
  for (const distance of [0, 0.25, 0.5, 0.75, 1]) {
    const targetZ = hinge + distance;
    let low = targetZ, high = targetZ + 2 * heart.physiology.tapseCm;
    const ref = { x: 0, y: 0, z: 0, twist: 0 };
    for (let n = 0; n < 20; n++) {
      const z = (low + high) / 2;
      back(x, y, z, ref);
      if (ref.z < targetZ) low = z;
      else high = z;
    }
    assert.ok(Math.abs(ref.z - targetZ) < 0.001);
    assert.ok(low - targetZ > 1, 'the tricuspid base still descends longitudinally');
    if (previous) assert.ok(Math.hypot(ref.x - previous.x, ref.y - previous.y) < 0.35,
      'adjacent stations on the compact wall sample neighbouring ED tissue');
    previous = { x: ref.x, y: ref.y };
  }
});

test('the anterior CT outflow follows the pulmonary hinge at late systole', async () => {
  const volume = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const late = computeHeartPose(heart, cycleStateAt(tables, 0.46231));
  const ct = volumeHeart(volume, heart, ed);
  const { frame } = ct.gpu();
  // The 3D position of the false peak in the acquired PLAX, in heart cm.
  const point = [-3.071, 6.348, 2.333] as const;
  const offset = sub([...point], frame.origin);
  const local = [dot(offset, frame.ex), dot(offset, frame.ey), dot(offset, frame.ez)] as const;
  const reference = { x: 0, y: 0, z: 0, twist: 0 };
  ct.toReference(late, ed)(...local, reference);
  assert.ok(Math.abs(local[2] - reference.z - (late.pvZ - ed.pvZ)) < 0.15);
  const q = makeSample();
  const display = ct.classifier({ apparatus: late, motion: { pose: late, endDiastole: ed } });
  assert.equal(display(...point, q), false, 'the peak protruded into the fat in this section');
  assert.ok(display(-2.854, 5.888, 1.438, q) && q.structure === Structure.RvWall,
    'the adjacent compact infundibulum remains visible');
});

test('early diastolic pressure indents the CT RV wall while its tricuspid insertion follows the ring', async () => {
  const volume = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('pericardial-effusion-tamponade'), REST_PATIENT);
  const at = (phase: number) => computeHeartPose(heart, cycleStateAt(tables, phase));
  const ed = at(0);
  const peak = Array.from({ length: 80 }, (_, i) => at(i / 80)).reduce((a, b) =>
    a.rvCollapse > b.rvCollapse ? a : b);
  assert.ok(peak.rvCollapse > 0.5);
  const ct = volumeHeart(volume, heart, ed);
  const [ringX, y, ringZ] = ct.gpu().rvInlet;
  const x = ringX - 0.35 * heart.anatomy.rv.basalDiameterCm;
  const movingRingZ = ringZ + ct.motionParams(peak, ed).sR;
  const compressed = ct.toReference(peak, ed);
  const control = ct.toReference({ ...peak, rvCollapse: 0 }, ed);
  const difference = (z: number) => {
    const a = { x: 0, y: 0, z: 0, twist: 0 }, b = { ...a };
    compressed(x, y, z, a);
    control(x, y, z, b);
    return Math.hypot(a.x - b.x, a.y - b.y);
  };
  assert.ok(difference(movingRingZ) < 0.15, 'the pressure response stays small at the insertion');
  assert.ok(difference(movingRingZ + 2) > 0.4, 'the mobile body retains the early diastolic collapse');
});

test('CT pressure overload enlarges the RV body at diastole and reduces fractional emptying in 3D', async () => {
  const model = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const sample = (id: string) => {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const ed = computeHeartPose(heart, cycleStateAt(tables,0));
    const end = computeHeartPose(heart, cycleStateAt(tables,tables.timings.pulmonaryCloseS/tables.rrS));
    const ct = volumeHeart(model,heart,ed);
    const q = makeSample();
    const count = (pose: typeof ed) => {
      const classify = ct.classifier({apparatus:pose, motion:{pose, endDiastole:ed}});
      let cells = 0;
      const step = 0.32;
      for (let z=-2; z<13; z+=step) for (let y=-7; y<9; y+=step) for (let x=-12; x<6; x+=step) {
        if (classify(x,y,z,q) && (q.structure===Structure.RvCavity ||
          q.structure===Structure.ModeratorBand || q.structure===Structure.RvPapillary)) cells++;
      }
      return cells * step**3;
    };
    const edMl = count(ed), strokeMl = edMl - count(end);
    assert(Math.abs(strokeMl - heart.rvReferenceEjection!.strokeMl) < 8, id + ' stroke volume');
    return {edMl, fractionalEmptying:strokeMl/edMl};
  };
  const normal = sample('normal-excellent-window');
  const pressure = sample('pulmonary-hypertension-rv');
  assert(pressure.edMl > normal.edMl * 1.2);
  assert(pressure.fractionalEmptying < normal.fractionalEmptying);
});

test('the CT septum carries a reference layer on the RV side at diastole and systole', async () => {
  const model = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const ct = volumeHeart(model, heart, ed);
  const hit = makeSample();
  for (const phase of [0, tables.timings.pulmonaryCloseS/tables.rrS]) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const classify = ct.classifier({apparatus: pose, motion: {pose, endDiastole: ed}});
    let outer = 0, inner = 0;
    for (let z = 0; z < 10; z += 0.33) for (let y = -5; y < 6; y += 0.33) for (let x = -8; x < 3; x += 0.33) {
      if (!classify(x, y, z, hit) || hit.structure !== Structure.LvWallSeptal) continue;
      if (hit.transmural > 0.5 && hit.transmural < 1) outer++;
      if (hit.transmural >= 0 && hit.transmural <= 0.5) inner++;
    }
    assert.ok(outer > 10 && inner > 10, 'both septal layers at phase ' + phase);
  }
});

test('dilating the CT RV preserves its distal myocardial attachment in the shared native apical cap', async () => {
  const model = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const h = model.header, mesh = meshFrame(h), k = atlasMarks(heart, ed).lvLength / mesh.far;
  const labels = model.labels.slice(), [nx, ny] = h.dims;
  // Measure along the native LV long axis. Width and tilt of the displayed apical sector are immaterial.
  const distal = () => {
    let tip = -Infinity;
    for (let n = 0; n < labels.length; n++) {
      if (labels[n] !== 32) continue;
      const i = n % nx, j = Math.floor(n/nx) % ny, z = Math.floor(n/(nx*ny));
      const along = (i*mesh.ez[0] + j*mesh.ez[1] + z*mesh.ez[2]) * h.voxelMm;
      tip = Math.max(tip, along);
    }
    return tip;
  };
  volumeFields(h, labels, () => {
    const reference = distal();
    assert.ok(Number.isFinite(reference));
    const fixed = labels.slice();
    fitCtRightVentricle(h, labels, k, heart.anatomy.rv.basalDiameterCm, heart.anatomy.rv.lengthCm);
    assert.ok(Math.abs(distal() - reference) <= 2 * h.voxelMm, 'apical tip stays within two native voxels');
    for (let i = 0; i < labels.length; i++)
      if (fixed[i] === 1 || fixed[i] === 31) assert.equal(labels[i], fixed[i], 'native LV wall and cavity');
  });
});
