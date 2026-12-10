import { readFile } from 'node:fs/promises';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { diaphragmMapY, diaphragmY, skinZ } from './thoraxModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { computeHeartPose } from './heartPose';
import { diaphragmAtRvScale } from './diaphragm';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure } from './tissue';
import { ExperimentalLoaders } from '../core/experimentalLoaders';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ctAtrialSeptumDistance, fitCtAtrium } from './volume/fitAtrium';
import { fitCtLeftAtrialShoulder } from './volume/leftAtrialShoulder';
import type { LabelVolumeHeader } from './volume/volumeFields';
import { loadRoderoVolume } from './roderoAsset';
import { analyticAtrialVolumes, volumeHeart } from './volumeHeart';
import { atrialReferenceHeart } from './anchors';

test('CT atrial fitting resizes only the atrial family and preserves the mitral insertion', () => {
  const n = 52;
  const h: LabelVolumeHeader = {
    dims: [n, n, n],
    origin: [0, 0, 0],
    voxelMm: 1,
    landmarks: {
      mitral: [25, 26, 19],
      tricuspid: [11, 24, 17],
      aortic: [22, 17, 17],
      pulmonary: [16, 15, 16],
      apex: [26, 25, 1],
    },
  };
  const raw = new Uint8Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const i = (z * n + y) * n + x;
        const d = ((x - 25) / 12) ** 2 + ((y - 26) / 10) ** 2 + ((z - 30) / 13) ** 2;
        if (d < 1) raw[i] = 33;
        else if (d < 1.25) raw[i] = 3;
        if (z >= 26 && z < 35 && x > 32 && (z - 30) ** 2 + (y - 27) ** 2 < 8) raw[i] = 12;
        if (z < 19 && (x - 25) ** 2 + (y - 26) ** 2 < 56) raw[i] = z === 18 ? 7 : 31;
      }
  const original = raw.reduce((n, l) => n + Number(l === 33), 0) / 1000;
  for (const factor of [0.62, 1.22]) {
    const fitted = raw.slice(),
      target = original * factor;
    fitCtAtrium(h, fitted, 0.1, target, 'la');
    const ml = fitted.reduce((n, l) => n + Number(l === 33), 0) / 1000;
    assert.ok(Math.abs(ml - target) / target < 0.04, String(ml));
    assert.ok(fitted.includes(12));
    for (let i = 0; i < raw.length; i++)
      if (raw[i] === 7 || raw[i] === 31) assert.equal(fitted[i], raw[i]);
  }
});

test('the CT right atrial fit preserves tricuspid, ventricular and contralateral labels', () => {
  const n = 48;
  const h: LabelVolumeHeader = {
    dims: [n, n, n],
    voxelMm: 1,
    origin: [0, 0, 0],
    landmarks: {
      mitral: [32, 25, 18],
      tricuspid: [21, 25, 18],
      aortic: [30, 18, 19],
      pulmonary: [18, 17, 18],
      apex: [29, 23, 1],
    },
  };
  const raw = new Uint8Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const k = (z * n + y) * n + x,
          d = ((x - 21) / 12) ** 2 + ((y - 25) / 11) ** 2 + ((z - 27) / 11) ** 2;
        if (d < 1) raw[k] = 34;
        else if (d < 1.28) raw[k] = 4;
        if (x > 34 && d < 1.7) raw[k] = 33;
        if (z <= 18 && (x - 21) ** 2 + (y - 25) ** 2 < 46) raw[k] = z === 18 ? 38 : 32;
        if (z > 33 && (x - 19) ** 2 + (y - 23) ** 2 < 8) raw[k] = 16;
      }
  const original = raw.reduce((n, l) => n + Number(l === 34), 0) / 1000;
  for (const share of [0.68, 1.22]) {
    const labels = raw.slice();
    fitCtAtrium(h, labels, 0.1, share * original, 'ra');
    const ml = labels.reduce((n, l) => n + Number(l === 34), 0) / 1000;
    assert(Math.abs(ml / (share * original) - 1) < 0.05);
    assert(labels.includes(16) && labels.includes(4));
    for (let k = 0; k < raw.length; k++)
      if ([33, 38, 32].includes(raw[k]!)) assert.equal(labels[k], raw[k]);
  }
});

test('shrinking both CT reservoirs retains their native shared septum and both volume targets', () => {
  const n = 62;
  const h: LabelVolumeHeader = {
    dims: [n, n, n], origin: [0, 0, 0], voxelMm: 1,
    landmarks: { mitral: [45, 30, 16], tricuspid: [15, 30, 16], apex: [40, 27, 0],
      aortic: [34, 18, 18], pulmonary: [19, 14, 20] },
  };
  const raw = new Uint8Array(n ** 3);
  for (let z = 7; z < 54; z++) for (let y = 8; y < 51; y++) for (let x = 4; x < 58; x++) {
    const left = x >= 31;
    const r = ((x - (left ? 39 : 22)) / 15) ** 2 + ((y - 30) / 13) ** 2 + ((z - 31) / 15) ** 2;
    if (r < 1.2) raw[(z * n + y) * n + x] = r < 1 && Math.abs(x - 30.5) > 1 ? (left ? 33 : 34) : (left ? 3 : 4);
  }
  const fitted = raw.slice();
  const septum = ctAtrialSeptumDistance(h, raw);
  const ml = (labels: Uint8Array, body: number) => labels.reduce((count, l) => count + Number(l === body), 0) / 1000;
  const targets = [ml(raw, 33) * 0.56, ml(raw, 34) * 0.66];
  fitCtAtrium(h, fitted, 0.1, targets[0]!, 'la', septum);
  fitCtAtrium(h, fitted, 0.1, targets[1]!, 'ra', septum);
  assert(septum.filter(d => d === 0).length > 300);
  for (let i = 0; i < raw.length; i++) if (septum[i] === 0) assert.equal(fitted[i], raw[i]);
  targets.forEach((target, side) => {
    const measured = ml(fitted, 33 + side);
    // The solver counts eight 1-mm³ voxels per calibration sample.
    assert(Math.abs(measured - target) <= 0.05 * target + 0.008, `reservoir ${side}: ${measured} vs ${target} mL`);
  });
});

test('Rodero uses its calibrated atrial geometry for labels and for motion throughout the beat', async () => {
  const { heart, tables } = buildCaseModels(loadCaseById('aortic-stenosis-severe'), REST_PATIENT);
  const reference = atrialReferenceHeart(heart);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  assert.notEqual(analyticAtrialVolumes(heart, ed).la, analyticAtrialVolumes(reference, ed).la);
  const volume = await loadRoderoVolume(
    async (path) => Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
  );
  const actual = volumeHeart(volume, heart, ed);
  const expected = volumeHeart(volume, reference, ed);
  assert.deepEqual(actual.gpu().labels, expected.gpu().labels);
  for (const phase of [0, 0.34, 0.58, 0.82]) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    assert.deepEqual(actual.motionParams(pose, ed), expected.motionParams(pose, ed));
  }
});

test('fitting the native posterior LA wall keeps muscle between blood and pleura and the adjacent venous ostium open', async () => {
  const volume = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT);
  const { labels, dims } = volumeHeart(volume, heart, computeHeartPose(heart, cycleStateAt(tables, 0))).gpu();
  const at = (x: number, y: number, z: number) => labels[(z * dims[1] + y) * dims[0] + x];
  // Native voxels registered to the A4C free wall at +4°. In the 3D plane 3.9 mm
  // behind the sector these two faces jumped directly from atrial blood to exterior.
  for (const x of [40, 41]) {
    assert.equal(at(x, 90, 97), 33, 'atrial blood');
    assert.equal(at(x, 91, 97), 3, 'posterior muscle');
    assert.equal(at(x, 90, 98), 3, 'posterior muscle');
  }
  assert.equal(at(40, 92, 99), 0, 'space external to the native wall');
  assert.equal(at(46, 95, 88), 14, 'pulmonary venous blood');
  assert.equal(at(47, 95, 88), 33, 'mouth open to the LA');
});

test('the selected Rodero shoulder joins blood to muscle at the lateral recess and leaves custom volumes alone', async () => {
  const source = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT);
  const { dims, labels } = volumeHeart(source, heart, computeHeartPose(heart, cycleStateAt(tables, 0))).gpu();
  // Native 1 mm section through the former notch on the atrial side of the lateral mitral hinge.
  const start = (97 * dims[1] + 95) * dims[0];
  assert.deepEqual(Array.from(labels.slice(start + 88, start + 94)), [33, 33, 33, 3, 3, 0]);
  // A different fitted field of the same dimensions must never accept an atlas edit.
  const different = new Uint8Array(labels.length).fill(3);
  assert.equal(fitCtLeftAtrialShoulder(source.header, different), different);
  assert.ok(different.every(value => value === 3));
});

test('the oblique A4C atrial roof separates blood from the exterior in severe aortic regurgitation', async () => {
  const source = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT);
  const { dims, labels } = volumeHeart(source, heart, computeHeartPose(heart, cycleStateAt(tables, 0))).gpu();
  const at = (x: number, y: number, z: number) => labels[x + dims[0] * (y + dims[1] * z)];
  // Independent material samples on two rays of the registered A4C plane at −4°.
  // Read both sides of the endocardium: filling the entire sector would also fail.
  assert.deepEqual([at(64, 98, 74), at(63, 99, 76), at(61, 101, 78)], [33, 33, 3]);
  assert.deepEqual([at(68, 99, 76), at(67, 100, 77), at(65, 103, 80)], [33, 33, 3]);
  assert.ok([0, 254].includes(at(60, 102, 79)!));
  assert.ok([0, 254].includes(at(64, 104, 80)!));

  // Follow the lateral limit in the plane of the atrioventricular groove.
  assert.deepEqual([at(86, 96, 75), at(88, 97, 76)], [33, 3]);
  assert.ok([0, 254].includes(at(94, 99, 78)!));
});

test('the native diaphragm supports the dilated right heart and recedes at the left costal margin', async () => {
  const { heart, thorax, tables } = buildCaseModels(
    loadCaseById('pulmonary-hypertension-rv'),
    REST_PATIENT,
  );
  const loaders = new ExperimentalLoaders(
    async (path) =>
      Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
    () => {},
  );
  await loaders.roderoReady('rodero', heart, tables, thorax);
  const native = loaders.roderoHeart('rodero', heart, tables, thorax);
  assert(native);
  const fitted = { ...thorax, diaphragmMap: native.diaphragm };
  // At the marked apical spur the projected native contact extended just
  // below the left inner chest wall, although this is beside the cardiac cap.
  const [x, y, z] = [6.204, -4.324, -3.286] as const;
  assert(skinZ(fitted, x, y) - z > fitted.chestWall);
  assert(diaphragmMapY(native.diaphragm, x, z) > y);
  assert(diaphragmY(fitted, x, z) < y - 0.2);

  // Samples on two subcostal lines immediately before the native atrial free wall.
  for (const [x, y, z] of [
    [-1.6, -4.1, -4.9],
    [-1.8, -3.9, -5.3],
  ] as const) {
    assert(diaphragmY(fitted, x, z) > y);
  }
});

test('the central subcostal ray keeps the diaphragmatic support and still sees the lateral lung', async () => {
  const { heart, thorax, tables } = buildCaseModels(
    loadCaseById('normal-excellent-window'),
    { ...REST_PATIENT, position: 'subcostal-supine' },
  );
  const loaders = new ExperimentalLoaders(
    async (path) =>
      Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
    () => {},
  );
  await loaders.roderoReady('rodero', heart, tables, thorax);
  const native = loaders.roderoHeart('rodero', heart, tables, thorax);
  assert(native);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0.48778560325482084));
  const diaphragmMap = diaphragmAtRvScale(native.diaphragm, heartPose.rvScale);
  const classify = sceneClassifier({
    heart,
    heartPose,
    thorax: { ...thorax, diaphragmMap },
    heartClassifier: native.vh.classifier({
      apparatus: heartPose,
      motion: { pose: heartPose, endDiastole: native.endDiastole },
    }),
  });
  // Registered torso coordinates in the healthy Rodero cine at frame 7.
  const points = [
    [1.72274677, -3.81119299, -4.83300488, Structure.RvWall],
    [2.05059270, -2.19694565, -6.29133358, Structure.LvWallSeptal],
    [3.65553449, 1.54910199, -9.66571262, Structure.Lung], // adjacent ray at the lateral pleura
  ] as const;
  const sample = makeSample();
  classify(1.67058946, -4.06800506, -4.60099805, sample); // false lung entry at 5.975 cm
  assert([Structure.Liver, Structure.Diaphragm, Structure.PericardialFat].includes(sample.structure));
  for (const [x, y, z, structure] of points) {
    classify(x, y, z, sample);
    assert.equal(sample.structure, structure);
  }
});

test('the hepatic dome follows the anterior RV contact while its myocardial boundary stays registered', async () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), {
    ...REST_PATIENT, position: 'subcostal-supine',
  });
  const loaders = new ExperimentalLoaders(
    async (path) =>
      Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
    () => {},
  );
  await loaders.roderoReady('rodero', heart, tables, thorax);
  const native = loaders.roderoHeart('rodero', heart, tables, thorax);
  assert(native);
  assert.equal(diaphragmAtRvScale(native.diaphragm, native.endDiastole.rvScale), native.diaphragm);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0.5360328666826174));
  const heartClassifier = native.vh.classifier({
    apparatus: heartPose,
    motion: { pose: heartPose, endDiastole: native.endDiastole },
  });
  const sample = makeSample();
  const points = [
    [2.11815891, -4.50399635, -5.25754565], // foreground of the RV, frame 80 / ray 105
    [2.22718761, -4.18687525, -5.62841888],
  ] as const;
  const structures = (diaphragmMap: typeof native.diaphragm) => {
    const classify = sceneClassifier({ heart, heartPose, thorax: { ...thorax, diaphragmMap }, heartClassifier });
    return points.map(([x, y, z]) => { classify(x, y, z, sample); return sample.structure; });
  };
  assert.deepEqual(structures(native.diaphragm), [Structure.PericardialFat, Structure.RvWall]);
  assert.deepEqual(structures(diaphragmAtRvScale(native.diaphragm, heartPose.rvScale)), [Structure.Liver, Structure.RvWall]);
});
