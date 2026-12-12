// Probe, clock, patients and polar data come from the physical WebGL2 cine named in each check.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gunzipSync } from 'node:zlib';

const [source = '.', ...selected] = process.argv.slice(2);
const root = resolve(source);
const load = (file) => import(pathToFileURL(resolve(root, 'src', file + '.ts')));
const fixture = (file) => new URL('./fixtures/visual-cine/' + file, import.meta.url);
const scenes = JSON.parse(await readFile(fixture('scenes.json'), 'utf8'));

// Rebuild the anatomy at the phase of the recorded beam; the tissue answers
// must originate in the implementation under test, independently of the old B-mode gray.
async function sectionAt(scene) {
  const [
    { loadCaseById },
    models,
    { loadRoderoVolume },
    { volumeHeart },
    { cycleStateAt },
    { classifyHeart, computeHeartPose },
    { torsoToHeart },
    { makeSample },
  ] = await Promise.all([
    load('cases/index'),
    load('simulator/anatomy/caseModels'),
    load('simulator/anatomy/roderoAsset'),
    load('simulator/anatomy/volumeHeart'),
    load('simulator/cardiac-cycle/cycleModel'),
    load('simulator/anatomy/heartModel'),
    load('simulator/anatomy/heartFrame'),
    load('simulator/anatomy/tissue'),
  ]);
  const { heart, tables } = models.buildCaseModels(loadCaseById(scene.caseId), models.REST_PATIENT);
  const at = (phase) => computeHeartPose(heart, cycleStateAt(tables, phase));
  const pose = at(scene.phase);
  let tissue = (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q);
  if (scene.anatomy === 'rodero') {
    const volume = await loadRoderoVolume(
      async (file) => Uint8Array.from(await readFile(resolve(root, 'public', file))).buffer,
    );
    const endDiastole = at(0);
    tissue = volumeHeart(volume, heart, endDiastole).classifier({
      apparatus: pose,
      motion: { pose, endDiastole },
    });
  }
  const { beam, sector } = scene,
    sample = makeSample();
  return (x, y) => {
    const lateral = ((x - sector.apexX) / sector.pxPerCm) * (sector.invertLR ? -1 : 1),
      forward = (y - sector.apexY) / sector.pxPerCm;
    const p = beam.origin.map(
      (coord, k) => coord + lateral * beam.lateral[k] + forward * beam.forward[k],
    );
    const h = torsoToHeart(heart.frame, { x: p[0], y: p[1], z: p[2] });
    return tissue(h.x, h.y, h.z, sample) ? sample.structure : 0;
  };
}

async function apex() {
  const { sector } = scenes.apex,
    sample = await sectionAt(scenes.apex);
  // The apical cap in this focused RV plane is above the papillary muscles.
  const extra = new Set([0, 22, 25, 26, 27, 28, 45, 55, 56, 57]);
  const rv = new Set([7, 36, 41]),
    left = new Set([1, 2, 3, 4, 5, 6, 20]);
  const widths = [];
  let rowsWithBoth = 0;
  for (let y = 40; y <= 135; y++) {
    const line = Array.from({ length: 250 }, (_, i) => sample(125 + i, y));
    let start = -1,
      bestLength = 0,
      rightEdge = -1;
    for (let i = 0; i <= line.length; i++) {
      if (rv.has(line[i])) {
        if (start < 0) start = i;
      } else if (start >= 0) {
        if (i - start > bestLength) {
          bestLength = i - start;
          rightEdge = i;
        }
        start = -1;
      }
    }
    const end = line.findIndex((label, i) => i >= rightEdge && left.has(label));
    if (rightEdge < 0 || end < rightEdge) {
      widths.push(NaN);
      continue;
    }
    rowsWithBoth++;
    widths.push(line.slice(rightEdge, end).filter((label) => extra.has(label)).length / sector.pxPerCm);
  }
  let longest = 0;
  for (let i = 2; i < widths.length; i++) {
    const gap = Math.min(widths[i - 2], widths[i - 1], widths[i]);
    if (Number.isFinite(gap)) longest = Math.max(longest, gap);
  }
  assert.ok(rowsWithBoth >= 12, 'Missing RV or LV in the apical cap');
  assert.ok(
    longest <= 2 / sector.pxPerCm,
    'Extracardiac apical cleft ' + (10 * longest).toFixed(2) + ' mm',
  );
  console.log('Apical RV–LV clearance', (longest * 10).toFixed(2), 'mm;', rowsWithBoth, 'rows');
}

async function caliper() {
  const { polar } = scenes.caliper,
    size = polar.lines * polar.samples;
  const bytes = gunzipSync(await readFile(fixture('plax-101-106.gz')));
  assert.equal(bytes.length, 2 * size);
  const maps = [bytes.subarray(0, size), bytes.subarray(size)];
  const { computeAutoPlaxMeasurements } = await load('simulator/measurements/autoPlax');
  const s = scenes.caliper;
  const frames = s.clock.map((f, i) => ({
    ...f,
    formation: { anatomy: s.anatomy },
    spec: polar,
    structure: maps[i],
    acquisition: {
      modality: '2d',
      anatomy: s.anatomy,
      caseId: s.caseId,
      probe: s.probe,
      settings: s.settings,
      phaseMarks: s.phaseMarks,
    },
  }));
  const cine = {
    length: frames.length,
    select: (offset) => frames.at(offset - 1),
    findFrameOffset: (id) => {
      const i = frames.findIndex((f) => f.frameId === id);
      return i < 0 ? null : { offset: i - 1, frame: frames[i] };
    },
  };
  const result = computeAutoPlaxMeasurements(cine, frames[1], s.phaseMarks, s.sector, s.settings, true);
  const caliper = result.ok && result.calipers.find((c) => c.measurementId === 'lv-esd');
  assert.ok(caliper && caliper.frameId === 106, 'Missing ES caliper in the acquired frame');
  const { apexX, apexY, pxPerCm, invertLR } = caliper.sector;
  const point = ({ x, y }) => ({
    x: ((x - apexX) / pxPerCm) * (invertLR ? -1 : 1),
    y: (y - apexY) / pxPerCm,
  });
  const seg = { a: point(caliper.aPx), b: point(caliper.bPx), lengthCm: caliper.valueCm };
  const dx = (seg.b.x - seg.a.x) / seg.lengthCm,
    dy = (seg.b.y - seg.a.y) / seg.lengthCm;
  const labels = [];
  for (let i = 1; i <= 22; i++) {
    const x = seg.b.x + (dx * i) / 100,
      y = seg.b.y + (dy * i) / 100;
    const l = Math.floor((Math.atan2(x, y) / polar.sectorRad + 0.5) * polar.lines);
    const k = Math.floor((Math.hypot(x, y) * polar.samples) / polar.depthCm);
    labels.push(maps[1][l * polar.samples + k]);
  }
  const myocardial = labels.filter((s) => [2, 3, 4, 5, 6].includes(s)).length;
  assert.ok(
    myocardial >= labels.length * 0.7 && !labels.some((s) => [13, 14, 33, 52].includes(s)),
    'ES endpoint beyond LV wall: ' + labels.join(','),
  );
  // measured PLAX_EDD_Z_CM below the mitral ring since round 6, where the truth is taken (was 3.25 cm at the closed
  // leaflet tips; 10-case LVESD MAE 3.1 -> 2.0 %)
  assert.ok(Math.abs(seg.lengthCm - 3.65) < 0.06, 'ES diameter ' + seg.lengthCm);
  console.log(
    'LV ES',
    seg.lengthCm.toFixed(3),
    'cm;',
    myocardial + '/' + labels.length,
    'myocardial samples',
  );
}

async function cusps() {
  const s = scenes.cusps,
    tissue = await sectionAt(s);
  const fraction = (centre, label) => {
    let hits = 0;
    for (let i = -1; i <= 1; i++)
      for (let j = -1; j <= 1; j++)
        if (tissue(centre[0] + i * 0.25, centre[1] + j * 0.25) === label) hits++;
    return hits / 9;
  };
  const tips = s.formerContactsPx.map((p) => fraction(p, 17)),
    bodies = s.cuspBodiesPx.map((p) => fraction(p, 15));
  assert.ok(
    tips.length === 2 && tips.every((f) => f >= 0.8),
    'False valve material at former projections: ' + tips,
  );
  assert.ok(
    bodies.length === 2 && bodies.every((f) => f >= 0.8),
    'Missing one of the two acquired leaflets',
  );
  console.log('Aortic blood at prior projections', tips, '; cusp body support', bodies);
}

async function posteriorAtrium() {
  const scene = scenes.posteriorAtrium;
  const tissue = await sectionAt(scene);
  const { Structure } = await load('simulator/anatomy/tissue');
  const [left, middle, right] = scene.columnsPx.map((x) => {
    for (let y = scene.depthBandPx[1]; y >= scene.depthBandPx[0]; y -= 0.25) {
      if (tissue(x, y) === Structure.LaCavity) return y;
    }
    throw Error('Left atrial cavity absent from the recorded section');
  });
  const bowMm = (10 * (middle - (left + right) / 2)) / scene.sector.pxPerCm;
  assert.ok(bowMm >= 2 && bowMm <= 6, 'Posterior left atrial sagitta ' + bowMm.toFixed(2) + ' mm');
  console.log('Posterior left atrial sagitta', bowMm.toFixed(2), 'mm over the recorded 4 cm span');
}

const checks = { apex, caliper, cusps, posteriorAtrium };
for (const name of selected.length ? selected : Object.keys(checks)) {
  assert.ok(Object.hasOwn(checks, name), 'Unknown acquisition ' + name);
  await checks[name]();
}
