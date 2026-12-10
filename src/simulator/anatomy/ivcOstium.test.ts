import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { add, cross, normalize, scale, sub, v3 } from '@/core/vec3';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { ExperimentalLoaders } from '@/simulator/core/experimentalLoaders';
import { anchorsCached } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose } from './heartModel';
import { makeSample, Structure, Tissue } from './tissue';

test('the native cava opens into the right atrium during a normal sniff', async () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), {
    ...REST_PATIENT, position: 'subcostal-supine', respiration: 'inspiration',
  });
  const loaders = new ExperimentalLoaders(
    async (path) => Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
    () => {},
  );
  await loaders.roderoReady('rodero', heart, tables, thorax);
  const native = loaders.roderoHeart('rodero', heart, tables, thorax);
  assert(native?.vh.ivcOffset);
  const { ivcA, ivcB, ivcR } = anchorsCached(heart);
  const mouth = add(ivcA, v3(...native.vh.ivcOffset));
  const axis = normalize(sub(ivcB, ivcA));
  const station = add(mouth, scale(axis, 1.7));
  // The marked disconnected frame in the original centreline cine.
  const pose = computeHeartPose(heart, cycleStateAt(tables, 0.4905380824));
  const classify = native.vh.classifier({ apparatus: pose, motion: { pose, endDiastole: native.endDiastole } });
  const sample = makeSample();
  const blood = (x: number, y: number, z: number) =>
    classify(x, y, z, sample) && sample.tissue === Tissue.Blood ? sample.structure : Structure.None;

  const normal = normalize(cross(axis, v3(0, 0, 1)));
  const spacing = 0.01;
  let width = 0;
  for (let i = -120; i <= 120; i++) {
    const p = add(station, scale(normal, i * spacing));
    if (blood(p.x, p.y, p.z) === Structure.Ivc) width += spacing;
  }
  assert.ok(Math.abs(width - 2 * ivcR * (1 - pose.ivcCollapse)) < 0.025, `${width} cm`);

  // Traverse the same three-dimensional blood lumen from the measuring station.
  // Sampling the volume avoids assuming a single B-mode plane cuts the ostium.
  const radius = 38, size = 2 * radius + 1, step = 0.055;
  const plane = size * size;
  const seen = new Uint8Array(size ** 3);
  const ix = Math.round((station.x - mouth.x) / step) + radius;
  const iy = Math.round((station.y - mouth.y) / step) + radius;
  const iz = Math.round((station.z - mouth.z) / step) + radius;
  const start = ix + size * iy + plane * iz;
  const pending = [start];
  seen[start] = 1;
  while (pending.length) {
    const k = pending.pop()!;
    const x = k % size, y = Math.floor(k / size) % size, z = Math.floor(k / plane);
    const structure = blood(mouth.x + (x - radius) * step, mouth.y + (y - radius) * step, mouth.z + (z - radius) * step);
    if (structure === Structure.RaCavity) return;
    if (structure !== Structure.Ivc) continue;
    const adjacent = [
      x > 0 ? k - 1 : -1, x < size - 1 ? k + 1 : -1,
      y > 0 ? k - size : -1, y < size - 1 ? k + size : -1,
      z > 0 ? k - plane : -1, z < size - 1 ? k + plane : -1,
    ];
    for (const next of adjacent) {
      if (next < 0 || seen[next]) continue;
      seen[next] = 1;
      pending.push(next);
    }
  }
  assert.fail('The IVC blood does not meet right atrial blood during the sniff');
});
