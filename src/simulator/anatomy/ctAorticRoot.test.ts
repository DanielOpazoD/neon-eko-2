import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot as dot3, length, orthonormalBasis, scale, sub as sub3 } from '@/core/vec3';
import { cycleStateAt } from '../cardiac-cycle/cycleModel';
import { AORTIC_ASCENDING_SEGMENTS, classifyAorticExtension } from './aorticExtension';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { ROOT_EXCURSION } from './heartFrame';
import { computeHeartPose } from './heartModel';
import { loadRoderoVolume } from './roderoAsset';
import { makeSample, Structure, Tissue } from './tissue';
import { cross, dot, sub, type V3 } from './volume/volumeFields';
import { volumeHeart } from './volumeHeart';

test('the native aortic sinuses descend with their hinge across the transverse CT lumen', async () => {
  const volume = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const es = computeHeartPose(heart, cycleStateAt(tables, 0.45));
  const ct = volumeHeart(volume, heart, ed);
  const plane = ct.aorticWarp(ed);
  assert.ok(plane);
  const { ex, ey, ez, origin } = ct.gpu().frame;
  const transverse = cross(plane.axis, [0, 0, 1]);
  const length = Math.hypot(...transverse);
  const u: V3 = [transverse[0] / length, transverse[1] / length, transverse[2] / length];
  const v = cross(plane.axis, u);
  const descent = ROOT_EXCURSION * (es.zAnn - ed.zAnn);
  assert.ok(descent > 0.8);
  const backward = ct.toReference(es, ed);
  const ref = { x: 0, y: 0, z: 0, twist: 0 };
  let samples = 0, maxError = 0;
  for (let i = -8; i <= 8; i++) {
    for (let j = -8; j <= 8; j++) {
      // The tissue selection comes directly from the ED voxels, independently of the motion field.
      const point = plane.centre.map((c, k) =>
        c + 0.65 * plane.axis[k]! + 0.2 * (i * u[k]! + j * v[k]!)) as V3;
      if (ct.labelAt(...point) !== 35) continue;
      const delta = sub(point, origin);
      const z = dot(delta, ez);
      backward(dot(delta, ex), dot(delta, ey), z + descent, ref);
      maxError = Math.max(maxError, Math.abs(ref.z - z));
      samples++;
    }
  }
  assert.ok(samples > 120, 'a transverse disc of native sinus blood was sampled');
  assert.ok(maxError < 0.1, 'within 1 mm of the registered hinge excursion, got ' + maxError + ' cm');
});

test('the distal Rodero lumen leads into the ascending aorta while keeping the native outer wall', async () => {
  const volume = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const es = computeHeartPose(heart, cycleStateAt(tables, 0.45));
  const ct = volumeHeart(volume, heart, ed);
  const attached = ct.aorticContinuation(ed);
  const moving = ct.aorticContinuation(es);
  assert.notEqual(attached, ed.aorta);
  assert.notEqual(moving, es.aorta);
  assert.equal(ct.aorticContinuation(ed), attached);
  assert.deepEqual(attached.geometry.arch.slice(AORTIC_ASCENDING_SEGMENTS),
    ed.aorta.geometry.arch.slice(AORTIC_ASCENDING_SEGMENTS));
  assert.deepEqual(attached.geometry.branches, ed.aorta.geometry.branches);
  const first = attached.geometry.arch[0]!.p;
  assert.ok(length(sub3(moving.geometry.arch[0]!.p, first)) > 0.4);
  assert.ok(dot3(sub3(attached.geometry.arch[1]!.p, first), attached.joinAxis) > 0);

  const n = attached.joinAxis;
  const { u, v } = orthonormalBasis(n);
  const section = add(first, scale(n, 0.25));
  const native = ct.classifier({ motion: { pose: ed, endDiastole: ed } });
  const joined = ct.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } });
  const raw = makeSample();
  const flow = makeSample();
  const result = makeSample();
  let nativeBlood = 0, overlapBefore = 0, overlapAfter = 0, exterior = 0;
  for (let i = -21; i <= 21; i++) {
    for (let j = -21; j <= 21; j++) {
      const { x, y, z } = add(add(section, scale(u, 0.1 * i)), scale(v, 0.1 * j));
      if (!native(x, y, z, raw) || raw.structure !== Structure.AorticRoot) continue;
      const present = classifyAorticExtension(attached, x, y, z, flow)
        && flow.structure === Structure.AscendingAorta && flow.tissue === Tissue.Blood;
      assert.ok(joined(x, y, z, result));
      assert.equal(result.structure, Structure.AorticRoot);
      if (raw.tissue === Tissue.Blood) {
        nativeBlood++;
        if (present) overlapAfter++;
        if (classifyAorticExtension(ed.aorta, x, y, z, flow) && flow.tissue === Tissue.Blood) overlapBefore++;
      } else if (raw.tissue === Tissue.VesselWall && !present) {
        exterior++;
        assert.equal(result.tissue, Tissue.VesselWall);
      }
      if (present) assert.equal(result.tissue, Tissue.Blood);
    }
  }
  assert.ok(nativeBlood > 400 && exterior > 50);
  assert.ok(overlapAfter > 0.8 * nativeBlood, `lumen overlap ${overlapAfter}/${nativeBlood}`);
  assert.ok(overlapAfter > 1.7 * overlapBefore, `registered ${overlapAfter} vs prior ${overlapBefore}`);
});
