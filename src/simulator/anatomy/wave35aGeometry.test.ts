import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { ROOT_EXCURSION, torsoToHeart } from './heartFrame';
import { anchorsCached, computeHeartPose, heartToTorso } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure as S, Tissue } from './tissue';

// Read the physical acquisition plane, including its steering, rather than
// an ideal section through the valve axis. Use the same pitch in both axes.
function slice(id: string, view: string, systole: boolean) {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const phase = systole ? tables.endSystoleS / tables.rrS : 0;
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const acq = resolveClinicalAcquisition(view, heart, thorax, tables);
  const b = beamFrameFromPose(poseFromControl(thorax, acq.control), 1);
  const classify = sceneClassifier({ heart, thorax, heartPose }), sample = makeSample();
  const mv = heartPose.valves.mitral, a = anchorsCached(heart);
  const centre = view === 'psax-av' ? add(a.avCenter, scale(a.avAxis, 1.3))
    : { x: mv.cx, y: mv.cy, z: mv.cz };
  if (view === 'psax-av') centre.z += heartPose.zAnn * ROOT_EXCURSION;
  centre.x += heartPose.swingX;
  const offset = sub(heartToTorso(heart.frame, centre), b.origin);
  const origin = add(b.origin, add(scale(b.forward, dot(offset, b.forward)), scale(b.lateral, dot(offset, b.lateral))));
  const at = (x: number, y: number): Vec3 => {
    const p = add(origin, add(scale(b.lateral, x), scale(b.forward, y)));
    classify(p.x, p.y, p.z, sample);
    return p;
  };
  return { at, sample, acq, mv, heart };
}

test('35A · the six sides of the three AR cusp pockets reach the sinuses at end systole', () => {
  const { at, sample, acq } = slice('aortic-regurgitation-severe', 'psax-av', true);
  assert.equal(acq.tiltDeg, -1.5);
  const h = 56, w = 2 * h + 1, pitch = 0.04, mask = new Uint8Array(w * w);
  for (let i = 0; i < mask.length; i++) {
    at((i % w - h) * pitch, (Math.floor(i / w) - h) * pitch);
    mask[i] = Number(sample.structure === S.AorticValve);
  }
  let sides = 0;
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start]) continue;
    const queue = [start];
    mask[start] = 0;
    let min = Infinity, max = 0;
    for (const i of queue) {
      const r = pitch * Math.hypot(i % w - h, Math.floor(i / w) - h);
      min = Math.min(min, r);
      max = Math.max(max, r);
      for (const j of [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]) {
        if (mask[i + j]) { mask[i + j] = 0; queue.push(i + j); }
      }
    }
    if (min < 0.55 && max > 1.75) sides++;
  }
  assert.equal(sides, 6);
  at(0, 0);
  assert.equal(sample.tissue, Tissue.Blood);
});

test('35A · P2 billows above the annular plane and returns to A2 in both clinical sections', () => {
  for (const view of ['plax', 'a4c']) {
    const { at, sample, mv, heart } = slice('mvp-primary-mr', view, true);
    let height = 0, contact = false;
    const anterior = new Set<number>(), posterior: number[] = [];
    for (let j = -40; j <= 40; j++) for (let i = -60; i <= 60; i++) {
      const p = at(i * 0.04, j * 0.04), key = j * 128 + i;
      if (sample.structure === S.MitralAnterior) anterior.add(key);
      if (sample.structure === S.MitralPosterior) {
        posterior.push(key);
        height = Math.max(height, mv.cz - torsoToHeart(heart.frame, p).z);
      }
    }
    for (const p of posterior) {
      if ([-128, -1, 1, 128].some(d => anterior.has(p + d))) contact = true;
    }
    assert.ok(height > 0.30 && contact, JSON.stringify({ view, height, contact }));
  }
});
