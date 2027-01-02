import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { add, cross, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { rootBend } from './classify/root';
import { ROOT_EXCURSION } from './heartFrame';
import { anchorsCached, classifyHeart, computeHeartPose, heartToTorso } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure as S } from './tissue';

type Models = ReturnType<typeof buildCaseModels>;

// Sample the clinical cut, not an idealised plane normal to the valve.
function section({ heart, thorax, tables }: Models, view: string, phase: number) {
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const { control } = resolveClinicalAcquisition(view, heart, thorax, tables);
  const b = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const normal = cross(b.lateral, b.forward);
  const classify = sceneClassifier({ heart, thorax, heartPose: hp }, { skipNormals: true });
  const sample = makeSample();
  const torso = (p: Vec3) => heartToTorso(heart.frame, { ...p, x: p.x + hp.swingX });
  const offset = (p: Vec3) => dot(sub(torso(p), b.origin), normal);
  const around = (p: Vec3) => {
    const centre = sub(torso(p), scale(normal, offset(p)));
    return (x: number, y: number) => {
      const q = add(centre, add(scale(b.lateral, x), scale(b.forward, y)));
      classify(q.x, q.y, q.z, sample);
      return sample.structure;
    };
  };
  return { hp, offset, around };
}

test('37B · closed aortic contacts reach all three posts at ES and residual openings stay patent', () => {
  for (const { id } of listCases()) {
    const m = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const a = anchorsCached(m.heart);
    const { hp, offset, around } = section(m, 'psax-av', m.tables.endSystoleS / m.tables.rrS);
    const centre = add(a.avCenter, { x: 0, y: 0, z: hp.zAnn * ROOT_EXCURSION });
    const axis = (t: number) => add(add(centre, scale(a.avAxis, t)), scale(a.avBend, rootBend(t)));
    // Intersect the bent root axis with the actual steered plane.
    const slope = offset(axis(1)) - offset(centre);
    let t = -offset(centre) / slope;
    for (let i = 0; i < 5; i++) t -= offset(axis(t)) / slope;
    const at = around(axis(t));
    if (hp.valves.aortic.open > 0) {
      assert.notEqual(at(0, 0), S.AorticValve, id);
      continue;
    }
    assert.equal(at(0, 0), S.AorticValve, id);
    for (let i = 1; i <= 10; i++) {
      const r = i / 10;
      let previous = at(r, 0), arms = 0;
      for (let j = 1; j <= 180; j++) {
        const angle = j * Math.PI / 90;
        const next = at(r * Math.cos(angle), r * Math.sin(angle));
        if (next === S.AorticValve && previous !== next) arms++;
        previous = next;
      }
      assert.equal(arms, 3, id + ' at radius ' + r);
    }
  }
});

// Flood the connected orifice from its centre. The principal moments
// measure aspect without imposing a probe rotation or fitting a polygon.
function orifice(at: (x: number, y: number) => S) {
  const pitch = 0.025, n = 213, mid = (n - 1) / 2;
  const seen = new Uint8Array(n * n), queue = [mid * n + mid];
  let area = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
  for (const i of queue) {
    if (seen[i]) continue;
    seen[i] = 1;
    const x = i % n - mid, y = Math.floor(i / n) - mid;
    const s = at(x * pitch, y * pitch);
    if (s === S.MitralAnterior || s === S.MitralPosterior) continue;
    assert.ok(Math.max(Math.abs(x), Math.abs(y)) < mid, 'open commissure');
    area++;
    sx += x;
    sy += y;
    xx += x * x;
    xy += x * y;
    yy += y * y;
    queue.push(i - n, i + n, i - 1, i + 1);
  }
  assert.ok(area > 0);
  xx -= sx * sx / area;
  yy -= sy * sy / area;
  xy -= sx * sy / area;
  const d = Math.hypot(xx - yy, 2 * xy);
  return {
    cm2: area * pitch * pitch,
    ratio: Math.sqrt((xx + yy + d) / (xx + yy - d)),
    // Zero for a filled ellipse. Penalises angular lobes and recesses.
    excess: 4 * Math.PI * Math.sqrt(xx * yy - xy * xy) / (area * area) - 1,
  };
}

test('37B · the E-wave orifice is elongated and enclosed, including MVP and fused MS', t => {
  for (const { id } of listCases()) {
    const m = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const tm = m.tables.timings;
    const { hp, around } = section(m, 'psax-mv', (tm.mitralOpenS + tm.eAccelS) / m.tables.rrS);
    const mv = hp.valves.mitral;
    const o = orifice(around({ x: mv.cx, y: mv.cy, z: mv.cz + 1.4 }));
    t.diagnostic(JSON.stringify({ id, ...o }));
    assert.ok(o.ratio >= 1.65 && o.ratio <= 1.90, id);
    if (id === 'normal-excellent-window') assert.ok(o.cm2 >= 4.3 && o.cm2 <= 4.8 && o.excess < 0.015);
    if (id === 'mitral-stenosis-severe') assert.ok(o.cm2 >= 1.17 && o.cm2 <= 1.25);
  }
});

test('37B · the lateral RA folds between two shoulders at ED and recovers at ES', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('pericardial-effusion-tamponade'), REST_PATIENT);
  const c = anchorsCached(heart).raCenter, sample = makeSample();
  function indentation(phase: number) {
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    function extent(dz: number) {
      for (let i = 300; i > 0; i--) {
        const x = hp.swingX + c.x - i / 100;
        if (classifyHeart(heart, hp, x, c.y, c.z + dz, sample) && sample.structure === S.RaCavity) return i / 100;
      }
      assert.fail('RA obliterated');
    }
    return (extent(-0.9) + extent(0.9)) / 2 - extent(0);
  }
  assert.ok(indentation(0) > 0.35);
  assert.ok(indentation(tables.endSystoleS / tables.rrS) < 0);
});
