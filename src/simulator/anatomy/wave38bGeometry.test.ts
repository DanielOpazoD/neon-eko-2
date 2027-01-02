import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { add, dot, scale, sub } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyInferiorCava, ivcDistance } from './classify/atriaVessels';
import { anchorsCached, computeHeartPose, heartToTorso } from './heartModel';
import { mitralLeafletPoint, type MitralValve } from './mitralValve';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure, Tissue } from './tissue';
import { skirtOffset } from './valveSkirt';

function models(id: string) {
  return buildCaseModels(loadCaseById(id), REST_PATIENT);
}

// Measure in the moving annular frame. In SAM it is the belly of A2
// that meets P2. A distance between the two tips misses that contact.
function profile(mv: MitralValve, leaflet: 0 | 1) {
  const p: number[] = [];
  return Array.from({ length: 101 }, (_, i) => {
    mitralLeafletPoint(mv, leaflet, 0, i / 100, p);
    return {
      v: (p[0]! - mv.cx) * mv.ux + (p[1]! - mv.cy) * mv.uy,
      z: p[2]! - mv.cz,
    };
  });
}

test('38B · P2 approaches the AML belly during SAM while the tip reaches the outflow', () => {
  const { heart, tables } = models('hocm-sam');
  const { ejectionStartS: start, ejectionEndS: end } = tables.timings;
  for (const f of [0.40, 0.55, 0.70, 0.85]) {
    const phase = (start + f * (end - start)) / tables.rrS;
    const { mitral } = computeHeartPose(heart, cycleStateAt(tables, phase)).valves;
    const a = profile(mitral, 0), p = profile(mitral, 1)[100]!;
    const gap = Math.min(...a.map(q => Math.hypot(q.v - p.v, q.z - p.z)));
    assert.ok(gap < 0.21, `SAM at ${f} of ejection, gap ${gap} cm`);
    assert.ok(a[100]!.v > a[0]!.v + 1);
  }
});

test('38B · symmetric apical tethering and a returning P2 hood have distinct end-systolic profiles', () => {
  function atClosure(id: string) {
    const { heart, tables } = models(id);
    return computeHeartPose(heart, cycleStateAt(tables, tables.endSystoleS / tables.rrS)).valves.mitral;
  }
  const mr = atClosure('hfref-severe-mr');
  const a = profile(mr, 0)[100]!, p = profile(mr, 1)[100]!;
  assert.ok(Math.min(a.z, p.z) > 1.4 && Math.abs(a.z - p.z) < 0.1);
  assert.ok(a.v > p.v, 'the regurgitant opening must remain patent');
  const mvp = atClosure('mvp-primary-mr'), p2 = profile(mvp, 1);
  const crest = Math.min(...p2.map(q => q.z));
  assert.ok(crest < -0.3 && p2[100]!.z > 0.4);
  assert.ok(profile(mvp, 0)[100]!.z - p2[100]!.z > 0.15);
});

test('38B · the rheumatic dome bows anteriorly with a restricted posterior leaflet', () => {
  const { heart, tables } = models('mitral-stenosis-severe');
  const phase = (tables.timings.mitralOpenS + tables.timings.eAccelS) / tables.rrS;
  const { mitral } = computeHeartPose(heart, cycleStateAt(tables, phase)).valves;
  function bow(l: 0 | 1) {
    const points = profile(mitral, l), base = points[0]!, tip = points[100]!;
    const dv = tip.v - base.v, dz = tip.z - base.z;
    return Math.max(...points.map(p => ((p.v - base.v) * dz - (p.z - base.z) * dv) / Math.hypot(dv, dz)));
  }
  assert.ok(bow(0) > 0.46 && bow(1) < 0.10);
});

test('38B · the anterior TV attachment crosses the clinical PSAX-AV cut at peak and end systole', () => {
  for (const { id } of listCases()) {
    const { heart, thorax, tables } = models(id);
    const { control } = resolveClinicalAcquisition('psax-av', heart, thorax, tables);
    const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
    const { ejectionStartS: start, ejectionEndS: end } = tables.timings;
    for (const time of [start + 0.4 * (end - start), tables.endSystoleS]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, time / tables.rrS));
      const { tv, mitral } = hp.valves;
      const offset = tv.cz + skirtOffset(tv, 0) - mitral.cz;
      assert.ok(offset >= 0.5 && offset <= 0.8, `${id} septal offset ${offset}`);
      const centre = heartToTorso(heart.frame, { x: tv.cx + hp.swingX, y: tv.cy, z: tv.cz });
      const d = sub(centre, beam.origin);
      const origin = add(beam.origin, add(scale(beam.lateral, dot(d, beam.lateral)), scale(beam.forward, dot(d, beam.forward))));
      const at = sceneClassifier({ heart, thorax, heartPose: hp }, { skipNormals: true });
      const sample = makeSample();
      let count = 0;
      for (let i = -38; i <= 38; i++) for (let j = -38; j <= 38; j++) {
        const p = add(origin, add(scale(beam.lateral, i * 0.08), scale(beam.forward, j * 0.08)));
        at(p.x, p.y, p.z, sample);
        if (sample.structure === Structure.TricuspidValve) count++;
      }
      assert.ok(count >= 12, `${id} at ${time} s, only ${count} TV samples`);
    }
  }
});

test('38B · a patent hepatic tributary extends beyond its original distal anchor', () => {
  for (const id of ['normal-excellent-window', 'hfref-severe-mr', 'pulmonary-hypertension-rv']) {
    const a = anchorsCached(models(id).heart), sample = makeSample();
    for (const t of [1, 1.15, 1.3, 1.45]) {
      const { x, y, z } = add(a.hvA, scale(sub(a.hvB, a.hvA), t));
      assert.ok(classifyInferiorCava(a, ivcDistance(a, 0, x, y, z), x, y, z, sample), id);
      assert.equal(sample.structure, Structure.HepaticVein, id);
      assert.equal(sample.tissue, Tissue.Blood, id);
    }
  }
});
