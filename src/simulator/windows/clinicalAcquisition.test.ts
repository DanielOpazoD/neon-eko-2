import assert from 'node:assert/strict';
import test from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { dot, radToDeg } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure as S, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { sliceHalfWidthCm } from '@/simulator/renderer/acoustic/beamWidth';
import { DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { clinicalFraming, frameClinicalControl, resolveClinicalAcquisition } from './clinicalAcquisition';
import { apicalBloodPath, heartSectionSampler } from './rightAtrialFocus';
import { canonicalControl, getViewTarget } from './viewTargets';

test('blood paths follow a bend across rays, reject tissue bridges and measure the narrowest passage', () => {
  const spec = { lines: 24, samples: 48, depthCm: 4.8, sectorRad: 1.2 };
  const measure = apicalBloodPath(spec);
  const labels = new Uint8Array(spec.lines * spec.samples);
  const fill = (l0: number, l1: number, j0: number, j1: number, s: S) => {
    for (let l = l0; l < l1; l++) labels.fill(s, l * spec.samples + j0, l * spec.samples + j1);
  };
  fill(1, 11, 3, 17, S.LvCavity);
  fill(4, 15, 17, 23, S.Lvot);
  fill(9, 20, 23, 31, S.AorticRoot);
  fill(13, 22, 31, 41, S.AscendingAorta);
  const tube = measure(labels, true);
  assert.ok(tube.radiusCm >= 0.16 && Math.abs(tube.lengthCm - 1) < 1e-6);
  fill(9, 14, 23, 24, S.AorticValve);
  assert.ok(measure(labels, true).radiusCm < tube.radiusCm);
  fill(14, 15, 23, 24, S.AorticValve);
  assert.equal(measure(labels, true).areaCm2, 0);
  fill(1, 11, 18, 35, S.LaCavity);
  for (const s of [S.MitralAnterior, S.MitralPosterior, S.Chordae, S.Lvot]) {
    fill(1, 11, 17, 18, s);
    assert.equal(measure(labels, false).areaCm2, 0);
  }
  fill(3, 9, 17, 18, S.LvCavity);
  assert.ok(measure(labels, false).radiusCm > 0);
});

test('the preset keeps one mitral cut and separates 2D framing from Doppler and manual settings', () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const mv = resolveClinicalAcquisition('psax-mv', heart, thorax, tables);
  assert.deepEqual(mv.baseControl, canonicalControl(getViewTarget('psax-mv'), heart, thorax));
  const es = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
  const { scan } = heartSectionSampler(heart, thorax, 'apical', undefined, false, { ...mv, lines: 128, samples: 224 });
  const labels = scan(mv.control, (x, y, z, q) => classifyHeart(heart, es, x, y, z, q));
  assert.ok(!labels.includes(S.RaCavity) && !labels.includes(S.TricuspidValve));
  const ar = loadCaseById('aortic-regurgitation-severe').anatomy;
  assert.equal(clinicalFraming('psax-av', ar).tiltDeg, -1.5);
  const av = clinicalFraming('psax-av', loadCaseById('pericardial-effusion-tamponade').anatomy);
  assert.equal(av.tiltDeg, 0);
  assert.equal(av.depthCm, 14);
  assert.equal(clinicalFraming('a3c', ar).sectorDeg, 96);
  assert.equal(clinicalFraming('a3c', ar, { modality: 'pw' }).steerDeg, 0);
  const custom = clinicalFraming('a5c', ar, { depthCm: 19, frequencyMHz: 3 });
  assert.equal(custom.depthCm, 19);
  assert.equal(custom.frequencyMHz, 3);
});

test('the clinical A5C preserves a connected systolic lumen and real LA blood at the acquired fan', t => {
  for (const { id } of listCases()) {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const acq = resolveClinicalAcquisition('a5c', heart, thorax, tables);
    const reference = beamFrameFromPose(poseFromControl(thorax, acq.baseControl));
    const beam = beamFrameFromPose(poseFromControl(thorax, acq.control));
    const angle = radToDeg(Math.acos(Math.min(1, Math.abs(dot(reference.normal, beam.normal)))));
    assert.ok(angle <= 6, id);
    const { ejectionStartS, ejectionEndS, mitralOpenS, eAccelS } = tables.timings;
    const ms = (ejectionStartS + ejectionEndS) / 2;
    const fan = polarSpecFor({ ...DEFAULT_ACQUISITION, ...acq }, 'high');
    const { scan, spec } = heartSectionSampler(heart, thorax, 'apical', undefined, true, { ...fan, sectorDeg: acq.sectorDeg });
    // Calcified cusps barely part: the jet crosses them, but no lumen as wide as the fan's lines does.
    const calcified = heart.anatomy.aorticValve.calcification >= 0.5;
    const blood = (s: number) => {
      const hp = computeHeartPose(heart, cycleStateAt(tables, s / tables.rrS));
      const labels = scan(acq.control, (x, y, z, q) => {
        const hit = classifyHeart(heart, hp, x, y, z, q);
        if (calcified && q.structure === S.AorticValve) q.structure = S.AorticRoot;
        else if (q.tissue !== Tissue.Blood) q.structure = S.None;
        return hit;
      });
      for (const chamber of [S.LaCavity, S.RaCavity, S.RvCavity]) {
        assert.ok(labels.filter(v => v === chamber).length > 100, `${id}: ${chamber} at ${s}s`);
      }
      return labels;
    };
    const path = apicalBloodPath(spec);
    const outflow = path(blood(ms), true);
    const inflow = path(blood(mitralOpenS + eAccelS), false);
    t.diagnostic(`${id}: ${angle.toFixed(2)}°, AscAo ${outflow.lengthCm.toFixed(2)} cm, radii ${outflow.radiusCm}/${inflow.radiusCm} cm`);
    // An effusion pushes the root about a centimetre towards the arc of the same fan.
    const floor = heart.anatomy.pericardium.effusionCm >= 1 ? 0.5 : 0.7;
    assert.ok(outflow.lengthCm > floor && outflow.areaCm2 > floor && outflow.radiusCm > 0, id);
    // Both walls still run side by side where the arc cuts them: the aorta leaves the image as an open tube.
    assert.ok(outflow.exitWidthCm > 1.2, `${id}: ${outflow.exitWidthCm.toFixed(2)} cm of open aorta at the arc`);
    if (id === 'mvp-primary-mr') assert.ok(inflow.radiusCm >= 0.1 && inflow.areaCm2 > 2);
  }
});

test('RV-focused excludes the aortic valve at ED, ejection, ES and filling in the steered sector', () => {
  for (const { id } of listCases()) {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const rv = resolveClinicalAcquisition('rv-focused', heart, thorax, tables);
    const { scan } = heartSectionSampler(heart, thorax, 'apical', undefined, false, { ...rv, lines: 120, samples: 205 });
    const { ejectionStartS, ejectionEndS, mitralOpenS, eAccelS } = tables.timings;
    for (const time of [0, (ejectionStartS + ejectionEndS) / 2, ejectionEndS, mitralOpenS + eAccelS]) {
      const pose = computeHeartPose(heart, cycleStateAt(tables, time / tables.rrS));
      const labels = scan(rv.control, (x, y, z, q) => classifyHeart(heart, pose, x, y, z, q));
      assert.ok(!labels.includes(S.AorticValve), id);
      assert.ok(labels.includes(S.RvCavity) && labels.includes(S.RaCavity), id);
    }
  }
});

test('the suprasternal field holds the descending junction even with an effusion', () => {
  for (const { id } of listCases()) {
    const { anatomy } = loadCaseById(id);
    assert.equal(clinicalFraming('suprasternal-arch', anatomy).depthCm, 16, id);
  }
});

test('the thick subcostal cut keeps the aortic root out of both atria and the LV apex in the sector', () => {
  for (const id of ['normal-excellent', 'inferior-rwma', 'aortic-regurgitation-severe']) {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const acq = resolveClinicalAcquisition('subcostal-4c', heart, thorax, tables);
    const beam = beamFrameFromPose(poseFromControl(thorax, acq.control));
    const q = makeSample();
    for (const phase of [0, tables.timings.ejectionEndS / tables.rrS]) {
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const at = (theta: number, r: number, out: number) => {
        const u = r * Math.cos(theta), v = r * Math.sin(theta);
        const p = torsoToHeart(heart.frame, {
          x: beam.origin.x + u * beam.forward.x + v * beam.lateral.x + out * beam.normal.x,
          y: beam.origin.y + u * beam.forward.y + v * beam.lateral.y + out * beam.normal.y,
          z: beam.origin.z + u * beam.forward.z + v * beam.lateral.z + out * beam.normal.z,
        });
        return classifyHeart(heart, pose, p.x, p.y, p.z, q) ? q.structure : S.None;
      };
      let root = 0, apex = 0;
      const dr = 0.12, da = Math.PI / 180;
      for (let deg = 0.5 - acq.sectorDeg / 2; deg < acq.sectorDeg / 2; deg++) {
        for (let r = 4; r < acq.depthCm; r += dr) {
          const s = at(deg * da, r, 0);
          if (s === S.LvApex) apex += r * dr * da;
          if (s !== S.LaCavity && s !== S.RaCavity) continue;
          const half = sliceHalfWidthCm(r);
          if ([-half, half].some(out => at(deg * da, r, out) === S.AorticRoot && q.tissue !== Tissue.Blood)) {
            root += r * dr * da;
          }
        }
      }
      assert.ok(root < 0.2, `${id} φ=${phase.toFixed(2)}: ${root.toFixed(2)} cm² of atrium under the aortic root`);
      assert.ok(apex > 1.5, `${id} φ=${phase.toFixed(2)}: ${apex.toFixed(2)} cm² of LV apex`);
    }
  }
});

test('the worker preserves a measurement reference and carries the same 2D survey as the inline preset', () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  for (const id of ['rv-focused', 'subcostal-4c']) {
    const baseControl = canonicalControl(getViewTarget(id), heart, thorax);
    const reply = resolveClinicalAcquisition(id, heart, thorax, tables, { baseControl });
    const { u, v, rotationDeg, tiltDeg, rockDeg, pressure, grip } = structuredClone(reply.baseControl);
    const reference = { u, v, rotationDeg, tiltDeg, rockDeg, pressure, grip };
    const inline = resolveClinicalAcquisition(id, heart, thorax, tables);
    assert.deepEqual(frameClinicalControl(reference, inline), inline.control);
    const pw = clinicalFraming(id, heart.anatomy, { modality: 'pw' });
    assert.deepEqual(frameClinicalControl(reference, pw), reference);
    assert.notEqual(inline.control.u, reference.u);
  }
});
