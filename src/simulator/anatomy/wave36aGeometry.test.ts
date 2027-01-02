import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { dot, radToDeg, sub } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { landmarkReachCm } from '@/simulator/windows/viewTargets';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose, heartLandmarks, heartToTorso, type HeartPose } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure as S, Tissue } from './tissue';

type Models = ReturnType<typeof buildCaseModels>;

function plane({ heart, thorax, tables }: Models, view: string) {
  const a = resolveClinicalAcquisition(view, heart, thorax, tables);
  return { ...a, beam: beamFrameFromPose(poseFromControl(thorax, a.control)) };
}

// The same physical fan for both poses. Integrate the polar Jacobian, and
// separate the vessel walls from the blood carrying the same structure ID.
function section(models: Models, cut: ReturnType<typeof plane>, heartPose: HeartPose) {
  const { origin, forward, lateral } = cut.beam;
  const classify = sceneClassifier({ ...models, heartPose }, { skipNormals: true });
  const q = makeSample();
  const area = new Float64Array(64);
  const da = cut.sectorDeg * Math.PI / (180 * 128), dr = cut.depthCm / 192;
  let rvMoment = 0, leftHits = 0, rightHits = 0;
  for (let i = 0; i < 128; i++) {
    const theta = (i - 63.5) * da;
    const u = Math.cos(theta), v = Math.sin(theta);
    for (let j = 0; j < 192; j++) {
      const r = (j + 0.5) * dr;
      classify(
        origin.x + r * (u * forward.x + v * lateral.x),
        origin.y + r * (u * forward.y + v * lateral.y),
        origin.z + r * (u * forward.z + v * lateral.z), q,
      );
      if (q.structure >= S.LvCavity && q.structure <= S.PapillaryMuscle) {
        // The near RV leaves through the left border of any PLAX. Only the LV must stay whole.
        if (i === 0 && q.structure !== S.RvCavity && q.structure !== S.RvWall) leftHits++;
        if (i === 127) rightHits++;
      }
      if (q.tissue !== Tissue.Blood && q.structure !== S.TricuspidValve) continue;
      area[q.structure]! += r * da * dr;
      if (q.structure === S.RvCavity) rvMoment += r * da * dr * (i + 0.5) / 128;
    }
  }
  return { area, rvCentre: rvMoment / area[S.RvCavity]!, leftHits, rightHits };
}

for (const { id } of listCases()) {
  test(`36A · ${id} · orthogonal apical cut and right-heart survey geometry`, () => {
    const m = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const ed = computeHeartPose(m.heart, cycleStateAt(m.tables, 0));
    const apical = plane(m, 'psax-apex');
    const oblique = radToDeg(Math.acos(Math.min(1, Math.abs(dot(apical.beam.normal, m.heart.frame.ez)))));
    assert.ok(oblique < 10, `apical obliquity ${oblique}°`);
    const subcostal = plane(m, 'subcostal-4c');
    const rv = plane(m, 'rv-focused');
    const ssn = plane(m, 'suprasternal-arch');
    for (const [cut, landmark] of [
      [rv, 'rv'], [subcostal, 'tv'], [apical, 'lv-apex'], [ssn, 'arch-descending-junction'],
    ] as const) {
      const l = heartLandmarks(m.heart).find(it => it.id === landmark)!;
      const d = sub(heartToTorso(m.heart.frame, l.p), cut.beam.origin);
      assert.ok(Math.abs(dot(d, cut.beam.normal)) < landmarkReachCm(l.radius), landmark);
      const range = Math.hypot(dot(d, cut.beam.forward), dot(d, cut.beam.lateral));
      assert.ok(range < cut.depthCm - 0.3, `${landmark} at ${range} cm`);
    }
    const sc = section(m, subcostal, ed);
    assert.ok(sc.area[S.TricuspidValve]! > 0, 'tricuspid tissue in the acquired slice');
    assert.equal(sc.area[S.AorticRoot], 0);
    if (id === 'pulmonary-hypertension-rv') {
      const a4 = section(m, plane(m, 'a4c'), ed);
      assert.ok(a4.area[S.RvCavity]! / a4.area[S.LvCavity]! > 0.91, 'A4C RV enlargement');
      assert.ok(sc.area[S.RvCavity]! / sc.area[S.LvCavity]! > 0.77, 'subcostal RV enlargement');
    }
    if (id === 'aortic-regurgitation-severe' || id === 'hfref-severe-mr') {
      const plax = section(m, plane(m, 'plax'), ed);
      assert.equal(plax.leftHits, 0, 'PLAX cuts the LV on the left');
      assert.ok(plax.rightHits < 0.36 * 192, 'PLAX clips the outflow on the right');
      assert.ok(plax.area[S.AorticRoot]! > 5.4 && plax.area[S.LvCavity]! > 47, 'root and LV in the same slice');
    }
    const focus = section(m, rv, ed);
    assert.ok(focus.rvCentre > 0.25 && focus.rvCentre < 0.50, `RV centre ${focus.rvCentre}`);
    const arch = section(m, ssn, ed);
    for (const vessel of [S.AscendingAorta, S.AorticArch, S.BrachiocephalicArtery,
      S.LeftCommonCarotid, S.LeftSubclavian, S.PulmonaryArtery]) {
      assert.ok(arch.area[vessel]! > 0.2, `vessel ${vessel} measured ${arch.area[vessel]} cm²`);
    }
  });
}

test('36A · a congested IVC retains more than 55% of its visible blood area on inspiration', () => {
  const c = loadCaseById('hfref-severe-mr');
  const rest = buildCaseModels(c, REST_PATIENT);
  const inspiration = buildCaseModels(c, { ...REST_PATIENT, respiration: 'inspiration' });
  const cut = plane(rest, 'subcostal-ivc');
  const area = (m: Models) => section(m, {
    ...cut, beam: beamFrameFromPose(poseFromControl(m.thorax, cut.control)),
  }, computeHeartPose(m.heart, cycleStateAt(m.tables, 0))).area[S.Ivc]!;
  const retained = area(inspiration) / area(rest);
  assert.ok(retained > 0.55 && retained < 0.95, `retained ${retained}`);
});

test('36A · tamponade indents the RA at ED and the RV in early filling without obliteration', () => {
  const m = buildCaseModels(loadCaseById('pericardial-effusion-tamponade'), REST_PATIENT);
  const { timings: t, rrS } = m.tables;
  const cut = plane(m, 'a4c');
  for (const [phase, chamber, field] of [
    [0, S.RaCavity, 'raCollapse'],
    [(t.mitralOpenS + t.eAccelS) / rrS, S.RvCavity, 'rvCollapse'],
  ] as const) {
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase));
    const indented = section(m, cut, hp).area[chamber]!;
    const relaxed = section(m, cut, { ...hp, [field]: 0 }).area[chamber]!;
    assert.ok(indented > 1 && relaxed - indented > 0.5, `${field} ${relaxed} → ${indented} cm²`);
  }
});
