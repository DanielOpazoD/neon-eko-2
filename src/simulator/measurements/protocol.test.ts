import assert from 'node:assert/strict';
import test from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { scoreMeasurements, truthFor } from '@/education/scoring/scoring';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleState';
import { computePhaseMarks } from '@/simulator/core/beatChaining';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { inWindow, phaseWindow } from './phaseWindow';
import { getMeasurementSpec } from './protocol';
import { rangeFlag } from '@/clinical/guidelines/normalRanges';
import type { Measurement } from './types';

const AR_CASE = 'aortic-regurgitation-severe';

test('suprasternal PW grades descending-aorta reversal at the QRS boundary', () => {
  const c = loadCaseById(AR_CASE);
  const models = buildCaseModels(c, REST_PATIENT);
  const t = computeGroundTruth(c, models.tables, models);
  const spec = getMeasurementSpec('ao-desc-edv')!;
  const edv = spec.truth(t)!;
  assert.ok(edv > 0.2 && edv === truthFor(spec.id, computeGroundTruth(c))?.value);
  assert.equal(spec.truth(computeGroundTruth(loadCaseById('normal-excellent-window'))), null);
  const assess = (phase: number, signedMps = edv) => evaluateTechnique(spec, {
    modality: 'pw', viewId: 'suprasternal-arch', viewScore: 90,
    phaseMarks: computePhaseMarks(models.tables), phase,
    gate: { structure: Structure.AorticArch, tissue: 1, lineStructures: [], flowPresent: true, flowAngleDeg: 6 },
    spectralPoint: { signedMps, reversedS: false, supported: true },
  });
  for (const phase of [0.999, 0, 0.03]) assert.equal(assess(phase).score, 1);
  assert.ok(assess(0.65).findings.some(f => f.code === 'phase' && f.level === 'invalid'));
  assert.ok(assess(0, -edv).findings.some(f => f.code === 'polarity' && f.level === 'invalid'));
});

test('the pericardial effusion is an end-diastolic 2D caliper on parasternal, apical and subcostal windows, scored only where there is one', () => {
  const spec = getMeasurementSpec('pericardial-effusion')!;
  assert.deepEqual([spec.tool, spec.phase, spec.placement?.segment, spec.group], ['caliper', 'ed', 'space', 'pericardium']);
  assert.deepEqual(spec.modalities, ['2d']);
  assert.deepEqual(spec.views, ['plax', 'psax-pm', 'subcostal-4c', 'a4c']);
  assert.equal(spec.truth(computeGroundTruth(loadCaseById('pericardial-effusion-tamponade'))), 2.2);
  assert.equal(spec.truth(computeGroundTruth(loadCaseById('normal-excellent-window'))), null);
  for (const c of CASE_INPUTS)
    assert.equal(loadCaseById(c.id).requiredMeasurements.some(r => r.measurementId === spec.id),
      c.id === 'pericardial-effusion-tamponade', c.id);
});

test('the AR vena contracta is a colour caliper on PLAX against the neck the jet is built from', () => {
  const spec = getMeasurementSpec('ar-vena-contracta')!;
  assert.ok(spec);
  assert.deepEqual(spec.modalities, ['color']);
  assert.deepEqual(spec.views, ['plax']);
  assert.equal(spec.tool, 'caliper');
  assert.equal(spec.phase, 'diastole');
  assert.equal(spec.placement?.segment, 'jet');
  assert.equal(spec.tolerancePct, 20);
  assert.equal(spec.group, 'valves');
  // 2·√(0.47/π): the width of the declared orifice
  const t = computeGroundTruth(loadCaseById(AR_CASE));
  assert.ok(Math.abs(t.regurgitation.ar!.expectedVenaContractaCm! - 0.7736) < 0.001);
  assert.equal(truthFor('ar-vena-contracta', t)?.value, t.regurgitation.ar!.expectedVenaContractaCm);
  assert.equal(truthFor('ar-vena-contracta', computeGroundTruth(loadCaseById('normal-excellent-window'))), null);
});

test('the severe AR case scores a vena contracta within 20 % and fails a downstream width', () => {
  const caseDef = loadCaseById(AR_CASE);
  const truth = computeGroundTruth(caseDef);
  const spec = getMeasurementSpec('ar-vena-contracta')!;
  const vc = (value: number): Measurement => ({
    id: `vc${value}`,
    measurementId: spec.id,
    kind: spec.kind,
    label: spec.label,
    value,
    units: spec.units,
    modality: 'color',
    sourceViewId: 'plax',
    viewScore: 90,
    frameId: 1,
    phase: 0.5,
    timeS: 1,
    geometry: [],
    imageQualityScore: 90,
    userAssisted: false,
    referenceGuidelineIds: spec.referenceIds,
    createdAt: '2026-01-01T00:00:00Z',
    technique: { score: 1, findings: [] },
  });
  const row = (value: number) =>
    scoreMeasurements(caseDef, truth, [vc(value)]).rows.find((r) => r.measurementId === 'ar-vena-contracta')!;
  assert.equal(row(0.72).points, 100);
  assert.ok(row(1.0).points < 100, `1.0 cm scored ${row(1.0).points}`);
});

test('the diastole window holds the frames where the AR jet is strongest, which the early-diastole one cut', () => {
  const { tables } = buildCaseModels(loadCaseById(AR_CASE), REST_PATIENT);
  const marks = computePhaseMarks(tables);
  const diastole = phaseWindow('diastole', marks)!;
  const early = phaseWindow('early-diastole', marks)!;
  const peak = Math.max(...tables.arFlowMlps);
  let strong = 0, inDiastole = 0, inEarly = 0;
  for (let k = 0; k < 400; k++) {
    const phase = k / 400;
    if (sampleTable(tables.arFlowMlps, phase) < 0.6 * peak) continue;
    strong++;
    if (inWindow(phase, diastole.lo, diastole.hi)) inDiastole++;
    if (inWindow(phase, early.lo, early.hi)) inEarly++;
  }
  // 0.33 of the RR above 60 % of the peak; the early-diastole window held 0.26 of it
  assert.ok(strong > 100, `${strong} strong phases`);
  assert.equal(inDiastole, strong);
  assert.ok(inEarly < 0.9 * strong, `${inEarly} of ${strong} in early diastole`);
  // a systolic frame is still out of it
  const midSystole = (marks.ejectionStart + marks.ejectionEnd) / 2;
  assert.equal(inWindow(midSystole, diastole.lo, diastole.hi), false);
  const ctx = {
    modality: 'color',
    viewId: 'plax',
    viewScore: 90,
    phaseMarks: marks,
    gate: null,
    segmentStructures: [Structure.AorticRoot, Structure.AorticRoot, Structure.Lvot],
  };
  const spec = getMeasurementSpec('ar-vena-contracta')!;
  const phaseLevel = (phase: number) =>
    evaluateTechnique(spec, { ...ctx, phase }).findings.find((f) => f.code === 'phase')?.level;
  assert.equal(phaseLevel(marks.ejectionEnd + 0.03), 'ok');
  assert.equal(phaseLevel(midSystole), 'invalid');
});

test('manual lateral MAPSE uses the lateral stroke without changing septal MAPSE or case requirements', () => {
  const spec = getMeasurementSpec('mapse')!;
  assert.ok(spec);
  assert.equal(spec.tool, 'tapse', 'the M-mode excursion caliper');
  assert.deepEqual(spec.modalities, ['m-mode', 'cmm']);
  assert.deepEqual(spec.views, ['a4c']);
  assert.equal(spec.group, 'lv');
  let smallest = Infinity;
  for (const input of CASE_INPUTS) {
    const caseDef = loadCaseById(input.id);
    const t = computeGroundTruth(caseDef);
    const { mapseCm, ePrimeSeptalCmps, ePrimeLateralCmps } = caseDef.physiology;
    assert.equal(t.lv.mapseCm, mapseCm, input.id);
    assert.ok(Math.abs(t.lv.mapseLateralCm - mapseCm * ePrimeLateralCmps / ePrimeSeptalCmps) < 1e-9, input.id);
    assert.equal(truthFor('mapse', t)?.value, t.lv.mapseLateralCm, input.id);
    smallest = Math.min(smallest, t.lv.mapseLateralCm);
    assert.ok(!caseDef.requiredMeasurements.some((r) => r.measurementId === 'mapse'), `${input.id} requires MAPSE`);
  }
  // the structure map steps the rendered excursion by about 0.1 cm: a 0.1 cm click on the smallest MAPSE stays in
  assert.ok(spec.tolerancePct >= (100 * 0.1) / smallest, `${spec.tolerancePct} % on ${smallest} cm`);
  assert.equal(rangeFlag('mapse', 'male', 0.6), 'low');
  assert.equal(rangeFlag('mapse', 'female', 1.0), 'normal');

  // the cursor must cross the mitral annulus: the tricuspid one is TAPSE's, and the two never share a line
  const placement = (id: string, line: number[]) =>
    evaluateTechnique(getMeasurementSpec(id)!, {
      modality: 'm-mode', viewId: 'a4c', viewScore: 90, phase: 0.3, phaseMarks: null,
      gate: { structure: 0, tissue: 0, flowPresent: false, flowAngleDeg: null, lineStructures: line },
    }).findings.find((f) => f.code === 'placement');
  assert.equal(placement('mapse', [Structure.LvWallLateral, Structure.MitralAnnulus])?.level, 'ok');
  assert.equal(placement('mapse', [Structure.TricuspidAnnulus, Structure.RvWall])?.level, 'invalid');
  assert.equal(placement('tapse', [Structure.LvWallLateral, Structure.MitralAnnulus])?.level, 'invalid');
  assert.equal(placement('mapse', [Structure.MitralAnnulus])?.message, 'La línea del cursor atraviesa el anillo mitral lateral.');
});

test('the LV basal diameter is an unscored end-diastolic A4C caliper, invalid on the RV-focused view and in the RV', () => {
  const spec = getMeasurementSpec('lv-basal-a4c')!;
  assert.deepEqual([spec.tool, spec.phase, spec.placement?.segment, spec.group], ['caliper', 'ed', 'cavity', 'right']);
  assert.deepEqual([spec.modalities, spec.views], [['2d'], ['a4c']]);
  for (const c of CASE_INPUTS) {
    assert.equal(truthFor(spec.id, computeGroundTruth(loadCaseById(c.id))), null, c.id);
    assert.ok(!loadCaseById(c.id).requiredMeasurements.some((r) => r.measurementId === spec.id), c.id);
  }
  const lv = Array<number>(24).fill(Structure.LvCavity);
  const finding = (viewId: string, segmentStructures: number[], code: string) =>
    evaluateTechnique(spec, {
      modality: '2d', viewId, viewScore: 90, phase: 0.99, phaseMarks: null, gate: null, segmentStructures,
      segmentEndsOutside: [Structure.LvWallSeptal, Structure.LvWallLateral],
    }).findings.find((f) => f.code === code)?.level;
  assert.equal(finding('a4c', lv, 'view'), 'ok');
  assert.equal(finding('a4c', lv, 'placement'), 'ok');
  assert.equal(finding('a4c', lv, 'edges'), 'ok');
  assert.equal(finding('rv-focused', lv, 'view'), 'invalid');
  assert.equal(finding('a4c', Array<number>(24).fill(Structure.RvCavity), 'placement'), 'invalid');
});

test('tricuspid-e is an early-diastolic A4C/RV-focused PW velocity with end-expiratory truth across all cases and outside MEASURE_CHAINS', () => {
  const spec = getMeasurementSpec('tricuspid-e')!;
  assert.ok(spec);
  assert.deepEqual([spec.kind, spec.units, spec.tool, spec.phase, spec.group], ['velocity', 'm/s', 'velocity', 'early-diastole', 'right']);
  assert.deepEqual(spec.modalities, ['pw']);
  assert.deepEqual(spec.views, ['a4c', 'rv-focused']);
  assert.deepEqual(spec.placement?.structures, [Structure.RvCavity, Structure.TricuspidValve]);
  assert.equal(spec.maxAngleDeg, 25);
  assert.equal(spec.tolerancePct, 15);
  for (const viewId of ['a4c', 'rv-focused'] as const) {
    const t = evaluateTechnique(spec, {
      modality: 'pw',
      viewId,
      viewScore: 90,
      phase: 0.55,
      phaseMarks: null,
      gate: {
        structure: Structure.TricuspidValve,
        tissue: 1,
        flowPresent: true,
        flowAngleDeg: 10,
        lineStructures: [Structure.RvCavity, Structure.TricuspidValve],
      },
    });
    assert.equal(t.findings.find((f) => f.code === 'view')?.level, 'ok', viewId);
    assert.equal(t.score, 1, viewId);
  }
  for (const c of CASE_INPUTS) {
    const def = loadCaseById(c.id);
    const fixed = computeGroundTruth(def);
    const free = computeGroundTruth(def, undefined, { breathing: true });
    const tvE = fixed.rightHeart.tricuspidEPeakEndExpiratoryMps;
    assert.ok(tvE !== undefined && Number.isFinite(tvE) && tvE > 0.3 && tvE < 1.5, `${c.id}: tvE=${tvE}`);
    assert.equal(free.rightHeart.tricuspidEPeakEndExpiratoryMps, tvE, `${c.id}: end-expiratory truth invariant to breathing`);
    assert.equal(truthFor('tricuspid-e', fixed)?.value, tvE, c.id);
    assert.ok(!def.requiredMeasurements.some((r) => r.measurementId === 'tricuspid-e'), `${c.id} requires tricuspid-e`);
  }
  assert.equal(rangeFlag('tricuspid-e-variation', 'male', 68), 'high');
  assert.equal(rangeFlag('tricuspid-e-variation', 'female', 60), 'normal');
  assert.equal(rangeFlag('tricuspid-e-variation', 'male', 20), 'normal');
});
