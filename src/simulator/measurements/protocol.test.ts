import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { scoreMeasurements, truthFor } from '@/education/scoring/scoring';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleState';
import { computePhaseMarks } from '@/simulator/core/beatChaining';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { inWindow, phaseWindow } from './phaseWindow';
import { getMeasurementSpec } from './protocol';
import type { Measurement } from './types';

const AR_CASE = 'aortic-regurgitation-severe';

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
