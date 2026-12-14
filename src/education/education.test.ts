import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { Structure } from '@/simulator/anatomy/tissue';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec, MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { getViewTarget } from '@/simulator/windows/viewTargets';
import { allTasks, evaluateTasks, isUnlocked, type LearnerSnapshot } from './curriculum';
import { subcostalPostureHint } from './causes';
import { expectedFindings, scoreImpression } from './impression';
import { loadProgress, PROGRESS_KEY, summarizeProgress } from './progress';
import {
  aggregateProtocolMeasurement,
  biplaneVolume,
  deriveCalculations,
  multiBeatAverages,
  pathologyImpressions,
  rightAtrialPressure,
} from './report';
import { scoreMeasurements, truthFor, truthForMeasurement } from './scoring/scoring';
import { evaluateTechnique, structureName, type MeasurementContext } from './technique';

function ellipseContour(cx: number, cy: number, rx: number, ry: number, n = 48) {
  return Array.from({ length: n }, (_, i) => {
    const a = (i / n) * Math.PI * 2;
    return { x: cx + rx * Math.cos(a), y: cy + ry * Math.sin(a) };
  });
}

function fakeSimpsonMeasurement(
  id: string,
  view: 'a4c' | 'a2c',
  rxCm: number,
  ryCm: number,
): Measurement {
  const pxPerCm = 20;
  return {
    id: `${id}-${view}`,
    measurementId: id,
    kind: 'volume',
    label: id,
    value: 100,
    units: 'mL',
    modality: '2d',
    createdAt: '2026-01-01T00:00:00Z',
    frameId: 1,
    phase: 0,
    timeS: 0,
    sourceViewId: view,
    viewScore: 95,
    imageQualityScore: 95,
    userAssisted: false,
    referenceGuidelineIds: ['ase-tte-2019'],
    geometry: ellipseContour(200, 200, rxCm * pxPerCm, ryCm * pxPerCm),
    captureSector: {
      width: 400,
      height: 400,
      apexX: 200,
      apexY: 10,
      pxPerCm,
      depthCm: 16,
      sectorRad: 1.4,
      invertLR: false,
    },
  };
}

describe('Educational grading, ASE clinical rules & curriculum', () => {
  it('uses the confirmed LVOT sweep for the report when a shorter isolated attempt was also saved', () => {
    const diameter: Measurement = {...fakeSimpsonMeasurement('lvot-diameter', 'a4c', 1, 1),
      kind:'linear', sourceViewId:'plax', units:'cm', value:1.42, beatIndex:1, lvotDiameterPlane:'single'};
    const confirmed: Measurement = {...diameter, id:'centrado', value:2.02, beatIndex:2, lvotDiameterPlane:'compared'};
    const area = (records: Measurement[]) => deriveCalculations(records, null).find(r => r.id === 'lvot-area')!;
    assert.match(area([diameter]).qualityNote ?? '', /un solo plano/);
    assert.equal(area([diameter, confirmed]).value, '3.20 cm²');
    assert.equal(area([diameter, confirmed]).qualityNote, undefined);
    const manual = {...diameter, lvotDiameterPlane:undefined};
    assert.equal(aggregateProtocolMeasurement([manual, {...manual, value:2, beatIndex:3}], 'lvot-diameter')?.value, 1.71);
  });
  it('averages Doppler beats within one patient, examination and anatomy, even when beat numbers restart', () => {
    const source = { caseId: 'sano', sessionEpoch: 0, anatomy: 'analytic' } as NonNullable<Measurement['acquisition']>;
    const e = (value: number, beatIndex: number, acquisition?: Measurement['acquisition']): Measurement => ({
      ...fakeSimpsonMeasurement('mitral-e', 'a4c', 1, 2), kind: 'velocity', modality: 'pw', units: 'm/s',
      value, beatIndex, acquisition,
    });
    for (const patch of [{ caseId: 'estenosis' }, { anatomy: 'rodero' as const }, { sessionEpoch: 1 }]) {
      const active = { ...source, ...patch };
      const records = [e(2, 1, source), e(1.8, 2), e(0.5, 1, active), e(0.7, 2, active)];
      const avg = aggregateProtocolMeasurement(records, 'mitral-e');
      assert.equal(avg?.value, 0.6);
      assert.equal(avg.beatCount, 2);
      assert.equal(aggregateProtocolMeasurement([e(2, 1, source), { ...e(1, 1, active), measurementId: 'mitral-a' }], 'mitral-e'), null);
    }
    assert.equal(aggregateProtocolMeasurement([e(1, 1), e(2, 2)], 'mitral-e')?.value, 1.5);
  });

  it('computes each PISA flow from its own colour scale before averaging the beats', () => {
    const shell = (value: number, aliasingVelocityMps: number, beatIndex: number): Measurement => ({
      ...fakeSimpsonMeasurement('mr-pisa-radius', 'a4c', 1, 2), kind: 'linear', modality: 'color',
      units: 'cm', value, beatIndex, derived: { aliasingVelocityMps },
    });
    const cw = { ...shell(5, .4, 3), measurementId: 'mr-vmax', modality: 'cw' as const, units: 'm/s' };
    const a = shell(1, .2, 1), b = shell(.5, .8, 2);
    for (const beats of [[a, b], [b, a], [a, b, b]]) {
      const row = deriveCalculations([...beats, cw]).find(r => r.id === 'mr-eroa-pisa');
      assert.equal(row?.value, '0.25 cm²');
      assert.match(row.inputs, /0.20 m\/s/);
      assert.match(row.inputs, /0.80 m\/s/);
    }
  });

  it('compares a PISA radius with the true radius at the aliasing velocity it was imaged at', () => {
    const t = computeGroundTruth(loadCaseById('mvp-primary-mr'));
    const shell = (value: number, derived?: Record<string, number>): Measurement => ({
      ...fakeSimpsonMeasurement('mr-pisa-radius', 'a4c', 1, 2), kind: 'linear', modality: 'color',
      units: 'cm', value, derived,
    });
    // lowered scale (Va 0.28 after a baseline shift) and the default scale (Va 0.68): the right shells for each
    const low = shell(1.16, { aliasingVelocityMps: 0.28 });
    const high = shell(0.75, { aliasingVelocityMps: 0.68 });
    for (const [m, va] of [[low, 0.28], [high, 0.68]] as const) {
      const truth = truthForMeasurement('mr-pisa-radius', m, t)!;
      assert.equal(truth.aliasingVelocityMps, va);
      const errorPct = ((m.value - truth.value) / truth.value) * 100;
      assert.ok(Math.abs(errorPct) <= 3, `${truth.value} cm at Va ${va}: ${errorPct.toFixed(1)} %`);
    }
    // the colour scale of its acquisition stands for a v_a not recorded: 0.68 − 0.40 m/s shifted
    const color = { scaleMps: 0.68, baselineShiftMps: 0.4 };
    const fromScale = { ...shell(1.16), acquisition: { color } as Measurement['acquisition'] };
    const scaled = truthForMeasurement('mr-pisa-radius', fromScale, t)!;
    assert.ok(Math.abs(scaled.aliasingVelocityMps! - 0.28) < 1e-9, `${scaled.aliasingVelocityMps}`);
    assert.ok(Math.abs(scaled.value - truthForMeasurement('mr-pisa-radius', low, t)!.value) < 1e-9);
    // shifted away from the jet the same image aliases higher, 0.62 + 0.22 m/s, and its shell is smaller
    const away = { ...shell(0.8), acquisition: { color: { scaleMps: 0.62, baselineShiftMps: -0.22, invert: false } } as Measurement['acquisition'] };
    assert.ok(Math.abs(truthForMeasurement('mr-pisa-radius', away, t)!.aliasingVelocityMps! - 0.84) < 1e-9);
    // at 0.40 m/s it is the protocol truth; with no v_a at all, too, as before
    const at40 = truthForMeasurement('mr-pisa-radius', shell(1, { aliasingVelocityMps: 0.4 }), t)!;
    assert.ok(Math.abs(at40.value - truthFor('mr-pisa-radius', t)!.value) < 1e-9);
    assert.deepEqual(truthForMeasurement('mr-pisa-radius', shell(1), t), truthFor('mr-pisa-radius', t));
    // a required PISA is scored at its own v_a as well
    const caseDef = { ...loadCaseById('mvp-primary-mr'), requiredMeasurements: [{ measurementId: 'mr-pisa-radius', tolerancePct: 20 }] };
    const scored = scoreMeasurements(caseDef, t, [low]).rows[0]!;
    assert.ok(scored.errorPct! <= 3, `${scored.errorPct}`);
  });

  it('derives the dynamic LVOT gradient from the last verified CW caliper and keeps other sources out', () => {
    const m: Measurement = {
      ...fakeSimpsonMeasurement('lvot-peak-velocity', 'a4c', 10, 20),
      sourceViewId: 'a3c',
      kind: 'velocity',
      modality: 'cw',
      units: 'm/s',
      value: 3.8,
      derived: { peakEjectionFraction: 0.81 },
    };
    const weak = { ...m, value: 2.9, sourceViewId: 'a5c', beatIndex: 2 };
    const invalid = {
      ...m,
      value: 5.0,
      technique: {
        score: 0,
        findings: [{ code: 'placement', level: 'invalid' as const, message: 'IM' }],
      },
    };
    const others = [
      invalid,
      { ...m, measurementId: 'av-vmax' },
      { ...m, modality: 'pw' },
      { ...m, derived: undefined },
    ];
    const row = (items: Measurement[]) =>
      deriveCalculations(items).find((v) => v.id === 'lvot-dynamic-gradient');
    assert.equal(row(others), undefined);
    assert.equal(row([weak, m, ...others])?.value, '58 mmHg');
    assert.match(row([weak, m, ...others])!.inputs, /3.80 m\/s · A3C · pico al 81/);
  });

  it('reports only verified mitral filling, retaining the rhythm and RR of the measured beats', () => {
    const m: Measurement = {
      ...fakeSimpsonMeasurement('mitral-vti', 'a4c', 10, 20), modality:'cw', kind:'vti', units:'cm',
      beatIndex:7, rrS:0.7, mitralCwRhythm:'atrial-fibrillation', derived:{meanGradientMmHg:8},
    };
    const row=(ms:Measurement[])=>deriveCalculations(ms).find(r=>r.id==='mitral-mean-gradient');
    assert.equal(row([{...m,measurementId:'mitral-pht'}, {...m, mitralCwRhythm:undefined}]),undefined);
    const next={...m,beatIndex:8,rrS:0.9,derived:{meanGradientMmHg:10}};
    const average=row([m, next, next]);
    assert.equal(average?.value,'9.0 mmHg');
    assert.match(average!.inputs,/75 lpm · FA · A4C · 2 latidos/);
    const other={...next,sourceViewId:'a3c',derived:{meanGradientMmHg:6}};
    assert.equal(row([m,next,other])?.value,'6.0 mmHg');
    assert.doesNotMatch(deriveCalculations([m],null,false).find(r=>r.id==='mitral-mean-gradient')!.inputs,/FA|A4C/);
  });

  it('reports the aortic mean gradient as the beat average of the traced aortic VTIs', () => {
    const trace: Measurement = {
      ...fakeSimpsonMeasurement('av-vti', 'a4c', 10, 20), sourceViewId: 'a5c', modality: 'cw', kind: 'vti',
      units: 'cm', value: 100, beatIndex: 1, derived: { meanGradientMmHg: 40 },
    };
    const row = (ms: Measurement[], view = true) =>
      deriveCalculations(ms, null, view).find((r) => r.id === 'av-mean-gradient');
    // a VTI without its envelope gradient (a legacy capture) gives no row
    assert.equal(row([{ ...trace, derived: undefined }]), undefined);
    const avg = row([trace, { ...trace, beatIndex: 2, derived: { meanGradientMmHg: 46 } }]);
    assert.equal(avg?.value, '43 mmHg');
    assert.equal(avg?.num, 43);
    assert.equal(avg?.inputs, 'A5C · 2 latidos');
    assert.equal(row([trace], false)?.inputs, '1 latido');
  });

  it('uses the strongest qualified same-window TR series and requires both measured cava diameters for RVSP', () => {
    const base = fakeSimpsonMeasurement('tr-vmax', 'a4c', 10, 20);
    const peak = (v: number, view: string, beat: number): Measurement => ({
      ...base,
      measurementId: 'tr-vmax',
      modality: 'cw',
      kind: 'velocity',
      units: 'm/s',
      sourceViewId: view,
      value: v,
      beatIndex: beat,
    });
    const apical = [peak(2.8, 'rv-focused', 1), peak(3.0, 'rv-focused', 2)];
    const para = peak(3.74, 'psax-av', 5);
    para.trComparison = {
      window: 'parasternal',
      windows: { apical: 2.9, parasternal: 3.77 },
      beats: [
        { beatIndex: 3, speedMps: 3.78 },
        { beatIndex: 4, speedMps: 3.79 },
        { beatIndex: 5, speedMps: 3.74 },
      ],
    };
    const curves = [...apical, para];
    const rep = aggregateProtocolMeasurement(curves, 'tr-vmax');
    assert.ok(rep && Math.abs(rep.value - 3.77) < 1e-9 && rep.beatCount === 3);
    const next = aggregateProtocolMeasurement([...curves, peak(3.77, 'psax-av', 5), peak(3.80, 'psax-av', 6)], 'tr-vmax');
    assert.ok(next && next.beatCount === 4 && Math.abs(next.value - 3.785) < 1e-9);
    const exp = { ...base, measurementId: 'ivc-diameter', value: 2.5 };
    const insp = { ...base, measurementId: 'ivc-diameter-inspiration', value: 1.95 };
    const psvd = (items: Measurement[]) => deriveCalculations(items).find((r) => r.id === 'rvsp');
    assert.equal(psvd(curves), undefined);
    assert.equal(psvd([...curves, exp]), undefined);
    assert.equal(psvd([...curves, insp]), undefined);
    assert.equal(psvd([...curves, exp, insp])?.value, '72 mmHg');
    const wrong = {
      ...para,
      trComparison: undefined,
      technique: {
        score: 0,
        findings: [{ code: 'placement', level: 'invalid' as const, message: 'Chorro incorrecto.' }],
      },
    };
    assert.equal(psvd([wrong, exp, insp]), undefined);
  });
  it('retains a misplaced PW attempt and derives forward flow only from eligible LVOT beats', () => {
    const pw: Measurement = {
      id: 'pw', measurementId: 'lvot-vti', kind: 'vti', label: 'VTI TSVI', value: 18,
      units: 'cm', modality: 'pw', sourceViewId: 'a5c', viewScore: 85, imageQualityScore: 90,
      frameId: 21, phase: 0.3, timeS: 2, geometry: [], userAssisted: true,
      referenceGuidelineIds: [], createdAt: '2026-01-01T00:00:00Z', beatIndex: 2,
    };
    const misplaced: Measurement = { ...pw, id: 'off', value: 4, beatIndex: 3,
      technique: { score: 0.25, findings: [{ code: 'placement', level: 'invalid', message: 'Fuera del TSVI' }] } };
    const cw: Measurement = { ...pw, id: 'cw', measurementId: 'av-vti', modality: 'cw', value: 90 };
    const diameter: Measurement = { ...pw, id: 'diameter', measurementId: 'lvot-diameter',
      kind: 'linear', modality: '2d', value: 2 };
    const derived = (...inputs: Measurement[]) => Object.fromEntries(
      deriveCalculations(inputs).map((r) => [r.id, r.value]),
    );
    const off = derived(diameter, cw, misplaced);
    assert.equal(aggregateProtocolMeasurement([misplaced], 'lvot-vti')?.value, 4);
    assert.equal(off['lvot-area'], '3.14 cm²');
    for (const id of ['sv-doppler', 'ava-continuity', 'velocity-ratio']) assert.equal(off[id], undefined);
    // Legacy captures without technique and captures with a warning retain their measured value.
    const warning: Measurement = { ...pw, value: 20, beatIndex: 4,
      technique: { score: 0.85, findings: [{ code: 'placement', level: 'warn', message: 'Revisar' }] } };
    assert.equal(derived(pw, cw, misplaced)['velocity-ratio'], '0.20');
    assert.equal(derived(cw, misplaced, warning)['velocity-ratio'], '0.22');
    assert.equal(derived(pw, cw)['ava-continuity'], undefined);
    const corrected = derived(pw, cw, diameter, misplaced);
    assert.equal(corrected['ava-continuity'], '0.63 cm²');
    assert.equal(corrected['sv-doppler'], '57 mL');
  });

  it('estimates right atrial pressure from IVC diameter and inspiratory collapse per ASE guidelines', () => {
    // <= 2.1 cm & > 50% collapse => 3 mmHg
    assert.equal(rightAtrialPressure(1.8, 0.6).rapMmHg, 3);
    // > 2.1 cm & < 50% collapse => 15 mmHg
    assert.equal(rightAtrialPressure(2.4, 2.0).rapMmHg, 15);
    // Discordant (> 2.1 cm but > 50% collapse) => intermediate 8 mmHg
    assert.equal(rightAtrialPressure(2.4, 1.0).rapMmHg, 8);
    // Exact 50% collapse boundary => intermediate 8 mmHg
    assert.equal(rightAtrialPressure(1.8, 0.9).rapMmHg, 8);
    // Missing inspiratory or expiratory IVC => intermediate 8 mmHg
    assert.equal(rightAtrialPressure(1.9, null).rapMmHg, 8);
    assert.equal(rightAtrialPressure(null, null).rapMmHg, 8);
  });

  it('derives accurate expected clinical findings and F1 impression scores across key pathologies', () => {
    const normalExp = expectedFindings(computeGroundTruth(loadCaseById('normal-excellent-window')));
    assert.ok(normalExp.includes('normal-study'));
    assert.ok(normalExp.includes('ef-normal'));
    assert.ok(!normalExp.includes('lvh'));

    const asExp = expectedFindings(computeGroundTruth(loadCaseById('aortic-stenosis-severe')));
    assert.ok(asExp.includes('as-severe'));
    assert.ok(asExp.includes('lvh'));
    assert.ok(!asExp.includes('normal-study'));

    const hfExp = expectedFindings(computeGroundTruth(loadCaseById('hfref-severe-mr')));
    assert.ok(hfExp.includes('lv-dilated'));
    assert.ok(!hfExp.includes('lvh'));
    assert.ok(hfExp.some((f) => f === 'ef-moderate' || f === 'ef-severe'));

    const arExp = expectedFindings(computeGroundTruth(loadCaseById('aortic-regurgitation-severe')));
    assert.ok(arExp.includes('lvh'));
    const mvpExp = expectedFindings(computeGroundTruth(loadCaseById('mvp-primary-mr')));
    assert.ok(mvpExp.includes('lvh'));
    const hocmExp = expectedFindings(computeGroundTruth(loadCaseById('hocm-sam')));
    assert.ok(hocmExp.includes('asymmetric-septal-hypertrophy'));
    assert.ok(!hocmExp.includes('lvh'));

    const tampTruth = computeGroundTruth(loadCaseById('pericardial-effusion-tamponade'));
    const tampExp = expectedFindings(tampTruth);
    assert.ok(tampExp.includes('effusion'));
    assert.ok(tampExp.includes('tamponade'));
    assert.ok(pathologyImpressions(tampTruth).length > 0);

    // F1 scoring: exact = 100, disjoint = 0, partial with 1 wrong = exact harmonic mean
    assert.equal(scoreImpression(asExp, asExp).score, 100);
    assert.equal(scoreImpression(['tamponade'], normalExp).score, 0);
    const partial = scoreImpression(['a', 'b', 'x'], ['a', 'b', 'c', 'd']);
    // precision = 2/3, recall = 2/4 = 0.5 => F1 = 2*(2/3*0.5)/(2/3+0.5) = 4/7 ≈ 57
    assert.equal(partial.score, 57);
    assert.deepEqual(partial.correct, ['a', 'b']);
    assert.deepEqual(partial.wrong, ['x']);
    assert.deepEqual(partial.missed, ['c', 'd']);
  });

  it('computes biplane Simpson volume from A4C + A2C contours and gates curriculum tasks on prerequisites', () => {
    // Prolate ellipsoid with a=4 cm (long axis 8 cm), b=2.5 cm (A4C), c=2.0 cm (A2C)
    // Theoretical volume = (4/3) * pi * a * b * c = (4/3) * pi * 4 * 2.5 * 2.0 ≈ 83.78 mL
    const m4 = fakeSimpsonMeasurement('lv-edv', 'a4c', 2.5, 4.0);
    const m2 = fakeSimpsonMeasurement('lv-edv', 'a2c', 2.0, 4.0);
    assert.equal(biplaneVolume([m4], 'lv-edv'), null, 'Needs both A4C and A2C traces');
    const bp = biplaneVolume([m4, m2], 'lv-edv');
    assert.ok(bp !== null);
    const expectedMl = (4 / 3) * Math.PI * 4.0 * 2.5 * 2.0;
    assert.ok(
      Math.abs(bp.volumeMl - expectedMl) / expectedMl < 0.03,
      `Expected biplane volume ~${expectedMl.toFixed(1)} mL, got ${bp.volumeMl.toFixed(1)} mL`,
    );

    const tasks = allTasks();
    assert.ok(tasks.length >= 10, 'Expected populated curriculum task catalogue');
    const rootTask = tasks.find((t) => !t.requires || t.requires.length === 0);
    const gatedTask = tasks.find((t) => t.requires && t.requires.length > 0);
    assert.ok(rootTask, 'Expected at least one root curriculum task');
    assert.equal(isUnlocked(rootTask, {}), true);
    if (gatedTask) {
      assert.equal(isUnlocked(gatedTask, {}), false);
      const completed = Object.fromEntries(gatedTask.requires!.map((id) => [id, true]));
      assert.equal(isUnlocked(gatedTask, completed), true);
    }
  });

  it('recovers valid learner progress while individually dropping malformed events from localStorage', () => {
    const store = new Map<string, string>();
    const storage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };

    // Corrupt JSON -> empty fallback
    store.set(PROGRESS_KEY, '{not-json');
    assert.deepEqual(loadProgress(storage), { version: 1, completedTasks: {}, events: [] });

    // Mixed valid and malformed events -> only valid events survive
    store.set(
      PROGRESS_KEY,
      JSON.stringify({
        version: 1,
        completedTasks: { 'task-1': 1700000000000 },
        events: [
          { t: 100, kind: 'view', caseId: 'normal-excellent', viewId: 'plax', score: 92 },
          { t: 101, kind: 'view', caseId: 'normal-excellent', viewId: 'plax', score: 'bad' },
          { t: 102, kind: 'measurement', caseId: 'normal-excellent', measurementId: 'lv-edd', techniqueScore: null, value: 4.8 },
          { t: 103, kind: 'exam', caseId: 'aortic-stenosis-severe', total: 88, acquisition: 90, measurements: 85, impression: null },
          { t: 104, kind: 'unknown-legacy-kind', payload: 123 },
          null,
        ],
      }),
    );

    const loaded = loadProgress(storage);
    assert.equal(loaded.events.length, 3);
    assert.deepEqual(loaded.completedTasks, { 'task-1': 1700000000000 });
    const summary = summarizeProgress(loaded);
    assert.equal(summary.bestViewScores.plax, 92);
    assert.equal(summary.measurementsCount, 1);
    assert.equal(summary.exams.length, 1);
    assert.equal(summary.completedTasks, 1);
  });

  it('enforces Color-only modality, jet caliper rules, aortic blood-pool structures, and regurgitation protocol truths', () => {
    const marks = {
      ejectionStart: 0.08,
      ejectionEnd: 0.38,
      mitralOpen: 0.45,
      eEnd: 0.68,
      aStart: 0.82,
      aEnd: 0.96,
      hasAWave: true,
    };

    // 1. Color-only vena contracta rejects plain 2D and passes on systolic Color over the mitral coaptation zone
    const vcSpec = getMeasurementSpec('mr-vena-contracta')!;
    assert.ok(vcSpec);
    const vcOn2d = evaluateTechnique(vcSpec, {
      modality: '2d',
      viewId: 'plax',
      viewScore: 90,
      phase: 0.2,
      phaseMarks: marks,
      gate: null,
      segmentStructures: [Structure.LaCavity, Structure.MitralAnterior, Structure.LaCavity, Structure.MitralPosterior],
      segmentEndsOutside: [Structure.LaCavity, Structure.LaCavity],
    });
    assert.ok(
      vcOn2d.findings.some((f) => f.code === 'modality' && f.level === 'invalid'),
      'Color-only vena contracta must reject plain 2D',
    );

    const vcOnColor = evaluateTechnique(vcSpec, {
      mitralNeckPlacement: 'ok',
      modality: 'color',
      viewId: 'plax',
      viewScore: 90,
      phase: 0.2,
      phaseMarks: marks,
      gate: null,
      segmentStructures: [Structure.LaCavity, Structure.MitralAnterior, Structure.LaCavity, Structure.MitralPosterior],
      segmentEndsOutside: [Structure.LaCavity, Structure.LaCavity],
    });
    assert.equal(vcOnColor.score, 1, `Expected perfect technique score on systolic Color VC, got ${JSON.stringify(vcOnColor.findings)}`);

    // 2. 2D caliper measurements still accept Color mode and recognise AscendingAorta/AorticArch as blood pool
    const rootSpec = getMeasurementSpec('aortic-root')!;
    const rootInColor = evaluateTechnique(rootSpec, {
      modality: 'color',
      viewId: 'plax',
      viewScore: 88,
      phase: 0.0,
      phaseMarks: marks,
      gate: null,
      segmentStructures: [
        Structure.AorticRoot,
        Structure.AorticRoot,
        Structure.AorticRoot,
        Structure.AscendingAorta,
        Structure.AorticRoot,
      ],
      segmentEndsOutside: [Structure.Pericardium, Structure.LaWall],
    });
    assert.equal(
      rootInColor.score,
      1,
      `AscendingAorta blood samples should not trigger wall warning: ${JSON.stringify(rootInColor.findings)}`,
    );
    assert.equal(structureName(Structure.AscendingAorta), 'aorta ascendente');
    assert.equal(structureName(Structure.AorticArch), 'arco aórtico');
    assert.equal(structureName(Structure.BrachiocephalicArtery), 'tronco braquiocefálico');

    // 3. Expanded clinical views & structures: subcostal-4c for TR Vmax and AscendingAorta for AV CW
    const trSpec = getMeasurementSpec('tr-vmax')!;
    assert.ok(trSpec.views.includes('subcostal-4c'));
    const avSpec = getMeasurementSpec('av-vmax')!;
    assert.ok(avSpec.placement?.structures.includes(Structure.AscendingAorta));

    // 4. Regurgitation specs resolve cleanly from StructuredEchoTruth (non-null on MVP, null on normal)
    const mrTruth = computeGroundTruth(loadCaseById('mvp-primary-mr'));
    const normTruth = computeGroundTruth(loadCaseById('normal-excellent-window'));
    const mrVmaxT = truthFor('mr-vmax', mrTruth);
    const mrVtiT = truthFor('mr-vti', mrTruth);
    const mrVcT = truthFor('mr-vena-contracta', mrTruth);
    assert.ok(mrVmaxT && mrVmaxT.value > 4.0, `Expected MVP MR Vmax > 4 m/s, got ${mrVmaxT?.value}`);
    assert.ok(mrVtiT && mrVtiT.value > 80, `Expected MVP MR VTI > 80 cm, got ${mrVtiT?.value}`);
    assert.ok(mrVcT && mrVcT.value >= 0.6, `Expected MVP MR VC >= 0.6 cm, got ${mrVcT?.value}`);
    assert.equal(truthFor('mr-vmax', normTruth), null);
    assert.equal(truthFor('mr-vena-contracta', normTruth), null);
    assert.equal(truthFor('ar-vmax', normTruth), null);

    // 5. Derived MR peak gradient, PISA EROA/RVol, MVA by PHT, and PV S/D ratio
    const baseMeas = {
      createdAt: '2026-01-01T00:00:00Z',
      frameId: 1,
      phase: 0.2,
      timeS: 0.2,
      sourceViewId: 'a4c',
      viewScore: 92,
      imageQualityScore: 90,
      userAssisted: false,
      referenceGuidelineIds: ['ase-scmr-regurgitation-2017'],
      geometry: [],
    };
    const derived = deriveCalculations([
      {
        ...baseMeas,
        id: 'm-mr',
        measurementId: 'mr-vmax',
        kind: 'velocity',
        label: 'Vmax IM',
        value: 5.0,
        units: 'm/s',
        modality: 'cw',
      },
      {
        ...baseMeas,
        id: 'm-mr-vti',
        measurementId: 'mr-vti',
        kind: 'vti',
        label: 'VTI IM',
        value: 140,
        units: 'cm',
        modality: 'cw',
      },
      {
        ...baseMeas,
        id: 'm-pisa',
        measurementId: 'mr-pisa-radius',
        kind: 'linear',
        label: 'PISA IM',
        value: 0.9,
        units: 'cm',
        modality: 'color',
        derived: { aliasingVelocityMps: 0.4 },
      },
      {
        ...baseMeas,
        id: 'm-pht',
        measurementId: 'mitral-pht',
        kind: 'time',
        label: 'PHT mitral',
        value: 200,
        units: 'ms',
        modality: 'cw',
      },
      {
        ...baseMeas,
        id: 'm-pvs',
        measurementId: 'pv-s',
        kind: 'velocity',
        label: 'VP S',
        value: 0.6,
        units: 'm/s',
        modality: 'pw',
      },
      {
        ...baseMeas,
        id: 'm-pvd',
        measurementId: 'pv-d',
        kind: 'velocity',
        label: 'VP D',
        value: 0.4,
        units: 'm/s',
        modality: 'pw',
      },
    ]);
    const mrGrad = derived.find((d) => d.id === 'mr-peak-gradient');
    assert.ok(mrGrad && mrGrad.value === '100 mmHg', `Expected 100 mmHg MR gradient, got ${mrGrad?.value}`);
    const mrEroa = derived.find((d) => d.id === 'mr-eroa-pisa');
    // 2 * pi * 0.9^2 * 40 / 500 = 0.407 cm² -> 0.41 cm²
    assert.ok(mrEroa && mrEroa.value === '0.41 cm²', `Expected 0.41 cm² PISA EROA, got ${mrEroa?.value}`);
    const mrRvol = derived.find((d) => d.id === 'mr-rvol-pisa');
    // 0.40715 * 140 = 57.0 mL
    assert.ok(mrRvol && mrRvol.value === '57 mL', `Expected 57 mL PISA RVol, got ${mrRvol?.value}`);
    const mva = derived.find((d) => d.id === 'mva-pht');
    assert.ok(mva && mva.value === '1.10 cm²', `Expected 1.10 cm² MVA, got ${mva?.value}`);
    const pvSd = derived.find((d) => d.id === 'pv-sd-ratio');
    assert.ok(pvSd && pvSd.value === '1.50', `Expected 1.50 PV S/D ratio, got ${pvSd?.value}`);

    // Derived RV EF, SV, and FAC from rv-edv + rv-esv with areaCm2
    const rvDerived = deriveCalculations([
      {
        ...baseMeas,
        id: 'm-rvedv',
        measurementId: 'rv-edv',
        kind: 'volume',
        label: 'VTD VD',
        value: 120,
        units: 'mL',
        modality: '2d',
        derived: { areaCm2: 18.0 },
      },
      {
        ...baseMeas,
        id: 'm-rvesv',
        measurementId: 'rv-esv',
        kind: 'volume',
        label: 'VTS VD',
        value: 48,
        units: 'mL',
        modality: '2d',
        derived: { areaCm2: 9.0 },
      },
    ]);
    assert.equal(rvDerived.find((d) => d.id === 'ef-rv')?.value, '60 %');
    assert.equal(rvDerived.find((d) => d.id === 'sv-rv')?.value, '72 mL');
    assert.equal(rvDerived.find((d) => d.id === 'rv-fac')?.value, '50 %');

    // Truth resolution for new protocol specs
    const mrPisaT = truthFor('mr-pisa-radius', mrTruth);
    assert.ok(mrPisaT && mrPisaT.value > 0.7 && mrPisaT.value < 1.3, `Expected MVP PISA@40 in (0.7, 1.3) cm, got ${mrPisaT?.value}`);
    const pvST = truthFor('pv-s', normTruth);
    const pvDT = truthFor('pv-d', normTruth);
    assert.ok(pvST && pvST.value > 0.3 && pvDT && pvDT.value > 0.25);
    const mitralPhtT = truthFor('mitral-pht', normTruth);
    assert.ok(mitralPhtT && mitralPhtT.value > 40 && mitralPhtT.value < 90);

    // 6. Non-intrusive subcostal posture hint appears only for subcostal views outside supine-subcostal
    assert.ok(subcostalPostureHint('subcostal-ivc', 'plax', 'left-lateral')?.includes('«Supino»'));
    assert.ok(subcostalPostureHint(null, 'subcostal-4c', 'supine')?.includes('«Supino»'));
    assert.equal(subcostalPostureHint('subcostal-ivc', 'subcostal-ivc', 'subcostal-supine'), null);
    assert.equal(subcostalPostureHint('plax', 'plax', 'left-lateral'), null);
  });

  it('validates curriculum graph integrity and unlocks/completes valvular and pulmonary venous tasks', () => {
    const tasks = allTasks();
    const ids = new Set(tasks.map((t) => t.id));
    assert.equal(ids.size, tasks.length, 'Curriculum task ids must be unique');
    const caseIds = new Set(CASE_INPUTS.map((c) => c.id));
    for (const t of tasks) {
      for (const req of t.requires ?? []) {
        assert.ok(ids.has(req), `Task ${t.id} requires unknown task ${req}`);
      }
      if (t.caseId) assert.ok(caseIds.has(t.caseId), `Task ${t.id} points to unknown case ${t.caseId}`);
      if (t.viewId) assert.ok(getViewTarget(t.viewId), `Task ${t.id} points to unknown view ${t.viewId}`);
    }

    const mkMeas = (measurementId: string, score = 0.9): Measurement => ({
      id: `m-${measurementId}`,
      measurementId,
      kind: 'velocity',
      label: measurementId,
      value: 1,
      units: 'm/s',
      modality: 'cw',
      createdAt: '2026-01-01T00:00:00Z',
      frameId: 1,
      phase: 0.2,
      timeS: 0.2,
      sourceViewId: 'a4c',
      viewScore: 90,
      imageQualityScore: 90,
      userAssisted: false,
      referenceGuidelineIds: ['ase-tte-2019'],
      geometry: [],
      technique: { score, findings: [] },
    });

    const baseSnap = (overrides: Partial<LearnerSnapshot>): LearnerSnapshot => ({
      caseId: 'normal-excellent-window',
      mode: 'guided',
      viewProgress: {},
      handViewProgress: {},
      bestView: null,
      modality: '2d',
      colorScaleMps: 0.62,
      colorGainDb: 0,
      gateStructure: null,
      gateFlowAngleDeg: null,
      measurements: [],
      impressionScore: null,
      settings: { depthCm: 16, gainDb: 0, frequencyMHz: 2.5, harmonics: true },
      ...overrides,
    });

    // 1. MR VC/PISA + CW task requires colour-normal-scale
    const mrSnap = baseSnap({
      caseId: 'mvp-primary-mr',
      measurements: [mkMeas('mr-pisa-radius'), mkMeas('mr-vmax')],
    });
    assert.deepEqual(evaluateTasks(mrSnap, {}), []);
    assert.ok(evaluateTasks(mrSnap, { 'colour-normal-scale': true }).includes('mr-vc-pisa'));

    // 2. Pulmonary venous S & D task requires mitral-e-ok and both waves with adequate technique
    const pvPartial = baseSnap({ measurements: [mkMeas('pv-s')] });
    assert.deepEqual(evaluateTasks(pvPartial, { 'mitral-e-ok': true }), []);
    const pvFull = baseSnap({ measurements: [mkMeas('pv-s'), mkMeas('pv-d')] });
    assert.ok(evaluateTasks(pvFull, { 'mitral-e-ok': true }).includes('pv-flow-ok'));

    // 3. Severe AR task requires cw-as-vmax, ar-pht/ar-vmax, and impression >= 70
    const arSnap = baseSnap({
      caseId: 'aortic-regurgitation-severe',
      measurements: [mkMeas('ar-pht')],
      impressionScore: 85,
    });
    assert.deepEqual(evaluateTasks(arSnap, {}), []);
    assert.ok(evaluateTasks(arSnap, { 'cw-as-vmax': true }).includes('impression-ar'));

    // 4. Severe MS task requires mitral-e-ok, mitral-pht, and impression >= 70
    const msSnap = baseSnap({
      caseId: 'mitral-stenosis-severe',
      measurements: [mkMeas('mitral-pht')],
      impressionScore: 80,
    });
    assert.deepEqual(evaluateTasks(msSnap, {}), []);
    assert.ok(evaluateTasks(msSnap, { 'mitral-e-ok': true }).includes('impression-ms'));
  });

  it('marks exactly the tasks whose check needs their views reached by hand (handViews)', () => {
    const all = Object.fromEntries(
      ['plax', 'psax-mv', 'psax-pm', 'psax-av', 'psax-apex', 'a4c', 'a2c', 'a5c', 'a3c', 'rv-focused',
        'subcostal-4c', 'subcostal-ivc'].map((v) => [v, 100]),
    );
    // settings and an impression that meet every non-view condition of the view tasks (THI at 15 cm, ≤ 2.2 MHz, ≥ 70)
    const snap = (caseId: string, hand: Record<string, number>): LearnerSnapshot => ({
      caseId, mode: 'guided', viewProgress: all, handViewProgress: hand, bestView: null, modality: '2d',
      colorScaleMps: 0.62, colorGainDb: 0, gateStructure: null, gateFlowAngleDeg: null, measurements: [],
      impressionScore: 100, settings: { depthCm: 15, gainDb: 0, frequencyMHz: 2, harmonics: true },
    });
    const marked: string[] = [];
    for (const t of allTasks()) {
      if (!t.viewId) continue;
      const caseId = t.caseId ?? 'normal-excellent-window';
      const needsHand = t.check(snap(caseId, all)) && !t.check(snap(caseId, {}));
      assert.equal(Boolean(t.handViews), needsHand, t.id);
      if (!t.handViews) continue;
      marked.push(t.id);
      assert.ok(t.handViews.includes(t.viewId), t.id);
      // each view listed is needed: without it by hand the task stays open
      for (const v of t.handViews) assert.equal(t.check(snap(caseId, { ...all, [v]: 0 })), false, `${t.id} ${v}`);
    }
    // the 13 fundamentals, plus the optimisation, artifact and wall-motion tasks that read a view by hand
    assert.equal(marked.length, 17);
    // measurement tasks keep their preset image: TAPSE, Simpson and the LVOT diameter are not marked
    for (const id of ['tapse-ok', 'simpson-edv', 'lvot-diameter-ok']) {
      assert.equal(allTasks().find((t) => t.id === id)?.handViews, undefined, id);
    }
  });

  it('completes the Simpson tasks only with a trace in A4C and technique ≥ 0.75, as the biplane task after them', () => {
    const snap = (measurements: Partial<Measurement>[]): LearnerSnapshot => ({
      caseId: 'normal-excellent-window', mode: 'guided', viewProgress: {}, handViewProgress: {}, bestView: null,
      modality: '2d', colorScaleMps: 0.62, colorGainDb: 0, gateStructure: null, gateFlowAngleDeg: null,
      measurements: measurements as Measurement[], impressionScore: null,
      settings: { depthCm: 15, gainDb: 0, frequencyMHz: 2, harmonics: true },
    });
    const task = (id: string) => allTasks().find((t) => t.id === id)!;
    const trace = (measurementId: string, sourceViewId: string, score: number) =>
      ({ measurementId, sourceViewId, technique: { score, findings: [] } });
    const edv = task('simpson-edv'), esv = task('simpson-esv');
    assert.equal(edv.check(snap([trace('lv-edv-simpson', 'a4c', 1)])), true);
    assert.equal(edv.check(snap([trace('lv-edv-simpson', 'a2c', 1)])), false, 'an A2C trace is not «trazado en A4C»');
    assert.equal(edv.check(snap([trace('lv-edv-simpson', 'plax', 0.3)])), false);
    assert.equal(esv.check(snap([trace('lv-esv-simpson', 'a4c', 1)])), true);
    assert.equal(esv.check(snap([trace('lv-esv-simpson', 'a4c', 0.3)])), false, 'a VTS traced out of end-systole');
  });

  it('averages multi-beat ASE measurements in AF across distinct beats while deduplicating same-beat re-captures', () => {
    const afCase = makeAfTestCase();
    const afTruth = computeGroundTruth(afCase);
    const targetE = truthFor('mitral-e', afTruth)!.value;

    const mkBeat = (
      id: string,
      measurementId: string,
      value: number,
      beatIndex: number | undefined,
      units = 'm/s',
      kind: Measurement['kind'] = 'velocity',
      modality = 'pw',
    ): Measurement => ({
      id,
      measurementId,
      kind,
      label: measurementId === 'mitral-e' ? 'Onda E mitral' : measurementId,
      value,
      units,
      modality,
      createdAt: '2026-01-01T00:00:00Z',
      frameId: 10 + (beatIndex ?? 0),
      phase: 0.55,
      timeS: (beatIndex ?? 0) * 0.8,
      beatIndex,
      sourceViewId: 'a4c',
      viewScore: 92,
      imageQualityScore: 90,
      userAssisted: false,
      referenceGuidelineIds: ['ase-diastolic-2016'],
      geometry: [],
      technique: { score: 1, findings: [] },
    });

    // 3 distinct beats + 1 overwritten duplicate on beat 2 -> mean over beats 1, 2 (new), 3 = targetE
    const eBeats = [
      mkBeat('e1', 'mitral-e', targetE * 0.85, 1),
      mkBeat('e2-old', 'mitral-e', targetE * 1.6, 2),
      mkBeat('e2-new', 'mitral-e', targetE * 1.0, 2),
      mkBeat('e3', 'mitral-e', targetE * 1.15, 3),
    ];
    const agg = aggregateProtocolMeasurement(eBeats, 'mitral-e');
    assert.ok(agg && agg.isAveraged);
    assert.equal(agg.beatCount, 3);
    assert.ok(Math.abs(agg.value - targetE) < 1e-6, `Expected mean ${targetE}, got ${agg.value}`);

    // Derived calculations surface both explicit avg-mitral-e row and averaged E/e′
    const withEp = [
      ...eBeats,
      mkBeat('ep1', 'e-prime-septal', 6.0, 1, 'cm/s', 'velocity', 'tdi'),
      mkBeat('ep2', 'e-prime-septal', 8.0, 2, 'cm/s', 'velocity', 'tdi'),
    ];
    assert.equal(multiBeatAverages(withEp).length, 2);
    const derived = deriveCalculations(withEp);
    const avgRow = derived.find((d) => d.id === 'avg-mitral-e');
    assert.ok(avgRow && avgRow.label.includes('prom. 3 lat.'));
    const eeRow = derived.find((d) => d.id === 'e-eprime');
    assert.ok(eeRow && eeRow.inputs.includes('prom. 3 lat.'));
    assert.ok(
      Math.abs(Number(eeRow!.value) - (targetE * 100) / 7.0) < 0.15,
      `Expected E/e′ from averaged beats, got ${eeRow?.value}`,
    );

    // Scoring evaluates the 3-beat mean against AF truth and notes ASE multi-beat averaging
    const score = scoreMeasurements(afCase, afTruth, eBeats);
    const eRow = score.rows.find((r) => r.measurementId === 'mitral-e');
    assert.ok(eRow && eRow.points === 100, `Expected 100 pts on 3-beat mean, got ${eRow?.points}`);
    assert.ok(eRow!.comment.includes('Promedio ASE (3 latidos)'));

    // Legacy captures without beatIndex still fall back to latest-wins
    const legacy = [mkBeat('l1', 'mitral-e', 0.5, undefined), mkBeat('l2', 'mitral-e', 1.1, undefined)];
    const legacyAgg = aggregateProtocolMeasurement(legacy, 'mitral-e');
    assert.ok(legacyAgg && !legacyAgg.isAveraged && legacyAgg.value === 1.1);
  });
});

describe('caliper ends on a border', () => {
  const edges = (id: string, along: number[], ends: [number, number]) =>
    evaluateTechnique(getMeasurementSpec(id)!, {
      modality: '2d', viewId: 'plax', viewScore: 90, phase: 0.5, phaseMarks: null, gate: null,
      segmentStructures: along, segmentEndsOutside: ends,
    }).findings.find((f) => f.code === 'edges')?.level;
  const lvot = Array<number>(8).fill(Structure.Lvot);
  const la = Array<number>(8).fill(Structure.LaCavity);

  it('takes a thin wall with another blood space behind it as the border', () => {
    // LVOT posterior end on the aortomitral curtain, aortic root right behind it
    assert.equal(edges('lvot-diameter', lvot, [Structure.LvWallSeptal, Structure.AorticRoot]), 'ok');
    // LA AP anterior end on the posterior aortic wall
    assert.equal(edges('la-ap', la, [Structure.AorticRoot, Structure.LaWall]), 'ok');
  });

  it('still flags an end that stops inside the cavity or outside the sector', () => {
    assert.equal(edges('lvot-diameter', lvot, [Structure.Lvot, Structure.Lvot]), 'warn');
    assert.equal(edges('la-ap', la, [Structure.LaCavity, Structure.LaWall]), 'warn');
    assert.equal(edges('la-ap', la, [Structure.None, Structure.LaWall]), 'warn');
  });

  it('leaves the aortic root unjudged: its wall carries the lumen label', () => {
    const root = Array<number>(8).fill(Structure.AorticRoot);
    assert.equal(edges('aortic-root', root, [Structure.AorticRoot, Structure.AorticRoot]), undefined);
  });
});

describe('a caliper across the pericardial effusion', () => {
  const findings = (along: number[], ends?: [number, number]) =>
    evaluateTechnique(getMeasurementSpec('pericardial-effusion')!, {
      modality: '2d', viewId: 'plax', viewScore: 90, phase: 0.02, phaseMarks: null, gate: null, segmentStructures: along,
      segmentEndsOutside: ends,
    }).findings;
  const placement = (along: number[]) => findings(along).find((f) => f.code === 'placement')!;
  const effusion = (k: number, other: number = Structure.LvWallInferior) =>
    [...Array<number>(k).fill(Structure.PericardialEffusion), ...Array<number>(10 - k).fill(other)];

  it('grades the echo-free space without wall wording, and a caliper off it as invalid', () => {
    const on = placement(Array<number>(10).fill(Structure.PericardialEffusion));
    assert.equal(on.level, 'ok');
    assert.equal(on.message, 'Caliper sobre el espacio pericárdico libre de ecos.');
    const off = placement([...Array<number>(3).fill(Structure.PericardialEffusion), ...Array<number>(7).fill(Structure.LvCavity)]);
    assert.equal(off.level, 'invalid');
    for (const f of [on, off]) assert.doesNotMatch(f.message, /pared/);
    // at least 80 % of the caliper in the space: one that runs on through the LV wall is not the effusion
    assert.equal(placement(effusion(7)).level, 'invalid');
    assert.equal(placement(effusion(8)).level, 'ok');
  });

  it('asks for both layers: an end that stops inside the effusion warns', () => {
    const edges = (ends: [number, number]) => findings(effusion(10), ends).find((f) => f.code === 'edges');
    assert.equal(edges([Structure.LvWallInferior, Structure.Pericardium]), undefined);
    assert.equal(edges([Structure.LvWallInferior, Structure.PericardialEffusion])?.level, 'warn');
  });
});

describe('placement feedback on a strip', () => {
  it('names the target once: no «Volumen de muestra en volumen de muestra en…»', () => {
    // the labels carried their own prefix: 50 of these 56 messages read doubled, e.g. «debe estar en volumen de muestra
    // en las puntas…» or «no atraviesa línea de Doppler continuo a través de la válvula aórtica»
    const strip = ['velocity', 'vti', 'auto-vti', 'slope', 'tapse', 'time'];
    let checked = 0;
    for (const spec of MEASUREMENT_SPECS) {
      if (!spec.placement || !strip.includes(spec.tool)) continue;
      const target = spec.placement.structures[0]!;
      for (const modality of spec.modalities)
        for (const at of [target, Structure.Lung]) {
          const gate = { structure: at, lineStructures: [at], flowAngleDeg: 0, flowPresent: true };
          const t = evaluateTechnique(spec, { modality, viewId: spec.views[0]!, viewScore: 90, phase: 0.5,
            phaseMarks: null, gate: gate as MeasurementContext['gate'] });
          for (const f of t.findings.filter((x) => x.code === 'placement')) {
            checked++;
            assert.doesNotMatch(f.message, /(en|de|atraviesa) (volumen de muestra|l[ií]nea|haz|cursor)|\bde el\b|\ben entre\b/i,
              spec.id + ' ' + modality);
          }
        }
    }
    assert.ok(checked >= 50, `${checked} messages`);
  });
});

describe('an M-mode LV line oblique to the minor axis', () => {
  const lvMmode = (id: string, obliquity: number | undefined, over: Partial<MeasurementContext> = {}) =>
    evaluateTechnique(getMeasurementSpec(id)!, {
      modality: 'm-mode', viewId: 'plax', viewScore: 90, phase: 0, phaseMarks: null,
      gate: { structure: 0, tissue: 0, flowPresent: false, flowAngleDeg: null,
        lineStructures: [Structure.LvWallSeptal, Structure.LvCavity, Structure.LvWallLateral, Structure.LvWallInferior],
        ...(obliquity !== undefined ? { lvAxisObliquityDeg: obliquity } : {}) },
      ...over,
    });
  const oblique = (t: ReturnType<typeof lvMmode>) => t.findings.find((f) => /eje corto del VI/.test(f.message));

  it('warns past 15° in PLAX, with the overestimate 1/cos α, and costs the item a quarter of its technique', () => {
    for (const id of ['lv-edd', 'lv-esd', 'ivsd', 'lvpwd']) {
      const at24 = lvMmode(id, 24);
      const f = oblique(at24);
      assert.equal(f?.level, 'warn', id);
      assert.equal(f?.message, 'Cursor a 24° del eje corto del VI: el modo M sobrestima ≈9 %. Mide en 2D o en PSAX.');
      // the warn is the intended teaching cost: the same capture on axis scores 0.75 of it
      assert.ok(Math.abs(at24.score - 0.75 * lvMmode(id, 10).score) < 1e-9, `${id}: ${at24.score}`);
    }
  });

  it('stays silent on axis, in PSAX, for a 2D caliper, for other items and on earlier saves', () => {
    assert.equal(oblique(lvMmode('lv-edd', 10)), undefined);
    assert.equal(oblique(lvMmode('lv-edd', 15)), undefined);
    assert.equal(oblique(lvMmode('lv-edd', undefined)), undefined, 'a save from before the angle was kept');
    assert.equal(oblique(lvMmode('lv-edd', 24, { viewId: 'psax-pm' })), undefined, 'PSAX cuts a round cavity');
    assert.equal(oblique(lvMmode('la-ap', 24)), undefined);
    const twoD = lvMmode('lv-edd', 24, {
      modality: '2d', segmentStructures: Array<number>(8).fill(Structure.LvCavity),
    });
    assert.equal(oblique(twoD), undefined, 'a 2D caliper is placed by its own segment');
  });
});

describe('the verified CW envelopes and the beam angle', () => {
  it('claims no angle a verified envelope was never measured at', () => {
    const alignment = (id: string, flags: Partial<MeasurementContext>) =>
      evaluateTechnique(getMeasurementSpec(id)!, {
        modality: 'cw',
        viewId: 'a4c',
        viewScore: 90,
        phase: 0.2,
        phaseMarks: null,
        gate: null,
        ...flags,
      }).findings.find((f) => f.code === 'alignment');
    // «dentro de 20°» was printed on verified TR and LVOT envelopes whose angle nobody measured: 26,7° on the HCM jet
    const tr = alignment('tr-vmax', { verifiedTrEnvelope: true });
    const lvot = alignment('lvot-peak-velocity', { viewId: 'a5c', verifiedLvotEnvelope: true });
    const mitral = alignment('mitral-vti', { verifiedMitralEnvelope: true });
    for (const f of [tr, lvot]) {
      assert.equal(f?.level, 'ok');
      assert.equal(f?.message, 'El haz recoge la cresta del chorro.');
    }
    assert.equal(mitral?.level, 'ok');
    assert.equal(mitral?.message, 'La línea CW recoge el núcleo del llenado mitral.');
  });
  it('names the slide that aligns an aortic CW jet, on that warning only', () => {
    const at = (id: string, flowAngleDeg: number) =>
      evaluateTechnique(getMeasurementSpec(id)!, {
        modality: 'cw', viewId: 'a3c', viewScore: 90, phase: 0.2, phaseMarks: null,
        gate: { structure: 0, tissue: 0, lineStructures: [Structure.AorticValve], flowPresent: true, flowAngleDeg },
      }).findings.find((f) => f.code === 'alignment');
    const slide = 'Desliza la sonda hacia abajo sin perder el plano apical.';
    assert.equal(at('av-vmax', 24)?.level, 'warn');
    assert.ok(at('av-vmax', 24)?.message.endsWith('(cos θ). ' + slide));
    assert.ok(at('ar-vmax', 26)?.message.endsWith(slide));
    assert.ok(!at('av-vmax', 15)?.message.includes(slide));
    assert.equal(at('mr-vmax', 24)?.level, 'warn');
    assert.ok(!at('mr-vmax', 24)!.message.includes(slide));
  });
});

describe('pulmonary-vein S reversal in the report', () => {
  // The velocity tool saves |v|; the clicked point on the strip keeps the sign the report needs.
  const wave = (measurementId: string, value: number, y: number, acquisitionId = 1) =>
    ({
      id: measurementId, measurementId, kind: 'velocity', label: measurementId, value, units: 'm/s', modality: 'pw',
      createdAt: '2026-01-01T00:00:00Z', frameId: 1, phase: 0.2, timeS: 0.2, sourceViewId: 'a4c', viewScore: 90,
      imageQualityScore: 90, userAssisted: false, referenceGuidelineIds: [], geometry: [{ x: 50, y }],
      captureStrip: { x: 0, y: 300, width: 400, height: 200, secondsPerColumn: 0.01, topValue: 1, bottomValue: -1, acquisitionId },
    }) as unknown as Measurement;
  const sd = (s: number, d: number, dAcquisition = 1) =>
    deriveCalculations([wave('pv-s', 0.24, s), wave('pv-d', 0.55, d, dAcquisition)]).find((r) => r.id === 'pv-sd-ratio')?.value;
  it('shows a reversed systolic wave as «S invertida», not as a blunted S/D', () => {
    // baseline at y 400: S below it (−0.24, prolapse MR), D above it (+0.55)
    assert.equal(sd(424, 345), 'S invertida');
  });
  it('keeps the S/D ratio when S and D share a sign', () => {
    assert.equal(sd(376, 345), '0.44');
  });
  it('compares signs within one acquisition only', () => {
    // invert negates the data, not the axis, and starts a new acquisition: S above, D below after inverting
    assert.equal(sd(376, 455, 2), '0.44');
  });
});
