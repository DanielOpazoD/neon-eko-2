import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { lvMassDevereuxG } from '@/clinical/formulas';
import { deriveCalculations, type DerivedRow } from '@/education/report';
import { scoreMeasurements } from '@/education/scoring/scoring';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import type { Measurement } from '@/simulator/measurements/types';
import {
  examSummaryOf,
  impressionCorrected,
  modelComparisonRows,
  scoreRowCells,
  showsScoredTruth,
  type ExamInputs,
} from './examSummary';

describe('the score table of the report and the answer key (decision 257)', () => {
  const caseId = 'aortic-stenosis-severe';
  const truth = computeGroundTruth(loadCaseById(caseId));
  const practice: ExamInputs = {
    caseId,
    mode: 'sandbox',
    truth,
    viewProgress: {},
    measurements: [],
    impressionSelection: [],
    impressionChecked: false,
  };
  const shown = (s: ExamInputs, examFinished = false) => {
    const corrected = impressionCorrected({ ...s, examFinished });
    return examSummaryOf(s)!
      .measurements.rows.filter((r) => showsScoredTruth(r, corrected))
      .map((r) => r.measurementId);
  };

  it('keeps the model value of a required measurement not yet taken until «Corregir»', () => {
    const rows = examSummaryOf(practice)!.measurements.rows;
    assert.ok(rows.length >= 3, 'the stenosis requires its LVOT and aortic measurements');
    assert.ok(rows.some((r) => r.measurementId === 'av-vmax'));
    // the table gave the severe stenosis its Vmax and VTIs before anything was measured
    assert.deepEqual(shown(practice), []);
    assert.deepEqual(
      shown({ ...practice, impressionChecked: true }),
      rows.map((r) => r.measurementId),
    );
  });

  it('compares a value the learner measured at once', () => {
    const vmax: Measurement = {
      id: 'm1',
      kind: 'velocity',
      label: 'Velocidad máxima aórtica',
      measurementId: 'av-vmax',
      technique: null,
      value: 4.3,
      units: 'm/s',
      modality: 'cw',
      sourceViewId: null,
      viewScore: 90,
      frameId: 1,
      phase: 0,
      timeS: 0,
      geometry: [],
      imageQualityScore: null,
      userAssisted: false,
      referenceGuidelineIds: [],
      createdAt: '2026-01-01T00:00:00Z',
    };
    assert.deepEqual(shown({ ...practice, measurements: [vmax] }), ['av-vmax']);
  });

  it('compares a free caliper only once the impression is corrected: before, it was an oracle', () => {
    // a free 2.0 cm caliper stands for the closest required distance; matched at once, its row showed the model's LVOT
    // diameter, the error and the points, and moving it until «Dentro de tolerancia» found the answer
    const caliper: Measurement = {
      id: 'm2',
      kind: 'linear',
      label: 'Distancia',
      measurementId: null,
      technique: null,
      value: 2.0,
      units: 'cm',
      modality: '2d',
      sourceViewId: null,
      viewScore: 90,
      frameId: 1,
      phase: 0,
      timeS: 0,
      geometry: [],
      imageQualityScore: null,
      userAssisted: false,
      referenceGuidelineIds: [],
      createdAt: '2026-01-01T00:00:00Z',
    };
    const before = examSummaryOf({ ...practice, measurements: [caliper] })!.measurements.rows;
    assert.ok(before.every((r) => r.measured === null && r.errorPct === null && r.points === 0));
    assert.deepEqual(shown({ ...practice, measurements: [caliper] }), []);
    assert.match(before[0]!.comment, /se compara al corregir/);
    const after = examSummaryOf({ ...practice, measurements: [caliper], impressionChecked: true })!
      .measurements.rows;
    assert.ok(
      after.some((r) => r.measured === 2.0),
      'after «Corregir» it stands for a required distance',
    );
  });

  it('says in the finished exam that a free measurement does not score, and only there', () => {
    // a free 2.10 cm PLAX caliper, the model's LVOT diameter: «— · 0» with no reason before
    const caliper = { ...taken('x', 2.1, 'cm'), measurementId: null, sourceViewId: 'plax' };
    const exam = examSummaryOf({ ...practice, mode: 'exam', measurements: [caliper] })!.measurements.rows;
    const lvot = exam.find((r) => r.measurementId === 'lvot-diameter')!;
    assert.equal(lvot.measured, null);
    assert.equal(lvot.points, 0);
    assert.match(scoreRowCells(lvot).note ?? '', /lista del protocolo/);
    // no free CW velocity: the aortic Vmax row has nothing to explain
    assert.equal(scoreRowCells(exam.find((r) => r.measurementId === 'av-vmax')!).note, null);
    // practice before «Corregir» does not tell which row a free value can take; after it, the value is matched
    const before = examSummaryOf({ ...practice, measurements: [caliper] })!.measurements.rows;
    assert.ok(before.every((r) => scoreRowCells(r).note === null));
    const after = examSummaryOf({ ...practice, measurements: [caliper], impressionChecked: true })!.measurements.rows;
    assert.equal(after.find((r) => r.measurementId === 'lvot-diameter')!.points, 100);
  });

  it('shows the whole key in the exam once it is finished, the only time its table is shown', () => {
    const exam: ExamInputs = { ...practice, mode: 'exam' };
    const rows = examSummaryOf(exam)!.measurements.rows;
    assert.deepEqual(shown(exam, true), rows.map((r) => r.measurementId));
  });
});

/** A protocol measurement as the panel commits it, with a view good enough to count. */
function taken(measurementId: string, value: number, units: string, extra: Partial<Measurement> = {}): Measurement {
  return {
    id: `m-${measurementId}-${value}`,
    kind: 'linear',
    label: measurementId,
    measurementId,
    technique: null,
    value,
    units,
    modality: '2d',
    sourceViewId: null,
    viewScore: 90,
    frameId: 1,
    phase: 0,
    timeS: 0,
    geometry: [],
    imageQualityScore: null,
    userAssisted: false,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
    ...extra,
  };
}

describe('the score table says how far and why a row lost points', () => {
  const row = (caseId: string, m: Measurement, required?: { measurementId: string; tolerancePct: number }) => {
    const base = loadCaseById(caseId);
    const caseDef = required ? { ...base, requiredMeasurements: [required] } : base;
    return scoreMeasurements(caseDef, computeGroundTruth(base), [m]).rows.find(
      (r) => r.measurementId === m.measurementId,
    )!;
  };

  it('prints a thin wall to the hundredth: «1,1 | 1,1 | 4 %» told nothing', () => {
    const r = row('hocm-sam', taken('lvpwd', 1.14, 'cm'));
    assert.equal(r.points, 100);
    assert.deepEqual(scoreRowCells(r), { measured: '1,14 cm', model: '1,10 cm', delta: '+4 %', note: null });
  });

  it('prints a low e′ to the tenth and says it is out of tolerance', () => {
    // «5 | 4 | 15 %» at 93 Pts, with no reason shown
    const r = row('hfref-severe-mr', taken('e-prime-septal', 4.6, 'cm/s', { kind: 'velocity', modality: 'tdi' }), {
      measurementId: 'e-prime-septal',
      tolerancePct: 12,
    });
    assert.ok(r.points < 100);
    assert.deepEqual(scoreRowCells(r), {
      measured: '4,6 cm/s',
      model: '4,0 cm/s',
      delta: '+15 %',
      note: 'Fuera de tolerancia (±12,5 %)',
    });
  });

  it('shows the cos θ that cost an LVOT VTI inside its tolerance a quarter of its points', () => {
    const angle = 'Ángulo haz–flujo 26,4°: la velocidad se subestima un 10 % (cos θ).';
    const vti = taken('lvot-vti', 19.03, 'cm', {
      kind: 'vti',
      modality: 'pw',
      technique: {
        score: 0.75,
        findings: [
          { code: 'view', level: 'ok', message: 'Vista adecuada.' },
          { code: 'alignment', level: 'warn', message: angle },
        ],
      },
    });
    const r = row('normal-excellent-window', vti);
    assert.equal(r.points, 75);
    const c = scoreRowCells(r);
    assert.equal(c.delta, '\u221212 %');
    assert.equal(c.note, angle);
    // an invalid finding is the reason before a warning
    const invalid = row('normal-excellent-window', {
      ...vti,
      technique: {
        score: 0.4,
        findings: [...vti.technique!.findings, { code: 'placement', level: 'invalid', message: 'Fuera del TSVI.' }],
      },
    });
    assert.equal(scoreRowCells(invalid).note, 'Fuera del TSVI.');
  });

  it('names a view too poor to measure on, and gives an unmeasured row no reason', () => {
    const poor = row('normal-excellent-window', taken('lv-edd', 4.8, 'cm', { viewScore: 30 }));
    assert.ok(poor.points < 100);
    assert.equal(scoreRowCells(poor).note, 'Vista de baja calidad: medición no válida.');
    const normal = loadCaseById('normal-excellent-window');
    const missing = scoreMeasurements(normal, computeGroundTruth(normal), []).rows[0]!;
    const c = scoreRowCells(missing);
    assert.equal(c.measured, '—');
    assert.equal(c.delta, '—');
    assert.equal(c.note, null);
  });

  it('gives the Δ a decimal only when it rounds to the tolerance, and no sign at zero', () => {
    const cells = (measured: number, points = 100) =>
      scoreRowCells({ measurementId: 'lv-edd', units: 'cm', truth: 5, measured, points, tolerancePct: 12 });
    assert.equal(cells(5.62, 98).delta, '+12,4 %');
    assert.equal(cells(4.42).delta, '\u221211,6 %');
    assert.equal(cells(5.5).delta, '+10 %');
    assert.equal(cells(5.001).delta, '0 %');
  });
});

describe('«Otras medidas»: the learner\'s calculations beside the model', () => {
  const t = computeGroundTruth(loadCaseById('aortic-stenosis-severe'));
  const derived = (id: string, label: string, num?: number): DerivedRow => ({
    id, label, value: '', formula: '', inputs: '', ...(num === undefined ? {} : { num }),
  });

  it('compares FEVI, VS, AVA, E/e′, PSVD and IVAI, the biplane standing for the single plane', () => {
    const rows = modelComparisonRows(
      [
        derived('ef-simpson', 'FEVI (Simpson monoplano)', 55),
        derived('ef-biplane', 'FEVI (Simpson biplano)', 60),
        derived('sv-doppler', 'Volumen sistólico (Doppler)', 70),
        derived('ava-continuity', 'AVA por continuidad', 0.75),
        derived('lv-fs', 'Fracción de acortamiento (VI)', 30),
        derived('rvsp', 'PSVD estimada (PAD 3 mmHg)', 40),
        derived('la-volume-index', 'Índice de volumen de la AI', 45),
        derived('sv-simpson', 'Volumen sistólico (Simpson monoplano)', 64),
      ],
      t,
    );
    assert.deepEqual(rows.map((r) => r.measurementId), [
      'ef-biplane',
      'sv-simpson',
      'sv-doppler',
      'ava-continuity',
      'rvsp',
      'la-volume-index',
    ]);
    assert.ok(rows.every((r) => r.points === null));
    const ef = scoreRowCells(rows[0]!);
    assert.equal(ef.model, `${Math.round(t.lv.efPct)} %`);
    assert.equal(ef.measured, '60 %');
    assert.equal(ef.note, null, 'unscored: no reason line');
    assert.equal(scoreRowCells(rows[3]!).model, `${t.aorticValve.continuityAvaCm2.toFixed(2).replace('.', ',')} cm²`);
    // a case without a TR jet has no PSVD to compare with
    const noTr = { ...t, rightHeart: { ...t.rightHeart, rvspMmHg: null } };
    assert.ok(!modelComparisonRows([derived('rvsp', 'PSVD', 40)], noTr).length);
  });

  it('compares the aortic mean gradient with the model\'s, unscored', () => {
    const trace = taken('av-vti', 100, 'cm', { kind: 'vti', modality: 'cw', derived: { meanGradientMmHg: 43 } });
    const [mg] = modelComparisonRows(deriveCalculations([trace]), t);
    assert.equal(mg?.measurementId, 'av-mean-gradient');
    assert.equal(mg?.truth, t.aorticValve.meanGradientMmHg);
    assert.equal(mg?.points, null);
    assert.equal(scoreRowCells(mg!).measured, '43 mmHg');
  });

  it('compares E/e′ only when it is the average, the model\'s', () => {
    const e = taken('mitral-e', 0.65, 'm/s', { kind: 'velocity', modality: 'pw' });
    const septal = taken('e-prime-septal', 6, 'cm/s', { kind: 'velocity', modality: 'tdi' });
    const lateral = taken('e-prime-lateral', 8, 'cm/s', { kind: 'velocity', modality: 'tdi' });
    assert.deepEqual(modelComparisonRows(deriveCalculations([e, septal]), t), []);
    const [average] = modelComparisonRows(deriveCalculations([e, septal, lateral]), t);
    assert.equal(average?.measurementId, 'e-eprime');
    assert.equal(average?.label, 'E/e′ promedio');
    assert.equal(scoreRowCells(average!).measured, '9,3');
  });

  it('compares no E/e′ where the model\'s algorithm reads none: mitral stenosis', () => {
    const ee = [derived('e-eprime', 'E/e′ promedio', 19.1)];
    assert.deepEqual(modelComparisonRows(ee, computeGroundTruth(loadCaseById('mitral-stenosis-severe'))), []);
    const hfref = computeGroundTruth(loadCaseById('hfref-severe-mr'));
    assert.equal(modelComparisonRows(ee, hfref)[0]?.measurementId, 'e-eprime');
  });

  it('compares the volumetric MR fraction with the model\'s, and none in a case without MR', () => {
    const mvp = computeGroundTruth(loadCaseById('mvp-primary-mr'));
    const ms = [
      taken('lv-edv-simpson', 179, 'mL', { kind: 'volume', sourceViewId: 'a4c' }),
      taken('lv-esv-simpson', 62, 'mL', { kind: 'volume', sourceViewId: 'a4c' }),
      taken('lvot-diameter', 2.02, 'cm'),
      taken('lvot-vti', 12.8, 'cm', { kind: 'vti', modality: 'pw' }),
      taken('mr-vmax', 5, 'm/s', { kind: 'velocity', modality: 'cw' }),
    ];
    const rf = modelComparisonRows(deriveCalculations(ms), mvp).find((r) => r.measurementId === 'mr-rf');
    assert.equal(rf?.truth, mvp.regurgitation.mr!.regurgitantFractionPct);
    assert.deepEqual(scoreRowCells(rf!), { measured: '65 %', model: '57 %', delta: '+13 %', note: null });
    // A 15.6 cm LVOT VTI gives 50 mL forward out of 117 mL, matching the integrated late-systolic MR fraction.
    const matched = ms.map((m) => m.measurementId === 'lvot-vti' ? { ...m, value: 15.6 } : m);
    const match = modelComparisonRows(deriveCalculations(matched), mvp).find((r) => r.measurementId === 'mr-rf');
    assert.deepEqual(scoreRowCells(match!), { measured: '57 %', model: '57 %', delta: '0 %', note: null });
    // the volume is reported, not compared: the difference of two volumes carries both errors
    assert.ok(!modelComparisonRows(deriveCalculations(ms), mvp).some((r) => r.measurementId === 'mr-rvol-volumetric'));
    assert.ok(!modelComparisonRows(deriveCalculations(ms), t).some((r) => r.measurementId === 'mr-rf'));
  });

  it('compares lv-edv-index (VTDVI) with the model value, even on EDV-only studies', () => {
    const ar = computeGroundTruth(loadCaseById('aortic-regurgitation-severe'));
    const edvOnly = [taken('lv-edv-simpson', 220, 'mL', { kind: 'volume', sourceViewId: 'a4c' })];
    const [vtdvi] = modelComparisonRows(deriveCalculations(edvOnly, ar.bsaM2), ar);
    assert.equal(vtdvi?.measurementId, 'lv-edv-index');
    assert.equal(vtdvi?.units, 'mL/m²');
    assert.ok(Math.abs(vtdvi!.truth - ar.lv.edvMl / ar.bsaM2) < 1e-9);
    assert.ok(Math.abs(vtdvi!.measured! - 220 / ar.bsaM2) < 1e-9);
    assert.equal(vtdvi?.points, null);
    assert.match(scoreRowCells(vtdvi!).measured, /mL\/m²$/);
  });

  it('compares lv-mass-index (IMVI) with the model value', () => {
    const ar = computeGroundTruth(loadCaseById('aortic-regurgitation-severe'));
    const plax = [
      taken('lv-edd', ar.lv.eddCm, 'cm', { sourceViewId: 'plax' }),
      taken('ivsd', ar.lv.ivsdCm, 'cm', { sourceViewId: 'plax' }),
      taken('lvpwd', ar.lv.lvpwdCm, 'cm', { sourceViewId: 'plax' }),
    ];
    const [imvi] = modelComparisonRows(deriveCalculations(plax, ar.bsaM2), ar);
    const expected = lvMassDevereuxG(ar.lv.eddCm, ar.lv.ivsdCm, ar.lv.lvpwdCm) / ar.bsaM2;
    assert.equal(imvi?.measurementId, 'lv-mass-index');
    assert.equal(imvi?.units, 'g/m²');
    assert.ok(Math.abs(imvi!.truth - expected) < 1e-9);
    assert.ok(Math.abs(imvi!.measured! - expected) < 1e-9);
    assert.equal(imvi?.points, null);
    assert.deepEqual(scoreRowCells(imvi!), { measured: '129 g/m²', model: '129 g/m²', delta: '0 %', note: null });
  });

  it('compares nothing the learner did not calculate: no study, or a free caliper, gives no row', () => {
    // a free measurement records no structure: compared with the closest true value, a 3.4 cm caliper across the RV
    // read −3 % against the LA diameter. Only the calculations named above are compared, by their id
    assert.deepEqual(modelComparisonRows(deriveCalculations([]), t), []);
    const caliper = { ...taken('x', 3.4, 'cm'), measurementId: null };
    assert.deepEqual(modelComparisonRows(deriveCalculations([caliper], t.bsaM2), t), []);
  });
});
