import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { expectedFindings, FINDINGS, getFinding, scoreImpression } from './impression';

/** A label that names a rhythm, or the algorithm of one (ASE 2025 has one for sinus rhythm and one for AF). */
const NAMES_AF = /\bFA\b|fibrilaci/i;
const NAMES_SINUS = /sinusal/i;

describe('structured impression and the rhythm of the case', () => {
  it('names a rhythm only in the rhythm finding: the sheet is the same for every case', () => {
    for (const f of FINDINGS) {
      if (f.id === 'af') continue;
      assert.doesNotMatch(f.label, NAMES_AF, `${f.id}: «${f.label}»`);
      assert.doesNotMatch(f.label, NAMES_SINUS, `${f.id}: «${f.label}»`);
    }
  });

  it('expects no finding whose label contradicts the case rhythm, across the cases', () => {
    let sinusFillingPressure = 0;
    for (const { id } of listCases()) {
      const t = computeGroundTruth(loadCaseById(id));
      const af = t.rhythm === 'atrial-fibrillation';
      for (const f of expectedFindings(t)) {
        const label = getFinding(f)?.label ?? '';
        assert.doesNotMatch(label, af ? NAMES_SINUS : NAMES_AF, `${id} (${t.rhythm}): «${label}»`);
        if (!af && f.startsWith('filling-pressure-')) sinusFillingPressure++;
      }
    }
    // the filling pressure is concluded in sinus rhythm too (assessDiastolic): the check above is not empty
    assert.ok(sinusFillingPressure > 0, 'a sinus-rhythm case expects a filling-pressure finding');
  });
});

describe('the conclusion wording', () => {
  it('drops the checklist criterion from the report label of the seven findings that carry one', () => {
    const withReportLabel = FINDINGS.filter((f) => f.reportLabel);
    assert.deepEqual(
      withReportLabel.map((f) => f.id),
      ['ef-normal', 'ef-mild', 'ef-moderate', 'ef-severe', 'ms-present', 'rv-dysfunction', 'la-dilated'],
    );
    for (const f of withReportLabel) {
      assert.match(f.label, /\d/, `${f.id}: the checklist keeps its criterion`);
      assert.doesNotMatch(f.reportLabel!, /[\d()<>≥≤]/, `${f.id}: «${f.reportLabel}»`);
    }
    // the systolic dysfunction names its ventricle in the report
    for (const id of ['ef-mild', 'ef-moderate', 'ef-severe']) assert.match(getFinding(id)!.reportLabel!, /del VI$/);
  });
});

describe('aortic regurgitation is graded like the mitral one', () => {
  it('expects the severe AR case severe, and no AR finding in any other case', () => {
    for (const { id } of listCases()) {
      const ar = expectedFindings(computeGroundTruth(loadCaseById(id))).filter((f) => f.startsWith('ar-'));
      assert.deepEqual(ar, id === 'aortic-regurgitation-severe' ? ['ar-severe'] : [], id);
    }
    // one grade at a time, as AS and MR
    assert.deepEqual(
      FINDINGS.filter((f) => f.exclusive === 'ar').map((f) => f.id),
      ['ar-mild', 'ar-moderate', 'ar-severe'],
    );
    assert.equal(getFinding('ar-present'), undefined);
  });
});

describe('mitral valve prolapse', () => {
  it('expects «Prolapso mitral» in the prolapse case only, so ticking it scores full marks', () => {
    for (const { id } of listCases()) {
      const exp = expectedFindings(computeGroundTruth(loadCaseById(id)));
      assert.equal(exp.includes('mvp'), id === 'mvp-primary-mr', id);
    }
    const exp = expectedFindings(computeGroundTruth(loadCaseById('mvp-primary-mr')));
    assert.equal(scoreImpression(exp, exp).score, 100);
    assert.deepEqual(scoreImpression(exp, exp).wrong, []);
  });
});
