import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { lvMassDevereuxG } from '@/clinical/formulas';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { pulmonaryHypertensionEvidence } from '@/clinical/guidelines/pulmonaryHypertension';
import { efCategory } from '@/clinical/guidelines/valveGrading';
import {
  correctionBasis,
  expectedFindings,
  FINDINGS,
  findingBasis,
  getFinding,
  scoreImpression,
} from './impression';
import { modelDiastolicAssessment } from './modelInterpretation';
import { pathologyImpressions } from './report';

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

/** «4,9 cm (> 4,1)» → each shown value against the cut-off in the parenthesis after it. */
function shownCriteria(line: string): boolean[] {
  return [...line.matchAll(/(\d+(?:,\d+)?)[^()·\d]*\((≥|>|<|≤) (\d+(?:,\d+)?)\)/g)].map(([, v, op, c]) => {
    const x = Number(v!.replace(',', '.'));
    const cut = Number(c!.replace(',', '.'));
    return op === '>' ? x > cut : op === '≥' ? x >= cut : op === '<' ? x < cut : x <= cut;
  });
}
const num = (line: string, re: RegExp) => Number(re.exec(line)![1]!.replace(',', '.'));
const GRADE: Record<string, string> = { none: 'sin estenosis', mild: 'leve', moderate: 'moderada', severe: 'severa' };
const VERDICT = { elevated: 'elevada', normal: 'normal', indeterminate: 'indeterminada' } as const;

describe('the basis of a corrected finding', () => {
  const cases = listCases().map(({ id }) => {
    const t = computeGroundTruth(loadCaseById(id));
    return { id, t, exp: expectedFindings(t) };
  });

  it('agrees with the answer key in every case and finding, on the shown (rounded) numbers', () => {
    for (const { id, t, exp } of cases) {
      for (const f of FINDINGS) {
        const line = findingBasis(f.id, t);
        const where = `${id} ${f.id}: «${line}»`;
        if (['tamponade', 'af', 'mvp', 'normal-study'].includes(f.id)) {
          assert.equal(line, null, where);
          continue;
        }
        assert.ok(line, where);
        assert.doesNotMatch(line, /NaN|undefined|Infinity/, where);
        assert.ok(line.length <= 90, where);
        const expected = exp.includes(f.id);
        const groupExpected = exp.find((e) => f.exclusive && getFinding(e)?.exclusive === f.exclusive);
        if (f.exclusive === 'ef')
          assert.equal(`ef-${efCategory(num(line, /FEVI ([\d,]+)/), t.sex)}`, groupExpected, where);
        else if (f.exclusive === 'as') {
          const grade = groupExpected!.slice(3);
          if (grade === 'none') assert.ok(num(line, /Vmax ([\d,]+)/) <= 2.5 && /Vmax ≥ 2,6/.test(line), where);
          else assert.match(line, new RegExp(GRADE[grade]!), where);
        } else if (f.exclusive === 'mr' || f.exclusive === 'ar') {
          const grade = groupExpected?.slice(3);
          if (grade && grade !== 'none') assert.ok(line.endsWith(`→ ${GRADE[grade]}`), where);
          else assert.match(line, /^Sin chorro|trivial/, where);
        } else if (f.id === 'diastolic-dysfunction' || f.exclusive === 'filling-pressure') {
          if (t.mitral.effectiveAreaCm2 <= 1.5) assert.equal(line, 'No aplica: estenosis mitral', where);
          else if (id === 'mvp-primary-mr' || id === 'pulmonary-hypertension-rv') {
            assert.equal(line, id === 'mvp-primary-mr' ? 'No aplica: IM primaria severa' : 'No aplica: hipertensión pulmonar precapilar');
            assert.equal(expected, false, where);
            assert.equal(modelDiastolicAssessment(t).fillingPressure, 'not-assessed');
          } else if (f.id === 'diastolic-dysfunction')
            assert.ok(line.endsWith(expected ? '→ disfunción' : '→ normal'), where);
          else {
            const fp = modelDiastolicAssessment(t).fillingPressure as keyof typeof VERDICT;
            assert.ok(line.endsWith(`→ ${VERDICT[fp]}`), where);
            assert.equal(fp === 'normal' ? undefined : `filling-pressure-${fp}`, groupExpected, where);
          }
        } else if (f.id === 'rwma') assert.equal(/segmentos alterados/.test(line), expected, where);
        else if (f.id === 'effusion') assert.equal(line !== 'Sin derrame', expected, where);
        else if (f.id === 'ph-probable') {
          const shown = pulmonaryHypertensionEvidence({
            trVelocityMps: num(line, /IT ([\d,]+)/),
            rvBasalDiameterCm: t.rv.basalDiameterCm,
            ivcDiameterCm: t.rightHeart.ivcCm,
          });
          assert.equal(shown.suggestive, expected, where);
          assert.ok(line.endsWith(expected ? '→ sugestiva' : '→ no sugestiva'), where);
        } else if (f.id === 'tr-significant' && !t.regurgitation.tr) assert.equal(expected, false, where);
        else if (f.id === 'lvh' && exp.includes('asymmetric-septal-hypertrophy')) {
          assert.equal(expected, false, where);
          assert.ok(line.endsWith('→ hipertrofia septal asimétrica'), where);
        } else {
          // one value or several against their cut-offs: the dilated LV takes either criterion, the others all
          const met = shownCriteria(line);
          assert.ok(met.length > 0, where);
          assert.equal(f.id === 'lv-dilated' ? met.some(Boolean) : met.every(Boolean), expected, where);
          // and the verdict it ends with
          assert.equal(!/→ (normal|no |sin )/.test(line), expected, where);
        }
      }
    }
  });

  it('names the deciding criteria of the filling pressure and LV hypertrophy by IMVI', () => {
    const line = (c: string, f: string) => findingBasis(f, cases.find((x) => x.id === c)!.t)!;
    assert.match(line('mvp-primary-mr', 'filling-pressure-elevated'), /^No aplica: IM primaria severa$/);
    assert.match(line('hfref-severe-mr', 'filling-pressure-elevated'), /^e′ reducida · E\/e′ 21,1 · PSAP 48: 3 de 3 positivos → elevada$/);
    assert.match(line('aortic-stenosis-severe', 'filling-pressure-elevated'), /2 de 3 positivos → elevada$/);
    assert.match(line('hocm-sam', 'filling-pressure-elevated'), /IVAI 37: 1 de 3 positivos → elevada$/);
    assert.doesNotMatch(line('aortic-regurgitation-severe', 'diastolic-dysfunction'), /engrosad|hipertrofia/);
    // a wrong «Disfunción diastólica» in MVP: the algorithm explicitly excludes severe primary MR
    assert.equal(
      line('mvp-primary-mr', 'diastolic-dysfunction'),
      'No aplica: IM primaria severa',
    );
    assert.equal(line('hfref-severe-mr', 'diastolic-dysfunction'), 'e′ reducida 4,0/5,0 cm/s · FEVI < 50 % → disfunción');
    assert.match(line('hfref-severe-mr', 'rwma'), /global/);
    assert.doesNotMatch(line('pulmonary-hypertension-rv', 'rv-dysfunction'), /S′/);
    // EDVi 73.5 against > 74: never «74»
    assert.match(line('inferior-rwma', 'lv-dilated'), /VTDVI 73,5 mL\/m² \(> 74\)/);
    // LVH by IMVI (ASE/EACVI 2015: > 115 men, > 95 women), while HOCM clarifies asymmetric septal hypertrophy
    assert.deepEqual(
      cases.filter(({ exp }) => exp.includes('lvh')).map(({ id }) => id).sort(),
      ['aortic-regurgitation-severe', 'aortic-stenosis-severe', 'hfpef-concentric-lvh', 'mvp-primary-mr'],
    );
    assert.deepEqual(
      cases.filter(({ exp }) => exp.includes('asymmetric-septal-hypertrophy')).map(({ id }) => id),
      ['hocm-sam'],
    );
    assert.equal(line('aortic-stenosis-severe', 'lvh'), 'IMVI 130 g/m² (> 115) → HVI');
    assert.equal(line('aortic-regurgitation-severe', 'lvh'), 'IMVI 129 g/m² (> 115) → HVI');
    assert.equal(line('hfpef-concentric-lvh', 'lvh'), 'IMVI 125 g/m² (> 95) → HVI');
    assert.match(line('hfpef-concentric-lvh', 'filling-pressure-elevated'), /3 de 3 positivos → elevada$/);
    assert.equal(line('mvp-primary-mr', 'lvh'), 'IMVI 102 g/m² (> 95) → HVI');
    assert.equal(line('hocm-sam', 'lvh'), 'IMVI 143 g/m² (> 115) · SIV/PP 1,9 → hipertrofia septal asimétrica');
    assert.equal(line('normal-excellent-window', 'lvh'), 'IMVI 73 g/m² (> 115) → normal');
    assert.equal(line('hfref-severe-mr', 'lvh'), 'IMVI 98 g/m² (> 115) → normal');
  });

  it('prints the decimals that keep a value on its side of the cut-off', () => {
    const t = cases.find((x) => x.id === 'normal-excellent-window')!.t;
    const lv = (patch: Partial<typeof t.lv>) => ({ ...t, lv: { ...t.lv, ...patch } });
    assert.match(findingBasis('ef-normal', lv({ efPct: 51.6 }))!, /^FEVI 51,6 %/);
    assert.match(findingBasis('ef-normal', lv({ efPct: 52 }))!, /^FEVI 52 %/);
    assert.match(findingBasis('ef-normal', lv({ efPct: 40.96 }))!, /^FEVI 40,96 %/);
    const tapse = { ...t, rightHeart: { ...t.rightHeart, tapseCm: 1.66 } };
    assert.match(findingBasis('rv-dysfunction', tapse)!, /^TAPSE 1,66 cm/);
    const mass = lvMassDevereuxG(t.lv.eddCm, t.lv.ivsdCm, t.lv.lvpwdCm);
    assert.equal(findingBasis('lvh', { ...t, sex: 'male', bsaM2: mass / 115.4 }), 'IMVI 115,4 g/m² (> 115) → HVI');
    assert.equal(findingBasis('lvh', { ...t, sex: 'male', bsaM2: mass / 115 }), 'IMVI 115 g/m² (> 115) → normal');
    assert.equal(findingBasis('lvh', { ...t, sex: 'female', bsaM2: mass / 95.4 }), 'IMVI 95,4 g/m² (> 95) → HVI');
    assert.equal(findingBasis('lvh', { ...t, sex: 'female', bsaM2: mass / 94.6 }), 'IMVI 94,6 g/m² (> 95) → normal');
  });

  it('is shown under a missed or wrongly ticked item, once per group, never under a blank «Sin …» item', () => {
    const { t, exp } = cases.find((x) => x.id === 'hocm-sam')!;
    const sel = ['ef-normal', 'lvh', 'filling-pressure-elevated', 'as-moderate'];
    const why = (id: string, s = sel) => correctionBasis(id, s, exp, t);
    assert.equal(why('ef-normal'), null); // correct
    assert.match(why('lvh')!, /→ hipertrofia septal asimétrica$/); // wrong: HOCM is asymmetric septal hypertrophy
    assert.equal(why('filling-pressure-elevated'), null); // confirmed by supplementary evidence
    assert.match(why('filling-pressure-elevated', [])!, /IVAI 37: 1 de 3 positivos → elevada$/);
    assert.match(why('as-none')!, /Vmax ≥ 2,6/); // missed, its group ticked
    assert.equal(why('as-moderate'), null); // wrong, its group's missed item carries the reason
    assert.equal(why('mr-mild'), why('mr-mild', [])); // missed, not a «Sin …» item
    assert.ok(why('mr-mild'));
    assert.equal(why('as-none', ['ef-normal']), null); // a blank «Sin …» group stays silent
    assert.equal(why('rwma'), null); // neither ticked nor expected
  });

  it('explains high-flow non-stenotic aortic Vmax > 2.5 m/s without contradicting itself', () => {
    const base = cases.find((x) => x.id === 'aortic-regurgitation-severe')!.t;
    const highFlow = {
      ...base,
      aorticValve: {
        ...base.aorticValve,
        vmaxMps: 2.65,
        meanGradientMmHg: 14,
        continuityAvaCm2: 2.5,
        velocityRatio: 0.72,
      },
    };
    const exp = expectedFindings(highFlow);
    assert.ok(exp.includes('as-none'));
    assert.ok(!exp.includes('as-mild'));
    const basis = findingBasis('as-none', highFlow)!;
    assert.match(basis, /alto flujo sin estenosis: AVA > 2,0 cm²/);
    assert.doesNotMatch(basis, /\(estenosis: Vmax ≥ 2,6\)/);
  });
});

describe('free-breathing stability of clinical grading', () => {
  const stableFindingIds = FINDINGS.map((f) => f.id).filter(
    (id) =>
      id.startsWith('ef-') ||
      id === 'lv-dilated' ||
      id === 'lvh' ||
      id === 'diastolic-dysfunction' ||
      id.startsWith('filling-pressure-') ||
      id.startsWith('mr-') ||
      id.startsWith('ar-'),
  );

  it('keeps expectedFindings, diastolic grading, LV metrics, and LV/diastolic/regurgitation basis identical across breathing modes', () => {
    const allCases = [...listCases().map(({ id }) => loadCaseById(id)), makeAfTestCase()];
    for (const c of allCases) {
      const fixed = computeGroundTruth(c, undefined, { breathing: false });
      const free = computeGroundTruth(c, undefined, { breathing: true });
      assert.deepEqual(expectedFindings(free), expectedFindings(fixed), `${c.id}: expectedFindings`);
      assert.deepEqual(
        modelDiastolicAssessment(free),
        modelDiastolicAssessment(fixed),
        `${c.id}: modelDiastolicAssessment`,
      );
      assert.ok(
        Math.abs(free.lv.strokeVolumeMl - (free.lv.edvMl - free.lv.esvMl)) < 1e-9,
        `${c.id}: lv.strokeVolumeMl === lv.edvMl - lv.esvMl`,
      );
      assert.equal(free.lv.edvMl, fixed.lv.edvMl, `${c.id}: lv.edvMl`);
      assert.equal(free.lv.esvMl, fixed.lv.esvMl, `${c.id}: lv.esvMl`);
      assert.equal(free.lv.efPct, fixed.lv.efPct, `${c.id}: lv.efPct`);
      assert.equal(free.lv.strokeVolumeMl, fixed.lv.strokeVolumeMl, `${c.id}: lv.strokeVolumeMl`);
      assert.equal(free.lv.eddCm, fixed.lv.eddCm, `${c.id}: lv.eddCm`);
      assert.equal(free.lv.esdCm, fixed.lv.esdCm, `${c.id}: lv.esdCm`);
      assert.equal(free.mitral.eOverA, fixed.mitral.eOverA, `${c.id}: mitral.eOverA`);
      for (const id of stableFindingIds) {
        assert.equal(findingBasis(id, free), findingBasis(id, fixed), `${c.id} ${id}`);
      }
    }
  });

  it('keeps archived truth objects without ePeakEndExpiratoryMps compatible', () => {
    for (const id of ['pericardial-effusion-tamponade', 'mitral-stenosis-severe', 'hfref-severe-mr']) {
      const fixed = computeGroundTruth(loadCaseById(id));
      const archived = { ...fixed, mitral: { ...fixed.mitral, ePeakEndExpiratoryMps: undefined } };
      assert.deepEqual(modelDiastolicAssessment(archived), modelDiastolicAssessment(fixed), id);
      assert.equal(findingBasis('diastolic-dysfunction', archived), findingBasis('diastolic-dysfunction', fixed), id);
      assert.equal(
        findingBasis('filling-pressure-elevated', archived),
        findingBasis('filling-pressure-elevated', fixed),
        id,
      );
      assert.deepEqual(pathologyImpressions(archived), pathologyImpressions(fixed), id);
    }
  });
});
