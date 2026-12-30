import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec, MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { expectedFindings, FINDINGS, getFinding } from './impression';
import {
  buildEducationalReport,
  deriveCalculations,
  lvotVtiForFlow,
  measuredAorticMeanGradient,
  measuredRightAtrialPressure,
  type DerivedRow,
} from './report';
import {
  conclusionLine,
  esDecimal,
  formatFlaggedDerivedValue,
  formatFlaggedReportValue,
  formatReportValue,
  reportFlag,
  reportHeadline,
  reportSections,
  sectionsText,
} from './reportSections';
import { truthFor } from './scoring/scoring';
import { LVOT_PW_BEFORE_SAM } from './technique';

let n = 0;
function meas(measurementId: string | null, value: number, extra: Partial<Measurement> = {}): Measurement {
  const spec = measurementId ? getMeasurementSpec(measurementId) : undefined;
  n++;
  return {
    id: `m${n}`,
    measurementId,
    kind: spec?.kind ?? 'linear',
    label: spec?.label ?? 'Distancia',
    value,
    units: spec?.units ?? 'cm',
    modality: '2d',
    sourceViewId: 'a4c',
    viewScore: 90,
    frameId: n,
    phase: 0.1,
    timeS: n,
    geometry: [],
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
    technique: { score: 1, findings: [] },
    ...extra,
  };
}

const derivedRow = (id: string, label: string, value: string, num?: number): DerivedRow => ({
  id,
  label,
  value,
  formula: 'f',
  inputs: 'x 1.25 cm',
  ...(num === undefined ? {} : { num }),
});

const male = { sex: 'male' as const, ageYears: 50 };

/** A typical protocol study of the normal case (as `.claude/probe-report-text`): E, A and the LVOT VTI on 3 beats. */
function probeStudy() {
  const t = computeGroundTruth(loadCaseById('normal-excellent-window'));
  const plan: [string, string, string, number][] = [
    ['lv-edd', '2d', 'plax', 1], ['lv-esd', '2d', 'plax', 1], ['ivsd', '2d', 'plax', 1], ['lvpwd', '2d', 'plax', 1],
    ['lvot-diameter', '2d', 'plax', 1], ['aortic-root', '2d', 'plax', 1], ['la-ap', '2d', 'plax', 1],
    ['lv-edv-simpson', '2d', 'a4c', 1], ['lv-esv-simpson', '2d', 'a4c', 1], ['la-volume', '2d', 'a4c', 1],
    ['mitral-e', 'pw', 'a4c', 3], ['mitral-a', 'pw', 'a4c', 3], ['mitral-dt', 'pw', 'a4c', 1],
    ['e-prime-septal', 'tdi', 'a4c', 1], ['e-prime-lateral', 'tdi', 'a4c', 1],
    ['lvot-vti', 'pw', 'a5c', 3], ['av-vmax', 'cw', 'a5c', 1],
    ['tapse', 'm-mode', 'a4c', 1], ['rv-s-prime', 'tdi', 'a4c', 1], ['rv-basal', '2d', 'rv-focused', 1],
    ['tr-vmax', 'cw', 'a4c', 1], ['ivc-diameter', '2d', 'subcostal-ivc', 1],
    ['ivc-diameter-inspiration', '2d', 'subcostal-ivc', 1],
  ];
  const ms: Measurement[] = [];
  let k = 0;
  for (const [id, modality, view, beats] of plan) {
    const tv = truthFor(id, t)?.value;
    if (!tv) continue;
    for (let b = 0; b < beats; b++) {
      const v = tv * (1 + 0.04 * Math.sin(++k * 1.7));
      ms.push(meas(id, v, { modality, sourceViewId: view, beatIndex: beats > 1 ? b + 1 : undefined }));
    }
  }
  return { t, ms, report: buildEducationalReport(ms, t, false) };
}

describe('report numbers in clinical Spanish (spec 55)', () => {
  it('prints each family with its precision and a decimal comma', () => {
    assert.equal(formatReportValue(4.754, 'cm', 'lv-edd').text, '4,8 cm');
    assert.equal(formatReportValue(10.68, 'cm/s', 'e-prime-septal').text, '11 cm/s');
    assert.equal(formatReportValue(0.81, 'm/s', 'mitral-e').text, '0,81 m/s');
    assert.equal(formatReportValue(176.4, 'ms', 'mitral-dt').text, '176 ms');
    assert.equal(formatReportValue(54.6, 'mL', 'la-volume').text, '55 mL');
    assert.equal(formatReportValue(21.37, 'cm', 'lvot-vti').text, '21,4 cm');
    // squared into the LVOT area, and sub-centimetre jet widths: two decimals
    assert.equal(formatReportValue(2.174, 'cm', 'lvot-diameter').text, '2,17 cm');
    assert.equal(formatReportValue(0.654, 'cm', 'mr-vena-contracta').text, '0,65 cm');
    assert.equal(formatReportValue(0.774, 'cm', 'ar-vena-contracta').text, '0,77 cm');
    assert.equal(esDecimal('3.69 cm² · E 0.81 m/s'), '3,69 cm² · E 0,81 m/s');
    assert.equal(esDecimal('63 %'), '63 %');
  });

  it('flags the value the reader sees, and only when it is abnormal', () => {
    const ivc = (v: number) => {
      const line = reportSections([meas('ivc-diameter', v)], [], male, false)[0]!.lines[0]!;
      return [line.value, line.range, line.flag];
    };
    // 2.14 cm is above 2,1: rounded to 2,1 it would hide its own «alto», so it keeps one more decimal
    assert.deepEqual(ivc(2.14), ['2,14 cm', '≤ 2,1', 'alto']);
    assert.deepEqual(ivc(2.16), ['2,2 cm', '≤ 2,1', 'alto']);
    assert.deepEqual(ivc(2.1), ['2,1 cm', '≤ 2,1', null]);
    // the bare formatter rounds blindly: TAPSE 1.66 cm prints as 1,7, which is also low
    assert.equal(reportFlag('tapse', 'male', formatReportValue(1.66, 'cm', 'tapse').shown), 'bajo');
    assert.equal(reportFlag('tapse', 'male', formatReportValue(1.64, 'cm', 'tapse').shown), 'bajo');
    assert.equal(reportFlag('lv-edd', 'male', 5.0), null);
  });

  it('reports MAPSE in the left-ventricle section, low under 1,0 cm', () => {
    const line = (v: number) => {
      const lv = reportSections([meas('mapse', v, { modality: 'm-mode' })], [], male, false).find((x) => x.id === 'lv');
      const l = lv?.lines.find((x) => x.id === 'mapse');
      return l && [l.label, l.value, l.range, l.flag];
    };
    assert.deepEqual(line(0.6), ['MAPSE (lateral)', '0,6 cm', '≥ 1', 'bajo']);
    assert.deepEqual(line(1.0), ['MAPSE (lateral)', '1,0 cm', '≥ 1', null]);
  });

  it('adds a decimal when rounding would hide the value\'s own flag, so the number and the pill agree', () => {
    const f = (id: string, v: number, age?: number) => {
      const spec = getMeasurementSpec(id)!;
      const r = formatFlaggedReportValue(v, spec.units, id, spec.kind, 'male', age);
      return [r.text, r.flag];
    };
    // ASE 2025 limits for 74 years: septal e′ ≥ 6, lateral ≥ 7 cm/s
    assert.deepEqual(f('e-prime-septal', 5.5, 74), ['5,5 cm/s', 'bajo']);
    assert.deepEqual(f('e-prime-lateral', 6.93, 74), ['6,9 cm/s', 'bajo']);
    // one more decimal still reads 6,0: two
    assert.deepEqual(f('e-prime-septal', 5.96, 74), ['5,96 cm/s', 'bajo']);
    assert.deepEqual(f('tapse', 1.66), ['1,66 cm', 'bajo']);
    // two more decimals that still do not part it from the limit add nothing: the base precision
    assert.deepEqual(f('e-prime-septal', 5.996, 74), ['6 cm/s', null]);
    assert.deepEqual(f('tapse', 1.6999), ['1,7 cm', 'bajo']);
    // a value that does not straddle its limit keeps the precision of spec 55
    assert.deepEqual(f('e-prime-septal', 10.68, 74), ['11 cm/s', null]);
    assert.deepEqual(f('e-prime-septal', 4.4, 74), ['4 cm/s', 'bajo']);
    // in the sections: the pill is on the row
    const line = reportSections([meas('e-prime-septal', 5.5)], [], { sex: 'male', ageYears: 74 }, false)[0]!
      .lines[0]!;
    assert.deepEqual([line.value, line.flag], ['5,5 cm/s', 'bajo']);
  });
});

describe('report sections', () => {
  it('orders the probe study as a TTE report, one row per parameter', () => {
    const { t, ms, report } = probeStudy();
    const sections = reportSections(ms, report.derived, t, false);
    assert.deepEqual(
      sections.map((s) => s.title),
      [
        'Ventrículo izquierdo',
        'Aurícula izquierda',
        'Aorta y válvula aórtica',
        'Válvula mitral y diástole',
        'Corazón derecho',
        'Presiones',
      ],
    );
    const lines = sections.flatMap((s) => s.lines);
    const ids = lines.map((l) => l.id);
    assert.equal(new Set(ids).size, ids.length, 'each parameter once');
    assert.ok(!ids.some((id) => id.startsWith('avg-')), 'the beat averages are the rows themselves');
    const inSection = (id: string) => sections.find((s) => s.lines.some((l) => l.id === id))?.title;
    assert.equal(inSection('ef-simpson'), 'Ventrículo izquierdo');
    assert.equal(inSection('lv-edd'), 'Ventrículo izquierdo');
    assert.equal(inSection('la-volume'), 'Aurícula izquierda');
    assert.equal(inSection('e-eprime'), 'Válvula mitral y diástole');
    assert.equal(inSection('tapse'), 'Corazón derecho');
    assert.equal(inSection('rvsp'), 'Presiones');
    assert.equal(inSection('rap-ivc'), 'Presiones');
    // 29 measurements and 17 tiles used to make 46 items; now one row per measured parameter and calculation
    const parameters = new Set(ms.map((m) => m.measurementId)).size;
    const calculations = report.derived.filter((d) => !d.id.startsWith('avg-')).length;
    assert.equal(lines.length, parameters + calculations);
    assert.ok(lines.length < ms.length + report.derived.length);
    assert.ok(lines.every((l) => !/\d\.\d/.test(l.value)), 'decimal comma');
  });

  it('collapses the beats of a parameter into their mean, «(3 lat.)», and opens the latest beat', () => {
    const evidence = { png: '', sector: {} } as unknown as Measurement['evidence'];
    const beats = [0.7, 0.8, 0.9].map((v, i) =>
      meas('mitral-e', v, { modality: 'pw', beatIndex: i + 1, evidence }),
    );
    const [section] = reportSections(beats, [], male, false);
    assert.equal(section!.title, 'Válvula mitral y diástole');
    assert.equal(section!.lines.length, 1);
    const line = section!.lines[0]!;
    assert.match(line.label, /\(3 lat\.\)$/);
    assert.equal(line.value, '0,80 m/s');
    assert.equal(line.traceId, beats[2]!.id);
  });

  it('reports the aortic mean gradient beside the peak gradient', () => {
    const traces = [40, 46].map((mg, i) =>
      meas('av-vti', 100, { modality: 'cw', beatIndex: i + 1, derived: { meanGradientMmHg: mg } }),
    );
    const { derived } = buildEducationalReport(traces, null, false);
    const [section] = reportSections(traces, derived, male, false);
    assert.equal(section!.title, 'Aorta y válvula aórtica');
    assert.equal(section!.lines.find((l) => l.id === 'av-mean-gradient')?.value, '43 mmHg');
  });

  it('puts a free caliper under «Otras mediciones»', () => {
    const free = meas(null, 3.456, { label: 'Distancia' });
    const sections = reportSections([meas('lv-edd', 5), free], [], male, false);
    assert.deepEqual(sections.map((s) => s.title), ['Ventrículo izquierdo', 'Otras mediciones']);
    assert.deepEqual(sections[1]!.lines.map((l) => [l.label, l.value]), [['Distancia', '3,5 cm']]);
  });

  it('lets the biplane value stand for the single-plane one, with its normal range', () => {
    const ms = [meas('lv-edv-simpson', 120), meas('lv-edv-simpson', 110, { sourceViewId: 'a2c' })];
    const derived = [
      derivedRow('lv-edv-biplane', 'VTD biplano', '160 mL'),
      derivedRow('ef-biplane', 'FEVI (Simpson biplano)', '63 %'),
      derivedRow('ef-simpson', 'FEVI (Simpson monoplano A2C)', '60 %'),
    ];
    const lines = reportSections(ms, derived, male, false)[0]!.lines;
    assert.deepEqual(lines.map((l) => l.id), ['lv-edv-biplane', 'ef-biplane']);
    assert.equal(lines[0]!.range, '62–150');
    assert.equal(lines[0]!.flag, 'alto');
  });

  it('names no view before the exam is finished (decision 154)', () => {
    const { t, ms } = probeStudy();
    const exam = buildEducationalReport(ms, t, true);
    const text = reportSections(ms, exam.derived, t, true).flatMap((s) =>
      s.lines.flatMap((l) => {
        assert.equal(l.view, null);
        assert.equal(l.technique, null);
        return [l.label, l.value, l.tip ?? '', l.note ?? ''];
      }),
    );
    for (const s of text) assert.doesNotMatch(s, /\b(A[2-5]C|PLAX|PSAX|subcostal)\b/i, s);
  });

  it('copies the same sections it shows', () => {
    const sections = reportSections([meas('ivc-diameter', 2.3), meas('lv-edd', 5)], [], male, false);
    assert.deepEqual(sectionsText(sections), [
      'Ventrículo izquierdo',
      '- Diámetro telediastólico del VI (DTDVI): 5,0 cm',
      '',
      'Corazón derecho',
      `- ${getMeasurementSpec('ivc-diameter')!.label}: 2,3 cm (alto)`,
      '',
    ]);
  });

  it('keeps Auto VTI and peak values in the blind report and clipboard without identifying their targets', () => {
    const truth = computeGroundTruth(loadCaseById('normal-excellent-window'));
    const traces = ['lvot-vti', 'av-vti', 'mr-vti', 'mitral-vti', 'av-vmax', 'mr-vmax'].map(id =>
      meas(id, id.endsWith('vti') ? 80 : 4, {
        modality: id === 'lvot-vti' ? 'pw' : 'cw', userEdited: true, rrS: 0.8, mitralCwRhythm: 'sinus',
        derived: { meanGradientMmHg: 42 }, sourceViewId: 'a5c',
      }));
    const blind = buildEducationalReport(traces, truth, true);
    const labels = ['VTI', 'VTI', 'VTI', 'VTI', 'Vmáx', 'Vmáx'];
    assert.deepEqual(blind.rows.map(m => m.label), labels);
    assert.ok(blind.rows.every(m => !m.range && !m.rangeFlag && !m.technique && !m.view && !m.viewScore));
    assert.deepEqual(blind.derived, []);
    const sections = reportSections(traces, blind.derived, truth, true);
    assert.deepEqual(sections.map(s => s.id), ['other']);
    assert.deepEqual(sections[0]!.lines.map(m => m.label), labels);
    assert.ok(sections[0]!.lines.every(m => !m.range && !m.flag && !m.view && !m.technique && !m.note && !m.tip));
    const text = sectionsText(sections).join('\n');
    assert.match(text, /Vmáx: 4,00 m\/s/);
    assert.doesNotMatch(text, /a[óo]rt|mitral|TSVI|A5C|gradiente/i);
    const revealed = buildEducationalReport(traces, truth, false);
    assert.ok(revealed.derived.some(m => m.id === 'av-mean-gradient' && m.num === 42));
    assert.equal(revealed.rows[0]!.view, 'a5c');
    assert.equal(traces[0]!.measurementId, 'lvot-vti');
  });
});

/** Every protocol measurement at its model value, each with the case's RR, as a perfect learner would take them. */
function perfectStudy(caseId: string) {
  const t = computeGroundTruth(loadCaseById(caseId));
  const ms = MEASUREMENT_SPECS.flatMap((s) => {
    const tv = s.id === 'lvot-peak-velocity' ? undefined : truthFor(s.id, t)?.value;
    return tv ? [meas(s.id, tv, { modality: s.modalities[0]!, sourceViewId: s.views[0] ?? 'a4c', rrS: 60 / t.heartRateBpm })] : [];
  });
  const report = buildEducationalReport(ms, t, false);
  return { t, ms, report, lines: reportSections(ms, report.derived, t, false).flatMap((s) => s.lines) };
}

describe('derived values against their cut-offs', () => {
  it('flags the HFrEF study\'s FEVI, IVAI, E/e′, PSVD, S′ and acceleration time, and nothing in the normal one', () => {
    const flags = (caseId: string) =>
      Object.fromEntries(perfectStudy(caseId).lines.filter((l) => l.flag).map((l) => [l.id, [l.value, l.range, l.flag]]));
    const hfref = flags('hfref-severe-mr');
    assert.deepEqual(hfref['ef-simpson'], ['29 %', '≥ 52', 'bajo']);
    assert.deepEqual(hfref['la-volume-index'], ['49 mL/m²', '≤ 34', 'alto']);
    assert.deepEqual(hfref['e-eprime'], ['21,1', '< 14', 'alto']);
    assert.deepEqual(hfref['rvsp'], ['48 mmHg', '≤ 34', 'alto']);
    assert.deepEqual(hfref['rv-s-prime'], ['9 cm/s', '> 9,5', 'bajo']);
    assert.deepEqual(hfref['rvot-acceleration-time'], ['100 ms', '> 105', 'bajo']);
    assert.ok(!('lv-mass-index' in hfref));
    const normal = perfectStudy('normal-excellent-window').lines;
    assert.deepEqual(normal.filter((l) => l.source === 'derived' && l.flag).map((l) => l.id), []);
    assert.equal(normal.find((l) => l.id === 'ef-simpson')?.range, '≥ 52');
  });

  it('flags the stenosis and obstruction values only in AS, MS and HOCM, and the gradients from their thresholds', () => {
    // the rows a perfect study produces; it has no mean gradient or dynamic LVOT gradient row (they need a traced
    // envelope), so those are checked at their thresholds below
    const VALVE = ['av-vmax', 'ava-continuity', 'velocity-ratio', 'mva-pht', 'lvot-peak-velocity'];
    const flagged = Object.fromEntries(CASE_INPUTS.map(({ id }) => {
      const study = perfectStudy(id);
      // the perfect study leaves the LVOT CW peak out (it would stand for the LVOT VTI): read it on its own
      const lvot = reportSections([meas('lvot-peak-velocity', study.t.lvot.vmaxMps, { modality: 'cw' })], [], study.t, false);
      const lines = [...study.lines, ...lvot.flatMap((s) => s.lines)];
      return [id, Object.fromEntries(lines.filter((l) => VALVE.includes(l.id) && l.flag).map((l) => [l.id, [l.value, l.range, l.flag]]))];
    }));
    assert.deepEqual(flagged['aortic-stenosis-severe'], {
      'av-vmax': ['4,48 m/s', '≤ 2,5', 'alto'],
      'ava-continuity': ['0,78 cm²', '> 1,5', 'bajo'],
      'velocity-ratio': ['0,23', '> 0,5', 'bajo'],
    });
    assert.deepEqual(flagged['mitral-stenosis-severe'], { 'mva-pht': ['1,10 cm²', '> 1,5', 'bajo'] });
    assert.deepEqual(flagged['hocm-sam'], { 'lvot-peak-velocity': ['4,00 m/s', '< 2,74', 'alto'] });
    for (const id of Object.keys(flagged).filter((c) => !['aortic-stenosis-severe', 'mitral-stenosis-severe', 'hocm-sam'].includes(c)))
      assert.deepEqual(flagged[id], {}, id);
    // the gradients flag from the guideline's exact threshold with exclusive bounds (< 20, < 30, < 5, > 1,5, > 0,5)
    const row = (id: string, value: string, num?: number) =>
      reportSections([], [derivedRow(id, id, value, num)], male, false)[0]!.lines[0]!;
    assert.deepEqual([row('av-mean-gradient', '20 mmHg', 20).range, row('av-mean-gradient', '20 mmHg', 20).flag], ['< 20', 'alto']);
    assert.equal(row('av-mean-gradient', '19 mmHg', 19).flag, null);
    assert.deepEqual([row('lvot-dynamic-gradient', '30 mmHg', 30).range, row('lvot-dynamic-gradient', '30 mmHg', 30).flag], ['< 30', 'alto']);
    assert.equal(row('lvot-dynamic-gradient', '29 mmHg', 29).flag, null);
    assert.deepEqual([row('mitral-mean-gradient', '5.0 mmHg', 5).range, row('mitral-mean-gradient', '5.0 mmHg', 5).flag], ['< 5', 'alto']);
    assert.equal(row('mitral-mean-gradient', '10.0 mmHg', 10).flag, 'alto');
    assert.equal(row('mitral-mean-gradient', '4.9 mmHg', 4.9).flag, null);
    assert.equal(row('ava-continuity', '1.50 cm²', 1.5).flag, 'bajo');
    assert.equal(row('velocity-ratio', '0.50', 0.5).flag, 'bajo');
    assert.equal(row('mva-pht', '1.50 cm²', 1.5).flag, 'bajo');
    // the LVOT velocity (< 2,74) and its exact 4v² gradient (< 30) pill together: 2,73 m/s is 29,8 mmHg (normal), 2,74 m/s is 30,03 mmHg (alto)
    const velocity = (v: number) =>
      reportSections([meas('lvot-peak-velocity', v, { modality: 'cw' })], [], male, false)[0]!.lines[0]!.flag;
    for (const v of [2.72, 2.73, 2.74]) {
      const exactGrad = 4 * v * v;
      const gRow = row('lvot-dynamic-gradient', `${exactGrad.toFixed(0)} mmHg`, exactGrad);
      assert.equal(velocity(v), gRow.flag, `${v} m/s`);
    }
    assert.equal(velocity(2.73), null);
    assert.equal(velocity(2.74), 'alto');
    const g272 = row('lvot-dynamic-gradient', '30 mmHg', 4 * 2.72 * 2.72);
    assert.deepEqual([g272.value, g272.flag], ['29,6 mmHg', null]);
  });

  it('flags an RA area above 19 cm² (ASE 2025)', () => {
    const ra = (v: number) => reportSections([meas('ra-area', v)], [], male, false)[0]!.lines[0]!;
    assert.deepEqual([ra(22.7).range, ra(22.7).flag], ['< 19', 'alto']);
    assert.equal(ra(18.9).flag, null);
  });

  it('reads the RV/LV basal ratio from one A4C study only, and flags it above 1.0 only in pulmonary hypertension', () => {
    // RV and LV basal calipers on the rendered A4C at ED, technique ok (clinical-impl/ratio.mts, low and high tier)
    const RENDERED: Record<string, [number, number]> = {
      'normal-excellent-window': [3.58, 4.82],
      'hfref-severe-mr': [3.95, 6.8],
      'inferior-rwma': [3.55, 5.3],
      'aortic-stenosis-severe': [3.48, 4.95],
      'hocm-sam': [3.33, 4.67],
      'mvp-primary-mr': [3.38, 6.0],
      'pulmonary-hypertension-rv': [4.95, 4.0],
      'pericardial-effusion-tamponade': [3.48, 4.35],
      'aortic-regurgitation-severe': [3.43, 6.42],
      'mitral-stenosis-severe': [3.78, 4.35],
      'hfpef-concentric-lvh': [3.40, 4.48],
    };
    const ratioLine = (ms: Measurement[]) =>
      reportSections(ms, deriveCalculations(ms), male, false).flatMap((s) => s.lines).find((l) => l.id === 'rv-lv-basal-ratio');
    const flagged = CASE_INPUTS.flatMap(({ id }) => {
      const [rv, lv] = RENDERED[id]!;
      const line = ratioLine([meas('rv-basal', rv), meas('lv-basal-a4c', lv)]);
      assert.ok(line, id);
      return line.flag ? [[id, line.value, line.range, line.flag]] : [];
    });
    assert.deepEqual(flagged, [['pulmonary-hypertension-rv', '1,24', '≤ 1,0', 'alto']]);
    // an LV caliper on the end-systolic frame (phase invalid) read normal 3.58/3.30, MS 3.78/3.15 and HOCM 3.33/3.15,
    // all above 1.0: an invalid caliper forms no ratio, on either side
    const invalid = { technique: { score: 0.4, findings: [{ code: 'phase', level: 'invalid' as const, message: 'fase' }] } };
    for (const [rv, lv] of [[3.58, 3.3], [3.78, 3.15], [3.33, 3.15]] as const) {
      assert.equal(ratioLine([meas('rv-basal', rv), meas('lv-basal-a4c', lv, invalid)]), undefined, `${rv}/${lv}`);
      assert.equal(ratioLine([meas('rv-basal', rv, invalid), meas('lv-basal-a4c', lv)]), undefined, `${rv}/${lv}`);
    }
    // a valid end-diastolic caliper beside an invalid one: the ratio reads the valid one
    assert.equal(ratioLine([meas('rv-basal', 3.58), meas('lv-basal-a4c', 4.82), meas('lv-basal-a4c', 3.3, invalid)])?.value, '0,74');
    const ph = ratioLine([meas('rv-basal', 4.95), meas('lv-basal-a4c', 4.0)])!;
    assert.equal(ph.inputs, 'VD 4,95 cm, VI 4,00 cm');
    // the RV-focused view cuts the LV short (MS 3.80 / 3.72 = 1.02 there); a PLAX DTDVI is not an A4C basal diameter
    assert.equal(ratioLine([meas('rv-basal', 3.8, { sourceViewId: 'rv-focused' }), meas('lv-basal-a4c', 4.35)]), undefined);
    assert.equal(ratioLine([meas('rv-basal', 3.8), meas('lv-edd', 4.4, { sourceViewId: 'plax' })]), undefined);
    // a newer A4C caliper of another study is not paired with the old one
    const study = (sessionEpoch: number) => ({ acquisition: { caseId: 'pulmonary-hypertension-rv', sessionEpoch } as Measurement['acquisition'] });
    assert.equal(ratioLine([meas('rv-basal', 4.95, study(1)), meas('lv-basal-a4c', 4.0, study(2))]), undefined);
    assert.equal(ratioLine([meas('rv-basal', 4.95, study(2)), meas('lv-basal-a4c', 4.0, study(2))])?.flag, 'alto');
    // the LV caliper itself: A4C only, unscored, under «Corazón derecho» after the RV basal diameter
    const spec = getMeasurementSpec('lv-basal-a4c')!;
    assert.deepEqual([spec.views, truthFor('lv-basal-a4c', computeGroundTruth(loadCaseById('pulmonary-hypertension-rv')))], [['a4c'], null]);
    const right = reportSections([meas('lv-basal-a4c', 4.0), meas('rv-basal', 4.95)], [], male, false)[0]!;
    assert.deepEqual([right.title, right.lines.map((l) => l.id)], ['Corazón derecho', ['rv-basal', 'lv-basal-a4c']]);
  });

  it('reads a septal or lateral E/e′ against its own site\'s limit, and FEVI the limit of the patient\'s sex', () => {
    const site = (label: string, value: string) => {
      const line = reportSections([], [derivedRow('e-eprime', label, value)], male, false)[0]!.lines[0]!;
      return [line.range, line.flag];
    };
    assert.deepEqual(site('E/e′ septal', '21.0'), ['≤ 15', 'alto']);
    assert.deepEqual(site('E/e′ septal', '14.5'), ['≤ 15', null]);
    assert.deepEqual(site('E/e′ lateral', '12.0'), ['≤ 13', null]);
    assert.deepEqual(site('E/e′ lateral', '13.5'), ['≤ 13', 'alto']);
    const ef = (sex: 'male' | 'female') =>
      reportSections([], [derivedRow('ef-biplane', 'FEVI (Simpson biplano)', '53 %')], { sex, ageYears: 50 }, false)[0]!
        .lines[0]!.flag;
    assert.equal(ef('female'), 'bajo');
    assert.equal(ef('male'), null);
  });
});

describe('stroke volume index and cardiac output from the LVOT flow', () => {
  // the severe AS case: LVOT 2.1 cm, VTI 22.5 cm at RR 0.882 s, BSA 1.92 m²
  const flow = (rrS: number | undefined, ...extra: Measurement[]) => [
    meas('lvot-diameter', 2.1, { sourceViewId: 'plax' }),
    meas('lvot-vti', 22.5, { modality: 'pw', sourceViewId: 'a5c', rrS }),
    ...extra,
  ];
  const rows = (ms: Measurement[], bsa: number | null = 1.92) =>
    deriveCalculations(ms, bsa).filter((d) => d.id === 'sv-index' || d.id === 'cardiac-output');

  it('indexes the Doppler SV and multiplies it by the heart rate of the LVOT beats', () => {
    const [svi, co] = rows(flow(0.882));
    assert.equal(svi!.value, '41 mL/m²');
    assert.equal(co!.value, '5.3 L/min');
    assert.equal(co!.inputs, 'VS 78 mL × FC 68 lpm · IC 2.8 L/min/m²');
    assert.equal(co!.qualityNote, undefined);
    const { derived } = buildEducationalReport(flow(0.882), null, false);
    const aorta = reportSections(flow(0.882), derived, male, false).find((s) => s.id === 'aorta')!;
    assert.deepEqual(aorta.lines.map((l) => l.id), ['lvot-diameter', 'lvot-vti', 'lvot-area', 'sv-doppler', 'cardiac-output']);
    // without a body surface, the output alone and no index
    assert.deepEqual(rows(flow(0.882), null).map((d) => [d.id, d.inputs]), [['cardiac-output', 'VS 78 mL × FC 68 lpm']]);
  });

  it('withholds CO without a recorded RR and both indices across an obstruction, and notes the aortic regurgitant volume on SV, SVi and CO', () => {
    assert.deepEqual(rows(flow(undefined), null), []);
    assert.deepEqual(rows(flow(undefined)).map(d => [d.id, d.value]), [['sv-index', '41 mL/m²']]);
    assert.deepEqual(rows(flow(0.882, meas('lvot-peak-velocity', 4.5, { modality: 'cw' }))), []);
    const arAll = deriveCalculations(flow(0.882, meas('ar-pht', 185, { modality: 'cw' })), 1.92);
    for (const id of ['sv-doppler', 'sv-index', 'cardiac-output']) {
      assert.equal(arAll.find((d) => d.id === id)!.qualityNote, 'Incluye el volumen regurgitante aórtico.', id);
    }
    const noArAll = deriveCalculations(flow(0.882), 1.92);
    for (const id of ['sv-doppler', 'sv-index', 'cardiac-output']) {
      assert.equal(noArAll.find((d) => d.id === id)!.qualityNote, undefined, id);
    }
    // an invalid AR capture does not add the aortic regurgitation flow note
    const invalidAr = meas('ar-pht', 185, {
      modality: 'cw',
      technique: { score: 0.2, findings: [{ code: 'view', level: 'invalid', message: 'Vista incorrecta.' }] },
    });
    const invalidArAll = deriveCalculations(flow(0.882, invalidAr), 1.92);
    for (const id of ['sv-doppler', 'sv-index', 'cardiac-output']) {
      assert.equal(invalidArAll.find((d) => d.id === id)!.qualityNote, undefined, id);
    }
  });
});

describe('colour M-mode Vp and E/Vp', () => {
  it('reads E/Vp when both are measured, and flags a Vp below 50 cm/s', () => {
    const e = meas('mitral-e', 0.95, { modality: 'pw' });
    const vp = (v: number) => meas('cmm-vp', v, { modality: 'cmm' });
    const evp = (ms: Measurement[]) => deriveCalculations(ms).find((d) => d.id === 'e-vp');
    assert.equal(evp([e, vp(24)])?.value, '4.0');
    assert.equal(evp([e, vp(24)])?.num, 95 / 24);
    assert.equal(evp([e]), undefined);
    assert.equal(evp([vp(24)]), undefined);
    // not across a stenotic mitral valve, as E/e′
    assert.equal(evp([e, vp(24), meas('mitral-pht', 200, { modality: 'cw' })]), undefined);
    const vpLine = (v: number) => reportSections([vp(v)], [], male, false)[0]!.lines[0]!;
    assert.deepEqual([vpLine(40).range, vpLine(40).flag], ['≥ 50', 'bajo']);
    assert.equal(vpLine(60).flag, null);
    const { derived } = buildEducationalReport([e, vp(24)], null, false);
    assert.equal(reportSections([e, vp(24)], derived, male, false)[0]!.lines.find((l) => l.id === 'e-vp')?.flag, 'alto');
  });
});

describe('volumetric MR: Simpson SV − LVOT SV (ASE 2017)', () => {
  // the MVP case's auto values: Simpson 179/62 mL, LVOT 2.02 cm × 12.8 cm
  const study = (...extra: Measurement[]) => [
    meas('lv-edv-simpson', 179),
    meas('lv-esv-simpson', 62),
    meas('lvot-diameter', 2.02, { sourceViewId: 'plax' }),
    meas('lvot-vti', 12.8, { modality: 'pw', sourceViewId: 'a5c' }),
    ...extra,
  ];
  const mrVmax = () => meas('mr-vmax', 5, { modality: 'cw' });
  const volumetric = (ms: Measurement[]) =>
    buildEducationalReport(ms, null, false).derived.filter((d) => d.id === 'mr-rvol-volumetric' || d.id === 'mr-rf');

  it('reads the regurgitant volume and fraction where MR was assessed, under the mitral valve', () => {
    const ms = study(mrVmax());
    const [rvol, rf] = volumetric(ms);
    const forward = Math.PI * 1.01 ** 2 * 12.8;
    assert.ok(Math.abs(rvol!.num! - (117 - forward)) < 1e-9);
    assert.equal(rvol!.value, '76 mL');
    assert.ok(Math.abs(rf!.num! - (100 * (117 - forward)) / 117) < 1e-9);
    assert.equal(rf!.value, '65 %');
    const { derived } = buildEducationalReport(ms, null, false);
    const mitral = reportSections(ms, derived, male, false).find((s) => s.id === 'mitral')!;
    assert.ok(mitral.lines.some((l) => l.id === 'mr-rvol-volumetric'));
    assert.ok(mitral.lines.some((l) => l.id === 'mr-rf'));
    assert.equal(conclusionLine('mr-severe', derived, ms), 'Insuficiencia mitral severa (FR 65 %)');
  });

  it('reads none without an MR measurement, with AR, with a dynamic LVOT obstruction, or when LVOT SV ≥ Simpson SV', () => {
    // severe AS without MR read 6 mL, 8 %
    assert.deepEqual(volumetric(study()), []);
    assert.deepEqual(volumetric(study(mrVmax(), meas('ar-pht', 185, { modality: 'cw' }))), []);
    assert.deepEqual(volumetric(study(mrVmax(), meas('ar-vena-contracta', 0.6, { modality: 'color' }))), []);
    // a «VC IAo» graded invalid (no aortic neck seen, a stray chip on the MR jet) assesses no AR
    const strayVc = meas('ar-vena-contracta', 0.5, { modality: 'color', technique: { score: 0, findings: [
      { code: 'placement', level: 'invalid' as const, message: 'no aortic neck' }] } });
    assert.equal(volumetric(study(mrVmax(), strayVc)).length, 2);
    assert.deepEqual(volumetric(study(mrVmax(), meas('lvot-peak-velocity', 4.5, { modality: 'cw' }))), []);
    // an LVOT Vmax taken to exclude obstruction (0.7 m/s, 2 mmHg) is no obstruction: below 30 mmHg the rows stay
    assert.equal(volumetric(study(mrVmax(), meas('lvot-peak-velocity', 0.7, { modality: 'pw' }))).length, 2);
    assert.equal(volumetric(study(mrVmax(), meas('lvot-peak-velocity', 2.7, { modality: 'cw' }))).length, 2);
    assert.deepEqual(volumetric(study(mrVmax(), meas('lvot-peak-velocity', 2.8, { modality: 'cw' }))), []);
    // a manual PW before the SAM, without any CW: the HOCM read 31 % against a model 16 %
    const beforeSam = study(mrVmax()).map((m) =>
      m.measurementId === 'lvot-vti'
        ? { ...m, technique: { score: 1, findings: [{ code: 'placement', level: 'ok' as const, message: LVOT_PW_BEFORE_SAM }] } }
        : m,
    );
    assert.deepEqual(volumetric(beforeSam), []);
    const noRegurgitation = study(mrVmax()).map((m) => (m.measurementId === 'lvot-vti' ? { ...m, value: 40 } : m));
    assert.deepEqual(volumetric(noRegurgitation), []);
  });
});

describe('E/e′ in mitral stenosis (ASE 2025: not a filling-pressure index there)', () => {
  it('uses valid mitral planimetry consistently without substituting it for pressure half-time', () => {
    const filling = [meas('mitral-e', 1.6), meas('e-prime-septal', 7), meas('cmm-vp', 35)];
    const area = meas('mva-planimetry', 1.1, { sourceViewId: 'psax-mv' });
    const ms = [...filling, area];
    const calculated = deriveCalculations(ms);
    assert.ok(!calculated.some(d => ['e-eprime', 'e-vp', 'mva-pht'].includes(d.id)));
    assert.match(conclusionLine('ms-present', calculated, ms), /AVM por planimetría/);
    const invalid = { ...area, technique: { score: 0.3, findings: [
      { code: 'placement', level: 'invalid' as const, message: 'Fuera del orificio.' },
    ] } };
    assert.ok(deriveCalculations([...filling, invalid]).some(d => d.id === 'e-eprime'));
  });

  it('pairs manual RV areas only within a single beat and does not infer volumes', () => {
    const ed = meas('rv-eda', 20, { beatIndex: 3 }), es = meas('rv-esa', 12, { beatIndex: 3 });
    const rows = deriveCalculations([ed, es]);
    assert.equal(rows.find(d => d.id === 'rv-fac')?.num, 40);
    assert.ok(!rows.some(d => d.id === 'ef-rv' || d.id === 'sv-rv'));
    assert.ok(!deriveCalculations([ed, { ...es, beatIndex: 4 }]).some(d => d.id === 'rv-fac'));
  });

  it('drops E/e′ once the learner\'s own MVA by PHT is ≤ 1.5 cm², and the headline with it', () => {
    const filling = [
      meas('mitral-e', 2.0, { modality: 'pw' }),
      meas('e-prime-septal', 9, { modality: 'tdi' }),
      meas('e-prime-lateral', 12, { modality: 'tdi' }),
    ];
    const derived = (ms: Measurement[]) => buildEducationalReport(ms, null, false).derived;
    assert.ok(derived(filling).some((d) => d.id === 'e-eprime'));
    // MVA 220/100 = 2.2 cm²: no stenosis, the row stays
    assert.ok(derived([...filling, meas('mitral-pht', 100, { modality: 'cw' })]).some((d) => d.id === 'e-eprime'));
    // 220/200 = 1.10 cm², the severe MS case
    const stenotic = derived([...filling, meas('mitral-pht', 200, { modality: 'cw' })]);
    assert.ok(!stenotic.some((d) => d.id === 'e-eprime'));
    assert.ok(stenotic.some((d) => d.id === 'mva-pht'));
    assert.doesNotMatch(reportHeadline(stenotic), /E\/e′/);
  });
});

describe('report headline and conclusion', () => {
  it('sums the study up in one line with what is available', () => {
    const derived = [
      derivedRow('ef-simpson', 'FEVI (Simpson monoplano)', '63 %'),
      derivedRow('sv-simpson', 'Volumen sistólico (Simpson monoplano)', '79 mL'),
      derivedRow('e-eprime', 'E/e′ promedio', '6.4'),
      derivedRow('rvsp', 'PSVD estimada (PAD 3 mmHg)', '27 mmHg'),
    ];
    assert.equal(reportHeadline(derived), 'FEVI 63 % · VS 79 mL · E/e′ prom. 6,4 · PSVD 27 mmHg');
    assert.equal(reportHeadline(derived.slice(2, 3)), 'E/e′ prom. 6,4');
    assert.equal(reportHeadline([]), '');
  });

  it('reads the finding without its criterion and with the learner’s own value', () => {
    const simpson = [derivedRow('ef-simpson', 'FEVI (Simpson monoplano)', '63 %')];
    assert.equal(conclusionLine('ef-normal', simpson, []), 'FEVI conservada (63 %)');
    assert.equal(conclusionLine('ef-normal', [], []), 'FEVI conservada');
    // the biplane FEVI first
    const both = [...simpson, derivedRow('ef-biplane', 'FEVI (Simpson biplano)', '25 %')];
    assert.equal(conclusionLine('ef-severe', both, []), 'Disfunción sistólica severa del VI (FEVI 25 %)');
    assert.equal(
      conclusionLine('rv-dysfunction', [], [meas('tapse', 1.42)]),
      'Disfunción sistólica del VD (TAPSE 1,4 cm)',
    );
    // the value the table shows: TAPSE 1.66 reads 1,66 there (bajo), not the 1,7 a plain rounding gives
    const tapse = [meas('tapse', 1.66)];
    const male = { sex: 'male' as const, ageYears: 60 };
    assert.equal(reportSections(tapse, [], male, false)[0]!.lines[0]!.value, '1,66 cm');
    assert.equal(conclusionLine('rv-dysfunction', [], tapse, male), 'Disfunción sistólica del VD (TAPSE 1,66 cm)');
    assert.equal(
      conclusionLine('la-dilated', [derivedRow('la-volume-index', 'Índice', '41 mL/m² (dilatada)')], []),
      'Aurícula izquierda dilatada (41 mL/m²)',
    );
    assert.equal(
      conclusionLine('ph-probable', [derivedRow('rvsp', 'PSVD estimada (PAD 8 mmHg)', '51 mmHg')], []),
      'Hallazgos ecográficos sugestivos de hipertensión pulmonar (PSVD 51 mmHg)',
    );
    assert.equal(
      conclusionLine('as-severe', [], [meas('av-vmax', 4.31, { modality: 'cw' })]),
      'Estenosis aórtica severa (Vmáx 4,31 m/s)',
    );
    assert.equal(
      conclusionLine('as-severe', [derivedRow('ava-continuity', 'AVA', '0.72 cm²')], []),
      'Estenosis aórtica severa (AVA 0,72 cm²)',
    );
    assert.equal(conclusionLine('mr-severe', simpson, []), 'Insuficiencia mitral severa');
    assert.equal(
      conclusionLine('mr-moderate', [derivedRow('mr-eroa-pisa', 'ORE de la IM (PISA)', '0.32 cm²')], []),
      'Insuficiencia mitral moderada (ORE 0,32 cm²)',
    );
    assert.equal(
      conclusionLine('ar-severe', [], [meas('ar-pht', 185, { modality: 'cw' })]),
      'Insuficiencia aórtica severa (PHT 185 ms)',
    );
    // the colour vena contracta, when measured, before the load-dependent PHT
    assert.equal(
      conclusionLine('ar-severe', [], [
        meas('ar-pht', 185, { modality: 'cw' }),
        meas('ar-vena-contracta', 0.774, { modality: 'color', sourceViewId: 'plax' }),
      ]),
      'Insuficiencia aórtica severa (VC 0,77 cm)',
    );
    assert.equal(
      conclusionLine('ms-present', [derivedRow('mva-pht', 'Área valvular mitral (PHT)', '1.10 cm²')], []),
      'Estenosis mitral severa (AVM 1,10 cm²)',
    );
    // the HOCM and pulmonary-hypertension findings quote the gradient, the septum and the RV the learner measured
    const lvot = [derivedRow('lvot-dynamic-gradient', 'Gradiente pico dinámico del TSVI', '64 mmHg')];
    assert.equal(conclusionLine('lvot-obstruction', lvot, []), 'Obstrucción dinámica del TSVI (gradiente pico 64 mmHg)');
    assert.equal(conclusionLine('lvot-obstruction', [], []), 'Obstrucción dinámica del TSVI');
    assert.equal(
      conclusionLine('asymmetric-septal-hypertrophy', [], [meas('ivsd', 2.1, { sourceViewId: 'plax' })]),
      'Hipertrofia septal asimétrica (SIV 2,1 cm)',
    );
    assert.equal(
      conclusionLine('rv-dilated', [], [meas('rv-basal', 4.8, { sourceViewId: 'rv-focused' })]),
      'Ventrículo derecho dilatado (diámetro basal 4,8 cm)',
    );
    // the tamponade case's effusion, when the learner measured it; a line under «Otras mediciones», no range
    const effusion = [meas('pericardial-effusion', 2.3, { sourceViewId: 'plax' })];
    assert.equal(conclusionLine('effusion', [], effusion, male), 'Derrame pericárdico (2,3 cm)');
    assert.equal(conclusionLine('effusion', [], []), 'Derrame pericárdico');
    const other = reportSections(effusion, [], male, false);
    assert.deepEqual(other.map((s) => [s.id, s.lines[0]!.range, s.lines[0]!.flag]), [['other', null, null]]);
    // tamponade: the mitral E respiratory fall (> 25 %) and tricuspid E inspiratory rise (> 60 %, in right section)
    const variation = (v: string) => [derivedRow('mitral-e-variation', 'Variación respiratoria E mitral', v)];
    const tvVariation = (v: string, num?: number) => [
      derivedRow('tricuspid-e-variation', 'Variación respiratoria E tricuspídea', v, num),
    ];
    const evar = (v: string) => reportSections([], variation(v), male, false)[0]!.lines[0]!;
    assert.deepEqual([evar('35 %').range, evar('35 %').flag], ['≤ 25', 'alto']);
    assert.equal(evar('16 %').flag, null);
    const tvSec = reportSections([], tvVariation('68 %', 68), male, false)[0]!;
    assert.equal(tvSec.id, 'right');
    assert.deepEqual([tvSec.lines[0]!.range, tvSec.lines[0]!.flag], ['≤ 60', 'alto']);
    assert.equal(reportSections([], tvVariation('20 %', 20), male, false)[0]!.lines[0]!.flag, null);
    assert.equal(conclusionLine('tamponade', variation('35 %'), []), 'Signos de taponamiento (variación E mitral 35 %)');
    assert.equal(
      conclusionLine('tamponade', tvVariation('68 %', 68), []),
      'Signos de taponamiento (variación E tricuspídea 68 %)',
    );
    assert.equal(conclusionLine('tamponade', tvVariation('20 %', 20), []), 'Signos de taponamiento');
    assert.equal(conclusionLine('tamponade', [], []), 'Signos de taponamiento');
    // the checklist keeps its criterion as a teaching aid
    assert.match(getFinding('ef-normal')!.label, /≥ 52 %/);
  });

  it('quotes the deciding value of PH, LV dilation and diastole only when the learner’s own value is abnormal', () => {
    const male = { sex: 'male' as const, ageYears: 66 };
    const ph = 'Hallazgos ecográficos sugestivos de hipertensión pulmonar';
    // without the cava there is no PSVD: the peak TR velocity, flagged above 2,8
    const tr = (v: number) => meas('tr-vmax', v, { modality: 'cw' });
    assert.equal(conclusionLine('ph-probable', [], [tr(3.5)], male), `${ph} (IT 3,50 m/s)`);
    assert.equal(conclusionLine('ph-probable', [], [tr(2.5)], male), ph);
    const rvsp = [derivedRow('rvsp', 'PSVD estimada (PAD 8 mmHg)', '51 mmHg')];
    assert.equal(conclusionLine('ph-probable', rvsp, [tr(3.5)], male), `${ph} (PSVD 51 mmHg)`);
    // a normal PSVD is not quoted: the TR velocity when it is high, else nothing
    const rvspNormal = [derivedRow('rvsp', 'PSVD estimada (PAD 3 mmHg)', '30 mmHg')];
    assert.equal(conclusionLine('ph-probable', rvspNormal, [tr(3.5)], male), `${ph} (IT 3,50 m/s)`);
    assert.equal(conclusionLine('ph-probable', rvspNormal, [], male), ph);
    assert.equal(
      conclusionLine('lv-dilated', [], [meas('lv-edd', 6.2, { sourceViewId: 'plax' })], male),
      'Ventrículo izquierdo dilatado (DTDVI 6,2 cm)',
    );
    assert.equal(conclusionLine('lv-dilated', [], [meas('lv-edd', 5.0, { sourceViewId: 'plax' })], male), 'Ventrículo izquierdo dilatado');
    const ep = (site: 'septal' | 'lateral', v: number) => meas(`e-prime-${site}`, v, { modality: 'tdi' });
    assert.equal(conclusionLine('diastolic-dysfunction', [], [ep('septal', 4), ep('lateral', 5)], male), 'Disfunción diastólica (e′ septal 4 cm/s)');
    assert.equal(conclusionLine('diastolic-dysfunction', [], [ep('septal', 8), ep('lateral', 6)], male), 'Disfunción diastólica (e′ lateral 6 cm/s)');
    assert.equal(conclusionLine('diastolic-dysfunction', [], [ep('septal', 9), ep('lateral', 12)], male), 'Disfunción diastólica');
    // the filling pressure: the first positive criterion, never a normal E/e′ (the severe AS reads E/e′ 10,4)
    const lap = 'Presión de llenado izquierda elevada';
    const avg = (v: string) => ({ ...derivedRow('e-eprime', 'E/e′ promedio', v), num: Number(v) });
    const lavi = derivedRow('la-volume-index', 'Índice de volumen de la AI', '41 mL/m²');
    assert.equal(conclusionLine('filling-pressure-elevated', [avg('10.4'), lavi], [tr(3.12)], male), `${lap} (IT 3,12 m/s)`);
    assert.equal(conclusionLine('filling-pressure-elevated', [avg('21.1'), lavi], [tr(3.12)], male), `${lap} (E/e′ 21,1)`);
    assert.equal(conclusionLine('filling-pressure-elevated', [avg('10.4'), lavi], [tr(2.5)], male), `${lap} (IVAI 41 mL/m²)`);
    // a single site against its own limit: septal > 15
    const septal = (v: string) => derivedRow('e-eprime', 'E/e′ septal', v);
    assert.equal(conclusionLine('filling-pressure-elevated', [septal('16.0')], [], male), `${lap} (E/e′ 16,0)`);
    assert.equal(conclusionLine('filling-pressure-elevated', [septal('14.5')], [], male), lap);
    const laviNormal = derivedRow('la-volume-index', 'Índice de volumen de la AI', '28 mL/m²');
    assert.equal(conclusionLine('filling-pressure-elevated', [avg('10.4'), laviNormal], [tr(2.5)], male), lap);
  });
});

describe('invalid-technique guards in derived calculations and conclusions', () => {
  const invalidTech = (code = 'view', message = 'Técnica no válida.') => ({
    technique: { score: 0.25, findings: [{ code, level: 'invalid' as const, message }] },
  });
  const warnTech = {
    technique: { score: 0.75, findings: [{ code: 'alignment', level: 'warn' as const, message: 'Ángulo 25°' }] },
  };
  const contour = (rxCm: number, ryCm: number) => ({
    geometry: Array.from({ length: 48 }, (_, i) => {
      const a = (i / 48) * Math.PI * 2;
      return { x: 200 + rxCm * 20 * Math.cos(a), y: 200 + ryCm * 20 * Math.sin(a) };
    }),
    captureSector: {
      width: 400, height: 400, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false,
    },
  });

  it('excludes invalid TR Vmax from RVSP, multi-beat averages, and conclusion citations while keeping its report row', () => {
    const ivcExp = meas('ivc-diameter', 2.4, { sourceViewId: 'subcostal-ivc' });
    const ivcInsp = meas('ivc-diameter-inspiration', 1.9, { sourceViewId: 'subcostal-ivc' });
    const badTr1 = meas('tr-vmax', 3.8, { modality: 'cw', beatIndex: 1, ...invalidTech('placement', 'Chorro incorrecto.') });
    const badTr2 = meas('tr-vmax', 3.9, { modality: 'cw', beatIndex: 2, ...invalidTech('placement', 'Chorro incorrecto.') });
    const ms = [ivcExp, ivcInsp, badTr1, badTr2];
    const derived = deriveCalculations(ms);
    assert.ok(derived.some((d) => d.id === 'rap-ivc'));
    assert.ok(!derived.some((d) => d.id === 'rvsp'));
    assert.ok(!derived.some((d) => d.id === 'avg-tr-vmax'));

    // Conclusion citations ignore invalid TR Vmax (never leaking after the scoring fallback)
    assert.equal(
      conclusionLine('ph-probable', derived, ms, male),
      'Hallazgos ecográficos sugestivos de hipertensión pulmonar',
    );
    assert.equal(
      conclusionLine('filling-pressure-elevated', derived, ms, male),
      'Presión de llenado izquierda elevada',
    );

    // The measurement row itself stays visible in the report with its invalid technique badge
    const trLine = reportSections(ms, derived, male, false).flatMap((s) => s.lines).find((l) => l.id === 'tr-vmax');
    assert.ok(trLine);
    assert.equal(trLine!.technique, 'invalid');
  });

  it('guards IVC RAP/collapse, aortic mean gradient, LVOT VTI, mitral PHT, PV reversal, and RV/LV/LA volumes against invalid captures', () => {
    // IVC: invalid expiration or inspiration suppresses RAP and RVSP; invalid trailing caliper does not corrupt collapsePct
    const ivcExpValid = meas('ivc-diameter', 1.8, { sourceViewId: 'subcostal-ivc' });
    const ivcInspValid = meas('ivc-diameter-inspiration', 0.6, { sourceViewId: 'subcostal-ivc' });
    const ivcInspInvalid = meas('ivc-diameter-inspiration', 1.7, { sourceViewId: 'subcostal-ivc', ...invalidTech('phase') });
    const validTr = meas('tr-vmax', 3.2, { modality: 'cw' });
    assert.equal(measuredRightAtrialPressure([ivcExpValid, ivcInspInvalid]), null);
    assert.ok(!deriveCalculations([ivcExpValid, ivcInspInvalid, validTr]).some((d) => d.id === 'rap-ivc' || d.id === 'rvsp'));
    const rapWithTrailingInvalid = deriveCalculations([ivcExpValid, ivcInspValid, ivcInspInvalid]).find((d) => d.id === 'rap-ivc');
    assert.equal(rapWithTrailingInvalid?.value, '3 mmHg · colapso 67 %');

    // Aortic mean gradient: invalid av-vti is excluded
    const badAvVti = meas('av-vti', 100, { modality: 'cw', derived: { meanGradientMmHg: 50 }, ...invalidTech('alignment') });
    assert.equal(measuredAorticMeanGradient([badAvVti]), null);
    assert.ok(!deriveCalculations([badAvVti]).some((d) => d.id === 'av-mean-gradient'));

    // LVOT VTI with non-placement invalid finding is excluded from report flow while lvotVtiForFlow stays placement-specific
    const lvotD = meas('lvot-diameter', 2.1, { sourceViewId: 'plax' });
    const badViewLvotVti = meas('lvot-vti', 22, { modality: 'pw', sourceViewId: 'plax', rrS: 0.85, ...invalidTech('view') });
    const avVti = meas('av-vti', 90, { modality: 'cw', derived: { meanGradientMmHg: 42 } });
    assert.ok(lvotVtiForFlow([badViewLvotVti]) !== null);
    const badFlowDerived = deriveCalculations([lvotD, badViewLvotVti, avVti], 1.9);
    for (const id of ['sv-doppler', 'sv-index', 'cardiac-output', 'ava-continuity', 'velocity-ratio']) {
      assert.ok(!badFlowDerived.some((d) => d.id === id), `invalid lvot-vti must not produce ${id}`);
    }

    // Invalid mitral-pht must neither emit mva-pht nor suppress E/e′ or E/Vp
    const filling = [
      meas('mitral-e', 1.2, { modality: 'pw' }),
      meas('e-prime-septal', 8, { modality: 'tdi' }),
      meas('e-prime-lateral', 10, { modality: 'tdi' }),
      meas('cmm-vp', 40, { modality: 'cmm' }),
      meas('mitral-pht', 200, { modality: 'cw', ...invalidTech('view') }),
    ];
    const fillingDerived = deriveCalculations(filling);
    assert.ok(!fillingDerived.some((d) => d.id === 'mva-pht'));
    assert.ok(fillingDerived.some((d) => d.id === 'e-eprime'));
    assert.ok(fillingDerived.some((d) => d.id === 'e-vp'));

    // Invalid PV S wave with opposite sign must not trigger systolic flow reversal
    const strip: NonNullable<Measurement['captureStrip']> = {
      x: 0, y: 0, width: 300, height: 100, secondsPerColumn: 0.01, headColumn: 100, columns: 300,
      topValue: 1, bottomValue: -1, kind: 'spectral', acquisitionId: 7,
    };
    const pvSValid = meas('pv-s', 0.6, { modality: 'pw', captureStrip: strip, geometry: [{ x: 10, y: 20 }] });
    const pvDValid = meas('pv-d', 0.5, { modality: 'pw', captureStrip: strip, geometry: [{ x: 20, y: 25 }] });
    const pvSInvalidNeg = meas('pv-s', 0.4, {
      modality: 'pw', captureStrip: strip, geometry: [{ x: 30, y: 80 }], ...invalidTech('placement'),
    });
    assert.equal(deriveCalculations([pvSValid, pvDValid, pvSInvalidNeg]).find((d) => d.id === 'pv-sd-ratio')?.value, '1.20');
    assert.equal(deriveCalculations([pvDValid, pvSInvalidNeg]).find((d) => d.id === 'pv-sd-ratio'), undefined);

    // Non-depth invalid LV Simpson / LA biplane / RV volume traces are excluded from derived calculations
    const badLvEdv = meas('lv-edv-simpson', 140, { sourceViewId: 'a4c', ...contour(2.2, 4.0), ...invalidTech('foreshortening') });
    const goodLvEsv = meas('lv-esv-simpson', 50, { sourceViewId: 'a4c', ...contour(1.6, 3.4) });
    const goodLvEdvA2c = meas('lv-edv-simpson', 135, { sourceViewId: 'a2c', ...contour(2.1, 4.0) });
    const goodLvEsvA2c = meas('lv-esv-simpson', 48, { sourceViewId: 'a2c', ...contour(1.5, 3.4) });
    const lvDerived = deriveCalculations([badLvEdv, goodLvEsv, goodLvEdvA2c, goodLvEsvA2c]);
    assert.ok(!lvDerived.some((d) => d.id === 'lv-edv-biplane' || d.id === 'ef-biplane'));
    assert.ok(lvDerived.some((d) => d.id === 'ef-simpson')); // A2C valid pair still works

    const badLa = meas('la-volume', 85, { sourceViewId: 'a4c', ...contour(2.2, 3.0), ...invalidTech('foreshortening') });
    assert.ok(!deriveCalculations([badLa], 1.9).some((d) => d.id === 'la-volume-index' || d.id === 'la-volume-biplane'));

    const rvEd = meas('rv-edv', 115, { sourceViewId: 'rv-focused', derived: { areaCm2: 17.2 } });
    const rvEsInvalid = meas('rv-esv', 40, { sourceViewId: 'rv-focused', derived: { areaCm2: 8.0 }, ...invalidTech('phase') });
    assert.ok(!deriveCalculations([rvEd, rvEsInvalid]).some((d) => d.id === 'ef-rv' || d.id === 'sv-rv' || d.id === 'rv-fac'));

    // Measurements with technique: undefined, null, or level: 'warn' remain valid
    const warnOnly = [
      meas('lv-edd', 5.0, { sourceViewId: 'plax', technique: undefined }),
      meas('lv-esd', 3.2, { sourceViewId: 'plax', technique: null }),
      meas('ivsd', 1.0, { sourceViewId: 'plax', ...warnTech }),
      meas('lvpwd', 1.0, { sourceViewId: 'plax', ...warnTech }),
    ];
    const okDerived = deriveCalculations(warnOnly, 1.9);
    assert.ok(okDerived.some((d) => d.id === 'lv-fs'));
    assert.ok(okDerived.some((d) => d.id === 'lv-mass-index'));
  });
});

describe('LV EDV index (VTDVI) and derived rounding-edge pill precision', () => {
  it('emits lv-edv-index in the LV section across all 10 cases, flagging high only on the 3 LV-dilated cases', () => {
    const dilatedCases = new Set(['hfref-severe-mr', 'mvp-primary-mr', 'aortic-regurgitation-severe']);
    for (const { id } of CASE_INPUTS) {
      const study = perfectStudy(id);
      const lvSection = reportSections(study.ms, study.report.derived, study.t, false).find((s) => s.id === 'lv')!;
      const line = lvSection.lines.find((l) => l.id === 'lv-edv-index');
      assert.ok(line, `${id}: lv-edv-index must appear in lv section`);
      const expectedRange = study.t.sex === 'female' ? '29–61' : '34–74';
      assert.equal(line!.range, expectedRange, id);
      assert.equal(line!.flag, dilatedCases.has(id) ? 'alto' : null, `${id}: ${line!.value}`);
      const dRow = study.report.derived.find((d) => d.id === 'lv-edv-index');
      assert.ok(dRow && Number.isFinite(dRow.num), `${id}: exact num attached`);
    }
    // EDV-only studies (such as AR without ESV) still emit lv-edv-index from single-plane lv-edv-simpson
    const edvOnly = deriveCalculations([meas('lv-edv-simpson', 220, { sourceViewId: 'a4c' })], 1.8);
    const vtdvi = edvOnly.find((d) => d.id === 'lv-edv-index');
    assert.ok(vtdvi);
    assert.equal(vtdvi!.value, '122 mL/m²');
    assert.ok(Math.abs(vtdvi!.num! - 220 / 1.8) < 1e-9);
    assert.match(vtdvi!.inputs, /^monoplano 220 mL \/ 1\.80 m²$/);
    // Biplane EDV takes precedence when both A4C and A2C EDV contours exist
    const contour = (rxCm: number, ryCm: number) => ({
      geometry: Array.from({ length: 48 }, (_, i) => {
        const a = (i / 48) * Math.PI * 2;
        return { x: 200 + rxCm * 20 * Math.cos(a), y: 200 + ryCm * 20 * Math.sin(a) };
      }),
      captureSector: {
        width: 400, height: 400, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false,
      },
    });
    const biplaneEdv = deriveCalculations(
      [
        meas('lv-edv-simpson', 150, { sourceViewId: 'a4c', ...contour(2.2, 4.0) }),
        meas('lv-edv-simpson', 148, { sourceViewId: 'a2c', ...contour(2.1, 4.0) }),
      ],
      1.8,
    );
    const biRow = biplaneEdv.find((d) => d.id === 'lv-edv-biplane')!;
    const biIndex = biplaneEdv.find((d) => d.id === 'lv-edv-index')!;
    assert.ok(Number.isFinite(biRow.num));
    assert.match(biIndex.inputs, /^biplano /);
    assert.ok(Math.abs(biIndex.num! - biRow.num! / 1.8) < 1e-9);
  });

  it('preserves derived unit formatting and reveals extra decimals only when rounding would flip the pill', () => {
    const female = { sex: 'female' as const, ageYears: 50 };
    // Borderline values that would lose or gain a pill under integer/2-dec rounding
    const efFemale = formatFlaggedDerivedValue(derivedRow('ef-simpson', 'FEVI', '54 %', 53.6), 'ef-simpson', 'female');
    assert.deepEqual([efFemale.text, efFemale.flag], ['53,6 %', 'bajo']);
    const efFallback = formatFlaggedDerivedValue(derivedRow('ef-simpson', 'FEVI', '54 %', 53.996), 'ef-simpson', 'female');
    assert.deepEqual([efFallback.text, efFallback.flag], ['54 %', null]);
    const lavi = formatFlaggedDerivedValue(derivedRow('la-volume-index', 'IVAI', '34 mL/m²', 34.4), 'la-volume-index', 'male');
    assert.deepEqual([lavi.text, lavi.flag], ['34,4 mL/m²', 'alto']);
    const rvsp = formatFlaggedDerivedValue(derivedRow('rvsp', 'PSVD', '35 mmHg', 35.4), 'rvsp', 'male');
    assert.deepEqual([rvsp.text, rvsp.flag], ['35,4 mmHg', 'alto']);
    const mvaCut = formatFlaggedDerivedValue(derivedRow('mva-pht', 'AVM', '1.50 cm²', 1.5), 'mva-pht', 'male');
    assert.deepEqual([mvaCut.text, mvaCut.flag], ['1,50 cm²', 'bajo']);
    const mvaJustAbove = formatFlaggedDerivedValue(derivedRow('mva-pht', 'AVM', '1.50 cm²', 1.504), 'mva-pht', 'male');
    assert.deepEqual([mvaJustAbove.text, mvaJustAbove.flag], ['1,504 cm²', null]);
    const ratio = formatFlaggedDerivedValue(derivedRow('rv-lv-basal-ratio', 'VD/VI', '1.00', 1.004), 'rv-lv-basal-ratio', 'male');
    assert.deepEqual([ratio.text, ratio.flag], ['1,004', 'alto']);
    const edviHigh = formatFlaggedDerivedValue(derivedRow('lv-edv-index', 'VTDVI', '74 mL/m²', 74.4), 'lv-edv-index', 'male');
    assert.deepEqual([edviHigh.text, edviHigh.flag], ['74,4 mL/m²', 'alto']);
    const edviLow = formatFlaggedDerivedValue(derivedRow('lv-edv-index', 'VTDVI', '29 mL/m²', 28.6), 'lv-edv-index', 'female');
    assert.deepEqual([edviLow.text, edviLow.flag], ['28,6 mL/m²', 'bajo']);
    const edvBi = formatFlaggedDerivedValue(derivedRow('lv-edv-biplane', 'VTD', '150 mL', 150.4), 'lv-edv-simpson', 'male');
    assert.deepEqual([edvBi.text, edvBi.flag], ['150,4 mL', 'alto']);
    const mitralMg = formatFlaggedDerivedValue(derivedRow('mitral-mean-gradient', 'GM', '5.0 mmHg', 4.96), 'mitral-mean-gradient', 'male');
    assert.deepEqual([mitralMg.text, mitralMg.flag], ['4,96 mmHg', null]);
    const fac = formatFlaggedDerivedValue(derivedRow('rv-fac', 'CAF', '35 %', 34.6), 'rv-fac', 'male');
    assert.deepEqual([fac.text, fac.flag], ['34,6 %', 'bajo']);
    const imviMale = formatFlaggedDerivedValue(derivedRow('lv-mass-index', 'IMVI', '115 g/m²', 115.4), 'lv-mass-index', 'male');
    assert.deepEqual([imviMale.text, imviMale.flag], ['115,4 g/m²', 'alto']);
    const imviFemale = formatFlaggedDerivedValue(derivedRow('lv-mass-index', 'IMVI', '95 g/m²', 95.4), 'lv-mass-index', 'female');
    assert.deepEqual([imviFemale.text, imviFemale.flag], ['95,4 g/m²', 'alto']);
    const imviFemaleEq = formatFlaggedDerivedValue(derivedRow('lv-mass-index', 'IMVI', '95 g/m²', 95), 'lv-mass-index', 'female');
    assert.deepEqual([imviFemaleEq.text, imviFemaleEq.flag], ['95 g/m²', null]);
    // Non-borderline derived rows keep their original base precision (never corrupted to 2 decimals)
    const normalLavi = formatFlaggedDerivedValue(derivedRow('la-volume-index', 'IVAI', '49 mL/m²', 49.1), 'la-volume-index', 'male');
    assert.deepEqual([normalLavi.text, normalLavi.flag], ['49 mL/m²', 'alto']);
    const normalEe = formatFlaggedDerivedValue(derivedRow('e-eprime', 'E/e′ promedio', '6.4', 6.42), 'e-eprime', 'male');
    assert.deepEqual([normalEe.text, normalEe.flag], ['6,4', null]);
    // End-to-end: single-site septal/lateral E/e′ keeps num === undefined and flags against site limits
    const singleSite = deriveCalculations([
      meas('mitral-e', 0.9, { modality: 'pw' }),
      meas('e-prime-septal', 5.8, { modality: 'tdi' }),
    ]);
    const eeSeptal = singleSite.find((d) => d.id === 'e-eprime')!;
    assert.equal(eeSeptal.num, undefined);
    const eeLine = reportSections([], singleSite, female, false)[0]!.lines[0]!;
    assert.deepEqual([eeLine.range, eeLine.flag], ['≤ 15', 'alto']);
  });

  it('flags lv-mass-index (IMVI) in the LV section on the 4 LVH cases plus HOCM, with sex-specific ASE 2015 limits', () => {
    const highImviCases = new Set([
      'aortic-stenosis-severe',
      'aortic-regurgitation-severe',
      'hfpef-concentric-lvh',
      'mvp-primary-mr',
      'hocm-sam',
    ]);
    for (const { id } of CASE_INPUTS) {
      const study = perfectStudy(id);
      const lvSection = reportSections(study.ms, study.report.derived, study.t, false).find((s) => s.id === 'lv')!;
      const line = lvSection.lines.find((l) => l.id === 'lv-mass-index');
      assert.ok(line, `${id}: lv-mass-index must appear in lv section`);
      assert.equal(line!.range, study.t.sex === 'female' ? '≤ 95' : '≤ 115', id);
      assert.equal(line!.flag, highImviCases.has(id) ? 'alto' : null, `${id}: ${line!.value}`);
    }
  });
});

describe('conclusion supporting-value anti-contradiction guards', () => {
  it('never cites normal measurements on any of the 20 abnormal findings, nor reduced EF on ef-normal', () => {
    const normal = perfectStudy('normal-excellent-window');
    const extraDerived: DerivedRow[] = [
      ...normal.report.derived,
      derivedRow('lvot-dynamic-gradient', 'Gradiente pico dinámico del TSVI', '8 mmHg', 8),
      derivedRow('mitral-mean-gradient', 'Gradiente medio transmitral (CW)', '2.0 mmHg', 2),
      derivedRow('mva-pht', 'Área valvular mitral (PHT)', '3.50 cm²', 3.5),
      derivedRow('rv-lv-basal-ratio', 'Relación VD/VI basal', '0.74', 0.74),
      derivedRow('rv-fac', 'CAF', '48 %', 48),
      derivedRow('mitral-e-variation', 'Variación respiratoria E mitral', '16 %', 16),
      derivedRow('mr-rf', 'Fracción regurgitante IM', '5 %', 5),
      derivedRow('mr-eroa-pisa', 'ORE de la IM (PISA)', '0.05 cm²', 0.05),
    ];
    const extraMs: Measurement[] = [
      ...normal.ms,
      meas('pericardial-effusion', 0, { sourceViewId: 'plax' }),
      meas('mr-vena-contracta', 0, { modality: 'color' }),
      meas('ar-vena-contracta', 0, { modality: 'color' }),
      meas('ar-pht', 0, { modality: 'cw' }),
    ];
    // ef-normal DOES cite the normal EF
    assert.equal(conclusionLine('ef-normal', extraDerived, extraMs, normal.t), 'FEVI conservada (63 %)');
    // Every abnormal finding must omit parenthetical values on a normal study
    const abnormalFindings = [
      'ef-mild', 'ef-moderate', 'ef-severe',
      'lv-dilated', 'lvh', 'asymmetric-septal-hypertrophy', 'lvot-obstruction',
      'as-mild', 'as-moderate', 'as-severe',
      'mr-mild', 'mr-moderate', 'mr-severe',
      'ar-mild', 'ar-moderate', 'ar-severe',
      'ms-present', 'rv-dilated', 'rv-dysfunction', 'ph-probable',
      'la-dilated', 'effusion', 'tamponade', 'diastolic-dysfunction', 'filling-pressure-elevated',
    ];
    for (const id of abnormalFindings) {
      const f = getFinding(id)!;
      const bare = f.reportLabel ?? f.label;
      assert.equal(
        conclusionLine(id, extraDerived, extraMs, normal.t),
        bare,
        `normal study must not attach a supporting value to ${id}`,
      );
    }
    // Conversely, ef-normal must never cite a reduced EF (and ef-mild must never cite severe EF)
    const hfref = perfectStudy('hfref-severe-mr');
    assert.equal(conclusionLine('ef-normal', hfref.report.derived, hfref.ms, hfref.t), 'FEVI conservada');
    assert.equal(conclusionLine('ef-mild', hfref.report.derived, hfref.ms, hfref.t), 'Disfunción sistólica leve del VI');
    assert.equal(conclusionLine('ef-severe', hfref.report.derived, hfref.ms, hfref.t), 'Disfunción sistólica severa del VI (FEVI 29 %)');
  });

  it('preserves true supporting values across all 10 clinical cases and supports secondary & HOCM/HFrEF/AF rules', () => {
    const alwaysMeasured = new Set([
      'ef-normal', 'ef-mild', 'ef-moderate', 'ef-severe',
      'lv-dilated', 'lvh', 'asymmetric-septal-hypertrophy',
      'as-mild', 'as-moderate', 'as-severe',
      'mr-mild', 'mr-moderate', 'mr-severe',
      'ar-mild', 'ar-moderate', 'ar-severe',
      'ms-present', 'rv-dilated', 'rv-dysfunction', 'ph-probable',
      'la-dilated', 'effusion', 'diastolic-dysfunction', 'filling-pressure-elevated',
    ]);
    for (const { id } of CASE_INPUTS) {
      const study = perfectStudy(id);
      for (const fid of expectedFindings(study.t)) {
        if (!alwaysMeasured.has(fid)) continue;
        const line = conclusionLine(fid, study.report.derived, study.ms, study.t);
        assert.match(line, /\(.+\)$/, `${id} ${fid}: expected supporting value, got «${line}»`);
      }
    }

    // HOCM with mild MR (ORE 0.15 cm², VC 0.43 cm) and dynamic obstruction (no volumetric FR):
    // 1) mr-mild preserves ORE 0,15 cm²; 2) filling-pressure-elevated does NOT exclude IVAI (mild MR only)
    const hocmT = computeGroundTruth(loadCaseById('hocm-sam'));
    const hocmDerived = [
      derivedRow('mr-eroa-pisa', 'ORE de la IM (PISA)', '0.15 cm²', 0.15),
      derivedRow('la-volume-index', 'Índice de volumen de la AI', '37 mL/m²', 37),
    ];
    const hocmMs = [meas('mr-vena-contracta', 0.43, { modality: 'color' })];
    assert.equal(conclusionLine('mr-mild', hocmDerived, hocmMs, hocmT), 'Insuficiencia mitral leve (ORE 0,15 cm²)');
    assert.equal(
      conclusionLine('filling-pressure-elevated', hocmDerived, hocmMs, hocmT),
      'Presión de llenado izquierda elevada (IVAI 37 mL/m²)',
    );
    // Even without EROA/RF, VC 0.43 (< 0.50) does not exclude IVAI, whereas MVP's VC 0.76 (>= 0.50) does
    assert.equal(
      conclusionLine('filling-pressure-elevated', [hocmDerived[1]!], hocmMs, hocmT),
      'Presión de llenado izquierda elevada (IVAI 37 mL/m²)',
    );
    assert.equal(
      conclusionLine('filling-pressure-elevated', [hocmDerived[1]!], [meas('mr-vena-contracta', 0.76, { modality: 'color' })], hocmT),
      'Presión de llenado izquierda elevada',
    );
    // Significant MR (RF >= 30 or EROA >= 0.20) or AF excludes IVAI from filling-pressure-elevated
    assert.equal(
      conclusionLine('filling-pressure-elevated', [hocmDerived[1]!, derivedRow('mr-rf', 'FR', '35 %', 35)], [], hocmT),
      'Presión de llenado izquierda elevada',
    );
    assert.equal(
      conclusionLine('filling-pressure-elevated', [hocmDerived[1]!, derivedRow('mr-eroa-pisa', 'ORE', '0.25 cm²', 0.25)], [], hocmT),
      'Presión de llenado izquierda elevada',
    );
    assert.equal(
      conclusionLine('filling-pressure-elevated', [hocmDerived[1]!], [], { sex: 'male', ageYears: 70, rhythm: 'atrial-fibrillation' }),
      'Presión de llenado izquierda elevada',
    );

    // Secondary supports when primary is absent: VTDVI (HFrEF), S′/CAF, VD/VI, MR VC, mitral mean gradient
    const hfrefT = computeGroundTruth(loadCaseById('hfref-severe-mr'));
    const hfrefEdvOnly = deriveCalculations([meas('lv-edv-simpson', 260, { sourceViewId: 'a4c' })], hfrefT.bsaM2);
    assert.match(
      conclusionLine('lv-dilated', hfrefEdvOnly, [], hfrefT),
      /^Ventrículo izquierdo dilatado \(VTDVI \d+ mL\/m²\)$/,
    );
    assert.equal(
      conclusionLine('rv-dysfunction', [], [meas('rv-s-prime', 8.5, { modality: 'tdi' })], male),
      'Disfunción sistólica del VD (S′ 9 cm/s)',
    );
    assert.equal(
      conclusionLine('rv-dysfunction', [derivedRow('rv-fac', 'CAF', '30 %', 30)], [], male),
      'Disfunción sistólica del VD (CAF 30 %)',
    );
    assert.equal(
      conclusionLine('rv-dilated', [derivedRow('rv-lv-basal-ratio', 'Relación VD/VI basal', '1.24', 1.24)], [], male),
      'Ventrículo derecho dilatado (VD/VI 1,24)',
    );
    assert.equal(
      conclusionLine('mr-severe', [], [meas('mr-vena-contracta', 0.72, { modality: 'color' })], male),
      'Insuficiencia mitral severa (VC 0,72 cm)',
    );
    assert.equal(
      conclusionLine('mr-severe', [], [meas('mr-vena-contracta', 0.22, { modality: 'color' })], male),
      'Insuficiencia mitral severa',
    );
    assert.equal(
      conclusionLine('ms-present', [derivedRow('mitral-mean-gradient', 'GM', '10.0 mmHg', 10)], [], male),
      'Estenosis mitral severa (gradiente medio 10,0 mmHg)',
    );
    assert.equal(
      conclusionLine('ms-present', [derivedRow('mva-pht', 'AVM', '1.50 cm²', 1.5)], [], male),
      'Estenosis mitral severa (AVM 1,50 cm²)',
    );

    // LVH sex-specific ASE 2015 thresholds (> 115 M / > 95 F) and symmetric vs asymmetric septal hypertrophy
    const female = { sex: 'female' as const, ageYears: 50 };
    assert.equal(
      conclusionLine('lvh', [derivedRow('lv-mass-index', 'IMVI', '105 g/m²', 105)], [], male),
      'Hipertrofia ventricular izquierda',
    );
    assert.equal(
      conclusionLine('lvh', [derivedRow('lv-mass-index', 'IMVI', '105 g/m²', 105)], [], female),
      'Hipertrofia ventricular izquierda (IMVI 105 g/m²)',
    );
    assert.equal(
      conclusionLine('lvh', [derivedRow('lv-mass-index', 'IMVI', '115 g/m²', 115.4)], [], male),
      'Hipertrofia ventricular izquierda (IMVI 115,4 g/m²)',
    );
    assert.equal(
      conclusionLine('asymmetric-septal-hypertrophy', [], [meas('ivsd', 1.5), meas('lvpwd', 1.4)], male),
      'Hipertrofia septal asimétrica',
    );
    assert.equal(
      conclusionLine('asymmetric-septal-hypertrophy', [], [meas('ivsd', 2.0), meas('lvpwd', 1.1)], male),
      'Hipertrofia septal asimétrica (SIV 2,0 cm)',
    );

    // Borderline derived precision propagates into conclusions (matches the report table)
    assert.equal(
      conclusionLine('ef-mild', [derivedRow('ef-simpson', 'FEVI', '54 %', 53.6)], [], female),
      'Disfunción sistólica leve del VI (FEVI 53,6 %)',
    );
    assert.equal(
      conclusionLine('la-dilated', [derivedRow('la-volume-index', 'IVAI', '34 mL/m²', 34.4)], [], male),
      'Aurícula izquierda dilatada (34,4 mL/m²)',
    );
    // And invalid measurements are ignored in conclusions
    const badIvs = meas('ivsd', 2.2, {
      technique: { score: 0.2, findings: [{ code: 'view', level: 'invalid', message: 'Vista no válida.' }] },
    });
    assert.equal(conclusionLine('asymmetric-septal-hypertrophy', [], [badIvs], male), 'Hipertrofia septal asimétrica');
    assert.equal(FINDINGS.length > 0, true);
  });

  it('enforces ASE/EACVI 2017 severity bands and hierarchy for AS, MR and AR conclusions, including av-mean-gradient', () => {
    // Aortic stenosis: mild (1.5 < AVA <= 2.0, else 2.6 <= Vmax < 3.0),
    // moderate (1.0 < AVA <= 1.5, else 20 <= GM < 40, else 3.0 <= Vmax < 4.0),
    // severe (0 < AVA <= 1.0, else GM >= 40, else Vmax >= 4.0)
    const ava = (v: number) => derivedRow('ava-continuity', 'AVA por continuidad', `${v.toFixed(2)} cm²`, v);
    const gm = (v: number) => derivedRow('av-mean-gradient', 'Gradiente medio aórtico', `${v.toFixed(0)} mmHg`, v);
    const vmax = (v: number) => meas('av-vmax', v, { modality: 'cw' });

    // Severe AS measurements never attach to mild or moderate conclusions
    const severeAsDerived = [ava(0.78), gm(50)];
    const severeAsMs = [vmax(4.48)];
    assert.equal(conclusionLine('as-severe', severeAsDerived, severeAsMs, male), 'Estenosis aórtica severa (AVA 0,78 cm²)');
    assert.equal(conclusionLine('as-moderate', severeAsDerived, severeAsMs, male), 'Estenosis aórtica moderada');
    assert.equal(conclusionLine('as-mild', severeAsDerived, severeAsMs, male), 'Estenosis aórtica leve');

    // av-mean-gradient chosen cleanly when AVA is absent or discordant
    assert.equal(conclusionLine('as-severe', [gm(45)], [vmax(4.3)], male), 'Estenosis aórtica severa (gradiente medio 45 mmHg)');
    assert.equal(conclusionLine('as-severe', [ava(1.08), gm(45)], [vmax(4.3)], male), 'Estenosis aórtica severa (gradiente medio 45 mmHg)');
    assert.equal(conclusionLine('as-moderate', [gm(28)], [vmax(3.4)], male), 'Estenosis aórtica moderada (gradiente medio 28 mmHg)');
    assert.equal(conclusionLine('as-moderate', [ava(0.95), gm(28)], [vmax(3.4)], male), 'Estenosis aórtica moderada (gradiente medio 28 mmHg)');
    assert.equal(conclusionLine('as-moderate', [gm(40)], [], male), 'Estenosis aórtica moderada');
    assert.equal(conclusionLine('as-severe', [gm(39)], [], male), 'Estenosis aórtica severa');

    // Exact AS boundaries for AVA and Vmax
    assert.equal(conclusionLine('as-mild', [ava(1.8)], [], male), 'Estenosis aórtica leve (AVA 1,80 cm²)');
    assert.equal(conclusionLine('as-mild', [ava(2.0)], [], male), 'Estenosis aórtica leve (AVA 2,00 cm²)');
    assert.equal(conclusionLine('as-mild', [ava(1.5)], [], male), 'Estenosis aórtica leve');
    assert.equal(conclusionLine('as-mild', [], [vmax(2.7)], male), 'Estenosis aórtica leve (Vmáx 2,70 m/s)');
    assert.equal(conclusionLine('as-mild', [], [vmax(2.6)], male), 'Estenosis aórtica leve (Vmáx 2,60 m/s)');
    assert.equal(conclusionLine('as-mild', [], [vmax(2.59)], male), 'Estenosis aórtica leve');
    assert.equal(conclusionLine('as-mild', [], [vmax(2.5)], male), 'Estenosis aórtica leve');
    assert.equal(conclusionLine('as-mild', [], [vmax(3.0)], male), 'Estenosis aórtica leve');
    assert.equal(conclusionLine('as-moderate', [ava(1.5)], [], male), 'Estenosis aórtica moderada (AVA 1,50 cm²)');
    assert.equal(conclusionLine('as-moderate', [ava(1.0)], [], male), 'Estenosis aórtica moderada');
    assert.equal(conclusionLine('as-moderate', [], [vmax(3.0)], male), 'Estenosis aórtica moderada (Vmáx 3,00 m/s)');
    assert.equal(conclusionLine('as-moderate', [], [vmax(4.0)], male), 'Estenosis aórtica moderada');
    assert.equal(conclusionLine('as-severe', [ava(1.0)], [], male), 'Estenosis aórtica severa (AVA 1,00 cm²)');
    assert.equal(conclusionLine('as-severe', [ava(0)], [], male), 'Estenosis aórtica severa');
    assert.equal(conclusionLine('as-severe', [], [vmax(4.0)], male), 'Estenosis aórtica severa (Vmáx 4,00 m/s)');

    // Mitral regurgitation: hierarchical (mr-rf -> mr-eroa-pisa -> mr-vena-contracta) with strict ASE 2017 bands
    const rf = (v: number) => derivedRow('mr-rf', 'Fracción regurgitante IM', `${v.toFixed(0)} %`, v);
    const ore = (v: number) => derivedRow('mr-eroa-pisa', 'ORE de la IM (PISA)', `${v.toFixed(2)} cm²`, v);
    const mrVc = (v: number) => meas('mr-vena-contracta', v, { modality: 'color' });

    // Synthetic moderate-MR discordant pattern: RF 38% (moderate) + PISA EROA 0.13 (mild) + VC 0.40 -> RF supports moderate, ORE supports mild
    assert.equal(conclusionLine('mr-moderate', [rf(38), ore(0.13)], [mrVc(0.4)], male), 'Insuficiencia mitral moderada (FR 38 %)');
    assert.equal(conclusionLine('mr-mild', [rf(38), ore(0.13)], [mrVc(0.4)], male), 'Insuficiencia mitral leve (ORE 0,13 cm²)');
    assert.equal(conclusionLine('mr-severe', [rf(38), ore(0.13)], [mrVc(0.4)], male), 'Insuficiencia mitral severa');

    // HOCM pattern: no RF, PISA EROA 0.15 (mild) + VC 0.43 (moderate) -> ORE supports mild, VC supports moderate
    assert.equal(conclusionLine('mr-mild', [ore(0.15)], [mrVc(0.43)], male), 'Insuficiencia mitral leve (ORE 0,15 cm²)');
    assert.equal(conclusionLine('mr-moderate', [ore(0.15)], [mrVc(0.43)], male), 'Insuficiencia mitral moderada (VC 0,43 cm)');
    assert.equal(conclusionLine('mr-severe', [ore(0.15)], [mrVc(0.43)], male), 'Insuficiencia mitral severa');

    // Severe MR never attaches to mild or moderate
    assert.equal(conclusionLine('mr-severe', [rf(65)], [], male), 'Insuficiencia mitral severa (FR 65 %)');
    assert.equal(conclusionLine('mr-moderate', [rf(65)], [], male), 'Insuficiencia mitral moderada');
    assert.equal(conclusionLine('mr-mild', [rf(65)], [], male), 'Insuficiencia mitral leve');

    // MR VC fallback when neither RF nor EROA is present
    assert.equal(conclusionLine('mr-mild', [], [mrVc(0.22)], male), 'Insuficiencia mitral leve (VC 0,22 cm)');
    assert.equal(conclusionLine('mr-moderate', [], [mrVc(0.22)], male), 'Insuficiencia mitral moderada');
    assert.equal(conclusionLine('mr-moderate', [], [mrVc(0.5)], male), 'Insuficiencia mitral moderada (VC 0,50 cm)');
    assert.equal(conclusionLine('mr-severe', [], [mrVc(0.5)], male), 'Insuficiencia mitral severa');
    assert.equal(conclusionLine('mr-severe', [], [mrVc(0.7)], male), 'Insuficiencia mitral severa (VC 0,70 cm)');
    assert.equal(conclusionLine('mr-moderate', [], [mrVc(0.7)], male), 'Insuficiencia mitral moderada');

    // Aortic regurgitation: hierarchical (ar-vena-contracta -> ar-pht) with strict ASE 2017 bands
    const arVc = (v: number) => meas('ar-vena-contracta', v, { modality: 'color' });
    const arPht = (v: number) => meas('ar-pht', v, { modality: 'cw' });

    // VC 0.77 supports severe, PHT 350 supports moderate
    assert.equal(conclusionLine('ar-severe', [], [arVc(0.77), arPht(350)], male), 'Insuficiencia aórtica severa (VC 0,77 cm)');
    assert.equal(conclusionLine('ar-moderate', [], [arVc(0.77), arPht(350)], male), 'Insuficiencia aórtica moderada (PHT 350 ms)');
    assert.equal(conclusionLine('ar-mild', [], [arVc(0.77), arPht(350)], male), 'Insuficiencia aórtica leve');

    // AR VC boundaries: (0, 0.30) mild, [0.30, 0.60] moderate, > 0.60 severe
    assert.equal(conclusionLine('ar-mild', [], [arVc(0.25)], male), 'Insuficiencia aórtica leve (VC 0,25 cm)');
    assert.equal(conclusionLine('ar-moderate', [], [arVc(0.3)], male), 'Insuficiencia aórtica moderada (VC 0,30 cm)');
    assert.equal(conclusionLine('ar-moderate', [], [arVc(0.6)], male), 'Insuficiencia aórtica moderada (VC 0,60 cm)');
    assert.equal(conclusionLine('ar-severe', [], [arVc(0.6)], male), 'Insuficiencia aórtica severa');

    // AR PHT fallback when VC is absent: > 500 mild, [200, 500] moderate, (0, 200) severe
    assert.equal(conclusionLine('ar-mild', [], [arPht(550)], male), 'Insuficiencia aórtica leve (PHT 550 ms)');
    assert.equal(conclusionLine('ar-moderate', [], [arPht(550)], male), 'Insuficiencia aórtica moderada');
    assert.equal(conclusionLine('ar-moderate', [], [arPht(500)], male), 'Insuficiencia aórtica moderada (PHT 500 ms)');
    assert.equal(conclusionLine('ar-moderate', [], [arPht(200)], male), 'Insuficiencia aórtica moderada (PHT 200 ms)');
    assert.equal(conclusionLine('ar-severe', [], [arPht(200)], male), 'Insuficiencia aórtica severa');
    assert.equal(conclusionLine('ar-severe', [], [arPht(185)], male), 'Insuficiencia aórtica severa (PHT 185 ms)');
    assert.equal(conclusionLine('ar-mild', [], [arPht(185)], male), 'Insuficiencia aórtica leve');
  });
});

describe('MS gradient E/e′ suppression, RVSP exam privacy, AF ASE 2025 conclusions, and study isolation', () => {
  it('suppresses E/e′ and E/Vp when CW mitral mean gradient >= 5 mmHg even without mitral-pht', () => {
    const baseMs = [
      meas('mitral-e', 1.8, { modality: 'cw', sourceViewId: 'a4c' }),
      meas('e-prime-septal', 6.0, { modality: 'tdi', sourceViewId: 'a4c' }),
      meas('e-prime-lateral', 8.0, { modality: 'tdi', sourceViewId: 'a4c' }),
      meas('cmm-vp', 30, { modality: 'cmm', sourceViewId: 'a4c' }),
    ];
    // Without stenosis: E/e′ and E/Vp are derived
    const clean = deriveCalculations(baseMs);
    assert.ok(clean.some((d) => d.id === 'e-eprime'));
    assert.ok(clean.some((d) => d.id === 'e-vp'));

    // With CW transmitral mean gradient >= 5 mmHg (no mitral-pht): both E/e′ and E/Vp are suppressed
    const msGradHigh = meas('mitral-vti', 80, {
      modality: 'cw',
      sourceViewId: 'a4c',
      rrS: 0.8,
      mitralCwRhythm: 'sinus',
      derived: { meanGradientMmHg: 9.5 },
    });
    const suppressed = deriveCalculations([...baseMs, msGradHigh]);
    assert.ok(suppressed.some((d) => d.id === 'mitral-mean-gradient'));
    assert.ok(!suppressed.some((d) => d.id === 'e-eprime'));
    assert.ok(!suppressed.some((d) => d.id === 'e-vp'));

    // With CW transmitral mean gradient < 5 mmHg: E/e′ and E/Vp stay present
    const msGradLow = meas('mitral-vti', 30, {
      modality: 'cw',
      sourceViewId: 'a4c',
      rrS: 0.8,
      mitralCwRhythm: 'sinus',
      derived: { meanGradientMmHg: 3.0 },
    });
    const kept = deriveCalculations([...baseMs, msGradLow]);
    assert.ok(kept.some((d) => d.id === 'e-eprime'));
    assert.ok(kept.some((d) => d.id === 'e-vp'));
  });

  it('hides the TR acoustic window label in RVSP inputs during exam mode (showViewFeedback = false)', () => {
    const tr = meas('tr-vmax', 3.4, {
      modality: 'cw',
      sourceViewId: 'psax-av',
      trComparison: { window: 'parasternal', windows: { apical: null, parasternal: 3.4 }, beats: [{ beatIndex: 1, speedMps: 3.4 }] },
    });
    const ivcExp = meas('ivc-diameter', 2.4, { modality: '2d', sourceViewId: 'subcostal-ivc' });
    const ivcInsp = meas('ivc-diameter-inspiration', 2.0, { modality: '2d', sourceViewId: 'subcostal-ivc' });
    const visible = deriveCalculations([tr, ivcExp, ivcInsp], null, true).find((d) => d.id === 'rvsp')!;
    const hidden = deriveCalculations([tr, ivcExp, ivcInsp], null, false).find((d) => d.id === 'rvsp')!;
    assert.match(visible.inputs, /paraesternal/);
    assert.doesNotMatch(hidden.inputs, /paraesternal|apical/i);
  });

  it('supports ASE 2025 Figure 8 AF criteria in conclusionLine for filling-pressure-elevated', () => {
    const afTruth = { sex: 'female' as const, ageYears: 74, rhythm: 'atrial-fibrillation' };
    // 1. Septal E/e′ > 11 (e.g. 12.5, below sinus cut-off 14/15) supports elevated LAP in AF
    assert.equal(
      conclusionLine(
        'filling-pressure-elevated',
        [],
        [meas('mitral-e', 0.875, { modality: 'pw' }), meas('e-prime-septal', 7.0, { modality: 'tdi' })],
        afTruth,
      ),
      'Presión de llenado izquierda elevada (E/e′ septal 12,5)',
    );
    // Also supports single-site derived septal E/e′ > 11
    assert.equal(
      conclusionLine(
        'filling-pressure-elevated',
        [derivedRow('e-eprime', 'E/e′ septal', '12.5')],
        [],
        afTruth,
      ),
      'Presión de llenado izquierda elevada (E/e′ septal 12,5)',
    );
    // 2. E >= 1.0 m/s
    assert.equal(
      conclusionLine('filling-pressure-elevated', [], [meas('mitral-e', 1.15, { modality: 'pw' })], afTruth),
      'Presión de llenado izquierda elevada (E 1,15 m/s)',
    );
    // 3. TR > 2.8 m/s
    assert.equal(
      conclusionLine('filling-pressure-elevated', [], [meas('tr-vmax', 3.1, { modality: 'cw' })], afTruth),
      'Presión de llenado izquierda elevada (IT 3,10 m/s)',
    );
    // 4. DT <= 160 ms
    assert.equal(
      conclusionLine('filling-pressure-elevated', [], [meas('mitral-dt', 145, { modality: 'pw' })], afTruth),
      'Presión de llenado izquierda elevada (TD 145 ms)',
    );
    // Normal AF values and LAVI alone attach nothing
    assert.equal(
      conclusionLine(
        'filling-pressure-elevated',
        [derivedRow('la-volume-index', 'IVAI', '48 mL/m²', 48)],
        [
          meas('mitral-e', 0.8, { modality: 'pw' }),
          meas('e-prime-septal', 8.0, { modality: 'tdi' }),
          meas('tr-vmax', 2.5, { modality: 'cw' }),
          meas('mitral-dt', 180, { modality: 'pw' }),
        ],
        afTruth,
      ),
      'Presión de llenado izquierda elevada',
    );
    // In AF with concomitant mitral stenosis (mean gradient >= 5 mmHg), E and DT are confounded and not cited
    assert.equal(
      conclusionLine(
        'filling-pressure-elevated',
        [derivedRow('mitral-mean-gradient', 'GM', '8.0 mmHg', 8.0)],
        [
          meas('mitral-e', 1.8, { modality: 'cw' }),
          meas('e-prime-septal', 6.0, { modality: 'tdi' }),
          meas('mitral-dt', 140, { modality: 'cw' }),
        ],
        afTruth,
      ),
      'Presión de llenado izquierda elevada',
    );
  });

  it('isolates reportSections and RV volume derivations strictly to currentStudy', () => {
    const epoch1 = { caseId: 'pulmonary-hypertension-rv', sessionEpoch: 1, anatomy: 'analytic' } as Measurement['acquisition'];
    const epoch2 = { caseId: 'pulmonary-hypertension-rv', sessionEpoch: 2, anatomy: 'analytic' } as Measurement['acquisition'];
    const oldRvEd = meas('rv-edv', 130, { sourceViewId: 'rv-focused', beatIndex: 3, derived: { areaCm2: 20 }, acquisition: epoch1 });
    const oldRvEs = meas('rv-esv', 70, { sourceViewId: 'rv-focused', beatIndex: 3, derived: { areaCm2: 14 }, acquisition: epoch1 });
    const oldFree = meas(null, 4.2, { label: 'Libre anterior', acquisition: epoch1 });
    const oldInvalid = meas('aortic-root', 3.4, {
      sourceViewId: 'plax',
      acquisition: epoch1,
      technique: { score: 0.3, findings: [{ code: 'phase', level: 'invalid', message: 'fase' }] },
    });
    const currentEdd = meas('lv-edd', 4.8, { sourceViewId: 'plax', acquisition: epoch2 });

    const all = [oldRvEd, oldRvEs, oldFree, oldInvalid, currentEdd];
    const derived = deriveCalculations(all);
    assert.ok(!derived.some((d) => d.id === 'ef-rv' || d.id === 'sv-rv' || d.id === 'rv-fac'));

    const sections = reportSections(all, derived, male, false);
    const ids = sections.flatMap((s) => s.lines.map((l) => l.id));
    assert.deepEqual(ids, ['lv-edd']);
  });
});
