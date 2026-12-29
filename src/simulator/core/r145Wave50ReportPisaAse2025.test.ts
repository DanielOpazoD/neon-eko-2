import assert from 'node:assert/strict';
import { test } from 'node:test';
import { useHudStore, useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { assessDiastolic, mitralAnnularRatio } from '@/clinical/guidelines/diastolicAssessment';
import { rangeFlag } from '@/clinical/guidelines/normalRanges';
import { expectedFindings, scoreImpression } from '@/education/impression';
import { modelDiastolicAssessment } from '@/education/modelInterpretation';
import { buildEducationalReport, deriveCalculations, rightAtrialPressure } from '@/education/report';
import { conclusionLine, reportSections } from '@/education/reportSections';
import { rvAreaStudy } from '@/education/rvVolumeStudy';
import { scoreMeasurements, truthForMeasurement } from '@/education/scoring/scoring';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { summarizeAutoEf } from '@/ui/console/measureContext';
import { stripYForValue, wrapStripX } from '@/ui/display/measurementGeometry';
import { finalizePendingMeasurement, handleMeasurementToolClick } from '@/ui/display/measurementTools';
import { baseInput } from './baseInput';
import { assertMitralColorCalibration } from './mitralColorCalibration.testSupport';
import { SimulatorCore } from './simulatorCore';

function measure(id: string, value: number, extra: Partial<Measurement> = {}): Measurement {
  const spec = getMeasurementSpec(id)!;
  return {
    id, measurementId: id, label: spec.label, value, units: spec.units, kind: spec.kind,
    modality: spec.modalities[0]!, sourceViewId: spec.views[0]!, viewScore: 95,
    geometry: [], frameId: 1, phase: 0, timeS: 0, beatIndex: 1, imageQualityScore: 95,
    userAssisted: false, referenceGuidelineIds: [], createdAt: '', ...extra,
  };
}
const truth = (id: string) => computeGroundTruth(loadCaseById(id));

test('50 · both saved and native RV contours give only EDA, ESA and FAC in the primary report', () => {
  for (const ms of [
    [measure('rv-eda', 20), measure('rv-esa', 13)],
    [measure('rv-edv', 143, { derived: { areaCm2: 20 } }), measure('rv-esv', 75, { derived: { areaCm2: 13 } })],
  ]) {
    const report = buildEducationalReport(ms, null, false);
    const lines = reportSections(ms, report.derived, { sex: 'male' }, false).flatMap(s => s.lines);
    assert.deepEqual(lines.map(l => l.id), ['rv-eda', 'rv-esa', 'rv-fac']);
    assert.deepEqual(lines.map(l => l.value), ['20,00 cm²', '13,00 cm²', '35 %']);
    assert.equal(lines[2]!.flag, 'bajo');
    assert.doesNotMatch(JSON.stringify(report), /FEVD|ef-rv|sv-rv|mL/);
  }
});

test('50 · RV FAC requires a smaller end-systolic area, including for saved contours', () => {
  for (const ms of [
    [measure('rv-eda', 12), measure('rv-esa', 18)],
    [measure('rv-eda', 12), measure('rv-esa', 12)],
    [measure('rv-edv', 100, { derived: { areaCm2: 12 } }), measure('rv-esv', 60, { derived: { areaCm2: 18 } })],
  ]) {
    assert.ok(!deriveCalculations(ms).some(d => d.id === 'rv-fac'));
    const rv = rvAreaStudy(ms);
    assert.equal(rv.pair, null);
    assert.match(rv.note!, /menor/);
    assert.equal(summarizeAutoEf(ms, 'rv-focused', '2d', true).rv.facPct, null);
  }
});

test('50 · RV FAC rejects ES at or after tricuspid opening even for a joint capture', () => {
  const acquisition = { phaseMarks: { tricuspidOpen: 0.45 } } as Measurement['acquisition'];
  const ed = measure('rv-eda', 12, { jointCaptureId: 'rv' });
  const pair = (phase: number) => [ed, measure('rv-esa', 9, { jointCaptureId: 'rv', acquisition, phase })];
  assert.equal(deriveCalculations(pair(0.44)).find(d => d.id === 'rv-fac')?.num, 25);
  for (const phase of [0.45, 0.5]) {
    const ms = pair(phase);
    assert.ok(!deriveCalculations(ms).some(d => d.id === 'rv-fac'));
    const rv = rvAreaStudy(ms);
    assert.equal(rv.pair, null);
    assert.match(rv.note!, /apertura tricuspídea/);
    assert.equal(rv.es?.value, 9);
  }
});

test('50 · reject a noncontracting, different-beat or cross-plane Simpson pair', () => {
  const ed = measure('lv-edv-simpson', 100, { sourceViewId: 'a4c' });
  const es = measure('lv-esv-simpson', 40, { sourceViewId: 'a4c' });
  const ef = (m: Measurement) => deriveCalculations([ed, m]).find(d => d.id === 'ef-simpson')?.num;
  assert.equal(ef(es), 60);
  for (const bad of [{ value: 100 }, { value: 144 }, { sourceViewId: 'a2c' }, { beatIndex: 2 }])
    assert.equal(ef({ ...es, ...bad }), undefined);
});

test('50 · automatic HFrEF systolic minima precede inflow valve opening in the captured beat', () => {
  for (const chamber of ['lv', 'rv'] as const) {
    const input = baseInput();
    const core = new SimulatorCore(loadCaseById('hfref-severe-mr'), input);
    try {
      const viewId = chamber === 'lv' ? 'a4c' : 'rv-focused';
      const aim = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(aim?.kind === 'canonicalControl');
      core.setInput({ ...input, probe: aim.control, settings: { ...input.settings, depthCm: 18, sectorDeg: 95 } });
      for (let i = 0; i < 48; i++) core.step(1 / 30, false);
      const r = core.request({ kind: 'autoChamberVolume', chamber, expectedView: viewId });
      assert.ok(r?.kind === 'autoChamberVolume' && r.result.ok, JSON.stringify(r?.kind === 'autoChamberVolume' && !r.result.ok && r.result));
      const { ed, es } = r.result;
      const marks = es.acquisition.phaseMarks;
      assert.ok(es.phase < (chamber === 'lv' ? marks.mitralOpen : marks.tricuspidOpen!));
      assert.equal(ed.beatIndex, es.beatIndex);
    } finally { core.dispose(); }
  }
});

test('50 · one winning AV CW window supplies the peak, integral and mean gradient', () => {
  const ms = ['a5c', 'a3c'].flatMap((sourceViewId, i) => [
    measure('av-vmax', i ? 3.2 : 4.5, { sourceViewId, beatIndex: i }),
    measure('av-vti', i ? 65 : 95, { sourceViewId, beatIndex: i, derived: { meanGradientMmHg: i ? 23 : 45 } }),
  ]);
  const derived = deriveCalculations(ms);
  const lines = reportSections(ms, derived, null, false).flatMap(s => s.lines);
  assert.equal(lines.find(l => l.id === 'av-vmax')?.value, '4,50 m/s');
  assert.equal(lines.find(l => l.id === 'av-vti')?.value, '95,0 cm');
  assert.equal(derived.find(l => l.id === 'av-mean-gradient')?.num, 45);
  const saved = ms.map(m => m.measurementId === 'av-vti' ? {
    ...m, measurementId: 'av-mean-gradient', value: m.derived!.meanGradientMmHg!, units: 'mmHg', derived: undefined,
  } : m);
  const savedLines = reportSections(saved, deriveCalculations(saved), null, false).flatMap(s => s.lines);
  assert.deepEqual(savedLines.filter(l => l.id === 'av-mean-gradient').map(l => l.value), ['45 mmHg']);
  assert.equal(conclusionLine('as-mild', [], [measure('av-vmax', 2.59)]), 'Estenosis aórtica leve');
});

test('50 · PW aortic attempts stay visible and score as invalid without supplying gradients or AVA', () => {
  const c = loadCaseById('aortic-stenosis-severe');
  const t = computeGroundTruth(c);
  const technique = { score: 0, findings: [{ code: 'modality', level: 'invalid' as const, message: 'Usa CW' }] };
  const pw = [
    measure('av-vmax', 4.5, { modality: 'pw', technique, sourceViewId: 'a5c' }),
    measure('av-vti', 95, { modality: 'pw', technique, sourceViewId: 'a3c', derived: { meanGradientMmHg: 45 } }),
  ];
  const lvot = [measure('lvot-diameter', 2), measure('lvot-vti', 20)];
  const ms = [...lvot, ...pw];
  const derived = deriveCalculations(ms);
  const lines = reportSections(ms, derived, t, false).flatMap(s => s.lines);
  const scores = scoreMeasurements(c, t, ms).rows;
  for (const m of pw) {
    const line = lines.find(l => l.id === m.measurementId);
    assert.equal(line?.modality, 'pw');
    assert.equal(line.technique, 'invalid');
    const score = scores.find(r => r.measurementId === m.measurementId)!;
    assert.equal(score.measured, m.value);
    assert.equal(score.technicallyValid, false);
    assert.equal(score.note, 'Usa CW');
    assert.doesNotMatch(score.comment, /No medida/);
  }
  const aorticIds = ['av-peak-gradient', 'av-mean-gradient', 'ava-continuity', 'velocity-ratio'];
  assert.ok(!derived.some(d => aorticIds.includes(d.id)));
  assert.equal(conclusionLine('as-severe', derived, ms, t), 'Estenosis aórtica severa');
  const ungraded = pw.map(m => ({ ...m, technique: null }));
  assert.ok(!deriveCalculations([...lvot, ...ungraded]).some(d => aorticIds.includes(d.id)));
  const legacyScore = scoreMeasurements(c, t, ungraded).rows.find(r => r.measurementId === 'av-vmax')!;
  assert.equal(legacyScore.technicallyValid, false);
  assert.match(legacyScore.note!, /CW/);

  const mixed = [...ms, measure('av-vmax', 3.2, { beatIndex: 2 })];
  const mixedLines = reportSections(mixed, deriveCalculations(mixed), t, false).flatMap(s => s.lines);
  assert.equal(mixedLines.find(l => l.id === 'av-vmax')?.value, '3,20 m/s');
  assert.ok(!mixedLines.some(l => l.id === 'av-vti'));
});

test('50 · real frozen manual CW mitral trace and LVOT point feed gradients, exclude invalid ratios and preserve exam privacy', () => {
  const old = useSimStore.getState(), oldHud = useHudStore.getState().hud;
  for (const mitral of [true, false]) {
    const c = loadCaseById(mitral ? 'mitral-stenosis-severe' : 'hocm-sam');
    const input = baseInput({ display: { width: 480, height: 380 } });
    const core = new SimulatorCore(c, input);
    try {
      const aim = core.request({ kind: 'canonicalControl', viewId: mitral ? 'a4c' : 'a5c' });
      assert.ok(aim?.kind === 'canonicalControl');
      core.setInput({ ...input, probe: aim.control });
      for (let i = 0; i < 20; i++) core.step(0.05, false);
      const cw = baseInput({ modality: 'cw', display: input.display, probe: aim.control });
      cw.spectral.scaleMps = 4.5;
      if (mitral) {
        const gate = core.request({ kind: 'autoDopplerTarget', target: 'mitral-cw' });
        assert.ok(gate?.kind === 'autoDopplerTarget' && gate.result.ok);
        cw.cursorThetaRad = gate.result.thetaRad;
        cw.gateDepthCm = gate.result.rCm;
        cw.spectral.baselineShiftMps = 1.25;
      } else {
        const plan = core.request({ kind: 'lvotSurvey', view: 'a5c' });
        assert.ok(plan?.kind === 'lvotSurvey');
        cw.probe = plan.aim.control;
        cw.cursorThetaRad = plan.aim.cwGate.thetaRad;
        cw.gateDepthCm = plan.aim.cwGate.depthCm;
        cw.spectral.baselineShiftMps = -2;
        cw.spectral.sweepSpeedMmPerS = 25;
      }
      core.setInput(cw);
      for (let i = 0; i < 47; i++) core.step(0.05, false, { render2d: false });
      core.step(0.05, false);
      core.setInput({ ...cw, frozen: true });
      const hud = core.step(0)!;
      const target = mitral ? 'mitral-mean-gradient' : 'lvot-peak-velocity';
      const r = core.request({ kind: 'autoMeasureStrip', target });
      assert.ok(r?.kind === 'autoMeasureStrip' && r.result.ok);
      const out = r.result;
      assert.ok(out.target === 'mitral-mean-gradient' || out.target === 'lvot-peak-velocity');
      // Use the detected envelope as the click locations. Only the manual tool commits to the store.
      const points = out.target === 'mitral-mean-gradient' ? out.velocitiesMps.map((v, i) => ({
        x: wrapStripX(hud.strip.x + out.x0 + i * out.pixelsPerColumn, hud.strip), y: stripYForValue(v, hud.strip),
      })) : [{ x: out.vmax.xPx, y: stripYForValue(out.vmax.velocityMps, hud.strip) }];
      useSimStore.setState({ caseId: c.id, mode: 'sandbox', modality: 'cw', frozen: true, measurements: [] });
      useSimStore.getState().setActiveMeasurement(mitral ? 'mitral-vti' : 'lvot-peak-velocity');
      const pending = { points: [] };
      for (const point of points) handleMeasurementToolClick(point, 1, hud, pending, () => {});
      if (pending.points.length) assert.ok(finalizePendingMeasurement(hud, pending, () => {}));
      const m = useSimStore.getState().measurements.at(-1)!;
      assert.ok(m && !m.technique?.findings.some(f => f.level === 'invalid'), JSON.stringify(m?.technique));
      const ms = mitral ? [measure('mitral-e', 1), measure('e-prime-septal', 6), m] :
        [measure('lvot-diameter', 2), measure('lvot-vti', 20), measure('av-vti', 70), m];
      const rows = deriveCalculations(ms);
      const gradient = rows.find(d => d.id === (mitral ? 'mitral-mean-gradient' : 'lvot-dynamic-gradient'));
      assert.ok(gradient?.num && gradient.num >= (mitral ? 5 : 30));
      assert.ok(!rows.some(d => ['e-eprime', 'ava-continuity', 'velocity-ratio'].includes(d.id)));
      assert.doesNotMatch(JSON.stringify(deriveCalculations(ms, null, false)), /A[345]C|sinusal|\bFA\b/);
    } finally {
      core.dispose();
      useSimStore.setState(old, true);
      useHudStore.getState().setHud(oldHud);
    }
  }
});

test('50 · console and report share valid annular sites and never divide by zero', () => {
  assert.equal(mitralAnnularRatio(1, 8, 0)?.label, 'E/e′ sept');
  assert.equal(mitralAnnularRatio(1, null, 10)?.label, 'E/e′ lat');
  assert.equal(mitralAnnularRatio(1, 8, 10)?.label, 'E/e′ prom');
  assert.equal(mitralAnnularRatio(1, 8, 10, true), null);
  const rows = deriveCalculations([measure('mitral-e', 1), measure('e-prime-septal', 0), measure('mitral-pht', 50)]);
  assert.ok(!rows.some(d => d.id === 'e-eprime' || d.id === 'mva-pht'));
  assert.doesNotMatch(JSON.stringify(rows), /NaN|Infinity/);
});

test('50 · end-systolic index, RWT, SVi, geometry by sex and antegrade LVOT flow', () => {
  const t = { ...truth('normal-excellent-window'), bsaM2: 2 };
  for (const [edd, sept, pw, expected] of [
    [5, 0.9, 0.9, 'Normal'], [4, 0.9, 1, 'Remodelado concéntrico'],
    [5, 1.5, 1.5, 'HVI concéntrica'], [6, 1.3, 1.1, 'HVI excéntrica'],
  ] as const) {
    const ms = [measure('lv-edd', edd), measure('ivsd', sept), measure('lvpwd', pw),
      measure('lv-esv-simpson', 50), measure('lvot-diameter', 2), measure('lvot-vti', 22, { rrS: 0.8 }),
      measure('ar-pht', 185), measure('mitral-e', 1), measure('cmm-vp', 40)];
    const { derived } = buildEducationalReport(ms, t, false);
    const by = (id: string) => derived.find(d => d.id === id)!;
    assert.equal(by('lv-geometry').value, expected);
    assert.equal(by('lv-rwt').num, 2 * pw / edd);
    assert.equal(by('lv-esv-index').num, 25);
    assert.equal(by('sv-index').num, 11 * Math.PI);
    assert.equal(by('e-vp').num, 2.5);
    for (const id of ['sv-doppler', 'cardiac-output']) {
      assert.match(by(id).label, /anterógrado del TSVI/);
      assert.match(by(id).qualityNote!, /regurgitante aórtico/);
    }
  }
});

test('50 · right-heart and ancillary ranges on both sides of each boundary, including equality', () => {
  for (const [id, cut, low, equal, high] of [
    ['ra-area', 19, 'normal', 'high', 'high'], ['rv-basal', 4.1, 'normal', 'high', 'high'],
    ['tapse', 1.7, 'low', 'low', 'normal'], ['rv-s-prime', 9.5, 'low', 'low', 'normal'],
    ['rv-fac', 35, 'low', 'low', 'normal'], ['tr-vmax', 2.8, 'normal', 'high', 'high'],
    ['rvsp', 34, 'normal', 'normal', 'high'], ['pasp', 34, 'normal', 'normal', 'high'],
    ['rvot-acceleration-time', 105, 'low', 'low', 'normal'], ['e-vp', 2.5, 'normal', 'high', 'high'],
    ['lv-rwt', 0.42, 'normal', 'normal', 'high'], ['sv-index', 35, 'low', 'normal', 'normal'],
  ] as const) {
    assert.deepEqual([-0.01, 0, 0.01].map(offset => rangeFlag(id, 'male', cut + offset)), [low, equal, high], id);
  }
  for (const [sex, low, high] of [['male', 11, 31], ['female', 8, 24]] as const)
    assert.deepEqual([low - 1, low, high, high + 1].map(v => rangeFlag('lv-esv-index', sex, v)),
      ['low', 'normal', 'normal', 'high']);
});

test('50 · sniff, quiet breathing, and a provisional isolated IVC are distinct', () => {
  assert.equal(rightAtrialPressure(2.1, 1.05).rapMmHg, 3);
  assert.equal(rightAtrialPressure(2, 1.6).rapMmHg, 8);
  assert.equal(rightAtrialPressure(2, 1.6, 'quiet').rapMmHg, 3);
  assert.equal(rightAtrialPressure(2.5, 2, 'quiet').rapMmHg, 8);
  assert.equal(rightAtrialPressure(2.5, 2.1, 'quiet').rapMmHg, 15);
  const acquisition = { patient: { respiration: 'free-breathing', headElevationDeg: 0 } } as Measurement['acquisition'];
  const exp = measure('ivc-diameter', 2, { acquisition });
  const isolated = deriveCalculations([exp, measure('tr-vmax', 3)]);
  const provisional = isolated.find(d => d.id === 'rap-ivc')!;
  assert.equal(provisional.value, '8 mmHg');
  assert.match(provisional.qualityNote!, /Falta la captura inspiratoria/);
  assert.ok(!isolated.some(r => r.id === 'rvsp'));
  const rest = deriveCalculations([exp, measure('ivc-diameter-inspiration', 1.6, { acquisition })]);
  const rap = rest.find(d => d.id === 'rap-ivc')!;
  assert.match(rap.inputs, /respiración tranquila/);
  assert.equal(rap.value, '3 mmHg · colapso 20 %');
});

test('50 · ASE 2025 sinus core, age-specific e′, discordant markers and separate AF pathway', () => {
  const sinus = {
    rhythm: 'sinus', ageYears: 62, eMps: 0.84, eOverA: 1.2, septalEPrimeCmps: 5,
    lateralEPrimeCmps: 7, trMps: 2.8, myocardialDisease: true, laSizeReliable: true,
  };
  assert.equal(assessDiastolic(sinus).fillingPressure, 'elevated');
  const discordant = { ...sinus, trMps: 2.5 };
  assert.equal(assessDiastolic(discordant).fillingPressure, 'indeterminate');
  for (const tie of [{ paspMmHg: 35 }, { pulmonaryVeinSd: 0.67 }, { laviMlM2: 35 },
    { laReservoirStrainPct: 18 }, { ivrtMs: 70 }])
    assert.equal(assessDiastolic({ ...discordant, ...tie }).fillingPressure, 'elevated', JSON.stringify(tie));
  assert.equal(assessDiastolic({ ...discordant, pulmonaryVeinSd: 0.68 }).fillingPressure, 'normal');
  assert.equal(mitralAnnularRatio(0.9, 6, null)!.elevated, false);
  assert.equal(mitralAnnularRatio(1.3, null, 10)!.elevated, false);
  const normal = { ...sinus, septalEPrimeCmps: 6, lateralEPrimeCmps: 8, myocardialDisease: false, trMps: 3.77 };
  assert.equal(assessDiastolic({ ...normal, ageYears: 39 }).reducedRelaxation, true);
  assert.equal(assessDiastolic(normal).reducedRelaxation, false);
  assert.equal(assessDiastolic(normal).fillingPressure, 'normal');
  const af = { ...discordant, rhythm: 'atrial-fibrillation', eOverA: null, eMps: 1,
    septalEPrimeCmps: 8, decelerationTimeMs: 190, bmiKgM2: 31 };
  assert.equal(assessDiastolic({ ...af, pulmonaryVeinSd: 0.9 }).fillingPressure, 'elevated');
  assert.equal(assessDiastolic({ ...af, pulmonaryVeinSd: 1 }).fillingPressure, 'indeterminate');
});

test('50 · sinus screening without TR uses E/A and only a reliable LA volume', () => {
  const t = truth('normal-excellent-window');
  const inflow = [measure('mitral-e', 0.8), measure('mitral-a', 0.55),
    measure('e-prime-septal', 11), measure('e-prime-lateral', 14)];
  const la = measure('la-volume', 26.7 * t.bsaM2);
  const synthesis = (ms: Measurement[]) =>
    buildEducationalReport(ms, t, false).derived.find(d => d.id === 'diastolic-assessment')!;
  const normal = synthesis([...inflow, la]);
  assert.equal(normal.value, 'Sin criterios de disfunción · PAI normal');
  assert.equal(normal.fillingPressure, 'normal');
  assert.equal(synthesis(inflow).value, 'Mediciones incompletas');
  assert.equal(synthesis([...inflow.filter(m => m.measurementId !== 'mitral-a'), la]).value, 'Mediciones incompletas');
  const mr = synthesis([...inflow, measure('mr-vena-contracta', 0.55)]);
  assert.equal(mr.fillingPressure, 'normal');
  assert.doesNotMatch(mr.inputs, /IVAI/);
});

test('50 · three positive AF criteria without TR retain elevated LAP and the supporting septal ratio', () => {
  const t = computeGroundTruth(makeAfTestCase());
  const ms = [measure('mitral-e', 1.2), measure('e-prime-septal', 8), measure('mitral-dt', 140)];
  const { derived } = buildEducationalReport(ms, t, false);
  const d = derived.find(row => row.id === 'diastolic-assessment')!;
  assert.equal(d.value, 'PAI elevada');
  assert.equal(d.fillingPressure, 'elevated');
  assert.equal(conclusionLine('filling-pressure-elevated', derived, ms, t),
    'Presión de llenado izquierda elevada (E/e′ septal 15,0)');
  const partial = buildEducationalReport(ms.slice(0, 2), t, false).derived;
  assert.equal(partial.find(row => row.id === 'diastolic-assessment')?.value, 'Mediciones incompletas');
  const normal = [measure('mitral-e', 0.8), measure('e-prime-septal', 10), measure('mitral-dt', 190), measure('tr-vmax', 2.5)];
  assert.equal(buildEducationalReport(normal, t, false).derived.find(row => row.id === 'diastolic-assessment')?.value, 'PAI normal');
});

test('50 · severe primary MR exclusion requires preserved EF in both the model and conclusions', () => {
  const mvp = truth('mvp-primary-mr');
  const withEf = (efPct: number) => ({ ...mvp, lv: { ...mvp.lv, efPct } });
  const line = (efPct: number) => conclusionLine('filling-pressure-elevated', [], [measure('tr-vmax', 3.2)], withEf(efPct));
  assert.equal(modelDiastolicAssessment(withEf(50)).exclusion, 'IM primaria severa');
  assert.equal(modelDiastolicAssessment(withEf(49)).exclusion, null);
  assert.doesNotMatch(line(50), /IT /);
  assert.match(line(49), /IT 3,20 m\/s/);
});

test('50 · model exclusions, learner-only practice synthesis and blind report', () => {
  const learner = [measure('mitral-e', 1), measure('mitral-a', 0.4), measure('e-prime-septal', 4),
    measure('e-prime-lateral', 5), measure('tr-vmax', 3)];
  const synthesis = (id: string, blind = false, captures = learner) =>
    buildEducationalReport(captures, truth(id), blind).derived.find(d => d.id === 'diastolic-assessment');
  for (const id of ['mitral-stenosis-severe', 'mvp-primary-mr', 'pulmonary-hypertension-rv']) {
    const t = truth(id);
    const d = modelDiastolicAssessment(t);
    assert.equal(d.fillingPressure, 'not-assessed', id);
    assert.deepEqual(d.pressureEvidence, []);
    assert.ok(!expectedFindings(t).some(s => s.startsWith('filling-pressure-')));
    assert.equal(synthesis(id)!.value, 'Algoritmo no aplicable');
    assert.equal(synthesis(id, true), undefined);
    assert.equal(conclusionLine('filling-pressure-elevated', [], [measure('tr-vmax', 3.77)], t),
      'Presión de llenado izquierda elevada');
  }
  const id = 'normal-excellent-window';
  assert.equal(synthesis(id)!.value, 'Disfunción diastólica grado 3 · PAI elevada');
  assert.equal(synthesis(id, true), undefined);
  const invalid = { ...learner[4]!, technique: { score: 0, findings: [
    { code: 'view' as const, level: 'invalid' as const, message: 'Vista no válida.' },
  ] } };
  assert.doesNotMatch(synthesis(id, false, [...learner.slice(0, 4), invalid])!.value, /elevada/);
  const expected = expectedFindings(truth('hocm-sam'));
  assert.ok(expected.includes('asymmetric-septal-hypertrophy'));
  assert.ok(expected.includes('filling-pressure-elevated'));
  assert.match(loadCaseById('hocm-sam').impressionTruth.join(' '), /presiones de llenado elevadas/);
  assert.equal(scoreImpression([...expected, 'lvh'], expected).score, 100);
});

test('50 · bounded systolic EROA, integrated severe MR and phase-matched PISA scoring', () => {
  for (const id of ['mvp-primary-mr', 'hfref-severe-mr', 'hocm-sam']) {
    const c = loadCaseById(id);
    const { tables: t } = buildCaseModels(c, REST_PATIENT);
    const gt = computeGroundTruth(c, t);
    const mr = gt.regurgitation.mr!;
    for (const [i, v] of t.mrVelocityMps.entries()) {
      if (v > 0) assert.ok(t.mrFlowMlps[i]! / (100 * v) <= mr.eroaCm2 + 1e-6, id + ' bin ' + i);
    }
    const phase = (t.timings.ejectionStartS + t.timings.ejectionEndS) / (2 * t.rrS);
    const q = sampleTable(t.mrFlowMlps, phase);
    const area = q / (100 * sampleTable(t.mrVelocityMps, phase));
    if (id !== 'hocm-sam') {
      assert.ok(mr.regurgitantVolumeMl >= (id === 'mvp-primary-mr' ? 60 : 45));
      assert.ok(area >= (id === 'mvp-primary-mr' ? 0.4 : 0.3));
      assert.ok(expectedFindings(gt).includes('mr-severe'));
      continue;
    }
    const radius = Math.sqrt(q / (2 * Math.PI * 40));
    const m = measure('mr-pisa-radius', radius, { phase, derived: { aliasingVelocityMps: 0.4 } });
    assert.ok(Math.abs(radius - 0.358) < 0.01);
    assert.ok(Math.abs(truthForMeasurement('mr-pisa-radius', m, gt)!.value - radius) < 1e-12);
    const requiredMeasurements = [{ measurementId: 'mr-pisa-radius', tolerancePct: 10 }];
    assert.equal(scoreMeasurements({ ...c, requiredMeasurements }, gt, [m]).rows[0]!.points, 100);
  }
  const rows = deriveCalculations([measure('mr-pisa-radius', 1), measure('mr-vmax', 5), measure('mr-vti', 130)]);
  const rvol = rows.find(d => d.id === 'mr-rvol-pisa')!;
  assert.ok(Math.abs(rvol.num! - 2 * Math.PI * 0.4 / 5 * 130) < 1e-6);
  assert.match(rvol.qualityNote!, /180°.*no holosistólica/);
  const low = deriveCalculations([measure('lvot-diameter', 2), measure('lvot-vti', 12),
    measure('mr-pisa-radius', 0.8), measure('mr-vmax', 5), measure('mr-vti', 150)], 2);
  assert.match(conclusionLine('mr-severe', low, [], truth('hfref-severe-mr')), /VR 48 mL/);
  assert.doesNotMatch(conclusionLine('mr-severe', low, [], null), /VR 48 mL/);
});

test('50 · rendered VC, canonical neck visibility, beam-parallel PLAX PISA and deferred Color parity',
  assertMitralColorCalibration);
