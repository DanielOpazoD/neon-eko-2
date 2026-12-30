import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { CaptureBar } from '@/ui/display/CaptureBar';
import { buildEducationalReport, deriveCalculations } from '@/education/report';
import { rvVolumeStudy } from '@/education/rvVolumeStudy';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type {
  AutoChamberFrameSnapshot,
  AutoChamberVolumeSuccess,
} from '@/simulator/measurements/autoVolume';
import { MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { commitAutoChamberVolume } from '@/ui/display/autoMeasurementRunners';
import type { SimOutput } from '@/simulator/core/protocol';
import {
  captureModalityCheck,
  computeQuickStudySteps,
  contextualSpecs,
  frozenImageSpecs,
  isFreeToolCompatible,
  isTimeInCineWindow,
  MEASURE_CHAINS,
  measuredOnImage,
  nextChainSpecId,
  phaseTag,
  showsMeasureAtSample,
  specsForView,
  summarizeAutoEf,
} from './measureContext';

/** A quick-study step by id, so adding a pillar does not re-index every assertion. */
function quickStep(measurements: Measurement[], id: string) {
  return computeQuickStudySteps(measurements, null).steps.find((st) => st.id === id)!;
}

function makeSimp(
  measurementId: 'lv-edv-simpson' | 'lv-esv-simpson' | 'rv-edv' | 'rv-esv',
  viewId: string,
  value: number,
  frameId: number,
  areaCm2?: number,
): Measurement {
  // Simple symmetric LV/RV contour around a 7 cm long axis so biplaneVolume() computes real discs.
  const pxPerCm = 20;
  const contour = [
    { x: 160, y: 200 },
    { x: 150, y: 150 },
    { x: 160, y: 100 },
    { x: 190, y: 60 },
    { x: 220, y: 100 },
    { x: 230, y: 150 },
    { x: 220, y: 200 },
  ];
  return {
    id: `${measurementId}-${viewId}-${frameId}`,
    kind: 'volume',
    measurementId,
    technique: null,
    label: measurementId,
    value,
    units: 'mL',
    modality: '2d',
    sourceViewId: viewId,
    viewScore: 92,
    frameId,
    phase: measurementId.includes('edv') ? 0 : 0.42,
    timeS: 1,
    // Give the ES outline a smaller width. Identical ED/ES contours are not a valid biplane pair.
    geometry: measurementId === 'lv-esv-simpson'
      ? contour.map(p => ({ x: 190 + (p.x - 190) * 0.6, y: p.y }))
      : contour,
    captureSector: {
      apexX: 200,
      apexY: 10,
      pxPerCm,
      depthCm: 16,
      sectorRad: 1.4,
      width: 400,
      height: 360,
      invertLR: false,
    },
    derived: areaCm2 !== undefined ? { areaCm2 } : undefined,
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
  };
}

describe('measurement context & compatibility helpers', () => {
  it('detects modality compatibility for protocol specs and free tools with 1-click switch targets', () => {
    const lvotVti = MEASUREMENT_SPECS.find((m) => m.id === 'lvot-vti')!;
    const lvEdd = MEASUREMENT_SPECS.find((m) => m.id === 'lv-edd')!;

    assert.deepEqual(captureModalityCheck(lvotVti, 'auto-vti', '2d'), {
      ok: false,
      suggestedModality: 'pw',
    });
    assert.deepEqual(captureModalityCheck(lvotVti, 'auto-vti', 'pw'), {
      ok: true,
      suggestedModality: null,
    });
    assert.deepEqual(captureModalityCheck(lvEdd, 'caliper', '2d'), {
      ok: true,
      suggestedModality: null,
    });
    assert.deepEqual(captureModalityCheck(undefined, 'velocity', '2d'), {
      ok: false,
      suggestedModality: 'pw',
    });
    assert.deepEqual(captureModalityCheck(undefined, 'tapse', '2d'), {
      ok: false,
      suggestedModality: 'm-mode',
    });
    assert.equal(isFreeToolCompatible('caliper', '2d'), true);
    assert.equal(isFreeToolCompatible('caliper', 'color'), true);
    assert.equal(isFreeToolCompatible('caliper', 'm-mode'), true);
    assert.equal(isFreeToolCompatible('caliper', 'cmm'), true);
    assert.equal(isFreeToolCompatible('caliper', 'pw'), false);
    assert.equal(isFreeToolCompatible('caliper', 'cw'), false);
    assert.equal(isFreeToolCompatible('caliper', 'tdi'), false);
    assert.equal(isFreeToolCompatible('simpson', '2d'), true);
    assert.equal(isFreeToolCompatible('simpson', 'color'), true);
    assert.equal(isFreeToolCompatible('simpson', 'm-mode'), false);
    assert.equal(isFreeToolCompatible('simpson', 'cmm'), false);
    assert.deepEqual(captureModalityCheck(undefined, 'caliper', 'm-mode'), {
      ok: true,
      suggestedModality: null,
    });
    assert.deepEqual(captureModalityCheck(undefined, 'caliper', 'cmm'), {
      ok: true,
      suggestedModality: null,
    });
    assert.equal(isFreeToolCompatible('velocity', 'cw'), true);
    assert.equal(isFreeToolCompatible('velocity', '2d'), false);
    assert.equal(isFreeToolCompatible('tapse', 'm-mode'), true);
    assert.equal(isFreeToolCompatible('time', 'pw'), true);
    assert.equal(isFreeToolCompatible('time', '2d'), false);
  });

  it('shows «Caliper (modo M)» in CaptureBar for M-mode and CMM without blocking with a 2D switch prompt', () => {
    const staged = <T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void) => {
      const initial = store.getInitialState();
      const saved: Partial<T> = {};
      for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
      Object.assign(initial, patch);
      try {
        run();
      } finally {
        Object.assign(initial, saved);
      }
    };
    for (const mode of ['sandbox', 'exam'] as const) {
      for (const modality of ['m-mode', 'cmm'] as const) {
        staged(
          useSimStore,
          { mode, examFinished: false, modality, frozen: true, activeTool: 'caliper', activeMeasurementId: null },
          () => {
            const html = renderToStaticMarkup(createElement(CaptureBar));
            assert.match(html, /Caliper \(modo M\)/, `${mode}/${modality} shows Caliper (modo M)`);
            assert.doesNotMatch(html, /Cambia a 2D/, `${mode}/${modality} must not demand switching to 2D`);
            assert.match(html, /en el modo M/, `${mode}/${modality} prompts to click on M-mode`);
          },
        );
      }
    }
    staged(
      useSimStore,
      { mode: 'sandbox', modality: '2d', frozen: true, activeTool: 'caliper', activeMeasurementId: null },
      () => {
        assert.match(renderToStaticMarkup(createElement(CaptureBar)), /Caliper \(2D\)/);
      },
    );
  });

  it('orders view-matched measurements with active-modality specs first and required specs prioritized', () => {
    const plax2d = specsForView('plax', '2d', ['lv-edd', 'lvot-diameter']);
    assert.ok(plax2d.length >= 6);
    assert.ok(plax2d.every((s) => s.views.includes('plax')));
    // Required 2D specs come ahead of non-required 2D specs, and Color-only specs (VC IM) go after 2D specs.
    const idxEdd = plax2d.findIndex((s) => s.id === 'lv-edd');
    const idxRoot = plax2d.findIndex((s) => s.id === 'aortic-root');
    const idxVc = plax2d.findIndex((s) => s.id === 'mr-vena-contracta');
    assert.ok(idxEdd < idxRoot, 'required 2D PLAX spec precedes optional 2D spec');
    assert.ok(idxRoot < idxVc, '2D specs precede Color-only spec while in 2D');

    // Switching to Color promotes Color specs in PLAX to the top.
    const plaxColor = specsForView('plax', 'color', ['lv-edd']);
    assert.equal(plaxColor[0]!.modalities.includes('color'), true);
  });

  it('offers the colour M-mode Vp on A4C, first while in colour M-mode, armed with the two-click M-mode tool', () => {
    const vp = MEASUREMENT_SPECS.find((m) => m.id === 'cmm-vp')!;
    assert.ok(vp, 'Vp is in the protocol');
    assert.equal(vp.tool, 'tapse');
    assert.equal(vp.kind, 'velocity');
    assert.equal(vp.units, 'cm/s');
    assert.equal(vp.group, 'diastole');
    assert.deepEqual(vp.modalities, ['cmm']);
    assert.equal(specsForView('a4c', 'cmm', [])[0]!.id, 'cmm-vp');
    assert.equal(specsForView('plax', 'cmm', []).some((s) => s.id === 'cmm-vp'), false);
    // from Color (where «Abrir Modo M Color» sits) or plain M-mode, one click switches to colour M-mode
    for (const from of ['color', 'm-mode'] as const)
      assert.deepEqual(captureModalityCheck(vp, 'tapse', from), { ok: false, suggestedModality: 'cmm' });
    assert.deepEqual(captureModalityCheck(vp, 'tapse', 'cmm'), { ok: true, suggestedModality: null });
  });

  it('tracks Auto-FE single-plane -> biplane progression, RV FAC, and hides view readiness in exam mode', () => {
    const a4cOnly = [
      makeSimp('lv-edv-simpson', 'a4c', 122, 10),
      makeSimp('lv-esv-simpson', 'a4c', 45, 22),
      makeSimp('rv-edv', 'rv-focused', 115, 30, 17.2),
      makeSimp('rv-esv', 'rv-focused', 36, 42, 7.9),
    ];
    const s1 = summarizeAutoEf(a4cOnly, 'a4c', '2d', true);
    assert.equal(s1.is2dReady, true);
    assert.equal(s1.lv.a4cDone, true);
    assert.equal(s1.lv.a2cDone, false);
    assert.equal(s1.lv.biplane, false);
    assert.equal(s1.lv.viewReady, true);
    assert.equal(s1.lv.edFrameId, 10);
    assert.equal(s1.lv.esFrameId, 22);
    assert.ok(Math.abs((s1.lv.efPct ?? 0) - 63.1) < 0.5);
    assert.equal(s1.rv.hasResult, true);
    assert.ok((s1.rv.facPct ?? 0) > 50 && (s1.rv.facPct ?? 0) < 58);

    // Adding A2C upgrades automatically to biplane and exposes explicit A4C vs A2C breakdown.
    const withA2c = [
      ...a4cOnly,
      makeSimp('lv-edv-simpson', 'a2c', 118, 50),
      makeSimp('lv-esv-simpson', 'a2c', 44, 62),
    ];
    const sBi = summarizeAutoEf(withA2c, 'plax', '2d', true);
    assert.equal(sBi.lv.a4cDone, true);
    assert.equal(sBi.lv.a2cDone, true);
    assert.equal(sBi.lv.biplane, true);
    assert.equal(sBi.lv.viewReady, false);
    assert.equal(sBi.lv.a4c?.edvMl, 122);
    assert.equal(sBi.lv.a4c?.esvMl, 45);
    assert.equal(sBi.lv.a2c?.edvMl, 118);
    assert.equal(sBi.lv.a2c?.esvMl, 44);
    assert.equal(sBi.lv.lengthMismatch, false);

    // Foreshortened A2C contour (>10% shorter long axis) triggers ASE lengthMismatch alert.
    const shortA2cEd = makeSimp('lv-edv-simpson', 'a2c', 90, 70);
    shortA2cEd.geometry = [
      { x: 160, y: 200 },
      { x: 155, y: 170 },
      { x: 165, y: 140 },
      { x: 190, y: 110 },
      { x: 215, y: 140 },
      { x: 225, y: 170 },
      { x: 220, y: 200 },
    ];
    const sShort = summarizeAutoEf(
      [...a4cOnly, shortA2cEd, makeSimp('lv-esv-simpson', 'a2c', 36, 75)],
      'a2c',
      '2d',
      true,
    );
    assert.equal(sShort.lv.lengthMismatch, true);

    // In exam mode (`showViewFeedback = false`), view readiness stays strictly null.
    const sExam = summarizeAutoEf(withA2c, 'a4c', '2d', false);
    assert.equal(sExam.lv.viewReady, null);
    assert.equal(sExam.rv.viewReady, null);
    assert.equal(sExam.plax.viewReady, null);
    assert.equal(sExam.la.viewReady, null);
    assert.equal(sExam.ivc.viewReady, null);
  });

  it('uses a complete apical pair for Simpson across the console, worksheet and report', () => {
    const ed4 = makeSimp('lv-edv-simpson', 'a4c', 120, 10);
    const es4 = makeSimp('lv-esv-simpson', 'a4c', 45, 20);
    const ed2 = makeSimp('lv-edv-simpson', 'a2c', 90, 30);
    const es2 = makeSimp('lv-esv-simpson', 'a2c', 30, 40);
    for (const mixed of [[ed4, es2], [ed2, es4], [es4, ed2]]) {
      const panel = summarizeAutoEf(mixed, 'a4c', '2d', true);
      assert.equal(panel.lv.efPct, null);
      assert.equal(panel.lv.svMl, null);
      assert.equal(panel.lv.needsPair, true);
      const report = buildEducationalReport(mixed, null, false);
      assert.equal(report.rows.length, 2);
      assert.deepEqual(report.derived, []);
      assert.equal(computeQuickStudySteps(mixed, null).steps[1]!.detail, '0/2');
    }
    const partial = [ed4, es4, ed2];
    const panel = summarizeAutoEf(partial, 'a2c', '2d', true);
    assert.equal(panel.lv.efPct, 62.5);
    assert.equal(panel.lv.svMl, 75);
    assert.equal(panel.lv.edFrameId, ed4.frameId);
    assert.equal(panel.lv.esFrameId, es4.frameId);
    assert.equal(panel.lv.singleView, 'a4c');
    const row = deriveCalculations(partial).find(r => r.id === 'ef-simpson')!;
    assert.match(row.label, /monoplano A4C/);
    assert.equal(row.value, '63 %');
    assert.ok(deriveCalculations(partial).some(r => r.id === 'lv-edv-biplane'));
    assert.ok(!deriveCalculations(partial).some(r => r.id === 'ef-biplane'));
    const complete = [...partial, es2];
    assert.ok(deriveCalculations(complete).some(r => r.id === 'ef-biplane'));
    assert.ok(deriveCalculations(complete).some(r => r.id === 'sv-biplane'));
    assert.equal(summarizeAutoEf([ed2, es2, ed4], 'a4c', '2d', true).lv.singleView, 'a2c');
    const historical = complete.map(m => ({ ...m, captureSector: undefined }));
    assert.equal(summarizeAutoEf(historical, null, '2d', true).lv.singleView, 'a2c');
    assert.ok(!deriveCalculations(historical).some(r => r.id === 'ef-biplane'));
    assert.deepEqual(deriveCalculations(historical.map(m => ({ ...m, sourceViewId: null }))), []);
  });

  it('locates an isolated end-systolic axis discrepancy, keeps the measured volumes and respects the blind exam', () => {
    const measurements = [
      makeSimp('lv-edv-simpson', 'a4c', 120, 10), makeSimp('lv-esv-simpson', 'a4c', 45, 20),
      makeSimp('lv-edv-simpson', 'a2c', 118, 30), makeSimp('lv-esv-simpson', 'a2c', 42, 40),
    ];
    const short = { ...measurements[3]!, geometry: measurements[3]!.geometry.map(p => ({ x: p.x, y: 200 + 0.65 * (p.y - 200) })) };
    const ms = [...measurements, short];
    const lv = summarizeAutoEf(ms, 'a2c', '2d', true).lv;
    assert.ok(lv.biplane);
    assert.equal(lv.axisNotes.length, 1);
    assert.match(lv.axisNotes[0]!, /telesístole.*7,0 cm en A4C.*4,5 cm en A2C.*ápex en A2C/);
    const report = buildEducationalReport(ms, null, false);
    assert.deepEqual(report.derived.flatMap(r => r.qualityNote ?? []), lv.axisNotes);
    const exam = buildEducationalReport(ms, null, true);
    assert.ok(exam.derived.some(r => r.id === 'ef-biplane'));
    assert.doesNotMatch(JSON.stringify(exam.derived), /A[24]C|Revisa el ápex/);
    assert.deepEqual(summarizeAutoEf(ms, null, '2d', false).lv.axisNotes, []);
    assert.deepEqual(summarizeAutoEf(measurements, 'a2c', '2d', true).lv.axisNotes, []);
    const latestUnscaled = [...ms, { ...short, captureSector: undefined }];
    assert.equal(summarizeAutoEf(latestUnscaled, 'a2c', '2d', true).lv.biplane, false);
  });

  it('flags a recorded probe move within one apical pair even when the axes agree', () => {
    const base = baseInput();
    const acquisition = {
      ...base, modelVersion: 1, tablesVersion: 1, stripAcquisitionId: null, colorTimeS: null,
      phaseMarks: { ejectionStart: 0.08, ejectionEnd: 0.4, endSystole: 0.4,
        mitralOpen: 0.45, eEnd: 0.63, aStart: 0.84, aEnd: 0.96, hasAWave: true },
    };
    const ed = { ...makeSimp('lv-edv-simpson', 'a4c', 120, 1), acquisition };
    const es = { ...makeSimp('lv-esv-simpson', 'a4c', 45, 2), acquisition: {
      ...acquisition, probe: { ...base.probe, v: base.probe.v + 2.2, tiltDeg: base.probe.tiltDeg - 14 },
    } };
    const other = [makeSimp('lv-edv-simpson', 'a2c', 118, 3), makeSimp('lv-esv-simpson', 'a2c', 42, 4)];
    for (const study of [[ed, es], [ed, es, ...other]]) {
      const lv = summarizeAutoEf(study, 'a4c', '2d', true).lv;
      assert.equal(lv.lengthMismatch, false);
      assert.match(lv.poseNote!, /sonda.*telediástole.*telesístole en A4C/);
      assert.equal(lv.a4c, null);
      assert.equal(lv.biplane, false);
      assert.equal(lv.singleView, study.length === 2 ? null : 'a2c');
      assert.deepEqual(deriveCalculations(study).flatMap(r => r.qualityNote ?? []), [lv.poseNote]);
      assert.ok(!JSON.stringify(buildEducationalReport(study, null, true)).includes(lv.poseNote!));
    }
    const recovered = { ...es, acquisition: {
      ...acquisition, settings: { ...base.settings, depthCm: 18 }, probe: { ...base.probe, v: base.probe.v + 0.05 },
    } };
    assert.equal(summarizeAutoEf([ed, es, ...other, recovered], 'a4c', '2d', true).lv.poseNote, undefined);
    const atDial = (m: Measurement, rotationDeg: number) => ({
      ...m, acquisition: { ...acquisition, probe: { ...base.probe, rotationDeg } },
    });
    assert.equal(summarizeAutoEf([atDial(ed, 179), atDial(es, -179)], 'a4c', '2d', true).lv.poseNote, undefined);
  });

  it('summarizes IVC expiratory/inspiratory collapse, ASE RAP (3 vs 15 mmHg), and RV basal diameter', () => {
    const mkIvc = (id: 'ivc-diameter' | 'ivc-diameter-inspiration', value: number, frameId: number): Measurement => ({
      ...makeSimp('rv-edv', 'subcostal-ivc', value, frameId),
      kind: 'linear',
      measurementId: id,
      units: 'cm',
      geometry: [
        { x: 100, y: 120 },
        { x: 100, y: 155 },
      ],
    });
    const mkRvBasal = (value: number, frameId: number): Measurement => ({
      ...makeSimp('rv-edv', 'rv-focused', value, frameId),
      kind: 'linear',
      measurementId: 'rv-basal',
      units: 'cm',
      geometry: [
        { x: 120, y: 160 },
        { x: 200, y: 160 },
      ],
    });

    // Normal collapsible IVC (1.7 cm -> 0.5 cm = 71% collapse => RAP 3 mmHg) + RV basal 3.5 cm
    const sNorm = summarizeAutoEf(
      [mkIvc('ivc-diameter', 1.7, 10), mkIvc('ivc-diameter-inspiration', 0.5, 20), mkRvBasal(3.5, 30)],
      'subcostal-ivc',
      '2d',
      true,
    );
    assert.equal(sNorm.ivc.viewReady, true);
    assert.equal(sNorm.ivc.hasResult, true);
    assert.equal(sNorm.ivc.rapMmHg, 3);
    assert.ok((sNorm.ivc.collapsePct ?? 0) > 65);
    assert.equal(sNorm.rv.basalCm, 3.5);
    assert.equal(sNorm.rv.hasResult, true);

    // Dilated plethoric IVC (2.5 cm -> 2.1 cm = 16% collapse => RAP 15 mmHg)
    const sHigh = summarizeAutoEf(
      [mkIvc('ivc-diameter', 2.5, 40), mkIvc('ivc-diameter-inspiration', 2.1, 50)],
      'subcostal-ivc',
      '2d',
      true,
    );
    assert.equal(sHigh.ivc.rapMmHg, 15);
    assert.ok((sHigh.ivc.collapsePct ?? 0) < 25);

    // Exam privacy hides IVC view readiness
    const sExam = summarizeAutoEf([mkIvc('ivc-diameter', 1.7, 10)], 'subcostal-ivc', '2d', false);
    assert.equal(sExam.ivc.viewReady, null);

    // Trailing invalid IVC caliper must be ignored so console collapse % matches measuredRightAtrialPressure (RAP)
    const invalidInsp: Measurement = {
      ...mkIvc('ivc-diameter-inspiration', 1.65, 25),
      technique: { score: 0.3, findings: [{ code: 'view', level: 'invalid', message: 'Vista no válida.' }] },
    };
    const sAfterInvalid = summarizeAutoEf(
      [mkIvc('ivc-diameter', 1.7, 10), mkIvc('ivc-diameter-inspiration', 0.5, 20), invalidInsp],
      'subcostal-ivc',
      '2d',
      true,
    );
    assert.equal(sAfterInvalid.ivc.rapMmHg, 3);
    assert.equal(sAfterInvalid.ivc.expCm, 1.7);
    assert.equal(sAfterInvalid.ivc.inspCm, 0.5);
    assert.ok(
      Math.abs((sAfterInvalid.ivc.collapsePct ?? 0) - (1 - 0.5 / 1.7) * 100) < 1e-6,
      `Expected ~70.6% collapse from valid pair, got ${sAfterInvalid.ivc.collapsePct}`,
    );

    // Only invalid IVC calipers yield no IVC summary
    const sOnlyInvalid = summarizeAutoEf([invalidInsp], 'subcostal-ivc', '2d', true);
    assert.equal(sOnlyInvalid.ivc.hasResult, false);
    assert.equal(sOnlyInvalid.ivc.inspCm, null);
    assert.equal(sOnlyInvalid.ivc.collapsePct, null);
    assert.equal(sOnlyInvalid.ivc.rapMmHg, null);
  });

  it('summarizes PLAX linear dimensions (with Devereux mass/RWT/FS) and LA monoplane/biplane progression', () => {
    const mkLin = (
      id: string,
      value: number,
      frameId: number,
      phase: number,
    ): Measurement => ({
      ...makeSimp('lv-edv-simpson', 'plax', value, frameId),
      kind: 'linear',
      measurementId: id,
      units: 'cm',
      phase,
      geometry: [
        { x: 120, y: 120 },
        { x: 120, y: 200 },
      ],
    });
    const mkLa = (view: 'a4c' | 'a2c', val: number, frameId: number, lenPx = 100): Measurement => ({
      ...makeSimp('lv-esv-simpson', view, val, frameId),
      measurementId: 'la-volume',
      geometry: [
        { x: 170, y: 200 },
        { x: 165, y: 200 + lenPx * 0.5 },
        { x: 190, y: 200 + lenPx },
        { x: 215, y: 200 + lenPx * 0.5 },
        { x: 210, y: 200 },
      ],
      derived: { areaCm2: 18.5, longAxisCm: lenPx / 20 },
    });

    const ms = [
      mkLin('ivsd', 1.0, 11, 0),
      mkLin('lv-edd', 4.8, 11, 0),
      mkLin('lvpwd', 0.9, 11, 0),
      mkLin('lvot-diameter', 2.1, 15, 0.2),
      mkLin('lv-esd', 3.1, 19, 0.42),
      mkLin('aortic-root', 3.2, 11, 0),
      mkLin('la-ap', 3.6, 19, 0.42),
      mkLa('a4c', 52, 25, 100),
    ];
    const sPlax = summarizeAutoEf(ms, 'plax', '2d', true);
    assert.equal(sPlax.plax.viewReady, true);
    assert.equal(sPlax.plax.hasResult, true);
    assert.equal(sPlax.plax.lvEddCm, 4.8);
    assert.equal(sPlax.plax.lvotCm, 2.1);
    assert.equal(sPlax.plax.edFrameId, 11);
    assert.equal(sPlax.plax.midSysFrameId, 15);
    const afterWithholding = summarizeAutoEf([
      {...mkLin('lvot-diameter', 1.45, 15, 0.2), lvotDiameterPlane:'single', createdAt:'2026-01-01T01:00:00Z'},
      {...mkLin('lv-edd', 4.8, 90, 0), userAssisted:true, createdAt:'2026-01-01T01:01:00Z'},
    ], 'plax', '2d', true);
    assert.equal(afterWithholding.plax.lvotCm, null);
    assert.equal(afterWithholding.plax.midSysFrameId, null);
    assert.equal(sPlax.plax.esFrameId, 19);
    assert.ok((sPlax.plax.massG ?? 0) > 140 && (sPlax.plax.massG ?? 0) < 170);
    assert.ok(Math.abs((sPlax.plax.rwt ?? 0) - 0.375) < 0.005);
    assert.ok(Math.abs((sPlax.plax.fsPct ?? 0) - 35.4) < 0.5);

    // Monoplane LA before A2C
    assert.equal(sPlax.la.hasResult, true);
    assert.equal(sPlax.la.a4cDone, true);
    assert.equal(sPlax.la.a2cDone, false);
    assert.equal(sPlax.la.biplane, false);
    assert.equal(sPlax.la.volumeMl, 52);

    const oldClipped = { ...mkLa('a2c', 32, 34), userAssisted: true,
      technique: { score: 0.4, findings: [{ code: 'depth', level: 'invalid' as const, message: 'Techo recortado' }] } };
    const oldPanel = summarizeAutoEf([...ms, oldClipped], 'a2c', '2d', true);
    assert.equal(oldPanel.la.biplane, false);
    assert.equal(oldPanel.la.a2cDone, false);
    assert.equal(oldPanel.la.volumeMl, 52);
    assert(!deriveCalculations([oldClipped], 1.9).some(r => r.id === 'la-volume-index'));

    // Add A2C LA with matching length -> biplane LA
    const sLaBi = summarizeAutoEf([...ms, mkLa('a2c', 48, 35, 104)], 'a2c', '2d', true);
    assert.equal(sLaBi.la.viewReady, true);
    assert.equal(sLaBi.la.biplane, true);
    assert.equal(sLaBi.la.a4cDone, true);
    assert.equal(sLaBi.la.a2cDone, true);
    assert.equal(sLaBi.la.lengthMismatch, false);

    // Add foreshortened A2C LA (>0.5 cm shorter -> ASE lengthMismatch warning)
    const sLaShort = summarizeAutoEf([...ms, mkLa('a2c', 40, 40, 80)], 'a2c', '2d', true);
    assert.equal(sLaShort.la.lengthMismatch, true);
  });

  it('formats phase tags concisely in Spanish and checks rolling cine window membership', () => {
    assert.equal(phaseTag('ed'), 'TD');
    assert.equal(phaseTag('es'), 'TS');
    assert.equal(phaseTag('mid-systole'), 'Mesosíst.');
    assert.equal(phaseTag('diastole'), 'Diástole');
    assert.equal(phaseTag('any'), null);
    assert.equal(isTimeInCineWindow(10.5, { startS: 9.0, endS: 12.0 }), true);
    assert.equal(isTimeInCineWindow(7.2, { startS: 9.0, endS: 12.0 }), false);
    assert.equal(isTimeInCineWindow(null, { startS: 9.0, endS: 12.0 }), false);
  });

  it('derives the 5-step Quick Study clinical checklist purely from measurements', () => {
    const empty = computeQuickStudySteps([], 'plax');
    assert.equal(empty.completedCount, 0);
    assert.deepEqual(empty.steps.map((st) => st.id), ['plax', 'lv-ef', 'diastole', 'lvot', 'rv']);
    assert.deepEqual(empty.steps.map((st) => st.label), ['1. PLAX', '2. VI FE', '3. E/e′', '4. TSVI', '5. VD']);
    assert.equal(empty.steps[0]!.active, true);
    assert.equal(empty.steps[1]!.targetViewId, 'a4c');
    assert.equal(empty.steps[2]!.status, 'pending');
    assert.equal(empty.steps[2]!.targetViewId, 'a4c');

    // PLAX is done with the LV linear set the report needs (LV mass, RWT, FS); a lone DTDVI is 1/4
    const plaxLinear = (measurementId: string, value: number, frameId: number): Measurement => ({
      ...makeSimp('lv-edv-simpson', 'plax', value, frameId), kind: 'linear', measurementId, units: 'cm',
    });
    const lvidd = plaxLinear('lv-edd', 4.8, 1);
    const onlyLvidd = quickStep([lvidd], 'plax');
    assert.equal(onlyLvidd.status, 'partial');
    assert.equal(onlyLvidd.detail, '1/4');
    const edTrio = [plaxLinear('ivsd', 0.9, 1), lvidd, plaxLinear('lvpwd', 0.9, 1), plaxLinear('aortic-root', 3.1, 1)];
    assert.equal(quickStep(edTrio, 'plax').detail, '3/4', 'the root is not part of the LV set');
    assert.equal(quickStep([plaxLinear('la-ap', 3.6, 2)], 'plax').status, 'pending');
    const plaxSet = [...edTrio, plaxLinear('lv-esd', 3.1, 2)];
    assert.equal(quickStep(plaxSet, 'plax').status, 'done');
    assert.equal(quickStep(plaxSet, 'plax').detail, null);

    // Add PLAX + A4C only -> PLAX done, VI FE partial (1/2) targeting A2C next
    const mid: Measurement[] = [
      ...plaxSet,
      makeSimp('lv-edv-simpson', 'a4c', 120, 10),
      makeSimp('lv-esv-simpson', 'a4c', 45, 20),
    ];
    const sMid = computeQuickStudySteps(mid, 'a4c');
    assert.equal(sMid.completedCount, 1);
    assert.equal(sMid.steps[0]!.status, 'done');
    assert.equal(sMid.steps[1]!.status, 'partial');
    assert.equal(sMid.steps[1]!.detail, '1/2');
    assert.equal(sMid.steps[1]!.targetViewId, 'a2c');
    // the diastolic pillar is worked in A4C too
    assert.equal(sMid.steps[2]!.active, true);

    // Complete A2C + LVOT VTI + RV TAPSE -> the four other pillars, E/e′ still pending
    const four: Measurement[] = [
      ...mid,
      makeSimp('lv-edv-simpson', 'a2c', 118, 30),
      makeSimp('lv-esv-simpson', 'a2c', 44, 40),
      { ...makeSimp('lv-edv-simpson', 'a5c', 19.2, 50), kind: 'vti', measurementId: 'lvot-vti', modality: 'pw', units: 'cm' },
      { ...makeSimp('rv-edv', 'a4c', 2.2, 60), kind: 'linear', measurementId: 'tapse', modality: 'm-mode', units: 'cm' },
    ];
    assert.equal(computeQuickStudySteps(four, null).completedCount, 4);
    assert.equal(quickStep(four, 'diastole').status, 'pending');

    // Mitral E and both annular e′ (ASE/EACVI 2016 averages septal and lateral), without A (absent in AF)
    const doppler = (measurementId: string, modality: Measurement['modality'], value: number, frameId: number): Measurement => ({
      ...makeSimp('lv-edv-simpson', 'a4c', value, frameId), kind: 'velocity', measurementId, modality, units: 'm/s',
    });
    const mitralE = doppler('mitral-e', 'pw', 0.8, 70);
    const onlyE = quickStep([...four, mitralE], 'diastole');
    assert.equal(onlyE.status, 'partial');
    assert.equal(onlyE.detail, '1/3');
    const lateral = doppler('e-prime-lateral', 'tdi', 0.12, 71);
    assert.equal(quickStep([...four, lateral], 'diastole').detail, '1/3');
    const septal = doppler('e-prime-septal', 'tdi', 0.09, 72);
    assert.equal(quickStep([...four, mitralE, septal], 'diastole').detail, '2/3', 'one e′ site is the fallback, not the study');
    assert.equal(quickStep([...four, mitralE, septal, lateral], 'diastole').status, 'done');
    // in mitral stenosis E is read from CW: still mitral E
    assert.equal(quickStep([...four, doppler('mitral-e', 'cw', 2.4, 73), septal, lateral], 'diastole').status, 'done');

    const sFull = computeQuickStudySteps([...four, mitralE, septal, lateral], 'rv-focused');
    assert.equal(sFull.completedCount, 5);
    assert.ok(sFull.steps.every((st) => st.status === 'done'));
    assert.equal(sFull.steps[4]!.active, true);
  });
});

type Acquisition = NonNullable<Measurement['acquisition']>;

/** A current 2D acquisition: study, session, anatomy and probe control are all recorded. */
function rvAcquisition(over: Partial<Acquisition> = {}): Acquisition {
  const base = baseInput();
  return {
    modality: '2d',
    probe: base.probe,
    patient: base.patient,
    settings: base.settings,
    color: base.color,
    spectral: base.spectral,
    cursorThetaRad: base.cursorThetaRad,
    gateDepthCm: base.gateDepthCm,
    modelVersion: 1,
    tablesVersion: 1,
    phaseMarks: {
      ejectionStart: 0.08, ejectionEnd: 0.4, endSystole: 0.4,
      mitralOpen: 0.45, eEnd: 0.63, aStart: 0.84, aEnd: 0.96, hasAWave: true,
    },
    stripAcquisitionId: null,
    colorTimeS: null,
    anatomy: 'analytic',
    caseId: 'pulmonary-hypertension-rv',
    sessionEpoch: 3,
    ...over,
  };
}

function rvTrace(
  phase: 'ed' | 'es',
  volumeMl: number,
  areaCm2: number,
  frameId: number,
  over: Partial<Measurement> = {},
): Measurement {
  return {
    ...makeSimp(phase === 'ed' ? 'rv-edv' : 'rv-esv', 'rv-focused', volumeMl, frameId, areaCm2),
    ...over,
  };
}

/** Both phases as the automatic capture commits them: one beat, one acquisition, one explicit link. */
function jointRvCapture(
  jointCaptureId: string,
  beatIndex: number,
  frameId: number,
  ed: [volumeMl: number, areaCm2: number],
  es: [volumeMl: number, areaCm2: number],
  acquisition: Acquisition = rvAcquisition(),
): [Measurement, Measurement] {
  const provenance = { beatIndex, acquisition, jointCaptureId };
  return [
    rvTrace('ed', ed[0], ed[1], frameId, provenance),
    rvTrace('es', es[0], es[1], frameId + 12, provenance),
  ];
}

const RV_DERIVED_IDS = ['ef-rv', 'sv-rv', 'rv-eda', 'rv-esa', 'rv-fac'];
const rvPanel = (ms: Measurement[], showViewFeedback = true) =>
  summarizeAutoEf(ms, 'rv-focused', '2d', showViewFeedback).rv;
const rvReport = (ms: Measurement[]) =>
  deriveCalculations(ms).filter((r) => RV_DERIVED_IDS.includes(r.id)).map((r) => [r.id, r.value]);
const near = (actual: number | null, expected: number) =>
  assert.ok(actual !== null && Math.abs(actual - expected) < 1e-9, `${actual} ≠ ${expected}`);

describe('RV end-diastolic and end-systolic pairing in the console and the report', () => {
  it('does not combine RV phases of different beats, probe windows, studies or views, and keeps each trace', () => {
    const acquisition = rvAcquisition();
    const ed = rvTrace('ed', 115, 17.2, 30, { beatIndex: 7, acquisition });
    const es = rvTrace('es', 36, 7.9, 42, { beatIndex: 7, acquisition });
    const movedProbe = rvAcquisition({
      probe: { ...acquisition.probe, v: acquisition.probe.v + 2.2, tiltDeg: acquisition.probe.tiltDeg - 14 },
    });
    const otherDepth = rvAcquisition({ settings: { ...acquisition.settings, depthCm: 12 } });
    const mismatched: [string, Measurement, RegExp][] = [
      ['beat', { ...es, beatIndex: 8 }, /latidos distintos/],
      ['window', { ...es, acquisition: movedProbe }, /sonda o el sector/],
      ['window', { ...es, acquisition: otherDepth }, /sonda o el sector/],
    ];
    for (const [conflict, otherEs, note] of mismatched) {
      const ms = [ed, otherEs];
      const study = rvVolumeStudy(ms);
      assert.equal(study.conflict, conflict);
      assert.equal(study.pair, null);

      const rv = rvPanel(ms);
      assert.equal(rv.efPct, null);
      assert.equal(rv.svMl, null);
      assert.equal(rv.facPct, null);
      assert.equal(rv.hasResult, false);
      assert.equal(rv.needsPair, true);
      assert.match(rv.pairNote!, note);
      // Each trace is still shown and reachable on its own frame.
      assert.equal(rv.edvMl, 115);
      assert.equal(rv.esvMl, 36);
      assert.equal(rv.edAreaCm2, 17.2);
      assert.equal(rv.esAreaCm2, 7.9);
      assert.equal(rv.edFrameId, 30);
      assert.equal(rv.esFrameId, 42);

      const report = buildEducationalReport(ms, null, false);
      assert.equal(report.rows.length, 2);
      assert.deepEqual(report.derived, []);
      const step = quickStep(ms, 'rv');
      assert.equal(step.status, 'partial');
      assert.equal(step.detail, 'Revisar pareja');
    }

    // Cross-study traces (different caseId, sessionEpoch, or anatomy) are isolated to the current study:
    // earlier study traces never leak into rvVolumeStudy, the RV panel, or derived report metrics.
    const crossStudyEs = [
      { ...es, acquisition: rvAcquisition({ caseId: 'normal-excellent-window' }) },
      { ...es, acquisition: rvAcquisition({ sessionEpoch: 4 }) },
    ];
    for (const otherEs of crossStudyEs) {
      const ms = [ed, otherEs];
      const study = rvVolumeStudy(ms);
      assert.equal(study.ed, null);
      assert.equal(study.es, otherEs);
      assert.equal(study.pair, null);
      assert.equal(study.conflict, null);

      const rv = rvPanel(ms);
      assert.equal(rv.efPct, null);
      assert.equal(rv.svMl, null);
      assert.equal(rv.facPct, null);
      assert.equal(rv.edvMl, null);
      assert.equal(rv.esvMl, 36);
      assert.equal(rv.needsPair, true);
      assert.deepEqual(buildEducationalReport(ms, null, false).derived, []);
    }

    // Earlier records carry no beat or acquisition: the recognised views are then the available evidence.
    const otherView = [
      makeSimp('rv-edv', 'rv-focused', 115, 30, 17.2),
      makeSimp('rv-esv', 'a4c', 36, 42, 7.9),
    ];
    assert.equal(rvVolumeStudy(otherView).conflict, 'view');
    assert.match(rvPanel(otherView).pairNote!, /vistas distintas/);
    assert.deepEqual(rvReport(otherView), []);
    // The blind exam shows the pending state and both traces, without the reason.
    const exam = rvPanel(otherView, false);
    assert.equal(exam.efPct, null);
    assert.equal(exam.needsPair, true);
    assert.equal(exam.pairNote, undefined);
    assert.equal(exam.edvMl, 115);
    assert.equal(exam.esvMl, 36);
    assert.deepEqual(deriveCalculations(otherView, null, false), []);
  });

  it('follows deleted and repeated RV traces without borrowing a phase from another capture', () => {
    const [ed1, es1] = jointRvCapture('rv-a', 7, 30, [115, 17.2], [36, 7.9]);
    const [ed2, es2] = jointRvCapture('rv-b', 31, 130, [140, 21], [80, 14]);

    // A repeated capture replaces the earlier one as a whole.
    const repeated = [ed1, es1, ed2, es2];
    assert.equal(rvVolumeStudy(repeated).pair?.basis, 'joint-capture');
    const latest = rvPanel(repeated);
    near(latest.efPct, ((140 - 80) / 140) * 100);
    assert.equal(latest.svMl, 60);
    near(latest.facPct, ((21 - 14) / 21) * 100);
    assert.equal(latest.edFrameId, 130);
    assert.equal(latest.esFrameId, 142);
    assert.equal(latest.needsPair, false);
    assert.equal(latest.pairNote, undefined);
    assert.deepEqual(rvReport(repeated), [['rv-eda', '21.0 cm²'], ['rv-esa', '14.0 cm²'], ['rv-fac', '33 %']]);

    // Deleting one phase of the newest capture used to pair the survivor with the earlier capture
    // (FEVD 74 % from TD 140 mL and TS 36 mL, or 30 % from TD 115 mL and TS 80 mL).
    const withoutEs2 = [ed1, es1, ed2];
    assert.equal(rvVolumeStudy(withoutEs2).conflict, 'beat');
    const orphanEd = rvPanel(withoutEs2);
    assert.equal(orphanEd.efPct, null);
    assert.equal(orphanEd.svMl, null);
    assert.equal(orphanEd.facPct, null);
    assert.equal(orphanEd.edvMl, 140);
    assert.equal(orphanEd.esvMl, 36);
    assert.equal(orphanEd.edFrameId, 130);
    assert.equal(orphanEd.esFrameId, 42);
    assert.equal(orphanEd.needsPair, true);
    assert.deepEqual(rvReport(withoutEs2), []);
    assert.equal(buildEducationalReport(withoutEs2, null, false).rows.length, 3);

    const withoutEd2 = [ed1, es1, es2];
    const orphanEs = rvPanel(withoutEd2);
    assert.equal(orphanEs.efPct, null);
    assert.equal(orphanEs.edvMl, 115);
    assert.equal(orphanEs.esvMl, 80);
    assert.equal(orphanEs.edFrameId, 30);
    assert.equal(orphanEs.esFrameId, 142);
    assert.deepEqual(rvReport(withoutEd2), []);

    // Once the orphan is deleted too, the complete earlier capture is the study again.
    near(rvPanel([ed1, es1]).efPct, ((115 - 36) / 115) * 100);
    assert.deepEqual(rvReport([ed1, es1]), [['rv-eda', '17.2 cm²'], ['rv-esa', '7.9 cm²'], ['rv-fac', '54 %']]);

    // A manual retrace on the captured beat replaces that phase and pairs with the other one.
    const retraced = rvTrace('es', 40, 8.6, 43, { beatIndex: 7, acquisition: es1.acquisition });
    const sameBeat = [ed1, es1, retraced];
    assert.equal(rvVolumeStudy(sameBeat).pair?.basis, 'same-beat');
    const edited = rvPanel(sameBeat);
    near(edited.efPct, ((115 - 40) / 115) * 100);
    assert.equal(edited.svMl, 75);
    near(edited.facPct, 50);
    assert.equal(edited.esFrameId, 43);
    assert.deepEqual(rvReport(sameBeat), [['rv-eda', '17.2 cm²'], ['rv-esa', '8.6 cm²'], ['rv-fac', '50 %']]);

    // The same retrace on another beat leaves both phases unpaired.
    const otherBeat = [ed1, es1, { ...retraced, beatIndex: 31 }];
    assert.equal(rvVolumeStudy(otherBeat).conflict, 'beat');
    assert.equal(rvPanel(otherBeat).efPct, null);
    assert.deepEqual(rvReport(otherBeat), []);

    // Two captures of one frozen beat describe the same beat: the survivor of each can be paired.
    const [, es1b] = jointRvCapture('rv-c', 7, 30, [116, 17.3], [38, 8.1], ed1.acquisition);
    assert.equal(rvVolumeStudy([ed1, es1, es1b]).pair?.basis, 'same-beat');

    // An earlier clipped automatic trace is ignored by both consumers and does not displace a valid one.
    const clipped: Measurement = {
      ...rvTrace('es', 20, 5, 150, { beatIndex: 7, acquisition: es1.acquisition }),
      technique: { score: 0.4, findings: [{ code: 'depth', level: 'invalid', message: 'VD recortado' }] },
    };
    near(rvPanel([ed1, es1, clipped]).efPct, ((115 - 36) / 115) * 100);
    assert.deepEqual(rvReport([ed1, es1, clipped]), [['rv-eda', '17.2 cm²'], ['rv-esa', '7.9 cm²'], ['rv-fac', '54 %']]);
  });

  it('keeps earlier histories paired unless their recorded evidence contradicts', () => {
    // No beat, acquisition or link: the pairing of a saved history is kept.
    const legacy = [
      makeSimp('rv-edv', 'rv-focused', 115, 30, 17.2),
      makeSimp('rv-esv', 'rv-focused', 36, 42, 7.9),
    ];
    assert.equal(rvVolumeStudy(legacy).pair?.basis, 'legacy');
    const rv = rvPanel(legacy);
    near(rv.efPct, ((115 - 36) / 115) * 100);
    assert.equal(rv.svMl, 79);
    near(rv.facPct, ((17.2 - 7.9) / 17.2) * 100);
    assert.equal(rv.hasResult, true);
    assert.equal(rv.needsPair, false);
    assert.deepEqual(rvReport(legacy), [['rv-eda', '17.2 cm²'], ['rv-esa', '7.9 cm²'], ['rv-fac', '54 %']]);
    const done = quickStep(legacy, 'rv');
    assert.equal(done.status, 'done');
    assert.equal(done.detail, null);

    // A view that was not recognised is missing evidence, not a contradiction.
    const unknownView = [legacy[0]!, { ...legacy[1]!, sourceViewId: null }];
    assert.equal(rvVolumeStudy(unknownView).pair?.basis, 'legacy');

    // Acquisitions saved before the study and session identifiers: the beat still decides.
    const unidentified = rvAcquisition({ caseId: undefined, sessionEpoch: undefined, anatomy: undefined });
    const oldEd = rvTrace('ed', 115, 17.2, 30, { beatIndex: 7, acquisition: unidentified });
    const oldEs = rvTrace('es', 36, 7.9, 42, { beatIndex: 7, acquisition: unidentified });
    assert.equal(rvVolumeStudy([oldEd, oldEs]).pair?.basis, 'legacy');
    assert.equal(rvVolumeStudy([oldEd, { ...oldEs, beatIndex: 9 }]).conflict, 'beat');

    // A trace of a joint capture is never paired by default with an unidentified trace.
    const linked = (m: Measurement, jointCaptureId: string): Measurement => ({ ...m, jointCaptureId });
    assert.equal(rvVolumeStudy([linked(legacy[0]!, 'x'), linked(legacy[1]!, 'x')]).pair?.basis, 'joint-capture');
    assert.equal(rvVolumeStudy([linked(legacy[0]!, 'x'), linked(legacy[1]!, 'y')]).conflict, 'capture');
    assert.equal(rvVolumeStudy([linked(legacy[0]!, 'x'), legacy[1]!]).conflict, 'capture');

    // An identified beat stays paired when the recognised view changes label between its two frames.
    const acquisition = rvAcquisition();
    const identified = [
      rvTrace('ed', 115, 17.2, 30, { beatIndex: 7, acquisition }),
      rvTrace('es', 36, 7.9, 42, { beatIndex: 7, acquisition, sourceViewId: 'a4c' }),
    ];
    assert.equal(rvVolumeStudy(identified).pair?.basis, 'same-beat');
    near(rvPanel(identified).efPct, ((115 - 36) / 115) * 100);

    // One phase alone is pending, and another right-heart measurement still completes the quick step.
    const onlyEd = [legacy[0]!];
    const pending = rvPanel(onlyEd);
    assert.equal(pending.needsPair, true);
    assert.match(pending.pairNote!, /completa la telediástole y la telesístole/);
    assert.equal(pending.edvMl, 115);
    assert.equal(pending.esvMl, null);
    assert.equal(pending.efPct, null);
    assert.equal(pending.edFrameId, 30);
    const partial = quickStep(onlyEd, 'rv');
    assert.equal(partial.status, 'partial');
    assert.equal(partial.detail, '1/2');
    const tapse: Measurement = {
      ...makeSimp('rv-edv', 'a4c', 2.2, 60), kind: 'linear', measurementId: 'tapse', modality: 'm-mode', units: 'cm',
    };
    assert.equal(quickStep([...onlyEd, tapse], 'rv').status, 'done');
    assert.equal(rvPanel([]).needsPair, false);
    assert.equal(rvPanel([]).pairNote, undefined);
  });

  it('links both phases of an automatic RV capture when it is committed to the study', () => {
    const acquisition = rvAcquisition();
    const snapshot = (
      frameId: number, beatIndex: number, phase: number, volumeMl: number, areaCm2: number,
    ): AutoChamberFrameSnapshot => {
      const trace = makeSimp('rv-edv', 'rv-focused', volumeMl, frameId, areaCm2);
      return {
        offset: 0, frameId, phase, timeS: frameId / 30, beatIndex, volumeMl, areaCm2,
        longAxisCm: 7, cutByDepth: false, contourPx: trace.geometry, sector: trace.captureSector!,
        viewId: 'rv-focused', viewScore: 92, gainScore: 90, acquisition,
        interiorStructures: Array.from({ length: 12 }, () => Structure.RvCavity),
      };
    };
    const capture = (
      beatIndex: number, frameId: number, ed: [number, number], es: [number, number],
    ): AutoChamberVolumeSuccess => ({
      ok: true, chamber: 'rv', edvMl: ed[0], esvMl: es[0], svMl: ed[0] - es[0],
      efPct: ((ed[0] - es[0]) / ed[0]) * 100, edAreaCm2: ed[1], esAreaCm2: es[1],
      facPct: ((ed[1] - es[1]) / ed[1]) * 100, rrS: 0.9,
      ed: snapshot(frameId, beatIndex, 0, ed[0], ed[1]),
      es: snapshot(frameId + 12, beatIndex, 0.4, es[0], es[1]),
    });

    useSimStore.getState().clearMeasurements();
    commitAutoChamberVolume(capture(7, 30, [115, 17.2], [36, 7.9]));
    const first = useSimStore.getState().measurements;
    assert.deepEqual(first.map((m) => m.measurementId), ['rv-edv', 'rv-esv']);
    commitAutoChamberVolume(capture(31, 130, [140, 21], [80, 14]));
    const second = useSimStore.getState().measurements;
    useSimStore.getState().clearMeasurements();

    assert.deepEqual(second.map((m) => m.measurementId), ['rv-edv', 'rv-esv']);
    const [ed1, es1] = first as [Measurement, Measurement];
    const [ed2, es2] = second as [Measurement, Measurement];
    const committed: Measurement[] = [ed1, es1, ed2, es2];
    assert.ok(ed1.jointCaptureId);
    assert.equal(es1.jointCaptureId, ed1.jointCaptureId);
    assert.ok(ed2.jointCaptureId);
    assert.equal(es2.jointCaptureId, ed2.jointCaptureId);
    assert.notEqual(ed2.jointCaptureId, ed1.jointCaptureId);
    assert.equal(ed1.beatIndex, 7);
    assert.equal(es2.beatIndex, 31);

    assert.equal(rvVolumeStudy(committed).pair?.basis, 'joint-capture');
    near(rvPanel(committed).efPct, ((140 - 80) / 140) * 100);
    // The learner deletes the newest telesystole: the console and the report wait instead of mixing captures.
    const afterDelete = committed.filter((m) => m !== es2);
    const rv = rvPanel(afterDelete);
    assert.equal(rv.efPct, null);
    assert.equal(rv.needsPair, true);
    assert.equal(rv.edFrameId, 130);
    assert.equal(rv.esFrameId, 42);
    assert.deepEqual(rvReport(afterDelete), []);
    near(rvPanel(afterDelete.filter((m) => m !== ed2)).efPct, ((115 - 36) / 115) * 100);
  });
});

describe('measurements offered on a frozen image and their sequence', () => {
  const ids = (specs: { id: string }[]) => specs.map((spec) => spec.id);
  /** A frozen PW strip of 2 s over 800 px, its newest column at t = 10 s. */
  const STRIP = {
    x: 0,
    y: 300,
    width: 800,
    height: 200,
    secondsPerColumn: 2 / 800,
    headColumn: 500,
    columns: 800,
    topValue: 1,
    bottomValue: -1,
    kind: 'spectral',
    acquisitionId: 5,
    headTimeS: 10,
  } as const;
  /** A labelled measurement on strip acquisition `strip` (or on cine frame `frameId` when `strip` is null). */
  const taken = (measurementId: string, strip: number | null = 5, frameId = 40) =>
    ({
      id: `${measurementId}-${strip}-${frameId}`,
      measurementId,
      frameId,
      timeS: 9,
      geometry: [{ x: 100, y: 350 }],
      acquisition: { caseId: 'normal-excellent-window', sessionEpoch: 1 },
      ...(strip === null ? { captureSector: {} } : { captureStrip: { ...STRIP, acquisitionId: strip } }),
    }) as unknown as Measurement;
  const frozenPw = {
    frozen: true,
    frameId: 40,
    cineWindow: { startS: 8, endS: 10, frameS: 9 },
    strip: STRIP,
    view: { bestViewId: 'a4c' },
    acquisition: { caseId: 'normal-excellent-window', sessionEpoch: 1, modality: 'pw' },
  } as unknown as SimOutput;

  it('chains only measurements of the protocol, each in one sequence', () => {
    const all = MEASURE_CHAINS.flat();
    assert.equal(new Set(all).size, all.length);
    for (const id of all) assert.ok(MEASUREMENT_SPECS.some((spec) => spec.id === id), id);
  });

  it('offers the sequence of the view and modality first, then the rest of the view', () => {
    assert.deepEqual(ids(contextualSpecs('a4c', 'pw', [])), ['mitral-e', 'mitral-a', 'mitral-dt']);
    assert.deepEqual(ids(contextualSpecs('plax', '2d', [])), ['ivsd', 'lv-edd', 'lvpwd']);
    // the A4C LV basal caliper (RV/LV ratio) is never a chip, however many are already on the image: the panel offers it
    assert.deepEqual(ids(contextualSpecs('a4c', '2d', [])), ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume']);
    const a4c2d = specsForView('a4c', '2d', []).filter((s) => s.modalities.includes('2d') && s.id !== 'lv-basal-a4c');
    for (let k = 0; k <= a4c2d.length; k++) {
      const chips = ids(contextualSpecs('a4c', '2d', a4c2d.slice(0, k).map((s) => taken(s.id))));
      assert.ok(!chips.includes('lv-basal-a4c'), `${k}: ${chips.join()}`);
    }
    assert.deepEqual(ids(contextualSpecs('a4c', 'tdi', [])), ['e-prime-septal', 'e-prime-lateral', 'rv-s-prime']);
    // E is measured with CW too, across a stenotic mitral valve
    assert.deepEqual(ids(contextualSpecs('a4c', 'cw', [])), ['mitral-e', 'mr-vmax', 'mr-vti']);
    // M-mode PLAX: the same calipers without the 2D-only aortic root
    assert.deepEqual(
      ids(contextualSpecs('plax', 'm-mode', [taken('ivsd'), taken('lv-edd'), taken('lvpwd')])),
      ['lv-esd', 'la-ap', 'epss'],
    );
    assert.deepEqual(contextualSpecs(null, 'pw', []), []);
    // frozen PLAX colour: the two vena contractas, required first in the AR case; only the AR radius on A5C
    assert.deepEqual(ids(contextualSpecs('plax', 'color', [])), ['mr-vena-contracta', 'ar-vena-contracta', 'mr-pisa-radius']);
    assert.deepEqual(
      ids(contextualSpecs('plax', 'color', [], null, ['ar-vena-contracta'])),
      ['ar-vena-contracta', 'mr-vena-contracta', 'mr-pisa-radius'],
    );
    assert.deepEqual(ids(contextualSpecs('a5c', 'color', [])), ['ar-pisa-radius']);
    // no effusion chip without evidence, however many calipers are already on the image
    const psax = contextualSpecs('psax-pm', '2d', [taken('ivsd'), taken('lv-edd')]);
    assert.ok(!ids(psax).includes('pericardial-effusion'), ids(psax).join());
    const plax = contextualSpecs('plax', '2d', ['ivsd', 'lv-edd', 'lvpwd', 'aortic-root', 'lv-esd'].map((id) => taken(id)));
    assert.deepEqual(ids(plax), ['la-ap', 'lvot-diameter', 'epss']);
    assert.deepEqual(ids(contextualSpecs('psax-pm', 'color', [])), []);
    assert.deepEqual(ids(contextualSpecs('subcostal-4c', '2d', [])), []);
  });

  it('skips what is already on the image, and offers the first three again once all are taken', () => {
    assert.deepEqual(
      ids(contextualSpecs('a4c', 'pw', [taken('mitral-e'), taken('mitral-a')])),
      ['mitral-dt', 'pv-s', 'pv-d'],
    );
    const everything = specsForView('a4c', 'pw', []).map((spec) => taken(spec.id));
    assert.deepEqual(ids(contextualSpecs('a4c', 'pw', everything)), ['mitral-e', 'mitral-a', 'mitral-dt']);
  });

  it('counts a measurement on this strip acquisition or this cine loop only', () => {
    assert.equal(measuredOnImage(taken('mitral-e'), frozenPw), true);
    assert.equal(measuredOnImage(taken('mitral-e', 4), frozenPw), false, 'an earlier strip');
    // the strip history keeps its id across freezes: frozen again 6 s later, other beats stand where E was measured
    const refrozen = { ...frozenPw, frameId: 90, strip: { ...STRIP, headTimeS: 16 } } as SimOutput;
    assert.equal(measuredOnImage(taken('mitral-e'), refrozen), false, 'the same strip frozen again later');
    assert.deepEqual(ids(frozenImageSpecs([taken('mitral-e'), taken('mitral-a')], refrozen, true)), [
      'mitral-e',
      'mitral-a',
      'mitral-dt',
    ]);
    const onRefrozen = [taken('mitral-a')].filter((m) => measuredOnImage(m, refrozen));
    assert.equal(nextChainSpecId('mitral-e', 'pw', onRefrozen, 'a4c'), 'mitral-a', 'the sequence starts again');
    assert.equal(measuredOnImage(taken('ivsd', null, 12), frozenPw), true, 'a frame of the cine loop');
    const old = { ...taken('ivsd', null, 12), timeS: 3 } as Measurement;
    assert.equal(measuredOnImage(old, frozenPw), false, 'a frame before the loop');
    const otherCase = { ...taken('mitral-e'), acquisition: { caseId: 'aortic-stenosis-severe' } } as Measurement;
    assert.equal(measuredOnImage(otherCase, frozenPw), false);
  });

  it('shows the chips on a frozen image outside the exam only', () => {
    assert.deepEqual(ids(frozenImageSpecs([], frozenPw, true)), ['mitral-e', 'mitral-a', 'mitral-dt']);
    assert.deepEqual(ids(frozenImageSpecs([taken('mitral-e')], frozenPw, true)), ['mitral-a', 'mitral-dt', 'pv-s']);
    assert.deepEqual(
      ids(frozenImageSpecs([taken('mitral-e', 4)], frozenPw, true)),
      ['mitral-e', 'mitral-a', 'mitral-dt'],
      'E taken on another acquisition is offered again',
    );
    assert.deepEqual(frozenImageSpecs([], frozenPw, false), [], 'the exam does not name the view');
    assert.deepEqual(frozenImageSpecs([], { ...frozenPw, frozen: false } as SimOutput, true), []);
  });

  it('offers what the frozen cursor crossed, the case\'s required measurements first', () => {
    const cw = (lineStructures: number[] | null) =>
      ({
        ...frozenPw,
        acquisition: { ...frozenPw.acquisition, modality: 'cw' },
        gate: lineStructures && { structure: Structure.LvCavity, tissue: 0, flowPresent: true, flowAngleDeg: 0, lineStructures },
      }) as unknown as SimOutput;
    // an A4C CW line through the mitral: the MS case's E and PHT first, and never the IT it misses
    const mitral = cw([Structure.LvApex, Structure.LvCavity, Structure.MitralAnterior, Structure.LaCavity]);
    const ms = ['mitral-e', 'mitral-pht', 'la-volume', 'tr-vmax'];
    assert.deepEqual(ids(frozenImageSpecs([], mitral, true, ms)), ['mitral-e', 'mitral-pht', 'mr-vmax']);
    const taken3 = [taken('mitral-e'), taken('mr-vmax'), taken('mr-vti')];
    assert.deepEqual(ids(frozenImageSpecs(taken3, cw(null), true)), ['tr-vmax', 'tr-vti', 'mitral-vti']);
    assert.deepEqual(ids(frozenImageSpecs(taken3, mitral, true)), ['mitral-vti', 'mitral-pht']);
    // a line through the tricuspid offers the IT only
    const tr = cw([Structure.RvWall, Structure.RvCavity, Structure.RaCavity]);
    assert.deepEqual(ids(frozenImageSpecs([], tr, true, ms)), ['tr-vmax', 'tr-vti']);
    // no gate, or a line that crosses no target, keeps the view and modality list
    assert.deepEqual(ids(frozenImageSpecs([], cw(null), true)), ['mitral-e', 'mr-vmax', 'mr-vti']);
    assert.deepEqual(ids(frozenImageSpecs([], cw([Structure.Lung]), true)), ['mitral-e', 'mr-vmax', 'mr-vti']);
  });

  it('arms the next measurement of the sequence not yet on the image, else puts the tool down', () => {
    assert.equal(nextChainSpecId('mitral-e', 'pw', [taken('mitral-e')], 'a4c'), 'mitral-a');
    assert.equal(nextChainSpecId('mitral-e', 'pw', [taken('mitral-e'), taken('mitral-a')], 'a4c'), 'mitral-dt');
    assert.equal(nextChainSpecId('mitral-dt', 'pw', [], 'a4c'), null, 'the last of its sequence');
    assert.equal(nextChainSpecId('mitral-a', 'pw', [taken('mitral-dt')], null), null);
    assert.equal(nextChainSpecId('mr-pisa-radius', 'color', [], 'a4c'), null, 'not in a sequence');
    assert.equal(nextChainSpecId('lvpwd', '2d', [], null), 'aortic-root', 'without the view (exam)');
    const edTrio = [taken('ivsd'), taken('lv-edd'), taken('lvpwd')];
    assert.equal(nextChainSpecId('lvpwd', '2d', edTrio, 'psax-pm'), null, 'the LV dimensions require PLAX');
    assert.equal(nextChainSpecId('lvpwd', 'm-mode', edTrio, null), 'lv-esd', 'the root is a 2D caliper');
  });

  it('finishes the end-diastolic calipers before moving to end-systole', () => {
    // the Normal case's required DTDVI chip: DTDVI > PPd > Ao root, then back to SIVd on the same frame
    const onImage = [taken('lv-edd'), taken('lvpwd'), taken('aortic-root')];
    assert.equal(nextChainSpecId('aortic-root', '2d', onImage, 'plax'), 'ivsd');
    assert.equal(nextChainSpecId('ivsd', '2d', [...onImage, taken('ivsd')], 'plax'), 'lv-esd');
    // M-mode has no root: PPd goes back to SIVd before DTSVI
    assert.equal(nextChainSpecId('lvpwd', 'm-mode', [taken('lv-edd'), taken('lvpwd')], 'plax'), 'ivsd');
  });
});

describe('showsMeasureAtSample', () => {
  const at = (structure: number, extra: { peakFlowStructure?: number; ejection?: number; samSite?: 'accelerating' } = {}) => ({
    structure,
    ...(extra.peakFlowStructure !== undefined ? { peakFlowStructure: extra.peakFlowStructure } : {}),
    ...(extra.ejection !== undefined
      ? { pwEjection: { structure: extra.ejection, flowAngleDeg: 10, ...(extra.samSite ? { samSite: extra.samSite } : {}) } }
      : {}),
  });
  it('hides the LVOT VTI button on a mitral or other non-outflow gate in the non-LVOT views', () => {
    for (const view of ['a4c', 'a2c', 'rv-focused', 'psax-av', 'subcostal-ivc', 'plax']) {
      assert.equal(showsMeasureAtSample('pw', at(Structure.MitralAnterior), view), false, view);
      assert.equal(showsMeasureAtSample('pw', at(Structure.LvCavity), view), false, view);
    }
    assert.equal(showsMeasureAtSample('pw', null, 'a4c'), false);
    assert.equal(showsMeasureAtSample('pw', null, null), false);
    // the PSAX-AV default gate sits in the aortic root (17): the LVOT VTI fails there too
    assert.equal(showsMeasureAtSample('pw', at(Structure.AorticRoot, { peakFlowStructure: Structure.AorticRoot }), 'psax-av'), false);
    assert.equal(showsMeasureAtSample('pw', at(Structure.AorticValve), 'psax-av'), false);
  });
  it('shows it in A5C and A3C at any gate, and with the gate in the outflow in any recognised view', () => {
    assert.equal(showsMeasureAtSample('pw', at(Structure.LvCavity), 'a5c'), true);
    assert.equal(showsMeasureAtSample('pw', at(Structure.MitralAnterior), 'a3c'), true);
    assert.equal(showsMeasureAtSample('pw', null, 'a3c'), true);
    // a poor A5C the recogniser calls A4C, or an image with no view: the LVOT gate keeps the learner's own sample
    assert.equal(showsMeasureAtSample('pw', at(Structure.Lvot), 'a4c'), true);
    assert.equal(showsMeasureAtSample('pw', at(Structure.Lvot), null), true);
    // the subaortic acceleration coaching (set only on an LVOT ejection), and a resumed LVOT sample whose gate reads
    // the LV cavity at this instant (measured in the app: structure 1, ejection 18)
    assert.equal(showsMeasureAtSample('pw', at(Structure.Lvot, { ejection: Structure.Lvot, samSite: 'accelerating' }), 'a4c'), true);
    assert.equal(showsMeasureAtSample('pw', at(Structure.LvCavity, { ejection: Structure.Lvot }), 'a4c'), true);
    // an annulus bobbing out of the tract at this instant: the peak-flow structure is still the LVOT
    assert.equal(showsMeasureAtSample('pw', at(Structure.LvCavity, { peakFlowStructure: Structure.Lvot }), 'a4c'), true);
  });
  it('is PW only', () => {
    for (const mod of ['2d', 'color', 'cw', 'tdi', 'm-mode'] as const) {
      assert.equal(showsMeasureAtSample(mod, at(Structure.Lvot), 'a5c'), false, mod);
    }
  });
});
