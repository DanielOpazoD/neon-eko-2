import test from 'node:test';
import assert from 'node:assert/strict';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import type { Measurement } from '@/simulator/measurements/types';
import { MeasurementPanel } from '../MeasurementPanel';
import { MeasureTab } from './MeasureTab';
import {
  findPairedPhaseMeasurement,
  focusMeasureAtSampleOnMount,
  MeasurementReview,
  requestMeasureAtSampleFocus,
  reviewLayout,
} from './MeasurementReview';

const MOCK_EVIDENCE = {
  png: 'data:image/png;base64,AA==',
  sector: {
    width: 100,
    height: 100,
    apexX: 50,
    apexY: 0,
    pxPerCm: 5,
    depthCm: 18,
    sectorRad: 1.4,
    invertLR: false,
  },
};

function makeSimpson(
  id: string,
  measurementId: 'lv-edv-simpson' | 'lv-esv-simpson' | 'rv-edv' | 'rv-esv',
  sourceViewId: string,
  beatIndex: number,
  withEvidence = true,
): Measurement {
  return {
    id,
    measurementId,
    label: measurementId,
    kind: 'volume',
    value: measurementId.includes('edv') ? 115 : 46,
    units: 'mL',
    modality: '2d',
    sourceViewId,
    viewScore: 90,
    frameId: 10,
    timeS: 1,
    phase: measurementId.includes('edv') ? 0 : 0.36,
    imageQualityScore: 85,
    userAssisted: true,
    referenceGuidelineIds: [],
    beatIndex,
    createdAt: '2026-01-01T00:00:00Z',
    geometry: [],
    ...(withEvidence ? { evidence: MOCK_EVIDENCE } : {}),
  };
}

test('findPairedPhaseMeasurement matches same-view and same-beat opposite phase', () => {
  const edA4c = makeSimpson('ed-a4c', 'lv-edv-simpson', 'a4c', 2);
  const esA4c = makeSimpson('es-a4c', 'lv-esv-simpson', 'a4c', 2);
  const esA2c = makeSimpson('es-a2c', 'lv-esv-simpson', 'a2c', 2);
  const all = [edA4c, esA2c, esA4c];

  assert.equal(findPairedPhaseMeasurement(edA4c, all)?.id, 'es-a4c');
  assert.equal(findPairedPhaseMeasurement(esA4c, all)?.id, 'ed-a4c');
  assert.equal(findPairedPhaseMeasurement(esA2c, all), null);
  assert.equal(findPairedPhaseMeasurement(edA4c, [{ ...esA4c, beatIndex: 3 }]), null);
});

test('findPairedPhaseMeasurement ignores candidates without saved evidence', () => {
  const edRv = makeSimpson('rv-ed', 'rv-edv', 'rv-focused', 1, true);
  const esRvNoEv = makeSimpson('rv-es', 'rv-esv', 'rv-focused', 1, false);
  assert.equal(findPairedPhaseMeasurement(edRv, [edRv, esRvNoEv]), null);
});

test('reviewLayout names, values and axes every kept image by its modality', () => {
  const base = makeSimpson('x', 'lv-edv-simpson', 'a4c', 0);
  const lvEdd = { ...base, measurementId: 'lv-edd', label: 'Diámetro telediastólico del VI (DTDVI)', kind: 'linear',
    value: 3.812, units: 'cm', acquisition: { modality: '2d' } } as Measurement;
  const plax = reviewLayout(lvEdd, MOCK_EVIDENCE);
  assert.equal(plax.name, 'Diámetro telediastólico del VI (DTDVI)');
  assert.equal(plax.value, '3.81 cm');
  assert.equal(plax.closedTrace, false);
  assert.equal(plax.gate, false);
  assert.equal(plax.details, '2D · Profundidad 18 cm');

  const spectral = { ...MOCK_EVIDENCE, strip: { kind: 'spectral', topValue: 0.2, bottomValue: -0.2 } } as NonNullable<Measurement['evidence']>;
  const ePrime = { ...lvEdd, measurementId: 'e-prime-septal', label: 'e′ septal', kind: 'velocity', value: 8.46,
    units: 'cm/s', modality: 'tdi',
    acquisition: { modality: 'tdi', gateDepthCm: 12.3, spectral: { gateLengthCm: 0.5 } } } as Measurement;
  const tdi = reviewLayout(ePrime, spectral);
  assert.equal(tdi.value, '8.5 cm/s');
  assert.equal(tdi.gate, true);
  assert.equal(tdi.velocityAxis?.(0.2), '20 cm/s');
  assert.equal(tdi.details, 'Muestra TDI a 12.3 cm · Volumen de muestra 5 mm');
  const tracked = reviewLayout(ePrime, { ...spectral, trackedDepthCm: 11.1 });
  assert.equal(tracked.gateDepth, 11.1);
  assert.match(tracked.details, /11\.1 cm/);
  const mitral = reviewLayout({ ...ePrime, measurementId: 'mitral-e', modality: 'pw',
    acquisition: { modality: 'pw', gateDepthCm: 9.7, spectral: { gateLengthCm: 0.25 } } } as Measurement, spectral);
  assert.match(mitral.details, /2\.5 mm/);

  const cw = reviewLayout({ ...ePrime, measurementId: 'tr-vmax', units: 'm/s', value: 2.81,
    acquisition: { modality: 'cw' } } as Measurement, spectral);
  assert.equal(cw.gate, false);
  assert.equal(cw.velocityAxis?.(-0.2), '-0.20 m/s');
  assert.equal(cw.details, 'CW');

  const mmode = { ...MOCK_EVIDENCE, strip: { kind: 'm-mode', topValue: 0, bottomValue: 18 } } as never;
  const tapse = reviewLayout({ ...lvEdd, measurementId: 'tapse', modality: 'm-mode', acquisition: { modality: 'm-mode' } } as Measurement, mmode);
  assert.equal(tapse.velocityAxis, null);
  assert.equal(tapse.gate, false);
  assert.equal(tapse.details, 'Modo M · Profundidad 18 cm');

  // the traced protocols keep their names and closed contours
  const simpson = reviewLayout(base, MOCK_EVIDENCE);
  assert.equal(simpson.name, 'Simpson del VI');
  assert.equal(simpson.value, '115 mL');
  assert.equal(simpson.closedTrace, true);
  const rv = reviewLayout({ ...makeSimpson('r', 'rv-edv', 'rv', 0), derived: { areaCm2: 21.04 } }, MOCK_EVIDENCE);
  assert.equal(rv.name, 'FAC del VD');
  assert.equal(rv.value, '21.0 cm²');
});

test('«Volver a la muestra» focuses «Medir en esta muestra» now, or when it mounts a few frames later', () => {
  let focused = 0;
  const button = { focus: () => void focused++ };
  // the button is already there: it takes the focus at once, and a later mount does not take it again
  requestMeasureAtSampleFocus(1000, () => button);
  assert.equal(focused, 1);
  focusMeasureAtSampleOnMount(button, 1100);
  assert.equal(focused, 1);
  // not rendered yet (the restored sample's first frame has not reached the HUD): its mount takes the focus once
  requestMeasureAtSampleFocus(5000, () => null);
  assert.equal(focused, 1);
  focusMeasureAtSampleOnMount(null, 5100);
  focusMeasureAtSampleOnMount(button, 5300);
  assert.equal(focused, 2);
  focusMeasureAtSampleOnMount(button, 5400);
  assert.equal(focused, 2);
  // a button that appears long after (the learner moved the gate into the tract later) does not steal the focus
  requestMeasureAtSampleFocus(9000, () => null);
  focusMeasureAtSampleOnMount(button, 12000);
  assert.equal(focused, 2);
});

type Sim = ReturnType<typeof useSimStore.getInitialState>;

function renderWithStore(node: ReturnType<typeof createElement>, patch: Partial<Sim>): string {
  const initial = useSimStore.getInitialState();
  const saved: Partial<Sim> = {};
  for (const k of Object.keys(patch) as (keyof Sim)[]) Object.assign(saved, { [k]: initial[k] });
  Object.assign(initial, patch);
  try {
    return renderToStaticMarkup(node);
  } finally {
    Object.assign(initial, saved);
  }
}

test('legacy RV contours show their measured areas in the catalogue, captured worksheet and review', () => {
  const ed = { ...makeSimpson('rv-ed', 'rv-edv', 'rv-focused', 1), derived: { areaCm2: 21.04 } };
  const es = { ...makeSimpson('rv-es', 'rv-esv', 'rv-focused', 1), derived: { areaCm2: 12.2 } };
  assert.equal(findPairedPhaseMeasurement(ed, [es])?.id, es.id);
  assert.equal(findPairedPhaseMeasurement(ed, [{ ...es, beatIndex: 2 }]), null);
  const patch = {
    measurements: [ed, es],
    mode: 'exam' as const, examFinished: false,
    ui: { ...useSimStore.getInitialState().ui, measureSection: 'capturas' as const },
  };
  for (const element of [createElement(MeasurementPanel), createElement(MeasureTab),
    createElement(MeasurementReview, {measurement: ed, onClose: () => {}})]) {
    const html = renderWithStore(element, patch);
    assert.match(html, /21\.0 cm²/);
    assert.match(html, /12\.2 cm²/);
    assert.doesNotMatch(html, /115 mL|46 mL|FEVD/);
  }
});

test('blind Auto review keeps the signal value while hiding the target even in the image caption', () => {
  const measurement: Measurement = {
    ...makeSimpson('trace', 'lv-edv-simpson', 'a5c', 3), measurementId: 'lvot-vti',
    label: 'VTI del TSVI', kind: 'vti', value: 20, units: 'cm', modality: 'pw', userEdited: true,
  };
  const review = (examFinished: boolean) => renderWithStore(
    createElement(MeasurementReview, { measurement, onClose: () => {} }),
    { measurements: [measurement], mode: 'exam', examFinished },
  );
  const active = review(false);
  assert.match(active, /Imagen adquirida · VTI"/);
  assert.match(active, /20\.0 cm/);
  assert.doesNotMatch(active, /TSVI|A5C/);
  assert.match(review(true), /VTI del TSVI · A5C/);
});

test('MeasurementReview, MeasurementPanel and Capturas keep view & technique hidden during an active exam and reveal them once finished', () => {
  const badViewTrace: Measurement = {
    ...makeSimpson('bad-1', 'lv-edv-simpson', 'a2c', 1, true),
    measurementId: 'tapse',
    label: 'TAPSE',
    kind: 'linear',
    value: 1.5,
    units: 'cm',
    modality: 'm-mode',
    technique: {
      score: 0.25,
      findings: [{ code: 'view', level: 'invalid', message: 'Vista A2C: TAPSE se mide en A4C.' }],
    },
  };
  const basePatch = {
    caseId: 'pulmonary-hypertension-rv',
    measurements: [badViewTrace],
    ui: { ...useSimStore.getInitialState().ui, measureSection: 'capturas' as const },
  };

  // MeasurementReview («Ver trazado»): blind while exam runs, full view + technique debrief once finished
  const reviewRunning = renderWithStore(
    createElement(MeasurementReview, { measurement: badViewTrace, onClose: () => {} }),
    { ...basePatch, mode: 'exam', examFinished: false },
  );
  assert.doesNotMatch(reviewRunning, /A2C/);
  assert.doesNotMatch(reviewRunning, /measurement-quality/);
  assert.doesNotMatch(reviewRunning, /Técnica no válida/);

  const reviewFinished = renderWithStore(
    createElement(MeasurementReview, { measurement: badViewTrace, onClose: () => {} }),
    { ...basePatch, mode: 'exam', examFinished: true },
  );
  assert.match(reviewFinished, /TAPSE · A2C/);
  assert.match(reviewFinished, /class="measurement-quality invalid"/);
  assert.match(reviewFinished, /Técnica no válida · Vista A2C: TAPSE se mide en A4C\./);

  // MeasurementPanel: technique pills hidden during active exam, revealed once finished
  const panelRunning = renderWithStore(createElement(MeasurementPanel), {
    ...basePatch,
    mode: 'exam',
    examFinished: false,
  });
  assert.doesNotMatch(panelRunning, /inválida/);
  assert.doesNotMatch(panelRunning, /Vista A2C/);

  const panelFinished = renderWithStore(createElement(MeasurementPanel), {
    ...basePatch,
    mode: 'exam',
    examFinished: true,
  });
  assert.match(panelFinished, /<span class="pill bad"[^>]*>inválida<\/span>/);
  assert.match(panelFinished, /Vista A2C: TAPSE se mide en A4C\./);

  // MeasureTab -> CapturasWorksheet: view & technique hidden during active exam, revealed once finished
  const capturasRunning = renderWithStore(createElement(MeasureTab), {
    ...basePatch,
    mode: 'exam',
    examFinished: false,
  });
  assert.doesNotMatch(capturasRunning, /A2C/);
  assert.doesNotMatch(capturasRunning, /m-tech-dot/);

  const capturasFinished = renderWithStore(createElement(MeasureTab), {
    ...basePatch,
    mode: 'exam',
    examFinished: true,
  });
  assert.match(capturasFinished, /M · A2C/);
  assert.match(capturasFinished, /m-tech-dot bad/);
  assert.match(capturasFinished, /Vista A2C: TAPSE se mide en A4C\./);
});

test('MeasurementReview splits wrapped strip traces across W → 0 into disconnected SVG path subpaths', () => {
  const spc = 2 / 640;
  const strip = {
    kind: 'spectral' as const,
    x: 0,
    y: 100,
    width: 640,
    height: 200,
    columns: 640,
    headColumn: 400,
    headTimeS: 10,
    secondsPerColumn: spc,
    topValue: 2,
    bottomValue: -2,
    acquisitionId: 3,
  };
  const baseVti: Measurement = {
    ...makeSimpson('vti-wrap-rev', 'lv-edv-simpson', 'a5c', 2, false),
    measurementId: 'lvot-vti',
    label: 'VTI TSVI',
    kind: 'vti',
    value: 20,
    units: 'cm',
    modality: 'pw',
    captureStrip: strip,
    geometry: [
      { x: 620, y: 200 },
      { x: 636, y: 140 },
      { x: 4, y: 120 },
      { x: 24, y: 200 },
    ],
    evidence: {
      png: MOCK_EVIDENCE.png,
      sector: { ...MOCK_EVIDENCE.sector, width: 640 },
      strip,
    },
  };
  const wrappedHtml = renderWithStore(
    createElement(MeasurementReview, { measurement: baseVti, onClose: () => {} }),
    { measurements: [baseVti] },
  );
  const dMatch = /<path data-trace="" d="([^"]+)"/.exec(wrappedHtml);
  assert.ok(dMatch, `expected wrapped <path data-trace>, got ${wrappedHtml}`);
  const subpaths = dMatch[1]!.split(' M ');
  assert.equal(subpaths.length, 2, 'wrapped strip trace must split into 2 disconnected SVG subpaths');
  const parseCoords = (s: string) =>
    [...s.matchAll(/(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)/g)].map((m) => [Number(m[1]), Number(m[2])] as const);
  const seg0 = parseCoords(subpaths[0]!);
  const seg1 = parseCoords(subpaths[1]!);
  assert.ok(Math.abs(seg0.at(-1)![0] - 640) < 1e-6 && Math.abs(seg0.at(-1)![1] - 130) < 1e-6);
  assert.ok(Math.abs(seg1[0]![0] - 0) < 1e-6 && Math.abs(seg1[0]![1] - 130) < 1e-6);
  assert.doesNotMatch(wrappedHtml, /<polyline data-trace=/);

  // Non-wrapped strip trace keeps <polyline data-trace="">
  const plainVti: Measurement = {
    ...baseVti,
    id: 'vti-plain-rev',
    geometry: [
      { x: 100, y: 200 },
      { x: 140, y: 140 },
      { x: 180, y: 200 },
    ],
  };
  const plainHtml = renderWithStore(
    createElement(MeasurementReview, { measurement: plainVti, onClose: () => {} }),
    { measurements: [plainVti] },
  );
  assert.match(plainHtml, /<polyline data-trace="" points="[^"]+"/);
});
