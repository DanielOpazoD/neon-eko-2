import test from 'node:test';
import assert from 'node:assert/strict';
import type { Measurement } from '@/simulator/measurements/types';
import {
  findPairedPhaseMeasurement,
  focusMeasureAtSampleOnMount,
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

  const spectral = { ...MOCK_EVIDENCE, strip: { kind: 'spectral', topValue: 0.2, bottomValue: -0.2 } } as never;
  const ePrime = { ...lvEdd, measurementId: 'e-prime-septal', label: 'e′ septal', kind: 'velocity', value: 8.46,
    units: 'cm/s', modality: 'tdi',
    acquisition: { modality: 'tdi', gateDepthCm: 12.3, spectral: { gateLengthCm: 0.5 } } } as Measurement;
  const tdi = reviewLayout(ePrime, spectral);
  assert.equal(tdi.value, '8.5 cm/s');
  assert.equal(tdi.gate, true);
  assert.equal(tdi.velocityAxis?.(0.2), '20 cm/s');
  assert.equal(tdi.details, 'Muestra TDI a 12.3 cm · Volumen de muestra 5 mm');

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
