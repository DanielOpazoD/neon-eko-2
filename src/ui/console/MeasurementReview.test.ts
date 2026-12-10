import test from 'node:test';
import assert from 'node:assert/strict';
import type { Measurement } from '@/simulator/measurements/types';
import { findPairedPhaseMeasurement } from './MeasurementReview';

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
