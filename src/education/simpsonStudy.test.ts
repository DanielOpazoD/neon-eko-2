import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { lvSimpsonStudy } from './simpsonStudy';

function trace(view: 'a4c' | 'a2c', phase: 'ed' | 'es', beatIndex: number): Measurement {
  const ed = phase === 'ed';
  const width = ed ? 50 : 30;
  return {
    id: `${view}-${phase}-${beatIndex}`, measurementId: `lv-${phase}v-simpson`,
    kind: 'volume', label: phase, value: ed ? 120 : 45, units: 'mL',
    modality: '2d', sourceViewId: view, viewScore: 95, beatIndex,
    frameId: beatIndex * 30 + (ed ? 0 : 12), phase: ed ? 0 : 0.4, timeS: beatIndex + (ed ? 0 : 0.4),
    geometry: [
      { x: 200 - width, y: 200 }, { x: 200 - width, y: 100 }, { x: 200, y: 40 },
      { x: 200 + width, y: 100 }, { x: 200 + width, y: 200 },
    ],
    captureSector: { width: 400, height: 400, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
    imageQualityScore: 95, userAssisted: false, referenceGuidelineIds: [], createdAt: '',
  };
}

test('Simpson uses coherent pairs per plane and rejects noncontracting volume pairs at either calculation step', () => {
  const ed = trace('a4c', 'ed', 1), es = trace('a4c', 'es', 1);
  const ed2 = trace('a2c', 'ed', 4), es2 = trace('a2c', 'es', 4);
  const study = lvSimpsonStudy([ed, es, ed2, es2]);
  assert.ok(study.biplane && Math.abs(study.biplane.efPct - 64) < 1e-8);
  for (const bad of [{ ...es, value: 120 }, { ...es, value: 173 }, { ...es, beatIndex: 2 }]) {
    const rejected = lvSimpsonStudy([ed, bad, ed2, es2]);
    assert.equal(rejected.biplane, null);
    assert.equal(rejected.a4c, null);
    assert.equal(rejected.single?.view, 'a2c');
  }
  // A stale single-plane scalar must not override noncontracting biplane discs.
  const fixed = lvSimpsonStudy([ed, { ...es, geometry: ed.geometry }, ed2, { ...es2, geometry: ed2.geometry }]);
  assert.equal(fixed.biplane, null);
  assert.equal(fixed.esBiplane, null);
});

test('Simpson distinguishes captured beat IDs from a manual post-A ED before the next QRS', () => {
  const acquisition = { phaseMarks: { hasAWave: true, aEnd: 0.99, ejectionStart: 0.1, mitralOpen: 0.48 } } as FrameAcquisition;
  const ed = { ...trace('a4c', 'ed', 1), acquisition, phase: 0.995 };
  const es = { ...trace('a4c', 'es', 2), acquisition };
  assert.equal(lvSimpsonStudy([ed, es]).single?.efPct, 62.5);
  assert.equal(lvSimpsonStudy([ed, { ...es, phase: 0.48 }]).single, null);
  const automatic = { ...ed, beatIndex: 2, jointCaptureId: 'same' };
  assert.equal(lvSimpsonStudy([automatic, { ...es, jointCaptureId: 'same' }]).single?.efPct, 62.5);
  assert.equal(lvSimpsonStudy([automatic, { ...es, jointCaptureId: 'other' }]).single, null);
});
