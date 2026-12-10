import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { mergeAutoMeasurement } from './measurementDedup';

function makeMeasurement(overrides: Partial<Measurement> = {}): Measurement {
  const acquisition = {
    caseId: 'normal-excellent-window',
    sessionEpoch: 1,
    anatomy: 'analytic',
    modality: '2d',
  } as unknown as FrameAcquisition;
  return {
    id: `m-${Math.random().toString(36).slice(2, 8)}`,
    kind: 'volume',
    measurementId: 'la-volume',
    label: 'Volumen de AI',
    value: 43,
    units: 'mL',
    modality: '2d',
    sourceViewId: 'a4c',
    viewScore: 90,
    frameId: 120,
    phase: 0.36,
    timeS: 4.0,
    beatIndex: 4,
    geometry: [{ x: 100, y: 100 }],
    acquisition,
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-12-08T00:00:00Z',
    ...overrides,
  };
}

describe('mergeAutoMeasurement deduplication', () => {
  it('replaces repeated LA A4C auto-measurements instead of stacking duplicates while keeping A2C separate', () => {
    const a4c1 = makeMeasurement({ id: 'la-1', measurementId: 'la-volume', sourceViewId: 'a4c', frameId: 120, value: 43 });
    const a4c2 = makeMeasurement({ id: 'la-2', measurementId: 'la-volume', sourceViewId: 'a4c', frameId: 120, value: 43 });
    const a2c = makeMeasurement({ id: 'la-3', measurementId: 'la-volume', sourceViewId: 'a2c', frameId: 210, value: 46 });

    const r1 = mergeAutoMeasurement([], a4c1, false);
    assert.equal(r1.measurements.length, 1);

    const r2 = mergeAutoMeasurement(r1.measurements, a4c2, false);
    assert.equal(r2.measurements.length, 1);
    assert.equal(r2.replaced, true);
    assert.equal(r2.exactFrameDuplicate, true);
    assert.equal(r2.measurements[0]!.id, 'la-2');

    const r3 = mergeAutoMeasurement(r2.measurements, a2c, false);
    assert.equal(r3.measurements.length, 2);
    assert.deepEqual(r3.measurements.map((m) => m.sourceViewId), ['a4c', 'a2c']);
  });

  it('keeps one LV Simpson pair per apical view (A4C and A2C) when repeated multiple times', () => {
    let list: Measurement[] = [];
    for (let i = 0; i < 4; i++) {
      list = mergeAutoMeasurement(
        list,
        makeMeasurement({ id: `ed-a4c-${i}`, measurementId: 'lv-edv-simpson', sourceViewId: 'a4c', frameId: 100 + i }),
        false,
      ).measurements;
      list = mergeAutoMeasurement(
        list,
        makeMeasurement({ id: `es-a4c-${i}`, measurementId: 'lv-esv-simpson', sourceViewId: 'a4c', frameId: 112 + i }),
        false,
      ).measurements;
    }
    assert.equal(list.length, 2);

    list = mergeAutoMeasurement(
      list,
      makeMeasurement({ id: 'ed-a2c', measurementId: 'lv-edv-simpson', sourceViewId: 'a2c', frameId: 200 }),
      false,
    ).measurements;
    list = mergeAutoMeasurement(
      list,
      makeMeasurement({ id: 'es-a2c', measurementId: 'lv-esv-simpson', sourceViewId: 'a2c', frameId: 212 }),
      false,
    ).measurements;
    assert.equal(list.length, 4);
  });

  it('replaces repeated Doppler auto-measurements in sinus rhythm but keeps up to 5 distinct beats in AFib', () => {
    const strip = {
      kind: 'spectral' as const,
      acquisitionId: 9,
      x: 0,
      y: 300,
      width: 400,
      height: 150,
      columns: 200,
      headColumn: 100,
      secondsPerColumn: 0.015,
      topValue: 1.5,
      bottomValue: -1.5,
    };

    // Sinus rhythm: 4 clicks -> still 1 entry
    let sinus: Measurement[] = [];
    for (let beat = 1; beat <= 4; beat++) {
      sinus = mergeAutoMeasurement(
        sinus,
        makeMeasurement({
          id: `e-sinus-${beat}`,
          kind: 'velocity',
          measurementId: 'mitral-e',
          modality: 'pw',
          units: 'm/s',
          value: 0.8 + beat * 0.01,
          beatIndex: beat,
          frameId: beat * 30,
          captureStrip: { ...strip, acquisitionId: beat },
        }),
        false,
      ).measurements;
    }
    assert.equal(sinus.length, 1);
    assert.equal(sinus[0]!.beatIndex, 4);

    // AFib: 7 distinct beats -> capped at 5 most recent; repeating beat 7 replaces in place
    let afib: Measurement[] = [];
    for (let beat = 1; beat <= 7; beat++) {
      afib = mergeAutoMeasurement(
        afib,
        makeMeasurement({
          id: `e-afib-${beat}`,
          kind: 'velocity',
          measurementId: 'mitral-e',
          modality: 'pw',
          units: 'm/s',
          value: 0.8 + beat * 0.02,
          beatIndex: beat,
          frameId: beat * 30,
          captureStrip: { ...strip, acquisitionId: beat },
        }),
        true,
      ).measurements;
    }
    assert.equal(afib.length, 5);
    assert.deepEqual(afib.map((m) => m.beatIndex), [3, 4, 5, 6, 7]);

    const sameBeat = mergeAutoMeasurement(
      afib,
      makeMeasurement({
        id: 'e-afib-7-dup',
        kind: 'velocity',
        measurementId: 'mitral-e',
        modality: 'pw',
        units: 'm/s',
        value: 0.94,
        beatIndex: 7,
        frameId: 210,
        captureStrip: { ...strip, acquisitionId: 7 },
      }),
      true,
    );
    assert.equal(sameBeat.measurements.length, 5);
    assert.equal(sameBeat.replaced, true);
    assert.equal(sameBeat.measurements[4]!.id, 'e-afib-7-dup');
  });

  it('never deletes manual measurements when an automatic measurement is added', () => {
    const manual = makeMeasurement({ id: 'manual-la', userAssisted: false, frameId: 120 });
    const auto = makeMeasurement({ id: 'auto-la', userAssisted: true, frameId: 120 });
    const res = mergeAutoMeasurement([manual], auto, false);
    assert.equal(res.measurements.length, 2);
  });

  it('carries over cached PNG evidence when an identical frame auto-measurement is re-triggered', () => {
    const evidence = {
      png: 'data:image/png;base64,AAA',
      sector: { apexX: 1, apexY: 1, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, width: 100, height: 100, invertLR: false },
    };
    const first = makeMeasurement({ id: 'ed-1', measurementId: 'lv-edv-simpson', frameId: 90, evidence });
    const second = makeMeasurement({ id: 'ed-2', measurementId: 'lv-edv-simpson', frameId: 90 });
    const res = mergeAutoMeasurement([first], second, false);
    assert.equal(res.measurements.length, 1);
    assert.equal(res.record.evidence, evidence);
  });
});
