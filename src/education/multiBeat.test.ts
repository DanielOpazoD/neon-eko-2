import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Measurement } from '@/simulator/measurements/types';
import { aggregateAorticMeanGradient, aggregateValidProtocolMeasurement } from './multiBeat';

function aortic(view: string, beatIndex: number, value: number, gradient?: number): Measurement {
  const vti = gradient !== undefined;
  return {
    id: `${view}-${beatIndex}-${value}`, label: 'CW', measurementId: vti ? 'av-vti' : 'av-vmax',
    kind: vti ? 'vti' : 'velocity', value, units: vti ? 'cm' : 'm/s', modality: 'cw', sourceViewId: view,
    beatIndex, frameId: beatIndex, phase: 0.3, timeS: beatIndex, viewScore: 95, imageQualityScore: 95,
    derived: vti ? { meanGradientMmHg: gradient } : undefined,
    userAssisted: false, geometry: [], referenceGuidelineIds: [], createdAt: '',
  };
}

test('AS ranks windows by representative velocity, reuses that window for integral and gradient, and replaces duplicate beats', () => {
  const peaks = [aortic('a5c', 1, 4.4), aortic('a5c', 2, 4.6), aortic('a3c', 3, 3.2)];
  const traces = [aortic('a5c', 1, 70, 29), aortic('a5c', 1, 90, 40), aortic('a5c', 2, 100, 44), aortic('a3c', 3, 105, 50)];
  const ms = [...peaks, ...traces];
  assert.equal(aggregateValidProtocolMeasurement(ms, 'av-vmax')?.value, 4.5);
  assert.equal(aggregateValidProtocolMeasurement(ms, 'av-vti')?.value, 95);
  const mean = aggregateAorticMeanGradient(ms);
  assert.equal(mean?.value, 42);
  assert.equal(mean?.latest.sourceViewId, 'a5c');
  assert.equal(mean?.beatCount, 2);
  assert.equal(aggregateAorticMeanGradient([...peaks, traces.at(-1)!]), null);
  assert.equal(aggregateAorticMeanGradient(traces)?.value, 50);
  const envelopes = traces.map(m => ({ ...m, derived: { ...m.derived, vmaxMps: m.sourceViewId === 'a5c' ? 4.5 : 3.2 } }));
  assert.equal(aggregateAorticMeanGradient(envelopes)?.value, 42);
  const mixed = [...envelopes, aortic('a3c', 3, 3.2)];
  assert.equal(aggregateAorticMeanGradient(mixed)?.value, 42);
  assert.equal(aggregateValidProtocolMeasurement(mixed, 'av-vti')?.value, 95);
  assert.equal(aggregateValidProtocolMeasurement(mixed, 'av-vmax'), null, 'do not import a caliper from the losing window');
});

test('AS ignores a disqualified maximum and compares window means, not isolated high beats', () => {
  const invalid = { ...aortic('a3c', 1, 5), technique: { score: 0, findings: [
    { level: 'invalid' as const, code: 'alignment', message: 'Off axis' },
  ] } };
  const pw = { ...aortic('a3c', 4, 5.5), modality: 'pw' };
  const peaks = [aortic('a5c', 1, 4.2), aortic('a3c', 2, 3.5), aortic('a3c', 3, 4.5), invalid, pw];
  const selected = aggregateValidProtocolMeasurement(peaks, 'av-vmax');
  assert.equal(selected?.latest.sourceViewId, 'a5c');
  assert.equal(selected?.value, 4.2);
  assert.equal(selected?.beatCount, 1);
});
