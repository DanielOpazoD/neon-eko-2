import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { buildEducationalReport } from './report';
import { scoreMeasurements } from './scoring/scoring';

/** A measurement as the tools commit it: free (no protocol id) unless `measurementId` is given. */
function measurement(
  m: Pick<Measurement, 'kind' | 'value' | 'units' | 'modality'> & Partial<Measurement>,
): Measurement {
  return {
    id: `m-${m.kind}-${m.value}`,
    label: m.measurementId ?? 'Libre',
    measurementId: null,
    technique: null,
    sourceViewId: null,
    viewScore: 90,
    frameId: 1,
    phase: 0,
    timeS: 0,
    geometry: [],
    imageQualityScore: null,
    userAssisted: false,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
    ...m,
  };
}

describe('matching measurements with the model truth', () => {
  const afCase = makeAfTestCase();
  const af = computeGroundTruth(afCase);

  it('lets a free measurement stand only for a required one it can be: kind, units and modality', () => {
    // a free CW velocity, on the case's MR jet say: by kind alone it scored 100 as the septal e′ (5.5 cm/s)
    const cw = measurement({ kind: 'velocity', value: 5.0, units: 'm/s', modality: 'cw' });
    const rows = scoreMeasurements(afCase, af, [cw]).rows;
    for (const id of ['e-prime-septal', 'e-prime-lateral', 'mitral-e']) {
      const row = rows.find((r) => r.measurementId === id);
      assert.ok(row, id);
      assert.equal(row.measured, null, `a CW velocity in m/s is not the ${row.label}`);
      assert.equal(row.points, 0);
    }
    // the septal e′ taken where it is measured, TDI in cm/s, still stands for it in practice
    const tdi = measurement({
      kind: 'velocity',
      value: af.mitral.ePrimeSeptalCmps,
      units: 'cm/s',
      modality: 'tdi',
    });
    const septal = scoreMeasurements(afCase, af, [tdi]).rows.find(
      (r) => r.measurementId === 'e-prime-septal',
    );
    assert.equal(septal?.measured, af.mitral.ePrimeSeptalCmps);
    assert.equal(septal?.points, 100);
  });

  it('scores a low e′ within 0.5 cm/s even past its 12 %, and no other velocity', () => {
    // the septal e′ of a failing ventricle, 4 cm/s: 12 % is 0.48 cm/s, less than observers agree on
    const caseDef = {
      ...afCase,
      requiredMeasurements: [
        { measurementId: 'e-prime-septal', tolerancePct: 12 },
        { measurementId: 'mitral-e', tolerancePct: 12 },
      ],
    };
    const truth = { ...af, mitral: { ...af.mitral, ePrimeSeptalCmps: 4 } };
    const score = (measurementId: string, value: number, units: string, modality: Measurement['modality']) =>
      scoreMeasurements(caseDef, truth, [
        measurement({ kind: 'velocity', value, units, modality, measurementId }),
      ]).rows.find((r) => r.measurementId === measurementId)!;
    assert.equal(score('e-prime-septal', 4.49, 'cm/s', 'tdi').points, 100);
    const past = score('e-prime-septal', 4.6, 'cm/s', 'tdi');
    assert.ok(past.points < 100);
    assert.equal(past.comment, 'Error 15 % (tolerancia 12,5 %).');
    // a mitral E 12.3 % high is still outside its 12 %
    assert.ok(score('mitral-e', af.mitral.ePeakMps * 1.123, 'm/s', 'pw').points < 100);
    // and a higher e′ keeps its percentage: 0.5 cm/s is 9 % of 5.5
    const septal = { ...truth, mitral: { ...truth.mitral, ePrimeSeptalCmps: 5.5 } };
    const read = { kind: 'velocity', value: 5.5 * 1.13, units: 'cm/s', modality: 'tdi' } as const;
    const row = scoreMeasurements(caseDef, septal, [
      measurement({ ...read, measurementId: 'e-prime-septal' }),
    ]).rows.find((r) => r.measurementId === 'e-prime-septal')!;
    assert.equal(row.tolerancePct, 12);
    assert.ok(row.points < 100);
  });

  it('compares a protocol measurement only with a truth the case has: no A wave in AF', () => {
    assert.equal(af.mitral.aPeakMps, 0);
    for (const value of [0.3, 0]) {
      const a = measurement({
        kind: 'velocity',
        value,
        units: 'm/s',
        modality: 'pw',
        measurementId: 'mitral-a',
      });
      const row = buildEducationalReport([a], af, false).rows[0]!;
      assert.equal(row.truth, null, `A ${value} m/s`);
      assert.equal(row.deviation, null, `A ${value} m/s: no «+Infinity %» or «NaN %»`);
    }
    const e = measurement({
      kind: 'velocity',
      value: af.mitral.ePeakMps * 1.1,
      units: 'm/s',
      modality: 'pw',
      measurementId: 'mitral-e',
    });
    const row = buildEducationalReport([e], af, false).rows[0]!;
    assert.ok(row.truth?.endsWith('m/s'));
    assert.equal(row.deviation, '+10 %');
  });

  it('gives a free measurement no truth to compare with: it records no structure', () => {
    const t = computeGroundTruth(loadCaseById('normal-excellent-window'));
    const free = [
      measurement({ kind: 'linear', value: 3.4, units: 'cm', modality: '2d' }),
      measurement({ kind: 'velocity', value: 1.1, units: 'm/s', modality: 'cw' }),
      measurement({ kind: 'vti', value: 21, units: 'cm', modality: 'pw' }),
    ];
    for (const row of buildEducationalReport(free, t, false).rows) {
      assert.equal(row.truth, null, row.value);
      assert.equal(row.deviation, null, row.value);
    }
  });

  it('grades the colour M-mode Vp against the propagation velocity the inflow is built with, within 25 %', () => {
    const spec = getMeasurementSpec('cmm-vp')!;
    assert.equal(spec.tolerancePct, 25);
    // half-E isovelocity slopes read from the simulated strip (.claude/probe-doppler-cmm.test.ts): 56 and 24 cm/s
    for (const [caseId, vpCmps, read] of [
      ['normal-excellent-window', 66, 56.4],
      ['hfref-severe-mr', 24, 23.8],
    ] as const) {
      const base = loadCaseById(caseId);
      const t = computeGroundTruth(base);
      assert.equal(t.mitral.vpCmps, vpCmps, caseId);
      const caseDef: typeof base = {
        ...base,
        requiredMeasurements: [{ measurementId: 'cmm-vp', tolerancePct: spec.tolerancePct }],
      };
      const vp = (value: number): Measurement =>
        measurement({ kind: 'velocity', value, units: 'cm/s', modality: 'cmm', measurementId: 'cmm-vp' });
      const inside = scoreMeasurements(caseDef, t, [vp(read)]).rows[0]!;
      assert.equal(inside.truth, vpCmps);
      assert.equal(inside.points, 100, `${caseId}: ${inside.comment}`);
      const outside = scoreMeasurements(caseDef, t, [vp(vpCmps * 0.7)]).rows[0]!;
      assert.ok(outside.points < 100, `${caseId}: 30 % low is outside the tolerance`);
    }
    // the report lists Vp as any protocol measurement, with its truth and deviation
    const normal = computeGroundTruth(loadCaseById('normal-excellent-window'));
    const row = buildEducationalReport(
      [measurement({ kind: 'velocity', value: 56.1, units: 'cm/s', modality: 'cmm', measurementId: 'cmm-vp' })],
      normal,
      false,
    ).rows[0]!;
    assert.equal(row.truth, '66.0 cm/s');
    assert.equal(row.deviation, '-15 %');
  });
});
