import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { expectedFindings } from './impression';
import {
  aggregateProtocolMeasurement,
  aggregateValidProtocolMeasurement,
  hasInvalidTechnique,
  NON_BEAT_AVERAGED_IDS,
} from './multiBeat';
import { deriveCalculations, pathologyImpressions } from './report';
import { biplanePlanes, biplaneVolume, lvSimpsonStudy } from './simpsonStudy';
import { scoreMeasurements, truthForMeasurement, type MeasurementScoreRow } from './scoring/scoring';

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
    for (const id of ['e-prime-septal', 'e-prime-lateral']) {
      const row = rows.find((r) => r.measurementId === id);
      assert.ok(row, id);
      assert.equal(row.measured, null, `a CW velocity in m/s is not the ${row.label}`);
      assert.equal(row.points, 0);
    }
    // a CW E is taken across a stenotic mitral valve, so a CW velocity can stand for E; the MR jet still scores nothing
    const e = rows.find((r) => r.measurementId === 'mitral-e');
    assert.equal(e?.measured, 5.0);
    assert.equal(e?.points, 0);
    // but not one from a view that does not show the mitral inflow: an A5C aortic Vmax at E's value is no E
    const aortic = measurement({ kind: 'velocity', value: af.mitral.ePeakMps, units: 'm/s', modality: 'cw', sourceViewId: 'a5c' });
    const fromA5c = scoreMeasurements(afCase, af, [aortic]).rows.find((r) => r.measurementId === 'mitral-e');
    assert.equal(fromA5c?.measured, null);
    assert.equal(fromA5c?.points, 0);
    const fromA4c = scoreMeasurements(afCase, af, [{ ...aortic, sourceViewId: 'a4c' }]).rows.find(
      (r) => r.measurementId === 'mitral-e',
    );
    assert.equal(fromA4c?.measured, af.mitral.ePeakMps);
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
    // a truth of zero divided the deviation by zero: «0.00 m/s · +Infinity %», or «NaN %» for 0.00 measured
    const onlyA = { ...afCase, requiredMeasurements: [{ measurementId: 'mitral-a', tolerancePct: 12 }] };
    for (const value of [0.3, 0]) {
      const a = measurement({
        kind: 'velocity',
        value,
        units: 'm/s',
        modality: 'pw',
        measurementId: 'mitral-a',
      });
      assert.equal(truthForMeasurement('mitral-a', a, af), null, `A ${value} m/s`);
      assert.deepEqual(scoreMeasurements(onlyA, af, [a]).rows, [], `A ${value} m/s: no row to divide by zero`);
    }
    const e = measurement({
      kind: 'velocity',
      value: af.mitral.ePeakMps * 1.1,
      units: 'm/s',
      modality: 'pw',
      measurementId: 'mitral-e',
    });
    const truth = truthForMeasurement('mitral-e', e, af)!;
    assert.equal(truth.units, 'm/s');
    assert.ok(Math.abs((e.value - truth.value) / truth.value - 0.1) < 1e-9, `${truth.value} m/s`);
  });

  it('scores the mitral E against its end-expiratory value, whatever the respiration mode', () => {
    // ASE measures the inflow at end-expiration. In free breathing the tamponade's mean E (0.62) sits 18 % under its
    // expiratory beat (0.75): a correct expiratory E failed by +21 %, and the score changed with the mode at scoring time
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const fixed = computeGroundTruth(tamp);
    const free = computeGroundTruth(tamp, undefined, { breathing: true });
    assert.ok(free.mitral.ePeakMps < fixed.mitral.ePeakMps * 0.85, 'the free-breathing mean E falls');
    assert.equal(free.mitral.ePeakEndExpiratoryMps, fixed.mitral.ePeakMps);
    // the report's model line shows that E beside its E/e′: both end-expiratory, as the scored row
    assert.equal(free.mitral.eOverEPrimeAvg, fixed.mitral.eOverEPrimeAvg);
    const e = (value: number) =>
      measurement({ kind: 'velocity', value, units: 'm/s', modality: 'pw', measurementId: 'mitral-e' });
    const row = (t: typeof fixed, value: number) =>
      scoreMeasurements(tamp, t, [e(value)]).rows.find((r) => r.measurementId === 'mitral-e')!;
    for (const t of [fixed, free]) {
      const expiratory = row(t, 0.75);
      assert.equal(expiratory.truth, fixed.mitral.ePeakMps);
      assert.equal(expiratory.points, 100, expiratory.comment);
      // the inspiratory beat (−35 %) is not the E the case asks for
      assert.ok(row(t, 0.49).points < 100);
    }
  });

  it('keeps tamponade EF normal (56.8 %) and MS pathology impression stable in free breathing via SimulatorCore', () => {
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const fixed = computeGroundTruth(tamp);
    const inp = baseInput();
    const core = new SimulatorCore(tamp, inp);
    try {
      core.setInput({ ...inp, patient: { ...inp.patient, respiration: 'free-breathing' } });
      assert.equal(core.truth.lv.efPct, fixed.lv.efPct);
      assert.ok(Math.abs(core.truth.lv.efPct - 56.82) < 0.1, `EF=${core.truth.lv.efPct}`);
      assert.ok(Math.abs(core.truth.lv.strokeVolumeMl - (core.truth.lv.edvMl - core.truth.lv.esvMl)) < 1e-9);
      assert.ok(expectedFindings(core.truth).includes('ef-normal'));
      assert.ok(!expectedFindings(core.truth).includes('ef-mild'));
      // live breathing-modulated Doppler flow still drops under free breathing
      assert.ok(core.truth.lvot.vtiCm < fixed.lvot.vtiCm * 0.9);
      assert.ok(core.truth.mitral.ePeakMps < fixed.mitral.ePeakMps * 0.85);
    } finally {
      core.dispose();
    }
    const ms = loadCaseById('mitral-stenosis-severe');
    assert.deepEqual(
      pathologyImpressions(computeGroundTruth(ms, undefined, { breathing: true })),
      pathologyImpressions(computeGroundTruth(ms, undefined, { breathing: false })),
    );
  });

  it('reads free-breathing beats at end-expiration and reports the inspiratory fall of E', () => {
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const free = computeGroundTruth(tamp, undefined, { breathing: true });
    const beats = (values: number[], respiration: string) =>
      values.map((value, i) =>
        measurement({
          id: `e${i}`, kind: 'velocity', value, units: 'm/s', modality: 'pw', measurementId: 'mitral-e', beatIndex: 10 + i,
          acquisition: { patient: { position: 'left-lateral', respiration, headElevationDeg: 0 } } as Measurement['acquisition'],
        }),
      );
    // the learning objective's expiratory and inspiratory beats: averaged, 0.62 m/s scored 93
    const pair = beats([0.75, 0.49], 'free-breathing');
    const agg = aggregateProtocolMeasurement(pair, 'mitral-e')!;
    assert.equal(agg.value, 0.75);
    assert.ok(Math.abs(agg.respiratoryVariationPct! - 34.7) < 0.1);
    assert.equal(scoreMeasurements(tamp, free, pair).rows.find((r) => r.measurementId === 'mitral-e')!.points, 100);
    const variation = deriveCalculations(pair).find((d) => d.id === 'mitral-e-variation')!;
    assert.equal(variation.value, '35 %');
    assert.equal(variation.inputs, 'E 0.75 → 0.49 m/s (2 lat.)');
    // held expiration still averages, with no variation row
    const held = beats([0.75, 0.49], 'expiration');
    assert.ok(Math.abs(aggregateProtocolMeasurement(held, 'mitral-e')!.value - 0.62) < 1e-9);
    assert.ok(!deriveCalculations(held).some((d) => d.id === 'mitral-e-variation'));
    // one beat has no variation; the normal case falls about 16 %
    assert.equal(aggregateProtocolMeasurement(pair.slice(0, 1), 'mitral-e')!.respiratoryVariationPct, undefined);
    const normal = deriveCalculations(beats([0.80, 0.674], 'free-breathing')).find((d) => d.id === 'mitral-e-variation');
    assert.equal(normal?.value, '16 %');
    // the pulmonary venous D follows E with each breath, so it is read at end-expiration too; held, it averages
    const pvD = (values: number[], respiration: string) =>
      beats(values, respiration).map((m) => ({ ...m, measurementId: 'pv-d' }));
    assert.equal(aggregateProtocolMeasurement(pvD([0.54, 0.36], 'free-breathing'), 'pv-d')!.value, 0.54);
    assert.ok(Math.abs(aggregateProtocolMeasurement(pvD([0.54, 0.36], 'expiration'), 'pv-d')!.value - 0.45) < 1e-9);
    // tricuspid E rises on inspiration: end-expiratory value is the minimum, variation is 100·(max − min)/min (> 60 % in tamponade)
    const tvE = (values: number[], respiration: string) =>
      beats(values, respiration).map((m) => ({ ...m, measurementId: 'tricuspid-e', label: 'Onda E tricuspídea' }));
    const tvPair = tvE([0.75, 1.26], 'free-breathing');
    const tvAgg = aggregateProtocolMeasurement(tvPair, 'tricuspid-e')!;
    assert.equal(tvAgg.value, 0.75);
    assert.ok(Math.abs(tvAgg.respiratoryVariationPct! - 68) < 0.1);
    const tvVar = deriveCalculations(tvPair).find((d) => d.id === 'tricuspid-e-variation')!;
    assert.equal(tvVar.value, '68 %');
    assert.equal(tvVar.formula, '(E insp − E esp) / E esp');
    assert.equal(tvVar.inputs, 'E 0.75 → 1.26 m/s (2 lat.)');
    // held expiration averages tricuspid E with no variation row
    const tvHeld = tvE([0.75, 1.26], 'expiration');
    assert.ok(Math.abs(aggregateProtocolMeasurement(tvHeld, 'tricuspid-e')!.value - 1.005) < 1e-9);
    assert.ok(!deriveCalculations(tvHeld).some((d) => d.id === 'tricuspid-e-variation'));
  });

  it('keeps a whole free-breathing breath, up to 8 beats, and the usual 5 when a held beat is among them', () => {
    const beats = (values: number[], respiration: (i: number) => string, measurementId = 'mitral-e', caseId?: string) =>
      values.map((value, i) =>
        measurement({
          id: `b${i}`, kind: 'velocity', value, units: 'm/s', modality: 'pw', measurementId, beatIndex: 20 + i,
          acquisition: { caseId, patient: { position: 'left-lateral', respiration: respiration(i), headElevationDeg: 0 } } as Measurement['acquisition'],
        }),
      );
    // consecutive tamponade beats on the HIGH-tier PW strip (108 lpm): the last five alone read 22 %, under the 25 % limit
    const strip = [0.73, 0.73, 0.62, 0.50, 0.49, 0.54, 0.63];
    const free = aggregateProtocolMeasurement(beats(strip, () => 'free-breathing'), 'mitral-e')!;
    assert.equal(free.beatCount, 7);
    assert.equal(free.value, 0.73);
    assert.ok(Math.abs(free.respiratoryVariationPct! - 32.9) < 0.1);
    const eight = aggregateProtocolMeasurement(beats([...strip, 0.70, 0.74], () => 'free-breathing'), 'mitral-e')!;
    assert.deepEqual([eight.beatCount, eight.value], [8, 0.74]);
    // held expiration averages the last five, as before
    const held = aggregateProtocolMeasurement(beats(strip, () => 'expiration'), 'mitral-e')!;
    assert.equal(held.beatCount, 5);
    assert.equal(held.respiratoryVariationPct, undefined);
    // a mixed run: two held beats among the last eight fall back to five
    const mixed = aggregateProtocolMeasurement(beats([...strip, 0.70], (i) => (i >= 6 ? 'expiration' : 'free-breathing')), 'mitral-e')!;
    assert.equal(mixed.beatCount, 5);
    assert.equal(mixed.respiratoryVariationPct, undefined);
    // held beats only before the last five: the five free ones still read their end-expiratory max
    const older = aggregateProtocolMeasurement(beats([0.7, 0.7, 0.7, ...strip.slice(-5)], (i) => (i < 3 ? 'expiration' : 'free-breathing')), 'mitral-e')!;
    assert.deepEqual([older.beatCount, older.value], [5, 0.63]);
    assert.ok(Math.abs(older.respiratoryVariationPct! - 22.2) < 0.1);
    // the pulmonary venous D keeps the whole breath too
    const pvD = aggregateProtocolMeasurement(beats([...strip, 0.70], () => 'free-breathing', 'pv-d'), 'pv-d')!;
    assert.deepEqual([pvD.beatCount, pvD.value], [8, 0.73]);
    // atrial fibrillation averages five beats whatever the breathing
    const af = makeAfTestCase();
    CASE_INPUTS.push(af);
    try {
      const fa = aggregateProtocolMeasurement(beats([...strip, 0.70], () => 'free-breathing', 'mitral-e', af.id), 'mitral-e')!;
      assert.equal(fa.beatCount, 5);
      assert.equal(fa.respiratoryVariationPct, undefined);
      assert.ok(Math.abs(fa.value - 0.572) < 1e-9);
    } finally {
      CASE_INPUTS.splice(CASE_INPUTS.indexOf(af), 1);
    }
  });

  it('grades the colour M-mode Vp against the propagation velocity the inflow is built with, within 25 %', () => {
    const spec = getMeasurementSpec('cmm-vp')!;
    assert.equal(spec.tolerancePct, 25);
    // reads inside the band the half-E front gives on the simulated strip (about 56-74 cm/s normal, 24-27 HFrEF)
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
    // Vp is compared by its id, as any protocol measurement
    const normal = computeGroundTruth(loadCaseById('normal-excellent-window'));
    const vp = measurement({ kind: 'velocity', value: 56.1, units: 'cm/s', modality: 'cmm', measurementId: 'cmm-vp' });
    const truth = truthForMeasurement('cmm-vp', vp, normal)!;
    assert.equal(truth.value, 66);
    assert.equal(truth.units, 'cm/s');
    assert.equal(Math.round(((vp.value - truth.value) / truth.value) * 100), -15);
  });
});

describe('scoring the Simpson and atrial volumes', () => {
  /** A calibrated elliptical trace, as the volume tools commit it. */
  const trace = (measurementId: string, view: 'a4c' | 'a2c', rxCm: number, ryCm: number, value: number): Measurement => {
    const pxPerCm = 20;
    return measurement({
      id: `${measurementId}-${view}`, measurementId, kind: 'volume', value, units: 'mL', modality: '2d',
      sourceViewId: view,
      geometry: Array.from({ length: 48 }, (_, i) => {
        const a = (i / 48) * Math.PI * 2;
        return { x: 200 + rxCm * pxPerCm * Math.cos(a), y: 200 + ryCm * pxPerCm * Math.sin(a) };
      }),
      captureSector: { width: 400, height: 400, apexX: 200, apexY: 10, pxPerCm, depthCm: 16, sectorRad: 1.4, invertLR: false },
    });
  };

  it('scores the biplane value the report shows, whichever plane was traced last', () => {
    const base = loadCaseById('hfref-severe-mr');
    const t = computeGroundTruth(base);
    const ids = ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume'];
    const caseDef: typeof base = { ...base, requiredMeasurements: ids.map((measurementId) => ({ measurementId, tolerancePct: 18 })) };
    for (const id of ids) {
      const four = trace(id, 'a4c', 2.6, 4.4, 274);
      const two = trace(id, 'a2c', 2.2, 4.2, 240);
      const bi = biplaneVolume([four, two], id)!.volumeMl;
      for (const order of [[four, two], [two, four]]) {
        const row = scoreMeasurements(caseDef, t, order).rows.find((r) => r.measurementId === id)!;
        assert.equal(row.measured, bi, `${id}, ${order[1]!.sourceViewId} last`);
        assert.match(row.comment, /Biplano\./);
      }
      // one plane still scores itself
      const single = scoreMeasurements(caseDef, t, [two]).rows.find((r) => r.measurementId === id)!;
      assert.equal(single.measured, 240);
      assert.doesNotMatch(single.comment, /Biplano/);
    }
  });

  it('scores a biplane volume with its worse plane, whichever was traced last', () => {
    const base = loadCaseById('hfref-severe-mr');
    const t = computeGroundTruth(base);
    const ids = ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume'];
    // a tolerance wide enough that the points are the technique's alone
    const caseDef: typeof base = { ...base, requiredMeasurements: ids.map((measurementId) => ({ measurementId, tolerancePct: 1000 })) };
    const invalid = { code: 'foreshortening', level: 'invalid' as const, message: 'Ápex acortado.' };
    for (const id of ids) {
      const four = { ...trace(id, 'a4c', 2.6, 4.4, 274), technique: { score: 0.3, findings: [invalid] }, viewScore: 60 };
      const two = { ...trace(id, 'a2c', 2.2, 4.2, 240), technique: { score: 1, findings: [] }, viewScore: 90 };
      // the same row in either order, but for the trace «Ver trazado» opens (the latest)
      const [a, b] = [[four, two], [two, four]].map((order) => {
        const { sourceId: _, ...row } = scoreMeasurements(caseDef, t, order).rows.find((r) => r.measurementId === id)!;
        return row;
      });
      assert.deepEqual(a, b, id);
      assert.equal(a!.points, 30, id);
      assert.equal(a!.technicallyValid, false, id);
      assert.equal(a!.viewScore, 60, id);
      assert.equal(a!.note, invalid.message, id);
    }
  });

  it('picks the penalized biplane sourceId even when untraced, and guards biplane against invalid and cross-study planes', () => {
    const base = loadCaseById('hfref-severe-mr');
    const t = computeGroundTruth(base);
    const id = 'lv-edv-simpson';
    const caseDef: typeof base = { ...base, requiredMeasurements: [{ measurementId: id, tolerancePct: 1000 }] };
    const evidence = { png: 'data:image/jpeg;base64,AA==' } as Measurement['evidence'];
    const invalid = { code: 'foreshortening', level: 'invalid' as const, message: 'Ápex acortado.' };
    const warn = { code: 'alignment', level: 'warn' as const, message: 'Leve acortamiento.' };

    // Untraced penalized plane vs traced clean plane: sourceId must point to the penalized plane in both orders
    const badUntraced = { ...trace(id, 'a4c', 2.6, 4.4, 274), technique: { score: 0.3, findings: [invalid] }, viewScore: 60 };
    const cleanTraced = { ...trace(id, 'a2c', 2.2, 4.2, 240), technique: { score: 1, findings: [] }, viewScore: 90, evidence };
    for (const order of [[badUntraced, cleanTraced], [cleanTraced, badUntraced]]) {
      const row = scoreMeasurements(caseDef, t, order).rows[0]!;
      assert.equal(row.sourceId, badUntraced.id);
      assert.equal(row.points, 30);
      assert.equal(row.technicallyValid, false);
      assert.equal(row.note, invalid.message);
    }
    // Report/console biplane helpers exclude invalid planes by default, while scoring opts in via includeInvalid
    assert.equal(biplaneVolume([badUntraced, cleanTraced], id), null);
    assert.equal(biplanePlanes([badUntraced, cleanTraced], id).a4c, null);
    assert.ok(biplaneVolume([badUntraced, cleanTraced], id, { includeInvalid: true }) !== null);

    // Without technique, low viewScore (< 50) penalizes and wins sourceId even when untraced
    const lowView = { ...trace(id, 'a4c', 2.6, 4.4, 274), technique: null, viewScore: 40 };
    const okView = { ...trace(id, 'a2c', 2.2, 4.2, 240), technique: null, viewScore: 90, evidence };
    for (const order of [[lowView, okView], [okView, lowView]]) {
      const row = scoreMeasurements(caseDef, t, order).rows[0]!;
      assert.equal(row.sourceId, lowView.id);
      assert.equal(row.technicallyValid, false);
    }

    // Equal technique penalty tie-breaks by evidence then newest
    const warnTraced = { ...trace(id, 'a4c', 2.6, 4.4, 274), technique: { score: 0.75, findings: [warn] }, evidence };
    const warnUntraced = { ...trace(id, 'a2c', 2.2, 4.2, 240), technique: { score: 0.75, findings: [warn] } };
    assert.equal(scoreMeasurements(caseDef, t, [warnTraced, warnUntraced]).rows[0]!.sourceId, warnTraced.id);
    const warnTraced2 = { ...warnUntraced, evidence };
    assert.equal(scoreMeasurements(caseDef, t, [warnTraced, warnTraced2]).rows[0]!.sourceId, warnTraced2.id);

    // Clean biplane falls back to newest traced plane
    const cleanA4c = { ...trace(id, 'a4c', 2.6, 4.4, 274), technique: { score: 1, findings: [] }, evidence };
    const cleanA2cUntraced = { ...trace(id, 'a2c', 2.2, 4.2, 240), technique: { score: 1, findings: [] } };
    assert.equal(scoreMeasurements(caseDef, t, [cleanA4c, cleanA2cUntraced]).rows[0]!.sourceId, cleanA4c.id);

    // Cross-study planes must never combine into biplane volume or LV Simpson EF
    const study1 = { caseId: base.id, sessionEpoch: 1 } as Measurement['acquisition'];
    const study2 = { caseId: base.id, sessionEpoch: 2 } as Measurement['acquisition'];
    const ed4Old = { ...trace('lv-edv-simpson', 'a4c', 2.6, 4.4, 274), acquisition: study1 };
    const es4Old = { ...trace('lv-esv-simpson', 'a4c', 2.0, 3.8, 190), acquisition: study1 };
    const ed2New = { ...trace('lv-edv-simpson', 'a2c', 2.2, 4.2, 240), acquisition: study2 };
    const es2New = { ...trace('lv-esv-simpson', 'a2c', 1.8, 3.6, 160), acquisition: study2 };
    assert.equal(biplaneVolume([ed4Old, ed2New], 'lv-edv-simpson'), null);
    assert.equal(biplaneVolume([ed4Old, ed2New], 'lv-edv-simpson', { includeInvalid: true }), null);
    const lvCross = lvSimpsonStudy([ed4Old, es4Old, ed2New]);
    assert.equal(lvCross.a4c, null);
    assert.equal(lvCross.edBiplane, null);
    assert.equal(lvCross.biplane, null);
    const lvNewSingle = lvSimpsonStudy([ed4Old, es4Old, ed2New, es2New]);
    assert.equal(lvNewSingle.biplane, null);
    assert.equal(lvNewSingle.single?.view, 'a2c');
  });
});

describe('invalid TR Vmax scoring and invalid-technique helper', () => {
  it('scores an invalid TR Vmax with its penalty and note instead of dropping it or letting a free CW hijack it', () => {
    const phCase = loadCaseById('pulmonary-hypertension-rv');
    const phTruth = computeGroundTruth(phCase);
    const trTruth = phTruth.rightHeart.trVmaxMps!;
    const invalidFinding = { code: 'placement', level: 'invalid' as const, message: 'Chorro incorrecto.' };
    const invalidTr = measurement({
      id: 'tr-invalid',
      measurementId: 'tr-vmax',
      kind: 'velocity',
      value: trTruth,
      units: 'm/s',
      modality: 'cw',
      sourceViewId: 'a4c',
      technique: { score: 0.25, findings: [invalidFinding] },
    });
    const freeCw = measurement({
      id: 'free-cw',
      measurementId: null,
      kind: 'velocity',
      value: trTruth,
      units: 'm/s',
      modality: 'cw',
      sourceViewId: 'a4c',
    });

    assert.equal(hasInvalidTechnique(invalidTr), true);
    assert.equal(hasInvalidTechnique(freeCw), false);
    assert.equal(hasInvalidTechnique({ technique: undefined }), false);
    assert.equal(
      hasInvalidTechnique({ technique: { score: 0.75, findings: [{ code: 'alignment', level: 'warn', message: 'warn' }] } }),
      false,
    );

    assert.equal(aggregateProtocolMeasurement([invalidTr], 'tr-vmax')?.latest.id, invalidTr.id);
    assert.equal(aggregateValidProtocolMeasurement([invalidTr], 'tr-vmax'), null);

    const row = scoreMeasurements(phCase, phTruth, [invalidTr, freeCw]).rows.find((r) => r.measurementId === 'tr-vmax')!;
    assert.equal(row.measured, trTruth);
    assert.equal(row.technicallyValid, false);
    assert.equal(row.points, 25);
    assert.equal(row.note, invalidFinding.message);
    assert.equal(row.sourceId, invalidTr.id);

    // Adding a valid TR capture prefers the valid beat for both scoring and valid aggregation
    const validTr = measurement({
      id: 'tr-valid',
      measurementId: 'tr-vmax',
      kind: 'velocity',
      value: trTruth,
      units: 'm/s',
      modality: 'cw',
      sourceViewId: 'a4c',
      technique: { score: 1, findings: [] },
    });
    assert.equal(aggregateValidProtocolMeasurement([invalidTr, validTr], 'tr-vmax')?.latest.id, validTr.id);
    const cleanRow = scoreMeasurements(phCase, phTruth, [invalidTr, validTr]).rows.find((r) => r.measurementId === 'tr-vmax')!;
    assert.equal(cleanRow.technicallyValid, true);
    assert.equal(cleanRow.points, 100);
    assert.equal(cleanRow.note, null);
    assert.equal(cleanRow.sourceId, validTr.id);
  });
});

describe('the measurement a score row scored', () => {
  it('names it for «Ver trazado»: the newest traced beat of an item, the free value that stood for it, none unmeasured', () => {
    const base = loadCaseById('normal-excellent-window');
    const t = computeGroundTruth(base);
    const caseDef: typeof base = {
      ...base,
      requiredMeasurements: ['lv-edd', 'mitral-e', 'tapse'].map((measurementId) => ({ measurementId, tolerancePct: 10 })),
    };
    const evidence = { png: 'data:image/jpeg;base64,AA==' } as Measurement['evidence'];
    const edd = measurement({ id: 'edd', kind: 'linear', value: t.lv.eddCm, units: 'cm', modality: '2d', measurementId: 'lv-edd', evidence });
    // three beats of E: the newest has no stored trace, so the row opens the one before, as the report's row does
    const e = (id: string, beatIndex: number, traced: boolean) =>
      measurement({ id, kind: 'velocity', value: t.mitral.ePeakMps, units: 'm/s', modality: 'pw', measurementId: 'mitral-e', beatIndex, ...(traced ? { evidence } : {}) });
    const rows = scoreMeasurements(caseDef, t, [edd, e('e1', 1, true), e('e2', 2, true), e('e3', 3, false)]).rows;
    const source = (id: string) => rows.find((r) => r.measurementId === id)?.sourceId;
    assert.equal(source('lv-edd'), 'edd');
    assert.equal(source('mitral-e'), 'e2');
    assert.equal(source('tapse'), null);
    // a free M-mode caliper matched to TAPSE
    const free = measurement({ id: 'free', kind: 'linear', value: t.rightHeart.tapseCm, units: 'cm', modality: 'm-mode', sourceViewId: 'a4c' });
    const matched = scoreMeasurements(caseDef, t, [free]).rows.find((r) => r.measurementId === 'tapse');
    assert.equal(matched?.measured, t.rightHeart.tapseCm);
    assert.equal(matched?.sourceId, 'free');
  });

  it('takes an averaged row\'s note and «Ver trazado» from the beat that cost the points, whichever came last', () => {
    const base = loadCaseById('normal-excellent-window');
    const t = computeGroundTruth(base);
    const caseDef: typeof base = { ...base, requiredMeasurements: [{ measurementId: 'mitral-e', tolerancePct: 10 }] };
    const evidence = { png: 'data:image/jpeg;base64,AA==' } as Measurement['evidence'];
    const warn = { code: 'alignment', level: 'warn' as const, message: 'Ángulo haz–flujo 26°: la velocidad se subestima un 10 % (cos θ).' };
    const e = (id: string, beatIndex: number, misaligned: boolean, traced = true) =>
      measurement({
        id, kind: 'velocity', value: t.mitral.ePeakMps, units: 'm/s', modality: 'pw', measurementId: 'mitral-e', beatIndex,
        ...(traced ? { evidence } : {}),
        technique: misaligned ? { score: 0.75, findings: [warn] } : { score: 1, findings: [] },
      });
    const row = (ms: Measurement[]) => scoreMeasurements(caseDef, t, ms).rows.find((r) => r.measurementId === 'mitral-e')!;
    const first = row([e('e1', 1, true), e('e2', 2, false), e('e3', 3, false)]);
    const last = row([e('e1', 1, false), e('e2', 2, false), e('e3', 3, true)]);
    assert.equal(first.points, last.points);
    assert.ok(first.points < 100);
    assert.equal(first.note, warn.message);
    assert.equal(first.sourceId, 'e1');
    assert.equal(last.note, warn.message);
    assert.equal(last.sourceId, 'e3');
    // a tie with an untraced newer beat: the traced one, so the trace opened says what the note says
    const tie = row([e('e1', 1, true), e('e2', 2, true, false), e('e3', 3, false)]);
    assert.equal(tie.note, warn.message);
    assert.equal(tie.sourceId, 'e1');
    // no beat cost points: no note, and the newest trace
    const clean = row([e('e1', 1, false), e('e2', 2, false), e('e3', 3, false)]);
    assert.equal(clean.note, null);
    assert.equal(clean.sourceId, 'e3');
  });

  it('types a row archived before it, which has none (checked by tsc)', () => {
    const archived: MeasurementScoreRow = {
      measurementId: 'tapse', label: 'TAPSE', truth: 2, units: 'cm', measured: 2, errorPct: 0, tolerancePct: 10,
      viewScore: 90, technicallyValid: true, points: 100, comment: 'Dentro de tolerancia.', note: null,
    };
    assert.equal(archived.sourceId, undefined);
  });
});

describe('biplane validity alignment, IVC non-averaging, and study isolation in scoring', () => {
  const trace = (measurementId: string, view: 'a4c' | 'a2c', rxCm: number, ryCm: number, value: number): Measurement => {
    const pxPerCm = 20;
    return measurement({
      id: `${measurementId}-${view}-${value}`, measurementId, kind: 'volume', value, units: 'mL', modality: '2d',
      sourceViewId: view,
      geometry: Array.from({ length: 48 }, (_, i) => {
        const a = (i / 48) * Math.PI * 2;
        return { x: 200 + rxCm * pxPerCm * Math.cos(a), y: 200 + ryCm * pxPerCm * Math.sin(a) };
      }),
      captureSector: { width: 400, height: 400, apexX: 200, apexY: 10, pxPerCm, depthCm: 16, sectorRad: 1.4, invertLR: false },
    });
  };

  it('prefers valid biplane volumes over a later invalid plane so scoring matches the report', () => {
    const base = loadCaseById('hfref-severe-mr');
    const t = computeGroundTruth(base);
    const ids = ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume'] as const;
    const caseDef: typeof base = { ...base, requiredMeasurements: ids.map((measurementId) => ({ measurementId, tolerancePct: 1000 })) };
    const invalid = { code: 'foreshortening', level: 'invalid' as const, message: 'Ápex acortado.' };

    for (const id of ids) {
      const goodA4c = { ...trace(id, 'a4c', 2.6, 4.4, 240), technique: { score: 1, findings: [] }, viewScore: 92 };
      const goodA2c = { ...trace(id, 'a2c', 2.2, 4.2, 220), technique: { score: 1, findings: [] }, viewScore: 90 };
      const badLaterA4c = { ...trace(id, 'a4c', 1.4, 2.5, 90), technique: { score: 0.3, findings: [invalid] }, viewScore: 55 };
      const ms = [goodA4c, goodA2c, badLaterA4c];
      const reportBi = biplaneVolume(ms, id)!;
      assert.ok(reportBi);
      const row = scoreMeasurements(caseDef, t, ms).rows.find((r) => r.measurementId === id)!;
      assert.equal(row.measured, reportBi.volumeMl, id);
      assert.equal(row.technicallyValid, true, id);
      assert.equal(row.points, 100, id);
      assert.equal(row.note, null, id);
    }
  });

  it('does not beat-average ivc-diameter or ivc-diameter-inspiration (latest valid wins)', () => {
    assert.equal(NON_BEAT_AVERAGED_IDS.has('ivc-diameter'), true);
    assert.equal(NON_BEAT_AVERAGED_IDS.has('ivc-diameter-inspiration'), true);
    for (const id of ['ivc-diameter', 'ivc-diameter-inspiration'] as const) {
      const m1 = measurement({ id: `${id}-1`, measurementId: id, kind: 'linear', value: 1.6, units: 'cm', modality: '2d', beatIndex: 1 });
      const m2 = measurement({ id: `${id}-2`, measurementId: id, kind: 'linear', value: 2.3, units: 'cm', modality: '2d', beatIndex: 2 });
      const agg = aggregateProtocolMeasurement([m1, m2], id)!;
      assert.equal(agg.isAveraged, false, id);
      assert.equal(agg.beatCount, 1, id);
      assert.equal(agg.value, 2.3, id);
      assert.equal(agg.latest.id, m2.id, id);
    }
  });

  it('scopes free measurements and exam-free notes in scoring to currentStudy only', () => {
    const base = loadCaseById('normal-excellent-window');
    const t = computeGroundTruth(base);
    const caseDef: typeof base = {
      ...base,
      requiredMeasurements: [{ measurementId: 'tapse', tolerancePct: 10 }],
    };
    const epoch1 = { caseId: base.id, sessionEpoch: 1, anatomy: 'analytic' } as Measurement['acquisition'];
    const epoch2 = { caseId: base.id, sessionEpoch: 2, anatomy: 'analytic' } as Measurement['acquisition'];
    const oldFreeTapse = measurement({
      id: 'free-old',
      measurementId: null,
      kind: 'linear',
      value: t.rightHeart.tapseCm,
      units: 'cm',
      modality: 'm-mode',
      sourceViewId: 'a4c',
      acquisition: epoch1,
    });
    const newUnrelated = measurement({
      id: 'new-edd',
      measurementId: 'lv-edd',
      kind: 'linear',
      value: t.lv.eddCm,
      units: 'cm',
      modality: '2d',
      sourceViewId: 'plax',
      acquisition: epoch2,
    });
    const practiceRow = scoreMeasurements(caseDef, t, [oldFreeTapse, newUnrelated], { freeMeasurements: true }).rows[0]!;
    assert.equal(practiceRow.measured, null);
    assert.equal(practiceRow.points, 0);
    const examRow = scoreMeasurements(caseDef, t, [oldFreeTapse, newUnrelated], { freeMeasurements: false }).rows[0]!;
    assert.equal(examRow.measured, null);
    assert.equal(examRow.note, null);
  });
});
