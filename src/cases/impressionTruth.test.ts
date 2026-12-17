import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { lvMassDevereuxG } from '@/clinical/formulas';
import { expectedFindings } from '@/education/impression';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { inflowRespiratoryVariation } from '@/simulator/cardiac-cycle/respiration';
import { computeGroundTruth, type StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { listCases, loadCaseById } from '.';

/**
 * The case's own conclusion, «Conclusión del caso» once the impression is corrected, is written by hand: its numbers
 * must be the model's, or a retuned case teaches one value and shows another. The MVP read «FEVI ≈ 65 %» beside a model
 * FEVI the report prints as 67 %.
 */
const num = (text: string) => Number(text.replace(',', '.'));

/** Each «≈» quantity the conclusions cite, and the model value it stands for (the aortic one in an AR sentence). */
const CITED: { label: string; pattern: RegExp; truth: (t: StructuredEchoTruth, line: string) => number | null }[] = [
  { label: 'ORE', pattern: /ORE ≈ (\d+(?:,\d+)?)/g, truth: (t, l) => (/aórtica/.test(l) ? t.regurgitation.ar : t.regurgitation.mr)?.eroaCm2 ?? null },
  { label: 'TAPSE', pattern: /TAPSE ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.rightHeart.tapseCm },
  { label: 'PSVD', pattern: /PSVD estimada ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.rightHeart.rvspMmHg },
  { label: 'AVM', pattern: /AVM ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.mitral.effectiveAreaCm2 },
  {
    label: 'PHT',
    pattern: /PHT ≈ (\d+(?:,\d+)?)/g,
    truth: (t, l) => (/aórtica/.test(l) ? (t.regurgitation.ar?.phtMs ?? null) : getMeasurementSpec('mitral-pht')!.truth(t)),
  },
  { label: 'gradiente pico', pattern: /gradiente pico ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.lvot.peakGradientMmHg },
  {
    label: 'volumen regurgitante',
    pattern: /volumen regurgitante ≈ (\d+(?:,\d+)?)/g,
    truth: (t, l) => (/aórtica/.test(l) ? t.regurgitation.ar : t.regurgitation.mr)?.regurgitantVolumeMl ?? null,
  },
  {
    label: 'fracción regurgitante',
    pattern: /fracción regurgitante ≈ (\d+(?:,\d+)?)/g,
    truth: (t, l) => (/aórtica/.test(l) ? t.regurgitation.ar : t.regurgitation.mr)?.regurgitantFractionPct ?? null,
  },
  { label: 'IT', pattern: /IT ≈ (\d+(?:,\d+)?) m\/s/g, truth: (t) => t.rightHeart.trVmaxMps },
  {
    label: 'vena contracta',
    pattern: /vena contracta ≈ (\d+(?:,\d+)?)/g,
    truth: (t, l) => (/aórtica/.test(l) ? t.regurgitation.ar : t.regurgitation.mr)?.expectedVenaContractaCm ?? null,
  },
  { label: 'DTSVI', pattern: /DTSVI ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.lv.esdCm },
  {
    label: 'tiempo de aceleración pulmonar',
    pattern: /tiempo de aceleración pulmonar ≈ (\d+)/g,
    truth: (t) => t.rightHeart.rvotAccelerationTimeMs,
  },
  { label: 'índice de motilidad', pattern: /índice de motilidad ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.wallMotion.wmsi },
  {
    label: 'IMVI',
    pattern: /IMVI ≈ (\d+(?:,\d+)?)/g,
    truth: (t) => lvMassDevereuxG(t.lv.eddCm, t.lv.ivsdCm, t.lv.lvpwdCm) / t.bsaM2,
  },
];

describe('the case conclusions cite the model', () => {
  const cases = listCases().map((c) => loadCaseById(c.id));

  it('cites the FEVI the report prints, within a point', () => {
    let cited = 0;
    for (const c of cases) {
      const ef = computeGroundTruth(c).lv.efPct;
      for (const line of c.impressionTruth)
        for (const [, n] of line.matchAll(/FEVI ≈ (\d+) %/g)) {
          cited++;
          assert.ok(Math.abs(num(n!) - Math.round(ef)) <= 1, `${c.id}: «FEVI ≈ ${n} %», model ${ef.toFixed(1)} %`);
        }
    }
    assert.ok(cited >= 4, `${cited} FEVI cited`);
  });

  it('cites each «≈» quantity in CITED within 3 %', () => {
    let cited = 0;
    for (const c of cases) {
      const t = computeGroundTruth(c);
      for (const line of c.impressionTruth)
        for (const { label, pattern, truth } of CITED)
          for (const [, n] of line.matchAll(pattern)) {
            cited++;
            const model = truth(t, line);
            assert.ok(model !== null && model > 0, `${c.id}: «${label} ≈ ${n}» has no model value`);
            const off = Math.abs(num(n!) - model) / model;
            assert.ok(off <= 0.03, `${c.id}: «${label} ≈ ${n}», model ${model.toFixed(2)} (${(off * 100).toFixed(1)} %)`);
          }
    }
    assert.ok(cited >= 12, `${cited} values cited`);
  });

  it('never teaches «E/A < 1» as a relaxation criterion (ASE: E/A ≤ 0,8 with E ≤ 50 cm/s)', () => {
    for (const c of cases)
      for (const line of [...c.impressionTruth, ...c.learningObjectives]) assert.doesNotMatch(line, /E\/A < 1/, c.id);
  });

  it('names the systolic pulmonary-vein reversal exactly where the model reverses the S wave', () => {
    for (const c of cases) {
      const s = computeGroundTruth(c).pulmonaryVein.sMps;
      const named = c.impressionTruth.some((l) => l.includes('inversión sistólica del flujo venoso pulmonar'));
      assert.equal(named, s < 0, `${c.id}: PV S ${s.toFixed(2)} m/s`);
    }
  });

  // the mean transmitral gradient has no truth field: 4v² of the model's filling flow through its orifice, averaged
  // over filling (the one-click CW reading of the strip gives 10.2 mmHg in the stenosis)
  it('cites the mean transmitral gradient of the model filling, at the case heart rate', () => {
    let cited = 0;
    for (const c of cases)
      for (const line of c.impressionTruth)
        for (const [, n, hr] of line.matchAll(/gradiente medio ≈ (\d+(?:,\d+)?) mmHg a (\d+) lpm/g)) {
          cited++;
          assert.match(line, /mitral/);
          assert.equal(num(hr!), c.rhythm.heartRateBpm, `${c.id}: «a ${hr} lpm»`);
          const t = buildCaseModels(c, REST_PATIENT).tables;
          const dt = t.rrS / t.n;
          let sum = 0;
          let k = 0;
          for (let i = 0; i < t.n; i++) {
            const v = (t.mitralFlowMlps[i] ?? 0) / t.mvEffectiveAreaCm2 / 100;
            if ((i + 0.5) * dt < t.timings.mitralOpenS || v <= 0) continue;
            sum += 4 * v * v;
            k++;
          }
          assert.ok(Math.abs(num(n!) - sum / k) <= 0.5, `${c.id}: «gradiente medio ≈ ${n}», model ${(sum / k).toFixed(1)}`);
        }
    assert.ok(cited >= 1, `${cited} mean gradients cited`);
  });

  it('cites the inspiratory change of the tamponade inflows the model applies', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const line = c.impressionTruth.find((l) => l.includes('en inspiración'))!;
    const [, mitral] = line.match(/E mitral cae ≈ (\d+) %/)!;
    const [, tricuspid] = line.match(/E tricuspídea sube ≈ (\d+) %/)!;
    const v = inflowRespiratoryVariation(c.anatomy.pericardium.tamponade);
    assert.equal(num(mitral!), Math.round(v.mitral * 100));
    assert.equal(num(tricuspid!), Math.round(v.tricuspid * 100));
  });

  it('describes concentric or eccentric LVH in impressionTruth for every case expecting lvh', () => {
    const lvhIds: string[] = [];
    for (const c of cases) {
      const exp = expectedFindings(computeGroundTruth(c));
      if (!exp.includes('lvh')) continue;
      lvhIds.push(c.id);
      assert.ok(
        c.impressionTruth.some((l) => /hipertrofia (concéntrica|excéntrica)/i.test(l)),
        `${c.id}: expected concentric/eccentric LVH in impressionTruth`,
      );
    }
    assert.deepEqual(
      lvhIds.sort(),
      ['aortic-regurgitation-severe', 'aortic-stenosis-severe', 'hfpef-concentric-lvh', 'mvp-primary-mr'],
    );
  });
});
