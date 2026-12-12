import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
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
  { label: 'índice de motilidad', pattern: /índice de motilidad ≈ (\d+(?:,\d+)?)/g, truth: (t) => t.wallMotion.wmsi },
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

  it('names the systolic pulmonary-vein reversal exactly where the model reverses the S wave', () => {
    for (const c of cases) {
      const s = computeGroundTruth(c).pulmonaryVein.sMps;
      const named = c.impressionTruth.some((l) => l.includes('inversión sistólica del flujo venoso pulmonar'));
      assert.equal(named, s < 0, `${c.id}: PV S ${s.toFixed(2)} m/s`);
    }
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
});
