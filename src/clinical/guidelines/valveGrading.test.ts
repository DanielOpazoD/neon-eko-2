import assert from 'node:assert/strict';
import { test } from 'node:test';
import { annularRelaxationLimits } from './normalRanges';
import { gradeAorticRegurgitation, gradeAorticStenosis, gradeMitralRegurgitation, SCLEROSIS_MAX_VMAX_MPS } from './valveGrading';

const normalFlow = { strokeVolumeIndexMlM2: 42, efPct: 60 };

test('aortic sclerosis up to 2.5 m/s is not a stenosis; mild starts at 2.6 m/s (ASE/EACVI 2017)', () => {
  const grade = (vmaxMps: number, meanGradientMmHg: number, avaCm2: number, velocityRatio?: number) =>
    gradeAorticStenosis({ vmaxMps, meanGradientMmHg, avaCm2, velocityRatio, ...normalFlow });

  assert.equal(SCLEROSIS_MAX_VMAX_MPS, 2.5);
  assert.equal(grade(2.59, 12, 1.7).grade, 'none');
  assert.equal(grade(1.3, 3, 3.0).grade, 'none');
  for (const v of [2.0, 2.3, 2.5]) {
    const g = grade(v, 0.5 * 4 * v * v, 2.0);
    assert.equal(g.grade, 'none', `Vmax ${v} m/s`);
    assert.match(g.rationale, /esclerosis/);
  }
  for (const v of [2.6, 2.9]) assert.equal(grade(v, 0.5 * 4 * v * v, 1.7).grade, 'mild', `Vmax ${v} m/s`);
  assert.equal(grade(3.3, 26, 1.2).grade, 'moderate');
  const severe = grade(4.3, 45, 0.8);
  assert.equal(severe.grade, 'severe');
  assert.equal(severe.pattern, 'high-gradient');

  // High-flow guard: Vmax 2.6–2.9 m/s across a wide non-stenotic valve (AVA > 2.0 cm², DVI > 0.65 or absent)
  // returns early as grade 'none' with a high-flow rationale (never falling through to 2.0–2.5 m/s sclerosis text)
  for (const vr of [undefined, 0.72]) {
    const hf = grade(2.65, 14, 2.5, vr);
    assert.equal(hf.grade, 'none');
    assert.equal(hf.pattern, null);
    assert.match(hf.rationale, /flujo aumentado.*AVA > 2,0/);
    assert.doesNotMatch(hf.rationale, /2,0–2,5/);
  }
  // Stenotic if AVA <= 2.0, velocityRatio <= 0.65, or AVA is non-finite/missing
  assert.equal(grade(2.65, 14, 2.0, 0.75).grade, 'mild');
  assert.equal(grade(2.65, 14, 2.3, 0.65).grade, 'mild');
  assert.equal(grade(2.65, 14, Number.NaN, 0.75).grade, 'mild');
});

test('ESC 2021 Table 7 adjusts the SMR orifice and volume thresholds independently', () => {
  const mr = { eroaCm2: 0.30, regurgitantVolumeMl: 45, regurgitantFractionPct: 49, secondary: true };
  assert.equal(gradeMitralRegurgitation({ ...mr, lowFlow: true }), 'moderate');
  assert.equal(gradeMitralRegurgitation({ ...mr, ellipticalOrifice: true }), 'moderate');
  const both = { ...mr, lowFlow: true, ellipticalOrifice: true };
  assert.equal(gradeMitralRegurgitation(both), 'severe');
  assert.equal(gradeMitralRegurgitation({ ...both, secondary: false }), 'moderate');
  assert.equal(gradeMitralRegurgitation({ ...both, eroaCm2: 0.299 }), 'moderate');
  assert.equal(gradeMitralRegurgitation({ ...both, regurgitantVolumeMl: 44.99 }), 'moderate');
});

test('annularRelaxationLimits guards finite positive age < 40 and falls back on invalid/non-positive ages', () => {
  for (const age of [18, 19, 25, 39]) {
    assert.deepEqual(annularRelaxationLimits(age), { septal: 7, lateral: 10, average: 9 }, `age ${age}`);
  }
  for (const age of [40, 55, 65]) {
    assert.deepEqual(annularRelaxationLimits(age), { septal: 6, lateral: 8, average: 7 }, `age ${age}`);
  }
  for (const age of [undefined, 0, -5, Number.NaN, Number.POSITIVE_INFINITY, 70]) {
    assert.deepEqual(annularRelaxationLimits(age), { septal: 6, lateral: 7, average: 6.5 }, `age ${age}`);
  }
});

test('chronic AR is graded two of three on EROA, regurgitant volume and fraction (ASE 2017)', () => {
  const grade = (eroaCm2: number, regurgitantVolumeMl: number, regurgitantFractionPct: number) =>
    gradeAorticRegurgitation({ eroaCm2, regurgitantVolumeMl, regurgitantFractionPct });
  assert.equal(grade(0.3, 60, 50), 'severe');
  assert.equal(grade(0.47, 68, 52), 'severe', 'the severe AR case');
  assert.equal(grade(0.29, 60, 50), 'severe', 'two of three');
  assert.equal(grade(0.3, 59, 49), 'moderate', 'one severe criterion only');
  assert.equal(grade(0.09, 29, 29), 'mild');
  assert.equal(grade(0.09, 29, 30), 'mild', 'two of three');
  assert.equal(grade(0.09, 30, 30), 'moderate', 'one mild criterion only');
  assert.equal(grade(0.2, 45, 40), 'moderate');
});
