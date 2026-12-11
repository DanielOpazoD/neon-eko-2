import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gradeAorticStenosis, SCLEROSIS_MAX_VMAX_MPS } from './valveGrading';

const normalFlow = { strokeVolumeIndexMlM2: 42, efPct: 60 };

test('aortic sclerosis up to 2.5 m/s is not a stenosis; mild starts at 2.6 m/s (ASE/EACVI 2017)', () => {
  const grade = (vmaxMps: number, meanGradientMmHg: number, avaCm2: number) =>
    gradeAorticStenosis({ vmaxMps, meanGradientMmHg, avaCm2, ...normalFlow });

  assert.equal(SCLEROSIS_MAX_VMAX_MPS, 2.5);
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
});
