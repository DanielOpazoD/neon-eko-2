import assert from 'node:assert/strict';
import { test } from 'node:test';
import { makeAfTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartAnchors } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { buildChainedBeatTables } from '@/simulator/core/beatChaining';
import { tdiAccelerationSampler } from '@/simulator/core/strip/spectralSampler';
import { sampleTissueVelocity, type TissueMotionCache } from '../flow-primitives/tissueClutterVelocity';

test('30E · chained AF TDI acceleration stays on the same beat at both R waves', () => {
  const af = makeAfTestCase();
  const { heart, tables: nominal } = buildCaseModels(af, REST_PATIENT);
  const beat = new CardiacClock(af.rhythm, af.seed).current;
  const tables = buildChainedBeatTables(af, beat, 0, false, nominal, nominal);
  assert.ok(tables.chained);
  const { mvCenter, mvR } = heartAnchors(heart);
  // Apical beam parallel to -z at the septal insertion. This first short
  // RR starts at rest and ends during recoil.
  const velocity = (p: number, cache?: TissueMotionCache) => sampleTissueVelocity(
    heart, tables, p, mvCenter.x - mvR, mvCenter.y, 0, Structure.LvWallSeptal, 0, cache,
  ).vz;
  const step = 0.004 / tables.rrS;
  for (const p of [0.001, 0.999]) {
    const acceleration = tdiAccelerationSampler(p, tables);
    const lo = p < step ? 0 : p - step, hi = p < step ? p + step : 1;
    const expected = (velocity(hi) - velocity(lo)) / ((hi - lo) * tables.rrS);
    const measured = acceleration(velocity);
    assert.ok(Math.abs(measured - expected) < 1e-10 && Math.abs(measured) < 0.5,
      JSON.stringify({ p, measured, expected }));
    // A nonzero constant acceleration also checks the shortened interval
    // even if the physical velocity happens to vanish near the boundary.
    assert.ok(Math.abs(acceleration(q => 0.4 * q * tables.rrS) - 0.4) < 1e-12);
  }

  // Steady beats still take the full centred difference across the seam.
  const periodic = (p: number) => Math.sin(2 * Math.PI * p);
  const expected = periodic(0.004 / nominal.rrS) / 0.004;
  assert.ok(Math.abs(tdiAccelerationSampler(0, nominal)(periodic) - expected) < 1e-12);
});
