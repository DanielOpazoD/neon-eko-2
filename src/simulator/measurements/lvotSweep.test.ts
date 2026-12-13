import assert from 'node:assert/strict';
import { test } from 'node:test';
import { stepProbe, type ProbeControl } from '@/simulator/probe/pose';
import { compareLvotCuts, comparableLvotCuts, type LvotCut } from './lvotSweep';

test('two cuts of one fan compare across a tilt limit that read the dials again', () => {
  // a steered grip whose tilt dial drifted to 68 on a shaft square to the skin: the next 4° tilt reads the dials again
  const a: ProbeControl = { u: 3, v: 0.5, rotationDeg: 20, tiltDeg: 68, rockDeg: 0, pressure: 0.6,
    grip: { rotationDeg: 20, tiltDeg: 68, rockDeg: 0, orientation: { x: 0, y: 0, z: 0, w: 1 }, steering: { at0: 8, at90: 2 } } };
  const b = stepProbe(a, { tiltDeg: 4 });
  assert.ok(Math.abs(b.tiltDeg - 4) < 1e-6);
  const cut = (probe: ProbeControl, lowerRepeatCm: number): LvotCut => ({ acquisitionKey: 'k', minCm: 1.9, maxCm: 2.1,
    lowerRepeatCm, upperRepeatCm: 1.95, measuredCm: 2, cellCm: 0.05, minRrS: 0.9, maxRrS: 0.95, beats: 3, probe });
  assert.ok(comparableLvotCuts(cut(a, 2), cut(b, 2)));
  assert.ok(comparableLvotCuts(cut(b, 2), cut(a, 2)));
  // the same fan both ways also where a dial reads past its limit: b' is b tilted back from 72 toward its limit
  const past = { ...b, tiltDeg: 75, grip: { ...b.grip!, tiltDeg: 75 } };
  const back = stepProbe(past, { tiltDeg: -3 });
  assert.ok(comparableLvotCuts(cut(past, 2), cut(back, 2)) && comparableLvotCuts(cut(back, 2), cut(past, 2)));
  const sweep = compareLvotCuts({ status: 'single', cut: cut(b, 2) }, [cut(a, 2)]);
  assert.equal(sweep.lowerTilt, true);
  assert.equal(sweep.status, 'partial');
});
