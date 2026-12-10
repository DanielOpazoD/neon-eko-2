import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { checkSectorFraming } from './chamberFraming';

test('a narrow apical sector can miss the entire atrium while its ventricle reaches the rim', () => {
  const lines = 20;
  const samples = 100;
  const structure = new Uint8Array(lines * samples);
  const last = (lines - 1) * samples;
  const frame = {
    structure,
    spec: { lines, samples, depthCm: 20, sectorRad: Math.PI / 6 },
  } as CineFrame;
  for (const [side, ventricle, atrium] of [
    ['la', Structure.LvCavity, Structure.LaCavity],
    ['ra', Structure.RvCavity, Structure.RaCavity],
  ] as const) {
    structure.fill(0);
    structure.fill(ventricle, last + 35, last + 50);
    assert.equal(checkSectorFraming(frame, side)?.reason, 'sector-clipped');
    assert.equal(checkSectorFraming({ ...frame, spec: { ...frame.spec, sectorRad: Math.PI / 2 } }, side), null);

    structure.fill(atrium, 325, 342);
    assert.equal(checkSectorFraming(frame, side), null, 'An atrium is already within the lateral edges.');

    structure.fill(0);
    structure.fill(ventricle, last + 98, last + 100);
    assert.equal(checkSectorFraming(frame, side)?.reason, 'insufficient-depth');
  }
});
