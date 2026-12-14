import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import type { CineFrame } from '@/simulator/core/cineBuffer';
import { traceChamberContour } from './autoVolume';
import {
  acousticShadowFailure,
  cavityShadowFraction,
  checkSectorFraming,
  MAX_CAVITY_SHADOW_FRACTION,
} from './chamberFraming';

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

test('sector-clipped messages contract «de el» into «del» for LV and RV while keeping «de la» for atria', () => {
  const lines = 20;
  const samples = 100;
  const structure = new Uint8Array(lines * samples);
  const frame = {
    structure,
    spec: { lines, samples, depthCm: 20, sectorRad: Math.PI / 2 },
  } as CineFrame;

  for (const [chamber, id, expectedPrefix] of [
    ['rv', Structure.RvCavity, 'Un borde del ventrículo derecho '],
    ['lv', Structure.LvCavity, 'Un borde del ventrículo izquierdo '],
    ['la', Structure.LaCavity, 'Un borde de la aurícula izquierda '],
    ['ra', Structure.RaCavity, 'Un borde de la aurícula derecha '],
  ] as const) {
    structure.fill(0);
    structure.fill(id, 40, 60);
    const res = checkSectorFraming(frame, chamber);
    assert.equal(res?.reason, 'sector-clipped');
    assert.ok(res?.message.startsWith(expectedPrefix), `${chamber}: ${res?.message}`);
    assert.doesNotMatch(res?.message ?? '', /\bde el\b/);
  }
});

test('detects lung/rib acoustic shadow contacting LV endocardium and rejects the contour as acoustic-shadow', () => {
  const spec = {
    lines: 96,
    samples: 180,
    sectorRad: (80 * Math.PI) / 180,
    depthCm: 16,
    focusCm: 9,
    elevationSamples: 1,
  };
  const dr = spec.depthCm / spec.samples;
  const dth = spec.sectorRad / spec.lines;
  const makeSyntheticLv = (shadow?: Structure) => {
    const st = new Uint8Array(spec.lines * spec.samples);
    const cells: number[] = [];
    const baseSet = new Set<number>();
    for (let li = 0; li < spec.lines; li++) {
      const th = -0.5 * spec.sectorRad + (li + 0.5) * dth;
      const sinTh = Math.sin(th);
      const cosTh = Math.cos(th);
      for (let si = 0; si < spec.samples; si++) {
        const r = (si + 0.5) * dr;
        const x = r * sinTh;
        const y = r * cosTh;
        const idx = li * spec.samples + si;
        if (y >= 4.0 && y <= 10.5) {
          const w = 1.9 * Math.sqrt((y - 4.0) / 6.5);
          if (Math.abs(x) <= w) {
            st[idx] = Structure.LvCavity;
            cells.push(idx);
            if (y > 10.35) baseSet.add(idx);
          } else if (x > w && x <= w + 0.8) {
            st[idx] = shadow ?? Structure.LvWallLateral;
          } else if (x < -w && x >= -w - 0.8) {
            st[idx] = Structure.LvWallSeptal;
          }
        } else if (y > 10.5 && y <= 13.0 && Math.abs(x) <= 1.8) {
          st[idx] = Structure.LaCavity;
        }
        if (Math.hypot(x + 1.8, y - 10.5) <= 0.25 || Math.hypot(x - 1.8, y - 10.5) <= 0.25) {
          st[idx] = Structure.MitralAnnulus;
        }
      }
    }
    return { st, cells, baseSet };
  };

  const clean = makeSyntheticLv();
  assert.equal(cavityShadowFraction(clean.st, spec, clean.cells, clean.baseSet), 0);
  assert.equal(traceChamberContour(clean.st, spec, 'lv').ok, true);

  for (const shadow of [Structure.Lung, Structure.Rib] as const) {
    const shadowed = makeSyntheticLv(shadow);
    const frac = cavityShadowFraction(shadowed.st, spec, shadowed.cells, shadowed.baseSet);
    assert.ok(
      frac >= MAX_CAVITY_SHADOW_FRACTION,
      `Expected shadow fraction >= ${MAX_CAVITY_SHADOW_FRACTION}, got ${frac.toFixed(3)}`,
    );
    assert.deepEqual(traceChamberContour(shadowed.st, spec, 'lv'), {
      ok: false,
      gap: 'acoustic-shadow',
    });
  }

  const failure = acousticShadowFailure('lv');
  assert.equal(failure.reason, 'acoustic-shadow');
  assert.match(failure.message, /sombra pulmonar o costal/);
});
