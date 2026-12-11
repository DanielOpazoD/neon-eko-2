import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import {
  createThoraxModel,
  isAnteriorLung,
  leftLungBorderX,
  skinZ,
  type PatientState,
} from '@/simulator/anatomy/thoraxModel';
import { leftLungBorderOnSkin, visualSkinZ } from './thoraxClearance';

const caseDef = loadCaseById('normal-excellent-window');
const thoraxFor = (position: PatientState['position'], respiration: PatientState['respiration']) =>
  createThoraxModel(caseDef.bodyHabitus, caseDef.acousticWindow, {
    position,
    respiration,
    headElevationDeg: 0,
  });

describe('left lung border drawn on the skin («Ventanas» layer)', () => {
  it('traces leftLungBorderX on the drawn skin from y = −9 to 9 cm', () => {
    const t = thoraxFor('left-lateral', 'expiration');
    const pts = leftLungBorderOnSkin(t, 0.6);
    assert.equal(pts[0]!.y, -9);
    assert.equal(pts.at(-1)!.y, 9);
    for (const p of pts) {
      assert.ok(Math.abs(p.x - leftLungBorderX(t, p.y)) < 1e-9);
      assert.ok(Math.abs(p.z - visualSkinZ(t, p.x, p.y, 0.6)) < 1e-9);
    }
  });

  it('separates lung (lateral) from the window (medial) as the image does', () => {
    for (const t of [thoraxFor('left-lateral', 'expiration'), thoraxFor('supine', 'inspiration')]) {
      for (const p of leftLungBorderOnSkin(t)) {
        const depth = t.chestWall + 0.3;
        for (const [dx, lung] of [
          [0.3, true],
          [-0.3, false],
        ] as const) {
          const x = p.x + dx;
          assert.equal(isAnteriorLung(t, x, p.y, skinZ(t, x, p.y) - depth), lung, `x=${x.toFixed(2)} y=${p.y}`);
        }
      }
    }
  });

  it('moves medially with inspiration and supine (apical window closes), laterally in decubitus expiration', () => {
    const lldExp = thoraxFor('left-lateral', 'expiration');
    const lldInsp = thoraxFor('left-lateral', 'inspiration');
    const supExp = thoraxFor('supine', 'expiration');
    const supInsp = thoraxFor('supine', 'inspiration');
    const xAt = (t: typeof lldExp, y: number) =>
      leftLungBorderOnSkin(t).find((p) => Math.abs(p.y - y) < 1e-9)!.x;
    for (const y of [-9, -6, -3, 0, 3, 6, 9]) {
      assert.ok(xAt(lldExp, y) > xAt(lldInsp, y) && xAt(lldInsp, y) > xAt(supInsp, y), `y=${y}`);
      assert.ok(xAt(lldExp, y) > xAt(supExp, y) && xAt(supExp, y) > xAt(supInsp, y), `y=${y}`);
    }
    assert.ok(xAt(lldExp, -6) - xAt(supInsp, -6) >= 3, 'apical-level border shift ≥ 3 cm');
  });
});
