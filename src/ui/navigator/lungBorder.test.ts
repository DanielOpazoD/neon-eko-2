import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { loadCaseById } from '@/cases';
import {
  createThoraxModel,
  isAnteriorLung,
  leftLungBorderX,
  skinNormal,
  skinZ,
  type PatientState,
} from '@/simulator/anatomy/thoraxModel';
import { BREATH_PERIOD_S, FREE_BREATHING_LUNG_SHIFT_CM, INSPIRATION_FRACTION, respiratoryDepth } from '@/simulator/cardiac-cycle/respiration';
import { thoraxAtTime } from '@/simulator/core/coreSceneBuilder';
import { buildLungBorder, updateLungBorder } from './navigatorBody';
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

  it('is drawn dashed, 0.08 cm out along the skin normal like the window rings', () => {
    const t = thoraxFor('left-lateral', 'expiration');
    const line = buildLungBorder(t, 0.6);
    assert.ok(line.material instanceof THREE.LineDashedMaterial);
    assert.ok(line.geometry.getAttribute('lineDistance'), 'dashes need line distances');
    const pos = line.geometry.getAttribute('position');
    const pts = leftLungBorderOnSkin(t, 0.6);
    assert.equal(pos.count, pts.length);
    pts.forEach((p, i) => {
      const n = skinNormal(t, p.x, p.y);
      const off = (pos.getX(i) - p.x) * n.x + (pos.getY(i) - p.y) * n.y + (pos.getZ(i) - p.z) * n.z;
      assert.ok(Math.abs(off - 0.08) < 1e-4, `y=${p.y}: ${off.toFixed(4)} cm off the skin`);
    });
  });

  it('updates in-place for free-breathing medial shift matching thoraxAtTime and restores delta 0 cleanly', () => {
    const t = thoraxFor('left-lateral', 'expiration');
    const line = buildLungBorder(t, 0.6);
    const geom = line.geometry;
    const pos = geom.getAttribute('position') as THREE.BufferAttribute;
    const distBefore = geom.getAttribute('lineDistance') as THREE.BufferAttribute;
    const baseline = Float32Array.from(pos.array as Float32Array);
    const version0 = pos.version;
    const distVersion0 = distBefore.version;
    assert.equal(line.frustumCulled, false, 'dynamic border disables stale frustum culling');

    // Peak inspiration in free breathing (t = BREATH_PERIOD_S * INSPIRATION_FRACTION => respiratoryDepth === 1)
    const peakTimeS = BREATH_PERIOD_S * INSPIRATION_FRACTION;
    const shift = FREE_BREATHING_LUNG_SHIFT_CM * respiratoryDepth(peakTimeS);
    assert.ok(Math.abs(shift - 1.15) < 1e-9);
    updateLungBorder(line, t, 0.6, shift);

    // Same geometry, position & lineDistance BufferAttribute instances updated in-place (zero GPU VBO leaks)
    assert.equal(line.geometry, geom);
    assert.equal(line.geometry.getAttribute('position'), pos);
    assert.ok(pos.version > version0, 'position attribute needsUpdate should increment version');
    const distAfter = line.geometry.getAttribute('lineDistance') as THREE.BufferAttribute;
    assert.equal(distAfter, distBefore, 'lineDistance BufferAttribute must be reused in-place');
    assert.ok(distAfter.version > distVersion0, 'lineDistance attribute needsUpdate should increment version');
    assert.equal(distAfter.count, pos.count);

    // Verify accumulated distances match Three.js computeLineDistances()
    const refLine = new THREE.Line(geom.clone(), line.material);
    refLine.computeLineDistances();
    const refDist = refLine.geometry.getAttribute('lineDistance') as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      assert.ok(
        Math.abs(distAfter.getX(i) - refDist.getX(i)) < 1e-5,
        `lineDistance[${i}]: ${distAfter.getX(i)} vs ${refDist.getX(i)}`,
      );
    }

    const expectedThorax = thoraxAtTime(t, 'free-breathing', peakTimeS);
    const expectedPts = leftLungBorderOnSkin(expectedThorax, 0.6);
    expectedPts.forEach((p, i) => {
      const n = skinNormal(t, p.x, p.y);
      assert.ok(Math.abs(pos.getX(i) - (p.x + n.x * 0.08)) < 1e-5, `x[${i}]`);
      assert.ok(Math.abs(pos.getY(i) - (p.y + n.y * 0.08)) < 1e-5, `y[${i}]`);
      assert.ok(Math.abs(pos.getZ(i) - (p.z + n.z * 0.08)) < 1e-5, `z[${i}]`);
      assert.ok(pos.getX(i) < baseline[i * 3]! - 0.5, `y=${p.y}: peak inspiration shifts border medially`);
    });

    // Restoring delta 0 recovers the exact baseline expiratory curve in-place
    updateLungBorder(line, t, 0.6, 0);
    for (let i = 0; i < baseline.length; i++) {
      assert.ok(Math.abs((pos.array as Float32Array)[i]! - baseline[i]!) < 1e-6, `restored idx=${i}`);
    }
  });
});
