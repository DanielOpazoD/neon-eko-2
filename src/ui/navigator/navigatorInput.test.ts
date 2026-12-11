import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { skinZ } from '@/simulator/anatomy/thoraxModel';
import { baseInput } from '@/simulator/core/baseInput';
import { poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, VIEW_TARGETS } from '@/simulator/windows/viewTargets';
import { buildSkin } from './navigatorBody';
import { createCameraRig } from './navigatorCamera';
import { grabSlideTarget } from './navigatorInput';
import { buildProbe } from './navigatorProbe';

describe('grabbing the probe on the 3D navigator', () => {
  it('moves the probe by the hand travel over the skin, from where the probe was', () => {
    // a press with no movement leaves the probe exactly where it was
    assert.deepEqual(grabSlideTarget(4.2, -1.5, { u: 9, v: 3 }, { u: 9, v: 3 }), { u: 4.2, v: -1.5 });
    // then it follows the cursor's travel, not the skin point under it
    const t = grabSlideTarget(4.2, -1.5, { u: 9, v: 3 }, { u: 9.5, v: 2 });
    assert.ok(Math.abs(t.u - 4.7) < 1e-9 && Math.abs(t.v + 2.5) < 1e-9, JSON.stringify(t));
  });

  it('at the apical window, grabbing the grip no longer jumps the probe to the skin behind it', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const skin = buildSkin(thorax, 0);
    skin.updateMatrixWorld(true);
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    createCameraRig(camera, () => thorax, () => {}, null); // the overview
    camera.updateMatrixWorld(true);
    const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'a4c')!, heart, thorax);
    const pose = poseFromControl(thorax, c);
    const { probe } = buildProbe();
    probe.position.set(pose.position.x, pose.position.y, pose.position.z);
    const q = pose.shaftOrientation;
    probe.quaternion.set(q.x, q.y, q.z, q.w);
    probe.updateMatrixWorld(true);

    const ray = new THREE.Raycaster();
    const pick = (ndc: THREE.Vector2) => {
      ray.setFromCamera(ndc, camera);
      const hit = ray.intersectObject(skin, false)[0];
      assert.ok(hit && hit.point.z >= skinZ(thorax, hit.point.x, hit.point.y) - 3.5, 'anterior skin under the cursor');
      return { u: hit.point.x, v: hit.point.y };
    };
    // the cursor on the grip waist, 5 cm up the handle
    const grip = new THREE.Vector3(0, 0, -5).applyMatrix4(probe.matrixWorld).project(camera);
    const press = new THREE.Vector2(grip.x, grip.y);
    ray.setFromCamera(press, camera);
    assert.ok(ray.intersectObject(probe, true).length > 0, 'the press lands on the probe');
    const p0 = pick(press);
    // the old slide put the probe on the skin behind the handle: several cm off the window
    assert.ok(Math.hypot(p0.u - c.u, p0.v - c.v) > 3, 'the skin behind the grip is far from the contact point');
    // the grab starts where the probe is…
    const start = grabSlideTarget(c.u, c.v, p0, p0);
    assert.ok(Math.hypot(start.u - c.u, start.v - c.v) < 0.01);
    // …and a small drag moves it a little, continuously
    const p1 = pick(new THREE.Vector2(press.x + 0.01, press.y));
    const moved = grabSlideTarget(c.u, c.v, p0, p1);
    const step = Math.hypot(moved.u - c.u, moved.v - c.v);
    assert.ok(step > 0 && step < 0.5, `a small drag moves the probe ${step.toFixed(2)} cm`);
  });
});
