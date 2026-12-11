import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { skinZ } from '@/simulator/anatomy/thoraxModel';
import { baseInput } from '@/simulator/core/baseInput';
import { poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, VIEW_TARGETS } from '@/simulator/windows/viewTargets';
import { buildSkin } from './navigatorBody';
import { createCameraRig } from './navigatorCamera';
import { attachNavigatorInput, grabSlideTarget } from './navigatorInput';
import type { HeartMeshes } from './navigatorHeart';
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

  it('a press on the probe takes hold of it where it is: no jump, and a glide to a preset stops in the hand', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const skin = buildSkin(thorax, 0);
    skin.updateMatrixWorld(true);
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rig = createCameraRig(camera, () => thorax, () => {}, null);
    camera.updateMatrixWorld(true);
    const a4c = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'a4c')!, heart, thorax);
    const plax = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'plax')!, heart, thorax);
    const pose = poseFromControl(thorax, a4c);
    const { probe, marker } = buildProbe();
    probe.position.set(pose.position.x, pose.position.y, pose.position.z);
    const q = pose.shaftOrientation;
    probe.quaternion.set(q.x, q.y, q.z, q.w);
    probe.updateMatrixWorld(true);

    // the handler on a bare-bones page: a 400 px square canvas, the window and the segment tooltip
    const fakeEl = () => {
      const children: unknown[] = [];
      return { children, style: {}, setAttribute: () => {}, append: (...c: unknown[]) => children.push(...c) };
    };
    const dom = Object.assign(new EventTarget(), {
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 400 }),
      setPointerCapture: () => {},
    });
    Object.assign(globalThis, { window: new EventTarget(), document: { createElement: fakeEl } });
    const detach = attachNavigatorInput({
      el: { appendChild: () => {}, removeChild: () => {} } as unknown as HTMLDivElement,
      dom: dom as unknown as HTMLCanvasElement,
      camera,
      rig,
      dragAction: { current: 'probe' },
      marker,
      probe,
      heart: { meshByGroup: new Map(), lvSegmentsByGeom: new Map() } as unknown as HeartMeshes,
      cutPlane: new THREE.Plane(),
      body: () => ({ thorax, heartFrame: null, skin, skeleton: null, ghost: null }),
    });
    const pointer = (target: EventTarget, type: string, ndc: THREE.Vector2) =>
      target.dispatchEvent(
        Object.assign(new Event(type), {
          clientX: ((ndc.x + 1) / 2) * 400,
          clientY: ((1 - ndc.y) / 2) * 400,
          isPrimary: true,
          pointerId: 1,
          button: 0,
          shiftKey: false,
          altKey: false,
        }),
      );
    try {
      // the probe glides from the apical window toward the parasternal preset
      const now = performance.now();
      useSimStore.setState({
        probe: { ...a4c },
        presetAnim: { from: { ...a4c }, to: plax, startMs: now, durationMs: 2000, viewId: 'plax' },
      });
      const grip = new THREE.Vector3(0, 0, -5).applyMatrix4(probe.matrixWorld).project(camera);
      const press = new THREE.Vector2(grip.x, grip.y);
      pointer(dom, 'pointerdown', press);
      const held = useSimStore.getState();
      // taking hold neither jumps the probe to the skin behind the grip nor lets the glide carry it on
      assert.ok(Math.hypot(held.probe.u - a4c.u, held.probe.v - a4c.v) < 1e-9, JSON.stringify(held.probe));
      assert.equal(held.presetAnim, null);
      held.tickPresetAnimation(now + 1000);
      pointer(window, 'pointermove', new THREE.Vector2(press.x + 0.01, press.y));
      const { u, v } = useSimStore.getState().probe;
      const step = Math.hypot(u - a4c.u, v - a4c.v);
      assert.ok(step > 0 && step < 0.5, `a small drag moves the probe ${step.toFixed(2)} cm`);
      pointer(window, 'pointerup', new THREE.Vector2(press.x + 0.01, press.y));
      // a press on bare skin still puts the probe on the point pressed
      const at = new THREE.Vector3(plax.u, plax.v, skinZ(thorax, plax.u, plax.v)).project(camera);
      const skinPress = new THREE.Vector2(at.x, at.y);
      const ray = new THREE.Raycaster();
      ray.setFromCamera(skinPress, camera);
      assert.equal(ray.intersectObject(probe, true).length, 0, 'the press misses the probe');
      pointer(dom, 'pointerdown', skinPress);
      const placed = useSimStore.getState().probe;
      assert.ok(Math.hypot(placed.u - plax.u, placed.v - plax.v) < 0.5, JSON.stringify(placed));
      pointer(window, 'pointerup', skinPress);
    } finally {
      detach();
      Reflect.deleteProperty(globalThis, 'window');
      Reflect.deleteProperty(globalThis, 'document');
    }
  });
});
