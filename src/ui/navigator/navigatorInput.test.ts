import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { useSimStore } from '@/app/store';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { skinZ } from '@/simulator/anatomy/thoraxModel';
import { baseInput } from '@/simulator/core/baseInput';
import {
  beamFrameFromPose,
  manipulateProbe,
  nudgedControl,
  poseFromControl,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { canonicalControl, VIEW_TARGETS } from '@/simulator/windows/viewTargets';
import { buildSkin } from './navigatorBody';
import { createCameraRig, type NavigatorCameraRig } from './navigatorCamera';
import {
  ANGLE_LOCK_PX,
  angleDragAxis,
  angleDragSign,
  angleFromDrag,
  attachNavigatorInput,
  FAN_TIP_CM,
  fanTipStepPx,
  grabSlideTarget,
  MARKER_DRAG_DEG_PER_PX,
  markerDragStepPx,
  markerDragUnit,
  markerStepPx,
  wheelDeltaPx,
  wheelStepFraction,
} from './navigatorInput';
import type { HeartMeshes } from './navigatorHeart';
import { buildProbe, MARKER_DOT_LOCAL } from './navigatorProbe';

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

describe('«Ángulo» drag mode on the 3D navigator', () => {
  it('commits to the dominant axis only once the drag has travelled 6 px', () => {
    assert.equal(ANGLE_LOCK_PX, 6);
    assert.equal(angleDragAxis(0, 0), null);
    assert.equal(angleDragAxis(4, -4), null); // 5.7 px: not yet
    assert.equal(angleDragAxis(2, 6), 'tilt');
    assert.equal(angleDragAxis(-2, -6), 'tilt');
    assert.equal(angleDragAxis(-6, 1), 'rock');
    assert.equal(angleDragAxis(7, -3), 'rock');
  });

  it('tilts and rocks with the signs of Alt+↑ and Alt+→, 10 px per 3° key step', () => {
    assert.deepEqual(angleFromDrag(0, -10, 'tilt'), { tiltDeg: 3 }); // up = Alt+↑
    assert.deepEqual(angleFromDrag(10, 0, 'rock'), { rockDeg: 3 }); // right = Alt+→
    // the axis not committed to is ignored
    assert.deepEqual(angleFromDrag(4, 10, 'tilt'), { tiltDeg: -3 });
    assert.deepEqual(angleFromDrag(-10, 4, 'rock'), { rockDeg: -3 });
  });

  it('takes the sign from the tip direction ratio along the axis, with a 0.45 px/° floor against perspective drift', () => {
    // tilt: up is + on the keys; a tip that goes down for +1° turns the drag round
    assert.equal(angleDragSign({ x: 0, y: -1.5 }, 'tilt'), 1);
    assert.equal(angleDragSign({ x: 0, y: 1.5 }, 'tilt'), -1);
    // rock: right is + on the keys; a tip that goes left for +1° turns it round
    assert.equal(angleDragSign({ x: 1.5, y: 0 }, 'rock'), 1);
    assert.equal(angleDragSign({ x: -1.5, y: 0 }, 'rock'), -1);
    // the travel across the axis does not count: a tip moving sideways on a tilt (the suprasternal arch, the IVC)
    assert.equal(angleDragSign({ x: -1.88, y: -0.1 }, 'tilt'), 1);
    assert.equal(angleDragSign({ x: -2.04, y: 0.12 }, 'tilt'), 1);
    assert.equal(angleDragSign({ x: -0.09, y: -1.57 }, 'rock'), 1);
    // scale-invariant: a 0.9 px/° tip on a small split panel or zoomed-out camera still turns round
    assert.equal(angleDragSign({ x: 0, y: 0.9 }, 'tilt'), -1);
    // under the 0.45 px/° small-motion floor (or NaN) the key sign stays to avoid perspective-drift flips
    assert.equal(angleDragSign({ x: 0, y: 0.4 }, 'tilt'), 1);
    assert.equal(angleDragSign({ x: -0.4, y: 0 }, 'rock'), 1);
    assert.equal(angleDragSign({ x: NaN, y: 0 }, 'tilt'), 1);
    // at or above the 50 % direction share along the axis it turns round (-0.92 / 1.544 = -0.5958 <= -0.5, i.e. A3C rock)
    assert.equal(angleDragSign({ x: -0.92, y: -1.24 }, 'rock'), -1);
    // below the 50 % direction share along the axis it stays +1 (-0.74 / 1.548 = -0.478 > -0.5)
    assert.equal(angleDragSign({ x: -0.74, y: -1.36 }, 'rock'), 1);
  });

  it('in the overview camera the PLAX and A3C fans follow the hand; A4C keeps the key signs', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    createCameraRig(camera, () => thorax, () => {}, null); // the overview
    camera.updateMatrixWorld(true);
    const W = 400,
      H = 400;
    const tipPx = (c: ProbeControl) => {
      const b = beamFrameFromPose(poseFromControl(thorax, c));
      const v = new THREE.Vector3(
        b.origin.x + FAN_TIP_CM * b.forward.x,
        b.origin.y + FAN_TIP_CM * b.forward.y,
        b.origin.z + FAN_TIP_CM * b.forward.z,
      ).project(camera);
      return { x: ((v.x + 1) / 2) * W, y: ((1 - v.y) / 2) * H };
    };
    // the tip's screen travel along a 20 px drag, with the sign the handler takes (or the key sign)
    const follow = (id: string, dx: number, dy: number, signed: boolean) => {
      const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
      const axis = angleDragAxis(dx, dy)!;
      const sign = signed ? angleDragSign(fanTipStepPx(thorax, c, axis, camera, W, H), axis) : 1;
      const d = angleFromDrag(dx, dy, axis);
      const moved =
        'tiltDeg' in d
          ? nudgedControl(c, sign * d.tiltDeg, 0)
          : manipulateProbe(c, { ...c, rockDeg: c.rockDeg + sign * d.rockDeg });
      const a = tipPx(c),
        b = tipPx(moved);
      return { sign, along: ((b.x - a.x) * dx + (b.y - a.y) * dy) / Math.hypot(dx, dy) };
    };
    for (const [id, dx, dy] of [
      ['plax', 0, -20], // up: tilt
      ['plax', 20, 0], // right: rock
      ['a3c', 0, 20], // down: tilt
      ['a3c', 20, 0], // right: rock
    ] as const) {
      // with the key signs the tip went against the hand
      assert.ok(follow(id, dx, dy, false).along < 0, `${id} (${dx}, ${dy}) before`);
      const { sign, along } = follow(id, dx, dy, true);
      assert.equal(sign, -1, `${id} (${dx}, ${dy})`);
      assert.ok(along > 0, `${id} (${dx}, ${dy}): tip travel ${along} px along the drag`);
    }
    for (const [dx, dy] of [[0, -20], [20, 0], [0, 20], [-20, 0]] as const) {
      const { sign, along } = follow('a4c', dx, dy, true);
      assert.equal(sign, 1, `a4c (${dx}, ${dy})`);
      assert.ok(along > 0, `a4c (${dx}, ${dy}): ${along} px`);
    }
  });

  it('keeps PLAX and A3C aligned with the hand in a small split panel (245×260) and zoomed-out (r=80), without plane-view perspective cliffs', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const before = useSimStore.getState();
    try {
      for (const [W, H, r] of [
        [245, 260, 60],
        [245, 260, 80],
        [400, 400, 80],
      ] as const) {
        const camera = new THREE.PerspectiveCamera(35, W / H, 1, 300);
        const rig = createCameraRig(camera, () => thorax, () => {}, null);
        rig.orbit.r = r;
        rig.update();
        camera.updateMatrixWorld(true);
        for (const [id, axis] of [
          ['plax', 'tilt'],
          ['plax', 'rock'],
          ['a3c', 'tilt'],
          ['a3c', 'rock'],
        ] as const) {
          const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
          const step = fanTipStepPx(thorax, c, axis, camera, W, H);
          assert.equal(
            angleDragSign(step, axis),
            -1,
            `${id} ${axis} at ${W}×${H} r=${r}: step=${JSON.stringify(step)}`,
          );
        }
      }
      // in plane() camera with invertLR=true, tilting moves along the view ray: the 0.45 px/° floor avoids sign flips across depths
      for (const [W, H] of [[245, 230], [245, 260]] as const) {
        const camera = new THREE.PerspectiveCamera(35, W / H, 1, 300);
        const rig = createCameraRig(camera, () => thorax, () => {}, null);
        for (const id of ['plax', 'a4c', 'a3c']) {
          const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
          for (const depthCm of [14, 16, 18, 20, 22, 24]) {
            useSimStore.setState({ probe: c, settings: { ...before.settings, invertLR: true, depthCm } });
            rig.zoom.plane();
            camera.updateMatrixWorld(true);
            const step = fanTipStepPx(thorax, c, 'tilt', camera, W, H);
            assert.equal(
              angleDragSign(step, 'tilt'),
              1,
              `plane() invertLR=true ${id} ${W}×${H} d=${depthCm}: step=${JSON.stringify(step)}`,
            );
          }
        }
      }
    } finally {
      useSimStore.setState({ probe: before.probe, settings: before.settings });
    }
  });

  it('aligns A3C rock with the hand across all 10 cases in overview without flipping any other view among all 13 presets', () => {
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    createCameraRig(camera, () => null, () => {}, null);
    camera.updateMatrixWorld(true);
    for (const vt of VIEW_TARGETS) {
      for (const ci of CASE_INPUTS) {
        const { heart, thorax } = buildCaseModels(loadCaseById(ci.id), REST_PATIENT);
        const c = canonicalControl(vt, heart, thorax);
        const tiltSign = angleDragSign(fanTipStepPx(thorax, c, 'tilt', camera, 400, 400), 'tilt');
        const rockSign = angleDragSign(fanTipStepPx(thorax, c, 'rock', camera, 400, 400), 'rock');
        const expectedTilt = vt.id === 'plax' || vt.id === 'a3c' ? -1 : 1;
        const expectedRock = vt.id === 'plax' || vt.id === 'a3c' ? -1 : 1;
        assert.equal(tiltSign, expectedTilt, `${ci.id} ${vt.id} tilt`);
        assert.equal(rockSign, expectedRock, `${ci.id} ${vt.id} rock`);
      }
    }
  });

  it('a drift of 30° across the axis never turns the drag round, and Shift and Alt drags move from the first pixel', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    createCameraRig(camera, () => thorax, () => {}, null); // the overview
    camera.updateMatrixWorld(true);
    const fakeEl = () => {
      const children: unknown[] = [];
      return { children, style: {}, setAttribute: () => {}, append: (...c: unknown[]) => children.push(...c) };
    };
    const dom = Object.assign(new EventTarget(), {
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 400 }),
      setPointerCapture: () => {},
    });
    Object.assign(globalThis, { window: new EventTarget(), document: { createElement: fakeEl } });
    const dragAction: { current: 'angle' | 'probe' } = { current: 'angle' };
    const detach = attachNavigatorInput({
      el: { appendChild: () => {}, removeChild: () => {} } as unknown as HTMLDivElement,
      dom: dom as unknown as HTMLCanvasElement,
      camera,
      rig: {} as unknown as NavigatorCameraRig,
      dragAction,
      marker: new THREE.Object3D(),
      probe: new THREE.Object3D(),
      heart: { meshByGroup: new Map(), lvSegmentsByGeom: new Map() } as unknown as HeartMeshes,
      cutPlane: new THREE.Plane(),
      body: () => ({ thorax, heartFrame: null, skin: null, skeleton: null, ghost: null }),
    });
    const at = (target: EventTarget, type: string, x: number, y: number, mods: { shiftKey?: boolean; altKey?: boolean } = {}) =>
      target.dispatchEvent(
        Object.assign(new Event(type), {
          clientX: x,
          clientY: y,
          isPrimary: true,
          pointerId: 1,
          button: 0,
          shiftKey: false,
          altKey: false,
          ...mods,
        }),
      );
    const place = (id: string) => {
      const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
      useSimStore.setState({ probe: { ...c }, presetAnim: null, frozen: false });
      return c;
    };
    // the change a 20 px drag at `deg` from straight up (or from straight right) makes on its axis
    const dragDelta = (id: string, axis: 'tilt' | 'rock', deg: number, mods = {}) => {
      const c = place(id);
      const t = (deg * Math.PI) / 180;
      const [dx, dy] = axis === 'tilt' ? [20 * Math.sin(t), -20 * Math.cos(t)] : [20 * Math.cos(t), 20 * Math.sin(t)];
      at(dom, 'pointerdown', 200, 200, mods);
      at(window, 'pointermove', 200 + dx, 200 + dy, mods);
      at(window, 'pointerup', 200 + dx, 200 + dy, mods);
      const p = useSimStore.getState().probe;
      return axis === 'tilt' ? p.tiltDeg - c.tiltDeg : p.rockDeg - c.rockDeg;
    };
    try {
      for (const id of ['suprasternal-arch', 'subcostal-ivc', 'a2c'])
        for (const axis of ['tilt', 'rock'] as const) {
          const left = dragDelta(id, axis, -30),
            right = dragDelta(id, axis, 30);
          // the key sign, whichever way the hand drifts (up = +tilt, right = +rock)
          assert.ok(left > 0 && right > 0, `${id} ${axis}: ${left} vs ${right}`);
        }
      // the PLAX tilt turns round on a Shift/Alt drag too, and a 2 px Alt-drag moves at once
      dragAction.current = 'probe';
      const plaxUp = dragDelta('plax', 'tilt', 0, { altKey: true });
      assert.ok(plaxUp < 0, `PLAX Alt-drag up: ${plaxUp}`);
      const c = place('a4c');
      at(dom, 'pointerdown', 200, 200, { altKey: true });
      at(window, 'pointermove', 200, 198, { altKey: true });
      at(window, 'pointerup', 200, 198, { altKey: true });
      const moved = useSimStore.getState().probe.tiltDeg - c.tiltDeg;
      assert.ok(Math.abs(moved - 0.6) < 1e-9, `2 px Alt-drag: ${moved}°`);
    } finally {
      detach();
      Reflect.deleteProperty(globalThis, 'window');
      Reflect.deleteProperty(globalThis, 'document');
    }
  });

  it('a drag keeps the probe in place and tilts or rocks it along the first axis it takes', () => {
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
      camera: new THREE.PerspectiveCamera(35, 1, 1, 300),
      rig: {} as unknown as NavigatorCameraRig, // an «Ángulo» drag never moves the camera
      dragAction: { current: 'angle' },
      marker: new THREE.Object3D(),
      probe: new THREE.Object3D(),
      heart: { meshByGroup: new Map(), lvSegmentsByGeom: new Map() } as unknown as HeartMeshes,
      cutPlane: new THREE.Plane(),
      body: () => ({ thorax: null, heartFrame: null, skin: null, skeleton: null, ghost: null }),
    });
    const at = (target: EventTarget, type: string, x: number, y: number) =>
      target.dispatchEvent(
        Object.assign(new Event(type), {
          clientX: x,
          clientY: y,
          isPrimary: true,
          pointerId: 1,
          button: 0,
          shiftKey: false,
          altKey: false,
        }),
      );
    const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;
    try {
      useSimStore.setState({
        probe: { u: 3.4, v: 0.4, rotationDeg: 25, tiltDeg: 6, rockDeg: -4, pressure: 0.55 },
        presetAnim: null,
      });
      const p0 = useSimStore.getState().probe;
      at(dom, 'pointerdown', 200, 200);
      assert.equal(useSimStore.getState().probe, p0, 'the press does not move the probe');
      at(window, 'pointermove', 203, 204); // 5 px: no axis yet, nothing moves
      assert.equal(useSimStore.getState().probe, p0);
      at(window, 'pointermove', 203, 220); // 20 px down: the plane tilts by the whole travel, the 3 px aside do not rock
      let p = useSimStore.getState().probe;
      assert.ok(near(p.tiltDeg, p0.tiltDeg - 6), `tilt ${p.tiltDeg}`);
      assert.equal(p.rockDeg, p0.rockDeg);
      // then sideways: the drag stays a tilt
      at(window, 'pointermove', 243, 220);
      p = useSimStore.getState().probe;
      assert.ok(near(p.tiltDeg, p0.tiltDeg - 6) && p.rockDeg === p0.rockDeg, JSON.stringify(p));
      at(window, 'pointerup', 243, 220);
      // a new drag that goes sideways first rocks: 10 px right is one Alt+→ step
      at(dom, 'pointerdown', 100, 100);
      at(window, 'pointermove', 110, 101);
      at(window, 'pointerup', 110, 101);
      p = useSimStore.getState().probe;
      assert.ok(near(p.rockDeg, p0.rockDeg + 3) && near(p.tiltDeg, p0.tiltDeg - 6), JSON.stringify(p));
      // the probe never left its place on the skin nor turned
      assert.deepEqual([p.u, p.v, p.rotationDeg], [p0.u, p0.v, p0.rotationDeg]);
    } finally {
      detach();
      Reflect.deleteProperty(globalThis, 'window');
      Reflect.deleteProperty(globalThis, 'document');
    }
  });
});

describe('dragging the probe marker on the 3D navigator', () => {
  it('turns along the unit of the marker travel, rightward when the marker barely moves on screen', () => {
    assert.deepEqual(markerDragUnit({ x: 0.3, y: -0.4 }), { x: 0.6, y: -0.8 });
    assert.deepEqual(markerDragUnit({ x: 0.03, y: 0.02 }), { x: 1, y: 0 });
    assert.deepEqual(markerDragUnit({ x: NaN, y: 0.3 }), { x: 1, y: 0 });
    assert.equal(MARKER_DRAG_DEG_PER_PX, 0.5);
  });

  it('follows the dot in the overview, and the barrel front in the plane view, where the dot swings at the camera', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rig = createCameraRig(camera, () => thorax, () => {}, null);
    const W = 400,
      H = 400;
    const px = (c: ProbeControl, local: { x: number; y: number; z: number }) => {
      const pose = poseFromControl(thorax, c);
      const q = pose.shaftOrientation;
      const w = new THREE.Vector3(local.x, local.y, local.z)
        .applyQuaternion(new THREE.Quaternion(q.x, q.y, q.z, q.w))
        .add(new THREE.Vector3(pose.position.x, pose.position.y, pose.position.z));
      const v = w.clone().project(camera);
      return { x: ((v.x + 1) / 2) * W, y: ((1 - v.y) / 2) * H, dist: w.distanceTo(camera.position) };
    };
    try {
      for (const id of ['plax', 'a4c', 'a3c', 'subcostal-ivc']) {
        const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
        const turned = manipulateProbe(c, { ...c, rotationDeg: c.rotationDeg + 5 });
        useSimStore.setState({ probe: { ...c }, presetAnim: null, frozen: false });
        // overview: the dot's own travel, which it really follows
        rig.zoom.overview();
        camera.updateMatrixWorld(true);
        let step = markerDragStepPx(thorax, c, camera, W, H);
        assert.deepEqual(step, markerStepPx(thorax, c, camera, W, H), `${id} overview`);
        let a = px(c, MARKER_DOT_LOCAL),
          b = px(turned, MARKER_DOT_LOCAL);
        assert.ok((b.x - a.x) * step.x + (b.y - a.y) * step.y > 0, `${id} overview`);
        // plane view: the dot only drifts in perspective; the front of the barrel slides sideways, and the drag follows it
        rig.zoom.plane();
        camera.updateMatrixWorld(true);
        const dot = markerStepPx(thorax, c, camera, W, H);
        step = markerDragStepPx(thorax, c, camera, W, H);
        const unit = markerDragUnit(step);
        assert.ok(Math.abs(unit.x) > 0.9, `${id} plane: ${JSON.stringify(unit)} (dot ${JSON.stringify(dot)})`);
        assert.ok(Math.hypot(dot.x, dot.y) < 0.4 * Math.hypot(step.x, step.y), `${id} plane`);
        const r = Math.hypot(MARKER_DOT_LOCAL.x, MARKER_DOT_LOCAL.y);
        const sides = [1, -1].map((k) => ({ x: 0, y: k * r, z: MARKER_DOT_LOCAL.z }));
        const front = px(c, sides[0]!).dist < px(c, sides[1]!).dist ? sides[0]! : sides[1]!;
        a = px(c, front);
        b = px(turned, front);
        assert.ok((b.x - a.x) * step.x + (b.y - a.y) * step.y > 0, `${id} plane: the front moves along the step`);
      }
    } finally {
      rig.zoom.overview();
    }
  });

  it('a press on the marker then 20 px along its travel turns the probe +10°, and against it -10°, in both framings', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rig = createCameraRig(camera, () => thorax, () => {}, null);
    const { probe, marker } = buildProbe();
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
      body: () => ({ thorax, heartFrame: null, skin: null, skeleton: null, ghost: null }),
    });
    const at = (target: EventTarget, type: string, x: number, y: number) =>
      target.dispatchEvent(
        Object.assign(new Event(type), {
          clientX: x,
          clientY: y,
          isPrimary: true,
          pointerId: 1,
          button: 0,
          shiftKey: false,
          altKey: false,
        }),
      );
    try {
      for (const [id, framing] of [
        ['a3c', 'overview'],
        ['subcostal-ivc', 'overview'],
        ['a4c', 'overview'],
        ['a4c', 'plane'],
        ['plax', 'plane'],
        ['subcostal-ivc', 'plane'],
      ] as const) {
        const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
        useSimStore.setState({ probe: { ...c }, presetAnim: null, frozen: false });
        rig.zoom[framing]();
        camera.updateMatrixWorld(true);
        const pose = poseFromControl(thorax, c);
        probe.position.set(pose.position.x, pose.position.y, pose.position.z);
        const q = pose.shaftOrientation;
        probe.quaternion.set(q.x, q.y, q.z, q.w);
        probe.updateMatrixWorld(true);
        const dot = new THREE.Vector3(MARKER_DOT_LOCAL.x, MARKER_DOT_LOCAL.y, MARKER_DOT_LOCAL.z)
          .applyMatrix4(probe.matrixWorld)
          .project(camera);
        const px = ((dot.x + 1) / 2) * 400,
          py = ((1 - dot.y) / 2) * 400;
        const unit = markerDragUnit(markerDragStepPx(thorax, c, camera, 400, 400));
        for (const k of [1, -1]) {
          useSimStore.setState({ probe: { ...c }, presetAnim: null, frozen: false });
          at(dom, 'pointerdown', px, py);
          at(window, 'pointermove', px + k * 10 * unit.x, py + k * 10 * unit.y);
          at(window, 'pointermove', px + k * 20 * unit.x, py + k * 20 * unit.y);
          at(window, 'pointerup', px + k * 20 * unit.x, py + k * 20 * unit.y);
          const turned = useSimStore.getState().probe.rotationDeg - c.rotationDeg;
          assert.ok(Math.abs(turned - k * 10) < 0.5, `${id} ${framing} ${k > 0 ? 'along' : 'against'}: ${turned}°`);
        }
        if (framing === 'plane') {
          // a plain 100 px drag to the right turns about 0.5°/px, the way the barrel front moves on screen
          useSimStore.setState({ probe: { ...c }, presetAnim: null, frozen: false });
          at(dom, 'pointerdown', px, py);
          at(window, 'pointermove', px + 100, py);
          at(window, 'pointerup', px + 100, py);
          const turned = useSimStore.getState().probe.rotationDeg - c.rotationDeg;
          assert.ok(Math.abs(turned) > 45 && Math.abs(turned) <= 50, `${id} plane, 100 px right: ${turned}°`);
          assert.equal(Math.sign(turned), Math.sign(unit.x));
        }
      }
    } finally {
      rig.zoom.overview();
      detach();
      Reflect.deleteProperty(globalThis, 'window');
      Reflect.deleteProperty(globalThis, 'document');
    }
  });
});

describe('the wheel on the 3D navigator', () => {
  it('a step per event on its own, proportional within a gesture, one step per 40 px at most', () => {
    assert.equal(wheelStepFraction(100, 999), 1);
    assert.equal(wheelStepFraction(4, 999), 1);
    assert.equal(wheelStepFraction(-4, 999), -1);
    assert.equal(wheelStepFraction(100, 40), 1);
    assert.equal(wheelStepFraction(48, 40), 1);
    assert.equal(wheelStepFraction(8, 16), 0.2);
    assert.equal(wheelStepFraction(-8, 16), -0.2);
    assert.equal(wheelStepFraction(0, 999), 0);
  });

  it('reads lines and pages as px, and Shift+wheel turned sideways by macOS as vertical', () => {
    const ev = (deltaY: number, deltaX = 0, deltaMode = 0, shiftKey = false) => ({ deltaY, deltaX, deltaMode, shiftKey });
    assert.equal(wheelDeltaPx(ev(3, 0, 1)), 48);
    assert.equal(wheelDeltaPx(ev(-1, 0, 2)), -100);
    assert.equal(wheelDeltaPx(ev(0, 6)), 0); // a sideways swipe
    assert.equal(wheelDeltaPx(ev(1, 6)), 0); // …with a pixel of vertical jitter
    assert.equal(wheelDeltaPx(ev(-0.5, 3)), 0);
    assert.equal(wheelDeltaPx(ev(1, 0)), 1); // a 1 px vertical nudge still counts
    assert.equal(wheelDeltaPx(ev(2, 6)), 2);
    assert.equal(wheelDeltaPx(ev(0, 100, 0, true)), 100);
    assert.equal(wheelDeltaPx(ev(-50, 100, 0, true)), -50); // Shift on Windows keeps the vertical delta
  });

  it('modelled devices: mouse notches keep 3° each, a trackpad swipe turns by its travel', () => {
    // total degrees for a run of (deltaY, deltaMode, ms since the previous event); the first event is on its own
    const total = (evs: { d: number; mode?: number; dt: number }[]) =>
      evs.reduce(
        (sum, e, i) =>
          sum + 3 * wheelStepFraction(wheelDeltaPx({ deltaY: e.d, deltaX: 0, deltaMode: e.mode ?? 0, shiftKey: false }), i ? e.dt : 999),
        0,
      );
    const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;
    const ten = (d: number, dt: number, mode = 0) => Array.from({ length: 10 }, () => ({ d, mode, dt }));
    // today every one of these turned 3° per event: 30° for ten notches, 135° for the 45-event swipe
    assert.ok(near(total(ten(100, 250)), 30)); // Windows mouse, slow
    assert.ok(near(total(ten(100, 40)), 30)); // Windows mouse, fast
    assert.ok(near(total(ten(3, 40, 1)), 30)); // Firefox, 3 lines a notch, fast
    assert.ok(near(total(ten(4, 250)), 30)); // macOS mouse, slow small notches
    const swipe = Array.from({ length: 45 }, (_, i) => ({ d: Math.max(1, Math.round(20 * Math.exp(-i / 18))), dt: 16 }));
    assert.equal(swipe.reduce((s, e) => s + e.d, 0), 340);
    const swiped = total(swipe);
    assert.ok(swiped > 20 && swiped < 36, `a 340 px trackpad swipe turns ${swiped}° (135° before)`);
  });

  it('a sideways swipe leaves a preset glide alone; Shift+wheel as deltaX turns 10°; a pinch zooms by its travel', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const a4c = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'a4c')!, heart, thorax);
    const plax = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'plax')!, heart, thorax);
    const fakeEl = () => {
      const children: unknown[] = [];
      return { children, style: {}, setAttribute: () => {}, append: (...c: unknown[]) => children.push(...c) };
    };
    // a fresh handler each time, so its first wheel event is on its own
    const attach = () => {
      const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
      const rig = createCameraRig(camera, () => thorax, () => {}, null);
      const dom = Object.assign(new EventTarget(), {
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 400 }),
        setPointerCapture: () => {},
      });
      const detach = attachNavigatorInput({
        el: { appendChild: () => {}, removeChild: () => {} } as unknown as HTMLDivElement,
        dom: dom as unknown as HTMLCanvasElement,
        camera,
        rig,
        dragAction: { current: 'probe' },
        marker: new THREE.Object3D(),
        probe: new THREE.Object3D(),
        heart: { meshByGroup: new Map(), lvSegmentsByGeom: new Map() } as unknown as HeartMeshes,
        cutPlane: new THREE.Plane(),
        body: () => ({ thorax, heartFrame: null, skin: null, skeleton: null, ghost: null }),
      });
      // each event 16 ms after the last on the input's own clock, so the gesture never depends on the test's speed
      let clock = 10_000;
      const wheel = (deltaY: number, deltaX = 0, mods: { shiftKey?: boolean; ctrlKey?: boolean } = {}) => {
        const ev = Object.assign(new Event('wheel', { cancelable: true }), {
          deltaY,
          deltaX,
          deltaMode: 0,
          shiftKey: false,
          ctrlKey: false,
          metaKey: false,
          ...mods,
        });
        Object.defineProperty(ev, 'timeStamp', { value: (clock += 16) });
        dom.dispatchEvent(ev);
        return ev;
      };
      return { rig, wheel, detach };
    };
    Object.assign(globalThis, { window: new EventTarget(), document: { createElement: fakeEl } });
    try {
      let h = attach();
      const anim = { from: { ...a4c }, to: plax, startMs: performance.now(), durationMs: 2000, viewId: 'plax' };
      useSimStore.setState({ probe: { ...a4c }, presetAnim: anim, frozen: false });
      const before = useSimStore.getState().probe;
      // sideways, with or without a pixel of vertical jitter: the page still does not scroll or swipe back
      for (const [dy, dx] of [[0, 6], [1, 6], [-1, 4]] as const) assert.equal(h.wheel(dy, dx).defaultPrevented, true);
      assert.equal(useSimStore.getState().presetAnim, anim);
      assert.equal(useSimStore.getState().probe, before);
      assert.equal(h.wheel(0, 100, { shiftKey: true }).defaultPrevented, true);
      assert.ok(Math.abs(useSimStore.getState().probe.rotationDeg - (a4c.rotationDeg + 10)) < 1e-9);
      h.detach();
      // ten 3 px pinch events: one full 10 % step, then 3/40 of one each (r 60 → 22 before)
      h = attach();
      const r0 = h.rig.orbit.r;
      for (let i = 0; i < 10; i++) h.wheel(-3, 0, { ctrlKey: true });
      const expected = r0 * 1.1 ** -(1 + 9 * (3 / 40));
      assert.ok(Math.abs(h.rig.orbit.r - expected) < 1e-6, `r ${r0} → ${h.rig.orbit.r}`);
      h.detach();
    } finally {
      Reflect.deleteProperty(globalThis, 'window');
      Reflect.deleteProperty(globalThis, 'document');
    }
  });
});

describe('orbit drag after «Mirar plano de frente» on the 3D navigator', () => {
  it('a 1-px orbit drag after plane() on A4C, RV-focused and Subcostal-4C moves < 1° with |ray · up| < 1e-5', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), baseInput().patient);
    const before = useSimStore.getState();
    const fakeEl = () => {
      const children: unknown[] = [];
      return { children, style: {}, setAttribute: () => {}, append: (...c: unknown[]) => children.push(...c) };
    };
    const dom = Object.assign(new EventTarget(), {
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 400 }),
      setPointerCapture: () => {},
    });
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rig = createCameraRig(camera, () => thorax, () => {}, null);
    Object.assign(globalThis, { window: new EventTarget(), document: { createElement: fakeEl } });
    const detach = attachNavigatorInput({
      el: { appendChild: () => {}, removeChild: () => {} } as unknown as HTMLDivElement,
      dom: dom as unknown as HTMLCanvasElement,
      camera,
      rig,
      dragAction: { current: 'camera' },
      marker: new THREE.Object3D(),
      probe: new THREE.Object3D(),
      heart: { meshByGroup: new Map(), lvSegmentsByGeom: new Map() } as unknown as HeartMeshes,
      cutPlane: new THREE.Plane(),
      body: () => ({ thorax, heartFrame: null, skin: null, skeleton: null, ghost: null }),
    });
    const at = (target: EventTarget, type: string, x: number, y: number) =>
      target.dispatchEvent(
        Object.assign(new Event(type), {
          clientX: x,
          clientY: y,
          isPrimary: true,
          pointerId: 1,
          button: 0,
          shiftKey: false,
          altKey: false,
        }),
      );
    const rayOf = () =>
      new THREE.Vector3(
        camera.position.x - rig.orbit.tx,
        camera.position.y - rig.orbit.ty,
        camera.position.z - rig.orbit.tz,
      ).normalize();
    try {
      for (const id of ['a4c', 'rv-focused', 'subcostal-4c'] as const) {
        const c = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
        useSimStore.setState({ probe: { ...c }, presetAnim: null, frozen: false });
        rig.zoom.plane();
        const r0 = rayOf();
        at(dom, 'pointerdown', 200, 200);
        at(window, 'pointermove', 201, 201);
        at(window, 'pointerup', 201, 201);
        const r1 = rayOf();
        const deg = (r0.angleTo(r1) * 180) / Math.PI;
        const rayDotUp = Math.abs(r1.dot(camera.up.clone().normalize()));
        assert.ok(deg > 0.1 && deg < 1, `${id}: 1-px orbit moved ${deg.toFixed(3)}°`);
        assert.ok(rayDotUp < 1e-5, `${id}: |ray · up| = ${rayDotUp}`);
      }
    } finally {
      detach();
      useSimStore.setState({ probe: before.probe, settings: before.settings, frozen: before.frozen });
      Reflect.deleteProperty(globalThis, 'window');
      Reflect.deleteProperty(globalThis, 'document');
    }
  });
});
