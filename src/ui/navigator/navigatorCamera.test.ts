import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { qRotate } from '@/core/quat';
import { v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';
import { canonicalControl } from '@/simulator/windows/viewTargets';
import { createCameraRig, narrowPanelFovDeg, navigatorState } from './navigatorCamera';
import { orientCutPlane } from './navigatorHeart';
import { anteriorLiftAt } from './thoraxClearance';

describe('3D navigator camera', () => {
  it('starts a rebuilt scene where the learner left the camera', () => {
    const first = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rig = createCameraRig(first, () => null, () => {});
    const overview = { ...rig.orbit };
    rig.zoom.zoomBy(0.6);
    rig.orbit.az += 0.9;
    first.up.set(0, 0, 1);
    rig.update();
    const left = rig.state();

    // breathing or position changed: a new scene, a new camera, the same framing
    const second = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rebuilt = createCameraRig(second, () => null, () => {}, left);
    assert.deepEqual({ ...rebuilt.orbit }, left.orbit);
    assert.ok(second.position.distanceTo(first.position) < 1e-9, 'same camera position');
    assert.deepEqual([second.up.x, second.up.y, second.up.z], [0, 0, 1]);

    // and a scene with nothing to carry over starts at the overview
    const fresh = createCameraRig(new THREE.PerspectiveCamera(35, 1, 1, 300), () => null, () => {});
    assert.deepEqual({ ...fresh.orbit }, overview);
    // the state is a copy: moving the new rig does not move the saved framing
    rebuilt.orbit.r = 80;
    assert.notEqual(left.orbit.r, 80);
  });
});

describe('3D navigator overview', () => {
  it('frames the probe lens and its index marker at every preset in the default narrow panel', () => {
    // the panel is 247×507 px at 1280×900 and 295×647 at 1920×1080 (aspect 0.46-0.49), below 0.5 the field keeps its width
    const aspect = 0.46;
    const camera = new THREE.PerspectiveCamera(narrowPanelFovDeg(aspect), aspect, 1, 300);
    createCameraRig(camera, () => null, () => {});
    camera.updateMatrixWorld();
    camera.updateProjectionMatrix();
    const ndc = (p: { x: number; y: number; z: number }) => new THREE.Vector3(p.x, p.y, p.z).project(camera);
    for (const c of CASE_INPUTS) {
      const { heart, thorax } = buildCaseModels(loadCaseById(c.id), REST_PATIENT);
      for (const view of VIEW_TARGETS) {
        const pose = poseFromControl(thorax, canonicalControl(view, heart, thorax));
        // the probe on the lifted skin, as `placeProbeAndFan` puts it (a typical 1.2 cm rib clearance), and the marker
        // dot `buildProbe` sets at (1.34, 0, -2.15) in the probe's frame
        const lens = v3(pose.position.x, pose.position.y, pose.position.z + anteriorLiftAt(thorax, pose.position.x, 1.2));
        const dot = qRotate(pose.shaftOrientation, v3(1.34, 0, -2.15));
        for (const [name, p] of [['lens', lens], ['marker', v3(lens.x + dot.x, lens.y + dot.y, lens.z + dot.z)]] as const) {
          const q = ndc(p);
          assert.ok(Math.abs(q.x) <= 0.95 && Math.abs(q.y) <= 0.95, `${c.id} ${view.id} ${name}: ndc ${q.x.toFixed(2)}, ${q.y.toFixed(2)}`);
        }
      }
    }
  });
});

describe('3D navigator plane view', () => {
  it('faces the cut face in the image orientation, flipped with the image', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById(CASE_INPUTS[0]!.id), REST_PATIENT);
    const before = useSimStore.getState();
    try {
      for (const id of ['plax', 'a4c']) {
        const control = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
        const beam = beamFrameFromPose(poseFromControl(thorax, control));
        for (const invertLR of [false, true]) {
          useSimStore.setState({ probe: control, settings: { ...before.settings, invertLR } });
          const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
          createCameraRig(camera, () => thorax, () => {}).zoom.plane();
          camera.updateMatrixWorld();
          const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
          const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
          const lat = right.x * beam.lateral.x + right.y * beam.lateral.y + right.z * beam.lateral.z;
          // screen right is the marker side, as on the image, and on the left when the image is flipped
          assert.ok(Math.abs(lat - (invertLR ? -1 : 1)) < 1e-6, `${id} invertLR ${invertLR}: right·lateral ${lat}`);
          const apexUp = -(up.x * beam.forward.x + up.y * beam.forward.y + up.z * beam.forward.z);
          assert.ok(apexUp > 1 - 1e-6, `${id}: up·(−forward) ${apexUp}`);
          // the half on the camera's side is cut away, so the cut face is in sight
          const plane = new THREE.Plane();
          orientCutPlane(plane, beam, camera.position);
          assert.ok(plane.distanceToPoint(camera.position) < 0, `${id} invertLR ${invertLR}`);
          const target = new THREE.Vector3(beam.origin.x, beam.origin.y, beam.origin.z);
          assert.ok(Math.abs(plane.distanceToPoint(target)) < 1e-9, 'the plane still passes through the beam');
        }
      }
    } finally {
      useSimStore.setState({ probe: before.probe, settings: before.settings });
    }
  });

  it('center() focuses on the frozen cine probe when frozen and the live probe when running', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById(CASE_INPUTS[0]!.id), REST_PATIENT);
    const plax = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'plax')!, heart, thorax);
    const a4c = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'a4c')!, heart, thorax);
    const beforeSim = useSimStore.getState();
    const beforeHud = useHudStore.getState().hud;
    try {
      useSimStore.setState({ probe: plax });
      useHudStore.setState({
        hud: {
          frozen: true,
          acquisition: { probe: a4c, settings: beforeSim.settings },
        } as unknown as SimOutput,
      });
      const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
      const rig = createCameraRig(camera, () => thorax, () => {});
      rig.zoom.center();
      const frozenPos = poseFromControl(thorax, a4c).position;
      assert.ok(Math.abs(rig.orbit.tx - frozenPos.x) < 1e-9, `tx ${rig.orbit.tx} vs ${frozenPos.x}`);
      assert.ok(Math.abs(rig.orbit.ty - frozenPos.y) < 1e-9, `ty ${rig.orbit.ty} vs ${frozenPos.y}`);
      assert.ok(Math.abs(rig.orbit.tz - (frozenPos.z - 5)) < 1e-9, `tz ${rig.orbit.tz} vs ${frozenPos.z - 5}`);
      assert.equal(rig.orbit.r, 30);

      // once unfrozen, center() tracks the live store probe again
      useHudStore.setState({
        hud: {
          frozen: false,
          acquisition: { probe: a4c, settings: beforeSim.settings },
        } as unknown as SimOutput,
      });
      rig.zoom.center();
      const livePos = poseFromControl(thorax, plax).position;
      assert.ok(Math.abs(rig.orbit.tx - livePos.x) < 1e-9, `live tx ${rig.orbit.tx} vs ${livePos.x}`);
      assert.ok(Math.abs(rig.orbit.ty - livePos.y) < 1e-9, `live ty ${rig.orbit.ty} vs ${livePos.y}`);
      assert.ok(Math.abs(rig.orbit.tz - (livePos.z - 5)) < 1e-9, `live tz ${rig.orbit.tz} vs ${livePos.z - 5}`);
    } finally {
      useSimStore.setState({ probe: beforeSim.probe, settings: beforeSim.settings });
      useHudStore.setState({ hud: beforeHud });
    }
  });

  it('keeps live invertLR over hud.acquisition.settings while frozen so zoom.plane() faces the flipped side', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById(CASE_INPUTS[0]!.id), REST_PATIENT);
    const plax = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'plax')!, heart, thorax);
    const a4c = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'a4c')!, heart, thorax);
    const beamA4c = beamFrameFromPose(poseFromControl(thorax, a4c));
    const beforeSim = useSimStore.getState();
    const beforeHud = useHudStore.getState().hud;
    try {
      // Frozen cine frame acquired at A4C with depthCm=18 and invertLR=false, while live store has PLAX & invertLR=true
      useSimStore.setState({
        probe: plax,
        settings: { ...beforeSim.settings, depthCm: 14, invertLR: true },
      });
      useHudStore.setState({
        hud: {
          frozen: true,
          acquisition: {
            probe: a4c,
            settings: { ...beforeSim.settings, depthCm: 18, invertLR: false },
          },
        } as unknown as SimOutput,
      });

      const st = navigatorState();
      assert.equal(st.probe, a4c);
      assert.equal(st.settings.depthCm, 18);
      assert.equal(st.settings.invertLR, true);

      const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
      const rig = createCameraRig(camera, () => thorax, () => {});
      rig.zoom.plane();
      camera.updateMatrixWorld();
      const rightFlipped = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const latFlipped =
        rightFlipped.x * beamA4c.lateral.x +
        rightFlipped.y * beamA4c.lateral.y +
        rightFlipped.z * beamA4c.lateral.z;
      assert.ok(Math.abs(latFlipped - -1) < 1e-6, `frozen invertLR=true: right·lateral ${latFlipped}`);
      assert.equal(rig.orbit.r, Math.max(30, 18 * 2.5));

      // Toggling live invertLR back to false while still frozen flips the plane camera to +lateral
      useSimStore.setState({ settings: { ...beforeSim.settings, depthCm: 14, invertLR: false } });
      rig.zoom.plane();
      camera.updateMatrixWorld();
      const rightNormal = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const latNormal =
        rightNormal.x * beamA4c.lateral.x +
        rightNormal.y * beamA4c.lateral.y +
        rightNormal.z * beamA4c.lateral.z;
      assert.ok(Math.abs(latNormal - 1) < 1e-6, `frozen invertLR=false: right·lateral ${latNormal}`);
    } finally {
      useSimStore.setState({ probe: beforeSim.probe, settings: beforeSim.settings });
      useHudStore.setState({ hud: beforeHud });
    }
  });

  it('orbitBy after plane() moves smoothly (< 1° per px) with no elevation snap, no inversion, and |ray · up| < 1e-5', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById(CASE_INPUTS[0]!.id), REST_PATIENT);
    const before = useSimStore.getState();
    const pxRad = 0.006; // 1 px drag in navigatorInput
    const rayOf = (cam: THREE.PerspectiveCamera, o: { tx: number; ty: number; tz: number }) =>
      new THREE.Vector3(cam.position.x - o.tx, cam.position.y - o.ty, cam.position.z - o.tz).normalize();
    try {
      for (const id of ['a4c', 'rv-focused', 'subcostal-4c'] as const) {
        const control = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
        for (const invertLR of [false, true]) {
          useSimStore.setState({ probe: control, settings: { ...before.settings, invertLR } });
          const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
          const rig = createCameraRig(camera, () => thorax, () => {});
          rig.zoom.plane();
          camera.updateMatrixWorld();

          const r0 = rayOf(camera, rig.orbit);
          const screenRight0 = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).normalize();
          const screenUp0 = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1).normalize();

          // 1-px horizontal orbit: moves < 1° along camera screen-right and stays orthogonal to up
          rig.orbitBy(pxRad, 0);
          const r1 = rayOf(camera, rig.orbit);
          const azStepDeg = (r0.angleTo(r1) * 180) / Math.PI;
          assert.ok(azStepDeg > 0.1 && azStepDeg < 1, `${id} inv=${invertLR} azStep=${azStepDeg.toFixed(3)}°`);
          assert.ok(
            r1.clone().sub(r0).dot(screenRight0) > 0,
            `${id} inv=${invertLR}: +dAz must move camera toward screen-right`,
          );
          assert.ok(
            Math.abs(r1.dot(camera.up.clone().normalize())) < 1e-5,
            `${id} inv=${invertLR}: |ray·up| after az=${Math.abs(r1.dot(camera.up.clone().normalize()))}`,
          );

          // 1-px vertical orbit (+dEl = drag up): moves < 1° along camera screen-up (no 31° snap or inversion)
          rig.orbitBy(0, pxRad);
          const r2 = rayOf(camera, rig.orbit);
          const elStepDeg = (r1.angleTo(r2) * 180) / Math.PI;
          assert.ok(elStepDeg > 0.1 && elStepDeg < 1, `${id} inv=${invertLR} elStep=${elStepDeg.toFixed(3)}°`);
          assert.ok(
            r2.clone().sub(r1).dot(screenUp0) > 0,
            `${id} inv=${invertLR}: +dEl must move camera toward screen-up`,
          );
          assert.ok(
            Math.abs(r2.dot(camera.up.clone().normalize())) < 1e-5,
            `${id} inv=${invertLR}: |ray·up| after el=${Math.abs(r2.dot(camera.up.clone().normalize()))}`,
          );

          // Scene rebuild carries over non-default up -> freeUp remains true (no snap on rebuild)
          const saved = rig.state();
          const camRebuilt = new THREE.PerspectiveCamera(35, 1, 1, 300);
          const rebuilt = createCameraRig(camRebuilt, () => thorax, () => {}, saved);
          const rBeforeRebuild = rayOf(camRebuilt, rebuilt.orbit);
          rebuilt.orbitBy(pxRad, -pxRad);
          const rAfterRebuild = rayOf(camRebuilt, rebuilt.orbit);
          const rebuiltStepDeg = (rBeforeRebuild.angleTo(rAfterRebuild) * 180) / Math.PI;
          assert.ok(rebuiltStepDeg > 0.1 && rebuiltStepDeg < 1, `${id} rebuilt step=${rebuiltStepDeg.toFixed(3)}°`);
          assert.ok(Math.abs(rAfterRebuild.dot(camRebuilt.up.clone().normalize())) < 1e-5);

          // overview() and center() reset freeUp to false (clamped world-Y orbit)
          rebuilt.zoom.overview();
          rebuilt.orbitBy(0, -5);
          assert.equal(rebuilt.orbit.el, -0.7);
          assert.deepEqual([camRebuilt.up.x, camRebuilt.up.y, camRebuilt.up.z], [0, 1, 0]);

          rebuilt.zoom.plane();
          rebuilt.zoom.center();
          rebuilt.orbitBy(0, 5);
          assert.equal(rebuilt.orbit.el, 0.9);
          assert.deepEqual([camRebuilt.up.x, camRebuilt.up.y, camRebuilt.up.z], [0, 1, 0]);
        }
      }
    } finally {
      useSimStore.setState({ probe: before.probe, settings: before.settings });
    }
  });

  it('center() clamps elevation after plane() so subsequent orbitBy never snaps, and is a no-op when thorax is null', () => {
    const { heart, thorax } = buildCaseModels(loadCaseById(CASE_INPUTS[0]!.id), REST_PATIENT);
    const before = useSimStore.getState();
    const pxRad = 0.006;
    const rayOf = (cam: THREE.PerspectiveCamera, o: { tx: number; ty: number; tz: number }) =>
      new THREE.Vector3(cam.position.x - o.tx, cam.position.y - o.ty, cam.position.z - o.tz).normalize();
    try {
      for (const id of ['rv-focused', 'a4c', 'a5c', 'psax-av', 'subcostal-4c'] as const) {
        const control = canonicalControl(VIEW_TARGETS.find((v) => v.id === id)!, heart, thorax);
        for (const invertLR of [false, true]) {
          useSimStore.setState({ probe: control, settings: { ...before.settings, invertLR } });
          const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
          const rig = createCameraRig(camera, () => thorax, () => {});
          rig.zoom.plane();
          rig.zoom.center();
          assert.ok(rig.orbit.el >= -0.7 && rig.orbit.el <= 0.9, `${id} inv=${invertLR}: el=${rig.orbit.el}`);
          assert.deepEqual([camera.up.x, camera.up.y, camera.up.z], [0, 1, 0]);
          const r0 = rayOf(camera, rig.orbit);
          rig.orbitBy(pxRad, 0);
          const r1 = rayOf(camera, rig.orbit);
          const stepDeg = (r0.angleTo(r1) * 180) / Math.PI;
          assert.ok(stepDeg > 0.05 && stepDeg < 1, `${id} inv=${invertLR}: plane->center->orbitBy moved ${stepDeg.toFixed(3)}°`);
        }
      }

      // When thorax() is null, center() leaves orbit, camera.up, and freeUp completely untouched
      const rv = canonicalControl(VIEW_TARGETS.find((v) => v.id === 'rv-focused')!, heart, thorax);
      useSimStore.setState({ probe: rv, settings: { ...before.settings, invertLR: false } });
      let currentThorax: typeof thorax | null = thorax;
      const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
      const rig = createCameraRig(camera, () => currentThorax, () => {});
      rig.zoom.plane();
      const stateBefore = rig.state();
      const rayBefore = rayOf(camera, rig.orbit);

      currentThorax = null;
      rig.zoom.center();
      assert.deepEqual(rig.state(), stateBefore, 'center() with null thorax must not mutate orbit or up');

      // freeUp must still be true, so a 1-px orbitBy still moves < 1° with no snap
      rig.orbitBy(pxRad, 0);
      const rayAfter = rayOf(camera, rig.orbit);
      const stepDeg = (rayBefore.angleTo(rayAfter) * 180) / Math.PI;
      assert.ok(stepDeg > 0.1 && stepDeg < 1, `null-thorax center() broke freeUp: moved ${stepDeg.toFixed(3)}°`);
      assert.ok(Math.abs(rayAfter.dot(camera.up.clone().normalize())) < 1e-5);
    } finally {
      useSimStore.setState({ probe: before.probe, settings: before.settings });
    }
  });
});
