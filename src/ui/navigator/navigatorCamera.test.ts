import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { qRotate } from '@/core/quat';
import { v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { useSimStore } from '@/app/store';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';
import { canonicalControl } from '@/simulator/windows/viewTargets';
import { createCameraRig, narrowPanelFovDeg } from './navigatorCamera';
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
});
