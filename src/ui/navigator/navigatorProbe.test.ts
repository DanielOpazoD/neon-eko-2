import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildProbe, placeProbeAndFan } from './navigatorProbe';
import { anteriorLiftAt } from './thoraxClearance';

describe('3D navigator fan on the acoustic plane', () => {
  // severe AR: the largest chest-wall lift of the cases (1.05 cm), PSAX-PM the largest fan offset it caused (0.78 cm)
  const { heart, thorax } = buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT);
  const pose = poseFromControl(thorax, canonicalControl(getViewTarget('psax-pm'), heart, thorax));
  const acoustic = beamFrameFromPose(pose);
  const depthCm = 16;

  const place = (liftCm: number) => {
    const { probe } = buildProbe();
    const fan = new THREE.Mesh(new THREE.BufferGeometry());
    const edges = new THREE.LineSegments(new THREE.BufferGeometry());
    const placed = placeProbeAndFan(probe, fan, edges, pose, liftCm, depthCm, 80);
    return { probe, fan, edges, ...placed };
  };
  const points = (obj: THREE.Mesh | THREE.LineSegments) => {
    const a = obj.geometry.getAttribute('position') as THREE.BufferAttribute;
    return Array.from({ length: a.count }, (_, i) => new THREE.Vector3(a.getX(i), a.getY(i), a.getZ(i)));
  };
  const O = new THREE.Vector3(acoustic.origin.x, acoustic.origin.y, acoustic.origin.z);
  const n = new THREE.Vector3(acoustic.normal.x, acoustic.normal.y, acoustic.normal.z);
  const offPlane = (p: THREE.Vector3) => Math.abs(n.dot(p.clone().sub(O)));

  it('casts the fan from the image apex, on the plane that cuts the heart, with the probe on the drawn skin', () => {
    const lift = anteriorLiftAt(thorax, pose.position.x, 1.05);
    assert.ok(lift > 1, `AR PSAX-PM lift ${lift.toFixed(2)} cm`);
    const { probe, fan, edges, beam, lens } = place(lift);
    assert.deepEqual(beam, acoustic);
    assert.deepEqual(lens, { x: pose.position.x, y: pose.position.y, z: pose.position.z + lift });
    assert.ok(probe.position.distanceTo(new THREE.Vector3(lens.x, lens.y, lens.z)) < 1e-12, 'probe on the lifted skin');

    const fanPts = points(fan);
    for (const p of fanPts) assert.ok(offPlane(p) < 1e-5, `fan vertex ${offPlane(p).toExponential(1)} cm off the cut`);
    // the far arc lies at the image depth from the image apex
    const far = Math.max(...fanPts.map((p) => p.distanceTo(O)));
    assert.ok(Math.abs(far - depthCm) < 1e-4, `far arc at ${far.toFixed(4)} cm`);

    // the edges too, but for the stem that joins the lens to the apex
    const edgePts = points(edges);
    const L = new THREE.Vector3(lens.x, lens.y, lens.z);
    let stems = 0;
    for (let i = 0; i < edgePts.length; i += 2) {
      const a = edgePts[i]!;
      const b = edgePts[i + 1]!;
      if (a.distanceTo(L) < 1e-5 && b.distanceTo(O) < 1e-5) {
        stems++;
        continue;
      }
      assert.ok(offPlane(a) < 1e-5 && offPlane(b) < 1e-5, 'fan edge off the cut');
      assert.ok(a.distanceTo(O) < depthCm + 1e-4 && b.distanceTo(O) < depthCm + 1e-4);
    }
    assert.equal(stems, 1, 'one stem from the lens to the apex');
  });

  it('draws no stem when the chest wall is not lifted', () => {
    const lifted = points(place(1).edges).length;
    const { edges, lens } = place(0);
    assert.deepEqual(lens, { ...pose.position });
    assert.equal(points(edges).length, lifted - 2);
    for (const p of points(edges)) assert.ok(offPlane(p) < 1e-5);
  });
});
