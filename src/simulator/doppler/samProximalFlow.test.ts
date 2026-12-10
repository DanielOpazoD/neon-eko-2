import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot, orthonormalBasis, scale } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { buildFlowParams, sampleFlow } from './flow-primitives/flowField';
import { gateInSamAcceleration, mitralJetOverlapCm } from './lvotSection';

test('a 3 mm PW sample can straddle the mitral jet even when its centre is outside the neck', () => {
  const jet = { centre: { x: 0, y: 0, z: 0 }, radius: 0.17 };
  const direction = { x: 0, y: 0, z: -1 };
  const rim = { x: 0.26, y: 0, z: -0.24 };
  assert.equal(mitralJetOverlapCm(rim, 0, jet, direction), 0);
  assert.ok(mitralJetOverlapCm(rim, 0.15, jet, direction) > 0.05);
  assert.equal(mitralJetOverlapCm({ ...rim, x: 0.42 }, 0.15, jet, direction), 0);
});

test('SAM transports forward flow in the proximal section while the late local obstruction keeps its CW jet', () => {
  const c = loadCaseById('hocm-sam');
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const basis = orthonormalBasis(flow.avAxis);
  const radius = Math.sqrt(flow.lvotAreaCm2 / Math.PI);
  const v = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
  const { ejectionStartS, ejectionEndS } = tables.timings;
  let peakJet = 0;
  for (let k = 0; k < 60; k++) {
    const u = (k + 0.5) / 60;
    const phase = (ejectionStartS + u * (ejectionEndS - ejectionStartS)) / tables.rrS;
    const q = sampleTable(tables.aorticFlowMlps, phase);
    if (q < 5) continue;
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
    const annulus = {
      x: flow.avCenter.x + pose.swingX,
      y: flow.avCenter.y,
      z: flow.avCenter.z + pose.zAnn * ROOT_EXCURSION,
    };
    const proximal = add(annulus, scale(flow.avAxis, -1.55));
    const neck = add(annulus, scale(flow.avAxis, -0.6));
    assert.equal(gateInSamAcceleration(flow, tables, pose, phase, proximal, 0.3), false);
    if (u > 0.65 && u < 0.9)
      assert.equal(gateInSamAcceleration(flow, tables, pose, phase, neck, 0.3), true);
    // Equal-area rings integrate axial flux independently of the model's stored VTI.
    let flux = 0;
    for (let i = 0; i < 40; i++) {
      const r = radius * Math.sqrt((i + 0.5) / 40);
      const p = add(proximal, scale(basis.u, r));
      sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, v, Structure.Lvot);
      flux += (dot(flow.avAxis, { x: v.vx, y: v.vy, z: v.vz }) * 100 * flow.lvotAreaCm2) / 40;
      assert.ok(v.dispersion <= 0.06);
    }
    assert.ok(Math.abs(flux / q - 1) < 0.04, `Proximal Q/Qao = ${flux / q} at ${u} of ejection`);
    sampleFlow(flow, tables, pose, phase, neck.x, neck.y, neck.z, v, Structure.Lvot);
    peakJet = Math.max(peakJet, Math.hypot(v.vx, v.vy, v.vz));
  }
  assert.ok(Math.abs(4 * peakJet ** 2 - 64) < 2, `SAM peak pressure = ${4 * peakJet ** 2}`);
});
