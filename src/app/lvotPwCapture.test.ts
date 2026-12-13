import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateCapture, specFor } from './measurementCapture';
import type { SimOutput, GateInfo } from '@/simulator/core/protocol';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';

test('TSVI PW grades forward ejection at the physical gate when the dominant jet is diastolic', () => {
  const gate: GateInfo = {
    thetaRad: 0,
    depthCm: 12,
    tissue: Tissue.Blood,
    structure: Structure.LvCavity,
    peakFlowStructure: Structure.LvCavity,
    flowPresent: true,
    flowAngleDeg: 71,
    lineStructures: [],
    pwEjection: { structure: Structure.Lvot, flowAngleDeg: 18 },
  };
  const hud = { phase: 0.8, gate, view: { bestViewId: 'a5c', score: 85 } } as SimOutput;
  const grade = () => evaluateCapture(specFor('lvot-vti'), hud, 'pw', null, {})!.findings;
  assert.equal(grade().find((f) => f.code === 'alignment')?.level, 'ok');
  assert.equal(grade().find((f) => f.code === 'placement')?.level, 'ok');
  gate.pwEjection = { structure: Structure.LvCavity, flowAngleDeg: 14 };
  assert.equal(grade().find((f) => f.code === 'placement')?.level, 'invalid');
  gate.pwEjection = { structure: Structure.Lvot, flowAngleDeg: 20.3 };
  const angle = grade().find((f) => f.code === 'alignment');
  assert.equal(angle?.level, 'warn');
  assert.match(angle?.message ?? '', /20,3°/);
  gate.pwEjection = { structure: Structure.Lvot, flowAngleDeg: 17, samSite: 'accelerating' };
  assert.equal(grade().find((f) => f.code === 'placement')?.level, 'invalid');
  gate.pwEjection.samSite = 'proximal';
  assert.match(grade().find((f) => f.code === 'placement')?.message ?? '', /antes de la aceleración/);
  delete gate.pwEjection;
  assert.equal(grade().find((f) => f.code === 'alignment')?.level, 'invalid');
});

test('TSVI PW peak velocity is graded on the ejection angle, like the VTI', () => {
  // severe AR: the whole-beat fastest flow at the gate is the diastolic regurgitant jet
  const gate: GateInfo = {
    thetaRad: 0,
    depthCm: 12,
    tissue: Tissue.Blood,
    structure: Structure.LvCavity,
    peakFlowStructure: Structure.LvCavity,
    flowPresent: true,
    flowAngleDeg: 71,
    lineStructures: [],
    pwEjection: { structure: Structure.Lvot, flowAngleDeg: 18 },
  };
  const hud = { phase: 0.2, gate, view: { bestViewId: 'a5c', score: 85 } } as SimOutput;
  const grade = (modality = 'pw') => evaluateCapture(specFor('lvot-peak-velocity'), hud, modality, null, {})!.findings;
  assert.equal(grade().find((f) => f.code === 'alignment')?.level, 'ok');
  assert.equal(grade().find((f) => f.code === 'placement')?.level, 'ok');
  // CW keeps the line's own angle
  assert.equal(grade('cw').find((f) => f.code === 'alignment')?.level, 'invalid');
  // the SAM-site note stays with the LVOT VTI
  gate.pwEjection = { structure: Structure.Lvot, flowAngleDeg: 17, samSite: 'accelerating' };
  assert.notEqual(grade().find((f) => f.code === 'placement')?.level, 'invalid');
  gate.pwEjection = { structure: Structure.Lvot, flowAngleDeg: null };
  assert.equal(grade().find((f) => f.code === 'alignment')?.level, 'warn');
  delete gate.pwEjection;
  assert.equal(grade().find((f) => f.code === 'alignment')?.level, 'invalid');
});
