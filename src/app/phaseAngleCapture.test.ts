import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateCapture, specFor } from './measurementCapture';
import type { SimOutput, GateInfo } from '@/simulator/core/protocol';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';

const alignment = (id: string, hud: SimOutput, modality: string) =>
  evaluateCapture(specFor(id), hud, modality, null, {})!.findings.find((f) => f.code === 'alignment');

test('CW grades each measurement on the jet of its own half of the beat', () => {
  // MVP A4C mitral line: the MR jet at 38.5° in systole, the inflow at 3.8° in diastole
  const gate: GateInfo = {
    thetaRad: 0,
    depthCm: 12,
    tissue: Tissue.Blood,
    structure: Structure.LvCavity,
    peakFlowStructure: Structure.LvCavity,
    flowPresent: true,
    flowAngleDeg: 38.5,
    phaseAngleDeg: { systole: 38.5, diastole: 3.8 },
    lineStructures: [Structure.MitralAnterior, Structure.LvCavity],
  };
  const hud = { phase: 0.6, gate, view: { bestViewId: 'a4c', score: 85 } } as SimOutput;
  for (const id of ['mitral-e', 'mitral-pht', 'mitral-vti']) assert.equal(alignment(id, hud, 'cw')?.level, 'ok', id);
  assert.match(alignment('mitral-e', hud, 'cw')?.message ?? '', /3,8°/);
  assert.equal(alignment('mr-vmax', hud, 'cw')?.level, 'invalid');
  // PW keeps the gate's own angle
  assert.equal(alignment('mitral-e', hud, 'pw')?.level, 'invalid');
  // a half without flow (under the floor) keeps the whole-beat angle
  gate.phaseAngleDeg = { systole: 38.5, diastole: null };
  assert.equal(alignment('mitral-e', hud, 'cw')?.level, 'invalid');
});

test('TDI grades S′ on the wall motion in ejection and e′ on the motion after mitral opening', () => {
  const gate: GateInfo = {
    thetaRad: 0,
    depthCm: 14,
    tissue: Tissue.Myocardium,
    structure: Structure.RvWall,
    peakFlowStructure: Structure.RvWall,
    flowPresent: true,
    flowAngleDeg: 35,
    phaseAngleDeg: { systole: 18, diastole: 36 },
    lineStructures: [],
  };
  const hud = { phase: 0.2, gate, view: { bestViewId: 'rv-focused', score: 85 } } as SimOutput;
  assert.equal(alignment('rv-s-prime', hud, 'tdi')?.level, 'ok');
  gate.structure = gate.peakFlowStructure = Structure.LvWallLateral;
  gate.phaseAngleDeg = { systole: 5, diastole: 25 };
  assert.equal(alignment('e-prime-lateral', hud, 'tdi')?.level, 'warn');
});
