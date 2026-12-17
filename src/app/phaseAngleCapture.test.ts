import assert from 'node:assert/strict';
import test from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { evaluateCapture, phaseFlowAngleDeg, specFor } from './measurementCapture';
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

test('phaseFlowAngleDeg selects the spec half only for compatible CW/TDI specs', () => {
  const gate: GateInfo = {
    thetaRad: 0,
    depthCm: 10,
    tissue: Tissue.Blood,
    structure: Structure.LvCavity,
    flowPresent: true,
    flowAngleDeg: 38.5,
    phaseAngleDeg: { systole: 38.5, diastole: 3.8 },
    lineStructures: [Structure.LvCavity],
  };
  assert.equal(phaseFlowAngleDeg(specFor('mitral-e'), 'cw', gate), 3.8);
  assert.equal(phaseFlowAngleDeg(specFor('mitral-pht'), 'cw', gate), 3.8);
  assert.equal(phaseFlowAngleDeg(specFor('mitral-vti'), 'cw', gate), 3.8);
  assert.equal(phaseFlowAngleDeg(specFor('mr-vmax'), 'cw', gate), 38.5);
  assert.equal(phaseFlowAngleDeg(specFor('mitral-e'), 'pw', gate), null);
  assert.equal(phaseFlowAngleDeg(specFor('lv-edd'), 'cw', gate), null);
  assert.equal(phaseFlowAngleDeg(specFor('pv-s'), 'cw', gate), null);
  assert.equal(phaseFlowAngleDeg(specFor('rv-s-prime'), 'tdi', gate), 38.5);
  assert.equal(phaseFlowAngleDeg(specFor('e-prime-septal'), 'tdi', gate), 3.8);
});

test('CW mitral-e and mitral-pht grade placement on cwMitralCoreMps while preserving synthetic undefined compatibility', () => {
  const baseGate: GateInfo = {
    thetaRad: 0,
    depthCm: 10,
    tissue: Tissue.Blood,
    structure: Structure.LvCavity,
    flowPresent: true,
    flowAngleDeg: 4,
    phaseAngleDeg: { systole: 4, diastole: 4 },
    lineStructures: [Structure.LvCavity],
  };
  const evalPlacement = (id: string, cwMitralCoreMps: number | undefined) =>
    evaluateCapture(
      specFor(id),
      { phase: 0.6, gate: { ...baseGate, cwMitralCoreMps }, view: { bestViewId: 'a4c', score: 85 } } as SimOutput,
      'cw',
      null,
      {},
    )!;

  for (const id of ['mitral-e', 'mitral-pht']) {
    assert.equal(evalPlacement(id, undefined).score, 1, `${id}: undefined stays backward-compatible`);
    assert.equal(evalPlacement(id, 0.7).score, 1, `${id}: strong core scores 1.0`);
    const offCore = evalPlacement(id, 0);
    assert.ok(offCore.score < 1, `${id}: off-core must be penalized`);
    assert.equal(offCore.findings.find((f) => f.code === 'placement')?.level, 'invalid');
  }
});

test('CW mitral-e and mitral-pht score 1.0 on aligned (-2°..+2°) lines across all 10 mitral-CW cases and penalize off-core MS lines', () => {
  let checkedCases = 0;
  for (const meta of listCases()) {
    const c = loadCaseById(meta.id);
    const inp = { ...baseInput(), quality: 'low' as const, rendererBackend: 'procedural' as const };
    const core = new SimulatorCore(c, inp);
    try {
      const probe = canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax);
      const a4c = { ...inp, probe };
      core.setInput(a4c);
      for (let i = 0; i < 18; i++) core.step(0.05);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-cw' });
      if (tgt?.kind !== 'autoDopplerTarget' || !tgt.result.ok) continue;
      checkedCases++;
      const th0 = tgt.result.thetaRad;
      const rCm = tgt.result.rCm;
      for (const deg of [-2, 0, 2]) {
        core.setInput({
          ...a4c,
          modality: 'cw',
          cursorThetaRad: th0 + (deg * Math.PI) / 180,
          gateDepthCm: rCm,
          spectral: spectralDefaultsFor('cw'),
        });
        let out: SimOutput | null = null;
        for (let i = 0; i < 4; i++) out = core.step(0.05) ?? out;
        assert.ok(out?.gate);
        assert.ok(
          (out.gate.cwMitralCoreMps ?? 0) >= 0.25,
          `${c.id} ${deg}°: expected cwMitralCoreMps >= 0.25, got ${out.gate.cwMitralCoreMps}`,
        );
        for (const id of ['mitral-e', 'mitral-pht']) {
          const tech = evaluateCapture(specFor(id), out, 'cw', null, {});
          assert.equal(tech?.score, 1, `${c.id} ${deg}° ${id}: expected score 1.0, got ${tech?.score}`);
        }
      }
      if (c.id === 'mitral-stenosis-severe') {
        for (const deg of [-8, -4, 4, 8, 12]) {
          core.setInput({
            ...a4c,
            modality: 'cw',
            cursorThetaRad: th0 + (deg * Math.PI) / 180,
            gateDepthCm: rCm,
            spectral: spectralDefaultsFor('cw'),
          });
          let out: SimOutput | null = null;
          for (let i = 0; i < 4; i++) out = core.step(0.05) ?? out;
          assert.ok(out?.gate);
          assert.ok(
            (out.gate.cwMitralCoreMps ?? 99) < 0.25,
            `MS off-core ${deg}°: expected cwMitralCoreMps < 0.25, got ${out.gate.cwMitralCoreMps}`,
          );
          for (const id of ['mitral-e', 'mitral-pht']) {
            const res = evaluateCapture(specFor(id), out, 'cw', null, {});
            assert.ok(res, `MS off-core ${deg}° ${id} technique result`);
            assert.ok(res.score < 1, `MS off-core ${deg}° ${id} must be penalized`);
            assert.equal(
              res.findings.find((f) => f.code === 'placement')?.level,
              'invalid',
              `MS off-core ${deg}° ${id} must emit an invalid placement finding`,
            );
          }
        }
      }
    } finally {
      core.dispose();
    }
  }
  assert.equal(checkedCases, 10, 'expected 10 mitral-CW cases in the catalogue');
});

test('CW mitral placement stays ok on dead-center 23–25° oblique rays (alignment warn only, score 0.75)', () => {
  for (const caseId of ['normal-excellent-window', 'mitral-stenosis-severe'] as const) {
    const c = loadCaseById(caseId);
    const inp = { ...baseInput(), quality: 'low' as const, rendererBackend: 'procedural' as const };
    const core = new SimulatorCore(c, inp);
    try {
      const base = canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax);
      const probe = { ...base, u: base.u - 3.5 };
      delete probe.grip;
      core.setInput({ ...inp, probe });
      for (let i = 0; i < 18; i++) core.step(0.05);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok, `${caseId} du=-3.5 mitral-inflow target`);
      core.setInput({
        ...inp,
        probe,
        modality: 'cw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: spectralDefaultsFor('cw'),
      });
      let out: SimOutput | null = null;
      for (let i = 0; i < 5; i++) out = core.step(0.05) ?? out;
      assert.ok(out?.gate);
      const diaAngle = out.gate.phaseAngleDeg?.diastole ?? 0;
      assert.ok(diaAngle > 20 && diaAngle <= 32, `${caseId}: expected 20° < diaAngle <= 32°, got ${diaAngle.toFixed(1)}°`);
      assert.ok(
        (out.gate.cwMitralCoreMps ?? 0) >= 0.25,
        `${caseId}: dead-center oblique CW ray must read cwMitralCoreMps >= 0.25, got ${out.gate.cwMitralCoreMps}`,
      );
      for (const id of ['mitral-e', 'mitral-pht']) {
        const res = evaluateCapture(specFor(id), out, 'cw', null, {});
        assert.ok(res, `${caseId} ${id} technique result`);
        assert.equal(res.findings.find((f) => f.code === 'placement')?.level, 'ok', `${caseId} ${id} placement`);
        assert.equal(res.findings.find((f) => f.code === 'alignment')?.level, 'warn', `${caseId} ${id} alignment`);
        assert.equal(res.score, 0.75, `${caseId} ${id} score`);
      }
    } finally {
      core.dispose();
    }
  }
});
