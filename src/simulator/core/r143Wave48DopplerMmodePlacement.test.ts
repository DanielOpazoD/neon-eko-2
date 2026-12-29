import assert from 'node:assert/strict';
import test from 'node:test';
import { spectralCursorForView, spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { listCases, loadCaseById } from '@/cases';
import { add, dot, normalize, scale, sub } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, heartAnchors, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { buildFlowParams, sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import { setup } from '@/simulator/doppler/spectral/spectralStripFixture';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { baseInput } from './baseInput';
import { SimulatorCore } from './simulatorCore';
import { runInflowChecks } from './wave48InflowChecks';
import { runMeasurementChecks, runTapseChecks } from './wave48MeasurementChecks';
import { runTdiChecks } from './wave48TdiChecks';

test('48 · 2 mm RVOT PW stays ventricular to the pulmonary hinge and aligned during ejection', (t) => {
  const viewId = 'psax-av';
  for (const { id } of listCases()) {
    const core = new SimulatorCore(loadCaseById(id), baseInput());
    try {
      const { heart, thorax, tables } = core.models;
      const a = heartAnchors(heart);
      const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
      core.setInput(baseInput({ probe }));
      core.step(0.025, false);
      const aim = core.request({ kind: 'canonicalControl', viewId, focus: 'rvot-pw' });
      assert.ok(
        aim?.kind === 'canonicalControl' && aim.cursorThetaRad != null && aim.gateDepthCm != null,
        id,
      );
      assert.equal(aim.gateLengthCm, 0.2, id);
      const fromSurvey = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
      assert.ok(
        fromSurvey?.kind === 'autoDopplerTarget' && fromSurvey.result.ok,
        id + JSON.stringify(fromSurvey),
      );
      assert.deepEqual(fromSurvey.result.probe, aim.control, id);
      assert.equal(fromSurvey.result.gateLengthCm, 0.2, id);
      assert.equal(fromSurvey.result.rCm, aim.gateDepthCm, id);
      assert.equal(fromSurvey.result.thetaRad, aim.cursorThetaRad, id);
      if (id === 'normal-excellent-window') {
        // The diagnostic PSAX plane cannot deliver <20° without a slide.
        // Never move the probe or claim alignment on a frozen survey.
        core.setInput(baseInput({ probe, frozen: true }));
        core.step(0.025);
        const frozen = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
        assert.ok(frozen?.kind === 'autoDopplerTarget' && !frozen.result.ok);
        assert.equal(frozen.result.reason, 'misaligned-view');
      }
      const spectral = { ...spectralDefaultsFor('pw'), ...spectralDefaultForView('pw', viewId, id) };
      assert.equal(spectral.gateLengthCm, 0.2, id);
      const beam = beamFrameFromPose(poseFromControl(thorax, aim.control));
      const dir = add(
        scale(beam.forward, Math.cos(aim.cursorThetaRad)),
        scale(beam.lateral, Math.sin(aim.cursorThetaRad)),
      );
      const { pulmonaryOpenS: open, pulmonaryCloseS: close } = tables.timings;
      const mid = (open + 0.4 * (close - open)) / tables.rrS;
      const pose = computeHeartPose(heart, cycleStateAt(tables, mid));
      const valve = add(a.rvotB, { x: pose.swingX, y: 0, z: pose.pvZ });
      const sample = makeSample();
      const initial = spectralCursorForView('pw', viewId, 16, undefined, 0, id);
      const base = beamFrameFromPose(poseFromControl(thorax, probe));
      const ray = add(
        scale(base.forward, Math.cos(initial.cursorThetaRad)),
        scale(base.lateral, Math.sin(initial.cursorThetaRad)),
      );
      const p0 = torsoToHeart(heart.frame, add(base.origin, scale(ray, initial.gateDepthCm)));
      const before = dot(sub(valve, p0), a.paDir);
      assert.ok(classifyHeart(heart, pose, p0.x, p0.y, p0.z, sample), id);
      assert.equal(sample.structure, Structure.Rvot, id);
      assert.ok(before >= 0.2 && before <= 0.6, id + ' initial ' + before);
      for (const offset of [-0.1, 0, 0.1]) {
        const p = torsoToHeart(heart.frame, add(beam.origin, scale(dir, aim.gateDepthCm + offset)));
        assert.ok(classifyHeart(heart, pose, p.x, p.y, p.z, sample), id);
        assert.equal(sample.tissue, Tissue.Blood, id);
        assert.equal(sample.structure, Structure.Rvot, id);
        const proximal = dot(sub(valve, p), a.paDir);
        if (!offset) assert.ok(proximal >= 0.2 && proximal <= 0.6, id + ' ' + proximal);
      }
      core.setInput(baseInput({ probe: aim.control }));
      core.step(0.1, false);
      const guided = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
      assert.ok(guided?.kind === 'autoDopplerTarget' && guided.result.ok, id + JSON.stringify(guided));
      const { rCm, thetaRad, gateLengthCm } = guided.result;
      assert.equal(gateLengthCm, 0.2, id);
      assert.ok(
        Math.abs(rCm - aim.gateDepthCm) < 0.01 && Math.abs(thetaRad - aim.cursorThetaRad) < 0.001,
        id,
      );
      core.setInput(
        baseInput({
          probe: aim.control,
          modality: 'pw',
          spectral,
          cursorThetaRad: thetaRad,
          gateDepthCm: rCm,
          display: { width: 868, height: 810 },
        }),
      );
      const hud = core.step(0.1);
      const angle = hud?.gate?.flowAngleDeg;
      t.diagnostic(id + ' ' + angle?.toFixed(2) + '°');
      assert.ok(angle != null && angle < 20, id);
      assert.equal(hud?.gate?.pwEjection?.structure, Structure.Rvot, id);
      assert.equal(hud?.view?.bestViewId, viewId, id);
      if (!['normal-excellent-window', 'pulmonary-hypertension-rv', 'mitral-stenosis-severe'].includes(id))
        continue;
      for (let i = 0; i < 20; i++) core.step(0.1, false, { render2d: false });
      const at = core.request({ kind: 'autoMeasureStrip', target: 'rvot-at' });
      assert.ok(
        at?.kind === 'autoMeasureStrip' && at.result.ok && at.result.target === 'rvot-at',
        id + JSON.stringify(at),
      );
      t.diagnostic(id + ' ' + at.result.atMs.toFixed(1) + ' ms');
      assert.ok(Math.abs(at.result.atMs / core.truth.rightHeart.rvotAccelerationTimeMs - 1) <= 0.08, id);
    } finally {
      core.dispose();
    }
  }
});

test('48 · PH jet and proximal convergence follow opposite sides of the moving pulmonary hinge', () => {
  const c = loadCaseById('pulmonary-hypertension-rv');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const a = heartAnchors(heart);
  // Probe the wedge where the tract and valve normals give opposite signs.
  const tract = normalize(sub(a.rvotB, a.rvotM));
  const offset = scale(normalize(sub(tract, a.paDir)), 0.3);
  const sample = makeSample();
  const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  for (const phase of [0.6, 0.65, 0.75]) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
    const hinge = add(a.rvotB, { x: pose.swingX, y: 0, z: pose.pvZ });
    for (const [p, side, other] of [
      [add(hinge, offset), Structure.Rvot, Structure.PulmonaryArtery],
      [sub(hinge, offset), Structure.PulmonaryArtery, Structure.Rvot],
    ] as const) {
      assert.ok(classifyHeart(heart, pose, p.x, p.y, p.z, sample));
      assert.equal(sample.tissue, Tissue.Blood);
      assert.equal(sample.structure, side);
      sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, f, side);
      assert.ok(f.present && f.vx * a.paDir.x + f.vy * a.paDir.y + f.vz * a.paDir.z < 0);
      sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, f, other);
      assert.equal(f.present, 0);
    }
  }
});

test('48 · functional MR CW peak on the received holosystolic signal', (t) => {
  const id = 'hfref-severe-mr';
  const core = new SimulatorCore(loadCaseById(id), baseInput());
  try {
    setup(core, id, 'mitral-cw', 'a4c', 480);
    for (let i = 0; i < 16; i++) core.step(0.1, false, { render2d: false });
    const trace = core.request({ kind: 'autoTraceBeat', outflow: 'mitral-regurgitation' });
    assert.ok(trace?.kind === 'autoTraceBeat' && trace.result.ok, JSON.stringify(trace));
    t.diagnostic(id + ' ' + trace.result.vmaxMps.toFixed(2) + ' m/s');
    assert.ok(Math.abs(trace.result.vmaxMps / 4.8 - 1) <= 0.08, String(trace.result.vmaxMps));
  } finally {
    core.dispose();
  }
});

test('48 · annular TDI presets, guided gates, measured velocities and saved tissue records', runTdiChecks);
test('48 · transmitral E, A, DT and AR contamination on the acquired 2.5 mm samples', runInflowChecks);
test('48 · RV-focused TAPSE preset and auto-target score 1 against the 3D hinge excursion', runTapseChecks);
test('48 · lateral MAPSE, manual and edited PHT, and M-mode technique', runMeasurementChecks);
