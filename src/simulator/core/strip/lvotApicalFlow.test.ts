import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot, orthonormalBasis, scale } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, ROOT_EXCURSION, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput, SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { buildFlowParams, sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import { lvotApexBlend } from '@/simulator/doppler/flow-primitives/jetProfiles';
import { LVOT_GATE_LENGTH_CM } from '@/simulator/doppler/lvotSection';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

const deg = (c: number) => (Math.acos(Math.min(1, c)) * 180) / Math.PI;

function canonicalCore(caseId: string, viewId: string) {
  const c = loadCaseById(caseId);
  const base: SimInput = {
    ...baseInput(),
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  const core = new SimulatorCore(c, base);
  const { heart, thorax, tables } = core.models;
  const inp: SimInput = {
    ...base,
    probe: canonicalControl(getViewTarget(viewId), heart, thorax),
  };
  core.setInput(inp);
  return { core, inp, heart, thorax, tables, truth: computeGroundTruth(c).lvot };
}

describe('apical LVOT flow: direction bent toward the apex, speed kept', () => {
  it('weights the apex→valve line in the subvalvular core only, back to the tract axis at the walls and under the mitral tips', () => {
    assert.equal(lvotApexBlend(0.3, 0), 0);
    assert.equal(lvotApexBlend(0, 0), 0);
    assert.ok(lvotApexBlend(-0.5, 0) > 0.3 && lvotApexBlend(-0.5, 0) < 0.5);
    assert.equal(lvotApexBlend(-1.2, 0), 1);
    assert.equal(lvotApexBlend(-1.5, 0.4), 1);
    assert.equal(lvotApexBlend(-2.4, 0), 0);
    assert.ok(lvotApexBlend(-1.2, 0.6) > 0.4 && lvotApexBlend(-1.2, 0.6) < 0.6);
    assert.equal(lvotApexBlend(-1.2, 0.8), 0);
    for (let t = -0.05; t > -1.2; t -= 0.05) assert.ok(lvotApexBlend(t - 0.05, 0.2) >= lvotApexBlend(t, 0.2));
  });

  it('turns the subvalvular velocity toward the apex at Q/A, and keeps the aortic axis above the valve and in SAM', () => {
    for (const caseId of ['normal-excellent-window', 'hocm-sam']) {
      const c = loadCaseById(caseId);
      const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const { ejectionStartS, ejectionEndS } = tables.timings;
      const phase = (ejectionStartS + 0.3 * (ejectionEndS - ejectionStartS)) / tables.rrS;
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      const valve = { x: flow.avCenter.x + pose.swingX, y: flow.avCenter.y, z: flow.avCenter.z + pose.zAnn * ROOT_EXCURSION };
      const toValve = { x: flow.avCenter.x, y: flow.avCenter.y, z: valve.z - (heart.lv.lengthCm - 0.3) };
      const apexLine = scale(toValve, 1 / Math.hypot(toValve.x, toValve.y, toValve.z));
      const v = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const across = orthonormalBasis(flow.avAxis).u;
      const at = (t: number, structure: number, offsetCm = 0) => {
        const p = add(add(valve, scale(flow.avAxis, t)), scale(across, offsetCm));
        sampleFlow(flow, tables, pose, phase, p.x, p.y, p.z, v, structure);
        const speed = Math.hypot(v.vx, v.vy, v.vz);
        const u = { x: v.vx / speed, y: v.vy / speed, z: v.vz / speed };
        return { speed, fromAxis: deg(dot(u, flow.avAxis)), fromApex: deg(dot(u, apexLine)) };
      };
      const tract = deg(dot(flow.avAxis, apexLine));
      const lvot = at(-0.5, Structure.Lvot);
      const root = at(0.3, Structure.AorticRoot);
      assert.ok(root.fromAxis < 0.5, `${caseId}: above the valve the jet follows the aortic axis (${root.fromAxis.toFixed(1)}°)`);
      if (caseId === 'hocm-sam') {
        assert.ok(lvot.fromAxis < 0.5, `SAM conduit keeps the tract axis (${lvot.fromAxis.toFixed(1)}°)`);
        continue;
      }
      // At 0.5 cm the tract carries exactly Q/A (the PW LVOT plane): the bend must not change it.
      const qa = sampleTable(tables.aorticFlowMlps, phase) / flow.lvotAreaCm2 / 100;
      assert.ok(Math.abs(lvot.speed / qa - 1) < 0.01, `LVOT speed ${lvot.speed.toFixed(3)} vs Q/A ${qa.toFixed(3)} m/s`);
      assert.ok(tract > 20, `the modelled tract is ${tract.toFixed(1)}° off the apex line`);
      assert.ok(lvot.fromAxis > 5 && lvot.fromApex < tract - 5, `bent ${lvot.fromAxis.toFixed(1)}° toward the apex`);
      // Flat entrance run: where annular descent leaves a fixed apical gate at peak ejection (~1.1 cm
      // below the valve) the tract still carries Q/A, not the tapered 0.80 × Q/A it read before.
      const entrance = at(-1.2, Structure.Lvot);
      assert.ok(Math.abs(entrance.speed / qa - 1) < 0.02, `1.2 cm below the valve ${entrance.speed.toFixed(3)} vs Q/A ${qa.toFixed(3)} m/s`);
      const upstream = at(-1.3, Structure.Lvot);
      assert.ok(upstream.fromApex < 1, `1.3 cm below the valve the flow arrives along the apex line (${upstream.fromApex.toFixed(1)}°)`);
      // Next to the septum / anterior mitral leaflet the streamlines run along the tract wall.
      const wall = at(-0.5, Structure.Lvot, 0.85 * Math.sqrt(flow.lvotAreaCm2 / Math.PI));
      assert.ok(wall.speed > 0.05 && wall.fromAxis < 0.5, `near the wall ${wall.fromAxis.toFixed(1)}° off the tract axis`);
    }
  });

  it('places the one-click TSVI gate in the tract during ejection, aligned within 18° at canonical A5C', () => {
    for (const caseId of ['normal-excellent-window', 'aortic-stenosis-severe', 'hfref-severe-mr']) {
      const { core, inp } = canonicalCore(caseId, 'a5c');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const target = core.request({ kind: 'autoDopplerTarget', target: 'lvot' });
        assert.ok(target?.kind === 'autoDopplerTarget' && target.result.ok, `${caseId}: ${JSON.stringify(target)}`);
        core.setInput({ ...inp, modality: 'pw', cursorThetaRad: target.result.thetaRad, gateDepthCm: target.result.rCm, spectral: spectralDefaultsFor('pw') });
        for (let i = 0; i < 5; i++) core.step(0.05, false, { render2d: false });
        const out: SimOutput | null = core.step(0.05);
        const ejection = out?.gate?.pwEjection;
        // In AS a gate that follows annular descent across the valve reads the 4 m/s jet in the root.
        assert.equal(ejection?.structure, Structure.Lvot, `${caseId}: ejection-phase site ${ejection?.structure}`);
        assert.ok((ejection?.flowAngleDeg ?? 90) <= 18, `${caseId}: ejection angle ${ejection?.flowAngleDeg?.toFixed(1)}°`);
      } finally {
        core.dispose();
      }
    }
  });

  it('keeps the HOCM one-click gate proximal to the SAM neck, or declines it', () => {
    for (const viewId of ['a3c', 'a5c']) {
      const { core, inp, heart, thorax, tables } = canonicalCore('hocm-sam', viewId);
      try {
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const target = core.request({ kind: 'autoDopplerTarget', target: 'lvot' });
        assert.equal(target?.kind, 'autoDopplerTarget');
        if (target?.kind !== 'autoDopplerTarget') continue;
        // The canonical A3C plane shows a clean proximal tract; A5C may not, and then no gate is placed.
        if (viewId === 'a3c') assert.ok(target.result.ok, JSON.stringify(target.result));
        if (!target.result.ok) continue;
        // A2 can cross even a proximal gate between the displayed frames.
        // Check the physical sample four times as finely as the planning sweep.
        const { thetaRad, rCm } = target.result;
        const beam = beamFrameFromPose(poseFromControl(thorax, inp.probe));
        const ray = add(scale(beam.forward, Math.cos(thetaRad)), scale(beam.lateral, Math.sin(thetaRad)));
        const gate = [-0.5, 0, 0.5].map(t =>
          torsoToHeart(heart.frame, add(beam.origin, scale(ray, rCm + t * LVOT_GATE_LENGTH_CM))),
        );
        const { ejectionStartS, ejectionEndS } = tables.timings;
        const sample = makeSample();
        for (let i = 0; i <= 96; i++) {
          const phase = (ejectionStartS + (ejectionEndS - ejectionStartS) * i / 96) / tables.rrS;
          const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
          for (const { x, y, z } of gate) {
            assert.ok(classifyHeart(heart, pose, x, y, z, sample));
            assert.equal(sample.tissue, Tissue.Blood, `${viewId} at φ=${phase}, structure ${sample.structure}`);
          }
        }
        core.setInput({ ...inp, modality: 'pw', cursorThetaRad: target.result.thetaRad, gateDepthCm: target.result.rCm, spectral: spectralDefaultsFor('pw') });
        for (let i = 0; i < 5; i++) core.step(0.05, false, { render2d: false });
        const out: SimOutput | null = core.step(0.05);
        assert.equal(out?.gate?.pwEjection?.structure, Structure.Lvot, `${viewId}: ejection-phase site`);
        assert.equal(out?.gate?.pwEjection?.samSite, 'proximal', `${viewId}: SAM site`);
      } finally {
        core.dispose();
      }
    }
  });

  it('reads the guided LVOT VTI within 12 % of the model (intercostal window, ejection cine, auto scale)', () => {
    // The three cases that read 14.5–15 % low before the flat entrance run and the apical bend.
    for (const caseId of ['normal-excellent-window', 'mvp-primary-mr', 'pulmonary-hypertension-rv']) {
      const { core, inp, truth } = canonicalCore(caseId, 'a5c');
      try {
        for (let i = 0; i < 20; i++) core.step(0.05, false);
        const aim = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'lvot-pw-intercostal' });
        assert.ok(aim?.kind === 'canonicalControl');
        const depthCm = aim.minDepthCm && inp.settings.depthCm < aim.minDepthCm
          ? Math.min(30, 2 * Math.ceil(aim.minDepthCm / 2))
          : inp.settings.depthCm;
        const view: SimInput = { ...inp, probe: aim.control, settings: { ...inp.settings, depthCm } };
        core.setInput(view);
        for (let i = 0; i < 36; i++) core.step(0.05, false);
        const gate = core.request({ kind: 'autoLvotGate', ejectionCine: true });
        assert.ok(gate?.kind === 'autoLvotGate' && gate.result.ok, `${caseId}: ${JSON.stringify(gate)}`);
        const pw: SimInput = { ...view, modality: 'pw', cursorThetaRad: gate.result.thetaRad, gateDepthCm: gate.result.rCm, spectral: spectralDefaultsFor('pw') };
        core.setInput(pw);
        for (let i = 0; i < 40; i++) core.step(0.05, false, { render2d: false });
        const scale = core.request({ kind: 'autoStripScale', target: 'lvot' });
        assert.ok(scale?.kind === 'autoStripScale' && scale.setup?.scaleMps, `${caseId}: ${JSON.stringify(scale)}`);
        core.setInput({ ...pw, spectral: { ...pw.spectral, scaleMps: scale.setup.scaleMps, baselineShiftMps: scale.setup.baselineShiftMps ?? 0 } });
        for (let i = 0; i < 50; i++) core.step(0.05, false, { render2d: false });
        const trace = core.request({ kind: 'autoTraceBeat', outflow: 'lvot' });
        assert.ok(trace?.kind === 'autoTraceBeat' && trace.result.ok, `${caseId}: ${JSON.stringify(trace)}`);
        const error = trace.result.vtiCm / truth.vtiCm - 1;
        assert.ok(Math.abs(error) < 0.12, `${caseId}: LVOT VTI ${trace.result.vtiCm.toFixed(1)} vs ${truth.vtiCm.toFixed(1)} cm`);
      } finally {
        core.dispose();
      }
    }
  });
});
