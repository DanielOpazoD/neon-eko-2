import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { deriveCalculations, measuredRightAtrialPressure, rightAtrialPressure } from '@/education/report';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { classifyStructurePolar } from '@/simulator/core/requestRouter';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { findDopplerTargetFromPolar } from './autoDopplerTarget';
import { MEASUREMENT_SPECS } from './protocol';
import { tapseCine } from './tapseCine';
import type { Measurement } from './types';

function specById(id: string) {
  const s = MEASUREMENT_SPECS.find((m) => m.id === id);
  assert.ok(s, `Missing protocol spec for ${id}`);
  return s;
}

describe('Automatic 2D & Doppler Right-Heart + IVC measurements (Paquete 2)', () => {
  it('measures subcostal IVC expiratory & inspiratory diameters, collapse %, and ASE RAP accurately across normal, PH, and tamponade', () => {
    const cases = [
      { id: 'normal-excellent-window', expectedRap: 3 },
      { id: 'pulmonary-hypertension-rv', expectedRap: 15 },
      { id: 'pericardial-effusion-tamponade', expectedRap: 15 },
    ] as const;

    for (const { id: caseId, expectedRap } of cases) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const initPatient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration: 'expiration' as const };
      const base = {
        ...baseInput(),
        patient: initPatient,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, base);
      try {
        const runResp = (respiration: 'expiration' | 'inspiration') => {
          const patient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration };
          core.setInput({ ...base, patient });
          const { heart, thorax } = core.models;
          const ctrl = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
          core.setInput({ ...base, patient, probe: ctrl });
          for (let i = 0; i < 8; i++) core.step(0.032, false);
          const resp = core.request({ kind: 'autoIvc' });
          assert.ok(
            resp && resp.kind === 'autoIvc' && resp.result.ok,
            `${caseId} (${respiration}): autoIvc should succeed, got ${JSON.stringify(resp)}`,
          );
          const r = resp.result;
          const expectedId =
            respiration === 'inspiration' ? 'ivc-diameter-inspiration' : 'ivc-diameter';
          assert.equal(r.measurementId, expectedId);

          const tech = evaluateTechnique(specById(expectedId), {
            modality: r.acquisition.modality,
            viewId: r.viewId,
            viewScore: r.viewScore,
            phase: r.phase,
            phaseMarks: r.acquisition.phaseMarks,
            gate: null,
            segmentStructures: r.segmentStructures,
            segmentEndsOutside: r.segmentEndsOutside,
            userAssisted: true,
          });
          const invalids = tech.findings.filter((f) => f.level === 'invalid');
          assert.equal(
            invalids.length,
            0,
            `${caseId} (${respiration}): invalid technique: ${invalids.map((f) => f.message).join('; ')}`,
          );
          return r;
        };

        const exp = runResp('expiration');
        const insp = runResp('inspiration');

        const trueExp = truth.rightHeart.ivcCm;
        const trueInsp = trueExp * (1 - truth.rightHeart.ivcCollapsePct / 100);
        const expErrPct = (Math.abs(exp.valueCm - trueExp) / trueExp) * 100;
        const inspErrPct = (Math.abs(insp.valueCm - trueInsp) / Math.max(0.3, trueInsp)) * 100;
        assert.ok(
          expErrPct <= 15,
          `${caseId} IVC exp: measured ${exp.valueCm.toFixed(2)} cm vs truth ${trueExp.toFixed(2)} cm (${expErrPct.toFixed(1)}%)`,
        );
        assert.ok(
          inspErrPct <= 25,
          `${caseId} IVC insp: measured ${insp.valueCm.toFixed(2)} cm vs truth ${trueInsp.toFixed(2)} cm (${inspErrPct.toFixed(1)}%)`,
        );

        const rap = rightAtrialPressure(exp.valueCm, insp.valueCm);
        assert.equal(
          rap.rapMmHg,
          expectedRap,
          `${caseId}: expected ASE RAP ${expectedRap} mmHg, got ${rap.rapMmHg} (${rap.basis})`,
        );

        // Verify derived rap-ivc and rvsp rows populate in report
        const mkLin = (id: string, value: number): Measurement => ({
          id,
          measurementId: id,
          kind: 'linear',
          label: id,
          value,
          units: 'cm',
          modality: '2d',
          sourceViewId: 'subcostal-ivc',
          viewScore: 95,
          frameId: 1,
          phase: 0.4,
          timeS: 0.5,
          geometry: [
            { x: 100, y: 100 },
            { x: 100, y: 150 },
          ],
          imageQualityScore: 90,
          userAssisted: true,
          referenceGuidelineIds: ['ase-right-heart-2025'],
          createdAt: '2026-01-01T00:00:00Z',
        });
        const derived = deriveCalculations([
          mkLin('ivc-diameter', exp.valueCm),
          mkLin('ivc-diameter-inspiration', insp.valueCm),
        ]);
        assert.ok(derived.some((d) => d.id === 'rap-ivc'));
        const a = mkLin('ivc-diameter', exp.valueCm);
        const b = mkLin('ivc-diameter-inspiration', insp.valueCm);
        const acquired = { ...exp.acquisition, anatomy: 'analytic' as const };
        const sniff = { ...insp.acquisition, probe: acquired.probe, anatomy: 'analytic' as const };
        assert.ok(
          measuredRightAtrialPressure([
            { ...a, acquisition: acquired },
            { ...b, acquisition: sniff },
          ]),
        );
        const wrongStudy = { ...acquired, sessionEpoch: (acquired.sessionEpoch ?? 0) + 1 };
        const tr = { ...mkLin('tr-vmax', 3.8), modality: 'cw' as const, units: 'm/s', acquisition: wrongStudy };
        const samePair = [{ ...a, acquisition: acquired }, { ...b, acquisition: sniff }];
        assert.equal(measuredRightAtrialPressure(samePair, wrongStudy), null);
        assert.ok(!deriveCalculations([...samePair, tr]).some((row) => row.id === 'rvsp'));
        for (const other of [
          { ...sniff, sessionEpoch: (sniff.sessionEpoch ?? 0) + 1 },
          { ...sniff, probe: { ...sniff.probe, u: sniff.probe.u + 1 } },
          { ...sniff, patient: { ...sniff.patient, respiration: 'expiration' as const } },
        ]) {
          const mixed = [
            { ...a, acquisition: acquired },
            { ...b, acquisition: other },
          ];
          assert.equal(measuredRightAtrialPressure(mixed), null);
          assert.ok(
            deriveCalculations(mixed).every((row) => row.id !== 'rap-ivc' && row.id !== 'rvsp'),
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('uses separately acquired respiratory cines for PAD regardless of the last cardiac frame', () => {
    const c = loadCaseById('inferior-rwma');
    const pair = (['expiration', 'inspiration'] as const).map((respiration) => {
      const patient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration };
      const init = {
        ...baseInput(), patient,
        modality: '2d' as const, quality: 'low' as const, rendererBackend: 'procedural' as const,
      };
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        core.setInput({ ...init, probe: canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax) });
        core.step(0.1, false);
        const initial = core.request({ kind: 'autoIvc', respiratoryCine: true });
        assert.ok(initial?.kind === 'autoIvc' && !initial.result.ok);
        for (let i = 0; i < 25; i++) core.step(0.05, false);
        return [0, 1, 2].map(() => {
          for (let i = 0; i < 4; i++) core.step(0.05, false);
          const displayed = core.step(0.1);
          const result = core.request({ kind: 'autoIvc', respiratoryCine: true });
          assert.ok(result?.kind === 'autoIvc' && result.result.ok);
          assert.equal(result.result.acquisition.patient.respiration, respiration);
          assert.ok(result.result.timeS <= displayed!.timeS);
          return result.result.valueCm;
        });
      } finally {
        core.dispose();
      }
    });
    for (const exp of pair[0]!) {
      for (const insp of pair[1]!) assert.equal(rightAtrialPressure(exp, insp).rapMmHg, 3);
    }
  });

  it('rejects autoIvc cleanly on PLAX and PW Doppler', () => {
    const c = loadCaseById('normal-excellent-window');
    const init = {
      ...baseInput(),
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 640, height: 480 },
    };
    const core = new SimulatorCore(c, init);
    try {
      const { heart, thorax } = core.models;
      const inp = { ...init, probe: canonicalControl(getViewTarget('plax'), heart, thorax) };
      core.setInput(inp);
      for (let i = 0; i < 6; i++) core.step(0.032, false);
      const plaxRes = core.request({ kind: 'autoIvc' });
      assert.ok(plaxRes && plaxRes.kind === 'autoIvc' && !plaxRes.result.ok);
      assert.equal(plaxRes.result.reason, 'not-ivc');

      core.setInput({ ...inp, modality: 'pw' });
      core.step(0.032, false);
      const pwRes = core.request({ kind: 'autoIvc' });
      assert.ok(pwRes && pwRes.kind === 'autoIvc' && !pwRes.result.ok);
      assert.equal(pwRes.result.reason, 'wrong-modality');
    } finally {
      core.dispose();
    }
  });

  it('extracts RV basal diameter cleanly alongside RV Auto-FE in normal vs dilated PH right ventricle', () => {
    for (const caseId of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const init = {
        ...baseInput(),
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        core.setInput({ ...init, probe: canonicalControl(getViewTarget('rv-focused'), heart, thorax) });
        for (let i = 0; i < 40; i++) core.step(0.032, false);
        const resp = core.request({ kind: 'autoChamberVolume', chamber: 'rv' });
        assert.ok(
          resp && resp.kind === 'autoChamberVolume' && resp.result.ok,
          `${caseId}: RV autoChamberVolume should succeed`,
        );
        const basal = resp.result.rvBasal;
        assert.ok(basal, `${caseId}: expected rvBasal caliper from RV Auto-FE`);

        const tech = evaluateTechnique(specById('rv-basal'), {
          modality: resp.result.ed.acquisition.modality,
          viewId: resp.result.ed.viewId,
          viewScore: resp.result.ed.viewScore,
          phase: resp.result.ed.phase,
          phaseMarks: resp.result.ed.acquisition.phaseMarks,
          gate: null,
          segmentStructures: basal.segmentStructures,
          segmentEndsOutside: basal.segmentEndsOutside,
          userAssisted: true,
        });
        const invalids = tech.findings.filter((f) => f.level === 'invalid');
        assert.equal(
          invalids.length,
          0,
          `${caseId} rv-basal invalid technique: ${invalids.map((f) => f.message).join('; ')}`,
        );

        const errPct = (Math.abs(basal.valueCm - truth.rv.basalDiameterCm) / truth.rv.basalDiameterCm) * 100;
        assert.ok(
          errPct <= 14,
          `${caseId} rv-basal: measured ${basal.valueCm.toFixed(2)} cm vs truth ${truth.rv.basalDiameterCm.toFixed(2)} cm (${errPct.toFixed(1)}%)`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('locates RVOT PW gate on PSAX-AV and measures Pulmonary Acceleration Time accurately (normal >105 ms vs PH <105 ms)', () => {
    for (const caseId of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const base = baseInput();
      const init = {
        ...base,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        const ctrl = canonicalControl(getViewTarget('psax-av'), heart, thorax);
        core.setInput({ ...init, probe: ctrl });
        for (let i = 0; i < 20; i++) core.step(0.032, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
        assert.ok(
          dop && dop.kind === 'autoDopplerTarget' && dop.result.ok,
          `${caseId}: rvot-pw target should succeed, got ${JSON.stringify(dop)}`,
        );
        assert.equal(dop.result.modality, 'pw');

        core.setInput({
          ...base,
          probe: dop.result.probe ?? ctrl,
          modality: 'pw',
          cursorThetaRad: dop.result.thetaRad,
          gateDepthCm: dop.result.rCm,
          spectral: {
            ...base.spectral,
            gateLengthCm: dop.result.gateLengthCm ?? base.spectral.gateLengthCm,
            baselineShiftMps: dop.result.recommendedBaselineShiftMps ?? -0.25,
          },
          quality: 'low',
          rendererBackend: 'procedural',
          display: { width: 640, height: 480 },
        });
        for (let i = 0; i < 21; i++) core.step(0.1, false, { render2d: false });
        const lastOut = core.step(0.05, true);
        assert.ok(lastOut, `${caseId}: expected PW output`);

        const atRes = core.request({ kind: 'autoMeasureStrip', target: 'rvot-at' });
        assert.ok(
          atRes &&
            atRes.kind === 'autoMeasureStrip' &&
            atRes.result.ok &&
            atRes.result.target === 'rvot-at',
          `${caseId}: rvot-at should succeed, got ${JSON.stringify(atRes)}`,
        );
        const measuredAt = atRes.result.atMs;
        const truthAt = truth.rightHeart.rvotAccelerationTimeMs;
        const errPct = (Math.abs(measuredAt - truthAt) / truthAt) * 100;
        assert.ok(
          errPct <= 15,
          `${caseId} RVOT AT: measured ${measuredAt.toFixed(0)} ms vs truth ${truthAt.toFixed(0)} ms (${errPct.toFixed(1)}%)`,
        );
        if (caseId === 'pulmonary-hypertension-rv') {
          assert.ok(measuredAt < 105, `PH TAc must be < 105 ms, got ${measuredAt.toFixed(0)} ms`);
        } else {
          assert.ok(measuredAt > 110, `Normal TAc must be > 110 ms, got ${measuredAt.toFixed(0)} ms`);
        }

        const tech = evaluateTechnique(specById('rvot-acceleration-time'), {
          modality: 'pw',
          viewId: lastOut.view?.bestViewId ?? null,
          viewScore: lastOut.view?.score ?? null,
          phase: lastOut.phase,
          phaseMarks: lastOut.acquisition?.phaseMarks ?? null,
          gate: lastOut.gate,
          userAssisted: true,
        });
        const invalids = tech.findings.filter((f) => f.level === 'invalid');
        assert.equal(
          invalids.length,
          0,
          `${caseId} rvot-at invalid technique: ${invalids.map((f) => f.message).join('; ')}`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('reads the severe AS pulmonary acceleration time at the dome\'s centre, with no PH sign', () => {
    // the one-click flow; the first maximum on the plateau read 97 ms here (84-91 ms at the high tier), truth 111. The
    // detector's plateau behaviour is covered on painted strips in autoTrace.test.ts.
    const caseId = 'aortic-stenosis-severe';
    const c = loadCaseById(caseId);
    const truthAt = computeGroundTruth(c).rightHeart.rvotAccelerationTimeMs;
    const base = baseInput({
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 640, height: 480 },
    });
    const core = new SimulatorCore(c, base);
    try {
      const { heart, thorax } = core.models;
      const ctrl = canonicalControl(getViewTarget('psax-av'), heart, thorax);
      core.setInput({ ...base, probe: ctrl });
      for (let i = 0; i < 20; i++) core.step(0.032, false);
      const dop = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
      assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok, `${caseId}: ${JSON.stringify(dop)}`);
      let input = {
        ...base,
        probe: dop.result.probe ?? ctrl,
        modality: 'pw' as const,
        spectral: { ...spectralDefaultsFor('pw'), gateLengthCm: dop.result.gateLengthCm ?? base.spectral.gateLengthCm, sweepSpeedMmPerS: 50 },
        cursorThetaRad: dop.result.thetaRad,
        gateDepthCm: dop.result.rCm,
      };
      core.setInput(input);
      for (let i = 0; i < 20; i++) core.step(0.1, false, { render2d: false });
      const scale = core.request({ kind: 'autoStripScale', target: 'rvot-at' });
      if (scale?.kind === 'autoStripScale' && scale.setup) {
        input = {
          ...input,
          spectral: {
            ...input.spectral,
            scaleMps: scale.setup.scaleMps,
            baselineShiftMps: scale.setup.baselineShiftMps ?? input.spectral.baselineShiftMps,
          },
        };
        core.setInput(input);
      }
      for (let i = 0; i < 38; i++) core.step(0.1, false, { render2d: false });
      core.step(0.05, true);
      core.setInput({ ...input, frozen: true });
      core.step(0.03);
      const at = core.request({ kind: 'autoMeasureStrip', target: 'rvot-at' });
      assert.ok(
        at?.kind === 'autoMeasureStrip' && at.result.ok && at.result.target === 'rvot-at',
        `${caseId}: ${JSON.stringify(at)}`,
      );
      const label = `${at.result.atMs.toFixed(0)} ms vs ${truthAt.toFixed(0)} ms`;
      assert.ok(Math.abs(at.result.atMs / truthAt - 1) <= 0.15, label);
      assert.ok(at.result.atMs >= 105, label);
    } finally {
      core.dispose();
    }
  });

  it('locates lateral tricuspid annulus TDI gate and measures RV S′ accurately in normal vs PH', () => {
    for (const caseId of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const base = baseInput();
      const init = {
        ...base,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        const ctrl = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
        core.setInput({ ...init, probe: ctrl });
        for (let i = 0; i < 20; i++) core.step(0.032, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'rv-s-prime' });
        assert.ok(
          dop && dop.kind === 'autoDopplerTarget' && dop.result.ok,
          `${caseId}: rv-s-prime target should succeed, got ${JSON.stringify(dop)}`,
        );
        assert.equal(dop.result.modality, 'tdi');

        core.setInput({
          ...base,
          probe: ctrl,
          modality: 'tdi',
          cursorThetaRad: dop.result.thetaRad,
          gateDepthCm: dop.result.rCm,
          spectral: { ...base.spectral, scaleMps: 0.25, wallFilterMps: 0.02, baselineShiftMps: 0 },
          quality: 'low',
          rendererBackend: 'procedural',
          display: { width: 640, height: 480 },
        });
        for (let i = 0; i < 21; i++) core.step(0.1, false, { render2d: false });
        const lastOut = core.step(0.05, true);
        assert.ok(lastOut, `${caseId}: expected PW output`);

        const spRes = core.request({ kind: 'autoMeasureStrip', target: 'rv-s-prime' });
        assert.ok(
          spRes &&
            spRes.kind === 'autoMeasureStrip' &&
            spRes.result.ok &&
            spRes.result.target === 'rv-s-prime',
          `${caseId}: rv-s-prime strip should succeed, got ${JSON.stringify(spRes)}`,
        );
        const measuredCmps = Math.abs(spRes.result.sPrime.velocityMps) * 100;
        const truthCmps = truth.rightHeart.sPrimeCmps;
        const errPct = (Math.abs(measuredCmps - truthCmps) / truthCmps) * 100;
        assert.ok(
          errPct <= 12,
          `${caseId} RV S′: measured ${measuredCmps.toFixed(1)} cm/s vs truth ${truthCmps.toFixed(1)} cm/s (${errPct.toFixed(1)}%)`,
        );

        const tech = evaluateTechnique(specById('rv-s-prime'), {
          modality: 'tdi',
          viewId: lastOut.view?.bestViewId ?? null,
          viewScore: lastOut.view?.score ?? null,
          phase: lastOut.phase,
          phaseMarks: lastOut.acquisition?.phaseMarks ?? null,
          gate: lastOut.gate,
          userAssisted: true,
        });
        // Modality, view, and lateral tricuspid annulus placement must all be strictly ok
        for (const code of ['modality', 'view', 'placement'] as const) {
          const f = tech.findings.find((x) => x.code === code);
          assert.equal(
            f?.level,
            'ok',
            `${caseId} rv-s-prime expected ${code}=ok, got ${JSON.stringify(f)}`,
          );
        }
        // the angle is to the free wall's own motion in ejection (longitudinal plus its inward component), not to the
        // LV long axis (~35° at this preset): the S′ the strip reads is within a few % of the truth
        const gate = lastOut.gate;
        assert.ok(gate?.phaseAngleDeg?.systole != null, `${caseId}: no systolic wall angle`);
        assert.equal(gate.flowAngleDeg, gate.phaseAngleDeg.systole);
        assert.ok(gate.phaseAngleDeg.systole < 27, `${caseId}: RV S′ wall angle ${gate.phaseAngleDeg.systole.toFixed(1)}°`);
        const alignment = tech.findings.find((x) => x.code === 'alignment');
        assert.notEqual(alignment?.level, 'invalid', `${caseId} rv-s-prime: ${alignment?.message}`);
      } finally {
        core.dispose();
      }
    }
  });

  it('anchors M-mode TAPSE strictly to the lateral tricuspid annulus and distinguishes normal vs PH accurately', () => {
    for (const caseId of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const base = baseInput();
      const init = {
        ...base,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        const ctrl = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
        core.setInput({ ...init, probe: ctrl });
        for (let i = 0; i < 20; i++) core.step(0.032, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(
          dop && dop.kind === 'autoDopplerTarget' && dop.result.ok,
          `${caseId}: tapse target should succeed`,
        );
        assert.equal(dop.result.modality, 'm-mode');

        core.setInput({
          ...base,
          probe: ctrl,
          modality: 'm-mode',
          cursorThetaRad: dop.result.thetaRad,
          gateDepthCm: dop.result.rCm,
          quality: 'low',
          rendererBackend: 'procedural',
          display: { width: 640, height: 480 },
        });
        for (let i = 0; i < 42; i++) core.step(0.05, false);
        const lastOut = core.step(0.05, true);
        assert.ok(lastOut);

        const mRes = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
        assert.ok(
          mRes && mRes.kind === 'autoMeasureStrip' && mRes.result.ok && mRes.result.target === 'tapse',
          `${caseId}: autoMeasureStrip tapse should succeed, got ${JSON.stringify(mRes)}`,
        );
        const measured = mRes.result.tapseCm;
        const truthVal = truth.rightHeart.tapseCm;
        const errPct = (Math.abs(measured - truthVal) / truthVal) * 100;
        assert.ok(
          errPct <= 16,
          `${caseId} TAPSE: measured ${measured.toFixed(2)} cm vs truth ${truthVal.toFixed(2)} cm (${errPct.toFixed(1)}%)`,
        );
        if (caseId === 'pulmonary-hypertension-rv') {
          assert.ok(measured < 1.6, `PH TAPSE must be reduced (<1.6 cm), got ${measured.toFixed(2)} cm`);
        } else {
          assert.ok(measured >= 1.8, `Normal TAPSE must be >=1.8 cm, got ${measured.toFixed(2)} cm`);
        }

        const tech = evaluateTechnique(specById('tapse'), {
          modality: 'm-mode',
          viewId: lastOut.view?.bestViewId ?? null,
          viewScore: lastOut.view?.score ?? null,
          phase: lastOut.phase,
          phaseMarks: lastOut.acquisition?.phaseMarks ?? null,
          gate: lastOut.gate,
          userAssisted: true,
        });
        assert.equal(
          tech.findings.filter((f) => f.level === 'invalid').length,
          0,
          `${caseId} tapse invalid technique: ${JSON.stringify(tech.findings)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('measures septal TDI e′ reliably in atrial fibrillation (short irregular RR) without incomplete-beat failure', () => {
    const c = makeAfTestCase();
    const truth = computeGroundTruth(c);
    const base = baseInput();
    const init = {
      ...base,
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 640, height: 480 },
    };
    const core = new SimulatorCore(c, init);
    try {
      const { heart, thorax } = core.models;
      const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
      core.setInput({ ...init, probe: ctrl });
      for (let i = 0; i < 20; i++) core.step(0.032, false);
      const dop = core.request({ kind: 'autoDopplerTarget', target: 'tdi-septal' });
      assert.ok(dop && dop.kind === 'autoDopplerTarget' && dop.result.ok);

      core.setInput({
        ...base,
        probe: ctrl,
        modality: 'tdi',
        cursorThetaRad: dop.result.thetaRad,
        gateDepthCm: dop.result.rCm,
        spectral: { ...base.spectral, scaleMps: 0.25, wallFilterMps: 0.02, baselineShiftMps: 0 },
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 640, height: 480 },
      });
      for (let i = 0; i < 23; i++) core.step(0.1, false, { render2d: false });

      const epRes = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
      assert.ok(
        epRes && epRes.kind === 'autoMeasureStrip' && epRes.result.ok && epRes.result.target === 'tdi-e-prime',
        `AF fixture tdi-e-prime should succeed, got ${JSON.stringify(epRes)}`,
      );
      const measuredCmps = Math.abs(epRes.result.ePrime.velocityMps) * 100;
      const errPct = (Math.abs(measuredCmps - truth.mitral.ePrimeSeptalCmps) / truth.mitral.ePrimeSeptalCmps) * 100;
      assert.ok(
        errPct <= 15,
        `AF fixture e′ septal: measured ${measuredCmps.toFixed(1)} vs truth ${truth.mitral.ePrimeSeptalCmps.toFixed(1)} cm/s (${errPct.toFixed(1)}%)`,
      );
    } finally {
      core.dispose();
    }
  });

  it('keeps TAPSE targeting strictly on the lateral tricuspid annulus with 0 septal jumps across all 10 cases on A4C', () => {
    const spec = {
      lines: 112,
      samples: 180,
      sectorRad: (80 * Math.PI) / 180,
      depthCm: 16,
      focusCm: 9,
      elevationSamples: 1,
    };
    const dr = spec.depthCm / spec.samples;
    const dth = spec.sectorRad / spec.lines;
    let septalHits = 0;

    for (const ci of CASE_INPUTS) {
      const c = loadCaseById(ci.id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const xs: number[] = [];

      for (let step = 0; step < 20; step++) {
        const phase = step / 20;
        const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
        const structure = classifyStructurePolar({ heart, thorax, heartPose: pose }, beam, spec);
        const res = findDopplerTargetFromPolar(structure, spec, 'tapse');
        if (!res.ok) {
          assert.equal(res.reason, 'structure-not-visible', `${ci.id} phase ${phase}: unexpected reason ${res.reason}`);
          continue;
        }
        let rvX = 0,
          rvN = 0,
          septX = 0,
          septN = 0;
        for (let li = 0; li < spec.lines; li++) {
          const th = -0.5 * spec.sectorRad + (li + 0.5) * dth;
          const sinTh = Math.sin(th);
          for (let si = 0; si < spec.samples; si++) {
            const st = structure[li * spec.samples + si]!;
            if (st === Structure.RvCavity) {
              rvX += (si + 0.5) * dr * sinTh;
              rvN++;
            } else if (st === Structure.LvWallSeptal) {
              septX += (si + 0.5) * dr * sinTh;
              septN++;
            }
          }
        }
        assert.ok(rvN > 0 && septN > 0, `${ci.id}: expected visible RV cavity and septum on A4C`);
        const rvCx = rvX / rvN;
        const latSign = Math.sign(rvCx - septX / septN);
        const x = res.rCm * Math.sin(res.thetaRad);
        if ((x - rvCx) * latSign <= 0.2) septalHits++;
        xs.push(x);
      }

      assert.ok(xs.length >= 10, `${ci.id}: expected >= 10 valid TAPSE frames on A4C, got ${xs.length}`);
      const span = Math.max(...xs) - Math.min(...xs);
      assert.ok(
        span < 1.8,
        `${ci.id}: TAPSE x-span ${span.toFixed(2)} cm suggests a septal jump (range ${Math.min(...xs).toFixed(2)}..${Math.max(...xs).toFixed(2)})`,
      );
    }
    assert.equal(septalHits, 0, 'TAPSE must never jump to the septal side on A4C');

    // Removing the lateral annulus + lateral basal RV wall must return structure-not-visible instead of jumping to septum
    const norm = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(norm, REST_PATIENT);
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)));
    const clipped = classifyStructurePolar(
      { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)) },
      beam,
      spec,
    );
    let rvX = 0,
      rvN = 0,
      septX = 0,
      septN = 0;
    for (let li = 0; li < spec.lines; li++) {
      const th = -0.5 * spec.sectorRad + (li + 0.5) * dth;
      for (let si = 0; si < spec.samples; si++) {
        const st = clipped[li * spec.samples + si]!;
        const x = (si + 0.5) * dr * Math.sin(th);
        if (st === Structure.RvCavity) {
          rvX += x;
          rvN++;
        } else if (st === Structure.LvWallSeptal) {
          septX += x;
          septN++;
        }
      }
    }
    const rvCx = rvX / rvN;
    const latSign = Math.sign(rvCx - septX / septN);
    for (let li = 0; li < spec.lines; li++) {
      const th = -0.5 * spec.sectorRad + (li + 0.5) * dth;
      for (let si = 0; si < spec.samples; si++) {
        const idx = li * spec.samples + si;
        const st = clipped[idx]!;
        const x = (si + 0.5) * dr * Math.sin(th);
        if (
          (x - rvCx) * latSign > 0.2 &&
          (st === Structure.RvWall || st === Structure.TricuspidAnnulus)
        ) {
          clipped[idx] = Structure.None;
        }
      }
    }
    const noLateral = findDopplerTargetFromPolar(clipped, spec, 'tapse');
    assert.ok(
      !noLateral.ok && noLateral.reason === 'structure-not-visible',
      `Expected structure-not-visible when lateral RV wall/annulus are clipped, got ${JSON.stringify(noLateral)}`,
    );
  });

  it('filters radial outliers (> 2.2 cm from median) in tapseCine and bridges brief gaps up to 0.22 s', () => {
    const spec = {
      lines: 112,
      samples: 180,
      sectorRad: (80 * Math.PI) / 180,
      depthCm: 16,
      focusCm: 9,
      elevationSamples: 1,
    };
    const dr = spec.depthCm / spec.samples;
    const norm = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(norm, REST_PATIENT);
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('rv-focused'), heart, thorax)),
    );
    const baseStructure = classifyStructurePolar(
      {
        heart,
        thorax,
        heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
      },
      beam,
      spec,
    );
    const baseHinge = findDopplerTargetFromPolar(baseStructure, spec, 'tapse');
    assert.ok(baseHinge.ok, 'Expected baseline lateral TAPSE hinge on rv-focused');

    // Create an outlier slice shifted radially inward by 3.5 cm (> 2.2 cm median filter threshold)
    const shiftSamples = Math.round(3.5 / dr);
    const outlierStructure = new Uint8Array(baseStructure.length);
    for (let li = 0; li < spec.lines; li++) {
      for (let si = shiftSamples; si < spec.samples; si++) {
        outlierStructure[li * spec.samples + (si - shiftSamples)] =
          baseStructure[li * spec.samples + si]!;
      }
    }
    const outlierHinge = findDopplerTargetFromPolar(outlierStructure, spec, 'tapse');
    assert.ok(
      outlierHinge.ok && Math.abs(outlierHinge.rCm - baseHinge.rCm) > 2.2,
      `Expected shifted slice to produce a valid radial outlier (>2.2 cm), got ${JSON.stringify(outlierHinge)}`,
    );

    const acqId = 42;
    const makeFrame = (timeS: number, structure: Uint8Array) =>
      ({
        timeS,
        structure,
        spec,
        acquisition: {
          stripAcquisitionId: acqId,
          modality: 'm-mode',
          cursorThetaRad: baseHinge.thetaRad,
        },
      }) as unknown as CineFrame;

    // Realistic 1.5 s cine (30 frames at 20 Hz) with 3 consecutive radial outliers at 0.15, 0.20, 0.25 (<10%):
    // dropping them leaves a 0.20 s gap (0.10 -> 0.30, <= 0.22 s: bridged);
    // final frame at 1.75 leaves a 0.30 s gap (1.45 -> 1.75, > 0.22 s: not bridged).
    const outlierTimes = new Set([0.15, 0.2, 0.25]);
    const frames: CineFrame[] = [];
    for (let k = 0; k < 30; k++) {
      const t = Number((k * 0.05).toFixed(2));
      frames.push(makeFrame(t, outlierTimes.has(t) ? outlierStructure : baseStructure));
    }
    frames.push(makeFrame(1.75, baseStructure));
    const mockCine = {
      length: frames.length,
      newest: frames[frames.length - 1],
      select: (offset: number) => frames[frames.length - 1 + offset],
    } as unknown as CineBuffer;

    const guide = tapseCine(mockCine, acqId);
    assert.ok(guide, 'tapseCine should build a valid guide after dropping radial outliers');

    const bridged = guide(0.2);
    assert.ok(
      bridged !== undefined && Math.abs(bridged - baseHinge.rCm) < 0.15,
      `Expected outlier at t=0.20 to be rejected and 0.20 s gap bridged near ${baseHinge.rCm.toFixed(2)} cm, got ${bridged}`,
    );
    assert.equal(
      guide(1.6),
      undefined,
      'Gaps exceeding 0.22 s (1.45..1.75 = 0.30 s) must still return undefined',
    );
  });

  it('preserves 100% of end-systolic frames on an asymmetric hyperdynamic 3.2 cm TAPSE curve while filtering a +4 cm outlier', () => {
    const spec = {
      lines: 112,
      samples: 220,
      sectorRad: (80 * Math.PI) / 180,
      depthCm: 20,
      focusCm: 10,
      elevationSamples: 1,
    };
    const dr = spec.depthCm / spec.samples;
    const norm = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(norm, REST_PATIENT);
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('rv-focused'), heart, thorax)),
    );
    const baseStructure = classifyStructurePolar(
      {
        heart,
        thorax,
        heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
      },
      beam,
      spec,
    );
    const baseHinge = findDopplerTargetFromPolar(baseStructure, spec, 'tapse');
    assert.ok(baseHinge.ok, 'Expected baseline lateral TAPSE hinge');

    const shiftRadial = (deltaCm: number) => {
      const shift = Math.round(deltaCm / dr);
      const out = new Uint8Array(baseStructure.length);
      for (let li = 0; li < spec.lines; li++) {
        for (let si = 0; si < spec.samples; si++) {
          const dst = si + shift;
          if (dst >= 0 && dst < spec.samples) {
            out[li * spec.samples + dst] = baseStructure[li * spec.samples + si]!;
          }
        }
      }
      return out;
    };

    const edStruct = baseStructure;
    const midStruct = shiftRadial(-1.6);
    const esStruct = shiftRadial(-3.2);
    const outlierStruct = shiftRadial(4.0);

    const esHinge = findDopplerTargetFromPolar(esStruct, spec, 'tapse');
    const outlierHinge = findDopplerTargetFromPolar(outlierStruct, spec, 'tapse');
    assert.ok(
      esHinge.ok && Math.abs(baseHinge.rCm - esHinge.rCm - 3.2) < 0.25,
      `Expected ES hinge shifted by -3.2 cm, got ${JSON.stringify(esHinge)}`,
    );
    assert.ok(
      outlierHinge.ok && outlierHinge.rCm - baseHinge.rCm > 3.5,
      `Expected outlier hinge shifted by +4.0 cm, got ${JSON.stringify(outlierHinge)}`,
    );

    const acqId = 77;
    const makeFrame = (timeS: number, structure: Uint8Array) =>
      ({
        timeS,
        structure,
        spec,
        acquisition: {
          stripAcquisitionId: acqId,
          modality: 'm-mode',
          cursorThetaRad: baseHinge.thetaRad,
        },
      }) as unknown as CineFrame;

    // 20 frames (1 beat at 60 bpm, 20 Hz): 65% diastolic (13 ED frames), 20% transition (4 mid),
    // 15% end-systolic (3 ES frames at -3.2 cm), plus 1 corrupted +4.0 cm outlier frame at t=0.60 s.
    const frames: CineFrame[] = [];
    const esTimes: number[] = [];
    for (let k = 0; k < 20; k++) {
      const t = Number((k * 0.05).toFixed(2));
      let st = edStruct;
      if (k === 2 || k === 3 || k === 7 || k === 8) st = midStruct;
      else if (k === 4 || k === 5 || k === 6) {
        st = esStruct;
        esTimes.push(t);
      } else if (k === 12) {
        st = outlierStruct;
      }
      frames.push(makeFrame(t, st));
    }
    const mockCine = {
      length: frames.length,
      newest: frames[frames.length - 1],
      select: (offset: number) => frames[frames.length - 1 + offset],
    } as unknown as CineBuffer;

    const guide = tapseCine(mockCine, acqId);
    assert.ok(guide, 'Expected tapseCine to emit guide for 3.2 cm asymmetric hyperdynamic curve');

    for (const tEs of esTimes) {
      const d = guide(tEs);
      assert.ok(
        d !== undefined && Math.abs(d - esHinge.rCm) < 0.15,
        `ES frame at t=${tEs} must be preserved at ${esHinge.rCm.toFixed(2)} cm (3.2 cm TAPSE), got ${d}`,
      );
    }
    const atOutlier = guide(0.6);
    assert.ok(
      atOutlier !== undefined && Math.abs(atOutlier - baseHinge.rCm) < 0.15,
      `+4 cm outlier at t=0.60 must be filtered out and bridged near ${baseHinge.rCm.toFixed(2)} cm, got ${atOutlier}`,
    );
  });

  it('keeps lateral TAPSE targeting accurate when LvWallSeptal is absent and when the RV-RA axis is inclined ~38°', () => {
    const spec = {
      lines: 112,
      samples: 180,
      sectorRad: (80 * Math.PI) / 180,
      depthCm: 16,
      focusCm: 9,
      elevationSamples: 1,
    };
    const dr = spec.depthCm / spec.samples;
    const dth = spec.sectorRad / spec.lines;

    // 1. Missing LvWallSeptal: uses LvCavity / LaCavity / InteratrialSeptum as septal reference
    const norm = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(norm, REST_PATIENT);
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)),
    );
    const baseStructure = classifyStructurePolar(
      {
        heart,
        thorax,
        heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
      },
      beam,
      spec,
    );
    const baseTapse = findDopplerTargetFromPolar(baseStructure, spec, 'tapse');
    assert.ok(baseTapse.ok);

    // Erase LvWallSeptal completely while keeping LvCavity / LaCavity / InteratrialSeptum
    const noSeptWall = baseStructure.slice();
    for (let i = 0; i < noSeptWall.length; i++) {
      if (noSeptWall[i] === Structure.LvWallSeptal) noSeptWall[i] = Structure.None;
    }
    const resNoSept = findDopplerTargetFromPolar(noSeptWall, spec, 'tapse');
    assert.ok(resNoSept.ok, 'Expected TAPSE to succeed when LvWallSeptal is absent but LV/LA/IAS remain');
    const baseX = baseTapse.rCm * Math.sin(baseTapse.thetaRad);
    const noSeptX = resNoSept.rCm * Math.sin(resNoSept.thetaRad);
    assert.ok(
      Math.abs(noSeptX - baseX) < 0.4,
      `Expected lateral hinge without LvWallSeptal (${noSeptX.toFixed(2)}) to match baseline (${baseX.toFixed(2)})`,
    );

    // Also erase lateral RV wall/annulus (leaving only septal side + LV/LA/IAS): must NOT flip to septum
    const noSeptNoLat = noSeptWall.slice();
    for (let li = 0; li < spec.lines; li++) {
      const th = -0.5 * spec.sectorRad + (li + 0.5) * dth;
      for (let si = 0; si < spec.samples; si++) {
        const idx = li * spec.samples + si;
        const x = (si + 0.5) * dr * Math.sin(th);
        if (
          x < baseX + 2.0 &&
          (noSeptNoLat[idx] === Structure.RvWall || noSeptNoLat[idx] === Structure.TricuspidAnnulus)
        ) {
          noSeptNoLat[idx] = Structure.None;
        }
      }
    }
    const rejected = findDopplerTargetFromPolar(noSeptNoLat, spec, 'tapse');
    assert.ok(
      !rejected.ok && rejected.reason === 'structure-not-visible',
      `Without LvWallSeptal and lateral RV wall, LV/LA/IAS fallback must reject instead of jumping to septum: ${JSON.stringify(rejected)}`,
    );

    // 2. Synthetic RV inclined ~38° rightward (rvC -> raC tilted by +38°, ry/rDist = cos(38°) ≈ 0.788 >= 0.65)
    // Lateral tricuspid annulus has c.x > rvC.x (so x-only projection would wrongly reject it!),
    // while perpendicular projection onto the RV->RA normal places it clearly on the lateral side (+1.5 cm).
    const tiltRad = (38 * Math.PI) / 180;
    const ux = Math.sin(tiltRad);
    const uy = Math.cos(tiltRad);
    const lx = -uy; // lateral (left) normal to rvC -> raC
    const ly = ux;
    const rvC = { x: -2.0, y: 6.0 };
    const raC = { x: rvC.x + 4.8 * ux, y: rvC.y + 4.8 * uy };
    const mid = { x: 0.5 * (rvC.x + raC.x), y: 0.5 * (rvC.y + raC.y) };
    const latAnn = { x: mid.x + 1.5 * lx, y: mid.y + 1.5 * ly };
    const septAnn = { x: mid.x - 1.5 * lx, y: mid.y - 1.5 * ly };
    assert.ok(
      latAnn.x > rvC.x,
      `Test geometry check: inclined lateral annulus x (${latAnn.x.toFixed(2)}) must exceed rvC.x (${rvC.x.toFixed(2)})`,
    );

    const inclined = new Uint8Array(spec.lines * spec.samples);
    for (let li = 0; li < spec.lines; li++) {
      const th = -0.5 * spec.sectorRad + (li + 0.5) * dth;
      const sinTh = Math.sin(th);
      const cosTh = Math.cos(th);
      for (let si = 0; si < spec.samples; si++) {
        const r = (si + 0.5) * dr;
        const x = r * sinTh;
        const y = r * cosTh;
        const idx = li * spec.samples + si;
        // Coordinates in (rvC -> raC, lateral normal) frame
        const along = (x - rvC.x) * ux + (y - rvC.y) * uy;
        const lat = (x - rvC.x) * lx + (y - rvC.y) * ly;

        if (along >= -1.6 && along <= 2.2 && Math.abs(lat) <= 1.2) {
          inclined[idx] = Structure.RvCavity;
        } else if (along >= 2.6 && along <= 6.2 && Math.abs(lat) <= 1.2) {
          inclined[idx] = Structure.RaCavity;
        } else if (along >= -1.6 && along <= 2.6 && lat > 1.2 && lat <= 1.9) {
          inclined[idx] = Structure.RvWall;
        } else if (along >= -1.6 && along <= 3.0 && lat < -1.2 && lat >= -2.0) {
          inclined[idx] = Structure.LvWallSeptal;
        }
        if (Math.hypot(x - latAnn.x, y - latAnn.y) <= 0.3) {
          inclined[idx] = Structure.TricuspidAnnulus;
        } else if (Math.hypot(x - septAnn.x, y - septAnn.y) <= 0.3) {
          inclined[idx] = Structure.TricuspidAnnulus;
        }
      }
    }

    const resInclined = findDopplerTargetFromPolar(inclined, spec, 'tapse');
    assert.ok(
      resInclined.ok,
      `Inclined 38° RV must not reject its own lateral TricuspidAnnulus: ${JSON.stringify(resInclined)}`,
    );
    const tx = resInclined.rCm * Math.sin(resInclined.thetaRad);
    const ty = resInclined.rCm * Math.cos(resInclined.thetaRad);
    assert.ok(
      Math.hypot(tx - latAnn.x, ty - latAnn.y) < 0.55,
      `Expected inclined TAPSE on lateral annulus (${latAnn.x.toFixed(2)}, ${latAnn.y.toFixed(2)}), got (${tx.toFixed(2)}, ${ty.toFixed(2)})`,
    );
  });

  it('recovers expiratory IVC diameter across free-breathing cines, tags inspiratory single-frame captures, and unlocks free-breathing RAP/RVSP', () => {
    for (const { caseId, expectedRap } of [
      { caseId: 'normal-excellent-window', expectedRap: 3 },
      { caseId: 'pericardial-effusion-tamponade', expectedRap: 15 },
    ] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const patient = {
        ...REST_PATIENT,
        position: 'subcostal-supine' as const,
        respiration: 'free-breathing' as const,
      };
      const initInp = {
        ...baseInput(),
        patient,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
      };
      const core = new SimulatorCore(c, initInp);
      try {
        const { heart, thorax } = core.models;
        const ctrl = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
        const plaxCtrl = canonicalControl(getViewTarget('plax'), heart, thorax);
        const baseInp = { ...initInp, probe: plaxCtrl };
        core.setInput(baseInp);
        // Advance into peak inspiration (~1.25s) on PLAX, then land on subcostal-ivc during inspiration only
        for (let i = 0; i < 12; i++) core.step(0.1, false);
        core.step(0.05, false);
        core.setInput({ ...baseInp, probe: ctrl });
        for (let i = 0; i < 12; i++) core.step(0.05, false); // t ≈ 1.3..1.85s (same-run subcostal-ivc inspiratory only)
        const inspOnly = core.request({ kind: 'autoIvc', respiratoryCine: true });
        assert.ok(
          inspOnly?.kind === 'autoIvc' && !inspOnly.result.ok && inspOnly.result.reason === 'no-frame',
          `${caseId}: inspiratory-only free-breathing cine must reject instead of saving collapse as ivc-diameter, got ${JSON.stringify(inspOnly)}`,
        );

        // Single-frame capture at peak inspiration classifies as ivc-diameter-inspiration
        const singleInsp = core.request({ kind: 'autoIvc', respiratoryCine: false });
        assert.ok(
          singleInsp?.kind === 'autoIvc' && singleInsp.result.ok,
          `${caseId}: single-frame inspiratory autoIvc should succeed`,
        );
        assert.equal(singleInsp.result.measurementId, 'ivc-diameter-inspiration');

        // Continue across expiration into next peak inspiration (t ≈ 5.6s) so cine holds a full breath
        for (let i = 0; i < 50; i++) core.step(0.074, false);
        const fullBreath = core.request({ kind: 'autoIvc', respiratoryCine: true });
        assert.ok(
          fullBreath?.kind === 'autoIvc' && fullBreath.result.ok,
          `${caseId}: full-breath free-breathing autoIvc should succeed, got ${JSON.stringify(fullBreath)}`,
        );
        assert.equal(fullBreath.result.measurementId, 'ivc-diameter');
        const expErrPct = (Math.abs(fullBreath.result.valueCm - truth.rightHeart.ivcCm) / truth.rightHeart.ivcCm) * 100;
        assert.ok(
          expErrPct <= 15,
          `${caseId}: free-breathing expiratory IVC ${fullBreath.result.valueCm.toFixed(2)} vs truth ${truth.rightHeart.ivcCm.toFixed(2)} cm (${expErrPct.toFixed(1)}%)`,
        );

        // Coherent free-breathing exp + insp pair unlocks RAP and RVSP in report
        const mk = (id: string, value: number, acq: Measurement['acquisition']): Measurement => ({
          id,
          measurementId: id,
          kind: 'linear',
          label: id,
          value,
          units: 'cm',
          modality: '2d',
          sourceViewId: 'subcostal-ivc',
          viewScore: 95,
          frameId: 1,
          phase: 0.4,
          timeS: 2,
          geometry: [
            { x: 100, y: 100 },
            { x: 100, y: 140 },
          ],
          imageQualityScore: 90,
          userAssisted: true,
          referenceGuidelineIds: ['ase-right-heart-2025'],
          createdAt: '2026-01-01T00:00:00Z',
          acquisition: acq,
        });
        const expM = mk('ivc-diameter', fullBreath.result.valueCm, fullBreath.result.acquisition);
        const inspM = mk('ivc-diameter-inspiration', singleInsp.result.valueCm, singleInsp.result.acquisition);
        const trM: Measurement = {
          ...expM,
          id: 'tr',
          measurementId: 'tr-vmax',
          kind: 'velocity',
          modality: 'cw',
          units: 'm/s',
          value: 2.8,
        };
        const rap = measuredRightAtrialPressure([expM, inspM]);
        assert.ok(rap && rap.rapMmHg === expectedRap, `${caseId}: expected free-breathing RAP ${expectedRap}, got ${JSON.stringify(rap)}`);
        const derived = deriveCalculations([expM, inspM, trM]);
        assert.ok(derived.some((r) => r.id === 'rap-ivc'), `${caseId}: expected rap-ivc row in free-breathing`);
        assert.ok(derived.some((r) => r.id === 'rvsp'), `${caseId}: expected rvsp row in free-breathing`);

        // Fixed plethoric IVC with tiny caliper noise (e.g. tamponade 2.52 vs 2.56 cm) must STILL unlock RAP=15 & RVSP
        const fixedPlethora = [
          { ...expM, value: 2.52 },
          { ...inspM, value: 2.56 },
        ];
        const fixedRap = measuredRightAtrialPressure(fixedPlethora);
        assert.ok(
          fixedRap && fixedRap.rapMmHg === 15,
          `${caseId}: fixed plethoric IVC (2.52 vs 2.56 cm) must yield RAP=15, got ${JSON.stringify(fixedRap)}`,
        );
        assert.ok(
          deriveCalculations([...fixedPlethora, trM]).some((r) => r.id === 'rvsp'),
          `${caseId}: fixed plethoric IVC must still unlock RVSP`,
        );

        // True inverted pair (exp << insp) in free-breathing must be rejected
        const inverted = [
          { ...expM, value: 1.2 },
          { ...inspM, value: 1.8 },
        ];
        assert.equal(measuredRightAtrialPressure(inverted), null);

        // Cross-respiration pairing: expiration + free-breathing inspiration must be rejected,
        // while free-breathing expiration + held inspiration is accepted.
        const heldExp = {
          ...expM,
          acquisition: {
            ...expM.acquisition!,
            patient: { ...expM.acquisition!.patient, respiration: 'expiration' as const },
          },
        };
        const heldInsp = {
          ...inspM,
          acquisition: {
            ...inspM.acquisition!,
            patient: { ...inspM.acquisition!.patient, respiration: 'inspiration' as const },
          },
        };
        assert.equal(measuredRightAtrialPressure([heldExp, inspM]), null);
        assert.ok(measuredRightAtrialPressure([expM, heldInsp]));
      } finally {
        core.dispose();
      }
    }

    // 60 Hz 1.60 s free-breathing cine touching only depth ∈ [0.26, 1.0] (never reaching true expiratory nadir <= 0.15)
    // must reject instead of saving ~22%-collapsed IVC as ivc-diameter, and transitional single-frame (0.20 < depth < 0.50)
    // must also reject instead of mislabeling partial collapse as end-expiratory ivc-diameter.
    {
      const c = loadCaseById('normal-excellent-window');
      const patient = {
        ...REST_PATIENT,
        position: 'subcostal-supine' as const,
        respiration: 'free-breathing' as const,
      };
      const initInp = {
        ...baseInput(),
        patient,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
      };
      const core = new SimulatorCore(c, initInp);
      try {
        const { heart, thorax } = core.models;
        const ctrl = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
        const plaxCtrl = canonicalControl(getViewTarget('plax'), heart, thorax);
        const baseInp = { ...initInp, probe: plaxCtrl };
        core.setInput(baseInp);
        // Advance to t = 0.55 s (respiratoryDepth ≈ 0.264) on PLAX, then capture 1.60 s at 60 Hz on subcostal-ivc
        for (let i = 0; i < 5; i++) core.step(0.1, false);
        core.step(0.05, false);
        core.setInput({ ...baseInp, probe: ctrl });
        // Step to t ≈ 0.70 s (depth ≈ 0.40, transitional mid-breath) -> single-frame must reject
        for (let i = 0; i < 9; i++) core.step(1 / 60, false);
        const midBreath = core.request({ kind: 'autoIvc', respiratoryCine: false });
        assert.ok(
          midBreath?.kind === 'autoIvc' && !midBreath.result.ok && midBreath.result.reason === 'no-frame',
          `Transitional mid-breath single-frame (depth ≈ 0.40) must reject, got ${JSON.stringify(midBreath)}`,
        );
        // Complete the 1.60 s 60 Hz window (t ∈ [0.55, 2.15 s], depth ∈ [0.264, 1.000], no nadir <= 0.15)
        for (let i = 0; i < 87; i++) core.step(1 / 60, false);
        const partialExpCine = core.request({ kind: 'autoIvc', respiratoryCine: true });
        assert.ok(
          partialExpCine?.kind === 'autoIvc' &&
            !partialExpCine.result.ok &&
            partialExpCine.result.reason === 'no-frame',
          `60 Hz 1.60 s cine without true expiratory nadir (min depth 0.26) must reject, got ${JSON.stringify(partialExpCine)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('measures M-mode TAPSE accurately in free-breathing across tamponade, HFrEF, PH, and normal without inspiratory collapse', () => {
    for (const caseId of [
      'normal-excellent-window',
      'hfref-severe-mr',
      'pulmonary-hypertension-rv',
      'pericardial-effusion-tamponade',
    ] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c);
      const patient = { ...REST_PATIENT, respiration: 'free-breathing' as const };
      const init = {
        ...baseInput(),
        patient,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
      };
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        const inp = { ...init, probe: canonicalControl(getViewTarget('rv-focused'), heart, thorax) };
        core.setInput(inp);
        core.step(0.032, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok, `${caseId}: tapse aim failed`);
        core.setInput({
          ...inp,
          modality: 'm-mode',
          cursorThetaRad: dop.result.thetaRad,
          gateDepthCm: dop.result.rCm,
        });
        for (let s = 0; s < 90; s++) core.step(0.05, false);
        const mRes = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
        assert.ok(
          mRes?.kind === 'autoMeasureStrip' && mRes.result.ok && mRes.result.target === 'tapse',
          `${caseId}: free-breathing TAPSE failed: ${JSON.stringify(mRes)}`,
        );
        const absErrCm = Math.abs(mRes.result.tapseCm - truth.rightHeart.tapseCm);
        const errPct = (absErrCm / truth.rightHeart.tapseCm) * 100;
        // Dilated PH RV has ~34° apical M-mode cursor obliquity (cos 34° ≈ 0.826 -> 1.07 cm physical radial projection);
        // keep strict <= 15% (<= 0.30 cm) on the other cases and <= 20% / <= 0.25 cm on PH, while preserving the 1.7 cm clinical cutoff.
        const maxPct = caseId === 'pulmonary-hypertension-rv' ? 20 : 15;
        const maxAbsCm = caseId === 'pulmonary-hypertension-rv' ? 0.25 : 0.30;
        assert.ok(
          errPct <= maxPct && absErrCm <= maxAbsCm,
          `${caseId} free-breathing TAPSE ${mRes.result.tapseCm.toFixed(2)} cm vs truth ${truth.rightHeart.tapseCm.toFixed(2)} cm (${errPct.toFixed(1)}%)`,
        );
        const expectNormal = truth.rightHeart.tapseCm >= 1.7;
        assert.equal(
          mRes.result.tapseCm >= 1.7,
          expectNormal,
          `${caseId} free-breathing TAPSE ${mRes.result.tapseCm.toFixed(2)} cm crossed 1.7 cm cutoff (truth ${truth.rightHeart.tapseCm.toFixed(2)})`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
