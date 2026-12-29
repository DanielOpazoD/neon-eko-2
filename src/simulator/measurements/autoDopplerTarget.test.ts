import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { evaluateCapture } from '@/app/measurementCapture';
import { evaluateTechnique } from '@/education/technique';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import type { DopplerTargetId } from './autoDopplerTarget';
import { MEASUREMENT_SPECS } from './protocol';

function coreAtView(caseId: string, viewId: string, quality: SimInput['quality'] = 'low') {
  const c = loadCaseById(caseId);
  const init: SimInput = {
    ...baseInput(),
    modality: '2d',
    quality,
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  const core = new SimulatorCore(c, init);
  const { heart, thorax } = core.models;
  const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
  const inp: SimInput = { ...init, probe: ctrl };
  core.setInput(inp);
  return { core, inp, truth: computeGroundTruth(c) };
}

function specById(id: string) {
  const spec = MEASUREMENT_SPECS.find((m) => m.id === id);
  assert.ok(spec, `missing measurement spec ${id}`);
  return spec;
}

describe('Pure-2D guided Doppler & M-mode auto-targeting', () => {
  it('places Mitral PW, TDI septal/lateral and TAPSE M-mode cleanly on canonical A4C and passes technique grading', () => {
    const targets: { target: DopplerTargetId; specId: string; expectedModality: string }[] = [
      { target: 'mitral-inflow', specId: 'mitral-e', expectedModality: 'pw' },
      { target: 'tdi-septal', specId: 'e-prime-septal', expectedModality: 'tdi' },
      { target: 'tdi-lateral', specId: 'e-prime-lateral', expectedModality: 'tdi' },
      { target: 'tapse', specId: 'tapse', expectedModality: 'm-mode' },
    ];

    for (const caseId of ['normal-excellent-window', 'hfref-severe-mr'] as const) {
      const { core, inp } = coreAtView(caseId, 'a4c');
      try {
        // Run >= 1 cardiac cycle in 2D once so cine holds diastolic + ED frames for all 4 A4C targets
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const placements = targets.map((t) => {
          const res = core.request({ kind: 'autoDopplerTarget', target: t.target });
          assert.equal(res?.kind, 'autoDopplerTarget');
          assert.equal(
            res.result.ok,
            true,
            `${caseId} A4C ${t.target} should succeed: ${res.result.ok ? '' : res.result.message}`,
          );
          if (!res.result.ok) return null;
          assert.equal(res.result.modality, t.expectedModality);
          assert.ok(res.result.rCm > 2 && res.result.rCm < 15, `${t.target} plausible depth ${res.result.rCm}`);
          return { ...t, result: res.result };
        });

        for (let idx = 0; idx < placements.length; idx++) {
          const p = placements[idx];
          if (!p) continue;
          const { target, specId, result } = p;
          // Apply cursor/gate and target modality and run 2 beats so peakFlowStructure & strip settle
          const nextInp: SimInput = {
            ...inp,
            sessionEpoch: idx + 1,
            modality: result.modality,
            cursorThetaRad: result.thetaRad,
            gateDepthCm: result.rCm,
            spectral: {
              ...inp.spectral,
              ...(result.recommendedBaselineShiftMps !== undefined
                ? { baselineShiftMps: result.recommendedBaselineShiftMps }
                : {}),
            },
          };
          core.setInput(nextInp);
          for (let i = 0; i < 18; i++) core.step(0.1, false, { render2d: false });
          const out = core.step(0.05, true);
          assert.ok(out, `${caseId} ${target}: expected SimOutput`);

          // Confirm evaluateTechnique accepts the auto-targeted placement with zero invalid findings
          const spec = specById(specId);
          const tq = evaluateTechnique(spec, {
            modality: result.modality,
            viewId: out.view?.bestViewId ?? 'a4c',
            viewScore: out.view?.score ?? 90,
            phase: out.phase,
            phaseMarks: out.acquisition?.phaseMarks ?? null,
            gate: out.gate,
            userAssisted: true,
          });
          assert.equal(
            tq.findings.some((f) => f.level === 'invalid'),
            false,
            `${caseId} ${target} (${specId}) must have no invalid findings: ${tq.findings
              .map((f) => `[${f.level}] ${f.message}`)
              .join('; ')}`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('places TAPSE M-mode cleanly on canonical rv-focused and delegates LVOT cleanly on A5C', () => {
    const { core, inp: base } = coreAtView('normal-excellent-window', 'rv-focused');
    try {
      const { heart, thorax } = core.models;
      let sessionEpoch = 0;
      for (const { viewId, target, specId } of [
        { viewId: 'rv-focused', target: 'tapse' as const, specId: 'tapse' },
        { viewId: 'a5c', target: 'lvot' as const, specId: 'lvot-vti' },
      ]) {
        const inp: SimInput = {
          ...base,
          sessionEpoch: sessionEpoch++,
          modality: '2d',
          probe: canonicalControl(getViewTarget(viewId), heart, thorax),
        };
        core.setInput(inp);
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const res = core.request({ kind: 'autoDopplerTarget', target });
        assert.equal(res?.kind, 'autoDopplerTarget');
        assert.equal(
          res.result.ok,
          true,
          `${viewId} ${target} should succeed: ${res.result.ok ? '' : res.result.message}`,
        );
        if (!res.result.ok) continue;

        core.setInput({
          ...inp,
          modality: res.result.modality,
          cursorThetaRad: res.result.thetaRad,
          gateDepthCm: res.result.rCm,
        });
        for (let i = 0; i < 18; i++) core.step(0.1, false, { render2d: false });
        const out = core.step(0.05, true);
        assert.ok(out);

        // TSVI PW is graded as the app captures it: at the gate's ejection-phase site.
        const tq = target === 'lvot'
          ? evaluateCapture(specById(specId), out, 'pw', out.acquisition?.phaseMarks ?? null, { userAssisted: true })!
          : evaluateTechnique(specById(specId), {
              modality: res.result.modality,
              viewId: out.view?.bestViewId ?? viewId,
              viewScore: out.view?.score ?? 90,
              phase: out.phase,
              phaseMarks: out.acquisition?.phaseMarks ?? null,
              gate: out.gate,
              userAssisted: true,
            });
        assert.equal(
          tq.findings.some((f) => f.level === 'invalid'),
          false,
          `${viewId} ${target} invalid findings: ${tq.findings.map((f) => f.message).join('; ')}`,
        );
      }
    } finally {
      core.dispose();
    }
  });

  it('requires a plane through the TR jet and grades the acquired CW envelope after apical alignment', () => {
    for (const [caseId, viewId] of [
      ['normal-excellent-window', 'a4c'],
      ['hfref-severe-mr', 'a4c'],
      ['normal-excellent-window', 'rv-focused'],
    ] as const) {
      const { core, inp } = coreAtView(caseId, viewId);
      try {
        core.step(0.05, false);
        if (caseId === 'normal-excellent-window') {
          const canonical = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
          assert.ok(canonical?.kind === 'autoDopplerTarget' && !canonical.result.ok);
          assert.equal(canonical.result.reason, 'misaligned-view');
        }
        const aim = core.request({ kind: 'trWindow', window: 'apical' });
        assert.ok(aim?.kind === 'trWindow');
        const color: SimInput = { ...inp, modality: 'color', probe: aim.aim.control };
        core.setInput(color);
        const displayed = core.step(0.1);
        assert.equal(displayed?.acquisition?.probe.u, aim.aim.control.u);
        assert.equal(displayed?.acquisition?.probe.v, aim.aim.control.v);
        const cursor = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
        assert.ok(cursor?.kind === 'autoDopplerTarget' && cursor.result.ok, caseId + ' ' + JSON.stringify(cursor));
        assert.equal(cursor.result.modality, 'cw');
        assert.ok(cursor.result.rCm > 2 && cursor.result.rCm < 15);
        core.setInput({
          ...color, modality: 'cw', cursorThetaRad: cursor.result.thetaRad, gateDepthCm: cursor.result.rCm,
          spectral: { ...spectralDefaultsFor('cw'), scaleMps: 3, baselineShiftMps: -1.5 },
        });
        for (let i = 0; i < 23; i++) core.step(0.1, false, { render2d: false });
        const out = core.step(0.05, true);
        assert.ok(out);
        const traced = core.request({ kind: 'autoMeasureStrip', target: 'tr-vmax' });
        assert.ok(traced?.kind === 'autoMeasureStrip' && traced.result.ok);
        const grade = evaluateTechnique(specById('tr-vmax'), {
          modality: 'cw', viewId: out.view?.bestViewId ?? null, viewScore: out.view?.score ?? null,
          phase: out.phase, phaseMarks: out.acquisition?.phaseMarks ?? null, gate: out.gate,
          userAssisted: true, verifiedTrEnvelope: traced.result.target === 'tr-vmax',
        });
        assert.ok(grade.findings.every((finding) => finding.level !== 'invalid'));
      } finally {
        core.dispose();
      }
    }
  });

  it('aligns AV CW in A5C across normal and severe AS and extracts accurate AV VTI/Vmax', () => {
    const avVtiSpec = specById('av-vti');
    const avVmaxSpec = specById('av-vmax');
    for (const caseId of [
      'normal-excellent-window',
      'aortic-stenosis-severe',
    ] as const) {
      const { core, inp, truth } = coreAtView(caseId, 'a5c');
      try {
        for (let i = 0; i < 16; i++) core.step(0.05, false);
        const res = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
        assert.equal(res?.kind, 'autoDopplerTarget');
        assert.equal(
          res.result.ok,
          true,
          `${caseId} A5C av-cw should succeed: ${res.result.ok ? '' : res.result.message}`,
        );
        if (!res.result.ok) continue;
        assert.equal(res.result.modality, 'cw');

        const cwDef = spectralDefaultsFor('cw');
        const cwInp: SimInput = {
          ...inp,
          modality: 'cw',
          cursorThetaRad: res.result.thetaRad,
          gateDepthCm: res.result.rCm,
          spectral: {
            ...cwDef,
            baselineShiftMps: res.result.recommendedBaselineShiftMps ?? -1.5,
          },
        };
        core.setInput(cwInp);
        for (let i = 0; i < 22; i++) core.step(0.1, false, { render2d: false });
        let out = core.step(0.05, true);
        assert.ok(out);

        core.setInput({ ...cwInp, frozen: true });
        out = core.step(0.05);
        assert.ok(out);

        const trace = core.request({ kind: 'autoTraceBeat' });
        assert.equal(trace?.kind, 'autoTraceBeat');
        assert.equal(
          trace.result.ok,
          true,
          `${caseId} CW autoTraceBeat should succeed: ${trace.result.ok ? '' : trace.result.message}`,
        );
        if (!trace.result.ok) continue;

        const vmaxErr =
          Math.abs(trace.result.vmaxMps - truth.aorticValve.vmaxMps) / truth.aorticValve.vmaxMps;
        const vtiErr =
          Math.abs(trace.result.vtiCm - truth.aorticValve.vtiCm) / truth.aorticValve.vtiCm;
        assert.ok(
          vmaxErr < 0.22,
          `${caseId} CW AV Vmax ${trace.result.vmaxMps.toFixed(2)} m/s vs truth ${truth.aorticValve.vmaxMps.toFixed(2)} m/s`,
        );
        assert.ok(
          vtiErr < 0.25,
          `${caseId} CW AV VTI ${trace.result.vtiCm.toFixed(1)} cm vs truth ${truth.aorticValve.vtiCm.toFixed(1)} cm`,
        );

        for (const sp of [avVtiSpec, avVmaxSpec]) {
          const tq = evaluateTechnique(sp, {
            modality: 'cw',
            viewId: out.view?.bestViewId ?? 'a5c',
            viewScore: out.view?.score ?? 90,
            phase: out.phase,
            phaseMarks: out.acquisition?.phaseMarks ?? null,
            gate: out.gate,
            userAssisted: true,
          });
          assert.equal(
            tq.findings.some((f) => f.level === 'invalid'),
            false,
            `${caseId} ${sp.id} invalid findings: ${tq.findings.map((f) => f.message).join('; ')}`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('places mitral-inflow on a systolic click without diastolic cine frames in HIGH tier, matching diastolic tips and preserving AR-jet dodge', () => {
    const cases = [
      'normal-excellent-window',
      'hfref-severe-mr',
      'hocm-sam',
      'aortic-regurgitation-severe',
      'mvp-primary-mr',
      'mitral-stenosis-severe',
    ] as const;

    for (const caseId of cases) {
      const { core, inp, truth } = coreAtView(caseId, 'a4c', 'high');
      try {
        const pm = core.phaseMarks();
        const rrS = core.models.tables.rrS;
        const desiredPhase =
          pm.mitralOpen + 0.42 * (Math.min(pm.eEnd, pm.aStart, 1) - pm.mitralOpen);
        const phaseDist = (ph: number) =>
          Math.min(Math.abs(ph - desiredPhase), 1 - Math.abs(ph - desiredPhase));

        // Step only into mid-systole in HIGH tier so cine has zero diastolic frames (all frames > 0.14 away from desiredPhase)
        const targetSysS = (pm.ejectionStart + 0.08) * rrS;
        if (targetSysS > 0.1) {
          core.setInput({ ...inp, quality: 'low' });
          core.step(Math.min(0.1, targetSysS - 0.05), false);
          core.setInput({ ...inp, quality: 'high', sessionEpoch: 1 });
        }
        let lastOut = null;
        while (core.currentPhase < pm.ejectionStart + 0.06) {
          const remS = (pm.ejectionStart + 0.08 - core.currentPhase) * rrS;
          lastOut = core.step(Math.max(0.05, Math.min(0.1, remS)), true) ?? lastOut;
        }
        assert.ok(lastOut, `${caseId}: expected systolic 2D frame`);
        assert.ok(
          lastOut.phase >= pm.ejectionStart && lastOut.phase <= pm.ejectionEnd + 0.05,
          `${caseId}: expected systolic phase (${lastOut.phase.toFixed(3)}) in [${pm.ejectionStart.toFixed(3)}, ${pm.ejectionEnd.toFixed(3)}]`,
        );
        assert.ok(
          phaseDist(lastOut.phase) > 0.14,
          `${caseId}: systolic frame phase ${lastOut.phase.toFixed(3)} should be >0.14 from desiredPhase ${desiredPhase.toFixed(3)}`,
        );

        const sysRes = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(
          sysRes?.kind === 'autoDopplerTarget' && sysRes.result.ok,
          `${caseId}: systolic mitral-inflow auto-target failed: ${JSON.stringify(sysRes)}`,
        );
        assert.equal(sysRes.result.modality, 'pw');

        // Advance coarsely at low tier up to desiredPhase - 0.08, then sample HIGH-tier frames right at desiredPhase
        core.setInput({ ...inp, quality: 'low' });
        while (core.currentPhase < desiredPhase - 0.08) {
          const remS = (desiredPhase - 0.08 - core.currentPhase) * rrS;
          if (remS < 0.03) break;
          core.step(Math.min(0.1, remS), false);
        }
        core.setInput({ ...inp, quality: 'high', sessionEpoch: 2 });
        let bestDist = Infinity;
        for (let i = 0; i < 8; i++) {
          const out = core.step(0.04, true);
          if (out) bestDist = Math.min(bestDist, phaseDist(out.phase));
          if (bestDist <= 0.035) break;
        }
        assert.ok(
          bestDist <= 0.04,
          `${caseId}: expected a HIGH-tier diastolic frame within 0.04 of ${desiredPhase.toFixed(3)}, best=${bestDist.toFixed(3)}`,
        );

        const diaRes = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(
          diaRes?.kind === 'autoDopplerTarget' && diaRes.result.ok,
          `${caseId}: diastolic mitral-inflow auto-target failed: ${JSON.stringify(diaRes)}`,
        );

        const sx = sysRes.result.rCm * Math.sin(sysRes.result.thetaRad);
        const sy = sysRes.result.rCm * Math.cos(sysRes.result.thetaRad);
        const dx = diaRes.result.rCm * Math.sin(diaRes.result.thetaRad);
        const dy = diaRes.result.rCm * Math.cos(diaRes.result.thetaRad);
        const tipErrCm = Math.hypot(sx - dx, sy - dy);
        assert.ok(
          tipErrCm <= 0.25,
          `${caseId}: systolic fallback (${sysRes.result.rCm.toFixed(2)} cm, ${(sysRes.result.thetaRad * 180 / Math.PI).toFixed(1)}°) drifted ${tipErrCm.toFixed(3)} cm from HIGH-tier diastolic tips (${diaRes.result.rCm.toFixed(2)} cm, ${(diaRes.result.thetaRad * 180 / Math.PI).toFixed(1)}°)`,
        );

        if (caseId === 'aortic-regurgitation-severe') {
          // Verify AR-jet dodge is preserved: cursor dodges laterally out of the central AR jet
          // (just like the diastolic frame) and passes mitral-e technique grading with zero invalid findings.
          assert.ok(
            sysRes.result.thetaRad > 0.01 && diaRes.result.thetaRad > 0.01,
            `AR severe systolic-fallback must dodge AR jet laterally (sys=${sysRes.result.thetaRad.toFixed(4)}, dia=${diaRes.result.thetaRad.toFixed(4)})`,
          );
          const pwInp: SimInput = {
            ...inp,
            quality: 'low',
            modality: 'pw',
            cursorThetaRad: sysRes.result.thetaRad,
            gateDepthCm: sysRes.result.rCm,
            spectral: {
              ...inp.spectral,
              ...(sysRes.result.recommendedBaselineShiftMps !== undefined
                ? { baselineShiftMps: sysRes.result.recommendedBaselineShiftMps }
                : {}),
            },
          };
          core.setInput(pwInp);
          for (let i = 0; i < 21; i++) core.step(0.1, false, { render2d: false });
          const out = core.step(0.05, true);
          assert.ok(out, 'AR severe: expected PW output');
          const tq = evaluateTechnique(specById('mitral-e'), {
            modality: 'pw',
            viewId: out.view?.bestViewId ?? 'a4c',
            viewScore: out.view?.score ?? 90,
            phase: out.phase,
            phaseMarks: out.acquisition?.phaseMarks ?? null,
            gate: out.gate,
            userAssisted: true,
          });
          assert.equal(
            tq.findings.some((f) => f.level === 'invalid'),
            false,
            `AR severe systolic-fallback mitral-e must have no invalid findings: ${tq.findings.map((f) => `[${f.level}] ${f.message}`).join('; ')}`,
          );
        }

        if (caseId === 'hocm-sam') {
          // Verify HOCM SAM: systolic fallback lands at open diastolic tips with score 1.0 and accurate E
          // (unlike systolic coaptation or annular projection, which fail by -23% to -49%).
          const pwInp: SimInput = {
            ...inp,
            quality: 'low',
            modality: 'pw',
            cursorThetaRad: sysRes.result.thetaRad,
            gateDepthCm: sysRes.result.rCm,
            spectral: {
              ...inp.spectral,
              ...(sysRes.result.recommendedBaselineShiftMps !== undefined
                ? { baselineShiftMps: sysRes.result.recommendedBaselineShiftMps }
                : {}),
            },
          };
          core.setInput(pwInp);
          for (let i = 0; i < 21; i++) core.step(0.1, false, { render2d: false });
          const out = core.step(0.05, true);
          assert.ok(out, 'hocm-sam: expected PW output');
          const tq = evaluateTechnique(specById('mitral-e'), {
            modality: 'pw',
            viewId: out.view?.bestViewId ?? 'a4c',
            viewScore: out.view?.score ?? 90,
            phase: out.phase,
            phaseMarks: out.acquisition?.phaseMarks ?? null,
            gate: out.gate,
            userAssisted: true,
          });
          assert.equal(
            tq.score,
            1,
            `hocm-sam systolic-fallback mitral-e must score 1.0, got ${tq.score}: ${tq.findings.map((f) => `[${f.level}] ${f.message}`).join('; ')}`,
          );
          const measured = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
          assert.ok(
            measured?.kind === 'autoMeasureStrip' && measured.result.ok && measured.result.target === 'mitral-inflow',
            `hocm-sam systolic-fallback mitral-inflow measure failed: ${JSON.stringify(measured)}`,
          );
          const eErr = Math.abs(measured.result.e.velocityMps - truth.mitral.ePeakMps) / truth.mitral.ePeakMps;
          assert.ok(
            eErr < 0.15,
            `hocm-sam systolic-fallback E ${measured.result.e.velocityMps.toFixed(2)} m/s vs truth ${truth.mitral.ePeakMps.toFixed(2)} m/s (err ${(eErr * 100).toFixed(1)}%)`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('honestly rejects misaligned or anatomically absent views (PLAX and PSAX-PM)', () => {
    const allTargets: DopplerTargetId[] = [
      'lvot',
      'av-cw',
      'mitral-inflow',
      'tdi-septal',
      'tdi-lateral',
      'tapse',
      'tr-cw',
    ];
    const { core, inp } = coreAtView('normal-excellent-window', 'plax');
    try {
      const { heart, thorax } = core.models;
      let sessionEpoch = 0;
      for (const viewId of ['plax', 'psax-pm'] as const) {
        core.setInput({
          ...inp,
          sessionEpoch: sessionEpoch++,
          probe: canonicalControl(getViewTarget(viewId), heart, thorax),
        });
        for (let i = 0; i < 10; i++) core.step(0.05, false);
        for (const target of allTargets) {
          const res = core.request({ kind: 'autoDopplerTarget', target });
          assert.equal(res?.kind, 'autoDopplerTarget');
          assert.equal(
            res.result.ok,
            false,
            `${viewId} must reject ${target} (got ok=true)`,
          );
        }
      }
    } finally {
      core.dispose();
    }
  });
});
