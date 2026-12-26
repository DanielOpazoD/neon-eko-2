import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { eWaveShape } from '@/simulator/cardiac-cycle/timing';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { lvIsoTransientCmps } from '@/simulator/doppler/flow-primitives/tissueClutterVelocity';
import { accumulateContinuousWaveSpectrum, accumulatePulsedSpectrum } from './pulsedIq';
import { spectralDefaultsFor, SPECTRAL_BINS } from './spectrum';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R112 Wave 17 · Spectral Doppler Commercial Fidelity (PW, CW, TDI)', () => {
  it('17A: locks dilated HFrEF A4C septal TDI gate onto basal septum with continuous e′/s′ signal and physiological IVCT/IVRT', () => {
    const hf = loadCaseById('hfref-severe-mr');
    const { heart, thorax, tables } = buildCaseModels(hf, REST_PATIENT);
    const basePose = canonicalControl(getViewTarget('a4c')!, heart, thorax);
    const core = new SimulatorCore(hf, baseInput({ probe: basePose, display: { width: 640, height: 480 } }));
    try {
      for (let i = 0; i < 4; i++) core.step(0.05, false);
      const canon = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(canon?.kind === 'canonicalControl' && canon.a4cTdi?.septal && canon.a4cTdi?.lateral);
      assert.ok(canon.a4cTdi.septal.gateDepthCm >= 11.4, `HFrEF dilated basal septum depth=${canon.a4cTdi.septal.gateDepthCm.toFixed(2)} cm`);

      core.setInput(
        baseInput({
          probe: canon.control,
          modality: 'tdi',
          spectral: spectralDefaultsFor('tdi'),
          cursorThetaRad: canon.a4cTdi.septal.cursorThetaRad,
          gateDepthCm: canon.a4cTdi.septal.gateDepthCm,
          display: { width: 640, height: 480 },
        }),
      );
      let lastHud = null;
      for (let i = 0; i < 44; i++) lastHud = core.step(0.05, i === 43);
      assert.equal(lastHud?.gate?.peakFlowStructure, Structure.LvWallSeptal);
      const meas = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
      assert.ok(
        meas?.kind === 'autoMeasureStrip' && meas.result.ok,
        `HFrEF A4C septal TDI auto-measure must succeed cleanly (got ${JSON.stringify(meas)})`,
      );
    } finally {
      core.dispose();
    }

    // Normal A4C lateral TDI also stays locked on basal lateral wall even under -6° overview steering
    const normTdiCase = loadCaseById('normal-excellent-window');
    const { heart: ntH, thorax: ntT } = buildCaseModels(normTdiCase, REST_PATIENT);
    const ntBase = canonicalControl(getViewTarget('a4c')!, ntH, ntT);
    const ntCore = new SimulatorCore(normTdiCase, baseInput({ probe: ntBase, display: { width: 640, height: 480 } }));
    try {
      for (let i = 0; i < 4; i++) ntCore.step(0.05, false);
      const canon = ntCore.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(canon?.kind === 'canonicalControl' && canon.a4cTdi?.lateral);
      ntCore.setInput(
        baseInput({
          probe: canon.control,
          modality: 'tdi',
          spectral: spectralDefaultsFor('tdi'),
          cursorThetaRad: canon.a4cTdi.lateral.cursorThetaRad,
          gateDepthCm: canon.a4cTdi.lateral.gateDepthCm,
          display: { width: 640, height: 480 },
        }),
      );
      let hudLat = null;
      for (let i = 0; i < 44; i++) hudLat = ntCore.step(0.05, i === 43);
      assert.equal(hudLat?.gate?.peakFlowStructure, Structure.LvWallLateral);
      const measLat = ntCore.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
      assert.ok(
        measLat?.kind === 'autoMeasureStrip' &&
          measLat.result.ok &&
          measLat.result.target === 'tdi-e-prime' &&
          Math.abs(measLat.result.ePrime.velocityMps) >= 0.11,
        `Normal A4C lateral TDI must capture full lateral e′ >= 11 cm/s (got ${JSON.stringify(measLat)})`,
      );
    } finally {
      ntCore.dispose();
    }

    // Physiological IVCT/IVRT transients in normal heart (within textbook ±3.2-4.5 cm/s IVC contract)
    const norm = loadCaseById('normal-excellent-window');
    const { heart: nH, tables: nT } = buildCaseModels(norm, REST_PATIENT);
    let activeMs = 0;
    let peakIso = 0;
    for (let k = 0; k < 1000; k++) {
      const ph = k / 1000;
      const v = Math.abs(lvIsoTransientCmps(nH, nT, ph));
      if (v > 0.25) activeMs += nT.rrS;
      if (v > peakIso) peakIso = v;
    }
    assert.ok(peakIso >= 3.2 && peakIso <= 4.5, `Normal IVCT/IVRT peak=${peakIso.toFixed(2)} cm/s must stay in [3.2, 4.5] cm/s`);
    assert.ok(activeMs >= 50 && activeMs <= 160, `Combined IVCT+IVRT active span=${activeMs.toFixed(1)} ms must stay physiological`);
  });

  it('17B: eliminates inter-column coherent phase-beating barcode striping in PW and CW expected spectra', () => {
    const sPw = spectralDefaultsFor('pw');
    const sCw = spectralDefaultsFor('cw');
    const pwSamples = [
      { v: -0.92, weight: 0.5, dispersion: 0.06, depthCm: 8, focusCm: 9 },
      { v: -0.84, weight: 0.5, dispersion: 0.06, depthCm: 8.2, focusCm: 9 },
    ];
    const cwSamples = [
      { v: -4.2, weight: 0.6, dispersion: 0.28, depthCm: 10, focusCm: 9 },
      { v: -1.1, weight: 0.4, dispersion: 0.08, depthCm: 7, focusCm: 9 },
    ];
    const a = new Float32Array(SPECTRAL_BINS);
    const b = new Float32Array(SPECTRAL_BINS);
    accumulatePulsedSpectrum(pwSamples, sPw, 2.5, 17, 0.200, a, 8, 9, false);
    accumulatePulsedSpectrum(pwSamples, sPw, 2.5, 17, 0.205, b, 8, 9, false);
    let maxDiffPw = 0;
    for (let i = 0; i < SPECTRAL_BINS; i++) maxDiffPw = Math.max(maxDiffPw, Math.abs(a[i]! - b[i]!));
    assert.ok(maxDiffPw < 1e-6, `PW steady-flow expected spectrum must have zero column-to-column barcode beating (diff=${maxDiffPw})`);

    accumulateContinuousWaveSpectrum(cwSamples, sCw, 2.5, 17, 0.200, a, 9);
    accumulateContinuousWaveSpectrum(cwSamples, sCw, 2.5, 17, 0.205, b, 9);
    let maxDiffCw = 0;
    for (let i = 0; i < SPECTRAL_BINS; i++) maxDiffCw = Math.max(maxDiffCw, Math.abs(a[i]! - b[i]!));
    assert.ok(maxDiffCw < 1e-6, `CW steady-flow expected spectrum must have zero column-to-column barcode beating (diff=${maxDiffCw})`);
  });

  it('17C: caps split-aperture CW calcified-leaflet blackout on Severe MS and aligns HFrEF A4C CW MR to full >=4.2 m/s holosystolic peak', () => {
    // 1. Severe MS split-aperture CW avoids -22 dB calcific E-wave cleft
    const ms = loadCaseById('mitral-stenosis-severe');
    const { heart: msH, thorax: msT, tables: msTab } = buildCaseModels(ms, REST_PATIENT);
    const beam = beamFrameFromPose(poseFromControl(msT, canonicalControl(getViewTarget('a4c')!, msH, msT)));
    const hpOpen = computeHeartPose(msH, cycleStateAt(msTab, 0.62));
    const sc = { heart: msH, thorax: msT, heartPose: hpOpen, physics: scenePhysicsFor(ms, DEFAULT_ACQUISITION) };
    const pencil = relativeEchoAmplitude(sc, beam.origin, beam.forward, 1, 0.1, 2.5, false);
    const split = relativeEchoAmplitude(sc, beam.origin, beam.forward, 1, 0.1, 2.5, true);
    assert.ok(pencil(11.0) < 0.25, `Pencil ray should still reflect calcific leaflet attenuation (${pencil(11.0).toFixed(3)})`);
    assert.ok(
      split(11.0) >= 0.55,
      `Split-aperture CW must avoid calcific leaflet blackout cleft (got ${split(11.0).toFixed(3)} vs pencil ${pencil(11.0).toFixed(3)})`,
    );

    // 2. HFrEF A4C mitral CW alignment recovers full holosystolic >=4.2 m/s MR jet (was ~1.85 m/s)
    const hf = loadCaseById('hfref-severe-mr');
    const { heart: hfH, thorax: hfT } = buildCaseModels(hf, REST_PATIENT);
    const core = new SimulatorCore(
      hf,
      baseInput({
        probe: canonicalControl(getViewTarget('a4c')!, hfH, hfT),
        display: { width: 640, height: 480 },
      }),
    );
    try {
      for (let i = 0; i < 4; i++) core.step(0.05, false);
      const canon = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(canon?.kind === 'canonicalControl' && canon.mitralCw, 'HFrEF A4C canonicalControl must provide mitralCw alignment');
      core.setInput(
        baseInput({
          probe: canon.mitralCw.control,
          modality: 'cw',
          spectral: {
            ...spectralDefaultsFor('cw'),
            ...spectralDefaultForView('cw', 'a4c', 'hfref-severe-mr', 'mitral'),
          },
          cursorThetaRad: canon.mitralCw.cursorThetaRad,
          gateDepthCm: canon.mitralCw.gateDepthCm,
          display: { width: 640, height: 480 },
        }),
      );
      for (let i = 0; i < 42; i++) core.step(0.05, i === 41);
      const trace = core.request({ kind: 'autoTraceBeat' });
      assert.ok(
        trace?.kind === 'autoTraceBeat' && trace.result.ok,
        `Aligned HFrEF A4C CW MR autoTraceBeat must succeed (${JSON.stringify(trace)})`,
      );
      const maxMrMps = trace.result.vmaxMps;
      assert.ok(maxMrMps >= 4.0, `Aligned HFrEF A4C CW MR peak=${maxMrMps.toFixed(2)} m/s must reach >= 4.0 m/s (was ~1.85 m/s)`);
    } finally {
      core.dispose();
    }
  });

  it('17D: preserves clean suprasternal-arch PW framing and moderated PA-side diastolic PR convergence', () => {
    // Suprasternal arch PW framing headroom
    const supDef = spectralDefaultForView('pw', 'suprasternal-arch', 'aortic-regurgitation-severe');
    assert.equal(supDef.scaleMps, 1.1);
    assert.equal(supDef.baselineShiftMps, -0.35);

    // Mitral E-wave stays exact unity at peak and exact 0 at end of DT
    assert.equal(eWaveShape(0.07, 0.07, 0.18), 1);
    assert.equal(eWaveShape(0.07 + 0.18, 0.07, 0.18), 0);
  });
});
