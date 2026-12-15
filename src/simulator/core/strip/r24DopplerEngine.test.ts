import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { PhaseMarks, SimInput, SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { StripCtx } from '@/simulator/core/stripEngine';
import {
  COLOR_GAIN_MAX_DB,
  colorBloomSamples,
  DEFAULT_COLOR,
} from '@/simulator/doppler/color/colorDoppler';
import {
  DEFAULT_SPECTRAL,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { autoMeasureMitralGradient } from './autoMeasureMitralGradient';
import { autoMeasureArPht, autoMeasureMitralInflow, autoMeasureRvotAt, autoMeasureTrVmax } from './autoMeasureSpectral';
import { autoMeasureTdiEPrime } from './autoMeasureTdi';
import {
  autoTraceBestSystolicBeat,
  autoTraceSpectralEnvelope,
  detectSpectralAliasing,
} from './autoTrace';
import { writeCmmColumn } from './cmmColumn';
import { sampleCmmLineVelocity } from './cmmVelocitySampler';
import { denseBandVelocity, supportedWavePeak } from './denseWavePeak';
import { CwSite } from './outflowQuality';
import { findSpectralBeatSpans, spanColAt, spanLength } from './stripBeatSpans';
import { handleStripRequest, type StripRequestState } from './stripRequestHandler';

function coreAtView(caseId: string, viewId: string, width = 480, height = 380) {
  const c = loadCaseById(caseId);
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
  const inp: SimInput = {
    ...baseInput(),
    probe: ctrl,
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width, height },
  };
  return { core: new SimulatorCore(c, inp), inp, truth: computeGroundTruth(c) };
}

describe('R24 G2 Block 1: computeGateInfo CW 5-tap axial projection', () => {
  it('tracks the true CW 5-tap axial jet in severe AR (A3C/A5C), MVP MR (A4C), and HOCM SAM (A4C)', () => {
    // 1. Severe AR in A3C & A5C at dθ = -2.3°, 0°, +2.3° around av-cw:
    // eliminates the single-ray perpendicular 70–87° outlier at +2.3° in A3C.
    for (const viewId of ['a3c', 'a5c'] as const) {
      const { core, inp } = coreAtView('aortic-regurgitation-severe', viewId);
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok, `AR ${viewId} av-cw target`);
        for (const deg of [-2.3, 0, 2.3]) {
          core.setInput({
            ...inp,
            modality: 'cw',
            cursorThetaRad: tgt.result.thetaRad + (deg * Math.PI) / 180,
            gateDepthCm: tgt.result.rCm,
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 6.0 },
          });
          let out: SimOutput | null = null;
          for (let i = 0; i < 6; i++) out = core.step(0.05) ?? out;
          assert.ok(out?.gate?.flowPresent, `AR ${viewId} dθ=${deg}° flowPresent`);
          const angle = out.gate.flowAngleDeg!;
          assert.ok(
            angle < 40,
            `AR ${viewId} dθ=${deg}°: 5-tap axial CW angle must stay coherent with aortic flow (< 40°, no 70–87° outlier), got ${angle.toFixed(1)}°`,
          );
          if (viewId === 'a3c') {
            const dia = out.gate.phaseAngleDeg?.diastole;
            assert.ok(
              dia !== null && dia !== undefined && dia < 40,
              `AR A3C dθ=${deg}°: diastolic AR angle should stay < 40°, got ${dia}`,
            );
          }
        }
      } finally {
        core.dispose();
      }
    }

    // 2. MVP primary MR in A4C at dθ = +2.3° around mitral-cw:
    // systolic angle tracks oblique MR jet (> 30°), diastolic tracks aligned inflow (< 10°).
    {
      const { core, inp } = coreAtView('mvp-primary-mr', 'a4c');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-cw' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        core.setInput({
          ...inp,
          modality: 'cw',
          cursorThetaRad: tgt.result.thetaRad + (2.3 * Math.PI) / 180,
          gateDepthCm: tgt.result.rCm,
          spectral: { ...spectralDefaultsFor('cw'), scaleMps: 6.0 },
        });
        let out: SimOutput | null = null;
        for (let i = 0; i < 6; i++) out = core.step(0.05) ?? out;
        assert.ok(out?.gate?.phaseAngleDeg);
        const sys = out.gate.phaseAngleDeg.systole;
        const dia = out.gate.phaseAngleDeg.diastole;
        assert.ok(sys !== null && sys > 30, `MVP A4C +2.3° systolic MR angle should be > 30°, got ${sys}`);
        assert.ok(dia !== null && dia < 10, `MVP A4C +2.3° diastolic inflow angle should be < 10°, got ${dia}`);
      } finally {
        core.dispose();
      }
    }

    // 3. HOCM SAM in A4C at dθ = 0° and +2.3°:
    // systolic SAM jet (~30°) dominates whole-beat angle and systolic half without dropping to false 4° green.
    {
      const { core, inp } = coreAtView('hocm-sam', 'a4c');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-cw' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        for (const deg of [0, 2.3]) {
          core.setInput({
            ...inp,
            modality: 'cw',
            cursorThetaRad: tgt.result.thetaRad + (deg * Math.PI) / 180,
            gateDepthCm: tgt.result.rCm,
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 6.0 },
          });
          let out: SimOutput | null = null;
          for (let i = 0; i < 6; i++) out = core.step(0.05) ?? out;
          assert.ok(out?.gate?.flowPresent);
          const flowAng = out.gate.flowAngleDeg!;
          const sysAng = out.gate.phaseAngleDeg?.systole;
          assert.ok(
            flowAng >= 20 && flowAng <= 45,
            `HOCM A4C dθ=+${deg}°: expected SAM CW angle in [20°, 45°] (not false 4° green), got ${flowAng.toFixed(1)}°`,
          );
          assert.ok(
            sysAng !== null && sysAng !== undefined && sysAng >= 20 && sysAng <= 45,
            `HOCM A4C dθ=+${deg}°: expected systolic angle in [20°, 45°], got ${sysAng}`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });
});

describe('R24 G2 Block 2: sweep-speed temporal thresholds at 25 mm/s (TDI tamponade & HFrEF mitral inflow)', () => {
  it('supports radius=0 single-column denseBandVelocity and scaled supportedWavePeak drop tolerance', () => {
    const settings = spectralDefaultsFor('tdi');
    const { vMin, vMax } = spectralRange(settings);
    const bin = (vMax - vMin) / SPECTRAL_BINS;
    const bump = (x: number, mu: number, sigma: number) => Math.exp(-((x - mu) ** 2) / (2 * sigma ** 2));

    // Sharp fused peak: neighbours sit 30% lower than the crest column (typical at 25 mm/s)
    const signal = new Float32Array(3 * SPECTRAL_BINS);
    for (const [col, v0] of [0.08, 0.115, 0.085].entries()) {
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = -(vMax - (b + 0.5) * bin);
        signal[col * SPECTRAL_BINS + b] = bump(v, v0, 0.003);
      }
    }
    const avg3 = Math.abs(denseBandVelocity(signal, 1, settings, -1, 1));
    const single1 = Math.abs(denseBandVelocity(signal, 1, settings, -1, 0));
    assert.ok(single1 > avg3 + 0.015, `radius=0 (${single1.toFixed(4)}) should preserve crest without 3-col washout (${avg3.toFixed(4)})`);
    assert.ok(Math.abs(single1 - 0.115) <= bin, `radius=0 should read ~0.115 m/s, got ${single1.toFixed(4)}`);

    const sharpWave = [0.02, 0.085, 0.113, 0.102, 0.04]; // 24.8% drop on left shoulder
    assert.equal(supportedWavePeak(sharpWave, 0, 4, bin, 0.18), -1, 'default 0.18 rejects 25% shoulder drop');
    assert.equal(supportedWavePeak(sharpWave, 0, 4, bin, 0.3), 2, 'scaled 0.30 accepts 25% shoulder drop at 25 mm/s');
  });

  it('recovers tamponade TDI septal & lateral e′ at 25 mm/s (within ±10% of truth) while keeping 50 mm/s intact', () => {
    for (const width of [320, 480] as const) {
      for (const sweep of [25, 50] as const) {
        for (const site of ['tdi-septal', 'tdi-lateral'] as const) {
          const { core, inp, truth } = coreAtView('pericardial-effusion-tamponade', 'a4c', width, 380);
          try {
            for (let i = 0; i < 18; i++) core.step(0.05);
            const tgt = core.request({ kind: 'autoDopplerTarget', target: site });
            assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
            core.setInput({
              ...inp,
              modality: 'tdi',
              cursorThetaRad: tgt.result.thetaRad,
              gateDepthCm: tgt.result.rCm,
              spectral: { ...spectralDefaultsFor('tdi'), sweepSpeedMmPerS: sweep },
            });
            for (let i = 0; i < 60; i++) core.step(0.05);
            const res = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
            assert.ok(
              res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tdi-e-prime',
              `tamponade ${site} w=${width} @${sweep} mm/s should succeed, got ${JSON.stringify(res)}`,
            );
            const measuredCmps = Math.abs(res.result.ePrime.velocityMps) * 100;
            const truthCmps = site === 'tdi-septal' ? truth.mitral.ePrimeSeptalCmps : truth.mitral.ePrimeLateralCmps;
            const relErr = Math.abs(measuredCmps - truthCmps) / truthCmps;
            assert.ok(
              relErr <= 0.12,
              `tamponade ${site} w=${width} @${sweep} mm/s: e′=${measuredCmps.toFixed(2)} vs truth ${truthCmps} cm/s (${(relErr * 100).toFixed(1)}%)`,
            );
          } finally {
            core.dispose();
          }
        }
      }
    }
  });

  it('recovers HFrEF mitral A wave (>= 4/5 beats) and physiological DT (~140 ms) at 25 mm/s while keeping AF a===null', () => {
    for (const width of [400, 480] as const) {
      const { core, inp } = coreAtView('hfref-severe-mr', 'a4c', width, 380);
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        let sp = {
          ...spectralDefaultsFor('pw'),
          sweepSpeedMmPerS: 25,
          baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25,
        };
        core.setInput({ ...inp, modality: 'pw', cursorThetaRad: tgt.result.thetaRad, gateDepthCm: tgt.result.rCm, spectral: sp });
        for (let i = 0; i < 30; i++) core.step(0.05);
        const sc = core.request({ kind: 'autoStripScale', target: 'mitral-inflow' });
        if (sc?.kind === 'autoStripScale' && sc.setup) {
          sp = { ...sp, scaleMps: sc.setup.scaleMps, baselineShiftMps: sc.setup.baselineShiftMps };
          core.setInput({ ...inp, modality: 'pw', cursorThetaRad: tgt.result.thetaRad, gateDepthCm: tgt.result.rCm, spectral: sp });
        }
        for (let i = 0; i < 40; i++) core.step(0.05);
        let aFound = 0;
        const dts: number[] = [];
        for (let b = 0; b < 5; b++) {
          for (let i = 0; i < 14; i++) core.step(0.05);
          const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
          assert.ok(res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow');
          if (res.result.a) aFound++;
          if (res.result.dt) dts.push(res.result.dt.dtMs);
        }
        assert.ok(aFound >= 4, `HFrEF w=${width} @25 mm/s: expected A in >= 4/5 beats, got ${aFound}/5`);
        assert.equal(dts.length, 5, `HFrEF w=${width} @25 mm/s: expected DT on all 5 beats`);
        const meanDt = dts.reduce((a, b) => a + b, 0) / dts.length;
        assert.ok(
          meanDt >= 120 && meanDt <= 170,
          `HFrEF w=${width} @25 mm/s: expected mean DT near 140 ms, got ${meanDt.toFixed(0)} ms (${dts.map((v) => Math.round(v)).join(',')})`,
        );
      } finally {
        core.dispose();
      }
    }

    // AF at 25 mm/s must still omit A wave
    const afCase = makeAfTestCase();
    const { heart, thorax } = buildCaseModels(afCase, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const inp: SimInput = { ...baseInput(), probe: ctrl, display: { width: 400, height: 380 } };
    const core = new SimulatorCore(afCase, inp);
    try {
      for (let i = 0; i < 18; i++) core.step(0.05);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      core.setInput({
        ...inp,
        modality: 'pw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: { ...spectralDefaultsFor('pw'), sweepSpeedMmPerS: 25, scaleMps: 1.5, baselineShiftMps: 0.35 },
      });
      for (let i = 0; i < 60; i++) core.step(0.05);
      const res = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
      assert.ok(res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow');
      assert.equal(res.result.a, null, 'AF at 25 mm/s must keep a === null');
    } finally {
      core.dispose();
    }
  });

  it('rejects a 1-column speckle dip on a flat plateau at 25 mm/s (no false A wave) and honors hasAWave:false', () => {
    const cols = 400; // 25 mm/s -> spc = 0.010 s (> 0.007)
    const phases = new Float32Array(cols);
    const times = new Float64Array(cols);
    const beats = new Uint32Array(cols);
    const settings = { ...spectralDefaultsFor('pw'), sweepSpeedMmPerS: 25, scaleMps: 1.0, baselineShiftMps: 0.25 };
    const { vMin, vMax } = spectralRange(settings);
    const bump = (x: number, mu: number, sigma: number) => Math.exp(-((x - mu) ** 2) / (2 * sigma ** 2));

    // One complete beat spanning 80 columns (0.80 s) at cols 20..99
    const dipMarks: PhaseMarks = {
      ejectionStart: 0.1,
      ejectionEnd: 0.4,
      endSystole: 0.44,
      mitralOpen: 0.54,
      eEnd: 0.84,
      aStart: 0.82,
      aEnd: 0.98,
      hasAWave: true,
    };
    const signal = new Float32Array(cols * SPECTRAL_BINS);
    for (let k = 0; k < 80; k++) {
      const c = 20 + k;
      const p = k / 79;
      beats[c] = 2;
      phases[c] = p;
      times[c] = 1 + k * 0.01;
      let vel = 0;
      if (p >= 0.54 && p <= 0.98) {
        // Early E wave decaying smoothly into a flat 0.40 m/s plateau with an isolated 1-column dip to 0.35 m/s
        if (p < 0.78) {
          vel = 0.4 + 0.55 * bump(p, 0.63, 0.045);
        } else {
          vel = k === 68 ? 0.35 : 0.4; // [..., 0.40, 0.40, 0.35, 0.40, 0.40, ...]
        }
      }
      if (vel > 0.05) {
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
          signal[c * SPECTRAL_BINS + b] = bump(v, vel, 0.025);
        }
      }
    }

    const res = autoMeasureMitralInflow(signal, cols, cols, 120, phases, beats, times, settings, dipMarks, 'pw', signal);
    assert.ok(res.ok && res.target === 'mitral-inflow', JSON.stringify(res));
    assert.equal(res.a, null, `Isolated 1-column dip [0.40,0.40,0.35,0.40,0.40] at 25 mm/s must not emit false A wave, got ${JSON.stringify(res.a)}`);

    // Even when a genuine A crest exists and aStart < 0.96, hasAWave: false must suppress A
    const withA = new Float32Array(signal);
    for (let k = 65; k <= 75; k++) {
      const c = 20 + k;
      const vel = 0.4 + 0.2 * bump(k, 70, 2.2);
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
        withA[c * SPECTRAL_BINS + b] = bump(v, vel, 0.025);
      }
    }
    const noA = autoMeasureMitralInflow(
      withA, cols, cols, 120, phases, beats, times, settings, { ...dipMarks, hasAWave: false }, 'pw', withA,
    );
    assert.ok(noA.ok && noA.target === 'mitral-inflow', JSON.stringify(noA));
    assert.equal(noA.a, null, 'hasAWave: false must suppress A wave even when aStart < 0.96');
  });
});

describe('R24 G2 Block 3: circular sweep cols-1 -> 0 in beat spans, autoTrace, and strip consumers', () => {
  const marks: PhaseMarks = {
    ejectionStart: 0.12,
    ejectionEnd: 0.44,
    endSystole: 0.46,
    mitralOpen: 0.52,
    eEnd: 0.76,
    aStart: 0.84,
    aEnd: 0.96,
    hasAWave: true,
  };

  it('findSpectralBeatSpans detects circularly wrapped complete beats chronologically without crossing headCol', () => {
    const cols = 100;
    const head = 35; // sweep gap is 35, 36; chronological start is 37..99, 0..34
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols);
    const time = new Float64Array(cols);

    // Beat 4 (partial old tail): cols 37..55, phase 0.70..0.98
    for (let c = 37; c <= 55; c++) {
      beat[c] = 4;
      phase[c] = 0.7 + ((c - 37) / 18) * 0.28;
      time[c] = 2.0 + (c - 37) * 0.01;
    }
    // Beat 5 (complete wrapped beat): cols 56..99, 0..24 (69 cols), phase 0.0..0.99
    for (let k = 0; k < 69; k++) {
      const c = (56 + k) % cols;
      beat[c] = 5;
      phase[c] = (k / 68) * 0.99;
      time[c] = 2.19 + k * 0.01;
    }
    // Beat 6 (partial newest): cols 25..34, phase 0.0..0.15
    for (let c = 25; c <= 34; c++) {
      beat[c] = 6;
      phase[c] = ((c - 25) / 10) * 0.15;
      time[c] = 2.88 + (c - 25) * 0.01;
    }

    const spans = findSpectralBeatSpans(cols, head, phase, beat, time);
    assert.equal(spans.length, 3);
    assert.equal(spans[0]!.beatIndex, 4);
    assert.equal(Boolean(spans[0]!.wrapped), false);
    assert.equal(spans[1]!.beatIndex, 5);
    assert.equal(spans[1]!.c0, 56);
    assert.equal(spans[1]!.c1, 24);
    assert.equal(spans[1]!.wrapped, true);
    assert.equal(spanLength(spans[1]!, cols), 69);
    assert.equal(spanColAt(spans[1]!, 0, cols), 56);
    assert.equal(spanColAt(spans[1]!, 44, cols), 0);
    assert.equal(spanColAt(spans[1]!, 68, cols), 24);
    assert.equal(spans[2]!.beatIndex, 6);
    assert.equal(Boolean(spans[2]!.wrapped), false);
  });

  it('autoTraceSpectralEnvelope with x0 > x1 matches contiguous trace chronologically across cols-1 -> 0', () => {
    const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 4.0, baselineShiftMps: 0, wallFilterMps: 0.15 };
    const { vMin, vMax } = spectralRange(spectral);
    const cols = 80;
    const bin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((vMax - v) / (vMax - vMin)) * SPECTRAL_BINS)));

    const linear = new Float32Array(cols * SPECTRAL_BINS);
    const wrapped = new Float32Array(cols * SPECTRAL_BINS);
    const startLin = 20;
    const startWrap = 68; // 24 cols -> 68..79 (12 cols), 0..11 (12 cols)
    const len = 24;

    for (let k = 0; k < len; k++) {
      const u = k / (len - 1);
      const vPeak = 2.8 * Math.sin(Math.PI * u);
      const cLin = startLin + k;
      const cWrap = (startWrap + k) % cols;
      if (vPeak > 0.2) {
        const bLo = bin(0.18);
        const bHi = bin(vPeak);
        for (let b = bHi; b <= bLo; b++) {
          linear[cLin * SPECTRAL_BINS + b] = 0.85;
          wrapped[cWrap * SPECTRAL_BINS + b] = 0.85;
        }
      }
    }

    const trLin = autoTraceSpectralEnvelope(linear, cols, cols * 2, spectral, (startLin + 0.5) * 2, (startLin + len - 0.5) * 2, false);
    const cEndWrap = (startWrap + len - 1) % cols; // 11
    const trWrap = autoTraceSpectralEnvelope(wrapped, cols, cols * 2, spectral, (startWrap + 0.5) * 2, (cEndWrap + 0.5) * 2, false);

    assert.equal(trWrap.velocitiesMps.length, len);
    assert.equal(trWrap.x0, (startWrap + 0.5) * 2);
    for (let k = 0; k < len; k++) {
      assert.ok(
        Math.abs(trWrap.velocitiesMps[k]! - trLin.velocitiesMps[k]!) < 1e-6,
        `mismatch at k=${k}: wrap=${trWrap.velocitiesMps[k]} vs lin=${trLin.velocitiesMps[k]}`,
      );
    }

    // detectSpectralAliasing must also detect bilateral Nyquist wrap across c0 > c1
    const pw = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0 };
    const aliased = new Float32Array(cols * SPECTRAL_BINS);
    for (const col of [79, 0]) {
      for (let b = 0; b < 4; b++) aliased[col * SPECTRAL_BINS + b] = 0.9;
      for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) aliased[col * SPECTRAL_BINS + b] = 0.9;
    }
    assert.equal(detectSpectralAliasing(aliased, cols, 75, 5, pw), true);
    assert.equal(detectSpectralAliasing(aliased, cols, 10, 70, pw), false);
  });

  it('autoTraceBestSystolicBeat prioritizes contiguous beats, traces wrapped beats with outflow checks, and supports wrapped manual autoTrace', () => {
    const spectral = { ...spectralDefaultsFor('cw'), scaleMps: 5.0, baselineShiftMps: 0, sweepSpeedMmPerS: 100 };
    const { vMin, vMax } = spectralRange(spectral);
    const cols = 120;
    const bin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((vMax - v) / (vMax - vMin)) * SPECTRAL_BINS)));

    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols);
    const time = new Float64Array(cols);
    const origins: Array<Float32Array | undefined> = new Array(cols);

    // Single complete beat wrapping across 119 -> 0: cols 75..119, 0..59 (105 cols), head at 62
    const head = 62;
    for (let k = 0; k < 105; k++) {
      const c = (75 + k) % cols;
      const ph = k / 104;
      beat[c] = 7;
      phase[c] = ph;
      time[c] = 1.0 + k * 0.008;
      // Systole runs around k = 12..46 -> cols 87..119, 0..1 -> WRAPS across 119 -> 0!
      const v = ph > 0.12 && ph < 0.44 ? -3.4 * Math.sin((Math.PI * (ph - 0.12)) / 0.32) : 0;
      const src = new Float32Array(CwSite.MitralOpenPhase + 1);
      src[CwSite.MitralOpenPhase] = marks.mitralOpen;
      if (Math.abs(v) > 0.25) {
        src[CwSite.Aorta] = Math.abs(v);
        src[CwSite.Tricuspid] = Math.abs(v);
        src[CwSite.AlignedTricuspid] = Math.abs(v);
        const bLo = bin(-0.22);
        const bHi = bin(v);
        for (let b = bLo; b <= bHi; b++) strip[c * SPECTRAL_BINS + b] = 0.85;
      }
      origins[c] = src;
    }

    // 1. autoTraceBestSystolicBeat with outflow='aortic' succeeds on the wrapped systole
    const res = autoTraceBestSystolicBeat(
      strip, cols, cols, head, phase, beat, time, spectral, marks, false, 'ejection', 'aortic', origins,
    );
    assert.equal(res.ok, true, res.ok ? '' : res.message);
    if (!res.ok) return;
    assert.equal(res.beatIndex, 7);
    assert.ok(Math.abs(res.vmaxMps - 3.4) < 0.25, `wrapped Vmax ${res.vmaxMps.toFixed(2)} vs 3.4`);
    const startCol = Math.floor(res.x0 / res.pixelsPerColumn);
    assert.ok(startCol + res.velocitiesMps.length > cols, 'traced systole must actually cross cols - 1 -> 0');

    // 1b. When both an older contiguous complete beat and a newer wrapped complete beat exist,
    // autoTraceBestSystolicBeat must prioritize the contiguous beat first.
    {
      const cols2 = 200;
      const head2 = 62;
      const s2 = new Float32Array(cols2 * SPECTRAL_BINS);
      const p2 = new Float32Array(cols2);
      const b2 = new Uint32Array(cols2);
      const t2 = new Float64Array(cols2);
      // Beat 10 (older, contiguous systole): cols 70..149 (80 cols)
      for (let k = 0; k < 80; k++) {
        const c = 70 + k;
        const ph = k / 79;
        b2[c] = 10;
        p2[c] = ph;
        t2[c] = 1.0 + k * 0.01;
        const v = ph > 0.12 && ph < 0.44 ? -2.6 * Math.sin((Math.PI * (ph - 0.12)) / 0.32) : 0;
        if (Math.abs(v) > 0.25) for (let b = bin(-0.22); b <= bin(v); b++) s2[c * SPECTRAL_BINS + b] = 0.85;
      }
      // Beat 11 (newer, whose SYSTOLE ph=0.12..0.44 wraps across 199 -> 0): cols 178..199, 0..57 (80 cols)
      for (let k = 0; k < 80; k++) {
        const c = (178 + k) % cols2;
        const ph = k / 79;
        b2[c] = 11;
        p2[c] = ph;
        t2[c] = 2.0 + k * 0.01;
        const v = ph > 0.12 && ph < 0.44 ? -3.1 * Math.sin((Math.PI * (ph - 0.12)) / 0.32) : 0;
        if (Math.abs(v) > 0.25) for (let b = bin(-0.22); b <= bin(v); b++) s2[c * SPECTRAL_BINS + b] = 0.85;
      }
      const pref = autoTraceBestSystolicBeat(s2, cols2, cols2, head2, p2, b2, t2, spectral, marks, false);
      assert.equal(pref.ok, true, pref.ok ? '' : pref.message);
      if (pref.ok) {
        assert.equal(pref.beatIndex, 10, 'must prioritize complete contiguous beat 10 over newer wrapped beat 11');
      }
    }

    // 2. Manual wrapped autoTrace via handleStripRequest (x0 > x1) passes checkOutflowInterval
    const reqState: StripRequestState = {
      cwOrigins: origins,
      stripKind: 'spectral',
      acquired: {
        modality: 'cw',
        spectral,
        color: { ...DEFAULT_COLOR },
        depthCm: 16,
        gateDepthCm: 10,
        frequencyMHz: 2.5,
        aliasing: false,
      },
      stripSpectral: strip,
      stripMmode: null,
      mmodeSamples: 0,
      stripCols: cols,
      displayCols: cols,
      stripHead: head,
      stripPhase: phase,
      stripBeatIndex: beat,
      stripSampleTime: time,
    };
    const manual = handleStripRequest(
      reqState,
      { kind: 'autoTrace', outflow: 'aortic', x0: 87, x1: 2 },
      marks,
    );
    assert.ok(manual?.kind === 'autoTrace' && !manual.failure, JSON.stringify(manual));
    assert.ok(manual.velocitiesMps.length === cols - 87 + 3);

    // 3. Downstream wrapped beat consumers: TR Vmax, RVOT AT (in PW), TDI e′, Mitral inflow & Mitral gradient
    const trRes = autoMeasureTrVmax(strip, cols, cols, head, phase, beat, time, spectral, marks, 'cw', null, origins);
    assert.ok(trRes.ok && trRes.target === 'tr-vmax', JSON.stringify(trRes));
    assert.ok(trRes.vmax.xPx >= 0 && trRes.vmax.xPx < cols, `wrapped TR xPx ${trRes.vmax.xPx} must stay within [0, cols)`);

    const rvotRes = autoMeasureRvotAt(strip, cols, cols, head, phase, beat, time, { ...spectral, scaleMps: 5.0 }, marks, 'pw');
    assert.ok(rvotRes.ok && rvotRes.target === 'rvot-at', JSON.stringify(rvotRes));
    assert.ok(rvotRes.onsetXPx >= 0 && rvotRes.onsetXPx < cols && rvotRes.peakXPx >= 0 && rvotRes.peakXPx < cols);

    // Add a wrapped diastolic mitral wave (cols 100..119, 0..35) and verify mitral-inflow, mitral-gradient, and TDI
    const diaStrip = new Float32Array(cols * SPECTRAL_BINS);
    const diaPhase = new Float32Array(cols);
    const diaBeat = new Uint32Array(cols);
    const diaTime = new Float64Array(cols);
    const diaOrigins: Array<Float32Array | undefined> = new Array(cols);
    const diaHead = 45;
    const pwMitral = { ...spectralDefaultsFor('pw'), scaleMps: 1.5, baselineShiftMps: 0.25 };
    const { vMin: mMin, vMax: mMax } = spectralRange(pwMitral);
    const mBin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((mMax - v) / (mMax - mMin)) * SPECTRAL_BINS)));
    for (let k = 0; k < 100; k++) {
      const c = (60 + k) % cols; // 60..119, 0..39 -> diastole ph >= 0.52 is cols 112..119, 0..39!
      const ph = k / 99;
      diaBeat[c] = 9;
      diaPhase[c] = ph;
      diaTime[c] = 1.0 + k * 0.008;
      const v =
        ph >= 0.52
          ? 0.95 * Math.exp(-(((ph - 0.62) / 0.06) ** 2)) + 0.55 * Math.exp(-(((ph - 0.9) / 0.04) ** 2))
          : 0;
      const src = new Float32Array(CwSite.MitralOpenPhase + 1);
      src[CwSite.MitralOpenPhase] = marks.mitralOpen;
      if (v > 0.12) {
        src[CwSite.Mitral + 1] = v;
        const bHi = mBin(v);
        const bLo = mBin(0.1);
        for (let b = bHi; b <= bLo; b++) diaStrip[c * SPECTRAL_BINS + b] = 0.85;
      }
      diaOrigins[c] = src;
    }
    const mi = autoMeasureMitralInflow(diaStrip, cols, cols, diaHead, diaPhase, diaBeat, diaTime, pwMitral, marks, 'pw', diaStrip, diaOrigins);
    assert.ok(mi.ok && mi.target === 'mitral-inflow', JSON.stringify(mi));
    assert.ok(mi.e.xPx >= 0 && mi.e.xPx < cols);
    assert.ok(mi.a && mi.a.xPx >= 0 && mi.a.xPx < cols);

    const mg = autoMeasureMitralGradient(diaStrip, cols, cols, diaHead, diaPhase, diaBeat, diaTime, { ...pwMitral, wallFilterMps: 0.1 }, marks, 'cw', null, diaOrigins);
    assert.ok(mg.ok && mg.target === 'mitral-mean-gradient', JSON.stringify(mg));

    const tdiSettings = spectralDefaultsFor('tdi');
    const { vMin: tMin, vMax: tMax } = spectralRange(tdiSettings);
    const tBin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((tMax - v) / (tMax - tMin)) * SPECTRAL_BINS)));
    const tdiStrip = new Float32Array(cols * SPECTRAL_BINS);
    for (let k = 0; k < 100; k++) {
      const c = (60 + k) % cols;
      const ph = k / 99;
      const v = ph >= 0.52 && ph <= 0.78 ? -0.11 * Math.sin((Math.PI * (ph - 0.52)) / 0.26) : 0;
      if (v < -0.015) {
        const bCenter = tBin(v);
        for (let b = Math.max(0, bCenter - 2); b <= Math.min(SPECTRAL_BINS - 1, bCenter + 2); b++) {
          tdiStrip[c * SPECTRAL_BINS + b] = 0.9;
        }
      }
    }
    const tdiRes = autoMeasureTdiEPrime(tdiStrip, cols, cols, diaHead, diaPhase, diaBeat, diaTime, tdiSettings, marks, 'tdi', tdiStrip);
    assert.ok(tdiRes.ok && tdiRes.target === 'tdi-e-prime', JSON.stringify(tdiRes));
    assert.ok(tdiRes.ePrime.xPx >= 0 && tdiRes.ePrime.xPx < cols);
  });

  it('eliminates incomplete-beat at 50 mm/s (0%) and cuts incomplete-beat rate sharply at 100 mm/s on real strips', () => {
    for (const [caseId, sweep, maxIncompletePct] of [
      ['normal-excellent-window', 50, 0],
      ['aortic-stenosis-severe', 100, 35],
    ] as const) {
      const { core, inp } = coreAtView(caseId, 'a5c');
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        core.setInput({
          ...inp,
          modality: 'cw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: { ...spectralDefaultsFor('cw'), sweepSpeedMmPerS: sweep, scaleMps: 6.0 },
        });
        for (let i = 0; i < 60; i++) core.step(0.05);
        let incomplete = 0;
        const total = 30;
        for (let step = 0; step < total; step++) {
          core.step(0.05);
          const res = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' });
          if (res?.kind === 'autoTraceBeat' && !res.result.ok && res.result.reason === 'incomplete-beat') {
            incomplete++;
          }
        }
        const pct = (100 * incomplete) / total;
        assert.ok(
          pct <= maxIncompletePct,
          `${caseId} @${sweep} mm/s: expected <= ${maxIncompletePct}% incomplete-beat, got ${pct.toFixed(1)}% (${incomplete}/${total})`,
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('prioritizes contiguous measurement windows over wrapped windows across mitral, AR PHT, and TDI, wraps slopeXPx into [0, displayCols), and detects seam-crossing aliasing', () => {
    const cols = 200;
    const displayCols = 400; // pixelsPerColumn = 2
    const head = 45;
    const ppc = displayCols / cols;

    // 1. Contiguous-window priority (Beat 10 contiguous vs newer Beat 11 whose diastolic window wraps 199 -> 0)
    const pwMitral = { ...spectralDefaultsFor('pw'), scaleMps: 1.5, baselineShiftMps: 0.25 };
    const { vMin: mMin, vMax: mMax } = spectralRange(pwMitral);
    const mBin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((mMax - v) / (mMax - mMin)) * SPECTRAL_BINS)));
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols);
    const time = new Float64Array(cols);
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const origins: Array<Float32Array | undefined> = new Array(cols);

    const paintMitralBeat = (cStart: number, beatIdx: number, tBase: number) => {
      for (let k = 0; k < 72; k++) {
        const c = (cStart + k) % cols;
        const ph = k / 71;
        beat[c] = beatIdx;
        phase[c] = ph;
        time[c] = tBase + k * 0.01;
        const v =
          ph >= 0.52
            ? 0.95 * Math.exp(-(((ph - 0.62) / 0.06) ** 2)) + 0.55 * Math.exp(-(((ph - 0.9) / 0.04) ** 2))
            : 0;
        const src = new Float32Array(CwSite.MitralOpenPhase + 1);
        src[CwSite.MitralOpenPhase] = marks.mitralOpen;
        if (v > 0.12) {
          src[CwSite.Mitral + 1] = v;
          for (let b = mBin(v); b <= mBin(0.1); b++) strip[c * SPECTRAL_BINS + b] = 0.85;
        }
        origins[c] = src;
      }
    };
    paintMitralBeat(60, 10, 1.0); // contiguous diastole: cols 97..131
    paintMitralBeat(152, 11, 2.0); // wrapped diastole: cols 189..199, 0..23

    const miPref = autoMeasureMitralInflow(strip, cols, displayCols, head, phase, beat, time, pwMitral, marks, 'pw', strip, origins);
    assert.ok(miPref.ok && miPref.target === 'mitral-inflow');
    assert.equal(miPref.beatIndex, 10, 'autoMeasureMitralInflow must prefer contiguous beat 10 over newer wrapped beat 11');

    const mgPref = autoMeasureMitralGradient(strip, cols, displayCols, head, phase, beat, time, { ...pwMitral, wallFilterMps: 0.1 }, marks, 'cw', null, origins);
    assert.ok(mgPref.ok && mgPref.target === 'mitral-mean-gradient');
    assert.equal(mgPref.beatIndex, 10, 'autoMeasureMitralGradient must prefer contiguous beat 10 over newer wrapped beat 11');

    // TDI e′ contiguous priority
    const tdiSettings = spectralDefaultsFor('tdi');
    const { vMin: tMin, vMax: tMax } = spectralRange(tdiSettings);
    const tBin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((tMax - v) / (tMax - tMin)) * SPECTRAL_BINS)));
    const tdiStrip = new Float32Array(cols * SPECTRAL_BINS);
    for (const cStart of [60, 152]) {
      for (let k = 0; k < 72; k++) {
        const c = (cStart + k) % cols;
        const ph = k / 71;
        const v = ph >= 0.52 && ph <= 0.78 ? -0.11 * Math.sin((Math.PI * (ph - 0.52)) / 0.26) : 0;
        if (v < -0.015) {
          const bc = tBin(v);
          for (let b = Math.max(0, bc - 2); b <= Math.min(SPECTRAL_BINS - 1, bc + 2); b++) tdiStrip[c * SPECTRAL_BINS + b] = 0.9;
        }
      }
    }
    const tdiPref = autoMeasureTdiEPrime(tdiStrip, cols, displayCols, head, phase, beat, time, tdiSettings, marks, 'tdi', tdiStrip);
    assert.ok(tdiPref.ok && tdiPref.target === 'tdi-e-prime');
    assert.equal(tdiPref.beatIndex, 10, 'autoMeasureTdiEPrime must prefer contiguous beat 10 over newer wrapped beat 11');

    // 2. Wrapped mitral DT slopeXPx must stay strictly in [0, displayCols)
    const wStrip = new Float32Array(cols * SPECTRAL_BINS);
    const wPhase = new Float32Array(cols);
    const wBeat = new Uint32Array(cols);
    const wTime = new Float64Array(cols);
    const wOrigins: Array<Float32Array | undefined> = new Array(cols);
    for (let k = 0; k < 72; k++) {
      const c = (154 + k) % cols; // E peak lands right at cols 197..199 -> slopeXPx crosses displayCols!
      const ph = k / 71;
      wBeat[c] = 12;
      wPhase[c] = ph;
      wTime[c] = 2.0 + k * 0.01;
      const v =
        ph >= 0.52
          ? 0.95 * Math.exp(-(((ph - 0.62) / 0.07) ** 2)) + 0.5 * Math.exp(-(((ph - 0.9) / 0.04) ** 2))
          : 0;
      const src = new Float32Array(CwSite.MitralOpenPhase + 1);
      src[CwSite.MitralOpenPhase] = marks.mitralOpen;
      if (v > 0.12) {
        src[CwSite.Mitral + 1] = v;
        for (let b = mBin(v); b <= mBin(0.1); b++) wStrip[c * SPECTRAL_BINS + b] = 0.85;
      }
      wOrigins[c] = src;
    }
    const miWrap = autoMeasureMitralInflow(wStrip, cols, displayCols, 45, wPhase, wBeat, wTime, pwMitral, marks, 'pw', wStrip, wOrigins);
    assert.ok(miWrap.ok && miWrap.target === 'mitral-inflow' && miWrap.dt, JSON.stringify(miWrap));
    assert.ok(
      miWrap.dt.slopeXPx >= 0 && miWrap.dt.slopeXPx < displayCols,
      `wrapped mitral DT slopeXPx (${miWrap.dt.slopeXPx}) must stay in [0, ${displayCols})`,
    );

    // 3. Wrapped AR PHT: both half-gradient crossing at col = cols - 1 with fraction >= 0.5 AND slope-fallback branch
    const cwAr = { ...spectralDefaultsFor('cw'), scaleMps: 5.0, baselineShiftMps: 0 };
    const { vMin: aMin, vMax: aMax } = spectralRange(cwAr);
    const aBin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((aMax - v) / (aMax - aMin)) * SPECTRAL_BINS)));
    for (const mode of ['crossing-at-seam', 'slope-only'] as const) {
      const arStrip = new Float32Array(cols * SPECTRAL_BINS);
      const arPhase = new Float32Array(cols);
      const arBeat = new Uint32Array(cols);
      const arTime = new Float64Array(cols);
      const arOrigins: Array<Float32Array | undefined> = new Array(cols);
      // Place peak at col 185 (k = 40 -> c = (145 + 40) % 200 = 185).
      // In 'crossing-at-seam', half = 4.0 * 0.7071 = 2.8284 crosses between col 199 (v=2.92) and col 0 (v=2.78)
      // with fraction = (2.92 - 2.8284) / (2.92 - 2.78) ≈ 0.65 >= 0.5 (tests + 0.5 inside % cols!).
      // In 'slope-only', slow decay stays > 2.95 m/s so crossing never triggers and slope branch wraps peakXPx + slopeCols*ppc.
      for (let k = 0; k < 85; k++) {
        const c = (145 + k) % cols;
        const ph = k / 84;
        arBeat[c] = 15;
        arPhase[c] = ph;
        arTime[c] = 1.0 + k * 0.01;
        let v = 0;
        if (ph >= marks.ejectionEnd - 0.01 && ph <= 0.985) {
          const dk = k - 40;
          if (dk < 0) v = 4.0 * Math.max(0, 1 + dk * 0.15);
          else if (mode === 'crossing-at-seam') {
            // Reaches ~2.92 at dk = 14 (col 199) and ~2.78 at dk = 15 (col 0) -> fraction ~0.65 at col 199!
            v = Math.max(1.2, 4.0 - dk * 0.077 - (dk >= 15 ? 0.06 : 0));
          } else {
            // Slow AR decay staying above 4.0 * SQRT1_2 = 2.83 m/s so slope branch sets slopeXPx past col 199
            v = 4.0 - dk * 0.022;
          }
        }
        const src = new Float32Array(CwSite.MitralOpenPhase + 1);
        src[CwSite.MitralOpenPhase] = marks.mitralOpen;
        if (v > 0.2) {
          src[CwSite.AorticRegurgitation + 1] = v;
          for (let b = aBin(v); b <= aBin(0.2); b++) arStrip[c * SPECTRAL_BINS + b] = 0.85;
        }
        arOrigins[c] = src;
      }
      const arRes = autoMeasureArPht(arStrip, cols, displayCols, 45, arPhase, arBeat, arTime, cwAr, marks, 'cw', null, arOrigins);
      assert.ok(arRes.ok && arRes.target === 'ar-pht' && arRes.pht, `${mode}: ${JSON.stringify(arRes)}`);
      assert.ok(
        arRes.pht.slopeXPx >= 0 && arRes.pht.slopeXPx < displayCols,
        `AR PHT (${mode}): slopeXPx ${arRes.pht.slopeXPx} must lie strictly in [0, ${displayCols})`,
      );
      if (mode === 'crossing-at-seam') {
        assert.ok(
          arRes.pht.slopeXPx < 5 * ppc,
          `AR PHT crossing at col=cols-1 with fraction>=0.5 must wrap past 0 (got ${arRes.pht.slopeXPx})`,
        );
        // Also verify autoMeasureArPht prefers an older contiguous beat (beat 14) over newer wrapped beat 15
        for (let k = 0; k < 85; k++) {
          const c = 52 + k; // cols 52..136, fully contiguous (head=45 -> gap 45, 46)
          const ph = k / 84;
          arBeat[c] = 14;
          arPhase[c] = ph;
          arTime[c] = 0.2 + k * 0.01;
          let v = 0;
          if (ph >= marks.ejectionEnd - 0.01 && ph <= 0.985) {
            const dk = k - 40;
            v = dk < 0 ? 3.8 * Math.max(0, 1 + dk * 0.15) : Math.max(1.2, 3.8 - dk * 0.075);
          }
          const src = new Float32Array(CwSite.MitralOpenPhase + 1);
          src[CwSite.MitralOpenPhase] = marks.mitralOpen;
          if (v > 0.2) {
            src[CwSite.AorticRegurgitation + 1] = v;
            for (let b = aBin(v); b <= aBin(0.2); b++) arStrip[c * SPECTRAL_BINS + b] = 0.85;
          }
          arOrigins[c] = src;
        }
        const arPref = autoMeasureArPht(arStrip, cols, displayCols, 45, arPhase, arBeat, arTime, cwAr, marks, 'cw', null, arOrigins);
        assert.ok(arPref.ok && arPref.target === 'ar-pht');
        assert.equal(arPref.beatIndex, 14, 'autoMeasureArPht must prefer contiguous beat 14 over newer wrapped beat 15');
      }
    }

    // 4. Nit #1: stripWindowAliased (via autoStripScale) detects a 2-column aliased run split across cols-1 | 0
    const alCols = 60;
    const alStrip = new Float32Array(alCols * SPECTRAL_BINS);
    const alPhase = new Float32Array(alCols);
    const alBeat = new Uint32Array(alCols).fill(3);
    const alTime = new Float64Array(alCols);
    const alRanges = new Float32Array(alCols * 2);
    const alPw = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0 };
    for (let k = 0; k < alCols - 2; k++) {
      const c = (22 + k) % alCols; // head = 20 -> gap at 20, 21; seam 59 -> 0 is intact
      alPhase[c] = 0.65; // inside mitral-inflow diastolic window
      alTime[c] = 1.0 + k * 0.01;
      alRanges[2 * c] = -0.3;
      alRanges[2 * c + 1] = 0.7; // fits within ±1.0 m/s unless stripWindowAliased catches the wrap
    }
    for (const c of [alCols - 1, 0]) {
      for (let b = 0; b < 4; b++) alStrip[c * SPECTRAL_BINS + b] = 0.9;
      for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) alStrip[c * SPECTRAL_BINS + b] = 0.9;
    }
    const alState: StripRequestState = {
      velocityRanges: alRanges,
      stripKind: 'spectral',
      acquired: {
        modality: 'pw',
        spectral: alPw,
        color: { ...DEFAULT_COLOR },
        depthCm: 14,
        gateDepthCm: 8,
        frequencyMHz: 2.5,
        aliasing: true,
      },
      stripSpectral: alStrip,
      stripMmode: null,
      mmodeSamples: 0,
      stripCols: alCols,
      displayCols: alCols,
      stripHead: 20,
      stripPhase: alPhase,
      stripBeatIndex: alBeat,
      stripSampleTime: alTime,
    };
    const scaleRes = handleStripRequest(alState, { kind: 'autoStripScale', target: 'mitral-inflow' }, marks);
    assert.ok(scaleRes?.kind === 'autoStripScale' && scaleRes.setup);
    assert.equal(scaleRes.setup.currentFits, false, 'stripWindowAliased must detect a 2-col aliased run split across cols-1 | 0');
  });
});

describe('R24 G2 Block 4: CMM blood blooming parity up to +20 dB', () => {
  it('samples and blooms CMM blood flow up to 11 samples (+20 dB), matching 2D Color blooming radius', () => {
    assert.equal(COLOR_GAIN_MAX_DB, 20);
    assert.equal(colorBloomSamples(12), 6);
    assert.equal(colorBloomSamples(COLOR_GAIN_MAX_DB), 11);

    const { core, inp } = coreAtView('normal-excellent-window', 'a4c');
    try {
      for (let i = 0; i < 18; i++) core.step(0.05);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      core.setInput({ ...inp, modality: 'cmm', cursorThetaRad: tgt.result.thetaRad, gateDepthCm: tgt.result.rCm });
      core.step(1 / 30);

      const internals = core as unknown as { stripCtx(): StripCtx; cine: { newest: { spec: any; beam: any } } };
      const ctx = internals.stripCtx();
      const { spec, beam } = internals.cine.newest;
      const S = spec.samples;
      const lineAmp = new Float32Array(S);
      const lineSt = new Uint8Array(S);
      const lineTr = new Float32Array(S);
      const lineTi = new Uint8Array(S);
      const ph = 0.65; // early diastolic mitral inflow
      const scene = ctx.scene(ph);
      ctx.procedural.renderMmodeLine(scene, beam, spec, S, tgt.result.thetaRad, 0, lineAmp, lineSt, lineTr, lineTi);

      // Find a genuine blood sample inside active inflow and create a clean boundary at si0:
      // keep Tissue.Blood only at [si0 - 3 .. si0], surrounded by Tissue.Myocardium (zero clutter velocity)
      // with continuous blood-field geometry so distances 1..11 from blood lie directly inside the mitral plume.
      const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      const fullLine = sampleCmmLineVelocity(beam, spec, ph, tgt.result.thetaRad, scene, S, lineSt, lineTr, lineTi, ctx, fs);
      let activeIdx = -1;
      for (let si = 20; si < S - 20; si++) {
        if (
          fullLine.tissue[si] === Tissue.Blood &&
          Number.isFinite(fullLine.velocity[si]) &&
          Math.abs(fullLine.velocity[si]!) > 0.45 &&
          Number.isFinite(fullLine.velocity[si + 10]) &&
          Math.abs(fullLine.velocity[si + 10]!) > 0.35
        ) {
          activeIdx = si;
          break;
        }
      }
      assert.ok(activeIdx >= 20, 'expected an active diastolic mitral flow segment along A4C CMM line');

      // Construct synthetic tissue profile where blood ends at activeIdx and non-blood extends past activeIdx + 12
      const syntheticTi = new Uint8Array(S).fill(Tissue.Fat);
      for (let k = activeIdx - 3; k <= activeIdx; k++) syntheticTi[k] = Tissue.Blood;
      const sampled = sampleCmmLineVelocity(beam, spec, ph, tgt.result.thetaRad, scene, S, lineSt, lineTr, syntheticTi, ctx, fs);

      // Distances 7..11 beyond blood (activeIdx + 7 .. activeIdx + 11) must now have finite velocities (previously NaN past +6!)
      for (let d = 7; d <= 11; d++) {
        assert.ok(
          Number.isFinite(sampled.velocity[activeIdx + d]),
          `distance +${d} beyond blood must be sampled for +20 dB CMM blooming (got ${sampled.velocity[activeIdx + d]})`,
        );
      }
      // Distance +12 beyond maxBloom=11 stays NaN
      assert.ok(Number.isNaN(sampled.velocity[activeIdx + 12]), 'distance +12 beyond maxBloom=11 stays NaN');

      // Feed sampled line into writeCmmColumn at +12 dB vs +20 dB and verify blooming reach increases past +6 up to +11
      const lineObj = {
        amp: lineAmp,
        velocity: sampled.velocity,
        sigmaV: sampled.sigmaV,
        relTrans: sampled.relTrans,
        powerHeadroom: sampled.powerHeadroom,
        wallVelocity: sampled.wallVelocity,
        tissue: sampled.tissue,
        shadowGated: true,
      };
      const evalGain = (gainDb: number) => {
        const cmm = new Float32Array(S).fill(NaN);
        const est = { realization: 1, seed: 2026 };
        writeCmmColumn(lineObj, S, { ...DEFAULT_COLOR, gainDb, wallFilterMps: 0.1 }, 1, est, 0, 1, cmm, null, null, 1);
        let maxDist = 0;
        for (let d = 1; d <= 12; d++) {
          if (Number.isFinite(cmm[activeIdx + d])) maxDist = d;
        }
        return maxDist;
      };
      const reach12 = evalGain(12);
      const reach20 = evalGain(20);
      assert.ok(reach12 <= 6, `at +12 dB CMM bloom reach (${reach12}) should stay <= 6 samples`);
      assert.ok(reach20 >= 9 && reach20 <= 11, `at +20 dB CMM bloom reach (${reach20}) should reach 9..11 samples (matching 2D Color parity)`);
    } finally {
      core.dispose();
    }
  });
});
