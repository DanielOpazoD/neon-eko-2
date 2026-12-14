import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { makeAfTestCase, makeDifficultWindowTestCase } from '@/cases/testFixtures';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { binsToTrace, columnSource, MmodeLineCache } from '@/simulator/core/mmodeStrip';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { StripCtx, StripEngine } from '@/simulator/core/stripEngine';
import { computeDopplerAudioFrame } from '@/simulator/doppler/audio/dopplerAudioModel';
import {
  colorDepthSnrFactor,
  DEFAULT_COLOR,
  DOPPLER_SHADOW_TRANSMISSION,
  type ColorSettings,
} from '@/simulator/doppler/color/colorDoppler';
import { colorSpectralWidthMps } from '@/simulator/doppler/color/kasaiEstimator';
import { buildFlowParams } from '@/simulator/doppler/flow-primitives/flowField';
import {
  conventionalPropagation,
  flowPropagationCmps,
  INFLOW_CORE_CM,
  inflowAxial,
} from '@/simulator/doppler/flow-primitives/jetProfiles';
import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import {
  accumulateSpectrum,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { attenuationFrequencyMHz, softTissueTransmission } from '@/simulator/renderer/acoustic/acoustics';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { spectralPrfStatusText } from '@/ui/console/DopplerTab';
import { captureStepPrompt } from '@/ui/display/measurementPreview';
import { detectSpectralAliasing } from './autoTrace';
import { writeCmmColumn } from './cmmColumn';
import { sampleCmmLineVelocity } from './cmmVelocitySampler';
import { handleStripRequest, type StripRequestState } from './stripRequestHandler';

describe('R23 G2 Block 1: shifted-baseline PW & low-scale TDI aliasing detection + audio', () => {
  it('detectSpectralAliasing detects shifted-baseline PW and low-scale TDI wrap while rejecting unidirectional clutter', () => {
    const cols = 12;

    // 1. Shifted LVOT PW (aortic-regurgitation-severe A5C: scale 1.15, shift -0.897 -> [-2.047, +0.253])
    const shiftedPw = { ...spectralDefaultsFor('pw'), scaleMps: 1.15, baselineShiftMps: -0.897 };
    const wrappedPw = new Float32Array(cols * SPECTRAL_BINS);
    const clutterOnlyPw = new Float32Array(cols * SPECTRAL_BINS);
    const unaliasedOnlyPw = new Float32Array(cols * SPECTRAL_BINS);
    for (let c = 2; c <= 6; c++) {
      for (let b = 0; b < 4; b++) {
        wrappedPw[c * SPECTRAL_BINS + b] = 0.85;
        clutterOnlyPw[c * SPECTRAL_BINS + b] = 0.85;
      }
      for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) {
        wrappedPw[c * SPECTRAL_BINS + b] = 0.85;
        unaliasedOnlyPw[c * SPECTRAL_BINS + b] = 0.85;
      }
    }
    assert.equal(detectSpectralAliasing(wrappedPw, cols, 0, cols - 1, shiftedPw), true);
    assert.equal(detectSpectralAliasing(clutterOnlyPw, cols, 0, cols - 1, shiftedPw), false);
    assert.equal(detectSpectralAliasing(unaliasedOnlyPw, cols, 0, cols - 1, shiftedPw), false);

    // 2. Low-scale TDI (scale <= 0.16 m/s: 0.14 m/s and 0.10 m/s, wall filter 0.01 m/s)
    for (const scaleMps of [0.14, 0.1]) {
      const lowTdi = { ...spectralDefaultsFor('tdi'), scaleMps, baselineShiftMps: 0 };
      assert.equal(
        detectSpectralAliasing(wrappedPw, cols, 0, cols - 1, lowTdi),
        true,
        `low-scale TDI (${scaleMps} m/s) must detect bilateral wrap`,
      );
      assert.equal(
        detectSpectralAliasing(clutterOnlyPw, cols, 0, cols - 1, lowTdi),
        false,
        `low-scale TDI (${scaleMps} m/s) must reject single-side signal`,
      );
    }

    // 3. Same-sign extreme shift ([+0.05, +2.05]) and near-zero edge inside wallFilterMps must stay false
    const sameSignPw = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 1.05 };
    assert.equal(
      detectSpectralAliasing(wrappedPw, cols, 0, cols - 1, sameSignPw),
      false,
      'same-sign extreme shift must not flag bilateral wrap',
    );
    const insideWfPw = {
      ...spectralDefaultsFor('pw'),
      scaleMps: 1.0,
      baselineShiftMps: -0.94, // [-1.94, +0.06], top edge (+0.06) < wallFilterMps (0.08)
      wallFilterMps: 0.08,
    };
    assert.equal(
      detectSpectralAliasing(wrappedPw, cols, 0, cols - 1, insideWfPw),
      false,
      'near-zero edge inside wallFilterMps must not flag aliasing',
    );
  });

  it('dopplerAudioModel detects bilateral wrap across near-zero shifted boundaries while keeping clutter/silence at 0', () => {
    const f0 = 2.5e6;
    const normCol = (samples: { v: number; weight: number; dispersion: number }[], s: ReturnType<typeof spectralDefaultsFor>) => {
      const col = new Float32Array(SPECTRAL_BINS);
      accumulateSpectrum(samples, s, true, col);
      let mx = 0;
      for (let i = 0; i < SPECTRAL_BINS; i++) mx = Math.max(mx, col[i]!);
      for (let i = 0; i < SPECTRAL_BINS; i++) col[i] = col[i]! / Math.max(1e-6, mx);
      return col;
    };

    // Shifted mitral PW [-0.13, +1.07]: near-zero boundary is -0.13 (< edgeFloor 0.20), above wf*0.85 (0.068)
    const sMitral = { ...spectralDefaultsFor('pw'), scaleMps: 0.6, baselineShiftMps: 0.47 };
    const rMitral = spectralRange(sMitral);
    const wrappedMitral = normCol(
      [
        { v: 1.04, weight: 1, dispersion: 0.04 },
        { v: -0.11, weight: 1, dispersion: 0.04 },
      ],
      sMitral,
    );
    const clutterMitral = normCol([{ v: -0.11, weight: 1, dispersion: 0.03 }], sMitral);

    // Shifted LVOT PW [-1.51, +0.19]: near-zero boundary is +0.19 (< edgeFloor 0.20)
    const sLvot = { ...spectralDefaultsFor('pw'), scaleMps: 0.85, baselineShiftMps: -0.66 };
    const rLvot = spectralRange(sLvot);
    const wrappedLvot = normCol(
      [
        { v: -1.46, weight: 1, dispersion: 0.04 },
        { v: 0.14, weight: 1, dispersion: 0.04 },
      ],
      sLvot,
    );
    const clutterLvot = normCol([{ v: 0.14, weight: 1, dispersion: 0.03 }], sLvot);

    for (const signalPower of [1, 0.25]) {
      const frMitral = computeDopplerAudioFrame(wrappedMitral, rMitral.vMin, rMitral.vMax, f0, {
        aliasing: true,
        prfHz: 3900,
        wallFilterMps: sMitral.wallFilterMps,
        signalPower,
      });
      assert.ok(
        frMitral.aliasingIntensity > 0.2,
        `shifted mitral bilateral wrap at signalPower=${signalPower} must detect aliasing, got ${frMitral.aliasingIntensity}`,
      );
      const frMitralClutter = computeDopplerAudioFrame(clutterMitral, rMitral.vMin, rMitral.vMax, f0, {
        aliasing: true,
        prfHz: 3900,
        wallFilterMps: sMitral.wallFilterMps,
        signalPower,
      });
      assert.equal(frMitralClutter.aliasingIntensity, 0, 'unidirectional near-zero mitral clutter must stay 0');

      const frLvot = computeDopplerAudioFrame(wrappedLvot, rLvot.vMin, rLvot.vMax, f0, {
        aliasing: true,
        prfHz: 5500,
        wallFilterMps: sLvot.wallFilterMps,
        signalPower,
      });
      assert.ok(
        frLvot.aliasingIntensity > 0.2,
        `shifted LVOT bilateral wrap at signalPower=${signalPower} must detect aliasing, got ${frLvot.aliasingIntensity}`,
      );
      const frLvotClutter = computeDopplerAudioFrame(clutterLvot, rLvot.vMin, rLvot.vMax, f0, {
        aliasing: true,
        prfHz: 5500,
        wallFilterMps: sLvot.wallFilterMps,
        signalPower,
      });
      assert.equal(frLvotClutter.aliasingIntensity, 0, 'unidirectional near-zero LVOT clutter must stay 0');

      // Shifted false-positive guards: unaliased jet + slow opposite flow near 0, and same-sign windows
      const sMs = { ...spectralDefaultsFor('pw'), scaleMps: 1.45, baselineShiftMps: 1.13 }; // [-0.32, +2.58]
      const rMs = spectralRange(sMs);
      const colMsUnaliasedPlusSlow = normCol(
        [
          { v: 2.35, weight: 1, dispersion: 0.04 },
          { v: -0.1, weight: 0.4, dispersion: 0.03 },
        ],
        sMs,
      );
      assert.equal(
        computeDopplerAudioFrame(colMsUnaliasedPlusSlow, rMs.vMin, rMs.vMax, f0, {
          aliasing: true,
          prfHz: 9400,
          wallFilterMps: sMs.wallFilterMps,
          signalPower,
        }).aliasingIntensity,
        0,
        `unaliased +2.35 with slow -0.10 in [-0.32, +2.58] (signalPower=${signalPower}) must stay 0`,
      );

      const sLowShift = { ...spectralDefaultsFor('pw'), scaleMps: 0.5, baselineShiftMps: -0.4 }; // [-0.90, +0.10]
      const rLowShift = spectralRange(sLowShift);
      const colLowUnaliasedPlusClutter = normCol(
        [
          { v: -0.82, weight: 1, dispersion: 0.04 },
          { v: 0.09, weight: 0.4, dispersion: 0.02 },
        ],
        sLowShift,
      );
      assert.equal(
        computeDopplerAudioFrame(colLowUnaliasedPlusClutter, rLowShift.vMin, rLowShift.vMax, f0, {
          aliasing: true,
          prfHz: 3250,
          wallFilterMps: sLowShift.wallFilterMps,
          signalPower,
        }).aliasingIntensity,
        0,
        `unaliased -0.82 with slow +0.09 in [-0.90, +0.10] (signalPower=${signalPower}) must stay 0`,
      );

      const sSameSign = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 1.05 }; // [+0.05, +2.05]
      const rSameSign = spectralRange(sSameSign);
      const colSameSign = normCol(
        [
          { v: 1.95, weight: 1, dispersion: 0.04 },
          { v: 0.12, weight: 0.5, dispersion: 0.03 },
        ],
        sSameSign,
      );
      assert.equal(
        computeDopplerAudioFrame(colSameSign, rSameSign.vMin, rSameSign.vMax, f0, {
          aliasing: true,
          prfHz: 6500,
          wallFilterMps: sSameSign.wallFilterMps,
          signalPower,
        }).aliasingIntensity,
        0,
        `same-sign window [+0.05, +2.05] (signalPower=${signalPower}) must stay 0`,
      );
    }
  });
});

describe('R23 G2 Block 2: HPRF modal range isolation, dead-zone removal, accumulateSpectrum, and autoStripScale hprf:false', () => {
  it('depthLimitedPulsedAcquisition sets hprfActive immediately above unambiguous PRF without dead zone', () => {
    // At 10 cm, gate 0.4 cm, 2.5 MHz: maxScaleMps ≈ 1.01 m/s; at 1.15 m/s prfHz > maxPrfHz even though rGhost < 1.2 cm
    const conv = depthLimitedPulsedAcquisition(10.0, 0.4, 2.5, 1.15, undefined, false);
    const deadZoneHprf = depthLimitedPulsedAcquisition(10.0, 0.4, 2.5, 1.15, undefined, true);
    const standbyHprf = depthLimitedPulsedAcquisition(10.0, 0.4, 2.5, 0.9, undefined, true);

    assert.equal(conv.hprfActive, false);
    assert.ok(deadZoneHprf.prfHz > conv.maxPrfHz + 1e-3);
    assert.equal(deadZoneHprf.hprfActive, true, 'HPRF must report hprfActive=true whenever prfHz > unambiguous maxPrfHz');
    assert.equal(standbyHprf.hprfActive, false, 'HPRF below unambiguous maxScaleMps remains standby');
    assert.deepEqual(standbyHprf.ghostDepthsCm, []);

    // DopplerTab status banner must handle hprfActive=true with ghostDepthsCm=[] without truncated text or "0 gate"
    const deadZoneUnclamped = spectralPrfStatusText(false, deadZoneHprf);
    assert.ok(deadZoneUnclamped && !deadZoneUnclamped.endsWith('a '), `truncated HPRF status: ${deadZoneUnclamped}`);
    assert.match(deadZoneUnclamped, /ambigüedad proximal/);
    const deadZoneClamped = spectralPrfStatusText(true, deadZoneHprf);
    assert.ok(deadZoneClamped && !deadZoneClamped.includes('0 gate'), `bad 0-gate HPRF status: ${deadZoneClamped}`);
    assert.match(deadZoneClamped, /ambigüedad proximal/);
    assert.equal(
      spectralPrfStatusText(false, { maxScaleMps: 2.5, hprfActive: true, ghostDepthsCm: [5.0, 2.5] }),
      'HPRF activo · ambigüedad de rango a 5.0 cm, 2.5 cm',
    );
    assert.equal(
      spectralPrfStatusText(true, { maxScaleMps: 2.16, hprfActive: true, ghostDepthsCm: [5.0] }),
      'HPRF activo · vN máx ±216 cm/s (1 gate fantasma)',
    );
    assert.equal(spectralPrfStatusText(false, standbyHprf), null);
  });

  it('accumulateSpectrum honors s.hprf when computing depth-limited Nyquist scale', () => {
    const samples = [{ v: 1.55, weight: 1, dispersion: 0.04 }];
    const sConv = { ...spectralDefaultsFor('pw'), scaleMps: 2.0, baselineShiftMps: 0, hprf: false };
    const sHprf = { ...sConv, hprf: true };
    const outConv = new Float32Array(SPECTRAL_BINS);
    const outHprf = new Float32Array(SPECTRAL_BINS);
    accumulateSpectrum(samples, sConv, true, outConv, 12.0, 2.5);
    accumulateSpectrum(samples, sHprf, true, outHprf, 12.0, 2.5);

    const peakBin = (arr: Float32Array) => {
      let best = 0;
      for (let b = 1; b < arr.length; b++) if (arr[b]! > arr[best]!) best = b;
      return best;
    };
    assert.ok(peakBin(outConv) > SPECTRAL_BINS / 2, 'conventional deep PW must wrap +1.55 m/s into negative half');
    assert.ok(peakBin(outHprf) < SPECTRAL_BINS / 2, 'HPRF deep PW in accumulateSpectrum must keep +1.55 m/s unaliased');
  });

  it('autoStripScale with hprf:false drops f0 and computes real conventional PW fits instead of HPRF fits', () => {
    const cols = 40;
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols).fill(1);
    const time = new Float64Array(cols);
    const ranges = new Float32Array(cols * 2);
    const marks = {
      ejectionStart: 0.1,
      ejectionEnd: 0.38,
      endSystole: 0.38,
      mitralOpen: 0.45,
      eEnd: 0.78,
      aStart: 0.84,
      aEnd: 0.98,
      hasAWave: true,
    };
    for (let c = 0; c < cols; c++) {
      phase[c] = c / cols;
      time[c] = 1 + c * 0.02;
      ranges[2 * c] = -0.1;
      ranges[2 * c + 1] = 1.8;
    }
    const baseState: StripRequestState = {
      stripKind: 'spectral',
      acquired: {
        modality: 'pw',
        gateDepthCm: 11.5,
        depthCm: 16,
        frequencyMHz: 2.5,
        aliasing: true,
        color: DEFAULT_COLOR,
        spectral: { ...spectralDefaultsFor('pw'), scaleMps: 2.0, hprf: true },
      },
      velocityRanges: ranges,
      stripSpectral: new Float32Array(cols * SPECTRAL_BINS),
      stripMmode: null,
      mmodeSamples: 0,
      stripCols: cols,
      displayCols: cols,
      stripHead: cols - 2,
      stripPhase: phase,
      stripBeatIndex: beat,
      stripSampleTime: time,
    };

    const withHprf = handleStripRequest(baseState, { kind: 'autoStripScale', target: 'mitral-inflow' }, marks);
    const withoutHprf = handleStripRequest(
      baseState,
      { kind: 'autoStripScale', target: 'mitral-inflow', hprf: false },
      marks,
    );
    assert.ok(withHprf?.kind === 'autoStripScale' && withHprf.setup);
    assert.ok(withoutHprf?.kind === 'autoStripScale' && withoutHprf.setup);
    assert.equal(withHprf.setup.frequencyMHz, 2.5);
    assert.ok(
      withoutHprf.setup.frequencyMHz < 2.5,
      `hprf:false at 11.5 cm for 1.8 m/s must drop f0 below 2.5 MHz, got ${withoutHprf.setup.frequencyMHz}`,
    );
    assert.equal(withoutHprf.setup.fits, true);

    // Impossible flow for conventional PW even at 1.5 MHz (3.4 m/s at 11.5 cm): HPRF fits, hprf:false must report fits=false
    const highRanges = new Float32Array(cols * 2);
    for (let c = 0; c < cols; c++) {
      highRanges[2 * c] = -0.1;
      highRanges[2 * c + 1] = 3.4;
    }
    const impossibleHprf = handleStripRequest(
      { ...baseState, velocityRanges: highRanges },
      { kind: 'autoStripScale', target: 'mitral-inflow' },
      marks,
    );
    const impossibleConv = handleStripRequest(
      { ...baseState, velocityRanges: highRanges },
      { kind: 'autoStripScale', target: 'mitral-inflow', hprf: false },
      marks,
    );
    assert.ok(impossibleHprf?.kind === 'autoStripScale' && impossibleHprf.setup);
    assert.ok(impossibleConv?.kind === 'autoStripScale' && impossibleConv.setup);
    assert.equal(impossibleHprf.setup.fits, true);
    assert.equal(impossibleConv.setup.fits, false, 'hprf:false must not falsely claim fits:true for 3.4 m/s at 11.5 cm');
    assert.equal(impossibleConv.setup.frequencyMHz, 1.5);
  });

  it('spectralSampler isolates receivedVelocityRange to primary gate (gi===0) in HPRF on HFrEF A4C mitral PW', () => {
    const c = loadCaseById('hfref-severe-mr');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const inp = baseInput({ probe, modality: '2d', quality: 'low', display: { width: 320, height: 240 } });
    const core = new SimulatorCore(c, inp);
    try {
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
      if (tgt?.kind !== 'autoDopplerTarget' || !tgt.result.ok) return;
      const { thetaRad, rCm } = tgt.result;

      const measurePeakPosRange = (hprf: boolean, scaleMps: number): number => {
        core.setInput({
          ...inp,
          modality: 'pw',
          cursorThetaRad: thetaRad,
          gateDepthCm: rCm,
          spectral: { ...spectralDefaultsFor('pw'), hprf, scaleMps, baselineShiftMps: 0 },
        });
        let lastOut = null;
        for (let i = 0; i < 36; i++) lastOut = core.step(0.05) ?? lastOut;
        if (hprf) assert.equal(lastOut?.strip.hprfActive, true, 'HPRF must be active with ghost gates');
        const ranges = (core as unknown as { strips: { velocityRanges: Float32Array } }).strips.velocityRanges;
        let peak = 0;
        for (let i = 1; i < ranges.length; i += 2) peak = Math.max(peak, ranges[i]!);
        return peak;
      };

      const peakConv = measurePeakPosRange(false, 1.0);
      const peakHprf = measurePeakPosRange(true, 2.4);
      assert.ok(peakConv > 0.75, `expected primary mitral E > 0.75 m/s, got ${peakConv.toFixed(3)}`);
      assert.ok(
        Math.abs(peakHprf - peakConv) / peakConv < 0.12,
        `HPRF ghost gates compressed primary modal range: conv=${peakConv.toFixed(3)} m/s vs hprf=${peakHprf.toFixed(3)} m/s`,
      );
    } finally {
      core.dispose();
    }
  });
});

describe('R23 G2 Block 3: CMM single shadow cut and gainDb > 4 dB inter-column blood smoothing', () => {
  it('cmmVelocitySampler and writeCmmColumn do not double-cut unshadowed deep/high-f0 blood below DOPPLER_SHADOW_TRANSMISSION', () => {
    const c = makeDifficultWindowTestCase();
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const inp = baseInput({
      probe,
      modality: 'cmm',
      quality: 'low',
      settings: { ...baseInput().settings, depthCm: 20, frequencyMHz: 3.5, harmonics: true },
      color: { ...DEFAULT_COLOR, gainDb: 8 },
      display: { width: 256, height: 256 },
    });
    const core = new SimulatorCore(c, inp);
    try {
      for (let i = 0; i < 6; i++) core.step(1 / 30);
      const internals = core as unknown as { stripCtx(): StripCtx; cine: { newest: { spec: any; beam: any } } };
      const ctx = internals.stripCtx();
      const { spec, beam } = internals.cine.newest;
      const S = spec.samples;
      const attenFreq = attenuationFrequencyMHz(3.5, true);
      const lineSt = new Uint8Array(S).fill(0);
      const lineTi = new Uint8Array(S).fill(Tissue.Blood);
      const lineTr = new Float32Array(S);
      // Craft an unshadowed difficult-window transmission (rel = 0.035 >= 0.02) at deep 18 cm, f0=3.5 MHz + harmonics:
      // rel * colorDepthSnrFactor(18, attenFreq) drops below 0.02, yet sample is NOT in acoustic shadow!
      for (let si = 0; si < S; si++) {
        const r = ((si + 0.5) / S) * spec.depthCm;
        const rawRel = r > 15 && r < 18 ? 0.035 : 0.005; // < 0.02 elsewhere -> shadowed
        lineTr[si] = rawRel * softTissueTransmission(r, 3.5, true);
      }
      const deepSnr = colorDepthSnrFactor(16.5, attenFreq);
      assert.ok(0.035 * deepSnr < DOPPLER_SHADOW_TRANSMISSION, 'test precondition: attenuated relTrans < 0.02');

      const sample = sampleCmmLineVelocity(
        beam,
        spec,
        0.6,
        0,
        ctx.scene(0.6),
        S,
        lineSt,
        lineTr,
        lineTi,
        ctx,
        { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 },
      );
      let unshadowedPositive = 0;
      let shadowedZero = 0;
      for (let si = 0; si < S; si++) {
        const r = ((si + 0.5) / S) * spec.depthCm;
        if (r > 15 && r < 18) {
          assert.ok(sample.relTrans[si]! > 0 && sample.relTrans[si]! < DOPPLER_SHADOW_TRANSMISSION);
          unshadowedPositive++;
        } else {
          assert.equal(sample.relTrans[si], 0);
          shadowedZero++;
        }
      }
      assert.ok(unshadowedPositive > 10 && shadowedZero > 10);

      // Verify writeCmmColumn with shadowGated=true keeps attenuated unshadowed blood active across
      // multiple Kasai realizations at high gain (matching 2D Color), while direct unflagged
      // writeCmmColumn still rejects relTrans < DOPPLER_SHADOW_TRANSMISSION.
      const N = 64;
      const cols = 16;
      const weakRel = new Float32Array(N).fill(0.019);
      const vel = new Float32Array(N).fill(0.45);
      const sig = new Float32Array(N).fill(colorSpectralWidthMps(0.45, 0.03, 0, 16));
      const tissue = new Uint8Array(N).fill(Tissue.Blood);
      const cfg: ColorSettings = { ...DEFAULT_COLOR, gainDb: 20, smoothing: 0, persistence: 0 };

      const cmmGated = new Float32Array(N * cols).fill(NaN);
      const cmmRaw = new Float32Array(N * cols).fill(NaN);
      for (let col = 0; col < cols; col++) {
        writeCmmColumn(
          { amp: new Float32Array(0), velocity: vel, sigmaV: sig, relTrans: weakRel, tissue, shadowGated: true },
          N,
          cfg,
          col + 1,
          { realization: 1, seed: 7 },
          col,
          cols,
          cmmGated,
          null,
          null,
        );
        writeCmmColumn(
          { amp: new Float32Array(0), velocity: vel, sigmaV: sig, relTrans: weakRel, tissue },
          N,
          cfg,
          col + 1,
          { realization: 1, seed: 7 },
          col,
          cols,
          cmmRaw,
          null,
          null,
        );
      }
      const countFinite = (arr: Float32Array) => arr.reduce((n, v) => (Number.isFinite(v) ? n + 1 : n), 0);
      assert.ok(
        countFinite(cmmGated) >= 20,
        `shadowGated CMM line must keep attenuated unshadowed blood active, got ${countFinite(cmmGated)}/${N * cols}`,
      );
      assert.equal(countFinite(cmmRaw), 0, 'direct unflagged writeCmmColumn keeps < DOPPLER_SHADOW_TRANSMISSION shadow cut');
    } finally {
      core.dispose();
    }
  });

  it('writeCmmColumn preserves inter-column blood smoothing at gainDb > 4 dB without mixing wall clutter', () => {
    const S = 32;
    const cols = 16;
    const run = (persistence: number, gainDb: number) => {
      const cmm = new Float32Array(S * cols).fill(NaN);
      const cmmVar = new Float32Array(S * cols);
      const cmmPow = new Float32Array(S * cols);
      const color: ColorSettings = { ...DEFAULT_COLOR, gainDb, persistence, smoothing: 0.6 };
      for (let col = 0; col < cols; col++) {
        // Alternate velocity slightly between columns so inter-column persistence measurably smooths column deltas
        const vTarget = col % 2 === 0 ? 0.52 : 0.34;
        const line = {
          amp: new Float32Array(0),
          velocity: new Float32Array(S).fill(vTarget),
          sigmaV: new Float32Array(S).fill(colorSpectralWidthMps(vTarget, 0.03, 0, 8)),
          relTrans: new Float32Array(S).fill(1),
          tissue: new Uint8Array(S).fill(Tissue.Blood),
          shadowGated: true,
        };
        writeCmmColumn(line, S, color, col, { realization: 9, seed: 13 }, col, cols, cmm, cmmVar, cmmPow);
      }
      let diffSum = 0;
      let diffCount = 0;
      let maxPow = 0;
      for (let si = 4; si < S - 4; si++) {
        for (let col = 2; col < cols; col++) {
          const v1 = cmm[si * cols + col]!;
          const v0 = cmm[si * cols + col - 1]!;
          if (Number.isFinite(v1) && Number.isFinite(v0)) {
            diffSum += Math.abs(v1 - v0);
            diffCount++;
          }
          maxPow = Math.max(maxPow, cmmPow[si * cols + col]!);
        }
      }
      return { meanDelta: diffSum / Math.max(1, diffCount), maxPow };
    };

    const raw8 = run(0, 8);
    const smooth8 = run(0.6, 8);
    assert.ok(smooth8.maxPow > 1.1, `gainDb=8 must retain breakthrough power > 1.1, got ${smooth8.maxPow.toFixed(3)}`);
    assert.ok(
      smooth8.meanDelta < raw8.meanDelta * 0.8,
      `gainDb=8 inter-column smoothing must reduce column-to-column delta: smooth=${smooth8.meanDelta.toFixed(4)} vs raw=${raw8.meanDelta.toFixed(4)}`,
    );

    // Clutter exclusion: col 0 is moving myocardium (-0.22 m/s at low WF), col 1 is blood (+0.45 m/s) at gainDb=8.
    // Blood in col 1 must NOT be pulled toward col 0's myocardial clutter velocity.
    const cmmWithClutter = new Float32Array(S * 2).fill(NaN);
    const cmmNoClutter = new Float32Array(S * 2).fill(NaN);
    const powA = new Float32Array(S * 2);
    const powB = new Float32Array(S * 2);
    const cfgLowWf: ColorSettings = { ...DEFAULT_COLOR, gainDb: 8, persistence: 0.6, smoothing: 0.8, wallFilterMps: 0.04 };
    const clutterLine = {
      amp: new Float32Array(0),
      velocity: new Float32Array(S).fill(NaN),
      sigmaV: new Float32Array(S),
      relTrans: new Float32Array(S).fill(1),
      wallVelocity: new Float32Array(S).fill(-0.22),
      tissue: new Uint8Array(S).fill(Tissue.Myocardium),
      shadowGated: true,
    };
    const emptyLine = {
      amp: new Float32Array(0),
      velocity: new Float32Array(S).fill(NaN),
      sigmaV: new Float32Array(S),
      relTrans: new Float32Array(S).fill(0),
      tissue: new Uint8Array(S).fill(Tissue.Fat),
      shadowGated: true,
    };
    const bloodLine = {
      amp: new Float32Array(0),
      velocity: new Float32Array(S).fill(0.45),
      sigmaV: new Float32Array(S).fill(0.02),
      relTrans: new Float32Array(S).fill(1),
      tissue: new Uint8Array(S).fill(Tissue.Blood),
      shadowGated: true,
    };
    writeCmmColumn(clutterLine, S, cfgLowWf, 0, { realization: 3, seed: 5 }, 0, 2, cmmWithClutter, null, powA);
    writeCmmColumn(bloodLine, S, cfgLowWf, 1, { realization: 3, seed: 5 }, 1, 2, cmmWithClutter, null, powA);
    writeCmmColumn(emptyLine, S, cfgLowWf, 0, { realization: 3, seed: 5 }, 0, 2, cmmNoClutter, null, powB);
    writeCmmColumn(bloodLine, S, cfgLowWf, 1, { realization: 3, seed: 5 }, 1, 2, cmmNoClutter, null, powB);
    // Col 0 really had clutter flash, yet col 1 blood is bit-for-bit unaffected by col 0 clutter
    assert.ok(Number.isFinite(cmmWithClutter[16 * 2 + 0]), 'col 0 must carry myocardial clutter flash at low WF');
    for (let si = 4; si < S - 4; si++) {
      assert.equal(cmmWithClutter[si * 2 + 1], cmmNoClutter[si * 2 + 1], `sample ${si} blood mixed with wall clutter`);
    }
  });
});

describe('R23 G2 Block 4: M-mode per-bin versioning (zero AF/free-breathing thrashing) & stripBeatIndex', () => {
  it('MmodeLineCache and binsToTrace incrementally refresh stale bins on tablesVersion change without clearing cache', () => {
    const cache = new MmodeLineCache();
    cache.reset('geom', 128);
    const lineV1 = { amp: new Float32Array([1]), velocity: null };
    for (let b = 0; b < 128; b++) cache.set(b, lineV1, 1);
    assert.equal(cache.filled, 128);
    assert.deepEqual(binsToTrace(cache, [0.1, 0.2], 4, 1), [], 'matching version needs 0 re-traces');

    // tablesVersion advances to 2: cache stays full (no wipe), stale bins in active phases are scheduled up to budget
    const stale = binsToTrace(cache, [0.1, 0.12, 0.14], 3, 2);
    assert.equal(stale.length, 3);
    assert.equal(cache.filled, 128);
    const lineV2 = { amp: new Float32Array([2]), velocity: null };
    for (const b of stale) cache.set(b, lineV2, 2);
    assert.equal(cache.version(stale[0]!), 2);
  });

  it('columnSource eliminates V-1/V sawtooth oscillation when maxTraces < stale.length (M-mode amp & CMM velocity)', () => {
    const v1 = { amp: new Float32Array([100]), velocity: new Float32Array([1.0]) };
    const v2 = { amp: new Float32Array([200]), velocity: new Float32Array([0.6]) };
    const countTransitions = (tags: number[]): number => {
      let changes = 0;
      for (let i = 1; i < tags.length; i++) if (tags[i] !== tags[i - 1]) changes++;
      return changes;
    };

    // Reviewer scenario: bins=256, 12 columns across consecutive bins, maxTraces=4 (and tighter budgets 2, 1)
    for (const maxTraces of [4, 2, 1] as const) {
      const cache = new MmodeLineCache();
      cache.reset('geom', 256);
      for (let b = 0; b < 256; b++) cache.set(b, v1, 1);

      const phases = Array.from({ length: 12 }, (_, i) => (i + 0.5) / 256);
      const toTrace = binsToTrace(cache, phases, maxTraces, 2);
      assert.equal(toTrace.length, maxTraces);
      for (const b of toTrace) cache.set(b, v2, 2);

      const ampTags: number[] = [];
      const velTags: number[] = [];
      for (const ph of phases) {
        const src = columnSource(cache, ph, 64, 2);
        assert.ok(src);
        const amp = src.lo.amp[0]! + (src.hi.amp[0]! - src.lo.amp[0]!) * src.t;
        const nearest = src.t < 0.5 ? src.lo : src.hi;
        const vel = nearest.velocity![0]!;
        assert.ok(amp === 100 || amp === 200, `maxTraces=${maxTraces}: unexpected mixed V1/V2 amp ${amp}`);
        ampTags.push(amp === 200 ? 2 : 1);
        velTags.push(Math.abs(vel - 0.6) < 1e-4 ? 2 : 1);
      }
      assert.ok(
        countTransitions(ampTags) <= 1,
        `maxTraces=${maxTraces}: M-mode amp sawtooth detected [${ampTags.join(',')}]`,
      );
      assert.ok(
        countTransitions(velTags) <= 1,
        `maxTraces=${maxTraces}: CMM velocity sawtooth detected [${velTags.join(',')}]`,
      );
      if (maxTraces >= 2) {
        assert.ok(
          ampTags.every((t) => t === 2) && velTags.every((t) => t === 2),
          `maxTraces=${maxTraces}: expected all 12 columns smoothly in V2, got amp=[${ampTags.join(',')}]`,
        );
      }
    }

    // Even with arbitrarily spaced sparse V2 updates ([0, 3, 6, 9]), columnSource stays 100% V2 (0 sawtooth)
    const sparse = new MmodeLineCache();
    sparse.reset('geom', 256);
    for (let b = 0; b < 256; b++) sparse.set(b, v1, 1);
    for (const b of [0, 3, 6, 9]) sparse.set(b, v2, 2);
    for (let i = 0; i < 12; i++) {
      const src = columnSource(sparse, (i + 0.5) / 256, 64, 2)!;
      assert.equal(src.lo, v2, `sparse col ${i}: lo must be V2`);
      assert.equal(src.hi, v2, `sparse col ${i}: hi must be V2`);
    }

    // Beat-straddling tick (phaseVersions switches 1 -> 2 mid-tick): exact single monotonic V1 -> V2 boundary
    const straddle = new MmodeLineCache();
    straddle.reset('geom', 256);
    for (let b = 0; b < 256; b++) straddle.set(b, v1, 1);
    const straddlePhases = [252.5, 253.5, 254.5, 255.5, 0.5, 1.5, 2.5, 3.5].map((x) => x / 256);
    const straddleVers = [1, 1, 1, 1, 2, 2, 2, 2];
    for (const b of binsToTrace(straddle, straddlePhases, 3, 2, straddleVers)) straddle.set(b, v2, 2);
    const seq = straddlePhases.map((ph, i) => {
      const src = columnSource(straddle, ph, 64, straddleVers[i]!)!;
      return src.lo === v2 && src.hi === v2 ? 2 : src.lo === v1 && src.hi === v1 ? 1 : 0;
    });
    assert.deepEqual(seq, [1, 1, 1, 1, 2, 2, 2, 2], 'beat-straddling tick must keep exact V1 -> V2 boundary');
  });

  it('populates stripBeatIndex and avoids MmodeLineCache thrashing across AF and free-breathing beats at 100 mm/s', () => {
    for (const [label, caseDef, respiration] of [
      ['AF', makeAfTestCase(), 'expiration' as const],
      ['Free-breathing tamponade', loadCaseById('pericardial-effusion-tamponade'), 'free-breathing' as const],
    ] as const) {
      const { heart, thorax } = buildCaseModels(caseDef, REST_PATIENT);
      const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const inp = baseInput({
        probe,
        modality: 'm-mode',
        quality: 'low',
        patient: { position: 'left-lateral', respiration, headElevationDeg: 0 },
        spectral: { ...spectralDefaultsFor('pw'), sweepSpeedMmPerS: 100 },
        display: { width: 200, height: 200 },
      });
      const core = new SimulatorCore(caseDef, inp);
      try {
        const strips = (core as unknown as { strips: StripEngine & { mmode: MmodeLineCache } }).strips;
        // Run across >= 3 beats at 30 Hz (extending if wall-clock traceBudgetMs is throttled by CPU load):
        // MmodeLineCache must grow monotonically without ever wiping on R-waves, and once >= 90% full it must
        // cross at least one further beat boundary with tiny interpolation span (no 129/256 half-cycle jumps).
        let prevTraced = 0;
        let maxDrop = 0;
        let maxSpanAfterFull = 0;
        let stepsAfterFull = 0;
        const beatsWhileWarm = new Set<number>();
        const distinctBeats = new Set<number>();
        let nonZeroBeatCols = 0;
        let writtenCols = 0;
        for (let step = 0; step < 360; step++) {
          core.step(1 / 30);
          const mm = core.mmodeStrip;
          if (!mm) continue;
          if (mm.traced < prevTraced) maxDrop = Math.max(maxDrop, prevTraced - mm.traced);
          prevTraced = mm.traced;
          if (mm.traced >= Math.floor(mm.bins * 0.9)) {
            stepsAfterFull++;
            const newestCol = (mm.head - 1 + mm.cols) % mm.cols;
            maxSpanAfterFull = Math.max(maxSpanAfterFull, mm.span[newestCol]!);
            const curBeat = mm.beatIndex[newestCol]!;
            if (curBeat > 0) beatsWhileWarm.add(curBeat);
          }
          if (step >= 101 && stepsAfterFull >= 15 && beatsWhileWarm.size >= 2) break;
        }
        const mm = core.mmodeStrip!;
        const sampleTimes = (strips as unknown as { stripSampleTime: Float64Array }).stripSampleTime;
        for (let c = 0; c < mm.cols; c++) {
          if (sampleTimes[c]! > 0) {
            writtenCols++;
            const b = mm.beatIndex[c]!;
            distinctBeats.add(b);
            if (b > 0) nonZeroBeatCols++;
          }
        }
        assert.ok(writtenCols >= 100, `${label}: expected >= 100 written M-mode columns, got ${writtenCols}`);
        assert.ok(
          distinctBeats.size >= 2 && nonZeroBeatCols > 0,
          `${label}: stripBeatIndex must advance across beats (distinct=${[...distinctBeats].join(',')}, nonZero=${nonZeroBeatCols})`,
        );
        assert.equal(maxDrop, 0, `${label}: MmodeLineCache.traced must never drop on beat boundaries (maxDrop=${maxDrop})`);
        assert.ok(
          stepsAfterFull >= 15 && beatsWhileWarm.size >= 2,
          `${label}: cache should reach >= 90% full and stay warm across beat boundaries (traced=${mm.traced}/${mm.bins}, stepsAfterFull=${stepsAfterFull}, beatsWhileWarm=${beatsWhileWarm.size})`,
        );
        assert.ok(
          maxSpanAfterFull <= 16,
          `${label}: expected low same-version interpolation span after cache warms up (<= 16 bins, not 129/256), got ${maxSpanAfterFull}`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});

describe('R23 G2 Block 5: CMM-Vp leaflet-tip prompts & short-LV +4 cm isovelocity reach', () => {
  it('uses "puntas de los velos mitrales" in protocol instruction and capture step prompt', () => {
    const spec = getMeasurementSpec('cmm-vp')!;
    assert.match(spec.instruction, /puntas de los velos mitrales/);
    assert.doesNotMatch(spec.instruction, /plano mitral/);
    const prompt0 = captureStepPrompt('tapse', 0, true, true, null, 'cmm-vp');
    assert.match(prompt0, /puntas de los velos mitrales/);
    assert.doesNotMatch(prompt0, /plano mitral/);
  });

  it('preserves >= 0.55 * vTips at +4 cm in short LVs (AS 8.5 cm, PH 8.0 cm) and keeps conventionalPropagation accurate', () => {
    for (const caseId of [
      'aortic-stenosis-severe',
      'pulmonary-hypertension-rv',
      'normal-excellent-window',
      'hfref-severe-mr',
    ] as const) {
      const c = loadCaseById(caseId);
      const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const vpTruth = flowPropagationCmps(c);
      const vpConv = conventionalPropagation(
        tables,
        c.physiology.mapseCm,
        heart.lv.lengthCm,
        flow.mvAreaCm2,
        flow.inflowWaveCmps,
      );
      assert.ok(
        Math.abs(vpConv - vpTruth) / vpTruth < 0.03,
        `${caseId}: conventionalPropagation (${vpConv.toFixed(1)}) drifted from truth (${vpTruth})`,
      );
      // Direct axial factor at +4 cm beyond INFLOW_CORE_CM in a short cavity still >= 0.55
      const ax4 = inflowAxial(INFLOW_CORE_CM + 4, heart.lv.lengthCm - 0.6);
      assert.ok(ax4 >= 0.55, `${caseId}: inflowAxial(+4 cm) = ${ax4.toFixed(3)} < 0.55`);
    }

    // Real A4C CMM cursor velocity ratio at +4 cm in short LVs (aortic-stenosis-severe & pulmonary-hypertension-rv)
    for (const caseId of ['aortic-stenosis-severe', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(caseId);
      const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
      const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const inp = baseInput({ probe, modality: '2d', quality: 'low', display: { width: 480, height: 380 } });
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        const rTips = tgt.result.rCm;
        const theta = tgt.result.thetaRad;
        core.setInput({ ...inp, modality: 'cmm', cursorThetaRad: theta, gateDepthCm: rTips });
        core.step(1 / 30);
        const internals = core as unknown as { stripCtx(): StripCtx; cine: { newest: { spec: any; beam: any } } };
        const ctx = internals.stripCtx();
        const { spec, beam } = internals.cine.newest;
        const S = spec.samples;
        const siTips = Math.max(0, Math.min(S - 1, Math.round((rTips / spec.depthCm) * S - 0.5)));
        const si4 = Math.max(0, Math.min(S - 1, Math.round(((rTips - 4.0) / spec.depthCm) * S - 0.5)));
        const lineAmp = new Float32Array(S);
        const lineSt = new Uint8Array(S);
        const lineTr = new Float32Array(S);
        const lineTi = new Uint8Array(S);
        const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
        const tm = tables.timings;
        const t0 = tm.mitralOpenS;
        const eEnd = Math.min(tables.rrS, t0 + 0.5, tm.hasAWave ? Math.max(tm.aStartS, t0 + tm.eAccelS + 0.05) : Infinity);
        const winEnd = Math.min(tables.rrS, tm.hasAWave ? tm.aStartS + 0.06 : tables.rrS);
        const vTipsSeries: number[] = [];
        const v4Series: number[] = [];
        const ts: number[] = [];
        let vTips = 0;
        let v4 = 0;
        for (let t = t0; t < winEnd; t += 0.004) {
          const ph = t / tables.rrS;
          const scene = ctx.scene(ph);
          ctx.procedural.renderMmodeLine(scene, beam, spec, S, theta, 0, lineAmp, lineSt, lineTr, lineTi);
          const cmm = sampleCmmLineVelocity(beam, spec, ph, theta, scene, S, lineSt, lineTr, lineTi, ctx, fs);
          const vt = Number.isFinite(cmm.velocity[siTips]) ? cmm.velocity[siTips]! : 0;
          const v4c = Number.isFinite(cmm.velocity[si4]) ? cmm.velocity[si4]! : 0;
          if (t <= eEnd) vTips = Math.max(vTips, vt);
          v4 = Math.max(v4, v4c);
          vTipsSeries.push(vt);
          v4Series.push(v4c);
          ts.push(t);
        }
        const iso = 0.5 * vTips;
        let tTips50 = -1;
        let t450 = -1;
        for (let i = 0; i < ts.length; i++) {
          if (tTips50 < 0 && vTipsSeries[i]! >= iso) tTips50 = ts[i]!;
          if (t450 < 0 && v4Series[i]! >= iso) t450 = ts[i]!;
        }
        const measVp = tTips50 >= 0 && t450 > tTips50 ? 4.0 / (t450 - tTips50) : NaN;
        const truthVp = flowPropagationCmps(c);
        assert.ok(
          vTips > 0.45 && v4 / vTips >= 0.53,
          `${caseId}: expected measurable half-E front (v4/vTips >= 0.53) on A4C CMM beam, got ${(v4 / Math.max(1e-6, vTips)).toFixed(3)}`,
        );
        assert.ok(
          Number.isFinite(measVp) && Math.abs(measVp - truthVp) / truthVp < 0.15,
          `${caseId}: measured A4C CMM Vp (${measVp.toFixed(1)} cm/s) should sit within 15% of truth (${truthVp} cm/s)`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
