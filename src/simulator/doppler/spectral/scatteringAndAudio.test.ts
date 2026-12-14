import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  AUDIO_BANDS,
  AUDIO_MAX_HZ,
  computeDopplerAudioFrame,
  dopplerAudioInput,
  mapAudibleDopplerHz,
} from '../audio/dopplerAudioModel';
import { accumulatePulsedSpectrum, pulsedPacketTiming } from './pulsedIq';
import {
  aliasedDopplerShiftHz,
  clutterFilterPowerResponse,
  depthLimitedPulsedAcquisition,
  rayleighBackscatterGain,
  sampleVolumeWeight,
  transitBroadeningMps,
} from './scatteringModel';
import {
  accumulateSpectrum,
  buildSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
  spectralSpread,
} from './spectrum';

test('Rayleigh backscatter scales strongly with frequency for blood and more gently for myocardium', () => {
  const bloodLow = rayleighBackscatterGain(1.75, false);
  const bloodRef = rayleighBackscatterGain(2.5, false);
  const bloodHigh = rayleighBackscatterGain(3.5, false);
  assert.ok(Math.abs(bloodRef - 1) < 1e-9);
  assert.ok(bloodHigh > bloodRef * 3, `expected ~f0^4 scaling for blood, got ${bloodHigh}`);
  assert.ok(bloodLow < bloodRef * 0.35, `expected low f0 blood drop, got ${bloodLow}`);

  const tissueHigh = rayleighBackscatterGain(3.5, true);
  assert.ok(
    tissueHigh > 1 && tissueHigh < bloodHigh,
    `myocardium frequency slope (${tissueHigh}) should be gentler than Rayleigh blood (${bloodHigh})`,
  );
});

test('sampleVolumeWeight peaks on-axis at transmit focus and tapers laterally and axially', () => {
  const onFocus = sampleVolumeWeight(9, 9, 0, 0, 0, 0.4);
  const offAxis = sampleVolumeWeight(9, 9, 0, 0.25, 0, 0.4);
  const axialEdge = sampleVolumeWeight(9, 9, 0.25, 0, 0, 0.4);
  const farDefocused = sampleVolumeWeight(15, 9, 0, 0, 0, 0.4);

  assert.ok(onFocus > offAxis, 'off-axis sample should have lower two-way beam sensitivity');
  assert.ok(onFocus > axialEdge, 'gate-edge sample should taper axially');
  assert.ok(onFocus > farDefocused, 'defocused far-field sample should have lower focal gain');
});

test('transit-time broadening increases with shorter PW gate in both analytical and I/Q estimators', () => {
  const shortSig = transitBroadeningMps(1.0, 0.1, 8, 9, 2.5, 0.15);
  const longSig = transitBroadeningMps(1.0, 0.1, 8, 9, 2.5, 0.8);
  assert.ok(
    shortSig > longSig * 3,
    `short gate (${shortSig.toFixed(4)}) should broaden much more than long gate (${longSig.toFixed(4)})`,
  );

  const sBase = { ...spectralDefaultsFor('pw'), scaleMps: 1.5 };
  const spreadShort = spectralSpread(
    { v: 0.9, weight: 1, dispersion: 0.02, depthCm: 8, focusCm: 9, gateLengthCm: 0.12, frequencyMHz: 2.5 },
    sBase,
  );
  const spreadLong = spectralSpread(
    { v: 0.9, weight: 1, dispersion: 0.02, depthCm: 8, focusCm: 9, gateLengthCm: 0.8, frequencyMHz: 2.5 },
    sBase,
  );
  assert.ok(spreadShort.up > spreadLong.up, 'short PW gate should widen spectralSpread.up');

  // Verify slow-time I/Q FFT also exhibits wider spectral bandwidth for a short axial gate
  const outShort = new Float32Array(SPECTRAL_BINS);
  const outLong = new Float32Array(SPECTRAL_BINS);
  const sampleBase = { v: 1.0, weight: 1, dispersion: 0.02, vPerp: 0, depthCm: 6 };
  accumulatePulsedSpectrum(
    [{ ...sampleBase, gateLengthCm: 0.1 }],
    { ...sBase, gateLengthCm: 0.1 },
    2.5,
    42,
    0.2,
    outShort,
    6,
    9,
  );
  accumulatePulsedSpectrum(
    [{ ...sampleBase, gateLengthCm: 1.0 }],
    { ...sBase, gateLengthCm: 1.0 },
    2.5,
    42,
    0.2,
    outLong,
    6,
    9,
  );
  const spreadBins = (arr: Float32Array) => {
    let sum = 0,
      mean = 0;
    for (let b = 0; b < arr.length; b++) {
      sum += arr[b]!;
      mean += b * arr[b]!;
    }
    mean /= Math.max(1e-12, sum);
    let v = 0;
    for (let b = 0; b < arr.length; b++) v += arr[b]! * (b - mean) ** 2;
    return Math.sqrt(v / Math.max(1e-12, sum));
  };
  assert.ok(
    spreadBins(outShort) > spreadBins(outLong) * 1.15,
    `short-gate I/Q width (${spreadBins(outShort).toFixed(2)} bins) should exceed long-gate (${spreadBins(outLong).toFixed(2)} bins)`,
  );
});

test('depth-dependent PW PRF ceiling forces aliasing at deep gates while shallow gates stay unaliased', () => {
  const shallow = depthLimitedPulsedAcquisition(5, 0.4, 2.5, 1.5);
  const deep = depthLimitedPulsedAcquisition(14, 0.4, 2.5, 1.5);
  assert.ok(shallow.maxPrfHz > deep.maxPrfHz * 1.8, 'shallow gate must support much higher PRF');
  assert.equal(shallow.depthLimited, false);
  assert.equal(deep.depthLimited, true);
  assert.ok(deep.effectiveScaleMps < 0.9, `expected deep Nyquist < 0.9 m/s, got ${deep.effectiveScaleMps}`);

  // Same +1.25 m/s blood flow sampled with identical requested ±1.5 m/s scale:
  // - Shallow gate (5 cm): unaliased peak in positive upper half (b < SPECTRAL_BINS / 2)
  // - Deep gate (14 cm): depth-capped Nyquist (~0.76 m/s) wraps +1.25 m/s into negative lower half (b > SPECTRAL_BINS / 2)
  const settings = { ...spectralDefaultsFor('pw'), scaleMps: 1.5, baselineShiftMps: 0 };
  const shallowOut = new Float32Array(SPECTRAL_BINS);
  const deepOut = new Float32Array(SPECTRAL_BINS);
  const sample = [{ v: 1.25, weight: 1, dispersion: 0.04, vPerp: 0.05 }];

  accumulatePulsedSpectrum(sample, settings, 2.5, 17, 0.3, shallowOut, 5, 9);
  accumulatePulsedSpectrum(sample, settings, 2.5, 17, 0.3, deepOut, 14, 9);

  const peakBin = (arr: Float32Array) => {
    let best = 0;
    for (let b = 1; b < arr.length; b++) if (arr[b]! > arr[best]!) best = b;
    return best;
  };
  const bShallow = peakBin(shallowOut);
  const bDeep = peakBin(deepOut);
  assert.ok(
    bShallow < SPECTRAL_BINS / 2,
    `shallow 5 cm gate should keep +1.25 m/s in positive half, got bin ${bShallow}`,
  );
  assert.ok(
    bDeep > SPECTRAL_BINS / 2,
    `deep 14 cm gate should alias +1.25 m/s into negative half, got bin ${bDeep}`,
  );

  // Confirm packet timing matches depth-dependent PRF
  const deepTiming = pulsedPacketTiming(1.5, 2.5, SPECTRAL_BINS, 14, 0.4);
  assert.ok(Math.abs(deepTiming.prfHz - deep.prfHz) < 1e-6);
  const wrappedHz = aliasedDopplerShiftHz(1.25, 2.5e6, deep.prfHz, true);
  assert.ok(wrappedHz < 0, `expected aliased Doppler shift < 0 Hz at deep gate, got ${wrappedHz}`);
});

test('clutterFilterPowerResponse enforces stopband below 0.8*wf and smooth -3 dB transition at wf', () => {
  assert.equal(clutterFilterPowerResponse(0.05, 0.1), 0);
  assert.equal(clutterFilterPowerResponse(0.079, 0.1), 0);
  const atCutoff = clutterFilterPowerResponse(0.1, 0.1);
  assert.ok(Math.abs(atCutoff - 0.5) < 1e-6, `expected 0.5 (-3 dB) at cutoff, got ${atCutoff}`);
  const passband = clutterFilterPowerResponse(0.25, 0.1);
  assert.ok(passband > 0.95, `expected near-unity passband, got ${passband}`);
});

test('Doppler audio filterbank separates stereo direction, tracks aliased PW Nyquist, and detects turbulence & clicks', () => {
  const sPw = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0 };
  const { vMin, vMax } = spectralRange(sPw);

  // 1. Narrow laminar positive flow (+0.72 m/s) -> forward (left) channel active, reverse (right) silent
  const colPos = new Float32Array(SPECTRAL_BINS);
  buildSpectralColumn(
    [{ v: 0.72, weight: 1, dispersion: 0.04 }],
    sPw,
    12,
    7,
    true,
    colPos,
    2.5,
    1.0,
    0,
  );
  const prfPw = depthLimitedPulsedAcquisition(8, 0.4, 2.5, 1.0).prfHz;
  const framePos = computeDopplerAudioFrame(colPos, vMin, vMax, 2.5e6, {
    aliasing: true,
    prfHz: prfPw,
    wallFilterMps: sPw.wallFilterMps,
  });
  const sumGain = (bands: { gain: number }[]) => bands.reduce((acc, b) => acc + b.gain, 0);
  assert.equal(framePos.toward.length, AUDIO_BANDS);
  assert.ok(sumGain(framePos.toward) > 0.05, 'positive flow should drive forward audio channel');
  assert.ok(
    sumGain(framePos.away) < sumGain(framePos.toward) * 0.08,
    'positive laminar flow should not bleed into reverse audio channel',
  );
  // Every PW audio filter centre frequency stays bounded by PRF/2
  for (const b of framePos.toward) {
    assert.ok(b.freqHz <= prfPw / 2 + 1, `PW audio freq ${b.freqHz} exceeded Nyquist ${prfPw / 2}`);
  }

  // 2. Aliased PW flow (+1.18 m/s on ±1.0 m/s scale -> wraps to -0.82 m/s near bottom Nyquist edge)
  const colAlias = new Float32Array(SPECTRAL_BINS);
  accumulateSpectrum([{ v: 1.18, weight: 1, dispersion: 0.05 }], sPw, true, colAlias);
  // Normalize column to 0..1 like strip output
  let maxA = 0;
  for (let i = 0; i < SPECTRAL_BINS; i++) maxA = Math.max(maxA, colAlias[i]!);
  for (let i = 0; i < SPECTRAL_BINS; i++) colAlias[i] = colAlias[i]! / Math.max(1e-6, maxA);
  const frameAlias = computeDopplerAudioFrame(colAlias, vMin, vMax, 2.5e6, {
    aliasing: true,
    prfHz: prfPw,
    wallFilterMps: sPw.wallFilterMps,
  });
  assert.ok(
    sumGain(frameAlias.away) > sumGain(frameAlias.toward),
    'aliased positive flow wrapping to negative bins should flip to reverse stereo channel',
  );
  assert.ok(
    frameAlias.aliasingIntensity > 0.25,
    `expected elevated aliasingIntensity near Nyquist fold, got ${frameAlias.aliasingIntensity}`,
  );

  // 3. Turbulent high-velocity CW stenotic jet (-4.5 m/s) -> broad reverse hiss with lower Q than laminar
  const sCw = spectralDefaultsFor('cw');
  const cwRange = spectralRange(sCw);
  const colCw = new Float32Array(SPECTRAL_BINS);
  buildSpectralColumn(
    [{ v: -4.5, weight: 1, dispersion: 0.55 }],
    sCw,
    14,
    7,
    false,
    colCw,
    2.5,
    1.0,
    0,
  );
  const frameCw = computeDopplerAudioFrame(colCw, cwRange.vMin, cwRange.vMax, 2.5e6, {
    aliasing: false,
    wallFilterMps: sCw.wallFilterMps,
  });
  assert.ok(sumGain(frameCw.away) > 0.05, 'negative CW jet should drive reverse channel');
  assert.ok(
    frameCw.turbulence > framePos.turbulence,
    `CW turbulent jet (${frameCw.turbulence.toFixed(2)}) should have higher turbulence than laminar PW (${framePos.turbulence.toFixed(2)})`,
  );
  assert.ok(
    frameCw.away[12]!.q < framePos.toward[12]!.q,
    'turbulent CW jet should widen bandpass filter (lower Q) compared to laminar flow',
  );
  assert.ok(
    mapAudibleDopplerHz(16000) <= AUDIO_MAX_HZ,
    'extreme CW Doppler shifts must compress safely below AUDIO_MAX_HZ',
  );

  // 4. Valve click column triggers broadband transient cue (occupancyClick fallback when clickWeight is omitted)
  const colClick = new Float32Array(SPECTRAL_BINS);
  buildSpectralColumn([], sPw, 15, 7, true, colClick, 2.5, 1.0, 1.0);
  const frameClick = computeDopplerAudioFrame(colClick, vMin, vMax, 2.5e6, {
    aliasing: true,
    prfHz: prfPw,
    wallFilterMps: sPw.wallFilterMps,
  });
  assert.ok(
    frameClick.clickLevel > 0.4,
    `valve click column should produce clickLevel > 0.4, got ${frameClick.clickLevel}`,
  );

  // 5. Physical clickWeight overrides occupancyClick at both full and reduced power (eliminating false turbulent clicks)
  const frameNoPhysicalClick = computeDopplerAudioFrame(colClick, vMin, vMax, 2.5e6, {
    aliasing: true,
    prfHz: prfPw,
    wallFilterMps: sPw.wallFilterMps,
    clickWeight: 0,
  });
  assert.equal(frameNoPhysicalClick.clickLevel, 0, 'clickWeight=0 must suppress occupancyClick on broadband flow');
  const frameReducedClick = computeDopplerAudioFrame(colClick, vMin, vMax, 2.5e6, {
    aliasing: true,
    prfHz: prfPw,
    wallFilterMps: sPw.wallFilterMps,
    signalPower: 0.1,
    clickWeight: 0.5,
  });
  assert.ok(
    Math.abs(frameReducedClick.clickLevel - Math.min(1, 0.5 * 1.4) * Math.sqrt(0.1)) < 1e-9,
    `reduced-power physical clickLevel should scale once by sqrt(signalPower), got ${frameReducedClick.clickLevel}`,
  );
});

test('intra-packet acceleration chirp broadens accelerating PW blood echoes while preserving center velocity', () => {
  const sPw = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0 };
  const steadyOut = new Float32Array(SPECTRAL_BINS);
  const chirpOut = new Float32Array(SPECTRAL_BINS);
  const baseSample = { v: 0.45, weight: 1, dispersion: 0.02, vPerp: 0, depthCm: 8 };

  accumulatePulsedSpectrum([baseSample], sPw, 2.5, 31, 0.25, steadyOut, 8, 9);
  accumulatePulsedSpectrum(
    [{ ...baseSample, accelMps2: 18 }],
    sPw,
    2.5,
    31,
    0.25,
    chirpOut,
    8,
    9,
  );

  const moments = (arr: Float32Array) => {
    let sum = 0;
    let mean = 0;
    for (let b = 0; b < arr.length; b++) {
      sum += arr[b]!;
      mean += b * arr[b]!;
    }
    mean /= Math.max(1e-12, sum);
    let variance = 0;
    for (let b = 0; b < arr.length; b++) variance += arr[b]! * (b - mean) ** 2;
    return { mean, std: Math.sqrt(variance / Math.max(1e-12, sum)) };
  };

  const steady = moments(steadyOut);
  const chirp = moments(chirpOut);
  assert.ok(
    Math.abs(chirp.mean - steady.mean) < 1.2,
    `chirp should preserve center bin (~${steady.mean.toFixed(1)}), got ${chirp.mean.toFixed(1)}`,
  );
  assert.ok(
    chirp.std > steady.std * 1.4,
    `accelerating flow (${chirp.std.toFixed(2)} bins) should broaden noticeably over steady flow (${steady.std.toFixed(2)} bins)`,
  );
});

test('displaySpectrum renders directional valve clicks with authentic polarity asymmetry and smooth clutter taper', () => {
  const sPw = spectralDefaultsFor('pw');
  const mvoDisp = new Float32Array(SPECTRAL_BINS);
  const mvcDisp = new Float32Array(SPECTRAL_BINS);
  const dummyOut = new Float32Array(SPECTRAL_BINS);
  buildSpectralColumn([], sPw, 10, 77, true, dummyOut, 2.5, 0.72, 1.0, mvoDisp, 0.45, +0.95);
  buildSpectralColumn([], sPw, 10, 77, true, dummyOut, 2.5, 0.72, 1.0, mvcDisp, 0.45, -0.95);

  const sumHalf = (arr: Float32Array, topHalf: boolean) => {
    const start = topHalf ? 0 : SPECTRAL_BINS / 2;
    const end = topHalf ? SPECTRAL_BINS / 2 : SPECTRAL_BINS;
    let s = 0;
    for (let b = start; b < end; b++) s += arr[b]!;
    return s;
  };

  assert.ok(
    sumHalf(mvoDisp, true) > sumHalf(mvoDisp, false) * 1.5,
    'positive-polarity MVO click should dominate above baseline',
  );
  assert.ok(
    sumHalf(mvcDisp, false) > sumHalf(mvcDisp, true) * 1.5,
    'negative-polarity MVC click should dominate below baseline',
  );
});

test('HPRF raises deep PW Nyquist ceiling up to 3x and reports physical range-ambiguity ghost gates', () => {
  const conv = depthLimitedPulsedAcquisition(11.0, 0.4, 2.5, 2.4, undefined, false);
  const hprf = depthLimitedPulsedAcquisition(11.0, 0.4, 2.5, 2.4, undefined, true);

  assert.equal(conv.hprfActive, false);
  assert.equal(conv.ghostDepthsCm.length, 0);
  assert.ok(conv.effectiveScaleMps < 1.3, `conventional deep PW should cap below 1.3 m/s, got ${conv.effectiveScaleMps.toFixed(2)}`);

  assert.equal(hprf.hprfActive, true);
  assert.ok(hprf.effectiveScaleMps >= 2.2, `HPRF deep PW should unlock >= 2.2 m/s, got ${hprf.effectiveScaleMps.toFixed(2)}`);
  assert.ok(hprf.ghostDepthsCm.length >= 1, 'HPRF must report at least one shallower ghost gate depth');
  for (const rGhost of hprf.ghostDepthsCm) {
    assert.ok(rGhost >= 1.2 && rGhost < 11.0, `ghost gate depth ${rGhost.toFixed(2)} cm out of physical range`);
  }

  // Enabling HPRF at 9 cm while still on default 1.0 m/s scale keeps single-gate mode until raised,
  // yet immediately unlocks maxScaleMps > 2.5 m/s so the console Escala slider can move above 1.1 m/s.
  const hprfStandby = depthLimitedPulsedAcquisition(9.0, 0.4, 2.5, 1.0, undefined, true);
  assert.equal(hprfStandby.hprfActive, false);
  assert.equal(hprfStandby.ghostDepthsCm.length, 0);
  assert.ok(
    hprfStandby.maxScaleMps > 2.5,
    `HPRF standby at 9 cm must immediately report expanded maxScaleMps > 2.5 m/s, got ${hprfStandby.maxScaleMps.toFixed(2)}`,
  );
});

test('PW audio pitch follows the displayed velocity past PRF/2 on a shifted baseline', () => {
  // the auto-scale's mitral range: scale 0.60 m/s shifted to −0.13..1.07, the PRF that of the 0.60 m/s scale
  const s = { ...spectralDefaultsFor('pw'), scaleMps: 0.6, baselineShiftMps: 0.47 };
  const { vMin, vMax } = spectralRange(s);
  const f0 = 2.5e6;
  const prfHz = (4 * f0 * s.scaleMps) / 1540;
  const pitch = (v: number): number => {
    const col = new Float32Array(SPECTRAL_BINS);
    buildSpectralColumn([{ v, weight: 1, dispersion: 0.04 }], s, 12, 7, true, col, 2.5, 1.0, 0);
    const frame = computeDopplerAudioFrame(col, vMin, vMax, f0, { aliasing: true, prfHz, wallFilterMps: s.wallFilterMps });
    let w = 0, sum = 0;
    for (const b of frame.toward) {
      w += b.gain * b.gain;
      sum += b.gain * b.gain * Math.log(b.freqHz);
    }
    return Math.exp(sum / w);
  };
  // capped at PRF/2 (1948 Hz) the 0.60–0.76 m/s top of the E wave sounded at one pitch, 26 % under 0.75 m/s
  const fd = (2 * f0 * 0.75) / 1540;
  assert.ok(Math.abs(pitch(0.75) / fd - 1) < 0.05, `0.75 m/s heard at ${pitch(0.75).toFixed(0)} Hz, shift ${fd.toFixed(0)} Hz`);
  assert.ok(pitch(0.65) < pitch(0.75), `0.65 m/s at ${pitch(0.65).toFixed(0)} Hz, 0.75 m/s at ${pitch(0.75).toFixed(0)} Hz`);
});

test('PW audio aliasing guard eliminates shifted-baseline false positives while preserving bilateral wrap', () => {
  const f0 = 2.5e6;
  const normCol = (samples: { v: number; weight: number; dispersion: number }[], s: ReturnType<typeof spectralDefaultsFor>) => {
    const col = new Float32Array(SPECTRAL_BINS);
    accumulateSpectrum(samples, s, true, col);
    let mx = 0;
    for (let i = 0; i < SPECTRAL_BINS; i++) mx = Math.max(mx, col[i]!);
    for (let i = 0; i < SPECTRAL_BINS; i++) col[i] = col[i]! / Math.max(1e-6, mx);
    return col;
  };

  // 1. Shifted mitral PW ([-0.13, +1.07]): slow negative clutter near vMin=-0.13 must NOT flag aliasing
  const sMitral = { ...spectralDefaultsFor('pw'), scaleMps: 0.6, baselineShiftMps: 0.47 };
  const rMitral = spectralRange(sMitral);
  const colMitralClutter = normCol([{ v: -0.1, weight: 1, dispersion: 0.03 }], sMitral);
  for (const signalPower of [1, 0.25]) {
    const frame = computeDopplerAudioFrame(colMitralClutter, rMitral.vMin, rMitral.vMax, f0, {
      aliasing: true,
      prfHz: 3900,
      wallFilterMps: sMitral.wallFilterMps,
      signalPower,
    });
    assert.equal(
      frame.aliasingIntensity,
      0,
      `shifted mitral near-zero clutter at signalPower=${signalPower} must yield 0 aliasing, got ${frame.aliasingIntensity}`,
    );
  }

  // 2. Shifted LVOT PW ([-1.51, +0.19]): slow positive flow near vMax=+0.19 must NOT flag aliasing
  const sLvot = { ...spectralDefaultsFor('pw'), scaleMps: 0.85, baselineShiftMps: -0.66 };
  const rLvot = spectralRange(sLvot);
  const colLvotClutter = normCol([{ v: 0.14, weight: 1, dispersion: 0.03 }], sLvot);
  assert.equal(
    computeDopplerAudioFrame(colLvotClutter, rLvot.vMin, rLvot.vMax, f0, {
      aliasing: true,
      prfHz: 5500,
      wallFilterMps: sLvot.wallFilterMps,
    }).aliasingIntensity,
    0,
  );

  // 3. Shifted MS mitral PW ([-0.32, +2.58]): unaliased single-edge peak near +2.45 (no bottom wrap) stays 0
  const sMs = { ...spectralDefaultsFor('pw'), scaleMps: 1.45, baselineShiftMps: 1.13 };
  const rMs = spectralRange(sMs);
  const colMsUnaliased = normCol([{ v: 2.42, weight: 1, dispersion: 0.04 }], sMs);
  assert.equal(
    computeDopplerAudioFrame(colMsUnaliased, rMs.vMin, rMs.vMax, f0, {
      aliasing: true,
      prfHz: 9400,
      wallFilterMps: sMs.wallFilterMps,
    }).aliasingIntensity,
    0,
  );

  // 4. Shifted genuine bilateral wrap ([-0.50, +1.50] with flow hugging both +1.45 and -0.45) detects aliasing
  const sShift = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0.5 };
  const rShift = spectralRange(sShift);
  const colWrapped = normCol(
    [
      { v: 1.45, weight: 1, dispersion: 0.05 },
      { v: -0.45, weight: 1, dispersion: 0.05 },
    ],
    sShift,
  );
  for (const signalPower of [1, 0.25]) {
    const frame = computeDopplerAudioFrame(colWrapped, rShift.vMin, rShift.vMax, f0, {
      aliasing: true,
      prfHz: 6500,
      wallFilterMps: sShift.wallFilterMps,
      signalPower,
    });
    assert.ok(
      frame.aliasingIntensity > 0.25,
      `shifted bilateral wrap at signalPower=${signalPower} must detect aliasing, got ${frame.aliasingIntensity}`,
    );
  }
});

test('Doppler audio excludes thermal noise bins (amp <= noiseCeiling) from turbulence/aliasing while preserving laminar PW Q > 7 and quiet hiss', () => {
  const sPw = spectralDefaultsFor('pw');
  const { vMin, vMax } = spectralRange(sPw);
  const f0 = 2.5e6;
  const prfHz = 4000;

  // 1. Pure thermal noise column (every bin <= 0.12 < noiseCeiling ≈ 0.1228) has zero turbulence/aliasing/click
  //    and identical band gains/Qs across full and reduced transmit power.
  const noiseCol = new Float32Array(SPECTRAL_BINS);
  for (let b = 0; b < SPECTRAL_BINS; b++) noiseCol[b] = 0.07 + 0.045 * ((b * 37) % 11) / 10;
  const fullNoise = computeDopplerAudioFrame(noiseCol, vMin, vMax, f0, {
    aliasing: true,
    prfHz,
    wallFilterMps: sPw.wallFilterMps,
    signalPower: 1,
  });
  const cutNoise = computeDopplerAudioFrame(noiseCol, vMin, vMax, f0, {
    aliasing: true,
    prfHz,
    wallFilterMps: sPw.wallFilterMps,
    signalPower: 0.25,
  });
  assert.equal(fullNoise.turbulence, 0);
  assert.equal(fullNoise.aliasingIntensity, 0);
  assert.equal(fullNoise.clickLevel, 0);
  assert.equal(cutNoise.turbulence, 0);
  assert.equal(cutNoise.aliasingIntensity, 0);
  assert.equal(cutNoise.clickLevel, 0);
  const allNoiseBands = [...fullNoise.toward, ...fullNoise.away];
  const hissGainSum = allNoiseBands.reduce((s, b) => s + b.gain, 0);
  const hissQSum = allNoiseBands.reduce((s, b) => s + b.q, 0);
  assert.ok(hissGainSum > 0.05, `receiver hiss should still deposit into bands, got gain sum ${hissGainSum}`);
  // Silent receiver hiss keeps broadband Q ≈ 4.3 (qSum ≈ 190.92 across 48 bands), avoiding comb-filter ringing
  assert.ok(
    Math.abs(hissQSum - 190.92) < 0.05,
    `silent thermal hiss must keep broadband qSum ≈ 190.92 (no comb resonance), got ${hissQSum.toFixed(2)}`,
  );
  for (const b of allNoiseBands) {
    assert.ok(b.q >= 3.0 && b.q <= 5.0, `silent hiss band Q must stay broadband [3, 5], got ${b.q.toFixed(2)}`);
  }
  for (let i = 0; i < AUDIO_BANDS; i++) {
    assert.ok(Math.abs(fullNoise.toward[i]!.gain - cutNoise.toward[i]!.gain) < 1e-12);
    assert.ok(Math.abs(fullNoise.toward[i]!.q - cutNoise.toward[i]!.q) < 1e-12);
    assert.ok(Math.abs(fullNoise.away[i]!.gain - cutNoise.away[i]!.gain) < 1e-12);
    assert.ok(Math.abs(fullNoise.away[i]!.q - cutNoise.away[i]!.q) < 1e-12);
  }

  // 1b. Weak laminar echo over thermal noise blends tonal flow Q (> 7) on active bands with broadband hiss Q (~4)
  //     on empty bands, and stays continuous as signalPower -> 1.
  const mixedCol = noiseCol.slice();
  for (let b = 60; b <= 66; b++) mixedCol[b] = 0.45 * Math.exp(-0.5 * ((b - 63) / 2.2) ** 2) + 0.1;
  const mixedFull = computeDopplerAudioFrame(mixedCol, vMin, vMax, f0, {
    aliasing: true,
    prfHz,
    wallFilterMps: sPw.wallFilterMps,
    signalPower: 1,
  });
  const mixedNear = computeDopplerAudioFrame(mixedCol, vMin, vMax, f0, {
    aliasing: true,
    prfHz,
    wallFilterMps: sPw.wallFilterMps,
    signalPower: 0.999,
  });
  assert.ok(mixedFull.turbulence < 0.1, `narrow weak laminar echo should stay laminar, got ${mixedFull.turbulence}`);
  assert.equal(mixedFull.aliasingIntensity, 0);
  const loudestMixed = mixedFull.toward.reduce((a, b) => (b.gain > a.gain ? b : a));
  const quietMixed = mixedFull.away[12]!;
  assert.ok(loudestMixed.q > 7.0, `flow-carrying band should stay tonal (Q > 7), got ${loudestMixed.q.toFixed(2)}`);
  assert.ok(quietMixed.q < 5.0, `hiss-only opposite channel band should stay broadband (Q < 5), got ${quietMixed.q.toFixed(2)}`);
  for (let i = 0; i < AUDIO_BANDS; i++) {
    assert.ok(Math.abs(mixedFull.toward[i]!.gain - mixedNear.toward[i]!.gain) < 2e-3);
    assert.ok(Math.abs(mixedFull.toward[i]!.q - mixedNear.toward[i]!.q) < 2e-2);
    assert.ok(Math.abs(mixedFull.away[i]!.gain - mixedNear.away[i]!.gain) < 2e-3);
    assert.ok(Math.abs(mixedFull.away[i]!.q - mixedNear.away[i]!.q) < 2e-2);
  }

  // 2. Real SimulatorCore laminar PW flows (Mitral inflow A4C & LVOT A5C):
  //    laminar flow frames have turbulence < 0.35 and loudest-band Q > 7.0; silent frames have aliasingIntensity === 0.
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  for (const [label, viewId, target] of [
    ['Mitral PW', 'a4c', 'mitral-inflow'],
    ['LVOT PW', 'a5c', 'lvot'],
  ] as const) {
    const ctrl = canonicalControl(getViewTarget(viewId), heart, thorax);
    const inp = {
      ...baseInput(),
      probe: ctrl,
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(c, inp);
    try {
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok, `${label}: target failed`);
      core.setInput({
        ...inp,
        modality: 'pw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: {
          ...spectralDefaultsFor('pw'),
          baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0,
        },
      });
      const flowTurbs: number[] = [];
      const flowQs: number[] = [];
      let silentFrames = 0;
      for (let i = 0; i < 40; i++) {
        const out = core.step(0.05);
        if (!out?.spectrumColumn) continue;
        const peak = Math.max(...out.spectrumColumn);
        const ai = dopplerAudioInput(out);
        const fr = computeDopplerAudioFrame(ai.column, ai.vMin, ai.vMax, ai.f0Hz, ai.opts);
        const loudest = [...fr.toward, ...fr.away].reduce((a, b) => (b.gain > a.gain ? b : a));
        if (peak > 0.35 && (ai.opts.clickWeight ?? 0) < 0.05) {
          flowTurbs.push(fr.turbulence);
          flowQs.push(loudest.q);
        } else if (peak <= 0.123) {
          silentFrames++;
          assert.equal(
            fr.aliasingIntensity,
            0,
            `${label}: silent column must have aliasingIntensity === 0, got ${fr.aliasingIntensity}`,
          );
        }
      }
      assert.ok(flowTurbs.length >= 8, `${label}: expected >= 8 laminar flow frames, got ${flowTurbs.length}`);
      assert.ok(silentFrames >= 4, `${label}: expected >= 4 silent frames, got ${silentFrames}`);
      const avgTurb = flowTurbs.reduce((a, b) => a + b, 0) / flowTurbs.length;
      const avgQ = flowQs.reduce((a, b) => a + b, 0) / flowQs.length;
      assert.ok(avgTurb < 0.35, `${label}: expected laminar turbulence < 0.35, got ${avgTurb.toFixed(3)}`);
      assert.ok(avgQ > 7.0, `${label}: expected laminar Q > 7.0, got ${avgQ.toFixed(2)}`);
    } finally {
      core.dispose();
    }
  }
});
