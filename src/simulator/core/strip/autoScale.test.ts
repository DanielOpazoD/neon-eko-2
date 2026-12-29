import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import {
  PW_HPRF_MAX_SCALE_MPS,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  type SpectralModality,
} from '@/simulator/doppler/spectral/spectrum';
import { receivedVelocityRange, recommendStripScale, scaleForRange } from './autoScale';
import { CwSite } from './outflowQuality';
import { effectiveSpectralSettings, type AcquiredStripCalibration } from './stripCalibration';

function capture(modality: SpectralModality, scaleMps: number, gateDepthCm = 11): AcquiredStripCalibration {
  return {
    modality,
    gateDepthCm,
    depthCm: 16,
    frequencyMHz: 2.5,
    aliasing: modality !== 'cw',
    color: DEFAULT_COLOR,
    spectral: { ...spectralDefaultsFor(modality), scaleMps },
  };
}

test('a stenotic CW jet fits the new acquisition, including with the spectrum inverted', () => {
  const c = capture('cw', 0.5);
  const low = scaleForRange('cw', 4.2, 0.1, c)!;
  const high = scaleForRange('cw', 0.1, 4.2, c)!;
  assert(!low.currentFits && low.fits && high.fits);
  assert.equal(low.scaleMps, high.scaleMps);
  assert.equal(low.baselineShiftMps, -high.baselineShiftMps);
  assert(low.scaleMps - low.baselineShiftMps > 5.1 && low.scaleMps < 4);
  assert(scaleForRange('cw', 1.0, 0.1, capture('cw', 7))!.scaleMps < low.scaleMps);
});

test('PW respects gate depth and frequency, distinguishes an achievable spectrum from an ambiguous one', () => {
  const c = capture('pw', 0.3, 14);
  const s = scaleForRange('pw', 0.1, 1.75, c)!;
  assert(s.frequencyMHz < c.frequencyMHz && !s.currentFits && s.fits);
  const actual = effectiveSpectralSettings({
    ...c,
    frequencyMHz: s.frequencyMHz,
    spectral: { ...c.spectral, ...s },
  });
  assert(actual.scaleMps + actual.baselineShiftMps > 1.75);
  const impossible = scaleForRange('pw', 4.5, 1.8, c)!;
  assert(!impossible.fits && impossible.frequencyMHz === 1.5);
});

test('TDI retains both directions for the annular waves and negligible echoes cannot set the scale', () => {
  const [lo, hi] = receivedVelocityRange([
    { v: -0.085, weight: 1, dispersion: 0 },
    { v: 0.12, weight: 0.5, dispersion: 0 },
    { v: 4, weight: 0.0001, dispersion: 0 },
  ]);
  const s = scaleForRange('tdi', -lo, hi, capture('tdi', 0.4))!;
  assert.equal(s.scaleMps, 0.24);
  assert.equal(s.baselineShiftMps, 0);
  assert.ok(s.fits && s.currentFits);
  const edge = s.scaleMps - 4 * (2 * s.scaleMps / SPECTRAL_BINS);
  assert.ok(-lo < edge && hi < edge);
  const low = scaleForRange('tdi', 0.04, 0.03, capture('tdi', 0.1))!;
  assert.equal(low.scaleMps, 0.16);
  assert.equal(low.baselineShiftMps, 0);
});

test('a small high-velocity contribution does not set the PW modal range, but remains visible to CW', () => {
  const samples = [
    { v: -0.88, weight: 0.95, dispersion: 0.02 },
    { v: -3.5, weight: 0.05, dispersion: 0.5 },
  ];
  assert.deepEqual(receivedVelocityRange(samples, true), [-0.88, 0]);
  assert.deepEqual(receivedVelocityRange(samples), [-3.5, 0]);
});

test('mitral CW requires the incoming envelope to fit even when the opposite return exceeds the screen', () => {
  const phases = new Float32Array(12).fill(0.65);
  const times = Float64Array.from(phases, (_, i) => 1 + 0.01 * i);
  const marks = { mitralOpen: 0.44, ejectionStart: 0.08, ejectionEnd: 0.38, endSystole: 0.38, eEnd: 0.72, aStart: 0.8, aPeak: 0.86, aEnd: 0.99, hasAWave: true };
  const ranges = Float32Array.from({ length: 24 }, (_, i) => i % 2 ? 1.15 : -2.5);
  for (const invert of [false, true]) {
    const c = capture('cw', 0.9);
    c.spectral = { ...c.spectral, invert, baselineShiftMps: invert ? -0.63 : 0.63 };
    const fit = () => recommendStripScale('mitral-mean-gradient', c, ranges, phases, times, marks);
    assert.equal(fit()?.currentFits, true);
    c.spectral = { ...c.spectral, scaleMps: 0.4, baselineShiftMps: 0 };
    assert.equal(fit()?.currentFits, false);
  }
});

test('aortic CW scales the recorded ejection when a strong regurgitant return travels in the opposite direction', () => {
  const phases = Float32Array.from([0.09, 0.12, 0.16, 0.18, 0.2, 0.22, 0.24, 0.28, 0.33, 0.37, 0.6, 0.7]);
  const times = Float64Array.from(phases, (_, i) => 1 + 0.01 * i);
  const marks = { ejectionStart: 0.08, ejectionEnd: 0.38, endSystole: 0.38, mitralOpen: 0.44, eEnd: 0.72, aStart: 0.8, aPeak: 0.86, aEnd: 0.99, hasAWave: true };
  for (const ejectionSide of [0, 1]) {
    const other = 1 - ejectionSide;
    const ranges = Float32Array.from({length: 2 * phases.length}, (_, i) =>
      (i % 2 ? 1 : -1) * (i % 2 === ejectionSide ? 1.72 : 4.8));
    const sites = Array.from(phases, phase => {
      const s = new Float32Array(17);
      if (phase < marks.ejectionEnd) s[CwSite.Aorta + ejectionSide] = 1.68;
      else s[CwSite.AorticRegurgitation + other] = 4.8;
      return s;
    });
    for (const invert of [false,true]) {
      const c = capture('cw',1.25);
      c.spectral = { ...c.spectral, invert, baselineShiftMps: (ejectionSide === 1) !== invert ? 0.975 : -0.975 };
      const fit = () => recommendStripScale('aortic', c, ranges, phases, times, marks, 0, times.length-1, sites);
      assert.equal(fit()?.currentFits, true);
      assert.ok(fit()!.scaleMps < 2);
      c.spectral = { ...c.spectral, scaleMps: 0.5, baselineShiftMps: 0 };
      assert.equal(fit()?.currentFits, false);
      assert.equal(fit()?.fits, true);
    }
    const c = capture('cw', 1.25);
    sites.forEach(s => { s[CwSite.Aorta + other] = s[CwSite.Aorta + ejectionSide]!; });
    assert.equal(recommendStripScale('aortic',c,ranges,phases,times,marks,0,times.length-1,sites)?.currentFits, false);
  }
});

test('PW auto-scale honors HPRF ceiling up to PW_HPRF_MAX_SCALE_MPS without wasting f0 drops or activating ghost gates at low velocity', () => {
  // 1. Deep high-velocity PW (e.g. severe MS at 11 cm, E = 2.0 m/s): HPRF keeps f0=2.5 MHz and fits cleanly,
  //    whereas conventional PW must drop f0 to 1.5 MHz (Rayleigh loss) to reach the same range.
  const convDeep = capture('pw', 1.0, 11);
  const hprfDeep: AcquiredStripCalibration = {
    ...convDeep,
    spectral: { ...convDeep.spectral, hprf: true },
  };
  const sConv = scaleForRange('pw', 0.1, 2.0, convDeep)!;
  const sHprf = scaleForRange('pw', 0.1, 2.0, hprfDeep)!;
  assert.ok(sConv.frequencyMHz < 2.5, `conventional PW at 11 cm should drop f0, got ${sConv.frequencyMHz}`);
  assert.equal(sHprf.frequencyMHz, 2.5, 'HPRF PW at 11 cm should preserve f0=2.5 MHz');
  assert.equal(sHprf.fits, true);
  assert.ok(sHprf.scaleMps + sHprf.baselineShiftMps > 2.0);

  // 2. High-velocity jet above conventional 2.5 m/s slider cap fits under HPRF up to PW_HPRF_MAX_SCALE_MPS (3.2 m/s).
  const hprfMid: AcquiredStripCalibration = {
    ...capture('pw', 1.0, 8.5),
    spectral: { ...spectralDefaultsFor('pw'), scaleMps: 1.0, hprf: true },
  };
  const sHigh = scaleForRange('pw', 2.0, 2.0, hprfMid)!;
  assert.equal(sHigh.fits, true);
  assert.ok(sHigh.scaleMps > 2.5 && sHigh.scaleMps <= PW_HPRF_MAX_SCALE_MPS);
  assert.equal(sHigh.frequencyMHz, 2.5);

  // 3. Jet requiring needed > PW_HPRF_MAX_SCALE_MPS = 3.2 m/s at 8.5 cm (e.g. 4.5 m/s AS jet -> needed=3.202,
  //    or 6.0 m/s -> unachievable): limitAt(2.5) already hits the 3.2 m/s HPRF slider cap, so f0 must NOT drop
  //    to 1.5 MHz for zero scale gain.
  const sCap = scaleForRange('pw', 4.5, 0.1, hprfMid)!;
  assert.equal(sCap.scaleMps, PW_HPRF_MAX_SCALE_MPS);
  assert.equal(
    sCap.frequencyMHz,
    2.5,
    `needed > ${PW_HPRF_MAX_SCALE_MPS} m/s already capped at 2.5 MHz must not drop f0, got ${sCap.frequencyMHz}`,
  );
  assert.equal(sCap.fits, true);

  const sOver = scaleForRange('pw', 6.0, 0.1, hprfMid)!;
  assert.equal(sOver.scaleMps, PW_HPRF_MAX_SCALE_MPS);
  assert.equal(sOver.frequencyMHz, 2.5);
  assert.equal(sOver.fits, false);

  // 4. Low-velocity PW with HPRF enabled stays in single-gate standby (hprfActive=false, 0 ghost gates).
  const hprfLow: AcquiredStripCalibration = {
    ...capture('pw', 1.0, 9),
    spectral: { ...spectralDefaultsFor('pw'), scaleMps: 1.0, hprf: true },
  };
  const sLow = scaleForRange('pw', 0.1, 0.85, hprfLow)!;
  assert.equal(sLow.fits, true);
  assert.equal(sLow.frequencyMHz, 2.5);
  const acqLow = depthLimitedPulsedAcquisition(
    hprfLow.gateDepthCm,
    hprfLow.spectral.gateLengthCm,
    sLow.frequencyMHz,
    sLow.scaleMps,
    undefined,
    true,
  );
  assert.equal(acqLow.hprfActive, false, 'low-velocity HPRF-on PW must stay in single-gate standby');
  assert.deepEqual(acqLow.ghostDepthsCm, []);

  // 5. TDI ignores hprf even if set on spectral settings.
  const tdiWithHprf: AcquiredStripCalibration = {
    ...capture('tdi', 0.2, 10),
    spectral: { ...spectralDefaultsFor('tdi'), scaleMps: 0.2, hprf: true },
  };
  const sTdi = scaleForRange('tdi', 0.12, 0.1, tdiWithHprf)!;
  assert.ok(sTdi.scaleMps <= 0.4);
});

test('AR CW auto-scale sizes strictly to the diastolic regurgitant jet side across polarities despite opposite systolic tails', () => {
  const phases = Float32Array.from([0.38, 0.40, 0.44, 0.50, 0.56, 0.62, 0.68, 0.74, 0.80, 0.86, 0.92, 0.96]);
  const times = Float64Array.from(phases, (_, i) => 1 + 0.02 * i);
  const marks = {
    ejectionStart: 0.08,
    ejectionEnd: 0.38,
    endSystole: 0.38,
    mitralOpen: 0.44,
    eEnd: 0.72,
    aStart: 0.8,
    aPeak: 0.86,
    aEnd: 0.99,
    hasAWave: true,
  };
  // Positive AR jet (+4.1 m/s) plus a strong opposite-side negative systolic tail (-4.8 m/s) at ejectionEnd
  const ranges = Float32Array.from({ length: 2 * phases.length }, (_, idx) => {
    const col = Math.floor(idx / 2);
    const isHigh = idx % 2 === 1;
    if (isHigh) return Math.max(1.2, 4.1 - col * 0.2);
    return col < 3 ? -4.8 : -0.2;
  });
  const sites = Array.from(phases, (_, col) => {
    const s = new Float32Array(17);
    s[CwSite.AorticRegurgitation + 1] = Math.max(1.2, 4.1 - col * 0.2);
    return s;
  });
  for (const invert of [false, true]) {
    const c = capture('cw', 2.95);
    c.spectral = { ...c.spectral, invert, baselineShiftMps: invert ? -2.25 : 2.25 };
    const fit = recommendStripScale('ar-pht', c, ranges, phases, times, marks, 0, times.length - 1, sites)!;
    assert.ok(fit);
    assert.equal(fit.currentFits, true, `invert=${invert}: opposite systolic tail must not invalidate AR fit`);
    assert.equal(fit.fits, true);
    assert.ok(fit.scaleMps <= 3.1, `invert=${invert}: scale should fit +4.1 m/s one-sided (got ${fit.scaleMps})`);
    assert.equal(fit.baselineShiftMps > 0, !invert);
    // Clipped AR jet (e.g. left over from systolic av-vti scale) must report currentFits=false
    c.spectral = { ...c.spectral, scaleMps: 1.25, baselineShiftMps: invert ? 0.95 : -0.95 };
    assert.equal(
      recommendStripScale('ar-pht', c, ranges, phases, times, marks, 0, times.length - 1, sites)?.currentFits,
      false,
    );
  }
});

test('pulsed scaleForRange satisfies fits => currentFits across shifted baselines (±0.78*scale) and depth limits', () => {
  const scenarios: Array<{
    mode: 'pw' | 'tdi';
    depthCm: number;
    hprf?: boolean;
    below: number;
    above: number;
    side?: 'both' | 'above' | 'below';
  }> = [
    // Asymmetric shifted-baseline edge cases where 4-bin interior margin must hold on both sides
    { mode: 'pw', depthCm: 10, below: 0.21, above: 1.45 },
    { mode: 'pw', depthCm: 10, below: 1.45, above: 0.21 },
    { mode: 'pw', depthCm: 12, below: 0.18, above: 1.35 },
    { mode: 'pw', depthCm: 14, below: 0.12, above: 1.55 },
    { mode: 'pw', depthCm: 8.5, hprf: true, below: 4.5, above: 0.1 },
    { mode: 'pw', depthCm: 9, below: 0.05, above: 1.7 },
    { mode: 'pw', depthCm: 9, below: 1.7, above: 0.05 },
    { mode: 'pw', depthCm: 7, below: 0.95, above: 0.95 },
    { mode: 'tdi', depthCm: 10, below: 0.025, above: 0.16 },
    { mode: 'tdi', depthCm: 10, below: 0.16, above: 0.025 },
    { mode: 'tdi', depthCm: 10, below: 0.12, above: 0.11 },
  ];
  for (const sc of scenarios) {
    const base = capture(sc.mode, sc.mode === 'tdi' ? 0.12 : 0.6, sc.depthCm);
    const acq: AcquiredStripCalibration = {
      ...base,
      spectral: { ...base.spectral, ...(sc.hprf ? { hprf: true } : {}) },
    };
    const rec = scaleForRange(sc.mode, sc.below, sc.above, acq, sc.side ?? 'both');
    assert.ok(rec, JSON.stringify(sc));
    if (rec.fits) {
      const applied: AcquiredStripCalibration = {
        ...acq,
        frequencyMHz: rec.frequencyMHz,
        spectral: {
          ...acq.spectral,
          scaleMps: rec.scaleMps,
          baselineShiftMps: rec.baselineShiftMps,
        },
      };
      const recheck = scaleForRange(sc.mode, sc.below, sc.above, applied, sc.side ?? 'both')!;
      assert.equal(
        recheck.currentFits,
        true,
        `fits => currentFits violated for ${JSON.stringify(sc)} -> rec=${JSON.stringify(rec)}`,
      );
    }
  }
});
