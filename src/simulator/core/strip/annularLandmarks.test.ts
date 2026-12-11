import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spectralDefaultsFor, spectralRange, SPECTRAL_BINS } from '@/simulator/doppler/spectral/spectrum';
import {
  autoMeasureMitralInflow,
  autoMeasureTapse,
  autoMeasureTdiEPrime,
  autoMeasureRvSPrime,
} from './autoMeasureStrip';
import { denseBandVelocity } from './denseWavePeak';

import { autoMeasureMitralGradient } from './autoMeasureMitralGradient';
import { AR_CONTAMINATES_MITRAL, aorticRegurgitationInMitralGate } from './autoMeasureSpectral';
import { CwSite } from './outflowQuality';

const marks = {
  ejectionStart: 0.08,
  ejectionEnd: 0.42,
  endSystole: 0.49,
  mitralOpen: 0.54,
  eEnd: 0.78,
  aStart: 0.83,
  aEnd: 0.99,
  hasAWave: true,
};
const cols = 220;
const phases = Float32Array.from({ length: cols }, (_, i) => i / cols);
const times = Float64Array.from(phases, (p) => 1 + p);
const beats = new Uint32Array(cols).fill(7);
const bump = (p: number, centre: number, width: number) =>
  Math.exp(-((p - centre) ** 2) / (2 * width ** 2));

test('TDI marks e′ on its dense band and s′ on its edge at their own time, inverted, past a spike and a taller late wave', () => {
  for (const invert of [false, true]) {
    const settings = { ...spectralDefaultsFor('tdi'), invert, baselineShiftMps: 0.012 };
    const { vMax, vMin } = spectralRange(settings),
      bin = (vMax - vMin) / SPECTRAL_BINS;
    const data = new Float32Array(cols * SPECTRAL_BINS),
      display = data.slice();
    for (let c = 0; c < cols; c++) {
      const p = phases[c]!;
      const ridge =
        (0.095 * bump(p, 0.27, 0.043) -
          0.08 * bump(p, 0.65, 0.035) -
          0.16 * bump(p, 0.89, 0.035) +
          (c === 34 ? 0.16 : 0)) *
        (invert ? -1 : 1);
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - (b + 0.5) * bin;
        data[c * SPECTRAL_BINS + b] = bump(v, ridge, 0.009);
        display[c * SPECTRAL_BINS + b] = bump(v, ridge, 0.011);
      }
    }
    const args = [
      data,
      cols,
      cols * 2,
      cols,
      phases,
      beats,
      times,
      settings,
      marks,
      'tdi',
      display,
    ] as const;
    const e = autoMeasureTdiEPrime(...args),
      s = autoMeasureRvSPrime(...args);
    assert(e.ok && e.target === 'tdi-e-prime' && s.ok && s.target === 'rv-s-prime');
    for (const [point, centre, expected] of [
      [e.ePrime, 0.65, -0.08],
      [s.sPrime, 0.27, 0.095],
    ] as const) {
      const c = Math.floor(point.xPx / 2);
      assert(Math.abs(phases[c]! - centre) < 0.012);
      assert.equal(Math.sign(point.velocityMps), Math.sign(expected) * (invert ? -1 : 1));
      if (point === e.ePrime)
        // the tissue velocity itself: its rim, 7 dB down the display's skirt, read 5–14 mm/s above it
        assert(Math.abs(Math.abs(point.velocityMps) - Math.abs(expected)) <= bin, `e′ ${point.velocityMps}`);
      else
        assert(
          Math.abs(point.velocityMps) >= Math.abs(expected) + 0.005 &&
            Math.abs(point.velocityMps) <= Math.abs(expected) + 0.014,
        );
      const b = Math.floor((vMax - point.velocityMps) / bin);
      assert(display[c * SPECTRAL_BINS + b]! > 0.6);
    }
  }
});

test('the dense TDI band reads its brightest bin over three columns, past a broad skirt and without a click', () => {
  const settings = spectralDefaultsFor('tdi');
  const { vMax, vMin } = spectralRange(settings),
    bin = (vMax - vMin) / SPECTRAL_BINS;
  // a low e′ (4 cm/s towards the atrium) whose skirt leans outward: the bright band stays on each column's velocity,
  // and the crest column is read with its two neighbours (3.4 and 3.6 cm/s), not alone
  const columns = [0.034, 0.04, 0.036];
  const signal = new Float32Array((columns.length + 1) * SPECTRAL_BINS);
  for (const [k, v0] of columns.entries())
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = -(vMax - (b + 0.5) * bin);
      signal[k * SPECTRAL_BINS + b] = bump(v, v0, 0.003) + 0.3 * bump(v, v0 + 0.006, 0.006);
    }
  const read = denseBandVelocity(signal, 1, settings, -1);
  assert(Math.abs(-read - (0.034 + 0.04 + 0.036) / 3) <= bin, `band ${read}`);
  // a valve click beside the crest is no tissue velocity: the band is read on the columns left
  signal.fill(1, 2 * SPECTRAL_BINS, 3 * SPECTRAL_BINS);
  const unclicked = denseBandVelocity(signal, 1, settings, -1);
  assert(Math.abs(-unclicked - (0.034 + 0.04) / 2) <= bin, `band ${unclicked}`);
  assert.equal(denseBandVelocity(signal, 3, settings, -1), 0);
});

test('TAPSE marks the same leading edge at its two extrema on one systole', () => {
  const samples = 500,
    depth = 16,
    ed = 12,
    excursion = 1.65;
  const grey = new Uint8ClampedArray(samples * cols);
  const ridge = (p: number) =>
    ed -
    excursion *
      (p < 0.05
        ? 0
        : p < 0.32
          ? 0.5 - 0.5 * Math.cos((Math.PI * (p - 0.05)) / 0.27)
          : p <= 0.45
            ? 1
            : Math.max(0, 1 - (p - 0.45) / 0.25));
  for (let c = 0; c < cols; c++)
    for (let s = 0; s < samples; s++) {
      const z = ((s + 0.5) * depth) / samples;
      grey[s * cols + c] = 25 + 160 * bump(z, ridge(phases[c]!) + 0.09, 0.09) + 170 * bump(z, 12.6, 0.1);
    }
  const r = autoMeasureTapse(
    grey,
    samples,
    cols,
    2 * cols,
    cols,
    depth,
    ed,
    phases,
    times,
    marks,
    'm-mode',
  );
  assert(r.ok && r.target === 'tapse');
  assert(r.ed.xPx < r.es.xPx);
  for (const point of [r.ed, r.es]) {
    const c = Math.floor(point.xPx / 2);
    assert(Math.abs(point.depthCm - ridge(phases[c]!)) < 0.09);
  }
  assert(Math.abs(r.tapseCm - excursion) < 0.09);
});

test('a full lateral hinge cine guides a dim moving M-line but cannot produce TAPSE from stationary echoes', () => {
  const samples = 480, depth = 16, ed = 11.8;
  const hinge = (time: number) => ed - 1.7 * (1 - Math.cos(Math.PI *
    Math.max(0, Math.min(1, (time - 1 - marks.ejectionStart) / (0.35 - marks.ejectionStart))))) / 2;
  const measure = (amplitude: number) => {
    const grey = new Uint8ClampedArray(samples * cols);
    for (let c = 0; c < cols; c++) {
      for (let s = 0; s < samples; s++) {
        const z = (s + 0.5) * depth / samples;
        grey[s * cols + c] = 18 + amplitude * bump(z, hinge(times[c]!) + 0.09, 0.09)
          + 75 * bump(z, ed + 0.5, 0.13);
      }
    }
    return autoMeasureTapse(grey, samples, cols, cols, cols, depth, ed, phases, times, marks, 'm-mode', hinge);
  };
  const moving = measure(32);
  assert(moving.ok && moving.target === 'tapse' && Math.abs(moving.tapseCm - 1.7) < 0.12);
  assert.equal(measure(0).ok, false);
});

test('one rising transmitral wave across atrial onset cannot yield an E/A ratio', () => {
  const settings = spectralDefaultsFor('pw');
  const { vMax, vMin } = spectralRange(settings);
  const signal = new Float32Array(cols * SPECTRAL_BINS);
  for (let c = 0; c < cols; c++) {
    const velocity = 0.88 * bump(phases[c]!, 0.86, 0.082);
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
      signal[c * SPECTRAL_BINS + b] = bump(v, velocity, 0.032);
    }
  }
  const fused = { ...marks, mitralOpen: 0.69, aStart: 0.78, eEnd: 1.12 };
  const result = autoMeasureMitralInflow(
    signal,
    cols,
    cols,
    cols,
    phases,
    beats,
    times,
    settings,
    fused,
    'pw',
    signal,
  );
  assert(!result.ok && result.reason === 'fused-waves');
});

test('mitral PW E/A is withheld while the gate holds an AR jet above a fifth of E on the filling side', () => {
  for (const invert of [false, true]) {
    const settings = { ...spectralDefaultsFor('pw'), invert, baselineShiftMps: invert ? -0.25 : 0.25 };
    const { vMax, vMin } = spectralRange(settings);
    const signal = new Float32Array(cols * SPECTRAL_BINS);
    for (let c = 0; c < cols; c++) {
      const p = phases[c]!;
      const filling = 0.85 * bump(p, 0.62, 0.035) + 0.6 * bump(p, 0.9, 0.03);
      if (filling < 0.05) continue;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
        signal[c * SPECTRAL_BINS + b] = bump(v, invert ? -filling : filling, 0.032);
      }
    }
    // Holodiastolic AR returns recorded in the gate: toward the probe (index 1) like the filling, or away from it.
    const measure = (arMps: number, towardProbe = true, modality: 'pw' | 'cw' = 'pw') => {
      const origins = Array.from(phases, (p) => {
        const source = new Float32Array(CwSite.MitralOpenPhase + 1);
        if (p >= 0.45) source[CwSite.AorticRegurgitation + (towardProbe ? 1 : 0)] = arMps;
        return source;
      });
      return autoMeasureMitralInflow(signal, cols, cols, cols, phases, beats, times, settings, marks, modality,
        signal, origins);
    };
    const clean = measure(0.12);
    assert(clean.ok && clean.target === 'mitral-inflow', JSON.stringify(clean));
    assert(Math.abs(Math.abs(clean.e.velocityMps) - 0.85) < 0.05 && clean.a && clean.dt);
    for (const contaminated of [measure(0.3), measure(0.45)])
      assert(!contaminated.ok && contaminated.reason === 'aortic-regurgitation' &&
        contaminated.message === AR_CONTAMINATES_MITRAL, JSON.stringify(contaminated));
    assert(measure(0.45, false).ok, 'an AR return away from the probe leaves the filling envelope');
    const cw = measure(0.45, true, 'cw');
    assert(cw.ok || cw.reason !== 'aortic-regurgitation', 'CW keeps its own mitral checks');
  }
});

test('the AR tag spoils the mitral gate only above a fifth of E, on the filling side, for 35 ms of the window', () => {
  // 10 ms columns: 35 ms needs 4 of them. E 1.25 m/s puts a fifth at 0.25, exact in Float32.
  const tagged = (from: number, count: number, arMps: number, towardProbe = true) =>
    Array.from({ length: 40 }, (_, c) => {
      const source = new Float32Array(CwSite.MitralOpenPhase + 1);
      if (c >= from && c < from + count) source[CwSite.AorticRegurgitation + (towardProbe ? 1 : 0)] = arMps;
      return source;
    });
  const spoils = (origins: Float32Array[], first = 0, towardProbe = true) =>
    aorticRegurgitationInMitralGate(origins, first, 39, towardProbe, 1.25, 0.01);
  assert(spoils(tagged(10, 4, 0.3)));
  assert(!spoils(tagged(10, 3, 0.3)), 'a 30 ms blip');
  assert(!spoils(tagged(10, 4, 0.25)), 'exactly a fifth of E');
  assert(!spoils(tagged(10, 4, 0.3, false)), 'AR on the other side of the baseline');
  assert(spoils(tagged(10, 4, 0.3, false), 0, false), 'the side follows the filling');
  assert(!spoils(tagged(10, 4, 0.3), 12), 'only columns inside the diastolic window count');
  assert(!spoils([]), 'no origins recorded');
});

test('mitral mean pressure includes quiet diastasis and rejects a missing segment of active flow', () => {
  const settings = { ...spectralDefaultsFor('cw'), scaleMps: 1.5, baselineShiftMps: 0 };
  const {vMax,vMin} = spectralRange(settings);
  const data=new Float32Array(cols*SPECTRAL_BINS);
  const origins=Array.from(phases,phase=>{
    const source=new Float32Array(CwSite.MitralOpenPhase+1);
    source[CwSite.MitralOpenPhase]=0.5;
    if ((phase>=0.5 && phase<0.625) || phase>=0.875) source[CwSite.Mitral+1]=1;
    return source;
  });
  for (let c=0;c<cols;c++) {
    if (!origins[c]![CwSite.Mitral+1]) continue;
    for (let b=0;b<SPECTRAL_BINS;b++) {
      const speed=vMax-(b+0.5)*(vMax-vMin)/SPECTRAL_BINS;
      if(speed>=0.35 && speed<=1) data[c*SPECTRAL_BINS+b]=0.8;
    }
  }
  const read=()=>autoMeasureMitralGradient(data,cols,cols,0,phases,beats,times,settings,marks,'cw',null,origins);
  const measured=read();
  assert(measured.ok);
  assert(Math.abs(measured.meanGradientMmHg-2)<0.12);
  assert(Math.abs(measured.rrS-1)<0.001);
  for (let c=0;c<cols;c++) if(phases[c]!>=0.5) origins[c]![CwSite.Mitral+1]=1;
  const lost=read();
  assert(!lost.ok && lost.reason==='unconfirmed-mitral');
});
