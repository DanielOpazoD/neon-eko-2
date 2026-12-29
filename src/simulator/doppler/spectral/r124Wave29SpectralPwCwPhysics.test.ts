import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { autoTraceSpectralEnvelope } from '@/simulator/core/strip/autoTrace';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { SpectralPacketStream } from './packetStream';
import {
  accumulateContinuousWaveSpectrum, accumulatePulsedSpectrum, activeSamplesFor,
  continuousWavePacketTiming, pulsedPacketTiming,
} from './pulsedIq';
import { cwProjectedVelocity, pulsedCellVolume, sampleVolumeWeight } from './scatteringModel';
import {
  presentSpectralColumn, SPECTRAL_BINS, spectralDefaultsFor, spectralDisplayLevel, spectralRange,
  type SpectralSettings,
} from './spectrum';

const N = SPECTRAL_BINS;
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const sampleRate = (mode: 'pw' | 'cw', s: SpectralSettings) => mode === 'pw'
  ? pulsedPacketTiming(s.scaleMps, 2.5).prfHz
  : continuousWavePacketTiming(s.scaleMps, 2.5, N).fsHz;

function acquireApex(viewId: 'a5c' | 'a3c', focus: 'av-cw' | 'ar-cw' | 'lvot-pw-intercostal', harmonics: boolean) {
  const pw = focus === 'lvot-pw-intercostal';
  const mode = pw ? 'pw' : 'cw';
  const id = pw ? 'normal-excellent-window' : focus === 'av-cw' ? 'aortic-stenosis-severe' : 'aortic-regurgitation-severe';
  const c = loadCaseById(id);
  const base = baseInput({ display: { width: 480, height: 380 } });
  const core = new SimulatorCore(c, base);
  try {
    core.step(0.025, false);
    const aim = core.request({ kind: 'canonicalControl', viewId, focus });
    assert.ok(aim?.kind === 'canonicalControl' && aim.cursorThetaRad != null && aim.gateDepthCm != null);
    const spectral = { ...spectralDefaultsFor(mode), ...spectralDefaultForView(mode, viewId, id) };
    core.setInput({
      ...base, modality: mode, settings: { ...base.settings, harmonics }, spectral,
      probe: aim.control, gateDepthCm: aim.gateDepthCm, cursorThetaRad: aim.cursorThetaRad,
    });
    for (let j = 0; j < 18; j++) core.step(0.1, false);
    const { data, display, head, cols, phase, clickWeights } = core.spectralStrip;
    assert.ok(data && display && head > 300 && head <= cols && clickWeights);
    const measure = () => focus === 'ar-cw'
      ? core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' })
      : core.request({ kind: 'autoTraceBeat', ...(pw ? {} : { outflow: 'aortic' as const }) });
    const result = measure();
    const image = display.slice();
    display.fill(1);
    assert.deepEqual(measure(), result, 'display grain cannot move the quantitative edge');
    return { data, image, spectral, phase, head, result, clickWeights, tables: core.models.tables };
  } finally {
    core.dispose();
  }
}

test('29A · physical gate volume, aperture projections and T₁₁ invariance of both strips', () => {
  assert.equal(pulsedCellVolume(9, 9, 0.8, 1.15, 1.05), 2 * pulsedCellVolume(9, 9, 0.4, 1.15, 1.05));
  assert.ok(Math.abs(cwProjectedVelocity(8, 0, 0, 1, 5, 0) - 8 / Math.hypot(8, 0.35)) < 1e-12);
  for (const focus of ['lvot-pw-intercostal', 'av-cw'] as const) {
    const a = acquireApex('a5c', focus, false);
    const b = acquireApex('a5c', focus, true);
    assert.deepEqual(a.data, b.data);
    assert.deepEqual(a.image, b.image);
    assert.ok(a.clickWeights.some(w => w > 0.01), 'sampled valve transients');
    const { timings, rrS } = a.tables;
    const { vMin, vMax } = spectralRange(a.spectral);
    const meanBand = (col: number, lo: number, hi: number) => {
      const g: number[] = [];
      for (let j = 0; j < N; j++) {
        const speed = (j + 0.5) * (vMax - vMin) / N - vMax;
        if (speed > lo && speed < hi) g.push(spectralDisplayLevel(a.image[col * N + j]!, 0));
      }
      return mean(g);
    };
    const cols = Array.from({ length: a.head }, (_, i) => i);
    const crest = cols.filter(i => {
      const u = (a.phase[i]! * rrS - timings.ejectionStartS) / (timings.ejectionEndS - timings.ejectionStartS);
      return u >= 0.35 && u <= 0.65;
    });
    const band = (lo: number, hi: number) => mean(crest.map(i => meanBand(i, lo, hi)));
    assert.ok(a.result?.kind === 'autoTraceBeat' && a.result.result.ok, JSON.stringify(a.result));
    const { vmaxMps, vtiCm, meanGradientMmHg } = a.result.result;
    if (focus === 'lvot-pw-intercostal') {
      const quiet = cols.filter(i => a.phase[i]! > 0.65 && a.phase[i]! < 0.88);
      const floor = mean(quiet.map(i => meanBand(i, 0.48, 1.1)));
      const window = band(0.3, 0.6), peak = band(0.94, 1.12);
      assert.ok(floor < 0.008 && peak > 0.23 && window < 0.08 * peak, JSON.stringify({ floor, window, peak }));
      assert.ok(vmaxMps > 0.95 && vmaxMps < 1.2 && vtiCm > 19 && vtiCm < 25);
    } else {
      // Require two distinct ridges in the same columns, not any bright pixels inside the jet.
      const inner = band(0.80, 0.97), left = band(0.52, 0.68), right = band(1.12, 1.35);
      const rim = band(3.95, 4.28), outside = band(4.6, 5.2);
      assert.ok(inner > Math.max(left, right) + 0.045 && inner > rim && rim > 0.27 && outside < 0.04,
        JSON.stringify({ inner, left, right, rim, outside }));
      assert.ok(vmaxMps > 4.15 && vmaxMps < 4.55 && vtiCm > 85 && vtiCm < 102 &&
        meanGradientMmHg > 41 && meanGradientMmHg < 54, JSON.stringify({ vmaxMps, vtiCm, meanGradientMmHg }));
    }
  }
});

test('29A · increasing PW gate length admits more velocities in a fixed axial shear field', () => {
  const width = (gate: number) => {
    const s = { ...spectralDefaultsFor('pw'), gateLengthCm: gate };
    const samples = Array.from({ length: 24 }, (_, i) => {
      const dr = ((i + 0.5) / 24 - 0.5) * 1.4 * gate;
      const weight = pulsedCellVolume(9 + dr, 9, gate, 1.15, 1.05) *
        sampleVolumeWeight(9 + dr, 9, dr, 0, 0, gate) / 24;
      return { v: 0.6 + 0.42 * dr, weight, dispersion: 0, gateLengthCm: gate };
    });
    const power = new Float32Array(N);
    accumulatePulsedSpectrum(samples, s, 2.5, 172, 0, power);
    const moment = power.reduce((sum, p, b) => sum + p * (1 - (b + 0.5) * 2 / N - 0.6) ** 2, 0);
    return Math.sqrt(moment / power.reduce((a, b) => a + b, 0));
  };
  assert.ok(width(0.9) > 2 * width(0.3));
});

test('29B · analytical plug, one physical bin and 2% VTI, independent of displayed periodogram', () => {
  for (const mode of ['pw', 'cw'] as const) {
    const v = mode === 'pw' ? 0.8 : -3.8;
    const s = spectralDefaultsFor(mode);
    const input = [{ v, weight: 1, dispersion: 0, gateLengthCm: s.gateLengthCm }];
    const expected = new Float32Array(N);
    const estimate = mode === 'pw' ? accumulatePulsedSpectrum : accumulateContinuousWaveSpectrum;
    estimate(input, s, 2.5, 172, 0, expected);
    const stream = new SpectralPacketStream();
    const count = 128;
    const strip = new Float32Array(N * count);
    const fs = sampleRate(mode, s);
    const resolution = 2 * s.scaleMps / activeSamplesFor(fs, mode);
    for (let j = 0; j < count; j++) {
      const col = expected.slice();
      const time = j * 2 / count;
      const measured = stream.measure(col, mode, s, 2.5, time, 172);
      presentSpectralColumn(col, s, j, 172, 2.5, 1, 0, new Float32Array(N), time, true, 0, 1, 0, 1, 0, 1, { mode, measured });
      strip.set(col, j * N);
    }
    const trace = autoTraceSpectralEnvelope(strip, count, count, s, 0, count - 1, mode === 'pw');
    const { vmaxMps, vtiCm, meanGradientMmHg } = summarizeEnvelope(trace.velocitiesMps, trace.secondsPerColumn);
    const reference = Math.abs(v) * (count - 1) * trace.secondsPerColumn * 100;
    assert.ok(Math.abs(vmaxMps - Math.abs(v)) < resolution, JSON.stringify({ v, vmaxMps, resolution }));
    assert.ok(Math.abs(vtiCm / reference - 1) < 0.02);
    assert.ok(Math.abs(meanGradientMmHg / (4 * v * v) - 1) < 0.02);
  }
});

test('29B · shared samples survive a change of flow and are discarded on a receiver reset', () => {
  for (const mode of ['pw', 'cw'] as const) {
    const s = spectralDefaultsFor(mode);
    const fs = sampleRate(mode, s);
    const length = activeSamplesFor(fs, mode);
    const stream = new SpectralPacketStream();
    const signal = new Float32Array(N).fill(0.12), silence = new Float32Array(N);
    stream.measure(signal, mode, s, 2.5, 0, 19);
    const t = length / (4 * fs);
    const overlap = stream.measure(silence, mode, s, 2.5, t, 19).slice();
    assert.ok(Math.max(...overlap) > 0.01);
    assert.deepEqual(stream.measure(silence, mode, s, 2.5, t, 19), overlap);
    assert.deepEqual(stream.measure(silence, mode, s, 2.5, length / fs, 19), silence);
    stream.measure(signal, mode, s, 2.5, 0, 19);
    stream.reset();
    assert.deepEqual(stream.measure(silence, mode, s, 2.5, t, 19), silence);
  }
});

test('29B/C · complex overlap matches the Hann ambiguity function in time and frequency', () => {
  for (const mode of ['cw', 'pw'] as const) {
    const s = spectralDefaultsFor(mode);
    const fs = sampleRate(mode, s);
    const length = activeSamplesFor(fs, mode), hop = length / 4;
    // Independent reference, including the real active length of the zero-padded PW packet.
    const w = Array.from({ length }, (_, n) => 0.5 - 0.5 * Math.cos(2 * Math.PI * n / length));
    const theory = (m: number, q: number) => {
      let x = 0, y = 0, den = 0;
      for (let j = 0; j < length; j++) {
        const pair = w[j]! * (w[j - m] ?? 0);
        x += pair * Math.cos(2 * Math.PI * q * j / N);
        y -= pair * Math.sin(2 * Math.PI * q * j / N);
        den += w[j]! ** 2;
      }
      return (x * x + y * y) / (den * den);
    };
    const stream = new SpectralPacketStream(), flat = new Float32Array(N).fill(0.12);
    const frames = Array.from({ length: 300 }, (_, j) => stream.measure(flat, mode, s, 2.5, hop * j / fs, 827).slice());
    for (const [lag, q] of [[1, 0], [0, 1], [1, 1], [4, 0]] as const) {
      let x = 0, y = 0, xx = 0, yy = 0, xy = 0, count = 0;
      for (let j = lag; j < frames.length; j++) for (let b = q; b < N; b++) {
        const a = frames[j]![b]!, c = frames[j - lag]![b - q]!;
        x += a; y += c; xx += a * a; yy += c * c; xy += a * c; count++;
      }
      const observed = (count * xy - x * y) / Math.sqrt((count * xx - x * x) * (count * yy - y * y));
      const predicted = theory(lag * hop, q);
      assert.ok(Math.abs(observed - predicted) < 0.028, JSON.stringify({ mode, lag, q, predicted, observed }));
      assert.ok(Math.abs(x / count - flat[0]!) < 0.004, 'unit-mean intensity');
    }
    const display = new Float32Array(N);
    const levels: number[] = [];
    for (const [j, measured] of frames.entries()) {
      presentSpectralColumn(flat.slice(), s, j, 827, 2.5, 1, 0, display, j * hop / fs, true, 0, 1, 0, 1, 0, 1, { mode, measured });
      for (let b = 150; b < 200; b++) levels.push(spectralDisplayLevel(display[b]!, 0));
    }
    const mu = mean(levels), variance = mean(levels.map(x => (x - mu) ** 2));
    assert.ok(mu > 0.4 && mu < 0.8 && variance > 0.01 && variance < 0.03);
    assert.ok(levels.filter(x => x >= 0.99).length < 0.01 * levels.length);
  }
});

test('29C · A3C and A5C AR retain the half-pressure crossing with an obliterated display', () => {
  for (const view of ['a3c', 'a5c'] as const) {
    const { result } = acquireApex(view, 'ar-cw', true);
    assert.ok(result?.kind === 'autoMeasureStrip' && result.result.ok &&
      result.result.target === 'ar-pht' && result.result.pht, JSON.stringify(result));
    assert.ok(Math.abs(result.result.pht.phtMs / 185 - 1) < 0.15);
  }
});

test('29C · CW mitral mean gradient integrates the filling curve independently of the screen', () => {
  const c = loadCaseById('mitral-stenosis-severe');
  const core = new SimulatorCore(c, baseInput());
  try {
    const { heart, thorax } = core.models;
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    core.setInput(baseInput({ probe }));
    core.step(0.05);
    const aim = core.request({ kind: 'autoDopplerTarget', target: 'mitral-cw' });
    assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok, JSON.stringify(aim));
    core.setInput(baseInput({
      probe, modality: 'cw', cursorThetaRad: aim.result.thetaRad, gateDepthCm: aim.result.rCm,
      spectral: { ...spectralDefaultsFor('cw'), scaleMps: 4.5, baselineShiftMps: 1.25 },
    }));
    for (let i = 0; i < 18; i++) core.step(0.1, false);
    const request = { kind: 'autoMeasureStrip', target: 'mitral-mean-gradient' } as const;
    const r = core.request(request);
    assert.ok(r?.kind === 'autoMeasureStrip' && r.result.ok && r.result.target === request.target, JSON.stringify(r));
    assert.ok(r.result.meanGradientMmHg > 8 && r.result.meanGradientMmHg < 13 && r.result.fillingTimeS > 0.25);
    const { display } = core.spectralStrip;
    assert.ok(display);
    display.fill(0);
    assert.deepEqual(core.request(request), r);
  } finally {
    core.dispose();
  }
});

function withDopplerBeat<T>(
  c: ReturnType<typeof loadCaseById>,
  target: 'mitral-inflow' | 'mitral-cw' | 'rvot-pw' | 'av-cw',
  inspect: (core: SimulatorCore, s: SpectralSettings) => T,
): T {
  const modality = target.endsWith('cw') ? 'cw' : 'pw';
  const viewId = target === 'av-cw' ? 'a5c' : target === 'rvot-pw' ? 'psax-av' : 'a4c';
  const spectral = { ...spectralDefaultsFor(modality), ...spectralDefaultForView(modality, viewId, c.id, 'mitral') };
  const core = new SimulatorCore(c, baseInput());
  try {
    const { heart, thorax } = core.models;
    const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
    core.setInput(baseInput({ probe }));
    core.step(0.025, false);
    if (target === 'mitral-inflow') {
      const gate = core.request({ kind: 'autoDopplerTarget', target });
      assert.ok(gate?.kind === 'autoDopplerTarget' && gate.result.ok, JSON.stringify(gate));
      core.setInput(baseInput({ probe, modality, spectral, cursorThetaRad: gate.result.thetaRad, gateDepthCm: gate.result.rCm }));
    } else {
      const aim = core.request({ kind: 'canonicalControl', viewId, focus: target === 'mitral-cw' ? undefined : target });
      assert.ok(aim?.kind === 'canonicalControl');
      const ray = target === 'mitral-cw' ? aim.mitralCw : aim;
      assert.ok(ray && ray.cursorThetaRad != null && ray.gateDepthCm != null);
      core.setInput(baseInput({ probe: ray.control, modality, spectral, cursorThetaRad: ray.cursorThetaRad, gateDepthCm: ray.gateDepthCm }));
    }
    // Only transmitral E/A needs the end of the beat. Skip compositing.
    for (let i = 0; i < (target === 'mitral-inflow' ? 10 : 5); i++) core.step(0.1, false);
    return inspect(core, spectral);
  } finally {
    core.dispose();
  }
}

test('29B · mitral PW distinguishes normal, pseudonormal, slow-relaxation and restrictive E/A', () => {
  const hf = loadCaseById('hfpef-concentric-lvh');
  // HFpEF is pseudonormal in the atlas. Isolate delayed relaxation in a separate fixture.
  const slow = { ...hf, physiology: { ...hf.physiology, ePeakMps: 0.48, aPeakMps: 0.8, ivrtMs: 100, decelerationTimeMs: 230 } };
  for (const c of [loadCaseById('normal-excellent-window'), hf, slow, loadCaseById('hfref-severe-mr')]) {
    withDopplerBeat(c, 'mitral-inflow', (core) => {
      const r = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
      assert.ok(r?.kind === 'autoMeasureStrip' && r.result.ok && r.result.target === 'mitral-inflow' && r.result.a, JSON.stringify(r));
      // The painted STFT has no authority over E, A or the fitted DT.
      const { display } = core.spectralStrip;
      assert.ok(display);
      display.fill(0);
      assert.deepEqual(core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' }), r);
      const ratio = r.result.e.velocityMps / r.result.a.velocityMps;
      const expected = c.physiology.ePeakMps / c.physiology.aPeakMps;
      assert.ok(Math.abs(ratio / expected - 1) < 0.16, JSON.stringify({ id: c.id, ratio, expected }));
      assert.ok(expected > 2 ? ratio >= 2 : expected < 1 ? ratio < 0.8 : ratio > 1 && ratio < 2, c.id);
    });
  }
});

test('29B · traced pulmonary PW notch and late-peaking HOCM CW dagger', () => {
  for (const pulmonary of [true, false]) {
    const c = loadCaseById(pulmonary ? 'pulmonary-hypertension-rv' : 'hocm-sam');
    withDopplerBeat(c, pulmonary ? 'rvot-pw' : 'av-cw', (core, s) => {
      const { data, cols, head, phase } = core.spectralStrip;
      assert.ok(data && head > 0);
      const { rrS, timings: t } = core.models.tables;
      const start = pulmonary ? t.pulmonaryOpenS : t.ejectionStartS;
      const end = pulmonary ? t.pulmonaryCloseS : t.ejectionEndS;
      const trace = autoTraceSpectralEnvelope(data, cols, cols, s, 0, head - 1, pulmonary);
      const curve = trace.velocitiesMps.map((v, i) => ({ u: (phase[i]! * rrS - start) / (end - start), v: -v }));
      const band = (a: number, b: number) => curve.filter(p => p.u >= a && p.u < b).map(p => p.v);
      if (pulmonary) {
        const early = Math.max(...band(0, 0.4)), dip = Math.min(...band(0.42, 0.55)), rebound = Math.max(...band(0.56, 0.75));
        assert.ok(early > rebound && dip > 0.12 && rebound - dip > 0.06 * early, JSON.stringify({ early, dip, rebound }));
      } else {
        const early = Math.max(...band(0, 0.5)), late = Math.max(...band(0.68, 0.95));
        assert.ok(late > 3.4 && late > 1.5 * early && early > 0.8, JSON.stringify({ early, late }));
      }
    });
  }
});

test('29B · eccentric prolapse MR gains intensity late while HFrEF MR stays holosystolic', () => {
  const ratio = (id: string) => withDopplerBeat(loadCaseById(id), 'mitral-cw', (core, s) => {
    const { display, phase, head } = core.spectralStrip;
    assert.ok(display);
    const { rrS, timings: t } = core.models.tables;
    const { vMin, vMax } = spectralRange(s);
    // Use the same velocity band throughout, above valve clicks and below both peak rims.
    const brightness = (from: number, to: number) => {
      let sum = 0, count = 0;
      for (let i = 0; i < head; i++) {
        const u = (phase[i]! * rrS - t.ejectionStartS) / (t.ejectionEndS - t.ejectionStartS);
        if (u < from || u >= to) continue;
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          const v = vMax - (b + 0.5) * (vMax - vMin) / SPECTRAL_BINS;
          if (v > -1.5 || v < -3) continue;
          sum += spectralDisplayLevel(display[i * SPECTRAL_BINS + b]!, s.gainDb);
          count++;
        }
      }
      return sum / count;
    };
    // Prolapse starts well into ejection. Preserve the original contrast
    // range over the active jet and require a darker first third over the
    // whole ejection, including the interval with intact coaptation.
    const { mrFlowMlps } = core.models.tables;
    const first = (mrFlowMlps.findIndex(q => q > 1) + 0.5) / mrFlowMlps.length;
    const start = Math.max(0, (first * rrS - t.ejectionStartS) / (t.ejectionEndS - t.ejectionStartS));
    if (id === 'mvp-primary-mr') {
      assert.ok(start >= 0.22 && start < 1 / 3);
      assert.ok(brightness(0, 1 / 3) < 0.25 * brightness(2 / 3, 1));
    }
    const third = (1 - start) / 3;
    const early = brightness(start, start + third), late = brightness(1 - third, 1);
    assert.ok(late > 0.35);
    return early / late;
  });
  const mvp = ratio('mvp-primary-mr'), functional = ratio('hfref-severe-mr');
  assert.ok(mvp > 0.25 && mvp < 0.86 && functional > 0.88 && functional > mvp + 0.13, JSON.stringify({ mvp, functional }));
});

test('29C · smooth RMS-width autoTrace avoids E-wave deceleration sawtooth chatter and packetStream resists non-finite inputs', () => {
  // 1. Mitral E-wave deceleration limb stays monotonic without binary span-cutoff reversals
  withDopplerBeat(loadCaseById('normal-excellent-window'), 'mitral-inflow', (core, s) => {
    const { data, cols, head } = core.spectralStrip;
    assert.ok(data && head > 40);
    const trace = autoTraceSpectralEnvelope(data, cols, cols, s, 0, head - 1, true);
    let peakIdx = 0;
    for (let i = 1; i < trace.velocitiesMps.length; i++) {
      if (trace.velocitiesMps[i]! > trace.velocitiesMps[peakIdx]!) peakIdx = i;
    }
    const peakV = trace.velocitiesMps[peakIdx]!;
    assert.ok(peakV > 0.65 && peakV < 1.1, `unexpected mitral E peak ${peakV}`);
    let reversals = 0;
    let worstStep = 0;
    for (let i = peakIdx + 1; i < Math.min(trace.velocitiesMps.length, peakIdx + 22); i++) {
      const prev = trace.velocitiesMps[i - 1]!;
      const cur = trace.velocitiesMps[i]!;
      if (cur < 0.35 * peakV) break;
      if (cur > prev + 0.002) reversals++;
      worstStep = Math.max(worstStep, prev - cur);
    }
    assert.equal(reversals, 0, `mitral E deceleration had ${reversals} sawtooth reversals`);
    assert.ok(worstStep < 0.055, `mitral E deceleration step ${worstStep.toFixed(4)} m/s too abrupt`);
  });

  // 2. Low-PRF proximal RVOT/PA Flying-W PW bright interior avoids jet-black phase-vortex pinholes.
  // Wave 48 moved RVOT PW to a 2 mm gate proximal to the pulmonary hinge (4 mm in PH), sharpening
  // the laminar systolic core across -0.10..-0.75 m/s (525 interior cells >= 0.20, peak >= 0.35).
  withDopplerBeat(loadCaseById('pulmonary-hypertension-rv'), 'rvot-pw', (core, s) => {
    const { data, display, phase, head } = core.spectralStrip;
    assert.ok(data && display && head > 40);
    const { rrS, timings: t } = core.models.tables;
    const { vMin, vMax } = spectralRange(s);
    let coreCells = 0, darkPinholes = 0, maxCoreData = 0;
    for (let i = 0; i < head; i++) {
      const u = (phase[i]! * rrS - t.pulmonaryOpenS) / (t.pulmonaryCloseS - t.pulmonaryOpenS);
      if (u < 0.15 || u > 0.40) continue;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) * (vMax - vMin)) / SPECTRAL_BINS;
        if (v > -0.10 || v < -0.75) continue;
        const d = data[i * SPECTRAL_BINS + b]!;
        if (d > maxCoreData) maxCoreData = d;
        if (d < 0.20) continue;
        coreCells++;
        const level = spectralDisplayLevel(display[i * SPECTRAL_BINS + b]!, s.gainDb);
        if (level < 40 / 255) darkPinholes++;
      }
    }
    assert.ok(maxCoreData >= 0.35, `expected proximal RVOT PW peak power >=0.35, got ${maxCoreData.toFixed(4)}`);
    assert.ok(coreCells > 300, `expected >300 bright proximal RVOT PW interior cells, got ${coreCells}`);
    assert.equal(darkPinholes, 0, `low-PRF PA PW bright interior had ${darkPinholes}/${coreCells} dark pinholes`);
  });

  // 3. SpectralPacketStream ignores non-finite power and non-finite timestamps without poisoning state
  const stream = new SpectralPacketStream();
  const s = spectralDefaultsFor('pw');
  const bad = new Float32Array(N).fill(0.1);
  bad[42] = Number.POSITIVE_INFINITY;
  bad[43] = Number.NaN;
  const outInf = stream.measure(bad, 'pw', s, 2.5, 0.1, 19);
  assert.ok(outInf.every((v) => Number.isFinite(v) && v >= 0));
  const outNaNTime = stream.measure(new Float32Array(N).fill(0.1), 'pw', s, 2.5, Number.NaN, 19);
  assert.ok(outNaNTime.every((v) => v === 0));
  const recovered = stream.measure(new Float32Array(N).fill(0.1), 'pw', s, 2.5, 0.15, 19);
  assert.ok(recovered.every((v) => Number.isFinite(v)) && Math.max(...recovered) > 0.01);

  const cw = spectralDefaultsFor('cw');
  const density = new Float32Array(N).fill(0.1), exchange = new Float32Array(N).fill(0.02);
  const acquire = (timeS: number) => stream.acquireCw(density, cw, 2.5, timeS, 19, 0, exchange);
  for (const invalid of [NaN, Infinity, -Infinity]) {
    const packet = acquire(invalid);
    assert.ok(packet.density.every(v => v === 0) && packet.measured.every(v => v === 0));
    const next = acquire(0.2);
    assert.ok(next.density.every(v => Number.isFinite(v) && v > 0));
    assert.ok(next.measured.every(Number.isFinite) && Math.max(...next.measured) > 0.01);
  }

  // 4. Low-PRF PW vortex floor scales linearly (1x signalPower, never signalPower²), and duplex
  // high-PRF PW (>= 0.90 m/s, activeFraction = 0.72) stays pure 1-look STFT.
  const lowPrf = { ...spectralDefaultsFor('pw'), scaleMps: 0.65 };
  const zeros = new Float32Array(N);
  const fullRef = new Float32Array(N).fill(0.5);
  const dFull = new Float32Array(N), dAtten = new Float32Array(N);
  presentSpectralColumn(fullRef.slice(), lowPrf, 1, 7, 2.5, 0.72, 0, dFull, 0.1, true, 0, 1, 0, 1, 0, 2, { mode: 'pw', measured: zeros });
  presentSpectralColumn(fullRef.slice(), lowPrf, 1, 7, 2.5, 0.72, 0, dAtten, 0.1, true, 0, 1, 0, 0.01, 0, 2, { mode: 'pw', measured: zeros });
  const dbDrop = (dFull[180]! - dAtten[180]!) * 42;
  assert.ok(Math.abs(dbDrop - 20) < 0.8, `low-PRF PW vortex floor -20 dB drop was ${dbDrop.toFixed(2)} dB`);
  const highPrf = { ...spectralDefaultsFor('pw'), scaleMps: 0.90 };
  const oneBin = new Float32Array(N);
  oneBin[180] = 0.5;
  const dHighZero = new Float32Array(N), dHighBase = new Float32Array(N);
  presentSpectralColumn(oneBin.slice(), highPrf, 1, 7, 2.5, 0.72, 0, dHighZero, 0.1, true, 0, 1, 0, 1, 0, 2, { mode: 'pw', measured: zeros });
  presentSpectralColumn(new Float32Array(N), highPrf, 1, 7, 2.5, 0.72, 0, dHighBase, 0.1, true, 0, 1, 0, 1, 0, 2, { mode: 'pw', measured: zeros });
  assert.equal(dHighZero[180], dHighBase[180], 'duplex 0.90 m/s PW must stay pure 1-look');
});
