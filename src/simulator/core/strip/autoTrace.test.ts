import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { baseInput } from '@/simulator/core/baseInput';
import type { PhaseMarks, SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { LVOT_GATE_LENGTH_CM } from '@/simulator/doppler/lvotSection';
import {
  DEFAULT_SPECTRAL,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildChainedBeatTables, computePhaseMarks } from '../beatChaining';
import { autoMeasureRvotAt } from './autoMeasureSpectral';
import {
  autoTraceBestSystolicBeat,
  autoTraceSpectralEnvelope,
  autoTraceSpectralEnvelopeNeural,
  singleHumpBounds,
  type AutoTraceBeatSuccess,
} from './autoTrace';
import type { SpectralTraceTarget } from './outflowQuality';

describe('Automatic spectral fallback under thermal snow', () => {
  const cols = 128;
  function fixture(baseFrac: number, noise: number, offset = 0, peak = 4.2) {
    // A 7 m/s span rounds each window endpoint just outside its nominal fraction.
    const span = baseFrac === 0.06 || baseFrac === 0.94 ? 7 : 9;
    const spectral = {
      ...spectralDefaultsFor('cw'), scaleMps: span / 2, baselineShiftMps: (baseFrac - 0.5) * span, wallFilterMps: 0.14,
    };
    let seed = 71;
    const rand = () => ((seed = (1664525 * seed + 1013904223) >>> 0) / 0xffffffff);
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const truth: number[] = [];
    for (let c = 0; c < cols; c++) {
      const u = (c / cols - 0.08) / 0.36;
      const v = (baseFrac > 0.5 ? peak : -peak) * (u > 0 && u < 1 ? Math.sin(Math.PI * u) ** 0.85 : 0);
      truth.push(v);
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const bin = span * (baseFrac - (b + 0.5) / SPECTRAL_BINS);
        const inJet = bin * v > 0 && Math.abs(bin) > spectral.wallFilterMps && Math.abs(bin) < Math.abs(v);
        const echo = inJet ? 0.74 * (0.45 + 0.5 * bin / v) : 0;
        strip[c * SPECTRAL_BINS + b] = Math.min(1, echo + offset + noise * rand());
      }
    }
    const args = [strip, cols, cols, spectral, 0, cols - 1] as const;
    return { args, truth, strip };
  }

  for (const bf of [0.42, 0.06, 0.08, 0.11, 0.89, 0.92, 0.94]) {
    it(`rescues a signed CW jet at baseline ${bf}`, () => {
      // 0.22·U has p10 ~0.022, well below the old 0.10 gate. Also isolate the old
      // baseline exclusion using a high floor at 0.08 and 0.92.
      const raised = bf === 0.08 || bf === 0.92;
      const { args, truth } = fixture(bf, raised ? 0.08 : 0.22, raised ? 0.18 : 0);
      const direct = autoTraceSpectralEnvelopeNeural(...args);
      const auto = autoTraceSpectralEnvelope(...args);
      const vti = (v: number[]) => summarizeEnvelope(v, 0.01).vtiCm;
      const error = (v: number[]) => (vti(v) / vti(truth) - 1) * 100;
      assert.ok(Math.abs(error(direct.velocitiesMps)) < 6);
      assert.ok(Math.abs(error(auto.velocitiesMps)) < 6,
        `Auto VTI ${vti(auto.velocitiesMps).toFixed(2)} vs ${vti(truth).toFixed(2)} cm (${error(auto.velocitiesMps).toFixed(2)}%), neural ${error(direct.velocitiesMps).toFixed(2)}%`);
      assert.deepEqual(auto.velocitiesMps, direct.velocitiesMps);
      assert.ok(auto.velocitiesMps[32]! * truth[32]! > 0);
    });
  }

  it('preserves every clean classical sample, including shifted baselines', () => {
    for (const [bf, noise] of [[0.08, 0.12], [0.42, 0.15], [0.92, 0.12]] as const) {
      const { args, strip } = fixture(bf, noise);
      const before = autoTraceSpectralEnvelope(...args);
      // Removing subthreshold noise on the opposite side forces the classical path.
      for (let i = 0; i < strip.length; i++) {
        const above = (i % SPECTRAL_BINS + 0.5) / SPECTRAL_BINS < bf;
        if (above === (bf < 0.5)) strip[i] = 0;
      }
      assert.ok(before.velocitiesMps.some(v => Math.abs(v) > 4.2));
      assert.deepEqual(before, autoTraceSpectralEnvelope(...args));
    }
  });

  it('follows the same jet and supporting bins across the circular strip boundary', () => {
    const { args, strip } = fixture(0.42, 0.22);
    const first = cols - 22;
    const wrapped = new Float32Array(strip.length);
    wrapped.set(strip.subarray(0, 22 * SPECTRAL_BINS), first * SPECTRAL_BINS);
    wrapped.set(strip.subarray(22 * SPECTRAL_BINS));
    const trace = autoTraceSpectralEnvelope(wrapped, cols, cols, args[3], first, first - 1);
    assert.deepEqual(trace.velocitiesMps, autoTraceSpectralEnvelope(...args).velocitiesMps);
    assert.equal(trace.x0, first + 0.5);
  });

  it('abstains on blank, moderate, high-floor and saturated noise-only selections', () => {
    for (const bf of [0.08, 0.42, 0.92]) {
      const cases = [[0, 0], [0.16, 0], [0.07, 0.09], [0.22, 0], [0.12, 0.30], [0.4, 0], [1, 0]] as const;
      for (const [noise, offset] of cases) {
        const { args } = fixture(bf, noise, offset, 0);
        const trace = autoTraceSpectralEnvelope(...args);
        assert.deepEqual(trace.velocitiesMps, new Array(cols).fill(0), `baseline ${bf}, noise ${offset} + ${noise}·U`);
      }
    }
  });

  it('rejects occasional adjacent hot bins in noise with an exponential tail', () => {
    const { args, strip } = fixture(0.92, 1, 0, 0);
    for (let i = 0; i < strip.length; i++) strip[i] = Math.min(1, -0.32 * Math.log(1 - strip[i]!));
    const direct = autoTraceSpectralEnvelopeNeural(...args);
    assert.ok(direct.velocitiesMps.some(v => v > 1), 'fixture must challenge the neural output');
    assert.ok(autoTraceSpectralEnvelope(...args).velocitiesMps.every(v => v === 0));
  });

  it('rejects pure snow even when the selection is too short or too shifted for inference', () => {
    for (const bf of [0.01, 0.05, 0.06, 0.42, 0.94, 0.95, 0.99]) {
      for (const noise of [0.16, 0.22]) {
        const { args, strip } = fixture(bf, noise, 0, 0);
        for (const n of [1, 2, 7, 8, cols]) {
          const trace = autoTraceSpectralEnvelope(strip, cols, cols, args[3], 0, n - 1);
          assert.deepEqual(trace.velocitiesMps, new Array(n).fill(0), `baseline ${bf}, ${n} columns, ${noise}·U`);
        }
      }
    }
  });

  it('keeps supported classical jets in short and out-of-window selections', () => {
    for (const bf of [0.01, 0.05, 0.42, 0.95, 0.99]) {
      for (const noise of [0.10, 0.22]) {
        const { args, strip } = fixture(bf, noise);
        for (const n of bf === 0.42 ? [2, 7] : [2, 7, 12]) {
          const trace = autoTraceSpectralEnvelope(strip, cols, cols, args[3], 31, 30 + n);
          assert.ok(trace.velocitiesMps.every(v => Math.abs(v) > 3.2 && Math.abs(v) < 4.3));
        }
      }
    }
  });
});

describe('Extracted G1/G2 pure modules: autoTraceSpectralEnvelope & buildChainedBeatTables', () => {
  it('traces dominant spectral flow envelope and rejects isolated single-column spikes', () => {
    const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 2.0, baselineShiftMps: 0, wallFilterMps: 0.1 };
    const { vMin, vMax } = spectralRange(spectral);
    const cols = 40;
    const strip = new Float32Array(cols * SPECTRAL_BINS);

    const binForVelocity = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((vMax - v) / (vMax - vMin)) * SPECTRAL_BINS)));

    // Paint a smooth positive systolic parabola (~1.2 m/s peak) across columns 8..28
    for (let x = 8; x <= 28; x++) {
      const u = (x - 8) / 20;
      const vPeak = 1.2 * Math.sin(Math.PI * u);
      if (vPeak <= 0.15) continue;
      const bEdge = binForVelocity(vPeak);
      const bBase = binForVelocity(0.12);
      for (let b = bEdge; b <= bBase; b++) strip[x * SPECTRAL_BINS + b] = 0.85;
    }

    // Inject an isolated single-column spike to 1.9 m/s at x = 18 (should be clamped by SPIKE_MPS)
    const spikeCol = 18;
    const bSpike = binForVelocity(1.9);
    const bBase = binForVelocity(0.12);
    for (let b = bSpike; b <= bBase; b++) strip[spikeCol * SPECTRAL_BINS + b] = 0.9;

    const traced = autoTraceSpectralEnvelope(strip, cols, cols, spectral, 8, 28);
    assert.equal(traced.kind, 'autoTrace');
    assert.equal(traced.velocitiesMps.length, 21);

    const peakVal = Math.max(...traced.velocitiesMps);
    assert.ok(
      peakVal > 0.9 && peakVal < 1.45,
      `Expected smooth peak ~1.2 m/s with 1.9 m/s spike rejected, got ${peakVal.toFixed(2)}`,
    );
    // Spike column (index 10) must be smoothed close to its neighbours, well below 1.7 m/s
    assert.ok(
      traced.velocitiesMps[10]! < 1.45,
      `Single-column spike was not suppressed: ${traced.velocitiesMps[10]}`,
    );
    assert.equal(traced.x0, 8.5, 'Auto-trace x0 should align with painted column centre');
  });

  it('traces ASE modal ridge in PW mode (excluding broadening fringe) and bridges single-column dropouts', () => {
    const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 1.5, baselineShiftMps: 0, wallFilterMps: 0.08 };
    const { vMin, vMax } = spectralRange(spectral);
    const span = vMax - vMin;
    const cols = 40;
    const strip = new Float32Array(cols * SPECTRAL_BINS);

    // Paint a broadened laminar PW band centred at 0.80 m/s with wide low-intensity fringe (sigma 0.14 m/s)
    for (let x = 10; x <= 30; x++) {
      if (x === 20) continue; // Inject a 1-column mid-flow attenuation dropout
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        const d = (v - 0.8) / 0.14;
        strip[x * SPECTRAL_BINS + b] = Math.exp(-0.5 * d * d);
      }
    }

    const cwOuter = autoTraceSpectralEnvelope(strip, cols, cols, spectral, 10, 30, false);
    const pwModal = autoTraceSpectralEnvelope(strip, cols, cols, spectral, 10, 30, true);

    // PW modal ridge tracks tightly near 0.80 m/s (+~0.14 m/s half-width), well below the CW outer skirt (+~0.20 m/s)
    assert.ok(
      pwModal.velocitiesMps[5]! < cwOuter.velocitiesMps[5]! - 0.04,
      `PW modal trace (${pwModal.velocitiesMps[5]!.toFixed(3)}) should sit inside CW outer fringe (${cwOuter.velocitiesMps[5]!.toFixed(3)})`,
    );
    assert.ok(
      Math.abs(pwModal.velocitiesMps[5]! - 0.94) < 0.04,
      `Expected PW modal edge near ~0.94 m/s, got ${pwModal.velocitiesMps[5]!.toFixed(3)}`,
    );
    // Single-column dropout at x=20 (index 10) must be bridged seamlessly in PW modal mode
    assert.ok(
      Math.abs(pwModal.velocitiesMps[10]! - pwModal.velocitiesMps[9]!) < 0.02,
      `Expected bridged dropout near ${pwModal.velocitiesMps[9]!.toFixed(3)}, got ${pwModal.velocitiesMps[10]!.toFixed(3)}`,
    );

    // Inject an isolated 1-column noise island at x=5 (flanked by 0s) and verify PW modal rejects it
    const islandStrip = new Float32Array(strip);
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (Math.abs(v - 0.35) < 0.06) islandStrip[5 * SPECTRAL_BINS + b] = 0.85;
    }
    const withIsland = autoTraceSpectralEnvelope(islandStrip, cols, cols, spectral, 2, 30, true);
    assert.equal(withIsland.velocitiesMps[3], 0, 'Isolated 1-column PW noise island should be suppressed');

    // Extreme baseline shift pushing zero to the edge must remain finite and well-bounded
    const shifted = autoTraceSpectralEnvelope(
      strip,
      cols,
      cols,
      { ...spectral, baselineShiftMps: 1.5 },
      10,
      30,
      true,
    );
    assert.ok(shifted.velocitiesMps.every((v) => Number.isFinite(v)));
  });

  it('traces the true high-velocity outer jet in bimodal CW double-envelopes (LVOT + AS) while rejecting single-bin noise', () => {
    const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 6.0, baselineShiftMps: 0, wallFilterMps: 0.2 };
    const { vMin, vMax } = spectralRange(spectral);
    const span = vMax - vMin;
    const cols = 30;
    const strip = new Float32Array(cols * SPECTRAL_BINS);

    for (let x = 6; x <= 24; x++) {
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        // Bright proximal LVOT band (-0.8 m/s, peak 0.95) + spectral dip at -1.5 m/s + outer AS jet (-4.2 m/s, peak 0.65)
        const lvot = 0.95 * Math.exp(-0.5 * ((v + 0.8) / 0.22) ** 2);
        const avJet = 0.65 * Math.exp(-0.5 * ((v + 4.2) / 0.35) ** 2);
        strip[x * SPECTRAL_BINS + b] = Math.max(lvot, avJet);
      }
      // Inject an isolated single-bin noise pixel at -5.7 m/s (must NOT pull CW outer trace)
      const noiseBin = Math.min(SPECTRAL_BINS - 1, Math.floor(((vMax - -5.7) / span) * SPECTRAL_BINS));
      strip[x * SPECTRAL_BINS + noiseBin] = 0.9;
    }

    const cw = autoTraceSpectralEnvelope(strip, cols, cols, spectral, 6, 24, false);
    const mid = Math.abs(cw.velocitiesMps[9]!);
    assert.ok(
      mid >= 4.2 && mid <= 4.85,
      `CW bimodal outer-jet detector should trace the -4.2 m/s AS jet (not stop at -0.8 m/s LVOT or jump to -5.7 m/s single-bin noise), got ${mid.toFixed(2)} m/s`,
    );
  });

  it('traces faint eccentric CW MR jets beneath bright slow cavity flow and suppresses CW click-tail spikes', () => {
    const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 6.0, baselineShiftMps: 0, wallFilterMps: 0.2 };
    const { vMin, vMax } = spectralRange(spectral);
    const span = vMax - vMin;
    const cols = 40;
    const strip = new Float32Array(cols * SPECTRAL_BINS);

    for (let x = 6; x <= 32; x++) {
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        // Bright slow LV/LA blood at -0.45 m/s (0.93) + fainter eccentric MR jet reaching -3.6 m/s (0.24)
        const slowBlood = 0.93 * Math.exp(-0.5 * ((v + 0.45) / 0.18) ** 2);
        const mrJet = v <= -0.8 && v >= -3.6 ? 0.24 * Math.exp(-0.5 * ((v + 2.6) / 0.85) ** 2) : 0;
        strip[x * SPECTRAL_BINS + b] = Math.max(slowBlood, mrJet);
      }
    }
    // Inject a 2-column bilateral CW valve-click tail at x = 33..34 reaching ±4.8 m/s
    for (const cx of [33, 34]) {
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (Math.abs(v) >= spectral.wallFilterMps) {
          strip[cx * SPECTRAL_BINS + b] = Math.max(
            strip[cx * SPECTRAL_BINS + b]!,
            0.22 * Math.exp(-0.5 * (v / 4.2) ** 2),
          );
        }
      }
    }

    const cw = autoTraceSpectralEnvelope(strip, cols, cols, spectral, 6, 36, false);
    const jetMid = Math.abs(cw.velocitiesMps[12]!);
    const clickPeak = Math.max(Math.abs(cw.velocitiesMps[27]!), Math.abs(cw.velocitiesMps[28]!));
    assert.ok(
      jetMid >= 3.0 && jetMid <= 3.9,
      `Expected faint eccentric CW MR jet to trace ~3.4 m/s instead of stopping at -0.9 m/s, got ${jetMid.toFixed(2)} m/s`,
    );
    assert.ok(
      clickPeak < 2.5,
      `Expected bilateral CW valve-click tail to be bridged without spiking to 4.5+ m/s, got ${clickPeak.toFixed(2)} m/s`,
    );
  });

  it('chains free-breathing tamponade beats with respiratory mitral/tricuspid modulation and finite phase marks', () => {
    const caseDef = loadCaseById('pericardial-effusion-tamponade');
    const models = buildCaseModels(caseDef, {
      position: 'left-lateral',
      respiration: 'free-breathing',
      headElevationDeg: 0,
    });
    const clock = new CardiacClock(caseDef.rhythm, caseDef.seed);
    clock.advance(0.6);
    const chained = buildChainedBeatTables(
      caseDef,
      clock.current,
      1.2,
      true,
      models.tables,
      models.tables,
    );
    const marks = computePhaseMarks(chained);
    assert.ok(marks.ejectionStart > 0 && marks.ejectionEnd > marks.ejectionStart);
    assert.ok(marks.mitralOpen >= marks.ejectionEnd && marks.eEnd > marks.mitralOpen);
    assert.equal(marks.hasAWave, true);
    assert.ok(Number.isFinite(chained.endVolumeMl) && chained.endVolumeMl > 0);
  });
});

describe('LVOT auto-trace keeps only the ejection hump', () => {
  const marks: PhaseMarks = {
    ejectionStart: 0.12,
    ejectionEnd: 0.45,
    endSystole: 0.45,
    mitralOpen: 0.52,
    eEnd: 0.7,
    aStart: 0.85,
    aEnd: 0.95,
    hasAWave: true,
  };
  const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 2.0, baselineShiftMps: 0, wallFilterMps: 0.1 };
  const cols = 120;

  /** One written beat whose column c sits at phase c / cols, painted below the baseline to `speed(phase)`. */
  const traceBeat = (speed: (phase: number) => number, outflow?: SpectralTraceTarget) => {
    const { vMin, vMax } = spectralRange(spectral);
    const bin = (v: number) => Math.round(((vMax - v) / (vMax - vMin)) * SPECTRAL_BINS);
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols).fill(3);
    const time = new Float64Array(cols);
    for (let c = 0; c < cols; c++) {
      phase[c] = c / cols;
      time[c] = 1 + c * 0.008;
      const v = speed(phase[c]!);
      if (v <= 0.15) continue;
      for (let b = bin(-0.12); b <= bin(-v); b++) strip[c * SPECTRAL_BINS + b] = 0.85;
    }
    const result = autoTraceBestSystolicBeat(
      strip, cols, cols, cols - 2, phase, beat, time, spectral, marks, true, 'ejection', outflow,
    );
    assert.equal(result.ok, true, result.ok ? '' : result.message);
    return result as AutoTraceBeatSuccess;
  };
  const ejection = (ph: number) =>
    ph > 0.12 && ph < 0.45 ? 1.2 * Math.sin((Math.PI * (ph - 0.12)) / 0.33) : 0;

  it('cuts a same-side hump before and after ejection (an aliased AR jet) out of the LVOT trace', () => {
    const withAlias = (ph: number) =>
      (ph >= 0.09 && ph < 0.115) || (ph > 0.46 && ph <= 0.51) ? 1.6 : ejection(ph);
    const clean = traceBeat(ejection, 'lvot');
    const lvot = traceBeat(withAlias, 'lvot');
    const generic = traceBeat(withAlias);
    assert.ok(generic.vtiCm > clean.vtiCm * 1.2, 'the generic trace swallows both humps');
    assert.ok(Math.abs(lvot.vtiCm - clean.vtiCm) < 0.02 * clean.vtiCm,
      `LVOT VTI ${lvot.vtiCm.toFixed(2)} should equal the ejection VTI ${clean.vtiCm.toFixed(2)}`);
    assert.ok(lvot.vmaxMps < 1.3, `Vmax ${lvot.vmaxMps.toFixed(2)} must be the ejection peak, not the alias`);
    const first = lvot.x0 / lvot.pixelsPerColumn - 0.5;
    assert.ok(first / cols > marks.ejectionStart - 0.01, 'no traced column inside the leading hump');
    assert.ok((first + lvot.velocitiesMps.length - 1) / cols < 0.46, 'no traced column inside the trailing hump');
  });

  it('leaves an RVOT mid-systolic notch (flying W) whole', () => {
    const notched = (ph: number) => {
      const v = ejection(ph);
      return ph > 0.25 && ph < 0.33 ? Math.min(v, 0.25) : v;
    };
    // RVOT AT/VTI (autoMeasureRvotAt) traces the beat without an outflow target.
    const rvot = traceBeat(notched);
    const first = rvot.x0 / rvot.pixelsPerColumn - 0.5;
    assert.ok(first / cols < 0.14, 'the trace starts at ejection onset');
    assert.ok((first + rvot.velocitiesMps.length - 1) / cols > 0.43, 'the trace runs past the notch to closure');
    // The same notch on the LVOT path would be cut: the outflow gating is what keeps RVOT whole.
    assert.ok(traceBeat(notched, 'lvot').vtiCm < 0.8 * rvot.vtiCm);
  });

  it('cuts only at a deep valley followed by a clear rise', () => {
    const v = [0, 0.2, 0.6, 1.0, 0.6, 0.2, 0];
    assert.deepEqual(singleHumpBounds(v, 0, 6), [0, 6], 'one hump stays whole');
    assert.deepEqual(singleHumpBounds([-1.6, -0.3, -0.6, -1.0, -0.6, -0.1, -0.5], 2, 4), [1, 5]);
    assert.deepEqual(singleHumpBounds([0.9, 0.4, 0.8, 1.0, 0.7], 2, 4), [0, 4], 'a shallow dip (0.4·peak) is kept');
    assert.deepEqual(singleHumpBounds([0.3, 0.2, 0.6, 1.0, 0.7], 2, 4), [0, 4], 'a rise of 0.1·peak is kept');
    assert.deepEqual(singleHumpBounds([0.6, 0.2, 1.0], 5, 9), [0, 2], 'no column in the peak range');
  });

  it('bounds LVOT PW aliasing detection to [ejStart, ejEnd] so post-closure AR wrap does not falsely reject clean ejection', () => {
    const { vMin, vMax } = spectralRange(spectral);
    const bin = (v: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((vMax - v) / (vMax - vMin)) * SPECTRAL_BINS)));
    const makeStrip = (wrapPhaseRange: [number, number]) => {
      const strip = new Float32Array(cols * SPECTRAL_BINS);
      const phase = new Float32Array(cols);
      const beat = new Uint32Array(cols).fill(3);
      const time = new Float64Array(cols);
      for (let c = 0; c < cols; c++) {
        phase[c] = c / cols;
        time[c] = 1 + c * 0.008;
        const v = ejection(phase[c]!);
        if (v > 0.15) {
          for (let b = bin(-0.12); b <= bin(-v); b++) strip[c * SPECTRAL_BINS + b] = 0.85;
        }
        // Bilateral Nyquist wrap (hits both top & bottom edge bins without looking like a click column)
        if (phase[c]! >= wrapPhaseRange[0] && phase[c]! <= wrapPhaseRange[1]) {
          for (let b = 0; b < 4; b++) strip[c * SPECTRAL_BINS + b] = 0.9;
          for (let b = SPECTRAL_BINS - 4; b < SPECTRAL_BINS; b++) strip[c * SPECTRAL_BINS + b] = 0.9;
        }
      }
      return { strip, phase, beat, time };
    };

    // Post-closure AR jet bleed inside the +0.06 tracing pad (ph ∈ [0.46, 0.50] > ejEnd=0.45): LVOT succeeds cleanly
    const postClosure = makeStrip([0.46, 0.5]);
    const cleanLvot = autoTraceBestSystolicBeat(
      postClosure.strip, cols, cols, cols - 2, postClosure.phase, postClosure.beat, postClosure.time,
      spectral, marks, true, 'ejection', 'lvot',
    );
    assert.equal(cleanLvot.ok, true, cleanLvot.ok ? '' : cleanLvot.message);
    if (cleanLvot.ok) {
      assert.ok(cleanLvot.vmaxMps > 1.0 && cleanLvot.vmaxMps < 1.35, `clean LVOT Vmax ${cleanLvot.vmaxMps}`);
    }

    // Genuine systolic LVOT aliasing inside [ejStart, ejEnd] (ph ∈ [0.25, 0.30]) is still rejected as aliased
    const inEjection = makeStrip([0.25, 0.3]);
    const aliasedLvot = autoTraceBestSystolicBeat(
      inEjection.strip, cols, cols, cols - 2, inEjection.phase, inEjection.beat, inEjection.time,
      spectral, marks, true, 'ejection', 'lvot',
    );
    assert.equal(aliasedLvot.ok, false);
    if (!aliasedLvot.ok) assert.equal(aliasedLvot.reason, 'aliased');
  });
});

describe('RVOT acceleration time on a painted PW strip', () => {
  // ejection from phase 0.12 to 0.30; at 200 columns of 10 ms each the reading moves in 10 ms steps
  const marks: PhaseMarks = {
    ejectionStart: 0.12,
    ejectionEnd: 0.3,
    endSystole: 0.3,
    mitralOpen: 0.52,
    eEnd: 0.7,
    aStart: 0.85,
    aEnd: 0.95,
    hasAWave: true,
  };
  const spectral = { ...DEFAULT_SPECTRAL, scaleMps: 1.2, baselineShiftMps: 0, wallFilterMps: 0.1 };
  const cols = 200;
  const ejectionPhase = 0.18;

  /** One written beat whose column c sits at phase c / cols, painted below the baseline to `speed(u)`, u in ejection. */
  const accelerationTime = (speed: (u: number) => number) => {
    const { vMin, vMax } = spectralRange(spectral);
    const bin = (v: number) => Math.round(((vMax - v) / (vMax - vMin)) * SPECTRAL_BINS);
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const phase = new Float32Array(cols);
    const beat = new Uint32Array(cols).fill(3);
    const time = new Float64Array(cols);
    for (let c = 0; c < cols; c++) {
      phase[c] = c / cols;
      time[c] = 1 + c * 0.004;
      const u = (phase[c]! - 0.12) / ejectionPhase;
      const v = u > 0 && u < 1 ? speed(u) : 0;
      if (v <= 0.15) continue;
      for (let b = bin(-0.12); b <= bin(-v); b++) strip[c * SPECTRAL_BINS + b] = 0.85;
    }
    const result = autoMeasureRvotAt(strip, cols, cols, cols - 2, phase, beat, time, spectral, marks, 'pw');
    assert.ok(result.ok && result.target === 'rvot-at', JSON.stringify(result));
    return result;
  };
  /** The model's RVOT dome, apex at u = p, with a speckle bump of `bump` at `bumpAt`. */
  const dome = (p: number, bump = 0, bumpAt = 0) => (u: number) => {
    const shape = (x: number) => x ** (2.25 * p) * (1 - x) ** (2.25 * (1 - p));
    return 0.8 * (shape(u) / shape(p)) * (1 + bump * Math.exp(-0.5 * ((u - bumpAt) / 0.04) ** 2));
  };

  it('times the peak at the dome\'s centre wherever a 6 % speckle bump sits on its plateau', () => {
    // the first maximum on the plateau moved 30-50 ms between an early and a late bump
    for (const p of [0.3, 0.4, 0.5]) {
      const clean = accelerationTime(dome(p)).atMs;
      const early = accelerationTime(dome(p, 0.06, p - 0.12)).atMs;
      const late = accelerationTime(dome(p, 0.06, p + 0.12)).atMs;
      const label = `apex at ${p}: clean ${clean}, bump early ${early}, late ${late} ms`;
      assert.ok(Math.abs(late - early) <= 10, label);
      assert.ok(Math.abs(early - clean) <= 10 && Math.abs(late - clean) <= 10, label);
    }
  });

  it('keeps the peak in the first dome of a notched, flying-W envelope', () => {
    // two domes of equal height with a mid-systolic notch at u = 0.5 (35 % below them): the first apex is at u ≈ 0.3
    const flyingW = (u: number) =>
      0.8 * Math.sqrt(Math.sin(Math.PI * u)) * (1 - 0.45 * Math.exp(-0.5 * ((u - 0.5) / 0.1) ** 2));
    const notchX = (0.12 + 0.5 * ejectionPhase) * cols;
    const result = accelerationTime(flyingW);
    assert.ok(result.peakXPx < notchX, `peak at x ${result.peakXPx}, notch at ${notchX}`);
    assert.ok(result.atMs < 105, `${result.atMs} ms`);
  });
});

describe('Guided LVOT PW in severe AR', () => {
  it('traces ejection only, not the aliased AR jet that wraps onto the ejection side', () => {
    const caseId = 'aortic-regurgitation-severe';
    const caseDef = loadCaseById(caseId);
    const { heart, thorax } = buildCaseModels(caseDef, REST_PATIENT);
    let input: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(caseDef, input);
    try {
      for (let i = 0; i < 4; i++) core.step(0.05);
      const aim = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'lvot-pw-intercostal' });
      assert.equal(aim?.kind, 'canonicalControl');
      const minDepth = aim.minDepthCm ?? 0;
      const depthCm =
        input.settings.depthCm < minDepth ? Math.min(30, 2 * Math.ceil(minDepth / 2)) : input.settings.depthCm;
      input = { ...input, probe: aim.control, settings: { ...input.settings, depthCm } };
      core.setInput(input);
      for (let i = 0; i < 36; i++) core.step(0.05);
      const gate = core.request({ kind: 'autoLvotGate', ejectionCine: true });
      assert.equal(gate?.kind, 'autoLvotGate');
      assert.equal(gate.result.ok, true, gate.result.ok ? '' : gate.result.message);
      if (!gate.result.ok) return;
      // What autoStripScale('lvot') picks here on the guided path: the AR jet wraps onto the ejection
      // side at about -1.65 m/s just before and after ejection.
      core.setInput({
        ...input,
        modality: 'pw',
        cursorThetaRad: gate.result.thetaRad,
        gateDepthCm: gate.result.rCm,
        spectral: {
          ...spectralDefaultsFor('pw'),
          gateLengthCm: LVOT_GATE_LENGTH_CM,
          scaleMps: 1.15,
          baselineShiftMps: -0.897,
        },
      });
      for (let i = 0; i < 48; i++) core.step(0.05);
      const marks = core.phaseMarks();
      const phase = core.spectralStrip.phase;
      const span = (r: AutoTraceBeatSuccess) => {
        const first = Math.floor(r.x0 / r.pixelsPerColumn);
        return [phase[first]!, phase[first + r.velocitiesMps.length - 1]!] as const;
      };

      // Without outflow:'lvot', the generic systolic beat window includes pre-ejection/post-closure
      // diastolic AR wrap, which shifted-baseline detectSpectralAliasing now honestly rejects.
      const generic = core.request({ kind: 'autoTraceBeat' });
      assert.equal(generic?.kind, 'autoTraceBeat');
      assert.equal(generic.result.ok, false);
      if (!generic.result.ok) assert.equal(generic.result.reason, 'aliased');

      const res = core.request({ kind: 'autoTraceBeat', outflow: 'lvot' });
      assert.equal(res?.kind, 'autoTraceBeat');
      assert.equal(res.result.ok, true, res.result.ok ? '' : res.result.message);
      if (!res.result.ok) return;
      const trace = res.result;

      // Scenario check: raw untrimmed envelope on the same beat (starting 0.03 before ejection)
      // runs along the wrapped AR jet (> 1 m/s) before ejection begins.
      const beatStart = Math.floor(trace.x0 / trace.pixelsPerColumn);
      let preCol = beatStart;
      while (preCol > 0 && phase[preCol - 1]! >= Math.max(0, marks.ejectionStart - 0.03) && phase[preCol - 1]! <= phase[preCol]!) {
        preCol--;
      }
      const raw = core.request({
        kind: 'autoTrace',
        x0: (preCol + 0.5) * trace.pixelsPerColumn,
        x1: trace.x0 + (trace.velocitiesMps.length - 1) * trace.pixelsPerColumn,
      });
      assert.equal(raw?.kind, 'autoTrace');
      const r0 = Math.floor(raw.x0 / raw.pixelsPerColumn);
      const aliasMps = Math.max(
        0,
        ...raw.velocitiesMps.filter((_, i) => phase[r0 + i]! < marks.ejectionStart).map(Math.abs),
      );
      assert.ok(aliasMps > 1, `scenario: untrimmed trace before ejection peaks at ${aliasMps.toFixed(2)} m/s, no aliased jet`);

      const [from, to] = span(trace);
      assert.ok(from >= marks.ejectionStart, `first traced phase ${from.toFixed(3)} precedes ejection ${marks.ejectionStart.toFixed(3)}`);
      assert.ok(to <= marks.ejectionEnd, `last traced phase ${to.toFixed(3)} follows ejection ${marks.ejectionEnd.toFixed(3)}`);
      assert.ok(trace.vmaxMps < aliasMps,
        `Vmax ${trace.vmaxMps.toFixed(2)} m/s reaches the aliased AR jet (${aliasMps.toFixed(2)} m/s)`);
      const ends = [trace.velocitiesMps[0]!, trace.velocitiesMps.at(-1)!].map(Math.abs);
      assert.ok(Math.max(...ends) < 0.35 * trace.vmaxMps, `trace ends ${ends.map((v) => v.toFixed(2))} inside a wrapped jet`);
    } finally {
      core.dispose();
    }
  });
});
