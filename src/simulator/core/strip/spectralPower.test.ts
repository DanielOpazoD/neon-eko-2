import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  clickStrike,
  computeDopplerAudioFrame,
  dopplerAudioInput,
  type DopplerAudioFrame,
  type DopplerAudioInput,
} from '@/simulator/doppler/audio/dopplerAudioModel';
import {
  envelopeThreshold,
  spectralDefaultsFor,
  SPECTRAL_BINS,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { effectiveSpectralSettings } from '@/simulator/core/strip/stripCalibration';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

/**
 * The console's Doppler power through the strip pipeline (decision 361): the PW sampler and the CW path, whose raw
 * spectrum the ray cache serves to later beats, scale the echoes of each column once, against a noise that stays.
 */

const caseDef = loadCaseById('normal-excellent-window');

/** The apical 4-chamber window of the normal case, at the canonical probe pose. */
const a4c: SimInput = (() => {
  const { heart, thorax } = buildCaseModels(caseDef, REST_PATIENT);
  return {
    ...baseInput(),
    probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
})();

/** The cursor and gate the console's own targeting picks for the mitral inflow after 0.9 s of 2D. */
const mitral = (() => {
  const core = new SimulatorCore(caseDef, a4c);
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const res = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
    assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, 'the mitral inflow should be reachable from A4C');
    return { thetaRad: res.result.thetaRad, rCm: res.result.rCm };
  } finally {
    core.dispose();
  }
})();

interface StripRun {
  data: Float32Array;
  display: Float32Array;
  clickWeights: Float32Array;
  /** Brightest envelope bin of each column, in time order. */
  peaks: number[];
  times: number[];
  rrS: number;
  /** Loudest Doppler-audio band of each step's newest column, fed to the audio as the app feeds it. */
  loudest: number[];
  /** The Doppler audio of each step's newest column, fed as the app feeds it (`dopplerAudioInput`). */
  audio: DopplerAudioFrame[];
  /** Brightest bin of each step's newest column: whether the step hears a flow (above `noiseFloor`) or none. */
  stepPeaks: number[];
  /** The factor the app gave the audio for the Doppler power of each step (`DopplerAudioOptions.signalPower`). */
  signalPowers: number[];
  noiseFloor: number;
  /** Strip head after each composed step, and the valve click the step gave the audio (`dopplerAudioInput`). */
  heads: number[];
  strikes: Array<number | null>;
  /** How the audio read the columns of the last step. */
  hearing: DopplerAudioInput | null;
}

const runs = new Map<string, StripRun>();

/** 1.9 s of strip (under the 2 s the default sweep holds, so the columns stay in time order) at `powerDb`. */
function strip(
  modality: 'pw' | 'cw' | 'tdi',
  powerDb: number | undefined,
  target: { thetaRad: number; rCm: number } = mitral,
): StripRun {
  const key = `${modality}|${powerDb}|${target.thetaRad}|${target.rCm}`;
  const done = runs.get(key);
  if (done) return done;
  const spectral = { ...spectralDefaultsFor(modality) };
  if (powerDb !== undefined) spectral.powerDb = powerDb;
  const core = new SimulatorCore(caseDef, {
    ...a4c,
    modality,
    cursorThetaRad: target.thetaRad,
    gateDepthCm: target.rCm,
    spectral,
  });
  try {
    const loudest: number[] = [];
    const audio: DopplerAudioFrame[] = [];
    const stepPeaks: number[] = [];
    const signalPowers: number[] = [];
    const heads: number[] = [];
    const strikes: Array<number | null> = [];
    let hearing: DopplerAudioInput | null = null;
    let rrS = 0;
    for (let i = 0; i < 38; i++) {
      const out = core.step(0.05);
      if (out) {
        heads.push(core.spectralStrip.head);
        strikes.push(dopplerAudioInput(out).clickStrike);
      }
      if (!out?.spectrumColumn) continue;
      rrS = out.rrS;
      const input = dopplerAudioInput(out);
      hearing = input;
      const frame = computeDopplerAudioFrame(input.column, input.vMin, input.vMax, input.f0Hz, input.opts);
      audio.push(frame);
      loudest.push(Math.max(...frame.toward.map((b) => b.gain), ...frame.away.map((b) => b.gain)));
      stepPeaks.push(Math.max(...out.spectrumColumn));
      signalPowers.push(input.opts.signalPower ?? 1);
    }
    const s = core.spectralStrip;
    assert.ok(s.data && s.display && s.head > 300 && s.head <= s.cols, `${key}: ${s.head} of ${s.cols} columns`);
    const n = s.head;
    const peaks: number[] = [];
    const times: number[] = [];
    for (let c = 0; c < n; c++) {
      let peak = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) peak = Math.max(peak, s.data[c * SPECTRAL_BINS + b]!);
      peaks.push(peak);
      times.push(s.sampleTimeS[c]!);
    }
    const run: StripRun = {
      data: s.data.slice(0, n * SPECTRAL_BINS),
      display: s.display.slice(0, n * SPECTRAL_BINS),
      clickWeights: s.clickWeights!.slice(0, n),
      peaks,
      times,
      rrS,
      loudest,
      audio,
      stepPeaks,
      signalPowers,
      noiseFloor: envelopeThreshold(0, spectral),
      heads,
      strikes,
      hearing,
    };
    runs.set(key, run);
    return run;
  } finally {
    core.dispose();
  }
}

const mean = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
/** Share of the columns with an envelope: a bin above 1.5× the brightest the noise alone draws (decision 96). */
const withFlow = (r: StripRun): number => r.peaks.filter((p) => p > r.noiseFloor).length / r.peaks.length;

test('at full power the PW and CW strips and their audio are those of a console without a power, bit for bit', () => {
  for (const modality of ['pw', 'cw'] as const) {
    const without = strip(modality, undefined);
    const full = strip(modality, 0);
    assert.equal(full.data.length, without.data.length);
    let differing = 0;
    for (let i = 0; i < full.data.length; i++) {
      if (!Object.is(full.data[i], without.data[i]) || !Object.is(full.display[i], without.display[i])) differing++;
    }
    assert.equal(differing, 0, `${modality}: ${differing} bins moved`);
    // the app's feed gives the audio exactly 1 at full power: the calibrated sound, the frames of a console without power
    assert.ok(full.signalPowers.every((p) => p === 1), `${modality}: ${full.signalPowers}`);
    assert.deepStrictEqual(full.audio, without.audio);
  }
});

test('at −20 dB the PW strip, its envelope and its audio lose the mitral inflow against the same noise', () => {
  const full = strip('pw', 0);
  const low = strip('pw', -20);
  assert.ok(mean(low.peaks) < 0.5 * mean(full.peaks), `envelope ${mean(full.peaks)} → ${mean(low.peaks)}`);
  assert.ok(withFlow(low) < 0.5 * withFlow(full), `columns with an envelope ${withFlow(full)} → ${withFlow(low)}`);
  const displayPeak = (r: StripRun): number => {
    let sum = 0;
    for (let c = 0; c < r.peaks.length; c++) {
      let peak = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) peak = Math.max(peak, r.display[c * SPECTRAL_BINS + b]!);
      sum += peak;
    }
    return sum / r.peaks.length;
  };
  assert.ok(displayPeak(low) < 0.75 * displayPeak(full), `screen ${displayPeak(full)} → ${displayPeak(low)}`);
  // the flow's tone: the loudest band of the audio, which the receiver hiss does not reach at full power
  assert.ok(mean(low.loudest) < 0.6 * mean(full.loudest), `audio ${mean(full.loudest)} → ${mean(low.loudest)}`);
});

/** Output power of the player's filterbank on its white-noise source: Σ gain²·πf/(2Q), the bands' noise bandwidths. */
const outputPower = (f: DopplerAudioFrame): number =>
  [...f.toward, ...f.away].reduce((sum, b) => sum + (b.gain * b.gain * Math.PI * b.freqHz) / (2 * b.q), 0);
/** Root-sum-square of the band gains: the loudness of the bands, each counted alike. */
const rssGain = (f: DopplerAudioFrame): number =>
  Math.sqrt([...f.toward, ...f.away].reduce((sum, b) => sum + b.gain * b.gain, 0));
/** Q of the loudest band: a laminar flow's tone (high Q) or a broadband hiss (low Q). */
const loudestQ = (f: DopplerAudioFrame): number => {
  const bands = [...f.toward, ...f.away];
  return bands.reduce((best, b) => (b.gain > best.gain ? b : best), bands[0]!).q;
};
const dB = (ratio: number): number => 10 * Math.log10(ratio);

test('the PW and CW audio follow the Doppler power as a receiver: the flow fades with its echoes into a hiss that stays', () => {
  // Steps whose column carries the mitral inflow at full power, and those without flow (the same beat phases at every
  // power: the runs share their clock). Target: the flow's own sound falls with its echo power (its band gains by
  // √signalPower), the receiver hiss stays at its full-power level, masked by the echoes as the envelope draws them, and
  // a laminar inflow keeps its character while it stands above the noise. The loudness of the flow steps then falls
  // toward that hiss, which at full power sits 5.0 dB (PW) and 2.1 dB (CW) of filterbank output under the flow, and no
  // step sounds louder than it did at full power or than the hiss alone: the calibrated sound hides the hiss under any
  // flow, so a faint flow can sound quieter than the hiss at full power, and such a step rises to the hiss as its flow
  // fades.
  // Now (excluding thermal noise bins ≤ noiseCeiling from occupancy): PW RSS −6.0/−9.9/−17.6 dB and output
  // −6.1/−9.9/−18.1 dB at −6/−10/−20 dB, turbulence 0.17 → 0.14/0.12 and loudest-band Q 8.4 → 8.7/8.9 down to −10 dB;
  // CW RSS −6.0/−9.9/−18.1 dB, output −6.1/−9.9/−18.0 dB, turbulence 0.14 → 0.14/0.14; no step over its full-power
  // level or the hiss. The envelope read as it stands (the first model): PW output +0.3/−0.6/−4.3 dB, turbulence
  // 0.48 → 0.85/0.98. The hiss masked by the full-power column scaled by the power (the second): CW flow steps 2–9 dB
  // louder from −6 dB on under an envelope still at 0.9.
  const POWERS = [0, -6, -10, -20] as const;
  const minFall = {
    pw: { rss: [4.5, 6.3, 7.3], output: [4, 4.7] },
    cw: { rss: [4.5, 7, 8.5], output: [3.5, 5] },
  } as const;
  for (const modality of ['pw', 'cw'] as const) {
    const [full, ...cut] = POWERS.map((db) => strip(modality, db));
    const flowSteps = full!.stepPeaks.flatMap((p, i) => (p > full!.noiseFloor ? [i] : []));
    const quietSteps = full!.stepPeaks.flatMap((p, i) => (p > full!.noiseFloor ? [] : [i]));
    assert.ok(flowSteps.length >= 10 && quietSteps.length >= 5, `${modality}: ${flowSteps.length} / ${quietSteps.length}`);
    const at = (r: StripRun, steps: number[], f: (frame: DopplerAudioFrame) => number): number =>
      mean(steps.map((i) => f(r.audio[i]!)));
    const rss0 = at(full!, flowSteps, (f) => rssGain(f) ** 2);
    const out0 = at(full!, flowSteps, outputPower);
    const turb0 = at(full!, flowSteps, (f) => f.turbulence);
    const q0 = at(full!, flowSteps, loudestQ);
    const hiss0 = at(full!, quietSteps, outputPower);
    let lastRss = 0;
    let lastOut = 0;
    const report: string[] = [];
    cut.forEach((r, k) => {
      const db = POWERS[k + 1]!;
      assert.ok(
        r.signalPowers.every((p) => Math.abs(p - 10 ** (db / 10)) < 1e-9),
        `${modality} ${db} dB: the app gives the audio the transmit's power factor`,
      );
      const rssFall = -dB(at(r, flowSteps, (f) => rssGain(f) ** 2) / rss0);
      const outFall = -dB(at(r, flowSteps, outputPower) / out0);
      const turb = at(r, flowSteps, (f) => f.turbulence);
      const hiss = at(r, quietSteps, outputPower);
      report.push(
        `${db} dB: RSS ${(-rssFall).toFixed(2)} dB, output ${(-outFall).toFixed(2)} dB, turbulence ${turb0.toFixed(3)} → ` +
          `${turb.toFixed(3)}, loudest-band Q ${q0.toFixed(2)} → ${at(r, flowSteps, loudestQ).toFixed(2)}, ` +
          `hiss ${dB(hiss / hiss0).toFixed(2)} dB`,
      );
      const msg = `${modality}: ${report.join('; ')}`;
      // the band gains fall monotonically and substantially
      assert.ok(rssFall > lastRss && rssFall >= minFall[modality].rss[k]!, msg);
      lastRss = rssFall;
      if (db >= -10) {
        // the output too, while the flow stands over the hiss
        assert.ok(outFall > lastOut && outFall >= minFall[modality].output[k]!, msg);
        lastOut = outFall;
        // the laminar inflow keeps its narrow occupancy while it stands above the noise (faint fringes dropping below
        // noiseCeiling gently narrow it rather than turning it into broadband hiss)
        assert.ok(turb <= turb0 + 0.05 && turb >= turb0 - 0.08, msg);
        // and the PW inflow its tone: the loudest band stays the flow's narrow band, not a broadband hiss
        if (modality === 'pw') assert.ok(Math.abs(at(r, flowSteps, loudestQ) - q0) <= 0.7, msg);
      } else {
        // −20 dB: the flow steps have come down to the hiss, within a few dB of it, below their full-power loudness
        assert.ok(outFall >= 4.5 && Math.abs(dB(at(r, flowSteps, outputPower) / hiss)) <= 3.5, msg);
      }
      // the hiss between the flows stays at its own level
      assert.ok(Math.abs(dB(hiss / hiss0)) <= 0.1, msg);
      // no step louder than it was at full power or than the hiss alone (by more than 0.5 dB)
      for (const i of flowSteps) {
        const ceiling = Math.max(outputPower(full!.audio[i]!), hiss);
        assert.ok(
          dB(outputPower(r.audio[i]!) / ceiling) <= 0.5,
          `${modality} ${db} dB, step ${i}: ${dB(outputPower(r.audio[i]!) / outputPower(full!.audio[i]!)).toFixed(2)} dB ` +
            `over full power, envelope peak ${r.stepPeaks[i]!.toFixed(2)}`,
        );
      }
    });
  }
});

test('the TDI annulus keeps its tone as the Doppler power falls: quieter by the cut, never a hiss', () => {
  // the myocardium's echoes stand far above the noise at every power (the envelope keeps 0.9), so the receiver hiss stays
  // masked and the tone falls by the cut. When the full-power column scaled by the power masked the hiss, the tone gave
  // way to it: the loudest band's Q fell 7.9 → 4.5 at −20 dB under an envelope still at 0.9.
  const core = new SimulatorCore(caseDef, a4c);
  let lateral: { thetaRad: number; rCm: number };
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const res = core.request({ kind: 'autoDopplerTarget', target: 'tdi-lateral' });
    assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, 'the lateral annulus should be reachable from A4C');
    lateral = { thetaRad: res.result.thetaRad, rCm: res.result.rCm };
  } finally {
    core.dispose();
  }
  const full = strip('tdi', 0, lateral);
  const steps = full.stepPeaks.flatMap((p, i) => (p > full.noiseFloor ? [i] : []));
  assert.ok(steps.length >= 30, `${steps.length} steps with tissue`);
  const at = (r: StripRun, f: (frame: DopplerAudioFrame) => number): number => mean(steps.map((i) => f(r.audio[i]!)));
  const out0 = at(full, outputPower);
  const q0 = at(full, loudestQ);
  for (const db of [-6, -10, -20]) {
    const r = strip('tdi', db, lateral);
    const out = dB(at(r, outputPower) / out0);
    const q = at(r, loudestQ);
    const msg = `TDI ${db} dB: output ${out.toFixed(2)} dB, loudest-band Q ${q0.toFixed(2)} → ${q.toFixed(2)}`;
    assert.ok(Math.abs(q - q0) <= 0.2, msg);
    if (db >= -10) assert.ok(Math.abs(out - db) <= 0.5, msg);
    else assert.ok(out <= -12, msg);
  }
});

test('every valve click of the PW and CW strips is struck, in the frame that wrote its first column', () => {
  for (const modality of ['pw', 'cw'] as const) {
    const r = strip(modality, 0);
    assert.ok(r.hearing);
    const { vMin, vMax, f0Hz, opts } = r.hearing;
    const levels = r.peaks.map(
      (_, c) =>
        computeDopplerAudioFrame(r.data.subarray(c * SPECTRAL_BINS, (c + 1) * SPECTRAL_BINS), vMin, vMax, f0Hz, {
          ...opts,
          clickWeight: r.clickWeights[c],
        }).clickLevel,
    );
    // each frame strikes from the columns it wrote, after the one before them; a frame without new columns, nothing
    const frameOf = new Array<number>(levels.length).fill(-1);
    let from = 0;
    r.heads.forEach((head, i) => {
      const expected = head > from ? clickStrike(levels.slice(from, head), from > 0 ? levels[from - 1] : 0) : null;
      assert.equal(r.strikes[i], expected, `${modality}: frame ${i}, columns ${from}..${head}`);
      for (let c = from; c < head; c++) frameOf[c] = i;
      from = head;
    });
    // the valve clicks: runs of columns whose click level passes 0.3. Following the newest column of each frame alone,
    // the sound heard one in five on average at 30 frames/s
    let events = 0;
    let struck = 0;
    for (let c = 0; c < levels.length; c++) {
      if (!(levels[c]! > 0.3) || (c > 0 && levels[c - 1]! > 0.3)) continue;
      events++;
      let start = c;
      while (start > 0 && levels[start - 1]! > 0) start--;
      if ((r.strikes[frameOf[start]!] ?? 0) > 0) struck++;
    }
    // At 65 bpm (rrS = 0.923 s), 1.9 s contains 2 beats = 4 physical mitral valve clicks (2 MVO + 2 MVC).
    assert.ok(events >= 4, `${modality}: ${events} clicks`);
    assert.equal(struck, events, `${modality}: ${struck} of ${events} clicks struck`);
  }
});

test('the valve clicks follow the strip across its wrap, and a backlog is heard from its newest quarter', () => {
  // 3.5 s of a 480-column strip that holds 2 s; 12 frames the main thread did not take leave 144 columns, over its 120
  const core = new SimulatorCore(caseDef, {
    ...a4c,
    modality: 'pw',
    cursorThetaRad: mitral.thetaRad,
    gateDepthCm: mitral.rCm,
    spectral: spectralDefaultsFor('pw'),
  });
  try {
    let from = 0;
    let compared = 0;
    let struck = 0;
    let backlog = 0;
    for (let i = 0; i < 70; i++) {
      const out = core.step(0.05, i < 45 || i >= 57);
      if (!out) continue;
      const st = core.spectralStrip;
      const input = dopplerAudioInput(out);
      const level = (head: number): number => {
        const col = head % st.cols;
        const column = st.data!.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
        return computeDopplerAudioFrame(column, input.vMin, input.vMax, input.f0Hz, {
          ...input.opts,
          clickWeight: st.clickWeights![col],
        }).clickLevel;
      };
      const to = st.head;
      const lo = Math.max(from, to - st.cols / 4);
      if (lo > from) backlog++;
      from = to;
      if (!input.column || to <= lo) continue;
      const levels: number[] = [];
      for (let head = lo; head < to; head++) levels.push(level(head));
      assert.equal(input.clickStrike, clickStrike(levels, lo > 0 ? level(lo - 1) : 0), `frame ${i}: ${lo}..${to}`);
      compared++;
      if (input.clickStrike! > 0) struck++;
    }
    const { cols, head } = core.spectralStrip;
    assert.ok(cols === 480 && head > 1.5 * cols, `${head} columns of ${cols}`);
    assert.equal(backlog, 1);
    // Across 3.5 s at 65 bpm with a 0.6 s backlog drop, 6 physical mitral valve clicks remain in the heard window.
    assert.ok(compared >= 55 && struck >= 6, `${compared} frames, ${struck} struck`);
  } finally {
    core.dispose();
  }
});

test('a frozen strip is silent', () => {
  const live: SimInput = {
    ...a4c,
    modality: 'pw',
    cursorThetaRad: mitral.thetaRad,
    gateDepthCm: mitral.rCm,
    spectral: { ...spectralDefaultsFor('pw'), powerDb: -10 },
  };
  const core = new SimulatorCore(caseDef, live);
  try {
    for (let i = 0; i < 4; i++) core.step(0.05);
    core.setInput({ ...live, frozen: true });
    const out = core.step(0.05);
    assert.ok(out?.frozen && out.spectrumColumn);
    const input = dopplerAudioInput(out);
    assert.equal(input.column, null);
    assert.equal(input.clickStrike, 0);
    assert.equal(input.opts.signalPower, 1);
  } finally {
    core.dispose();
  }
});

test('CW at −20 dB: the beats the ray cache serves keep the power of the beat that filled it, without compounding it', () => {
  const full = strip('cw', 0);
  const low = strip('cw', -20);
  assert.ok(mean(low.peaks) < 0.8 * mean(full.peaks), `envelope ${mean(full.peaks)} → ${mean(low.peaks)}`);
  assert.ok(withFlow(low) < 0.8 * withFlow(full), `columns with an envelope ${withFlow(full)} → ${withFlow(low)}`);
  // the first beat computes every phase bin of the CW ray and caches its raw spectrum; the second reads it back. Were
  // the power applied to the cached bins, the second beat would fall by the power again (×0.01 at −20 dB).
  const beat = (r: StripRun, k: number): number =>
    mean(r.peaks.filter((_, c) => r.times[c]! >= k * r.rrS && r.times[c]! < (k + 1) * r.rrS));
  for (const r of [full, low]) {
    const ratio = beat(r, 1) / beat(r, 0);
    assert.ok(Math.abs(ratio - 1) < 0.1, `second beat / first beat ${ratio}`);
  }
});

/** e′ (cm/s) the console auto-measures on 2.35 s of TDI strip at the `target` annulus it targets itself, at `powerDb`. */
function tdiEPrime(target: 'tdi-septal' | 'tdi-lateral', powerDb: number): number {
  const core = new SimulatorCore(caseDef, a4c);
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const gate = core.request({ kind: 'autoDopplerTarget', target });
    assert.ok(gate?.kind === 'autoDopplerTarget' && gate.result.ok, `${target} should be reachable from A4C`);
    const tdi: SimInput = {
      ...a4c,
      modality: 'tdi',
      cursorThetaRad: gate.result.thetaRad,
      gateDepthCm: gate.result.rCm,
      spectral: { ...spectralDefaultsFor('tdi'), powerDb },
    };
    core.setInput(tdi);
    for (let i = 0; i < 47; i++) core.step(0.05);
    core.setInput({ ...tdi, frozen: true });
    core.step(0.05);
    const res = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
    assert.ok(
      res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tdi-e-prime',
      `${target} at ${powerDb} dB: ${JSON.stringify(res)}`,
    );
    return Math.abs(res.result.ePrime.velocityMps) * 100;
  } finally {
    core.dispose();
  }
}

test('TDI: the annular e′ of the normal case auto-measures at −20 dB within 3 % of full power on both walls', () => {
  // The myocardium outscatters blood by 30 dB (spectralSampler.ts, TDI_TISSUE_POWER): at −20 dB of Doppler power the
  // annular echo keeps against the envelope's receiver noise about the margin it had at full power with the former
  // 11 dB, as on a console. With those 11 dB the lateral e′ fell from 14.1 to 13.0 cm/s (−8 %). The screen keeps its
  // calibration and dims at −20 dB as before: the rim the e′ was read on lost one velocity bin there on the septum
  // (11.17 → 10.86 cm/s, −2.8 %); the dense band it is read on now keeps it (10.70 → 10.76 cm/s).
  for (const target of ['tdi-septal', 'tdi-lateral'] as const) {
    const full = tdiEPrime(target, 0);
    const low = tdiEPrime(target, -20);
    assert.ok(Math.abs(low / full - 1) <= 0.03, `${target}: e′ ${full.toFixed(2)} → ${low.toFixed(2)} cm/s at −20 dB`);
  }
});

/**
 * The severe AS jet on CW from A5C, the cursor aimed by the console's targeting, after 2.6 s: the column-peak p95 of the
 * displayed strip in dB at 0 dB gain (the display spans 42 dB, white at +5: `displaySpectrum`) and the auto Vmax. `cwDepthCm` is the depth
 * the click set on the CW line, `focusCm` the 2D focus, which CW mode does not show.
 */
function cwJet(focusCm: number, cwDepthCm?: number): { p95Db: number; vmaxMps: number } {
  const asCase = loadCaseById('aortic-stenosis-severe');
  const { heart, thorax } = buildCaseModels(asCase, REST_PATIENT);
  const base: SimInput = {
    ...baseInput(),
    probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  base.settings = { ...base.settings, focusCm };
  const core = new SimulatorCore(asCase, base);
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const aim = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
    assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok, 'the AS jet should be reachable from A5C');
    core.setInput({
      ...base,
      modality: 'cw',
      spectral: { ...spectralDefaultsFor('cw') },
      cursorThetaRad: aim.result.thetaRad,
      gateDepthCm: cwDepthCm ?? aim.result.rCm,
    });
    for (let i = 0; i < 52; i++) core.step(0.05);
    const s = core.spectralStrip;
    const peaks: number[] = [];
    for (let c = 0; c < Math.min(s.cols, s.head); c++) {
      let peak = -Infinity;
      for (let b = 0; b < SPECTRAL_BINS; b++) peak = Math.max(peak, (s.display![c * SPECTRAL_BINS + b]! - 1) * 42 + 5);
      peaks.push(peak);
    }
    peaks.sort((a, b) => a - b);
    const trace = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' });
    assert.ok(trace?.kind === 'autoTraceBeat' && trace.result.ok, JSON.stringify(trace));
    return { p95Db: peaks[Math.floor(0.95 * peaks.length)]!, vmaxMps: trace.result.vmaxMps };
  } finally {
    core.dispose();
  }
}

test('CW focuses at the depth set on its cursor, not at the hidden 2D focus', () => {
  // With the 2D focus, the severe AS jet (cursor at 12 cm) drew a column-peak p95 of 0.6 dB with that focus at 3 cm and
  // 7.5 dB at 12 cm, while the CW cursor depth changed nothing. At the cursor depth: 7.2 dB at any 2D focus; a click at
  // 4 cm defocuses the jet to 2.5 dB. The Vmax reads 4.16–4.17 m/s throughout.
  const shallow2d = cwJet(3);
  const deep2d = cwJet(12);
  assert.ok(Math.abs(shallow2d.p95Db - deep2d.p95Db) < 1, `2D focus 3 → 12 cm: ${shallow2d.p95Db} → ${deep2d.p95Db} dB`);
  const near = cwJet(12, 4);
  assert.ok(deep2d.p95Db - near.p95Db >= 3, `CW focus 12 → 4 cm: ${deep2d.p95Db} → ${near.p95Db} dB`);
  for (const r of [shallow2d, near]) {
    assert.ok(Math.abs(r.vmaxMps / deep2d.vmaxMps - 1) <= 0.02, `Vmax ${deep2d.vmaxMps} vs ${r.vmaxMps} m/s`);
  }
});

/**
 * A PW gate on the lateral mitral annulus of the normal case (the console's own TDI target, 10.35 cm) after 2.6 s at the
 * wall filter `wallFilterMps` and a 1 m/s scale: the p95 over columns of the brightest displayed dB (white at +5, 42 dB
 * span) in the 12–20 cm/s band, where the annular wall moves in early diastole.
 */
function pwWallThumpDb(wallFilterMps: number): number {
  const normal = loadCaseById('normal-excellent');
  const { heart, thorax } = buildCaseModels(normal, REST_PATIENT);
  const base: SimInput = {
    ...baseInput(),
    probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
    modality: '2d',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  const core = new SimulatorCore(normal, base);
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const gate = core.request({ kind: 'autoDopplerTarget', target: 'tdi-lateral' });
    assert.ok(gate?.kind === 'autoDopplerTarget' && gate.result.ok, 'the lateral annulus should be reachable from A4C');
    const pw: SimInput = {
      ...base,
      modality: 'pw',
      cursorThetaRad: gate.result.thetaRad,
      gateDepthCm: gate.result.rCm,
      spectral: { ...spectralDefaultsFor('pw'), wallFilterMps, scaleMps: 1 },
    };
    core.setInput(pw);
    for (let i = 0; i < 52; i++) core.step(0.05);
    const eff = effectiveSpectralSettings({
      modality: 'pw',
      spectral: pw.spectral,
      color: pw.color,
      depthCm: pw.settings.depthCm,
      gateDepthCm: pw.gateDepthCm,
      frequencyMHz: pw.settings.frequencyMHz,
      aliasing: true,
    });
    const { vMin, vMax } = spectralRange(eff);
    const s = core.spectralStrip;
    const peaks: number[] = [];
    for (let c = 0; c < Math.min(s.cols, s.head); c++) {
      let peak = -Infinity;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = Math.abs(vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin));
        if (v >= 0.12 && v < 0.2) peak = Math.max(peak, (s.display![c * SPECTRAL_BINS + b]! - 1) * 42 + 5);
      }
      peaks.push(peak);
    }
    peaks.sort((a, b) => a - b);
    return peaks[Math.floor(0.95 * peaks.length)]!;
  } finally {
    core.dispose();
  }
}

test('PW on the moving annulus shows the wall thump at its true speed until the wall filter is raised above it', () => {
  // The PW myocardial clutter was capped under ±5.8 cm/s, inside the stop band of the default 8 cm/s filter: the
  // 12–20 cm/s band stayed black (−30.1 dB) at any filter. At the wall's true speed it reads −3.6 dB at 8 cm/s,
  // −16.3 at 15 and −30.7 at 25, the textbook thump a higher wall filter removes.
  const thump = pwWallThumpDb(0.08);
  assert.ok(thump > -10, `12–20 cm/s band at WF 8 cm/s: ${thump.toFixed(1)} dB`);
  const filtered = pwWallThumpDb(0.25);
  assert.ok(filtered < -25, `12–20 cm/s band at WF 25 cm/s: ${filtered.toFixed(1)} dB`);
});

/**
 * PW column-peak p95 (displayed dB, white at +5, 42 dB span) of the hepatic vein of the normal case through the liver
 * from the subcostal IVC view, at each transmit frequency. The gate sits mid-vein on the line that crosses most of it on
 * the 2.5 MHz frame (6.8 cm), with a 4 cm/s wall filter and a 0.6 m/s scale, after 2.6 s.
 */
function hepaticVeinPwDb(frequenciesMHz: readonly number[]): number[] {
  const normal = loadCaseById('normal-excellent');
  const { heart, thorax } = buildCaseModels(normal, REST_PATIENT);
  const probe = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
  const at = (frequencyMHz: number): SimInput => {
    const base: SimInput = {
      ...baseInput(),
      probe,
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    base.settings = { ...base.settings, frequencyMHz, harmonics: false };
    return base;
  };
  let thetaRad = 0;
  let rCm = 0;
  const scout = new SimulatorCore(normal, at(2.5));
  try {
    let out = null;
    for (let i = 0; i < 18; i++) out = scout.step(0.05) ?? out;
    assert.ok(out, 'the subcostal frame should render');
    const { lines, samples, sectorRad, depthCm } = out.polar;
    let best: number[] = [];
    let bestLine = -1;
    for (let li = 0; li < lines; li++) {
      const hits: number[] = [];
      for (let si = 0; si < samples; si++) if (out.structure[li * samples + si] === Structure.HepaticVein) hits.push(si);
      if (hits.length > best.length) [best, bestLine] = [hits, li];
    }
    assert.ok(bestLine >= 0, 'the hepatic vein should be in the subcostal IVC frame');
    thetaRad = ((bestLine + 0.5) / lines - 0.5) * sectorRad;
    rCm = ((best[best.length >> 1]! + 0.5) / samples) * depthCm;
  } finally {
    scout.dispose();
  }
  return frequenciesMHz.map((f) => {
    const core = new SimulatorCore(normal, at(f));
    try {
      for (let i = 0; i < 18; i++) core.step(0.05);
      core.setInput({
        ...at(f),
        modality: 'pw',
        cursorThetaRad: thetaRad,
        gateDepthCm: rCm,
        spectral: { ...spectralDefaultsFor('pw'), scaleMps: 0.6, wallFilterMps: 0.04 },
      });
      for (let i = 0; i < 52; i++) core.step(0.05);
      const s = core.spectralStrip;
      const peaks: number[] = [];
      for (let c = 0; c < Math.min(s.cols, s.head); c++) {
        let peak = -Infinity;
        for (let b = 0; b < SPECTRAL_BINS; b++) peak = Math.max(peak, (s.display![c * SPECTRAL_BINS + b]! - 1) * 42 + 5);
        peaks.push(peak);
      }
      peaks.sort((a, b) => a - b);
      return peaks[Math.floor(0.95 * peaks.length)]!;
    } finally {
      core.dispose();
    }
  });
}

test('a higher frequency weakens deep Doppler through tissue, as it darkens the 2D', () => {
  // The soft-tissue loss was compensated at the transmit frequency, so it cancelled at every frequency and only the
  // Rayleigh f⁴ gain was left: the hepatic vein read −8.6 dB at 2.5 MHz and −6.5 dB at 3.5 MHz while the 2D at that
  // depth darkened (grey 102 → 79). Compensated at 2.5 MHz it reads −8.6 / −13.2 dB, and −7.7 dB at 1.5 MHz.
  const [low, ref, high] = hepaticVeinPwDb([1.5, 2.5, 3.5]) as [number, number, number];
  assert.ok(ref - high >= 3, `hepatic vein PW p95 2.5 → 3.5 MHz: ${ref.toFixed(1)} → ${high.toFixed(1)} dB`);
  assert.ok(low >= ref, `hepatic vein PW p95 1.5 vs 2.5 MHz: ${low.toFixed(1)} vs ${ref.toFixed(1)} dB`);
});
