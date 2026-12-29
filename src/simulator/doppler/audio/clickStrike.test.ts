import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { CLICK_SIGMA_S, SPECTRAL_BINS, spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { scheduleClick, type ClickParam } from './dopplerAudio';
import {
  clickStrike,
  computeDopplerAudioFrame,
  dopplerAudioInput,
  stripClickStrike,
  weightToClickLevel,
} from './dopplerAudioModel';

/** An AudioParam that records its automation. */
function recorder(): ClickParam & { events: Array<[string, ...number[]]> } {
  const events: Array<[string, ...number[]]> = [];
  return {
    events,
    cancelScheduledValues: (t) => events.push(['cancel', t]),
    setValueAtTime: (v, t) => events.push(['set', v, t]),
    setTargetAtTime: (v, t, tau) => events.push(['target', v, t, tau]),
  };
}

test('clickStrike: the loudest click run that begins among the new columns, 0 when none begins', () => {
  assert.equal(clickStrike([]), 0);
  assert.equal(clickStrike([0, 0, 0]), 0);
  assert.equal(clickStrike([0, 1, 0.45, 0]), 1);
  // two runs begin in one frame: one strike, at the louder
  assert.equal(clickStrike([0.3, 0, 0, 0.6, 0]), 0.6);
  // a run struck with the previous frame is not struck again; one that begins after it is
  assert.equal(clickStrike([1, 0, 0], 1), 0);
  assert.equal(clickStrike([1, 1, 1], 0.9), 0);
  assert.equal(clickStrike([1, 0, 0.4, 0], 1), 0.4);
  // the column before belongs to no run: a run at the first new column begins here
  assert.equal(clickStrike([0.7, 0], 0), 0.7);
});

test('seven valve clicks across 30 Hz frames are struck seven times, once each, whatever the phase of the frames', () => {
  // 456 columns of 4.17 ms (1.9 s at 50 mm/s) with seven clicks 1 to 3 columns wide; a frame brings 8 columns
  const levels = new Array<number>(456).fill(0);
  const clicks: Array<[number, number[]]> = [
    [26, [1, 0.45, 0.43]],
    [100, [1, 1]],
    [119, [1, 1]],
    [227, [1, 1]],
    [255, [1]],
    [346, [1, 1]],
    [452, [1, 1]],
  ];
  for (const [at, run] of clicks) run.forEach((l, k) => (levels[at + k] = l));
  const perFrame = 8;
  let newestHeard = 0;
  for (let phase = 0; phase < perFrame; phase++) {
    const param = recorder();
    for (let from = -phase; from < levels.length; from += perFrame) {
      const lo = Math.max(0, from);
      const hi = Math.min(levels.length, from + perFrame);
      if (hi <= lo) continue;
      const strike = clickStrike(levels.slice(lo, hi), lo > 0 ? levels[lo - 1] : 0);
      scheduleClick(param, hi, strike, levels[hi - 1]!);
      if (levels[hi - 1]! > 0) newestHeard++;
    }
    const strikes = param.events.filter((e) => e[0] === 'set');
    assert.equal(strikes.length, clicks.length, `phase ${phase}`);
    assert.ok(strikes.every((e) => e[1]! > 0), `phase ${phase}`);
  }
  // following the newest column of each frame alone, as before, heard a quarter of them
  assert.equal(newestHeard / (perFrame * clicks.length), 0.25);
});

test('scheduleClick: a strike is a one-shot falling within a few ms; between strikes the channel follows the newest column', () => {
  const struck = recorder();
  scheduleClick(struck, 10, 0.5, 1);
  assert.deepEqual(struck.events[0], ['cancel', 10]);
  const [, peak, at] = struck.events[1]!;
  assert.equal(struck.events[1]![0], 'set');
  assert.equal(at, 10);
  assert.ok(Math.abs(peak! - 0.5 * 0.28) < 1e-12);
  const [kind, target, start, tau] = struck.events[2]!;
  assert.equal(kind, 'target');
  assert.equal(target, 0);
  // the click is over (−40 dB) within 25 ms, well inside a 33 ms frame
  assert.ok(start! >= 10 && start! - 10 + 4.6 * tau! < 0.025, `${start} ${tau}`);
  assert.equal(struck.events.length, 3);

  const held = recorder();
  scheduleClick(held, 3, 0, 0.9);
  assert.equal(held.events.length, 2);
  assert.equal(held.events[1]![0], 'target');
  assert.ok(Math.abs(held.events[1]![1]! - 0.9 * 0.28) < 1e-12);

  const quiet = recorder();
  scheduleClick(quiet, 3, 0, 0);
  assert.deepEqual(quiet.events[1]!.slice(0, 3), ['target', 0, 3]);
});

/** The events an AudioParam keeps of a recording: `cancelScheduledValues(t)` drops those scheduled at t or later. */
function kept(events: Array<[string, ...number[]]>): Array<[string, ...number[]]> {
  const live: Array<[string, ...number[]]> = [];
  for (const e of events) {
    if (e[0] !== 'cancel') live.push(e);
    else for (let i = live.length - 1; i >= 0; i--) if (live[i]![2]! >= e[1]!) live.splice(i, 1);
  }
  return live;
}

test('scheduleClick: a frame delivered back to back with a strike (same now) does not cancel it', () => {
  const param = recorder();
  const struckAt = scheduleClick(param, 5, 0.8, 0);
  assert.equal(struckAt, 5);
  // the next frame, handled in the same audio block: it follows after the strike's hold
  assert.equal(scheduleClick(param, 5, 0, 0, struckAt), 5);
  const strike = kept(param.events).filter((e) => e[0] === 'set');
  assert.deepEqual(strike, [['set', 0.8 * 0.28, 5]]);
  const follow = param.events.at(-1)!;
  assert.equal(follow[0], 'target');
  assert.ok(follow[2]! > 5 && follow[2]! < 5.005, `${follow[2]}`);
  // a frame later the channel follows from now, as without a strike
  scheduleClick(param, 5.033, 0, 0.5, struckAt);
  assert.deepEqual(param.events.at(-2), ['cancel', 5.033]);
  assert.deepEqual(param.events.at(-1)!.slice(0, 3), ['target', 0.5 * 0.28, 5.033]);
  // unaware of the strike, the same follow would have cut it before it sounded
  const naive = recorder();
  scheduleClick(naive, 5, 0.8, 0);
  scheduleClick(naive, 5, 0, 0);
  assert.equal(kept(naive.events).filter((e) => e[0] === 'set').length, 0);
});

test('stripClickStrike reads each new column as the sound reads it', () => {
  const vMin = -1;
  const vMax = 1;
  const f0Hz = 2.5e6;
  const opts = { aliasing: true, prfHz: 6000, wallFilterMps: 0.05 };
  // a laminar column: a narrow band of flow; a click column: the whole scale lit
  const laminar = new Float32Array(SPECTRAL_BINS);
  for (let b = 40; b < 46; b++) laminar[b] = 0.8;
  const click = new Float32Array(SPECTRAL_BINS).fill(0.8);
  const level = (c: Float32Array): number => computeDopplerAudioFrame(c, vMin, vMax, f0Hz, opts).clickLevel;
  assert.equal(level(laminar), 0);
  assert.ok(level(click) > 0.9);

  assert.equal(stripClickStrike({ before: null, columns: [] }, vMin, vMax, f0Hz, opts), 0);
  assert.equal(stripClickStrike({ before: null, columns: [laminar, laminar] }, vMin, vMax, f0Hz, opts), 0);
  assert.equal(
    stripClickStrike({ before: laminar, columns: [laminar, click, laminar] }, vMin, vMax, f0Hz, opts),
    level(click),
  );
  // the click began with the previous frame: struck then, not again
  assert.equal(stripClickStrike({ before: click, columns: [click, laminar] }, vMin, vMax, f0Hz, opts), 0);
  // the Doppler power reaches the click as it reaches the sound of its column
  const reduced = { ...opts, signalPower: 0.25 };
  assert.equal(
    stripClickStrike({ before: null, columns: [click] }, vMin, vMax, f0Hz, reduced),
    computeDopplerAudioFrame(click, vMin, vMax, f0Hz, reduced).clickLevel,
  );

  // Physical clickWeights take precedence over occupancyClick: a turbulent full-scale column with
  // clickWeight=0 strikes 0, while a real clickWeight scales once by sqrt(signalPower).
  assert.equal(
    stripClickStrike(
      { before: null, columns: [click, click], beforeClickWeight: 0, clickWeights: [0, 0] },
      vMin,
      vMax,
      f0Hz,
      opts,
    ),
    0,
  );
  assert.equal(
    stripClickStrike(
      { before: click, columns: [laminar, laminar], beforeClickWeight: 0, clickWeights: [0.03, 0.5] },
      vMin,
      vMax,
      f0Hz,
      reduced,
    ),
    weightToClickLevel(0.5, 0.25),
  );
});

test('weightToClickLevel applies unscaled deadzone before sqrt(signalPower) and scales once in both audio paths', () => {
  assert.equal(weightToClickLevel(0, 1), 0);
  assert.equal(weightToClickLevel(0.049, 1), 0);
  assert.ok(Math.abs(weightToClickLevel(0.5, 1) - 0.7) < 1e-12);
  assert.equal(weightToClickLevel(1.0, 1), 1);

  // Deadzone is applied to unscaled clickWeight BEFORE sqrt(signalPower), so -20 dB clicks are not muted
  const atMinus20Db = weightToClickLevel(0.08, 0.01);
  assert.ok(
    Math.abs(atMinus20Db - 0.08 * 1.4 * 0.1) < 1e-12,
    `expected unmuted -20 dB click, got ${atMinus20Db}`,
  );
  assert.equal(weightToClickLevel(0.04, 0.01), 0);

  // Both full-power computeDopplerAudioFrame and reducedPowerFrame use weightToClickLevel once
  const turbulent = new Float32Array(SPECTRAL_BINS).fill(0.85);
  const fullZero = computeDopplerAudioFrame(turbulent, -5, 5, 2.5e6, {
    aliasing: false,
    wallFilterMps: 0.2,
    signalPower: 1,
    clickWeight: 0,
  });
  const lowZero = computeDopplerAudioFrame(turbulent, -5, 5, 2.5e6, {
    aliasing: false,
    wallFilterMps: 0.2,
    signalPower: 0.1,
    clickWeight: 0,
  });
  assert.equal(fullZero.clickLevel, 0, 'full-power turbulent column with clickWeight=0 must produce 0 click');
  assert.equal(lowZero.clickLevel, 0, 'reducedPowerFrame turbulent column with clickWeight=0 must produce 0 click');

  const fullReal = computeDopplerAudioFrame(turbulent, -5, 5, 2.5e6, {
    aliasing: false,
    wallFilterMps: 0.2,
    signalPower: 1,
    clickWeight: 0.5,
  });
  const lowReal = computeDopplerAudioFrame(turbulent, -5, 5, 2.5e6, {
    aliasing: false,
    wallFilterMps: 0.2,
    signalPower: 0.1,
    clickWeight: 0.5,
  });
  assert.ok(Math.abs(fullReal.clickLevel - weightToClickLevel(0.5, 1)) < 1e-12);
  assert.ok(
    Math.abs(lowReal.clickLevel - fullReal.clickLevel * Math.sqrt(0.1)) < 1e-12,
    `reducedPowerFrame clickLevel (${lowReal.clickLevel}) must scale once by sqrt(0.1)`,
  );
});

test('clickStrike re-strikes on sharp Gaussian rise across 30 Hz frame boundaries without losing peaks', () => {
  // Synthetic 2 ms Gaussian (CLICK_SIGMA_S) sampled at 50 mm/s (4.17 ms/col) and 100 mm/s (2.08 ms/col)
  // across 40 sub-column phase offsets and all 8 frame-boundary alignments: peaks must not be swallowed.
  for (const dtCol of [2 / 480, 1 / 480]) {
    let weakOnly = 0;
    const offsets = 40;
    for (let k = 0; k < offsets; k++) {
      const tCenter = 0.08 + (k / offsets) * dtCol;
      const nCols = 48;
      const levels = new Float64Array(nCols);
      for (let c = 0; c < nCols; c++) {
        const dt = c * dtCol - tCenter;
        const w = Math.exp(-0.5 * (dt / CLICK_SIGMA_S) ** 2);
        levels[c] = weightToClickLevel(w, 1);
      }
      // Split right before the peak column to force worst-case frame boundary between leading tail and peak.
      // With re-strike ratio 2.5, a unit peak can never be reduced below 1/2.5 = 0.40 at any split phase.
      let peakCol = 0;
      for (let c = 1; c < nCols; c++) if (levels[c]! > levels[peakCol]!) peakCol = c;
      const strike1 = clickStrike(levels.subarray(0, peakCol), 0);
      const strike2 = clickStrike(levels.subarray(peakCol), peakCol > 0 ? levels[peakCol - 1]! : 0);
      if (Math.max(strike1, strike2) < 0.4) weakOnly++;
    }
    assert.equal(
      weakOnly,
      0,
      `dt=${(dtCol * 1000).toFixed(2)} ms: Gaussian worst-case boundary split dropped below 0.40 in ${weakOnly}/${offsets} offsets`,
    );
  }
});

test('HIGH-tier clinical audio click regression: 0 fake TDI clicks, 0 click runs > 4 cols, crisp real CW clicks preserved', () => {
  interface Scenario {
    label: string;
    caseId: string;
    viewId: string;
    focus?: 'mr';
    target: 'av-cw' | 'mitral-cw' | 'rv-s-prime';
    modality: 'cw' | 'tdi';
    powerDb: number;
    autoScale: boolean;
    expectClicks: boolean;
  }
  const scenarios: Scenario[] = [
    {
      label: 'AS CW auto-scaled',
      caseId: 'aortic-stenosis-severe',
      viewId: 'a5c',
      target: 'av-cw',
      modality: 'cw',
      powerDb: 0,
      autoScale: true,
      expectClicks: true,
    },
    {
      label: 'MVP MR CW auto-scaled',
      caseId: 'mvp-primary-mr',
      viewId: 'a4c',
      focus: 'mr',
      target: 'mitral-cw',
      modality: 'cw',
      powerDb: 0,
      autoScale: true,
      expectClicks: true,
    },
    {
      label: 'AS CW -10 dB auto-scaled',
      caseId: 'aortic-stenosis-severe',
      viewId: 'a5c',
      target: 'av-cw',
      modality: 'cw',
      powerDb: -10,
      autoScale: true,
      expectClicks: true,
    },
    {
      label: 'Normal RV S prime TDI',
      caseId: 'normal-excellent-window',
      viewId: 'a4c',
      target: 'rv-s-prime',
      modality: 'tdi',
      powerDb: 0,
      autoScale: false,
      expectClicks: false,
    },
  ];

  const peakStrikes = new Map<string, number>();

  interface ScenarioGroup {
    caseId: string;
    viewId: string;
    focus?: 'mr';
    target: 'av-cw' | 'mitral-cw' | 'rv-s-prime';
    runs: Scenario[];
  }
  const groups: ScenarioGroup[] = [
    {
      caseId: 'aortic-stenosis-severe',
      viewId: 'a5c',
      target: 'av-cw',
      runs: [scenarios[0]!, scenarios[2]!],
    },
    {
      caseId: 'mvp-primary-mr',
      viewId: 'a4c',
      focus: 'mr',
      target: 'mitral-cw',
      runs: [scenarios[1]!],
    },
    {
      caseId: 'normal-excellent-window',
      viewId: 'a4c',
      target: 'rv-s-prime',
      runs: [scenarios[3]!],
    },
  ];

  for (const grp of groups) {
    const c = loadCaseById(grp.caseId);
    const init: SimInput = {
      ...baseInput(),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(c, init);
    try {
      const { heart, thorax } = core.models;
      let probe = canonicalControl(getViewTarget(grp.viewId), heart, thorax);
      const base: SimInput = { ...init, probe };
      core.setInput(base);
      if (grp.focus === 'mr') {
        const aimed = core.request({ kind: 'canonicalControl', viewId: grp.viewId, focus: 'mr' });
        if (aimed?.kind === 'canonicalControl') {
          probe = aimed.control;
          core.setInput({ ...base, probe });
        }
      }
      // Step a full beat in 2D to acquire target geometry
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: grp.target });
      assert.ok(
        tgt?.kind === 'autoDopplerTarget' && tgt.result.ok,
        `${grp.runs[0]!.label}: target ${grp.target} failed: ${JSON.stringify(tgt)}`,
      );
      const { thetaRad, rCm, recommendedBaselineShiftMps } = tgt.result;

      for (let runIdx = 0; runIdx < grp.runs.length; runIdx++) {
        const sc = grp.runs[runIdx]!;
        if (runIdx > 0) core.setInput({ ...base, probe, modality: '2d' });
        let spectral = {
          ...spectralDefaultsFor(sc.modality),
          powerDb: sc.powerDb,
          ...(recommendedBaselineShiftMps !== undefined
            ? { baselineShiftMps: recommendedBaselineShiftMps }
            : {}),
        };
        const stripInp = (sp: typeof spectral): SimInput => ({
          ...base,
          probe,
          quality: 'low',
          rendererBackend: 'atlas',
          modality: sc.modality,
          cursorThetaRad: thetaRad,
          gateDepthCm: rCm,
          spectral: sp,
        });
        core.setInput(stripInp(spectral));
        if (sc.autoScale) {
          for (let i = 0; i < 12; i++) core.step(0.10, false, { render2d: false });
          const scaled = core.request({ kind: 'autoStripScale', target: 'all' });
          if (scaled?.kind === 'autoStripScale' && scaled.setup) {
            spectral = {
              ...spectral,
              scaleMps: scaled.setup.scaleMps,
              baselineShiftMps: scaled.setup.baselineShiftMps,
            };
            core.setInput(stripInp(spectral));
          }
        }

        // Run ~1.8 s of spectral strip (keeping all columns in time order; spectrum & clickWeights are quality-tier invariant)
        let strikeCount = 0;
        let maxStrike = 0;
        let heldBuzzFrames = 0;
        let lastInput: ReturnType<typeof dopplerAudioInput> | null = null;
        for (let i = 0; i < 36; i++) {
          const out = core.step(0.05);
          if (!out) continue;
          const audio = dopplerAudioInput(out);
          lastInput = audio;
          assert.notEqual(
            audio.opts.clickWeight,
            undefined,
            `${sc.label}: live spectral frame must carry clickWeight into dopplerAudioInput`,
          );
          const frame = computeDopplerAudioFrame(
            audio.column,
            audio.vMin,
            audio.vMax,
            audio.f0Hz,
            audio.opts,
          );
          if ((audio.clickStrike ?? 0) > 0) {
            strikeCount++;
            maxStrike = Math.max(maxStrike, audio.clickStrike!);
          } else if (frame.clickLevel > 0 && (audio.opts.clickWeight ?? 0) < 0.05) {
            heldBuzzFrames++;
          }
        }
        assert.equal(heldBuzzFrames, 0, `${sc.label}: held channel leaked clickLevel without physical clickWeight`);
        assert.ok(lastInput, `${sc.label}: expected live spectral outputs`);

        const st = core.spectralStrip;
        const nCols = Math.min(st.cols, st.head);
        assert.ok(nCols > 200 && st.clickWeights, `${sc.label}: expected >200 columns, got ${nCols}`);
        let maxRun = 0;
        let curRun = 0;
        let activeCols = 0;
        const sigPower = lastInput.opts.signalPower ?? 1;
        for (let cIdx = 0; cIdx < nCols; cIdx++) {
          const w = st.clickWeights[cIdx]!;
          const lvl = weightToClickLevel(w, sigPower);
          if (lvl > 0) {
            activeCols++;
            curRun++;
            if (curRun > maxRun) maxRun = curRun;
          } else {
            curRun = 0;
          }
        }
        assert.ok(
          maxRun <= 4,
          `${sc.label}: click run length ${maxRun} exceeded 4 columns (turbulence buzz regression)`,
        );
        if (sc.expectClicks) {
          assert.ok(strikeCount >= 2, `${sc.label}: expected crisp real valve clicks, got ${strikeCount} strikes`);
          peakStrikes.set(sc.label, maxStrike);
        } else {
          assert.equal(activeCols, 0, `${sc.label}: TDI must have 0 click columns, got ${activeCols}`);
          assert.equal(strikeCount, 0, `${sc.label}: TDI must have 0 fake click strikes, got ${strikeCount}`);
        }
      }
    } finally {
      core.dispose();
    }
  }

  // AS CW -10 dB peak strike must scale cleanly by sqrt(0.1) vs full-power AS CW (no reducedPowerFrame leak or double scaling)
  const fullAs = peakStrikes.get('AS CW auto-scaled')!;
  const cutAs = peakStrikes.get('AS CW -10 dB auto-scaled')!;
  const ratio = cutAs / fullAs;
  assert.ok(
    Math.abs(ratio - Math.sqrt(0.1)) < 0.06,
    `AS CW -10 dB / 0 dB click strike ratio ${ratio.toFixed(3)} expected ~${Math.sqrt(0.1).toFixed(3)}`,
  );
});
