import assert from 'node:assert/strict';
import { it } from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput, SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { ViewAnalysis } from '@/simulator/view-recognition/viewQuality';

/** What the tutor shows from a frame message: its `tutorView`, absent when it is the `view` itself. */
const shown = (out: SimOutput): ViewAnalysis | null => out.tutorView ?? out.view;

it('the tutor shows one analysis per beat at a still probe, a new pose, gain or artifact setting within 5 frames, and scoring reads every analysis', () => {
  const input = baseInput({ quality: 'low' });
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
  try {
    const res = core.request({ kind: 'canonicalControl', viewId: 'psax-pm' });
    assert.ok(res?.kind === 'canonicalControl');
    // 1 cm caudal: shadow and papillary muscles come and go with the phase
    const probe = { ...res.control, v: res.control.v - 1 };
    core.setInput({ ...input, probe });
    const dt = 1 / 27;
    let tutor: ViewAnalysis | null = null;
    let raw: ViewAnalysis | null = null;
    let beat = -1;
    let tutorChanges = 0;
    let rawChanges = 0;
    let apart = 0;
    const beats = new Set<number>();
    for (let i = 0; i < 110; i++) {
      const out = core.step(dt);
      if (!out) continue;
      const b = out.beatIndex;
      if (i >= 5) beats.add(b);
      // the message carries the core's tutor analysis, and its raw one for scoring
      assert.equal(shown(out), core.tutorView, `frame ${i}`);
      assert.equal(out.view, core.lastView, `frame ${i}`);
      if (out.tutorView) {
        assert.notEqual(out.tutorView, out.view);
        apart++;
      }
      if (shown(out) !== tutor) {
        // past the arrival, the tutor changes only on the first frame of a new beat
        if (i >= 5) {
          assert.notEqual(b, beat, `frame ${i}`);
          tutorChanges++;
        }
        tutor = shown(out);
      }
      if (out.view !== raw) {
        if (i >= 5) rawChanges++;
        raw = out.view;
      }
      beat = b;
    }
    assert.ok(tutorChanges >= 2 && tutorChanges <= beats.size, `${tutorChanges} changes in ${beats.size} beats`);
    assert.ok(apart > 20, `${apart}`);
    // the scoring feed is every 5th frame, as before
    assert.ok(rawChanges >= 20, `${rawChanges}`);

    /** Steps until the message shows a fresh analysis (the raw one, new), or -1 after 6 frames. */
    const freshAfter = (next: SimInput, test: (a: ViewAnalysis) => boolean = () => true): number => {
      const before = core.tutorView;
      core.setInput(next);
      for (let i = 0; i < 6; i++) {
        const out = core.step(dt);
        const a = out && shown(out);
        if (a && a !== before && a === out.view && test(a)) return i;
      }
      return -1;
    };
    // a nudge: the tutor shows the new pose within 5 frames
    const nudged = { ...probe, u: probe.u + 0.3 };
    let n = freshAfter({ ...input, probe: nudged }, (a) => a.probe?.u === nudged.u);
    assert.ok(n >= 0 && n < 5, `pose shown after ${n}`);
    // a gain change, then an artifact-lab setting, at the same pose
    const darker = { ...input, probe: nudged, settings: { ...input.settings, gainDb: input.settings.gainDb - 12 } };
    n = freshAfter(darker);
    assert.ok(n >= 0 && n < 5, `gain shown after ${n}`);
    for (let i = 0; i < 40; i++) core.step(dt);
    n = freshAfter({ ...darker, artifactOverrides: { sideLobe: 0.5, mirror: 0, beamWidth: 0, clutter: 0.5 } });
    assert.ok(n >= 0 && n < 5, `artifact setting shown after ${n}`);
  } finally {
    core.dispose();
  }
});

it('does not reset or flash tutorAnalysis on tintMap or invertLR toggles, and refreshes immediately on HD zoom', () => {
  const input = baseInput({ quality: 'low' });
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
  try {
    const res = core.request({ kind: 'canonicalControl', viewId: 'psax-pm' });
    assert.ok(res?.kind === 'canonicalControl');
    const probe = { ...res.control, v: res.control.v - 1 };
    let current: SimInput = { ...input, probe };
    core.setInput(current);
    const dt = 1 / 27;

    // Advance past beat 0 so tutorAnalysis holds a beat-median analysis distinct from raw single-phase frames
    let out: SimOutput | null = null;
    for (let i = 0; i < 40; i++) {
      out = core.step(dt) ?? out;
      if (out && out.beatIndex >= 1 && out.tutorView && out.tutorView !== out.view) break;
    }
    assert.ok(out && out.beatIndex >= 1 && core.tutorView, 'expected settled beat-1 tutorAnalysis');
    const settledBeat = out.beatIndex;
    const settledTutor = core.tutorView;

    // Pure presentation toggles (tintMap, invertLR) and smoothing/filter controls (sri, edgeEnhance, persistence)
    // must not restart tutorAnalysis or flash mid-beat
    let checkedSameBeat = 0;
    for (const patch of [
      { tintMap: 'sepia' as const },
      { invertLR: true },
      { tintMap: 'cool-blue' as const, invertLR: false },
      { sri: 0.8 },
      { edgeEnhance: 0.4 },
      { persistence: 0.6 },
    ]) {
      current = { ...current, settings: { ...current.settings, ...patch } };
      core.setInput(current);
      const next = core.step(dt);
      assert.ok(next);
      assert.equal(next.beatIndex, settledBeat, 'expected presentation/filter toggles to execute within settledBeat');
      assert.equal(
        shown(next),
        settledTutor,
        `presentation/filter toggle ${JSON.stringify(patch)} flashed tutorAnalysis mid-beat`,
      );
      assert.equal(core.tutorView, settledTutor);
      checkedSameBeat++;
    }
    assert.equal(checkedSameBeat, 6);

    // HD Write-Zoom alters the polar grid: must reset analysisCounter and refresh immediately on frame 0
    const beforeZoom = core.tutorView;
    current = { ...current, settings: { ...current.settings, zoom: 1.8 } };
    core.setInput(current);
    const zoomed = core.step(dt);
    assert.ok(zoomed);
    assert.notEqual(shown(zoomed), beforeZoom, 'HD zoom change must immediately refresh tutorAnalysis');
    assert.equal(shown(zoomed), zoomed.view, 'fresh HD zoom analysis should appear on frame 0 with zero stale lag');
  } finally {
    core.dispose();
  }
});

it('adapts analysis stride to formed cadence in Color Doppler HIGH (tamponade 112 bpm has zero starved beats and HOCM-SAM stabilizes cleanly)', () => {
  const tampBase = loadCaseById('pericardial-effusion-tamponade');
  const tamp112 = {
    ...tampBase,
    rhythm: { ...tampBase.rhythm, heartRateBpm: 112 },
  };
  const runColorHigh = (caseDef: typeof tamp112, totalSteps: number) => {
    const inp = baseInput({
      modality: 'color',
      quality: 'high',
      rendererBackend: 'atlas',
      display: { width: 256, height: 220 },
    });
    const core = new SimulatorCore(caseDef, inp);
    try {
      const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(res?.kind === 'canonicalControl');
      core.setInput({ ...inp, probe: res.control });
      const dt = 1 / 30;
      const analysesByBeat = new Map<number, number>();
      let prevRaw: ViewAnalysis | null = null;
      let prevTutor: ViewAnalysis | null = null;
      let prevBeat = -1;
      let tutorChanges = 0;
      let lastBeat = -1;
      let formedFrames = 0;
      for (let i = 0; i < totalSteps; i++) {
        const out = core.step(dt);
        if (!out) continue;
        formedFrames++;
        const b = out.beatIndex;
        lastBeat = b;
        if (!analysesByBeat.has(b)) analysesByBeat.set(b, 0);
        if (out.view && out.view !== prevRaw) {
          analysesByBeat.set(b, (analysesByBeat.get(b) ?? 0) + 1);
          prevRaw = out.view;
        }
        const t = shown(out);
        if (t !== prevTutor) {
          if (prevTutor !== null) {
            assert.notEqual(b, prevBeat, `${caseDef.id}: tutorAnalysis jumped mid-beat ${b} at step ${i}`);
            tutorChanges++;
          }
          prevTutor = t;
        }
        prevBeat = b;
      }
      // Check every completed beat (exclude the in-progress final beat)
      const completed = [...analysesByBeat.entries()]
        .filter(([b]) => b < lastBeat)
        .sort((a, b) => a[0] - b[0]);
      return { completed, tutorChanges, formedFrames, finalTutor: core.tutorView };
    } finally {
      core.dispose();
    }
  };

  // Tamponade at 112 bpm (~0.536 s RR) in Color Doppler HIGH (~5.8 Hz formed cadence): stride adapts to 1
  const tamp = runColorHigh(tamp112, 85);
  assert.ok(tamp.completed.length >= 3, `expected >= 3 complete beats in tamponade-112bpm, got ${tamp.completed.length}`);
  const starvedTamp = tamp.completed.filter(([, count]) => count < 2);
  assert.equal(
    starvedTamp.length,
    0,
    `tamponade-112bpm Color HIGH had starved beats (< 2 analyses/beat): ${JSON.stringify(tamp.completed)}`,
  );
  assert.ok(tamp.tutorChanges >= 2, `expected beat-boundary tutor updates in tamponade, got ${tamp.tutorChanges}`);
  assert.ok(tamp.finalTutor && tamp.finalTutor.score > 0);

  // HOCM-SAM in Color Doppler HIGH: every beat analyzed >= 2 times and tutor updates strictly on beat boundaries
  const hocm = runColorHigh(loadCaseById('hocm-sam'), 105);
  assert.ok(hocm.completed.length >= 3, `expected >= 3 complete beats in hocm-sam, got ${hocm.completed.length}`);
  const starvedHocm = hocm.completed.filter(([, count]) => count < 2);
  assert.equal(
    starvedHocm.length,
    0,
    `hocm-sam Color HIGH had starved beats (< 2 analyses/beat): ${JSON.stringify(hocm.completed)}`,
  );
  assert.ok(hocm.tutorChanges >= 2, `expected beat-boundary tutor updates in hocm-sam, got ${hocm.tutorChanges}`);
  assert.ok(hocm.finalTutor && hocm.finalTutor.score > 0);
});

it('settles a same-pose console setting change via running beat median during the initial partial beat, then returns to once-per-beat updates', () => {
  const input = baseInput({ quality: 'low', rendererBackend: 'procedural' });
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
  try {
    const res = core.request({ kind: 'canonicalControl', viewId: 'psax-pm' });
    assert.ok(res?.kind === 'canonicalControl');
    // Slight caudal offset produces measurable beat-phase score variation so we can verify settling directly
    const probe = { ...res.control, v: res.control.v - 1 };
    let current: SimInput = { ...input, probe };
    core.setInput(current);
    const dt = 1 / 27;

    // Advance into early beat 1 so tutorAnalysis is settled and we have plenty of beat 1 left for multiple analyses
    let out: SimOutput | null = null;
    for (let i = 0; i < 40; i++) {
      out = core.step(dt) ?? out;
      if (out && out.beatIndex >= 1 && core.tutorView) break;
    }
    assert.ok(out && out.beatIndex >= 1 && core.tutorView);
    const changeBeat = out.beatIndex;

    // Trigger a same-pose console edit (DR + grayMap) early in changeBeat: frame 0 shows immediately,
    // subsequent analyses within changeBeat track the running median-by-score of beatAnalyses,
    // and once beat index advances, tutorAnalysis returns strictly to once-per-beat updates.
    current = {
      ...current,
      settings: { ...current.settings, dynamicRangeDb: 54, grayMap: 'high-contrast' },
    };
    core.setInput(current);

    const frame0 = core.step(dt);
    assert.ok(frame0 && frame0.view);
    assert.equal(frame0.beatIndex, changeBeat);
    assert.equal(shown(frame0), frame0.view, 'frame 0 after console edit must show immediate analysis');

    const partialBeatAnalyses: ViewAnalysis[] = [frame0.view];
    let prevRaw = frame0.view;
    let settledMidBeatChecks = 0;
    let prevTutorAfterBeat: ViewAnalysis | null = null;
    let prevBeatAfter = changeBeat;
    let postSettleBeats = new Set<number>();

    for (let i = 0; i < 80; i++) {
      const next = core.step(dt);
      if (!next || !next.view) continue;
      if (next.beatIndex === changeBeat) {
        if (next.view !== prevRaw) {
          partialBeatAnalyses.push(next.view);
          prevRaw = next.view;
          const sorted = [...partialBeatAnalyses].sort((a, b) => a.score - b.score);
          const expectedMedian = sorted[sorted.length >> 1]!;
          assert.equal(
            shown(next),
            expectedMedian,
            `during settling beat (${partialBeatAnalyses.length} analyses), tutorView must match running median-by-score`,
          );
          settledMidBeatChecks++;
        }
      } else {
        postSettleBeats.add(next.beatIndex);
        const t = shown(next);
        if (prevTutorAfterBeat !== null && t !== prevTutorAfterBeat) {
          assert.notEqual(
            next.beatIndex,
            prevBeatAfter,
            `after settling beat ended, tutorView must not change mid-beat ${next.beatIndex}`,
          );
        }
        prevTutorAfterBeat = t;
        prevBeatAfter = next.beatIndex;
      }
    }
    assert.ok(settledMidBeatChecks >= 2, `expected >= 2 settling updates in initial partial beat, got ${settledMidBeatChecks}`);
    assert.ok(postSettleBeats.size >= 2, `expected >= 2 post-settle beats verified, got ${postSettleBeats.size}`);

    // Moving the probe (pose change) must NOT enable settling: tutorView stays fixed after frame 0 until the next beat
    const movedBeat = prevBeatAfter;
    // Step to the start of a fresh beat so multiple analyses happen in that beat
    let startBeat = movedBeat;
    for (let i = 0; i < 35; i++) {
      const next = core.step(dt);
      if (next && next.beatIndex > movedBeat) {
        startBeat = next.beatIndex;
        break;
      }
    }
    const moved = { ...probe, u: probe.u + 0.35 };
    core.setInput({ ...current, probe: moved });
    const poseFrame0 = core.step(dt);
    assert.ok(poseFrame0 && poseFrame0.view);
    assert.equal(poseFrame0.beatIndex, startBeat);
    const poseTutor0 = shown(poseFrame0);
    assert.equal(poseTutor0, poseFrame0.view);
    let poseAnalysesInBeat = 1;
    let lastPoseRaw = poseFrame0.view;
    for (let i = 0; i < 35; i++) {
      const next = core.step(dt);
      if (!next || !next.view) continue;
      if (next.beatIndex !== startBeat) break;
      if (next.view !== lastPoseRaw) {
        poseAnalysesInBeat++;
        lastPoseRaw = next.view;
      }
      assert.equal(shown(next), poseTutor0, 'pose change must keep frame-0 tutorAnalysis steady until beat boundary');
    }
    assert.ok(poseAnalysesInBeat >= 2, `expected >= 2 analyses during pose-change beat, got ${poseAnalysesInBeat}`);
  } finally {
    core.dispose();
  }
});
