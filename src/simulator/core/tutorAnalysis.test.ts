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
