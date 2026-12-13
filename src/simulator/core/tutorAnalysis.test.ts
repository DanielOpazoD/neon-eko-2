import assert from 'node:assert/strict';
import { it } from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { ViewAnalysis } from '@/simulator/view-recognition/viewQuality';

it('the tutor shows one analysis per beat at a still probe, a new pose or gain within 5 frames, and scoring reads every analysis', () => {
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
    const beats = new Set<number>();
    let published = 0;
    for (let i = 0; i < 110; i++) {
      const out = core.step(dt);
      const b = out?.beatIndex ?? beat;
      if (i >= 5) beats.add(b);
      if (core.tutorView !== tutor) {
        // past the arrival, the tutor changes only on the first frame of a new beat
        if (i >= 5) {
          assert.notEqual(b, beat, `frame ${i}`);
          tutorChanges++;
        }
        tutor = core.tutorView;
      }
      if (core.lastView !== raw) {
        if (i >= 5) rawChanges++;
        raw = core.lastView;
      }
      if (out?.tutorView) published++;
      beat = b;
    }
    assert.ok(tutorChanges >= 2 && tutorChanges <= beats.size, `${tutorChanges} changes in ${beats.size} beats`);
    assert.ok(published > 0);
    // the scoring feed is every 5th frame, as before
    assert.ok(rawChanges >= 20, `${rawChanges}`);

    // a nudge: the tutor shows the new pose within 5 frames
    const nudged = { ...probe, u: probe.u + 0.3 };
    core.setInput({ ...input, probe: nudged });
    let seen = -1;
    for (let i = 0; i < 6 && seen < 0; i++) {
      core.step(dt);
      if (core.tutorView?.probe?.u === nudged.u) seen = i;
    }
    assert.ok(seen >= 0 && seen < 5, `pose shown after ${seen}`);

    // a gain change at the same pose: a fresh analysis within 5 frames
    const before = core.tutorView;
    core.setInput({ ...input, probe: nudged, settings: { ...input.settings, gainDb: input.settings.gainDb - 12 } });
    let fresh = -1;
    for (let i = 0; i < 6 && fresh < 0; i++) {
      core.step(dt);
      if (core.tutorView !== before && core.tutorView === core.lastView) fresh = i;
    }
    assert.ok(fresh >= 0 && fresh < 5, `gain shown after ${fresh}`);
  } finally {
    core.dispose();
  }
});
