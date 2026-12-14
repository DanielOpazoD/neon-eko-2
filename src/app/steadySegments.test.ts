import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import type { CoverageReason, SegmentCoverage } from '@/simulator/view-recognition/segmentCoverage';
import { coverageText, REASON_ES } from '@/ui/segmentCoverage';
import { SegmentPanel } from '@/ui/SegmentPanel';
import { SteadySegments, summariseBeat } from './steadySegments';

function seg(
  segmentId: number,
  overrides: Partial<SegmentCoverage> = {},
): SegmentCoverage {
  const inPlane = overrides.inPlane ?? false;
  const assessable = overrides.assessable ?? false;
  return {
    model: 'LV_AHA17',
    segmentId,
    inPlane,
    insonified: overrides.insonified ?? inPlane,
    assessable,
    reason: overrides.reason !== undefined ? overrides.reason : assessable ? null : inPlane ? 'insufficient_extent' : 'not_in_plane',
    areaCm2: overrides.areaCm2 ?? (inPlane ? 0.8 : 0),
    insonifiedFraction: overrides.insonifiedFraction ?? (inPlane ? 1 : 0),
    lengthCm: overrides.lengthCm ?? (inPlane ? 1.8 : 0),
    borderContrast: overrides.borderContrast !== undefined ? overrides.borderContrast : inPlane ? 32 : null,
  };
}

function staged<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
  const initial = store.getInitialState();
  const saved: Partial<T> = {};
  for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
  Object.assign(initial, patch);
  try {
    run();
  } finally {
    Object.assign(initial, saved);
  }
}

describe('SteadySegments & summariseBeat intermittent_plane invariant', () => {
  it('emits intermittent_plane instead of not_in_plane whenever a non-assessable segment enters the plane during the beat', () => {
    const frames: SegmentCoverage[][] = [
      [
        seg(1, { inPlane: true, assessable: true, reason: null }), // 1/3 in plane, 2/3 out -> intermittent_plane
        seg(2, { inPlane: false, assessable: false, reason: 'not_in_plane' }), // always out -> not_in_plane
        seg(3, { inPlane: true, assessable: true, reason: null }), // 2/3 assessable -> assessable (null)
        seg(4, { inPlane: true, assessable: false, reason: 'shadowed', insonified: false }), // 2/3 shadowed -> shadowed
        seg(5, { inPlane: true, assessable: false, reason: 'insufficient_extent' }), // 1/3 in plane, 2/3 out -> intermittent_plane
        seg(6, { inPlane: true, assessable: false, reason: 'insufficient_border_visibility' }), // 2/3 low contrast -> preserved
      ],
      [
        seg(1, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(2, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(3, { inPlane: true, assessable: true, reason: null }),
        seg(4, { inPlane: true, assessable: false, reason: 'shadowed', insonified: false }),
        seg(5, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(6, { inPlane: true, assessable: false, reason: 'insufficient_border_visibility' }),
      ],
      [
        seg(1, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(2, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(3, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(4, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(5, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
        seg(6, { inPlane: false, assessable: false, reason: 'not_in_plane' }),
      ],
    ];

    const summary = summariseBeat(frames);
    // Universal invariant: inPlane === true => reason !== 'not_in_plane'
    for (const s of summary) {
      if (s.inPlane) {
        assert.notEqual(s.reason, 'not_in_plane', `segment ${s.segmentId} violated inPlane => reason !== not_in_plane`);
      }
    }

    assert.equal(summary[0]!.inPlane, true);
    assert.equal(summary[0]!.assessable, false);
    assert.equal(summary[0]!.reason, 'intermittent_plane');
    assert.equal(coverageText(summary[0]), 'en el plano solo parte del ciclo (sale en sístole/diástole)');

    assert.equal(summary[1]!.inPlane, false);
    assert.equal(summary[1]!.reason, 'not_in_plane');
    assert.equal(coverageText(summary[1]), 'fuera del plano');

    assert.equal(summary[2]!.inPlane, true);
    assert.equal(summary[2]!.assessable, true);
    assert.equal(summary[2]!.reason, null);

    assert.equal(summary[3]!.inPlane, true);
    assert.equal(summary[3]!.assessable, false);
    assert.equal(summary[3]!.reason, 'shadowed');

    assert.equal(summary[4]!.inPlane, true);
    assert.equal(summary[4]!.assessable, false);
    assert.equal(summary[4]!.reason, 'intermittent_plane');

    assert.equal(summary[5]!.inPlane, true);
    assert.equal(summary[5]!.assessable, false);
    assert.equal(summary[5]!.reason, 'insufficient_border_visibility');
  });

  it('holds the invariant even on a 1:1 tie between not_in_plane and another reason', () => {
    const summary = summariseBeat([
      [seg(5, { inPlane: false, assessable: false, reason: 'not_in_plane' })],
      [seg(5, { inPlane: true, assessable: false, reason: 'shadowed', insonified: false })],
    ]);
    assert.equal(summary[0]!.inPlane, true);
    assert.equal(summary[0]!.assessable, false);
    assert.notEqual(summary[0]!.reason, 'not_in_plane');
    assert.equal(summary[0]!.reason, 'intermittent_plane');
  });

  it('SteadySegments produces intermittent_plane once a full beat is held', () => {
    const steady = new SteadySegments();
    const inF = [seg(5, { inPlane: true, assessable: true, reason: null })];
    const outF = [seg(5, { inPlane: false, assessable: false, reason: 'not_in_plane' })];
    steady.push('k', { aha17: inF, lv16: inF, timeS: 0.0, rrS: 1.0 });
    steady.push('k', { aha17: outF, lv16: outF, timeS: 0.5, rrS: 1.0 });
    const held = steady.push('k', { aha17: outF, lv16: outF, timeS: 1.0, rrS: 1.0 });
    assert.equal(held.aha17[0]!.inPlane, true);
    assert.equal(held.aha17[0]!.assessable, false);
    assert.equal(held.aha17[0]!.reason, 'intermittent_plane');
    assert.equal(held.lv16[0]!.reason, 'intermittent_plane');
  });

  it('covers every CoverageReason in REASON_ES and renders SegmentPanel cleanly for intermittent_plane', () => {
    const allReasons: CoverageReason[] = [
      'not_in_plane',
      'intermittent_plane',
      'shadowed',
      'insufficient_extent',
      'insufficient_border_visibility',
    ];
    for (const r of allReasons) {
      assert.ok(REASON_ES[r].length > 0, `missing Spanish text for ${r}`);
    }
    assert.equal(REASON_ES.intermittent_plane, 'en el plano solo parte del ciclo (sale en sístole/diástole)');

    const aha17 = Array.from({ length: 17 }, (_, idx) => {
      const id = idx + 1;
      if (id === 5) return seg(id, { inPlane: true, assessable: false, reason: 'intermittent_plane' });
      return seg(id, { inPlane: false, assessable: false, reason: 'not_in_plane' });
    });
    const lv16 = aha17.slice(0, 16);
    staged(
      useSimStore,
      { mode: 'sandbox', ui: { ...useSimStore.getInitialState().ui, selectedSegment: 5 } },
      () => {
        staged(
          useHudStore,
          {
            hud: {
              frozen: false,
              timeS: 0.2,
              rrS: 1,
              view: { segments: { aha17, lv16 } },
            } as unknown as SimOutput,
          },
          () => {
            const html = renderToStaticMarkup(createElement(SegmentPanel));
            assert.match(html, /en el plano solo parte del ciclo \(sale en sístole\/diástole\)/);
            assert.match(html, /5 \(solo parte del ciclo \(sale en sístole\/diástole\)\)/);
            assert.doesNotMatch(html, /5 \(fuera del plano\)/);
          },
        );
      },
    );
  });
});
