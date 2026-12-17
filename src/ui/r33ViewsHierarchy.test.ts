import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { CORE_VIEWS, EXTRA_VIEWS, PresetViews, VIEW_GROUPS } from './PresetViews';
import { QUICK_VIEW_GROUPS, QUICK_VIEW_OPTIONS, ViewQuickMenu } from './ViewQuickMenu';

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

describe('R33 acoustic-window views & prominent PSAX short-axis sweep', () => {
  it('promotes PSAX Ao, MV, pap., and ápex into the primary Paraesternal group with zero collapsed «Más vistas»', () => {
    const para = VIEW_GROUPS.find((g) => g.id === 'parasternal');
    assert.ok(para, 'Paraesternal group must exist');
    assert.deepEqual(
      para.views.map((v) => v.id),
      ['plax', 'psax-av', 'psax-mv', 'psax-pm', 'psax-apex'],
    );
    assert.equal(CORE_VIEWS.length, 13, 'all 13 canonical views are immediately visible');
    assert.equal(EXTRA_VIEWS.length, 0, 'no views folded behind Más vistas');

    staged(useSimStore, { mode: 'sandbox', targetViewId: 'psax-pm', viewProgress: { plax: 92, 'psax-pm': 94 } }, () => {
      const html = renderToStaticMarkup(createElement(PresetViews));
      assert.doesNotMatch(html, /Más vistas/, 'PresetViews must not hide PSAX views under Más vistas');
      assert.match(html, /Paraesternal/);
      assert.match(html, /Apical/);
      assert.match(html, /Subcostal y supraesternal/);
      for (const lbl of ['PLAX', 'Ao', 'MV', 'pap.', 'ápex', 'A4C', 'A5C', 'A2C', 'A3C', 'VD', 'SC 4C', 'VCI', 'SSN']) {
        assert.ok(html.includes(lbl), `PresetViews must render ${lbl} directly`);
      }
      assert.match(html, /class="active done preset-psax"[^>]*aria-pressed="true"/);
    });
  });

  it('disables all grouped view buttons in blind exam mode and omits progress checkmarks', () => {
    staged(useSimStore, { mode: 'exam', targetViewId: 'psax-mv', viewProgress: { 'psax-mv': 95 } }, () => {
      const html = renderToStaticMarkup(createElement(PresetViews));
      assert.match(html, /No disponibles en modo examen/);
      assert.doesNotMatch(html, /preset-done-mark/, 'exam mode must not leak view progress checkmarks');
      assert.doesNotMatch(html, /aria-pressed="true"/, 'exam mode must not mark any preset active');
      const buttons = html.match(/<button\b[^>]*>/g) ?? [];
      assert.equal(buttons.length, 13);
      for (const b of buttons) assert.match(b, /\bdisabled=""/, `button must be disabled in exam: ${b}`);
    });
  });

  it('includes PSAX ápex and groups all 13 views cleanly in ViewQuickMenu while staying static in exam', () => {
    assert.equal(QUICK_VIEW_OPTIONS.length, 13);
    assert.deepEqual(
      QUICK_VIEW_GROUPS.find((g) => g.id === 'parasternal')?.views.map((v) => v.id),
      ['plax', 'psax-av', 'psax-mv', 'psax-pm', 'psax-apex'],
    );
    staged(useSimStore, { mode: 'exam', examFinished: false }, () => {
      const html = renderToStaticMarkup(
        createElement(ViewQuickMenu, { placement: 'up-right', dark: true, currentViewId: 'psax-apex', children: 'Vista' }),
      );
      assert.match(html, /view-picker-static/);
      assert.doesNotMatch(html, /view-picker-trigger/);
    });
  });
});
