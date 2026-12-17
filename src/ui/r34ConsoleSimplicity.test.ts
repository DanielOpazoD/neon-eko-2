import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { AcousticOutputCard } from './console/AcousticOutputCard';
import { DopplerTab } from './console/DopplerTab';
import { ImageTab } from './console/ImageTab';
import { MeasureTab, initialGroupOpenState, nextGroupOpenState } from './console/MeasureTab';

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

describe('R34 console simplicity (ImageTab, DopplerTab, ALARA footer, zero-duplicate Medir)', () => {
  it('ImageTab renders inline Zoom row, concise Auto-Opt, and hides Restablecer on default settings', () => {
    staged(
      useSimStore,
      {
        mode: 'sandbox',
        frozen: false,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      },
      () => {
        const html = renderToStaticMarkup(createElement(ImageTab));
        assert.match(html, /row row-inline[^>]*><label>Zoom<\/label>/);
        assert.match(html, />Auto-Opt<\/button>/);
        assert.doesNotMatch(html, />Restablecer<\/button>/, 'default 2D settings hide idle Restablecer button');
      },
    );

    staged(
      useSimStore,
      {
        mode: 'sandbox',
        frozen: false,
        settings: { ...DEFAULT_ACQUISITION, gainDb: 6, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      },
      () => {
        const html = renderToStaticMarkup(createElement(ImageTab));
        assert.match(html, />Restablecer<\/button>/, 'modified 2D settings surface Restablecer');
      },
    );
  });

  it('DopplerTab puts Barrido inline, uses Auto-escala, tucks Rechazo into Avanzado, and simplifies AMM/M-mode', () => {
    staged(useSimStore, { mode: 'sandbox', modality: 'pw', frozen: false }, () => {
      const html = renderToStaticMarkup(createElement(DopplerTab));
      assert.match(html, /row row-inline[^>]*><label>Barrido<\/label>/);
      assert.match(html, />Auto-escala<\/button>/);
      const advIdx = html.indexOf('<summary>Avanzado</summary>');
      const rejectIdx = html.indexOf('Rechazo');
      assert.ok(advIdx > 0 && rejectIdx > advIdx, 'Rechazo lives inside Avanzado disclosure');
    });

    const baseAmm = useSimStore.getInitialState().anatomicalMmode;
    staged(
      useSimStore,
      { mode: 'sandbox', modality: 'm-mode', frozen: false, anatomicalMmode: { ...baseAmm, enabled: true } },
      () => {
        const html = renderToStaticMarkup(createElement(DopplerTab));
        assert.match(html, /row row-inline[^>]*><label>Cursor<\/label>/);
        assert.match(html, />Centrar línea<\/button>/);
        const posIdx = html.indexOf('<summary>Posición y longitud</summary>');
        assert.ok(posIdx > 0 && html.indexOf('Posición lateral') > posIdx);
        const advIdx = html.indexOf('<summary>Avanzado</summary>');
        assert.ok(advIdx > 0 && html.indexOf('Abrir Modo M Color (CMM)') > advIdx);
      },
    );
  });

  it('AcousticOutputCard uses single-line inline ALARA footer when collapsed at default 0 dB', () => {
    staged(
      useSimStore,
      { mode: 'sandbox', modality: '2d', settings: { ...DEFAULT_ACQUISITION, powerDb: 0 } },
      () => {
        const html = renderToStaticMarkup(createElement(AcousticOutputCard));
        assert.match(html, /class="section ao-inline-section"/);
        assert.match(html, /<span>Salida · ALARA<\/span>/);
        assert.doesNotMatch(html, /aria-label="Salida acústica/, 'summary must not hide live MI/TIS text from screen readers');
        assert.doesNotMatch(html, /<details class="adv ao-details" open="">/);
      },
    );
  });

  it('MeasureTab surfaces En [Vista] above search without duplicating fresh open groups, and opens group once a result lands', () => {
    const freshPlax = initialGroupOpenState('plax', '2d', null, false, { plax: false });
    assert.equal(freshPlax.plax, false, 'fresh PLAX keeps PLAX group collapsed while En PLAX shows PLAX completo');

    const measuredPlax = nextGroupOpenState(
      freshPlax,
      { viewId: 'plax', modality: '2d', runningActionId: null, measureAtSample: false, groupHasResult: { plax: false } },
      { viewId: 'plax', modality: '2d', runningActionId: null, measureAtSample: false, groupHasResult: { plax: true } },
    );
    assert.equal(measuredPlax.plax, true, 'receiving a PLAX result opens the PLAX group with KPIs and frame jumps');

    // Switching M-mode -> 2D on fresh PLAX reconciles open state so En PLAX is not duplicated by open PLAX group
    const fromMmode = initialGroupOpenState('plax', 'm-mode', null, false, { plax: false });
    const to2d = nextGroupOpenState(
      fromMmode,
      { viewId: 'plax', modality: 'm-mode', runningActionId: null, measureAtSample: false, groupHasResult: { plax: false } },
      { viewId: 'plax', modality: '2d', runningActionId: null, measureAtSample: false, groupHasResult: { plax: false } },
    );
    assert.equal(to2d.plax, false, 'M-mode -> 2D on fresh PLAX collapses PLAX group once En PLAX appears');

    // Manual close on a measured group is preserved when another measurement lands or measurements are cleared
    const userClosed = { ...measuredPlax, plax: false };
    const afterOther = nextGroupOpenState(
      userClosed,
      { viewId: 'plax', modality: '2d', runningActionId: null, measureAtSample: false, groupHasResult: { plax: true, rv: false } },
      { viewId: 'plax', modality: '2d', runningActionId: null, measureAtSample: false, groupHasResult: { plax: true, rv: true } },
    );
    assert.equal(afterOther.plax, false);
    assert.equal(afterOther.rv, true);

    const baseUi = useSimStore.getInitialState().ui;
    staged(useHudStore, { hud: { view: { bestViewId: 'plax' } } as never }, () => {
      staged(useSimStore, { mode: 'sandbox', modality: '2d', targetViewId: 'plax', measurements: [], ui: { ...baseUi, measureSection: 'medir' } }, () => {
        const html = renderToStaticMarkup(createElement(MeasureTab));
        assert.match(html, /<span class="quick-measure-cap" aria-hidden="true">Manual<\/span>/);
        const suggestIdx = html.indexOf('data-testid="view-suggested-measures"');
        const searchIdx = html.indexOf('placeholder="Buscar medida…"');
        assert.ok(suggestIdx > 0 && searchIdx > suggestIdx, 'En [Vista] renders above the catalog search input');
      });
    });
  });
});
