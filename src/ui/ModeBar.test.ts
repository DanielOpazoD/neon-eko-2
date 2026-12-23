import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { MODALITY_LIST, toggleModalityTarget } from '@/simulator/renderer/modality';
import { cinePlaybackFrameMs, ModeBar } from './ModeBar';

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

describe('ModeBar frozen strip cine bounds and playback cadence', () => {
  it('computes playback frame interval over reviewable frames and reviewStartS (no spectral 1.36× drift)', () => {
    // 96 total cine frames over 6.0 s, but frozen PW strip only exposes 36 reviewable frames (cineFirst = -35) over 3.5 s
    const hud = {
      cineLength: 96,
      cineFirst: -35,
      cineWindow: { startS: 0, endS: 6.0, frameS: 6.0, reviewStartS: 2.5 },
    };
    const ms1x = cinePlaybackFrameMs(hud, 1);
    assert.ok(ms1x !== null);
    // 3.5 s / 35 steps = 100 ms/frame (full cine would have been 6.0 / 95 = 63.16 ms -> 1.58× too fast)
    assert.ok(Math.abs(ms1x - 100) < 1e-6, `expected 100 ms, got ${ms1x}`);
    assert.ok(Math.abs(cinePlaybackFrameMs(hud, 0.5)! - 200) < 1e-6);

    // Without cineFirst / reviewStartS (2D frozen cine), uses full cineLength and startS..endS
    const hud2d = {
      cineLength: 51,
      cineWindow: { startS: 1.0, endS: 3.5, frameS: 3.5 },
    };
    assert.ok(Math.abs(cinePlaybackFrameMs(hud2d, 1)! - 50) < 1e-6);

    // When only 1 reviewable frame exists on a frozen strip (cineFirst = 0) despite cineLength = 96 -> null
    assert.equal(
      cinePlaybackFrameMs(
        { cineLength: 96, cineFirst: 0, cineWindow: { startS: 0, endS: 6.0, frameS: 6.0, reviewStartS: 6.0 } },
        1,
      ),
      null,
    );
  });

  it('disables Play, TD, and TS when frozen strip has reviewable < 2 even if cineLength is 96', () => {
    const baseHud = {
      frozen: true,
      cineLength: 96,
      cineOffset: 0,
      cineFirst: 0,
      phase: 0.2,
      cineWindow: { startS: 0, endS: 6.0, frameS: 6.0, reviewStartS: 6.0 },
      acquisition: { modality: 'm-mode' as const },
    } as unknown as SimOutput;

    staged(useSimStore, { frozen: true, modality: 'm-mode', cineOffset: 0, cinePlaying: false }, () => {
      staged(useHudStore, { hud: baseHud }, () => {
        const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
        assert.match(html, /aria-label="Reproducir el cine"[^>]*disabled=""/);
        assert.match(html, /aria-label="Ir a telediástole"[^>]*disabled=""/);
        assert.match(html, /aria-label="Ir a telesístole"[^>]*disabled=""/);
      });
      staged(
        useHudStore,
        {
          hud: {
            ...baseHud,
            cineFirst: -20,
            cineWindow: { startS: 0, endS: 6.0, frameS: 6.0, reviewStartS: 4.0 },
          } as unknown as SimOutput,
        },
        () => {
          const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
          assert.doesNotMatch(html, /aria-label="Reproducir el cine"[^>]*disabled=""/);
          assert.doesNotMatch(html, /aria-label="Ir a telediástole"[^>]*disabled=""/);
          assert.doesNotMatch(html, /aria-label="Ir a telesístole"[^>]*disabled=""/);
        },
      );
    });
  });

  it('toggles every non-2D modality back to 2D when pressed again, while switching cleanly between distinct modes', () => {
    assert.equal(toggleModalityTarget('2d', '2d'), '2d');
    for (const m of MODALITY_LIST) {
      if (m.id === '2d') continue;
      assert.equal(toggleModalityTarget('2d', m.id), m.id, `2d -> ${m.id}`);
      assert.equal(toggleModalityTarget(m.id, m.id), '2d', `${m.id} repeated -> 2d`);
      assert.equal(toggleModalityTarget(m.id, '2d'), '2d', `${m.id} -> 2d`);
    }
    assert.equal(toggleModalityTarget('m-mode', 'pw'), 'pw');
    assert.equal(toggleModalityTarget('pw', 'cw'), 'cw');
    assert.equal(toggleModalityTarget('cw', 'tdi'), 'tdi');
    assert.equal(toggleModalityTarget('cmm', 'm-mode'), 'm-mode');

    staged(useSimStore, { frozen: false, modality: 'm-mode' }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.match(html, /data-tip="Modo M · volver a 2D"/);
      assert.match(html, /data-tip="Doppler pulsado"/);
    });
    staged(useSimStore, { frozen: false, modality: '2d' }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.doesNotMatch(html, /volver a 2D/);
    });
  });
});
