import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { dialRotationAt, RotationDial } from './RotationDial';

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

describe('dialRotationAt', () => {
  it('ignores a press on the value in the hub, out to the ends of a long value', () => {
    assert.equal(dialRotationAt(-7.3, 0, 127), null);
    assert.equal(dialRotationAt(0, 0, 127), null);
    assert.equal(dialRotationAt(19, 0, 127), null);
    assert.equal(dialRotationAt(-12, 10, 127), null);
    // the '-' and the raised '°' of «-135°» reach about 21 units out
    assert.equal(dialRotationAt(-21, 1, -135), null);
    assert.equal(dialRotationAt(21.5, -8, -135), null);
  });
  it('reads the ring and the knob as before', () => {
    assert.equal(dialRotationAt(0, -28, 0), 45);
    assert.equal(dialRotationAt(28, 0, 0), 135);
    assert.equal(dialRotationAt(-28, 0, 0), -45);
    assert.equal(dialRotationAt(0, 28, 0), -135);
    // the knob's inner edge (R − 7 = 21) still counts
    assert.equal(dialRotationAt(-21 / Math.SQRT2, -21 / Math.SQRT2, 0), 0);
  });
  it('checks the knob first, where it overlaps the value box', () => {
    // the knob at 135° sits at (28, 0): its inner edge at (21.5, 0) lies in the value box but still drags
    assert.equal(dialRotationAt(21.5, 0, 135), 135);
    assert.equal(dialRotationAt(21.5, 0, 0), null);
  });
});

describe('RotationDial frozen synchronization', () => {
  it('displays hud.acquisition.probe.rotationDeg when frozen with acquisition, and live rotation otherwise', () => {
    const baseProbe = useSimStore.getInitialState().probe;
    const render = () => renderToStaticMarkup(createElement(RotationDial));

    // Frozen with acquisition: shows the frozen cine frame's probe rotation
    staged(useSimStore, { frozen: true, probe: { ...baseProbe, rotationDeg: 15 } }, () => {
      staged(
        useHudStore,
        {
          hud: {
            frozen: true,
            acquisition: { probe: { ...baseProbe, rotationDeg: 132 } },
          } as unknown as SimOutput,
        },
        () => {
          const html = render();
          assert.match(html, /aria-valuenow="132"/);
          assert.match(html, />132°</);
        },
      );

      // Frozen without acquisition: falls back to live rotation
      staged(
        useHudStore,
        {
          hud: { frozen: true } as unknown as SimOutput,
        },
        () => {
          const html = render();
          assert.match(html, /aria-valuenow="15"/);
          assert.match(html, />15°</);
        },
      );
    });

    // Live: always uses live rotation even if hud carries an older acquisition
    staged(useSimStore, { frozen: false, probe: { ...baseProbe, rotationDeg: -45 } }, () => {
      staged(
        useHudStore,
        {
          hud: {
            frozen: false,
            acquisition: { probe: { ...baseProbe, rotationDeg: 132 } },
          } as unknown as SimOutput,
        },
        () => {
          const html = render();
          assert.match(html, /aria-valuenow="-45"/);
          assert.match(html, />-45°</);
        },
      );
    });
  });
});
