import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { formatPowerDb } from './format';
import { hudPowerReadouts, ImageHud } from './ImageHud';

/** Server rendering reads the store's initial state (zustand's server snapshot): stage a state there for one render. */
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

describe('HUD transmit power', () => {
  const sim = useSimStore.getInitialState();
  const acq = (modality: typeof sim.modality, power2d: number | undefined, powerDoppler: number | undefined) => ({
    modality,
    settings: { ...sim.settings, powerDb: power2d },
    spectral: { ...sim.spectral, powerDb: powerDoppler },
  });

  it('prints a power only below 0 dB, the 2D one in every modality and the Doppler one in PW, TDI and CW', () => {
    assert.deepEqual(hudPowerReadouts(acq('2d', 0, 0)), { bmode: null, doppler: null });
    assert.deepEqual(hudPowerReadouts(acq('2d', undefined, undefined)), { bmode: null, doppler: null });
    assert.deepEqual(hudPowerReadouts(acq('2d', -10, 0)), { bmode: 'Pot −10 dB', doppler: null });
    // colour and M-mode transmit with the one console power; a Doppler power left from PW is not theirs
    assert.deepEqual(hudPowerReadouts(acq('color', -4, -6)), { bmode: 'Pot −4 dB', doppler: null });
    assert.deepEqual(hudPowerReadouts(acq('m-mode', -4, -6)), { bmode: 'Pot −4 dB', doppler: null });
    // duplex: the 2D power that darkens the 2D image is still shown, apart from the Doppler one
    for (const m of ['pw', 'tdi', 'cw'] as const) {
      assert.deepEqual(hudPowerReadouts(acq(m, -10, -6)), { bmode: 'Pot 2D −10 dB', doppler: 'Pot Doppler −6 dB' });
      assert.deepEqual(hudPowerReadouts(acq(m, 0, -6)), { bmode: null, doppler: 'Pot Doppler −6 dB' });
      assert.deepEqual(hudPowerReadouts(acq(m, -20, 0)), { bmode: 'Pot 2D −20 dB', doppler: null });
    }
    // out of range values are clamped as the transmitter takes them
    assert.deepEqual(hudPowerReadouts(acq('pw', -35, 4)), { bmode: 'Pot 2D −20 dB', doppler: null });
  });

  it('formats powers with a true minus sign and no float noise', () => {
    assert.equal(formatPowerDb(0), '0 dB');
    assert.equal(formatPowerDb(-0), '0 dB');
    assert.equal(formatPowerDb(-0.04), '0 dB');
    assert.equal(formatPowerDb(-6), '−6 dB');
    assert.equal(formatPowerDb(-6.000000001), '−6 dB');
    assert.equal(formatPowerDb(-12.5), '−12.5 dB');
  });

  it('puts the 2D power on the 2D parameter line and the Doppler power on a line of its own', () => {
    const render = () => renderToStaticMarkup(createElement(ImageHud));
    staged(useSimStore, acq('2d', -10, -6), () => {
      const html = render();
      assert.match(html, /<span>\d+ cm · [^<]* · DR \d+ · Pot −10 dB<\/span>/);
      assert.doesNotMatch(html, /Doppler/);
    });
    staged(useSimStore, acq('pw', 0, -6), () => {
      const html = render();
      // the 2D line keeps its parameters only; the Doppler power reads as the Doppler's
      assert.match(html, /<span>\d+ cm · [^<]* · DR \d+<\/span><span>Pot Doppler −6 dB<\/span><span class="hud-output">/);
    });
    staged(useSimStore, acq('pw', -10, -6), () => {
      assert.match(render(), /DR \d+ · Pot 2D −10 dB<\/span><span>Pot Doppler −6 dB<\/span>/);
    });
    staged(useSimStore, acq('pw', 0, 0), () => {
      assert.doesNotMatch(render(), /Pot/);
    });
  });
});

describe('HUD dynamic range on a frozen image', () => {
  const sim = useSimStore.getInitialState();
  const frozenHud = (modality: typeof sim.modality) =>
    ({
      frozen: true,
      acquisition: {
        modality,
        settings: { ...sim.settings, dynamicRangeDb: 70 },
        color: sim.color,
        spectral: sim.spectral,
        gateDepthCm: sim.gateDepthCm,
      },
      heartRateBpm: 60,
      simulatedFps: 50,
      stats: {},
    }) as unknown as SimOutput;
  const render = () => renderToStaticMarkup(createElement(ImageHud));

  it('prints the range a frozen frame is re-displayed at, over a strip as well', () => {
    staged(useSimStore, { settings: { ...sim.settings, dynamicRangeDb: 50 } }, () => {
      for (const m of ['2d', 'color', 'm-mode', 'pw'] as const)
        staged(useHudStore, { hud: frozenHud(m) }, () => assert.match(render(), /DR 50/, m));
    });
  });

  it('applies compact .hud-tr-strip class only on split strip modalities (live and frozen) so top-right telemetry clears the 5 cm tick', () => {
    for (const m of ['2d', 'color'] as const) {
      staged(useSimStore, { modality: m }, () => {
        assert.doesNotMatch(render(), /hud-tr-strip/, `live ${m} should not use hud-tr-strip`);
      });
    }
    for (const m of ['m-mode', 'cmm', 'pw', 'cw', 'tdi'] as const) {
      staged(useSimStore, { modality: m }, () => {
        assert.match(render(), /class="hud-box hud-tr hud-tr-strip"/, `live ${m} should use hud-tr-strip`);
      });
    }
    // Frozen modality overrides live modality
    staged(useSimStore, { modality: '2d' }, () => {
      staged(useHudStore, { hud: frozenHud('pw') }, () => {
        assert.match(render(), /class="hud-box hud-tr hud-tr-strip"/, 'frozen PW over live 2D must use hud-tr-strip');
      });
    });
    staged(useSimStore, { modality: 'pw' }, () => {
      staged(useHudStore, { hud: frozenHud('2d') }, () => {
        assert.doesNotMatch(render(), /hud-tr-strip/, 'frozen 2D over live PW must not use hud-tr-strip');
      });
    });
  });
});
