import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  cycleRespiration,
  cycleSweepSpeed,
  nudgeActiveGain,
  quickBarGroupFor,
  quickBarHasSweep,
  RESPIRATION_SHORT_LABEL,
  stepActiveGain,
  stepColorBaseline,
  stepColorScale,
  stepSpectralBaseline,
  stepSpectralScale,
  toggleHdZoom,
} from './imageQuickBarModel';
import type { ImagingModality } from '@/simulator/renderer/types';

describe('contextual ImageQuickBar modality stepping & clamping', () => {
  it('maps each modality to its clinical quick-bar control family', () => {
    assert.equal(quickBarGroupFor('2d'), 'bmode');
    assert.equal(quickBarGroupFor('m-mode'), 'bmode');
    assert.equal(quickBarGroupFor('color'), 'color');
    assert.equal(quickBarGroupFor('cmm'), 'color');
    assert.equal(quickBarGroupFor('pw'), 'spectral');
    assert.equal(quickBarGroupFor('cw'), 'spectral');
    assert.equal(quickBarGroupFor('tdi'), 'spectral');
  });

  it('steps Color Nyquist scale within depth limit and clamps baseline shift symmetrically', () => {
    const down = stepColorScale(0.6, 0.45, 0.8, -1);
    assert.equal(down.scaleMps, 0.55);
    assert.equal(down.baselineShiftMps, 0.44);

    const capped = stepColorScale(0.7, 0, 0.72, 1);
    assert.equal(capped.scaleMps, 0.72);

    assert.equal(stepColorBaseline(0.5, 0.38, 1), 0.4);
    assert.equal(stepColorBaseline(0.5, -0.38, -1), -0.4);
  });

  it('steps PW, CW, and TDI velocity scales & baselines with clinical step sizes', () => {
    const pw = stepSpectralScale('pw', 0.9, -0.7, 0.95, -1);
    assert.equal(pw.scaleMps, 0.8);
    assert.equal(pw.baselineShiftMps, -0.64);

    const cw = stepSpectralScale('cw', 3.0, 0, 10, 1);
    assert.equal(cw.scaleMps, 3.5);
    assert.equal(stepSpectralBaseline('cw', 3.0, 0, -1), -0.4);

    const tdi = stepSpectralScale('tdi', 0.2, 0, 0.5, 1);
    assert.equal(tdi.scaleMps, 0.24);
    assert.equal(stepSpectralBaseline('tdi', 0.2, 0, -1), -0.02);
  });

  it('toggles 1-click HD Write-Zoom cleanly between 1× and 2×', () => {
    assert.equal(toggleHdZoom(1), 2);
    assert.equal(toggleHdZoom(1.04), 2);
    assert.equal(toggleHdZoom(1.5), 1);
    assert.equal(toggleHdZoom(2), 1);
  });

  it('puts the sweep chip on every strip mode (PW, CW, TDI, M-mode, CMM), not on 2D or Color', () => {
    for (const m of ['pw', 'cw', 'tdi', 'm-mode', 'cmm'] as const) assert.equal(quickBarHasSweep(m), true, m);
    for (const m of ['2d', 'color'] as const) assert.equal(quickBarHasSweep(m), false, m);
  });

  it('cycles strip sweep speed through 25 -> 50 -> 100 -> 25 mm/s', () => {
    assert.equal(cycleSweepSpeed(25), 50);
    assert.equal(cycleSweepSpeed(50), 100);
    assert.equal(cycleSweepSpeed(100), 25);
  });

  it('cycles patient respiration smoothly across bedside phases with Spanish short labels', () => {
    assert.equal(cycleRespiration('free-breathing'), 'inspiration');
    assert.equal(cycleRespiration('inspiration'), 'expiration');
    assert.equal(cycleRespiration('expiration'), 'breath-hold');
    assert.equal(cycleRespiration('breath-hold'), 'free-breathing');
    assert.equal(RESPIRATION_SHORT_LABEL.inspiration, 'Insp');
    assert.equal(RESPIRATION_SHORT_LABEL['free-breathing'], 'Libre');
  });

  it('steps the gain of the active mode only, each within its own limit', () => {
    const expected: Record<ImagingModality, 'settings' | 'color' | 'spectral'> = {
      '2d': 'settings',
      'm-mode': 'settings',
      color: 'color',
      cmm: 'color',
      pw: 'spectral',
      cw: 'spectral',
      tdi: 'spectral',
    };
    for (const [modality, target] of Object.entries(expected) as [ImagingModality, string][]) {
      const calls: [string, number][] = [];
      nudgeActiveGain(
        {
          modality,
          settings: { gainDb: 4 },
          color: { gainDb: -6 },
          spectral: { gainDb: 10 },
          setSettings: (p) => calls.push(['settings', p.gainDb]),
          setColor: (p) => calls.push(['color', p.gainDb]),
          setSpectral: (p) => calls.push(['spectral', p.gainDb]),
        },
        1,
      );
      const before = target === 'settings' ? 4 : target === 'color' ? -6 : 10;
      assert.deepEqual(calls, [[target, before + 2]], modality);
    }
  });

  it('clamps 2D gain at ±30 dB and colour and spectral gain at ±20 dB', () => {
    const st = (modality: ImagingModality, g: number) => ({
      modality,
      settings: { gainDb: g },
      color: { gainDb: g },
      spectral: { gainDb: g },
    });
    assert.equal(stepActiveGain(st('2d', 29), 1).gainDb, 30);
    assert.equal(stepActiveGain(st('2d', 22), 1).gainDb, 24);
    assert.equal(stepActiveGain(st('m-mode', -29), -1).gainDb, -30);
    assert.equal(stepActiveGain(st('color', 19), 1).gainDb, 20);
    assert.equal(stepActiveGain(st('cmm', -20), -1).gainDb, -20);
    assert.equal(stepActiveGain(st('pw', 20), 1).gainDb, 20);
    assert.equal(stepActiveGain(st('tdi', -19), -1).gainDb, -20);
    assert.equal(stepActiveGain(st('cw', 0), -1).gainDb, -2);
  });
});
