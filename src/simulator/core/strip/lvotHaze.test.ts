import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { SPECTRAL_BINS, spectralDefaultsFor, spectralDisplayLevel, spectralRange } from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

/** Median display grey (0 dB gain) of the flow-free +0.2..+0.5 m/s band, per strip column, with the column's phase. */
function lvotBandByColumn() {
  const c = loadCaseById('normal-excellent');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const base: SimInput = {
    ...baseInput(),
    probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
    modality: '2d',
    quality: 'high',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
  };
  const core = new SimulatorCore(c, base);
  try {
    for (let i = 0; i < 18; i++) core.step(0.05);
    const res = core.request({ kind: 'autoDopplerTarget', target: 'lvot' });
    assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, 'one-click LVOT gate');
    const tg = res.result;
    const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: -0.4 };
    core.setInput({ ...base, modality: 'pw', spectral, cursorThetaRad: tg.thetaRad, gateDepthCm: tg.rCm });
    for (let i = 0; i < 64; i++) core.step(0.05);
    const st = core.spectralStrip!;
    const { vMin, vMax } = spectralRange(spectral);
    const out: { phase: number; grey: number }[] = [];
    for (let col = 0; col < Math.min(st.cols, st.head); col++) {
      const vals: number[] = [];
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
        if (v >= 0.2 && v <= 0.5) vals.push(spectralDisplayLevel(st.display![col * SPECTRAL_BINS + b]!, 0));
      }
      vals.sort((a, b) => a - b);
      out.push({ phase: st.phase[col]!, grey: vals[vals.length >> 1]! * 255 });
    }
    return out;
  } finally {
    core.dispose();
  }
}

describe('LVOT PW background haze', () => {
  it('stays on through the beat: the sample volume is judged on the LVOT section, not on the label that flips under it', () => {
    const cols = lvotBandByColumn();
    const mean = (lo: number, hi: number) => {
      const g = cols.filter((c) => c.phase >= lo && c.phase < hi).map((c) => c.grey);
      assert.ok(g.length > 5, `columns in ${lo}-${hi}`);
      return g.reduce((s, x) => s + x, 0) / g.length;
    };
    const early = mean(0.12, 0.22);
    const mid = mean(0.3, 0.55);
    const late = mean(0.7, 0.9);
    // before: early systole and mid-diastole black (≈0), the +12 dB band only from mid-ejection to early diastole
    assert.ok(early > 8 && late > 8, `haze present outside mid-ejection (early ${early.toFixed(1)}, late ${late.toFixed(1)})`);
    // within 3 dB of the 42 dB display range (≈18/255)
    assert.ok(Math.abs(early - late) < 18 && Math.abs(mid - late) < 18,
      `no step in the haze (early ${early.toFixed(1)}, mid ${mid.toFixed(1)}, late ${late.toFixed(1)} /255)`);
  });
});
