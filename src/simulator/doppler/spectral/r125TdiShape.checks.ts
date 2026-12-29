import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import { computePhaseMarks } from '@/simulator/core/beatChaining';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { tdiPreset, tdiRidge } from './r125TdiStrip';
import { SPECTRAL_BINS, spectralRange } from './spectrum';

// Walk both flanks from the crest outwards. Compare against the running
// minimum, so even a slow rebound made of single-bin steps is detected.
function checkDome(wave: number[], name: string, tolerance: number) {
  const peak = Math.max(...wave), crest = wave.indexOf(peak);
  assert.ok(peak > 0 && crest > 0 && crest < wave.length - 1, `${name} missing crest`);
  let rebound = 0;
  for (const step of [-1, 1]) {
    let low = peak;
    for (let i = crest; i >= 0 && i < wave.length; i += step) {
      low = Math.min(low, wave[i]!);
      rebound = Math.max(rebound, wave[i]! - low);
    }
  }
  assert.ok(rebound <= tolerance, `${name} rebound ${rebound} cm/s, peak ${peak} cm/s`);
  return crest;
}

// Interpolate the first half-height crossing on each flank of the main
// peak. Disconnected high columns must never count towards its width.
function halfWidthColumns(wave: number[], crest: number, step: number) {
  const half = wave[crest]! / 2;
  let i = crest;
  while (wave[i + step]! >= half) i += step;
  assert.ok(wave[i + step]! < half, 'missing S′ half-height crossing');
  return Math.abs(i - crest) + (wave[i]! - half) / (wave[i]! - wave[i + step]!);
}

for (const { id } of listCases()) test(`30D · ${id} · fixed A4C septal and lateral TDI domes`, () => {
  const c = loadCaseById(id);
  const aim = tdiPreset(id, 'a4c');
  for (const site of ['septal', 'lateral'] as const) {
    const gate = aim.a4cTdi?.[site];
    assert.ok(gate, site);
    const input = baseInput({ probe: aim.control, modality: 'tdi', ...gate, display: { width: 480, height: 380 } });
    const core = new SimulatorCore(c, input);
    try {
      // Keep the first beat's landmarks even if the clock advances into a new AF beat.
      core.step(0.1, false, { render2d: false });
      const m = computePhaseMarks(core.models.tables);
      // Sinus variability makes this beat's actual RR differ from the
      // nominal table duration. Measure the column spacing in beat phase.
      const { phase, sampleTimeS } = core.spectralStrip;
      const dp = phase[1]! - phase[0]!;
      const dt = sampleTimeS[1]! - sampleTimeS[0]!;
      assert.ok(dp > 0 && dt > 0);
      const phLateral = id === 'pulmonary-hypertension-rv' && site === 'lateral';
      const until = (phLateral ? 1 : m.ejectionEnd) * dt / dp + dt;
      for (let t = 0.1; t < until; t += 0.1) core.step(0.1, false, { render2d: false });
      const { head, cols } = core.spectralStrip;
      assert.ok(head > 0 && head < cols);
      const ridge = tdiRidge(core.spectralStrip, input.spectral);
      const s = ridge(m.ejectionStart, m.ejectionEnd, 1);
      const ejection = m.ejectionEnd - m.ejectionStart;
      assert.ok(Math.abs(s.length * dp - ejection) <= dp, `${site} incomplete ejection`);
      const peak = Math.max(...s);
      const crest = checkDome(s, `${site} S′`, 0.05 * peak);
      const width = (halfWidthColumns(s, crest, -1) + halfWidthColumns(s, crest, 1)) * dp / ejection;
      assert.ok(width >= 0.42, `${site} S′ FWHM ${100 * width}% of ejection`);

      if (phLateral) {
        // Atrial onset precedes the trough in partial fusion. Split at the
        // trough between the observed crests and include the final RR column.
        const e = ridge(m.mitralOpen, m.aStart, -1), a = ridge(m.aStart, 1, -1);
        const d = [...e, ...a];
        assert.ok(Math.abs(d.length * dp - (1 - m.mitralOpen)) <= dp);
        const from = e.indexOf(Math.max(...e)), to = e.length + a.indexOf(Math.max(...a));
        const split = d.indexOf(Math.min(...d.slice(from, to + 1)), from);
        const { vMin, vMax } = spectralRange(input.spectral);
        const bin = 100 * (vMax - vMin) / SPECTRAL_BINS;
        checkDome(d.slice(0, split + 1), 'PH lateral e′', bin + 1e-10);
        checkDome(d.slice(split), 'PH lateral a′', bin + 1e-10);
      }
    } finally {
      core.dispose();
    }
  }
});
