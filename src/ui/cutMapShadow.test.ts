import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { expectedTransmission } from '@/simulator/view-recognition/viewQuality';
import { boneShadow, CUT_AIR_SHADOW, CUT_MAP_CONTEXT, sectionStructures } from './cutMap';

/**
 * The map dims what the image darkens: in the canonical PLAX and PSAX-AV a rib or the costal cartilage lies over part
 * of the heart, and the heart behind it barely returns an echo; the A4C window is a clear intercostal space.
 */
test('the map marks the heart behind bone where the beam reaching it is weak, and nothing in a clear apical window', () => {
  const live = baseInput({ display: { width: 320, height: 260 } });
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  const context = new Set<number>(CUT_MAP_CONTEXT);
  try {
    for (const [viewId, minLines] of [
      ['plax', 10],
      ['psax-av', 10],
      ['a4c', 0],
    ] as const) {
      const preset = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(preset?.kind === 'canonicalControl');
      core.setInput({ ...live, probe: preset.control });
      let out: SimOutput | null = null;
      for (let i = 0; i < 14; i++) {
        const o = core.step(1 / 30);
        if (o) {
          if (out) core.recycle(out.rgba);
          out = o;
        }
      }
      assert.ok(out?.structure.length, `${viewId}: a frame with its structure map`);
      const p = out.polar;
      const mask = boneShadow(sectionStructures(out.structure, p.samples), p.samples);
      const transmission = core.lastFrame!.transmission;
      let lines = 0,
        heart = 0,
        weak = 0;
      for (let li = 0; li < p.lines; li++) {
        let marked = false;
        for (let si = 0; si < p.samples; si++) {
          const k = li * p.samples + si;
          if (!mask[k]) continue;
          marked = true;
          const id = out.structure[k]!;
          if (id === 0 || id === CUT_AIR_SHADOW || context.has(id)) continue;
          heart++;
          const r = ((si + 0.5) / p.samples) * p.depthCm;
          const expected = expectedTransmission(r, live.settings.frequencyMHz, live.settings.harmonics);
          if ((transmission[k] ?? 0) < 0.3 * expected) weak++;
        }
        if (marked) lines++;
      }
      if (minLines === 0) {
        assert.equal(lines, 0, `${viewId}: no line marked`);
        continue;
      }
      assert.ok(lines >= minLines, `${viewId}: ${lines} lines behind bone`);
      assert.ok(heart > 0 && weak / heart >= 0.75, `${viewId}: ${weak}/${heart} heart samples behind bone are weak`);
    }
  } finally {
    core.dispose();
  }
});
