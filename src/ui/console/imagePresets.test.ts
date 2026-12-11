import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { BMODE_IMAGE_PRESETS, type BmodePresetId, type BmodePresetPatch } from './imagePresets';

/** Median grey of blood and myocardium in the 4-8 cm and 8-16 cm depths of the normal A4C (low tier). */
function render(patch: BmodePresetPatch): { blood: number; myo: number; deepMyo: number } {
  const caseDef = loadCaseById('normal-excellent-window');
  const models = buildCaseModels(caseDef, baseInput().patient);
  const inp = baseInput({ probe: controlThroughCrux(getViewTarget('a4c'), models.heart, models.thorax, null) });
  inp.settings = { ...inp.settings, ...patch };
  const core = new SimulatorCore(caseDef, inp);
  for (let k = 0; k < 6; k++) core.step(1 / 30);
  const display = (core as unknown as { display: Uint8ClampedArray }).display;
  const { spec, tissue } = core.lastFrame!;
  const blood: number[] = [];
  const myo: number[] = [];
  const deepMyo: number[] = [];
  for (let li = Math.floor(spec.lines * 0.1); li < Math.floor(spec.lines * 0.9); li++) {
    for (let si = 0; si < spec.samples; si++) {
      const i = li * spec.samples + si;
      const depthCm = ((si + 0.5) / spec.samples) * spec.depthCm;
      if (depthCm >= 4 && depthCm < 8) {
        if (tissue[i] === Tissue.Blood) blood.push(display[i]!);
        if (tissue[i] === Tissue.Myocardium) myo.push(display[i]!);
      } else if (depthCm >= 8 && tissue[i] === Tissue.Myocardium) {
        deepMyo.push(display[i]!);
      }
    }
  }
  const median = (v: number[]): number => v.sort((a, b) => a - b)[v.length >> 1]!;
  return { blood: median(blood), myo: median(myo), deepMyo: median(deepMyo) };
}

describe('B-mode image presets on the normal A4C', () => {
  const shown = new Map<BmodePresetId, ReturnType<typeof render>>();
  for (const preset of BMODE_IMAGE_PRESETS) shown.set(preset.id, render(preset.patch));

  it('keeps the cavity dark with every preset', () => {
    for (const [id, s] of shown) assert.ok(s.blood <= 70, `${id}: cavity ${s.blood} at 4-8 cm`);
  });

  it('Penetración trades frequency for depth: harmonics at 1.75 MHz, walls apart from the cavity, a brighter far field', () => {
    const pen = BMODE_IMAGE_PRESETS.find((p) => p.id === 'penetration')!.patch;
    assert.ok(pen.harmonics && pen.frequencyMHz <= 2.2, 'the penetration lesson asks for 2.2 MHz or less');
    const s = shown.get('penetration')!;
    assert.ok(s.myo - s.blood >= 25, `wall ${s.myo} vs cavity ${s.blood} at 4-8 cm`);
    const std = shown.get('standard')!;
    assert.ok(s.deepMyo > std.deepMyo, `far myocardium ${s.deepMyo} vs Estándar ${std.deepMyo}`);
  });
});
