import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { BMODE_IMAGE_PRESETS, type BmodePresetId, type BmodePresetPatch } from './imagePresets';

const LV_WALL = new Set<number>([
  Structure.LvWallSeptal,
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.LvApex,
]);

/** Probability that a grey of `a` is brighter than one of `b` (ties count half): the ROC area of the two sets. */
function rocArea(a: number[], b: number[]): number {
  const ha = new Float64Array(256);
  const hb = new Float64Array(256);
  for (const v of a) ha[v]!++;
  for (const v of b) hb[v]!++;
  let below = 0;
  let sum = 0;
  for (let g = 0; g < 256; g++) {
    sum += ha[g]! * (below + 0.5 * hb[g]!);
    below += hb[g]!;
  }
  return sum / (a.length * b.length);
}

interface Shown {
  blood: number;
  myo: number;
  deepMyo: number;
  /** ROC area of LV wall greys against LV cavity greys, all depths: how well a grey separates wall from cavity. */
  wallCavityAuc: number;
  lvCavity: number;
}

/**
 * Median grey of blood and myocardium in the 4-8 cm and 8-16 cm depths of the normal A4C (low tier), and the LV wall
 * against the LV cavity at every depth.
 */
function render(patch: BmodePresetPatch): Shown {
  const caseDef = loadCaseById('normal-excellent-window');
  const models = buildCaseModels(caseDef, baseInput().patient);
  const inp = baseInput({ probe: canonicalControl(getViewTarget('a4c'), models.heart, models.thorax) });
  inp.settings = { ...inp.settings, ...patch };
  const core = new SimulatorCore(caseDef, inp);
  for (let k = 0; k < 6; k++) core.step(1 / 30);
  const display = (core as unknown as { display: Uint8ClampedArray }).display;
  const { spec, tissue, structure } = core.lastFrame!;
  const blood: number[] = [];
  const myo: number[] = [];
  const deepMyo: number[] = [];
  const lvWall: number[] = [];
  const lvCavity: number[] = [];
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
      if (LV_WALL.has(structure[i]!) && tissue[i] === Tissue.Myocardium) lvWall.push(display[i]!);
      else if (structure[i] === Structure.LvCavity) lvCavity.push(display[i]!);
    }
  }
  const median = (v: number[]): number => v.sort((a, b) => a - b)[v.length >> 1]!;
  return {
    blood: median(blood),
    myo: median(myo),
    deepMyo: median(deepMyo),
    wallCavityAuc: rocArea(lvWall, lvCavity),
    lvCavity: median(lvCavity),
  };
}

describe('B-mode image presets on the normal A4C', () => {
  const shown = new Map<BmodePresetId, Shown>();
  for (const preset of BMODE_IMAGE_PRESETS) shown.set(preset.id, render(preset.patch));

  it('keeps the cavity dark with every preset', () => {
    for (const [id, s] of shown) assert.ok(s.blood <= 70, `${id}: cavity ${s.blood} at 4-8 cm`);
  });

  // At 3.0 MHz with edge 0.3 the walls fell from 77 to 63 grey and the AUC from 0.960 (Estándar) to 0.900; at 2.5 MHz
  // with edge 0.15 it is 0.959 and the cavity 29 grey against 44.
  it('Endocardio darkens the LV cavity and separates wall from cavity as well as Estándar', () => {
    const endo = shown.get('endocardium')!;
    const std = shown.get('standard')!;
    assert.ok(
      endo.wallCavityAuc >= std.wallCavityAuc - 0.015,
      `wall/cavity AUC ${endo.wallCavityAuc.toFixed(3)} vs Estándar ${std.wallCavityAuc.toFixed(3)}`,
    );
    // Standard THI already renders jet-black blood (~3 grey); Endocardio must stay at least as dark (<= 2 grey).
    assert.ok(
      endo.lvCavity <= std.lvCavity && endo.lvCavity <= 2,
      `LV cavity ${endo.lvCavity} vs Estándar ${std.lvCavity}`,
    );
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
