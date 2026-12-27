import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import type { AcquisitionSettings, PolarFrame } from '../types';
import { applyConsole, createConsoleState } from './consolePipeline';

/**
 * Console knobs on a rendered apical four-chamber view (low render tier): one CPU frame of the case's A4C before the
 * console, then the console alone, without persistence, at the settings under test.
 */
function a4cFrame(caseId: string, patch: Partial<AcquisitionSettings> = {}) {
  const caseDef = loadCaseById(caseId);
  const models = buildCaseModels(caseDef, baseInput().patient);
  const probe = canonicalControl(getViewTarget('a4c'), models.heart, models.thorax);
  const input = baseInput({ probe, quality: 'low' });
  input.settings = { ...input.settings, ...patch };
  const core = new SimulatorCore(caseDef, input);
  core.step(1 / 30);
  return { frame: core.lastFrame!, settings: input.settings };
}

function consoleImage(frame: PolarFrame, settings: AcquisitionSettings): Uint8ClampedArray {
  const out = new Uint8ClampedArray(frame.spec.lines * frame.spec.samples);
  applyConsole(frame, { ...settings, persistence: 0 }, createConsoleState(3), out);
  return out;
}

function median(values: number[]): number {
  assert.ok(values.length >= 40, `too few samples (${values.length})`);
  values.sort((a, b) => a - b);
  return values[values.length >> 1]!;
}

test('a lower dynamic range blackens the A4C cavities and keeps the walls', () => {
  const { frame, settings } = a4cFrame('normal-excellent-window');
  const at = (dynamicRangeDb: number) => {
    const out = consoleImage(frame, { ...settings, dynamicRangeDb });
    const blood: number[] = [];
    const myocardium: number[] = [];
    for (let i = 0; i < out.length; i++) {
      if (frame.tissue[i] === Tissue.Blood) blood.push(out[i]!);
      else if (frame.tissue[i] === Tissue.Myocardium) myocardium.push(out[i]!);
    }
    return { blood: median(blood), myocardium: median(myocardium) };
  };
  const dr70 = at(70);
  const dr40 = at(40);
  // THI DR 70 already renders near-black cavities (~3 grey); DR 40 drives cavity black while preserving walls.
  assert.ok(
    dr40.blood <= dr70.blood && dr40.blood <= 2 && dr70.myocardium - dr70.blood >= 45,
    `blood ${dr40.blood} at DR 40 vs ${dr70.blood} at 70 (myo ${dr70.myocardium})`,
  );
  assert.ok(dr40.myocardium >= 60, `myocardium ${dr40.myocardium} at DR 40 (${dr70.myocardium} at 70)`);
});

test('at 5 MHz the far field of a dilated heart fades to the noise background instead of turning white', () => {
  // median grey of everything inside the body at 12-16 cm, over the central 80% of the lines
  const deepBand = (patch: Partial<AcquisitionSettings>) => {
    const { frame, settings } = a4cFrame('hfref-severe-mr', patch);
    const out = consoleImage(frame, settings);
    const { lines, samples, depthCm } = frame.spec;
    const values: number[] = [];
    for (let li = Math.floor(lines * 0.1); li < Math.floor(lines * 0.9); li++)
      for (let si = 0; si < samples; si++) {
        const r = ((si + 0.5) * depthCm) / samples;
        const i = li * samples + si;
        if (r >= 12 && r < 16 && frame.tissue[i] !== Tissue.None) values.push(out[i]!);
      }
    return median(values);
  };
  const at25 = deepBand({});
  const at5 = deepBand({ frequencyMHz: 5 });
  // the uncapped default compensation reached 60 dB there and drew the band at ~165, brighter than the heart
  assert.ok(at5 <= at25 + 20, `12-16 cm at 5 MHz ${at5} vs ${at25} at 2.5 MHz`);
  assert.ok(at5 <= 105, `12-16 cm at 5 MHz ${at5}`);
});
