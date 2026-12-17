import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CALCIUM_AMP,
  CALCIUM_BASE,
  MV_GRAZING_DIFFUSE_BOOST,
  calciumNodule,
} from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { applyConsole } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { isDisabledTipTarget } from '@/ui/Tooltip';

function renderHighGray(caseId: string, viewId: 'psax-mv' | 'psax-av' | 'plax', phase: number) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const cs = cycleStateAt(tables, phase);
  const hp = computeHeartPose(heart, cs);
  const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
  const spec = { ...polarSpecFor(settings, 'high'), elevationSamples: 3 as const };
  const physics = scenePhysicsFor(c, settings, { bloodFrame: 0 });
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(viewId), heart, thorax)), 1);
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render({ heart, heartPose: hp, thorax, physics }, beam, spec, phase, frame);
  const gray = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, gray);
  return { frame, gray, cs, hp };
}

function stats(vals: number[]) {
  const s = [...vals].sort((a, b) => a - b);
  const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
  const std = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length));
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * s.length))] ?? 0;
  return { n: vals.length, mean, std, p10: q(0.1), p50: q(0.5), p90: q(0.9) };
}

describe('R35 Ola A — 2D HIGH fidelity (open MV grazing, nodular calcium, strip HUD & disabled tooltips)', () => {
  it('lifts open grazing anterior mitral leaflet in normal PSAX-MV HIGH while staying 1:1 with WebGL2 and bounded in systole', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MV_GRAZING_DIFFUSE_BOOST, MV_GRAZING_DIFFUSE_BOOST);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.ok(src.includes('MV_GRAZING_DIFFUSE_BOOST'));
      assert.ok(src.includes('clamp(MVL_OPEN, 0.0, 1.0)'));
      assert.ok(src.includes('uElevK == 0.0 && (structure == S_MV_ANT || structure == S_MV_POST)'));
    }

    const dia = renderHighGray('normal-excellent-window', 'psax-mv', 0.62);
    assert.ok(dia.hp.valves.mitral.open > 0.85, `expected open MV in diastole, got ${dia.hp.valves.mitral.open}`);
    const mvAnt: number[] = [];
    const mvPost: number[] = [];
    const lvBlood: number[] = [];
    for (let i = 0; i < dia.frame.structure.length; i++) {
      const st = dia.frame.structure[i]!;
      const ti = dia.frame.tissue[i]!;
      if (ti === Tissue.Valve && st === Structure.MitralAnterior) mvAnt.push(dia.gray[i]!);
      else if (ti === Tissue.Valve && st === Structure.MitralPosterior) mvPost.push(dia.gray[i]!);
      else if (ti === Tissue.Blood && st === Structure.LvCavity) lvBlood.push(dia.gray[i]!);
    }
    const antS = stats(mvAnt);
    const postS = stats(mvPost);
    const bloodS = stats(lvBlood);
    assert.ok(antS.n > 150, `expected >150 MV_ant samples, got ${antS.n}`);
    assert.ok(
      antS.mean >= 85 && antS.mean <= 125,
      `open PSAX-MV anterior leaflet mean ${antS.mean.toFixed(1)} must sit in [85, 125] (was 65.2)`,
    );
    assert.ok(
      antS.mean - bloodS.mean >= 35,
      `open PSAX-MV anterior contrast over blood ${(antS.mean - bloodS.mean).toFixed(1)} must be >= 35`,
    );
    assert.ok(postS.mean >= 100 && postS.mean <= 145, `open PSAX-MV posterior mean ${postS.mean.toFixed(1)} out of range`);

    // Systole: mvOpen === 0 -> closed mitral leaflets retain their normal PLAX brightness without grazing inflation
    const sys = renderHighGray('normal-excellent-window', 'plax', 0.15);
    assert.equal(sys.hp.valves.mitral.open, 0);
    const sysAnt: number[] = [];
    const sysPost: number[] = [];
    for (let i = 0; i < sys.frame.structure.length; i++) {
      if (sys.frame.tissue[i] !== Tissue.Valve) continue;
      if (sys.frame.structure[i] === Structure.MitralAnterior) sysAnt.push(sys.gray[i]!);
      else if (sys.frame.structure[i] === Structure.MitralPosterior) sysPost.push(sys.gray[i]!);
    }
    const sysAntS = stats(sysAnt);
    const sysPostS = stats(sysPost);
    assert.ok(sysAntS.n >= 30 && sysAntS.mean >= 115 && sysAntS.mean <= 155, `systolic PLAX MV_ant mean=${sysAntS.mean.toFixed(1)}`);
    assert.ok(sysPostS.n >= 20 && sysPostS.mean >= 95 && sysPostS.mean <= 140, `systolic PLAX MV_post mean=${sysPostS.mean.toFixed(1)}`);
  });

  it('produces symmetric nodular calcium modulation (CPU<->GLSL 1:1) with realistic calcific texture in EAo and EM', () => {
    // Mathematical symmetry & monotonicity of calciumNodule
    assert.equal(calciumNodule(0), 0);
    assert.equal(calciumNodule(1), 1);
    assert.ok(Math.abs(calciumNodule(0.5) - 0.5) < 1e-12);
    for (const x of [0.1, 0.25, 0.32, 0.41, 0.48]) {
      assert.ok(
        Math.abs(calciumNodule(x) + calciumNodule(1 - x) - 1) < 1e-12,
        `symmetry failed at x=${x}`,
      );
      assert.ok(calciumNodule(x) <= calciumNodule(x + 0.05), `monotonicity failed at x=${x}`);
    }
    // Mean linear factor = 0.90 (calibrated for 3-plane HIGH elevation) and peak/valley contrast >= 5x (~15 dB)
    const meanLinear = CALCIUM_BASE + 0.5 * CALCIUM_AMP;
    assert.ok(Math.abs(meanLinear - 0.9) < 1e-12, `expected mean linear factor 0.90, got ${meanLinear}`);
    const contrastRatio = (CALCIUM_BASE + CALCIUM_AMP) / CALCIUM_BASE;
    assert.ok(contrastRatio >= 5.0, `calcific nodular contrast ratio ${contrastRatio.toFixed(2)} must be >= 5.0`);
    assert.ok(GLSL_GENERATED.includes('float calciumNodule(float noise)'));
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.ok(src.includes('calciumNodule(lat(m * CALCIUM_FREQ + CALCIUM_OFFSET, 1))'));
    }

    const asPsax = renderHighGray('aortic-stenosis-severe', 'psax-av', 0.15);
    const av: number[] = [];
    for (let i = 0; i < asPsax.frame.structure.length; i++) {
      if (asPsax.frame.tissue[i] === Tissue.Valve && asPsax.frame.structure[i] === Structure.AorticValve) {
        av.push(asPsax.gray[i]!);
      }
    }
    const avS = stats(av);
    assert.ok(avS.n > 300, `expected >300 EAo AV samples, got ${avS.n}`);
    assert.ok(
      avS.mean >= 155 && avS.mean <= 185,
      `EAo calcified AV mean ${avS.mean.toFixed(1)} must sit in [155, 185]`,
    );
    assert.ok(avS.std >= 27, `EAo calcified AV std ${avS.std.toFixed(1)} must show nodular texture (>= 27, was 24.5)`);
    assert.ok(avS.p90 - avS.p10 >= 68, `EAo AV p90-p10 ${avS.p90 - avS.p10} must be >= 68`);

    // Rheumatic MS PSAX-MV: nodular anterior calcification + well-defined posterior fish-mouth rim
    const msPsax = renderHighGray('mitral-stenosis-severe', 'psax-mv', 0.62);
    const msAnt: number[] = [];
    const msPost: number[] = [];
    for (let i = 0; i < msPsax.frame.structure.length; i++) {
      if (msPsax.frame.tissue[i] !== Tissue.Valve) continue;
      if (msPsax.frame.structure[i] === Structure.MitralAnterior) msAnt.push(msPsax.gray[i]!);
      else if (msPsax.frame.structure[i] === Structure.MitralPosterior) msPost.push(msPsax.gray[i]!);
    }
    const msAntS = stats(msAnt);
    const msPostS = stats(msPost);
    assert.ok(msAntS.std >= 28, `EM PSAX-MV anterior std ${msAntS.std.toFixed(1)} must show nodular texture (>= 28)`);
    assert.ok(msPostS.mean >= 130, `EM PSAX-MV posterior mean ${msPostS.mean.toFixed(1)} must stay well-defined (>= 130)`);
  });

  it('detects disabled tooltip targets directly, via disabled ancestor, and for wrapper controls (RotationDial/Slider/Toggle)', () => {
    const stub = (opts: {
      disabledSelfOrAncestor?: boolean;
      interactive?: boolean;
      hasDisabledChild?: boolean;
      hasEnabledChild?: boolean;
    }) => ({
      closest: () => (opts.disabledSelfOrAncestor ? ({} as Element) : null),
      matches: () => Boolean(opts.interactive),
      querySelector: (sel: string) => {
        if (sel.includes(':disabled, [aria-disabled="true"]')) return opts.hasDisabledChild ? ({} as Element) : null;
        return opts.hasEnabledChild ? ({} as Element) : null;
      },
    });

    // Direct disabled button or ancestor with aria-disabled="true"
    assert.equal(isDisabledTipTarget(stub({ disabledSelfOrAncestor: true, interactive: true })), true);
    assert.equal(isDisabledTipTarget(stub({ disabledSelfOrAncestor: true, interactive: false })), true);
    // Enabled interactive button
    assert.equal(isDisabledTipTarget(stub({ interactive: true })), false);
    // Wrapper div (RotationDial / Slider / Toggle) whose sole inner control is disabled
    assert.equal(isDisabledTipTarget(stub({ interactive: false, hasDisabledChild: true, hasEnabledChild: false })), true);
    // Wrapper div with an enabled inner control (or mixed enabled + disabled) stays eligible for its tooltip
    assert.equal(isDisabledTipTarget(stub({ interactive: false, hasDisabledChild: false, hasEnabledChild: true })), false);
    assert.equal(isDisabledTipTarget(stub({ interactive: false, hasDisabledChild: true, hasEnabledChild: true })), false);
  });
});
