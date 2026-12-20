import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  lvEndoTrabecularDb,
  lvMyoGrainScale,
  lvMyoMacroDb,
  MYO_DISARRAY_IB_FULL,
  MYO_DISARRAY_IB_MIN,
  MYO_GRAIN_DISARRAY_SCALE,
  MYO_GRAIN_SCALE,
  MYO_MACRO_DB,
  MYO_MACRO_FREQ,
  MYO_MACRO_OFFSET,
  MYO_TRABEC_DB,
  MYO_TRABEC_DEPTH,
  MYO_TRABEC_FREQ,
  MYO_TRABEC_OFFSET,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

describe('R54 · Myocardial Multi-Scale Microstructure & Subendocardial Trabeculation', () => {
  it('tapers macro-fascicle, trabecular, and grain functions smoothly under disarray and mirrors all 3 in GLSL', () => {
    // 1) lvMyoMacroDb: full MYO_MACRO_DB on normal/LVH, tapering smoothly to 0 under HOCM disarray
    assert.equal(lvMyoMacroDb(1.0), MYO_MACRO_DB);
    assert.equal(lvMyoMacroDb(MYO_DISARRAY_IB_MIN), MYO_MACRO_DB);
    const midIb = 0.5 * (MYO_DISARRAY_IB_MIN + MYO_DISARRAY_IB_FULL);
    const midMacro = lvMyoMacroDb(midIb);
    assert.ok(midMacro > 0 && midMacro < MYO_MACRO_DB, `midpoint macroDb=${midMacro} must taper smoothly`);
    assert.equal(lvMyoMacroDb(MYO_DISARRAY_IB_FULL), 0);
    assert.equal(lvMyoMacroDb(MYO_DISARRAY_IB_FULL + 0.5), 0);

    // 2) lvEndoTrabecularDb: peaks at endocardium (u = 0), strictly C1-zero at/beyond MYO_TRABEC_DEPTH, negative, and NaN
    assert.equal(lvEndoTrabecularDb(-0.01, 1.0), 0);
    assert.equal(lvEndoTrabecularDb(Number.NaN, 1.0), 0);
    assert.equal(lvEndoTrabecularDb(0, 1.0), MYO_TRABEC_DB);
    assert.ok(
      lvEndoTrabecularDb(0.15, 1.0) > 0 && lvEndoTrabecularDb(0.15, 1.0) < MYO_TRABEC_DB,
      'mid-subendocardial trabeculation must attenuate monotonically',
    );
    assert.equal(lvEndoTrabecularDb(MYO_TRABEC_DEPTH, 1.0), 0);
    assert.equal(lvEndoTrabecularDb(0.5, 1.0), 0);
    assert.ok(
      Math.abs(lvEndoTrabecularDb(0, MYO_DISARRAY_IB_FULL) - MYO_TRABEC_DB * 0.4) < 1e-9,
      'disarray retains 40% subendocardial trabecular roughness without over-stacking',
    );

    // 3) lvMyoGrainScale: enhances normal/LVH coherent fiber glints and tapers smoothly under disarray
    assert.equal(lvMyoGrainScale(1.0), MYO_GRAIN_SCALE);
    assert.equal(lvMyoGrainScale(MYO_DISARRAY_IB_MIN), MYO_GRAIN_SCALE);
    const midGrain = lvMyoGrainScale(midIb);
    assert.ok(midGrain > MYO_GRAIN_DISARRAY_SCALE && midGrain < MYO_GRAIN_SCALE);
    assert.equal(lvMyoGrainScale(MYO_DISARRAY_IB_FULL), MYO_GRAIN_DISARRAY_SCALE);

    // 4) GLSL constant exports & shader call sites (diffuseExtraDb kept strictly separate from interfaceGain)
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_MACRO_FREQ, MYO_MACRO_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_MACRO_DB, MYO_MACRO_DB);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_MACRO_OFFSET, MYO_MACRO_OFFSET);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_TRABEC_DEPTH, MYO_TRABEC_DEPTH);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_TRABEC_FREQ, MYO_TRABEC_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_TRABEC_DB, MYO_TRABEC_DB);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_TRABEC_OFFSET, MYO_TRABEC_OFFSET);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_GRAIN_SCALE, MYO_GRAIN_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_GRAIN_DISARRAY_SCALE, MYO_GRAIN_DISARRAY_SCALE);

    assert.match(GLSL_GENERATED, /float\s+lvMyoMacroDb\s*\(/);
    assert.match(GLSL_GENERATED, /float\s+lvEndoTrabecularDb\s*\(/);
    assert.match(GLSL_GENERATED, /float\s+lvMyoGrainScale\s*\(/);
    assert.match(GLSL_PASS_A_MAIN, /lvMyoMacroDb\(MYO_IB\)/);
    assert.match(GLSL_PASS_A_MAIN, /lvEndoTrabecularDb\(transmural,\s*MYO_IB\)/);
    assert.match(GLSL_PASS_A_MAIN, /diffuseExtraDb/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /lvMyoMacroDb\(MYO_IB\)/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /lvEndoTrabecularDb\(transmural,\s*MYO_IB\)/);
    assert.match(GLSL_PASS_B_MAIN, /lvMyoGrainScale\(MYO_IB\)/);
  });

  it('enriches LV myocardial multi-scale contrast in HIGH tier across A4C ED/ES, PLAX, and PSAX-PM without brightening cavities or over-stacking HOCM', () => {
    const renderer = new ProceduralSliceRenderer();
    const render = (caseId: string, viewId: string, phase: number) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
        1,
      );
      const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
      const spec = polarSpecFor(acq, 'high');
      const frame = allocPolarFrame(spec);
      renderer.render(
        { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) },
        bm,
        spec,
        phase,
        frame,
      );
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);
      return { frame, u8 };
    };

    const statsOf = (arr: number[]) => {
      const s = [...arr].sort((a, b) => a - b);
      const mean = s.reduce((a, b) => a + b, 0) / s.length;
      const std = Math.sqrt(s.reduce((a, v) => a + (v - mean) ** 2, 0) / s.length);
      return {
        p50: s[Math.floor(0.5 * (s.length - 1))] ?? 0,
        p90: s[Math.floor(0.9 * (s.length - 1))] ?? 0,
        std,
      };
    };

    const extract = (r: ReturnType<typeof render>) => {
      const lv: number[] = [];
      const myo: number[] = [];
      for (let i = 0; i < r.u8.length; i++) {
        const st = r.frame.structure[i]!;
        if (st === Structure.LvCavity) lv.push(r.u8[i]!);
        else if (r.frame.tissue[i] === Tissue.Myocardium && st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
          myo.push(r.u8[i]!);
        }
      }
      return { lv: statsOf(lv), myo: statsOf(myo) };
    };

    const a4cEd = extract(render('normal-excellent-window', 'a4c', 0.0));
    const a4cEs = extract(render('normal-excellent-window', 'a4c', 0.36));
    const plaxEd = extract(render('normal-excellent-window', 'plax', 0.0));
    const psaxPmEd = extract(render('normal-excellent-window', 'psax-pm', 0.0));
    const hocmEd = extract(render('hocm-sam', 'a4c', 0.0));

    // Clean blood pools preserved
    assert.ok(a4cEd.lv.p50 <= 50, `A4C ED LV cavity p50=${a4cEd.lv.p50} expected <= 50`);
    assert.ok(plaxEd.lv.p50 <= 50, `PLAX ED LV cavity p50=${plaxEd.lv.p50} expected <= 50`);
    assert.ok(psaxPmEd.lv.p50 <= 50, `PSAX-PM ED LV cavity p50=${psaxPmEd.lv.p50} expected <= 50`);
    // Multi-scale myocardial variance & bright fiber peaks lifted toward CAMUS without blowing out PLAX
    assert.ok(a4cEd.myo.std >= 24.0, `A4C ED myo std=${a4cEd.myo.std.toFixed(1)} expected >= 24.0`);
    assert.ok(a4cEd.myo.p90 >= 124, `A4C ED myo p90=${a4cEd.myo.p90} expected >= 124`);
    assert.ok(a4cEs.myo.p50 >= 80, `A4C ES myo p50=${a4cEs.myo.p50} expected >= 80`);
    assert.ok(plaxEd.myo.p50 >= 115 && plaxEd.myo.p50 <= 145, `PLAX ED myo p50=${plaxEd.myo.p50} out of [115, 145]`);
    // R66 damped unphysical parasternal blood-pool blowout on the inferior wall, tightening PSAX-PM pooled p90/std
    // while keeping strong true myocardial multi-scale contrast (std ~31.6, p90 ~139).
    assert.ok(psaxPmEd.myo.std >= 28 && psaxPmEd.myo.p90 >= 132, `PSAX-PM ED myo std=${psaxPmEd.myo.std.toFixed(1)} p90=${psaxPmEd.myo.p90}`);
    // HOCM disarray stays bounded (no destructive stacking)
    assert.ok(hocmEd.myo.p50 >= 90 && hocmEd.myo.p50 <= 135, `HOCM A4C ED myo p50=${hocmEd.myo.p50} out of [90, 135]`);
  });
});
