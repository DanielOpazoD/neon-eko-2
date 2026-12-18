import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  ELEV_SIDE_WEIGHT_FUND,
  ELEV_SIDE_WEIGHT_THI,
  ELEV_SIDE_WEIGHT_THI_NEAR,
  ELEV_THI_RAMP_HI_CM,
  ELEV_THI_RAMP_LO_CM,
  elevSideWeightAt,
  HETERO_DB_LV_MYO,
  HETERO_DB_MYO,
  LA_WALL_OBLIQUE,
  lvMyoHeteroDb,
  MYO_DISARRAY_IB_FULL,
  MYO_DISARRAY_IB_MIN,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import {
  applyConsole,
  createConsoleState,
  LOG_KNEE_SPAN,
  LOG_KNEE_START,
  softKneeCompress,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

describe('R47 · GPU Forensic B-mode Calibration (HOCM Non-Stacking, 3D COLE Depth THI, Oblique LA Wall, Highlight Headroom)', () => {
  it('tapers LV myocardial heterogeneity cleanly under hypertrophic disarray and mirrors lvMyoHeteroDb + elevSideWeightAt in GLSL', () => {
    // 1) Normal/LVH hearts below MYO_DISARRAY_IB_MIN receive full HETERO_DB_LV_MYO (8.4 dB)
    assert.equal(lvMyoHeteroDb(1.0), HETERO_DB_LV_MYO);
    assert.equal(lvMyoHeteroDb(MYO_DISARRAY_IB_MIN), HETERO_DB_LV_MYO);

    // 2) Hypertrophic/infiltrative disarray hearts smoothly taper to HETERO_DB_MYO (6 dB) so myoDisarrayGain never double-stacks
    const mid = lvMyoHeteroDb(0.5 * (MYO_DISARRAY_IB_MIN + MYO_DISARRAY_IB_FULL));
    assert.ok(mid > HETERO_DB_MYO && mid < HETERO_DB_LV_MYO, `midpoint heterogeneity=${mid} must sit between 6 and 8.4 dB`);
    assert.equal(lvMyoHeteroDb(MYO_DISARRAY_IB_FULL), HETERO_DB_MYO);
    assert.equal(lvMyoHeteroDb(2.5), HETERO_DB_MYO);

    // 3) 12-depth 3D broadband-COLE nonlinear THI elevation weight: tighter near-field -> smooth far-field ramp
    assert.equal(elevSideWeightAt(0, 3.0), ELEV_SIDE_WEIGHT_FUND);
    assert.equal(elevSideWeightAt(0, 12.0), ELEV_SIDE_WEIGHT_FUND);
    assert.equal(elevSideWeightAt(1, ELEV_THI_RAMP_LO_CM), ELEV_SIDE_WEIGHT_THI_NEAR);
    assert.equal(elevSideWeightAt(1, 3.0), ELEV_SIDE_WEIGHT_THI_NEAR);
    assert.equal(elevSideWeightAt(1, ELEV_THI_RAMP_HI_CM), ELEV_SIDE_WEIGHT_THI);
    assert.equal(elevSideWeightAt(1, 14.0), ELEV_SIDE_WEIGHT_THI);
    const midElev = elevSideWeightAt(1, 0.5 * (ELEV_THI_RAMP_LO_CM + ELEV_THI_RAMP_HI_CM));
    assert.ok(
      midElev > ELEV_SIDE_WEIGHT_THI_NEAR && midElev < ELEV_SIDE_WEIGHT_THI,
      `THI mid-depth side weight=${midElev} must transition smoothly`,
    );

    // 4) Exact GLSL wiring & constants parity (no dead elevSideWeight copy left in GLSL_GENERATED)
    assert.match(GLSL_PASS_A_MAIN, /lvMyoHeteroDb\(MYO_IB\)/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /lvMyoHeteroDb\(MYO_IB\)/);
    assert.match(GLSL_PASS_B_MAIN, /elevSideWeightAt\(HARM,\s*r\)/);
    assert.doesNotMatch(GLSL_GENERATED, /float\s+elevSideWeight\s*\(/);
    for (const sym of [
      'ELEV_SIDE_WEIGHT_THI_NEAR',
      'ELEV_THI_RAMP_LO_CM',
      'ELEV_THI_RAMP_HI_CM',
    ]) {
      assert.ok(sym in ACOUSTIC_GLSL_CONSTANTS, `ACOUSTIC_GLSL_CONSTANTS missing ${sym}`);
    }
  });

  it('keeps highlight soft-knee C1 monotonic with CAMUS specular headroom and preserves calibrated tissue/console anchors', () => {
    assert.equal(LOG_KNEE_START, 0.81);
    assert.equal(LOG_KNEE_SPAN, 0.41);
    assert.equal(LA_WALL_OBLIQUE, 1.05);
    assert.equal(TISSUE_PROPS[Tissue.Myocardium]!.attenuation, 0.9);
    assert.equal(DEFAULT_ACQUISITION.dynamicRangeDb, 70);

    // Identity up to knee start, smooth strictly monotonic compression up to Y_WHITE = LOG_KNEE_START + LOG_KNEE_SPAN
    assert.equal(softKneeCompress(0.5), 0.5);
    assert.equal(softKneeCompress(LOG_KNEE_START), LOG_KNEE_START);
    let prev = softKneeCompress(LOG_KNEE_START);
    for (let k = 1; k <= 40; k++) {
      const y = LOG_KNEE_START + (LOG_KNEE_SPAN * k) / 40;
      const out = softKneeCompress(y);
      assert.ok(out > prev, `softKneeCompress non-monotonic at y=${y}: ${out} <= ${prev}`);
      prev = out;
    }
    assert.equal(softKneeCompress(LOG_KNEE_START + LOG_KNEE_SPAN), 1);
  });

  it('delivers CAMUS-matched contrast, specular headroom, oblique ES LA wall visibility, and bounded HOCM/LVH texture', () => {
    const render = (caseId: string, viewId: 'a4c' | 'a2c', phase: number) => {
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
      new ProceduralSliceRenderer().render(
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

    const pct = (a: number[], q: number) => {
      const s = [...a].sort((x, y) => x - y);
      return s[Math.floor(q * (s.length - 1))] ?? 0;
    };

    // 1) Normal A4C ED: CAMUS-matched myocardial contrast, bright specular p99 headroom, crisp dark cavity
    const norm = render('normal-excellent-window', 'a4c', 0.0);
    const lv: number[] = [];
    const myo: number[] = [];
    const sec: number[] = [];
    for (let i = 0; i < norm.u8.length; i++) {
      if (norm.u8[i]! > 4) sec.push(norm.u8[i]!);
      if (norm.frame.structure[i] === Structure.LvCavity) lv.push(norm.u8[i]!);
      if (norm.frame.structure[i]! >= Structure.LvWallSeptal && norm.frame.structure[i]! <= Structure.LvApex) {
        myo.push(norm.u8[i]!);
      }
    }
    const myoP50 = pct(myo, 0.5);
    const lvP50 = pct(lv, 0.5);
    const p99 = pct(sec, 0.99);
    assert.ok(myoP50 >= 85 && myoP50 <= 125, `Normal A4C ED myo p50=${myoP50} outside CAMUS [85, 125]`);
    assert.ok(myoP50 - lvP50 >= 42, `Normal A4C ED myo-LV contrast=${myoP50 - lvP50} should be >= 42`);
    assert.ok(p99 >= 175 && p99 <= 245, `Normal A4C ED p99=${p99} should match CAMUS brightGreyP99 [175, 245]`);

    // 2) Normal A2C ES: LA_WALL_OBLIQUE = 1.05 keeps grazing systolic LA wall clearly distinct over LA cavity
    const a2cEs = render('normal-excellent-window', 'a2c', 0.36);
    const laWall: number[] = [];
    const laCav: number[] = [];
    for (let i = 0; i < a2cEs.u8.length; i++) {
      if (a2cEs.frame.structure[i] === Structure.LaWall) laWall.push(a2cEs.u8[i]!);
      if (a2cEs.frame.structure[i] === Structure.LaCavity) laCav.push(a2cEs.u8[i]!);
    }
    const laWallP50 = pct(laWall, 0.5);
    const laCavP50 = pct(laCav, 0.5);
    assert.ok(
      laWallP50 - laCavP50 >= 25,
      `Normal A2C ES LA wall (${laWallP50}) should stay clearly distinct over LA cavity (${laCavP50})`,
    );

    // 3) HOCM A4C ED: hypertrophic septum stays textured without flat white clipping or dark double-stacking holes
    const hocm = render('hocm-sam', 'a4c', 0.0);
    const sept: number[] = [];
    for (let i = 0; i < hocm.u8.length; i++) {
      if (hocm.frame.structure[i] === Structure.LvWallSeptal) sept.push(hocm.u8[i]!);
    }
    const septP50 = pct(sept, 0.5);
    const septP99 = pct(sept, 0.99);
    assert.ok(septP50 >= 80 && septP50 <= 165, `HOCM A4C septal p50=${septP50} out of range`);
    assert.ok(septP99 < 252, `HOCM A4C septal p99=${septP99} must retain headroom without hard white clipping`);

    // 4) HFpEF concentric LVH A2C ES: full laminar LV grain without basal LA collapse
    const hfpef = render('hfpef-concentric-lvh', 'a2c', 0.36);
    const hLaWall: number[] = [];
    const hLaCav: number[] = [];
    for (let i = 0; i < hfpef.u8.length; i++) {
      if (hfpef.frame.structure[i] === Structure.LaWall) hLaWall.push(hfpef.u8[i]!);
      if (hfpef.frame.structure[i] === Structure.LaCavity) hLaCav.push(hfpef.u8[i]!);
    }
    assert.ok(
      pct(hLaWall, 0.5) - pct(hLaCav, 0.5) >= 20,
      `HFpEF A2C ES LA wall (${pct(hLaWall, 0.5)}) should remain delineated above LA cavity (${pct(hLaCav, 0.5)})`,
    );
  });
});
