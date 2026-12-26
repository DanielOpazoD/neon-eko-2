import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  ELEV_SIDE_WEIGHT_FUND,
  ELEV_SIDE_WEIGHT_THI,
  elevSideWeight,
  HETERO_DB_LV_MYO,
  HETERO_DB_MYO,
  LA_DIFFUSE_RMS,
  MYO_CVIB_DB,
} from './acoustic/acoustics';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type Scene } from './types';

function renderHighView(
  caseId: string,
  viewId: Parameters<typeof getViewTarget>[0],
  phase: number,
  overrides: Partial<typeof DEFAULT_ACQUISITION> = {},
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const bm = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
    1,
  );
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, ...overrides };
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
  return { frame, u8, spec, acq };
}

function stats(vals: number[]) {
  const n = vals.length;
  assert.ok(n > 0, 'expected non-empty sample set');
  const sorted = [...vals].sort((a, b) => a - b);
  const mean = vals.reduce((a, b) => a + b, 0) / n;
  const variance = vals.reduce((a, v) => a + (v - mean) * (v - mean), 0) / n;
  return {
    n,
    mean,
    std: Math.sqrt(variance),
    p50: sorted[Math.floor(0.5 * (n - 1))]!,
    p90: sorted[Math.floor(0.9 * (n - 1))]!,
  };
}

describe('R46 · GPU/CAMUS-calibrated B-mode physics & 3D COLE THI elevation parity', () => {
  it('exports calibrated acoustic/console constants and mirrors LA_DIFFUSE_RMS + ventricular-only CVIB in GLSL', () => {
    assert.equal(TISSUE_PROPS[Tissue.Myocardium]!.reflect, 0.21);
    assert.equal(TISSUE_PROPS[Tissue.Myocardium]!.attenuation, 0.9);
    assert.equal(HETERO_DB_MYO, 6);
    assert.equal(HETERO_DB_LV_MYO, 8.4);
    assert.equal(LA_DIFFUSE_RMS, 1.6);
    assert.equal(ELEV_SIDE_WEIGHT_FUND, 0.25);
    assert.equal(ELEV_SIDE_WEIGHT_THI, 0.15);
    assert.equal(elevSideWeight(1), 0.15);
    assert.equal(elevSideWeight(0), 0.25);
    assert.equal(MYO_CVIB_DB, 2.4);
    assert.equal(DEFAULT_ACQUISITION.sri, 0.25);
    assert.equal(DEFAULT_ACQUISITION.gainDb, -3);

    // GLSL constant export & shader parity checks (central, side elevation, and Pass B)
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.LA_DIFFUSE_RMS, LA_DIFFUSE_RMS);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.HETERO_DB_MYO, HETERO_DB_MYO);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.HETERO_DB_LV_MYO, HETERO_DB_LV_MYO);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ELEV_SIDE_WEIGHT_THI, ELEV_SIDE_WEIGHT_THI);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_CVIB_DB, MYO_CVIB_DB);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(src, /if \(inHeart && tissue == T_MYO && \(structure == S_RA_WALL \|\| structure == S_LA_WALL \|\| structure == S_IAS\)\)/);
      assert.match(src, /sigma \*= atrialDiffuseGain\(isLaaWall \? S_LAA : structure, incidence\);/);
    }
    assert.match(GLSL_PASS_B_MAIN, /if\s*\(stId\s*!=\s*S_LA_WALL\s*&&\s*stId\s*!=\s*S_RA_WALL\s*&&\s*stId\s*!=\s*S_IAS\s*&&\s*stId\s*!=\s*S_PVEIN\)/);
  });

  it('excludes atrial walls from ventricular systolic CVIB while preserving LV myocardial CVIB', () => {
    // Hold heart geometry fixed and vary only `state.contraction` (0 -> 1) to isolate pure CVIB:
    // atrial walls (LaWall/RaWall/IAS) must have 0 dB ventricular systolic CVIB while LV myocardium drops ~MYO_CVIB_DB.
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const basePose = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    // The reservoir, septal bow and RV thickness also read state.contraction.
    // Sample the actual ED anatomy in both arms to isolate ventricular CVIB.
    const testHeartClassifier: Scene['testHeartClassifier'] = (x, y, z, sample) =>
      classifyHeart(heart, basePose, x, y, z, sample);
    const bm = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('a4c')!, heart, thorax)),
      1,
    );
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'low');
    const renderer = new ProceduralSliceRenderer();

    const renderAtContraction = (contraction: number) => {
      const frame = allocPolarFrame(spec);
      const hp = { ...basePose, state: { ...basePose.state, contraction } };
      renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq), testHeartClassifier }, bm, spec, 0.0, frame);
      return frame;
    };
    const f0 = renderAtContraction(0.0);
    const f1 = renderAtContraction(1.0);
    assert.deepEqual(f0.structure, f1.structure);
    assert.deepEqual(f0.transmission, f1.transmission);

    const meanAmp = (frame: ReturnType<typeof allocPolarFrame>, pred: (st: number) => boolean) => {
      const vals: number[] = [];
      for (let i = 0; i < frame.amplitude.length; i++) {
        if (!pred(frame.structure[i]!)) continue;
        const tr = frame.transmission[i]!;
        if (tr < 0.01) continue;
        vals.push(frame.amplitude[i]! / tr);
      }
      return stats(vals).mean;
    };

    const laDropDb = 20 * Math.log10(
      meanAmp(f0, (st) => st === Structure.LaWall) / meanAmp(f1, (st) => st === Structure.LaWall),
    );
    const iasDropDb = 20 * Math.log10(
      meanAmp(f0, (st) => st === Structure.InteratrialSeptum) /
        meanAmp(f1, (st) => st === Structure.InteratrialSeptum),
    );
    assert.ok(Math.abs(laDropDb) < 0.35, `LaWall must be excluded from ventricular CVIB (got ${laDropDb.toFixed(3)} dB)`);
    assert.ok(Math.abs(iasDropDb) < 0.5, `InteratrialSeptum must be excluded from ventricular CVIB (got ${iasDropDb.toFixed(3)} dB)`);

    const lvDropDb = 20 * Math.log10(
      meanAmp(f0, (st) => st >= Structure.LvWallSeptal && st <= Structure.LvApex) /
        meanAmp(f1, (st) => st >= Structure.LvWallSeptal && st <= Structure.LvApex),
    );
    assert.ok(
      lvDropDb > 1.5 && lvDropDb <= MYO_CVIB_DB + 0.1,
      `Ventricular LV myocardium must retain physiologic CVIB drop ~${MYO_CVIB_DB} dB (got ${lvDropDb.toFixed(2)} dB)`,
    );
  });

  it('recovers grazing A2C ES left atrial wall visibility and enriches myocardial speckle variance without brightening cavities', () => {
    const a2cEs = renderHighView('normal-excellent-window', 'a2c', 0.36);
    const a4cEd = renderHighView('normal-excellent-window', 'a4c', 0.0);

    // 1) A2C ES inferior/left LA wall (lines < mid) stays visibly above dark blood pool
    const midLine = a2cEs.spec.lines >> 1;
    const S = a2cEs.spec.samples;
    const laWallLeft: number[] = [];
    const laCav: number[] = [];
    for (let li = 0; li < a2cEs.spec.lines; li++) {
      for (let si = 0; si < S; si++) {
        const i = li * S + si;
        const st = a2cEs.frame.structure[i]!;
        if (st === Structure.LaWall && li < midLine) laWallLeft.push(a2cEs.u8[i]!);
        else if (st === Structure.LaCavity) laCav.push(a2cEs.u8[i]!);
      }
    }
    const wallS = stats(laWallLeft);
    const cavS = stats(laCav);
    assert.ok(
      wallS.p50 >= cavS.p50 + 18,
      `A2C ES inferior LA wall p50=${wallS.p50} must clearly stand above LA cavity p50=${cavS.p50}`,
    );

    // 2) A4C ED myocardial granularity (std) is authentically textured while cavities remain crisp & dark
    const myoGrey: number[] = [];
    const lvGrey: number[] = [];
    for (let i = 0; i < a4cEd.u8.length; i++) {
      const st = a4cEd.frame.structure[i]!;
      if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) myoGrey.push(a4cEd.u8[i]!);
      else if (st === Structure.LvCavity) lvGrey.push(a4cEd.u8[i]!);
    }
    const myoS = stats(myoGrey);
    const lvS = stats(lvGrey);
    assert.ok(myoS.std >= 24, `A4C ED myocardial speckle std=${myoS.std.toFixed(1)} must exceed 24 grey`);
    assert.ok(myoS.mean >= 85 && myoS.mean <= 130, `A4C ED myo mean=${myoS.mean.toFixed(1)} outside [85, 130]`);
    assert.ok(lvS.p50 <= 56, `A4C ED LV cavity p50=${lvS.p50} must stay crisp and dark (<= 56)`);
  });
});
