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
  CLUTTER_WIN_DEPTH,
  lvApicalSheetGain,
  MYO_CVIB_APICAL_RETAIN,
  MYO_CVIB_DB,
  MYO_LONG_SHEET_DB,
  myoCvibAniso,
  myoCvibGain,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_LOG_FRAG } from './gpu/glslImage';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import {
  applyConsole,
  CLINICAL_GREY_CURVE,
  createConsoleState,
  LOG_KNEE_SPAN,
  LOG_KNEE_START,
  REJECT_FLOOR,
  softKneeCompress,
} from './postprocess/consolePipeline';
import { SRI_SHARP_GAIN } from './postprocess/sriFilter';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type Scene } from './types';

function statsOf(vals: number[], label = 'values') {
  assert.ok(vals.length > 0, `${label}: expected non-empty sample set`);
  const s = [...vals].sort((a, b) => a - b);
  const mean = s.reduce((a, b) => a + b, 0) / s.length;
  const std = Math.sqrt(s.reduce((a, v) => a + (v - mean) ** 2, 0) / s.length);
  return {
    mean,
    std,
    p50: s[Math.floor(0.5 * (s.length - 1))]!,
    p95: s[Math.floor(0.95 * (s.length - 1))]!,
    p99: s[Math.floor(0.99 * (s.length - 1))]!,
  };
}

describe('R56 · GPU-Calibrated Multi-View Radiometry (Mottley-Miller Anisotropic LV CVIB, Cross-Sheetlet Backscatter, Specular Soft-Knee & Epicardial-Safe Fascia)', () => {
  it('exports Mottley-Miller anisotropic CVIB, cross-sheetlet dispersion, and specular knee mirrored 1:1 in GLSL with NaN safety', () => {
    // Preserves transmission backbone (attenuation = 0.90), SRI golden baseline, & console reject/DR/grey-curve anchors
    assert.equal(TISSUE_PROPS[Tissue.Myocardium]!.attenuation, 0.9);
    assert.equal(DEFAULT_ACQUISITION.dynamicRangeDb, 70);
    assert.equal(CLINICAL_GREY_CURVE, 3.5);
    assert.equal(REJECT_FLOOR, 0.62);
    assert.equal(SRI_SHARP_GAIN, 0.26);
    assert.equal(MYO_CVIB_DB, 2.4);
    assert.equal(MYO_CVIB_APICAL_RETAIN, 0.78);
    assert.equal(MYO_LONG_SHEET_DB, 0.65);
    assert.equal(CLUTTER_WIN_DEPTH, 0.08);
    assert.equal(LOG_KNEE_START, 0.81);
    assert.equal(LOG_KNEE_SPAN, 0.41);

    // myoCvibAniso: unit perpendicular, MYO_CVIB_APICAL_RETAIN parallel, symmetric, monotone, clamped, NaN-safe
    assert.equal(myoCvibAniso(0), 1);
    assert.ok(Math.abs(myoCvibAniso(1) - MYO_CVIB_APICAL_RETAIN) < 1e-12);
    assert.ok(Math.abs(myoCvibAniso(-1) - MYO_CVIB_APICAL_RETAIN) < 1e-12);
    assert.ok(Math.abs(myoCvibAniso(1.5) - MYO_CVIB_APICAL_RETAIN) < 1e-12);
    assert.ok(Math.abs(myoCvibAniso(Infinity) - MYO_CVIB_APICAL_RETAIN) < 1e-12);
    assert.equal(myoCvibAniso(Number.NaN), 1);
    assert.equal(myoCvibAniso(-0.6), myoCvibAniso(0.6));
    assert.ok(myoCvibAniso(0.4) > myoCvibAniso(0.8));

    // lvApicalSheetGain: exact unity perpendicular (PLAX/PSAX bit-identical), smooth positive dispersion, NaN-safe
    assert.equal(lvApicalSheetGain(0), 1);
    assert.ok(Math.abs(20 * Math.log10(lvApicalSheetGain(1)) - MYO_LONG_SHEET_DB) < 1e-9);
    assert.equal(lvApicalSheetGain(-0.8), lvApicalSheetGain(0.8));
    assert.equal(lvApicalSheetGain(2.0), lvApicalSheetGain(1.0));
    assert.equal(lvApicalSheetGain(-Infinity), lvApicalSheetGain(1.0));
    assert.equal(lvApicalSheetGain(Number.NaN), 1);

    // Composed with myoCvibGain keeps full MYO_CVIB_DB at dz=0 and retains MYO_CVIB_APICAL_RETAIN*MYO_CVIB_DB at |dz|=1
    const perpSpan = 20 * Math.log10(myoCvibGain(0, myoCvibAniso(0)) / myoCvibGain(1, myoCvibAniso(0)));
    const paraSpan = 20 * Math.log10(myoCvibGain(0, myoCvibAniso(1)) / myoCvibGain(1, myoCvibAniso(1)));
    assert.ok(Math.abs(perpSpan - MYO_CVIB_DB) < 1e-9);
    assert.ok(Math.abs(paraSpan - MYO_CVIB_DB * MYO_CVIB_APICAL_RETAIN) < 1e-9);

    // Soft knee stays strictly monotonic and C1-continuous (right slope = 1) over [0.81, 1.22]
    assert.equal(softKneeCompress(LOG_KNEE_START), LOG_KNEE_START);
    assert.equal(softKneeCompress(LOG_KNEE_START + LOG_KNEE_SPAN), 1);
    const eps = 1e-5;
    const slopeAtKnee = (softKneeCompress(LOG_KNEE_START + eps) - LOG_KNEE_START) / eps;
    assert.ok(Math.abs(slopeAtKnee - 1) < 1e-3, `Expected C1 unit slope at knee start, got ${slopeAtKnee}`);
    let prev = LOG_KNEE_START;
    for (let k = 1; k <= 32; k++) {
      const out = softKneeCompress(LOG_KNEE_START + (LOG_KNEE_SPAN * k) / 32);
      assert.ok(out > prev, `softKneeCompress must be strictly increasing at step ${k}: ${out} <= ${prev}`);
      prev = out;
    }

    // GLSL constant export & Pass A / Pass B / Log-pass call-site mirrors
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_CVIB_APICAL_RETAIN, MYO_CVIB_APICAL_RETAIN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_LONG_SHEET_DB, MYO_LONG_SHEET_DB);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_WIN_DEPTH, CLUTTER_WIN_DEPTH);
    assert.match(GLSL_GENERATED, /float\s+myoCvibAniso\s*\(/);
    assert.match(GLSL_GENERATED, /float\s+lvApicalSheetGain\s*\(/);
    assert.match(GLSL_PASS_B_MAIN, /bool\s+isLvWall\s*=\s*stId\s*>=\s*S_LV_SEPT\s*&&\s*stId\s*<=\s*S_LV_APEX;/);
    assert.match(GLSL_PASS_B_MAIN, /float\s+dhzC\s*=\s*dot\(dirTC,\s*vec3\(HF_EZX,\s*HF_EZY,\s*HF_EZZ\)\);/);
    assert.match(
      GLSL_PASS_B_MAIN,
      /myoCvibGain\(CONTRACTION,\s*segMotion\s*\*\s*myoCvibAniso\(dhzC\)\)\s*\*\s*lvApicalSheetGain\(dhzC\)/,
    );
    for (const passA of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(passA, /!inHeart\s*&&\s*\(tissue\s*==\s*T_FAT\s*\|\|\s*tissue\s*==\s*T_MUSCLE\)/);
    }
    assert.match(GLSL_LOG_FRAG, /#define\s+LOG_KNEE_START\s+0\.81\b/);
    assert.match(GLSL_LOG_FRAG, /#define\s+LOG_KNEE_SPAN\s+0\.41\b/);
  });

  it('exhibits Mottley-Miller parasternal vs apical LV CVIB anisotropy across 2D, M-mode, and AMM while excluding atrial walls', () => {
    const renderer = new ProceduralSliceRenderer();
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const basePose = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    // The reservoir, septal bow and RV thickness also read state.contraction.
    // Sample the actual ED anatomy in both arms to isolate ventricular CVIB.
    const testHeartClassifier: Scene['testHeartClassifier'] = (x, y, z, sample) =>
      classifyHeart(heart, basePose, x, y, z, sample);
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'low');

    const measureCvibDropDb = (viewId: 'plax' | 'a4c') => {
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
        1,
      );
      const renderC = (contraction: number) => {
        const frame = allocPolarFrame(spec);
        const hp = { ...basePose, state: { ...basePose.state, contraction } };
        renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq), testHeartClassifier }, bm, spec, 0.0, frame);
        return frame;
      };
      const f0 = renderC(0.0);
      const f1 = renderC(1.0);
      assert.deepEqual(f0.structure, f1.structure);
      assert.deepEqual(f0.transmission, f1.transmission);
      const meanRefl = (f: typeof f0, pred: (st: number) => boolean, label: string) => {
        const vals: number[] = [];
        for (let i = 0; i < f.amplitude.length; i++) {
          if (pred(f.structure[i]!) && f.transmission[i]! >= 0.01) {
            vals.push(f.amplitude[i]! / f.transmission[i]!);
          }
        }
        assert.ok(vals.length > 0, `${viewId}/${label}: expected non-empty myocardium samples`);
        return vals.reduce((a, b) => a + b, 0) / vals.length;
      };
      const lvDrop = 20 * Math.log10(
        meanRefl(f0, (st) => st >= Structure.LvWallSeptal && st <= Structure.LvApex, 'LV-ED') /
          meanRefl(f1, (st) => st >= Structure.LvWallSeptal && st <= Structure.LvApex, 'LV-ES'),
      );
      const laDrop = 20 * Math.log10(
        meanRefl(f0, (st) => st === Structure.LaWall, 'LA-ED') / meanRefl(f1, (st) => st === Structure.LaWall, 'LA-ES'),
      );
      return { lvDrop, laDrop, bm, f0 };
    };

    const plax = measureCvibDropDb('plax');
    const a4c = measureCvibDropDb('a4c');
    assert.ok(plax.lvDrop >= 1.8 && plax.lvDrop <= MYO_CVIB_DB + 0.15, `PLAX CVIB=${plax.lvDrop.toFixed(2)} dB`);
    assert.ok(a4c.lvDrop >= 1.65 && a4c.lvDrop <= 2.15, `A4C anisotropic CVIB=${a4c.lvDrop.toFixed(2)} dB`);
    assert.ok(plax.lvDrop > a4c.lvDrop + 0.25, `PLAX (${plax.lvDrop.toFixed(2)}) must exceed A4C (${a4c.lvDrop.toFixed(2)})`);
    assert.ok(Math.abs(a4c.laDrop) < 0.35, `LaWall must stay excluded from ventricular CVIB (${a4c.laDrop.toFixed(3)} dB)`);

    // M-mode & AMM paths: verify LV CVIB modulation + finite output across ED vs ES on BOTH independent loops
    const S = 256;
    const mmEd = new Float32Array(S);
    const mmEs = new Float32Array(S);
    const stEd = new Uint8Array(S);
    const trEd = new Float32Array(S);
    const tiEd = new Uint8Array(S);
    const stEs = new Uint8Array(S);
    const trEs = new Float32Array(S);
    const tiEs = new Uint8Array(S);
    const sceneEd = { heart, testHeartClassifier, heartPose: { ...basePose, state: { ...basePose.state, contraction: 0 } }, thorax, physics: scenePhysicsFor(c, acq) };
    const sceneEs = { heart, testHeartClassifier, heartPose: { ...basePose, state: { ...basePose.state, contraction: 1 } }, thorax, physics: scenePhysicsFor(c, acq) };
    renderer.renderMmodeLine(sceneEd, plax.bm, spec, S, 0.0, 0, mmEd, stEd, trEd, tiEd);
    renderer.renderMmodeLine(sceneEs, plax.bm, spec, S, 0.0, 0, mmEs, stEs, trEs, tiEs);
    let mmEdSum = 0;
    let mmEsSum = 0;
    let mmN = 0;
    for (let i = 0; i < S; i++) {
      assert.ok(Number.isFinite(mmEd[i]!) && mmEd[i]! >= 0);
      assert.ok(Number.isFinite(mmEs[i]!) && mmEs[i]! >= 0);
      if (stEd[i]! >= Structure.LvWallSeptal && stEd[i]! <= Structure.LvApex && trEd[i]! >= 0.01) {
        mmEdSum += mmEd[i]! / trEd[i]!;
        mmEsSum += mmEs[i]! / trEs[i]!;
        mmN++;
      }
    }
    assert.ok(mmN > 8, `Expected LV samples on PLAX M-mode ray, got ${mmN}`);
    const mmDropDb = 20 * Math.log10(mmEdSum / mmEsSum);
    assert.ok(mmDropDb >= 1.5 && mmDropDb <= MYO_CVIB_DB + 0.35, `PLAX M-mode LV CVIB drop=${mmDropDb.toFixed(2)} dB`);

    const ammEd = new Float32Array(S);
    const ammEs = new Float32Array(S);
    renderer.renderAnatomicalMmodeLine(
      sceneEd, plax.bm, spec, S, { xCm: -1.5, yCm: 2.0 }, { xCm: 1.5, yCm: 13.0 }, 0, plax.f0, ammEd, stEd, trEd, tiEd,
    );
    renderer.renderAnatomicalMmodeLine(
      sceneEs, plax.bm, spec, S, { xCm: -1.5, yCm: 2.0 }, { xCm: 1.5, yCm: 13.0 }, 0, plax.f0, ammEs, stEs, trEs, tiEs,
    );
    let ammEdSum = 0;
    let ammEsSum = 0;
    let ammN = 0;
    for (let i = 0; i < S; i++) {
      assert.ok(Number.isFinite(ammEd[i]!) && ammEd[i]! >= 0);
      assert.ok(Number.isFinite(ammEs[i]!) && ammEs[i]! >= 0);
      if (stEd[i]! >= Structure.LvWallSeptal && stEd[i]! <= Structure.LvApex && trEd[i]! >= 0.01) {
        ammEdSum += ammEd[i]! / trEd[i]!;
        ammEsSum += ammEs[i]! / trEs[i]!;
        ammN++;
      }
    }
    assert.ok(ammN > 8, `Expected LV samples on PLAX AMM chord, got ${ammN}`);
    const ammDropDb = 20 * Math.log10(ammEdSum / ammEsSum);
    assert.ok(ammDropDb >= 1.5 && ammDropDb <= MYO_CVIB_DB + 0.35, `PLAX AMM LV CVIB drop=${ammDropDb.toFixed(2)} dB`);
  });

  it('reduces apical systolic dimming and boosts specular headroom in HIGH tier while guarding PLAX, PSAX-PM, HOCM, and dark cavities', () => {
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
      renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) }, bm, spec, phase, frame);
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);
      const myo: number[] = [];
      const lv: number[] = [];
      const sec: number[] = [];
      for (let i = 0; i < u8.length; i++) {
        const v = u8[i]!;
        if (v > 6) sec.push(v);
        const st = frame.structure[i]!;
        if (st === Structure.LvCavity) lv.push(v);
        else if (frame.tissue[i] === Tissue.Myocardium && st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
          myo.push(v);
        }
      }
      return {
        myo: statsOf(myo, `${caseId}/${viewId}/myo`),
        lv: statsOf(lv, `${caseId}/${viewId}/lv`),
        sec: statsOf(sec, `${caseId}/${viewId}/sec`),
      };
    };

    const a4cEd = render('normal-excellent-window', 'a4c', 0.0);
    const a4cEs = render('normal-excellent-window', 'a4c', 0.36);
    const a2cEs = render('normal-excellent-window', 'a2c', 0.36);
    const plaxEd = render('normal-excellent-window', 'plax', 0.0);
    const psaxPm = render('normal-excellent-window', 'psax-pm', 0.0);
    const hocmEd = render('hocm-sam', 'a4c', 0.0);
    const hfpefEs = render('hfpef-concentric-lvh', 'a4c', 0.36);

    assert.ok(a4cEd.myo.p50 >= 88 && a4cEd.myo.p50 <= 112, `A4C ED myo p50=${a4cEd.myo.p50}`);
    assert.ok(a4cEs.myo.p50 >= 81 && a4cEs.myo.p50 <= 110, `A4C ES myo p50=${a4cEs.myo.p50}`);
    // Grazing pericardial anisotropy (PR #102 PERI_DIFFUSE_FLOOR=0.30) removes ~32 grey of artificial epicardial wireframe glare,
    // trimming 2 grey of PSF bleed from outer A2C ES myocardium (81 -> 79) while keeping mid-wall myocardium intact.
    assert.ok(a2cEs.myo.p50 >= 78, `A2C ES myo p50=${a2cEs.myo.p50}`);
    assert.ok(a4cEd.lv.p50 <= 48 && a4cEs.lv.p50 <= 50 && a2cEs.lv.p50 <= 50, 'Apical LV cavities must stay dark charcoal');
    assert.ok(a4cEd.sec.p99 >= 198 && a4cEd.sec.p99 <= 230, `A4C ED p99=${a4cEd.sec.p99}`);
    assert.ok(hfpefEs.myo.p50 >= 73, `HFpEF A4C ES myo p50=${hfpefEs.myo.p50}`);
    assert.ok(plaxEd.myo.p50 >= 120 && plaxEd.myo.p50 <= 145 && plaxEd.sec.p99 <= 228, `PLAX ED p50=${plaxEd.myo.p50} p99=${plaxEd.sec.p99}`);
    assert.ok(psaxPm.myo.p50 >= 98 && psaxPm.myo.p50 <= 125, `PSAX-PM p50=${psaxPm.myo.p50}`);
    assert.ok(hocmEd.myo.p50 >= 90 && hocmEd.myo.p50 <= 132 && hocmEd.sec.p99 <= 228, `HOCM p50=${hocmEd.myo.p50} p99=${hocmEd.sec.p99}`);
  });
});
