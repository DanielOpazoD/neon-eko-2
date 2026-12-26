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
  ATRIAL_SHADOW_EXP,
  ATRIAL_SHADOW_LUNG_MAX,
  ATRIAL_SHADOW_MAX_GAIN,
  ATRIAL_SHADOW_TR_MIN,
  ATRIAL_SHADOW_TR_SPAN,
  atrialMyoShadowGain,
  AV_CLOSED_GRAZING_FLOOR,
  LA_DIFFUSE_RMS,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function renderHighDisplay(caseId: string, viewId: string, phase: number) {
  const renderer = new ProceduralSliceRenderer();
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const state = cycleStateAt(tables, phase);
  const heartPose = computeHeartPose(heart, state);
  const target = getViewTarget(viewId)!;
  const ctrl = canonicalControl(target, heart, thorax);
  const pose = poseFromControl(thorax, ctrl);
  const beam = beamFrameFromPose(pose, 1);
  const settings = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  renderer.render(
    { heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) },
    beam,
    spec,
    phase * (60 / c.rhythm.heartRateBpm),
    frame,
  );
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, createConsoleState(c.seed), display);
  return { spec, frame, display };
}

function meanOf(vals: number[], label: string): number {
  assert.ok(vals.length > 0, `${label}: expected non-empty samples`);
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function quantileOf(vals: number[], q: number, label: string): number {
  assert.ok(vals.length > 0, `${label}: expected non-empty samples`);
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(q * (s.length - 1))]!;
}

describe('R59 · GPU-Guided B-Mode Visual Realism (Shadowed Apical Atrial Wall Recovery & Balanced Diastolic AV Coaptation)', () => {
  it('exports atrialMyoShadowGain & AV_CLOSED_GRAZING_FLOOR mirrored 1:1 in GLSL while preserving pinned anchors', () => {
    assert.equal(TISSUE_PROPS[Tissue.Myocardium]!.attenuation, 0.9);
    assert.equal(LA_DIFFUSE_RMS, 1.6);
    assert.equal(AV_CLOSED_GRAZING_FLOOR, 0.34);
    assert.equal(ATRIAL_SHADOW_EXP, 0.65);
    assert.equal(ATRIAL_SHADOW_MAX_GAIN, 3.8);
    assert.equal(ATRIAL_SHADOW_TR_MIN, 0.0005);
    assert.equal(ATRIAL_SHADOW_TR_SPAN, 0.0007);
    assert.equal(ATRIAL_SHADOW_LUNG_MAX, 0.25);

    assert.equal(ACOUSTIC_GLSL_CONSTANTS.AV_CLOSED_GRAZING_FLOOR, AV_CLOSED_GRAZING_FLOOR);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ATRIAL_SHADOW_EXP, ATRIAL_SHADOW_EXP);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ATRIAL_SHADOW_MAX_GAIN, ATRIAL_SHADOW_MAX_GAIN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ATRIAL_SHADOW_TR_MIN, ATRIAL_SHADOW_TR_MIN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ATRIAL_SHADOW_TR_SPAN, ATRIAL_SHADOW_TR_SPAN);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ATRIAL_SHADOW_LUNG_MAX, ATRIAL_SHADOW_LUNG_MAX);

    // Exact 1.0 guards: bone/rib floor, unshadowed wall (tr >= soft), lung shadow, parasternal perpendicular, NaN
    assert.equal(atrialMyoShadowGain(0.0001, 0.015, 0.97, 0), 1);
    assert.equal(atrialMyoShadowGain(0.0005, 0.015, 0.97, 0), 1);
    assert.equal(atrialMyoShadowGain(0.02, 0.015, 0.97, 0), 1);
    assert.equal(atrialMyoShadowGain(0.002, 0.015, 0.97, 0.25), 1);
    assert.equal(atrialMyoShadowGain(0.002, 0.015, 0.0, 0), 1);
    assert.equal(atrialMyoShadowGain(Number.NaN, 0.015, 0.97, 0), 1);
    assert.equal(atrialMyoShadowGain(0.002, 0.015, Number.NaN, 0), 1);
    assert.equal(atrialMyoShadowGain(0.002, 0.015, 0.97, Number.NaN), 1);
    // Mildly oblique PLAX (|dz| <= 0.35): c⁴ <= 0.015 keeps PLAX >96% unchanged
    assert.ok(atrialMyoShadowGain(0.002, 0.015, 0.35, 0) < 1.05);
    // Apical shadowed wall (tr=0.0018, soft=0.014, |dz|=0.97): smooth bounded boost <= ATRIAL_SHADOW_MAX_GAIN
    const gHocm = atrialMyoShadowGain(0.0018, 0.014, 0.97, 0);
    assert.ok(gHocm > 2.8 && gHocm <= ATRIAL_SHADOW_MAX_GAIN, `expected bounded apical shadow boost, got ${gHocm}`);
    assert.equal(atrialMyoShadowGain(0.0018, 0.014, -0.97, 0), gHocm);
    assert.ok(atrialMyoShadowGain(0.0018, 0.014, 0.97, 0.1) < gHocm);

    // 1:1 GLSL mirror & call-site verification
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: atrialMyoShadowGain/);
    assert.match(GLSL_GENERATED, /float\s+atrialMyoShadowGain\s*\(/);
    assert.match(GLSL_PASS_B_MAIN, /stIdG\s*==\s*S_LA_WALL\s*\|\|\s*stIdG\s*==\s*S_RA_WALL\s*\|\|\s*stIdG\s*==\s*S_IAS/);
    assert.match(GLSL_PASS_B_MAIN, /atrialMyoShadowGain\(transmission,\s*softTransmission,\s*dhzA,\s*max\(0\.0,\s*-a\.z\)\)/);
    for (const passA of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(passA, /isCoapt\s*\?\s*max\(AV_CLOSED_GRAZING_FLOOR\s*\*\s*g2,\s*avOpenRaw\s*\*\s*g2\s*\*\s*g2\)/);
    }
  });

  it('recovers shadowed inferior LA wall in A2C ES (HOCM & normal) and IAS/RA wall in PH A4C ES with strictly dark cavities & LAA', () => {
    // 1. HOCM A2C ES inferior (left-half) LA wall recovery with dark LA/LV cavities
    const hocm = renderHighDisplay('hocm-sam', 'a2c', 0.35);
    const midHocm = Math.floor(hocm.spec.lines / 2);
    const hocmLeftLa: number[] = [];
    const hocmLaCav: number[] = [];
    const hocmLvCav: number[] = [];
    for (let li = 0; li < hocm.spec.lines; li++) {
      for (let si = 0; si < hocm.spec.samples; si++) {
        const i = li * hocm.spec.samples + si;
        const st = hocm.frame.structure[i]!;
        if (st === Structure.LaWall && li < midHocm) hocmLeftLa.push(hocm.display[i]!);
        else if (st === Structure.LaCavity) hocmLaCav.push(hocm.display[i]!);
        else if (st === Structure.LvCavity) hocmLvCav.push(hocm.display[i]!);
      }
    }
    const hocmLeftMean = meanOf(hocmLeftLa, 'hocm A2C ES left LaWall');
    const hocmCavMean = meanOf(hocmLaCav, 'hocm A2C ES LaCavity');
    const hocmLvMean = meanOf(hocmLvCav, 'hocm A2C ES LvCavity');
    // Post-Wave 20 anechoic receiver lowers LA/RA blood pedestal by ~25-35 gray; enforce even stronger
    // wall-to-cavity contrast margins alongside solid non-dropout wall brightness.
    assert.ok(
      hocmLeftMean >= 72 && hocmLeftMean - hocmCavMean >= 50 && hocmCavMean <= 40 && hocmLvMean <= 35,
      `HOCM A2C ES inferior LaWall=${hocmLeftMean.toFixed(1)}, LaCav=${hocmCavMean.toFixed(1)}, LvCav=${hocmLvMean.toFixed(1)}`,
    );

    // 2. Normal A2C ES inferior LA wall recovery with strictly clean LAA p90 < 92 & dark LA cavity
    const normA2c = renderHighDisplay('normal-excellent-window', 'a2c', 0.35);
    const midNorm = Math.floor(normA2c.spec.lines / 2);
    const normLeftLa: number[] = [];
    const normLaCav: number[] = [];
    const normLaa: number[] = [];
    for (let li = 0; li < normA2c.spec.lines; li++) {
      for (let si = 0; si < normA2c.spec.samples; si++) {
        const i = li * normA2c.spec.samples + si;
        const st = normA2c.frame.structure[i]!;
        if (st === Structure.LaWall && li < midNorm) normLeftLa.push(normA2c.display[i]!);
        else if (st === Structure.LaCavity) normLaCav.push(normA2c.display[i]!);
        else if (st === Structure.LaAppendage) normLaa.push(normA2c.display[i]!);
      }
    }
    const normLeftMean = meanOf(normLeftLa, 'normal A2C ES left LaWall');
    const normCavMean = meanOf(normLaCav, 'normal A2C ES LaCavity');
    const normLaaP90 = quantileOf(normLaa, 0.9, 'normal A2C ES LAA');
    assert.ok(
      normLeftMean >= 95 && normLeftMean - normCavMean >= 70 && normCavMean <= 40 && normLaaP90 < 92,
      `Normal A2C ES inferior LaWall=${normLeftMean.toFixed(1)}, LaCav=${normCavMean.toFixed(1)}, LAA p90=${normLaaP90}`,
    );

    // 3. PH A4C ES interatrial septum behind hypertrophied IVS & continuous RA wall with dark RA cavity
    const phA4c = renderHighDisplay('pulmonary-hypertension-rv', 'a4c', 0.35);
    const iasVals: number[] = [];
    const raWallVals: number[] = [];
    const raCavVals: number[] = [];
    for (let i = 0; i < phA4c.display.length; i++) {
      const st = phA4c.frame.structure[i]!;
      if (st === Structure.InteratrialSeptum) iasVals.push(phA4c.display[i]!);
      else if (st === Structure.RaWall) raWallVals.push(phA4c.display[i]!);
      else if (st === Structure.RaCavity) raCavVals.push(phA4c.display[i]!);
    }
    const iasMean = meanOf(iasVals, 'PH A4C ES IAS');
    const raWallMean = meanOf(raWallVals, 'PH A4C ES RaWall');
    const raCavMean = meanOf(raCavVals, 'PH A4C ES RaCavity');
    assert.ok(
      iasMean >= 58 && iasMean - raCavMean >= 44 && raCavMean <= 30,
      `PH A4C ES IAS=${iasMean.toFixed(1)}, RaCav=${raCavMean.toFixed(1)}`,
    );
    assert.ok(
      raWallMean >= 92 && raWallMean - raCavMean >= 75,
      `PH A4C ES RaWall=${raWallMean.toFixed(1)}, RaCav=${raCavMean.toFixed(1)}`,
    );
  });

  it('balances oblique diastolic Y arms in normal PSAX-AV ED while keeping PLAX delicate, open systole invariant, and AS unclipped', () => {
    const psaxNorm = renderHighDisplay('normal-excellent-window', 'psax-av', 0.0);
    const avNorm: number[] = [];
    for (let i = 0; i < psaxNorm.display.length; i++) {
      if (psaxNorm.frame.structure[i] === Structure.AorticValve) avNorm.push(psaxNorm.display[i]!);
    }
    const avMean = meanOf(avNorm, 'normal PSAX-AV ED AV');
    const avP25 = quantileOf(avNorm, 0.25, 'normal PSAX-AV ED AV p25');
    const avP50 = quantileOf(avNorm, 0.5, 'normal PSAX-AV ED AV p50');
    assert.ok(
      avMean >= 91 && avMean < 98 && avP50 >= 85 && avP25 >= 65,
      `Normal PSAX-AV ED diastolic Y must stay balanced & non-sclerotic: mean=${avMean.toFixed(1)}, p25=${avP25}, p50=${avP50}`,
    );

    // Systolic open normal AV (membraneCm === 0) remains unchanged & crisp
    const psaxSys = renderHighDisplay('normal-excellent-window', 'psax-av', 0.17);
    const avSys: number[] = [];
    for (let i = 0; i < psaxSys.display.length; i++) {
      if (psaxSys.frame.structure[i] === Structure.AorticValve) avSys.push(psaxSys.display[i]!);
    }
    const avSysMean = meanOf(avSys, 'normal PSAX-AV systole AV');
    assert.ok(
      avSysMean >= 120 && avSysMean <= 135,
      `Normal PSAX-AV systole open AV must stay unchanged (120..135), got ${avSysMean.toFixed(1)}`,
    );

    // PLAX closed AV & myocardium stay completely invariant
    const plaxNorm = renderHighDisplay('normal-excellent-window', 'plax', 0.0);
    const avPlax: number[] = [];
    for (let i = 0; i < plaxNorm.display.length; i++) {
      if (plaxNorm.frame.structure[i] === Structure.AorticValve) avPlax.push(plaxNorm.display[i]!);
    }
    const avPlaxMean = meanOf(avPlax, 'normal PLAX ED AV');
    assert.ok(
      avPlaxMean >= 100 && avPlaxMean <= 115,
      `Normal PLAX ED closed AV must remain delicate (100..115 u8), got ${avPlaxMean.toFixed(1)}`,
    );

    const psaxAs = renderHighDisplay('aortic-stenosis-severe', 'psax-av', 0.0);
    const avAs: number[] = [];
    for (let i = 0; i < psaxAs.display.length; i++) {
      if (psaxAs.frame.structure[i] === Structure.AorticValve) avAs.push(psaxAs.display[i]!);
    }
    const avAsMean = meanOf(avAs, 'AS PSAX-AV ED AV');
    assert.ok(
      avAsMean > avMean + 50 && avAsMean < 210,
      `Severe calcific AS PSAX-AV ED must stay distinctly brighter than normal without clipping: as=${avAsMean.toFixed(1)}, norm=${avMean.toFixed(1)}`,
    );
  });
});
