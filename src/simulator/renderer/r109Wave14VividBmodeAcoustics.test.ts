import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { createUiSlice } from '@/app/store/uiSlice';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CALCIUM_ATTEN_THRESHOLD,
  CLUTTER_HAZE_THI_LOSS,
  DIAPHRAGM_DIFFUSE_SCALE,
  DIAPHRAGM_SPECULAR,
  IAS_RMS_CM,
  IAS_DIFFUSE_FLOOR,
  MITRAL_SOFT_ANNULUS_CALC_THRESHOLD,
  ATRIAL_DIFFUSE_FLOOR,
  softMitralAnnulusShare,
} from './acoustic/acoustics';
import { calcificShadowControl, median } from './calcificShadowControl.testSupport';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function percentile(vals: number[], q: number): number {
  if (!vals.length) return 0;
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))]!;
}

function renderHigh(caseId: string, viewId: string, phase: number) {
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
    0,
    frame,
  );
  const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, acq, createConsoleState(c.seed), u8);
  return { frame, u8, spec };
}

describe('R109 Wave 14 · Vivid E95 THI B-Mode Acoustic Physics & Specular Realism', () => {
  it('14A: locks Vivid THI acoustic constants, decoupled mitral annulus calcification, pure physical default, and CPU↔GLSL parity', () => {
    // Deep anechoic blood, lower calcific shadow onset decoupled from soft-annulus blend, and specular hierarchy
    assert.equal(TISSUE_PROPS[Tissue.Blood]!.reflect, 0.0086);
    assert.equal(TISSUE_PROPS[Tissue.Pericardium]!.specular, 0.26);
    assert.equal(TISSUE_PROPS[Tissue.Fibrous]!.specular, 0.62);
    assert.equal(CALCIUM_ATTEN_THRESHOLD, 0.28);
    assert.equal(MITRAL_SOFT_ANNULUS_CALC_THRESHOLD, 0.4);
    assert.equal(CLUTTER_HAZE_THI_LOSS, 0.72);
    assert.equal(DIAPHRAGM_DIFFUSE_SCALE, 0.62);
    assert.equal(DIAPHRAGM_SPECULAR, 0.38);
    assert.equal(IAS_DIFFUSE_FLOOR, 0.44);
    assert.equal(IAS_RMS_CM, 0.0008);
    assert.equal(ATRIAL_DIFFUSE_FLOOR, 0.92);

    // Decoupled softMitralAnnulusShare keeps mild AS basal calcification (0.30) smoothly blended
    assert.ok(softMitralAnnulusShare(0.3) > 0.2 && softMitralAnnulusShare(0.3) < 0.3);
    assert.equal(softMitralAnnulusShare(0.4), 0);

    // Pure physical B-mode by default (disables CAMUS-foggy EchoRealNet-GL startup overlay while preserving toggle)
    const slice = createUiSlice(
      (() => {}) as never,
      (() => ({}) as never) as never,
      {} as never,
    );
    assert.equal(slice.ui.neuralRealism, false);

    // Exact GLSL constant & formula parity
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.IAS_RMS_CM, IAS_RMS_CM);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CALCIUM_ATTEN_THRESHOLD, CALCIUM_ATTEN_THRESHOLD);
    assert.equal(
      ACOUSTIC_GLSL_CONSTANTS.MITRAL_SOFT_ANNULUS_CALC_THRESHOLD,
      MITRAL_SOFT_ANNULUS_CALC_THRESHOLD,
    );
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_HAZE_THI_LOSS, CLUTTER_HAZE_THI_LOSS);
    assert.match(GLSL_GENERATED, /MITRAL_SOFT_ANNULUS_CALC_THRESHOLD/);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(src, /sigma \*= atrialDiffuseGain\(isLaaWall \? S_LAA : structure, incidence\);/);
      assert.match(src, /RX_K_CM \* wallRoughnessCm\(tissue, structure\)/);
      assert.doesNotMatch(src, /(?:IAS|LA|RA)_WALL_OBLIQUE/);
    }
  });

  it('14B: improves blood-myocardium contrast, PLAX pericardial specular prominence, and apical vs subcostal IAS anisotropy', () => {
    const plax = renderHigh('normal-excellent-window', 'plax', 0.0);
    const plaxLvCav: number[] = [];
    const plaxMyo: number[] = [];
    const plaxInf: number[] = [];
    const plaxPeri: number[] = [];
    for (let i = 0; i < plax.u8.length; i++) {
      const st = plax.frame.structure[i]!;
      const t = plax.frame.tissue[i]!;
      const r = ((i % plax.spec.samples) + 0.5) * (plax.spec.depthCm / plax.spec.samples);
      if (st === Structure.LvCavity) plaxLvCav.push(plax.u8[i]!);
      if (st >= Structure.LvWallSeptal && st <= Structure.LvWallInferior) plaxMyo.push(plax.u8[i]!);
      if (st === Structure.LvWallInferior) plaxInf.push(plax.u8[i]!);
      if (t === Tissue.Pericardium && r > 7.5) plaxPeri.push(plax.u8[i]!);
    }
    const lvCavP50 = percentile(plaxLvCav, 0.5);
    const myoP50 = percentile(plaxMyo, 0.5);
    const infP50 = percentile(plaxInf, 0.5);
    const periP50 = percentile(plaxPeri, 0.5);
    assert.ok(lvCavP50 <= 42, `PLAX LV cavity should stay clean and dark (p50=${lvCavP50})`);
    assert.ok(myoP50 - lvCavP50 >= 65, `PLAX myo-blood contrast too low: myo=${myoP50}, blood=${lvCavP50}`);
    assert.ok(periP50 >= infP50 + 15, `PLAX posterior pericardium (${periP50}) must shine above PW (${infP50})`);

    // A4C: clean LV/LA cavities and gentler parallel-beam IAS compared to crisp perpendicular Subcostal 4C IAS
    const a4c = renderHigh('normal-excellent-window', 'a4c', 0.0);
    const sub4c = renderHigh('normal-excellent-window', 'subcostal-4c', 0.0);
    const a4cLv: number[] = [];
    const a4cLa: number[] = [];
    const a4cIas: number[] = [];
    const subIas: number[] = [];
    for (let i = 0; i < a4c.u8.length; i++) {
      const st = a4c.frame.structure[i]!;
      if (st === Structure.LvCavity) a4cLv.push(a4c.u8[i]!);
      else if (st === Structure.LaCavity) a4cLa.push(a4c.u8[i]!);
      else if (st === Structure.InteratrialSeptum) a4cIas.push(a4c.u8[i]!);
    }
    for (let i = 0; i < sub4c.u8.length; i++) {
      if (sub4c.frame.structure[i] === Structure.InteratrialSeptum) subIas.push(sub4c.u8[i]!);
    }
    assert.ok(percentile(a4cLv, 0.5) <= 44, `A4C LV cavity p50=${percentile(a4cLv, 0.5)}`);
    assert.ok(percentile(a4cLa, 0.5) <= 60, `A4C LA cavity p50=${percentile(a4cLa, 0.5)}`);
    assert.ok(
      percentile(a4cIas, 0.5) >= 95 && percentile(a4cIas, 0.5) <= 136 && percentile(subIas, 0.5) >= 95,
      `A4C IAS (${percentile(a4cIas, 0.5)}) should stay balanced (no grazing pillar glare) while Subcostal IAS (${percentile(subIas, 0.5)}) stays crisp`,
    );
  });

  it('14C: casts true dark distal acoustic shadows in calcific AS and anechoic effusion in tamponade', () => {
    const tamp = renderHigh('pericardial-effusion-tamponade', 'subcostal-4c', 0.62);
    const eff: number[] = [];
    const tampMyo: number[] = [];
    for (let i = 0; i < tamp.u8.length; i++) {
      if (tamp.frame.tissue[i] === Tissue.Fluid) eff.push(tamp.u8[i]!);
      if (tamp.frame.tissue[i] === Tissue.Myocardium) tampMyo.push(tamp.u8[i]!);
    }
    assert.ok(eff.length > 500, 'expected substantial tamponade effusion ROI');
    const effP50 = percentile(eff, 0.5);
    const tampMyoP50 = percentile(tampMyo, 0.5);
    assert.ok(
      effP50 <= 46 && tampMyoP50 - effP50 >= 40,
      `Tamponade effusion must stay cleanly anechoic below myocardium (eff=${effP50}, myo=${tampMyoP50})`,
    );

    const { on, off, spec, cells, targetGray: avEcho, medianDb } =
      calcificShadowControl('aortic-stenosis-severe', 'psax-av', 0.22);
    assert.ok(medianDb >= 6, `median loss behind the AV was ${medianDb} dB`);
    const shadowed: number[] = [];
    const wallDrop: number[] = [];
    // The matched mask stops at the first obstacle. Black blood alone cannot prove extinction.
    for (const { i, deltaDb } of cells) {
      const r = ((i % spec.samples) + 0.5) * spec.depthCm / spec.samples;
      if (r <= 9.5 || r >= 14.5 || deltaDb < 6) continue;
      const tissue = on.frame.tissue[i]!;
      assert.ok(tissue !== Tissue.Lung && tissue !== Tissue.Bone && tissue !== Tissue.None);
      shadowed.push(on.u8[i]!);
      if ([Tissue.Myocardium, Tissue.Fibrous, Tissue.Pericardium, Tissue.VesselWall].includes(tissue)) {
        wallDrop.push(off.u8[i]! - on.u8[i]!);
      }
    }
    assert.ok(wallDrop.length >= 15 && median(wallDrop) >= 25, 'the same distal walls must darken with mineral');
    assert.ok(shadowed.length > 50, `expected deep calcific shadow zone behind AS AV (n=${shadowed.length})`);
    const shadowP50 = percentile(shadowed, 0.5);
    const avP90 = percentile(avEcho, 0.9);
    assert.ok(
      shadowP50 <= 56 && avP90 - shadowP50 >= 120,
      `Deep calcific acoustic shadow must drop strongly below calcified AV (shadow=${shadowP50}, avP90=${avP90})`,
    );
  });
});
