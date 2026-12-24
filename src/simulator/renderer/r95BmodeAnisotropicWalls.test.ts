import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CHORD_DIFFUSE_FLOOR,
  DIAPHRAGM_DIFFUSE_SCALE,
  DIAPHRAGM_SPECULAR,
  lvCircumferentialDropout,
  MYO_CIRC_GRAZE_BLEND,
  MYO_CIRC_GRAZE_TARGET,
  myoHelixGain,
  PERI_DIFFUSE_FLOOR,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState, NO_ARTIFACTS } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function renderHigh(caseId: string, viewId: Parameters<typeof getViewTarget>[0], phase: number) {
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
  const scene = { heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, acq) };
  new ProceduralSliceRenderer().render(scene, bm, spec, phase, frame);
  const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, acq, createConsoleState(c.seed), u8, NO_ARTIFACTS);
  return { c, scene, bm, spec, frame, u8 };
}

describe('R95 · Anisotropic B-Mode Wall Realism, Pericardial/Diaphragmatic Balance & Chordal Moderation (PR #102)', () => {
  it('exports lvCircumferentialDropout and anisotropic constants with NaN safety and 1:1 GLSL mirrors', () => {
    assert.equal(TISSUE_PROPS[Tissue.Myocardium]!.specular, 0.05);
    assert.equal(TISSUE_PROPS[Tissue.Pericardium]!.specular, 0.15);
    assert.equal(MYO_CIRC_GRAZE_BLEND, 0.78);
    assert.equal(MYO_CIRC_GRAZE_TARGET, 0.36);
    assert.equal(PERI_DIFFUSE_FLOOR, 0.3);
    assert.equal(DIAPHRAGM_DIFFUSE_SCALE, 0.52);
    assert.equal(DIAPHRAGM_SPECULAR, 0.22);
    assert.equal(CHORD_DIFFUSE_FLOOR, 0.42);

    // Zero change when beam is radial or longitudinal (dphi = 0 -> PLAX, A4C, A2C, A3C, PSAX 12/6)
    assert.equal(lvCircumferentialDropout(0.85, 0), 0.85);
    assert.equal(lvCircumferentialDropout(0.36, 0), 0.36);
    assert.equal(lvCircumferentialDropout(0.5, Number.NaN), 0.5);
    assert.equal(lvCircumferentialDropout(Number.NaN, 0.9), 0);

    // At PSAX 3/9 o'clock (|dphi| = 1, dz = 0), collapses 5.25x U-trench (0.79/0.15) into uniform lateral dropout (< 1.5x)
    const rawEndo = myoHelixGain(1, 0, 0);
    const rawMid = myoHelixGain(1, 0, 0.5);
    assert.ok(rawEndo / rawMid > 5.0, 'sanity: raw helix U-trench ratio > 5x');
    const adjEndo = lvCircumferentialDropout(rawEndo, 1);
    const adjMid = lvCircumferentialDropout(rawMid, 1);
    assert.ok(
      adjEndo / adjMid < 1.55 && adjEndo < 0.5 && adjMid > 0.28,
      `expected smooth circumferential dropout at |dphi|=1, got endo=${adjEndo.toFixed(3)}, mid=${adjMid.toFixed(3)}`,
    );
    assert.equal(lvCircumferentialDropout(rawEndo, -1), adjEndo);

    // GLSL exports & shader call-site contracts (both central and side elevation passes)
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_CIRC_GRAZE_BLEND, MYO_CIRC_GRAZE_BLEND);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MYO_CIRC_GRAZE_TARGET, MYO_CIRC_GRAZE_TARGET);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.PERI_DIFFUSE_FLOOR, PERI_DIFFUSE_FLOOR);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.DIAPHRAGM_DIFFUSE_SCALE, DIAPHRAGM_DIFFUSE_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.DIAPHRAGM_SPECULAR, DIAPHRAGM_SPECULAR);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CHORD_DIFFUSE_FLOOR, CHORD_DIFFUSE_FLOOR);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: lvCircumferentialDropout/);
    assert.match(GLSL_GENERATED, /float\s+lvCircumferentialDropout\s*\(/);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(src, /lvCircumferentialDropout\(gMyo,\s*dphi\)/);
      assert.match(src, /if\s*\(tissue\s*==\s*T_PERI\)[\s\S]{0,160}PERI_DIFFUSE_FLOOR/);
      assert.match(src, /!inHeart\s*&&\s*structure\s*==\s*S_DIAPH[\s\S]{0,260}DIAPHRAGM_SPECULAR/);
      assert.match(src, /inHeart\s*&&\s*tissue\s*==\s*T_CHORDAE[\s\S]{0,160}CHORD_DIFFUSE_FLOOR/);
    }
  });

  it('eliminates PSAX grazing U-trench, apical/subcostal grazing pericardial glare, PSAX diaphragm spikes, and apical chordal flash', () => {
    // 1. PSAX-PM ED: 3/9 o'clock grazing endo-vs-mid gap drops well below old +24 grey trench, diaphragm stays calm
    const psax = renderHigh('normal-excellent-window', 'psax-pm', 0.0);
    const clsP = sceneClassifier(psax.scene);
    const s = makeSample();
    const { ex, ey, ez } = psax.scene.heart.frame;
    const endoG: number[] = [];
    const midG: number[] = [];
    const diaph: number[] = [];
    for (let li = 0; li < psax.spec.lines; li++) {
      const th = -psax.spec.sectorRad / 2 + (psax.spec.sectorRad * (li + 0.5)) / psax.spec.lines;
      const dx = psax.bm.forward.x * Math.cos(th) + psax.bm.lateral.x * Math.sin(th);
      const dy = psax.bm.forward.y * Math.cos(th) + psax.bm.lateral.y * Math.sin(th);
      const dz = psax.bm.forward.z * Math.cos(th) + psax.bm.lateral.z * Math.sin(th);
      const dhx = dx * ex.x + dy * ex.y + dz * ex.z;
      const dhy = dx * ey.x + dy * ey.y + dz * ey.z;
      const dhz = dx * ez.x + dy * ez.y + dz * ez.z;
      for (let si = 0; si < psax.spec.samples; si++) {
        const idx = li * psax.spec.samples + si;
        const st = psax.frame.structure[idx]!;
        if (st === Structure.Diaphragm) diaph.push(psax.u8[idx]!);
        if (psax.frame.tissue[idx] !== Tissue.Myocardium || st < Structure.LvWallSeptal || st > Structure.LvApex) continue;
        const rad = ((si + 0.5) * psax.spec.depthCm) / psax.spec.samples;
        const k = clsP(psax.bm.origin.x + dx * rad, psax.bm.origin.y + dy * rad, psax.bm.origin.z + dz * rad, s);
        if (k !== 2 || s.transmural < 0) continue;
        const nd = Math.abs(s.nx * dhx + s.ny * dhy + s.nz * dhz);
        if (nd >= 0.35) continue;
        if (s.transmural < 0.2) endoG.push(psax.u8[idx]!);
        else if (s.transmural >= 0.35 && s.transmural <= 0.65) midG.push(psax.u8[idx]!);
      }
    }
    const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
    assert.ok(endoG.length > 50 && midG.length > 50);
    assert.ok(
      mean(endoG) - mean(midG) <= 14,
      `PSAX-PM grazing endo (${mean(endoG).toFixed(1)}) - mid (${mean(midG).toFixed(1)}) must stay <= 14 grey (was +24)`,
    );
    assert.ok(diaph.length > 50 && Math.max(...diaph) <= 165, `PSAX-PM Diaphragm max=${Math.max(...diaph)} must stay <= 165 (was 182)`);

    // 2. A4C ES & Tamponade SC4C: grazing pericardium drops sharply below perpendicular pericardium & apical chordae stay subtle
    const a4c = renderHigh('normal-excellent-window', 'a4c', 0.36);
    const clsA = sceneClassifier(a4c.scene);
    const periPerp: number[] = [];
    const periGraz: number[] = [];
    const chord: number[] = [];
    for (let li = 0; li < a4c.spec.lines; li++) {
      const th = -a4c.spec.sectorRad / 2 + (a4c.spec.sectorRad * (li + 0.5)) / a4c.spec.lines;
      const dx = a4c.bm.forward.x * Math.cos(th) + a4c.bm.lateral.x * Math.sin(th);
      const dy = a4c.bm.forward.y * Math.cos(th) + a4c.bm.lateral.y * Math.sin(th);
      const dz = a4c.bm.forward.z * Math.cos(th) + a4c.bm.lateral.z * Math.sin(th);
      const { ex: ax, ey: ay, ez: az } = a4c.scene.heart.frame;
      const dhx = dx * ax.x + dy * ax.y + dz * ax.z;
      const dhy = dx * ay.x + dy * ay.y + dz * ay.z;
      const dhz = dx * az.x + dy * az.y + dz * az.z;
      for (let si = 0; si < a4c.spec.samples; si++) {
        const idx = li * a4c.spec.samples + si;
        if (a4c.frame.structure[idx] === Structure.Chordae) chord.push(a4c.u8[idx]!);
        if (a4c.frame.tissue[idx] !== Tissue.Pericardium) continue;
        const rad = ((si + 0.5) * a4c.spec.depthCm) / a4c.spec.samples;
        const k = clsA(a4c.bm.origin.x + dx * rad, a4c.bm.origin.y + dy * rad, a4c.bm.origin.z + dz * rad, s);
        const nd = Math.abs(k === 2 ? s.nx * dhx + s.ny * dhy + s.nz * dhz : s.nx * dx + s.ny * dy + s.nz * dz);
        if (nd > 0.75) periPerp.push(a4c.u8[idx]!);
        else if (nd < 0.35) periGraz.push(a4c.u8[idx]!);
      }
    }
    assert.ok(periPerp.length > 20 && periGraz.length > 50);
    assert.ok(
      mean(periPerp) - mean(periGraz) >= 55 && mean(periGraz) <= 100,
      `A4C ES pericardium must show clear anisotropy: perp=${mean(periPerp).toFixed(1)}, graz=${mean(periGraz).toFixed(1)}`,
    );
    assert.ok(
      chord.length >= 10 && mean(chord) <= 120 && Math.max(...chord) <= 155,
      `A4C ES chordae must stay delicate (mean=${mean(chord).toFixed(1)}, max=${Math.max(...chord)})`,
    );

    const sc = renderHigh('pericardial-effusion-tamponade', 'subcostal-4c', 0.57);
    const clsS = sceneClassifier(sc.scene);
    const scPerp: number[] = [];
    const scGraz: number[] = [];
    for (let li = 0; li < sc.spec.lines; li++) {
      const th = -sc.spec.sectorRad / 2 + (sc.spec.sectorRad * (li + 0.5)) / sc.spec.lines;
      const dx = sc.bm.forward.x * Math.cos(th) + sc.bm.lateral.x * Math.sin(th);
      const dy = sc.bm.forward.y * Math.cos(th) + sc.bm.lateral.y * Math.sin(th);
      const dz = sc.bm.forward.z * Math.cos(th) + sc.bm.lateral.z * Math.sin(th);
      const { ex: sx, ey: sy, ez: sz } = sc.scene.heart.frame;
      const dhx = dx * sx.x + dy * sx.y + dz * sx.z;
      const dhy = dx * sy.x + dy * sy.y + dz * sy.z;
      const dhz = dx * sz.x + dy * sz.y + dz * sz.z;
      for (let si = 0; si < sc.spec.samples; si++) {
        const idx = li * sc.spec.samples + si;
        if (sc.frame.tissue[idx] !== Tissue.Pericardium) continue;
        const rad = ((si + 0.5) * sc.spec.depthCm) / sc.spec.samples;
        const k = clsS(sc.bm.origin.x + dx * rad, sc.bm.origin.y + dy * rad, sc.bm.origin.z + dz * rad, s);
        const nd = Math.abs(k === 2 ? s.nx * dhx + s.ny * dhy + s.nz * dhz : s.nx * dx + s.ny * dy + s.nz * dz);
        if (nd > 0.75) scPerp.push(sc.u8[idx]!);
        else if (nd < 0.35) scGraz.push(sc.u8[idx]!);
      }
    }
    assert.ok(scPerp.length > 20 && scGraz.length > 50);
    assert.ok(
      mean(scPerp) - mean(scGraz) >= 14 && mean(scGraz) <= 102,
      `Tamponade SC4C grazing pericardium (${mean(scGraz).toFixed(1)}) must drop clearly below perpendicular (${mean(scPerp).toFixed(1)})`,
    );
  });
});
