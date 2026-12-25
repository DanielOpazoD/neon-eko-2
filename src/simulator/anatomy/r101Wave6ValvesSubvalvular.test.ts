import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { anchorsCached, atrialReferenceHeart } from './anchors';
import { computeHeartPose } from './heartPose';
import { mitralClosedArchCm, mitralLeafletPoint } from './mitralValve';
import { PAP_MURAL_FILLET_CM } from './classify/leftVentricle';
import { Structure } from './tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { applyConsole } from '@/simulator/renderer/postprocess/consolePipeline';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  MV_CLOSED_GRAZING_FLOOR,
  PV_GRAZING_DIFFUSE_BOOST,
} from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from '@/simulator/renderer/gpu/glslPasses';

function renderHighGray(caseId: string, viewId: 'psax-pm' | 'psax-av' | 'plax', phase: number) {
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
  return { frame, gray, hp };
}

function median(vals: number[]): number {
  if (!vals.length) return 0;
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(s.length * 0.5)]!;
}

describe('R101 Wave 6 · Valves, Subvalvular Apparatus & Outflow Fidelity (PR #112)', () => {
  it('keeps analytic papillary muscles compact and murally seated in systolic PSAX-PM while preserving Rodero CT reference invariance', () => {
    assert.ok(PAP_MURAL_FILLET_CM >= 0.16 && PAP_MURAL_FILLET_CM <= 0.24);
    assert.ok(GLSL_COMMON.includes(`const float PAP_MURAL_FILLET_CM = ${PAP_MURAL_FILLET_CM};`));
    assert.ok(GLSL_HEART.includes('smin(rawPap, -dLvBlood, PAP_MURAL_FILLET_CM)'));

    const { frame } = renderHighGray('normal-excellent-window', 'psax-pm', 0.42);
    let papN = 0;
    let lvN = 0;
    for (let i = 0; i < frame.structure.length; i++) {
      if (frame.structure[i] === Structure.PapillaryMuscle) papN++;
      else if (frame.structure[i] === Structure.LvCavity) lvN++;
    }
    const papShare = papN / Math.max(1, papN + lvN);
    // Previously bloated to 554 / (554 + 2111) = 20.8% (26.2% of LvCavity); now compact mural columns
    assert.ok(
      papN >= 220 && papShare <= 0.16,
      `normal ES PSAX-PM papillary muscles must stay clearly visible yet compact (pap=${papN}, lv=${lvN}, share=${(papShare * 100).toFixed(1)}%)`,
    );

    // Rodero CT atrialVolumeReference invariance on papillary radii & tip seating
    const norm = loadCaseById('normal-excellent-window');
    const { heart, tables } = buildCaseModels(norm, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const stEs = cycleStateAt(tables, 0.42);
    const hpAna = computeHeartPose(heart, stEs);
    const hpRef = computeHeartPose(refHeart, stEs);
    const refA = anchorsCached(refHeart);
    const expectedRefR = refA.papR * (0.9 + 0.3 * stEs.contraction);
    assert.ok(Math.abs(hpRef.paps[6]! - expectedRefR) < 1e-9, `Rodero CT pap radius ${hpRef.paps[6]} must match legacy ${expectedRefR}`);
    assert.ok(hpAna.paps[6]! < hpRef.paps[6]!, `analytic systolic pap radius ${hpAna.paps[6]!.toFixed(3)} must stay more compact than legacy ${hpRef.paps[6]!.toFixed(3)}`);
  });

  it('renders a cohesive, echogenic myxomatous P2 prolapse hood in MVP PLAX systole while keeping Rodero CT MVP tenting invariant', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MV_CLOSED_GRAZING_FLOOR, MV_CLOSED_GRAZING_FLOOR);
    assert.ok(MV_CLOSED_GRAZING_FLOOR >= 0.4 && MV_CLOSED_GRAZING_FLOOR <= 0.7);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(
        src,
        /uElevK == 0\.0 && \(structure == S_MV_ANT \|\| structure == S_MV_POST\)\s*\?\s*MV_GRAZING_DIFFUSE_BOOST \* max\(MV_CLOSED_GRAZING_FLOOR, clamp\(MVL_OPEN, 0\.0, 1\.0\)\)/,
      );
    }

    // Deep convex P2 billowing dome curling back toward anterior coaptation
    assert.ok(mitralClosedArchCm(-0.6, 1) < -0.4, 'MVP mid-belly dome must arch strongly into LA');
    const mvp = loadCaseById('mvp-primary-mr');
    const { heart, tables } = buildCaseModels(mvp, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const stSys = cycleStateAt(tables, 0.24);
    const hp = computeHeartPose(heart, stSys);
    const hpRef = computeHeartPose(refHeart, stSys);
    assert.equal(hpRef.valves.mitral.reference, true);
    assert.equal(hp.valves.mitral.reference, false);
    // Rodero CT reference retains exact legacy 1.4*prolapse tenting without analytic arch offset
    const refTip = [0, 0, 0];
    const anaTip = [0, 0, 0];
    const pMid = [0, 0, 0];
    mitralLeafletPoint(hpRef.valves.mitral, 1, 0, 1.0, refTip);
    mitralLeafletPoint(hp.valves.mitral, 1, 0, 0.66, pMid);
    mitralLeafletPoint(hp.valves.mitral, 1, 0, 1.0, anaTip);
    assert.ok(refTip[2]! < anaTip[2]! - 0.12, `Rodero CT MVP tip z=${refTip[2]!.toFixed(3)} must retain deeper legacy tenting vs analytic ${anaTip[2]!.toFixed(3)}`);
    assert.ok(pMid[2]! < hp.valves.mitral.cz - 0.58, `MVP P2 dome z=${pMid[2]!.toFixed(2)} must billow > 5.8 mm into LA`);
    assert.ok(anaTip[2]! > pMid[2]! + 0.14, `MVP P2 tip z=${anaTip[2]!.toFixed(2)} must curl >= 1.4 mm back from dome z=${pMid[2]!.toFixed(2)}`);

    // Echogenic MVP posterior dome in PLAX systole (was p50=103 under grazing dropout)
    const mvpPlax = renderHighGray('mvp-primary-mr', 'plax', 0.24);
    const mvpPost: number[] = [];
    for (let i = 0; i < mvpPlax.frame.structure.length; i++) {
      if (mvpPlax.frame.structure[i] === Structure.MitralPosterior) mvpPost.push(mvpPlax.gray[i]!);
    }
    assert.ok(median(mvpPost) >= 120, `MVP PLAX systolic P2 dome median ${median(mvpPost)} must be >= 120`);

    // Normal closed PLAX systole remains well calibrated
    const normPlax = renderHighGray('normal-excellent-window', 'plax', 0.15);
    const normAnt: number[] = [];
    const normPost: number[] = [];
    for (let i = 0; i < normPlax.frame.structure.length; i++) {
      if (normPlax.frame.structure[i] === Structure.MitralAnterior) normAnt.push(normPlax.gray[i]!);
      else if (normPlax.frame.structure[i] === Structure.MitralPosterior) normPost.push(normPlax.gray[i]!);
    }
    const mAnt = normAnt.reduce((a, b) => a + b, 0) / Math.max(1, normAnt.length);
    const mPost = normPost.reduce((a, b) => a + b, 0) / Math.max(1, normPost.length);
    assert.ok(mAnt >= 115 && mAnt <= 155 && mPost >= 95 && mPost <= 140, `normal PLAX systole ant=${mAnt.toFixed(1)}, post=${mPost.toFixed(1)}`);
  });

  it('keeps pulmonary valve cusps clearly discernible in PSAX-AV diastole and systole with 1:1 GLSL sync', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.PV_GRAZING_DIFFUSE_BOOST, PV_GRAZING_DIFFUSE_BOOST);
    assert.ok(PV_GRAZING_DIFFUSE_BOOST >= 1.3);

    const pvDia = renderHighGray('normal-excellent-window', 'psax-av', 0.67);
    const pvSys = renderHighGray('normal-excellent-window', 'psax-av', 0.22);
    const valsDia: number[] = [];
    const valsSys: number[] = [];
    for (let i = 0; i < pvDia.frame.structure.length; i++) {
      if (pvDia.frame.structure[i] === Structure.PulmonaryValve) valsDia.push(pvDia.gray[i]!);
    }
    for (let i = 0; i < pvSys.frame.structure.length; i++) {
      if (pvSys.frame.structure[i] === Structure.PulmonaryValve) valsSys.push(pvSys.gray[i]!);
    }
    const meanDia = valsDia.reduce((a, b) => a + b, 0) / Math.max(1, valsDia.length);
    const meanSys = valsSys.reduce((a, b) => a + b, 0) / Math.max(1, valsSys.length);
    assert.ok(meanDia >= 98 && meanSys >= 65, `PSAX-AV PV visibility dia=${meanDia.toFixed(1)} (>=98), sys=${meanSys.toFixed(1)} (>=65)`);
  });
});
