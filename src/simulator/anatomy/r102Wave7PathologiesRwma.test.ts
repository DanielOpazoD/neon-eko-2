import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { atrialReferenceHeart } from './anchors';
import { computeHeartPose } from './heartPose';
import { mitralLeafletPoint } from './mitralValve';
import { raFreeWallDisplacement } from './classify/atriaVessels';
import { Structure } from './tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { applyConsole } from '@/simulator/renderer/postprocess/consolePipeline';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { lvWallDisarrayIb } from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from '@/simulator/renderer/gpu/glslPasses';

function renderHighGray(caseId: string, viewId: 'plax' | 'subcostal-4c', phase: number, depthCm = 16) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const cs = cycleStateAt(tables, phase);
  const hp = computeHeartPose(heart, cs);
  const settings = { ...DEFAULT_ACQUISITION, depthCm };
  const spec = { ...polarSpecFor(settings, 'high'), elevationSamples: 3 as const };
  const physics = scenePhysicsFor(c, settings, { bloodFrame: 0 });
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(viewId), heart, thorax)), 1);
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render({ heart, heartPose: hp, thorax, physics }, beam, spec, phase, frame);
  const gray = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, gray);
  return { frame, gray, hp };
}

function meanOf(gray: Uint8ClampedArray, st: Uint8Array, target: Structure): number {
  let sum = 0;
  let n = 0;
  for (let i = 0; i < st.length; i++) {
    if (st[i] === target) {
      sum += gray[i]!;
      n++;
    }
  }
  return n > 0 ? sum / n : 0;
}

describe('R102 Wave 7 · Pathological Phenotype 2D Visual Distinctiveness (PR #113)', () => {
  it('localizes HOCM ground-glass disarray backscatter to the asymmetric hypertrophied septum while keeping symmetric hearts bit-identical', () => {
    const hocmIb = Math.pow(10, 6 / 20);
    // Exact identity on normal/symmetric LVH
    assert.equal(lvWallDisarrayIb(1.0, 2.1, 1.1, 0), 1.0);
    assert.equal(lvWallDisarrayIb(1.0, 2.1, 1.1, 1), 1.0);
    assert.equal(lvWallDisarrayIb(hocmIb, 1.4, 1.35, 0), hocmIb);
    assert.equal(lvWallDisarrayIb(hocmIb, 1.3, 1.0, 1), hocmIb);
    // Asymmetric HOCM (IVS/PW = 1.91): septal emphasis (+20%) vs moderated non-hypertrophied free wall
    const septIb = lvWallDisarrayIb(hocmIb, 2.1, 1.1, 1);
    const freeWallIb = lvWallDisarrayIb(hocmIb, 2.1, 1.1, 0);
    assert.ok(septIb > hocmIb * 1.15 && septIb < hocmIb * 1.25, `HOCM septal disarray IB ${septIb.toFixed(3)} expected ~1.20x`);
    assert.ok(freeWallIb > 1.5 && freeWallIb < 1.65, `HOCM free-wall disarray IB ${freeWallIb.toFixed(3)} expected in (1.5, 1.65)`);

    // 1:1 GLSL mirror & call-site wiring
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: lvWallDisarrayIb/);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.ok(src.includes('lvWallDisarrayIb(MYO_IB, LV_IVSD, LV_LVPWD, structure == S_LV_SEPT ? 1.0 : 0.0)'));
    }

    // End-to-end PLAX ED check: HOCM hypertrophied septum now clearly outshines the 1.1 cm inferolateral wall
    const hocm = renderHighGray('hocm-sam', 'plax', 0.04);
    const septM = meanOf(hocm.gray, hocm.frame.structure, Structure.LvWallSeptal);
    const infM = meanOf(hocm.gray, hocm.frame.structure, Structure.LvWallInferior);
    assert.ok(
      septM >= 145 && septM - infM >= 10,
      `HOCM PLAX hypertrophied septum (${septM.toFixed(1)}) must clearly exceed normal-thickness posterior wall (${infM.toFixed(1)}, diff=${(septM - infM).toFixed(1)})`,
    );
  });

  it('produces sustained diagnostic RA free-wall inversion in tamponade Subcostal-4C while clearing end-systolic RA measurement', () => {
    assert.equal(raFreeWallDisplacement(0, 0.8, 0, 0), 0);
    assert.equal(raFreeWallDisplacement(0.8, -0.2, 0, 0), 0);
    const peakDisp = raFreeWallDisplacement(0.8, 0.8, 0, 0);
    assert.ok(peakDisp >= 1.6 && peakDisp <= 1.7, `peak tamponade RA inversion ${peakDisp.toFixed(3)} cm expected in [1.6, 1.7]`);
    assert.match(GLSL_GENERATED, /return 2\.05 \* collapse/);

    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const { heart, tables } = buildCaseModels(tamp, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const cPeak = computeHeartPose(heart, cycleStateAt(tables, 0.02)).raCollapse;
    const cEarlySys = computeHeartPose(heart, cycleStateAt(tables, 0.14)).raCollapse;
    const cEs = computeHeartPose(heart, cycleStateAt(tables, 0.45)).raCollapse;
    assert.ok(cPeak >= 0.78, `tamponade peak RA collapse ${cPeak.toFixed(3)} must be >= 0.78`);
    assert.ok(cEarlySys >= 0.5, `tamponade early-systolic RA collapse ${cEarlySys.toFixed(3)} must stay >= 0.50 (sustained inversion)`);
    assert.ok(cEs < 0.02, `tamponade ES RA collapse ${cEs.toFixed(4)} must clear end-systolic RA planimetry (< 0.02)`);

    // Rodero CT atrialVolumeReference preserves legacy symmetric sigma=0.06 window & 1.65 cm free-wall scale
    const refC0 = computeHeartPose(refHeart, cycleStateAt(tables, 0.0)).raCollapse;
    const refC25 = computeHeartPose(refHeart, cycleStateAt(tables, 0.25)).raCollapse;
    const expectedRef0 = 0.8 * Math.exp(-(0.02 * 0.02) / (2 * 0.06 * 0.06));
    const expectedRef25 = 0.8 * Math.exp(-(0.23 * 0.23) / (2 * 0.06 * 0.06));
    assert.ok(Math.abs(refC0 - expectedRef0) < 1e-9, `Rodero CT tamponade ED raCollapse ${refC0} must match legacy ${expectedRef0}`);
    assert.ok(Math.abs(refC25 - expectedRef25) < 1e-9, `Rodero CT tamponade ph=0.25 raCollapse ${refC25} must match legacy ${expectedRef25}`);

    // End-to-end Subcostal-4C RA cavity compression at peak inversion vs mid-systole
    const subPeak = renderHighGray('pericardial-effusion-tamponade', 'subcostal-4c', 0.02, 18);
    const subFull = renderHighGray('pericardial-effusion-tamponade', 'subcostal-4c', 0.38, 18);
    let raPeak = 0;
    let raFull = 0;
    for (let i = 0; i < subPeak.frame.structure.length; i++) {
      if (subPeak.frame.structure[i] === Structure.RaCavity) raPeak++;
      if (subFull.frame.structure[i] === Structure.RaCavity) raFull++;
    }
    const dropPct = ((raFull - raPeak) / Math.max(1, raFull)) * 100;
    assert.ok(
      dropPct >= 24,
      `Subcostal-4C tamponade RA inversion must reduce RA area by >= 24% (full=${raFull}, peak=${raPeak}, drop=${dropPct.toFixed(1)}%)`,
    );
  });

  it('adds diastolic AR jet impingement reverse-doming on severe AR anterior mitral leaflet while preserving non-AR cases and Rodero CT invariance', () => {
    // Non-AR cases have strictly zero aorticClosureOpening -> zero impingement
    for (const ci of CASE_INPUTS) {
      const { heart } = buildCaseModels(loadCaseById(ci.id), REST_PATIENT);
      if (ci.id === 'aortic-regurgitation-severe') {
        assert.ok(heart.aorticClosureOpening > 0.25, `severe AR closure opening ${heart.aorticClosureOpening} must exceed 0.25`);
      } else {
        assert.equal(heart.aorticClosureOpening, 0, `${ci.id} must have zero aorticClosureOpening`);
      }
    }

    const ar = loadCaseById('aortic-regurgitation-severe');
    const { heart, tables } = buildCaseModels(ar, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const stDia = cycleStateAt(tables, 0.65);
    const hpAna = computeHeartPose(heart, stDia);
    const hpRef = computeHeartPose(refHeart, stDia);

    const pAnaBase = [0, 0, 0];
    const pRefBase = [0, 0, 0];
    mitralLeafletPoint(hpAna.valves.mitral, 0, 0, 1 / 3, pAnaBase);
    mitralLeafletPoint(hpRef.valves.mitral, 0, 0, 1 / 3, pRefBase);
    const mv = hpAna.valves.mitral;
    // Projection along the anterior (+u) direction toward the aortic root/septum: AR jet bends proximal AML posteriorly
    const projAnt = (p: number[]) => (p[0]! - mv.cx) * mv.ux + (p[1]! - mv.cy) * mv.uy;
    const shiftPosteriorCm = projAnt(pRefBase) - projAnt(pAnaBase);
    assert.ok(
      shiftPosteriorCm >= 0.12 && shiftPosteriorCm <= 0.35,
      `Severe AR diastolic AML proximal belly must bend 1.2–3.5 mm posteriorly under AR jet impingement (got ${(shiftPosteriorCm * 10).toFixed(2)} mm)`,
    );
  });
});
