import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { anchorsCached, atrialReferenceHeart } from '@/simulator/anatomy/anchors';
import { buildAorticArch } from '@/simulator/anatomy/aorticArch';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { DESC_AORTA_R, descAortaScale } from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { distance } from '@/core/vec3';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  ARCH_BRANCH_DIFFUSE_SCALE,
  ARCH_BRANCH_SPECULAR_SCALE,
} from '@/simulator/renderer/acoustic/acoustics';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R103 Wave 8 · Suprasternal Arch 3-Branch Anatomy & Acoustic Polish (PR #114)', () => {
  it('captures all three supra-aortic trunks (BCA, LCCA, LSA) in canonical suprasternal-arch across normal and pathological cases', () => {
    const renderer = new ProceduralSliceRenderer();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const frame = allocPolarFrame(spec);
    const caseIds = [
      'normal-excellent-window',
      'aortic-regurgitation-severe',
      'aortic-stenosis-severe',
      'pulmonary-hypertension-rv',
      'pericardial-effusion-tamponade',
    ] as const;

    for (const cid of caseIds) {
      const c = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.22));
      const bf = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('suprasternal-arch'), heart, thorax)),
        1,
      );
      renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) }, bf, spec, 0.22, frame);

      const count = (st: Structure) => {
        let blood = 0;
        let wall = 0;
        for (let i = 0; i < frame.structure.length; i++) {
          if (frame.structure[i] !== st) continue;
          if (frame.tissue[i] === Tissue.Blood) blood++;
          else if (frame.tissue[i] === Tissue.VesselWall) wall++;
        }
        return { blood, wall };
      };

      const bca = count(Structure.BrachiocephalicArtery);
      const lcca = count(Structure.LeftCommonCarotid);
      const lsa = count(Structure.LeftSubclavian);
      const arch = count(Structure.AorticArch);
      const rpa = count(Structure.PulmonaryArtery);

      assert.ok(bca.blood >= 200 && bca.wall >= 40, `${cid}: expected visible BCA, got ${bca.blood}/${bca.wall}`);
      assert.ok(lcca.blood >= 150 && lcca.wall >= 40, `${cid}: expected visible LCCA, got ${lcca.blood}/${lcca.wall}`);
      assert.ok(lsa.blood >= 150 && lsa.wall >= 60, `${cid}: expected visible LSA, got ${lsa.blood}/${lsa.wall}`);
      assert.ok(arch.blood >= 3000, `${cid}: expected full aortic arch lumen, got ${arch.blood}`);
      assert.ok(rpa.blood >= 150, `${cid}: expected visible RPA under arch, got ${rpa.blood}`);
    }
  });

  it('calibrates supra-aortic branch walls clearly above blood without vector glare and mirrors constants to GLSL', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ARCH_BRANCH_DIFFUSE_SCALE, ARCH_BRANCH_DIFFUSE_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.ARCH_BRANCH_SPECULAR_SCALE, ARCH_BRANCH_SPECULAR_SCALE);
    assert.ok(ARCH_BRANCH_DIFFUSE_SCALE >= 0.6 && ARCH_BRANCH_DIFFUSE_SCALE <= 0.78);
    assert.ok(ARCH_BRANCH_SPECULAR_SCALE >= 0.22 && ARCH_BRANCH_SPECULAR_SCALE <= 0.35);

    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const renderer = new ProceduralSliceRenderer();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
    const frame = allocPolarFrame(spec);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.21));
    const bf = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('suprasternal-arch'), heart, thorax)),
      1,
    );
    renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) }, bf, spec, 0.21, frame);
    const disp = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(frame, DEFAULT_ACQUISITION, createConsoleState(0), disp);

    const branchWall: number[] = [];
    const branchBlood: number[] = [];
    const rpaWall: number[] = [];
    for (let i = 0; i < disp.length; i++) {
      const st = frame.structure[i];
      const ti = frame.tissue[i];
      if (
        st === Structure.BrachiocephalicArtery ||
        st === Structure.LeftCommonCarotid ||
        st === Structure.LeftSubclavian
      ) {
        if (ti === Tissue.VesselWall) branchWall.push(disp[i]!);
        else if (ti === Tissue.Blood) branchBlood.push(disp[i]!);
      } else if (st === Structure.PulmonaryArtery && ti === Tissue.VesselWall) {
        rpaWall.push(disp[i]!);
      }
    }
    branchWall.sort((a, b) => a - b);
    branchBlood.sort((a, b) => a - b);
    rpaWall.sort((a, b) => a - b);
    const p50Wall = branchWall[Math.floor(branchWall.length * 0.5)]!;
    const p90Wall = branchWall[Math.floor(branchWall.length * 0.9)]!;
    const p50Blood = branchBlood[Math.floor(branchBlood.length * 0.5)]!;
    const p90Rpa = rpaWall[Math.floor(rpaWall.length * 0.9)]!;

    assert.ok(branchWall.length >= 500 && branchBlood.length >= 2000, 'all three branches contribute substantial HIGH-tier samples');
    assert.ok(p50Wall >= 70 && p50Wall <= 96, `branch wall median ${p50Wall} should be crisply visible above mediastinal background (70..96)`);
    assert.ok(p50Wall - p50Blood >= 30, `branch wall-to-blood contrast (${p50Wall} vs ${p50Blood}) should be >= 30 grey`);
    assert.ok(p90Wall <= 105, `branch wall p90=${p90Wall} must stay <= 105 (R98 calm-vessel contract)`);
    assert.ok(p90Rpa <= 125, `RPA wall p90=${p90Rpa} must stay <= 125`);
  });

  it('maintains physiological 3D supra-aortic spacing and exact Rodero CT atrialVolumeReference invariance', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, tables } = buildCaseModels(c, REST_PATIENT);
    const state = cycleStateAt(tables, 0.22);
    const hp = computeHeartPose(heart, state);

    // Analytic 3D tip clearance & ascending anatomical trident fan (BCA right-anterior -> LCCA -> LSA left-posterior)
    const torsoBranches = hp.aorta.geometry.branches.map((br) => [
      heartToTorso(heart.frame, br[0]!.p),
      heartToTorso(heart.frame, br.at(-1)!.p),
    ] as const);
    const [bca, lcca, lsa] = torsoBranches;
    assert.ok(bca && lcca && lsa);
    assert.ok(bca[1].x < lcca[1].x && lcca[1].x < lsa[1].x, '3D branch tips fan rightward->mid->leftward');
    assert.ok(bca[1].z > lcca[1].z && lcca[1].z > lsa[1].z, '3D branch tips fan anterior->mid->posterior along arch');
    assert.ok(distance(bca[1], lcca[1]) >= 1.5, 'BCA and LCCA tips maintain >= 1.5 cm clearance');
    assert.ok(distance(lcca[1], lsa[1]) >= 1.8, 'LCCA and LSA tips maintain >= 1.8 cm clearance');

    // Rodero CT reference heart must keep exact legacy branch geometry (0.000 mm drift)
    const refHeart = atrialReferenceHeart(heart);
    const refHp = computeHeartPose(refHeart, state);
    const refArch = buildAorticArch(
      refHeart,
      refHp,
      DESC_AORTA_R * descAortaScale(refHeart, state.aorticPressure),
      anchorsCached(refHeart),
    );
    const refTipDirs = refArch.branches.map((br) => {
      const a = heartToTorso(refHeart.frame, br[0]!.p);
      const b = heartToTorso(refHeart.frame, br.at(-1)!.p);
      const len = distance(a, b);
      return { x: (b.x - a.x) / len, y: (b.y - a.y) / len, z: (b.z - a.z) / len };
    });
    // Legacy BCA direction (-0.45, 1, 0.1) normalized has x ≈ -0.409; legacy LSA (+0.65, 0.8, 0) has x ≈ +0.631
    assert.ok(Math.abs(refTipDirs[0]!.x - -0.45 / Math.hypot(-0.45, 1, 0.1)) < 1e-6, 'Rodero CT keeps exact legacy BCA course');
    assert.ok(Math.abs(refTipDirs[1]!.x) < 1e-6, 'Rodero CT keeps exact legacy LCCA course');
    assert.ok(Math.abs(refTipDirs[2]!.x - 0.65 / Math.hypot(0.65, 0.8, 0)) < 1e-6, 'Rodero CT keeps exact legacy LSA course');
  });
});
