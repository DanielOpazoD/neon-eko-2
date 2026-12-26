import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  IAS_DIFFUSE_FLOOR,
} from '@/simulator/renderer/acoustic/acoustics';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalBeam, canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose } from './heartModel';
import {
  IAS_FOSSA_CM,
  IAS_FOSSA_REF_CM,
  IAS_LEFT_FACE_CM,
  iasBow,
  iasBowSlope,
  iasThickness,
} from './laGeometry';
import { PV_RIGHT_IAS_MIN_OFFSET_CM, pulmonaryVeinSegment } from './pulmonaryVeins';
import { laDilationColumnShiftCm } from './thoraxModel';
import { makeSample, Structure, Tissue } from './tissue';

describe('R57a · Atria, interatrial septum, great veins & borders fidelity', () => {
  it('enforces hemodynamic IAS bowing (leftward in PH, rightward in MS/HFrEF) with analytical normal & thicker analytic fossa', () => {
    assert.equal(IAS_FOSSA_CM, 0.16);
    assert.equal(IAS_FOSSA_REF_CM, 0.12);
    assert.equal(iasThickness(0, IAS_FOSSA_CM), 0.16);
    assert.equal(iasThickness(0, IAS_FOSSA_REF_CM), 0.12);

    const ph = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
    const ms = buildCaseModels(loadCaseById('mitral-stenosis-severe'), REST_PATIENT);
    const hf = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT);
    const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);

    assert.equal(norm.heart.iasBowBiasCm, 0);
    assert.ok((ph.heart.iasBowBiasCm ?? 0) <= -0.15, `PH must bow leftward into LA, got ${ph.heart.iasBowBiasCm}`);
    assert.ok((ms.heart.iasBowBiasCm ?? 0) >= 0.12, `MS must bow persistently rightward, got ${ms.heart.iasBowBiasCm}`);
    assert.ok((hf.heart.iasBowBiasCm ?? 0) >= 0.10, `HFrEF must bow persistently rightward, got ${hf.heart.iasBowBiasCm}`);

    // At ED (c=0) and ES (c=1), PH bows leftward (negative iasBow -> xIas > A.iasX) while MS bows rightward (positive)
    assert.ok(iasBow(0, 0, ph.heart.iasBowBiasCm!) < -0.15);
    assert.ok(iasBow(0, 1, ph.heart.iasBowBiasCm!) < -0.06);
    assert.ok(iasBow(0, 0, ms.heart.iasBowBiasCm!) > 0.12);
    assert.ok(iasBow(0, 1, ms.heart.iasBowBiasCm!) > 0.35);

    // Analytical slope matches finite difference of iasBow
    for (const bias of [-0.35, 0, 0.25]) {
      for (const fo of [0.25, 0.7, 1.3]) {
        const eps = 1e-5;
        const fd = (iasBow(fo + eps, 0.8, bias) - iasBow(fo - eps, 0.8, bias)) / (2 * eps);
        assert.ok(Math.abs(iasBowSlope(fo, 0.8, bias) - fd) < 1e-6);
      }
    }

    // IAS normal tilts away from (1, 0, 0) on the bowed fossa flank in PH
    const A = heartAnchors(ph.heart);
    const hp = computeHeartPose(ph.heart, cycleStateAt(ph.tables, 0.0));
    const s = makeSample();
    const yFlank = A.fossaY + 0.85;
    const zFlank = A.fossaZ;
    let foundTilted = false;
    for (let x = A.iasX - 0.5; x <= A.iasX + 0.8; x += 0.01) {
      if (classifyHeart(ph.heart, hp, x, yFlank, zFlank, s) && s.structure === Structure.InteratrialSeptum) {
        if (Math.abs(s.ny) > 0.05) {
          foundTilted = true;
          break;
        }
      }
    }
    assert.ok(foundTilted, 'Bowed IAS fossa flank must carry an analytical tilted normal');
  });

  it('seals RaWall over the posteromedial dFlatRa lobe in PSAX-AV and excludes RaWall/PV from LV CVIB', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.IAS_DIFFUSE_FLOOR, IAS_DIFFUSE_FLOOR);
    for (const cid of ['normal-excellent-window', 'mitral-stenosis-severe', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.35));
      const bm = canonicalBeam(getViewTarget('psax-av')!, heart, thorax);
      const s = makeSample();
      const L = 128;
      const S = 240;
      const grid = new Int16Array(L * S);
      for (let li = 0; li < L; li++) {
        const th = ((-45 + (90 * (li + 0.5)) / L) * Math.PI) / 180;
        const cf = Math.cos(th);
        const sl = Math.sin(th);
        for (let si = 0; si < S; si++) {
          const r = (16 * (si + 0.5)) / S;
          const h = torsoToHeart(heart.frame, {
            x: bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
            y: bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
            z: bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
          });
          grid[li * S + si] = classifyHeart(heart, hp, h.x, h.y, h.z, s) ? s.structure : 0;
        }
      }
      let raTouchesPeri = 0;
      for (let li = 1; li < L - 1; li++) {
        for (let si = 1; si < S - 1; si++) {
          if (grid[li * S + si] !== Structure.RaCavity) continue;
          if (
            grid[(li - 1) * S + si] === Structure.Pericardium ||
            grid[(li + 1) * S + si] === Structure.Pericardium ||
            grid[li * S + si - 1] === Structure.Pericardium ||
            grid[li * S + si + 1] === Structure.Pericardium
          ) {
            raTouchesPeri++;
          }
        }
      }
      assert.equal(raTouchesPeri, 0, `${cid} PSAX-AV RaCavity must not touch Pericardium directly (got ${raTouchesPeri})`);
    }
  });

  it('recovers PH A4C/RV-focused IAS visibility, severe LA PLAX dilation, right-PV septal clamp & true radial vessel normals', () => {
    // 1. PH A4C IAS contrast over RA blood >= 19 dB on HIGH polar grid
    const phDef = loadCaseById('pulmonary-hypertension-rv');
    const ph = buildCaseModels(phDef, REST_PATIENT);
    const hpPh = computeHeartPose(ph.heart, cycleStateAt(ph.tables, 0.35));
    const bmA4c = beamFrameFromPose(
      poseFromControl(ph.thorax, canonicalControl(getViewTarget('a4c')!, ph.heart, ph.thorax)),
      1,
    );
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0, depthCm: 16 };
    const spec = polarSpecFor(acq, 'high');
    const frame = allocPolarFrame(spec);
    new ProceduralSliceRenderer().render(
      { heart: ph.heart, heartPose: hpPh, thorax: ph.thorax, physics: scenePhysicsFor(phDef, acq) },
      bmA4c,
      spec,
      0,
      frame,
    );
    const iasDb: number[] = [];
    const raDb: number[] = [];
    for (let i = 0; i < frame.structure.length; i++) {
      const db = 20 * Math.log10(Math.max(1e-6, frame.amplitude[i]!));
      if (frame.structure[i] === Structure.InteratrialSeptum) iasDb.push(db);
      else if (frame.structure[i] === Structure.RaCavity) raDb.push(db);
    }
    iasDb.sort((a, b) => a - b);
    raDb.sort((a, b) => a - b);
    const contrast = iasDb[Math.floor(iasDb.length / 2)]! - raDb[Math.floor(raDb.length / 2)]!;
    // With physiological thin muscular IAS (0.28 cm vs legacy 0.50 cm), a full 3.8 cm continuous septum spans ~160 px on HIGH polar grid.
    assert.ok(iasDb.length >= 140, `Expected continuous PH A4C IAS (>=140 px), got ${iasDb.length}`);
    assert.ok(contrast >= 19.5, `Expected PH A4C IAS contrast >= 19.5 dB, got ${contrast.toFixed(1)} dB`);

    // 2. Severe MS & HFrEF PLAX LA AP span clearly enlarged over normal while atrialReferenceHeart preserves legacy columnShift
    assert.equal(laDilationColumnShiftCm(3.5), 0);
    assert.ok(laDilationColumnShiftCm(4.8) > 0.25);
    const ms = buildCaseModels(loadCaseById('mitral-stenosis-severe'), REST_PATIENT);
    const refMs = atrialReferenceHeart(ms.heart);
    assert.ok(
      Math.abs(refMs.columnShiftCm - (ms.heart.columnShiftCm + laDilationColumnShiftCm(4.8))) < 1e-12 &&
        refMs.laDilationColumnShiftCm === 0,
      'atrialReferenceHeart must restore legacy columnShiftCm and zero laDilationColumnShiftCm for Rodero CT invariance',
    );
    const Ams = heartAnchors(ms.heart);
    const Anorm = heartAnchors(buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT).heart);
    assert.ok(Ams.laPostD - Anorm.laPostD >= 0.25, `MS laPostD should expand over normal: ${Ams.laPostD} vs ${Anorm.laPostD}`);

    // 3. Right PV ostia stay clamped near the septal face even in severely dilated HFrEF LA
    const hf = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT);
    const Ahf = heartAnchors(hf.heart);
    const seg = new Float64Array(6);
    const zTop = Ahf.laCenter.z - Ahf.laR.z;
    const zBot = 1.65;
    for (const i of [0, 2]) {
      pulmonaryVeinSegment(i, Ahf.laCenter, Ahf.laR, 1, 0.5 * (zTop + zBot), 0.5 * (zBot - zTop), seg, undefined, false);
      assert.ok(
        seg[0]! >= Ahf.iasX + IAS_LEFT_FACE_CM + PV_RIGHT_IAS_MIN_OFFSET_CM - 1e-9,
        `HFrEF RPV[${i}] ostium x=${seg[0]!.toFixed(2)} crossed deep into RA`,
      );
    }

    // 4. Tubular vessel walls (IVC & SVC) emit genuine 3D radial capsule normals, not a constant axis vector
    const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const An = heartAnchors(norm.heart);
    const hpN = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0.35));
    const s = makeSample();
    const mx = 0.5 * (An.ivcA.x + An.ivcB.x);
    const my = 0.5 * (An.ivcA.y + An.ivcB.y);
    const mz = 0.5 * (An.ivcA.z + An.ivcB.z);
    const normals: [number, number, number][] = [];
    for (let dx = -1.2; dx <= 1.2; dx += 0.15) {
      for (let dy = -1.2; dy <= 1.2; dy += 0.15) {
        if (classifyHeart(norm.heart, hpN, mx + dx, my + dy, mz, s) && s.structure === Structure.Ivc && s.tissue === Tissue.VesselWall) {
          normals.push([s.nx, s.ny, s.nz]);
        }
      }
    }
    assert.ok(normals.length >= 6, `Expected IVC wall samples, got ${normals.length}`);
    const maxAbsNx = Math.max(...normals.map((n) => Math.abs(n[0])));
    assert.ok(maxAbsNx > 0.5, `IVC wall must emit radial normals with |nx| > 0.5, got ${maxAbsNx.toFixed(3)}`);
  });
});
