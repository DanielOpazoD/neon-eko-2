import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { add, scale } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { atrialReferenceHeart } from './anchors';
import { anchorsCached, classifyHeart, computeHeartPose } from './heartModel';
import { ROOT_EXCURSION, torsoToHeart } from './heartFrame';
import { PV_COURSE, PV_RIGHT_SUP_X_ANALYTIC, pulmonaryVeinCourseX, pulmonaryVeinCourseY } from './pulmonaryVeins';
import { rvFloorZ, rvRadii } from './rv';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure, Tissue } from './tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R65 · Atrial septal/outer-pole continuity, smooth SVC, and PSAX-AV AD–VD / RVOT homogeneity', () => {
  it('keeps RSPV clear of SVC in analytic hearts while preserving A4C visibility, Rodero CT, and severe-effusion courses', () => {
    assert.equal(pulmonaryVeinCourseX(0, false, 0), PV_RIGHT_SUP_X_ANALYTIC);
    assert.equal(pulmonaryVeinCourseX(0, true, 0), PV_COURSE[0]);
    assert.equal(pulmonaryVeinCourseX(0, false, 0.6), PV_COURSE[0]);
    assert.equal(pulmonaryVeinCourseY(0, false, 0), PV_COURSE[1]);

    // In normal A4C ES & Subcostal-4C ES, RSPV must not collide with or carve a bite out of SVC
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hpEs = computeHeartPose(heart, cycleStateAt(tables, 0.36));
    const clsEs = sceneClassifier({ heart, thorax, heartPose: hpEs });
    const q = makeSample();
    const q2 = makeSample();

    for (const viewId of ['a4c', 'subcostal-4c'] as const) {
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
        1,
      );
      let svcPts = 0;
      let svcTouchesPv = 0;
      const dStart = viewId === 'a4c' ? 12.0 : 8.5;
      const dEnd = viewId === 'a4c' ? 16.0 : 14.5;
      for (let d = dStart; d <= dEnd; d += 0.16) {
        for (let lat = -5.5; lat <= 1.0; lat += 0.16) {
          const p = add(bm.origin, add(scale(bm.forward, d), scale(bm.lateral, lat)));
          clsEs(p.x, p.y, p.z, q);
          if (q.structure !== Structure.Svc) continue;
          svcPts++;
          for (const [dd, dl] of [[-0.16, 0], [0.16, 0], [0, -0.16], [0, 0.16]]) {
            const p2 = add(bm.origin, add(scale(bm.forward, d + dd!), scale(bm.lateral, lat + dl!)));
            clsEs(p2.x, p2.y, p2.z, q2);
            if (q2.structure === Structure.PulmonaryVein) svcTouchesPv++;
          }
        }
      }
      assert.ok(svcPts >= 15, `${viewId} ES must show a clean SVC confluence (got ${svcPts} pts)`);
      assert.equal(svcTouchesPv, 0, `${viewId} ES SVC must not collide with RSPV (got ${svcTouchesPv} contacts)`);
    }
  });

  it('defines a crisp septal RA border with zero outer-pole lung wedge and C0-continuous atrial SDF across x=la.x and rootT=2', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const A = anchorsCached(heart);
    const q = makeSample();
    const q2 = makeSample();

    // User-reported A5C 5-chamber plane (126.5° apical tilt) at both ED and ES
    const a5cCtrl = {
      u: 9.451883121036532,
      v: -5.362581623887492,
      rotationDeg: 126.5,
      tiltDeg: 32.25,
      rockDeg: -16.5,
      pressure: 0.6,
    };
    const bmA5c = beamFrameFromPose(poseFromControl(thorax, a5cCtrl), 1);

    for (const phase of [0.0, 0.36]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const cls = sceneClassifier({ heart, thorax, heartPose: hp });
      let strayRaRightOfIas = 0;
      let outerPoleLungBetweenAtria = 0;
      let iasCount = 0;

      for (let d = 12.1; d <= 13.7; d += 0.18) {
        let sawIasOrRa = false;
        let sawLungAfterRa = false;
        for (let lat = -4.2; lat <= 2.4; lat += 0.14) {
          const pT = add(bmA5c.origin, add(scale(bmA5c.forward, d), scale(bmA5c.lateral, lat)));
          cls(pT.x, pT.y, pT.z, q);
          const pH = torsoToHeart(heart.frame, pT);
          const x = pH.x - hp.swingX;
          if (q.structure === Structure.InteratrialSeptum) {
            iasCount++;
            sawIasOrRa = true;
          } else if (q.structure === Structure.RaCavity) {
            sawIasOrRa = true;
            if (x > A.iasX + 0.05 && pH.z < A.avCenter.z - 0.1) strayRaRightOfIas++;
          } else if (q.structure === Structure.Lung && sawIasOrRa) {
            sawLungAfterRa = true;
          } else if (
            (q.structure === Structure.LaCavity || q.structure === Structure.AorticRoot) &&
            sawLungAfterRa
          ) {
            outerPoleLungBetweenAtria++;
            sawLungAfterRa = false;
          }
        }
      }
      // With physiological thin muscular IAS (0.28 cm, no hanging tail past RA), the 0.18×0.14 cm A5C grid hits ~10–14 IAS samples.
      assert.ok(iasCount >= 9, `A5C phase=${phase} must show a continuous well-defined IAS (got ${iasCount})`);
      assert.equal(
        strayRaRightOfIas,
        0,
        `A5C phase=${phase} must not protrude a stray RA thumb right of IAS (got ${strayRaRightOfIas})`,
      );
      assert.equal(
        outerPoleLungBetweenAtria,
        0,
        `A5C phase=${phase} must have zero Lung gap between AD and AI at the outer pole (got ${outerPoleLungBetweenAtria})`,
      );
    }

    // Continuity across x = la.x at ED (zero SDF step from localized retro-aortic boFlat)
    const hpEd = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    const eps = 1e-3;
    for (let y = A.laCenter.y - 1.5; y <= A.laCenter.y + 1.5; y += 0.3) {
      for (let z = A.laCenter.z - 1.4; z <= A.laCenter.z + 1.0; z += 0.3) {
        const hitL = classifyHeart(heart, hpEd, A.laCenter.x - eps + hpEd.swingX, y, z, q);
        const hitR = classifyHeart(heart, hpEd, A.laCenter.x + eps + hpEd.swingX, y, z, q2);
        if (hitL && hitR && q.structure === Structure.LaCavity && q2.structure === Structure.LaCavity) {
          assert.ok(
            Math.abs(q.sdf - q2.sdf) < 0.02,
            `LA SDF jump across x=la.x at (${y.toFixed(2)}, ${z.toFixed(2)}): ${q.sdf.toFixed(4)} vs ${q2.sdf.toFixed(4)}`,
          );
        }
      }
    }

    // Continuity across the sinotubular plane t = ROOT_TUBE_END_T (2.0 cm) in superior RA (no rootT sentinel cliff)
    const hpEs = computeHeartPose(heart, cycleStateAt(tables, 0.36));
    const zr = hpEs.zAnn * ROOT_EXCURSION;
    for (let dx = -2.8; dx <= -1.2; dx += 0.4) {
      for (let dy = -1.6; dy <= -0.4; dy += 0.4) {
        const pBelow = {
          x: A.avCenter.x + A.avAxis.x * 1.99 + dx,
          y: A.avCenter.y + A.avAxis.y * 1.99 + dy,
          z: A.avCenter.z + zr + A.avAxis.z * 1.99,
        };
        const pAbove = {
          x: A.avCenter.x + A.avAxis.x * 2.01 + dx,
          y: A.avCenter.y + A.avAxis.y * 2.01 + dy,
          z: A.avCenter.z + zr + A.avAxis.z * 2.01,
        };
        const h1 = classifyHeart(heart, hpEs, pBelow.x + hpEs.swingX, pBelow.y, pBelow.z, q);
        const h2 = classifyHeart(heart, hpEs, pAbove.x + hpEs.swingX, pAbove.y, pAbove.z, q2);
        if (h1 && h2 && q.structure === Structure.RaCavity && q2.structure === Structure.RaCavity) {
          assert.ok(
            Math.abs(q.sdf - q2.sdf) < 0.05,
            `RA SDF jump across t=2.0 plane: ${q.sdf.toFixed(4)} vs ${q2.sdf.toFixed(4)}`,
          );
        }
      }
    }

    // A4C ES: medial/septal AD and AI roofs stay flush at the outer atrial pole
    const bmA4c = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('a4c')!, heart, thorax)),
      1,
    );
    const clsEs = sceneClassifier({ heart, thorax, heartPose: hpEs });
    let maxRaSeptDepth = 0;
    let maxLaSeptDepth = 0;
    for (let d = 11.0; d <= 15.0; d += 0.12) {
      for (let lat = -4.2; lat <= 1.2; lat += 0.12) {
        const pT = add(bmA4c.origin, add(scale(bmA4c.forward, d), scale(bmA4c.lateral, lat)));
        clsEs(pT.x, pT.y, pT.z, q);
        if (q.structure === Structure.RaCavity && d > maxRaSeptDepth) maxRaSeptDepth = d;
        if (q.structure === Structure.LaCavity && d > maxLaSeptDepth) maxLaSeptDepth = d;
      }
    }
    assert.ok(maxRaSeptDepth > 13.5 && maxLaSeptDepth > 13.5, `A4C ES must sample both atria (RA=${maxRaSeptDepth.toFixed(2)}, LA=${maxLaSeptDepth.toFixed(2)})`);
    assert.ok(
      Math.abs(maxRaSeptDepth - maxLaSeptDepth) < 0.8,
      `A4C ES septal AD/AI outer pole step ${Math.abs(maxRaSeptDepth - maxLaSeptDepth).toFixed(2)} cm (RA=${maxRaSeptDepth.toFixed(2)}, LA=${maxLaSeptDepth.toFixed(2)}) must stay < 0.8 cm`,
    );

    // Posterior RaWall in PSAX-AV ES must stay thin (<= 0.45 cm) and never breach pericardium into Lung/Effusion
    for (const cid of [
      'normal-excellent-window',
      'pulmonary-hypertension-rv',
      'mitral-stenosis-severe',
      'pericardial-effusion-tamponade',
    ] as const) {
      const mCase = buildCaseModels(loadCaseById(cid), REST_PATIENT);
      const hpCase = computeHeartPose(mCase.heart, cycleStateAt(mCase.tables, 0.36));
      const clsCase = sceneClassifier({ heart: mCase.heart, thorax: mCase.thorax, heartPose: hpCase });
      const bmCase = beamFrameFromPose(
        poseFromControl(mCase.thorax, canonicalControl(getViewTarget('psax-av')!, mCase.heart, mCase.thorax)),
        1,
      );
      let breach = 0;
      let maxPostRaWallCm = 0;
      // Scan rays crossing the posterior RA wall (d >= 9.5 cm) behind RaCavity
      for (let lat = -4.2; lat <= -1.6; lat += 0.2) {
        let sawRaCav = false;
        let runCm = 0;
        let prevStruct = -1;
        for (let d = 7.5; d <= 13.5; d += 0.08) {
          const pT = add(bmCase.origin, add(scale(bmCase.forward, d), scale(bmCase.lateral, lat)));
          clsCase(pT.x, pT.y, pT.z, q);
          if (q.structure === Structure.RaCavity) sawRaCav = true;
          if (q.structure === Structure.RaWall) {
            if (sawRaCav && d >= 9.5) runCm += 0.08;
            if (prevStruct === Structure.Lung || prevStruct === Structure.PericardialEffusion) breach++;
          } else {
            if (prevStruct === Structure.RaWall) {
              // Exclude tangential medial-septal grazes that enter InteratrialSeptum directly (0.4 mm perpendicular).
              if (q.structure !== Structure.InteratrialSeptum && runCm > maxPostRaWallCm) maxPostRaWallCm = runCm;
              if (q.structure === Structure.Lung || q.structure === Structure.PericardialEffusion) breach++;
            }
            runCm = 0;
          }
          prevStruct = q.structure;
        }
      }
      assert.equal(breach, 0, `${cid} PSAX-AV ES posterior RaWall must not touch Lung or PericardialEffusion directly (got ${breach})`);
      assert.ok(maxPostRaWallCm <= 0.5, `${cid} PSAX-AV ES posterior RaWall run too thick (${maxPostRaWallCm.toFixed(2)} cm)`);
    }
  });

  it('maintains smooth groove-tapered basal RV/RVOT contraction with zero systolic outward bulge and continuous PSAX-AV ES chambers', () => {
    // 1. Groove continuity & zero systolic outward bulging across ALL clinical cases
    const rEd = new Float64Array(4);
    const rEs = new Float64Array(4);
    for (const { id } of listCases()) {
      const def = loadCaseById(id);
      const { heart, tables } = buildCaseModels(def, REST_PATIENT);
      const A = anchorsCached(heart);
      const hpEd = computeHeartPose(heart, cycleStateAt(tables, 0.0));
      const hpEs = computeHeartPose(heart, cycleStateAt(tables, 0.36));
      for (const z of [0.2, 0.4, 0.6, 1.0]) {
        // Continuity as u -> 0+ (must vanish cleanly toward 0, never jump discontinuously)
        rvRadii(heart, A, hpEs.prof, hpEs.thickK, hpEs.zAnn, hpEs.lengthNow, hpEs.tvZ, hpEs.state.contraction, hpEs.septalShiftCm, hpEs.rvCollapse, A.rvAzA + 1e-4, z, rEs, hpEs.rvRadialTvZ);
        assert.ok(rEs[3]! < 0.05, `${id} z=${z}: anterior groove t(u=1e-4) must vanish smoothly, got ${rEs[3]!.toFixed(3)}`);
        for (const u of [0.02, 0.08, 0.15, 0.25, 0.4, 0.6]) {
          const az = A.rvAzA + u * (A.rvAzP - A.rvAzA);
          rvRadii(heart, A, hpEd.prof, hpEd.thickK, hpEd.zAnn, hpEd.lengthNow, hpEd.tvZ, hpEd.state.contraction, hpEd.septalShiftCm, hpEd.rvCollapse, az, z, rEd, hpEd.rvRadialTvZ);
          rvRadii(heart, A, hpEs.prof, hpEs.thickK, hpEs.zAnn, hpEs.lengthNow, hpEs.tvZ, hpEs.state.contraction, hpEs.septalShiftCm, hpEs.rvCollapse, az, z, rEs, hpEs.rvRadialTvZ);
          assert.ok(
            rEs[2]! <= rEd[2]! + 0.01,
            `${id} z=${z} u=${u}: paradoxical systolic outward bulge rEs=${rEs[2]!.toFixed(2)} > rEd=${rEd[2]!.toFixed(2)}`,
          );
        }
      }
    }

    // 2. Normal canonical PSAX-AV ES keeps smooth basal RV excursion & all major great-vessel structures
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const A = anchorsCached(heart);
    const hpEd = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    const hpEs = computeHeartPose(heart, cycleStateAt(tables, 0.36));
    const clsEs = sceneClassifier({ heart, thorax, heartPose: hpEs });
    const bmPsax = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('psax-av')!, heart, thorax)),
      1,
    );
    const q = makeSample();

    for (const u of [0.25, 0.35, 0.45, 0.55]) {
      const az = A.rvAzA + u * (A.rvAzP - A.rvAzA);
      rvRadii(heart, A, hpEd.prof, hpEd.thickK, hpEd.zAnn, hpEd.lengthNow, hpEd.tvZ, hpEd.state.contraction, hpEd.septalShiftCm, hpEd.rvCollapse, az, 0.6, rEd, hpEd.rvRadialTvZ);
      rvRadii(heart, A, hpEs.prof, hpEs.thickK, hpEs.zAnn, hpEs.lengthNow, hpEs.tvZ, hpEs.state.contraction, hpEs.septalShiftCm, hpEs.rvCollapse, az, 0.6, rEs, hpEs.rvRadialTvZ);
      const delta = rEd[2]! - rEs[2]!;
      assert.ok(
        delta > 0.4 && delta < 1.35,
        `Basal PSAX-AV RV u=${u} systolic radial excursion ${delta.toFixed(2)} cm must stay smooth in (0.4, 1.35) cm`,
      );
      assert.ok(
        rEs[2]! >= 4.45,
        `Basal PSAX-AV RV u=${u} ES outer radius ${rEs[2]!.toFixed(2)} cm must stay >= 4.45 cm`,
      );
    }

    let rvAndRvotEs = 0;
    let raEs = 0;
    let laEs = 0;
    let paEs = 0;
    let iasEs = 0;
    for (let d = 3.2; d <= 11.6; d += 0.25) {
      for (let lat = -5.4; lat <= 5.4; lat += 0.2) {
        const pT = add(bmPsax.origin, add(scale(bmPsax.forward, d), scale(bmPsax.lateral, lat)));
        clsEs(pT.x, pT.y, pT.z, q);
        if (q.structure === Structure.RvCavity || q.structure === Structure.Rvot) rvAndRvotEs++;
        else if (q.structure === Structure.RaCavity) raEs++;
        else if (q.structure === Structure.LaCavity) laEs++;
        else if (q.structure === Structure.PulmonaryArtery && q.tissue === Tissue.Blood) paEs++;
        else if (q.structure === Structure.InteratrialSeptum) iasEs++;
      }
    }
    assert.ok(rvAndRvotEs >= 85, `Canonical PSAX-AV ES must retain a continuous RV+RVOT lumen (got ${rvAndRvotEs})`);
    // With physiological thin muscular IAS (0.28 cm, no floating posterior tail), the 0.25×0.20 cm PSAX-AV ES grid hits ~10 IAS samples.
    assert.ok(raEs >= 120 && laEs >= 100 && paEs >= 120 && iasEs >= 8, `PSAX-AV ES structures incomplete: RA=${raEs} LA=${laEs} PA=${paEs} IAS=${iasEs}`);

    // 3. rvFloorZ keeps exact u=0.20..0.60 ramp & Rodero CT reference heart stays completely unaffected
    assert.ok(Math.abs(rvFloorZ(0.7, 2.0, 0.64, 0.6, 0) - 2.7) < 1e-12);
    assert.ok(Math.abs(rvFloorZ(0.7, 2.0, 0.64, 0.35, 0) - (0.7 + 0.64 + (2.0 - 0.64) * 0.31640625)) < 1e-9);
    const refHeart = atrialReferenceHeart(heart);
    const refA = anchorsCached(refHeart);
    const refEd = computeHeartPose(refHeart, cycleStateAt(tables, 0.0));
    const refEs = computeHeartPose(refHeart, cycleStateAt(tables, 0.36));
    assert.ok(refHeart.atrialVolumeReference === true);
    const refBuf = new Float64Array(4);
    const anBuf = new Float64Array(4);
    rvRadii(refHeart, refA, refEs.prof, refEs.thickK, refEs.zAnn, refEs.lengthNow, refEs.tvZ, refEs.state.contraction, refEs.septalShiftCm, refEs.rvCollapse, refA.rvAzA + 0.3 * (refA.rvAzP - refA.rvAzA), 0.6, refBuf, refEs.rvRadialTvZ);
    rvRadii(heart, A, hpEs.prof, hpEs.thickK, hpEs.zAnn, hpEs.lengthNow, hpEs.tvZ, hpEs.state.contraction, hpEs.septalShiftCm, hpEs.rvCollapse, A.rvAzA + 0.3 * (A.rvAzP - A.rvAzA), 0.6, anBuf, hpEs.rvRadialTvZ);
    assert.ok(Number.isFinite(refBuf[2]!) && anBuf[2]! > refBuf[2]! + 0.1 && refEd.tvZ < 0.05);
  });
});
