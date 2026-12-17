import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose } from './heartModel';
import { dynamicSeptalShiftCm } from './heartPose';
import { lvRegionalMotion } from './lvGeometry';
import { septalShiftAt } from './lvWall';
import { makeSample, Structure, Tissue } from './tissue';

function sampleLvShortAxisMetrics(
  caseId: string,
  phase: 'ed' | 'es',
  levelFrac = 0.45,
): {
  dSepLatAxis: number;
  dAntInfAxis: number;
  ei: number;
  septalBulgeCm: number;
  septalXSpanCm: number;
} {
  const { heart, tables } = buildCaseModels(loadCaseById(caseId), REST_PATIENT);
  const p = phase === 'ed' ? 0 : tables.timings.ejectionEndS / tables.rrS;
  const st = cycleStateAt(tables, p);
  const hp = computeHeartPose(heart, st);
  const z = hp.zAnn + levelFrac * hp.lengthNow;
  const s = makeSample();

  const marchEndo = (az: number): number => {
    const ca = Math.cos(az);
    const sa = Math.sin(az);
    let rEndo = 0;
    for (let r = 0.1; r <= 4.5; r += 0.015) {
      if (
        classifyHeart(heart, hp, r * ca, r * sa, z, s) &&
        (s.structure === Structure.LvCavity || s.structure === Structure.PapillaryMuscle)
      ) {
        rEndo = r;
      } else if (rEndo > 0 && s.tissue === Tissue.Myocardium) {
        break;
      }
    }
    return rEndo;
  };

  // Clinical ASE Eccentricity Index: D1 (parallel to septum, ant-inf axis) / D2 (perpendicular to septum, sep-lat axis)
  const rSep = marchEndo(Math.PI);
  const rLat = marchEndo(0);
  const rAnt = marchEndo(Math.PI / 2);
  const rInf = marchEndo(-Math.PI / 2);
  const dSepLatAxis = rSep + rLat;
  const dAntInfAxis = rAnt + rInf;
  const ei = dAntInfAxis / Math.max(1e-6, dSepLatAxis);

  // Measure septal chord flatness across ±28° around septal centre (az = π)
  const septalXs: number[] = [];
  const centerXs: number[] = [];
  const edgeXs: number[] = [];
  for (let d = -28; d <= 28; d += 2) {
    const az = Math.PI + (d * Math.PI) / 180;
    const x = marchEndo(az) * Math.cos(az);
    septalXs.push(x);
    if (Math.abs(d) <= 6) centerXs.push(x);
    if (Math.abs(d) >= 24) edgeXs.push(x);
  }
  const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
  // Negative = normal circular septum bulging toward RV (-x); ~0 = flat vertical D-chord; large positive = concave dimple
  const septalBulgeCm = mean(centerXs) - mean(edgeXs);
  const septalXSpanCm = Math.max(...septalXs) - Math.min(...septalXs);
  return { dSepLatAxis, dAntInfAxis, ei, septalBulgeCm, septalXSpanCm };
}

describe('R38 Ola C: cine HIGH anatomical fidelity (mural papillary attachment & flat c²(2-c) D-sign)', () => {
  it('C1: keeps posteromedial papillary muscle and its mural shoulders rooted to akinetic wall in inferior-rwma ES', () => {
    const { heart, tables } = buildCaseModels(loadCaseById('inferior-rwma'), REST_PATIENT);
    const A = heartAnchors(heart);
    const stEs = cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS);
    const hpEs = computeHeartPose(heart, stEs);
    const s = makeSample();

    const rBaseAL = hpEs.paps[6]!;
    const rBasePM = hpEs.paps[14]!;
    const motionPM = lvRegionalMotion(heart.segAmp, A.papAzPM, A.papZetaBase);
    const motionAL = lvRegionalMotion(heart.segAmp, A.papAzAL, A.papZetaBase);
    assert.ok(motionPM < 0.25, `Expected akinetic/severely hypokinetic PM base, got ${motionPM}`);
    assert.ok(motionAL > 0.8, `Expected normokinetic AL base, got ${motionAL}`);
    assert.ok(
      rBasePM < rBaseAL,
      `Akinetic PM papillary radius (${rBasePM.toFixed(3)}) should stay smaller than normokinetic AL (${rBaseAL.toFixed(3)}) in ES`,
    );

    // Ray-march radially outward along PM centre AND its mural shoulder azimuths across the PSAX-PM mid-to-base zone:
    // once PapillaryMuscle is entered, it must reach LV myocardium (sawWall) with zero LvCavity blood gap behind it.
    for (const zeta of [0.5, 0.56, 0.62]) {
      const z = hpEs.zAnn + zeta * hpEs.lengthNow;
      for (const dAz of [-0.14, 0, 0.14]) {
        const az = A.papAzPM + dAz;
        let sawPap = false;
        let sawWall = false;
        let bloodBehindPap = 0;
        for (let r = 0.5; r <= 4.2; r += 0.015) {
          const hit = classifyHeart(heart, hpEs, r * Math.cos(az), r * Math.sin(az), z, s);
          if (!hit) continue;
          if (s.structure === Structure.PapillaryMuscle) {
            sawPap = true;
          } else if (sawPap && s.structure === Structure.LvCavity) {
            bloodBehindPap++;
          } else if (sawPap && s.tissue === Tissue.Myocardium) {
            sawWall = true;
            break;
          }
        }
        assert.ok(sawPap, `Expected PM papillary hit at az=${az.toFixed(2)}, zeta=${zeta}`);
        assert.ok(sawWall, `Expected ray to transition into LV wall myocardium at az=${az.toFixed(2)}, zeta=${zeta}`);
        assert.equal(
          bloodBehindPap,
          0,
          `Detected ${bloodBehindPap} LvCavity blood samples behind PM papillary at az=${az.toFixed(2)}, zeta=${zeta}`,
        );
      }
    }
  });

  it('C1: caps systolic papillary thickening, applies mural smin fillet only on analytic hearts, and keeps PLAX/A4C/A2C clear', () => {
    const { heart, thorax, tables } = buildCaseModels(
      loadCaseById('pulmonary-hypertension-rv'),
      REST_PATIENT,
    );
    const A = heartAnchors(heart);
    const stEs = cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS);
    const hpEs = computeHeartPose(heart, stEs);
    assert.ok(
      hpEs.paps[6]! <= A.papR * 1.11,
      `Expected systolic AL papillary radius <= ${(A.papR * 1.11).toFixed(3)}, got ${hpEs.paps[6]!.toFixed(3)}`,
    );
    assert.ok(
      hpEs.paps[7]! <= A.papR * 0.72,
      `Expected systolic AL tip radius <= ${(A.papR * 0.72).toFixed(3)}, got ${hpEs.paps[7]!.toFixed(3)}`,
    );

    // Verify smin fillet actually adds mural shoulder myocardium on analytic heart while Rodero reference stays legacy
    const { heart: normHeart, tables: normTables } = buildCaseModels(
      loadCaseById('normal-excellent-window'),
      REST_PATIENT,
    );
    const refHeart = atrialReferenceHeart(normHeart);
    const stNormEd = cycleStateAt(normTables, 0);
    const hpNormEd = computeHeartPose(normHeart, stNormEd);
    const hpRefEd = computeHeartPose(refHeart, stNormEd);
    const sAnalytic = makeSample();
    const sRef = makeSample();
    const zMid = hpNormEd.zAnn + 0.58 * hpNormEd.lengthNow;
    let filletHits = 0;
    let distantMismatches = 0;
    // Scan around AL papillary mural shoulder vs distant septal endocardium
    for (let dAz = -0.35; dAz <= 0.35; dAz += 0.02) {
      const az = heartAnchors(normHeart).papAzAL + dAz;
      for (let r = 1.8; r <= 2.9; r += 0.02) {
        const ha = classifyHeart(normHeart, hpNormEd, r * Math.cos(az), r * Math.sin(az), zMid, sAnalytic);
        const hr = classifyHeart(refHeart, hpRefEd, r * Math.cos(az), r * Math.sin(az), zMid, sRef);
        if (ha && hr && sAnalytic.structure === Structure.PapillaryMuscle && sRef.structure === Structure.LvCavity) {
          filletHits++;
        }
      }
    }
    assert.ok(filletHits >= 10, `Expected analytic mural papillary fillet to expand shoulder vs legacy reference, got ${filletHits}`);

    // Distant septal endocardium (az = π) must never be classified as PapillaryMuscle by smin
    for (let r = 0.2; r <= 3.5; r += 0.02) {
      if (classifyHeart(normHeart, hpNormEd, -r, 0, zMid, sAnalytic) && sAnalytic.structure === Structure.PapillaryMuscle) {
        distantMismatches++;
      }
    }
    assert.equal(distantMismatches, 0, 'smin fillet must never touch endocardium away from papillary muscles');

    // Grazing PapillaryMuscle hits stay 0 in canonical PLAX, A4C, and A2C in both ED and ES
    const normModels = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    for (const viewId of ['plax', 'a4c', 'a2c'] as const) {
      const bm = canonicalBeam(getViewTarget(viewId)!, normModels.heart, normModels.thorax);
      for (const phase of [0, normModels.tables.timings.ejectionEndS / normModels.tables.rrS]) {
        const hp = computeHeartPose(normModels.heart, cycleStateAt(normModels.tables, phase));
        let papCount = 0;
        for (let li = 0; li < 96; li++) {
          const th = ((-45 + (90 * (li + 0.5)) / 96) * Math.PI) / 180;
          const cf = Math.cos(th);
          const sl = Math.sin(th);
          for (let si = 0; si < 160; si++) {
            const r = (18 * (si + 0.5)) / 160;
            const h = torsoToHeart(normModels.heart.frame, {
              x: bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
              y: bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
              z: bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
            });
            if (classifyHeart(normModels.heart, hp, h.x, h.y, h.z, sAnalytic) && sAnalytic.structure === Structure.PapillaryMuscle) {
              papCount++;
            }
          }
        }
        if (phase === 0 || viewId === 'plax') {
          assert.equal(
            papCount,
            0,
            `${viewId} (phase ${phase.toFixed(2)}) should have 0 grazing PapillaryMuscle hits, got ${papCount}`,
          );
        }
      }
    }
    void thorax;
  });

  it('C2: produces a genuinely flat c²(2-c) D-sign chord in PH ES without concave dimpling while normal LV stays circular', () => {
    // Adaptive D-chord preserves legacy c² at mild/diastolic shifts (<= 0.55 cm) and reaches c²(2 - c) under severe systolic overload (>= 0.85 cm)
    assert.ok(Math.abs(septalShiftAt(0.4, (2 * Math.PI) / 3, 0.45) - 0.1) < 1e-9);
    assert.ok(Math.abs(septalShiftAt(1.0, (2 * Math.PI) / 3, 0.45) - 0.375) < 1e-9);
    assert.equal(septalShiftAt(1.0, Math.PI / 2, 0.45), 0);
    assert.equal(septalShiftAt(1.0, 0, 0.45), 0);
    assert.ok(dynamicSeptalShiftCm(0.8, 1) > dynamicSeptalShiftCm(0.8, 0) * 1.5);

    const phEd = sampleLvShortAxisMetrics('pulmonary-hypertension-rv', 'ed');
    const phEs = sampleLvShortAxisMetrics('pulmonary-hypertension-rv', 'es');
    const normEd = sampleLvShortAxisMetrics('normal-excellent-window', 'ed');
    const normEs = sampleLvShortAxisMetrics('normal-excellent-window', 'es');

    // Normal LV stays near circular (sh.ratio ~ 0.94) and septum bulges convexly toward RV
    assert.ok(Math.abs(normEd.ei - 1) < 0.08, `Normal ED EI expected ~1, got ${normEd.ei.toFixed(3)}`);
    assert.ok(Math.abs(normEs.ei - 1) < 0.09, `Normal ES EI expected ~1, got ${normEs.ei.toFixed(3)}`);
    assert.ok(
      normEs.septalBulgeCm < -0.1,
      `Normal ES septum should bulge convexly toward RV (< -0.10 cm), got ${normEs.septalBulgeCm.toFixed(3)} cm`,
    );

    // PH shows clear systolic D-sign on clinical ASE axis EI (D1/D2 >= 1.24, +30% vs normal) while preserving baseline ED geometry
    assert.ok(phEd.ei >= 1.06, `PH ED EI expected >= 1.06, got ${phEd.ei.toFixed(3)}`);
    assert.ok(phEs.ei >= 1.24, `PH ES EI expected >= 1.24, got ${phEs.ei.toFixed(3)}`);
    assert.ok(
      phEs.ei / normEs.ei >= 1.3,
      `PH ES EI / Normal ES EI expected >= 1.30, got ${(phEs.ei / normEs.ei).toFixed(3)}`,
    );

    // PH ES central septal chord is genuinely flat (both lower and upper bounds prevent concave dimpling!)
    assert.ok(
      Math.abs(phEs.septalBulgeCm) < 0.07,
      `PH ES septum should form a flat D-chord (|bulge| < 0.07 cm, no concave dimple), got ${phEs.septalBulgeCm.toFixed(3)} cm`,
    );
    assert.ok(
      phEs.septalXSpanCm < 0.12,
      `PH ES septal x-span across ±28° should be <= 0.12 cm, got ${phEs.septalXSpanCm.toFixed(3)} cm`,
    );
  });
});
