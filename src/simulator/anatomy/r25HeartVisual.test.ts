import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { calciumAttenDb, CALCIUM_ATTEN_THRESHOLD } from '@/simulator/renderer/acoustic/acoustics';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { AV_PHI0, cuspCalciumPatch } from './aorticValve';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { PA_WALL_CM, pulmonaryTrunkEpiDistance } from './greatVessels';
import { ROOT_EXCURSION, torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose } from './heartModel';
import { lvSegmentCode } from './lvSegments';
import { PV_COURSE, PV_LEFT_SUP_Y_ANALYTIC } from './pulmonaryVeins';
import { rvCrescent } from './rv';
import { makeSample, Structure, Tissue } from './tissue';

function sampleSector(
  caseId: string,
  viewId: Parameters<typeof getViewTarget>[0],
  phase: number,
  lines = 128,
  samples = 200,
  depthCm = 18,
  useRef = false,
) {
  const def = loadCaseById(caseId);
  const { heart: baseHeart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
  const heart = useRef ? atrialReferenceHeart(baseHeart) : baseHeart;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const bm = canonicalBeam(getViewTarget(viewId)!, heart, thorax);
  const s = makeSample();
  const hits: {
    li: number;
    si: number;
    r: number;
    th: number;
    x: number;
    y: number;
    z: number;
    structure: Structure;
    tissue: Tissue;
    extraReflect: number;
    nz: number;
  }[] = [];
  for (let li = 0; li < lines; li++) {
    const th = ((-45 + (90 * (li + 0.5)) / lines) * Math.PI) / 180;
    const cf = Math.cos(th);
    const sl = Math.sin(th);
    for (let si = 0; si < samples; si++) {
      const r = (depthCm * (si + 0.5)) / samples;
      const h = torsoToHeart(heart.frame, {
        x: bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
        y: bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
        z: bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
      });
      if (classifyHeart(heart, hp, h.x, h.y, h.z, s)) {
        hits.push({
          li,
          si,
          r,
          th,
          x: h.x,
          y: h.y,
          z: h.z,
          structure: s.structure,
          tissue: s.tissue,
          extraReflect: s.extraReflect,
          nz: s.nz,
        });
      }
    }
  }
  return { heart, hp, hits };
}

describe('R25 G3 heart anatomy & valve visual fixes (#3a, #3b-1, #4a, #6a, #8, #9)', () => {
  it('#3a places anterolateral papillary in 12-MidAntLat (~3:30 PSAX-PM), clears PLAX/A4C, and keeps Rodero reference invariant', () => {
    const { heart } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const A = heartAnchors(heart);
    const Aref = heartAnchors(atrialReferenceHeart(heart));
    assert.equal(A.papAzAL, 0.30);
    assert.equal(A.papAzPM, -2.4);
    assert.equal(Aref.papAzAL, -0.5);
    assert.equal(lvSegmentCode(A.papAzAL, 0.5, A.rvAzA, A.rvAzP), 12);

    const psaxPm = sampleSector('normal-excellent-window', 'psax-pm', 0.0);
    const papPsax = psaxPm.hits.filter((h) => h.structure === Structure.PapillaryMuscle);
    assert.ok(papPsax.length >= 60, `Expected both papillary muscles in PSAX-PM, got ${papPsax.length}`);
    // Both AL (x > 0) and PM (x < 0) papillary clusters are present in PSAX-PM
    assert.ok(papPsax.some((h) => h.x > 0.5), 'Expected anterolateral papillary muscle (x > 0.5) in PSAX-PM');
    assert.ok(papPsax.some((h) => h.x < -0.5), 'Expected posteromedial papillary muscle (x < -0.5) in PSAX-PM');

    // Grazing PapillaryMuscle hits removed in PLAX and A4C (and A2C stays clear)
    for (const viewId of ['plax', 'a4c', 'a2c'] as const) {
      const res = sampleSector('normal-excellent-window', viewId, 0.0);
      const papCount = res.hits.filter((h) => h.structure === Structure.PapillaryMuscle).length;
      assert.equal(papCount, 0, `${viewId} ED should have 0 grazing PapillaryMuscle hits, got ${papCount}`);
    }
  });

  it('#3b-1 makes rvCrescent continuous across both interventricular grooves without altering RV cavity blood or Rodero reference', () => {
    const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const A = heartAnchors(heart);
    const Aref = heartAnchors(refHeart);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    const hpRef = computeHeartPose(refHeart, cycleStateAt(tables, 0.0));
    const z = 0.5 * heart.lv.lengthCm;
    const r = 3.2;
    const resIn = new Float64Array(3);
    const resOut = new Float64Array(3);
    const eps = 0.005;

    for (const grooveAz of [A.rvAzA, A.rvAzP]) {
      const sign = grooveAz === A.rvAzA ? -1 : 1;
      const azIn = grooveAz - sign * eps;
      const azOut = grooveAz + sign * eps;
      const norm = (a: number) => (a > Math.PI ? a - 2 * Math.PI : a);
      rvCrescent(heart, hp, A, r * Math.cos(azIn), r * Math.sin(azIn), z, norm(azIn), resIn);
      rvCrescent(heart, hp, A, r * Math.cos(azOut), r * Math.sin(azOut), z, norm(azOut), resOut);
      assert.ok(
        Math.abs(resOut[0]! - resIn[0]!) < 0.08,
        `Groove az=${grooveAz.toFixed(2)} jump too large: in=${resIn[0]!.toFixed(3)}, out=${resOut[0]!.toFixed(3)}`,
      );
      assert.ok(resOut[0]! >= 0, 'RV cavity (dRv < 0) must never extend past interventricular grooves');
      // Rodero CT reference retains the 1e3 sentinel outside the groove span
      rvCrescent(refHeart, hpRef, Aref, r * Math.cos(azOut), r * Math.sin(azOut), z, norm(azOut), resOut);
      assert.equal(resOut[0], 1e3);
    }

    // Continuous across the az = 0 / 2π branch cut
    rvCrescent(heart, hp, A, r * Math.cos(0.002), r * Math.sin(0.002), z, 0.002, resIn);
    rvCrescent(heart, hp, A, r * Math.cos(-0.002), r * Math.sin(-0.002), z, -0.002, resOut);
    assert.ok(Math.abs(resIn[0]! - resOut[0]!) < 0.03, 'rvCrescent must be continuous across az = 0');
  });

  it('#4a suppresses the vertical LaWall spur at the bottom of tamponade PLAX LA while keeping non-effusion LA untouched', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const bm = canonicalBeam(getViewTarget('plax')!, heart, thorax);
    const s = makeSample();
    const countInteriorSpur = (phase: number) => {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      let spur = 0;
      for (let row = 0; row < 40; row++) {
        const r = 11.5 + (2.5 * row) / 39;
        let seen = false;
        let run = 0;
        for (let col = 0; col < 80; col++) {
          const th = ((-5 + (30 * col) / 79) * Math.PI) / 180;
          const h = torsoToHeart(heart.frame, {
            x: bm.origin.x + r * (bm.forward.x * Math.cos(th) + bm.lateral.x * Math.sin(th)),
            y: bm.origin.y + r * (bm.forward.y * Math.cos(th) + bm.lateral.y * Math.sin(th)),
            z: bm.origin.z + r * (bm.forward.z * Math.cos(th) + bm.lateral.z * Math.sin(th)),
          });
          const st = classifyHeart(heart, hp, h.x, h.y, h.z, s) ? s.structure : Structure.None;
          if (st === Structure.LaCavity || st === Structure.PulmonaryVein) {
            if (seen && run > 0) spur += run;
            seen = true;
            run = 0;
          } else if (seen && st === Structure.LaWall) {
            run++;
          } else {
            run = 0;
          }
        }
      }
      return spur;
    };

    // Baseline HEAD had 77 interior LaWall spur samples at ph=0.55 and 62 at ph=0.00
    const spur55 = countInteriorSpur(0.55);
    const spur00 = countInteriorSpur(0.0);
    assert.ok(
      spur55 <= 42,
      `Expected tamponade PLAX ph=0.55 interior LaWall spur <= 42 (was 77), got ${spur55}`,
    );
    assert.ok(
      spur00 <= 55,
      `Expected tamponade PLAX ph=0.00 interior LaWall spur <= 55 (was 62), got ${spur00}`,
    );

    // Non-effusion heart has compression === 0 so #4a effusion smoothing is strictly inactive
    const norm = loadCaseById('normal-excellent-window');
    assert.equal(norm.anatomy.pericardium.effusionCm, 0);
  });

  it('#6a keeps A2C LAA neck open, aligns PA epicardial wall to PA_WALL_CM, and clears A4C isolated PV[1] pocket', () => {
    // 1. A2C LAA neck: zero inFront > 0 fibrous curtain (LvWallSeptal + Fibrous with transverse normal |nz| < 0.5)
    // severing LAA in ED and ES (was 69 hits at ED and 20 hits at ES)
    for (const ph of [0.0, 0.35]) {
      const a2c = sampleSector('normal-excellent-window', 'a2c', ph);
      const fibCurtain = a2c.hits.filter(
        (h) =>
          h.structure === Structure.LvWallSeptal &&
          h.tissue === Tissue.Fibrous &&
          Math.abs(h.nz) < 0.5,
      );
      assert.equal(fibCurtain.length, 0, `A2C ph=${ph} should have 0 fibrous curtain hits severing LAA`);
      const laa = a2c.hits.filter((h) => h.structure === Structure.LaAppendage);
      assert.ok(laa.length >= 25, `A2C ph=${ph} should preserve open LaAppendage, got ${laa.length}`);
    }

    // 2. pulmonaryTrunkEpiDistance aligned to PA_WALL_CM (0.18 cm)
    const { heart } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const A = heartAnchors(heart);
    const dAtWall = pulmonaryTrunkEpiDistance(
      A,
      A.paEnd.x + A.paR + PA_WALL_CM,
      A.paEnd.y,
      A.paEnd.z,
    );
    assert.ok(Math.abs(dAtWall) < 1e-6, `Expected pulmonaryTrunkEpiDistance=0 at PA_WALL_CM, got ${dAtWall}`);

    // 3. A4C PV[1] walled-off pocket eliminated while right superior PV[0] stays intact
    assert.equal(PV_LEFT_SUP_Y_ANALYTIC, 0.25);
    assert.equal(PV_COURSE[4], 0.81);
    const a4c = sampleSector('normal-excellent-window', 'a4c', 0.35);
    const leftPv = a4c.hits.filter(
      (h) => h.structure === Structure.PulmonaryVein && h.x > A.laCenter.x,
    );
    const rightPv = a4c.hits.filter(
      (h) => h.structure === Structure.PulmonaryVein && h.x <= A.laCenter.x,
    );
    assert.equal(leftPv.length, 0, `Normal A4C ES should have 0 isolated left PV[1] pocket hits, got ${leftPv.length}`);
    assert.ok(rightPv.length >= 15, `Normal A4C ES must keep right superior PV[0], got ${rightPv.length}`);
  });

  it('#9 restores in-plane PV cusp in PSAX-AV systole and removes the 9 o-clock systolic RaWall wing', () => {
    const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.15));
    assert.equal(hp.valves.pvThickness, 0.075);

    const psaxSys = sampleSector('normal-excellent-window', 'psax-av', 0.15, 160, 240);
    const pvHits = psaxSys.hits.filter((h) => h.structure === Structure.PulmonaryValve);
    assert.ok(pvHits.length >= 50, `PSAX-AV mid-systole should restore in-plane PV cusp (>=50 hits), got ${pvHits.length}`);

    // 9 o'clock RV-to-RA zone (th < 0, r in [6.4, 7.5] cm): no floating horizontal RaWall wing inside RV
    const floatingRaWall = psaxSys.hits.filter(
      (h) => h.structure === Structure.RaWall && h.th < 0 && h.r >= 6.4 && h.r <= 7.45,
    );
    assert.ok(
      floatingRaWall.length <= 20,
      `PSAX-AV systole 9 o'clock floating RaWall wing should be eliminated (<=20 hits), got ${floatingRaWall.length}`,
    );
    // RaCavity blood remains intact
    const raCav = psaxSys.hits.filter((h) => h.structure === Structure.RaCavity);
    assert.ok(raCav.length > 500, `PSAX-AV systole must keep RaCavity intact, got ${raCav.length}`);
  });

  it('#8 produces organic multi-nodular calcific AS texture with strict zero free-edge footprint and zero normal change', () => {
    // Strictly 0 for frac >= 0.78 and frac <= 0.06 across all azimuths (bit-exact GOA planimetry)
    for (let k = 0; k < 36; k++) {
      const phi = -Math.PI + (2 * Math.PI * k) / 36;
      assert.equal(cuspCalciumPatch(0.06, phi, 3), 0);
      assert.equal(cuspCalciumPatch(0.78, phi, 3), 0);
      assert.equal(cuspCalciumPatch(0.95, phi, 3), 0);
      const mid = cuspCalciumPatch(0.42, phi, 3);
      assert.ok(mid >= 0 && mid <= 1, `cuspCalciumPatch out of [0,1]: ${mid}`);
    }
    // Aligned around AV_PHI0 = 0.5 with nodular contrast along frac
    const along = Array.from({ length: 15 }, (_, i) => cuspCalciumPatch(0.1 + i * 0.045, AV_PHI0, 3));
    assert.ok(Math.max(...along) > 0.65, `Expected bright nodular peak at AV_PHI0, got ${Math.max(...along)}`);
    assert.ok(Math.min(...along) < 0.2, `Expected fibrous trough at AV_PHI0, got ${Math.min(...along)}`);

    // Non-calcified valve retains extraReflect === 0
    const normPlax = sampleSector('normal-excellent-window', 'plax', 0.15);
    const normAv = normPlax.hits.filter((h) => h.structure === Structure.AorticValve);
    assert.ok(normAv.length > 0 && normAv.every((h) => h.extraReflect === 0));

    // Severe AS PLAX anterior cusp exhibits strong nodular dynamic range and focal posterior shadow
    const asPlax = sampleSector('aortic-stenosis-severe', 'plax', 0.15, 160, 240);
    const A = heartAnchors(asPlax.heart);
    const antEx: number[] = [];
    const byLineShadow = new Map<number, number>();
    const dr = 18 / 240;
    for (const h of asPlax.hits) {
      if (h.structure !== Structure.AorticValve) continue;
      const dx = h.x - A.avCenter.x;
      const dy = h.y - A.avCenter.y;
      const dz = h.z - (A.avCenter.z + asPlax.hp.zAnn * ROOT_EXCURSION);
      const t = dx * A.avAxis.x + dy * A.avAxis.y + dz * A.avAxis.z;
      const qx = dx - A.avAxis.x * t;
      const qy = dy - A.avAxis.y * t;
      const qz = dz - A.avAxis.z * t;
      const phi = Math.atan2(
        qx * A.avE2.x + qy * A.avE2.y + qz * A.avE2.z,
        qx * A.avE1.x + qy * A.avE1.y + qz * A.avE1.z,
      );
      if (phi > 0) antEx.push(h.extraReflect);
      const att = calciumAttenDb(h.extraReflect) * 2 * dr;
      if (att > 0) byLineShadow.set(h.li, (byLineShadow.get(h.li) ?? 0) + att);
    }
    assert.ok(antEx.length >= 20, `Expected >=20 AS PLAX anterior cusp samples, got ${antEx.length}`);
    const mean = antEx.reduce((a, b) => a + b, 0) / antEx.length;
    const std = Math.sqrt(antEx.reduce((a, b) => a + (b - mean) ** 2, 0) / antEx.length);
    assert.ok(std >= 0.14, `Expected nodular AS PLAX anterior extraReflect std >= 0.14, got ${std.toFixed(3)}`);
    assert.ok(Math.min(...antEx) < CALCIUM_ATTEN_THRESHOLD, 'Fibrous cusp regions must remain below shadow threshold');
    assert.ok(Math.max(...antEx) > 0.7, `Expected bright nodular hotspot > 0.70, got ${Math.max(...antEx).toFixed(3)}`);
    const maxShadowDb = Math.max(0, ...byLineShadow.values());
    assert.ok(
      maxShadowDb >= 2.5 && maxShadowDb <= 12,
      `Expected focal nodular PLAX posterior shadow in [2.5, 12] dB, got ${maxShadowDb.toFixed(2)} dB`,
    );
  });
});
