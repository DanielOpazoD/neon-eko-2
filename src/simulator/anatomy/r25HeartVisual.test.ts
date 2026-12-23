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
import { PV_COURSE, PV_LEFT_SUP_Y_ANALYTIC, pulmonaryVeinCourseY, pulmonaryVeinSegment } from './pulmonaryVeins';
import { atrialScale } from './classify/atria';
import { buildFlowParams, sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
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
    assert.equal(A.papAzAL, 0.26);
    assert.equal(A.papAzPM, -2.4);
    assert.equal(A.papR, 0.62);
    assert.equal(Aref.papAzAL, -0.5);
    assert.equal(Aref.papR, 0.55);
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
    const eps = 0.0005;

    for (const grooveAz of [A.rvAzA, A.rvAzP]) {
      const sign = grooveAz === A.rvAzA ? -1 : 1;
      const azIn = grooveAz - sign * eps;
      const azOut = grooveAz + sign * eps;
      const norm = (a: number) => (a > Math.PI ? a - 2 * Math.PI : a);
      rvCrescent(heart, hp, A, r * Math.cos(azIn), r * Math.sin(azIn), z, norm(azIn), resIn);
      rvCrescent(heart, hp, A, r * Math.cos(azOut), r * Math.sin(azOut), z, norm(azOut), resOut);
      assert.ok(
        Math.abs(resOut[0]! - resIn[0]!) < 0.01,
        `Groove az=${grooveAz.toFixed(2)} jump too large: in=${resIn[0]!.toFixed(4)}, out=${resOut[0]!.toFixed(4)}`,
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

  it('#4a eliminates pure interior LaWall spur in tamponade PLAX across diastole & systole while keeping non-effusion LA untouched', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const bm = canonicalBeam(getViewTarget('plax')!, heart, thorax);
    const s = makeSample();
    // Measure pure LaCavity -> LaWall+ -> LaCavity interior spur pixels (both lateral and radial) on the full 160x160 PLAX sector.
    // Prior to R25 I2, tamponade PLAX had 18 lat / 11 rad pure spur pixels at ph=0.00 and 0 lat / 34 rad at ph=0.75.
    const countPureInteriorSpur = (phase: number) => {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const L = 160;
      const S = 160;
      const grid: Structure[][] = Array.from({ length: L }, () => new Array(S).fill(Structure.None));
      for (let li = 0; li < L; li++) {
        const th = ((-45 + (90 * (li + 0.5)) / L) * Math.PI) / 180;
        const cf = Math.cos(th);
        const sl = Math.sin(th);
        for (let si = 0; si < S; si++) {
          const r = (18 * (si + 0.5)) / S;
          const h = torsoToHeart(heart.frame, {
            x: bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
            y: bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
            z: bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
          });
          grid[li]![si] = classifyHeart(heart, hp, h.x, h.y, h.z, s) ? s.structure : Structure.None;
        }
      }
      let latSpur = 0;
      for (let si = 0; si < S; si++) {
        let state = 0;
        let run = 0;
        for (let li = 0; li < L; li++) {
          const st = grid[li]![si]!;
          if (st === Structure.LaCavity) {
            if (state === 2) latSpur += run;
            state = 1;
            run = 0;
          } else if (st === Structure.LaWall) {
            if (state >= 1) {
              state = 2;
              run++;
            }
          } else {
            state = 0;
            run = 0;
          }
        }
      }
      let radSpur = 0;
      for (let li = 0; li < L; li++) {
        let state = 0;
        let run = 0;
        for (let si = 0; si < S; si++) {
          const st = grid[li]![si]!;
          if (st === Structure.LaCavity) {
            if (state === 2) radSpur += run;
            state = 1;
            run = 0;
          } else if (st === Structure.LaWall) {
            if (state >= 1) {
              state = 2;
              run++;
            }
          } else {
            state = 0;
            run = 0;
          }
        }
      }
      return { latSpur, radSpur };
    };

    for (const ph of [0.0, 0.25, 0.55, 0.75]) {
      const { latSpur, radSpur } = countPureInteriorSpur(ph);
      assert.ok(
        latSpur <= 5 && radSpur <= 5,
        `Expected tamponade PLAX ph=${ph.toFixed(2)} pure interior LaWall spur <= 5 (lat & rad), got lat=${latSpur}, rad=${radSpur}`,
      );
    }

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

    // 3. A4C PV[1] walled-off pocket eliminated while right superior PV[0] stays intact, and Doppler flow stays synced
    assert.equal(PV_LEFT_SUP_Y_ANALYTIC, 0.25);
    assert.equal(PV_COURSE[4], 0.81);
    assert.equal(pulmonaryVeinCourseY(1, false, 0), 0.25);
    assert.equal(pulmonaryVeinCourseY(1, true, 0), 0.81);
    assert.equal(pulmonaryVeinCourseY(1, false, 5 / 6), 0.81);
    const a4c = sampleSector('normal-excellent-window', 'a4c', 0.35);
    const leftPv = a4c.hits.filter(
      (h) => h.structure === Structure.PulmonaryVein && h.x > A.laCenter.x,
    );
    const rightPv = a4c.hits.filter(
      (h) => h.structure === Structure.PulmonaryVein && h.x <= A.laCenter.x,
    );
    assert.equal(leftPv.length, 0, `Normal A4C ES should have 0 isolated left PV[1] pocket hits, got ${leftPv.length}`);
    assert.ok(rightPv.length >= 15, `Normal A4C ES must keep right superior PV[0], got ${rightPv.length}`);

    // Drawn LUPV (frac=0.75) carries full centerline systolic venous velocity (B3 geometry<->Doppler sync)
    const normDef = loadCaseById('normal-excellent-window');
    const normModels = buildCaseModels(normDef, REST_PATIENT);
    const normFlow = buildFlowParams(normDef, normModels.heart, normModels.tables, normModels.thorax);
    const phaseSys = 0.2;
    const hpSys = computeHeartPose(
      normModels.heart,
      cycleStateAt(normModels.tables, phaseSys, normFlow.flowPeaks),
    );
    const seg = new Float64Array(6);
    const zTop = A.laCenter.z - A.laR.z;
    const zBottom = hpSys.zAnn + 0.25;
    const bo = atrialScale(hpSys.laBooster, A.laReservoir, hpSys.state.contraction);
    pulmonaryVeinSegment(
      1,
      A.laCenter,
      A.laR,
      bo,
      0.5 * (zTop + zBottom),
      0.5 * (zBottom - zTop),
      seg,
      { nx: A.laPostN.x, ny: A.laPostN.y, nz: A.laPostN.z, d: A.laPostD },
      false,
      0,
    );
    const x75 = seg[0]! + 0.75 * (seg[3]! - seg[0]!);
    const y75 = seg[1]! + 0.75 * (seg[4]! - seg[1]!);
    const z75 = seg[2]! + 0.75 * (seg[5]! - seg[2]!);
    const sp = makeSample();
    assert.ok(classifyHeart(normModels.heart, hpSys, x75 + hpSys.swingX, y75, z75, sp));
    assert.equal(sp.structure, Structure.PulmonaryVein);
    assert.equal(sp.tissue, Tissue.Blood);
    const fs75 = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const fs25 = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(normFlow, normModels.tables, hpSys, phaseSys, x75, y75, z75, fs75, sp.structure);
    sampleFlow(
      normFlow,
      normModels.tables,
      hpSys,
      phaseSys,
      seg[0]! + 0.25 * (seg[3]! - seg[0]!),
      seg[1]! + 0.25 * (seg[4]! - seg[1]!),
      seg[2]! + 0.25 * (seg[5]! - seg[2]!),
      fs25,
      Structure.LaCavity,
    );
    const v75 = Math.hypot(fs75.vx, fs75.vy, fs75.vz);
    const v25 = Math.hypot(fs25.vx, fs25.vy, fs25.vz);
    assert.ok(fs75.present === 1 && v75 > 0.35 && v75 >= 0.95 * v25, `LUPV frac=0.75 velocity mismatch: ${v75.toFixed(3)} vs ${v25.toFixed(3)}`);
  });

  it('#9 restores in-plane PV cusp in PSAX-AV systole and removes the 9 o-clock systolic RaWall wing', () => {
    const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.15));
    assert.equal(hp.valves.pvThickness, 0.075);

    const psaxSys = sampleSector('normal-excellent-window', 'psax-av', 0.15, 160, 240);
    const pvHits = psaxSys.hits.filter((h) => h.structure === Structure.PulmonaryValve);
    assert.ok(pvHits.length >= 50, `PSAX-AV mid-systole should restore in-plane PV cusp (>=50 hits), got ${pvHits.length}`);

    // 9 o'clock RV-to-RA zone (th < 0, r in [6.4, 7.5] cm): no floating horizontal RaWall wing inside RV
    // (baseline with floating wing was >80 hits; remaining ~22 hits are the smooth anterior tricuspid vestibule wall at r=7.30–7.43 cm)
    const floatingRaWall = psaxSys.hits.filter(
      (h) => h.structure === Structure.RaWall && h.th < 0 && h.r >= 6.4 && h.r <= 7.45,
    );
    assert.ok(
      floatingRaWall.length <= 26,
      `PSAX-AV systole 9 o'clock floating RaWall wing should be eliminated (<=26 hits), got ${floatingRaWall.length}`,
    );
    // RaCavity blood remains intact AND watertight (0 sleeve-zone holes across views & cases)
    const raCav = psaxSys.hits.filter((h) => h.structure === Structure.RaCavity);
    assert.ok(raCav.length > 500, `PSAX-AV systole must keep RaCavity intact, got ${raCav.length}`);

    const ext = new Set([
      Structure.EpicardialFat,
      Structure.Pericardium,
      Structure.None,
      Structure.PericardialEffusion,
    ]);
    const sp = makeSample();
    let sleeveExtraHoles = 0;
    for (const cid of ['normal-excellent-window', 'pericardial-effusion-tamponade', 'hocm-sam', 'aortic-regurgitation-severe'] as const) {
      const { heart: hCase, thorax: tCase, tables: tabCase } = buildCaseModels(loadCaseById(cid), REST_PATIENT);
      const refCase = atrialReferenceHeart(hCase);
      const hpA = computeHeartPose(hCase, cycleStateAt(tabCase, 0.35));
      const hpR = computeHeartPose(refCase, cycleStateAt(tabCase, 0.35));
      for (const vw of ['psax-av', 'a4c', 'a5c', 'rv-focused', 'subcostal-4c'] as const) {
        const bm = canonicalBeam(getViewTarget(vw)!, hCase, tCase);
        for (let li = 0; li < 64; li++) {
          const th = ((-45 + (90 * (li + 0.5)) / 64) * Math.PI) / 180;
          const cf = Math.cos(th);
          const sl = Math.sin(th);
          for (let si = 0; si < 96; si++) {
            const rRay = (18 * (si + 0.5)) / 96;
            const px = bm.origin.x + rRay * (bm.forward.x * cf + bm.lateral.x * sl);
            const py = bm.origin.y + rRay * (bm.forward.y * cf + bm.lateral.y * sl);
            const pz = bm.origin.z + rRay * (bm.forward.z * cf + bm.lateral.z * sl);
            const h = torsoToHeart(hCase.frame, { x: px, y: py, z: pz });
            if (h.z <= -1.0) continue;
            if (!classifyHeart(hCase, hpA, h.x, h.y, h.z, sp) || sp.structure !== Structure.RaCavity) continue;
            let hitA = false;
            let hitR = false;
            for (const [dr, dl] of [[0.04, 0], [-0.04, 0], [0, 0.04], [0, -0.04]] as const) {
              const nh = torsoToHeart(hCase.frame, {
                x: px + dr * (bm.forward.x * cf + bm.lateral.x * sl) + dl * (-bm.forward.x * sl + bm.lateral.x * cf),
                y: py + dr * (bm.forward.y * cf + bm.lateral.y * sl) + dl * (-bm.forward.y * sl + bm.lateral.y * cf),
                z: pz + dr * (bm.forward.z * cf + bm.lateral.z * sl) + dl * (-bm.forward.z * sl + bm.lateral.z * cf),
              });
              if (!hitA && ext.has(classifyHeart(hCase, hpA, nh.x, nh.y, nh.z, sp) ? sp.structure : Structure.None)) hitA = true;
              if (!hitR && ext.has(classifyHeart(refCase, hpR, nh.x, nh.y, nh.z, sp) ? sp.structure : Structure.None)) hitR = true;
            }
            if (hitA && !hitR) sleeveExtraHoles++;
          }
        }
      }
    }
    assert.equal(sleeveExtraHoles, 0, `Expected 0 systolic RA sleeve-zone holes, got ${sleeveExtraHoles}`);
  });

  it('#8 produces organic multi-nodular calcific AS texture with strict zero distal-third footprint (frac >= 0.67) and zero normal change', () => {
    // Strictly 0 for frac >= 0.67 and frac <= 0.09 across all azimuths (bit-exact GOA planimetry & AR orifice)
    for (let k = 0; k < 36; k++) {
      const phi = -Math.PI + (2 * Math.PI * k) / 36;
      assert.equal(cuspCalciumPatch(0.09, phi, 3), 0);
      assert.equal(cuspCalciumPatch(0.67, phi, 3), 0);
      assert.equal(cuspCalciumPatch(0.78, phi, 3), 0);
      assert.equal(cuspCalciumPatch(0.95, phi, 3), 0);
      const mid = cuspCalciumPatch(0.38, phi, 3);
      assert.ok(mid >= 0 && mid <= 1, `cuspCalciumPatch out of [0,1]: ${mid}`);
    }
    // Aligned around AV_PHI0 = 0.5 with nodular contrast along frac in [0.09, 0.67]
    const along = Array.from({ length: 15 }, (_, i) => cuspCalciumPatch(0.11 + i * 0.038, AV_PHI0, 3));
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
