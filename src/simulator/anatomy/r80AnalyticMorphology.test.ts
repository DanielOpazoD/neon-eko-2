import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { canonicalBeam, getViewTarget, VIEW_TARGETS } from '@/simulator/windows/viewTargets';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { LAA_TIP_DY_ANALYTIC_CM, LAA_TIP_DY_CM, RAA_BASE_R_CM, RAA_TIP_FROM_AV, RAA_TIP_FROM_AV_REF, RAA_TIP_R_CM } from './atrialAppendages';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose } from './heartModel';
import { IAS_FOSSA_CM, IAS_FOSSA_REF_CM, IAS_MUSCULAR_ANALYTIC_CM, IAS_MUSCULAR_CM, iasThickness, iasThicknessFor } from './laGeometry';
import { PV_RIGHT_IAS_MIN_OFFSET_CM } from './pulmonaryVeins';
import { makeSample, Structure } from './tissue';
import { skirtOffsetAt } from './valveSkirt';

describe('R80 Wave B · Analytic chamber silhouettes, IAS/atria continuity & watertight junctions', () => {
  it('eliminates LA↔LVOT and RA↔PV fistulas and slashes epicardial/pericardial wall breaches across all 11 cases × 13 views', () => {
    const cases = listCases();
    const views = VIEW_TARGETS.map((v) => v.id);
    let laCavLvot = 0;
    let raCavPv = 0;
    let rvCavEpi = 0;
    let lvCavEpi = 0;
    let raCavPeri = 0;
    let rvInRaIsland = 0;
    const L = 96;
    const S = 160;
    const grid = new Int16Array(L * S);
    const sp = makeSample();

    for (const meta of cases) {
      const { heart, thorax, tables } = buildCaseModels(loadCaseById(meta.id), REST_PATIENT);
      const esPhase = tables.timings.ejectionEndS / tables.rrS;
      const poses = [
        computeHeartPose(heart, cycleStateAt(tables, 0.0)),
        computeHeartPose(heart, cycleStateAt(tables, esPhase)),
      ];
      for (const vid of views) {
        const bm = canonicalBeam(getViewTarget(vid)!, heart, thorax);
        const depth = vid === 'a4c' || vid === 'a5c' || vid === 'a2c' || vid === 'rv-focused' ? 18 : 16;
        for (const hp of poses) {
          for (let li = 0; li < L; li++) {
            const th = ((-42 + (84 * (li + 0.5)) / L) * Math.PI) / 180;
            const cf = Math.cos(th);
            const sl = Math.sin(th);
            for (let si = 0; si < S; si++) {
              const r = (depth * (si + 0.5)) / S;
              const h = torsoToHeart(heart.frame, {
                x: bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
                y: bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
                z: bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
              });
              grid[li * S + si] = classifyHeart(heart, hp, h.x, h.y, h.z, sp) ? sp.structure : 0;
            }
          }
          for (let li = 1; li < L - 1; li++) {
            for (let si = 1; si < S - 1; si++) {
              const c = grid[li * S + si]!;
              const n0 = grid[(li - 1) * S + si]!;
              const n1 = grid[(li + 1) * S + si]!;
              const n2 = grid[li * S + si - 1]!;
              const n3 = grid[li * S + si + 1]!;
              if (c === Structure.LaCavity && (n0 === Structure.Lvot || n1 === Structure.Lvot || n2 === Structure.Lvot || n3 === Structure.Lvot)) {
                laCavLvot++;
              }
              if (c === Structure.RaCavity && (n0 === Structure.PulmonaryVein || n1 === Structure.PulmonaryVein || n2 === Structure.PulmonaryVein || n3 === Structure.PulmonaryVein)) {
                raCavPv++;
              }
              if (c === Structure.RvCavity && (n0 === Structure.EpicardialFat || n1 === Structure.EpicardialFat || n2 === Structure.EpicardialFat || n3 === Structure.EpicardialFat)) {
                rvCavEpi++;
              }
              if (c === Structure.LvCavity && (n0 === Structure.EpicardialFat || n1 === Structure.EpicardialFat || n2 === Structure.EpicardialFat || n3 === Structure.EpicardialFat)) {
                lvCavEpi++;
              }
              if (c === Structure.RaCavity && (n0 === Structure.Pericardium || n1 === Structure.Pericardium || n2 === Structure.Pericardium || n3 === Structure.Pericardium)) {
                raCavPeri++;
              }
              if (c === Structure.RvCavity && n0 === Structure.RaCavity && n1 === Structure.RaCavity && n2 === Structure.RaCavity && n3 === Structure.RaCavity) {
                rvInRaIsland++;
              }
            }
          }
        }
      }
    }

    assert.equal(laCavLvot, 0, `Expected 0 LA↔LVOT fistulas across all 286 slices, got ${laCavLvot}`);
    assert.equal(raCavPv, 0, `Expected 0 RA↔PV fistulas across all 286 slices, got ${raCavPv}`);
    assert.ok(rvCavEpi <= 5, `Expected rvCavEpi <= 5 (baseline was 313), got ${rvCavEpi}`);
    assert.ok(lvCavEpi <= 65, `Expected lvCavEpi <= 65 (baseline was 203), got ${lvCavEpi}`);
    assert.ok(raCavPeri <= 34, `Expected raCavPeri <= 34 (baseline was 41), got ${raCavPeri}`);
    assert.ok(rvInRaIsland <= 6, `Expected rvInRaIsland <= 6 (baseline was 14), got ${rvInRaIsland}`);
  });

  it('keeps IAS sleek, compacts analytic RAA/LAA, scales PH RVOT smoothly, and preserves legacy atrialVolumeReference invariance', () => {
    assert.equal(IAS_MUSCULAR_ANALYTIC_CM, 0.5);
    assert.equal(PV_RIGHT_IAS_MIN_OFFSET_CM, 0.0);
    assert.ok(IAS_MUSCULAR_ANALYTIC_CM < IAS_MUSCULAR_CM);
    assert.equal(iasThicknessFor(0.5, IAS_FOSSA_REF_CM, IAS_MUSCULAR_CM), iasThickness(0.5, IAS_FOSSA_REF_CM));
    assert.equal(iasThicknessFor(2.0, IAS_FOSSA_CM, IAS_MUSCULAR_ANALYTIC_CM), IAS_MUSCULAR_ANALYTIC_CM);
    assert.equal(iasThicknessFor(0.2, IAS_FOSSA_CM, IAS_MUSCULAR_ANALYTIC_CM), IAS_FOSSA_CM);

    // Compact analytic appendages vs preserved legacy reference constants
    assert.ok(Math.abs(RAA_TIP_FROM_AV[2]) < Math.abs(RAA_TIP_FROM_AV_REF[2]));
    assert.ok(RAA_BASE_R_CM < 0.8 && RAA_TIP_R_CM < 0.5);
    assert.ok(LAA_TIP_DY_ANALYTIC_CM < LAA_TIP_DY_CM);

    // Tricuspid skirtOffsetAt radial attenuation removes polar cliff at orifice center while keeping legacy exact
    const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const hpEs = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0.35));
    const tv = hpEs.valves.tv;
    const offSmoothPlus = skirtOffsetAt(tv, tv.cx + 1e-4, tv.cy, true);
    const offSmoothMinus = skirtOffsetAt(tv, tv.cx - 1e-4, tv.cy, true);
    assert.ok(
      Math.abs(offSmoothPlus - offSmoothMinus) < 1e-3,
      `Smooth skirtOffsetAt must be continuous across tricuspid center: ${offSmoothPlus} vs ${offSmoothMinus}`,
    );
    const offAtRimSmooth = skirtOffsetAt(tv, tv.cx + tv.R, tv.cy, true);
    const offAtRimLegacy = skirtOffsetAt(tv, tv.cx + tv.R, tv.cy, false);
    assert.ok(Math.abs(offAtRimSmooth - offAtRimLegacy) < 1e-12, 'At rim rho >= R, smooth and legacy skirtOffsetAt match');

    // Pulmonary hypertension scales RVOT radii with dilated pulmonary root while legacy reference stays unscaled
    const ph = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
    const aPh = heartAnchors(ph.heart);
    const aPhRef = heartAnchors(atrialReferenceHeart(ph.heart));
    assert.ok(aPh.rvotR > 1.18 && aPh.rvotRa > 1.4, `Expected scaled PH RVOT radii, got rvotRa=${aPh.rvotRa}, rvotR=${aPh.rvotR}`);
    assert.equal(aPhRef.rvotRa, 1.3);
    assert.equal(aPhRef.rvotRm, 1.2);
    assert.equal(aPhRef.rvotR, 1.1);

    // Peak early-diastolic tamponade RA collapse (phase=0.02): RaWall must remain wrapped by visceral Pericardium
    // along radial rays sampled at dr = 0.05 cm (resolving PERICARDIUM_CM = 0.12 cm).
    const tamp = buildCaseModels(loadCaseById('pericardial-effusion-tamponade'), REST_PATIENT);
    const hpTamp = computeHeartPose(tamp.heart, cycleStateAt(tamp.tables, 0.02));
    assert.ok(hpTamp.raCollapse > 0.6, `Expected strong early-diastolic RA collapse, got ${hpTamp.raCollapse}`);
    const bmTamp = canonicalBeam(getViewTarget('a4c')!, tamp.heart, tamp.thorax);
    const spT = makeSample();
    let raWallHitsEffusion = 0;
    const nLines = 64;
    const nRad = 360;
    const gT = new Int16Array(nLines * nRad);
    for (let li = 0; li < nLines; li++) {
      const th = ((-42 + (84 * (li + 0.5)) / nLines) * Math.PI) / 180;
      for (let si = 0; si < nRad; si++) {
        const r = (18 * (si + 0.5)) / nRad;
        const h = torsoToHeart(tamp.heart.frame, {
          x: bmTamp.origin.x + r * (bmTamp.forward.x * Math.cos(th) + bmTamp.lateral.x * Math.sin(th)),
          y: bmTamp.origin.y + r * (bmTamp.forward.y * Math.cos(th) + bmTamp.lateral.y * Math.sin(th)),
          z: bmTamp.origin.z + r * (bmTamp.forward.z * Math.cos(th) + bmTamp.lateral.z * Math.sin(th)),
        });
        gT[li * nRad + si] = classifyHeart(tamp.heart, hpTamp, h.x, h.y, h.z, spT) ? spT.structure : 0;
      }
    }
    for (let li = 0; li < nLines; li++) {
      for (let si = 1; si < nRad - 1; si++) {
        if (gT[li * nRad + si] !== Structure.RaWall) continue;
        if (gT[li * nRad + si - 1] === Structure.PericardialEffusion || gT[li * nRad + si + 1] === Structure.PericardialEffusion) {
          raWallHitsEffusion++;
        }
      }
    }
    assert.equal(raWallHitsEffusion, 0, `Peak-collapse tamponade RaWall must not touch PericardialEffusion radially (got ${raWallHitsEffusion})`);
  });
});
