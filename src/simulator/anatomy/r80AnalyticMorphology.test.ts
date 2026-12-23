import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { add, scale } from '@/core/vec3';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalBeam, canonicalControl, getViewTarget, VIEW_TARGETS } from '@/simulator/windows/viewTargets';
import { atrialReferenceHeart, heartAnchors } from './anchors';
import { LAA_TIP_DY_ANALYTIC_CM, LAA_TIP_DY_CM, RAA_BASE_R_CM, RAA_TIP_FROM_AV, RAA_TIP_FROM_AV_REF, RAA_TIP_R_CM } from './atrialAppendages';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { LA_WALL_ANALYTIC_CM, LA_WALL_CM, RA_WALL_ANALYTIC_CM, RA_WALL_CM } from './classify/pericardium';
import { torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose } from './heartModel';
import { IAS_FOSSA_CM, IAS_FOSSA_REF_CM, IAS_MUSCULAR_ANALYTIC_CM, IAS_MUSCULAR_CM, iasThickness, iasThicknessFor } from './laGeometry';
import { PV_RIGHT_IAS_MIN_OFFSET_CM } from './pulmonaryVeins';
import { sceneClassifier } from './sceneClassifier';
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
    assert.equal(IAS_MUSCULAR_ANALYTIC_CM, 0.28);
    assert.equal(LA_WALL_ANALYTIC_CM, 0.16);
    assert.ok(LA_WALL_ANALYTIC_CM < LA_WALL_CM);
    assert.equal(RA_WALL_ANALYTIC_CM, 0.16);
    assert.ok(RA_WALL_ANALYTIC_CM < RA_WALL_CM);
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

  it('keeps analytic LaWall uniform and thin and InteratrialSeptum sleek and continuous without focal thickening or A5C islands', () => {
    const measureChord = (cid: string, vid: 'a4c' | 'plax' | 'psax-av' | 'subcostal-4c' | 'a5c', tiltDelta = 0) => {
      const { heart, thorax, tables } = buildCaseModels(loadCaseById(cid), REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.36));
      const cls = sceneClassifier({ heart, thorax, heartPose: hp });
      const base = canonicalControl(getViewTarget(vid)!, heart, thorax);
      const ctrl = tiltDelta ? { ...base, tiltDeg: base.tiltDeg + tiltDelta } : base;
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const step = 0.06;
      const d0 = vid === 'plax' || vid === 'psax-av' || vid === 'subcostal-4c' ? 4.0 : 8.5;
      const d1 = vid === 'plax' || vid === 'psax-av' ? 14.0 : 15.8;
      const l0 = -7.0, l1 = 6.0;
      const nd = Math.round((d1 - d0) / step) + 1;
      const nl = Math.round((l1 - l0) / step) + 1;
      const grid = new Uint8Array(nd * nl);
      const q = makeSample();
      for (let id = 0; id < nd; id++) {
        const d = d0 + id * step;
        for (let il = 0; il < nl; il++) {
          const l = l0 + il * step;
          const pT = add(bm.origin, add(scale(bm.forward, d), scale(bm.lateral, l)));
          cls(pT.x, pT.y, pT.z, q);
          grid[id * nl + il] = q.structure;
        }
      }
      const statsOf = (target: number) => {
        const diams: number[] = [];
        for (let id = 1; id < nd - 1; id++) {
          for (let il = 1; il < nl - 1; il++) {
            if (grid[id * nl + il] !== target) continue;
            let minChord = 999;
            for (const [dd, dl, ds] of [[1, 0, step], [0, 1, step], [1, 1, step * Math.SQRT2], [1, -1, step * Math.SQRT2]] as const) {
              let a = 0, b = 0;
              while (id + (a + 1) * dd >= 0 && id + (a + 1) * dd < nd && il + (a + 1) * dl >= 0 && il + (a + 1) * dl < nl && grid[(id + (a + 1) * dd) * nl + (il + (a + 1) * dl)] === target) a++;
              while (id - (b + 1) * dd >= 0 && id - (b + 1) * dd < nd && il - (b + 1) * dl >= 0 && il - (b + 1) * dl < nl && grid[(id - (b + 1) * dd) * nl + (il - (b + 1) * dl)] === target) b++;
              const mm = (a + b + 1) * ds * 10;
              if (mm < minChord) minChord = mm;
            }
            diams.push(minChord);
          }
        }
        diams.sort((a, b) => a - b);
        return diams.length
          ? { n: diams.length, p50: diams[Math.floor(diams.length * 0.5)]!, p90: diams[Math.floor(diams.length * 0.9)]!, max: diams[diams.length - 1]! }
          : { n: 0, p50: 0, p90: 0, max: 0 };
      };
      return {
        la: statsOf(Structure.LaWall),
        ra: statsOf(Structure.RaWall),
        ias: statsOf(Structure.InteratrialSeptum),
      };
    };

    const a4c = measureChord('normal-excellent-window', 'a4c');
    assert.ok(a4c.la.p50 <= 2.1 && a4c.la.max <= 2.8, `Normal A4C LaWall must stay thin & uniform, got p50=${a4c.la.p50.toFixed(1)} max=${a4c.la.max.toFixed(1)} mm`);
    assert.ok(a4c.ra.n >= 100 && a4c.ra.p50 <= 2.0 && a4c.ra.p90 <= 2.4 && a4c.ra.max <= 3.0, `Normal A4C RaWall must stay thin & uniform, got p50=${a4c.ra.p50.toFixed(1)} p90=${a4c.ra.p90.toFixed(1)} max=${a4c.ra.max.toFixed(1)} mm`);
    assert.ok(a4c.ias.n >= 100 && a4c.ias.p50 <= 3.0 && a4c.ias.max <= 3.6, `Normal A4C IAS must stay slim, got p50=${a4c.ias.p50.toFixed(1)} max=${a4c.ias.max.toFixed(1)} mm`);

    const plax = measureChord('normal-excellent-window', 'plax');
    assert.ok(plax.la.p50 <= 2.2 && plax.la.max <= 4.0, `Normal PLAX LaWall must avoid inferoposterior thickening (was 7.1 mm), got p50=${plax.la.p50.toFixed(1)} max=${plax.la.max.toFixed(1)} mm`);

    const psax = measureChord('normal-excellent-window', 'psax-av');
    assert.ok(psax.la.p50 <= 2.2 && psax.la.max <= 3.2, `Normal PSAX-AV LaWall must stay uniform, got p50=${psax.la.p50.toFixed(1)} max=${psax.la.max.toFixed(1)} mm`);
    assert.ok(psax.ra.n >= 150 && psax.ra.p50 <= 2.2 && psax.ra.p90 <= 3.0, `Normal PSAX-AV RaWall must stay slim (was p50=2.8 p90=4.0), got p50=${psax.ra.p50.toFixed(1)} p90=${psax.ra.p90.toFixed(1)} mm`);
    assert.ok(psax.ias.n >= 80 && psax.ias.p50 <= 3.2 && psax.ias.max <= 3.8, `Normal PSAX-AV IAS must stay slim, got p50=${psax.ias.p50.toFixed(1)} max=${psax.ias.max.toFixed(1)} mm`);

    const sc = measureChord('normal-excellent-window', 'subcostal-4c');
    assert.ok(sc.la.p50 <= 2.2 && sc.la.max <= 3.6, `Normal Subcostal-4C LaWall must stay uniform, got p50=${sc.la.p50.toFixed(1)} max=${sc.la.max.toFixed(1)} mm`);
    assert.ok(sc.ra.n >= 150 && sc.ra.p50 <= 2.2 && sc.ra.p90 <= 2.6, `Normal Subcostal-4C RaWall must stay slim (was p50=2.5 p90=2.8), got p50=${sc.ra.p50.toFixed(1)} p90=${sc.ra.p90.toFixed(1)} mm`);
    assert.ok(sc.ias.n >= 100 && sc.ias.p50 <= 3.0 && sc.ias.max <= 3.8, `Normal Subcostal-4C IAS must stay slim, got p50=${sc.ias.p50.toFixed(1)} max=${sc.ias.max.toFixed(1)} mm`);

    const a5c = measureChord('normal-excellent-window', 'a5c', -4.25);
    assert.ok(a5c.ias.n >= 100 && a5c.ias.p50 <= 3.0 && a5c.ias.max <= 3.6, `Normal A5C IAS must stay slim (was 5.7 mm), got p50=${a5c.ias.p50.toFixed(1)} max=${a5c.ias.max.toFixed(1)} mm`);
    assert.ok(a5c.ra.n >= 150 && a5c.ra.p50 <= 2.2 && a5c.ra.p90 <= 2.8, `Normal A5C RaWall must stay slim (was p50=2.5 p90=3.0), got p50=${a5c.ra.p50.toFixed(1)} p90=${a5c.ra.p90.toFixed(1)} mm`);

    const phA4c = measureChord('pulmonary-hypertension-rv', 'a4c');
    assert.ok(phA4c.ra.n >= 80 && phA4c.ra.p50 <= 2.0 && phA4c.ra.max <= 2.8, `PH A4C RaWall must stay slim, got p50=${phA4c.ra.p50.toFixed(1)} max=${phA4c.ra.max.toFixed(1)} mm`);

    const ms = measureChord('mitral-stenosis-severe', 'a4c');
    assert.ok(ms.la.p50 <= 2.2 && ms.la.max <= 3.5, `Severe MS A4C LaWall must stay thin & uniform (was 12 mm), got p50=${ms.la.p50.toFixed(1)} max=${ms.la.max.toFixed(1)} mm`);
  });
});
