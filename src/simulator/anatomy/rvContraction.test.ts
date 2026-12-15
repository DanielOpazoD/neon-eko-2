import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { extractChamberContour } from '@/simulator/measurements/autoVolume';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { focusAnalyticRightVentricle, heartSectionSampler } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { anchorsCached, atrialReferenceHeart } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import {
  RVOT_INWARD_A,
  RVOT_INWARD_M,
  RVOT_RADIAL_A,
  RVOT_RADIAL_M,
  rvotContractionScale,
} from './classify/rightVentricle';
import { classifyHeart, computeHeartPose, torsoToHeart } from './heartModel';
import {
  RV_BODY_RADIAL_CONTRACTION,
  RV_INFUNDIBULAR_RADIAL_CONTRACTION,
  rvFloorZ,
  rvHingeWeight,
  rvRadialContraction,
  rvRadii,
} from './rv';
import { makeSample, Structure } from './tissue';

describe('Homogeneous RV & muscular RVOT systolic contraction', () => {
  it('tapers radial contraction, basal floor descent, and tricuspid hinge collar smoothly across the RVOT junction', () => {
    // 1. Azimuthal contraction profile: smooth gentle taper (<= 2x ratio) without 6x focal cliff
    assert.ok(
      RV_BODY_RADIAL_CONTRACTION / RV_INFUNDIBULAR_RADIAL_CONTRACTION <= 2.0,
      `body/infundibular ratio ${(RV_BODY_RADIAL_CONTRACTION / RV_INFUNDIBULAR_RADIAL_CONTRACTION).toFixed(2)} must stay <= 2.0`,
    );
    assert.equal(rvRadialContraction(0), RV_INFUNDIBULAR_RADIAL_CONTRACTION);
    assert.equal(rvRadialContraction(0.5), RV_BODY_RADIAL_CONTRACTION);
    assert.equal(rvRadialContraction(0.85), RV_BODY_RADIAL_CONTRACTION);
    let prev = rvRadialContraction(0);
    for (let i = 1; i <= 40; i++) {
      const cur = rvRadialContraction(i / 40);
      assert.ok(cur >= prev - 1e-12, `rvRadialContraction must be monotonically non-decreasing at u=${i / 40}`);
      assert.ok(cur - prev < 0.025, `rvRadialContraction step too steep at u=${i / 40}: ${(cur - prev).toFixed(4)}`);
      prev = cur;
    }

    // 2. rvFloorZ: bit-identical at ED, smooth axial descent transition across u in [0.20, 0.60] in systole
    for (const u of [0.1, 0.2, 0.35, 0.5, 0.7]) {
      const ed = rvFloorZ(0.2, 0, 0, u, 0.1);
      const expected = u >= 0.35 ? 0.3 : 0.2 + 0.1 * (u / 0.35) - 2.6 * (1 - u / 0.35);
      assert.ok(Math.abs(ed - expected) < 1e-12, `ED rvFloorZ changed at u=${u}`);
    }
    const zBelow = rvFloorZ(0.2, 2.2, 0.78, 0.34, 0);
    const zAbove = rvFloorZ(0.2, 2.2, 0.78, 0.36, 0);
    assert.ok(
      Math.abs(zAbove - zBelow) < 0.25,
      `systolic rvFloorZ jumped abruptly at u=0.35: ${zBelow.toFixed(3)} -> ${zAbove.toFixed(3)}`,
    );

    // 3. rvHingeWeight: preserves ED calibrated collar (sRad=0), relaxes basal shelf in systole (sRad=1)
    assert.equal(rvHingeWeight(0, 0.5, 1.0, 0), 1, 'ED hinge keeps 1 cm plateau');
    assert.ok(rvHingeWeight(0, 0.5, 2.5, 0) > 0.4, 'ED hinge keeps 3 cm ramp');
    assert.ok(rvHingeWeight(0, 0.5, 1.0, 1) < 0.75, 'systolic hinge relaxes basal shelf at h=1 cm');
    assert.equal(rvHingeWeight(0, 0.5, 2.5, 1), 0, 'systolic hinge releases mid-cavity at h=2.5 cm');

    // 4. Muscular RVOT contraction scale: neutral at sEff=0, proportional inward/radial shortening in systole
    assert.equal(rvotContractionScale(0, RVOT_INWARD_A), 1);
    assert.equal(rvotContractionScale(0, RVOT_RADIAL_A), 1);
    assert.ok(rvotContractionScale(1, RVOT_INWARD_A) < rvotContractionScale(1, RVOT_INWARD_M));
    assert.ok(rvotContractionScale(1, RVOT_RADIAL_A) < rvotContractionScale(1, RVOT_RADIAL_M));
    assert.ok(rvotContractionScale(1, RVOT_RADIAL_A) >= 0.7 && rvotContractionScale(1, RVOT_RADIAL_A) <= 0.85);
  });

  it('produces uniform systolic RV/RVOT wall excursion in PLAX and eliminates the PSAX-PM/A4C focal collapse', () => {
    const def = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
    const A = anchorsCached(heart);
    const hpEd = computeHeartPose(heart, cycleStateAt(tables, 0));
    const esPhase = tables.timings.ejectionEndS / tables.rrS;
    const hpEs = computeHeartPose(heart, cycleStateAt(tables, esPhase));

    // Mid-ventricle short-axis RV crescent thickness across u ∈ [0.25, 0.75]: no focal V-notch or collapse
    const zMid = A.tvCenter.z + hpEs.tvZ + 2.4;
    const edBuf = new Float64Array(4);
    const esBuf = new Float64Array(4);
    const fracs: number[] = [];
    for (const u of [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]) {
      const az = A.rvAzA + u * (A.rvAzP - A.rvAzA);
      rvRadii(heart, A, hpEd.prof, hpEd.zAnn, hpEd.lengthNow, hpEd.thickK, hpEd.tvZ, hpEd.state.contraction, hpEd.septalShiftCm, hpEd.rvCollapse, az, zMid, edBuf, hpEd.rvRadialTvZ ?? hpEd.tvZ);
      rvRadii(heart, A, hpEs.prof, hpEs.zAnn, hpEs.lengthNow, hpEs.thickK, hpEs.tvZ, hpEs.state.contraction, hpEs.septalShiftCm, hpEs.rvCollapse, az, zMid, esBuf, hpEs.rvRadialTvZ ?? hpEs.tvZ);
      assert.ok(esBuf[3]! >= 1.0, `mid-RV systolic lumen collapsed at u=${u}: t=${esBuf[3]!.toFixed(2)} cm`);
      fracs.push((edBuf[3]! - esBuf[3]!) / edBuf[3]!);
    }
    const spread = Math.max(...fracs) - Math.min(...fracs);
    assert.ok(spread < 0.25, `mid-RV azimuthal contraction spread too large (${spread.toFixed(3)}): ${fracs.map((f) => f.toFixed(2)).join(', ')}`);

    // PLAX anterior RV/RVOT inward excursion across the central sector must be uniform (no focal anterior crease)
    const ctrl = canonicalControl(getViewTarget('plax'), heart, thorax);
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const q = makeSample();
    const firstRvDepth = (hp: typeof hpEd, deg: number): number | null => {
      const th = (deg * Math.PI) / 180;
      const st = Math.sin(th);
      const ct = Math.cos(th);
      for (let r = 0.8; r <= 9.0; r += 0.05) {
        const px = bm.origin.x + r * (bm.forward.x * ct + bm.lateral.x * st);
        const py = bm.origin.y + r * (bm.forward.y * ct + bm.lateral.y * st);
        const pz = bm.origin.z + r * (bm.forward.z * ct + bm.lateral.z * st);
        const h = torsoToHeart(heart.frame, { x: px, y: py, z: pz });
        if (classifyHeart(heart, hp, h.x, h.y, h.z, q) && (q.structure === Structure.RvWall || q.structure === Structure.RvCavity || q.structure === Structure.Rvot)) {
          return r;
        }
      }
      return null;
    };
    const excursions: number[] = [];
    for (const deg of [-20, -14, -8, -2, 4, 10, 16]) {
      const rEd = firstRvDepth(hpEd, deg);
      const rEs = firstRvDepth(hpEs, deg);
      assert.ok(rEd !== null && rEs !== null, `PLAX ray ${deg}° must hit anterior RV/RVOT`);
      excursions.push(rEs - rEd);
    }
    const minExc = Math.min(...excursions);
    const maxExc = Math.max(...excursions);
    assert.ok(minExc >= 0.45, `PLAX anterior RV/RVOT minimum inward excursion ${minExc.toFixed(2)} cm < 0.45 cm`);
    assert.ok(maxExc - minExc <= 0.35, `PLAX anterior RV/RVOT excursion spread ${(maxExc - minExc).toFixed(2)} cm > 0.35 cm (${excursions.map((e) => e.toFixed(2)).join(', ')})`);
  });

  it('maintains physiological 2D RV FAC in normal vs PH/HFrEF and keeps RV-focused A4C free of AorticValve across all 10 cases', () => {
    const facFor = (caseId: string, viewId: 'a4c' | 'rv-focused') => {
      const def = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
      const base = controlThroughCrux(getViewTarget(viewId), heart, thorax, null);
      const ctrl = viewId === 'rv-focused' ? focusAnalyticRightVentricle(base, heart, thorax, tables) : base;
      const { spec, scan } = heartSectionSampler(heart, thorax, 'apical');
      const hpEd = computeHeartPose(heart, cycleStateAt(tables, 0));
      const hpEs = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
      const ed = extractChamberContour(scan(ctrl, (x, y, z, q) => classifyHeart(heart, hpEd, x, y, z, q)), spec, 'rv');
      const es = extractChamberContour(scan(ctrl, (x, y, z, q) => classifyHeart(heart, hpEs, x, y, z, q)), spec, 'rv');
      assert.ok(ed && es, `${caseId} ${viewId} must extract ED and ES RV contours`);
      return ((ed.areaCm2 - es.areaCm2) / ed.areaCm2) * 100;
    };

    const normA4c = facFor('normal-excellent-window', 'a4c');
    const normRv = facFor('normal-excellent-window', 'rv-focused');
    const phRv = facFor('pulmonary-hypertension-rv', 'rv-focused');
    const hfrefRv = facFor('hfref-severe-mr', 'rv-focused');
    assert.ok(normA4c >= 42 && normA4c <= 60, `normal A4C RV FAC ${normA4c.toFixed(1)}% outside ASE 42–60%`);
    assert.ok(normRv >= 42 && normRv <= 60, `normal RV-focused FAC ${normRv.toFixed(1)}% outside ASE 42–60%`);
    assert.ok(phRv < 35, `PH RV-focused FAC ${phRv.toFixed(1)}% must stay dysfunctional (< 35%)`);
    assert.ok(hfrefRv < 40, `HFrEF RV-focused FAC ${hfrefRv.toFixed(1)}% must stay reduced (< 40%)`);

    // Every case's analytic RV-focused preset must stay free of AorticValve contamination in ED and ES
    for (const meta of listCases()) {
      const def = loadCaseById(meta.id);
      const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
      const base = controlThroughCrux(getViewTarget('rv-focused'), heart, thorax, null);
      const rvCtrl = focusAnalyticRightVentricle(base, heart, thorax, tables);
      const { scan } = heartSectionSampler(heart, thorax, 'apical');
      for (const phase of [0, tables.timings.ejectionEndS / tables.rrS]) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
        const labels = scan(rvCtrl, (x, y, z, q) => classifyHeart(heart, hp, x, y, z, q));
        let av = 0;
        for (let i = 0; i < labels.length; i++) if (labels[i] === Structure.AorticValve) av++;
        assert.equal(av, 0, `${meta.id} rv-focused leaked ${av} AorticValve samples at phase=${phase.toFixed(2)}`);
      }
    }
  });

  it('preserves atrialVolumeReference legacy RV radii for Rodero CT registration', () => {
    const ar = loadCaseById('aortic-regurgitation-severe');
    const { heart, tables } = buildCaseModels(ar, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const A = anchorsCached(refHeart);
    const hp = computeHeartPose(refHeart, cycleStateAt(tables, 0));
    const buf = new Float64Array(4);
    const az = A.rvAzA + 0.3 * (A.rvAzP - A.rvAzA);
    const z = A.tvCenter.z + hp.tvZ + 2.0;
    rvRadii(refHeart, A, hp.prof, hp.zAnn, hp.lengthNow, hp.thickK, hp.tvZ, hp.state.contraction, hp.septalShiftCm, hp.rvCollapse, az, z, buf, hp.rvRadialTvZ ?? hp.tvZ);
    assert.ok(buf[3]! > 0 && Number.isFinite(buf[2]!), 'atrialVolumeReference produces valid finite RV radii');
  });
});
