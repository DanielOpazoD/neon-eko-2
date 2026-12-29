import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, listCases, loadCaseById } from '@/cases';
import { validateCase } from '@/cases/schema';
import { lvMassDevereuxG } from '@/clinical/formulas';
import { annularRelaxationLimits } from '@/clinical/guidelines/normalRanges';
import { expectedFindings } from '@/education/impression';
import { modelDiastolicAssessment, modelLaSizeReliable, modelPulmonaryAssessment } from '@/education/modelInterpretation';
import { rightAtrialPressure } from '@/education/report';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { measureModel } from '@/simulator/anatomy/measureModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { caseCategoryOf, filterCaseList } from '@/ui/caseCatalogHelpers';

const ID = 'hfpef-concentric-lvh';

describe('R40 · Clinical case hfpef-concentric-lvh (HFpEF / hypertensive concentric LVH)', () => {
  it('validates against Zod schema, integrates into catalog/search, and produces textbook ASE 2025 HFpEF ground truth', () => {
    const raw = CASE_INPUTS.find((c) => c.id === ID);
    assert.ok(raw, 'hfpef-concentric-lvh must be registered in CASE_INPUTS');
    const validated = validateCase(raw);
    assert.equal(validated.ok, true, validated.errors.join('; '));

    const catalog = listCases();
    assert.ok(catalog.some((c) => c.id === ID));
    assert.equal(caseCategoryOf(ID), 'lv');
    for (const q of ['icfep', 'hfpef', 'hipertensiva', 'hta', 'disfuncion diastolica', 'llenado', 'pseudonormal', 'concentrica']) {
      const hits = filterCaseList(catalog, q, 'lv');
      assert.ok(hits.some((c) => c.id === ID), `query «${q}» should match ${ID}`);
    }

    const def = loadCaseById(ID);
    assert.equal(def.anatomy.lv.myocardialBackscatterDb, 0, 'hypertensive LVH keeps normal reflectivity unlike HCM');

    const t = computeGroundTruth(def);
    // Preserved LVEF with normal non-dilated cavity (female ASE 2015 limits: EF >= 54 %, EDVi <= 61 mL/m², EDD <= 5.2 cm)
    assert.ok(t.lv.efPct >= 58 && t.lv.efPct <= 68, `EF ${t.lv.efPct}`);
    assert.ok(t.lv.edvMl / t.bsaM2 <= 61, `EDVi ${t.lv.edvMl / t.bsaM2}`);
    assert.ok(t.lv.eddCm <= 5.2, `EDD ${t.lv.eddCm}`);

    // Symmetric concentric LVH (RWT > 0.42, IVS/PW < 1.3, IMVI > 95 g/m² female cut-off)
    const imvi = lvMassDevereuxG(t.lv.eddCm, t.lv.ivsdCm, t.lv.lvpwdCm) / t.bsaM2;
    const rwt = (2 * t.lv.lvpwdCm) / t.lv.eddCm;
    assert.ok(imvi > 110, `IMVI ${imvi}`);
    assert.ok(rwt > 0.5, `RWT ${rwt}`);
    assert.ok(t.lv.ivsdCm / t.lv.lvpwdCm < 1.2, 'must be symmetric concentric, not asymmetric septal');

    // Grade II pseudonormal diastolic dysfunction with elevated LAP (all 3 ASE 2025 Figure 3 core criteria positive)
    const cut = annularRelaxationLimits(t.ageYears);
    assert.ok(t.mitral.eOverA !== null && t.mitral.eOverA > 1.2 && t.mitral.eOverA < 1.9, `E/A ${t.mitral.eOverA}`);
    assert.ok(t.mitral.ePrimeSeptalCmps < cut.septal && t.mitral.ePrimeLateralCmps < cut.lateral, 'blunted e′');
    assert.ok(t.mitral.eOverEPrimeAvg > 18, `E/e′ avg ${t.mitral.eOverEPrimeAvg}`);
    assert.ok(t.la.volumeIndexMlM2 > 40, `LAVI ${t.la.volumeIndexMlM2}`);
    assert.equal(modelLaSizeReliable(t), true, 'no MR or AF confounding LAVI');
    assert.ok(t.pulmonaryVein.sMps > 0 && t.pulmonaryVein.sdRatio < 0.8, `PV S/D ${t.pulmonaryVein.sdRatio}`);

    // Mild post-capillary PH without RV dilation/failure; IVC-consistent RAP
    const ivcRap = rightAtrialPressure(
      def.anatomy.ivc.diameterCm,
      def.anatomy.ivc.diameterCm * (1 - def.anatomy.ivc.collapsePct / 100),
    );
    assert.equal(ivcRap.rapMmHg, 8);
    assert.equal(t.rightHeart.rapMmHg, 8);
    assert.ok((t.rightHeart.trVmaxMps ?? 0) >= 2.95 && (t.rightHeart.trVmaxMps ?? 0) <= 3.05);
    assert.ok((t.rightHeart.rvspMmHg ?? 0) >= 42 && (t.rightHeart.rvspMmHg ?? 0) <= 46);
    assert.ok(t.rv.basalDiameterCm <= 4.1 && t.rightHeart.tapseCm >= 1.8 && t.rightHeart.sPrimeCmps >= 10);

    // No primary valvulopathy, obstruction, or RWMA
    assert.equal(t.regurgitation.mr, null);
    assert.equal(t.regurgitation.ar, null);
    assert.ok(t.aorticValve.vmaxMps < 1.8 && t.aorticValve.continuityAvaCm2 > 2.2);
    assert.equal(t.lvot.dynamicObstruction, false);
    assert.equal(t.wallMotion.abnormalSegments.length, 0);

    const diast = modelDiastolicAssessment(t);
    assert.equal(diast.dysfunctionPresent, true);
    assert.equal(diast.fillingPressure, 'elevated');
    assert.deepEqual(
      [...diast.pressureEvidence].sort(),
      ['average-e-over-e-prime', 'reduced-relaxation', 'tr-or-pasp'],
    );
    assert.equal(modelPulmonaryAssessment(t).suggestive, true);

    assert.deepEqual(expectedFindings(t).sort(), [
      'as-none',
      'diastolic-dysfunction',
      'ef-normal',
      'filling-pressure-elevated',
      'la-dilated',
      'lvh',
      'mr-none',
      'ph-probable',
    ]);

    // Anatomical proportions match expectedDeviations with no unexpected chamber/valve deviations (RAVi stays normal)
    const mm = measureModel(def, REST_PATIENT);
    const byRow = Object.fromEntries(mm.rows.map((r) => [r.id, r]));
    for (const devId of def.expectedDeviations) {
      assert.notEqual(byRow[devId]?.verdict, 'ok', `declared expectedDeviation «${devId}» should deviate`);
    }
    for (const okId of ['ravi', 'rv-basal', 'lv-idd', 'ao-ascending', 'ivs-thickening']) {
      assert.equal(byRow[okId]?.verdict, 'ok', `«${okId}» should stay in normal range (${byRow[okId]?.value.toFixed(2)})`);
    }
  });

  it('supports accurate 1-click PLAX LVH, A4C LV/LA volumes, MV E/A, TDI e′, and CW TR measurements', () => {
    const def = loadCaseById(ID);
    const t = computeGroundTruth(def);
    const { heart, thorax } = buildCaseModels(def, REST_PATIENT);

    // 1) PLAX concentric hypertrophy & dilated LA
    {
      const plaxCtrl = canonicalControl(getViewTarget('plax')!, heart, thorax);
      const core = new SimulatorCore(def, {
        ...baseInput(),
        probe: plaxCtrl,
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 320, height: 240 },
      });
      try {
        for (let i = 0; i < 18; i++) core.step(0.05, false);
        const res = core.request({ kind: 'autoPlax' });
        assert.ok(res?.kind === 'autoPlax' && res.result.ok, 'autoPlax must succeed');
        const byId = Object.fromEntries(res.result.calipers.map((c) => [c.measurementId, c.valueCm]));
        assert.ok(Math.abs((byId['ivsd'] ?? 0) - t.lv.ivsdCm) / t.lv.ivsdCm <= 0.12, `IVSd=${byId['ivsd']}`);
        assert.ok(Math.abs((byId['lvpwd'] ?? 0) - t.lv.lvpwdCm) / t.lv.lvpwdCm <= 0.12, `LVPWd=${byId['lvpwd']}`);
        assert.ok(Math.abs((byId['lv-edd'] ?? 0) - t.lv.eddCm) / t.lv.eddCm <= 0.12, `DTDVI=${byId['lv-edd']}`);
        assert.ok((byId['la-ap'] ?? 0) >= 3.8 && (byId['la-ap'] ?? 0) <= 4.9, `LA AP=${byId['la-ap']}`);
      } finally {
        core.dispose();
      }
    }

    // 2) A4C 18 cm: LV EF, LA volume, mitral PW E/A, septal & lateral TDI e′, and CW TR Vmax
    {
      const a4cCtrl = canonicalControl(getViewTarget('a4c')!, heart, thorax);
      const base18 = {
        ...baseInput(),
        probe: a4cCtrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 320, height: 240 },
        settings: { ...baseInput().settings, depthCm: 18 },
      };
      const core = new SimulatorCore(def, base18);
      try {
        for (let i = 0; i < 20; i++) core.step(0.05, false);

        const la = core.request({ kind: 'autoLaVolume' });
        assert.ok(la?.kind === 'autoLaVolume' && la.result.ok, 'autoLaVolume A4C must succeed');
        assert.ok(
          Math.abs(la.result.volumeMl - t.la.volumeMl) / t.la.volumeMl <= 0.15,
          `LA vol=${la.result.volumeMl} vs truth ${t.la.volumeMl}`,
        );

        const lv = core.request({ kind: 'autoChamberVolume', chamber: 'lv' });
        assert.ok(lv?.kind === 'autoChamberVolume' && lv.result.ok, 'autoChamberVolume LV must succeed');
        assert.ok(lv.result.efPct >= 54 && lv.result.efPct <= 72, `A4C EF=${lv.result.efPct}`);

        // Mitral PW E/A
        const mvAim = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
        assert.ok(mvAim?.kind === 'autoDopplerTarget' && mvAim.result.ok, 'mitral-inflow aim');
        core.setInput({
          ...base18,
          modality: 'pw',
          cursorThetaRad: mvAim.result.thetaRad,
          gateDepthCm: mvAim.result.rCm,
          spectral: {
            ...base18.spectral,
            scaleMps: 1.5,
            baselineShiftMps: mvAim.result.recommendedBaselineShiftMps ?? 0.25,
            wallFilterMps: 0.08,
          },
        });
        for (let i = 0; i < 34; i++) core.step(0.05, false);
        const mv = core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        assert.ok(mv?.kind === 'autoMeasureStrip' && mv.result.ok && mv.result.target === 'mitral-inflow');
        const eMps = mv.result.e.velocityMps;
        const aMps = mv.result.a?.velocityMps ?? 0;
        assert.ok(Math.abs(eMps - t.mitral.ePeakMps) / t.mitral.ePeakMps <= 0.15, `measured E=${eMps} vs ${t.mitral.ePeakMps}`);
        assert.ok(Math.abs(aMps - t.mitral.aPeakMps) / t.mitral.aPeakMps <= 0.18, `measured A=${aMps} vs ${t.mitral.aPeakMps}`);
        assert.ok(eMps / aMps > 1.1 && eMps / aMps < 2.0, `pseudonormal E/A=${eMps / aMps}`);

        // TDI septal & lateral e′ → measured E/e′ > 14
        const ePrimes: number[] = [];
        for (const site of ['tdi-septal', 'tdi-lateral'] as const) {
          core.setInput(base18);
          core.step(0.05, false);
          const aim = core.request({ kind: 'autoDopplerTarget', target: site });
          assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok, `${site} aim`);
          core.setInput({
            ...base18,
            modality: 'tdi',
            cursorThetaRad: aim.result.thetaRad,
            gateDepthCm: aim.result.rCm,
            spectral: { ...base18.spectral, scaleMps: 0.15, wallFilterMps: 0.01 },
          });
          for (let i = 0; i < 34; i++) core.step(0.05, false);
          const m = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
          assert.ok(m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tdi-e-prime');
          const cmps = Math.abs(m.result.ePrime.velocityMps) * 100;
          ePrimes.push(cmps);
        }
        assert.ok(
          Math.abs(ePrimes[0]! - t.mitral.ePrimeSeptalCmps) / t.mitral.ePrimeSeptalCmps <= 0.15,
          `septal e′=${ePrimes[0]} vs ${t.mitral.ePrimeSeptalCmps}`,
        );
        assert.ok(
          Math.abs(ePrimes[1]! - t.mitral.ePrimeLateralCmps) / t.mitral.ePrimeLateralCmps <= 0.15,
          `lateral e′=${ePrimes[1]} vs ${t.mitral.ePrimeLateralCmps}`,
        );
        const measuredEe = (eMps * 100) / ((ePrimes[0]! + ePrimes[1]!) / 2);
        assert.ok(measuredEe > 15, `measured E/e′=${measuredEe.toFixed(1)} must unmask elevated LAP (> 14)`);

        // TR CW Vmax via apical TR window alignment (ASE 2025 multi-window colour-guided TR alignment)
        const trCore = new SimulatorCore(def, base18);
        try {
          trCore.step(0.05, true);
          const trWin = trCore.request({ kind: 'trWindow', window: 'apical' });
          assert.ok(trWin?.kind === 'trWindow', 'trWindow apical must resolve');
          const trColor = { ...base18, modality: 'color' as const, probe: trWin.aim.control };
          trCore.setInput(trColor);
          for (let i = 0; i < 16; i++) trCore.step(0.05, false);
          trCore.step(0.1, true);
          const trAim = trCore.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
          assert.ok(trAim?.kind === 'autoDopplerTarget' && trAim.result.ok, 'tr-cw aim on apical TR window');
          trCore.setInput({
            ...trColor,
            modality: 'cw',
            cursorThetaRad: trAim.result.thetaRad,
            gateDepthCm: trAim.result.rCm,
            spectral: { ...base18.spectral, scaleMps: 4.0, baselineShiftMps: -1.5, wallFilterMps: 0.2 },
          });
          for (let i = 0; i < 45; i++) trCore.step(0.05, false);
          const tr = trCore.request({ kind: 'autoMeasureStrip', target: 'tr-vmax' });
          assert.ok(tr?.kind === 'autoMeasureStrip' && tr.result.ok && tr.result.target === 'tr-vmax');
          const trMps = Math.abs(tr.result.vmax.velocityMps);
          assert.ok(
            Math.abs(trMps - (t.rightHeart.trVmaxMps ?? 3)) / (t.rightHeart.trVmaxMps ?? 3) <= 0.12,
            `measured TR=${trMps.toFixed(2)} vs truth ${t.rightHeart.trVmaxMps}`,
          );
        } finally {
          trCore.dispose();
        }
      } finally {
        core.dispose();
      }
    }
  });
});
