import test from 'node:test';
import assert from 'node:assert/strict';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import type { CaseDefinition } from '@/cases/schema';
import { makeAfTestCase } from '@/cases/testFixtures';
import { modelDiastolicAssessment } from '@/education/modelInterpretation';
import { rightAtrialPressure } from '@/education/report';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { measureModel } from '@/simulator/anatomy/measureModel';
import { computeGroundTruth, type StructuredEchoTruth } from './groundTruth';
import {
  pisaEroaCm2,
  pisaFlowRateMlps,
  pisaRadiusCm,
  venaContractaFromEroaCm,
} from '@/clinical/formulas';
import { gradeMitralRegurgitation } from '@/clinical/guidelines/valveGrading';
import { assessDiastolic } from '@/clinical/guidelines/diastolicAssessment';
import { buildFlowParams } from '@/simulator/doppler/flow-primitives/flowField';
import { mitralRegurgitantOrigin, sampleRegurgitantJets } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { caseOutflow } from '@/simulator/cardiac-cycle/outflow';
import { inflowRespiratoryVariation } from '@/simulator/cardiac-cycle/respiration';
import { baseInput } from '@/simulator/core/baseInput';
import { buildChainedBeatTables } from '@/simulator/core/beatChaining';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  GLSL_HEART,
  GLSL_HEART_CHAMBERS,
  GLSL_HEART_CONSTANTS,
  GLSL_HEART_VALVES,
} from '@/simulator/renderer/gpu/glslHeart';

function truthFor(caseOrId: string | CaseDefinition): StructuredEchoTruth {
  const c = typeof caseOrId === 'string' ? loadCaseById(caseOrId) : caseOrId;
  const { tables } = buildCaseModels(c, REST_PATIENT);
  return computeGroundTruth(c, tables);
}

test('all clinical cases produce finite, physiologically consistent hemodynamic ground truth', () => {
  assert.equal(CASE_INPUTS.length, 11, 'expected 11 clinical cases');
  for (const input of CASE_INPUTS) {
    const t = truthFor(input.id);
    assert.ok(Number.isFinite(t.bsaM2) && t.bsaM2 > 1.0 && t.bsaM2 < 3.0, `${input.id}: BSA`);
    assert.ok(t.lv.edvMl > t.lv.esvMl && t.lv.esvMl > 0, `${input.id}: EDV > ESV > 0`);
    assert.ok(t.lv.efPct > 10 && t.lv.efPct < 88, `${input.id}: LVEF=${t.lv.efPct}`);
    assert.ok(t.lv.cardiacOutputLpm > 1.0 && t.lv.cardiacOutputLpm < 12.0, `${input.id}: CO`);
    assert.ok(t.aorticValve.vmaxMps > 0.5 && t.aorticValve.vmaxMps < 8.0, `${input.id}: AV Vmax`);
    assert.ok(t.aorticValve.continuityAvaCm2 > 0.3 && t.aorticValve.continuityAvaCm2 < 6.0, `${input.id}: AVA`);
    assert.ok(t.mitral.ePeakMps > 0.2 && t.mitral.ePeakMps < 3.0, `${input.id}: MV E peak`);
    assert.equal(t.wallMotion.scores.length, 16, `${input.id}: 16 wall-motion segments`);
  }
});

test('every case declares the right atrial pressure its inferior vena cava gives by the ASE rule', () => {
  // the report estimates RAP from the cava the learner measures: MVP and MS declared 5 and the tamponade 16 behind cavas
  // that read 3 and 15, so the learner's RVSP disagreed with the case's own TR and text
  for (const input of CASE_INPUTS) {
    const c = loadCaseById(input.id);
    const { diameterCm, collapsePct } = c.anatomy.ivc;
    const rule = rightAtrialPressure(diameterCm, diameterCm * (1 - collapsePct / 100));
    assert.equal(c.hemodynamics.rapMmHg, rule.rapMmHg, `${input.id}: declared RAP vs ${rule.basis}`);
  }
});

test('clinical pathology invariants hold across severity tiers and hemodynamic phenotypes', () => {
  const normal = truthFor('normal-excellent');
  const sevAs = truthFor('aortic-stenosis-severe');
  const hfrefMr = truthFor('hfref-severe-mr');
  const mvpMr = truthFor('mvp-primary-mr');
  const hocm = truthFor('hocm-sam');
  const ph = truthFor('pulmonary-hypertension-rv');
  const tamp = truthFor('pericardial-effusion-tamponade');
  const af = truthFor(makeAfTestCase());
  const rwma = truthFor('inferior-rwma');

  // Normal baseline
  assert.ok(normal.lv.efPct >= 55 && normal.lv.efPct <= 72, `normal EF=${normal.lv.efPct}`);
  assert.ok(normal.aorticValve.vmaxMps < 2.0, `normal AV Vmax=${normal.aorticValve.vmaxMps}`);

  // Aortic stenosis progression: normal < severe
  assert.ok(
    normal.aorticValve.vmaxMps < sevAs.aorticValve.vmaxMps,
    'AV Vmax must increase markedly from normal -> severe AS',
  );
  assert.ok(sevAs.aorticValve.vmaxMps >= 4.0, `severe AS Vmax=${sevAs.aorticValve.vmaxMps}`);
  assert.ok(
    sevAs.aorticValve.meanGradientMmHg >= 40,
    `severe AS MPG=${sevAs.aorticValve.meanGradientMmHg}`,
  );
  assert.ok(
    sevAs.aorticValve.effectiveAreaCm2 <= 1.0,
    `severe AS AVA=${sevAs.aorticValve.effectiveAreaCm2}`,
  );
  // its expected «HP probable» rests on TR > 2.9 m/s: at 2.96 the auto CW (about 0.08 under) fell below the cut-off
  assert.ok(sevAs.rightHeart.trVmaxMps! >= 3.05, `severe AS TR=${sevAs.rightHeart.trVmaxMps}`);

  // HFrEF + functional secondary MR (EROA >= 0.20) vs primary MVP severe MR (EROA >= 0.40)
  assert.ok(hfrefMr.lv.efPct <= 35, `HFrEF EF=${hfrefMr.lv.efPct}`);
  assert.ok(hfrefMr.lv.eddCm > 5.8, `HFrEF dilated EDD=${hfrefMr.lv.eddCm}`);
  assert.ok(hfrefMr.regurgitation.mr !== null && hfrefMr.regurgitation.mr.eroaCm2 >= 0.2);
  assert.ok(mvpMr.lv.efPct >= 55, `MVP primary MR preserved EF=${mvpMr.lv.efPct}`);
  assert.ok(mvpMr.regurgitation.mr !== null && mvpMr.regurgitation.mr.eroaCm2 >= 0.4);

  // HOCM with SAM & dynamic LVOT obstruction
  assert.ok(hocm.lv.ivsdCm >= 1.5, `HOCM IVSd=${hocm.lv.ivsdCm}`);
  assert.equal(hocm.lvot.dynamicObstruction, true, 'HOCM must have dynamic LVOT obstruction');
  assert.ok(hocm.lvot.peakGradientMmHg >= 30, `HOCM LVOT PG=${hocm.lvot.peakGradientMmHg}`);

  // Pulmonary hypertension & RV dilation
  assert.ok(ph.rightHeart.trVmaxMps !== null && ph.rightHeart.trVmaxMps >= 3.4);
  assert.ok(ph.rightHeart.rvspMmHg !== null && ph.rightHeart.rvspMmHg >= 50);
  assert.ok(ph.rv.basalDiameterCm > 4.1, `PH RV basal=${ph.rv.basalDiameterCm}`);

  // Pericardial effusion & tamponade
  assert.ok(tamp.pericardium.effusionCm >= 2.0, `tamponade effusion=${tamp.pericardium.effusionCm}`);
  assert.ok(tamp.pericardium.tamponade >= 0.5, `tamponade severity=${tamp.pericardium.tamponade}`);

  // Atrial fibrillation loses A wave
  assert.equal(af.rhythm, 'atrial-fibrillation');
  assert.equal(af.mitral.aPeakMps, 0);
  assert.equal(af.mitral.eOverA, null);

  // Inferior RWMA has regional abnormal segments & WMSI > 1
  assert.ok(rwma.wallMotion.abnormalSegments.length >= 2);
  assert.ok(rwma.wallMotion.wmsi > 1.05);
  // the impaired relaxation its text teaches: e′ 6/8 sat on the age-58 limits and read normal
  assert.equal(modelDiastolicAssessment(rwma).reducedRelaxation, true);

  // Severe chronic AR: wide pulse pressure, severe EROA/RVol/RF/PHT, eccentric compensated LV, no AS
  const sevAr = truthFor('aortic-regurgitation-severe');
  assert.ok(sevAr.regurgitation.ar !== null, 'severe AR must populate regurgitation.ar');
  assert.ok(sevAr.regurgitation.ar!.eroaCm2 >= 0.3, `severe AR EROA=${sevAr.regurgitation.ar!.eroaCm2}`);
  assert.ok(sevAr.regurgitation.ar!.phtMs < 200, `severe AR PHT=${sevAr.regurgitation.ar!.phtMs}`);
  assert.ok(
    sevAr.regurgitation.ar!.regurgitantVolumeMl >= 60,
    `severe AR RVol=${sevAr.regurgitation.ar!.regurgitantVolumeMl}`,
  );
  assert.ok(
    sevAr.regurgitation.ar!.regurgitantFractionPct >= 50,
    `severe AR RF=${sevAr.regurgitation.ar!.regurgitantFractionPct}`,
  );
  assert.ok(sevAr.regurgitation.ar!.vmaxMps >= 3.8, `severe AR Vmax=${sevAr.regurgitation.ar!.vmaxMps}`);
  assert.ok(sevAr.lv.eddCm > 5.8 && sevAr.lv.efPct >= 52, `severe AR compensated dilated LV: EDD=${sevAr.lv.eddCm}, EF=${sevAr.lv.efPct}`);
  assert.ok(sevAr.aorticValve.vmaxMps < 2.0, `pure severe AR must not mimic AS: AV Vmax=${sevAr.aorticValve.vmaxMps}`);
  // Severe AR net forward systemic CO subtracts AR regurgitant volume (~4.59 L/min vs ~9.5 L/min total LVOT flow)
  const arNetSvMl = Math.max(0, sevAr.lvot.strokeVolumeMl - sevAr.regurgitation.ar!.regurgitantVolumeMl);
  const arNetCoLpm = (arNetSvMl * sevAr.heartRateBpm) / 1000;
  assert.ok(
    Math.abs(sevAr.lv.cardiacOutputLpm - arNetCoLpm) < 0.15,
    `severe AR net CO=${sevAr.lv.cardiacOutputLpm.toFixed(2)} must match net forward flow ${arNetCoLpm.toFixed(2)} L/min`,
  );
  assert.ok(sevAr.lv.cardiacOutputLpm > 3.5 && sevAr.lv.cardiacOutputLpm < 5.5, `severe AR net CO=${sevAr.lv.cardiacOutputLpm}`);
  assert.ok(
    sevAr.lvot.strokeVolumeMl > sevAr.regurgitation.ar!.regurgitantVolumeMl + 40,
    'lvot.strokeVolumeMl keeps total systolic LVOT flow',
  );

  // Rheumatic severe MS: forced mvEffectiveAreaCm2 preserved (not cancelled by scaleMv), high E, prolonged DT, dilated LA, secondary PH, diastolic exclusion
  const sevMs = truthFor('mitral-stenosis-severe');
  assert.ok(
    Math.abs(sevMs.mitral.effectiveAreaCm2 - 1.1) < 1e-6,
    `forced mvEffectiveAreaCm2 must stay 1.10 cm², got ${sevMs.mitral.effectiveAreaCm2}`,
  );
  assert.ok(sevMs.mitral.ePeakMps >= 1.8, `severe MS E peak=${sevMs.mitral.ePeakMps}`);
  assert.ok(sevMs.mitral.decelerationTimeMs * 0.29 >= 190, `severe MS PHT=${sevMs.mitral.decelerationTimeMs * 0.29}`);
  assert.ok(sevMs.la.volumeIndexMlM2 > 48, `severe MS severely dilated LA=${sevMs.la.volumeIndexMlM2}`);
  assert.ok(sevMs.rightHeart.trVmaxMps !== null && sevMs.rightHeart.trVmaxMps >= 3.2, `severe MS secondary PH TR=${sevMs.rightHeart.trVmaxMps}`);
  assert.equal(
    assessDiastolic({
      ageYears: sevMs.ageYears,
      rhythm: sevMs.rhythm,
      eMps: sevMs.mitral.ePeakMps,
      eOverA: sevMs.mitral.eOverA,
      septalEPrimeCmps: sevMs.mitral.ePrimeSeptalCmps,
      lateralEPrimeCmps: sevMs.mitral.ePrimeLateralCmps,
      laviMlM2: sevMs.la.volumeIndexMlM2,
      laSizeReliable: false,
      trMps: sevMs.rightHeart.trVmaxMps,
      paspMmHg: sevMs.rightHeart.rvspMmHg,
      decelerationTimeMs: sevMs.mitral.decelerationTimeMs,
      pulmonaryVeinSd: sevMs.pulmonaryVein.sdRatio,
      mitralStenosis: true,
    }).fillingPressure,
    'not-assessed',
  );
});

test('anatomical measureModel matches pathological chamber & wall remodeling', () => {
  const rowVal = (m: ReturnType<typeof measureModel>, id: string): number => {
    const r = m.rows.find((x) => x.id === id);
    assert.ok(r, `missing measurement row ${id}`);
    return r.value;
  };

  // 12,000 Monte Carlo samples gives ~1% volume precision in <150ms per case
  const mNormal = measureModel(loadCaseById('normal-excellent'), REST_PATIENT, 12000);
  const mHocm = measureModel(loadCaseById('hocm-sam'), REST_PATIENT, 12000);
  const mHfref = measureModel(loadCaseById('hfref-severe-mr'), REST_PATIENT, 12000);

  const normalEf = rowVal(mNormal, 'lv-ef');
  const hfrefEf = rowVal(mHfref, 'lv-ef');
  assert.ok(normalEf >= 50 && normalEf <= 76, `normal geometric EF=${normalEf.toFixed(1)}%`);
  assert.ok(hfrefEf < 40, `HFrEF geometric EF=${hfrefEf.toFixed(1)}% should be <40%`);

  const normalIvs = rowVal(mNormal, 'ivsd');
  const hocmIvs = rowVal(mHocm, 'ivsd');
  assert.ok(
    hocmIvs > normalIvs + 0.6 && hocmIvs >= 1.5,
    `HOCM IVSd (${hocmIvs.toFixed(2)} cm) must exceed normal (${normalIvs.toFixed(2)} cm)`,
  );

  const normalIdd = rowVal(mNormal, 'lv-idd');
  const hfrefIdd = rowVal(mHfref, 'lv-idd');
  assert.ok(
    hfrefIdd > normalIdd + 0.8,
    `HFrEF LVIDd (${hfrefIdd.toFixed(2)} cm) must exceed normal (${normalIdd.toFixed(2)} cm)`,
  );
});

test('modular GLSL_HEART assembles all chunks cleanly with balanced syntax and no NaN/undefined', () => {
  assert.ok(GLSL_HEART.startsWith(GLSL_HEART_CONSTANTS));
  assert.ok(GLSL_HEART.includes(GLSL_HEART_VALVES));
  assert.ok(GLSL_HEART.includes(GLSL_HEART_CHAMBERS));
  assert.ok(!/\bNaN\b|\bundefined\b/.test(GLSL_HEART), 'GLSL_HEART must not contain NaN/undefined');

  const requiredSymbols = [
    'struct Sample',
    'void setSample(',
    'float skirtDistance(',
    'float mitralDistance(',
    'float aorticCuspDistance(',
    'float lvCavitySdf(',
    'vec3 rvCrescent(',
    'bool classifyAorticExtension(',
    'float pulmonaryTrunkDist(',
    'float coronarySinusDistance(',
    'bool classifyHeart(',
  ];
  for (const sym of requiredSymbols) {
    assert.ok(GLSL_HEART.includes(sym), `missing GLSL symbol: ${sym}`);
  }

  let depth = 0;
  for (const ch of GLSL_HEART) {
    if (ch === '{') depth++;
    else if (ch === '}') depth--;
    assert.ok(depth >= 0, 'unbalanced closing brace in GLSL_HEART');
  }
  assert.equal(depth, 0, 'unbalanced braces in GLSL_HEART');
});

test('MR PISA/vena contracta formulas, ground truth, integrative grading and proximal convergence flow field agree physically', () => {
  // Exact inverse consistency between PISA radius and EROA
  const eroa = 0.45;
  const vmax = 5.2;
  const va = 0.4;
  const r = pisaRadiusCm(eroa, vmax, va);
  assert.ok(r > 0.9 && r < 1.1, `severe MR PISA radius at 40 cm/s should be ~0.96 cm, got ${r}`);
  assert.ok(Math.abs(pisaEroaCm2(r, va, vmax) - eroa) < 1e-9);
  assert.ok(Math.abs(pisaFlowRateMlps(r, va) - eroa * vmax * 100) < 1e-9);

  // The circular-equivalent vena contracta is the EROA as a width (a circle that wide has that area). It nearly shares
  // the ASE 2017 severe cut-off with the EROA but no gradable jet (≥ 0.10 cm²) reaches the mild one (VC < 0.3 cm): an
  // expected value, not a criterion (valveGrading.ts)
  assert.ok(Math.abs(Math.PI * (venaContractaFromEroaCm(eroa) / 2) ** 2 - eroa) < 1e-12);
  assert.ok(venaContractaFromEroaCm(0.4) >= 0.7);
  assert.ok(venaContractaFromEroaCm(0.1) > 0.3);

  // Ground truth populates the expected VC & PISA radius for severe primary MR
  const mvpTruth = truthFor('mvp-primary-mr');
  assert.ok(mvpTruth.regurgitation.mr !== null);
  assert.ok((mvpTruth.regurgitation.mr!.expectedVenaContractaCm ?? 0) >= 0.7);
  assert.ok((mvpTruth.regurgitation.mr!.pisaRadius40Cm ?? 0) >= 0.9);
  assert.equal(gradeMitralRegurgitation(mvpTruth.regurgitation.mr!), 'severe');

  // Integrative grading on the three quantitative criteria respects ASE 2017 mild/severe cutoffs
  assert.equal(
    gradeMitralRegurgitation({
      eroaCm2: 0.15,
      regurgitantVolumeMl: 20,
      regurgitantFractionPct: 22,
    }),
    'mild',
  );
  assert.equal(
    gradeMitralRegurgitation({
      eroaCm2: 0.42,
      regurgitantVolumeMl: 65,
      regurgitantFractionPct: 54,
    }),
    'severe',
  );

  // Flow field produces a real unclipped hemispheric PISA convergence zone on the LV side at mid-systole
  const c = loadCaseById('mvp-primary-mr');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const sysPhase =
    (0.5 * (tables.timings.ejectionStartS + tables.timings.ejectionEndS)) / tables.rrS;
  const hp = computeHeartPose(heart, cycleStateAt(tables, sysPhase, flow.flowPeaks));
  const dirX = Math.sin(flow.mrJetDirRad);
  const dirZ = -Math.cos(flow.mrJetDirRad);
  const {x: ox, y: oy, z: oz} = mitralRegurgitantOrigin(flow,hp);

  // Sample 1.0 cm upstream of the mitral orifice along the LV convergence axis (inside PISA hemisphere)
  const pisaSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  sampleRegurgitantJets(
    flow,
    tables,
    hp,
    sysPhase,
    ox - dirX * 1.0,
    oy,
    oz - dirZ * 1.0,
    pisaSample,
  );
  const speed1cm = Math.hypot(pisaSample.vx, pisaSample.vy, pisaSample.vz);
  assert.equal(pisaSample.present, 1, 'PISA convergence should be present 1.0 cm upstream');
  assert.ok(speed1cm > 0.3 && speed1cm < 1.2, `expected PISA velocity ~0.4–0.6 m/s at 1 cm, got ${speed1cm}`);
  assert.ok(pisaSample.dispersion <= 0.1, 'proximal PISA convergence should remain laminar');
});

test('the PISA truth at 0.40 m/s is the shell the flow field draws at peak MR velocity, dynamic orifice included', () => {
  for (const id of ['hfref-severe-mr', 'mvp-primary-mr', 'hocm-sam']) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const mr = computeGroundTruth(c, tables).regurgitation.mr!;
    const flow = buildFlowParams(c, heart, tables, thorax);
    let iPeak = 0;
    for (let i = 0; i < tables.n; i++)
      if ((tables.mrVelocityMps[i] ?? 0) > (tables.mrVelocityMps[iPeak] ?? 0)) iPeak = i;
    const phase = (iPeak + 0.5) / tables.n;
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
    const dirX = Math.sin(flow.mrJetDirRad);
    const dirZ = -Math.cos(flow.mrJetDirRad);
    const o = mitralRegurgitantOrigin(flow, hp);
    // the 0.40 m/s shell: the first point upstream of the orifice, along the convergence axis, slower than 0.40 m/s
    let shell = NaN;
    for (let d = 0.1; d < 2; d += 0.005) {
      const s = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
      sampleRegurgitantJets(flow, tables, hp, phase, o.x - dirX * d, o.y, o.z - dirZ * d, s);
      if (Math.hypot(s.vx, s.vy, s.vz) < 0.4) {
        shell = d;
        break;
      }
    }
    const r40 = mr.pisaRadius40Cm!;
    assert.ok(Math.abs(r40 - shell) / shell <= 0.05, `${id}: truth PISA40 ${r40.toFixed(3)} vs field shell ${shell.toFixed(3)} cm`);
    // the declared orifice still grades the MR; the vena contracta is the neck at that same frame
    assert.equal(mr.eroaCm2, c.hemodynamics.regurgitation.mr!.eroaCm2, id);
    assert.ok(Math.abs(mr.expectedVenaContractaCm! - venaContractaFromEroaCm(mr.pisaEroaCm2!)) < 1e-12, id);
  }
  // Severe functional MR retains three quarters of its opening through mid systole.
  const hfref = truthFor('hfref-severe-mr').regurgitation.mr!;
  assert.equal(hfref.eroaCm2, 0.42);
  assert.ok(hfref.pisaEroaCm2! >= 0.315 && hfref.pisaEroaCm2! < 0.32, `HFrEF PISA EROA ${hfref.pisaEroaCm2}`);
  assert.ok(Math.abs(hfref.pisaRadius40Cm! - 0.776) < 0.003, `HFrEF PISA40 ${hfref.pisaRadius40Cm}`);
  // The prolapse jet is still recruiting at peak velocity.
  assert.ok(Math.abs(truthFor('mvp-primary-mr').regurgitation.mr!.pisaEroaCm2! - 0.60030) < 1e-4);
});

test('ASE 2025 sinus-rhythm LAP tie-breaker uses PV S/D ≤ 0.67 in non-MR ties and stays indeterminate when LA/PV is confounded by MR', () => {
  // Two abnormal core variables and missing TR require supplemental evidence.
  const baseTie = {
    ageYears: 62,
    rhythm: 'sinus',
    eMps: 0.95,
    eOverA: 1.2,
    septalEPrimeCmps: 5.5,
    lateralEPrimeCmps: 6.5, // avg e' = 6 -> E/e' = 15.8 > 14 (positive)
    laviMlM2: 31, // <= 34 (negative)
    laSizeReliable: true,
    trMps: null,
    paspMmHg: null,
    decelerationTimeMs: 190,
  };
  assert.equal(assessDiastolic({ ...baseTie, pulmonaryVeinSd: 0.75 }).fillingPressure, 'normal');
  const elevatedByPv = assessDiastolic({ ...baseTie, pulmonaryVeinSd: 0.67 });
  assert.equal(elevatedByPv.fillingPressure, 'elevated');
  assert.ok(elevatedByPv.pressureEvidence.includes('pulmonary-vein-sd'));

  const normalByPv = assessDiastolic({ ...baseTie, pulmonaryVeinSd: 1.3 });
  assert.equal(normalByPv.fillingPressure, 'normal');

  // When LA size is unreliable (e.g. severe MR), a 1-1 tie between E/e' and TR must NOT use MR-blunted PV S/D
  const mrTie = assessDiastolic({
    ...baseTie,
    laSizeReliable: false,
    trMps: 2.5, // negative
    paspMmHg: 30,
    pulmonaryVeinSd: 0.4, // blunted by MR jet, not isolated LAP
  });
  assert.equal(mrTie.fillingPressure, 'indeterminate');
});

test('ground truth matches chained AF and free-breathing beat ensembles and updates when toggling respiration', () => {
  const meanChainedLvotVti = (caseOrId: string | CaseDefinition, breathing: boolean) => {
    const c = typeof caseOrId === 'string' ? loadCaseById(caseOrId) : caseOrId;
    const { tables: nom } = buildCaseModels(c, REST_PATIENT);
    const clock = new CardiacClock(c.rhythm, c.seed ^ 0x5555);
    const lvotArea = caseOutflow(c).lvotAreaCm2;
    let prev = nom;
    let timeS = 0;
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < 140; i++) {
      const b = clock.current;
      const t = buildChainedBeatTables(c, b, timeS, breathing, prev, nom);
      prev = t;
      if (i >= 10) {
        const dt = t.rrS / t.n;
        let vti = 0;
        for (let k = 0; k < t.n; k++) {
          const q = t.aorticFlowMlps[k] ?? 0;
          if (q > 0) vti += (q / lvotArea) * dt;
        }
        sum += vti;
        cnt++;
      }
      clock.advance(b.rrS);
      timeS += b.rrS;
    }
    return sum / cnt;
  };

  // AF default expiration: nominal beat overstated LVOT VTI by ~11%; ensemble truth matches independent-seed beats within 2.5%
  const afCase = makeAfTestCase();
  const afTruth = computeGroundTruth(afCase);
  const afSimVti = meanChainedLvotVti(afCase, false);
  assert.ok(
    Math.abs(afTruth.lvot.vtiCm - afSimVti) / afSimVti < 0.025,
    `AF truth LVOT VTI (${afTruth.lvot.vtiCm.toFixed(2)}) drifted from visible chained mean (${afSimVti.toFixed(2)})`,
  );

  // Free breathing in tamponade: respiratory inflow drop lowers mean LVOT VTI and mitral E substantially
  const tampCase = loadCaseById('pericardial-effusion-tamponade');
  const tampExp = computeGroundTruth(tampCase);
  const tampFree = computeGroundTruth(tampCase, undefined, { breathing: true });
  const tampSimVti = meanChainedLvotVti('pericardial-effusion-tamponade', true);
  assert.ok(
    tampFree.lvot.vtiCm < tampExp.lvot.vtiCm * 0.9 &&
      Math.abs(tampFree.lvot.vtiCm - tampSimVti) / tampSimVti < 0.02,
    `Free-breathing tamponade truth VTI (${tampFree.lvot.vtiCm.toFixed(2)}) should match chained mean (${tampSimVti.toFixed(2)}) and fall below expiratory (${tampExp.lvot.vtiCm.toFixed(2)})`,
  );
  assert.ok(
    tampFree.mitral.ePeakMps < tampExp.mitral.ePeakMps * 0.9,
    `Free-breathing tamponade mean E (${tampFree.mitral.ePeakMps.toFixed(2)}) should fall below expiratory (${tampExp.mitral.ePeakMps.toFixed(2)})`,
  );
  // the case teaches the ASE tamponade signs (mitral E falls > 30 %, tricuspid E rises > 60 % in inspiration); the
  // normal heart stays under both
  const tampVar = inflowRespiratoryVariation(tampCase.anatomy.pericardium.tamponade);
  const normVar = inflowRespiratoryVariation(loadCaseById('normal-excellent').anatomy.pericardium.tamponade);
  assert.ok(tampVar.mitral > 0.3 && tampVar.tricuspid > 0.6, `tamponade variation ${JSON.stringify(tampVar)}`);
  assert.ok(normVar.mitral < 0.3 && normVar.tricuspid < 0.6, `normal variation ${JSON.stringify(normVar)}`);

  // SimulatorCore updates core.truth and increments truthVersion when toggling free-breathing
  const inp = baseInput();
  const core = new SimulatorCore(tampCase, inp);
  const v0 = core.truthVersion;
  const vtiBefore = core.truth.lvot.vtiCm;
  core.setInput({ ...inp, patient: { ...inp.patient, respiration: 'free-breathing' } });
  assert.equal(core.truthVersion, v0 + 1);
  assert.ok(core.truth.lvot.vtiCm < vtiBefore * 0.9);
  core.dispose();
});

test('LV EDD and ESD ground truth match the PLAX anteroseptal-inferolateral SDF caliper across normal, RWMA and PH', () => {
  const s = makeSample();
  const dx = -0.5;
  const dy = Math.sqrt(3) / 2;
  const cav = [Structure.LvCavity, Structure.PapillaryMuscle, Structure.Chordae];

  for (const id of ['normal-excellent-window', 'inferior-rwma', 'pulmonary-hypertension-rv', 'hfref-severe-mr']) {
    const c = loadCaseById(id);
    const { heart, tables } = buildCaseModels(c, REST_PATIENT);
    const truth = computeGroundTruth(c, tables, { heart });
    const edPose = computeHeartPose(heart, cycleStateAt(tables, tables.timings.mvcS / tables.rrS));
    const esPose = computeHeartPose(heart, cycleStateAt(tables, tables.endSystoleS / tables.rrS));
    const measurePlax = (pose: ReturnType<typeof computeHeartPose>, z: number) => {
      const inside = (u: number) =>
        classifyHeart(heart, pose, dx * u, dy * u, z, s) && cav.includes(s.structure);
      let a = 0;
      let b = 0;
      while (a > -6 && inside(a - 0.005)) a -= 0.005;
      while (b < 6 && inside(b + 0.005)) b += 0.005;
      return b - a;
    };
    const eddSdf = measurePlax(edPose, 2.0);
    const zEs = esPose.zAnn + (2.0 / heart.lv.lengthCm) * esPose.lengthNow;
    const esdSdf = measurePlax(esPose, zEs);
    assert.ok(
      Math.abs(truth.lv.eddCm - eddSdf) < 0.03,
      `${id}: truth EDD (${truth.lv.eddCm.toFixed(3)}) must match PLAX SDF (${eddSdf.toFixed(3)})`,
    );
    assert.ok(
      Math.abs(truth.lv.esdCm - esdSdf) < 0.03,
      `${id}: truth ESD (${truth.lv.esdCm.toFixed(3)}) must match PLAX SDF (${esdSdf.toFixed(3)})`,
    );
  }
});

test('transmitral aPeakMps ground truth derives directly from actual beat tables across all 10 cases and AF', () => {
  for (const { id } of CASE_INPUTS) {
    const c = loadCaseById(id);
    const { tables } = buildCaseModels(c, REST_PATIENT);
    const truth = computeGroundTruth(c, tables);
    const dt = tables.rrS / tables.n;
    const aPeakTime = Math.min(tables.rrS - 0.5 * dt, 0.5 * (tables.timings.aStartS + tables.timings.aEndS));
    const idx = Math.min(tables.n - 1, Math.max(0, Math.floor(aPeakTime / dt)));
    const expectedA =
      tables.timings.hasAWave && tables.mvEffectiveAreaCm2 > 0
        ? (tables.mitralFlowMlps[idx] ?? 0) / (tables.mvEffectiveAreaCm2 * 100)
        : 0;
    assert.ok(
      Math.abs(truth.mitral.aPeakMps - expectedA) < 1e-6,
      `${id}: mitral.aPeakMps (${truth.mitral.aPeakMps.toFixed(4)}) must match beat table (${expectedA.toFixed(4)})`,
    );
    assert.ok(
      truth.mitral.eOverA !== null &&
        Math.abs(truth.mitral.eOverA - (truth.mitral.ePeakEndExpiratoryMps ?? truth.mitral.ePeakMps) / truth.mitral.aPeakMps) < 1e-6,
      `${id}: mitral.eOverA must stay consistent with beat-table E and A`,
    );
  }

  // Severe rheumatic MS preserves presystolic accentuation above the holodiastolic gradient (~1.722 m/s vs declared 1.60 m/s)
  const sevMs = truthFor('mitral-stenosis-severe');
  assert.ok(
    Math.abs(sevMs.mitral.aPeakMps - 1.7224) < 0.01,
    `severe MS beat-table A peak expected ~1.722 m/s, got ${sevMs.mitral.aPeakMps.toFixed(4)}`,
  );

  // AF loses organized atrial contraction (aPeakMps === 0, eOverA === null)
  const af = truthFor(makeAfTestCase());
  assert.equal(af.mitral.aPeakMps, 0);
  assert.equal(af.mitral.eOverA, null);
});

