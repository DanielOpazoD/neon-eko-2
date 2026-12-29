import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { normalizeCase } from '@/cases/normalizeCase';
import { validateCase } from '@/cases/schema';
import { add, dot, scale } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  buildFlowParams,
  FLOW_MASK_AR_JET,
  FLOW_MASK_TR_JET,
  sampleFlow,
  sampleTrFlow,
  trRegurgitantOrigin,
  type FlowSample,
} from './flowField';
import {
  aorticRegurgitantFrame,
  arJetCentre,
  sampleRegurgitantJets,
  trJetCentre,
} from './regurgitantJets';

const emptySample = (): FlowSample => ({ vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 });

test('schema accepts optional ar/tr jetDirectionDeg with backward-compatible omission and bounds checking', () => {
  const arBase = loadCaseById('aortic-regurgitation-severe');
  const arWithDir = validateCase({
    ...arBase,
    hemodynamics: {
      ...arBase.hemodynamics,
      regurgitation: {
        ...arBase.hemodynamics.regurgitation,
        ar: { ...arBase.hemodynamics.regurgitation.ar!, jetDirectionDeg: 25 },
      },
    },
  });
  assert.equal(arWithDir.ok, true, arWithDir.errors.join('; '));
  assert.equal(arWithDir.case?.hemodynamics.regurgitation.ar?.jetDirectionDeg, 25);

  const trBase = loadCaseById('pulmonary-hypertension-rv');
  const trWithDir = validateCase({
    ...trBase,
    hemodynamics: {
      ...trBase.hemodynamics,
      regurgitation: {
        ...trBase.hemodynamics.regurgitation,
        tr: { ...trBase.hemodynamics.regurgitation.tr!, jetDirectionDeg: -28 },
      },
    },
  });
  assert.equal(trWithDir.ok, true, trWithDir.errors.join('; '));
  assert.equal(trWithDir.case?.hemodynamics.regurgitation.tr?.jetDirectionDeg, -28);

  const invalidDir = validateCase({
    ...arBase,
    hemodynamics: {
      ...arBase.hemodynamics,
      regurgitation: {
        ar: { eroaCm2: 0.4, phtMs: 200, jetDirectionDeg: 75 },
      },
    },
  });
  assert.equal(invalidDir.ok, false);
});

test('AR diastolic centerline shows real non-cancelled AML deflection when mitral.open > 0.8 while preserving proximal VC', () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);

  const closedPhase = 0.55;
  const openPhase = 0.61;
  const peakOpenPhase = 0.64;

  const hpClosed = computeHeartPose(heart, cycleStateAt(tables, closedPhase, flow.flowPeaks));
  const hpOpen = computeHeartPose(heart, cycleStateAt(tables, openPhase, flow.flowPeaks));
  const hpPeak = computeHeartPose(heart, cycleStateAt(tables, peakOpenPhase, flow.flowPeaks));

  assert.ok(hpClosed.valves.mitral.open < 0.05, 'Expected closed mitral valve in IVRT');
  assert.ok(hpOpen.valves.mitral.open > 0.8, `Expected wide open mitral valve at phase 0.61, got ${hpOpen.valves.mitral.open}`);
  assert.ok(hpPeak.valves.mitral.open > 0.9, `Expected peak open mitral valve at phase 0.64, got ${hpPeak.valves.mitral.open}`);

  // 1. Proximal VC (along <= 0.45 cm): strictly zero deflection and exact Bernoulli speed
  for (const [phase, hp] of [[closedPhase, hpClosed], [openPhase, hpOpen], [peakOpenPhase, hpPeak]] as const) {
    const af = aorticRegurgitantFrame(flow, hp)!;
    for (const along of [0.0, 0.2, 0.45]) {
      const ctr = arJetCentre(flow, hp, along)!;
      assert.equal(ctr.shiftCm, 0, `phase ${phase} along ${along} shift must be 0`);
      assert.equal(ctr.slope, 0, `phase ${phase} along ${along} slope must be 0`);
    }
    const vj = sampleTable(tables.arFlowMlps, phase) / (100 * flow.arEroCm2);
    const neckPt = add(af.centre, scale(af.axis, -0.2));
    const fs = emptySample();
    sampleRegurgitantJets(flow, tables, hp, phase, neckPt.x, neckPt.y, neckPt.z, fs, FLOW_MASK_AR_JET);
    const axial = -dot(af.axis, { x: fs.vx, y: fs.vy, z: fs.vz });
    assert.ok(
      Math.abs(axial - vj) < 1e-5,
      `phase ${phase} VC speed drifted: ${axial.toFixed(5)} vs ${vj.toFixed(5)}`,
    );
  }

  // 2. Diastolic AML-facing bend is NOT cancelled by mitral.open > 0.8 and stays monotonically posterior
  let prevShift = 0;
  for (const along of [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]) {
    const openC = arJetCentre(flow, hpOpen, along)!;
    const closedC = arJetCentre(flow, hpClosed, along)!;
    assert.ok(openC.shiftCm < prevShift + 1e-9, `AR centerline should curve monotonically posteriorly at along=${along}`);
    assert.ok(openC.slope <= 0, `AR slope must remain non-positive (posterior/AML-directed) at along=${along}`);
    // Verify diastolic open-AML phase retains full deflection (within 10% of closed-AML phase, no 90% cancellation!)
    assert.ok(
      Math.abs(openC.shiftCm - closedC.shiftCm) < 0.05,
      `Diastolic mitral.open must not cancel AR AML bend at along=${along}: open=${openC.shiftCm.toFixed(3)} vs closed=${closedC.shiftCm.toFixed(3)}`,
    );
    prevShift = openC.shiftCm;
  }
  const open2 = arJetCentre(flow, hpOpen, 2.0)!;
  const open4 = arJetCentre(flow, hpOpen, 4.0)!;
  assert.ok(open2.shiftCm <= -0.10, `Expected real AML deflection <= -0.10 cm at along=2.0 cm, got ${open2.shiftCm.toFixed(3)}`);
  assert.ok(open4.shiftCm <= -0.22, `Expected real AML deflection <= -0.22 cm at along=4.0 cm, got ${open4.shiftCm.toFixed(3)}`);

  // 3. Peak-diastole open-AML outflow-face Coandă glide clears the protruding AML tip without exceeding vj
  const afPeak = aorticRegurgitantFrame(flow, hpPeak)!;
  const ax = afPeak.axis;
  const bx0 = -ax.x * ax.y, by0 = 1 - ax.y * ax.y, bz0 = -ax.z * ax.y;
  const bLen = Math.hypot(bx0, by0, bz0);
  const bu = { x: bx0 / bLen, y: by0 / bLen, z: bz0 / bLen };
  const tipInfo = arJetCentre(flow, hpPeak, 3.0)!;
  assert.ok(tipInfo.amlTipD > 0.3, `Expected protruding open AML tip at phase 0.64, got ${tipInfo.amlTipD.toFixed(2)}`);
  const glidePt = add(
    add(afPeak.centre, scale(ax, -tipInfo.amlTipAlong)),
    scale(bu, tipInfo.amlTipD + 0.22),
  );
  const vjPeak = sampleTable(tables.arFlowMlps, peakOpenPhase) / (100 * flow.arEroCm2);
  const fsGlide = emptySample();
  sampleRegurgitantJets(flow, tables, hpPeak, peakOpenPhase, glidePt.x, glidePt.y, glidePt.z, fsGlide, FLOW_MASK_AR_JET);
  const glideSpeed = Math.hypot(fsGlide.vx, fsGlide.vy, fsGlide.vz);
  assert.ok(
    fsGlide.present === 1 && glideSpeed > 0.6 && glideSpeed <= vjPeak + 1e-6,
    `Expected Coanda outflow-face glide over open AML tip (0.6 < v <= ${vjPeak.toFixed(2)}), got ${glideSpeed.toFixed(2)} m/s`,
  );
});

test('eccentric AR (jetDirectionDeg) attaches along measured IVS or posterior LV boundary without myocardial bleed', () => {
  const base = loadCaseById('aortic-regurgitation-severe');
  const { heart, tables, thorax } = buildCaseModels(base, REST_PATIENT);
  const phase = 0.61;

  for (const dirDeg of [38, -38] as const) {
    const eccCase = {
      ...base,
      hemodynamics: {
        ...base.hemodynamics,
        regurgitation: {
          ar: { ...base.hemodynamics.regurgitation.ar!, jetDirectionDeg: dirDeg },
        },
      },
    };
    const flow = buildFlowParams(eccCase, heart, tables, thorax);
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));

    // Proximal VC (<= 0.45 cm) stays invariant
    assert.equal(arJetCentre(flow, hp, 0.2)!.shiftCm, 0);
    assert.equal(arJetCentre(flow, hp, 0.45)!.shiftCm, 0);

    // Downstream jet steers strongly in declared direction and attaches cleanly to the measured endocardial wall
    const c2 = arJetCentre(flow, hp, 2.0)!;
    const maxAttach = Math.max(
      ...[2.0, 2.5, 3.0, 3.5, 4.0, 4.5].map((al) => arJetCentre(flow, hp, al)!.wallAttach),
    );
    const c35 = arJetCentre(flow, hp, 3.5)!;
    if (dirDeg > 0) {
      assert.ok(c2.shiftCm > 0.7, `Anterior eccentric AR should deflect toward IVS (+bu), got ${c2.shiftCm.toFixed(3)}`);
      assert.ok(maxAttach > 0.35, `Anterior eccentric AR should attach along IVS, got maxAttach=${maxAttach.toFixed(2)}`);
    } else {
      assert.ok(c2.shiftCm < -0.7, `Posterior eccentric AR should deflect toward AML/posterior LV (−bu), got ${c2.shiftCm.toFixed(3)}`);
      assert.ok(maxAttach > 0.35, `Posterior eccentric AR should attach along posterior wall, got maxAttach=${maxAttach.toFixed(2)}`);
    }

    // Centerline stays strictly out of myocardium along the wall-attached trajectory, and never bleeds into RV/LA
    const tissue = makeSample();
    for (const al of [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]) {
      const pt = arJetCentre(flow, hp, al)!;
      const hit = classifyHeart(heart, hp, pt.x + hp.swingX, pt.y, pt.z, tissue);
      assert.ok(
        hit && tissue.tissue !== Tissue.Myocardium,
        `Eccentric AR (${dirDeg} deg) centerline must stay clear of myocardium at along=${al} (got tissue=${tissue.tissue}, st=${tissue.structure})`,
      );
    }
    const rvFs = emptySample();
    sampleFlow(flow, tables, hp, phase, c35.x + hp.swingX, c35.y, c35.z, rvFs, Structure.RvCavity);
    assert.ok(rvFs.dispersion <= 0.12, 'Eccentric AR jet must never contaminate RvCavity');
    const laFs = emptySample();
    sampleFlow(flow, tables, hp, phase, c35.x + hp.swingX, c35.y, c35.z, laFs, Structure.LaCavity);
    assert.ok(laFs.dispersion <= 0.12, 'Eccentric AR jet must never contaminate LaCavity');
  }
});

test('severe TR exhibits smooth boundary-registered IAS Coanda deflection while preserving proximal VC and peak velocity', () => {
  const c = loadCaseById('pulmonary-hypertension-rv');
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const phase = 0.28;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const orig = trRegurgitantOrigin(flow, hp);
  const vmax = sampleTable(tables.trVelocityMps, phase);

  // 1. Proximal VC (dzj <= 0.45 cm): strictly straight along −z with exact vmax
  for (const dzj of [0.0, 0.2, 0.45]) {
    const ctr = trJetCentre(flow, hp, orig.x, orig.y, orig.z, dzj, orig.annZ);
    assert.equal(ctr.shiftXCm, 0, `TR VC shiftX must be 0 at dzj=${dzj}`);
    assert.equal(ctr.slopeX, 0, `TR VC slopeX must be 0 at dzj=${dzj}`);
  }
  const vcFs = emptySample();
  sampleTrFlow(flow, tables, hp, phase, orig.x, orig.y, orig.z - 0.2, vcFs, FLOW_MASK_TR_JET, Structure.RaCavity);
  assert.ok(
    Math.abs(-vcFs.vz - vmax) / vmax < 0.03 && Math.abs(vcFs.vx) < 1e-6,
    `TR VC velocity must preserve exact vmax along −z: got (${vcFs.vx.toFixed(3)}, ${vcFs.vz.toFixed(3)}) vs -${vmax.toFixed(3)}`,
  );

  // 2. Mid-to-distal RA: strong smooth deflection toward IAS (+x), boundary attachment, and RA roof containment
  const c3 = trJetCentre(flow, hp, orig.x, orig.y, orig.z, 3.0, orig.annZ);
  const c4 = trJetCentre(flow, hp, orig.x, orig.y, orig.z, 4.0, orig.annZ);
  const c45 = trJetCentre(flow, hp, orig.x, orig.y, orig.z, 4.5, orig.annZ);
  const c5 = trJetCentre(flow, hp, orig.x, orig.y, orig.z, 5.0, orig.annZ);

  assert.equal(c4.hasWall, true, 'PH TR should register the active RA endocardial boundary');
  assert.ok(c3.shiftXCm > 0.55, `Expected mid-RA IAS deflection > 0.55 cm at dzj=3.0, got ${c3.shiftXCm.toFixed(3)}`);
  assert.ok(c4.shiftXCm > 1.35, `Expected distal-RA IAS deflection > 1.35 cm at dzj=4.0, got ${c4.shiftXCm.toFixed(3)}`);
  assert.ok(c45.wallAttach > 0.2, `Expected IAS Coanda wall attachment at dzj=4.5, got ${c45.wallAttach.toFixed(2)}`);
  assert.ok(c5.wallAttach > 0.8 && c5.slopeX < 0, `Expected RA-roof Coanda turn-in at dzj=5.0, got attach=${c5.wallAttach.toFixed(2)}, slope=${c5.slopeX.toFixed(2)}`);

  // Centerline stays strictly inside the measured IAS boundary at every RA station
  for (const dzj of [1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0]) {
    const ctr = trJetCentre(flow, hp, orig.x, orig.y, orig.z, dzj, orig.annZ);
    assert.ok(ctr.x < ctr.wallX - 0.2, `TR centerline must stay inside IAS boundary at dzj=${dzj}: x=${ctr.x.toFixed(2)} vs wallX=${ctr.wallX.toFixed(2)}`);
  }

  // 3. Attached IAS Coanda wall sheet carries real velocity just inside the IAS endocardium without bleeding into IAS/LA
  const tissue = makeSample();
  let wallHits = 0;
  for (const dzj of [3.5, 4.0, 4.5]) {
    const ctr = trJetCentre(flow, hp, orig.x, orig.y, orig.z, dzj, orig.annZ);
    const px = ctr.wallX - 0.28;
    const pz = orig.z - dzj;
    const hit = classifyHeart(heart, hp, px + hp.swingX, orig.y, pz, tissue);
    assert.ok(hit && tissue.tissue === Tissue.Blood && tissue.structure === Structure.RaCavity,
      `Wall-standoff point at dzj=${dzj} must lie in RaCavity blood`);
    const fs = emptySample();
    sampleFlow(flow, tables, hp, phase, px + hp.swingX, orig.y, pz, fs, Structure.RaCavity);
    const speed = Math.hypot(fs.vx, fs.vy, fs.vz);
    assert.ok(speed <= vmax + 1e-6, `TR wall-jet speed (${speed.toFixed(2)}) must never exceed vmax (${vmax.toFixed(2)})`);
    if (fs.present === 1 && speed > 0.65) wallHits++;

    // Sampling on the LA/IAS side must remain completely isolated
    const laFs = emptySample();
    sampleFlow(flow, tables, hp, phase, ctr.wallX + 0.35 + hp.swingX, orig.y, pz, laFs, Structure.LaCavity);
    assert.ok(laFs.dispersion <= 0.12, `TR IAS Coanda sheet must never contaminate LaCavity at dzj=${dzj}`);
  }
  assert.equal(wallHits, 3, 'Expected strong attached IAS Coanda velocity across mid-to-distal RA');
});

test('eccentric TR (jetDirectionDeg) supports both IAS-hugging (+) and lateral-wall (−) Coanda attachment', () => {
  const base = loadCaseById('pulmonary-hypertension-rv');
  const { heart, tables, thorax } = buildCaseModels(base, REST_PATIENT);
  const phase = 0.28;

  const medFlow = buildFlowParams(
    {
      ...base,
      hemodynamics: {
        ...base.hemodynamics,
        regurgitation: { tr: { eroaCm2: 0.3, jetDirectionDeg: 28 } },
      },
    },
    heart,
    tables,
    thorax,
  );
  const latFlow = buildFlowParams(
    {
      ...base,
      hemodynamics: {
        ...base.hemodynamics,
        regurgitation: { tr: { eroaCm2: 0.3, jetDirectionDeg: -28 } },
      },
    },
    heart,
    tables,
    thorax,
  );
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase, medFlow.flowPeaks));
  const orig = trRegurgitantOrigin(medFlow, hp);

  // Proximal VC invariant for both
  assert.equal(trJetCentre(medFlow, hp, orig.x, orig.y, orig.z, 0.3, orig.annZ).shiftXCm, 0);
  assert.equal(trJetCentre(latFlow, hp, orig.x, orig.y, orig.z, 0.3, orig.annZ).shiftXCm, 0);

  // Medial eccentric TR attaches early onto the IAS (+x)
  const med3 = trJetCentre(medFlow, hp, orig.x, orig.y, orig.z, 3.0, orig.annZ);
  assert.ok(med3.shiftXCm > 1.8 && med3.wallAttach > 0.3, `Expected early IAS attachment for +28 deg TR, got shift=${med3.shiftXCm.toFixed(2)}, attach=${med3.wallAttach.toFixed(2)}`);

  // Lateral eccentric TR curves toward and attaches onto the lateral RA free wall (−x)
  const lat4 = trJetCentre(latFlow, hp, orig.x, orig.y, orig.z, 4.0, orig.annZ);
  assert.ok(lat4.shiftXCm < -1.0 && lat4.wallAttach > 0.45, `Expected lateral RA wall attachment for -28 deg TR at dzj=4.0, got shift=${lat4.shiftXCm.toFixed(2)}, attach=${lat4.wallAttach.toFixed(2)}`);
  assert.ok(lat4.x > lat4.wallX + 0.15, `Lateral eccentric TR must stay inside lateral RA wall: x=${lat4.x.toFixed(2)} vs wallX=${lat4.wallX.toFixed(2)}`);
});

test('normalizeCase preserves optional AR and TR jetDirectionDeg in exact parity with validateCase', () => {
  const arBase = loadCaseById('aortic-regurgitation-severe');
  const arWithDir = {
    ...arBase,
    hemodynamics: {
      ...arBase.hemodynamics,
      regurgitation: {
        ...arBase.hemodynamics.regurgitation,
        ar: { ...arBase.hemodynamics.regurgitation!.ar!, jetDirectionDeg: -22 },
      },
    },
  };
  const arValidated = validateCase(arWithDir);
  assert.equal(arValidated.ok, true);
  if (arValidated.ok) {
    assert.deepEqual(normalizeCase(arWithDir), arValidated.case);
    assert.equal(normalizeCase(arWithDir).hemodynamics.regurgitation?.ar?.jetDirectionDeg, -22);
  }

  const trBase = loadCaseById('pulmonary-hypertension-rv');
  const trWithDir = {
    ...trBase,
    hemodynamics: {
      ...trBase.hemodynamics,
      regurgitation: {
        ...trBase.hemodynamics.regurgitation,
        tr: { ...trBase.hemodynamics.regurgitation!.tr!, jetDirectionDeg: 28 },
      },
    },
  };
  const trValidated = validateCase(trWithDir);
  assert.equal(trValidated.ok, true);
  if (trValidated.ok) {
    assert.deepEqual(normalizeCase(trWithDir), trValidated.case);
    assert.equal(normalizeCase(trWithDir).hemodynamics.regurgitation?.tr?.jetDirectionDeg, 28);
  }
});
