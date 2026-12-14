import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { anchorsCached, computeHeartPose } from './heartModel';
import { rvCrescent, rvRadii, rvTrabecularDepth } from './rv';
import { classifyChambers } from './classify';
import { LAA_BASE_X_FRAC, LAA_BASE_Y_FRAC } from './atrialAppendages';
import { atrialScale } from './classify/atriaVessels';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure, Tissue } from './tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl, type ProbeControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { applyConsole } from '@/simulator/renderer/postprocess/consolePipeline';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import {
  REFRACT_COMP_SUPPRESS,
  REFRACT_MAX_TOTAL_NP,
  refractionEdgeLossNp,
} from '@/simulator/renderer/acoustic/acoustics';
import { beamMarch } from '@/simulator/renderer/procedural/beamMarch';
import { add, scale } from '@/core/vec3';

const REVIEW_A5C_PROBE: ProbeControl = {
  grip: {
    rotationDeg: 126.5,
    tiltDeg: 28,
    rockDeg: -16.5,
    orientation: {
      x: 0.23209152778008507,
      y: 0.15112820480953648,
      z: 0.8418623382730539,
      w: 0.4632079358572984,
    },
  },
  u: 9.451883121036532,
  v: -5.362581623887492,
  rotationDeg: 126.5,
  tiltDeg: 32.25,
  rockDeg: -16.5,
  pressure: 0.6,
};

test('RV outer epicardial contour is smooth while endocardial trabeculae remain inside the lumen', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, tables } = buildCaseModels(c, REST_PATIENT);
  const A = anchorsCached(heart);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0.72));
  const rad = new Float64Array(4);
  const cres = new Float64Array(4);
  const q = makeSample();
  const az = Math.PI; // mid RV free wall
  let maxErr = 0;
  let maxTrab = 0;
  const epiRadii: number[] = [];
  for (let z = 1.5; z <= 7.0; z += 0.25) {
    rvRadii(heart, A, hp.prof, hp.thickK, hp.zAnn, hp.lengthNow, hp.tvZ, hp.state.contraction, hp.septalShiftCm, hp.rvCollapse, az, z, rad, hp.rvRadialTvZ);
    const r = rad[2]!;
    rvCrescent(heart, hp, A, -r, 0, z, az, cres);
    const L = heart.lv.lengthCm;
    const expectedDrop = z > 0.25 * L ? 0.12 * Math.min(1, (z - 0.25 * L) / (0.35 * L)) ** 2 : 0;
    maxErr = Math.max(maxErr, Math.abs(cres[2]! - (rad[2]! - expectedDrop)));
    maxTrab = Math.max(maxTrab, rvTrabecularDepth(z, L, az));
    // Also probe the classified outer RvWall boundary directly along -x
    let outerR = 0;
    for (let rx = rad[0]!; rx <= rad[2]! + 0.8; rx += 0.02) {
      if (classifyChambers(heart, hp, -rx + hp.swingX, 0, z, q) && q.structure === Structure.RvWall) {
        outerR = rx;
      }
    }
    if (outerR > 0) epiRadii.push(outerR);
  }
  let maxSecondDiff = 0;
  for (let i = 1; i + 1 < epiRadii.length; i++) {
    maxSecondDiff = Math.max(maxSecondDiff, Math.abs(epiRadii[i - 1]! - 2 * epiRadii[i]! + epiRadii[i + 1]!));
  }
  assert.ok(maxErr < 1e-6, `Expected smooth epicardial RV contour without ±2.5 mm noise, maxErr=${maxErr}`);
  assert.ok(maxSecondDiff < 0.08, `Expected smooth classified RV epicardium (2nd diff < 0.8 mm), got ${maxSecondDiff.toFixed(3)} cm`);
  assert.ok(maxTrab > 0.08, `Expected endocardial RV trabeculae inside the lumen, maxTrab=${maxTrab}`);
});

test('beamMarch caps grazing refraction, preserves spatial compounding relief, and decays across homogeneous gaps', () => {
  const lines = 5;
  const samples = 200;
  const spec = { lines, samples, depthCm: 12, sectorRad: 1.0, focusCm: 8, elevationSamples: 1 };
  const n = lines * samples;
  const re = new Float32Array(n).fill(1);
  const im = new Float32Array(n);
  const tr0 = new Float32Array(n);
  const tr1 = new Float32Array(n);
  const ti = new Uint8Array(n);
  const atten = new Float32Array(n); // zero intrinsic attenuation to isolate refraction loss
  const prefix = new Float32Array((lines + 1) * samples);
  // Central line is Pericardium flanked by Fat for the full 12 cm depth (maximally grazing edge)
  for (let li = 0; li < lines; li++) {
    for (let si = 0; si < samples; si++) {
      ti[li * samples + si] = li === 2 ? Tissue.Pericardium : Tissue.Fat;
    }
  }
  const dr = spec.depthCm / samples;
  const uncappedTotal = samples * refractionEdgeLossNp(Tissue.Pericardium, Tissue.Fat, Tissue.Fat, dr, 0);
  assert.ok(uncappedTotal > 5, `Precondition: uncapped grazing edge would lose >40 dB (${uncappedTotal.toFixed(2)} Np)`);

  beamMarch(re, im, tr0, ti, atten, spec, 1, prefix, 1, null, 0);
  const deep0 = tr0[2 * samples + samples - 1]!;
  const exp0 = Math.exp(-REFRACT_MAX_TOTAL_NP);
  assert.ok(Math.abs(deep0 - exp0) < 0.02, `Expected comp=0 saturation near ${exp0.toFixed(3)}, got ${deep0.toFixed(4)}`);

  // Spatial compounding = 1 must still cut the per-interface refractive shadow in half
  beamMarch(re, im, tr1, ti, atten, spec, 1, prefix, 1, null, 1);
  const deep1 = tr1[2 * samples + samples - 1]!;
  const exp1 = Math.exp(-REFRACT_MAX_TOTAL_NP * (1 - REFRACT_COMP_SUPPRESS));
  assert.ok(deep1 > deep0 + 0.1, `Expected compounding to reduce capped edge shadow (${deep1.toFixed(3)} > ${deep0.toFixed(3)})`);
  assert.ok(deep1 <= exp1 + 0.05, `Expected comp=1 shadow near ${exp1.toFixed(3)}, got ${deep1.toFixed(4)}`);

  // Two separate grazing interfaces separated by 4 cm of homogeneous blood must both cast subtle edge shadows
  for (let li = 0; li < lines; li++) {
    for (let si = 0; si < samples; si++) {
      const inEdge = si < 30 || si >= 100;
      ti[li * samples + si] = inEdge && li === 2 ? Tissue.Pericardium : inEdge ? Tissue.Fat : Tissue.Blood;
    }
  }
  const trGap = new Float32Array(n);
  beamMarch(re, im, trGap, ti, atten, spec, 1, prefix, 1, null, 0);
  const midGap = trGap[2 * samples + 95]!;
  const afterSecond = trGap[2 * samples + samples - 1]!;
  assert.ok(afterSecond < midGap * 0.72, `Expected second deep interface to cast fresh edge shadow (${afterSecond.toFixed(3)} < ${(midGap * 0.72).toFixed(3)})`);
});

test('A5C clinical fidelity: clean anechoic LA (mean & p90), open dilated LAA ostium, compact RA, zero fused SVC', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const phase = 0.7243431195949636;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const bm = beamFrameFromPose(poseFromControl(thorax, REVIEW_A5C_PROBE), 1);
  const reviewSettings = {
    ...DEFAULT_ACQUISITION,
    depthCm: 16,
    sectorDeg: 100,
    gainDb: -4,
    tgcDb: [0, -2, 6, 6, 1, -4, -6, -6] as [number, number, number, number, number, number, number, number],
    dynamicRangeDb: 70,
    frequencyMHz: 2.5,
    harmonics: true,
    focusCm: 9,
    persistence: 0.35,
    sri: 0.35,
    spatialCompound: 0.4,
    grayMap: 'clinical' as const,
  };
  const neutralSettings = {
    ...reviewSettings,
    gainDb: 0,
    tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] as [number, number, number, number, number, number, number, number],
  };

  for (const [label, settings, maxMean, maxP50, maxP90] of [
    ['review-tgc', reviewSettings, 66, 64, 101],
    ['neutral-tgc', neutralSettings, 96, 92, 139],
  ] as const) {
    const spec = polarSpecFor(settings, 'high');
    const polar = allocPolarFrame(spec);
    new ProceduralSliceRenderer().render(
      { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, settings, { bloodFrame: 0 }) },
      bm,
      spec,
      phase,
      polar,
    );
    const display = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(polar, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, display);

    const laVals: number[] = [];
    let svcVisible = 0;
    for (let i = 0; i < polar.structure.length; i++) {
      if (polar.structure[i] === Structure.LaCavity) laVals.push(display[i]!);
      if (polar.structure[i] === Structure.Svc && polar.transmission[i]! > 1e-4) svcVisible++;
    }
    assert.ok(laVals.length > 500, `${label}: expected visible LA cavity in A5C, got ${laVals.length}`);
    laVals.sort((a, b) => a - b);
    const laMean = laVals.reduce((s, v) => s + v, 0) / laVals.length;
    const laP50 = laVals[laVals.length >> 1]!;
    const laP90 = laVals[Math.floor(0.9 * (laVals.length - 1))]!;
    assert.ok(laMean < maxMean, `${label}: LA mean ${laMean.toFixed(1)} >= ${maxMean}`);
    assert.ok(laP50 < maxP50, `${label}: LA p50 ${laP50} >= ${maxP50}`);
    assert.ok(laP90 < maxP90, `${label}: LA p90 ${laP90} >= ${maxP90} (anterior-wall double contour halo)`);
    assert.equal(svcVisible, 0, `${label}: expected no fused SVC lumen protruding below RA in A5C, got ${svcVisible}`);
  }

  // Canonical A5C must also show zero protruding SVC lumen
  const canonBm = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a5c'), heart, thorax)), 1);
  const canonSpec = polarSpecFor(reviewSettings, 'high');
  const canonPolar = allocPolarFrame(canonSpec);
  new ProceduralSliceRenderer().render(
    { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, reviewSettings, { bloodFrame: 0 }) },
    canonBm,
    canonSpec,
    phase,
    canonPolar,
  );
  let canonSvc = 0;
  for (let i = 0; i < canonPolar.structure.length; i++) {
    if (canonPolar.structure[i] === Structure.Svc && canonPolar.transmission[i]! > 1e-4) canonSvc++;
  }
  assert.equal(canonSvc, 0, `Canonical A5C should not show protruding SVC below RA, got ${canonSvc}`);

  // Verify RA lateral edge (cavity and wall) stays flush with RV free wall (no >0.3 cm outward ballooning)
  const cls = sceneClassifier({ heart, thorax, heartPose: hp });
  const q = makeSample();
  let raMinX = 99, rvMinX = 99;
  for (let y = 5; y <= 14; y += 0.2) {
    for (let x = -8; x <= -1; x += 0.1) {
      const pT = add(bm.origin, add(scale(bm.forward, y), scale(bm.lateral, x)));
      cls(pT.x, pT.y, pT.z, q);
      if (q.structure === Structure.RaCavity || q.structure === Structure.RaWall) raMinX = Math.min(raMinX, x);
      if (q.structure === Structure.RvCavity || q.structure === Structure.RvWall) rvMinX = Math.min(rvMinX, x);
    }
  }
  assert.ok(
    raMinX >= rvMinX - 0.3,
    `RA lateral contour (${raMinX.toFixed(2)} cm) should not balloon past RV contour (${rvMinX.toFixed(2)} cm)`,
  );

  // Dilated LA (mitral stenosis) at end-diastole: LAA ostium must open directly into blood without a LaWall septum
  const ms = loadCaseById('mitral-stenosis-severe');
  const msModels = buildCaseModels(ms, REST_PATIENT);
  const msEd = computeHeartPose(msModels.heart, cycleStateAt(msModels.tables, 0));
  const msA = anchorsCached(msModels.heart);
  const bo = atrialScale(msEd.laBooster, msA.laReservoir, msEd.state.contraction);
  const czL = (msA.laCenter.z - msA.laR.z + msEd.zAnn + 0.25) / 2;
  const x0 = msA.laCenter.x + msA.laR.x * bo * LAA_BASE_X_FRAC;
  const y0 = msA.laCenter.y + msA.laR.y * bo * LAA_BASE_Y_FRAC;
  const hit = classifyChambers(msModels.heart, msEd, x0 + msEd.swingX, y0, czL + 0.4, q);
  assert.ok(
    hit && q.tissue === Tissue.Blood && (q.structure === Structure.LaCavity || q.structure === Structure.LaAppendage),
    `Dilated LA LAA ostium at ED must stay open blood, got structure=${q.structure}, tissue=${q.tissue}`,
  );
});
