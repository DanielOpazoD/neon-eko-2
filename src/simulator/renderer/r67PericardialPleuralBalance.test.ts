import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue, TISSUE_PROPS } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  PERI_BLOOD_ENHANCE_EXP,
  PERI_BLOOD_ENHANCE_MIN_GAIN,
  EFFUSION_ENHANCE_KNEE,
  EFFUSION_ENHANCE_SLOPE,
  effusionEnhanceCap,
  periBloodEnhanceGain,
  pleuralBloodEnhanceGain,
  TRANSMISSION_FLOOR,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_B_MAIN, GLSL_PASS_L_MAIN } from './gpu/glslPasses';
import {
  applyConsole,
  consoleCompensationAtDepths,
  createConsoleState,
  NO_ARTIFACTS,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import {
  allocPolarFrame,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type AcquisitionSettings,
} from './types';

function renderHigh(
  caseId: string,
  view: Parameters<typeof getViewTarget>[0],
  phase: number,
  acqOverrides: Partial<AcquisitionSettings> = {},
) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const beam = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget(view), heart, thorax)),
    1,
  );
  const acq: AcquisitionSettings = {
    ...DEFAULT_ACQUISITION,
    persistence: 0,
    ...acqOverrides,
  };
  const spec = polarSpecFor(acq, 'high');
  const scene = {
    heart,
    heartPose: hp,
    thorax,
    physics: { ...scenePhysicsFor(c, acq), seed: c.seed },
  };
  const renderer = new ProceduralSliceRenderer();
  const frame = allocPolarFrame(spec);
  renderer.render(scene, beam, spec, phase, frame);
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, acq, createConsoleState(c.seed), display, NO_ARTIFACTS);
  return { c, scene, beam, acq, spec, renderer, frame, display };
}

function regionStats(
  frame: ReturnType<typeof renderHigh>['frame'],
  display: Uint8ClampedArray,
  pred: (st: number, ti: number, rCm: number, li: number, si: number) => boolean,
) {
  const vals: number[] = [];
  const dr = frame.spec.depthCm / frame.spec.samples;
  for (let li = 0; li < frame.spec.lines; li++) {
    for (let si = 0; si < frame.spec.samples; si++) {
      const i = li * frame.spec.samples + si;
      if (pred(frame.structure[i]!, frame.tissue[i]!, (si + 0.5) * dr, li, si)) {
        vals.push(display[i]!);
      }
    }
  }
  vals.sort((a, b) => a - b);
  const n = vals.length;
  const p = (q: number) => (n ? vals[Math.min(n - 1, Math.floor(q * (n - 1)))]! : 0);
  const gt240 = n ? vals.filter((v) => v >= 240).length / n : 0;
  return { n, p50: p(0.5), p90: p(0.9), max: n ? vals[n - 1]! : 0, gt240 };
}

describe('R67 · Pericardial & Posterior Pleural Radiometric Balance (CPU↔WebGL2 1:1)', () => {
  it('exports periBloodEnhanceGain & pleuralBloodEnhanceGain with exact bounds, NaN safety, and 1:1 GLSL/Pass-L/Pass-B contracts', () => {
    assert.ok(PERI_BLOOD_ENHANCE_EXP > 0.7 && PERI_BLOOD_ENHANCE_EXP <= 1.2);
    assert.ok(PERI_BLOOD_ENHANCE_MIN_GAIN >= 0.15 && PERI_BLOOD_ENHANCE_MIN_GAIN < 0.4);
    assert.equal(TISSUE_PROPS[Tissue.Pericardium]!.specular, 0.15);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.PERI_BLOOD_ENHANCE_EXP, PERI_BLOOD_ENHANCE_EXP);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.PERI_BLOOD_ENHANCE_MIN_GAIN, PERI_BLOOD_ENHANCE_MIN_GAIN);

    // Exact unity outside enhancement, invalid softRef, or NaN
    assert.equal(periBloodEnhanceGain(0.01, 0.01, 0), 1);
    assert.equal(periBloodEnhanceGain(0.005, 0.01, 0), 1);
    assert.equal(periBloodEnhanceGain(0.03, 0, 0), 1);
    assert.equal(periBloodEnhanceGain(0.03, -0.01, 0), 1);
    assert.equal(periBloodEnhanceGain(Number.NaN, 0.01, 0), 1);
    assert.equal(periBloodEnhanceGain(0.03, Number.NaN, 0), 1);
    assert.equal(periBloodEnhanceGain(0.03, 0.01, Number.NaN), 1);
    assert.equal(periBloodEnhanceGain(TRANSMISSION_FLOOR, Math.max(TRANSMISSION_FLOOR, 1e-6), 0), 1);

    // Monotonic transverse damping bounded by PERI_BLOOD_ENHANCE_MIN_GAIN across |dz| <= 0.55, exact 1.0 in apical views
    const g2 = periBloodEnhanceGain(0.02, 0.01, 0);
    const g4 = periBloodEnhanceGain(0.04, 0.01, 0);
    const gLa = periBloodEnhanceGain(0.04, 0.01, 0.48);
    const gMax = periBloodEnhanceGain(1.0, 0.01, 0);
    const gApical = periBloodEnhanceGain(0.04, 0.01, 0.92);
    assert.ok(g2 < 0.6 && g2 > g4, `expected monotonic transverse damping: g2=${g2}, g4=${g4}`);
    assert.equal(gLa, g4, 'PLAX LA/DescAo sector angle (|dz|=0.48) must receive full transverse damping');
    assert.ok(Math.abs(gMax - PERI_BLOOD_ENHANCE_MIN_GAIN) < 1e-12);
    assert.equal(gApical, 1, 'apical views (|dz|>=0.87) must stay exact 1.0');

    // pleuralBloodEnhanceGain applies focus-normalized far-field focusingGain for r > focus in transverse views, exact 1.0 in apical
    assert.equal(pleuralBloodEnhanceGain(0.04, 0.01, 0.92, 15, 9), 1);
    assert.equal(pleuralBloodEnhanceGain(0.04, 0.01, 0, 8, 9), g4);
    const gDeep = pleuralBloodEnhanceGain(0.04, 0.01, 0, 15, 9);
    assert.ok(gDeep < g4 * 0.55, `deep PLAX pleura at 15 cm (${gDeep}) must shed its far-field diffraction boost`);
    // C0 continuity across rCm = focusCm at any focus setting (4..14 cm)
    for (const f of [4, 6, 8, 9, 12, 14]) {
      const below = pleuralBloodEnhanceGain(0.04, 0.01, 0, f - 1e-4, f);
      const above = pleuralBloodEnhanceGain(0.04, 0.01, 0, f + 1e-4, f);
      assert.ok(Math.abs(above - below) < 1e-3, `continuity cliff at focus=${f}cm: ${below} vs ${above}`);
    }

    // 1:1 GLSL contracts: mirrors, seenFluid packing in Pass L, decoding, smooth LaWall *=, and margin qPlGain in Pass B
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: periBloodEnhanceGain/);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: pleuralBloodEnhanceGain/);
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: effusionEnhanceCap/);
    assert.match(GLSL_GENERATED, /float\s+periBloodEnhanceGain\s*\(/);
    assert.match(GLSL_GENERATED, /float\s+pleuralBloodEnhanceGain\s*\(/);
    assert.match(GLSL_GENERATED, /float\s+effusionEnhanceCap\s*\(/);
    // effusionEnhanceCap stays exact 1.0 through PLAX/PSAX-PM ratios (<= knee) and softly caps extreme A2C ratios
    assert.equal(effusionEnhanceCap(0.03, 0.01), 1);
    assert.equal(effusionEnhanceCap(EFFUSION_ENHANCE_KNEE * 0.01, 0.01), 1);
    assert.equal(effusionEnhanceCap(Number.NaN, 0.01), 1);
    assert.equal(effusionEnhanceCap(0.1, 0), 1);
    const cap15 = effusionEnhanceCap(0.15, 0.01);
    assert.ok(cap15 > 0.3 && cap15 < 0.5, `expected soft cap at 15x fluid ratio, got ${cap15}`);
    // Combining with min(echoGain, max(echoGain, 1) * cap) preserves atrial recovery (>1) below the knee
    // while preventing double-compression of LV myocardium (<1) above the knee.
    const atrialBoost = 1.3;
    assert.equal(Math.min(atrialBoost, Math.max(atrialBoost, 1) * effusionEnhanceCap(0.008, 0.01)), atrialBoost);
    const lvDamped = 0.45;
    assert.equal(Math.min(lvDamped, Math.max(lvDamped, 1) * effusionEnhanceCap(0.08, 0.01)), lvDamped);
    assert.ok(EFFUSION_ENHANCE_KNEE >= 4 && EFFUSION_ENHANCE_SLOPE > 0 && EFFUSION_ENHANCE_SLOPE < 0.5);
    assert.match(GLSL_PASS_L_MAIN, /if\s*\(tCur\s*==\s*T_FLUID\)\s*seenFluid\s*=\s*true;/);
    assert.match(GLSL_PASS_L_MAIN, /dead\s*\+\s*\(seenFluid\s*\?\s*0\.25\s*:\s*0\.0\)/);
    assert.match(GLSL_PASS_B_MAIN, /bool\s+seenFluid\s*=\s*\(dL\.x\s*-\s*\(dead\s*\?\s*1\.0\s*:\s*0\.0\)\)\s*>\s*0\.125;/);
    assert.match(
      GLSL_PASS_B_MAIN,
      /echoGain\s*=\s*min\(echoGain,\s*max\(echoGain,\s*1\.0\)\s*\*\s*effusionEnhanceCap\(transmission,\s*effSoftRef\)\)/,
    );
    assert.match(GLSL_PASS_B_MAIN, /echoGain\s*\*=\s*lvBloodEnhanceGain\(transmission,\s*softRef,\s*dhzA\)/);
    assert.match(GLSL_PASS_B_MAIN, /qPlGain\s*=\s*pleuralBloodEnhanceGain\(qEntryT/);
    assert.match(GLSL_PASS_B_MAIN, /qPlGain\s*=\s*effusionEnhanceCap\(qEntryT,\s*qSoftRef\)/);
  });

  it('tames excessive pericardial/pleural/DescAo glare across PLAX, PSAX-PM, and dilated HFrEF while preserving effusion enhancement & apical invariance', () => {
    // 1. Normal PLAX ED DR 70 & DR 54 (NR1)
    const plax70 = renderHigh('normal-excellent-window', 'plax', 0.0, { dynamicRangeDb: 70, neuralRefiner: 1 });
    const plax54 = renderHigh('normal-excellent-window', 'plax', 0.0, { dynamicRangeDb: 54, neuralRefiner: 1 });

    const peri70 = regionStats(plax70.frame, plax70.display, (_s, t, r) => t === Tissue.Pericardium && r > 7.5);
    const inf70 = regionStats(plax70.frame, plax70.display, (s) => s === Structure.LvWallInferior);
    const dao70 = regionStats(
      plax70.frame,
      plax70.display,
      (s, t) => s === Structure.DescendingAorta && t === Tissue.VesselWall,
    );
    const pleu70 = regionStats(plax70.frame, plax70.display, (_s, t, r) => t === Tissue.Lung && r > 9.0);
    const peri54 = regionStats(plax54.frame, plax54.display, (_s, t, r) => t === Tissue.Pericardium && r > 7.5);

    assert.ok(peri70.n > 100 && dao70.n > 40);
    assert.ok(
      peri70.p50 >= inf70.p50 + 12 && peri70.p50 <= 170 && peri70.p90 <= 212 && peri70.gt240 <= 0.02,
      `PLAX DR70 PERI=${peri70.p50}[p90=${peri70.p90},>=240:${(peri70.gt240 * 100).toFixed(1)}%] should be crisp without glare above INF=${inf70.p50}`,
    );
    assert.ok(
      dao70.p90 <= 185 && dao70.max <= 230,
      `PLAX DR70 DescendingAorta wall p90=${dao70.p90}, max=${dao70.max} must not clip chalk-white`,
    );
    assert.ok(
      pleu70.gt240 <= 0.02,
      `PLAX DR70 deep cardiac-backed lung >=240:${(pleu70.gt240 * 100).toFixed(1)}% must not glare white`,
    );
    assert.ok(
      peri54.p90 <= 243 && peri54.gt240 <= 0.12,
      `PLAX DR54 PERI p90=${peri54.p90}, >=240:${(peri54.gt240 * 100).toFixed(1)}% should stay controlled`,
    );

    // 2. Normal PSAX-PM ED DR 70: posterior pericardium crisp & unclipped
    const psax70 = renderHigh('normal-excellent-window', 'psax-pm', 0.0, { dynamicRangeDb: 70, neuralRefiner: 1 });
    const psaxPeri = regionStats(psax70.frame, psax70.display, (_s, t, r) => t === Tissue.Pericardium && r > 7.5);
    assert.ok(psaxPeri.n > 80);
    assert.ok(
      psaxPeri.p50 <= 160 && psaxPeri.p90 <= 195 && psaxPeri.gt240 === 0,
      `PSAX-PM DR70 PERI=${psaxPeri.p50}[p90=${psaxPeri.p90},>=240:${(psaxPeri.gt240 * 100).toFixed(1)}%] must stay clean`,
    );

    // 3. Dilated HFrEF PLAX ED DR 70: posterior pericardium, LA wall, and deep lung stay unclipped
    const hf70 = renderHigh('hfref-severe-mr', 'plax', 0.0, {
      depthCm: 18,
      dynamicRangeDb: 70,
      neuralRefiner: 1,
    });
    const hfPeri = regionStats(hf70.frame, hf70.display, (_s, t, r) => t === Tissue.Pericardium && r > 9.0);
    const hfLa = regionStats(hf70.frame, hf70.display, (s) => s === Structure.LaWall);
    const hfDao = regionStats(
      hf70.frame,
      hf70.display,
      (s, t) => s === Structure.DescendingAorta && t === Tissue.VesselWall,
    );
    assert.ok(
      hfPeri.p50 <= 185 && hfPeri.gt240 <= 0.08,
      `HFrEF PLAX DR70 PERI=${hfPeri.p50}[>=240:${(hfPeri.gt240 * 100).toFixed(1)}%] must avoid chalk-white blowout`,
    );
    assert.ok(
      hfLa.p90 <= 210 && hfLa.gt240 <= 0.03,
      `HFrEF PLAX DR70 posterior LaWall p90=${hfLa.p90}[>=240:${(hfLa.gt240 * 100).toFixed(1)}%] must stay balanced`,
    );
    assert.ok(
      hfDao.p90 <= 195 && hfDao.max <= 235,
      `HFrEF PLAX DR70 DescendingAorta wall p90=${hfDao.p90}, max=${hfDao.max} must stay unclipped`,
    );

    // 4. Pericardial effusion PLAX at matching 16 cm depth: seenFluid preserves genuine posterior enhancement
    const eff70 = renderHigh('pericardial-effusion-tamponade', 'plax', 0.0, {
      depthCm: 16,
      dynamicRangeDb: 70,
      neuralRefiner: 1,
    });
    const effPostPeri = regionStats(eff70.frame, eff70.display, (_s, t, r, li, si) => {
      if (t !== Tissue.Pericardium || r <= 8.0) return false;
      const base = li * eff70.spec.samples;
      for (let k = 0; k < si; k++) {
        if (
          eff70.frame.structure[base + k] === Structure.PericardialEffusion &&
          ((k + 0.5) * eff70.spec.depthCm) / eff70.spec.samples > 7.0
        ) {
          return true;
        }
      }
      return false;
    });
    assert.ok(effPostPeri.n > 30);
    assert.ok(
      effPostPeri.p50 >= peri70.p50 + 20 && effPostPeri.gt240 <= 0.18,
      `Posterior parietal pericardium behind serous effusion (${effPostPeri.p50}) must show clear enhancement over normal (${peri70.p50}) without flat clipping`,
    );
  });

  it('keeps M-mode and AMM posterior pericardium calibrated to 2D HIGH across a central ray band without mutating raw transmission', () => {
    const r = renderHigh('normal-excellent-window', 'plax', 0.0, { dynamicRangeDb: 70 });
    const { spec, acq, scene, beam, renderer, frame, display } = r;
    const S = mmodeLineSamples(acq.depthCm);
    const rays = [68, 72, 76, 80, 84];

    let sum2d = 0, n2d = 0;
    let sumM = 0, nM = 0;
    let sumA = 0, nA = 0;
    let periTrSum = 0, periTrN = 0;

    for (const li of rays) {
      const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / spec.lines;
      const mAmp = new Float32Array(S);
      const mSt = new Uint8Array(S);
      const mTr = new Float32Array(S);
      const mTi = new Uint8Array(S);
      renderer.renderMmodeLine(scene, beam, spec, S, theta, 0, mAmp, mSt, mTr, mTi);

      const p0 = { xCm: 0.2 * Math.sin(theta), yCm: 0.2 * Math.cos(theta) };
      const p1 = { xCm: acq.depthCm * Math.sin(theta), yCm: acq.depthCm * Math.cos(theta) };
      const spanCm = Math.hypot(p1.xCm - p0.xCm, p1.yCm - p0.yCm);
      const aAmp = new Float32Array(S);
      const aSt = new Uint8Array(S);
      const aTr = new Float32Array(S);
      const aTi = new Uint8Array(S);
      renderer.renderAnatomicalMmodeLine(scene, beam, spec, S, p0, p1, 0, frame, aAmp, aSt, aTr, aTi);

      const aDepths = new Float32Array(S);
      for (let si = 0; si < S; si++) {
        const f = (si + 0.5) / S;
        aDepths[si] = Math.max(
          0.05,
          Math.hypot(p0.xCm + (p1.xCm - p0.xCm) * f, p0.yCm + (p1.yCm - p0.yCm) * f),
        );
      }
      const aComp = new Float64Array(S);
      consoleCompensationAtDepths(acq, aDepths, S, aComp);
      const mDisplay = new Uint8ClampedArray(S);
      applyConsole(
        { spec: { ...spec, lines: 1, samples: S, elevationSamples: 1 }, amplitude: mAmp, structure: mSt, transmission: mTr, tissue: mTi, segment: new Uint8Array(S) },
        acq,
        createConsoleState(r.c.seed),
        mDisplay,
        NO_ARTIFACTS,
        { noisePulses: 5, edgeStep: Math.round(S / spec.samples) },
      );
      const aDisplay = new Uint8ClampedArray(S);
      applyConsole(
        { spec: { ...spec, lines: 1, samples: S, elevationSamples: 1, depthCm: spanCm }, amplitude: aAmp, structure: aSt, transmission: aTr, tissue: aTi, segment: new Uint8Array(S) },
        acq,
        createConsoleState(r.c.seed),
        aDisplay,
        NO_ARTIFACTS,
        { noisePulses: 5, edgeStep: Math.round(S / spec.samples), compensationOverride: aComp },
      );

      for (let si = 0; si < spec.samples; si++) {
        const i = li * spec.samples + si;
        const rad = ((si + 0.5) / spec.samples) * spec.depthCm;
        if (frame.tissue[i] === Tissue.Pericardium && rad > 8.0) {
          sum2d += display[i]!;
          n2d++;
          periTrSum += frame.transmission[i]!;
          periTrN++;
        }
      }
      for (let si = 0; si < S; si++) {
        const radM = ((si + 0.5) / S) * acq.depthCm;
        if (mTi[si] === Tissue.Pericardium && radM > 8.0) {
          sumM += mDisplay[si]!;
          nM++;
        }
        if (aTi[si] === Tissue.Pericardium && aDepths[si]! > 8.0) {
          sumA += aDisplay[si]!;
          nA++;
        }
      }
    }

    const d2 = sum2d / Math.max(1, n2d);
    const dm = sumM / Math.max(1, nM);
    const da = sumA / Math.max(1, nA);
    assert.ok(n2d >= 10 && nM >= 25 && nA >= 25);
    assert.ok(
      Math.abs(dm - d2) <= 22 && Math.abs(da - d2) <= 22,
      `Pericardium 5-ray mean 2D=${d2.toFixed(1)}, M=${dm.toFixed(1)}, AMM=${da.toFixed(1)} must stay aligned within 22 grey`,
    );
    assert.ok(
      periTrN >= 10 && periTrSum / periTrN > 1e-2,
      'raw posterior pericardial transmission must remain physically high behind LV blood',
    );
  });
});
