import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  LV_BLOOD_ENHANCE_EXP,
  LV_BLOOD_ENHANCE_MIN_GAIN,
  lvBloodEnhanceGain,
  TRANSMISSION_FLOOR,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import {
  applyConsole,
  consoleCompensationAtDepths,
  createConsoleState,
  NO_ARTIFACTS,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type AcquisitionSettings } from './types';

function quantile(vals: number[], q: number, label: string): number {
  assert.ok(vals.length > 0, `${label}: expected non-empty samples`);
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(q * (s.length - 1))]!;
}

function renderHigh(caseId: string, viewId: string, phase: number, overrides: Partial<AcquisitionSettings> = {}) {
  const renderer = new ProceduralSliceRenderer();
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const beam = beamFrameFromPose(
    poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
    1,
  );
  const settings: AcquisitionSettings = { ...DEFAULT_ACQUISITION, persistence: 0, ...overrides };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  renderer.render(
    { heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) },
    beam,
    spec,
    phase * (60 / c.rhythm.heartRateBpm),
    frame,
  );
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, createConsoleState(c.seed), display);
  return { c, heart, thorax, heartPose, beam, settings, spec, frame, display };
}

function wallStats(
  frame: ReturnType<typeof renderHigh>['frame'],
  display: Uint8ClampedArray,
  pred: (st: number, ti: number, rCm: number) => boolean,
  label: string,
) {
  const dr = frame.spec.depthCm / frame.spec.samples;
  const vals: number[] = [];
  for (let li = 0; li < frame.spec.lines; li++) {
    for (let si = 0; si < frame.spec.samples; si++) {
      const i = li * frame.spec.samples + si;
      if (frame.transmission[i]! < 0.005) continue;
      if (pred(frame.structure[i]!, frame.tissue[i]!, (si + 0.5) * dr)) {
        vals.push(display[i]!);
      }
    }
  }
  return {
    n: vals.length,
    p50: quantile(vals, 0.5, label),
    p90: quantile(vals, 0.9, label),
  };
}

describe('R66 · Parasternal Inferolateral/Posterior Wall Blood-Pool Enhancement Balance (CPU↔WebGL2 1:1)', () => {
  it('exports lvBloodEnhanceGain with exact bounds, NaN safety, apical invariance, and 1:1 GLSL mirror', () => {
    assert.equal(LV_BLOOD_ENHANCE_EXP, 0.95);
    assert.equal(LV_BLOOD_ENHANCE_MIN_GAIN, 0.35);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.LV_BLOOD_ENHANCE_EXP, LV_BLOOD_ENHANCE_EXP);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.LV_BLOOD_ENHANCE_MIN_GAIN, LV_BLOOD_ENHANCE_MIN_GAIN);

    // Exact 1.0 guards: no enhancement (tr <= softRef), zero/negative softRef, purely apical (|dz| = 1), NaN
    assert.equal(lvBloodEnhanceGain(0.01, 0.01, 0), 1);
    assert.equal(lvBloodEnhanceGain(0.005, 0.01, 0), 1);
    assert.equal(lvBloodEnhanceGain(0.02, 0, 0), 1);
    assert.equal(lvBloodEnhanceGain(0.02, -0.01, 0), 1);
    assert.equal(lvBloodEnhanceGain(0.03, 0.01, 1), 1);
    assert.equal(lvBloodEnhanceGain(0.03, 0.01, -1), 1);
    assert.equal(lvBloodEnhanceGain(Number.NaN, 0.01, 0), 1);
    assert.equal(lvBloodEnhanceGain(0.03, Number.NaN, 0), 1);
    assert.equal(lvBloodEnhanceGain(0.03, 0.01, Number.NaN), 1);
    // Deep rib-shadow floor guard: clamped softRef === TRANSMISSION_FLOOR keeps gain exact 1.0
    assert.equal(lvBloodEnhanceGain(TRANSMISSION_FLOOR, Math.max(TRANSMISSION_FLOOR, 1e-6), 0), 1);

    // Monotonic damping under transverse blood-pool enhancement, bounded by LV_BLOOD_ENHANCE_MIN_GAIN
    const gMod = lvBloodEnhanceGain(0.02, 0.01, 0.05);
    const gHigh = lvBloodEnhanceGain(0.04, 0.01, 0.05);
    const gExtreme = lvBloodEnhanceGain(1.0, 0.01, 0.0);
    assert.ok(gMod < 0.6 && gMod > gHigh, `expected monotonic damping: gMod=${gMod}, gHigh=${gHigh}`);
    assert.equal(gExtreme, LV_BLOOD_ENHANCE_MIN_GAIN);
    assert.equal(lvBloodEnhanceGain(0.025, 0.01, -0.2), lvBloodEnhanceGain(0.025, 0.01, 0.2));
    // Nearly apical (|dz| = 0.92): (1 - c²)² <= 0.024 -> > 98% unchanged
    assert.ok(lvBloodEnhanceGain(0.03, 0.01, 0.92) > 0.98);

    // GLSL mirror & Pass B call-site verification (including clutter=0 heart-entry wall lookup)
    assert.match(GLSL_GENERATED, /\/\/ src\/simulator\/renderer\/acoustic\/acoustics\.ts: lvBloodEnhanceGain/);
    assert.match(GLSL_GENERATED, /float\s+lvBloodEnhanceGain\s*\(/);
    assert.match(GLSL_PASS_B_MAIN, /lvBloodEnhanceGain\(transmission,\s*softRef,\s*dhzA\)/);
    assert.match(GLSL_PASS_B_MAIN, /bool\s+needHeartWall\s*=\s*CLUTTER\s*>\s*0\.0\s*\|\|\s*\(tidWall\s*==\s*T_MYO/);
  });

  it('balances inferolateral/posterior myocardium against septum in PLAX/PSAX ED/ES and HFrEF while preserving pericardium, scar, and A4C', () => {
    // 1. Normal PLAX ED & ES with Realismo HD ON (DR 70 & DR 54)
    const plaxEd70 = renderHigh('normal-excellent-window', 'plax', 0.0, { neuralRefiner: 1 });
    const plaxEs70 = renderHigh('normal-excellent-window', 'plax', 0.36, { neuralRefiner: 1 });
    const plaxEd54 = renderHigh('normal-excellent-window', 'plax', 0.0, { dynamicRangeDb: 54, neuralRefiner: 1 });

    const ivsEd70 = wallStats(plaxEd70.frame, plaxEd70.display, (s) => s === Structure.LvWallSeptal, 'PLAX ED IVS');
    const infEd70 = wallStats(plaxEd70.frame, plaxEd70.display, (s) => s === Structure.LvWallInferior, 'PLAX ED INF');
    const periEd70 = wallStats(plaxEd70.frame, plaxEd70.display, (_s, t, r) => t === Tissue.Pericardium && r > 7.5, 'PLAX ED PERI');
    const infEs70 = wallStats(plaxEs70.frame, plaxEs70.display, (s) => s === Structure.LvWallInferior, 'PLAX ES INF');
    const ivsEd54 = wallStats(plaxEd54.frame, plaxEd54.display, (s) => s === Structure.LvWallSeptal, 'PLAX ED54 IVS');
    const infEd54 = wallStats(plaxEd54.frame, plaxEd54.display, (s) => s === Structure.LvWallInferior, 'PLAX ED54 INF');

    assert.ok(
      Math.abs(infEd70.p50 - ivsEd70.p50) <= 18 && infEd70.p90 <= 188,
      `PLAX ED DR70 NR1 INF=${infEd70.p50}[p90=${infEd70.p90}] should balance IVS=${ivsEd70.p50}`,
    );
    assert.ok(
      Math.abs(infEd54.p50 - ivsEd54.p50) <= 22 && infEd54.p90 <= 212,
      `PLAX ED DR54 NR1 INF=${infEd54.p50}[p90=${infEd54.p90}] should balance IVS=${ivsEd54.p50}`,
    );
    assert.ok(
      periEd70.p50 - infEd70.p50 >= 12 && periEd70.p50 <= 170,
      `Posterior pericardium (${periEd70.p50}) must remain distinctly brighter than inferolateral myo (${infEd70.p50}) without blinding glare`,
    );
    assert.ok(
      infEd70.p50 - infEs70.p50 <= 42,
      `PLAX inferolateral ED-ES swing (${infEd70.p50} -> ${infEs70.p50}) should stay calm without lighthouse pulsing`,
    );

    // 2. PSAX-PM ED & PSAX-MV ED: balanced inferior wall vs septum
    const psaxPm = renderHigh('normal-excellent-window', 'psax-pm', 0.0, { neuralRefiner: 1 });
    const pmIvs = wallStats(psaxPm.frame, psaxPm.display, (s) => s === Structure.LvWallSeptal, 'PSAX-PM IVS');
    const pmInf = wallStats(psaxPm.frame, psaxPm.display, (s) => s === Structure.LvWallInferior, 'PSAX-PM INF');
    assert.ok(
      Math.abs(pmInf.p50 - pmIvs.p50) <= 18 && pmInf.p90 <= 172,
      `PSAX-PM ED INF=${pmInf.p50}[p90=${pmInf.p90}] should balance IVS=${pmIvs.p50}`,
    );

    // 3. Dilated HFrEF PLAX ED: no chalk-white clipping behind 6.5 cm LV blood pool
    const hfref = renderHigh('hfref-severe-mr', 'plax', 0.0, { neuralRefiner: 1 });
    const hfIvs = wallStats(hfref.frame, hfref.display, (s) => s === Structure.LvWallSeptal, 'HFrEF IVS');
    const hfInf = wallStats(hfref.frame, hfref.display, (s) => s === Structure.LvWallInferior, 'HFrEF INF');
    assert.ok(
      hfInf.p50 <= 175 && hfInf.p50 - hfIvs.p50 <= 28,
      `HFrEF PLAX ED INF=${hfInf.p50} should stay unclipped near IVS=${hfIvs.p50}`,
    );

    // 4. Inferior RWMA scar remains unmistakably brighter than remote septum (raw Δ≈27; v10 refiner Δ≥30 without highlight glare)
    const rwma = renderHigh('inferior-rwma', 'plax', 0.0, { neuralRefiner: 1 });
    const rwIvs = wallStats(rwma.frame, rwma.display, (s) => s === Structure.LvWallSeptal, 'RWMA IVS');
    const rwInf = wallStats(rwma.frame, rwma.display, (s) => s === Structure.LvWallInferior, 'RWMA INF');
    assert.ok(
      rwInf.p50 - rwIvs.p50 >= 28,
      `Inferior RWMA scar (${rwInf.p50}) must remain clearly brighter than remote septum (${rwIvs.p50})`,
    );

    // 5. Apical A4C stays untouched (transmission < softRef and |dz| -> 1)
    const a4cEd = renderHigh('normal-excellent-window', 'a4c', 0.0, { neuralRefiner: 1 });
    const a4cIvs = wallStats(a4cEd.frame, a4cEd.display, (s) => s === Structure.LvWallSeptal, 'A4C IVS');
    const a4cLat = wallStats(a4cEd.frame, a4cEd.display, (s) => s === Structure.LvWallLateral, 'A4C LAT');
    assert.ok(a4cIvs.p50 >= 78 && a4cIvs.p50 <= 96, `A4C IVS p50=${a4cIvs.p50} drifted`);
    assert.ok(a4cLat.p50 >= 78 && a4cLat.p50 <= 96, `A4C LAT p50=${a4cLat.p50} drifted`);
  });

  it('keeps M-mode and AMM posterior LV wall aligned with 2D HIGH without altering raw transmission', () => {
    const renderer = new ProceduralSliceRenderer();
    const { c, heart, thorax, heartPose, beam, settings, spec, frame, display } = renderHigh(
      'normal-excellent-window',
      'plax',
      0.0,
    );
    const S = mmodeLineSamples(settings.depthCm);
    const liMid = Math.floor(spec.lines * 0.45);
    const theta = -spec.sectorRad / 2 + (spec.sectorRad * (liMid + 0.5)) / spec.lines;
    const mAmp = new Float32Array(S);
    const mSt = new Uint8Array(S);
    const mTr = new Float32Array(S);
    const mTi = new Uint8Array(S);
    const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) };
    renderer.renderMmodeLine(scene, beam, spec, S, theta, 0, mAmp, mSt, mTr, mTi);

    const mDisp = new Uint8ClampedArray(S);
    applyConsole(
      { spec: { ...spec, lines: 1, samples: S, elevationSamples: 1 }, amplitude: mAmp, structure: mSt, transmission: mTr, tissue: mTi, segment: new Uint8Array(S) },
      settings,
      createConsoleState(c.seed),
      mDisp,
      NO_ARTIFACTS,
      { noisePulses: 5, edgeStep: Math.round(S / spec.samples) },
    );

    const g2dInf: number[] = [];
    for (let si = 0; si < spec.samples; si++) {
      const idx = liMid * spec.samples + si;
      if (frame.structure[idx] === Structure.LvWallInferior && frame.transmission[idx]! > 0.005) {
        g2dInf.push(display[idx]!);
      }
    }
    const gMInf: number[] = [];
    for (let si = 0; si < S; si++) {
      if (mSt[si] === Structure.LvWallInferior && mTr[si]! > 0.005) gMInf.push(mDisp[si]!);
    }
    const p50_2d = quantile(g2dInf, 0.5, '2D mid-ray INF');
    const p50_m = quantile(gMInf, 0.5, 'M-mode mid-ray INF');
    assert.ok(
      Math.abs(p50_m - p50_2d) <= 18,
      `M-mode posterior wall (${p50_m}) should stay aligned with 2D HIGH (${p50_2d})`,
    );

    // AMM chord across IVS -> LV -> Inferior wall stays finite and aligned with 2D HIGH using true per-sample rBeam compensation
    const p0 = { xCm: -0.6, yCm: 2.5 };
    const p1 = { xCm: -1.6, yCm: 12.0 };
    const spanCm = Math.hypot(p1.xCm - p0.xCm, p1.yCm - p0.yCm);
    const ammAmp = new Float32Array(S);
    const ammSt = new Uint8Array(S);
    const ammTr = new Float32Array(S);
    const ammTi = new Uint8Array(S);
    renderer.renderAnatomicalMmodeLine(
      scene, beam, spec, S, p0, p1, 0, frame, ammAmp, ammSt, ammTr, ammTi,
    );
    const ammDepths = new Float32Array(S);
    for (let si = 0; si < S; si++) {
      const t = (si + 0.5) / S;
      ammDepths[si] = Math.hypot(p0.xCm + (p1.xCm - p0.xCm) * t, p0.yCm + (p1.yCm - p0.yCm) * t);
    }
    const ammComp = new Float64Array(S);
    consoleCompensationAtDepths(settings, ammDepths, S, ammComp);
    const ammDisp = new Uint8ClampedArray(S);
    applyConsole(
      { spec: { ...spec, lines: 1, samples: S, depthCm: spanCm, elevationSamples: 1 }, amplitude: ammAmp, structure: ammSt, transmission: ammTr, tissue: ammTi, segment: new Uint8Array(S) },
      settings,
      createConsoleState(c.seed),
      ammDisp,
      NO_ARTIFACTS,
      { noisePulses: 5, edgeStep: Math.round(S / spec.samples), compensationOverride: ammComp },
    );
    const ammInf: number[] = [];
    for (let si = 0; si < S; si++) {
      assert.ok(Number.isFinite(ammAmp[si]!));
      if (ammSt[si] === Structure.LvWallInferior && ammTr[si]! > 0.005) ammInf.push(ammDisp[si]!);
    }
    assert.ok(ammInf.length >= 10, `expected AMM inferior wall samples, got ${ammInf.length}`);
    const p50_amm = quantile(ammInf, 0.5, 'AMM INF');
    assert.ok(
      p50_amm <= 145 && Math.abs(p50_amm - p50_2d) <= 18,
      `AMM posterior wall p50=${p50_amm} should stay aligned with 2D HIGH (${p50_2d}) without blowing out`,
    );
  });
});
