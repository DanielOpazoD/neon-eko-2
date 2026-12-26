import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { noiseLattice } from '@/core/noise';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CLUTTER_WIN_ANGLE_FREQ,
  CLUTTER_WIN_DEPTH,
  CLUTTER_WIN_OFFSET_Z,
  CLUTTER_WIN_ORIGIN_FREQ,
  FASCIA_DEPTH_SCALE,
  FASCIA_LAT_SCALE,
  FAT_FASCIA_DB,
  FAT_FASCIA_FREQ,
  FAT_FASCIA_OFFSET,
  HETERO_DB_FAT,
  HETERO_DB_LIVER,
  HETERO_DB_MUSCLE,
  HETERO_DB_MYO,
  heteroDb,
  MUSCLE_FASCIA_DB,
  REVERB_MOD_AMP,
  REVERB_MOD_BASE,
  REVERB_STREAM_AMP,
  REVERB_STREAM_ANGLE_FREQ,
  REVERB_STREAM_BASE,
  REVERB_STREAM_DEPTH_FREQ,
  REVERB_STREAM_Z,
  reverbEnvMod,
  windowClutterMod,
} from './acoustic/acoustics';
import { GLSL_GENERATED } from './gpu/glslGenerated';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { windowClutterAt, type LineContext } from './procedural/beamMarch';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

describe('R55 · Extracardiac Acoustic Realism (Lobular Fat, Fascial Laminae, Pleural Streamers & Angular Window Clutter)', () => {
  it('preserves exact prior mean on reverbEnvMod & unit mean on windowClutterMod, enables Fat heterogeneity, and enforces GLSL parity', () => {
    // 1) heteroDb enables lobular adipose heterogeneity while preserving other tissue classes
    assert.equal(heteroDb(Tissue.Fat), HETERO_DB_FAT);
    assert.ok(HETERO_DB_FAT > 5 && HETERO_DB_FAT < 10);
    assert.equal(heteroDb(Tissue.Myocardium), HETERO_DB_MYO);
    assert.equal(heteroDb(Tissue.Liver), HETERO_DB_LIVER);
    assert.equal(heteroDb(Tissue.Muscle), HETERO_DB_MUSCLE);
    assert.equal(heteroDb(Tissue.Blood), 0);
    assert.equal(heteroDb(Tissue.Valve), 0);
    assert.equal(heteroDb(Tissue.Pericardium), 0);
    assert.equal(heteroDb(Tissue.Lung), 0);
    assert.equal(heteroDb(Tissue.Fluid), 0);
    assert.equal(heteroDb(Tissue.Bone), 0);
    assert.equal(heteroDb(Tissue.None), 0);

    // 2) reverbEnvMod: preserves exact prior mean (0.70), unit-mean streamer factor, monotone, clamped on both inputs
    let sumReverb = 0;
    const N = 64;
    const expectedMean = REVERB_MOD_BASE + 0.5 * REVERB_MOD_AMP;
    const minPossible = REVERB_MOD_BASE * REVERB_STREAM_BASE;
    const maxPossible = (REVERB_MOD_BASE + REVERB_MOD_AMP) * (REVERB_STREAM_BASE + REVERB_STREAM_AMP);
    for (let i = 0; i < N; i++) {
      const f = (i + 0.5) / N;
      for (let j = 0; j < N; j++) {
        const s = (j + 0.5) / N;
        const v = reverbEnvMod(f, s);
        assert.ok(
          v >= minPossible - 1e-9 && v <= maxPossible + 1e-9,
          `reverbEnvMod(${f}, ${s})=${v} out of [${minPossible}, ${maxPossible}]`,
        );
        sumReverb += v;
      }
    }
    const meanReverb = sumReverb / (N * N);
    assert.ok(
      Math.abs(meanReverb - expectedMean) < 1e-6,
      `reverbEnvMod uniform mean=${meanReverb} expected ${expectedMean}`,
    );
    assert.ok(reverbEnvMod(0.5, 0.8) > reverbEnvMod(0.5, 0.2));
    assert.equal(reverbEnvMod(0.5, -0.5), reverbEnvMod(0.5, 0.0));
    assert.equal(reverbEnvMod(0.5, 1.5), reverbEnvMod(0.5, 1.0));
    assert.equal(reverbEnvMod(-2.0, 0.5), reverbEnvMod(0.0, 0.5));
    assert.equal(reverbEnvMod(2.0, 0.5), reverbEnvMod(1.0, 0.5));
    assert.ok(Math.abs(REVERB_STREAM_BASE + 0.5 * REVERB_STREAM_AMP - 1.0) < 1e-9);

    // 3) windowClutterMod: exact unit mean, strictly positive, bounded [1 - depth, 1 + depth], clamped
    let sumWin = 0;
    for (let i = 0; i < N; i++) {
      const a = (i + 0.5) / N;
      sumWin += windowClutterMod(a);
    }
    assert.ok(Math.abs(sumWin / N - 1.0) < 1e-9);
    assert.ok(Math.abs(windowClutterMod(0) - (1 - CLUTTER_WIN_DEPTH)) < 1e-9);
    assert.ok(Math.abs(windowClutterMod(1) - (1 + CLUTTER_WIN_DEPTH)) < 1e-9);
    assert.equal(windowClutterMod(-1), windowClutterMod(0));
    assert.equal(windowClutterMod(2), windowClutterMod(1));

    // 4) windowClutterAt: exact physical-angle invariance across line counts, non-trivial variation, & safe against lines = 0
    const latA = noiseLattice(7);
    const makeCtx = (lines: number) =>
      ({
        beam: { origin: { x: 1.2, y: -2.4, z: 3.1 } },
        spec: { lines, samples: 128, sectorRad: 1.4, depthCm: 16, elevationSamples: 1, focusCm: 9 },
        latA,
      }) as unknown as LineContext;
    // Center line (li + 0.5) / lines = 0.5 gives identical physical theta = 0 across line counts (51 vs 201)
    const wCenter51 = windowClutterAt(makeCtx(51), 25);
    const wCenter201 = windowClutterAt(makeCtx(201), 100);
    assert.ok(Number.isFinite(wCenter51) && wCenter51 === wCenter201);
    // Quarter sector angle (li + 0.5) / lines = 0.25 matches across 40 vs 160 lines -> identical physical theta
    const wQ40 = windowClutterAt(makeCtx(40), 9.5);
    const wQ160 = windowClutterAt(makeCtx(160), 39.5);
    assert.ok(Number.isFinite(wQ40) && wQ40 === wQ160 && wQ40 !== wCenter51);
    // Degenerate lines = 0 remains finite & clamped
    const safeZero = windowClutterAt(makeCtx(0), 0);
    assert.ok(Number.isFinite(safeZero) && safeZero >= 1 - CLUTTER_WIN_DEPTH - 1e-9 && safeZero <= 1 + CLUTTER_WIN_DEPTH + 1e-9);

    // 5) GLSL constant exports & strict shader call-site contracts
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.HETERO_DB_FAT, HETERO_DB_FAT);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.FASCIA_LAT_SCALE, FASCIA_LAT_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.FASCIA_DEPTH_SCALE, FASCIA_DEPTH_SCALE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.FAT_FASCIA_FREQ, FAT_FASCIA_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.FAT_FASCIA_DB, FAT_FASCIA_DB);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.MUSCLE_FASCIA_DB, MUSCLE_FASCIA_DB);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.FAT_FASCIA_OFFSET, FAT_FASCIA_OFFSET);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.REVERB_STREAM_ANGLE_FREQ, REVERB_STREAM_ANGLE_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.REVERB_STREAM_DEPTH_FREQ, REVERB_STREAM_DEPTH_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.REVERB_STREAM_Z, REVERB_STREAM_Z);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.REVERB_STREAM_BASE, REVERB_STREAM_BASE);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.REVERB_STREAM_AMP, REVERB_STREAM_AMP);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_WIN_ORIGIN_FREQ, CLUTTER_WIN_ORIGIN_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_WIN_ANGLE_FREQ, CLUTTER_WIN_ANGLE_FREQ);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_WIN_DEPTH, CLUTTER_WIN_DEPTH);
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_WIN_OFFSET_Z, CLUTTER_WIN_OFFSET_Z);

    assert.match(GLSL_GENERATED, /float\s+reverbEnvMod\s*\(/);
    assert.match(GLSL_GENERATED, /float\s+windowClutterMod\s*\(/);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.match(src, /if\s*\(t\s*==\s*T_FAT\)\s*return\s+HETERO_DB_FAT;/);
      assert.match(
        src,
        /tissue\s*==\s*T_FAT\s*\|\|\s*tissue\s*==\s*T_MUSCLE[\s\S]{0,280}diffuseExtraDb\s*\+=/,
      );
    }
    // Both dead-lung & lung-margin penumbra sites route through lungSignal -> reverbMod(li, r) with zero leftover inline REVERB_MOD_BASE/AMP
    const reverbCalls = GLSL_PASS_B_MAIN.match(/reverbMod\(li,\s*r\)/g) ?? [];
    assert.ok(reverbCalls.length >= 1, `expected reverbMod(li, r) in GLSL_PASS_B_MAIN, got ${reverbCalls.length}`);
    const lungSignalCalls = GLSL_PASS_B_MAIN.match(/\blungSignal\(/g) ?? [];
    assert.ok(lungSignalCalls.length >= 3, `expected lungSignal def + 2 call sites (dead & margin), got ${lungSignalCalls.length}`);
    assert.doesNotMatch(GLSL_PASS_B_MAIN, /\bREVERB_MOD_BASE\b|\bREVERB_MOD_AMP\b/);
    // Power-conserving lvWallClutterMix cancellation in GLSL_PASS_B_MAIN
    assert.match(
      GLSL_PASS_B_MAIN,
      /chestWallDiffuseHaze\(r,\s*TH_CHESTWALL,\s*HARM\)\s*\*\s*windowClutterAt\(li\)\s*\*\s*CLUTTER\s*\/\s*sourceClutter/,
    );
  });

  it('delivers organic lobular fat & radial lung streamers in HIGH tier, keeps cavities/liver/HOCM clean, and supports M-mode/AMM paths', () => {
    const renderer = new ProceduralSliceRenderer();
    const render = (caseId: string, viewId: string, phase: number) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
        1,
      );
      const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
      const spec = polarSpecFor(acq, 'high');
      const frame = allocPolarFrame(spec);
      const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
      renderer.render(scene, bm, spec, phase, frame);
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);
      return { frame, u8, scene, bm, spec };
    };

    const statsOf = (arr: number[]) => {
      const s = [...arr].sort((a, b) => a - b);
      const mean = s.reduce((a, b) => a + b, 0) / s.length;
      const std = Math.sqrt(s.reduce((a, v) => a + (v - mean) ** 2, 0) / s.length);
      return {
        p10: s[Math.floor(0.1 * (s.length - 1))] ?? 0,
        p50: s[Math.floor(0.5 * (s.length - 1))] ?? 0,
        p95: s[Math.floor(0.95 * (s.length - 1))] ?? 0,
        p99: s[Math.floor(0.99 * (s.length - 1))] ?? 0,
        std,
      };
    };

    const byTissue = (r: ReturnType<typeof render>, tissue: Tissue) => {
      const vals: number[] = [];
      for (let i = 0; i < r.u8.length; i++) {
        if (r.frame.tissue[i] === tissue) vals.push(r.u8[i]!);
      }
      return statsOf(vals);
    };

    const byStructure = (r: ReturnType<typeof render>, st: Structure) => {
      const vals: number[] = [];
      for (let i = 0; i < r.u8.length; i++) {
        if (r.frame.structure[i] === st) vals.push(r.u8[i]!);
      }
      return statsOf(vals);
    };

    const a4cEd = render('normal-excellent-window', 'a4c', 0.0);
    const a2cEs = render('normal-excellent-window', 'a2c', 0.36);
    const plaxEd = render('normal-excellent-window', 'plax', 0.0);
    const psaxPmEd = render('normal-excellent-window', 'psax-pm', 0.0);
    const sub4c = render('normal-excellent-window', 'subcostal-4c', 0.0);
    const hocmA4c = render('hocm-sam', 'a4c', 0.0);

    // Rich lobular + fascial fat structure without highlight clipping
    const plaxFat = byTissue(plaxEd, Tissue.Fat);
    const psaxFat = byTissue(psaxPmEd, Tissue.Fat);
    assert.ok(plaxFat.std >= 45, `PLAX Fat std=${plaxFat.std.toFixed(1)} expected >= 45`);
    assert.ok(psaxFat.std >= 40, `PSAX-PM Fat std=${psaxFat.std.toFixed(1)} expected >= 40`);
    assert.ok(statsOf(Array.from(plaxEd.u8)).p99 <= 220, 'PLAX p99 must not clip');

    // 3ed9d4a counted the compensated electronic floor behind the pleura
    // (A4C median 52, allowed 40..68). Wave 20 rejects the long diffuse THI
    // tail. Guard both a non-black background and visible bright streamers.
    const a4cLung = byTissue(a4cEd, Tissue.Lung);
    const a2cLung = byTissue(a2cEs, Tissue.Lung);
    assert.ok(a4cLung.std >= 28, `A4C Lung std=${a4cLung.std.toFixed(1)} expected >= 28`);
    assert.ok(a2cLung.std >= 28, `A2C ES Lung std=${a2cLung.std.toFixed(1)} expected >= 28`);
    for (const lung of [a4cLung, a2cLung]) {
      assert.ok(lung.p10 > 0 && lung.p50 >= 7 && lung.p50 <= 24, `Lung p10/p50=${lung.p10}/${lung.p50}`);
      assert.ok(lung.p95 - lung.p50 >= 25, `Pleural streamer contrast=${lung.p95 - lung.p50}`);
    }

    // Blood cavities remain dark and clean; HOCM stays bounded
    const a4cLv = byStructure(a4cEd, Structure.LvCavity);
    const plaxLv = byStructure(plaxEd, Structure.LvCavity);
    assert.ok(a4cLv.p50 <= 50, `A4C LV p50=${a4cLv.p50} expected <= 50`);
    assert.ok(plaxLv.p50 <= 50, `PLAX LV p50=${plaxLv.p50} expected <= 50`);
    const hocmMyo: number[] = [];
    for (let i = 0; i < hocmA4c.u8.length; i++) {
      const st = hocmA4c.frame.structure[i]!;
      if (hocmA4c.frame.tissue[i] === Tissue.Myocardium && st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
        hocmMyo.push(hocmA4c.u8[i]!);
      }
    }
    const hocmS = statsOf(hocmMyo);
    assert.ok(hocmS.p50 >= 90 && hocmS.p50 <= 135, `HOCM A4C myo p50=${hocmS.p50} out of [90, 135]`);

    // Subcostal liver stays clean & untouched
    const subLiver = byTissue(sub4c, Tissue.Liver);
    assert.ok(subLiver.p50 >= 75 && subLiver.p50 <= 140, `Subcostal liver p50=${subLiver.p50} out of [75, 140]`);

    // M-mode (pulse = 0 vs pulse = 18 across lung-bearing angle) and AMM paths stay strictly finite with smooth drift
    const S = 256;
    const amp0 = new Float32Array(S);
    const amp1 = new Float32Array(S);
    const stBuf = new Uint8Array(S);
    const trBuf = new Float32Array(S);
    const tiBuf = new Uint8Array(S);
    renderer.renderMmodeLine(a4cEd.scene, a4cEd.bm, a4cEd.spec, S, 0.52, 0, amp0, stBuf, trBuf, tiBuf);
    renderer.renderMmodeLine(a4cEd.scene, a4cEd.bm, a4cEd.spec, S, 0.52, 18, amp1, stBuf, trBuf, tiBuf);
    let diffCount = 0;
    for (let i = 0; i < S; i++) {
      assert.ok(Number.isFinite(amp0[i]!) && amp0[i]! >= 0, `M-mode pulse 0 amp[${i}] invalid`);
      assert.ok(Number.isFinite(amp1[i]!) && amp1[i]! >= 0, `M-mode pulse 18 amp[${i}] invalid`);
      if (Math.abs(amp0[i]! - amp1[i]!) > 1e-6) diffCount++;
    }
    assert.ok(diffCount > 10, 'M-mode pleural/tissue speckle must drift cleanly with pulse > 0');

    const ammAmp = new Float32Array(S);
    renderer.renderAnatomicalMmodeLine(
      plaxEd.scene,
      plaxEd.bm,
      plaxEd.spec,
      S,
      { xCm: -3.0, yCm: 2.0 },
      { xCm: 3.0, yCm: 13.0 },
      5,
      plaxEd.frame,
      ammAmp,
      stBuf,
      trBuf,
      tiBuf,
    );
    for (let i = 0; i < S; i++) {
      assert.ok(Number.isFinite(ammAmp[i]!) && ammAmp[i]! >= 0, `AMM amp[${i}] invalid`);
    }
  });
});
