import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer } from '@/simulator/core/cineBuffer';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { colorBoxForView } from '@/simulator/doppler/color/colorDoppler';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  BLOOD_DECORRELATION_CELLS,
  BLOOD_FRAME_STEP_CELLS,
  bloodShiftCells,
} from '@/simulator/renderer/acoustic/acoustics';
import { buildNoiseKernels, ENVELOPE_NORM, sectorLineCos } from '@/simulator/renderer/acoustic/psf';
import { GLSL_NOISE_AXIAL_FRAG } from '@/simulator/renderer/gpu/glslImage';
import {
  applyConsole,
  createConsoleState,
  NOISE_RMS,
  NOISE_TEMPORAL_STRIDE,
  receiverNoise,
} from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

function complexCorr(reA: Float32Array, imA: Float32Array, reB: Float32Array, imB: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < reA.length; i++) {
    dot += reA[i]! * reB[i]! + imA[i]! * imB[i]!;
    na += reA[i]! * reA[i]! + imA[i]! * imA[i]!;
    nb += reB[i]! * reB[i]! + imB[i]! * imB[i]!;
  }
  return dot / Math.sqrt(Math.max(1e-30, na * nb));
}

function realCorr(a: ArrayLike<number>, b: ArrayLike<number>, indices: number[]): number {
  let ma = 0;
  let mb = 0;
  for (const i of indices) {
    ma += a[i]!;
    mb += b[i]!;
  }
  ma /= indices.length;
  mb /= indices.length;
  let cov = 0;
  let va = 0;
  let vb = 0;
  for (const i of indices) {
    const da = a[i]! - ma;
    const db = b[i]! - mb;
    cov += da * db;
    va += da * da;
    vb += db * db;
  }
  return cov / Math.sqrt(Math.max(1e-30, va * vb));
}

describe('R96 · Temporal Stability: Eliminate 15–69 Hz 2D/Duplex Receiver-Noise & Blood-Pool Flicker (PR #105)', () => {
  it('preserves E|n|² = NOISE_RMS², fi=0 bit-identity, epoch-boundary continuity, full-epoch decorrelation, and M-mode independence', () => {
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const k = buildNoiseKernels(spec, DEFAULT_ACQUISITION.frequencyMHz, DEFAULT_ACQUISITION.harmonics);
    const n = spec.lines * spec.samples;
    const re = new Float32Array(n);
    const im = new Float32Array(n);
    const tr = new Float32Array(n);
    const ti = new Float32Array(n);
    const lCos = sectorLineCos(spec.lines, spec.sectorRad);
    const expectedMeanEnv = NOISE_RMS / ENVELOPE_NORM;

    // 1. Marginal RMS & mean envelope hold across epoch start, mid-epoch, and subsequent epochs
    for (const fi of [0, 12, 24, 48, 72, NOISE_TEMPORAL_STRIDE, NOISE_TEMPORAL_STRIDE + 35]) {
      receiverNoise(k, spec.lines, spec.samples, fi, 101, re, im, tr, ti, lCos, true);
      let pSum = 0;
      let envSum = 0;
      let cnt = 0;
      for (let li = 10; li < spec.lines - 10; li++) {
        for (let si = Math.floor(spec.samples * 0.65); si < spec.samples - 5; si++) {
          const idx = li * spec.samples + si;
          const p2 = re[idx]! * re[idx]! + im[idx]! * im[idx]!;
          pSum += p2;
          envSum += Math.sqrt(p2);
          cnt++;
        }
      }
      const rms = Math.sqrt(pSum / cnt);
      const meanEnv = envSum / cnt;
      assert.ok(
        Math.abs(rms - NOISE_RMS) / NOISE_RMS < 0.07,
        `fi=${fi}: RMS ${rms.toExponential(3)} drifted from NOISE_RMS ${NOISE_RMS.toExponential(3)}`,
      );
      assert.ok(
        Math.abs(meanEnv - expectedMeanEnv) / expectedMeanEnv < 0.07,
        `fi=${fi}: mean envelope ${meanEnv.toExponential(3)} drifted from ${expectedMeanEnv.toExponential(3)}`,
      );
    }

    // 2. Exact bit-for-bit identity at frameIndex = 0 between temporalSmooth=true and temporalSmooth=false
    const re0Smooth = new Float32Array(n);
    const im0Smooth = new Float32Array(n);
    const re0Raw = new Float32Array(n);
    const im0Raw = new Float32Array(n);
    receiverNoise(k, spec.lines, spec.samples, 0, 101, re0Smooth, im0Smooth, tr, ti, lCos, true);
    receiverNoise(k, spec.lines, spec.samples, 0, 101, re0Raw, im0Raw, tr, ti, lCos, false);
    assert.deepEqual(re0Smooth, re0Raw, 'fi=0 smooth Re must be bit-identical to raw');
    assert.deepEqual(im0Smooth, im0Raw, 'fi=0 smooth Im must be bit-identical to raw');

    // 3. Epoch-boundary continuity (fi = STRIDE - 1 -> STRIDE) has no jump seam
    const reLast = new Float32Array(n);
    const imLast = new Float32Array(n);
    const reNext = new Float32Array(n);
    const imNext = new Float32Array(n);
    receiverNoise(k, spec.lines, spec.samples, NOISE_TEMPORAL_STRIDE - 1, 101, reLast, imLast, tr, ti, lCos, true);
    receiverNoise(k, spec.lines, spec.samples, NOISE_TEMPORAL_STRIDE, 101, reNext, imNext, tr, ti, lCos, true);
    const boundaryCorr = complexCorr(reLast, imLast, reNext, imNext);
    assert.ok(
      boundaryCorr > 0.99,
      `Epoch boundary fi=${NOISE_TEMPORAL_STRIDE - 1}->${NOISE_TEMPORAL_STRIDE} must stay continuous (corr=${boundaryCorr.toFixed(4)})`,
    );

    // 4. Lower bound on decorrelation: after one full epoch (0 -> STRIDE), noise reaches an independent realization
    const fullEpochCorr = Math.abs(complexCorr(re0Smooth, im0Smooth, reNext, imNext));
    assert.ok(
      fullEpochCorr < 0.08,
      `Noise must decorrelate across one full epoch (0 -> ${NOISE_TEMPORAL_STRIDE}), got |corr|=${fullEpochCorr.toFixed(3)}`,
    );

    // 5. M-mode path (temporalSmooth = false) stays uncorrelated across consecutive pulses
    const reA = new Float32Array(n);
    const imA = new Float32Array(n);
    const reB = new Float32Array(n);
    const imB = new Float32Array(n);
    receiverNoise(k, spec.lines, spec.samples, 10, 101, reA, imA, tr, ti, lCos, false);
    receiverNoise(k, spec.lines, spec.samples, 11, 101, reB, imB, tr, ti, lCos, false);
    const corrMmode = Math.abs(complexCorr(reA, imA, reB, imB));
    assert.ok(corrMmode < 0.08, `M-mode pulses must stay temporally uncorrelated, got |corr|=${corrMmode.toFixed(3)}`);

    // 6. GPU shader parity structure & blood-step invariants
    assert.ok(GLSL_NOISE_AXIAL_FRAG.includes(`#define NOISE_TEMPORAL_STRIDE ${NOISE_TEMPORAL_STRIDE}u`));
    assert.ok(GLSL_NOISE_AXIAL_FRAG.includes('whiteEpoch('));
    assert.equal(BLOOD_DECORRELATION_CELLS, 2.7);
    assert.ok(BLOOD_FRAME_STEP_CELLS > 0 && BLOOD_FRAME_STEP_CELLS <= 0.12);
    assert.equal(bloodShiftCells(0), 0);
  });

  it('keeps M-mode LV cavity & far-field columns pulse-independent (zero horizontal banding)', () => {
    const c = loadCaseById('normal-excellent-window');
    const m = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('plax')!, m.heart, m.thorax);
    const beam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const renderer = new ProceduralSliceRenderer();
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, 0.8));
    const settings = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const scene = { heart: m.heart, heartPose: hp, thorax: m.thorax, physics: scenePhysicsFor(c, settings) };

    const S = 256;
    const colA = new Uint8ClampedArray(S);
    const colB = new Uint8ClampedArray(S);
    const stA = createConsoleState(c.seed);
    const stB = createConsoleState(c.seed);
    stA.frameIndex = 10;
    stB.frameIndex = 11;
    const frameSpec = polarSpecFor(settings, 'medium');
    const lineSpec = {
      ...frameSpec,
      lines: 1,
      samples: S,
      elevationSamples: 1,
    };
    const fA = allocPolarFrame(lineSpec);
    const fB = allocPolarFrame(lineSpec);
    renderer.renderMmodeLine(scene, beam, frameSpec, S, -0.04, 10, fA.amplitude, fA.structure, fA.transmission, fA.tissue);
    renderer.renderMmodeLine(scene, beam, frameSpec, S, -0.04, 11, fB.amplitude, fB.structure, fB.transmission, fB.tissue);
    applyConsole(fA, settings, stA, colA, undefined, { noisePulses: 1, edgeStep: 1 });
    applyConsole(fB, settings, stB, colB, undefined, { noisePulses: 1, edgeStep: 1 });

    const lvIdx: number[] = [];
    const farIdx: number[] = [];
    for (let si = 0; si < S; si++) {
      const r = ((si + 0.5) / S) * settings.depthCm;
      if (fA.structure[si] === Structure.LvCavity) lvIdx.push(si);
      else if (r > 12.0) farIdx.push(si);
    }
    assert.ok(lvIdx.length >= 25 && farIdx.length >= 25, `expected >=25 M-mode LV (${lvIdx.length}) & far (${farIdx.length}) samples`);
    const lvCorr = Math.abs(realCorr(colA, colB, lvIdx));
    const farCorr = Math.abs(realCorr(colA, colB, farIdx));
    assert.ok(lvCorr < 0.35, `M-mode LV cavity consecutive pulses must stay decorrelated (|corr|=${lvCorr.toFixed(3)})`);
    assert.ok(farCorr < 0.35, `M-mode far-field consecutive pulses must stay decorrelated (|corr|=${farCorr.toFixed(3)})`);
  });

  it('eliminates far-field and intracardiac cavity flicker in stationary PSAX-PM 2D and Color duplex B-mode', () => {
    const c = loadCaseById('normal-excellent-window');
    const m = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('psax-pm')!, m.heart, m.thorax);
    const beam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const renderer = new ProceduralSliceRenderer();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, 0.8));
    const settings = { ...DEFAULT_ACQUISITION, persistence: 0.35, neuralRefiner: 1 };
    const st = createConsoleState(c.seed);
    const f = allocPolarFrame(spec);
    const prev = new Uint8ClampedArray(spec.lines * spec.samples);
    const cur = new Uint8ClampedArray(spec.lines * spec.samples);

    // Step across 6 consecutive mid-epoch frames (maximum cross-fade slope u ≈ 0.5)
    st.frameIndex = Math.floor(NOISE_TEMPORAL_STRIDE / 2) - 4;
    let maxFarMean = 0;
    let maxLvMean = 0;
    let maxGt10Far = 0;
    let maxGt10LvPct = 0;
    for (let i = 0; i < 8; i++) {
      const sc = {
        heart: m.heart,
        heartPose: hp,
        thorax: m.thorax,
        physics: scenePhysicsFor(c, settings, { bloodFrame: i }),
      };
      renderer.render(sc, beam, spec, 0.8, f);
      applyConsole(f, settings, st, cur);
      if (i >= 4) {
        let lvSum = 0, lvN = 0, farSum = 0, farN = 0, gt10Far = 0, gt10Lv = 0;
        for (let li = 0; li < spec.lines; li++) {
          for (let si = 0; si < spec.samples; si++) {
            const idx = li * spec.samples + si;
            const d = Math.abs(cur[idx]! - prev[idx]!);
            const r = ((si + 0.5) / spec.samples) * spec.depthCm;
            if (f.structure[idx] === Structure.LvCavity) {
              lvSum += d; lvN++;
              if (d > 10) gt10Lv++;
            } else if (r > 11.0) {
              farSum += d; farN++;
              if (d > 10) gt10Far++;
            }
          }
        }
        maxFarMean = Math.max(maxFarMean, farSum / Math.max(1, farN));
        maxLvMean = Math.max(maxLvMean, lvSum / Math.max(1, lvN));
        maxGt10Far = Math.max(maxGt10Far, gt10Far);
        maxGt10LvPct = Math.max(maxGt10LvPct, (100 * gt10Lv) / Math.max(1, lvN));
      }
      prev.set(cur);
    }
    assert.ok(
      maxFarMean < 1.2 && maxGt10Far === 0,
      `PSAX-PM far-field stationary flicker must be < 1.2 grey with 0 px > 10 (was 9.65 / 37.5%), got mean=${maxFarMean.toFixed(2)}, >10=${maxGt10Far}`,
    );
    assert.ok(
      maxLvMean < 1.5 && maxGt10LvPct < 0.5,
      `PSAX-PM LV cavity stationary flicker must be < 1.5 grey (was 5.97 / 16.3%), got mean=${maxLvMean.toFixed(2)}, >10=${maxGt10LvPct.toFixed(2)}%`,
    );

    // Color duplex (15 Hz) extracardiac far-field B-mode stability (PSAX-PM & A4C, masking out moving cardiac walls)
    for (const [viewId, maxAllowed] of [
      ['psax-pm', 2.5],
      ['a4c', 6.5],
    ] as const) {
      const base = baseInput({ modality: 'color', quality: 'medium', rendererBackend: 'procedural' });
      const box = colorBoxForView(viewId, base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
      const core = new SimulatorCore(c, base);
      try {
        const viewProbe = canonicalControl(getViewTarget(viewId)!, m.heart, m.thorax);
        core.setInput({ ...base, probe: viewProbe, color: { ...base.color, ...box } });
        const cine = (core as unknown as { cine: CineBuffer }).cine;
        let lastId = -1;
        let prevDisp: Uint8ClampedArray | null = null;
        let prevStruct: Uint8Array | null = null;
        let maxColorFarDiff = 0;
        let pairs = 0;
        for (let i = 0; i < 60; i++) {
          core.step(0.016);
          const cf = cine.newest;
          if (!cf || cf.frameId === lastId) continue;
          lastId = cf.frameId;
          if (prevDisp && prevStruct) {
            let sum = 0, cnt = 0;
            const S = cf.spec.samples;
            for (let li = 0; li < cf.spec.lines; li++) {
              for (let si = 0; si < S; si++) {
                const r = ((si + 0.5) / S) * cf.spec.depthCm;
                if (r <= 13.5) continue;
                const idx = li * S + si;
                const stId = cf.structure[idx]!;
                // Mask strictly to persistent stationary extracardiac tissue (excluding moving LA/PV/pericardial fat)
                const isStationaryExtracardiac =
                  stId === Structure.None ||
                  stId === Structure.ChestWall ||
                  stId === Structure.Lung ||
                  stId === Structure.PosteriorMediastinum ||
                  stId === Structure.Spine;
                if (stId !== prevStruct[idx] || !isStationaryExtracardiac) continue;
                sum += Math.abs(cf.display[idx]! - prevDisp[idx]!);
                cnt++;
              }
            }
            if (cnt > 200) {
              maxColorFarDiff = Math.max(maxColorFarDiff, sum / cnt);
              pairs++;
            }
          }
          prevDisp = new Uint8ClampedArray(cf.display);
          prevStruct = new Uint8Array(cf.structure);
        }
        assert.ok(pairs >= 5, `${viewId}: expected >= 5 Color duplex frame pairs, got ${pairs}`);
        assert.ok(
          maxColorFarDiff < maxAllowed,
          `${viewId} Color duplex extracardiac far-field B-mode flicker must be < ${maxAllowed} grey/frame, got ${maxColorFarDiff.toFixed(2)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
