import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { parsePrefs, pickPrefs } from '@/app/prefs';
import { buildReviewReport, reportToMarkdown } from '@/app/review';
import { useSimStore } from '@/app/store';
import { clampSettings } from '@/app/store/helpers';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  acquisitionSettingsKey,
  persistenceSettingsKey,
  refinerHistoryKey,
  simInputKey,
} from '@/simulator/core/acquisitionKeys';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import {
  applyNeuralRefinerPolar,
  getRefinerWeightsTexels,
  GLSL_REFINER_C1_FRAG,
  GLSL_REFINER_CONV16_FRAG,
  GLSL_REFINER_DOWN_FRAG,
  GLSL_REFINER_FUSE_FRAG,
  GLSL_REFINER_HEAD_FRAG,
  NEURAL_SCANNER_STYLES,
  neuralStyleIndex,
  REFINER_C1_UNIFORMS,
  REFINER_CONV16_UNIFORMS,
  REFINER_DOWN_UNIFORMS,
  REFINER_FUSE_UNIFORMS,
  REFINER_HEAD_UNIFORMS,
  REFINER_WEIGHT_TEX_H,
  REFINER_WEIGHT_TEX_W,
  type NeuralScannerStyle,
} from './postprocess/neuralRefiner';
import {
  REFINER_V11_PARITY_PROBES,
  REFINER_V11_PROBE_VARIANT,
} from './postprocess/neuralRefinerParityProbes.testSupport';
import {
  REFINER_CHANNELS,
  REFINER_MAX_DELTA,
  REFINER_PARAMS,
  REFINER_VARIANT,
  REFINER_VERSION,
  REFINER_WEIGHTS_FP16_B64,
  type RefinerBeamContext,
} from './postprocess/neuralRefinerWeights';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function extractUniformNames(glsl: string): string[] {
  return [...glsl.matchAll(/^uniform\s+\w+\s+(\w+)\s*;/gm)].map((m) => m[1]!).sort();
}

function beamFromVector(v: readonly [number, number, number, number]): RefinerBeamContext {
  return {
    harmonics: v[0] > 0,
    frequencyMHz: 2.5 + v[1] * 1.5,
    depthCm: 16 + v[2] * 8,
    focusCm: 9 + v[3] * 7,
  };
}

function local5x5Std(disp: Uint8ClampedArray, L: number, S: number, mask: (i: number) => boolean): number {
  let sum = 0;
  let cnt = 0;
  for (let li = 2; li < L - 2; li++) {
    for (let si = 2; si < S - 2; si++) {
      const idx = li * S + si;
      if (!mask(idx)) continue;
      let m = 0;
      let m2 = 0;
      for (let dl = -2; dl <= 2; dl++) {
        const row = (li + dl) * S;
        for (let ds = -2; ds <= 2; ds++) {
          const v = disp[row + si + ds]!;
          m += v;
          m2 += v * v;
        }
      }
      m /= 25;
      sum += Math.sqrt(Math.max(0, m2 / 25 - m * m));
      cnt++;
    }
  }
  return cnt > 0 ? sum / cnt : 0;
}

function lateralLagAcf(
  disp: Uint8ClampedArray,
  L: number,
  S: number,
  lag: number,
  mask: (i: number) => boolean,
): number {
  let sA = 0;
  let sB = 0;
  let cnt = 0;
  for (let li = 0; li < L - lag; li++) {
    for (let si = 0; si < S; si++) {
      const i0 = li * S + si;
      const i1 = (li + lag) * S + si;
      if (!mask(i0) || !mask(i1)) continue;
      sA += disp[i0]!;
      sB += disp[i1]!;
      cnt++;
    }
  }
  if (cnt < 20) return 0;
  const mA = sA / cnt;
  const mB = sB / cnt;
  let cov = 0;
  let vA = 0;
  let vB = 0;
  for (let li = 0; li < L - lag; li++) {
    for (let si = 0; si < S; si++) {
      const i0 = li * S + si;
      const i1 = (li + lag) * S + si;
      if (!mask(i0) || !mask(i1)) continue;
      const dA = disp[i0]! - mA;
      const dB = disp[i1]! - mB;
      cov += dA * dB;
      vA += dA * dA;
      vB += dB * dB;
    }
  }
  return vA > 1e-6 && vB > 1e-6 ? cov / Math.sqrt(vA * vB) : 0;
}

function bloodLowFreqBlobStd(arr: ArrayLike<number>, L: number, S: number, mask: (i: number) => boolean): number {
  const vals: number[] = [];
  for (let li = 3; li < L - 3; li++) {
    for (let si = 3; si < S - 3; si++) {
      const idx = li * S + si;
      if (!mask(idx)) continue;
      let acc = 0;
      let n = 0;
      for (let dl = -3; dl <= 3; dl++) {
        const row = (li + dl) * S;
        for (let ds = -3; ds <= 3; ds++) {
          const j = row + si + ds;
          if (!mask(j)) continue;
          acc += arr[j]!;
          n++;
        }
      }
      if (n >= 40) vals.push(acc / n);
    }
  }
  if (vals.length < 20) return 0;
  const m = vals.reduce((a, b) => a + b, 0) / vals.length;
  const v = vals.reduce((a, b) => a + (b - m) * (b - m), 0) / vals.length;
  return Math.sqrt(v);
}

describe('R69 · EchoRealNet-GL v11 16-ch 4-MRT Polar U-Net + 4-Frame Temporal Ring + Beam FiLM + 3 Scanners', () => {
  it('matches PyTorch FP32 reference probes within 1e-5 across all 24 states (3 styles x 2 harmonics x valid 0..3) and obeys size budgets', () => {
    assert.equal(REFINER_VERSION, 11);
    assert.ok(REFINER_VARIANT.startsWith('v11'), `expected v11 variant, got ${REFINER_VARIANT}`);
    assert.equal(REFINER_VARIANT, REFINER_V11_PROBE_VARIANT);
    assert.equal(REFINER_CHANNELS, 16);
    assert.equal(REFINER_PARAMS, 12343);
    assert.equal(REFINER_WEIGHT_TEX_W, 37);
    assert.equal(REFINER_WEIGHT_TEX_H, 97);
    assert.ok(
      REFINER_WEIGHTS_FP16_B64.length >= 30000 && REFINER_WEIGHTS_FP16_B64.length <= 38000,
      `FP16 Base64 payload must be populated and <= 38 KB, got ${REFINER_WEIGHTS_FP16_B64.length} B`,
    );
    const weightsFile = path.resolve(import.meta.dirname, 'postprocess/neuralRefinerWeights.ts');
    assert.ok(
      fs.statSync(weightsFile).size <= 45000,
      `neuralRefinerWeights.ts exceeds 45 KB budget (${fs.statSync(weightsFile).size} B)`,
    );

    const tex = getRefinerWeightsTexels();
    assert.equal(tex.length, REFINER_WEIGHT_TEX_W * REFINER_WEIGHT_TEX_H * 4);
    for (let i = 0; i < tex.length; i++) assert.ok(Number.isFinite(tex[i]), `non-finite weight at ${i}`);

    assert.deepEqual(extractUniformNames(GLSL_REFINER_C1_FRAG), [...REFINER_C1_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_CONV16_FRAG), [...REFINER_CONV16_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_DOWN_FRAG), [...REFINER_DOWN_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_FUSE_FRAG), [...REFINER_FUSE_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_HEAD_FRAG), [...REFINER_HEAD_UNIFORMS].sort());
    assert.ok(!GLSL_REFINER_HEAD_FRAG.includes('harmonicDetail'));

    let checked = 0;
    for (const style of NEURAL_SCANNER_STYLES) {
      for (const htag of ['thi', 'fund'] as const) {
        for (const valid of [0, 1, 2, 3] as const) {
          const key = `${style}_${htag}_v${valid}`;
          const probe = REFINER_V11_PARITY_PROBES[key];
          assert.ok(probe, `missing parity probe ${key}`);
          const L = probe.lines;
          const S = probe.samples;
          const inT = new Float32Array(L * S);
          const in1 = new Float32Array(L * S);
          const in2 = new Float32Array(L * S);
          const in3 = new Float32Array(L * S);
          for (let li = 0; li < L; li++) {
            const yy = li / (L - 1);
            for (let si = 0; si < S; si++) {
              const xx = si / (S - 1);
              const idx = li * S + si;
              inT[idx] = 0.5 + 0.34 * Math.sin(xx * 6.0) * Math.cos(yy * 5.0);
              in1[idx] = 0.48 + 0.3 * Math.sin(xx * 5.5 + 0.25) * Math.cos(yy * 4.8 - 0.15);
              in2[idx] = 0.47 + 0.28 * Math.sin(xx * 5.2 + 0.5) * Math.cos(yy * 4.6 - 0.3);
              in3[idx] = 0.46 + 0.27 * Math.sin(xx * 4.9 + 0.75) * Math.cos(yy * 4.4 - 0.45);
            }
          }
          const out = new Float32Array(L * S);
          applyNeuralRefinerPolar(
            inT,
            out,
            L,
            S,
            1.0,
            {
              prev1: valid >= 1 ? in1 : null,
              prev2: valid >= 2 ? in2 : null,
              prev3: valid >= 3 ? in3 : null,
              valid,
            },
            style,
            beamFromVector(probe.beam),
          );
          for (const pt of probe.pts) {
            const got = out[pt.l * S + pt.s]!;
            assert.ok(
              Math.abs(got - pt.val) < 1e-5,
              `${key} (${pt.l},${pt.s}): got=${got.toFixed(6)}, expected=${pt.val.toFixed(6)}`,
            );
          }
          let mean = 0;
          for (let i = 0; i < out.length; i++) mean += out[i]!;
          mean /= out.length;
          let variance = 0;
          for (let i = 0; i < out.length; i++) variance += (out[i]! - mean) ** 2;
          const std = Math.sqrt(variance / out.length);
          assert.ok(Math.abs(mean - probe.mean) < 1e-5, `${key} mean=${mean} vs ${probe.mean}`);
          assert.ok(Math.abs(std - probe.std) < 1e-5, `${key} std=${std} vs ${probe.std}`);
          checked++;
        }
      }
    }
    assert.equal(checked, 24);
  });

  it('handles odd & high polar grids, strictly bounds residuals, and responds to scanner style and acquisition beam FiLM', () => {
    const L = 25;
    const S = 33;
    const src = new Float32Array(L * S);
    const p1 = new Float32Array(L * S);
    const p2 = new Float32Array(L * S);
    const p3 = new Float32Array(L * S);
    for (let i = 0; i < src.length; i++) {
      src[i] = ((i * 53) % 256) / 255;
      p1[i] = ((i * 53 + 9) % 256) / 255;
      p2[i] = ((i * 53 + 17) % 256) / 255;
      p3[i] = ((i * 53 + 25) % 256) / 255;
    }
    const temporal = { prev1: p1, prev2: p2, prev3: p3, valid: 3 as const };
    const outs = new Map<NeuralScannerStyle, Float32Array>();
    for (const style of NEURAL_SCANNER_STYLES) {
      const dst = new Float32Array(L * S);
      applyNeuralRefinerPolar(src, dst, L, S, 1.0, temporal, style);
      for (let i = 0; i < dst.length; i++) {
        assert.ok(Number.isFinite(dst[i]) && dst[i]! >= 0 && dst[i]! <= 1);
        assert.ok(Math.abs(dst[i]! - src[i]!) <= REFINER_MAX_DELTA + 1e-6);
      }
      outs.set(style, dst);
    }
    const meanAbsDiff = (a: Float32Array, b: Float32Array) => {
      let s = 0;
      for (let i = 0; i < a.length; i++) s += Math.abs(a[i]! - b[i]!);
      return s / a.length;
    };
    assert.ok(meanAbsDiff(outs.get('vivid')!, outs.get('epiq')!) > 0.005, 'vivid and epiq should differ');
    assert.ok(meanAbsDiff(outs.get('vivid')!, outs.get('pocus')!) > 0.005, 'vivid and pocus should differ');
    assert.ok(meanAbsDiff(outs.get('epiq')!, outs.get('pocus')!) > 0.008, 'epiq and pocus should differ');

    // Verify Acquisition Beam FiLM genuinely conditions THI vs Fundamental
    const fundOut = new Float32Array(L * S);
    applyNeuralRefinerPolar(src, fundOut, L, S, 1.0, temporal, 'vivid', {
      harmonics: false,
      frequencyMHz: 1.75,
      depthCm: 20,
      focusCm: 6,
    });
    assert.ok(meanAbsDiff(outs.get('vivid')!, fundOut) > 1e-3, 'beam FiLM should adapt to THI/freq/depth/focus');

    assert.equal(neuralStyleIndex('vivid'), 0);
    assert.equal(neuralStyleIndex('epiq'), 1);
    assert.equal(neuralStyleIndex('pocus'), 2);
    assert.equal(neuralStyleIndex(undefined), 0);
  });

  it('differentiates GE Vivid / Philips EPIQ / POCUS texture & speckle in HIGH A4C/PLAX with zero LV cavity cloud and balanced pericardium', (t) => {
    const renderer = new ProceduralSliceRenderer();
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);

    const renderSteady = (viewId: 'a4c' | 'plax', style: NeuralScannerStyle | null, basePhase: number) => {
      const target = getViewTarget(viewId)!;
      const pose = poseFromControl(thorax, canonicalControl(target, heart, thorax));
      const beam = beamFrameFromPose(pose, 1);
      const settings = {
        ...DEFAULT_ACQUISITION,
        persistence: 0,
        neuralRefiner: style ? 1 : 0,
        ...(style ? { neuralStyle: style } : {}),
      };
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      const display = new Uint8ClampedArray(spec.lines * spec.samples);
      const state = createConsoleState(c.seed);
      const steps = style ? 4 : 1;
      for (let k = steps - 1; k >= 0; k--) {
        const ph = (basePhase - k * 0.015 + 1) % 1;
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        renderer.render(
          { heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) },
          beam,
          spec,
          ph,
          frame,
        );
        applyConsole(frame, settings, state, display);
      }
      if (style) assert.equal(state.refinerHistory?.valid, 3);
      return { frame, display, spec };
    };

    const meanStruct = (
      res: { frame: { structure: Uint8Array; tissue: Uint8Array }; display: Uint8ClampedArray },
      fn: (st: number, ti: number) => boolean,
    ) => {
      let s = 0,
        n = 0;
      for (let i = 0; i < res.display.length; i++) {
        if (fn(res.frame.structure[i]!, res.frame.tissue[i]!)) {
          s += res.display[i]!;
          n++;
        }
      }
      return n > 0 ? s / n : 0;
    };

    const a4cRaw = renderSteady('a4c', null, 0.0);
    const a4cVivid = renderSteady('a4c', 'vivid', 0.0);
    const a4cEpiq = renderSteady('a4c', 'epiq', 0.0);
    const a4cPocus = renderSteady('a4c', 'pocus', 0.0);
    const { lines: L, samples: S } = a4cVivid.spec;
    const isMyo = (i: number) => {
      const st = a4cVivid.frame.structure[i]!;
      return st >= Structure.LvWallSeptal && st <= Structure.LvApex;
    };
    const isLv = (i: number) => a4cVivid.frame.structure[i] === Structure.LvCavity;

    // 1) Zero LV cavity cloud & clean blood hierarchy (no low-freq floating haze vs raw!)
    const lvVivid = meanStruct(a4cVivid, (st) => st === Structure.LvCavity);
    const lvEpiq = meanStruct(a4cEpiq, (st) => st === Structure.LvCavity);
    const lvPocus = meanStruct(a4cPocus, (st) => st === Structure.LvCavity);
    const deltaBuf = (a: Uint8ClampedArray, b: Uint8ClampedArray) =>
      Float32Array.from(a, (x, i) => x - b[i]!);
    const blobRaw = bloodLowFreqBlobStd(a4cRaw.display, L, S, isLv);
    const blobVivid = bloodLowFreqBlobStd(a4cVivid.display, L, S, isLv);
    const blobEpiq = bloodLowFreqBlobStd(a4cEpiq.display, L, S, isLv);
    const blobDeltaV = bloodLowFreqBlobStd(deltaBuf(a4cVivid.display, a4cRaw.display), L, S, isLv);
    const blobDeltaE = bloodLowFreqBlobStd(deltaBuf(a4cEpiq.display, a4cRaw.display), L, S, isLv);
    const blobDeltaP = bloodLowFreqBlobStd(deltaBuf(a4cPocus.display, a4cRaw.display), L, S, isLv);
    assert.ok(lvEpiq <= lvVivid + 2.5, `EPIQ LV blood (${lvEpiq.toFixed(1)}) vs Vivid (${lvVivid.toFixed(1)})`);
    assert.ok(lvVivid <= 55, `Vivid LV blood (${lvVivid.toFixed(1)}) should remain dark & anechoic`);
    assert.ok(lvPocus <= 70, `POCUS LV blood (${lvPocus.toFixed(1)}) should stay clinically legible`);
    assert.ok(
      blobVivid <= blobRaw + 0.5 && blobEpiq <= blobRaw + 0.5,
      `LV interior low-freq variance should not exceed raw (raw=${blobRaw.toFixed(2)}, vivid=${blobVivid.toFixed(2)}, epiq=${blobEpiq.toFixed(2)})`,
    );
    assert.ok(
      blobDeltaV < 1.5 && blobDeltaE < 1.5 && blobDeltaP < 1.5,
      `LV cavity injected low-freq cloud delta vivid=${blobDeltaV.toFixed(2)} epiq=${blobDeltaE.toFixed(2)} pocus=${blobDeltaP.toFixed(2)}`,
    );

    // 2) Genuine scanner differentiation on myocardium: pairwise MAE >= 3 grey, EPIQ < Vivid < POCUS localStd (>= 8%), lateral ACF spread (>= 10%)
    const myoMae = (a: Uint8ClampedArray, b: Uint8ClampedArray) => {
      let s = 0,
        n = 0;
      for (let i = 0; i < a.length; i++) {
        if (!isMyo(i)) continue;
        s += Math.abs(a[i]! - b[i]!);
        n++;
      }
      return n > 0 ? s / n : 0;
    };
    const maeVE = myoMae(a4cVivid.display, a4cEpiq.display);
    const maeVP = myoMae(a4cVivid.display, a4cPocus.display);
    const maeEP = myoMae(a4cEpiq.display, a4cPocus.display);
    const stdE = local5x5Std(a4cEpiq.display, L, S, isMyo);
    const stdV = local5x5Std(a4cVivid.display, L, S, isMyo);
    const stdP = local5x5Std(a4cPocus.display, L, S, isMyo);
    const acf3E = lateralLagAcf(a4cEpiq.display, L, S, 3, isMyo);
    const acf3V = lateralLagAcf(a4cVivid.display, L, S, 3, isMyo);
    const acf3P = lateralLagAcf(a4cPocus.display, L, S, 3, isMyo);
    const stdSpread = (stdP - stdE) / Math.max(1e-6, stdV);
    const acfSpread = (acf3E - acf3P) / Math.max(1e-6, Math.abs(acf3V));
    t.diagnostic(
      `A4C scanners · MAE(V-E=${maeVE.toFixed(1)}, V-P=${maeVP.toFixed(1)}, E-P=${maeEP.toFixed(1)}) ` +
        `locStd(E=${stdE.toFixed(2)} < V=${stdV.toFixed(2)} < P=${stdP.toFixed(2)}, spread=${(stdSpread * 100).toFixed(1)}%) ` +
        `acfLat3(E=${acf3E.toFixed(3)} > V=${acf3V.toFixed(3)} > P=${acf3P.toFixed(3)}, spread=${(acfSpread * 100).toFixed(1)}%) ` +
        `lvMean(E=${lvEpiq.toFixed(1)}, V=${lvVivid.toFixed(1)}, P=${lvPocus.toFixed(1)}) blobDelta=${blobDeltaV.toFixed(2)}/${blobDeltaE.toFixed(2)}/${blobDeltaP.toFixed(2)}`,
    );
    assert.ok(maeVE >= 3.0, `Vivid vs EPIQ myo MAE (${maeVE.toFixed(2)}) < 3.0 grey`);
    assert.ok(maeVP >= 3.0, `Vivid vs POCUS myo MAE (${maeVP.toFixed(2)}) < 3.0 grey`);
    assert.ok(maeEP >= 5.0, `EPIQ vs POCUS myo MAE (${maeEP.toFixed(2)}) < 5.0 grey`);
    assert.ok(stdE < stdV && stdV < stdP, `expected localStd EPIQ (${stdE.toFixed(2)}) < Vivid (${stdV.toFixed(2)}) < POCUS (${stdP.toFixed(2)})`);
    assert.ok(stdSpread >= 0.08, `localStd spread (${(stdSpread * 100).toFixed(1)}%) < 8%`);
    assert.ok(acf3E > acf3V && acf3V > acf3P && acfSpread >= 0.1, `lateral ACF3 spread (${(acfSpread * 100).toFixed(1)}%) < 10%`);

    // 3) Post-R67 PLAX pericardium protection (never over-brightens posterior pericardium vs raw!)
    const plaxRaw = renderSteady('plax', null, 0.0);
    const plaxVivid = renderSteady('plax', 'vivid', 0.0);
    const periRaw = meanStruct(plaxRaw, (_st, ti) => ti === Tissue.Pericardium);
    const periVivid = meanStruct(plaxVivid, (_st, ti) => ti === Tissue.Pericardium);
    assert.ok(
      periVivid <= periRaw + 12,
      `PLAX pericardium should stay balanced (vivid=${periVivid.toFixed(1)} vs raw=${periRaw.toFixed(1)})`,
    );
  });

  it('enforces decoupled 4-frame RefinerHistory state machine in SimulatorCore across persistence=0, style/presentation toggles, beat wrap, pose jump, and freeze/scrub', () => {
    const c = loadCaseById('normal-excellent-window');
    const models = buildCaseModels(c, REST_PATIENT);
    const a4cProbe = canonicalControl(getViewTarget('a4c')!, models.heart, models.thorax);
    const plaxProbe = canonicalControl(getViewTarget('plax')!, models.heart, models.thorax);
    const inp = baseInput({
      probe: a4cProbe,
      quality: 'low',
      rendererBackend: 'procedural',
      settings: {
        ...DEFAULT_ACQUISITION,
        persistence: 0,
        neuralRefiner: 1,
        neuralStyle: 'vivid',
      },
    });
    const core = new SimulatorCore(c, inp, { createGpu: () => ({ renderer: null, reason: 'test-cpu' }) });
    try {
      // 1) Progress valid 0 -> 1 -> 2 -> 3 even with persistence = 0
      const stepFrame = () => {
        let out: SimOutput | null = null;
        for (let guard = 0; guard < 12 && !out; guard++) out = core.step(0.034);
        assert.ok(out, 'expected SimulatorCore to produce a frame');
        return out;
      };
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 1);
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 2);
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 3);
      const epochWarm = core.refinerHistoryStatus.epoch;

      // 2) Presentation & style toggles preserve the 4-frame pre-refiner ring
      core.setInput({
        ...inp,
        settings: {
          ...inp.settings,
          neuralStyle: 'epiq',
          grayMap: 's-curve',
          tintMap: 'sepia',
          edgeEnhance: 0.4,
        },
      });
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 3);
      assert.equal(core.refinerHistoryStatus.epoch, epochWarm);

      // 3) Freeze keeps byte-identical output on repeated ticks and ordinary 80 ms unfreeze (matching sim.worker FROZEN_TICK_MS) keeps history warm
      core.setInput({ ...inp, frozen: true, cineOffset: 0 });
      const fr0 = core.step(0.08);
      assert.ok(fr0);
      const snap = new Uint8ClampedArray(fr0.rgba).slice();
      assert.equal(core.step(0.08), null, 'unchanged frozen frame must not recompose');
      // Force re-composition with an identical frozen display size toggle and verify byte-for-byte identity
      core.setInput({ ...inp, frozen: true, cineOffset: 0, settings: { ...inp.settings } });
      const fr1 = core.step(0.08);
      assert.ok(fr1);
      assert.deepEqual(new Uint8ClampedArray(fr1.rgba), snap, 'frozen frame must be byte-identical across recompositions');
      assert.equal(core.refinerHistoryStatus.valid, 3);
      core.setInput({ ...inp, frozen: false, cineOffset: 0 });
      // First live tick after ordinary unfreeze carries the 80 ms frozen worker cadence
      const resumed = core.step(0.08);
      assert.ok(resumed, 'expected live frame on first 80 ms tick after ordinary unfreeze');
      assert.equal(core.refinerHistoryStatus.valid, 3);
      assert.equal(core.refinerHistoryStatus.epoch, epochWarm);

      // 4) Natural beat wrap preserves warm 4-frame ring
      const phaseBefore = core.currentPhase;
      let wrapped = false;
      for (let i = 0; i < 40; i++) {
        const prevPh = core.currentPhase;
        stepFrame();
        if (core.currentPhase < prevPh) {
          wrapped = true;
          break;
        }
      }
      assert.ok(wrapped && phaseBefore >= 0, 'expected cardiac beat wrap');
      assert.equal(core.refinerHistoryStatus.valid, 3);
      assert.equal(core.refinerHistoryStatus.epoch, epochWarm);

      // 5) Unfreezing AFTER scrubbing away from newest frame resets history (valid -> 1 after next frame)
      core.setInput({ ...inp, frozen: true, cineOffset: -2 });
      core.step(0.05);
      core.setInput({ ...inp, frozen: false, cineOffset: 0 });
      assert.equal(core.refinerHistoryStatus.valid, 0);
      const epochAfterScrub = core.refinerHistoryStatus.epoch;
      assert.ok(epochAfterScrub > epochWarm);
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 1);
      stepFrame();
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 3);

      // 6) Pose jump (A4C -> PLAX) immediately resets history before forming the new frame
      core.setInput({ ...inp, probe: plaxProbe });
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 1);
      assert.ok(core.refinerHistoryStatus.epoch > epochAfterScrub);

      // 7) Pre-refiner acquisition setting change (gainDb) resets history
      stepFrame();
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 3);
      const epochBeforeGain = core.refinerHistoryStatus.epoch;
      core.setInput({ ...inp, probe: plaxProbe, settings: { ...inp.settings, gainDb: inp.settings.gainDb + 6 } });
      stepFrame();
      assert.equal(core.refinerHistoryStatus.valid, 1);
      assert.ok(core.refinerHistoryStatus.epoch > epochBeforeGain);
    } finally {
      core.dispose();
    }
  });

  it('persists neuralStyle in prefs/store, clamps invalid values, keeps refinerHistoryKey presentation-invariant, and records style in review reports', () => {
    const parsed = parsePrefs({ neuralRealism: true, neuralStyle: 'epiq' });
    assert.equal(parsed.neuralStyle, 'epiq');
    const bad = parsePrefs({ neuralStyle: 'unknown-scanner' });
    assert.equal(bad.neuralStyle, undefined);
    assert.equal(pickPrefs({ neuralStyle: 'pocus' }).neuralStyle, 'pocus');

    const clampedBad = clampSettings({ ...DEFAULT_ACQUISITION, neuralStyle: 'invalid' as NeuralScannerStyle });
    assert.equal(clampedBad.neuralStyle, 'vivid');
    const clampedOk = clampSettings({ ...DEFAULT_ACQUISITION, neuralStyle: 'pocus' });
    assert.equal(clampedOk.neuralStyle, 'pocus');

    const sVivid = { ...DEFAULT_ACQUISITION, neuralRefiner: 1, neuralStyle: 'vivid' as const };
    const sEpiq = { ...DEFAULT_ACQUISITION, neuralRefiner: 1, neuralStyle: 'epiq' as const };
    assert.notEqual(persistenceSettingsKey(sVivid), persistenceSettingsKey(sEpiq));
    assert.notEqual(acquisitionSettingsKey(sVivid), acquisitionSettingsKey(sEpiq));
    assert.equal(refinerHistoryKey(sVivid), refinerHistoryKey(sEpiq));
    assert.equal(
      refinerHistoryKey(sVivid),
      refinerHistoryKey({ ...sVivid, grayMap: 'vivid', tintMap: 'sepia', persistence: 0, edgeEnhance: 0.9, invertLR: true }),
    );
    assert.notEqual(refinerHistoryKey(sVivid), refinerHistoryKey({ ...sVivid, harmonics: !sVivid.harmonics }));

    const inp1 = baseInput({ neuralRealism: true, neuralStyle: 'vivid' });
    const inp2 = baseInput({ neuralRealism: true, neuralStyle: 'pocus' });
    assert.notEqual(simInputKey(inp1), simInputKey(inp2));

    const prevStyle = useSimStore.getState().ui.neuralStyle;
    const prevUi = useSimStore.getState().ui;
    const prevMode = useSimStore.getState().mode;
    const prevFrozen = useSimStore.getState().frozen;
    try {
      useSimStore.getState().setUi({ neuralStyle: 'epiq' });
      assert.equal(useSimStore.getState().ui.neuralStyle, 'epiq');
      const report = buildReviewReport({
        caseId: 'normal-excellent-window',
        caseTitle: 'Normal',
        mode: 'sandbox',
        workerMode: 'worker',
        input: { ...inp1, neuralStyle: 'epiq' },
        hud: null as SimOutput | null,
        note: '',
        markers: [],
        url: 'http://localhost:3001/',
      });
      const md = reportToMarkdown(report);
      assert.match(md, /Realismo HD EPIQ/);

      const legacyInput = { ...inp1 };
      delete legacyInput.neuralStyle;
      const legacyReport = buildReviewReport({
        caseId: 'normal-excellent-window',
        caseTitle: 'Normal',
        mode: 'sandbox',
        workerMode: 'worker',
        input: legacyInput,
        hud: null as SimOutput | null,
        note: '',
        markers: [],
        url: 'http://localhost:3001/',
      });
      useSimStore.getState().loadReviewReport(legacyReport);
      assert.equal(useSimStore.getState().ui.neuralStyle, 'vivid');

      const corruptReport = {
        ...legacyReport,
        input: { ...legacyReport.input, neuralStyle: 123 as unknown as NeuralScannerStyle },
      };
      assert.match(reportToMarkdown(corruptReport), /Realismo HD VIVID/);
      useSimStore.getState().loadReviewReport(corruptReport);
      assert.equal(useSimStore.getState().ui.neuralStyle, 'vivid');
    } finally {
      useSimStore.setState({ ui: { ...prevUi, neuralStyle: prevStyle }, mode: prevMode, frozen: prevFrozen });
    }
  });
});
