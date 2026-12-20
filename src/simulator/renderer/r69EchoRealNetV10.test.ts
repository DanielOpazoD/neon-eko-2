import assert from 'node:assert/strict';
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
  simInputKey,
} from '@/simulator/core/acquisitionKeys';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import {
  applyNeuralRefinerPolar,
  getRefinerWeightsTexels,
  GLSL_REFINER_C1_FRAG,
  GLSL_REFINER_CONV8_FRAG,
  GLSL_REFINER_DOWN_FRAG,
  GLSL_REFINER_FUSE_FRAG,
  GLSL_REFINER_HEAD_FRAG,
  NEURAL_SCANNER_STYLES,
  neuralStyleIndex,
  REFINER_C1_UNIFORMS,
  REFINER_CONV8_UNIFORMS,
  REFINER_DOWN_UNIFORMS,
  REFINER_FUSE_UNIFORMS,
  REFINER_HEAD_UNIFORMS,
  REFINER_WEIGHT_TEX_H,
  REFINER_WEIGHT_TEX_W,
  type NeuralScannerStyle,
} from './postprocess/neuralRefiner';
import {
  REFINER_CHANNELS,
  REFINER_MAX_DELTA,
  REFINER_PARITY_PROBES,
  REFINER_VARIANT,
} from './postprocess/neuralRefinerWeights';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function extractUniformNames(glsl: string): string[] {
  return [...glsl.matchAll(/^uniform\s+\w+\s+(\w+)\s*;/gm)].map((m) => m[1]!).sort();
}

describe('R69 · EchoRealNet-GL v10 Multiscale Polar U-Net + Temporal Coherence + 3-Scanner FiLM', () => {
  it('matches PyTorch FP32 reference probes within 1e-5 across all 3 scanner styles (vivid/epiq/pocus) and temporal states (hasPrev=0/1)', () => {
    assert.ok(REFINER_VARIANT.startsWith('v10'), `expected v10 variant, got ${REFINER_VARIANT}`);
    assert.equal(REFINER_CHANNELS, 8);
    assert.equal(REFINER_WEIGHT_TEX_W, 19);
    assert.equal(REFINER_WEIGHT_TEX_H, 56);
    const tex = getRefinerWeightsTexels();
    assert.equal(tex.length, REFINER_WEIGHT_TEX_W * REFINER_WEIGHT_TEX_H * 4);
    for (let i = 0; i < tex.length; i++) assert.ok(Number.isFinite(tex[i]), `non-finite weight at ${i}`);

    assert.deepEqual(extractUniformNames(GLSL_REFINER_C1_FRAG), [...REFINER_C1_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_CONV8_FRAG), [...REFINER_CONV8_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_DOWN_FRAG), [...REFINER_DOWN_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_FUSE_FRAG), [...REFINER_FUSE_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_HEAD_FRAG), [...REFINER_HEAD_UNIFORMS].sort());

    for (const style of NEURAL_SCANNER_STYLES) {
      for (const hasPrev of [false, true]) {
        const key = `${style}_prev${hasPrev ? 1 : 0}`;
        const probe = REFINER_PARITY_PROBES[key];
        assert.ok(probe, `missing parity probe ${key}`);
        const L = probe.lines;
        const S = probe.samples;
        const inp = new Float32Array(L * S);
        const prev = new Float32Array(L * S);
        for (let li = 0; li < L; li++) {
          const yy = li / (L - 1);
          for (let si = 0; si < S; si++) {
            const xx = si / (S - 1);
            inp[li * S + si] = 0.5 + 0.35 * Math.sin(xx * 6.0) * Math.cos(yy * 5.0);
            prev[li * S + si] = 0.48 + 0.30 * Math.sin(xx * 5.5 + 0.25) * Math.cos(yy * 4.8 - 0.15);
          }
        }
        const out = new Float32Array(L * S);
        applyNeuralRefinerPolar(inp, out, L, S, 1.0, hasPrev ? prev : null, style);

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
      }
    }
  });

  it('handles odd polar dimensions, strictly bounds residuals, and keeps all 3 scanner profiles visibly distinct yet radiometrically safe', () => {
    // Odd grid size (e.g. 25x33) exercises clamped 2x2 downsample & 4-tap bilinear upsample cleanly
    const L = 25;
    const S = 33;
    const src = new Float32Array(L * S);
    const prev = new Float32Array(L * S);
    for (let i = 0; i < src.length; i++) {
      src[i] = ((i * 53) % 256) / 255;
      prev[i] = ((i * 53 + 9) % 256) / 255;
    }
    const outs = new Map<NeuralScannerStyle, Float32Array>();
    for (const style of NEURAL_SCANNER_STYLES) {
      const dst = new Float32Array(L * S);
      applyNeuralRefinerPolar(src, dst, L, S, 1.0, prev, style);
      for (let i = 0; i < dst.length; i++) {
        assert.ok(Number.isFinite(dst[i]) && dst[i]! >= 0 && dst[i]! <= 1);
        assert.ok(Math.abs(dst[i]! - src[i]!) <= REFINER_MAX_DELTA + 1e-6);
      }
      outs.set(style, dst);
    }
    // Verify genuine FiLM specialization across vivid, epiq, and pocus
    const meanAbsDiff = (a: Float32Array, b: Float32Array) => {
      let s = 0;
      for (let i = 0; i < a.length; i++) s += Math.abs(a[i]! - b[i]!);
      return s / a.length;
    };
    assert.ok(meanAbsDiff(outs.get('vivid')!, outs.get('epiq')!) > 0.004, 'vivid and epiq should differ');
    assert.ok(meanAbsDiff(outs.get('vivid')!, outs.get('pocus')!) > 0.004, 'vivid and pocus should differ');
    assert.ok(meanAbsDiff(outs.get('epiq')!, outs.get('pocus')!) > 0.006, 'epiq and pocus should differ');
    assert.equal(neuralStyleIndex('vivid'), 0);
    assert.equal(neuralStyleIndex('epiq'), 1);
    assert.equal(neuralStyleIndex('pocus'), 2);
    assert.equal(neuralStyleIndex(undefined), 0);
  });

  it('preserves post-R67 pericardial/posterior balance in HIGH PLAX & A4C, keeps EPIQ cavity cleanest, and stays temporally smooth', () => {
    const renderer = new ProceduralSliceRenderer();
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);

    const renderView = (viewId: 'a4c' | 'plax', style: NeuralScannerStyle | null, phase: number, state = createConsoleState(c.seed)) => {
      const target = getViewTarget(viewId)!;
      const pose = poseFromControl(thorax, canonicalControl(target, heart, thorax));
      const beam = beamFrameFromPose(pose, 1);
      const settings = {
        ...DEFAULT_ACQUISITION,
        persistence: style ? 0.35 : 0,
        neuralRefiner: style ? 1 : 0,
        ...(style ? { neuralStyle: style } : {}),
      };
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, frame);
      const display = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, settings, state, display);
      return { frame, display };
    };

    // Check A4C cavity separation across all 3 profiles (EPIQ darkest clean blood <= Vivid <= POCUS)
    const meanStruct = (res: { frame: { structure: Uint8Array; tissue: Uint8Array }; display: Uint8ClampedArray }, fn: (st: number, ti: number) => boolean) => {
      let s = 0, n = 0;
      for (let i = 0; i < res.display.length; i++) {
        if (fn(res.frame.structure[i]!, res.frame.tissue[i]!)) {
          s += res.display[i]!;
          n++;
        }
      }
      return n > 0 ? s / n : 0;
    };

    const a4cVivid = renderView('a4c', 'vivid', 0.0);
    const a4cEpiq = renderView('a4c', 'epiq', 0.0);
    const a4cPocus = renderView('a4c', 'pocus', 0.0);
    const lvVivid = meanStruct(a4cVivid, (st) => st === Structure.LvCavity);
    const lvEpiq = meanStruct(a4cEpiq, (st) => st === Structure.LvCavity);
    const lvPocus = meanStruct(a4cPocus, (st) => st === Structure.LvCavity);
    assert.ok(lvEpiq <= lvVivid + 2, `EPIQ LV blood (${lvEpiq.toFixed(1)}) should stay cleaner than Vivid (${lvVivid.toFixed(1)})`);
    assert.ok(lvVivid <= 55, `Vivid LV blood (${lvVivid.toFixed(1)}) should remain dark & anechoic`);
    assert.ok(lvPocus <= 75, `POCUS LV blood (${lvPocus.toFixed(1)}) should stay clinically legible`);

    // Check post-R67 PLAX pericardium protection (never over-brightens posterior pericardium vs raw!)
    const plaxRaw = renderView('plax', null, 0.0);
    const plaxVivid = renderView('plax', 'vivid', 0.0);
    const periRaw = meanStruct(plaxRaw, (_st, ti) => ti === Tissue.Pericardium);
    const periVivid = meanStruct(plaxVivid, (_st, ti) => ti === Tissue.Pericardium);
    assert.ok(
      periVivid <= periRaw + 12,
      `PLAX pericardium should stay balanced (vivid=${periVivid.toFixed(1)} vs raw=${periRaw.toFixed(1)})`,
    );

    // Check 2-frame temporal coherence state progression on consecutive cine frames
    const cineState = createConsoleState(c.seed);
    const f0 = renderView('a4c', 'vivid', 0.0, cineState);
    assert.ok(cineState.prevPreRef !== null && cineState.prevPreRef !== undefined);
    const f1 = renderView('a4c', 'vivid', 0.025, cineState);
    let diffSum = 0;
    for (let i = 0; i < f0.display.length; i++) diffSum += Math.abs(f1.display[i]! - f0.display[i]!);
    const meanFrameDiff = diffSum / f0.display.length;
    assert.ok(meanFrameDiff < 18, `consecutive cine frame diff should be smooth, got ${meanFrameDiff.toFixed(2)}`);
  });

  it('persists neuralStyle in prefs/store, clamps invalid values, differentiates acquisition keys, and records style in review reports', () => {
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

      // Legacy R62 report (neuralStyle omitted) must reset ui.neuralStyle back to 'vivid' rather than leaking 'epiq'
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

      // Corrupted non-string neuralStyle in imported JSON must safely fall back to 'vivid' without throwing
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
