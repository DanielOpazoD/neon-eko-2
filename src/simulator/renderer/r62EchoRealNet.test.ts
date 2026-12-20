import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { parsePrefs, pickPrefs } from '@/app/prefs';
import { buildReviewReport, reportToMarkdown } from '@/app/review';
import { useSimStore } from '@/app/store';
import { clampSettings } from '@/app/store/helpers';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  acquisitionSettingsKey,
  analysisSettingsKey,
  persistenceSettingsKey,
  simInputKey,
} from '@/simulator/core/acquisitionKeys';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { reviewExportInput } from '@/ui/ReviewPanel';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { SimulatedCanvas } from './gpu/simulatedGl';
import { Webgl2Renderer } from './gpu/webgl2Renderer';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import {
  applyNeuralRefinerPolar,
  getRefinerWeightsTexels,
  GLSL_REFINER_C1_FRAG,
  GLSL_REFINER_CONV8_FRAG,
  GLSL_REFINER_HEAD_FRAG,
  REFINER_C1_UNIFORMS,
  REFINER_CONV8_UNIFORMS,
  REFINER_HEAD_UNIFORMS,
  REFINER_WEIGHT_TEX_H,
  REFINER_WEIGHT_TEX_W,
} from './postprocess/neuralRefiner';
import {
  REFINER_CHANNELS,
  REFINER_MAX_DELTA,
  REFINER_PARITY_PROBE,
  REFINER_VARIANT,
} from './postprocess/neuralRefinerWeights';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function extractUniformNames(glsl: string): string[] {
  return [...glsl.matchAll(/^uniform\s+\w+\s+(\w+)\s*;/gm)].map((m) => m[1]!).sort();
}

describe('R62 · EchoRealNet-GL Polar WebGL2 Sim-to-Real Micro-Refiner', () => {
  it('matches PyTorch FP32 reference probe within 1e-5 (including borders/corners) and synchronizes GLSL uniform tables', () => {
    assert.ok(REFINER_VARIANT.startsWith('v10'), `expected v10 variant, got ${REFINER_VARIANT}`);
    assert.equal(REFINER_CHANNELS, 8);
    assert.ok(REFINER_MAX_DELTA >= 0.14 && REFINER_MAX_DELTA <= 0.22);
    const tex = getRefinerWeightsTexels();
    assert.equal(tex.length, REFINER_WEIGHT_TEX_W * REFINER_WEIGHT_TEX_H * 4);
    for (let i = 0; i < tex.length; i++) assert.ok(Number.isFinite(tex[i]), `non-finite weight at ${i}`);

    assert.deepEqual(extractUniformNames(GLSL_REFINER_C1_FRAG), [...REFINER_C1_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_CONV8_FRAG), [...REFINER_CONV8_UNIFORMS].sort());
    assert.deepEqual(extractUniformNames(GLSL_REFINER_HEAD_FRAG), [...REFINER_HEAD_UNIFORMS].sort());

    const L = REFINER_PARITY_PROBE.lines;
    const S = REFINER_PARITY_PROBE.samples;
    const inp = new Float32Array(L * S);
    for (let li = 0; li < L; li++) {
      const yy = li / (L - 1);
      for (let si = 0; si < S; si++) {
        const xx = si / (S - 1);
        inp[li * S + si] = 0.5 + 0.35 * Math.sin(xx * 6.0) * Math.cos(yy * 5.0);
      }
    }
    const out = new Float32Array(L * S);
    applyNeuralRefinerPolar(inp, out, L, S, 1.0);

    for (const pt of REFINER_PARITY_PROBE.pts) {
      const got = out[pt.l * S + pt.s]!;
      assert.ok(
        Math.abs(got - pt.val) < 1e-5,
        `probe (${pt.l},${pt.s}): got=${got.toFixed(6)}, expected=${pt.val.toFixed(6)}`,
      );
    }
    let mean = 0;
    for (let i = 0; i < out.length; i++) mean += out[i]!;
    mean /= out.length;
    let variance = 0;
    for (let i = 0; i < out.length; i++) variance += (out[i]! - mean) ** 2;
    const std = Math.sqrt(variance / out.length);
    assert.ok(Math.abs(mean - REFINER_PARITY_PROBE.mean) < 1e-5, `mean=${mean}`);
    assert.ok(Math.abs(std - REFINER_PARITY_PROBE.std) < 1e-5, `std=${std}`);
  });

  it('enforces exact identity at strength=0 or grids < 3x3, strictly bounds residual by maxDelta*strength, and stays finite under extreme inputs', () => {
    // Grids < 3x3 copy unchanged
    for (const [gl, gs] of [
      [1, 1],
      [2, 2],
      [2, 10],
      [10, 2],
    ] as const) {
      const a = new Float32Array(gl * gs).fill(0.37);
      const b = new Float32Array(gl * gs);
      applyNeuralRefinerPolar(a, b, gl, gs, 1.0);
      for (let i = 0; i < a.length; i++) assert.equal(b[i], a[i]);
    }

    const L = 24;
    const S = 32;
    const src = new Float32Array(L * S);
    const dst = new Float32Array(L * S);

    // Exact identity when strength <= 0 or NaN, and negative/zero dims return cleanly without throwing
    for (let i = 0; i < src.length; i++) src[i] = ((i * 73) % 256) / 255;
    for (const sOff of [0, -0.5, Number.NaN]) {
      dst.fill(0.11);
      applyNeuralRefinerPolar(src, dst, L, S, sOff);
      for (let i = 0; i < src.length; i++) assert.equal(dst[i], src[i]);
    }
    applyNeuralRefinerPolar(src, dst, 0, S, 1.0);
    applyNeuralRefinerPolar(src, dst, -3, S, 1.0);

    // Strength > 1 clamps identically to strength = 1, and in-place (src === dst) is bit-identical
    const out1 = new Float32Array(L * S);
    const outOver = new Float32Array(L * S);
    const inPlace = new Float32Array(src);
    applyNeuralRefinerPolar(src, out1, L, S, 1.0);
    applyNeuralRefinerPolar(src, outOver, L, S, 2.5);
    applyNeuralRefinerPolar(inPlace, inPlace, L, S, 1.0);
    for (let i = 0; i < out1.length; i++) {
      assert.equal(outOver[i], out1[i], `strength=2.5 diverged from 1.0 at ${i}`);
      assert.equal(inPlace[i], out1[i], `in-place diverged from out-of-place at ${i}`);
    }

    // Bounded residual & finite [0, 1] across blackout, whiteout, impulse, and half-strength
    for (const [label, fillFn] of [
      ['blackout', () => 0],
      ['whiteout', () => 1],
      ['impulse', (i: number) => (i === 12 * S + 16 ? 1 : 0)],
      ['ramp', (i: number) => i / (L * S - 1)],
    ] as const) {
      for (let i = 0; i < src.length; i++) src[i] = fillFn(i);
      for (const strength of [0.5, 1.0]) {
        applyNeuralRefinerPolar(src, dst, L, S, strength);
        const lim = REFINER_MAX_DELTA * strength + 1e-6;
        for (let i = 0; i < dst.length; i++) {
          const v = dst[i]!;
          assert.ok(Number.isFinite(v) && v >= 0 && v <= 1, `${label} s=${strength} out of [0,1]: ${v}`);
          assert.ok(
            Math.abs(v - src[i]!) <= lim,
            `${label} s=${strength} delta=${Math.abs(v - src[i]!).toFixed(4)} > ${lim.toFixed(4)}`,
          );
        }
      }
    }
  });

  it('keeps LV cavity clean, enhances myocardial texture heterogeneity, and stays temporally smooth in HIGH A4C without altering DEFAULT_ACQUISITION', () => {
    assert.equal(DEFAULT_ACQUISITION.neuralRefiner, undefined);

    const renderer = new ProceduralSliceRenderer();
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const target = getViewTarget('a4c')!;
    const pose = poseFromControl(thorax, canonicalControl(target, heart, thorax));
    const beam = beamFrameFromPose(pose, 1);

    const renderPhase = (phase: number, neuralRefiner: number) => {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const settings = { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner };
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, frame);
      const display = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, settings, createConsoleState(c.seed), display);
      return { frame, display };
    };

    const base0 = renderPhase(0.0, 0);
    const ref0 = renderPhase(0.0, 1);
    const base1 = renderPhase(0.04, 0);
    const ref1 = renderPhase(0.04, 1);

    // Radiometric corridor: LV blood stays clean (<= 55 u8), myocardium keeps strong contrast, texture std lifts
    let lvSum = 0,
      lvN = 0,
      myoSum = 0,
      myoN = 0,
      baseMyoSum = 0;
    for (let i = 0; i < ref0.display.length; i++) {
      const st = ref0.frame.structure[i]!;
      if (st === Structure.LvCavity) {
        lvSum += ref0.display[i]!;
        lvN++;
      } else if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
        myoSum += ref0.display[i]!;
        baseMyoSum += base0.display[i]!;
        myoN++;
      }
    }
    const lvMean = lvSum / lvN;
    const myoMean = myoSum / myoN;
    const baseMyoMean = baseMyoSum / myoN;
    let varBase = 0,
      varRef = 0;
    for (let i = 0; i < ref0.display.length; i++) {
      const st = ref0.frame.structure[i]!;
      if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
        varBase += (base0.display[i]! - baseMyoMean) ** 2;
        varRef += (ref0.display[i]! - myoMean) ** 2;
      }
    }
    const stdBase = Math.sqrt(varBase / myoN);
    const stdRef = Math.sqrt(varRef / myoN);
    assert.ok(lvMean >= 28 && lvMean <= 55, `A4C ED refined LV blood mean=${lvMean.toFixed(1)}`);
    assert.ok(myoMean - lvMean >= 45, `A4C ED refined myo-blood contrast=${(myoMean - lvMean).toFixed(1)}`);
    assert.ok(stdRef > stdBase, `A4C ED refined myo std (${stdRef.toFixed(1)}) should enrich texture vs base (${stdBase.toFixed(1)})`);

    // Temporal cine smoothness: residual delta between adjacent phases stays smoothly bounded
    let diffSum = 0;
    for (let i = 0; i < ref0.display.length; i++) {
      const d0 = ref0.display[i]! - base0.display[i]!;
      const d1 = ref1.display[i]! - base1.display[i]!;
      diffSum += Math.abs(d1 - d0);
    }
    const meanResidualDrift = diffSum / ref0.display.length;
    assert.ok(meanResidualDrift < 6.0, `adjacent-phase residual drift=${meanResidualDrift.toFixed(2)} u8`);

    // M-mode / AMM single-line call (line !== undefined) skips EchoRealNet-GL completely
    const singleSettings0 = { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner: 0 };
    const singleSettings1 = { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner: 1 };
    const lineOpts = { noisePulses: 2, edgeStep: 1 };
    const dLine0 = new Uint8ClampedArray(base0.display.length);
    const dLine1 = new Uint8ClampedArray(base0.display.length);
    applyConsole(base0.frame, singleSettings0, createConsoleState(c.seed), dLine0, undefined, lineOpts);
    applyConsole(base0.frame, singleSettings1, createConsoleState(c.seed), dLine1, undefined, lineOpts);
    assert.deepEqual(dLine1, dLine0, 'M-mode/AMM single-line console pass must bypass EchoRealNet-GL');
  });

  it('wires prefs, clampSettings, acquisitionKeys, CPU fallback guard, review round-trip, and WebGL2 lifecycle safely', () => {
    assert.equal(clampSettings({ ...DEFAULT_ACQUISITION, neuralRefiner: 1.8 }).neuralRefiner, 1);
    assert.equal(clampSettings({ ...DEFAULT_ACQUISITION, neuralRefiner: -0.4 }).neuralRefiner, 0);
    assert.equal(clampSettings({ ...DEFAULT_ACQUISITION, neuralRefiner: Number.NaN }).neuralRefiner, 0);
    assert.equal(clampSettings({ ...DEFAULT_ACQUISITION }).neuralRefiner, undefined);

    const undef = { ...DEFAULT_ACQUISITION };
    const off0 = { ...DEFAULT_ACQUISITION, neuralRefiner: 0 };
    const on = { ...DEFAULT_ACQUISITION, neuralRefiner: 1 };
    assert.equal(analysisSettingsKey(undef), analysisSettingsKey(on), 'tutor analysis key must not flash');
    assert.notEqual(persistenceSettingsKey(undef), persistenceSettingsKey(on), 'persistence must invalidate cleanly');
    assert.notEqual(acquisitionSettingsKey(undef), acquisitionSettingsKey(on), 'acquisition key must reflect refiner');
    assert.notEqual(
      acquisitionSettingsKey(undef),
      acquisitionSettingsKey(off0),
      'acquisition key must distinguish explicit neuralRefiner=0 from undefined',
    );

    const inpBase = baseInput({ neuralRealism: true });
    assert.notEqual(
      simInputKey(inpBase),
      simInputKey({ ...inpBase, neuralRealism: false }),
      'simInputKey must reflect neuralRealism toggle',
    );
    assert.notEqual(
      simInputKey(inpBase),
      simInputKey({ ...inpBase, settings: { ...inpBase.settings, neuralRefiner: 0 } }),
      'simInputKey must distinguish neuralRefiner=0 from undefined when neuralRealism is true',
    );

    const parsed = parsePrefs({ neuralRealism: false, showEcg: true, neuralRealismBad: 123 });
    assert.equal(parsed.neuralRealism, false);
    const picked = pickPrefs({ neuralRealism: true });
    assert.equal(picked.neuralRealism, true);

    // CPU-only SimulatorCore skips implicit neuralRealism=true (preventing 150ms CPU stalls) while honoring explicit settings.neuralRefiner=1
    const cNorm = loadCaseById('normal-excellent-window');
    const runCpuStep0 = (overrides: Partial<ReturnType<typeof baseInput>>) => {
      const core = new SimulatorCore(
        cNorm,
        baseInput({
          quality: 'low',
          settings: { ...DEFAULT_ACQUISITION, persistence: 0 },
          ...overrides,
        }),
        { createGpu: () => ({ renderer: null, reason: 'cpu-test' }) },
      );
      try {
        const out = core.step(0);
        assert.ok(out, 'expected initial frame from SimulatorCore.step(0)');
        return new Uint8Array(out.rgba.slice(0));
      } finally {
        core.dispose();
      }
    };
    const pxOff = runCpuStep0({ neuralRealism: false });
    const pxPref = runCpuStep0({ neuralRealism: true });
    const pxExplicit = runCpuStep0({
      neuralRealism: false,
      settings: { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner: 1 },
    });
    assert.deepEqual(
      pxPref,
      pxOff,
      'CPU-only fallback must bypass implicit neuralRealism preference',
    );
    let explicitDiffs = 0;
    for (let i = 0; i < pxExplicit.length; i += 4) {
      if (pxExplicit[i] !== pxOff[i]) explicitDiffs++;
    }
    assert.ok(explicitDiffs > 100, 'explicit settings.neuralRefiner=1 must still run on CPU for 1:1 parity');

    // ReviewReport round-trip restores ui.neuralRealism (including false on legacy pre-R62 reports) & frozen export preserves acq.neuralRealism
    const prevState = useSimStore.getState();
    const savedUi = { ...prevState.ui };
    const savedMode = prevState.mode;
    try {
      useSimStore.setState({ mode: 'sandbox', ui: { ...savedUi, devMode: true, neuralRealism: true } });
      const legacyReport = buildReviewReport({
        caseId: 'normal-excellent-window',
        caseTitle: 'Normal',
        mode: 'sandbox',
        workerMode: 'main',
        input: baseInput({}),
        hud: null,
        note: '',
        markers: [],
      });
      delete legacyReport.input.neuralRealism;
      useSimStore.getState().loadReviewReport(legacyReport);
      assert.equal(useSimStore.getState().ui.neuralRealism, false, 'legacy pre-R62 review report must disable neuralRealism');

      const r62Report = buildReviewReport({
        caseId: 'normal-excellent-window',
        caseTitle: 'Normal',
        mode: 'sandbox',
        workerMode: 'main',
        input: baseInput({ neuralRealism: true }),
        hud: null,
        note: '',
        markers: [],
      });
      assert.match(reportToMarkdown(r62Report), /Realismo HD/);
      useSimStore.getState().loadReviewReport(r62Report);
      assert.equal(useSimStore.getState().ui.neuralRealism, true, 'R62 review report must restore neuralRealism=true');

      const frozenHud = {
        frozen: true,
        acquisition: {
          modality: '2d',
          probe: baseInput().probe,
          patient: baseInput().patient,
          settings: baseInput().settings,
          color: baseInput().color,
          spectral: baseInput().spectral,
          cursorThetaRad: 0,
          gateDepthCm: 9,
          neuralRealism: false,
          modelVersion: 1,
          tablesVersion: 1,
          phaseMarks: { endDiastole: 0, endSystole: 0.35, eWave: 0.65, aWave: 0.9 },
          stripAcquisitionId: null,
          colorTimeS: null,
        },
      } as unknown as SimOutput;
      const exported = reviewExportInput(baseInput({ neuralRealism: true }), frozenHud);
      assert.equal(exported.neuralRealism, false, 'frozen reviewExportInput must preserve frame acquisition neuralRealism');
    } finally {
      useSimStore.setState({ mode: savedMode, ui: savedUi });
    }

    // Strict WebGL2 lifecycle test: 0 FBO feedback loops across R1..R5, clean unit unbind, and 0 resource leaks on dispose
    const simCanvas = new SimulatedCanvas();
    const livePrograms = new Set<object>();
    const liveTextures = new Set<object>();
    const liveFbs = new Set<object>();
    const fboAttachments = new Map<object, Map<number, object | null>>();
    const boundTex = new Map<number, object | null>();
    let activeUnit = 0;
    let boundFb: object | null = null;
    let drawCount = 0;
    let lastViewport: [number, number] = [0, 0];
    const hasPrevLocs = new Set<object>();
    const hasPrevCalls: number[] = [];
    const baseGl = simCanvas.gl;
    const trackedGl = new Proxy(baseGl, {
      get(target, prop) {
        if (prop === 'createProgram') return () => { const p = target.createProgram()!; livePrograms.add(p); return p; };
        if (prop === 'deleteProgram') return (p: WebGLProgram | null) => { if (p) livePrograms.delete(p); target.deleteProgram(p); };
        if (prop === 'createTexture') return () => { const t = target.createTexture()!; liveTextures.add(t); return t; };
        if (prop === 'deleteTexture') return (t: WebGLTexture | null) => { if (t) liveTextures.delete(t); target.deleteTexture(t); };
        if (prop === 'createFramebuffer') return () => { const f = target.createFramebuffer()!; liveFbs.add(f); return f; };
        if (prop === 'deleteFramebuffer') return (f: WebGLFramebuffer | null) => { if (f) { liveFbs.delete(f); fboAttachments.delete(f); } target.deleteFramebuffer(f); };
        if (prop === 'activeTexture') return (unit: number) => { activeUnit = unit - target.TEXTURE0; target.activeTexture(unit); };
        if (prop === 'bindTexture') return (_tgt: number, tex: WebGLTexture | null) => { boundTex.set(activeUnit, tex); target.bindTexture(_tgt, tex); };
        if (prop === 'bindFramebuffer') return (_tgt: number, fb: WebGLFramebuffer | null) => { boundFb = fb; target.bindFramebuffer(_tgt, fb); };
        if (prop === 'viewport') return (x: number, y: number, vw: number, vh: number) => { lastViewport = [vw, vh]; target.viewport(x, y, vw, vh); };
        if (prop === 'getUniformLocation') return (p: WebGLProgram, name: string) => {
          const loc = target.getUniformLocation(p, name);
          if (name === 'uHasPrev' && loc) hasPrevLocs.add(loc);
          return loc;
        };
        if (prop === 'uniform1i') return (loc: WebGLUniformLocation | null, v: number) => {
          if (loc && hasPrevLocs.has(loc)) hasPrevCalls.push(v);
          target.uniform1i(loc, v);
        };
        if (prop === 'framebufferTexture2D') return (_tgt: number, att: number, _tt: number, tex: WebGLTexture | null, _lvl: number) => {
          if (boundFb) {
            let map = fboAttachments.get(boundFb);
            if (!map) fboAttachments.set(boundFb, (map = new Map()));
            map.set(att, tex);
          }
          target.framebufferTexture2D(_tgt, att, _tt, tex, _lvl);
        };
        if (prop === 'drawArrays') return (...args: Parameters<WebGL2RenderingContext['drawArrays']>) => {
          drawCount++;
          if (boundFb) {
            const atts = fboAttachments.get(boundFb);
            if (atts) {
              for (const attTex of atts.values()) {
                if (!attTex) continue;
                for (const [unit, t] of boundTex.entries()) {
                  assert.notEqual(t, attTex, `WebGL2 feedback loop on draw #${drawCount} at texture unit ${unit}`);
                }
              }
            }
          }
          target.drawArrays(...args);
        };
        const val = Reflect.get(target, prop);
        return typeof val === 'function' ? val.bind(target) : val;
      },
    }) as WebGL2RenderingContext;

    const renderer = new Webgl2Renderer(trackedGl);
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const pose = poseFromControl(thorax, canonicalControl(getViewTarget('a4c')!, heart, thorax));
    const beam = beamFrameFromPose(pose, 1);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    const state = createConsoleState(c.seed);
    for (const [tier, sri, nr, pers] of [
      ['low', 0.35, 1, 0.35],
      ['low', 0, 1, 0.35],
      ['medium', 0.35, 1, 0.35],
      ['medium', 0.35, 0, 0],
    ] as const) {
      const settings = { ...DEFAULT_ACQUISITION, sri, neuralRefiner: nr, persistence: pers };
      const spec = polarSpecFor(settings, tier);
      const frame = allocPolarFrame(spec);
      const out = new Uint8ClampedArray(spec.lines * spec.samples);
      const ok = renderer.renderDisplay(
        { heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) },
        beam,
        spec,
        0,
        frame,
        undefined,
        { settings, state, needSegments: false },
        out,
      );
      assert.equal(ok, true);
      assert.deepEqual(lastViewport, [spec.samples, spec.lines], 'full-res viewport must be restored after coarse passes');
      for (const unit of [2, 3, 4, 5, 6]) assert.equal(boundTex.get(unit) ?? null, null, `unit ${unit} left bound`);
    }
    // Frame 0 (cold): uHasPrev=0; Frame 1 (same low grid, persistence>0): uHasPrev=1; Frame 2 (resized to medium): uHasPrev=0!
    assert.deepEqual(hasPrevCalls, [0, 1, 0], 'polar target resize must invalidate preRefValid so uHasPrev resets to 0');
    assert.ok(drawCount >= 30, `expected >= 30 WebGL2 drawArrays across passes, got ${drawCount}`);
    renderer.dispose();
    assert.equal(livePrograms.size, 0, `leaked ${livePrograms.size} WebGL2 programs on dispose`);
    assert.equal(liveTextures.size, 0, `leaked ${liveTextures.size} WebGL2 textures on dispose`);
    assert.equal(liveFbs.size, 0, `leaked ${liveFbs.size} WebGL2 framebuffers on dispose`);
  });
});
