import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { SimOutput } from '@/simulator/core/protocol';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { drawAiSegLayer, resetAiSegOverlay, resolveNavTargetView } from '@/ui/display/aiSegOverlay';
import { ECHO_NAV_NET_INT8 } from './echoNavWeights';
import {
  buildNavCue,
  EchoNavSmoother,
  isNavSupportedView,
  NAV_INPUT_SIZE,
  NAV_VIEWS,
  predictProbeNavigation,
  runEchoNavNetRaw,
  type EchoNavViewId,
} from './echoNavNet';
import { downsample128To96 } from './echoStrainFlow';
import { AI_INPUT_SIZE, sectorCropBox } from './mobileEchoUnet';

function renderPerturbedView96(
  viewId: EchoNavViewId,
  delta: { u?: number; v?: number; rot?: number; tilt?: number; rock?: number } = {},
  opts: { invertLR?: boolean; caseId?: string; phase?: number; via128?: boolean; depthCm?: number } = {},
) {
  const { invertLR = false, caseId = 'normal-excellent-window', via128 = true } = opts;
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  // Same early closure phase as the independent sweeps in scripts/calibrateEchoNav.mjs.
  const phase = opts.phase ?? 0.04;
  const renderer = new ProceduralSliceRenderer();
  const baseCtrl = canonicalControl(getViewTarget(viewId)!, heart, thorax);
  const ctrl = {
    ...baseCtrl,
    u: baseCtrl.u + (delta.u ?? 0),
    v: baseCtrl.v + (delta.v ?? 0),
    rotationDeg: baseCtrl.rotationDeg + (delta.rot ?? 0),
    tiltDeg: baseCtrl.tiltDeg + (delta.tilt ?? 0),
    rockDeg: baseCtrl.rockDeg + (delta.rock ?? 0),
  };
  const pose = poseFromControl(thorax, ctrl);
  const beam = beamFrameFromPose(pose, 1);
  const depthCm = opts.depthCm ?? (viewId === 'a4c' || viewId === 'a5c' || viewId === 'a2c' || viewId === 'a3c' ? 18 : 16);
  const settings = { ...DEFAULT_ACQUISITION, depthCm, persistence: 0, neuralRefiner: 1, neuralStyle: 'vivid' as const };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, frame);
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, createConsoleState(c.seed), display);

  const W = 512;
  const H = 400;
  const layout = computeSectorMapping(spec, W, H, invertLR, 1);
  const rgba = new Uint8ClampedArray(W * H * 4);
  scanConvert(display, spec, layout, rgba);
  const crop = sectorCropBox(layout);

  const resample = (sz: number) => {
    const buf = new Float32Array(sz * sz);
    for (let iy = 0; iy < sz; iy++) {
      const fy = Math.max(0, Math.min(H - 1, crop.sy + ((iy + 0.5) / sz) * crop.sh - 0.5));
      const y0 = Math.floor(fy);
      const y1 = Math.min(H - 1, y0 + 1);
      const wy = fy - y0;
      for (let ix = 0; ix < sz; ix++) {
        const fx = Math.max(0, Math.min(W - 1, crop.sx + ((ix + 0.5) / sz) * crop.sw - 0.5));
        const x0 = Math.floor(fx);
        const x1 = Math.min(W - 1, x0 + 1);
        const wx = fx - x0;
        const p00 = rgba[(y0 * W + x0) * 4]!;
        const p10 = rgba[(y0 * W + x1) * 4]!;
        const p01 = rgba[(y1 * W + x0) * 4]!;
        const p11 = rgba[(y1 * W + x1) * 4]!;
        buf[iy * sz + ix] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy) / 255;
      }
    }
    return buf;
  };

  if (via128) {
    const b128 = resample(AI_INPUT_SIZE);
    const out96 = new Float32Array(NAV_INPUT_SIZE * NAV_INPUT_SIZE);
    downsample128To96(b128, out96);
    return out96;
  }
  return resample(NAV_INPUT_SIZE);
}

describe('R72 · EchoNavNet-Int8 v5 Pixel-Only 6-DoF Probe Guidance Copilot', () => {
  it('matches PyTorch Int8 parityProbe (1e-3 view logits, 5e-4 deltas/onPlane), validates buffer bounds, and handles auto-target / unsupported target safely', () => {
    const SZ = NAV_INPUT_SIZE;
    const probe = ECHO_NAV_NET_INT8.parityProbe;
    assert.equal(probe.size, SZ);
    const inp = new Float32Array(SZ * SZ);
    for (let y = 0; y < SZ; y++) {
      const yy = y / (SZ - 1);
      for (let x = 0; x < SZ; x++) {
        const xx = x / (SZ - 1);
        inp[y * SZ + x] = 0.45 + 0.35 * Math.sin(xx * 8.0) * Math.cos(yy * 6.0);
      }
    }
    const a4cOut = runEchoNavNetRaw(inp, NAV_VIEWS.indexOf('a4c'));
    const plaxOut = runEchoNavNetRaw(inp, NAV_VIEWS.indexOf('plax'));

    for (let i = 0; i < probe.viewLogits.length; i++) {
      assert.ok(Math.abs(a4cOut.viewLogits[i]! - probe.viewLogits[i]!) < 1e-3, `viewLogit[${i}] mismatch`);
    }
    for (let i = 0; i < 5; i++) {
      assert.ok(Math.abs(a4cOut.normDelta[i]! - probe.a4cDelta[i]!) < 5e-4, `a4cDelta[${i}] mismatch`);
      assert.ok(Math.abs(plaxOut.normDelta[i]! - probe.plaxDelta[i]!) < 5e-4, `plaxDelta[${i}] mismatch`);
    }
    assert.ok(Math.abs(a4cOut.onPlaneLogit - probe.a4cOnPlane) < 5e-4, `a4cOnPlane mismatch`);
    assert.ok(Math.abs(plaxOut.onPlaneLogit - probe.plaxOnPlane) < 5e-4, `plaxOnPlane mismatch`);

    // Warm CPU latency stays snappy for live 2D guidance on 180 ms cadence
    // (with headroom on multi-tenant virtualized CI VMs).
    const pred = predictProbeNavigation(inp, 'a4c');
    const budgetMs = process.env.CI ? 250 : 120;
    assert.ok(pred.inferenceMs < budgetMs, `EchoNavNet warm latency too slow: ${pred.inferenceMs.toFixed(1)} ms (expected < ${budgetMs} ms)`);

    // Short buffer must throw RangeError even when invertLR=true
    assert.throws(() => predictProbeNavigation(new Float32Array(100), 'a4c', true), RangeError);

    // Unsupported runtime targetView falls back consistently to predictedView AND its matching readout head
    const autoPred = predictProbeNavigation(inp, null);
    const unsupportedPred = predictProbeNavigation(inp, 'unknown-view' as unknown as EchoNavViewId);
    assert.equal(unsupportedPred.targetView, autoPred.predictedView);
    assert.deepEqual(unsupportedPred.normDelta, autoPred.normDelta);
    assert.equal(unsupportedPred.onPlaneProb, autoPred.onPlaneProb);

    // NaN resilience
    const nanInp = new Float32Array(SZ * SZ).fill(NaN);
    const nanPred = predictProbeNavigation(nanInp, 'plax');
    assert.ok(Number.isFinite(nanPred.onPlaneProb) && Number.isFinite(nanPred.delta.rotDeg));
  });

  it('detects canonical views through live 128->96 pipeline across normal & pathology, emits opposite-sign cues across axes, and preserves asymmetric invertLR invariance', () => {
    // Canonical views via exact live 128->96 downsample path -> Plano óptimo ✓
    for (const vid of ['plax', 'psax-av', 'psax-mv', 'psax-pm', 'a4c', 'a2c', 'rv-focused', 'subcostal-4c'] as const) {
      const okPred = predictProbeNavigation(renderPerturbedView96(vid), vid);
      assert.equal(okPred.cue.axis, 'ok', `Canonical ${vid} should be on-plane, got ${okPred.cue.label}`);
      assert.ok(okPred.onPlaneProb >= 0.70, `${vid} onPlane=${okPred.onPlaneProb.toFixed(2)}`);
    }

    // Auto-target branch (targetView omitted) recognizes A4C and runs A4C readout head cleanly
    const autoA4c = predictProbeNavigation(renderPerturbedView96('a4c'));
    assert.equal(autoA4c.predictedView, 'a4c');
    assert.equal(autoA4c.targetView, 'a4c');
    assert.equal(autoA4c.cue.axis, 'ok');

    // Generalization to unseen pathology (HOCM-SAM) + systole phase (16 cm clinical depth for hyperdynamic LV)
    const hocmA4c = predictProbeNavigation(renderPerturbedView96('a4c', {}, { caseId: 'hocm-sam', phase: 0.35, depthCm: 16 }), 'a4c');
    assert.equal(hocmA4c.predictedView, 'a4c');
    assert.equal(hocmA4c.cue.axis, 'ok', `HOCM A4C ES should be on-plane, got ${hocmA4c.cue.label}`);
    const hocmPlax = predictProbeNavigation(renderPerturbedView96('plax', {}, { caseId: 'hocm-sam', phase: 0.35 }), 'plax');
    assert.equal(hocmPlax.predictedView, 'plax');
    assert.equal(hocmPlax.cue.axis, 'ok', `HOCM PLAX ES should be on-plane, got ${hocmPlax.cue.label}`);

    // PLAX lateral u +1.2 -> Deslizar ← ; vertical v +1.2 -> Bajar sonda
    const plaxU = predictProbeNavigation(renderPerturbedView96('plax', { u: 1.2 }), 'plax');
    assert.equal(plaxU.cue.axis, 'u', `PLAX u+1.2 should advise u, got ${plaxU.cue.label}`);
    assert.equal(plaxU.cue.sign, -1);

    const plaxV = predictProbeNavigation(renderPerturbedView96('plax', { v: 1.2 }), 'plax');
    assert.equal(plaxV.cue.axis, 'v', `PLAX v+1.2 should advise v, got ${plaxV.cue.label}`);
    assert.equal(plaxV.cue.sign, -1);

    // A4C tilted +12 deg crosses into A5C -> strictly off-plane for A4C (never false Plano óptimo)
    const a4cTiltPos = predictProbeNavigation(renderPerturbedView96('a4c', { tilt: 12 }), 'a4c');
    assert.ok(a4cTiltPos.onPlaneProb < 0.25, `A4C tilt+12 should be off-plane, got op=${a4cTiltPos.onPlaneProb.toFixed(2)}`);
    assert.equal(a4cTiltPos.predictedView, 'a5c');
    assert.notEqual(a4cTiltPos.cue.axis, 'ok');

    // PLAX tilt +12 / -12 emit opposite-sign tilt cues (Inclinar ↓ vs Inclinar ↑)
    const plaxTiltPos = predictProbeNavigation(renderPerturbedView96('plax', { tilt: 12 }), 'plax');
    const plaxTiltNeg = predictProbeNavigation(renderPerturbedView96('plax', { tilt: -12 }), 'plax');
    assert.ok(plaxTiltPos.delta.tiltDeg < -1.5, `PLAX tilt+12 should advise negative tilt, got ${plaxTiltPos.delta.tiltDeg.toFixed(1)} deg`);
    assert.ok(plaxTiltNeg.delta.tiltDeg > 2.0, `PLAX tilt-12 should advise positive tilt, got ${plaxTiltNeg.delta.tiltDeg.toFixed(1)} deg`);
    assert.notEqual(plaxTiltPos.cue.axis, 'ok');
    assert.notEqual(plaxTiltNeg.cue.axis, 'ok');

    const a4cTiltNeg = predictProbeNavigation(renderPerturbedView96('a4c', { tilt: -12 }), 'a4c');
    assert.equal(a4cTiltNeg.cue.axis, 'tilt', `A4C tilt-12 should advise tilt, got ${a4cTiltNeg.cue.label}`);
    assert.equal(a4cTiltNeg.cue.sign, 1);

    const a4cSlideU = predictProbeNavigation(renderPerturbedView96('a4c', { u: 1.2 }), 'a4c');
    assert.equal(a4cSlideU.cue.axis, 'u', `A4C u+1.2 should advise u slide, got ${a4cSlideU.cue.label}`);
    assert.equal(a4cSlideU.cue.sign, -1);

    const a4cSlideV = predictProbeNavigation(renderPerturbedView96('a4c', { v: 1.2 }), 'a4c');
    assert.equal(a4cSlideV.cue.axis, 'v', `A4C v+1.2 should advise v slide, got ${a4cSlideV.cue.label}`);
    assert.equal(a4cSlideV.cue.sign, -1);

    // PSAX-PM tilted -12 (toward PSAX-apex) -> detected off-plane; PSAX-AV rotated -22 -> detected off-plane
    const psaxTiltNeg = predictProbeNavigation(renderPerturbedView96('psax-pm', { tilt: -12 }), 'psax-pm');
    assert.ok(psaxTiltNeg.onPlaneProb < 0.25, `PSAX-PM tilt-12 should be off-plane, got op=${psaxTiltNeg.onPlaneProb.toFixed(2)}`);
    assert.notEqual(psaxTiltNeg.cue.axis, 'ok');

    const psaxAvRot = predictProbeNavigation(renderPerturbedView96('psax-av', { rot: -22 }), 'psax-av');
    assert.equal(psaxAvRot.onPlaneProb < 0.25, true, `PSAX-AV rot-22 should be detected off-plane`);
    assert.notEqual(psaxAvRot.cue.axis, 'ok');

    // ASYMMETRIC invertLR=true invariance: lateral u+1.2 cm flips horizontally on screen, so omitting un-flip would invert guidance!
    const a4cSlideUFlip = predictProbeNavigation(renderPerturbedView96('a4c', { u: 1.2 }, { invertLR: true }), 'a4c', true);
    assert.equal(a4cSlideUFlip.cue.axis, 'u');
    assert.equal(a4cSlideUFlip.cue.sign, -1);
    assert.ok(
      Math.abs(a4cSlideUFlip.delta.uCm - a4cSlideU.delta.uCm) < 0.20,
      `invertLR lateral u delta drift: ${a4cSlideUFlip.delta.uCm.toFixed(2)} vs ${a4cSlideU.delta.uCm.toFixed(2)}`,
    );
  });

  it('guards target resolution, 13/13 view support, off-plane cue honesty, 2-frame smoother lock/resets, and blind exam privacy', () => {
    assert.equal(NAV_VIEWS.length, 13);
    assert.equal(isNavSupportedView('plax'), true);
    assert.equal(isNavSupportedView('a4c'), true);
    assert.equal(isNavSupportedView('psax-apex'), true);
    assert.equal(isNavSupportedView('subcostal-ivc'), true);
    assert.equal(isNavSupportedView('suprasternal-arch'), true);
    assert.equal(isNavSupportedView('unknown-view'), false);
    assert.equal(isNavSupportedView(null), false);

    // Explicit unsupported targetViewId must NEVER fall back to res.viewClass (would steer learner away!)
    assert.equal(resolveNavTargetView('unknown-view', { viewClass: 'plax', viewConfidence: 0.99 }), null);
    // All 13 clinical views resolve cleanly when explicitly targeted
    assert.equal(resolveNavTargetView('subcostal-ivc', { viewClass: 'subcostal-4c', viewConfidence: 0.99 }), 'subcostal-ivc');
    assert.equal(resolveNavTargetView('psax-apex', { viewClass: 'psax-pm', viewConfidence: 0.95 }), 'psax-apex');
    assert.equal(resolveNavTargetView('suprasternal-arch', { viewClass: 'plax', viewConfidence: 0.95 }), 'suprasternal-arch');
    // Free scanning suppresses low-confidence viewClass (< 0.45) and honors confident supported viewClass
    assert.equal(resolveNavTargetView(null, { viewClass: 'a4c', viewConfidence: 0.30 }), null);
    assert.equal(resolveNavTargetView(null, { viewClass: 'a4c', viewConfidence: 0.85 }), 'a4c');
    assert.equal(resolveNavTargetView('plax', { viewClass: 'a4c', viewConfidence: 0.99 }), 'plax');

    // Off-plane with small deltas (onPlaneProb in [0.02..0.60]) NEVER falsely declares Plano óptimo -> emits 'adjust'
    for (const op of [0.02, 0.16, 0.36, 0.50, 0.60]) {
      const cue = buildNavCue([0.04, -0.03, 0.02, -0.05, 0.01], op, null);
      assert.equal(cue.axis, 'adjust', `onPlane=${op} with tiny deltas should emit adjust, got ${cue.axis}`);
    }
    // Rock axis cue mapping
    const rockCue = buildNavCue([0.01, 0.01, 0.01, 0.01, -0.55], 0.05);
    assert.equal(rockCue.axis, 'rock');
    assert.equal(rockCue.sign, -1);

    // Hysteresis keeps dominant axis stable when rival axis is within 0.08
    const cueStay = buildNavCue([0.42, 0, 0.45, 0, 0], 0.1, 'u');
    assert.equal(cueStay.axis, 'u');
    const cueSwitch = buildNavCue([0.35, 0, 0.55, 0, 0], 0.1, 'u');
    assert.equal(cueSwitch.axis, 'rot');

    // EchoNavSmoother enforces 2-frame onPlane confirmation, resets delta/lastAxis/streak on context switch, and resists NaN
    const sm = new EchoNavSmoother();
    const basePred = predictProbeNavigation(new Float32Array(NAV_INPUT_SIZE * NAV_INPUT_SIZE).fill(0.2), 'a4c');
    const okSample = { ...basePred, predictedView: 'a4c' as const, targetView: 'a4c' as const, normDelta: [0, 0, 0, 0, 0] as [number, number, number, number, number], onPlaneProb: 0.92 };
    const p1a = sm.update('study1|a4c', okSample);
    assert.equal(p1a.cue.axis, 'adjust', 'First single on-plane frame waits for 2-frame confirmation');
    const p1b = sm.update('study1|a4c', okSample);
    assert.equal(p1b.cue.axis, 'ok', 'Second consecutive coherent on-plane frame locks Plano óptimo');
    // Switching context to plax with onPlane=0.60 must NOT inherit 'ok' hysteresis (0.56) from prior a4c!
    const p2 = sm.update('study1|plax', { ...basePred, predictedView: 'plax', targetView: 'plax', normDelta: [0.05, 0, 0, 0, 0], onPlaneProb: 0.60 });
    assert.equal(p2.cue.axis, 'adjust', 'Context switch must clear prior ok hysteresis and streak');
    // NaN alpha must not poison smoother state
    const pNan = sm.update('study1|plax', { ...basePred, targetView: 'plax', normDelta: [0, 0, 0.7, 0, 0], onPlaneProb: 0.1 }, Number.NaN);
    assert.ok(Number.isFinite(pNan.onPlaneProb) && Number.isFinite(pNan.normDelta[2]));

    // Exam mode privacy: drawAiSegLayer touches zero canvas APIs in exam mode
    let touched = false;
    const proxyCtx = new Proxy({}, { get() { touched = true; return () => {}; } }) as unknown as CanvasRenderingContext2D;
    drawAiSegLayer(
      proxyCtx,
      null,
      { width: 640, height: 480, sector: { x: 0, y: 0, width: 640, height: 480 } } as unknown as SimOutput,
      { ...useSimStore.getState(), mode: 'exam', ui: { ...useSimStore.getState().ui, imageAiSeg: true } },
      '2d',
    );
    assert.equal(touched, false);
    resetAiSegOverlay();
  });
});
