import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { parsePrefs, pickPrefs } from '@/app/prefs';
import { imageStrainOn, useSimStore } from '@/app/store';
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
import { SegmentImageToggle } from '@/ui/SegmentImageToggle';
import { drawAiStrainLayer, formatStrainValue, resetAiStrainOverlay } from '@/ui/display/aiStrainOverlay';
import { AI_INPUT_SIZE, sectorCropBox, segmentGrayscale128 } from './mobileEchoUnet';
import { ECHO_FLOW_NET_INT8 } from './echoFlowWeights';
import {
  AiBullseyeStrainCache,
  FLOW_INPUT_SIZE,
  advanceStrainKnots,
  computeBeatStrainFromPixels,
  downsample128To96,
  extractLvWallKnotsFromMask,
  finalizeBeatStrainFromTrajectories,
  interpolateStrainAtPhase,
  isTriplaneStrainView,
  runEchoFlowNet96,
  strainColorRgb,
  type BeatStrainResult,
  type StrainApicalView,
} from './echoStrainFlow';

function stagedStore<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
  const initial = store.getInitialState();
  const saved: Partial<T> = {};
  for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
  Object.assign(initial, patch);
  try {
    run();
  } finally {
    Object.assign(initial, saved);
  }
}

function renderBeatCrops(caseId: string, viewId: StrainApicalView, numFrames = 13, invertLR = false) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const renderer = new ProceduralSliceRenderer();
  const target = getViewTarget(viewId)!;
  const pose = poseFromControl(thorax, canonicalControl(target, heart, thorax));
  const beam = beamFrameFromPose(pose, 1);
  // Instantaneous per-frame HIGH render (persistence=0 matches high-fps steady-state with zero low-fps IIR lag)
  const settings = { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner: 1, neuralStyle: 'vivid' as const };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  const state = createConsoleState(c.seed);
  const dispW = 512;
  const dispH = 400;
  const layout = computeSectorMapping(spec, dispW, dispH, invertLR, 1);
  const crop = sectorCropBox(layout);
  const rgba = new Uint8ClampedArray(dispW * dispH * 4);
  const display = new Uint8ClampedArray(spec.lines * spec.samples);

  // Consistently sample 128×128 (un-flipping horizontally under invertLR just like aiStrainOverlay) and bilinearly downsample to 96×96
  const sampleCrop128 = (): Float32Array => {
    const out = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
    for (let y = 0; y < AI_INPUT_SIZE; y++) {
      const py = Math.min(dispH - 1, Math.max(0, Math.floor(crop.sy + ((y + 0.5) * crop.sh) / AI_INPUT_SIZE)));
      const row = y * AI_INPUT_SIZE;
      for (let x = 0; x < AI_INPUT_SIZE; x++) {
        const px = Math.min(dispW - 1, Math.max(0, Math.floor(crop.sx + ((x + 0.5) * crop.sw) / AI_INPUT_SIZE)));
        const dstX = invertLR ? AI_INPUT_SIZE - 1 - x : x;
        out[row + dstX] = rgba[(py * dispW + px) * 4]! / 255;
      }
    }
    return out;
  };

  const ejectionEnd = tables.timings.ejectionEndS / tables.rrS;
  const frames96: Float32Array[] = [];
  const phases: number[] = [];
  let edMask128: Uint8Array | null = null;

  for (let i = 0; i < numFrames; i++) {
    // Trigger the closest slot of this sparse cine at actual valve closure.
    const phase = i === Math.round(ejectionEnd * (numFrames - 1)) ? ejectionEnd : i / (numFrames - 1);
    const evalPhase = phase >= 1 ? 0 : phase;
    const hp = computeHeartPose(heart, cycleStateAt(tables, evalPhase));
    renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) }, beam, spec, evalPhase, frame);
    applyConsole(frame, settings, state, display);
    scanConvert(display, spec, layout, rgba);
    const g128 = sampleCrop128();
    if (i === 0) {
      const seg = segmentGrayscale128(g128, crop, layout.pxPerCm, false, 1, {
        apexX: layout.apexX,
        apexY: layout.apexY,
        depthCm: layout.depthCm,
        pxPerCm: layout.pxPerCm,
      });
      edMask128 = seg.mask;
    }
    frames96.push(downsample128To96(g128));
    phases.push(phase);
  }
  return { frames96, phases, ejectionEnd, edMask128: edMask128!, aspectX: crop.sw / Math.max(1, crop.sh) };
}

describe('R70 · Auto-Strain GLS via pixel-only EchoFlowNet-Int8', () => {
  it('matches PyTorch Int8 parityProbe within 1e-4 and produces near-zero flow on static frames', () => {
    const SZ = FLOW_INPUT_SIZE;
    const probe = ECHO_FLOW_NET_INT8.parityProbe;
    assert.equal(probe.size, SZ);
    const i0 = new Float32Array(SZ * SZ);
    const i1 = new Float32Array(SZ * SZ);
    for (let y = 0; y < SZ; y++) {
      const yy = y / (SZ - 1);
      for (let x = 0; x < SZ; x++) {
        const xx = x / (SZ - 1);
        i0[y * SZ + x] = 0.5 + 0.35 * Math.sin(xx * 9.0) * Math.cos(yy * 7.0);
        i1[y * SZ + x] = 0.5 + 0.35 * Math.sin((xx - 0.02) * 9.0) * Math.cos((yy + 0.015) * 7.0);
      }
    }
    const flow = runEchoFlowNet96(i0, i1);
    const area = SZ * SZ;
    let sumVx = 0;
    let sumVy = 0;
    for (let i = 0; i < area; i++) {
      assert.ok(Number.isFinite(flow[i]) && Number.isFinite(flow[area + i]));
      sumVx += flow[i]!;
      sumVy += flow[area + i]!;
    }
    assert.ok(Math.abs(sumVx / area - probe.meanVx) < 1e-4, `meanVx mismatch`);
    assert.ok(Math.abs(sumVy / area - probe.meanVy) < 1e-4, `meanVy mismatch`);
    for (const pt of probe.pts) {
      const idx = pt.y * SZ + pt.x;
      assert.ok(Math.abs(flow[idx]! - pt.vx) < 1e-4, `vx(${pt.x},${pt.y}) mismatch`);
      assert.ok(Math.abs(flow[area + idx]! - pt.vy) < 1e-4, `vy(${pt.x},${pt.y}) mismatch`);
    }

    const staticFlow = runEchoFlowNet96(i0, i0);
    let meanMag = 0;
    for (let i = 0; i < area; i++) meanMag += Math.hypot(staticFlow[i]!, staticFlow[area + i]!);
    meanMag /= area;
    assert.ok(meanMag < 0.30, `synthetic static flow mean magnitude too high: ${meanMag.toFixed(4)} px`);
  });

  it('tracks physiologic GLS purely from HIGH pixels with invertLR invariance: normal vs HFrEF vs focal inferior RWMA vs A3C', () => {
    const normA4c = renderBeatCrops('normal-excellent-window', 'a4c', 13, false);
    const resNorm = computeBeatStrainFromPixels(normA4c.frames96, normA4c.phases, normA4c.edMask128, 'a4c', true, normA4c.aspectX, normA4c.ejectionEnd);
    assert.ok(resNorm, 'normal A4C beat strain should succeed');
    assert.ok(
      resNorm.glsPct <= -16.0 && resNorm.glsPct >= -25.0,
      `Normal A4C GLS=${resNorm.glsPct.toFixed(1)}% expected in [-25, -16]%`,
    );
    assert.ok(resNorm.confidence >= 0.75, `Normal A4C confidence=${resNorm.confidence.toFixed(2)}`);

    // invertLR=true mirror invariance on real HIGH echo frames
    const normA4cFlip = renderBeatCrops('normal-excellent-window', 'a4c', 13, true);
    const resFlip = computeBeatStrainFromPixels(normA4cFlip.frames96, normA4cFlip.phases, normA4cFlip.edMask128, 'a4c', true, normA4cFlip.aspectX, normA4cFlip.ejectionEnd);
    assert.ok(resFlip, 'flipped normal A4C beat strain should succeed');
    assert.ok(
      Math.abs(resFlip.glsPct - resNorm.glsPct) < 0.8,
      `invertLR GLS drift too large: ${resFlip.glsPct.toFixed(2)}% vs ${resNorm.glsPct.toFixed(2)}%`,
    );

    // Incremental frame-by-frame API matches batch computeBeatStrainFromPixels bit-for-bit
    const knots0 = extractLvWallKnotsFromMask(normA4c.edMask128, normA4c.aspectX)!;
    const rawTraj = [knots0];
    for (let t = 0; t < normA4c.frames96.length - 1; t++) {
      rawTraj.push(advanceStrainKnots(rawTraj[t]!, normA4c.frames96[t]!, normA4c.frames96[t + 1]!));
    }
    const resInc = finalizeBeatStrainFromTrajectories(rawTraj, normA4c.phases, 'a4c', true, normA4c.aspectX, normA4c.ejectionEnd);
    assert.ok(resInc);
    assert.ok(Math.abs(resInc.glsPct - resNorm.glsPct) < 1e-9);

    // Real static echo frame (both identical and distinct live-noise realizations at phase=0)
    // has near-zero optical flow over the cardiac ROI (< 0.04 px) through the pure Int8 CNN pass
    const cardiacRoiStaticFlow = (a: Float32Array, b: Float32Array) => {
      const f = runEchoFlowNet96(a, b);
      let sum = 0;
      let count = 0;
      for (let y = 0; y < FLOW_INPUT_SIZE; y++) {
        const my = Math.min(AI_INPUT_SIZE - 1, Math.floor(((y + 0.5) * AI_INPUT_SIZE) / FLOW_INPUT_SIZE));
        for (let x = 0; x < FLOW_INPUT_SIZE; x++) {
          const mx = Math.min(AI_INPUT_SIZE - 1, Math.floor(((x + 0.5) * AI_INPUT_SIZE) / FLOW_INPUT_SIZE));
          if (normA4c.edMask128[my * AI_INPUT_SIZE + mx]! === 0) continue;
          const idx = y * FLOW_INPUT_SIZE + x;
          sum += Math.hypot(f[idx]!, f[FLOW_INPUT_SIZE * FLOW_INPUT_SIZE + idx]!);
          count++;
        }
      }
      assert.ok(count > 500, `expected substantial cardiac ROI, got ${count} px`);
      return sum / count;
    };
    const echoStaticIdentical = cardiacRoiStaticFlow(normA4c.frames96[0]!, normA4c.frames96[0]!);
    const echoStaticLiveNoise = cardiacRoiStaticFlow(normA4c.frames96[0]!, normA4c.frames96[normA4c.frames96.length - 1]!);
    assert.ok(echoStaticIdentical < 0.04, `real echo static flow (identical)=${echoStaticIdentical.toFixed(4)} px`);
    assert.ok(echoStaticLiveNoise < 0.04, `real echo static flow (live noise)=${echoStaticLiveNoise.toFixed(4)} px`);

    // HFrEF severely reduced GLS cleanly separated from Normal
    const hfrefA4c = renderBeatCrops('hfref-severe-mr', 'a4c', 13, false);
    const resHfref = computeBeatStrainFromPixels(hfrefA4c.frames96, hfrefA4c.phases, hfrefA4c.edMask128, 'a4c', true, hfrefA4c.aspectX, hfrefA4c.ejectionEnd);
    assert.ok(resHfref, 'HFrEF A4C beat strain should succeed');
    assert.ok(resHfref.glsPct >= -10.5, `HFrEF GLS=${resHfref.glsPct.toFixed(1)}% expected >= -10.5%`);
    assert.ok(
      resHfref.glsPct - resNorm.glsPct >= 8.0,
      `Normal (${resNorm.glsPct.toFixed(1)}%) vs HFrEF (${resHfref.glsPct.toFixed(1)}%) separation >= 8 pts`,
    );

    // Focal inferior RWMA in A2C: impaired inferior wall (segments 0,1,2 — esp. akinetic mid-inferior seg 1)
    // vs preserved opposing anterior wall (3,4,5) with knots anchored strictly on LV myocardium (no LA/valve hook)
    const rwmaA2c = renderBeatCrops('inferior-rwma', 'a2c', 13, false);
    const resRwma = computeBeatStrainFromPixels(rwmaA2c.frames96, rwmaA2c.phases, rwmaA2c.edMask128, 'a2c', true, rwmaA2c.aspectX, rwmaA2c.ejectionEnd);
    assert.ok(resRwma, 'inferior-rwma A2C beat strain should succeed');
    const infWall = (resRwma.segmentPeakPct[0] + resRwma.segmentPeakPct[1] + resRwma.segmentPeakPct[2]) / 3;
    const antWall = (resRwma.segmentPeakPct[3] + resRwma.segmentPeakPct[4] + resRwma.segmentPeakPct[5]) / 3;
    assert.ok(
      infWall - antWall >= 2.0,
      `inferior-rwma A2C should separate impaired inferior wall (${infWall.toFixed(1)}%) from preserved anterior wall (${antWall.toFixed(1)}%)`,
    );
    assert.ok(
      resRwma.segmentPeakPct[1] - antWall >= 4.5,
      `inferior-rwma A2C mid-inferior infarct (${resRwma.segmentPeakPct[1].toFixed(1)}%) must separate sharply from anterior wall (${antWall.toFixed(1)}%)`,
    );

    // A3C normal view completes full 16-segment AHA regional polar map (seg 17 excluded per ASE/EACVI 2015), while A5C is excluded
    const normA3c = renderBeatCrops('normal-excellent-window', 'a3c', 13, false);
    const resA3c = computeBeatStrainFromPixels(normA3c.frames96, normA3c.phases, normA3c.edMask128, 'a3c', true, normA3c.aspectX, normA3c.ejectionEnd);
    assert.ok(resA3c, 'normal A3C beat strain should succeed');

    const cache = new AiBullseyeStrainCache();
    assert.equal(isTriplaneStrainView('a4c'), true);
    assert.equal(isTriplaneStrainView('a2c'), true);
    assert.equal(isTriplaneStrainView('a3c'), true);
    assert.equal(isTriplaneStrainView('a5c'), false);

    cache.record('study-1', resNorm);
    // Recording A5C must NOT inflate 2P/3P or write AHA segment 2
    const fakeA5c: BeatStrainResult = { ...resNorm, view: 'a5c', ahaIds: [2, 8, 14, 16, 12, 6] };
    cache.record('study-1', fakeA5c);
    assert.equal(cache.getBullseye('study-1').viewsAcquired.length, 1);
    assert.equal(cache.getBullseye('study-1').segments.has(2), false);

    cache.record('study-1', resRwma);
    cache.record('study-1', resA3c);
    const be = cache.getBullseye('study-1');
    // Cached summary reference is memoized (zero allocations per frame)
    assert.strictEqual(cache.getBullseye('study-1'), be);
    assert.equal(be.viewsAcquired.length, 3);
    assert.equal(be.segments.size, 16, 'A4C+A2C+A3C must populate all 16 regional AHA segments (excluding seg 17 per ASE/EACVI)');
    assert.equal(be.segments.has(17), false, 'apical cap segment 17 is excluded from regional quantification per ASE/EACVI 2015');
    assert.ok(be.meanGlsPct !== null && Number.isFinite(be.meanGlsPct));
    assert.equal(cache.getBullseye('study-2').viewsAcquired.length, 0);
  });

  it('rejects a missing AVC frame instead of publishing the post-systolic minimum', () => {
    const knots = Array.from({ length: 37 }, (_, x) => ({ x, y: 1 }));
    const beat = (avc: number) => finalizeBeatStrainFromTrajectories(
      [knots, knots, knots, knots], [0.01, 0.40, 0.53, 1], 'a4c', true, 1, avc,
    );
    assert.equal(beat(0.44), null);
    assert.equal(beat(NaN), null);
    assert.equal(beat(0.425)?.peakFrameIdx, 1);
    assert.equal(beat(0.426), null);
  });

  it('maintains C0 phase-wrap continuity (0.999 -> 0.001) and handles empty trajectories safely', () => {
    const emptyRes: BeatStrainResult = {
      view: 'a4c',
      ejectionEnd: 0.4,
      layer: 'mid-miocárdico',
      glsPct: 0,
      segmentPeakPct: [0, 0, 0, 0, 0, 0],
      segmentCurvesPct: [[], [], [], [], [], []],
      glsCurvePct: [],
      phases: [],
      knotsByFrame: [],
      peakFrameIdx: 0,
      ahaIds: [3, 9, 14, 16, 12, 6],
      segmentLabels: ['BS', 'MS', 'AS', 'AL', 'ML', 'BL'],
      confidence: 0,
    };
    const emptyOut = interpolateStrainAtPhase(emptyRes, 0.4);
    assert.equal(emptyOut.knots01.length, 0);
    assert.equal(emptyOut.glsPct, 0);

    // Non-zero start phase [0.15..0.90]: interpolation across 0.999 -> 0.001 must be strictly C0-continuous
    const mkKnots = (shift: number) => Array.from({ length: 37 }, (_, k) => ({ x: 0.2 + k * 0.01 + shift, y: 0.5 }));
    const resWrap: BeatStrainResult = {
      ...emptyRes,
      phases: [0.15, 0.35, 0.55, 0.75, 0.90],
      glsCurvePct: [0, -16, -12, -8, -4],
      segmentCurvesPct: [
        [0, -16, -12, -8, -4],
        [0, -16, -12, -8, -4],
        [0, -16, -12, -8, -4],
        [0, -16, -12, -8, -4],
        [0, -16, -12, -8, -4],
        [0, -16, -12, -8, -4],
      ],
      knotsByFrame: [mkKnots(0), mkKnots(0.05), mkKnots(0.03), mkKnots(0.02), mkKnots(0.01)],
    };
    const beforeWrap = interpolateStrainAtPhase(resWrap, 0.999);
    const afterWrap = interpolateStrainAtPhase(resWrap, 0.001);
    assert.ok(
      Math.abs(beforeWrap.glsPct - afterWrap.glsPct) < 0.08,
      `wrap jump too large: ${beforeWrap.glsPct.toFixed(3)} -> ${afterWrap.glsPct.toFixed(3)}`,
    );
    assert.ok(Math.abs(beforeWrap.knots01[0]!.x - afterWrap.knots01[0]!.x) < 0.001);
  });

  it('enforces blind exam privacy (including direct drawAiStrainLayer guard), persists prefs, and formats strain cleanly', () => {
    const parsed = parsePrefs({ imageStrain: true });
    assert.equal(parsed.imageStrain, true);
    assert.equal(parsePrefs({ imageStrain: 'yes' }).imageStrain, undefined);
    assert.equal(pickPrefs({ imageStrain: true }).imageStrain, true);

    assert.equal(imageStrainOn({ mode: 'sandbox', ui: { imageStrain: true } as ReturnType<typeof useSimStore.getState>['ui'] }), true);
    assert.equal(imageStrainOn({ mode: 'guided', ui: { imageStrain: true } as ReturnType<typeof useSimStore.getState>['ui'] }), true);
    assert.equal(imageStrainOn({ mode: 'exam', ui: { imageStrain: true } as ReturnType<typeof useSimStore.getState>['ui'] }), false);

    // Direct drawAiStrainLayer invocation in exam mode must never touch canvas context
    let drew = false;
    const mockCtx = new Proxy(
      {},
      {
        get() {
          drew = true;
          return () => {};
        },
      },
    ) as unknown as CanvasRenderingContext2D;
    const examStore = {
      ...useSimStore.getState(),
      mode: 'exam' as const,
      ui: { ...useSimStore.getState().ui, imageStrain: true },
    };
    drawAiStrainLayer(mockCtx, null, { width: 640, height: 480, sector: { x: 0, y: 0, width: 640, height: 480 } } as unknown as SimOutput, examStore, '2d');
    assert.equal(drew, false, 'drawAiStrainLayer must draw nothing in exam mode');
    resetAiStrainOverlay();

    // SegmentImageToggle exposes Strain in sandbox and renders nothing in exam mode
    const baseUi = useSimStore.getInitialState().ui;
    stagedStore(useSimStore, { mode: 'sandbox', ui: { ...baseUi, imageStrain: true } }, () => {
      const htmlSandbox = renderToStaticMarkup(createElement(SegmentImageToggle));
      assert.match(htmlSandbox, />Strain<\/button>/);
    });
    stagedStore(useSimStore, { mode: 'exam', ui: { ...baseUi, imageStrain: true } }, () => {
      const htmlExam = renderToStaticMarkup(createElement(SegmentImageToggle));
      assert.equal(htmlExam, '');
    });

    const normalRgb = strainColorRgb(-20);
    const akineticRgb = strainColorRgb(2);
    assert.ok(normalRgb[0] > 180 && normalRgb[2] < 80, 'normal strain should be crimson red');
    assert.ok(akineticRgb[2] > 200, 'dyskinetic strain should shift toward ice blue');
    assert.equal(formatStrainValue(-17.24), '−17,2%');
    assert.equal(formatStrainValue(0.0), '0,0%');
    assert.equal(formatStrainValue(2.5), '+2,5%');
  });
});
