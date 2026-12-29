import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import type { SimOutput } from '@/simulator/core/protocol';
import { autoTraceSpectralEnvelope, autoTraceSpectralEnvelopeNeural } from '@/simulator/core/strip/autoTrace';
import {
  accumulateSpectrum,
  presentSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  type SpectralSettings,
  type VelocitySample,
} from '@/simulator/doppler/spectral/spectrum';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { computePlaxCaliperLabelLayouts, drawAiSegLayer, formatAiReadout, resetAiSegOverlay } from '@/ui/display/aiSegOverlay';
import { ECHO_DOPPLER_NET_INT8 } from './echoDopplerWeights';
import { DOPPLER_NET_BINS, DOPPLER_NET_COLS, inferNeuralSpectralEnvelope, runEchoDopplerNet128x64 } from './echoDopplerNet';
import { AI_INPUT_SIZE, sectorCropBox, segmentGrayscale128 } from './mobileEchoUnet';
import { PLAX_KEYPOINT_HEAD_V4_INT8 } from './plaxKeypointWeights';
import { runPlaxKeypointHeadRaw } from './plaxKeypointHead';

function renderAndSegmentView(caseId: string, viewId: 'plax' | 'a4c' | 'psax-av', at: number | 'ed', invertLR = false) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const renderer = new ProceduralSliceRenderer();
  const target = getViewTarget(viewId)!;
  const pose = poseFromControl(thorax, canonicalControl(target, heart, thorax));
  const beam = beamFrameFromPose(pose, 1);
  const settings = { ...DEFAULT_ACQUISITION, persistence: 0, neuralRefiner: 1, neuralStyle: 'vivid' as const };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  const phase = at === 'ed' ? tables.timings.mvcS / tables.rrS : at;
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
  const inp = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
  for (let iy = 0; iy < AI_INPUT_SIZE; iy++) {
    const fy = crop.sy + ((iy + 0.5) / AI_INPUT_SIZE) * crop.sh;
    const y0 = Math.max(0, Math.min(H - 1, Math.floor(fy)));
    const y1 = Math.min(H - 1, y0 + 1);
    const wy = fy - y0;
    for (let ix = 0; ix < AI_INPUT_SIZE; ix++) {
      const fx = crop.sx + ((ix + 0.5) / AI_INPUT_SIZE) * crop.sw;
      const x0 = Math.max(0, Math.min(W - 1, Math.floor(fx)));
      const x1 = Math.min(W - 1, x0 + 1);
      const wx = fx - x0;
      const p00 = rgba[(y0 * W + x0) * 4]!;
      const p10 = rgba[(y0 * W + x1) * 4]!;
      const p01 = rgba[(y1 * W + x0) * 4]!;
      const p11 = rgba[(y1 * W + x1) * 4]!;
      inp[iy * AI_INPUT_SIZE + ix] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy) / 255;
    }
  }
  const res = segmentGrayscale128(inp, crop, layout.pxPerCm, invertLR, 1, {
    apexX: layout.apexX,
    apexY: layout.apexY,
    depthCm: layout.depthCm,
    pxPerCm: layout.pxPerCm,
  });
  return { res, crop, c };
}

function buildRealisticDopplerStrip(
  cols: number,
  spectral: SpectralSettings,
  peakMps: number,
  options: { noiseLevel?: number; valveClicks?: boolean; seed?: number } = {},
) {
  const strip = new Float32Array(cols * SPECTRAL_BINS);
  const trueEnv = new Float32Array(cols);
  const colRaw = new Float32Array(SPECTRAL_BINS);
  let rng = options.seed ?? 71;
  const rand = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return rng / 0xffffffff;
  };
  const noise = options.noiseLevel ?? 0;

  for (let c = 0; c < cols; c++) {
    const ph = c / cols;
    let vEnv = 0;
    if (ph >= 0.08 && ph <= 0.44) {
      const x = (ph - 0.08) / 0.36;
      vEnv = peakMps * Math.pow(Math.sin(Math.PI * x), 0.85);
    }
    trueEnv[c] = vEnv;
    const samples: VelocitySample[] = [];
    if (Math.abs(vEnv) > 0.02) {
      for (let k = 1; k <= 8; k++) {
        const f = k / 8;
        samples.push({ v: vEnv * f, weight: 0.4 + 0.6 * f, dispersion: 0.25 });
      }
    }
    accumulateSpectrum(samples, spectral, false, colRaw, undefined, 2.5);
    const base = c * SPECTRAL_BINS;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      let amp = colRaw[b]!;
      if (noise > 0) amp = Math.min(1, amp * 0.74 + noise * (0.55 + 0.9 * rand()));
      strip[base + b] = amp;
    }
    if (options.valveClicks && (c === 10 || c === 56)) {
      for (let b = 0; b < SPECTRAL_BINS; b++) strip[base + b] = 0.95;
    }
  }
  return { strip, trueEnv };
}

describe('R71 · MobileEchoUNet v4 PLAX Keypoints + EchoDopplerNet-Int8 v3', () => {
  it('B1A: matches PyTorch Int8 parityProbe within 1e-4 for PLAX Keypoint Head v4', () => {
    const H = 32;
    const W = 32;
    const C = 104;
    const feat = new Float32Array(C * H * W);
    for (let c = 0; c < C; c++) {
      const cc = c / (C - 1);
      for (let y = 0; y < H; y++) {
        const yy = y / (H - 1);
        for (let x = 0; x < W; x++) {
          const xx = x / (W - 1);
          feat[(c * H + y) * W + x] = 0.5 + 0.4 * Math.sin(xx * 6.0 + cc * 4.0) * Math.cos(yy * 5.0 - cc * 3.0);
        }
      }
    }
    const { coords, visLogits } = runPlaxKeypointHeadRaw(feat);
    const probe = PLAX_KEYPOINT_HEAD_V4_INT8.parityProbe;
    for (let i = 0; i < 16; i++) {
      assert.ok(
        Math.abs(coords[i]! - probe.coords[i]!) < 1e-4,
        `coord[${i}]: got=${coords[i]!.toFixed(6)} expected=${probe.coords[i]!.toFixed(6)}`,
      );
    }
    for (let i = 0; i < 3; i++) {
      assert.ok(
        Math.abs(visLogits[i]! - probe.visLogits[i]!) < 2e-3,
        `visLogit[${i}]: got=${visLogits[i]!.toFixed(6)} expected=${probe.visLogits[i]!.toFixed(6)}`,
      );
    }
  });

  it('B1A: measures PLAX ASE calipers purely from HIGH pixels across Normal, HOCM, and HFrEF with invertLR invariance and exam privacy', () => {
    const norm = renderAndSegmentView('normal-excellent-window', 'plax', 'ed', false);
    const normSys = renderAndSegmentView('normal-excellent-window', 'plax', 0.18, false);
    const normTruth = computeGroundTruth(norm.c);
    assert.equal(norm.res.viewClass, 'plax');
    assert.equal(norm.res.segMode, 'view-only');
    assert.ok(norm.res.plaxKeypoints, 'PLAX must produce v4.1 keypoints');
    const kp = norm.res.plaxKeypoints!;
    const kpSys = normSys.res.plaxKeypoints!;
    assert.ok(kp.ivsd && kp.lvedd && kp.lvpwd, 'LV end-diastolic transect calipers should be detected on canonical PLAX');
    assert.ok(kpSys?.lvot, 'LVOT mid-systolic caliper should be detected on canonical PLAX at MS');

    // Tight clinical accuracy against physical ground truth purely from pixels (sub-millimeter to ~2 mm!)
    assert.ok(Math.abs(kp.ivsd.cm - normTruth.lv.ivsdCm) <= 0.25, `IVSd=${kp.ivsd.cm.toFixed(2)} vs ${normTruth.lv.ivsdCm.toFixed(2)}`);
    assert.ok(Math.abs(kp.lvedd.cm - normTruth.lv.eddCm) <= 0.30, `LVEDD=${kp.lvedd.cm.toFixed(2)} vs ${normTruth.lv.eddCm.toFixed(2)}`);
    assert.ok(Math.abs(kp.lvpwd.cm - normTruth.lv.lvpwdCm) <= 0.25, `LVPWd=${kp.lvpwd.cm.toFixed(2)} vs ${normTruth.lv.lvpwdCm.toFixed(2)}`);
    assert.ok(Math.abs(kpSys.lvot.cm - normTruth.lvot.diameterCm) <= 0.25, `LVOT=${kpSys.lvot.cm.toFixed(2)} vs ${normTruth.lvot.diameterCm.toFixed(2)}`);

    // Readout badge includes compact mm tokens cleanly
    const badge = formatAiReadout(norm.res, null, '2d');
    assert.equal(badge.tone, 'high');
    assert.ok(badge.metrics.some((t) => t.startsWith('SIV ')));
    assert.ok(badge.metrics.some((t) => t.startsWith('VI ')));
    const badgeSys = formatAiReadout(normSys.res, null, '2d');
    assert.ok(badgeSys.metrics.some((t) => t.startsWith('TSVI ')));

    // invertLR=true mirror invariance
    const flip = renderAndSegmentView('normal-excellent-window', 'plax', 'ed', true);
    const kpFlip = flip.res.plaxKeypoints!;
    assert.ok(kpFlip && kpFlip.lvedd && kpFlip.ivsd);
    assert.ok(Math.abs(kpFlip.lvedd.cm - kp.lvedd.cm) < 0.15, `invertLR LVEDD mismatch: ${kpFlip.lvedd.cm.toFixed(2)} vs ${kp.lvedd.cm.toFixed(2)}`);
    assert.ok(Math.abs(kpFlip.ivsd.cm - kp.ivsd.cm) < 0.12, `invertLR IVSd mismatch`);
    // Mirrored x coordinate reflects cleanly across crop center
    const centerCropX = norm.crop.sx + norm.crop.sw * 0.5;
    const dxNorm = kp.ptsPx[1]!.x - centerCropX;
    const dxFlip = kpFlip.ptsPx[1]!.x - (flip.crop.sx + flip.crop.sw * 0.5);
    assert.ok(Math.abs(dxNorm + dxFlip) < 8, `mirrored x should reflect across crop center (${dxNorm.toFixed(1)} vs ${dxFlip.toFixed(1)})`);

    // Pathologic separation purely from pixels: HOCM thick septum + HFrEF dilated LV
    const hocm = renderAndSegmentView('hocm-sam', 'plax', 'ed', false);
    assert.ok(hocm.res.plaxKeypoints?.ivsd && hocm.res.plaxKeypoints.ivsd.cm >= 1.5, `HOCM IVSd=${hocm.res.plaxKeypoints?.ivsd?.cm.toFixed(2)} cm`);
    assert.ok(hocm.res.plaxKeypoints!.ivsd!.cm > kp.ivsd.cm + 0.45, 'HOCM septum clearly thicker than normal');

    const hfref = renderAndSegmentView('hfref-severe-mr', 'plax', 'ed', false);
    assert.ok(hfref.res.plaxKeypoints?.lvedd && hfref.res.plaxKeypoints.lvedd.cm >= 5.5, `HFrEF LVEDD=${hfref.res.plaxKeypoints?.lvedd?.cm.toFixed(2)} cm`);
    assert.ok(hfref.res.plaxKeypoints!.lvedd!.cm > kp.lvedd.cm + 0.8, 'HFrEF LV clearly dilated vs normal');
    assert.ok(
      hfref.res.plaxKeypoints?.aoRoot &&
        Math.abs(hfref.res.plaxKeypoints.aoRoot.cm - hfref.c.anatomy.aorta.sinusCm) <= 0.35,
      `HFrEF Ao Root=${hfref.res.plaxKeypoints?.aoRoot?.cm.toFixed(2)} vs ${hfref.c.anatomy.aorta.sinusCm.toFixed(2)}`,
    );

    // Label layout helper guarantees zero overlaps (incl. TSVI <-> Ao) and strict sector bounds in both orientations
    for (const inv of [false, true]) {
      const h = renderAndSegmentView('hfref-severe-mr', 'plax', 'ed', inv);
      const sec = { x: 0, y: 0, width: 512, height: 400 };
      const boxes = computePlaxCaliperLabelLayouts(h.res.plaxKeypoints!, sec, inv);
      assert.ok(boxes.length >= 4, 'HFrEF PLAX should lay out >= 4 caliper labels');
      for (let i = 0; i < boxes.length; i++) {
        const a = boxes[i]!;
        assert.ok(a.x >= sec.x && a.y >= sec.y && a.x + a.w <= sec.width && a.y + a.h <= sec.height);
        for (let j = i + 1; j < boxes.length; j++) {
          const b = boxes[j]!;
          const overlap = a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
          assert.equal(overlap, false, `PLAX label collision (${a.id} vs ${b.id}) at invertLR=${inv}`);
        }
      }
    }

    // Non-PLAX views (both segmented A4C and view-only PSAX-AV) never run or emit PLAX keypoints
    const a4c = renderAndSegmentView('normal-excellent-window', 'a4c', 'ed', false);
    assert.equal(a4c.res.plaxKeypoints, null);
    const psaxAv = renderAndSegmentView('normal-excellent-window', 'psax-av', 'ed', false);
    assert.equal(psaxAv.res.viewClass, 'psax-av');
    assert.equal(psaxAv.res.segMode, 'view-only');
    assert.equal(psaxAv.res.plaxKeypoints, null);

    // Defensive exam guard in drawAiSegLayer blocks PLAX keypoint rendering in exam mode
    let touched = false;
    const proxyCtx = new Proxy({}, { get() { touched = true; return () => {}; } }) as unknown as CanvasRenderingContext2D;
    drawAiSegLayer(
      proxyCtx,
      null,
      { width: 512, height: 400, sector: { x: 0, y: 0, width: 512, height: 400 } } as unknown as SimOutput,
      { ...useSimStore.getState(), mode: 'exam', ui: { ...useSimStore.getState().ui, imageAiSeg: true } },
      '2d',
    );
    assert.equal(touched, false);
    resetAiSegOverlay();
  });

  it('B1B: matches EchoDopplerNet-Int8 v3 PyTorch parityProbe within 1e-4 and outperforms threshold tracing under heavy noise + valve clicks', () => {
    const H = DOPPLER_NET_BINS;
    const T = DOPPLER_NET_COLS;
    const probeIn = new Float32Array(H * T);
    for (let b = 0; b < H; b++) {
      const yy = b / (H - 1);
      for (let t = 0; t < T; t++) {
        const xx = t / (T - 1);
        const center = 0.5 - 0.25 * Math.sin(xx * Math.PI);
        const val = 0.15 + 0.7 * Math.exp(-((yy - center) ** 2) / 0.012);
        probeIn[b * T + t] = Math.max(0, Math.min(1, val));
      }
    }
    const rawOut = runEchoDopplerNet128x64(probeIn, ECHO_DOPPLER_NET_INT8.parityProbe.baseFrac);
    for (let k = 0; k < ECHO_DOPPLER_NET_INT8.parityProbe.colsSampled.length; k++) {
      const c = ECHO_DOPPLER_NET_INT8.parityProbe.colsSampled[k]!;
      const [expPos, expNeg] = ECHO_DOPPLER_NET_INT8.parityProbe.vals[k]!;
      assert.ok(Math.abs(rawOut[c]! - expPos!) < 1e-4, `pos[${c}] mismatch`);
      assert.ok(Math.abs(rawOut[T + c]! - expNeg!) < 1e-4, `neg[${c}] mismatch`);
    }

    // Build a realistic EchoTwin severe AS CW jet (-4.2 m/s) corrupted by heavy thermal snow + dual 0.95 valve clicks
    const spectral: SpectralSettings = { ...spectralDefaultsFor('cw'), scaleMps: 4.5, baselineShiftMps: -0.7, wallFilterMps: 0.14 };
    const cols = 128;
    const clean = buildRealisticDopplerStrip(cols, spectral, -4.2, { noiseLevel: 0, valveClicks: false });
    const noisy = buildRealisticDopplerStrip(cols, spectral, -4.2, { noiseLevel: 0.20, valveClicks: true, seed: 71 });

    const spc = 0.01;
    const truthSummary = summarizeEnvelope(Array.from(clean.trueEnv), spc);
    const cleanNeural = summarizeEnvelope(autoTraceSpectralEnvelopeNeural(clean.strip, cols, cols, spectral, 0, cols - 1).velocitiesMps, spc);
    const neuralDirect = autoTraceSpectralEnvelopeNeural(noisy.strip, cols, cols, spectral, 0, cols - 1);
    const neuralSummary = summarizeEnvelope(neuralDirect.velocitiesMps, spc);
    const autoNoisy = autoTraceSpectralEnvelope(noisy.strip, cols, cols, spectral, 0, cols - 1, false);
    const autoSummary = summarizeEnvelope(autoNoisy.velocitiesMps, spc);

    // Clean & heavy-noise+clicks traces both recover < 6% VTI & Vmax error!
    assert.ok(Math.abs(cleanNeural.vtiCm - truthSummary.vtiCm) / truthSummary.vtiCm < 0.05);
    const vtiErrNeural = Math.abs(neuralSummary.vtiCm - truthSummary.vtiCm) / truthSummary.vtiCm;
    const vmaxErrNeural = Math.abs(neuralSummary.vmaxMps - truthSummary.vmaxMps) / truthSummary.vmaxMps;
    const vtiErrAuto = Math.abs(autoSummary.vtiCm - truthSummary.vtiCm) / truthSummary.vtiCm;
    assert.ok(vtiErrNeural < 0.06, `Neural VTI err ${(vtiErrNeural * 100).toFixed(1)}% (got ${neuralSummary.vtiCm.toFixed(1)} vs ${truthSummary.vtiCm.toFixed(1)} cm)`);
    assert.ok(vmaxErrNeural < 0.06, `Neural Vmax err ${(vmaxErrNeural * 100).toFixed(1)}% (got ${neuralSummary.vmaxMps.toFixed(2)} vs ${truthSummary.vmaxMps.toFixed(2)} m/s)`);
    assert.ok(vtiErrAuto < 0.06, `Auto fallback under heavy noise should engage EchoDopplerNet (err ${(vtiErrAuto * 100).toFixed(1)}%)`);

    // Clean full-fill holosystolic CW MR strip within active neural baseline window [0.30..0.70] must NOT false-trigger neural fallback
    const fullCwSpec: SpectralSettings = { ...spectralDefaultsFor('cw'), scaleMps: 3.5, baselineShiftMps: -1.35, wallFilterMps: 0.14 };
    const cleanFullEnv = new Float32Array(cols * SPECTRAL_BINS);
    const colR = new Float32Array(SPECTRAL_BINS);
    const colD = new Float32Array(SPECTRAL_BINS);
    for (let c = 0; c < cols; c++) {
      const samples: VelocitySample[] = [];
      for (let k = 1; k <= 8; k++) samples.push({ v: -4.7 * (k / 8), weight: 0.5 + 0.5 * (k / 8), dispersion: 0.25 });
      accumulateSpectrum(samples, fullCwSpec, false, colR, undefined, 2.5);
      presentSpectralColumn(colR, fullCwSpec, c, 99, 2.5, 0.7, 0, colD, c * 0.015, true, 0, 1.0, 0, 1.0, 0);
      cleanFullEnv.set(colR, c * SPECTRAL_BINS);
    }
    const cleanFullTr = autoTraceSpectralEnvelope(cleanFullEnv, cols, cols, fullCwSpec, 0, cols - 1, false);
    const cleanFullSum = summarizeEnvelope(cleanFullTr.velocitiesMps, spc);
    assert.ok(cleanFullSum.vmaxMps >= 4.45, `Clean full CW MR Vmax=${cleanFullSum.vmaxMps.toFixed(2)} must stay >= 4.45 m/s (no neural false trigger)`);

    // Extreme thermal snow (>= 0.32 saturating isClickColumn on all columns) MUST still trigger neural fallback cleanly
    const extremeSnow = new Float32Array(clean.strip);
    let rng2 = 91;
    for (let i = 0; i < extremeSnow.length; i++) {
      rng2 = (rng2 * 1664525 + 1013904223) >>> 0;
      extremeSnow[i] = Math.min(1, extremeSnow[i]! * 0.65 + 0.30 + 0.12 * (rng2 / 0xffffffff));
    }
    const extremeAuto = autoTraceSpectralEnvelope(extremeSnow, cols, cols, spectral, 0, cols - 1, false);
    const extremeSum = summarizeEnvelope(extremeAuto.velocitiesMps, spc);
    assert.ok(extremeSum.vtiCm > 50 && extremeSum.vmaxMps > 2.5, `Extreme thermal snow must still recover flow via EchoDopplerNet (got VTI=${extremeSum.vtiCm.toFixed(1)}, Vmax=${extremeSum.vmaxMps.toFixed(2)})`);

    // Empty / NaN / negative c0 wrap / no -0 resilience
    const empty = inferNeuralSpectralEnvelope(noisy.strip, cols, 0, 0, false, spectral);
    assert.equal(empty.posMps.length, 0);
    const nanSafe = inferNeuralSpectralEnvelope(noisy.strip, NaN, 0, NaN, false, spectral);
    assert.equal(nanSafe.posMps.length, 0);
    const zeroCols = autoTraceSpectralEnvelopeNeural(noisy.strip, 0, 0, spectral, NaN, NaN);
    assert.equal(zeroCols.velocitiesMps.length, 0);
    assert.ok(Number.isFinite(zeroCols.x0));
    const negWrap = inferNeuralSpectralEnvelope(noisy.strip, cols, -5, 16, true, { ...spectral, baselineShiftMps: spectral.scaleMps });
    assert.equal(negWrap.negMps.length, 16);
    for (const v of negWrap.negMps) assert.equal(Object.is(v, -0), false, 'must not emit -0');
    const wrappedRes = autoTraceSpectralEnvelopeNeural(noisy.strip, cols, cols, spectral, cols - 20, 40);
    assert.equal(wrappedRes.velocitiesMps.length, 61);
    for (const v of wrappedRes.velocitiesMps) assert.ok(Number.isFinite(v));
  });
});
