import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { caseWithWindowDifficulty, type WindowDifficulty } from '@/simulator/anatomy/windowDifficulty';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  accumulateSpectrum,
  presentSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  type SpectralSettings,
  type VelocitySample,
} from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  DEFAULT_ACQUISITION,
  polarSpecFor,
  type AcquisitionSettings,
  type NeuralScannerStyle,
} from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { inferNeuralSpectralEnvelope } from './echoDopplerNet';
import { predictProbeNavigation, type EchoNavViewId } from './echoNavNet';
import { computeBeatStrainFromPixels, runEchoFlowNet96 } from './echoStrainFlow';
import { downsample128To96 } from './echoStrainMath';
import {
  AI_CLASS_BG,
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  sectorCropBox,
  segmentGrayscale128,
} from './mobileEchoUnet';

const renderer = new ProceduralSliceRenderer();
const W = 512;
const H = 400;
const rgba = new Uint8ClampedArray(W * H * 4);

function renderExactSample(opts: {
  caseId: string;
  viewId: EchoNavViewId;
  at?: number | 'ed' | 'es';
  depthCm?: number;
  gainDb?: number;
  dynamicRangeDb?: number;
  style?: NeuralScannerStyle | 'raw';
  windowDifficulty?: WindowDifficulty;
}) {
  const c = caseWithWindowDifficulty(loadCaseById(opts.caseId), opts.windowDifficulty ?? 'case');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const phase =
    opts.at === 'ed' || opts.at === undefined
      ? tables.timings.mvcS / tables.rrS
      : opts.at === 'es'
        ? tables.endSystoleS / tables.rrS
        : opts.at;
  const ctrl = canonicalControl(getViewTarget(opts.viewId)!, heart, thorax);
  const isApical = ['a4c', 'a5c', 'a2c', 'a3c', 'rv-focused'].includes(opts.viewId);
  const acq: AcquisitionSettings = {
    ...DEFAULT_ACQUISITION,
    depthCm: opts.depthCm ?? (isApical ? 18 : 16),
    sectorDeg: 80,
    gainDb: opts.gainDb ?? DEFAULT_ACQUISITION.gainDb,
    dynamicRangeDb: opts.dynamicRangeDb ?? DEFAULT_ACQUISITION.dynamicRangeDb,
    persistence: 0,
    neuralRefiner: opts.style === 'raw' ? 0 : 1,
    neuralStyle: opts.style && opts.style !== 'raw' ? opts.style : 'vivid',
  };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  renderer.render(
    { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, phase)), physics: scenePhysicsFor(c, acq) },
    beamFrameFromPose(poseFromControl(thorax, ctrl), 1),
    spec,
    phase,
    frame,
  );
  const disp = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, acq, createConsoleState(c.seed), disp);
  const layout = computeSectorMapping(spec, W, H, false, 1);
  scanConvert(disp, spec, layout, rgba);
  const crop = sectorCropBox(layout);
  const S = AI_INPUT_SIZE;
  const gray128 = new Float32Array(S * S);
  const gtMask = new Uint8Array(S * S);
  const half = spec.sectorRad * 0.5;
  for (let iy = 0; iy < S; iy++) {
    const fy = crop.sy + ((iy + 0.5) / S) * crop.sh;
    const y0 = Math.max(0, Math.min(H - 1, Math.floor(fy)));
    const y1 = Math.min(H - 1, y0 + 1);
    const wy = fy - y0;
    for (let ix = 0; ix < S; ix++) {
      const fx = crop.sx + ((ix + 0.5) / S) * crop.sw;
      const x0 = Math.max(0, Math.min(W - 1, Math.floor(fx)));
      const x1 = Math.min(W - 1, x0 + 1);
      const wx = fx - x0;
      const val =
        (rgba[(y0 * W + x0) * 4]! * (1 - wx) + rgba[(y0 * W + x1) * 4]! * wx) * (1 - wy) +
        (rgba[(y1 * W + x0) * 4]! * (1 - wx) + rgba[(y1 * W + x1) * 4]! * wx) * wy;
      gray128[iy * S + ix] = val / 255;

      const dx = fx - layout.apexX;
      const dy = fy - layout.apexY;
      const rCm = Math.hypot(dx, dy) / layout.pxPerCm;
      const th = Math.atan2(dx, dy);
      if (rCm >= 0 && rCm < spec.depthCm && Math.abs(th) <= half) {
        const li = Math.max(0, Math.min(spec.lines - 1, Math.floor(((th + half) / spec.sectorRad) * spec.lines)));
        const si = Math.max(0, Math.min(spec.samples - 1, Math.floor((rCm / spec.depthCm) * spec.samples)));
        const st = frame.structure[li * spec.samples + si]!;
        let cls = AI_CLASS_BG;
        if (st === Structure.LvCavity || st === Structure.PapillaryMuscle || (st === Structure.Lvot && opts.viewId !== 'a5c' && opts.viewId !== 'a3c')) {
          cls = AI_CLASS_LV;
        } else if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
          cls = AI_CLASS_MYO;
        } else if (st === Structure.LaCavity) {
          cls = AI_CLASS_LA;
        } else if (st === Structure.RvCavity || st === Structure.Rvot || st === Structure.ModeratorBand) {
          cls = AI_CLASS_RV;
        } else if (st === Structure.RaCavity) {
          cls = AI_CLASS_RA;
        }
        gtMask[iy * S + ix] = cls;
      }
    }
  }
  return { gray128, gray96: downsample128To96(gray128), gtMask, crop, layout, c };
}

function diceOf(pred: Uint8Array, gt: Uint8Array, cls: number): number {
  let inter = 0;
  let denom = 0;
  for (let i = 0; i < pred.length; i++) {
    const p = pred[i] === cls;
    const g = gt[i] === cls;
    if (p) denom++;
    if (g) denom++;
    if (p && g) inter++;
  }
  return denom > 0 ? (2 * inter) / denom : 0;
}

describe('PR #170 · Domain-Randomized Hardened Clinical AI (5/5 A100 models, zero legacy crutches)', () => {
  it('MobileEchoUNet v5.4 sustains high 5-chamber Dice across EPIQ, POCUS, gain -12 dB, DR 40 dB, and HOCM ES purely from raw THI pixels', () => {
    for (const tc of [
      { label: 'epiq', opts: { caseId: 'normal-excellent-window', viewId: 'a4c' as const, at: 'ed' as const, style: 'epiq' as const }, minRa: 0.92, minLa: 0.92, minMyo: 0.92 },
      { label: 'pocus', opts: { caseId: 'normal-excellent-window', viewId: 'a4c' as const, at: 'ed' as const, style: 'pocus' as const }, minRa: 0.92, minLa: 0.92, minMyo: 0.92 },
      { label: 'gain-12', opts: { caseId: 'normal-excellent-window', viewId: 'a4c' as const, at: 'ed' as const, gainDb: -12 }, minRa: 0.90, minLa: 0.90, minMyo: 0.90 },
      { label: 'dr40', opts: { caseId: 'normal-excellent-window', viewId: 'a4c' as const, at: 'ed' as const, dynamicRangeDb: 40 }, minRa: 0.90, minLa: 0.90, minMyo: 0.90 },
    ]) {
      const s = renderExactSample(tc.opts);
      const res = segmentGrayscale128(s.gray128, s.crop, s.layout.pxPerCm, false, 1, {
        apexX: s.layout.apexX, apexY: s.layout.apexY, depthCm: s.layout.depthCm, pxPerCm: s.layout.pxPerCm,
      });
      assert.equal(res.viewClass, 'a4c', `${tc.label}: expected a4c, got ${res.viewClass}`);
      const myo = diceOf(res.mask, s.gtMask, AI_CLASS_MYO);
      const la = diceOf(res.mask, s.gtMask, AI_CLASS_LA);
      const ra = diceOf(res.mask, s.gtMask, AI_CLASS_RA);
      assert.ok(myo >= tc.minMyo, `${tc.label} Myo Dice=${myo.toFixed(3)} < ${tc.minMyo}`);
      assert.ok(la >= tc.minLa, `${tc.label} LA Dice=${la.toFixed(3)} < ${tc.minLa}`);
      assert.ok(ra >= tc.minRa, `${tc.label} RA Dice=${ra.toFixed(3)} < ${tc.minRa}`);
    }

    const hocm = renderExactSample({ caseId: 'hocm-sam', viewId: 'a2c', at: 'es' });
    const hocmRes = segmentGrayscale128(hocm.gray128, hocm.crop, hocm.layout.pxPerCm, false, 1);
    assert.equal(hocmRes.viewClass, 'a2c');
    assert.ok(diceOf(hocmRes.mask, hocm.gtMask, AI_CLASS_MYO) >= 0.90, 'HOCM A2C ES Myo Dice must stay >= 0.90');

    const diffA4c = renderExactSample({ caseId: 'normal-excellent-window', viewId: 'a4c', at: 'ed', windowDifficulty: 'difficult' });
    const diffRes = segmentGrayscale128(diffA4c.gray128, diffA4c.crop, diffA4c.layout.pxPerCm, false, 1);
    assert.equal(diffRes.viewClass, 'a4c', 'difficult window A4C should still identify view honestly');
    assert.ok(diffRes.confidence < 0.35, `difficult window must keep low honest confidence, got ${diffRes.confidence.toFixed(3)}`);
  });

  it('PlaxKeypointHead v5.4 recovers sub-2 mm calipers under severe calcific AS shadow, dark gain -10 dB, and EPIQ', () => {
    const asEd = renderExactSample({ caseId: 'aortic-stenosis-severe', viewId: 'plax', at: 'ed' });
    const asEdRes = segmentGrayscale128(asEd.gray128, asEd.crop, asEd.layout.pxPerCm, false, 1);
    const asTruth = computeGroundTruth(asEd.c);
    assert.ok(asEdRes.plaxKeypoints?.ivsd && asEdRes.plaxKeypoints?.lvedd && asEdRes.plaxKeypoints?.lvpwd && asEdRes.plaxKeypoints?.aoRoot, 'severe AS PLAX ED must recover all 4 calipers');
    assert.ok(Math.abs(asEdRes.plaxKeypoints.ivsd.cm - asTruth.lv.ivsdCm) <= 0.15);
    assert.ok(Math.abs(asEdRes.plaxKeypoints.lvedd.cm - asTruth.lv.eddCm) <= 0.15);
    assert.ok(Math.abs(asEdRes.plaxKeypoints.lvpwd.cm - asTruth.lv.lvpwdCm) <= 0.15);
    assert.ok(Math.abs(asEdRes.plaxKeypoints.aoRoot.cm - asEd.c.anatomy.aorta.sinusCm) <= 0.20);

    const asMs = renderExactSample({ caseId: 'aortic-stenosis-severe', viewId: 'plax', at: 0.18 });
    const asMsRes = segmentGrayscale128(asMs.gray128, asMs.crop, asMs.layout.pxPerCm, false, 1);
    assert.ok(asMsRes.plaxKeypoints?.lvot, 'severe AS PLAX mid-systole must recover LVOT diameter');
    assert.ok(Math.abs(asMsRes.plaxKeypoints.lvot.cm - asTruth.lvot.diameterCm) <= 0.15);

    for (const stress of [
      { label: 'gain-10', opts: { caseId: 'normal-excellent-window', viewId: 'plax' as const, at: 'ed' as const, gainDb: -10 } },
      { label: 'epiq', opts: { caseId: 'normal-excellent-window', viewId: 'plax' as const, at: 'ed' as const, style: 'epiq' as const } },
    ]) {
      const s = renderExactSample(stress.opts);
      const r = segmentGrayscale128(s.gray128, s.crop, s.layout.pxPerCm, false, 1);
      const tr = computeGroundTruth(s.c);
      assert.ok(r.plaxKeypoints?.ivsd && r.plaxKeypoints?.lvedd && r.plaxKeypoints?.lvpwd, `${stress.label}: LV calipers must be non-null`);
      assert.ok(Math.abs(r.plaxKeypoints.ivsd.cm - tr.lv.ivsdCm) <= 0.18);
      assert.ok(Math.abs(r.plaxKeypoints.lvedd.cm - tr.lv.eddCm) <= 0.18);
      assert.ok(Math.abs(r.plaxKeypoints.lvpwd.cm - tr.lv.lvpwdCm) <= 0.18);
    }
  });

  it('EchoNavNet v8.1 locks on-plane purely from raw pixels (zero echoNavSweep crutch) across HFrEF, severe AS, deep 22 cm, and difficult windows', () => {
    for (const tc of [
      { label: 'hfref-a4c', opts: { caseId: 'hfref-severe-mr', viewId: 'a4c' as const, at: 0.04 } },
      { label: 'hfref-rv-focused', opts: { caseId: 'hfref-severe-mr', viewId: 'rv-focused' as const, at: 0.04 } },
      { label: 'as-a5c', opts: { caseId: 'aortic-stenosis-severe', viewId: 'a5c' as const, at: 0.04 } },
      { label: 'as-suprasternal', opts: { caseId: 'aortic-stenosis-severe', viewId: 'suprasternal-arch' as const, at: 0.04 } },
      { label: 'norm-plax-22cm', opts: { caseId: 'normal-excellent-window', viewId: 'plax' as const, at: 0.04, depthCm: 22 } },
      { label: 'norm-a4c-difficult', opts: { caseId: 'normal-excellent-window', viewId: 'a4c' as const, at: 0.04, windowDifficulty: 'difficult' as const } },
    ]) {
      const s = renderExactSample(tc.opts);
      const nav = predictProbeNavigation(s.gray96, tc.opts.viewId);
      assert.equal(nav.predictedView, tc.opts.viewId, `${tc.label}: expected ${tc.opts.viewId}, got ${nav.predictedView}`);
      assert.equal(nav.cue.axis, 'ok', `${tc.label}: expected ok, got ${nav.cue.axis} (op=${nav.onPlaneProb.toFixed(3)})`);
      assert.ok(nav.onPlaneProb >= 0.80, `${tc.label}: op=${nav.onPlaneProb.toFixed(3)} < 0.80`);
    }
  });

  it('EchoDopplerNet v4 tracks severe AS CW Vmax and VTI with <= 2.5% Vmax bias across clean, heavy noise + valve clicks, and extreme baseFrac=0.09', () => {
    for (const tc of [
      { label: 'clean', scale: 4.5, shift: -0.7, noise: 0, clicks: false },
      { label: 'heavy-noise-clicks', scale: 4.5, shift: -0.7, noise: 0.22, clicks: true },
      { label: 'extreme-base-0.09', scale: 3.0, shift: -2.46, noise: 0.18, clicks: true },
    ]) {
      const spectral: SpectralSettings = { ...spectralDefaultsFor('cw'), scaleMps: tc.scale, baselineShiftMps: tc.shift };
      const cols = 128;
      const strip = new Float32Array(cols * SPECTRAL_BINS);
      const truth = new Float32Array(cols);
      const colRaw = new Float32Array(SPECTRAL_BINS);
      const colDisp = new Float32Array(SPECTRAL_BINS);
      let rng = 170;
      const rand = () => ((rng = (rng * 1664525 + 1013904223) >>> 0) / 0xffffffff);
      for (let c = 0; c < cols; c++) {
        const ph = c / cols;
        const v = ph >= 0.08 && ph <= 0.44 ? -4.2 * Math.pow(Math.sin(Math.PI * ((ph - 0.08) / 0.36)), 0.85) : 0;
        truth[c] = v;
        const samples: VelocitySample[] = [];
        if (Math.abs(v) > 0.02) {
          for (let k = 1; k <= 8; k++) samples.push({ v: v * (k / 8), weight: 0.4 + 0.6 * (k / 8), dispersion: 0.24 });
        }
        accumulateSpectrum(samples, spectral, false, colRaw, undefined, 2.5);
        presentSpectralColumn(colRaw, spectral, c, 77, 2.5, 0.7, 0, colDisp, c * 0.015, true, 0, 1.0, 0, 1.0, 0);
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          let a = colRaw[b]!;
          if (tc.noise > 0) a = Math.min(1, a * 0.74 + tc.noise * (0.55 + 0.9 * rand()));
          strip[c * SPECTRAL_BINS + b] = a;
        }
        if (tc.clicks && (c === 10 || c === 56)) {
          for (let b = 0; b < SPECTRAL_BINS; b++) strip[c * SPECTRAL_BINS + b] = 0.95;
        }
      }
      const pred = inferNeuralSpectralEnvelope(strip, cols, 0, cols, false, spectral);
      const trSum = summarizeEnvelope(Array.from(truth), 0.01);
      const prSum = summarizeEnvelope(Array.from(pred.negMps), 0.01);
      const vmaxBiasPct = Math.abs(((prSum.vmaxMps - trSum.vmaxMps) / trSum.vmaxMps) * 100);
      const vtiBiasPct = Math.abs(((prSum.vtiCm - trSum.vtiCm) / trSum.vtiCm) * 100);
      assert.ok(vmaxBiasPct <= 2.5, `${tc.label}: Vmax bias=${vmaxBiasPct.toFixed(2)}% > 2.5%`);
      assert.ok(vtiBiasPct <= 3.5, `${tc.label}: VTI bias=${vtiBiasPct.toFixed(2)}% > 3.5%`);
    }
  });

  it('EchoFlowNet v3 tracks chronic inferior scar RWMA (>= 5% inf-ant separation) & dark-gain normal A4C purely from raw THI pixels with zero velocity crutches', () => {
    const runBeat = (caseId: string, viewId: 'a4c' | 'a2c', gainDb = -3) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const acq: AcquisitionSettings = { ...DEFAULT_ACQUISITION, depthCm: 16, sectorDeg: 80, gainDb, persistence: 0, neuralRefiner: 1, neuralStyle: 'vivid' };
      const spec = polarSpecFor(acq, 'high');
      const frame = allocPolarFrame(spec);
      const layout = computeSectorMapping(spec, W, H, false, 1);
      const crop = sectorCropBox(layout);
      const bm = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)), 1);
      const ejectionEnd = tables.timings.ejectionEndS / tables.rrS;
      const phases = Array.from({ length: 13 }, (_, i) => i / 12);
      phases[0] = tables.timings.mvcS / tables.rrS;
      phases[12] = 1 + phases[0]!;
      phases[Math.round(12 * ejectionEnd)] = ejectionEnd;
      const cs = createConsoleState(c.seed);
      const frames96: Float32Array[] = [];
      let edGray128!: Float32Array;
      for (let i = 0; i < phases.length; i++) {
        const ph = phases[i]! % 1;
        renderer.render({ heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, ph)), physics: scenePhysicsFor(c, acq) }, bm, spec, ph, frame);
        const disp = new Uint8ClampedArray(spec.lines * spec.samples);
        applyConsole(frame, acq, cs, disp);
        scanConvert(disp, spec, layout, rgba);
        const g128 = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
        for (let iy = 0; iy < AI_INPUT_SIZE; iy++) {
          const y0 = Math.max(0, Math.min(H - 1, Math.floor(crop.sy + ((iy + 0.5) / AI_INPUT_SIZE) * crop.sh)));
          for (let ix = 0; ix < AI_INPUT_SIZE; ix++) {
            const x0 = Math.max(0, Math.min(W - 1, Math.floor(crop.sx + ((ix + 0.5) / AI_INPUT_SIZE) * crop.sw)));
            g128[iy * AI_INPUT_SIZE + ix] = rgba[(y0 * W + x0) * 4]! / 255;
          }
        }
        if (i === 0) edGray128 = g128;
        frames96.push(downsample128To96(g128));
      }
      const { mask } = segmentGrayscale128(edGray128, crop, layout.pxPerCm, false, 1, layout);
      const beat = computeBeatStrainFromPixels(frames96, phases, mask, viewId, true, crop.sw / crop.sh, ejectionEnd);
      assert.ok(beat, `${caseId} ${viewId} strain must succeed`);
      return { beat, ed96: frames96[0]! };
    };

    const rwma = runBeat('inferior-rwma', 'a2c', -3);
    const [bi, mi, ai, aa, ma, ba] = rwma.beat.segmentPeakPct;
    const infAvg = (bi + mi + ai) / 3;
    const antAvg = (aa + ma + ba) / 3;
    assert.ok(infAvg - antAvg >= 5.0, `inferior-rwma inf-ant=${(infAvg - antAvg).toFixed(2)}% < 5.0%`);
    assert.ok(mi > -6.0, `mid-inferior akinetic scar should be > -6.0%, got ${mi.toFixed(2)}%`);

    const darkNorm = runBeat('normal-excellent-window', 'a4c', -10);
    assert.ok(darkNorm.beat.glsPct >= -23.0 && darkNorm.beat.glsPct <= -17.0, `dark-gain -10 dB normal A4C GLS=${darkNorm.beat.glsPct.toFixed(2)}%`);

    // Zero-flow physical identity on identical echo freeze-frame
    const st = runEchoFlowNet96(darkNorm.ed96, darkNorm.ed96);
    let meanMag = 0;
    const A = 96 * 96;
    for (let i = 0; i < A; i++) meanMag += Math.hypot(st[i]!, st[A + i]!);
    meanMag /= A;
    assert.ok(meanMag < 0.15, `freeze-frame static flow too high: ${meanMag.toFixed(4)} px`);
  });
});
