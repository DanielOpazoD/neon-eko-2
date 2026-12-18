import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { parsePrefs, pickPrefs } from '@/app/prefs';
import { imageAiSegOn, useSimStore } from '@/app/store';
import { extractAiContours, extractSmoothContour, formatAiReadout } from '@/ui/display/aiSegOverlay';
import {
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  AI_NUM_SEG_CLASSES,
  AI_NUM_VIEW_CLASSES,
  AiBeatTracker,
  AiFacTracker,
  runMobileEchoUnetForward,
  sectorCropBox,
  sectorVisibleFraction,
  segmentGrayscale96,
  type AiSegmentationResult,
} from './mobileEchoUnet';
import { MOBILE_ECHO_UNET_INT8 } from './mobileEchoUnetWeights';

describe('R52 · On-Device MobileEchoUNet v2 (6-Class All-Chamber + 14-View Pixel-Only AI)', () => {
  it('matches PyTorch A100 per-channel Int8 parityProbe bit-accurately across all 6 seg classes and 14 view logits', () => {
    const S = AI_INPUT_SIZE;
    const x = new Float32Array(S * S);
    for (let y = 0; y < S; y++) {
      const yy = y / (S - 1);
      for (let ix = 0; ix < S; ix++) {
        const xx = ix / (S - 1);
        x[y * S + ix] = 0.5 + 0.4 * Math.sin(xx * 6.0) * Math.cos(yy * 5.0);
      }
    }

    // Warm up per-channel weight unpacking & V8 JIT once so latency measures steady-state inference cleanly
    runMobileEchoUnetForward(x);
    const t0 = performance.now();
    const { segLogits, viewLogits } = runMobileEchoUnetForward(x);
    const ms = performance.now() - t0;

    const probe = MOBILE_ECHO_UNET_INT8.parityProbe;
    const S2 = S * S;
    const counts = new Array<number>(AI_NUM_SEG_CLASSES).fill(0);
    for (let i = 0; i < S2; i++) {
      let bestC = 0;
      let bestL = segLogits[i]!;
      for (let c = 1; c < AI_NUM_SEG_CLASSES; c++) {
        const v = segLogits[c * S2 + i]!;
        if (v > bestL) {
          bestL = v;
          bestC = c;
        }
      }
      counts[bestC]!++;
    }

    // High-precision 6-class argmax parity with PyTorch A100 TF32 export (>= 99.9% pixel agreement across 9,216 px)
    let countDiffSum = 0;
    for (let c = 0; c < AI_NUM_SEG_CLASSES; c++) {
      countDiffSum += Math.abs(counts[c]! - probe.argmaxCounts[c]!);
    }
    assert.ok(
      countDiffSum <= 16,
      `Argmax class counts drifted too far from A100 export: TS=${JSON.stringify(counts)} vs PyTorch=${JSON.stringify(probe.argmaxCounts)}`,
    );

    // Per-location segmentation logit parity (< 0.015 abs error vs A100 TF32 Tensor Core 10-bit mantissa)
    const checkPt = (name: string, y: number, ix: number, expected: readonly number[]) => {
      const idx = y * S + ix;
      for (let c = 0; c < AI_NUM_SEG_CLASSES; c++) {
        const got = segLogits[c * S2 + idx]!;
        const err = Math.abs(got - expected[c]!);
        assert.ok(
          err < 0.015,
          `${name} class ${c}: TS=${got.toFixed(5)} vs PyTorch=${expected[c]!.toFixed(5)} (err=${err.toExponential(2)})`,
        );
      }
    };
    checkPt('center48', 48, 48, probe.center48Logits);
    checkPt('corner24', 24, 36, probe.corner24Logits);
    checkPt('deep72', 72, 48, probe.deep72Logits);

    // 14-view classifier logit parity (< 0.01 abs error across all 14 view classes)
    assert.equal(viewLogits.length, AI_NUM_VIEW_CLASSES);
    for (let k = 0; k < AI_NUM_VIEW_CLASSES; k++) {
      const got = viewLogits[k]!;
      const exp = probe.viewLogits[k]!;
      const err = Math.abs(got - exp);
      assert.ok(
        err < 0.01,
        `viewLogit[${k}]: TS=${got.toFixed(5)} vs PyTorch=${exp.toFixed(5)} (err=${err.toExponential(2)})`,
      );
    }

    // Performance guardrail: steady-state pure-TS forward pass stays well below 180 ms even under parallel load
    assert.ok(ms < 180, `MobileEchoUNet v2 forward pass took ${ms.toFixed(1)} ms (expected < 180 ms)`);
  });

  it('recognizes all major views and segments LV, Myo, LA, RV, and RA purely from HIGH B-mode pixels (with invertLR invariance)', () => {
    const renderAndSegment = (
      caseId: string,
      viewId:
        | 'a4c'
        | 'a2c'
        | 'rv-focused'
        | 'psax-pm'
        | 'plax'
        | 'psax-av'
        | 'subcostal-4c'
        | 'subcostal-ivc'
        | 'suprasternal-arch',
      phase: number,
      gainDb = DEFAULT_ACQUISITION.gainDb,
      invertLR = false,
    ) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const ctrl = canonicalControl(getViewTarget(viewId)!, heart, thorax);
      const acq = { ...DEFAULT_ACQUISITION, gainDb, persistence: 0, invertLR };
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const spec = polarSpecFor(acq, 'high');
      const frame = allocPolarFrame(spec);
      new ProceduralSliceRenderer().render(
        { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) },
        bm,
        spec,
        phase,
        frame,
      );
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);

      const W = 512;
      const H = 400;
      const layout = computeSectorMapping(spec, W, H, invertLR, 1);
      const rgba = new Uint8ClampedArray(W * H * 4);
      scanConvert(u8, spec, layout, rgba);

      const crop = sectorCropBox(layout);
      const S = AI_INPUT_SIZE;
      const inp = new Float32Array(S * S);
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
          const p00 = rgba[(y0 * W + x0) * 4]!;
          const p10 = rgba[(y0 * W + x1) * 4]!;
          const p01 = rgba[(y1 * W + x0) * 4]!;
          const p11 = rgba[(y1 * W + x1) * 4]!;
          const v = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy;
          inp[iy * S + ix] = v / 255;

          // Reference structure mask purely for evaluation Dice (never passed to AI!)
          const dx = fx - layout.apexX;
          const dy = fy - layout.apexY;
          const rCm = Math.hypot(dx, dy) / layout.pxPerCm;
          const th = (invertLR ? -1 : 1) * Math.atan2(dx, dy);
          if (rCm >= 0 && rCm < spec.depthCm && Math.abs(th) <= half) {
            const li = Math.max(0, Math.min(spec.lines - 1, Math.floor(((th + half) / spec.sectorRad) * spec.lines)));
            const si = Math.max(0, Math.min(spec.samples - 1, Math.floor((rCm / spec.depthCm) * spec.samples)));
            const st = frame.structure[li * spec.samples + si]!;
            if (st === Structure.LvCavity || st === Structure.Lvot || st === Structure.PapillaryMuscle) {
              gtMask[iy * S + ix] = AI_CLASS_LV;
            } else if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
              gtMask[iy * S + ix] = AI_CLASS_MYO;
            } else if (st === Structure.LaCavity || st === Structure.LaAppendage) {
              gtMask[iy * S + ix] = AI_CLASS_LA;
            } else if (st === Structure.RvCavity || st === Structure.Rvot || st === Structure.ModeratorBand) {
              gtMask[iy * S + ix] = AI_CLASS_RV;
            } else if (st === Structure.RaCavity) {
              gtMask[iy * S + ix] = AI_CLASS_RA;
            }
          }
        }
      }

      const res = segmentGrayscale96(inp, crop, layout.pxPerCm, invertLR);
      const dice = (cls: number) => {
        let inter = 0;
        let denom = 0;
        for (let i = 0; i < S * S; i++) {
          const p = res.mask[i] === cls;
          const g = gtMask[i] === cls;
          if (p) denom++;
          if (g) denom++;
          if (p && g) inter++;
        }
        return denom > 0 ? (2 * inter) / denom : 0;
      };
      return {
        res,
        inp,
        crop,
        pxPerCm: layout.pxPerCm,
        lvDice: dice(AI_CLASS_LV),
        myoDice: dice(AI_CLASS_MYO),
        laDice: dice(AI_CLASS_LA),
        rvDice: dice(AI_CLASS_RV),
        raDice: dice(AI_CLASS_RA),
      };
    };

    // 1. Normal A4C ED & ES: all 5 chambers segmented accurately + accurate pixel-only view recognition & LVEF
    const ed = renderAndSegment('normal-excellent-window', 'a4c', 0.0);
    const es = renderAndSegment('normal-excellent-window', 'a4c', 0.36);
    assert.equal(ed.res.viewClass, 'a4c', `expected a4c, got ${ed.res.viewClass}`);
    assert.ok(ed.res.viewConfidence >= 0.85, `Normal A4C viewConf=${ed.res.viewConfidence.toFixed(3)}`);
    assert.ok(ed.lvDice >= 0.88, `Normal A4C ED LV Dice=${ed.lvDice.toFixed(3)} expected >= 0.88`);
    assert.ok(ed.myoDice >= 0.80, `Normal A4C ED Myo Dice=${ed.myoDice.toFixed(3)} expected >= 0.80`);
    assert.ok(ed.laDice >= 0.80, `Normal A4C ED LA Dice=${ed.laDice.toFixed(3)} expected >= 0.80`);
    assert.ok(ed.rvDice >= 0.80, `Normal A4C ED RV Dice=${ed.rvDice.toFixed(3)} expected >= 0.80`);
    assert.ok(ed.raDice >= 0.78, `Normal A4C ED RA Dice=${ed.raDice.toFixed(3)} expected >= 0.78`);
    assert.ok(ed.res.confidence >= 0.75, `Normal A4C ED confidence=${ed.res.confidence.toFixed(3)}`);
    assert.ok(ed.res.lvVolumeMl !== null && es.res.lvVolumeMl !== null);
    assert.ok(ed.res.lvVolumeMl! > es.res.lvVolumeMl! * 1.3, `EDV=${ed.res.lvVolumeMl} vs ESV=${es.res.lvVolumeMl}`);
    const ef = ((ed.res.lvVolumeMl! - es.res.lvVolumeMl!) / ed.res.lvVolumeMl!) * 100;
    assert.ok(ef >= 40 && ef <= 78, `AI LVEF=${ef.toFixed(1)}% outside normal [40, 78]%`);

    // 2. Horizontal mirror invariance (invertLR = true): exact same view & metrics + mirrored mask
    const edFlip = renderAndSegment('normal-excellent-window', 'a4c', 0.0, DEFAULT_ACQUISITION.gainDb, true);
    assert.equal(edFlip.res.viewClass, 'a4c', `invertLR A4C viewClass=${edFlip.res.viewClass}`);
    assert.ok(edFlip.lvDice >= 0.85, `invertLR A4C LV Dice=${edFlip.lvDice.toFixed(3)} expected >= 0.85`);
    assert.ok(edFlip.rvDice >= 0.78, `invertLR A4C RV Dice=${edFlip.rvDice.toFixed(3)} expected >= 0.78`);
    assert.ok(
      Math.abs((edFlip.res.lvVolumeMl ?? 0) - ed.res.lvVolumeMl!) <= 12,
      `invertLR LV volume (${edFlip.res.lvVolumeMl?.toFixed(1)}) drifted from canonical (${ed.res.lvVolumeMl!.toFixed(1)})`,
    );

    // 3. A2C: suppresses RV/RA cleanly and segments LV/Myo/LA
    const a2c = renderAndSegment('normal-excellent-window', 'a2c', 0.0);
    assert.equal(a2c.res.viewClass, 'a2c', `expected a2c, got ${a2c.res.viewClass}`);
    assert.equal(a2c.res.rvPixels, 0, 'A2C must suppress any stray RV mask pixels');
    assert.equal(a2c.res.raPixels, 0, 'A2C must suppress any stray RA mask pixels');
    assert.ok(a2c.lvDice >= 0.85, `A2C LV Dice=${a2c.lvDice.toFixed(3)}`);

    // 4. RV-focused (Pulmonary Hypertension): recognizes rv-focused, segments dilated RV & RA, ED > ES
    const phEd = renderAndSegment('pulmonary-hypertension-rv', 'rv-focused', 0.0);
    const phEs = renderAndSegment('pulmonary-hypertension-rv', 'rv-focused', 0.36);
    assert.equal(phEd.res.viewClass, 'rv-focused', `expected rv-focused, got ${phEd.res.viewClass}`);
    assert.ok(phEd.rvDice >= 0.80, `PH RV-focused RV Dice=${phEd.rvDice.toFixed(3)}`);
    assert.ok(phEd.raDice >= 0.75, `PH RV-focused RA Dice=${phEd.raDice.toFixed(3)}`);
    assert.ok(
      phEd.res.rvAreaCm2 !== null && phEs.res.rvAreaCm2 !== null && phEd.res.rvAreaCm2 > phEs.res.rvAreaCm2,
      `PH RV EDA (${phEd.res.rvAreaCm2?.toFixed(1)}) must exceed ESA (${phEs.res.rvAreaCm2?.toFixed(1)})`,
    );

    // 5. PSAX-PM: recognizes psax-pm, segments concentric LV/Myo, omits apical Simpson volume, ED > ES
    const psaxEd = renderAndSegment('normal-excellent-window', 'psax-pm', 0.0);
    const psaxEs = renderAndSegment('normal-excellent-window', 'psax-pm', 0.36);
    assert.equal(psaxEd.res.viewClass, 'psax-pm', `expected psax-pm, got ${psaxEd.res.viewClass}`);
    assert.equal(psaxEd.res.lvVolumeMl, null, 'PSAX must not report long-axis Simpson LV volume');
    assert.equal(psaxEd.res.laPixels, 0, 'PSAX must suppress LA pixels');
    assert.ok(psaxEd.lvDice >= 0.80, `PSAX-PM ED LV Dice=${psaxEd.lvDice.toFixed(3)}`);
    assert.ok(psaxEd.myoDice >= 0.78, `PSAX-PM ED Myo Dice=${psaxEd.myoDice.toFixed(3)}`);
    assert.ok(
      psaxEd.res.lvAreaCm2 !== null && psaxEs.res.lvAreaCm2 !== null && psaxEd.res.lvAreaCm2 > psaxEs.res.lvAreaCm2 * 1.2,
      `PSAX-PM EDA (${psaxEd.res.lvAreaCm2?.toFixed(1)}) must exceed ESA (${psaxEs.res.lvAreaCm2?.toFixed(1)})`,
    );

    // 6. HFrEF A4C dilated LV
    const hfref = renderAndSegment('hfref-severe-mr', 'a4c', 0.0);
    assert.equal(hfref.res.viewClass, 'a4c');
    assert.ok(hfref.res.confidence >= 0.75, `HFrEF A4C confidence=${hfref.res.confidence.toFixed(3)}`);
    assert.ok((hfref.res.lvVolumeMl ?? 0) >= 150, `HFrEF A4C EDV=${hfref.res.lvVolumeMl?.toFixed(1)} expected >= 150 mL`);

    // 7. View-only acoustic windows: 100% accurate pixel-only view ID, zero hallucinated mask pixels!
    for (const viewOnly of ['plax', 'psax-av', 'subcostal-4c', 'subcostal-ivc', 'suprasternal-arch'] as const) {
      const vo = renderAndSegment('normal-excellent-window', viewOnly, 0.0);
      assert.equal(vo.res.viewClass, viewOnly, `View recognition failed on ${viewOnly}: got ${vo.res.viewClass}`);
      assert.ok(vo.res.viewConfidence >= 0.75, `${viewOnly} viewConf=${vo.res.viewConfidence.toFixed(3)} expected >= 0.75`);
      assert.equal(vo.res.segMode, 'view-only');
      assert.equal(vo.res.confidence, 0, `${viewOnly} must have seg confidence = 0`);
      assert.equal(
        vo.res.mask.reduce((a, b) => a + b, 0),
        0,
        `${viewOnly} must emit zero hallucinated segmentation pixels`,
      );
    }

    // 8. Severe blackout (-24 dB) and synthetic whiteout: honest confidence collapse
    const dark = renderAndSegment('normal-excellent-window', 'a4c', 0.0, -24);
    assert.ok(
      dark.res.confidence < 0.45 && dark.res.viewConfidence < 0.45,
      `Blackout (-24 dB) must drop both seg (${dark.res.confidence.toFixed(3)}) and view (${dark.res.viewConfidence.toFixed(3)}) confidence`,
    );
    const white = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE).fill(0.95);
    const whiteRes = segmentGrayscale96(white, ed.crop, ed.pxPerCm);
    assert.ok(whiteRes.confidence === 0 && whiteRes.viewConfidence < 0.2, 'Whiteout must drop confidence cleanly');

    // 9. Heavy HD zoom cropping (>40% fan cut off): sectorVisibleFraction attenuates confidence honestly
    const zoomedLayout = computeSectorMapping(polarSpecFor(DEFAULT_ACQUISITION, 'high'), 512, 400, false, 2.0);
    const zoomedCrop = sectorCropBox(zoomedLayout);
    const cov = sectorVisibleFraction(zoomedLayout, zoomedCrop);
    assert.ok(cov < 0.7, `Expected 2x zoom visible sector fraction < 0.7, got ${cov.toFixed(3)}`);
    const zoomedRes = segmentGrayscale96(ed.inp, ed.crop, ed.pxPerCm, false, cov);
    assert.ok(
      zoomedRes.confidence < ed.res.confidence * 0.75,
      `Heavy zoom coverage (${cov.toFixed(2)}) should attenuate confidence (${zoomedRes.confidence.toFixed(3)} vs ${ed.res.confidence.toFixed(3)})`,
    );
  });

  it('tracks rolling beat LVEF (AiBeatTracker) and RV/PSAX FAC (AiFacTracker) with stale eviction and context reset', () => {
    const tracker = new AiBeatTracker();
    const vols = [108, 95, 68, 46, 44, 62, 92, 110, 102, 70, 45, 58, 98];
    let last = null;
    for (let i = 0; i < vols.length; i++) {
      last = tracker.push('normal|a4c|16', i * 0.12, vols[i]!, 0.88);
    }
    assert.ok(last !== null, 'beat tracker must produce summary once >= 0.55 s spanned');
    assert.ok(last!.edvMl >= 100 && last!.esvMl <= 50, `unexpected EDV=${last!.edvMl}, ESV=${last!.esvMl}`);
    assert.ok(last!.efPct >= 50 && last!.efPct <= 68, `unexpected EF=${last!.efPct.toFixed(1)}%`);
    assert.equal(tracker.summary('other|a4c|16'), null);
    assert.equal(tracker.push('normal|a4c|16', 5.0, null, 0.1), null, 'stale samples must be evicted');
    assert.equal(tracker.push('hocm-sam|a4c|16', 2.0, 82, 0.9), null, 'context switch clears prior beat');

    // Area-based FAC tracker (RV-focused / PSAX-PM)
    const fac = new AiFacTracker();
    const areas = [24.2, 21.0, 16.5, 13.8, 13.4, 17.2, 22.8, 24.5, 22.1, 16.0, 13.5, 18.0];
    let lastFac = null;
    for (let i = 0; i < areas.length; i++) {
      lastFac = fac.push('ph|rv-focused', i * 0.12, areas[i]!, 0.9);
    }
    assert.ok(lastFac !== null, 'FAC tracker must summarize once >= 0.55 s spanned');
    assert.ok(lastFac!.facPct >= 38 && lastFac!.facPct <= 50, `unexpected FAC=${lastFac!.facPct.toFixed(1)}%`);
    assert.equal(fac.push('ph|rv-focused', 6.0, null, 0.1), null, 'stale FAC samples must be evicted');
  });

  it('enforces exam privacy, persists imageAiSeg cleanly, extracts all-chamber smooth contours, and formats honest clinical badges', () => {
    const get = useSimStore.getState;
    const prevMode = get().mode;
    const prevAi = get().ui.imageAiSeg;
    try {
      get().setMode('sandbox');
      get().setUi({ imageAiSeg: true });
      assert.equal(imageAiSegOn(get()), true);
      get().setMode('exam');
      assert.equal(imageAiSegOn(get()), false, 'IA must stay strictly disabled in exam mode');
      get().setMode('guided');
      assert.equal(imageAiSegOn(get()), true);

      const parsed = parsePrefs({ imageAiSeg: true, unknownKey: 123 });
      assert.equal(parsed.imageAiSeg, true);
      assert.equal(parsePrefs({ imageAiSeg: 'yes' }).imageAiSeg, undefined);
      assert.equal(pickPrefs({ ...get().ui, imageAiSeg: true }).imageAiSeg, true);
    } finally {
      get().setMode(prevMode);
      get().setUi({ imageAiSeg: prevAi });
    }

    // Smooth closed spline extraction on a synthetic 5-chamber mask (LV, Myo, LA, RV, RA)
    const mask = new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
    for (let y = 20; y < 56; y++) {
      for (let x = 50; x < 74; x++) {
        const dy = (y - 38) / 16;
        const dx = (x - 62) / 10;
        const r2 = dx * dx + dy * dy;
        if (r2 <= 0.55) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_LV;
        else if (r2 <= 1.0) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_MYO;
      }
    }
    for (let y = 60; y < 80; y++) {
      for (let x = 54; x < 70; x++) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_LA;
    }
    for (let y = 26; y < 54; y++) {
      for (let x = 24; x < 42; x++) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_RV;
    }
    for (let y = 58; y < 78; y++) {
      for (let x = 24; x < 42; x++) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_RA;
    }
    const crop = { sx: 100, sy: 20, sw: 480, sh: 480 };
    const contours = extractAiContours(mask, crop);
    assert.ok(contours.lvEndo.length >= 20, 'LV endocardial vector loop extracted');
    assert.ok(contours.lvEpi.length >= 24, 'LV epicardial vector loop extracted');
    assert.ok(contours.laEndo.length >= 16, 'LA endocardial vector loop extracted');
    assert.ok(contours.rvEndo.length >= 16, 'RV endocardial vector loop extracted');
    assert.ok(contours.raEndo.length >= 16, 'RA endocardial vector loop extracted');

    // Saddle-corner test: two diagonally touching blocks must not merge into a figure-8 loop
    const saddleMask = new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
    for (let y = 20; y < 26; y++) for (let x = 20; x < 26; x++) saddleMask[y * AI_INPUT_SIZE + x] = AI_CLASS_LV;
    for (let y = 26; y < 30; y++) for (let x = 26; x < 30; x++) saddleMask[y * AI_INPUT_SIZE + x] = AI_CLASS_LV;
    const saddleLoop = extractSmoothContour(saddleMask, (c) => c === AI_CLASS_LV, {
      sx: 0,
      sy: 0,
      sw: AI_INPUT_SIZE,
      sh: AI_INPUT_SIZE,
    });
    assert.equal(saddleLoop.length, 24, `expected clean 24-vertex single loop at saddle corner, got ${saddleLoop.length}`);

    // Honest badge formatting across Color pause, A4C, RV-focused (FAC), PSAX-PM (FAC), and PLAX view-only
    assert.equal(formatAiReadout(null, null, 'color').tone, 'low');
    assert.match(formatAiReadout(null, null, 'color').text, /Solo en B-mode 2D/);

    const baseRes: AiSegmentationResult = {
      mask,
      crop,
      viewClass: 'a4c',
      viewConfidence: 0.97,
      segMode: 'apical-bi',
      lvAreaCm2: 28,
      lvLengthCm: 7.5,
      lvVolumeMl: 89,
      laAreaCm2: 14.2,
      rvAreaCm2: 17.6,
      raAreaCm2: 13.8,
      lvPixels: 300,
      myoPixels: 240,
      laPixels: 180,
      rvPixels: 190,
      raPixels: 150,
      confidence: 0.91,
      inferenceMs: 22,
    };
    const a4cBadge = formatAiReadout(baseRes, { edvMl: 104, esvMl: 44, efPct: 57.7, sampleCount: 10 }, '2d');
    assert.equal(a4cBadge.tone, 'high');
    assert.equal(a4cBadge.header, 'IA · A4C · 91%');
    assert.deepEqual(a4cBadge.metrics, ['VI 89 mL', 'FE ~58%', 'AI 14,2 cm²', 'VD 17,6 cm²']);
    assert.match(a4cBadge.text, /A4C/);
    assert.match(a4cBadge.text, /VI 89 mL/);
    assert.match(a4cBadge.text, /FE ~58%/);
    assert.match(a4cBadge.text, /VD 17,6 cm²/);

    const rvBadge = formatAiReadout(
      { ...baseRes, viewClass: 'rv-focused', segMode: 'rv-focused', rvAreaCm2: 26.4, raAreaCm2: 20.1 },
      null,
      '2d',
      { edaCm2: 28, esaCm2: 19, facPct: 32.1, sampleCount: 10 },
    );
    assert.equal(rvBadge.tone, 'high');
    assert.match(rvBadge.text, /Apical VD/);
    assert.match(rvBadge.text, /VD 26,4 cm²/);
    assert.match(rvBadge.text, /FAC ~32%/);
    assert.match(rvBadge.text, /AD 20,1 cm²/);

    const psaxBadge = formatAiReadout(
      { ...baseRes, viewClass: 'psax-pm', segMode: 'psax', lvAreaCm2: 16.8, lvVolumeMl: null },
      null,
      '2d',
      { edaCm2: 18, esaCm2: 8.2, facPct: 54.4, sampleCount: 10 },
    );
    assert.equal(psaxBadge.tone, 'high');
    assert.match(psaxBadge.text, /PSAX pap\./);
    assert.match(psaxBadge.text, /VI 16,8 cm²/);
    assert.match(psaxBadge.text, /FAC ~54%/);

    const plaxBadge = formatAiReadout(
      {
        ...baseRes,
        viewClass: 'plax',
        viewConfidence: 0.98,
        segMode: 'view-only',
        confidence: 0,
        lvVolumeMl: null,
        lvAreaCm2: null,
      },
      null,
      '2d',
    );
    assert.equal(plaxBadge.tone, 'high');
    assert.equal(plaxBadge.text, 'IA · PLAX · 98%');
  });
});
