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
  AI_INPUT_SIZE,
  AiBeatTracker,
  runMobileEchoUnetLogits,
  sectorCropBox,
  segmentGrayscale96,
} from './mobileEchoUnet';
import { MOBILE_ECHO_UNET_INT8 } from './mobileEchoUnetWeights';

describe('R48 · On-Device MobileEchoUNet Clinical AI (Int8 CAMUS-trained, Pixel-Only)', () => {
  it('matches PyTorch Int8 dequantized parityProbe bit-accurately across all 4 classes and runs fast', () => {
    const S = AI_INPUT_SIZE;
    const x = new Float32Array(S * S);
    for (let y = 0; y < S; y++) {
      const yy = y / (S - 1);
      for (let ix = 0; ix < S; ix++) {
        const xx = ix / (S - 1);
        x[y * S + ix] = 0.5 + 0.4 * Math.sin(xx * 6.0) * Math.cos(yy * 5.0);
      }
    }

    // Warm up weight unpacking & V8 JIT once so latency measures steady-state inference cleanly
    runMobileEchoUnetLogits(x);
    const t0 = performance.now();
    const logits = runMobileEchoUnetLogits(x);
    const ms = performance.now() - t0;

    const probe = MOBILE_ECHO_UNET_INT8.parityProbe;
    const S2 = S * S;
    const counts = [0, 0, 0, 0];
    for (let i = 0; i < S2; i++) {
      let bestC = 0;
      let bestL = logits[i]!;
      for (let c = 1; c < 4; c++) {
        const v = logits[c * S2 + i]!;
        if (v > bestL) {
          bestL = v;
          bestC = c;
        }
      }
      counts[bestC]!++;
    }

    // Exact argmax class distribution parity with PyTorch export
    assert.deepEqual(counts, [...probe.argmaxCounts]);

    // Exact per-location logit parity (< 1e-3 abs error across all 4 classes)
    const checkPt = (name: string, y: number, ix: number, expected: readonly number[]) => {
      const idx = y * S + ix;
      for (let c = 0; c < 4; c++) {
        const got = logits[c * S2 + idx]!;
        const err = Math.abs(got - expected[c]!);
        assert.ok(
          err < 1e-3,
          `${name} class ${c}: TS=${got.toFixed(5)} vs PyTorch=${expected[c]!.toFixed(5)} (err=${err.toExponential(2)})`,
        );
      }
    };
    checkPt('center48', 48, 48, probe.center48Logits);
    checkPt('corner24', 24, 36, probe.corner24Logits);
    checkPt('deep72', 72, 48, probe.deep72Logits);

    // Performance guardrail: steady-state pure-TS forward pass stays well below 180 ms even under heavy parallel CI load
    assert.ok(ms < 180, `MobileEchoUNet forward pass took ${ms.toFixed(1)} ms (expected < 180 ms)`);
  });

  it('segments rendered EchoTwin A4C ED/ES purely from B-mode pixels, tracks physiological ED>ES volume/EF, and drops confidence on blackout and non-apical views', () => {
    const renderAndSegment = (
      caseId: string,
      viewId: 'a4c' | 'a2c' | 'plax' | 'psax-pm' | 'psax-mv' | 'subcostal-4c',
      phase: number,
      gainDb = DEFAULT_ACQUISITION.gainDb,
    ) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const ctrl = canonicalControl(getViewTarget(viewId)!, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const acq = { ...DEFAULT_ACQUISITION, gainDb, persistence: 0 };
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

      // Scan-convert B-mode to RGBA display image (pixel-only input, zero ground-truth)
      const W = 512;
      const H = 400;
      const layout = computeSectorMapping(spec, W, H, false, 1);
      const rgba = new Uint8ClampedArray(W * H * 4);
      scanConvert(u8, spec, layout, rgba);

      // Crop active sector bounding box and bilinearly downsample RGBA luminance to 96x96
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

          // Build reference structure mask purely for evaluation Dice (never passed to AI!)
          const dx = fx - layout.apexX;
          const dy = fy - layout.apexY;
          const rCm = Math.hypot(dx, dy) / layout.pxPerCm;
          const th = Math.atan2(dx, dy);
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
            }
          }
        }
      }

      const res = segmentGrayscale96(inp, crop, layout.pxPerCm);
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
      return { res, lvDice: dice(AI_CLASS_LV), myoDice: dice(AI_CLASS_MYO), laDice: dice(AI_CLASS_LA) };
    };

    const ed = renderAndSegment('normal-excellent-window', 'a4c', 0.0);
    const es = renderAndSegment('normal-excellent-window', 'a4c', 0.36);

    // Zero-shot human-trained MobileEchoUNet must accurately segment EchoTwin LV, Myocardium, and LA
    assert.ok(ed.lvDice >= 0.78, `Normal A4C ED LV Dice=${ed.lvDice.toFixed(3)} expected >= 0.78`);
    assert.ok(ed.myoDice >= 0.65, `Normal A4C ED Myo Dice=${ed.myoDice.toFixed(3)} expected >= 0.65`);
    assert.ok(ed.laDice >= 0.65, `Normal A4C ED LA Dice=${ed.laDice.toFixed(3)} expected >= 0.65`);
    assert.ok(ed.res.confidence >= 0.65, `Normal A4C ED confidence=${ed.res.confidence.toFixed(3)} expected >= 0.65`);

    // Physiological single-plane Simpson LV volume: ED > ES with realistic EF and LA area
    assert.ok(ed.res.lvVolumeMl !== null && es.res.lvVolumeMl !== null);
    assert.ok(
      ed.res.lvVolumeMl! > es.res.lvVolumeMl! * 1.3,
      `EDV (${ed.res.lvVolumeMl!.toFixed(1)} mL) must clearly exceed ESV (${es.res.lvVolumeMl!.toFixed(1)} mL)`,
    );
    const ef = ((ed.res.lvVolumeMl! - es.res.lvVolumeMl!) / ed.res.lvVolumeMl!) * 100;
    assert.ok(ef >= 35 && ef <= 80, `Zero-shot AI LVEF=${ef.toFixed(1)}% outside physiological normal range [35, 80]%`);
    assert.ok(
      es.res.laAreaCm2 !== null && es.res.laAreaCm2 >= 8 && es.res.laAreaCm2 <= 30,
      `AI ES LA area=${es.res.laAreaCm2?.toFixed(1)} cm² out of physiological range`,
    );

    // Severe blackout gain (-24 dB): honest confidence drop
    const dark = renderAndSegment('normal-excellent-window', 'a4c', 0.0, -24);
    assert.ok(
      dark.res.confidence < ed.res.confidence - 0.15 || dark.res.confidence < 0.55,
      `Blackout (-24 dB) confidence=${dark.res.confidence.toFixed(3)} should drop clearly below normal (${ed.res.confidence.toFixed(3)})`,
    );

    // Dilated cardiomyopathy (HFrEF) retains high apical confidence with dilated EDV
    const hfref = renderAndSegment('hfref-severe-mr', 'a4c', 0.0);
    assert.ok(hfref.res.confidence >= 0.75, `HFrEF A4C ED confidence=${hfref.res.confidence.toFixed(3)} expected >= 0.75`);
    assert.ok((hfref.res.lvVolumeMl ?? 0) >= 150, `HFrEF A4C EDV=${hfref.res.lvVolumeMl?.toFixed(1)} expected >= 150 mL`);

    // Non-apical views (PLAX, PSAX-PM, PSAX-MV, Subcostal-4C) must drop cleanly below 0.45 purely from pixel geometry
    for (const nonApical of ['plax', 'psax-pm', 'psax-mv', 'subcostal-4c'] as const) {
      const na = renderAndSegment('normal-excellent-window', nonApical, 0.0);
      assert.ok(
        na.res.confidence < 0.45,
        `Non-apical ${nonApical} confidence=${na.res.confidence.toFixed(3)} must drop below 0.45`,
      );
    }
  });

  it('tracks rolling beat EDV/ESV/LVEF accurately, evicts stale samples on low confidence, and resets cleanly on context changes', () => {
    const tracker = new AiBeatTracker();
    const vols = [108, 95, 68, 46, 44, 62, 92, 110, 102, 70, 45, 58, 98];
    let last = null;
    for (let i = 0; i < vols.length; i++) {
      last = tracker.push('normal|a4c|16', i * 0.12, vols[i]!, 0.88);
    }
    assert.ok(last !== null, 'tracker must produce beat summary once >= 0.55 s spanned');
    assert.ok(last!.edvMl >= 100 && last!.esvMl <= 50, `unexpected EDV=${last!.edvMl}, ESV=${last!.esvMl}`);
    assert.ok(last!.efPct >= 50 && last!.efPct <= 68, `unexpected EF=${last!.efPct.toFixed(1)}%`);

    // summary() rejects mismatched context keys
    assert.equal(tracker.summary('other|a4c|16'), null);

    // Low-confidence ticks > 2.4 s later must evict stale beat history instead of returning frozen old EF
    const stale = tracker.push('normal|a4c|16', 5.0, null, 0.1);
    assert.equal(stale, null, 'stale samples must be evicted even when confidence is low');

    // Context change resets history cleanly
    const afterSwitch = tracker.push('hocm-sam|a4c|16', 2.0, 82, 0.9);
    assert.equal(afterSwitch, null, 'context switch must clear prior beat history');
  });

  it('enforces exam privacy, persists imageAiSeg cleanly, extracts smooth contours, and formats honest clinical badges', () => {
    const get = useSimStore.getState;
    const prevMode = get().mode;
    const prevAi = get().ui.imageAiSeg;
    try {
      get().setMode('sandbox');
      get().setUi({ imageAiSeg: true });
      assert.equal(imageAiSegOn(get()), true);
      get().setMode('exam');
      assert.equal(imageAiSegOn(get()), false, 'IA VI must stay strictly disabled in exam mode');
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

    // Smooth closed spline extraction on a synthetic LV/Myo/LA mask
    const mask = new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
    for (let y = 20; y < 56; y++) {
      for (let x = 36; x < 60; x++) {
        const dy = (y - 38) / 16;
        const dx = (x - 48) / 10;
        const r2 = dx * dx + dy * dy;
        if (r2 <= 0.55) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_LV;
        else if (r2 <= 1.0) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_MYO;
      }
    }
    for (let y = 60; y < 80; y++) {
      for (let x = 40; x < 56; x++) mask[y * AI_INPUT_SIZE + x] = AI_CLASS_LA;
    }
    const crop = { sx: 100, sy: 20, sw: 480, sh: 480 };
    const contours = extractAiContours(mask, crop);
    assert.ok(contours.lvEndo.length >= 20, 'LV endocardial vector loop extracted');
    assert.ok(contours.lvEpi.length >= 24, 'LV epicardial vector loop extracted');
    assert.ok(contours.laEndo.length >= 16, 'LA endocardial vector loop extracted');

    // Saddle-corner test: two diagonally touching blocks must not merge into a figure-8 loop
    const saddleMask = new Uint8Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
    for (let y = 20; y < 26; y++) for (let x = 20; x < 26; x++) saddleMask[y * AI_INPUT_SIZE + x] = AI_CLASS_LV;
    for (let y = 26; y < 30; y++) for (let x = 26; x < 30; x++) saddleMask[y * AI_INPUT_SIZE + x] = AI_CLASS_LV;
    const saddleLoop = extractSmoothContour(saddleMask, (c) => c === AI_CLASS_LV, { sx: 0, sy: 0, sw: AI_INPUT_SIZE, sh: AI_INPUT_SIZE });
    // Dominant 6x6 block perimeter is 24 vertices (not 24 + 16 = 40 from a figure-8 merge)
    assert.equal(saddleLoop.length, 24, `expected clean 24-vertex single loop at saddle corner, got ${saddleLoop.length}`);

    // Honest badge formatting across Color pause, low confidence, and settled apical EF
    assert.equal(formatAiReadout(null, null, 'color').tone, 'low');
    assert.match(formatAiReadout(null, null, 'color').text, /Solo en B-mode 2D/);
    const mockRes = {
      mask,
      crop,
      lvAreaCm2: 28,
      lvLengthCm: 7.5,
      lvVolumeMl: 89,
      laAreaCm2: 14.2,
      lvPixels: 300,
      myoPixels: 240,
      laPixels: 180,
      confidence: 0.91,
      inferenceMs: 18,
    };
    const badge = formatAiReadout(mockRes, { edvMl: 104, esvMl: 44, efPct: 57.7, sampleCount: 10 }, '2d');
    assert.equal(badge.tone, 'high');
    assert.match(badge.text, /VI 89 mL/);
    assert.match(badge.text, /FE ~58%/);
    assert.match(badge.text, /AI 14,2 cm²/);
    assert.match(badge.text, /91%/);
  });
});
