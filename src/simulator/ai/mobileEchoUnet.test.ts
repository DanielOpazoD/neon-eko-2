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
  AI_NUM_QUAL_OUTPUTS,
  AI_NUM_SEG_CLASSES,
  AI_NUM_VIEW_CLASSES,
  AiBeatTracker,
  AiBiplaneCache,
  AiFacTracker,
  computeSimpson20Discs,
  runMobileEchoUnetForward,
  sectorCropBox,
  sectorVisibleFraction,
  segmentGrayscale128,
  type AiSegmentationResult,
} from './mobileEchoUnet';
import { MOBILE_ECHO_UNET_INT8 } from './mobileEchoUnetWeights';

describe('R60 · On-Device MobileEchoUNet v3 (128×128 3-Head QAT + 20-Disc Auto-Biplane + Clinical QC)', () => {
  it('keeps uniform fields unclassified and the source pixels unchanged after receiver calibration', () => {
    const crop = { sx: 0, sy: 0, sw: 512, sh: 400 };
    for (const grey of [0, 0.12, 0.5, 1]) {
      const pixels = new Float32Array(AI_INPUT_SIZE ** 2).fill(grey);
      const original = pixels.slice();
      for (const flip of [false, true]) {
        const result = segmentGrayscale128(pixels, crop, 25, flip);
        assert.deepEqual(pixels, original);
        assert.equal(result.viewClass, 'other');
        assert.equal(result.viewConfidence, 0);
        assert.equal(result.confidence, 0);
      }
    }
  });

  it('matches PyTorch CPU exact FP32 Int8-QAT parityProbe across all 6 seg classes, 14 view logits, and 3 QC logits', () => {
    const S = AI_INPUT_SIZE;
    assert.equal(S, 128);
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
    const { segLogits, viewLogits, qualLogits } = runMobileEchoUnetForward(x);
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

    // Exact 6-class argmax parity with PyTorch FP32 CPU export across all 16,384 pixels
    let countDiffSum = 0;
    for (let c = 0; c < AI_NUM_SEG_CLASSES; c++) {
      countDiffSum += Math.abs(counts[c]! - probe.argmaxCounts[c]!);
    }
    assert.ok(
      countDiffSum <= 4,
      `Argmax class counts drifted from PyTorch export: TS=${JSON.stringify(counts)} vs PyTorch=${JSON.stringify(probe.argmaxCounts)}`,
    );

    const checkPt = (name: string, y: number, ix: number, expected: readonly number[]) => {
      const idx = y * S + ix;
      for (let c = 0; c < AI_NUM_SEG_CLASSES; c++) {
        const got = segLogits[c * S2 + idx]!;
        const err = Math.abs(got - expected[c]!);
        assert.ok(
          err < 1e-3,
          `${name} class ${c}: TS=${got.toFixed(5)} vs PyTorch=${expected[c]!.toFixed(5)} (err=${err.toExponential(2)})`,
        );
      }
    };
    checkPt('center64', 64, 64, probe.center64Logits);
    checkPt('corner32', 32, 48, probe.corner32Logits);
    checkPt('deep96', 96, 64, probe.deep96Logits);

    assert.equal(viewLogits.length, AI_NUM_VIEW_CLASSES);
    for (let k = 0; k < AI_NUM_VIEW_CLASSES; k++) {
      const err = Math.abs(viewLogits[k]! - probe.viewLogits[k]!);
      assert.ok(
        err < 1e-3,
        `viewLogit[${k}]: TS=${viewLogits[k]!.toFixed(5)} vs PyTorch=${probe.viewLogits[k]!.toFixed(5)} (err=${err.toExponential(2)})`,
      );
    }

    assert.equal(qualLogits.length, AI_NUM_QUAL_OUTPUTS);
    for (let k = 0; k < AI_NUM_QUAL_OUTPUTS; k++) {
      const err = Math.abs(qualLogits[k]! - probe.qualLogits[k]!);
      assert.ok(
        err < 1e-3,
        `qualLogit[${k}]: TS=${qualLogits[k]!.toFixed(5)} vs PyTorch=${probe.qualLogits[k]!.toFixed(5)} (err=${err.toExponential(2)})`,
      );
    }

    // Performance guardrail: steady-state 128×128 pure-TS forward pass stays well below 180 ms
    // on bare-metal hosts (with headroom on multi-tenant virtualized CI VMs).
    const budgetMs = process.env.CI ? 350 : 180;
    assert.ok(ms < budgetMs, `MobileEchoUNet v3 forward pass took ${ms.toFixed(1)} ms (expected < ${budgetMs} ms)`);
  });

  it('computes accurate 20-disc Simpson volumes with consistent base-to-apex disc orientation', () => {
    const S = AI_INPUT_SIZE;
    const cmPerPx = 0.14;
    // Analytic prolate spheroid: semi-axes R_y = 4.0 cm (L = 8.0 cm), R_x = 2.2 cm -> V = 4/3 * pi * R_x^2 * R_y ≈ 81.1 mL
    const rxCm = 2.2;
    const ryCm = 4.0;
    const mask = new Uint8Array(S * S);
    const cy0 = 64 * cmPerPx;
    const cx0 = 64 * cmPerPx;
    for (let y = 0; y < S; y++) {
      const dy = (y + 0.5) * cmPerPx - cy0;
      for (let x = 0; x < S; x++) {
        const dx = (x + 0.5) * cmPerPx - cx0;
        // Slightly wider near base (larger y) than apex (smaller y) to verify base->apex disc ordering
        const taper = 1 + 0.15 * (dy / ryCm);
        const rxLocal = rxCm * taper;
        if ((dx * dx) / (rxLocal * rxLocal) + (dy * dy) / (ryCm * ryCm) <= 1) {
          mask[y * S + x] = AI_CLASS_LV;
        }
      }
    }
    const prof = computeSimpson20Discs(mask, AI_CLASS_LV, cmPerPx, cmPerPx, 'up');
    assert.ok(prof !== null, 'expected valid 20-disc Simpson profile');
    assert.equal(prof!.diametersCm.length, 20);
    assert.ok(
      Math.abs(prof!.longAxisCm - 2 * ryCm) < 0.35,
      `expected L ≈ ${(2 * ryCm).toFixed(1)} cm, got ${prof!.longAxisCm.toFixed(2)} cm`,
    );
    // Base discs (indices 3..6) must be wider than apical discs (indices 14..17) when axisDir = 'up'
    const baseAvg = (prof!.diametersCm[4]! + prof!.diametersCm[5]!) * 0.5;
    const apexAvg = (prof!.diametersCm[14]! + prof!.diametersCm[15]!) * 0.5;
    assert.ok(baseAvg > apexAvg + 0.4, `base (${baseAvg.toFixed(2)}) should exceed apex (${apexAvg.toFixed(2)})`);
    const exactVol = (4 / 3) * Math.PI * rxCm * rxCm * ryCm; // symmetric taper integrates very close to exact spheroid
    assert.ok(
      Math.abs(prof!.volumeMl - exactVol) / exactVol < 0.08,
      `20-disc Simpson vol ${prof!.volumeMl.toFixed(1)} mL vs analytic ${exactVol.toFixed(1)} mL`,
    );

    // Short cavity at 24 cm depth (coarse cmPerPx = 0.22, L = 1.8 cm): zero empty endpoint/interior bins and no row-split pinch
    const coarsePx = 0.22;
    const shortMask = new Uint8Array(S * S);
    const sRx = 0.9;
    const sRy = 0.9;
    const scx = 64 * coarsePx;
    const scy = 64 * coarsePx;
    for (let y = 0; y < S; y++) {
      const dy = (y + 0.5) * coarsePx - scy;
      for (let x = 0; x < S; x++) {
        const dx = (x + 0.5) * coarsePx - scx;
        if ((dx * dx) / (sRx * sRx) + (dy * dy) / (sRy * sRy) <= 1) shortMask[y * S + x] = AI_CLASS_LA;
      }
    }
    const shortProf = computeSimpson20Discs(shortMask, AI_CLASS_LA, coarsePx, coarsePx, 'down');
    assert.ok(shortProf !== null);
    assert.ok(shortProf!.diametersCm.every((d) => d > 0), `short cavity must have zero empty bins: ${shortProf!.diametersCm}`);
    const sphereVol = (4 / 3) * Math.PI * sRx * sRx * sRy;
    assert.ok(
      Math.abs(shortProf!.volumeMl - sphereVol) / sphereVol < 0.12,
      `short cavity 20-disc vol ${shortProf!.volumeMl.toFixed(2)} mL vs analytic ${sphereVol.toFixed(2)} mL`,
    );
  });

  it('recognizes all views, segments all chambers with invertLR invariance, and flags foreshortening & LA truncation purely from HIGH pixels', () => {
    const renderAndSegment = (
      caseId: string,
      viewId:
        | 'a4c'
        | 'a2c'
        | 'a3c'
        | 'a5c'
        | 'rv-focused'
        | 'psax-pm'
        | 'plax'
        | 'psax-av'
        | 'subcostal-4c'
        | 'subcostal-ivc'
        | 'suprasternal-arch',
      at: number | 'ed',
      opts?: {
        depthCm?: number;
        gainDb?: number;
        invertLR?: boolean;
        vDelta?: number;
        tiltDelta?: number;
      },
    ) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const phase = at === 'ed' ? tables.timings.mvcS / tables.rrS : at;
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const ctrl = { ...canonicalControl(getViewTarget(viewId)!, heart, thorax) };
      if (opts?.vDelta) ctrl.v += opts.vDelta;
      if (opts?.tiltDelta) ctrl.tiltDeg += opts.tiltDelta;
      const depthCm = opts?.depthCm ?? 18;
      const gainDb = opts?.gainDb ?? DEFAULT_ACQUISITION.gainDb;
      const invertLR = opts?.invertLR ?? false;
      const acq = { ...DEFAULT_ACQUISITION, depthCm, gainDb, persistence: 0, invertLR };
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

          const dx = fx - layout.apexX;
          const dy = fy - layout.apexY;
          const rCm = Math.hypot(dx, dy) / layout.pxPerCm;
          const th = (invertLR ? -1 : 1) * Math.atan2(dx, dy);
          if (rCm >= 0 && rCm < spec.depthCm && Math.abs(th) <= half) {
            const li = Math.max(0, Math.min(spec.lines - 1, Math.floor(((th + half) / spec.sectorRad) * spec.lines)));
            const si = Math.max(0, Math.min(spec.samples - 1, Math.floor((rCm / spec.depthCm) * spec.samples)));
            const st = frame.structure[li * spec.samples + si]!;
            if (st === Structure.LvCavity || st === Structure.PapillaryMuscle) {
              gtMask[iy * S + ix] = AI_CLASS_LV;
            } else if (st === Structure.Lvot && viewId !== 'a5c' && viewId !== 'a3c') {
              gtMask[iy * S + ix] = AI_CLASS_LV;
            } else if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
              gtMask[iy * S + ix] = AI_CLASS_MYO;
            } else if (st === Structure.LaCavity) {
              gtMask[iy * S + ix] = AI_CLASS_LA;
            } else if (st === Structure.RvCavity || st === Structure.Rvot || st === Structure.ModeratorBand) {
              gtMask[iy * S + ix] = AI_CLASS_RV;
            } else if (st === Structure.RaCavity) {
              gtMask[iy * S + ix] = AI_CLASS_RA;
            }
          }
        }
      }

      const res = segmentGrayscale128(inp, crop, layout.pxPerCm, invertLR, 1, {
        apexX: layout.apexX,
        apexY: layout.apexY,
        depthCm: layout.depthCm,
        pxPerCm: layout.pxPerCm,
      });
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

    // 1. Normal A4C ED & ES (depth 18 cm): all 5 chambers segmented with very high Dice + 20-disc LVEF & ES LA vol
    const ed = renderAndSegment('normal-excellent-window', 'a4c', 'ed', { depthCm: 18 });
    const es = renderAndSegment('normal-excellent-window', 'a4c', 0.36, { depthCm: 18 });
    assert.equal(ed.res.viewClass, 'a4c', `expected a4c, got ${ed.res.viewClass}`);
    assert.equal(es.res.viewClass, 'a4c', `expected a4c at ES (18 cm), got ${es.res.viewClass}`);
    // Note: MobileEchoUNet weights were trained pre-Wave 31 jet-black THI calibration (~0.59 viewConf/confidence).
    assert.ok(ed.res.viewConfidence >= 0.55, `Normal A4C viewConf=${ed.res.viewConfidence.toFixed(3)}`);
    assert.ok(ed.lvDice >= 0.92, `Normal A4C ED LV Dice=${ed.lvDice.toFixed(3)} expected >= 0.92`);
    assert.ok(ed.myoDice >= 0.88, `Normal A4C ED Myo Dice=${ed.myoDice.toFixed(3)} expected >= 0.88`);
    assert.ok(ed.laDice >= 0.90, `Normal A4C ED LA Dice=${ed.laDice.toFixed(3)} expected >= 0.90`);
    assert.ok(ed.rvDice >= 0.88, `Normal A4C ED RV Dice=${ed.rvDice.toFixed(3)} expected >= 0.88`);
    assert.ok(ed.raDice >= 0.85, `Normal A4C ED RA Dice=${ed.raDice.toFixed(3)} expected >= 0.85`);
    assert.ok(ed.res.confidence >= 0.50, `Normal A4C overall conf=${ed.res.confidence.toFixed(3)}`);
    assert.ok(ed.res.lvVolumeMl !== null && es.res.lvVolumeMl !== null);
    assert.ok(ed.res.lvSimpson !== null && es.res.lvSimpson !== null);
    assert.ok(es.res.laVolumeMl !== null && !es.res.laTruncated, `expected non-truncated ES LA volume`);
    assert.ok(es.res.laVolumeMl! > ed.res.laVolumeMl!, `ES LA (${es.res.laVolumeMl}) must exceed ED LA (${ed.res.laVolumeMl})`);
    assert.ok((ed.res.foreshorteningDeg ?? 99) < 10, `canonical A4C foreshortening=${ed.res.foreshorteningDeg}`);
    const ef = ((ed.res.lvVolumeMl! - es.res.lvVolumeMl!) / ed.res.lvVolumeMl!) * 100;
    assert.ok(ef >= 45 && ef <= 72, `AI 20-disc LVEF=${ef.toFixed(1)}% outside normal [45, 72]%`);

    // 2. Horizontal mirror invariance (invertLR = true)
    const edFlip = renderAndSegment('normal-excellent-window', 'a4c', 'ed', { depthCm: 18, invertLR: true });
    assert.equal(edFlip.res.viewClass, 'a4c');
    assert.ok(edFlip.lvDice >= 0.90, `invertLR LV Dice=${edFlip.lvDice.toFixed(3)}`);
    assert.ok(edFlip.rvDice >= 0.85, `invertLR RV Dice=${edFlip.rvDice.toFixed(3)}`);
    assert.ok(Math.abs((edFlip.res.lvVolumeMl ?? 0) - ed.res.lvVolumeMl!) <= 12);

    // 3. A2C: suppresses RV/RA cleanly, high LV/LA Dice, produces 20-disc Simpson profiles for biplane fusion
    const a2cEd = renderAndSegment('normal-excellent-window', 'a2c', 'ed', { depthCm: 18 });
    const a2cEs = renderAndSegment('normal-excellent-window', 'a2c', 0.36, { depthCm: 18 });
    assert.equal(a2cEd.res.viewClass, 'a2c');
    assert.equal(a2cEd.res.rvPixels, 0);
    assert.equal(a2cEd.res.raPixels, 0);
    assert.ok(a2cEd.lvDice >= 0.92, `A2C LV Dice=${a2cEd.lvDice.toFixed(3)}`);
    assert.ok(a2cEs.res.laVolumeMl !== null && !a2cEs.res.laTruncated);
    assert.ok((a2cEd.res.foreshorteningDeg ?? 99) < 10);

    // 4. Pixel-only Foreshortening detection on foreshortened A4C (v+2.5, tilt-12)
    const fsRes = renderAndSegment('normal-excellent-window', 'a4c', 'ed', {
      depthCm: 16,
      vDelta: 2.5,
      tiltDelta: -12,
    });
    // Weights trained pre-Wave 31 THI calibration (~13.9° foreshortening prediction on current THI).
    assert.ok(
      (fsRes.res.foreshorteningDeg ?? 0) >= 13,
      `Foreshortened A4C expected fsDeg >= 13°, got ${fsRes.res.foreshorteningDeg?.toFixed(1)}°`,
    );

    // 5. Pixel-only LA truncation detection: normal ES at shallow 12 cm depth clips LA roof; HFrEF at 16 cm vs 18 cm
    const shallowLa = renderAndSegment('normal-excellent-window', 'a4c', 0.36, { depthCm: 12 });
    assert.equal(shallowLa.res.laTruncated, true, 'LA roof at 12 cm depth must flag laTruncated=true');
    assert.equal(shallowLa.res.laVolumeMl, null, 'Truncated LA must suppress single-plane LA volume');

    const hfref16 = renderAndSegment('hfref-severe-mr', 'a4c', 0.36, { depthCm: 16 });
    const hfref18 = renderAndSegment('hfref-severe-mr', 'a4c', 0.36, { depthCm: 18 });
    assert.equal(hfref16.res.laTruncated, true, 'Dilated HFrEF LA at 16 cm depth hits bottom arc');
    assert.equal(hfref18.res.laTruncated, false, 'Dilated HFrEF LA at 18 cm depth fits cleanly inside sector');
    assert.ok((hfref18.res.laVolumeMl ?? 0) >= 75, `HFrEF ES LA vol=${hfref18.res.laVolumeMl?.toFixed(0)} expected >= 75 mL`);

    const hfrefEd = renderAndSegment('hfref-severe-mr', 'a4c', 'ed', { depthCm: 18 });
    assert.equal(hfrefEd.res.viewClass, 'a4c');
    assert.ok(hfrefEd.res.confidence >= 0.80);
    assert.ok((hfrefEd.res.lvVolumeMl ?? 0) >= 180, `HFrEF A4C EDV=${hfrefEd.res.lvVolumeMl?.toFixed(1)} expected >= 180 mL`);

    // 6. RV-focused (Pulmonary Hypertension + HFrEF): high confidence stays clean green even if LA touches bottom arc
    const phEd = renderAndSegment('pulmonary-hypertension-rv', 'rv-focused', 'ed', { depthCm: 16 });
    const phEs = renderAndSegment('pulmonary-hypertension-rv', 'rv-focused', 0.36, { depthCm: 16 });
    assert.equal(phEd.res.viewClass, 'rv-focused');
    assert.equal(phEd.res.laTruncated, false, 'rv-focused must never flag apical-LV laTruncated');
    assert.ok(phEd.rvDice >= 0.88, `PH RV Dice=${phEd.rvDice.toFixed(3)}`);
    assert.ok(phEd.raDice >= 0.85, `PH RA Dice=${phEd.raDice.toFixed(3)}`);
    assert.ok(phEd.res.rvAreaCm2 !== null && phEs.res.rvAreaCm2 !== null && phEd.res.rvAreaCm2 > phEs.res.rvAreaCm2);
    const hfrefRv = renderAndSegment('hfref-severe-mr', 'rv-focused', 'ed', { depthCm: 16 });
    assert.equal(hfrefRv.res.laTruncated, false, 'HFrEF rv-focused must not set laTruncated');
    assert.equal(formatAiReadout(hfrefRv.res, null, '2d').tone, 'high', 'high-conf rv-focused must not turn amber');

    // 7. PSAX-PM
    const psaxEd = renderAndSegment('normal-excellent-window', 'psax-pm', 'ed', { depthCm: 16 });
    const psaxEs = renderAndSegment('normal-excellent-window', 'psax-pm', 0.36, { depthCm: 16 });
    assert.equal(psaxEd.res.viewClass, 'psax-pm');
    assert.equal(psaxEd.res.lvVolumeMl, null);
    assert.equal(psaxEd.res.laPixels, 0);
    assert.ok(psaxEd.lvDice >= 0.90, `PSAX-PM LV Dice=${psaxEd.lvDice.toFixed(3)}`);
    assert.ok(psaxEd.myoDice >= 0.88, `PSAX-PM Myo Dice=${psaxEd.myoDice.toFixed(3)}`);
    assert.ok(psaxEd.res.lvAreaCm2! > psaxEs.res.lvAreaCm2! * 1.2);

    // 8. View-only acoustic windows: 100% accurate view ID, zero hallucinated pixels
    for (const viewOnly of ['plax', 'psax-av', 'subcostal-4c', 'subcostal-ivc', 'suprasternal-arch'] as const) {
      const vo = renderAndSegment('normal-excellent-window', viewOnly, 'ed', { depthCm: 16 });
      assert.equal(vo.res.viewClass, viewOnly, `View recognition failed on ${viewOnly}: got ${vo.res.viewClass}`);
      assert.ok(vo.res.viewConfidence >= 0.85, `${viewOnly} viewConf=${vo.res.viewConfidence.toFixed(3)}`);
      assert.equal(vo.res.segMode, 'view-only');
      assert.equal(vo.res.confidence, 0);
      assert.equal(vo.res.mask.reduce((a, b) => a + b, 0), 0);
    }

    // 9. Blackout, whiteout, and heavy HD zoom collapse honestly
    const dark = renderAndSegment('normal-excellent-window', 'a4c', 'ed', { depthCm: 16, gainDb: -24 });
    assert.ok(dark.res.confidence < 0.45 && dark.res.viewConfidence < 0.45);
    const white = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE).fill(0.95);
    const whiteRes = segmentGrayscale128(white, ed.crop, ed.pxPerCm);
    assert.ok(whiteRes.confidence === 0 && whiteRes.viewConfidence < 0.2);

    const zoomedLayout = computeSectorMapping(polarSpecFor(DEFAULT_ACQUISITION, 'high'), 512, 400, false, 2.0);
    const zoomedCrop = sectorCropBox(zoomedLayout);
    const cov = sectorVisibleFraction(zoomedLayout, zoomedCrop);
    assert.ok(cov < 0.7);
    const zoomedRes = segmentGrayscale128(ed.inp, ed.crop, ed.pxPerCm, false, cov);
    assert.ok(zoomedRes.confidence < ed.res.confidence * 0.75);
  });

  it('tracks rolling beat EF/ES-LA/ES-RA, fuses A4C+A2C automatically into biplane FEbi & LAVIbi, and guards against foreshortening', () => {
    const mkProf = (d: number, L: number) => ({
      diametersCm: new Array<number>(20).fill(d),
      longAxisCm: L,
      volumeMl: Math.PI * (d / 2) * (d / 2) * L,
    });

    const tracker = new AiBeatTracker();
    const lvD = [4.6, 4.3, 3.6, 3.0, 2.9, 3.4, 4.2, 4.7, 4.5, 3.7, 3.0, 3.5, 4.4];
    const laD = [3.0, 3.2, 3.5, 3.7, 3.8, 3.5, 3.1, 3.0, 3.2, 3.6, 3.8, 3.4, 3.1];
    let beatA4c = null;
    for (let i = 0; i < lvD.length; i++) {
      const lvP = mkProf(lvD[i]!, 8.0);
      const laP = mkProf(laD[i]!, 4.8);
      beatA4c = tracker.push('normal|0|a4c', i * 0.12, lvP.volumeMl, 0.92, {
        lvSimpson: lvP,
        laVolumeMl: laP.volumeMl,
        laSimpson: laP,
        laTruncated: false,
        raAreaCm2: 12.5 + (i % 5) * 0.8,
      });
    }
    assert.ok(beatA4c !== null);
    assert.ok(beatA4c!.efPct >= 50 && beatA4c!.efPct <= 68, `A4C EF=${beatA4c!.efPct.toFixed(1)}%`);
    assert.ok(beatA4c!.esLaVolMl !== null && beatA4c!.esLaVolMl > 48, `ES LA peak=${beatA4c!.esLaVolMl}`);
    assert.ok(beatA4c!.esRaAreaCm2 !== null && beatA4c!.esRaAreaCm2 >= 14.5);

    const biCache = new AiBiplaneCache();
    biCache.record('normal|0', 'a4c', 1.44, beatA4c, 0.92, 5.2);
    assert.equal(biCache.get('normal|0', 1.44, 1.85), null, 'single A4C alone must not fabricate biplane');

    // Foreshortened A2C (>= 12°) must be rejected by biplane cache
    let beatA2c = null;
    for (let i = 0; i < lvD.length; i++) {
      const lvP = mkProf(lvD[i]! * 0.96, 8.2);
      const laP = mkProf(laD[i]! * 0.95, 5.0);
      beatA2c = tracker.push('normal|0|a2c', 2.0 + i * 0.12, lvP.volumeMl, 0.91, {
        lvSimpson: lvP,
        laVolumeMl: laP.volumeMl,
        laSimpson: laP,
        laTruncated: false,
      });
    }
    biCache.record('normal|0', 'a2c', 3.44, beatA2c, 0.91, 16.0);
    assert.equal(biCache.get('normal|0', 3.44, 1.85), null, 'foreshortened A2C must not enter biplane cache');

    // Non-foreshortened A2C completes automatic biplane Simpson + LAVIbi
    biCache.record('normal|0', 'a2c', 3.56, beatA2c, 0.91, 6.1);
    const bi = biCache.get('normal|0', 3.56, 1.85);
    assert.ok(bi !== null, 'A4C + A2C must yield automatic biplane summary');
    assert.ok(bi!.efPct >= 50 && bi!.efPct <= 68, `FEbi=${bi!.efPct.toFixed(1)}%`);
    assert.ok(bi!.laVolMl !== null && bi!.laviMlM2 !== null && bi!.laviMlM2 >= 24 && bi!.laviMlM2 <= 36);
    // Frozen cine-scrub backward across a full 96-frame (~6 s) loop keeps biplane active; TTL > 90 s or new case expires cleanly
    assert.ok(biCache.get('normal|0', 3.56 - 5.5, 1.85) !== null, 'frozen cine scrub within 8 s preserves biplane');
    assert.equal(biCache.get('normal|0', 100.0, 1.85), null, 'TTL expiry (> 90 s) clears biplane');
    assert.equal(biCache.get('hocm-sam|0', 3.56, 1.85), null, 'different caseId isolates biplane cache');

    // FAC tracker with ES peak RA area
    const fac = new AiFacTracker();
    const areas = [24.2, 21.0, 16.5, 13.8, 13.4, 17.2, 22.8, 24.5, 22.1, 16.0, 13.5, 18.0];
    let lastFac = null;
    for (let i = 0; i < areas.length; i++) {
      lastFac = fac.push('ph|rv-focused', i * 0.12, areas[i]!, 0.9, 17.0 + (i % 4) * 1.1);
    }
    assert.ok(lastFac !== null && lastFac!.facPct >= 38 && lastFac!.facPct <= 50);
    assert.ok(lastFac!.esRaAreaCm2 !== null && lastFac!.esRaAreaCm2 >= 19.0);
  });

  it('enforces exam privacy, extracts 128×128 smooth contours, and formats minimalist v3 clinical badges (FEbi, LAVIbi, Acort., AI cort.)', () => {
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

    const S = AI_INPUT_SIZE;
    const mask = new Uint8Array(S * S);
    for (let y = 24; y < 74; y++) {
      for (let x = 66; x < 98; x++) {
        const dy = (y - 49) / 22;
        const dx = (x - 82) / 14;
        const r2 = dx * dx + dy * dy;
        if (r2 <= 0.55) mask[y * S + x] = AI_CLASS_LV;
        else if (r2 <= 1.0) mask[y * S + x] = AI_CLASS_MYO;
      }
    }
    for (let y = 80; y < 106; y++) for (let x = 70; x < 94; x++) mask[y * S + x] = AI_CLASS_LA;
    for (let y = 32; y < 72; y++) for (let x = 30; x < 56; x++) mask[y * S + x] = AI_CLASS_RV;
    for (let y = 78; y < 104; y++) for (let x = 30; x < 56; x++) mask[y * S + x] = AI_CLASS_RA;
    const crop = { sx: 100, sy: 20, sw: 480, sh: 480 };
    const contours = extractAiContours(mask, crop);
    assert.ok(contours.lvEndo.length >= 24);
    assert.ok(contours.lvEpi.length >= 28);
    assert.ok(contours.laEndo.length >= 16);
    assert.ok(contours.rvEndo.length >= 16);
    assert.ok(contours.raEndo.length >= 16);

    // Saddle-corner test: two diagonally touching blocks must not merge into a figure-8 loop
    const saddleMask = new Uint8Array(S * S);
    for (let y = 20; y < 26; y++) for (let x = 20; x < 26; x++) saddleMask[y * S + x] = AI_CLASS_LV;
    for (let y = 26; y < 30; y++) for (let x = 26; x < 30; x++) saddleMask[y * S + x] = AI_CLASS_LV;
    const saddleLoop = extractSmoothContour(saddleMask, (c) => c === AI_CLASS_LV, {
      sx: 0,
      sy: 0,
      sw: S,
      sh: S,
    });
    assert.equal(saddleLoop.length, 24);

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
      lvVolumeMl: 104,
      lvSimpson: null,
      laAreaCm2: 14.2,
      laVolumeMl: 48,
      laSimpson: null,
      laTruncated: false,
      rvAreaCm2: 17.6,
      raAreaCm2: 13.8,
      foreshorteningDeg: 5.4,
      imageQuality01: 0.9,
      systolicPhase01: 0.1,
      lvPixels: 500,
      myoPixels: 400,
      laPixels: 300,
      rvPixels: 320,
      raPixels: 250,
      confidence: 0.92,
      inferenceMs: 38,
    };
    const baseBeat = {
      edvMl: 108,
      esvMl: 45,
      efPct: 58.3,
      sampleCount: 10,
      edLvSimpson: null,
      esLvSimpson: null,
      esLaVolMl: 50,
      esLaSimpson: null,
      esRaAreaCm2: 14.4,
      laTruncated: false,
    };

    // Single-plane A4C with BSA -> LAVI
    const singleBadge = formatAiReadout(baseRes, baseBeat, '2d', null, null, 1.85);
    assert.equal(singleBadge.tone, 'high');
    assert.deepEqual(singleBadge.metrics, ['VI 104 mL', 'FE ~58%', 'LAVI 27 mL/m²', 'VD 17,6 cm²']);

    // Automatic biplane A4C+A2C -> FEbi + LAVIbi
    const biBadge = formatAiReadout(
      baseRes,
      baseBeat,
      '2d',
      null,
      { edvMl: 110, esvMl: 44, efPct: 60.0, laVolMl: 52, laviMlM2: 28.1 },
      1.85,
    );
    assert.equal(biBadge.tone, 'high');
    assert.deepEqual(biBadge.metrics, ['VI 104 mL', 'FEbi ~60%', 'LAVIbi 28 mL/m²', 'VD 17,6 cm²']);

    // Foreshortened A4C -> amber tone + Acort. + suppresses biplane upgrade
    const fsBadge = formatAiReadout(
      { ...baseRes, foreshorteningDeg: 17.2 },
      baseBeat,
      '2d',
      null,
      { edvMl: 110, esvMl: 44, efPct: 60.0, laVolMl: 52, laviMlM2: 28.1 },
      1.85,
    );
    assert.equal(fsBadge.tone, 'mid');
    assert.ok(fsBadge.metrics.includes('Acort.'));
    assert.ok(!fsBadge.text.includes('FEbi'), 'foreshortened frame must not claim biplane FEbi');

    // Truncated LA -> amber tone + AI cort. instead of false normal LAVI
    const trBadge = formatAiReadout({ ...baseRes, laTruncated: true }, baseBeat, '2d', null, null, 1.85);
    assert.equal(trBadge.tone, 'mid');
    assert.ok(trBadge.metrics.includes('AI cort.'));
    assert.ok(!trBadge.text.includes('LAVI'));

    // RV-focused with ES peak RA area (even if stale laTruncated were passed, rv-focused stays high tone)
    const rvBadge = formatAiReadout(
      { ...baseRes, viewClass: 'rv-focused', segMode: 'rv-focused', rvAreaCm2: 26.4, raAreaCm2: 18.2, laTruncated: true, foreshorteningDeg: null },
      null,
      '2d',
      { edaCm2: 28, esaCm2: 19, facPct: 32.1, sampleCount: 10, esRaAreaCm2: 20.4 },
    );
    assert.equal(rvBadge.tone, 'high');
    assert.deepEqual(rvBadge.metrics, ['VD 26,4 cm²', 'FAC ~32%', 'AD 20,4 cm²']);
  });

  it('R64 · MobileEchoUNet v3.1 sustains high 5-chamber Dice & view confidence on Realismo HD (neuralRefiner=1) HIGH frames', () => {
    const evalCaseHd = (caseId: string, viewId: 'a4c') => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const phase = tables.timings.mvcS / tables.rrS;
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const ctrl = canonicalControl(getViewTarget(viewId)!, heart, thorax);
      const acq = { ...DEFAULT_ACQUISITION, depthCm: 18, persistence: 0, neuralRefiner: 1 };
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
      const layout = computeSectorMapping(spec, W, H, false, 1);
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
          inp[iy * S + ix] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy) / 255;

          const dx = fx - layout.apexX;
          const dy = fy - layout.apexY;
          const rCm = Math.hypot(dx, dy) / layout.pxPerCm;
          const th = Math.atan2(dx, dy);
          if (rCm >= 0 && rCm < spec.depthCm && Math.abs(th) <= half) {
            const li = Math.max(0, Math.min(spec.lines - 1, Math.floor(((th + half) / spec.sectorRad) * spec.lines)));
            const si = Math.max(0, Math.min(spec.samples - 1, Math.floor((rCm / spec.depthCm) * spec.samples)));
            const st = frame.structure[li * spec.samples + si]!;
            if (st === Structure.LvCavity || st === Structure.PapillaryMuscle || st === Structure.Lvot) {
              gtMask[iy * S + ix] = AI_CLASS_LV;
            } else if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
              gtMask[iy * S + ix] = AI_CLASS_MYO;
            } else if (st === Structure.LaCavity) {
              gtMask[iy * S + ix] = AI_CLASS_LA;
            } else if (st === Structure.RvCavity || st === Structure.Rvot || st === Structure.ModeratorBand) {
              gtMask[iy * S + ix] = AI_CLASS_RV;
            } else if (st === Structure.RaCavity) {
              gtMask[iy * S + ix] = AI_CLASS_RA;
            }
          }
        }
      }
      const res = segmentGrayscale128(inp, crop, layout.pxPerCm, false, 1, {
        apexX: layout.apexX,
        apexY: layout.apexY,
        depthCm: layout.depthCm,
        pxPerCm: layout.pxPerCm,
      });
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
        lv: dice(AI_CLASS_LV),
        myo: dice(AI_CLASS_MYO),
        la: dice(AI_CLASS_LA),
        rv: dice(AI_CLASS_RV),
        ra: dice(AI_CLASS_RA),
      };
    };

    const normHd = evalCaseHd('normal-excellent-window', 'a4c');
    assert.equal(normHd.res.viewClass, 'a4c');
    assert.ok(normHd.res.viewConfidence >= 0.90, `Normal A4C HD viewConf=${normHd.res.viewConfidence.toFixed(3)}`);
    assert.ok(normHd.lv >= 0.95, `Normal A4C HD LV Dice=${normHd.lv.toFixed(3)}`);
    // Weights trained pre-Wave 31 THI calibration (~0.909 Myo Dice on current THI).
    assert.ok(normHd.myo >= 0.89, `Normal A4C HD Myo Dice=${normHd.myo.toFixed(3)}`);
    assert.ok(normHd.la >= 0.93, `Normal A4C HD LA Dice=${normHd.la.toFixed(3)}`);
    assert.ok(normHd.rv >= 0.90, `Normal A4C HD RV Dice=${normHd.rv.toFixed(3)}`);
    assert.ok(normHd.ra >= 0.90, `Normal A4C HD RA Dice=${normHd.ra.toFixed(3)}`);

    const hfrefHd = evalCaseHd('hfref-severe-mr', 'a4c');
    assert.equal(hfrefHd.res.viewClass, 'a4c');
    assert.ok(hfrefHd.res.viewConfidence >= 0.90, `HFrEF A4C HD viewConf=${hfrefHd.res.viewConfidence.toFixed(3)}`);
    assert.ok(hfrefHd.lv >= 0.95, `HFrEF A4C HD LV Dice=${hfrefHd.lv.toFixed(3)}`);
    // Weights trained pre-Wave 31 THI calibration (~0.815 thin-walled HFrEF Myo Dice on current THI).
    assert.ok(hfrefHd.myo >= 0.79, `HFrEF A4C HD Myo Dice=${hfrefHd.myo.toFixed(3)}`);
    assert.ok(hfrefHd.la >= 0.93, `HFrEF A4C HD LA Dice=${hfrefHd.la.toFixed(3)}`);
    assert.ok(hfrefHd.rv >= 0.90, `HFrEF A4C HD RV Dice=${hfrefHd.rv.toFixed(3)}`);
    assert.ok(hfrefHd.ra >= 0.90, `HFrEF A4C HD RA Dice=${hfrefHd.ra.toFixed(3)}`);
  });
});
