import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { loadCaseById } from '@/cases';
import { useSimStore } from '@/app/store';
import { buildInput } from '@/app/useSimulation';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { buildLineKernels } from '@/simulator/renderer/acoustic/psf';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { DopplerTab } from '@/ui/console/DopplerTab';
import { beamMarks } from '@/ui/cutMap';
import { AUTO_MEASURE_SPECS, measuresAcquiredImage } from '@/ui/display/autoMeasureOrchestrator';
import { stripHeaderText } from '@/ui/display/overlayDraw';
import { ImageQuickBarView } from '@/ui/ImageQuickBar';
import { reviewExportInput } from '@/ui/ReviewPanel';
import { simInputKey, stripAcquisitionKey } from './acquisitionKeys';
import {
  ammAngleFromDrag,
  ammEndpointsPx,
  DEFAULT_ANATOMICAL_MMODE,
  hitTestAmmHandle,
  pixelToSectorCm,
  resolveAnatomicalMmodeSegment,
  sectorCmToPixel,
  type AnatomicalMmodeLine,
} from './anatomicalMmode';
import { baseInput } from './baseInput';
import { columnSource, MmodeLineCache, mmodeLineSamples } from './mmodeStrip';
import type { SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';

describe('R26 G4 #10 — M-mode & CMM visual artifact fixes', () => {
  it('caps near-field lateralCells in buildLineKernels to <= 6.0 cells/cm at r=1..2 cm', () => {
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const lk = buildLineKernels(spec, S, acq.frequencyMHz, acq.harmonics);
    const dr = acq.depthCm / S;
    for (const rCm of [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 6.0, 9.0, 12.0]) {
      const si = Math.min(S - 1, Math.floor(rCm / dr));
      assert.ok(
        lk.lateralCells[si]! > 1.5 && lk.lateralCells[si]! <= 6.0,
        `lateralCells at r=${rCm} cm should be in (1.5, 6.0], got ${lk.lateralCells[si]!.toFixed(2)}`,
      );
    }
  });

  it('prevents columnSource single-bin R-wave freeze while keeping smooth same-version bracketing', () => {
    const cache = new MmodeLineCache();
    cache.reset('k', 256);
    const v1a = { amp: new Float32Array([100]), velocity: null };
    const v1b = { amp: new Float32Array([140]), velocity: null };
    const v2a = { amp: new Float32Array([200]), velocity: null };
    const v2b = { amp: new Float32Array([240]), velocity: null };
    for (let b = 0; b < 256; b++) cache.set(b, b % 2 === 0 ? v1a : v1b, 1);

    // Brand-new R-wave (version 2) with ONLY 1 traced bin at bin 0: must fall back smoothly to V1 bracket (no freeze!)
    cache.set(0, v2a, 2);
    const srcSingle = columnSource(cache, 0.5 / 256, 64, 2);
    assert.ok(srcSingle);
    assert.notEqual(srcSingle.lo, v2a, 'single new-version bin must not freeze to {lo:v2, hi:v2, t:0}');
    assert.notEqual(srcSingle.hi, v2a, 'fallback must not mix V1 and V2');
    assert.ok(srcSingle.t > 0 && srcSingle.t < 1, `expected smooth interpolation t in (0,1), got ${srcSingle.t}`);

    // Once a second V2 bin brackets phase (even 12 bins away), columnSource smoothly interpolates in V2
    cache.set(12, v2b, 2);
    const srcBracket = columnSource(cache, 3.5 / 256, 64, 2);
    assert.ok(srcBracket);
    assert.equal(srcBracket.lo, v2a);
    assert.equal(srcBracket.hi, v2b);
    assert.equal(srcBracket.span, 12);
    assert.ok(Math.abs(srcBracket.t - 3.5 / 12) < 1e-6);
  });

  it('keeps PLAX RvWall systolic fixedMAD < 12 grey and removes Lung/RvCavity static barcode streaks', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const plax = canonicalControl(getViewTarget('plax'), heart, thorax);
    const core = new SimulatorCore(
      c,
      baseInput({ probe: plax, modality: 'm-mode', quality: 'medium', display: { width: 420, height: 320 } }),
      { fetchAsset: () => new Promise(() => {}) },
    );
    try {
      for (let i = 0; i < 85; i++) core.step(1 / 30);
      const mm = core.mmodeStrip!;
      assert.ok(mm && mm.head >= 200);
      const beam = beamFrameFromPose(poseFromControl(thorax, plax), 1);
      const spec = polarSpecFor({ ...DEFAULT_ACQUISITION, persistence: 0 }, 'medium');
      const renderer = new ProceduralSliceRenderer();
      const S = mm.samples;
      const cols = mm.cols;
      const nCols = Math.min(mm.head, cols);
      const stByCol: Uint8Array[] = [];
      for (let col = 0; col < nCols; col++) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, mm.phase[col]!));
        const sc = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) };
        const amp = new Float32Array(S),
          st = new Uint8Array(S),
          tr = new Float32Array(S),
          ti = new Uint8Array(S);
        renderer.renderMmodeLine(sc, beam, spec, S, 0, col, amp, st, tr, ti);
        stByCol.push(st);
      }

      const measure = (stId: number) => {
        let sysMad = 0,
          sysN = 0;
        const rowMeans: number[] = [];
        const rowStds: number[] = [];
        for (let si = 0; si < S; si++) {
          let cnt = 0,
            sum = 0;
          for (let col = 0; col < nCols; col++) {
            if (stByCol[col]![si] === stId) {
              sum += mm.grey[si * cols + col]!;
              cnt++;
            }
          }
          if (cnt >= nCols * 0.6) {
            const mean = sum / cnt;
            let v = 0;
            for (let col = 0; col < nCols; col++) {
              if (stByCol[col]![si] === stId) {
                const d = mm.grey[si * cols + col]! - mean;
                v += d * d;
              }
            }
            rowMeans.push(mean);
            rowStds.push(Math.sqrt(v / cnt));
          }
          for (let col = 1; col < nCols; col++) {
            if (stByCol[col]![si] === stId && stByCol[col - 1]![si] === stId) {
              const ph = mm.phase[col]!;
              if (ph >= 0.05 && ph <= 0.35) {
                sysMad += Math.abs(mm.grey[si * cols + col]! - mm.grey[si * cols + col - 1]!);
                sysN++;
              }
            }
          }
        }
        const meanRow = rowMeans.reduce((a, b) => a + b, 0) / Math.max(1, rowMeans.length);
        const stdRow = Math.sqrt(
          rowMeans.reduce((a, b) => a + (b - meanRow) ** 2, 0) / Math.max(1, rowMeans.length),
        );
        const meanTemp = rowStds.reduce((a, b) => a + b, 0) / Math.max(1, rowStds.length);
        return {
          sysMad: sysMad / Math.max(1, sysN),
          barcodeRatio: meanTemp > 1e-6 ? stdRow / meanTemp : 0,
        };
      };

      const rvWall = measure(Structure.RvWall);
      const rvCav = measure(Structure.RvCavity);
      const lung = measure(Structure.Lung);
      assert.ok(rvWall.sysMad < 12, `RvWall systolic MAD ${rvWall.sysMad.toFixed(2)} must be < 12 grey`);
      assert.ok(rvCav.barcodeRatio < 0.85, `RvCavity barcodeRatio ${rvCav.barcodeRatio.toFixed(2)} must be < 0.85`);
      assert.ok(lung.barcodeRatio < 1.15, `Lung barcodeRatio ${lung.barcodeRatio.toFixed(2)} must be < 1.15`);
    } finally {
      core.dispose();
    }
  });

  it('eliminates -12 dB closed mitral valve specular tent dropouts in A4C systole', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const a4cBeam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)),
      1,
    );
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const renderer = new ProceduralSliceRenderer();
    for (const deg of [0, 3, 5]) {
      const th = (deg * Math.PI) / 180;
      const peaks: number[] = [];
      for (let k = 0; k < 24; k++) {
        const ph = 0.06 + (k / 24) * 0.28;
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        const sc = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
        const a = new Float32Array(S),
          s = new Uint8Array(S),
          t = new Float32Array(S),
          ti = new Uint8Array(S);
        renderer.renderMmodeLine(sc, a4cBeam, spec, S, th, k, a, s, t, ti);
        let pk = 0;
        for (let si = 0; si < S; si++) {
          if (s[si] === Structure.MitralAnterior || s[si] === Structure.MitralPosterior) {
            if (a[si]! > pk) pk = a[si]!;
          }
        }
        if (pk > 0) peaks.push(pk);
      }
      assert.ok(peaks.length >= 15);
      const dropDb = 20 * Math.log10((Math.min(...peaks) + 1e-7) / (Math.max(...peaks) + 1e-7));
      assert.ok(
        dropDb > -8.5,
        `A4C theta=${deg}° closed MV dropout ${dropDb.toFixed(2)} dB must be > -8.5 dB (was -13..-20 dB)`,
      );
    }
  });
});

describe('R26 G4 #11 — Adjustable Anatomical M-Mode (AMM) geometry, physics, calibration & UI', () => {
  it('clips AMM segment cleanly inside sector cone, preserves top->bottom / left->right order and span >= 2 cm', () => {
    const cases: Array<{ line: AnatomicalMmodeLine; depthCm: number; sectorDeg: number }> = [
      { line: { enabled: true, xCm: 0, yCm: 7.5, angleDeg: 0, lengthCm: 12 }, depthCm: 16, sectorDeg: 80 },
      { line: { enabled: true, xCm: 0, yCm: 7.5, angleDeg: 90, lengthCm: 18 }, depthCm: 16, sectorDeg: 80 },
      { line: { enabled: true, xCm: 0, yCm: 7.5, angleDeg: -90, lengthCm: 18 }, depthCm: 16, sectorDeg: 80 },
      { line: { enabled: true, xCm: 20, yCm: 0.2, angleDeg: 45, lengthCm: 14 }, depthCm: 16, sectorDeg: 80 },
      { line: { enabled: true, xCm: -12, yCm: 25, angleDeg: -35, lengthCm: 10 }, depthCm: 16, sectorDeg: 80 },
      { line: { enabled: true, xCm: 0, yCm: 1.5, angleDeg: 90, lengthCm: 6 }, depthCm: 6, sectorDeg: 30 },
    ];
    for (const { line, depthCm, sectorDeg } of cases) {
      const sectorRad = (sectorDeg * Math.PI) / 180;
      const half = sectorRad / 2;
      const res = resolveAnatomicalMmodeSegment(line, depthCm, sectorRad);
      assert.ok(res.spanCm >= 2.0 - 1e-5, `spanCm=${res.spanCm} must be >= 2.0 cm`);
      assert.ok(res.center.yCm >= 1.5 - 1e-5, `pivot y=${res.center.yCm} must be >= 1.5 cm`);
      assert.ok(
        Math.hypot(res.center.xCm, res.center.yCm) <= depthCm - 1.0 + 1e-5,
        `pivot r must be <= depthCm - 1`,
      );
      assert.ok(
        Math.abs(Math.atan2(res.center.xCm, res.center.yCm)) <= half * 0.92 + 1e-4,
        `pivot theta must be <= 0.92*half`,
      );
      for (const pt of [res.p0, res.p1]) {
        const r = Math.hypot(pt.xCm, pt.yCm);
        const th = Math.atan2(pt.xCm, pt.yCm);
        assert.ok(r >= 0.3 - 1e-4 && r <= depthCm + 1e-4, `endpoint r=${r} out of [0.3, ${depthCm}]`);
        assert.ok(Math.abs(th) <= half + 1e-4, `endpoint theta=${th} out of ±${half}`);
      }
      if (Math.abs(line.angleDeg) >= 89.9) {
        assert.ok(res.p0.xCm < res.p1.xCm, '±90° must run left -> right');
      } else {
        assert.ok(res.p0.yCm < res.p1.yCm, 'non-horizontal line must have p0 strictly shallower than p1');
      }
    }
  });

  it('respects invertLR and zoom in ammEndpointsPx, pixelToSectorCm, hitTestAmmHandle, and ammAngleFromDrag', () => {
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const line: AnatomicalMmodeLine = { enabled: true, xCm: 1.5, yCm: 8, angleDeg: 30, lengthCm: 8 };
    for (const invertLR of [false, true]) {
      for (const zoom of [1, 2]) {
        const m = computeSectorMapping(spec, 640, 320, invertLR, zoom);
        const { p0, p1, center } = ammEndpointsPx(m, line);
        // Round-trip cm <-> px
        const back = pixelToSectorCm(m, center.x, center.y);
        assert.ok(Math.hypot(back.xCm - line.xCm, back.yCm - line.yCm) < 1e-6);
        // Hit tests
        assert.equal(hitTestAmmHandle(p0, m, line), 'p0');
        assert.equal(hitTestAmmHandle(p1, m, line), 'p1');
        assert.equal(hitTestAmmHandle(center, m, line), 'center');
        assert.equal(
          hitTestAmmHandle({ x: (p0.x + center.x) / 2, y: (p0.y + center.y) / 2 }, m, line),
          'body',
        );
        assert.equal(hitTestAmmHandle({ x: 2, y: 2 }, m, line), null);
        // Dragging p1 onto its own pixel recovers exact +30° regardless of invertLR/zoom
        const dragCm = pixelToSectorCm(m, p1.x, p1.y);
        assert.ok(Math.abs(ammAngleFromDrag({ xCm: line.xCm, yCm: line.yCm }, dragCm, 'p1') - 30) <= 0.5);
        const dragP0 = pixelToSectorCm(m, p0.x, p0.y);
        assert.ok(Math.abs(ammAngleFromDrag({ xCm: line.xCm, yCm: line.yCm }, dragP0, 'p0') - 30) <= 0.5);
      }
    }
    // Mirroring invertLR mirrors x symmetrically around apexX
    const m0 = computeSectorMapping(spec, 640, 320, false, 1);
    const m1 = computeSectorMapping(spec, 640, 320, true, 1);
    const e0 = ammEndpointsPx(m0, line);
    const e1 = ammEndpointsPx(m1, line);
    assert.ok(Math.abs(e1.p0.x - (2 * m0.apexX - e0.p0.x)) < 1e-6);
    assert.ok(Math.abs(e1.p1.x - (2 * m0.apexX - e0.p1.x)) < 1e-6);
    assert.equal(e1.p0.y, e0.p0.y);
  });

  it('propagates real 2D polar shadowing bilinearly along rotated AMM lines at O(1) cost', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)),
      1,
    );
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'medium');
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.05));
    const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
    const renderer = new ProceduralSliceRenderer();

    // Build two 2D polar frames: one clear, one with a costal shadow wedge across theta ∈ [-0.15, +0.15]
    const clearFrame = allocPolarFrame(spec);
    clearFrame.transmission.fill(0.55);
    const shadowFrame = allocPolarFrame(spec);
    shadowFrame.transmission.fill(0.55);
    for (let li = 0; li < spec.lines; li++) {
      const th = -spec.sectorRad / 2 + ((li + 0.5) / spec.lines) * spec.sectorRad;
      if (Math.abs(th) <= 0.15) {
        shadowFrame.transmission.fill(0.01, li * spec.samples, (li + 1) * spec.samples);
      }
    }

    const p0 = { xCm: -3.5, yCm: 6.5 };
    const p1 = { xCm: 3.5, yCm: 6.5 };
    const S = mmodeLineSamples(7.0);
    const ampClear = new Float32Array(S);
    const ampShadow = new Float32Array(S);
    const st = new Uint8Array(S),
      trClear = new Float32Array(S),
      trShadow = new Float32Array(S),
      ti = new Uint8Array(S);
    renderer.renderAnatomicalMmodeLine(scene, beam, spec, S, p0, p1, 0, clearFrame, ampClear, st, trClear, ti);
    renderer.renderAnatomicalMmodeLine(scene, beam, spec, S, p0, p1, 0, shadowFrame, ampShadow, st, trShadow, ti);

    // Inside central shadow wedge (around midpoint S/2): transmission and amplitude must drop sharply
    let sumClearMid = 0,
      sumShadowMid = 0,
      sumClearEdge = 0,
      sumShadowEdge = 0;
    for (let si = Math.floor(S * 0.42); si < Math.floor(S * 0.58); si++) {
      sumClearMid += ampClear[si]!;
      sumShadowMid += ampShadow[si]!;
      assert.ok(trShadow[si]! < 0.02, `expected shadowed transmission < 0.02 at si=${si}, got ${trShadow[si]}`);
    }
    for (let si = 10; si < Math.floor(S * 0.18); si++) {
      sumClearEdge += ampClear[si]!;
      sumShadowEdge += ampShadow[si]!;
    }
    assert.ok(
      sumShadowMid < sumClearMid * 0.12,
      `shadowed AMM center must drop > 18 dB: shadow=${sumShadowMid.toFixed(4)} vs clear=${sumClearMid.toFixed(4)}`,
    );
    assert.ok(
      Math.abs(sumShadowEdge - sumClearEdge) / Math.max(1e-6, sumClearEdge) < 0.05,
      'unshadowed AMM flanks must remain unaffected',
    );
  });

  it('calibrates SimulatorCore AMM strip to exact spanCm, sets anatomical metadata, and preserves it on Freeze', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const plax = canonicalControl(getViewTarget('plax'), heart, thorax);
    const amm: AnatomicalMmodeLine = { enabled: true, xCm: 0.4, yCm: 7.5, angleDeg: 28, lengthCm: 10 };
    const inp = baseInput({
      probe: plax,
      modality: 'm-mode',
      anatomicalMmode: amm,
      quality: 'low',
      display: { width: 240, height: 260 },
    });
    const core = new SimulatorCore(c, inp, { fetchAsset: () => new Promise(() => {}) });
    try {
      let out: SimOutput | null = null;
      for (let i = 0; i < 12; i++) out = core.step(1 / 30) ?? out;
      assert.ok(out && out.strip.kind === 'm-mode');
      const expected = resolveAnatomicalMmodeSegment(
        amm,
        inp.settings.depthCm,
        (inp.settings.sectorDeg * Math.PI) / 180,
      );
      assert.equal(out.strip.topValue, 0);
      assert.ok(
        Math.abs(out.strip.bottomValue - expected.spanCm) < 1e-4,
        `strip bottomValue ${out.strip.bottomValue} must equal exact spanCm ${expected.spanCm}`,
      );
      assert.equal(out.strip.anatomical, true);
      assert.equal(out.strip.anatomicalAngleDeg, 28);
      assert.equal(stripHeaderText(out.strip, 'm-mode'), 'AMM  50 mm/s  +28°');
      assert.equal(out.acquisition?.anatomicalMmode?.enabled, true);
      assert.equal(out.acquisition?.anatomicalMmode?.angleDeg, 28);

      const mm = core.mmodeStrip!;
      assert.equal(mm.samples, mmodeLineSamples(expected.spanCm));
      let nonZero = 0;
      for (let i = 0; i < mm.grey.length; i++) if (mm.grey[i]! > 5) nonZero++;
      assert.ok(nonZero > 100, 'AMM strip must render cardiac echo pixels');

      // Freeze preserves AMM metadata on strip & acquisition
      core.setInput({ ...inp, frozen: true });
      const frozenOut = core.step(1 / 30);
      assert.ok(frozenOut && frozenOut.frozen);
      assert.equal(frozenOut.strip.anatomical, true);
      assert.equal(frozenOut.strip.anatomicalAngleDeg, 28);
      assert.ok(Math.abs(frozenOut.strip.bottomValue - expected.spanCm) < 1e-4);
      assert.equal(frozenOut.acquisition?.anatomicalMmode?.enabled, true);

      // Disabling AMM resets back to full depth radial M-mode without anatomical flag
      core.setInput({ ...inp, frozen: false, anatomicalMmode: { ...amm, enabled: false } });
      let stdOut: SimOutput | null = null;
      for (let i = 0; i < 8; i++) stdOut = core.step(1 / 30) ?? stdOut;
      assert.ok(stdOut && stdOut.strip.kind === 'm-mode');
      assert.equal(stdOut.strip.bottomValue, inp.settings.depthCm);
      assert.equal(stdOut.strip.anatomical, undefined);
      assert.equal(stripHeaderText(stdOut.strip, 'm-mode'), 'M  50 mm/s');
    } finally {
      core.dispose();
    }
  });

  it('wires store, simInputKey, stripAcquisitionKey, QuickBar, DopplerTab, CutMap, Review, and TAPSE guard cleanly', () => {
    // 1. Header formatting keeps standard M & CMM bit-identical and formats AMM angles
    assert.equal(stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 50 }, 'm-mode'), 'M  50 mm/s');
    assert.equal(stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 50 }, 'cmm'), 'CMM  50 mm/s');
    assert.equal(
      stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 50, anatomical: true, anatomicalAngleDeg: 28 }, 'm-mode'),
      'AMM  50 mm/s  +28°',
    );
    assert.equal(
      stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 100, anatomical: true, anatomicalAngleDeg: -15 }, 'm-mode'),
      'AMM  100 mm/s  -15°',
    );
    assert.equal(
      stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 25, anatomical: true, anatomicalAngleDeg: 0 }, 'm-mode'),
      'AMM  25 mm/s  0°',
    );

    // 2. simInputKey and stripAcquisitionKey detect AMM changes
    const a = baseInput({ modality: 'm-mode' });
    const b = baseInput({
      modality: 'm-mode',
      anatomicalMmode: { ...DEFAULT_ANATOMICAL_MMODE, enabled: true, angleDeg: 25 },
    });
    assert.notEqual(simInputKey(a), simInputKey(b));
    assert.notEqual(stripAcquisitionKey(a), stripAcquisitionKey(b));

    // 3. CutMap draws clipped AMM line respecting invertLR
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    for (const invertLR of [false, true]) {
      const map = computeSectorMapping(spec, 295, 215, invertLR);
      const ammLine: AnatomicalMmodeLine = { enabled: true, xCm: 1.2, yCm: 7.5, angleDeg: 40, lengthCm: 10 };
      const marks = beamMarks(map, {
        modality: 'm-mode',
        cursorThetaRad: 0,
        gateDepthCm: 9,
        spectral: a.spectral,
        color: a.color,
        anatomicalMmode: ammLine,
      });
      const expectedPx = ammEndpointsPx(map, ammLine);
      assert.ok(marks.line);
      assert.equal(marks.line.kind, 'm-mode');
      assert.ok(Math.hypot(marks.line.x0 - expectedPx.p0.x, marks.line.y0 - expectedPx.p0.y) < 1e-6);
      assert.ok(Math.hypot(marks.line.x1 - expectedPx.p1.x, marks.line.y1 - expectedPx.p1.y) < 1e-6);
    }

    // 4. measuresAcquiredImage refuses to reuse a frozen AMM strip as radial TAPSE
    const frozenAmmHud = {
      view: { bestViewId: 'rv-focused', score: 92 },
      gate: { thetaRad: 0, depthCm: 9, structure: 0, tissue: 0, flowPresent: false, flowAngleDeg: null, lineStructures: [] },
      acquisition: {
        modality: 'm-mode' as const,
        probe: a.probe,
        patient: a.patient,
        settings: a.settings,
        color: a.color,
        spectral: a.spectral,
        cursorThetaRad: 0,
        gateDepthCm: 9,
        anatomicalMmode: { ...DEFAULT_ANATOMICAL_MMODE, enabled: true, angleDeg: 25 },
        modelVersion: 1,
        tablesVersion: 1,
        phaseMarks: { ejectionStart: 0.1, ejectionEnd: 0.35, endSystole: 0.35, mitralOpen: 0.42, eEnd: 0.72, aStart: 0.82, aEnd: 0.96, hasAWave: true },
        stripAcquisitionId: 1,
        colorTimeS: null,
      },
    };
    assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS.tapse, frozenAmmHud as unknown as SimOutput, true), false);

    // 5. Store actions, frozen lock, freshSession reset, buildInput, reviewExportInput, QuickBar & DopplerTab markup
    const saved = useSimStore.getState();
    try {
      useSimStore.setState({ ...saved, mode: 'sandbox', examFinished: false, frozen: false, modality: 'm-mode' });
      useSimStore.getState().setAnatomicalMmode({ enabled: true, angleDeg: 35, xCm: 1.4, yCm: 8.2, lengthCm: 10 });
      assert.equal(useSimStore.getState().anatomicalMmode.enabled, true);
      assert.equal(useSimStore.getState().anatomicalMmode.angleDeg, 35);
      assert.equal(buildInput({ width: 400, height: 300 }).anatomicalMmode?.angleDeg, 35);

      // QuickBar shows Anatómico + Áng. stepper in M-mode with AMM on
      const qbHtml = renderToStaticMarkup(createElement(ImageQuickBarView, { s: useSimStore.getState() }));
      assert.match(qbHtml, />Anatómico</);
      assert.match(qbHtml, /aria-label="Rotar AMM −5°"/);
      assert.match(qbHtml, /aria-label="Rotar AMM \+5°"/);

      // DopplerTab shows Segmented + 4 AMM sliders + Centrar (and disables all when frozen)
      const initial = useSimStore.getInitialState();
      const origInit = {
        modality: initial.modality,
        frozen: initial.frozen,
        anatomicalMmode: initial.anatomicalMmode,
      };
      try {
        Object.assign(initial, {
          modality: 'm-mode',
          frozen: false,
          anatomicalMmode: useSimStore.getState().anatomicalMmode,
        });
        const dtLive = renderToStaticMarkup(createElement(DopplerTab));
        assert.match(dtLive, /aria-label="Tipo de cursor Modo M"/);
        assert.match(dtLive, />Anatómico \(AMM\)</);
        assert.match(dtLive, /aria-label="Ángulo"/);
        assert.match(dtLive, /aria-label="Posición lateral"/);
        assert.match(dtLive, /aria-label="Profundidad"/);
        assert.match(dtLive, /aria-label="Longitud"/);
        assert.match(dtLive, />Centrar</);

        Object.assign(initial, { frozen: true });
        const dtFrozen = renderToStaticMarkup(createElement(DopplerTab));
        assert.match(dtFrozen, /<button[^>]*disabled=""[^>]*>Centrar<\/button>/);
      } finally {
        Object.assign(initial, origInit);
      }

      // Centrar resets geometry while keeping AMM enabled
      useSimStore.getState().resetAnatomicalMmode();
      assert.equal(useSimStore.getState().anatomicalMmode.enabled, true);
      assert.equal(useSimStore.getState().anatomicalMmode.angleDeg, 0);
      assert.equal(useSimStore.getState().anatomicalMmode.xCm, 0);

      // Frozen blocks setAnatomicalMmode & resetAnatomicalMmode
      useSimStore.getState().setAnatomicalMmode({ angleDeg: 22 });
      useSimStore.getState().toggleFreeze();
      useSimStore.getState().setAnatomicalMmode({ angleDeg: -45, enabled: false });
      assert.equal(useSimStore.getState().anatomicalMmode.angleDeg, 22);
      assert.equal(useSimStore.getState().anatomicalMmode.enabled, true);

      // reviewExportInput preserves frozen acquired AMM
      const exported = reviewExportInput(
        buildInput({ width: 400, height: 300 }),
        {
          frozen: true,
          acquisition: { ...frozenAmmHud.acquisition },
        } as unknown as SimOutput,
      );
      assert.equal(exported.anatomicalMmode?.enabled, true);
      assert.equal(exported.anatomicalMmode?.angleDeg, 25);

      // Fresh session (loadCase) resets AMM to disabled default
      useSimStore.getState().loadCase('normal-excellent-window');
      assert.deepEqual(useSimStore.getState().anatomicalMmode, DEFAULT_ANATOMICAL_MMODE);
    } finally {
      useSimStore.setState(saved, true);
    }
  });
});
