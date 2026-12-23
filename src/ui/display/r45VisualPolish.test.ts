import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { useHudStore, useSimStore } from '@/app/store';
import { pwCursorForView } from '@/app/store/acquisitionSlice';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import type { Measurement } from '@/simulator/measurements/types';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { ImageHud } from '@/ui/ImageHud';
import { activeFrozenPhaseGroup } from '@/ui/ChamberPhaseBar';
import { depthRuler, labelObstacles, labelsClearOf, type MapSegment } from '@/ui/cutMap';
import { drawGrayscaleBar } from './grayscaleBar';
import { computeColorBarGeometry, drawColorBar } from './colorBarOverlay';
import { drawOverlay } from './overlayDraw';

function staged<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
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

interface TextOp {
  op: 'strokeText' | 'fillText';
  text: string;
  x: number;
  y: number;
  strokeStyle: string;
  fillStyle: string;
  lineWidth: number;
  lineJoin: string;
}

interface CtxSnapshot {
  font: string;
  textAlign: string;
  textBaseline: string;
  fillStyle: string;
  strokeStyle: string;
  lineWidth: number;
  lineJoin: string;
  globalAlpha: number;
}

function makeMockCanvas(W = 865, H = 685) {
  const textOps: TextOp[] = [];
  const strokeRects: { x: number; y: number; w: number; h: number; strokeStyle: string; lineWidth: number }[] = [];
  const stack: CtxSnapshot[] = [];
  const ctx: Record<string, unknown> = {
    font: '12px monospace',
    textAlign: 'left',
    textBaseline: 'middle',
    fillStyle: '#fff',
    strokeStyle: '#fff',
    lineWidth: 1,
    lineJoin: 'miter',
    globalAlpha: 1,
    canvas: null as unknown,
    save() {
      stack.push({
        font: String(ctx.font),
        textAlign: String(ctx.textAlign),
        textBaseline: String(ctx.textBaseline),
        fillStyle: String(ctx.fillStyle),
        strokeStyle: String(ctx.strokeStyle),
        lineWidth: Number(ctx.lineWidth),
        lineJoin: String(ctx.lineJoin),
        globalAlpha: Number(ctx.globalAlpha),
      });
    },
    restore() {
      const top = stack.pop();
      if (top) Object.assign(ctx, top);
    },
    setTransform() {},
    clearRect() {},
    fillRect() {},
    strokeRect(x: number, y: number, w: number, h: number) {
      strokeRects.push({
        x,
        y,
        w,
        h,
        strokeStyle: String(ctx.strokeStyle),
        lineWidth: Number(ctx.lineWidth),
      });
    },
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arc() {},
    quadraticCurveTo() {},
    rect() {},
    clip() {},
    stroke() {},
    fill() {},
    setLineDash() {},
    measureText(text: string) {
      return { width: text.length * 7.2 };
    },
    strokeText(text: string, x: number, y: number) {
      textOps.push({
        op: 'strokeText',
        text,
        x,
        y,
        strokeStyle: String(ctx.strokeStyle),
        fillStyle: String(ctx.fillStyle),
        lineWidth: Number(ctx.lineWidth),
        lineJoin: String(ctx.lineJoin),
      });
    },
    fillText(text: string, x: number, y: number) {
      textOps.push({
        op: 'fillText',
        text,
        x,
        y,
        strokeStyle: String(ctx.strokeStyle),
        fillStyle: String(ctx.fillStyle),
        lineWidth: Number(ctx.lineWidth),
        lineJoin: String(ctx.lineJoin),
      });
    },
  };
  const canvas = {
    width: W,
    height: H,
    parentElement: null,
    getContext: () => ctx,
  };
  ctx.canvas = canvas;
  return {
    canvas: canvas as unknown as HTMLCanvasElement,
    ctx: ctx as unknown as CanvasRenderingContext2D,
    textOps,
    strokeRects,
    stack,
  };
}

function assertDarkHaloBeforeFill(textOps: TextOp[], label: string, context: string): void {
  const strokeIdx = textOps.findIndex(
    (t) =>
      t.op === 'strokeText' &&
      t.text === label &&
      /rgba?\(\s*0\s*,\s*0\s*,\s*0/.test(t.strokeStyle) &&
      t.lineWidth >= 2.5 &&
      t.lineJoin === 'round',
  );
  const fillIdx = textOps.findIndex((t, i) => i > strokeIdx && t.op === 'fillText' && t.text === label);
  assert.ok(
    strokeIdx >= 0 && fillIdx > strokeIdx,
    `${context}: "${label}" must stroke dark round halo (lineWidth >= 2.5) before fillText`,
  );
}

describe('R45-V1: Bottom-left frozen bars clear live .hud-br width via --hud-br-w & concise VCI stops', () => {
  it('publishes --hud-br-w via ResizeObserver, zeroes when HUD is hidden, cleans up on unmount, and uses concise VCI stops', () => {
    const hudSrc = readFileSync(path.resolve(import.meta.dirname, '../ImageHud.tsx'), 'utf8');
    assert.match(hudSrc, /host\.style\.setProperty\('--hud-br-w', `\$\{bottomRight\?\.offsetWidth \?\? 0\}px`\)/);
    assert.match(hudSrc, /if \(bottomRight\) observer\?\.observe\(bottomRight\)/);
    assert.match(hudSrc, /\[show, minimal, strip, showBottomView\]/);
    assert.match(hudSrc, /host\.style\.setProperty\('--hud-br-w', '0px'\)/);
    assert.match(hudSrc, /host\.style\.removeProperty\(name\)/);

    const sector = { apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, width: 400, height: 360, invertLR: false };
    const acq = { caseId: 'pulmonary-hypertension-rv', sessionEpoch: 1, anatomy: 'analytic', modality: '2d' } as unknown as FrameAcquisition;
    const mk = (id: 'ivc-diameter' | 'ivc-diameter-inspiration', frameId: number, value: number): Measurement => ({
      id,
      kind: 'linear',
      measurementId: id,
      label: id,
      value,
      units: 'cm',
      modality: '2d',
      sourceViewId: 'subcostal-ivc',
      viewScore: 90,
      frameId,
      phase: 0.1,
      timeS: 3.0,
      beatIndex: 4,
      geometry: [{ x: 180, y: 120 }, { x: 220, y: 120 }],
      captureSector: sector,
      acquisition: acq,
      imageQualityScore: 90,
      userAssisted: true,
      referenceGuidelineIds: [],
      createdAt: '2026-12-17T00:00:00Z',
    });
    const hud = {
      frameId: 90,
      timeS: 3.0,
      phase: 0.1,
      rrS: 0.85,
      beatIndex: 4,
      frozen: true,
      cineLength: 40,
      cineWindow: { startS: 2.0, endS: 4.0 },
      view: { bestViewId: 'subcostal-ivc', score: 90 },
      sector,
      acquisition: acq,
    } as unknown as SimOutput;
    const group = activeFrozenPhaseGroup([mk('ivc-diameter', 90, 2.38), mk('ivc-diameter-inspiration', 95, 1.8)], hud, true);
    assert.ok(group);
    assert.equal(group.stops[0]!.label, 'Esp');
    assert.equal(group.stops[1]!.label, 'Insp');
    assert.match(group.stops[0]!.tip, /espiración/i);
    assert.match(group.stops[1]!.tip, /inspiración/i);
    assert.match(group.kpiLabel, /Colapso 24%/);
    assert.match(group.kpiLabel, /PAD 15 mmHg/);
  });
});

describe('R45-V2: Live HD Zoom (>=1.05x) HUD readout + dark contrast halos on depth ruler, grayscale bar, and color bar', () => {
  it('tracks liveZoom identically to FrameCompositor (both live and frozen) and never prints "Zoom 1×"', () => {
    const sim = useSimStore.getInitialState();
    const render = () => renderToStaticMarkup(createElement(ImageHud));

    for (const z of [1, 1.03]) {
      staged(useSimStore, { modality: '2d', settings: { ...sim.settings, zoom: z } }, () => {
        const html = render();
        assert.doesNotMatch(html, /Zoom/, `zoom=${z} must not show Zoom readout`);
        assert.doesNotMatch(html, /hud-tr-zoom/, `zoom=${z} must not apply .hud-tr-zoom`);
      });
    }

    staged(useSimStore, { modality: '2d', settings: { ...sim.settings, zoom: 2 } }, () => {
      const html = render();
      assert.match(html, /16 cm · Zoom 2× ·/);
      assert.match(html, /class="hud-box hud-tr hud-tr-zoom"/);
    });

    staged(useSimStore, { modality: 'color', settings: { ...sim.settings, zoom: 1.5 } }, () => {
      const html = render();
      assert.match(html, /Zoom 1\.5×/);
      assert.match(html, /hud-tr-zoom/);
    });

    // Split strip mode keeps compact .hud-tr-strip without .hud-tr-zoom backdrop
    staged(useSimStore, { modality: 'pw', settings: { ...sim.settings, zoom: 2 } }, () => {
      const html = render();
      assert.match(html, /Zoom 2×/);
      assert.match(html, /hud-tr-strip/);
      assert.doesNotMatch(html, /hud-tr-zoom/);
    });

    const frozenHudWithZoom = (acqZoom: number) =>
      ({
        frozen: true,
        acquisition: {
          modality: '2d',
          settings: { ...sim.settings, zoom: acqZoom },
          color: sim.color,
          spectral: sim.spectral,
          gateDepthCm: sim.gateDepthCm,
        },
        heartRateBpm: 68,
        simulatedFps: 69,
        stats: {},
      }) as unknown as SimOutput;

    // Frozen image acquired at 1x, then zoomed live to 2x: FrameCompositor displays 2x, so HUD must show Zoom 2x + backdrop!
    staged(useSimStore, { modality: '2d', settings: { ...sim.settings, zoom: 2 } }, () => {
      staged(useHudStore, { hud: frozenHudWithZoom(1) }, () => {
        const html = render();
        assert.match(html, /Zoom 2×/);
        assert.match(html, /hud-tr-zoom/);
      });
    });

    // Frozen image acquired at 2x, then zoomed back live to 1x: FrameCompositor displays 1x, so HUD hides Zoom + backdrop!
    staged(useSimStore, { modality: '2d', settings: { ...sim.settings, zoom: 1 } }, () => {
      staged(useHudStore, { hud: frozenHudWithZoom(2) }, () => {
        const html = render();
        assert.doesNotMatch(html, /Zoom/);
        assert.doesNotMatch(html, /hud-tr-zoom/);
      });
    });
  });

  it('strokes dark halos + outer dark borders on grayscale bar, vertical Color bar, true horizontal CMM bar, and 2D depth numerals without leaking ctx state', () => {
    const sim = useSimStore.getInitialState();
    const sector = computeSectorMapping(
      { lines: 120, samples: 240, sectorRad: (80 * Math.PI) / 180, depthCm: 16, elevationSamples: 1, focusCm: 9 },
      865,
      640,
      false,
      2,
    );

    // 1) Grayscale bar
    const gMock = makeMockCanvas(865, 640);
    drawGrayscaleBar(gMock.ctx, sector, 865, 640, { ...sim.settings, dynamicRangeDb: 70 });
    assertDarkHaloBeforeFill(gMock.textOps, '70 dB', 'grayscale bar');
    assert.ok(
      gMock.strokeRects.some((r) => /rgba?\(\s*0\s*,\s*0\s*,\s*0/.test(r.strokeStyle)),
      'grayscale bar must draw outer dark backing strokeRect',
    );
    assert.equal(gMock.stack.length, 0, 'grayscale bar must balance save/restore');

    // 2a) Vertical Color bar (with variance enabled)
    const vColor = { ...DEFAULT_COLOR, showVariance: true };
    const vGeom = computeColorBarGeometry('color', vColor, sector, 865, 640, 860, true, 76);
    assert.equal(vGeom.horizontal, false, 'sanity: standard 2D color bar must be vertical');
    const vcMock = makeMockCanvas(865, 640);
    drawColorBar(vcMock.ctx, 'color', vColor, sector, 865, 640, 860, true, 76, null);
    for (const lbl of [vGeom.topLabel, vGeom.botLabel, vGeom.topDirLabel, vGeom.botDirLabel, 'm/s', 'V']) {
      assertDarkHaloBeforeFill(vcMock.textOps, lbl, 'vertical color bar');
    }
    assert.ok(
      vcMock.strokeRects.some((r) => /rgba?\(\s*0\s*,\s*0\s*,\s*0/.test(r.strokeStyle)),
      'vertical color bar must draw outer dark backing strokeRect',
    );
    assert.equal(vcMock.ctx.lineJoin, 'miter', 'vertical color bar must restore lineJoin');
    assert.equal(vcMock.ctx.lineWidth, 1, 'vertical color bar must restore lineWidth');

    // 2b) True horizontal CMM color bar (compact top sector height so g.horizontal === true!)
    const hSector = computeSectorMapping(
      { lines: 120, samples: 240, sectorRad: (80 * Math.PI) / 180, depthCm: 16, elevationSamples: 1, focusCm: 9 },
      865,
      148,
      false,
      1,
    );
    const hGeom = computeColorBarGeometry('cmm', vColor, hSector, 865, 148, 860, true, 112);
    assert.equal(hGeom.horizontal, true, 'compact CMM geometry must exercise horizontal color bar branch');
    const hcMock = makeMockCanvas(865, 148);
    drawColorBar(hcMock.ctx, 'cmm', vColor, hSector, 865, 148, 860, true, 112, null);
    for (const lbl of [hGeom.botLabel, hGeom.topLabel, 'm/s']) {
      assertDarkHaloBeforeFill(hcMock.textOps, lbl, 'horizontal CMM color bar');
    }
    assert.ok(
      hcMock.strokeRects.some((r) => /rgba?\(\s*0\s*,\s*0\s*,\s*0/.test(r.strokeStyle)),
      'horizontal CMM color bar must draw outer dark backing strokeRect',
    );
    assert.equal(hcMock.ctx.lineJoin, 'miter', 'horizontal CMM bar must restore lineJoin');

    // 3) 2D depth ruler numerals via drawOverlay
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    const oMock = makeMockCanvas(865, 685);
    const hud = {
      frameId: 1,
      width: 865,
      height: 685,
      phase: 0.1,
      timeS: 0.5,
      beatIndex: 1,
      heartRateBpm: 68,
      simulatedFps: 69,
      frozen: false,
      sector,
      strip: { kind: null, x: 0, y: 0, width: 0, height: 0, columns: 0, headColumn: 0, headTimeS: 0 },
      ecg: new Float64Array(0),
      ecgHead: 0,
      stats: {},
    } as unknown as SimOutput;
    try {
      drawOverlay(oMock.canvas, hud, { ...sim, modality: '2d', settings: { ...sim.settings, zoom: 2 } }, [], [], null, null);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    assertDarkHaloBeforeFill(oMock.textOps, '5 cm', '2D depth ruler');
    assertDarkHaloBeforeFill(oMock.textOps, '10', '2D depth ruler');
    assert.equal(oMock.stack.length, 0, 'drawOverlay must balance save/restore');
  });
});

describe('R45-V3: Suprasternal default PW gate placement & CutMap gate/ruler obstacle clearance', () => {
  it('clamps pwCursorForView cleanly, prioritizes live recognised view over stale targetViewId, resets on preset jump, and respects manual/review/exam', async () => {
    const ssn = pwCursorForView('suprasternal-arch', 16, (80 * Math.PI) / 180);
    assert.equal(ssn.cursorThetaRad, 0.22);
    assert.equal(ssn.gateDepthCm, 9.5);

    // Very narrow sector (< 20.6°): half = max(0, sectorRad/2 - 0.04) stays strictly inside sector!
    const ultraNarrow = pwCursorForView('suprasternal-arch', 8, 0.24);
    assert.ok(ultraNarrow.cursorThetaRad <= 0.08 + 1e-9, `expected <= 0.08, got ${ultraNarrow.cursorThetaRad}`);
    assert.ok(ultraNarrow.gateDepthCm <= 7);

    const savedSim = useSimStore.getState();
    const savedHud = useHudStore.getState();
    try {
      // 1) Manual navigation from PLAX -> suprasternal-arch: live hud.view.bestViewId wins over stale targetViewId='plax'
      useHudStore.setState({
        hud: { view: { bestViewId: 'suprasternal-arch', score: 95 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        mode: 'sandbox',
        modality: '2d',
        targetViewId: 'plax',
        presetAnim: null,
        cursorThetaRad: 0.05,
        gateDepthCm: 9,
        cursorCustom: false,
        frozen: false,
      });
      useSimStore.getState().setModality('pw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.22);
      assert.equal(useSimStore.getState().gateDepthCm, 9.5);

      // 2) Reverse manual navigation from SSN -> PLAX: stale targetViewId='suprasternal-arch' must NOT force 0.22 in PLAX
      useHudStore.setState({
        hud: { view: { bestViewId: 'plax', score: 95 } } as unknown as SimOutput,
      });
      useSimStore.setState({
        modality: '2d',
        targetViewId: 'suprasternal-arch',
        presetAnim: null,
        cursorThetaRad: 0.22,
        gateDepthCm: 9.5,
        cursorCustom: false,
      });
      useSimStore.getState().setModality('pw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);

      // 3) Jumping preset away from SSN in 2D resets cursor symmetrically to colorBox so CW/M-mode/TDI never inherit 0.22 rad
      useSimStore.setState({
        modality: '2d',
        targetViewId: 'suprasternal-arch',
        cursorThetaRad: 0.22,
        gateDepthCm: 9.5,
        cursorCustom: false,
        frozen: false,
      });
      await useSimStore.getState().startPresetView('plax', { byLearner: true });
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);
      assert.equal(useSimStore.getState().cursorCustom, false);
      useSimStore.getState().setModality('cw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);

      // 4) Manual drag in PW sets cursorCustom & cursorByMode.pw and survives toggling 2D <-> PW
      useHudStore.setState({
        hud: { view: { bestViewId: 'suprasternal-arch', score: 98 } } as unknown as SimOutput,
      });
      useSimStore.getState().setModality('pw');
      useSimStore.getState().setCursor(-0.14, 7.2);
      assert.equal(useSimStore.getState().cursorCustom, true);
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setModality('pw');
      assert.equal(useSimStore.getState().cursorThetaRad, -0.14);
      assert.equal(useSimStore.getState().gateDepthCm, 7.2);

      // 5) Exam mode never moves the cursor automatically even when cursorCustom is false
      useSimStore.setState({
        mode: 'exam',
        examFinished: false,
        modality: '2d',
        targetViewId: 'suprasternal-arch',
        cursorThetaRad: 0.05,
        gateDepthCm: 9,
        cursorCustom: false,
        cursorByMode: {},
      });
      useSimStore.getState().setModality('pw');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9);

      // 6) resumePwSample and loadReview preserve cursorCustom: true
      const reviewSrc = readFileSync(path.resolve(import.meta.dirname, '../../app/store/reviewSlice.ts'), 'utf8');
      assert.match(reviewSrc, /cursorCustom:\s*true/);
      const acqSrc = readFileSync(path.resolve(import.meta.dirname, '../../app/store/acquisitionSlice.ts'), 'utf8');
      assert.match(acqSrc, /cursorThetaRad:\s*a\.cursorThetaRad,\s*gateDepthCm:\s*a\.gateDepthCm,\s*cursorCustom:\s*true/);
    } finally {
      useSimStore.setState(savedSim);
      useHudStore.setState(savedHud);
    }
  });

  it('drops white CutMap structure label under PW gate bars even with tag=null, tolerates NaN gate coords, and protects major depth ticks', () => {
    const measure = (text: string) => ({ w: text.length * 6.2 + 5, h: 17 });
    const labels = [
      { id: 48, text: 'Arco Ao', x: 130, y: 80 },
      { id: 17, text: 'Ao asc', x: 85, y: 92 },
      { id: 23, text: 'Ao desc', x: 115, y: 145 },
    ];
    const gateBars: MapSegment[] = [
      { x0: 125, y0: 78, x1: 135, y1: 78 },
      { x0: 125, y0: 82, x1: 135, y1: 82 },
    ];
    // Tag is null (e.g. gate over unnamed tissue between arch & RPA): "Arco Ao" colliding with gate bars is dropped!
    const cleared = labelsClearOf(labels, null, measure, gateBars);
    assert.deepEqual(
      cleared.map((l) => l.text),
      ['Ao asc', 'Ao desc'],
      'label colliding with PW/TDI gate bars must be dropped even when tag is null',
    );

    // Non-finite gate coordinates must NEVER wipe valid structure labels!
    const nanGate: MapSegment[] = [{ x0: Number.NaN, y0: 78, x1: 135, y1: 78 }];
    assert.deepEqual(
      labelsClearOf(labels, null, measure, nanGate).map((l) => l.text),
      ['Arco Ao', 'Ao asc', 'Ao desc'],
      'non-finite gate segment must not wipe CutMap labels',
    );

    // labelObstacles encloses each major depth tick segment (t.x0..t.x1) as well as its numeral
    const m = computeSectorMapping(
      { lines: 64, samples: 128, sectorRad: (80 * Math.PI) / 180, depthCm: 16, elevationSamples: 1, focusCm: 9 },
      245,
      176,
      false,
    );
    const ticks = depthRuler(m, 16, false).filter((t) => t.number !== null);
    const obs = labelObstacles(m, 16, false);
    assert.ok(ticks.length >= 3);
    for (const t of ticks) {
      const covering = obs.find(
        (b) =>
          b.x0 <= Math.min(t.x0, t.x1) &&
          b.x1 >= Math.max(t.x0, t.x1) &&
          b.y0 <= Math.min(t.y0, t.y1) &&
          b.y1 >= Math.max(t.y0, t.y1),
      );
      assert.ok(covering, `major ruler tick at ${t.number?.text} cm must be enclosed in labelObstacles`);
    }
  });
});
