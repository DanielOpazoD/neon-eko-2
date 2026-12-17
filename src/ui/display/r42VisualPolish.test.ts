import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import {
  DISPLAY_CLICK_MAX_SPREAD_MPS,
  SPECTRAL_BINS,
  displaySpectrum,
  presentSpectralColumn,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { drawBeamForeground, drawBeamGuides } from '@/ui/CutMapView';
import type { BeamMarks } from '@/ui/cutMap';
import { ecgLayoutOf } from '@/ui/ecgTrace';
import { drawOverlay } from './overlayDraw';

interface RecordedOp {
  op: 'roundRect' | 'fillText' | 'strokeText' | 'stroke' | 'arc' | 'moveTo' | 'lineTo';
  x?: number;
  y?: number;
  w?: number;
  h?: number;
  text?: string;
  dash?: number[];
  strokeStyle?: string;
  fillStyle?: string;
}

function makeMockCanvas(width = 865, height = 685) {
  const ops: RecordedOp[] = [];
  let fillStyle = '#000';
  let strokeStyle = '#000';
  let lineDash: number[] = [];
  let lastMove: { x: number; y: number } | null = null;
  const ctx = {
    get fillStyle() {
      return fillStyle;
    },
    set fillStyle(v: string) {
      fillStyle = v;
    },
    get strokeStyle() {
      return strokeStyle;
    },
    set strokeStyle(v: string) {
      strokeStyle = v;
    },
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    font: '11px monospace',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    save() {},
    restore() {},
    scale() {},
    setTransform() {},
    clearRect() {},
    fillRect() {},
    strokeRect() {},
    rect() {},
    translate() {},
    rotate() {},
    beginPath() {
      lastMove = null;
    },
    closePath() {},
    moveTo(x: number, y: number) {
      lastMove = { x, y };
      ops.push({ op: 'moveTo', x, y });
    },
    lineTo(x: number, y: number) {
      ops.push({ op: 'lineTo', x, y });
    },
    ellipse() {},
    quadraticCurveTo() {},
    clip() {},
    fill() {},
    setLineDash(d: number[]) {
      lineDash = [...d];
    },
    stroke() {
      ops.push({
        op: 'stroke',
        x: lastMove?.x,
        y: lastMove?.y,
        dash: [...lineDash],
        strokeStyle,
      });
    },
    arc(x: number, y: number) {
      ops.push({ op: 'arc', x, y, fillStyle });
    },
    roundRect(x: number, y: number, w: number, h: number) {
      ops.push({ op: 'roundRect', x, y, w, h, fillStyle });
    },
    fillText(text: string, x: number, y: number) {
      ops.push({ op: 'fillText', text, x, y, fillStyle });
    },
    strokeText(text: string, x: number, y: number) {
      ops.push({ op: 'strokeText', text, x, y, strokeStyle });
    },
    measureText(text: string) {
      return { width: text.length * 6.5 };
    },
    createLinearGradient() {
      return { addColorStop() {} };
    },
    createRadialGradient() {
      return { addColorStop() {} };
    },
  } as unknown as CanvasRenderingContext2D;

  const canvas = {
    width,
    height,
    getBoundingClientRect: () => ({ width, height, left: 0, top: 0, right: width, bottom: height }),
    getContext: () => ctx,
  } as unknown as HTMLCanvasElement;

  return { canvas, ctx, ops };
}

describe('R42-V1: CW spectral valve click physical velocity spread cap', () => {
  it('caps high-scale CW valve clicks near baseline (normal, inverted, and baseline-shifted) without ±2.2 m/s poles', () => {
    assert.equal(DISPLAY_CLICK_MAX_SPREAD_MPS, 0.28);
    const cw = spectralDefaultsFor('cw'); // scaleMps = 6.0
    const empty = new Float32Array(SPECTRAL_BINS);

    for (const cfg of [
      { label: 'default CW', s: cw, dir: -1 },
      { label: 'inverted CW', s: { ...cw, invert: true }, dir: -1 },
      { label: 'shifted CW', s: { ...cw, baselineShiftMps: 2.0 }, dir: 1 },
    ]) {
      const { vMin, vMax } = spectralRange(cfg.s);
      const out = new Float32Array(SPECTRAL_BINS);
      const noiseOnly = new Float32Array(SPECTRAL_BINS);
      displaySpectrum(empty, cfg.s, 42, 1.0, 0.5, out, 2.5, 0.75, true, cfg.dir, 1, 0);
      displaySpectrum(empty, cfg.s, 42, 0.0, 0.5, noiseOnly, 2.5, 0.75, true, cfg.dir, 1, 0);

      const effDir = cfg.s.invert ? -cfg.dir : cfg.dir;
      let maxNearBaseline = 0;
      let maxFarExcess = 0;
      let maxPrimaryHalf = 0;
      let maxOppositeHalf = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        assert.ok(Number.isFinite(out[b]!), `${cfg.label}: bin ${b} must be finite`);
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
        const excess = Math.max(0, out[b]! - noiseOnly[b]!);
        if (Math.abs(v) <= 0.35) maxNearBaseline = Math.max(maxNearBaseline, out[b]!);
        if (Math.abs(v) >= 1.2) maxFarExcess = Math.max(maxFarExcess, excess);
        if (v * effDir >= 0.45 && v * effDir <= 0.85) maxPrimaryHalf = Math.max(maxPrimaryHalf, excess);
        if (-v * effDir >= 0.45 && -v * effDir <= 0.85) maxOppositeHalf = Math.max(maxOppositeHalf, excess);
      }

      assert.ok(maxNearBaseline > 0.35, `${cfg.label}: expected crisp near-baseline CW click, got ${maxNearBaseline}`);
      assert.ok(maxFarExcess < 0.02, `${cfg.label}: expected click excess to fade by ±1.2 m/s, got ${maxFarExcess}`);
      assert.ok(
        maxPrimaryHalf > maxOppositeHalf + 0.05,
        `${cfg.label}: expected opposite polarity suppressed (primary=${maxPrimaryHalf}, opp=${maxOppositeHalf})`,
      );
    }
  });

  it('keeps standard PW (scale <= 2.33 m/s), TDI, and CW flow jet display/envelope strictly preserved', () => {
    const empty = new Float32Array(SPECTRAL_BINS);
    for (const [mode, scaleMps] of [
      ['pw', 1.0],
      ['pw', 2.0],
      ['pw', 2.33],
      ['tdi', 0.2],
    ] as const) {
      const s = { ...spectralDefaultsFor(mode), scaleMps };
      const out = new Float32Array(SPECTRAL_BINS);
      const noiseOnly = new Float32Array(SPECTRAL_BINS);
      displaySpectrum(empty, s, 19, 0.9, 0.3, out, 2.5, 0.75, true, 1, 1, 0);
      displaySpectrum(empty, s, 19, 0.0, 0.3, noiseOnly, 2.5, 0.75, true, 1, 1, 0);
      // Below the 2.333 m/s threshold the click cap is inactive and primary click scales with scaleMps
      assert.ok(0.12 * scaleMps <= DISPLAY_CLICK_MAX_SPREAD_MPS);
      let peakExcess = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        assert.ok(Number.isFinite(out[b]!));
        peakExcess = Math.max(peakExcess, out[b]! - noiseOnly[b]!);
      }
      assert.ok(peakExcess > 0.25, `${mode} ${scaleMps} m/s must keep visible baseline click, got ${peakExcess}`);
    }

    // CW jet at high velocity (bin 215 ≈ -4.1 m/s) keeps its exact envelope and display peak while mid-velocity click vanishes
    const cw = spectralDefaultsFor('cw');
    const raw = new Float32Array(SPECTRAL_BINS);
    raw[215] = 1.5;
    const envWithClick = new Float32Array(raw);
    const dispWithClick = new Float32Array(SPECTRAL_BINS);
    const envNoClick = new Float32Array(raw);
    const dispNoClick = new Float32Array(SPECTRAL_BINS);
    presentSpectralColumn(envWithClick, cw, 15, 3, 2.5, 0.75, 1, dispWithClick, 0.4, true, -1, 1, 0);
    presentSpectralColumn(envNoClick, cw, 15, 3, 2.5, 0.75, 0, dispNoClick, 0.4, true, -1, 1, 0);
    assert.ok(envWithClick[215]! > 0.9, 'CW jet envelope peak preserved');
    assert.ok(
      Math.abs(dispWithClick[215]! - dispNoClick[215]!) < 1e-5,
      `CW jet display peak at -4.1 m/s must be unaffected by click (diff=${Math.abs(dispWithClick[215]! - dispNoClick[215]!)})`,
    );
    // At bin 170 (≈ -1.97 m/s, where uncapped CW click painted a bright pole), click excess is now zero
    assert.ok(
      Math.abs(dispWithClick[170]! - dispNoClick[170]!) < 1e-4,
      `CW click pole at -1.97 m/s must vanish (diff=${Math.abs(dispWithClick[170]! - dispNoClick[170]!)})`,
    );
  });
});

describe('R42-V2: M-mode / AMM / CMM strip header and depth tick contrast badges', () => {
  function drawStrip(
    modality: 'm-mode' | 'cmm',
    opts: { depthCm?: number; showEcg?: boolean; anatomicalAngleDeg?: number } = {},
  ) {
    const W = 865;
    const H = 685;
    const sectorH = 274;
    // Match real stripEngine.ts geometry: stripY = sectorH + 2, stripH = H - stripY - 4 (runs down behind ECG band)
    const stripY = sectorH + 2;
    const stripH = H - stripY - 4;
    const depthCm = opts.depthCm ?? 16;
    const showEcg = opts.showEcg ?? true;
    const baseSt = useSimStore.getInitialState();
    const ecg = Float64Array.from({ length: 120 }, (_, i) => (i % 2 === 0 ? (i / 2) * 0.02 : i % 40 === 1 ? 0.9 : 0));
    const hud = {
      frameId: 1,
      width: W,
      height: H,
      phase: 0.2,
      timeS: 1.18,
      beatIndex: 1,
      heartRateBpm: 65,
      simulatedFps: 50,
      frozen: false,
      sector: {
        apexX: W / 2,
        apexY: 16,
        pxPerCm: 16,
        depthCm,
        sectorRad: 1.4,
        invertLR: false,
        width: W,
        height: sectorH,
      },
      strip: {
        kind: 'm-mode',
        x: 0,
        y: stripY,
        width: W,
        height: stripH,
        columns: W,
        headColumn: 400,
        headTimeS: 1.18,
        topValue: 0,
        bottomValue: depthCm,
        secondsPerColumn: 0.004,
        sweepSpeedMmPerS: 50,
        anatomical: opts.anatomicalAngleDeg !== undefined,
        anatomicalAngleDeg: opts.anatomicalAngleDeg,
      },
      ecg,
      ecgHead: 1.18,
      cineWindow: { startS: 0, endS: 1.18, frameS: 1.18 },
      stats: {},
      acquisition: {
        modality,
        settings: { ...baseSt.settings, depthCm },
        color: baseSt.color,
        spectral: baseSt.spectral,
        cursorThetaRad: 0,
        gateDepthCm: 8,
        patient: baseSt.patient,
      },
    } as unknown as SimOutput;
    const st = {
      ...baseSt,
      modality,
      settings: { ...baseSt.settings, depthCm },
      measurements: [],
      reviewMarkers: [],
      teachingArrows: [],
      ui: {
        ...baseSt.ui,
        showEcg,
        showSegments: false,
        showAnatomyLabels: false,
        showPhysics: false,
        reviewMode: false,
      },
    };
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    const { canvas, ops } = makeMockCanvas(W, H);
    try {
      drawOverlay(canvas, hud, st, []);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    const ecgTop = ecgLayoutOf(hud, modality).y;
    return { ops, W, H, stripY, stripH, ecgTop };
  }

  it('keeps header badge inside stripObstacles, clears ASE top ticks behind it, and keeps depth pills above ECG across 15/16/20 cm', () => {
    for (const [mode, angle, expectedHeader] of [
      ['m-mode', undefined, 'M  50 mm/s'],
      ['m-mode', 0, 'AMM  50 mm/s  0°'],
      ['cmm', undefined, 'CMM  50 mm/s'],
    ] as const) {
      for (const depthCm of [15, 16, 20]) {
        const { ops, W, stripY, ecgTop } = drawStrip(mode, { depthCm, showEcg: true, anatomicalAngleDeg: angle });
        const headerTextIdx = ops.findIndex((o) => o.op === 'fillText' && o.text === expectedHeader);
        assert.ok(headerTextIdx > 0, `expected header "${expectedHeader}" at ${depthCm} cm`);
        const headerBadge = ops
          .slice(0, headerTextIdx)
          .findLast((o) => o.op === 'roundRect' && o.x === 5 && o.y === stripY + 3);
        assert.ok(headerBadge, `expected dark-glass roundRect badge behind "${expectedHeader}"`);
        assert.equal(headerBadge.h, 17);
        assert.ok(
          headerBadge.y! + headerBadge.h! <= stripY + 22,
          'header badge must stay inside the stripObstacles protected top-left band',
        );

        // ASE 200 ms top time ticks (strokes at y = stripY + 1) must not poke behind the header badge
        const badgeRight = headerBadge.x! + headerBadge.w!;
        const overlappingTopTicks = ops.filter(
          (o) => o.op === 'stroke' && o.y === stripY + 1 && (o.x ?? 0) <= badgeRight + 2,
        );
        assert.equal(
          overlappingTopTicks.length,
          0,
          `ASE top time ticks must start clear of header badge (${mode} ${depthCm} cm)`,
        );

        // Right-edge strip depth tick pills stay clear of major ticks (<= W - 9) and strictly above ECG band (< ecgTop)
        const expectedLabels = depthCm === 20 ? ['5 cm', '10', '15', '20'] : ['5 cm', '10', '15'];
        for (const lbl of expectedLabels) {
          const idx = ops.findIndex((o) => o.op === 'fillText' && o.text === lbl && (o.y ?? 0) >= stripY);
          assert.ok(idx > 0, `expected strip depth tick label "${lbl}" in ${mode} ${depthCm} cm`);
          const pill = ops.slice(0, idx).findLast((o) => o.op === 'roundRect' && (o.y ?? 0) >= stripY);
          assert.ok(pill, `expected contrast pill before strip "${lbl}"`);
          assert.ok(
            pill.x! + pill.w! <= W - 9,
            `depth tick pill for "${lbl}" right edge (${pill.x! + pill.w!}) too close to major tick at ${W - 8}`,
          );
          assert.ok(
            pill.y! + pill.h! <= ecgTop,
            `depth tick pill for "${lbl}" at ${depthCm} cm bottom (${pill.y! + pill.h!}) overlapped ECG band (${ecgTop})`,
          );
        }
      }
    }

    // With ECG hidden, depth pills use the full strip height cleanly
    const noEcg = drawStrip('m-mode', { depthCm: 15, showEcg: false });
    const idx15 = noEcg.ops.findIndex((o) => o.op === 'fillText' && o.text === '15' && (o.y ?? 0) >= noEcg.stripY);
    const pill15 = noEcg.ops.slice(0, idx15).findLast((o) => o.op === 'roundRect' && (o.y ?? 0) >= noEcg.stripY);
    assert.ok(pill15 && pill15.y! + pill15.h! <= noEcg.stripY + noEcg.stripH);
    assert.ok(pill15.y! > noEcg.ecgTop, 'with ECG off, 15 cm label stays aligned near bottom of strip');
  });
});

describe('R42-V3: CutMap beam layer ordering keeps labels clean over dashed lines and Color ROI box', () => {
  it('separates background beam guides (box/line) from foreground sample volume (gate/tag/dot)', () => {
    const marks: BeamMarks = {
      box: [
        { x: 20, y: 30 },
        { x: 80, y: 30 },
        { x: 80, y: 90 },
        { x: 20, y: 90 },
        { x: 20, y: 30 },
      ],
      line: { x0: 50, y0: 10, x1: 50, y1: 120, kind: 'spectral' },
      gate: [
        { x0: 44, y0: 60, x1: 56, y1: 60 },
        { x0: 44, y0: 66, x1: 56, y1: 66 },
      ],
      tag: { x: 64, y: 63, text: 'VM' },
      dot: { x: 52, y: 12 },
    };

    const gMock = makeMockCanvas(180, 160);
    drawBeamGuides(gMock.ctx, marks);
    assert.ok(gMock.ops.some((o) => o.op === 'stroke' && o.dash?.length === 2), 'guides must stroke dashed beam line');
    assert.ok(
      gMock.ops.some((o) => o.op === 'stroke' && o.strokeStyle?.includes('102, 224, 160')),
      'guides must stroke Color ROI box',
    );
    assert.ok(!gMock.ops.some((o) => o.op === 'fillText' || o.op === 'arc'), 'guides must not draw gate tag or index dot');

    const fgMock = makeMockCanvas(180, 160);
    drawBeamForeground(fgMock.ctx, marks);
    assert.ok(fgMock.ops.some((o) => o.op === 'stroke' && o.strokeStyle === '#ffc857'), 'foreground must stroke PW/TDI gate');
    assert.ok(fgMock.ops.some((o) => o.op === 'fillText' && o.text === 'VM'), 'foreground must draw gate tag');
    assert.ok(fgMock.ops.some((o) => o.op === 'arc'), 'foreground must draw probe index dot');
    assert.ok(!fgMock.ops.some((o) => o.op === 'stroke' && o.dash?.length === 2), 'foreground must not re-draw dashed line');
  });

  it('draws zoom window and beam guides before labels in all branches (segIds, navLabels, else) and foreground after', () => {
    const src = fs.readFileSync(path.resolve('src/ui/CutMapView.tsx'), 'utf8');
    const segBranch = src.indexOf('if (segIds) {');
    const guidesInSeg = src.indexOf('drawBeamGuides(ctx, marks);', segBranch);
    const segLabelDraw = src.indexOf('ctx.fillText(l.text, l.x, l.y);', guidesInSeg);
    const structBranch = src.indexOf('marks = beamMarks(mapping, out.acquisition, out.gate');
    const guidesInStruct = src.indexOf('drawBeamGuides(ctx, marks);', structBranch);
    const structLabelDraw = src.indexOf('ctx.fillText(l.text, l.x, l.y);', guidesInStruct);
    const elseBranch = src.indexOf('} else {', structLabelDraw);
    const guidesInElse = src.indexOf('drawBeamGuides(ctx, marks);', elseBranch);
    const fgDraw = src.indexOf('drawBeamForeground(ctx, marks);', guidesInElse);
    assert.ok(segBranch > 0 && guidesInSeg > segBranch && segLabelDraw > guidesInSeg);
    assert.ok(structBranch > 0 && guidesInStruct > structBranch && structLabelDraw > guidesInStruct);
    assert.ok(elseBranch > structLabelDraw && guidesInElse > elseBranch && fgDraw > guidesInElse);
  });
});

describe('R42-V4: Strip-mode top-right HUD view chip capsule and compact viewport clearance', () => {
  it('styles the dark-glass capsule on the wrapper (preserving :hover/.open dark glass and popover stacking) and compacts on short/narrow viewports', () => {
    const css = fs.readFileSync(path.resolve('src/app/styles/console-display.css'), 'utf8');
    const wrapperMatch = css.match(
      /\.hud-tr\.hud-tr-strip\s*>\s*\.view-picker,\s*\.hud-tr\.hud-tr-strip\s*>\s*\.view-picker-static\s*\{([^}]*)\}/,
    );
    assert.ok(wrapperMatch, 'expected wrapper capsule rule for .hud-tr.hud-tr-strip > .view-picker');
    assert.match(wrapperMatch[1]!, /background:\s*rgba\(8,\s*12,\s*20,\s*0\.72\)/);
    assert.doesNotMatch(
      wrapperMatch[1]!,
      /backdrop-filter/,
      'wrapper must not create a backdrop-filter stacking context that traps .view-picker-pop',
    );
    assert.match(
      css,
      /@media\s*\(max-width:\s*760px\),\s*\(max-height:\s*560px\)\s*\{[\s\S]*?\.hud-tr\.hud-tr-strip\s*\{[\s\S]*?font-size:\s*10px/,
    );
  });
});
