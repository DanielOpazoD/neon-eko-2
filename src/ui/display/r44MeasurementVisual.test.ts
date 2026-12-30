import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { ecgLayoutOf } from '@/ui/ecgTrace';
import { computeColorBarGeometry } from './colorBarOverlay';
import { COLOR_BAR_LABEL_LEFT_PX, sectorDepthRulerEdge } from './dopplerScaleHandles';
import { computeGrayscaleBarGeometry } from './grayscaleBar';
import { editableVertexCount, isDenseAutoContour } from './measurementEdit';
import {
  drawOverlay,
  farthestContourVertex,
  type MeasurementChipDeleteTarget,
} from './overlayDraw';

interface Op {
  op: 'fill' | 'stroke' | 'moveTo' | 'lineTo' | 'roundRect' | 'fillText' | 'arc';
  x?: number;
  y?: number;
  w?: number;
  h?: number;
  text?: string;
  fillStyle?: string;
  strokeStyle?: string;
  lineWidth?: number;
  dash?: number[];
  pathMoves?: number;
}

function makeMockCanvas(
  width = 865,
  height = 685,
  mountedFrozenBar?: { left: number; top: number; width: number; height: number },
) {
  const ops: Op[] = [];
  let fillStyle = '#000';
  let strokeStyle = '#000';
  let lineWidth = 1;
  let lineDash: number[] = [];
  const dashStack: number[][] = [];
  let pathMoves = 0;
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
    get lineWidth() {
      return lineWidth;
    },
    set lineWidth(v: number) {
      lineWidth = v;
    },
    lineCap: 'butt',
    lineJoin: 'miter',
    font: '12px monospace',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    save() {
      dashStack.push([...lineDash]);
    },
    restore() {
      lineDash = dashStack.pop() ?? [];
    },
    scale() {},
    setTransform() {},
    clearRect() {},
    fillRect() {},
    strokeRect() {},
    rect() {},
    translate() {},
    rotate() {},
    beginPath() {
      pathMoves = 0;
    },
    closePath() {},
    moveTo(x: number, y: number) {
      pathMoves++;
      ops.push({ op: 'moveTo', x, y });
    },
    lineTo(x: number, y: number) {
      ops.push({ op: 'lineTo', x, y });
    },
    ellipse() {},
    quadraticCurveTo() {},
    clip() {},
    fill() {
      ops.push({ op: 'fill', fillStyle });
    },
    setLineDash(d: number[]) {
      lineDash = [...d];
    },
    stroke() {
      ops.push({ op: 'stroke', strokeStyle, lineWidth, dash: [...lineDash], pathMoves });
    },
    arc(x: number, y: number, radius: number) {
      ops.push({ op: 'arc', x, y, w: radius });
    },
    roundRect(x: number, y: number, w: number, h: number) {
      ops.push({ op: 'roundRect', x, y, w, h, fillStyle });
    },
    fillText(text: string, x: number, y: number) {
      ops.push({ op: 'fillText', text, x, y, fillStyle });
    },
    strokeText() {},
    measureText(text: string) {
      return { width: text.length * 7.2 };
    },
    createLinearGradient() {
      return { addColorStop() {} };
    },
    createRadialGradient() {
      return { addColorStop() {} };
    },
  } as unknown as CanvasRenderingContext2D;

  const parentElement = mountedFrozenBar
    ? {
        style: { getPropertyValue: () => '' },
        querySelector: (sel: string) =>
          sel.includes('frozen-measure')
            ? {
                getBoundingClientRect: () => ({
                  left: mountedFrozenBar.left,
                  top: mountedFrozenBar.top,
                  right: mountedFrozenBar.left + mountedFrozenBar.width,
                  bottom: mountedFrozenBar.top + mountedFrozenBar.height,
                  width: mountedFrozenBar.width,
                  height: mountedFrozenBar.height,
                }),
              }
            : null,
      }
    : null;

  const canvas = {
    width,
    height,
    parentElement,
    getBoundingClientRect: () => ({ width, height, left: 0, top: 0, right: width, bottom: height }),
    getContext: () => ctx,
  } as unknown as HTMLCanvasElement;
  (ctx as unknown as { canvas: HTMLCanvasElement }).canvas = canvas;

  return { canvas, ops };
}

function make2dHud(W = 865, H = 685, modality: '2d' | 'color' = '2d', frozen = true): SimOutput {
  const baseSt = useSimStore.getInitialState();
  const ecg = Float64Array.from({ length: 120 }, (_, i) => (i % 2 === 0 ? (i / 2) * 0.02 : i % 40 === 1 ? 0.9 : 0));
  return {
    frameId: 10,
    width: W,
    height: H,
    phase: 0.02,
    timeS: 1.18,
    beatIndex: 2,
    heartRateBpm: 65,
    simulatedFps: 60,
    frozen,
    sector: {
      apexX: W / 2,
      apexY: 20,
      pxPerCm: 34,
      depthCm: 16,
      sectorRad: 1.35,
      invertLR: false,
      width: W,
      height: H,
    },
    strip: { kind: null, x: 0, y: H, width: W, height: 0, columns: 0, topValue: 0, bottomValue: 0, secondsPerColumn: 0 },
    ecg,
    ecgHead: 1.18,
    cineWindow: { startS: 0, endS: 1.18, frameS: 1.18 },
    stats: {},
    acquisition: {
      modality,
      settings: { ...baseSt.settings, depthCm: 16 },
      color: baseSt.color,
      spectral: baseSt.spectral,
      cursorThetaRad: 0,
      gateDepthCm: 8,
      patient: baseSt.patient,
    },
  } as unknown as SimOutput;
}

const AUTO_META = {
  sourceViewId: 'a4c',
  viewScore: 90,
  imageQualityScore: 90,
  userAssisted: true,
  referenceGuidelineIds: [] as string[],
};

function boxesOverlap(
  a: { left: number; top: number; right: number; bottom: number },
  b: { left: number; top: number; right: number; bottom: number },
): boolean {
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}

function segIntersectsBox(
  p0: { x: number; y: number },
  p1: { x: number; y: number },
  box: { left: number; top: number; right: number; bottom: number },
): boolean {
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;
    const x = p0.x + (p1.x - p0.x) * t;
    const y = p0.y + (p1.y - p0.y) * t;
    if (x >= box.left && x <= box.right && y >= box.top && y <= box.bottom) return true;
  }
  return false;
}

describe('R44-V1: Smooth clinical contours via isDenseAutoContour(userAssisted) & farthestContourVertex edge cases', () => {
  it('renders 11-vertex auto RA contour smoothly with fill + 3 landmarks while keeping 16-click manual contour editable', () => {
    // 11-vertex simplified RA contour (real low-quality 22 cm worst case!)
    const ra11 = [
      { x: 320, y: 360 }, // hinge 1
      { x: 328, y: 396 },
      { x: 342, y: 438 },
      { x: 362, y: 478 },
      { x: 388, y: 506 },
      { x: 416, y: 518 },
      { x: 444, y: 530 }, // TRUE farthest roof (index 6, not naive index 5!)
      { x: 468, y: 504 },
      { x: 482, y: 460 },
      { x: 488, y: 400 },
      { x: 490, y: 340 }, // hinge 2
    ];
    assert.deepEqual(farthestContourVertex(ra11), ra11[6]);
    // Edge cases: empty, closed polygon, strictly collinear
    assert.deepEqual(farthestContourVertex([]), { x: 0, y: 0 });
    assert.deepEqual(
      farthestContourVertex([
        { x: 100, y: 100 },
        { x: 110, y: 120 },
        { x: 200, y: 240 }, // farthest Euclidean point on closed contour
        { x: 120, y: 140 },
        { x: 100, y: 100 },
      ]),
      { x: 200, y: 240 },
    );
    const col = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 20, y: 0 },
      { x: 30, y: 0 },
      { x: 40, y: 0 },
    ];
    assert.deepEqual(farthestContourVertex(col), col[2], 'collinear contour falls back to midpoint index');

    const hud = make2dHud();
    const baseSt = useSimStore.getInitialState();
    const autoRa11: Measurement = {
      ...AUTO_META,
      id: 'm-ra-11',
      measurementId: 'ra-area',
      kind: 'area',
      label: 'Área AD',
      value: 22.4,
      units: 'cm²',
      modality: '2d',
      frameId: 10,
      phase: 0.02,
      timeS: 1.18,
      geometry: ra11,
      captureSector: { ...hud.sector },
      createdAt: new Date().toISOString(),
    };
    // 16-click MANUAL Simpson trace (userAssisted: false) MUST remain vertex-editable!
    const manual16: Measurement = {
      ...autoRa11,
      id: 'm-manual-16',
      userAssisted: false,
      geometry: Array.from({ length: 16 }, (_, i) => ({ x: 300 + i * 10, y: 350 + Math.sin(i * 0.2) * 80 })),
    };

    assert.equal(isDenseAutoContour(autoRa11), true);
    assert.equal(editableVertexCount(autoRa11), 0, '11-vertex auto RA contour is smooth/non-point-draggable');
    assert.equal(isDenseAutoContour(manual16), false);
    assert.equal(editableVertexCount(manual16), 16, '16-click manual contour preserves vertex editing');

    const st = {
      ...baseSt,
      mode: 'sandbox' as const,
      modality: '2d' as const,
      frozen: true,
      measurements: [autoRa11],
      reviewMarkers: [],
      teachingArrows: [],
      ui: { ...baseSt.ui, showEcg: true, showSegments: false, showAnatomyLabels: false, showPhysics: false, reviewMode: false },
    };
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    const { canvas, ops } = makeMockCanvas(865, 685);
    try {
      drawOverlay(canvas, hud, st, []);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    assert.ok(ops.some((o) => o.op === 'fill' && o.fillStyle === 'rgba(255, 200, 87, 0.11)'));
    const crossStrokes = ops.filter(
      (o) => o.op === 'stroke' && o.strokeStyle === '#ffc857' && o.lineWidth === 1.8 && o.dash?.length === 0 && (o.pathMoves ?? 0) > 1,
    );
    assert.ok(crossStrokes.length > 0 && crossStrokes.every((s) => s.pathMoves === 6), 'only 3 landmark crosses');
  });
});

describe('R44-V2: 2D & Color chip layout avoids caliper shafts, full contour edges, grayscale bar, Color bar, and depth ruler', () => {
  it('clears all 4 PLAX caliper shafts, left grayscale bar, right depth ruler, Color Doppler bar, and Simpson contour edges', () => {
    const W = 865;
    const H = 685;
    const hud = make2dHud(W, H, '2d', true);
    const baseSt = useSimStore.getInitialState();
    const mkCaliper = (
      id: string,
      mId: string,
      label: string,
      val: number,
      p0: { x: number; y: number },
      p1: { x: number; y: number },
      modality: '2d' | 'color' = '2d',
    ): Measurement => ({
      ...AUTO_META,
      id,
      measurementId: mId,
      kind: 'linear',
      label,
      value: val,
      units: 'cm',
      modality,
      frameId: 10,
      phase: 0.02,
      timeS: 1.18,
      geometry: [p0, p1],
      captureSector: { ...hud.sector },
      createdAt: new Date().toISOString(),
    });

    // 1) Stacked PLAX calipers (real protocol IDs) — verify ALL 4 clear their own shafts + each other
    const plaxCalipers = [
      mkCaliper('m1', 'ivsd', 'SIVd', 1.35, { x: 465, y: 215 }, { x: 448, y: 262 }),
      mkCaliper('m2', 'lv-edd', 'DTDVI', 4.35, { x: 448, y: 262 }, { x: 398, y: 405 }),
      mkCaliper('m3', 'lvpwd', 'PPd', 1.30, { x: 398, y: 405 }, { x: 382, y: 448 }),
      mkCaliper('m4', 'aortic-root', 'Raíz Ao', 3.04, { x: 525, y: 245 }, { x: 528, y: 345 }),
    ];
    const run2d = (msList: Measurement[], mod: '2d' | 'color' = '2d') => {
      const h = make2dHud(W, H, mod, true);
      const st = {
        ...baseSt,
        mode: 'sandbox' as const,
        modality: mod,
        frozen: true,
        measurements: msList,
        reviewMarkers: [],
        teachingArrows: [],
        ui: { ...baseSt.ui, showEcg: true, showSegments: false, showAnatomyLabels: false, showPhysics: false, reviewMode: false },
      };
      const targets: MeasurementChipDeleteTarget[] = [];
      const prevWindow = (globalThis as { window?: unknown }).window;
      (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
      const { canvas } = makeMockCanvas(W, H);
      try {
        drawOverlay(canvas, h, st, [], [], null, null, null, null, null, targets);
      } finally {
        if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
        else (globalThis as { window?: unknown }).window = prevWindow;
      }
      return { targets, hud: h };
    };

    const plaxRes = run2d(plaxCalipers);
    assert.equal(plaxRes.targets.length, 4);
    for (let i = 0; i < plaxRes.targets.length; i++) {
      const t = plaxRes.targets[i]!;
      const box = { left: t.chipLeft, top: t.chipTop, right: t.chipRight, bottom: t.chipBottom };
      const cal = plaxCalipers[i]!;
      assert.equal(
        segIntersectsBox(cal.geometry[0]!, cal.geometry[1]!, box),
        false,
        `PLAX chip ${cal.label} overlapped its own caliper shaft`,
      );
      for (let j = i + 1; j < plaxRes.targets.length; j++) {
        const b = {
          left: plaxRes.targets[j]!.chipLeft,
          top: plaxRes.targets[j]!.chipTop,
          right: plaxRes.targets[j]!.chipRight,
          bottom: plaxRes.targets[j]!.chipBottom,
        };
        assert.equal(boxesOverlap(box, b), false, `PLAX chips ${i} & ${j} overlapped`);
      }
    }

    // 2) Edge-stress 2D calipers right beside the grayscale bar (x=42) and depth ruler (x=790) actively stay clear
    const gs = computeGrayscaleBarGeometry(hud.sector, W, H, false, baseSt.settings.dynamicRangeDb);
    const ruler = sectorDepthRulerEdge(hud.sector, W);
    const rulerLimit = ruler.inward ? ruler.rightX - 44 : ruler.rightX - 4;
    const edgeCalipers = [
      mkCaliper('m-left', 'ivsd', 'SIVd', 1.1, { x: 42, y: gs.by + 20 }, { x: 42, y: gs.by + 45 }),
      mkCaliper('m-right', 'aortic-root', 'Raíz Ao', 3.0, { x: rulerLimit - 10, y: 240 }, { x: rulerLimit - 10, y: 290 }),
    ];
    const edgeRes = run2d(edgeCalipers);
    const leftChip = edgeRes.targets.find((t) => t.measurementId === 'm-left')!;
    const rightChip = edgeRes.targets.find((t) => t.measurementId === 'm-right')!;
    assert.equal(
      boxesOverlap(
        { left: leftChip.chipLeft, top: leftChip.chipTop, right: leftChip.chipRight, bottom: leftChip.chipBottom },
        { left: 0, top: gs.by - 4, right: gs.bx + gs.bw + 26, bottom: gs.by + gs.bh + 18 },
      ),
      false,
      'left-edge 2D chip must clear grayscale bar',
    );
    assert.ok(rightChip.chipRight <= rulerLimit, `right-edge 2D chip (${rightChip.chipRight}) exceeded depth ruler (${rulerLimit})`);

    // 3) Color-mode ar-vena-contracta near Color bar MUST clear Color bar + velocity labels (I1 regression)
    const vc = mkCaliper('m-vc', 'ar-vena-contracta', 'VC IAo', 0.65, { x: 660, y: 180 }, { x: 664, y: 195 }, 'color');
    const colorRes = run2d([vc], 'color');
    const colorBar = computeColorBarGeometry('color', baseSt.color, colorRes.hud.sector, W, H, ruler.rightX, ruler.inward, 0);
    const vcChip = colorRes.targets[0]!;
    assert.equal(
      boxesOverlap(
        { left: vcChip.chipLeft, top: vcChip.chipTop, right: vcChip.chipRight, bottom: vcChip.chipBottom },
        {
          left: colorBar.bx - COLOR_BAR_LABEL_LEFT_PX,
          top: colorBar.by - 14,
          right: colorBar.bx + colorBar.bw + 4,
          bottom: colorBar.by + colorBar.bh + 18,
        },
      ),
      false,
      'Color-mode VC chip must clear Color Doppler bar and velocity labels',
    );

    // 4) Auto Simpson LV contour: chip anchored at basal lateral hinge must NOT cut across bulging LV wall edge (I2 regression)
    const lvContour = Array.from({ length: 24 }, (_, i) => {
      const ang = Math.PI - (i / 23) * Math.PI; // septal hinge (380,360) -> apex (430,170) -> lateral hinge (480,360)
      return { x: 430 + Math.cos(ang) * 58, y: 360 - Math.sin(ang) * 190 };
    });
    const lvMs: Measurement = {
      ...AUTO_META,
      id: 'm-lv-edv',
      measurementId: 'lv-edv',
      kind: 'volume',
      label: 'VTD Simpson',
      value: 121,
      units: 'mL',
      modality: '2d',
      frameId: 10,
      phase: 0.02,
      timeS: 1.18,
      geometry: lvContour,
      captureSector: { ...hud.sector },
      createdAt: new Date().toISOString(),
    };
    const lvRes = run2d([lvMs]);
    const lvChip = lvRes.targets[0]!;
    const lvBox = { left: lvChip.chipLeft, top: lvChip.chipTop, right: lvChip.chipRight, bottom: lvChip.chipBottom };
    for (let i = 0; i + 1 < lvContour.length; i++) {
      assert.equal(
        segIntersectsBox(lvContour[i]!, lvContour[i + 1]!, lvBox),
        false,
        `VTD Simpson chip cut across endocardial contour edge ${i}`,
      );
    }
  });
});

describe('R44-V3: Frozen CW Vmax clears playhead (ecgTop - 11) & DOM-measured bottom-left bar reservation', () => {
  function runStrip(
    modality: 'cw' | 'tdi',
    ms: Measurement,
    topValue: number,
    bottomValue: number,
    mountedFrozenBar?: { left: number; top: number; width: number; height: number },
    examFinished?: boolean,
  ) {
    const W = 865;
    const H = 685;
    const sectorH = 274;
    const stripY = sectorH + 2;
    const stripH = H - stripY - 4;
    const baseSt = useSimStore.getInitialState();
    const ecg = Float64Array.from({ length: 120 }, (_, i) => (i % 2 === 0 ? (i / 2) * 0.02 : i % 40 === 1 ? 0.9 : 0));
    const stripInfo = {
      kind: 'spectral' as const,
      acquisitionId: 1,
      x: 0,
      y: stripY,
      width: W,
      height: stripH,
      columns: W,
      headColumn: 650,
      headTimeS: 1.18,
      topValue,
      bottomValue,
      aliasing: modality !== 'cw',
      secondsPerColumn: 0.004,
      sweepSpeedMmPerS: 50,
      prfHz: modality === 'cw' ? undefined : 650,
      wallFilterMps: modality === 'cw' ? 0.2 : 0.01,
    };
    const hud = {
      frameId: 10,
      width: W,
      height: H,
      phase: 0.65,
      timeS: 1.18,
      beatIndex: 2,
      heartRateBpm: 65,
      simulatedFps: 15,
      frozen: true,
      sector: { apexX: W / 2, apexY: 16, pxPerCm: 15, depthCm: 16, sectorRad: 1.4, invertLR: false, width: W, height: sectorH },
      strip: stripInfo,
      ecg,
      ecgHead: 1.18,
      cineWindow: { startS: 0, endS: 1.18, frameS: 1.18 },
      stats: {},
      acquisition: {
        modality,
        settings: { ...baseSt.settings, depthCm: 16 },
        color: baseSt.color,
        spectral: baseSt.spectral,
        cursorThetaRad: 0,
        gateDepthCm: 10,
        patient: baseSt.patient,
      },
    } as unknown as SimOutput;
    const st = {
      ...baseSt,
      mode: examFinished === undefined ? 'sandbox' as const : 'exam' as const,
      examFinished: examFinished ?? false,
      modality,
      frozen: true,
      measurements: [{ ...ms, captureStrip: stripInfo }],
      reviewMarkers: [],
      teachingArrows: [],
      ui: { ...baseSt.ui, showEcg: true, showSegments: false, showAnatomyLabels: false, showPhysics: false, reviewMode: false },
    };
    const targets: MeasurementChipDeleteTarget[] = [];
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    const { canvas, ops } = makeMockCanvas(W, H, mountedFrozenBar);
    try {
      drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, targets);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    return { chip: targets[0]!, ecgTop: ecgLayoutOf(hud, modality).y, ops };
  }

  it('paints only the editable VTI knots in a blind exam and reveals the label after the edit lock', () => {
    const knots = Array.from({ length: 7 }, (_, i) => ({ x: 330 + 20 * i, y: 410 - 90 * Math.sin(Math.PI * i / 6) }));
    const ms: Measurement = {
      ...AUTO_META, id: 'mv', measurementId: 'mitral-vti', kind: 'vti', label: 'VTI mitral',
      value: 30, units: 'cm', modality: 'cw', frameId: 10, phase: 0.25, timeS: 1.18,
      geometry: knots, editKnots: knots, derived: { meanGradientMmHg: 8 }, createdAt: '',
    };
    const render = (finished: boolean) => {
      const { ops } = runStrip('cw', ms, 2, -2, undefined, finished);
      return {
        handles: ops.filter(op => op.op === 'arc' && op.w === 2.9).map(({ x, y }) => ({ x, y })),
        text: ops.map(op => op.text).filter(Boolean).join(' '),
      };
    };
    const blind = render(false);
    assert.deepEqual(blind.handles, knots);
    assert.match(blind.text, /VTI/);
    assert.doesNotMatch(blind.text, /mitral|a4c|gradiente/i);
    const closed = render(true);
    assert.deepEqual(closed.handles, []);
    assert.match(closed.text, /mitral/i);
  });

  it('forces a deep frozen CW Vmax VAo peak (y = 632) strictly above the frozen playhead tip (ecgTop - 7)', () => {
    const cwVmax: Measurement = {
      ...AUTO_META,
      id: 'm-av-vmax',
      measurementId: 'av-vmax',
      kind: 'velocity',
      label: 'Vmax VAo',
      value: 4.38,
      units: 'm/s',
      modality: 'cw',
      frameId: 10,
      phase: 0.25,
      timeS: 1.18,
      geometry: [{ x: 430, y: 632 }], // Deep peak: old bottomLimit=647 placed chip bottom at 647 (hitting playhead at 642)!
      createdAt: new Date().toISOString(),
    };
    const { chip, ecgTop } = runStrip('cw', cwVmax, 0.5, -5.0);
    assert.ok(
      chip.chipBottom <= ecgTop - 11,
      `deep CW Vmax chip bottom ${chip.chipBottom} did not leave 4px clearance above frozen playhead triangle at ${ecgTop - 7}`,
    );
  });

  it('respects exact mounted DOM .frozen-measure width (both compact 110 px TDI bar and wide 290 px 3-button CW bar)', () => {
    const ePrimeMs: Measurement = {
      ...AUTO_META,
      id: 'm-ep',
      measurementId: 'e-prime-septal',
      kind: 'velocity',
      label: 'e′ sept',
      value: 4.7,
      units: 'cm/s',
      modality: 'tdi',
      frameId: 10,
      phase: 0.65,
      timeS: 1.18,
      geometry: [{ x: 200, y: 610 }], // At x=200: cleared by 110px TDI bar, blocked by 290px 3-button CW bar!
      createdAt: new Date().toISOString(),
    };

    // 1) Compact 1-button TDI bar (left=10, width=105 -> right=115): e′ sept sits cleanly below trough (top >= 616)
    const compact = runStrip('tdi', ePrimeMs, 0.1, -0.1, { left: 10, top: 609, width: 105, height: 32 });
    assert.ok(compact.chip.chipTop >= 616, `expected e′ below trough with compact 105px TDI bar, got top=${compact.chip.chipTop}`);
    assert.ok(compact.chip.chipBottom < compact.ecgTop - 7);

    // 2) Wide 3-button CW bar (left=10, width=285 -> right=295): chip must NOT overlap the 3rd button!
    const wide = runStrip('tdi', ePrimeMs, 0.1, -0.1, { left: 10, top: 609, width: 285, height: 32 });
    assert.equal(
      boxesOverlap(
        { left: wide.chip.chipLeft, top: wide.chip.chipTop, right: wide.chip.chipRight, bottom: wide.chip.chipBottom },
        { left: 10, top: 609, right: 295, bottom: 641 },
      ),
      false,
      'chip must clear 3rd button of wide 285px mounted .frozen-measure bar',
    );
  });
});
