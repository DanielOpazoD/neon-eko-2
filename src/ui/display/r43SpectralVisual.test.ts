import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import { Structure } from '@/simulator/anatomy/tissue';
import type { SimOutput } from '@/simulator/core/protocol';
import { labelsClearOf } from '@/ui/cutMap';
import { ecgLayoutOf } from '@/ui/ecgTrace';
import {
  SPECTRAL_SCALE_COL_PX,
  sectorDepthRulerEdge,
  type ActiveDopplerControl,
} from './dopplerScaleHandles';
import { SPECTRAL_CHIP_RIGHT_MARGIN_PX, drawOverlay } from './overlayDraw';

interface Op {
  op: 'roundRect' | 'fillText' | 'stroke' | 'moveTo' | 'lineTo';
  x?: number;
  y?: number;
  x1?: number;
  y1?: number;
  w?: number;
  h?: number;
  text?: string;
  dash?: number[];
  strokeStyle?: string;
  fillStyle?: string;
}

function makeMockCanvas(width = 865, height = 685) {
  const ops: Op[] = [];
  let fillStyle = '#000';
  let strokeStyle = '#000';
  let lineDash: number[] = [];
  const dashStack: number[][] = [];
  let lastMove: { x: number; y: number } | null = null;
  let lastLine: { x: number; y: number } | null = null;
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
      lastMove = null;
      lastLine = null;
    },
    closePath() {},
    moveTo(x: number, y: number) {
      lastMove = { x, y };
      ops.push({ op: 'moveTo', x, y });
    },
    lineTo(x: number, y: number) {
      lastLine = { x, y };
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
        x1: lastLine?.x,
        y1: lastLine?.y,
        dash: [...lineDash],
        strokeStyle,
      });
    },
    arc() {},
    roundRect(x: number, y: number, w: number, h: number) {
      ops.push({ op: 'roundRect', x, y, w, h, fillStyle });
    },
    fillText(text: string, x: number, y: number) {
      ops.push({ op: 'fillText', text, x, y, fillStyle });
    },
    strokeText() {},
    // Match real MIN_CANVAS_FONT_PX = 12 JetBrains Mono advance (~0.6 em = 7.2 px/char)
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

  const canvas = {
    width,
    height,
    getBoundingClientRect: () => ({ width, height, left: 0, top: 0, right: width, bottom: height }),
    getContext: () => ctx,
  } as unknown as HTMLCanvasElement;

  return { canvas, ops };
}

function drawSpectralScene(opts: {
  modality: 'pw' | 'cw' | 'tdi';
  topValue: number;
  bottomValue: number;
  W?: number;
  H?: number;
  depthCm?: number;
  apexY?: number;
  pxPerCm?: number;
  aliasing?: boolean;
  showEcg?: boolean;
  frozen?: boolean;
  cursorThetaRad?: number;
  gateDepthCm?: number;
  invertLR?: boolean;
  flowAngleDeg?: number;
  hprf?: boolean;
  sweepSpeedMmPerS?: number;
  prfHz?: number;
  activeDopplerControl?: ActiveDopplerControl | null;
}) {
  const W = opts.W ?? 865;
  const H = opts.H ?? 685;
  const sectorH = Math.round(H * 0.4);
  const stripY = sectorH + 2;
  const stripH = H - stripY - 4; // Real stripEngine geometry: stripY + stripH = H - 4
  const depthCm = opts.depthCm ?? 16;
  const apexY = opts.apexY ?? 16;
  const pxPerCm = opts.pxPerCm ?? Math.max(8, (sectorH - apexY - 8) / depthCm);
  const baseSt = useSimStore.getInitialState();
  const ecg = Float64Array.from({ length: 120 }, (_, i) => (i % 2 === 0 ? (i / 2) * 0.02 : i % 40 === 1 ? 0.9 : 0));
  const cursorTheta = opts.cursorThetaRad ?? 0;
  const gateDepth = opts.gateDepthCm ?? 10;
  const showEcg = opts.showEcg ?? true;
  const aliasing = opts.aliasing ?? opts.modality !== 'cw';
  const sector = {
    apexX: W / 2,
    apexY,
    pxPerCm,
    depthCm,
    sectorRad: 1.4,
    invertLR: opts.invertLR ?? false,
    width: W,
    height: sectorH,
  };
  const hud = {
    frameId: 1,
    width: W,
    height: H,
    phase: 0.2,
    timeS: 1.18,
    beatIndex: 1,
    heartRateBpm: 65,
    simulatedFps: 17,
    frozen: Boolean(opts.frozen),
    sector,
    gate:
      opts.flowAngleDeg !== undefined
        ? {
            structure: Structure.LvCavity,
            flowPresent: true,
            flowAngleDeg: opts.flowAngleDeg,
            phaseAngleDeg: null,
            peakFlowStructure: Structure.LvCavity,
            depthCm: gateDepth,
          }
        : null,
    strip: {
      kind: 'spectral',
      x: 0,
      y: stripY,
      width: W,
      height: stripH,
      columns: W,
      headColumn: 400,
      headTimeS: 1.18,
      topValue: opts.topValue,
      bottomValue: opts.bottomValue,
      aliasing,
      secondsPerColumn: 0.004,
      sweepSpeedMmPerS: opts.sweepSpeedMmPerS ?? 50,
      prfHz: opts.modality === 'cw' ? undefined : (opts.prfHz ?? (opts.hprf ? 26000 : 6500)),
      wallFilterMps: opts.modality === 'cw' ? 0.2 : opts.modality === 'tdi' ? 0.01 : 0.08,
      hprfActive: Boolean(opts.hprf),
    },
    ecg,
    ecgHead: 1.18,
    cineWindow: { startS: 0, endS: 1.18, frameS: 1.18 },
    stats: {},
    acquisition: {
      modality: opts.modality,
      settings: { ...baseSt.settings, depthCm, invertLR: opts.invertLR ?? false },
      color: baseSt.color,
      spectral: { ...baseSt.spectral, hprf: Boolean(opts.hprf) },
      cursorThetaRad: cursorTheta,
      gateDepthCm: gateDepth,
      patient: baseSt.patient,
    },
  } as unknown as SimOutput;
  const st = {
    ...baseSt,
    mode: 'sandbox' as const,
    modality: opts.modality,
    frozen: Boolean(opts.frozen),
    cursorThetaRad: cursorTheta,
    gateDepthCm: gateDepth,
    settings: { ...baseSt.settings, depthCm, invertLR: opts.invertLR ?? false },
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
    drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, undefined, null, opts.activeDopplerControl ?? null);
  } finally {
    if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
    else (globalThis as { window?: unknown }).window = prevWindow;
  }
  const ecgTop = ecgLayoutOf(hud, opts.modality).y;
  const ruler = sectorDepthRulerEdge(sector, W);
  return { ops, W, H, stripY, stripH, ecgTop, apexX: W / 2, ruler };
}

describe('R43-V1: Spectral strip contrast badges, 12px mono scale clearance, and frozen ECG safety', () => {
  it('keeps 8-char velocity pills inside scaleLeft/chip margin, clears frozen playhead, and stops hairlines + all ASE ticks left of pills', () => {
    const cases = [
      { modality: 'pw' as const, top: 1.0, bot: -1.0, hprf: false, header: 'PW  50 mm/s  PRF 6.5 kHz  WF 8 cm/s', skipBot: '-100' },
      { modality: 'pw' as const, top: 3.0, bot: -3.0, hprf: true, sweep: 100, header: 'HPRF  100 mm/s  PRF 26.0 kHz  WF 8 cm/s', skipBot: '-300' },
      { modality: 'pw' as const, top: 0.0, bot: -1.5, hprf: false, header: 'PW  50 mm/s  PRF 6.5 kHz  WF 8 cm/s', skipBot: '-150' },
      { modality: 'tdi' as const, top: 0.2, bot: -0.2, hprf: false, header: 'TDI  50 mm/s  PRF 6.5 kHz  WF 1 cm/s', skipBot: '-20' },
      { modality: 'cw' as const, top: 6.0, bot: -6.0, hprf: false, header: 'CW  50 mm/s  WF 20 cm/s', skipBot: '-6' },
      { modality: 'cw' as const, top: 5.0, bot: 0.0, hprf: false, header: 'CW  50 mm/s  WF 20 cm/s', skipBot: null },
    ];

    for (const c of cases) {
      const { ops, W, stripY, ecgTop } = drawSpectralScene({
        modality: c.modality,
        topValue: c.top,
        bottomValue: c.bot,
        hprf: c.hprf,
        sweepSpeedMmPerS: c.sweep,
        frozen: true,
      });
      const scaleLeft = W - SPECTRAL_SCALE_COL_PX;
      const chipRightLimit = W - SPECTRAL_CHIP_RIGHT_MARGIN_PX;

      // Top-left spectral header gets a 17px dark-glass rounded badge fitting the full measured text (including long HPRF)
      const hIdx = ops.findIndex((o) => o.op === 'fillText' && o.text === c.header);
      assert.ok(hIdx > 0, `expected header "${c.header}"`);
      const hBadge = ops.slice(0, hIdx).findLast((o) => o.op === 'roundRect' && o.x === 5 && o.y === stripY + 3);
      assert.ok(hBadge && hBadge.h === 17 && hBadge.w! >= Math.ceil(c.header.length * 7.2) + 12);

      // Right-edge velocity pills stay inside scaleLeft (and right of chipRightLimit), clear W - 5 ticks,
      // stay strictly above the frozen ECG playhead triangle (ecgTop - 7), and never overlap vertically
      const velPills = ops.filter(
        (o) => o.op === 'roundRect' && (o.y ?? 0) >= stripY && (o.x ?? 0) > W - 90 && o.h === 14,
      );
      assert.ok(velPills.length >= 3, `expected right-edge velocity pills for ${c.header}`);
      let prevBottom = -Infinity;
      for (const p of velPills) {
        assert.ok(p.x! >= scaleLeft, `velocity pill left ${p.x} spilled left of scaleLeft ${scaleLeft} (${c.header})`);
        assert.ok(p.x! > chipRightLimit, `velocity pill left ${p.x} invaded chip margin ${chipRightLimit}`);
        assert.ok(p.x! + p.w! <= W - 6, `velocity pill right ${p.x! + p.w!} overlapped W - 5 tick`);
        assert.ok(
          p.y! + p.h! < ecgTop - 7,
          `velocity pill bottom ${p.y! + p.h!} overlapped frozen playhead tip at ${ecgTop - 7}`,
        );
        assert.ok(p.y! >= prevBottom, `velocity pills overlapped vertically (${p.y} < ${prevBottom})`);
        prevBottom = p.y! + p.h!;
      }

      if (c.skipBot) {
        assert.ok(
          !ops.some((o) => o.op === 'fillText' && o.text === c.skipBot),
          `ECG-occluded non-zero label "${c.skipBot}" should be omitted`,
        );
      } else {
        const zeroText = ops.find((o) => o.op === 'fillText' && o.text === '0' && (o.y ?? 0) >= stripY);
        assert.ok(zeroText && zeroText.y! + 7 < ecgTop - 7, 'shifted bottom 0 baseline must stay clear of frozen playhead');
      }

      // Dashed horizontal hairlines and ALL ASE baseline ticks (both 200 ms minor and 1000 ms major) stop left of pills
      const offendingHairlines = ops.filter(
        (o) => o.op === 'stroke' && o.dash?.length === 2 && (o.y ?? 0) >= stripY && (o.x1 ?? 0) > scaleLeft,
      );
      assert.equal(offendingHairlines.length, 0, 'dashed velocity hairlines must stop at or left of scaleLeft');
      const offendingBaselineTicks = ops.filter(
        (o) =>
          o.op === 'stroke' &&
          (o.strokeStyle?.includes('220,175') || o.strokeStyle?.includes('190,145')) &&
          (o.y ?? 0) >= stripY &&
          (o.x ?? 0) >= scaleLeft - 2,
      );
      assert.equal(offendingBaselineTicks.length, 0, 'all 200ms & 1000ms ASE baseline ticks must stop left of scaleLeft');
    }

    // Short strip (H = 360, CW 5..0 m/s): tick "1" must NEVER stack on top of clamped "0" (regression for pillY === zeroPillTop)
    const shortAr = drawSpectralScene({ modality: 'cw', topValue: 5.0, bottomValue: 0.0, H: 360 });
    const shortPills = shortAr.ops.filter(
      (o) => o.op === 'roundRect' && (o.y ?? 0) >= shortAr.stripY && (o.x ?? 0) > shortAr.W - 90 && o.h === 14,
    );
    for (let i = 1; i < shortPills.length; i++) {
      assert.ok(
        shortPills[i]!.y! >= shortPills[i - 1]!.y! + shortPills[i - 1]!.h!,
        `short-strip pills ${i - 1}/${i} overlapped (${shortPills[i]!.y} vs ${shortPills[i - 1]!.y! + shortPills[i - 1]!.h!})`,
      );
    }
    assert.ok(shortAr.ops.some((o) => o.op === 'fillText' && o.text === '0' && (o.y ?? 0) >= shortAr.stripY));

    // Active drag transient pill stays clear of ECG and left of scale column
    const drag = drawSpectralScene({
      modality: 'cw',
      topValue: 5.0,
      bottomValue: 0.0,
      activeDopplerControl: { id: 'spectral-baseline', dragging: true },
    });
    const dragText = drag.ops.find((o) => o.op === 'fillText' && o.text?.includes('Base'));
    assert.ok(dragText && dragText.y! + 9 <= drag.ecgTop, 'drag transient pill must stay above ECG band');
    assert.ok(dragText.x! < drag.W - SPECTRAL_SCALE_COL_PX, 'drag transient pill must stay left of scale column');

    // With ECG disabled, bottom-most non-zero label (-100) renders normally
    const noEcg = drawSpectralScene({ modality: 'pw', topValue: 1.0, bottomValue: -1.0, showEcg: false });
    assert.ok(noEcg.ops.some((o) => o.op === 'fillText' && o.text === '-100'));
  });
});

describe('R43-V2: Non-obstructing θ flow-angle badge (continuous ramp, Zoom 2×, invertLR, real depth ruler)', () => {
  it('smoothly ramps proximal without jumping at 5 cm, flips outward, stays beam-coupled in 2× zoom, and clears depth ruler', () => {
    // 1) Smooth continuous ramp across gateDepth = 4.95 -> 5.05 cm (no abrupt jump!)
    const g495 = drawSpectralScene({ modality: 'pw', topValue: 1, bottomValue: -1, gateDepthCm: 4.95, flowAngleDeg: 5 });
    const g505 = drawSpectralScene({ modality: 'pw', topValue: 1, bottomValue: -1, gateDepthCm: 5.05, flowAngleDeg: 5 });
    const y495 = g495.ops.find((o) => o.op === 'fillText' && o.text === 'θ 5°')!.y!;
    const y505 = g505.ops.find((o) => o.op === 'fillText' && o.text === 'θ 5°')!.y!;
    assert.ok(Math.abs(y505 - y495) < 5, `expected continuous ramp across 5 cm, jumped ${Math.abs(y505 - y495)} px`);

    // 2) Septal/lateral outward flip + invertLR geometric invariance
    const leftBeam = drawSpectralScene({ modality: 'tdi', topValue: 0.2, bottomValue: -0.2, cursorThetaRad: -0.18, gateDepthCm: 10, flowAngleDeg: 5 });
    const leftBadge = leftBeam.ops.find((o) => o.op === 'fillText' && o.text === 'θ 5°')!;
    assert.ok(leftBadge.x! < leftBeam.apexX - 18, 'left-tilted beam badge placed outward left');

    const rightBeam = drawSpectralScene({ modality: 'tdi', topValue: 0.2, bottomValue: -0.2, cursorThetaRad: 0.28, gateDepthCm: 10, flowAngleDeg: 6 });
    const rightBadge = rightBeam.ops.find((o) => o.op === 'fillText' && o.text === 'θ 6°')!;
    assert.ok(rightBadge.x! > rightBeam.apexX + 20, 'right-tilted beam badge placed outward right');

    const mirrored = drawSpectralScene({ modality: 'tdi', topValue: 0.2, bottomValue: -0.2, cursorThetaRad: 0.28, gateDepthCm: 10, invertLR: true, flowAngleDeg: 6 });
    const mirBadge = mirrored.ops.find((o) => o.op === 'fillText' && o.text === 'θ 6°')!;
    assert.ok(mirBadge.x! < mirrored.apexX - 20, 'invertLR flips outward side geometrically');

    // 3) Zoom HD 2× (apexY = -232, pxPerCm = 32): badge stays coupled beside the visible beam (not off-axis at top!)
    const zoom = drawSpectralScene({
      modality: 'pw',
      topValue: 1,
      bottomValue: -1,
      apexY: -232,
      pxPerCm: 32,
      cursorThetaRad: 0.25,
      gateDepthCm: 10,
      flowAngleDeg: 7,
    });
    const zoomTextIdx = zoom.ops.findIndex((o) => o.op === 'fillText' && o.text === 'θ 7°');
    const zoomBox = zoom.ops.slice(0, zoomTextIdx).findLast((o) => o.op === 'roundRect')!;
    const beamXAtBadgeY = zoom.apexX + ((zoomBox.y! + zoomBox.h! / 2 - -232) * Math.tan(0.25));
    assert.ok(
      zoomBox.x! >= beamXAtBadgeY + 6 || zoomBox.x! + zoomBox.w! <= beamXAtBadgeY - 6,
      `under 2× zoom, badge [${zoomBox.x}, ${zoomBox.x! + zoomBox.w!}] must not sit on top of beam x=${beamXAtBadgeY}`,
    );

    // 4) Real sectorDepthRulerEdge clearance (both outward at 865×480 depth=8 AND inward at 380×685)
    const outward = drawSpectralScene({
      modality: 'pw',
      topValue: 1,
      bottomValue: -1,
      W: 865,
      H: 480,
      depthCm: 8,
      cursorThetaRad: 0.68,
      gateDepthCm: 5.0,
      flowAngleDeg: 8,
    });
    const outIdx = outward.ops.findIndex((o) => o.op === 'fillText' && o.text === 'θ 8°');
    const outBox = outward.ops.slice(0, outIdx).findLast((o) => o.op === 'roundRect')!;
    assert.ok(
      outBox.x! + outBox.w! <= outward.ruler.rightX - 4,
      `outward badge right ${outBox.x! + outBox.w!} overlapped depth ruler at ${outward.ruler.rightX}`,
    );

    const inward = drawSpectralScene({
      modality: 'pw',
      topValue: 1,
      bottomValue: -1,
      W: 380,
      H: 685,
      depthCm: 16,
      cursorThetaRad: 0.55,
      gateDepthCm: 8,
      flowAngleDeg: 9,
    });
    const inIdx = inward.ops.findIndex((o) => o.op === 'fillText' && o.text === 'θ 9°');
    const inBox = inward.ops.slice(0, inIdx).findLast((o) => o.op === 'roundRect')!;
    assert.ok(
      inBox.x! + inBox.w! <= inward.ruler.rightX - 40,
      `inward badge right ${inBox.x! + inBox.w!} overlapped inward depth numeral near ${inward.ruler.rightX}`,
    );
  });
});

describe('R43-V3: CutMap eliminates duplicate structure label matching PW/TDI gate tag', () => {
  it('drops duplicate cavity label with identical text to gate tag while preserving distinct nearby structures', () => {
    const measure = (t: string) => ({ w: t.length * 7.2, h: 12 });
    const tag = { text: 'VI', x: 80, y: 110 };
    const labels = [
      { id: Structure.LvCavity, text: 'VI', x: 82, y: 74 },
      { id: Structure.LaCavity, text: 'AI', x: 82, y: 140 },
      { id: Structure.RvCavity, text: 'VD', x: 40, y: 90 },
    ];
    assert.deepEqual(
      labelsClearOf(labels, tag, measure).map((l) => l.text),
      ['AI', 'VD'],
    );
    assert.deepEqual(
      labelsClearOf(labels, { text: 'TSVI', x: 80, y: 110 }, measure).map((l) => l.text),
      ['VI', 'AI', 'VD'],
    );
  });
});
