import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { DEFAULT_ACQUISITION, polarSpecFor, type ImagingModality } from '@/simulator/renderer/types';
import {
  classifyAutoActionNotice,
  defaultOpenAutoGroups,
  initialGroupOpenState,
  nextGroupOpenState,
  noticeAutoDismissMs,
  OK_NOTICE_MS,
  OneClickAutoHub,
} from '../console/MeasureTab';
import { SPECTRAL_SCALE_COL_PX } from './dopplerScaleHandles';
import { editableVertexCount } from './measurementEdit';
import {
  buildSpectralEnvelopeObstacles,
  computeValueChipLayout,
  computeVerticalExcursionCaliper,
  drawOverlay,
  MMODE_CHIP_RIGHT_MARGIN_PX,
  SPECTRAL_CHIP_RIGHT_MARGIN_PX,
  stripRightScaleMargin,
  type ChipBox,
  type MeasurementChipDeleteTarget,
} from './overlayDraw';

function boxesOverlap(a: ChipBox, b: ChipBox, pad = 0): boolean {
  return (
    a.left < b.right + pad &&
    a.right > b.left - pad &&
    a.top < b.bottom + pad &&
    a.bottom > b.top - pad
  );
}

interface RecordedStroke {
  style: string;
  lineWidth: number;
  dash: number[];
  points: Array<{ x: number; y: number }>;
  segments: Array<[ { x: number; y: number }, { x: number; y: number } ]>;
}

function makeMockCanvas(charPx = 6.2): {
  canvas: HTMLCanvasElement;
  strokes: RecordedStroke[];
  texts: Array<{ text: string; x: number; y: number }>;
} {
  const strokes: RecordedStroke[] = [];
  const texts: Array<{ text: string; x: number; y: number }> = [];
  let curPts: Array<{ x: number; y: number }> = [];
  let curSegs: Array<[{ x: number; y: number }, { x: number; y: number }]> = [];
  let pen: { x: number; y: number } | null = null;
  let dash: number[] = [];

  const ctx = {
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    lineJoin: 'miter',
    lineCap: 'butt',
    setTransform() {},
    clearRect() {},
    save() {},
    restore() {},
    clip() {},
    setLineDash(d: number[]) {
      dash = [...d];
    },
    rect() {},
    arc() {},
    roundRect() {},
    closePath() {},
    strokeRect() {},
    strokeText() {},
    fill() {},
    fillRect() {},
    measureText(t: string) {
      return { width: t.length * charPx };
    },
    beginPath() {
      curPts = [];
      curSegs = [];
      pen = null;
    },
    moveTo(x: number, y: number) {
      pen = { x, y };
      curPts.push(pen);
    },
    lineTo(x: number, y: number) {
      const next = { x, y };
      if (pen) curSegs.push([pen, next]);
      pen = next;
      curPts.push(next);
    },
    stroke() {
      strokes.push({
        style: String(this.strokeStyle),
        lineWidth: this.lineWidth,
        dash: [...dash],
        points: [...curPts],
        segments: [...curSegs],
      });
    },
    fillText(text: string, x: number, y: number) {
      texts.push({ text, x, y });
    },
  };
  const canvas = {
    width: 0,
    height: 0,
    parentElement: null,
    getContext() {
      return ctx;
    },
  } as unknown as HTMLCanvasElement;
  Object.assign(ctx, { canvas });
  return { canvas, strokes, texts };
}

function makeStripHudAndStore(opts: {
  modality: ImagingModality;
  stripKind: 'spectral' | 'm-mode';
  W?: number;
  H?: number;
  sectorH?: number;
  topValue: number;
  bottomValue: number;
  showEcg?: boolean;
  measurements: Measurement[];
  headColumn?: number;
}) {
  const W = opts.W ?? 792;
  const H = opts.H ?? 640;
  const sectorH = opts.sectorH ?? 300;
  const baseSt = useSimStore.getInitialState();
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
  const sector = computeSectorMapping(spec, W, sectorH, false, 1);
  const strip = {
    kind: opts.stripKind,
    x: 0,
    y: sectorH,
    width: W,
    height: H - sectorH,
    columns: W,
    headColumn: opts.headColumn ?? 60,
    headTimeS: 10,
    secondsPerColumn: 2 / W,
    topValue: opts.topValue,
    bottomValue: opts.bottomValue,
    acquisitionId: 7,
    sweepSpeedMmPerS: 50,
    aliasing: opts.modality === 'pw' || opts.modality === 'tdi',
  };
  const acquisition = {
    modality: opts.modality,
    settings: DEFAULT_ACQUISITION,
    color: baseSt.color,
    spectral: baseSt.spectral,
    cursorThetaRad: 0,
    gateDepthCm: 8,
    patient: baseSt.patient,
    stripAcquisitionId: 7,
  } as unknown as FrameAcquisition;
  const ecg = opts.showEcg
    ? Float64Array.from([8.0, 0.1, 8.5, 0.9, 9.0, 0.1, 9.5, 0.8, 10.0, 0.1])
    : new Float64Array(0);
  const hud = {
    width: W,
    height: H,
    frozen: true,
    frameId: 42,
    sector: { ...sector, x: 0, y: 0 },
    strip,
    ecg,
    ecgHead: 10,
    cineWindow: { startS: 8, endS: 10, frameS: 10 },
    stats: { lines: spec.lines },
    acquisition,
  } as unknown as SimOutput;
  const measurements = opts.measurements.map((m) => ({
    ...m,
    captureStrip: m.captureStrip ?? strip,
    acquisition: m.acquisition ?? acquisition,
  }));
  const st = {
    ...baseSt,
    mode: 'sandbox' as const,
    modality: opts.modality,
    activeTool: 'none' as const,
    measurements,
    reviewMarkers: [],
    teachingArrows: [],
    ui: {
      ...baseSt.ui,
      showEcg: Boolean(opts.showEcg),
      showSegments: false,
      showAnatomyLabels: false,
      showPhysics: false,
      reviewMode: false,
    },
  };
  return { hud, st, strip };
}

function makeMeasurement(over: Partial<Measurement> & Pick<Measurement, 'id' | 'kind' | 'label' | 'value' | 'units' | 'modality' | 'geometry'>): Measurement {
  return {
    measurementId: null,
    technique: null,
    sourceViewId: 'a5c',
    viewScore: 95,
    frameId: 42,
    phase: 0.2,
    timeS: 10,
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
    ...over,
  };
}

function openGroupsFromHtml(html: string): string[] {
  return [...html.matchAll(/<details class="auto-group" data-auto-group="([^"]+)"([^>]*)>/g)]
    .filter((m) => /\bopen(?:="")?/.test(m[2] ?? ''))
    .map((m) => m[1]!);
}

describe('R30.4 — Modality + View-aware defaultOpenAutoGroups and user toggle preservation', () => {
  it('opens only the single clinically pertinent auto group (or none on PSAX-PM / other views)', () => {
    assert.deepEqual(defaultOpenAutoGroups('plax', '2d'), ['plax']);
    assert.deepEqual(defaultOpenAutoGroups('plax', 'm-mode'), ['plax']);

    // A4C / A2C split cleanly by modality: 2D/Color/M-mode -> LV volumes; PW/TDI/CW -> diastole
    for (const view of ['a4c', 'a2c'] as const) {
      assert.deepEqual(defaultOpenAutoGroups(view, '2d'), ['lv']);
      assert.deepEqual(defaultOpenAutoGroups(view, 'color'), ['lv']);
      assert.deepEqual(defaultOpenAutoGroups(view, 'm-mode'), ['lv']);
      assert.deepEqual(defaultOpenAutoGroups(view, 'cmm'), ['lv']);
      assert.deepEqual(defaultOpenAutoGroups(view, 'pw'), ['diastole']);
      assert.deepEqual(defaultOpenAutoGroups(view, 'tdi'), ['diastole']);
      assert.deepEqual(defaultOpenAutoGroups(view, 'cw'), ['diastole']);
    }

    assert.deepEqual(defaultOpenAutoGroups('a5c', '2d'), ['lvot']);
    assert.deepEqual(defaultOpenAutoGroups('a5c', 'cw'), ['lvot']);
    assert.deepEqual(defaultOpenAutoGroups('a3c', 'pw'), ['lvot']);

    assert.deepEqual(defaultOpenAutoGroups('rv-focused', '2d'), ['rv']);
    assert.deepEqual(defaultOpenAutoGroups('rv-focused', 'm-mode'), ['rv']);
    assert.deepEqual(defaultOpenAutoGroups('psax-av', 'pw'), ['rv']);
    assert.deepEqual(defaultOpenAutoGroups('subcostal-ivc', '2d'), ['rv']);

    // Views without a dedicated 1-click group start cleanly collapsed
    for (const view of ['psax-pm', 'psax-mv', 'subcostal-4c', 'suprasternal-arch', null] as const) {
      assert.deepEqual(defaultOpenAutoGroups(view, '2d'), [], `expected [] for ${String(view)}`);
      assert.deepEqual(defaultOpenAutoGroups(view, 'color'), [], `expected [] for ${String(view)} in color`);
    }
  });

  it('renders OneClickAutoHub with fresh views cleanly collapsed (no duplicate En [Vista] buttons) and opens measured/running groups', () => {
    const renderHub = (
      viewId: string | null,
      modality: ImagingModality,
      runningActionId: 'tapse' | 'lv-a4c' | 'mitral-ea' | null = null,
    ) =>
      renderToStaticMarkup(
        createElement(OneClickAutoHub, {
          measurements: [],
          modality,
          currentViewId: viewId,
          displayedFrameId: null,
          cineWindow: null,
          showViewFeedback: true,
          showIdentity: true,
          measureAtSample: false,
          truth: null,
          closed: false,
          runningActionId,
          onRun: () => {},
          onInspect: () => {},
        }),
      );

    assert.deepEqual(openGroupsFromHtml(renderHub('psax-pm', '2d')), []);
    assert.deepEqual(openGroupsFromHtml(renderHub('psax-pm', '2d', 'tapse')), ['rv']);
    assert.deepEqual(openGroupsFromHtml(renderHub('a4c', '2d')), []);
    assert.deepEqual(openGroupsFromHtml(renderHub('a4c', '2d', 'lv-a4c')), ['lv']);
    assert.deepEqual(openGroupsFromHtml(renderHub('a4c', 'pw')), []);
    assert.deepEqual(openGroupsFromHtml(renderHub('a4c', 'pw', 'mitral-ea')), ['diastole']);
  });

  it('preserves explicit user toggles until view or clinically pertinent modality group changes', () => {
    const start = initialGroupOpenState('a4c', '2d', null, false);
    assert.deepEqual(start, { plax: false, lv: true, lvot: false, diastole: false, rv: false });

    // User manually opens `rv` and closes `lv`
    const userCustom = { ...start, lv: false, rv: true };

    // Re-render on same view/modality or irrelevant modality flip (2D -> Color on A4C) preserves manual toggles
    const sameContext = nextGroupOpenState(
      userCustom,
      { viewId: 'a4c', modality: '2d', runningActionId: null, measureAtSample: false },
      { viewId: 'a4c', modality: 'color', runningActionId: null, measureAtSample: false },
    );
    assert.equal(sameContext, userCustom);

    // Switching A4C from 2D to PW changes default group (lv -> diastole), cleanly focusing diastole
    const switchedToPw = nextGroupOpenState(
      userCustom,
      { viewId: 'a4c', modality: '2d', runningActionId: null, measureAtSample: false },
      { viewId: 'a4c', modality: 'pw', runningActionId: null, measureAtSample: false },
    );
    assert.deepEqual(switchedToPw, { plax: false, lv: false, lvot: false, diastole: true, rv: false });

    // User manually opens `lv` while in PW, then switches PW -> TDI (both map to diastole): preserves toggle
    const pwWithManualLv = { ...switchedToPw, lv: true };
    const pwToTdi = nextGroupOpenState(
      pwWithManualLv,
      { viewId: 'a4c', modality: 'pw', runningActionId: null, measureAtSample: false },
      { viewId: 'a4c', modality: 'tdi', runningActionId: null, measureAtSample: false },
    );
    assert.equal(pwToTdi, pwWithManualLv);

    // Switching to PSAX-PM collapses all groups cleanly
    const toPsaxPm = nextGroupOpenState(
      pwWithManualLv,
      { viewId: 'a4c', modality: 'tdi', runningActionId: null, measureAtSample: false },
      { viewId: 'psax-pm', modality: '2d', runningActionId: null, measureAtSample: false },
    );
    assert.deepEqual(toPsaxPm, { plax: false, lv: false, lvot: false, diastole: false, rv: false });
  });
});

describe('R30.4 — Transient success auto-dismiss vs persistent error/caveat notices', () => {
  it('auto-dismisses pure success notices after ~4.5 s and keeps errors & technique caveats persistent', () => {
    assert.equal(OK_NOTICE_MS, 4500);

    const okNotice = classifyAutoActionNotice({ ok: true, message: 'VTI VAo: 96.2 cm.' }, null);
    assert.equal(okNotice.kind, 'ok');
    assert.equal(noticeAutoDismissMs(okNotice), 4500);

    const warnNotice = classifyAutoActionNotice(
      { ok: true, message: 'VTI TSVI: 18.2 cm.' },
      { level: 'warn', label: 'Revisar técnica', detail: 'Ángulo Doppler > 20°.' },
    );
    assert.equal(warnNotice.kind, 'review');
    assert.match(warnNotice.text, /Revisar técnica/);
    assert.equal(noticeAutoDismissMs(warnNotice), null);

    const invalidNotice = classifyAutoActionNotice(
      { ok: true, message: 'VTI TSVI: 18.2 cm.' },
      { level: 'invalid', label: 'Técnica no válida', detail: 'Muestra fuera del TSVI.' },
    );
    assert.equal(invalidNotice.kind, 'review');
    assert.equal(noticeAutoDismissMs(invalidNotice), null);

    const errNotice = classifyAutoActionNotice({ ok: false, message: 'Sin señal Doppler.' }, null);
    assert.equal(errNotice.kind, 'err');
    assert.equal(noticeAutoDismissMs(errNotice), null);
    assert.equal(noticeAutoDismissMs(null), null);
  });
});

describe('R30.4 — Spectral envelope & right-edge velocity scale protection in overlayDraw', () => {
  it('reserves right-edge velocity scale margin on PW mitral E/A so right-most chip never collides with 60 cm/s axis', () => {
    assert.ok(
      SPECTRAL_CHIP_RIGHT_MARGIN_PX >= SPECTRAL_SCALE_COL_PX,
      'spectral chip right margin must cover the interactive velocity scale column',
    );
    assert.equal(stripRightScaleMargin('spectral'), SPECTRAL_CHIP_RIGHT_MARGIN_PX);
    assert.equal(stripRightScaleMargin('m-mode'), MMODE_CHIP_RIGHT_MARGIN_PX);

    // Reproduce 07_pw_mitral_ea.png: A wave near the right edge of a 792 px canvas
    const W = 792;
    const H = 640;
    const eMs = makeMeasurement({
      id: 'm-e',
      measurementId: 'mitral-e',
      kind: 'velocity',
      label: 'Onda E mitral',
      value: 0.82,
      units: 'm/s',
      modality: 'pw',
      geometry: [{ x: 540, y: 390 }],
    });
    const aMs = makeMeasurement({
      id: 'm-a',
      measurementId: 'mitral-a',
      kind: 'velocity',
      label: 'Onda A mitral',
      value: 0.51,
      units: 'm/s',
      modality: 'pw',
      geometry: [{ x: 695, y: 440 }],
    });
    const dtMs = makeMeasurement({
      id: 'm-dt',
      measurementId: 'mitral-dt',
      kind: 'time',
      label: 'TD E',
      value: 185,
      units: 'ms',
      modality: 'pw',
      geometry: [
        { x: 540, y: 390 },
        { x: 585, y: 455 },
        { x: 625, y: 520 },
      ],
    });
    const { hud, st } = makeStripHudAndStore({
      modality: 'pw',
      stripKind: 'spectral',
      W,
      H,
      topValue: 1.2,
      bottomValue: -0.4,
      showEcg: true,
      measurements: [eMs, aMs, dtMs],
    });

    const targets: MeasurementChipDeleteTarget[] = [];
    const { canvas } = makeMockCanvas();
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    try {
      drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, targets);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }

    assert.equal(targets.length, 3);
    const maxAllowedRight = W - SPECTRAL_CHIP_RIGHT_MARGIN_PX;
    const boxes: ChipBox[] = targets.map((t) => ({
      left: t.chipLeft,
      top: t.chipTop,
      right: t.chipRight,
      bottom: t.chipBottom,
    }));
    for (const [idx, b] of boxes.entries()) {
      assert.ok(
        b.right <= maxAllowedRight,
        `chip ${targets[idx]!.measurementId} right=${b.right} collided with velocity scale (max ${maxAllowedRight})`,
      );
      assert.ok(b.bottom <= H - 38, `chip ${targets[idx]!.measurementId} bottom=${b.bottom} overlapped ECG`);
    }
    // No pair of chips overlaps each other
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        assert.equal(boxesOverlap(boxes[i]!, boxes[j]!), false, `chips ${i} and ${j} must not overlap`);
      }
    }
    // A-wave chip does not cover the A-wave peak cross at (695, 440)
    const aChip = boxes[targets.findIndex((t) => t.measurementId === 'm-a')]!;
    assert.equal(
      boxesOverlap(aChip, { left: 690, top: 435, right: 700, bottom: 445 }),
      false,
      'A-wave chip must not cover the A-wave peak vertex',
    );
  });

  it('keeps BOTH VTI VAo and Vmáx VAo chips completely off the CW AS peak apex and traced envelope (08_cw_as_av regression)', () => {
    const W = 792;
    const H = 640;
    const sectorH = 300;
    // Downward CW aortic stenosis jet: topValue = +1.0 m/s, bottomValue = -5.5 m/s
    // baselineY = 300 + (1.0 / 6.5) * 340 ≈ 352.3; peak (-4.35 m/s) at y ≈ 579.8 (close to ECG!)
    const topValue = 1.0;
    const bottomValue = -5.5;
    const stripH = H - sectorH;
    const baselineY = sectorH + (topValue / (topValue - bottomValue)) * stripH;

    for (const [label, peakX, peakDepthRatio] of [
      ['mid-strip deep AS peak', 390, 0.82],
      ['mid-strip very deep AS peak near ECG', 390, 0.94],
      ['left-shifted AS peak over frozen bar', 250, 0.84],
      ['right-shifted AS peak near velocity scale', 610, 0.84],
    ] as const) {
      const peakY = baselineY + (H - 42 - baselineY) * peakDepthRatio;
      const halfSpan = 64;
      const vtiGeom: Array<{ x: number; y: number }> = [];
      for (let i = 0; i <= 48; i++) {
        const u = i / 48; // 0..1
        const x = peakX - halfSpan + u * 2 * halfSpan;
        const arch = Math.sin(Math.PI * u);
        vtiGeom.push({ x, y: baselineY + arch * (peakY - baselineY) });
      }
      const peakPt = vtiGeom[24]!;
      const avVti = makeMeasurement({
        id: 'av-vti-1',
        measurementId: 'av-vti',
        kind: 'vti',
        label: 'VTI VAo',
        value: 96.2,
        units: 'cm',
        modality: 'cw',
        derived: { vmaxMps: 4.35, meanGradientMmHg: 47, peakGradientMmHg: 76 },
        geometry: vtiGeom,
      });
      const avVmax = makeMeasurement({
        id: 'av-vmax-1',
        measurementId: 'av-vmax',
        kind: 'velocity',
        label: 'Vmáx VAo',
        value: 4.35,
        units: 'm/s',
        modality: 'cw',
        derived: { gradientMmHg: 76 },
        geometry: [peakPt],
      });
      const { hud, st, strip } = makeStripHudAndStore({
        modality: 'cw',
        stripKind: 'spectral',
        W,
        H,
        sectorH,
        topValue,
        bottomValue,
        showEcg: true,
        measurements: [avVti, avVmax],
      });

      const envBoxes = buildSpectralEnvelopeObstacles(vtiGeom, baselineY, strip, 5);
      assert.equal(envBoxes.length, 3, `${label}: expected 3 vertical envelope obstacle bands`);

      const targets: MeasurementChipDeleteTarget[] = [];
      const { canvas } = makeMockCanvas();
      const prevWindow = (globalThis as { window?: unknown }).window;
      (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
      try {
        drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, targets);
      } finally {
        if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
        else (globalThis as { window?: unknown }).window = prevWindow;
      }

      assert.equal(targets.length, 2, `${label}: expected 2 chips`);
      const vtiBox: ChipBox = {
        left: targets[0]!.chipLeft,
        top: targets[0]!.chipTop,
        right: targets[0]!.chipRight,
        bottom: targets[0]!.chipBottom,
      };
      const vmaxBox: ChipBox = {
        left: targets[1]!.chipLeft,
        top: targets[1]!.chipTop,
        right: targets[1]!.chipRight,
        bottom: targets[1]!.chipBottom,
      };
      const peakBox: ChipBox = {
        left: peakPt.x - 5,
        top: peakPt.y - 5,
        right: peakPt.x + 5,
        bottom: peakPt.y + 5,
      };

      assert.equal(boxesOverlap(vtiBox, vmaxBox), false, `${label}: VTI and Vmax chips must not overlap`);
      for (const [chipName, box] of [
        ['VTI', vtiBox],
        ['Vmax', vmaxBox],
      ] as const) {
        assert.ok(
          box.right <= W - SPECTRAL_CHIP_RIGHT_MARGIN_PX,
          `${label}: ${chipName} right=${box.right} must stay left of right velocity scale`,
        );
        assert.ok(
          box.top >= sectorH + 2 && box.bottom <= H - 38,
          `${label}: ${chipName} y=[${box.top}..${box.bottom}] must stay inside strip above ECG`,
        );
        assert.equal(
          boxesOverlap(box, peakBox),
          false,
          `${label}: ${chipName} chip must not cover peak vertex (${peakPt.x}, ${peakPt.y.toFixed(1)})`,
        );
        for (const [bandIdx, env] of envBoxes.entries()) {
          assert.equal(
            boxesOverlap(box, env),
            false,
            `${label}: ${chipName} chip ${JSON.stringify(box)} overlapped envelope band ${bandIdx} ${JSON.stringify(env)}`,
          );
        }
      }
    }
  });

  it('handles wrapped VTI envelope obstacle boxes without flybacks and avoids upward envelope interiors', () => {
    const strip = { x: 0, width: 640, columns: 640, headColumn: 320, headTimeS: 10, secondsPerColumn: 2 / 640 };
    const wrappedPts = [
      { x: 615, y: 400 },
      { x: 635, y: 340 },
      { x: 10, y: 330 },
      { x: 35, y: 400 },
    ];
    const boxes = buildSpectralEnvelopeObstacles(wrappedPts, 400, strip, 4);
    assert.ok(boxes.length >= 2);
    // No obstacle box should cross headColumn = 320
    for (const b of boxes) {
      assert.equal(
        b.left < 320 && b.right > 320,
        false,
        `wrapped obstacle box ${JSON.stringify(b)} must not bridge across headColumn=320`,
      );
    }

    // Upward spectral envelope: chip placed with preferBelow=false must stay outside the upward arch
    const upwardObs: ChipBox[] = [
      { left: 280, top: 340, right: 360, bottom: 400 },
      { left: 260, top: 400, right: 380, bottom: 460 },
    ];
    const placed: ChipBox[] = [];
    const layout = computeValueChipLayout(140, 320, 344, 792, 640, true, placed, {
      bounds: { left: 2, top: 302, right: 792 - SPECTRAL_CHIP_RIGHT_MARGIN_PX, bottom: 602 },
      obstacles: upwardObs,
      preferBelow: false,
    });
    for (const o of upwardObs) {
      assert.equal(boxesOverlap(layout.chip, o), false, 'upward spectral chip must not cover envelope');
    }
    assert.ok(layout.chip.bottom <= 340, 'upward peak chip should prefer clear dark space above the apex');
  });

  it('keeps wide CW AS chips off the envelope on narrow 580 px viewports and stacks 5 dense 2D calipers cleanly', () => {
    // Narrow viewport (580×520): wide VTI chip (w≈325) cannot fit beside either flank of a deep centered jet
    const W = 580;
    const H = 520;
    const sectorH = 230;
    const topValue = 1.0;
    const bottomValue = -5.5;
    const baselineY = sectorH + (topValue / (topValue - bottomValue)) * (H - sectorH);
    const peakX = 285;
    const peakY = H - 46;
    const vtiGeom: Array<{ x: number; y: number }> = [];
    for (let i = 0; i <= 40; i++) {
      const u = i / 40;
      vtiGeom.push({ x: peakX - 54 + u * 108, y: baselineY + Math.sin(Math.PI * u) * (peakY - baselineY) });
    }
    const peakPt = vtiGeom[20]!;
    const { hud, st, strip } = makeStripHudAndStore({
      modality: 'cw',
      stripKind: 'spectral',
      W,
      H,
      sectorH,
      topValue,
      bottomValue,
      showEcg: true,
      measurements: [
        makeMeasurement({
          id: 'narrow-vti',
          measurementId: 'av-vti',
          kind: 'vti',
          label: 'VTI VAo',
          value: 96.2,
          units: 'cm',
          modality: 'cw',
          derived: { vmaxMps: 4.35, meanGradientMmHg: 47, peakGradientMmHg: 76 },
          geometry: vtiGeom,
        }),
        makeMeasurement({
          id: 'narrow-vmax',
          measurementId: 'av-vmax',
          kind: 'velocity',
          label: 'Vmáx VAo',
          value: 4.35,
          units: 'm/s',
          modality: 'cw',
          derived: { gradientMmHg: 76 },
          geometry: [peakPt],
        }),
      ],
    });
    const envBoxes = buildSpectralEnvelopeObstacles(vtiGeom, baselineY, strip, 5);
    const targets: MeasurementChipDeleteTarget[] = [];
    const { canvas } = makeMockCanvas();
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    try {
      drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, targets);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    assert.equal(targets.length, 2);
    const boxes = targets.map((t) => ({ left: t.chipLeft, top: t.chipTop, right: t.chipRight, bottom: t.chipBottom }));
    assert.equal(boxesOverlap(boxes[0]!, boxes[1]!), false, 'narrow viewport VTI & Vmax must not overlap each other');
    for (const box of boxes) {
      assert.ok(box.right <= W - SPECTRAL_CHIP_RIGHT_MARGIN_PX);
      for (const env of envBoxes) {
        assert.equal(boxesOverlap(box, env), false, 'narrow viewport chip must clear the traced CW envelope');
      }
    }

    // 5 dense 2D PLAX calipers anchored at nearly identical points still stack with zero overlap
    const placed2d: ChipBox[] = [];
    for (let i = 0; i < 5; i++) {
      const { chip } = computeValueChipLayout(96, 300, 200 + i * 4, 792, 640, true, placed2d);
      for (const prev of placed2d) {
        assert.equal(boxesOverlap(chip, prev), false, `2D caliper chip ${i} must not overlap previous chips`);
      }
      placed2d.push(chip);
    }
  });
});

describe('R30.4 — Clinical vertical excursion caliper for TAPSE on M-mode', () => {
  it('computes vertical shaft at xMid with horizontal guides (and wraps cleanly across sweep edge)', () => {
    const p0 = { x: 260, y: 460 };
    const p1 = { x: 340, y: 390 };
    const cal = computeVerticalExcursionCaliper(p0, p1);
    assert.equal(cal.shaft.x, 300);
    assert.equal(cal.shaft.y0, 460);
    assert.equal(cal.shaft.y1, 390);
    assert.equal(cal.guides.length, 2);
    assert.deepEqual(cal.guides[0], [p0, { x: 300, y: 460 }]);
    assert.deepEqual(cal.guides[1], [p1, { x: 300, y: 390 }]);
    assert.equal(cal.caps[0].y, 460);
    assert.equal(cal.caps[1].y, 390);

    // Wrapped TAPSE across W=640 -> 0 with headColumn=320: shaft locks at p1.x and guide splits cleanly
    const strip = { x: 0, width: 640, columns: 640, headColumn: 320, headTimeS: 10, secondsPerColumn: 2 / 640 };
    const wrapped = computeVerticalExcursionCaliper({ x: 610, y: 460 }, { x: 30, y: 390 }, strip);
    assert.equal(wrapped.shaft.x, 30);
    assert.equal(wrapped.guides.length, 2);
    for (const seg of wrapped.guides) {
      const xs = seg.map((p) => p.x);
      assert.equal(Math.min(...xs) < 320 && Math.max(...xs) > 320, false, 'wrapped TAPSE guide must not fly back across headColumn');
    }
  });

  it('draws TAPSE as horizontal level guides + vertical caliper shaft (no diagonal chord) while preserving editable vertices and cmm-vp diagonal slope', () => {
    const p0 = { x: 260, y: 460 };
    const p1 = { x: 340, y: 390 };
    const tapseMs = makeMeasurement({
      id: 'm-tapse',
      measurementId: 'tapse',
      kind: 'linear',
      label: 'TAPSE',
      value: 2.15,
      units: 'cm',
      modality: 'm-mode',
      sourceViewId: 'rv-focused',
      geometry: [p0, p1],
    });
    assert.equal(editableVertexCount(tapseMs), 2, 'TAPSE keeps its 2 editable handle vertices');

    const { hud, st } = makeStripHudAndStore({
      modality: 'm-mode',
      stripKind: 'm-mode',
      W: 792,
      H: 640,
      topValue: 0,
      bottomValue: 16,
      showEcg: true,
      measurements: [tapseMs],
    });

    const targets: MeasurementChipDeleteTarget[] = [];
    const { canvas, strokes } = makeMockCanvas();
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    try {
      drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, targets);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }

    const goldStrokes = strokes.filter((s) => s.style === '#ffc857');
    const allGoldSegments = goldStrokes.flatMap((s) => s.segments);

    // Must NOT draw a diagonal chord directly between p0=(260,460) and p1=(340,390)
    const hasDiagonalChord = allGoldSegments.some(
      ([a, b]) =>
        (Math.abs(a.x - p0.x) < 1 && Math.abs(a.y - p0.y) < 1 && Math.abs(b.x - p1.x) < 1 && Math.abs(b.y - p1.y) < 1) ||
        (Math.abs(a.x - p1.x) < 1 && Math.abs(a.y - p1.y) < 1 && Math.abs(b.x - p0.x) < 1 && Math.abs(b.y - p0.y) < 1),
    );
    assert.equal(hasDiagonalChord, false, 'TAPSE must not draw a diagonal chord between ED and ES');

    // Must draw a solid vertical shaft at xMid = 300 from y=460 to y=390
    const hasVerticalShaft = goldStrokes.some(
      (s) =>
        s.dash.length === 0 &&
        s.segments.some(
          ([a, b]) =>
            Math.abs(a.x - 300) < 1e-6 &&
            Math.abs(b.x - 300) < 1e-6 &&
            Math.abs(a.y - 460) < 1e-6 &&
            Math.abs(b.y - 390) < 1e-6,
        ),
    );
    assert.equal(hasVerticalShaft, true, 'TAPSE must draw a solid vertical excursion shaft at xMid');

    // Must draw subtle dashed horizontal level guides from both endpoints to xMid = 300
    const dashedGoldSegments = goldStrokes.filter((s) => s.dash.length > 0).flatMap((s) => s.segments);
    const hasGuide0 = dashedGoldSegments.some(
      ([a, b]) =>
        Math.abs(a.x - 260) < 1e-6 && Math.abs(a.y - 460) < 1e-6 && Math.abs(b.x - 300) < 1e-6 && Math.abs(b.y - 460) < 1e-6,
    );
    const hasGuide1 = dashedGoldSegments.some(
      ([a, b]) =>
        Math.abs(a.x - 340) < 1e-6 && Math.abs(a.y - 390) < 1e-6 && Math.abs(b.x - 300) < 1e-6 && Math.abs(b.y - 390) < 1e-6,
    );
    assert.equal(hasGuide0, true, 'TAPSE must draw horizontal dashed guide from ED point to shaft');
    assert.equal(hasGuide1, true, 'TAPSE must draw horizontal dashed guide from ES point to shaft');

    // Must keep endpoint crosses centered on exact editable handles p0 and p1
    const hasCrossAt = (pt: { x: number; y: number }) =>
      allGoldSegments.some(
        ([a, b]) =>
          Math.abs(a.x - (pt.x - 4.5)) < 1e-6 &&
          Math.abs(b.x - (pt.x + 4.5)) < 1e-6 &&
          Math.abs(a.y - pt.y) < 1e-6,
      );
    assert.equal(hasCrossAt(p0), true, 'ED editable handle cross must remain at p0');
    assert.equal(hasCrossAt(p1), true, 'ES editable handle cross must remain at p1');

    // TAPSE chip stays clear of both vertical shaft and right-edge M-mode depth ticks
    assert.equal(targets.length, 1);
    const tapseChip: ChipBox = {
      left: targets[0]!.chipLeft,
      top: targets[0]!.chipTop,
      right: targets[0]!.chipRight,
      bottom: targets[0]!.chipBottom,
    };
    assert.ok(tapseChip.right <= 792 - MMODE_CHIP_RIGHT_MARGIN_PX);
    assert.equal(
      boxesOverlap(tapseChip, { left: 295, top: 385, right: 305, bottom: 465 }),
      false,
      'TAPSE value chip must not overlap the vertical caliper shaft',
    );

    // Colour M-mode Vp (kind: 'velocity') must KEEP its diagonal slope chord
    const vpMs = makeMeasurement({
      id: 'm-vp',
      measurementId: 'cmm-vp',
      kind: 'velocity',
      label: 'Vp',
      value: 52,
      units: 'cm/s',
      modality: 'cmm',
      sourceViewId: 'a4c',
      geometry: [p0, p1],
    });
    const vpCtx = makeStripHudAndStore({
      modality: 'cmm',
      stripKind: 'm-mode',
      W: 792,
      H: 640,
      topValue: 0,
      bottomValue: 16,
      measurements: [vpMs],
    });
    const vpMock = makeMockCanvas();
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    try {
      drawOverlay(vpMock.canvas, vpCtx.hud, vpCtx.st, []);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    const vpHasDiagonal = vpMock.strokes
      .filter((s) => s.style === '#ffc857')
      .flatMap((s) => s.segments)
      .some(
        ([a, b]) =>
          Math.abs(a.x - p0.x) < 1 && Math.abs(a.y - p0.y) < 1 && Math.abs(b.x - p1.x) < 1 && Math.abs(b.y - p1.y) < 1,
      );
    assert.equal(vpHasDiagonal, true, 'cmm-vp must continue drawing a diagonal slope line');
  });
});
