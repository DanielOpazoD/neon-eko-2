import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { computeSectorMapping, polarToPixel } from '@/simulator/renderer/scanConvert';
import { DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { computeGrayscaleBarGeometry, sampleGrayscaleRamp } from './grayscaleBar';
import { splitWrappedStripSegments } from './measurementGeometry';
import { computeLivePreview } from './measurementPreview';
import {
  chipLabel,
  chipTechniqueDot,
  computeMmodeDepthTicks,
  computeValueChipLayout,
  drawOverlay,
  registerOverlayRedraw,
  resolveFlowAngleBadge,
  withExportOverlay,
  cwFocusDiamond,
  geometryJoined,
  hitTestMeasurementChipDelete,
  orientationMarker,
  stripHeaderText,
  VALUE_CHIP_CLOSE_WIDTH,
  cwPeakGradientMmHg,
  velocityGradientChipText,
  velocityPeakGradientMmHg,
  type MeasurementChipDeleteTarget,
} from './overlayDraw';

describe('orientation marker on the sector', () => {
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');

  for (const invertLR of [false, true]) {
    it(`marks the side the probe's notch images (+lateral), invertLR ${invertLR}`, () => {
      const m = computeSectorMapping(spec, 791, 600, invertLR);
      // the notch is the +x side of the probe: +θ in the sector (navigatorProbe.ts, pose.ts)
      const notchSide = Math.sign(polarToPixel(m, 8, 0.3).x - m.apexX);
      assert.equal(notchSide, invertLR ? -1 : 1, 'the inversion mirrors the image');
      const mark = orientationMarker(m);
      assert.equal(Math.sign(mark.x - m.apexX), notchSide, 'the dot is on the notch side');
    });
  }

  it('mirrors across the apex with the image, at the same height', () => {
    const plain = orientationMarker(computeSectorMapping(spec, 791, 600, false));
    const m = computeSectorMapping(spec, 791, 600, true);
    const mirrored = orientationMarker(m);
    assert.equal(mirrored.x, 2 * m.apexX - plain.x);
    assert.equal(mirrored.y, plain.y);
  });

  it('keeps the orientation marker inside the visible top border under 2× focalized zoom', () => {
    const mZoom = computeSectorMapping(spec, 791, 600, false, 2);
    assert.ok(mZoom.apexY < 0, '2× focalized zoom lifts apex above the top border');
    const mark = orientationMarker(mZoom);
    assert.ok(mark.y >= 14, `orientation marker must remain visible, got y=${mark.y}`);
  });

  it('generates clinical 1 cm minor and 5 cm major depth ticks for M-mode strips', () => {
    const ticks = computeMmodeDepthTicks(16);
    assert.equal(ticks.length, 16);
    const majors = ticks.filter((t) => t.major);
    assert.deepEqual(
      majors.map((t) => t.label),
      ['5 cm', '10', '15'],
    );
    assert.equal(ticks[0]!.major, false);
    assert.equal(ticks[0]!.label, undefined);
    assert.ok(Math.abs(majors[0]!.frac - 5 / 16) < 1e-6);
  });
});

describe('CW focus marker', () => {
  it('draws a diamond centred on the CW line at the depth the click set', () => {
    const m = computeSectorMapping(polarSpecFor(DEFAULT_ACQUISITION, 'medium'), 791, 600, false);
    const theta = 0.2;
    const d = cwFocusDiamond(m, 12, theta);
    const c = polarToPixel(m, 12, theta);
    assert.equal(d.length, 4);
    // opposite corners meet at the focus; one pair lies along the line, 5 px each side
    assert.ok(Math.abs((d[0]!.x + d[2]!.x) / 2 - c.x) < 1e-9 && Math.abs((d[0]!.y + d[2]!.y) / 2 - c.y) < 1e-9);
    assert.ok(Math.abs((d[1]!.x + d[3]!.x) / 2 - c.x) < 1e-9 && Math.abs((d[1]!.y + d[3]!.y) / 2 - c.y) < 1e-9);
    const deeper = polarToPixel(m, 13, theta);
    const along = (p: { x: number; y: number }): number =>
      Math.abs((p.x - c.x) * (deeper.y - c.y) - (p.y - c.y) * (deeper.x - c.x)) / Math.hypot(deeper.x - c.x, deeper.y - c.y);
    assert.ok(along(d[0]!) < 1e-9 && along(d[2]!) < 1e-9, 'the long axis follows the cursor line');
    assert.ok(Math.abs(Math.hypot(d[0]!.x - c.x, d[0]!.y - c.y) - 5) < 1e-9);
  });
});

describe('measurement value chip × delete button', () => {
  it('allocates a right-aligned close hitbox only when closable and clamps inside canvas bounds', () => {
    const plain = computeValueChipLayout(100, 200, 150, 800, 600, false);
    const closable = computeValueChipLayout(100, 200, 150, 800, 600, true);
    assert.equal(plain.close, null);
    assert.ok(closable.close !== null);
    assert.equal(
      closable.chip.right - closable.chip.left,
      plain.chip.right - plain.chip.left + VALUE_CHIP_CLOSE_WIDTH,
    );
    assert.equal(closable.close!.right, closable.chip.right);
    assert.equal(closable.close!.left, closable.chip.right - VALUE_CHIP_CLOSE_WIDTH);

    const nearRight = computeValueChipLayout(180, 760, 150, 800, 600, true);
    assert.ok(nearRight.chip.right <= 798, 'chip + × button must stay inside right canvas edge');
  });

  it('hit-tests the topmost × target and ignores clicks on the text area outside ×', () => {
    const t1: MeasurementChipDeleteTarget = {
      measurementId: 'm-1',
      left: 220,
      top: 100,
      right: 238,
      bottom: 120,
      chipLeft: 100,
      chipTop: 100,
      chipRight: 238,
      chipBottom: 120,
    };
    const t2: MeasurementChipDeleteTarget = {
      measurementId: 'm-2',
      left: 225,
      top: 102,
      right: 243,
      bottom: 122,
      chipLeft: 110,
      chipTop: 102,
      chipRight: 243,
      chipBottom: 122,
    };
    assert.equal(hitTestMeasurementChipDelete({ x: 150, y: 110 }, [t1, t2]), null);
    assert.equal(hitTestMeasurementChipDelete({ x: 222, y: 110 }, [t1]), 'm-1');
    assert.equal(hitTestMeasurementChipDelete({ x: 230, y: 110 }, [t1, t2]), 'm-2');
    assert.equal(hitTestMeasurementChipDelete({ x: 245, y: 110 }, [t1, t2], 3), 'm-2');
    assert.equal(hitTestMeasurementChipDelete({ x: 255, y: 110 }, [t1, t2], 3), null);
  });
});

describe('value chip labels', () => {
  it('print the console abbreviation of a protocol measurement and keep a free caliper\u2019s own label', () => {
    assert.equal(chipLabel({ label: 'Onda E mitral', measurementId: 'mitral-e' }), 'E');
    assert.equal(chipLabel({ label: 'Tiempo de desaceleración de la onda E', measurementId: 'mitral-dt' }), 'TD E');
    assert.equal(chipLabel({ label: 'e′ septal (Doppler tisular)', measurementId: 'e-prime-septal' }), 'e′ sept');
    assert.equal(chipLabel({ label: 'Distancia', measurementId: null }), 'Distancia');
    assert.equal(chipLabel({ label: 'Medida libre', measurementId: 'no-such-measurement' }), 'Medida libre');
    assert.equal(chipLabel({ label: 'Velocidad de propagación (Vp)', measurementId: 'cmm-vp' }), 'Vp');
  });
});

describe('peak gradient on a CW velocity chip', () => {
  it('appends ΔP (4v²) to CW velocities only, by the rule the measurement list shares', () => {
    const v = 2.8;
    const tr = { kind: 'velocity', modality: 'cw', derived: { gradientMmHg: 4 * v * v } };
    assert.equal(velocityGradientChipText(tr), ' · ΔP 31 mmHg');
    assert.equal(velocityGradientChipText({ ...tr, derived: { gradientMmHg: 4 * 4.6 * 4.6 } }), ' · ΔP 85 mmHg');
    assert.equal(velocityGradientChipText({ kind: 'velocity', modality: 'pw', derived: { gradientMmHg: 4 * 0.8 * 0.8 } }), '');
    assert.equal(velocityGradientChipText({ kind: 'velocity', modality: 'tdi', derived: { gradientMmHg: 0.04 } }), '');
    assert.equal(velocityGradientChipText({ kind: 'vti', modality: 'cw', derived: { gradientMmHg: 40 } }), '');
    assert.equal(velocityGradientChipText({ kind: 'velocity', modality: 'cw', derived: { gradientMmHg: 0.5 } }), '');
    assert.equal(velocityGradientChipText({ kind: 'velocity', modality: 'cw' }), '');
  });

  it('reads the auto LVOT peak velocity\'s peakGradientMmHg, for the chip and the list alike', () => {
    const hocm = { kind: 'velocity', modality: 'cw', derived: { peakGradientMmHg: 4 * 4.2 * 4.2, peakEjectionFraction: 0.8 } };
    assert.equal(velocityPeakGradientMmHg(hocm), 4 * 4.2 * 4.2);
    assert.equal(velocityGradientChipText(hocm), ' · ΔP 71 mmHg');
    // a VTI's peak gradient stays out of the ΔP read-out (its chip and row show ΔPm)
    assert.equal(velocityPeakGradientMmHg({ kind: 'vti', derived: { peakGradientMmHg: 40 } }), undefined);
    assert.equal(velocityPeakGradientMmHg({ kind: 'velocity', derived: { gradientMmHg: 31, peakGradientMmHg: 99 } }), 31);
  });
});

describe('peak gradient shown in the study list and on the chip', () => {
  it('keeps ΔP for CW velocities ≥ 1 mmHg only, never for PW inflow, TDI or a VTI', () => {
    assert.equal(cwPeakGradientMmHg({ kind: 'velocity', modality: 'cw', derived: { gradientMmHg: 4 * 2.5 * 2.5 } }), 25);
    assert.equal(
      cwPeakGradientMmHg({ kind: 'velocity', modality: 'cw', derived: { peakGradientMmHg: 4 * 4.2 * 4.2 } }),
      4 * 4.2 * 4.2,
    );
    // mitral E 0.8 m/s by PW and e′ septal 10.7 cm/s by TDI: no Bernoulli gradient
    assert.equal(cwPeakGradientMmHg({ kind: 'velocity', modality: 'pw', derived: { gradientMmHg: 2.56 } }), undefined);
    assert.equal(cwPeakGradientMmHg({ kind: 'velocity', modality: 'tdi', derived: { gradientMmHg: 0.046 } }), undefined);
    assert.equal(cwPeakGradientMmHg({ kind: 'velocity', modality: 'cw', derived: { gradientMmHg: 0.4 } }), undefined);
    assert.equal(cwPeakGradientMmHg({ kind: 'vti', modality: 'cw', derived: { gradientMmHg: 40 } }), undefined);
  });
});

describe('measurement geometry lines', () => {
  it('joins the two points of a colour M-mode Vp slope and leaves a spectral peak as a single cross', () => {
    assert.equal(geometryJoined('velocity', 2), true);
    assert.equal(geometryJoined('velocity', 1), false);
    assert.equal(geometryJoined('linear', 2), true);
    assert.equal(geometryJoined('area', 5), true);
    assert.equal(geometryJoined('time', 1), false);
  });
});

describe('strip header', () => {
  const pulsed = { kind: 'spectral' as const, sweepSpeedMmPerS: 50, prfHz: 6100, wallFilterMps: 0.08 };
  it('prints only the console parameters, with the mode named as the mode bar names it', () => {
    assert.equal(stripHeaderText(pulsed, 'pw'), 'PW  50 mm/s  PRF 6.1 kHz  WF 8 cm/s');
    assert.equal(stripHeaderText(pulsed, 'tdi'), 'TDI  50 mm/s  PRF 6.1 kHz  WF 8 cm/s');
    assert.equal(
      stripHeaderText({ kind: 'spectral', sweepSpeedMmPerS: 50, wallFilterMps: 0.2 }, 'cw'),
      'CW  50 mm/s  WF 20 cm/s',
    );
    assert.equal(stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 50 }, 'm-mode'), 'M  50 mm/s');
    assert.equal(stripHeaderText({ kind: 'm-mode', sweepSpeedMmPerS: 50 }, 'cmm'), 'CMM  50 mm/s');
  });
  it('keeps the HPRF tag and drops a PRF it does not have', () => {
    assert.equal(
      stripHeaderText({ ...pulsed, prfHz: 12200, hprfActive: true }, 'pw'),
      'HPRF  50 mm/s  PRF 12.2 kHz  WF 8 cm/s',
    );
    assert.equal(stripHeaderText({ ...pulsed, prfHz: undefined }, 'pw'), 'PW  50 mm/s  WF 8 cm/s');
    assert.equal(stripHeaderText({ kind: 'spectral' }, 'pw'), 'PW  — mm/s  WF — cm/s');
  });
  it('leaves the time scale, the velocity scale and the gate depth to the ticks, the axis and the sector', () => {
    for (const text of [stripHeaderText(pulsed, 'pw'), stripHeaderText({ kind: 'm-mode' }, 'm-mode')]) {
      assert.doesNotMatch(text, /ms\/div|±|gate|M-MODE/);
    }
  });
});

describe('technique dot on the value chip', () => {
  const tech = (...levels: ('ok' | 'warn' | 'invalid')[]) => ({
    technique: { score: 1, findings: levels.map((level) => ({ code: 'x', level, message: '' })) },
  });

  it('is red when a check rejects the measurement and amber when one warns, in practice modes', () => {
    assert.equal(chipTechniqueDot(tech('ok', 'ok', 'invalid', 'warn'), true), '#f87171');
    assert.equal(chipTechniqueDot(tech('ok', 'warn'), true), '#fbbf24');
  });

  it('is absent for adequate or ungraded technique', () => {
    assert.equal(chipTechniqueDot(tech('ok', 'ok'), true), null);
    assert.equal(chipTechniqueDot({ technique: null }, true), null);
    assert.equal(chipTechniqueDot({}, true), null);
  });

  it('is absent in the exam, which grades no technique on screen', () => {
    assert.equal(chipTechniqueDot(tech('invalid'), false), null);
    assert.equal(chipTechniqueDot(tech('warn'), false), null);
  });
});

describe('overlay composed for a saved image', () => {
  it('redraws the overlay before composing and again after, and gives back what the composition returns', () => {
    const calls: string[] = [];
    const off = registerOverlayRedraw(() => calls.push('redraw'));
    assert.equal(withExportOverlay(() => (calls.push('compose'), 7)), 7);
    assert.deepEqual(calls, ['redraw', 'compose', 'redraw']);
    off();
    assert.equal(withExportOverlay(() => 1), 1, 'no display: it just composes');
    assert.deepEqual(calls, ['redraw', 'compose', 'redraw']);
  });
});

describe('live flow-angle HUD badge', () => {
  const practiceSt = (activeMeasurementId: string | null = null) => ({
    mode: 'guided' as const,
    ui: { showHints: true } as Parameters<typeof resolveFlowAngleBadge>[0]['ui'],
    activeMeasurementId,
  });
  const mvpCwGate = {
    flowPresent: true,
    flowAngleDeg: 38.5,
    phaseAngleDeg: { systole: 38.5, diastole: 3.8 },
  };

  it('uses the armed measurement phase angle and maxAngleDeg on CW and TDI', () => {
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('mitral-e'), 'cw', mvpCwGate), {
      angleDeg: 4,
      quality: 'ok',
    });
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('mitral-pht'), 'cw', mvpCwGate), {
      angleDeg: 4,
      quality: 'ok',
    });
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('mitral-vti'), 'cw', mvpCwGate), {
      angleDeg: 4,
      quality: 'ok',
    });
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('mr-vmax'), 'cw', mvpCwGate), {
      angleDeg: 39,
      quality: 'invalid',
    });

    const tdiGate = {
      flowPresent: true,
      flowAngleDeg: 35,
      phaseAngleDeg: { systole: 18, diastole: 25 },
    };
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('rv-s-prime'), 'tdi', tdiGate), {
      angleDeg: 18,
      quality: 'ok',
    });
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('e-prime-lateral'), 'tdi', tdiGate), {
      angleDeg: 25,
      quality: 'warn',
    });

    // Armed PW spec with maxAngleDeg = 25° (pulmonary vein S/D) grades 23° as ok
    assert.deepEqual(
      resolveFlowAngleBadge(practiceSt('pv-s'), 'pw', { flowPresent: true, flowAngleDeg: 23 }),
      { angleDeg: 23, quality: 'ok' },
    );
  });

  it('falls back to whole-beat flowAngleDeg when un-armed, phase-empty, or armed with an incompatible modality spec', () => {
    assert.deepEqual(resolveFlowAngleBadge(practiceSt(null), 'cw', mvpCwGate), {
      angleDeg: 39,
      quality: 'invalid',
    });
    // Armed 2D or PW-only spec must not distort CW badge or apply PW's 25° threshold to CW
    assert.deepEqual(resolveFlowAngleBadge(practiceSt('lv-edd'), 'cw', mvpCwGate), {
      angleDeg: 39,
      quality: 'invalid',
    });
    assert.deepEqual(
      resolveFlowAngleBadge(practiceSt('pv-s'), 'cw', {
        flowPresent: true,
        flowAngleDeg: 23,
        phaseAngleDeg: { systole: 5, diastole: 23 },
      }),
      { angleDeg: 23, quality: 'warn' },
    );
    // Missing phase angle falls back to whole-beat flowAngleDeg
    assert.deepEqual(
      resolveFlowAngleBadge(practiceSt('mitral-e'), 'cw', {
        flowPresent: true,
        flowAngleDeg: 38.5,
        phaseAngleDeg: { systole: 38.5, diastole: null },
      }),
      { angleDeg: 39, quality: 'invalid' },
    );
  });

  it('respects exam mode and hidden view-aids guard via flowAngleBadgeOn', () => {
    assert.equal(
      resolveFlowAngleBadge(
        { mode: 'exam', ui: { showHints: true } as Parameters<typeof resolveFlowAngleBadge>[0]['ui'], activeMeasurementId: 'mitral-e' },
        'cw',
        mvpCwGate,
      ),
      null,
    );
    assert.equal(
      resolveFlowAngleBadge(
        { mode: 'sandbox', ui: { showHints: false } as Parameters<typeof resolveFlowAngleBadge>[0]['ui'], activeMeasurementId: 'mitral-e' },
        'cw',
        mvpCwGate,
      ),
      null,
    );
    assert.equal(resolveFlowAngleBadge(practiceSt('mitral-e'), '2d', mvpCwGate), null);
  });
});

describe('frozen overlay live display settings sync', () => {
  interface RecordedDraw {
    texts: Array<{ text: string; x: number; y: number }>;
    rects: Array<{ x: number; y: number; w: number; h: number; fillStyle: string }>;
    paths: Array<{ kind: 'fill' | 'stroke'; style: string; points: Array<{ x: number; y: number }> }>;
  }

  function makeMockCanvas(): { canvas: HTMLCanvasElement; log: RecordedDraw } {
    const log: RecordedDraw = { texts: [], rects: [], paths: [] };
    let currentPts: Array<{ x: number; y: number }> = [];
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
      setLineDash() {},
      rect() {},
      arc() {},
      quadraticCurveTo() {},
      roundRect() {},
      closePath() {},
      strokeRect() {},
      strokeText() {},
      measureText(t: string) {
        return { width: t.length * 6 };
      },
      beginPath() {
        currentPts = [];
      },
      moveTo(x: number, y: number) {
        currentPts.push({ x, y });
      },
      lineTo(x: number, y: number) {
        currentPts.push({ x, y });
      },
      fill() {
        log.paths.push({ kind: 'fill', style: String(this.fillStyle), points: [...currentPts] });
      },
      stroke() {
        log.paths.push({ kind: 'stroke', style: String(this.strokeStyle), points: [...currentPts] });
      },
      fillRect(x: number, y: number, w: number, h: number) {
        log.rects.push({ x, y, w, h, fillStyle: String(this.fillStyle) });
      },
      fillText(text: string, x: number, y: number) {
        log.texts.push({ text, x, y });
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
    return { canvas, log };
  }

  it('keeps the live probe pill out of stills and clips and removes it at expiry', () => {
    const base = useSimStore.getInitialState();
    const st = { ...base, mode: 'exam' as const, ui: { ...base.ui, showEcg: false } };
    const sector = computeSectorMapping(polarSpecFor(st.settings, 'medium'), 640, 480, false);
    const hud = {
      width: 640, height: 480, frozen: false, sector, strip: { kind: null }, stats: {},
    } as SimOutput;
    const { canvas, log } = makeMockCanvas();
    const pill = { text: 'Rot 45°', expires: performance.now() + 450 };
    const redraw = () => {
      log.texts.length = 0;
      drawOverlay(canvas, hud, st, [], [], null, null, null, null, null, undefined, null, null, null, pill);
    };
    const visible = () => log.texts.some(t => t.text === pill.text);
    const unregister = registerOverlayRedraw(redraw);
    const previous = globalThis.window;
    Object.assign(globalThis, { window: { devicePixelRatio: 1 } });
    try {
      redraw();
      assert.ok(visible());
      assert.equal(withExportOverlay(visible), false);
      assert.ok(visible());
      assert.equal(withExportOverlay(visible, true), false);
      assert.ok(visible());
      pill.expires = 0;
      redraw();
      assert.equal(visible(), false);
    } finally {
      unregister();
      if (previous === undefined) Reflect.deleteProperty(globalThis, 'window');
      else Object.assign(globalThis, { window: previous });
    }
  });

  function runFrozenOverlay(
    acquiredPatch: Partial<typeof DEFAULT_ACQUISITION>,
    livePatch: Partial<typeof DEFAULT_ACQUISITION>,
    showPhysics = false,
  ): { log: RecordedDraw; sector: ReturnType<typeof computeSectorMapping> } {
    const baseSt = useSimStore.getInitialState();
    const acquiredSettings = {
      ...DEFAULT_ACQUISITION,
      tgcDb: [...DEFAULT_ACQUISITION.tgcDb],
      ...acquiredPatch,
    };
    const liveSettings = {
      ...DEFAULT_ACQUISITION,
      tgcDb: [...DEFAULT_ACQUISITION.tgcDb],
      ...livePatch,
    };
    const W = 792;
    const H = 640;
    const spec = polarSpecFor(acquiredSettings, 'medium');
    const sector = computeSectorMapping(spec, W, H, false, 1);
    const hud = {
      width: W,
      height: H,
      frozen: true,
      sector: { ...sector, x: 0, y: 0 },
      strip: { kind: null, x: 0, y: H, width: W, height: 0, columns: 0, topValue: 0, bottomValue: 0, secondsPerColumn: 0 },
      ecg: [],
      cineWindow: { startS: 0, endS: 0, frameS: 0 },
      stats: { lines: spec.lines },
      acquisition: {
        modality: '2d' as const,
        settings: acquiredSettings,
        color: baseSt.color,
        spectral: baseSt.spectral,
        cursorThetaRad: 0,
        gateDepthCm: 8,
        patient: baseSt.patient,
      },
    } as unknown as SimOutput;
    const st = {
      ...baseSt,
      modality: '2d' as const,
      settings: liveSettings,
      measurements: [],
      reviewMarkers: [],
      teachingArrows: [],
      ui: {
        ...baseSt.ui,
        showEcg: false,
        showSegments: false,
        showAnatomyLabels: false,
        showPhysics,
        reviewMode: false,
      },
    };

    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    const { canvas, log } = makeMockCanvas();
    try {
      drawOverlay(canvas, hud, st, []);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    return { log, sector };
  }

  it('uses live DR, grayMap, and tintMap for the frozen grayscale bar while keeping focal caret and physics focal zone locked to acquired focus', () => {
    const { log, sector } = runFrozenOverlay(
      { dynamicRangeDb: 70, grayMap: 'clinical', tintMap: 'gray', focusCm: 9, tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] },
      { dynamicRangeDb: 45, grayMap: 'vivid', tintMap: 'sepia', focusCm: 14, tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] },
      true,
    );
    // Grayscale bar reflects live DR (45 dB), not acquired DR (70 dB)
    assert.ok(log.texts.some((t) => t.text === '45 dB'), `expected '45 dB' label, got ${JSON.stringify(log.texts)}`);
    assert.ok(!log.texts.some((t) => t.text === '70 dB'), 'stale acquired DR must not be drawn');

    // Grayscale bar ramp pixels reflect live vivid + sepia transfer curve
    const geom = computeGrayscaleBarGeometry(sector, 792, 640, false, 45);
    assert.equal(geom.visible, true);
    const expectedRamp = sampleGrayscaleRamp(geom.bh, 'vivid', 'sepia');
    const midIdx = Math.floor(geom.bh / 2);
    const barRects = log.rects.filter((r) => r.x === geom.bx && r.w === geom.bw && r.h === 1);
    assert.equal(barRects.length, geom.bh);
    const expectedMid = expectedRamp[geom.bh - 1 - midIdx]!;
    assert.equal(barRects[midIdx]!.fillStyle, `rgb(${expectedMid[0]},${expectedMid[1]},${expectedMid[2]})`);

    // Focal caret and physics 'zona focal' label remain locked to acquired focusCm (9 cm, not live 14 cm)
    const caret = log.paths.find((p) => p.kind === 'fill' && p.style === '#ffc857');
    assert.ok(caret, 'expected focal caret fill');
    const acquiredFy = sector.apexY + 9 * sector.pxPerCm;
    assert.ok(
      Math.abs(caret.points[0]!.y - acquiredFy) < 1e-6,
      `focal caret y=${caret.points[0]!.y} must stay at acquired focus y=${acquiredFy}`,
    );
    const focalLabel = log.texts.find((t) => t.text === 'zona focal');
    assert.ok(focalLabel);
    const acquiredLabelY = sector.apexY + (9 + 2.2) * sector.pxPerCm;
    assert.ok(
      Math.abs(focalLabel.y - acquiredLabelY) < 1e-6,
      `zona focal label y=${focalLabel.y} must stay at acquired focus`,
    );
  });

  it('syncs the left-edge TGC curve (and grayscale bar hide/show) with live TGC edits while frozen', () => {
    // Acquired TGC was flat (0), live TGC is non-zero -> grayscale bar hides and TGC curve draws with live values
    const withLiveTgc = runFrozenOverlay(
      { dynamicRangeDb: 70, tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] },
      { dynamicRangeDb: 50, tgcDb: [6, 6, 3, 0, 0, -3, -6, -6] },
    );
    assert.ok(!withLiveTgc.log.texts.some((t) => /dB$/.test(t.text)), 'grayscale bar must hide when live TGC is active');
    const tgcStroke = withLiveTgc.log.paths.find((p) => p.kind === 'stroke' && p.style === 'rgba(92,200,255,0.5)');
    assert.ok(tgcStroke && tgcStroke.points.length === 21, 'expected 21-point live TGC curve');
    assert.ok(tgcStroke.points[0]!.x > 14, `near-field +6 dB TGC x=${tgcStroke.points[0]!.x} should shift right`);
    assert.ok(tgcStroke.points[20]!.x < 14, `far-field -6 dB TGC x=${tgcStroke.points[20]!.x} should shift left`);

    // Acquired TGC was non-zero, live TGC reset to 0 -> TGC curve hides and grayscale bar reappears with live DR
    const resetTgc = runFrozenOverlay(
      { dynamicRangeDb: 70, tgcDb: [6, 6, 0, 0, 0, 0, -6, -6] },
      { dynamicRangeDb: 50, tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] },
    );
    assert.equal(
      resetTgc.log.paths.find((p) => p.kind === 'stroke' && p.style === 'rgba(92,200,255,0.5)'),
      undefined,
      'TGC curve must disappear when live TGC is reset to zero',
    );
    assert.ok(
      resetTgc.log.texts.some((t) => t.text === '50 dB'),
      'grayscale bar must reappear with live DR label when live TGC is reset',
    );
  });

  it('splits wrapped strip VTI fills, polylines, slopes, and 2-span auto-vti previews across W → 0 without flybacks', () => {
    const spc = 2 / 640;
    const strip = {
      kind: 'spectral' as const,
      x: 0,
      y: 260,
      width: 640,
      height: 200,
      columns: 640,
      headColumn: 400,
      headTimeS: 10,
      secondsPerColumn: spc,
      topValue: 2,
      bottomValue: -2,
      acquisitionId: 5,
    };

    // Pure segment splitting: wrapped VTI splits at x=640 -> x=0 with matching interpolated yEdge
    const segs = splitWrappedStripSegments(
      [
        { x: 620, y: 360 },
        { x: 636, y: 300 },
        { x: 4, y: 280 },
        { x: 24, y: 360 },
      ],
      strip,
      true,
    );
    assert.equal(segs.length, 2);
    assert.equal(segs[0]!.at(-1)!.x, 640);
    assert.equal(segs[1]![0]!.x, 0);
    assert.equal(segs[0]!.at(-1)!.y, 290);
    assert.equal(segs[1]![0]!.y, 290);

    // Non-wrapped right-to-left 2-point strip segment on the same side of headColumn stays 1 segment
    const revLocal = splitWrappedStripSegments(
      [
        { x: 200, y: 320 },
        { x: 150, y: 340 },
      ],
      strip,
    );
    assert.equal(revLocal.length, 1);

    // Bug A regression: right-to-left VTI without headTimeS (x = 350, 320, 290) must NOT wrap
    const noSweepStrip = { x: 0, width: 640 };
    for (const chrono of [false, true] as const) {
      const rtl = splitWrappedStripSegments(
        [
          { x: 350, y: 360 },
          { x: 320, y: 300 },
          { x: 290, y: 360 },
        ],
        noSweepStrip,
        chrono,
      );
      assert.equal(rtl.length, 1, `right-to-left VTI without headTimeS (chrono=${chrono}) must stay 1 segment`);
    }

    // Bug B regression: pending manual VTI traced right-to-left across a wrapped beat (30 -> 10 -> 620)
    // must reverse-wrap cleanly across 0 -> 640 (never draw a flyback across headColumn=400).
    const pendingWrapPts = [
      { x: 30, y: 360 },
      { x: 10, y: 300 },
      { x: 620, y: 340 },
    ];
    for (const chrono of [false, true] as const) {
      const pendingSegs = splitWrappedStripSegments(pendingWrapPts, strip, chrono);
      assert.equal(pendingSegs.length, 2, `wrapped right-to-left trace (chrono=${chrono}) must split into 2 segments`);
      assert.equal(pendingSegs[0]!.at(-1)!.x, 0);
      assert.equal(pendingSegs[1]![0]!.x, 640);
      assert.equal(pendingSegs[0]!.at(-1)!.y, pendingSegs[1]![0]!.y);
    }

    // End-to-end drawOverlay: wrapped VTI draws 2 translucent area fills (never spanning headColumn=400)
    // and wrapped auto-vti livePreview draws 2 cyan span rects [600..640] and [0..40].
    const baseSt = useSimStore.getInitialState();
    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
    const sector = computeSectorMapping(spec, 640, 260, false, 1);
    const hud = {
      width: 640,
      height: 460,
      frozen: true,
      frameId: 10,
      sector: { ...sector, x: 0, y: 0 },
      strip,
      ecg: [],
      cineWindow: { startS: 8, endS: 10, frameS: 10 },
      stats: { lines: spec.lines },
      acquisition: {
        modality: 'pw' as const,
        settings: DEFAULT_ACQUISITION,
        color: baseSt.color,
        spectral: baseSt.spectral,
        cursorThetaRad: 0,
        gateDepthCm: 8,
        patient: baseSt.patient,
        stripAcquisitionId: 5,
      },
    } as unknown as SimOutput;
    const wrappedVti = {
      id: 'vti-wrap',
      kind: 'vti' as const,
      label: 'VTI',
      measurementId: 'lvot-vti',
      technique: null,
      value: 20,
      units: 'cm',
      modality: 'pw' as const,
      sourceViewId: 'a5c',
      viewScore: 90,
      frameId: 10,
      phase: 0.2,
      timeS: 10,
      geometry: [
        { x: 620, y: 360 },
        { x: 636, y: 300 },
        { x: 4, y: 280 },
        { x: 24, y: 360 },
      ],
      captureStrip: strip,
      acquisition: hud.acquisition,
      imageQualityScore: 90,
      userAssisted: false,
      referenceGuidelineIds: [],
      createdAt: '2026-01-01T00:00:00Z',
    };
    const preview = computeLivePreview('auto-vti', 'lvot-vti', [{ x: 600, y: 320 }], { x: 40, y: 320 }, hud, 'pw');
    const st = {
      ...baseSt,
      modality: 'pw' as const,
      activeTool: 'auto-vti' as const,
      measurements: [wrappedVti],
      reviewMarkers: [],
      teachingArrows: [],
      ui: { ...baseSt.ui, showEcg: false, showSegments: false, showAnatomyLabels: false, reviewMode: false },
    };

    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    const { canvas, log } = makeMockCanvas();
    try {
      drawOverlay(canvas, hud, st, [], [], preview);
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }

    const vtiFills = log.paths.filter((p) => p.kind === 'fill' && p.style === 'rgba(255, 200, 87, 0.14)');
    assert.equal(vtiFills.length, 2, 'wrapped VTI must draw 2 separate fill polygons');
    assert.ok(
      vtiFills[0]!.points.every((p) => p.x >= 620 - 1e-6 && p.x <= 640 + 1e-6),
      `first fill must stay on right edge: ${JSON.stringify(vtiFills[0]!.points)}`,
    );
    assert.ok(
      vtiFills[1]!.points.every((p) => p.x >= -1e-6 && p.x <= 24 + 1e-6),
      `second fill must stay on left edge: ${JSON.stringify(vtiFills[1]!.points)}`,
    );
    const spanRects = log.rects.filter((r) => r.fillStyle === 'rgba(92, 200, 255, 0.14)');
    assert.deepEqual(
      spanRects.map((r) => [r.x, r.w]),
      [
        [600, 40],
        [0, 40],
      ],
      'wrapped auto-vti preview must paint 2 spans [600..640] and [0..40]',
    );

    // End-to-end drawOverlay for pending manual VTI traced right-to-left on wrapped beat (30 -> 10 -> 620):
    // must paint 2 cyan fills on [0..30] and [620..640] with zero flyback across headColumn=400.
    const { canvas: pendingCanvas, log: pendingLog } = makeMockCanvas();
    (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
    try {
      drawOverlay(
        pendingCanvas,
        hud,
        { ...st, activeTool: 'vti' as const, measurements: [] },
        pendingWrapPts,
      );
    } finally {
      if (prevWindow === undefined) delete (globalThis as { window?: unknown }).window;
      else (globalThis as { window?: unknown }).window = prevWindow;
    }
    const pendingFills = pendingLog.paths.filter(
      (p) => p.kind === 'fill' && p.style === 'rgba(92, 200, 255, 0.14)',
    );
    assert.equal(pendingFills.length, 2, 'pending right-to-left wrapped VTI must paint 2 cyan fill polygons');
    assert.ok(pendingFills[0]!.points.every((p) => p.x >= -1e-6 && p.x <= 30 + 1e-6));
    assert.ok(pendingFills[1]!.points.every((p) => p.x >= 620 - 1e-6 && p.x <= 640 + 1e-6));
  });
});
