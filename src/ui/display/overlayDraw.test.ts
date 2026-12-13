import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { computeSectorMapping, polarToPixel } from '@/simulator/renderer/scanConvert';
import { DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import {
  chipLabel,
  chipTechniqueDot,
  computeMmodeDepthTicks,
  computeValueChipLayout,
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
