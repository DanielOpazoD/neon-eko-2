import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  aseSweepDurationS,
  circularArea,
  dopplerShiftHz,
  dopplerVelocityFromShiftHz,
  vtiFromCmpsAndMs,
  vtiFromEnvelope,
} from '@/clinical/formulas';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import {
  colorPisaAliasingVelocityMps,
  computeDecelerationTime,
  computeLinearCm,
  computeMModeExcursionCm,
  computeMModeSlopeCmps,
  finalizePendingMeasurement,
  freeSlopePhtSpec,
  handleMeasurementToolClick,
  mitralSlope,
  OBLIQUE_BLIND_MESSAGE,
  pressureHalfTimeFromDtMs,
  resampleManualVti,
  runAutoSpectralVti,
  runAutoStripMeasure,
  slopeSeedPoint,
  stripVelocityAtY,
  summarizeManualVti,
  toolActsAt,
  type PendingMeasurement,
} from './measurementTools';
import { recomputeEditedMeasurement } from './measurementEdit';
import { computeLivePreview } from './measurementPreview';
import { reprojectStripGeometry } from './measurementPlacement';
import { Structure } from '@/simulator/anatomy/tissue';
import { computeSpectralTicks } from './overlayDraw';
import {
  estimateStripBeatIndex,
  stripColumnBeforeMove,
  stripColumnPhase,
  stripDeltaS,
  stripTimeAtX,
} from './measurementGeometry';

describe('measurement tools on the live image', () => {
  /** A PW frame: the sector above y = 200, the spectral strip below. */
  const pwFrame = (frozen: boolean) =>
    ({
      frozen,
      sector: { height: 200 },
      strip: { kind: 'spectral', y: 210, height: 150 },
    }) as unknown as SimOutput;

  it('blocks manual LV Simpson on the frozen oblique A2C and allows points again on recentering', () => {
    const previous = useSimStore.getState();
    try {
      previous.loadCase('normal-excellent-window');
      useSimStore.getState().setActiveMeasurement('lv-edv-simpson');
      const polar = { lines: 32, samples: 64, sectorRad: 1.4, depthCm: 16 };
      const structure = new Uint8Array(polar.lines * polar.samples);
      for (let line = 12; line < 16; line++) {
        const start = line * polar.samples;
        structure.fill(Structure.LvCavity, start + 20, start + 28);
        structure.fill(Structure.Lvot, start + 28, start + 34);
        structure.fill(Structure.AorticRoot, start + 34, start + 42);
      }
      const hud = { ...pwFrame(true), view: { bestViewId: 'a2c' }, polar, structure } as SimOutput;
      const point = { x: 50, y: 70 };
      const pending = { points: [] as typeof point[] };
      handleMeasurementToolClick(point, 1, hud, pending, () => {});
      assert.equal(pending.points.length, 0);
      assert.match(useSimStore.getState().error ?? '', /TSVI.*raíz aórtica/);
      pending.points = Array(5).fill(point);
      assert.equal(finalizePendingMeasurement(hud, pending, () => {}), false);
      assert.equal(useSimStore.getState().measurements.length, 0);
      structure.fill(Structure.LvCavity);
      handleMeasurementToolClick(point, 1, hud, pending, () => {});
      assert.equal(pending.points.length, 1);
      assert.equal(useSimStore.getState().error, null);
    } finally { useSimStore.setState(previous, true); }
  });

  it('times a strip column from the 2D frame on screen, wherever the cine left it', () => {
    // 100 columns of 10 ms, newest at column 99 acquired at 10.0 s; the cine shows the frame at 9.7 s, at ED of beat 5
    const strip = { kind: 'm-mode', x: 0, y: 300, width: 100, height: 100, columns: 100, headColumn: 99, secondsPerColumn: 0.01, headTimeS: 10 };
    const hud = { strip, phase: 0, rrS: 1, timeS: 9.7, beatIndex: 5 } as unknown as SimOutput;
    const at = (x: number) => stripColumnPhase(hud, x)!;
    assert.ok(Math.abs(at(69)) < 1e-9 || Math.abs(at(69) - 1) < 1e-9, `the column of the frame shown: ${at(69)}`);
    assert.ok(Math.abs(at(99) - 0.3) < 1e-9, `the head, 0.3 s after it: ${at(99)}`);
    assert.ok(Math.abs(at(59) - 0.9) < 1e-9, `0.1 s before it: ${at(59)}`);
    // without a head time the newest column is the frame shown, as before
    const live = { ...hud, strip: { ...strip, headTimeS: undefined } } as unknown as SimOutput;
    assert.ok(Math.abs(stripColumnPhase(live, 99)!) < 1e-9);
    assert.equal(estimateStripBeatIndex(hud, [{ x: 69, y: 320 }]), 5);
    assert.equal(estimateStripBeatIndex(hud, [{ x: 50, y: 320 }]), 4);
    const longLead = { ...hud, timeS: 8.7 } as unknown as SimOutput;
    assert.equal(estimateStripBeatIndex(longLead, [{ x: 99, y: 320 }]), 6, 'a column a beat newer than the frame shown');
  });

  it('acts where its tool measures: the sector for calipers, its own strip for the others', () => {
    const hud = pwFrame(false);
    assert.equal(toolActsAt('caliper', { x: 50, y: 100 }, hud), true);
    assert.equal(toolActsAt('caliper', { x: 50, y: 300 }, hud), false);
    assert.equal(toolActsAt('velocity', { x: 50, y: 300 }, hud), true);
    assert.equal(toolActsAt('velocity', { x: 50, y: 100 }, hud), false, 'the sector of a PW frame');
    assert.equal(toolActsAt('tapse', { x: 50, y: 300 }, hud), false, 'not an M-mode strip');
    const mmode = { ...hud, strip: { ...hud.strip, kind: 'm-mode' } } as SimOutput;
    assert.equal(toolActsAt('caliper', { x: 50, y: 300 }, mmode), true, 'the M-mode trace');
    assert.equal(toolActsAt('simpson', { x: 50, y: 300 }, mmode), false);
    assert.equal(toolActsAt('time', { x: 50, y: 300 }, hud), true);
    assert.equal(toolActsAt('none', { x: 50, y: 300 }, hud), false);
  });

  it('does not measure the spectral columns acquired before the last cursor or gate move', () => {
    // 100 columns of 10 ms, the newest (column 79) centred at 10.0 s; the gate moved at 9.705 s, the left edge of column
    // 50: columns 50–79 are at the new gate
    const strip = {
      kind: 'spectral', x: 0, y: 210, width: 100, height: 150, columns: 100, headColumn: 80, secondsPerColumn: 0.01,
      headTimeS: 10, positionSinceS: 9.705,
    };
    const hud = { ...pwFrame(true), strip } as unknown as SimOutput;
    for (const tool of ['velocity', 'vti', 'auto-vti', 'slope', 'time']) {
      assert.equal(toolActsAt(tool, { x: 79.5, y: 300 }, hud), true, `${tool}: the newest column`);
      assert.equal(toolActsAt(tool, { x: 50.2, y: 300 }, hud), true, `${tool}: the first column at the new gate`);
      assert.equal(toolActsAt(tool, { x: 49.8, y: 300 }, hud), false, `${tool}: the last column before the move`);
      assert.equal(toolActsAt(tool, { x: 90, y: 300 }, hud), false, `${tool}: the previous sweep, behind the head`);
    }
    // without a move every column is measured, as before
    const unmoved = { ...strip, positionSinceS: undefined };
    assert.equal(stripColumnBeforeMove(unmoved as SimOutput['strip'], 10), false);
    assert.equal(toolActsAt('velocity', { x: 10, y: 300 }, { ...hud, strip: unmoved } as unknown as SimOutput), true);
  });

  it('freezes the live image on a click where the tool would measure, and measures nothing yet', () => {
    const st = useSimStore.getState();
    st.loadCase('normal-excellent-window');
    st.setActiveTool('velocity');
    const pend = { points: [] as { x: number; y: number }[] };
    // on the sector, where a strip tool does not measure: nothing happens, as before
    handleMeasurementToolClick({ x: 50, y: 100 }, 1, pwFrame(false), pend, () => {});
    assert.equal(useSimStore.getState().frozen, false);
    // on the strip: the image freezes; the point goes on the frozen frame, with the next click
    handleMeasurementToolClick({ x: 50, y: 300 }, 1, pwFrame(false), pend, () => {});
    assert.equal(useSimStore.getState().frozen, true);
    assert.equal(useSimStore.getState().measurements.length, 0);
    assert.equal(pend.points.length, 0);
    useSimStore.getState().setActiveTool('none');
  });

  it('records Color modality & PISA aliasing velocity on Color calipers and converts slope DT to PHT for PHT specs', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('mvp-primary-mr');
    st.setModality('color');
    // baseline shifted toward the jet (away from the probe): v_a = 0.68 − 0.28
    st.setColor({ scaleMps: 0.68, baselineShiftMps: 0.28 });
    st.setActiveMeasurement('mr-pisa-radius');
    const polar = { lines: 8, samples: 8, depthCm: 16, sectorRad: 1.4 };
    const structure = new Uint8Array(64).fill(Structure.LvCavity);
    const colorHud = {
      frozen: true,
      frameId: 10,
      phase: 0.2,
      timeS: 0.2,
      sector: {
        width: 400,
        height: 300,
        apexX: 200,
        apexY: 10,
        pxPerCm: 20,
        depthCm: 16,
        sectorRad: 1.4,
        invertLR: false,
      },
      polar,
      structure,
      strip: { kind: null, y: 300, height: 0, topValue: 0, bottomValue: 0, secondsPerColumn: 0.005 },
      view: { bestViewId: 'a4c', score: 92, components: { gain: 0.9 } },
      gate: null,
      acquisition: {
        modality: 'color',
        color: { scaleMps: 0.68, baselineShiftMps: 0.28 },
        phaseMarks: {
          ejectionStart: 0.08,
          ejectionEnd: 0.38,
          mitralOpen: 0.45,
          eEnd: 0.68,
          aStart: 0.82,
          aEnd: 0.96,
          hasAWave: true,
        },
      },
    } as unknown as SimOutput;
    const pend = { points: [] as { x: number; y: number }[] };
    handleMeasurementToolClick({ x: 200, y: 120 }, 1, colorHud, pend, () => {});
    handleMeasurementToolClick({ x: 200, y: 140 }, 1, colorHud, pend, () => {});
    const pisa = useSimStore.getState().measurements.at(-1)!;
    assert.equal(pisa.measurementId, 'mr-pisa-radius');
    assert.equal(pisa.modality, 'color', 'Color-only protocol measurement must preserve color modality');
    assert.ok(Math.abs(pisa.value - 1.0) < 1e-6);
    assert.ok(
      Math.abs((pisa.derived?.aliasingVelocityMps ?? 0) - 0.4) < 1e-6,
      `Expected v_a = 0.40 m/s, got ${pisa.derived?.aliasingVelocityMps}`,
    );
    assert.equal(
      pisa.technique?.findings.find((f) => f.code === 'modality')?.level,
      'ok',
      'Color caliper must pass Color modality technique check instead of collapsing to 2d',
    );
    assert.ok(Math.abs(colorPisaAliasingVelocityMps({ scaleMps: 0.68, baselineShiftMps: 0.28 }) - 0.4) < 1e-9);
    // shifted the other way the same image aliases at 0.96 m/s
    assert.ok(Math.abs(colorPisaAliasingVelocityMps({ scaleMps: 0.68, baselineShiftMps: -0.28 }) - 0.96) < 1e-9);
    // the frozen map re-wraps at the live baseline: moved the wrong way after freezing, the shell drawn is the 0.96 one
    st.setColor({ baselineShiftMps: -0.28 });
    st.setActiveMeasurement('mr-pisa-radius');
    handleMeasurementToolClick({ x: 200, y: 120 }, 1, colorHud, pend, () => {});
    handleMeasurementToolClick({ x: 200, y: 140 }, 1, colorHud, pend, () => {});
    const shifted = useSimStore.getState().measurements.at(-1)!;
    assert.ok(
      Math.abs((shifted.derived?.aliasingVelocityMps ?? 0) - 0.96) < 1e-6,
      `Expected v_a = 0.96 m/s at the live baseline, got ${shifted.derived?.aliasingVelocityMps}`,
    );
    st.setColor({ baselineShiftMps: 0.28 });

    // Hatle conversion remains available for mitral PHT.
    assert.ok(Math.abs(pressureHalfTimeFromDtMs(200) - 58) < 1e-9);
    useSimStore.getState().setModality('cw');
    useSimStore.getState().setActiveMeasurement('ar-pht');
    const cwHud = {
      ...colorHud,
      strip: { kind: 'spectral', y: 300, height: 200, topValue: 4.0, bottomValue: -4.0, secondsPerColumn: 0.005 },
      view: { bestViewId: 'a5c', score: 90, components: { gain: 0.9 } },
      gate: { structure: Structure.Lvot, tissue: 1, flowPresent: true, flowAngleDeg: 10, lineStructures: [Structure.AorticValve, Structure.Lvot] },
      acquisition: { ...colorHud.acquisition, modality: 'cw' },
    } as unknown as SimOutput;
    const pendSlope = { points: [] as { x: number; y: number }[] };
    // topValue=+4, bottomValue=-4 across 200px => 0 m/s at y=400, +4 m/s at y=300, +2 m/s at y=350
    // Halving AR velocity over 100 ms spans two pressure half-lives.
    handleMeasurementToolClick({ x: 100, y: 300 }, 1, cwHud, pendSlope, () => {});
    handleMeasurementToolClick({ x: 120, y: 350 }, 1, cwHud, pendSlope, () => {});
    const pht = useSimStore.getState().measurements.at(-1)!;
    assert.equal(pht.measurementId, 'ar-pht');
    assert.ok(Math.abs(pht.value - 50) < 1e-6, `Expected AR PHT 50 ms, got ${pht.value}`);
    assert.ok(Math.abs((pht.derived?.dtMs ?? 0) - 200) < 1e-6);
    assert.equal(useSimStore.getState().activeTool, 'none', 'PISA and PHT end their sequences');
    useSimStore.getState().clearMeasurements();
  });

  it('reads a free slope on a CW strip as the PHT of the valve the line crosses, outside the exam', () => {
    const hud = (viewId: string | null, lineStructures: number[]) =>
      ({
        frozen: true,
        frameId: 40,
        phase: 0.55,
        timeS: 2,
        sector: { width: 400, height: 300, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
        // +4 m/s at y = 300, 0 at y = 400, 5 ms per pixel
        strip: { kind: 'spectral', y: 300, height: 200, topValue: 4.0, bottomValue: -4.0, secondsPerColumn: 0.005 },
        view: viewId ? { bestViewId: viewId, score: 90, components: { gain: 0.9 } } : null,
        gate: { structure: Structure.LvCavity, tissue: 1, flowPresent: true, flowAngleDeg: 10, lineStructures },
        acquisition: { modality: 'cw' },
      }) as unknown as SimOutput;
    const mitralLine = [Structure.LvApex, Structure.LvCavity, Structure.LaCavity];
    const aorticLine = [Structure.LvCavity, Structure.Lvot, Structure.AorticValve, Structure.AorticRoot];
    const rightLine = [Structure.RvCavity, Structure.TricuspidValve];
    assert.equal(freeSlopePhtSpec(hud('a4c', mitralLine), 'cw', true)?.id, 'mitral-pht');
    assert.equal(freeSlopePhtSpec(hud('a5c', aorticLine), 'cw', true)?.id, 'ar-pht');
    assert.equal(freeSlopePhtSpec(hud('a3c', aorticLine), 'cw', true)?.id, 'ar-pht');
    // the left ventricle is on every apical line: the mitral inflow line at A3C (the simulator's own CW mitral target)
    // is mitral, not AR; an AR line that reaches the atrium behind the root stays aortic
    const a3cMitralLine = [Structure.LvApex, Structure.LvCavity, Structure.MitralAnterior, Structure.LaCavity];
    assert.equal(freeSlopePhtSpec(hud('a3c', a3cMitralLine), 'cw', true)?.id, 'mitral-pht');
    assert.equal(freeSlopePhtSpec(hud('a3c', [...aorticLine, Structure.LaCavity]), 'cw', true)?.id, 'ar-pht');
    assert.equal(freeSlopePhtSpec(hud('a3c', [Structure.LvApex, Structure.LvCavity]), 'cw', true), undefined);
    assert.equal(freeSlopePhtSpec(hud('a4c', aorticLine), 'cw', true), undefined, 'no AR PHT at A4C');
    // PW (DT or PHT), the exam (it would name the view), a line through the right heart, no or another view: free
    assert.equal(freeSlopePhtSpec(hud('a4c', mitralLine), 'pw', true), undefined);
    assert.equal(freeSlopePhtSpec(hud('a4c', mitralLine), 'cw', false), undefined);
    assert.equal(freeSlopePhtSpec(hud('a4c', rightLine), 'cw', true), undefined);
    assert.equal(freeSlopePhtSpec(hud(null, mitralLine), 'cw', true), undefined);
    assert.equal(freeSlopePhtSpec(hud('plax', mitralLine), 'cw', true), undefined);

    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('mitral-stenosis-severe');
    st.setModality('cw');
    st.setActiveTool('slope');
    const slope = (h: SimOutput) => {
      const pend = { points: [] as { x: number; y: number }[] };
      // +4 → +2 m/s over 20 px (100 ms): DT 200 ms, PHT 58 ms
      handleMeasurementToolClick({ x: 100, y: 300 }, 1, h, pend, () => {});
      handleMeasurementToolClick({ x: 120, y: 350 }, 1, h, pend, () => {});
      return useSimStore.getState().measurements.at(-1)!;
    };
    const pht = slope(hud('a4c', mitralLine));
    assert.equal(pht.measurementId, 'mitral-pht');
    assert.equal(pht.label, 'Tiempo de hemipresión mitral (PHT)');
    assert.ok(Math.abs(pht.value - 58) < 1e-6, `Expected PHT 58 ms, got ${pht.value}`);
    assert.ok(Math.abs((pht.derived?.dtMs ?? 0) - 200) < 1e-6);
    assert.equal(useSimStore.getState().activeTool, 'slope', 'the free tool stays armed for the next beat');
    const dt = slope(hud('a4c', rightLine));
    assert.equal(dt.measurementId, null);
    assert.equal(dt.label, 'Tiempo de desaceleración');
    assert.ok(Math.abs(dt.value - 200) < 1e-6);
    useSimStore.getState().clearMeasurements();
    useSimStore.getState().setActiveTool('none');
  });

  it('measures colour M-mode Vp with the two-click M-mode caliper as the slope of the aliasing front', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('cmm');
    st.setActiveMeasurement('cmm-vp');
    assert.equal(useSimStore.getState().activeTool, 'tapse', 'Vp reuses the TAPSE two-click tool');
    const cmmHud = {
      frozen: true,
      frameId: 12,
      phase: 0.5,
      timeS: 0.5,
      rrS: 0.86,
      beatIndex: 3,
      sector: { width: 400, height: 300, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
      // 0.1 cm per row, 5 ms per column
      strip: { kind: 'm-mode', x: 0, y: 300, width: 400, height: 160, topValue: 0, bottomValue: 16, secondsPerColumn: 0.005, headColumn: 0, columns: 400 },
      view: { bestViewId: 'a4c', score: 90, components: { gain: 0.9 } },
      gate: { structure: Structure.LvCavity, tissue: 1, flowPresent: true, flowAngleDeg: 10, lineStructures: [Structure.LvCavity, Structure.MitralAnterior] },
      acquisition: { modality: 'cmm' },
    } as unknown as SimOutput;
    const pend = { points: [] as { x: number; y: number }[] };
    // two clicks in the same column give no slope: nothing is recorded and the points start over
    handleMeasurementToolClick({ x: 100, y: 420 }, 1, cmmHud, pend, () => {});
    handleMeasurementToolClick({ x: 100, y: 380 }, 1, cmmHud, pend, () => {});
    assert.equal(useSimStore.getState().measurements.length, 0);
    assert.equal(pend.points.length, 0);
    // mitral plane at 12 cm, then 4 cm toward the apex 60 ms later: 4 cm / 0.06 s = 66.7 cm/s
    handleMeasurementToolClick({ x: 100, y: 420 }, 1, cmmHud, pend, () => {});
    handleMeasurementToolClick({ x: 112, y: 380 }, 1, cmmHud, pend, () => {});
    const vp = useSimStore.getState().measurements.at(-1)!;
    assert.equal(vp.measurementId, 'cmm-vp');
    assert.equal(vp.kind, 'velocity');
    assert.equal(vp.units, 'cm/s');
    assert.equal(vp.modality, 'cmm');
    assert.equal(vp.label, 'Velocidad de propagación (Vp)');
    assert.ok(Math.abs(vp.value - 200 / 3) < 1e-6, `Expected 66.7 cm/s, got ${vp.value}`);
    assert.deepEqual(vp.geometry, [{ x: 100, y: 420 }, { x: 112, y: 380 }]);
    const levels = Object.fromEntries(vp.technique!.findings.map((f) => [f.code, f.level]));
    assert.equal(levels.modality, 'ok');
    assert.equal(levels.view, 'ok');
    assert.equal(levels.placement, 'ok');
    useSimStore.getState().clearMeasurements();
  });

  it('measures M-mode LV dimensions with the caliper on the trace, judged on the column clicked', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('m-mode');
    const lvLine = [Structure.RvCavity, Structure.LvWallSeptal, Structure.LvCavity, Structure.LvWallInferior];
    const mHud = {
      frozen: true, frameId: 40, phase: 0.5, timeS: 6, rrS: 0.86, beatIndex: 6,
      sector: { width: 400, height: 300, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
      // 0.1 cm per row; one 5 ms column per pixel, the newest at the left edge: x = 314 is 0.43 s (half an RR) back
      strip: { kind: 'm-mode', x: 0, y: 300, width: 400, height: 160, topValue: 0, bottomValue: 16, secondsPerColumn: 0.005, headColumn: 0, columns: 400 },
      view: { bestViewId: 'plax', score: 90, components: { gain: 0.9 } },
      gate: { structure: Structure.LvCavity, tissue: 1, flowPresent: false, flowAngleDeg: null, lineStructures: lvLine },
      acquisition: { modality: 'm-mode', phaseMarks: { ejectionStart: 0.1, ejectionEnd: 0.4, endSystole: 0.4, mitralOpen: 0.48,
        eEnd: 0.65, aStart: 0.82, aEnd: 0.95, hasAWave: true } },
    } as unknown as SimOutput;
    const pend = { points: [] as { x: number; y: number }[] };
    const levels = (ms = useSimStore.getState().measurements.at(-1)!) =>
      Object.fromEntries(ms.technique!.findings.map((f) => [f.code, f.level]));
    try {
      st.setActiveMeasurement('lv-edd');
      // an end on the 2D image, then one on the trace: the caliper starts again on the trace
      handleMeasurementToolClick({ x: 200, y: 150 }, 1, mHud, pend, () => {});
      handleMeasurementToolClick({ x: 314, y: 340 }, 1, mHud, pend, () => {});
      assert.equal(pend.points.length, 1);
      // the second end goes on the first one's column: a vertical caliper of 6 cm
      handleMeasurementToolClick({ x: 320, y: 400 }, 1, mHud, pend, () => {});
      const edd = useSimStore.getState().measurements.at(-1)!;
      assert.equal(edd.measurementId, 'lv-edd');
      assert.equal(edd.kind, 'linear');
      assert.equal(edd.modality, 'm-mode');
      assert.ok(edd.captureStrip && !edd.captureSector);
      assert.deepEqual(edd.geometry, [{ x: 314, y: 340 }, { x: 314, y: 400 }]);
      assert.ok(Math.abs(edd.value - 6) < 1e-9, `${edd.value}`);
      // the frozen frame is mid-systole (0.5); the column clicked is the QRS
      assert.equal(levels().phase, 'ok');
      assert.equal(levels().placement, 'ok');
      // late in diastole, on a cursor line that misses the ventricle
      st.setActiveMeasurement('lv-edd');
      const offLine = { ...mHud, gate: { ...mHud.gate!, lineStructures: [Structure.RvCavity, Structure.AorticRoot] } } as SimOutput;
      handleMeasurementToolClick({ x: 100, y: 340 }, 1, offLine, pend, () => {});
      handleMeasurementToolClick({ x: 100, y: 400 }, 1, offLine, pend, () => {});
      assert.equal(levels().phase, 'invalid');
      assert.equal(levels().placement, 'invalid');
    } finally {
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().clearMeasurements();
    }
  });

  it('arms the next measurement of the sequence on the same strip, and puts the tool down after the last', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('pw');
    const pwHud = {
      frozen: true,
      frameId: 30,
      phase: 0.6,
      timeS: 4,
      sector: { width: 400, height: 300, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
      // +1.5 m/s at y = 300, 0 at y = 450, 5 ms per pixel
      strip: { kind: 'spectral', x: 0, y: 300, height: 200, topValue: 1.5, bottomValue: -0.5, secondsPerColumn: 0.005, acquisitionId: 9 },
      view: { bestViewId: 'a4c', score: 92, components: { gain: 0.9 } },
      gate: null,
      acquisition: { modality: 'pw', stripAcquisitionId: 9, caseId: st.caseId, sessionEpoch: st.sessionEpoch },
    } as unknown as SimOutput;
    const pend = { points: [] as { x: number; y: number }[] };
    try {
      st.setActiveMeasurement('mitral-e');
      handleMeasurementToolClick({ x: 100, y: 370 }, 1, pwHud, pend, () => {});
      assert.equal(useSimStore.getState().measurements.at(-1)?.measurementId, 'mitral-e');
      assert.equal(useSimStore.getState().activeMeasurementId, 'mitral-a');
      assert.equal(useSimStore.getState().activeTool, 'velocity');
      handleMeasurementToolClick({ x: 160, y: 400 }, 1, pwHud, pend, () => {});
      assert.equal(useSimStore.getState().activeMeasurementId, 'mitral-dt');
      assert.equal(useSimStore.getState().activeTool, 'slope');
      handleMeasurementToolClick({ x: 100, y: 370 }, 1, pwHud, pend, () => {});
      handleMeasurementToolClick({ x: 120, y: 400 }, 1, pwHud, pend, () => {});
      assert.equal(useSimStore.getState().measurements.at(-1)?.measurementId, 'mitral-dt');
      assert.equal(useSimStore.getState().activeMeasurementId, null);
      assert.equal(useSimStore.getState().activeTool, 'none');
      // E again on this strip (another beat): A and TD E are on it already, so the tool goes down
      useSimStore.getState().setActiveMeasurement('mitral-e');
      handleMeasurementToolClick({ x: 300, y: 372 }, 1, pwHud, pend, () => {});
      assert.equal(useSimStore.getState().activeTool, 'none');
      // a new strip acquisition starts the sequence again
      useSimStore.getState().setActiveMeasurement('mitral-e');
      const nextStrip = { ...pwHud, strip: { ...pwHud.strip, acquisitionId: 10 } } as SimOutput;
      handleMeasurementToolClick({ x: 100, y: 370 }, 1, nextStrip, pend, () => {});
      assert.equal(useSimStore.getState().activeMeasurementId, 'mitral-a');
    } finally {
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().clearMeasurements();
    }
  });

  /** A frozen spectral strip of acquisition `acq`: +1.5 m/s at y = 300, 0 at y = 450, 5 ms per pixel. */
  const spectralHud = (modality: 'pw' | 'cw' | 'tdi', viewId: string, acq = 9) => {
    const st = useSimStore.getState();
    return {
      frozen: true,
      frameId: 30,
      phase: 0.6,
      timeS: 4,
      beatIndex: 3,
      rrS: 1,
      sector: { width: 400, height: 300, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
      strip: { kind: 'spectral', x: 0, y: 300, height: 200, topValue: 1.5, bottomValue: -0.5, secondsPerColumn: 0.005, acquisitionId: acq },
      view: { bestViewId: viewId, score: 92, components: { gain: 0.9 } },
      gate: null,
      acquisition: { modality, stripAcquisitionId: acq, caseId: st.caseId, sessionEpoch: st.sessionEpoch },
    } as unknown as SimOutput;
  };

  it('retains pulmonary S polarity in the preview, saved caliper and edit on either display orientation', () => {
    const initial = useSimStore.getState();
    const initialHud = useHudStore.getState().hud;
    try {
      for (const invert of [false, true]) {
        useSimStore.setState({ mode: 'sandbox', modality: 'pw', measurements: [] });
        initial.setActiveMeasurement('pv-s');
        const hud = spectralHud('pw', 'a4c');
        hud.strip.width = hud.strip.columns = 400;
        hud.acquisition!.spectral = { ...initial.spectral, invert };
        const point = { x: 100, y: invert ? 425 : 475 };
        assert.equal(computeLivePreview('velocity', 'pv-s', [], point, hud, 'pw')?.label, '-0.25 m/s');
        handleMeasurementToolClick(point, 1, hud, { points: [] }, () => {});
        const measured = useSimStore.getState().measurements.at(-1)!;
        assert.equal(measured.value, -0.25);
        const edit = recomputeEditedMeasurement(measured, 0, { x: 100, y: invert ? 420 : 480 }, hud, {
          phaseMarks: null, lvLengthCm: null, color: initial.color,
        });
        assert.ok(edit && Math.abs(edit.patch.value! + 0.30) < 1e-6);
      }
    } finally {
      useSimStore.setState(initial, true);
      useHudStore.getState().setHud(initialHud);
    }
  });

  it('saves and edits manual tissue velocities without a pressure gradient', () => {
    const initial = useSimStore.getState();
    const initialHud = useHudStore.getState().hud;
    try {
      useSimStore.setState({ mode: 'sandbox', modality: 'tdi', measurements: [] });
      initial.setActiveMeasurement('rv-s-prime');
      const hud = spectralHud('tdi', 'rv-focused');
      hud.strip.width = hud.strip.columns = 400;
      handleMeasurementToolClick({ x: 100, y: 437 }, 1, hud, { points: [] }, () => {});
      const measured = useSimStore.getState().measurements.at(-1)!;
      assert.ok(Math.abs(measured.value - 13) < 1e-6);
      assert.equal(measured.derived?.gradientMmHg, undefined);
      const old = { ...measured, derived: { gradientMmHg: 0.0676 } };
      const edit = recomputeEditedMeasurement(old, 0, { x: 100, y: 438 }, hud, {
        phaseMarks: null, lvLengthCm: null, color: initial.color,
      });
      assert.ok(edit && Math.abs(edit.patch.value! - 12) < 1e-6);
      assert.equal(edit.patch.derived?.gradientMmHg, undefined);
    } finally {
      useSimStore.setState(initial, true);
      useHudStore.getState().setHud(initialHud);
    }
  });

  it('starts TD E and AR PHT at the peak already measured on this strip', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('pw');
    const pwHud = spectralHud('pw', 'a4c');
    const pend = { points: [] as { x: number; y: number }[] };
    try {
      st.setActiveMeasurement('mitral-e');
      handleMeasurementToolClick({ x: 100, y: 370 }, 1, pwHud, pend, () => {});
      handleMeasurementToolClick({ x: 160, y: 400 }, 1, pwHud, pend, () => {});
      const now = useSimStore.getState();
      assert.equal(now.activeMeasurementId, 'mitral-dt');
      const seed = slopeSeedPoint(now.activeMeasurementId, now.measurements, pwHud);
      assert.deepEqual(seed, { x: 100, y: 370 });
      // one click on the slope saves the DT a repeated click on E would give
      pend.points = [seed!];
      handleMeasurementToolClick({ x: 120, y: 400 }, 1, pwHud, pend, () => {});
      const dt = useSimStore.getState().measurements.at(-1)!;
      assert.equal(dt.measurementId, 'mitral-dt');
      assert.equal(dt.value, computeDecelerationTime({ x: 100, y: 370 }, { x: 120, y: 400 }, pwHud.strip)!.dtMs);
      // E on another acquisition, a frozen strip not on screen, or a spec with no peak to start from: no seed
      assert.equal(slopeSeedPoint('mitral-dt', now.measurements, spectralHud('pw', 'a4c', 10)), null);
      assert.equal(slopeSeedPoint('mitral-dt', now.measurements, { ...pwHud, frozen: false }), null);
      assert.equal(slopeSeedPoint('mitral-a', now.measurements, pwHud), null);
      assert.equal(slopeSeedPoint('ar-pht', now.measurements, pwHud), null, 'AR PHT starts at AR Vmax, not E');
    } finally {
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().clearMeasurements();
    }
  });

  it('ignores a slope end that barely leaves the peak, keeping the peak point', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('pw');
    // +1.5 m/s at y = 300, 0 at y = 450: 0.01 m/s per pixel; E 0.8 m/s at y = 370
    const pwHud = { ...spectralHud('pw', 'a4c'), gate: { structure: Structure.LvCavity, lineStructures: [] } } as unknown as SimOutput;
    const seed = { x: 100, y: 370 };
    const count = () => useSimStore.getState().measurements.length;
    try {
      st.setActiveMeasurement('mitral-dt');
      const pend = { points: [seed] };
      // 98 % of E, 20 ms later: extrapolated, a DT of about 1 s; nothing is saved and the seeded E stays
      handleMeasurementToolClick({ x: 104, y: 371.6 }, 1, pwHud, pend, () => {});
      assert.equal(count(), 0);
      assert.deepEqual(pend.points, [seed]);
      // 80 % of E is still too high on a mitral slope
      handleMeasurementToolClick({ x: 110, y: 386 }, 1, pwHud, pend, () => {});
      assert.equal(count(), 0);
      assert.deepEqual(pend.points, [seed]);
      // 40 % of E: the DT is saved
      handleMeasurementToolClick({ x: 120, y: 418 }, 1, pwHud, pend, () => {});
      assert.equal(useSimStore.getState().measurements.at(-1)?.measurementId, 'mitral-dt');

      // an AR slope stays shallow over the whole diastole in a mild AR: 80 % of its Vmax still measures, 95 % does not
      st.clearMeasurements();
      st.setModality('cw');
      const cwHud = { ...spectralHud('cw', 'a5c'), gate: { structure: Structure.Lvot, lineStructures: [Structure.AorticValve] } } as unknown as SimOutput;
      st.setActiveMeasurement('ar-pht');
      const peak = { x: 100, y: 310 }; // 1.4 m/s
      const ar = { points: [peak] };
      handleMeasurementToolClick({ x: 104, y: 317 }, 1, cwHud, ar, () => {});
      assert.equal(count(), 0);
      assert.deepEqual(ar.points, [peak]);
      handleMeasurementToolClick({ x: 160, y: 338 }, 1, cwHud, ar, () => {});
      assert.equal(useSimStore.getState().measurements.at(-1)?.measurementId, 'ar-pht');
    } finally {
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().clearMeasurements();
    }
  });

  it('drops a stray first slope point on a click that is no slope from it', () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('pw');
    st.setActiveMeasurement(null);
    st.setActiveTool('slope');
    const pwHud = { ...spectralHud('pw', 'a4c'), gate: { structure: Structure.LvCavity, lineStructures: [] } } as unknown as SimOutput;
    const count = () => useSimStore.getState().measurements.length;
    const pend = { points: [] as { x: number; y: number }[] };
    try {
      handleMeasurementToolClick({ x: 100, y: 445 }, 1, pwHud, pend, () => {}); // 0.05 m/s, by the baseline
      handleMeasurementToolClick({ x: 120, y: 370 }, 1, pwHud, pend, () => {}); // the E peak, above it
      assert.equal(count(), 0);
      assert.deepEqual(pend.points, [], 'the stray point is dropped');
      handleMeasurementToolClick({ x: 120, y: 370 }, 1, pwHud, pend, () => {});
      handleMeasurementToolClick({ x: 140, y: 418 }, 1, pwHud, pend, () => {});
      assert.equal(count(), 1, 'the next peak and slope save a DT');
    } finally {
      useSimStore.getState().setActiveTool('none');
      useSimStore.getState().clearMeasurements();
    }
  });

  it('holds a free slope to the mitral limit only on a mitral strip', () => {
    const gate = (structure: number, lineStructures: number[] = []) =>
      ({ gate: { structure, lineStructures } }) as unknown as SimOutput;
    assert.equal(mitralSlope('mitral-dt', gate(Structure.Lvot), 'pw'), true);
    assert.equal(mitralSlope('mitral-pht', gate(Structure.Lvot), 'cw'), true);
    assert.equal(mitralSlope('ar-pht', gate(Structure.LvCavity), 'cw'), false);
    assert.equal(mitralSlope(null, gate(Structure.LvCavity), 'pw'), true, 'a free PW slope at the mitral tips');
    assert.equal(mitralSlope(null, gate(Structure.Lvot), 'pw'), false);
    assert.equal(mitralSlope(null, gate(Structure.LvCavity, [Structure.LvCavity, Structure.LaCavity]), 'cw'), true);
    assert.equal(
      mitralSlope(null, gate(Structure.LvCavity, [Structure.LvCavity, Structure.AorticValve, Structure.LaCavity]), 'cw'),
      false,
      'an AR line that reaches the atrium stays aortic',
    );
    assert.equal(mitralSlope(null, { gate: null } as unknown as SimOutput, 'pw'), false);
  });

  it('keeps the first strip point when the strip is redrawn at another size between the clicks', () => {
    // the image bar wrapping after the first click (1024 px landscape) shrank the strip: TD E and VTI read the same
    // seconds and m/s as without the resize. +1.5 m/s at the top, -0.5 at the bottom, 2 s across, head at 10 s
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('pw');
    const base = spectralHud('pw', 'a4c');
    const wide = { ...base.strip, width: 400, columns: 400, headColumn: 200, headTimeS: 10 };
    const small = { ...wide, y: 288, height: 176, width: 300, columns: 300, headColumn: 150, secondsPerColumn: 2 / 300 };
    const onA = { ...base, strip: wide } as SimOutput;
    const onB = { ...base, strip: small } as SimOutput;
    const toB = (p: { x: number; y: number }) => reprojectStripGeometry([p], wide, small)![0]!;
    const last = () => useSimStore.getState().measurements.at(-1)!;
    try {
      // TD E: the E peak (0.8 m/s), then the slope end 150 ms later (0.4 m/s)
      const peak = { x: 100, y: 370 };
      const end = { x: 130, y: 410 };
      st.setActiveMeasurement('mitral-dt');
      const pend: PendingMeasurement = { points: [] };
      handleMeasurementToolClick(peak, 1, onA, pend, () => {});
      handleMeasurementToolClick(end, 1, onA, pend, () => {});
      const dtNoResize = last().value;
      useSimStore.getState().clearMeasurements();
      useSimStore.getState().setActiveMeasurement('mitral-dt');
      handleMeasurementToolClick(peak, 1, onA, pend, () => {});
      handleMeasurementToolClick(toB(end), 1, onB, pend, () => {});
      assert.equal(last().measurementId, 'mitral-dt');
      assert.ok(Math.abs(last().value - dtNoResize) < 1e-6, `DT ${last().value} vs ${dtNoResize} ms`);
      // the raw first pixel on the smaller strip is another time and velocity: no DT, or another one
      const raw = computeDecelerationTime(peak, toB(end), small)?.dtMs;
      assert.ok(raw === undefined || Math.abs(raw - dtNoResize) > 5, `raw ${raw} vs ${dtNoResize} ms`);

      // free manual VTI: two points on each strip, finished (Enter) after the resize
      const trace = [{ x: 100, y: 450 }, { x: 110, y: 370 }, { x: 130, y: 410 }, { x: 140, y: 450 }];
      useSimStore.getState().clearMeasurements();
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().setActiveTool('vti');
      const vti: PendingMeasurement = { points: [] };
      for (const p of trace) handleMeasurementToolClick(p, 1, onA, vti, () => {});
      assert.equal(finalizePendingMeasurement(onA, vti, () => {}), true);
      const vtiNoResize = last().value;
      useSimStore.getState().setActiveTool('vti');
      handleMeasurementToolClick(trace[0]!, 1, onA, vti, () => {});
      handleMeasurementToolClick(trace[1]!, 1, onA, vti, () => {});
      handleMeasurementToolClick(toB(trace[2]!), 1, onB, vti, () => {});
      handleMeasurementToolClick(toB(trace[3]!), 1, onB, vti, () => {});
      assert.equal(finalizePendingMeasurement(onB, vti, () => {}), true);
      assert.ok(Math.abs(last().value - vtiNoResize) < 1e-6, `VTI ${last().value} vs ${vtiNoResize} cm`);
      // all four on the larger strip, Enter once it is smaller
      useSimStore.getState().setActiveTool('vti');
      for (const p of trace) handleMeasurementToolClick(p, 1, onA, vti, () => {});
      assert.equal(finalizePendingMeasurement(onB, vti, () => {}), true);
      assert.ok(Math.abs(last().value - vtiNoResize) < 1e-6, `VTI ${last().value} vs ${vtiNoResize} cm`);
    } finally {
      useSimStore.getState().setActiveTool('none');
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().clearMeasurements();
    }
  });

  it('records AV Vmax from a two-click AV VTI trace, so the sequence asks for nothing more', async () => {
    const st = useSimStore.getState();
    st.setMode('sandbox');
    st.loadCase('normal-excellent-window');
    st.setModality('cw');
    if (!useSimStore.getState().frozen) useSimStore.getState().toggleFreeze();
    const cwHud = spectralHud('cw', 'a5c');
    useHudStore.getState().setHud(cwHud);
    const velocitiesMps = [0.4, 1.1, 1.6, 1.3, 0.5];
    const request = frameBus.request;
    frameBus.request = () =>
      Promise.resolve({ kind: 'autoTrace', velocitiesMps, secondsPerColumn: 0.005, x0: 100, pixelsPerColumn: 4 });
    const pend = { points: [] as { x: number; y: number }[] };
    try {
      useSimStore.getState().setActiveMeasurement('av-vti');
      handleMeasurementToolClick({ x: 100, y: 400 }, 1, cwHud, pend, () => {});
      handleMeasurementToolClick({ x: 120, y: 400 }, 1, cwHud, pend, () => {});
      await new Promise((resolve) => setTimeout(resolve, 0));
      const ms = useSimStore.getState().measurements;
      assert.deepEqual(ms.map((m) => m.measurementId), ['av-vti', 'av-vmax']);
      const vmax = ms[1]!;
      assert.equal(vmax.value, 1.6);
      assert.equal(vmax.units, 'm/s');
      assert.deepEqual(vmax.geometry, [ms[0]!.geometry[2]]);
      assert.equal(vmax.beatIndex, ms[0]!.beatIndex);
      assert.equal(useSimStore.getState().activeMeasurementId, null);
      // a Vmax already clicked on this beat is not doubled
      useSimStore.getState().removeMeasurement(ms[0]!.id);
      velocitiesMps[2] = 1.4;
      useSimStore.getState().setActiveMeasurement('av-vti');
      handleMeasurementToolClick({ x: 100, y: 400 }, 1, cwHud, pend, () => {});
      handleMeasurementToolClick({ x: 120, y: 400 }, 1, cwHud, pend, () => {});
      await new Promise((resolve) => setTimeout(resolve, 0));
      assert.deepEqual(useSimStore.getState().measurements.map((m) => m.measurementId), ['av-vmax', 'av-vti']);
      const [peak, replacement] = useSimStore.getState().measurements;
      assert.equal(peak!.id, vmax.id);
      assert.equal(peak!.autoVtiId, replacement!.id);
      assert.equal(peak!.value, 1.4);
    } finally {
      frameBus.request = request;
      useSimStore.getState().setActiveMeasurement(null);
      useSimStore.getState().clearMeasurements();
      if (useSimStore.getState().frozen) useSimStore.getState().toggleFreeze();
    }
  });

  it('orders wrapped auto-vti clicks chronologically (x0 > x1), wraps returned polyline x into strip, and rejects headColumn crossings', async () => {
    const previous = useSimStore.getState();
    const request = frameBus.request;
    const spc = 2 / 640;
    const wrappedStrip = {
      kind: 'spectral' as const,
      x: 10,
      y: 300,
      width: 640,
      height: 200,
      columns: 640,
      headColumn: 400,
      headTimeS: 10,
      secondsPerColumn: spc,
      topValue: 2.0,
      bottomValue: -2.0,
      acquisitionId: 12,
    };
    const sent: Array<{ x0: number; x1: number }> = [];
    try {
      useSimStore.getState().setMode('sandbox');
      useSimStore.getState().loadCase('normal-excellent-window');
      useSimStore.getState().setModality('pw');
      if (!useSimStore.getState().frozen) useSimStore.getState().toggleFreeze();
      const st = useSimStore.getState();
      const hud = {
        frozen: true,
        frameId: 50,
        phase: 0.5,
        timeS: 10,
        beatIndex: 10,
        rrS: 0.85,
        sector: { width: 660, height: 300, apexX: 330, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
        strip: wrappedStrip,
        view: { bestViewId: 'a5c', score: 92, components: { gain: 0.9 } },
        gate: null,
        acquisition: { modality: 'pw', stripAcquisitionId: 12, caseId: st.caseId, sessionEpoch: st.sessionEpoch },
      } as unknown as SimOutput;
      useHudStore.getState().setHud(hud);

      frameBus.request = (req) => {
        if (req.kind === 'autoTrace') {
          sent.push({ x0: req.x0, x1: req.x1 });
          return Promise.resolve({
            kind: 'autoTrace',
            velocitiesMps: [0, -0.8, -1.1, -0.7, 0],
            secondsPerColumn: spc * 16,
            x0: 620,
            pixelsPerColumn: 16,
          });
        }
        return Promise.resolve(null);
      };

      // 1) Clicks crossing headColumn (x = 410 -> headX = 410): x = 370 (left) and x = 450 (right) -> rejected
      useSimStore.getState().setActiveMeasurement('lvot-vti');
      const pend: PendingMeasurement = { points: [] };
      handleMeasurementToolClick({ x: 370, y: 400 }, 1, hud, pend, () => {});
      handleMeasurementToolClick({ x: 450, y: 400 }, 1, hud, pend, () => {});
      await new Promise((r) => setTimeout(r, 0));
      assert.equal(sent.length, 0, 'selection straddling headColumn must not invoke autoTrace');
      assert.equal(pend.points.length, 0);

      // 2) Wrapped beat across W -> 0 clicked in reverse order (end x=40 first, start x=630 second)
      handleMeasurementToolClick({ x: 40, y: 400 }, 1, hud, pend, () => {});
      handleMeasurementToolClick({ x: 630, y: 400 }, 1, hud, pend, () => {});
      await new Promise((r) => setTimeout(r, 0));
      assert.deepEqual(sent, [{ x0: 620, x1: 30 }], 'x0 > x1 must be sent in chronological order');
      const vti = useSimStore.getState().measurements.at(-1)!;
      assert.equal(vti.measurementId, 'lvot-vti');
      // res.x0=620, step=16 -> raw 620, 636, 652->12, 668->28, 684->44 -> + strip.x (10)
      assert.deepEqual(
        vti.geometry.map((p) => p.x),
        [630, 646, 22, 38, 54],
      );
      assert.ok(
        vti.geometry.every((p) => p.x >= wrappedStrip.x && p.x < wrappedStrip.x + wrappedStrip.width),
        'wrapped polyline x coordinates must stay inside [strip.x, strip.x + strip.width)',
      );
      assert.equal(vti.beatIndex, 9, 'wrapped trace beatIndex must use mean stripTimeAtX, not linear pixel average');
    } finally {
      frameBus.request = request;
      useSimStore.setState(previous, true);
    }
  });

  it('estimates strip beatIndex from mean stripTimeAtX on wrapped traces and excludes extrapolated slope intercepts', () => {
    const spc = 2 / 640; // 2 s sweep
    const strip = {
      kind: 'spectral' as const,
      x: 0,
      y: 200,
      width: 640,
      height: 200,
      columns: 640,
      headColumn: 400,
      headTimeS: 10,
      secondsPerColumn: spc,
      topValue: 2.0,
      bottomValue: -2.0,
      acquisitionId: 4,
    };
    // rrS = 0.85 s, phase = 0.5 => current beat 10 started at 9.575 s, beat 9 is [8.725, 9.575), beat 8 is [7.875, 8.725)
    const hud = {
      frozen: true,
      frameId: 30,
      phase: 0.5,
      timeS: 10,
      rrS: 0.85,
      beatIndex: 10,
      strip,
      sector: { width: 640, height: 200, apexX: 320, apexY: 0, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
      acquisition: { modality: 'cw', stripAcquisitionId: 4 },
    } as unknown as SimOutput;

    // Wrapped trace across W -> 0: x = 630, 638, 6, 20 => mean time ≈ 8.76 s => beat 9 (linear average x=323.5 would give beat 10!)
    const wrappedBeat = estimateStripBeatIndex(hud, [
      { x: 630, y: 300 },
      { x: 638, y: 250 },
      { x: 6, y: 210 },
      { x: 20, y: 300 },
    ]);
    assert.equal(wrappedBeat, 9);

    // Severe mitral stenosis slope: peak at x=300 (t=9.69 s -> beat 10), slope at x=340 (t=9.81 s -> beat 10),
    // extrapolated intercept at x=460 (crosses headColumn=400 -> t=8.19 s, 2 beats earlier!).
    // With kind='time', excluding p[2] keeps beat 10 both directly and through recomputeEditedMeasurement.
    const msSlopePts = [
      { x: 300, y: 220 }, // 1.6 m/s
      { x: 340, y: 240 }, // 1.2 m/s (drops 0.4 over 40 cols -> extra 120 cols -> intercept x=460 across headColumn!)
      { x: 460, y: 300 },
    ];
    assert.equal(estimateStripBeatIndex(hud, msSlopePts, 'time'), 10);
    // Without kind='time' (e.g. a 3-point VTI caller omitting kind), all 3 points are averaged (never truncated)
    const threePtVti = [
      { x: 250, y: 300 }, // t ≈ 9.53 s (beat 9)
      { x: 270, y: 220 }, // t ≈ 9.59 s (beat 10)
      { x: 290, y: 300 }, // t ≈ 9.66 s (beat 10) -> mean(all 3)=9.59 s (beat 10), whereas mean(first 2)=9.56 s (beat 9)
    ];
    assert.equal(estimateStripBeatIndex(hud, threePtVti), 10);
    assert.equal(estimateStripBeatIndex(hud, threePtVti, 'vti'), 10);
    const edited = recomputeEditedMeasurement(
      {
        id: 'ms-pht-1',
        kind: 'time',
        label: 'PHT mitral',
        measurementId: 'mitral-pht',
        technique: null,
        value: 200,
        units: 'ms',
        modality: 'cw',
        sourceViewId: 'a4c',
        viewScore: 90,
        frameId: 30,
        phase: 0.5,
        timeS: 10,
        beatIndex: 8,
        geometry: msSlopePts,
        captureStrip: strip,
        acquisition: hud.acquisition,
        imageQualityScore: 90,
        userAssisted: false,
        referenceGuidelineIds: [],
        createdAt: '2026-01-01T00:00:00Z',
      },
      1,
      { x: 345, y: 240 },
      hud,
      { phaseMarks: null, lvLengthCm: null, color: { scaleMps: 0.68, baselineShiftMps: 0 } },
    );
    assert.ok(edited);
    assert.equal(edited.patch.beatIndex, 10, 'measurementEdit.ts:374 must keep beat 10 even when intercept crosses headColumn');
  });

  it('uses a blind neutral oblique-plane error in active exam mode without naming A2C, LVOT, or aortic root', () => {
    const previous = useSimStore.getState();
    try {
      useSimStore.getState().setMode('exam', 'normal-excellent-window');
      useSimStore.getState().setActiveMeasurement('lv-edv-simpson');
      const polar = { lines: 32, samples: 64, sectorRad: 1.4, depthCm: 16 };
      const structure = new Uint8Array(polar.lines * polar.samples);
      for (let line = 12; line < 16; line++) {
        const start = line * polar.samples;
        structure.fill(Structure.LvCavity, start + 20, start + 28);
        structure.fill(Structure.Lvot, start + 28, start + 34);
        structure.fill(Structure.AorticRoot, start + 34, start + 42);
      }
      const hud = { ...pwFrame(true), view: { bestViewId: 'a2c' }, polar, structure } as SimOutput;
      const pend = { points: [] as { x: number; y: number }[] };
      handleMeasurementToolClick({ x: 50, y: 70 }, 1, hud, pend, () => {});
      const err = useSimStore.getState().error ?? '';
      assert.equal(err, OBLIQUE_BLIND_MESSAGE);
      assert.doesNotMatch(err, /A2C|TSVI|raíz aórtica/i);
      structure.fill(Structure.LvCavity);
      handleMeasurementToolClick({ x: 50, y: 70 }, 1, hud, pend, () => {});
      assert.equal(useSimStore.getState().error, null, 'recentering clears the blind oblique error');
    } finally {
      useSimStore.setState(previous, true);
    }
  });

  it('populates derived.areaCm2 when placing lvot-diameter manually with the 2D caliper', () => {
    const previous = useSimStore.getState();
    try {
      useSimStore.getState().setMode('sandbox');
      useSimStore.getState().loadCase('normal-excellent-window');
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setActiveMeasurement('lvot-diameter');
      const hud = {
        frozen: true,
        frameId: 12,
        phase: 0.2,
        timeS: 0.2,
        beatIndex: 2,
        rrS: 0.85,
        sector: { width: 400, height: 300, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
        polar: { lines: 8, samples: 8, depthCm: 16, sectorRad: 1.4 },
        structure: new Uint8Array(64).fill(Structure.Lvot),
        strip: { kind: null, x: 0, y: 300, width: 400, height: 0, topValue: 0, bottomValue: 0, secondsPerColumn: 0.005 },
        view: { bestViewId: 'plax', score: 92, components: { gain: 0.9 } },
        gate: null,
        acquisition: { modality: '2d' },
      } as unknown as SimOutput;
      const pend: PendingMeasurement = { points: [] };
      // 42 px at 20 px/cm = 2.10 cm -> area = pi * (2.1/2)^2
      handleMeasurementToolClick({ x: 200, y: 100 }, 1, hud, pend, () => {});
      handleMeasurementToolClick({ x: 200, y: 142 }, 1, hud, pend, () => {});
      const lvot = useSimStore.getState().measurements.at(-1)!;
      assert.equal(lvot.measurementId, 'lvot-diameter');
      assert.ok(Math.abs(lvot.value - 2.1) < 1e-9);
      assert.ok(
        Math.abs((lvot.derived?.areaCm2 ?? 0) - circularArea(2.1)) < 1e-9,
        `expected areaCm2=${circularArea(2.1)}, got ${lvot.derived?.areaCm2}`,
      );
    } finally {
      useSimStore.setState(previous, true);
    }
  });

  it('wraps auto-traced beat envelopes (av-vti + av-vmax peakPt and mitral-vti) inside [strip.x, strip.x + strip.width)', async () => {
    const previous = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    const origReq = frameBus.request;
    try {
      useSimStore.getState().setMode('sandbox');
      useSimStore.getState().loadCase('aortic-stenosis-severe');
      useSimStore.getState().setModality('cw');
      if (!useSimStore.getState().frozen) useSimStore.getState().toggleFreeze();
      const st = useSimStore.getState();
      const spc = 2 / 400;
      const strip = {
        kind: 'spectral' as const,
        x: 12,
        y: 260,
        width: 400,
        height: 200,
        columns: 400,
        headColumn: 200,
        headTimeS: 10,
        secondsPerColumn: spc,
        topValue: 5.0,
        bottomValue: -5.0,
        acquisitionId: 15,
      };
      const hud = {
        frozen: true,
        frameId: 60,
        phase: 0.4,
        timeS: 10,
        beatIndex: 8,
        rrS: 0.85,
        sector: { width: 424, height: 260, apexX: 212, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
        strip,
        view: { bestViewId: 'a5c', score: 92, components: { gain: 0.9 } },
        gate: null,
        acquisition: { modality: 'cw', stripAcquisitionId: 15, caseId: st.caseId, sessionEpoch: st.sessionEpoch },
      } as unknown as SimOutput;
      useHudStore.getState().setHud(hud);

      // Envelope of length 80 starting at x0 = 360 on width = 400: wraps 40 px past right edge; peak at i = 60 (raw 420 -> wrapped 20 + strip.x = 32)
      const velocitiesMps = Array.from({ length: 80 }, (_, i) => (i === 60 ? -4.5 : -2.0));
      frameBus.request = async (req) => {
        if (req.kind === 'autoTraceBeat') {
          return {
            kind: 'autoTraceBeat',
            result: {
              ok: true,
              velocitiesMps,
              secondsPerColumn: spc,
              x0: 360,
              pixelsPerColumn: 1,
              beatIndex: 7,
              vtiCm: 92,
              vmaxMps: 4.5,
              meanGradientMmHg: 48,
              peakGradientMmHg: 81,
            },
          };
        }
        if (req.kind === 'autoMeasureStrip' && req.target === 'mitral-mean-gradient') {
          return {
            kind: 'autoMeasureStrip',
            result: {
              ok: true,
              target: 'mitral-mean-gradient',
              beatIndex: 7,
              rrS: 0.85,
              fillingTimeS: 0.4,
              meanGradientMmHg: 11.2,
              vtiCm: 64,
              x0: 360,
              pixelsPerColumn: 1,
              velocitiesMps,
            },
          };
        }
        return null;
      };

      const avRes = await runAutoSpectralVti('av-vti');
      assert.equal(avRes.ok, true);
      const avVti = useSimStore.getState().measurements.find((m) => m.measurementId === 'av-vti')!;
      const avVmax = useSimStore.getState().measurements.find((m) => m.measurementId === 'av-vmax')!;
      assert.equal(avVti.geometry.length, 80);
      assert.ok(
        avVti.geometry.every((p) => p.x >= strip.x && p.x < strip.x + strip.width),
        'every wrapped av-vti vertex must lie inside [strip.x, strip.x + strip.width)',
      );
      assert.equal(avVti.geometry[0]!.x, 372);
      assert.equal(avVti.geometry[40]!.x, 12);
      assert.equal(avVti.geometry[60]!.x, 32);
      assert.equal(avVmax.geometry[0]!.x, 32, 'av-vmax peakPt must wrap inside strip bounds');
      assert.ok(
        reprojectStripGeometry(avVmax.geometry, strip, strip) !== null,
        'wrapped av-vmax peakPt must survive reprojectStripGeometry',
      );

      const mvRes = await runAutoStripMeasure('mitral-mean-gradient');
      assert.equal(mvRes.ok, true);
      const mvVti = useSimStore.getState().measurements.find((m) => m.measurementId === 'mitral-vti')!;
      assert.equal(mvVti.geometry.length, 80);
      assert.ok(
        mvVti.geometry.every((p) => p.x >= strip.x && p.x < strip.x + strip.width),
        'every wrapped mitral-vti vertex must lie inside [strip.x, strip.x + strip.width)',
      );
      assert.equal(mvVti.geometry[0]!.x, 372);
      assert.equal(mvVti.geometry[40]!.x, 12);
      assert.equal(mvVti.geometry[79]!.x, 51);
      assert.ok(
        reprojectStripGeometry(mvVti.geometry, strip, strip) !== null,
        'wrapped mitral-vti geometry must survive reprojectStripGeometry',
      );
    } finally {
      frameBus.request = origReq;
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(previous, true);
    }
  });
});

describe('Display measurement tools math', () => {
  it('computes 2D caliper linear distance and M-mode TAPSE excursion in cm', () => {
    // 3-4-5 triangle at 25 px/cm => 50 px = 2.0 cm
    const dist = computeLinearCm({ x: 100, y: 120 }, { x: 130, y: 160 }, 25);
    assert.ok(Math.abs(dist - 2.0) < 1e-9);

    // M-mode strip 0..16 cm across 160 px => 22 px vertical excursion = 2.2 cm
    const tapse = computeMModeExcursionCm(
      { x: 50, y: 400 },
      { x: 90, y: 378 },
      { height: 160, topValue: 0, bottomValue: 16 },
    );
    assert.ok(Math.abs(tapse - 2.2) < 1e-9);
  });

  it('reads the colour M-mode Vp as depth over time between two strip points, in either order', () => {
    const strip = { height: 160, topValue: 0, bottomValue: 16, secondsPerColumn: 0.005 };
    // 40 px = 4 cm in depth over 12 columns = 60 ms => 66.7 cm/s
    const vp = computeMModeSlopeCmps({ x: 100, y: 420 }, { x: 112, y: 380 }, strip);
    assert.ok(vp !== null && Math.abs(vp - 200 / 3) < 1e-9, `got ${vp}`);
    assert.equal(computeMModeSlopeCmps({ x: 112, y: 380 }, { x: 100, y: 420 }, strip), vp);
    // a slow, impaired-relaxation front: 4 cm in 160 ms => 25 cm/s
    const slow = computeMModeSlopeCmps({ x: 100, y: 420 }, { x: 132, y: 380 }, strip);
    assert.ok(slow !== null && Math.abs(slow - 25) < 1e-9);
    assert.equal(computeMModeSlopeCmps({ x: 100, y: 420 }, { x: 100, y: 380 }, strip), null);
  });

  it('extrapolates mitral deceleration time to the zero baseline and rejects invalid slopes', () => {
    const strip = {
      y: 300,
      height: 200,
      topValue: 1.5,
      bottomValue: -0.5,
      secondsPerColumn: 0.005, // 5 ms/px
    };
    // Baseline (0 m/s) sits at y = 300 + (1.5 / 2.0) * 200 = 450
    // Peak 1.0 m/s sits at y = 300 + (0.5 / 2.0) * 200 = 350
    // Mid-slope 0.5 m/s sits at y = 300 + (1.0 / 2.0) * 200 = 400
    assert.ok(Math.abs(stripVelocityAtY(350, strip) - 1.0) < 1e-9);
    assert.ok(Math.abs(stripVelocityAtY(400, strip) - 0.5) < 1e-9);

    // Drop from 1.0 to 0.5 m/s over 20 px (100 ms) => full drop to 0 takes 200 ms at x = 140
    const dt = computeDecelerationTime({ x: 100, y: 350 }, { x: 120, y: 400 }, strip);
    assert.ok(dt !== null);
    assert.ok(Math.abs(dt.dtMs - 200) < 1e-6);
    assert.ok(Math.abs(dt.peakMps - 1.0) < 1e-6);
    assert.ok(Math.abs(dt.intercept.x - 140) < 1e-6);
    assert.ok(Math.abs(dt.intercept.y - 450) < 1e-6);

    // Clicking earlier or higher velocity on second point returns null
    assert.equal(computeDecelerationTime({ x: 120, y: 350 }, { x: 100, y: 400 }, strip), null);
    assert.equal(computeDecelerationTime({ x: 100, y: 400 }, { x: 120, y: 350 }, strip), null);
  });

  it('times strip intervals from acquisition, so two points across the sweep marker read their true interval', () => {
    // a frozen 2 s sweep of 640 columns, the marker after column 400: columns right of it are the oldest
    const spc = 2 / 640;
    const sweep = { x: 0, width: 640, columns: 640, headColumn: 400, headTimeS: 10, secondsPerColumn: spc };
    const at = (col: number) => col + 0.5;
    // newest column 399 at the head time; column 400, just right of the marker, almost a whole sweep older
    assert.ok(Math.abs(stripTimeAtX(sweep, at(399))! - 10) < 1e-9);
    assert.ok(Math.abs(stripTimeAtX(sweep, at(400))! - (10 - 639 * spc)) < 1e-9);
    // the time wraps on the marker itself: the right half of the newest column is still the newest instant
    assert.ok(Math.abs(stripTimeAtX(sweep, 399.9)! - (10 + 0.4 * spc)) < 1e-9, `${stripTimeAtX(sweep, 399.9)}`);
    assert.ok(Math.abs(stripDeltaS({ x: 250 }, { x: 399.9 }, sweep) - 149.9 * spc) < 1e-9, 'an interval ending by the marker');
    // so the columns acquired after a move reach the marker: none of the newest column is taken for a pre-move one
    const moved = { ...sweep, y: 0, height: 100, topValue: 0, bottomValue: 16, kind: 'm-mode' as const,
      positionSinceS: 10 - 99.5 * spc } as unknown as SimOutput['strip'];
    // the move at column 300's left edge
    assert.equal(stripColumnBeforeMove(moved, 399.9), false);
    assert.equal(stripColumnBeforeMove(moved, 300.1), false);
    assert.equal(stripColumnBeforeMove(moved, 299.9), true);
    assert.equal(stripColumnBeforeMove(moved, 400.2), true, 'just right of the marker: the oldest column');
    // a beat at column 605 (older) and the next at column 262 (newer): 297 columns apart in time, not 343 on screen
    const trueS = (640 - 605 + 262) * spc;
    assert.ok(Math.abs(stripDeltaS({ x: at(605) }, { x: at(262) }, sweep) - trueS) < 1e-9);
    assert.ok(Math.abs(stripDeltaS({ x: at(262) }, { x: at(605) }, sweep) + trueS) < 1e-9, 'signed: the later point second');
    // on one side of the marker, pixels × seconds per column, as before
    assert.ok(Math.abs(stripDeltaS({ x: at(100) }, { x: at(262) }, sweep) - 162 * spc) < 1e-9);
    assert.ok(Math.abs(stripDeltaS({ x: at(605) }, { x: at(450) }, sweep) + 155 * spc) < 1e-9);
    // without a sweep (no column yet), the pixel distance
    assert.equal(stripDeltaS({ x: 10 }, { x: 30 }, { secondsPerColumn: spc }), 20 * spc);

    // the M-mode slope reads the same interval
    const mm = { ...sweep, y: 0, height: 160, topValue: 0, bottomValue: 16 };
    const vp = computeMModeSlopeCmps({ x: at(630), y: 40 }, { x: at(10), y: 80 }, mm);
    assert.ok(vp !== null && Math.abs(vp - 4 / (20 * spc)) < 1e-6, `Vp ${vp}`);

    // a deceleration time with the peak right of the marker and the slope end left of it: 1.0 → 0.5 m/s over 8 columns
    const pw = { ...sweep, y: 300, height: 200, topValue: 1.5, bottomValue: -0.5 };
    const dt = computeDecelerationTime({ x: at(636), y: 350 }, { x: at(4), y: 400 }, pw);
    assert.ok(dt !== null, 'the slope end is later, though left of the peak on screen');
    assert.ok(Math.abs(dt.dtMs - 16 * spc * 1000) < 1e-6, `DT ${dt.dtMs}`);
    assert.ok(Math.abs(dt.intercept.x - at(12)) < 1e-6, 'the intercept placed by time past the slope end');
    // the same slope on one side of the marker reads as before
    const side = computeDecelerationTime({ x: at(100), y: 350 }, { x: at(108), y: 400 }, pw)!;
    assert.ok(Math.abs(side.dtMs - dt.dtMs) < 1e-6 && Math.abs(side.intercept.x - at(116)) < 1e-6);
  });

  it('resamples unsorted manual VTI clicks into a triangular spectral envelope with exact VTI', () => {
    const strip = {
      y: 300,
      height: 200,
      topValue: 2.0,
      bottomValue: -2.0,
    };
    // y=400 => 0 m/s, y=350 => +1.0 m/s; triangle base 40 px (0.20 s at 5 ms/px), height 1.0 m/s
    // Theoretical integral = 0.5 * 0.20 s * 1.0 m/s = 0.10 m = 10.0 cm
    const { sorted, velocitiesMps } = resampleManualVti(
      [
        { x: 120, y: 350 },
        { x: 140, y: 400 },
        { x: 100, y: 400 },
      ],
      strip,
    );
    assert.deepEqual(
      sorted.map((p) => p.x),
      [100, 120, 140],
    );
    assert.equal(velocitiesMps.length, 41);
    const summary = summarizeEnvelope(velocitiesMps, 0.005);
    assert.ok(Math.abs(summary.vtiCm - 10.0) < 0.3, `Expected ~10 cm VTI, got ${summary.vtiCm}`);
    assert.ok(Math.abs(summary.vmaxMps - 1.0) < 1e-6);
  });

  it('integrates sub-pixel manual VTI polygons analytically and satisfies ASE cm/s vs ms scaling', () => {
    // ASE frequency-to-velocity round trip: 100 cm/s at 2.5 MHz, c = 1540 m/s
    const f0Hz = 2.5e6;
    const fdHz = dopplerShiftHz(f0Hz, 1.0, 1, 1540);
    assert.ok(Math.abs(dopplerVelocityFromShiftHz(fdHz, f0Hz, 1, 1540) - 1.0) < 1e-12);
    assert.equal(aseSweepDurationS(25), 4.0);
    assert.equal(aseSweepDurationS(50), 2.0);
    assert.equal(aseSweepDurationS(100), 1.0);

    // Clinical unit identity: ∫ v(cm/s)·dt(ms)/1000 === ∫ v(m/s)·dt(s)·100
    const vMps = [0, 0.5, 1.0, 0.5, 0];
    const vCmps = vMps.map((v) => v * 100);
    assert.ok(Math.abs(vtiFromCmpsAndMs(vCmps, 50) - vtiFromEnvelope(vMps, 0.05)) < 1e-12);

    // Non-integer x coordinates across 25 / 50 / 100 mm/s sweep speeds yield identical exact 15.0 cm VTI
    // Triangle of duration 300 ms and peak 100 cm/s => VTI = 0.5 * 100 * 300 / 1000 = 15.0 cm
    // Mean gradient of linear triangle from 0 to 1.0 m/s = (1/3) * 4 * 1^2 = 1.3333 mmHg
    for (const sweep of [25, 50, 100]) {
      const stripWidthPx = 400;
      const spc = aseSweepDurationS(sweep) / stripWidthPx;
      const dxPx = 0.3 / spc; // exact 300 ms span in fractional pixels
      const x0 = 50.37;
      const strip = {
        y: 200,
        height: 200,
        topValue: 1.0,
        bottomValue: -1.0,
        secondsPerColumn: spc,
      };
      // y=300 => 0 cm/s, y=200 => +100 cm/s
      const { summary } = summarizeManualVti(
        [
          { x: x0, y: 300 },
          { x: x0 + dxPx * 0.4, y: 200 },
          { x: x0 + dxPx, y: 300 },
        ],
        strip,
      );
      assert.ok(
        Math.abs(summary.vtiCm - 15.0) < 1e-9,
        `Expected exact 15.0 cm VTI at ${sweep} mm/s, got ${summary.vtiCm}`,
      );
      assert.ok(Math.abs(summary.vmaxMps - 1.0) < 1e-9);
      assert.ok(Math.abs(summary.meanGradientMmHg - 4 / 3) < 1e-9);
      // A quiet interval as long as the triangular wave halves its pressure averaged over filling.
      const waveAndDiastasis = [
        { x: x0, y: 300 }, { x: x0 + dxPx / 2, y: 200 },
        { x: x0 + dxPx, y: 300 }, { x: x0 + 2 * dxPx, y: 300 },
      ];
      assert.ok(Math.abs(summarizeManualVti(waveAndDiastasis, strip, true).summary.meanGradientMmHg - 2 / 3) < 1e-9);
      assert.ok(Math.abs(summarizeManualVti(waveAndDiastasis, strip).summary.meanGradientMmHg - 4 / 3) < 1e-9);
    }
  });

  it('orders and integrates manual VTI vertices by acquisition time when a beat crosses the sweep wrap', () => {
    // 640-column 2 s sweep, sweep marker after column 400: column 630 -> 638 -> wrap -> 6 -> 20 spans 30 columns
    const spc = 2 / 640;
    const sweepStrip = {
      x: 0,
      y: 200,
      width: 640,
      height: 200,
      columns: 640,
      headColumn: 400,
      headTimeS: 10,
      secondsPerColumn: spc,
      topValue: 1.0,
      bottomValue: -1.0,
    };
    // y=300 => 0 m/s, y=200 => +1.0 m/s; scrambled click order across the right/left sweep wrap
    const wrappedPts = [
      { x: 6.5, y: 200 },   // 3rd chronologically (+16 cols from start)
      { x: 630.5, y: 300 }, // 1st chronologically (start)
      { x: 20.5, y: 300 },  // 4th chronologically (+30 cols from start)
      { x: 638.5, y: 250 }, // 2nd chronologically (+8 cols from start, +0.5 m/s)
    ];
    const contiguousPts = [
      { x: 100.5, y: 300 },
      { x: 108.5, y: 250 },
      { x: 116.5, y: 200 },
      { x: 130.5, y: 300 },
    ];
    const wrapped = summarizeManualVti(wrappedPts, sweepStrip);
    const contiguous = summarizeManualVti(contiguousPts, sweepStrip);

    assert.deepEqual(
      wrapped.sorted.map((p) => p.x),
      [630.5, 638.5, 6.5, 20.5],
      'vertices must sort in chronological acquisition order across the wrap edge',
    );
    assert.ok(Math.abs(wrapped.summary.vtiCm - contiguous.summary.vtiCm) < 1e-9, `VTI ${wrapped.summary.vtiCm} vs ${contiguous.summary.vtiCm}`);
    assert.ok(Math.abs(wrapped.summary.vmaxMps - 1.0) < 1e-9);
    assert.ok(Math.abs(wrapped.summary.meanGradientMmHg - contiguous.summary.meanGradientMmHg) < 1e-9);
    assert.ok(Math.abs(wrapped.summary.peakGradientMmHg - 4.0) < 1e-9);
  });

  it('computes ASE baseline-anchored velocity ticks in cm/s (PW/TDI) and m/s (CW)', () => {
    // Symmetric PW ±100 cm/s => +100 cm/s, 50, 0, -50, -100 with 0 dead-on frac 0.5
    const pwSym = computeSpectralTicks(1.0, -1.0, true);
    assert.deepEqual(
      pwSym.map((t) => t.label),
      ['100 cm/s', '50', '0', '-50', '-100'],
    );
    const zeroSym = pwSym.find((t) => Math.abs(t.valueMps) < 1e-6);
    assert.ok(zeroSym && Math.abs(zeroSym.frac - 0.5) < 1e-9);

    // Shifted PW baseline (+140 to -60 cm/s) => 0 stays locked exactly at frac = 1.4 / 2.0 = 0.7
    const pwShifted = computeSpectralTicks(1.4, -0.6, true);
    const zeroShifted = pwShifted.find((t) => Math.abs(t.valueMps) < 1e-6);
    assert.ok(zeroShifted && Math.abs(zeroShifted.frac - 0.7) < 1e-9);
    assert.ok(pwShifted[0]!.label.endsWith(' cm/s'));

    // Depth-limited PW Nyquist (±86 cm/s) => clean 40 cm/s or 50 cm/s ticks anchored at 0
    const pwDepth = computeSpectralTicks(0.86, -0.86, true);
    assert.ok(pwDepth.some((t) => Math.abs(t.valueMps) < 1e-6));
    assert.ok(pwDepth.length >= 3 && pwDepth.length <= 7);

    // CW ±6.0 m/s => clean 2 m/s steps in m/s anchored at 0
    const cw = computeSpectralTicks(6.0, -6.0, false);
    assert.deepEqual(
      cw.map((t) => t.label),
      ['6 m/s', '4', '2', '0', '-2', '-4', '-6'],
    );

    // CW ±0.8 m/s => 0.25 m/s steps labelled exactly, not rounded to 0.3 / 0.8
    assert.deepEqual(
      computeSpectralTicks(0.8, -0.8, false).map((t) => t.label),
      ['0.75 m/s', '0.5', '0.25', '0', '-0.25', '-0.5', '-0.75'],
    );
    // Every CW tick label reads its own grid value, whatever the scale and baseline
    for (let s = 0.3; s <= 7.0001; s += 0.05) {
      for (const shift of [0, 0.3, -0.45]) {
        for (const t of computeSpectralTicks(s + shift * s, -s + shift * s, false)) {
          assert.equal(parseFloat(t.label), Number(t.valueMps.toFixed(2)), `${s} ${shift} ${t.label}`);
        }
      }
    }
  });
});
