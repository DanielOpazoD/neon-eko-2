import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { mvaFromPht } from '@/clinical/formulas';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { Structure } from '@/simulator/anatomy/tissue';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { evaluateCapture, specFor } from '@/app/measurementCapture';
import {
  clampEditPoint,
  editableVertexCount,
  hitTestMeasurementVertex,
  recomputeEditedMeasurement,
} from './measurementEdit';
import { stripColumnBeforeMove } from './measurementGeometry';

function makeHud(overrides: Partial<SimOutput> = {}): SimOutput {
  return {
    width: 480,
    height: 380,
    rgba: new ArrayBuffer(0),
    frameId: 42,
    phase: 0,
    timeS: 2.0,
    rrS: 0.85,
    beatIndex: 2,
    frozen: true,
    cineOffset: 0,
    cineLength: 60,
    cineLoop: null,
    cineWindow: { startS: 0, endS: 2.0, frameS: 2.0 },
    polar: {
      lines: 64,
      samples: 64,
      depthCm: 16,
      sectorRad: 1.4,
    },
    sector: {
      x: 0,
      y: 0,
      apexX: 240,
      apexY: 16,
      pxPerCm: 20,
      depthCm: 16,
      sectorRad: 1.4,
      width: 480,
      height: 360,
      invertLR: false,
    },
    strip: {
      kind: null,
      x: 0,
      y: 200,
      width: 480,
      height: 180,
      topValue: 1.0,
      bottomValue: -1.0,
      secondsPerColumn: 0.005,
      columns: 480,
      headColumn: 200,
      headTimeS: 2.0,
      acquisitionId: 7,
    },
    ecg: new Float64Array(0),
    ecgHead: 0,
    heartRateBpm: 70,
    simulatedFps: 50,
    cadenceHz: 30,
    spectrumColumn: null,
    spectralRange: { vMin: -1, vMax: 1 },
    cineFramePhase: 0,
    colorFps: 0,
    probeBeam: {
      origin: [0, 0, 0],
      forward: [0, 0, 1],
      lateral: [1, 0, 0],
      normal: [0, 1, 0],
    },
    structure: new Uint8Array(64 * 64),
    segment: new Uint8Array(0),
    gate: null,
    view: null,
    stats: {},
    ...overrides,
  };
}

function makeMeasurement(partial: Partial<Measurement>): Measurement {
  return {
    id: 'm1',
    kind: 'linear',
    measurementId: null,
    technique: null,
    label: 'Distancia',
    value: 4.0,
    units: 'cm',
    modality: '2d',
    sourceViewId: 'plax',
    viewScore: 95,
    frameId: 42,
    phase: 0,
    timeS: 2.0,
    geometry: [
      { x: 200, y: 120 },
      { x: 280, y: 120 },
    ],
    captureSector: makeHud().sector,
    imageQualityScore: 90,
    userAssisted: false,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
    ...partial,
  };
}

const OPTS = {
  phaseMarks: null,
  lvLengthCm: 8.5,
  color: { scaleMps: 0.68, baselineShiftMps: 0 },
};

describe('direct drag-to-edit on frozen measurements', () => {
  it('hit-tests editable caliper handles on frozen frames and skips live frames or dense auto-contours', () => {
    const hud = makeHud();
    const caliper = makeMeasurement({});
    const autoContour = makeMeasurement({
      id: 'auto-vol',
      kind: 'volume',
      geometry: Array.from({ length: 40 }, (_, i) => ({ x: 200 + i, y: 120 })),
    });

    assert.equal(editableVertexCount(caliper), 2);
    assert.equal(editableVertexCount(autoContour), 0);

    // Hit endpoint 1 within radius
    const hit = hitTestMeasurementVertex({ x: 284, y: 123 }, [caliper, autoContour], hud, '2d');
    assert.ok(hit);
    assert.equal(hit.measurementId, 'm1');
    assert.equal(hit.vertexIndex, 1);
    assert.equal(hit.space, 'sector');

    // Miss outside radius
    assert.equal(hitTestMeasurementVertex({ x: 240, y: 120 }, [caliper], hud, '2d'), null);

    // Disabled when image is live (not frozen)
    assert.equal(
      hitTestMeasurementVertex({ x: 280, y: 120 }, [caliper], makeHud({ frozen: false }), '2d'),
      null,
    );
  });

  it('keeps a manual mitral VTI editable when rhythm is recorded for its mean gradient', () => {
    const trace = makeMeasurement({ kind: 'vti', measurementId: 'mitral-vti', modality: 'cw',
      mitralCwRhythm: 'sinus', rrS: 0.8, userAssisted: false });
    assert.equal(editableVertexCount(trace), 2);
    assert.equal(editableVertexCount({ ...trace, userAssisted: true }), 0);
  });

  it('recomputes 2D caliper distance live when dragging an endpoint', () => {
    const hud = makeHud();
    const caliper = makeMeasurement({
      geometry: [
        { x: 200, y: 120 },
        { x: 280, y: 120 },
      ],
      value: 4.0,
    });

    // Drag point 1 by +20 px -> 100 px / 20 pxPerCm = 5.0 cm
    const edited = recomputeEditedMeasurement(caliper, 1, { x: 300, y: 120 }, hud, OPTS);
    assert.ok(edited);
    assert.equal(edited.vertexIndex, 1);
    assert.ok(Math.abs((edited.patch.value ?? 0) - 5.0) < 1e-6);
    assert.deepEqual(edited.patch.geometry, [
      { x: 200, y: 120 },
      { x: 300, y: 120 },
    ]);
  });

  it('recomputes LVOT area and marks a manually repositioned automatic diameter as a single-plane reading', () => {
    const hud = makeHud();
    const traced = makeMeasurement({measurementId:'lvot-diameter', lvotDiameterPlane:'compared', derived:{areaCm2:12}});
    const edit = recomputeEditedMeasurement(traced, 1, {x:240, y:120}, hud, OPTS);
    assert.equal(edit?.patch.value, 2);
    assert.equal(edit?.patch.derived?.areaCm2, Math.PI);
    assert.equal(edit?.patch.lvotDiameterPlane, 'single');
  });

  it('recomputes spectral velocity & Bernoulli gradient, M-mode TAPSE, and deceleration slope live', () => {
    // Spectral velocity peak
    const specHud = makeHud({
      strip: {
        kind: 'spectral',
        x: 0,
        y: 200,
        width: 480,
        height: 180,
        topValue: 2.0,
        bottomValue: -2.0,
        secondsPerColumn: 0.005,
        columns: 480,
        headColumn: 200,
        headTimeS: 2.0,
        acquisitionId: 7,
      },
    });
    const velMs = makeMeasurement({
      id: 'v1',
      kind: 'velocity',
      modality: 'cw',
      units: 'm/s',
      value: 1.0,
      captureSector: undefined,
      captureStrip: specHud.strip,
      geometry: [{ x: 150, y: 245 }], // y=245 -> v = +1.0 m/s
    });
    // Drag to y=200 (topValue = +2.0 m/s -> ΔP = 16 mmHg)
    const velEdit = recomputeEditedMeasurement(velMs, 0, { x: 160, y: 200 }, specHud, OPTS);
    assert.ok(velEdit);
    assert.ok(Math.abs((velEdit.patch.value ?? 0) - 2.0) < 1e-6);
    assert.ok(Math.abs((velEdit.patch.derived?.gradientMmHg ?? 0) - 16.0) < 1e-6);

    // A verified peak represents a jet and specific beats. Moving the point alone cannot re-survey them.
    const tr = makeMeasurement({ ...velMs, measurementId: 'tr-vmax',
      trComparison: { window: 'apical', beats: [{ beatIndex: 7, speedMps: 1 }], windows: { apical: 1, parasternal: null } } });
    const subaortic = makeMeasurement({ ...velMs, measurementId: 'lvot-peak-velocity',
      derived: { peakEjectionFraction: 0.86, peakGradientMmHg: 4 } });
    for (const verified of [tr, subaortic]) {
      assert.equal(editableVertexCount(verified), 0);
      assert.equal(hitTestMeasurementVertex(verified.geometry[0]!, [verified], specHud, 'cw'), null);
      assert.equal(recomputeEditedMeasurement(verified, 0, { x: 160, y: 200 }, specHud, OPTS), null);
    }
    for (const id of ['tr-vmax', 'lvot-peak-velocity']) {
      const manual = makeMeasurement({ ...velMs, measurementId: id });
      assert.equal(recomputeEditedMeasurement(manual, 0, { x: 160, y: 200 }, specHud, OPTS)?.patch.value, 2);
    }

    // Spectral deceleration slope (3-point: only vertices 0 & 1 editable, intercept recomputed)
    const slopeMs = makeMeasurement({
      id: 's1',
      kind: 'time',
      modality: 'pw',
      units: 'ms',
      value: 200,
      captureSector: undefined,
      captureStrip: specHud.strip,
      geometry: [
        { x: 100, y: 245 }, // v = 1.0 m/s
        { x: 120, y: 267.5 }, // v = 0.5 m/s -> 20 cols * 2 = 40 cols * 5ms = 200 ms
        { x: 140, y: 290 }, // baseline intercept
      ],
    });
    assert.equal(editableVertexCount(slopeMs), 2);
    // Drag slope point right to x=130 -> 30 cols half-drop -> 60 cols * 5 ms = 300 ms
    const slopeEdit = recomputeEditedMeasurement(slopeMs, 1, { x: 130, y: 267.5 }, specHud, OPTS);
    assert.ok(slopeEdit);
    assert.ok(Math.abs((slopeEdit.patch.value ?? 0) - 300) < 1e-4);
    assert.equal(slopeEdit.patch.geometry?.length, 3);
    assert.ok(Math.abs(slopeEdit.patch.geometry![2]!.x - 160) < 1e-4);

    // Invalid drag (slope point above peak) returns null cleanly
    assert.equal(recomputeEditedMeasurement(slopeMs, 1, { x: 130, y: 210 }, specHud, OPTS), null);

    // M-mode TAPSE excursion
    const mmHud = makeHud({
      strip: {
        ...specHud.strip,
        kind: 'm-mode',
        topValue: 0,
        bottomValue: 18,
      },
    });
    const tapseMs = makeMeasurement({
      id: 't1',
      kind: 'linear',
      modality: 'm-mode',
      units: 'cm',
      value: 1.8,
      captureSector: undefined,
      captureStrip: mmHud.strip,
      geometry: [
        { x: 120, y: 280 },
        { x: 140, y: 298 },
      ],
    });
    const tapseEdit = recomputeEditedMeasurement(tapseMs, 1, { x: 140, y: 304 }, mmHud, OPTS);
    assert.ok(tapseEdit);
    // |304 - 280| / 180 * 18 = 2.4 cm
    assert.ok(Math.abs((tapseEdit.patch.value ?? 0) - 2.4) < 1e-6);

    // Colour M-mode Vp keeps its slope, not the vertical excursion
    const cmmHud = makeHud({ strip: { ...mmHud.strip } });
    const vpMs = makeMeasurement({
      id: 'vp1',
      kind: 'velocity',
      measurementId: 'cmm-vp',
      modality: 'cmm',
      units: 'cm/s',
      value: 33.3,
      captureSector: undefined,
      captureStrip: cmmHud.strip,
      geometry: [
        { x: 120, y: 290 },
        { x: 132, y: 270 },
      ],
    });
    assert.equal(editableVertexCount(vpMs), 2);
    const vpEdit = recomputeEditedMeasurement(vpMs, 1, { x: 144, y: 250 }, cmmHud, OPTS);
    assert.ok(vpEdit);
    // 40 px = 4 cm over 24 columns = 120 ms => 33.3 cm/s
    assert.ok(Math.abs((vpEdit.patch.value ?? 0) - 100 / 3) < 1e-6, `got ${vpEdit.patch.value}`);
    assert.equal(recomputeEditedMeasurement(vpMs, 1, { x: 120, y: 250 }, cmmHud, OPTS), null);
  });

  it('re-judges the Nyquist-edge aliasing warn when a PW velocity or VTI point is dragged off or onto the edge', () => {
    // PW strip +1.25..-0.75 m/s over 200 px: y=200 is the top edge, y=290 is +0.8 m/s
    const strip = { ...makeHud().strip, kind: 'spectral' as const, aliasing: true, height: 200, topValue: 1.25, bottomValue: -0.75 };
    const hud = makeHud({ strip });
    const aliasing = (t: Measurement['technique']) => t?.findings.some((f) => f.code === 'aliasing');
    const atEdge = [{ x: 150, y: 200 }];
    const velMs = makeMeasurement({ id: 'e1', kind: 'velocity', measurementId: 'mitral-e', modality: 'pw', units: 'm/s',
      value: 1.25, captureSector: undefined, captureStrip: strip, geometry: atEdge,
      technique: evaluateCapture(specFor('mitral-e'), hud, 'pw', null, { stripPoints: atEdge }) });
    assert.equal(aliasing(velMs.technique), true);
    const down = recomputeEditedMeasurement(velMs, 0, { x: 150, y: 290 }, hud, OPTS)!;
    assert.equal(aliasing(down.patch.technique), false);
    assert.ok(down.patch.technique!.score > velMs.technique!.score);
    const back = recomputeEditedMeasurement({ ...velMs, ...down.patch }, 0, { x: 150, y: 200 }, hud, OPTS)!;
    assert.equal(aliasing(back.patch.technique), true);

    const trace = [{ x: 100, y: 330 }, { x: 140, y: 201 }, { x: 180, y: 330 }];
    const vtiMs = makeMeasurement({ id: 'l1', kind: 'vti', measurementId: 'lvot-vti', modality: 'pw', units: 'cm',
      captureSector: undefined, captureStrip: strip, geometry: trace,
      technique: evaluateCapture(specFor('lvot-vti'), hud, 'pw', null, { stripPoints: trace }) });
    assert.equal(aliasing(vtiMs.technique), true);
    const lowered = recomputeEditedMeasurement(vtiMs, 1, { x: 140, y: 260 }, hud, OPTS)!;
    assert.equal(aliasing(lowered.patch.technique), false);
  });

  it('recomputes a manual VTI polyline accurately when dragging vertices across the sweep wrap', () => {
    // 480-column strip, headColumn=200: columns 460..479 are immediately before columns 0..20 in acquisition time
    const strip = {
      ...makeHud().strip,
      kind: 'spectral' as const,
      x: 0,
      y: 200,
      width: 480,
      height: 200,
      columns: 480,
      headColumn: 200,
      headTimeS: 2.0,
      secondsPerColumn: 0.005, // 5 ms/col
      topValue: 1.0,
      bottomValue: -1.0,
    };
    const hud = makeHud({ strip });
    // Triangle spanning 40 cols (200 ms): x=470 (0 m/s) -> x=10 (peak, +1.0 m/s at y=200) -> x=30 (0 m/s)
    // Exact VTI = 0.5 * 1.0 m/s * 0.20 s * 100 = 10.0 cm
    const vtiMs = makeMeasurement({
      id: 'vti-wrap',
      kind: 'vti',
      measurementId: 'lvot-vti',
      modality: 'pw',
      units: 'cm',
      value: 10.0,
      captureSector: undefined,
      captureStrip: strip,
      geometry: [
        { x: 470, y: 300 },
        { x: 10, y: 200 },
        { x: 30, y: 300 },
      ],
    });
    // Drag end vertex from x=30 to x=50 => total span 60 cols (300 ms), VTI = 0.5 * 1.0 * 0.30 * 100 = 15.0 cm
    const edited = recomputeEditedMeasurement(vtiMs, 2, { x: 50, y: 300 }, hud, OPTS)!;
    assert.ok(edited);
    assert.equal(edited.vertexIndex, 2);
    assert.deepEqual(
      edited.patch.geometry?.map((p) => p.x),
      [470, 10, 50],
    );
    assert.ok(Math.abs((edited.patch.value ?? 0) - 15.0) < 1e-6, `Expected 15.0 cm, got ${edited.patch.value}`);
    assert.ok(Math.abs((edited.patch.derived?.meanGradientMmHg ?? 0) - 4 / 3) < 1e-6);
  });

  it('keeps M-mode calipers vertical and re-grades phase on drag, while keeping TAPSE/MAPSE multi-column', () => {
    const phaseMarks = {
      endSystole: 0.36,
      ejectionStart: 0.06,
      ejectionEnd: 0.36,
      mitralOpen: 0.44,
      eEnd: 0.72,
      aStart: 0.78,
      aPeak: 0.88,
      aEnd: 0.96,
      hasAWave: true,
    };
    const mmStrip = {
      ...makeHud().strip,
      kind: 'm-mode' as const,
      topValue: 0,
      bottomValue: 18,
      columns: 480,
      width: 480,
      headColumn: 200,
      headTimeS: 2.0,
      secondsPerColumn: 0.005,
    };
    const mmHud = makeHud({
      phase: 0,
      timeS: 2.0,
      rrS: 0.85,
      strip: mmStrip,
      view: {
        bestViewId: 'plax',
        score: 95,
        components: { plane: 1, landmarks: 1, geometry: 1, centering: 1, depth: 1, gain: 0.9, artifacts: 1 },
        hints: [],
      } as unknown as SimOutput['view'],
      gate: {
        thetaRad: 0,
        depthCm: 8,
        structure: Structure.LvCavity,
        tissue: 0,
        flowPresent: false,
        flowAngleDeg: null,
        lineStructures: [Structure.LvCavity],
      },
      acquisition: {
        modality: 'm-mode',
        phaseMarks,
      } as unknown as SimOutput['acquisition'],
    });
    const phaseLevel = (t: Measurement['technique']) => t?.findings.find((f) => f.code === 'phase')?.level;

    // 1. lv-edd placed off-ED (x=130 -> age=0.35 s -> phase ~0.59, mid-diastole): wrong -> right on drag to x=199 (ED)
    const lvEdd = makeMeasurement({
      id: 'mm-lvedd',
      kind: 'linear',
      measurementId: 'lv-edd',
      label: specFor('lv-edd')!.label,
      modality: 'm-mode',
      units: 'cm',
      value: 4.0,
      captureSector: undefined,
      captureStrip: mmStrip,
      geometry: [
        { x: 130, y: 240 },
        { x: 130, y: 280 },
      ],
      technique: evaluateCapture(specFor('lv-edd'), mmHud, 'm-mode', phaseMarks, { phase: 0.59 }),
    });
    assert.equal(phaseLevel(lvEdd.technique), 'invalid');

    const movedToEd = recomputeEditedMeasurement(lvEdd, 1, { x: 199, y: 290 }, mmHud, {
      ...OPTS,
      phaseMarks,
    })!;
    assert.deepEqual(movedToEd.patch.geometry, [
      { x: 199, y: 240 },
      { x: 199, y: 290 },
    ]);
    assert.ok(Math.abs((movedToEd.patch.value ?? 0) - 5.0) < 1e-6);
    assert.equal(phaseLevel(movedToEd.patch.technique), 'ok');
    assert.ok(movedToEd.patch.technique!.score > lvEdd.technique!.score);

    // 2. right -> wrong on drag of vertex 0 back to x=130, also verifying fallback to hud.acquisition.phaseMarks when opts.phaseMarks is null
    const movedOffEd = recomputeEditedMeasurement(
      { ...lvEdd, ...movedToEd.patch },
      0,
      { x: 130, y: 240 },
      mmHud,
      { ...OPTS, phaseMarks: null },
    )!;
    assert.deepEqual(movedOffEd.patch.geometry, [
      { x: 130, y: 240 },
      { x: 130, y: 290 },
    ]);
    assert.equal(phaseLevel(movedOffEd.patch.technique), 'invalid');
    assert.ok(movedOffEd.patch.technique!.score < movedToEd.patch.technique!.score);

    // 3. ivc-diameter (phase='any', tool='caliper') stays strictly vertical on horizontal drag
    const ivcHud = {
      ...mmHud,
      view: { ...mmHud.view!, bestViewId: 'subcostal-ivc' },
      gate: { ...mmHud.gate!, lineStructures: [Structure.Ivc] },
    };
    const ivcMs = makeMeasurement({
      id: 'mm-ivc',
      kind: 'linear',
      measurementId: 'ivc-diameter',
      label: specFor('ivc-diameter')!.label,
      modality: 'm-mode',
      units: 'cm',
      value: 1.8,
      captureSector: undefined,
      captureStrip: mmStrip,
      geometry: [
        { x: 150, y: 250 },
        { x: 150, y: 268 },
      ],
    });
    const ivcEdit = recomputeEditedMeasurement(ivcMs, 1, { x: 185, y: 270 }, ivcHud, OPTS)!;
    assert.deepEqual(ivcEdit.patch.geometry, [
      { x: 185, y: 250 },
      { x: 185, y: 270 },
    ]);
    assert.ok(Math.abs((ivcEdit.patch.value ?? 0) - 2.0) < 1e-6);
    assert.ok(ivcEdit.patch.technique !== null && ivcEdit.patch.technique !== undefined);

    // 4. Free M-mode caliper ('Distancia (modo M)') stays strictly vertical without synthesizing technique
    const freeCal = makeMeasurement({
      id: 'mm-free',
      kind: 'linear',
      measurementId: null,
      label: 'Distancia (modo M)',
      modality: 'm-mode',
      units: 'cm',
      value: 2.0,
      captureSector: undefined,
      captureStrip: mmStrip,
      geometry: [
        { x: 140, y: 240 },
        { x: 140, y: 260 },
      ],
    });
    const freeEdit = recomputeEditedMeasurement(freeCal, 0, { x: 170, y: 235 }, mmHud, OPTS)!;
    assert.deepEqual(freeEdit.patch.geometry, [
      { x: 170, y: 235 },
      { x: 170, y: 260 },
    ]);
    assert.equal(freeEdit.patch.technique, undefined);

    // 5. TAPSE, MAPSE, and free M-mode excursions preserve independent x coordinates (multi-column)
    for (const [measurementId, label] of [
      ['tapse', 'TAPSE'],
      ['mapse', 'MAPSE (lateral)'],
      [null, 'Excursión (modo M)'],
    ] as const) {
      const excMs = makeMeasurement({
        id: `exc-${measurementId ?? 'free'}`,
        kind: 'linear',
        measurementId,
        label,
        modality: 'm-mode',
        units: 'cm',
        value: 2.0,
        captureSector: undefined,
        captureStrip: mmStrip,
        geometry: [
          { x: 120, y: 260 },
          { x: 150, y: 280 },
        ],
      });
      const excEdit = recomputeEditedMeasurement(excMs, 1, { x: 175, y: 285 }, mmHud, OPTS)!;
      assert.deepEqual(
        excEdit.patch.geometry,
        [
          { x: 120, y: 260 },
          { x: 175, y: 285 },
        ],
        `${label} must keep multi-column x coordinates`,
      );
      if (!measurementId) assert.equal(excEdit.patch.technique, undefined);
      else assert.ok(excEdit.patch.technique?.findings.some(f => f.code === 'phase' && f.level === 'invalid'));
    }
  });

  it('recomputes mr-pisa-radius aliasing velocity from effective frozen color settings and keeps acquisition color coherent', () => {
    const acquiredColor = { ...DEFAULT_COLOR, scaleMps: 0.68, baselineShiftMps: 0.28, invert: false };
    const liveColor = { ...acquiredColor, baselineShiftMps: 0.38, invert: false };
    const effectiveFrozenColor = resolveFrozenColorSettings(acquiredColor, liveColor);
    const acq = { modality: 'color', color: acquiredColor } as unknown as FrameAcquisition;
    const hud = makeHud({ acquisition: acq });
    const pisa = makeMeasurement({
      id: 'pisa-1',
      kind: 'linear',
      measurementId: 'mr-pisa-radius',
      label: specFor('mr-pisa-radius')!.label,
      modality: 'color',
      value: 0.8,
      geometry: [
        { x: 200, y: 120 },
        { x: 216, y: 120 },
      ],
      acquisition: acq,
      derived: { aliasingVelocityMps: 0.4 }, // stale v_a from before frozen baseline shift
    });

    const edited = recomputeEditedMeasurement(pisa, 1, { x: 220, y: 120 }, hud, {
      ...OPTS,
      color: effectiveFrozenColor,
    })!;
    assert.ok(edited);
    assert.ok(Math.abs((edited.patch.value ?? 0) - 1.0) < 1e-6);
    // Must recompute v_a = 0.68 - 0.38 = 0.30 m/s instead of retaining stale 0.40 m/s
    assert.ok(
      Math.abs((edited.patch.derived?.aliasingVelocityMps ?? 0) - 0.3) < 1e-6,
      `Expected v_a = 0.30, got ${edited.patch.derived?.aliasingVelocityMps}`,
    );
    assert.equal(edited.patch.acquisition?.color.baselineShiftMps, 0.38);
    assert.equal(edited.patch.acquisition?.color.scaleMps, 0.68);
  });

  it('updates mitral-pht mvaCm2 and strips stale meanGradientMmHg without touching ar-pht', () => {
    const strip = {
      ...makeHud().strip,
      kind: 'spectral' as const,
      topValue: 2.0,
      bottomValue: -2.0,
      secondsPerColumn: 0.005,
    };
    const hud = makeHud({ strip });

    // Mitral PHT: drag slope from DT 200ms (PHT 58ms) -> DT 400ms (PHT 116ms)
    const mitralPht = makeMeasurement({
      id: 'mp1',
      kind: 'time',
      measurementId: 'mitral-pht',
      modality: 'cw',
      units: 'ms',
      value: 58,
      captureSector: undefined,
      captureStrip: strip,
      geometry: [
        { x: 100, y: 245 }, // v = 1.0 m/s
        { x: 120, y: 267.5 }, // v = 0.5 m/s
        { x: 140, y: 290 },
      ],
      derived: { dtMs: 200, mvaCm2: mvaFromPht(58), meanGradientMmHg: 11.4 },
    });
    const editedMitral = recomputeEditedMeasurement(mitralPht, 1, { x: 140, y: 267.5 }, hud, OPTS)!;
    assert.ok(editedMitral);
    const expectedPht = 400 * 0.29;
    assert.ok(Math.abs((editedMitral.patch.value ?? 0) - expectedPht) < 1e-4);
    assert.ok(Math.abs((editedMitral.patch.derived?.mvaCm2 ?? 0) - mvaFromPht(expectedPht)) < 1e-6);
    assert.equal(editedMitral.patch.derived?.meanGradientMmHg, undefined);
    assert.equal('meanGradientMmHg' in (editedMitral.patch.derived ?? {}), false);

    // Drag back to PHT 58 ms. Keep the slope, but drop the previous valve area.
    const shortened = recomputeEditedMeasurement(
      { ...mitralPht, ...editedMitral.patch }, 1, { x: 120, y: 267.5 }, hud, OPTS,
    )!;
    assert.ok(Math.abs((shortened.patch.value ?? 0) - 58) < 1e-6);
    assert.ok(Math.abs((shortened.patch.derived?.dtMs ?? 0) - 200) < 1e-6);
    assert.equal('mvaCm2' in (shortened.patch.derived ?? {}), false);

    // AR PHT: must NOT attach mvaCm2
    const arPht = makeMeasurement({
      ...mitralPht,
      id: 'arp1',
      measurementId: 'ar-pht',
      derived: { dtMs: 200, peakMps: 1.0 },
    });
    const editedAr = recomputeEditedMeasurement(arPht, 1, { x: 140, y: 267.5 }, hud, OPTS)!;
    assert.ok(editedAr);
    assert.ok(Math.abs((editedAr.patch.value ?? 0) - 100) < 1e-4, 'AR pressure halves twice in 200 ms');
    assert.equal(editedAr.patch.derived?.mvaCm2, undefined);
    assert.equal('mvaCm2' in (editedAr.patch.derived ?? {}), false);
  });

  it('recomputes rvot-acceleration-time vmaxMps from edited vertices and clears stale vtiCm', () => {
    const strip = {
      ...makeHud().strip,
      kind: 'spectral' as const,
      y: 200,
      height: 200,
      topValue: 1.0,
      bottomValue: -1.0,
      secondsPerColumn: 0.005,
    };
    const hud = makeHud({ strip });
    const rvotAt = makeMeasurement({
      id: 'at1',
      kind: 'time',
      measurementId: 'rvot-acceleration-time',
      modality: 'pw',
      units: 'ms',
      value: 100,
      captureSector: undefined,
      captureStrip: strip,
      geometry: [
        { x: 100, y: 300 }, // 0 m/s
        { x: 120, y: 360 }, // -0.6 m/s
      ],
      derived: { vmaxMps: 0.6, vtiCm: 18.5 },
    });

    // Drag peak vertex to x=130 (150 ms) and y=390 (-0.9 m/s)
    const edited = recomputeEditedMeasurement(rvotAt, 1, { x: 130, y: 390 }, hud, OPTS)!;
    assert.ok(edited);
    assert.ok(Math.abs((edited.patch.value ?? 0) - 150) < 1e-4);
    assert.ok(Math.abs((edited.patch.derived?.vmaxMps ?? 0) - 0.9) < 1e-6);
    assert.equal(edited.patch.derived?.vtiCm, undefined);
    assert.equal('vtiCm' in (edited.patch.derived ?? {}), false);
  });

  it('recomputes beatIndex across strip branches and blocks dragging into pre-move strip columns', () => {
    // 480-column strip at 5 ms/col (2.4 s sweep), rrS = 0.80 s (160 cols/beat), headColumn=350, phase=0.5 (0.4s into beat 5)
    // Columns 270..350 -> beat 5; columns 110..269 -> beat 4; columns 0..109 -> beat 3.
    const spc = 0.005;
    const baseStrip = {
      kind: 'spectral' as const,
      x: 0,
      y: 200,
      width: 480,
      height: 200,
      topValue: 2.0,
      bottomValue: -2.0,
      secondsPerColumn: spc,
      columns: 480,
      headColumn: 350,
      headTimeS: 5.0,
      acquisitionId: 7,
    };
    const hud = makeHud({ phase: 0.5, timeS: 5.0, rrS: 0.8, beatIndex: 5, strip: baseStrip });

    // Spectral velocity dragged from beat 5 (x=320) to beat 4 (x=180)
    const vel = makeMeasurement({
      id: 'v-beat',
      kind: 'velocity',
      modality: 'pw',
      units: 'm/s',
      value: 1.0,
      beatIndex: 5,
      captureSector: undefined,
      captureStrip: baseStrip,
      geometry: [{ x: 320, y: 250 }],
    });
    const velEdit = recomputeEditedMeasurement(vel, 0, { x: 180, y: 250 }, hud, OPTS)!;
    assert.equal(velEdit.patch.beatIndex, 4);

    // Strip time dragged to beat 4
    const timeMs = makeMeasurement({
      id: 't-beat',
      kind: 'time',
      modality: 'pw',
      units: 'ms',
      value: 100,
      beatIndex: 5,
      captureSector: undefined,
      captureStrip: baseStrip,
      geometry: [
        { x: 300, y: 300 },
        { x: 320, y: 300 },
      ],
    });
    const timeEdit = recomputeEditedMeasurement(timeMs, 0, { x: 160, y: 300 }, hud, OPTS)!;
    assert.equal(timeEdit.patch.beatIndex, 4);

    // Manual VTI dragged into beat 4
    const vtiMs = makeMeasurement({
      id: 'vti-beat',
      kind: 'vti',
      modality: 'pw',
      units: 'cm',
      value: 10,
      beatIndex: 5,
      captureSector: undefined,
      captureStrip: baseStrip,
      geometry: [
        { x: 160, y: 300 },
        { x: 180, y: 250 },
        { x: 200, y: 300 },
      ],
    });
    const vtiEdit = recomputeEditedMeasurement(vtiMs, 1, { x: 185, y: 240 }, hud, OPTS)!;
    assert.equal(vtiEdit.patch.beatIndex, 4);

    // Non-wrapped strip with positionSinceS covering only columns 250..350 (100 cols)
    const movedStrip = { ...baseStrip, positionSinceS: 5.0 - 99.5 * spc };
    const movedHud = makeHud({ ...hud, strip: movedStrip });
    const clampedLeft = clampEditPoint({ x: 180, y: 250 }, 'strip', movedHud);
    assert.equal(stripColumnBeforeMove(movedStrip, clampedLeft.x), false, 'clamped left stays valid');
    assert.ok(Math.abs(clampedLeft.x - 250) < 0.05, `expected near x=250, got ${clampedLeft.x}`);

    const clampedRight = clampEditPoint({ x: 365, y: 250 }, 'strip', movedHud);
    assert.equal(stripColumnBeforeMove(movedStrip, clampedRight.x), false, 'clamped right stays valid');
    assert.ok(Math.abs(clampedRight.x - 350) < 0.05, `expected near head x=350, got ${clampedRight.x}`);

    // Dragging a velocity vertex into pre-move territory clamps safely inside valid region
    const velMoved = makeMeasurement({ ...vel, captureStrip: movedStrip, geometry: [{ x: 300, y: 250 }] });
    const safeEdit = recomputeEditedMeasurement(velMoved, 0, { x: 120, y: 250 }, movedHud, OPTS)!;
    assert.ok(safeEdit);
    assert.equal(stripColumnBeforeMove(movedStrip, safeEdit.patch.geometry![0]!.x), false);

    // Wrapped valid arc: headColumn=40, validCols=100 -> valid [0..40) U [420..480), invalid (40..420)
    const wrappedStrip = { ...baseStrip, headColumn: 40, positionSinceS: 5.0 - 99.5 * spc };
    const wrappedHud = makeHud({ ...hud, strip: wrappedStrip });
    const wrapNearSince = clampEditPoint({ x: 400, y: 250 }, 'strip', wrappedHud);
    assert.equal(stripColumnBeforeMove(wrappedStrip, wrapNearSince.x), false);
    assert.ok(Math.abs(wrapNearSince.x - 420) < 0.05, `expected near x=420, got ${wrapNearSince.x}`);
    const wrapNearHead = clampEditPoint({ x: 55, y: 250 }, 'strip', wrappedHud);
    assert.equal(stripColumnBeforeMove(wrappedStrip, wrapNearHead.x), false);
    assert.ok(Math.abs(wrapNearHead.x - 40) < 0.05, `expected near head x=40, got ${wrapNearHead.x}`);

    // Periodic wrap exact-edge regressions:
    // 1) headColumn === 0, validCols = 100 -> valid [380..480), invalid [0..380).
    // Dragging to p.x = 0 (or < 0) must NOT alias c = 0 onto headColumn and stay at x = 0; it must clamp to xSince ≈ 380.
    const headZeroStrip = { ...baseStrip, headColumn: 0, positionSinceS: 5.0 - 99.5 * spc };
    const headZeroHud = makeHud({ ...hud, strip: headZeroStrip });
    for (const px of [0, -10]) {
      const pt = clampEditPoint({ x: px, y: 250 }, 'strip', headZeroHud);
      assert.equal(stripColumnBeforeMove(headZeroStrip, pt.x), false, `headColumn=0, px=${px} stays valid`);
      assert.ok(Math.abs(pt.x - 380) < 0.05, `headColumn=0, px=${px} clamps to xSince≈380, got ${pt.x}`);
    }
    const velHeadZero = makeMeasurement({ ...vel, captureStrip: headZeroStrip, geometry: [{ x: 420, y: 250 }] });
    const editHeadZero = recomputeEditedMeasurement(velHeadZero, 0, { x: 0, y: 250 }, headZeroHud, OPTS)!;
    assert.ok(editHeadZero);
    assert.equal(stripColumnBeforeMove(headZeroStrip, editHeadZero.patch.geometry![0]!.x), false);
    assert.ok(Math.abs(editHeadZero.patch.geometry![0]!.x - 380) < 0.05);

    // 2) validCols === headColumn (headColumn = 100, validCols = 100 -> valid [0..100), invalid [100..480)).
    // Dragging to p.x = s.x + s.width (480) must NOT alias c = columns onto c = 0 (t === positionSinceS) and jump to 480;
    // it must clamp to xHead ≈ 100.
    const edgeMatchStrip = { ...baseStrip, headColumn: 100, positionSinceS: 5.0 - 99.5 * spc };
    const edgeMatchHud = makeHud({ ...hud, strip: edgeMatchStrip });
    for (const px of [edgeMatchStrip.x + edgeMatchStrip.width, edgeMatchStrip.x + edgeMatchStrip.width + 20]) {
      const pt = clampEditPoint({ x: px, y: 250 }, 'strip', edgeMatchHud);
      assert.equal(stripColumnBeforeMove(edgeMatchStrip, pt.x), false, `validCols===headColumn, px=${px} stays valid`);
      assert.ok(Math.abs(pt.x - 100) < 0.05, `validCols===headColumn, px=${px} clamps to xHead≈100, got ${pt.x}`);
    }
    const velEdgeMatch = makeMeasurement({ ...vel, captureStrip: edgeMatchStrip, geometry: [{ x: 50, y: 250 }] });
    const editEdgeMatch = recomputeEditedMeasurement(velEdgeMatch, 0, { x: 480, y: 250 }, edgeMatchHud, OPTS)!;
    assert.ok(editEdgeMatch);
    assert.equal(stripColumnBeforeMove(edgeMatchStrip, editEdgeMatch.patch.geometry![0]!.x), false);
    assert.ok(Math.abs(editEdgeMatch.patch.geometry![0]!.x - 100) < 0.05);

    // Entire strip pre-move (positionSinceS after headTimeS + 0.5*spc): reject safely with null
    const allPreMoveStrip = { ...baseStrip, positionSinceS: 5.1 };
    const allPreMoveHud = makeHud({ ...hud, strip: allPreMoveStrip });
    const velPre = makeMeasurement({ ...vel, captureStrip: allPreMoveStrip, geometry: [{ x: 300, y: 250 }] });
    assert.equal(recomputeEditedMeasurement(velPre, 0, { x: 310, y: 250 }, allPreMoveHud, OPTS), null);
  });
});
