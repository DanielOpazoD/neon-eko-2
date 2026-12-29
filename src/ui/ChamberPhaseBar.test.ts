import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { activeChamberPhasePair, activeFrozenPhaseGroup, phaseButtonCue } from './ChamberPhaseBar';

const ACQ = {
  caseId: 'normal-excellent-window',
  sessionEpoch: 2,
  anatomy: 'analytic',
  modality: '2d',
  probe: { u: 0, v: 0, rotationDeg: 0, tiltDeg: 0, rockDeg: 0, pressure: 0.5 },
} as unknown as FrameAcquisition;

const SECTOR = {
  apexX: 200,
  apexY: 10,
  pxPerCm: 20,
  depthCm: 16,
  sectorRad: 1.4,
  width: 400,
  height: 360,
  invertLR: false,
};

function makeSimp(
  measurementId: 'lv-edv-simpson' | 'lv-esv-simpson',
  view: 'a4c' | 'a2c',
  frameId: number,
  timeS: number,
  value: number,
  jointCaptureId: string,
): Measurement {
  return {
    id: `${measurementId}-${view}-${frameId}`,
    kind: 'volume',
    measurementId,
    label: measurementId === 'lv-edv-simpson' ? 'VTD VI (Simpson)' : 'VTS VI (Simpson)',
    value,
    units: 'mL',
    modality: '2d',
    sourceViewId: view,
    viewScore: 90,
    frameId,
    phase: measurementId === 'lv-edv-simpson' ? 0.01 : 0.36,
    timeS,
    beatIndex: 4,
    jointCaptureId,
    geometry: [{ x: 180, y: 120 }, { x: 220, y: 120 }, { x: 200, y: 240 }],
    captureSector: SECTOR,
    acquisition: ACQ,
    derived: { longAxisCm: 8.2, areaCm2: 32 },
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-12-08T00:00:00Z',
  };
}

function makeRv(
  measurementId: 'rv-edv' | 'rv-esv',
  view: 'rv-focused' | 'a4c',
  frameId: number,
  timeS: number,
  value: number,
  areaCm2: number,
  jointCaptureId: string,
): Measurement {
  return {
    id: `${measurementId}-${view}-${frameId}`,
    kind: 'volume',
    measurementId,
    label: measurementId === 'rv-edv' ? 'VTD VD' : 'VTS VD',
    value,
    units: 'mL',
    modality: '2d',
    sourceViewId: view,
    viewScore: 90,
    frameId,
    phase: measurementId === 'rv-edv' ? 0.01 : 0.36,
    timeS,
    beatIndex: 4,
    jointCaptureId,
    geometry: [{ x: 180, y: 120 }, { x: 220, y: 120 }, { x: 200, y: 240 }],
    captureSector: SECTOR,
    acquisition: ACQ,
    derived: { longAxisCm: 7.4, areaCm2 },
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-12-08T00:00:00Z',
  };
}

function makeLinear(
  measurementId: string,
  view: string,
  frameId: number,
  timeS: number,
  value: number,
  createdAt = '2026-12-08T00:01:00Z',
  acquisition: FrameAcquisition = ACQ,
): Measurement {
  return {
    id: `${measurementId}-${frameId}`,
    kind: 'linear',
    measurementId,
    label: measurementId,
    value,
    units: 'cm',
    modality: '2d',
    sourceViewId: view,
    viewScore: 90,
    frameId,
    phase: 0.1,
    timeS,
    beatIndex: 4,
    geometry: [{ x: 180, y: 120 }, { x: 220, y: 120 }],
    captureSector: SECTOR,
    acquisition,
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt,
  };
}

function makeHud(frameId: number, viewId: string, frozen = true): SimOutput {
  return {
    frameId,
    timeS: frameId / 30,
    phase: 0,
    rrS: 0.85,
    beatIndex: 4,
    frozen,
    cineLength: 40,
    cineWindow: { startS: 2.5, endS: 4.5 },
    view: { bestViewId: viewId, score: 92 } as SimOutput['view'],
    sector: SECTOR,
    acquisition: ACQ,
  } as SimOutput;
}

describe('activeChamberPhasePair', () => {
  it('returns the A4C Simpson ED/ES pair with activePhase matching the displayed frame', () => {
    const ed = makeSimp('lv-edv-simpson', 'a4c', 90, 3.0, 118, 'lv-a4c-1');
    const es = makeSimp('lv-esv-simpson', 'a4c', 102, 3.4, 45, 'lv-a4c-1');

    const onEd = activeChamberPhasePair([ed, es], makeHud(90, 'a4c'), true);
    assert.ok(onEd);
    assert.equal(onEd.viewLabel, 'Simpson A4C');
    assert.equal(onEd.activePhase, 'ed');
    assert.equal(onEd.edLabel, 'VTD 118 mL');
    assert.equal(onEd.esLabel, 'VTS 45 mL');
    assert.equal(onEd.kpiLabel, 'FEVI 62%');

    const onEs = activeChamberPhasePair([ed, es], makeHud(102, 'a4c'), true);
    assert.ok(onEs);
    assert.equal(onEs.activePhase, 'es');
  });

  it('hides view names in blind exam mode while keeping ED/ES switching available', () => {
    const ed = makeSimp('lv-edv-simpson', 'a4c', 90, 3.0, 118, 'lv-a4c-1');
    const es = makeSimp('lv-esv-simpson', 'a4c', 102, 3.4, 45, 'lv-a4c-1');

    const examPair = activeChamberPhasePair([ed, es], makeHud(90, 'a4c'), false);
    assert.ok(examPair);
    assert.equal(examPair.viewLabel, 'Simpson VI');
    assert.equal(examPair.es.frameId, 102);
  });

  it('returns null when live (unfrozen) or when frames are outside the active cine window', () => {
    const ed = makeSimp('lv-edv-simpson', 'a4c', 90, 3.0, 118, 'lv-a4c-1');
    const es = makeSimp('lv-esv-simpson', 'a4c', 102, 3.4, 45, 'lv-a4c-1');

    assert.equal(activeChamberPhasePair([ed, es], makeHud(90, 'a4c', false), true), null);

    const oldEd = makeSimp('lv-edv-simpson', 'a4c', 10, 0.3, 118, 'lv-old');
    const oldEs = makeSimp('lv-esv-simpson', 'a4c', 22, 0.7, 45, 'lv-old');
    assert.equal(activeChamberPhasePair([oldEd, oldEs], makeHud(90, 'a4c', true), true), null);
  });
});

describe('activeFrozenPhaseGroup', () => {
  it('resolves PLAX 3-phase stops (TD / TSVI / TS) with fractional shortening KPI', () => {
    const lvedd = makeLinear('lv-edd', 'plax', 90, 3.0, 4.8);
    const lvot = makeLinear('lvot-diameter', 'plax', 96, 3.2, 2.15);
    const lvesd = makeLinear('lv-esd', 'plax', 102, 3.4, 3.0);

    const group = activeFrozenPhaseGroup([lvedd, lvot, lvesd], makeHud(90, 'plax'), true);
    assert.ok(group);
    assert.equal(group.kind, 'plax');
    assert.equal(group.title, 'PLAX');
    assert.deepEqual(
      group.stops.map((s) => ({ key: s.key, active: s.active, frameId: s.frameId })),
      [
        { key: 'ed', active: true, frameId: 90 },
        { key: 'mid', active: false, frameId: 96 },
        { key: 'es', active: false, frameId: 102 },
      ],
    );
    assert.equal(group.kpiLabel, 'FA 38%');
    assert.equal(group.allMeasurementIds.length, 3);
  });

  it('keeps the LA measurement accessible after LV minimum and combines identical frames', () => {
    const es = makeLinear('lv-esd', 'plax', 102, 3.4, 3.0);
    const la = makeLinear('la-ap', 'plax', 104, 3.46, 3.8);
    const ed = makeLinear('lv-edd', 'plax', 90, 3.0, 4.8);
    const group = activeFrozenPhaseGroup([ed, es, la], makeHud(104, 'plax'), true)!;
    assert.deepEqual(group.stops.map(s => [s.frameId, s.active]), [[90, false], [102, false], [104, true]]);
    assert.deepEqual(group.stops[2]?.measurementIds, [la.id]);
    const same = activeFrozenPhaseGroup([ed, es, { ...la, frameId: 102 }], makeHud(102, 'plax'), true)!;
    assert.equal(same.stops.length, 2);
    assert.deepEqual(same.stops[1]?.measurementIds, [es.id, la.id]);
  });

  it('hides PLAX view name in blind exam mode', () => {
    const lvedd = makeLinear('lv-edd', 'plax', 90, 3.0, 4.8);
    const lvesd = makeLinear('lv-esd', 'plax', 102, 3.4, 3.0);

    const group = activeFrozenPhaseGroup([lvedd, lvesd], makeHud(102, 'plax'), false);
    assert.ok(group);
    assert.equal(group.title, 'Dimensiones VI');
    assert.equal(group.stops.find((s) => s.key === 'es')?.active, true);
  });

  it('resolves IVC Espiración / Inspiración stops with collapse % and RAP KPI', () => {
    const exp = makeLinear('ivc-diameter', 'subcostal-ivc', 90, 3.0, 1.8);
    const insp = makeLinear('ivc-diameter-inspiration', 'subcostal-ivc', 110, 3.6, 0.72);

    const group = activeFrozenPhaseGroup([exp, insp], makeHud(90, 'subcostal-ivc'), true);
    assert.ok(group);
    assert.equal(group.kind, 'ivc');
    assert.equal(group.title, 'VCI');
    assert.equal(group.stops.length, 2);
    assert.equal(group.stops[0]!.active, true);
    assert.equal(group.stops[1]!.frameId, 110);
    assert.match(group.kpiLabel, /Colapso 60%/);
    assert.match(group.kpiLabel, /PAD 3 mmHg/);
  });

  it('links RVD1–3 on the RV ED frame into stops[0] and allMeasurementIds for group deletion', () => {
    const ed = makeRv('rv-edv', 'rv-focused', 90, 3.0, 96, 21.5, 'rv-1');
    const es = makeRv('rv-esv', 'rv-focused', 102, 3.4, 46, 11.4, 'rv-1');
    const basalEd = makeLinear('rv-basal', 'rv-focused', 90, 3.0, 3.7);
    const basalOtherFrame = makeLinear('rv-basal', 'rv-focused', 95, 3.16, 3.5);
    const basalOtherCine = makeLinear('rv-basal', 'rv-focused', 10, 0.3, 3.8);
    const basalOtherSession = {
      ...makeLinear('rv-basal', 'rv-focused', 90, 3.0, 3.9, '2026-12-08T00:01:00Z', {
        ...ACQ,
        sessionEpoch: 1,
      } as FrameAcquisition),
      id: 'rv-basal-other-session',
    };

    const mid = makeLinear('rv-mid', 'rv-focused', 90, 3.0, 2.8);
    const long = makeLinear('rv-long', 'rv-focused', 90, 3.0, 7.2);
    const all = [ed, es, basalEd, mid, long, basalOtherFrame, basalOtherCine, basalOtherSession];

    // Viewing ED frame: linked rv-basal on ED frame is included; other frames/cines/sessions are excluded
    const onEd = activeFrozenPhaseGroup(all, makeHud(90, 'rv-focused'), true);
    assert.ok(onEd);
    assert.equal(onEd.kind, 'rv');
    assert.equal(onEd.kpiLabel, 'FAC 47%');
    assert.deepEqual(onEd.stops.map(s => s.valueLabel), ['21.5 cm²', '11.4 cm²']);
    assert.deepEqual(onEd.stops[0]!.measurementIds, [ed.id, basalEd.id, mid.id, long.id]);
    assert.deepEqual(onEd.stops[1]!.measurementIds, [es.id]);
    assert.deepEqual(onEd.allMeasurementIds, [ed.id, basalEd.id, mid.id, long.id, es.id]);

    // Viewing ES frame in the same cine: deleting the RV group still removes all linked measurements
    const onEs = activeFrozenPhaseGroup(all, makeHud(102, 'rv-focused'), true);
    assert.ok(onEs);
    assert.equal(onEs.kind, 'rv');
    assert.deepEqual(onEs.stops[0]!.measurementIds, [ed.id, basalEd.id, mid.id, long.id]);
    assert.deepEqual(onEs.allMeasurementIds, [ed.id, basalEd.id, mid.id, long.id, es.id]);
  });

  it('does not attach rv-basal to an LV Simpson group on the same ED frame', () => {
    const lvEd = makeSimp('lv-edv-simpson', 'a4c', 90, 3.0, 118, 'lv-a4c-1');
    const lvEs = makeSimp('lv-esv-simpson', 'a4c', 102, 3.4, 45, 'lv-a4c-1');
    const basalEd = makeLinear('rv-basal', 'a4c', 90, 3.0, 3.7);

    const group = activeFrozenPhaseGroup([lvEd, lvEs, basalEd], makeHud(90, 'a4c'), true);
    assert.ok(group);
    assert.equal(group.kind, 'lv');
    assert.deepEqual(group.stops[0]!.measurementIds, [lvEd.id]);
    assert.deepEqual(group.allMeasurementIds, [lvEd.id, lvEs.id]);
  });
});

describe('phaseButtonCue', () => {
  const marks = {
    ejectionStart: 0.12,
    ejectionEnd: 0.42,
    endSystole: 0.44,
    mitralOpen: 0.5,
    eEnd: 0.65,
    aStart: 0.85,
    aEnd: 0.95,
    hasAWave: true,
  };
  const spec = (id: string) => getMeasurementSpec(id)!;
  const frame = (phase: number, modality = '2d') => ({ phase, modality, marks });

  it('points at TD while DTDVI is armed on a systolic frame, and at TS for DTSVI in diastole', () => {
    assert.equal(phaseButtonCue(spec('lv-edd'), frame(0.5), true), 'ed');
    assert.equal(phaseButtonCue(spec('ivsd'), frame(0.3, 'color'), true), 'ed');
    assert.equal(phaseButtonCue(spec('lv-esd'), frame(0.9), true), 'es');
  });

  it('clears once the frame is inside the window, across the wrap of the cycle', () => {
    assert.equal(phaseButtonCue(spec('lv-edd'), frame(0), true), null);
    assert.equal(phaseButtonCue(spec('lv-edd'), frame(0.98), true), 'ed');
    assert.equal(phaseButtonCue(spec('lv-edd'), frame(0.997), true), null);
    assert.equal(phaseButtonCue(spec('lv-esd'), frame(0.44), true), null);
  });

  it('stays off in the exam, on M-mode, without phase marks and for specs with no TD/TS phase', () => {
    assert.equal(phaseButtonCue(spec('lv-edd'), frame(0.5), false), null);
    assert.equal(phaseButtonCue(spec('lv-edd'), frame(0.5, 'm-mode'), true), null);
    assert.equal(phaseButtonCue(spec('lv-edd'), { phase: 0.5, modality: '2d', marks: null }, true), null);
    assert.equal(phaseButtonCue(spec('lvot-diameter'), frame(0.9), true), null);
    assert.equal(phaseButtonCue(undefined, frame(0.5), true), null);
  });

  it('stays off while the frozen cine plays, so it does not flash once a beat', () => {
    assert.equal(phaseButtonCue(spec('lv-edd'), { ...frame(0.5), playing: true }, true), null);
    assert.equal(phaseButtonCue(spec('lv-edd'), { ...frame(0.5), playing: false }, true), 'ed');
  });

  it('leaves out the atrial traces, graded before the valve opens rather than where TS jumps', () => {
    assert.equal(phaseButtonCue(spec('la-volume'), frame(0.9), true), null);
    assert.equal(phaseButtonCue(spec('la-ap'), frame(0.9), true), null);
    assert.equal(phaseButtonCue(spec('ra-area'), frame(0.9), true), null);
  });
});
