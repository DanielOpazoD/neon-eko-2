import assert from 'node:assert/strict';
import test from 'node:test';
import { v3 } from '@/core/vec3';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectrum';
import { DEFAULT_ACQUISITION, type Scene } from '@/simulator/renderer/types';
import { CineBuffer, type CineFrame } from './cineBuffer';
import { wallMotionBeat } from '@/simulator/measurements/wallMotionBeat';
import { distancesToImagedOutlet, pwViewInEjection } from '@/simulator/measurements/lvotPwAcquisition';
import { Structure } from '@/simulator/anatomy/tissue';
import { computeAutoPlaxMeasurements } from '@/simulator/measurements/autoPlax';

test('PLAX does not combine an isolated TD with TS on a different beat or an earlier visit to a plane', () => {
  const cine = new CineBuffer(10);
  const append = (id: number, beat: number, phase: number, moved = false) => {
    const f = makeCineFrame(id, phase, id / 30, 7);
    f.beatIndex = beat;
    if (moved) f.acquisition.probe.u += 2;
    cine.capture(f);
  };
  const reason = (frozen = false) => {
    const f = cine.newest!;
    const res = computeAutoPlaxMeasurements(cine, f, f.acquisition.phaseMarks,
      { width: 640, height: 480 }, f.acquisition.settings, frozen);
    assert(!res.ok);
    return res.reason;
  };
  append(1, 1, 0.01);
  append(2, 2, 0.35);
  assert.equal(reason(), 'incomplete-cycle');
  append(3, 3, 0.01);
  append(4, 3, 0.16, true);
  append(5, 3, 0.35);
  assert.equal(reason(), 'incomplete-cycle');
  append(6, 4, 0.01);
  append(7, 4, 0.18);
  append(8, 4, 0.35);
  assert.equal(reason(), 'not-plax'); // complete beat now advances to validation of the deliberately blank image
  append(9, 5, 0.01);
  assert.equal(reason(true), 'incomplete-cycle');
});

function makeCineFrame(frameId: number, phase: number, timeS: number, fillByte: number): CineFrame {
  return {
    acquisition: {
      modality: '2d',
      probe: { u: 3, v: 0, rotationDeg: 25, tiltDeg: 5, rockDeg: 0, pressure: 0.6 },
      patient: { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 15 },
      settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      color: { ...DEFAULT_COLOR },
      spectral: { ...DEFAULT_SPECTRAL },
      cursorThetaRad: 0,
      gateDepthCm: 8,
      modelVersion: 1,
      tablesVersion: 1,
      phaseMarks: {
        ejectionStart: 0.06,
        ejectionEnd: 0.35,
        endSystole: 0.35,
        mitralOpen: 0.43,
        eEnd: 0.65,
        aStart: 0.82,
        aEnd: 0.96,
        hasAWave: true,
      },
      stripAcquisitionId: null,
      colorTimeS: null,
    },
    formation: {} as CineFrame['formation'],
    scene: {} as Scene,
    tables: {} as CineFrame['tables'],
    flow: {} as CineFrame['flow'],
    gate: null,
    spectrumColumn: null,
    spectralRange: { vMin: -1, vMax: 1 },
    display: new Uint8ClampedArray([fillByte, fillByte + 1, fillByte + 2, fillByte + 3]),
    structure: new Uint8Array([1, 2, 3, 4]),
    segment: new Uint8Array([0, 1, 0, 2]),
    spec: { lines: 2, samples: 2, sectorRad: 1.4, depthCm: 16, focusCm: 8, elevationSamples: 1 },
    frameId,
    rrS: 1.0,
    phase,
    timeS,
    beatIndex: Math.floor(timeS),
    colorVel: null,
    colorVar: null,
    beam: {
      origin: v3(0, 0, 0),
      forward: v3(0, 0, -1),
      lateral: v3(1, 0, 0),
      normal: v3(0, 1, 0),
      contact: 1,
    },
    analysis: null,
  };
}

test('el TSVI proximal comunica con la válvula en una línea vecina solo si hay sangre entre ambos', () => {
  const {spec} = makeCineFrame(1,0.2,0.2,0);
  Object.assign(spec,{lines:4,samples:8,depthCm:4,sectorRad:0.4});
  const tissue = new Uint8Array(32);
  tissue[2*8+5] = Structure.AorticValve;
  tissue[2*8+4] = Structure.Lvot;
  tissue[1*8+3] = Structure.LvCavity;
  tissue[1*8+2] = Structure.LvCavity;
  const open = distancesToImagedOutlet(tissue,spec)[10]!;
  assert.ok(open >= 1.5 && open < 1.6);
  tissue[2*8+4] = Structure.None;
  assert.equal(distancesToImagedOutlet(tissue,spec)[10],Infinity);
});

test('la calidad del VTI procede de la eyección trazada en la misma muestra y posición', () => {
  const cine = new CineBuffer(16);
  const acquire = (beat: number, phase: number, score: number, strip = 8, depth = 7, view = 'a5c') => {
    const frame = makeCineFrame(cine.length, phase, beat + phase, 0);
    Object.assign(frame.acquisition, { modality: 'pw', stripAcquisitionId: strip, gateDepthCm: depth });
    frame.analysis = { probe: frame.acquisition.probe, score, bestViewId: view } as NonNullable<CineFrame['analysis']>;
    cine.capture(frame);
  };
  acquire(2, 0.2, 95);
  acquire(3, 0.10, 98, 7);
  acquire(3, 0.13, 99, 8, 10);
  acquire(3, 0.16, 90, 8, 7, 'plax');
  acquire(3, 0.20, 42);
  acquire(3, 0.24, 78);
  acquire(3, 0.28, 56);
  acquire(3, 0.75, 25);
  acquire(4, 0.12, 80);
  const ejection = pwViewInEjection(cine, cine.newest!, 3);
  assert.equal(ejection?.bestViewId, 'a5c');
  assert.equal(ejection?.score, 56);
  assert.equal(pwViewInEjection(cine, cine.newest!, 4), undefined);
});

test('motilidad usa TD y TS del latido visible en congelado y del último evaluable en vivo', () => {
  const cine = new CineBuffer(12);
  const capture = (id: number, t: number, tilt = 5, epoch = 1) => {
    const f = makeCineFrame(id, t % 1, t, 0);
    Object.assign(f.acquisition, { caseId: 'caso', sessionEpoch: epoch });
    f.acquisition.probe.tiltDeg = tilt;
    cine.capture(f);
  };
  capture(1, 0.03); capture(2, 0.17); capture(3, 0.36); capture(4, 1.01);
  assert.equal(wallMotionBeat(cine, cine.newest, false)?.es.frameId, 3);
  assert.equal(wallMotionBeat(cine, cine.newest, true), null);
  assert.equal(wallMotionBeat(cine, cine.oldest, true)?.es.frameId, 3);
  capture(5, 1.35, 20);
  capture(6, 1.37);
  assert.equal(wallMotionBeat(cine, cine.newest, false), null, 'probe moved away and returned');
  capture(7, 2.015);
  capture(8, 2.32, 5, 2);
  assert.equal(wallMotionBeat(cine, cine.newest, false), null, 'different session');
  capture(9, 3.99, 5, 2);
  capture(10, 4.35, 5, 2);
  assert.equal(wallMotionBeat(cine, cine.newest, false), null, 'prior beat at 0.99 is not this TD');
  const pw = makeCineFrame(11, 0.46, 4.46, 0);
  pw.acquisition.modality = 'pw';
  cine.capture(pw);
  assert.equal(wallMotionBeat(cine, cine.newest, false), null);
});

test('CineBuffer enforces capacity ring eviction, clamps offsets, and isolates captured arrays', () => {
  assert.throws(() => new CineBuffer(0), RangeError);

  const buf = new CineBuffer(4);
  assert.equal(buf.length, 0);
  assert.equal(buf.oldest === undefined, true);
  assert.equal(buf.newest === undefined, true);
  assert.equal(buf.findNearestPhaseOffset(0), null);

  const src = makeCineFrame(1, 0.1, 0.1, 50);
  buf.capture(src);
  // Mutating caller buffers after capture must not corrupt the stored cine frame
  src.display[0] = 255;
  src.acquisition.probe.u = 99;
  assert.equal(buf.newest?.display[0], 50);
  assert.equal(buf.newest?.acquisition.probe.u, 3);
  // the beat context is immutable: shared by reference, never copied
  assert.equal(buf.newest?.tables, src.tables);
  assert.equal(buf.newest?.flow, src.flow);

  for (let i = 2; i <= 6; i++) {
    buf.capture(makeCineFrame(i, (i * 0.15) % 1, i * 0.15, i * 10));
  }

  assert.equal(buf.length, 4);
  assert.equal(buf.oldest?.frameId, 3);
  assert.equal(buf.newest?.frameId, 6);

  assert.equal(buf.select(0)?.frameId, 6);
  assert.equal(buf.select(-1)?.frameId, 5);
  assert.equal(buf.select(-3)?.frameId, 3);
  assert.equal(buf.select(-99)?.frameId, 3);
  assert.equal(buf.select(10)?.frameId, 6);
  assert.equal(buf.select(Number.NaN)?.frameId, 6);
});

test('CineBuffer.wholeBeatRange spans the whole beats, R wave to R wave, also after the ring wraps', () => {
  const fill = (buf: CineBuffer, beats: number[]) =>
    beats.forEach((beat, i) => {
      const f = makeCineFrame(i + 1, 0, i / 30, 7);
      f.beatIndex = beat;
      buf.capture(f);
    });
  const nine = new CineBuffer(9);
  fill(nine, [3, 3, 4, 4, 4, 5, 5, 5, 6]);
  // beats 4 and 5: offsets −6 (frame 3, first of beat 4) to −1 (frame 8, last of beat 5)
  assert.deepEqual(nine.wholeBeatRange(), { first: -6, last: -1 });
  assert.equal(nine.select(-6)?.frameId, 3);
  assert.equal(nine.select(-1)?.frameId, 8);

  // the ring evicted the oldest frames: the oldest beat starting inside it is beat 5
  const wrapped = new CineBuffer(6);
  fill(wrapped, [3, 3, 4, 4, 4, 5, 5, 5, 6]);
  assert.deepEqual(wrapped.wholeBeatRange(), { first: -3, last: -1 });

  for (const beats of [[], [2, 2, 2, 2], [2, 2, 3, 3, 3], [2, 3, 4]]) {
    const buf = new CineBuffer(8);
    fill(buf, beats);
    assert.equal(buf.wholeBeatRange(), null, `no whole beat of two frames in ${beats.join(',')}`);
  }
});

test('CineBuffer.wholeBeatRange from an offset and newestRunStart bound a frozen strip\'s loop', () => {
  const buf = new CineBuffer(12);
  const beats = [3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7];
  beats.forEach((beat, i) => {
    const f = makeCineFrame(i + 1, 0, i / 30, 7);
    f.beatIndex = beat;
    f.acquisition.stripAcquisitionId = i < 4 ? 1 : 2;
    buf.capture(f);
  });
  assert.deepEqual(buf.wholeBeatRange(), { first: -9, last: -1 });
  // from offset −6 (frame 6, the first of beat 5, whose start is read against the frame before it)
  assert.deepEqual(buf.wholeBeatRange(-6), { first: -6, last: -1 });
  // from inside beat 5: only beat 6 is whole
  assert.deepEqual(buf.wholeBeatRange(-5), { first: -3, last: -1 });
  assert.equal(buf.wholeBeatRange(-2), null);
  assert.equal(buf.newestRunStart((f) => f.acquisition.stripAcquisitionId === 2), -7);
  assert.equal(buf.newestRunStart((f) => f.timeS >= 10 / 30), -1);
  assert.equal(buf.newestRunStart(() => true), -11);
  assert.equal(buf.newestRunStart((f) => f.acquisition.stripAcquisitionId === 1), null);
});

test('CineBuffer.findNearestPhaseOffset handles circular wraparound and prefers the latest beat', () => {
  const buf = new CineBuffer(16);
  // Beat 0: phases 0.02, 0.35, 0.70, 0.98
  buf.capture(makeCineFrame(1, 0.02, 0.02, 1));
  buf.capture(makeCineFrame(2, 0.35, 0.35, 2));
  buf.capture(makeCineFrame(3, 0.7, 0.7, 3));
  buf.capture(makeCineFrame(4, 0.98, 0.98, 4));
  // Beat 1: phases 0.02, 0.35, 0.70
  buf.capture(makeCineFrame(5, 0.02, 1.02, 5));
  buf.capture(makeCineFrame(6, 0.35, 1.35, 6));
  buf.capture(makeCineFrame(7, 0.7, 1.7, 7));

  // Target ES = 0.35 appears in both beat 0 (offset -5) and beat 1 (offset -1); latest beat wins
  const es = buf.findNearestPhaseOffset(0.35);
  assert.deepEqual(es, { offset: -1, phase: 0.35 });

  // Target ED = 0.00 wraps circularly across 0/1: beat 1's 0.02 (offset -2) beats beat 0's 0.98 (offset -3)
  const ed = buf.findNearestPhaseOffset(0.0);
  assert.deepEqual(ed, { offset: -2, phase: 0.02 });
});
