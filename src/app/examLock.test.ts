import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { frameBus } from '@/app/frameBus';
import type { SimOutput } from '@/simulator/core/protocol';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import type { Measurement } from '@/simulator/measurements/types';
import { examClosed } from './modePolicy';
import { useHudStore, useSimStore } from './store';

const get = () => useSimStore.getState();

function vmax(id: string, value: number): Measurement {
  return {
    id,
    kind: 'velocity',
    label: 'Velocidad máxima aórtica',
    measurementId: 'av-vmax',
    technique: null,
    value,
    units: 'm/s',
    modality: 'cw',
    sourceViewId: null,
    viewScore: 90,
    frameId: 1,
    phase: 0,
    timeS: 0,
    geometry: [],
    imageQualityScore: null,
    userAssisted: false,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
  };
}

/** An exam on the severe stenosis with one measurement, finished with the next one's tool still armed. */
function finishedExam() {
  get().setMode('exam', 'aortic-stenosis-severe');
  get().setTruth(computeGroundTruth(loadCaseById('aortic-stenosis-severe')));
  get().setModality('cw');
  get().addMeasurement(vmax('before', 4.4));
  get().setActiveMeasurement('av-vti');
  get().finishExam();
}

describe('a finished exam is closed, as its confirmation says', () => {
  beforeEach(() => {
    get().setMode('sandbox');
    get().loadCase('normal-excellent-window');
    get().setModality('2d');
    useHudStore.getState().setHud(null);
  });

  it('keeps the frozen image it was finished on: neither a resume nor a modality acquires', () => {
    finishedExam();
    assert.equal(examClosed(get()), true);
    assert.equal(get().frozen, true);
    get().toggleFreeze(); // Space, the freeze button, a measurement click on the live image
    assert.equal(get().frozen, true);
    get().setModality('pw'); // the modality keys and buttons
    assert.equal(get().modality, 'cw');
    assert.equal(get().frozen, true);
    // its cine is still there to review
    useHudStore.getState().setHud({ cineLength: 10 } as SimOutput);
    get().setCineOffset(-3);
    assert.equal(get().cineOffset, -3);
  });

  it('keeps the measurements it was scored on, and arms no tool over them', () => {
    finishedExam();
    assert.equal(get().activeTool, 'none', 'the tool armed when finishing is put down');
    assert.equal(get().activeMeasurementId, null);
    get().setActiveTool('caliper');
    assert.equal(get().activeTool, 'none');
    get().setActiveMeasurement('av-vmax');
    assert.equal(get().activeTool, 'none');
    assert.equal(get().activeMeasurementId, null);
    get().addMeasurement(vmax('after', 4.6));
    get().removeMeasurement('before');
    get().clearMeasurements();
    assert.deepEqual(get().measurements.map((m) => m.id), ['before']);
    const row = get().examResult?.measurements.rows.find((r) => r.measurementId === 'av-vmax');
    assert.equal(row?.measured, 4.4, 'the list is the one the recorded score was computed on');
  });

  it('locks the structured impression definitively once the exam is finished', () => {
    get().setMode('exam', 'aortic-stenosis-severe');
    get().setTruth(computeGroundTruth(loadCaseById('aortic-stenosis-severe')));
    get().toggleFinding('as-severe');
    assert.deepEqual(get().impressionSelection, ['as-severe']);
    get().finishExam();
    get().toggleFinding('ef-normal');
    get().toggleFinding('as-severe');
    get().redoImpression();
    assert.deepEqual(get().impressionSelection, ['as-severe']);
  });

  it('closes nothing before the finish, and a mode change reopens the case for practice', () => {
    get().setMode('exam', 'aortic-stenosis-severe');
    get().toggleFreeze();
    assert.equal(get().frozen, true);
    get().toggleFreeze();
    assert.equal(get().frozen, false, 'the running exam freezes and resumes');
    get().finishExam();
    get().setMode('sandbox');
    assert.equal(examClosed(get()), false);
    get().toggleFreeze();
    assert.equal(get().frozen, false);
    get().addMeasurement(vmax('practice', 4.5));
    assert.ok(get().measurements.some((m) => m.id === 'practice'));
  });

  it('is never closed outside the exam', () => {
    assert.equal(examClosed({ mode: 'sandbox', examFinished: true }), false);
    assert.equal(examClosed({ mode: 'guided', examFinished: true }), false);
    assert.equal(examClosed({ mode: 'exam', examFinished: false }), false);
    assert.equal(examClosed({ mode: 'exam', examFinished: true }), true);
  });

  it('keeps all acquisition setters immutable once the exam is finished and blocks resetProbe while frozen', async () => {
    // 1) In practice/live, moving the probe works; freezing holds resetProbe as well as setProbe/nudgeProbe
    get().setMode('sandbox');
    get().setProbe({ u: 5, rotationDeg: 25, tiltDeg: 10 });
    const movedProbe = get().probe;
    get().toggleFreeze();
    assert.equal(get().frozen, true);
    get().resetProbe();
    assert.deepEqual(get().probe, movedProbe, 'resetProbe must be a no-op while frozen');
    get().toggleFreeze();

    // 2) Finished exam locks EVERY acquisition setter (settings, TGC, autoOpt, color, spectral, cursor, patient, probe)
    finishedExam();
    const snap = {
      settings: get().settings,
      color: get().color,
      spectral: get().spectral,
      cursorThetaRad: get().cursorThetaRad,
      gateDepthCm: get().gateDepthCm,
      patient: get().patient,
      probe: get().probe,
    };
    const origReq = frameBus.request;
    let autoOptCalls = 0;
    frameBus.request = (req) => {
      if (req.kind === 'autoOpt') autoOptCalls++;
      return Promise.resolve({ kind: 'autoOpt', gainDb: 12, tgcDb: [5, 5, 0, 0, 0, 0, 0, 0] });
    };
    try {
      get().setSettings({ depthCm: 24, gainDb: 15, dynamicRangeDb: 45, zoom: 2 });
      get().setTgc(0, 12);
      get().resetTgc();
      get().autoOptimize();
      await new Promise((r) => setTimeout(r, 0));
      get().setColor({ scaleMps: 0.4, baselineShiftMps: 0.2, invert: true, boxRMaxCm: 10 });
      get().resetColorBox();
      get().setSpectral({ scaleMps: 6, baselineShiftMps: -1, gainDb: 10, invert: true });
      get().setCursor(0.3, 12);
      get().setPatient({ respiration: 'inspiration', position: 'supine' });
      get().setProbe({ u: 8 });
      get().nudgeProbe({ rotationDeg: 15 });
      get().resetProbe();

      assert.equal(autoOptCalls, 0, 'autoOptimize must not dispatch while exam is closed');
      assert.deepEqual(get().settings, snap.settings);
      assert.deepEqual(get().color, snap.color);
      assert.deepEqual(get().spectral, snap.spectral);
      assert.equal(get().cursorThetaRad, snap.cursorThetaRad);
      assert.equal(get().gateDepthCm, snap.gateDepthCm);
      assert.deepEqual(get().patient, snap.patient);
      assert.deepEqual(get().probe, snap.probe);
    } finally {
      frameBus.request = origReq;
    }
  });
});
