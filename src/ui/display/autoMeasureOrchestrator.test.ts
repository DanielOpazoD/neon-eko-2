import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';
import { frameBus } from '@/app/frameBus';
import { runAutoIvc, runAutoPlax, runAutoStripMeasure } from './autoMeasurementRunners';
import { Structure } from '@/simulator/anatomy/tissue';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput, SimRequest } from '@/simulator/core/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { CaptureBar } from './CaptureBar';
import {
  AUTO_MEASURE_SPECS,
  cancelGuidedAutoMeasure,
  examChamberWarning,
  getAutoMeasureProgress,
  isDesiredPhase,
  isGuidedAutoMeasureRunning,
  measuresAcquiredImage,
  prepareCleanAcquisition,
  resetOneClickAim,
  runGuidedAutoMeasure,
  subscribeAutoMeasureProgress,
  type OrchestratorDeps,
} from './autoMeasureOrchestrator';

function startPump(tick: () => void): () => void {
  let active = true;
  let id: ReturnType<typeof setImmediate> | null = null;
  const run = () => {
    if (!active) return;
    tick();
    if (active) id = setImmediate(run);
  };
  id = setImmediate(run);
  return () => {
    active = false;
    if (id !== null) clearImmediate(id);
  };
}

function makeHud(overrides: Partial<SimOutput> = {}): SimOutput {
  const st = useSimStore.getState();
  return {
    frameId: 1,
    timeS: 0,
    phase: 0,
    rrS: 0.8,
    beatIndex: 1,
    frozen: st.frozen,
    cineLength: 30,
    cineWindow: { startS: 0, endS: 1.5 },
    view: {
      bestViewId: 'plax',
      score: 94,
      components: { plane: 1, landmarks: 1, geometry: 1, centering: 1, depth: 1, gain: 0.9, artifacts: 1 },
      hints: [],
      probe: st.probe,
    },
    sector: {
      apexX: 200,
      apexY: 10,
      pxPerCm: 20,
      depthCm: 16,
      sectorRad: 1.4,
      width: 400,
      height: 360,
      invertLR: false,
    },
    strip: {
      kind: null,
      acquisitionId: 1,
      x: 0,
      y: 360,
      width: 400,
      height: 120,
      columns: 200,
      headColumn: 100,
      secondsPerColumn: 0.015,
      topValue: 1.5,
      bottomValue: -1.5,
    },
    acquisition: {
      modality: st.modality,
      caseId: st.caseId,
      sessionEpoch: st.sessionEpoch,
      probe: st.probe,
      patient: st.patient,
      settings: st.settings,
      color: st.color,
      spectral: st.spectral,
      cursorThetaRad: st.cursorThetaRad,
      gateDepthCm: st.gateDepthCm,
      stripAcquisitionId: 1,
      phaseMarks: {
        endSystole: 0.36,
        ejectionStart: 0.06,
        ejectionEnd: 0.36,
        mitralOpen: 0.44,
        eEnd: 0.72,
        aPeak: 0.88,
      },
    },
    gate: null,
    ...overrides,
  } as SimOutput;
}

function stubDeps(calls: string[]): OrchestratorDeps {
  return {
    runAutoPlax: async () => {
      calls.push('runAutoPlax');
      return {
        ok: true,
        edFrameId: 10,
        midSysFrameId: 12,
        esFrameId: 14,
        calipers: [
          { measurementId: 'lv-edd', valueCm: 4.5 },
          { measurementId: 'lv-esd', valueCm: 3.1 },
          { measurementId: 'lvot-diameter', valueCm: 2.1 },
        ],
      } as never;
    },
    runAutoChamberVolume: async (chamber) => {
      calls.push(`runAutoChamberVolume:${chamber}`);
      return {
        ok: true,
        chamber,
        efPct: 62,
        facPct: 48,
        edAreaCm2: 25,
        esAreaCm2: 13,
        ed: { volumeMl: 118 },
        es: { volumeMl: 45 },
        rvBasal: chamber === 'rv' ? { valueCm: 3.4 } : undefined,
      } as never;
    },
    runAutoRaArea: async () => {
      calls.push('runAutoRaArea');
      return { ok: false, reason: 'no-frame', message: 'Sin cine.' };
    },
    runAutoLaVolume: async () => {
      calls.push('runAutoLaVolume');
      return { ok: true, volumeMl: 48, areaCm2: 18, cutByDepth: false } as never;
    },
    runAutoIvc: async () => {
      const resp = useSimStore.getState().patient.respiration;
      calls.push(`runAutoIvc:${resp}`);
      useSimStore.setState({ frozen: true });
      return {
        ok: true,
        measurementId: resp === 'inspiration' ? 'ivc-diameter-inspiration' : 'ivc-diameter',
        valueCm: resp === 'inspiration' ? 0.55 : 1.7,
      } as never;
    },
    runAutoLvotGate: async () => {
      calls.push('runAutoLvotGate');
      useSimStore.getState().setModality('pw', { cursorThetaRad: 0.05, gateDepthCm: 8.5 });
      return { ok: true, thetaRad: 0.05, rCm: 8.5, distToAvCm: 0.5 } as never;
    },
    runAutoDopplerTarget: async (target) => {
      calls.push(`runAutoDopplerTarget:${target}`);
      const mod: ImagingModality =
        target === 'tapse'
          ? 'm-mode'
          : target === 'av-cw' || target === 'tr-cw'
            ? 'cw'
            : target === 'tdi-septal' || target === 'tdi-lateral' || target === 'rv-s-prime'
              ? 'tdi'
              : 'pw';
      useSimStore.getState().setModality(mod);
      return { ok: true, target, modality: mod, thetaRad: 0.1, rCm: 9.0, summary: 'OK' } as never;
    },
    runAutoSpectralVti: async (id) => {
      calls.push(`runAutoSpectralVti:${id}`);
      return { ok: true, vtiCm: 20.5, vmaxMps: 1.05, meanGradientMmHg: 3 } as never;
    },
    runAutoStripMeasure: async (target, opts) => {
      calls.push(`runAutoStripMeasure:${target}:${opts?.tdiSite ?? ''}`);
      if (target === 'tapse') return { ok: true, target, tapseCm: 2.2 } as never;
      return { ok: true, target, beatIndex: 2, e: { xPx: 20, velocityMps: 0.8 } } as never;
    },
  };
}

describe('1-click guided auto-measurement orchestrator', () => {
  beforeEach(() => {
    cancelGuidedAutoMeasure();
    useSimStore.setState({
      mode: 'sandbox',
      examFinished: false,
      modality: '2d',
      frozen: false,
      cinePlaying: false,
      activeTool: 'none',
      activeMeasurementId: null,
      teachingPointerOn: false,
      teachingArrows: [],
      presetAnim: null,
      patient: { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 },
    });
    useHudStore.getState().setHud(makeHud());
  });

  it('waits for the current case before using its focused RV cine', async () => {
    const original = useSimStore.getState();
    try {
      useSimStore.setState({ anatomy: 'analytic', caseId: 'pulmonary-hypertension-rv', mode: 'sandbox' });
      const state = useSimStore.getState();
      const frame = (id: number, caseId: string) => {
        const hud = makeHud({ frameId: id, timeS: id * 0.1 });
        hud.acquisition = { ...hud.acquisition!, caseId, anatomy: 'analytic' };
        hud.view = { ...hud.view!, bestViewId: 'rv-focused' };
        useHudStore.getState().setHud(hud);
      };
      frame(21, 'normal-excellent-window');
      const deps = stubDeps([]);
      let measured = 0;
      const run = deps.runAutoChamberVolume;
      deps.runAutoChamberVolume = (...args) => { measured++; return run(...args); };
      const pending = runGuidedAutoMeasure('rv-2d', undefined, deps);
      await new Promise(r => setTimeout(r, 0));
      assert.equal(measured, 0);
      frame(23, state.caseId);
      await new Promise(r => setTimeout(r, 0));
      for (let i = 24; i < 40; i++) frame(i, state.caseId);
      const result = await pending;
      assert.equal(result.ok, true, result.message);
      assert.equal(measured, 1);
    } finally {
      useSimStore.setState(original);
    }
  });

  it('cleanly disarms active manual tools, teaching pointer, playback, and review mode', () => {
    useSimStore.setState({
      activeTool: 'caliper',
      activeMeasurementId: 'lv-edd',
      teachingPointerOn: true,
      teachingArrows: [{ id: 'a1', x0: 1, y0: 1, x1: 2, y1: 2, onStrip: false }],
      cinePlaying: true,
      ui: { ...useSimStore.getState().ui, reviewMode: true },
    });

    prepareCleanAcquisition();

    const s = useSimStore.getState();
    assert.equal(s.activeTool, 'none');
    assert.equal(s.activeMeasurementId, null);
    assert.equal(s.teachingPointerOn, false);
    assert.equal(s.teachingArrows.length, 0);
    assert.equal(s.cinePlaying, false);
    assert.equal(s.ui.reviewMode, false);
  });

  it('places no outflow window when its aim arrives in a new session', async (t) => {
    const original = useSimStore.getState();
    for (const actionId of ['av-vti', 'lvot-vti'] as const) {
      const before = useSimStore.getState().probe;
      let asked = 0;
      t.mock.method(frameBus, 'request', async (request: Parameters<typeof frameBus.request>[0]) => {
        if (request.kind !== 'canonicalControl') return null;
        asked++;
        // the learner loads another case while the worker computes the aim
        useSimStore.setState({ sessionEpoch: useSimStore.getState().sessionEpoch + 1 });
        return { kind: request.kind, control: { ...before, tiltDeg: before.tiltDeg + 12 } };
      });
      let n = 0;
      const stopPump = startPump(() => {
        const timeS = (++n) * 0.08;
        useHudStore.getState().setHud(makeHud({ frameId: n, timeS, phase: (n % 10) / 10, beatIndex: Math.floor(n / 10) }));
      });
      try {
        const result = await runGuidedAutoMeasure(actionId, undefined, stubDeps([]));
        assert.equal(result.ok, false, actionId);
        assert.equal(asked, 1, actionId);
        assert.deepEqual(useSimStore.getState().probe, before, actionId);
      } finally {
        stopPump();
        t.mock.restoreAll();
        useSimStore.setState({ sessionEpoch: original.sessionEpoch });
      }
    }
  });

  it('switches off conflicting modes, moves to target view, activates target Doppler modality, waits 1 beat, and measures', async (t) => {
    const calls: string[] = [];
    const deps = stubDeps(calls);
    let presetRequested: string | null = null;

    useSimStore.setState({ modality: 'color' });
    t.mock.method(
      frameBus,
      'request',
      async (req: { kind: string; viewId?: string; focus?: string }) => {
        if (req.kind === 'autoLvotGate')
          return {
            kind: 'autoLvotGate',
            result: {
              ok: true,
              thetaRad: 0,
              rCm: 10,
              angle2dDeg: 8,
              distToAvCm: 0.7,
              lvotAreaCm2: 1.2,
              ejection: { angleDeg: 12, viewScore: 92, signalMps: 0.9 },
            },
          };
        if (req.kind !== 'canonicalControl') return null;
        assert.equal(req.focus, 'lvot-pw-intercostal');
        presetRequested = req.viewId!;
        return { kind: 'canonicalControl', control: useSimStore.getState().probe };
      },
    );

    let frame = 10;
    let timeS = 1.0;
    const stopPump = startPump(() => {
      const s = useSimStore.getState();
      frame++;
      timeS += 0.08;
      if (s.presetAnim) {
        useSimStore.setState({ presetAnim: null });
      }
      const mod = s.modality;
      const ph = (timeS % 0.8) / 0.8;
      const beat = Math.floor(timeS / 0.8) + 1;
      useHudStore.getState().setHud(
        makeHud({
          frameId: frame,
          timeS,
          phase: ph,
          beatIndex: beat,
          view: {
            bestViewId: presetRequested ?? 'plax',
            planeAngleDeg: 0,
            score: 95,
            components: { plane: 1, landmarks: 1, geometry: 1, centering: 1, depth: 1, gain: 0.9, artifacts: 1 },
            hints: [],
            probe: s.probe,
          } as unknown as SimOutput['view'],
          strip: {
            kind: mod === 'pw' || mod === 'cw' || mod === 'tdi' ? 'spectral' : mod === 'm-mode' ? 'm-mode' : null,
            acquisitionId: mod === 'pw' ? 7 : 1,
            x: 0,
            y: 360,
            width: 400,
            height: 120,
            columns: 200,
            headColumn: 100,
            secondsPerColumn: 0.015,
            topValue: 1.5,
            bottomValue: -1.5,
          },
          acquisition: {
            ...makeHud().acquisition!,
            modality: mod,
            stripAcquisitionId: mod === 'pw' ? 7 : 1,
          },
        }),
      );
    });

    try {
      const res = await runGuidedAutoMeasure('lvot-vti', undefined, deps);
      assert.equal(res.ok, true, res.message);
      assert.equal(presetRequested, 'a5c');
      assert.equal(useSimStore.getState().modality, 'pw');
      assert.deepEqual(calls, ['runAutoLvotGate', 'runAutoSpectralVti:lvot-vti']);
    } finally {
      stopPump();
    }
  });

  it('waits for each acquired apical plane and chooses the source-confirmed CW over a stronger mixed spectrum', async (t) => {
    const initialProbe = useSimStore.getState().probe;
    const views: string[] = [];
    const deps = stubDeps([]);
    let finalView: string | null = null;
    deps.runAutoSpectralVti = async () => {
      finalView = useSimStore.getState().targetViewId;
      return { ok: true, vtiCm: 20.5, vmaxMps: 4.2, meanGradientMmHg: 3 } as never;
    };
    const cursorRequests: string[] = [];
    t.mock.method(frameBus, 'request', async (request: Parameters<typeof frameBus.request>[0]) => {
      const state = useSimStore.getState();
      if (request.kind === 'canonicalControl') {
        views.push(request.viewId);
        return { kind: request.kind, control: { ...initialProbe, tiltDeg: request.viewId === 'a5c' ? 12 : 16 } };
      }
      if (request.kind === 'autoDopplerTarget') {
        assert.equal(useHudStore.getState().hud?.acquisition?.probe.tiltDeg, state.probe.tiltDeg);
        return { kind: request.kind, result: { ok: true, thetaRad: 0, rCm: 9, aorticEjection: {
          angleDeg: 12, signalMps: state.targetViewId === 'a5c' ? 5 : 4 } } };
      }
      if (request.kind === 'autoStripScale') return { kind: request.kind, setup: null };
      if (request.kind === 'autoTraceBeat') {
        cursorRequests.push(state.targetViewId!);
        return { kind: request.kind, result: state.targetViewId === 'a5c' ?
          { ok: false, reason: 'mixed-jet' } : { ok: true, vmaxMps: 4.2 } };
      }
      return null;
    });
    let n = 0;
    const stopPump = startPump(() => {
      const state = useSimStore.getState();
      const timeS = (++n) * 0.08, base = makeHud();
      useHudStore.getState().setHud(makeHud({frameId: n, timeS, phase: (n % 10) / 10, beatIndex: Math.floor(n/10),
        strip: { ...base.strip, kind: state.modality === 'cw' ? 'spectral' : null } }));
    });
    try {
      const result = await runGuidedAutoMeasure('av-vti', undefined, deps);
      assert.ok(result.ok, result.message);
      assert.deepEqual(views, ['a5c', 'a3c']);
      assert.deepEqual(cursorRequests, ['a5c', 'a3c']);
      assert.equal(finalView, 'a3c');
    } finally { stopPump(); }
  });

  it('orchestrates full IVC expiration + inspiratory sniff in subcostal-supine posture in 1 click', async () => {
    const calls: string[] = [];
    const deps = stubDeps(calls);
    let presetRequested: string | null = null;
    useSimStore.setState({
      modality: 'cw',
      startPresetView: (viewId: string) => {
        presetRequested = viewId;
        useSimStore.setState({ targetViewId: viewId, presetAnim: null });
      },
    });

    let frame = 1;
    let timeS = 0;
    const stopPump = startPump(() => {
      frame++;
      timeS += 0.05;
      const s = useSimStore.getState();
      useHudStore.getState().setHud(
        makeHud({
          frameId: frame,
          timeS,
          frozen: s.frozen,
          view: {
            bestViewId: presetRequested ?? 'plax',
            score: 94,
            components: { plane: 1, landmarks: 1, geometry: 1, centering: 1, depth: 1, gain: 0.9, artifacts: 1 },
            hints: [],
            probe: s.probe,
          } as unknown as SimOutput['view'],
        }),
      );
    });

    try {
      const res = await runGuidedAutoMeasure('ivc-full', undefined, deps);
      assert.equal(res.ok, true, res.message);
      assert.equal(presetRequested, 'subcostal-ivc');
      assert.equal(useSimStore.getState().patient.position, 'subcostal-supine');
      assert.equal(useSimStore.getState().modality, '2d');
      assert.deepEqual(calls, ['runAutoIvc:expiration', 'runAutoIvc:inspiration']);
      assert.match(res.message, /colapso 68 %/);
      assert.equal(isGuidedAutoMeasureRunning(), false, 'ivc-full clears shared running state on completion');
      assert.equal(getAutoMeasureProgress(), null, 'ivc-full clears shared progress on completion');
    } finally {
      stopPump();
    }
  });

  it('awaits delegated pipelines (ivc-full, lvot-peak-velocity, tr-vmax) so finally clears progress and unsubGuard cancels mid-flight', async (t) => {
    const original = useSimStore.getState();
    try {
      // 1. Synchronous throw inside initial onProgress still cleans up unsubGuard and activeProgress via try/finally
      useSimStore.setState({
        mode: 'exam',
        examFinished: false,
        ui: { ...original.ui, screen: 'simulator' },
      });
      const throwRes = await runGuidedAutoMeasure(
        'rv-2d',
        (p) => {
          if (p !== null) throw new Error('boom-progress');
        },
        stubDeps([]),
      );
      assert.equal(throwRes.ok, false);
      assert.match(throwRes.message, /boom-progress/);
      assert.equal(isGuidedAutoMeasureRunning(), false);
      assert.equal(getAutoMeasureProgress(), null);

      // 2. Delegated pipelines (ivc-full, lvot-peak-velocity, tr-vmax) stay guarded mid-flight and clear progress on finish/cancel
      for (const actionId of ['ivc-full', 'lvot-peak-velocity', 'tr-vmax'] as const) {
        let releaseReq!: () => void;
        const reqSpy = t.mock.method(
          frameBus,
          'request',
          () =>
            new Promise((resolve) => {
              releaseReq = () => resolve(null);
            }),
        );
        useSimStore.setState({
          mode: 'sandbox',
          examFinished: false,
          modality: '2d',
          frozen: false,
          ui: { ...original.ui, screen: 'simulator', consoleTab: 'medir' },
          startPresetView: () => {
            useSimStore.setState({
              presetAnim: {
                from: useSimStore.getState().probe,
                to: useSimStore.getState().probe,
                startMs: 0,
                durationMs: 5000,
                viewId: 'a5c',
              },
            });
          },
        });
        const pending = runGuidedAutoMeasure(actionId, undefined, stubDeps([]));
        // Let microtasks settle so delegated async pipeline enters its first await
        await new Promise((r) => setImmediate(r));
        assert.equal(
          isGuidedAutoMeasureRunning(),
          true,
          `${actionId} must remain running while delegated async pipeline is in flight`,
        );
        assert.equal(getAutoMeasureProgress()?.actionId, actionId);

        // Switching to ReportScreen mid-flight must auto-cancel via unsubGuard
        useSimStore.setState({ ui: { ...useSimStore.getState().ui, screen: 'report' } });
        assert.equal(
          isGuidedAutoMeasureRunning(),
          false,
          `${actionId} must auto-cancel on screen switch mid-flight`,
        );
        assert.equal(getAutoMeasureProgress(), null);
        releaseReq?.();
        const res = await pending;
        assert.equal(res.ok, false, `${actionId} cancelled cleanly`);
        assert.equal(isGuidedAutoMeasureRunning(), false);
        assert.equal(getAutoMeasureProgress(), null);
        reqSpy.mock.restore();
      }
    } finally {
      cancelGuidedAutoMeasure();
      useSimStore.setState(original);
    }
  });

  it('strictly preserves exam mode privacy: never moves probe, never changes posture/modality, never auto-gates', async () => {
    const calls: string[] = [];
    const deps = stubDeps(calls);
    let presetCalled = false;
    useSimStore.setState({
      mode: 'exam',
      modality: 'm-mode',
      patient: { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 },
      startPresetView: () => {
        presetCalled = true;
      },
    });
    let frame = 1;
    let timeS = 0;
    let acqId = 1;
    let lastKey = '';
    const stopPump = startPump(() => {
      frame++;
      timeS += 0.08;
      const s = useSimStore.getState();
      const key = `${s.settings.depthCm}|${s.spectral.sweepSpeedMmPerS}`;
      if (lastKey && key !== lastKey) acqId++;
      lastKey = key;
      const base = makeHud({
        frameId: frame,
        timeS,
        phase: (timeS % 0.8) / 0.8,
        beatIndex: Math.floor(timeS / 0.8) + 1,
        frozen: s.frozen,
      });
      useHudStore.getState().setHud({
        ...base,
        strip: { ...base.strip, kind: 'm-mode', acquisitionId: acqId, sweepSpeedMmPerS: s.spectral.sweepSpeedMmPerS },
        acquisition: { ...base.acquisition!, modality: s.modality, settings: s.settings, spectral: s.spectral, stripAcquisitionId: acqId },
      });
    });

    try {
      const res = await runGuidedAutoMeasure('tapse', undefined, deps);
      assert.equal(res.ok, true);
      assert.equal(presetCalled, false, 'Exam mode must never invoke startPresetView');
      assert.equal(useSimStore.getState().modality, 'm-mode');
      assert.deepEqual(calls, ['runAutoStripMeasure:tapse:']);
    } finally {
      stopPump();
    }
  });

  it('adds the PHT to the mitral gradient from the same CW strip, and keeps the gradient alone without stenosis', async () => {
    useSimStore.setState({ mode: 'exam', modality: 'cw' });
    for (const stenotic of [true, false]) {
      const calls: string[] = [];
      const deps = stubDeps(calls);
      deps.runAutoStripMeasure = async (target) => {
        calls.push(target);
        if (target === 'mitral-mean-gradient')
          return { ok: true, target, beatIndex: 2, meanGradientMmHg: 10.1, rrS: 0.8 } as never;
        return stenotic
          ? ({ ok: true, target, beatIndex: 2, e: { xPx: 20, velocityMps: 2.03 }, meanGradientMmHg: 10.1,
              pht: { phtMs: 197, mvaCm2: 1.12 } } as never)
          : { ok: false, target, reason: 'no-signal', message: 'Sin estenosis mitral.' };
      };
      const res = await runGuidedAutoMeasure('mitral-mean-gradient', undefined, deps);
      assert.equal(res.ok, true, res.message);
      assert.deepEqual(calls, ['mitral-mean-gradient', 'mitral-pht']);
      assert.equal(
        res.message,
        'Gradiente medio transmitral 10.1 mmHg · 75 lpm' + (stenotic ? ' · PHT 197 ms · AVM 1.12 cm².' : '.'),
      );
    }
  });

  it('saves the CW E and PHT only across a stenotic mitral valve, and E only from A4C', async (t) => {
    const original = useSimStore.getState();
    // a 2.0 m/s E decelerating to 1.0 m/s 23 columns later: DT 690 ms, PHT 200 ms; normal: 0.8 to 0.4 m/s in 6
    const result = (peak: number, slopeX: number, meanGradientMmHg: number) => ({
      ok: true, target: 'mitral-pht', beatIndex: 3, e: { xPx: 20, velocityMps: peak }, meanGradientMmHg,
      pht: { peakXPx: 20, peakVelocityMps: peak, slopeXPx: slopeX, slopeVelocityMps: peak / 2, dtMs: 0, phtMs: 0, mvaCm2: 0 },
    });
    try {
      // either sign of stenosis is enough: a long PHT, or a mean gradient of 5 mmHg; the exam records E whatever the view
      for (const [view, out, saved, phtMs, mode] of [
        ['a4c', result(2, 43, 10.1), ['mitral-e', 'mitral-pht'], 200, 'sandbox'],
        ['a3c', result(2, 43, 10.1), ['mitral-pht'], 200, 'sandbox'],
        ['a4c', result(0.8, 26, 0.7), [], 0, 'sandbox'],
        ['a4c', result(2, 43, 3), ['mitral-e', 'mitral-pht'], 200, 'sandbox'],
        ['a4c', result(0.8, 26, 6), ['mitral-e', 'mitral-pht'], 52, 'sandbox'],
        ['a3c', result(2, 43, 10.1), ['mitral-e', 'mitral-pht'], 200, 'exam'],
      ] as const) {
        useSimStore.setState({ ...original, mode, modality: 'cw', frozen: true, measurements: [] });
        const st = useSimStore.getState();
        const base = makeHud();
        useHudStore.getState().setHud(makeHud({
          frozen: true,
          view: { ...base.view!, bestViewId: view },
          strip: { ...base.strip, kind: 'spectral', topValue: 2.5, bottomValue: -0.5, acquisitionId: 1 },
          acquisition: { ...base.acquisition!, modality: 'cw', caseId: st.caseId },
          gate: { lineStructures: [Structure.LvCavity, Structure.MitralAnterior, Structure.LaCavity] } as SimOutput['gate'],
        }));
        t.mock.method(frameBus, 'request', async () => ({ kind: 'autoMeasureStrip', result: out }));
        const res = await runAutoStripMeasure('mitral-pht');
        assert.equal(res.ok, saved.length > 0);
        const ms = useSimStore.getState().measurements;
        assert.deepEqual(ms.map((m) => m.measurementId), saved);
        const pht = ms.find((m) => m.measurementId === 'mitral-pht');
        if (pht) assert.ok(Math.abs(pht.value - phtMs) < 1, `PHT ${pht.value}`);
        const e = ms.find((m) => m.measurementId === 'mitral-e');
        if (e) {
          assert.equal(e.value, out.e.velocityMps);
          assert.equal(e.technique?.findings.find((f) => f.code === 'modality')?.level, 'ok');
        }
        t.mock.restoreAll();
      }
    } finally {
      useSimStore.setState(original);
    }
  });

  it('measures the learner\'s own frozen strip in practice: no preset, no new acquisition, no breath hold', async (t) => {
    const calls: string[] = [];
    const deps = stubDeps(calls);
    let presetCalled = false;
    const startPresetView = useSimStore.getState().startPresetView;
    t.mock.method(frameBus, 'request', async () => null);
    useSimStore.setState({
      mode: 'sandbox',
      modality: 'pw',
      frozen: true,
      patient: { position: 'left-lateral', respiration: 'free-breathing', headElevationDeg: 0 },
      startPresetView: () => {
        presetCalled = true;
      },
    });
    const base = makeHud();
    const hud = makeHud({
      frozen: true,
      view: { ...base.view!, bestViewId: 'a4c' },
      strip: { ...base.strip, kind: 'spectral' },
    });
    useHudStore.getState().setHud(hud);
    try {
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['mitral-ea'], hud, true), true);
      const res = await runGuidedAutoMeasure('mitral-ea', undefined, deps, 'current');
      assert.equal(res.ok, true, res.message);
      assert.equal(presetCalled, false, 'the probe stays where the learner put it');
      const st = useSimStore.getState();
      assert.equal(st.modality, 'pw');
      assert.equal(st.frozen, true);
      assert.equal(st.patient.respiration, 'free-breathing');
      assert.deepEqual(calls, ['runAutoStripMeasure:mitral-inflow:']);
    } finally {
      useSimStore.setState({ startPresetView });
    }
  });

  it('measures as acquired only a frozen image of the action\'s view and modality, never the comparison flows', () => {
    const at = (modality: ImagingModality, bestViewId: string) =>
      ({ acquisition: { modality }, view: { bestViewId } }) as unknown as SimOutput;
    const spec = AUTO_MEASURE_SPECS;
    assert.equal(measuresAcquiredImage(spec['mitral-ea'], at('pw', 'a4c'), true), true);
    assert.equal(measuresAcquiredImage(spec['mitral-ea'], at('pw', 'a4c'), false), false, 'live');
    assert.equal(measuresAcquiredImage(spec['mitral-ea'], at('pw', 'a5c'), true), false, 'another view');
    assert.equal(measuresAcquiredImage(spec['mitral-ea'], at('2d', 'a4c'), true), false, 'another modality');
    assert.equal(measuresAcquiredImage(spec['mitral-ea'], null, true), false);
    assert.equal(measuresAcquiredImage(spec['plax-all'], at('2d', 'plax'), true), true);
    assert.equal(measuresAcquiredImage(spec['lvot-vti'], at('pw', 'a5c'), true), true);
    assert.equal(measuresAcquiredImage(spec['tr-vmax'], at('cw', 'rv-focused'), true), false);
    assert.equal(measuresAcquiredImage(spec['lvot-peak-velocity'], at('cw', 'a5c'), true), false);
    assert.equal(measuresAcquiredImage(spec['ivc-full'], at('2d', 'subcostal-ivc'), true), false);
    // the frozen TDI strip does not say which annulus it sampled: «e′ lat» after «e′ sept» re-places the gate
    assert.equal(measuresAcquiredImage(spec['tdi-lateral'], at('tdi', 'a4c'), true), false);
    assert.equal(measuresAcquiredImage(spec['tdi-septal'], at('tdi', 'a4c'), true), false);
  });

  it('guards secondary views, CMM TAPSE, wide A4C RV/RA, and cross-target strip contamination in measuresAcquiredImage', () => {
    const spec = AUTO_MEASURE_SPECS;
    const frame = (
      modality: ImagingModality,
      bestViewId: string,
      opts: { sectorDeg?: number; gate?: SimOutput['gate']; probe?: ReturnType<typeof useSimStore.getState>['probe'] } = {},
    ) =>
      ({
        acquisition: {
          modality,
          probe: opts.probe,
          settings: opts.sectorDeg !== undefined ? { sectorDeg: opts.sectorDeg } : undefined,
        },
        view: { bestViewId },
        gate: opts.gate ?? null,
      }) as unknown as SimOutput;
    const lineGate = (lineStructures: number[]): SimOutput['gate'] => ({
      thetaRad: 0,
      depthCm: 8,
      structure: 0,
      tissue: 0,
      flowPresent: true,
      flowAngleDeg: 10,
      lineStructures,
    });
    const sampleGate = (
      structure: number,
      peakFlowStructure?: number,
      pwEjection?: NonNullable<SimOutput['gate']>['pwEjection'],
    ): SimOutput['gate'] => ({
      thetaRad: 0,
      depthCm: 8,
      structure,
      peakFlowStructure,
      pwEjection,
      tissue: 0,
      flowPresent: true,
      flowAngleDeg: 10,
      lineStructures: [],
    });

    // 1. Practice 2D actions stay strictly 2D (never reuse frozen Color Doppler)
    for (const id of ['plax-all', 'lv-a4c', 'lv-a2c', 'la-a4c', 'la-a2c', 'rv-2d', 'ra-area'] as const) {
      assert.equal(
        measuresAcquiredImage(spec[id], frame('color', spec[id].targetViewId, { sectorDeg: 100 }), true),
        false,
        `${id} must not reuse Color in Practice`,
      );
    }

    // 2. Secondary A4C for RV 2D and RA area requires sectorDeg >= 100 (80° still auto-acquires rv-focused)
    for (const id of ['rv-2d', 'ra-area'] as const) {
      assert.equal(measuresAcquiredImage(spec[id], frame('2d', 'rv-focused', { sectorDeg: 80 }), true), true, `${id} primary rv-focused at 80°`);
      assert.equal(measuresAcquiredImage(spec[id], frame('2d', 'a4c', { sectorDeg: 80 }), true), false, `${id} A4C 80° rejected`);
      assert.equal(measuresAcquiredImage(spec[id], frame('2d', 'a4c', { sectorDeg: 95 }), true), false, `${id} A4C 95° rejected`);
      assert.equal(measuresAcquiredImage(spec[id], frame('2d', 'a4c'), true), false, `${id} A4C unknown sector rejected`);
      assert.equal(measuresAcquiredImage(spec[id], frame('2d', 'a4c', { sectorDeg: 100 }), true), true, `${id} A4C 100° accepted`);
    }

    // 3. Secondary A4C TDI for rv-s-prime blocks mitral septal/lateral e′ strips and allows tricuspid annulus
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c', { gate: sampleGate(Structure.TricuspidAnnulus) }), true), true);
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c', { gate: sampleGate(Structure.RvWall) }), true), true);
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c', { gate: sampleGate(Structure.RaWall, Structure.TricuspidAnnulus) }), true), true);
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c', { gate: sampleGate(Structure.LvWallSeptal) }), true), false, 'septal e′ blocked');
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c', { gate: sampleGate(Structure.LvWallLateral) }), true), false, 'lateral e′ blocked');
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c', { gate: sampleGate(Structure.MitralAnnulus) }), true), false, 'mitral annulus blocked');
    assert.equal(measuresAcquiredImage(spec['rv-s-prime'], frame('tdi', 'a4c'), true), false, 'missing gate blocked');

    // 4. TAPSE on secondary A4C: 2D/Color re-acquires (80° cuts lateral annulus); frozen M-mode/CMM trusts tricuspid gateOnTarget even at 80° (while blocking MAPSE and cmm-vp)
    const tricuspidLine = lineGate([Structure.RvWall, Structure.TricuspidAnnulus, Structure.RaWall]);
    const mapseLine = lineGate([Structure.LvCavity, Structure.LvWallLateral, Structure.MitralAnnulus, Structure.LaCavity]);
    const vpLine = lineGate([Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior, Structure.LaCavity]);
    assert.equal(measuresAcquiredImage(spec.tapse, frame('2d', 'a4c', { sectorDeg: 80 }), true), false, 'A4C 2D 80° re-acquires');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('2d', 'a4c', { sectorDeg: 100 }), true), false, 'A4C 2D 100° re-acquires (not a strip)');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('m-mode', 'rv-focused', { sectorDeg: 80 }), true), true, 'primary rv-focused M-mode at 80°');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('cmm', 'rv-focused', { sectorDeg: 80, gate: tricuspidLine }), true), true, 'primary rv-focused CMM at 80°');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('m-mode', 'a4c', { sectorDeg: 80, gate: tricuspidLine }), true), true, 'A4C M-mode 80° with valid tricuspid gate reuses strip');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('cmm', 'a4c', { sectorDeg: 80, gate: tricuspidLine }), true), true, 'A4C CMM 80° with valid tricuspid gate reuses strip');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('m-mode', 'a4c', { sectorDeg: 100, gate: tricuspidLine }), true), true, 'A4C M-mode 100° with tricuspid gate accepted');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('m-mode', 'a4c', { sectorDeg: 80, gate: mapseLine }), true), false, 'MAPSE blocked at 80°');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('m-mode', 'a4c', { sectorDeg: 100, gate: mapseLine }), true), false, 'MAPSE blocked at 100°');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('cmm', 'a4c', { sectorDeg: 80, gate: vpLine }), true), false, 'cmm-vp blocked at 80°');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('m-mode', 'a4c', { sectorDeg: 80 }), true), false, 'A4C M-mode without gate blocked');
    assert.equal(measuresAcquiredImage(spec.tapse, frame('cmm', 'rv-focused'), true), false, 'CMM without gate blocked');

    // 5. Secondary A3C PW for lvot-vti requires LVOT gate (honoring pwEjection.structure like evaluateCapture)
    assert.equal(measuresAcquiredImage(spec['lvot-vti'], frame('pw', 'a3c', { gate: sampleGate(Structure.Lvot) }), true), true);
    assert.equal(measuresAcquiredImage(spec['lvot-vti'], frame('pw', 'a3c', { gate: sampleGate(Structure.LvCavity, Structure.Lvot) }), true), true);
    assert.equal(
      measuresAcquiredImage(
        spec['lvot-vti'],
        frame('pw', 'a3c', { gate: sampleGate(Structure.LvCavity, Structure.LvCavity, { structure: Structure.Lvot, flowAngleDeg: 12 }) }),
        true,
      ),
      true,
      'pwEjection.structure === Lvot accepted even when structure/peakFlowStructure are LvCavity',
    );
    assert.equal(
      measuresAcquiredImage(
        spec['lvot-vti'],
        frame('pw', 'a3c', { gate: sampleGate(Structure.LvCavity, Structure.LvCavity, { structure: Structure.LvCavity, flowAngleDeg: 12 }) }),
        true,
      ),
      false,
      'pwEjection.structure !== Lvot rejected',
    );
    assert.equal(
      measuresAcquiredImage(
        spec['lvot-vti'],
        frame('pw', 'a3c', { gate: sampleGate(Structure.Lvot, Structure.Lvot, { structure: Structure.MitralAnterior, flowAngleDeg: 12 }) }),
        true,
      ),
      false,
      'pwEjection.structure overrides raw structure when non-LVOT',
    );
    assert.equal(measuresAcquiredImage(spec['lvot-vti'], frame('pw', 'a3c', { gate: sampleGate(Structure.MitralAnterior) }), true), false);
    assert.equal(measuresAcquiredImage(spec['lvot-vti'], frame('pw', 'a3c'), true), false);

    // 6. Secondary A3C CW keeps av-vti and mitral-mean-gradient strictly disjoint (including HOCM-SAM AV-CW touching MitralAnterior)
    const avLine = lineGate([Structure.LvCavity, Structure.Lvot, Structure.AorticValve, Structure.AorticRoot]);
    const hocmAvLine = lineGate([Structure.LvCavity, Structure.MitralAnterior, Structure.Lvot, Structure.AorticRoot, Structure.AscendingAorta]);
    const mvLine = lineGate([Structure.LvCavity, Structure.MitralAnterior, Structure.LaCavity]);
    assert.equal(measuresAcquiredImage(spec['av-vti'], frame('cw', 'a3c', { gate: avLine }), true), true);
    assert.equal(measuresAcquiredImage(spec['av-vti'], frame('cw', 'a3c', { gate: hocmAvLine }), true), true);
    assert.equal(measuresAcquiredImage(spec['av-vti'], frame('cw', 'a3c', { gate: mvLine }), true), false, 'mitral CW blocked for av-vti');
    assert.equal(measuresAcquiredImage(spec['av-vti'], frame('cw', 'a3c'), true), false);
    assert.equal(measuresAcquiredImage(spec['mitral-mean-gradient'], frame('cw', 'a3c', { gate: mvLine }), true), true);
    assert.equal(measuresAcquiredImage(spec['mitral-mean-gradient'], frame('cw', 'a3c', { gate: avLine }), true), false, 'AV CW blocked for mitral gradient');
    assert.equal(measuresAcquiredImage(spec['mitral-mean-gradient'], frame('cw', 'a3c', { gate: hocmAvLine }), true), false, 'HOCM-SAM AV CW blocked for mitral gradient');
    assert.equal(measuresAcquiredImage(spec['mitral-mean-gradient'], frame('cw', 'a3c'), true), false);
  });

  it('tracks ra focus in oneClickAim so rv-2d and ra-area never reuse each other’s app-aimed plane', async (t) => {
    const original = useSimStore.getState();
    const rvPreset = original.probe;
    const raFocused = { ...rvPreset, rotationDeg: rvPreset.rotationDeg - 10 };
    t.mock.method(frameBus, 'request', async (req: Parameters<typeof frameBus.request>[0]) => {
      if (req.kind === 'canonicalControl' && req.viewId === 'rv-focused' && req.focus === 'ra') {
        return { kind: req.kind, control: raFocused };
      }
      return null;
    });
    const deps = stubDeps([]);
    deps.runAutoRaArea = async () => ({ ok: true, areaCm2: 17.4 } as never);
    const onRv = (frameId: number) => {
      const hud = makeHud({ frameId, timeS: frameId * 0.08, phase: (frameId % 10) / 10 });
      useHudStore.getState().setHud({ ...hud, view: { ...hud.view!, bestViewId: 'rv-focused' } });
    };
    let n = 10;
    onRv(n);
    const stopPump = startPump(() => onRv(++n));
    try {
      const res = await runGuidedAutoMeasure('ra-area', undefined, deps);
      assert.equal(res.ok, true, res.message);

      const frozenRv = (probe: typeof rvPreset, viewId = 'rv-focused', sectorDeg = 80) =>
        ({
          acquisition: { modality: '2d', probe, settings: { sectorDeg } },
          view: { bestViewId: viewId },
          gate: null,
        }) as unknown as SimOutput;

      // App-aimed RA plane: reusable for ra-area, blocked for rv-2d and lv-a4c
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['ra-area'], frozenRv(raFocused), true), true);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['rv-2d'], frozenRv(raFocused), true), false);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['lv-a4c'], frozenRv(raFocused, 'a4c', 100), true), false);

      // App-aimed default RV/A4C preset: blocked for ra-area and la-a4c, allowed for rv-2d on A4C 100° (RV/LV basal ratio)
      resetOneClickAim({ pose: rvPreset, focus: 'default' });
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['ra-area'], frozenRv(rvPreset, 'rv-focused'), true), false);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['ra-area'], frozenRv(rvPreset, 'a4c', 100), true), false);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['rv-2d'], frozenRv(rvPreset, 'rv-focused'), true), true);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['rv-2d'], frozenRv(rvPreset, 'a4c', 100), true), true);

      // App-aimed LA plane: blocked for rv-2d and ra-area too
      resetOneClickAim({ pose: rvPreset, focus: 'la' });
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['ra-area'], frozenRv(rvPreset, 'a4c', 100), true), false);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['rv-2d'], frozenRv(rvPreset, 'a4c', 100), true), false);
    } finally {
      stopPump();
      resetOneClickAim();
      useSimStore.setState(original);
    }
  });

  it('tells exam learners to resume and reacquire when sectorDeg was widened on a frozen clipped cine', async () => {
    const original = useSimStore.getState();
    try {
      const base = makeHud();
      useSimStore.setState({
        mode: 'exam',
        frozen: true,
        settings: { ...original.settings, sectorDeg: 100 },
      });
      useHudStore.getState().setHud({
        ...base,
        frozen: true,
        acquisition: {
          ...base.acquisition!,
          settings: { ...original.settings, sectorDeg: 80 },
        },
      });

      const warn = examChamberWarning('sector-clipped', 'Amplía el sector.');
      assert.match(warn, /80°/);
      assert.match(warn, /100°/);
      assert.match(warn, /Reanuda/);

      // Unchanged sector or live image keeps the original detector message
      useSimStore.setState({ settings: { ...original.settings, sectorDeg: 80 } });
      assert.equal(examChamberWarning('sector-clipped', 'Amplía el sector.'), 'Amplía el sector.');
      useSimStore.setState({ frozen: false, settings: { ...original.settings, sectorDeg: 100 } });
      assert.equal(examChamberWarning('sector-clipped', 'Amplía el sector.'), 'Amplía el sector.');

      // End-to-end through runGuidedAutoMeasure('rv-2d') in exam mode
      useSimStore.setState({ frozen: true, settings: { ...original.settings, sectorDeg: 100 } });
      const deps = stubDeps([]);
      deps.runAutoChamberVolume = async () => ({
        ok: false,
        chamber: 'rv',
        reason: 'sector-clipped',
        message: 'La pared libre del VD queda cortada.',
      });
      const res = await runGuidedAutoMeasure('rv-2d', undefined, deps);
      assert.equal(res.ok, false);
      assert.match(res.message, /80°.*100°/);
      assert.equal(useSimStore.getState().frozen, true);
    } finally {
      useSimStore.setState(original);
    }
  });

  it('supports immediate cancellation while waiting for view transition', async () => {
    const calls: string[] = [];
    const deps = stubDeps(calls);
    useSimStore.setState({
      modality: 'pw',
      startPresetView: (viewId: string) => {
        useSimStore.setState({
          presetAnim: {
            from: useSimStore.getState().probe,
            to: useSimStore.getState().probe,
            startMs: 0,
            durationMs: 5000,
            viewId,
          },
        });
      },
    });

    const promise = runGuidedAutoMeasure('rv-2d', undefined, deps);
    setImmediate(() => cancelGuidedAutoMeasure());
    const res = await promise;
    assert.equal(res.ok, false);
    assert.equal(res.cancelled, true);
    assert.equal(calls.length, 0);
  });

  it('rejects a clipped atrium in exam and waits for the new depth and a complete beat in practice', async () => {
    const calls: number[] = [];
    const st = useSimStore.getState();
    const settings = st.settings;
    const setDepth = (depthCm: number) => useSimStore.setState({ settings: { ...settings, depthCm } });
    const deps = stubDeps([]);
    deps.runAutoLaVolume = async () => {
      const depth = useSimStore.getState().settings.depthCm;
      calls.push(depth);
      return depth === 16
        ? { ok: false, reason: 'insufficient-depth', message: 'Aumenta la profundidad.' }
        : { ok: true, areaCm2: 25.7, volumeMl: 85 } as never;
    };
    const onA4c = (frameId: number, timeS: number, depthCm: number) => {
      const h = makeHud();
      useHudStore.getState().setHud({ ...h, frameId, timeS, view: { ...h.view!, bestViewId: 'a4c' },
        acquisition: { ...h.acquisition!, settings: { ...settings, depthCm } } });
    };
    try {
      setDepth(16);
      useSimStore.setState({ mode: 'exam', frozen: true });
      onA4c(10, 1, 16);
      const denied = await runGuidedAutoMeasure('la-a4c', undefined, deps);
      assert(!denied.ok);
      assert.equal(useSimStore.getState().settings.depthCm, 16);
      assert(useSimStore.getState().frozen);
      useSimStore.setState({ mode: 'sandbox' });
      const run = runGuidedAutoMeasure('la-a4c', undefined, deps);
      await new Promise(r => setTimeout(r, 0));
      assert.equal(useSimStore.getState().settings.depthCm, 18);
      onA4c(20, 4.0, 16); // late HUD delivery from the previous acquisition
      onA4c(21, 4.1, 18);
      onA4c(22, 4.5, 18);
      assert.deepEqual(calls, [16, 16]);
      onA4c(35, 5.2, 18);
      assert((await run).ok);
      assert.deepEqual(calls, [16, 16, 18]);

      // A learner can set the deeper acquisition before pressing Auto on a frozen old frame.
      useSimStore.setState({ frozen: true });
      onA4c(40, 6, 16);
      const preselected = runGuidedAutoMeasure('la-a4c', undefined, deps);
      await new Promise(r => setTimeout(r, 0));
      assert.deepEqual(calls, [16, 16, 18]);
      onA4c(41, 6.1, 18);
      onA4c(60, 7.2, 18);
      assert((await preselected).ok);
      assert.deepEqual(calls, [16, 16, 18, 18]);
    } finally {
      useSimStore.setState({ settings });
    }
  });

  it('measures the LA in an LA-focused plane of the same view in practice, and a frozen learner image as it is', async t => {
    const original = useSimStore.getState();
    const preset = original.probe;
    const focused = { ...preset, rotationDeg: preset.rotationDeg + 8 };
    const requests: { viewId: string; focus?: string }[] = [];
    t.mock.method(frameBus, 'request', async (req: Parameters<typeof frameBus.request>[0]) => {
      if (req.kind !== 'canonicalControl') return null;
      requests.push({ viewId: req.viewId, focus: req.focus });
      return { kind: req.kind, control: focused };
    });
    const deps = stubDeps([]);
    const measuredAt: number[] = [];
    deps.runAutoLaVolume = async () => {
      measuredAt.push(useSimStore.getState().probe.rotationDeg);
      return { ok: true, volumeMl: 48, areaCm2: 18, cutByDepth: false } as never;
    };
    const onA2c = (frameId: number) => {
      const hud = makeHud({ frameId, timeS: frameId * 0.08, phase: (frameId % 10) / 10 });
      useHudStore.getState().setHud({ ...hud, view: { ...hud.view!, bestViewId: 'a2c' } });
    };
    let n = 10;
    onA2c(n);
    const stopPump = startPump(() => onA2c(++n));
    try {
      const res = await runGuidedAutoMeasure('la-a2c', undefined, deps);
      assert.equal(res.ok, true, res.message);
      assert.deepEqual(requests, [{ viewId: 'a2c', focus: 'la' }]);
      assert.deepEqual(measuredAt, [focused.rotationDeg]);

      // the frozen LA-focused image is the app's: «FEVI A2C» goes back to the LV preset instead of tracing the LV there,
      // and an LV preset image left by «FEVI» is not the LA's either
      const frozenAt = (probe: typeof preset) =>
        ({ acquisition: { modality: '2d', probe }, view: { bestViewId: 'a2c' } }) as unknown as SimOutput;
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['lv-a2c'], frozenAt(focused), true), false);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['la-a2c'], frozenAt(focused), true), true);
      resetOneClickAim({ pose: preset, focus: 'default' });
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['la-a2c'], frozenAt(preset), true), false);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['lv-a2c'], frozenAt(preset), true), true);
      resetOneClickAim();
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['la-a2c'], frozenAt(preset), true), true, 'the learner’s own');

      useSimStore.setState({ probe: preset, frozen: true });
      const own = await runGuidedAutoMeasure('la-a2c', undefined, deps, 'current');
      assert.equal(own.ok, true, own.message);
      assert.equal(requests.length, 1);
      assert.deepEqual(measuredAt, [focused.rotationDeg, preset.rotationDeg]);
    } finally {
      stopPump();
      resetOneClickAim();
      useSimStore.setState(original);
    }
  });

  it('keeps the PLAX cine live until the guided sector retry has acquired the final calipers', async t => {
    const original = useSimStore.getState();
    try {
      useSimStore.setState({ frozen: false, measurements: [] });
      const hud = makeHud();
      const caliper = { measurementId: 'lv-edd', valueCm: 4.2, acquisition: hud.acquisition,
        frameId: 21, beatIndex: 1, rrS: 0.85, phase: 0, timeS: 0.85, viewId: 'plax', viewScore: 94,
        sector: hud.sector, aPx: { x: 80, y: 60 }, bPx: { x: 80, y: 144 },
        gainScore: 90, segmentStructures: [], segmentEndsOutside: [0, 0] };
      let clipped = true;
      t.mock.method(frameBus, 'request', async () => ({ kind: 'autoPlax', result: {
        ok: true, edFrameId: 21, aorticRootClipped: clipped, calipers: [caliper],
      } }));
      assert((await runAutoPlax(() => true, true)).ok);
      assert.equal(useSimStore.getState().frozen, false);
      assert.equal(useSimStore.getState().measurements.length, 0);
      clipped = false;
      assert((await runAutoPlax(() => true, true)).ok);
      assert.equal(useSimStore.getState().frozen, true);
      assert.deepEqual(useSimStore.getState().measurements.map(m => m.measurementId), ['lv-edd']);
    } finally {
      useSimStore.setState(original);
    }
  });

  it('discards a late PLAX caliper before freezing or saving it after cancellation or a patient change', async t => {
    const original = useSimStore.getState();
    try {
      for (const scenario of ['cancel', 'case'] as const) {
        useSimStore.setState({ ...original, mode: 'exam', frozen: false, measurements: [] });
        const acquisition = { ...makeHud().acquisition!, caseId: original.caseId, anatomy: original.anatomy };
        let finish!: () => void;
        const spy = t.mock.method(frameBus, 'request', () => new Promise(resolve => {
          finish = () => resolve({ kind: 'autoPlax', result: {
            ok: true, edFrameId: 1, calipers: [{ acquisition, measurementId: 'lv-edd', valueCm: 4.6 }],
          } });
        }));
        const pending = runGuidedAutoMeasure('plax-all', undefined, { ...stubDeps([]), runAutoPlax });
        if (scenario === 'cancel') cancelGuidedAutoMeasure();
        if (scenario === 'case') useSimStore.setState({ caseId: 'hocm-sam', sessionEpoch: original.sessionEpoch + 1 });
        finish();
        assert.equal((await pending).ok, false);
        assert.equal(useSimStore.getState().frozen, false);
        assert.equal(useSimStore.getState().measurements.length, 0);
        spy.mock.restore();
      }
    } finally {
      useSimStore.setState(original);
    }
  });

  it('readjusts the current frozen TAPSE strip and keeps a historical strip or changed cursor frozen', async () => {
    const original = useSimStore.getState();
    try {
      for (const scenario of ['actual', 'histórica', 'cursor'] as const) {
        useSimStore.setState({ ...original, mode: 'exam', frozen: true, cineOffset: scenario === 'histórica' ? -3 : 0,
          gateDepthCm: 9, modality: 'm-mode', settings: { ...original.settings, depthCm: 16 } });
        const hud = makeHud();
        const strip = { ...hud.strip, kind: 'm-mode' as const, sweepSpeedMmPerS: 50 as const };
        useHudStore.getState().setHud({ ...hud, strip });
        if (scenario === 'cursor') useSimStore.setState({ cursorThetaRad: original.cursorThetaRad + 0.1 });
        const calls: string[] = [];
        const pending = runGuidedAutoMeasure('tapse', undefined, stubDeps(calls));
        if (scenario === 'actual') {
          assert.equal(useSimStore.getState().settings.depthCm, 12);
          assert.equal(useSimStore.getState().frozen, false);
          for (let i = 0; i <= 9; i++) {
            const next = makeHud({ frameId: 2 + i, timeS: i * 0.08, phase: i * 0.1, strip: { ...strip, acquisitionId: 2 } });
            next.acquisition = { ...next.acquisition!, stripAcquisitionId: 2 };
            useHudStore.getState().setHud(next);
          }
          const result = await pending;
          assert.equal(result.ok, true, result.message);
          assert.equal(calls.length, 1);
        } else {
          assert.match((await pending).message, /adquisición anterior/);
          assert.equal(useSimStore.getState().frozen, true);
          assert.equal(calls.length, 0);
        }
      }
    } finally {
      useSimStore.setState(original);
    }
  });

  it('defines all 21 clinical 1-click measurement specs with valid views and modality badges', () => {
    const ids = Object.keys(AUTO_MEASURE_SPECS);
    assert.equal(ids.length, 21);
    assert.equal(AUTO_MEASURE_SPECS['ra-area'].targetViewId, 'rv-focused');
    assert.equal(AUTO_MEASURE_SPECS['mitral-mean-gradient'].targetModality, 'cw');
    assert.equal(AUTO_MEASURE_SPECS['ar-pht'].targetModality, 'cw');
    assert.deepEqual(AUTO_MEASURE_SPECS['ar-pht'].acceptedViews, ['a5c', 'a3c']);
    assert.equal(AUTO_MEASURE_SPECS['lvot-peak-velocity'].targetModality, 'cw');
    for (const spec of Object.values(AUTO_MEASURE_SPECS)) {
      assert.ok(spec.label.length > 0);
      assert.ok(spec.targetViewId.length > 0);
      assert.ok(['2D', 'PW', 'CW', 'TDI', 'M'].includes(spec.modalityBadge));
    }
  });

  it('guards frozen A5C/A3C CW reuse for ar-pht on aortic/LVOT rays and blocks mitral/RV rays', () => {
    const spec = AUTO_MEASURE_SPECS['ar-pht'];
    const frame = (modality: ImagingModality, bestViewId: string, lineStructures?: number[]) =>
      ({
        acquisition: { modality },
        view: { bestViewId },
        gate: lineStructures
          ? { thetaRad: 0, depthCm: 8, structure: 0, tissue: 0, flowPresent: true, flowAngleDeg: 15, lineStructures }
          : null,
      }) as unknown as SimOutput;
    const avLine = [Structure.LvCavity, Structure.Lvot, Structure.AorticValve, Structure.AorticRoot];
    const hocmAvLine = [Structure.LvCavity, Structure.MitralAnterior, Structure.Lvot, Structure.AorticRoot];
    const mvLine = [Structure.LvCavity, Structure.MitralAnterior, Structure.LaCavity];
    const rvLine = [Structure.RvCavity, Structure.TricuspidValve, Structure.RaCavity];

    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a5c', avLine), true), true);
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a3c', avLine), true), true);
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a3c', hocmAvLine), true), true);
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a5c', avLine), false), false, 'live');
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a5c', mvLine), true), false, 'mitral ray on A5C blocked');
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a3c', mvLine), true), false, 'mitral ray on A3C blocked');
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a5c', rvLine), true), false, 'RV ray blocked');
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a5c'), true), false, 'missing gate blocked');
    assert.equal(measuresAcquiredImage(spec, frame('cw', 'a4c', avLine), true), false, 'wrong view blocked');
    assert.equal(measuresAcquiredImage(spec, frame('pw', 'a5c', avLine), true), false, 'wrong modality blocked');
  });

  it('runs 1-click ar-pht cleanly in exam mode and propagates honest refusal without commits', async (t) => {
    const original = useSimStore.getState();
    try {
      let presetCalled = false;
      t.mock.method(frameBus, 'request', async () => null);
      useSimStore.setState({
        mode: 'exam',
        modality: 'cw',
        frozen: true,
        startPresetView: () => {
          presetCalled = true;
        },
      });
      const base = makeHud();
      useHudStore.getState().setHud(
        makeHud({
          frozen: true,
          view: { ...base.view!, bestViewId: 'a3c' },
          strip: { ...base.strip, kind: 'spectral', topValue: 5.0, bottomValue: -0.6 },
        }),
      );

      // 1. Complete AR jet + PHT
      const calls: string[] = [];
      const deps = stubDeps(calls);
      deps.runAutoStripMeasure = async (target) => {
        calls.push(target);
        return {
          ok: true,
          target: 'ar-pht',
          beatIndex: 2,
          vmax: { xPx: 40, velocityMps: 3.96, peakGradientMmHg: 62.7 },
          pht: { peakXPx: 40, peakVelocityMps: 3.96, slopeXPx: 70, slopeVelocityMps: 2.8, dtMs: 620, phtMs: 180 },
        } as never;
      };
      const okRes = await runGuidedAutoMeasure('ar-pht', undefined, deps);
      assert.equal(okRes.ok, true, okRes.message);
      assert.equal(presetCalled, false);
      assert.deepEqual(calls, ['ar-pht']);
      assert.equal(okRes.message, 'IAo CW: Vmáx 3.96 m/s · PHT 180 ms.');

      // 2. Honest refusal on non-AR / mitral contamination
      deps.runAutoStripMeasure = async () => ({
        ok: false,
        target: 'ar-pht',
        reason: 'unconfirmed-aortic-regurgitation',
        message: 'El pico diastólico no corresponde con claridad al chorro de insuficiencia aórtica.',
      });
      const refused = await runGuidedAutoMeasure('ar-pht', undefined, deps);
      assert.equal(refused.ok, false);
      assert.match(refused.message, /insuficiencia aórtica/);
    } finally {
      useSimStore.setState(original);
    }
  });

  it('acquires ar-pht in practice via ar-cw focus, selects best AR window, and measures ar-pht', async (t) => {
    const original = useSimStore.getState();
    const focusedViews: Array<{ viewId: string; focus?: string }> = [];
    const arChecks: string[] = [];
    const probeFor = (viewId: string) => ({
      ...original.probe,
      u: viewId === 'a3c' ? original.probe.u + 1.5 : original.probe.u + 1.0,
    });
    t.mock.method(frameBus, 'request', async (req: Parameters<typeof frameBus.request>[0]) => {
      if (req.kind === 'canonicalControl') {
        focusedViews.push({ viewId: req.viewId, focus: req.focus });
        return { kind: req.kind, control: probeFor(req.viewId), minDepthCm: 16 };
      }
      if (req.kind === 'autoDopplerTarget') {
        return {
          kind: req.kind,
          result: {
            ok: true,
            target: 'av-cw',
            modality: 'cw',
            thetaRad: 0.04,
            rCm: 8.5,
            aorticEjection: { angleDeg: 18.8, signalMps: 1.75 },
            summary: 'OK',
          },
        };
      }
      if (req.kind === 'autoStripScale') {
        return {
          kind: req.kind,
          setup: { scaleMps: 2.85, baselineShiftMps: 2.2, frequencyMHz: 2.5, fits: true, currentFits: true },
        };
      }
      if (req.kind === 'autoTraceBeat') {
        const view = useSimStore.getState().targetViewId ?? 'a5c';
        return {
          kind: req.kind,
          result: {
            ok: true,
            beatIndex: 3,
            vtiCm: 21,
            vmaxMps: view === 'a5c' ? 1.85 : 1.72,
            meanGradientMmHg: 7,
            peakGradientMmHg: 14,
            x0: 10,
            pixelsPerColumn: 1,
            secondsPerColumn: 0.01,
            velocitiesMps: [0, 1.85, 0],
          },
        };
      }
      if (req.kind === 'autoMeasureStrip' && req.target === 'ar-pht') {
        const view = useSimStore.getState().targetViewId ?? 'a5c';
        arChecks.push(view);
        return {
          kind: req.kind,
          result:
            view === 'a3c'
              ? {
                  ok: true,
                  target: 'ar-pht',
                  beatIndex: 3,
                  vmax: { xPx: 40, velocityMps: 3.96, peakGradientMmHg: 62.7 },
                  pht: { peakXPx: 40, peakVelocityMps: 3.96, slopeXPx: 70, slopeVelocityMps: 2.8, dtMs: 620, phtMs: 180 },
                }
              : {
                  ok: true,
                  target: 'ar-pht',
                  beatIndex: 3,
                  vmax: { xPx: 40, velocityMps: 3.7, peakGradientMmHg: 54.8 },
                  pht: null,
                },
        };
      }
      return null;
    });

    const calls: string[] = [];
    const deps = stubDeps(calls);
    deps.runAutoStripMeasure = async (target) => {
      calls.push(`measure:${target}:${useSimStore.getState().targetViewId}`);
      return {
        ok: true,
        target: 'ar-pht',
        beatIndex: 4,
        vmax: { xPx: 40, velocityMps: 3.96, peakGradientMmHg: 62.7 },
        pht: { peakXPx: 40, peakVelocityMps: 3.96, slopeXPx: 70, slopeVelocityMps: 2.8, dtMs: 620, phtMs: 180 },
      } as never;
    };

    let n = 10;
    const stopPump = startPump(() => {
      n++;
      const st = useSimStore.getState();
      const base = makeHud({
        frameId: n,
        timeS: n * 0.08,
        phase: (n % 10) / 10,
        beatIndex: Math.floor(n / 10),
        frozen: st.frozen,
      });
      useHudStore.getState().setHud({
        ...base,
        view: { ...base.view!, bestViewId: st.targetViewId ?? 'a5c' },
        strip: {
          ...base.strip,
          kind: st.modality === 'cw' ? 'spectral' : null,
          acquisitionId: st.modality === 'cw' ? 2 : 1,
          topValue: 5.05,
          bottomValue: -0.65,
          sweepSpeedMmPerS: 50,
        },
        acquisition: {
          ...base.acquisition!,
          modality: st.modality,
          probe: st.probe,
          cursorThetaRad: st.cursorThetaRad,
          gateDepthCm: st.gateDepthCm,
          stripAcquisitionId: st.modality === 'cw' ? 2 : 1,
        },
      });
    });

    try {
      useSimStore.setState({ mode: 'sandbox', modality: '2d', frozen: false });
      const res = await runGuidedAutoMeasure('ar-pht', undefined, deps);
      assert.equal(res.ok, true, res.message);
      assert.deepEqual(focusedViews, [
        { viewId: 'a5c', focus: 'ar-cw' },
        { viewId: 'a3c', focus: 'ar-cw' },
      ]);
      assert.deepEqual(arChecks, ['a5c', 'a3c']);
      assert.ok(!calls.includes('runAutoDopplerTarget:av-cw'), 'reuse the measured AR ray without solving it again');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.04);
      assert.equal(useSimStore.getState().gateDepthCm, 8.5);
      assert.ok(calls.includes('measure:ar-pht:a3c'), `expected A3C winner, got ${JSON.stringify(calls)}`);
      assert.equal(res.message, 'IAo CW: Vmáx 3.96 m/s · PHT 180 ms.');

      // Sequential workflow guard: ar-pht records focus='ar', so clicking av-vti next re-acquires instead of reusing
      // the ar-cw slid plane; conversely, after av-vti (focus='default'), ar-pht re-acquires via focusArCw; a
      // learner-positioned frozen A5C/A3C CW strip at another pose is still reused by both.
      const avLine = {
        thetaRad: 0,
        depthCm: 8.5,
        structure: 0,
        tissue: 0,
        flowPresent: true,
        flowAngleDeg: 18,
        lineStructures: [Structure.LvCavity, Structure.Lvot, Structure.AorticValve, Structure.AorticRoot],
      };
      const frozenCw = (probe: typeof original.probe, viewId: 'a5c' | 'a3c' = 'a3c') =>
        ({
          acquisition: { modality: 'cw', probe },
          view: { bestViewId: viewId },
          gate: avLine,
        }) as unknown as SimOutput;

      const arPose = probeFor('a3c');
      const avPose = probeFor('a5c');
      const learnerPose = { ...original.probe, u: original.probe.u + 0.35 };

      // Right after 1-click ar-pht (oneClickAim = { pose: arPose, focus: 'ar' }):
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['ar-pht'], frozenCw(arPose), true), true);
      assert.equal(
        measuresAcquiredImage(AUTO_MEASURE_SPECS['av-vti'], frozenCw(arPose), true),
        false,
        'av-vti must not reuse ar-pht one-click ar-cw plane',
      );
      assert.equal(
        measuresAcquiredImage(AUTO_MEASURE_SPECS['av-vti'], frozenCw(learnerPose), true),
        true,
        'av-vti still reuses learner-acquired frozen A3C CW strip',
      );

      // Right after 1-click av-vti (records oneClickAim = { pose: avPose, focus: 'default' } inside acquireAorticCwWindow):
      useSimStore.setState({ modality: '2d', frozen: false });
      const avRes = await runGuidedAutoMeasure('av-vti', undefined, deps);
      assert.equal(avRes.ok, true, avRes.message);
      assert.equal(measuresAcquiredImage(AUTO_MEASURE_SPECS['av-vti'], frozenCw(avPose, 'a5c'), true), true);
      assert.equal(
        measuresAcquiredImage(AUTO_MEASURE_SPECS['ar-pht'], frozenCw(avPose, 'a5c'), true),
        false,
        'ar-pht must not reuse av-vti one-click ejection pose',
      );
      assert.equal(
        measuresAcquiredImage(AUTO_MEASURE_SPECS['ar-pht'], frozenCw(learnerPose, 'a5c'), true),
        true,
        'ar-pht still reuses learner-acquired frozen A5C CW strip',
      );
    } finally {
      stopPump();
      resetOneClickAim();
      useSimStore.setState(original);
    }
  });

  it('publishes shared progress across console tabs, renders CaptureBar pill, and auto-cancels on screen/mode/epoch/examFinished changes', async () => {
    const original = useSimStore.getState();
    const seen: Array<ReturnType<typeof getAutoMeasureProgress>> = [];
    const unsub = subscribeAutoMeasureProgress(() => seen.push(getAutoMeasureProgress()));
    try {
      const makeWaiter = () => {
        let resolve!: () => void;
        const deps = stubDeps([]);
        deps.runAutoChamberVolume = () =>
          new Promise((res) => {
            resolve = () =>
              res({
                ok: true,
                chamber: 'rv',
                efPct: 58,
                facPct: 44,
                edAreaCm2: 20,
                esAreaCm2: 11.2,
                ed: { volumeMl: 110 },
                es: { volumeMl: 46 },
                rvBasal: { valueCm: 3.4 },
              } as never);
          });
        return { deps, resolve: () => resolve() };
      };

      // 1. Switching right-console tabs (Vistas / Ajustes / Estudio / Motilidad) keeps the run alive and CaptureBar visible
      useSimStore.setState({ mode: 'exam', examFinished: false, ui: { ...original.ui, screen: 'simulator', consoleTab: 'medir', measureSection: 'medir' } });
      const w1 = makeWaiter();
      const run1 = runGuidedAutoMeasure('rv-2d', undefined, w1.deps);
      assert.equal(isGuidedAutoMeasureRunning(), true);
      assert.equal(getAutoMeasureProgress()?.actionId, 'rv-2d');
      const barHtml = renderToStaticMarkup(createElement(CaptureBar));
      assert.match(barHtml, /capture-bar-auto/);
      assert.match(barHtml, /VD 2D \+ basal/);
      assert.match(barHtml, /Cancelar/);

      // Switch right-console tabs and sub-tabs — must NOT cancel!
      useSimStore.setState({ ui: { ...useSimStore.getState().ui, consoleTab: 'adquirir' } });
      useSimStore.setState({ ui: { ...useSimStore.getState().ui, consoleTab: 'imagen' } });
      useSimStore.setState({ ui: { ...useSimStore.getState().ui, consoleTab: 'medir', measureSection: 'capturas' } });
      useSimStore.setState({ ui: { ...useSimStore.getState().ui, measureSection: 'motilidad' } });
      assert.equal(isGuidedAutoMeasureRunning(), true, 'switching right-console tabs must keep auto-measure running');

      w1.resolve();
      const res1 = await run1;
      assert.equal(res1.ok, true);
      // Task 5: own-image / exam rv-2d toast includes rvBasal when present
      assert.equal(res1.message, 'VD trazado (EDA 20.0 cm², ESA 11.2 cm², FAC 44 %, basal 3.4 cm).');
      assert.equal(isGuidedAutoMeasureRunning(), false);
      assert.equal(getAutoMeasureProgress(), null);
      assert.ok(seen.some((p) => p?.actionId === 'rv-2d') && seen.at(-1) === null);

      // Without rvBasal, exam rv-2d toast cleanly omits basal
      const depsNoBasal = stubDeps([]);
      depsNoBasal.runAutoChamberVolume = async () =>
        ({ ok: true, chamber: 'rv', efPct: 58, facPct: 44, edAreaCm2: 20, esAreaCm2: 11.2, ed: { volumeMl: 110 }, es: { volumeMl: 46 } }) as never;
      const resNoBasal = await runGuidedAutoMeasure('rv-2d', undefined, depsNoBasal);
      assert.equal(resNoBasal.message, 'VD trazado (EDA 20.0 cm², ESA 11.2 cm², FAC 44 %).');

      // 2. Switching to ReportScreen / References, changing mode, bumping sessionEpoch, or finishing exam auto-cancels
      for (const trigger of [
        () => useSimStore.setState({ ui: { ...useSimStore.getState().ui, screen: 'report' } }),
        () => useSimStore.setState({ ui: { ...useSimStore.getState().ui, screen: 'references' } }),
        () => useSimStore.setState({ mode: 'sandbox' }),
        () => useSimStore.setState({ sessionEpoch: useSimStore.getState().sessionEpoch + 1 }),
        () => useSimStore.setState({ examFinished: true }),
      ]) {
        useSimStore.setState({
          mode: 'exam',
          examFinished: false,
          ui: { ...original.ui, screen: 'simulator', consoleTab: 'medir' },
        });
        const w = makeWaiter();
        const pending = runGuidedAutoMeasure('rv-2d', undefined, w.deps);
        assert.equal(isGuidedAutoMeasureRunning(), true);
        trigger();
        assert.equal(isGuidedAutoMeasureRunning(), false);
        assert.equal(getAutoMeasureProgress(), null);
        w.resolve();
        await pending;
      }
    } finally {
      unsub();
      cancelGuidedAutoMeasure();
      useSimStore.setState(original);
    }
  });

  it('passes current to IVC/strip runners and returns cancelled:true without committing on cancel in exam/own-image mode', async (t) => {
    const original = useSimStore.getState();
    try {
      // 1. Exam IVC passes (false, current) and discards late worker result on cancel
      useSimStore.setState({ ...original, mode: 'exam', modality: '2d', frozen: false, measurements: [] });
      let resolveIvc!: () => void;
      const ivcSpy = t.mock.method(
        frameBus,
        'request',
        () =>
          new Promise((resolve) => {
            resolveIvc = () =>
              resolve({
                kind: 'autoIvc',
                result: {
                  ok: true,
                  measurementId: 'ivc-diameter',
                  valueCm: 1.8,
                  acquisition: { ...makeHud().acquisition!, caseId: original.caseId, anatomy: original.anatomy },
                  frameId: 5,
                  beatIndex: 1,
                  phase: 0,
                  timeS: 0.5,
                  viewId: 'subcostal-ivc',
                  viewScore: 95,
                  sector: makeHud().sector,
                  aPx: { x: 100, y: 100 },
                  bPx: { x: 100, y: 136 },
                },
              });
          }),
      );
      const ivcRun = runGuidedAutoMeasure('ivc-full', undefined, { ...stubDeps([]), runAutoIvc });
      cancelGuidedAutoMeasure();
      resolveIvc();
      const ivcRes = await ivcRun;
      assert.equal(ivcRes.ok, false);
      assert.equal(ivcRes.cancelled, true);
      assert.equal(useSimStore.getState().measurements.length, 0, 'cancelled exam IVC must not commit');
      ivcSpy.mock.restore();

      // 2. Exam/own-image strip actions pass current (preserving tdiSite when set, omitting when unset) and cancel cleanly
      for (const [actionId, mod, kind, expectTdiSite] of [
        ['tapse', 'm-mode', 'm-mode', undefined],
        ['tdi-septal', 'tdi', 'spectral', 'septal'],
      ] as const) {
        useSimStore.setState({
          ...original,
          mode: 'exam',
          modality: mod,
          frozen: true,
          gateDepthCm: 9,
          settings: { ...original.settings, depthCm: 12 },
          measurements: [],
        });
        const base = makeHud();
        useHudStore.getState().setHud(
          makeHud({ frozen: true, strip: { ...base.strip, kind, sweepSpeedMmPerS: 50 } }),
        );
        let gotOpts: Parameters<OrchestratorDeps['runAutoStripMeasure']>[1];
        let finishStrip!: () => void;
        const reqSpy = t.mock.method(frameBus, 'request', async () => null);
        const deps = stubDeps([]);
        deps.runAutoStripMeasure = (_target, opts) => {
          gotOpts = opts;
          return new Promise((resolve) => {
            finishStrip = () => resolve({ ok: false, target: _target, reason: 'incomplete-beat', message: 'Error tardío' });
          });
        };
        const run = runGuidedAutoMeasure(actionId, undefined, deps);
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(typeof gotOpts?.current, 'function', `${actionId} passes current guard`);
        assert.equal(gotOpts?.current?.(), true);
        if (expectTdiSite) {
          assert.equal(gotOpts?.tdiSite, expectTdiSite);
        } else {
          assert.equal('tdiSite' in (gotOpts ?? {}), false, 'tdiSite omitted when undefined');
        }
        cancelGuidedAutoMeasure();
        assert.equal(gotOpts?.current?.(), false, 'current() flips false on cancel');
        finishStrip();
        const res = await run;
        assert.equal(res.ok, false);
        assert.equal(res.cancelled, true, `${actionId} returns cancelled:true instead of red error banner`);
        reqSpy.mock.restore();
      }

      // 3. Cancellation during live waitForCompleteStripBeat and during adaptStripForMeasurement returns cancelled:true
      useSimStore.setState({ ...original, mode: 'exam', modality: 'pw', frozen: false });
      const basePw = makeHud();
      useHudStore.getState().setHud(makeHud({ frozen: false, strip: { ...basePw.strip, kind: 'spectral' } }));
      const liveRun = runGuidedAutoMeasure('mitral-ea', undefined, stubDeps([]));
      await new Promise((r) => setImmediate(r));
      cancelGuidedAutoMeasure();
      const liveRes = await liveRun;
      assert.equal(liveRes.ok, false);
      assert.equal(liveRes.cancelled, true, 'cancel during waitForCompleteStripBeat returns cancelled:true');

      useSimStore.setState({ ...original, mode: 'exam', modality: 'pw', frozen: true });
      useHudStore.getState().setHud(makeHud({ frozen: true, strip: { ...basePw.strip, kind: 'spectral' } }));
      let finishScale!: () => void;
      const scaleSpy = t.mock.method(
        frameBus,
        'request',
        () =>
          new Promise((resolve) => {
            finishScale = () => resolve(null);
          }),
      );
      const adaptRun = runGuidedAutoMeasure('mitral-ea', undefined, stubDeps([]));
      await new Promise((r) => setImmediate(r));
      cancelGuidedAutoMeasure();
      finishScale();
      const adaptRes = await adaptRun;
      assert.equal(adaptRes.ok, false);
      assert.equal(adaptRes.cancelled, true, 'cancel during adaptStripForMeasurement returns cancelled:true');
      scaleSpy.mock.restore();

      // 4. Chamber / VTI / mitral-mean-gradient exam actions also return cancelled:true when cancelled mid-flight
      for (const actionId of ['lv-a4c', 'la-a4c', 'ra-area', 'rv-2d', 'lvot-vti', 'mitral-mean-gradient'] as const) {
        const mod: ImagingModality = actionId === 'lvot-vti' ? 'pw' : actionId === 'mitral-mean-gradient' ? 'cw' : '2d';
        useSimStore.setState({ ...original, mode: 'exam', modality: mod, frozen: true });
        const b = makeHud();
        useHudStore.getState().setHud(
          makeHud({ frozen: true, strip: { ...b.strip, kind: mod === '2d' ? null : 'spectral' } }),
        );
        const reqSpy = t.mock.method(frameBus, 'request', async () => null);
        let release!: () => void;
        const waitPromise = () =>
          new Promise<never>((resolve) => {
            release = () => resolve({ ok: false, reason: 'no-frame', message: 'Late error' } as never);
          });
        const deps: OrchestratorDeps = {
          ...stubDeps([]),
          runAutoChamberVolume: waitPromise,
          runAutoLaVolume: waitPromise,
          runAutoRaArea: waitPromise,
          runAutoSpectralVti: waitPromise,
          runAutoStripMeasure: waitPromise,
        };
        const run = runGuidedAutoMeasure(actionId, undefined, deps);
        await new Promise((r) => setImmediate(r));
        cancelGuidedAutoMeasure();
        release();
        const res = await run;
        assert.equal(res.ok, false);
        assert.equal(res.cancelled, true, `${actionId} returns cancelled:true on mid-flight cancel`);
        reqSpy.mock.restore();
      }
    } finally {
      cancelGuidedAutoMeasure();
      useSimStore.setState(original);
    }
  });

  it('uses phaseMarks for early-diastole in ensureViewReady so prolonged IVRT is skipped until mitral opening', () => {
    // Prolonged IVRT (e.g. impaired relaxation / HOCM): mitral opens late at 0.56
    const prolongedIvrt = { mitralOpen: 0.56, eEnd: 0.78, aStart: 0.84 };
    assert.equal(isDesiredPhase('early-diastole', 0.46, prolongedIvrt), false, '0.46 is still in IVRT');
    assert.equal(isDesiredPhase('early-diastole', 0.55, prolongedIvrt), false, '0.55 is still before mitralOpen');
    assert.equal(isDesiredPhase('early-diastole', 0.58, prolongedIvrt), false, 'within 0.03 opening margin');
    assert.equal(isDesiredPhase('early-diastole', 0.62, prolongedIvrt), true, '0.62 is well inside E wave');
    assert.equal(isDesiredPhase('early-diastole', 0.78, prolongedIvrt), true, 'eEnd inclusive');
    assert.equal(isDesiredPhase('early-diastole', 0.82, prolongedIvrt), false, 'after eEnd');

    // Atrial fibrillation / no A wave: aStart = 0 or hasAWave = false still yields a wide early-diastole window capped at 0.96
    const afZeroAStart = { mitralOpen: 0.48, eEnd: 0.92, aStart: 0, hasAWave: false };
    assert.equal(isDesiredPhase('early-diastole', 0.47, afZeroAStart), false, 'AF before mitralOpen');
    assert.equal(isDesiredPhase('early-diastole', 0.51, afZeroAStart), true, 'AF early diastole accepted');
    assert.equal(isDesiredPhase('early-diastole', 0.88, afZeroAStart), true, 'AF late E wave accepted');
    assert.equal(isDesiredPhase('early-diastole', 0.92, afZeroAStart), true, 'AF eEnd inclusive');
    assert.equal(isDesiredPhase('early-diastole', 0.95, afZeroAStart), false, 'AF past eEnd');

    const afLongE = { mitralOpen: 0.48, eEnd: 0.99, aStart: 1, hasAWave: false };
    assert.equal(isDesiredPhase('early-diastole', 0.96, afLongE), true, 'AF capped at 0.96');
    assert.equal(isDesiredPhase('early-diastole', 0.98, afLongE), false, 'AF past 0.96 cap');

    // Tachycardia / short AF beat where mitralOpen >= 0.85 keeps a positive-width window (never collapses to a point)
    const tachyMarks = { mitralOpen: 0.88, eEnd: 0.98, aStart: 0, hasAWave: false };
    assert.equal(isDesiredPhase('early-diastole', 0.86, tachyMarks), false, 'tachycardia IVRT rejected');
    assert.equal(isDesiredPhase('early-diastole', 0.91, tachyMarks), true, 'tachycardia E start accepted');
    assert.equal(isDesiredPhase('early-diastole', 0.95, tachyMarks), true, 'tachycardia E mid accepted');
    assert.equal(isDesiredPhase('early-diastole', 0.97, tachyMarks), false, 'tachycardia past 0.96 cap');

    // Extreme tachycardia fallback (hi < lo) still retains positive width [mitralOpen, min(1, max(hi, mitralOpen + 0.08))]
    const extremeTachy = { mitralOpen: 0.94, eEnd: 0.98, aStart: 0, hasAWave: false };
    assert.equal(isDesiredPhase('early-diastole', 0.93, extremeTachy), false);
    assert.equal(isDesiredPhase('early-diastole', 0.94, extremeTachy), true);
    assert.equal(isDesiredPhase('early-diastole', 0.98, extremeTachy), true);

    // Early A-wave fusion: capped by aStart when hasAWave is true
    const fusedMarks = { mitralOpen: 0.52, eEnd: 0.82, aStart: 0.72, hasAWave: true };
    assert.equal(isDesiredPhase('early-diastole', 0.70, fusedMarks), true);
    assert.equal(isDesiredPhase('early-diastole', 0.75, fusedMarks), false, 'capped by aStart');

    // Fallback to fixed 0.44..0.72 when phaseMarks is absent
    assert.equal(isDesiredPhase('early-diastole', 0.44, null), true);
    assert.equal(isDesiredPhase('early-diastole', 0.72, undefined), true);
    assert.equal(isDesiredPhase('early-diastole', 0.42, null), false);
    assert.equal(isDesiredPhase('early-diastole', 0.74, null), false);
  });

  it('requests autoStripScale with hprf:false when disabling HPRF ghosts during PW auto-measurement', async (t) => {
    const original = useSimStore.getState();
    const scaleReqs: Array<{ target: string; hprf?: boolean }> = [];
    let acqId = 10;
    const reqSpy = t.mock.method(frameBus, 'request', async (req: SimRequest) => {
      if (req.kind === 'autoStripScale') {
        scaleReqs.push({ target: req.target, hprf: req.hprf });
        if (req.hprf === false) {
          return {
            kind: 'autoStripScale' as const,
            setup: { scaleMps: 1.35, baselineShiftMps: 0.95, frequencyMHz: 1.5, fits: true, currentFits: false },
          };
        }
        return {
          kind: 'autoStripScale' as const,
          setup: { scaleMps: 1.35, baselineShiftMps: 0.95, frequencyMHz: 1.5, fits: true, currentFits: true },
        };
      }
      return null;
    });

    const st0 = useSimStore.getState();
    useSimStore.setState({
      ...original,
      mode: 'sandbox',
      modality: 'pw',
      frozen: true,
      settings: { ...st0.settings, frequencyMHz: 2.5 },
      spectral: { ...st0.spectral, hprf: true, scaleMps: 2.0, baselineShiftMps: 0, sweepSpeedMmPerS: 50 },
    });

    let frameId = 1;
    const emitHud = () => {
      frameId++;
      const s = useSimStore.getState();
      if (!s.spectral.hprf && acqId === 10) acqId = 11;
      const base = makeHud({
        frameId,
        timeS: frameId * 0.08,
        phase: (frameId % 10) / 10,
        beatIndex: Math.floor(frameId / 10),
        frozen: s.frozen,
      });
      useHudStore.getState().setHud({
        ...base,
        view: { ...base.view!, bestViewId: 'a4c' },
        strip: {
          ...base.strip,
          kind: 'spectral',
          acquisitionId: acqId,
          topValue: s.spectral.scaleMps + s.spectral.baselineShiftMps,
          bottomValue: -s.spectral.scaleMps + s.spectral.baselineShiftMps,
          sweepSpeedMmPerS: s.spectral.sweepSpeedMmPerS,
          hprfActive: Boolean(s.spectral.hprf),
        },
        acquisition: {
          ...base.acquisition!,
          modality: 'pw',
          probe: s.probe,
          settings: s.settings,
          spectral: s.spectral,
          cursorThetaRad: s.cursorThetaRad,
          gateDepthCm: s.gateDepthCm,
          stripAcquisitionId: acqId,
        },
      });
    };
    emitHud();
    const stopPump = startPump(emitHud);

    try {
      const deps: OrchestratorDeps = {
        ...stubDeps([]),
        runAutoStripMeasure: async () =>
          ({
            ok: true,
            target: 'mitral-inflow',
            beatIndex: 2,
            e: { xPx: 40, velocityMps: 1.75 },
            a: { xPx: 80, velocityMps: 0.7 },
            dt: { peakXPx: 40, peakVelocityMps: 1.75, slopeXPx: 60, slopeVelocityMps: 1.1, dtMs: 180 },
          }) as never,
      };
      const res = await runGuidedAutoMeasure('mitral-ea', undefined, deps, 'current');
      assert.equal(res.ok, true, res.message);
      assert.ok(scaleReqs.length >= 1, 'expected at least one autoStripScale request');
      assert.equal(
        scaleReqs[0]!.hprf,
        false,
        `first autoStripScale when disabling HPRF must request hprf:false, got ${JSON.stringify(scaleReqs[0])}`,
      );
      assert.equal(useSimStore.getState().spectral.hprf, false, 'HPRF must be disabled on store');
      assert.equal(useSimStore.getState().settings.frequencyMHz, 1.5, 'f0 must drop to 1.5 MHz from hprf:false recommendation');
    } finally {
      stopPump();
      reqSpy.mock.restore();
      cancelGuidedAutoMeasure();
      useSimStore.setState(original);
    }
  });
});
