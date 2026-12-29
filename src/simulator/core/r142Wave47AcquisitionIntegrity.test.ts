import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { buildInput } from '@/app/useSimulation';
import { loadCaseById } from '@/cases';
import { Structure } from '@/simulator/anatomy/tissue';
import {
  cancelGuidedAutoMeasure, getAutoMeasureProgress, resetOneClickAim, runGuidedAutoMeasure,
  type AutoMeasureActionId,
} from '@/ui/display/autoMeasureOrchestrator';
import type { FrameAcquisition } from './protocol';
import { SimulatorCore } from './simulatorCore';
import { runBeamChecks } from './wave47BeamChecks';
import { runEcgChecks } from './wave47EcgChecks';
import { runBreathingDopplerChecks, runTorsoChecks } from './wave47TorsoChecks';

const initial = useSimStore.getState();
const request = frameBus.request;
afterEach(() => {
  cancelGuidedAutoMeasure();
  resetOneClickAim();
  useSimStore.setState(initial, true);
  useHudStore.getState().setHud(null);
  frameBus.request = request;
});

function scanner(caseId = 'normal-excellent-window') {
  useSimStore.setState({
    caseId, mode: 'sandbox', anatomy: 'analytic', quality: 'low', rendererBackend: 'procedural',
    modality: '2d', frozen: false, measurements: [],
  });
  const input = () => buildInput({ width: 480, height: 810 });
  const core = new SimulatorCore(loadCaseById(caseId), input());
  const traces: { view: string | null; acquisition: FrameAcquisition; vmax: number }[] = [];
  const failures: string[] = [];
  frameBus.request = async req => {
    const res = core.request(req);
    if (req.kind === 'autoTraceBeat' && req.outflow === 'aortic' && res?.kind === 'autoTraceBeat') {
      if (!res.result.ok) failures.push(res.result.reason);
      else traces.push({
        view: useSimStore.getState().targetViewId,
        acquisition: useHudStore.getState().hud!.acquisition!,
        vmax: res.result.vmaxMps,
      });
    }
    return res;
  };
  let lastRgba: ArrayBuffer | null = null;
  function tick() {
    const s = useSimStore.getState();
    if (s.presetAnim) s.tickPresetAnimation(s.presetAnim.startMs + s.presetAnim.durationMs + 1);
    core.setInput(input());
    const hud = core.step(0.1);
    if (hud) {
      if (lastRgba && lastRgba !== hud.rgba) core.recycle(lastRgba);
      lastRgba = hud.rgba;
      useHudStore.getState().setHud(hud);
    }
  }
  tick();
  function startPump(fn: () => void): () => void {
    let active = true;
    let id: ReturnType<typeof setImmediate> | null = null;
    const run = () => {
      if (!active) return;
      fn();
      if (active) id = setImmediate(run);
    };
    id = setImmediate(run);
    return () => {
      active = false;
      if (id !== null) clearImmediate(id);
    };
  }
  async function measure(action: AutoMeasureActionId) {
    const stop = startPump(tick);
    try {
      const result = await runGuidedAutoMeasure(action);
      const hud = useHudStore.getState().hud!;
      assert.ok(result.ok, action + ' · ' + result.message);
      assert.ok(hud.frozen);
      return hud;
    } finally { stop(); }
  }
  return { core, measure, traces, failures, tick, startPump };
}

test('47 · guided A4C TDI keeps the selected annulus across 2D and the RV-focused transition', async () => {
  const { core, measure, tick } = scanner();
  try {
    const values: number[] = [];
    for (const side of ['septal', 'lateral', 'septal'] as const) {
      if (values.length) {
        useSimStore.getState().setModality('2d');
        tick();
      }
      const hud = await measure(side === 'septal' ? 'tdi-septal' : 'tdi-lateral');
      const septal = side === 'septal';
      const record = useSimStore.getState().measurements.find(m => m.frameId === hud.frameId && m.measurementId === 'e-prime-' + side);
      assert.ok(record);
      assert.equal(hud.view?.bestViewId, 'a4c');
      assert.equal(record.acquisition?.cursorThetaRad, hud.gate?.thetaRad);
      assert.equal(record.acquisition?.gateDepthCm, hud.gate?.depthCm);
      assert.equal(hud.gate?.peakFlowStructure ?? hud.gate?.structure, septal ? Structure.LvWallSeptal : Structure.LvWallLateral);
      assert.ok(Math.abs(record.value - (septal ? 11 : 14)) < 1, String(record.value));
      values.push(record.value);
    }
    assert.ok(values[1]! > Math.max(values[0]!, values[2]!));
    const rv = await measure('rv-s-prime');
    assert.equal(rv.view?.bestViewId, 'rv-focused');
    assert.equal(rv.gate?.peakFlowStructure, Structure.RvWall);
    assert.ok(useSimStore.getState().measurements.some(m => m.measurementId === 'rv-s-prime'));
  } finally { core.dispose(); }
});

test('47 · a valid septal signal cannot be saved as lateral even if the solver mislabels the ray', async () => {
  const { core, tick, startPump } = scanner();
  const send = frameBus.request;
  let substituted = false;
  frameBus.request = async req => {
    if (req.kind !== 'autoDopplerTarget' || req.target !== 'tdi-lateral') return send(req);
    const septal = await send({ ...req, target: 'tdi-septal' });
    assert.ok(septal?.kind === 'autoDopplerTarget' && septal.result.ok);
    substituted = true;
    return { ...septal, result: { ...septal.result, target: 'tdi-lateral' } };
  };
  const stop = startPump(tick);
  try {
    const result = await runGuidedAutoMeasure('tdi-lateral');
    assert.ok(substituted);
    assert.equal(result.ok, false);
    assert.match(result.message, /sitio solicitado/);
    const gate = useHudStore.getState().hud?.gate;
    assert.equal(gate?.peakFlowStructure ?? gate?.structure, Structure.LvWallSeptal);
    assert.deepEqual(useSimStore.getState().measurements, []);
  } finally {
    stop();
    core.dispose();
  }
});

test('47 · severe AS returns from A3C to the measured A5C beam and velocity window', async () => {
  const { core, measure, traces, failures } = scanner('aortic-stenosis-severe');
  try {
    const stop = useSimStore.subscribe((s, previous) => {
      if (s.modality === 'cw' && s.targetViewId === 'a5c' && previous.targetViewId === 'a3c' && traces.length === 2) {
        // Even the first worker input on return must carry the winning gate.
        const winner = traces[0]!.acquisition;
        assert.deepEqual(s.probe, winner.probe);
        assert.equal(s.cursorThetaRad, winner.cursorThetaRad);
        assert.equal(s.gateDepthCm, winner.gateDepthCm);
        assert.deepEqual(s.spectral, winner.spectral);
      }
    });
    try { await measure('av-vti'); } finally { stop(); }
    assert.deepEqual(failures, []);
    assert.deepEqual(traces.map(t => t.view), ['a5c', 'a3c', 'a5c']);
    const [winner, other] = traces;
    assert.ok(winner && other && winner.vmax > other.vmax);
    const peak = useSimStore.getState().measurements.find(m => m.measurementId === 'av-vmax');
    assert.ok(peak?.acquisition && peak.value >= 4.4 && peak.value <= 4.5, String(peak?.value));
    assert.equal(peak.sourceViewId, 'a5c');
    for (const key of ['probe', 'cursorThetaRad', 'gateDepthCm', 'spectral'] as const)
      assert.deepEqual(peak.acquisition[key], winner.acquisition[key], key);
  } finally { core.dispose(); }
});

test('47 · PW mitral to PW LVOT to CW aortic to PW LVOT measures each site', async () => {
  const { core, measure } = scanner();
  try {
    for (const [action, id, mode] of [
      ['mitral-ea', 'mitral-e', 'pw'], ['lvot-vti', 'lvot-vti', 'pw'],
      ['av-vti', 'av-vti', 'cw'], ['lvot-vti', 'lvot-vti', 'pw'],
    ] as const) {
      const hud = await measure(action);
      const record = useSimStore.getState().measurements.find(m => m.frameId === hud.frameId && m.measurementId === id);
      assert.equal(record?.acquisition?.modality, mode);
      assert.equal(record.acquisition.cursorThetaRad, hud.gate?.thetaRad);
      assert.equal(record.acquisition.gateDepthCm, hud.gate?.depthCm);
      if (action === 'lvot-vti') {
        assert.equal(record.acquisition.spectral.gateLengthCm, 0.3);
        assert.ok(record.value > 18 && record.value < 25, String(record.value));
      }
    }
  } finally { core.dispose(); }
});

test('47 · cancelling an outstanding view request or an active glide leaves no timer or late placement', async t => {
  const { core, tick } = scanner();
  const schedule = t.mock.method(globalThis, 'setTimeout');
  const clear = t.mock.method(globalThis, 'clearTimeout');
  try {
    const immediate = await runGuidedAutoMeasure('tdi-lateral', p => {
      if (p?.phaseLabel.startsWith('Cambiando')) cancelGuidedAutoMeasure();
    });
    assert.equal(immediate.cancelled, true);
    assert.equal(useSimStore.getState().presetAnim, null);
    const send = frameBus.request;
    let release!: () => void;
    frameBus.request = async req => {
      if (req.kind === 'canonicalControl') await new Promise<void>(resolve => { release = resolve; });
      return send(req);
    };
    const pending = runGuidedAutoMeasure('tdi-lateral');
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.ok(release);
    cancelGuidedAutoMeasure();
    assert.equal((await pending).cancelled, true);
    const after = useSimStore.getState();
    release();
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(useSimStore.getState(), after);

    frameBus.request = send;
    const glide = runGuidedAutoMeasure('tdi-septal');
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.ok(useSimStore.getState().presetAnim);
    assert.ok(schedule.mock.callCount() > 0);
    cancelGuidedAutoMeasure();
    assert.equal((await glide).cancelled, true);
    const stopped = useSimStore.getState();
    assert.equal(stopped.presetAnim, null);
    assert.equal(getAutoMeasureProgress(), null);
    tick();
    assert.equal(useSimStore.getState(), stopped);
    assert.equal(stopped.modality, '2d');
    assert.deepEqual(stopped.measurements, []);
    for (const timer of schedule.mock.calls)
      assert.ok(clear.mock.calls.some(call => call.arguments[0] === timer.result), 'timer still scheduled');
  } finally { core.dispose(); }
});

test('47 · narrowing the sector and depth aligns the sample, HUD, overlays, frame rate and output', runBeamChecks);
test('47 · ECG stays on the sample clock across fractional ticks and a variable RR boundary', runEcgChecks);
test('47 · free-breathing spectral, CMM and cached CW gate use the acquired heart frame', runBreathingDopplerChecks);
test('47 · 3D follows tidal motion and the exact frozen cine frame outside exams', runTorsoChecks);
