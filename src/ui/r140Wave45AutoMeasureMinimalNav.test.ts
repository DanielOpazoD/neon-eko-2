import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import { buildInput } from '@/app/useSimulation';
import { loadCaseById } from '@/cases';
import { aggregateValidProtocolMeasurement } from '@/education/multiBeat';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput, SimRequest, SimResponse } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { setup } from '@/simulator/doppler/spectral/spectralStripFixture';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { ChamberPhaseBar } from './ChamberPhaseBar';
import { classifyAutoActionNotice, MeasureTab, OneClickAutoHub } from './console/MeasureTab';
import { matchingAutoMeasurements, matchingManualMeasurements } from './console/autoMeasurementSearch';
import { frozenImageSpecs } from './console/measureContext';
import {
  computeStructureStats, cutMapLabelFloor, cutMapLabelRank, frozenCutMapLabel, frozenLabelIds,
  imageHoverAt, labelObstacles, nearestSampleLut, placeLabels, sectionStructures,
} from './cutMap';
import { cancelGuidedAutoMeasure, runGuidedAutoMeasure } from './display/autoMeasureOrchestrator';
import { CaptureBar } from './display/CaptureBar';
import { FrozenMeasureStrip, frozenAutoActionFor } from './display/FrozenMeasureStrip';
import { ImageQuickBarView } from './ImageQuickBar';
import { armManualMeasurement } from './MeasurementPanel';

const initial = useSimStore.getState();
const originalRequest = frameBus.request;
afterEach(() => {
  cancelGuidedAutoMeasure();
  useSimStore.setState(initial, true);
  useHudStore.getState().setHud(null);
  frameBus.request = originalRequest;
});

// Zustand reads the initial snapshot while rendering on the server.
function render(component: () => React.ReactNode, hud: SimOutput, state: Partial<SimStore>) {
  const sim = useSimStore.getInitialState(), display = useHudStore.getInitialState();
  const prev = { ...sim }, prevHud = display.hud;
  try {
    Object.assign(sim, { frozen: hud.frozen, modality: hud.acquisition!.modality, mode: 'sandbox' }, state);
    useHudStore.getState().setHud(hud);
    display.hud = hud;
    return renderToStaticMarkup(createElement(component));
  } finally {
    Object.assign(sim, prev);
    display.hud = prevHud;
  }
}

function frame(viewId: string, modality: SimStore['modality'], ...line: Structure[]): SimOutput {
  const input = baseInput({ modality, frozen: true, sessionEpoch: initial.sessionEpoch, gateDepthCm: 9 });
  const strip = modality !== '2d' && modality !== 'color';
  return {
    frozen: true, timeS: 2, frameId: 60, beatIndex: 2, rrS: 0.8, phase: 0.25,
    cineLength: 40, cineWindow: { startS: 1, endS: 2.5, frameS: 2 },
    acquisition: { ...input, caseId: initial.caseId, anatomy: initial.anatomy, stripAcquisitionId: strip ? 7 : null },
    view: { bestViewId: viewId, score: 94, components: { gain: 0.9 } },
    gate: line.length ? { structure: line[0], lineStructures: line, flowAngleDeg: 8, depthCm: 9 } : null,
    sector: { width: 480, height: 380, apexX: 240, apexY: 10, pxPerCm: 22, depthCm: 16, sectorRad: 1.4 },
    strip: {
      kind: !strip ? null : modality === 'm-mode' ? 'm-mode' : 'spectral',
      x: 0, y: 160, width: 480, height: 200, columns: 480, secondsPerColumn: 2 / 480,
      headTimeS: 2, headColumn: 0, acquisitionId: 7, hasCompleteBeat: true, sweepSpeedMmPerS: 100,
      topValue: modality === 'm-mode' ? 0 : 6, bottomValue: modality === 'm-mode' ? 16 : -6,
    },
  } as unknown as SimOutput;
}

function displayFrame(hud: SimOutput) {
  const a = hud.acquisition!;
  useSimStore.setState({
    mode: 'sandbox', caseId: a.caseId, anatomy: a.anatomy, sessionEpoch: a.sessionEpoch,
    modality: a.modality, patient: a.patient, frozen: hud.frozen, probe: a.probe, settings: a.settings,
    cursorThetaRad: a.cursorThetaRad, gateDepthCm: a.gateDepthCm, spectral: a.spectral, measurements: [],
  });
  useHudStore.getState().setHud(hud);
}

const acquisitions = [
  ['e-prime-septal', 'tdi-septal', frame('a4c', 'tdi', Structure.LvWallSeptal)],
  ['e-prime-lateral', 'tdi-lateral', frame('a4c', 'tdi', Structure.LvWallLateral)],
  ['ivc-diameter', 'ivc-full', frame('subcostal-ivc', '2d')],
  ['ivc-diameter-inspiration', 'ivc-full', frame('subcostal-ivc', '2d', Structure.Ivc)],
  ['tr-vmax', 'tr-vmax', frame('rv-focused', 'cw', Structure.TricuspidValve)],
  ['lvot-peak-velocity', 'lvot-peak-velocity', frame('a5c', 'cw', Structure.LvCavity, Structure.Lvot)],
  ['mr-vti', 'mr-cw', frame('a4c', 'cw', Structure.LaCavity, Structure.MitralPosterior)],
  ['mr-vmax', 'mr-cw', frame('a3c', 'cw', Structure.MitralAnterior, Structure.LaCavity)],
  ['mr-vti', 'mr-cw', frame('a2c', 'cw', Structure.LaCavity)],
  ['tapse', 'tapse', frame('rv-focused', 'm-mode', Structure.TricuspidAnnulus)],
] as const;

test('r140 · frozen actions require matching view, modality and sample or ray, and stay blind in exam', () => {
  for (const [id, action, hud] of acquisitions) {
    const mod = hud.acquisition!.modality;
    const specs = [getMeasurementSpec(id)!];
    const resolve = (h: SimOutput) => frozenAutoActionFor(specs, h, mod, true);
    assert.equal(resolve(hud)?.id, action, id);
    assert.equal(resolve({ ...hud, frozen: false }), null);
    assert.equal(resolve({ ...hud, view: frame('plax', mod).view }), null);
    assert.equal(resolve({ ...hud, gate: frame('a4c', mod, Structure.Lung).gate }), null);
    assert.equal(frozenAutoActionFor(specs, hud, mod, false), null);
    for (const other of ['color', 'cmm', 'pw'] as const) {
      assert.equal(frozenAutoActionFor(specs, frame(hud.view!.bestViewId!, other, Structure.Ivc), other, true), null);
    }
  }
  for (const [id, hud] of [
    ['e-prime-lateral', frame('a4c', 'tdi', Structure.LvWallSeptal)],
    ['e-prime-septal', frame('a4c', 'tdi', Structure.LvWallLateral)],
    ['e-prime-septal', frame('a4c', 'tdi', Structure.MitralAnnulus)],
    ['lvot-peak-velocity', frame('a3c', 'cw', Structure.LvCavity, Structure.MitralPosterior)],
    ['mr-vti', frame('a3c', 'cw', Structure.LvCavity, Structure.MitralAnterior, Structure.AorticValve)],
    ['tr-vmax', frame('a4c', 'cw', Structure.LaCavity)],
  ] as const) {
    assert.equal(frozenAutoActionFor([getMeasurementSpec(id)!], hud, hud.acquisition!.modality, true), null, id);
  }
});

const fitting = { currentFits: true, fits: true, frequencyMHz: 2.5, scaleMps: 0.4, baselineShiftMps: 0.12 };
function measure(req: SimRequest): SimResponse | null {
  if (req.kind === 'autoStripScale') return { kind: req.kind, setup: fitting };
  if (req.kind === 'autoMeasureStrip') {
    const { kind, target } = req;
    const base = { ok: true, beatIndex: 2 } as const;
    if (target === 'tdi-e-prime') return { kind, result: { ...base, target, ePrime: { xPx: 90, velocityMps: -0.08 } } };
    if (target === 'mitral-inflow') return { kind, result: { ...base, target, e: { xPx: 80, velocityMps: 0.8 }, a: null, dt: null } };
    if (target === 'tapse') return { kind, result: { ...base, target, tapseCm: 2, ed: { xPx: 10, depthCm: 9 }, es: { xPx: 70, depthCm: 7 } } };
    if (target === 'tr-vmax' || target === 'lvot-peak-velocity')
      return { kind, result: { ...base, target, peakFraction: 0.8, vmax: { xPx: 90, velocityMps: -3, peakGradientMmHg: 36 } } };
  }
  if (req.kind === 'autoIvc') return { kind: req.kind, result: { ok: false, reason: 'display-clipped', message: 'VCI recortada.' } };
  return null;
}

test('r140 · the overlay keeps even a 16 cm TAPSE and non-optimal fitting scales frozen throughout', async () => {
  for (const [id, action, hud] of acquisitions) {
    if (action === 'mr-cw') continue; // exercised below against the real worker
    displayFrame(hud);
    const calls: SimRequest[] = [];
    frameBus.request = async (req) => { calls.push(req); return measure(req); };
    const start = useSimStore.getState();
    assert.equal(start.settings.depthCm, 16);
    const transitions: string[] = [];
    const stop = useSimStore.subscribe((st) => {
      for (const key of ['frozen', 'probe', 'settings', 'spectral', 'modality', 'patient', 'cursorThetaRad', 'gateDepthCm'] as const)
        if (st[key] !== start[key]) transitions.push(key);
    });
    try {
      const result = await runGuidedAutoMeasure(action, undefined, undefined, 'frozen-in-place');
      assert.deepEqual(transitions, [], action);
      if (action === 'ivc-full') {
        assert.deepEqual(calls, [{ kind: 'autoIvc', respiratoryCine: false }]);
        assert.equal(result.ok, false);
        assert.match(result.message, /recortada/);
      } else {
        assert.ok(result.ok, result.message);
        assert.equal(useSimStore.getState().measurements[0]?.measurementId, id);
      }
    } finally { stop(); }
  }
});

test('r140 · a frozen 2D cava records just its displayed diameter without triggering a sniff', async () => {
  const caseId = 'normal-excellent-window';
  const core = new SimulatorCore(loadCaseById(caseId), baseInput());
  try {
    const preset = core.request({ kind: 'canonicalControl', viewId: 'subcostal-ivc' });
    assert.ok(preset?.kind === 'canonicalControl');
    const input = baseInput({ probe: preset.control, display: { width: 480, height: 810 },
      patient: { ...baseInput().patient, position: 'subcostal-supine' } });
    core.setInput(input);
    core.step(0.05, false);
    core.setInput({ ...input, frozen: true });
    const h = core.step(0.05);
    assert.ok(h?.frozen);
    displayFrame(h);
    assert.match(render(FrozenMeasureStrip, h, { caseId }), /Auto-medir el diámetro de la VCI/);
    frameBus.request = async req => core.request(req);
    const start = useSimStore.getState();
    const stop = useSimStore.subscribe(s => {
      assert.ok(s.frozen && s.patient === start.patient && s.probe === start.probe);
    });
    try {
      const result = await runGuidedAutoMeasure('ivc-full', undefined, undefined, 'frozen-in-place');
      assert.ok(result.ok, result.message);
      assert.deepEqual(useSimStore.getState().measurements.map(m => [m.measurementId, m.frameId]),
        [['ivc-diameter', h.frameId]]);
    } finally { stop(); }
  } finally { core.dispose(); }
});

test('r140 · a clipped frozen TDI refuses without rescaling or restarting', async () => {
  displayFrame(frame('a4c', 'tdi', Structure.LvWallSeptal));
  const requests: string[] = [];
  frameBus.request = async (req) => {
    requests.push(req.kind);
    return { kind: 'autoStripScale', setup: { ...fitting, currentFits: false } };
  };
  const result = await runGuidedAutoMeasure('tdi-septal', undefined, undefined, 'frozen-in-place');
  assert.equal(result.ok, false);
  assert.deepEqual(requests, ['autoStripScale']);
  assert.equal(useSimStore.getState().frozen, true);
  assert.equal(useSimStore.getState().measurements.length, 0);
});

test('r140 · full live PW, TDI, CW and M-mode strips freeze directly without a 2D detour', async () => {
  for (const [action, hud] of [
    ['mitral-ea', frame('a4c', 'pw', Structure.MitralAnterior)],
    ['tdi-septal', frame('a4c', 'tdi', Structure.LvWallSeptal)],
    ['tr-vmax', frame('rv-focused', 'cw', Structure.TricuspidValve)],
    ['tapse', frame('rv-focused', 'm-mode', Structure.TricuspidAnnulus)],
  ] as const) {
    displayFrame({ ...hud, frozen: false });
    frameBus.request = async (req) => measure(req);
    const states = new Set<string>();
    const stop = useSimStore.subscribe((st) => {
      states.add(st.modality);
      if (st.frozen) useHudStore.getState().setHud(hud);
    });
    try {
      const run = runGuidedAutoMeasure(action);
      assert.equal(useSimStore.getState().frozen, true, action);
      const result = await run;
      assert.ok(result.ok, result.message);
      assert.deepEqual([...states], [hud.acquisition!.modality]);
    } finally { stop(); cancelGuidedAutoMeasure(); }
  }
});

test('r140 · incomplete or opposite-side TDI still requires a new aim', async () => {
  for (const complete of [true, false]) {
    const hud = frame('a4c', 'tdi', complete ? Structure.LvWallLateral : Structure.LvWallSeptal);
    hud.strip.hasCompleteBeat = complete;
    displayFrame({ ...hud, frozen: false });
    const run = runGuidedAutoMeasure('tdi-septal');
    assert.equal(useSimStore.getState().modality, '2d');
    cancelGuidedAutoMeasure();
    assert.equal((await run).cancelled, true);
  }
});

test('r140 · real A4C CW strips record MR VTI and an editable peak from the same received envelope', async () => {
  // The functional jet has a longer VTI. Partial aperture filling attenuates its power while preserving peak velocity.
  for (const [caseId, expectedVti, expectedPeak] of [
    ['hfref-severe-mr', 153.3, 4.80], ['mvp-primary-mr', 109, 4.80],
  ] as const) {
    const core = new SimulatorCore(loadCaseById(caseId), baseInput());
    try {
      setup(core, caseId, 'mitral-cw', 'a4c', 480);
      assert.equal(core.step(0.1)?.strip.hasCompleteBeat, false);
      for (let i = 0; i < 15; i++) core.step(0.1, false, { render2d: false });
      const live = core.step(0.1);
      assert.ok(live?.acquisition && live.strip.hasCompleteBeat);
      core.setInput({ ...baseInput(), ...live.acquisition, display: { width: 480, height: 810 }, frozen: true });
      const hud = core.step(0.05);
      assert.ok(hud?.frozen);
      displayFrame(hud);
      const specs = frozenImageSpecs([], hud, true);
      assert.equal(frozenAutoActionFor(specs, hud, 'cw', true)?.id, 'mr-cw');
      assert.match(render(FrozenMeasureStrip, hud, { caseId }), /data-auto-frozen="mr-cw"/);
      const requests: SimRequest[] = [];
      frameBus.request = async (req) => { requests.push(req); return core.request(req); };
      const start = useSimStore.getState();
      let moved = false;
      const stop = useSimStore.subscribe((s) => { moved ||= !s.frozen || s.probe !== start.probe; });
      try {
        const result = await runGuidedAutoMeasure('mr-cw', undefined, undefined, 'frozen-in-place');
        assert.ok(result.ok, result.message);
        assert.ok(!moved);
      } finally { stop(); }
      assert.deepEqual(requests, [{ kind: 'autoTraceBeat', outflow: 'mitral-regurgitation' }]);
      const ms = useSimStore.getState().measurements;
      const trace = ms.find((m) => m.measurementId === 'mr-vti');
      const peak = ms.find((m) => m.measurementId === 'mr-vmax');
      assert.ok(trace && peak && ms.length === 2);
      assert.equal(peak.frameId, hud.frameId);
      assert.equal(peak.beatIndex, trace.beatIndex);
      assert.equal(peak.value, trace.derived?.vmaxMps);
      assert.ok(Math.abs(trace.value - expectedVti) < 6, String(trace.value));
      assert.ok(Math.abs(peak.value - expectedPeak) < 0.12, String(peak.value));
      const strip = hud.strip;
      const velocities = trace.geometry.map(({ y }) =>
        strip.topValue + (y - strip.y) / strip.height * (strip.bottomValue - strip.topValue));
      const measured = summarizeEnvelope(velocities, strip.secondsPerColumn);
      assert.ok(Math.abs(measured.vtiCm - trace.value) < 1e-6);
      assert.ok(Math.abs(measured.vmaxMps - peak.value) < 1e-6);
      assert.deepEqual(peak.geometry, [trace.geometry[velocities.indexOf(Math.min(...velocities))]]);
    } finally { core.dispose(); }
  }
});

for (const [scenario, invert] of [
  ['after a narrow CW acquisition', false],
  ['with a fresh inverted spectrum', true],
] as const) {
  test(`r140 · Practice one-click MR records VTI and Vmax ${scenario}`, async () => {
    const caseId = 'hfref-severe-mr';
    const core = new SimulatorCore(loadCaseById(caseId), baseInput());
    try {
      const preset = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(preset?.kind === 'canonicalControl');
      useSimStore.setState({
        mode: 'sandbox', caseId, probe: preset.control, modality: '2d', quality: 'low', rendererBackend: 'procedural',
        spectralByMode: invert ? {} : { cw: { scaleMps: 1.5, baselineShiftMps: 0.9, wallFilterMps: 0.09, gainDb: 0 } },
      });
      useSimStore.getState().setSpectral({ invert, sweepSpeedMmPerS: 100 });
      const failures: string[] = [];
      frameBus.request = async req => {
        const res = core.request(req);
        if (res?.kind === 'autoTraceBeat' && !res.result.ok) failures.push(res.result.reason);
        return res;
      };
      let active = true;
      let pumpId: ReturnType<typeof setImmediate> | null = null;
      const tick = () => {
        if (!active) return;
        core.setInput(buildInput({ width: 480, height: 810 }));
        const hud = core.step(0.1);
        if (hud) useHudStore.getState().setHud(hud);
        if (active) pumpId = setImmediate(tick);
      };
      pumpId = setImmediate(tick);
      try {
        const result = await runGuidedAutoMeasure('mr-cw');
        assert.ok(!failures.includes('clipped-envelope'), failures.join(', '));
        assert.ok(result.ok, result.message);
      } finally {
        active = false;
        if (pumpId !== null) clearImmediate(pumpId);
      }
      const { measurements } = useSimStore.getState();
      const trace = aggregateValidProtocolMeasurement(measurements, 'mr-vti')?.latest;
      const peak = aggregateValidProtocolMeasurement(measurements, 'mr-vmax')?.latest;
      assert.ok(trace && peak && measurements.length === 2);
      assert.ok(Math.abs(trace.value - 153.3) < 6, String(trace.value));
      assert.ok(Math.abs(peak.value - 4.80) < 0.12, String(peak.value));
      assert.equal(peak.beatIndex, trace.beatIndex);
      assert.equal(peak.value, trace.derived?.vmaxMps);
      const spectral = trace.acquisition!.spectral;
      assert.equal(spectral.invert, invert);
      assert.equal(spectral.scaleMps, 5);
      assert.equal(spectral.baselineShiftMps, invert ? 2.5 : -2.5);
      assert.equal(spectral.wallFilterMps, 0.2);
      assert.equal(spectral.sweepSpeedMmPerS, 50);
    } finally { core.dispose(); }
  });
}

test('r140 · an off-axis MR jet cannot be rescued by a well aligned inflow', async () => {
  const h = frame('a4c', 'cw', Structure.LaCavity, Structure.MitralPosterior);
  h.gate!.phaseAngleDeg = { systole: 38, diastole: 4 };
  displayFrame(h);
  const result = await runGuidedAutoMeasure('mr-cw', undefined, undefined, 'frozen-in-place');
  assert.equal(result.ok, false);
  assert.match(result.message, /fuera de eje/);
  assert.equal(useSimStore.getState().frozen, true);
  assert.deepEqual(useSimStore.getState().measurements, []);
});

test('r140 · blind CW offers the same controls and neutral refusal even on an unrelated ray', async () => {
  const h = frame('a4c', 'cw', Structure.TricuspidValve);
  const row = (hud: SimOutput) => render(MeasureTab, hud, { mode: 'exam' })
    .match(/<div class="exam-auto-row">.*?<\/div>/)?.[0];
  const html = row(h);
  assert.ok(html);
  assert.match(html, /Auto VTI \/ Vmáx IM/);
  assert.equal(row(frame('a3c', 'cw', Structure.LaCavity)), html);
  assert.doesNotMatch(html, /A[2345]C|PISA|cuello|sístole|3D/);
  displayFrame(h);
  useSimStore.setState({ mode: 'exam' });
  for (const reason of ['unconfirmed-mitral-regurgitation', 'no-flow', 'incomplete-beat', 'clipped-envelope'] as const) {
    frameBus.request = async () => ({ kind: 'autoTraceBeat', result: {
      ok: false, reason, message: 'Localiza el cuello en A4C durante la sístole.',
    } });
    const result = await runGuidedAutoMeasure('mr-cw');
    assert.equal(result.ok, false);
    assert.doesNotMatch(result.message, /A4C|cuello|sístole/);
  }
  assert.doesNotMatch(render(MeasureTab, h, { mode: 'exam' }), /data-tip="[^"]*(?:Fase:|A4C|PISA|cuello)/);
  assert.doesNotMatch(render(MeasureTab, h, { mode: 'exam', activeMeasurementId: 'mr-vti', activeTool: 'auto-vti' }),
    /capture-hint|A4C|PISA|Sístole/);
  assert.deepEqual(useSimStore.getState().measurements, []);
  assert.equal(render(FrozenMeasureStrip, h, { mode: 'exam' }), '');
});

test('blind Auto-VTI preserves the frozen strip and keeps progress, notices and saved traces neutral until debrief', async () => {
  const blind = { mode: 'exam', examFinished: false } as const;
  const hints = /\bA[2345]C\b|mitral|aórtic|\bVAo\b|\bTSVI\b|\bIM(?!\p{L})|ángulo|técnica|muestra|esperada/iu;
  for (const actionId of ['lvot-vti', 'av-vti', 'mr-cw', 'mitral-mean-gradient'] as const) {
    const hud = frame('a4c', actionId === 'lvot-vti' ? 'pw' : 'cw', Structure.TricuspidValve);
    displayFrame(hud);
    useSimStore.setState(blind);
    const velocitiesMps = [0, -0.4, -0.75, -1, -0.88, -0.6, -0.3, 0];
    const secondsPerColumn = 8 * hud.strip.secondsPerColumn;
    const result = {
      ok: true, velocitiesMps, secondsPerColumn, x0: 40, pixelsPerColumn: 8, beatIndex: 2,
      ...summarizeEnvelope(velocitiesMps, secondsPerColumn),
    } as const;
    frameBus.request = async req => {
      if (req.kind === 'autoTraceBeat') return { kind: req.kind, result };
      if (req.kind === 'autoMeasureStrip' && req.target === 'mitral-mean-gradient') return {
        kind: req.kind, result: { ...result, target: req.target, fillingTimeS: 7 * result.secondsPerColumn, rrS: hud.rrS },
      };
      if (req.kind === 'autoMeasureStrip' && req.target === 'mitral-pht') return {
        kind: req.kind, result: {
          ok: true, target: req.target, beatIndex: 2, e: { xPx: 50, velocityMps: 2 }, meanGradientMmHg: 10,
          pht: { peakXPx: 50, peakVelocityMps: 2, slopeXPx: 130, slopeVelocityMps: 1, dtMs: 667, phtMs: 193, mvaCm2: 1.14 },
        },
      };
      return measure(req); // The scale recommendation differs greatly from the displayed scale.
    };
    const start = useSimStore.getState();
    const bars: string[] = [];
    const run = await runGuidedAutoMeasure(actionId, p => {
      if (p) bars.push(render(CaptureBar, hud, blind));
    });
    assert.ok(run.ok, run.message);
    const state = useSimStore.getState();
    for (const key of ['frozen', 'probe', 'settings', 'spectral', 'modality', 'cursorThetaRad', 'gateDepthCm'] as const)
      assert.equal(state[key], start[key], key);
    assert.match(bars.join(''), /VTI auto/);
    assert.doesNotMatch(bars.join(''), hints);
    for (const ok of [true, false]) {
      const response = { ok, message: 'Vista A4C, velocidad esperada 2 m/s.' };
      const notice = classifyAutoActionNotice(response, { level: 'invalid', detail: 'Ángulo mitral' }, { actionId, showIdentity: false });
      assert.equal(notice.kind, ok ? 'ok' : 'err');
      assert.doesNotMatch(notice.text, hints);
      assert.equal(classifyAutoActionNotice(response, null, { actionId, showIdentity: true }).text, response.message);
    }
    const measurements = state.measurements;
    const saved = measurements.find(m => m.kind === 'vti')!;
    assert.ok(saved?.userAssisted);
    if (actionId === 'mitral-mean-gradient') {
      assert.deepEqual(measurements.map(m => m.measurementId), ['mitral-vti', 'mitral-e', 'mitral-pht']);
      assert.equal(measurements.at(-1)!.derived?.meanGradientMmHg, undefined);
    }
    const list = (examFinished: boolean) => render(MeasureTab, hud, { ...blind, examFinished, measurements }).split('class="measure-list"')[1]!;
    assert.match(list(false), />VTI</);
    assert.doesNotMatch(list(false), hints);
    assert.ok(list(true).includes(saved.label));
    const armed = { ...blind, activeTool: 'auto-vti', activeMeasurementId: saved.measurementId } as const;
    assert.doesNotMatch(render(CaptureBar, hud, armed), /inicio del flujo|fin del flujo/);
    assert.doesNotMatch(render(CaptureBar, hud, armed) + render(MeasureTab, hud, armed), hints);
    if (actionId === 'av-vti') {
      const worksheet = (examFinished: boolean) => render(MeasureTab, hud, {
        ...blind, examFinished, ui: { ...state.ui, measureSection: 'capturas' },
        measurements: measurements.map(m => ({ ...m, technique: null })),
      });
      assert.doesNotMatch(worksheet(false), hints);
      assert.match(worksheet(true), /Gradiente medio aórtico/);
    }
  }
});

test('r140 · VCS stays hoverable on apical four-chamber cuts and labelled in both subcostal views', () => {
  const live = baseInput();
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  const width = 295, height = 215;
  try {
    for (const viewId of ['a4c', 'rv-focused', 'subcostal-4c', 'subcostal-ivc']) {
      const subcostal = viewId.startsWith('subcostal-');
      const preset = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(preset?.kind === 'canonicalControl');
      core.setInput({
        ...live, probe: preset.control,
        patient: { ...live.patient, position: subcostal ? 'subcostal-supine' : 'left-lateral' },
      });
      const frame = core.step(1 / 30);
      assert.ok(frame?.structure.length, viewId);
      const p = frame.polar;
      const map = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 0 }, width, height, false);
      const lut = nearestSampleLut(p, map);
      const ids = frozenLabelIds(sectionStructures(frame.structure, p.samples));
      const stats = computeStructureStats(lut, ids, width);
      const labels = placeLabels(
        stats, lut, ids, width, cutMapLabelFloor(width, height, true),
        (text) => ({ w: text.length * 6.2 + 5, h: 17 }), new Set([Structure.Svc]),
        frozenCutMapLabel, cutMapLabelRank, labelObstacles(map, p.depthCm),
      );
      assert.equal(labels.some((l) => l.text === 'VCS'), subcostal, viewId);
      const k = ids.indexOf(Structure.Svc);
      assert.ok(k >= 0, viewId);
      assert.equal(imageHoverAt(frame.structure, p.samples, k).id, Structure.Svc, viewId);
      core.recycle(frame.rgba);
    }
  } finally {
    core.dispose();
  }
});

test('r140 · docked Sniff follows the VCI gate in live 2D, and only the skin window in exam', () => {
  const sniff = (activeViewId: string, overrides: Partial<SimStore> = {}, docked = true) =>
    renderToStaticMarkup(createElement(ImageQuickBarView, {
      docked, s: { ...initial, mode: 'sandbox', modality: '2d', frozen: false,
        probe: { ...initial.probe, u: 0, v: -9 }, targetViewId: null, activeViewId, ...overrides },
    }));
  const ivc = 'subcostal-ivc';
  assert.match(sniff(ivc), /aria-label="Sniff \(VCI\)"/);
  assert.doesNotMatch(sniff('subcostal-4c'), /Sniff/);
  assert.doesNotMatch(sniff(ivc, {}, false), /Sniff/);
  assert.doesNotMatch(sniff(ivc, { frozen: true }), /Sniff/);
  for (const modality of ['color', 'm-mode', 'tdi', 'pw', 'cw', 'cmm'] as const)
    assert.doesNotMatch(sniff(ivc, { modality }), /Sniff/);
  const blind = sniff(ivc, { mode: 'exam' });
  assert.equal(blind, sniff('subcostal-4c', { mode: 'exam' }));
  assert.match(blind, /Sniff/);
  assert.doesNotMatch(blind, /VCI|subcostal|A4C/);
});

function simpsonPair(hud: SimOutput): Measurement[] {
  const view = hud.view!.bestViewId;
  return ['lv-edv-simpson', 'lv-esv-simpson'].map((measurementId, i) => ({
    id: view + measurementId, measurementId, jointCaptureId: 'pair-' + view, sourceViewId: view,
    kind: 'volume', modality: '2d', units: 'mL', label: measurementId, value: i ? 46 : 115,
    viewScore: 90, frameId: hud.frameId + 10 * i, timeS: hud.timeS + 0.3 * i, phase: i ? 0.36 : 0,
    beatIndex: 2, acquisition: hud.acquisition, captureSector: hud.sector, imageQualityScore: 90,
    geometry: [{ x: 180, y: 120 }, { x: 220, y: 120 }, { x: 200, y: 240 }],
    derived: { longAxisCm: 8.2, areaCm2: 32 }, referenceGuidelineIds: [], userAssisted: true,
    createdAt: '2026-12-28T00:00:00Z',
  }));
}

test('r140 · Simpson chains only a missing plane in practice. Only exam keeps the measurements drawer', () => {
  for (const [view, next] of [['a4c', 'a2c'], ['a2c', 'a4c']] as const) {
    const h = frame(view, '2d');
    const measurements = simpsonPair(h);
    const bar = render(ChamberPhaseBar, h, { measurements });
    assert.ok(bar.includes('→ ' + next.toUpperCase()), bar);
    assert.ok(bar.includes('data-auto-next="lv-' + next + '"'));
    assert.doesNotMatch(render(ChamberPhaseBar, h, { mode: 'exam', measurements }), /A[24]C|data-auto-next/);
    assert.doesNotMatch(render(ChamberPhaseBar, h, {
      measurements: [...measurements, ...simpsonPair(frame(next, '2d'))],
    }), /data-auto-next/);
    assert.doesNotMatch(render(MeasureTab, h, { measurements }), /Mediciones tomadas|measure-subtabs|quick-study-strip|Motilidad VI/);
    assert.match(render(MeasureTab, h, { mode: 'exam', measurements }), /Mediciones tomadas \(2\)/);
  }
});

test('r140 · manual search results are one-click protocol tools even when VC also matches VCI', () => {
  assert.equal(matchingAutoMeasurements('').length, 20);
  assert.ok(!matchingAutoMeasurements('VTI').includes('mr-cw'));
  assert.ok(matchingAutoMeasurements('VTI IM', { includeMrCw: true }).includes('mr-cw'));
  for (const [query, ids] of [
    ['PISA', ['mr-pisa-radius', 'tr-pisa-radius', 'ar-pisa-radius']], ['derrame', ['pericardial-effusion']],
    ['VC', ['mr-vena-contracta', 'ar-vena-contracta']], ['TRIV', ['ivrt']],
    ['MAPSE', ['mapse']], ['Vp', ['cmm-vp']],
  ] as const) {
    assert.deepEqual(matchingManualMeasurements(query).sort(), [...ids].sort());
    const html = renderToStaticMarkup(createElement(OneClickAutoHub, {
      measurements: [], modality: '2d', currentViewId: 'a4c', displayedFrameId: null, cineWindow: null,
      showViewFeedback: true, showIdentity: true, measureAtSample: false, truth: null, closed: false,
      runningActionId: null, initialQuery: query, onRun: () => {}, onInspect: () => {},
    }));
    assert.match(html, />Manual</);
    assert.doesNotMatch(html, /Ninguna medida/);
    for (const id of ids) {
      assert.ok(html.includes('data-manual-action="' + id + '"'));
      const spec = getMeasurementSpec(id)!;
      armManualMeasurement(spec);
      const state = useSimStore.getState();
      assert.equal(state.activeMeasurementId, id);
      assert.equal(state.activeTool, spec.tool);
      assert.ok(spec.modalities.includes(state.modality));
    }
  }
  assert.deepEqual(matchingManualMeasurements(''), []);
});
