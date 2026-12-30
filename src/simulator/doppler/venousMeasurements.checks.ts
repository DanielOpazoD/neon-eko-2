import assert from 'node:assert/strict';
import test from 'node:test';
import { useHudStore, useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { hasInvalidTechnique } from '@/education/multiBeat';
import { deriveCalculations } from '@/education/report';
import { reportSections } from '@/education/reportSections';
import { truthFor } from '@/education/scoring/scoring';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { velocityReadingMps } from '@/simulator/measurements/stripPoint';
import type { Measurement } from '@/simulator/measurements/types';
import { stepProbe } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { frozenImageSpecs } from '@/ui/console/measureContext';
import { recomputeEditedMeasurement } from '@/ui/display/measurementEdit';
import { computeLivePreview } from '@/ui/display/measurementPreview';
import { handleMeasurementToolClick } from '@/ui/display/measurementTools';

type Point = { x: number; y: number };

function capture(hud: SimOutput, id: string, ...points: Point[]) {
  const original = useSimStore.getState();
  const previousHud = useHudStore.getState().hud;
  try {
    useSimStore.setState({ mode: 'sandbox', modality: 'pw', frozen: true, measurements: [] });
    original.setActiveMeasurement(id);
    const pending = { points: [] };
    for (const p of points) handleMeasurementToolClick(p, 1, hud, pending, () => {});
    const m = useSimStore.getState().measurements.at(-1)!;
    assert.equal(m?.measurementId, id);
    return m;
  } finally {
    useSimStore.setState(original, true);
    useHudStore.getState().setHud(previousHud);
  }
}

function edit(hud: SimOutput, m: Measurement, point: Point, vertex = 0) {
  const change = recomputeEditedMeasurement(m, vertex, point, hud, {
    phaseMarks: hud.acquisition!.phaseMarks, lvLengthCm: null, color: hud.acquisition!.color,
  });
  assert.ok(change);
  return { ...m, ...change.patch };
}

// 2 seconds, one 5 ms column per pixel. Velocity trials support both signs.
// Durations have support inside the interval and blank baseline endpoints.
function spectral(id: string, invert = false) {
  const spec = getMeasurementSpec(id)!;
  const marks = {
    ejectionStart: 0.1, ejectionEnd: 0.42, tricuspidOpen: 0.46, mitralOpen: 0.5, eEnd: 0.75,
    aStart: 0.86, aEnd: 1.025, hasAWave: true,
  };
  const samples = new Uint8Array(400 * 200);
  if (spec.kind === 'time') {
    const bin = (id === 'pv-ar-duration') !== invert ? 125 : 75;
    for (let i = 173; i < (id === 'pv-ar-duration' ? 213 : 205); i++) samples[i * 200 + bin] = 1;
  } else {
    for (let i = 0; i < 400; i++) for (const bin of [65, 75, 125, 135]) samples[i * 200 + bin] = 1;
  }
  return {
    frozen: true, frameId: 7, phase: 0.2, beatIndex: 8, rrS: 1, timeS: 8.2,
    sector: { width: 400, height: 300 },
    strip: {
      kind: 'spectral', x: 0, y: 300, width: 400, height: 200, topValue: 1, bottomValue: -1,
      columns: 400, headColumn: 0, headTimeS: 8.2, secondsPerColumn: 0.005, acquisitionId: 2,
    },
    view: { bestViewId: spec.views[0], score: 88, components: { gain: 1 } },
    gate: { structure: spec.placement!.structures[0], lineStructures: [], flowPresent: true, flowAngleDeg: 5 },
    stripEvidence: {
      samples, marksByBeat: { 7: marks, 8: marks },
      phase: Float32Array.from({ length: 400 }, (_, i) => (i % 200) / 200),
      beatIndex: Uint32Array.from({ length: 400 }, (_, i) => i < 200 ? 7 : 8),
    },
    acquisition: {
      modality: 'pw', spectral: { invert }, phaseMarks: marks, patient: { respiration: 'expiration' },
    },
  } as unknown as SimOutput;
}

test('signed venous and aortic velocities survive inversion, placement and vertex dragging', () => {
  for (const [id, x, sign] of [
    ['pv-s', 50, 1], ['pv-ar', 187, -1], ['hv-s', 50, -1], ['hv-s', 50, 1],
    ['hv-d', 120, 1], ['hv-d', 120, -1], ['hv-ar', 187, 1],
    ['ao-desc-edv', 199, 1], ['ao-abd-edv', 199, -1], ['ao-abd-edv', 199, 1],
  ] as const) for (const invert of [true, false]) {
    const hud = spectral(id, invert);
    const at = (y: number) => ({ x: x + 0.5, y: 400 - (invert ? -sign : sign) * y });
    const m = capture(hud, id, at(25));
    assert.equal(m.value, sign * 0.25);
    assert.equal(m.derived?.gradientMmHg, undefined);
    assert.equal(m.technique?.score, 1, id + JSON.stringify(m.technique));
    assert.equal(computeLivePreview('velocity', id, [], at(25), hud, 'pw')?.label, m.value.toFixed(2) + ' m/s');
    const moved = edit(hud, m, at(35));
    assert.ok(Math.abs(moved.value - sign * 0.35) < 1e-8);
    assert.equal(moved.technique?.score, 1);
    const wrong = edit(hud, m, { ...at(25), x: x < 80 ? 120.5 : 50.5 });
    assert.ok(hasInvalidTechnique(wrong), id);
    const flipped = edit(hud, m, at(-25));
    assert.equal(flipped.value, -m.value);
    assert.equal(hasInvalidTechnique(flipped), !['hv-s', 'hv-d', 'ao-abd-edv'].includes(id));
  }
  assert.equal(velocityReadingMps('tr-vmax', -2.5), 2.5);
});

test('a real oblique abdominal PW gate reports sustained reversal separately from a single reversed point', () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const initial = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
  const probe = stepProbe({ ...initial, v: -12 }, { tiltDeg: -23, rockDeg: -23 });
  const input = baseInput({ modality: 'pw', probe, gateDepthCm: 14, display: { width: 480, height: 460 } });
  Object.assign(input.settings, { depthCm: 18, focusCm: 14, frequencyMHz: 2, harmonics: false });
  Object.assign(input.spectral, { wallFilterMps: 0.01, scaleMps: 0.85 });
  const core = new SimulatorCore(c, input);
  try {
    for (let i = 0; i < 25; i++) core.step(0.05, false);
    core.setInput({ ...input, frozen: true });
    const hud = core.step(0)!;
    const { phase, samples } = hud.stripEvidence!;
    const bins = samples.length / phase.length;
    const col = phase.findIndex((p, i) => p > 0.975 &&
      samples.subarray(i * bins + bins / 2, (i + 1) * bins).includes(1));
    assert.ok(col >= 0);
    const bin = samples.subarray(col * bins, (col + 1) * bins).lastIndexOf(1);
    const point = { x: hud.strip.x + (col + 0.5) * hud.strip.width / phase.length,
      y: hud.strip.y + (bin + 0.5) * hud.strip.height / bins };
    assert.equal(hud.gate?.abdominalAntegradeSign, 1);
    assert.equal(frozenImageSpecs([], hud, true)[0]?.id, 'ao-abd-edv');
    const m = capture(hud, 'ao-abd-edv', point);
    assert.ok(m.value < 0);
    assert.equal(hasInvalidTechnique(m), false, JSON.stringify(m.technique));
    assert.ok(m.technique?.findings.some(f => f.code === 'alignment' && f.level === 'warn'));
    const reversal = (value: Measurement) => deriveCalculations([value]).find(r => r.id === 'ao-abd-reversal');
    assert.match(reversal(m)?.value ?? '', /holodiastólica/);
    assert.match(reversal(m)?.qualityNote ?? '', /IAo grave/);
    assert.equal(reportSections([m], deriveCalculations([m]), null, false)[0]!.id, 'aorta');
    const partial = { ...hud, stripEvidence: { ...hud.stripEvidence!, samples: samples.slice() } };
    partial.stripEvidence!.samples.fill(0, 0, col * bins);
    const single = edit(partial, m, point);
    assert.equal(reversal(single)?.value, 'Inversión telediastólica');
    assert.equal(reversal({ ...m, value: -m.value }), undefined);
    const backward = { ...m, value: -m.value, derived: { ...m.derived, antegradeSign: -1 } };
    assert.match(reversal(backward)?.value ?? '', /holodiastólica/);
    const thoracic = { ...hud, gate: { ...hud.gate!, abdominalAntegradeSign: null } };
    assert.ok(hasInvalidTechnique(capture(thoracic, 'ao-abd-edv', point)));
  } finally {
    core.dispose();
  }
});

test('hepatic report distinguishes systolic blunting, TR reversal and expiratory D loss', () => {
  const hud = spectral('hv-s');
  assert.deepEqual(frozenImageSpecs([], hud, true).map(s => s.id), ['hv-s', 'hv-d', 'hv-ar']);
  assert.deepEqual(frozenImageSpecs([], hud, false), []);
  assert.deepEqual(frozenImageSpecs([], { ...hud, gate: { ...hud.gate!, structure: Structure.Ivc } }, true), []);
  const s = capture(hud, 'hv-s', { x: 40.5, y: 425 });
  const d = capture(hud, 'hv-d', { x: 118.5, y: 435 });
  const finding = (id: string, ...ms: Measurement[]) => deriveCalculations(ms).find(r => r.id === id);
  assert.match(finding('hv-sd-ratio', s, d)?.qualityNote ?? '', /atenuada/);
  const tr = edit(hud, s, { x: 40.5, y: 375 });
  assert.match(finding('hv-sd-ratio', tr, d)?.qualityNote ?? '', /IT grave/);
  const inverted = edit(hud, d, { x: 118.5, y: 375 });
  assert.match(finding('hv-d-variation', inverted)?.value ?? '', /invertida en espiración/);
  const inspiratory = spectral('hv-d');
  inspiratory.acquisition!.patient.respiration = 'inspiration';
  const inspD = capture(inspiratory, 'hv-d', { x: 318.5, y: 435 });
  assert.match(finding('hv-d-variation', { ...d, value: -0.05 }, inspD)?.value ?? '', /menor en espiración/);
  assert.match(finding('hv-d-variation', inverted, inspD)?.qualityNote ?? '', /taponamiento/);
  const free = spectral('hv-d');
  free.acquisition!.patient.respiration = 'free-breathing';
  free.strip.headTimeS = 9.4;
  const freeExp = capture(free, 'hv-d', { x: 118.5, y: 375 });
  const freeInsp = capture(free, 'hv-d', { x: 318.5, y: 435 });
  assert.match(finding('hv-d-variation', freeExp, freeInsp)?.value ?? '', /invertida en espiración/);
  assert.equal(reportSections([tr, d], deriveCalculations([tr, d]), null, false)[0]!.id, 'right');
});

test('real hepatic PW has negative antegrade S/D, positive Ar and expiratory D reversal in tamponade', () => {
  for (const tamponade of [false, true]) {
    const c = loadCaseById(tamponade ? 'pericardial-effusion-tamponade' : 'normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const probe = stepProbe(canonicalControl(getViewTarget('subcostal-4c'), heart, thorax), { tiltDeg: -22 });
    const input = baseInput({ modality: 'pw', probe, cursorThetaRad: (tamponade ? -18 : -26) * Math.PI / 180,
      gateDepthCm: tamponade ? 8 : 6.8, display: { width: 480, height: 380 } });
    Object.assign(input.spectral, { scaleMps: 0.8, wallFilterMps: 0.04 });
    const core = new SimulatorCore(c, input);
    try {
      for (let i = 0; i < 25; i++) core.step(0.05, false);
      core.setInput({ ...input, frozen: true });
      const hud = core.step(0)!;
      assert.equal(hud.gate!.structure, Structure.HepaticVein);
      assert.ok(hud.view!.score < 35); // the off-heart plane must still admit a verified hepatic signal
      const marks = hud.acquisition!.phaseMarks;
      const { phase, samples } = hud.stripEvidence!;
      const bins = samples.length / phase.length;
      const wave = (id: string, target: number) => {
        const col = phase.findIndex(p => Math.abs(p - target) < 0.01);
        assert.ok(col >= 0);
        const band = samples.subarray(col * bins, (col + 1) * bins);
        assert.ok(band.includes(1));
        const mid = (band.indexOf(1) + band.lastIndexOf(1)) / 2;
        const m = capture(hud, id, { x: hud.strip.x + (col + 0.5) * hud.strip.width / phase.length,
          y: hud.strip.y + (mid + 0.5) * hud.strip.height / bins });
        assert.equal(hasInvalidTechnique(m), false, JSON.stringify(m.technique));
        return m.value;
      };
      assert.ok(wave('hv-s', 0.25) < 0);
      assert.equal(wave('hv-d', marks.tricuspidOpen! + 0.09) > 0, tamponade);
      assert.ok(wave('hv-ar', (marks.aStart + marks.aEnd) / 2) > 0);
    } finally {
      core.dispose();
    }
  }
});

test('Ar minus A uses two valid PW intervals across the QRS, never velocities or a different study', () => {
  const hud = spectral('pv-ar-duration');
  assert.equal(hud.gate!.structure, Structure.PulmonaryVein);
  const p = (x: number) => ({ x: x + 0.5, y: 400 });
  const ar = capture(hud, 'pv-ar-duration', p(172), p(213));
  const a = capture(spectral('mv-a-duration'), 'mv-a-duration', p(172), p(205));
  const delta = (...ms: Measurement[]) => deriveCalculations(ms).find(r => r.id === 'pv-ar-minus-a');
  assert.equal(ar.technique?.score, 1);
  assert.equal(a.technique?.score, 1);
  assert.ok(Math.abs(delta(ar, a)!.num! - 40) < 1e-6);
  assert.match(delta(ar, a)!.qualityNote ?? '', /telediastólica elevada/);
  const atThreshold = edit(hud, ar, p(211), 1);
  assert.equal(delta(atThreshold, a)!.num, 30);
  assert.equal(delta(atThreshold, a)!.qualityNote, undefined);
  const wrong = edit(hud, ar, p(295), 1);
  assert.ok(hasInvalidTechnique(wrong));
  assert.equal(delta(wrong, a), undefined);
  assert.equal(delta(ar), undefined);
  assert.equal(delta({ ...ar, measurementId: 'pv-ar' }, a), undefined);
  assert.equal(delta({ ...ar, acquisition: { ...ar.acquisition!, sessionEpoch: 1 } },
    { ...a, acquisition: { ...a.acquisition!, sessionEpoch: 2 } }), undefined);
  const report = reportSections([ar, a], deriveCalculations([ar, a]), { sex: 'male' }, false);
  assert.equal(report[0]!.id, 'mitral');
  assert.equal(report[0]!.lines.find(l => l.id === 'pv-ar-minus-a')?.flag, 'alto');
  const truth = computeGroundTruth(loadCaseById('hfpef-concentric-lvh'));
  assert.ok(truthFor('pv-ar', truth)!.value < 0);
  assert.ok(truthFor('pv-ar-duration', truth)!.value - truthFor('mv-a-duration', truth)!.value > 30);
  const af = computeGroundTruth(makeAfTestCase());
  for (const id of ['pv-ar', 'pv-ar-duration', 'mv-a-duration']) assert.equal(truthFor(id, af), null);
  hud.acquisition!.phaseMarks.hasAWave = false;
  assert.ok(hasInvalidTechnique(capture(hud, 'pv-ar-duration', p(172), p(213))));
});

test('atrial intervals require a matching signed band inside the calipers, including on edit', () => {
  for (const id of ['pv-ar-duration', 'mv-a-duration']) for (const invert of [true, false]) {
    const hud = spectral(id, invert);
    const first = { x: 172.5, y: 400 }, last = { x: id === 'pv-ar-duration' ? 213.5 : 205.5, y: 400 };
    const m = capture(hud, id, first, last);
    assert.equal(m.technique?.score, 1);
    hud.acquisition!.spectral.invert = !invert;
    const wrong = edit(hud, m, last, 1);
    assert.ok(wrong.technique?.findings.some(f => f.code === 'polarity' && f.level === 'invalid'));
    hud.stripEvidence!.samples.fill(0);
    const blank = capture(hud, id, first, last);
    assert.ok(blank.technique?.findings.some(f => f.code === 'signal' && f.level === 'invalid'));
    const partner = id === 'pv-ar-duration' ? 'mv-a-duration' : 'pv-ar-duration';
    for (const invalid of [wrong, blank]) {
      assert.equal(deriveCalculations([invalid, { ...m, measurementId: partner }])
        .some(row => row.id === 'pv-ar-minus-a'), false);
    }
  }
});
