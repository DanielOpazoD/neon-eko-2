import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { mergeAutoMeasurement } from '@/app/measurementDedup';
import { aggregateProtocolMeasurement } from '@/education/multiBeat';
import { buildEducationalReport, deriveCalculations, measuredMitralGradient } from '@/education/report';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { Structure } from '@/simulator/anatomy/tissue';
import type { Measurement } from '@/simulator/measurements/types';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { autoVtiGeometry, editedVtiCurve } from './autoVti';
import { handleMeasurementToolClick, runAutoSpectralVti, runAutoStripMeasure } from './measurementTools';
import {
  autoVtiPathOn, deleteAutoVtiKnot, editableVertexCount, hitTestMeasurementVertex, insertAutoVtiKnot,
  recomputeEditedMeasurement,
} from './measurementEdit';
import { stripDeltaS, stripVelocityAtY, stripYForValue } from './measurementGeometry';
import { measurementGeometryOn } from './measurementPlacement';

const initial = useSimStore.getState();
const originalRequest = frameBus.request;
const opts = { phaseMarks: null, lvLengthCm: null, color: initial.color };
const get = useSimStore.getState;
afterEach(() => {
  frameBus.request = originalRequest;
  useSimStore.setState(initial, true);
  useHudStore.getState().setHud(null);
});

type Target = 'lvot-vti' | 'av-vti' | 'mr-vti' | 'mitral-vti' | null;

async function capture(id: Target, exam = false) {
  const modality = id === 'lvot-vti' || !id ? 'pw' : 'cw';
  const inputs = baseInput({ modality, frozen: true, sessionEpoch: initial.sessionEpoch });
  const structure = id === 'av-vti' ? Structure.AorticValve : modality === 'pw' ? Structure.Lvot : Structure.MitralAnterior;
  const strip = {
    kind: 'spectral' as const, acquisitionId: 7, headColumn: 190, headTimeS: 3,
    columns: 480, width: 480, height: 240, x: 10, y: 200, topValue: 4, bottomValue: -6,
    secondsPerColumn: 0.003, aliasing: modality === 'pw',
  };
  // The CW peak is regraded from the acquired spectrum and phase, including
  // support for a correction at 4.8 m/s on the crest column after the wrap.
  const samples = new Uint8Array(480 * 100);
  samples.fill(1, 40, 90);
  const hud = {
    frozen: true, frameId: 80, timeS: 3, phase: 0.25, beatIndex: 4, rrS: 0.8, strip,
    sector: { height: 200 }, view: { bestViewId: 'a3c', score: 95, components: { gain: 0.9 } },
    gate: { structure, lineStructures: [structure], flowAngleDeg: 5, flowPresent: true },
    acquisition: { ...inputs, caseId: initial.caseId, anatomy: initial.anatomy, stripAcquisitionId: 7,
      phaseMarks: { ejectionStart: 0.1, ejectionEnd: 0.4 } },
    stripEvidence: { beatIndex: new Uint32Array(480).fill(3), phase: new Float32Array(480).fill(0.25), samples },
  } as unknown as SimOutput;
  useSimStore.setState({ mode: exam ? 'exam' : 'sandbox', modality, frozen: true, measurements: [] });
  useHudStore.getState().setHud(hud);
  const vmax = id === 'mitral-vti' ? 1.5 : modality === 'pw' ? -1 : -4;
  const velocitiesMps = Array.from({ length: 101 }, (_, i) => i === 100 ? 0 : vmax * Math.sin(Math.PI * i / 100));
  const source = { velocitiesMps, secondsPerColumn: strip.secondsPerColumn, x0: 430.5, pixelsPerColumn: 1 };
  const summary = summarizeEnvelope(velocitiesMps, source.secondsPerColumn);
  const result = { ok: true, ...source, ...summary, beatIndex: 3 } as const;
  frameBus.request = async req => {
    if (req.kind === 'autoTrace') return { kind: req.kind, ...source };
    if (req.kind === 'autoTraceBeat') return { kind: req.kind, result };
    if (req.kind === 'autoMeasureStrip') return { kind: req.kind,
      result: { ...result, target: 'mitral-mean-gradient', rrS: 0.78, fillingTimeS: 0.3 } };
    return null;
  };
  if (id === null) {
    get().setActiveTool('auto-vti');
    const pending = { points: [] };
    for (const x of [440, 60]) handleMeasurementToolClick({ x, y: 310 }, 1, hud, pending, () => {});
    await Promise.resolve();
    assert.equal(get().activeTool, 'none');
  } else if (id === 'mitral-vti') assert.ok((await runAutoStripMeasure('mitral-mean-gradient')).ok);
  else assert.ok((await runAutoSpectralVti(id)).ok);
  const m = get().measurements.find(m => m.kind === 'vti')!;
  assert.equal(m.measurementId, id);
  return { m, hud, source, summary, vmax };
}

for (const id of ['lvot-vti', 'av-vti', 'mr-vti', 'mitral-vti', null] as const) {
  test(`${id ?? 'free auto-vti'} preserves signed samples, then edits the wrapped contour in one update`, async () => {
    const { m, hud, source, summary, vmax } = await capture(id);
    const knots = m.editKnots!;
    assert.ok(editableVertexCount(m) >= 7 && editableVertexCount(m) <= 11);
    assert.equal(m.value, summary.vtiCm);
    assert.equal(m.derived?.meanGradientMmHg, summary.meanGradientMmHg);
    assert.deepEqual(m.originalEnvelope?.velocitiesMps, source.velocitiesMps);
    assert.equal(m.geometry.length, source.velocitiesMps.length);
    for (const i of [0, 25, 50, 75, 100]) assert.ok(knots.includes(m.geometry[i]!));
    for (const [i, k] of knots.entries()) {
      if (i) assert.ok(stripDeltaS(knots[i - 1]!, k, hud.strip) > 0);
      const hit = hitTestMeasurementVertex(k, get().measurements, hud, hud.acquisition!.modality);
      assert.equal(hit?.measurementId, m.id);
      assert.equal(hit?.vertexIndex, i);
      assert.equal(hitTestMeasurementVertex(k, [...get().measurements].reverse(), hud, hud.acquisition!.modality)?.measurementId, m.id);
      assert.equal(recomputeEditedMeasurement(m, i, k, hud, opts), null);
    }
    assert.ok(autoVtiPathOn(m, hud));
    assert.equal(m.value, summary.vtiCm);
    assert.ok(!m.userEdited);
    const index = knots.indexOf(m.geometry[50]!);
    const pt = { x: knots[index]!.x, y: stripYForValue(1.25 * vmax, hud.strip) };
    const edit = recomputeEditedMeasurement(m, index, pt, hud, opts)!;
    let updates = 0;
    const stop = useSimStore.subscribe(s => {
      updates++;
      const peak = s.measurements.find(v => v.autoVtiId === m.id);
      if (id === 'mr-vti' || id === 'av-vti') {
        assert.equal(peak?.value, edit.patch.derived!.vmaxMps);
        assert.deepEqual(peak?.geometry, [pt]);
        assert.equal(peak?.derived?.gradientMmHg, edit.patch.derived!.peakGradientMmHg);
        assert.ok(peak?.userEdited && peak.userAssisted);
      }
    });
    get().updateMeasurement(m.id, edit.patch, edit.linkedPeak);
    stop();
    assert.equal(updates, 1);
    const changed = get().measurements.find(v => v.id === m.id)!;
    assert.ok(changed.userAssisted && changed.userEdited);
    assert.equal(changed.originalEnvelope, m.originalEnvelope);
    assert.equal(changed.beatIndex, 3);
    assert.ok(changed.value > m.value);
    assert.ok(changed.derived!.meanGradientMmHg! > summary.meanGradientMmHg);
    assert.equal(changed.derived!.vmaxMps, Math.abs(vmax * 1.25));
    assert.equal(changed.derived!.peakGradientMmHg, 4 * (vmax * 1.25) ** 2);
    assert.ok(changed.geometry.length > changed.editKnots!.length);
    assert.ok(changed.geometry.every(p => Math.abs(stripVelocityAtY(p.y, hud.strip)) <= Math.abs(1.25 * vmax) + 1e-8));
    if (id) {
      assert.ok(changed.technique && changed.technique !== m.technique);
      const retry = { ...m, id: 'retry' };
      for (const af of [false, true]) {
        const merged = mergeAutoMeasurement([changed], retry, af).measurements;
        assert.ok(merged.includes(changed));
        assert.equal(aggregateProtocolMeasurement(merged, id)?.value, changed.value);
      }
    } else assert.equal(changed.technique, null);
    if (id === 'mitral-vti') {
      assert.ok(Math.abs(changed.derived!.fillingTimeS! - 0.3) < 1e-9);
      assert.equal(measuredMitralGradient([changed])?.value, changed.derived!.meanGradientMmHg);
      hud.stripEvidence!.beatIndex[50] = 4;
      const other = recomputeEditedMeasurement(changed, 1, { ...knots[1]!, y: 270 }, hud, opts)!;
      assert.equal(other.patch.mitralCwRhythm, undefined);
      assert.equal(other.patch.rrS, undefined);
      assert.equal(measuredMitralGradient([{ ...changed, ...other.patch }]), null);
    }
  });
}

test('edited stroke volume, continuity area, gradients and regurgitant volume use the latest contour', async () => {
  const study: Measurement[] = [];
  for (const id of ['lvot-vti', 'av-vti', 'mr-vti'] as const) {
    const { m, hud, vmax } = await capture(id);
    const p = m.geometry[50]!;
    const edit = recomputeEditedMeasurement(m, m.editKnots!.indexOf(p), { ...p, y: stripYForValue(1.2 * vmax, hud.strip) }, hud, opts)!;
    get().updateMeasurement(m.id, edit.patch, edit.linkedPeak);
    study.push(...get().measurements);
  }
  const [lvot, av, , mr, peak] = study;
  const base = { ...lvot!, userAssisted: false, kind: 'linear' as const, technique: null };
  const rows = deriveCalculations([...study,
    { ...base, id: 'd', modality: '2d', measurementId: 'lvot-diameter', value: 2 },
    { ...base, id: 'r', modality: 'color', measurementId: 'mr-pisa-radius', value: 0.9, derived: { aliasingVelocityMps: 0.4 } },
  ]);
  const num = (id: string) => rows.find(r => r.id === id)?.num;
  assert.equal(num('sv-doppler'), Math.PI * lvot!.value);
  assert.equal(num('ava-continuity'), Math.PI * lvot!.value / av!.value);
  assert.equal(num('av-mean-gradient'), av!.derived!.meanGradientMmHg);
  assert.ok(Math.abs(num('mr-rvol-pisa')! - 2 * Math.PI * 0.9 ** 2 * 0.4 / peak!.value * mr!.value) < 1e-9);
});

test('insert on a real segment up to 20, delete down to 3, Shift snaps only the ends to the shifted baseline', async () => {
  const { m, hud } = await capture(null);
  assert.equal(insertAutoVtiKnot(m, { x: 250, y: 320 }, hud, opts), null);
  let trace = m;
  while (editableVertexCount(trace) < 20) {
    const knots = trace.editKnots!;
    const line = autoVtiPathOn(trace, hud)!;
    const point = line.find(p => knots.every(k => Math.abs(p.x - k.x) > 2))!;
    const edit = insertAutoVtiKnot(trace, point, hud, opts)!;
    assert.equal(edit.patch.editKnots!.length, knots.length + 1);
    trace = { ...trace, ...edit.patch };
  }
  assert.equal(insertAutoVtiKnot(trace, trace.geometry[3]!, hud, opts), null);
  while (editableVertexCount(trace) > 3) trace = { ...trace, ...deleteAutoVtiKnot(trace, 1, hud, opts)!.patch };
  assert.equal(deleteAutoVtiKnot(trace, 1, hud, opts), null);
  const shift = { ...opts, shiftKey: true };
  for (const i of [0, 1, 2]) {
    const { x } = trace.editKnots![i]!;
    const edit = recomputeEditedMeasurement(trace, i, { x: x + (i === 0 ? -1 : 1), y: 320 }, hud, shift)!;
    assert.equal(edit.patch.editKnots![i]!.y, i === 1 ? 320 : 296);
  }
});

test('signed cubic and gradient integrate independently of pixels, without a wrap flyback', async () => {
  const { hud, m } = await capture('av-vti');
  const line = [-1, 0, 1].map((v, i) => ({ x: [470, 10, 30][i]!, y: stripYForValue(v, hud.strip) }));
  const result = editedVtiCurve(line, hud.strip, false)!;
  assert.ok(Math.abs(result.summary.vtiCm - 6) < 1e-10);
  assert.ok(Math.abs(result.summary.meanGradientMmHg - 4 / 3) < 1e-10);
  const relative = editedVtiCurve(line, { ...hud.strip, headTimeS: undefined }, false);
  assert.ok(relative && Math.abs(relative.summary.vtiCm - 6) < 1e-10);
  assert.equal(editedVtiCurve(line, { ...hud.strip, columns: 0 }, false), null);
  const resized = { ...hud, strip: { ...hud.strip, width: 720, height: 180 } };
  const knots = measurementGeometryOn(m, resized, m.editKnots)!;
  const a = editedVtiCurve(m.editKnots!, hud.strip, false)!;
  const b = editedVtiCurve(knots, resized.strip, false)!;
  assert.ok(Math.abs(a.summary.vtiCm - b.summary.vtiCm) < 1e-9);
  assert.equal(recomputeEditedMeasurement(m, 2, m.editKnots![4]!, hud, opts), null);
  assert.equal(recomputeEditedMeasurement(m, 2, line[0]!, { ...hud, frozen: false }, opts), null);
  assert.equal(deleteAutoVtiKnot(m, 1, { ...hud, strip: { ...hud.strip, acquisitionId: 88 } }, opts), null);
  assert.equal(autoVtiGeometry({ velocitiesMps: [0, 0, 0], x0: 1, pixelsPerColumn: 1 }, hud.strip), null);
});

test('a drag across the sweep head cannot add an entire sweep, and one frozen strip can hold multiple AF beats', async () => {
  const { hud, m } = await capture('av-vti');
  const editKnots = [195, 196, 197].map(x => ({ x, y: x === 196 ? 340 : 296 }));
  assert.equal(recomputeEditedMeasurement({ ...m, editKnots }, 0, { x: 201, y: 296 }, hud, opts), null);
  const next = { ...m, id: 'next', beatIndex: m.beatIndex! + 1 };
  const held = mergeAutoMeasurement([m], next, true).measurements;
  assert.deepEqual(held.map(b => b.id), [m.id, next.id]);
  assert.equal(aggregateProtocolMeasurement(held, 'av-vti')?.beatCount, 2);
});

test('a direct CW caliper edit detaches the peak and wins over later contour changes', async () => {
  const { m, hud } = await capture('av-vti');
  const peak = get().measurements[1]!;
  const manual = recomputeEditedMeasurement(peak, 0, { x: 16, y: 380 }, hud, opts)!;
  get().updateMeasurement(peak.id, manual.patch);
  const saved = get().measurements[1]!;
  assert.equal(saved.autoVtiId, undefined);
  const edit = deleteAutoVtiKnot(m, 2, hud, opts)!;
  get().updateMeasurement(m.id, edit.patch, edit.linkedPeak);
  assert.equal(get().measurements[1], saved);
});

test('blind exam allows signal edits, regrades Nyquist status privately and rejects edits after finish', async () => {
  const { m, hud } = await capture('lvot-vti', true);
  const edit = recomputeEditedMeasurement(m, 2, { ...m.editKnots![2]!, y: 440 }, hud, opts)!;
  get().updateMeasurement(m.id, edit.patch, edit.linkedPeak);
  const saved = get().measurements;
  assert.ok(saved[0]!.technique?.findings.some(f => f.code === 'aliasing'));
  const blind = buildEducationalReport(saved, null, true);
  assert.equal(blind.rows[0]!.label, 'VTI');
  assert.equal(blind.rows[0]!.technique, null);
  assert.ok(saved[0]!.userEdited && saved[0]!.userAssisted);
  get().finishExam();
  get().updateMeasurement(m.id, deleteAutoVtiKnot(saved[0]!, 2, hud, opts)!.patch);
  assert.equal(get().measurements, saved);
  assert.ok(buildEducationalReport(saved, null, false).rows[0]!.technique);
});

test('endpoint deletion is forbidden, near-duplicate double-clicks are ignored, and edits preserve mitral/lvot provenance', async () => {
  // 1. Endpoint deletion (0 and last) strictly forbidden so baseline anchors cannot float mid-air
  const { m: mv, hud: mvHud } = await capture('mitral-vti');
  assert.equal(deleteAutoVtiKnot(mv, 0, mvHud, opts), null);
  assert.equal(deleteAutoVtiKnot(mv, mv.editKnots!.length - 1, mvHud, opts), null);
  assert.equal(insertAutoVtiKnot(mv, mv.editKnots![2]!, mvHud, opts), null);

  // 2. Editing a verified mitral-vti knot on a freeze frame whose static ray misses leaflets keeps verifiedMitralEnvelope & ΔPm
  const staticMissHud = {
    ...mvHud,
    gate: { ...mvHud.gate, lineStructures: [Structure.LvCavity], flowAngleDeg: 45 },
  } as unknown as SimOutput;
  const mvEdit = recomputeEditedMeasurement(mv, 2, { ...mv.editKnots![2]!, y: mv.editKnots![2]!.y - 4 }, staticMissHud, opts)!;
  assert.ok(!mvEdit.patch.technique?.findings.some(f => f.code === 'placement' && f.level === 'invalid'));
  get().updateMeasurement(mv.id, mvEdit.patch);
  assert.ok((measuredMitralGradient(get().measurements)?.value ?? 0) > 0);

  // 3. Editing an lvot-vti knot captured via pwEjectionView ('a5c') on a diastolic hud.view ('a4c') preserves sourceViewId
  const { m: lvot, hud: lvotHud } = await capture('lvot-vti');
  const rescued = { ...lvot, sourceViewId: 'a5c', viewScore: 88 };
  const diastolicHud = {
    ...lvotHud,
    view: { bestViewId: 'a4c', score: 70, components: { gain: 0.9 } },
  } as unknown as SimOutput;
  const lvotEdit = recomputeEditedMeasurement(rescued, 2, { ...rescued.editKnots![2]!, y: rescued.editKnots![2]!.y + 3 }, diastolicHud, opts)!;
  assert.ok(!lvotEdit.patch.technique?.findings.some(f => f.code === 'view' && f.level === 'invalid'));
});
