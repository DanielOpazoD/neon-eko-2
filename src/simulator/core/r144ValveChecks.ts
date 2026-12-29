import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateCapture, structureAtPixel } from '@/app/measurementCapture';
import { useHudStore, useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { scoreMeasurements } from '@/education/scoring/scoring';
import { aorticOrificeAreaCm2 } from '@/simulator/anatomy/aorticValve';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { polarToPixel } from '@/simulator/renderer/scanConvert';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { recomputeEditedMeasurement } from '@/ui/display/measurementEdit';
import { stripYForValue } from '@/ui/display/measurementGeometry';
import { finalizePendingMeasurement, handleMeasurementToolClick } from '@/ui/display/measurementTools';
import { baseInput } from './baseInput';
import type { SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';

function onFrozenValve(
  id: string, view: 'psax-av' | 'psax-mv' | 'plax',
  check: (core: SimulatorCore, hud: SimOutput, phase: number) => void,
) {
  const original = useSimStore.getState(), previousHud = useHudStore.getState().hud;
  const core = new SimulatorCore(loadCaseById(id), baseInput());
  try {
    const { heart, thorax, tables } = core.models;
    const probe = canonicalControl(getViewTarget(view), heart, thorax);
    const modality = view === 'plax' ? 'm-mode' : '2d';
    const input = baseInput({
      probe, modality, cursorThetaRad: 0.10, display: { width: 800, height: 640 }, needStructure: true,
    });
    core.setInput(input);
    const flow = tables.aorticFlowMlps;
    const peakS = view === 'psax-av'
      ? (flow.indexOf(Math.max(...flow)) + 0.5) * tables.rrS / tables.n
      : tables.timings.mitralOpenS + tables.timings.eAccelS;
    const steps = Math.ceil(peakS / 0.09);
    for (let i = 0; i < steps; i++) core.step(peakS / steps, false);
    core.setInput({ ...input, frozen: true });
    const hud = core.step(0)!;
    assert.equal(hud.view?.bestViewId, view);
    useSimStore.setState({ caseId: id, mode: 'sandbox', modality, frozen: true, measurements: [] });
    check(core, hud, peakS / tables.rrS);
  } finally {
    core.dispose();
    useSimStore.setState(original, true);
    useHudStore.getState().setHud(previousHud);
  }
}

for (const [id, view, measurementId, cx, cy] of [
  ['aortic-stenosis-severe', 'psax-av', 'ava-planimetry', 0.33, 8.25],
  ['mitral-stenosis-severe', 'psax-mv', 'mva-planimetry', 0.04, 8.75],
  ['normal-excellent-window', 'psax-mv', 'mva-planimetry', -0.18, 8.87],
] as const) {
  test(`49 · ${measurementId} measures the open ${view} orifice in ${id} without a Simpson volume`, () => {
    onFrozenValve(id, view, (core, hud, phase) => {
      const spec = getMeasurementSpec(measurementId)!;
      const expected = spec.truth(core.truth)!;
      assert.equal(spec.truth(computeGroundTruth(loadCaseById(id))), expected);
      const { heart, tables } = core.models;
      if (view === 'psax-av') {
        const valves = computeHeartPose(heart, cycleStateAt(tables, phase)).valves;
        assert.ok(Math.abs(expected - aorticOrificeAreaCm2(valves.aortic, valves.root)) < 0.001);
        assert.ok(expected > core.truth.aorticValve.effectiveAreaCm2);
      } else if (id === 'mitral-stenosis-severe') assert.equal(expected, tables.mvEffectiveAreaCm2);
      else assert.ok(expected < tables.mvEffectiveAreaCm2);

      // Radially trace the first leaflet on the acquired polar map, from a known
      // point in the lumen. No area or reference diameter enters the clicks.
      const edges = view === 'psax-av'
        ? [Structure.AorticValve] : [Structure.MitralAnterior, Structure.MitralPosterior];
      const contour = Array.from({ length: 16 }, (_, i) => {
        const theta = i * Math.PI / 8;
        for (let d = 0; d < 2; d += 0.01) {
          const x = cx + d * Math.cos(theta), y = cy + d * Math.sin(theta);
          const p = polarToPixel(hud.sector, Math.hypot(x, y), Math.atan2(x, y));
          if (edges.includes(structureAtPixel(hud, p.x, p.y))) return p;
        }
        // A ray through an open commissure can miss the leaflet.
        return null;
      }).filter(p => p !== null);
      assert.ok(contour.length >= 15);
      useSimStore.getState().setActiveMeasurement(measurementId);
      const pending = { points: [] };
      for (const p of contour) handleMeasurementToolClick(p, 1, hud, pending, () => {});
      assert.ok(finalizePendingMeasurement(hud, pending, () => {}));
      const m = useSimStore.getState().measurements.at(-1)!;
      assert.equal(m.measurementId, measurementId);
      assert.equal(m.kind, 'area');
      assert.equal(m.units, 'cm²');
      assert.equal(m.derived?.discs, undefined);
      assert.ok(Math.abs(m.value / expected - 1) < 0.12, `${m.value} vs ${expected}`);
      assert.equal(m.technique?.score, 1, JSON.stringify(m.technique?.findings));
      const exam = {
        ...loadCaseById(id), requiredMeasurements: [{ measurementId, tolerancePct: spec.tolerancePct }],
      };
      assert.equal(scoreMeasurements(exam, core.truth, [m]).total, 100);
      const offValve = contour.map(p => ({ x: p.x, y: p.y - 3 * hud.sector.pxPerCm }));
      const wrong = evaluateCapture(spec, hud, '2d', hud.acquisition!.phaseMarks, { contour: offValve });
      assert.ok(wrong?.findings.some(f => f.level === 'invalid'));
      const closed = evaluateCapture(spec, hud, '2d', hud.acquisition!.phaseMarks, { contour, phase: 0.02 });
      assert.ok(closed?.findings.some(f => f.code === 'phase' && f.level === 'invalid'));
    });
  });
}

test('49 · PLAX M-mode EPSS follows the anterior tip at E and rejects an edit into the blood pool', () => {
  onFrozenValve('normal-excellent-window', 'plax', (core, hud) => {
    const spec = getMeasurementSpec('epss')!;
    const expected = spec.truth(core.truth)!;
    assert.ok(expected > 0 && expected < 0.7);
    assert.ok(spec.truth(computeGroundTruth(loadCaseById('hfref-severe-mr')))! > 1);
    const { strip, stripEvidence } = hud;
    assert.ok(stripEvidence);
    const col = strip.headColumn - 1;
    const rows = stripEvidence.samples.length / strip.columns;
    const line = stripEvidence.samples.subarray(col * rows, (col + 1) * rows);
    const tip = line.indexOf(Structure.MitralAnterior);
    const septum = line.lastIndexOf(Structure.LvWallSeptal, tip);
    assert.ok(septum > 0 && tip > septum);
    const point = (row: number) => ({
      x: strip.x + (col + 0.5) * strip.width / strip.columns,
      y: stripYForValue(row * hud.polar.depthCm / rows, strip),
    });
    useSimStore.getState().setActiveMeasurement('epss');
    const pending = { points: [] };
    for (const p of [point(septum + 1), point(tip)]) handleMeasurementToolClick(p, 1, hud, pending, () => {});
    const m = useSimStore.getState().measurements.at(-1)!;
    assert.equal(m.measurementId, 'epss');
    assert.equal(m.modality, 'm-mode');
    assert.ok(Math.abs(m.value / expected - 1) <= spec.tolerancePct / 100, `${m.value} vs ${expected}`);
    assert.equal(m.technique?.score, 1, JSON.stringify(m.technique?.findings));
    // The accompanying 2D sector resolves both landmarks independently of the strip.
    const onSector = (row: number) => polarToPixel(hud.sector, row * hud.polar.depthCm / rows, hud.gate!.thetaRad);
    const sector = evaluateCapture(spec, hud, '2d', hud.acquisition!.phaseMarks, {
      segment: [onSector(septum + 1), onSector(tip)],
    });
    assert.equal(sector?.score, 1, JSON.stringify(sector?.findings));
    const edit = recomputeEditedMeasurement(m, 1, point((septum + tip) / 2), hud, {
      phaseMarks: hud.acquisition!.phaseMarks, lvLengthCm: null, color: useSimStore.getState().color,
    });
    assert.ok(edit?.patch.technique?.findings.some(f => f.level === 'invalid'));
  });
});
