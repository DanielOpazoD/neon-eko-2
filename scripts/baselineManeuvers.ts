// Baseline for three isolated control sweeps. Each measurement starts at the same cardiac phase.
import assert from 'node:assert/strict';
import { loadCaseById } from '../src/cases';
import { Structure } from '../src/simulator/anatomy/tissue';
import { baseInput } from '../src/simulator/core/baseInput';
import { SimulatorCore } from '../src/simulator/core/simulatorCore';
import { nudgedControl, type ProbeControl } from '../src/simulator/probe/pose';

const patient = loadCaseById('normal-excellent-window');
const input = baseInput({ quality: 'high', rendererBackend: 'procedural', modality: '2d',
  anatomy: 'analytic', imageFormation: 'lattice', display: { width: 480, height: 400 }, needStructure: true });
const labels = { lv: Structure.LvCavity, rv: Structure.RvCavity, la: Structure.LaCavity,
  ra: Structure.RaCavity, lvot: Structure.Lvot, aorticValve: Structure.AorticValve, root: Structure.AorticRoot,
  anteriorWall: Structure.LvWallAnterior, inferiorWall: Structure.LvWallInferior, papillary: Structure.PapillaryMuscle };
const initial = new SimulatorCore(patient, input);
function canonical(viewId: string): ProbeControl {
  const result = initial.request({ kind: 'canonicalControl', viewId });
  assert.ok(result?.kind === 'canonicalControl', viewId);
  return { ...result.control };
}

function measure(probe: ProbeControl) {
  const core = new SimulatorCore(patient, input);
  try {
    core.setInput({ ...input, probe: { ...probe } });
    const frame = core.step(1 / 30);
    assert.ok(frame && frame.structure.length === frame.polar.lines * frame.polar.samples);
    const counts = new Uint32Array(256);
    for (const label of frame.structure) counts[label] = (counts[label] ?? 0) + 1;
    return { probe, phase: frame.phase, polarSamples: frame.structure.length, normal: frame.probeBeam.normal,
      marker: frame.probeBeam.lateral, counts: Object.fromEntries(Object.entries(labels).map(([name, id]) => [name, counts[id]])) };
  } finally {
    core.dispose();
  }
}

// Angle between unit vectors. The two signs of a plane normal represent the same plane.
// Marker direction is retained separately to detect an in-plane reversal.
function angleDeg(a: number[], b: number[], ignoreSign: boolean) {
  const dot = a.reduce((sum, x, i) => sum + x * b[i]!, 0);
  return Math.acos(Math.min(1, Math.max(-1, ignoreSign ? Math.abs(dot) : dot))) * 180 / Math.PI;
}

const trials = [
  { from: 'a4c', to: 'a5c', axis: 'tilt', offsets: [-15, -10, -5, 0, 5, 10, 15] },
  { from: 'a4c', to: 'a2c', axis: 'rotation', offsets: [-60, -30, 0, 30, 60] },
  { from: 'plax', to: 'psax-pm', axis: 'rotation', offsets: [-90, -45, 0, 45, 90] },
];
const sweeps = trials.map(({ from, to, axis, offsets }) => {
  const start = canonical(from);
  const target = measure(canonical(to));
  const samples = offsets.map(offset => {
    const measured = measure(nudgedControl(start, axis === 'tilt' ? offset : 0, axis === 'rotation' ? offset : 0));
    assert.equal(measured.phase, target.phase);
    return { offsetDeg: offset, ...measured, planeAngleToTargetDeg: angleDeg(measured.normal, target.normal, true),
      markerAngleToTargetDeg: angleDeg(measured.marker, target.marker, false) };
  });
  return { from, to, axis, target, samples };
});
initial.dispose();
console.log(JSON.stringify({ caseId: patient.id, seed: patient.seed, anatomy: 'analytic', formation: 'lattice',
  backend: 'CPU procedural', quality: input.quality, display: input.display, acquisition: input.settings,
  convention: 'Degrees of the production control; positive rotation is clockwise as viewed by the operator. Zero is the start preset.',
  interpretation: 'One phase. Counts are polar-grid labels, not visible areas or clinical recognition. Plane angles compare orientation; probe displacement and marker remain separate.',
  sweeps }, null, 2));
