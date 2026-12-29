import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateCapture, specFor, structureAtPixel } from '@/app/measurementCapture';
import { useHudStore, useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { Structure } from '@/simulator/anatomy/tissue';
import { extractChamberContour } from '@/simulator/measurements/autoVolume';
import { discProfileFromContour, lvReferenceLengthCm, volumeFromProfileMl } from '@/simulator/measurements/simpson';
import type { Measurement } from '@/simulator/measurements/types';
import { polarToPixel } from '@/simulator/renderer/scanConvert';
import { frozenImageSpecs } from '@/ui/console/measureContext';
import { recomputeEditedMeasurement } from '@/ui/display/measurementEdit';
import { stripYForValue } from '@/ui/display/measurementGeometry';
import { finalizePendingMeasurement, handleMeasurementToolClick } from '@/ui/display/measurementTools';
import { baseInput } from './baseInput';
import type { SimInput, SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';
import './r144PlaxChecks';
import './r144ValveChecks';
import './r144ChamberChecks';

type Point = { x: number; y: number };
const spec = (id: string) => specFor(id)!;
const invalid = (m: Partial<Measurement>, code: string) =>
  assert.ok(m.technique?.findings.some(f => f.code === code && f.level === 'invalid'), JSON.stringify(m.technique));
const clean = (m: Partial<Measurement>) => assert.equal(m.technique?.score, 1, JSON.stringify(m.technique));

function withSimulator(run: (core: SimulatorCore) => void, caseId = 'normal-excellent-window') {
  const original = useSimStore.getState(), oldHud = useHudStore.getState().hud;
  const c = loadCaseById(caseId);
  const core = new SimulatorCore(c, baseInput());
  try {
    useSimStore.setState({ caseId: c.id, mode: 'sandbox', frozen: true, measurements: [], truth: core.truth });
    run(core);
  } finally {
    core.dispose();
    useSimStore.setState(original, true);
    useHudStore.getState().setHud(oldHud);
  }
}

function freeze(core: SimulatorCore, input: SimInput, steps: number, dt = 0.08) {
  core.setInput(input);
  for (let i = 0; i < steps; i++) core.step(dt, false);
  core.setInput({ ...input, frozen: true });
  const hud = core.step(0)!;
  assert.ok(hud.frozen);
  return hud;
}

function capture(hud: SimOutput, id: string, ...points: Point[]) {
  const state = useSimStore.getState();
  const pending = { points: [] };
  state.setActiveMeasurement(id);
  for (const p of points) handleMeasurementToolClick(p, 1, hud, pending, () => {});
  if (pending.points.length) assert.ok(finalizePendingMeasurement(hud, pending, () => {}));
  assert.equal(useSimStore.getState().measurements.length, state.measurements.length + 1, id);
  const m = useSimStore.getState().measurements.at(-1)!;
  assert.equal(m.measurementId, id);
  return m;
}

function edit(hud: SimOutput, m: Measurement, i: number, p: Point) {
  const patch = recomputeEditedMeasurement(m, i, p, hud, {
    phaseMarks: hud.acquisition!.phaseMarks, lvLengthCm: null, color: hud.acquisition!.color,
  })?.patch;
  assert.ok(patch);
  return patch;
}

test('49 · signed e′ on a real strip, inversion, systolic s′, empty bins and regrading on drag', () => {
  withSimulator(core => {
    core.step(0.025, false);
    const aim = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    assert.ok(aim?.kind === 'canonicalControl' && aim.a4cTdi);
    for (const site of ['septal', 'lateral'] as const) {
      const input = baseInput({ modality: 'tdi', probe: aim.control, ...aim.a4cTdi[site], display: { width: 480, height: 460 } });
      const invert = input.spectral.invert = site === 'lateral';
      const hud = freeze(core, input, 20);
      const e = hud.stripEvidence!;
      const id = 'e-prime-' + site;
      const auto = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
      assert.ok(auto?.kind === 'autoMeasureStrip' && auto.result.ok && auto.result.target === 'tdi-e-prime');
      const crest = auto.result.ePrime;
      const peak = { x: crest.xPx, y: stripYForValue(crest.velocityMps, hud.strip) };
      const valid = capture(hud, id, peak);
      clean(valid);
      assert.ok(valid.derived!.signedMps! < 0 && valid.value > 0);
      const wrong = {
        x: e.phase.findIndex(p => Math.abs(p - 0.214) < 0.005) + 0.5,
        y: stripYForValue(invert ? -0.11 : 0.11, hud.strip),
      };
      assert.ok(wrong.x > 0);
      const systolic = capture(hud, id, wrong);
      assert.ok(Math.abs(systolic.value - 11) < 0.01);
      invalid(systolic, 'polarity');
      invalid(systolic, 'phase');
      assert.deepEqual(edit(hud, valid, 0, wrong).technique, systolic.technique);
      clean(edit(hud, systolic, 0, peak));
      invalid(edit(hud, valid, 0, { ...peak, y: stripYForValue(invert ? 0.26 : -0.26, hud.strip) }), 'signal');
    }
  });
});

test('49 · TAPSE checks the structures and timing of both M-line samples, including edits', () => {
  withSimulator(core => {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
    assert.ok(aim?.kind === 'canonicalControl' && aim.cursorThetaRad != null && aim.gateDepthCm != null);
    const hud = freeze(core, baseInput({
      probe: aim.control, modality: 'm-mode', cursorThetaRad: aim.cursorThetaRad,
      gateDepthCm: aim.gateDepthCm, display: { width: 480, height: 460 },
    }), 10);
    const { phase, samples } = hud.stripEvidence!;
    const rows = samples.length / phase.length;
    const ed = phase.findIndex(p => p >= 0 && p < 0.04);
    const es = phase.findIndex(p => Math.abs(p - hud.acquisition!.phaseMarks.ejectionEnd) < 0.02);
    assert.ok(ed >= 0 && es > ed);
    const point = (c: number) => {
      const line = samples.subarray(c * rows, (c + 1) * rows);
      const ring = line.lastIndexOf(Structure.TricuspidAnnulus);
      const i = ring >= 0 ? ring : line.lastIndexOf(Structure.RvWall);
      assert.ok(i > 0, JSON.stringify([...new Set(line)]));
      return { x: c + 0.5, y: hud.strip.y + (i + 0.5) * hud.strip.height / rows };
    };
    const m = capture(hud, 'tapse', point(ed), point(es));
    clean(m);
    invalid(edit(hud, m, 1, point(ed)), 'phase');
  });
  withSimulator(core => {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
    assert.ok(aim?.kind === 'canonicalControl' && aim.cursorThetaRad != null && aim.gateDepthCm != null);
    // The lateral ring ray misses the atrium. Steer 2° medially so this second
    // cursor crosses the RV wall, the valve and the RA on one and the same line.
    const atrialHud = freeze(core, baseInput({
      probe: aim.control, modality: 'm-mode', cursorThetaRad: aim.cursorThetaRad + 0.035,
      gateDepthCm: aim.gateDepthCm, display: { width: 480, height: 460 },
    }), 3);
    const map = atrialHud.stripEvidence!;
    const rows = map.samples.length / map.phase.length;
    const c = map.phase.findIndex((phase, col) => Number.isFinite(phase) &&
      map.samples.subarray(col * rows, (col + 1) * rows).includes(Structure.RaCavity));
    assert.ok(c >= 0);
    const line = map.samples.subarray(c * rows, (c + 1) * rows);
    const mid = (line.indexOf(Structure.RaCavity) + line.lastIndexOf(Structure.RaCavity)) / 2;
    assert.equal(line[Math.floor(mid)], Structure.RaCavity);
    const ra = { x: c + 0.5, y: atrialHud.strip.y + mid * atrialHud.strip.height / rows };
    const wrong = capture(atrialHud, 'tapse', ra, { ...ra, y: ra.y + 3 });
    invalid(wrong, 'placement');
    invalid(wrong, 'phase');
    invalid(edit(atrialHud, wrong, 1, { ...ra, y: ra.y + 2 }), 'placement');
  });
});

test('49 · tiny intracavitary polygons fail coverage despite pure blood inside', () => {
  withSimulator(core => {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    assert.ok(aim?.kind === 'canonicalControl');
    const input = baseInput({ probe: aim.control, display: { width: 600, height: 600 } });
    input.settings.depthCm = 20;
    const hud = freeze(core, input, 5, 0.08);
    const { lines, samples, depthCm, sectorRad } = hud.polar;
    for (const [id, chamber] of [['ra-area', Structure.RaCavity], ['la-volume', Structure.LaCavity]] as const) {
      let x = 0, y = 0, n = 0;
      hud.structure.forEach((s, i) => {
        if (s !== chamber) return;
        const p = polarToPixel(hud.sector, (i % samples + 0.5) * depthCm / samples,
          ((Math.floor(i / samples) + 0.5) / lines - 0.5) * sectorRad);
        x += p.x; y += p.y; n++;
      });
      x /= n; y /= n;
      const shape = Array.from({ length: 13 }, (_, i) => ({ x: Math.cos(i * Math.PI / 12), y: Math.sin(i * Math.PI / 12) }));
      const scale = id === 'ra-area' ? Math.sqrt(0.99 / (6 * Math.sin(Math.PI / 12)))
        : Math.cbrt(0.77 / volumeFromProfileMl(discProfileFromContour(shape, 1, 20, 'annular-normal')!));
      const pts = shape.map(p => ({ x: x + scale * p.x * hud.sector.pxPerCm, y: y + scale * (p.y - 0.5) * hud.sector.pxPerCm }));
      assert.ok(pts.every(p => structureAtPixel(hud, p.x, p.y) === chamber));
      const m = capture(hud, id, ...pts);
      assert.ok(Math.abs(m.value - (id === 'ra-area' ? 0.99 : 0.77)) < 0.01);
      invalid(m, 'coverage');
      invalid(edit(hud, m, 1, pts[1]!), 'coverage');
    }
  });
});

test('49 · dragging the last hinge of a narrow A2C Simpson trace keeps the handle', () => {
  withSimulator(core => {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
    assert.ok(aim?.kind === 'canonicalControl');
    const input = baseInput({ probe: aim.control, needStructure: true });
    input.settings.depthCm = 18;
    input.settings.sectorDeg = 100;
    const hud = freeze(core, input, 1, 0);
    const trace = extractChamberContour(hud.structure, hud.polar, 'lv')!;
    const pts = Array.from({ length: 15 }, (_, i) => {
      const p = trace.contourCm[Math.round(i * (trace.contourCm.length - 1) / 14)]!;
      return polarToPixel(hud.sector, Math.hypot(p.x, p.y), Math.atan2(p.x, p.y));
    });
    const m = capture(hud, 'lv-edv-simpson', ...pts);
    assert.equal(m.geometry.length, 15);
    const moved = { x: pts[14]!.x - 1, y: pts[14]!.y };
    const patch = edit(hud, m, 14, moved);
    assert.equal(patch.geometry?.length, 15);
    assert.deepEqual(patch.geometry[14], moved);
  }, 'pulmonary-hypertension-rv');
});

test('49 · closed Simpson clicks keep the opposite hinge, chordae and open leaflets count inside', () => {
  const pts = [{ x: -2, y: 0 }, { x: -2.5, y: 4 }, { x: 0, y: 8 }, { x: 2.5, y: 4 }, { x: 2, y: 0 }];
  const profile = discProfileFromContour(pts, 1)!;
  assert.deepEqual(profile.base, { x: 0, y: 0 });
  for (const end of [pts[0]!, { x: -1.8, y: 0.1 }])
    assert.deepEqual(discProfileFromContour([...pts, end], 1), profile);
  assert.deepEqual(discProfileFromContour([...pts, { x: 1.3, y: 0 }, { x: 0, y: 0 }, pts[0]!], 1), profile);
  assert.equal(lvReferenceLengthCm(8, 0.5, 'ed'), 8);
  assert.equal(lvReferenceLengthCm(8, 0.5, 'es'), 7.5);
  assert.equal(lvReferenceLengthCm(8, 1.7, 'es'), 6.3);
  const result = evaluateTechnique(spec('lv-edv-simpson'), {
    gate: null, viewId: 'a4c', viewScore: 95, modality: '2d', phase: 0, phaseMarks: null,
    segmentStructures: [Structure.LvCavity, Structure.Chordae, Structure.PapillaryMuscle,
      Structure.MitralAnterior, Structure.MitralPosterior],
  });
  clean({ technique: result });
});

test('49 · VCI requires the matching respiratory state and grading survives an edit', () => {
  for (const respiration of ['expiration', 'inspiration'] as const) withSimulator(core => {
    // The subcostal target moves with the diaphragm. Aim after changing posture
    // and respiratory state to obtain a true long axis in each acquisition.
    const input = baseInput({ display: { width: 640, height: 480 } });
    input.patient = { ...input.patient, position: 'subcostal-supine', respiration };
    core.setInput(input);
    core.step(0);
    const aim = core.request({ kind: 'canonicalControl', viewId: 'subcostal-ivc' });
    assert.ok(aim?.kind === 'canonicalControl');
    const hud = freeze(core, { ...input, probe: aim.control }, 8, 0.032);
    const result = core.request({ kind: 'autoIvc' });
    assert.ok(result?.kind === 'autoIvc' && result.result.ok, JSON.stringify(result));
    const { aPx, bPx } = result.result;
    const ids = ['ivc-diameter', 'ivc-diameter-inspiration'];
    if (respiration === 'inspiration') ids.reverse();
    clean(capture(hud, ids[0]!, aPx, bPx));
    const wrong = capture(hud, ids[1]!, aPx, bPx);
    invalid(wrong, 'respiration');
    invalid(edit(hud, wrong, 1, bPx), 'respiration');
  });
});

test('49 · effusion is an ED objective with contextual shortcuts limited to affected images', () => {
  const id = 'pericardial-effusion', c = loadCaseById('pericardial-effusion-tamponade');
  assert.ok(c.requiredMeasurements.some(r => r.measurementId === id));
  assert.deepEqual(spec('ra-area').modalities, ['2d']);
  for (const viewId of ['subcostal-4c', 'a4c', 'plax', 'psax-pm']) {
    const grade = evaluateTechnique(spec(id), { gate: null, viewId, viewScore: 92, modality: '2d', phase: 0, phaseMarks: null });
    assert.equal(grade.findings.find(f => f.code === 'view')?.level, 'ok');
    const hud = { frozen: true, view: { bestViewId: viewId }, acquisition: { modality: '2d' },
      strip: { kind: null }, structure: new Uint8Array([Structure.PericardialEffusion]) } as unknown as SimOutput;
    assert.equal(frozenImageSpecs([], hud, true)[0]?.id, id);
    assert.deepEqual(frozenImageSpecs([], hud, false), []);
    hud.structure.fill(Structure.LvCavity);
    assert.ok(!frozenImageSpecs([], hud, true).some(s => s.id === id));
  }
});

test('49 · Spanish instructions specify landmarks, timing, units and formulas', () => {
  for (const [id, terms] of Object.entries({
    'mr-vti': ['ORE × VTI'], 'aortic-root': ['leading-edge', 'senos de Valsalva'],
    'ivc-diameter': ['unión VCI–AD', 'venas hepáticas'], 'ivc-diameter-inspiration': ['unión VCI–AD', 'venas hepáticas'],
    'lvot-diameter': ['PLAX', '3–10 mm', 'perpendicular'], 'mr-pisa-radius': ['paralelo al haz', '30–40 cm/s'],
    'mr-vena-contracta': ['perpendicular al eje del chorro', '50–70 cm/s'],
    'ar-vena-contracta': ['perpendicular al eje del chorro', '50–70 cm/s'],
    'cmm-vp': ['45–55 %', '4 cm'], 'mitral-dt': ['1–3 mm', 'velocidad cero', 'onda A'],
    'mitral-e': ['1–3 mm'], 'mitral-a': ['1–3 mm'], 'mitral-pht': ['IAo', 'distensibilidad'],
    'rvot-acceleration-time': ['1–2 mm', 'inmediatamente proximal'],
  })) for (const term of terms) assert.ok(spec(id).instruction.includes(term), id + ' ' + term);
  assert.ok(spec('mitral-pht').referenceIds.includes('ase-rheumatic-2023'));
});

const marks = {
  ejectionStart: 0.1, ejectionEnd: 0.41, endSystole: 0.44,
  mitralOpen: 0.52, tricuspidOpen: 0.50, eEnd: 0.75, hasAWave: true, aStart: 0.82, aEnd: 0.999,
};

test('49 · all spectral points require the expected direction, band and timing of their own beat', () => {
  for (const [id, direction, phase] of [
    ['e-prime-septal', -1, 0.6], ['e-prime-lateral', -1, 0.6], ['rv-s-prime', 1, 0.2],
    ['mitral-e', 1, 0.6], ['mitral-a', 1, 0.9], ['pv-s', 1, 0.2], ['pv-d', 1, 0.6],
    ['tr-vmax', -1, 0.2], ['av-vmax', -1, 0.2], ['lvot-peak-velocity', -1, 0.2], ['mr-vmax', -1, 0.2],
  ] as const) {
    const s = spec(id);
    for (const invert of [true, false]) {
      const modality = s.modalities[0]!;
      const samples = new Uint8Array(256);
      samples[64] = samples[192] = 1; // Both directions have support, so sign is an independent check.
      const evidence = {
        samples, phase: new Float32Array([phase]), beatIndex: new Uint32Array([4]),
        marksByBeat: { 4: marks }, pulmonarySReversed: false,
      };
      const hud = {
        phase: 0, view: { bestViewId: s.views[0], score: 92 },
        strip: { kind: 'spectral', x: 5, width: 2, y: 10, height: 256, topValue: 1, bottomValue: -1 },
        acquisition: { spectral: { invert } }, stripEvidence: evidence,
        gate: { structure: s.placement!.structures[0], lineStructures: s.placement!.structures, flowPresent: true, flowAngleDeg: 0 },
      } as unknown as SimOutput;
      const grade = (sign: number) => evaluateCapture(s, hud, modality, null, {
        stripPoints: [{ x: 6, y: 138 - sign * (invert ? -64 : 64) }],
      })!;
      clean({ technique: grade(direction) });
      invalid({ technique: grade(-direction) }, 'polarity');
      if (id === 'pv-s') {
        evidence.pulmonarySReversed = true;
        clean({ technique: grade(-1) });
        invalid({ technique: grade(1) }, 'polarity');
        evidence.pulmonarySReversed = false;
      }
      samples.fill(0);
      invalid({ technique: grade(direction) }, 'signal');
      evidence.phase[0] = phase === 0.2 ? 0.6 : 0.2;
      invalid({ technique: grade(direction) }, 'phase');
    }
  }
});

test('49 · MAPSE rejects LA-only, same-column and different-beat clicks even on a valid cursor', () => {
  const samples = new Uint8Array(400).fill(Structure.LaCavity);
  samples[120] = Structure.MitralAnnulus;
  samples[300] = Structure.LvWallLateral;
  const beatIndex = new Uint32Array([7, 7]);
  const hud = {
    view: { bestViewId: 'a4c', score: 95 },
    strip: { kind: 'm-mode', x: 0, width: 2, y: 0, height: 200, topValue: 0, bottomValue: 16 },
    stripEvidence: { samples, phase: new Float32Array([0.02, 0.43]), beatIndex },
    gate: { lineStructures: [Structure.MitralAnnulus, Structure.LvWallLateral] },
  } as unknown as SimOutput;
  const measure = (y: number, x = 1.5) => ({
    technique: evaluateCapture(spec('mapse'), hud, 'm-mode', marks, { stripPoints: [{ x: 0.5, y: 120 }, { x, y }] }),
  });
  clean(measure(100));
  invalid(measure(90), 'placement');
  invalid(measure(120, 0.5), 'phase');
  beatIndex[1] = 8;
  invalid(measure(100), 'phase');
});

test('49 · 25% contour coverage is inclusive for all LV, RV and atrial traces', () => {
  for (const id of ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume', 'ra-area', 'rv-edv', 'rv-esv', 'rv-eda', 'rv-esa']) {
    const s = spec(id);
    const grade = (cavityCoverage: number) => evaluateTechnique(s, {
      viewId: s.views[0]!, viewScore: 90, modality: '2d', gate: null, phase: 0, phaseMarks: null,
      segmentStructures: [s.placement!.structures[0]!], cavityCoverage,
    });
    invalid({ technique: grade(0.249) }, 'coverage');
    clean({ technique: grade(0.25) });
  }
});
