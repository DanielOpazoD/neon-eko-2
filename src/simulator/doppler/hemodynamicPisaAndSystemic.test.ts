import assert from 'node:assert/strict';
import test from 'node:test';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import { preparePisaState } from '@/app/store/acquisitionSlice';
import { loadCaseById } from '@/cases';
import { colorPisaAliasingVelocityMps, pisaRadiusCm } from '@/clinical/formulas';
import { PISA, PISA_TARGETS, pisaDirection } from '@/clinical/pisa';
import { hasInvalidTechnique } from '@/education/multiBeat';
import { deriveCalculations } from '@/education/report';
import { reportSections } from '@/education/reportSections';
import { truthForMeasurement } from '@/education/scoring/scoring';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { stepProbe } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { frozenImageSpecs } from '@/ui/console/measureContext';
import { derivePisaCue, isPisaFrame } from '@/ui/display/ColorBoxNotice';
import { recomputeEditedMeasurement } from '@/ui/display/measurementEdit';
import { computeLivePreview } from '@/ui/display/measurementPreview';
import { finalizePendingMeasurement, handleMeasurementToolClick } from '@/ui/display/measurementTools';
import { DEFAULT_COLOR } from './color/colorSettings';
import './systemicFlow.checks';
import './venousMeasurements.checks';
import './windowDifficulty.checks';

const close = (x: number, y: number, eps = 1e-8) => assert.ok(Math.abs(x - y) < eps, `${x} ≠ ${y}`);

function measure(id: string, value: number, patch: Partial<Measurement> = {}): Measurement {
  const spec = getMeasurementSpec(id)!;
  return {
    id, measurementId: id, label: spec.label, value, kind: spec.kind, units: spec.units,
    modality: spec.modalities[0]!, sourceViewId: spec.views[0]!, viewScore: 95, frameId: 2,
    phase: 0, timeS: 0, beatIndex: 1, geometry: [], imageQualityScore: 95, userAssisted: false,
    referenceGuidelineIds: [], createdAt: '', ...patch,
  };
}

test('PISA preparation follows valve, window, phase, inversion and the frozen scale', () => {
  const views = {
    mr: ['a4c', 'a3c', 'a2c', 'plax'],
    tr: ['a4c', 'rv-focused', 'psax-av', 'subcostal-4c'],
    ar: ['a5c', 'a3c', 'plax'],
  };
  for (const target of PISA_TARGETS) {
    const id = target + '-pisa-radius';
    assert.deepEqual(getMeasurementSpec(id)!.views, views[target]);
    assert.equal(isPisaFrame(target, 0.22, null), target !== 'ar');
    assert.equal(isPisaFrame(target, 0.62, null), target === 'ar');
    const va = target === 'tr' ? 0.32 : 0.38;
    for (const view of views[target]) for (const invert of [false, true]) {
      const state: SimStore = {
        ...useSimStore.getState(), mode: 'sandbox', modality: 'color', frozen: false,
        targetViewId: view, presetAnim: null, color: { ...DEFAULT_COLOR, invert },
      };
      const direction = target === 'ar' && view !== 'plax' ? 1 : -1;
      assert.equal(pisaDirection(target, view), direction);
      const live = preparePisaState(state, null, target)!;
      assert.equal(live.pisaTarget, target);
      assert.equal(live.pisaPrepared, true);
      assert.equal(Math.sign(live.color.baselineShiftMps), invert ? direction : -direction);
      close(colorPisaAliasingVelocityMps(live.color, target, direction), va, 0.0051);
      if (target === 'mr') close(colorPisaAliasingVelocityMps(live.color), va, 0.0051);
      assert.equal(derivePisaCue(live, null)?.vaCmS, va * 100);
      const color = { ...DEFAULT_COLOR, scaleMps: 0.55 };
      const hud = {
        frozen: true, phase: target === 'ar' ? 0.21 : 0.62,
        acquisition: { color, modality: 'color' }, view: { bestViewId: view },
      } as unknown as SimOutput;
      const frozen = preparePisaState({ ...state, frozen: true, activeMeasurementId: id }, hud)!;
      assert.equal(frozen.pisaTarget, target);
      close(frozen.color.baselineShiftMps, (invert ? direction : -direction) * (0.55 - va));
      assert.deepEqual(frozen.color, { ...state.color, baselineShiftMps: frozen.color.baselineShiftMps });
      const cue = derivePisaCue(frozen, hud)!;
      assert.equal(cue.vaCmS, va * 100);
      assert.match(cue.hint!, target === 'ar' ? /diastólico/ : /mesosistólico/);
      assert.equal(derivePisaCue({ ...frozen, mode: 'exam' }, hud)?.hint, null);
      assert.equal(preparePisaState({ ...state, mode: 'exam' }, null, target), null);
      assert.equal(preparePisaState({ ...state, targetViewId: 'psax-pm' }, null, target), null);
    }
  }
});

test('PISA guide spans the upstream half-circle, gives matching peak only and hides math in exam', () => {
  const p0 = { x: 150, y: 150 }, p1 = { x: 150, y: 68 };
  for (const target of PISA_TARGETS) {
    const color = { ...DEFAULT_COLOR, baselineShiftMps: target === 'ar' ? -0.30 : 0.30 };
    const hud = {
      frozen: true, sector: { height: 300, pxPerCm: 100 }, strip: { kind: null },
      acquisition: { modality: 'color', color }, view: { bestViewId: PISA[target].views[0] },
    } as unknown as SimOutput;
    const preview = (id: string, mode: SimStore['mode'] = 'sandbox') =>
      computeLivePreview('caliper', target + '-pisa-radius', [p0], p1, hud, 'color',
        { mode, color, measurements: [measure(id, 5)] })!;
    const peak = target + '-vmax';
    const guide = preview(peak);
    assert.deepEqual(guide.points, [p0, p1]);
    assert.deepEqual(guide.hemisphere, { radiusPx: 82, startRad: -Math.PI, endRad: 0 });
    assert.equal(guide.label, '0,82 cm · Va 38 · Q 161 mL/s · ORE 0,32 cm²');
    assert.doesNotMatch(preview(target === 'mr' ? 'ar-vmax' : 'mr-vmax').label, /ORE/);
    assert.equal(preview(peak, 'exam').label, '0,82 cm');
  }
});

test('TR and AR report inclusive severity criteria and require a measured regurgitant CW integral', () => {
  for (const [target, area, volume, section] of [['tr', 0.4, 45, 'right'], ['ar', 0.3, 60, 'aorta']] as const) {
    const va = PISA[target].va;
    const id = target + '-pisa-radius';
    const radius = measure(id, pisaRadiusCm(area, 4, va), { derived: { aliasingVelocityMps: va } });
    const peak = measure(target + '-vmax', 4);
    const trace = measure(target + '-vti', volume / area);
    const ore = target + '-eroa-pisa', vr = target + '-rvol-pisa';
    const rows = (...other: Measurement[]) => deriveCalculations([radius, peak, ...other]);
    close(rows().find(r => r.id === ore)!.num!, area);
    assert.equal(deriveCalculations([radius, trace]).some(r => r.id === ore), false);
    for (const others of [[], [measure('av-vti', 50)], [measure('mr-vti', 160)],
      [{ ...trace, modality: 'pw' }], [{ ...trace, value: 0 }], [{ ...trace, kind: peak.kind }]]) {
      assert.equal(rows(...others).some(r => r.id === vr), false);
    }
    const study = [radius, peak, trace];
    const calculations = rows(trace);
    close(calculations.find(r => r.id === vr)!.num!, volume);
    const lines = reportSections(study, calculations, { sex: 'male' }, false).find(s => s.id === section)!.lines;
    for (const result of [ore, vr]) {
      assert.match(calculations.find(r => r.id === result)!.qualityNote!, /severa/);
      assert.equal(lines.find(l => l.id === result)!.flag, 'alto');
    }
    const lower = deriveCalculations([{ ...radius, value: radius.value * 0.99 }, peak, trace]);
    assert.ok(lower.filter(r => r.id === ore || r.id === vr).every(r => !r.qualityNote?.includes('severa')));
    const otherStudy = study.map((m, i) => ({
      ...m, acquisition: { sessionEpoch: i === 2 ? 2 : 1 } as Measurement['acquisition'],
    }));
    assert.equal(deriveCalculations(otherStudy).some(r => r.id === vr), false);
  }
});

test('Color cine captures the upstream radius, instantaneous flow and Va on placement and edit', () => {
  const original = useSimStore.getState(), prevHud = useHudStore.getState().hud;
  for (const [target, caseId, view] of [
    ['tr', 'pulmonary-hypertension-rv', 'rv-focused'],
    ['tr', 'pulmonary-hypertension-rv', 'psax-av'],
    ['tr', 'pulmonary-hypertension-rv', 'subcostal-4c'],
    ['ar', 'aortic-regurgitation-severe', 'a3c'],
    ['mr', 'mvp-primary-mr', 'a4c'],
  ] as const) {
    const c = loadCaseById(caseId);
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    // The short-axis and subcostal presets require aiming the beam at the tricuspid inlet.
    const initial = canonicalControl(getViewTarget(view), heart, thorax);
    const probe = view === 'psax-av'
      ? stepProbe(stepProbe({ ...initial, u: initial.u + 0.75, v: initial.v - 1 }, { rotationDeg: -8 }), { tiltDeg: -2 })
      : view === 'subcostal-4c' ? stepProbe(initial, { tiltDeg: 6 }) : initial;
    const live = preparePisaState({
      ...original, caseId, targetViewId: view, probe, presetAnim: null, modality: 'color', mode: 'sandbox',
      color: { ...DEFAULT_COLOR, invert: true }, frozen: false, measurements: [],
    }, null, target)!;
    const input = baseInput({ probe, modality: 'color', display: { width: 480, height: 380 }, color: live.color });
    const core = new SimulatorCore(c, input);
    try {
      for (let i = 0; i < 24; i++) core.step(0.04);
      let captured = false;
      for (let off = 0; off > -22; off--) {
        core.setInput({ ...input, frozen: true, cineOffset: off });
        const hud = core.step(0)!;
        const neck = target === 'tr' ? hud.tricuspidNeck : target === 'ar' ? hud.aorticNeck : hud.mitralNeck;
        const q = hud.pisaFlowMlps?.[target];
        if (!neck || !q || q < 30 || !isPisaFrame(target, hud.phase, hud.acquisition!.phaseMarks)) continue;
        const id = target + '-pisa-radius';
        assert.ok(frozenImageSpecs([], hud, true).some(s => s.id === id));
        const va = PISA[target].va, r = Math.sqrt(q / (2 * Math.PI * 100 * va));
        const point = (d: number) => ({
          x: neck.x - (0.2 + d) * hud.sector.pxPerCm * neck.dx,
          y: neck.y - (0.2 + d) * hud.sector.pxPerCm * neck.dy,
        });
        useHudStore.getState().setHud(hud);
        useSimStore.setState({ ...live, frozen: true });
        original.setActiveMeasurement(id);
        const pending = { points: [] };
        for (const p of [point(0), point(r)]) handleMeasurementToolClick(p, 1, hud, pending, () => {});
        const m = useSimStore.getState().measurements.at(-1)!;
        assert.equal(m?.measurementId, id);
        close(m.derived!.aliasingVelocityMps!, va);
        close(m.value, r);
        close(m.pisaFlowMlps!, q);
        const truth = computeGroundTruth(c);
        close(truthForMeasurement(id, m, truth)!.value, r);
        if (target === 'mr') {
          const mr = truth.regurgitation.mr!;
          const legacy = truthForMeasurement(id, { ...m, phase: 0 }, truth)!;
          close(legacy.value, pisaRadiusCm(mr.pisaEroaCm2 ?? mr.eroaCm2, mr.vmaxMps!, va));
        }
        assert.ok(!hasInvalidTechnique(m), view + JSON.stringify(m.technique));
        const edit = (distance: number) => recomputeEditedMeasurement(m, 1, point(distance), hud, {
          phaseMarks: hud.acquisition!.phaseMarks, color: live.color, lvLengthCm: null,
        })!.patch;
        close(edit(r * 0.9).value!, r * 0.9);
        close(edit(r * 0.9).derived!.aliasingVelocityMps!, va);
        assert.ok(hasInvalidTechnique({ ...m, ...edit(-r) }));
        captured = true;
        break;
      }
      assert.ok(captured, view + ' ' + target + ' should be measurable on the acquired cine');
    } finally {
      core.dispose();
      useSimStore.setState(original, true);
      useHudStore.getState().setHud(prevHud);
    }
  }
});

test('manual regurgitant CW VTI requires a supported peak of the right phase and polarity, including edits', () => {
  const original = useSimStore.getState(), prevHud = useHudStore.getState().hud;
  try {
    for (const target of ['tr', 'ar'] as const) for (const invert of [true, false]) {
      const spec = getMeasurementSpec(target + '-vti')!;
      const x = target === 'ar' ? 60 : 25;
      const y = 400 + (target === 'ar' ? -60 : 60) * (invert ? -1 : 1);
      const marks = { ejectionStart: 0.08, ejectionEnd: 0.42 };
      const samples = new Uint8Array(200 * 200);
      for (let i = 0; i < 200; i++) for (const b of [40, 160]) samples[i * 200 + b] = 1;
      const hud = {
        frozen: true, frameId: 1, phase: 0.2, timeS: 2, rrS: 1, beatIndex: 2,
        sector: { height: 300, width: 200 },
        view: { bestViewId: spec.views[0], score: 95, components: { gain: 1 } },
        strip: {
          kind: 'spectral', x: 0, y: 300, width: 200, height: 200, topValue: 5, bottomValue: -5,
          columns: 200, headColumn: 0, headTimeS: 2, secondsPerColumn: 0.01, acquisitionId: 1,
        },
        stripEvidence: {
          phase: Float32Array.from({ length: 200 }, (_, i) => i % 100 / 100),
          beatIndex: Uint32Array.from({ length: 200 }, (_, i) => Math.floor(i / 100)), samples,
        },
        gate: {
          structure: spec.placement!.structures[0], lineStructures: spec.placement!.structures,
          flowAngleDeg: 5, flowPresent: true,
        },
        acquisition: { modality: 'cw', spectral: { invert }, phaseMarks: marks },
      } as unknown as SimOutput;
      useSimStore.setState({ ...original, mode: 'sandbox', frozen: true, modality: 'cw', measurements: [] });
      useHudStore.getState().setHud(hud);
      original.setActiveMeasurement(target + '-vmax');
      handleMeasurementToolClick({ x, y }, 1, hud, { points: [] }, () => {});
      const peak = useSimStore.getState().measurements.at(-1)!;
      assert.equal(peak.measurementId, target + '-vmax');
      assert.ok(!hasInvalidTechnique(peak));
      close(peak.value, 3);
      original.setActiveMeasurement(spec.id);
      const pending = { points: [] };
      for (const p of [{ x: x - 15, y: 400 }, { x, y }, { x: x + 15, y: 400 }]) {
        handleMeasurementToolClick(p, 1, hud, pending, () => {});
      }
      assert.ok(finalizePendingMeasurement(hud, pending, () => {}));
      const trace = useSimStore.getState().measurements.at(-1)!;
      assert.equal(trace.measurementId, spec.id);
      close(trace.value, 45);
      assert.ok(!hasInvalidTechnique(trace), JSON.stringify(trace.technique));
      for (const p of [{ x, y: 800 - y }, { x, y: y + 8 }, { x: 85 - x, y }]) {
        const patch = recomputeEditedMeasurement(trace, 1, p, hud, {
          phaseMarks: hud.acquisition!.phaseMarks, color: DEFAULT_COLOR, lvLengthCm: null,
        })!.patch;
        assert.ok(hasInvalidTechnique({ ...trace, ...patch }));
      }
    }

    // Holodiastolic ar-vti crossing the R-wave (phase 0.00 -> beatIndex b+1) must stay valid while
    // mixing the next systole or next diastole remains rejected.
    const marks = { ejectionStart: 0.12, ejectionEnd: 0.47 };
    const samples = new Uint8Array(200 * 200);
    for (let i = 0; i < 200; i++) samples[i * 200 + 40] = 1;
    const arHud = {
      frozen: true, frameId: 2, phase: 0.55, timeS: 2, rrS: 1, beatIndex: 2,
      sector: { height: 300, width: 200 },
      view: { bestViewId: 'a5c', score: 95, components: { gain: 1 } },
      strip: {
        kind: 'spectral', x: 0, y: 300, width: 200, height: 200, topValue: 5, bottomValue: -5,
        columns: 200, headColumn: 0, headTimeS: 2, secondsPerColumn: 0.01, acquisitionId: 1,
      },
      stripEvidence: {
        phase: Float32Array.from({ length: 200 }, (_, i) => i % 100 / 100),
        beatIndex: Uint32Array.from({ length: 200 }, (_, i) => Math.floor(i / 100)), samples,
      },
      gate: {
        structure: getMeasurementSpec('ar-vti')!.placement!.structures[0],
        lineStructures: getMeasurementSpec('ar-vti')!.placement!.structures,
        flowAngleDeg: 5, flowPresent: true,
      },
      acquisition: { modality: 'cw', spectral: { invert: false }, phaseMarks: marks },
    } as unknown as SimOutput;
    useSimStore.setState({ ...original, mode: 'sandbox', frozen: true, modality: 'cw', measurements: [] });
    useHudStore.getState().setHud(arHud);
    original.setActiveMeasurement('ar-vti');
    const arPending = { points: [] };
    // Beat 0 diastole (x=47..99, ph=0.47..0.99) crossing R-wave into beat 1 post-QRS tail (x=108, ph=0.08, v=1.75 m/s > 0.2*3.0)
    for (const p of [{ x: 47, y: 400 }, { x: 52, y: 340 }, { x: 108, y: 365 }, { x: 111, y: 400 }]) {
      handleMeasurementToolClick(p, 1, arHud, arPending, () => {});
    }
    assert.ok(finalizePendingMeasurement(arHud, arPending, () => {}));
    const holoAr = useSimStore.getState().measurements.at(-1)!;
    assert.ok(!hasInvalidTechnique(holoAr), `Holodiastolic AR VTI across R-wave should be valid: ${JSON.stringify(holoAr.technique)}`);
    // Dragging the tail into next systole (x=125, ph=0.25) or next diastole (x=155, ph=0.55) must invalidate
    for (const badPt of [{ x: 125, y: 365 }, { x: 155, y: 365 }]) {
      const badPatch = recomputeEditedMeasurement(holoAr, 2, badPt, arHud, {
        phaseMarks: arHud.acquisition!.phaseMarks, color: DEFAULT_COLOR, lvLengthCm: null,
      })!.patch;
      assert.ok(hasInvalidTechnique({ ...holoAr, ...badPatch }), `Expected invalid AR VTI at x=${badPt.x}`);
    }

    // Blind exam ColorBoxNotice must never leak hidden bestViewId via AR PISA Va pill
    const parasternalProbe = canonicalControl(getViewTarget('plax'), buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT).heart, buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT).thorax);
    const apicalProbe = canonicalControl(getViewTarget('a5c'), buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT).heart, buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT).thorax);
    const examBase = {
      ...original,
      mode: 'exam' as const,
      examFinished: false,
      modality: 'color' as const,
      frozen: false,
      activeMeasurementId: 'ar-pisa-radius',
      color: { ...DEFAULT_COLOR, scaleMps: 0.62, baselineShiftMps: 0.24, invert: false },
      probe: parasternalProbe,
    };
    const cuePlax = derivePisaCue(examBase, { frozen: false, phase: 0.6, mitralNeck: null, aorticNeck: null, tricuspidNeck: null, view: { bestViewId: 'plax' } as SimOutput['view'] });
    const cueOff = derivePisaCue(examBase, { frozen: false, phase: 0.6, mitralNeck: null, aorticNeck: null, tricuspidNeck: null, view: { bestViewId: 'psax-av' } as SimOutput['view'] });
    const cueNull = derivePisaCue(examBase, { frozen: false, phase: 0.6, mitralNeck: null, aorticNeck: null, tricuspidNeck: null, view: undefined });
    assert.equal(cuePlax?.vaCmS, 38);
    assert.equal(cueOff?.vaCmS, cuePlax?.vaCmS, 'Blind exam Va must not flip when hidden bestViewId changes');
    assert.equal(cueNull?.vaCmS, cuePlax?.vaCmS);
    const cueApical = derivePisaCue({ ...examBase, probe: apicalProbe }, { frozen: false, phase: 0.6, mitralNeck: null, aorticNeck: null, tricuspidNeck: null, view: { bestViewId: 'plax' } as SimOutput['view'] });
    assert.equal(cueApical?.vaCmS, 86, 'Apical probe skin window computes toward-probe AR direction regardless of hidden view');
  } finally {
    useSimStore.setState(original, true);
    useHudStore.getState().setHud(prevHud);
  }
});
