import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { getCaseModels } from '@/app/caseModels';
import { buildReviewReport, parseReviewReport } from '@/app/review';
import { useHudStore, useSimStore } from '@/app/store';
import { cancelPendingPresets } from '@/app/store/helpers';
import { captureCurrentStudyStill } from '@/app/studyCapture';
import { buildInput } from '@/app/useSimulation';
import { loadCaseById } from '@/cases';
import { REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { caseWithWindowDifficulty, WINDOW_DIFFICULTIES } from '@/simulator/anatomy/windowDifficulty';
import { FREE_BREATHING_LUNG_SHIFT_CM } from '@/simulator/cardiac-cycle/respiration';
import { patientModelKey, simInputKey, stripAcquisitionKey } from '@/simulator/core/acquisitionKeys';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { sameAcquisitionPose } from '@/simulator/measurements/acquisitionPose';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { AcquireTab, showsIvcSniffToggle } from '@/ui/console/AcquireTab';
import { reviewExportInput } from '@/ui/ReviewPanel';

const normal = 'normal-excellent-window';

function assertPackedFrame({ scene, beam, spec }: CineFrame) {
  const { physics: p, thorax } = scene;
  const packed = allocPacked();
  packScene(scene, beam, spec, packed);
  const clutter = (p.clutterLevel * 2.5 + p.windowAttenuation * 0.8) *
    (p.harmonics ? 0.35 : 1) * Math.sqrt(2.5 / p.frequencyMHz);
  for (const [slot, value] of Object.entries({
    WINDOW_ATTEN: p.windowAttenuation,
    CLUTTER: clutter,
    TH_CHESTWALL: thorax.chestWall,
    TH_LUNGSHIFT: thorax.lungShiftCm,
    TH_COL_SHIFT: thorax.columnShiftCm,
    HF_OZ: scene.heart.frame.origin.z,
  })) assert.equal(packed.data[PARAM_OFFSET[slot]!], Math.fround(value), slot);
}

describe('Acoustic window and tidal respiration', () => {
  it('preserves the cached case and distinguishes every model, client input and strip', () => {
    const source = loadCaseById(normal);
    const snapshot = structuredClone(source);
    const base = baseInput();
    assert.equal(caseWithWindowDifficulty(source), source);
    assert.equal(getCaseModels(normal, REST_PATIENT), getCaseModels(normal, REST_PATIENT, 'case'));
    assert.equal(simInputKey(base), simInputKey({ ...base, windowDifficulty: undefined }));
    const inputs = WINDOW_DIFFICULTIES.map(windowDifficulty => ({ ...base, windowDifficulty }));
    for (const key of [patientModelKey, simInputKey, stripAcquisitionKey]) {
      assert.equal(new Set(inputs.map(key)).size, inputs.length);
    }
    assert.equal(sameAcquisitionPose(base, { ...base, windowDifficulty: 'optimal' }), false);
    const seen = new Set();
    for (const difficulty of WINDOW_DIFFICULTIES) {
      const models = getCaseModels(normal, REST_PATIENT, difficulty);
      assert.equal(models, getCaseModels(normal, REST_PATIENT, difficulty));
      seen.add(models);
      const c = models.caseDef;
      if (difficulty !== 'case') {
        assert.notEqual(c, source);
        assert.notEqual(c.acousticWindow, source.acousticWindow);
        assert.notEqual(c.bodyHabitus, source.bodyHabitus);
        assert.equal(c.anatomy, source.anatomy);
        assert.equal(c.hemodynamics, source.hemodynamics);
      }
      if (difficulty === 'optimal') assert.equal(c.acousticWindow.lungOverlapCm, 0);
    }
    assert.equal(seen.size, inputs.length);
    assert.deepEqual(loadCaseById(normal), snapshot);
  });

  it('rebuilds the active CPU scene and GPU parameters without retaining stale cine or persistence', () => {
    const input = baseInput();
    const source = loadCaseById(normal);
    const core = new SimulatorCore(source, input);
    try {
      const { cine } = core as unknown as { cine: CineBuffer };
      const original = core.models.thorax;
      const truth = core.truth;
      const aim = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(aim?.kind === 'canonicalControl');
      core.setInput({ ...input, probe: aim.control });
      core.step(0.1, false);
      const baseline = cine.newest!;
      let previous = baseline;
      for (const windowDifficulty of ['optimal', 'moderate', 'difficult', 'case'] as const) {
        core.setInput({ ...input, probe: aim.control, windowDifficulty });
        assert.equal(cine.length, 0);
        core.step(0, false);
        const frame = cine.newest!;
        const { thorax, physics } = frame.scene;
        assert.equal(frame.acquisition.windowDifficulty, windowDifficulty);
        assert.equal(frame.acquisition.modelVersion, previous.acquisition.modelVersion + 1);
        assert.equal(frame.formation.persistence, 0);
        assert.notEqual(thorax, previous.scene.thorax);
        assertPackedFrame(frame);
        assert.equal(core.truth, truth);
        if (windowDifficulty === 'moderate' || windowDifficulty === 'difficult') {
          assert.ok(thorax.chestWall > previous.scene.thorax.chestWall);
          assert.ok(thorax.lungShiftCm > previous.scene.thorax.lungShiftCm);
          assert.ok(physics.windowAttenuation > previous.scene.physics.windowAttenuation);
          assert.ok(physics.clutterLevel > previous.scene.physics.clutterLevel);
          assert.ok(frame.scene.heart.frame.origin.z < previous.scene.heart.frame.origin.z);
          assert.notDeepEqual(frame.structure, previous.structure);
        }
        previous = frame;
      }
      assert.deepEqual(core.models.thorax, original);
      assert.equal(core.caseDef, source);
      assert.equal(previous.scene.physics.windowAttenuation, baseline.scene.physics.windowAttenuation);
      assert.deepEqual(previous.structure, baseline.structure);
    } finally {
      core.dispose();
    }
  });

  it('keeps AR reference values independent of wall thickness, including a cold start and a breathing change', () => {
    const source = loadCaseById('aortic-regurgitation-severe');
    const base = baseInput();
    const hard = baseInput({ windowDifficulty: 'difficult' });
    const a = new SimulatorCore(source, base), b = new SimulatorCore(source, hard);
    try {
      assert.deepEqual(a.truth, b.truth);
      const patient = { ...base.patient, respiration: 'free-breathing' as const };
      a.setInput({ ...base, patient });
      b.setInput({ ...hard, patient });
      assert.deepEqual(a.truth, b.truth);
    } finally {
      a.dispose();
      b.dispose();
    }
  });

  it('uses the displayed PW frame for frozen provenance, review replay and saved stills', () => {
    const store = useSimStore.getState(), oldHud = useHudStore.getState();
    const source = loadCaseById(normal);
    const input = baseInput({ modality: 'pw', windowDifficulty: 'moderate' });
    const core = new SimulatorCore(source, input);
    try {
      const live = core.step(0.1)!;
      const pending = { ...input, frozen: true, windowDifficulty: 'optimal' as const };
      core.setInput(pending);
      const hud = core.step(0)!;
      assert.ok(hud.frozen);
      assert.equal(hud.acquisition?.windowDifficulty, 'moderate');
      assert.equal(hud.acquisition?.stripAcquisitionId, live.acquisition?.stripAcquisitionId);
      const exported = reviewExportInput(pending, hud);
      assert.equal(exported.windowDifficulty, 'moderate');
      const report = buildReviewReport({
        caseId: normal, caseTitle: source.title, mode: 'sandbox', workerMode: 'inline',
        input: exported, hud, note: '', markers: [],
      });
      useSimStore.setState({ mode: 'sandbox', frozen: true, windowDifficulty: 'optimal', captures: [] });
      useHudStore.setState({ hud });
      assert.equal(captureCurrentStudyStill(() => 'data:image/jpeg;base64,AA=='), 'saved');
      assert.equal(useSimStore.getState().captures[0]?.windowDifficulty, 'moderate');
      store.loadReviewReport(parseReviewReport(JSON.stringify(report))!);
      assert.equal(useSimStore.getState().windowDifficulty, 'moderate');
      core.setInput({ ...pending, frozen: false });
      const resumed = core.step(0.1)!;
      assert.equal(resumed.acquisition?.windowDifficulty, 'optimal');
      assert.notEqual(resumed.acquisition?.stripAcquisitionId, live.acquisition?.stripAcquisitionId);
    } finally {
      core.dispose();
      useSimStore.setState(store, true);
      useHudStore.setState(oldHud, true);
    }
  });

  it('keeps manual breathing across A4C, RV-focused and PLAX, including the moving lung and reciprocal PW inflows', async () => {
    const store = useSimStore.getState();
    const c = loadCaseById('pericardial-effusion-tamponade');
    try {
      store.setMode('sandbox');
      store.loadCase(c.id);
      store.setWindowDifficulty('moderate');
      store.setPatient({ respiration: 'free-breathing' });
      for (const view of ['a4c', 'rv-focused', 'plax']) {
        await store.startPresetView(view);
        store.tickPresetAnimation(Infinity);
        const input = buildInput({ width: 320, height: 260 });
        assert.equal(input.patient.respiration, 'free-breathing');
        assert.equal(input.windowDifficulty, 'moderate');
        assert.equal(useSimStore.getState().respirationSource, 'manual');
        assert.equal(useSimStore.getState().targetViewId, view);
        if (view === 'rv-focused') continue;
        const core = new SimulatorCore(c, { ...baseInput({ modality: 'pw' }), patient: input.patient,
          probe: input.probe, windowDifficulty: input.windowDifficulty });
        try {
          const { cine } = core as unknown as { cine: CineBuffer };
          core.step(0, false);
          const exp = cine.newest!;
          for (let i = 1; i <= 16; i++) core.step(0.1, false, { render2d: i === 16 });
          const insp = cine.newest!;
          assertPackedFrame(insp);
          const shift = insp.scene.thorax.lungShiftCm - exp.scene.thorax.lungShiftCm;
          assert.ok(Math.abs(shift - FREE_BREATHING_LUNG_SHIFT_CM) < 1e-6);
          const mv = (f: CineFrame) => Math.max(...f.tables.mitralSpectralMlps) / f.tables.mvEffectiveAreaCm2;
          const tv = (f: CineFrame) => Math.max(...f.tables.tricuspidFlowMlps) / f.tables.tvEffectiveAreaCm2;
          assert.ok(mv(insp) < mv(exp) && tv(insp) > tv(exp));
        } finally {
          core.dispose();
        }
      }
      await store.startPresetView('subcostal-ivc');
      store.tickPresetAnimation(Infinity);
      const sub = useSimStore.getState();
      assert.ok(showsIvcSniffToggle({ mode: sub.mode, targetViewId: sub.targetViewId,
        bestViewId: null, probeU: sub.probe.u, probeV: sub.probe.v }));
      store.setPatient({ respiration: 'inspiration' });
      assert.equal(useSimStore.getState().patient.respiration, 'inspiration');
      await store.startPresetView('plax');
      assert.equal(useSimStore.getState().patient.respiration, 'expiration');
    } finally {
      cancelPendingPresets();
      useSimStore.setState(store, true);
    }
  });

  it('keeps controls collapsed, locks exam difficulty at every entry point and retains active-exam breathing', () => {
    const store = useSimStore.getState();
    const initial = useSimStore.getInitialState();
    const originalMode = initial.mode;
    try {
      initial.mode = 'sandbox';
      const html = renderToStaticMarkup(createElement(AcquireTab));
      const patient = /<details class="adv"><summary>Paciente<\/summary>(.*?)<\/details>/.exec(html)?.[1] ?? '';
      assert.match(patient, /Respiración libre/);
      assert.match(patient, /Ventana acústica/);
      for (const choice of WINDOW_DIFFICULTIES) assert.ok(patient.includes(`value="${choice}"`));
      store.setMode('sandbox');
      store.loadCase(normal);
      store.setWindowDifficulty('optimal');
      store.toggleFreeze();
      store.setWindowDifficulty('difficult');
      assert.equal(useSimStore.getState().windowDifficulty, 'optimal');
      store.setMode('exam', normal);
      initial.mode = 'exam';
      const exam = renderToStaticMarkup(createElement(AcquireTab));
      assert.doesNotMatch(exam, /Ventana acústica/);
      assert.match(exam, /aria-label="Respiración libre" aria-pressed="false"/);
      store.setWindowDifficulty('optimal');
      store.loadReviewReport(buildReviewReport({ caseId: normal, caseTitle: '', mode: 'sandbox',
        workerMode: 'inline', input: baseInput({ windowDifficulty: 'optimal' }), hud: null, note: '', markers: [] }));
      store.setPatient({ respiration: 'free-breathing' });
      assert.equal(useSimStore.getState().windowDifficulty, 'case');
      const input = buildInput({ width: 320, height: 260 });
      assert.equal(input.patient.respiration, 'free-breathing');
      assert.equal(input.windowDifficulty, 'case');
      useSimStore.setState({ windowDifficulty: 'optimal' });
      assert.equal(buildInput(input.display).windowDifficulty, 'case');
    } finally {
      initial.mode = originalMode;
      useSimStore.setState(store, true);
    }
  });
});
