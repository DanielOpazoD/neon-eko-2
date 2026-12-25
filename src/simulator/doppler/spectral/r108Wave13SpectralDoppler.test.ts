import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { add, scale } from '@/core/vec3';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import {
  isUntouchedPresetPose,
  spectralCursorForView,
  spectralDefaultForView,
} from '@/app/store/acquisitionSlice';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { spectralDefaultsFor } from './spectrum';

function makeBaseInput(caseId: string, probe: ReturnType<typeof canonicalControl>) {
  return {
    caseId,
    patient: REST_PATIENT,
    probe,
    settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
    modality: '2d' as const,
    frozen: false,
    cineOffset: 0,
    color: { ...DEFAULT_COLOR },
    spectral: spectralDefaultsFor('pw'),
    cursorThetaRad: 0,
    gateDepthCm: 10,
    quality: 'low' as const,
    display: { width: 640, height: 480 },
    rendererBackend: 'procedural' as const,
    anatomy: 'analytic' as const,
    imageFormation: 'lattice' as const,
    artifactOverrides: null,
    needSegments: false,
    needStructure: true,
    sessionEpoch: 0,
    hintViewId: null,
    paused: false,
  };
}

describe('Wave 13 · Spectral Doppler Envelopes & Alignment Fidelity (RV TDI, AR A3C CW, In-Plane RVOT PW)', () => {
  it('13A: resolves continuous valid phase-deterministic RV-focused TDI S′ across all 11 cases and respects exam & manual guards', async () => {
    const rvSpec = MEASUREMENT_SPECS.find((m) => m.id === 'rv-s-prime')!;
    const measured: Record<string, number> = {};
    for (const meta of listCases()) {
      const c = loadCaseById(meta.id);
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const init = makeBaseInput(c.id, canonicalControl(getViewTarget('rv-focused')!, heart, thorax));
      const core = new SimulatorCore(c, init);
      try {
        for (let i = 0; i < 4; i++) core.step(0.05, false);
        const canonA = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
        for (let i = 0; i < 6; i++) core.step(0.05, false);
        const canonB = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
        assert.ok(canonA?.kind === 'canonicalControl' && canonA.rvTdi, `${c.id}: canonicalControl(rv-focused) must include rvTdi`);
        assert.ok(canonB?.kind === 'canonicalControl' && canonB.rvTdi);
        assert.equal(canonA.rvTdi.cursorThetaRad, canonB.rvTdi.cursorThetaRad, `${c.id}: focusRvTdiCursor must be phase-deterministic (theta)`);
        assert.equal(canonA.rvTdi.gateDepthCm, canonB.rvTdi.gateDepthCm, `${c.id}: focusRvTdiCursor must be phase-deterministic (depth)`);

        core.setInput({
          ...init,
          probe: canonA.control,
          modality: 'tdi',
          spectral: spectralDefaultsFor('tdi'),
          cursorThetaRad: canonA.rvTdi.cursorThetaRad,
          gateDepthCm: canonA.rvTdi.gateDepthCm,
        });
        let lastHud = null;
        for (let i = 0; i < 46; i++) lastHud = core.step(0.05, i === 45);
        assert.ok(lastHud?.view && lastHud.gate?.peakFlowStructure === Structure.RvWall, `${c.id}: TDI gate must track RvWall center cleanly`);
        const tech = evaluateTechnique(rvSpec, {
          modality: 'tdi',
          viewId: lastHud.view.bestViewId,
          viewScore: lastHud.view.score,
          gate: lastHud.gate,
          phase: lastHud.phase,
          settings: init.settings,
          spectral: spectralDefaultsFor('tdi'),
        } as unknown as Parameters<typeof evaluateTechnique>[1]);
        const invalidFinding = tech.findings.find((f) => f.level === 'invalid');
        assert.equal(invalidFinding, undefined, `${c.id}: rv-s-prime technique must have zero invalid findings (${JSON.stringify(tech.findings)})`);

        const res = core.request({ kind: 'autoMeasureStrip', target: 'rv-s-prime' });
        assert.ok(
          res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'rv-s-prime',
          `${c.id}: rv-s-prime auto-measure must succeed (${JSON.stringify(res)})`,
        );
        measured[c.id] = res.result.sPrime.velocityMps * 100;
      } finally {
        core.dispose();
      }
    }
    assert.ok(measured['normal-excellent-window']! >= 11.5, `Normal RV S′ must be >= 11.5 cm/s (got ${measured['normal-excellent-window']!.toFixed(1)})`);
    assert.ok(measured['aortic-regurgitation-severe']! >= 11.5, `AR normal RV S′ must stay within ±12% of 13 cm/s (got ${measured['aortic-regurgitation-severe']!.toFixed(1)})`);
    assert.ok(measured['mvp-primary-mr']! >= 11.5, `MVP normal RV S′ must stay within ±12% of 13 cm/s (got ${measured['mvp-primary-mr']!.toFixed(1)})`);
    assert.ok(measured['pulmonary-hypertension-rv']! <= 8.5, `PH RV S′ must show systolic dysfunction <= 8.5 cm/s (got ${measured['pulmonary-hypertension-rv']!.toFixed(1)})`);

    // Static fallback + store guards (untouched preset, manual drag persistence, manual probe move, exam mode)
    assert.deepEqual(spectralCursorForView('tdi', 'rv-focused', 16, (80 * Math.PI) / 180), {
      cursorThetaRad: -0.33,
      gateDepthCm: 12.0,
    });
    const savedSim = useSimStore.getState();
    const savedHud = useHudStore.getState();
    const savedReq = frameBus.request;
    try {
      const c = loadCaseById('pulmonary-hypertension-rv');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const basePose = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
      const trAligned = { ...basePose, u: basePose.u + 0.6 };
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'rv-focused') {
          return {
            kind: 'canonicalControl',
            control: basePose,
            trCw: { control: trAligned, cursorThetaRad: -0.18, gateDepthCm: 11.4 },
            rvTdi: { cursorThetaRad: -0.355, gateDepthCm: 12.25 },
          };
        }
        return null;
      };
      useSimStore.setState({
        mode: 'sandbox',
        examFinished: false,
        caseId: 'pulmonary-hypertension-rv',
        anatomy: 'analytic',
        patient: REST_PATIENT,
        modality: '2d',
        frozen: false,
        presetAnim: null,
        trCwPreset: null,
        cursorByMode: {},
        cursorCustom: false,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      });
      await useSimStore.getState().startPresetView('rv-focused', { byLearner: true });
      useSimStore.getState().setModality('tdi');
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - -0.355) < 1e-4);
      assert.ok(Math.abs(useSimStore.getState().gateDepthCm - 12.25) < 1e-4);

      // Manual TDI cursor drag survives tdi -> 2d -> tdi without being overwritten by rvTdi
      useSimStore.getState().setCursor(-0.22, 10.8);
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setModality('tdi');
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - -0.22) < 1e-4);
      assert.ok(Math.abs(useSimStore.getState().gateDepthCm - 10.8) < 1e-4);

      // Manual probe move clears trCwPreset so rvTdi never hijacks learner probe placement
      useSimStore.getState().setModality('2d');
      useSimStore.getState().setProbe(nudgedControl(basePose, 5, 0));
      assert.equal(useSimStore.getState().trCwPreset, null);

      // Exam mode never applies rvTdi hint cursor
      useSimStore.setState({
        mode: 'exam',
        modality: '2d',
        probe: basePose,
        trCwPreset: {
          viewId: 'rv-focused',
          base: basePose,
          trAligned,
          cursorThetaRad: -0.18,
          gateDepthCm: 11.4,
          alignedForTr: false,
          rvTdi: { cursorThetaRad: -0.355, gateDepthCm: 12.25 },
        },
        cursorThetaRad: 0.05,
        gateDepthCm: 9.0,
        cursorByMode: {},
        cursorCustom: false,
      });
      useSimStore.getState().setModality('tdi');
      assert.equal(useSimStore.getState().cursorThetaRad, 0.05);
      assert.equal(useSimStore.getState().gateDepthCm, 9.0);
    } finally {
      frameBus.request = savedReq;
      useSimStore.setState(savedSim);
      useHudStore.setState(savedHud);
    }
  });

  it('13B: keeps A3C/A5C AR CW continuous & phase-deterministic, supports reversible A3C 2D<->CW roundtrip, and guards focus/exam/manual', async () => {
    const c = loadCaseById('aortic-regurgitation-severe');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const probeA3c = canonicalControl(getViewTarget('a3c')!, heart, thorax);
    for (const vid of ['a3c', 'a5c'] as const) {
      const probe = canonicalControl(getViewTarget(vid)!, heart, thorax);
      const init = makeBaseInput(c.id, probe);
      const core = new SimulatorCore(c, init);
      try {
        for (let i = 0; i < 4; i++) core.step(0.05, false);
        const arA = core.request({ kind: 'canonicalControl', viewId: vid, focus: 'ar-cw' });
        const avA = core.request({ kind: 'canonicalControl', viewId: vid, focus: 'av-cw' });
        for (let i = 0; i < 7; i++) core.step(0.05, false);
        const arB = core.request({ kind: 'canonicalControl', viewId: vid, focus: 'ar-cw' });
        const avB = core.request({ kind: 'canonicalControl', viewId: vid, focus: 'av-cw' });
        assert.ok(arA?.kind === 'canonicalControl' && arB?.kind === 'canonicalControl');
        assert.ok(avA?.kind === 'canonicalControl' && avB?.kind === 'canonicalControl');
        assert.equal(arA.control.u, arB.control.u, `${vid}: focusArCw must be phase-deterministic (u)`);
        assert.equal(arA.cursorThetaRad, arB.cursorThetaRad, `${vid}: focusArCw must be phase-deterministic (theta)`);
        assert.equal(avA.control.u, avB.control.u, `${vid}: focusAvCw must be phase-deterministic (u)`);

        if (vid === 'a3c') {
          for (let i = 0; i < 12; i++) core.step(0.05, false);
          const aim = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
          assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok);
          core.setInput({
            ...init,
            modality: 'cw',
            cursorThetaRad: aim.result.thetaRad,
            gateDepthCm: aim.result.rCm,
            spectral: { ...spectralDefaultsFor('cw'), scaleMps: 4.5, baselineShiftMps: 1.25 },
          });
          for (let i = 0; i < 51; i++) core.step(0.05, false);
          const arAuto = core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' });
          assert.ok(
            arAuto?.kind === 'autoMeasureStrip' && arAuto.result.ok && arAuto.result.target === 'ar-pht' && arAuto.result.pht,
            `Severe AR A3C av-cw must recover non-null PHT: ${JSON.stringify(arAuto)}`,
          );
          assert.ok(arAuto.result.pht.phtMs >= 110 && arAuto.result.pht.phtMs <= 260);
        }

        core.setInput({ ...init, modality: '2d' });
        core.step(0.05, false);
        core.setInput({
          ...init,
          probe: arA.control,
          modality: 'cw',
          cursorThetaRad: arA.cursorThetaRad!,
          gateDepthCm: arA.gateDepthCm!,
          spectral: { ...spectralDefaultsFor('cw'), scaleMps: 4.5, baselineShiftMps: 1.0 },
        });
        for (let i = 0; i < 51; i++) core.step(0.05, false);
        const arAligned = core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' });
        assert.ok(
          arAligned?.kind === 'autoMeasureStrip' && arAligned.result.ok && arAligned.result.target === 'ar-pht' && arAligned.result.pht,
          `Aligned ${vid} focusArCw must recover non-null PHT: ${JSON.stringify(arAligned)}`,
        );
      } finally {
        core.dispose();
      }
    }

    // Store reversible A3C 2D -> CW -> 2D -> CW roundtrip + focus:'mr' guard + null fallback + manual/exam guards
    const savedSim = useSimStore.getState();
    const savedHud = useHudStore.getState();
    const savedReq = frameBus.request;
    try {
      const arPose = { ...probeA3c, u: probeA3c.u + 1.0, v: probeA3c.v - 0.8 };
      let requestedFocuses: (string | undefined)[] = [];
      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'a3c') {
          requestedFocuses.push(req.focus);
          return req.focus === 'ar-cw'
            ? { kind: 'canonicalControl', control: arPose, cursorThetaRad: 0.14, gateDepthCm: 12.2 }
            : { kind: 'canonicalControl', control: probeA3c };
        }
        return null;
      };
      useSimStore.setState({
        mode: 'sandbox',
        examFinished: false,
        caseId: 'aortic-regurgitation-severe',
        anatomy: 'analytic',
        patient: REST_PATIENT,
        modality: '2d',
        frozen: false,
        presetAnim: null,
        a5cFramedPreset: null,
        activeMeasurementId: null,
        cursorByMode: {},
        cursorCustom: false,
        settings: { ...DEFAULT_ACQUISITION, tgcDb: [...DEFAULT_ACQUISITION.tgcDb] },
      });
      await useSimStore.getState().startPresetView('a3c', { byLearner: true });
      const anim = useSimStore.getState().presetAnim;
      if (anim) useSimStore.getState().tickPresetAnimation(anim.startMs + anim.durationMs + 50);
      const framedA3c = useSimStore.getState().probe;
      assert.equal(useSimStore.getState().a5cFramedPreset?.viewId, 'a3c');

      // 2D -> CW aligns onto arPose & cursor
      useSimStore.getState().setModality('cw');
      assert.ok(isUntouchedPresetPose(arPose, useSimStore.getState().probe));
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - 0.14) < 1e-4);
      assert.equal(useSimStore.getState().a5cFramedPreset?.active, true);

      // CW -> 2D restores clean -6° 2D framing pose
      useSimStore.getState().setModality('2d');
      assert.ok(isUntouchedPresetPose(framedA3c, useSimStore.getState().probe));
      assert.equal(useSimStore.getState().a5cFramedPreset?.active, false);

      // 2D -> CW again re-applies arPose & cursor identically
      useSimStore.getState().setModality('cw');
      assert.ok(isUntouchedPresetPose(arPose, useSimStore.getState().probe));
      assert.ok(Math.abs(useSimStore.getState().cursorThetaRad - 0.14) < 1e-4);

      // Manual probe move clears preset
      useSimStore.getState().setProbe(nudgedControl(arPose, 6, 0));
      assert.equal(useSimStore.getState().a5cFramedPreset, null);

      // Active MR measurement (focus:'mr') must NOT request ar-cw/av-cw override
      requestedFocuses = [];
      useSimStore.setState({ modality: '2d', activeMeasurementId: 'mr-vmax', a5cFramedPreset: null });
      await useSimStore.getState().startPresetView('a3c', { byLearner: true });
      assert.deepEqual(requestedFocuses, ['mr']);
      assert.equal(useSimStore.getState().a5cFramedPreset, null);

      // Exam mode never steps probe on CW entry
      useSimStore.setState({
        mode: 'exam',
        modality: '2d',
        probe: framedA3c,
        activeMeasurementId: null,
        a5cFramedPreset: { viewId: 'a3c', framed: framedA3c, outflow: arPose, cursorThetaRad: 0.14, gateDepthCm: 12.2, active: false },
      });
      useSimStore.getState().setModality('cw');
      assert.ok(isUntouchedPresetPose(framedA3c, useSimStore.getState().probe));
    } finally {
      frameBus.request = savedReq;
      useSimStore.setState(savedSim);
      useHudStore.setState(savedHud);
    }
  });

  it('13C: places focusRvotPw strictly inside in-plane PA/RVOT blood across all 11 cases (including hocm-sam) and frames Normal unaliased', () => {
    for (const meta of listCases()) {
      const c = loadCaseById(meta.id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const init = makeBaseInput(c.id, canonicalControl(getViewTarget('psax-av')!, heart, thorax));
      const core = new SimulatorCore(c, init);
      try {
        for (let i = 0; i < 4; i++) core.step(0.05, false);
        const aligned = core.request({ kind: 'canonicalControl', viewId: 'psax-av', focus: 'rvot-pw' });
        assert.ok(
          aligned?.kind === 'canonicalControl' &&
            typeof aligned.cursorThetaRad === 'number' &&
            typeof aligned.gateDepthCm === 'number',
        );
        const bf = beamFrameFromPose(poseFromControl(thorax, aligned.control));
        const dir = add(
          scale(bf.forward, Math.cos(aligned.cursorThetaRad)),
          scale(bf.lateral, Math.sin(aligned.cursorThetaRad)),
        );
        const s = makeSample();
        const pvDur = tables.timings.pulmonaryCloseS - tables.timings.pulmonaryOpenS;
        let bloodHits = 0;
        for (const u of [0.22, 0.48, 0.74]) {
          const ph = (tables.timings.pulmonaryOpenS + u * pvDur) / tables.rrS;
          const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
          const pt = torsoToHeart(heart.frame, add(bf.origin, scale(dir, aligned.gateDepthCm)));
          if (
            classifyHeart(heart, hp, pt.x, pt.y, pt.z, s) &&
            s.tissue === Tissue.Blood &&
            (s.structure === Structure.PulmonaryArtery || s.structure === Structure.Rvot)
          ) {
            bloodHits++;
          }
        }
        assert.equal(
          bloodHits,
          3,
          `${c.id}: focusRvotPw gate (${aligned.cursorThetaRad.toFixed(3)}, ${aligned.gateDepthCm.toFixed(2)}) must sit in PA/RVOT blood on 3/3 systolic phases (got ${bloodHits}/3)`,
        );
        if (c.id === 'hocm-sam' || c.id === 'normal-excellent-window' || c.id === 'pulmonary-hypertension-rv') {
          const defSp = spectralDefaultForView('pw', 'psax-av', c.id);
          core.setInput({
            ...init,
            probe: aligned.control,
            modality: 'pw',
            cursorThetaRad: aligned.cursorThetaRad,
            gateDepthCm: aligned.gateDepthCm,
            spectral: { ...spectralDefaultsFor('pw'), ...defSp },
          });
          for (let i = 0; i < 45; i++) core.step(0.05, false);
          const at = core.request({ kind: 'autoMeasureStrip', target: 'rvot-at' });
          assert.ok(
            at?.kind === 'autoMeasureStrip' && at.result.ok && at.result.target === 'rvot-at',
            `${c.id}: rvot-at auto-measure on focusRvotPw must succeed (${JSON.stringify(at)})`,
          );
        }
      } finally {
        core.dispose();
      }
    }

    const normDef = spectralDefaultForView('pw', 'psax-av', 'normal-excellent-window');
    const phDef = spectralDefaultForView('pw', 'psax-av', 'pulmonary-hypertension-rv');
    assert.ok(normDef.scaleMps - normDef.baselineShiftMps >= 1.05, 'Normal PSAX-AV PW default must fit -1.01 m/s dome unaliased');
    assert.equal(phDef.scaleMps, 0.65, 'PH PSAX-AV PW default keeps tight ±0.65 m/s scale for flying-W notch detail');
  });
});
