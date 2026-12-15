import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { dot, length, sub, v3 } from '@/core/vec3';
import { qRotate } from '@/core/quat';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { aha17FromCode } from '@/simulator/anatomy/lvSegments';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimRequest } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, nudgedControl, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { ACOUSTIC_GLSL_CONSTANTS, AV_GRAZING_DIFFUSE_BOOST } from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { applyConsole } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { frameBus } from '@/app/frameBus';
import { START_PROBE, useSimStore } from '@/app/store';
import { canonicalControl, getViewTarget } from './viewTargets';

describe('R25 G4 View Framing & Open-Cusp Acoustics', () => {
  it('#4b-1 defaults PLAX depth to 18 cm in significant pericardial effusion so DescAo is unclipped while keeping non-effusion PLAX at 16 cm', async (t) => {
    t.mock.method(frameBus, 'request', async (request: SimRequest) =>
      request.kind === 'canonicalControl' ? { kind: 'canonicalControl', control: START_PROBE } : null,
    );
    const sim = useSimStore.getState();
    const origCaseId = sim.caseId;
    try {
      // Tamponade (effusionCm = 2.2 >= 1.0): opening jump and learner PLAX preset both default to 18 cm
      sim.loadCase('pericardial-effusion-tamponade');
      await sim.startPresetView('plax', { instant: true });
      assert.equal(useSimStore.getState().settings.depthCm, 18);
      assert.equal(useSimStore.getState().presetDepthCm, 18);

      // Returning to PLAX from a shallower preset (PSAX apex = 14 cm) restores 18 cm in tamponade
      await sim.startPresetView('psax-apex', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 14);
      await sim.startPresetView('plax', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 18);

      // Learner's custom manual depth is preserved
      useSimStore.getState().setSettings({ depthCm: 15 });
      await sim.startPresetView('plax', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 15);

      // Non-effusion PLAX stays at 16 cm
      sim.loadCase('normal-excellent-window');
      await sim.startPresetView('plax', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 16);
    } finally {
      sim.loadCase(origCaseId);
    }

    // Geometry: in tamponade PLAX, DescAo posterior wall exceeds 16 cm and is 100% unclipped inside 18 cm
    const tamp = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax, tables } = buildCaseModels(tamp, REST_PATIENT);
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
    const classify = sceneClassifier({ heart, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0.0)), thorax });
    const q = makeSample();
    let minWallR = Infinity;
    let maxWallR = 0;
    const sectorRad = (80 * Math.PI) / 180;
    for (let li = 0; li < 160; li++) {
      const th = (li / 159 - 0.5) * sectorRad;
      const dx = beam.forward.x * Math.cos(th) + beam.lateral.x * Math.sin(th);
      const dy = beam.forward.y * Math.cos(th) + beam.lateral.y * Math.sin(th);
      const dz = beam.forward.z * Math.cos(th) + beam.lateral.z * Math.sin(th);
      for (let si = 0; si < 360; si++) {
        const r = ((si + 0.5) * 18) / 360;
        classify(beam.origin.x + dx * r, beam.origin.y + dy * r, beam.origin.z + dz * r, q);
        if (q.structure === Structure.DescendingAorta && q.tissue === Tissue.VesselWall) {
          minWallR = Math.min(minWallR, r);
          maxWallR = Math.max(maxWallR, r);
        }
      }
    }
    assert.ok(minWallR > 13.5 && maxWallR > 16.2, `DescAo wall [${minWallR.toFixed(2)}, ${maxWallR.toFixed(2)}] cm`);
    assert.ok(maxWallR < 17.6, `DescAo posterior wall ${maxWallR.toFixed(2)} cm must be fully unclipped at 18 cm`);
  });

  it('#5b lifts both open aortic cusps symmetrically above aortic blood in A3C & A5C systole (HIGH) with 1:1 GLSL parity', () => {
    // 1:1 CPU <-> WebGL2 constant & shader wiring
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.AV_GRAZING_DIFFUSE_BOOST, AV_GRAZING_DIFFUSE_BOOST);
    assert.ok(GLSL_PASS_A_MAIN.includes('AV_GRAZING_DIFFUSE_BOOST'));
    assert.ok(GLSL_PASS_A_SIDE_MAIN.includes('AV_GRAZING_DIFFUSE_BOOST'));
    assert.ok(GLSL_PASS_A_MAIN.includes('uElevK == 0.0 && structure == S_AV'));

    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const renderer = new ProceduralSliceRenderer();
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
    const spec = { ...polarSpecFor(settings, 'high'), elevationSamples: 3 as const };
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.2));
    const physics = scenePhysicsFor(c, settings, { bloodFrame: 0 });

    const measureCusps = (viewId: 'a3c' | 'a5c' | 'plax') => {
      const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(viewId), heart, thorax)), 1);
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, heartPose: hp, thorax, physics }, beam, spec, 0.2, frame);
      const gray = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, gray);
      const avPts: { li: number; g: number }[] = [];
      const blood: number[] = [];
      for (let li = 0; li < spec.lines; li++) {
        for (let si = 0; si < spec.samples; si++) {
          const idx = li * spec.samples + si;
          if (frame.structure[idx] === Structure.AorticValve && frame.tissue[idx] === Tissue.Valve) {
            avPts.push({ li, g: gray[idx]! });
          } else if (frame.structure[idx] === Structure.AorticRoot && frame.tissue[idx] === Tissue.Blood) {
            blood.push(gray[idx]!);
          }
        }
      }
      const meanLi = avPts.reduce((a, p) => a + p.li, 0) / Math.max(1, avPts.length);
      const sideA = avPts.filter((p) => p.li < meanLi).map((p) => p.g);
      const sideB = avPts.filter((p) => p.li >= meanLi).map((p) => p.g);
      const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
      return {
        nA: sideA.length,
        nB: sideB.length,
        meanA: mean(sideA),
        meanB: mean(sideB),
        maxA: Math.max(0, ...sideA),
        maxB: Math.max(0, ...sideB),
        bloodMean: mean(blood),
      };
    };

    const a3c = measureCusps('a3c');
    assert.ok(a3c.nA >= 15 && a3c.nB >= 15, `A3C open cusps nA=${a3c.nA}, nB=${a3c.nB}`);
    assert.ok(
      a3c.meanB >= 100 && a3c.meanB >= a3c.bloodMean + 28,
      `A3C dim cusp mean=${a3c.meanB.toFixed(1)} must lift cleanly above blood=${a3c.bloodMean.toFixed(1)}`,
    );
    assert.ok(a3c.maxB >= 130, `A3C dim cusp max=${a3c.maxB} must be >= 130`);
    assert.ok(a3c.meanA >= 120 && a3c.meanA <= 160, `A3C bright cusp mean=${a3c.meanA.toFixed(1)}`);

    const a5c = measureCusps('a5c');
    assert.ok(a5c.nA >= 15 && a5c.nB >= 15, `A5C open cusps nA=${a5c.nA}, nB=${a5c.nB}`);
    assert.ok(
      a5c.meanA >= 120 && a5c.meanA >= a5c.bloodMean + 40 && a5c.maxA >= 155,
      `A5C dim cusp mean=${a5c.meanA.toFixed(1)}, max=${a5c.maxA}, blood=${a5c.bloodMean.toFixed(1)}`,
    );

    const plax = measureCusps('plax');
    assert.ok(plax.meanA >= 155 && plax.meanA <= 178 && plax.meanB >= 115 && plax.meanB <= 145);
  });

  it('#5a eliminates the A3C upward RVOT J-hook while preserving A3C score, landmarks, and AHA17 segments across all 10 cases', () => {
    const a3cView = getViewTarget('a3c');
    const unsteeredView = { ...a3cView, sectorAimDeg: 0 };

    let totalJHookAfter = 0;
    let totalJHookBefore = 0;
    for (const ci of CASE_INPUTS) {
      const c = loadCaseById(ci.id);
      const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT, needSegments: true });
      const core = new SimulatorCore(c, inp);
      try {
        const { heart, thorax, tables } = core.models;
        const ctrl = canonicalControl(a3cView, heart, thorax);
        core.setInput({ ...inp, probe: ctrl, settings: { ...inp.settings, depthCm: 16 } });
        for (let i = 0; i < 6; i++) core.step(0.1);
        const v = core.lastView!;
        assert.equal(v.bestViewId, 'a3c', `${ci.id} misclassified as ${v.bestViewId}`);
        assert.ok(v.score >= 85, `${ci.id} A3C score ${v.score} < 85`);
        assert.equal(v.missingLandmarks.length, 0, `${ci.id} missing landmarks: ${v.missingLandmarks.join(', ')}`);

        const countJHook = (probe: typeof ctrl) => {
          const beam = beamFrameFromPose(poseFromControl(thorax, probe), 1);
          const classify = sceneClassifier({ heart, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0.2)), thorax });
          const q = makeSample();
          let jHook = 0;
          let maxAoR = -999;
          let minLvPost = 999;
          const segs = new Set<number>();
          for (let li = 0; li < 120; li++) {
            const thDeg = (li / 119 - 0.5) * 80;
            const th = (thDeg * Math.PI) / 180;
            const dx = beam.forward.x * Math.cos(th) + beam.lateral.x * Math.sin(th);
            const dy = beam.forward.y * Math.cos(th) + beam.lateral.y * Math.sin(th);
            const dz = beam.forward.z * Math.cos(th) + beam.lateral.z * Math.sin(th);
            for (let si = 0; si < 200; si++) {
              const r = ((si + 0.5) * 16) / 200;
              if (classify(beam.origin.x + dx * r, beam.origin.y + dy * r, beam.origin.z + dz * r, q) !== 2) continue;
              if (q.structure === Structure.RvWall && r >= 9 && r <= 13 && thDeg > 18) jHook++;
              if (q.structure === Structure.AorticRoot) maxAoR = Math.max(maxAoR, thDeg);
              if (q.structure === Structure.LvWallInferior || q.structure === Structure.LvWallLateral) {
                minLvPost = Math.min(minLvPost, thDeg);
              }
              if (q.segment > 0) segs.add(aha17FromCode(q.segment));
            }
          }
          return { jHook, maxAoR, minLvPost, segs: [...segs].sort((a, b) => a - b) };
        };

        const after = countJHook(ctrl);
        const before = countJHook(canonicalControl(unsteeredView, heart, thorax));
        totalJHookAfter += after.jHook;
        totalJHookBefore += before.jHook;

        assert.ok(after.maxAoR < 36, `${ci.id} AorticRoot too close to right edge: ${after.maxAoR.toFixed(1)}°`);
        assert.ok(after.minLvPost > -32, `${ci.id} LV posterior wall too close to left edge: ${after.minLvPost.toFixed(1)}°`);
        if (ci.id === 'normal-excellent-window') {
          assert.ok(after.jHook <= before.jHook * 0.35, `normal A3C J-hook ${after.jHook} vs ${before.jHook}`);
          assert.deepEqual(after.segs, [2, 5, 8, 11, 14, 16, 17]);
        }
      } finally {
        core.dispose();
      }
    }
    assert.ok(
      totalJHookAfter <= totalJHookBefore * 0.35,
      `10-case A3C J-hook ${totalJHookAfter} should drop >=65% from ${totalJHookBefore}`,
    );
  });

  it('#6b frames full RV cavity in 80° A4C presets via -4° in-plane steer while preserving -6° overview and unshifted A2C/A5C', async (t) => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const canonicalA4c = canonicalControl(getViewTarget('a4c'), heart, thorax);
    t.mock.method(frameBus, 'request', async (request: SimRequest) =>
      request.kind === 'canonicalControl' ? { kind: 'canonicalControl', control: canonicalA4c } : null,
    );
    const sim = useSimStore.getState();
    const origCaseId = sim.caseId;
    try {
      sim.loadCase('normal-excellent-window');

      // 2D overview mode keeps the exact -6° steer + 100° sector + 18 cm depth
      await sim.startPresetView('a4c', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      const overviewProbe = useSimStore.getState().probe;
      assert.equal(useSimStore.getState().settings.sectorDeg, 100);
      assert.equal(useSimStore.getState().settings.depthCm, 18);
      const overviewBeam = beamFrameFromPose(poseFromControl(thorax, overviewProbe), 1);
      const expectedOverviewBeam = beamFrameFromPose(poseFromControl(thorax, steerSectorInPlane(canonicalA4c, -6)), 1);
      assert.ok(length(sub(overviewBeam.forward, expectedOverviewBeam.forward)) < 1e-10);

      // Non-overview A4C (e.g. Color Doppler at 80°) steers -4° in-plane while leaving the shaft on the LV axis
      useSimStore.getState().setSettings({ sectorDeg: 80, depthCm: 16 });
      useSimStore.getState().setModality('color');
      await sim.startPresetView('a4c', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      const steered80Probe = useSimStore.getState().probe;
      const steered80Pose = poseFromControl(thorax, steered80Probe);
      const canonicalPose = poseFromControl(thorax, canonicalA4c);
      const steered80Beam = beamFrameFromPose(steered80Pose, 1);
      const canonicalBeam = beamFrameFromPose(canonicalPose, 1);
      assert.ok(
        Math.abs(dot(steered80Beam.forward, canonicalBeam.forward) - Math.cos((4 * Math.PI) / 180)) < 1e-10,
        'Non-overview 80° A4C preset must steer -4° in-plane',
      );
      const shaftDiff = length(
        sub(qRotate(steered80Pose.shaftOrientation, v3(0, 0, 1)), qRotate(canonicalPose.shaftOrientation, v3(0, 0, 1))),
      );
      assert.ok(shaftDiff < 1e-10, 'In-plane steer must keep physical shaft on the LV axis for A2C/A5C turns');
    } finally {
      sim.loadCase(origCaseId);
    }

    // Verify full RV cavity + LV lateral framing inside 80° across normal, PH, and MS when steered -4°
    for (const caseId of ['normal-excellent-window', 'pulmonary-hypertension-rv', 'mitral-stenosis-severe']) {
      const m = buildCaseModels(loadCaseById(caseId), REST_PATIENT);
      const a4c = canonicalControl(getViewTarget('a4c'), m.heart, m.thorax);
      const a2c = canonicalControl(getViewTarget('a2c'), m.heart, m.thorax);
      const a5c = canonicalControl(getViewTarget('a5c'), m.heart, m.thorax);
      // A2C and A5C remain unshifted single-DOF turns/tilts from canonical A4C
      assert.deepEqual(nudgedControl(a4c, 0, -64), a2c, `${caseId} A2C unshifted`);
      assert.ok(length(sub(beamFrameFromPose(poseFromControl(m.thorax, a4c)).lateral,
        beamFrameFromPose(poseFromControl(m.thorax, a5c)).lateral)) < 1e-10, `${caseId} A5C unshifted`);

      const beam = beamFrameFromPose(poseFromControl(m.thorax, steerSectorInPlane(a4c, -4)), 1);
      const classify = sceneClassifier({
        heart: m.heart,
        heartPose: computeHeartPose(m.heart, cycleStateAt(m.tables, 0.0)),
        thorax: m.thorax,
      });
      const q = makeSample();
      let rvCavMin = 999;
      let lvLatMax = -999;
      for (let li = 0; li < 160; li++) {
        const thDeg = (li / 159 - 0.5) * 110;
        const th = (thDeg * Math.PI) / 180;
        const dx = beam.forward.x * Math.cos(th) + beam.lateral.x * Math.sin(th);
        const dy = beam.forward.y * Math.cos(th) + beam.lateral.y * Math.sin(th);
        const dz = beam.forward.z * Math.cos(th) + beam.lateral.z * Math.sin(th);
        for (let si = 0; si < 200; si++) {
          const r = ((si + 0.5) * 16) / 200;
          if (classify(beam.origin.x + dx * r, beam.origin.y + dy * r, beam.origin.z + dz * r, q) !== 2) continue;
          if (q.structure === Structure.RvCavity) rvCavMin = Math.min(rvCavMin, thDeg);
          if (q.structure === Structure.LvWallLateral) lvLatMax = Math.max(lvLatMax, thDeg);
        }
      }
      assert.ok(rvCavMin > -40, `${caseId} RV cavity left edge ${rvCavMin.toFixed(1)}° must fit inside -40°`);
      assert.ok(lvLatMax < 40, `${caseId} LV lateral right edge ${lvLatMax.toFixed(1)}° must fit inside +40°`);
    }
  });
});
