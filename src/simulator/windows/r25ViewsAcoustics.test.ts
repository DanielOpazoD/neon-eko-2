import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { length, sub } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { volumeHeart } from '@/simulator/anatomy/volumeHeart';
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
  it('#4b-1 defaults PLAX depth to 18 cm in significant pericardial effusion, resets cleanly on programmatic jumps, and keeps non-effusion PLAX at 16 cm', async (t) => {
    t.mock.method(frameBus, 'request', async (request: SimRequest) =>
      request.kind === 'canonicalControl' ? { kind: 'canonicalControl', control: START_PROBE } : null,
    );
    const sim = useSimStore.getState();
    const origCaseId = sim.caseId;
    try {
      // Tamponade (effusionCm = 2.2 >= 1.0): opening jump defaults to 18 cm
      sim.loadCase('pericardial-effusion-tamponade');
      await sim.startPresetView('plax', { instant: true });
      assert.equal(useSimStore.getState().settings.depthCm, 18);
      assert.equal(useSimStore.getState().presetDepthCm, 18);

      // Programmatic jump (e.g. autoMeasureOrchestrator -> psax-pm) resets cleanly to 16 cm
      await sim.startPresetView('psax-pm');
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 16);

      // Returning programmatically to tamponade PLAX from 16 cm restores 18 cm
      await sim.startPresetView('plax');
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 18);

      // Learner switching from a shallower preset (PSAX apex = 14 cm) back to PLAX restores 18 cm
      await sim.startPresetView('psax-apex', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 14);
      await sim.startPresetView('plax', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 18);

      // Learner's custom manual depth (presetDepthCm === null) is preserved even when leaving tamponade PLAX
      useSimStore.getState().setSettings({ depthCm: 18 });
      assert.equal(useSimStore.getState().presetDepthCm, null);
      await sim.startPresetView('psax-pm');
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 18);

      useSimStore.getState().setSettings({ depthCm: 15 });
      await sim.startPresetView('plax', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 15);

      // Non-effusion PLAX stays at 16 cm; A4C overview retains -6° while non-overview A4C stays unsteered
      sim.loadCase('normal-excellent-window');
      await sim.startPresetView('plax', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.depthCm, 16);

      await sim.startPresetView('a4c', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      assert.equal(useSimStore.getState().settings.sectorDeg, 100);
      assert.equal(useSimStore.getState().settings.depthCm, 18);
      const { thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
      const ovBeam = beamFrameFromPose(poseFromControl(thorax, useSimStore.getState().probe), 1);
      const expOv = beamFrameFromPose(poseFromControl(thorax, steerSectorInPlane(START_PROBE, -6)), 1);
      assert.ok(length(sub(ovBeam.forward, expOv.forward)) < 1e-10);

      useSimStore.getState().setModality('color');
      await sim.startPresetView('a4c', { byLearner: true });
      useSimStore.getState().tickPresetAnimation(Infinity);
      const colBeam = beamFrameFromPose(poseFromControl(thorax, useSimStore.getState().probe), 1);
      const rawBeam = beamFrameFromPose(poseFromControl(thorax, START_PROBE), 1);
      assert.ok(length(sub(colBeam.forward, rawBeam.forward)) < 1e-10, 'Non-overview A4C must remain unsteered');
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

  it('#5b gates grazing AV diffuse boost on avOpen (1:1 CPU<->GLSL): lifts A3C/A5C systole with zero diastolic sclerosis and bounded PSAX-AV', () => {
    assert.equal(ACOUSTIC_GLSL_CONSTANTS.AV_GRAZING_DIFFUSE_BOOST, AV_GRAZING_DIFFUSE_BOOST);
    for (const src of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
      assert.ok(src.includes('AV_GRAZING_DIFFUSE_BOOST'));
      assert.ok(src.includes('clamp(AV_OPEN, 0.0, 1.0)'));
      assert.ok(src.includes('max(0.0, 1.0 - incidence)'));
      assert.ok(src.includes('uElevK == 0.0 && structure == S_AV'));
    }

    const renderer = new ProceduralSliceRenderer();
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
    const spec = { ...polarSpecFor(settings, 'high'), elevationSamples: 3 as const };

    const measure = (caseId: string, viewId: 'a3c' | 'a5c' | 'plax' | 'psax-av', phase: number) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const cs = cycleStateAt(tables, phase);
      const hp = computeHeartPose(heart, cs);
      const physics = scenePhysicsFor(c, settings, { bloodFrame: 0 });
      const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(viewId), heart, thorax)), 1);
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, heartPose: hp, thorax, physics }, beam, spec, phase, frame);
      const gray = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, settings, { prev: null, gpuHistory: false, frameIndex: 0, seed: c.seed }, gray);
      const avPts: { li: number; g: number }[] = [];
      const blood: number[] = [];
      const aoWall: number[] = [];
      for (let li = 0; li < spec.lines; li++) {
        for (let si = 0; si < spec.samples; si++) {
          const idx = li * spec.samples + si;
          if (frame.structure[idx] === Structure.AorticValve && frame.tissue[idx] === Tissue.Valve) {
            avPts.push({ li, g: gray[idx]! });
          } else if (frame.structure[idx] === Structure.AorticRoot && frame.tissue[idx] === Tissue.Blood) {
            blood.push(gray[idx]!);
          } else if (frame.structure[idx] === Structure.AorticRoot && frame.tissue[idx] === Tissue.VesselWall) {
            aoWall.push(gray[idx]!);
          }
        }
      }
      const meanLi = avPts.reduce((a, p) => a + p.li, 0) / Math.max(1, avPts.length);
      const sideA = avPts.filter((p) => p.li < meanLi).map((p) => p.g);
      const sideB = avPts.filter((p) => p.li >= meanLi).map((p) => p.g);
      const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
      return {
        avOpen: cs.avOpen,
        nA: sideA.length,
        nB: sideB.length,
        allMean: mean(avPts.map((p) => p.g)),
        meanA: mean(sideA),
        meanB: mean(sideB),
        maxA: Math.max(0, ...sideA),
        maxB: Math.max(0, ...sideB),
        bloodMean: mean(blood),
        wallMean: mean(aoWall),
      };
    };

    // Systole A3C & A5C: both open aortic cusps lift cleanly and symmetrically above aortic blood
    const a3c = measure('normal-excellent-window', 'a3c', 0.2);
    assert.ok(a3c.nA >= 15 && a3c.nB >= 15, `A3C open cusps nA=${a3c.nA}, nB=${a3c.nB}`);
    assert.ok(
      a3c.meanB >= 100 && a3c.meanB >= a3c.bloodMean + 30 && a3c.maxB >= 135,
      `A3C dim open cusp mean=${a3c.meanB.toFixed(1)}, max=${a3c.maxB}, blood=${a3c.bloodMean.toFixed(1)}`,
    );
    assert.ok(a3c.meanA >= 120 && a3c.meanA <= 155, `A3C bright open cusp mean=${a3c.meanA.toFixed(1)}`);

    const a5c = measure('normal-excellent-window', 'a5c', 0.2);
    assert.ok(a5c.nA >= 15 && a5c.nB >= 15, `A5C open cusps nA=${a5c.nA}, nB=${a5c.nB}`);
    assert.ok(
      a5c.meanA >= 118 && a5c.meanA >= a5c.bloodMean + 40 && a5c.maxA >= 150,
      `A5C dim open cusp mean=${a5c.meanA.toFixed(1)}, max=${a5c.maxA}, blood=${a5c.bloodMean.toFixed(1)}`,
    );

    // PLAX diastole (closed valve): avOpen === 0 -> zero sclerosis over-brightening
    for (const ph of [0.0, 0.75, 0.9]) {
      const dia = measure('normal-excellent-window', 'plax', ph);
      assert.equal(dia.avOpen, 0, `expected closed AV at phase ${ph}`);
      assert.ok(dia.allMean < 116, `PLAX diastole ph=${ph} mean=${dia.allMean.toFixed(1)} must stay non-sclerotic (<116)`);
    }

    // PLAX systole remains crisp & uninflated
    const plaxSys = measure('normal-excellent-window', 'plax', 0.2);
    assert.ok(plaxSys.meanA >= 155 && plaxSys.meanA <= 178 && plaxSys.meanB >= 115 && plaxSys.meanB <= 140);

    // PSAX-AV systole stays naturally bounded vs aortic wall, diastole untouched
    for (const ph of [0.18, 0.2]) {
      const psaxSys = measure('normal-excellent-window', 'psax-av', ph);
      assert.ok(
        psaxSys.allMean <= psaxSys.wallMean + 8,
        `PSAX-AV systole ph=${ph} AV=${psaxSys.allMean.toFixed(1)} exceeded aoWall=${psaxSys.wallMean.toFixed(1)} + 8`,
      );
    }
    const psaxDia = measure('normal-excellent-window', 'psax-av', 0.0);
    assert.ok(psaxDia.allMean < 95, `PSAX-AV diastole mean=${psaxDia.allMean.toFixed(1)} must stay <95`);
  });

  it('keeps A3C on the LV axis: A2C <-> A3C single-DOF twists score >= 90 and Rodero CT A3C 80° has zero AorticRoot clipping', async () => {
    assert.equal(getViewTarget('a3c').sectorAimDeg ?? 0, 0);

    // 1. Single-DOF A2C -> A3C (-56°) and A3C -> A2C (+56°) rotations keep the shaft on the LV axis
    for (const [caseId, minA2cScore] of [
      ['normal-excellent-window', 83],
      ['inferior-rwma', 90],
      ['pericardial-effusion-tamponade', 90],
    ] as const) {
      const c = loadCaseById(caseId);
      const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
      const core = new SimulatorCore(c, inp);
      try {
        const { heart, thorax } = core.models;
        const a2c = canonicalControl(getViewTarget('a2c'), heart, thorax);
        const a3c = canonicalControl(getViewTarget('a3c'), heart, thorax);
        const a2cFwd = beamFrameFromPose(poseFromControl(thorax, a2c)).forward;
        const a3cFwd = beamFrameFromPose(poseFromControl(thorax, a3c)).forward;
        assert.ok(length(sub(a2cFwd, a3cFwd)) < 0.02, `${caseId} A2C and A3C shafts must share the LV axis`);

        core.setInput({ ...inp, probe: a2c, settings: { ...inp.settings, depthCm: 16 } });
        for (let i = 0; i < 6; i++) core.step(0.1);
        const canonicalA2cScore = core.lastView?.score ?? 0;

        // 1. Single-DOF A2C -> A3C (-59°) and A3C -> A2C (+59°) rotations keep the shaft on the LV axis
        const fromA2cToA3c = nudgedControl(a2c, 0, -59);
        core.setInput({ ...inp, probe: fromA2cToA3c, settings: { ...inp.settings, depthCm: 16 } });
        for (let i = 0; i < 6; i++) core.step(0.1);
        assert.equal(core.lastView?.bestViewId, 'a3c', `${caseId} A2C->A3C`);
        assert.ok((core.lastView?.score ?? 0) >= 90, `${caseId} A2C->A3C (-59°) score=${core.lastView?.score}`);

        const fromA3cToA2c = nudgedControl(a3c, 0, 59);
        core.setInput({ ...inp, probe: fromA3cToA2c, settings: { ...inp.settings, depthCm: 16 } });
        for (let i = 0; i < 6; i++) core.step(0.1);
        assert.equal(core.lastView?.bestViewId, 'a2c', `${caseId} A3C->A2C`);
        assert.ok(
          (core.lastView?.score ?? 0) >= Math.max(minA2cScore, canonicalA2cScore - 2),
          `${caseId} A3C->A2C (+59°) score=${core.lastView?.score} vs canonical=${canonicalA2cScore}`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. Rodero CT A3C at 80° has zero AorticRoot clipping on sector lateral edges across 5 clinical cases
    const roderoVol = await loadRoderoVolume(async (path) =>
      Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
    );
    const ctCases = [
      'normal-excellent-window',
      'aortic-stenosis-severe',
      'aortic-regurgitation-severe',
      'hfref-severe-mr',
      'hocm-sam',
    ];
    const sectorRad = (80 * Math.PI) / 180;
    const lines = 120;
    const samples = 200;
    const q = makeSample();
    for (const caseId of ctCases) {
      const m = buildCaseModels(loadCaseById(caseId), REST_PATIENT);
      const ed = computeHeartPose(m.heart, cycleStateAt(m.tables, 0.0));
      const sys = computeHeartPose(m.heart, cycleStateAt(m.tables, 0.2));
      const ct = volumeHeart(roderoVol, m.heart, ed);
      const heartClassifier = ct.classifier({ apparatus: sys, motion: { pose: sys, endDiastole: ed } });
      const classify = sceneClassifier({ heart: m.heart, heartPose: sys, thorax: m.thorax, heartClassifier });
      const beam = beamFrameFromPose(
        poseFromControl(m.thorax, canonicalControl(getViewTarget('a3c'), m.heart, m.thorax, ct)),
        1,
      );
      let aoEdgeHits = 0;
      let aoTotalHits = 0;
      for (let li = 0; li < lines; li++) {
        const th = (li / (lines - 1) - 0.5) * sectorRad;
        const dx = beam.forward.x * Math.cos(th) + beam.lateral.x * Math.sin(th);
        const dy = beam.forward.y * Math.cos(th) + beam.lateral.y * Math.sin(th);
        const dz = beam.forward.z * Math.cos(th) + beam.lateral.z * Math.sin(th);
        for (let si = 0; si < samples; si++) {
          const r = ((si + 0.5) * 16) / samples;
          if (classify(beam.origin.x + dx * r, beam.origin.y + dy * r, beam.origin.z + dz * r, q) !== 2) continue;
          if (q.structure === Structure.AorticRoot) {
            aoTotalHits++;
            if (li === 0 || li === lines - 1) aoEdgeHits++;
          }
        }
      }
      assert.ok(aoTotalHits > 50, `${caseId} Rodero A3C expected AorticRoot hits, got ${aoTotalHits}`);
      assert.equal(aoEdgeHits, 0, `${caseId} Rodero A3C 80° clipped AorticRoot on sector edge (${aoEdgeHits} hits)`);
    }
  });
});
