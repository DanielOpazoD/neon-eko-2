import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { DopplerAudio } from '@/simulator/doppler/audio/dopplerAudio';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { BMODE_IMAGE_PRESETS } from '@/ui/console/imagePresets';
import {
  computeStructureStats,
  cutMapLabelFloor,
  cutMapLabelRank,
  frozenCutMapLabel,
  frozenLabelIds,
  labelObstacles,
  nearestSampleLut,
  placeLabels,
  sectionStructures,
  type MapBox,
} from '@/ui/cutMap';
import { analyzeView, consoleMyocardiumFences } from './viewQuality';

function boxesOverlap(a: MapBox, b: MapBox): boolean {
  return a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
}

describe('R39 Ola E: CutMap landmark recovery, HIGH quality tutor gain fences, and DopplerAudio volume ramp', () => {
  it('E1: recovers blocked frozen CutMap landmarks (MP, TIA, VM, VP) at CutMapView metrics with 0 overlaps and 100% on-structure placement', () => {
    // Desktop CutMapView split dimensions and exact labelBox metric (measure11)
    const W = 295;
    const H = 215;
    const measure = (text: string) => ({ w: text.length * 6.2 + 5, h: 17 });
    const boxOf = (x: number, y: number, w: number, h: number): MapBox => ({
      x0: x - w / 2 - 2,
      y0: y - h / 2 - 1,
      x1: x + w / 2 + 2,
      y1: y + h / 2 + 1,
    });

    const checks: { caseId: string; viewId: 'psax-pm' | 'a4c' | 'plax' | 'psax-av' | 'subcostal-4c'; expectedText: string }[] = [
      { caseId: 'normal-excellent-window', viewId: 'psax-pm', expectedText: 'MP' },
      { caseId: 'inferior-rwma', viewId: 'psax-pm', expectedText: 'MP' },
      { caseId: 'normal-excellent-window', viewId: 'a4c', expectedText: 'TIA' },
      { caseId: 'normal-excellent-window', viewId: 'plax', expectedText: 'VM' },
      { caseId: 'normal-excellent-window', viewId: 'psax-av', expectedText: 'VP' },
      { caseId: 'normal-excellent-window', viewId: 'subcostal-4c', expectedText: 'TIA' },
    ];

    for (const { caseId, viewId, expectedText } of checks) {
      const c = loadCaseById(caseId);
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const vt = getViewTarget(viewId)!;
      const depthCm = Math.round((vt.recommendedDepthRangeCm[0] + vt.recommendedDepthRangeCm[1]) / 2);
      const inp = baseInput({
        probe: canonicalControl(vt, heart, thorax),
        modality: '2d',
        quality: 'low',
        needStructure: true,
        settings: { ...DEFAULT_ACQUISITION, depthCm },
      });
      const core = new SimulatorCore(c, inp);
      try {
        const out = core.step(1 / 30);
        assert.ok(out, `${caseId} ${viewId}: expected frame output`);
        const st = out.structure;
        const spec = core.lastFrame!.spec;
        const mapping = computeSectorMapping(spec, W, H, false);
        const lut = nearestSampleLut(spec, mapping);
        const sec = sectionStructures(st, spec.samples);
        const ids = frozenLabelIds(sec);
        const obs = labelObstacles(mapping, spec.depthCm);
        const stats = computeStructureStats(lut, ids, W);
        const labels = placeLabels(
          stats,
          lut,
          ids,
          W,
          cutMapLabelFloor(W, H, true),
          measure,
          new Set(),
          frozenCutMapLabel,
          cutMapLabelRank,
          obs,
        );
        assert.ok(
          labels.some((l) => l.text === expectedText),
          `${caseId} ${viewId}: expected «${expectedText}» in (${labels.map((l) => l.text).join(', ')})`,
        );
        const boxes = labels.map((l) => {
          const sz = measure(l.text);
          const bx = boxOf(l.x, l.y, sz.w, sz.h);
          const px = Math.round(l.y) * W + Math.round(l.x);
          const k = lut[px] ?? -1;
          assert.ok(k >= 0 && ids[k] === l.id, `${caseId} ${viewId} «${l.text}» landed off its own structure`);
          for (const o of obs) {
            assert.equal(boxesOverlap(bx, o), false, `${caseId} ${viewId} «${l.text}» overlapped obstacle`);
          }
          return { text: l.text, bx };
        });
        for (let i = 0; i < boxes.length; i++) {
          for (let j = i + 1; j < boxes.length; j++) {
            assert.equal(
              boxesOverlap(boxes[i]!.bx, boxes[j]!.bx),
              false,
              `${caseId} ${viewId}: «${boxes[i]!.text}» overlapped «${boxes[j]!.text}»`,
            );
          }
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('E1: nearestFreePixel stays pixel-exact on thin 2 px diagonal valves at high-res and does not trigger on AHA segment maps or live frames', () => {
    const W = 400;
    const H = 360;
    const lut = Int32Array.from({ length: W * H }, (_, i) => i);
    const ids = new Uint8Array(W * H).fill(Structure.LvCavity);
    // Thin 2-px diagonal AorticValve spanning a 240x240 bbox (480 px <= 1500 dense threshold)
    for (let t = 0; t < 240; t++) {
      const x = 80 + t;
      const y = 60 + t;
      ids[y * W + x] = Structure.AorticValve;
      ids[(y + 1) * W + x] = Structure.AorticValve;
    }
    const stats = computeStructureStats(lut, ids, W);
    const measure = () => ({ w: 22, h: 14 });
    // Block centroid (200, 180) and all ±1/3 coarse anchors (up to 280, 260) while leaving a 30x30 free window near (304, 284)
    const obs: MapBox[] = [
      { x0: 60, y0: 40, x1: 292, y1: 272 },
    ];
    // Frozen structure mode (function floor) recovers the thin diagonal valve pixel-exact
    const frozenLabels = placeLabels(
      stats,
      lut,
      ids,
      W,
      () => 15,
      measure,
      new Set(),
      frozenCutMapLabel,
      cutMapLabelRank,
      obs,
    );
    const vao = frozenLabels.find((l) => l.id === Structure.AorticValve);
    assert.ok(vao, 'expected thin 2-px diagonal VAo to be recovered without stride skipping');
    assert.equal(ids[Math.round(vao.y) * W + Math.round(vao.x)], Structure.AorticValve);

    // Live mode (numeric floor) does NOT invoke the frozen nearestFreePixel fallback (preserves SegmentAnchors stability)
    const liveLabels = placeLabels(
      stats,
      lut,
      ids,
      W,
      15,
      measure,
      new Set(),
      frozenCutMapLabel,
      cutMapLabelRank,
      obs,
    );
    assert.equal(
      liveLabels.some((l) => l.id === Structure.AorticValve),
      false,
      'live numeric-floor placement should not invoke frozen fallback',
    );

    // AHA segment map (ID 15 collides numerically with AorticValve) is guarded by isStructureMap
    const segLabels = placeLabels(
      stats,
      lut,
      ids,
      W,
      () => 15,
      measure,
      new Set(),
      (id) => String(id),
      undefined,
      obs,
    );
    assert.equal(
      segLabels.some((l) => l.id === 15),
      false,
      'AHA segment 15 must not trigger structure-only frozen landmark fallback',
    );
  });

  it('E2: maps myocardium gain fences through console DR/grayMap, eliminates HIGH ES false undergain in A2C/A4C, and strictly catches 3.5 MHz, low gain/power, and distal TGC cuts', () => {
    const defFences = consoleMyocardiumFences({ dynamicRangeDb: 70, grayMap: 'clinical' });
    const dr30Fences = consoleMyocardiumFences({ dynamicRangeDb: 30, grayMap: 'clinical' });
    const nanFences = consoleMyocardiumFences({ dynamicRangeDb: Number.NaN, grayMap: 'clinical' });
    const endo = BMODE_IMAGE_PRESETS.find((p) => p.id === 'endocardium')!;
    const endoFences = consoleMyocardiumFences(endo.patch);

    assert.ok(Math.abs(defFences.myoOk - 84 / 255) < 1e-9);
    assert.ok(Math.abs(defFences.myoHint - 73 / 255) < 1e-9);
    assert.deepEqual(nanFences, defFences, 'non-finite DR must fall back safely to default fences');
    assert.ok(dr30Fences.myoHint < defFences.myoHint - 0.03);
    assert.ok(dr30Fences.myoHint >= 48 / 255);
    assert.ok(endoFences.myoHint < defFences.myoHint);
    assert.ok(endoFences.myoOk > endoFences.myoHint);

    const rdr = new ProceduralSliceRenderer();
    const evalCase = (
      caseId: string,
      viewId: 'a4c' | 'a2c',
      phaseMode: 'ed' | 'es',
      patch: Partial<typeof DEFAULT_ACQUISITION>,
    ) => {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const vt = getViewTarget(viewId)!;
      const ctrl = canonicalControl(vt, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const depthCm = Math.round((vt.recommendedDepthRangeCm[0] + vt.recommendedDepthRangeCm[1]) / 2);
      const s = { ...DEFAULT_ACQUISITION, ...patch, depthCm };
      const spec = polarSpecFor(s, 'high');
      const frame = allocPolarFrame(spec);
      const ph = phaseMode === 'ed' ? 0 : tables.timings.ejectionEndS / tables.rrS;
      rdr.render(
        { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, ph)), physics: scenePhysicsFor(c, s) },
        bm,
        spec,
        ph,
        frame,
      );
      const disp = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, s, createConsoleState(c.seed), disp);
      return analyzeView({
        frame,
        display: disp,
        control: ctrl,
        beam: bm,
        heart,
        thorax,
        settings: s,
        patient: REST_PATIENT,
        modality: '2d',
        windowAttenuation: c.acousticWindow.chestWallAttenuation,
      });
    };

    // Previously failing HIGH ES views under neutral Estándar and Endocardio now pass cleanly
    for (const [cid, vid, patch] of [
      ['aortic-stenosis-severe', 'a2c', {}],
      ['aortic-stenosis-severe', 'a2c', endo.patch],
      ['pulmonary-hypertension-rv', 'a4c', endo.patch],
      ['pulmonary-hypertension-rv', 'a2c', {}],
      ['pulmonary-hypertension-rv', 'a2c', endo.patch],
    ] as const) {
      const va = evalCase(cid, vid, 'es', patch);
      assert.ok(
        va.components.gain >= 0.7,
        `${cid} ${vid} ES should not falsely fail gain (got ${va.components.gain.toFixed(2)}, hints=${JSON.stringify(va.hints)})`,
      );
      assert.equal(va.hints.some((h) => h.includes('Ganancia insuficiente')), false);
    }

    // Adversarial true-positive checks: 3.5 MHz attenuation, low gain/power in ES, distal TGC cuts, and DR30/Endo undergain MUST warn
    for (const [cid, vid] of [
      ['normal-excellent-window', 'a4c'],
      ['normal-excellent-window', 'a2c'],
      ['aortic-stenosis-severe', 'a2c'],
    ] as const) {
      const hiFreq = evalCase(cid, vid, 'ed', { frequencyMHz: 3.5 });
      assert.ok(
        hiFreq.components.gain < 0.7 && hiFreq.darkMyocardium && hiFreq.hints.some((h) => /Penetración/i.test(h)),
        `${cid} ${vid} 3.5 MHz must flag dark myocardium and advise Penetración, got g=${hiFreq.components.gain.toFixed(2)} hints=${JSON.stringify(hiFreq.hints)}`,
      );
    }

    const asLowGain = evalCase('aortic-stenosis-severe', 'a2c', 'es', { gainDb: -9 });
    assert.ok(asLowGain.components.gain < 0.7 && asLowGain.darkMyocardium, 'AS A2C ES gain -9 dB must warn');

    const asLowPow = evalCase('aortic-stenosis-severe', 'a2c', 'es', { powerDb: -6 });
    assert.ok(asLowPow.components.gain < 0.7 && asLowPow.darkMyocardium, 'AS A2C ES power -6 dB must warn');

    const asDistalTgc = evalCase('aortic-stenosis-severe', 'a2c', 'es', { tgcDb: [0, 0, 0, 0, -12, -12, -12, -12] });
    assert.ok(asDistalTgc.components.gain < 0.7 && asDistalTgc.darkMyocardium, 'AS ES distal TGC -12 dB must warn');

    // Coherence of lvTgcDb with lit myocardium when proximal TGC is cut and distal TGC is boosted in ES
    const asSplitTgc = evalCase('aortic-stenosis-severe', 'a2c', 'es', { tgcDb: [-6, -6, -4, -4, 4, 6, 6, 6] });
    assert.ok(asSplitTgc.components.gain < 0.7 && (asSplitTgc.lvTgcDb ?? 0) <= -3, `expected lvTgcDb <= -3, got ${asSplitTgc.lvTgcDb}`);
    assert.ok(
      asSplitTgc.hints.some((h) => h.includes('TGC')),
      `split TGC cut should diagnose TGC, got ${JSON.stringify(asSplitTgc.hints)}`,
    );

    const endoUnder = evalCase('normal-excellent-window', 'a4c', 'ed', { ...endo.patch, gainDb: -12 });
    assert.ok(endoUnder.components.gain < 0.7 && endoUnder.darkMyocardium, 'Endocardio at -12 dB must warn');

    const dr30Under = evalCase('normal-excellent-window', 'a4c', 'ed', { dynamicRangeDb: 30, gainDb: -12 });
    assert.ok(dr30Under.components.gain < 0.7 && dr30Under.darkMyocardium, 'DR 30 at -12 dB must warn');
  });

  it('E3: DopplerAudio persists pre-start volume (including 0), cancels prior ramps, clamps range, and survives stop/start', () => {
    const dest = { isDestination: true };
    interface FakeGainNode {
      gain: {
        value: number;
        cancels: number[];
        ramps: { value: number; time: number; tau: number }[];
        cancelScheduledValues(t: number): void;
        setTargetAtTime(value: number, time: number, tau: number): void;
      };
      connect(target: unknown): void;
    }
    const createdMasters: FakeGainNode[] = [];
    const makeGain = (): FakeGainNode => {
      const node: FakeGainNode = {
        gain: {
          value: 0,
          cancels: [],
          ramps: [],
          cancelScheduledValues(t: number) {
            this.cancels.push(t);
          },
          setTargetAtTime(value: number, time: number, tau: number) {
            this.ramps.push({ value, time, tau });
          },
        },
        connect(target: unknown) {
          if (target === dest) createdMasters.push(node);
        },
      };
      return node;
    };
    const fakeFilter = () => ({
      type: 'bandpass',
      frequency: { value: 0, setTargetAtTime() {} },
      Q: { value: 0, setTargetAtTime() {} },
      connect() {},
    });
    const origAudioCtx = globalThis.AudioContext;
    (globalThis as unknown as { AudioContext: unknown }).AudioContext = class {
      sampleRate = 48000;
      state = 'running';
      currentTime = 1.25;
      destination = dest;
      createBuffer(_ch: number, len: number) {
        const d0 = new Float32Array(len);
        const d1 = new Float32Array(len);
        return { getChannelData: (i: number) => (i === 0 ? d0 : d1) };
      }
      createBufferSource() {
        return { buffer: null, loop: false, connect() {}, start() {}, stop() {} };
      }
      createChannelSplitter() {
        return { connect() {} };
      }
      createChannelMerger() {
        return { connect() {} };
      }
      createBiquadFilter() {
        return fakeFilter();
      }
      createGain() {
        return makeGain();
      }
      createDynamicsCompressor() {
        return {
          threshold: { value: 0 },
          knee: { value: 0 },
          ratio: { value: 0 },
          attack: { value: 0 },
          release: { value: 0 },
          connect() {},
        };
      }
      close() {
        return Promise.resolve();
      }
    };
    try {
      const audio = new DopplerAudio();
      // Pre-start volume 0 must boot strictly muted at t = 0
      audio.setVolume(0);
      audio.start();
      assert.equal(createdMasters.length, 1);
      const m1 = createdMasters[0]!;
      assert.equal(m1.gain.value, 0, 'volume 0 before start() must initialize master gain to exact 0');

      // Live volume changes cancel previous automation and ramp smoothly with clamping
      audio.setVolume(0.8);
      audio.setVolume(2.5);
      audio.setVolume(-0.4);
      audio.setVolume(Number.NaN);
      assert.equal(m1.gain.cancels.length, 4);
      assert.equal(m1.gain.ramps.length, 4);
      assert.ok(Math.abs(m1.gain.ramps[0]!.value - 0.8 * 0.55) < 1e-9);
      assert.ok(Math.abs(m1.gain.ramps[1]!.value - 1.0 * 0.55) < 1e-9);
      assert.equal(m1.gain.ramps[2]!.value, 0);
      assert.ok(Math.abs(m1.gain.ramps[3]!.value - 0.5 * 0.55) < 1e-9);

      // Volume persists across stop() -> start()
      audio.setVolume(0.3);
      audio.stop();
      audio.start();
      assert.equal(createdMasters.length, 2);
      assert.ok(Math.abs(createdMasters[1]!.gain.value - 0.3 * 0.55) < 1e-9);
      audio.stop();
    } finally {
      (globalThis as unknown as { AudioContext: unknown }).AudioContext = origAudioCtx;
    }
  });
});
