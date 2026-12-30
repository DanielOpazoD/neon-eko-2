import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { mitralLeafletPoint } from '@/simulator/anatomy/mitralValve';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { TX_APERTURE_SPREAD } from '../acoustic/acoustics';
import { calcificShadowControl, median } from '../calcificShadowControl.testSupport';
import { GLSL_COMMON } from '../gpu/glslCommon';
import { GLSL_PASS_P_MAIN } from '../gpu/glslPasses';
import { glslMirrors } from '../gpu/shaderMirrors';
import { applyConsole, createConsoleState } from '../postprocess/consolePipeline';
import { scenePhysicsFor } from '../scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type Scene } from '../types';
import { beamMarch, beamWindowHalfLines, mineralApertureRadius } from './beamMarch';
import { ProceduralSliceRenderer } from './sliceRenderer';

const AS = 'aortic-stenosis-severe';
const HFPEF = 'hfpef-concentric-lvh';
const MS = 'mitral-stenosis-severe';
const NORMAL = 'normal-excellent-window';
const lossDb = (ratio: number) => 20 * Math.log10(ratio);

describe('Block B Gap #4 · Calcific acoustic shadowing fidelity', () => {
  it('emits localized basal posterior mitral mineralFraction in degenerative-basal cases and zero on normal valves', () => {
    const sample = makeSample();
    const pt = [0, 0, 0];

    for (const [caseId, expectBasalPositive] of [
      [AS, true],
      [HFPEF, true],
      [NORMAL, false],
    ] as const) {
      const c = loadCaseById(caseId);
      const { heart, tables } = buildCaseModels(c, REST_PATIENT);
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0.22));
      const mv = pose.valves.mitral;

      // Central P2 basal hinge (q = 0, frac = 0.08) -> calcified in degenerative-basal cases.
      mitralLeafletPoint(mv, 1, 0, 0.08, pt);
      const hitBasalPml = classifyHeart(heart, pose, pt[0]! + pose.swingX, pt[1]!, pt[2]!, sample);
      assert.equal(hitBasalPml, true);
      assert.equal(sample.structure, Structure.MitralPosterior);
      if (expectBasalPositive) {
        assert.ok(
          sample.mineralFraction > 0.12 && sample.mineralFraction <= 1,
          `${caseId} basal P2 mineralFraction=${sample.mineralFraction}`,
        );
      } else {
        assert.equal(sample.mineralFraction, 0, 'normal basal P2 must stay unmineralized');
      }

      // Mobile distal free edge of posterior leaflet (q = 0, frac = 0.75) -> zero degenerative mineral.
      mitralLeafletPoint(mv, 1, 0, 0.75, pt);
      const hitDistalPml = classifyHeart(heart, pose, pt[0]! + pose.swingX, pt[1]!, pt[2]!, sample);
      assert.equal(hitDistalPml, true);
      assert.equal(sample.structure, Structure.MitralPosterior);
      assert.equal(sample.mineralFraction, 0, `${caseId} distal P2 free margin must remain unmineralized`);

      // Anterior leaflet at aortomitral curtain (q = 0, frac = 0.15) -> zero degenerative MAC mineral.
      mitralLeafletPoint(mv, 0, 0, 0.15, pt);
      const hitAml = classifyHeart(heart, pose, pt[0]! + pose.swingX, pt[1]!, pt[2]!, sample);
      assert.equal(hitAml, true);
      assert.equal(sample.structure, Structure.MitralAnterior);
      assert.equal(sample.mineralFraction, 0, `${caseId} anterior curtain leaflet must not carry basal MAC mineral`);
    }

    // AS (calcification=0.30) must exceed HFpEF (calcification=0.15) at the same basal P2 site.
    const basalAt = (caseId: string) => {
      const { heart, tables } = buildCaseModels(loadCaseById(caseId), REST_PATIENT);
      const pose = computeHeartPose(heart, cycleStateAt(tables, 0.22));
      mitralLeafletPoint(pose.valves.mitral, 1, 0, 0.08, pt);
      classifyHeart(heart, pose, pt[0]! + pose.swingX, pt[1]!, pt[2]!, sample);
      return sample.mineralFraction;
    };
    assert.ok(basalAt(AS) > 1.8 * basalAt(HFPEF), 'basal PML mineralFraction scales linearly with mitral.calcification');

    // Rheumatic mitral stenosis keeps anterior + posterior distal plaque mineralization intact.
    const { heart: msHeart, tables: msTables } = buildCaseModels(loadCaseById(MS), REST_PATIENT);
    const msPose = computeHeartPose(msHeart, cycleStateAt(msTables, 0.65));
    mitralLeafletPoint(msPose.valves.mitral, 0, 0.8, 0.5, pt);
    assert.equal(classifyHeart(msHeart, msPose, pt[0]! + msPose.swingX, pt[1]!, pt[2]!, sample), true);
    assert.equal(sample.structure, Structure.MitralAnterior);
    assert.ok(sample.mineralFraction > 0.3, `rheumatic AML commissural mineralFraction=${sample.mineralFraction}`);
  });

  it('casts a measurable posterior acoustic shadow behind the calcified basal posterior mitral leaflet in severe AS PLAX', () => {
    const c = loadCaseById(AS);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const dr = spec.depthCm / spec.samples;

    for (const phase of [0.22, 0.95]) {
      const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const beam = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('plax')!, heart, thorax)),
      );
      const scene: Scene = { heart, heartPose, thorax, physics: scenePhysicsFor(c, acq) };
      const render = (testHeartClassifier?: Scene['testHeartClassifier']) => {
        const frame = allocPolarFrame(spec);
        new ProceduralSliceRenderer().render({ ...scene, testHeartClassifier }, beam, spec, 0, frame);
        const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
        applyConsole(frame, acq, createConsoleState(c.seed), u8);
        return { frame, u8 };
      };

      const on = render();
      const off = render((x, y, z, s) => {
        const ok = classifyHeart(heart, heartPose, x, y, z, s);
        if (ok && s.structure === Structure.MitralPosterior) s.mineralFraction = 0;
        return ok;
      });
      assert.deepEqual(on.frame.structure, off.frame.structure);

      let shadowedRays = 0;
      let maxDb = 0;
      let maxGrayDrop = 0;
      for (let li = 0; li < spec.lines; li++) {
        let lastPml = -1;
        for (let si = 0; si < spec.samples; si++) {
          if (on.frame.structure[li * spec.samples + si] === Structure.MitralPosterior) lastPml = si;
        }
        if (lastPml < 0) continue;
        let rayMaxDb = 0;
        for (let si = lastPml + Math.ceil(0.3 / dr); si < spec.samples && (si - lastPml) * dr <= 2.5; si++) {
          const i = li * spec.samples + si;
          if (on.frame.tissue[i] === Tissue.Lung || on.frame.tissue[i] === Tissue.None) break;
          const db = lossDb(off.frame.transmission[i]! / on.frame.transmission[i]!);
          rayMaxDb = Math.max(rayMaxDb, db);
          if (on.frame.tissue[i] !== Tissue.Blood) {
            maxGrayDrop = Math.max(maxGrayDrop, off.u8[i]! - on.u8[i]!);
          }
        }
        if (rayMaxDb >= 1.5) shadowedRays++;
        maxDb = Math.max(maxDb, rayMaxDb);
      }

      assert.ok(
        shadowedRays >= 3 && maxDb >= 5.0 && maxGrayDrop >= 10,
        `AS PLAX φ=${phase}: shadowedRays=${shadowedRays}, maxDb=${maxDb.toFixed(2)} dB, maxGrayDrop=${maxGrayDrop}`,
      );
    }

    // Normal valve has zero MitralPosterior shadow counterfactual difference.
    const nc = loadCaseById(NORMAL);
    const { heart: nHeart, thorax: nThorax, tables: nTables } = buildCaseModels(nc, REST_PATIENT);
    const nPose = computeHeartPose(nHeart, cycleStateAt(nTables, 0.22));
    const nBeam = beamFrameFromPose(
      poseFromControl(nThorax, canonicalControl(getViewTarget('plax')!, nHeart, nThorax)),
    );
    const nScene: Scene = { heart: nHeart, heartPose: nPose, thorax: nThorax, physics: scenePhysicsFor(nc, acq) };
    const fOn = allocPolarFrame(spec);
    const fOff = allocPolarFrame(spec);
    new ProceduralSliceRenderer().render(nScene, nBeam, spec, 0, fOn);
    new ProceduralSliceRenderer().render(
      {
        ...nScene,
        testHeartClassifier(x, y, z, s) {
          const ok = classifyHeart(nHeart, nPose, x, y, z, s);
          if (ok && s.structure === Structure.MitralPosterior) s.mineralFraction = 0;
          return ok;
        },
      },
      nBeam,
      spec,
      0,
      fOff,
    );
    assert.deepEqual(fOn.transmission, fOff.transmission);
  });

  it('bounds far-field mineral aperture radius with exact CPU<->GLSL mirror parity and preserves crisp deep shadows', () => {
    const mirror = glslMirrors([GLSL_COMMON + GLSL_PASS_P_MAIN]).find(
      (m) => m.tsName === 'mineralApertureRadius',
    );
    assert.ok(mirror?.glsl, mirror?.reason ?? 'mineralApertureRadius GLSL mirror missing in GLSL_PASS_P_MAIN');

    const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
    const dTheta = spec.sectorRad / spec.lines;
    for (const r of [2, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16]) {
      for (const focusCm of [6, 9, 12]) {
        const kLines = beamWindowHalfLines(r, focusCm, dTheta, TX_APERTURE_SPREAD);
        const cpu = mineralApertureRadius(r, focusCm, dTheta, kLines);
        const gpu = mirror.glsl(r, focusCm, dTheta, kLines) as number;
        assert.ok(Math.abs(cpu - gpu) < 1e-6, `r=${r}, focus=${focusCm}: cpu=${cpu}, gpu=${gpu}`);
        assert.ok(cpu >= 1 && cpu <= Math.max(1, kLines), `r=${r}: radius=${cpu} out of [1, ${kLines}]`);
      }
    }

    // Beyond the 9 cm focal zone (11..16 cm), mineral aperture must stay strictly narrower than the diverging K.
    for (const r of [11, 12, 13, 14, 15, 16]) {
      const kLines = beamWindowHalfLines(r, 9, dTheta, TX_APERTURE_SPREAD);
      const rMin = mineralApertureRadius(r, 9, dTheta, kLines);
      assert.ok(rMin < kLines - 1.5, `r=${r} cm: mineralR=${rMin.toFixed(2)} should be tightly bounded vs K=${kLines}`);
    }

    // Synthetic compact 4-line calcific boss at 8.5 cm (focus = 9 cm): deep-field umbra at 12..15 cm stays crisp
    // with smooth symmetric penumbra edges.
    const lines = spec.lines;
    const samples = spec.samples;
    const n = lines * samples;
    const dr = spec.depthCm / samples;
    const bossCenter = Math.floor(lines / 2);
    const runCompact = (withBoss: boolean) => {
      const re = new Float32Array(n).fill(1);
      const tr = new Float32Array(n);
      const ti = new Uint8Array(n).fill(Tissue.Myocardium);
      const atten = new Float32Array(n).fill(0.4 * dr);
      const fraction = new Float32Array(n);
      const doppler = new Float32Array(n);
      const fundamental = new Float32Array(n).fill(0.35 * dr);
      if (withBoss) {
        const s0 = Math.round(8.5 / dr);
        const s1 = Math.round(8.75 / dr);
        for (let li = bossCenter - 1; li <= bossCenter + 2; li++) {
          fraction.fill(0.9, li * samples + s0, li * samples + s1);
          doppler.fill(0.9, li * samples + s0, li * samples + s1);
        }
      }
      beamMarch(
        re,
        new Float32Array(n),
        tr,
        ti,
        atten,
        spec,
        1,
        new Float32Array((lines + 1) * samples),
        1,
        null,
        0,
        null,
        null,
        null,
        null,
        { fraction, doppler, fundamental, frequencyMHz: 2.5, fAtten: 3.0 },
      );
      return tr;
    };

    const trOn = runCompact(true);
    const trOff = runCompact(false);
    const dbAt = (li: number, rCm: number) => {
      const si = Math.round(rCm / dr - 0.5);
      return lossDb(trOff[li * samples + si]! / trOn[li * samples + si]!);
    };
    const db10 = dbAt(bossCenter, 10);
    const db12 = dbAt(bossCenter, 12);
    const db14 = dbAt(bossCenter, 14);
    const db15 = dbAt(bossCenter, 15);
    assert.ok(
      db12 >= 17 && db14 >= 18 && db15 >= 19,
      `far-field boss umbra: 10=${db10.toFixed(1)}, 12=${db12.toFixed(1)}, 14=${db14.toFixed(1)}, 15=${db15.toFixed(1)} dB`,
    );
    assert.ok(
      db14 >= db10,
      `no far-field washout from 10 cm (${db10.toFixed(1)} dB) to 14 cm (${db14.toFixed(1)} dB)`,
    );

    // Smooth non-aliased penumbra on both sides at r = 13 cm (gradual ramp, no harsh jump straight from 0 to full umbra).
    const flankLeft = [bossCenter - 4, bossCenter - 3, bossCenter - 2, bossCenter - 1, bossCenter].map((li) => dbAt(li, 13));
    const flankRight = [bossCenter + 5, bossCenter + 4, bossCenter + 3, bossCenter + 2, bossCenter + 1].map((li) => dbAt(li, 13));
    for (const flank of [flankLeft, flankRight]) {
      assert.ok(flank[0]! < 1.0 && flank[flank.length - 1]! > 15, `flank=${flank.map((v) => v.toFixed(1)).join(',')}`);
      assert.ok(
        flank.filter((v) => v >= 1.0 && v <= 15).length >= 2,
        `penumbra must span >= 2 intermediate lines: ${flank.map((v) => v.toFixed(1)).join(',')}`,
      );
      for (let i = 1; i < flank.length; i++) {
        assert.ok(flank[i]! > flank[i - 1]!, `non-monotonic penumbra: ${flank.map((v) => v.toFixed(1)).join(',')}`);
      }
    }
  });

  it('maintains crisp far-field calcific shadow contrast beyond the 9 cm focus in severe AS (PLAX & PSAX-AV) and MAC (PLAX)', () => {
    const cases = [
      { id: AS, view: 'plax', phase: 0.22, band: [11, 13] as const, minMedianDb: 28, minEdgeRampLines: 2 },
      { id: AS, view: 'plax', phase: 0.95, band: [11, 13] as const, minMedianDb: 15, minEdgeRampLines: 2 },
      { id: AS, view: 'psax-av', phase: 0.22, band: [11, 14] as const, minMedianDb: 33, minEdgeRampLines: 3 },
      { id: HFPEF, view: 'plax', phase: 0.22, band: [12, 14.5] as const, minMedianDb: 12, minEdgeRampLines: 2 },
    ] as const;

    for (const cfg of cases) {
      const ctrl = calcificShadowControl(cfg.id, cfg.view, cfg.phase);
      const { spec } = ctrl;
      const dr = spec.depthCm / spec.samples;
      const farDbs: number[] = [];
      for (const ray of ctrl.rays) {
        for (let si = 0; si < spec.samples; si++) {
          const r = (si + 0.5) * dr;
          if (r < cfg.band[0] || r > cfg.band[1] || si <= ray.last) continue;
          const i = ray.li * spec.samples + si;
          if (ctrl.on.frame.tissue[i] === Tissue.Lung || ctrl.on.frame.tissue[i] === Tissue.None) break;
          farDbs.push(lossDb(ctrl.off.frame.transmission[i]! / ctrl.on.frame.transmission[i]!));
        }
      }
      const farMed = median(farDbs);
      assert.ok(
        farMed >= cfg.minMedianDb,
        `${cfg.id} ${cfg.view} φ=${cfg.phase} far-field [${cfg.band[0]}..${cfg.band[1]} cm] median=${farMed.toFixed(2)} dB < ${cfg.minMedianDb} dB`,
      );

      // Check smooth non-aliased penumbra on the leading edge at the midpoint of the far-field band.
      const siMid = Math.round((0.5 * (cfg.band[0] + cfg.band[1])) / dr - 0.5);
      const liEdge = ctrl.rays[0]!.li;
      const edgeProfile: number[] = [];
      for (let li = Math.max(0, liEdge - 3); li <= Math.min(spec.lines - 1, liEdge + 3); li++) {
        const i = li * spec.samples + siMid;
        if (ctrl.on.frame.tissue[i] === Tissue.Lung) continue;
        edgeProfile.push(lossDb(ctrl.off.frame.transmission[i]! / ctrl.on.frame.transmission[i]!));
      }
      const intermediate = edgeProfile.filter((db) => db >= 0.5 && db <= 0.85 * farMed);
      assert.ok(
        intermediate.length >= cfg.minEdgeRampLines,
        `${cfg.id} ${cfg.view} edge penumbra too harsh: ${edgeProfile.map((v) => v.toFixed(1)).join(', ')}`,
      );
    }
  });
});
