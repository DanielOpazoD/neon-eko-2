import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  buildLineKernels,
  buildNoiseKernels,
  buildPsfKernels,
  LATERAL_TAPS,
  MAX_LATERAL_RADIUS,
} from '../acoustic/psf';
import { uploadKernelTable } from '../gpu/glHelpers';
import { GLSL_PASS_B_MAIN } from '../gpu/glslPasses';
import { applyConsole, createConsoleState, NO_ARTIFACTS } from '../postprocess/consolePipeline';
import { scenePhysicsFor } from '../scenePhysics';
import {
  allocPolarFrame,
  CALIBRATED_SPEC,
  DEFAULT_ACQUISITION,
  polarSpecFor,
} from '../types';
import { ProceduralSliceRenderer } from './sliceRenderer';

describe('2D HIGH speckle grid-density normalization (CPU + WebGL2 contract)', () => {
  it('computes exact unity speckleScale on CALIBRATED_SPEC and uploads it in uPsf .b channel', () => {
    const kCal = buildPsfKernels(CALIBRATED_SPEC, DEFAULT_ACQUISITION.frequencyMHz, DEFAULT_ACQUISITION.harmonics);
    assert.equal(kCal.speckleScale.length, CALIBRATED_SPEC.samples);
    for (let si = 0; si < CALIBRATED_SPEC.samples; si++) {
      assert.equal(kCal.speckleScale[si], 1, `calibrated HIGH sample ${si} must be exact 1`);
    }

    const fineSpec = polarSpecFor({ ...DEFAULT_ACQUISITION, depthCm: 8, zoom: 2, lineDensity: 'high' }, 'high');
    const kFine = buildPsfKernels(fineSpec, DEFAULT_ACQUISITION.frequencyMHz, DEFAULT_ACQUISITION.harmonics);
    assert.ok(kFine.speckleScale[Math.floor(fineSpec.samples / 2)]! < 0.65, 'fine grid scales down coherent phasor sum');

    const kNoise = buildNoiseKernels(fineSpec, DEFAULT_ACQUISITION.frequencyMHz, DEFAULT_ACQUISITION.harmonics);
    for (let si = 0; si < fineSpec.samples; si++) {
      assert.equal(kNoise.speckleScale[si], 1, `noise kernel should skip speckleScale computation at si=${si}`);
    }

    const coarseSpec = polarSpecFor({ ...DEFAULT_ACQUISITION, lineDensity: 'low' }, 'high');
    const kCoarse = buildPsfKernels(coarseSpec, DEFAULT_ACQUISITION.frequencyMHz, DEFAULT_ACQUISITION.harmonics);
    assert.ok(kCoarse.speckleScale[Math.floor(coarseSpec.samples * 0.2)]! > 1.1, 'coarse shallow grid scales up to calibrated HIGH');

    // Verify uploadKernelTable packs speckleScale[si] into channel .b of (MAX_LATERAL_RADIUS, si + 1)
    let uploaded: Float32Array | null = null;
    const fakeGl = {
      TEXTURE_2D: 0x0de1,
      RGBA32F: 0x8814,
      RGBA: 0x1908,
      FLOAT: 0x1406,
      bindTexture: () => {},
      texImage2D: (_t: number, _l: number, _if: number, _w: number, _h: number, _b: number, _f: number, _ty: number, data: Float32Array) => {
        uploaded = data;
      },
    } as unknown as WebGL2RenderingContext;
    uploadKernelTable(fakeGl, {} as WebGLTexture, kFine, fineSpec);
    assert.ok(uploaded !== null);
    for (let si = 0; si < fineSpec.samples; si++) {
      const idx = ((si + 1) * LATERAL_TAPS + MAX_LATERAL_RADIUS) * 4 + 2;
      assert.equal(uploaded![idx], kFine.speckleScale[si], `uPsf.b mismatch at si=${si}`);
    }
    assert.match(GLSL_PASS_B_MAIN, /texelFetch\(uPsf,\s*ivec2\(PSF_LATERAL_RADIUS,\s*si \+ 1\),\s*0\)\.b/);
  });

  it('collapses 2D HIGH myocardial brightness drift across depth (8–24 cm), HD zoom (1–2x), and lineDensity (low–high) to <= 3 grey', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)),
      1,
    );
    const renderer = new ProceduralSliceRenderer();

    const configs = [
      { label: 'd=16 z=1.0 med', depthCm: 16, zoom: 1, lineDensity: 'medium' as const },
      { label: 'd=8  z=1.0 med', depthCm: 8, zoom: 1, lineDensity: 'medium' as const },
      { label: 'd=12 z=1.0 med', depthCm: 12, zoom: 1, lineDensity: 'medium' as const },
      { label: 'd=20 z=1.0 med', depthCm: 20, zoom: 1, lineDensity: 'medium' as const },
      { label: 'd=24 z=1.0 med', depthCm: 24, zoom: 1, lineDensity: 'medium' as const },
      { label: 'd=16 z=1.5 med', depthCm: 16, zoom: 1.5, lineDensity: 'medium' as const },
      { label: 'd=16 z=2.0 med', depthCm: 16, zoom: 2.0, lineDensity: 'medium' as const },
      { label: 'd=16 z=1.0 low', depthCm: 16, zoom: 1, lineDensity: 'low' as const },
      { label: 'd=16 z=1.0 hi', depthCm: 16, zoom: 1, lineDensity: 'high' as const },
      { label: 'd=8  z=2.0 hi', depthCm: 8, zoom: 2.0, lineDensity: 'high' as const },
    ];

    const myoGreys: number[] = [];
    for (const cfg of configs) {
      const acq = { ...DEFAULT_ACQUISITION, ...cfg, persistence: 0 };
      const spec = polarSpecFor(acq, 'high');
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) }, beam, spec, 0, frame);
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(1), u8);
      const dr = spec.depthCm / spec.samples;
      let sum = 0;
      let cnt = 0;
      for (let li = 0; li < spec.lines; li++) {
        for (let si = 0; si < spec.samples; si++) {
          const r = (si + 0.5) * dr;
          if (r < 2 || r > 7.5) continue;
          const i = li * spec.samples + si;
          if (frame.tissue[i] === Tissue.Myocardium) {
            sum += u8[i]!;
            cnt++;
          }
        }
      }
      assert.ok(cnt > 100, `expected myocardium samples for ${cfg.label}`);
      myoGreys.push(sum / cnt);
    }

    const spread = Math.max(...myoGreys) - Math.min(...myoGreys);
    assert.ok(
      spread <= 3.0,
      `2D HIGH myocardial grey spread across zoom/depth/lineDensity should be <= 3.0 grey, got ${spread.toFixed(2)} (${myoGreys.map((g) => g.toFixed(1)).join(', ')})`,
    );
  });
});

describe('M-mode vs 2D HIGH acoustic calibration', () => {
  it('includes 2D lateral coherent gain Σ w_lat(r) in buildLineKernels and matches 2D HIGH across five clinical cases', () => {
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const lk = buildLineKernels(spec, S, acq.frequencyMHz, acq.harmonics);

    // 2D HIGH lateral coherent sum Σ w_lat(r) sits in ~2.0–2.55 from 2 to 11 cm
    for (const rCm of [2, 4, 7, 11]) {
      const si = Math.floor(rCm / (acq.depthCm / S));
      const g = lk.lateralCoherent[si]!;
      assert.ok(g > 1.95 && g < 2.65, `lateralCoherent at ${rCm} cm = ${g.toFixed(3)}`);
    }

    const cases = [
      'normal-excellent-window',
      'aortic-stenosis-severe',
      'hocm-sam',
      'mitral-stenosis-severe',
      'pericardial-effusion-tamponade',
    ] as const;
    const renderer = new ProceduralSliceRenderer();
    const seeds = [1, 2, 3, 4];
    const baseRays = [65, 80, 95, 110];

    for (const caseId of cases) {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const beam = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)),
        1,
      );
      const acc = new Map<number, { a2: number; g2: number; n2: number; am: number; gm: number; nm: number }>();

      for (const phase of [tables.timings.mvcS / tables.rrS, 0.25]) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
        for (const seed of seeds) {
          const scene = { heart, heartPose: hp, thorax, physics: { ...scenePhysicsFor(c, acq), seed } };
          const frame = allocPolarFrame(spec);
          renderer.render(scene, beam, spec, phase, frame);
          const u8_2d = new Uint8ClampedArray(spec.lines * spec.samples);
          applyConsole(frame, acq, createConsoleState(seed), u8_2d);

          // Include rays crossing the mitral anterior leaflet interior (>= 3 samples) alongside the LV rays
          const raySet = new Set<number>(baseRays);
          for (let li = 0; li < spec.lines; li += 3) {
            let mvHits = 0;
            for (let si = 0; si < spec.samples; si++) {
              if (frame.structure[li * spec.samples + si] === Structure.MitralAnterior) mvHits++;
            }
            if (mvHits >= 3) raySet.add(li);
          }

          for (const li of raySet) {
            const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / spec.lines;
            const mAmp = new Float32Array(S);
            const mSt = new Uint8Array(S);
            const mTr = new Float32Array(S);
            const mTi = new Uint8Array(S);
            renderer.renderMmodeLine(scene, beam, spec, S, theta, 0, mAmp, mSt, mTr, mTi);
            const mFrame = {
              spec: { ...spec, lines: 1, samples: S, elevationSamples: 1 },
              amplitude: mAmp,
              structure: mSt,
              transmission: mTr,
              tissue: mTi,
              segment: new Uint8Array(S),
            };
            const u8_m = new Uint8ClampedArray(S);
            applyConsole(mFrame, acq, createConsoleState(seed), u8_m, NO_ARTIFACTS, {
              noisePulses: 5,
              edgeStep: Math.round(S / spec.samples),
            });
            for (let si = 0; si < spec.samples; si++) {
              const idx = li * spec.samples + si;
              const st = frame.structure[idx]!;
              const e = acc.get(st) ?? { a2: 0, g2: 0, n2: 0, am: 0, gm: 0, nm: 0 };
              e.a2 += frame.amplitude[idx]!;
              e.g2 += u8_2d[idx]!;
              e.n2++;
              acc.set(st, e);
            }
            for (let si = 0; si < S; si++) {
              const st = mSt[si]!;
              const e = acc.get(st) ?? { a2: 0, g2: 0, n2: 0, am: 0, gm: 0, nm: 0 };
              e.am += mAmp[si]!;
              e.gm += u8_m[si]!;
              e.nm++;
              acc.set(st, e);
            }
          }
        }
      }

      for (const [label, st, maxDb] of [
        ['ChestWall', Structure.ChestWall, 3.0],
        ['RvWall', Structure.RvWall, 3.0],
        ['Pericardium', Structure.Pericardium, 3.5],
        ['LvWallSeptal', Structure.LvWallSeptal, 3.0],
        // Thin-sheet M-mode coherent beam gain intentionally resolves leaflets crisper than 2D scan-converted mean
        ['MitralAnterior', Structure.MitralAnterior, 5.5],
        ['Lung', Structure.Lung, 3.0],
      ] as const) {
        const e = acc.get(st);
        if (!e || e.n2 < 5 || e.nm < 10) continue;
        const dbDiff = 20 * Math.log10((e.am / e.nm + 1e-7) / (e.a2 / e.n2 + 1e-7));
        const meanGreyM = e.gm / e.nm;
        assert.ok(
          Math.abs(dbDiff) <= maxDb,
          `${caseId} ${label}: M-mode vs 2D HIGH drift ${dbDiff.toFixed(2)} dB exceeds ±${maxDb} dB`,
        );
        if (st === Structure.Pericardium) {
          assert.ok(meanGreyM < 215, `${caseId} Pericardium M-mode mean grey ${meanGreyM.toFixed(1)} saturated`);
        }
      }
    }
  });

  it('clamps and aligns M-mode ray index li at sector boundaries (i = 0 and i = lines - 1) without edge dropout', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const renderer = new ProceduralSliceRenderer();
    const seeds = [1, 2, 3, 4];

    const edgeChecks = [
      { view: 'a4c' as const, li: 0 },
      { view: 'a4c' as const, li: spec.lines - 1 },
      { view: 'plax' as const, li: spec.lines - 1 },
    ];

    for (const { view, li } of edgeChecks) {
      const beam = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(view), heart, thorax)),
        1,
      );
      const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / spec.lines;
      let a2Lung = 0,
        n2Lung = 0,
        amLung = 0,
        nmLung = 0,
        peak2 = 0,
        peakM = 0;
      let a2Tis = 0,
        n2Tis = 0,
        amTis = 0,
        nmTis = 0;
      for (const seed of seeds) {
        const scene = { heart, heartPose: hp, thorax, physics: { ...scenePhysicsFor(c, acq), seed } };
        const frame = allocPolarFrame(spec);
        renderer.render(scene, beam, spec, 0, frame);
        const mAmp = new Float32Array(S);
        const mSt = new Uint8Array(S);
        const mTr = new Float32Array(S);
        const mTi = new Uint8Array(S);
        renderer.renderMmodeLine(scene, beam, spec, S, theta, 0, mAmp, mSt, mTr, mTi);
        for (let si = 0; si < spec.samples; si++) {
          const idx = li * spec.samples + si;
          const v = frame.amplitude[idx]!;
          if (frame.tissue[idx] === Tissue.Lung) {
            a2Lung += v;
            n2Lung++;
            if (v > peak2) peak2 = v;
          } else if (frame.tissue[idx] !== Tissue.None) {
            a2Tis += v;
            n2Tis++;
          }
        }
        for (let si = 0; si < S; si++) {
          const v = mAmp[si]!;
          if (mTi[si] === Tissue.Lung) {
            amLung += v;
            nmLung++;
            if (v > peakM) peakM = v;
          } else if (mTi[si] !== Tissue.None) {
            amTis += v;
            nmTis++;
          }
        }
      }
      assert.ok(n2Lung > 20 && nmLung > 40, `expected lung samples on ${view} edge ray li=${li}`);
      const dbLung = 20 * Math.log10((amLung / nmLung + 1e-7) / (a2Lung / n2Lung + 1e-7));
      const dbPeak = 20 * Math.log10((peakM + 1e-7) / (peak2 + 1e-7));
      const dbTis = 20 * Math.log10((amTis / nmTis + 1e-7) / (a2Tis / n2Tis + 1e-7));
      assert.ok(
        Math.abs(dbLung) <= 3.5,
        `${view} edge ray li=${li}: M-mode vs 2D lung drift ${dbLung.toFixed(2)} dB exceeds ±3.5 dB`,
      );
      assert.ok(
        Math.abs(dbPeak) <= 4.0,
        `${view} edge ray li=${li}: M-mode vs 2D pleural peak drift ${dbPeak.toFixed(2)} dB exceeds ±4.0 dB`,
      );
      assert.ok(
        Math.abs(dbTis) <= 4.0,
        `${view} edge ray li=${li}: M-mode vs 2D tissue drift ${dbTis.toFixed(2)} dB exceeds ±4.0 dB`,
      );
    }

    // Extreme boundary angles at ±sectorRad/2 must clamp li cleanly into [0, lines - 1]
    const beamA4c = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)),
      1,
    );
    const scene = { heart, heartPose: hp, thorax, physics: { ...scenePhysicsFor(c, acq), seed: 1 } };
    for (const theta of [-spec.sectorRad / 2, spec.sectorRad / 2]) {
      const mAmp = new Float32Array(S);
      const mSt = new Uint8Array(S);
      const mTr = new Float32Array(S);
      const mTi = new Uint8Array(S);
      renderer.renderMmodeLine(scene, beamA4c, spec, S, theta, 0, mAmp, mSt, mTr, mTi);
      let maxLung = 0;
      for (let si = 0; si < S; si++) {
        assert.ok(Number.isFinite(mAmp[si]!), 'boundary M-mode amplitude must be finite');
        if (mTi[si] === Tissue.Lung && mAmp[si]! > maxLung) maxLung = mAmp[si]!;
      }
      assert.ok(maxLung > 1e-3, `boundary theta=${theta.toFixed(3)} lost pleural echo (maxLung=${maxLung})`);
    }
  });

  it('propagates ref.speckleScale into M-mode grainScale across HD Zoom (HIGH d=8 z=2 high) and LOW tier (d=16 z=1 med)', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)),
      1,
    );
    const renderer = new ProceduralSliceRenderer();
    const seeds = [1, 2, 3, 4];

    const configs = [
      { label: 'HIGH d=16 z=1 med', tier: 'high' as const, acq: { ...DEFAULT_ACQUISITION, persistence: 0 } },
      {
        label: 'HIGH d=8 z=2 hi',
        tier: 'high' as const,
        acq: { ...DEFAULT_ACQUISITION, depthCm: 8, zoom: 2, lineDensity: 'high' as const, persistence: 0 },
      },
      {
        label: 'HIGH d=16 z=1 low',
        tier: 'high' as const,
        acq: { ...DEFAULT_ACQUISITION, lineDensity: 'low' as const, persistence: 0 },
      },
      { label: 'LOW d=16 z=1 med', tier: 'low' as const, acq: { ...DEFAULT_ACQUISITION, persistence: 0 } },
    ];

    const drifts: Record<string, number> = {};
    for (const cfg of configs) {
      const spec = polarSpecFor(cfg.acq, cfg.tier);
      const S = mmodeLineSamples(cfg.acq.depthCm);
      const lk = buildLineKernels(spec, S, cfg.acq.frequencyMHz, cfg.acq.harmonics);
      const midSi = Math.floor((5 / cfg.acq.depthCm) * S);
      if (cfg.label === 'HIGH d=16 z=1 med') {
        assert.equal(lk.speckleScaleAt[midSi], 1, 'calibrated HIGH speckleScaleAt must be 1');
      } else if (cfg.label === 'HIGH d=8 z=2 hi') {
        assert.ok(lk.speckleScaleAt[midSi]! < 0.65, `expected HD Zoom speckleScaleAt < 0.65, got ${lk.speckleScaleAt[midSi]}`);
      } else if (cfg.label === 'HIGH d=16 z=1 low') {
        assert.ok(lk.speckleScaleAt[midSi]! > 1.0, `expected HIGH lowDens speckleScaleAt > 1.0, got ${lk.speckleScaleAt[midSi]}`);
      } else {
        assert.equal(lk.speckleScaleAt[midSi], 1, `expected LOW baseline speckleScaleAt === 1.0, got ${lk.speckleScaleAt[midSi]}`);
      }

      const rays = [
        Math.floor(spec.lines * 0.4),
        Math.floor(spec.lines * 0.5),
        Math.floor(spec.lines * 0.6),
        Math.floor(spec.lines * 0.7),
      ];
      let a2 = 0,
        n2 = 0,
        am = 0,
        nm = 0;
      for (const seed of seeds) {
        const scene = { heart, heartPose: hp, thorax, physics: { ...scenePhysicsFor(c, cfg.acq), seed } };
        const frame = allocPolarFrame(spec);
        renderer.render(scene, beam, spec, 0, frame);
        for (const li of rays) {
          const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / spec.lines;
          const mAmp = new Float32Array(S);
          const mSt = new Uint8Array(S);
          const mTr = new Float32Array(S);
          const mTi = new Uint8Array(S);
          renderer.renderMmodeLine(scene, beam, spec, S, theta, 0, mAmp, mSt, mTr, mTi);
          for (let si = 0; si < spec.samples; si++) {
            const idx = li * spec.samples + si;
            if (frame.tissue[idx] === Tissue.Myocardium) {
              a2 += frame.amplitude[idx]!;
              n2++;
            }
          }
          for (let si = 0; si < S; si++) {
            if (mTi[si] === Tissue.Myocardium) {
              am += mAmp[si]!;
              nm++;
            }
          }
        }
      }
      assert.ok(n2 > 100 && nm > 200, `expected myocardium samples for ${cfg.label}`);
      const db = 20 * Math.log10((am / nm + 1e-7) / (a2 / n2 + 1e-7));
      drifts[cfg.label] = db;
      assert.ok(
        Math.abs(db) <= 2.0,
        `${cfg.label}: M-mode vs 2D myocardium drift ${db.toFixed(2)} dB exceeds ±2.0 dB`,
      );
    }

    const zoomDelta = Math.abs(drifts['HIGH d=8 z=2 hi']! - drifts['HIGH d=16 z=1 med']!);
    assert.ok(
      zoomDelta <= 1.0,
      `M-mode vs 2D myocardium zoom shift (${zoomDelta.toFixed(2)} dB) should stay <= 1.0 dB`,
    );
  });
});
