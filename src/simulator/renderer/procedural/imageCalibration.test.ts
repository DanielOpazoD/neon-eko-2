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
    const phases = [0.0, 0.25];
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

      for (const phase of phases) {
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
        ['MitralAnterior', Structure.MitralAnterior, 3.0],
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
});
