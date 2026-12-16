import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { applyMmodeColumnDecorrelation } from '@/simulator/core/stripEngine';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  buildNoiseKernels,
  buildPsfKernels,
  ENVELOPE_NORM,
  LATERAL_TAPS,
  MAX_LATERAL_RADIUS,
  noiseLateralScale,
  psfKey,
  sectorLineCos,
} from './acoustic/psf';
import { buildNoiseKernelsCached, uploadKernelTable } from './gpu/glHelpers';
import { COLOR_TISSUE_PRIO_HI } from './postprocess/colorMap';
import {
  applyConsole,
  createConsoleState,
  NOISE_FLOOR,
  NOISE_RMS,
  receiverNoise,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { buildScanLut, computeSectorMapping, scanConvertLut } from './scanConvert';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function corr2d(
  buf: Uint8ClampedArray | Float32Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  w: number,
  h: number,
  dx: number,
  dy: number,
  stride = 1,
  offset = 0,
): number {
  let sx = 0,
    sy = 0,
    sxx = 0,
    syy = 0,
    sxy = 0,
    n = 0;
  for (let y = y0; y < y0 + h - dy; y++) {
    for (let x = x0; x < x0 + w - dx; x++) {
      const a = buf[(y * width + x) * stride + offset]!;
      const b = buf[((y + dy) * width + (x + dx)) * stride + offset]!;
      sx += a;
      sy += b;
      sxx += a * a;
      syy += b * b;
      sxy += a * b;
      n++;
    }
  }
  if (n < 2) return 0;
  const mx = sx / n;
  const my = sy / n;
  const vx = sxx / n - mx * mx;
  const vy = syy / n - my * my;
  return vx > 1e-12 && vy > 1e-12 ? (sxy / n - mx * my) / Math.sqrt(vx * vy) : 0;
}

/** Row-mean-subtracted (depth-detrended) lag-1 lateral correlation on a polar `(lines × samples)` buffer. */
function detrendedPolarLat1(
  buf: Uint8ClampedArray | Float32Array,
  samples: number,
  l0: number,
  l1: number,
  s0: number,
  s1: number,
): number {
  let sx = 0,
    sy = 0,
    sxx = 0,
    syy = 0,
    sxy = 0,
    n = 0;
  for (let si = s0; si < s1; si++) {
    let rowMean = 0;
    for (let li = l0; li < l1; li++) rowMean += buf[li * samples + si]!;
    rowMean /= l1 - l0;
    for (let li = l0; li < l1 - 1; li++) {
      const a = buf[li * samples + si]! - rowMean;
      const b = buf[(li + 1) * samples + si]! - rowMean;
      sx += a;
      sy += b;
      sxx += a * a;
      syy += b * b;
      sxy += a * b;
      n++;
    }
  }
  if (n < 2) return 0;
  const mx = sx / n;
  const my = sy / n;
  const vx = sxx / n - mx * mx;
  const vy = syy / n - my * my;
  return vx > 1e-12 && vy > 1e-12 ? (sxy / n - mx * my) / Math.sqrt(vx * vy) : 0;
}

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] ?? 0;
}

describe('R30.3 · 2D far-field acoustic texture & CPU↔WebGL2 receiver noise parity', () => {
  it('progressively narrows far-field receiver noise with 0.58 floor, 0.55-line sampling floor, shallow-focus anchor, unit L2 energy, and WebGL2 parity', () => {
    // Smooth monotonic far-field taper from 1.0 (near field) to 0.58 (far field)
    assert.equal(noiseLateralScale(0, 9), 1);
    assert.equal(noiseLateralScale(5.5, 9), 1);
    assert.ok(noiseLateralScale(9.5, 9) > 0.72 && noiseLateralScale(9.5, 9) < 0.85);
    assert.ok(Math.abs(noiseLateralScale(14.0, 9) - 0.58) < 1e-9);
    assert.ok(Math.abs(noiseLateralScale(24.0, 9) - 0.58) < 1e-9);
    let prev = 1;
    for (let r = 0; r <= 20; r += 0.5) {
      const s = noiseLateralScale(r, 9);
      assert.ok(s <= prev + 1e-12 && s >= 0.58 - 1e-12, `non-monotonic at r=${r}: ${s}`);
      prev = s;
    }

    // Shallow transmit focus (4–5 cm) anchors to refFocus = max(8, focusCm) so mid-field LV never collapses
    assert.equal(noiseLateralScale(5.0, 4), 1);
    for (let r = 0; r <= 20; r += 1) {
      assert.equal(
        noiseLateralScale(r, 4),
        noiseLateralScale(r, 8),
        `shallow focus=4 must anchor identically to refFocus=8 at r=${r}`,
      );
    }

    // Exact unit L2 energy (Σw² = 1), sampling floor, symmetry, speckleScale=1, and CPU↔WebGL2 upload parity
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    for (const tier of ['low', 'medium', 'high'] as const) {
      for (const harmonics of [true, false]) {
        for (const frequencyMHz of [2.5, 3.5]) {
          const settings = { ...acq, harmonics, frequencyMHz };
          const spec = polarSpecFor(settings, tier);
          const kNoise = buildNoiseKernels(spec, frequencyMHz, harmonics);
          const kCached = buildNoiseKernelsCached(spec, settings);
          const kBase = buildPsfKernels(spec, frequencyMHz, harmonics, 0, null, false);
          const kPsf = buildPsfKernels(spec, frequencyMHz, harmonics);

          assert.equal(kNoise.key, `noise|${psfKey(spec, frequencyMHz, harmonics, 0, null)}`);
          assert.equal(kCached.key, kNoise.key);
          assert.deepEqual(
            kCached.lateral,
            kNoise.lateral,
            'WebGL2 cached noise kernel must match CPU bit-for-bit',
          );
          assert.deepEqual(kCached.axial, kNoise.axial);
          assert.deepEqual(kCached.lateralRadius, kNoise.lateralRadius);

          // Axial unit L2 energy
          let axE = 0;
          for (let i = 0; i < kNoise.axial.length; i++) axE += kNoise.axial[i]! ** 2;
          assert.ok(Math.abs(axE - 1) < 1e-5, `axial L2 energy ${axE}`);

          // Lateral unit L2 energy, symmetry, and 0.55-line sampling floor (never collapses below R=2 when baseline >= 2)
          for (let si = 0; si < spec.samples; si++) {
            assert.equal(kNoise.speckleScale[si], 1);
            const R = kNoise.lateralRadius[si]!;
            const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
            let e = kNoise.lateral[centre]! ** 2;
            for (let j = 1; j <= R; j++) {
              const wp = kNoise.lateral[centre + j]!;
              const wn = kNoise.lateral[centre - j]!;
              assert.ok(Math.abs(wp - wn) < 1e-6, `asymmetric noise tap at si=${si}, j=${j}`);
              e += wp * wp + wn * wn;
            }
            assert.ok(Math.abs(e - 1) < 1e-5, `${tier} f=${frequencyMHz} harm=${harmonics} si=${si}: L2=${e}`);
            assert.ok(
              R <= kPsf.lateralRadius[si]!,
              `noise radius ${R} must not exceed full PSF ${kPsf.lateralRadius[si]}`,
            );
            if (kBase.lateralRadius[si]! >= 2) {
              assert.ok(
                R >= 2,
                `${tier} f=${frequencyMHz} harm=${harmonics} si=${si}: radius collapsed to ${R} (< 2)`,
              );
            }
          }

          // Far-field noise kernel narrows cleanly below baseline on HIGH 2.5 MHz
          if (tier === 'high' && frequencyMHz === 2.5) {
            const farSi = Math.floor((14 / spec.depthCm) * spec.samples);
            assert.ok(
              kNoise.lateralRadius[farSi]! < kBase.lateralRadius[farSi]!,
              `HIGH far noise radius (${kNoise.lateralRadius[farSi]}) must narrow below baseline (${kBase.lateralRadius[farSi]})`,
            );
          }
        }
      }
    }

    // Verify uploadKernelTable packs the narrowed far-field noise taps verbatim for GLSL_NOISE_LATERAL_FRAG
    const spec = polarSpecFor(acq, 'high');
    const kGpu = buildNoiseKernelsCached(spec, acq);
    let uploaded: Float32Array | null = null;
    const fakeGl = {
      TEXTURE_2D: 0x0de1,
      RGBA32F: 0x8814,
      RGBA: 0x1908,
      FLOAT: 0x1406,
      bindTexture: () => {},
      texImage2D: (
        _t: number,
        _l: number,
        _if: number,
        _w: number,
        _h: number,
        _b: number,
        _f: number,
        _ty: number,
        data: Float32Array,
      ) => {
        uploaded = data;
      },
    } as unknown as WebGL2RenderingContext;
    uploadKernelTable(fakeGl, {} as WebGLTexture, kGpu, spec);
    assert.ok(uploaded !== null);
    const farSi = Math.floor((14 / spec.depthCm) * spec.samples);
    const row = (farSi + 1) * LATERAL_TAPS;
    assert.equal(uploaded![(row + MAX_LATERAL_RADIUS) * 4 + 1], kGpu.lateralRadius[farSi]);
    assert.equal(
      uploaded![(row + MAX_LATERAL_RADIUS) * 4],
      kGpu.lateral[farSi * LATERAL_TAPS + MAX_LATERAL_RADIUS],
    );

    // Filtered receiver noise preserves E|n|² ≈ NOISE_RMS² and mean(|n|) ≈ NOISE_RMS / ENVELOPE_NORM
    const n = spec.lines * spec.samples;
    const re = new Float32Array(n);
    const im = new Float32Array(n);
    const tmpRe = new Float32Array(n);
    const tmpIm = new Float32Array(n);
    receiverNoise(
      kGpu,
      spec.lines,
      spec.samples,
      0,
      101,
      re,
      im,
      tmpRe,
      tmpIm,
      sectorLineCos(spec.lines, spec.sectorRad),
    );
    let pSum = 0;
    let envSum = 0;
    let cnt = 0;
    for (let li = 10; li < spec.lines - 10; li++) {
      for (let si = Math.floor(spec.samples * 0.7); si < spec.samples - 5; si++) {
        const idx = li * spec.samples + si;
        const p2 = re[idx]! * re[idx]! + im[idx]! * im[idx]!;
        pSum += p2;
        envSum += Math.sqrt(p2);
        cnt++;
      }
    }
    const rmsMeas = Math.sqrt(pSum / cnt);
    const expectedMeanEnv = NOISE_RMS / ENVELOPE_NORM;
    assert.ok(
      Math.abs(rmsMeas - NOISE_RMS) / NOISE_RMS < 0.06,
      `far-field receiver noise RMS ${rmsMeas.toExponential(3)} drifted from NOISE_RMS ${NOISE_RMS.toExponential(3)}`,
    );
    assert.ok(
      Math.abs(envSum / cnt - expectedMeanEnv) / expectedMeanEnv < 0.06,
      `far-field receiver noise mean envelope ${(envSum / cnt).toExponential(3)} drifted from ${expectedMeanEnv.toExponential(3)}`,
    );
  });

  it('reduces detrended far-field polar correlation without spoke collapse, preserves focusCm=4 cm LV, reduces PLAX/PSAX-PM H3, and holds A4C contracts', () => {
    const measureNoiseRho = (
      tier: 'low' | 'medium' | 'high',
      frequencyMHz: number,
      focusCm: number,
      r0: number,
      r1: number,
      useBaseline: boolean,
    ) => {
      const settings = { ...DEFAULT_ACQUISITION, frequencyMHz, focusCm, persistence: 0 };
      const spec = polarSpecFor(settings, tier);
      const k = useBaseline
        ? buildPsfKernels(spec, frequencyMHz, settings.harmonics, 0, null, false)
        : buildNoiseKernels(spec, frequencyMHz, settings.harmonics);
      const n = spec.lines * spec.samples;
      const re = new Float32Array(n);
      const im = new Float32Array(n);
      const tr = new Float32Array(n);
      const ti = new Float32Array(n);
      receiverNoise(k, spec.lines, spec.samples, 0, 101, re, im, tr, ti, sectorLineCos(spec.lines, spec.sectorRad));
      const env = new Float32Array(n);
      for (let i = 0; i < n; i++) env[i] = Math.hypot(re[i]!, im[i]!);
      const s0 = Math.floor((r0 / spec.depthCm) * spec.samples);
      const s1 = Math.floor((r1 / spec.depthCm) * spec.samples);
      const l0 = Math.floor(spec.lines * 0.25);
      const l1 = Math.floor(spec.lines * 0.75);
      return detrendedPolarLat1(env, spec.samples, l0, l1, s0, s1);
    };

    // 1. HIGH 2.5 MHz f=9: meaningful far-field reduction vs baseline AND lower bound >= 0.15 (anti-spoke guard)
    const highFarBase = measureNoiseRho('high', 2.5, 9, 12, 15.5, true);
    const highFarNew = measureNoiseRho('high', 2.5, 9, 12, 15.5, false);
    assert.ok(
      highFarNew < highFarBase - 0.25 && highFarNew < 0.36,
      `HIGH far detrended ρ_env=${highFarNew.toFixed(3)} must drop meaningfully below baseline=${highFarBase.toFixed(3)}`,
    );
    assert.ok(
      highFarNew >= 0.15,
      `HIGH far detrended ρ_env=${highFarNew.toFixed(3)} must stay >= 0.15 to prevent radial-spoke aliasing`,
    );

    // 2. LOW, MEDIUM, and HIGH 3.5 MHz never collapse to 1-line spokes (0.007-0.020 before sampling floor)
    for (const [label, tier, f] of [
      ['LOW 2.5 MHz', 'low', 2.5],
      ['MEDIUM 2.5 MHz', 'medium', 2.5],
      ['HIGH 3.5 MHz', 'high', 3.5],
    ] as const) {
      const farRho = measureNoiseRho(tier, f, 9, 12, 15.5, false);
      assert.ok(
        farRho >= 0.08,
        `${label} far detrended ρ_env=${farRho.toFixed(3)} must stay >= 0.08 (anti-spoke sampling floor)`,
      );
    }

    // 3. Shallow focus (focusCm = 4 cm): mid-field LV (5–7 cm) detrended correlation stays close to baseline
    const f4MidBase = measureNoiseRho('high', 2.5, 4, 5, 7, true);
    const f4MidNew = measureNoiseRho('high', 2.5, 4, 5, 7, false);
    assert.ok(
      Math.abs(f4MidNew - f4MidBase) < 0.04 && f4MidNew > 0.65,
      `focusCm=4 cm mid-field LV ρ_env=${f4MidNew.toFixed(3)} must preserve baseline=${f4MidBase.toFixed(3)}`,
    );

    // 4. 2D Cartesian deep background (128x42 patch matching Astra audit) on pure noise, PLAX & PSAX-PM
    const renderer = new ProceduralSliceRenderer();
    const acq = { ...DEFAULT_ACQUISITION, grayMap: 'clinical' as const, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const W = 900;
    const H = 640;
    const mapping = computeSectorMapping(spec, W, H, false, 1);
    const lut = buildScanLut(spec, mapping);
    const yDeep = Math.min(H - 50, Math.round(mapping.apexY + 13.0 * mapping.pxPerCm));
    const xDeep = Math.round(W / 2 - 64);

    const zero = allocPolarFrame(spec);
    const u8Zero = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(zero, acq, createConsoleState(101), u8Zero);
    const rgbaZero = new Uint8ClampedArray(W * H * 4);
    scanConvertLut(u8Zero, lut, rgbaZero);
    const zeroDetLat1 = detrendedPolarLat1(
      u8Zero,
      spec.samples,
      Math.floor(spec.lines * 0.2),
      Math.floor(spec.lines * 0.8),
      Math.floor(spec.samples * 0.72),
      Math.floor(spec.samples * 0.96),
    );
    const zeroH3 = corr2d(rgbaZero, W, H, xDeep, yDeep, 128, 42, 3, 0, 4, 0);
    assert.ok(
      zeroDetLat1 >= 0.15 && zeroDetLat1 < 0.55,
      `pure-noise far detrended polar lag-1=${zeroDetLat1.toFixed(3)} must lie in [0.15, 0.55)`,
    );
    assert.ok(zeroH3 < 0.70, `pure-noise deep Cartesian H3=${zeroH3.toFixed(3)} should be < 0.70 (was 0.804)`);

    const cNorm = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(cNorm, REST_PATIENT);
    const hp0 = computeHeartPose(heart, cycleStateAt(tables, 0));
    for (const viewId of ['plax', 'psax-pm'] as const) {
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget(viewId)!, heart, thorax)),
        1,
      );
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, heartPose: hp0, thorax, physics: scenePhysicsFor(cNorm, acq) }, bm, spec, 0, frame);
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(cNorm.seed), u8);
      const rgba = new Uint8ClampedArray(W * H * 4);
      scanConvertLut(u8, lut, rgba);
      const h3 = corr2d(rgba, W, H, xDeep, yDeep, 128, 42, 3, 0, 4, 0);
      const v3 = corr2d(rgba, W, H, xDeep, yDeep, 128, 42, 0, 3, 4, 0);
      assert.ok(
        h3 < 0.68,
        `${viewId} deep Cartesian H3=${h3.toFixed(3)} should drop well below 0.77-0.82 baseline`,
      );
      assert.ok(v3 < 0.25, `${viewId} deep Cartesian V3=${v3.toFixed(3)} should stay crisp`);
    }

    // 5. A4C clinical contrast & MS SEC preservation
    const bmA4c = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('a4c')!, heart, thorax)),
      1,
    );
    const evalA4c = (caseId: string, phase: number) => {
      const c = loadCaseById(caseId);
      const m = buildCaseModels(c, REST_PATIENT);
      const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase));
      const bm =
        caseId === 'normal-excellent-window'
          ? bmA4c
          : beamFrameFromPose(
              poseFromControl(m.thorax, canonicalControl(getViewTarget('a4c')!, m.heart, m.thorax)),
              1,
            );
      const frame = allocPolarFrame(spec);
      renderer.render(
        { heart: m.heart, heartPose: hp, thorax: m.thorax, physics: scenePhysicsFor(c, acq) },
        bm,
        spec,
        phase,
        frame,
      );
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);
      const la: number[] = [];
      const myo: number[] = [];
      for (let i = 0; i < u8.length; i++) {
        if (frame.structure[i] === Structure.LaCavity) la.push(u8[i]!);
        if (frame.tissue[i] === Tissue.Myocardium) myo.push(u8[i]!);
      }
      return { la: median(la), myo: median(myo) };
    };
    const ed = evalA4c('normal-excellent-window', 0.0);
    const es = evalA4c('normal-excellent-window', 0.3);
    const ms = evalA4c('mitral-stenosis-severe', 0.0);
    assert.ok(ed.la <= 59, `Normal A4C ED LA p50=${ed.la} must remain <= 59`);
    assert.ok(es.la <= 56, `Normal A4C ES LA p50=${es.la} must remain <= 56`);
    assert.ok(ed.myo >= 73 && ed.myo <= 127, `Normal A4C ED myo p50=${ed.myo} outside [73, 127]`);
    assert.ok(ms.la >= ed.la + 10, `Severe MS LA SEC p50=${ms.la} must stand >= 10 grey above normal LA ${ed.la}`);
  });
});

describe('R30.3 · M-mode static-band decorrelation without Venetian-blind banding or AMM/CMM/TAPSE regression', () => {
  it('smoothly decorrelates static thorax speckle with exact period-128 wrap closure at clutterLevel=0', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    const physics = { ...scenePhysicsFor(c, acq), clutterLevel: 0, windowAttenuation: 0 };
    const scene = { heart, heartPose: hp, thorax, physics };
    const renderer = new ProceduralSliceRenderer();
    const theta = -0.32;

    const traceAt = (pulse: number) => {
      const amp = new Float32Array(S);
      const st = new Uint8Array(S);
      const tr = new Float32Array(S);
      const ti = new Uint8Array(S);
      renderer.renderMmodeLine(scene, bm, spec, S, theta, pulse, amp, st, tr, ti);
      return { amp, st, ti };
    };

    const p0 = traceAt(0);
    const p32 = traceAt(32);
    const p127 = traceAt(127);
    const p128 = traceAt(128);

    // Static thorax band (1.0..3.8 cm): pulse=32 genuinely decorrelates static speckle vs pulse=0,
    // pulse=128 wraps back to exact pulse=0 (with clutterLevel=0), and pulse=127 -> 0 is smooth/continuous.
    const s0 = Math.floor((1.0 / acq.depthCm) * S);
    const s1 = Math.floor((3.8 / acq.depthCm) * S);
    let sx = 0,
      sy = 0,
      sxx = 0,
      syy = 0,
      sxy = 0,
      n = 0;
    let m0 = 0,
      m32 = 0;
    let maxWrapDiff = 0;
    let diff127Sum = 0;
    let diff32Sum = 0;
    let staticCount = 0;
    for (let s = s0; s < s1; s++) {
      const a = p0.amp[s]!;
      const b = p32.amp[s]!;
      sx += a;
      sy += b;
      sxx += a * a;
      syy += b * b;
      sxy += a * b;
      m0 += a;
      m32 += b;
      n++;
      // Exclude blood and samples within axial PSF support (±30 samples) of blood so only static thorax is checked
      let nearBlood = false;
      for (let k = Math.max(0, s - 30); k <= Math.min(S - 1, s + 30); k++) {
        if (p0.ti[k] === Tissue.Blood) {
          nearBlood = true;
          break;
        }
      }
      if (!nearBlood) {
        maxWrapDiff = Math.max(maxWrapDiff, Math.abs(p128.amp[s]! - a));
        diff127Sum += Math.abs(p127.amp[s]! - a);
        diff32Sum += Math.abs(b - a);
        staticCount++;
      }
    }
    assert.ok(staticCount > 40, 'expected static thorax samples in 1.0–3.8 cm');
    const mx = sx / n;
    const my = sy / n;
    const corr0_32 = (sxy / n - mx * my) / Math.sqrt((sxx / n - mx * mx) * (syy / n - my * my));
    assert.ok(
      corr0_32 < 0.85,
      `static thorax speckle should decorrelate across pulses (corr0_32=${corr0_32.toFixed(3)})`,
    );
    const meanRatio = m32 / Math.max(1e-9, m0);
    assert.ok(
      meanRatio > 0.7 && meanRatio < 1.35,
      `static thorax mean amplitude should remain unbiased across pulses (ratio=${meanRatio.toFixed(3)})`,
    );
    assert.ok(
      maxWrapDiff < 1e-6,
      `period-128 wrap must match pulse=0 on static thorax with clutterLevel=0 (maxDiff=${maxWrapDiff})`,
    );
    assert.ok(
      diff127Sum < 0.35 * diff32Sum,
      `pulse=127→0 wrap seam must stay smooth (${(diff127Sum / staticCount).toExponential(3)} vs pulse=32 ${(diff32Sum / staticCount).toExponential(3)})`,
    );
  });

  it('applyMmodeColumnDecorrelation preserves unit mean, avoids horizontal AMM mirror/slab artifacts, removes variance ripple, and bounds dynamic range', () => {
    const S = 800;
    const depthCm = 16;

    // 1. strength=0 is a strict no-op (CMM protection)
    const noopVal = Math.fround(0.05);
    const noop = new Float32Array(S).fill(noopVal);
    applyMmodeColumnDecorrelation(noop, S, depthCm, 1.37, 101, undefined, 0);
    for (let s = 0; s < S; s++) assert.equal(noop[s], noopVal);

    // 2. Dark cavity blood (amp <= NOISE_FLOOR): practically zero modulation (no snowstorm noise)
    const dark = new Float32Array(S).fill(0.35 * NOISE_FLOOR);
    applyMmodeColumnDecorrelation(dark, S, depthCm, 1.37, 101);
    let maxDarkRel = 0;
    for (let s = 0; s < S; s++) {
      maxDarkRel = Math.max(maxDarkRel, Math.abs(dark[s]! / (0.35 * NOISE_FLOOR) - 1));
    }
    assert.ok(
      maxDarkRel < 0.025,
      `dark blood cavity max relative shift ${(maxDarkRel * 100).toFixed(2)}% must stay < 2.5%`,
    );

    // 3. Unit mean, reduced near-field sigma (0.19), bounded peak-to-peak dB, far-field taper, smoothness & inter-beat decorrelation
    const nearSamples: number[] = [];
    const farSamples: number[] = [];
    const beat1Near = new Float32Array(200);
    const beat2Near = new Float32Array(200);
    const sNear0 = Math.floor((1.5 / depthCm) * S);
    const sFar0 = Math.floor((11.5 / depthCm) * S);
    let minNearGain = Infinity;
    let maxNearGain = 0;

    for (let k = 0; k < 40; k++) {
      const col = new Float32Array(S).fill(0.05);
      applyMmodeColumnDecorrelation(col, S, depthCm, 0.25 * k, 101);
      for (let i = 0; i < 200; i++) {
        const gNear = col[sNear0 + i]! / 0.05;
        nearSamples.push(gNear);
        if (gNear < minNearGain) minNearGain = gNear;
        if (gNear > maxNearGain) maxNearGain = gNear;
        farSamples.push(col[sFar0 + i]! / 0.05);
      }
      if (k === 4) for (let i = 0; i < 200; i++) beat1Near[i] = col[sNear0 + i]!;
      if (k === 8) for (let i = 0; i < 200; i++) beat2Near[i] = col[sNear0 + i]!;
    }

    const stats = (arr: number[]) => {
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      const std = Math.sqrt(arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length);
      return { mean, std };
    };
    const nearSt = stats(nearSamples);
    const farSt = stats(farSamples);
    const peakToPeakDb = 20 * Math.log10(maxNearGain / minNearGain);
    assert.ok(Math.abs(nearSt.mean - 1) < 0.025, `near-field mean gain ${nearSt.mean.toFixed(4)} must stay near 1.0`);
    assert.ok(Math.abs(farSt.mean - 1) < 0.015, `far-field mean gain ${farSt.mean.toFixed(4)} must stay near 1.0`);
    assert.ok(
      nearSt.std >= 0.14 && nearSt.std <= 0.24,
      `near-field modulation std ${nearSt.std.toFixed(3)} should lie in [0.14, 0.24] (sigmaLn=0.19)`,
    );
    assert.ok(
      peakToPeakDb < 12.5,
      `near-field peak-to-peak swing ${peakToPeakDb.toFixed(1)} dB must stay well below 20.5 dB (< 12.5 dB)`,
    );
    assert.ok(
      farSt.std < nearSt.std * 0.35,
      `far-field modulation std (${farSt.std.toFixed(3)}) must taper strongly below near-field (${nearSt.std.toFixed(3)})`,
    );

    // Axial smoothness (PSF scale, not vertical salt-and-pepper)
    let axNum = 0,
      axDen = 0;
    const b1Mean = beat1Near.reduce((a, b) => a + b, 0) / beat1Near.length;
    for (let i = 0; i < beat1Near.length - 1; i++) {
      axNum += (beat1Near[i]! - b1Mean) * (beat1Near[i + 1]! - b1Mean);
      axDen += (beat1Near[i]! - b1Mean) ** 2;
    }
    assert.ok(axNum / axDen > 0.94, `axial lag-1 correlation ${(axNum / axDen).toFixed(3)} must stay smooth (> 0.94)`);

    // Inter-beat decorrelation (1 s later is genuinely distinct)
    let diffSum = 0;
    for (let i = 0; i < beat1Near.length; i++) diffSum += Math.abs(beat1Near[i]! - beat2Near[i]!);
    assert.ok(diffSum / beat1Near.length > 0.004, 'inter-beat near-field columns must decorrelate cleanly');

    // 4. Phase-staggered second octave suppresses 3.8 Hz smoothstep variance ripple across quarter-phases
    const phaseStds: number[] = [];
    for (let q = 0; q < 4; q++) {
      const vals: number[] = [];
      for (let p = 0; p < 12; p++) {
        const col = new Float32Array(S).fill(0.05);
        applyMmodeColumnDecorrelation(col, S, depthCm, (p + q * 0.25) / 3.8, 101);
        for (let i = 0; i < 200; i++) vals.push(col[sNear0 + i]! / 0.05);
      }
      phaseStds.push(stats(vals).std);
    }
    const rippleRatio = Math.max(...phaseStds) / Math.min(...phaseStds);
    assert.ok(
      rippleRatio < 1.25,
      `3.8 Hz quarter-phase variance ripple ratio=${rippleRatio.toFixed(3)} (${phaseStds.map((x) => x.toFixed(3)).join(',')}) must stay < 1.25`,
    );

    // 5. Horizontal AMM regression: (-4, 5) -> (+4, 5) has symmetric depthsCm[s] = hypot(x, 5),
    //    yet rz = sCm * 6.5 must produce neither mirror-symmetric banding nor a flat central gain slab.
    const ammS = 400;
    const ammSpanCm = 8;
    const ammDepths = new Float64Array(ammS);
    for (let s = 0; s < ammS; s++) {
      const x = -4 + ammSpanCm * ((s + 0.5) / ammS);
      ammDepths[s] = Math.hypot(x, 5);
    }
    const ammCol = new Float32Array(ammS).fill(0.05);
    applyMmodeColumnDecorrelation(ammCol, ammS, ammSpanCm, 1.37, 101, ammDepths);
    let mirrorDiffSum = 0;
    let msx = 0,
      msy = 0,
      msxx = 0,
      msyy = 0,
      msxy = 0;
    const half = ammS / 2;
    for (let s = 0; s < half; s++) {
      const a = ammCol[s]! / 0.05;
      const b = ammCol[ammS - 1 - s]! / 0.05;
      mirrorDiffSum += Math.abs(a - b);
      msx += a;
      msy += b;
      msxx += a * a;
      msyy += b * b;
      msxy += a * b;
    }
    const mirrorMeanDiff = mirrorDiffSum / half;
    const mmx = msx / half;
    const mmy = msy / half;
    const mirrorCorr = (msxy / half - mmx * mmy) / Math.sqrt((msxx / half - mmx * mmx) * (msyy / half - mmy * mmy));
    assert.ok(
      mirrorMeanDiff > 0.08 && mirrorCorr < 0.45,
      `horizontal AMM must not be mirror-symmetric (meanDiff=${mirrorMeanDiff.toFixed(3)}, corr=${mirrorCorr.toFixed(3)})`,
    );
    const centerVals: number[] = [];
    for (let s = 125; s < 275; s++) centerVals.push(ammCol[s]! / 0.05);
    const centerSt = stats(centerVals);
    assert.ok(
      centerSt.std > 0.08,
      `horizontal AMM center [-1.5, +1.5] cm must not collapse to a flat vertical slab (std=${centerSt.std.toFixed(3)})`,
    );
  });

  it('breaks PH TAPSE 1–6 cm Venetian-blind banding while keeping RV cavity clean, TAPSE accurate, and CMM tissue priority at baseline', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const truth = computeGroundTruth(c).rightHeart.tapseCm;
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
    const inp = {
      ...baseInput(),
      probe: ctrl,
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 640, height: 480 },
    };
    const core = new SimulatorCore(c, inp);
    try {
      for (let i = 0; i < 15; i++) core.step(0.032);
      const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
      core.setInput({
        ...inp,
        modality: 'm-mode',
        cursorThetaRad: dop.result.thetaRad,
        gateDepthCm: dop.result.rCm,
      });
      for (let i = 0; i < 110; i++) core.step(0.032);

      const mm = core.mmodeStrip!;
      const validCols = Math.min(mm.cols, mm.head);
      const depthCm = inp.settings.depthCm;

      // 1. Static/slow near-mid band (1–6 cm): horizontal lag-10 correlation & beat-to-beat repetition drop measurably
      const s0 = Math.floor((1.0 / depthCm) * mm.samples);
      const s1 = Math.floor((6.0 / depthCm) * mm.samples);
      const corr10 = corr2d(mm.grey, mm.cols, mm.samples, 20, s0, validCols - 40, s1 - s0, 10, 0);
      assert.ok(
        corr10 < 0.70,
        `PH TAPSE 1–6 cm lag-10 horizontal corr=${corr10.toFixed(3)} should drop below 0.70 (baseline 0.734)`,
      );

      // Beat-to-beat correlation at matched phase in 1–6 cm drops well below 0.990 baseline
      let bx = 0,
        by = 0,
        bxx = 0,
        byy = 0,
        bxy = 0,
        bn = 0;
      for (let col = 20; col < validCols - 150; col++) {
        const b0 = mm.beatIndex[col]!;
        const p0 = mm.phase[col]!;
        let match = -1;
        let bestDp = 1;
        for (let k = col + 50; k < validCols - 20; k++) {
          if (mm.beatIndex[k]! === b0 + 1) {
            const dp = Math.abs(mm.phase[k]! - p0);
            if (dp < bestDp) {
              bestDp = dp;
              match = k;
            }
          }
        }
        if (match >= 0 && bestDp < 0.02) {
          for (let s = s0; s < s1; s++) {
            const a = mm.grey[s * mm.cols + col]!;
            const b = mm.grey[s * mm.cols + match]!;
            bx += a;
            by += b;
            bxx += a * a;
            byy += b * b;
            bxy += a * b;
            bn++;
          }
        }
      }
      assert.ok(bn > 1000, 'expected matched beat-to-beat samples');
      const mbx = bx / bn;
      const mby = by / bn;
      const beat2beat = (bxy / bn - mbx * mby) / Math.sqrt((bxx / bn - mbx * mbx) * (byy / bn - mby * mby));
      assert.ok(
        beat2beat < 0.965,
        `PH TAPSE 1–6 cm beat-to-beat corr=${beat2beat.toFixed(3)} should break 0.990 mechanical stamp`,
      );

      // 2. Dark RV cavity (7–11 cm): stays clean and dark without snowstorm noise
      const c0 = Math.floor((7.0 / depthCm) * mm.samples);
      const c1 = Math.floor((11.0 / depthCm) * mm.samples);
      let cavSum = 0;
      let cavN = 0;
      for (let s = c0; s < c1; s++) {
        for (let col = 20; col < validCols - 20; col++) {
          cavSum += mm.grey[s * mm.cols + col]!;
          cavN++;
        }
      }
      const cavMean = cavSum / cavN;
      assert.ok(cavMean < 42, `RV cavity mean grey=${cavMean.toFixed(1)} must stay clean/dark (< 42)`);

      // 3. TAPSE clinical measurement accuracy untouched
      const m = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
      assert.ok(m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse');
      const errPct = (Math.abs(m.result.tapseCm - truth) / truth) * 100;
      assert.ok(
        m.result.tapseCm < 1.6 && errPct <= 16,
        `PH TAPSE=${m.result.tapseCm.toFixed(2)} cm vs truth=${truth.toFixed(2)} cm (${errPct.toFixed(1)}%)`,
      );
    } finally {
      core.dispose();
    }

    // 4. CMM tissue-write-priority preservation (grey >= COLOR_TISSUE_PRIO_HI stays at baseline, no hole surge)
    const cNorm = loadCaseById('normal-excellent-window');
    const models = buildCaseModels(cNorm, REST_PATIENT);
    const a4cCtrl = canonicalControl(getViewTarget('a4c')!, models.heart, models.thorax);
    const cmmInp = {
      ...baseInput(),
      probe: a4cCtrl,
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 480, height: 360 },
    };
    const cmmCore = new SimulatorCore(cNorm, cmmInp);
    try {
      for (let i = 0; i < 12; i++) cmmCore.step(0.032);
      const vpTarget = cmmCore.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(vpTarget?.kind === 'autoDopplerTarget' && vpTarget.result.ok);
      cmmCore.setInput({
        ...cmmInp,
        modality: 'cmm',
        cursorThetaRad: vpTarget.result.thetaRad,
        gateDepthCm: vpTarget.result.rCm,
      });
      for (let i = 0; i < 65; i++) cmmCore.step(0.032);
      const cmm = cmmCore.mmodeStrip!;
      const cols = Math.min(cmm.cols, cmm.head);
      assert.ok(cols > 40, 'expected populated CMM strip');
      const d = cmmInp.settings.depthCm;
      const sMid0 = Math.floor((1.5 / d) * cmm.samples);
      const sMid1 = Math.floor((8.0 / d) * cmm.samples);
      const sLv0 = Math.floor((2.5 / d) * cmm.samples);
      const sLv1 = Math.floor((9.0 / d) * cmm.samples);
      let midCells = 0;
      let midHighGrey = 0;
      let lvCells = 0;
      let lvHighGrey = 0;
      for (let s = sMid0; s < sLv1; s++) {
        for (let col = 10; col < cols - 5; col++) {
          const g = cmm.grey[s * cmm.cols + col]!;
          if (s < sMid1) {
            midCells++;
            if (g >= COLOR_TISSUE_PRIO_HI) midHighGrey++;
          }
          if (s >= sLv0) {
            lvCells++;
            if (g >= COLOR_TISSUE_PRIO_HI) lvHighGrey++;
          }
        }
      }
      const midHiPct = (100 * midHighGrey) / midCells;
      const lvHiPct = (100 * lvHighGrey) / lvCells;
      assert.ok(
        lvHiPct < 0.25,
        `CMM LV inflow (2.5–9 cm) grey >= ${COLOR_TISSUE_PRIO_HI} (${lvHiPct.toFixed(3)}%) must stay at baseline (< 0.25%)`,
      );
      assert.ok(
        midHiPct < 2.0,
        `CMM 1.5–8 cm grey >= ${COLOR_TISSUE_PRIO_HI} (${midHiPct.toFixed(3)}%) must stay at baseline (< 2.0%)`,
      );
    } finally {
      cmmCore.dispose();
    }
  });
});
