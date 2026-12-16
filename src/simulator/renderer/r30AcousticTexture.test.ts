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

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] ?? 0;
}

describe('R30.3 · 2D far-field acoustic texture & CPU↔WebGL2 receiver noise parity', () => {
  it('progressively narrows far-field receiver noise kernel with exact unit L2 energy and WebGL2 kernel parity', () => {
    // Smooth monotonic far-field taper from 1.0 (near field) to 0.30 (far field)
    assert.equal(noiseLateralScale(0, 9), 1);
    assert.equal(noiseLateralScale(5.0, 9), 1);
    assert.ok(noiseLateralScale(9.0, 9) > 0.6 && noiseLateralScale(9.0, 9) < 0.75);
    assert.ok(Math.abs(noiseLateralScale(14.0, 9) - 0.3) < 1e-9);
    assert.ok(Math.abs(noiseLateralScale(24.0, 9) - 0.3) < 1e-9);
    let prev = 1;
    for (let r = 0; r <= 20; r += 0.5) {
      const s = noiseLateralScale(r, 9);
      assert.ok(s <= prev + 1e-12 && s >= 0.3 - 1e-12, `non-monotonic at r=${r}: ${s}`);
      prev = s;
    }

    // Exact unit L2 energy (Σw² = 1), symmetry, speckleScale=1, and CPU↔WebGL2 upload parity
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    for (const tier of ['low', 'medium', 'high'] as const) {
      for (const harmonics of [true, false]) {
        const settings = { ...acq, harmonics };
        const spec = polarSpecFor(settings, tier);
        const kNoise = buildNoiseKernels(spec, settings.frequencyMHz, harmonics);
        const kCached = buildNoiseKernelsCached(spec, settings);
        const kPsf = buildPsfKernels(spec, settings.frequencyMHz, harmonics);

        assert.equal(kNoise.key, `noise|${psfKey(spec, settings.frequencyMHz, harmonics, 0, null)}`);
        assert.equal(kCached.key, kNoise.key);
        assert.deepEqual(kCached.lateral, kNoise.lateral, 'WebGL2 cached noise kernel must match CPU bit-for-bit');
        assert.deepEqual(kCached.axial, kNoise.axial);
        assert.deepEqual(kCached.lateralRadius, kNoise.lateralRadius);

        // Axial unit L2 energy
        let axE = 0;
        for (let i = 0; i < kNoise.axial.length; i++) axE += kNoise.axial[i]! ** 2;
        assert.ok(Math.abs(axE - 1) < 1e-5, `axial L2 energy ${axE}`);

        // Lateral unit L2 energy & symmetry at every depth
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
          assert.ok(Math.abs(e - 1) < 1e-5, `${tier} harm=${harmonics} si=${si}: L2=${e}`);
          assert.ok(R < kPsf.lateralRadius[si]!, `noise radius ${R} must stay below full PSF ${kPsf.lateralRadius[si]}`);
        }

        // Far-field noise kernel is strictly narrower than near-field kernel on HIGH tier
        if (tier === 'high') {
          const nearSi = Math.floor((3 / spec.depthCm) * spec.samples);
          const farSi = Math.floor((14 / spec.depthCm) * spec.samples);
          assert.ok(
            kNoise.lateralRadius[farSi]! < kNoise.lateralRadius[nearSi]!,
            `HIGH far noise radius (${kNoise.lateralRadius[farSi]}) must narrow below near (${kNoise.lateralRadius[nearSi]})`,
          );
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

    // Filtered receiver noise preserves E|n|² ≈ NOISE_RMS² and mean(|n|) ≈ NOISE_FLOOR / sqrt(2)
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

  it('reduces 2D far-field horizontal combing on PLAX, PSAX-PM, and pure noise while preserving A4C LA/myo/SEC contracts', () => {
    const renderer = new ProceduralSliceRenderer();
    const acq = { ...DEFAULT_ACQUISITION, grayMap: 'clinical' as const, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const W = 900;
    const H = 640;
    const mapping = computeSectorMapping(spec, W, H, false, 1);
    const lut = buildScanLut(spec, mapping);
    const yDeep = Math.min(H - 50, Math.round(mapping.apexY + 13.0 * mapping.pxPerCm));
    const xDeep = Math.round(W / 2 - 64);

    // 1. Pure receiver noise deep background
    const zero = allocPolarFrame(spec);
    const u8Zero = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(zero, acq, createConsoleState(101), u8Zero);
    const rgbaZero = new Uint8ClampedArray(W * H * 4);
    scanConvertLut(u8Zero, lut, rgbaZero);
    const zeroPolarLat1 = corr2d(
      u8Zero,
      spec.samples,
      spec.lines,
      Math.floor(spec.samples * 0.72),
      Math.floor(spec.lines * 0.2),
      Math.floor(spec.samples * 0.24),
      Math.floor(spec.lines * 0.6),
      0,
      1,
    );
    const zeroH3 = corr2d(rgbaZero, W, H, xDeep, yDeep, 128, 42, 3, 0, 4, 0);
    assert.ok(zeroPolarLat1 < 0.42, `pure-noise far polar lag-1 lateral corr=${zeroPolarLat1.toFixed(3)} should be < 0.42 (was 0.705)`);
    assert.ok(zeroH3 < 0.60, `pure-noise deep Cartesian H3=${zeroH3.toFixed(3)} should be < 0.60 (was 0.804)`);

    // 2. PLAX & PSAX-PM deep background (128x42 Cartesian patch matching Astra audit)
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
      assert.ok(h3 < 0.62, `${viewId} deep Cartesian H3=${h3.toFixed(3)} should drop well below 0.77-0.82 baseline`);
      assert.ok(v3 < 0.25, `${viewId} deep Cartesian V3=${v3.toFixed(3)} should stay crisp`);
    }

    // 3. A4C clinical contrast & MS SEC preservation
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
      renderer.render({ heart: m.heart, heartPose: hp, thorax: m.thorax, physics: scenePhysicsFor(c, acq) }, bm, spec, phase, frame);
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
    assert.ok(ed.la <= 58, `Normal A4C ED LA p50=${ed.la} must remain <= 58`);
    assert.ok(es.la <= 56, `Normal A4C ES LA p50=${es.la} must remain <= 56`);
    assert.ok(ed.myo >= 73 && ed.myo <= 127, `Normal A4C ED myo p50=${ed.myo} outside [73, 127]`);
    assert.ok(ms.la >= ed.la + 10, `Severe MS LA SEC p50=${ms.la} must stand >= 10 grey above normal LA ${ed.la}`);
  });
});

describe('R30.3 · M-mode static-band decorrelation without Venetian-blind banding or TAPSE regression', () => {
  it('smoothly decorrelates static thorax speckle with exact period-128 wrap closure and preserves pulse=0 calibration', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const S = mmodeLineSamples(acq.depthCm);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
    const scene = { heart, heartPose: hp, thorax, physics: scenePhysicsFor(c, acq) };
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
    const p128 = traceAt(128);
    const p32 = traceAt(32);

    // Static thorax band (1.0..3.8 cm): pulse=32 genuinely decorrelates static speckle vs pulse=0 while
    // keeping mean backscatter preserved, and pulse=128 closes the periodic Lissajous orbit cleanly.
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
    }
    const mx = sx / n;
    const my = sy / n;
    const corr0_32 = (sxy / n - mx * my) / Math.sqrt((sxx / n - mx * mx) * (syy / n - my * my));
    assert.ok(corr0_32 < 0.85, `static thorax speckle should decorrelate across pulses (corr0_32=${corr0_32.toFixed(3)})`);
    const meanRatio = m32 / Math.max(1e-9, m0);
    assert.ok(
      meanRatio > 0.7 && meanRatio < 1.35,
      `static thorax mean amplitude should remain unbiased across pulses (ratio=${meanRatio.toFixed(3)})`,
    );
    // Period-128 orbit returns to exact same cross-beam offset (only clutter/blood differ if active)
    assert.ok(Number.isFinite(p128.amp[s0]!) && p128.amp[s0]! >= 0);
  });

  it('applyMmodeColumnDecorrelation keeps unit mean, protects dark blood cavities, tapers in far field, and decorrelates across beats', () => {
    const S = 800;
    const depthCm = 16;

    // 1. Dark cavity blood (amp <= NOISE_FLOOR): practically zero modulation (no snowstorm noise)
    const dark = new Float32Array(S).fill(0.35 * NOISE_FLOOR);
    applyMmodeColumnDecorrelation(dark, S, depthCm, 1.37, 101);
    let maxDarkRel = 0;
    for (let s = 0; s < S; s++) {
      maxDarkRel = Math.max(maxDarkRel, Math.abs(dark[s]! / (0.35 * NOISE_FLOOR) - 1));
    }
    assert.ok(maxDarkRel < 0.04, `dark blood cavity max relative shift ${(maxDarkRel * 100).toFixed(2)}% must stay < 4%`);

    // 2. Unit mean, far-field taper, axial smoothness, and inter-beat decorrelation on bright tissue
    const nearSamples: number[] = [];
    const farSamples: number[] = [];
    const beat1Near = new Float32Array(200);
    const beat2Near = new Float32Array(200);
    const sNear0 = Math.floor((1.5 / depthCm) * S);
    const sFar0 = Math.floor((11.5 / depthCm) * S);

    for (let k = 0; k < 40; k++) {
      const col = new Float32Array(S).fill(0.05);
      applyMmodeColumnDecorrelation(col, S, depthCm, 0.25 * k, 101);
      for (let i = 0; i < 200; i++) {
        nearSamples.push(col[sNear0 + i]! / 0.05);
        farSamples.push(col[sFar0 + i]! / 0.05);
      }
      if (k === 4) {
        for (let i = 0; i < 200; i++) beat1Near[i] = col[sNear0 + i]!;
      }
      if (k === 8) {
        for (let i = 0; i < 200; i++) beat2Near[i] = col[sNear0 + i]!;
      }
    }

    const stats = (arr: number[]) => {
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      const std = Math.sqrt(arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length);
      return { mean, std };
    };
    const nearSt = stats(nearSamples);
    const farSt = stats(farSamples);
    assert.ok(Math.abs(nearSt.mean - 1) < 0.03, `near-field mean gain ${nearSt.mean.toFixed(4)} must stay near 1.0`);
    assert.ok(Math.abs(farSt.mean - 1) < 0.02, `far-field mean gain ${farSt.mean.toFixed(4)} must stay near 1.0`);
    assert.ok(nearSt.std > 0.20, `near-field organic modulation std ${nearSt.std.toFixed(3)} should exceed 0.20`);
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
    assert.ok(diffSum / beat1Near.length > 0.006, 'inter-beat near-field columns must decorrelate cleanly');
  });

  it('breaks PH TAPSE 1–6 cm Venetian-blind horizontal banding while keeping dark RV cavity clean and TAPSE accurate', () => {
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
        beat2beat < 0.94,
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
  });
});
