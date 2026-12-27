import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartAnchors, classifyHeart } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { EFFUSION_CHEST_WALL_SHARE, skinNormal, skinZ } from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt, valveEventTimes } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SpectralRayCache } from '@/simulator/core/strip/spectralRayCache';
import {
  buildSpectralRowMap,
  paintSpectralStripColumn,
  renderSpectralStripRgba,
  SPECTRAL_BASELINE_ALPHA,
} from '@/simulator/core/strip/stripPainter';
import { createSpectralFrameTiming } from '@/simulator/doppler/dopplerPerf';
import { buildFlowParams, type FlowSample } from '@/simulator/doppler/flow-primitives/flowField';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { polarSpecFor, type Scene } from '@/simulator/renderer/types';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { GLSL_THORAX } from '@/simulator/renderer/gpu/glslThorax';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  DOPPLER_STEREO_CROSSFEED,
  DOPPLER_STEREO_PRIMARY,
  DopplerAudio,
  VALVE_CLICK_SNAP_HZ,
  VALVE_CLICK_THUMP_HZ,
} from './audio/dopplerAudio';
import {
  DEFAULT_SPECTRAL,
  displaySpectrum,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from './spectral/spectrum';
import { valveClickSignal } from './spectral/valveClicks';

describe('R51 · Spectral Doppler Visual & Audio Realism + Curved Parietal Pericardium Normal', () => {
  it('applies smooth clutterFilterPowerResponse to mirrorPower (zero hard step) and Welch 2-look Gamma display speckle', () => {
    const s = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0, wallFilterMps: 0.1 };
    const { vMin, vMax } = spectralRange(s);
    const span = vMax - vMin;

    // Strong unidirectional positive flow around +0.105 m/s so mirror leakage probes right across -wf (-0.10 m/s)
    const expected = new Float32Array(SPECTRAL_BINS);
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (v > 0.085 && v < 0.22) expected[b] = 1.0;
    }

    // 1) Mirror leakage must obey smooth clutterFilterPowerResponse: strictly attenuated in stopband (< 0.8*wf),
    //    and non-zero smoothly at -0.09 m/s (between -0.8*wf and -1.0*wf, where the old hard step was 0).
    const out = new Float32Array(SPECTRAL_BINS);
    displaySpectrum(expected, s, 42, 0, 0.1, out, 2.5, 0.7, false);
    const binAt = (vel: number) => Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((vMax - vel) / span) * SPECTRAL_BINS - 0.5)));
    const bStop = binAt(-0.04); // deep inside stopband (< 0.8 * 0.10)
    const bTrans = binAt(-0.094); // inside smooth transition [0.08, 0.10]
    const bPass = binAt(-0.14); // passband mirror
    assert.ok(
      out[bPass]! > out[bStop]! + 0.05,
      `Passband mirror (${out[bPass]!.toFixed(3)}) must exceed stopband (${out[bStop]!.toFixed(3)})`,
    );
    assert.ok(
      out[bTrans]! >= out[bStop]! && out[bTrans]! <= out[bPass]! + 0.02,
      `Transition mirror (${out[bTrans]!.toFixed(3)}) must rise smoothly between stopband (${out[bStop]!.toFixed(3)}) and passband (${out[bPass]!.toFixed(3)})`,
    );

    // 2) Welch 2-look Gamma display flow speckle: lower dB variance (fewer deep black pinholes) while preserving mean brightness
    const flatFlow = new Float32Array(SPECTRAL_BINS).fill(0.5);
    const samples: number[] = [];
    for (let col = 0; col < 40; col++) {
      const d = new Float32Array(SPECTRAL_BINS);
      displaySpectrum(flatFlow, { ...s, wallFilterMps: 0 }, 11, 0, col * 0.04, d, 2.5, 0.7, true);
      for (let b = 20; b < SPECTRAL_BINS - 20; b++) samples.push(d[b]!);
    }
    const mean = samples.reduce((a, b) => a + b, 0) / samples.length;
    const std = Math.sqrt(samples.reduce((a, x) => a + (x - mean) * (x - mean), 0) / samples.length);
    // 1-look exponential has std ~0.16 in 35 dB display units; 2-look Gamma tightens to ~0.105–0.135 with preserved mean
    assert.ok(std >= 0.06 && std <= 0.145, `Welch 2-look spectral display std=${std.toFixed(4)} expected in [0.06, 0.145]`);
    assert.ok(mean >= 0.65 && mean <= 0.95, `Welch 2-look spectral display mean=${mean.toFixed(4)} shifted unexpectedly`);
  });

  it('alpha-blends the hairline zero baseline cleanly and preserves bit-exact parity between incremental and full strip painters', () => {
    const W = 32;
    const H = 128;
    const sp = { ...DEFAULT_SPECTRAL, scaleMps: 1.0, baselineShiftMps: 0 };
    const { vMin, vMax } = spectralRange(sp);
    const yb = Math.round((vMax / (vMax - vMin)) * H);

    // Bright signal crossing baseline vs dark background at baseline
    const darkDisp = new Float32Array(W * SPECTRAL_BINS).fill(0);
    const brightDisp = new Float32Array(W * SPECTRAL_BINS).fill(1);
    const darkRgba = new Uint8ClampedArray(W * H * 4);
    const brightRgba = new Uint8ClampedArray(W * H * 4);
    renderSpectralStripRgba(darkRgba, W, H, 0, H, darkDisp, W, sp, 'neutral-gray');
    renderSpectralStripRgba(brightRgba, W, H, 0, H, brightDisp, W, sp, 'neutral-gray');

    const o = (yb * W + 8) * 4;
    // Dark background: hairline green baseline stays clearly visible
    assert.ok(darkRgba[o + 1]! > darkRgba[o]! + 30, `Baseline should stay distinctly green over black (${darkRgba[o]},${darkRgba[o + 1]},${darkRgba[o + 2]})`);
    // Bright signal: alpha-blended baseline lets signal shine through brighter than over black
    assert.ok(
      brightRgba[o]! > darkRgba[o]! + 80 && brightRgba[o + 1]! > darkRgba[o + 1]! + 80,
      `Bright signal must bleed through alpha-blended baseline (alpha=${SPECTRAL_BASELINE_ALPHA})`,
    );

    // Bit-exact incremental vs full painter parity on baseline row
    const map = buildSpectralRowMap(H);
    const inc = new Uint8ClampedArray(W * H * 4);
    for (let c = 0; c < W; c++) {
      paintSpectralStripColumn(c, inc, map, brightDisp, W, 0, yb, 'neutral-gray');
    }
    assert.deepEqual(inc, brightRgba);
  });

  it('integrates valve-click peaks across discrete sweep column intervals so 2 ms clicks never drop between columns', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, tables } = buildCaseModels(c, REST_PATIENT);
    const events = valveEventTimes(tables);
    const mvOpenS = events.mitral[0];
    const hp = computeHeartPose(heart, cycleStateAt(tables, mvOpenS / tables.rrS));
    const A = heartAnchors(heart);
    const pt = [A.mvCenter.x + hp.swingX, A.mvCenter.y, hp.zAnn];
    const ray = { x: 0, y: 0, z: -1 };

    // Offset by half a 25 mm/s column (4 ms): instant sampling falls sharply, while sub-column integration recovers peak
    const offT = mvOpenS + 0.004;
    const instant = valveClickSignal(heart, hp, tables, offT, pt, ray, undefined, 0);
    const integrated = valveClickSignal(heart, hp, tables, offT, pt, ray, undefined, 0.008);
    assert.ok(
      integrated.weight > instant.weight * 2.5 && integrated.weight > 0.85,
      `Sub-column click integration (${integrated.weight.toFixed(3)}) must recover click lost by point sample (${instant.weight.toFixed(3)})`,
    );
    // Far from valve events, both stay strictly 0
    const quiet = valveClickSignal(heart, hp, tables, mvOpenS + 0.12, pt, ray, undefined, 0.008);
    assert.equal(quiet.weight, 0);
  });

  it('keeps mitral opening and closing clicks at each valve’s open tips with the same 5 mm falloff', () => {
    for (const id of ['normal-excellent-window', 'hocm-sam']) {
      const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
      const { mvCenter } = heartAnchors(heart);
      for (const [event, t] of valveEventTimes(tables).mitral.entries()) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, t / tables.rrS));
        const { anterior, posterior } = hp.valves.mitral;
        const tipZ = hp.zAnn + Math.max(anterior.openProf[5]!, posterior.openProf[5]!);
        const at = (offsetCm: number) => valveClickSignal(
          heart, hp, tables, t, [mvCenter.x + hp.swingX, mvCenter.y, tipZ + offsetCm], { x: 0, y: 0, z: -1 },
        );
        const tip = at(0);
        assert.equal(tip.direction, event === 0 ? 1 : -1, id);
        assert.equal(tip.weight, 1, id);
        assert.ok(Math.abs(at(0.5).weight - 1 / Math.E) < 1e-9, id);
        assert.equal(at(1).weight, 0, id);
      }
    }
  });

  it('retains CW clickPoints in SpectralRayCache across within-bin phase skew and slower sweep / narrower viewport colDtS', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const events = valveEventTimes(tables);
    const rr = tables.rrS;
    const mvOpenS = events.mitral[0];
    const binWidthS = rr / 192;

    // Pick a CW bin right beside the mitral opening click where the far edge of the bin is beyond
    // 0.006 + 3.72*0.002 ≈ 13.44 ms from mvOpenS (so old 0.012 prefilter dropped clickPoints), while
    // the near edge of the SAME 1/192 bin at colDtS=0.012 still yields a strong click.
    const tNear = mvOpenS + 0.0102;
    const bin = Math.floor(((((tNear / rr) % 1) + 1) % 1) * 192) % 192;
    const phaseFar = (bin + 0.96) / 192;
    const phaseNear = (bin + 0.04) / 192;
    assert.equal(Math.floor(phaseFar * 192), bin);
    assert.equal(Math.floor(phaseNear * 192), bin);
    assert.ok((phaseFar - phaseNear) * rr > 0.8 * binWidthS);

    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const inp = {
      ...baseInput(),
      probe,
      modality: 'cw' as const,
      cursorThetaRad: 0.0,
      spectral: { ...spectralDefaultsFor('cw'), sweepSpeedMmPerS: 100 },
      display: { width: 800, height: 600 },
    };
    const beam = beamFrameFromPose(poseFromControl(thorax, probe));
    const spec = polarSpecFor(inp.settings, 'low');
    const cosT = Math.cos(inp.cursorThetaRad);
    const sinT = Math.sin(inp.cursorThetaRad);
    const rayDir = {
      x: beam.forward.x * cosT + beam.lateral.x * sinT,
      y: beam.forward.y * cosT + beam.lateral.y * sinT,
      z: beam.forward.z * cosT + beam.lateral.z * sinT,
    };
    const flow = buildFlowParams(c, heart, tables, thorax);
    const makeMoment = (phase: number) => {
      const cycle = cycleStateAt(tables, phase);
      const heartPose = computeHeartPose(heart, cycle);
      const scene: Scene = {
        heart,
        heartPose,
        thorax,
        physics: {
          frequencyMHz: inp.settings.frequencyMHz,
          harmonics: inp.settings.harmonics,
          clutterLevel: 0,
          windowAttenuation: 0,
          seed: c.seed,
        },
      };
      return { phase, beatIndex: 0, scene, tables, flow, tablesVersion: 1 };
    };
    const ctx = {
      caseDef: c,
      input: inp,
      modelVersion: 1,
      moment: (timeS: number) => makeMoment(timeS / rr),
    } as never;
    const emptyFlow = (): FlowSample => ({ vx: 0, vy: 0, vz: 0, dispersion: 0, kind: 0, speed: 0, active: false } as unknown as FlowSample);

    const cache = new SpectralRayCache();
    // 1) Cache miss at far edge of bin with fast 100 mm/s sweep (small colDtS = 0.002 s)
    cache.sampleColumn(
      beam,
      rayDir,
      spec,
      phaseFar,
      10,
      10,
      phaseFar * rr,
      makeMoment(phaseFar),
      ctx,
      emptyFlow(),
      makeSample(),
      createSpectralFrameTiming(),
      0.002,
    );
    // 2) Cache hit in the SAME 1/192 bin at near edge with slow sweep / narrow viewport (colDtS = 0.012 s)
    const cachedHit = cache.sampleColumn(
      beam,
      rayDir,
      spec,
      phaseNear,
      11,
      11,
      phaseNear * rr,
      makeMoment(phaseNear),
      ctx,
      emptyFlow(),
      makeSample(),
      createSpectralFrameTiming(),
      0.012,
    );
    // 3) Uncached cold reference at exact same phaseNear and colDtS = 0.012 s
    const freshCache = new SpectralRayCache();
    const uncachedRef = freshCache.sampleColumn(
      beam,
      rayDir,
      spec,
      phaseNear,
      11,
      11,
      phaseNear * rr,
      makeMoment(phaseNear),
      ctx,
      emptyFlow(),
      makeSample(),
      createSpectralFrameTiming(),
      0.012,
    );

    assert.ok(uncachedRef.clickWeight > 0.05, `Expected measurable reference CW click (got ${uncachedRef.clickWeight})`);
    assert.ok(
      Math.abs(cachedHit.clickWeight - uncachedRef.clickWeight) < 0.05 && cachedHit.clickWeight > 0.05,
      `Cached CW clickWeight (${cachedHit.clickWeight.toFixed(4)}) must match uncached (${uncachedRef.clickWeight.toFixed(4)}) across within-bin phase skew + colDtS change`,
    );
  });

  it('wires 20% stereo crossfeed and dual-band cardiac valve click filters (165 Hz thump + 920 Hz snap) in DopplerAudio', () => {
    const filters: { type: string; freq: number; q: number }[] = [];
    const gains: number[] = [];
    const mockParam = (init: number) => ({
      value: init,
      setTargetAtTime() {},
      setValueAtTime() {},
      cancelScheduledValues() {},
    });
    class MockAudioContext {
      sampleRate = 48000;
      currentTime = 0;
      state = 'running';
      destination = {};
      resume() {
        return Promise.resolve();
      }
      close() {
        return Promise.resolve();
      }
      createBuffer(_ch: number, len: number) {
        const arr = [new Float32Array(len), new Float32Array(len)];
        return { getChannelData: (i: number) => arr[i]! };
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
      createDynamicsCompressor() {
        return {
          threshold: mockParam(0),
          knee: mockParam(0),
          ratio: mockParam(0),
          attack: mockParam(0),
          release: mockParam(0),
          connect() {},
        };
      }
      createBiquadFilter() {
        const f = {
          type: 'lowpass',
          frequency: mockParam(350),
          Q: mockParam(1),
          connect() {},
        };
        filters.push({
          get type() {
            return f.type;
          },
          get freq() {
            return f.frequency.value;
          },
          get q() {
            return f.Q.value;
          },
        });
        return f;
      }
      createGain() {
        const g = { gain: mockParam(1), connect() {} };
        gains.push(0);
        const idx = gains.length - 1;
        return new Proxy(g, {
          get(target, prop) {
            if (prop === 'gain') {
              return new Proxy(target.gain, {
                set(pt, pp, val) {
                  if (pp === 'value') gains[idx] = val as number;
                  (pt as Record<string | symbol, unknown>)[pp] = val;
                  return true;
                },
              });
            }
            return (target as Record<string | symbol, unknown>)[prop];
          },
        });
      }
    }
    const prev = (globalThis as Record<string, unknown>).AudioContext;
    (globalThis as Record<string, unknown>).AudioContext = MockAudioContext;
    try {
      const audio = new DopplerAudio();
      audio.start();
      const thump = filters.find((f) => f.type === 'bandpass' && f.freq === VALVE_CLICK_THUMP_HZ);
      const snap = filters.find((f) => f.type === 'bandpass' && f.freq === VALVE_CLICK_SNAP_HZ);
      assert.ok(thump, `Expected ${VALVE_CLICK_THUMP_HZ} Hz valve-click thump filter`);
      assert.ok(snap, `Expected ${VALVE_CLICK_SNAP_HZ} Hz valve-click snap filter`);
      assert.ok(
        gains.filter((v) => Math.abs(v - DOPPLER_STEREO_CROSSFEED) < 1e-6).length === 2,
        'Expected 2 symmetric stereo crossfeed gains (toward->R, away->L)',
      );
      assert.ok(
        gains.filter((v) => Math.abs(v - DOPPLER_STEREO_PRIMARY) < 1e-6).length === 2,
        'Expected 2 symmetric stereo primary gains',
      );
      audio.stop();
    } finally {
      (globalThis as Record<string, unknown>).AudioContext = prev;
    }
  });

  it('assigns curved skinNormal to clipped anterior parietal pericardium in tamponade (CPU + GLSL parity)', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    const classify = sceneClassifier({ heart, heartPose: hp, thorax });
    const q = makeSample();
    const hf = heart.frame;
    const wallCap = thorax.chestWall * EFFUSION_CHEST_WALL_SHARE;

    // Probe lateral anterior chest points where native classifyHeart hits PericardialEffusion and sceneClassifier clips it into Parietal Pericardium
    let matched = 0;
    const rawQ = makeSample();
    for (let px = 2.0; px <= 7.0; px += 0.25) {
      for (let py = -6.0; py <= 1.0; py += 0.25) {
        const pz = skinZ(thorax, px, py) - (wallCap + 0.04);
        const hx = (px - hf.origin.x) * hf.ex.x + (py - hf.origin.y) * hf.ex.y + (pz - hf.origin.z) * hf.ex.z;
        const hy = (px - hf.origin.x) * hf.ey.x + (py - hf.origin.y) * hf.ey.y + (pz - hf.origin.z) * hf.ey.z;
        const hz = (px - hf.origin.x) * hf.ez.x + (py - hf.origin.y) * hf.ez.y + (pz - hf.origin.z) * hf.ez.z;
        if (!classifyHeart(heart, hp, hx, hy, hz, rawQ) || rawQ.structure !== Structure.PericardialEffusion) continue;
        const res = classify(px, py, pz, q);
        if (res === 2 && q.structure === Structure.Pericardium) {
          const sn = skinNormal(thorax, px, py);
          const ex = sn.x * hf.ex.x + sn.y * hf.ex.y + sn.z * hf.ex.z;
          const ey = sn.x * hf.ey.x + sn.y * hf.ey.y + sn.z * hf.ey.z;
          const ez = sn.x * hf.ez.x + sn.y * hf.ez.y + sn.z * hf.ez.z;
          const dot = q.nx * ex + q.ny * ey + q.nz * ez;
          assert.ok(dot > 0.9999, `Clipped anterior parietal pericardium normal must match curved skinNormal (dot=${dot})`);
          // Verify curvature actually differs from flat +z normal
          const flatDot = hf.ex.z * ex + hf.ey.z * ey + hf.ez.z * ez;
          if (flatDot < 0.995) matched++;
        }
      }
    }
    assert.ok(matched >= 1, 'Expected >=1 lateral clipped parietal pericardium sample with curved skinNormal in tamponade');
    assert.match(GLSL_THORAX, /vec3\s+skinNormal\s*\(/);
    assert.match(GLSL_PASS_A_MAIN, /skinNormal\s*\(\s*pT\.x,\s*pT\.y\s*\)/);
    assert.match(GLSL_PASS_A_SIDE_MAIN, /skinNormal\s*\(\s*pT\.x,\s*pT\.y\s*\)/);
  });
});
