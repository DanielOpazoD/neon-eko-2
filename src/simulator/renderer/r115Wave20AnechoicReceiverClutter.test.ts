import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ACOUSTIC_GLSL_CONSTANTS, RECEIVER_CONSTANTS } from './acoustic/acoustics';
import { axialFwhmMm, buildNoiseKernels, sectorLineCos } from './acoustic/psf';
import { GLSL_LOG_FRAG } from './gpu/glslImage';
import { glslMirrors } from './gpu/shaderMirrors';
import {
  applyConsole, bmodeReceiverEnvelope, consoleCompensation, createConsoleState, NOISE_RMS, receiverNoise, receiverPulseOverlap,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type PolarFrame } from './types';

const settings = { ...DEFAULT_ACQUISITION, persistence: 0 };
const spec = polarSpecFor(settings, 'high');

function acquire(caseId: string, view: string, phase?: number, suppressSec = false) {
  const c = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  phase ??= tables.timings.mvcS / tables.rrS;
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const control = canonicalControl(getViewTarget(view), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const frame = allocPolarFrame(spec);
  const physics = scenePhysicsFor(c, settings);
  if (suppressSec) physics.secLa = physics.secLv = 0;
  new ProceduralSliceRenderer().render({ heart, heartPose, thorax, physics }, beam, spec, phase, frame);

  // Reuse the exact same speckle, electronics draw and masks across gain/TGC sweeps.
  function display(gainDb = settings.gainDb, tgcDb = settings.tgcDb) {
    const out = new Uint8ClampedArray(frame.amplitude.length);
    applyConsole(frame, { ...settings, gainDb, tgcDb }, createConsoleState(c.seed), out);
    return out;
  }
  return { frame, display, seed: c.seed };
}

// Measure receiver output before compression using the same noise draw as display().
// The selected intracardiac regions exclude the extracardiac mirror artifact.
function detectedPower(frame: PolarFrame, seed: number) {
  const { samples, lines, sectorRad } = frame.spec;
  const kernels = buildNoiseKernels(frame.spec, settings.frequencyMHz, settings.harmonics);
  const re = new Float32Array(lines * samples), im = new Float32Array(re.length);
  receiverNoise(kernels, lines, samples, 0, seed, re, im, re.slice(), im.slice(), sectorLineCos(lines, sectorRad));
  const comp = new Float64Array(samples), inv = new Float32Array(samples);
  consoleCompensation(settings, frame.spec, comp, inv);
  const overlap = receiverPulseOverlap(10 * spec.depthCm / samples, axialFwhmMm(settings.frequencyMHz, settings.harmonics));
  const power = frame.amplitude.map((v, i, a) => {
    const s = i % samples;
    const prev = s > 0 ? a[i - 1]! : v;
    const next = s + 1 < samples ? a[i + 1]! : v;
    return bmodeReceiverEnvelope(v, prev, next, re[i]!, im[i]!, inv[s]!, comp[s]!, overlap) ** 2;
  });
  return (labels: ArrayLike<number>, id: number) => {
    const values = power.filter((_, i) => labels[i] === id).sort();
    return values[Math.floor((values.length - 1) / 2)]!;
  };
}

// Entire polar regions including boundary cells. No erosion, brightness selection or display-space crop.
function region(labels: ArrayLike<number>, id: number, pixels: Uint8ClampedArray) {
  const hist = new Uint32Array(256);
  let n = 0, sumSq = 0;
  for (let i = 0; i < pixels.length; i++) {
    if (labels[i] !== id) continue;
    const v = pixels[i]!;
    hist[v]!++;
    sumSq += v * v;
    n++;
  }
  assert.ok(n > 500, 'undersampled region, n=' + n);
  function quantile(q: number) {
    let count = 0;
    for (let i = 0; i < hist.length; i++) {
      count += hist[i]!;
      if (count > q * (n - 1)) return i;
    }
    throw new Error('invalid quantile');
  }
  return { pdf: Array.from(hist, k => k / n), power: sumSq / n, p50: quantile(0.5), spread: quantile(0.9) - quantile(0.1) };
}

describe('R115 Wave 20 · pre-log receiver, anechoic blood and pericardial fluid', () => {
  it('matches the generated GLSL in the noise knee, at depth and throughout manual release', () => {
    for (const [key, value] of Object.entries(RECEIVER_CONSTANTS)) {
      assert.equal(ACOUSTIC_GLSL_CONSTANTS[key], value);
      const literal = GLSL_LOG_FRAG.split('#define ' + key + ' ')[1]?.split('\n')[0];
      assert.equal(Number(literal), value);
    }
    const mirrors = glslMirrors([GLSL_LOG_FRAG]);
    const support = mirrors.find(m => m.tsName === 'receiverPulseOverlap')?.glsl;
    assert.ok(support);
    const width = axialFwhmMm(2.5, true);
    assert.equal(receiverPulseOverlap(1, width), 0);
    assert.equal(receiverPulseOverlap(0.5, width), 1);
    for (let i = 1; i <= 120; i++) assert.equal(support(i / 100, width), receiverPulseOverlap(i / 100, width));
    const shader = mirrors.find(m => m.tsName === 'bmodeReceiverEnvelope')?.glsl;
    assert.ok(shader);
    const comp = new Float32Array(spec.samples), inv = new Float32Array(spec.samples);
    for (const gainDb of [-6, 0, 6, 12, 15, 20]) {
      consoleCompensation({ ...settings, gainDb }, spec, comp, inv);
      for (let i = 0; i < spec.samples; i++) {
        assert.ok(Math.abs(comp[i]! * inv[i]! - 10 ** (gainDb / 20)) < 2e-6);
        const a = NOISE_RMS * (i % 19) / 5;
        const args = [a, a / 2, 2 * a, NOISE_RMS * Math.sin(i), NOISE_RMS * Math.cos(i), inv[i]!, comp[i]!, (i % 11) / 10] as const;
        assert.equal(shader(...args), bmodeReceiverEnvelope(...args));
      }
    }
    // Identical I/Q at all depths. Isolate the downstream noise and compare weak/strong echo energy.
    const noise = (g: number) => bmodeReceiverEnvelope(0, 0, 0, NOISE_RMS, -NOISE_RMS, 1 / g, g, 1);
    assert.ok(noise(40) > noise(1) && noise(40) < 1.25 * noise(1));
    const power = (a: number) => bmodeReceiverEnvelope(a, a, a, 0, 0, 0.1, 10, 1) ** 2;
    assert.ok(power(NOISE_RMS) > power(0));
    assert.ok(power(20 * NOISE_RMS) / power(NOISE_RMS) > 20 ** 2);
  });

  // 3ed9d4a at −3 dB. Columns after the p50 target are baseline gCNR,
  // mean squared grey separation and median pre-log power separation (both in dB).
  for (const [view, phase, targets] of [
    ['plax', undefined, [[Structure.LvCavity, 22, 0.92256, 9.25, 25.92], [Structure.LaCavity, 22, 0.80433, 6.95, 24.46]]],
    ['a4c', undefined, [[Structure.LvCavity, 20, 0.88004, 7.11, 18.07], [Structure.LaCavity, 28, 0.64345, 3.79, 12.12]]],
    ['subcostal-4c', 0.62, [[Tissue.Fluid, 18, 0.54106, 5.30, 16.05]]],
  ] as const) {
    it(view + ' · improves gCNR and energy separation while retaining texture and gain response', () => {
      const effusion = view === 'subcostal-4c';
      const { frame, display, seed } = acquire(effusion ? 'pericardial-effusion-tamponade' : 'normal-excellent-window', view, phase);
      const pixels = display();
      const myo = region(frame.tissue, Tissue.Myocardium, pixels);
      const power = detectedPower(frame, seed);
      const myoPower = power(frame.tissue, Tissue.Myocardium);
      const sweep = [-6, 0, 6].map(db => display(db));
      for (const [id, limit, oldGCNR, oldDb, oldReceiverDb] of targets) {
        const labels = effusion ? frame.tissue : frame.structure;
        const roi = region(labels, id, pixels);
        const receiverDb = 10 * Math.log10(myoPower / power(labels, id));
        assert.ok(receiverDb > oldReceiverDb + 6, 'pre-log separation (dB)=' + receiverDb);
        const gCNR = 1 - roi.pdf.reduce((sum, p, i) => sum + Math.min(p, myo.pdf[i]!), 0);
        const db = 10 * Math.log10(myo.power / roi.power);
        assert.ok(gCNR > oldGCNR + 0.005, 'gCNR=' + gCNR);
        assert.ok(db > oldDb + 1, 'energy separation (dB)=' + db);
        assert.ok(roi.p50 <= limit && roi.pdf[0]! < 0.005 && roi.spread >= 10, 'p50=' + roi.p50);
        const m = sweep.map(out => region(labels, id, out).p50);
        assert.ok(m[1]! <= limit && m[1]! - m[0]! >= 8 && m[2]! - m[1]! >= 8, 'gain sweep ' + m);
      }
      if (view === 'a4c') {
        const deep = display(settings.gainDb, [0, 0, 0, 0, 0, 6, 6, 6]);
        for (const id of [Structure.LaCavity, Structure.RaCavity]) {
          const ref = region(frame.structure, id, pixels).p50;
          assert.ok(ref <= 28 && region(frame.structure, id, deep).p50 > ref + 5);
        }
        for (let li = 0; li < spec.lines; li++) {
          const start = li * spec.samples, end = start + Math.floor(spec.samples / 3);
          assert.deepEqual(deep.subarray(start, end), pixels.subarray(start, end));
        }
      }
    });
  }

  it('preserves spontaneous echo contrast over normal blood and matched SEC-off controls', () => {
    const normal = acquire('normal-excellent-window', 'a4c');
    const normalPixels = normal.display();
    for (const [caseId, id] of [
      ['mitral-stenosis-severe', Structure.LaCavity],
      ['hfref-severe-mr', Structure.LvCavity],
    ] as const) {
      const on = acquire(caseId, 'a4c'), off = acquire(caseId, 'a4c', undefined, true);
      assert.deepEqual(on.frame.structure, off.frame.structure);
      const sec = region(on.frame.structure, id, on.display());
      const matched = region(off.frame.structure, id, off.display());
      const ref = region(normal.frame.structure, id, normalPixels);
      assert.ok(sec.p50 >= Math.max(matched.p50, ref.p50) + 15, caseId + ' SEC=' + sec.p50);
      assert.ok(sec.spread > matched.spread);
    }
  });
});
