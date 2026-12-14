import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { COLE_FORMATION, COLE_GPU } from '@/simulator/core/coleImage';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { GLSL_SCATTERERS } from '@/simulator/renderer/gpu/glslScatterers';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildColeKernels } from './colePsf';
import {
  effectiveBeamWidthBoost,
  effectiveSideLobeDb,
  LATERAL_TAPS,
  MAX_LATERAL_RADIUS,
  SIDE_LOBE_DB,
} from './psf';
import { scattererPhasor, STRONG_SCATTERER_FRACTION, wavenumberRadPerCm } from './scatterers';

// Homogeneous weak scatterers, one fixed material realisation, no motion or display processing.
const frequencyMHz = 2.5;
const waveNumber = wavenumberRadPerCm(frequencyMHz, false);
const sliceSigmaCm = 0.12;

function echo(u: number, v: number, w: number, rangeCm: number) {
  const out = { re: 0, im: 0 };
  scattererPhasor(u, v, w, 1, 0, rangeCm, 0.04, 0.06, sliceSigmaCm, waveNumber, 971, 0, out);
  return out;
}

test('a tracked material gate preserves IQ at rest and reverses phase after a quarter wavelength of range travel', () => {
  const initialRangeCm = 7;
  const quarterWaveCm = 1540 / (frequencyMHz * 1e6) * 100 / 4;
  const fixed = echo(7, -0.8, 0, initialRangeCm);
  assert.deepEqual(echo(7, -0.8, 0, initialRangeCm), fixed);
  const moved = echo(7, -0.8, 0, initialRangeCm + quarterWaveCm);
  const magnitude = Math.hypot(fixed.re, fixed.im);
  assert.ok(magnitude > 0);
  assert.ok(Math.hypot(moved.re + fixed.re, moved.im + fixed.im) / magnitude < 1e-9);
});

test('out-of-plane IQ coherence follows the overlap of the Gaussian elevation profiles', () => {
  // For independent weak scatterers, normalized E[z(0)*conj(z(d))] equals
  // the autocorrelation of the amplitude weighting: exp(-d² / (4 sigma²)).
  // The tolerance allows for a finite field and the truncation of the elevation beam.
  for (const sigmaOffset of [0.5, 1, 2, 4]) {
    let crossReal = 0;
    let crossImag = 0;
    let basePower = 0;
    let movedPower = 0;
    for (let row = 0; row < 32; row++) {
      for (let col = 0; col < 32; col++) {
        // Disjoint axial/lateral gates through the same stationary medium.
        const u = 5 + row * 0.16;
        const v = -3 + col * 0.22;
        const a = echo(u, v, 0, u);
        const b = echo(u, v, sigmaOffset * sliceSigmaCm, u);
        crossReal += a.re * b.re + a.im * b.im;
        crossImag += a.im * b.re - a.re * b.im;
        basePower += a.re ** 2 + a.im ** 2;
        movedPower += b.re ** 2 + b.im ** 2;
      }
    }
    const scale = Math.sqrt(basePower * movedPower);
    const expected = Math.exp(-(sigmaOffset ** 2) / 4);
    const error = Math.hypot(crossReal / scale - expected, crossImag / scale);
    assert.ok(error < 0.07, `elevation offset ${sigmaOffset}σ: coherence error ${error}`);
  }
});

test('scattererPhasor normalizes to weak-background power (matching GLSL) so COLE myocardium aligns with LATTICE while blood stays unchanged', () => {
  const outWeak = { re: 0, im: 0 };
  const outPar = { re: 0, im: 0 };
  const powersWeak: number[] = [];
  const powersPar: number[] = [];
  for (let row = 0; row < 24; row++) {
    for (let col = 0; col < 24; col++) {
      const u = 5 + row * 0.16;
      const v = -3 + col * 0.22;
      scattererPhasor(u, v, 0, 1, 0, u, 0.04, 0.06, sliceSigmaCm, waveNumber, 971, 0, outWeak);
      scattererPhasor(u, v, 0, 1, 0, u, 0.04, 0.06, sliceSigmaCm, waveNumber, 971, STRONG_SCATTERER_FRACTION, outPar);
      powersWeak.push(outWeak.re ** 2 + outWeak.im ** 2);
      powersPar.push(outPar.re ** 2 + outPar.im ** 2);
    }
  }
  powersWeak.sort((a, b) => a - b);
  powersPar.sort((a, b) => a - b);
  const medWeak = powersWeak[powersWeak.length >> 1]!;
  const medPar = powersPar[powersPar.length >> 1]!;
  // Median power of parenchyma stays at parity with weak background (not divided down by 1.966x)
  assert.ok(medPar >= medWeak * 0.9 && medPar <= medWeak * 1.4, `median power par=${medPar.toFixed(3)} vs weak=${medWeak.toFixed(3)}`);
  // GLSL_SCATTERERS must mirror the exact weak-background normalization (no uScatStrongGain in n)
  assert.doesNotMatch(GLSL_SCATTERERS, /uScatStrongGain\s*\*\s*uScatStrongGain/);

  // Rendered A4C: COLE myocardial median matches LATTICE (~90+) while blood median stays identical
  const c = loadCaseById('normal-excellent-window');
  const m = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(m.heart, cycleStateAt(m.tables, 0));
  const bm = beamFrameFromPose(poseFromControl(m.thorax, canonicalControl(getViewTarget('a4c'), m.heart, m.thorax)), 1);
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const r = new ProceduralSliceRenderer();
  const runMed = (form?: typeof COLE_FORMATION) => {
    const f = allocPolarFrame(spec);
    r.render(
      {
        heart: m.heart,
        heartPose: ed,
        thorax: m.thorax,
        physics: scenePhysicsFor(c, DEFAULT_ACQUISITION, { bloodFrame: 0 }),
        ...(form ? { imageFormation: form } : {}),
      },
      bm,
      spec,
      0,
      f,
    );
    const disp = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(f, { ...DEFAULT_ACQUISITION, persistence: 0 }, createConsoleState(c.seed), disp);
    const myo: number[] = [];
    const blood: number[] = [];
    for (let i = 0; i < f.tissue.length; i++) {
      if (f.tissue[i] === Tissue.Myocardium) myo.push(disp[i]!);
      else if (f.tissue[i] === Tissue.Blood) blood.push(disp[i]!);
    }
    myo.sort((a, b) => a - b);
    blood.sort((a, b) => a - b);
    return { myo: myo[myo.length >> 1]!, blood: blood[blood.length >> 1]! };
  };
  const lat = runMed();
  const cole = runMed(COLE_FORMATION);
  assert.ok(Math.abs(cole.myo - lat.myo) <= 4, `COLE myo=${cole.myo} should align with LATTICE myo=${lat.myo}`);
  assert.ok(Math.abs(cole.blood - lat.blood) <= 3, `COLE blood=${cole.blood} should match LATTICE blood=${lat.blood}`);
});

test('buildColeKernels propagates optional beamWidthBoost and sideLobeDb consistently on CPU and GPU', () => {
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
  const kDefault = buildColeKernels(spec, 2.5, true);
  const kZero = buildColeKernels(spec, 2.5, true, 0, SIDE_LOBE_DB);
  assert.equal(kZero, kDefault, 'default zero-artifact call shares exact cached kernel');

  const kBw = buildColeKernels(spec, 2.5, true, 0.8, SIDE_LOBE_DB);
  const kSl = buildColeKernels(spec, 2.5, true, 0, -15);
  assert.notEqual(kBw.key, kDefault.key, 'beamWidthBoost updates cache key');
  assert.notEqual(kSl.key, kDefault.key, 'sideLobeDb updates cache key');

  // Off-focus lateral kernel widens with beamWidthBoost while focus stays sharp
  const siOff = Math.round((14 / spec.depthCm) * spec.samples);
  const siFoc = Math.round((spec.focusCm / spec.depthCm) * spec.samples);
  const cOff = siOff * LATERAL_TAPS + MAX_LATERAL_RADIUS;
  const cFoc = siFoc * LATERAL_TAPS + MAX_LATERAL_RADIUS;
  assert.ok(
    kBw.lateral[cOff + 1]! / kBw.lateral[cOff]! > kDefault.lateral[cOff + 1]! / kDefault.lateral[cOff]! + 0.1,
    'beamWidthBoost must broaden off-focus lateral profile',
  );
  assert.ok(
    Math.abs(kBw.lateral[cFoc + 1]! - kDefault.lateral[cFoc + 1]!) < 1e-3,
    'focus depth stays unchanged under beamWidthBoost',
  );

  // Raised sideLobeDb increases off-axis side-lobe energy at the focus
  const lobeEnergy = (k: typeof kDefault) => {
    let e = 0;
    for (let j = 3; j <= k.lateralRadius[siFoc]!; j++) e += k.lateral[cFoc + j]! ** 2;
    return e;
  };
  assert.ok(lobeEnergy(kSl) > lobeEnergy(kDefault) * 5, 'sideLobeDb = -15 must visibly raise side-lobe energy');

  // CPU sliceRenderer.kernels and GPU COLE_GPU.kernels return the exact same kernel table with artifacts
  const c = loadCaseById('normal-excellent-window');
  const m = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(m.heart, cycleStateAt(m.tables, 0));
  const phys = { ...scenePhysicsFor(c, DEFAULT_ACQUISITION), beamWidth: 0.7, sideLobe: 0.8 };
  const cpuK = new ProceduralSliceRenderer().kernels(
    { heart: m.heart, heartPose: ed, thorax: m.thorax, physics: phys, imageFormation: COLE_FORMATION, scatterGpu: COLE_GPU },
    spec,
  );
  const bw = effectiveBeamWidthBoost(phys.beamWidth, phys.windowAttenuation, phys.harmonics);
  const lobes = effectiveSideLobeDb(phys.sideLobe, phys.windowAttenuation, phys.harmonics);
  const gpuK = COLE_GPU.kernels(spec, phys.frequencyMHz, phys.harmonics, bw, lobes);
  assert.equal(cpuK.key, gpuK.key, 'CPU and GPU COLE kernels must share identical cache key under artifacts');
  assert.deepEqual(cpuK.lateral, gpuK.lateral, 'CPU and GPU COLE lateral tables must match bit-for-bit');
});
