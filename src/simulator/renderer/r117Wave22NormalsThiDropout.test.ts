import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { sacSurface } from '@/simulator/anatomy/classify/pericardium';
import { setSurfaceNormal, Surface } from '@/simulator/anatomy/classify/surfaceGradient';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose, anchorsCached } from '@/simulator/anatomy/heartModel';
import { lvProfileG, lvProfileDG } from '@/simulator/anatomy/lvShape';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { skirtOffsetAt, tvInflowSdf } from '@/simulator/anatomy/valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { canonicalBeam, getViewTarget } from '@/simulator/windows/viewTargets';
import { bmodeEchoGain } from './acoustic/acousticOutput';
import {
  ATTEN_NP_PER_DB, HARMONIC_ATTEN_FACTOR, SOFT_TISSUE_ATTEN_DB, harmonicEchoGain, harmonicSource,
  harmonicStep, atrialDiffuseGain, laminarDiffuseGain, PERI_DIFFUSE_FLOOR, PERI_LAMINAR_GAIN,
  DIAPHRAGM_LAMINAR_GAIN, SPECULAR_TENT_NORM, wallInterfaceEcho, wallRoughnessCm,
} from './acoustic/acoustics';
import * as psf22 from './acoustic/psf';
import { wavenumberRadPerCm } from './acoustic/scatterers';
import { noiseLatticeTexels, uploadKernelTable } from './gpu/glHelpers';
import { GLSL_COMMON } from './gpu/glslCommon';
import { GLSL_HEART } from './gpu/glslHeart';
import {
  GLSL_PASS_B_MAIN, GLSL_PASS_C_MAIN, GLSL_PASS_D_MAIN, GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN,
} from './gpu/glslPasses';
import { packScene, PARAM_TEXELS, allocPacked, PARAM_OFFSET } from './gpu/paramLayout';
import { glslMirrors } from './gpu/shaderMirrors';
import { GLSL_REFINER_HEAD_FRAG, NEURAL_SCANNER_STYLES } from './postprocess/neuralRefiner';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { beamMarch } from './procedural/beamMarch';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { polarSpecFor, CALIBRATED_SPEC, allocPolarFrame, DEFAULT_ACQUISITION } from './types';

// Independent six-neighbour derivative of the *returned* signed distance, including
// both faces of each sheet. A neighbour in another tissue is a different SDF.
test('22A · pericardial normals follow the local distance in three canonical sectors', (t) => {
  for (const view of ['plax', 'psax-pm', 'subcostal-4c'] as const) {
    const tamponade = view === 'subcostal-4c';
    const { heart, thorax, tables } = buildCaseModels(
      loadCaseById(tamponade ? 'pericardial-effusion-tamponade' : 'normal-excellent-window'), REST_PATIENT,
    );
    const b = canonicalBeam(getViewTarget(view)!, heart, thorax);
    const s = makeSample(), neighbour = makeSample();
    const errors: number[] = [];
    for (const phase of [0, 0.33, 0.67]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const distance = (x: number, y: number, z: number) =>
        classifyHeart(heart, hp, x, y, z, neighbour) && neighbour.structure === Structure.Pericardium
          ? neighbour.sdf : NaN;
      for (let li = 0; li < 128; li++) {
        const a = ((li + 0.5) / 128 - 0.5) * Math.PI / 2;
        const u = Math.cos(a), v = Math.sin(a);
        for (let i = 0; i < 240; i++) {
          const r = 18 * (i + 0.5) / 240;
          const { x, y, z } = torsoToHeart(heart.frame, {
            x: b.origin.x + r * (u * b.forward.x + v * b.lateral.x),
            y: b.origin.y + r * (u * b.forward.y + v * b.lateral.y),
            z: b.origin.z + r * (u * b.forward.z + v * b.lateral.z),
          });
          if (!classifyHeart(heart, hp, x, y, z, s) || s.structure !== Structure.Pericardium) continue;
          assert.ok(Math.abs(Math.hypot(s.nx, s.ny, s.nz) - 1) < 1e-6);
          const h = 0.001;
          const dx = distance(x + h, y, z) - distance(x - h, y, z);
          const dy = distance(x, y + h, z) - distance(x, y - h, z);
          const dz = distance(x, y, z + h) - distance(x, y, z - h);
          const length = Math.hypot(dx, dy, dz);
          if (!(length > 1e-8)) continue;
          const mu = (s.nx * dx + s.ny * dy + s.nz * dz) / length;
          errors.push(Math.acos(Math.max(-1, Math.min(1, mu))) * 180 / Math.PI);
        }
      }
    }
    errors.sort((a, b) => a - b);
    const median = errors[Math.floor(0.5 * errors.length)]!;
    const p90 = errors[Math.floor(0.9 * errors.length)]!;
    t.diagnostic(`${view}, n=${errors.length}, median ${median.toFixed(3)}°, p90 ${p90.toFixed(3)}°`);
    assert.ok(errors[errors.length - 1]! < 90, 'the normal must face the positive SDF gradient');
    assert.ok(errors.length >= 300 && median < 5 && p90 < 12, view);
  }
});

test('22A · packed GLSL gradients of the swinging and stationary sacs agree with CPU', () => {
  const source = GLSL_HEART.replace(
    'vec3 atrialSacNormal(',
    '// src/simulator/anatomy/classify/surfaceGradient.ts: setSurfaceNormal\nvec3 atrialSacNormal(',
  );
  const fn = glslMirrors([GLSL_COMMON, source]).find(m => m.glslName === 'atrialSacNormal');
  assert.ok(fn?.bind, fn?.reason);
  const c = loadCaseById('pericardial-effusion-tamponade');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0.33));
  const settings = baseInput().settings;
  const beam = canonicalBeam(getViewTarget('subcostal-4c')!, heart, thorax);
  const data = new Float64Array(PARAM_TEXELS * 4);
  const physics = scenePhysicsFor(c, settings);
  packScene({ heart, thorax, heartPose: hp, physics }, beam,
    polarSpecFor(settings, 'low'), { data: data as unknown as Float32Array });
  const texels = noiseLatticeTexels(physics.seed);
  // Match the existing classifier parity harness for the historical CPU
  // profile table and tricuspid azimuth approximation.
  const tv = hp.valves.tv;
  const gradient = fn.bind({
    lvProfileG: t => lvProfileG(heart.lv.shape, t as number),
    lvProfileDG: t => lvProfileDG(heart.lv.shape, t as number),
    tvOffsetAt: p => skirtOffsetAt(tv, (p as number[])[0]!, (p as number[])[1]!, true),
    tvInflowSdf: p => tvInflowSdf((p as number[])[0]!, (p as number[])[1]!, (p as number[])[2]!, tv, hp.tvZ),
    P: i => data[i as number]!,
    uNoise: pos => {
      const [x, y, z] = pos as number[];
      const i = ((z! * 128 + y!) * 128 + x!) * 4;
      return [0, 1, 2, 3].map(k => texels[i + k]! / 255);
    },
  });
  const A = anchorsCached(heart), out = makeSample();
  for (const face of [Surface.Epicardium, -Surface.Ventricles, Surface.Parietal]) {
    for (const [x, y, z] of [[3, 0.3, 2.6], [-4.4, -2, 3], [2.3, -3.1, -2.3], [0.7, 0.2, 8.7]] as const) {
      setSurfaceNormal({ m: heart, hp, A, x, y, z, aaOuter: 99, out }, sacSurface, face);
      const gpu = gradient([x, y, z], face, 99, [0, 0, 1]) as number[];
      const error = Math.hypot(out.nx - gpu[0]!, out.ny - gpu[1]!, out.nz - gpu[2]!);
      assert.ok(error < 1e-6, `face ${face} at ${x},${y},${z}: Δn=${error}`);
    }
  }
});

// Imports to merge with r117. Also uses assert, test, Tissue, GLSL_COMMON,
// GLSL_PASS_B_MAIN, glslMirrors and DEFAULT_ACQUISITION from that file.
test('22B · exact two-frequency segment, continuous resonance and pressure scaling', () => {
  for (const a2 of [0.05, 0.199999999, 0.2, 0.200000001, 0.35]) {
    const x = a2 - 0.2;
    const integral = x === 0 ? 1 : Math.expm1(x) / x;
    const [h1, h2] = harmonicStep(0.8, 0.05, 0.1, a2, 0.2);
    assert.ok(Math.abs(h1 - 0.8 * Math.exp(-0.1)) < 1e-12);
    assert.ok(Math.abs(h2 - (0.05 + 0.2 * 0.8 ** 2 * integral) * Math.exp(-a2)) < 1e-12);
    const half = harmonicStep(0.8, 0.05, 0.05, a2 / 2, 0.1);
    const joined = harmonicStep(...half, 0.05, a2 / 2, 0.1);
    assert.ok(Math.abs(h2 - joined[1]) < 1e-12 && Math.abs(h1 - joined[0]) < 1e-12);
  }
  const low = { ...DEFAULT_ACQUISITION, powerDb: -6 };
  const drive = bmodeEchoGain({ ...low, harmonics: false });
  const nominal = harmonicStep(1, 0, 0.4, 0.8, 0.2);
  const reduced = harmonicStep(drive, 0, 0.4, 0.8, 0.2);
  assert.ok(Math.abs(reduced[1] - nominal[1] * bmodeEchoGain(low)) < 1e-12);
  assert.ok(Math.abs(20 * Math.log10(bmodeEchoGain(low)) + 12) < 1e-8);
});

test('22B · harmonic selection follows focus and absorption without changing the access map', (t) => {
  const samples = 440, depthCm = 22, dr = depthCm / samples, f = 2.5;
  const opt = ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * f;
  function phantom(thi: boolean, focusCm: number, attenuation = opt) {
    const spec = { lines: 1, samples, depthCm, focusCm, sectorRad: 0.2, elevationSamples: 1 };
    const re = new Float32Array(samples).fill(1), tr = new Float32Array(samples);
    const doppler = new Float32Array(samples);
    const fAtten = thi ? f * HARMONIC_ATTEN_FACTOR : f;
    const loss = new Float32Array(samples).fill(attenuation * fAtten / f * dr);
    beamMarch(re, new Float32Array(samples), tr, new Uint8Array(samples).fill(Tissue.Muscle),
      loss, spec, 1, new Float32Array(2 * samples), 1, null, 0, null, null, null, null,
      { fraction: new Float32Array(samples), doppler, frequencyMHz: f, fAtten },
      thi ? { frequencyMHz: f } : undefined);
    assert.deepEqual(doppler, tr);
    const gain = re.map((v, i) => v / tr[i]!);
    return { gain, peak: gain.indexOf(Math.max(...gain)) * dr, re };
  }
  const off = phantom(false, 9), on = phantom(true, 9);
  assert.ok(off.gain.every(g => g === 1));
  assert.equal(on.gain[0], 0);
  assert.ok(on.gain[10]! < on.gain[60]! && on.gain[60]! < Math.max(...on.gain));
  assert.ok(on.peak > 4 && on.peak < 12 && on.gain[400]! < Math.max(...on.gain));
  assert.ok(phantom(true, 5).peak < on.peak && phantom(true, 9, opt * 1.7).peak < on.peak);
  for (const depth of [0.5, 2, 5, 9, 12, 16, 20]) {
    const i = Math.round(depth / dr);
    const a1 = 0.5 * opt * depth;
    const [, h2] = harmonicStep(1, 0, a1, 2 * a1, harmonicSource(depth, 9, f));
    assert.ok(Math.abs(on.gain[i]! - harmonicEchoGain(Math.exp(-2 * HARMONIC_ATTEN_FACTOR * a1), depth, 9, f)) < 1e-6);
    t.diagnostic(`${depth} cm · H2 ${h2.toFixed(5)}, THI gain ${on.gain[i]!.toFixed(4)}, THI/F ${(on.re[i]! / off.re[i]!).toFixed(4)}`);
  }
});

test('22B · the shader mirrors the analytic step, focus integral and unit-drive receive fraction', () => {
  const mirrors = glslMirrors([GLSL_COMMON]);
  const step = mirrors.find(m => m.tsName === 'harmonicStep')?.glsl;
  const source = mirrors.find(m => m.tsName === 'harmonicSource')?.glsl;
  const gain = mirrors.find(m => m.tsName === 'harmonicEchoGain')?.glsl;
  assert.ok(step && source && gain);
  for (const a2 of [0.01, 0.199999999, 0.2, 0.200000001, 0.4]) {
    assert.deepEqual(step(0.7, 0.01, 0.1, a2, 0.06), harmonicStep(0.7, 0.01, 0.1, a2, 0.06));
  }
  for (const depth of [0, 0.5, 4, 9, 18]) {
    assert.equal(source(depth, 9, 2.5), harmonicSource(depth, 9, 2.5));
    assert.equal(gain(0.1, depth, 9, 2.5), harmonicEchoGain(0.1, depth, 9, 2.5));
  }
  assert.match(GLSL_PASS_B_MAIN, /harmonicEchoGain\(dL\.y, dL\.w \* dr, FOCUS,/);
});

test('22C · Gaussian cell integrals, diffuse power and WebGL2 table agree at three sampling pitches', () => {
  // Independent midpoint quadrature, not the normal CDF series used to build uPsf.
  function check(taps: Float32Array, fwhmCells: number) {
    const sigma = fwhmCells / Math.sqrt(8 * Math.log(2));
    const centre = taps.length >> 1;
    const area = Array.from(taps, (_, j) => {
      let mass = 0;
      for (let i = 0; i < 1024; i++) {
        const x = j - centre - 0.5 + (i + 0.5) / 1024;
        mass += Math.exp(-0.5 * (x / sigma) ** 2);
      }
      return mass;
    });
    const norm = Math.hypot(...area);
    assert.ok(Math.abs(Math.hypot(...taps) - 1) < 1e-6);
    taps.forEach((w, j) => assert.ok(Math.abs(w - area[j]! / norm) < 1e-6));
  }
  for (const samples of [160, 320, 448]) {
    const spec = { ...CALIBRATED_SPEC, samples };
    const k = psf22.buildPsfKernels(spec, 2.5, true, 0, null);
    const dr = spec.depthCm / samples;
    check(k.axial, psf22.axialFwhmMm(2.5, true) / (10 * dr));
    const { LATERAL_TAPS: stride, MAX_LATERAL_RADIUS: centre } = psf22;
    let data: Float32Array = new Float32Array();
    const gl = { bindTexture() {}, texImage2D(...args: unknown[]) {
      data = args[8] as Float32Array;
    } } as unknown as WebGL2RenderingContext;
    uploadKernelTable(gl, {} as WebGLTexture, k, spec);
    k.axial.forEach((w, j) => assert.equal(data[4 * (centre + j - k.axialRadius)], w));
    for (const si of [samples / 8, samples / 2, samples - 1]) {
      const c = si * stride + centre, radius = k.lateralRadius[si]!;
      const r = (si + 0.5) * dr;
      const pitch = 10 * r * spec.sectorRad / spec.lines;
      check(k.lateral.subarray(c - radius, c + radius + 1),
        psf22.lateralFwhmMm(r, spec.focusCm, 2.5, true) / pitch);
      for (let j = -radius; j <= radius; j++)
        assert.equal(data[4 * (c + stride + j)], k.lateral[c + j]);
      assert.equal(data[4 * (c + stride) + 2], k.speckleScale[si]);
      assert.equal(data[4 * (c + stride) + 3], k.coherentPeakScale);
    }
  }
  assert.match(GLSL_PASS_B_MAIN, /texelFetch\(uPsf,.*\)\.ba;/);
  assert.match(GLSL_PASS_A_MAIN, /if \(s\.tissue == T_VALVE\) outD\.z = s\.membraneCm > 0\.0 \? 1\.0 : 0\.0/);
  assert.match(GLSL_PASS_B_MAIN, /tid == T_VALVE && d\.z < 0\.5\) \|\| tid == T_CHORDAE\) specular \*= psfScale\.y/);
  assert.match(GLSL_PASS_B_MAIN, /sigma \*= psfScale\.x/);
  assert.match(GLSL_PASS_C_MAIN, /texelFetch\(uPsf, ivec2\(PSF_LATERAL_RADIUS \+ j, 0\), 0\)\.r/);
  assert.match(GLSL_PASS_D_MAIN, /texelFetch\(uPsf, ivec2\(PSF_LATERAL_RADIUS \+ i0, si \+ 1\), 0\)\.r/);
});

test('22C · a moving membrane preserves its area and centroid with unit mean peak', () => {
  const k = psf22.buildPsfKernels(CALIBRATED_SPEC, 2.5, true);
  const peaks: number[] = [];
  let reference = 0;
  for (let i = 0; i < 32; i++) {
    const u = i / 32;
    const re = new Float32Array(16), out = new Float32Array(16);
    re[7] = (1 - u) * k.coherentPeakScale!;
    re[8] = u * k.coherentPeakScale!;
    psf22.formEnvelopeLine(re, out.slice(), re.length, k, out, out.slice(), out.slice());
    const area = out.reduce((sum, w) => sum + w, 0);
    const position = out.reduce((sum, w, j) => sum + w * j, 0) / area;
    if (!i) reference = area;
    assert.ok(Math.abs(area / reference - 1) < 1e-6);
    assert.ok(Math.abs(position - (7 + u)) < 1e-6);
    peaks.push(Math.max(...out) / psf22.ENVELOPE_NORM);
  }
  assert.ok(Math.abs(peaks.reduce((a, b) => a + b, 0) / peaks.length - 1) < 1e-6);
  assert.ok(20 * Math.log10(Math.max(...peaks) / Math.min(...peaks)) < 3.3);
});

test('22D · rough sheets use receive k, a two-way lobe and finite diffuse power in both passes', () => {
  const mirrors = glslMirrors([GLSL_COMMON]);
  const mirror = (name: string) => {
    const fn = mirrors.find(m => m.tsName === name)?.glsl;
    assert.ok(fn, name);
    return fn;
  };
  const roughness = mirror('wallRoughnessCm'), coherent = mirror('wallInterfaceEcho');
  const laminar = mirror('laminarDiffuseGain'), atrial = mirror('atrialDiffuseGain');
  assert.equal(roughness(Tissue.Valve, Structure.RaWall), 0); // Eustachian valve
  assert.equal(wallRoughnessCm(Tissue.VesselWall, Structure.DescendingAorta),
    roughness(Tissue.VesselWall, Structure.DescendingAorta));
  for (const s of [Structure.LaWall, Structure.LaAppendage, Structure.RaWall, Structure.InteratrialSeptum, Structure.Pericardium, Structure.Diaphragm]) {
    const tissue = s === Structure.Pericardium ? Tissue.Pericardium :
      s === Structure.Diaphragm ? Tissue.Fibrous : Tissue.Myocardium;
    const label = s === Structure.LaAppendage ? Structure.LaWall : s;
    const h = wallRoughnessCm(tissue, label);
    assert.ok(h > 0 && h === roughness(tissue, label));
    const k = wavenumberRadPerCm(2.5, false);
    let last = -1;
    for (let j = 0; j <= 32; j++) {
      const mu = j / 32;
      const a = wallInterfaceEcho(0, mu, 0.05, k * h);
      const b = wallInterfaceEcho(0, -mu, 0.05, 2 * k * h);
      assert.equal(coherent(0, mu, 0.05, k * h), a);
      assert.equal(coherent(0, -mu, 0.05, 2 * k * h), b);
      const pattern = ((1 + Math.cos(2 * Math.acos(mu))) / 2) ** 3;
      assert.ok(Math.abs(a - SPECULAR_TENT_NORM * Math.exp(-2 * (k * h * mu) ** 2) * pattern) < 1e-12);
      assert.ok(j === 0 ? a === 0 && b === 0 : a > b);
      const projection = s === Structure.Diaphragm ? mu * mu : mu;
      const scale = s === Structure.Diaphragm ? DIAPHRAGM_LAMINAR_GAIN : PERI_LAMINAR_GAIN;
      const gain = tissue === Tissue.Myocardium ? atrialDiffuseGain(s, mu * mu) :
        laminarDiffuseGain(projection, PERI_DIFFUSE_FLOOR, scale);
      assert.equal(gain, tissue === Tissue.Myocardium ? atrial(s, mu * mu) :
        laminar(projection, PERI_DIFFUSE_FLOOR, scale));
      assert.ok(gain > 0 && gain > last, 'no grazing boost');
      last = gain;
    }
  }
  for (const pass of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
    for (const beam of ['nd', 'ndP', 'ndM']) assert.ok(pass.includes(`wallInterfaceEcho(absSdf, ${beam}, dr, kh)`));
  }
});

test('22D · canonical IAS contrast reverses with incidence across ED and ES', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const median = (a: number[]) => a.sort((x, y) => x - y)[Math.floor((a.length - 1) / 2)]!;
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
  for (const phase of [tables.timings.mvcS / tables.rrS, 0.36] as const) {
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) };
    const classify = sceneClassifier(scene);
    const acquire = (view: string) => {
      const beam = canonicalBeam(getViewTarget(view), heart, thorax);
      const frame = allocPolarFrame(spec);
      new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
      const u8 = new Uint8ClampedArray(frame.amplitude.length);
      applyConsole(frame, acq, createConsoleState(c.seed), u8);
      const packed = allocPacked();
      for (const harmonics of [false, true]) {
        packScene({ ...scene, physics: { ...scene.physics, harmonics } }, beam, spec, packed);
        assert.equal(packed.data[PARAM_OFFSET.RX_K_CM!], Math.fround(wavenumberRadPerCm(acq.frequencyMHz, harmonics)));
      }
      const septum: number[] = [], blood: number[] = [], angles: number[] = [];
      const normal: number[] = [], grazing: number[] = [];
      const s = makeSample();
      for (let i = 0; i < u8.length; i++) {
        const st = frame.structure[i]!, gray = u8[i]!;
        if (st === Structure.LaCavity || st === Structure.RaCavity) blood.push(gray);
        if (st === Structure.InteratrialSeptum) septum.push(gray);
        else if (frame.tissue[i] !== Tissue.Pericardium) continue;
        const angle = ((Math.floor(i / spec.samples) + 0.5) / spec.lines - 0.5) * spec.sectorRad;
        const r = (i % spec.samples + 0.5) * spec.depthCm / spec.samples;
        const dir = (['x', 'y', 'z'] as const).map(k =>
          beam.forward[k] * Math.cos(angle) + beam.lateral[k] * Math.sin(angle));
        const [dx, dy, dz] = dir as [number, number, number];
        const x = beam.origin.x + r * dx, y = beam.origin.y + r * dy, z = beam.origin.z + r * dz;
        const d = (x: number, y: number, z: number) =>
          classify(x, y, z, s) && s.structure === st ? s.sdf : NaN;
        const h = 0.001;
        const gx = d(x + h, y, z) - d(x - h, y, z), gy = d(x, y + h, z) - d(x, y - h, z);
        const gz = d(x, y, z + h) - d(x, y, z - h);
        const mu = Math.abs(dx * gx + dy * gy + dz * gz) / Math.hypot(gx, gy, gz);
        if (!Number.isFinite(mu)) continue;
        if (st === Structure.InteratrialSeptum) angles.push(mu);
        else if (mu > 0.75) normal.push(gray);
        else if (mu < 0.35) grazing.push(gray);
      }
      if (view === 'a4c' || view === 'plax') {
        const gap = mean(normal) - mean(grazing);
        t.diagnostic(`${view} φ=${phase} · pericardium μ>0.75 / μ<0.35: ${mean(normal).toFixed(1)} / ${mean(grazing).toFixed(1)}`);
        assert.ok(normal.length > 100 && grazing.length >= 15 && gap > (view === 'a4c' ? 45 : 30));
      }
      if (view === 'plax') return 0;
      assert.ok(angles.length > 80 && blood.length > 500);
      assert.ok(view === 'a4c' ? median(angles) < 0.25 : median(angles) > 0.45);
      t.diagnostic(`${view} φ=${phase} · IAS μ=${median(angles).toFixed(2)}, gray ${median(septum)} vs blood ${median(blood)}`);
      return median(septum) - median(blood);
    };
    if (!phase) acquire('plax');
    const apical = acquire('a4c'), subcostal = acquire('subcostal-4c');
    assert.ok(subcostal >= apical + 15 && subcostal > 85, `contrast: ${subcostal} vs ${apical}`);
  }
});

test('22D · EchoRealNet-GL v11 preserves native THI angular pericardial & IAS contrast without harmonicDetail across styles and valid=0..3', t => {
  assert.ok(
    !GLSL_REFINER_HEAD_FRAG.includes('harmonicDetail'),
    'v11 head shader must use native THI radiometry without legacy harmonicDetail',
  );
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const baseAcq = { ...DEFAULT_ACQUISITION, persistence: 0, harmonics: true, neuralRefiner: 1 };
  const spec = polarSpecFor(baseAcq, 'high');
  const renderer = new ProceduralSliceRenderer();
  const median = (a: number[]) => a.sort((x, y) => x - y)[Math.floor((a.length - 1) / 2)]!;
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;

  for (const style of NEURAL_SCANNER_STYLES) {
    const acq = { ...baseAcq, neuralStyle: style };
    for (const basePhase of [tables.timings.mvcS / tables.rrS, 0.36] as const) {
      const acquireSteady = (view: 'plax' | 'a4c' | 'subcostal-4c') => {
        const beam = canonicalBeam(getViewTarget(view), heart, thorax);
        const state = createConsoleState(c.seed);
        const frame = allocPolarFrame(spec);
        const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
        let lastScene = {
          heart,
          thorax,
          heartPose: computeHeartPose(heart, cycleStateAt(tables, basePhase)),
          physics: scenePhysicsFor(c, acq),
        };
        const measureMetrics = (scn: typeof lastScene) => {
          const classify = sceneClassifier(scn);
          const septum: number[] = [], blood: number[] = [], normal: number[] = [], grazing: number[] = [];
          const s = makeSample();
          for (let i = 0; i < u8.length; i++) {
            const st = frame.structure[i]!, gray = u8[i]!;
            if (st === Structure.LaCavity || st === Structure.RaCavity) blood.push(gray);
            if (st === Structure.InteratrialSeptum) septum.push(gray);
            else if (frame.tissue[i] !== Tissue.Pericardium) continue;
            const angle = ((Math.floor(i / spec.samples) + 0.5) / spec.lines - 0.5) * spec.sectorRad;
            const r = (i % spec.samples + 0.5) * spec.depthCm / spec.samples;
            const dx = beam.forward.x * Math.cos(angle) + beam.lateral.x * Math.sin(angle);
            const dy = beam.forward.y * Math.cos(angle) + beam.lateral.y * Math.sin(angle);
            const dz = beam.forward.z * Math.cos(angle) + beam.lateral.z * Math.sin(angle);
            const x = beam.origin.x + r * dx, y = beam.origin.y + r * dy, z = beam.origin.z + r * dz;
            const d = (px: number, py: number, pz: number) =>
              classify(px, py, pz, s) && s.structure === st ? s.sdf : NaN;
            const h = 0.001;
            const gx = d(x + h, y, z) - d(x - h, y, z);
            const gy = d(x, y + h, z) - d(x, y - h, z);
            const gz = d(x, y, z + h) - d(x, y, z - h);
            const mu = Math.abs(dx * gx + dy * gy + dz * gz) / Math.hypot(gx, gy, gz);
            if (!Number.isFinite(mu)) continue;
            if (st !== Structure.InteratrialSeptum) {
              if (mu > 0.75) normal.push(gray);
              else if (mu < 0.35) grazing.push(gray);
            }
          }
          return {
            iasContrast: septum.length && blood.length ? median(septum) - median(blood) : 0,
            periGap: normal.length > 50 && grazing.length >= 10 ? mean(normal) - mean(grazing) : 0,
          };
        };
        // Measure cold (valid=0) at the exact target basePhase, then steady (valid=3) ending at basePhase.
        const coldScene = {
          heart,
          thorax,
          heartPose: computeHeartPose(heart, cycleStateAt(tables, basePhase)),
          physics: scenePhysicsFor(c, acq),
        };
        renderer.render(coldScene, beam, spec, basePhase, frame);
        applyConsole(frame, acq, createConsoleState(c.seed), u8);
        const coldMetrics = measureMetrics(coldScene);

        // Step 4 consecutive frames ending at basePhase so valid progresses 0 -> 1 -> 2 -> 3
        for (let step = 3; step >= 0; step--) {
          const ph = (basePhase - step * 0.015 + 1) % 1;
          lastScene = {
            heart,
            thorax,
            heartPose: computeHeartPose(heart, cycleStateAt(tables, ph)),
            physics: scenePhysicsFor(c, acq),
          };
          renderer.render(lastScene, beam, spec, ph, frame);
          applyConsole(frame, acq, state, u8);
        }
        assert.equal(state.refinerHistory?.valid, 3);
        const steady = measureMetrics(lastScene);
        return { ...steady, coldIas: coldMetrics.iasContrast, coldPeriGap: coldMetrics.periGap };
      };
      if (basePhase < 0.2) {
        const plax = acquireSteady('plax');
        assert.ok(plax.periGap > 25 && plax.coldPeriGap > 25, `${style} PLAX periGap=${plax.periGap.toFixed(1)} cold=${plax.coldPeriGap.toFixed(1)}`);
      }
      const a4c = acquireSteady('a4c');
      const sub4c = acquireSteady('subcostal-4c');
      t.diagnostic(
        `${style} φ=${basePhase.toFixed(2)} · A4C periGap=${a4c.periGap.toFixed(1)} (cold ${a4c.coldPeriGap.toFixed(1)}) IAS=${a4c.iasContrast.toFixed(1)} (cold ${a4c.coldIas.toFixed(1)}) | Sub4C IAS=${sub4c.iasContrast.toFixed(1)} (cold ${sub4c.coldIas.toFixed(1)})`,
      );
      assert.ok(a4c.periGap > 35 && a4c.coldPeriGap > 35, `${style} φ=${basePhase} A4C periGap=${a4c.periGap.toFixed(1)} cold=${a4c.coldPeriGap.toFixed(1)}`);
      assert.ok(
        sub4c.iasContrast >= a4c.iasContrast + 15 &&
          sub4c.iasContrast > 75 &&
          sub4c.coldIas >= a4c.coldIas + 15 &&
          sub4c.coldIas > 75,
        `${style} φ=${basePhase} IAS contrast sub4c=${sub4c.iasContrast} (cold ${sub4c.coldIas}) vs a4c=${a4c.iasContrast} (cold ${a4c.coldIas})`,
      );
    }
  }
});
