import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { canonicalBeam, canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { GLSL_CONSOLE_FRAG, GLSL_LOG_FRAG } from './gpu/glslImage';
import { glslMirrors } from './gpu/shaderMirrors';
import {
  applyConsole, createConsoleState, fluidHighlight, mirrorEchoWeight, mirrorEnvelope, NO_ARTIFACTS,
} from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

import { sceneClassifier } from '../anatomy/sceneClassifier';
import { thoraxAtTime } from '../core/coreSceneBuilder';
import { mmodeLineSamples } from '../core/mmodeStrip';
import { beamFrameFromPose, poseFromControl } from '../probe/pose';
import {
  mineralAttenNp, pleuralCoda, pleuralMultiple, REVERB_DECAY, REVERB_GAIN,
} from './acoustic/acoustics';
import { pleuralIncidenceAt, pleuralRayWeight, refinePleuralRange } from './acoustic/pleuralBoundary';
import { GLSL_COMMON } from './gpu/glslCommon';
import { GLSL_PASS_B_MAIN, GLSL_PASS_P_MAIN, GLSL_PASS_R_MAIN } from './gpu/glslPasses';
import { GLSL_PLEURAL_RANGE } from './gpu/glslThorax';
import { beamMarch, beamWindowHalfLines } from './procedural/beamMarch';

test('25A · the same sub-cell crossing and 3D incidence in TS and GLSL, including an elevation slope', () => {
  // Substitute only the scene classifier. Run the actual shader's five bisections.
  const plane = `
    bool lungAt(vec3 p) { return p.z >= 2.013 + 0.5 * p.x - 0.75 * p.y; }
    // src/simulator/renderer/acoustic/pleuralBoundary.ts: pleuralIncidenceAt
    ${GLSL_PLEURAL_RANGE.slice(GLSL_PLEURAL_RANGE.indexOf('vec2 pleuralIntersection'))}`;
  const shader = glslMirrors([GLSL_COMMON, plane]).find(m => m.glslName === 'pleuralIntersection');
  assert.ok(shader?.glsl, shader?.reason);
  assert.match(GLSL_PASS_R_MAIN, /pleuralIntersection\(origin, dir/);
  const hit = (r: number, x = 0, y = 0) => r >= 2.013 + 0.5 * x - 0.75 * y;
  for (const dr of [0.02, 0.05, 0.08]) {
    const r = (Math.ceil(2.013 / dr - 0.5) + 0.5) * dr;
    const rp = refinePleuralRange(r, dr, hit);
    const cos = pleuralIncidenceAt(rp, hit);
    assert.ok(Math.abs(rp - 2.013) <= dr / 512);
    assert.ok(Math.abs(cos - 1 / Math.hypot(1, 0.5, 0.75)) < 0.01);
    const pair = shader.glsl([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], r, dr) as number[];
    assert.ok(Math.abs(pair[0]! - rp) < 1e-8 && Math.abs(pair[1]! - cos) < 1e-8);
  }
});

test('25A · PSF-weighted occlusion and complementary transmission on a truncated aperture', () => {
  const spec = { lines: 41, samples: 120, depthCm: 12, focusCm: 8, sectorRad: 0.6, elevationSamples: 1 };
  const { lines, samples } = spec;
  const n = samples * lines;
  const ti = new Uint8Array(n).fill(Tissue.Muscle);
  const tr = new Float32Array(n), share = new Float32Array(n);
  const start = 24;
  for (const li of [1, 4, 20, 21]) ti.fill(Tissue.Lung, li * samples + start, (li + 1) * samples);
  beamMarch(new Float32Array(n), new Float32Array(n), tr, ti, new Float32Array(n), spec, 1,
    new Float32Array(n + samples), 1, null, 0, share);
  const weight = glslMirrors([GLSL_COMMON]).find(m => m.tsName === 'pleuralRayWeight')?.glsl;
  assert.ok(weight);
  assert.match(GLSL_PASS_P_MAIN, /coveredWeight \/ totalWeight/);
  assert.match(GLSL_PASS_B_MAIN, /pleuralRayWeight\(float\(j\), float\(K\)\)/);
  for (const li of [0, 2, 19]) {
    const k = beamWindowHalfLines((start + 0.5) * 0.1, spec.focusCm, spec.sectorRad / lines);
    let covered = 0, total = 0, count = 0, size = 0;
    for (let q = Math.max(0, li - k); q <= Math.min(lines - 1, li + k); q++) {
      const w = weight(q - li, k) as number;
      assert.equal(w, pleuralRayWeight(q - li, k));
      total += w;
      size++;
      if (ti[q * samples + start] === Tissue.Lung) {
        covered += w;
        count++;
      }
    }
    const i = li * samples + start;
    assert.ok(Math.abs(covered / total - count / size) > 0.005);
    assert.equal(share[i - 1], 0);
    assert.ok(Math.abs(share[i]! - covered / total) < 1e-6);
    assert.ok(Math.abs(tr[i]! + share[i]! - 1) < 1e-6);
  }
});

test('25B · successive arrivals repeat tissue loss, not coupling, and leave a heterogeneous lung coda', () => {
  const mirrors = glslMirrors([GLSL_COMMON]);
  const multiple = mirrors.find(m => m.tsName === 'pleuralMultiple')?.glsl;
  const coda = mirrors.find(m => m.tsName === 'pleuralCoda')?.glsl;
  assert.ok(multiple && coda);
  for (const rp of [1.937, 2.152, 2.77]) {
    for (const path of [0.18, 0.54]) {
      assert.equal(pleuralMultiple(rp, rp, path, 1), 0);
      for (const n of [2, 3, 4, 5]) {
        const peak = path * pleuralMultiple(n * rp, rp, path, 1);
        const expected = REVERB_GAIN * (REVERB_GAIN * REVERB_DECAY) ** (n - 1) * path ** n;
        assert.ok(Math.abs(peak - expected) < 1e-10);
        assert.equal(peak, path * (multiple(n * rp, rp, path, 1) as number));
        assert.ok(peak > 20 * path * pleuralMultiple(n * rp + 0.25, rp, path, 1));
      }
    }
    const t = 0.5, r = rp + 2;
    const dark = t * pleuralCoda(r, rp, 0.05, 0.3, 3);
    const bright = t * pleuralCoda(r, rp, 0.05, 1, 3);
    assert.equal(bright, t * (coda(r, rp, 0.05, 1, 3) as number));
    assert.ok(bright > 3 * dark && dark > 0);
    // A 4 mm calcified slab attenuates a unit scatterer. It does not seed a lung coda.
    assert.ok(bright > 5 * t * Math.exp(-mineralAttenNp(0.4, 3)));
    assert.ok(pleuralMultiple(2 * rp, rp, t, 0.1) < pleuralMultiple(2 * rp, rp, t, 1));
  }
});

test('25B · the detected A2/A3 peaks follow respiration and a ±5 mm intercostal slide', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, { ...REST_PATIENT, respiration: 'free-breathing' });
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high'), frame = allocPolarFrame(spec);
  const renderer = new ProceduralSliceRenderer();
  const dr = spec.depthCm / spec.samples;
  const at = (time: number, mm: number) => {
    const scene = { heart, heartPose, thorax: thoraxAtTime(thorax, 'free-breathing', time), physics: scenePhysicsFor(c, acq) };
    const beam = beamFrameFromPose(poseFromControl(thorax, {
      u: 4 + mm / 10, v: 1.45, rotationDeg: 8, rockDeg: 0, tiltDeg: -40, pressure: 0.6,
    }));
    renderer.render(scene, beam, spec, 0, frame);
    const classify = sceneClassifier(scene), sample = makeSample();
    const pixels = new Uint8ClampedArray(frame.amplitude.length);
    applyConsole(frame, acq, createConsoleState(c.seed), pixels);
    // Track the curved interface independently, then register 31 receive lines on n·rp.
    const rays = Array.from({ length: 31 }, (_, j) => {
      const li = (spec.lines - 1) / 2 + j - 15;
      const theta = (j - 15) * spec.sectorRad / spec.lines;
      const axis = (key: 'x' | 'y' | 'z') => beam.forward[key] * Math.cos(theta) + beam.lateral[key] * Math.sin(theta);
      const base = li * spec.samples;
      let k = 0;
      while (k < spec.samples && frame.tissue[base + k] !== Tissue.Lung) {
        assert.notEqual(frame.tissue[base + k], Tissue.Bone);
        k++;
      }
      assert.ok(k * dr < 4);
      let hi = (k + 0.5) * dr, lo = hi - dr;
      for (let step = 0; step < 20; step++) {
        const r = (hi + lo) / 2;
        classify(beam.origin.x + r * axis('x'), beam.origin.y + r * axis('y'), beam.origin.z + r * axis('z'), sample);
        if (sample.tissue === Tissue.Lung) hi = r;
        else lo = r;
      }
      return { base, rp: (hi + lo) * 0.5 };
    });
    for (const n of [2, 3]) {
      const grey = (offset: number) => rays.reduce((sum, ray) => {
        const pos = (n * ray.rp + offset) / dr - 0.5;
        const i = Math.floor(pos), f = pos - i;
        return sum + (1 - f) * pixels[ray.base + i]! + f * pixels[ray.base + i + 1]!;
      }, 0) / rays.length;
      const curve = Array.from({ length: 51 }, (_, j) => grey((j - 25) / 100));
      const error = (curve.indexOf(Math.max(...curve)) - 25) / 100;
      const contrast = grey(0) - (grey(-0.45) + grey(0.45)) / 2;
      t.diagnostic(`t=${time} s, slide=${mm} mm, A${n} at ${(n * rays[15]!.rp + error).toFixed(2)} cm, Δgrey=${contrast.toFixed(1)}`);
      assert.ok(Math.abs(error) < dr * 0.6 && contrast > 20);
    }
    return rays[15]!.rp;
  };
  const expiration = at(0, 0);
  assert.ok(at(1.6, 0) < expiration - 0.1);
  assert.ok(at(0, -5) > expiration + 0.3);
  assert.ok(at(0, 5) < expiration - 0.1);
});

test('25A · preserves the beamformed pleural envelope on an AMM reslice and matches radial M at the A4C sector edge', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const pose = canonicalControl(getViewTarget('a4c'), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, pose), 1);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const scene = {
    heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
    physics: { ...scenePhysicsFor(c, acq), seed: 1 },
  };
  const renderer = new ProceduralSliceRenderer();
  const frame = allocPolarFrame(spec);
  renderer.render(scene, beam, spec, 0, frame);

  const theta = (0.5 / spec.lines - 0.5) * spec.sectorRad;
  const first = { xCm: 0, yCm: 0 };
  const last = { xCm: spec.depthCm * Math.sin(theta), yCm: spec.depthCm * Math.cos(theta) };
  const line = (samples: number) => allocPolarFrame({ ...spec, lines: 1, samples, elevationSamples: 1 });
  const amm = line(spec.samples);
  renderer.renderAnatomicalMmodeLine(scene, beam, spec, spec.samples, first, last, 0, frame,
    amm.amplitude, amm.structure, amm.transmission, amm.tissue);
  const n = mmodeLineSamples(spec.depthCm);
  const m = line(n), fallback = line(n);
  renderer.renderMmodeLine(scene, beam, spec, n, theta, 0, m.amplitude, m.structure, m.transmission, m.tissue);
  renderer.renderAnatomicalMmodeLine(scene, beam, spec, n, first, last, 0, null,
    fallback.amplitude, fallback.structure, fallback.transmission, fallback.tissue);

  // At coincident sample centres, a second PSF or re-estimated incidence would change these values.
  const check = (source: typeof frame, reslice: typeof frame) => {
    let count = 0, sum = 0, peak = 0;
    for (let i = 0; i < source.spec.samples; i++) {
      if (source.tissue[i] !== Tissue.Lung) continue;
      assert.equal(reslice.tissue[i], Tissue.Lung);
      const a = source.amplitude[i]!;
      assert.ok(Math.abs(a - reslice.amplitude[i]!) < 1e-8, `pleural envelope changed at bin ${i}`);
      sum += a;
      peak = Math.max(peak, a);
      count++;
    }
    assert.ok(count > 50 && peak > 1e-3);
    return { mean: sum / count, peak };
  };
  const b = check(frame, amm), radial = check(m, fallback);
  assert.ok(Math.abs(20 * Math.log10(radial.mean / b.mean)) < 3);
  assert.ok(Math.abs(20 * Math.log10(radial.peak / b.peak)) < 4);
});

test('25C · a single reflected path pays two extra round trips and receives only arrival TGC', () => {
  const shader = glslMirrors([GLSL_LOG_FRAG]).find(m => m.tsName === 'mirrorEnvelope')?.glsl;
  assert.ok(shader);
  const src = 72, k = 100, dst = 2 * k - src;
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, edgeEnhance: 0, sri: 0 };
  const frame = allocPolarFrame({ ...polarSpecFor(acq, 'high'), lines: 1, samples: 160 });
  frame.tissue.fill(Tissue.Fat);
  frame.amplitude[dst] = 0.002;
  frame.amplitude[src] = 0.12;
  frame.transmission[src] = 0.5;
  frame.transmission[k] = frame.amplitude[k] = 0.25;
  const read = (tgcDb = acq.tgcDb) => {
    const out = new Uint8ClampedArray(frame.spec.samples);
    applyConsole(frame, { ...acq, tgcDb }, createConsoleState(25), out, { ...NO_ARTIFACTS, mirror: 0.6 });
    return out[dst]!;
  };
  const primary = read();
  const direct = frame.amplitude[dst]!, source = frame.amplitude[src]!;
  const weight = mirrorEchoWeight((dst - k) * 0.1, 1, 0.25, 0, 0.6, 1);
  const expected = Math.hypot(direct, source * weight * (0.25 / 0.5) ** 2);
  for (const tissue of [Tissue.Fat, Tissue.Skin, Tissue.Lung, Tissue.None]) {
    const args = [direct, source, 0.5, 0.25, weight, tissue] as const;
    const echo = mirrorEnvelope(...args);
    assert.equal(shader(...args), echo);
    assert.ok(Math.abs(echo - (tissue === Tissue.Fat ? expected : direct)) < 1e-12);
  }
  // Inject exactly one predicted return without an interface and compare with the console.
  frame.amplitude[dst] = expected;
  const once = read();
  frame.amplitude[dst] = direct;
  frame.tissue[k] = Tissue.Pericardium;
  frame.structure[k] = Structure.Pericardium;
  assert.ok(once > primary + 10);
  assert.equal(read(), once);
  assert.equal(read([0, 0, 0, 12, 12, 0, 0, 0]), once);
  assert.equal(frame.amplitude[dst], direct);
  frame.structure[dst] = Structure.PericardialEffusion;
  assert.equal(read(), primary);
});

test('25C · a fluid path retains highlight contrast beyond the display white level', () => {
  const shader = glslMirrors([GLSL_CONSOLE_FRAG]).find(m => m.tsName === 'fluidHighlight')?.glsl;
  assert.ok(shader);
  let prev = -1;
  for (const input of [0, 0.5, 0.94, 0.95, 1, 1.05, 1.2]) {
    const output = fluidHighlight(input);
    assert.equal(output, shader(input));
    if (input <= 0.94) assert.equal(output, input);
    assert.ok(output > prev && output < 1);
    prev = output;
  }
});

test('25C · posterior enhancement, serous fluid, parietal and visceral sac gradients', t => {
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const { samples, lines, sectorRad, depthCm } = spec;
  const dr = depthCm / samples;
  const errors: number[] = [];
  const median = (a: number[]) => a.sort((x, y) => x - y)[Math.floor((a.length - 1) / 2)]!;
  function measure(view: string, phase: number, wet: boolean) {
    const c = loadCaseById(wet ? 'pericardial-effusion-tamponade' : 'normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const beam = canonicalBeam(getViewTarget(view), heart, thorax);
    const frame = allocPolarFrame(spec);
    const pixels = new Uint8ClampedArray(lines * samples);
    new ProceduralSliceRenderer().render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, acq) }, beam, spec, phase, frame);
    applyConsole(frame, acq, createConsoleState(c.seed), pixels);
    const hd = new Uint8ClampedArray(pixels.length);
    if (wet) applyConsole(frame, { ...acq, neuralRefiner: 1 }, createConsoleState(c.seed), hd);
    const s = makeSample(), q = makeSample();
    const dist = (x: number, y: number, z: number) =>
      classifyHeart(heart, hp, x, y, z, q) && q.tissue === Tissue.Pericardium ? q.sdf : NaN;
    const posterior: number[] = [], fluid: number[] = [];
    for (let li = 0; li < lines; li++) {
      const a = ((li + 0.5) / lines - 0.5) * sectorRad;
      let behind = false;
      for (let si = 0; si < samples; si++) {
        const i = li * samples + si, r = (si + 0.5) * dr;
        if (frame.tissue[i] === Tissue.Fluid) {
          fluid.push(pixels[i]!);
          if (r > 7) behind = true;
        }
        if (frame.tissue[i] !== Tissue.Pericardium || r <= 8) continue;
        if (!wet || behind) {
          posterior.push(pixels[i]!);
          if (wet) assert.ok(hd[i]! < 255, `saturated posterior return on ${view}, line ${li}, bin ${si}`);
        }
        const point = (k: 'x' | 'y' | 'z') => beam.origin[k] + r * (Math.cos(a) * beam.forward[k] + Math.sin(a) * beam.lateral[k]);
        const { x, y, z } = torsoToHeart(heart.frame, { x: point('x'), y: point('y'), z: point('z') });
        assert.ok(classifyHeart(heart, hp, x, y, z, s) && s.tissue === Tissue.Pericardium);
        const h = 0.001;
        const dx = dist(x + h, y, z) - dist(x - h, y, z);
        const dy = dist(x, y + h, z) - dist(x, y - h, z);
        const dz = dist(x, y, z + h) - dist(x, y, z - h);
        const mu = (s.nx * dx + s.ny * dy + s.nz * dz) / Math.hypot(dx, dy, dz);
        if (Number.isFinite(mu)) errors.push(Math.acos(Math.min(1, Math.max(-1, mu))) * 180 / Math.PI);
      }
    }
    assert.ok(posterior.length > 200 && Math.max(...posterior) < 255);
    return { peri: median(posterior), fluid: fluid.length ? median(fluid) : 0 };
  }
  const dry = measure('plax', 0, false), wet = measure('plax', 0, true);
  const sub = measure('subcostal-4c', 0.62, true);
  t.diagnostic(`PLAX p50 ${dry.peri} → ${wet.peri}, subcostal fluid ${sub.fluid}, median error ${median(errors).toFixed(3)}°`);
  assert.ok(wet.peri >= dry.peri + 20 && sub.fluid > 0 && sub.fluid <= 18);
  assert.ok(errors.length > 900 && median(errors) < 0.05 && errors[Math.floor(0.90 * errors.length)]! < 5);
});

test('25C · preserve parenchymal texture and the acoustic window to the arch', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const pixels = new Uint8ClampedArray(frame.amplitude.length);
  const renderer = new ProceduralSliceRenderer();
  for (const [view, phase] of [['subcostal-4c', 0.96], ['subcostal-ivc', 0.98], ['suprasternal-arch', 0.2]] as const) {
    const beam = canonicalBeam(getViewTarget(view), heart, thorax);
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    renderer.render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) }, beam, spec, phase, frame);
    applyConsole(frame, acq, createConsoleState(c.seed), pixels);
    const level = (st: Structure, ti: Tissue) => {
      const v = pixels.filter((_, i) => frame.structure[i] === st && frame.tissue[i] === ti).sort();
      assert.ok(v.length > 500 && v[Math.floor(0.9 * v.length)]! - v[Math.floor(0.1 * v.length)]! > 12, view);
      return v[Math.floor(v.length / 2)]!;
    };
    if (view === 'suprasternal-arch') {
      const fat = level(Structure.SuperiorMediastinum, Tissue.Fat);
      assert.ok(fat > level(Structure.AorticArch, Tissue.Blood) + 30);
      assert.ok(fat < level(Structure.AorticArch, Tissue.VesselWall) - 10);
    } else {
      const liver = level(Structure.Liver, Tissue.Liver);
      const dome = level(Structure.Diaphragm, Tissue.Fibrous);
      assert.ok(liver > 60 && liver < 150 && dome > 50 && dome < 150);
    }
  }
});

test('25A · reused ProceduralSliceRenderer M-mode pleural neighbor wall feedback stays history-independent', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const samples = 640;
  const beam = canonicalBeam(getViewTarget('plax')!, heart, thorax);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) };
  const angleFor = (li: number) => ((li + 0.5) / spec.lines - 0.5) * spec.sectorRad;
  const allocCol = () => ({
    amp: new Float32Array(samples),
    st: new Uint8Array(samples),
    tr: new Float32Array(samples),
    ti: new Uint8Array(samples),
  });

  // Warm a reused renderer across neighboring cursor positions first
  const reused = new ProceduralSliceRenderer();
  const scratch = allocCol();
  for (let li = 45; li <= 75; li++) {
    reused.renderMmodeLine(scene, beam, spec, samples, angleFor(li), 0, scratch.amp, scratch.st, scratch.tr, scratch.ti);
  }
  const colReused = allocCol();
  reused.renderMmodeLine(scene, beam, spec, samples, angleFor(60), 0, colReused.amp, colReused.st, colReused.tr, colReused.ti);

  // Compare bit-for-bit against a brand-new renderer at the exact same cursor
  const fresh = new ProceduralSliceRenderer();
  const colFresh = allocCol();
  fresh.renderMmodeLine(scene, beam, spec, samples, angleFor(60), 0, colFresh.amp, colFresh.st, colFresh.tr, colFresh.ti);

  let lungCount = 0;
  for (let i = 0; i < samples; i++) if (colFresh.ti[i] === Tissue.Lung) lungCount++;
  assert.ok(lungCount > 100, `expected lung coda samples at li=60, got ${lungCount}`);
  assert.deepEqual(colReused.amp, colFresh.amp);
  assert.deepEqual(colReused.tr, colFresh.tr);
  assert.deepEqual(colReused.ti, colFresh.ti);
});
