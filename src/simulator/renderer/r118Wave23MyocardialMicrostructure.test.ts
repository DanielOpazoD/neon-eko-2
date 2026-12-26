import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { latticeNoise3, sceneLattice } from '@/core/noise';
import { hash3 } from '@/core/random';
import { LV_CUFF_CM, mvLateralness } from '../anatomy/basalMotion';
import { buildCaseModels, REST_PATIENT } from '../anatomy/caseModels';
import {
  LV_TWIST_APEX_RAD, LV_TWIST_BASE_RAD, LV_TWIST_REF_RADIAL_STRAIN,
} from '../anatomy/classify/leftVentricle';
import { classifyHeart, computeHeartPose, heartAnchors, type HeartPose } from '../anatomy/heartModel';
import { makeMyoFrame, transportMyoFrame, type MyoFrame } from '../anatomy/myoFrame';
import { makeSample, Structure } from '../anatomy/tissue';
import { cycleStateAt } from '../cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '../probe/pose';
import { canonicalControl, getViewTarget } from '../windows/viewTargets';
import {
  MYO_ANISO_FLOOR, MYO_DISORDER_FREQ, MYO_POWER_Q, myoFibreGain, myoPatch, myoScarGain,
} from './acoustic/acoustics';
import { myoLaminarNoise } from './acoustic/scatterers';
import { speckleClock, speckleResidual, speckleRho } from './acoustic/speckleTime';
import { GLSL_COMMON } from './gpu/glslCommon';
import { GLSL_HEART } from './gpu/glslHeart';
import { glslMirrors } from './gpu/shaderMirrors';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

type Axis = MyoFrame['f'];
const dot = (a: Axis, b: Axis) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const near = (a: number, b: number, epsilon = 1e-10) =>
  assert.ok(Math.abs(a - b) <= epsilon, a + ' vs ' + b);
function triad(f: Axis, s: Axis, n: Axis) {
  for (const v of [f, s, n]) near(dot(v, v), 1);
  near(dot(f, s), 0);
  near(dot(s, n), 0);
  near(dot(f, n), 0);
  near(dot([f[1]*s[2] - f[2]*s[1], f[2]*s[0] - f[0]*s[2], f[0]*s[1] - f[1]*s[0]], n), 1);
}
function corr(a: ArrayLike<number>, b: ArrayLike<number>) {
  let aa = 0, ab = 0, bb = 0, ma = 0, mb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!, y = b[i]!;
    aa += x*x; ab += x*y; bb += y*y; ma += x; mb += y;
  }
  return (ab - ma*mb/a.length) / Math.sqrt((aa - ma*ma/a.length) * (bb - mb*mb/a.length));
}

const normal = loadCaseById('normal-excellent-window');
const { heart, thorax, tables } = buildCaseModels(normal, REST_PATIENT);
const pose = (phase: number) => computeHeartPose(heart, cycleStateAt(tables, phase));
const latC = sceneLattice(2411, 2);
const latB = sceneLattice(2411, 1);

// Locate a material label through the *actual* classification, independently
// of the coordinate function under test. Only the normal case has one twist
// across the circumference. Bracket the mid-wall away from the RV insertions.
function tracked(p: HeartPose, az0: number, level: number, u: number) {
  const { mvCenter } = heartAnchors(heart);
  const b = p.basal!, length = heart.lv.lengthCm, zEd = level * length;
  const share = 1 - Math.max(0, zEd - LV_CUFF_CM) / (length - LV_CUFF_CM);
  const twistScale = Math.max(0, Math.min(1.5, (1 - p.radialScale) / LV_TWIST_REF_RADIAL_STRAIN));
  const q = makeSample();
  function sample(r: number) {
    // Advance the ED label independently of the inverse material map.
    // Twist depends on current shell height, and the lateral excursion
    // depends on the twisted position relative to the mitral centre.
    let z = zEd + share * b.lv;
    let x = 0, y = 0;
    for (let i = 0; i < 10; i++) {
      const h = (z - p.zAnn) / p.lengthNow;
      const az = az0 + twistScale * (LV_TWIST_BASE_RAD + (LV_TWIST_APEX_RAD - LV_TWIST_BASE_RAD) * h);
      x = r * Math.cos(az);
      y = r * Math.sin(az);
      const lat = mvLateralness(x, y, mvCenter.x, mvCenter.y);
      const next = zEd + share * (b.lv + b.delta * lat);
      if (Math.abs(next - z) < 1e-12) break;
      z = next;
    }
    classifyHeart(heart, p, x + p.swingX, y, z, q);
  }
  let lo = 0, hi = 0;
  for (let r = 0.1; r < 6; r += 0.05) {
    sample(r);
    if (q.segment > 0 && q.transmural < u) lo = r;
    if (q.segment > 0 && q.transmural >= u && lo > 0) { hi = r; break; }
  }
  if (!hi) return;
  for (let i = 0; i < 26; i++) {
    const r = (lo + hi) / 2;
    sample(r);
    if (q.segment <= 0) return;
    if (q.transmural < u) lo = r;
    else hi = r;
  }
  const w = q.myo!;
  // The legacy fastAtan2 changes branch at 45° during radial bisection.
  near(w.u, u, 1e-5);
  triad(w.f, w.s, w.n);
  triad(w.f0, w.s0, w.n0);
  return w;
}

describe('R118 · ventricular material microstructure', () => {
  it('rotates the helix through +60/0/−60° and transports a right-handed triad in TS and GLSL', () => {
    // Read each component from the actual shader, not a second implementation of F.
    const axes = ['f0', 's0', 'n0', 'f', 's', 'n'] as const;
    const probes = axes.map(axis => [
      '// src/simulator/anatomy/myoFrame.ts: transportMyoFrame',
      'vec3 probe_' + axis + '(float u, float ct, float st, float rc, float l, float shear) {',
      '  MyoFrame w;',
      '  transportMyoFrame(w, u, vec3(3.0, 0.0, -4.0), ct, st, rc, l, shear, 0.0, 0.0);',
      '  return w.' + axis + ';',
      '}',
    ].join('\n')).join('\n');
    const mirrors = glslMirrors([GLSL_COMMON, GLSL_HEART, probes]);
    const w = makeMyoFrame();
    for (const u of [0, 0.25, 0.5, 0.75, 1]) {
      for (const [theta, rc, l, shear] of [[0, 1, 1, 0], [0.16, 0.72, 0.82, 0.13]] as const) {
        const ct = Math.cos(theta), st = Math.sin(theta);
        transportMyoFrame(w, u, 3, 0, -4, ct, st, rc, l, shear);
        triad(w.f0, w.s0, w.n0);
        triad(w.f, w.s, w.n);
        near(Math.atan2(w.f0[2], w.f0[1]) * 180 / Math.PI, 60 - 120*u, 1e-6);
        const p = rc*w.f0[1] + shear*w.f0[2], q = l*w.f0[2];
        near(dot(w.f, [-st*p, ct*p, q]), Math.hypot(p, q));
        near(dot(w.n, [ct, st, 0]), 1);
        for (const axis of axes) {
          const mirror = mirrors.find(m => m.glslName === 'probe_' + axis);
          assert.ok(mirror?.glsl, mirror?.reason);
          const actual = mirror.glsl(u, ct, st, rc, l, shear) as number[];
          w[axis].forEach((v, i) => near(actual[i]!, v));
        }
      }
    }
  });

  it('keeps both ventricles orthonormal through the beat and the LV field fixed at matched wall labels', t => {
    const ed = pose(0), es = pose(0.43);
    const before: number[] = [], after: number[] = [];
    let drift = 0, samples = 0;
    for (const level of [0.1, 0.3, 0.5, 0.7, 0.9]) for (const u of [0.15, 0.5, 0.85]) {
      for (let i = 0; i < 48; i++) {
        const az = i * Math.PI / 24;
        const a = tracked(ed, az, level, u), b = tracked(es, az, level, u);
        if (!a || !b) continue;
        drift += 10 * Math.hypot(...a.m.map((x, j) => x - b.m[j]!));
        before.push(myoLaminarNoise(a.m, a.f0, a.s0, latC));
        after.push(myoLaminarNoise(b.m, b.f0, b.s0, latC));
        samples++;
      }
    }
    assert.ok(samples > 530);
    assert.ok(drift / samples < 0.001);
    assert.ok(corr(before, after) > 0.99999);
    t.diagnostic(samples + ' ED/ES pairs, mean drift (mm) ' + drift / samples + ', r=' + corr(before, after));
    const q = makeSample();
    for (const p of [ed, es]) {
      let rv = 0;
      for (let x = -6; x < 0; x += 0.08) for (let y = -3; y < 6; y += 0.08) {
        classifyHeart(heart, p, x, y, p.zAnn + 0.4 * p.lengthNow, q);
        if (q.structure !== Structure.RvWall || !q.myo || q.myo.u < 0) continue;
        triad(q.myo.f, q.myo.s, q.myo.n);
        triad(q.myo.f0, q.myo.s0, q.myo.n0);
        rv++;
      }
      assert.ok(rv > 100);
      classifyHeart(heart, p, 0, 0, p.zAnn + 0.4 * p.lengthNow, q);
      assert.equal(q.myo!.u, -1, 'a reused sample must lose its wall state in blood');
    }
  });

  it('measures ordered 1/e lengths in mm over differently rotated material frames', t => {
    const fields = Array.from({length: 1600}, (_, i) => {
      const w = makeMyoFrame();
      const az = i * 0.3254;
      transportMyoFrame(w, hash3(i, 1, 2, 3), Math.cos(az), Math.sin(az), 0, 1, 0, 1, 1, 0);
      const m: Axis = [hash3(i, 1, 1, 3)*10-5, hash3(i, 2, 1, 3)*10-5, hash3(i, 1, 1, 5)*10-5];
      return { ...w, m };
    });
    const base = fields.map(w => myoLaminarNoise(w.m, w.f0, w.s0, latC));
    function length(axis: 'f0' | 's0' | 'n0') {
      let prior = 1;
      for (let i = 1; i <= 45; i++) {
        const v = fields.map(w => myoLaminarNoise(w.m.map((x,j) => x + i * 0.01 * w[axis][j]!), w.f0, w.s0, latC));
        const c = corr(base, v);
        if (c <= 1/Math.E) return 0.1 * (i-1 + (prior - 1/Math.E)/(prior - c));
        prior = c;
      }
      return Infinity;
    }
    const f = length('f0'), s = length('s0'), n = length('n0');
    t.diagnostic('1/e (mm), fibre/sheet/normal ' + [f,s,n].map(x=>x.toFixed(3)).join('/'));
    assert.ok(f >= 2 && f <= 4 && s >= 0.8 && s <= 1.6 && n >= 0.3 && n <= 0.7);
    assert.ok(f > s && s > n);
    assert.ok(MYO_POWER_Q >= 1 && MYO_POWER_Q <= 3);
    const p0 = MYO_ANISO_FLOOR ** 2;
    for (const c of [0, 0.25, 0.5, 0.75, 1]) {
      near(myoFibreGain(c)**2, p0 + (1 - p0) * (1 - c*c)**MYO_POWER_Q);
      near(myoFibreGain(-c), myoFibreGain(c));
    }
  });

  it('uses physiological time at 24/30/60 Hz, closes a phase-only cine and freezes without history', t => {
    const at = (time: number, period?: number) => {
      const a: number[] = [];
      for (let seed = 1; seed <= 24; seed++) a.push(...speckleClock(time, seed, period));
      return a;
    };
    const origin = at(0);
    for (const fps of [24, 30, 60]) {
      const c = corr(origin, at(1 / fps));
      near(c, speckleRho(1 / fps), 0.015);
      t.diagnostic(fps + ' Hz residual r=' + c.toFixed(5));
    }
    assert.ok(corr(at(0.999, 1), at(0.001, 1)) > 0.98);
    assert.ok(corr(at(7.999), at(8.001)) > 0.98);
    const z = { re: 0, im: 0 };
    function sample(time: number) {
      speckleResidual(speckleClock(time, 2411), 3.2, -1.41, 0.68, 0, z);
      return { ...z };
    }
    const fixed = sample(0.5);
    for (const fps of [24, 30, 60]) {
      for (let i = 0; i < fps/2; i++) sample(i / fps);
      assert.deepEqual(sample((fps/2) / fps), fixed);
    }
    const renderer = new ProceduralSliceRenderer();
    const settings = { ...DEFAULT_ACQUISITION, persistence: 0 };
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
    const spec = polarSpecFor(settings, 'low');
    const state = createConsoleState(normal.seed);
    function acquire(bloodFrame: number, timeS: number, phase = 0.5) {
      const frame = allocPolarFrame(spec);
      const physics = scenePhysicsFor(normal, settings, { timeS, bloodFrame });
      renderer.render({ heart, thorax, heartPose: pose(phase), physics }, beam, spec, phase, frame);
      const pixels = new Uint8ClampedArray(frame.amplitude.length);
      state.frameIndex = bloodFrame;
      applyConsole(frame, settings, state, pixels);
      return { pixels, segment: frame.segment };
    }
    const first = acquire(12, 0.5);
    const next = acquire(15, 0.5);
    assert.deepEqual(next, first);
    assert.notDeepEqual(acquire(21, 0.7), first);
    assert.deepEqual(acquire(30, 0.5), first);
    // A live clock continues into the next beat. Keep only the overlapping
    // LV pixels, so static background and moving valve tips cannot bias r.
    const a = acquire(27, 0.999 * tables.rrS, 0.999);
    const b = acquire(28, 1.001 * tables.rrS, 0.001);
    const inWall = (_: number, i: number) => a.segment[i]! > 0 && b.segment[i]! > 0;
    const wallA = a.pixels.filter(inWall), wallB = b.pixels.filter(inWall);
    assert.ok(wallA.length > 100 && corr(wallA, wallB) > 0.98);
  });

  it('distinguishes laminae, trabeculae, disarray and the bright existing scar', t => {
    const f: Axis = [0,1,0], s: Axis = [0,0,1];
    const ib = 10 ** (loadCaseById('hocm-sam').anatomy.lv.myocardialBackscatterDb / 20);
    const scar = loadCaseById('inferior-rwma').anatomy.lv.scarBackscatterDb;
    // Compare matched points 1.5 mm apart along the material fibre, before
    // convolution with the imaging PSF. Disarray should lose its long runs.
    function along(u: number, wallIb: number) {
      const a: number[] = [], b: number[] = [];
      for (let i = 0; i < 1500; i++) {
        const x = hash3(i, 1, 3, 1) * 6, y = hash3(i, 2, 3, 1) * 6, z = hash3(i, 3, 3, 1) * 6;
        for (const offset of [0, 0.15]) {
          const m: Axis = [x, y + offset, z];
          const lamina = myoLaminarNoise(m, f, s, latC);
          const grain = latticeNoise3(x*MYO_DISORDER_FREQ, (y+offset)*MYO_DISORDER_FREQ, z*MYO_DISORDER_FREQ, latB);
          (offset ? b : a).push(myoPatch(lamina, grain, u, wallIb, 0));
        }
      }
      return corr(a,b);
    }
    const compact = along(0.5, 1), trab = along(0, 1), disarray = along(0.5, ib);
    assert.ok(compact > 0.5);
    assert.ok(trab < compact - 0.15);
    assert.ok(disarray < compact - 0.28);
    t.diagnostic('r at 1.5 mm, compact/trabecular/HCM ' + [compact, trab, disarray].map(x => x.toFixed(3)).join('/'));
    near(myoScarGain(scar, 0, 0.35), 1);
    assert.ok(myoScarGain(scar, 1, 0.35) > myoScarGain(scar, 1, 1));
    assert.ok(myoScarGain(scar, 1, 1) > 1.8);
  });
});
