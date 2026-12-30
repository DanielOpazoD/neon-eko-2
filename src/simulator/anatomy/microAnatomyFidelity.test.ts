import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { fastAtan2 } from '@/core/noise';
import { CHORD_STRIDE } from './chordae';
import { CALCIUM_ATTEN_THRESHOLD } from '../renderer/acoustic/acoustics';
import { cordMaskPower } from '../renderer/procedural/sliceRenderer';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { ctx } from './classify/context';
import { classifyRightVentricle } from './classify/rightVentricle';
import { classifyHeart, computeHeartPose, heartAnchors } from './heartModel';
import { rvCrescent } from './rv';
import { makeSample, Structure, Tissue } from './tissue';
import { cycleStateAt } from '../cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '../probe/pose';
import { GLSL_COMMON } from '../renderer/gpu/glslCommon';
import { GLSL_HEART } from '../renderer/gpu/glslHeart';
import { GLSL_PASS_A_MAIN } from '../renderer/gpu/glslPasses';
import { packScene, PARAM_OFFSET, PARAM_TEXELS } from '../renderer/gpu/paramLayout';
import { glslMirrors, type GlslBindings, type GlslBlockRun } from '../renderer/gpu/shaderMirrors';
import { scenePhysicsFor } from '../renderer/scenePhysics';
import { DEFAULT_ACQUISITION, polarSpecFor } from '../renderer/types';
import { canonicalControl, getViewTarget } from '../windows/viewTargets';

const mirrors = glslMirrors([GLSL_COMMON, GLSL_HEART, GLSL_PASS_A_MAIN]);
const rvCases = ['normal-excellent-window', 'pulmonary-hypertension-rv'];

const models = new Map<string, ReturnType<typeof buildCaseModels>>();

// Use only the parameter texture and noise. Exercise the shader's own
// profile interpolation, tricuspid inlet, wall and muscle calculations.
// Match input precision, then require identical float32 outputs for each hit.
function fixture(id: string, phase: number, reference = false) {
  const c = loadCaseById(id);
  if (!models.has(id)) models.set(id, buildCaseModels(c, REST_PATIENT));
  const { heart: model, tables, thorax } = models.get(id)!;
  const heart = reference ? { ...model, _anchors: undefined, atrialVolumeReference: true } : model;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const A = heartAnchors(heart);
  const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('rv-focused'), heart, thorax)));
  const data = new Float64Array(PARAM_TEXELS * 4);
  packScene({ heart, thorax, heartPose: hp, physics }, beam, polarSpecFor(DEFAULT_ACQUISITION, 'high'),
    { data: data as unknown as Float32Array });
  const bindings: GlslBindings = {
    P: i => data[i as number]!,
    uNoise: coord => {
      const [x, y, z] = coord as number[];
      return [0, 0, 0, heart.wallNoise[(z! * 128 + y!) * 128 + x!]! / 255];
    },
  };
  const q = { ...ctx, m: heart, hp, A, rvSdf: new Float64Array(3), out: makeSample() };
  function at([x, y, z]: Point) {
    q.x = x; q.y = y; q.z = z; q.az = fastAtan2(y, x);
    if (!classifyRightVentricle(q)) return undefined;
    const { structure, tissue, sdf, nx, ny, nz, mx, my, mz } = q.out;
    const m = [mx, my, mz];
    const scatter = q.out.myo && q.out.myo.u >= 0 ? [...q.out.myo.m] : m;
    return { structure, tissue, sdf, n: [nx, ny, nz], m, scatter };
  }
  return { heart, hp, A, bindings, data, at };
}

type Frame = ReturnType<typeof fixture>;
type Point = [number, number, number];

// Forward map an off-centre fibre at known (station, transverse, axial).
// Each tilted section intersects the moving crescent at a different azimuth.
function bandPoint({ heart, hp, A }: Frame, u: number, t: number, h: number): Point {
  const bow = 4 * u * (1 - u);
  const fan = Math.max(0, A.tvR - 1.7) * (1.2 + 0.4 * u), w = 0.39 + 0.26 * u;
  const z = hp.zAnn + (heart.lv.lengthCm - hp.zAnn) * (0.64 + 0.07 * u + 0.022 * bow)
    + h * (0.195 + 0.025 * u - 0.024 * bow) / (1 + 0.75 * fan / w);
  const radii = new Float64Array(3);
  let x = -4, y = 0;
  for (let i = 0; i < 24; i++) {
    rvCrescent(heart, hp, A, x, y, z, fastAtan2(y, x), radii);
    const r = (1 - u) * radii[1]! + u * radii[2]!;
    y = -0.06 * (1 - u) + u * radii[2]! * Math.sin(A.rvPapAz) + fan + t * (w + fan);
    x = -Math.sqrt(r * r - y * y);
  }
  return [x, y, z];
}

function papPoint({ hp }: Frame, f: number, lateral: number, forward: number): Point {
  const p = hp.rvPap;
  const a = p[3]! - p[0]!, b = p[4]! - p[1]!, c = p[5]! - p[2]!;
  const l = Math.hypot(a, b, c), h = Math.hypot(b, c);
  const radius = (1 - f) * p[6]! + f * p[7]!;
  return [
    p[0]! + f * a + radius * forward * h / l,
    p[1]! + f * b - radius * (lateral * c / h + forward * a * b / (l * h)),
    p[2]! + f * c + radius * (lateral * b / h - forward * a * c / (l * h)),
  ];
}

const difference = (a: number[], b: number[]) => a.map((v, i) => v - b[i]!);
const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i]!, 0);

// A numerical oracle only in tests. Probe the whole classifier, including
// the dependence of the two moving radial faces on azimuth and height.
function checkGradient(frame: Frame, point: Point, n: number[]) {
  assert.ok(Math.abs(Math.hypot(...n) - 1) < 1e-12);
  const g = point.map((v, i) => {
    const p: Point = [...point];
    p[i] = v + 1e-6;
    const plus = frame.at(p)!.sdf;
    p[i] = v - 1e-6;
    return plus - frame.at(p)!.sdf;
  });
  assert.ok(dot(n, g) / Math.hypot(...g) > 1 - 1e-9, `gradient mismatch at ${point}`);
}

test('Bowed elliptical band follows moving wall radii and retains each ED material station', () => {
  for (const id of rvCases) {
    const ed = fixture(id, 0);
    const first = (u: number) => ed.at(bandPoint(ed, u, 0.23, -0.42))!;
    for (const phase of [0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.84, 0.96]) {
      const f = fixture(id, phase);
      const fibre = (u: number) => bandPoint(f, u, 0.23, -0.42);
      for (const u of [0.25, 0.5, 0.75]) {
        const p = fibre(u), s = f.at(p)!;
        assert.equal(s.structure, Structure.ModeratorBand, `${id} ${phase} ${u}`);
        assert.ok(Math.hypot(...difference(s.m, first(u).m)) < 1e-9);
        // A tangent on the tapered surface follows the same normalized
        // section offsets. The centreline tangent alone omits the taper.
        const tangent = difference(fibre(u + 1e-6), fibre(u - 1e-6));
        assert.ok(Math.abs(dot(s.n, tangent)) / Math.hypot(...tangent) < 1e-5);
        checkGradient(f, p, s.n);
      }
      const opposite = f.at(bandPoint(f, 0.5, -0.23, 0.42))!;
      assert.equal(opposite.structure, Structure.ModeratorBand);
      assert.ok(dot(opposite.n, f.at(fibre(0.5))!.n) < -0.9);
      for (const h of [0.999, 1.001]) {
        const s = f.at(bandPoint(f, 0.5, 0, h))!;
        assert.equal(s.tissue, h < 1 ? Tissue.Myocardium : Tissue.Blood);
      }
    }
  }
});

test('Papillary normal includes taper along the moving axis and the tip cap, with ED-locked sections', () => {
  for (const id of rvCases) {
    const ed = fixture(id, 0);
    for (const phase of [0, 0.18, 0.36, 0.48, 0.62, 0.83, 0.98]) {
      const f = fixture(id, phase), p = f.hp.rvPap;
      const axis = [p[3]! - p[0]!, p[4]! - p[1]!, p[5]! - p[2]!];
      for (const u of [0.5, 0.65, 0.8, 0.95]) {
        const point = papPoint(f, u, 0.38, 0.47);
        const s = f.at(point)!, rest = ed.at(papPoint(ed, u, 0.38, 0.47))!;
        assert.equal(s.structure, Structure.RvPapillary);
        assert.ok(Math.abs(s.n[2]!) > 1e-3);
        assert.ok(Math.abs(dot(axis, s.n) - (p[6]! - p[7]!)) < 1e-10);
        assert.ok(Math.hypot(...difference(s.m, rest.m)) < 1e-9);
        checkGradient(f, point, s.n);
      }
      const cap: Point = [p[3]! + 0.06 * axis[0]!, p[4]! + 0.06 * axis[1]!, p[5]! + 0.06 * axis[2]!];
      const s = f.at(cap)!;
      assert.equal(s.structure, Structure.RvPapillary);
      checkGradient(f, cap, s.n);
      assert.ok(dot(axis, s.n) / Math.hypot(...axis) > 0.999999);
    }
  }
});

test('Septal, anterior and papillary root insertions have no internal echo or material seam', () => {
  for (const phase of [0, 0.36]) {
    const f = fixture(rvCases[0]!, phase);
    // Approach each junction from the wall and the free muscle separately.
    function join(path: (u: number) => Point, wall: number, span: number, label: Structure) {
      const at = (u: number) => f.at(path(u))!;
      assert.equal(at(wall).structure, Structure.RvWall);
      assert.equal(at(span).structure, label);
      for (let i = 0; i < 28; i++) {
        const mid = 0.5 * (wall + span);
        const s = at(mid);
        assert.equal(s.tissue, Tissue.Myocardium);
        if (s.structure === label) span = mid;
        else wall = mid;
      }
      const a = at(wall), b = at(span);
      assert.ok(a.sdf < -0.02 && Math.abs(a.sdf - b.sdf) < 1e-6);
      assert.ok(Math.hypot(...difference(a.n, b.n)) < 1e-5);
      assert.ok(Math.hypot(...difference(a.m, b.m)) < 1e-6);
      assert.ok(Math.hypot(...difference(a.scatter, b.m)) < 1e-6);
    }
    const band = (u: number) => bandPoint(f, u, 0.09, 0.83);
    join(band, 0.01, 0.5, Structure.ModeratorBand);
    join(band, 0.99, 0.5, Structure.ModeratorBand);
    join(u => papPoint(f, u, 0.38, 0.47), 0.1, 0.65, Structure.RvPapillary);

    // The dilated PH fan meets bare septum at u=0, with no intervening ridge.
    const ph = fixture(rvCases[1]!, phase);
    const [x, y, z] = bandPoint(ph, 0, 0.09, 0.83);
    const inside = ph.at([x - 1e-7, y, z])!, outside = ph.at([x + 1e-7, y, z])!;
    assert.equal(inside.structure, Structure.ModeratorBand);
    assert.equal(outside.structure, Structure.RvWall);
    assert.ok(Math.hypot(...difference(inside.n, outside.n)) < 1e-5);
    assert.ok(Math.hypot(...difference(inside.m, outside.scatter)) < 1e-5);
  }
});

test('Packed GLSL RV block agrees at float32 precision over dense normal and PH clouds', t => {
  const block = mirrors.find(v => v.kind === 'block' && v.tsName === 'classifyRightVentricle');
  assert.ok(block?.bindBlock, block?.reason);
  for (const id of rvCases) for (const phase of [0, 0.36]) {
    const f = fixture(id, phase), root = f.hp.rvPap;
    const run: (input: Record<string, unknown>) => GlslBlockRun = block.bindBlock(f.bindings);
    let band = 0, pap = 0, points = 0;
    for (let i = -10; i <= 20; i++) for (let j = -12; j <= 12; j++) for (let k = -20; k <= 5; k++) {
      const x = root[0]! + 0.1 * i, y = root[1]! + 0.1 * j, z = root[2]! + 0.1 * k;
      const s = f.at([x, y, z]);
      // Start with the native azimuth passed by the preceding shader block.
      const result = run({ x, y, z, p: [x, y, z], az: Math.atan2(y, x), s: { myo: {} } });
      points++;
      assert.equal(result.returned === true, !!s);
      if (!s) continue;
      const g = result.values.s as { structure: number; tissue: number; sdf: number; n: number[]; m: number[] };
      assert.equal(g.structure, s.structure);
      assert.equal(g.tissue, s.tissue);
      if (s.structure === Structure.ModeratorBand) band++;
      else if (s.structure === Structure.RvPapillary) pap++;
      else continue;
      const expected = [s.sdf, ...s.n, ...s.m];
      assert.ok(expected.every(Number.isFinite));
      assert.deepEqual(Float32Array.from([g.sdf, ...g.n, ...g.m]), Float32Array.from(expected));
    }
    assert.ok(band > 150 && pap > 150);
    t.diagnostic(`${id} at ${phase}: ${points} points, ${band} band and ${pap} papillary hits`);
  }
});

test('Registered RV keeps the original capsule, conical samples and world coordinates', () => {
  for (const phase of [0, 0.36]) {
    const f = fixture(rvCases[1]!, phase, true), p = f.hp.rvPap;
    assert.equal(f.data[PARAM_OFFSET.FINE_ANATOMY!], 0);
    let band = 0, pap = 0;
    for (let i = 0; i < 25; i++) for (let j = -10; j <= 10; j++) for (let k = -20; k <= 4; k++) {
      const x = p[0]! + i / 10, y = p[1]! + j / 10, z = p[2]! + k / 10;
      const s = f.at([x, y, z]);
      if (s?.structure === Structure.ModeratorBand) {
        assert.deepEqual(s.n, [0, 0, 1]);
        band++;
      } else if (s?.structure === Structure.RvPapillary) {
        const r = Math.sqrt(x * x + y * y);
        assert.deepEqual(s.n, [x / r, y / r, 0]);
        pap++;
      } else continue;
      assert.deepEqual(s.m, [x, y, z]);
    }
    assert.ok(band > 0 && pap > 0);
  }
});

test('Mitral chordae alone gain echo pressure and unresolved power, including the last mask bit', () => {
  for (const [id, reference, active] of [
    ['mitral-stenosis-severe', false, true],
    ['aortic-stenosis-severe', false, true], // mitral calcium without rheumatic fusion
    ['normal-excellent-window', false, false],
    ['mitral-stenosis-severe', true, false],
  ] as const) {
    const { heart, hp, bindings, data } = fixture(id, 0.62, reference);
    const { chordae: ch, mitralChordBoost: boost } = hp.valves;
    const control = { ...hp, valves: { ...hp.valves, mitralChordBoost: 0 } };
    assert.equal(ch.length / CHORD_STRIDE, reference ? 19 : 32);
    assert.equal(data[PARAM_OFFSET.MV_CHORD_BOOST!], boost);
    assert.ok(active ? boost > 0 && boost < CALCIUM_ATTEN_THRESHOLD : boost === 0);
    // Locate the tricuspid stem and daughters by anatomy, independently
    // of the index predicate in the classifier.
    const at = (i: number, end = 0) => ch.subarray(i * CHORD_STRIDE + end, i * CHORD_STRIDE + end + 3);
    assert.deepEqual(at(16), hp.rvPap.subarray(3, 6));
    for (const i of [17, 18]) assert.deepEqual(at(i), at(16, 3));

    const root = mirrors.find(m => m.tsName === 'rootCoordinates')!.bindBlock!(bindings);
    const valves = mirrors.find(m => m.tsName === 'classifyValves')!.bindBlock!(bindings);
    const glPower = mirrors.find(m => m.tsName === 'cordMaskPower')!.bind!(bindings);
    let mitralHits = 0, tricuspidHits = 0, partialBlood = 0;
    for (let i = 0; i < ch.length / CHORD_STRIDE; i++) {
      const tv = i === 16 || i === 17 || i === 18;
      const extra = tv ? 0 : boost;
      const a = at(i), b = at(i, 3);
      const dx = b[0]! - a[0]!, dy = b[1]! - a[1]!, dz = b[2]! - a[2]!;
      const span = Math.hypot(dx, dy, dz), r = Math.hypot(dx, dy);
      // Broadside, with the fibre along the lateral axis. Move the second
      // sample just outside its capsule along the elevation axis.
      const d: [number, number, number] = [-dy / r, dx / r, 0];
      const l: [number, number, number] = [dx / span, dy / span, dz / span];
      const n: [number, number, number] = [d[1] * l[2], -d[0] * l[2], d[0] * l[1] - d[1] * l[0]];
      for (const off of [0, ch[i * CHORD_STRIDE + 6]! + 0.05]) {
        const x = a[0]! + 0.5 * dx + off * n[0];
        const y = a[1]! + 0.5 * dy + off * n[1];
        const z = a[2]! + 0.5 * dz + off * n[2];
        const p: [number, number, number] = [x + hp.swingX, y, z];
        const q = makeSample();
        classifyHeart(heart, hp, ...p, q);
        const roots = root({ x, y, z, zAnn: hp.zAnn });
        const run = valves({ ...roots.values, p: [x, y, z], s: { myo: {} } });
        const gpu = run.values.s as { cordMask: number; extra: number; tissue: number };
        assert.equal(gpu.cordMask, q.cordMask);
        if (q.tissue === Tissue.Chordae) {
          assert.equal(gpu.tissue, Tissue.Chordae);
          assert.equal(gpu.extra, q.extraReflect);
          assert.equal(q.extraReflect, extra);
          assert.equal(q.mineralFraction, 0);
          if (tv) tricuspidHits++;
          else mitralHits++;
        }
        if (!off) continue;
        const cell = [0.04, 0.07, 0.14, 204] as const;
        const power = (pose: typeof hp, mask: number) => cordMaskPower(pose, mask, ...p, ...d, ...l, ...n, ...cell);
        const bit = 1 << i;
        const base = power(control, bit), boosted = power(hp, bit);
        assert.ok(base > 0);
        assert.equal(boosted, base * (1 + extra) * (1 + extra));
        assert.equal(glPower(bit, p, d, l, n, ...cell), boosted);
        if (q.structure === Structure.LvCavity || q.structure === Structure.RvCavity) {
          assert.ok(q.cordMask! & bit);
          assert.equal(q.extraReflect, 0);
          assert.equal(glPower(q.cordMask!, p, d, l, n, ...cell), power(hp, q.cordMask!));
          partialBlood++;
        }
      }
    }
    assert.ok(mitralHits > 8 && tricuspidHits >= 3 && partialBlood > 2, id);
  }
});
