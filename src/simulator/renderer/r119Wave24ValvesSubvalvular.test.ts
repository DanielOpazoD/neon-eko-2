import assert from 'node:assert/strict';
import test from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeChamberPose, computeHeartPose } from '@/simulator/anatomy/heartPose';
import { mitralFreeEdge, mitralDistance, mitralHit, mitralLeafletPoint, rheumaticDomingFactor, rheumaticOpeningCurve } from '@/simulator/anatomy/mitralValve';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { Structure } from '@/simulator/anatomy/tissue';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import { cordAngularGain, cordOccupancy, membraneFaceGain, membraneOccupancy, membraneSigma } from './acoustic/acoustics';
import { wavenumberRadPerCm } from './acoustic/scatterers';
import { GLSL_COMMON } from './gpu/glslCommon';
import { glslMirrors } from './gpu/shaderMirrors';

function checkFreeEdges(models: ReturnType<typeof buildCaseModels>, n: number, limitMm: number) {
  const { heart, tables } = models;
  // Cross 0.96 → 0.04 without resetting the trajectory, and include the closing step.
  const dtMs = (1000 * tables.rrS) / n;
  const start = Math.floor(0.96 * n);
  const point: number[] = [];
  const previous = new Float64Array(2 * 19 * 3);
  for (let i = 0; i <= n; i++) {
    const phase = ((start + i) % n + 0.5) / n;
    const mv = computeChamberPose(heart, cycleStateAt(tables, phase)).valves.mitral;
    const time = phase * tables.rrS;
    if (time >= tables.timings.mvcS && time <= tables.timings.ejectionEndS) assert.equal(mv.open, 0);
    if (time < tables.timings.mvcS) assert.ok(mv.open > 0);
    for (const leaf of [0, 1] as const) {
      for (let j = 0; j < 19; j++) {
        const offset = (19 * leaf + j) * 3;
        mitralFreeEdge(mv, leaf, (j - 9) / 10, point);
        if (i) {
          const stepMm = 10 * Math.hypot(
            point[0]! - previous[offset]!, point[1]! - previous[offset + 1]!, point[2]! - previous[offset + 2]!,
          );
          assert.ok(stepMm <= limitMm, `leaf ${leaf} tip ${j} at ${phase}: ${stepMm} mm, ${stepMm / dtMs} m/s`);
        }
        previous.set(point, offset);
      }
    }
  }
}

test('24A · severe MS free edges move continuously through closure and preserve the early E orifice', () => {
  const c = loadCaseById('mitral-stenosis-severe');
  const models = buildCaseModels(c, REST_PATIENT);
  const { heart, tables, thorax } = models;
  const dome = rheumaticDomingFactor(heart.anatomy.mitral.maxOpeningDeg);
  const n = 1024;
  const curve = (x: number) => rheumaticOpeningCurve(x, dome);
  for (let i = 1; i <= n; i++) {
    const slope = n * (curve(i / n) - curve((i - 1) / n));
    assert.ok(slope >= 0 && slope < 1.37, `slope ${slope} at ${i}/${n}`);
  }
  assert.ok(curve(1e-6) / 1e-6 < 1e-4);
  assert.ok((curve(1) - curve(1 - 1e-6)) / 1e-6 < 1e-4);

  checkFreeEdges(models, n, 3.8 / 4);
  const point: number[] = [];
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0.57));
  const mv = heartPose.valves.mitral;
  const edge: [number, number][] = [];
  for (const leaf of [0, 1] as const) {
    for (let i = 0; i <= 64; i++) {
      mitralFreeEdge(mv, leaf, (leaf ? -1 : 1) * (i / 32 - 1), point);
      edge.push([point[0]!, point[1]!]);
    }
  }
  const twiceArea = edge.reduce((sum, [x, y], i) => {
    const [nx, ny] = edge[(i + 1) % edge.length]!;
    return sum + x * ny - y * nx;
  }, 0);
  const area = Math.abs(twiceArea) / 2;
  assert.ok(area >= 1.05 && area <= 1.12, `mitral tip GOA ${area} cm²`);

  // The GPU uses the pose's opening and profiles directly, including the restricted distal angle.
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
  const packed = allocPacked();
  const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION);
  packScene({ heart, thorax, heartPose, physics }, beam, polarSpecFor(DEFAULT_ACQUISITION, 'low'), packed);
  assert.equal(packed.data[PARAM_OFFSET.MVL_OPEN!], Math.fround(mv.open));
  const cords = PARAM_OFFSET.CHORDAE!;
  assert.deepEqual(packed.data.slice(cords, cords + heartPose.valves.chordae.length), Float32Array.from(heartPose.valves.chordae));
  const base = PARAM_OFFSET.MVL_A_PROF!;
  assert.deepEqual(packed.data.slice(base, base + 6), Float32Array.from(mv.anterior.openProf));
});

test('24A · mitral tips also respect the absolute 3.8 mm step during opening and SAM release', () => {
  // valveMotion bounds velocity relative to the opening law. Check the
  // absolute displacement as well, including the last-to-first transition.
  for (const { id } of CASE_INPUTS) {
    checkFreeEdges(buildCaseModels(loadCaseById(id), REST_PATIENT), 256, 3.8);
  }
});

test('24B · finite cell occupancy conserves thickness and pairs opposite faces, also in GLSL', () => {
  const mirrors = glslMirrors([GLSL_COMMON]);
  const shader = (name: string) => {
    const fn = mirrors.find(m => m.tsName === name)?.glsl;
    assert.ok(fn, name);
    return fn;
  };
  const probability = shader('membraneOccupancy');
  const width = shader('membraneSigma');
  const pair = shader('membraneFaceGain');
  const cylinder = shader('cordOccupancy');
  const angular = shader('cordAngularGain');
  assert.equal(membraneOccupancy(0, 0, 0), 0);
  assert.equal(membraneOccupancy(0, 0.01, 0), 1);
  assert.ok(Math.abs(membraneOccupancy(0, 0.08, 0.04) - 0.682689492) < 2e-7);
  const k = wavenumberRadPerCm(2.5, true);
  const lambda = 2 * Math.PI / k;
  assert.equal(membraneFaceGain(0, k), 0);
  assert.ok(membraneFaceGain(lambda / 4, k) > 1);
  assert.ok(membraneFaceGain(lambda / 2, k) < 1);
  assert.equal(membraneFaceGain(4 * lambda, k), 1);
  // Independent double-precision reference for the range-reduced GLSL
  // implementation, including the near-null limit and both phase signs.
  for (let i = -1024; i <= 1024; i++) {
    const deltaR = lambda * i / 256;
    const phase = (4 * Math.PI * deltaR) / lambda;
    const reference = Math.sqrt(1 - Math.exp(-0.5 * (0.25 * phase) ** 2) * Math.cos(phase));
    assert.ok(Math.abs(membraneFaceGain(deltaR, k) - reference) < 2e-8);
    assert.equal(membraneFaceGain(deltaR, k), pair(deltaR, k));
  }
  assert.ok(membraneFaceGain(1e-12, k) > 0);
  const dr = 0.05, dl = 0.09, lens = 0.17;
  for (const [ne, nb] of [[0, 1], [0, 0], [1, 0], [0.6, 0.8], [-0.5, 0.3]] as const) {
    const sigma = membraneSigma(ne, nb, dr, dl, lens);
    assert.equal(sigma, width(ne, nb, dr, dl, lens));
    if (ne === 1) assert.equal(sigma, lens);
    if (ne === 0) assert.ok(Math.abs(sigma ** 2 - (nb ? dr : dl) ** 2 / 12) < 1e-14);
    for (const h of [0.008, 0.032, 0.1, 0.26]) {
      assert.equal(membraneFaceGain(h * nb, k), pair(h * nb, k));
      let integral = 0;
      let last = 1;
      const step = sigma / 32;
      for (let i = 0; i * step < h / 2 + 7 * sigma; i++) {
        const d = i * step;
        const p = membraneOccupancy(d, h, sigma);
        assert.ok(p >= 0 && p <= last + 1e-12 && p <= 1);
        assert.equal(p, probability(-d, h, sigma));
        integral += (i ? 2 : 1) * p * step;
        last = p;
      }
      assert.ok(Math.abs(integral - h) < 1e-6, `thickness ${h} cm, integrated ${integral}`);
      assert.equal(cordOccupancy(-h / 3, h, ne, lens), cylinder(-h / 3, h, ne, lens));
      assert.equal(cordAngularGain(nb, h, k), angular(nb, h, k));
    }
  }
  assert.equal(cordAngularGain(1, 0.08, k), 0);
  assert.equal(cordAngularGain(0, 0.08, k), 1);
  assert.ok(cordOccupancy(-0.04, 0.08, 0, lens) > cordOccupancy(-0.04, 0.08, 1, lens));
  assert.equal(cordOccupancy(0, 0.08, 0, lens), 0);
});

test('24C · papillary fans and their mural supports share moving P2/P3 insertions, including prolapse and SAM', () => {
  for (const id of ['normal-excellent-window', 'mvp-primary-mr', 'hocm-sam', 'mitral-stenosis-severe']) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    for (let i = 0; i < 64; i++) {
      const { valves: { chordae, mitral }, paps } = computeChamberPose(heart, cycleStateAt(tables, i / 64));
      const point = (segment: number, end = 0) => {
        const offset = segment * CHORD_STRIDE + 3 * end;
        return chordae.subarray(offset, offset + 3);
      };
      const al = paps.subarray(3, 6), pm = paps.subarray(11, 14);
      for (const [segment, pap] of [[0, al], [4, pm], [8, al], [12, pm]] as const) {
        assert.deepEqual(point(segment), pap);
        assert.deepEqual(point(segment, 1), point(segment + 1));
        assert.deepEqual(point(segment, 1), point(segment + 2));
      }
      assert.deepEqual(point(3), al);
      assert.deepEqual(point(11), al);
      assert.deepEqual(point(7, 1), point(14, 1)); // mural support and PM fan meet on P3
      assert.deepEqual(point(15, 1), point(13, 1)); // P2
      for (const [segment, leaflet, q, along] of [
        [1, 0, -0.20, 1], [2, 0, -0.50, 0.79], [3, 0, -0.04, 0.80],
        [5, 0, 0.20, 1], [6, 0, 0.50, 0.79],
        [9, 1, -0.48, 1], [10, 1, -0.76, 1], [11, 1, -0.08, 1],
        [13, 1, -0.21, 0.98], [14, 1, 0.65, 1],
      ] as const) {
        const target: number[] = [];
        mitralLeafletPoint(mitral, leaflet, q, along, target);
        const p = point(segment, 1);
        assert.deepEqual(Array.from(p), target);
        const half = mitralDistance(p[0]!, p[1]!, p[2]!, mitral);
        assert.ok(mitralHit.d < half, `${id}, phase ${i / 64}, segment ${segment} misses leaflet`);
      }
    }
  }
});

test('24C · A4C and PLAX: no bright isolated chordal echo, including off-plane returns', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const renderer = new ProceduralSliceRenderer();
  for (const [view, phase] of [['a4c', 0.94], ['plax', 0.93], ['plax', 0.96]] as const) {
    const settings = view === 'a4c' ? { ...DEFAULT_ACQUISITION, depthCm: 18, sectorDeg: 100 } : DEFAULT_ACQUISITION;
    const spec = polarSpecFor(settings, 'high');
    const canonical = canonicalControl(getViewTarget(view), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, view === 'a4c' ? steerSectorInPlane(canonical, -6) : canonical), 1);
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    function acquire(heartPose: typeof hp) {
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, frame);
      const gray = new Uint8ClampedArray(frame.structure.length);
      applyConsole(frame, settings, createConsoleState(c.seed), gray);
      return { gray, structure: frame.structure };
    }
    const { gray, structure } = acquire(hp);
    // Same noise, phase and pose without cords. At PLAX 0.96 the isolated echo comes entirely
    // from the elevation side plane, so the central tissue label alone cannot identify it.
    const off = acquire({ ...hp, valves: { ...hp.valves, chordae: new Float64Array(0) } }).gray;
    const seen = new Uint8Array(gray.length);
    const S = spec.samples;
    let visibleAttached = 0;
    const isolated: number[] = [];
    for (let i = 0; i < gray.length; i++) {
      if (seen[i] || gray[i]! < 30 || gray[i]! - off[i]! < 25) continue;
      if (structure[i] !== Structure.Chordae && structure[i] !== Structure.LvCavity) continue;
      // 8-connected at gray 30 (local LV blood median 12). Wave 23 gave isolated peaks
      // 134/134/128 in A4C and 150/90 in PLAX, comparable to the valve itself.
      const queue = [i];
      seen[i] = 1;
      let attached = false, peak = 0, chordSamples = 0;
      for (const j of queue) {
        peak = Math.max(peak, gray[j]!);
        if (structure[j] === Structure.Chordae && gray[j]! - off[j]! >= 25) chordSamples++;
        for (const d of [-S - 1, -S, -S + 1, -1, 1, S - 1, S, S + 1]) {
          const k = j + d;
          if (k < 0 || k >= gray.length || Math.abs(k % S - j % S) > 1 || seen[k] || gray[k]! < 30) continue;
          if (structure[k] !== Structure.Chordae && structure[k] !== Structure.LvCavity) {
            attached = true;
            continue;
          }
          queue.push(k);
          seen[k] = 1;
        }
      }
      if (!attached && peak >= 75) isolated.push(peak);
      if (attached && view === 'plax') visibleAttached += chordSamples;
    }
    if (view === 'plax') assert.ok(visibleAttached >= 3, 'an attached PLAX chord must still contribute above local blood');
    assert.deepEqual(isolated, [], `${view} φ=${phase}: isolated chordal peaks ${isolated}`);
  }
});
