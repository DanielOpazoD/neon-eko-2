import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { scenePhysicsFor } from '../scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION } from '../types';
import { GLSL_COMMON } from '../gpu/glslCommon';
import { GLSL_PASS_A_MAIN, GLSL_PASS_B_MAIN } from '../gpu/glslPasses';
import { PARAM_OFFSET } from '../gpu/paramLayout';
import { glslMirrors, type GlslBindings } from '../gpu/shaderMirrors';
import { chestWallClutter, chestWallReverbAt, torsoToHeartDir, type LineContext } from '../procedural/beamMarch';
import { ProceduralSliceRenderer, speckleLattices } from '../procedural/sliceRenderer';
import {
  ACOUSTIC_GLSL_CONSTANTS,
  CLUTTER_BOUNCE_RATIO,
  CLUTTER_PATH_THI_CM,
  chestWallMultiples,
  chestWallPathSurvival,
  chestWallSource,
  interfaceEcho,
  pleuralDiffuseModulation,
  pleuralReverberation,
  REVERB_DIFFUSE_DECAY_CM,
} from './acoustics';

test('20C · only the diffuse pleural tail loses harmonic pressure over the extra travel', () => {
  const modulation = 0.75;
  const length = REVERB_DIFFUSE_DECAY_CM;
  assert.equal(pleuralDiffuseModulation(5, 5, modulation, 1), modulation);
  assert.equal(pleuralDiffuseModulation(8, 5, modulation, 0), modulation);
  assert.ok(pleuralDiffuseModulation(5 + length, 5, modulation, 1) > modulation * 0.5);
  for (const entry of [3, 6, 10]) {
    const late = pleuralDiffuseModulation(entry + 2 * length, entry, modulation, 1);
    assert.ok(Math.abs(late - modulation * Math.exp(-2)) < 1e-12);
    const echo = (harm: number, coherence: number) => pleuralReverberation(
      2 * entry, entry, 0.5, pleuralDiffuseModulation(2 * entry, entry, modulation, harm), coherence, 3,
    );
    const aLine = (harm: number) => echo(harm, 1) - echo(harm, 0);
    assert.ok(echo(1, 0) > 0 && echo(1, 0) < echo(0, 0));
    assert.ok(aLine(0) > 0 && Math.abs(aLine(0) - aLine(1)) < 1e-12);
  }
  assert.ok(
    GLSL_PASS_B_MAIN.includes('pleuralDiffuseModulation(r, qEntryR, modulation, HARM)'),
    'GLSL Pass B must apply pleuralDiffuseModulation to the diffuse pleural tail',
  );
});

test('20C · interface strength follows incidence, repeat order, depth and THI', () => {
  const specular = interfaceEcho(0, 1, 0.04);
  const source = chestWallSource(Structure.ChestWall, specular);
  assert.equal(source, specular);
  assert.equal(chestWallSource(Structure.Rib, specular), source);
  assert.equal(chestWallSource(Structure.ChestWall, interfaceEcho(0, 0, 0.04)), 0);
  assert.equal(chestWallSource(Structure.AorticValve, specular), 0);
  assert.equal(chestWallSource(Structure.Pericardium, specular), 0);
  assert.ok(chestWallMultiples(2, 0, source, 0) > chestWallMultiples(2, 0, 0, source));
  assert.ok(chestWallMultiples(2, 0, source, 0) > chestWallMultiples(3, 0, source, 0));
  assert.ok(chestWallMultiples(2, 1, source, 0) < 0.45 * chestWallMultiples(2, 0, source, 0));
  assert.ok(chestWallPathSurvival(9, 1) < chestWallPathSurvival(6, 1));
  assert.ok(chestWallPathSurvival(6, 1) < 0.15 * chestWallPathSurvival(6, 0));
  assert.ok(chestWallPathSurvival(15, 1) > 0);
});

test('20C · only the second and third arrivals move as a superficial reflector moves', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
  const origin = torsoToHeart(heart.frame, beam.origin);
  const d = torsoToHeartDir(heart.frame, beam.forward);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const renderer = new ProceduralSliceRenderer();

  for (const elevationSamples of [1, 3]) {
    const spec = { lines: 11, samples: 240, sectorRad: 0.1, depthCm: 6, focusCm: 9, elevationSamples };
    const dr = spec.depthCm / spec.samples;
    for (const k of [34, 53]) {
      // A single transverse slab in clear fluid. Change only eligibility for a face–wall
      // path, preserving the primary echo, acquisition, attenuation and seed.
      const difference = (harmonics: boolean) => {
        const physics = scenePhysicsFor(c, { ...DEFAULT_ACQUISITION, harmonics });
        const acquire = (eligible: boolean) => {
          const frame = allocPolarFrame(spec);
          const testHeartClassifier = (x: number, y: number, z: number, q: TissueSample) => {
            const r = (x - origin.x) * d.x + (y - origin.y) * d.y + (z - origin.z) * d.z;
            const offset = r - (k + 0.5) * dr;
            const layer = Math.abs(offset) < dr;
            q.tissue = layer ? Tissue.Skin : Tissue.Fluid;
            q.structure = layer ? (eligible ? Structure.ChestWall : Structure.None) : Structure.PericardialEffusion;
            q.mx = x; q.my = y; q.mz = z;
            q.nx = d.x; q.ny = d.y; q.nz = d.z;
            q.sdf = layer ? offset : -1;
            return true;
          };
          renderer.render({ heart, thorax, physics, heartPose, testHeartClassifier }, beam, spec, 0, frame);
          return frame;
        };
        const a = acquire(true), b = acquire(false);
        assert.deepEqual(a.transmission, b.transmission);
        const delta = Array.from({ length: spec.samples }, (_, i) => {
          const idx = spec.samples * 5 + i;
          return Math.abs(a.amplitude[idx]! - b.amplitude[idx]!);
        });
        for (const [i, v] of delta.entries())
          if (Math.abs(i - 2 * k) > 14 && Math.abs(i - 3 * k) > 14) assert.equal(v, 0);
        return [2 * k, 3 * k].map(i => Math.max(...delta.slice(i - 6, i + 7)));
      };
      const fundamental = difference(false), thi = difference(true);
      for (const i of [0, 1]) assert.ok(thi[i]! > 0 && thi[i]! < 0.45 * fundamental[i]!);
    }
  }
});

test('20C · GLSL reads the same source bins and stops at the same pleural entry as CPU', () => {
  assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_BOUNCE_RATIO, CLUTTER_BOUNCE_RATIO);
  assert.equal(ACOUSTIC_GLSL_CONSTANTS.CLUTTER_PATH_THI_CM, CLUTTER_PATH_THI_CM);
  assert.match(GLSL_PASS_A_MAIN, /chestWallSource\(s.structure, specular\)/);
  assert.match(GLSL_PASS_A_MAIN, /outD = vec4\(zr1, zi1, wallMotion, wallSource\)/);
  assert.match(GLSL_PASS_B_MAIN, /chestWallReverbAt\(li, si, r, si\) \* steerG \* loss/);
  assert.match(GLSL_PASS_B_MAIN, /chestWallReverbAt\(li, si, r, lungEntryK\) \* loss/);

  const pass = GLSL_PASS_B_MAIN.replace(/float (chestWallReverbAt|chestWallClutter)\(/g,
    '// src/simulator/renderer/procedural/beamMarch.ts: $1\nfloat $1(');
  const mirrors = glslMirrors([GLSL_COMMON, pass]);
  const lat = speckleLattices(91);
  const samples = 160, lines = 3;
  const wallSource = new Float32Array(samples * lines);
  const entry = [samples, 20, 8];
  const pressure = (li: number, k: number) => (li + 1) * (k % 11) / 32; // exact also in RGBA16F
  for (let li = 0; li < lines; li++)
    for (let k = 0; k < entry[li]!; k++) wallSource[li * samples + k] = pressure(li, k);

  for (const harm of [false, true]) {
    const p: number[] = [];
    for (const [name, v] of Object.entries({
      HARM: Number(harm), TH_CHESTWALL: 2, CLUTTER: 0.25, LINES: lines, SECTOR: 1,
      B_OX: 1, B_OY: 2, B_OZ: 3,
    })) p[PARAM_OFFSET[name]!] = v;
    const ctx = {
      spec: { samples, lines, sectorRad: 1 }, beam: { origin: { x: 1, y: 2, z: 3 } },
      scene: { thorax: { chestWall: 2 } }, ...lat, clutter: 0.25, harm, wallSource, line: null,
    } as LineContext;
    const bindings: GlslBindings = {
      P: (i) => p[i as number]!,
      uPassD: (coord) => {
        const [k, li] = coord as [number, number];
        assert.ok(k >= 0 && k < samples);
        return [0, 0, 0, pressure(li, k)]; // GPU pass A also classified behind lung
      },
      uNoise: (coord) => {
        const [x, y, z] = coord as [number, number, number];
        const i = (z * 128 + y) * 128 + x;
        return [lat.latA[i]! / 255, lat.latB[i]! / 255, lat.latC[i]! / 255, 0];
      },
    };
    const bind = (name: string) => {
      const m = mirrors.find((v) => v.glslName === name);
      assert.ok(m?.bind, m?.reason);
      return m.bind(bindings);
    };
    const resolved = bind('chestWallReverbAt'), diffuse = bind('chestWallClutter');
    for (let li = 0; li < lines; li++) {
      for (let si = 0; si < samples; si++) {
        const r = (si + 0.5) * 0.04;
        const limit = Math.min(si, entry[li]!);
        assert.ok(Math.abs(Number(resolved(li, si, r, limit)) - chestWallReverbAt(ctx, li, si, r)) < 1e-10);
        assert.ok(Math.abs(Number(diffuse(li, r)) - chestWallClutter(ctx, li, r)) < 1e-10);
      }
    }
  }
});
