import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { HARMONIC_ATTEN_FACTOR, mineralAttenNp, mineralRayWeight } from './acoustic/acoustics';
import { calcificShadowControl, median } from './calcificShadowControl.testSupport';
import { GLSL_COMMON } from './gpu/glslCommon';
import { GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SPATIAL_FRAG } from './gpu/glslDoppler';
import { GLSL_PASS_A_MAIN, GLSL_PASS_B_MAIN, GLSL_PASS_L_MAIN, GLSL_PASS_P_MAIN } from './gpu/glslPasses';
import { glslMirrors } from './gpu/shaderMirrors';
import { beamMarch } from './procedural/beamMarch';
import { scenePhysicsFor } from './scenePhysics';
import {
  DOPPLER_DELTA_MAX, DOPPLER_ESCAPE, encodeTransmission, packedDopplerCode, STRUCTURE_STRIDE, TISSUE_STRIDE,
} from './transmissionCode';
import { DEFAULT_ACQUISITION, type Scene } from './types';

const AS = 'aortic-stenosis-severe';
const MS = 'mitral-stenosis-severe';
const MAC = 'hfpef-concentric-lvh';
const NORMAL = 'normal-excellent-window';
const lossDb = (amplitude: number) => -20 * Math.log10(amplitude);

// A perpendicular slab at 3 cm. Atrial wall recovery sees the same soft path in both arms.
function phantom(samples: number, fAtten: number, occupied: (li: number) => boolean) {
  const lines = 41, n = lines * samples;
  const spec = { lines, samples, depthCm: 10, focusCm: 6, sectorRad: 0.24, elevationSamples: 1 };
  const dr = spec.depthCm / samples;
  const re = new Float32Array(n).fill(1);
  const tr = new Float32Array(n);
  const tissue = new Uint8Array(n).fill(Tissue.Myocardium);
  const fraction = new Float32Array(n);
  const doppler = new Float32Array(n);
  for (let li = 0; li < lines; li++) {
    if (!occupied(li)) continue;
    const i = li * samples + Math.round(3 / dr);
    fraction.fill(1, i, i + Math.round(0.1 / dr));
  }
  beamMarch(re, new Float32Array(n), tr, tissue, new Float32Array(n).fill(0.45 * dr),
    spec, 1, new Float32Array((lines + 1) * samples), 1,
    { re: new Float32Array(n), im: new Float32Array(n), heart: new Uint8Array(n).fill(1), fAtten },
    0, null, { st: new Uint8Array(n).fill(Structure.LaWall), lineDhz: new Float32Array(lines).fill(1) },
    null, null, { fraction, doppler, frequencyMHz: 2.5, fAtten });
  return { tr, re, doppler };
}

describe('R116 Wave 21 · mineral occupancy, propagation and aperture', () => {
  it('charges exactly 12.5 dB round trip for 1 mm at 2.5 MHz, independently of sampling and atrial compensation', () => {
    assert.ok(Math.abs(lossDb(Math.exp(-mineralAttenNp(0.1, 2.5))) - 12.5) < 1e-12);
    for (const samples of [100, 200, 400]) {
      for (const f of [2.5, 3]) {
        const off = phantom(samples, f, () => false);
        const on = phantom(samples, f, () => true);
        const face = 20 * samples + 0.3 * samples;
        assert.equal(on.tr[face], off.tr[face], 'no attenuation in front of the plate');
        const i = 20 * samples + 0.6 * samples;
        for (const key of ['tr', 're', 'doppler'] as const) {
          const expected = key === 'doppler' ? 12.5 : 5 * f;
          const value = lossDb(on[key][i]! / off[key][i]!);
          assert.ok(Math.abs(value - expected) < 2e-5, `${key}: ${value} vs ${expected} dB`);
        }
      }
    }
  });

  it('uses the fundamental for spectral Doppler, independently of THI and interface brightness', () => {
    const c = loadCaseById(NORMAL);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0.22));
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
    const p = torsoToHeart(heart.frame, beam.origin);
    function amplitude(fraction: number, extra: number, harmonics: boolean, split = false, partial = false) {
      const scene: Scene = {
        heart, heartPose, thorax, physics: scenePhysicsFor(c, { frequencyMHz: 2.5, harmonics }),
        testHeartClassifier(x, y, z, s) {
          s.tissue = Tissue.Valve;
          s.structure = Structure.AorticValve;
          s.extraReflect = extra;
          // A small deposit covers the central ray alone. A slab covers the entire aperture.
          s.mineralFraction = partial && Math.hypot(x - p.x, y - p.y, z - p.z) > 0.2 ? 0 : fraction;
          return true;
        },
      };
      return relativeEchoAmplitude(scene, beam.origin, beam.forward, 1, 0.025, 2.5, split)(0.1);
    }
    for (const thi of [false, true]) {
      const ref = amplitude(0, 0, thi);
      assert.equal(amplitude(0, 1, thi), ref);
      assert.ok(Math.abs(lossDb(amplitude(1, 0, thi) / ref) - 12.5) < 1e-10);
      const cw = lossDb(amplitude(1, 0, thi, true) / ref);
      assert.ok(Math.abs(cw - 12.5) < 1e-10, 'no artificial transmission through a uniform slab');
      const partial = amplitude(1, 0, thi, true, true) / ref;
      assert.ok(Math.abs(partial ** 2 - (4 + 10 ** (-12.5 / 10)) / 5) < 1e-10,
        'split-aperture power includes four clear paths and one attenuated path');
    }
  });

  it('averages pressure across a plate edge and preserves full shadow and clear plateaus', () => {
    const on = phantom(200, 2.5, li => li <= 20);
    const off = phantom(200, 2.5, () => false);
    const profile = Array.from({ length: 41 }, (_, li) => {
      const i = li * 200 + 120;
      return on.tr[i]! / off.tr[i]!;
    });
    assert.ok(Math.abs(lossDb(profile[0]!) - 12.5) < 1e-5);
    assert.equal(profile.at(-1), 1);
    assert.ok(profile.filter(t => t > 0.25 && t < 0.99).length >= 4);
    for (let i = 1; i < profile.length; i++) {
      const step = profile[i]! - profile[i - 1]!;
      assert.ok(step >= -1e-6 && step < 0.28, `edge jump ${step}`);
    }
    assert.ok(Math.abs(profile[20]! + profile[21]! - profile[0]! - 1) < 1e-5);
  });

  it('round-trips both log transmissions and all anatomical IDs in the existing GPU readback', () => {
    assert.ok(Structure.PericardialFat < STRUCTURE_STRIDE && Tissue.Chordae < TISSUE_STRIDE);
    for (let bank = 0; bank <= DOPPLER_ESCAPE; bank++) {
      const delta = bank <= DOPPLER_DELTA_MAX ? bank : DOPPLER_DELTA_MAX - bank;
      for (let st = 0; st <= Structure.PericardialFat; st++) {
        for (let ti = 0; ti <= Tissue.Chordae; ti++) {
          const x = st + (bank & 3) * STRUCTURE_STRIDE;
          const y = ti + (bank >> 2) * TISSUE_STRIDE;
          assert.ok(x < 256 && y < 256);
          assert.equal(x % STRUCTURE_STRIDE, st);
          assert.equal(y % TISSUE_STRIDE, ti);
          assert.equal(packedDopplerCode(x, y, 128), bank === DOPPLER_ESCAPE ? -1 : 128 - delta);
        }
      }
    }
    // Test the transition into the 8-bit floor as well as partial-aperture transmission.
    for (const soft of [1, 0.25, 0.01, 1e-4]) for (const share of [1, 0.98, 0.5]) {
      for (let i = 0; i <= 1200; i++) {
        const t = (factor: number) => soft * (1 - share + share * Math.exp(-factor * i / 100));
        const delta = encodeTransmission(t(HARMONIC_ATTEN_FACTOR)) - encodeTransmission(t(1));
        assert.ok(delta >= 0 && delta <= DOPPLER_DELTA_MAX);
      }
    }
  });

  it('mirrors the mineral path and aperture weights in the shaders and feeds both Doppler gates', () => {
    const mirrors = glslMirrors([GLSL_COMMON]);
    const atten = mirrors.find(m => m.tsName === 'mineralAttenNp')?.glsl;
    const weight = mirrors.find(m => m.tsName === 'mineralRayWeight')?.glsl;
    assert.ok(atten && weight);
    for (const f of [1.5, 2.5, 3, 5]) {
      for (const cm of [0, 0.002, 0.1, 0.35]) assert.equal(atten(cm, f), mineralAttenNp(cm, f));
    }
    for (const k of [0, 1, 4, 12, 36]) {
      for (let j = -37; j <= 37; j++) assert.equal(weight(j, k), mineralRayWeight(j, k));
    }
    assert.match(GLSL_PASS_A_MAIN, /mineralFill = s\.mineralFraction/);
    assert.doesNotMatch(GLSL_PASS_A_MAIN, /calciumAttenDb\(s\.extra\)/);
    assert.match(GLSL_PASS_L_MAIN, /mineralCm \+= max\(0\.0, -a\.z\) \* dr/);
    assert.match(GLSL_PASS_P_MAIN, /mineralSum \/ mineralWeight/);
    assert.match(GLSL_PASS_B_MAIN, /transmission \*= mineral\.x/);
    for (const shader of [GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SPATIAL_FRAG]) {
      assert.match(shader, /texelFetch\(uGbufEnv, ivec2\(si, li\), 0\)\.b/);
    }
  });

  for (const view of ['psax-av', 'plax', 'a5c', 'a3c']) {
    it(`isolates severe AS excess attenuation throughout ejection and in diastole in ${view}`, () => {
      for (const phase of [0.22, 0.25, 0.28, 0.95]) {
        const { rays, medianDb, cells, on, off } = calcificShadowControl(AS, view, phase);
        // Compare identical distal cells against a separate f0 acquisition. The wider
        // fundamental slice does not generally intercept the same fraction as THI.
        const ref = calcificShadowControl(AS, view, phase, {}, false);
        assert.deepEqual(on.frame.dopplerTransmission, ref.on.frame.dopplerTransmission);
        assert.deepEqual(off.frame.dopplerTransmission, ref.off.frame.dopplerTransmission);
        const bMode = median(cells.map(c => c.deltaDb));
        const fundamental = median(cells.map(({ i }) =>
          lossDb(on.frame.dopplerTransmission![i]! / off.frame.dopplerTransmission![i]!)));
        const expected = median(cells.map(({ i }) =>
          lossDb(ref.on.frame.transmission[i]! / ref.off.frame.transmission[i]!)));
        assert.ok(Math.abs(fundamental - expected) < 1e-4 && fundamental > 0 && fundamental < bMode,
          `φ=${phase}: Doppler ${fundamental} dB vs THI ${bMode} dB`);
        assert.ok(rays.length >= 12 && medianDb >= 6, `φ=${phase}: ${medianDb} dB on ${rays.length} rays`);
      }
    });
  }

  it('tracks the deposit under a probe manoeuvre with a graded edge in the actual PSAX-AV sector', () => {
    const base = calcificShadowControl(AS, 'psax-av', 0.22);
    const moved = calcificShadowControl(AS, 'psax-av', 0.22, { tiltDeg: 1, rotationDeg: 3, rockDeg: 4 });
    const centroid = (rays: typeof base.rays, field: 'n' | 'deltaDb') =>
      rays.reduce((s, ray) => s + ray.li * ray[field], 0) / rays.reduce((s, ray) => s + ray[field], 0);
    const displacement = (field: 'n' | 'deltaDb') => centroid(moved.rays, field) - centroid(base.rays, field);
    assert.ok(Math.abs(displacement('n')) > 4);
    assert.ok(Math.abs(displacement('deltaDb') - displacement('n')) < 2);
    for (const edge of [base.rays, [...base.rays].reverse()]) {
      const ramp = edge.slice(0, 6).map(r => r.deltaDb);
      assert.ok(ramp[0]! < 3 && ramp.at(-1)! > 5);
      assert.ok(ramp.slice(1).every((x, i) => x > ramp[i]! && x - ramp[i]! < 4));
    }
  });

  for (const [id, view] of [[MS, 'plax'], [MS, 'psax-mv'], [MAC, 'plax']] as const) {
    it(`casts a local shadow behind the mineralized ${id === MS ? 'leaflets' : 'posterior annulus'} in ${view}`, () => {
      for (const phase of [0.22, 0.65, 0.95]) {
        // The canonical mitral short axis follows the open tips. Tilt to intersect the closed leaflets.
        const tiltDeg = view === 'psax-mv' && phase !== 0.65 ? 6 : 0;
        const { rays, medianDb, cells, on, off } = calcificShadowControl(id, view, phase, { tiltDeg });
        assert.ok(rays.length >= (id === MS ? 8 : 3) && medianDb > 3, `φ=${phase}: ${medianDb} dB`);
        const tissue = cells.filter(c => on.frame.tissue[c.i] !== Tissue.Blood && c.deltaDb >= 3);
        const drop = median(tissue.map(c => off.u8[c.i]! - on.u8[c.i]!));
        assert.ok(drop > 5, `φ=${phase}: paired gray level drop ${drop}`);
      }
    });
  }

  it('leaves the healthy valve and all distal tissue unchanged at both phases', () => {
    for (const view of ['psax-av', 'plax']) for (const phase of [0.22, 0.95]) {
      const { on, off, medianDb } = calcificShadowControl(NORMAL, view, phase);
      assert.equal(medianDb, 0);
      assert.deepEqual(on.frame.transmission, off.frame.transmission);
      assert.deepEqual(on.frame.dopplerTransmission, off.frame.dopplerTransmission);
      const ref = calcificShadowControl(NORMAL, view, phase, {}, false);
      assert.deepEqual(on.frame.dopplerTransmission, ref.on.frame.dopplerTransmission);
      assert.deepEqual(on.u8, off.u8);
    }
  });
});
