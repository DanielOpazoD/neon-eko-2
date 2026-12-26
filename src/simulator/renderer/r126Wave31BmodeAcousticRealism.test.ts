import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { anchorsCached } from '@/simulator/anatomy/anchors';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { IAS_FOSSA_DESCENT_SHARE } from '@/simulator/anatomy/laGeometry';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  chestWallPathSurvival, chestWallScreen, pleuralApertureEcho, pleuralMultiple,
  SEC_DRIFT_X, SEC_DRIFT_Y, secFilaments,
} from './acoustic/acoustics';
import { buildPsfKernels, LATERAL_TAPS, MAX_LATERAL_RADIUS, SIDE_LOBE_DB } from './acoustic/psf';
import { calcificShadowControl, median } from './calcificShadowControl.testSupport';
import { GLSL_COMMON } from './gpu/glslCommon';
import { GLSL_CONSOLE_FRAG, GLSL_LOG_FRAG } from './gpu/glslImage';
import { GLSL_PASS_B_MAIN } from './gpu/glslPasses';
import { allocPacked, packScene, PARAM_OFFSET } from './gpu/paramLayout';
import { glslMirrors } from './gpu/shaderMirrors';
import { applyConsole, bmodeToe, clinicalToe, createConsoleState } from './postprocess/consolePipeline';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type AcquisitionSettings } from './types';

const NORMAL = 'normal-excellent-window';
const AS = 'aortic-stenosis-severe';

function acquire(view: string, id: string, phase: number, overrides: Partial<AcquisitionSettings> = {}, suppressSec = false) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const control = canonicalControl(getViewTarget(view), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, ...overrides };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const physics = scenePhysicsFor(c, acq);
  if (suppressSec) physics.secLa = physics.secLv = 0;
  new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics }, beam, spec, phase, frame);
  const u8 = new Uint8ClampedArray(frame.amplitude.length);
  applyConsole(frame, acq, createConsoleState(c.seed), u8);
  return { c, frame, u8, spec, beam, heart, thorax, heartPose, physics, acq };
}

function mean(values: number[]) {
  assert.ok(values.length, 'empty sample');
  return values.reduce((a, b) => a + b, 0) / values.length;
}

// Mid-field masks use only anatomy and physical distance. Keep four mm clear
// of the interfaces to avoid measuring the wall PSF as intracavitary noise.
// R115 separately checks the entire region, including the boundaries.
function interior(a: ReturnType<typeof acquire>, labels: Uint8Array, id: number) {
  const { samples, lines, sectorRad, depthCm } = a.spec;
  const dr = depthCm / samples;
  const axial = Math.ceil(0.4 / dr);
  const indices: number[] = [];
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] !== id) continue;
    const r = ((i % samples) + 0.5) * dr;
    if (r < 4.5 || r > 12.5) continue;
    const lateral = samples * Math.ceil(0.4 * lines / (r * sectorRad));
    if (labels[i + axial] === id && labels[i - axial] === id &&
        labels[i + lateral] === id && labels[i - lateral] === id) indices.push(i);
  }
  assert.ok(indices.length >= 400, 'undersampled core ' + indices.length);
  return indices;
}

test('Wave 31 · zero-echo pressure rises through the TGC ramp and rolls off at the sector boundary', t => {
  const acq = { ...DEFAULT_ACQUISITION, depthCm: 18, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const pixels = new Uint8ClampedArray(frame.amplitude.length);
  const band = (lo: number, hi: number, edge = false) => {
    const v: number[] = [];
    for (let li = 0; li < spec.lines; li++) {
      const distance = Math.min(li, spec.lines - 1 - li);
      if (edge ? distance > 0 : distance < 6) continue;
      for (let si = 0; si < spec.samples; si++) {
        const r = (si + 0.5) * spec.depthCm / spec.samples;
        if (r >= lo && r < hi) v.push(pixels[li * spec.samples + si]!);
      }
    }
    return mean(v);
  };
  applyConsole(frame, acq, createConsoleState(31), pixels);
  const near = band(4, 8), mid = band(10, 12), deep = band(14, 15), far = band(16, 17.5);
  t.diagnostic('Zero-echo means ' + [near, mid, deep, far].map(n => n.toFixed(2)).join(' / '));
  assert.ok(near > 1 && near < mid && mid < deep && deep < far && far < 18);
  assert.ok(band(6, 12, true) < near && band(17.96, 18) < far / 2);
  applyConsole(frame, { ...acq, tgcDb: [0, 0, 0, 0, 0, 0, 6, 6] }, createConsoleState(31), pixels);
  assert.equal(band(4, 8), near);
  assert.ok(band(16, 17.5) > far + 6);
  const mirrors = glslMirrors([GLSL_LOG_FRAG, GLSL_CONSOLE_FRAG]);
  const toe = mirrors.find(m => m.tsName === 'bmodeToe')?.glsl;
  const clinical = mirrors.find(m => m.tsName === 'clinicalToe')?.glsl;
  assert.ok(toe && clinical);
  for (let i = -50; i <= 255; i++) {
    const y = i / 255;
    assert.equal(clinical(y), clinicalToe(y));
    for (const d of [0, 0.1, 0.5]) assert.equal(toe(y, d / 20, d), bmodeToe(y, d / 20, d));
    if (y > 0.24) assert.equal(bmodeToe(y, 0, 0) * clinicalToe(y), y);
  }
});

test('Wave 31 · blood, effusion and mineral umbra stay below deep receiver noise at DR 70', t => {
  const acq = { ...DEFAULT_ACQUISITION, depthCm: 18 };
  assert.equal(acq.dynamicRangeDb, 70);
  assert.ok(acq.spatialCompound! >= 0.20 && acq.spatialCompound! <= 0.26);
  const spec = polarSpecFor(acq, 'high');
  const noise = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(allocPolarFrame(spec), acq, createConsoleState(31), noise);
  const far = mean(Array.from(noise.filter((_, i) => {
    const r = ((i % spec.samples) + 0.5) * spec.depthCm / spec.samples;
    return r > 15 && r < 17.5;
  })));
  for (const [view, id, phase, regions] of [
    ['plax', NORMAL, 0, [Structure.LvCavity, Structure.LaCavity]],
    ['a4c', NORMAL, 0.93, [Structure.LvCavity, Structure.RvCavity]],
    ['subcostal-4c', 'pericardial-effusion-tamponade', 0.62, [Tissue.Fluid]],
  ] as const) {
    const a = acquire(view, id, phase, view === 'a4c' ? { depthCm: 18, sectorDeg: 100 } : {});
    for (const region of regions) {
      const fluid = view === 'subcostal-4c';
      const values = interior(a, fluid ? a.frame.tissue : a.frame.structure, region).map(i => a.u8[i]!);
      const lum = mean(values);
      const name = fluid ? 'effusion' : region === Structure.LvCavity ? 'LV' : region === Structure.LaCavity ? 'LA' : 'RV';
      t.diagnostic(view + ' ' + name + ' n=' + values.length + ' mean=' + lum.toFixed(2));
      assert.ok(lum >= 2 && lum <= 6.5 && lum < far && new Set(values).size >= 8);
    }
    if (view === 'plax') {
      const septum = a.u8.filter((_, i) => a.frame.structure[i] === Structure.LvWallSeptal).sort();
      assert.ok(septum[Math.floor(0.95 * septum.length)]! >= 150 && median(Array.from(septum)) > 95);
    }
  }
  // A paired acquisition locates the shadow by excess mineral loss alone.
  const { cells, on, off } = calcificShadowControl(AS, 'psax-av', 0.24);
  const umbra = cells.filter(c => c.deltaDb >= 30 && on.frame.tissue[c.i] === Tissue.Blood);
  const dark = mean(umbra.map(c => on.u8[c.i]!));
  const clear = mean(umbra.map(c => off.u8[c.i]!));
  t.diagnostic('PSAX-AV umbra n=' + umbra.length + ' mean=' + dark.toFixed(2) + ' vs ' + clear.toFixed(2));
  assert.ok(umbra.length >= 100 && dark >= 1 && dark <= 4 && dark < far && dark + 1 < clear);
});

test('Wave 31 · SEC has several scales, continuous advection and a matched shear-controlled blood background', t => {
  const shader = glslMirrors([GLSL_COMMON + GLSL_PASS_B_MAIN]).find(m => m.tsName === 'secFilaments')?.glsl;
  assert.ok(shader);
  // Measure the spatial spectrum before speckle. A single slow sinusoid
  // cannot sustain power in either of the two finer bands.
  const samples = 256;
  const field = Array.from({ length: samples }, (_, i) => {
    const x = 2 * Math.PI * i / samples;
    const v = secFilaments(x, 0.8, 1.25, 0.2);
    assert.equal(shader(x, 0.8, 1.25, 0.2), v);
    for (const drift of [SEC_DRIFT_X, SEC_DRIFT_Y]) {
      const wrapped = secFilaments(x + 128 * drift, 0.8 - 128 * SEC_DRIFT_Y, 1.25, 0.2);
      assert.ok(Math.abs(wrapped - v) < 1e-12);
    }
    return v;
  });
  const power = (k: number) => {
    const phase = 2 * Math.PI * k / samples;
    return mean(field.map((v, i) => v * Math.cos(phase * i))) ** 2 +
      mean(field.map((v, i) => v * Math.sin(phase * i))) ** 2;
  };
  assert.ok(power(2) > 1e-4 && power(4) + power(5) > 1e-4 && power(7) + power(8) > 1e-4);
  for (const [view, id, phase, chamber] of [
    ['a4c', 'hfref-severe-mr', 0.25, Structure.LvCavity],
    ['plax', 'mitral-stenosis-severe', 0.66, Structure.LaCavity],
  ] as const) {
    const on = acquire(view, id, phase), off = acquire(view, id, phase, {}, true);
    const roi = interior(on, on.frame.structure, chamber);
    const blood = mean(roi.map(i => off.u8[i]!)), smoke = mean(roi.map(i => on.u8[i]!));
    t.diagnostic(id + ' SEC ' + smoke.toFixed(2) + ' vs ' + blood.toFixed(2));
    assert.ok(smoke > blood + 12 && smoke < 60);
    assert.deepEqual(on.frame.structure, off.frame.structure);
    assert.ok(on.frame.dopplerTransmission);
    assert.deepEqual(on.frame.dopplerTransmission, off.frame.dopplerTransmission);
  }
});

test('Wave 31 · projected wall area, apical blood path and fossa dropout follow the moving tissue', t => {
  const level = (values: number[]) => {
    assert.ok(values.length >= 12, 'insufficient tissue in the selected plane');
    return values.reduce((a, b) => a + b, 0) / values.length;
  };
  const incidence = (view: string, phase: number) => {
    const a = acquire(view, NORMAL, phase, view === 'a4c' ? { depthCm: 18, sectorDeg: 100 } : {});
    const { frame, u8, beam, spec, heart, heartPose } = a;
    const classify = sceneClassifier(a), s = makeSample();
    const anchors = anchorsCached(heart);
    const grazing: number[] = [], frontal: number[] = [], fossa: number[] = [], rim: number[] = [];
    const basal: number[] = [], mid: number[] = [], septum: number[] = [];
    const { ex, ey, ez } = heart.frame;
    for (let li = 0; li < spec.lines; li++) {
      const angle = ((li + 0.5) / spec.lines - 0.5) * spec.sectorRad;
      const axis = (k: 'x' | 'y' | 'z') => beam.forward[k] * Math.cos(angle) + beam.lateral[k] * Math.sin(angle);
      const dx = axis('x'), dy = axis('y'), dz = axis('z');
      const dot = (v: typeof ex) => v.x * dx + v.y * dy + v.z * dz;
      const bx = dot(ex), by = dot(ey), bz = dot(ez);
      for (let si = 0; si < spec.samples; si++) {
        const i = li * spec.samples + si, seg = frame.segment[i]!, g = u8[i]!;
        const ias = frame.structure[i] === Structure.InteratrialSeptum;
        if (!ias && !seg) continue;
        const r = (si + 0.5) * spec.depthCm / spec.samples;
        if (classify(beam.origin.x + r * dx, beam.origin.y + r * dy, beam.origin.z + r * dz, s) !== 2) continue;
        if (ias) {
          // Independent elliptical mask on classifier material coordinates. A line
          // fixed at the ED depth would sample the limbus after annular descent.
          const fo = Math.hypot((s.my - anchors.fossaY) / 0.6,
            (s.mz - anchors.fossaZ - IAS_FOSSA_DESCENT_SHARE * heartPose.zAnn) / 0.7);
          if (fo < 1) fossa.push(g);
          if (fo > 1.5) rim.push(g);
          continue;
        }
        const mu = Math.abs(s.nx * bx + s.ny * by + s.nz * bz);
        if (mu < 0.35) grazing.push(g);
        if (mu > 0.75) frontal.push(g);
        if (seg === 5 || seg === 6) basal.push(g);
        if (seg === 11 || seg === 12) mid.push(g);
        if (seg === 8 || seg === 9) septum.push(g);
      }
    }
    if (view !== 'subcostal-4c') {
      assert.ok(level(grazing) + 20 < level(frontal), view + ' tangential vs frontal');
      if (view === 'a4c' || view === 'a3c') {
        t.diagnostic(view + ' φ=' + phase + ' lateral base/mid, IVS mid ' +
          [basal, mid, septum].map(v => level(v).toFixed(1)).join('/'));
        assert.ok(level(basal) <= level(septum) && level(mid) <= level(septum));
      }
    }
    return { fossa, rim };
  };
  for (const phase of [0, 0.36]) {
    const apical = incidence('a4c', phase), sub = incidence('subcostal-4c', phase);
    t.diagnostic('φ=' + phase + ' fossa/limbus A4C, fossa subcostal ' +
      [apical.fossa, apical.rim, sub.fossa].map(v => level(v).toFixed(1)).join('/'));
    assert.ok(level(apical.fossa) > 12 && level(apical.fossa) + 20 < level(apical.rim));
    assert.ok(level(sub.fossa) > 95 && level(sub.fossa) > level(apical.fossa) + 30);
  }
  for (const view of ['a2c', 'a3c', 'psax-pm', 'psax-apex']) incidence(view, 0);
});

test('Wave 31 · the signed azimuthal impulse has no train of secondary peaks', () => {
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
  for (const frequency of [1.5, 2.5, 4]) for (const thi of [false, true]) {
    const psf = buildPsfKernels(spec, frequency, thi);
    const main = buildPsfKernels(spec, frequency, thi, 0, null);
    for (const depth of [5, 9, 14]) {
      const si = Math.floor(spec.samples * depth / spec.depthCm);
      const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
      const tail = Array.from(psf.lateral.slice(centre + main.lateralRadius[si]! + 1,
        centre + psf.lateralRadius[si]! + 1), w => w / psf.lateral[centre]!);
      const magnitude = tail.map(Math.abs);
      const peaks = magnitude.filter((w, i) => w > (magnitude[i - 1] ?? 0) && w >= (magnitude[i + 1] ?? 0));
      assert.ok(peaks.length <= 2, `periodic sidelobes at ${depth} cm`);
      assert.ok(Math.abs(20 * Math.log10(Math.max(...magnitude)) - SIDE_LOBE_DB) < 0.001);
      assert.ok(Math.abs(tail.reduce((a, b) => a + b, 0)) < 1e-6, 'coherent leakage against a flat wall');
    }
  }
});

test('Wave 31 · AS PLAX shows granular calcium, anterior-on-posterior loss and unchanged T11', () => {
  const { on, off, rays, spec } = calcificShadowControl(AS, 'plax', 0.23);
  const fundamental = calcificShadowControl(AS, 'plax', 0.23, {}, false);
  assert.deepEqual(on.frame.dopplerTransmission, fundamental.on.frame.dopplerTransmission);
  assert.deepEqual(off.frame.dopplerTransmission, fundamental.off.frame.dopplerTransmission);
  const standard = acquire('plax', AS, 0.23, { spatialCompound: 0.4 });
  assert.deepEqual(on.frame.dopplerTransmission, standard.frame.dopplerTransmission);

  const front: number[] = [], back: number[] = [], recovery: number[] = [], loss: number[] = [];
  const texture: number[] = [];
  const dr = spec.depthCm / spec.samples;
  const excessDb = (i: number) => 20 * Math.log10(off.frame.transmission[i]! / on.frame.transmission[i]!);
  for (const { li, start, last } of rays) {
    const hits: number[] = [];
    for (let j = start; j <= last; j++) {
      const i = li * spec.samples + j;
      if (on.frame.structure[i] !== Structure.AorticValve) continue;
      hits.push(i);
      // Exclude the cusp edges. Measure residual fine texture within the deposit.
      if (on.frame.structure[i - 1] === Structure.AorticValve && on.frame.structure[i + 1] === Structure.AorticValve)
        texture.push(Math.abs(on.u8[i]! - 0.5 * (on.u8[i - 1]! + on.u8[i + 1]!)));
    }
    // Two distinct cusp intersections with a resolved gap on the same ray.
    const split = hits.findIndex((i, k) => k >= 3 && k <= hits.length - 3 && (i - hits[k - 1]!) * dr >= 0.45);
    if (split < 0) continue;
    // The exclusive pencil prefix at the posterior face has yet to cross that deposit.
    loss.push(excessDb(hits[split]!) - excessDb(hits[0]!));
    for (const i of hits.slice(0, split)) front.push(on.u8[i]!);
    for (const i of hits.slice(split)) {
      back.push(on.u8[i]!);
      recovery.push(off.u8[i]! - on.u8[i]!);
    }
  }
  assert.ok(loss.length >= 8 && median(loss) > 16, 'weak attenuation between the two cusp faces');
  assert.ok(median(front) > 155 && median(front) - median(back) > 55 && Math.max(...back) < 225);
  assert.ok(median(recovery) > 80, 'removing the mineral should restore the posterior cusp');
  assert.ok(texture.length >= 300 && texture.reduce((a, b) => a + b, 0) / texture.length > 9);
});

test('Wave 31 · RV blood clears in PLAX and the three PSAX planes without a 4.5 cm step', t => {
  for (const [view, phase] of [['plax', 0], ['psax-mv', 0.62], ['psax-pm', 0.96], ['psax-apex', 0.98]] as const) {
    const { frame, spec, u8 } = acquire(view, NORMAL, phase);
    const { lines, samples, sectorRad, depthCm } = spec, dr = depthCm / samples;
    const blood = (i: number) => frame.tissue[i] === Tissue.Blood &&
      (frame.structure[i] === Structure.RvCavity || frame.structure[i] === Structure.Rvot);
    const pool: number[] = [], inner: number[] = [], proximal: number[] = [], distal: number[] = [];
    for (let i = 0; i < u8.length; i++) {
      if (!blood(i)) continue;
      const r = (i % samples + 0.5) * dr;
      // Exclude one wall resolution cell in both directions, independent of grey.
      const dl = samples * Math.ceil(0.3 * lines / (r * sectorRad)), ds = Math.ceil(0.17 / dr);
      const core = [-dl, 0, dl].every(j => blood(i + j - ds) && blood(i + j) && blood(i + j + ds));
      if (view === 'plax' && core && r >= 4.25 && r < 4.75)
        (r < 4.5 ? proximal : distal).push(u8[i]!);
      if (view === 'plax' && (r < 2.2 || r > 4.2)) continue;
      pool.push(u8[i]!);
      if (core) inner.push(u8[i]!);
    }
    t.diagnostic(view + ' RV core ' + mean(inner).toFixed(1) + ', including interfaces ' + mean(pool).toFixed(1));
    assert.ok(inner.length > 1000 && mean(inner) <= 22);
    if (view === 'plax') {
      assert.ok(pool.length > 5000 && mean(pool) <= 22 && mean(inner) >= 8 && mean(inner) <= 18);
      assert.ok(Math.min(proximal.length, distal.length) > 75 && Math.abs(mean(proximal) - mean(distal)) < 4);
    }
  }
  assert.ok(chestWallPathSurvival(4.5, 1) > 0);
  assert.ok(Math.abs(chestWallPathSurvival(4.499, 1) - chestWallPathSurvival(4.501, 1)) < 0.0002);
});

test('Wave 31 · the correlated chest-wall phase screen is static, patient-specific and shared with WebGL2', () => {
  const { beam, heart, thorax, heartPose, physics, spec } = acquire('plax', NORMAL, 0);
  const packed = allocPacked();
  packScene({ heart, thorax, heartPose, physics }, beam, spec, packed);
  const phase: number[] = [], gain: number[] = [];
  for (let i = 0; i < spec.lines; i++) {
    const a = -spec.sectorRad / 2 + spec.sectorRad * (i + 0.5) / spec.lines;
    const coeff = chestWallScreen(beam, a, thorax.chestWall, physics);
    const offset = PARAM_OFFSET['LINE_SCREEN']! + 2 * i;
    assert.deepEqual([...packed.data.subarray(offset, offset + 2)], coeff);
    assert.deepEqual(chestWallScreen(beam, a, thorax.chestWall, { ...physics, timeS: 14 }), coeff);
    phase.push(Math.atan2(coeff[1], coeff[0]));
    gain.push(20 * Math.log10(Math.hypot(...coeff)));
  }
  const delta = (n: number) => phase.slice(n).reduce((s, x, i) => s + Math.abs(x - phase[i]!), 0) / (phase.length - n);
  assert.ok(delta(1) > 0 && delta(12) > 4 * delta(1));
  assert.ok(Math.max(...gain) - Math.min(...gain) > 0.8);
  assert.notDeepEqual(chestWallScreen(beam, 0, thorax.chestWall, physics),
    chestWallScreen(beam, 0, thorax.chestWall, { ...physics, seed: physics.seed + 1 }));
  const aligned = pleuralMultiple(6, 2, 0.5, 1);
  assert.equal(pleuralApertureEcho(6, 2, 0.5, 1, 0, 0), aligned);
  const oblique = (r: number) => pleuralApertureEcho(r, 2, 0.5, 1, 0.65, 0.3);
  assert.ok(oblique(6) < 0.5 * aligned && oblique(5.97) > oblique(6.03));
});
