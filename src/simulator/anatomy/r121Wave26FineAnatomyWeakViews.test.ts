import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test, type TestContext } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { fastAtan2 } from '@/core/noise';
import { atrialReferenceHeart, anchorsCached } from '@/simulator/anatomy/anchors';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure as S, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, nudgedControl, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';

import { aorticWallOffsetCm, rootRadiusAt, ROOT_SINUS_T, ROOT_STJ_T } from './aorticValve';
import { atrialScale, laWallOf } from './classify/atria';
import { hepaticConfluence } from './classify/atriaVessels';
import { LV_TWIST_APEX_RAD, LV_TWIST_BASE_RAD, LV_TWIST_REF_RADIAL_STRAIN } from './classify/leftVentricle';
import { atrialShoulderOffset, laRoofShoulder } from './laGeometry';
import { lvApicalTaper, lvCavitySdf } from './lvShape';
import { lvCrest, lvTrabecularRelief, papillaryShoulder } from './lvWall';
import { mitralCurtainReach } from './mitralJunction';
import { mitralHingeZ } from './mitralValve';
import { pulmonaryVeinSegment, rightInferiorVeinX } from './pulmonaryVeins';
import { rvCrescent, rvHelixDeg, rvSeptomarginalInset, rvStrand, rvStrandPair, rvTrabecularDepth, rvTrabecularInset } from './rv';
import { vascularParentWeight } from './vascularTube';
import { GLSL_COMMON } from '../renderer/gpu/glslCommon';
import { GLSL_HEART } from '../renderer/gpu/glslHeart';
import { glslMirrors } from '../renderer/gpu/shaderMirrors';

const normal = 'normal-excellent-window';

// Midpoint voxels in the heart frame, including both outflow and apical margins.
// As in measureModel, count LV papillary muscle and RVOT in the respective
// ventricular volumes. Also integrate the LV blood alone to catch overgrown bases.
function counts(id: string, end: boolean) {
  const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const phase = end ? tables.endSystoleS / tables.rrS : 0;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const n = new Uint32Array(64), q = makeSample();
  for (let i = -60; i < 34; i++)
    for (let j = -48; j < 48; j++)
      for (let k = -56; k < 70; k++)
        if (classifyHeart(heart, hp, (i + 0.5) * 0.16, (j + 0.5) * 0.16, (k + 0.5) * 0.16, q))
          n[q.structure]!++;
  return [n[S.LvCavity]! + n[S.PapillaryMuscle]!, n[S.RvCavity]! + n[S.Rvot]!,
    n[S.LaCavity]!, n[S.RaCavity]!, n[S.LvCavity]!];
}

function registrationDigest() {
  const digest = createHash('sha256'), q = makeSample();
  const data = new Float64Array(12);
  for (const c of CASE_INPUTS) {
    const { heart, tables } = buildCaseModels(loadCaseById(c.id), REST_PATIENT);
    const ref = atrialReferenceHeart(heart);
    assert.equal(ref.atrialVolumeReference, true);
    const a = anchorsCached(ref);
    digest.update(JSON.stringify([c.id, ref.raBodyScale, a.laR, a.laCenter, a.laCentroid, a.raR, a.raCenter]));
    for (const phase of [0, tables.endSystoleS / tables.rrS, 0.52]) {
      const hp = computeHeartPose(ref, cycleStateAt(tables, phase));
      for (let i = 1; i <= 4096; i++) {
        const x = (i * 137 % 4099) / 4099 * 13 - 8;
        const y = (i * 571 % 4099) / 4099 * 11 - 6;
        const z = i / 4096 * 16 - 7;
        if (!classifyHeart(ref, hp, x, y, z, q)) { digest.update('miss'); continue; }
        data.set([q.structure, q.tissue, q.segment, q.sdf, q.nx, q.ny, q.nz, q.mx, q.my, q.mz, q.transmural, q.scar]);
        digest.update(data);
      }
    }
  }
  return digest.digest('hex');
}

const ph = 'pulmonary-hypertension-rv';

// Measured under f8a201e with the identical lattice, pose and classifier.
// The last column counts blood only, not the papillary muscles.
test('26A/B · chamber occupancy within 1% of Wave 25 at both ends of the beat', t => {
  for (const [id, ed, es] of [
    [normal, [28836, 29667, 8684, 8408, 28192], [11228, 13274, 12913, 10926, 10612]],
    [ph, [20511, 40135, 8055, 15096, 20010], [8727, 23625, 11339, 19160, 8319]],
    ['hfref-severe-mr', [64133, 46204, 17946, 12586, 63353], [45779, 30480, 23388, 14160, 44864]],
  ] as const) {
    for (const end of [false, true]) {
      const before = end ? es : ed;
      const n = counts(id, end);
      t.diagnostic(`${id} ${end ? 'ES' : 'ED'} LV/RV/LA/RA/LV blood: ${n.join('/')} × 0.16³ mL`);
      n.forEach((v, i) => assert.ok(Math.abs(v / before[i]! - 1) < 0.01, `${id} ${i}: ${before[i]} → ${v}`));
    }
  }
});

test('26B · Wave 25 CT registration scales, anchors, labels and binary64 samples remain exact', () => {
  assert.equal(registrationDigest(), '9758f1e2255dfede1de1973b0cfbacc606300a20afb6548d0f0fb28a345f83b1');
});

const targets = {
  plax: [S.LvCavity, S.LaCavity, S.Lvot, S.AorticRoot],
  a4c: [S.LvCavity, S.RvCavity, S.RvWall, S.LaCavity, S.RaCavity, S.InteratrialSeptum],
  'rv-focused': [S.RvCavity, S.RvWall, S.RaCavity, S.TricuspidAnnulus],
  a2c: [S.LvCavity, S.LaCavity],
  a5c: [S.Lvot, S.AorticRoot, S.LaCavity, S.AorticValve],
  a3c: [S.Lvot, S.AorticRoot, S.LaCavity, S.AorticValve],
  'psax-av': [S.AorticRoot, S.AorticValve],
  'psax-mv': [S.LvCavity, S.MitralAnterior],
  'psax-pm': [S.LvCavity, S.PapillaryMuscle],
  'psax-apex': [S.LvCavity, S.LvWallSeptal],
  'subcostal-4c': [S.RvCavity, S.LaCavity, S.RaCavity, S.InteratrialSeptum],
  'subcostal-ivc': [S.Ivc, S.RaCavity, S.HepaticVein],
  'suprasternal-arch': [S.AorticArch, S.BrachiocephalicArtery, S.LeftCommonCarotid, S.LeftSubclavian],
};

function sweep(id: string, t: TestContext) {
  const c = loadCaseById(id);
  const resting = buildCaseModels(c, REST_PATIENT);
  const supine = buildCaseModels(c, { ...REST_PATIENT, position: 'subcostal-supine' });
  const q = makeSample();
  for (const [view, structures] of Object.entries(targets)) {
    if (id !== normal && !['a4c', 'rv-focused'].includes(view)) continue;
    const { heart, thorax, tables } = view.startsWith('subcostal') ? supine : resting;
    const control = canonicalControl(getViewTarget(view), heart, thorax);
    for (const phase of [0, tables.endSystoleS / tables.rrS]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      let previous: Uint8Array | undefined;
      const minima = structures.map(() => Infinity);
      let worst = 1;
      for (const tilt of [-4, -2, 0, 2, 4]) {
        const beam = beamFrameFromPose(poseFromControl(thorax, nudgedControl(control, tilt, 0)), 1);
        const mask = new Uint8Array(180 * 160);
        const n = new Uint32Array(64);
        let both = 0, total = 0;
        for (let i = 0; i < 180; i++) {
          const theta = ((i + 0.5) / 180 - 0.5) * Math.PI / 2;
          const u = Math.cos(theta), v = Math.sin(theta);
          for (let j = 0; j < 160; j++) {
            const r = (j + 0.5) * 0.12;
            const p = torsoToHeart(heart.frame, {
              x: beam.origin.x + r * (u * beam.forward.x + v * beam.lateral.x),
              y: beam.origin.y + r * (u * beam.forward.y + v * beam.lateral.y),
              z: beam.origin.z + r * (u * beam.forward.z + v * beam.lateral.z),
            });
            const k = i * 160 + j;
            if (classifyHeart(heart, hp, p.x, p.y, p.z, q) && structures.includes(q.structure)) {
              n[q.structure]!++;
              mask[k] = q.structure;
            }
            if (previous) {
              if (previous[k] || mask[k]) total++;
              if (mask[k] && mask[k] === previous[k]) both++;
            }
          }
        }
        if (previous) worst = Math.min(worst, both / total);
        structures.forEach((s, i) => { minima[i] = Math.min(minima[i]!, n[s]!); });
        previous = mask;
      }
      // At the extremes a thin leaflet or a side branch may leave the
      // plane entirely. The main structure must stay, as must both atria in
      // 4C, the LVOT + root in long axis, and the mid-ventricular papillae.
      const required = ['a4c', 'rv-focused', 'psax-pm', 'subcostal-4c', 'psax-apex'].includes(view)
        ? minima.length : ['plax', 'a2c', 'a3c', 'a5c', 'subcostal-ivc', 'suprasternal-arch'].includes(view) ? 2 : 1;
      const label = `${id} ${view} φ=${phase.toFixed(3)}`;
      assert.ok(minima.slice(0, required).every(n => n > 0), `${label} lost a structure: ${minima}`);
      // Entry/exit of cusps in the short axis gives the lowest overlap.
      const floor = view === 'psax-av' ? 0.14 : view === 'a5c' ? 0.30
        : view === 'subcostal-4c' || view === 'psax-mv' ? 0.45 : 0.68;
      assert.ok(worst > floor, `${label} adjacent overlap ${worst}`);
      t.diagnostic(`${label} minimum same-label intersection / union over 2°: ${worst.toFixed(4)}`);
    }
  }
}

test('26C · acquired sectors remain continuous from −4° to +4° across all 13 planes and PH', t => {
  sweep(normal, t);
  sweep(ph, t);
});

test('26A · positive compact walls with no radial folds or detached free-wall islands', t => {
  const q = makeSample();
  for (const id of [normal, ph, 'inferior-rwma', 'hfref-severe-mr']) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const a = anchorsCached(heart);
    for (const phase of [0, tables.endSystoleS / tables.rrS]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      let minLv = Infinity, minRv = Infinity;
      for (let i = 0; i < 64; i++) {
        const az = i * Math.PI / 32, x = Math.cos(az), y = Math.sin(az);
        for (let j = 0; j < 12; j++) {
          const z = hp.zAnn + (0.55 + 0.037 * j) * hp.lengthNow;
          const crescent = az > a.rvAzA + 0.25 && az < a.rvAzP - 0.25 && z < a.rvApexFrac * heart.lv.lengthCm - 0.55;
          let lv = 0, rv = 0, lvRuns = 0, rvRuns = 0, last = 0;
          for (let k = 0; k < 260; k++) {
            const r = k * 0.03;
            const s = classifyHeart(heart, hp, x * r + hp.swingX, y * r, z, q) ? q.structure : S.None;
            // A papillary insertion can interrupt the RvWall label. It is
            // contiguous muscle, but does not count toward compact thickness.
            if (s === S.RvPapillary && last === 2) continue;
            const layer = s >= S.LvWallSeptal && s <= S.LvApex ? 1 : s === S.RvWall ? 2 : 0;
            if (layer === 1) {
              lv++;
              if (last !== 1) lvRuns++;
            }
            // The crescent has a septal and a free face. Measure the latter.
            if (layer === 2) {
              if (last !== 2) { rvRuns++; rv = 0; }
              rv++;
            }
            last = layer;
          }
          assert.equal(lvRuns, 1, `${id} az=${az}, z=${z}`);
          minLv = Math.min(minLv, lv);
          if (crescent) {
            assert.ok(rvRuns >= 1 && rvRuns <= 2, `${id} az=${az} z=${z}: ${rvRuns} RV faces`);
            minRv = Math.min(minRv, rv);
          }
        }
      }
      assert.ok(minLv > 0 && minRv > 0 && Number.isFinite(minRv));
      t.diagnostic(`${id} φ=${phase.toFixed(3)} min LV/RV: ${(minLv * 0.3).toFixed(1)}/${(minRv * 0.3).toFixed(1)} mm`);
    }
  }
});

test('26A · finite material ridges have no repeated sectors, angular seam or apical notch', () => {
  assert.equal(lvCrest(0, 1, 3), 0);
  assert.equal(lvCrest(0.9, 0, 3), 0);
  assert.equal(rvStrand(7, 0, 1.4), 0);
  for (const side of ['lv', 'rv']) {
    const depth = (az: number) => side === 'lv'
      ? lvTrabecularRelief(az, -1.4, 0.82, 0) : rvTrabecularDepth(6.1, 8, az);
    assert.ok(Math.abs(depth(-Math.PI) - depth(Math.PI)) < 1e-12);
    for (const n of [2, 3, 5, 6, 8, 10, 13, 14]) {
      let delta = 0;
      for (let i = 0; i < 360; i++) {
        const a = i * Math.PI / 180;
        delta += Math.abs(depth(a) - depth(a + 2 * Math.PI / n));
      }
      assert.ok(delta / 360 > 0.02, `${side} repeats every 1/${n} turn`);
    }
  }
  assert.equal(lvTrabecularRelief(0.3, 0, 1, 0.4), 0);
  assert.equal(lvApicalTaper(1.2, 1, 1), 0);
  assert.ok(lvApicalTaper(0, 0.65, 1) < 0 && lvApicalTaper(0, 0.86, 1) > 0);
  assert.ok(papillaryShoulder(0.55, 0.05, 0) > 0.1);
  assert.equal(papillaryShoulder(0.33, 0.05, 0), 0);
  for (let i = 1; i < 100; i++) {
    const width = i / 100;
    const d = rvTrabecularInset(6, 8, Math.PI, width, 1);
    assert.ok(d >= 0 && d + rvSeptomarginalInset(0.56, Math.PI, width) < width);
  }
});

test('26A · a moving ray recovers the same LV relief after untwisting and rescaling', t => {
  const { heart, tables } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const poses = [0, 0.21, tables.endSystoleS / tables.rrS, 0.68].map(phase =>
    computeHeartPose(heart, cycleStateAt(tables, phase)));
  const q = makeSample();
  let maxError = 0, peak = 0;
  for (const f of [0.73, 0.79, 0.86]) {
    for (let i = 0; i < 96; i++) {
      const d = poses.map(hp => {
        const twist = Math.max(0, (1 - hp.radialScale) / LV_TWIST_REF_RADIAL_STRAIN);
        const angle = i * Math.PI / 48 + twist * ((1 - f) * LV_TWIST_BASE_RAD + f * LV_TWIST_APEX_RAD);
        const x = 0.6 * hp.radialScale * Math.cos(angle), y = 0.6 * hp.radialScale * Math.sin(angle);
        const z = hp.zAnn + f * hp.lengthNow;
        assert.ok(classifyHeart(heart, hp, x + hp.swingX, y, z, q) && q.structure === S.LvCavity);
        return (q.sdf - lvCavitySdf(hp.prof, heart.lv.shape.ratio, x, y, z)) / hp.radialScale;
      });
      peak = Math.max(peak, d[0]!);
      maxError = Math.max(maxError, Math.max(...d) - Math.min(...d));
    }
  }
  t.diagnostic(`peak ${peak * 10} mm, material drift ${maxError * 10} mm`);
  assert.ok(peak > 0.1 && maxError < 0.0005);
});

test('26A · RV ridge normals agree with an independent 8 µm distance stencil', t => {
  const q = makeSample(), probe = makeSample(), rv = new Float64Array(3);
  for (const id of [normal, ph]) {
    const { heart, tables, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const a = anchorsCached(heart);
    let worst = 0, n = 0;
    for (const view of ['a4c', 'rv-focused']) {
      const control = canonicalControl(getViewTarget(view), heart, thorax);
      for (const tilt of [-4, 0, 4]) {
        const beam = beamFrameFromPose(poseFromControl(thorax, nudgedControl(control, tilt, 0)), 1);
        for (const phase of [0, tables.endSystoleS / tables.rrS, 0.72]) {
          const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
          const sdf = (x: number, y: number, z: number) =>
            classifyHeart(heart, hp, x, y, z, probe) && probe.structure === S.RvWall ? probe.sdf : NaN;
          for (let i = 0; i < 192; i += 2) {
            const az = ((i + 0.5) / 192 - 0.5) * Math.PI / 2;
            for (let j = 0; j < 320; j += 2) {
              const r = (j + 0.5) * 18 / 320;
              const pos = (k: 'x' | 'y' | 'z') => beam.origin[k] +
                r * (Math.cos(az) * beam.forward[k] + Math.sin(az) * beam.lateral[k]);
              const { x, y, z } = torsoToHeart(heart.frame, { x: pos('x'), y: pos('y'), z: pos('z') });
              if (!classifyHeart(heart, hp, x, y, z, q) || q.structure !== S.RvWall) continue;
              rvCrescent(heart, hp, a, x - hp.swingX, y, z, fastAtan2(y, x - hp.swingX), rv);
              if (rv[0]! >= 0) continue;
              const h = 0.0008;
              const dx = sdf(x + h, y, z) - sdf(x - h, y, z);
              const dy = sdf(x, y + h, z) - sdf(x, y - h, z);
              const dz = sdf(x, y, z + h) - sdf(x, y, z - h);
              const len = Math.hypot(dx, dy, dz);
              if (!Number.isFinite(len)) continue; // stencil crossed a tissue boundary
              const dot = (q.nx * dx + q.ny * dy + q.nz * dz) / len;
              worst = Math.max(worst, Math.acos(Math.min(1, Math.max(-1, dot))) * 180 / Math.PI);
              n++;
            }
          }
        }
      }
    }
    t.diagnostic(`${id}: ${n} RV ridge normals, maximum error ${worst.toFixed(4)}°`);
    assert.ok(n > 300 && worst < 5);
  }
});

test('26B · all four ostia keep a patent centreline through the septal turn', () => {
  const seg = new Float64Array(6), q = makeSample();
  for (const c of CASE_INPUTS) {
    const { heart, tables } = buildCaseModels(loadCaseById(c.id), REST_PATIENT);
    const a = anchorsCached(heart);
    for (const phase of [0, tables.timings.ejectionEndS / tables.rrS, 0.52]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const top = a.laCenter.z - a.laR.z, bottom = hp.zAnn + 0.25;
      const bo = atrialScale(hp.laBooster, a.laReservoir, hp.state.contraction);
      for (let vein = 0; vein < 4; vein++) {
        pulmonaryVeinSegment(vein, a.laCenter, a.laR, bo, (top + bottom) / 2, (bottom - top) / 2,
          seg, laWallOf(a), false, 1 - 1 / (1 + 2 * heart.anatomy.pericardium.effusionCm));
        for (let k = 0; k <= 30; k++) {
          const at = (i: number) => seg[i]! + k / 30 * (seg[i + 3]! - seg[i]!);
          assert.ok(classifyHeart(heart, hp, at(0) + hp.swingX, at(1), at(2), q) && q.tissue === Tissue.Blood,
            `${c.id} φ=${phase} vein ${vein} at ${k}/30: ${q.structure}`);
        }
      }
    }
  }
});

test('26C · sinus shoulders preserve opposite diameters and the LVOT joins the annulus', () => {
  const { heart, tables } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const p = computeHeartPose(heart, cycleStateAt(tables, 0.25)).valves.root;
  const offset = (t: number, az: number) => aorticWallOffsetCm(p.avR, p.sinusR, p.count, t, az);
  let max = 0;
  for (let i = 0; i < 360; i++) {
    const az = i * Math.PI / 180;
    const d = offset(ROOT_SINUS_T, az);
    max = Math.max(max, Math.abs(d));
    assert.ok(Math.abs(d + offset(ROOT_SINUS_T, az + Math.PI)) < 1e-12);
    assert.equal(offset(-0.5, az), 0);
    assert.equal(offset(ROOT_STJ_T, az), 0);
    assert.ok(Math.abs(rootRadiusAt(p, -1e-8, az) + offset(-1e-8, az) - p.avR) < 1e-6);
  }
  assert.ok(max > 0.01 && max < 0.04);
});

test('26C · anterior mitral hinge reaches its supporting tissue between angular samples', t => {
  const { heart, tables } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const q = makeSample();
  let supported = 0;
  for (const phase of [0, 0.05, 0.12, 0.2, 0.3, 0.36, 0.5, 0.67, 0.8, 0.95]) {
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const mv = hp.valves.mitral;
    // Offset the rays from both the main table and the anterior midpoints.
    for (let i = 0; i < 80; i++) {
      const angle = (-49.7 + 1.25 * i) * Math.PI / 180;
      const u = Math.sin(angle), v = Math.cos(angle);
      const dx = mv.ux * v - mv.uy * u, dy = mv.uy * v + mv.ux * u;
      const r = Math.min(mv.R, mv.D / v);
      const x = mv.cx + r * dx, y = mv.cy + r * dy, z = mitralHingeZ(x, y, mv);
      let gap = 0;
      for (let k = 0; k < 130; k++) {
        const d = k * 0.01;
        if (!classifyHeart(heart, hp, x + hp.swingX + dx * d, y + dy * d, z - mv.saddle * d / mv.R, q)) break;
        if (q.structure === S.MitralAnnulus || q.structure === S.AortomitralCurtain || q.tissue === Tissue.Valve) continue;
        if (q.tissue === Tissue.Myocardium || q.tissue === Tissue.VesselWall || q.tissue === Tissue.Fibrous) {
          supported++;
          assert.equal(gap, 0, `φ=${phase} θ=${angle}: ${gap / 10} mm before tissue`);
          break;
        }
        // A beam entering the LVOT or root must stay open.
        if (q.structure !== S.LaCavity && q.structure !== S.LvCavity) break;
        gap++;
      }
    }
  }
  t.diagnostic(`${supported} supported rays out of 800`);
  assert.ok(supported > 450);
});

test('26 · evaluate the GLSL functions themselves at material and junction samples', () => {
  const mirrors = glslMirrors([GLSL_COMMON, GLSL_HEART]);
  const check = (cpu: (...args: number[]) => number, ...args: number[]) => {
    const fn = mirrors.find(m => m.glslName === cpu.name);
    assert.ok(fn?.glsl, fn?.reason ?? cpu.name);
    const delta = Math.abs(Number(fn.glsl(...args)) - cpu(...args));
    assert.ok(delta < 1e-10, `${cpu.name}(${args}) Δ=${delta}`);
  };
  for (let i = 0; i <= 100; i++) {
    const t = i / 100, az = (2 * t - 1) * Math.PI, f = 0.36 + 0.64 * t;
    check(lvCrest, az, t - 0.5, 3.3);
    check(lvApicalTaper, az, f, 0.78);
    check(lvTrabecularRelief, az, 8.6 * (f - 1), f, 0.26);
    check(papillaryShoulder, f, 0.5 * t, t - 0.5);
    check(rvStrand, i % 15, t - 0.5, f);
    check(rvStrandPair, az, f, 2.85, 15);
    check(rvTrabecularDepth, 8 * f, 8, az);
    check(rvTrabecularInset, 8 * f, 8, az, t, 0.82);
    check(rvSeptomarginalInset, f, Math.PI + (t - 0.5) * 0.2, t);
    check(mitralCurtainReach, 0.05, 0.19, 0.14, t);
    check(rvHelixDeg, t);
    check(atrialShoulderOffset, 2 * t - 1, f);
    check(laRoofShoulder, t, -0.4);
    check(rightInferiorVeinX, t - 1, -0.9);
    check(hepaticConfluence, t - 0.4, 0.5 - t);
    check(aorticWallOffsetCm, 1.2, 1.55, 3, 2.3 * t - 0.2, az);
    check(vascularParentWeight, t - 0.4, 0.5 - t, 0.24);
  }
});
