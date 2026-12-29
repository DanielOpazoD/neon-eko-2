import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { aorticOutwardNodule, AV_PHI0 } from '@/simulator/anatomy/aorticValve';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { hepaticConfluence, ivcDistance } from '@/simulator/anatomy/classify/atriaVessels';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { anchorsCached, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { IAS_FOSSA_DESCENT_SHARE } from '@/simulator/anatomy/laGeometry';
import { mitralAnnulusDistance, MITRAL_ANNULUS_RADIUS_CM } from '@/simulator/anatomy/mitralValve';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { sdCapsule } from '@/simulator/anatomy/sdf';
import { PORTAL_TRIAD_CUFF_CM, PORTAL_TRIADS_CM } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { calcificRelief } from '@/simulator/anatomy/valveMineral';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import {
  atrialMyoShadowGain, fossaEchoGain, harmonicMineralFill, lvLocalTransmission,
  pleuralHaze, retroAtrialGain, secFilaments, secVentricularGain, septalDisarrayDb,
} from '@/simulator/renderer/acoustic/acoustics';
import { calcificShadowControl, median } from '@/simulator/renderer/calcificShadowControl.testSupport';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN, GLSL_PASS_B_MAIN, GLSL_PASS_L_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeChamberStasis, scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type AcquisitionSettings } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

const NORMAL = 'normal-excellent-window';

function acquire(view: string, id: string, phase: number, overrides: Partial<AcquisitionSettings> = {},
  suppressSec = false, patient = REST_PATIENT) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, patient);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  const control = canonicalControl(getViewTarget(view), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, ...overrides };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const physics = scenePhysicsFor(c, acq, { timeS: phase * 60 / c.rhythm.heartRateBpm });
  if (suppressSec) physics.secLa = physics.secLv = 0;
  const scene = { heart, thorax, heartPose, physics };
  new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
  const u8 = new Uint8ClampedArray(frame.amplitude.length);
  applyConsole(frame, acq, createConsoleState(c.seed), u8);
  return { ...scene, frame, u8, spec, beam };
}

function mean(v: number[]) {
  assert.ok(v.length > 0);
  return v.reduce((sum, x) => sum + x, 0) / v.length;
}

// Read the moving material at the same polar sample as the displayed echo.
function materialAt(a: ReturnType<typeof acquire>) {
  const { samples, lines, depthCm, sectorRad } = a.spec;
  const { origin, forward, lateral } = a.beam;
  const classify = sceneClassifier(a), q = makeSample();
  return (i: number) => {
    const r = (i % samples + 0.5) * depthCm / samples;
    const angle = ((Math.floor(i / samples) + 0.5) / lines - 0.5) * sectorRad;
    const at = (k: 'x' | 'y' | 'z') => origin[k] + r * (Math.cos(angle) * forward[k] + Math.sin(angle) * lateral[k]);
    classify(at('x'), at('y'), at('z'), q);
    return q;
  };
}

test('Wave 40 · the moving fossa fades against its limbus in A4C and remains bright subcostally', t => {
  function septum(view: string, phase: number) {
    const a = acquire(view, NORMAL, phase);
    const anchors = anchorsCached(a.heart), sample = materialAt(a);
    const fossa: number[] = [], rim: number[] = [];
    for (let i = 0; i < a.u8.length; i++) {
      if (a.frame.structure[i] !== Structure.InteratrialSeptum) continue;
      const q = sample(i);
      const radius = Math.hypot((q.my - anchors.fossaY) / 0.6,
        (q.mz - anchors.fossaZ - IAS_FOSSA_DESCENT_SHARE * a.heartPose.zAnn) / 0.7);
      if (radius < 1) fossa.push(a.u8[i]!);
      if (radius > 1.5) rim.push(a.u8[i]!);
    }
    assert.ok(fossa.length >= 15 && rim.length >= 40, view + ' IAS undersampled');
    return { fossa: median(fossa), rim: median(rim) };
  }
  for (const phase of [0, 0.36]) {
    const apical = septum('a4c', phase), sub = septum('subcostal-4c', phase);
    const drop = 1 - apical.fossa / apical.rim;
    t.diagnostic(JSON.stringify({ phase, apical, sub, drop }));
    assert.ok(apical.fossa <= 45 && apical.rim >= 85 && drop >= 0.5 && drop <= 0.75);
    assert.ok(sub.fossa > 110);
  }
});

test('Wave 40 · SEC forms bright and dark lanes spanning 1.5 cm in slow blood', t => {
  assert.deepEqual(computeChamberStasis(loadCaseById(NORMAL)), { secLv: 0, secLa: 0 });
  for (const [view, id, phase, chamber] of [
    ['a4c', 'hfref-severe-mr', 0.25, Structure.LvCavity],
    ['plax', 'mitral-stenosis-severe', 0.66, Structure.LaCavity],
  ] as const) {
    const { frame, u8, spec } = acquire(view, id, phase);
    const off = acquire(view, id, phase, {}, true);
    // Average the paired SEC increment along 1.5 cm × three rays. Reject the
    // entire strip if it crosses a wall, a leaflet or another chamber.
    const dr = spec.depthCm / spec.samples, half = Math.ceil(0.75 / dr);
    const lane = (i: number) => {
      let sum = 0;
      for (let k = -half; k <= half; k++) for (let ray = -1; ray <= 1; ray++) {
        const j = i + k + ray * spec.samples;
        if (frame.structure[j] !== chamber) return NaN;
        sum += u8[j]! - off.u8[j]!;
      }
      return sum / (3 * (2 * half + 1));
    };
    const contrasts: number[] = [];
    for (let i = 0; i < u8.length; i++) {
      if (frame.structure[i] !== chamber) continue;
      const r = (i % spec.samples + 0.5) * dr;
      if (r < 4.5 || r > 12.5) continue;
      const separation = Math.ceil(1.5 * spec.lines / (r * spec.sectorRad));
      const contrast = Math.abs(lane(i) - lane(i + separation * spec.samples));
      if (Number.isFinite(contrast)) contrasts.push(contrast);
    }
    t.diagnostic(id + ' 1.5 cm lane contrast p50 ' + median(contrasts).toFixed(2));
    assert.ok(contrasts.length > 500 && median(contrasts) > 13);
  }
});

test('Wave 40 · A4C mid-basal dropout, weak lateral lung texture and retro-atrial peak', t => {
  // A weak patch loses pressure only at a grazing interface. Even in
  // short axis this must vary along the endocardium, sparing mid-wall.
  for (const axial of [0, 0.8, 1]) {
    for (const relativeThickness of [0.23, 0.29, 0.36]) {
      const gain = (incidence: number, u: number, patch: number) =>
        lvLocalTransmission(incidence, axial, u, 1, 0.6, patch, relativeThickness);
      assert.ok(gain(0, 0.04, 0.2) < 0.8 * gain(0, 0.04, 0.8));
      assert.equal(gain(0, 0.5, 0.2), gain(0, 0.5, 0.8));
      assert.equal(gain(1, 0.04, 0.2), 1);
    }
  }
  const { tables } = buildCaseModels(loadCaseById(NORMAL), REST_PATIENT);
  // At TVC both AV valves have reached apposition in the four-chamber image.
  for (const phase of [tables.timings.tvcS / tables.rrS, 0.36]) {
    const { frame, u8, spec } = acquire('a4c', NORMAL, phase);
    const { samples, lines, depthCm, sectorRad } = spec;
    const dr = depthCm / samples;
    const blood: number[] = [], lung: number[] = [], lateral: number[] = [], septal: number[] = [], floor: number[] = [];
    for (let li = 0; li < lines; li++) {
      let atrium = 0, entry = Infinity, transmission = 0;
      for (let si = 0; si < samples; si++) {
        const i = li * samples + si, r = (si + 0.5) * dr;
        const st = frame.structure[i], seg = frame.segment[i]!;
        if ([5, 6, 11, 12].includes(seg)) lateral.push(u8[i]!);
        if ([2, 3, 8, 9].includes(seg)) septal.push(u8[i]!);
        if (st === Structure.LaCavity) atrium = r;
        // Include the wall, sac, fat AND pleural PSF behind the LA on the same ray.
        if (atrium && r > 10 && r > atrium && r < atrium + 2) floor.push(u8[i]!);
        if (entry === Infinity && frame.tissue[i] === Tissue.Lung) {
          entry = r;
          transmission = frame.transmission[i]!;
        }
        if (r < 6 || r > 12) continue;
        // Match depths. Select weak paths by pleural transmission, never by brightness.
        if (li > 0.65 * lines && r > entry + 1.5 && transmission < 0.015) lung.push(i);
        if (st !== Structure.LvCavity) continue;
        const axial = Math.ceil(0.65 / dr), angular = samples * Math.ceil(0.65 * lines / (r * sectorRad));
        if ([-angular, 0, angular].every(dl => [-axial, 0, axial].every(ds =>
          frame.structure[i + dl + ds] === Structure.LvCavity))) blood.push(i);
      }
    }
    const stats = (indices: number[]) => {
      assert.ok(indices.length > 800);
      const m = mean(indices.map(i => u8[i]!));
      const sd = Math.sqrt(mean(indices.map(i => (u8[i]! - m) ** 2)));
      const cov = mean(indices.map(i => (u8[i]! - m) * (u8[i + 1]! - m)));
      return { m, sd, cov };
    };
    const lv = stats(blood), haze = stats(lung), ratio = mean(lateral) / mean(septal), peak = Math.max(...floor);
    t.diagnostic(JSON.stringify({ phase, lv, haze, ratio, peak }));
    assert.ok(floor.length > 1000 && peak < 205);
    assert.ok(lateral.length > 1000 && septal.length > 1000 && ratio >= 0.68 && ratio <= 0.84);
    assert.ok(lv.m < 6.5 && haze.m > lv.m + 1.5 && haze.m < 18);
    assert.ok(haze.sd > lv.sd && haze.cov > 1.5 * lv.cov);
  }
});

test('Wave 40 · subcostal grain persists at 2 mm and portal sheaths stand out from liver and lumen', t => {
  for (const view of ['subcostal-4c', 'subcostal-ivc']) {
    const { frame, u8, spec } = acquire(view, NORMAL, 0.98,
      { sectorDeg: 100, depthCm: view === 'subcostal-4c' ? 18 : 16 }, false,
      { ...REST_PATIENT, position: 'subcostal-supine' });
    const liver: number[] = [], cuff: number[] = [], lumen: number[] = [], grain: number[] = [];
    const lag = Math.round(0.2 * spec.samples / spec.depthCm);
    for (let i = 0; i < u8.length; i++) {
      if (frame.structure[i] !== Structure.Liver) continue;
      if (frame.tissue[i] === Tissue.Fibrous) cuff.push(u8[i]!);
      if (frame.tissue[i] === Tissue.Blood) lumen.push(u8[i]!);
      if (frame.tissue[i] !== Tissue.Liver) continue;
      liver.push(u8[i]!);
      if (i % spec.samples >= lag && frame.tissue[i - lag] === Tissue.Liver &&
          frame.structure[i - lag] === Structure.Liver) grain.push(Math.abs(u8[i]! - u8[i - lag]!));
    }
    t.diagnostic(JSON.stringify({ view, grain: mean(grain), cuffPixels: cuff.length,
      cuff: median(cuff), liver: median(liver), lumen: median(lumen) }));
    assert.ok(grain.length > 10000 && mean(grain) > 16.5 && mean(grain) < 22);
    assert.ok(cuff.length > 400 && lumen.length > 200);
    assert.ok(median(cuff) > median(liver) + 25 && median(cuff) > median(lumen) + 35);
  }

  // The nearest approach is the pulmonary hypertension case at left-lateral
  // expiration. Bound the hepatic branch by its widest lumen + wall + bend.
  const { heart, thorax } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const a = anchorsCached(heart), p = a.hvA, q = a.hvB;
  let gap = Infinity;
  for (const [x, y, z, X, Y, Z, radius] of PORTAL_TRIADS_CM) {
    for (let i = 0; i <= 100; i++) {
      const f = i / 100;
      const s = torsoToHeart(heart.frame, {
        x: x + f * (X - x), y: y + f * (Y - y) + thorax.diaphragmRiseCm, z: z + f * (Z - z),
      });
      const ivc = ivcDistance(a, 0, s.x, s.y, s.z) - 0.12;
      const hv = sdCapsule(s.x, s.y, s.z, p.x, p.y, p.z, q.x, q.y, q.z, 0.45 + 0.03 + 0.04);
      gap = Math.min(gap, hepaticConfluence(ivc, hv) - radius - PORTAL_TRIAD_CUFF_CM);
    }
  }
  assert.ok(gap >= 0.75, 'portal sheath clearance ' + gap);
});

test('Wave 40 · disarray adds a bright upper tail and texture inside the hypertrophied septum', t => {
  for (const view of ['plax', 'a3c']) {
    function midwall(id: string) {
      const a = acquire(view, id, 0.98, { sectorDeg: view === 'plax' ? 80 : 100 });
      const sample = materialAt(a), values: number[] = [];
      for (let i = 0; i < a.u8.length; i++) {
        if (a.frame.structure[i] !== Structure.LvWallSeptal || a.frame.tissue[i] !== Tissue.Myocardium) continue;
        const q = sample(i);
        if (q.structure === Structure.LvWallSeptal && q.transmural >= 0.25 && q.transmural <= 0.75) values.push(a.u8[i]!);
      }
      assert.ok(values.length > 800);
      values.sort((x, y) => x - y);
      const m = mean(values);
      return { sd: Math.sqrt(mean(values.map(v => (v - m) ** 2))), p99: values[Math.floor(values.length * 0.99)]! };
    }
    const normal = midwall(NORMAL), hocm = midwall('hocm-sam');
    t.diagnostic(JSON.stringify({ view, normal, hocm }));
    assert.ok(hocm.sd > normal.sd + 4 && hocm.p99 > normal.p99 + 30 && hocm.p99 < 250);
  }
  for (const u of [0, 0.5, 1]) {
    assert.equal(septalDisarrayDb(1, 1, u, 1), 0);
    assert.equal(septalDisarrayDb(2, 1.6, u, 1), 0);
    assert.equal(septalDisarrayDb(2, 2.4, u, 1) > 0, u === 0.5);
  }
});

test('Wave 40 · material facets on stenotic cusps and the posterior annular cross-section', t => {
  const { heart, tables } = buildCaseModels(loadCaseById('hfpef-concentric-lvh'), REST_PATIENT);
  const mv = computeHeartPose(heart, cycleStateAt(tables, 0.22)).valves.mitral;
  // Count local departures from a straight ridge every 4°. A circular MAC has zero.
  const corners = (profile: (phi: number) => number, cm: number) => {
    const p = Array.from({ length: 90 }, (_, i) => profile(i * Math.PI / 45));
    return p.filter((v, i) => Math.abs(v - (p[(i + 89) % 90]! + p[(i + 1) % 90]!) / 2) >= cm).length;
  };
  const as = corners(phi => {
    const q = 3 * (phi - AV_PHI0) / (2 * Math.PI);
    return 0.30 * aorticOutwardNodule(0.72, phi, 3, 2 * Math.abs(q - Math.round(q)));
  }, 0.005);
  const mac = corners(phi => {
    const r = mv.R + 0.18 * Math.cos(phi);
    return mitralAnnulusDistance(mv.cx - r * mv.ux, mv.cy - r * mv.uy, mv.cz + 0.18 * Math.sin(phi),
      mv, MITRAL_ANNULUS_RADIUS_CM, undefined, heart.anatomy.mitral.calcification, 1);
  }, 0.001);
  t.diagnostic(`PLAX mineral profile corners AS ${as}/90, MAC ${mac}/90`);
  assert.ok(as >= 50 && mac >= 12);
  assert.equal(harmonicMineralFill(1, 0), 1);
  assert.ok(harmonicMineralFill(0.25, 0.1) > 1.25 * harmonicMineralFill(0.25, 1));
});

test('Wave 40 · oblique PLAX umbra spans adjacent rays and darkens distal tissue', t => {
  for (const [id, db, width] of [['aortic-stenosis-severe', 20, 9], ['hfpef-concentric-lvh', 6, 4]] as const) {
    const { rays, cells, on, off, medianDb } = calcificShadowControl(id, 'plax', 0.22,
      { tiltDeg: 2, rotationDeg: 3, rockDeg: 2 });
    const dark = rays.filter(r => r.deltaDb >= db);
    const tissue = cells.filter(c => c.deltaDb >= db && on.frame.tissue[c.i] !== Tissue.Blood);
    const drop = median(tissue.map(c => off.u8[c.i]! - on.u8[c.i]!));
    t.diagnostic(`${id} ${medianDb.toFixed(2)} dB, ${dark.length} rays ≥${db} dB, distal drop ${drop}/255`);
    assert.ok(dark.length >= width && dark.every((r, i) => r.li === dark[0]!.li + i));
    assert.ok(drop >= 30 && median(tissue.map(c => on.u8[c.i]!)) < 70);
  }
});

test('Wave 40 · physical samples match the GLSL mirrors and pass wiring', () => {
  const mirrors = glslMirrors([GLSL_COMMON + GLSL_HEART + GLSL_PASS_A_MAIN, GLSL_COMMON + GLSL_PASS_B_MAIN]);
  function check(name: string, cpu: (...args: number[]) => number, ...args: number[]) {
    const fn = mirrors.find(m => m.tsName === name)?.glsl;
    assert.ok(fn, name);
    assert.equal(fn(...args), cpu(...args), name);
  }
  for (const mu of [0, 0.1, 0.25, 0.4, 0.8, 1]) {
    check('fossaEchoGain', fossaEchoGain, 0.15, 0.2, mu * mu);
    check('atrialMyoShadowGain', atrialMyoShadowGain, 0.002, 0.01, 0.94, 0, mu);
    check('lvLocalTransmission', lvLocalTransmission, mu * mu, 0.96, 0.16, 1, 0.48, 0.45, 0.23);
    check('lvLocalTransmission', lvLocalTransmission, mu * mu, 0.96, 0.16, 1, 0.48, 0.45, 0.29);
    check('lvLocalTransmission', lvLocalTransmission, mu * mu, 0.96, 0.16, 1, 0.48, 0.45, 0.36);
    check('retroAtrialGain', retroAtrialGain, 0.04, 0.01, mu, 14, 0.55);
    check('pleuralHaze', pleuralHaze, 9, 6, 0.01, mu, 0.92, -0.3);
    check('pleuralHaze', pleuralHaze, 7.2, 6, 0.01, 0.2, 0.92, -mu);
    check('septalDisarrayDb', septalDisarrayDb, 1.6, 1.92, mu, 0.8);
    check('calcificRelief', calcificRelief, mu, 0.12, 0.18);
    check('harmonicMineralFill', harmonicMineralFill, 0.42, mu);
    check('secVentricularGain', secVentricularGain, mu);
    check('secFilaments', secFilaments, mu, 1.28, 2.57, 0.22, Structure.LaCavity);
    check('secFilaments', secFilaments, mu, 1.28, 2.57, 0.22, Structure.LvCavity);
  }
  for (const pass of [GLSL_PASS_A_MAIN, GLSL_PASS_A_SIDE_MAIN]) {
    for (const name of ['fossaEchoGain', 'lvLocalTransmission', 'septalDisarrayDb', 'PORTAL_CUFF_DIFFUSE'])
      assert.ok(pass.includes(name), name);
  }
  assert.match(GLSL_PASS_A_MAIN, /harmonicMineralFill\(mineralFill, incidence\)/);
  assert.match(GLSL_PASS_L_MAIN, /mineralCm \+= max\(0\.0, -a\.z\) \* dr/);
  assert.match(GLSL_PASS_L_MAIN, /txMineralCm \+= 2\.0 \* \(ceil\(a\.w\) - a\.w\) \* dr/);
  assert.match(GLSL_PASS_B_MAIN, /atrialMyoShadowGain\([^;]+d\.z/);
  assert.match(GLSL_PASS_B_MAIN, /pleuralHaze\(r, qEntryR, qEntryT \/ P\(LINE_DROP_BASE \+ q\), ray\.y, late, longAxisCos\)/);
  assert.match(GLSL_PASS_B_MAIN, /secFilaments\(sx, sy, pH\.z \* SEC_FREQ, bend, sid\)/);
});
