import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { aorticLunuleSweep } from '@/simulator/anatomy/aorticValve';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { rootBend } from '@/simulator/anatomy/classify/root';
import { pulmonaryTrunkDistance } from '@/simulator/anatomy/greatVessels';
import { ROOT_EXCURSION, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { anchorsCached, classifyHeart, computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { lvTrabecularRelief } from '@/simulator/anatomy/lvWall';
import { rvTrabecularDepth } from '@/simulator/anatomy/rv';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure as S, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, framePlaxOutflow, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { arterialWallGain, venousSleeveGain } from '@/simulator/renderer/acoustic/acoustics';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { classifyThorax, cruralSupport, ESOPHAGUS_Z } from '@/simulator/anatomy/thoraxModel';
import { laReservoirSpan } from '@/simulator/anatomy/laGeometry';
import { retrocardiacEchoWeight } from '@/simulator/renderer/acoustic/pleuralBoundary';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_THORAX } from '@/simulator/renderer/gpu/glslThorax';
import { GLSL_PASS_A_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { buildScanLut, computeSectorMapping, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

test('39 · distinct papillary bellies and a true cleft between the PM heads in diastole and systole', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const q = makeSample();
  for (const phase of [0, tables.endSystoleS / tables.rrS]) {
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const p = hp.paps;
    assert.ok(p[10]! > p[2]! + 0.1 && p[13]! > p[5]! + 0.25);
    assert.ok(p[6]! > p[14]! + 0.04 && p[7]! > p[15]! + 0.03);
    const angle = (i: number) => Math.atan2(p[i + 1]!, p[i]!);
    assert.ok(Math.abs(Math.cos(angle(0) - angle(8))) < 0.92);
    // Traverse each head along its own mural tangent, 1 mm below the
    // chordal insertion. Require two substantial lobes separated by blood.
    for (const i of [0, 8]) {
      const a = angle(i), c = Math.cos(a), s = Math.sin(a);
      let section = '';
      for (let k = -20; k <= 40; k++) {
        const x = p[i + 3]! - 0.1 * c - k * 0.025 * s;
        const y = p[i + 4]! - 0.1 * s + k * 0.025 * c;
        classifyHeart(heart, hp, x + hp.swingX, y, p[i + 5]! + 0.10, q);
        section += q.structure === S.PapillaryMuscle ? 'M' : q.structure === S.LvCavity ? 'B' : '-';
      }
      if (i === 0) assert.match(section, /M{18,}/);
      else assert.match(section, /M{6,}B{3,}M{6,}/);
    }
  }
});

test('39 · multiscale endocardial relief, arched RV band and compact apical lumen', t => {
  const { heart, tables, thorax } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
  const q = makeSample();
  const variation = (f: (angle: number) => number) => {
    let total = 0;
    for (let i = 0; i < 360; i++) total += Math.abs(f(i * Math.PI / 180) - f((i + 1) * Math.PI / 180));
    return total;
  };
  const lv = variation(a => lvTrabecularRelief(a, -0.18 * heart.lv.lengthCm, 0.82, 0));
  const rv = variation(a => rvTrabecularDepth(0.74 * heart.lv.lengthCm, heart.lv.lengthCm, a));
  assert.ok(lv > 3.3 && rv > 5.1);
  const bandCentre = (r: number) => {
    let sum = 0, n = 0;
    for (let i = 480; i < 680; i++) {
      classifyHeart(heart, hp, hp.swingX - r, 0.12, i / 100, q);
      if (q.structure === S.ModeratorBand) { sum += i / 100; n++; }
    }
    assert.ok(n > 20);
    return sum / n;
  };
  const bow = bandCentre(4) - (bandCentre(3.4) + bandCentre(4.6)) / 2;
  assert.ok(bow > 0.07 && bow < 0.25);
  const control = canonicalControl(getViewTarget('psax-apex'), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  let area = 0;
  for (let j = 1; j <= 280; j++) {
    for (let i = -100; i <= 100; i++) {
      const p = torsoToHeart(heart.frame, add(beam.origin, add(scale(beam.forward, j * 0.05), scale(beam.lateral, i * 0.05))));
      if (classifyHeart(heart, hp, p.x, p.y, p.z, q) && q.structure === S.LvCavity) area += 0.05 ** 2;
    }
  }
  const diameter = Math.sqrt(4 * area / Math.PI);
  t.diagnostic(JSON.stringify({ lv, rv, bow, diameter }));
  assert.ok(diameter >= 2.4 && diameter <= 2.8);
});

test('39 · PLAX, A3C and A5C carry the open LVOT through a tubular first centimetre past the STJ', t => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const a = anchorsCached(heart);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0.2));
  const at = sceneClassifier({ heart, thorax, heartPose: hp }), hit = makeSample();
  const root = (z: number) => add(add(a.avCenter, { x: hp.swingX, y: 0, z: hp.zAnn * ROOT_EXCURSION }),
    add(scale(a.avAxis, z), scale(a.avBend, rootBend(z))));
  for (const view of ['plax', 'a3c', 'a5c']) {
    const base = canonicalControl(getViewTarget(view), heart, thorax);
    const control = view === 'plax' ? framePlaxOutflow(base) : base;
    const { origin, forward, lateral } = beamFrameFromPose(poseFromControl(thorax, control), 1);
    const project = (p: Vec3) => {
      const d = sub(heartToTorso(heart.frame, p), origin);
      return add(scale(forward, dot(d, forward)), scale(lateral, dot(d, lateral)));
    };
    const axis = sub(project(root(1)), project(root(0)));
    const unit = (d: Vec3) => scale(d, 1 / Math.sqrt(dot(d, d)));
    const across = unit(sub(scale(lateral, dot(axis, forward)), scale(forward, dot(axis, lateral))));
    const patent = (p: Vec3, r: number) => {
      const q = add(origin, add(p, scale(across, r)));
      at(q.x, q.y, q.z, hit);
      assert.ok(hit.tissue === Tissue.Blood && [S.Lvot, S.AorticRoot, S.AscendingAorta].includes(hit.structure),
        `${view} interruption at offset ${r} cm, structure ${hit.structure}`);
    };
    for (let i = -6; i <= 40; i++)
      for (const r of [-0.3, 0, 0.3]) patent(project(root(i * 0.05)), r);

    // Measure in the acquired slice rather than using the model's knot
    // number as a proxy for length or the nominal 3-D tangent as evidence.
    const stj = project(root(2));
    let p = stj, distance = 0;
    for (const knot of hp.aorta.geometry.arch.slice(1)) {
      const v = sub(project(knot.p), p);
      const length = Math.sqrt(dot(v, v));
      const step = Math.min(1 - distance, length);
      for (let j = 1; j <= 10; j++)
        for (const r of [-0.9, 0, 0.9]) patent(add(p, scale(v, step * j / (10 * length))), r);
      p = add(p, scale(v, step / length));
      distance += step;
      if (distance >= 1) break;
    }
    const angle = Math.acos(dot(unit(axis), unit(sub(p, stj)))) * 180 / Math.PI;
    t.diagnostic(`${view} first cm beyond STJ deviates ${angle.toFixed(2)}° from the valve axis`);
    assert.ok(distance >= 1 && angle < 9);
  }
});

test('39 · commissural posts remain fixed, the RPA tapers and arterial echoes fall at grazing incidence', () => {
  assert.ok(aorticLunuleSweep(0.2, 0, 0) > aorticLunuleSweep(0.75, 0, 0));
  assert.equal(aorticLunuleSweep(1, 0, 0), 0);
  assert.equal(aorticLunuleSweep(0.2, 1, 0), 0);
  const { heart } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const a = anchorsCached(heart);
  const radius = (t: number) => {
    const p = add(a.paEnd, scale(sub(a.rpaEnd, a.paEnd), t));
    return -pulmonaryTrunkDistance(a, 0, p.x, p.y, p.z);
  };
  const taper = radius(0.8) / radius(0.3);
  assert.ok(taper > 0.92 && taper < 0.98);
  assert.ok(arterialWallGain(0.05, 0) < 0.5 * arterialWallGain(0.9, 0));
  assert.ok(arterialWallGain(0.05, 1) < arterialWallGain(0.9, 1));
  assert.ok(arterialWallGain(0.9, 1) < arterialWallGain(0.9, 0));
});

test('39 · both commissures enclose a single elongated PSAX-MV orifice through early filling', t => {
  for (const [id, phases, minAspect, low, high] of [
    ['normal-excellent-window', [0.60, 0.61, 0.62], 1.24, 3.8, 4.8],
    ['mitral-stenosis-severe', [0.62, 0.63, 0.64], 1.65, 0.95, 1.42],
  ] as const) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('psax-mv'), heart, thorax)), 1);
    for (const phase of phases) {
      const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const mv = heartPose.valves.mitral;
      const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) };
      const packed = allocPacked();
      packScene(scene, beam, polarSpecFor(DEFAULT_ACQUISITION, 'low'), packed);
      assert.equal(packed.data[PARAM_OFFSET.MVL_FAN_TENSION!], Math.fround(mv.fanTension));
      const classify = sceneClassifier(scene), s = makeSample();
      const origin = sub(heartToTorso(heart.frame, { x: mv.cx + heartPose.swingX, y: mv.cy, z: mv.cz + 1.4 }), beam.origin);
      const cx = dot(origin, beam.lateral), cy = dot(origin, beam.forward);
      // Only actual AML/PML tissue can close this flood. The annulus,
      // ventricular wall and chordae cannot bridge two disconnected arcs.
      const step = 0.025, half = 88, w = 2 * half + 1;
      const seed = half * (w + 1), queue = [seed], seen = new Uint8Array(w * w);
      seen[seed] = 1;
      let sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, n = 0, labels = 0;
      for (const i of queue) {
        const x = i % w - half, y = Math.floor(i / w) - half;
        const u = cx + step * x, v = cy + step * y;
        classify(
          beam.origin.x + beam.lateral.x * u + beam.forward.x * v,
          beam.origin.y + beam.lateral.y * u + beam.forward.y * v,
          beam.origin.z + beam.lateral.z * u + beam.forward.z * v, s,
        );
        if (s.structure === S.MitralAnterior) { labels |= 1; continue; }
        if (s.structure === S.MitralPosterior) { labels |= 2; continue; }
        assert.ok(Math.abs(x) < half && Math.abs(y) < half, `${id} φ=${phase} open commissure`);
        n++; sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y;
        for (const j of [i - 1, i + 1, i - w, i + w]) {
          if (!seen[j]) { seen[j] = 1; queue.push(j); }
        }
      }
      assert.equal(labels, 3);
      xx -= sx * sx / n; yy -= sy * sy / n; xy -= sx * sy / n;
      const trace = xx + yy, delta = Math.hypot(xx - yy, 2 * xy);
      const aspect = Math.sqrt((trace + delta) / (trace - delta)), area = n * step * step;
      // A filled ellipse minimizes the normalized determinant of inertia.
      const deviation = 4 * Math.PI * Math.sqrt(xx * yy - xy * xy) / (n * n) - 1;
      t.diagnostic(`${id} φ=${phase} · ${area.toFixed(3)} cm², axis ratio ${aspect.toFixed(3)}, excess inertia ${deviation.toFixed(3)}`);
      assert.ok(area >= low && area <= high && xx > yy && aspect >= minAspect && deviation < 0.025);
    }
  }
});

const normal = 'normal-excellent-window';
const width = 640, height = 480;

// Same physical fan and launch steering as the survey captures. Retain
// BOTH the detected display and the sample provenance for each pixel.
function sector(view: string, phase: number, id = normal) {
  const c = loadCaseById(id);
  const subcostal = view.startsWith('subcostal');
  const { heart, thorax, tables } = buildCaseModels(c, subcostal
    ? { ...REST_PATIENT, position: 'subcostal-supine' } : REST_PATIENT);
  const base = canonicalControl(getViewTarget(view), heart, thorax);
  const ctrl = view === 'plax' ? framePlaxOutflow(base)
    : view === 'rv-focused' ? focusAnalyticRightVentricle(base, heart, thorax, tables)
    : view === 'a4c' ? steerSectorInPlane(base, -6) : base;
  const beam = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
  const apical = view === 'a4c' || view === 'rv-focused';
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, depthCm: apical || view === 'subcostal-4c' ? 18 : 16,
    sectorDeg: apical || subcostal ? 100 : 80 };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
  new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) },
    beam, spec, phase, frame);
  const gray = new Uint8ClampedArray(frame.structure.length);
  applyConsole(frame, acq, createConsoleState(c.seed), gray);
  const mapping = computeSectorMapping(spec, width, height, false);
  const lut = buildScanLut(spec, mapping), rgba = new Uint8ClampedArray(4 * width * height);
  scanConvertLut(gray, lut, rgba, acq.tintMap);
  const label = new Uint8Array(width * height), tissue = new Uint8Array(width * height);
  const image = new Uint8Array(width * height);
  for (const i of lut.inPix) {
    const j = lut.li[i]! * spec.samples + lut.si[i]!;
    label[i] = frame.structure[j]!;
    tissue[i] = frame.tissue[j]!;
    image[i] = rgba[4 * i]!;
  }
  const area = (s: S) => label.reduce((n, x) => n + Number(x === s), 0) / mapping.pxPerCm ** 2;
  return { image, label, tissue, area, ...mapping };
}

type Sector = ReturnType<typeof sector>;
function quantile(data: number[], p: number) {
  assert.ok(data.length > 0);
  return data.sort((a, b) => a - b)[Math.floor(p * data.length)]!;
}

test('39 · no fibrous oesophageal core or coherent bar behind the aorta and venous sleeves', t => {
  const { thorax } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const q = makeSample();
  let samples = 0;
  // Deliberately cross the core in the open upper mediastinum as well.
  // The launch planes alone rarely intersect oesophagus at all.
  for (let i = -12; i <= 12; i++) for (let j = -6; j <= 6; j++) {
    classifyThorax(thorax, i / 20, 7, ESOPHAGUS_Z + thorax.columnShiftCm + j / 20, q);
    if (q.structure !== S.Esophagus) continue;
    samples++;
    assert.equal(q.tissue, Tissue.Muscle);
  }
  assert.ok(samples > 120);
  // Survey the entire distal stripe, including neighbouring lung pixels.
  // Coordinates in cm relative to the probe, independent of raster pitch.
  for (const [view, phase, x0, x1, y0, y1] of [
    ['a4c', 0, -2.4, 1.05, 15.7, 16.25],
    ['rv-focused', 0, 0.65, 2.1, 15.5, 15.95],
    ['plax', 0.98, 0.68, 1.30, 13.91, 14.26],
  ] as const) {
    const s = sector(view, phase);
    const band: number[] = [];
    for (let i = 0; i < s.image.length; i++) {
      if (s.label[i] === S.Esophagus) assert.notEqual(s.tissue[i], Tissue.Fibrous);
      const x = (i % width - s.apexX) / s.pxPerCm, y = (Math.floor(i / width) - s.apexY) / s.pxPerCm;
      if (x >= x0 && x <= x1 && y >= y0 && y <= y1) band.push(s.image[i]!);
    }
    t.diagnostic(`${view} far-field P90 ${quantile(band, 0.9)}/255`);
    assert.ok(band.length > 60 && quantile(band, 0.9) < 55);
  }
});

// Measure the bright core in displayed grey, allowing a 22-level drop
// from a wall sample. Adjacent fat, sac and pleura count if equally bright.
// Use the shortest chord across the ridge to avoid a grazing-ray bias.
function ridgeMm(s: Sector, wall: S) {
  const chords: number[] = [];
  for (let i = 0; i < s.image.length; i++) {
    if (s.label[i] !== wall || s.image[i]! < 60) continue;
    let shortest = Infinity;
    for (const d of [1, width, width - 1, width + 1]) {
      let n = 1;
      for (const step of [-d, d])
        for (let j = i + step; s.image[j]! >= s.image[i]! - 22; j += step) n++;
      shortest = Math.min(shortest, n * (d === 1 || d === width ? 1 : Math.SQRT2));
    }
    chords.push(shortest * 10 / s.pxPerCm);
  }
  assert.ok(chords.length > 200);
  return quantile(chords, 0.5);
}

test('39 · the left atrial reservoir fills the A4C roof while thin free walls remain visible', t => {
  for (const [id, phase, min] of [[normal, 0, 0.925], [normal, 0.29, 0.95],
    ['mvp-primary-mr', 0.28, 1.4], ['hfref-severe-mr', 0.23, 1.3]] as const) {
    const s = sector('a4c', phase, id);
    const ratio = s.area(S.LaCavity) / s.area(S.RaCavity);
    t.diagnostic(`${id} φ=${phase} LA/RA ${ratio.toFixed(3)}`);
    assert.ok(Number.isFinite(ratio) && ratio >= min && (id !== normal || ratio < 1.15));
    if (phase === 0) {
      for (const wall of [S.LaWall, S.RaWall]) {
        const mm = ridgeMm(s, wall);
        t.diagnostic(`Median wall ${wall} bright core ${mm.toFixed(2)} mm`);
        assert.ok(mm >= 1 && mm <= 3.5);
      }
    }
  }
  const sub = sector('subcostal-4c', 0.59, 'pericardial-effusion-tamponade');
  for (const wall of [S.LaWall, S.RaWall]) assert.ok(ridgeMm(sub, wall) <= 3.5);
});

test('39 · PSAX-AV exposes the lateral RA and the retrohepatic field carries textured soft tissue', t => {
  const { tables } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const { aStartS, aEndS } = tables.timings;
  const a = sector('psax-av', (aStartS + aEndS) / (2 * tables.rrS));
  // The lateral arc follows the RA, including after a change of steering.
  // Cover 8–10 o’clock about the actual right atrial blood centroid.
  let cx = 0, cy = 0, n = 0;
  for (let i = 0; i < a.label.length; i++) {
    if (a.label[i] !== S.RaCavity) continue;
    cx += i % width;
    cy += Math.floor(i / width);
    n++;
  }
  assert.ok(n > 0);
  cx /= n;
  cy /= n;
  const wall: number[] = [];
  for (let i = 0; i < a.label.length; i++) {
    if (a.label[i] !== S.RaWall) continue;
    const angle = Math.atan2(Math.floor(i / width) - cy, cx - i % width);
    if (Math.abs(angle) < Math.PI / 6) wall.push(a.image[i]!);
  }
  t.diagnostic(`PSAX-AV lateral RA median ${quantile(wall, 0.5)}/255`);
  assert.ok(wall.length > 200 && quantile(wall, 0.5) > 30);
  const v = sector('subcostal-ivc', 0.98);
  const soft: number[] = [];
  for (let i = 0; i < v.image.length; i++)
    if (v.tissue[i] === Tissue.Fat && v.label[i] === S.None) soft.push(v.image[i]!);
  assert.ok(v.area(S.RvCavity) < 9 && v.area(S.RaCavity) > 6 && v.area(S.HepaticVein) > 0.45);
  t.diagnostic(`Retrohepatic fat ${(soft.length / v.pxPerCm ** 2).toFixed(1)} cm², P90 ${quantile(soft, 0.9)}`);
  assert.ok(soft.length > 10 * v.pxPerCm ** 2 && quantile(soft, 0.9) >= 22 && quantile(soft, 0.5) < 70);
});

test('39 · executable GLSL and CPU agree at thoracic and atrial transition edges', () => {
  const mirrors = glslMirrors([GLSL_COMMON, GLSL_THORAX, GLSL_PASS_A_MAIN]);
  for (const fn of [retrocardiacEchoWeight, cruralSupport, laReservoirSpan, venousSleeveGain, arterialWallGain]) {
    const m = mirrors.find(g => g.tsName === fn.name);
    assert.ok(m?.glsl, m?.reason ?? fn.name);
    for (let i = -100; i <= 100; i++) {
      const u = i / 100;
      const args = fn === retrocardiacEchoWeight ? [1.4 + u, -0.4, -14.5 + 0.5 * u] as const
        : fn === cruralSupport ? [-3.3 + 3.2 * u, -6, -14 + u] as const
        : [fn === venousSleeveGain ? -4 + 3 * u : u, u * u, 0] as const;
      assert.equal(m.glsl(...args.slice(0, fn.length)), fn(args[0], args[1], args[2]));
    }
  }
});
