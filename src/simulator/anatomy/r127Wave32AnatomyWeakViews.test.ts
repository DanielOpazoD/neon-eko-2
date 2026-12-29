import assert from 'node:assert/strict';
import { test } from 'node:test';
import { frameBus } from '@/app/frameBus';
import { useSimStore } from '@/app/store';
import { spectralCursorForView } from '@/app/store/acquisitionSlice';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimRequest } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { colorBoxForView } from '@/simulator/doppler/color/colorDoppler';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, framePlaxOutflow, nudgedControl, plaxSurveyOffsetDeg, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { rightLungBorderX, rightPleuralTurn, skinZ } from './thoraxModel';
import { rootBend } from './classify/root';
import { lungBoundaryEchoWeight } from '../renderer/acoustic/pleuralBoundary';
import { GLSL_COMMON } from '../renderer/gpu/glslCommon';
import { glslMirrors } from '../renderer/gpu/shaderMirrors';
import { allocPacked, packScene, PARAM_OFFSET } from '../renderer/gpu/paramLayout';
import { ProceduralSliceRenderer } from '../renderer/procedural/sliceRenderer';
import { applyConsole, createConsoleState } from '../renderer/postprocess/consolePipeline';
import { allocPolarFrame, polarSpecFor, DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { anchorsCached, classifyHeart, computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure as S, Tissue } from '@/simulator/anatomy/tissue';

const normal = 'normal-excellent-window';
const ph = 'pulmonary-hypertension-rv';
const tamponade = 'pericardial-effusion-tamponade';

// Resample the acquired sector in millimetres, independent of scan conversion,
// polar density and speckle. Only the displayed fan contributes to planimetry.
function acquire(view: string, phase: number, id: string, framed: boolean) {
  const c = loadCaseById(id);
  const subcostal = view.startsWith('subcostal');
  const patient = subcostal ? { ...REST_PATIENT, position: 'subcostal-supine' as const } : REST_PATIENT;
  const { heart, thorax, tables } = buildCaseModels(c, patient);
  const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
  let control = canonicalControl(getViewTarget(view), heart, thorax);
  if (framed) {
    if (view === 'plax') control = framePlaxOutflow(control);
    if (view === 'a4c' || view === 'a3c') control = steerSectorInPlane(control, -6);
    if (view === 'a5c') control = nudgedControl(control, -3, 0);
    if (view === 'rv-focused') control = focusAnalyticRightVentricle(control, heart, thorax, tables);
  }
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const depthCm = view === 'a4c' || view === 'subcostal-4c' ? 18 : view === 'psax-apex' ? 14 : 16;
  const sectorDeg = subcostal || view.startsWith('a') || view === 'rv-focused' ? 100 : 80;
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, depthCm, sectorDeg };
  const scene = { heart, thorax, heartPose: pose, physics: scenePhysicsFor(c, acq) };
  const classify = sceneClassifier(scene), q = makeSample();
  const { origin: o, lateral: l, forward: f } = beam;
  const at = (x: number, y: number) => {
    classify(o.x + x * l.x + y * f.x, o.y + x * l.y + y * f.y, o.z + x * l.z + y * f.z, q);
    return q;
  };
  const project = (p: Vec3) => {
    const d = sub(heartToTorso(heart.frame, p), o);
    return { x: dot(d, l), y: dot(d, f) };
  };
  const step = 0.05, height = Math.round(depthCm / step), width = height * 2;
  const labels = new Uint8Array(width * height), tissues = new Uint8Array(width * height);
  const slope = Math.tan(sectorDeg * Math.PI / 360);
  for (let j = 1; j < height; j++) {
    const half = Math.floor(Math.min(j * slope, Math.sqrt(height * height - j * j)));
    for (let i = -half; i <= half; i++) {
      const k = j * width + width / 2 + i;
      const hit = at(i * step, j * step);
      labels[k] = hit.structure;
      tissues[k] = hit.tissue;
    }
  }
  const area = (structure: S, tissue?: Tissue) => {
    let n = 0;
    for (let i = 0; i < labels.length; i++)
      if (labels[i] === structure && (tissue === undefined || tissues[i] === tissue)) n++;
    return n * step * step;
  };
  return { heart, thorax, pose, beam, scene, acq, at, area, project, labels, tissues, width, height, step };
}

type Slice = ReturnType<typeof acquire>;
const cache = new Map<string, Slice>();
function slice(view: string, phase: number, id = normal, framed = true) {
  const key = [view, phase, id, framed].join('/');
  if (!cache.has(key)) cache.set(key, acquire(view, phase, id, framed));
  return cache.get(key)!;
}

function bloodPath(s: Slice, start: S, target: S, allowed: S[]) {
  const { labels, tissues, width } = s;
  const seen = new Uint8Array(labels.length);
  const queue: number[] = [];
  for (let i = 0; i < labels.length; i++)
    if (labels[i] === start && tissues[i] === Tissue.Blood) {
      queue.push(i);
      seen[i] = 1;
    }
  let downstream = 0;
  for (let j = 0; j < queue.length; j++) {
    const i = queue[j]!;
    if (labels[i] === target) downstream++;
    for (const k of [i - 1, i + 1, i - width, i + width]) {
      if (seen[k] || tissues[k] !== Tissue.Blood || !allowed.includes(labels[k]!)) continue;
      queue.push(k);
      seen[k] = 1;
    }
  }
  return downstream * s.step ** 2;
}

function depthChord(s: Slice, structure: S) {
  const { width, height, labels, tissues } = s;
  let longest = 0;
  for (let x = 0; x < width; x++) {
    let n = 0;
    for (let j = 0; j < height; j++) {
      const k = j * width + x;
      n = labels[k] === structure && tissues[k] === Tissue.Blood ? n + 1 : 0;
      longest = Math.max(longest, n);
    }
  }
  return longest * s.step;
}

test('32 · autoPlax measures the aortic root and LA on the default 80° survey without widening', () => {
  const c = loadCaseById(normal);
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const probe = framePlaxOutflow(canonicalControl(getViewTarget('plax'), heart, thorax));
  const input = baseInput({ probe });
  assert.equal(input.settings.sectorDeg, 80);
  assert.equal(plaxSurveyOffsetDeg(probe), 20);
  const core = new SimulatorCore(c, input);
  try {
    for (let i = 0; i < 42; i++) core.step(0.032);
    const reply = core.request({ kind: 'autoPlax' });
    assert.ok(reply?.kind === 'autoPlax' && reply.result.ok);
    assert.ok(!reply.result.aorticRootClipped);
    for (const id of ['aortic-root', 'la-ap'])
      assert.ok(reply.result.calipers.some(cal => cal.measurementId === id), id);
  } finally {
    core.dispose();
  }
});

for (const sectorDeg of [80, 100]) test(`32 · the ${sectorDeg}° PLAX survey retains the pleural line without a bright detached second reflection`, t => {
  const c = loadCaseById(normal);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const control = framePlaxOutflow(canonicalControl(getViewTarget('plax'), heart, thorax), sectorDeg);
  const beam = beamFrameFromPose(poseFromControl(thorax, control), 1);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0, depthCm: 16, sectorDeg };
  const spec = polarSpecFor(acq, 'high');
  const frame = allocPolarFrame(spec);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) };
  new ProceduralSliceRenderer().render(scene, beam, spec, 0, frame);
  const gray = new Uint8ClampedArray(frame.tissue.length);
  applyConsole(frame, acq, createConsoleState(0), gray);
  // Follow the same physical rays from +40° on the unsteered axis in both sectors.
  const minTheta = (40 - plaxSurveyOffsetDeg(control)) * Math.PI / 180;
  let rays = 0, primary = 0, maxRepeatGray = 0;
  for (let i = 0; i < spec.lines; i++) {
    const theta = spec.sectorRad * ((i + 0.5) / spec.lines - 0.5);
    if (theta < minTheta) continue;
    const row = i * spec.samples;
    const hit = frame.structure.subarray(row, row + spec.samples).indexOf(S.Lung);
    const range = (hit + 0.5) * spec.depthCm / spec.samples;
    if (range < 6.5 || range > 7.8) continue;
    // Follow each ray's measured pleural crossing and its doubled delay.
    const peak = (j: number) => Math.max(...gray.subarray(row + j - 5, row + j + 6));
    primary += peak(hit);
    maxRepeatGray = Math.max(maxRepeatGray, peak(2 * hit));
    rays++;
  }
  assert.ok(rays >= 10 && primary / rays > 90);
  t.diagnostic(`${rays} pleural rays, maxRepeatGray ${maxRepeatGray}`);
  assert.ok(maxRepeatGray < 60, `deep PLAX pleural multiple reached gray ${maxRepeatGray}`);
});

test('32 · the PLAX survey keeps the anatomical Color rays during preset glide, reset and PISA', async t => {
  const initial = useSimStore.getState();
  const { heart, thorax } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const control = canonicalControl(getViewTarget('plax'), heart, thorax);
  t.mock.method(frameBus, 'request', async (req: SimRequest) =>
    req.kind === 'canonicalControl' ? { kind: req.kind, control } : null);
  const ray = (probe: typeof control, theta: number) => {
    const b = beamFrameFromPose(poseFromControl(thorax, probe), 1);
    return add(scale(b.forward, Math.cos(theta)), scale(b.lateral, Math.sin(theta)));
  };
  const check = (sectorDeg: 80 | 100) => {
    const s = useSimStore.getState();
    const pose = s.presetAnim?.to ?? s.probe;
    const offset = sectorDeg === 80 ? 20 : 10;
    assert.equal(s.settings.sectorDeg, sectorDeg);
    assert.equal(plaxSurveyOffsetDeg(pose), offset);
    const sector = sectorDeg * Math.PI / 180;
    const ref = colorBoxForView('plax', s.settings.depthCm, sector);
    // At 80° only the lower-angle edge runs into the sector's 0.04 rad margin.
    const min = Math.max(ref.boxThetaMinRad, offset * Math.PI / 180 - sector / 2 + 0.04);
    assert.ok(dot(ray(control, min), ray(pose, s.color.boxThetaMinRad)) > 1 - 1e-10, 'boxThetaMinRad');
    assert.ok(dot(ray(control, ref.boxThetaMaxRad), ray(pose, s.color.boxThetaMaxRad)) > 1 - 1e-10, 'boxThetaMaxRad');
  };
  try {
    initial.loadCase(normal);
    for (const sectorDeg of [80, 100] as const) {
      if (sectorDeg === 100) {
        initial.setModality('2d');
        initial.setSettings({ sectorDeg });
      }
      await initial.startPresetView('plax', { byLearner: true });
      check(sectorDeg);
      initial.setModality('color');
      check(sectorDeg);
      initial.tickPresetAnimation(Infinity);
      check(sectorDeg);
      initial.resetColorBox();
      initial.preparePisa(null);
      check(sectorDeg);
    }
    initial.setSettings({ sectorDeg: 60, depthCm: 12 });
    const narrowed = useSimStore.getState();
    const narrowBox = colorBoxForView('plax', 12, Math.PI / 3, 10);
    assert.equal(narrowed.color.boxThetaMinRad, narrowBox.boxThetaMinRad);
    assert.equal(narrowed.color.boxRMaxCm, narrowBox.boxRMaxCm);
    assert.equal(plaxSurveyOffsetDeg(narrowed.probe), 10);
    initial.setSettings({ sectorDeg: 100, depthCm: 16 });
    check(100);
    initial.nudgeProbe({ rotationDeg: 60 });
    const turned = useSimStore.getState();
    const turnedBox = colorBoxForView('plax', 16, Math.PI * 100 / 180, 5);
    assert.ok(Math.abs(turned.color.boxThetaMaxRad - turnedBox.boxThetaMaxRad) < 1e-10);
    initial.nudgeProbe({ rotationDeg: -60 });
    check(100);
    initial.setColor({ boxThetaMinRad: -0.25 });
    initial.setSettings({ sectorDeg: 80 });
    initial.nudgeProbe({ rotationDeg: 15 });
    assert.equal(useSimStore.getState().color.boxThetaMinRad, -0.25);
    initial.nudgeProbe({ rotationDeg: -15 });
    initial.setSettings({ sectorDeg: 100 });
    initial.setModality('2d');
    initial.setModality('color');
    assert.equal(useSimStore.getState().color.boxThetaMinRad, -0.25);
    initial.resetColorBox();
    check(100);
    initial.preparePisa(null);
    check(100);
    // Guided recovery can move the root in either direction. Keep the
    // original reference even if a second adjustment follows a turn.
    const survey = useSimStore.getState().probe;
    const turnedSurvey = nudgedControl(survey, 0, 60);
    const recovered = steerSectorInPlane(turnedSurvey, -14);
    assert.ok(Math.abs(plaxSurveyOffsetDeg(recovered) + 9) < 1e-10);
    assert.ok(Math.abs(plaxSurveyOffsetDeg(nudgedControl(recovered, 0, -60)) - 3) < 1e-10);
    assert.equal(plaxSurveyOffsetDeg(steerSectorInPlane(control, 14)), 14);
    useSimStore.setState({ probe: steerSectorInPlane(survey, 14) });
    initial.resetColorBox();
    const after = useSimStore.getState();
    const rootBox = colorBoxForView('plax', 16, Math.PI * 100 / 180, 24);
    assert.equal(after.color.boxThetaMaxRad, rootBox.boxThetaMaxRad);
    initial.setUi({ reviewMode: true });
    initial.nudgeProbe({ rotationDeg: 20 });
    assert.equal(useSimStore.getState().color.boxThetaMaxRad, rootBox.boxThetaMaxRad);
  } finally {
    useSimStore.setState(initial, true);
  }
});

test('32 · switching from the PLAX survey to M-mode preserves the LV or mitral reference ray', () => {
  for (const id of [normal, 'hocm-sam', 'mitral-stenosis-severe']) {
    const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const base = canonicalControl(getViewTarget('plax'), heart, thorax);
    const survey = framePlaxOutflow(base);
    const ray = (control: typeof base, angle: number) => {
      const beam = beamFrameFromPose(poseFromControl(thorax, control));
      return add(scale(beam.forward, Math.cos(angle)), scale(beam.lateral, Math.sin(angle)));
    };
    assert.equal(plaxSurveyOffsetDeg(base), 0);
    const cursor = spectralCursorForView('m-mode', 'plax', 16, 80 * Math.PI / 180, plaxSurveyOffsetDeg(survey), id);
    assert.equal(cursor.gateDepthCm, 8);
    assert.ok(dot(ray(base, id === normal ? -0.04 : 0.12), ray(survey, cursor.cursorThetaRad)) > 1 - 1e-10, id);
  }
});

test('32 · PLAX has a patent tubular continuation beyond the STJ, including severe AR', t => {
  for (const [id, phase] of [[normal, 0.99], ['aortic-regurgitation-severe', 0.88]] as const) {
    const s = slice('plax', phase, id);
    const path = s.pose.aorta.geometry.arch;
    let distance = 0;
    for (let i = 1; i < path.length && distance < 2.8; i++) {
      const a = s.project(path[i - 1]!.p), b = s.project(path[i]!.p);
      const length = Math.hypot(b.x - a.x, b.y - a.y);
      const n = Math.ceil(length / s.step);
      for (let j = 1; j <= n && distance < 2.8; j++) {
        const x = a.x + (b.x - a.x) * j / n, y = a.y + (b.y - a.y) * j / n;
        assert.ok(Math.hypot(x, y) < s.acq.depthCm && Math.abs(Math.atan2(x, y)) <= Math.PI / 4.5,
          `${id} left sector at ${distance} cm`);
        // The probe must cut lumen, including a 10 mm corridor about the projected axis.
        for (const r of [-0.5, 0, 0.5]) {
          const q = s.at(x - (b.y - a.y) * r / length, y + (b.x - a.x) * r / length);
          assert.ok(q.tissue === Tissue.Blood && (q.structure === S.AscendingAorta || q.structure === S.AorticRoot),
            `${id} obstruction ${distance} cm beyond STJ, offset ${r}, structure ${q.structure}`);
        }
        distance += length / n;
      }
    }
    const desc = depthChord(s, S.DescendingAorta), la = depthChord(s, S.LaCavity);
    t.diagnostic(`${id} · patent ${distance.toFixed(2)} cm, descending/LA ${desc.toFixed(2)}/${la.toFixed(2)} cm`);
    assert.ok(distance >= 2.8 && desc > 0 && desc <= 0.75 * la);
  }
});

test('32 · open LVOT, cusps and connected ascending blood in apical long axes', t => {
  for (const [view, phase, minLa] of [['a5c', 0.29, 5], ['a3c', 0.25, 7]] as const) {
    const s = slice(view, phase);
    const connected = bloodPath(s, S.Lvot, S.AscendingAorta, [S.AorticRoot, S.AscendingAorta]);
    t.diagnostic(`${view} · ascending blood ${connected.toFixed(2)} cm², LA ${s.area(S.LaCavity).toFixed(2)} cm²`);
    assert.ok(connected > 0.8 && connected > 0.95 * s.area(S.AscendingAorta, Tissue.Blood));
    assert.ok(s.area(S.AorticValve) > 0.08 && s.area(S.LaCavity) >= minLa);
    assert.ok(s.area(S.AorticRoot, Tissue.VesselWall) > 0.3);
    if (view === 'a5c') assert.ok(s.area(S.TricuspidValve) > 0.1 && s.area(S.RaCavity) > 5);
  }
});

test('32 · cusps, both sinus walls and the moderator band return echoes in the displayed slice', () => {
  for (const [view, phase] of [['a3c', 0.25], ['a5c', 0.29], ['a4c', 0.97], ['rv-focused', 0.98]] as const) {
    const { scene, beam, acq } = slice(view, phase);
    const spec = polarSpecFor(acq, 'high'), frame = allocPolarFrame(spec);
    new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
    const pixels = new Uint8ClampedArray(frame.tissue.length);
    applyConsole(frame, acq, createConsoleState(0), pixels);
    // Require a return on distinct scan lines. A high-valued individual
    // scatterer cannot by itself establish visibility of a moving wall.
    const echoes = (id: S, threshold: number) => {
      const lines = new Set<number>();
      for (let i = 0; i < pixels.length; i++) {
        if (frame.structure[i] === id && frame.tissue[i] !== Tissue.Blood && pixels[i]! >= threshold)
          lines.add(Math.floor(i / spec.samples));
      }
      return [...lines];
    };
    if (view === 'a4c' || view === 'rv-focused') {
      assert.ok(echoes(S.ModeratorBand, 55).length >= 8, view);
      continue;
    }
    const lumen: number[] = [];
    for (let i = 0; i < pixels.length; i++)
      if (frame.structure[i] === S.AorticRoot && frame.tissue[i] === Tissue.Blood)
        lumen.push(Math.floor(i / spec.samples));
    const mid = lumen.reduce((a, b) => a + b, 0) / lumen.length;
    const walls = echoes(S.AorticRoot, 80);
    assert.ok(walls.filter(i => i < mid).length >= 3 && walls.filter(i => i > mid).length >= 3, view);
    assert.ok(echoes(S.AorticValve, 90).length >= 4 && echoes(S.AscendingAorta, 80).length >= 5, view);
  }
});

test('32 · A4C reservoir proportions, including both ends of the atrial cycle', t => {
  for (const [id, phase, minimum] of [
    [normal, 0.29, 0.85], ['mvp-primary-mr', 0.28, 1.3], ['hfref-severe-mr', 0.23, 1.3],
    ['mitral-stenosis-severe', 0.3, 1.3],
  ] as const) {
    for (const p of [0, phase]) {
      const s = slice('a4c', p, id);
      const ratio = s.area(S.LaCavity) / s.area(S.RaCavity);
      t.diagnostic(`${id} φ=${p} · LA/RA ${ratio.toFixed(3)}`);
      assert.ok(Number.isFinite(ratio) && ratio >= minimum);
    }
  }
});

// Shortest contiguous chord through the same tissue along four diameters.
// Use a percentile to exclude grazing sections at the venous and annular joins.
function wallChord(s: Slice, st: S) {
  const chords: number[] = [];
  const { labels, width, step } = s;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] !== st) continue;
    let shortest = Infinity;
    for (const d of [1, width, width - 1, width + 1]) {
      let n = 1;
      for (const dir of [-d, d])
        for (let k = i + dir; labels[k] === st; k += dir) n++;
      shortest = Math.min(shortest, n * step * (d === 1 || d === width ? 1 : Math.SQRT2));
    }
    chords.push(shortest);
  }
  assert.ok(chords.length > 100);
  return chords.sort((a, b) => a - b)[Math.floor(0.9 * chords.length)]!;
}

test('32 · thin free walls and pressure-dependent leftward septal bow', t => {
  for (const s of [slice('plax', 0.99), slice('a4c', 0, normal), slice('subcostal-4c', 0.59, tamponade)]) {
    for (const st of [S.LaWall, S.RaWall]) {
      if (st === S.RaWall && !s.area(S.RaCavity)) continue;
      const thickness = wallChord(s, st);
      t.diagnostic(`structure ${st} · P90 ${(10 * thickness).toFixed(2)} mm`);
      assert.ok(thickness <= 0.30 + 1e-9);
    }
  }
  const leftFace = (id: string) => {
    const { heart, pose } = slice('a4c', 0, id);
    const a = anchorsCached(heart), q = makeSample();
    for (let dx = 1; dx > -0.4; dx -= 0.005)
      if (classifyHeart(heart, pose, pose.swingX + a.iasX + dx, a.fossaY, a.fossaZ, q) &&
          q.structure === S.InteratrialSeptum) return dx;
    assert.fail('fossa absent');
  };
  const shift = leftFace(ph) - leftFace(normal);
  t.diagnostic(`PH IAS · shift ${shift.toFixed(3)} cm`);
  assert.ok(shift > 0.25);
});

test('32 · the open mitral orifice is wider across the commissures than between the bellies', t => {
  const { labels, width, step } = slice('psax-mv', 0.61);
  const ant = new Map<number, number>(), post = new Map<number, number>();
  for (let i = 0; i < labels.length; i++) {
    const x = i % width, y = Math.floor(i / width);
    if (labels[i] === S.MitralAnterior) ant.set(x, Math.max(ant.get(x) ?? 0, y));
    if (labels[i] === S.MitralPosterior) post.set(x, Math.min(post.get(x) ?? Infinity, y));
  }
  const gaps = [...ant].filter(([x]) => post.has(x)).map(([x, y]) => post.get(x)! - y);
  const across = ant.size * step, depth = Math.max(...gaps) * step;
  t.diagnostic(`PSAX-MV · anterior arc spans ${across.toFixed(2)} cm, maximal leaflet gap ${depth.toFixed(2)} cm`);
  assert.ok(gaps.length * step > 1.6 && depth > 1.5 && across > 1.2 * depth);
});

test('32 · compact apical lumen, A2C appendage and coronary sinus', t => {
  const apex = slice('psax-apex', 0.95).area(S.LvCavity);
  const pm = slice('psax-pm', 0.92).area(S.LvCavity);
  const two = slice('a2c', 0.98);
  t.diagnostic(`apex/mid ${(apex / pm).toFixed(3)}, LAA ${two.area(S.LaAppendage).toFixed(2)} cm², CS ${two.area(S.CoronarySinus).toFixed(2)} cm²`);
  assert.ok(apex > 0 && apex <= 0.45 * pm);
  assert.ok(two.area(S.LaAppendage, Tissue.Blood) > 0.15);
  assert.ok(two.area(S.CoronarySinus, Tissue.Blood) > 0.10 && two.area(S.CoronarySinus, Tissue.VesselWall) > 0.04);
});

/** Eight-connected sections. The border labels let us test attachment even for
 * a thin, obliquely cut muscle at the resolution of the acquired fan. */
function sectionComponents(s: Slice, members: S[]) {
  const { labels, width } = s;
  const visited = new Uint8Array(labels.length);
  const delta = [-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1];
  const groups = [];
  for (let i = 0; i < labels.length; i++) {
    if (visited[i] || !members.includes(labels[i]!)) continue;
    const pixels = [i], border = new Set<S>(), found = new Set<S>();
    visited[i] = 1;
    for (let j = 0; j < pixels.length; j++) {
      const k = pixels[j]!;
      found.add(labels[k]!);
      for (const off of delta) {
        const n = k + off;
        if (n < 0 || n >= labels.length || visited[n]) continue;
        if (!members.includes(labels[n]!)) border.add(labels[n]!);
        else {
          visited[n] = 1;
          pixels.push(n);
        }
      }
    }
    groups.push({ pixels, border, found });
  }
  return groups.sort((a, b) => b.pixels.length - a.pixels.length);
}

test('32C · lateral tricuspid hinge follows the epicardium and the moderator band spans the RV', t => {
  for (const [id, view, phase] of [
    [normal, 'a4c', 0.97], [normal, 'rv-focused', 0.98], [ph, 'a4c', 0.93],
    ['mvp-primary-mr', 'a4c', 0.28], ['hfref-severe-mr', 'a4c', 0.23],
    [ph, 'rv-focused', 0.93], ['hfref-severe-mr', 'rv-focused', 0.23], ['mvp-primary-mr', 'rv-focused', 0.28],
  ] as const) {
    const s = slice(view, phase, id);
    const { at, pose, project, step, beam, thorax } = s;
    const tv = pose.valves.tv;
    const hinge = project({ x: tv.cx - tv.R, y: tv.cy, z: tv.cz });
    // Check the entire lateral silhouette against its local secant across 8 mm.
    const edge: number[] = [], basal: number[] = [];
    let echo = 0, returns = 0;
    for (let j = -30; j <= 30; j++) {
      const y = hinge.y + j * step;
      let left = Infinity, wall = 0;
      for (let i = -50; i <= 50; i++) {
        const x = hinge.x + i * step;
        const q = at(x, y);
        if ([S.RvWall, S.RaWall, S.TricuspidAnnulus, S.Pericardium, S.EpicardialFat].includes(q.structure))
          left = Math.min(left, x);
        if (q.structure === S.RvWall) wall += step;
        // The old spur was also a coherent reflection at the anterior pleural
        // seam outside the wall. Test actual lung samples in the same volume.
        if (q.tissue !== Tissue.Lung || i >= -6) continue;
        const p = add(beam.origin, add(scale(beam.forward, y), scale(beam.lateral, x)));
        const turn = rightPleuralTurn(p.y, skinZ(thorax, p.x, p.y) - p.z - thorax.chestWall);
        if (turn >= 0.018 && Math.abs(p.x - rightLungBorderX(thorax) + turn) < 0.04) {
          returns++;
          echo = Math.max(echo, lungBoundaryEchoWeight(thorax, p.x, p.y, p.z));
        }
      }
      edge.push(left);
      if (j <= -10) basal.push(wall);
    }
    // Both secant endpoints are on the same 0.5 mm grid. Measure in
    // half-steps to avoid rounding a 3 mm deflection above the limit.
    let halfSteps = 0;
    for (let j = 8; j < edge.length - 8; j++)
      halfSteps = Math.max(halfSteps, Math.round((edge[j - 8]! + edge[j + 8]! - 2 * edge[j]!) / step));
    const spike = halfSteps * step / 2;
    const band = sectionComponents(s, [S.ModeratorBand])[0];
    const span = new Set(band?.pixels.map(i => i % s.width)).size * step;
    t.diagnostic(`${id} ${view} spike ${spike.toFixed(2)} cm, band ${span.toFixed(2)} cm, ${returns} seam hits, echo ${echo.toFixed(2)}`);
    assert.ok(halfSteps <= 12 && (id !== normal || returns > 0) && echo <= 0.2);
    if (id === ph) assert.ok(Math.min(...basal) >= 0.55);
    assert.ok(span >= 0.75 && band?.border.has(S.RvWall) && band.border.has(S.RvCavity));
  }
});

test('32C · every papillary section attaches to ventricular myocardium', () => {
  const { tables } = buildCaseModels(loadCaseById(normal), REST_PATIENT);
  const ed = tables.timings.mvcS / tables.rrS;
  for (const s of [slice('rv-focused', ed), slice('rv-focused', ed, normal, false),
    slice('rv-focused', 0.44, normal, false),
    slice('psax-pm', ed), slice('psax-pm', 0.45)]) {
    const muscle = sectionComponents(s, [S.PapillaryMuscle]);
    for (const { border } of muscle)
      assert.ok([S.LvWallAnterior, S.LvWallLateral, S.LvWallInferior, S.LvWallSeptal].some(l => border.has(l)),
        `Detached papillary section at phase ${s.pose.state.phase}, neighbours ${[...border].join(', ')}`);
  }
  assert.ok(slice('psax-pm', ed).area(S.PapillaryMuscle) > 0.5);
});

test('32D · PSAX-AV has a continuous anterior wall and connected right and posterior chambers', () => {
  for (const [id, phase] of [[normal, 0.92], ['aortic-stenosis-severe', 0.27]] as const) {
    const s = slice('psax-av', phase, id);
    const { at, project, heart, step } = s;
    const c = project(anchorsCached(heart).avCenter);
    const ring = [S.RvCavity, S.RvWall, S.Rvot, S.PulmonaryValve, S.PulmonaryArtery,
      S.RaCavity, S.RaWall, S.InteratrialSeptum, S.LaCavity, S.LaWall];
    const connected = sectionComponents(s, ring)[0]!;
    assert.ok(ring.every(l => connected.found.has(l)), `${id} fragmented chamber ring`);
    const septum = sectionComponents(s, [S.InteratrialSeptum])[0]!;
    assert.ok(septum.border.has(S.RaCavity) && septum.border.has(S.LaCavity));
    assert.ok(s.area(S.PulmonaryArtery, Tissue.Blood) > 4 && s.area(S.PulmonaryValve) > 0.1);

    // Rays at the left of the outflow must clear the sternum, then cross
    // the free wall before the infundibulum. Check both the classified wall
    // and its acoustic window, since a precordial shadow can hide a closed wall.
    let complete = 0;
    for (let i = -32; i <= 8; i++) {
      const angle = Math.atan2(c.x, c.y) + i * Math.PI / 180;
      let wall = false;
      for (let r = 0.5; r < c.y; r += step) {
        const q = at(Math.sin(angle) * r, Math.cos(angle) * r);
        if (q.tissue === Tissue.Bone || q.tissue === Tissue.Lung) break;
        if (q.structure === S.RvWall) wall = true;
        if (q.structure === S.RvCavity || q.structure === S.Rvot) {
          if (wall) complete++;
          break;
        }
      }
    }
    assert.ok(complete >= 39, `${id} visible RVOT wall on ${complete}/41 rays`);
  }
});

test('32F · suprasternal arch has an open ascending limb, three ascending branches and a thin RPA cross-section', () => {
  const { pose, area, at, labels, tissues, width, step, project } = slice('suprasternal-arch', 0.26);
  const { arch, branches } = pose.aorta.geometry;
  for (let i = 1; i <= 36; i++) {
    const a = arch[i - 1]!.p, d = sub(arch[i]!.p, a);
    for (let j = 0; j < 5; j++) {
      const { x, y } = project(add(a, scale(d, j / 5)));
      const hit = at(x, y);
      assert.ok(hit.tissue === Tissue.Blood && [S.AscendingAorta, S.AorticArch, S.AorticRoot].includes(hit.structure),
        `ascending arch interruption at knot ${i - 1} + ${j}/5`);
    }
  }
  const [bca, lcca, lsa] = branches.map(b => b[1]!.radiusCm);
  assert.ok(bca! > lsa! && lsa! > lcca!);
  for (const [i, label] of [S.BrachiocephalicArtery, S.LeftCommonCarotid, S.LeftSubclavian].entries()) {
    const b = branches[i]!, a = project(b[0]!.p), tip = project(b.at(-1)!.p);
    assert.ok(a.y - tip.y > 3 && Math.abs(tip.x - a.x) < (a.y - tip.y) * Math.tan(Math.PI / 6));
    assert.ok(area(label, Tissue.Blood) > 0.45, `trunk ${i} absent from the displayed fan`);
  }

  // Locate the RPA in the displayed section, independent of the axis or radius in the model.
  let n = 0, x = 0, y = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] !== S.PulmonaryArtery || tissues[i] !== Tissue.Blood) continue;
    x += (i % width - width / 2) * step;
    y += Math.floor(i / width) * step;
    n++;
  }
  assert.ok(n > 0);
  for (let j = 0; j < 16; j++) {
    const dx = Math.cos(j * Math.PI / 8), dy = Math.sin(j * Math.PI / 8);
    let lumen = 0, wall = 0;
    for (let k = 0; k < 160; k++) {
      const q = at(x / n + dx * k / 100, y / n + dy * k / 100);
      if (q.structure !== S.PulmonaryArtery) break;
      if (q.tissue === Tissue.Blood) lumen++;
      if (q.tissue === Tissue.VesselWall) wall++;
    }
    assert.ok(lumen >= 75 && lumen <= 115 && wall >= 10 && wall <= 30, `RPA radius/wall ${lumen}/${wall} hundredths of a cm`);
  }
});

test('32F · hepatic and caval blood meet without a shelf, with continuous right atrial tissue below the ostium', () => {
  const { heart, project, at, labels, width, step } = slice('subcostal-ivc', 0.98);
  const a = anchorsCached(heart);
  for (const [p, q] of [[a.ivcA, a.ivcB], [a.hvA, a.hvB]] as const) {
    for (let i = 0; i <= 40; i++) {
      const { x, y } = project(add(p, scale(sub(q, p), i / 40)));
      assert.equal(at(x, y).tissue, Tissue.Blood, `venous obstruction at ${i}/40`);
    }
  }
  const ostium = project(a.ivcA);
  // Flood the right atrial silhouette including the venous walls. A
  // disconnected piece of free wall below the ostium cannot be reached.
  const region = new Set([S.RaCavity, S.RaWall, S.RaAppendage, S.Svc, S.Ivc, S.HepaticVein]);
  const reached = new Uint8Array(labels.length);
  const queue = [labels.indexOf(S.RaCavity)];
  assert.ok(queue[0]! >= 0);
  for (let head = 0; head < queue.length; head++) {
    const k = queue[head]!;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const v = k + j * width + i;
      if (reached[v] || !region.has(labels[v]!)) continue;
      reached[v] = 1;
      queue.push(v);
    }
  }
  let loose = 0;
  for (let k = 0; k < labels.length; k++) {
    if (Math.floor(k / width) * step > ostium.y && region.has(labels[k]!) && !reached[k]) loose++;
  }
  assert.equal(loose, 0);
});

test('32F · subcostal hepatic texture, bright portal sheaths and apposed RV pericardium', () => {
  const renderer = new ProceduralSliceRenderer();
  for (const view of ['subcostal-4c', 'subcostal-ivc']) {
    const { scene, beam, acq, labels, tissues, width, height } = slice(view, 0.98);
    const spec = polarSpecFor(acq, 'high'), frame = allocPolarFrame(spec);
    renderer.render(scene, beam, spec, 0.98, frame);
    const pixels = new Uint8ClampedArray(frame.tissue.length);
    applyConsole(frame, acq, createConsoleState(0), pixels);
    const liver: number[] = [], portal: number[] = [], cuff: number[] = [];
    for (let i = 0; i < pixels.length; i++) {
      if (frame.structure[i] !== S.Liver) continue;
      if (frame.tissue[i] === Tissue.Liver) liver.push(pixels[i]!);
      if (frame.tissue[i] === Tissue.Fibrous) cuff.push(pixels[i]!);
      if (frame.tissue[i] === Tissue.Blood) portal.push(pixels[i]!);
    }
    const p = (a: number[], f = 0.5) => a.sort((x, y) => x - y)[Math.floor(f * a.length)]!;
    assert.ok(cuff.length >= 10 && portal.length >= 10);
    assert.ok(p(liver, 0.9) - p(liver, 0.1) > 20 && p(cuff) > p(liver) + 10 && p(cuff) > p(portal) + 30);
    if (view !== 'subcostal-4c') continue;
    let contacts = 0;
    for (let i = 0; i < width; i++) {
      let end = -1;
      for (let k = i; k < width * height; k += width) {
        if (labels[k] === S.Liver) end = k;
        if (labels[k] !== S.RvWall || end < 0) continue;
        for (let j = end + width; j < k; j += width) {
          assert.ok(tissues[j] !== Tissue.Fluid && tissues[j] !== Tissue.Lung && tissues[j] !== Tissue.None);
        }
        contacts++;
        break;
      }
    }
    assert.ok(contacts > 25);
  }
});

test('32 · GLSL root and packed arterial, mitral and papillary geometry match CPU poses', () => {
  const bend = glslMirrors([GLSL_COMMON]).find(m => m.glslName === 'rootBend');
  assert.ok(bend?.glsl, bend?.reason);
  for (let i = -20; i <= 240; i++)
    assert.equal(Number(bend.glsl(i / 100)), rootBend(i / 100));

  for (const s of [slice('plax', 0.99), slice('psax-mv', 0.61), slice('suprasternal-arch', 0.26)]) {
    const packed = allocPacked();
    packScene(s.scene, s.beam, polarSpecFor(s.acq, 'high'), packed);
    const check = (name: string, source: ArrayLike<number>, offset = 0) => {
      const start = PARAM_OFFSET[name]! + offset;
      assert.deepEqual(packed.data.slice(start, start + source.length), Float32Array.from(source), name);
    };
    const { avBend } = anchorsCached(s.heart);
    check('AV_BX', [avBend.x, avBend.y, avBend.z]);
    check('AO_TUBES', s.pose.aorta.tube.segments);
    check('AO_IDS', s.pose.aorta.structures);
    check('PAPS', s.pose.paps);
    check('RVPAP', s.pose.rvPap);
    const m = s.pose.valves.mitral;
    check('MVL_A_TAB', m.anterior.openRot, 4 * m.anterior.openRot.length);
    check('MVL_P_TAB', m.posterior.openRot, 4 * m.posterior.openRot.length);
  }
});
