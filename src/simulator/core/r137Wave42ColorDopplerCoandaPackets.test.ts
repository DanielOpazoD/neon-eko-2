import assert from 'node:assert/strict';
import test from 'node:test';
import { A5C_COLOR_FRAMING_TILT_DEG } from '@/app/store/acquisitionSlice';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure as S, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  allocColorField, colorBoxForView, colorEnsemblePower, colorSpectralWidthMps, computeColorField, DEFAULT_COLOR, overlayColorField,
} from '@/simulator/doppler/color/colorDoppler';
import { colorLinePhaseOffset, wrapPhase } from '@/simulator/doppler/color/colorSweep';
import { colorLagVelocity, colorLocalLook, colorNormalizedSpread, colorPacketPhaseOffset } from '@/simulator/doppler/color/kasaiEstimator';
import { colorSpatialMix, colorTurbulentVariance } from '@/simulator/doppler/color/spatiotemporalFilter';
import { buildFlowParams, sampleFlow, trRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/flowField';
import { mitralRegurgitantOrigin, mrWallJetCentre } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import {
  beamFrameFromPose, framePlaxOutflow, nudgedControl, plaxSurveyOffsetDeg, poseFromControl, steerSectorInPlane,
} from '@/simulator/probe/pose';
import { softTissueTransmission } from '@/simulator/renderer/acoustic/acoustics';
import { colorFrameTimeS, colorReceiveLines } from '@/simulator/renderer/frameRate';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SHADE_FRAG, GLSL_DOPPLER_SPATIAL_FRAG } from '@/simulator/renderer/gpu/glslDoppler';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { colorMap, colorMapDefinesGlsl, colorMapGlsl } from '@/simulator/renderer/postprocess/colorMap';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { buildScanLut, computeSectorMapping, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { ColorFieldDriver, HeartFrameBeam, sampleColorFlowBox } from './colorFieldDriver';

const W = 868, H = 810;
const normal = 'normal-excellent-window', mvp = 'mvp-primary-mr';
type View = 'plax' | 'a4c' | 'psax-av' | 'a5c' | 'a3c' | 'suprasternal-arch';

// Keep the R129 console, sweep time and native raster. Independent acquisitions
// cannot bridge a missing neck by persisting color from an earlier frame.
function capture(id: string, view: View, phase: number, survey?: 80 | 100) {
  const c = loadCaseById(id);
  assert.equal(c.id, id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const acq = { ...DEFAULT_ACQUISITION, depthCm: view === 'a4c' ? 18 : 16,
    sectorDeg: view === 'a4c' ? 100 : survey ?? 80 };
  const spec = polarSpecFor(acq, 'high');
  const base = canonicalControl(getViewTarget(view), heart, thorax);
  const probe = survey ? framePlaxOutflow(base, survey) : view === 'a4c' ? steerSectorInPlane(base, -6)
    : view === 'a5c' ? nudgedControl(base, A5C_COLOR_FRAMING_TILT_DEG, 0) : base;
  const beam = beamFrameFromPose(poseFromControl(thorax, probe));
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const scene = { heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, acq) };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
  const color = { ...DEFAULT_COLOR, scaleMps: 0.66, persistence: 0,
    ...colorBoxForView(view, spec.depthCm, spec.sectorRad, plaxSurveyOffsetDeg(probe), c.anatomy.rv.basalDiameterCm) };
  const driver = new ColorFieldDriver();
  driver.resize(frame.tissue.length);
  const context = {
    frame, scene, heart, flow, tables, beam, spec, phase, probe, color, frequencyMHz: acq.frequencyMHz,
    harmonics: acq.harmonics, modelVersion: 1, timeS: 0, frameIntervalS: 1 / 30, seed: c.seed,
    sweepS: colorFrameTimeS(acq, color),
  };
  const { vel, variance, power } = driver.step(context);
  assert.ok(vel && variance && power);
  // Reconstruct the actual swept D1 upload using the independent box
  // sampler. A common CPU estimator isolates sampling parity from shader
  // arithmetic, tested separately below.
  const checkDeferredBox = () => {
    const b = computeDopplerBoxBounds(spec, color);
    const phases = Float64Array.from({ length: b.boxH }, (_, j) =>
      wrapPhase(phase + colorLinePhaseOffset(j + b.liMin, b.liMin, b.liMax, context.sweepS, tables.rrS,
        colorReceiveLines(color))));
    const n = b.boxW * b.boxH;
    const raw = new Float32Array(n * 4);
    const disp = new Float32Array(n), vPerp = new Float32Array(n), mixingWidth = new Float32Array(n);
    sampleColorFlowBox(context, b, 0, phases, raw, undefined, { disp, vPerp, mixingWidth });
    const replay = allocColorField(vel.length);
    computeColorField(frame, color, null, (_idx, li, si, o) => {
      const g = (li - b.liMin) * b.boxW + si - b.siMin;
      o.v = raw[g * 4]!;
      o.present = raw[g * 4 + 2]!;
      o.vWall = raw[g * 4 + 3]!;
      o.disp = disp[g]!;
      o.vPerp = vPerp[g]!;
      o.mixingWidthMps = mixingWidth[g]!;
      if (o.present) {
        const depth = (si + 0.5) * spec.depthCm / spec.samples;
        const width = colorSpectralWidthMps(o.v, o.disp, o.vPerp, depth, o.mixingWidthMps);
        assert.equal(raw[g * 4 + 1], Math.fround(width));
      }
    }, replay, acq, { seed: c.seed, realization: 0 });
    let velMax = 0, varMax = 0, compared = 0;
    for (let i = 0; i < vel.length; i++) {
      assert.equal(Number.isFinite(vel[i]), Number.isFinite(replay.vel[i]));
      if (!Number.isFinite(vel[i])) continue;
      velMax = Math.max(velMax, Math.abs(vel[i]! - replay.vel[i]!));
      varMax = Math.max(varMax, Math.abs(variance[i]! - replay.variance[i]!));
      compared++;
    }
    assert.ok(compared > 1000);
    assert.deepEqual({ velMax, varMax }, { velMax: 0, varMax: 0 });
    return { compared, velMax, varMax };
  };
  const gray = new Uint8ClampedArray(vel.length);
  applyConsole(frame, acq, createConsoleState(c.seed), gray);
  const lut = buildScanLut(spec, computeSectorMapping(spec, W, H, false));
  const rgba = new Uint8ClampedArray(W * H * 4);
  scanConvertLut(gray, lut, rgba, acq.tintMap);
  overlayColorField(rgba, lut, vel, variance, color, power, acq.tintMap, gray, frame.tissue);

  const chroma = new Uint8Array(W * H), labels = new Uint8Array(W * H);
  const gate = (p: number) => lut.li[p]! * spec.samples + lut.si[p]!;
  const where = [id, view, phase, survey ?? 'native'].join(' ');
  let leaks = 0, hard = 0, rim = 0;
  for (const p of lut.inPix) {
    const i = gate(p);
    const r = rgba[4 * p]!, g = rgba[4 * p + 1]!, b = rgba[4 * p + 2]!;
    chroma[p] = Math.max(r, g, b) - Math.min(r, g, b);
    if (frame.tissue[i] === Tissue.Blood) labels[p] = frame.structure[i]!;
    else if (chroma[p]) leaks++;
  }
  assert.equal(leaks, 0, where);
  for (const p of lut.inPix) {
    if (chroma[p]! < 15) continue;
    const edge = Math.min(chroma[p - W]!, chroma[p + W]!, chroma[p - 1]!, chroma[p + 1]!);
    if (edge < 15) rim++;
    if (edge === 0 && chroma[p]! >= 130) hard++;
  }
  assert.ok(rim > 300 && hard / rim < 0.02, JSON.stringify({ where, hard, rim }));

  // Flood only the specified blood compartments. Neither a valve pixel nor
  // an adjacent jet in another cavity can join two components.
  function components(targets: S[], diagonal = false) {
    const mask = new Uint8Array(W * H);
    for (const p of lut.inPix) if (chroma[p]! >= 60 && targets.includes(labels[p]!)) mask[p] = 1;
    return flood(mask, diagonal);
  }
  function flood(mask: Uint8Array, diagonal = false) {
    const offsets = diagonal ? [-W, W, -1, 1, -W - 1, -W + 1, W - 1, W + 1] : [-W, W, -1, 1];
    const groups: number[][] = [];
    for (const p of lut.inPix) {
      if (!mask[p]) continue;
      const q = [p];
      mask[p] = 0;
      for (const i of q) {
        for (const offset of offsets) {
          const j = i + offset;
          if (!mask[j]) continue;
          mask[j] = 0;
          q.push(j);
        }
      }
      groups.push(q);
    }
    return groups.sort((a, b) => b.length - a.length);
  }
  const pixels = (label: S, min = 60) => lut.inPix.filter(p => labels[p] === label && chroma[p]! >= min);
  const blue = (p: number) => rgba[4 * p + 2]! > rgba[4 * p]!;
  const green = (p: number) => rgba[4 * p + 1]! > 1.15 * Math.max(rgba[4 * p]!, rgba[4 * p + 2]!);
  const ray = new HeartFrameBeam(heart, beam, spec);
  function proximal(p: number, tr = false) {
    const o = tr ? trRegurgitantOrigin(flow, hp) : mitralRegurgitantOrigin(flow, hp);
    ray.line(lut.li[p]!);
    const r = lut.rCm[p]!;
    const dz = ray.oz + r * ray.dz - o.z;
    return dz > 0 && Math.hypot(ray.ox + r * ray.dx - hp.swingX - o.x, ray.oy + r * ray.dy - o.y, dz) < 1.2;
  }
  // Sample the instantaneous 3D velocity on the physical plane. No sweep,
  // elevation integration, packet estimation or interpolation between gates.
  function checkWallFlow() {
    const blood = flow.atrialBloodAt?.(hp);
    assert.ok(blood);
    for (let mm = 0; mm <= 20; mm++) {
      const center = mrWallJetCentre(flow, hp, mm / 10);
      assert.ok(center && blood(center.x, center.y, center.z), where);
    }
    const moving = new Uint8Array(frame.tissue.length);
    const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    for (let i = 0; i < moving.length; i++) {
      const label = frame.structure[i]!;
      if (frame.tissue[i] !== Tissue.Blood || (label !== S.LvCavity && label !== S.LaCavity)) continue;
      ray.line(Math.floor(i / spec.samples));
      const r = (i % spec.samples + 0.5) * spec.depthCm / spec.samples;
      sampleFlow(flow, tables, hp, phase, ray.ox + r * ray.dx, ray.oy + r * ray.dy, ray.oz + r * ray.dz, fs, label);
      if (fs.present && Math.hypot(fs.vx, fs.vy, fs.vz) >= color.wallFilterMps) moving[i] = 1;
    }
    const mask = new Uint8Array(W * H);
    for (const p of lut.inPix) mask[p] = moving[gate(p)]!;
    const groups = flood(mask).filter(q => q.filter(p => labels[p] === S.LaCavity).length > 1000);
    assert.equal(groups.length, 1, where);
    const jet = groups[0]!;
    assert.ok(jet.some(p => labels[p] === S.LvCavity && proximal(p)), where);
    assert.ok(jet.filter(p => labels[p] === S.LaCavity).length > 8500, where);
  }
  return { where, checkWallFlow, checkDeferredBox, pixels, labels, components, chroma, blue, green, proximal, depth: lut.rCm, hard, rim };
}

test('42 · delayed P2 recruitment retains integrated volume and its larger late effective area', t => {
  const { tables } = buildCaseModels(loadCaseById(mvp), REST_PATIENT);
  const { mrFlowMlps: q, mrVelocityMps: v, rrS } = tables;
  const dt = rrS / q.length;
  const volume = q.reduce((sum, flow) => sum + flow * dt, 0);
  const peak = Math.max(...q);
  const peakArea = q.reduce((area, flow, i) => v[i]! > 0 ? Math.max(area, flow / (100 * v[i]!)) : area, 0);
  const onset = (q.findIndex(flow => flow > 0) + 0.5) * dt;
  t.diagnostic(JSON.stringify({ volume, peak, peakArea, onset }));
  assert.ok(Math.abs(volume - 78.09444) < 0.01 && Math.abs(onset - 0.16549) < dt);
  assert.ok(Math.abs(peak - 506.04) < 0.1 && Math.abs(peakArea - 1.058) < 0.001);
});

test('42 · systolic PLAX Coanda sheet and apical MR connect ventricular PISA to distal atrial blood', t => {
  const views = [
    ...[0.26, 0.28, 0.32, 0.36, 0.40, 0.44].map(phase => [mvp, 'plax', phase, 80] as const),
    ...[0.26, 0.28, 0.32, 0.36].map(phase => [mvp, 'plax', phase, undefined] as const),
    [mvp, 'a4c', 0.24, undefined], ['hfref-severe-mr', 'a4c', 0.22, undefined],
  ] as const;
  for (const [id, view, phase, survey] of views) {
    const a = capture(id, view, phase, survey);
    if ((survey === 80 && phase === 0.28) || view === 'a4c') {
      t.diagnostic(JSON.stringify({ frame: a.where, deferredInput: a.checkDeferredBox() }));
    }
    if (view === 'plax' && (survey === undefined || phase >= 0.4)) a.checkWallFlow();
    // Only C5 has an oblique, diagonal-only pair of registered blood
    // samples at the throat. Require edge adjacency throughout C4 and C6.
    const jets = a.components([S.LvCavity, S.LaCavity], id === mvp && view === 'a4c');
    const jet = jets.find(q => q.some(p => a.labels[p] === S.LaCavity))!;
    assert.equal(jets.filter(q => q.filter(p => a.labels[p] === S.LaCavity).length > 100).length, 1, a.where);
    if (view === 'plax') {
      const rv = a.pixels(S.RvCavity);
      assert.ok(rv.length < 1500 && rv.filter(p => a.chroma[p]! > 140).length < 40, a.where);
    }
    const la = jet.filter(p => a.labels[p] === S.LaCavity);
    const pisa = jet.filter(p => a.labels[p] === S.LvCavity && a.proximal(p));
    const share = la.length / a.pixels(S.LaCavity).length;
    const extent = Math.max(...la.map(p => a.depth[p]!)) - Math.min(...pisa.map(p => a.depth[p]!));
    const report = JSON.stringify({ where: a.where, la: la.length, pisa: pisa.length, share, extent, hard: a.hard, rim: a.rim });
    t.diagnostic(report);
    assert.ok(share > 0.98 && la.length > (view === 'plax' ? 7500 : 4500), report);
    assert.ok(pisa.length > (view === 'plax' ? 800 : 200) && extent > 3 && la.filter(a.green).length > 500, report);
  }
});

test('42 · PLAX ejection spans the open valve and reaches the ascending lumen in the wide survey', t => {
  for (const survey of [undefined, 80, 100] as const) {
    const a = capture(normal, 'plax', 0.2, survey);
    const q = a.components([S.LvCavity, S.Lvot, S.AorticRoot, S.AscendingAorta])[0]!;
    const count = (s: S) => q.filter(p => a.labels[p] === s && a.blue(p)).length;
    const rv = a.pixels(S.RvCavity).map(p => a.chroma[p]!).sort();
    const pct = (f: number) => rv[Math.floor(rv.length * f)]!;
    const report = JSON.stringify({ survey, n: q.length, lv: count(S.LvCavity), lvot: count(S.Lvot),
      root: count(S.AorticRoot), ascending: count(S.AscendingAorta), rv: rv.length, p10: pct(0.1), p90: pct(0.9) });
    t.diagnostic(report);
    assert.ok(q.length > 7200 && count(S.LvCavity) > 2300 && count(S.AorticRoot) > 2200, report);
    assert.ok(count(S.Lvot) > (survey === 100 ? 1100 : 1550) && q.every(a.blue), report);
    if (survey === 100) assert.ok(count(S.AscendingAorta) > 1400, report);
    // The extra 20° includes the RV outflow tract. A fast, graded
    // outflow there is distinct from a flat mural patch in the usual box.
    assert.ok(rv.length < (survey === 100 ? 3300 : 1300), report);
    if (rv.length >= 100) {
      assert.ok(pct(0.9) - pct(0.1) > (survey === 100 ? 45 : 15), report);
      if (survey !== 100) assert.ok(pct(0.9) < 125, report);
    }
  }
});

test('42 · MS flame, proximal convergence and through-valve tricuspid filling', t => {
  for (const phase of [0.58, 0.62, 0.64, 0.67]) {
    const a = capture(phase === 0.58 ? normal : 'mitral-stenosis-severe', 'a4c', phase);
    const tv = a.components([S.RvCavity, S.RaCavity])[0]!;
    assert.ok(tv.filter(p => a.labels[p] === S.RaCavity && !a.blue(p)).length > 800, a.where);
    assert.ok(tv.filter(p => a.labels[p] === S.RvCavity).length > 0.95 * a.pixels(S.RvCavity).length, a.where);
    if (phase === 0.58) continue;
    if (phase === 0.64) t.diagnostic(JSON.stringify({ frame: a.where, deferredInput: a.checkDeferredBox() }));
    const lv = a.pixels(S.LvCavity, 0);
    const coverage = lv.filter(p => a.chroma[p]! >= 60).length / lv.length;
    const middle = lv.filter(p => p >= 250 * W && p < 310 * W);
    const width = middle.filter(p => a.chroma[p]! >= 60).length / middle.length;
    const la = a.pixels(S.LaCavity, 15);
    let missing = 0;
    for (let y = 405; y < 414; y++) for (let x = 450; x < 470; x++) if (a.chroma[y * W + x]! < 15) missing++;
    const report = JSON.stringify({ phase, coverage, width, missing, pisa: la.length, blue: la.filter(a.blue).length });
    t.diagnostic(report);
    assert.ok(width > 0.45 && width <= 0.66, report);
    assert.ok(coverage > 0.45 && coverage <= 0.66 && a.pixels(S.LvCavity).filter(a.green).length > 1000, report);
    assert.ok(missing < 10 && la.length > 2100 && la.filter(a.blue).length > 130, report);
    assert.equal(a.pixels(S.RaCavity, 15).filter(a.green).length, 0);
  }
});

test('42 · PH connects the RV convergence zone to a deep RA jet and AR reverses the descending aorta', t => {
  for (const phase of [0.26, 0.28, 0.30]) {
    const a = capture('pulmonary-hypertension-rv', 'a4c', phase);
    const q = a.components([S.RvCavity, S.RaCavity])[0]!;
    const ra = q.filter(p => a.labels[p] === S.RaCavity);
    const pisa = q.filter(p => a.labels[p] === S.RvCavity && a.proximal(p, true));
    const share = ra.length / a.pixels(S.RaCavity, 0).length;
    const deep = ra.filter(p => a.depth[p]! > 13).length;
    const report = JSON.stringify({ phase, share, deep, pisa: pisa.length, green: ra.filter(a.green).length });
    t.diagnostic(report);
    assert.ok(share > 0.43 && share < 0.8 && ra.length > 9000 && deep > 6000 && ra.filter(a.green).length > 1200, report);
    assert.ok(pisa.length > 700 && pisa.filter(a.blue).length > 300, report);
  }
  const ar = capture('aortic-regurgitation-severe', 'suprasternal-arch', 0.65);
  const descending = ar.pixels(S.DescendingAorta);
  assert.ok(descending.length > 150 && ar.pixels(S.AorticArch).length > 20000);
  assert.equal(descending.filter(ar.blue).length, 0);
});

test('42 · PSAX pulmonary outflow and apical obstruction stay attached to their proximal streams', () => {
  const pa = capture(normal, 'psax-av', 0.24);
  assert.equal(pa.pixels(S.LaCavity, 15).length + pa.pixels(S.PulmonaryVein, 15).length, 0);
  const q = pa.components([S.Rvot, S.PulmonaryArtery])[0]!;
  assert.ok(q.filter(p => pa.labels[p] === S.Rvot && pa.blue(p)).length > 1800);
  assert.ok(q.filter(p => pa.labels[p] === S.PulmonaryArtery && pa.blue(p)).length > 8500);
  for (const [id, view, phase] of [['aortic-stenosis-severe', 'a5c', 0.18], ['hocm-sam', 'a3c', 0.29]] as const) {
    const a = capture(id, view, phase);
    const stream = a.components([S.LvCavity, S.Lvot, S.AorticRoot, S.AscendingAorta])[0]!;
    const lv = stream.filter(p => a.labels[p] === S.LvCavity);
    if (view === 'a5c') {
      assert.ok(lv.filter(a.blue).length > 5000, a.where);
    } else {
      // SAM contact divides the LV blood mask. The proximal column is
      // blue, but the flow at the constriction has already aliased.
      assert.ok(a.pixels(S.LvCavity).filter(a.blue).length > 4500 && lv.length > 2200, a.where);
    }
    assert.ok(stream.filter(p => a.labels[p] === S.AscendingAorta && a.green(p)).length > 400, a.where);
  }
  const ar = capture('aortic-regurgitation-severe', 'plax', 0.61);
  const jet = ar.components([S.LvCavity, S.Lvot, S.AorticRoot])[0]!;
  const lv = jet.filter(p => ar.labels[p] === S.LvCavity);
  const shoulder = lv.filter(p => p >= 450 * W && p < 470 * W);
  const tip = lv.filter(p => p >= 470 * W && p < 490 * W);
  assert.ok(lv.length > 8000 && tip.length > 350 && tip.length < 0.7 * shoulder.length);
});

test('42 · polar packet texture separates scanline and range increments in uniform blood', t => {
  const spec = { lines: 160, samples: 320, depthCm: 16, sectorRad: 1.396, focusCm: 8, elevationSamples: 3 };
  const frame = allocPolarFrame(spec);
  frame.tissue.fill(Tissue.Blood);
  for (let i = 0; i < frame.transmission.length; i++) {
    const depth = ((i % spec.samples) + 0.5) * spec.depthCm / spec.samples;
    frame.transmission[i] = softTissueTransmission(depth, 2.5, false);
  }
  const color = { ...DEFAULT_COLOR, scaleMps: 0.66, boxRMinCm: 5.6, boxRMaxCm: 10.4,
    boxThetaMinRad: -0.42, boxThetaMaxRad: 0.42 };
  const k = Math.PI / color.scaleMps;
  function measure(v: number, disp: number) {
    const field = allocColorField(frame.tissue.length);
    let range = 0, azimuth = 0, varRange = 0, varAzimuth = 0, n = 0;
    // Phase chord lengths are continuous through a Nyquist wrap.
    const chord2 = (i: number, step: number) => 2 - 2 * Math.cos(k * (field.vel[i]! - field.vel[i + step]!));
    for (let realization = 0; realization < 4; realization++) {
      computeColorField(frame, color, null, (_i, _l, _s, o) => {
        o.v = v;
        o.disp = disp;
        o.present = 1;
      }, field, { frequencyMHz: 2.5, harmonics: true }, { seed: 413, realization });
      for (let l = 48; l < 112; l++) for (let s = 128; s < 192; s++) {
        const i = l * spec.samples + s;
        range += chord2(i, 1);
        azimuth += chord2(i, spec.samples);
        varRange += (field.variance[i]! - field.variance[i + 1]!) ** 2;
        varAzimuth += (field.variance[i]! - field.variance[i + spec.samples]!) ** 2;
        n++;
      }
    }
    return { range: Math.sqrt(range / n), azimuth: Math.sqrt(azimuth / n),
      varRange: Math.sqrt(varRange / n), varAzimuth: Math.sqrt(varAzimuth / n) };
  }
  const lam = measure(0.45, 0.05), jet = measure(-1.82, 0.43);
  t.diagnostic(JSON.stringify({ lam, jet }));
  // Wave 41 RMS increments were 0.041/0.048 (phase) and 0.068/0.079
  // (jet variance). Retain axial correlation without white-noise stipple.
  assert.ok(lam.range > 0.043 && lam.azimuth > 1.25 * lam.range && lam.azimuth < 0.065);
  assert.ok(jet.range > 0.51 && jet.azimuth > jet.range && jet.azimuth < 0.62);
  assert.ok(jet.varRange > 0.085 && jet.varAzimuth > 0.095 && jet.varAzimuth < 0.12);
  assert.ok(lam.varRange < 0.01 && lam.varAzimuth < 0.01);
});

test('42 · laminar shear feathers symmetrically to black without crossing a valve', () => {
  const spec = { lines: 16, samples: 32, sectorRad: 1, depthCm: 16, focusCm: 8, elevationSamples: 1 };
  const lut = buildScanLut(spec, computeSectorMapping(spec, 64, 64, false));
  const p = 32 * 64 + 32;
  const near = lut.li[p]! * spec.samples + lut.si[p]!;
  const field = allocColorField(spec.lines * spec.samples);
  const tissue = new Uint8Array(field.vel.length).fill(Tissue.Blood);
  const rgba = new Uint8ClampedArray(64 * 64 * 4);
  const pixel = (speed: number, sign: number) => {
    field.vel.fill(speed * sign);
    rgba.fill(0);
    overlayColorField(rgba, lut, field.vel, field.variance, DEFAULT_COLOR, undefined, undefined, undefined, tissue);
    assert.equal(rgba[4 * p + (sign > 0 ? 2 : 0)], 0);
    return rgba[4 * p + (sign > 0 ? 0 : 2)]!;
  };
  for (const sign of [-1, 1]) {
    let last = 0;
    for (let i = 0; i <= 55; i++) {
      const value = pixel(i * 0.01, sign);
      assert.ok(value >= last && value - last < 19);
      if (i === 0) assert.equal(value, 0);
      if (i === 20) assert.ok(value > 20 && value < 75);
      last = value;
    }
    assert.ok(last > 165);
  }
  // Both flanking gates have identical strong fast signals.
  tissue[near] = Tissue.Valve;
  field.variance.fill(0.7);
  assert.equal(pixel(0.5, 1), 0);
  assert.equal(rgba[4 * p + 1], 0);
});

test('42 · identical lags give exact velocity, variance and Vivid RGB in translated production GLSL', t => {
  const mapSource = colorMapGlsl().replace('vec3 colorMap(',
    '// src/simulator/renderer/postprocess/colorMap.ts: colorMap\nvec3 colorMap(');
  const mirrors = glslMirrors([GLSL_DOPPLER_AUTOCORR_FRAG, GLSL_DOPPLER_SHADE_FRAG,
    GLSL_DOPPLER_SPATIAL_FRAG, colorMapDefinesGlsl() + '\n' + mapSource]);
  function mirror(name: string) {
    const fn = mirrors.find(m => m.glslName === name)?.glsl;
    assert.ok(fn, name);
    return fn;
  }
  const lag = mirror('colorLagVelocity'), spread = mirror('colorNormalizedSpread');
  const power = mirror('colorEnsemblePower'), local = mirror('colorLocalLook'), spatial = mirror('colorSpatialMix');
  const offset = mirror('colorPacketPhaseOffset'), turbulent = mirror('colorTurbulentVariance');
  const map = mirror('colorMap');
  const rgb: [number, number, number] = [0, 0, 0];
  let velMax = 0, varMax = 0, colorMax = 0, inversions = 0;
  for (let i = -128; i <= 128; i++) for (let j = 0; j <= 64; j++) {
    const v = i / 128, variance = j / 64;
    const re = variance * Math.cos(Math.PI * v), im = variance * Math.sin(Math.PI * v);
    velMax = Math.max(velMax, Math.abs(colorLagVelocity(re, im, 0.66) - Number(lag(re, im, 0.66))));
    varMax = Math.max(varMax, Math.abs(colorNormalizedSpread(Math.abs(v), variance) - Number(spread(Math.abs(v), variance))));
    assert.equal(colorPacketPhaseOffset(v, re, im), offset(v, re, im));
    const args = [variance, 1 - variance, Math.abs(v), 0.6, Math.abs(re)] as const;
    assert.equal(colorTurbulentVariance(...args), turbulent(...args));
    const sigma = Math.abs(v) * variance;
    assert.equal(colorEnsemblePower(variance, v, sigma), power(variance, v, sigma));
    assert.equal(colorLocalLook(variance), local(variance));
    assert.equal(colorSpatialMix(variance, Math.abs(v)), spatial(variance, Math.abs(v)));
    for (const baseline of [-0.25, 0, 0.25]) {
      const velocity = v * (1 + Math.sign(v) * baseline);
      colorMap(velocity, 1, variance, true, rgb, baseline);
      const gl = map(velocity, 1, variance, true, baseline, 0) as number[];
      for (let k = 0; k < 3; k++) colorMax = Math.max(colorMax, Math.abs(rgb[k]! - gl[k]!));
      if (v === 0 ? rgb.some(c => c !== 0) : (rgb[0] - rgb[2]) * v <= 0) inversions++;
    }
  }
  const report = { velMax, varMax, colorMax, inversions };
  t.diagnostic(JSON.stringify(report));
  assert.deepEqual(report, { velMax: 0, varMax: 0, colorMax: 0, inversions: 0 });
});
