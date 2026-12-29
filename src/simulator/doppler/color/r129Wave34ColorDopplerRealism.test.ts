import test from 'node:test';
import assert from 'node:assert/strict';
import { A5C_COLOR_FRAMING_TILT_DEG } from '@/app/store/acquisitionSlice';
import { add, dot, orthonormalBasis, scale, sub } from '@/core/vec3';
import { AORTIC_DESCENDING_EDGE, buildAorticNetwork } from '../flow-primitives/aorticNetwork';
import { mitralRegurgitantOrigin } from '../flow-primitives/regurgitantJets';
import { inflowJet, inflowAxial } from '../flow-primitives/jetProfiles';
import { kasaiEstimate } from './kasaiEstimator';
import { colorSpatialMix } from './spatiotemporalFilter';
import { colorFrameTimeS } from '@/simulator/renderer/frameRate';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure as S, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { ColorFieldDriver, HeartFrameBeam } from '@/simulator/core/colorFieldDriver';
import { buildFlowParams, sampleFlow } from '@/simulator/doppler/flow-primitives/flowField';
import {
  beamFrameFromPose,
  poseFromControl,
  steerSectorInPlane,
  plaxSurveyOffsetDeg,
  nudgedControl,
} from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  allocColorField,
  computeColorField,
  DEFAULT_COLOR,
  colorBoxForView,
  overlayColorField,
} from '@/simulator/doppler/color/colorDoppler';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { computeSectorMapping, buildScanLut, scanConvertLut } from '@/simulator/renderer/scanConvert';

const normal = 'normal-excellent-window',
  mvp = 'mvp-primary-mr',
  ar = 'aortic-regurgitation-severe';
const panels = [
  [normal, 'a4c', 0.58],
  [normal, 'plax', 0.2],
  [normal, 'psax-av', 0.24],
  [mvp, 'plax', 0.25],
  [mvp, 'a4c', 0.24],
  ['hfref-severe-mr', 'a4c', 0.22],
  ['mitral-stenosis-severe', 'a4c', 0.64],
  [ar, 'plax', 0.61],
  [ar, 'suprasternal-arch', 0.66],
  ['aortic-stenosis-severe', 'a5c', 0.18],
  ['hocm-sam', 'a3c', 0.2],
  ['pulmonary-hypertension-rv', 'a4c', 0.17],
] as const;
const width = 868,
  height = 810;
// Exercise the acquisition sweep, console, grey scan conversion, and registered
// Color composite at the original native resolution. No raw-gate RGB proxies.
function acquire([id, view, phase]: readonly [string, (typeof panels)[number][1] | 'rv-focused', number]) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const acq = {
    ...DEFAULT_ACQUISITION,
    depthCm: view === 'a4c' || view === 'rv-focused' ? 18 : 16,
    sectorDeg: view === 'a4c' ? 100 : 80,
  };
  const spec = polarSpecFor(acq, 'high');
  const base = canonicalControl(getViewTarget(view), heart, thorax);
  const ctrl =
    view === 'a4c'
      ? steerSectorInPlane(base, -6)
      : view === 'a5c'
        ? nudgedControl(base, A5C_COLOR_FRAMING_TILT_DEG, 0)
        : view === 'rv-focused'
          ? focusAnalyticRightVentricle(base, heart, thorax, tables)
          : base;
  const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
  const scene = {
    heart,
    thorax,
    heartPose: computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks)),
    physics: scenePhysicsFor(c, acq),
  };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
  const color = {
    ...DEFAULT_COLOR,
    ...colorBoxForView(view, acq.depthCm, spec.sectorRad, plaxSurveyOffsetDeg(ctrl), c.anatomy.rv.basalDiameterCm),
    scaleMps: 0.66,
    persistence: 0,
  };
  const driver = new ColorFieldDriver();
  driver.resize(frame.tissue.length);
  const field = driver.step({
    frame,
    scene,
    heart,
    flow,
    tables,
    beam,
    spec,
    phase,
    probe: ctrl,
    color,
    frequencyMHz: acq.frequencyMHz,
    harmonics: acq.harmonics,
    modelVersion: 1,
    timeS: 0,
    frameIntervalS: 1 / 30,
    seed: c.seed,
    sweepS: colorFrameTimeS(acq, color),
  });
  const vel = field.vel!,
    variance = field.variance!,
    power = field.power!;
  const gray = new Uint8ClampedArray(vel.length);
  applyConsole(frame, acq, createConsoleState(c.seed), gray);
  const mapping = computeSectorMapping(spec, width, height, false);
  const lut = buildScanLut(spec, mapping);
  const rgba = new Uint8ClampedArray(width * height * 4);
  scanConvertLut(gray, lut, rgba, acq.tintMap);
  const clean = rgba.slice();
  overlayColorField(rgba, lut, vel, variance, color, power, acq.tintMap, gray, frame.tissue);
  const mask = new Uint8Array(width * height);
  const labels = new Uint8Array(width * height);
  function empty() {
    return { n: 0, dark: 0, red: 0, blue: 0, green: 0, bright: 0, deep: 0 };
  }
  const counts = Array.from({ length: 256 }, empty);
  let leak = 0,
    subP2 = 0;
  const hp = scene.heartPose;
  const mv = hp.valves.mitral;
  const origin = mitralRegurgitantOrigin(flow, hp);
  const ray = new HeartFrameBeam(heart, beam, spec, color);
  let pisa = 0;
  for (const p of lut.inPix) {
    const i = lut.li[p]! * spec.samples + lut.si[p]!;
    const st = frame.structure[i]!;
    const o = p * 4,
      r = rgba[o]!,
      g = rgba[o + 1]!,
      b = rgba[o + 2]!;
    const peak = Math.max(r, g, b),
      chroma = peak - Math.min(r, g, b);
    const t = frame.tissue[i]!;
    if (chroma > 0 && (t === Tissue.Myocardium || t === Tissue.Fibrous || t === Tissue.VesselWall)) leak++;
    // Mask by chroma alone. Darkness never excludes a pixel from the denominator.
    if (chroma < 15) continue;
    labels[p] = st;
    mask[p] = 1;
    const stat = counts[st]!;
    stat.n++;
    if (peak < 105) stat.dark++;
    if (r > 1.4 * g && r > 1.3 * b) stat.red++;
    if (b > 1.4 * g && b > 1.3 * r) stat.blue++;
    if (g > 1.15 * Math.max(r, b)) stat.green++;
    if (clean[o]! >= 146) stat.bright++;
    if (lut.rCm[p]! > 13) stat.deep++;
    // Register to the moving orifice. A genuine wrap on the anterior side
    // of the convergence dome is distinct from a posterior return under P2.
    if (id === mvp && view === 'plax' && st === S.LvCavity) {
      ray.line(lut.li[p]!);
      const range = ((lut.si[p]! + 0.5) * spec.depthCm) / spec.samples;
      const dx = ray.ox + range * ray.dx - hp.swingX - origin.x;
      const dy = ray.oy + range * ray.dy - origin.y;
      const dz = ray.oz + range * ray.dz - origin.z;
      if (dz > 0 && Math.hypot(dx, dy, dz) < 1.1) {
        pisa++;
        if (dx * mv.ux + dy * mv.uy < -0.18 && r > b && r >= g) subP2++;
      }
    }
  }
  assert.equal(leak, 0, view + ' chromatic wall pixels, including dropout');
  const stats = (label: S) => counts[label]!;
  // Demand one connected component on screen, not simply two coloured
  // compartments with a grey seam between the tips.
  function connected(from: S, to: S) {
    const seen = new Uint8Array(mask.length);
    for (const seed of lut.inPix) {
      if (!mask[seed] || seen[seed] || labels[seed] !== from) continue;
      const q = [seed];
      seen[seed] = 1;
      let a = 0,
        b = 0;
      for (let j = 0; j < q.length; j++) {
        const p = q[j]!;
        if (labels[p] === from) a++;
        if (labels[p] === to) b++;
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const k = p + dy * width + dx;
            if (mask[k] && !seen[k]) {
              seen[k] = 1;
              q.push(k);
            }
          }
      }
      if (a > 50 && b > 500) return true;
    }
    return false;
  }
  return {
    stats,
    connected,
    subP2,
    pisa,
    frame,
    spec,
    color,
    beam,
    heart,
    thorax,
    tables,
    flow,
    phase,
    hp: scene.heartPose,
    pxPerCm: mapping.pxPerCm,
  };
}

test('34 · PLAX MVP has a luminous, signed Vel-Var mosaic, a continuous neck and no posterior P2 return', () => {
  const { stats, subP2, pisa, connected } = acquire(panels[3]);
  const la = stats(S.LaCavity);
  assert.ok(la.n > 5000 && la.dark / la.n < 0.18, JSON.stringify(la));
  for (const n of [la.red, la.green, la.blue]) assert.ok(n > 0.07 * la.n && n < 0.5 * la.n, JSON.stringify(la));
  assert.ok(pisa > 500);
  assert.equal(subP2, 0);
  assert.ok(connected(S.LvCavity, S.LaCavity));
});

test('34 · mitral convergence and uninterrupted vena contracta in A4C MVP and functional MR', () => {
  for (const p of [panels[4], panels[5]]) {
    const { stats, connected } = acquire(p);
    const lv = stats(S.LvCavity);
    assert.ok(lv.blue > 400 && lv.red > 10, JSON.stringify(lv));
    assert.ok(connected(S.LvCavity, S.LaCavity), p[0]);
  }
});

test('34 · PSAX-AV has blue RVOT and PA with physiologic peak speed and little normal aliasing', () => {
  const { stats, connected, heart, frame, spec, beam, flow, hp, tables, phase } = acquire(panels[2]);
  assert.ok(connected(S.Rvot, S.PulmonaryArtery));
  const pa = stats(S.PulmonaryArtery),
    rvot = stats(S.Rvot);
  // The rounded cap on the ventricular side of the annulus contributes its deep blue to
  // RVOT. Check the combined count and the coloured extent on both sides of the valve.
  const report = JSON.stringify({ pa, rvot });
  assert.ok(rvot.blue > 3400 && pa.blue > 300 && rvot.blue + pa.blue > 4000, report);
  assert.ok(rvot.n > 5000 && pa.n > 11000 && pa.red < 0.02 * pa.n && rvot.red < 0.02 * rvot.n, report);
  const hb = new HeartFrameBeam(heart, beam, spec);
  let peak = 0;
  for (let i = 0; i < frame.structure.length; i++) {
    if (frame.structure[i] !== S.PulmonaryArtery || frame.tissue[i] !== Tissue.Blood) continue;
    hb.line(Math.floor(i / spec.samples));
    const r = (((i % spec.samples) + 0.5) * spec.depthCm) / spec.samples;
    const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(
      flow,
      tables,
      hp,
      phase,
      hb.ox + r * hb.dx,
      hb.oy + r * hb.dy,
      hb.oz + r * hb.dz,
      f,
      S.PulmonaryArtery,
    );
    peak = Math.max(peak, Math.hypot(f.vx, f.vy, f.vz));
  }
  assert.ok(peak >= 0.75 && peak <= 0.9, 'PA peak ' + peak);
});

test('34 · A5C AS displays accelerating LVOT and mixed post-stenotic blood across bright cusps', () => {
  const { stats, connected } = acquire(panels[9]);
  assert.ok(stats(S.Lvot).blue > 200);
  assert.ok(stats(S.AorticRoot).bright > 300);
  for (const st of [S.AorticRoot, S.AscendingAorta]) {
    const a = stats(st);
    assert.ok(a.n > 1500 && a.green > 300 && a.red > 300 && a.blue > 300, JSON.stringify(a));
  }
  assert.ok(connected(S.Lvot, S.AscendingAorta));
});

test('34 · PH contains the tricuspid plane and dilated RA, RV convergence and deep TR', () => {
  const [id, , phase] = panels[11];
  for (const view of ['a4c', 'rv-focused'] as const) {
    const { stats, frame, spec, color, pxPerCm, connected } = acquire([id, view, phase]);
    if (view === 'a4c') assert.ok(connected(S.RvCavity, S.RaCavity));
    let clipped = 0,
      inside = 0;
    for (let i = 0; i < frame.structure.length; i++) {
      const st = frame.structure[i];
      if (st !== S.RaCavity && st !== S.RvCavity && st !== S.TricuspidValve) continue;
      const theta = ((Math.floor(i / spec.samples) + 0.5) / spec.lines - 0.5) * spec.sectorRad;
      const r = (((i % spec.samples) + 0.5) * spec.depthCm) / spec.samples;
      if (
        theta < color.boxThetaMinRad ||
        theta > color.boxThetaMaxRad ||
        r < color.boxRMinCm ||
        r > color.boxRMaxCm
      )
        clipped++;
      else inside++;
    }
    assert.ok(inside > 500);
    assert.equal(clipped, 0);
    const ra = stats(S.RaCavity);
    assert.ok(ra.n / pxPerCm ** 2 > 8 && ra.deep > 500 && stats(S.RvCavity).blue > 200, JSON.stringify(ra));
  }
});

test('34 · normal filling funnel, laminar LVOT and asymmetric MS flame', () => {
  assert.ok(acquire(panels[0]).stats(S.LaCavity).red > 500);
  assert.ok(acquire(panels[1]).stats(S.Lvot).blue > 500);
  const { stats, tables, phase, hp, flow } = acquire(panels[6]);
  assert.ok(stats(S.LvCavity).green > 1000 && stats(S.LaCavity).red > 500);
  function flank(x: number, z: number) {
    const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    inflowJet(
      tables,
      tables.mitralFlowMlps,
      phase,
      flow.inflowWaveCmps,
      x,
      0,
      z,
      flow.mvR * 1.05,
      flow.mvAreaCm2,
      (zr) => inflowAxial(zr, hp.lengthNow, true),
      flow.turbulence['mitral-inflow'] ?? 0.04,
      f,
      flow.inflowTailFadeCapPhase,
    );
    return f.vz;
  }
  const delta = [2, 2.5, 3, 3.5].map((z) => Math.abs(flank(0.7, z) - flank(-0.7, z)));
  assert.ok(Math.max(...delta) > 0.04, JSON.stringify(delta));
});

test('34 · aortic convergence and dispersed parabolic holodiastolic reversal', () => {
  const ar = acquire(panels[7]);
  assert.ok(ar.connected(S.AorticRoot, S.LvCavity));
  const root = ar.stats(S.AorticRoot);
  assert.ok(root.red > 300 && root.blue > 300, JSON.stringify(root));
  const { stats, heart, thorax, tables, hp, phase, flow } = acquire(panels[8]);
  assert.ok(stats(S.AorticArch).red > 5000);
  const [a, b] = buildAorticNetwork(heart, thorax, tables, hp, phase).edges[AORTIC_DESCENDING_EDGE]!;
  const axis = sub(b.p, a.p),
    direction = scale(axis, 1 / Math.sqrt(dot(axis, axis)));
  const normal = orthonormalBasis(direction).u;
  function reversal(r: number) {
    const p = add(scale(add(a.p, b.p), 0.5), scale(normal, (r * (a.radiusCm + b.radiusCm)) / 2));
    const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(flow, tables, hp, phase, p.x, p.y, p.z, f, S.DescendingAorta);
    return { speed: -(f.vx * direction.x + f.vy * direction.y + f.vz * direction.z), spread: f.dispersion };
  }
  const center = reversal(0),
    wall = reversal(0.8);
  assert.ok(
    center.spread > 0 && wall.spread > center.spread && wall.speed > 0 && center.speed / wall.speed >= 2,
    JSON.stringify({ center, wall }),
  );
});

test('34 · A3C SAM keeps the anterior leaflet separate from both high-velocity streams', () => {
  const early = acquire(panels[10]);
  assert.ok(early.stats(S.Lvot).n > 500);
  const mid = acquire(['hocm-sam', 'a3c', 0.29]);
  assert.ok(mid.stats(S.LaCavity).green > 500 && mid.stats(S.Lvot).n > 500);
  assert.equal(mid.stats(S.MitralAnterior).n, 0);
});

test('34 · graded phasor averaging, finite laminar packet texture and coherent wrapped core', () => {
  let last = colorSpatialMix(0.45, 0);
  assert.ok(last > 0.05);
  for (let j = 1; j <= 100; j++) {
    const next = colorSpatialMix(0.45, j / 100);
    assert.ok(next > last && next - last < 0.004);
    last = next;
  }
  assert.ok(last < 0.3);
  const grid = (value: number) => new Float32Array(64 ** 2).fill(value);
  const estimate = (v: number, sd: number) =>
    kasaiEstimate(
      grid(v),
      grid(sd),
      grid(1),
      40,
      120,
      64,
      64,
      0.66,
      0.2,
      { realization: 7, seed: 413 },
      undefined,
      { samples: 320, lines: 160, depthCm: 16, sectorRad: 1.396 },
    ).velocity;
  const mean = (a: Float32Array) => a.reduce((x, y) => x + y, 0) / a.length;
  const laminar = estimate(0.45, 0.02);
  const rms = Math.sqrt(mean(laminar.map((x) => x * x)) - mean(laminar) ** 2);
  assert.ok(rms > 0.01 && rms < 0.05, String(rms));
  const core = estimate(-1.82, 0.7);
  const agreement = mean(core.map((x) => Math.cos((Math.PI * (x + 1.82)) / 0.66)));
  assert.ok(agreement > 0.7, String(agreement));
});

test('34 · a transverse stream retains its central Doppler null after scan conversion', () => {
  const spec = { lines: 96, samples: 128, sectorRad: 1.2, depthCm: 16, focusCm: 8, elevationSamples: 1 };
  const frame = allocPolarFrame(spec);
  frame.tissue.fill(Tissue.Blood);
  frame.transmission.fill(1);
  const field = allocColorField(frame.tissue.length);
  const color = { ...DEFAULT_COLOR, boxThetaMinRad: -0.55, boxThetaMaxRad: 0.55, scaleMps: 0.66 };
  computeColorField(
    frame,
    color,
    null,
    (_i, li, _si, s) => {
      const theta = ((li + 0.5) / spec.lines - 0.5) * spec.sectorRad;
      s.v = 0.8 * Math.sin(theta);
      s.vPerp = 0.8 * Math.cos(theta);
      s.disp = 0.04;
      s.present = 1;
    },
    field,
    { frequencyMHz: 2.5, harmonics: true },
    { realization: 7, seed: 202 },
  );
  const lut = buildScanLut(spec, computeSectorMapping(spec, 400, 400, false));
  const rgba = new Uint8ClampedArray(400 * 400 * 4);
  const gray = new Uint8ClampedArray(frame.tissue.length).fill(18);
  scanConvertLut(gray, lut, rgba, 'gray');
  overlayColorField(rgba, lut, field.vel, field.variance, color, field.power, 'gray', gray, frame.tissue);
  let axial = 0,
    transverse = 0;
  for (const p of lut.inPix) {
    if (rgba[4 * p] === rgba[4 * p + 2]) continue;
    const angle = Math.abs(lut.theta[p]!);
    if (angle < 0.04) transverse++;
    if (angle > 0.35) axial++;
  }
  assert.ok(axial > 500);
  assert.equal(transverse, 0);
});
