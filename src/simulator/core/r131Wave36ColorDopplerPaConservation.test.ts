import assert from 'node:assert/strict';
import test from 'node:test';
import { useSimStore } from '@/app/store';
import { A5C_COLOR_FRAMING_TILT_DEG, spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { loadCaseById } from '@/cases';
import { add, dot, lerp3, normalize, orthonormalBasis, scale, sub, type Vec3 } from '@/core/vec3';
import { REST_PATIENT, buildCaseModels } from '@/simulator/anatomy/caseModels';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { RVOT_INWARD_A, RVOT_INWARD_M, rvotContractionScale } from '@/simulator/anatomy/classify/rightVentricle';
import { computeHeartPose, heartAnchors, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { rvRadialState } from '@/simulator/anatomy/rv';
import { Structure, Tissue, makeSample } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { ColorFieldDriver } from '@/simulator/core/colorFieldDriver';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { autoTraceSpectralEnvelope } from '@/simulator/core/strip/autoTrace';
import {
  DEFAULT_COLOR,
  allocColorField,
  colorBoxForView,
  computeColorField,
  overlayColorField,
} from '@/simulator/doppler/color/colorDoppler';
import { buildFlowParams, FLOW_MASK_AR_JET, sampleFlow, trRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/flowField';
import { pulmonaryVelocityProfile } from '@/simulator/doppler/flow-primitives/pulmonaryFlow';
import {
  aorticRegurgitantFrame,
  mitralJetAngle,
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
  mrWallJetCentre,
  sampleRegurgitantJets,
} from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import {
  beamFrameFromPose,
  nudgedControl,
  plaxSurveyOffsetDeg,
  poseFromControl,
  steerSectorInPlane,
} from '@/simulator/probe/pose';
import { softTissueTransmission } from '@/simulator/renderer/acoustic/acoustics';
import { colorFrameTimeS } from '@/simulator/renderer/frameRate';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { colorMap, colorMapDefinesGlsl, colorMapGlsl } from '@/simulator/renderer/postprocess/colorMap';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { buildScanLut, computeSectorMapping, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, allocPolarFrame, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

const pulmonaryCases = [['normal-excellent-window', 75], ['pulmonary-hypertension-rv', 50]] as const;

test('36 · unit-area profile and signed PA flux through perpendicular sections over 512 phases', t => {
  for (const b of [0, 0.25, 0.5, 0.75, 1]) {
    let mean = 0;
    for (let i = 0; i < 1024; i++) mean += pulmonaryVelocityProfile(Math.sqrt((i + 0.5) / 1024), b) / 1024;
    assert.ok(Math.abs(mean - 1) < 0.00001 && pulmonaryVelocityProfile(1, b) === 0);
  }
  for (const [id, target] of pulmonaryCases) {
    const c = loadCaseById(id);
    const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, heart, tables, thorax);
    const a = heartAnchors(heart);
    const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const nr = 64, na = 12;
    let right = 0, left = 0, main = 0, distal = 0;
    assert.equal(tables.n, 512);
    for (let i = 0; i < tables.n; i++) {
      const phase = (i + 0.5) / tables.n;
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      // Midpoint quadrature of v · n dA dt. A centreline reading times an
      // assumed shape factor cannot detect a wrong disk integral.
      const sectionMl = (start: Vec3, end: Vec3, radius: number, station = 0.5) => {
        const centre = lerp3(start, end, station);
        const n = normalize(sub(end, start));
        const { u, v } = orthonormalBasis(n);
        let sum = 0;
        for (let k = 0; k < na; k++) {
          const theta = 2 * Math.PI * (k + 0.5) / na;
          const e = add(scale(u, Math.cos(theta)), scale(v, Math.sin(theta)));
          for (let j = 0; j < nr; j++) {
            const r = radius * (j + 0.5) / nr;
            const p = add(centre, scale(e, r));
            sampleFlow(flow, tables, hp, phase, p.x, p.y, p.z, fs, Structure.PulmonaryArtery);
            sum += (fs.vx * n.x + fs.vy * n.y + fs.vz * n.z) * r;
          }
        }
        return 100 * sum * radius / nr * (2 * Math.PI / na) * tables.rrS / tables.n;
      };
      right += sectionMl(a.paEnd, a.rpaEnd, a.rpaR);
      left += sectionMl(a.paEnd, a.lpaEnd, a.lpaR);
      const stj = { ...a.paStj, z: a.paStj.z + hp.pvZ };
      main += sectionMl(stj, a.paEnd, a.paR);
      distal += sectionMl(stj, a.paEnd, a.paR, 0.8);
    }
    const share = a.rpaR ** 2 / (a.rpaR ** 2 + a.lpaR ** 2);
    t.diagnostic(JSON.stringify({ id, right, left, total: right + left, main, distal }));
    for (const [ml, expected] of [[right, target * share], [left, target * (1 - share)],
      [right + left, target], [main, target], [distal, target]] as const) {
      assert.ok(Math.abs(ml / expected - 1) <= 0.02, JSON.stringify({ id, ml, expected }));
    }
  }
});

test('36 · guided pulmonary PW retains the dome, short PH acceleration and Flying-W', t => {
  for (const [id] of pulmonaryCases) {
    const core = new SimulatorCore(loadCaseById(id), baseInput());
    try {
      const viewId = 'psax-av';
      const { heart, thorax, tables } = core.models;
      const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
      core.setInput(baseInput({ probe }));
      core.step(0.025, false);
      const gate = core.request({ kind: 'canonicalControl', viewId, focus: 'rvot-pw' });
      assert.ok(gate?.kind === 'canonicalControl' && gate.cursorThetaRad != null && gate.gateDepthCm != null);
      const spectral = { ...spectralDefaultsFor('pw'), ...spectralDefaultForView('pw', viewId, id) };
      core.setInput(baseInput({
        probe: gate.control, modality: 'pw', spectral, cursorThetaRad: gate.cursorThetaRad,
        gateDepthCm: gate.gateDepthCm, display: { width: 868, height: 810 },
      }));
      for (let i = 0; i < 11; i++) core.step(0.1, false);
      const { data, cols, head, phase } = core.spectralStrip;
      assert.ok(data && head > 0);
      const trace = autoTraceSpectralEnvelope(data, cols, cols, spectral, 0, head - 1, true);
      const { pulmonaryOpenS: open, pulmonaryCloseS: close } = tables.timings;
      const band = (lo: number, hi: number) => trace.velocitiesMps.flatMap((v, i) => {
        const u = (phase[i]! * tables.rrS - open) / (close - open);
        return u >= lo && u < hi ? [-v] : [];
      });
      const early = Math.max(...band(0, 0.4)), dip = Math.min(...band(0.42, 0.55));
      const rebound = Math.max(...band(0.56, 0.75));
      for (let i = 0; i < 10; i++) core.step(0.1, false);
      const measured = core.request({ kind: 'autoMeasureStrip', target: 'rvot-at' });
      assert.ok(measured?.kind === 'autoMeasureStrip' && measured.result.ok && measured.result.target === 'rvot-at');
      const { peakVelocityMps, atMs, vtiCm } = measured.result;
      const peak = -peakVelocityMps;
      t.diagnostic(JSON.stringify({ id, peak, atMs, vtiCm, early, dip, rebound }));
      if (id === 'pulmonary-hypertension-rv') {
        assert.ok(peak >= 0.60 && peak <= 0.88 && atMs >= 65 && atMs <= 85);
        assert.ok(early > rebound && dip > 0.12 && rebound - dip > 0.08 * early);
        assert.ok(vtiCm > 8 && vtiCm < 14);
      } else {
        assert.ok(peak >= 0.8 && peak <= 1.05 && atMs >= 115 && atMs <= 145);
        assert.ok(vtiCm > 16 && vtiCm < 24);
      }
    } finally {
      core.dispose();
    }
  }
});
test('36 · P3 projects continuous signed blood flow from proximal RVOT through PV into PA', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const a = heartAnchors(heart);
  const phase = 0.24;
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
  const s = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, a.rvTapseCm, hp.state.contraction) * a.rvRadialScale;
  const moving = (p: Vec3, factor = 0) => {
    const k = rvotContractionScale(s, factor);
    return { x: p.x * k, y: p.y * k, z: p.z + hp.pvZ };
  };
  const path = [moving(a.rvotA, RVOT_INWARD_A), moving(a.rvotM, RVOT_INWARD_M), moving(a.rvotB), moving(a.paStj)];
  const probe = canonicalControl(getViewTarget('psax-av'), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, probe));
  const origin = torsoToHeart(heart.frame, beam.origin);
  const normal = sub(torsoToHeart(heart.frame, add(beam.origin, beam.normal)), origin);
  const sample = makeSample();
  const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  // Register the moving centres to the actual scan plane. A fast transverse
  // vector along a 3D centreline alone would not assure in-plane continuity.
  for (let i = 1; i < path.length; i++) for (let j = 0; j <= 10; j++) {
    const centre = lerp3(path[i - 1]!, path[i]!, j / 10);
    const p = sub(centre, scale(normal, dot(sub(centre, origin), normal)));
    const ray = normalize(sub(p, origin));
    assert.ok(classifyHeart(heart, hp, p.x, p.y, p.z, sample) && sample.tissue === Tissue.Blood);
    sampleFlow(flow, tables, hp, phase, p.x, p.y, p.z, fs, sample.structure);
    const axial = fs.vx * ray.x + fs.vy * ray.y + fs.vz * ray.z;
    assert.ok(axial > 0.14 && axial < 0.66, JSON.stringify({ i, j, axial }));
  }
});

test('36 · Vivid Vel-Var preserves sign and monotonic hue from DC to Nyquist on both sides', () => {
  // Evaluate the production shader itself through the project's GLSL translator.
  const source = colorMapGlsl().replace('vec3 colorMap(',
    '// src/simulator/renderer/postprocess/colorMap.ts: colorMap\nvec3 colorMap(');
  const shader = glslMirrors([colorMapDefinesGlsl() + '\n' + source]).find(m => m.glslName === 'colorMap')?.glsl;
  assert.ok(shader);
  const rgb: [number, number, number] = [0, 0, 0];
  for (let i = -128; i <= 128; i++) {
    const t = i / 128;
    let green = 0, hue = 0;
    for (let j = 0; j <= 64; j++) {
      const variance = j / 64;
      colorMap(t, 1, variance, true, rgb);
      const gl = shader(t, 1, variance, true, 0, 0) as number[];
      assert.ok(rgb.every((v, k) => v >= 0 && v <= 255 && Math.fround(v) === Math.fround(gl[k]!)));
      if (!t) {
        assert.deepEqual(rgb, [0, 0, 0]);
        continue;
      }
      const [r, g, b] = rgb;
      const signed = t > 0 ? r : b;
      assert.equal(t > 0 ? b : r, 0);
      assert.ok(signed > 0 && g >= green && g / signed >= hue, `t=${t} variance=${variance} rgb=${rgb}`);
      green = g;
      hue = g / signed;
      if (variance >= 0.5 && Math.abs(t) >= 0.1) assert.ok(signed >= (t > 0 ? 159 : 127));
      if (Math.abs(t) === 1) assert.ok(signed >= 250 && g >= 220);
    }
    if (Math.abs(t) === 0.5) assert.ok(green >= 200 && hue > 1.15 && hue < (t > 0 ? 1.3 : 1.9));
  }

  // Either sign of roundoff at the negative real axis represents the same
  // wrapped phase. The two *resolved* sides must still have opposite hues.
  const spec = { lines: 16, samples: 32, sectorRad: 1, depthCm: 16, focusCm: 8, elevationSamples: 1 };
  const lut = buildScanLut(spec, computeSectorMapping(spec, 64, 64, false));
  const field = allocColorField(spec.lines * spec.samples);
  const p = 32 * 64 + 32;
  lut.wl[p] = 0.5;
  lut.ws[p] = 0;
  const pixel = (v: number, next = v) => {
    field.vel.fill(v);
    field.vel[lut.idx[p]! + spec.samples] = next;
    field.variance.fill(0.8);
    const rgba = new Uint8ClampedArray(64 * 64 * 4);
    overlayColorField(rgba, lut, field.vel, field.variance, { ...DEFAULT_COLOR, scaleMps: 1 });
    const i = 4 * p;
    return rgba[i]! - rgba[i + 2]!;
  };
  assert.ok(pixel(0.94 + 1e-6, -0.94) < -100 && pixel(0.94 - 1e-6, -0.94) < -100);
  assert.ok(pixel(1 - 1e-6) > 100 && pixel(-1 + 1e-6) < -100);
});

test('36 · moving valve throats contain connected blood and directed flow before any Color processing', t => {
  const cases = [
    ['mvp-primary-mr', 'MVP', [0.22, 0.24, 0.25, 0.26, 0.28, 0.30, 0.34, 0.38]],
    ['hfref-severe-mr', 'MR', [0.16, 0.22, 0.28]],
    ['mitral-stenosis-severe', 'MS', [0.61, 0.64, 0.67]],
    ['aortic-regurgitation-severe', 'AR', [0.55, 0.61, 0.8]],
    ['aortic-stenosis-severe', 'AS', [0.16, 0.18, 0.25]],
    ['pulmonary-hypertension-rv', 'TR', [0.12, 0.17, 0.3, 0.45, 0.53]],
  ] as const;
  const apical = { x: 0, y: 0, z: 1 };
  const tissue = makeSample();
  const f = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  for (const [id, kind, phases] of cases) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, heart, tables, thorax);
    let min = Infinity;
    // Include the first and last active samples. Peak flow alone misses
    // solid A2/P2 tips when the pressure gradient is still developing.
    const active = {
      MVP: tables.mrFlowMlps, MR: tables.mrFlowMlps, TR: tables.trFlowMlps,
      MS: tables.mitralFlowMlps, AS: tables.aorticFlowMlps, AR: tables.arFlowMlps,
    }[kind];
    const sweep: number[] = [];
    if (kind === 'MVP') {
      // P2 is still coapted at the former early reference frame.
      assert.equal(sampleTable(active, 0.18), 0);
      assert.equal(sampleTable(tables.mrVelocityMps, 0.18), 0);
    }
    for (let i = 0; i < tables.n; i++) {
      const phase = (i + 0.5) / tables.n;
      if (sampleTable(active, phase) > 1) sweep.push(phase);
      // Sample the shorter prolapse window at all native phases AND
      // their midpoints, including both partially recruited shoulders.
      if (kind === 'MVP' && sampleTable(active, i / tables.n) > 1) sweep.push(i / tables.n);
    }
    assert.ok(sweep.length >= (kind === 'AS' ? 170 : 200));
    for (const phase of [...phases, ...sweep]) {
      const reference = phases.some(p => p === phase);
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      // Mitral opening is the midpoint of A2/P2, including the rheumatic valve in diastole.
      const av = kind === 'AR' || kind === 'AS' ? aorticRegurgitantFrame(flow, pose) : null;
      const o = av ? av.centre : kind === 'TR' ? trRegurgitantOrigin(flow, pose) : mitralRegurgitantOrigin(flow, pose);
      const axis = av ? scale(av.axis, kind === 'AR' ? -1 : 1)
        : kind === 'MS' ? apical : kind === 'TR' ? scale(apical, -1)
        : mrJetInitialDirection(mitralJetAngle(flow, pose));
      // Resolve the turn from axial PISA through the slit and into the eccentric jet.
      for (let k = -30; k <= 50; k++) {
        const d = k < 0 && kind === 'MVP' ? scale(apical, -1) : axis;
        const { x, y, z } = add(o, scale(d, k / 100));
        const hx = x + pose.swingX;
        const where = kind + ' phase ' + phase + ' at ' + k / 10 + ' mm';
        assert.ok(classifyHeart(heart, pose, hx, y, z, tissue), where);
        assert.equal(tissue.tissue, Tissue.Blood, where);
        sampleFlow(flow, tables, pose, phase, hx, y, z, f, tissue.structure);
        const along = d.x * f.vx + d.y * f.vy + d.z * f.vz;
        assert.ok(along > 0, where + ' speed ' + along);
        if (reference) {
          assert.ok(along > 0.45, where + ' speed ' + along);
          min = Math.min(min, along);
        }
      }
      if (kind === 'MS' && reference) {
        // A real laminar hemisphere upstream, not a velocity floor at the valve.
        const { x, y } = flow.mvCenter;
        sampleFlow(flow, tables, pose, phase, x + pose.swingX + 0.6, y + 0.38, pose.zAnn - 0.8, f, Structure.LaCavity);
        const speed = sampleTable(tables.mitralFlowMlps, phase) / (200 * Math.PI);
        assert.ok(Math.abs(Math.hypot(f.vx, f.vy, f.vz) - speed) < 1e-5);
        assert.ok(f.vx < 0 && f.vz > 0 && f.dispersion <= 0.1);
      }
      if (kind === 'AR' && av && phase === 0.61) {
        // Follow the bent centreline, isolating AR from the crossing mitral E wave.
        const bend = sub({ x: 0, y: 1, z: 0 }, scale(av.axis, av.axis.y));
        let lastSpeed = Infinity, lastSpread = Infinity;
        for (const cm of [4, 5, 5.5, 5.75]) {
          const p = add(add(o, scale(axis, cm)), scale(bend, -0.11 * (cm - 0.35)));
          const ar = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
          sampleRegurgitantJets(flow, tables, pose, phase, p.x, p.y, p.z, ar, FLOW_MASK_AR_JET);
          const speed = Math.hypot(ar.vx, ar.vy, ar.vz);
          assert.ok(speed > 0 && speed < lastSpeed && ar.dispersion < lastSpread);
          if (cm === 4) assert.ok(speed > 1 && ar.dispersion > 0.3);
          lastSpeed = speed;
          lastSpread = ar.dispersion;
        }
        assert.ok(lastSpread < 0.02 && lastSpeed < 0.1);
      }
      if (kind === 'MVP' && phase === 0.24) {
        const wall = mrWallJetCentre(flow, pose, 0);
        assert.ok(wall && o.x - wall.x > 1.7, 'prolapse must reach the medial atrial wall');
      }
      if (kind === 'MR') assert.equal(mrWallJetCentre(flow, pose, 0), null);
    }
    t.diagnostic(kind + ' minimum reference speed ' + min.toFixed(3) + ' m/s, additional phases ' + sweep.length);
  }
});

test('36 · polar grain survives smoothing without losing laminar or wrapped jet velocity', () => {
  const spec = { lines: 160, samples: 320, depthCm: 16, sectorRad: 1.396, focusCm: 8, elevationSamples: 3 };
  const frame = allocPolarFrame(spec);
  frame.tissue.fill(Tissue.Blood);
  for (let i = 0; i < frame.transmission.length; i++)
    frame.transmission[i] = softTissueTransmission(((i % spec.samples) + 0.5) * spec.depthCm / spec.samples, 2.5, false);
  const color = { ...DEFAULT_COLOR, scaleMps: 0.66, boxRMinCm: 5.6, boxRMaxCm: 10.4,
    boxThetaMinRad: -0.42, boxThetaMaxRad: 0.42 };
  const k = Math.PI / color.scaleMps;
  // RMS chord length on the phase circle. Comparing one gate to eight
  // distinguishes fine packet grain from both a smooth field and white noise.
  function grain(v: number, disp: number) {
    const field = allocColorField(frame.tissue.length);
    let n = 0, re = 0, im = 0, near = 0, far = 0;
    const delta = (i: number, d: number) => 2 - 2 * Math.cos(k * (field.vel[i]! - field.vel[i + d]!));
    for (let realization = 0; realization < 4; realization++) {
      computeColorField(frame, color, null, (_i, _l, _s, o) => {
        o.v = v;
        o.disp = disp;
        o.present = 1;
      }, field, { frequencyMHz: 2.5, harmonics: true }, { seed: 413, realization });
      for (let l = 48; l < 112; l++) for (let s = 128; s < 192; s++) {
        const i = l * spec.samples + s;
        const error = k * (field.vel[i]! - v);
        re += Math.cos(error);
        im += Math.sin(error);
        near += delta(i, 1) + delta(i, spec.samples);
        far += delta(i, 8) + delta(i, 8 * spec.samples);
        n++;
      }
    }
    return { local: Math.sqrt(near / (2 * n)), ratio: Math.sqrt(near / far),
      coherence: Math.hypot(re, im) / n, bias: Math.abs(Math.atan2(im, re) / k) };
  }
  const lam = grain(0.45, 0.05), jet = grain(-1.82, 0.43);
  assert.ok(lam.local > 0.04 && lam.local < 0.06 && lam.ratio > 0.25 && lam.ratio < 0.4, JSON.stringify(lam));
  assert.ok(lam.coherence > 0.99 && lam.bias < 0.02, JSON.stringify(lam));
  assert.ok(jet.local > 0.47 && jet.ratio > 0.6 && jet.ratio < 0.75, JSON.stringify(jet));
  assert.ok(jet.coherence > 0.78 && jet.bias < 0.05, JSON.stringify(jet));
});

const width = 868, height = 810;
type View = 'plax' | 'a3c' | 'a4c' | 'a5c';

// Match the R129 console, sweep and scan conversion. A sequence shares real
// packet history. The optional deep acquisition measures *beyond* the preset.
function* acquire(id: string, view: View, phases: readonly number[], fullDepth = false) {
  const c = loadCaseById(id);
  assert.equal(c.id, id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const flow = buildFlowParams(c, heart, tables, thorax);
  const acq = { ...DEFAULT_ACQUISITION, depthCm: view === 'a4c' || fullDepth ? 18 : 16, sectorDeg: view === 'a4c' ? 100 : 80 };
  const spec = polarSpecFor(acq, 'high');
  const base = canonicalControl(getViewTarget(view), heart, thorax);
  const probe = view === 'a4c' ? steerSectorInPlane(base, -6)
    : view === 'a5c' ? nudgedControl(base, A5C_COLOR_FRAMING_TILT_DEG, 0) : base;
  const beam = beamFrameFromPose(poseFromControl(thorax, probe));
  const box = colorBoxForView(view, acq.depthCm, spec.sectorRad, plaxSurveyOffsetDeg(probe), c.anatomy.rv.basalDiameterCm);
  const color = { ...DEFAULT_COLOR, ...box, scaleMps: 0.66, persistence: phases.length > 1 ? DEFAULT_COLOR.persistence : 0 };
  if (fullDepth) color.boxRMaxCm = acq.depthCm;
  const driver = new ColorFieldDriver();
  driver.resize(spec.lines * spec.samples);
  const state = createConsoleState(c.seed);
  const lut = buildScanLut(spec, computeSectorMapping(spec, width, height, false));
  const dt = phases.length > 1 ? (phases[1]! - phases[0]!) * tables.rrS : 1 / 30;
  const renderer = new ProceduralSliceRenderer();
  for (const [index, phase] of phases.entries()) {
    const scene = {
      heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks)),
      physics: scenePhysicsFor(c, acq),
    };
    const frame = allocPolarFrame(spec);
    renderer.render(scene, beam, spec, phase, frame);
    const { vel, variance, power } = driver.step({
      frame, scene, heart, flow, tables, beam, spec, phase, probe, color, frequencyMHz: acq.frequencyMHz,
      harmonics: acq.harmonics, modelVersion: 1, timeS: dt * index, frameIntervalS: dt, seed: c.seed,
      sweepS: colorFrameTimeS(acq, color),
    });
    assert.ok(vel && variance && power);
    const field = { vel, variance, power };
    const gray = new Uint8ClampedArray(field.vel.length);
    applyConsole(frame, acq, state, gray);
    const rgba = new Uint8ClampedArray(width * height * 4);
    scanConvertLut(gray, lut, rgba, acq.tintMap);
    const clean = rgba.slice();
    overlayColorField(rgba, lut, field.vel, field.variance, color, field.power, acq.tintMap, gray, frame.tissue);
    yield { phase, spec, frame, field, rgba, clean, lut };
  }
}

test('36 · seven jet perimeters feather into blood, preserving core chroma, MS convergence and AS halo contrast', t => {
  const panels = [
    ['mvp-primary-mr', 'plax', 0.25, [Structure.LaCavity]],
    ['mvp-primary-mr', 'a4c', 0.24, [Structure.LaCavity]],
    ['hfref-severe-mr', 'a4c', 0.22, [Structure.LaCavity]],
    ['mitral-stenosis-severe', 'a4c', 0.64, [Structure.LvCavity]],
    ['aortic-regurgitation-severe', 'plax', 0.61, [Structure.LvCavity, Structure.Lvot]],
    ['aortic-stenosis-severe', 'a5c', 0.18, [Structure.AorticRoot, Structure.AscendingAorta]],
    ['pulmonary-hypertension-rv', 'a4c', 0.17, [Structure.RaCavity]],
  ] as const;
  let hard = 0, rim = 0, leaks = 0;
  for (const [id, view, phase, target] of panels) {
    for (const { spec, frame, field, rgba, clean, lut } of acquire(id, view, [phase])) {
      const chroma = new Uint8Array(width * height);
      for (const p of lut.inPix) {
        const r = rgba[4 * p]!, g = rgba[4 * p + 1]!, b = rgba[4 * p + 2]!;
        chroma[p] = Math.max(r, g, b) - Math.min(r, g, b);
      }
      let core = 0, sum = 0, halo = 0, haloChroma = 0, pisa = 0, blue = 0, jet = 0, pits = 0, desaturated = 0;
      for (const p of lut.inPix) {
        const i = lut.li[p]! * spec.samples + lut.si[p]!;
        const tissue = frame.tissue[i], st = frame.structure[i]!;
        const r = rgba[4 * p]!, g = rgba[4 * p + 1]!, b = rgba[4 * p + 2]!;
        const c = chroma[p]!;
        if (c && (tissue === Tissue.Myocardium || tissue === Tissue.Fibrous || tissue === Tissue.VesselWall)) leaks++;
        if (id === 'mitral-stenosis-severe') {
          if (st === Structure.LaCavity && c >= 15) {
            pisa++;
            if (b > 1.4 * g && b > 1.3 * r) blue++;
          }
          // Select the receiving jet by its return, BEFORE rejecting black or achromatic pixels.
          if (st === Structure.LvCavity && field.variance[i]! >= 0.4 && field.power[i]! >= 0.45) {
            jet++;
            if (Math.max(r, g, b) < 130) pits++;
            if (c < 105) desaturated++;
          }
        }
        if (c < 15 || !target.some(s => s === st)) continue;
        const edge = Math.min(chroma[p - 1]!, chroma[p + 1]!, chroma[p - width]!, chroma[p + width]!);
        if (edge < 15) {
          rim++;
          if (edge === 0 && c >= 130) hard++;
        } else {
          core++;
          sum += c;
        }
        if (clean[4 * p]! > 185) {
          halo++;
          haloChroma += c;
        }
      }
      assert.ok(core > 1200 && sum / core > 120, JSON.stringify({ id, view, core, mean: sum / core }));
      if (id === 'mitral-stenosis-severe') {
        // Registered 20 × 9 px LA patch just proximal to the annulus. A
        // full wrap passing the wall filter must not open a black band here.
        let missing = 0;
        for (let y = 405; y < 414; y++) for (let x = 450; x < 470; x++) {
          if (chroma[y * width + x]! < 15) missing++;
        }
        t.diagnostic(JSON.stringify({ pisa, blue, jet, pits, desaturated, missing }));
        assert.ok(missing < 10 && desaturated / jet < 0.03);
        assert.ok(pisa > 2600 && blue > 150);
        assert.ok(jet > 9500 && pits / jet < 0.075);
      }
      if (id === 'aortic-stenosis-severe') {
        t.diagnostic(JSON.stringify({ halo, meanChroma: haloChroma / halo }));
        assert.ok(halo > 400 && haloChroma / halo > 125);
      }
    }
  }
  // 08c52ee: 333/4200 four-connected rim pixels jump from zero to >=130.
  t.diagnostic(JSON.stringify({ hard, rim, leaks }));
  assert.ok(rim > 3500 && hard / rim < 0.035);
  assert.equal(leaks, 0);
});

test('36 · P7 releases the RA variance plume during filling, including skipped frames', t => {
  for (const phases of [[0.14, 0.19, 0.24, 0.29, 0.34, 0.39, 0.44, 0.49, 0.54, 0.59, 0.64], [0.14, 0.39, 0.64]]) {
    for (const { phase, frame, spec, rgba, lut } of acquire('mitral-stenosis-severe', 'a4c', phases)) {
      if (phase !== 0.14 && phase < 0.54) continue;
      let green = 0, forward = 0;
      for (const p of lut.inPix) {
        if (frame.structure[lut.li[p]! * spec.samples + lut.si[p]!] !== Structure.RaCavity) continue;
        const r = rgba[4 * p]!, g = rgba[4 * p + 1]!, b = rgba[4 * p + 2]!;
        if (Math.max(r, g, b) - Math.min(r, g, b) < 15) continue;
        if (g > 1.15 * Math.max(r, b)) green++;
        if (r > 1.4 * g && r > 1.3 * b) forward++;
      }
      t.diagnostic(JSON.stringify({ phase, green, forward }));
      if (phase === 0.14) assert.ok(green > 100);
      else assert.ok(green < 50);
      if (phase === 0.64) assert.ok(forward > 300);
    }
  }
});

test('36 · P11 SAM presets include the unrestricted distal jet and posterior MR in A3C', t => {
  const get = useSimStore.getState;
  const saved = get();
  try {
    for (const view of ['a3c', 'a5c'] as const) {
      get().setMode('sandbox');
      get().loadCase('hocm-sam');
      get().setModality('2d');
      get().setTargetView(view);
      get().setModality('color');
      const { settings, color } = get();
      assert.equal(settings.depthCm, 18);
      assert.ok(color.boxRMaxCm >= 17 && color.boxRMaxCm <= settings.depthCm);
      for (const { spec, frame, field } of acquire('hocm-sam', view, [0.29], true)) {
        let atrium = 0, outflow = 0;
        for (let i = 0; i < field.vel.length; i++) {
          if (!Number.isFinite(field.vel[i]) || field.variance[i]! < 0.25) continue;
          const depth = ((i % spec.samples) + 0.5) * spec.depthCm / spec.samples;
          const st = frame.structure[i];
          if (st === Structure.LaCavity) atrium = Math.max(atrium, depth);
          if (st === Structure.Lvot || st === Structure.AorticRoot || st === Structure.AscendingAorta)
            outflow = Math.max(outflow, depth);
        }
        t.diagnostic(JSON.stringify({ view, atrium, outflow, box: color.boxRMaxCm }));
        assert.ok(outflow > 15.5 && (view !== 'a3c' || atrium > 14.4));
        assert.ok(Math.max(atrium, outflow) < color.boxRMaxCm - 0.5);
      }
    }
  } finally {
    useSimStore.setState(saved, true);
  }
});
