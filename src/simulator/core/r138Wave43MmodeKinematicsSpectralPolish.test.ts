import assert from 'node:assert/strict';
import { it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { add, dot, scale, sub, v3 } from '@/core/vec3';
import { AV_PHI0, aorticBellyOffsetCm } from '@/simulator/anatomy/aorticValve';
import { REST_PATIENT, buildCaseModels } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { arLeafletFlutter, samDrag } from '@/simulator/anatomy/mitralValve';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { Structure, Tissue, makeSample } from '@/simulator/anatomy/tissue';
import { skirtOffset } from '@/simulator/anatomy/valveSkirt';
import { buildBeatTables, cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { annularKinematics } from '@/simulator/cardiac-cycle/materialMotion';
import { caseOutflow } from '@/simulator/cardiac-cycle/outflow';
import { baseInput } from '@/simulator/core/baseInput';
import { MMODE_PRF_HZ, mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { spectralBeatFactors } from '@/simulator/core/strip/spectralSampler';
import { capture } from '@/simulator/doppler/spectral/spectralStripFixture';
import { SPECTRAL_BINS as N, spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { spreadTissuePower, tdiFibreVariance } from '@/simulator/doppler/spectral/tdiGate';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { HARMONIC_ELEVATION_WIDTH_SCALE, sliceHalfWidthCm } from '@/simulator/renderer/acoustic/acoustics';
import { effectiveBeamWidthBoost, lateralFwhmMm } from '@/simulator/renderer/acoustic/psf';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { PARAM_OFFSET, allocPacked, packScene } from '@/simulator/renderer/gpu/paramLayout';
import { glslMirrors } from '@/simulator/renderer/gpu/shaderMirrors';
import { NO_ARTIFACTS, applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, allocPolarFrame, polarSpecFor } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

function plaxScan(id: string, theta: number) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
  const acq = DEFAULT_ACQUISITION, spec = polarSpecFor(acq, 'high');
  const n = mmodeLineSamples(spec.depthCm);
  const renderer = new ProceduralSliceRenderer();
  function sceneAt(phase: number) {
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    return { heart, thorax, heartPose, physics: scenePhysicsFor(c, acq, { timeS: phase * tables.rrS }) };
  }
  function line(phase: number) {
    const scene = sceneAt(phase);
    const data = allocPolarFrame({ ...spec, lines: 1, samples: n });
    const grey = new Uint8ClampedArray(n);
    const pulse = Math.round(phase * tables.rrS * MMODE_PRF_HZ);
    renderer.renderMmodeLine(scene, beam, spec, n, theta, pulse,
      data.amplitude, data.structure, data.transmission, data.tissue, 5);
    applyConsole(data, acq, createConsoleState(pulse), grey, NO_ARTIFACTS, { noisePulses: 6, edgeStep: n / spec.samples });
    return { ...data, grey, scene };
  }
  return { tables, line, beam, spec, sceneAt, dr: spec.depthCm / n };
}

function quantile(values: number[], q: number) {
  assert.ok(values.length);
  return values.sort((a, b) => a - b)[Math.floor(q * values.length)]!;
}

it('43 · AV deployment, recoil and the HOCM notch join with continuous speed', () => {
  for (const id of ['normal-excellent-window', 'hocm-sam']) {
    const { tables, sceneAt } = plaxScan(id, 0.50);
    const { ejectionStartS: start, ejectionEndS: end } = tables.timings;
    const at = (t: number) => sceneAt(t / tables.rrS).heartPose.valves.aortic;
    const dt = 1e-6;
    for (const t of [start, start + 0.020, start + 0.052, end - 0.075, end - 0.022, end,
      ...[0.43, 0.614, 0.86].map(u => start + (end - start) * u)]) {
      const prev = at(t - dt), av = at(t), next = at(t + dt);
      for (const key of ['open', 'bowCm'] as const) {
        const jump = Math.abs(next[key] - 2 * av[key] + prev[key]) / dt;
        assert.ok(jump < 0.04, JSON.stringify({ id, t, key, jump }));
      }
    }
    assert.ok(at(start + 0.024).open < at(start + 0.050).open - 0.025);
    // Compare the pressure-driven response before applying SAM to the pose.
    const recoil = (ms: number) => cycleStateAt(tables, (end - ms / 1000) / tables.rrS).avOpen;
    assert.ok(recoil(25) < recoil(60) - 0.015);
    const bends = Array.from({ length: 60 }, (_, i) => at(start + (end - start) * (0.13 + i / 100)).bowCm);
    assert.ok(bends.filter((x, i) => i && x * bends[i - 1]! < 0).length >= 4);
    assert.ok(id === 'hocm-sam' ? Math.max(...bends) > 0.07 : Math.max(...bends.map(Math.abs)) < 0.03);
  }
});

it('43 · packed cusp motion and the GLSL belly projection have zero mirror mismatches', t => {
  const gpu = glslMirrors([GLSL_COMMON, GLSL_HEART]).find(m => m.tsName === 'aorticBellyOffsetCm')?.glsl;
  assert.ok(gpu);
  const packed = allocPacked();
  let samples = 0;
  for (const id of ['normal-excellent-window', 'hocm-sam', 'aortic-stenosis-severe']) {
    const { beam, spec, sceneAt } = plaxScan(id, 0.5);
    for (let i = 0; i < 28; i++) {
      const scene = sceneAt(i / 48);
      packScene(scene, beam, spec, packed);
      const av = scene.heartPose.valves.aortic;
      const bow = packed.data[PARAM_OFFSET.AVC_BOW_CM!]!;
      assert.equal(bow, Math.fround(av.bowCm));
      assert.equal(packed.data[PARAM_OFFSET.AVC_OPEN!]!, Math.fround(av.open));
      for (let j = -128; j < 128; j++) {
        const phi = Math.fround(j * Math.PI / 128);
        const offset = aorticBellyOffsetCm(bow, phi);
        assert.equal(gpu(bow, phi), offset);
        assert.ok(Math.abs(offset - bow * Math.cos(phi - AV_PHI0)) <= 0.0013 * Math.abs(bow));
        samples++;
      }
    }
  }
  t.diagnostic(`${samples} exact projections using packed motion`);
});

it('43 · HOCM diastolic root stays dark up to the moving closure echo', t => {
  const { line } = plaxScan('hocm-sam', 0.50);
  const anterior: number[] = [];
  for (let k = 24; k < 50; k++) {
    const { grey, structure, tissue } = line(k / 50);
    const blood = (s: number, i: number) => s === Structure.AorticRoot && tissue[i] === Tissue.Blood;
    const a = structure.findIndex(blood), b = structure.findLastIndex(blood);
    const mid = (a + b) >> 1;
    assert.ok(a > 0 && Math.max(...grey.subarray(mid - 20, mid + 20)) >= 100);
    for (let j = a + 10; j < mid - 17; j++) if (blood(structure[j]!, j)) anterior.push(grey[j]!);
  }
  const p95 = quantile(anterior, 0.95);
  t.diagnostic(JSON.stringify({ anterior: anterior.length, p95 }));
  assert.ok(anterior.length > 950 && p95 < 12);
});

it('43 · calcific layers frame a narrow dark slit with a separate distal cusp and LA shadow', t => {
  const angle = 0.49;
  const { beam, spec, dr, line } = plaxScan('aortic-stenosis-severe', angle);
  const cos = Math.cos(angle), sin = Math.sin(angle);
  const axis = add(scale(beam.forward, cos), scale(beam.lateral, sin));
  const lateral = add(scale(beam.lateral, cos), scale(beam.forward, -sin));
  const q = makeSample();
  const slit: number[] = [], relief: number[] = [];
  let bright = 0, support = 0;
  for (let k = 0; k < 48; k++) {
    const { scene, grey, structure, transmission } = line(k / 48);
    // Independent r122 aperture. The distal edge can be outside the central pencil.
    const classify = sceneClassifier(scene);
    const { frequencyMHz, harmonics, beamWidth, windowAttenuation } = scene.physics;
    const boost = effectiveBeamWidthBoost(beamWidth, windowAttenuation, harmonics);
    const hits: number[] = [];
    for (let j = Math.floor(5 / dr); j < 12 / dr; j++) {
      const r = dr * (j + 0.5), p = add(beam.origin, scale(axis, r));
      const dl = lateralFwhmMm(r, spec.focusCm, frequencyMHz, harmonics, boost) / (20 * cos);
      const de = sliceHalfWidthCm(r) * (harmonics ? HARMONIC_ELEVATION_WIDTH_SCALE : 1);
      for (const [u, v] of [[0, 0], [dl, 0], [-dl, 0], [0, de], [0, -de]] as const) {
        const kind = classify(p.x + u * lateral.x + v * beam.normal.x,
          p.y + u * lateral.y + v * beam.normal.y, p.z + u * lateral.z + v * beam.normal.z, q);
        if (kind === 2 && q.structure === Structure.AorticValve) { hits.push(j); break; }
      }
    }
    if (hits.length && (hits.at(-1)! - hits[0]!) * dr > 0.5) {
      support++;
      const mid = (hits.at(-1)! + hits[0]!) / 2;
      if (hits.some(j => j >= mid && Math.max(...grey.subarray(j - 2, j + 3)) >= 100)) bright++;
    }
    const u = scene.heartPose.state.ejectionProgress!;
    if (u < 0.25 || u > 0.67) continue;
    const a = structure.indexOf(Structure.AorticValve);
    const b = structure.lastIndexOf(Structure.AorticValve);
    assert.ok(a > 0 && b > a);
    // Longest contiguous low-return interval between the cusp reflections.
    let run = 0, width = 0, rear = 0;
    for (let j = a; j <= b; j++) {
      if (grey[j]! < 65) { run++; continue; }
      if (run > width && j - run > a) { width = run; rear = j - 1; }
      run = 0;
    }
    slit.push(10 * dr * width);
    const front = rear - width;
    let dip = 0;
    for (let j = a + 3; j < front - 3; j++) {
      const near = Math.max(...grey.subarray(a - 4, j - 2));
      const far = Math.max(...grey.subarray(j + 3, front + 1));
      dip = Math.max(dip, Math.min(near, far) - grey[j]!);
    }
    relief.push(dip);
    assert.ok(transmission[Math.floor(11.5 / dr)]! < 0.04 * transmission[a]!);
    const la = grey.subarray(Math.ceil(9.5 / dr), Math.floor(13 / dr));
    assert.ok(la.filter(g => g < 50).length > 0.80 * la.length);
  }
  t.diagnostic(JSON.stringify({ bright, support, slit, relief }));
  assert.equal(support, 40);
  assert.ok(bright >= 28 && slit.length >= 6);
  assert.ok(slit.every(mm => mm >= 4 && mm <= 7));
  assert.ok(quantile(relief, 0.5) >= 10);
});

it('43 · MS has a measurable E–F descent, two fibrous faces and no deep column dropout', t => {
  const scan = plaxScan('mitral-stenosis-severe', 0.11);
  const layers: number[] = [];
  const rows = Array.from({ length: 33 }, (_, i) => {
    const { structure, grey } = scan.line((112 + i) / 160);
    const lo = structure.indexOf(Structure.MitralAnterior), hi = structure.lastIndexOf(Structure.MitralAnterior);
    assert.ok(lo > 0 && hi - lo >= 6);
    // The dip must lie inside the leaflet, between two resolved faces.
    const dip = Math.min(...grey.subarray(lo + 3, hi - 2));
    const j = grey.indexOf(dip, lo + 3);
    const a = Math.max(...grey.subarray(lo, j)), b = Math.max(...grey.subarray(j + 1, hi + 1));
    layers.push(Math.min(a, b) - dip);
    return grey.indexOf(Math.max(a, b), lo);
  });
  const slope = rows.reduce((sum, y, i) => sum + (i - 16) * y, 0) /
    rows.reduce((sum, _, i) => sum + (i - 16) ** 2, 0) * 160 * scan.dr * 10 / scan.tables.rrS;
  assert.ok(slope > 6 && slope < 12 && quantile(layers, 0.5) > 18);
  // A neighbouring cursor crosses the mineralized PML obliquely. A
  // single dark subray used to blank the entire 10–14 cm path.
  const oblique = plaxScan('mitral-stenosis-severe', 0.06);
  const distal = Array.from({ length: 29 }, (_, i) => {
    const { grey } = oblique.line((112 + i) / 160);
    const band = grey.subarray(Math.round(10 / oblique.dr), Math.round(14 / oblique.dr));
    return band.reduce((sum, g) => sum + g, 0) / band.length;
  });
  const jump = Math.max(...distal.slice(1).map((x, i) => Math.abs(x - distal[i]!)));
  t.diagnostic(JSON.stringify({ slope, layerContrast: quantile(layers, 0.5), darkest: Math.min(...distal), jump }));
  assert.ok(Math.min(...distal) > 40 && jump < 10);
});

it('43 · AR flutter dominates the displayed AML slope and its phase varies across beats', t => {
  const { line, dr, tables } = plaxScan('aortic-regurgitation-severe', 0.20);
  const edge = Array.from({ length: 85 }, (_, i) => {
    const { structure, grey } = line(0.59 + i / 400);
    const lo = structure.indexOf(Structure.MitralAnterior), hi = structure.lastIndexOf(Structure.MitralAnterior);
    assert.ok(lo > 0);
    const peak = Math.max(...grey.subarray(lo, hi + 1));
    let j = lo - 10;
    while (j < hi && grey[j]! < peak * 0.75) j++;
    return j * dr;
  });
  // Include the slow scallop band in the search. Differentiate the
  // measured ridge so the overall E-wave descent cannot dominate it.
  let hz = 0, strongest = 0;
  for (let f = 8; f <= 60; f++) {
    let re = 0, im = 0;
    for (let i = 1; i < edge.length; i++) {
      const a = 2 * Math.PI * f * i * tables.rrS / 400;
      const d = edge[i]! - edge[i - 1]!;
      re += d * Math.cos(a);
      im += d * Math.sin(a);
    }
    const power = Math.hypot(re, im) / edge.length;
    if (power > strongest) { strongest = power; hz = f; }
  }
  t.diagnostic(JSON.stringify({ hz, strongest }));
  assert.ok(hz >= 22 && hz <= 42 && strongest > 0.006);
  const flutter = (beat: number) => arLeafletFlutter(1, 0.9, 0.68, tables.rrS, beat);
  assert.ok(Math.abs(flutter(0) - flutter(1)) > 0.02);
});

it('43 · the SAM arch stays bright above a dark cavity and eases into closure', t => {
  const { line, dr } = plaxScan('hocm-sam', 0.12);
  const blood: number[] = [];
  let minimum = 255;
  for (let i = 0; i < 118; i++) {
    const p = i / 234;
    const { structure, tissue, grey } = line(p);
    const a = structure.indexOf(Structure.MitralAnterior), b = structure.lastIndexOf(Structure.MitralAnterior);
    assert.ok(a > 0);
    minimum = Math.min(minimum, Math.max(...grey.subarray(a, b + 1)));
    if (p < 0.25 || p > 0.40) continue;
    for (let j = Math.ceil(7 / dr); j < 11 / dr; j++) if (tissue[j] === Tissue.Blood) blood.push(grey[j]!);
  }
  const p90 = quantile(blood, 0.9);
  t.diagnostic(JSON.stringify({ minimum, p90 }));
  assert.ok(minimum >= 100 && blood.length > 3000 && p90 < 55);
  assert.ok(samDrag(0.99) < 0.03 && samDrag(1) === 0);
});

it('43 · the posterior sac echo varies in strength while the effusion stays dark', () => {
  const { line } = plaxScan('pericardial-effusion-tamponade', -0.04);
  const peaks = Array.from({ length: 24 }, (_, i) => {
    const { structure, grey } = line(i / 24);
    const end = structure.lastIndexOf(Structure.PericardialEffusion);
    assert.ok(end > 0 && grey[end - 25]! < 20);
    return Math.max(...grey.subarray(end + 1, end + 8));
  });
  assert.ok(Math.min(...peaks) > 100 && quantile(peaks, 0.9) - quantile(peaks, 0.1) > 15);
});

it('43 · the lateral tricuspid hinge dominates the full 3–14 mm posterior interval', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const probe = focusAnalyticRightVentricle(canonicalControl(getViewTarget('rv-focused'), heart, thorax),
    heart, thorax, tables);
  const beam = beamFrameFromPose(poseFromControl(thorax, probe));
  const input = baseInput({ probe, modality: 'm-mode', display: { width: 240, height: 260 } });
  const core = new SimulatorCore(c, input);
  try {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
    assert.ok(aim?.kind === 'canonicalControl' && aim.cursorThetaRad !== undefined && aim.gateDepthCm !== undefined);
    const theta = aim.cursorThetaRad;
    const axis = add(scale(beam.forward, Math.cos(theta)), scale(beam.lateral, Math.sin(theta)));
    core.setInput({ ...input, cursorThetaRad: theta, gateDepthCm: aim.gateDepthCm });
    for (let i = 0; i < 10; i++) core.step(0.10, false);
    const { grey, cols, samples, head, phase } = core.mmodeStrip!;
    const dr = input.settings.depthCm / samples;
    const secondary: number[] = [];
    for (let i = 0; i < head; i++) {
      // The independent material hinge restricts the search for the
      // measured peak. Count the entire distal return, including lung.
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase[i]!));
      const [x, y, z, r] = hp.valves.tvRing;
      const hinge = heartToTorso(heart.frame, v3(x - r + hp.swingX, y, z + skirtOffset(hp.valves.tv, Math.PI)));
      const center = Math.round(dot(sub(hinge, beam.origin), axis) / dr);
      const at = (j: number) => grey[j * cols + i]!;
      let row = center, runnerUp = 0;
      for (let j = center - 12; j <= center + 12; j++) if (at(j) > at(row)) row = j;
      assert.ok(at(row) >= 170);
      for (let j = row + 15; j <= row + 70; j++) runnerUp = Math.max(runnerUp, at(j));
      secondary.push(runnerUp);
    }
    const p90 = quantile(secondary, 0.9);
    t.diagnostic(JSON.stringify({ head, p90 }));
    assert.ok(head >= 110 && p90 < 150);
  } finally {
    core.dispose();
  }
});

it('43 · Flying-W onset has isotropic grain without vertical combs and LVOT stays quiet after closure', () => {
  const pa = capture('pulmonary-hypertension-rv', 'pa-valve', 'psax-av');
  const open = pa.tm.pulmonaryOpenS;
  let windows = 0, stripes = 0, dx2 = 0, dy2 = 0;
  for (const i of pa.during(open + 0.024, open + 0.090)) {
    if (!i || i === pa.columns.length - 1) continue;
    const residual: number[] = [];
    for (let b = 1; b < N; b++) {
      if (pa.velocity(b) > -0.085 || pa.velocity(b) < -0.355) continue;
      const g = pa.gray(i, b);
      dx2 += (g - pa.gray(i - 1, b)) ** 2;
      dy2 += (g - pa.gray(i, b - 1)) ** 2;
      // A tooth stands out from both neighbours over at least 12 velocity cells.
      residual.push(g - 0.5 * (pa.gray(i - 1, b) + pa.gray(i + 1, b)));
      if (residual.length < 12) continue;
      windows++;
      if (Math.abs(residual.reduce((sum, x) => sum + x, 0)) > 12 * 0.10) stripes++;
      residual.shift();
    }
  }
  assert.ok(windows > 1000 && dx2 > 0 && Math.sqrt(dx2 / dy2) > 0.65 && Math.sqrt(dx2 / dy2) < 1.4);
  assert.equal(stripes, 0);
  const crest = pa.during(open + 0.063, open + 0.092);
  const rim = pa.band(crest, -0.62, -0.49);
  assert.ok(rim > 0.32 && rim > 2 * pa.band(crest, -0.26, -0.10));
  const lvot = capture('normal-excellent-window', 'lvot-pw-intercostal', 'a5c');
  const early = lvot.during(lvot.tm.mitralOpenS + 0.009, lvot.tm.mitralOpenS + 0.120);
  assert.ok(early.length > 35 && Math.max(...early.map(i => lvot.band([i], 0.07, 0.14))) < 0.05);
});

function cwCrest(r: ReturnType<typeof capture>, sign = -1) {
  const frames = r.during(0, r.rrS);
  const peak = r.peak(frames, sign);
  const crest = frames.filter(i => r.edge(i, sign) > 0.91 * peak);
  const layer = (lo: number, hi: number) => crest.reduce((sum, i) => {
    const v = sign * r.edge(i, sign);
    return sum + r.band([i], lo * v, hi * v);
  }, 0) / crest.length;
  return { peak, layer };
}

it('43 · CW closure tapers over 2–3 columns, jet borders feather beyond the trace and MVP clears ECG', () => {
  const as = capture('aortic-stenosis-severe', 'av-cw', 'a5c');
  const click = as.columns.filter(i => Math.abs(as.time(i) - as.tm.ejectionEndS) < 0.010)
    .map(i => as.band([i], 0.60, 0.85));
  const peak = Math.max(...click), center = click.indexOf(peak);
  const lit = click.filter(g => g > 0.20).length;
  assert.ok(peak > 0.5 && lit >= 2 && lit <= 3);
  for (const direction of [-1, 1]) {
    const shoulder = click[center + direction]!;
    assert.ok(shoulder > 0.1 && shoulder < peak && shoulder > click[center + 2 * direction]!);
  }
  const { layer } = cwCrest(as);
  const feather = layer(1.05, 1.08);
  assert.ok(layer(0.95, 1) > layer(1.02, 1.05) && layer(1.02, 1.05) > feather);
  assert.ok(feather > 0.09 && layer(1.08, 1.12) < 0.06);
  const ar = cwCrest(capture('aortic-regurgitation-severe', 'ar-cw', 'a5c'), 1);
  assert.ok(ar.peak > 4 && ar.layer(0.22, 0.5) > 0.35 && ar.layer(0.22, 0.5) < 0.50);
  const mvp = capture('mvp-primary-mr', 'mitral-cw');
  const vmax = mvp.peak(mvp.during(0, mvp.rrS), -1);
  assert.ok(vmax > 4.5 && (-mvp.vMin - vmax) / (mvp.vMax - mvp.vMin) > 0.25);
});

it('43 · RV focus improves TR alignment and right-sided beats vary with breathing', () => {
  const tr = (view: string) => cwCrest(capture('pulmonary-hypertension-rv', 'tr-cw', view));
  const apical = tr('a4c'), focused = tr('rv-focused');
  assert.ok(focused.peak > apical.peak + 0.05 && focused.peak < 1.05 * apical.peak);
  assert.ok(focused.layer(0.22, 0.5) > apical.layer(0.22, 0.5) + 0.028);
  const { left, right } = spectralBeatFactors(1.6, 'free-breathing');
  assert.ok(left !== 1 && Math.abs(left - 1) < 0.01 && right / left > 1.02 && right / left < 1.04);
  assert.equal(spectralBeatFactors(1.6, 'expiration').right, left);
});

it('43 · the 5 mm septal gate resolves a slower fibre population beneath s′, e′ and a′', () => {
  assert.equal(spectralDefaultsFor('tdi').gateLengthCm, 0.5);
  // Isolate the unresolved fibre spread from the gate transit and beam gradient.
  const width = (cm: number) => {
    const tone = new Float64Array(N), spread = new Float64Array(N);
    const dv = 2 * spectralDefaultsFor('tdi').scaleMps / N;
    tone[64] = 1;
    spreadTissuePower(tone, spread, Math.sqrt(tdiFibreVariance(64 * dv, 0, 0, cm)) / dv);
    assert.ok(Math.abs(spread.reduce((sum, p) => sum + p, 0) - 1) < 1e-12);
    assert.equal(spread.indexOf(Math.max(...spread)), 64);
    return Math.sqrt(spread.reduce((m2, p, b) => m2 + p * ((b - 64) * dv) ** 2, 0));
  };
  assert.ok(width(0.5) > 1.5 * width(0.2) && width(0.8) > width(0.5));
  const r = capture('normal-excellent-window', 'septal');
  const { tm } = r;
  for (const [from, to, sign] of [[r.eject(0), r.eject(1), 1], [tm.mitralOpenS, tm.aStartS, -1],
    [tm.aStartS, tm.aEndS, -1]] as const) {
    // Locate the quantitative mode before inspecting either side of its displayed ridge.
    const wave = r.during(from, to).map(i => {
      const col = r.data.subarray(i * N, (i + 1) * N);
      const power = Math.max(...col);
      return { i, speed: power > 0.32 ? sign * r.velocity(col.indexOf(power)) : 0 };
    });
    const peak = Math.max(...wave.map(x => x.speed));
    const crest = wave.filter(x => x.speed > 0.9 * peak);
    assert.ok(crest.length >= 6 && peak > 0.06);
    const band = (lo: number, hi: number) => crest.reduce((sum, { i, speed }) =>
      sum + r.band([i], sign * speed * lo, sign * speed * hi), 0) / crest.length;
    const slow = band(0.55, 0.72);
    assert.ok(slow > 0.22 && slow < band(0.94, 1.06) && slow > 2 * band(1.28, 1.45));
  }
});

it('43 · biphasic myocardial motion varies by case and closes at every valve event', () => {
  const ratios = new Map<string, number[]>();
  for (const { id } of listCases()) {
    const c = loadCaseById(id), { mapseCm } = c.physiology;
    const rr = 60 / c.rhythm.heartRateBpm;
    const tables = buildBeatTables(rr, c.physiology, c.rhythm, c.hemodynamics, { outflow: caseOutflow(c) });
    const tm = tables.timings;
    const state = (s: number) => annularKinematics(tables, s / rr);
    for (const [a, b, stroke] of [[0, tm.ejectionStartS, 0], [tm.ejectionStartS, tm.ejectionEndS, mapseCm],
      [tm.ejectionEndS, tm.mitralOpenS, 0], [tm.mitralOpenS, rr, -mapseCm]] as const) {
      const dt = (b - a) / 512;
      let travel = 0;
      for (let j = 0; j < 512; j++) {
        const { lv, iso } = state(a + (j + 0.5) * dt);
        travel += (lv.rate * mapseCm + iso.rate) * dt;
      }
      assert.ok(Math.abs(travel - stroke) < 0.001, id);
    }
    if (id === 'normal-excellent-window') {
      const peak = tm.mitralOpenS + tm.eAccelS;
      const ratio = state(peak - 0.2 * tm.eAccelS).lv.rate / state(peak).lv.rate;
      assert.ok(ratio > 0.97 && ratio < 1, 'rounded e′ summit');
    }
    const rv = id === 'pulmonary-hypertension-rv';
    const events = rv ? [tm.pulmonaryOpenS, tm.pulmonaryCloseS, tm.tricuspidOpenS] as const
      : [tm.ejectionStartS, tm.ejectionEndS, tm.mitralOpenS] as const;
    const [open, close, fill] = events;
    ratios.set(id, ([[0, open], [close, fill]] as const).map(([a, b]) => {
      const rates = Array.from({ length: 201 }, (_, j) =>
        state(a + (b - a) * j / 200)[rv ? 'rvIso' : 'iso'].rate);
      const high = Math.max(...rates), low = Math.min(...rates);
      assert.ok(high > 1.45 && low < -1.45, id);
      return high / -low;
    }));
  }
  for (const j of [0, 1]) {
    const ratio = (id: string) => ratios.get(id)![j]!;
    assert.ok(ratio('normal-excellent-window') > 1.05 && ratio('pulmonary-hypertension-rv') < 1);
    assert.ok(ratio('pulmonary-hypertension-rv') > ratio('hfpef-concentric-lvh'));
    assert.ok(ratio('hfpef-concentric-lvh') > ratio('hfref-severe-mr'));
  }
});
