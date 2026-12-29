import assert from 'node:assert/strict';
import { it } from 'node:test';
import { loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { add, degToRad, distance, dot, normalize, radToDeg, scale, sub, v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { anchorsCached, computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { mitralFreeEdge } from '@/simulator/anatomy/mitralValve';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { skirtOffset } from '@/simulator/anatomy/valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { BREATH_PERIOD_S, respiratoryDepth, tidalHeartOrigin } from '@/simulator/cardiac-cycle/respiration';
import { baseInput } from '@/simulator/core/baseInput';
import { type CineBuffer } from '@/simulator/core/cineBuffer';
import { MMODE_MAX_BRACKET_S, MMODE_PRF_HZ, mmodeLineSamples, mmodeMotionCm, mmodeMotionLimitCm, MmodePulseCache, type MmodeInstant } from '@/simulator/core/mmodeStrip';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { type StripCtx } from '@/simulator/core/stripEngine';
import { extractIvcDiameter } from '@/simulator/measurements/autoIvc';
import { tapseCine } from '@/simulator/measurements/tapseCine';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { BLOOD_DECORRELATION_CELLS, HARMONIC_ELEVATION_WIDTH_SCALE, sliceHalfWidthCm } from '@/simulator/renderer/acoustic/acoustics';
import { effectiveBeamWidthBoost, lateralFwhmMm } from '@/simulator/renderer/acoustic/psf';
import { applyConsole, createConsoleState, NO_ARTIFACTS } from '@/simulator/renderer/postprocess/consolePipeline';
import { mmodeClutterClock } from '@/simulator/renderer/procedural/mmodeScatter';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

it('27A · timed bracketing rejects beat, RR, version, phase and clock discontinuities', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  const pulse = (t: number): MmodeInstant => ({
    timeS: t, rrS: 1, phase: t, respiration: 'expiration', beatIndex: 0, tablesVersion: 1,
    scene: { heart, thorax, heartPose, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION, { timeS: t }) },
  });
  for (const change of [{}, { beatIndex: 1 }, { rrS: 0.95 }, { tablesVersion: 2 },
    { phase: 0.8 }, { respiration: 'inspiration' as const }, { respiration: 'free-breathing' as const }, { timeS: 0.08, phase: 0.08 }]) {
    const cache = new MmodePulseCache();
    cache.reset('plax', 128);
    const shifted = Object.keys(change).length > 0;
    const instants = Array.from({ length: 6 }, (_, i) => pulse(0.002 * i));
    if (shifted) Object.assign(instants[5]!, change);
    const amplitudes: number[] = [];
    cache.acquire(instants, false,
      m => ({ amp: Float32Array.of(m === instants[5] ? 30 : 10), velocity: null }),
      (_, s) => amplitudes.push(s.lo.amp[0]! * (1 - s.t) + s.hi.amp[0]! * s.t));
    assert.equal(amplitudes.length, 6);
    assert.equal(amplitudes[4], shifted ? 10 : 20);
    assert.equal(amplitudes[5], 30);
  }
});

it('27A · slow clutter stays continuous through the 4096-pulse blood counter wrap', () => {
  const c = loadCaseById('normal-excellent-window');
  const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION);
  const t = (pulse: number) => mmodeClutterClock(
    { ...physics, timeS: pulse / 1000 }, (pulse % 4096) * BLOOD_DECORRELATION_CELLS,
  );
  assert.ok(Math.abs(t(4096) - t(4095)) <= 0.128);
  assert.ok(Math.abs(t(4096) - t(3096)) > 1, 'locked to a 60 bpm beat');
  assert.equal(mmodeClutterClock(physics, 10 * BLOOD_DECORRELATION_CELLS), 10);
});

it('27A · actual mitral and lateral annular excursions above half a pulse always retrace', () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const cache = new MmodePulseCache();
  cache.reset('plax', 256);
  const n = 180;
  const instants = Array.from({ length: n }, (_, i) => {
    const phase = i / n, timeS = phase * tables.rrS;
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION, { timeS });
    return { timeS, phase, respiration: 'expiration' as const, rrS: tables.rrS, beatIndex: 3, tablesVersion: 1, scene: { heart, thorax, heartPose, physics } };
  });
  const traced = new Set<number>();
  cache.acquire(instants, false, m => {
    traced.add(m.timeS);
    return { amp: Float32Array.of(1), velocity: null };
  }, () => {});
  const limit = mmodeMotionLimitCm(instants[0]!.scene.physics);
  assert.ok(limit <= 0.038 && limit >= 0.036);
  let leaflet = 0, annulus = 0;
  for (let i = 1; i < n; i++) {
    const a = instants[i - 1]!.scene.heartPose, b = instants[i]!.scene.heartPose;
    const pa: number[] = [], pb: number[] = [];
    mitralFreeEdge(a.valves.mitral, 0, 0, pa);
    mitralFreeEdge(b.valves.mitral, 0, 0, pb);
    const mvFast = Math.hypot(...pa.map((x, j) => x - pb[j]!)) > limit;
    const tvFast = Math.abs(b.tvZ - a.tvZ) > limit;
    if (mvFast) leaflet++;
    if (tvFast) annulus++;
    if (mvFast || tvFast) assert.ok(traced.has(instants[i]!.timeS), `missing fast sample at ${i}/${n}`);
  }
  assert.ok(leaflet > 5 && annulus > 5, `fast samples: MV ${leaflet}, TV ${annulus}`);
});

it('27A · live M and AMM use the sub-bin pulse time, exact beam and current respiratory model even in AF', () => {
  const input = baseInput({ modality: 'm-mode', display: { width: 600, height: 200 } });
  const core = new SimulatorCore(makeAfTestCase(), input);
  const internal = core as unknown as { stripCtx(): StripCtx; strips: { mmode: MmodePulseCache } };
  try {
    const proc = internal.stripCtx().procedural;
    const times: number[] = [];
    proc.renderMmodeLine = (scene, _beam, _spec, _n, theta, _pulse, amp) => {
      const t = scene.physics.timeS!;
      const expected = internal.stripCtx().moment(t);
      if (input.patient.respiration === 'free-breathing') {
        assert.equal(scene.referenceHeart, core.models.heart);
        assert.equal(scene.heart.lv, core.models.heart.lv);
        const origin = tidalHeartOrigin(core.models.heart.frame.origin, respiratoryDepth(t));
        assert.ok(distance(scene.heart.frame.origin, origin) < 1e-12);
      } else {
        assert.equal(scene.heart, core.models.heart);
      }
      assert.ok(!scene.physics.closedBeat);
      assert.ok(Math.abs(scene.heartPose.state.phase - expected.phase) < 1e-9);
      assert.equal(theta, input.cursorThetaRad);
      times.push(t);
      amp.fill(0.05);
    };
    const maps: boolean[] = [];
    proc.renderAnatomicalMmodeLine = (scene, _beam, _spec, _n, _p0, _p1, _pulse, frame, amp) => {
      maps.push(!!frame);
      if (frame) {
        const acquired = internal.stripCtx().polarAcquisition!;
        assert.equal(frame.timeS, acquired.timeS);
        assert.ok(Math.abs(acquired.timeS - scene.physics.timeS!) <= MMODE_MAX_BRACKET_S);
        assert.ok(mmodeMotionCm(acquired.scene.heartPose, scene.heartPose, scene.heart.anatomy.ivc.diameterCm / 2)
          <= mmodeMotionLimitCm(scene.physics));
      }
      amp.fill(0.05);
    };
    const keys = new Set<string>();
    const tick = () => {
      core.setInput(input);
      core.step(0.02, false);
      keys.add(internal.strips.mmode.key);
    };
    tick();
    input.cursorThetaRad = 1e-7;
    tick();
    input.probe = { ...input.probe, u: input.probe.u + 0.001 };
    tick();
    input.probe = { ...input.probe, rockDeg: input.probe.rockDeg + 0.001 };
    tick();
    const before = times.length;
    input.patient = { ...input.patient, respiration: 'free-breathing' };
    tick();
    assert.ok(core.models.tables.ivcCollapse);
    assert.equal(times.length - before, 6);
    for (let k = 0; k < 6; k++) assert.ok(Math.abs(times[before + k]! - (0.08 + (k + 0.5) / 300)) < 1e-10);
    input.patient = { ...input.patient, respiration: 'expiration' };
    tick();
    assert.equal(core.models.tables.ivcCollapse, null);
    input.anatomicalMmode = { enabled: true, angleDeg: 5, lengthCm: 8, xCm: 0, yCm: 7.5 };
    tick();
    assert.ok(maps.some(Boolean) && !maps.every(Boolean), 'use only nearby polar acquisitions');
    maps.length = 0;
    // Keep the pose unchanged but mismatch the raw map and its acquisition.
    internal.stripCtx().polarFrame!.timeS = -1;
    input.anatomicalMmode = { ...input.anatomicalMmode, xCm: 0.00001 };
    tick();
    assert.ok(maps.length > 0 && !maps.some(Boolean), 'stale polar acquisition reused');
    assert.equal(keys.size, 8);
    maps.length = 0;
    input.patient = { ...input.patient, respiration: 'free-breathing' };
    tick();
    assert.ok(maps.length > 0 && !maps.some(Boolean), 'mixed AMM and B respiratory times');
  } finally {
    core.dispose();
  }
});

const plaxLinesCache = new Map<string, ReturnType<typeof buildPlaxLines>>();

function buildPlaxLines(id: string) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
  const acq = DEFAULT_ACQUISITION;
  const spec = polarSpecFor(acq, 'high');
  const n = mmodeLineSamples(spec.depthCm);
  const dr = spec.depthCm / n;
  const renderer = new ProceduralSliceRenderer();
  const at = (p: number) => ({
    heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, p)),
    physics: scenePhysicsFor(c, acq, { timeS: p * tables.rrS }),
  });
  const trace = (scene: ReturnType<typeof at>, angle: number, order: 5 | 9) => {
    const line = allocPolarFrame({ ...spec, lines: 1, samples: n });
    const grey = new Uint8ClampedArray(n);
    const pulse = Math.round(scene.physics.timeS! * MMODE_PRF_HZ);
    renderer.renderMmodeLine(scene, beam, spec, n, angle, pulse,
      line.amplitude, line.structure, line.transmission, line.tissue, order);
    applyConsole(line, acq, createConsoleState(pulse), grey, NO_ARTIFACTS, { noisePulses: 6, edgeStep: n / spec.samples });
    return { ...line, grey };
  };
  return { at, trace, beam, dr, spec, renderer, tables };
}

function plaxLines(id: string) {
  let cached = plaxLinesCache.get(id);
  if (!cached) {
    cached = buildPlaxLines(id);
    plaxLinesCache.set(id, cached);
  }
  return cached;
}

it('27B · fixed PLAX cursors preserve the central ray and resolve in-beam leaflets and cusp edges across a beat', () => {
  const scans = [
    ['normal-excellent-window', 0.15, false], ['mitral-stenosis-severe', 0.11, false],
    ['aortic-regurgitation-severe', 0.20, false], ['hfref-severe-mr', 0.11, false],
    ['hocm-sam', 0.10, false], ['normal-excellent-window', 0.53, true],
    ['hocm-sam', 0.50, true], ['aortic-stenosis-severe', 0.49, true],
    // Separate fixed alignment. Never reposition the atlas cursor during a beat.
    ['normal-excellent-window', 0.22, false],
  ] as const;
  for (const [id, angle, ao] of scans) {
    const { at, trace, beam, dr, spec } = plaxLines(id);
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const axis = add(scale(beam.forward, cos), scale(beam.lateral, sin));
    const lateral = add(scale(beam.lateral, cos), scale(beam.forward, -sin));
    const q = makeSample();
    let count = 0, error = 0, signal = 0, displayError = 0;
    const first: number[] = [], second: number[] = [];
    let seen = 0;
    for (let k = 0; k < 48; k++) {
      const scene = at(k / 48);
      const line = trace(scene, angle, 5);
      const ref = trace(scene, angle, 9);
      const classify = sceneClassifier(scene);
      const { frequencyMHz, harmonics, beamWidth, windowAttenuation } = scene.physics;
      const boost = effectiveBeamWidthBoost(beamWidth, windowAttenuation, harmonics);
      const near: number[] = [], far: number[] = [];
      // Independent full classifier at the exact cursor and at the four half-amplitude
      // offsets. Count a return only at material seen within this aperture.
      for (let j = Math.floor(5 / dr); j < 12 / dr; j++) {
        const r = dr * (j + 0.5);
        const p = add(beam.origin, scale(axis, r));
        const dl = lateralFwhmMm(r, spec.focusCm, frequencyMHz, harmonics, boost) / (20 * cos);
        const de = sliceHalfWidthCm(r) * (harmonics ? HARMONIC_ELEVATION_WIDTH_SCALE : 1);
        for (const [u, v] of [[0, 0], [dl, 0], [-dl, 0], [0, de], [0, -de]] as const) {
          const kind = classify(p.x + u * lateral.x + v * beam.normal.x,
            p.y + u * lateral.y + v * beam.normal.y, p.z + u * lateral.z + v * beam.normal.z, q);
          if (!u && !v && kind === 2 && line.tissue[j] !== Tissue.Lung) {
            assert.equal(line.structure[j], q.structure, `${id} cursor at ${r} cm`);
          }
          if (kind !== 2) continue;
          if (q.structure === (ao ? Structure.AorticValve : Structure.MitralAnterior)) near.push(j);
          if (!ao && q.structure === Structure.MitralPosterior) far.push(j);
        }
      }
      // Keep resolved aortic box edges separate. Closed cusps share one trace.
      if (ao && near.length && (near.at(-1)! - near[0]!) * dr > 0.5) {
        const mid = (near.at(-1)! + near[0]!) / 2;
        far.push(...near.splice(near.findIndex(j => j >= mid)));
      }
      const mask = new Set<number>();
      for (const gate of [near, far]) {
        if (!gate.length) continue;
        let peak = 0;
        for (const j of gate) {
          for (let m = j - 2; m <= j + 2; m++) {
            mask.add(m);
            peak = Math.max(peak, line.grey[m]!);
          }
        }
        (gate === near ? first : second).push(peak);
      }
      if ([...mask].some(j => line.grey[j]! >= 100)) seen++;
      for (const j of mask) {
        count++;
        displayError += Math.abs(line.grey[j]! - ref.grey[j]!);
        error += (line.amplitude[j]! - ref.amplitude[j]!) ** 2;
        signal += ref.amplitude[j]! ** 2;
      }
    }
    const bright = (peaks: number[]) => peaks.filter(g => g >= 100).length;
    const nrmse = Math.sqrt(error / signal);
    const detail = JSON.stringify({ id, angle, seen, first: bright(first), second: bright(second),
      support: [first.length, second.length], nrmse, greyMAE: displayError / count });
    assert.ok(count > 800 && nrmse < 0.22 && displayError / count < 14, detail);
    assert.ok(first.length >= 14 && second.length >= 16, detail);
    assert.equal(bright(first), first.length, detail);
    // Calcific shadow legitimately attenuates the distal cusp.
    const fraction = id === 'aortic-stenosis-severe' ? 0.65 : 0.95;
    assert.ok(bright(second) >= fraction * second.length, detail);
    assert.ok(seen >= (ao ? 47 : 30), detail);
    if (id === 'normal-excellent-window' && angle === 0.22) assert.equal(seen, 48, detail);
  }
});

it('27B · systolic aortic separation, mid-systolic notch and early-diastolic tamponade remain visible', () => {
  for (const [id, theta] of [['normal-excellent-window', 0.53], ['hocm-sam', 0.50]] as const) {
    const { at, trace, dr } = plaxLines(id);
    const gap = (p: number) => {
      const { structure, grey } = trace(at(p), theta, 5);
      const a = structure.indexOf(Structure.AorticValve);
      const b = structure.lastIndexOf(Structure.AorticValve);
      assert.ok(a > 0 && b > a);
      const middle = (a + b) >> 1;
      const near = Math.max(...grey.slice(a - 2, middle));
      const far = Math.max(...grey.slice(middle, b + 3));
      assert.ok(Math.min(near, far) > grey[middle]! + 40, `${id} ${p} missing box edge`);
      return (b - a) * dr;
    };
    const peak = gap(0.25);
    const mid = gap(1 / 3);
    assert.ok(peak > 1.8);
    if (id === 'hocm-sam') assert.ok(mid < peak * 0.6 && gap(0.375) > mid + 0.12);
    else assert.ok(mid > peak * 0.7);
  }
  const { at, trace, dr, tables } = plaxLines('pericardial-effusion-tamponade');
  const wall = (phase: number) => {
    const { structure, grey } = trace(at(phase), -0.04, 5);
    const a = structure.indexOf(Structure.RvWall);
    const b = structure.indexOf(Structure.RvCavity);
    const end = structure.lastIndexOf(Structure.PericardialEffusion);
    assert.ok(a > 0 && b > a && end * dr > 12);
    const fluid = grey[end - 25]!;
    assert.ok(Math.max(...grey.slice(end + 1, end + 8)) > fluid + 50);
    assert.ok(Math.max(...grey.slice(a, b)) > grey[b + 12]! + 50);
    return b * dr;
  };
  const { pulmonaryCloseS, mitralOpenS } = tables.timings;
  assert.ok(wall((mitralOpenS + 0.006) / tables.rrS) >
    Math.max(wall(pulmonaryCloseS / tables.rrS), wall(0.97)) + 0.25);
});

it('27B · a subsegment of the deepest lung curtain keeps mean AMM amplitude within 3 dB of B', () => {
  const { at, beam, renderer, spec } = plaxLines('normal-excellent-window');
  const scene = at(0.10);
  const frame = allocPolarFrame(spec);
  renderer.render(scene, beam, spec, 0.10, frame);
  const counts = Array.from({ length: spec.lines }, (_, l) =>
    frame.tissue.subarray(l * spec.samples, (l + 1) * spec.samples).filter(t => t === Tissue.Lung).length);
  const li = counts.indexOf(Math.max(...counts));
  const theta = ((li + 0.5) / spec.lines - 0.5) * spec.sectorRad;
  const point = (r: number) => ({ xCm: r * Math.sin(theta), yCm: r * Math.cos(theta) });
  const mean = (values: Float32Array) => {
    assert.ok(values.length > 20);
    return values.reduce((a, b) => a + b, 0) / values.length;
  };
  const b = mean(frame.amplitude.filter((_, j) => {
    const r = (j % spec.samples + 0.5) * spec.depthCm / spec.samples;
    return Math.floor(j / spec.samples) === li && frame.tissue[j] === Tissue.Lung && r >= 1.5 && r <= 15;
  }));
  const n = mmodeLineSamples(13.5);
  const line = allocPolarFrame({ ...spec, lines: 1, samples: n });
  for (const source of [frame, null]) {
    renderer.renderAnatomicalMmodeLine(scene, beam, spec, n, point(1.5), point(15), 0, source,
      line.amplitude, line.structure, line.transmission, line.tissue);
    const m = mean(line.amplitude.filter((_, j) => line.tissue[j] === Tissue.Lung));
    const db = 20 * Math.log10(m / b);
    assert.ok(Math.abs(db) <= 3, `AMM drift ${db} dB, frame ${!!source}`);
  }
});

it('27C · material, projected and echogenic TAPSE agree and the cursor tolerates ±2°', () => {
  // Different capture lengths exercise different onset phases. Every strip
  // includes at least one complete ED–ES excursion.
  for (const [id, frames] of [
    ['normal-excellent-window', 29], ['pulmonary-hypertension-rv', 24],
    ['hfref-severe-mr', 24], ['pericardial-effusion-tamponade', 21],
  ] as const) {
    const c = loadCaseById(id);
    const init = baseInput({
      rendererBackend: id === 'hfref-severe-mr' ? 'procedural' : 'atlas',
      display: { width: 160, height: 240 },
    });
    const core = new SimulatorCore(c, init);
    try {
      const { heart, thorax, tables } = core.models;
      const probe = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const beam = beamFrameFromPose(poseFromControl(thorax, probe));
      const input = { ...init, probe };
      core.setInput(input);
      for (let i = 0; i < 16; i++) core.step(0.05, false);
      const aim = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok);
      const { thetaRad, rCm } = aim.result;
      const direction = add(scale(beam.forward, Math.cos(thetaRad)), scale(beam.lateral, Math.sin(thetaRad)));
      const acquire = (degrees: number) => {
        core.setInput({
          ...input, modality: 'm-mode', gateDepthCm: rCm,
          cursorThetaRad: thetaRad + degToRad(degrees),
        });
        for (let i = 0; i < frames; i++) core.step(0.05, false);
        const result = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
        assert.ok(result?.kind === 'autoMeasureStrip' && result.result.ok && result.result.target === 'tapse',
          `${id} ${degrees}°: ${JSON.stringify(result)}`);
        return result.result;
      };
      const measured = acquire(0);
      const strip = core.mmodeStrip!;
      const { samples, cols, head, grey, phase } = strip;
      const dr = input.settings.depthCm / samples;
      const points = Array.from({ length: Math.min(head, cols) }, (_, i) => {
        const p = phase[i]!;
        const hp = computeHeartPose(heart, cycleStateAt(tables, p));
        // Fixed material azimuth π of the same saddle and ring used by classifyValves.
        // Only this independent oracle sees the model. The tracker sees the acquired images.
        const [x, y, z, r] = hp.valves.tvRing;
        const ring = heartToTorso(heart.frame, v3(x - r + hp.swingX, y, z + skirtOffset(hp.valves.tv, Math.PI)));
        const projected = dot(sub(ring, beam.origin), direction);
        const row = Math.round(projected / dr);
        const pixel = (j: number) => grey[j * cols + i]!;
        let peak = 0, upper = 0, edge = -Infinity, echo = 0;
        for (let k = -55; k <= 15; k++) {
          const j = row + k;
          const g = (pixel(j - 1) + pixel(j) + pixel(j + 1)) / 3;
          if (Math.abs(k) <= 15) peak = Math.max(peak, g);
          if (k <= -21) upper = Math.max(upper, g);
          // Find the strongest blood-facing step, excluding the deeper RA wall.
          if (k < -18 || k > 4) continue;
          let rise = 0;
          for (let u = 0; u < 7; u++) rise += pixel(j + u) - pixel(j - 1 - u);
          if (rise > edge) {
            edge = rise;
            echo = (j + 0.5) * dr;
          }
        }
        return { p, projected, echo, motion: hp.tvZ, distinct: peak > upper + 15 };
      });
      const ejectionEnd = tables.timings.ejectionEndS / tables.rrS;
      const ed = points.filter(q => q.p < 0.1);
      const es = points.filter(q => Math.abs(q.p - ejectionEnd) < 0.04);
      const sys = points.filter(q => q.p <= ejectionEnd + 0.02);
      const median = (a: number[]) => a.sort((x, y) => x - y)[a.length >> 1]!;
      const material = Math.max(...sys.map(q => q.motion)) - Math.min(...ed.map(q => q.motion));
      const projected = Math.max(...ed.map(q => q.projected)) - Math.min(...sys.map(q => q.projected));
      const echo = median(ed.map(q => q.echo)) - median(es.map(q => q.echo));
      const prominence = points.filter(q => q.distinct).length / points.length;
      const detail = JSON.stringify({ id, material, projected, echo, auto: measured.tapseCm, prominence });
      assert.ok(Math.abs(material - projected) < 0.16, detail);
      assert.ok(Math.abs(projected - echo) < 0.20, detail);
      assert.ok(Math.abs(measured.tapseCm - echo) < 0.20, detail);
      assert.ok(prominence > (id === 'pericardial-effusion-tamponade' ? 0.75 : 0.94), detail);
      if (id === 'normal-excellent-window') {
        // Preserve the complete moving B-mode cine while replacing only M pixels.
        // An off-axis or missing echo must not become a synthetic excursion.
        const { cine } = core as unknown as { cine: CineBuffer };
        const acq = cine.newest!.acquisition.stripAcquisitionId;
        assert.ok(acq !== null && tapseCine(cine, acq)?.offsetCm);
        const original = grey.slice();
        for (const kind of ['blank', 'frozen column', 'static bands']) {
          for (let j = 0; j < samples; j++) {
            const value = kind === 'blank' ? 0 : kind === 'frozen column'
              ? original[j * cols + Math.floor(head / 2)]! : j % 24 < 7 ? 200 : 25;
            grey.fill(value, j * cols, (j + 1) * cols);
          }
          const result = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
          assert.ok(result?.kind === 'autoMeasureStrip' && !result.result.ok &&
            result.result.reason === 'no-signal', kind);
        }
        grey.set(original);
        // Segmentation alone cannot register an invisible B-mode hinge.
        for (let i = 1 - cine.length; i <= 0; i++) cine.select(i)!.display.fill(0);
        assert.equal(tapseCine(cine, acq), undefined);
      }
      for (const degrees of [-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2]) {
        const m = acquire(degrees);
        assert.ok(Math.abs(m.tapseCm - projected) <= 0.22, `${id} ${degrees}°: ${m.tapseCm} cm`);
        if (Math.abs(degrees) >= 1.5) assert.ok(m.review?.needsReview, `${id} ${degrees}°`);
      }
    } finally {
      core.dispose();
    }
  }
});

it('27D · fixed subcostal IVC walls pulsate, collapse over two breaths and track 2D at the same time', () => {
  for (const id of ['normal-excellent-window', 'pulmonary-hypertension-rv']) {
    const c = loadCaseById(id);
    const normal = id === 'normal-excellent-window';
    const acquire = (respiration: 'expiration' | 'inspiration' | 'free-breathing') => {
      const free = respiration === 'free-breathing';
      const patient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration };
      const init = baseInput({ patient, display: { width: 120, height: 180 } });
      init.settings.persistence = 0;
      init.spectral.sweepSpeedMmPerS = 25;
      const core = new SimulatorCore(c, init);
      try {
        const { heart, thorax } = core.models;
        const probe = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
        const input = { ...init, probe };
        core.setInput(input);
        core.step(0, false);
        const cine = (core as unknown as { cine: CineBuffer }).cine;
        const first = cine.newest!;
        const edges = extractIvcDiameter(first.structure, first.spec, first.display);
        assert.ok(edges);
        const { a, b } = edges;
        const xCm = (a.x + b.x) / 2, yCm = (a.y + b.y) / 2;
        const angle = Math.atan2(b.x - a.x, b.y - a.y);
        // Fix the perpendicular once from the initial 2D caliper. The 3D
        // model only checks station and clearance, never locates echoes.
        const { forward, lateral, origin } = first.beam;
        const A = anchorsCached(heart);
        const ostium = heartToTorso(heart.frame, A.ivcA);
        const axis = normalize(sub(heartToTorso(heart.frame, A.ivcB), ostium));
        const centre = add(origin, add(scale(lateral, xCm), scale(forward, yCm)));
        const station = dot(sub(centre, ostium), axis);
        const hepatic = dot(sub(heartToTorso(heart.frame, A.hvA), ostium), axis);
        const direction = add(scale(lateral, Math.sin(angle)), scale(forward, Math.cos(angle)));
        assert.ok(station >= 1 && station <= 2 && hepatic - station > 0.4);
        assert.ok(Math.abs(dot(direction, axis)) < Math.sin(Math.PI / 60));
        // The held scans also test radial M at the same station. Correct
        // the measured oblique chord only, leaving the transmit ray fixed.
        const theta = Math.atan2(xCm, yCm);
        core.setInput({
          ...input, modality: 'm-mode', cursorThetaRad: theta,
          anatomicalMmode: { enabled: free, xCm, yCm, angleDeg: radToDeg(angle), lengthCm: 6 },
        });
        const diameters: number[] = [], errors: number[] = [], contrasts: number[] = [];
        for (let frame = 0; frame < (free ? 20 * BREATH_PERIOD_S : 10); frame++) {
          core.step(0.1, false);
          const cf = cine.newest!;
          const paired = extractIvcDiameter(cf.structure, cf.spec, cf.display);
          assert.ok(paired);
          if (free) {
            const expected = c.anatomy.ivc.collapsePct / 100 * respiratoryDepth(cf.timeS);
            assert.ok(Math.abs(cf.scene.heartPose.ivcCollapse - expected) < 1e-6);
          }
          const mm = core.mmodeStrip!;
          const col = (mm.head - 1) % mm.cols;
          const dr = (free ? 6 : cf.spec.depthCm) / mm.samples;
          const mid = Math.floor((free ? 3 : Math.hypot(xCm, yCm)) / dr);
          const grey = (i: number) => mm.grey[i * mm.cols + col]!;
          const blood = Array.from({ length: 9 }, (_, i) => grey(mid + i - 4)).sort((a, b) => a - b)[4]!;
          // Interpolate both inner edges at half the local wall-to-lumen
          // rise. This uses only strip pixels and avoids ±1-bin rounding.
          const edge = (sign: number) => {
            let i = mid;
            while (Math.abs(i - mid) * dr < 1.7 && grey(i) < blood + 20) i += sign;
            assert.ok(Math.abs(i - mid) * dr < 1.7, `${id} ${respiration}, no wall at t=${cf.timeS}`);
            const peak = Math.max(...Array.from({ length: 8 }, (_, k) => grey(i + k * sign)));
            contrasts.push(peak - blood);
            const half = (peak + blood) / 2;
            while (i !== mid && grey(i - sign) > half) i -= sign;
            while (grey(i) < half) i += sign;
            return i - sign * (grey(i) - half) / (grey(i) - grey(i - sign));
          };
          const diameter = (edge(1) - edge(-1)) * dr * (free ? 1 : Math.cos(angle - theta));
          diameters.push(diameter);
          errors.push(Math.abs(paired.valueCm - diameter));
        }
        const mae = errors.reduce((a, b) => a + b) / errors.length;
        assert.ok(mae < 0.1 && Math.max(...errors) < 0.32, `${id} ${respiration}, 2D error ${mae} cm`);
        assert.ok(Math.min(...contrasts) >= 35, `${id} ${respiration}, contrast ${Math.min(...contrasts)}`);
        return diameters;
      } finally {
        core.dispose();
      }
    };
    const exp = acquire('expiration');
    const sniff = acquire('inspiration');
    const pulse = Math.max(...exp) - Math.min(...exp);
    assert.ok(normal ? pulse > 0.12 && pulse < 0.35 : pulse > 0.04 && pulse < 0.2);
    const check = (collapse: number) => {
      assert.ok(normal ? collapse > 0.5 : collapse > 0.1 && collapse < 0.25, `${id}: ${collapse}`);
    };
    check(1 - Math.max(...sniff) / Math.max(...exp));
    const breaths = acquire('free-breathing');
    for (let i = 0; i < breaths.length; i += 10 * BREATH_PERIOD_S) {
      const cycle = breaths.slice(i, i + 10 * BREATH_PERIOD_S);
      const minimum = Math.min(...cycle);
      const minimumS = (cycle.indexOf(minimum) + 1) / 10;
      assert.ok(respiratoryDepth(minimumS) > 0.8, `${id} trough out of sync at ${minimumS} s`);
      check(1 - minimum / Math.max(...cycle));
    }
  }
});

it('27D · uses radial path losses when no matching B frame is available', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, { ...REST_PATIENT, position: 'subcostal-supine' });
  const probe = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
  const beam = beamFrameFromPose(poseFromControl(thorax, probe));
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const scene = { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0.23)),
    physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) };
  const renderer = new ProceduralSliceRenderer();
  const frame = allocPolarFrame(spec);
  renderer.render(scene, beam, spec, 0.23, frame);
  const p0 = { xCm: 0.85, yCm: 7.2 }, p1 = { xCm: -1.05, yCm: 12.9 };
  const line = allocPolarFrame({ ...spec, lines: 1, samples: 300 });
  const trace = (fromB: boolean) => {
    renderer.renderAnatomicalMmodeLine(scene, beam, spec, 300, p0, p1, 1, fromB ? frame : null,
      line.amplitude, line.structure, line.transmission, line.tissue);
    return line.transmission.slice();
  };
  const b = trace(true), fresh = trace(false);
  const error = fresh.map((x, i) => Math.abs(20 * Math.log10(x / b[i]!)));
  assert.ok(Math.max(...error) < 0.1, `AMM transmission differs by ${Math.max(...error)} dB`);
});

it('27A · stationary sinus beat reuse cuts Beat 2+ trace load and invalidates on version, RR or respiration change', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const cache = new MmodePulseCache();
  cache.reset('plax-sinus', 256);
  const mkBeat = (
    beatIndex: number,
    rrS: number,
    tablesVersion: number,
    respiration: 'expiration' | 'free-breathing' = 'expiration',
    n = 120,
  ): MmodeInstant[] =>
    Array.from({ length: n }, (_, i) => {
      const phase = i / n;
      const timeS = beatIndex * rrS + phase * rrS;
      const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
      const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION, { timeS });
      return { timeS, phase, rrS, respiration, beatIndex, tablesVersion, scene: { heart, thorax, heartPose, physics } };
    });
  let traces = 0;
  const run = (instants: MmodeInstant[]) => {
    const before = traces;
    cache.acquire(
      instants,
      false,
      (m) => {
        traces++;
        return { amp: Float32Array.of(m.tablesVersion * 10 + m.beatIndex), velocity: null };
      },
      () => {},
      13.3,
    );
    return traces - before;
  };
  const b0 = run(mkBeat(0, tables.rrS, 1));
  const b1 = run(mkBeat(1, tables.rrS * 1.02, 1)); // physiological ±2% sinus HRV
  const b2 = run(mkBeat(2, tables.rrS * 0.99, 1));
  assert.ok(b0 >= 30, `beat 0 should populate phase knots, traced ${b0}`);
  assert.ok(b2 <= Math.ceil(b0 * 0.25), `stationary beat 2 should reuse stored knots (${b2} vs ${b0})`);
  assert.ok(b1 < b0, `beat 1 should start reusing once wrapped (${b1} vs ${b0})`);
  // Table version change must invalidate stationary cache immediately
  const bVer = run(mkBeat(3, tables.rrS, 2));
  assert.ok(bVer >= 30, `tablesVersion bump must invalidate stationary cache, traced ${bVer}`);
  // Large AF-like RR jump (>15%) must invalidate stationary cache immediately
  const bAf = run(mkBeat(4, tables.rrS * 0.65, 2));
  assert.ok(bAf >= 30, `large RR jump must invalidate stationary cache, traced ${bAf}`);
  // Free-breathing must never reuse stationary sinus beats
  const bResp = run(mkBeat(5, tables.rrS, 2, 'free-breathing'));
  assert.ok(bResp >= 30, `free-breathing must bypass stationary reuse, traced ${bResp}`);
});
