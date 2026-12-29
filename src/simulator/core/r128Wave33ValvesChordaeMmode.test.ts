import assert from 'node:assert/strict';
import { it } from 'node:test';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub, v3 } from '@/core/vec3';
import { REST_PATIENT, buildCaseModels } from '@/simulator/anatomy/caseModels';
import { CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { anchorsCached, computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { lvInflowCavitySdf } from '@/simulator/anatomy/heartPose';
import { mitralDistance, mitralHit, mitralLeafletPoint } from '@/simulator/anatomy/mitralValve';
import { Structure } from '@/simulator/anatomy/tissue';
import { skirtOffset } from '@/simulator/anatomy/valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer } from '@/simulator/core/cineBuffer';
import { MMODE_PRF_HZ, mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { StripEngine } from '@/simulator/core/stripEngine';
import { beamFrameFromPose, framePlaxOutflow, poseFromControl } from '@/simulator/probe/pose';
import { PARAM_OFFSET, allocPacked, packScene } from '@/simulator/renderer/gpu/paramLayout';
import { NO_ARTIFACTS, applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, allocPolarFrame, polarSpecFor } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

function leafletWidth(frame: ReturnType<typeof allocPolarFrame>, label: Structure) {
  const { amplitude: a, structure, spec } = frame;
  const n = spec.samples, widths: number[] = [];
  const dr = spec.depthCm / n, da = spec.sectorRad / spec.lines;
  // Follow the B-mode ridge across adjacent beams. Correct the axial
  // measurement for its local in-plane slope and interpolate both flanks.
  const peaks = Array.from({ length: spec.lines }, (_, l) => {
    let k = -1;
    for (let j = 1; j < n - 1; j++) {
      const i = l * n + j;
      if (structure[i] === label && (k < 0 || a[i]! > a[k]!)) k = i;
    }
    return k < 0 ? -1 : k % n;
  });
  for (let l = 1; l < spec.lines - 1; l++) {
    const j = peaks[l]!, left = peaks[l - 1]!, right = peaks[l + 1]!;
    if (Math.min(j, left, right) < 0) continue;
    const k = l * n + j;
    const half = a[k]! / 2;
    const off = (sign: number) => {
      let d = 0;
      while (a[k + sign * (d + 1)]! > half && d < 15) d++;
      const inside = a[k + sign * d]!, outside = a[k + sign * (d + 1)]!;
      return d + (inside - half) / Math.max(1e-12, inside - outside);
    };
    const slope = (right - left) / (2 * (j + 0.5) * da);
    widths.push((off(1) + off(-1)) * dr / Math.hypot(1, slope));
  }
  widths.sort((a, b) => a - b);
  return widths;
}

it('33A · no severed P2 strut in closed PLAX, with measurable P1 and P2 echoes even off plane', () => {
  for (const [id, view, phase] of [
    ['normal-excellent-window', 'plax', 0],
    ['normal-excellent-window', 'plax', 0.24],
    ['mitral-stenosis-severe', 'plax', 0.68],
    ['normal-excellent-window', 'a4c', 0.24],
    ['hfref-severe-mr', 'a4c', 0.30],
  ] as const) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const plax = view === 'plax';
    const control = canonicalControl(getViewTarget(view), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, plax ? framePlaxOutflow(control, 80) : control));
    const acq = { ...DEFAULT_ACQUISITION, depthCm: plax ? 16 : 18, sectorDeg: 80, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const physics = scenePhysicsFor(c, acq);
    const render = (heartPose: typeof hp) => {
      const frame = allocPolarFrame(spec);
      new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics }, beam, spec, phase, frame);
      const gray = new Uint8ClampedArray(frame.structure.length);
      applyConsole(frame, acq, createConsoleState(c.seed), gray);
      return { gray, structure: frame.structure, frame };
    };
    const { gray, structure, frame } = render(hp);
    if (id === 'normal-excellent-window' && plax && phase === 0.24) {
      for (const label of [Structure.MitralAnterior, Structure.AorticValve]) {
        const widths = leafletWidth(frame, label);
        const fwhm = widths[widths.length >> 1]!;
        assert.ok(widths.length >= 12 && fwhm > 0.10 && fwhm < 0.18, `${label} median B width ${fwhm} cm`);
      }
    }
    const off = render({ ...hp, valves: { ...hp.valves, chordae: new Float64Array(0) } }).gray;
    const description = `${id} ${view} φ=${phase}`;
    // Trace the projected 3-D centreline, excluding only its buried ends. Compare
    // against a matched acquisition without cords so a bright leaflet cannot pass.
    const chord = hp.valves.chordae;
    const endpoint = (end: number) => {
      const o = (plax ? 15 : 10) * CHORD_STRIDE + end;
      const point = v3(chord[o]! + hp.swingX, chord[o + 1]!, chord[o + 2]!);
      return sub(heartToTorso(heart.frame, point), beam.origin);
    };
    const start = endpoint(0), delta = sub(endpoint(3), start);
    const hits = new Set<number>();
    let missed = 0;
    for (let j = 2; j <= 22; j++) {
      const x = dot(start, beam.lateral) + j / 24 * dot(delta, beam.lateral);
      const y = dot(start, beam.forward) + j / 24 * dot(delta, beam.forward);
      const li = Math.floor((Math.atan2(x, y) / spec.sectorRad + 0.5) * spec.lines);
      const si = Math.floor(Math.hypot(x, y) / spec.depthCm * spec.samples);
      let seen = false;
      for (let l = li - 1; l <= li + 1; l++) for (let s = si - 2; s <= si + 2; s++) {
        const i = l * spec.samples + s;
        if (gray[i]! - off[i]! < 25) continue;
        seen = true;
        if (structure[i] === Structure.Chordae || structure[i] === Structure.LvCavity) hits.add(i);
      }
      if (!seen) missed++;
    }
    assert.ok(hits.size >= 20, `${description}: only ${hits.size} distinct chordal echoes`);
    assert.ok(missed <= (plax && id === 'normal-excellent-window' ? 0 : 3), `${description}: missed ${missed}/21`);
  }
});

it('33A · meridional tangent and curvature remain continuous through the rheumatic dome and SAM', () => {
  for (const [id, phase] of [['mitral-stenosis-severe', 0.62], ['hocm-sam', 0.20]] as const) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const mv = computeHeartPose(heart, cycleStateAt(tables, phase)).valves.mitral;
    for (const leaf of [0, 1] as const) {
      const at = (t: number) => {
        const p: number[] = [];
        mitralLeafletPoint(mv, leaf, 0, t, p);
        return p;
      };
      let length = 0;
      for (let i = 1; i <= 100; i++) {
        const a = at((i - 1) / 100), b = at(i / 100);
        length += Math.hypot(...b.map((x, j) => x - a[j]!));
        mitralDistance(b[0]!, b[1]!, b[2]!, mv);
        assert.ok(mitralHit.d < 0.001, `${id} leaf ${leaf} missed its own surface at ${i}%`);
      }
      const anatomy = heart.anatomy.mitral;
      assert.ok(length <= (leaf ? anatomy.posteriorLeafletLengthCm : anatomy.anteriorLeafletLengthCm));
      for (const t of [1 / 3, 2 / 3]) {
        const h = 1e-4;
        const a = at(t - 2 * h), b = at(t - h), c = at(t), d = at(t + h), e = at(t + 2 * h);
        for (let j = 0; j < 3; j++) {
          const left = (c[j]! - b[j]!) / h, right = (d[j]! - c[j]!) / h;
          const ddLeft = (c[j]! - 2 * b[j]! + a[j]!) / (h * h);
          const ddRight = (e[j]! - 2 * d[j]! + c[j]!) / (h * h);
          assert.ok(Math.abs(right - left) < 0.003 && Math.abs(ddRight - ddLeft) < 0.04, `${id} leaf ${leaf}, t=${t}`);
        }
      }
    }
  }
});

it('33A · peak SAM reaches the septum within 5% of unloaded anterior leaflet length', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('hocm-sam'), REST_PATIENT);
  const rest = heart.anatomy.mitral.anteriorLeafletLengthCm;
  for (let i = 24; i <= 40; i++) {
    const hp = computeHeartPose(heart, cycleStateAt(tables, i / 100));
    const mv = hp.valves.mitral;
    for (const q of [-0.3, -0.15, 0, 0.15, 0.3]) {
      const p: number[] = [];
      mitralLeafletPoint(mv, 0, q, 0, p);
      let length = 0;
      for (let k = 1; k <= 80; k++) {
        const x = p[0]!, y = p[1]!, z = p[2]!;
        mitralLeafletPoint(mv, 0, q, k / 80, p);
        length += Math.hypot(p[0]! - x, p[1]! - y, p[2]! - z);
      }
      assert.ok(length <= 1.05 * rest, `SAM at φ=${i / 100}, q=${q}, arc=${length} cm`);
      if (q === 0) {
        const distance = lvInflowCavitySdf(heart, hp, mv, p[0]!, p[1]!, p[2]!);
        assert.ok(Math.abs(distance) < 0.04, `SAM at φ=${i / 100}, tip–septum distance=${distance} cm`);
      }
    }
  }
});

it('33A · systolic MVP crosses the annular line in both actual PLAX and A4C cuts', () => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('mvp-primary-mr'), REST_PATIENT);
  const tm = tables.timings;
  const late = (tm.ejectionStartS + 0.75 * (tm.ejectionEndS - tm.ejectionStartS)) / tm.rrS;
  const mv = computeHeartPose(heart, cycleStateAt(tables, late)).valves.mitral;
  for (const view of ['plax', 'a4c'] as const) {
    const control = canonicalControl(getViewTarget(view), heart, thorax);
    // The centred four-chamber ray crosses the P1 shoulder. Fan 1° toward
    // P2 to track the same prolapsing scallop as the long-axis cut.
    if (view === 'a4c') control.tiltDeg -= 1;
    const beam = beamFrameFromPose(poseFromControl(thorax, control));
    const cut = (leaf: 0 | 1, along: number) => {
      let distance = Infinity, x = 0, y = 0;
      const p: number[] = [];
      for (let i = -120; i <= 120; i++) {
        mitralLeafletPoint(mv, leaf, i / 120, along, p);
        const v = sub(heartToTorso(heart.frame, { x: p[0]!, y: p[1]!, z: p[2]! }), beam.origin);
        const delta = Math.abs(dot(v, beam.normal));
        if (delta >= distance) continue;
        distance = delta;
        x = dot(v, beam.lateral);
        y = dot(v, beam.forward);
      }
      assert.ok(distance < 0.03, `${view} sample out of plane`);
      return { x, y };
    };
    const a = cut(0, 0), b = cut(1, 0);
    const p = cut(1, 0.6);
    const dx = b.x - a.x, dy = b.y - a.y;
    const height = ((p.x - a.x) * dy - (p.y - a.y) * dx) / Math.hypot(dx, dy);
    assert.ok((view === 'plax' ? height : -height) > 0.20, `${view} billowing ${height} cm`);
    const aml = cut(0, 0.4);
    const antHeight = ((aml.x - a.x) * dy - (aml.y - a.y) * dx) / Math.hypot(dx, dy);
    // The oblique A4C line joins two low points on the saddle.
    assert.ok(view === 'plax' ? antHeight <= 0 : -antHeight < 0.1, `${view} anterior height ${antHeight} cm`);
  }
});

/** Actual live strip including the pulse budget, interpolation and receiver. */
function acquireMitral(id: string, theta: number, width: number) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const probe = canonicalControl(getViewTarget('plax'), heart, thorax);
  const input = baseInput({ probe, modality: 'm-mode', cursorThetaRad: theta, display: { width, height: 460 } });
  input.spectral.sweepSpeedMmPerS = 50;
  const core = new SimulatorCore(c, input);
  try {
    const timings: number[] = [];
    const { strips } = core as unknown as { strips: StripEngine };
    const advance = strips.advance.bind(strips);
    strips.advance = (...args) => {
      const start = performance.now();
      advance(...args);
      timings.push(performance.now() - start);
    };
    for (let i = 0; i < Math.ceil(53 * tables.rrS * 1.25); i++) core.step(1 / 53, false);
    const { cols, head, grey: buffer, phase, samples } = core.mmodeStrip!;
    // The warm-up crosses a circular-buffer wrap. Preserve the acquired beat.
    const grey = buffer.slice();
    assert.equal(cols, width);
    assert.ok(head < cols && head > 0.4 * cols);
    const dr = input.settings.depthCm / samples;
    const columns = Array.from({ length: head }, (_, i) => {
      const grayAt = (j: number) => grey[cols * j + i]!;
      // Track the leading edge, not the maximum of two interfering specular faces.
      const edge = (from: number, to: number) => {
        const lo = Math.ceil(from / dr), hi = Math.floor(to / dr);
        let peak = 0;
        for (let j = lo; j < hi; j++) peak = Math.max(peak, grayAt(j));
        let j = lo;
        while (j < hi && grayAt(j) < 0.75 * peak) j++;
        return { depth: j * dr, peak };
      };
      return { p: phase[i]!, grayAt, edge };
    });
    const wrap = columns.findIndex(({ p }, i) => i > 0 && p < columns[i - 1]!.p);
    assert.ok(wrap > 0);
    // Keep the first fully rendered beat above for frequency and contrast.
    // Time another beat at live cadence, after the pulse cache has warmed.
    if (width === 1440) {
      for (let i = 0; i < 14; i++) core.step(0.1, false);
      timings.length = 0;
      for (let i = 0; i < Math.ceil(53 * tables.rrS); i++) core.step(1 / 53, false);
    }
    return { columns, beat: columns.slice(0, wrap), timings, dr };
  } finally {
    core.dispose();
  }
}

it('33B · unsteered mitral tip cursor retains the M, its A/E ratio and closure through the next QRS', t => {
  const { columns, beat, dr } = acquireMitral('normal-excellent-window', 0.225, 960);
  const edges = columns.map(c => c.edge(6.50, 9.86));
  const minimum = Math.min(...edges.map(e => e.peak));
  assert.ok(minimum >= 95, `weakest leading edge ${minimum}`);
  const peak = (a: number, b: number) => Math.min(...beat.flatMap(({ p }, i) =>
    a < p && p < b ? [edges[i]!.depth] : []));
  const f = peak(0.79, 0.84);
  const e = f - peak(0.56, 0.75), a = f - peak(0.90, 0.96);
  t.diagnostic(`A/E ${(a / e).toFixed(3)}, minimum ridge ${minimum}/255`);
  assert.ok(e > 1 && a / e >= 0.50 && a / e <= 0.85, JSON.stringify({ e, a }));
  const blood = beat.filter(c => c.p < 0.25).map(c => c.grayAt(Math.round(7.2 / dr)));
  assert.ok(blood.reduce((s, x) => s + x, 0) / blood.length < 38);
  // The shorter PML intersects the more ventricular ray during filling.
  const w = plaxScan('normal-excellent-window', 0.15);
  const posterior = (p: number) => {
    const { structure, grey } = w.line(p);
    const j = structure.indexOf(Structure.MitralPosterior);
    assert.ok(j >= 0 && Math.max(...grey.slice(j - 3, j + 8)) > 100, `PML φ=${p}`);
    return j * w.dr;
  };
  const trough = posterior(0.79);
  assert.ok(posterior(0.63) > trough && posterior(0.93) > trough);
});

it('33C · dense sampling preserves diastolic AR flutter in the displayed 1440 px sweep', t => {
  const { beat, timings } = acquireMitral('aortic-regurgitation-severe', 0.20, 1440);
  const ridge = beat.filter(c => c.p > 0.59 && c.p < 0.81).map(c => c.edge(7.6, 10.1).depth);
  assert.ok(ridge.length > 100);
  // Difference the leading edge to remove the slow E-wave displacement.
  // Sweep speed is 50 mm/s over the 100 mm time axis.
  let frequency = 0, strength = 0;
  for (let hz = 20; hz <= 65; hz++) {
    let re = 0, im = 0;
    for (let k = 1; k < ridge.length; k++) {
      const angle = 2 * Math.PI * hz * k / 720;
      const d = ridge[k]! - ridge[k - 1]!;
      re += d * Math.cos(angle);
      im += d * Math.sin(angle);
    }
    const power = Math.hypot(re, im) / ridge.length;
    if (power > strength) { frequency = hz; strength = power; }
  }
  assert.ok(frequency >= 32 && frequency <= 48 && strength > 0.004, JSON.stringify({ frequency, strength }));
  const median = timings.sort((a, b) => a - b)[timings.length >> 1]!;
  t.diagnostic(`${frequency} Hz on rendered AML, warm median 1440 px tick ${median.toFixed(1)} ms`);
});

function plaxScan(id: string, theta: number) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
  const acq = DEFAULT_ACQUISITION;
  const spec = polarSpecFor(acq, 'high');
  const n = mmodeLineSamples(spec.depthCm);
  const renderer = new ProceduralSliceRenderer();
  const line = (phase: number) => {
    const timeS = phase * tables.rrS;
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const scene = { heart, thorax, heartPose, physics: scenePhysicsFor(c, acq, { timeS }) };
    const data = allocPolarFrame({ ...spec, lines: 1, samples: n });
    const grey = new Uint8ClampedArray(n);
    const pulse = Math.round(timeS * MMODE_PRF_HZ);
    renderer.renderMmodeLine(scene, beam, spec, n, theta, pulse,
      data.amplitude, data.structure, data.transmission, data.tissue, 5);
    applyConsole(data, acq, createConsoleState(pulse), grey, NO_ARTIFACTS, { noisePulses: 6, edgeStep: n / spec.samples });
    return { ...data, grey, state: heartPose.state };
  };
  return { tables, line, dr: spec.depthCm / n };
}

it('33C · rheumatic E–F descent and a late closing shelf in the dilated ventricle', () => {
  const ms = plaxScan('mitral-stenosis-severe', 0.11);
  const anterior = (scan: typeof ms, phase: number) => {
    const { structure, grey } = scan.line(phase);
    const j = structure.indexOf(Structure.MitralAnterior);
    const echoes = grey.slice(j, structure.lastIndexOf(Structure.MitralAnterior) + 1);
    const peak = Math.max(...echoes);
    assert.ok(j > 0 && peak > 145);
    return (j + echoes.indexOf(peak)) * scan.dr;
  };
  const slope = (anterior(ms, 0.75) - anterior(ms, 0.60)) * 10 / (0.15 * ms.tables.rrS);
  assert.ok(slope >= 8 && slope <= 18, `E–F ${slope} mm/s`);
  const hf = plaxScan('hfref-severe-mr', 0.11);
  const e = anterior(hf, 0.76);
  const septum = hf.line(0.76).structure.lastIndexOf(Structure.LvWallSeptal) * hf.dr;
  assert.ok(septum > 0 && e - septum > 2);
  const tm = hf.tables.timings;
  const lateA = (u: number) => anterior(hf, ((tm.aStartS + u * (tm.aEndS - tm.aStartS)) / tm.rrS) % 1);
  const b = lateA(0.74);
  assert.ok(Math.abs(b - lateA(0.71)) < 0.08 && lateA(0.86) > b + 0.35);
});

it('33D · thin normal echo, pressure-driven box edges and a resolved HOCM notch', () => {
  const mv = plaxScan('normal-excellent-window', 0.225);
  const { amplitude, structure, state } = mv.line(mv.tables.timings.tvcS / mv.tables.rrS);
  assert.equal(state.tvOpen, 0);
  const hinge = structure.indexOf(Structure.MitralAnterior);
  assert.ok(hinge > 0);
  const peak = Math.max(...amplitude.slice(hinge - 5, hinge + 10));
  let lo = amplitude.indexOf(peak), hi = lo;
  while (amplitude[lo - 1]! > peak / 2) lo--;
  while (amplitude[hi + 1]! > peak / 2) hi++;
  const width = (hi + 1 - lo) * mv.dr;
  assert.ok(width > 0 && width <= 0.18, `mitral FWHM ${width} cm`);
  const ao = plaxScan('normal-excellent-window', 0.53);
  const { ejectionStartS, ejectionEndS } = ao.tables.timings;
  for (const [edge, sign] of [[ejectionStartS, 1], [ejectionEndS, -1]] as const) {
    const open = (ms: number) => ao.line((edge + sign * ms / 1000) / ao.tables.rrS).state.avOpen;
    assert.ok(open(-1) < 0.05 && open(20) > 0.90);
  }
  const hocm = plaxScan('hocm-sam', 0.50);
  const separation = (phase: number) => {
    const { structure: st, grey } = hocm.line(phase);
    const a = st.indexOf(Structure.AorticValve), b = st.lastIndexOf(Structure.AorticValve);
    const middle = (a + b) >> 1;
    assert.ok(a > 0 && grey[middle]! + 40 < Math.max(...grey.slice(a - 2, middle)));
    assert.ok(grey.slice(a - 100, a).filter(x => x >= 245).length < 5);
    return (b - a) * hocm.dr;
  };
  const notch = separation(1 / 3);
  assert.ok(notch < 0.6 * separation(0.25) && separation(0.375) > notch + 0.12);
});

it('33E · separate calcified cusp returns delimit a dark slit and cast a distal LA shadow', () => {
  const as = plaxScan('aortic-stenosis-severe', 0.49);
  const { grey, transmission, structure } = as.line(0.30);
  const a = structure.indexOf(Structure.AorticValve), b = structure.lastIndexOf(Structure.AorticValve);
  // A calcified cusp can contain a tiny sinus pocket on this ray. Resolve
  // the actual orifice flanked by both cusps, including the far cusp.
  let lumen = a, back = a;
  for (let j = a + 1; j < b; j++) {
    if (structure[j] !== Structure.AorticRoot) continue;
    const start = j;
    while (j < b && structure[j] === Structure.AorticRoot) j++;
    if (structure[start - 1] === Structure.AorticValve && structure[j] === Structure.AorticValve &&
        j - start > back - lumen) { lumen = start; back = j; }
  }
  const slit = (back - lumen) * as.dr;
  const floor = Math.min(...grey.slice(lumen, back));
  const near = Math.max(...grey.slice(a, lumen)), far = Math.max(...grey.slice(back, b));
  assert.ok(a > 0 && slit > 0.35 && slit < 0.95 && Math.min(near, far) > floor + 45, JSON.stringify({ slit, near, far, floor }));
  assert.ok(grey.slice(a, b).filter(x => x >= 250).length < 3);
  const distal = Math.floor(11.5 / as.dr);
  assert.ok(transmission[distal]! < 0.04 * transmission[a]!);
  const la = grey.slice(Math.ceil(9.5 / as.dr), Math.floor(13 / as.dr));
  assert.ok(la.filter(x => x < 50).length > la.length * 0.80);
});

it('33F · subcostal IVC breathes by default, respects manual holds and moves the liver over four seconds', () => {
  const s = useSimStore.getState();
  const c = loadCaseById('normal-excellent-window');
  try {
    s.setMode('sandbox');
    s.loadCase(c.id);
    s.startPresetView('subcostal-ivc');
    const { patient } = useSimStore.getState();
    assert.equal(patient.respiration, 'free-breathing');
    s.startPresetView('plax');
    assert.equal(useSimStore.getState().patient.respiration, 'expiration');
    for (const respiration of ['expiration', 'inspiration', 'breath-hold', 'free-breathing'] as const) {
      s.setPatient({ respiration });
      s.startPresetView('subcostal-ivc');
      assert.equal(useSimStore.getState().patient.respiration, respiration);
      s.startPresetView('plax');
    }

    const { heart, thorax } = buildCaseModels(c, patient);
    const probe = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
    const input = baseInput({ patient, probe, modality: 'm-mode', display: { width: 240, height: 260 } });
    input.spectral.sweepSpeedMmPerS = 25;
    const core = new SimulatorCore(c, input);
    try {
      const { cine } = core as unknown as { cine: CineBuffer };
      let travel = 0;
      for (let i = 0; i < 40; i++) {
        core.step(0.1, false);
        const { scene, spec, beam } = cine.newest!;
        const dy = scene.thorax.diaphragmTravelCm;
        if (-dy <= travel) continue;
        travel = -dy;
        const a = scene.heartPose.respiratoryAnchors!;
        const base = heartToTorso(heart.frame, anchorsCached(heart).ivcB);
        assert.ok(Math.abs(heartToTorso(scene.heart.frame, a.ivcB).y - base.y - dy) < 1e-6);
        const packed = allocPacked();
        packScene(scene, beam, spec, packed);
        assert.equal(packed.data[PARAM_OFFSET.TH_DIAPH_DY!], Math.fround(dy));
        assert.equal(packed.data[PARAM_OFFSET.IVC_BY!], Math.fround(a.ivcB.y));
      }
      assert.ok(travel > 0.45);
      const { grey, cols, samples, head } = core.mmodeStrip!;
      assert.equal(head, cols);
      const dr = input.settings.depthCm / samples;
      // Track both inner walls on the fixed central ray, independently of the pose.
      const diameters = Array.from({ length: cols }, (_, i) => {
        let a = Math.round(10.1 / dr), b = a;
        while (a > 0 && grey[a * cols + i]! < 90) a--;
        while (b < samples && grey[b * cols + i]! < 90) b++;
        return (b - a) * dr;
      }).sort((a, b) => a - b);
      const lo = diameters[Math.floor(cols * 0.05)]!, hi = diameters[Math.floor(cols * 0.95)]!;
      assert.ok(lo > 0.25 && hi < 2.2 && 1 - lo / hi > 0.5, JSON.stringify({ lo, hi }));
      // Every parenchymal row must vary over the breath, even below 6.5 cm.
      for (let j = Math.ceil(5.5 / dr); j < 8.8 / dr; j++) {
        const row = grey.subarray(j * cols, (j + 1) * cols);
        const mean = row.reduce((sum, g) => sum + g, 0) / cols;
        const variance = row.reduce((sum, g) => sum + (g - mean) ** 2, 0) / cols;
        assert.ok(Math.sqrt(variance) > 10, String(j));
      }
    } finally {
      core.dispose();
    }
  } finally {
    useSimStore.setState(s, true);
  }
});

it('33G · focused TAPSE keeps a narrow moving hinge and clear RV lumen at live 960 px cadence', t => {
  const median = (xs: number[]) => xs.sort((a, b) => a - b)[xs.length >> 1]!;
  for (const id of ['normal-excellent-window', 'pulmonary-hypertension-rv']) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const rv = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
    const probe = focusAnalyticRightVentricle(rv, heart, thorax, tables);
    const beam = beamFrameFromPose(poseFromControl(thorax, probe));
    const input = baseInput({ probe, display: { width: 960, height: 260 } });
    input.spectral.sweepSpeedMmPerS = 50;
    const core = new SimulatorCore(c, input);
    try {
      const initial = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
      assert.ok(initial?.kind === 'canonicalControl' && initial.cursorThetaRad !== undefined);
      for (let i = 0; i < 10; i++) core.step(0.1, false);
      const aim = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok);
      const { thetaRad, rCm } = aim.result;
      assert.ok(Math.abs(initial.cursorThetaRad - thetaRad) < 0.01, id);
      const axis = add(scale(beam.forward, Math.cos(thetaRad)), scale(beam.lateral, Math.sin(thetaRad)));
      core.setInput({ ...input, modality: 'm-mode', gateDepthCm: rCm, cursorThetaRad: thetaRad });
      const { strips } = core as unknown as { strips: StripEngine };
      const advance = strips.advance.bind(strips);
      const timings: number[] = [], widths: number[] = [], displayed: number[] = [];
      strips.advance = (...args) => {
        const start = performance.now();
        advance(...args);
        if (args[0] === 0.02) timings.push(performance.now() - start);
      };
      // Sample the last emitted envelope of each frame before log compression.
      // The projected material hinge bounds a search, it supplies no image values.
      for (let i = 0; i < 44; i++) {
        core.step(i < 14 ? 0.1 : 0.02, false);
        const { grey, cols, head, samples, phase } = core.mmodeStrip!;
        const dr = input.settings.depthCm / samples;
        const col = (head - 1) % cols;
        const hp = computeHeartPose(heart, cycleStateAt(tables, phase[col]!));
        const [x, y, z, r] = hp.valves.tvRing;
        const ring = heartToTorso(heart.frame, v3(x - r + hp.swingX, y, z + skirtOffset(hp.valves.tv, Math.PI)));
        const center = Math.round(dot(sub(ring, beam.origin), axis) / dr);
        const width = (at: (j: number) => number) => {
          let row = center;
          for (let j = center - 16; j < center + 10; j++) if (at(j) > at(row)) row = j;
          const half = at(row) / 2;
          let a = row, b = row;
          while (a > 0 && at(a - 1) > half) a--;
          while (b + 1 < samples && at(b + 1) > half) b++;
          return (b - a + 1) * dr;
        };
        const { mmodeColumn } = strips as unknown as { mmodeColumn: Float32Array };
        widths.push(width(j => mmodeColumn[j]!));
        displayed.push(width(j => grey[j * cols + col]!));
      }
      const m = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
      assert.ok(m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse');
      const { cols, grey, samples, phase } = core.mmodeStrip!;
      assert.equal(cols, 960);
      const dr = input.settings.depthCm / samples;
      // Search every phase between the septomarginal band and leaflet tips.
      let artifact = 0;
      // A rectangular echo occupies multiple pulses, unlike a single
      // receiver-noise spike. Measure all 0.8 mm × 12.5 ms patches.
      // In PH the moderator band clears the shallower part of this
      // window after systole. Include the original box during that interval.
      const ph = id === 'pulmonary-hypertension-rv';
      for (let j = Math.ceil((ph ? 7.1 : 7.8) / dr); j + 3 < 9.0 / dr; j++) {
        for (let i = 0; i + 5 < cols; i++) {
          if (j * dr < 7.8 && (phase[i]! < 0.53 || phase[i]! > 0.60)) continue;
          let total = 0;
          for (let v = 0; v < 4; v++) for (let u = 0; u < 6; u++) total += grey[(j + v) * cols + i + u]!;
          artifact = Math.max(artifact, total / 24);
        }
      }
      // Measure a whole beat with a populated cache, after the deliberately
      // coarse initial ticks used for the image checks.
      timings.length = 0;
      for (let i = 0; i < Math.ceil(tables.rrS / 0.02); i++) core.step(0.02, false);
      const detail = JSON.stringify({ id, tapse: m.result.tapseCm, fwhm: median(widths),
        displayed: median(displayed), artifact, cadence: median(timings), count: timings.length });
      t.diagnostic(detail);
      assert.ok(Math.abs(m.result.tapseCm - c.physiology.tapseCm) < 0.16, detail);
      assert.ok(median(widths) <= 0.30 && median(displayed) <= 0.50, detail);
      assert.ok(artifact < 65, detail);
      assert.ok(timings.length >= 25 && median(timings) < 20, detail);
    } finally {
      core.dispose();
    }
  }
});
