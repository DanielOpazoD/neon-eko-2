import assert from 'node:assert/strict';
import { it } from 'node:test';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub, v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { skirtOffset } from '@/simulator/anatomy/valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { BREATH_PERIOD_S } from '@/simulator/cardiac-cycle/respiration';
import { baseInput } from '@/simulator/core/baseInput';
import { thoraxAtTime } from '@/simulator/core/coreSceneBuilder';
import { MMODE_PRF_HZ, mmodeLineSamples } from '@/simulator/core/mmodeStrip';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { StripEngine } from '@/simulator/core/stripEngine';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { cordBeamPower } from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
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

type Line = ReturnType<ReturnType<typeof plaxScan>['line']>;

function quantile(values: number[], q: number) {
  assert.ok(values.length);
  return values.sort((a, b) => a - b)[Math.floor(q * values.length)]!;
}

// Measure only actual central-ray intersections. A bright off-axis neighbour
// can still give a pretty strip when the cursor has missed the leaflet.
function ridge({ structure, grey }: Line, id: Structure) {
  const lo = structure.indexOf(id), hi = structure.lastIndexOf(id);
  assert.ok(lo > 0, `Missing central intersection with structure ${id}`);
  const peak = Math.max(...grey.subarray(lo, hi + 1));
  return { lo, hi, peak, row: grey.indexOf(peak, lo) };
}

it('37 · the aortic closure line is continuous, with dark blood on both sides and in the LA', t => {
  for (const [id, theta] of [['normal-excellent-window', 0.53], ['hocm-sam', 0.50]] as const) {
    const { line } = plaxScan(id, theta);
    const above: number[] = [], below: number[] = [], la: number[] = [], peaks: number[] = [];
    for (let i = 0; i < 100; i++) {
      const { structure: s, tissue, grey, state } = line(i / 100);
      if (state.avOpen > 0) continue;
      const blood = (x: number, j: number) => x === Structure.AorticRoot && tissue[j] === Tissue.Blood;
      const a = s.findIndex(blood), b = s.findLastIndex(blood);
      assert.ok(a > 0 && b - a > 60);
      const mid = (a + b) >> 1;
      // Locate the closure independently of central cusp classification.
      peaks.push(Math.max(...grey.subarray(mid - 30, mid + 30)));
      // Exclude the wall impulse response (2 mm) and the moving central
      // coaptation zone (±4 mm). Include dim and bright blood alike.
      for (let j = a + 11; j < b - 10; j++) {
        if (!blood(s[j]!, j)) continue;
        if (j < mid - 20) above.push(grey[j]!);
        if (j > mid + 20) below.push(grey[j]!);
      }
      for (let j = b; j < grey.length - 10; j++) {
        if (s[j - 10] === Structure.LaCavity && s[j] === Structure.LaCavity && s[j + 10] === Structure.LaCavity)
          la.push(grey[j]!);
      }
    }
    t.diagnostic(JSON.stringify({ id, closed: peaks.length, minClosure: Math.min(...peaks),
      median: [above, below, la].map(x => quantile(x, 0.5)), p90: [above, below, la].map(x => quantile(x, 0.9)) }));
    assert.ok(peaks.length >= 55 && Math.min(...peaks) >= 100);
    for (const region of [above, below, la]) {
      assert.ok(region.length > 500 && quantile(region, 0.5) <= 10 && quantile(region, 0.90) < 35);
    }
  }
});

const MV_TIP_RAD = 0.16;

it('37 · one stationary PLAX pencil resolves the full anterior M and simultaneous posterior W', t => {
  const { line, dr, tables } = plaxScan('normal-excellent-window', MV_TIP_RAD);
  const beat = Array.from({ length: 100 }, (_, i) => line(i / 100));
  const anterior = beat.map(l => ridge(l, Structure.MitralAnterior));
  const tm = tables.timings;
  const peakA = Math.round(50 * (tm.aStartS + tm.aEndS) / tm.rrS);
  const posterior = beat.slice(60, peakA + 2).map(l => ridge(l, Structure.MitralPosterior));
  const minA = Math.min(...anterior.map(x => x.peak)), minP = Math.min(...posterior.map(x => x.peak));
  const depth = (i: number) => anterior[i]!.row * dr;
  const d = depth(51), e = depth(63), f = depth(79), a = depth(peakA), c = depth(Math.ceil(100 * tm.mvcS / tm.rrS));
  const mirror = (i: number) => posterior[i - 60]!.row * dr;
  t.diagnostic(JSON.stringify({ minA, minP, d, e, f, a, c, pml: [mirror(63), mirror(79), mirror(peakA)] }));
  assert.ok(minA >= 100 && minP >= 100);
  assert.ok(d > f && c > f && f - e > 1 && a > e && f - a > 0.5);
  assert.ok(Math.min(mirror(63), mirror(peakA)) - mirror(79) > 0.15);
});

it('37 · opening and closure survive the tightest live budget and a cached second beat', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const probe = canonicalControl(getViewTarget('plax'), heart, thorax);
  const input = baseInput({ probe, modality: 'm-mode', cursorThetaRad: MV_TIP_RAD, display: { width: 720, height: 460 } });
  const core = new SimulatorCore(c, input);
  try {
    const { strips } = core as unknown as { strips: StripEngine };
    const advance = strips.advance.bind(strips);
    strips.advance = (dt, beam, spec, _budget, ctx) => advance(dt, beam, spec, 0, ctx);
    for (let i = 0; i < 100; i++) core.step(0.02, false);
    const { head, cols, samples, grey, span, phase } = core.mmodeStrip!;
    assert.equal(head, cols);
    assert.ok(span.some(x => x > 1));
    const dr = input.settings.depthCm / samples;
    let previous = 0, step = 0, wraps = 0, minA = 255, minP = 255;
    for (let i = 0; i < head; i++) {
      const peak = (from: number, to: number) => {
        let j = Math.ceil(from / dr);
        for (let k = j + 1; k < to / dr; k++) if (grey[k * cols + i]! > grey[j * cols + i]!) j = k;
        return { value: grey[j * cols + i]!, mm: j * dr * 10 };
      };
      const a = peak(6.32, 9.52);
      minA = Math.min(minA, a.value);
      if (phase[i]! > 0.60 && phase[i]! < 0.94) minP = Math.min(minP, peak(9.30, 10.40).value);
      if (i) {
        if (phase[i]! < phase[i - 1]!) wraps++;
        step = Math.max(step, Math.abs(a.mm - previous));
      }
      previous = a.mm;
    }
    t.diagnostic(JSON.stringify({ head, wraps, minA, minP, step }));
    assert.ok(wraps >= 2 && minA >= 100 && minP >= 100 && step <= 3.8);
  } finally {
    core.dispose();
  }
});

it('37 · blood inside the mitral funnel stays dark across normal, MS, AR and HFrEF filling', t => {
  for (const [id, angle] of [
    ['normal-excellent-window', MV_TIP_RAD], ['mitral-stenosis-severe', 0.11],
    ['aortic-regurgitation-severe', 0.20], ['hfref-severe-mr', 0.11],
  ] as const) {
    const { line } = plaxScan(id, angle);
    const lumen: number[] = [], peaks: number[] = [];
    for (let i = 0; i < 100; i++) {
      const l = line(i / 100);
      const anterior = ridge(l, Structure.MitralAnterior);
      peaks.push(anterior.peak);
      if (i < 61 || i > 92) continue;
      const p = l.structure.indexOf(Structure.MitralPosterior);
      // In a dilated ventricle the shorter leaflet can leave the plane.
      // Sample 7 mm behind the AML in that case, with the same 2 mm margin.
      const start = anterior.hi + 10, end = p < 0 ? start + 35 : p - 10;
      for (let j = start; j < end; j++) if (l.tissue[j] === Tissue.Blood) lumen.push(l.grey[j]!);
    }
    const median = quantile(lumen, 0.5), p90 = quantile(lumen, 0.9), min = Math.min(...peaks);
    t.diagnostic(JSON.stringify({ id, angle, median, p90, min }));
    assert.ok(lumen.length > 500 && median <= 10 && p90 < 45 && min - median > 100);
  }
});

it('37 · concordant MS leaflet motion and a delayed HFrEF A–C shoulder with high EPSS', t => {
  const ms = plaxScan('mitral-stenosis-severe', 0.06);
  const start = ms.line(0.70), end = ms.line(0.90);
  for (const id of [Structure.MitralAnterior, Structure.MitralPosterior]) {
    const travel = (ridge(end, id).row - ridge(start, id).row) * ms.dr;
    assert.ok(travel > 0.08 && travel < 0.35);
  }
  for (let i = 70; i <= 90; i++) {
    const l = ms.line(i / 100);
    const p = ridge(l, Structure.MitralPosterior);
    assert.ok(p.peak > 100 && p.lo - ridge(l, Structure.MitralAnterior).hi > 25);
  }
  const hf = plaxScan('hfref-severe-mr', 0.11);
  const at = (phase: number) => ridge(hf.line(phase), Structure.MitralAnterior).row * hf.dr * 10;
  const epss = at(0.76) - hf.line(0.76).structure.lastIndexOf(Structure.LvWallSeptal) * hf.dr * 10;
  const tm = hf.tables.timings;
  const lateA = (u: number) => at(((tm.aStartS + (tm.aEndS - tm.aStartS) * u) / tm.rrS) % 1);
  const b = lateA(0.74), bump = lateA(0.68) - b, release = lateA(0.86) - b;
  t.diagnostic(JSON.stringify({ epss, bump, release }));
  assert.ok(epss > 20 && bump >= 1 && Math.abs(lateA(0.71) - b) < 0.8 && release > 3.5);
});

it('37 · both SAM limbs stay visible through systolic septal contact at +0.12 rad', t => {
  const { line, dr } = plaxScan('hocm-sam', 0.12);
  const gap: number[] = [], peaks: number[] = [];
  for (let i = 0; i <= 50; i++) {
    const l = line(i / 100);
    const a = ridge(l, Structure.MitralAnterior);
    const septum = l.structure.lastIndexOf(Structure.LvWallSeptal, a.lo);
    assert.ok(septum > 0);
    gap.push((a.lo - septum - 1) * dr * 10);
    peaks.push(a.peak);
  }
  const minimum = Math.min(...gap);
  t.diagnostic(JSON.stringify({ minimum, phase: gap.indexOf(minimum) / 100, minPeak: Math.min(...peaks) }));
  assert.ok(Math.min(...peaks) >= 100 && minimum === 0);
  assert.ok(gap.slice(28, 40).every(mm => mm <= 0.2));
  assert.ok(gap[10]! > 10 && gap[45]! > 10);
});

it('37 · diastolic RV indentation and anechoic posterior fluid in tamponade', t => {
  const { line, dr, tables } = plaxScan('pericardial-effusion-tamponade', -0.04);
  const inner = (p: number) => line(p).structure.indexOf(Structure.RvCavity) * dr * 10;
  const tm = tables.timings;
  const filling = (tm.mitralOpenS + 0.006) / tm.rrS;
  assert.ok(line(filling).state.mvOpen > 0);
  const indentation = inner(filling) - Math.max(inner(tm.pulmonaryCloseS / tm.rrS), inner(0.97));
  const fluid: number[] = [];
  for (let i = 0; i < 40; i++) {
    const { structure: s, grey } = line(i / 40);
    const end = s.lastIndexOf(Structure.PericardialEffusion);
    let start = end;
    while (s[start - 1] === Structure.PericardialEffusion) start--;
    assert.ok(start * dr > 9 && (end - start) * dr > 1.5);
    fluid.push(...grey.subarray(start + 10, end - 9));
  }
  t.diagnostic(JSON.stringify({ indentation, median: quantile(fluid, 0.5), p90: quantile(fluid, 0.9) }));
  assert.ok(indentation >= 3 && quantile(fluid, 0.9) < 12);
});

it('37 · IVC M-mode fits one breath and restores only an untouched sweep', () => {
  const s = useSimStore.getState();
  const speed = () => useSimStore.getState().spectral.sweepSpeedMmPerS;
  try {
    s.setMode('sandbox');
    s.loadCase('normal-excellent-window');
    s.startPresetView('subcostal-ivc');
    s.setModality('m-mode');
    assert.equal(speed(), 25);
    s.setSpectral({ gainDb: 1 });
    s.setModality('pw');
    assert.equal(speed(), 50);
    s.setModality('m-mode');
    assert.equal(speed(), 25);
    s.startPresetView('plax');
    assert.equal(speed(), 50);
    s.startPresetView('subcostal-ivc');
    assert.equal(speed(), 25);
    s.setSpectral({ sweepSpeedMmPerS: 25 });
    s.startPresetView('plax');
    assert.equal(speed(), 25);
    for (const manual of [50, 100]) {
      s.setSpectral({ sweepSpeedMmPerS: manual });
      s.startPresetView('subcostal-ivc');
      assert.equal(speed(), manual);
      s.startPresetView('a4c');
      assert.equal(speed(), manual);
    }
  } finally {
    s.loadCase(s.caseId); // cancel pending preset requests
    useSimStore.setState(s, true);
  }
});

const median = (values: number[]) => quantile(values, 0.5);

it('37 · both caval walls recover in the same strip and the hepatic speckle moves', t => {
  const c = loadCaseById('normal-excellent-window');
  const patient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration: 'free-breathing' as const };
  const { heart, thorax } = buildCaseModels(c, patient);
  const probe = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
  const input = baseInput({ patient, probe, modality: 'm-mode', display: { width: 240, height: 260 } });
  input.spectral.sweepSpeedMmPerS = 25;
  const core = new SimulatorCore(c, input);
  try {
    for (let i = 0; i < 40; i++) core.step(0.1, false);
    const { grey, samples, head, cols } = core.mmodeStrip!;
    assert.equal(head, cols);
    const travel = -thoraxAtTime(thorax, patient.respiration, 0.4 * BREATH_PERIOD_S).diaphragmTravelCm;
    const dr = input.settings.depthCm / samples;
    const diameter = Array.from({ length: cols }, (_, i) => {
      let a = Math.floor(10.1 / dr), b = a;
      while (a && grey[a * cols + i]! < 90) a--;
      while (b < samples && grey[b * cols + i]! < 90) b++;
      return (b - a) * dr;
    });
    const start = median(diameter.slice(0, 12)), end = median(diameter.slice(-12));
    const minimum = Math.min(...diameter), trough = diameter.indexOf(minimum) / cols;
    // Fraction of temporal variance that remains correlated after 200 ms
    // in the same parenchymal row. Steady stripes stay near one.
    const lags: number[] = [];
    const lag = Math.round(0.2 * cols / BREATH_PERIOD_S);
    for (let j = Math.ceil(5.5 / dr); j < 8.8 / dr; j++) {
      const row = grey.subarray(j * cols, (j + 1) * cols);
      const mean = row.reduce((a, b) => a + b, 0) / cols;
      let cross = 0, energy = 0;
      for (let i = lag; i < cols; i++) {
        cross += (row[i]! - mean) * (row[i - lag]! - mean);
        energy += (row[i]! - mean) ** 2;
      }
      lags.push(energy ? cross / energy : 1);
    }
    const hepaticLag = median(lags);
    t.diagnostic(JSON.stringify({ start, minimum, end, trough, travel, hepaticLag }));
    assert.ok(travel >= 0.8 && travel <= 1.2);
    assert.ok(trough > 0.27 && trough < 0.56 && minimum > 0.25);
    assert.ok(Math.min(start, end) > 2 * minimum && Math.abs(end - start) < 0.3);
    assert.ok(hepaticLag < 0.08);
  } finally {
    core.dispose();
  }
});

it('37 · the same lateral hinge dominates direct and interpolated TAPSE columns', t => {
  for (const [id, target, minGrey] of [
    ['normal-excellent-window', 2.2, 170], ['pulmonary-hypertension-rv', 1.3, 155],
  ] as const) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const probe = focusAnalyticRightVentricle(canonicalControl(getViewTarget('rv-focused'), heart, thorax),
      heart, thorax, tables);
    const beam = beamFrameFromPose(poseFromControl(thorax, probe));
    const input = baseInput({ probe, modality: 'm-mode', display: { width: 320, height: 260 } });
    const core = new SimulatorCore(c, input);
    try {
      const aim = core.request({ kind: 'canonicalControl', viewId: 'rv-focused' });
      assert.ok(aim?.kind === 'canonicalControl' && aim.cursorThetaRad !== undefined && aim.gateDepthCm !== undefined);
      const theta = aim.cursorThetaRad;
      const axis = add(scale(beam.forward, Math.cos(theta)), scale(beam.lateral, Math.sin(theta)));
      core.setInput({ ...input, cursorThetaRad: theta, gateDepthCm: aim.gateDepthCm });
      const dense = new StripEngine();
      const { strips } = core as unknown as { strips: StripEngine };
      const advance = strips.advance.bind(strips);
      // Force the tightest live budget and trace a control on exactly the same clock.
      strips.advance = (dt, beam, spec, _budget, ctx) => {
        dense.advance(dt, beam, spec, Infinity, ctx);
        advance(dt, beam, spec, 0, ctx);
      };
      for (let i = 0; i < 12; i++) core.step(0.1, false);
      const live = core.mmodeStrip!, direct = dense.mmodeStrip!;
      assert.equal(live.head, direct.head);
      assert.ok(live.span.some(s => s > 1) && !direct.span.some(s => s > 1));
      const { head, samples, cols, phase } = live;
      const dr = input.settings.depthCm / samples;
      const peaks: number[] = [], contrast: number[] = [], depths: number[] = [], shifts: number[] = [];
      for (let i = 0; i < head; i++) {
        // Only the search window uses the independent lateral material point at azimuth π.
        const hp = computeHeartPose(heart, cycleStateAt(tables, phase[i]!));
        const [x, y, z, r] = hp.valves.tvRing;
        const point = heartToTorso(heart.frame, v3(x - r + hp.swingX, y, z + skirtOffset(hp.valves.tv, Math.PI)));
        const center = Math.floor(dot(sub(point, beam.origin), axis) / dr);
        const peakRow = (grey: Uint8ClampedArray) => {
          let row = center;
          for (let j = center - 12; j <= center + 12; j++) {
            if (grey[j * cols + i]! > grey[row * cols + i]!) row = j;
          }
          return row;
        };
        const row = peakRow(live.grey), ref = peakRow(direct.grey);
        const peak = live.grey[row * cols + i]!;
        let runnerUp = 0;
        for (let j = row - 30; j <= row + 30; j++) {
          if (Math.abs(j - row) >= 10) runnerUp = Math.max(runnerUp, live.grey[j * cols + i]!);
        }
        peaks.push(peak, direct.grey[ref * cols + i]!);
        contrast.push(peak - runnerUp);
        depths.push(row * dr);
        shifts.push(Math.abs(row - ref) * dr);
      }
      const excursion = Math.max(...depths) - Math.min(...depths);
      const separation = median(contrast);
      const error = Math.max(...shifts);
      t.diagnostic(JSON.stringify({ id, excursion, min: Math.min(...peaks), median: median(peaks),
        separation, error, interpolated: live.span.filter(x => x > 1).length }));
      assert.ok(Math.abs(excursion - target) <= 0.15);
      assert.ok(Math.min(...peaks) >= minGrey && separation > 50 && error <= 0.08);
    } finally {
      core.dispose();
    }
  }
});

it('37 · chordal return persists through relaxation and mirrors GLSL at oblique incidence and the insertion', () => {
  const gpu = glslMirrors([GLSL_COMMON]).find(m => m.tsName === 'cordBeamPower')?.glsl;
  assert.ok(gpu);
  for (const [dx, dy] of [[1, 0], [0, 1], [0.6, 0.8]] as const) {
    for (const t of [0.4, 0.75, 0.95]) {
      const power = (dz: number, contraction: number) => {
        const args = [t * dx, t * dy, t * dz, dx, dy, dz, 0.10, 0.05, 0.08, 0.14, 204, contraction] as const;
        const p = cordBeamPower(...args);
        assert.equal(gpu(...args), p);
        return p;
      };
      const relaxed = power(0, 0), taut = power(0, 1);
      assert.ok(relaxed >= 0.3 * taut && taut > relaxed);
      const oblique = power(0.25, 0);
      assert.ok(oblique > 0.4 * relaxed && oblique < relaxed && power(0.8, 0) < 0.01 * relaxed);
    }
  }
});

it('37 · paired PLAX and A4C sectors resolve chordae in filling and ejection while preserving whole-LV gCNR', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const acq = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const spec = polarSpecFor(acq, 'high');
  for (const view of ['plax', 'a4c'] as const) {
    const control = canonicalControl(getViewTarget(view), heart, thorax);
    const beam = beamFrameFromPose(poseFromControl(thorax, control));
    const mvc = tables.timings.mvcS / tables.rrS;
    for (const phase of [0, mvc, 0.24, 0.62]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const acquire = (chordae: Float64Array) => {
        const heartPose = { ...hp, valves: { ...hp.valves, chordae } };
        const frame = allocPolarFrame(spec);
        const gray = new Uint8ClampedArray(frame.structure.length);
        const physics = scenePhysicsFor(c, acq);
        new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics }, beam, spec, phase, frame);
        applyConsole(frame, acq, createConsoleState(c.seed), gray);
        return { frame, gray };
      };
      const { frame, gray } = acquire(hp.valves.chordae);
      const off = acquire(new Float64Array(0)).gray;
      // Include sub-resolution contributions labelled as LV blood. Matched
      // subtraction excludes the adjoining leaflet and wall echoes.
      const visible = gray.filter((g, i) => (frame.structure[i] === Structure.Chordae ||
        frame.structure[i] === Structure.LvCavity) && g - off[i]! >= 25).sort();
      t.diagnostic(view + ' φ=' + phase + ' chordal cells=' + visible.length + ' median=' + visible[visible.length >> 1]);
      assert.ok(visible.length >= (view === 'plax' ? 90 : 30) && visible[visible.length >> 1]! >= 45);

      if (view === 'plax' && phase === mvc) {
        // Same whole-region, un-eroded histograms as R115, including all interfaces.
        const pdf = (labels: Uint8Array, id: number) => {
          const h = new Uint32Array(256);
          const region = gray.filter((_, i) => labels[i] === id);
          for (const g of region) h[g]!++;
          return Array.from(h, n => n / region.length);
        };
        const lv = pdf(frame.structure, Structure.LvCavity), myo = pdf(frame.tissue, Tissue.Myocardium);
        const gCNR = 1 - lv.reduce((s, p, i) => s + Math.min(p, myo[i]!), 0);
        t.diagnostic('PLAX LV gCNR=' + gCNR.toFixed(6));
        assert.ok(gCNR >= 0.928);
      }
      if (view === 'a4c' && phase === mvc) {
        // Two independent fibres coincident within the beam must return
        // more energy than a single fibre. Max pooling gives identical frames.
        const p1 = hp.valves.chordae.slice(10 * CHORD_STRIDE, 11 * CHORD_STRIDE);
        const one = acquire(p1), pair = acquire(Float64Array.of(...p1, ...p1));
        assert.deepEqual(one.frame.structure, pair.frame.structure);
        const stronger = pair.gray.filter((g, i) => g >= one.gray[i]! + 5);
        t.diagnostic('A4C brighter cells from second fibre=' + stronger.length);
        assert.ok(stronger.length >= 15);
      }
    }
  }
});
