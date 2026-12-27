import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spectralCursorForView, spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { loadCaseById } from '@/cases';
import { annularKinematics } from '@/simulator/cardiac-cycle/materialMotion';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { effectiveSpectralSettings } from '@/simulator/core/strip/stripCalibration';
import { applySpectralRejectCurve, drawSweepMarker, shadeCwScale } from '@/simulator/core/strip/stripPainter';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { SpectralPacketStream } from './packetStream';
import { displayPacketSamplesFor, pulsedPacketTiming } from './pulsedIq';
import { wallFilterPower } from './scatteringModel';
import { SPECTRAL_BINS as N, spectralDefaultsFor, spectralRange } from './spectrum';

const normal = 'normal-excellent-window', ph = 'pulmonary-hypertension-rv';
const preserved = 'hfpef-concentric-lvh', reduced = 'hfref-severe-mr';
const ar = 'aortic-regurgitation-severe', mvp = 'mvp-primary-mr';
const as = 'aortic-stenosis-severe', ms = 'mitral-stenosis-severe';
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

type Target = 'pa-valve' | 'mitral' | 'lvot-pw-intercostal' | 'rvot-pw' | 'arch' |
  'av-cw' | 'ar-cw' | 'mitral-cw' | 'tr-cw' | 'septal' | 'lateral' | 'rv';

function setup(core: SimulatorCore, id: string, target: Target, viewId: string, width: number) {
  const modality = target.endsWith('-cw') ? 'cw'
    : target === 'septal' || target === 'lateral' || target === 'rv' ? 'tdi' : 'pw';
  const { heart, thorax } = core.models;
  const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
  core.setInput(baseInput({ probe }));
  core.step(0.025, false);
  const focus = target === 'pa-valve' ? 'rvot-pw' : target === 'ar-cw' || target === 'av-cw' || target === 'tr-cw' ||
    target === 'lvot-pw-intercostal' || target === 'rvot-pw' ? target : undefined;
  const aim = core.request({ kind: 'canonicalControl', viewId, focus });
  assert.ok(aim?.kind === 'canonicalControl');
  const valve = target === 'tr-cw' ? 'tricuspid' : 'mitral';
  const spectral = { ...spectralDefaultsFor(modality), ...spectralDefaultForView(modality, viewId, id, valve) };
  const gate = () => {
    if (target === 'pa-valve') return { gateDepthCm: 6.4, cursorThetaRad: 0.459 };
    if (target === 'mitral') {
      const r = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(r?.kind === 'autoDopplerTarget' && r.result.ok);
      return { cursorThetaRad: r.result.thetaRad, gateDepthCm: r.result.rCm };
    }
    if (target === 'septal' || target === 'lateral') return aim.a4cTdi?.[target];
    if (target === 'rv') return aim.rvTdi;
    if (target === 'mitral-cw' && aim.mitralCw) return aim.mitralCw;
    if (target === 'arch' || target === 'mitral-cw')
      return spectralCursorForView(modality, viewId, 16, 1.35, 0, id);
    return aim;
  };
  const g = gate();
  assert.ok(g && g.gateDepthCm != null && g.cursorThetaRad != null, id);
  const input = baseInput({
    modality, spectral, probe: target === 'mitral-cw' && aim.mitralCw ? aim.mitralCw.control : aim.control,
    gateDepthCm: g.gateDepthCm, cursorThetaRad: g.cursorThetaRad, display: { width, height: 810 },
  });
  core.setInput(input);
  return effectiveSpectralSettings({ modality, spectral, gateDepthCm: g.gateDepthCm,
    color: input.color, depthCm: input.settings.depthCm, frequencyMHz: input.settings.frequencyMHz,
    aliasing: modality !== 'cw' });
}

// Each acquisition contains a full beat. Use the receiver's calibrated bins
// (including the round-trip PRF cap), keeping the display and trace separate.
function capture(id: string, target: Target, view = 'a4c') {
  const core = new SimulatorCore(loadCaseById(id), baseInput());
  try {
    const s = setup(core, id, target, view, 868);
    for (let i = 0; i < (target === 'ar-cw' ? 18 : 11); i++) core.step(0.1, false);
    const { data, display, head, cols, phase, clickWeights } = core.spectralStrip;
    assert.ok(data && display && clickWeights && head > 400 && head < cols);
    const { vMin, vMax } = spectralRange(s);
    const dv = (vMax - vMin) / N;
    const { tables } = core.models;
    const { rrS, timings: tm } = tables;
    const columns = Array.from({ length: head }, (_, i) => i);
    const time = (i: number) => rrS * phase[i]!;
    const during = (start: number, end: number) =>
      columns.filter(i => time(i) >= start && time(i) < end && clickWeights[i]! < 0.01);
    const eject = (u: number) => tm.ejectionStartS + u * (tm.ejectionEndS - tm.ejectionStartS);
    const velocity = (b: number) => vMax - (b + 0.5) * dv;
    const gray = (i: number, b: number) => applySpectralRejectCurve(display[i * N + b]!, 0);
    const band = (frames: number[], from: number, to: number) => {
      const bins = Array.from({ length: N }, (_, b) => b).filter(b =>
        velocity(b) > Math.min(from, to) && velocity(b) < Math.max(from, to));
      assert.ok(frames.length && bins.length, JSON.stringify({ id, from, to }));
      return mean(frames.map(i => mean(bins.map(b => gray(i, b)))));
    };
    const edge = (i: number, sign: number) => {
      let v = 0;
      for (let b = 0; b < N; b++) {
        if (data[i * N + b]! >= 0.35) v = Math.max(v, sign * velocity(b));
      }
      return v;
    };
    const peak = (frames: number[], sign: number) => Math.max(...frames.map(i => edge(i, sign)));
    let pht = 0;
    if (target === 'ar-cw') {
      const r = core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' });
      assert.ok(r?.kind === 'autoMeasureStrip' && r.result.ok && r.result.target === 'ar-pht' && r.result.pht);
      pht = r.result.pht.phtMs;
    }
    return { id, tm, rrS, tables, data, columns, time, velocity, clickWeights, edge, peak, band, gray,
      pht, during, eject, dv, vMin, vMax };
  } finally {
    core.dispose();
  }
}
type Strip = ReturnType<typeof capture>;

test('35A · two overlapping sub-packets retain mean power and shorten the grain correlation time', () => {
  for (const mode of ['pw', 'tdi'] as const) {
    const s = { ...spectralDefaultsFor(mode), scaleMps: mode === 'pw' ? 0.65 : 0.2 };
    const rate = pulsedPacketTiming(s.scaleMps, 2.5).prfHz;
    const ms = 1000 * displayPacketSamplesFor(rate, mode) / rate;
    assert.ok(mode === 'pw' ? ms >= 10 && ms <= 15 : ms >= 22 && ms <= 32);
    const stream = new SpectralPacketStream();
    const unit = new Float32Array(N).fill(1);
    const frames = Array.from({ length: 400 }, (_, i) =>
      stream.measure(unit, mode, s, 2.5, i / 434, 53, 2).slice());
    const lag = mode === 'pw' ? 8 : 25;
    let sum = 0, square = 0, corr = 0, across = 0, n = 0;
    for (let i = lag; i < frames.length; i++) for (let b = 0; b < N; b++) {
      const x = frames[i]![b]!;
      sum += x;
      square += x * x;
      corr += (x - 1) * (frames[i - lag]![b]! - 1);
      across += (x - 1) * (frames[i]![(b + 4) % N]! - 1);
      n++;
    }
    const variance = square / n - (sum / n) ** 2;
    assert.ok(Math.abs(sum / n - 1) < 0.04 && variance > 0.44 && variance < 0.59);
    assert.ok(Math.abs(corr / n / variance) < 0.08);
    // A shorter window alone can trade horizontal holes for vertical streaks.
    assert.ok(Math.abs(across / n / variance) < 0.2, mode + ' velocity correlation');
    stream.reset();
    assert.deepEqual(stream.measure(unit, mode, s, 2.5, 0, 53, 2), frames[0]);
  }
  assert.equal(wallFilterPower(0, 1), 0);
  assert.ok(wallFilterPower(0.7, 1) > 0 && wallFilterPower(0.7, 1) < 0.04);
  assert.equal(wallFilterPower(1, 1), 0.5);
});

function headroom(r: Strip, sign: number) {
  const frames = r.during(0, r.rrS);
  const height = r.peak(frames, sign);
  const margin = ((sign > 0 ? r.vMax : -r.vMin) - height) / (r.vMax - r.vMin);
  assert.ok(height > 0.8 && margin >= 0.1, JSON.stringify({ id: r.id, height, margin }));
  const border = sign > 0 ? r.vMax : r.vMin;
  assert.ok(r.band(frames, border, border - sign * 8 * r.dv) < 0.01, r.id);
}

test('35B · no LVOT wrap or clipping, rounded transmitral band and bidirectional arch clearance', () => {
  const lv = capture(normal, 'lvot-pw-intercostal', 'a5c');
  headroom(lv, -1);
  const crest = lv.during(lv.eject(0.25), lv.eject(0.68));
  const vmax = lv.peak(crest, -1);
  assert.ok(vmax > 0.95 && vmax < 1.25);
  assert.ok(lv.band(crest, -0.3, -0.6) < 0.02);
  for (const i of lv.during(lv.eject(0), lv.eject(1))) for (let b = 0; b < 8; b++)
    assert.ok(lv.gray(i, b) < 0.15, 'wrapped LVOT signal');
  const arch = capture(ar, 'arch', 'suprasternal-arch');
  headroom(arch, -1);
  assert.ok(arch.peak(arch.during(arch.eject(1) + 0.06, arch.rrS), 1) > 0.25);
  for (const id of [normal, preserved, reduced]) {
    const r = capture(id, 'mitral');
    if (id === preserved) headroom(r, 1);
    const t = r.tm.mitralOpenS + r.tm.eAccelS;
    const top = r.during(t - 0.012, t + 0.012);
    const v = r.peak(top, 1);
    assert.ok(r.band(top, 0.25 * v, 0.5 * v) < 0.03);
    assert.ok(r.band(top, 0.79 * v, 0.95 * v) > 0.28);
  }
});

test('35B · PA dome and Flying-W have no sustained holes or diastolic convergence box', () => {
  for (const [id, target] of [[normal, 'rvot-pw'], [ph, 'rvot-pw'], [ph, 'pa-valve']] as const) {
    const r = capture(id, target, 'psax-av');
    const { pulmonaryOpenS: open, pulmonaryCloseS: close } = r.tm;
    const systole = r.during(open + 0.015, close - 0.015);
    const v = r.peak(systole, -1);
    assert.ok(v > 0.3);
    const crest = systole.filter(i => r.edge(i, -1) > 0.92 * v);
    if (id === normal) assert.ok(r.band(crest, -0.2 * v, -0.48 * v) < 0.055, 'laminar window');
    if (id === ph) {
      const diastole = target === 'pa-valve' ? r.during(0.56 * r.rrS, 0.94 * r.rrS)
        : r.during(close + 0.06, r.rrS - 0.04);
      assert.ok(r.band(diastole, 0.03, 0.15) < 0.015);
      assert.ok(Math.max(...diastole.map(i => r.band([i], 0.03, 0.15))) < 0.08);
      if (target === 'pa-valve') {
        for (const i of diastole) for (let b = 0; b < N; b++) {
          const v = r.velocity(b);
          if (v >= 0.03 && v <= 0.15) assert.ok(r.gray(i, b) < 0.12, 'bright near-valve convergence');
        }
      }
    }
    let tested = 0, longest = 0;
    for (let b = 2; b < N - 2; b++) {
      let run = 0;
      for (const i of systole) {
        if (r.velocity(b) > -0.1 || r.data[i * N + b]! < 0.35) { run = 0; continue; }
        tested++;
        assert.ok(r.gray(i, b) > 0.09, 'dark interior pixel');
        run = r.gray(i, b) < 0.28 ? run + 1 : 0;
        longest = Math.max(longest, run);
      }
    }
    assert.ok(tested > 100 && longest < 8, JSON.stringify({ id, tested, longest }));
  }
});

test('35C · graded CW jets, LVOT double envelope, late SAM attenuation and valve clicks', () => {
  for (const [id, target, view] of [
    [as, 'av-cw', 'a5c'], ['hocm-sam', 'av-cw', 'a5c'], [ms, 'mitral-cw', 'a4c'],
    [ph, 'tr-cw', 'a4c'], [ph, 'tr-cw', 'rv-focused'],
  ] as const) {
    const r = capture(id, target, view);
    if (id === ms) headroom(r, 1);
    const sign = id === ms ? 1 : -1;
    const frames = r.during(0, r.rrS);
    const peak = r.peak(frames, sign);
    const crest = frames.filter(i => r.edge(i, sign) >= 0.91 * peak);
    const middle = r.band(crest, 0.2 * sign * peak, 0.55 * sign * peak);
    const fast = r.band(crest, 0.8 * sign * peak, 0.96 * sign * peak);
    assert.ok(middle > fast + 0.035 && fast > 0.18, JSON.stringify({ id, view, middle, fast }));
    if (id === as) {
      const inner = r.band(crest, -0.80, -0.97);
      const side = Math.max(r.band(crest, -0.52, -0.68), r.band(crest, -1.12, -1.35));
      assert.ok(inner > 0.06 + side, JSON.stringify({ inner, side }));
    }
    if (id === 'hocm-sam') assert.ok(peak > 3.4 && fast < r.band(crest, -0.55, -1.15) - 0.1);
    const clicks = r.columns.filter(i => r.clickWeights[i]! > 0.01);
    assert.ok(clicks.length, id);
    assert.ok(Math.max(...clicks.map(i => Math.max(r.band([i], 0.6, 0.85), r.band([i], -0.6, -0.85)))) > 0.12, id);
  }
});

test('35C · AR rounds both valve events, retains measured PHT and varies with acoustic path', testContext => {
  const density = ['a5c', 'a3c'].map(view => {
    const r = capture(ar, 'ar-cw', view);
    const { arPhtMs, arVmaxMps } = r.tables.regurgitation;
    const q = r.tables.arFlowMlps;
    const peak = Math.max(...q);
    const fractions = (start: number, end: number) =>
      Array.from(q, (x, i) => ({ u: x / peak, t: (i + 0.5) * r.rrS / q.length }))
        .filter(x => x.t > start && x.t < end && x.u > 0.05 && x.u < 0.95);
    assert.ok(fractions(r.eject(1), r.eject(1) + 0.022).length >= 2);
    assert.ok(fractions(r.eject(0) - 0.022, r.eject(0)).length >= 2);
    assert.ok(Math.abs(r.pht - arPhtMs) < 0.03 * arPhtMs, JSON.stringify({ view, measured: r.pht, arPhtMs }));
    testContext.diagnostic(view + ' AR PHT ' + r.pht.toFixed(2) + ' ms');
    const near = r.during(r.eject(1) + 0.02, r.eject(1) + 0.075);
    assert.ok(r.peak(near, 1) > 0.85 * arVmaxMps);
    const low = r.band(near, 0.38, 1.1);
    assert.ok(low > r.band(near, 2.5, 3.4));
    return low;
  });
  assert.ok(Math.abs(density[0]! - density[1]!) > 0.002);
});

test('35D · late prolapse recruits area, conserves volume and delays the CW jet vs functional MR', testContext => {
  const jets = [reduced, mvp].map(id => {
    const r = capture(id, 'mitral-cw');
    headroom(r, -1);
    const t = r.tables;
    const dt = t.rrS / t.n;
    const volume = t.mrFlowMlps.reduce((a, q) => a + q * dt, 0);
    assert.ok(Math.abs(volume - t.regurgitation.mrVolumeMl) < 0.001);
    const forward = t.aorticFlowMlps.reduce((a, q) => a + q * dt, 0);
    assert.ok(Math.abs(t.strokeVolumeMl - forward - volume) < 0.001);
    assert.ok(Math.abs(t.volumeCorrectionMl) < 0.001);
    const first = r.during(0, r.eject(1)).find(i => r.edge(i, -1) > 2);
    assert.ok(first !== undefined);
    const density = (a: number, b: number) => r.band(r.during(r.eject(a), r.eject(b)), -1.5, -3);
    const early = density(0, 0.25), late = density(0.7, 0.95);
    assert.ok(late > 0.35);
    const top = r.during(r.eject(0.4), r.eject(0.75));
    const vmax = r.peak(top, -1);
    assert.ok(r.band(top, -1.5, -2.5) > r.band(top, -0.85 * vmax, -vmax));
    if (id === mvp) {
      const area = (u: number) => {
        const i = Math.floor(r.eject(u) / dt);
        return t.mrFlowMlps[i]! / (100 * t.mrVelocityMps[i]!);
      };
      assert.ok(volume >= 60 && area(0.1) < area(0.4) && area(0.4) < area(0.84));
    }
    const onset = r.time(first) / r.rrS, ratio = late / early;
    testContext.diagnostic(JSON.stringify({ id, volume, onset, ratio }));
    return { onset, ratio };
  });
  const [functional, prolapse] = jets;
  assert.ok(prolapse!.onset > functional!.onset + 0.035 && prolapse!.ratio > 1.4 &&
    functional!.ratio < 1.15, JSON.stringify(jets));
});

test('35E · fixed TDI gates resolve both transients, quiescence and a complete RV stroke', t => {
  for (const [id, site] of [[normal, 'septal'], [normal, 'lateral'], [preserved, 'septal'],
    [reduced, 'septal'], [normal, 'rv'], [ph, 'rv']] as const) {
    const rv = site === 'rv';
    const r = capture(id, site, rv ? 'rv-focused' : 'a4c');
    const { tm } = r;
    const open = rv ? tm.pulmonaryOpenS : tm.ejectionStartS;
    const close = rv ? tm.pulmonaryCloseS : tm.ejectionEndS;
    const fill = rv ? tm.tricuspidOpenS : tm.mitralOpenS;
    const ridge = (i: number, sign: number) => {
      let speed = 0, level = 0.16;
      for (let b = 0; b < N; b++) {
        const v = r.velocity(b) * sign;
        if (v > 0.01 && r.gray(i, b) > level && r.data[i * N + b]! > 0.32) {
          speed = v * 100;
          level = r.gray(i, b);
        }
      }
      return speed;
    };
    const peak = (start: number, end: number, sign: number) =>
      Math.max(...r.during(start, end).map(i => ridge(i, sign)));
    for (const sign of [1, -1]) {
      const ivct = peak(0, open, sign), ivrt = peak(close, fill, sign);
      assert.ok(ivct > 1.45 && ivrt > 1.45, JSON.stringify({ id, site, sign, ivct, ivrt }));
    }
    if (id === normal) {
      const rest = r.during(tm.eEndS + 0.01, tm.aStartS - 0.01);
      const wire = r.band(rest, -0.016, -0.008);
      assert.ok(rest.length > 10 && wire <= 0.02, JSON.stringify({ site, wire }));
    }
    const dome = r.during(open + 0.12 * (close - open), close - 0.16 * (close - open));
    let dark = 0;
    for (const i of dome) {
      dark = ridge(i, 1) ? 0 : dark + 1;
      assert.ok(dark < 3, JSON.stringify({ id, site, phase: r.time(i) / r.rrS }));
    }
    // In the acquired, moving modal band, a sustained dark patch would
    // be visible even when the modal bin itself still has a bright peak.
    for (let b = 0; b < N; b++) {
      let run = 0;
      for (const i of r.columns) {
        const core = Math.abs(r.velocity(b)) > 0.02 && r.data[i * N + b]! > 0.55;
        run = core && r.gray(i, b) < 0.23 ? run + 1 : 0;
        assert.ok(run < 10, JSON.stringify({ id, site, i, b }));
      }
    }
    if (!rv) continue;
    const s = peak(open, close, 1), e = peak(fill, tm.aStartS, -1), a = peak(tm.aStartS, tm.aEndS, -1);
    t.diagnostic(JSON.stringify({ id, s, e, a }));
    if (id === normal) assert.ok(s > 11.5 && s < 14.5 && e >= 11 && e <= 16.5 && a > 8 && a < 13);
    else assert.ok(s > 6 && s < 8.5);
    // Integrate the actual myocardial and isovolumic rates between
    // successive valve events, not a normalized screen envelope.
    const tapse = loadCaseById(id).physiology.tapseCm;
    for (const [start, end] of [[0, open], [open, close], [close, fill], [fill, r.rrS]] as const) {
      const state = (time: number) => annularKinematics(r.tables, time / r.rrS);
      const displacement = (time: number) => tapse * state(time).rv.position + state(time).rvIso.position;
      const dt = (end - start) / 512;
      let integral = 0;
      for (let j = 0; j < 512; j++) {
        const x = state(start + (j + 0.5) * dt);
        integral += (x.rv.rate * tapse + x.rvIso.rate) * dt;
      }
      assert.ok(Math.abs(integral - displacement(end) + displacement(start)) < 0.002);
    }
  }
});

test('35E · wrap-safe 2.5% spectral wipe and clear scale behind CW labels', () => {
  for (const width of [540, 868, 1440]) {
    const pixels = new Uint8ClampedArray(width * 4).fill(255);
    shadeCwScale(pixels, width, 0, 1);
    assert.equal(pixels[(width - 73) * 4], 255);
    assert.ok(pixels[(width - 12) * 4]! < 30);
    pixels.fill(255);
    const head = width - 4;
    drawSweepMarker(pixels, width, 0, 1, head);
    let wiped = 0;
    while (wiped < width && pixels[((head + wiped + 1) % width) * 4] === 0) wiped++;
    assert.ok(wiped / width >= 0.022 && wiped / width <= 0.03);
    assert.equal(pixels[(head - 1) * 4], 255);
  }
});

test('35F · 1440 px live strip p95 including raster, excluding independent 2D formation', t => {
  for (const [id, target, view] of [[ph, 'rvot-pw', 'psax-av'], [as, 'av-cw', 'a5c'],
    [normal, 'septal', 'a4c']] as const) {
    const core = new SimulatorCore(loadCaseById(id), baseInput());
    try {
      setup(core, id, target, view, 1440);
      const samples: number[] = [];
      for (let i = 0; i < 80; i++) {
        const perf = core.step(1 / 60)?.dopplerPerf;
        if (i < 20) continue;
        assert.ok(perf && perf.columns >= 11);
        samples.push(perf.spectralTotalMs);
      }
      const p95 = samples.sort((a, b) => a - b)[Math.ceil(0.95 * samples.length) - 1]!;
      t.diagnostic(target + ' p95 ' + p95 + ' ms');
      assert.ok(p95 < 15, 'spectral pipeline exceeded 15 ms');
    } finally {
      core.dispose();
    }
  }
});
