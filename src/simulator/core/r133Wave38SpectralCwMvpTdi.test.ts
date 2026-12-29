import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { annularKinematics } from '@/simulator/cardiac-cycle/materialMotion';
import { aWaveShape, eWaveShape } from '@/simulator/cardiac-cycle/timing';
import { SpectralPacketStream } from '@/simulator/doppler/spectral/packetStream';
import { accumulateContinuousWaveSpectrum, accumulatePulsedSpectrum } from '@/simulator/doppler/spectral/pulsedIq';
import { capture, type Strip } from '@/simulator/doppler/spectral/spectralStripFixture';
import { SPECTRAL_BINS as N, spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import type { SimulatorCore } from './simulatorCore';

const normal = 'normal-excellent-window', ph = 'pulmonary-hypertension-rv';
const preserved = 'hfpef-concentric-lvh', reduced = 'hfref-severe-mr';
const ar = 'aortic-regurgitation-severe', mvp = 'mvp-primary-mr';
const as = 'aortic-stenosis-severe', ms = 'mitral-stenosis-severe';
const bins = Array.from({ length: N }, (_, b) => b);
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

function alignment(core: SimulatorCore, t: TestContext, id: string) {
  const frame = core.step(0.01, true);
  const angle = frame?.gate?.flowAngleDeg;
  t.diagnostic(JSON.stringify({ id, angle, score: frame?.view?.score }));
  assert.ok(angle != null && angle <= 20, id + ' beam alignment');
  assert.ok(frame?.view && frame.view.score >= 55, id + ' view recognition');
}

// Reference both brightness bands to each column's own quantitative edge.
// A falling PHT slope or a late crescendo cannot masquerade as shading.
function profile(r: Strip, sign: number, t: TestContext) {
  const frames = r.during(0, r.rrS);
  const peak = r.peak(frames, sign);
  const crest = frames.filter(i => r.edge(i, sign) >= 0.91 * peak);
  assert.ok(crest.length >= 6 && peak > 1.8);
  const band = (a: number, b: number) => mean(crest.map(i => {
    const v = sign * r.edge(i, sign);
    return r.band([i], a * v, b * v);
  }));
  const middle = band(0.25, 0.50), fast = band(0.70, 0.90), rim = band(0.96, 1);
  const ratio = fast / middle;
  t.diagnostic(JSON.stringify({ id: r.id, peak, middle, fast, rim, ratio }));
  assert.ok(ratio < 0.86 && fast > 0.17 && rim > 0.27, r.id);
  return { peak, middle, fast, rim };
}

test('38A · P2 stays coapted, then both velocity and density rise toward late ejection', t => {
  const functional = capture(reduced, 'mitral-cw');
  const r = capture(mvp, 'mitral-cw', 'a4c', { inspect: c => alignment(c, t, mvp) });
  const { mrFlowMlps: q, mrVelocityMps: v } = r.tables;
  const dt = r.rrS / q.length;
  const time = (i: number) => (i + 0.5) * dt;
  const onset = time(q.findIndex(x => x > 0));
  const crest = time(v.indexOf(Math.max(...v)));
  const volume = q.reduce((sum, x) => sum + x * dt, 0);
  const early = q.reduce((sum, x, i) => sum + (time(i) < r.eject(0.5) ? x * dt : 0), 0);
  const visible = (s: Strip) => {
    const first = s.during(0, s.eject(1)).find(i => s.edge(i, -1) > 2);
    assert.ok(first !== undefined);
    return s.time(first) / s.rrS;
  };
  const delays = [visible(functional), visible(r)] as const;
  const windows = [[0.30, 0.42], [0.48, 0.60], [0.72, 0.90]] as const;
  const stages = windows.map(([a, b]) => {
    const frames = r.during(r.eject(a), r.eject(b));
    return { edge: mean(frames.map(i => r.edge(i, -1))), level: r.band(frames, -3, -1.5) };
  });
  t.diagnostic(JSON.stringify({ onset, crest, volume, early, delays, stages }));
  assert.ok(onset >= r.eject(0.22) - dt / 2 && onset <= r.eject(0.32));
  assert.ok(q.every((x, i) => time(i) >= r.eject(0.22) || (x === 0 && v[i] === 0)));
  assert.ok(early < 0.15 * volume && Math.abs(volume - 68.7229) < 0.01);
  assert.ok(crest > r.eject(0.60) && Math.abs(Math.max(...v) - 5) < 0.3);
  // Probe the same RR phases as the moving Color throat, including the
  // first visible slit and the fully developed eccentric jet.
  const recruitment = [0.18, 0.22, 0.24, 0.26, 0.28, 0.34].map(phase => ({
    phase, flow: sampleTable(q, phase), speed: sampleTable(v, phase),
  }));
  t.diagnostic(JSON.stringify({ recruitment }));
  assert.equal(recruitment[0]!.flow, 0);
  for (let i = 1; i < recruitment.length; i++) {
    assert.ok(recruitment[i]!.flow > recruitment[i - 1]!.flow);
    assert.ok(recruitment[i]!.speed > recruitment[i - 1]!.speed);
  }
  assert.ok(recruitment[1]!.speed > 2 && recruitment[3]!.speed > 3.5 && recruitment[5]!.speed > 4.8);
  assert.ok(delays[1] > delays[0] + 0.1 && delays[1] < 0.28);
  assert.ok(stages[0]!.edge < stages[1]!.edge && stages[1]!.edge < stages[2]!.edge);
  assert.ok(stages[2]!.level > 1.25 * stages[0]!.level);
  const late = profile(r, -1, t);
  assert.ok(late.peak > 4.5 && late.peak < 5.4);
  profile(functional, -1, t);
});

test('38B · two measured CW looks preserve mean power, steering decorrelates the grain', t => {
  const s = spectralDefaultsFor('cw');
  const unit = new Float32Array(N).fill(1), zero = new Float32Array(N);
  const stream = new SpectralPacketStream();
  const other = new SpectralPacketStream();
  let sum = 0, squares = 0, cross = 0;
  const count = 256;
  for (let i = 0; i < count; i++) {
    const a = stream.acquireCw(unit, s, 2.5, i / 434, 193, -0.07, zero);
    const b = other.acquireCw(unit, s, 2.5, i / 434, 193, 0.18, zero);
    for (const k of bins) {
      const p = a.measured[k]!;
      sum += p;
      squares += p * p;
      cross += (p - 1) * (b.measured[k]! - 1);
    }
  }
  const average = sum / (count * N), variance = squares / (count * N) - average ** 2;
  const correlation = cross / (count * N * variance);
  t.diagnostic(JSON.stringify({ average, variance, correlation }));
  assert.ok(Math.abs(average - 1) < 0.03 && variance > 0.46 && variance < 0.56);
  assert.ok(Math.abs(correlation) < 0.06);
  const trace = new Float32Array(N), density = new Float32Array(N);
  const exchange = new Float32Array(N);
  accumulateContinuousWaveSpectrum(
    [{ v: -4.5, vPerp: 0.4, weight: 1, dispersion: 0.4, mixingWidthMps: 0.8 }],
    { ...s, wallFilterMps: 0 }, 2.5, 193, 0, trace, 9, density, exchange,
  );
  const mass = (x: Float32Array) => x.reduce((sum, p) => sum + p, 0);
  assert.ok(Math.abs(mass(density) - 1) < 0.005 && Math.abs(mass(exchange)) < 0.001);
  const beat = (time: number) => stream.acquireCw(density, s, 2.5, time, 193, 0, exchange).density.slice();
  const first = beat(0), next = beat(0.83);
  assert.ok(first.some((x, i) => Math.abs(x - next[i]!) > 1e-5));
  assert.ok(first.every(x => x >= 0) && Math.abs(mass(next) - mass(first)) < 0.001);
});

test('38B · graded stenotic jets, AR shoulder and distinct acoustic paths, TR headroom', t => {
  const aortic = capture(as, 'av-cw', 'a5c', { inspect: c => alignment(c, t, as) });
  const { peak } = profile(aortic, -1, t);
  assert.ok(peak > 4.15 && peak < 4.6);
  profile(capture('hocm-sam', 'av-cw', 'a5c'), -1, t);
  profile(capture(ms, 'mitral-cw'), 1, t);
  const paths = ['a5c', 'a3c'].map(view => {
    const r = capture(ar, 'ar-cw', view);
    const q = r.tables.arFlowMlps;
    const rise = (q.indexOf(Math.max(...q)) + 0.5) * r.rrS / q.length - r.eject(1);
    t.diagnostic(JSON.stringify({ view, rise, pht: r.pht }));
    assert.ok(rise >= 0.035 && rise <= 0.055 && r.pht >= 185 && r.pht <= 210);
    const onset = q[Math.floor((r.eject(1) + 0.015) * q.length / r.rrS)]! / Math.max(...q);
    assert.ok(onset > 0.25 && onset < 0.70);
    return profile(r, 1, t);
  });
  assert.ok(Math.abs(paths[0]!.fast - paths[1]!.fast) > 0.01);
  const tr = ['a4c', 'rv-focused'].map(view => {
    const r = capture(ph, 'tr-cw', view);
    const { peak, middle } = profile(r, -1, t);
    const fraction = peak / -r.vMin;
    assert.ok(fraction >= 0.75 && fraction <= 0.85 && peak > 3.5);
    return middle;
  });
  assert.ok(Math.abs(tr[0]! - tr[1]!) > 0.015);
});

test('38C · subaortic diastasis and pulmonary clicks stay quiet on the opposite channel', t => {
  for (const offsetCm of [0, -0.4]) {
    const r = capture(normal, 'lvot-pw-intercostal', 'a5c', { offsetCm });
    const diastole = r.during(r.tm.mitralOpenS + 0.01, r.rrS - 0.01);
    const edge = r.peak(diastole, -1), level = r.band(diastole, -0.44, -0.10);
    t.diagnostic(JSON.stringify({ offsetCm, edge, level }));
    assert.ok(edge < 0.1 && level < 0.005);
    assert.ok(r.peak(r.during(r.eject(0), r.eject(1)), -1) > 1);
    const border = Math.max(...r.columns.map(i => Math.max(...bins.slice(0, 8).map(b => r.gray(i, b)))));
    assert.ok(border < 0.12, 'LVOT valve transients must clear the top of the shifted scale');
    for (const i of diastole) for (const b of bins) {
      if (r.velocity(b) < -0.10 && r.velocity(b) > -0.45) assert.ok(r.gray(i, b) < 0.35);
    }
  }
  for (const [id, target] of [[normal, 'rvot-pw'], [ph, 'rvot-pw'], [ph, 'pa-valve']] as const) {
    const r = capture(id, target, 'psax-av', { inspect: core => {
      if (id !== normal) return;
      const result = core.request({ kind: 'autoMeasureStrip', target: 'rvot-at' });
      assert.ok(result?.kind === 'autoMeasureStrip' && result.result.ok && result.result.target === 'rvot-at');
      const { peakVelocityMps, atMs, vtiCm } = result.result;
      t.diagnostic(JSON.stringify({ peakVelocityMps, atMs, vtiCm }));
      assert.ok(Math.abs(peakVelocityMps) >= 0.8 && Math.abs(peakVelocityMps) <= 1);
      // Sample the narrower subvalvular RVOT. The former 19–22 cm
      // interval described the slower, expanded distal trunk.
      assert.ok(atMs >= 120 && atMs <= 145 && vtiCm > 21 && vtiCm < 24);
      alignment(core, t, normal);
    } });
    const clicks = r.columns.filter(i => r.clickWeights[i]! > 0.01);
    const peak = (sign: number) => Math.max(...clicks.map(i =>
      Math.max(...bins.filter(b => sign * r.velocity(b) > 0).map(b => r.gray(i, b)))));
    t.diagnostic(JSON.stringify({ id, target, forward: peak(-1), reverse: peak(1) }));
    assert.ok(peak(1) < 0.10 && peak(-1) > 0.50);
  }
});

test('38C · E and A have a stationary summit and retain peak, DT and integrated velocity', () => {
  for (const id of [normal, preserved, reduced, ms]) {
    const { timings: tm } = buildCaseModels(loadCaseById(id), REST_PATIENT).tables;
    const { eAccelS: a, eDecelS: d } = tm;
    const e = (s: number) => eWaveShape(s, a, d);
    const h = 1e-6;
    for (const [fn, x] of [[e, a], [aWaveShape, 0.5]] as const) {
      assert.equal(fn(x), 1);
      assert.ok(Math.abs(fn(x - h) - 2 + fn(x + h)) / h < 0.002);
    }
    assert.equal(e(a + d), 0);
    assert.ok(e(a + 0.01) > (1 - 0.01 / d) ** 1.06);
    const n = 4096;
    const area = mean(Array.from({ length: n }, (_, i) => e(a + (i + 0.5) * d / n)));
    assert.ok(Math.abs(area - 1 / 2.06) < 1e-6);
  }
});

test('38D · the tissue cutoff is half power and varying shear conserves the return', t => {
  const sample = { v: 0.05, weight: 1, dispersion: 0 };
  const measure = (wallFilterMps: number, shear = 0, time = 0) => {
    const s = { ...spectralDefaultsFor('tdi'), wallFilterMps };
    const column = new Float32Array(N);
    accumulatePulsedSpectrum([sample], s, 2.5, 827, time, column, 9, 9, true, shear);
    const power = column.reduce((sum, p) => sum + p, 0);
    const variance = column.reduce((sum, p, b) => {
      const dv = s.scaleMps * (1 - 2 * (b + 0.5) / N) - sample.v;
      return sum + p * dv * dv;
    }, 0) / power;
    return { power, width: Math.sqrt(variance) };
  };
  const rigid = measure(0), ratio = measure(sample.v).power / rigid.power;
  const first = measure(0, 0.014), next = measure(0, 0.014, 0.83);
  t.diagnostic(JSON.stringify({ ratio, rigid, first, next }));
  // The finite Blackman lobe samples both sides of the half-power point.
  assert.ok(Math.abs(ratio - 0.5) < 0.05);
  for (const r of [first, next]) {
    assert.ok(Math.abs(r.power / rigid.power - 1) < 1e-5 && r.width > 1.5 * rigid.width);
  }
  assert.ok(Math.abs(first.width - next.width) > 0.00001);
});

test('38D · isovolumic reversals cross the clutter notch and slow myocardial bands retain headroom', t => {
  for (const [id, site] of [[normal, 'septal'], [normal, 'lateral'], [preserved, 'septal'],
    [reduced, 'septal'], [normal, 'rv'], [ph, 'rv']] as const) {
    const rv = site === 'rv';
    const r = capture(id, site, rv ? 'rv-focused' : 'a4c');
    const { tm } = r;
    const ivct = r.during(rv ? tm.tvcS : tm.mvcS, rv ? tm.pulmonaryOpenS : tm.ejectionStartS);
    const ivrt = r.during(rv ? tm.pulmonaryCloseS : tm.ejectionEndS, rv ? tm.tricuspidOpenS : tm.mitralOpenS);
    const blank = [ivct, ivrt].map(frames => {
      let run = 0, longest = 0;
      for (const i of frames) {
        run = bins.some(b => r.gray(i, b) > 0.15) ? 0 : run + 1;
        longest = Math.max(longest, run);
      }
      for (const sign of [1, -1]) {
        const near = bins.filter(b => sign * r.velocity(b) > 0 && sign * r.velocity(b) < 4 * r.dv);
        assert.ok(frames.some(i => near.some(b => r.gray(i, b) > 0.15)), id + ' detached transient');
      }
      return longest;
    });
    let lit = 0, white = 0, max = 0;
    for (const i of r.columns) for (const b of bins) {
      const gray = r.gray(i, b);
      if (gray > 0.15) lit++;
      if (Math.round(255 * gray) === 255) white++;
      max = Math.max(max, gray);
    }
    t.diagnostic(JSON.stringify({ id, site, blank, lit, white, max }));
    assert.ok(blank[0]! <= 5 && blank[1]! <= 3 && white / lit < 0.005 && max < 0.97);
    if (id !== preserved) continue;
    const recoil = (time: number) => -annularKinematics(r.tables, time / r.rrS).lv.rate;
    const crest = tm.mitralOpenS + tm.eAccelS;
    assert.ok(recoil(crest + 0.04) < 0.92 * recoil(crest));
    for (const sign of [1, -1]) {
      for (let i = 1; i <= 60; i++)
        assert.ok(recoil(crest + sign * i / 1000) < recoil(crest + sign * (i - 1) / 1000));
    }
  }
});

test('38D · integrated myocardial velocity closes against the actual MAPSE trajectory', t => {
  let worst = 0;
  for (const { id } of listCases()) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const { rrS, timings: tm } = tables;
    for (const [from, to] of [[0, tm.ejectionEndS], [tm.ejectionEndS, rrS]] as const) {
      const dt = (to - from) / 1024;
      const lv = (s: number) => annularKinematics(tables, s / rrS).lv;
      let integral = 0;
      for (let i = 0; i < 1024; i++) integral += lv(from + (i + 0.5) * dt).rate * dt;
      const error = Math.abs(integral - lv(to).position + lv(from).position) * heart.physiology.mapseCm;
      worst = Math.max(worst, error);
      assert.ok(error < 0.0003, JSON.stringify({ id, error }));
    }
  }
  t.diagnostic('Maximum MAPSE residual ' + worst + ' cm');
});
