import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { Tissue } from '@/simulator/anatomy/tissue';
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { ELEMENT_WIDTH_MM, elementPhaseK, steeringGain } from './acoustics';
import { buildPsfKernels, filterComplex, formEnvelope } from './psf';

const db = (a: number): number => 20 * Math.log10(a);

test('element directivity: full on the axis, symmetric, falling to the sector edges, steeper in harmonic', () => {
  const kF = elementPhaseK(2.5);
  const kH = elementPhaseK(5);
  assert.equal(steeringGain(0, kF, kF), 1);
  let prev = 1;
  for (let deg = 5; deg <= 45; deg += 5) {
    const s = Math.sin((deg * Math.PI) / 180);
    const g = steeringGain(s, kF, kF);
    assert.ok(g < prev, `monotone at ${deg}°`);
    assert.equal(g, steeringGain(-s, kF, kF));
    assert.ok(steeringGain(s, kF, kH) < g, `harmonic receive narrower at ${deg}°`);
    prev = g;
  }
  const s40 = Math.sin((40 * Math.PI) / 180);
  const fund = db(steeringGain(s40, kF, kF));
  const harm = db(steeringGain(s40, kF, kH));
  assert.ok(fund < -2.5 && fund > -6, `fundamental at 40°: ${fund.toFixed(1)} dB`);
  assert.ok(harm < -4.5 && harm > -9, `harmonic at 40°: ${harm.toFixed(1)} dB`);
  // the central quarter of the sector barely changes: ±10° within 0.5 dB
  assert.ok(db(steeringGain(Math.sin(Math.PI / 18), kF, kH)) > -0.5);
});

test('steered aperture foreshortening: a point across the lines spreads by 1/cos θ with exact unit energy (PSF & noise)', () => {
  const cos40 = Math.cos((40 * Math.PI) / 180);
  const width = (p: number[], mid: number): number => {
    let s = 0,
      w = 0;
    p.forEach((v, li) => {
      s += v * v;
      w += (li - mid) * (li - mid) * v * v;
    });
    return Math.sqrt(w / s);
  };
  const energy = (p: number[]): number => p.reduce((s, v) => s + v * v, 0);

  // High tier resolves the main lobe (>1.3 lines σ) so discrete RMS spread tracks 1/cos θ cleanly
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
  const k = buildPsfKernels(spec, 2.5, true, 0, -40);
  const n = spec.lines * spec.samples;
  const si = Math.round(0.5 * spec.samples);
  const mid = Math.floor(spec.lines / 2);
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  re[mid * spec.samples + si] = 1;
  const run = (cos: number | null): Float32Array => {
    const amp = new Float32Array(n);
    const lineCos = cos === null ? undefined : new Float32Array(spec.lines).fill(cos);
    formEnvelope(
      re.slice(),
      im.slice(),
      spec.lines,
      spec.samples,
      k,
      amp,
      new Float32Array(n),
      new Float32Array(n),
      lineCos,
    );
    return amp;
  };
  const plain = run(null);
  // on the axis (cos θ = 1) the stretched kernel equals the unstretched kernel
  const axial = run(1);
  for (let i = 0; i < n; i++) assert.ok(Math.abs(axial[i]! - plain[i]!) < 1e-6);
  const steep = run(cos40);
  const profile = (a: Float32Array) =>
    Array.from({ length: spec.lines }, (_, li) => a[li * spec.samples + si]!);
  const pPlain = profile(plain),
    pSteep = profile(steep);
  const ratio = width(pSteep, mid) / width(pPlain, mid);
  assert.ok(ratio > 1.2 && ratio < 1.45, `RMS width ratio ${ratio.toFixed(3)} (1/cos 40° = 1.305)`);
  assert.ok(
    Math.abs(energy(pSteep) / energy(pPlain) - 1) < 1e-4,
    `exact unit energy preserved: ratio ${energy(pSteep) / energy(pPlain)}`,
  );

  // Receiver noise filter (filterComplex) obeys the same 1/cos θ foreshortening & unit energy
  const kNoise = buildPsfKernels(spec, 2.5, true, 0, null);
  const nr0 = re.slice(),
    ni0 = im.slice();
  filterComplex(nr0, ni0, spec.lines, spec.samples, kNoise, new Float32Array(n), new Float32Array(n));
  const nr40 = re.slice(),
    ni40 = im.slice();
  filterComplex(
    nr40,
    ni40,
    spec.lines,
    spec.samples,
    kNoise,
    new Float32Array(n),
    new Float32Array(n),
    new Float32Array(spec.lines).fill(cos40),
  );
  const np0 = profile(nr0),
    np40 = profile(nr40);
  const noiseRatio = width(np40, mid) / width(np0, mid);
  assert.ok(
    noiseRatio > 1.2 && noiseRatio < 1.45,
    `noise RMS width ratio ${noiseRatio.toFixed(3)} (1/cos 40° = 1.305)`,
  );
  assert.ok(
    Math.abs(energy(np40) / energy(np0) - 1) < 1e-4,
    `noise unit energy preserved: ratio ${energy(np40) / energy(np0)}`,
  );
});

test('element directivity: the same tissue reads darker on the steep lines of the sector than near its middle', () => {
  const c = loadCaseById('normal-excellent');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('psax-pm'), heart, thorax)), 1);
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const out = allocPolarFrame(spec);
  const scene = {
    heart,
    thorax,
    heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
    physics: scenePhysicsFor(c, DEFAULT_ACQUISITION),
  };
  new ProceduralSliceRenderer().render(scene, beam, spec, 0, out);
  // mean echo amplitude of soft tissue (chest wall, muscle, fat) in the outer tenths of the lines against the middle fifth
  const meanOf = (l0: number, l1: number): number => {
    let s = 0,
      n = 0;
    for (let li = l0; li < l1; li++)
      for (let si = 0; si < spec.samples; si++) {
        const i = li * spec.samples + si;
        const t = out.tissue[i];
        if (t === Tissue.Muscle || t === Tissue.Fat || t === Tissue.Liver) {
          s += out.amplitude[i]!;
          n++;
        }
      }
    return n ? s / n : NaN;
  };
  const L = spec.lines;
  const edge = 0.5 * (meanOf(0, Math.round(0.1 * L)) + meanOf(Math.round(0.9 * L), L));
  const middle = meanOf(Math.round(0.4 * L), Math.round(0.6 * L));
  assert.ok(Number.isFinite(edge) && Number.isFinite(middle));
  assert.ok(edge < 0.85 * middle, `edge ${edge.toFixed(4)} against middle ${middle.toFixed(4)}`);
});

test('high-frequency THI directivity avoids null band and sign inversion at 4.5–5.0 MHz while staying bit-identical at <= 2.5 MHz', () => {
  const rawPhaseK = (freqMHz: number) =>
    (Math.PI * ELEMENT_WIDTH_MM * freqMHz) / (SPEED_OF_SOUND_MPS / 1000);

  // Bit-for-bit preservation for adult cardiac probe fTx <= 2.5 MHz (fundamental & THI 2.5 -> 5.0 MHz)
  for (const fTx of [1.8, 2.0, 2.5]) {
    assert.equal(elementPhaseK(fTx), rawPhaseK(fTx), `1-arg elementPhaseK(${fTx})`);
    assert.equal(elementPhaseK(fTx, fTx), rawPhaseK(fTx), `2-arg Tx elementPhaseK(${fTx}, ${fTx})`);
    assert.equal(
      elementPhaseK(2 * fTx, fTx),
      rawPhaseK(2 * fTx),
      `2-arg THI Rx elementPhaseK(${2 * fTx}, ${fTx})`,
    );
  }
  assert.equal(elementPhaseK(5), rawPhaseK(5), '1-arg elementPhaseK(5) defaults txFrequencyMHz=2.5');

  // 3.5–5.0 MHz THI: strictly positive, smooth monotonic falloff out to ±45° (no sinc=0 null or sign flip)
  for (const fTx of [3.5, 4.0, 4.5, 5.0]) {
    const kTx = elementPhaseK(fTx, fTx);
    const kRx = elementPhaseK(2 * fTx, fTx);
    assert.ok(kRx * Math.sin(Math.PI / 4) < Math.PI * 0.75, `${fTx} MHz THI ur@45° stays well below π`);
    let prev = 1;
    for (let deg = 5; deg <= 45; deg += 5) {
      const s = Math.sin((deg * Math.PI) / 180);
      const g = steeringGain(s, kTx, kRx);
      assert.ok(g > 0.25 && g < prev, `${fTx} MHz THI at ${deg}°: g=${g.toFixed(4)}, prev=${prev.toFixed(4)}`);
      assert.equal(g, steeringGain(-s, kTx, kRx));
      prev = g;
    }
  }

  // Non-negativity guard in steeringGain even for extreme out-of-range kTx/kRx (prevents negative lobes & double-negative)
  const s45 = Math.sin(Math.PI / 4);
  assert.equal(steeringGain(s45, rawPhaseK(5), rawPhaseK(10)), 0, 'negative Rx sinc clamps to 0');
  assert.equal(steeringGain(s45, rawPhaseK(10), rawPhaseK(10)), 0, 'both-negative Tx & Rx sinc clamp to 0');

  // CPU <-> GPU paramLayout packing parity at 5.0 MHz THI
  const c = loadCaseById('normal-excellent');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
  const acq5 = { ...DEFAULT_ACQUISITION, frequencyMHz: 5.0, harmonics: true };
  const spec = polarSpecFor(acq5, 'low');
  const packed = allocPacked();
  packScene(
    {
      heart,
      thorax,
      heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
      physics: scenePhysicsFor(c, acq5),
    },
    beam,
    spec,
    packed,
  );
  assert.equal(packed.data[PARAM_OFFSET['STEER_K_TX']!], Math.fround(elementPhaseK(5.0, 5.0)));
  assert.equal(packed.data[PARAM_OFFSET['STEER_K_RX']!], Math.fround(elementPhaseK(10.0, 5.0)));
});
