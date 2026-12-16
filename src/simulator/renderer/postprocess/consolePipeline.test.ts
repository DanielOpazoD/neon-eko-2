import test from 'node:test';
import assert from 'node:assert/strict';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type AcquisitionSettings } from '../types';
import { ELEVATION_FOCUS_CM, HARMONIC_ATTEN_FACTOR, elevationFocusRatio, focusingGain, lateralFocusRatio } from '../acoustic/acoustics';
import { GlPresentUploads } from '../gpu/glPresentUploads';
import {
  applyConsole,
  consoleCompensation,
  createConsoleState,
  CLINICAL_GREY_CURVE,
  DEFAULT_COMPENSATION_CAP_DB,
  DEPTH_COMPENSATION_DB_PER_CM_MHZ,
  DR_PIVOT_DB,
  dynamicRangeOffsetDb,
  frozenGreyRemap,
  isCardiacInteriorStructure,
  LOG_KNEE_SPAN,
  LOG_KNEE_START,
  MIRROR_MAX_RANGE_CM,
  mirrorEchoWeight,
  NO_ARTIFACTS,
  persistenceOverTime,
  REF_DB,
  remapGrey,
  softKneeCompress,
  tgcAtDepth,
  vividGrayCurve,
} from './consolePipeline';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { hash3 } from '@/core/random';

function makeFrame(lines = 24, samples = 48, fillAmp = 0.02) {
  const frame = allocPolarFrame({
    lines,
    samples,
    sectorRad: Math.PI / 2,
    depthCm: 16,
    focusCm: 8,
    elevationSamples: 1,
  });
  frame.amplitude.fill(fillAmp);
  return frame;
}

function meanU8(buf: Uint8ClampedArray): number {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i]!;
  return sum / buf.length;
}

/** 8 lines of a smooth exponential ramp along depth, from weak blood (si 0) to bright pericardium (si 63). */
function rampFrame() {
  const frame = makeFrame(8, 64, 0);
  for (let li = 0; li < frame.spec.lines; li++) {
    for (let si = 0; si < frame.spec.samples; si++) {
      frame.amplitude[li * frame.spec.samples + si] = 1e-4 * Math.pow(10, (si / 63) * 3.5);
    }
  }
  return frame;
}

test('persistenceOverTime is time-invariant across frame rate drops and clamps short intervals', () => {
  const p = 0.5;
  const dt = 1 / 30;
  // Two frames at nominal interval equal one frame after 2x interval: p^2 === persistenceOverTime(p, 2*dt, dt)
  const w1 = persistenceOverTime(p, dt, dt);
  const w2 = persistenceOverTime(p, 2 * dt, dt);
  assert.ok(Math.abs(w1 - p) < 1e-12);
  assert.ok(Math.abs(w2 - p * p) < 1e-12);

  // Quarter-interval floor prevents near-zero elapsed times from freezing persistence at 1.0
  assert.ok(Math.abs(persistenceOverTime(p, 0, dt) - Math.pow(p, 0.25)) < 1e-12);
  assert.equal(persistenceOverTime(0, dt, dt), 0);
  assert.equal(persistenceOverTime(p, dt, 0), 0);
});

test('tgcAtDepth interpolates linearly across depth bands and consoleCompensation rises with depth & gain', () => {
  const s: AcquisitionSettings = {
    ...DEFAULT_ACQUISITION,
    depthCm: 14,
    tgcDb: [-6, -4, -2, 0, 2, 4, 6, 8],
  };
  assert.ok(Math.abs(tgcAtDepth(s, 0) - -6) < 1e-9);
  assert.ok(Math.abs(tgcAtDepth(s, 14) - 8) < 1e-9);
  assert.ok(Math.abs(tgcAtDepth(s, 7) - 1) < 1e-9);

  const spec = makeFrame().spec;
  const compBase = new Float64Array(spec.samples);
  const compBoost = new Float64Array(spec.samples);
  consoleCompensation({ ...DEFAULT_ACQUISITION, gainDb: 0 }, spec, compBase);
  consoleCompensation({ ...DEFAULT_ACQUISITION, gainDb: 6 }, spec, compBoost);

  // Depth compensation increases monotonically into the far field
  assert.ok(compBase[spec.samples - 1]! > compBase[0]!);
  // +6 dB gain scales linear compensation by 10^(6/20) ≈ 1.99526 at every depth
  const expectedRatio = Math.pow(10, 6 / 20);
  for (let i = 0; i < spec.samples; i++) {
    assert.ok(Math.abs(compBoost[i]! / compBase[i]! - expectedRatio) < 1e-6);
  }
});

test('applyConsole is deterministic per (frameIndex, seed) and monotonic in gain and TGC', () => {
  const frame = makeFrame(24, 48, 0.015);
  const n = frame.spec.lines * frame.spec.samples;
  const outA = new Uint8ClampedArray(n);
  const outB = new Uint8ClampedArray(n);
  const settings: AcquisitionSettings = { ...DEFAULT_ACQUISITION, persistence: 0, sri: 0 };

  const stA = createConsoleState(42);
  const stB = createConsoleState(42);
  applyConsole(frame, settings, stA, outA);
  applyConsole(frame, settings, stB, outB);
  assert.deepEqual(outA, outB, 'identical (frameIndex, seed) must yield bit-identical pixels');
  assert.equal(stA.frameIndex, 1);

  // Higher overall gain must brighten the image
  const outBright = new Uint8ClampedArray(n);
  applyConsole(frame, { ...settings, gainDb: settings.gainDb + 12 }, createConsoleState(42), outBright);
  assert.ok(meanU8(outBright) > meanU8(outA) + 10, 'higher gain must increase mean brightness');

  // Boosting far-field TGC must brighten deep samples without brightening near samples
  const tgcBaseSettings: AcquisitionSettings = { ...settings, gainDb: -18 };
  const outBaseFar = new Uint8ClampedArray(n);
  const outFarTgc = new Uint8ClampedArray(n);
  applyConsole(frame, tgcBaseSettings, createConsoleState(42), outBaseFar);
  applyConsole(
    frame,
    { ...tgcBaseSettings, tgcDb: [0, 0, 0, 0, 0, 0, 12, 12] },
    createConsoleState(42),
    outFarTgc,
  );
  const nearIdx = 2;
  const farIdx = frame.spec.samples - 2;
  assert.equal(outFarTgc[nearIdx], outBaseFar[nearIdx]);
  assert.ok(outFarTgc[farIdx]! > outBaseFar[farIdx]!);
});

test('applyConsole dynamic range and gray maps behave monotonically across amplitude ramp', () => {
  const frame = rampFrame();
  const n = frame.spec.lines * frame.spec.samples;
  const base: AcquisitionSettings = {
    ...DEFAULT_ACQUISITION,
    persistence: 0,
    edgeEnhance: 0,
    sri: 0,
    tgcDb: [0, 0, 0, 0, 0, 0, 0, 0],
  };

  // Every gray map produces higher brightness on strong reflectors than on weak echoes
  for (const grayMap of ['linear', 's-curve', 'high-contrast', 'clinical', 'vivid'] as const) {
    const out = new Uint8ClampedArray(n);
    applyConsole(frame, { ...base, grayMap }, createConsoleState(7), out);
    const lowMean =
      (out[2]! + out[64 + 2]! + out[128 + 2]! + out[192 + 2]!) / 4;
    const highMean =
      (out[60]! + out[64 + 60]! + out[128 + 60]! + out[192 + 60]!) / 4;
    assert.ok(highMean > lowMean + 50, `${grayMap} must map strong echoes much brighter than weak echoes`);
  }

  // Vivid HD curve is strictly monotonic on [0, 1] with deeper blood-pool toe & stronger myocardial lift than clinical
  assert.equal(vividGrayCurve(0), 0);
  assert.equal(vividGrayCurve(1), 1);
  let prevV = -1;
  for (let i = 0; i <= 100; i++) {
    const v = vividGrayCurve(i / 100);
    assert.ok(v > prevV, `vividGrayCurve must be strictly increasing at step ${i}`);
    prevV = v;
  }
  const clinicalAt = (y: number) => (Math.pow(1 + CLINICAL_GREY_CURVE, y) - 1) / CLINICAL_GREY_CURVE;
  assert.ok(vividGrayCurve(0.25) < clinicalAt(0.25), 'vivid must deepen cavity blood-pool blacks');
  assert.ok(vividGrayCurve(0.65) > clinicalAt(0.65), 'vivid must boost mid-high myocardial contrast');

  // Narrower dynamic range (higher contrast) suppresses low-amplitude echoes more than wide DR
  const outNarrow = new Uint8ClampedArray(n);
  const outWide = new Uint8ClampedArray(n);
  applyConsole(frame, { ...base, dynamicRangeDb: 40, grayMap: 'linear' }, createConsoleState(7), outNarrow);
  applyConsole(frame, { ...base, dynamicRangeDb: 80, grayMap: 'linear' }, createConsoleState(7), outWide);
  const weakAvgNarrow = (outNarrow[8]! + outNarrow[64 + 8]!) / 2;
  const weakAvgWide = (outWide[8]! + outWide[64 + 8]!) / 2;
  assert.ok(weakAvgWide > weakAvgNarrow, 'wider dynamic range must preserve more low-level echoes');
});

test('softKneeCompress is C1-continuous, exact identity below knee, and preserves highlight gradation above REF_DB', () => {
  assert.equal(softKneeCompress(-0.2), 0);
  assert.equal(softKneeCompress(0), 0);
  for (const y of [0.1, 0.45, 0.72, LOG_KNEE_START]) {
    assert.ok(Math.abs(softKneeCompress(y) - y) < 1e-12, `identity broken at y=${y}`);
  }
  // C1 slope continuity across LOG_KNEE_START
  const eps = 1e-5;
  const slopeLeft = (softKneeCompress(LOG_KNEE_START) - softKneeCompress(LOG_KNEE_START - eps)) / eps;
  const slopeRight = (softKneeCompress(LOG_KNEE_START + eps) - softKneeCompress(LOG_KNEE_START)) / eps;
  assert.ok(Math.abs(slopeLeft - 1) < 1e-4 && Math.abs(slopeRight - 1) < 1e-3);

  // Strictly monotonic across shoulder up to full saturation at LOG_KNEE_START + LOG_KNEE_SPAN
  let prev = softKneeCompress(LOG_KNEE_START);
  for (let i = 1; i <= 24; i++) {
    const y = LOG_KNEE_START + (LOG_KNEE_SPAN * i) / 24;
    const cur = softKneeCompress(y);
    assert.ok(cur > prev, `not strictly monotonic at y=${y}: ${cur} <= ${prev}`);
    prev = cur;
  }
  assert.equal(softKneeCompress(LOG_KNEE_START + LOG_KNEE_SPAN + 0.1), 1);

  // Highlight reflectors above old 1.0 clip retain internal contrast instead of flat-clipping to 255
  assert.ok(softKneeCompress(1.0) > 0.92 && softKneeCompress(1.0) < 0.97);
  assert.ok(softKneeCompress(1.16) > softKneeCompress(1.0) + 0.03);
});

test('the dynamic range pivots on mid grey: a lower DR darkens weak echoes and brightens strong ones', () => {
  // y = (dB + offset) / DR = 0.5 + (dB − DR_PIVOT_DB) / DR. At the calibrated 70 dB the offset is exactly 70, so the
  // log compression is the earlier (dB + 70) / 70 bit for bit
  assert.equal(dynamicRangeOffsetDb(70), 70);
  for (const dr of [30, 40, 54, 66, 74, 90]) {
    assert.ok(Math.abs((DR_PIVOT_DB + dynamicRangeOffsetDb(dr)) / dr - 0.5) < 1e-12, `pivot at DR ${dr}`);
  }

  // an echo at the pivot keeps its grey from DR 30 to 90 (a shallow frame keeps the receiver noise ~20 dB under it)
  const frame = allocPolarFrame({
    lines: 24,
    samples: 48,
    sectorRad: Math.PI / 2,
    depthCm: 4,
    focusCm: 9,
    elevationSamples: 1,
  });
  const flat: AcquisitionSettings = { ...DEFAULT_ACQUISITION, persistence: 0, edgeEnhance: 0, sri: 0 };
  const comp = new Float64Array(frame.spec.samples);
  consoleCompensation(flat, frame.spec, comp);
  const pivotAmp = Math.pow(10, (REF_DB + DR_PIVOT_DB) / 20);
  for (let li = 0; li < frame.spec.lines; li++)
    for (let si = 0; si < frame.spec.samples; si++)
      frame.amplitude[li * frame.spec.samples + si] = pivotAmp / comp[si]!;
  const greyAt = (dynamicRangeDb: number) => {
    const out = new Uint8ClampedArray(frame.spec.lines * frame.spec.samples);
    applyConsole(frame, { ...flat, dynamicRangeDb }, createConsoleState(9), out);
    return meanU8(out);
  };
  const g70 = greyAt(70);
  const midGrey = ((Math.sqrt(1 + CLINICAL_GREY_CURVE) - 1) / CLINICAL_GREY_CURVE) * 255;
  assert.ok(Math.abs(g70 - midGrey) < 4, `pivot echo ${g70.toFixed(1)} vs mid grey ${midGrey.toFixed(1)}`);
  for (const dr of [30, 40, 50, 60, 80, 90]) {
    const g = greyAt(dr);
    assert.ok(Math.abs(g - g70) <= 1, `DR ${dr}: pivot grey ${g.toFixed(2)} vs ${g70.toFixed(2)} at 70 dB`);
  }

  // on the amplitude ramp, from DR 80 to 40 the echoes below the pivot darken and those above it brighten
  const ramp = rampFrame();
  const n = ramp.spec.lines * ramp.spec.samples;
  const linear: AcquisitionSettings = { ...flat, grayMap: 'linear', tgcDb: [0, 0, 0, 0, 0, 0, 0, 0] };
  const run = (dynamicRangeDb: number) => {
    const out = new Uint8ClampedArray(n);
    applyConsole(ramp, { ...linear, dynamicRangeDb }, createConsoleState(7), out);
    return out;
  };
  const at70 = run(70);
  const at40 = run(40);
  const at80 = run(80);
  const mean = (out: Uint8ClampedArray, lo: number, hi: number) => {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < n; i++) {
      const y = at70[i]! / 255;
      if (y > lo && y < hi) {
        sum += out[i]!;
        count++;
      }
    }
    assert.ok(count >= 16, `ramp samples in (${lo}, ${hi}): ${count}`);
    return sum / count;
  };
  assert.ok(mean(at40, 0.1, 0.4) < mean(at80, 0.1, 0.4) - 20, 'weak echoes darker at DR 40 than at 80');
  assert.ok(mean(at40, 0.6, 0.95) > mean(at80, 0.6, 0.95) + 20, 'strong echoes brighter at DR 40 than at 80');
});

test('the default depth compensation stops at the bottom of the calibrated default image; TGC and gain stack on top', () => {
  const flatTgc = [0, 0, 0, 0, 0, 0, 0, 0];
  // the ceiling is the default curve at the bottom of the default image: 16 cm, 2.5 MHz, focus 9 cm, about 37 dB
  assert.equal(DEFAULT_ACQUISITION.depthCm, 16);
  // each direction beyond a fixed focus, whatever the transmit focus: lateral beyond the default 9 cm, elevation
  // beyond the lens's
  const consoleFocusCm = DEFAULT_ACQUISITION.focusCm;
  const defaultCurveDb = (s: AcquisitionSettings, r: number) =>
    (s.depthCompensationDbPerCmMHz ?? DEPTH_COMPENSATION_DB_PER_CM_MHZ) * s.frequencyMHz * r +
    -20 *
      Math.log10(
        Math.sqrt(
          lateralFocusRatio(Math.max(r, consoleFocusCm), consoleFocusCm) *
            elevationFocusRatio(Math.max(r, ELEVATION_FOCUS_CM)),
        ),
      );
  assert.equal(DEFAULT_COMPENSATION_CAP_DB, defaultCurveDb(DEFAULT_ACQUISITION, DEFAULT_ACQUISITION.depthCm));
  assert.ok(Math.abs(DEFAULT_COMPENSATION_CAP_DB - 37) < 0.2, `ceiling ${DEFAULT_COMPENSATION_CAP_DB} dB`);

  // the default image's compensation is the uncapped curve bit for bit, at every render tier
  for (const tier of ['low', 'medium', 'high'] as const) {
    const spec = polarSpecFor(DEFAULT_ACQUISITION, tier);
    const out = new Float64Array(spec.samples);
    consoleCompensation(DEFAULT_ACQUISITION, spec, out);
    const gainLin = Math.pow(10, DEFAULT_ACQUISITION.gainDb / 20);
    for (let si = 0; si < spec.samples; si++) {
      const r = (si + 0.5) * (spec.depthCm / spec.samples);
      const db = defaultCurveDb(DEFAULT_ACQUISITION, r) + tgcAtDepth(DEFAULT_ACQUISITION, r);
      assert.equal(out[si], Math.pow(10, Math.min(db, 60) / 20) * gainLin, `${tier} sample ${si}`);
    }
  }

  // higher frequency or larger depth reach the ceiling and stay there (60 dB at 5 MHz before)
  const deepestDb = (patch: Partial<AcquisitionSettings>) => {
    const s: AcquisitionSettings = { ...DEFAULT_ACQUISITION, gainDb: 0, tgcDb: flatTgc, ...patch };
    const spec = polarSpecFor(s, 'low');
    const out = new Float64Array(spec.samples);
    consoleCompensation(s, spec, out);
    let max = 0;
    for (let si = 0; si < spec.samples; si++) max = Math.max(max, 20 * Math.log10(out[si]!));
    return { max, last: 20 * Math.log10(out[spec.samples - 1]!) };
  };
  for (const patch of [{ frequencyMHz: 5 }, { depthCm: 24 }]) {
    const { max, last } = deepestDb(patch);
    assert.ok(max <= DEFAULT_COMPENSATION_CAP_DB + 1e-9, `${JSON.stringify(patch)}: ${max} dB`);
    assert.ok(Math.abs(last - DEFAULT_COMPENSATION_CAP_DB) < 1e-9, `${JSON.stringify(patch)}: bottom ${last} dB`);
  }
  // the user's TGC adds on top of the ceiling, up to the 60 dB total
  const tgc12 = deepestDb({ frequencyMHz: 5, tgcDb: [0, 0, 0, 0, 0, 0, 12, 12] }).last;
  assert.ok(Math.abs(tgc12 - (DEFAULT_COMPENSATION_CAP_DB + 12)) < 1e-9, `TGC +12: ${tgc12} dB`);
  const tgc30 = deepestDb({ frequencyMHz: 5, tgcDb: [0, 0, 0, 0, 0, 0, 30, 30] }).last;
  assert.ok(Math.abs(tgc30 - 60) < 1e-9, `TGC +30 stops at 60 dB: ${tgc30}`);
  // and the overall gain multiplies after both
  const gain6 = deepestDb({ frequencyMHz: 5, gainDb: 6 }).last;
  assert.ok(Math.abs(gain6 - (DEFAULT_COMPENSATION_CAP_DB + 6)) < 1e-9, `gain +6: ${gain6} dB`);
});

test('the default compensation does not follow the transmit focus: the focal zone is the brightest band', () => {
  const flatTgc = [0, 0, 0, 0, 0, 0, 0, 0];
  const compDb = (focusCm: number) => {
    const s: AcquisitionSettings = { ...DEFAULT_ACQUISITION, gainDb: 0, tgcDb: flatTgc, focusCm };
    const spec = polarSpecFor(s, 'low');
    const out = new Float64Array(spec.samples);
    consoleCompensation(s, spec, out);
    return [...out].map((v, si) => ({ r: (si + 0.5) * (spec.depthCm / spec.samples), db: 20 * Math.log10(v) }));
  };
  const at9 = compDb(9);
  const at4 = compDb(4);
  const at14 = compDb(14);
  for (let si = 0; si < at9.length; si++) {
    const { r, db } = at9[si]!;
    // the console's curve is the same table whatever the focus (+3.1 dB in front of focus 4 or 14 before the lens
    // was read at 9 cm; up to +7 dB beyond focus 4, which cancelled the beam's spreading, before the lateral term was)
    assert.equal(at4[si]!.db, db, `focus 4 at ${r.toFixed(2)} cm`);
    assert.equal(at14[si]!.db, db, `focus 14 at ${r.toFixed(2)} cm`);
    // on axis, the renderer's beam sensitivity times the console's gain: a shallow focus must not brighten the field
    // beyond it, a deep focus brightens its own zone and does not brighten the near field
    const net = (focusCm: number) => 20 * Math.log10(focusingGain(r, focusCm)) + db;
    if (r >= 6) assert.ok(net(4) < net(9), `focus 4 at ${r.toFixed(2)} cm: ${net(4)} vs ${net(9)} dB`);
    if (r >= 12) assert.ok(net(14) > net(9), `focus 14 at ${r.toFixed(2)} cm: ${net(14)} vs ${net(9)} dB`);
    if (r <= 6) assert.ok(net(14) <= net(9) + 1e-9, `focus 14 at ${r.toFixed(2)} cm: ${net(14)} vs ${net(9)} dB`);
  }
});

test('pericardial and diaphragm-lung mirror echoes reflect smoothly behind specular interfaces without touching cardiac interior', () => {
  // Pure transfer weight properties
  assert.equal(mirrorEchoWeight(0, 0.9, 0.5, 1, 0, 1), 0);
  assert.equal(mirrorEchoWeight(MIRROR_MAX_RANGE_CM, 0.9, 0.5, 1, 0, 1), 0);
  assert.equal(mirrorEchoWeight(1.5, 0.1, 0.5, 1, 0, 1), 0, 'weak non-specular boundary produces zero mirror');
  const wAirFund = mirrorEchoWeight(1.5, 0.9, 0.5, 1, 0, 0);
  const wAirThi = mirrorEchoWeight(1.5, 0.9, 0.5, 1, 0, 1);
  const wPeriThi = mirrorEchoWeight(1.5, 0.9, 0.5, 0, 0, 1);
  const wPeriBoost = mirrorEchoWeight(1.5, 0.9, 0.5, 0, 0.6, 1);
  assert.ok(wAirThi < wAirFund, 'THI should attenuate multipath mirror echoes');
  assert.ok(wAirThi > wPeriThi, 'air-backed diaphragm/lung mirror should exceed pericardium-fat baseline');
  assert.ok(wPeriBoost > wPeriThi * 3, 'ArtifactLab/case mirror intensity should boost mirror clearly');
  assert.ok(isCardiacInteriorStructure(Structure.LvCavity));
  assert.ok(isCardiacInteriorStructure(Structure.PericardialEffusion));
  assert.ok(!isCardiacInteriorStructure(Structure.PosteriorMediastinum));
  assert.ok(!isCardiacInteriorStructure(Structure.Lung));

  // Synthetic scanline: anterior pericardium at ~5 cm (backed by LV cavity → must NOT mirror into heart),
  // bright proximal structure at ~9 cm, posterior pericardium at ~10 cm (backed by posterior mediastinum → mirrors to ~11 cm)
  const frame = makeFrame(4, 160, 0.002);
  const dr = frame.spec.depthCm / frame.spec.samples; // 0.1 cm/sample
  frame.transmission.fill(0.3);
  for (let li = 0; li < 4; li++) {
    const base = li * 160;
    // Anterior pericardium at si=50 (5.0 cm), cardiac cavity inside (si=51..99)
    frame.tissue[base + 50] = Tissue.Pericardium;
    frame.structure[base + 50] = Structure.Pericardium;
    frame.amplitude[base + 50] = 0.25;
    for (let si = 51; si <= 99; si++) {
      frame.tissue[base + si] = Tissue.Blood;
      frame.structure[base + si] = Structure.LvCavity;
    }
    // Bright proximal reflector at si=90 (9.0 cm)
    frame.amplitude[base + 90] = 0.18;
    // Posterior pericardium at si=100 (10.0 cm), backed by posterior mediastinum (si=101..159)
    frame.tissue[base + 100] = Tissue.Pericardium;
    frame.structure[base + 100] = Structure.Pericardium;
    frame.amplitude[base + 100] = 0.28;
    for (let si = 101; si < 160; si++) {
      frame.tissue[base + si] = Tissue.Fat;
      frame.structure[base + si] = Structure.PosteriorMediastinum;
    }
  }
  const settings: AcquisitionSettings = { ...DEFAULT_ACQUISITION, persistence: 0, edgeEnhance: 0, sri: 0 };
  const outBase = new Uint8ClampedArray(4 * 160);
  const outBoost = new Uint8ClampedArray(4 * 160);
  applyConsole(frame, settings, createConsoleState(11), outBase, NO_ARTIFACTS);
  applyConsole(frame, settings, createConsoleState(11), outBoost, { ...NO_ARTIFACTS, mirror: 0.7 });
  // Mirrored sample at si = 2*100 - 90 = 110 (11.0 cm) must stand clearly above adjacent dark background (si=115)
  assert.ok(outBase[110]! > outBase[115]! + 5, `baseline mirror at 11 cm (${outBase[110]}) vs bg (${outBase[115]})`);
  assert.ok(outBoost[110]! > outBase[110]! + 15, `boosted mirror (${outBoost[110]}) vs baseline (${outBase[110]})`);
  // Interior LV cavity behind anterior pericardium (si=60) must be completely untouched by mirror boost
  assert.equal(outBoost[60], outBase[60], 'anterior pericardium must never mirror into LV cavity');
  assert.ok(dr > 0);
});



test('transmit power lowers the echo against a receiver noise that stays; gain raises both (decision 361)', () => {
  // half the lines hold an echo, the other half only the receiver noise
  const lines = 16;
  const samples = 48;
  const frame = makeFrame(lines, samples, 0);
  for (let i = 0; i < (lines / 2) * samples; i++) frame.amplitude[i] = 0.02;
  const n = lines * samples;
  const base: AcquisitionSettings = { ...DEFAULT_ACQUISITION, harmonics: false, persistence: 0, sri: 0, edgeEnhance: 0 };
  const run = (patch: Partial<AcquisitionSettings>) => {
    const out = new Uint8ClampedArray(n);
    applyConsole(frame, { ...base, ...patch }, createConsoleState(5), out);
    return { echo: meanU8(out.subarray(0, n / 2)), noise: meanU8(out.subarray(n / 2)), out };
  };
  const full = run({});
  const low = run({ powerDb: -12 });
  assert.ok(low.echo < full.echo - 10, `echo ${low.echo} vs ${full.echo}`);
  assert.deepEqual(low.out.subarray(n / 2), full.out.subarray(n / 2), 'the noise-only lines do not change');
  // gain gives the echo back, and the noise with it: what power took off the signal-to-noise ratio stays lost
  const compensated = run({ powerDb: -12, gainDb: base.gainDb + 12 });
  assert.ok(Math.abs(compensated.echo - full.echo) < 6, `echo ${compensated.echo} vs ${full.echo}`);
  assert.ok(compensated.noise > full.noise + 10, `noise ${compensated.noise} vs ${full.noise}`);
  // with harmonics the echo falls twice as fast in dB
  const harmonicLow = run({ powerDb: -6, harmonics: true });
  const harmonicFull = run({ harmonics: true });
  const fundamentalLow = run({ powerDb: -6 });
  assert.ok(harmonicFull.echo - harmonicLow.echo > full.echo - fundamentalLow.echo + 3);
});

test('a frozen frame re-displayed at a new gain, range, grey map or TGC reads as the console run at that setting', () => {
  // speckle (complex Gaussian summed over 3 lines × 5 samples, then detected) over bands of blood, myocardium and bright
  // tissue that read 45, 99 and 162 grey, through the default SRI and edge enhancement
  const frame = makeFrame(48, 160, 0);
  const { lines, samples } = frame.spec;
  const n = lines * samples;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = Math.sqrt(-Math.log(1 - 0.999 * hash3(i, 1, 7, 11)));
    const phase = 2 * Math.PI * hash3(i, 2, 7, 11);
    re[i] = r * Math.cos(phase);
    im[i] = r * Math.sin(phase);
  }
  for (let li = 0; li < lines; li++)
    for (let si = 0; si < samples; si++) {
      let x = 0;
      let y = 0;
      for (let dl = -1; dl <= 1; dl++)
        for (let ds = -2; ds <= 2; ds++) {
          const j = Math.min(lines - 1, Math.max(0, li + dl)) * samples + Math.min(samples - 1, Math.max(0, si + ds));
          x += re[j]!;
          y += im[j]!;
        }
      const level = li < 16 ? 0.0005 : li < 32 ? 0.005 : 0.03;
      frame.amplitude[li * samples + si] = (level * Math.hypot(x, y)) / Math.sqrt(15);
    }
  const acq: AcquisitionSettings = { ...DEFAULT_ACQUISITION, persistence: 0 };
  const run = (s: AcquisitionSettings) => {
    const out = new Uint8ClampedArray(n);
    applyConsole(frame, s, createConsoleState(3), out);
    return out;
  };
  const stored = run(acq);
  assert.equal(frozenGreyRemap(acq, { ...acq, tgcDb: [...acq.tgcDb] }, frame.spec), null, 'nothing changed');
  const patches: Partial<AcquisitionSettings>[] = [
    { gainDb: acq.gainDb + 12 },
    { gainDb: acq.gainDb - 12 },
    { dynamicRangeDb: 50 },
    { dynamicRangeDb: 90 },
    { gainDb: acq.gainDb + 4, dynamicRangeDb: 60, grayMap: 'high-contrast' },
    { tgcDb: [0, 0, 6, 10, 10, 4, 0, -6] },
  ];
  for (const patch of patches) {
    const now = { ...acq, ...patch };
    const lut = frozenGreyRemap(acq, now, frame.spec);
    assert.ok(lut);
    assert.equal(lut.length, patch.tgcDb ? samples * 256 : 256);
    const shown = new Uint8ClampedArray(n);
    remapGrey(stored, lut, samples, shown);
    const direct = run(now);
    let sum = 0;
    let off = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.abs(shown[i]! - direct[i]!);
      sum += d;
      if (d > 3) off++;
    }
    const label = JSON.stringify(patch);
    assert.ok(sum / n < 0.6, `${label}: mean |error| ${(sum / n).toFixed(2)} grey`);
    // up to ~1.7 % at +12 dB here (lifting scanner-rejected speckle nulls stored as black & crossing the edge gate); ≤ 0.5 % on a core A4C frame
    const maxOff = patch.gainDb !== undefined && patch.gainDb > acq.gainDb + 6 ? 0.02 : 0.01;
    assert.ok(off / n < maxOff, `${label}: ${((100 * off) / n).toFixed(2)} % of samples > 3 grey off`);
  }
});

test('fundamental mode scales deep compensation by 1 / HARMONIC_ATTEN_FACTOR while THI stays bit-for-bit unchanged', () => {
  const flatTgc = [0, 0, 0, 0, 0, 0, 0, 0];
  const sThi: AcquisitionSettings = { ...DEFAULT_ACQUISITION, gainDb: 0, tgcDb: flatTgc, harmonics: true };
  const sFund: AcquisitionSettings = { ...sThi, harmonics: false };
  const spec = polarSpecFor(sThi, 'high');
  const outThi = new Float64Array(spec.samples);
  const outFund = new Float64Array(spec.samples);
  consoleCompensation(sThi, spec, outThi);
  consoleCompensation(sFund, spec, outFund);

  // Near-field buildup zone (<= 2 cm) matches; deeper field uses 1 / HARMONIC_ATTEN_FACTOR of the THI slope
  const dr = spec.depthCm / spec.samples;
  for (let si = 1; si < spec.samples; si++) {
    assert.ok(outFund[si]! >= outFund[si - 1]!, `fundamental compensation monotonic at sample ${si}`);
  }
  const deepIdx = spec.samples - 1;
  const rDeep = (deepIdx + 0.5) * dr;
  const expectedDropDb = DEPTH_COMPENSATION_DB_PER_CM_MHZ * sFund.frequencyMHz * (1 - 1 / HARMONIC_ATTEN_FACTOR) * (rDeep - 2);
  const actualDropDb = 20 * Math.log10(outThi[deepIdx]! / outFund[deepIdx]!);
  assert.ok(Math.abs(actualDropDb - expectedDropDb) < 1e-6, `deep drop ${actualDropDb.toFixed(3)} vs ${expectedDropDb.toFixed(3)} dB`);

  // GPU GlPresentUploads.ensureCompensation invalidates its cache when harmonics toggles and matches CPU float32
  const uploads: Float32Array[] = [];
  const fakeGl = {
    TEXTURE0: 0x84c0,
    TEXTURE_2D: 0x0de1,
    R32F: 0x822e,
    RED: 0x1903,
    FLOAT: 0x1406,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812f,
    createTexture: () => ({}),
    activeTexture: () => {},
    bindTexture: () => {},
    texParameteri: () => {},
    deleteTexture: () => {},
    texImage2D: (_t: number, _l: number, _i: number, _w: number, _h: number, _b: number, _f: number, _ty: number, data: Float32Array) => {
      uploads.push(new Float32Array(data));
    },
  } as unknown as WebGL2RenderingContext;
  const glUploads = new GlPresentUploads(fakeGl);
  glUploads.ensureCompensation(sThi, spec);
  glUploads.ensureCompensation(sThi, spec);
  assert.equal(uploads.length, 1, 'identical THI settings hit compensation cache');
  glUploads.ensureCompensation(sFund, spec);
  assert.equal(uploads.length, 2, 'toggling THI -> Fundamental must re-upload compTex');
  glUploads.ensureCompensation(sThi, spec);
  assert.equal(uploads.length, 3, 'toggling Fundamental -> THI must re-upload compTex');
  for (let si = 0; si < spec.samples; si++) {
    assert.equal(uploads[0]![si], Math.fround(outThi[si]!), `GPU THI sample ${si}`);
    assert.equal(uploads[1]![si], Math.fround(outFund[si]!), `GPU Fundamental sample ${si}`);
  }

  // frozenGreyRemap cache key distinguishes THI vs Fundamental acquisitions when TGC hits the 60 dB ceiling
  const highTgc = [0, 0, 0, 0, 0, 0, 26, 26];
  const acqThi: AcquisitionSettings = { ...sThi, tgcDb: flatTgc };
  const acqFund: AcquisitionSettings = { ...sFund, tgcDb: flatTgc };
  const lutThi = frozenGreyRemap(acqThi, { ...acqThi, tgcDb: highTgc }, spec)!;
  const lutFund = frozenGreyRemap(acqFund, { ...acqFund, tgcDb: highTgc }, spec)!;
  assert.ok(lutThi.length === spec.samples * 256 && lutFund.length === spec.samples * 256);
  // At deep samples THI hits the 60 dB cap sooner (36.9 + 26 = 62.9 -> capped to 60, +23.1 dB shift) than
  // Fundamental (32.8 + 26 = 58.8 -> uncapped, +26.0 dB shift), so their remaps must differ
  let diffCount = 0;
  const rowBase = (spec.samples - 1) * 256;
  for (let b = 0; b < 256; b++) if (lutThi[rowBase + b] !== lutFund[rowBase + b]) diffCount++;
  assert.ok(diffCount > 20, `expected distinct deep LUT rows for THI vs Fundamental, got ${diffCount} differing bytes`);
});
