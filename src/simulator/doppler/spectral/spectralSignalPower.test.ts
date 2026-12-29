import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeDopplerAudioFrame,
  type DopplerAudioBand,
  type DopplerAudioFrame,
} from '@/simulator/doppler/audio/dopplerAudioModel';
import {
  envelopeThreshold,
  isClickColumn,
  presentSpectralColumn,
  spectralDefaultsFor,
  spectralDisplayLevel,
  spectralRange,
  SPECTRAL_BINS,
  type SpectralSettings,
} from './spectrum';

/**
 * The console's Doppler power reaches the spectral signal once (decision 361): `presentSpectralColumn` multiplies every
 * echo of the column — the expected spectrum, the valve click, the diffuse backscatter — by `signalPower` before the
 * screen and the envelope read it; the receiver noise stays. Before, the power scaled only the picture (through its
 * display calibration) and the clicks: the envelope that feeds the audio, the auto-trace, the automatic measurements and
 * the aliasing check kept its full signal-to-noise ratio at −20 dB.
 */

const PW = spectralDefaultsFor('pw');

/** Expected spectrum of a laminar flow: a Gaussian `peak` high around bin `centre`. */
function flowColumn(peak: number, centre = 70, width = 5): Float32Array {
  const c = new Float32Array(SPECTRAL_BINS);
  for (let b = 0; b < SPECTRAL_BINS; b++) c[b] = peak * Math.exp(-0.5 * ((b - centre) / width) ** 2);
  return c;
}

interface Presented {
  envelope: Float32Array;
  display: Float32Array;
}

function present(
  raw: Float32Array,
  signalPower: number | undefined,
  opts: { s?: SpectralSettings; click?: number; diffuse?: number; scale?: number; column?: number } = {},
): Presented {
  const envelope = raw.slice();
  const display = new Float32Array(SPECTRAL_BINS);
  const args = [
    envelope,
    opts.s ?? PW,
    opts.column ?? 9,
    41,
    2.5,
    0.75,
    opts.click ?? 0,
    display,
    0.036,
    true,
    0.6,
    opts.scale ?? 3.2,
    opts.diffuse ?? 0,
  ] as const;
  if (signalPower === undefined) presentSpectralColumn(...args);
  else presentSpectralColumn(...args, signalPower);
  return { envelope, display };
}

const sameBits = (a: Float32Array, b: Float32Array): number => {
  let differing = 0;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) differing++;
  return differing;
};

/** The pre-compression level of an envelope bin: the envelope stores min(1, y^0.7). */
const linear = (y: number): number => Math.pow(y, 1 / 0.7);

test('at full power the column, its click and its backscatter are presented exactly as without a power', () => {
  for (const [peak, click, diffuse] of [
    [0.3, 0, 0],
    [0.05, 0.8, 0.004],
    [0.6, 1, 0.002],
  ] as const) {
    const raw = flowColumn(peak);
    const without = present(raw, undefined, { click, diffuse });
    const full = present(raw, 1, { click, diffuse });
    assert.equal(sameBits(without.envelope, full.envelope), 0, `envelope, peak ${peak}`);
    assert.equal(sameBits(without.display, full.display), 0, `display, peak ${peak}`);
  }
});

/**
 * References of `presentSpectralColumn` at full power, and of the Doppler audio of its envelope, computed at commit
 * 17f45c4, before decision 361 brought the console's Doppler power into the spectral path: a comparison with
 * `signalPower` = 1 alone would move with the code. Per case: the envelope (sum, sum of squares, bins above 0.25,
 * brightest bin, bins 40/70/150/215), the screen (sum, sum of squares, bins above 0.5, bins 40/70/150/215) and the audio
 * (sum of the band gains, of their squares, of their Qs, turbulence, click, aliasing). The cases cover PW, TDI and CW,
 * valve clicks on both sides, the LVOT's diffuse backscatter, an inverted and shifted baseline, gains of −6, 0 and
 * +6 dB, a lone click and noise alone. The cases "…, tissue at 30 dB" present the TDI columns as the sampler now does
 * (the tissue weighed 1000 instead of 12, the screen calibrated by 12/1000; spectralSampler.ts, TDI_TISSUE_POWER): their
 * screen is that of 17f45c4 within rounding, their envelope is not (see below). The spectral gain now only post-processes
 * the screen: below 0 dB the envelope and its audio are those of 0 dB (17f45c4 scaled the envelope by the gain there),
 * and the screen is pinned as painted, the gain added to the stored 0 dB level. The audio of "pw inverted, shifted" now
 * reaches the displayed peak of its shifted range, past PRF/2 (its gain sum), and requires bilateral Nyquist wrap on a
 * shifted baseline (its Q sum and aliasing intensity). Thermal noise bins (amp ≤ noiseCeiling) are excluded from
 * turbulence and aliasing occupancy while keeping HISS_POWER in band deposit/compression with broadband qHiss ≈ 4.3
 * ('pw noise only' and 'tdi weak' Q sum, turbulence and aliasing intensity). Round 36 tightened the visual click taper
 * in `displaySpectrum` (`DISPLAY_CLICK_LEVEL 0.44→0.40`, `DISPLAY_CLICK_SPREAD 0.155→0.12`, super-Gaussian `2.35→2.65`,
 * stronger opposite-polarity suppression) so shifted PW/CW valve clicks fade cleanly before the top edge; only the
 * `display` pins of click-bearing cases moved, while `envelope`, `audio`, and all click-free cases stay bit-exact.
 * Round 42 capped the physical velocity spread of `displaySpectrum` valve clicks (`DISPLAY_CLICK_MAX_SPREAD_MPS = 0.28`)
 * so high-scale CW strips (`6 m/s`) keep compact baseline clicks instead of ±2.3 m/s vertical spikes; only the three
 * `cw click` `display` pins moved, while all 15 PW/TDI cases, `envelope`, and `audio` remain bit-exact.
 * Round 51 upgraded `displaySpectrum` flow speckle to 2-look Welch Gamma (`looks = 2`, unit mean, `speckleRows` cap 96)
 * and routed `mirrorPower` through the smooth `clutterFilterPowerResponse` curve; only the 16 flow-bearing `display`
 * pins moved, while noise-only, lone-click, `envelope`, and `audio` pins remain bit-exact to 17f45c4.
 */
type PinRaw = 'pw' | 'tdi' | 'tdi-weak' | 'cw' | 'none';
interface PinCase {
  label: string;
  mode: 'pw' | 'tdi' | 'cw';
  raw: PinRaw;
  /** Factor on the raw column and its reciprocal on the display calibration: the TDI tissue weight now (1000/12). */
  tissue?: number;
  gainDb: number;
  click: number;
  dir: number;
  diffuse: number;
  scale: number;
  column: number;
  seed: number;
  timeS: number;
  invert?: boolean;
  shift?: number;
}

const gaussInto = (c: Float32Array, peak: number, centre: number, width: number, widthAbove = width): void => {
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    const d = (b - centre) / (b > centre ? widthAbove : width);
    c[b] = c[b]! + peak * Math.exp(-0.5 * d * d);
  }
};

/** Expected spectra of each mode before presentation: a laminar PW inflow, an annular TDI band, a CW jet. */
function pinRaw(kind: PinRaw): Float32Array {
  const c = new Float32Array(SPECTRAL_BINS);
  if (kind === 'pw') {
    gaussInto(c, 0.3, 70, 5);
    gaussInto(c, 0.02, 180, 9);
  } else if (kind === 'tdi') {
    gaussInto(c, 3, 150, 7, 14);
    gaussInto(c, 0.4, 100, 6);
  } else if (kind === 'tdi-weak') {
    gaussInto(c, 0.02, 140, 6, 12);
  } else if (kind === 'cw') {
    gaussInto(c, 1.5, 215, 4);
    for (let b = 130; b < 215; b++) c[b] = c[b]! + 0.35 * ((b - 128) / 87);
  }
  return c;
}

const PIN_CASES: PinCase[] = [];
for (const gainDb of [-6, 0, 6]) {
  PIN_CASES.push(
    { label: `pw ${gainDb} dB`, mode: 'pw', raw: 'pw', gainDb, click: 0, dir: 0, diffuse: 0, scale: 3.2, column: 9, seed: 41, timeS: 0.036 },
    { label: `pw click + backscatter ${gainDb} dB`, mode: 'pw', raw: 'pw', gainDb, click: 0.8, dir: 1, diffuse: 0.004, scale: 3.2, column: 123, seed: 7, timeS: 0.5 },
    { label: `tdi ${gainDb} dB`, mode: 'tdi', raw: 'tdi', gainDb, click: 0, dir: 0, diffuse: 0, scale: 1, column: 31, seed: 11, timeS: 1.25 },
    { label: `cw click ${gainDb} dB`, mode: 'cw', raw: 'cw', gainDb, click: 1, dir: -1, diffuse: 0, scale: 1, column: 77, seed: 3, timeS: 0.81 },
  );
}
PIN_CASES.push(
  { label: 'pw inverted, shifted', mode: 'pw', raw: 'pw', gainDb: 3, click: 0.5, dir: -1, diffuse: 0.002, scale: 3.2, column: 400, seed: 99, timeS: 2, invert: true, shift: 0.3 },
  { label: 'pw lone click', mode: 'pw', raw: 'none', gainDb: 0, click: 1, dir: 1, diffuse: 0, scale: 3.2, column: 55, seed: 41, timeS: 0.2 },
  { label: 'pw noise only', mode: 'pw', raw: 'none', gainDb: 0, click: 0, dir: 0, diffuse: 0, scale: 3.2, column: 56, seed: 41, timeS: 0.204 },
  { label: 'tdi weak', mode: 'tdi', raw: 'tdi-weak', gainDb: 0, click: 0, dir: 0, diffuse: 0, scale: 1, column: 32, seed: 11, timeS: 1.254 },
);
for (const base of PIN_CASES.filter((k) => k.mode === 'tdi' && (k.gainDb === 0 || k.raw === 'tdi-weak')))
  if (!base.tissue) PIN_CASES.push({ ...base, label: `${base.label}, tissue at 30 dB`, tissue: 1000 / 12 });

const PIN_BINS = [40, 70, 150, 215];

function presentPin(k: PinCase): { envelope: Float32Array; display: Float32Array; s: SpectralSettings } {
  const s = { ...spectralDefaultsFor(k.mode), gainDb: k.gainDb, invert: k.invert ?? false, baselineShiftMps: k.shift ?? 0 };
  // The fixed TDI bins and audio references at 17f45c4 were acquired at ±20 cm/s.
  if (k.mode === 'tdi') s.scaleMps = 0.2;
  const envelope = pinRaw(k.raw);
  if (k.tissue) for (let b = 0; b < SPECTRAL_BINS; b++) envelope[b] = envelope[b]! * k.tissue;
  const display = new Float32Array(SPECTRAL_BINS);
  const scale = k.tissue ? k.scale / k.tissue : k.scale;
  presentSpectralColumn(envelope, s, k.column, k.seed, 2.5, 0.75, k.click, display, k.timeS, true, k.dir, scale, k.diffuse);
  return { envelope, display, s };
}

function pinValues(k: PinCase): { envelope: number[]; display: number[]; audio: number[] } {
  const { envelope, display, s } = presentPin(k);
  let eSum = 0, eSq = 0, eAbove = 0, argmax = 0, dSum = 0, dSq = 0, dAbove = 0;
  // the screen as painted: the stored column is the 0 dB level, the gain goes on when the strip is painted
  const painted = (b: number): number => spectralDisplayLevel(display[b]!, s.gainDb);
  for (let b = 0; b < SPECTRAL_BINS; b++) {
    const e = envelope[b]!, d = painted(b);
    eSum += e;
    eSq += e * e;
    if (e > 0.25) eAbove++;
    dSum += d;
    dSq += d * d;
    if (d > 0.5) dAbove++;
    if (e > envelope[argmax]!) argmax = b;
  }
  const { vMin, vMax } = spectralRange(s);
  const frame = computeDopplerAudioFrame(envelope, vMin, vMax, 2.5e6, {
    aliasing: k.mode !== 'cw',
    prfHz: k.mode === 'cw' ? undefined : 4000,
    wallFilterMps: s.wallFilterMps,
  });
  let gSum = 0, gSq = 0, qSum = 0;
  for (const b of [...frame.toward, ...frame.away]) {
    gSum += b.gain;
    gSq += b.gain * b.gain;
    qSum += b.q;
  }
  return {
    envelope: [eSum, eSq, eAbove, argmax, ...PIN_BINS.map((b) => envelope[b]!)],
    display: [dSum, dSq, dAbove, ...PIN_BINS.map(painted)],
    audio: [gSum, gSq, qSum, frame.turbulence, frame.clickLevel, frame.aliasingIntensity],
  };
}

// prettier-ignore
const PINS_17F45C4: Record<string, { envelope: number[]; display: number[]; audio: number[] }> = {
  'pw -6 dB': {
    envelope: [32.159968610154465, 10.489833919072362, 20, 71, 0.0521516390144825, 0.8777590990066528, 0.1019781231880188, 0.08720772713422775],
    display: [33.819935788001324, 15.819712532396908, 25, 0, 0.7759066734995161, 0, 0],
    audio: [0.662326712868574, 0.1188921168831129, 329.96335714285715, 0.3977678571428572, 0, 0],
  },
  'pw click + backscatter -6 dB': {
    envelope: [209.65947463177145, 188.31199871403814, 236, 60, 0.8292253017425537, 1, 1, 0.8280736804008484],
    display: [66.69224401669824, 27.27401627460809, 37, 0.17085754019873484, 0.7211140309061324, 0.10733970148222788, 0.24529638034956797],
    audio: [2.0412778913167915, 0.16202616201975223, 183.6451744189616, 1, 1, 0.09102634610908884],
  },
  'tdi -6 dB': {
    envelope: [46.781932711135596, 22.220878775593626, 44, 149, 0.03569376468658447, 0.11119535565376282, 0.9472228288650513, 0.05986509099602699],
    display: [64.27098160343499, 39.497826149397156, 65, 0, 0, 0.7826961193765913, 0],
    audio: [1.4485003504835554, 0.14183638959477893, 265.5437142857142, 0.6767857142857143, 0, 0],
  },
  'cw click -6 dB': {
    envelope: [234.49538869783282, 222.99087311236275, 248, 43, 0.9607862830162048, 1, 1, 1],
    display: [55.220777505210364, 31.44117612905856, 70, 0, 0, 0.5282723818506514, 0.8049216781343733],
    audio: [1.8200895438591198, 0.16245641822484141, 190.91999999999996, 1, 1, 0],
  },
  'pw 0 dB': {
    envelope: [32.159968610154465, 10.489833919072362, 20, 71, 0.0521516390144825, 0.8777590990066528, 0.1019781231880188, 0.08720772713422775],
    display: [49.979573756456375, 27.645276831565283, 45, 0, 0.9187638163566589, 0.08208299428224564, 0],
    audio: [0.662326712868574, 0.1188921168831129, 329.96335714285715, 0.3977678571428572, 0, 0],
  },
  'pw click + backscatter 0 dB': {
    envelope: [209.65947463177145, 188.31199871403814, 236, 60, 0.8292253017425537, 1, 1, 0.8280736804008484],
    display: [99.84367103144177, 50.990704439946015, 74, 0.3137146830558777, 0.8639711737632751, 0.2501968443393707, 0.3881535232067108],
    audio: [2.0412778913167915, 0.16202616201975223, 183.6451744189616, 1, 1, 0.09102634610908884],
  },
  'tdi 0 dB': {
    envelope: [46.781932711135596, 22.220878775593626, 44, 149, 0.03569376468658447, 0.11119535565376282, 0.9472228288650513, 0.05986509099602699],
    display: [86.24390531470999, 60.786273733344366, 93, 0, 0, 0.9255532622337341, 0.018881136551499367],
    audio: [1.4485003504835554, 0.14183638959477893, 265.5437142857142, 0.6767857142857143, 0, 0],
  },
  'cw click 0 dB': {
    envelope: [234.49538869783282, 222.99087311236275, 248, 43, 0.9607862830162048, 1, 1, 1],
    display: [73.19776260224171, 49.586419330159664, 94, 0.059581466019153595, 0, 0.6711295247077942, 0.9477788209915161],
    audio: [1.8200895438591198, 0.16245641822484141, 190.91999999999996, 1, 1, 0],
  },
  'pw 6 dB': {
    envelope: [32.159968610154465, 10.489833919072362, 20, 71, 0.0521516390144825, 0.8777590990066528, 0.1019781231880188, 0.08720772713422775],
    display: [74.71700386709671, 44.973588062611576, 70, 0.04812285410506384, 1, 0.22494013713938849, 0.05788210140807287],
    audio: [0.662326712868574, 0.1188921168831129, 329.96335714285715, 0.3977678571428572, 0, 0],
  },
  'pw click + backscatter 6 dB': {
    envelope: [209.65947463177145, 188.31199871403814, 236, 60, 0.8292253017425537, 1, 1, 0.8280736804008484],
    display: [134.52989820990848, 84.01338097323416, 134, 0.45657182591302053, 1, 0.3930539871965136, 0.5310106660638536],
    audio: [2.0412778913167915, 0.16202616201975223, 183.6451744189616, 1, 1, 0.09102634610908884],
  },
  'tdi 6 dB': {
    envelope: [46.781932711135596, 22.220878775593626, 44, 149, 0.03569376468658447, 0.11119535565376282, 0.9472228288650513, 0.05986509099602699],
    display: [114.29143424084322, 84.83740851336096, 108, 0.13101676678551094, 0, 1, 0.16173827940864222],
    audio: [1.4485003504835554, 0.14183638959477893, 265.5437142857142, 0.6767857142857143, 0, 0],
  },
  'cw click 6 dB': {
    envelope: [234.49538869783282, 222.99087311236275, 248, 43, 0.9607862830162048, 1, 1, 1],
    display: [99.77228361895364, 72.8962509597351, 100, 0.20243860887629644, 0, 0.813986667564937, 1],
    audio: [1.8200895438591198, 0.16245641822484141, 190.91999999999996, 1, 1, 0],
  },
  'pw inverted, shifted': {
    envelope: [160.0615249350667, 113.97734014677222, 235, 66, 0.45769065618515015, 1, 0.8324997425079346, 0.7752573490142822],
    display: [109.19568507719218, 58.85550983294918, 81, 0.33712536522320335, 0.8172105891363961, 0.7844658238547189, 0.22959046491554805],
    audio: [2.146206605771148, 0.16001074057558407, 186.27798705149132, 1, 1, 0.058083245101459686],
  },
  'pw lone click': {
    envelope: [222.40746664628386, 209.5659741824777, 236, 44, 0.9539592862129211, 1, 1, 0.9581275582313538],
    display: [23.712327375542372, 11.039118670622141, 20, 0.02524321712553501, 0, 0.02809262089431286, 0],
    audio: [1.9771739387226333, 0.16231743503190368, 181.80431707220018, 1, 1, 0.11406009669419187],
  },
  // the audio of 'pw noise only' and 'tdi weak' plays the receiver hiss at HISS_POWER (dopplerAudioModel.ts) since round 10
  // and excludes thermal noise bins (amp <= noiseCeiling) from turbulence/aliasing since round 22
  'pw noise only': {
    envelope: [17.949001693865284, 1.512941701381486, 0, 135, 0.0769495815038681, 0.08625873178243637, 0.07935170084238052, 0.12256082892417908],
    display: [3.6855598617112264, 0.2599067913872178, 0, 0, 0, 0, 0],
    audio: [0.11772455437544677, 0.0006348885666030697, 190.91999999999996, 0, 0, 0],
  },
  'tdi weak': {
    envelope: [29.693342609272804, 6.689756403603931, 28, 138, 0.05581628531217575, 0.05557853728532791, 0.39268767833709717, 0.0996193215250969],
    display: [22.492476469895337, 7.106478011044595, 3, 0, 0, 0.43571019172668457, 0.012117915786802769],
    audio: [0.8712308085114674, 0.09536293630464242, 230.29939268631293, 0.24151785714285717, 0, 0],
  },
  'tdi 0 dB, tissue at 30 dB': {
    envelope: [47.00132792885415, 22.4982919145604, 44, 149, 0.03569376468658447, 0.11119536310434341, 0.9535207748413086, 0.059865519404411316],
    display: [86.24390515265986, 60.7862735125991, 93, 0, 0, 0.9255532622337341, 0.018881138414144516],
    audio: [1.4492961510612727, 0.14213208592018595, 265.5437142857142, 0.6767857142857143, 0, 0],
  },
  'tdi weak, tissue at 30 dB': {
    envelope: [40.80119924986502, 18.496104848223528, 35, 139, 0.05581628531217575, 0.05557853728532791, 0.726408064365387, 0.09961932897567749],
    display: [22.492476477345917, 7.106478026522066, 3, 0, 0, 0.43571019172668457, 0.012117915786802769],
    audio: [0.9363811926839598, 0.1375039347568342, 358.308, 0.275, 0, 0],
  },
};

/** Relative tolerance of the references: summation order only (the values are those of 17f45c4 bit for bit today). */
const near = (a: number, b: number, tol = 1e-9): boolean => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
/** The screen at a gain other than 0 dB: the gain goes onto the stored float32 level (its rounding, under 1e-7). */
const PAINTED_GAIN_TOL = 1e-7;

test('at full power the PW, TDI and CW columns, their clicks, backscatter and audio are those before the Doppler power', () => {
  assert.equal(PIN_CASES.length, Object.keys(PINS_17F45C4).length);
  for (const k of PIN_CASES) {
    const ref = PINS_17F45C4[k.label];
    assert.ok(ref, k.label);
    const got = pinValues(k);
    for (const part of ['envelope', 'display', 'audio'] as const) {
      const tol = part === 'display' && k.gainDb !== 0 ? PAINTED_GAIN_TOL : undefined;
      got[part].forEach((v, i) =>
        assert.ok(near(v, ref[part][i]!, tol), `${k.label}: ${part}[${i}] ${v} against ${ref[part][i]} at 17f45c4`),
      );
    }
  }
});

test('TDI with the tissue at 30 dB over blood: the same screen at full power, an envelope the knee no longer dims', () => {
  // The TDI tissue weight went from 12 to 1000 and the screen's calibration down by as much: the screen keeps the TDI of
  // 17f45c4 at full power to the rounding of float32 (≤ 1e-6 here; 6e-8 on the strips of four cases), while the
  // envelope renormalises each column by its knee, ENVELOPE_PEAK/(max + ENVELOPE_KNEE), which no longer dims a column
  // whose tissue echo was weak at 12: the strong annular band brightens by 0.5 % (envelope sum), the weak one by 37 %
  // (29.7 → 40.8) and its audio becomes a narrow tissue tone (turbulence 1 → 0.28) instead of a noise.
  for (const raw of ['tdi 0 dB', 'tdi weak'] as const) {
    const head = presentPin(PIN_CASES.find((k) => k.label === raw)!);
    const now = presentPin(PIN_CASES.find((k) => k.label === `${raw}, tissue at 30 dB`)!);
    let maxDiff = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) maxDiff = Math.max(maxDiff, Math.abs(now.display[b]! - head.display[b]!));
    assert.ok(maxDiff <= 1e-6, `${raw}: screen moved by ${maxDiff}`);
  }
  // the envelope sums as presented now (the pins above hold them against 17f45c4)
  const sum = (label: string): number => {
    const { envelope } = presentPin(PIN_CASES.find((k) => k.label === label)!);
    return envelope.reduce((a, b) => a + b, 0);
  };
  assert.ok(near(sum('tdi 0 dB, tissue at 30 dB') / sum('tdi 0 dB'), 1.0047, 1e-3));
  assert.ok(near(sum('tdi weak, tissue at 30 dB') / sum('tdi weak'), 1.3741, 1e-3));
});

test('the screen sees every echo scaled once: the spectrum, the click and the diffuse backscatter', () => {
  const p = 0.1;
  const raw = flowColumn(0.3);
  const scaled = present(raw, p, { click: 0.7, diffuse: 0.003 });
  // the same column with its echoes scaled by hand and no power: the display calibration (3.2) is not a power any more
  const byHand = raw.map((x) => x * p);
  const reference = present(Float32Array.from(byHand), 1, { click: 0.7 * p, diffuse: 0.003 * p });
  assert.equal(sameBits(scaled.display, reference.display), 0);
});

test('the envelope loses its signal-to-noise ratio with the power, as the screen does', () => {
  // the noise-only part of the envelope threshold (decision 96: 1.5× the brightest the noise draws): the 35 % part
  // follows the column's own peak down, so it is no yardstick of the signal against the noise
  const noiseFloor = envelopeThreshold(0, PW);
  const aboveNoise = (envelope: Float32Array): number => envelope.filter((y) => y > noiseFloor).length;
  let lastEnvPeak = Infinity;
  let lastDispPeak = Infinity;
  let lastAbove = Infinity;
  for (const p of [1, 0.25, 0.1, 0.01]) {
    const { envelope, display } = present(flowColumn(0.3), p);
    const envPeak = Math.max(...envelope);
    const dispPeak = Math.max(...display);
    const above = aboveNoise(envelope);
    assert.ok(envPeak < lastEnvPeak && dispPeak < lastDispPeak, `p ${p}: envelope ${envPeak}, display ${dispPeak}`);
    assert.ok(above <= lastAbove, `p ${p}: ${above} bins above the noise`);
    lastEnvPeak = envPeak;
    lastDispPeak = dispPeak;
    lastAbove = above;
  }
  const full = present(flowColumn(0.3), 1).envelope;
  const low = present(flowColumn(0.3), 0.01).envelope;
  // the flow of a strong laminar column (0.88 at full power) falls toward the noise ceiling (0.05^0.7 = 0.12) at −20 dB
  assert.ok(Math.max(...full) > 0.85, `full power ${Math.max(...full)}`);
  assert.ok(Math.max(...low) < 0.3, `−20 dB ${Math.max(...low)}`);
  assert.ok(aboveNoise(low) < 0.5 * aboveNoise(full), `−20 dB keeps ${aboveNoise(low)} of ${aboveNoise(full)} bins`);
  // a weak flow the envelope reads clearly at full power leaves it nothing to read at −20 dB: no trace, no measurement
  assert.ok(aboveNoise(present(flowColumn(0.05), 1).envelope) > 10);
  assert.equal(aboveNoise(present(flowColumn(0.05), 0.01).envelope), 0);
});

test('a valve click keeps its ratio to the flow of its column at every power and falls into the noise without flow', () => {
  // the parts of the envelope before compression: noise alone, flow + noise, flow + click + noise (same column index,
  // so the same noise); the click weight keeps every bin under the envelope's ceiling of 1
  const click = 0.35;
  const clickBin = 200;
  const flowBin = 70;
  const parts = (p: number) => {
    const noise = present(new Float32Array(SPECTRAL_BINS), p).envelope;
    const flow = present(flowColumn(0.3), p).envelope;
    const both = present(flowColumn(0.3), p, { click }).envelope;
    const clickOnly = present(new Float32Array(SPECTRAL_BINS), p, { click }).envelope;
    return {
      flow: linear(flow[flowBin]!) - linear(noise[flowBin]!),
      click: linear(both[clickBin]!) - linear(flow[clickBin]!),
      clickWithoutFlow: linear(clickOnly[clickBin]!) - linear(noise[clickBin]!),
      clickColumn: isClickColumn(both, PW),
      loneClickColumn: isClickColumn(clickOnly, PW),
    };
  };
  const full = parts(1);
  assert.ok(full.click > 0 && full.flow > 0);
  for (const p of [0.25, 0.1, 0.01]) {
    const at = parts(p);
    const ratio = at.click / at.flow / (full.click / full.flow);
    assert.ok(Math.abs(ratio - 1) < 2e-3, `p ${p}: click-to-flow ratio moved by ${ratio}`);
    // without flow the knee is all of the normalisation: the click falls by the power itself
    assert.ok(Math.abs(at.clickWithoutFlow / full.clickWithoutFlow / p - 1) < 2e-3, `p ${p}: click without flow`);
  }
  // the click detector (decision 103) reads the click as at full power while it stands above the noise (−10 dB) and
  // loses it with the flow at −20 dB, where the strip shows neither; a lone click is gone by then
  assert.ok(full.clickColumn && full.loneClickColumn);
  assert.ok(parts(0.25).clickColumn && parts(0.1).clickColumn);
  assert.equal(parts(0.01).clickColumn, false);
  assert.equal(parts(0.01).loneClickColumn, false);
});

test('the Doppler audio of the envelope loses the flow at −20 dB', () => {
  const { vMin, vMax } = spectralRange(PW);
  // the loudest band carries the flow: it falls with the power, under the receiver hiss that now reaches the audio
  const loudest = (p: number): number => {
    const { envelope } = present(flowColumn(0.3), p);
    const frame = computeDopplerAudioFrame(envelope, vMin, vMax, 2.5e6, { wallFilterMps: PW.wallFilterMps });
    return Math.max(...frame.toward.map((b) => b.gain), ...frame.away.map((b) => b.gain));
  };
  const full = loudest(1);
  const low = loudest(0.01);
  assert.ok(full > 0.05, `full power ${full}`);
  assert.ok(low < 0.5 * full, `loudest band ${full} → ${low} at −20 dB`);
});

/** The PW audio of an envelope as the app feeds it (aliasing at a 4 kHz PRF), acquired at `signalPower` if given. */
function pwAudio(envelope: Float32Array, signalPower?: number): DopplerAudioFrame {
  const { vMin, vMax } = spectralRange(PW);
  return computeDopplerAudioFrame(envelope, vMin, vMax, 2.5e6, {
    aliasing: true,
    prfHz: 4000,
    wallFilterMps: PW.wallFilterMps,
    ...(signalPower === undefined ? {} : { signalPower, gainDb: PW.gainDb }),
  });
}
const bandsOf = (f: DopplerAudioFrame): DopplerAudioBand[] => [...f.toward, ...f.away];
const rssOf = (f: DopplerAudioFrame): number => Math.sqrt(bandsOf(f).reduce((sum, b) => sum + b.gain * b.gain, 0));
const loudestOf = (f: DopplerAudioFrame): number =>
  bandsOf(f).reduce((best, b, i, all) => (b.gain > all[best]!.gain ? i : best), 0);

test('at full power the Doppler audio takes its calibrated path, bit for bit', () => {
  for (const k of PIN_CASES) {
    const { envelope, s } = presentPin(k);
    const { vMin, vMax } = spectralRange(s);
    const opts = {
      aliasing: k.mode !== 'cw',
      prfHz: k.mode === 'cw' ? undefined : 4000,
      wallFilterMps: s.wallFilterMps,
    };
    assert.deepStrictEqual(
      computeDopplerAudioFrame(envelope, vMin, vMax, 2.5e6, { ...opts, signalPower: 1, gainDb: s.gainDb }),
      computeDopplerAudioFrame(envelope, vMin, vMax, 2.5e6, opts),
      k.label,
    );
  }
});

test('below full power a column without echoes sounds as at full power: the receiver hiss keeps its level', () => {
  const full = pwAudio(present(new Float32Array(SPECTRAL_BINS), 1).envelope);
  for (const p of [0.25, 0.1, 0.01]) {
    // without echoes the envelope is the same receiver noise at every power
    const frame = pwAudio(present(new Float32Array(SPECTRAL_BINS), p).envelope, p);
    bandsOf(frame).forEach((b, i) => {
      const ref = bandsOf(full)[i]!;
      assert.ok(Math.abs(b.gain - ref.gain) <= 1e-12 && Math.abs(b.q - ref.q) <= 1e-12, `p ${p}, band ${i}`);
    });
    assert.equal(frame.turbulence, full.turbulence);
    assert.equal(frame.clickLevel, full.clickLevel);
  }
});

test('the receiver hiss plays well under a laminar flow, as the strip draws it', () => {
  // the audio floor follows the column's brightest bin: in a column without flow it sat under the noise ceiling and the
  // hiss, given the compression's largest gain, played 8 dB under the inflow (the strip draws it 18 dB under)
  const power = (f: DopplerAudioFrame): number => bandsOf(f).reduce((sum, b) => sum + b.gain * b.gain, 0);
  for (const p of [1, 0.5]) {
    const flow = power(pwAudio(present(flowColumn(0.3), p).envelope, p < 1 ? p : undefined));
    const noise = power(pwAudio(present(new Float32Array(SPECTRAL_BINS), p).envelope, p < 1 ? p : undefined));
    const db = 10 * Math.log10(flow / noise);
    assert.ok(db >= 18, `power ${p}: flow ${db.toFixed(1)} dB over the hiss`);
  }
});

test('below full power a laminar flow is heard at its echo amplitude and keeps its tone', () => {
  // the envelope renormalises the weaker column through its knee; read as it stands, the flow kept its loudness and its
  // noise passed the audio's relative floor: at p = 0.1 the band of the flow kept 0.84 of its gain (√0.1 = 0.32), the
  // turbulence went 0.14 → 1 and the loudest band's Q 9.4 → 4.6, a broadband hiss on a laminar inflow
  const full = pwAudio(present(flowColumn(0.3), 1).envelope);
  const flowBand = loudestOf(full);
  let last = rssOf(full);
  for (const p of [0.5, 0.25, 0.1, 0.03, 0.01]) {
    const frame = pwAudio(present(flowColumn(0.3), p).envelope, p);
    const ratio = bandsOf(frame)[flowBand]!.gain / bandsOf(full)[flowBand]!.gain;
    assert.ok(Math.abs(ratio / Math.sqrt(p) - 1) < 0.03, `p ${p}: the flow's band at ${ratio} of its gain`);
    assert.ok(rssOf(frame) < last, `p ${p}: RSS ${rssOf(frame)} after ${last}`);
    last = rssOf(frame);
    if (p >= 0.1) {
      assert.ok(Math.abs(frame.turbulence - full.turbulence) <= 0.05, `p ${p}: turbulence ${frame.turbulence}`);
      const q = bandsOf(frame)[loudestOf(frame)]!.q;
      assert.ok(Math.abs(q - bandsOf(full)[flowBand]!.q) <= 0.5, `p ${p}: loudest band's Q ${q}`);
    }
  }
  // just under full power the sound joins the calibrated one: no step at 0 dB
  const near = pwAudio(present(flowColumn(0.3), 0.999).envelope, 0.999);
  bandsOf(near).forEach((b, i) => {
    const ref = bandsOf(full)[i]!;
    assert.ok(Math.abs(b.gain - ref.gain) <= 1e-3 && Math.abs(b.q - ref.q) <= 1e-2, `band ${i}: ${b.gain}, ${b.q}`);
  });
});
