import assert from 'node:assert/strict';
import test from 'node:test';
import { Tissue } from '@/simulator/anatomy/tissue';
import {
  attenuationFrequencyMHz,
  softTissueTransmission,
} from '@/simulator/renderer/acoustic/acoustics';
import { allocPolarFrame, type PolarFrameSpec } from '@/simulator/renderer/types';
import {
  allocColorField,
  COLOR_POWER_REF_DEPTH_CM,
  COLOR_POWER_REF_FREQ_MHZ,
  colorPowerRefDepthCm,
  colorDepthSnrFactor,
  colorPowerHeadroom,
  colorSignalPowerAt,
  computeColorField,
  DEFAULT_COLOR,
  type ColorAcquisition,
  type ColorField,
  type ColorSettings,
  type ColorVelocitySample,
} from './colorDoppler';

/**
 * The console's transmit power on the colour box (decision 361): `ColorAcquisition.signalPower` scales the blood and
 * clutter echo power of every packet against a receiver noise that stays, through each sample's headroom over the
 * calibration (colorPowerHeadroom): the echo nearer the probe, and behind blood, is stronger than the calibrated
 * full-power colour shows, so a lower power thins the colour from the far end, as attenuation does. Before, the colour
 * box was formed at full power whatever the console's power; then a first power model thinned every depth at once.
 */

const close = (a: number, b: number, tol = 1e-9): boolean => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));

// ---------------------------------------------------------------------------------------------------------------------
// Full power, pinned to the field HEAD formed before the console had a power (signal-3): the same fixed inputs gave these
// counts, sums and samples on the HEAD snapshot. A comparison of `signalPower` 1 with no power at all only compares the
// new code with itself. The gain-8 fields were re-pinned when the incoherent-blood gate stopped scaling with gain, so
// colour gain reveals weak turbulent blood (a few more coloured samples), and again when radial blooming stopped wrapping
// across scan lines (`si >= d` / `si + d < samples`, matching `glslDoppler.ts`, removing 20–21 false near-field wrap cells
// at `si = 3`), the gain-0 fields were re-pinned when 2D Color replaced the discontinuous step at rawPower = 0.20 with
// smooth turbulent soft-entry (`colorPacketStrength2d`), recovering 1–2 high-passband turbulent samples per update (exact
// same coloured counts and gain-8 fields bit-identical), and all four full-power fixtures were re-pinned in Ronda 74 when
// `kasaiEstimate` / Pass D2 replaced the fixed 3×3 `[1 2 1]` stencil with the EchoXFlow-calibrated 3×5 physical polar PSF,
// and in Wave 15 when excess broadband turbulent jitter (`turbulent > TURB_DECOUPLE_FLOOR_RAD`) moved to per-cell independent
// hashes (`+10..16`) with `ST_SPATIAL_TURB_MIX = 0.03` / `ST_SPATIAL_LAMINAR_MIX = 0.74`.

const PIN_SPEC: PolarFrameSpec = { lines: 24, samples: 72, sectorRad: 1.0, depthCm: 15, focusCm: 8, elevationSamples: 1 };

/** Myocardium, a valve, blood with a pericardial island, a far wall and blood behind it. */
function pinTissue(li: number, r: number): Tissue {
  if (r < 2.5) return Tissue.Myocardium;
  if (r < 3.4) return Tissue.Valve;
  if (r < 11.5) return li % 9 === 4 && r > 6 && r < 7 ? Tissue.Pericardium : Tissue.Blood;
  if (r < 12.6) return Tissue.Myocardium;
  return Tissue.Blood;
}

function pinFrame(acq: ColorAcquisition) {
  const f = allocPolarFrame(PIN_SPEC);
  for (let li = 0; li < PIN_SPEC.lines; li++)
    for (let si = 0; si < PIN_SPEC.samples; si++) {
      const i = li * PIN_SPEC.samples + si;
      const r = ((si + 0.5) / PIN_SPEC.samples) * PIN_SPEC.depthCm;
      f.tissue[i] = pinTissue(li, r);
      // relative transmission from 0.55 to 1.6 (a blood path), and a calcified shadow behind 9 cm on two lines
      const rel = 0.55 + 1.05 * (((li * 7 + si * 3) % 17) / 16);
      const shadow = li % 11 === 5 && r > 9 ? 0.01 : 1;
      f.transmission[i] = rel * shadow * softTissueTransmission(r, acq.frequencyMHz, acq.harmonics);
    }
  return f;
}

/** Flow across Nyquist, broadband and mixing samples, absent flow, transverse flow and moving walls. */
function pinVelocity(li: number, si: number, s: ColorVelocitySample): void {
  s.v = 0.95 * Math.sin(0.31 * li + 0.17 * si);
  s.disp = 0.05 + 0.08 * (si % 5);
  s.present = (li + si) % 13 === 0 ? 0 : 1;
  s.vPerp = 0.25 * Math.cos(0.23 * li - 0.11 * si);
  s.vWall = 0.06 * Math.sin(0.2 * si + li);
  s.mixingWidthMps = si % 9 === 0 ? 0.3 : 0;
}

const PIN_SETTINGS: ColorSettings = {
  ...DEFAULT_COLOR,
  boxThetaMinRad: -0.45,
  boxThetaMaxRad: 0.45,
  boxRMinCm: 0.8,
  boxRMaxCm: 14.5,
  persistence: 0.35,
};

/** Per update: coloured samples, Σ velocity, Σ |velocity|, Σ power, Σ variance (coloured), Σ history power (all). */
type FieldSums = [number, number, number, number, number, number];
/** Last update: three coloured samples (first, middle, last) as [index, velocity, power, variance]. */
type FieldSample = [number, number, number, number];

const HEAD_FIELDS: Record<string, { updates: FieldSums[]; samples: FieldSample[] }> = {
  'fundamental, gain 0': {
    updates: [
      [930, -6.424061268568039, 497.38724970817566, 623.9921717345715, 175.4639791395948, 619.3345361948013],
      [967, -13.915894404053688, 515.564940109849, 647.1497743278742, 179.24204907473177, 642.2883093059063],
      [966, -2.209049493074417, 517.7716654241085, 642.256084933877, 182.066588871181, 636.0715516209602],
      [952, -11.205078393220901, 506.5783961713314, 632.5339080840349, 183.93769179284573, 627.5295457094908],
    ],
    samples: [
      [90, -0.40278875827789307, 0.5968249440193176, 0.31295642256736755],
      [897, 0.35922855138778687, 0.5207114219665527, 0.15102167427539825],
      [1723, -0.43411096930503845, 0.5486762523651123, 0.09085913002490997],
    ],
  },
  'fundamental, gain 8': {
    updates: [
      [1182, 18.15271347761154, 613.8531818538904, 1447.950028181076, 249.20522154681385, 1145.1290102899075],
      [1194, 3.4813393456861377, 622.2232999848202, 1462.6500284671783, 250.05704810423777, 1143.652886211872],
      [1193, 20.571721985936165, 625.621396549046, 1461.4250284433365, 257.18148596584797, 1146.069280102849],
      [1194, 8.049775993451476, 620.4112123902887, 1462.6500284671783, 261.34320744592696, 1132.1091144979],
    ],
    samples: [
      [85, 0.4997890889644623, 1.225000023841858, 0.2008151113986969],
      [905, 0.4616599678993225, 1.225000023841858, 0.020719558000564575],
      [1723, -0.43283161520957947, 1.225000023841858, 0.0919571965932846],
    ],
  },
  'THI, gain 0': {
    updates: [
      [921, -4.747270569205284, 493.81627045571804, 611.5008420348167, 173.2042245115881, 607.6776803731918],
      [964, -13.775786757469177, 514.5747689008713, 636.7591830044985, 178.00721488404088, 631.7180937677622],
      [962, -2.136163115501404, 516.117620408535, 631.3001222014427, 181.03700151992962, 624.6705019921064],
      [943, -9.834355771541595, 502.9086819887161, 618.2149788439274, 180.8434313929174, 615.2019365876913],
    ],
    samples: [
      [90, -0.40278875827789307, 0.5968249440193176, 0.31295642256736755],
      [897, 0.35927775502204895, 0.518312931060791, 0.1510176956653595],
      [1723, -0.43445414304733276, 0.5248032808303833, 0.08910620957612991],
    ],
  },
  'THI, gain 8': {
    updates: [
      [1180, 19.786421383731067, 613.2100552180782, 1445.5000281333923, 248.05879551451653, 1139.818627357483],
      [1192, 2.040809997357428, 622.1681226557121, 1460.2000284194946, 247.92343918513507, 1139.0996686071157],
      [1192, 20.207484176382422, 625.4539949242026, 1460.2000284194946, 256.5264945384115, 1141.1025237739086],
      [1193, 6.440014323219657, 620.2494637873024, 1461.4250284433365, 261.0684984670952, 1124.7997934669256],
    ],
    samples: [
      [85, 0.4997890889644623, 1.225000023841858, 0.2008151113986969],
      [903, -0.613707959651947, 1.225000023841858, 0.129979208111763],
      [1723, -0.4331148862838745, 1.225000023841858, 0.09395089000463486],
    ],
  },
};

function fieldSums(f: ColorField): { sums: FieldSums; coloured: number[] } {
  const sums: FieldSums = [0, 0, 0, 0, 0, 0];
  const coloured: number[] = [];
  for (let i = 0; i < f.vel.length; i++) {
    sums[5] += f.rawPower![i]!;
    const v = f.vel[i]!;
    if (!Number.isFinite(v)) continue;
    coloured.push(i);
    sums[0]++;
    sums[1] += v;
    sums[2] += Math.abs(v);
    sums[3] += f.power[i]!;
    sums[4] += f.variance[i]!;
  }
  return { sums, coloured };
}

test('at full power the colour field is the one HEAD formed: fundamental and THI, with persistence and blooming', () => {
  for (const harmonics of [false, true]) {
    for (const gainDb of [0, 8]) {
      const label = `${harmonics ? 'THI' : 'fundamental'}, gain ${gainDb}`;
      const ref = HEAD_FIELDS[label]!;
      // the field without a power and the field at full power both are HEAD's
      for (const signalPower of [undefined, 1]) {
        const acq: ColorAcquisition =
          signalPower === undefined ? { frequencyMHz: 2.5, harmonics } : { frequencyMHz: 2.5, harmonics, signalPower };
        const frame = pinFrame(acq);
        const settings = { ...PIN_SETTINGS, gainDb };
        const n = PIN_SPEC.lines * PIN_SPEC.samples;
        const buffers = [allocColorField(n), allocColorField(n)];
        let prev: ColorField | null = null;
        for (let u = 0; u < ref.updates.length; u++) {
          const field = buffers[u % 2]!;
          computeColorField(frame, settings, prev, (_i, li, si, s) => pinVelocity(li, si, s), field, acq, {
            realization: u + 1,
            seed: 2024,
          });
          const { sums, coloured } = fieldSums(field);
          const at = `${label}, power ${signalPower ?? 'absent'}, update ${u}`;
          assert.equal(sums[0], ref.updates[u]![0], `${at}: coloured samples`);
          for (let k = 1; k < sums.length; k++)
            assert.ok(close(sums[k]!, ref.updates[u]![k]!), `${at}: sum ${k} ${sums[k]} against HEAD ${ref.updates[u]![k]}`);
          if (u === ref.updates.length - 1) {
            const picked = [coloured[0]!, coloured[coloured.length >> 1]!, coloured[coloured.length - 1]!];
            picked.forEach((i, k) => {
              const [idx, vel, power, variance] = ref.samples[k]!;
              assert.equal(i, idx, `${at}: coloured sample ${k}`);
              assert.ok(
                close(field.vel[i]!, vel) && close(field.power[i]!, power) && close(field.variance[i]!, variance),
                `${at}: sample ${i} ${field.vel[i]} ${field.power[i]} ${field.variance[i]} against HEAD ${vel} ${power} ${variance}`,
              );
            });
          }
          prev = field;
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------------------------------------------------
// The power through the headroom

test('the headroom: 1 from the reference depth on, larger toward the probe and behind blood; full power uses none', () => {
  // the anchor holds at the reference frequency, the default probe's attenuation frequency, and moves as 1/f elsewhere
  assert.equal(COLOR_POWER_REF_FREQ_MHZ, attenuationFrequencyMHz(2.5, true));
  assert.equal(colorPowerRefDepthCm(COLOR_POWER_REF_FREQ_MHZ), COLOR_POWER_REF_DEPTH_CM);
  assert.ok(Math.abs(colorPowerRefDepthCm(2.5) - 14.4) < 1e-12);
  for (const f of [1.75, 2.5, attenuationFrequencyMHz(2.5, true), 4]) {
    const ref = colorPowerRefDepthCm(f);
    // a soft-tissue path (the transmission soft tissue leaves, or less): the calibration holds at and beyond R
    assert.ok(Math.abs(colorPowerHeadroom(1, ref, f) - 1) < 1e-12, `${f} MHz at ${ref} cm`);
    assert.equal(colorPowerHeadroom(0.65, ref + 3, f), 1);
    let last = 1;
    for (const r of [...new Set([ref - 2, ref - 5, 6, 2])].filter((d) => d > 0.5 && d < ref).sort((a, b) => b - a)) {
      const h = colorPowerHeadroom(1, r, f);
      assert.ok(h > last, `${f} MHz: headroom ${h} at ${r} cm, ${last} deeper`);
      // only the excess over the clipped relative transmission counts: 0.65 is a soft-tissue path too
      assert.equal(colorPowerHeadroom(0.65, r, f), h);
      // behind blood the echo is stronger than the calibration, which clips the relative transmission at 1, shows: the
      // excess of a two-way amplitude, squared into echo power
      assert.ok(Math.abs(colorPowerHeadroom(2.5, r, f) / h - 6.25) < 1e-9, `${f} MHz, ${r} cm: behind blood`);
      last = h;
    }
  }
  // at 2.5 MHz the echo power of soft tissue gains the two-way attenuation, 2.5 dB/cm (0.5 dB/cm/MHz each way), toward
  // the probe, as the 2D's echo amplitude does (the first model took the amplitude ratio for a power, 1.25 dB/cm, and
  // its colour receded twice as fast per dB as the 2D); the depth roll-off shows 0.22 dB/cm of it beyond 6 cm, so the
  // headroom is 14.6 dB at 8 cm and 29.1 dB at 2 cm
  const db = (r: number) => 10 * Math.log10(colorPowerHeadroom(1, r, 2.5));
  const slope = 10 * Math.log10(Math.exp(2 * 0.23 * 0.5 * 2.5));
  assert.ok(Math.abs(slope - 2.4972) < 1e-4, `${slope} dB/cm`);
  assert.ok(Math.abs(db(8) - 6.4 * (slope - 0.22)) < 0.01, `${db(8)} dB at 8 cm`);
  assert.ok(Math.abs(db(2) - (12.4 * slope - 8.4 * 0.22)) < 0.01, `${db(2)} dB at 2 cm`);
  assert.equal(colorDepthSnrFactor(5, 2.5), 1);
  // full power takes none of it, whatever the headroom; below it, the power up to the headroom
  for (const h of [1, 1.0000001, 3.7, 1e6]) assert.equal(colorSignalPowerAt(1, h), 1);
  assert.equal(colorSignalPowerAt(0.1, 1), 0.1);
  assert.equal(colorSignalPowerAt(0.1, 4), 0.4);
  assert.equal(colorSignalPowerAt(0.1, 20), 1);
});

test('a higher frequency never keeps more headroom: the penetration a lower frequency buys holds at every power', () => {
  // with the anchor at a fixed depth for every frequency, the near and mid-field headroom grew with the frequency, and a
  // lower power left more colour at 3.5 MHz than at 1.75 MHz, the reverse of what lowering the frequency is for
  const freqs = [1.5, 1.75, 2.5, 3, 3.5, 4.2, 5, 6];
  for (const r of [1, 2, 4, 6, 8, 10, 13, 16, 20]) {
    for (let k = 1; k < freqs.length; k++) {
      const lower = colorPowerHeadroom(1, r, freqs[k - 1]!);
      const higher = colorPowerHeadroom(1, r, freqs[k]!);
      assert.ok(higher <= lower, `${r} cm: ${freqs[k - 1]} MHz ${lower}, ${freqs[k]} MHz ${higher}`);
    }
  }
});

const ACQ: ColorAcquisition = { frequencyMHz: 2.5, harmonics: false };
const SPEC: PolarFrameSpec = { lines: 20, samples: 60, sectorRad: 1.2, depthCm: 16, focusCm: 8, elevationSamples: 1 };
const SETTINGS: ColorSettings = {
  ...DEFAULT_COLOR,
  boxThetaMinRad: -0.6,
  boxThetaMaxRad: 0.6,
  boxRMinCm: 0.5,
  boxRMaxCm: 15.5,
  scaleMps: 0.68,
  baselineShiftMps: 0,
  wallFilterMps: 0.2,
  gainDb: 0,
  persistence: 0,
  invert: false,
};
const BANDS = { near: [1, 5], mid: [5, 10], far: [10, 15] } as const;
type Band = keyof typeof BANDS;
const POWERS_DB = [0, -3, -6, -10, -14, -20];

/** Blood everywhere, `rel(r)` of the transmission soft tissue leaves at each depth. */
function bloodFrame(rel: (r: number) => number, acq: ColorAcquisition = ACQ) {
  const f = allocPolarFrame(SPEC);
  f.tissue.fill(Tissue.Blood);
  for (let li = 0; li < SPEC.lines; li++)
    for (let si = 0; si < SPEC.samples; si++) {
      const r = ((si + 0.5) / SPEC.samples) * SPEC.depthCm;
      f.transmission[li * SPEC.samples + si] = rel(r) * softTissueTransmission(r, acq.frequencyMHz, acq.harmonics);
    }
  return f;
}
/** 65 % of the soft-tissue transmission at every depth: a soft-tissue path (as the receiver-noise test of colorDoppler). */
const SOFT = bloodFrame(() => 0.65);
/** The same to 4 cm, then blood (0.18 dB/cm/MHz against soft tissue's 0.5): the far band behind a ventricle. */
const BEHIND_BLOOD = bloodFrame((r) => (r < 4 ? 0.65 : 0.65 * Math.exp(0.23 * (0.5 - 0.18) * 2.5 * (r - 4))));

interface Coverage {
  /** Share of the band's central cells that show colour, over 6 packet realizations. */
  coverage: Record<Band, number>;
  /** Mean write strength of the band's coloured cells. */
  strength: Record<Band, number>;
}

function form(
  frame: ReturnType<typeof bloodFrame>,
  powerDb: number,
  speed: number,
  dispersion: number,
  acq: ColorAcquisition = ACQ,
): Coverage {
  const out = allocColorField(SPEC.lines * SPEC.samples);
  const on = { near: 0, mid: 0, far: 0 };
  const cells = { near: 0, mid: 0, far: 0 };
  const strength = { near: 0, mid: 0, far: 0 };
  for (let realization = 1; realization <= 6; realization++) {
    computeColorField(
      frame,
      SETTINGS,
      null,
      (_i, _li, _si, sample) => {
        sample.v = speed;
        sample.disp = dispersion;
        sample.present = 1;
      },
      out,
      { ...acq, signalPower: 10 ** (powerDb / 10) },
      { realization, seed: 1313 },
    );
    for (let li = 4; li < SPEC.lines - 4; li++)
      for (let si = 0; si < SPEC.samples; si++) {
        const r = ((si + 0.5) / SPEC.samples) * SPEC.depthCm;
        for (const band of Object.keys(BANDS) as Band[]) {
          const [lo, hi] = BANDS[band];
          if (r < lo || r >= hi) continue;
          cells[band]++;
          const g = li * SPEC.samples + si;
          if (Number.isFinite(out.vel[g])) {
            on[band]++;
            strength[band] += out.power[g]!;
          }
        }
      }
  }
  const per = (f: (b: Band) => number) =>
    Object.fromEntries((Object.keys(BANDS) as Band[]).map((b) => [b, f(b)])) as Record<Band, number>;
  return { coverage: per((b) => on[b] / cells[b]), strength: per((b) => strength[b] / Math.max(1, on[b])) };
}

test('a lower transmit power thins the colour from the far end: monotone with power, the near field last', () => {
  // laminar inflow and a broadband aliasing jet, on a soft-tissue path
  for (const [speed, dispersion] of [
    [0.4, 0.05],
    [1.1, 0.53],
  ] as const) {
    const at = POWERS_DB.map((db) => form(SOFT, db, speed, dispersion));
    const [full] = at;
    const label = (k: number) => `${speed} m/s at ${POWERS_DB[k]} dB: ${JSON.stringify(at[k]!.coverage)}`;
    assert.ok(full!.coverage.near > 0.9 && full!.coverage.mid > 0.9 && full!.coverage.far > 0.75, label(0));
    for (let k = 1; k < at.length; k++) {
      const { coverage } = at[k]!;
      for (const band of Object.keys(BANDS) as Band[]) {
        // the same packets at a lower power: never more colour (a few cells of slack for the noise of a packet)
        assert.ok(coverage[band] <= at[k - 1]!.coverage[band] + 0.01, `${label(k)}: ${band} grew`);
      }
      // the far band loses its colour first, the near field last
      assert.ok(coverage.near >= coverage.mid - 0.01 && coverage.mid >= coverage.far - 0.01, `${label(k)}: depth order`);
    }
    const [, , minus6, minus10, minus14, minus20] = at;
    // −6 dB: the far band (10–15 cm, at and beyond the 14.4 cm where the calibration holds at 2.5 MHz) has thinned; the
    // near field has lost nothing and the mid-field next to nothing
    assert.ok(minus6!.coverage.far < 0.85 * full!.coverage.far, label(2));
    assert.ok(minus6!.coverage.near === full!.coverage.near && minus6!.coverage.mid > 0.95 * full!.coverage.mid, label(2));
    // what is left of the far band carries less echo power: the coloured share times its write strength falls (the
    // strength alone can hold, the cells that survive being those whose packets drew more power)
    assert.ok(
      minus6!.coverage.far * minus6!.strength.far < full!.coverage.far * full!.strength.far,
      `${speed} m/s: far ${full!.coverage.far}·${full!.strength.far} → ${minus6!.coverage.far}·${minus6!.strength.far}`,
    );
    // −10 dB: the far band has lost more than half of its colour where the near field keeps all of it (the first model
    // lost both together)
    assert.ok(minus10!.coverage.far < 0.5 * full!.coverage.far && minus10!.coverage.near > 0.95 * full!.coverage.near, label(3));
    // −14 dB: the far band is nearly gone; the mid-field, 5 to 10 dB more headroom, keeps most of its colour
    assert.ok(minus14!.coverage.far < 0.1 && minus14!.coverage.mid > 0.8 * full!.coverage.mid, label(4));
    // −20 dB: nothing beyond 10 cm, the mid-field thinned, the near field (25–30 dB of headroom) whole
    assert.equal(minus20!.coverage.far, 0, label(5));
    assert.ok(minus20!.coverage.mid < 0.6 * full!.coverage.mid, label(5));
    assert.ok(minus20!.coverage.near > 0.95 * full!.coverage.near, label(5));
  }
});

test('at a lower power a lower frequency keeps more colour, and harmonics, which attenuate more, less', () => {
  // the coloured share of 5–15 cm of uniform laminar flow on a soft-tissue path, at each power, by acquisition: ordered
  // as at full power, whatever the power (with a fixed anchor 3.5 MHz kept the most colour from −10 dB down)
  const share = (acq: ColorAcquisition, powerDb: number): number => {
    const { coverage } = form(bloodFrame(() => 0.65, acq), powerDb, 0.4, 0.05, acq);
    return (coverage.mid + coverage.far) / 2;
  };
  for (const powerDb of [0, -6, -10, -14, -20]) {
    const byFreq = [1.75, 2.5, 3.5].map((f) => share({ frequencyMHz: f, harmonics: false }, powerDb));
    const label = `${powerDb} dB: ${byFreq.map((c) => c.toFixed(3)).join(' ≥ ')}`;
    assert.ok(byFreq[0]! >= byFreq[1]! - 0.01 && byFreq[1]! >= byFreq[2]! - 0.01, label);
    const thi = share({ frequencyMHz: 2.5, harmonics: true }, powerDb);
    assert.ok(thi <= byFreq[1]! + 0.01, `${powerDb} dB: 2.5 MHz ${byFreq[1]}, with harmonics ${thi}`);
    if (powerDb === -14) assert.ok(byFreq[0]! > byFreq[2]! + 0.3, label);
  }
});

test('behind blood the echo keeps more headroom: the far band holds its colour down to a lower power', () => {
  // the echo behind 6–11 cm of blood is 5–9 dB stronger than on soft tissue; the calibration, which clips the relative
  // transmission at 1, shows 2 dB of it
  for (const [speed, dispersion] of [
    [0.4, 0.05],
    [1.1, 0.53],
  ] as const) {
    const soft = form(SOFT, -10, speed, dispersion).coverage.far;
    const blood = form(BEHIND_BLOOD, -10, speed, dispersion).coverage.far;
    assert.ok(blood > soft + 0.5, `${speed} m/s at −10 dB: far band ${soft} on soft tissue, ${blood} behind blood`);
  }
});
