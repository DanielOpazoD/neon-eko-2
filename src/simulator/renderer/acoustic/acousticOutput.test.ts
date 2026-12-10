import test from 'node:test';
import assert from 'node:assert/strict';
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { MMODE_PRF_HZ } from '../pulseTiming';
import { DEFAULT_ACQUISITION, type AcquisitionSettings } from '../types';
import {
  APERTURE_ELEVATION_CM,
  APERTURE_LATERAL_CM,
  bmodeComponent,
  bmodeEchoGain,
  clampPowerDb,
  componentOutput,
  DERATING_DB_PER_CM_MHZ,
  isptaAreaCm2,
  mlineComponent,
  POWER_DB_MIN,
  PULSED_MAX_CYCLES,
  PULSED_MIN_CYCLES,
  pulsedBurstS,
  relativeDrive,
  scanCoverage,
  TI_DESIGN_MAX,
  TRACK3_ISPTA3_MW_PER_CM2,
  TRACK3_MI_MAX,
  type TransmitComponent,
} from './acousticOutput';
import { beamHalfWidthCm, ELEVATION_FOCUS_CM, sliceHalfWidthCm } from './acoustics';

const settings = (patch: Partial<AcquisitionSettings> = {}): AcquisitionSettings => ({ ...DEFAULT_ACQUISITION, ...patch });
const near = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;

test('the default 2D console reads the indices of an adult cardiac phased array at full power', () => {
  const out = componentOutput(bmodeComponent(settings()));
  assert.ok(out.mi >= 1.3 && out.mi <= 1.5, `MI ${out.mi}`);
  assert.ok(out.tis >= 0.6 && out.tis <= 1.0, `TIS ${out.tis}`);
  // a scanned beam: bone and soft tissue read alike at the surface
  assert.equal(out.tib, out.tis);
  assert.ok(out.miDepthCm > 6.5 && out.miDepthCm < 9.5, `MI at ${out.miDepthCm} cm, focus at 9 cm`);
  assert.equal(out.limited, false);
  assert.ok(out.isptaMWcm2 < TRACK3_ISPTA3_MW_PER_CM2);
});

test('power scales the pressure: MI with the drive, the thermal indices and intensity with its square', () => {
  const full = componentOutput(bmodeComponent(settings()));
  const low = componentOutput(bmodeComponent(settings({ powerDb: -6 })));
  const k = Math.pow(10, -6 / 20);
  assert.ok(near(low.mi / full.mi, k, 1e-9));
  assert.ok(near(low.tis / full.tis, k * k, 1e-9));
  assert.ok(near(low.isptaMWcm2 / full.isptaMWcm2, k * k, 1e-9));
  assert.ok(near(low.powerMW / full.powerMW, k * k, 1e-9));
  assert.equal(clampPowerDb(undefined), 0);
  assert.equal(clampPowerDb(-40), POWER_DB_MIN);
  assert.equal(clampPowerDb(3), 0);
});

test('a shallow focus and a low frequency raise the MI; the output limits hold it at 1.9', () => {
  const at = (patch: Partial<AcquisitionSettings>) => componentOutput(bmodeComponent(settings(patch)));
  assert.ok(at({ focusCm: 4 }).mi > at({ focusCm: 14 }).mi + 0.2, 'less tissue to attenuate before a shallow focus');
  assert.ok(at({ frequencyMHz: 3.5 }).mi < at({}).mi, 'attenuation and √f lower the MI of a higher frequency');
  const low = at({ frequencyMHz: 1.5 });
  assert.equal(low.limited, true);
  assert.deepEqual(low.limitedBy, ['mi']);
  assert.ok(near(low.mi, TRACK3_MI_MAX, 1e-9));
  // the console's own power is not a limit: below the drive the MI allows, nothing is listed
  const quiet = at({ frequencyMHz: 1.5, powerDb: -6 });
  assert.equal(quiet.limited, false);
  assert.deepEqual(quiet.limitedBy, []);
});

test('a deeper image fires fewer pulses per second: lower TIS, same MI', () => {
  const shallow = componentOutput(bmodeComponent(settings({ depthCm: 12 })));
  const deep = componentOutput(bmodeComponent(settings({ depthCm: 24 })));
  assert.ok(deep.tis < shallow.tis * 0.75, `${deep.tis} vs ${shallow.tis}`);
  assert.ok(near(deep.mi, shallow.mi, 1e-9));
  // the sector only spreads the same pulses: its width changes the frame rate, not the power at the surface
  const narrow = componentOutput(bmodeComponent(settings({ sectorDeg: 40 })));
  assert.ok(near(narrow.tis, componentOutput(bmodeComponent(settings())).tis, 1e-9));
  assert.ok(narrow.isptaMWcm2 > componentOutput(bmodeComponent(settings())).isptaMWcm2, 'a narrower sweep dwells longer');
});

test('a stationary line heats bone at its focus more than soft tissue: TIB above TIS', () => {
  const m = componentOutput(mlineComponent(settings()));
  assert.ok(m.tib > m.tis, `TIB ${m.tib} vs TIS ${m.tis}`);
  const pulsed: TransmitComponent = {
    kind: 'pulsed',
    frequencyMHz: 2.5,
    focusCm: 12,
    pulsesPerS: 0.75 * 6494,
    pulseS: pulsedBurstS(0.4, 2.5),
    scanRad: 0,
    apertureShare: 1,
    powerDb: 0,
  };
  const pw = componentOutput(pulsed);
  assert.ok(pw.tib > pw.tis);
  assert.ok(pw.mi > 0.3 && pw.mi < 0.7, `PW MI ${pw.mi}`);
  // a longer gate is a longer burst: more energy at the same peak pressure
  const longGate = componentOutput({ ...pulsed, pulseS: pulsedBurstS(1.0, 2.5) });
  assert.ok(longGate.tis > pw.tis * 1.5 || longGate.limited);
  assert.ok(longGate.mi <= pw.mi + 1e-12);
  // a continuous wave carries little pressure but radiates all the time
  const cw = componentOutput({
    kind: 'cw',
    frequencyMHz: 2.5,
    focusCm: 12,
    pulsesPerS: 0,
    pulseS: 0,
    continuousShare: 0.75,
    scanRad: 0,
    apertureShare: 0.5,
    powerDb: 0,
  });
  assert.ok(cw.mi < 0.2, `CW MI ${cw.mi}`);
  assert.ok(cw.tis > 1, `CW TIS ${cw.tis}`);
});

test('the drive never passes the Track 3 limits, whatever the 2D console', () => {
  for (const frequencyMHz of [1.5, 2, 2.5, 3.5, 5])
    for (const focusCm of [2, 4, 8, 12, 20])
      for (const depthCm of [6, 12, 20, 30]) {
        if (focusCm > depthCm) continue;
        for (const harmonics of [true, false]) {
          const s = settings({ frequencyMHz, focusCm, depthCm, harmonics });
          for (const c of [bmodeComponent(s), mlineComponent(s)]) {
            const out = componentOutput(c);
            assert.ok(out.mi <= TRACK3_MI_MAX + 1e-9, `MI ${out.mi} at ${frequencyMHz} MHz, focus ${focusCm}`);
            assert.ok(out.isptaMWcm2 <= TRACK3_ISPTA3_MW_PER_CM2 + 1e-6);
            assert.ok(Math.max(out.tis, out.tib) <= TI_DESIGN_MAX + 1e-9);
            assert.equal(out.limited, out.limitedBy.length > 0);
          }
        }
      }
});

test('power changes the echo, not the noise: full power leaves the images as calibrated', () => {
  assert.equal(bmodeEchoGain(settings()), 1);
  assert.equal(bmodeEchoGain(settings({ powerDb: undefined })), 1);
  const k = Math.pow(10, -6 / 20);
  // fundamental: the echo follows the transmitted pressure; harmonics: its square (second-harmonic generation)
  assert.ok(near(bmodeEchoGain(settings({ powerDb: -6, harmonics: false })), k, 1e-9));
  assert.ok(near(bmodeEchoGain(settings({ powerDb: -6, harmonics: true })), k * k, 1e-9));
  // where the limits already lower the full drive, a small reduction takes nothing more off
  const limited = settings({ frequencyMHz: 1.5, harmonics: false });
  assert.equal(relativeDrive(bmodeComponent({ ...limited, powerDb: -1 })), 1);
  const fullDrive = componentOutput(bmodeComponent(limited)).drive;
  assert.ok(near(bmodeEchoGain({ ...limited, powerDb: -6 }), k / fullDrive, 1e-9));
});

test('a pulsed Doppler burst forms half the sample volume, between PULSED_MIN_CYCLES and PULSED_MAX_CYCLES', () => {
  // matched to the receive gate, the burst lasts SV / c: 6.5 cycles for the default 4 mm at 2.5 MHz
  assert.ok(near(pulsedBurstS(0.4, 2.5), 0.004 / SPEED_OF_SOUND_MPS, 1e-15));
  assert.ok(near(pulsedBurstS(0.05, 2.5), PULSED_MIN_CYCLES / 2.5e6, 1e-15));
  // the 15 mm sample volume: 16 cycles, no longer the 49 of a burst spanning it all
  assert.ok(near(pulsedBurstS(1.5, 2.5), PULSED_MAX_CYCLES / 2.5e6, 1e-15));
  assert.ok(near(pulsedBurstS(1.5, 5), PULSED_MAX_CYCLES / 5e6, 1e-15));
  assert.ok(PULSED_MAX_CYCLES >= 16 && PULSED_MAX_CYCLES <= 20);
  let previous = 0;
  for (let sv = 0.05; sv <= 1.5 + 1e-9; sv += 0.05) {
    const burst = pulsedBurstS(sv, 2.5);
    assert.ok(burst >= previous, 'a longer gate never shortens the burst');
    previous = burst;
  }
});

test('a swept beam leaves at a point the energy width of its Gaussian profile over the arc it sweeps', () => {
  const z = 10;
  const focus = 9;
  const scanRad = 1.4;
  const w = beamHalfWidthCm(z, focus);
  const arc = z * scanRad;
  // time average of the intensity profile exp(−2x²/w²) while the beam crosses the arc at constant speed
  const n = 200000;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const x = -arc / 2 + ((i + 0.5) * arc) / n;
    sum += Math.exp((-2 * x * x) / (w * w));
  }
  assert.ok(Math.abs(scanCoverage(z, focus, scanRad) / (sum / n) - 1) < 1e-6);
  // near the face the lines overlap; a stationary beam stays put
  assert.equal(scanCoverage(0.1, focus, 0.05), 1);
  assert.equal(scanCoverage(z, focus, 0), 1);
});

test('the M-mode line fires MMODE_PRF_HZ pulses whatever the image depth', () => {
  for (const depthCm of [6, 10, 16, 24, 30])
    assert.equal(mlineComponent(settings({ depthCm, focusCm: 4 })).pulsesPerS, MMODE_PRF_HZ);
  // its heating no longer follows the image depth (TIB 4.8 at 6 cm when it fired with the line time)
  const shallow = componentOutput(mlineComponent(settings({ depthCm: 6, focusCm: 4 })));
  const deep = componentOutput(mlineComponent(settings({ depthCm: 16, focusCm: 4 })));
  assert.equal(shallow.tib, deep.tib);
  const line = componentOutput(mlineComponent(settings()));
  assert.ok(line.tib > 0.3 && line.tib < 0.6, `M-line TIB ${line.tib}`);
  assert.ok(line.isptaMWcm2 > 60 && line.isptaMWcm2 < 100, `M-line I_SPTA.3 ${line.isptaMWcm2}`);
});

test('I_SPTA.3 is searched from the face: a focus shallower than the break point concentrates it there', () => {
  const pulsed = (focusCm: number): TransmitComponent => ({
    kind: 'pulsed',
    frequencyMHz: 2.5,
    focusCm,
    pulsesPerS: 1000,
    pulseS: pulsedBurstS(1.5, 2.5),
    scanRad: 0,
    apertureShare: 1,
    powerDb: 0,
  });
  // focused at 1 cm, inside the break point (2.3 cm): the beam is narrowest, and its intensity greatest, at the focus
  const out = componentOutput(pulsed(1));
  assert.equal(out.limited, false);
  const ita3 = (z: number) =>
    (out.powerMW * Math.pow(10, (-DERATING_DB_PER_CM_MHZ * 2.5 * z) / 10)) /
    ((Math.PI / 2) * beamHalfWidthCm(z, 1) * sliceHalfWidthCm(z));
  const breakPointCm = 1.5 * Math.sqrt((4 * APERTURE_LATERAL_CM * APERTURE_ELEVATION_CM) / Math.PI);
  assert.ok(breakPointCm > 2);
  assert.ok(ita3(1) > ita3(breakPointCm) * 1.3, 'a search from the break point would miss the focus');
  assert.ok(out.isptaMWcm2 >= ita3(1) * (1 - 1e-9), `I_SPTA.3 ${out.isptaMWcm2} vs ${ita3(1)} at the focus`);
  // and the limiter holds it to its budget
  const held = componentOutput(pulsed(1), out.isptaMWcm2 / 2);
  assert.equal(held.limited, true);
  assert.deepEqual(held.limitedBy, ['ispta']);
  assert.ok(near(held.isptaMWcm2, out.isptaMWcm2 / 2, 1e-9));
  // a budget is taken within [0, 720] mW/cm²
  const loud = { ...pulsed(1), pulsesPerS: 10000 };
  assert.ok(near(componentOutput(loud, 1e6).isptaMWcm2, TRACK3_ISPTA3_MW_PER_CM2, 1e-9));
  assert.equal(componentOutput(loud, -5).drive, 0);
  assert.deepEqual(componentOutput(loud, -5).limitedBy, ['ispta']);
});

test('I_SPTA.3 starts at the P/A of the face: while the beam converges it crosses no less than the aperture cone', () => {
  const apertureCm2 = APERTURE_LATERAL_CM * APERTURE_ELEVATION_CM;
  for (const focusCm of [1, 2, 4, 9, 16, 30]) {
    // the whole aperture at the face, never less than the Gaussian energy area, and the waist from the nearer focus on
    assert.equal(isptaAreaCm2(0, focusCm, apertureCm2), apertureCm2);
    for (let k = 1; k <= 240; k++) {
      const z = k / 10;
      const gaussian = (Math.PI / 2) * beamHalfWidthCm(z, focusCm) * sliceHalfWidthCm(z);
      const area = isptaAreaCm2(z, focusCm, apertureCm2);
      assert.ok(area >= gaussian, `${z} cm, focus ${focusCm}`);
      if (z >= Math.min(Math.max(1, focusCm), ELEVATION_FOCUS_CM)) assert.equal(area, gaussian);
    }
  }
  // the default 2D: the lines overlap in front of the face, which the power leaves through the whole aperture. The
  // Gaussian section alone read 2.4 times the face's own P/A there (127 mW/cm²), more than the focus ever reaches.
  const out = componentOutput(bmodeComponent(settings()));
  const faceMWcm2 = out.powerMW / apertureCm2;
  assert.ok(out.isptaMWcm2 >= faceMWcm2 && out.isptaMWcm2 <= 1.1 * faceMWcm2, `${out.isptaMWcm2} vs P/A ${faceMWcm2}`);
  const wide = componentOutput(bmodeComponent(settings({ frequencyMHz: 5, depthCm: 12, sectorDeg: 100, focusCm: 2 })));
  assert.ok(wide.isptaMWcm2 <= 1.2 * (wide.powerMW / apertureCm2), `5 MHz, 100°: ${wide.isptaMWcm2}`);
  // past the break point too, while the beam still converges: a 5 MHz line focused at 16 cm keeps the P/A of its face
  // (0.98 of it), where the Gaussian section alone put 1.6 times it just past the break point
  const deep = componentOutput(mlineComponent(settings({ frequencyMHz: 5, depthCm: 16, focusCm: 16 })));
  assert.ok(deep.isptaMWcm2 <= 1.05 * (deep.powerMW / apertureCm2), `5 MHz line, focus 16: ${deep.isptaMWcm2}`);
  // a 2 cm focus inside the break point still concentrates the beam: at 1.5 MHz its I_SPTA.3 reaches twice the face's,
  // and the MI alone holds the drive (the near-face reading held it to the I_SPTA.3 limit, 0.3 dB lower)
  const shallow = componentOutput(bmodeComponent(settings({ frequencyMHz: 1.5, depthCm: 6, sectorDeg: 30, focusCm: 2 })));
  assert.ok(shallow.isptaMWcm2 > 2 * (shallow.powerMW / apertureCm2));
  assert.deepEqual(shallow.limitedBy, ['mi']);
});

test('the thermal indices stop at the design ceiling of 6, which the components share like the I_SPTA.3', () => {
  // the pulsed Doppler of HPRF at 5 MHz: a 7 cm gate at 25.8 kHz read TIB 7.9 under the Track 3 limits alone
  const hprf: TransmitComponent = {
    kind: 'pulsed',
    frequencyMHz: 5,
    focusCm: 7,
    pulsesPerS: 0.75 * 25839,
    pulseS: pulsedBurstS(0.8, 5),
    scanRad: 0,
    apertureShare: 1,
    powerDb: 0,
  };
  const out = componentOutput(hprf);
  assert.deepEqual(out.limitedBy, ['ti']);
  assert.ok(near(Math.max(out.tis, out.tib), TI_DESIGN_MAX, 1e-9), `TIS ${out.tis}, TIB ${out.tib}`);
  assert.ok(out.mi < TRACK3_MI_MAX && out.isptaMWcm2 < TRACK3_ISPTA3_MW_PER_CM2);
  // in a combined mode it takes what the components before it leave
  const shared = componentOutput(hprf, TRACK3_ISPTA3_MW_PER_CM2, 2.5);
  assert.ok(near(Math.max(shared.tis, shared.tib), 2.5, 1e-9));
  assert.ok(near(shared.mi / out.mi, shared.drive / out.drive, 1e-12), 'one drive for every index');
  // a TI budget is taken within [0, TI_DESIGN_MAX]
  assert.equal(componentOutput(hprf, TRACK3_ISPTA3_MW_PER_CM2, 1e6).drive, out.drive);
  assert.equal(componentOutput(hprf, TRACK3_ISPTA3_MW_PER_CM2, -1).drive, 0);
  // limits reached together are listed together, in the console's order
  const lowF = bmodeComponent(settings({ frequencyMHz: 1.5, harmonics: false }));
  const miHeld = componentOutput(lowF);
  assert.deepEqual(miHeld.limitedBy, ['mi']);
  assert.deepEqual(componentOutput(lowF, TRACK3_ISPTA3_MW_PER_CM2, miHeld.tis).limitedBy, ['mi', 'ti']);
  // lowering the power takes off only what lies below the ceiling's drive, as the images see it
  assert.ok(Math.pow(10, -0.5 / 20) > out.drive);
  assert.equal(relativeDrive({ ...hprf, powerDb: -0.5 }), 1);
  assert.deepEqual(componentOutput({ ...hprf, powerDb: -0.5 }).limitedBy, ['ti']);
  assert.ok(near(relativeDrive({ ...hprf, powerDb: -10 }), Math.pow(10, -10 / 20) / out.drive, 1e-12));
  assert.deepEqual(componentOutput({ ...hprf, powerDb: -10 }).limitedBy, []);
});

