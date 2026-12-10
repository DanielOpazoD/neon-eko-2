import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_COLOR, type ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import {
  DEFAULT_SPECTRAL,
  spectralDefaultsFor,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import {
  bmodeEchoGain,
  clampPowerDb,
  OUTPUT_LIMITS,
  TI_DESIGN_MAX,
  TRACK3_ISPTA3_MW_PER_CM2,
  TRACK3_MI_MAX,
} from '@/simulator/renderer/acoustic/acousticOutput';
import { acquisitionFrameRate } from '@/simulator/renderer/frameRate';
import {
  bmodeTimeShare,
  DUPLEX_BMODE_SHARE,
  lineTimeS,
  MMODE_PRF_HZ,
  mlineTimeShare,
} from '@/simulator/renderer/pulseTiming';
import {
  DEFAULT_ACQUISITION,
  type AcquisitionSettings,
  type ImagingModality,
} from '@/simulator/renderer/types';
import { acquisitionLimits, constrainAcquisition } from './acquisitionInput';
import {
  acquisitionOutput,
  colorSignalPowerGain,
  dopplerSignalPowerGain,
  transmitComponents,
  type AcquisitionOutput,
} from './acousticOutputModes';
import { MMODE_PRF_HZ as STRIP_MMODE_PRF_HZ } from './mmodeStrip';

function input(
  modality: ImagingModality,
  patch: {
    settings?: Partial<AcquisitionSettings>;
    color?: Partial<ColorSettings>;
    spectral?: Partial<SpectralSettings>;
    gateDepthCm?: number;
  } = {},
) {
  return {
    modality,
    settings: { ...DEFAULT_ACQUISITION, ...patch.settings },
    color: { ...DEFAULT_COLOR, ...patch.color },
    spectral: { ...DEFAULT_SPECTRAL, ...patch.spectral },
    gateDepthCm: patch.gateDepthCm ?? 12,
  };
}

const near = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;

/**
 * The output limits as the console shows them: every part within its budgets and the acquisition within MI 1.9,
 * 720 mW/cm² and the TI ceiling; a part is limited exactly when it transmits less than the console asks, and then lists
 * the limits it sits at (only those), the acquisition all of them in OUTPUT_LIMITS order.
 */
function assertLimitsHold(out: AcquisitionOutput, inp: ReturnType<typeof input>, tag: string) {
  for (const p of out.parts) {
    const powerDb = p.kind === 'pulsed' || p.kind === 'cw' ? inp.spectral.powerDb : inp.settings.powerDb;
    const cut = p.drive < Math.pow(10, clampPowerDb(powerDb) / 20) * (1 - 1e-9);
    assert.equal(p.limited, cut, `${tag}: ${p.label} limited`);
    assert.equal(p.limitedBy.length > 0, cut, `${tag}: ${p.label} limited by [${p.limitedBy.join(', ')}]`);
    const at = {
      mi: [p.mi, TRACK3_MI_MAX],
      ispta: [p.isptaMWcm2, p.budget.isptaMWcm2],
      ti: [Math.max(p.tis, p.tib), p.budget.ti],
    } as const;
    for (const limit of OUTPUT_LIMITS) {
      const [value, bound] = at[limit];
      assert.ok(value <= bound * (1 + 1e-9) + 1e-12, `${tag}: ${p.label} ${limit} ${value} over ${bound}`);
      if (p.limitedBy.includes(limit)) assert.ok(value >= bound * (1 - 1e-6), `${tag}: ${p.label} short of ${limit}`);
      else if (p.limited) assert.ok(value < bound * (1 - 1e-12), `${tag}: ${p.label} at ${limit}, not listed`);
    }
  }
  assert.equal(out.limited, out.limitedBy.length > 0, tag);
  assert.deepEqual(
    out.limitedBy,
    OUTPUT_LIMITS.filter((limit) => out.parts.some((p) => p.limitedBy.includes(limit))),
    tag,
  );
  assert.ok(out.mi <= TRACK3_MI_MAX + 1e-9, `${tag}: MI ${out.mi}`);
  assert.ok(out.isptaMWcm2 <= TRACK3_ISPTA3_MW_PER_CM2 + 1e-6, `${tag}: I_SPTA.3 ${out.isptaMWcm2}`);
  assert.ok(out.tis <= TI_DESIGN_MAX + 1e-9 && out.tib <= TI_DESIGN_MAX + 1e-9, `${tag}: TIS ${out.tis}, TIB ${out.tib}`);
}

test('combined modes show the largest MI and add the thermal indices of their components', () => {
  // colour M-mode transmits three components: its 2D, the grey M-mode line and the colour packets along that line
  // (it listed two while the grey line went uncounted)
  const partsOf = { color: 2, 'm-mode': 2, cmm: 3, pw: 2, tdi: 2, cw: 2 } as const;
  for (const modality of ['color', 'm-mode', 'cmm', 'pw', 'tdi', 'cw'] as const) {
    const out = acquisitionOutput(input(modality));
    assert.equal(out.parts.length, partsOf[modality], modality);
    assert.equal(out.mi, Math.max(...out.parts.map((p) => p.mi)));
    assert.ok(Math.abs(out.tis - out.parts.reduce((s, p) => s + p.tis, 0)) < 1e-12);
    assert.ok(Math.abs(out.tib - out.parts.reduce((s, p) => s + p.tib, 0)) < 1e-12);
    assert.ok(Math.abs(out.isptaMWcm2 - out.parts.reduce((s, p) => s + p.isptaMWcm2, 0)) < 1e-9);
  }
  assert.deepEqual(
    acquisitionOutput(input('cmm')).parts.map((p) => p.kind),
    ['bmode', 'mline', 'colorLine'],
  );
  const twoD = acquisitionOutput(input('2d'));
  assert.equal(twoD.parts.length, 1);
  assert.equal(twoD.stationary, false);
});

test('Doppler heats more than 2D, and spectral Doppler most at the bone of its focus', () => {
  const twoD = acquisitionOutput(input('2d'));
  const color = acquisitionOutput(input('color'));
  const pw = acquisitionOutput(input('pw'));
  const cw = acquisitionOutput(input('cw', { spectral: { scaleMps: 4 } }));
  assert.ok(color.tis > twoD.tis, `colour TIS ${color.tis} vs 2D ${twoD.tis}`);
  assert.ok(pw.tis > twoD.tis && cw.tis > twoD.tis);
  assert.ok(pw.stationary && pw.tib > pw.tis, `PW TIB ${pw.tib} vs TIS ${pw.tis}`);
  assert.ok(pw.tib >= 2 && pw.tib <= 4.5, `PW TIB ${pw.tib}`);
  const cwDoppler = cw.parts.find((p) => p.kind === 'cw')!;
  assert.ok(cwDoppler.mi < 0.15, `CW MI ${cwDoppler.mi}`);
  // tissue Doppler listens at a low PRF: few pulses, little heating
  const tdi = acquisitionOutput(input('tdi', { spectral: { scaleMps: 0.2 } }));
  assert.ok(tdi.tis < pw.tis * 0.6);
});

test('the default console at the 9 cm gate reads the indices of an adult cardiac scanner', () => {
  const at = (modality: ImagingModality) =>
    acquisitionOutput(
      input(modality, {
        spectral: modality === 'pw' || modality === 'tdi' || modality === 'cw' ? spectralDefaultsFor(modality) : {},
        gateDepthCm: 9,
      }),
    );
  const mmode = at('m-mode');
  assert.ok(mmode.tib >= 0.4 && mmode.tib <= 1.2, `M-mode TIB ${mmode.tib}`);
  const color = at('color');
  assert.ok(color.tis >= 0.9 && color.tis <= 1.3, `colour TIS ${color.tis}`);
  const pw = at('pw');
  const pwDoppler = pw.parts.find((p) => p.kind === 'pulsed')!;
  assert.ok(pwDoppler.mi >= 0.3 && pwDoppler.mi <= 0.65, `PW MI ${pwDoppler.mi}`);
  assert.ok(pw.tib >= 2 && pw.tib <= 3, `PW TIB ${pw.tib}`);
  const cw = at('cw');
  assert.ok(cw.parts.find((p) => p.kind === 'cw')!.mi < 0.15);
  assert.ok(cw.tis >= 1 && cw.tis <= 1.7, `CW TIS ${cw.tis}`);
  assert.ok(at('tdi').tis < pw.tis * 0.5, 'tissue Doppler heats well below PW');
  for (const modality of ['2d', 'color', 'm-mode', 'cmm', 'pw', 'tdi', 'cw'] as const) {
    assert.equal(at(modality).limited, false, modality);
    assert.deepEqual(at(modality).limitedBy, [], modality);
  }
});

test('a higher PRF (scale) or a longer gate raises the pulsed Doppler output', () => {
  const pwAt = (spectral: Partial<SpectralSettings>) =>
    acquisitionOutput(input('pw', { spectral })).parts.find((p) => p.kind === 'pulsed')!;
  // both scales within what a 12 cm gate allows (±0.86 m/s)
  const base = pwAt({ scaleMps: 0.4 });
  assert.ok(pwAt({ scaleMps: 0.8 }).tis > base.tis * 1.6);
  assert.ok(pwAt({ scaleMps: 0.4, gateLengthCm: 1.0 }).tis > base.tis * 1.6);
});

test('long sample volumes, shallow gates and high PRFs stay within what a cardiac output table allows', () => {
  // the default console without HPRF: under TIB 6 before any ceiling acts
  for (let gateDepthCm = 1; gateDepthCm <= 16; gateDepthCm++)
    for (const gateLengthCm of [0.1, 0.4, 1.0, 1.5])
      for (const scaleMps of [0.3, 1, 2.5]) {
        const out = acquisitionOutput(input('pw', { spectral: { gateLengthCm, scaleMps }, gateDepthCm }));
        const pw = out.parts[1]!;
        const tag = `gate ${gateDepthCm} cm, SV ${gateLengthCm} cm, ${scaleMps} m/s`;
        assert.ok(out.tib < 6 && out.tis < 3, `${tag}: TIS ${out.tis}, TIB ${out.tib}`);
        assert.ok(!out.limitedBy.includes('ti'), tag);
        assert.ok(pw.powerMW < 300, `${tag}: W0 ${pw.powerMW} mW`);
      }
  // a 15 mm sample volume at a 1 cm gate: the I_SPTA.3 at the shallow focus holds the drive (it reached 810 mW, TIB 12.8)
  const shallow = acquisitionOutput(input('pw', { spectral: { gateLengthCm: 1.5, scaleMps: 2.5 }, gateDepthCm: 1 }));
  assert.equal(shallow.limited, true);
  assert.deepEqual(shallow.limitedBy, ['ispta']);
  assert.ok(shallow.parts[1]!.powerMW < 250 && shallow.tib < 4, `W0 ${shallow.parts[1]!.powerMW}, TIB ${shallow.tib}`);
  // every Doppler console the controls reach: 1.5–5 MHz, 6–30 cm, gates to the image depth, 1–15 mm, the scales of
  // each mode with HPRF on and off, at full and lowered Doppler power. Under the Track 3 limits alone HPRF read TIB 8.3
  // (3 MHz, 30 cm, 15 cm gate, 10 mm, 1.74 m/s), TIS 6.2 and 543 mW (5 MHz, 10 cm, 7 cm gate, 8 mm, 1.99 m/s); the TI
  // design ceiling now holds the burst, and the TIs it leaves fill 6 at full power
  const scales = {
    pw: [[0.3, false], [1, false], [2.5, false], [0.3, true], [1.75, true], [2.5, true], [3.2, true]],
    tdi: [[0.1, false], [0.4, false]],
    cw: [[0.3, false], [7, false]],
  } as const;
  let held = 0;
  for (const modality of ['pw', 'tdi', 'cw'] as const)
    for (const frequencyMHz of [1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
      for (const depthCm of [6, 10, 16, 24, 30])
        for (const gateDepthCm of [1, 2, 3, 5, 7, 9, 12, 15, 20, 25, 30].filter((g) => g <= depthCm))
          for (const gateLengthCm of modality === 'cw' ? [0.4] : [0.1, 0.4, 0.8, 1.5])
            for (const [scaleMps, hprf] of scales[modality])
              for (const powerDb of [0, -2]) {
                const inp = constrainAcquisition(
                  input(modality, {
                    settings: { frequencyMHz, depthCm, focusCm: Math.min(9, depthCm) },
                    spectral: { ...spectralDefaultsFor(modality), gateLengthCm, scaleMps, hprf, powerDb },
                    gateDepthCm,
                  }),
                );
                const out = acquisitionOutput(inp);
                const tag = `${modality} ${frequencyMHz} MHz, ${depthCm} cm, gate ${gateDepthCm}/${gateLengthCm} cm, ${scaleMps} m/s${hprf ? ' HPRF' : ''}, ${powerDb} dB`;
                assertLimitsHold(out, inp, tag);
                const doppler = out.parts[1]!;
                // the Doppler takes what the 2D leaves of the ceiling (the 2D's TIS and TIB alike)
                assert.ok(near(doppler.budget.ti, TI_DESIGN_MAX - out.parts[0]!.tis, 1e-12), tag);
                if (powerDb === 0 && doppler.limitedBy.includes('ti')) {
                  held++;
                  assert.ok(near(Math.max(out.tis, out.tib), TI_DESIGN_MAX, 1e-9), `${tag}: ${out.tis}, ${out.tib}`);
                }
              }
  assert.ok(held > 100, `the ceiling holds ${held} of the consoles`);
  const worst = acquisitionOutput(
    input('pw', {
      settings: { frequencyMHz: 3, depthCm: 30 },
      spectral: { hprf: true, gateLengthCm: 1.0, scaleMps: 1.74 },
      gateDepthCm: 15,
    }),
  );
  assert.deepEqual(worst.limitedBy, ['ti']);
  assert.ok(near(worst.tib, TI_DESIGN_MAX, 1e-9), `TIB ${worst.tib}`);
});

test('no acquisition passes the Track 3 limits, and the spectral power reaches the Doppler signal alone', () => {
  for (const modality of ['2d', 'color', 'm-mode', 'cmm', 'pw', 'tdi', 'cw'] as const)
    for (const frequencyMHz of [1.5, 2.5, 4])
      for (const gateDepthCm of [3, 8, 14])
        for (const gateLengthCm of [0.2, 1.5])
          for (const scaleMps of [0.3, 1.5]) {
            const inp = input(modality, {
              settings: { frequencyMHz, focusCm: Math.min(16, gateDepthCm) },
              spectral: { gateLengthCm, scaleMps, hprf: true },
              gateDepthCm,
            });
            const out = acquisitionOutput(inp);
            for (const p of out.parts) {
              assert.ok(p.mi <= TRACK3_MI_MAX + 1e-9, `${modality} ${p.label} MI ${p.mi}`);
              assert.ok(p.isptaMWcm2 <= TRACK3_ISPTA3_MW_PER_CM2 + 1e-6, `${modality} ${p.label} I ${p.isptaMWcm2}`);
            }
            assertLimitsHold(out, inp, `${modality} ${frequencyMHz} MHz, gate ${gateDepthCm}/${gateLengthCm}, ${scaleMps}`);
          }
  assert.equal(dopplerSignalPowerGain(input('pw')), 1);
  assert.equal(dopplerSignalPowerGain(input('2d', { spectral: { powerDb: -10 } })), 1);
  const pw = input('pw', { spectral: { powerDb: -10, scaleMps: 0.6 } });
  assert.ok(Math.abs(dopplerSignalPowerGain(pw) - 0.1) < 1e-9);
  // the 2D power leaves the Doppler indices alone, and the Doppler power the 2D ones
  const quiet = acquisitionOutput(pw);
  const loud = acquisitionOutput(input('pw', { spectral: { scaleMps: 0.6 } }));
  assert.equal(quiet.parts[0]!.mi, loud.parts[0]!.mi);
  assert.ok(quiet.parts[1]!.tis < loud.parts[1]!.tis * 0.11);
});

test('the I_SPTA.3 of a combined mode, summed over its components, never passes the Track 3 limit', () => {
  let filled = 0;
  for (const modality of ['2d', 'color', 'm-mode', 'cmm', 'pw', 'tdi', 'cw'] as const)
    for (const frequencyMHz of [1.5, 2.5, 5])
      for (const depthCm of [6, 16, 24])
        for (const focusCm of [2, 9].filter((f) => f <= depthCm))
          for (const gateDepthCm of [1, 3, 9, 15].filter((g) => g <= depthCm))
            for (const gateLengthCm of [0.1, 1.5])
              for (const [scaleMps, hprf] of [
                [0.3, false],
                [2.5, true],
              ] as const)
                for (const color of [
                  {},
                  { boxThetaMinRad: -0.04, boxThetaMaxRad: 0.04, boxRMinCm: 1, boxRMaxCm: 4, scaleMps: 1.2 },
                ])
                  for (const powerDb of [0, -6]) {
                    const inp = input(modality, {
                      settings: { frequencyMHz, depthCm, focusCm, sectorDeg: 30, powerDb },
                      color,
                      spectral: { gateLengthCm, scaleMps, hprf },
                      gateDepthCm,
                    });
                    const out = acquisitionOutput(inp);
                    const tag = `${modality} ${frequencyMHz} MHz, ${depthCm} cm, focus ${focusCm}, gate ${gateDepthCm}/${gateLengthCm} cm, ${scaleMps} m/s, ${powerDb} dB`;
                    assert.ok(out.isptaMWcm2 <= TRACK3_ISPTA3_MW_PER_CM2 + 1e-6, `${tag}: I_SPTA.3 ${out.isptaMWcm2}`);
                    for (const p of out.parts) assert.ok(p.mi <= TRACK3_MI_MAX + 1e-9, `${tag}: ${p.label} MI ${p.mi}`);
                    assert.equal(out.limited, out.parts.some((p) => p.limited));
                    assertLimitsHold(out, inp, tag);
                    // the budget takes no more than the limit needs: cut below its MI limit at full power, the last
                    // component fills what the others leave of the limit that holds it. That was always the I_SPTA.3
                    // before the TI ceiling; a burst the ceiling holds stops short of 720 mW/cm² and fills the TI instead
                    const last = out.parts.at(-1)!;
                    if (powerDb === 0 && out.parts.length > 1 && last.limited && last.mi < TRACK3_MI_MAX - 1e-9) {
                      filled++;
                      assert.ok(last.limitedBy.includes('ispta') || last.limitedBy.includes('ti'), tag);
                      if (last.limitedBy.includes('ispta'))
                        assert.ok(near(out.isptaMWcm2, TRACK3_ISPTA3_MW_PER_CM2, 1e-6), `${tag}: ${out.isptaMWcm2}`);
                      if (last.limitedBy.includes('ti'))
                        assert.ok(near(Math.max(out.tis, out.tib), TI_DESIGN_MAX, 1e-9), `${tag}: ${out.tis}, ${out.tib}`);
                    }
                  }
  assert.ok(filled > 0, 'the grid reaches the limit');
});

test('one transmit schedule: the 2D keeps the same share of the time in the frame rate and in the indices', () => {
  assert.equal(STRIP_MMODE_PRF_HZ, MMODE_PRF_HZ);
  for (const depthCm of [6, 10, 16, 24, 30]) {
    const settings = { depthCm, focusCm: Math.min(9, depthCm) };
    const full = acquisitionFrameRate({ ...DEFAULT_ACQUISITION, ...settings });
    for (const modality of ['2d', 'm-mode', 'cmm', 'pw', 'tdi', 'cw'] as const) {
      const inp = input(modality, { settings, gateDepthCm: settings.focusCm });
      const twoD = transmitComponents(inp)[0]!.component;
      const share = twoD.pulsesPerS * lineTimeS(depthCm);
      assert.ok(near(share, bmodeTimeShare(modality, depthCm), 1e-12), `${modality} at ${depthCm} cm`);
      assert.ok(
        near(acquisitionFrameRate(inp.settings, undefined, modality) / full, share, 1e-12),
        `${modality} at ${depthCm} cm: the HUD's frame rate and the indices share the time alike`,
      );
    }
    // colour: the frame's time splits between the 2D lines and the colour packets
    const colourInput = input('color', { settings });
    const colourTwoD = transmitComponents(colourInput)[0]!.component;
    assert.ok(
      near(
        acquisitionFrameRate(colourInput.settings, colourInput.color, 'color') / full,
        colourTwoD.pulsesPerS * lineTimeS(depthCm),
        1e-12,
      ),
      `colour at ${depthCm} cm`,
    );
    // M-mode: the line fires the MMODE_PRF_HZ pulses its trace is formed from, the 2D the rest of the time
    const m = transmitComponents(input('m-mode', { settings }));
    assert.equal(m[1]!.component.pulsesPerS, MMODE_PRF_HZ);
    assert.ok(near(m[0]!.component.pulsesPerS * lineTimeS(depthCm) + mlineTimeShare(depthCm), 1, 1e-12));
    // colour M-mode: the duplex 2D, the same grey line, and colour packets in the time left
    const cmmInput = input('cmm', { settings });
    const cmm = transmitComponents(cmmInput);
    assert.deepEqual(
      cmm.map((p) => p.component.kind),
      ['bmode', 'mline', 'colorLine'],
    );
    assert.equal(cmm[1]!.component.pulsesPerS, MMODE_PRF_HZ);
    const colourShare = cmm[2]!.component.pulsesPerS / acquisitionLimits(cmmInput).color.prfHz;
    assert.ok(near(DUPLEX_BMODE_SHARE + mlineTimeShare(depthCm) + colourShare, 1, 1e-12), `CMM at ${depthCm} cm`);
  }
  // the default console: 53.0 Hz beside the M-mode line, 17.1 Hz beside colour M-mode and the spectral strips
  assert.ok(near(acquisitionFrameRate(DEFAULT_ACQUISITION, undefined, 'm-mode'), 53.0, 0.05));
  assert.ok(near(acquisitionFrameRate(DEFAULT_ACQUISITION, undefined, 'cmm'), 17.1, 0.05));
  assert.ok(near(acquisitionFrameRate(DEFAULT_ACQUISITION, undefined, 'pw'), 17.1, 0.05));
});

test('the 2D and M-mode echoes follow the drives the indices show, in every mode', () => {
  for (const patch of [
    {},
    { frequencyMHz: 1.5, depthCm: 6, focusCm: 2, sectorDeg: 30 },
    { depthCm: 6, focusCm: 4, harmonics: false },
  ])
    for (const modality of ['2d', 'm-mode', 'cmm', 'pw'] as const) {
      const drives = (powerDb: number) => acquisitionOutput(input(modality, { settings: { ...patch, powerDb } })).parts;
      const full = drives(0);
      for (const powerDb of [-1, -3, -6, -12]) {
        const s = { ...DEFAULT_ACQUISITION, ...patch, powerDb };
        const sq = (r: number) => (s.harmonics ? r * r : r);
        const parts = drives(powerDb);
        const twoD = parts[0]!.drive / full[0]!.drive;
        assert.ok(near(bmodeEchoGain(s), sq(twoD), 1e-12), `${modality} 2D at ${powerDb} dB`);
        const line = parts.findIndex((p) => p.kind === 'mline');
        if (line < 0) continue;
        const r = parts[line]!.drive / full[line]!.drive;
        assert.ok(near(bmodeEchoGain(s, true), sq(r), 1e-12), `${modality} M-mode line at ${powerDb} dB`);
      }
    }
});

test('the console power reaches the Doppler signals as their pulses transmit it', () => {
  const k = Math.pow(10, -6 / 20);
  for (const modality of ['color', 'cmm'] as const) {
    assert.equal(colorSignalPowerGain(input(modality)), 1);
    // below the limits at full power: the colour signal power follows the drive squared
    assert.ok(near(colorSignalPowerGain(input(modality, { settings: { powerDb: -6 } })), k * k, 1e-12), modality);
  }
  for (const modality of ['2d', 'm-mode', 'pw', 'tdi', 'cw'] as const)
    assert.equal(colorSignalPowerGain(input(modality, { settings: { powerDb: -10 } })), 1, modality);
  // held to their share of the I_SPTA.3 limit or of the TI ceiling at full power, the colour pulses and the PW burst
  // lose only what the console takes below that drive: the gains are the drives the indices show, relative to 0 dB,
  // squared
  const shallow = { frequencyMHz: 1.5, depthCm: 6, sectorDeg: 30 };
  const narrowBox = { boxThetaMinRad: -0.04, boxThetaMaxRad: 0.04, boxRMinCm: 1, boxRMaxCm: 4, scaleMps: 1.2 };
  const cases = [
    {
      modality: 'color',
      settings: { ...shallow, focusCm: 4 },
      color: narrowBox,
      spectral: {},
      gateDepthCm: 9,
      kinds: ['color'],
      heldBy: ['ispta'],
    },
    {
      modality: 'cmm',
      settings: { ...shallow, focusCm: 2 },
      color: { scaleMps: 1.2 },
      spectral: {},
      gateDepthCm: 9,
      kinds: ['colorLine'],
      heldBy: ['ispta'],
    },
    {
      modality: 'pw',
      settings: {},
      color: {},
      spectral: { gateLengthCm: 1.0, scaleMps: 1 },
      gateDepthCm: 9,
      kinds: ['pulsed'],
      heldBy: ['ispta'],
    },
    // HPRF at 5 MHz, a 7 cm gate at 25.8 kHz: the TI ceiling holds the burst (TIB 7.9 under the Track 3 limits alone)
    {
      modality: 'pw',
      settings: { frequencyMHz: 5, depthCm: 10 },
      color: {},
      spectral: { hprf: true, gateLengthCm: 0.8, scaleMps: 1.99 },
      gateDepthCm: 7,
      kinds: ['pulsed'],
      heldBy: ['ti'],
    },
  ] as const;
  for (const c of cases) {
    const at = (powerDb: number) => {
      const inp = input(c.modality, {
        settings: { ...c.settings, powerDb },
        color: c.color,
        spectral: { ...c.spectral, powerDb },
        gateDepthCm: c.gateDepthCm,
      });
      const part = acquisitionOutput(inp).parts.find((p) => (c.kinds as readonly string[]).includes(p.kind))!;
      const gain = c.modality === 'pw' ? dopplerSignalPowerGain(inp) : colorSignalPowerGain(inp);
      return { part, gain };
    };
    const full = at(0).part;
    assert.deepEqual(full.limitedBy, c.heldBy, `${c.modality}: held to its share of ${c.heldBy.join(', ')}`);
    for (const powerDb of [-1, -3, -6, -12]) {
      const { part, gain } = at(powerDb);
      assert.ok(near(gain, (part.drive / full.drive) ** 2, 1e-12), `${c.modality} at ${powerDb} dB`);
    }
    assert.ok(at(-12).gain < 1, `${c.modality}: a deep cut still reaches the signal`);
  }
});
