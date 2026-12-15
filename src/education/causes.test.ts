import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { bmodeEchoGain } from '@/simulator/renderer/acoustic/acousticOutput';
import { DEFAULT_ACQUISITION, type AcquisitionSettings, type ImagingModality } from '@/simulator/renderer/types';
import {
  echoWeakeningPowerDb,
  gainHint,
  powerDbText,
  type ViewAnalysis,
} from '@/simulator/view-recognition/viewQuality';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { canonicalControl } from '@/simulator/windows/viewTargets';
import { GuidancePanel } from '@/ui/GuidancePanel';
import { explainAnalysis, type CausalExplanation } from './causes';
import type { PatientState } from '@/simulator/anatomy/thoraxModel';

type GainReading = Pick<
  ViewAnalysis,
  'overgain' | 'darkMyocardium' | 'reducedPowerDb' | 'noiseLimitedPower' | 'clutterLimitedFundamental' | 'lvTgcDb' | 'lvBloodTgcDb'
>;

/** A recognised view whose only failing component is the gain, with what the gain check read. */
function gainFailing(reading: GainReading): ViewAnalysis {
  return {
    window: 'apical',
    bestViewId: 'a4c',
    bestViewName: 'Apical 4 cámaras',
    score: 85,
    components: { plane: 1, landmarks: 1, geometry: 1, centering: 1, depth: 1, gain: 0.4, artifacts: 1 },
    visibleLandmarks: [],
    missingLandmarks: [],
    penaltyLandmarksPresent: [],
    foreshorteningDeg: 0,
    planeAngleDeg: 0,
    inPlaneRotationDeg: 0,
    offsetCm: 0,
    hints: [],
    perView: [],
    heartCoverage: 0.5,
    shadowFraction: 0,
    segments: { aha17: [], lv16: [] },
    ...reading,
  };
}

/** The gain check's flags on an image acquired with `s`, the power recorded as `analyzeView` records it. */
function analysed(s: AcquisitionSettings, overgain: boolean, darkMyocardium: boolean): ViewAnalysis {
  const power = echoWeakeningPowerDb(s);
  return gainFailing({ overgain, darkMyocardium, ...(power !== null ? { reducedPowerDb: power } : {}) });
}

const settings = (over: Partial<AcquisitionSettings> = {}): AcquisitionSettings => ({
  ...DEFAULT_ACQUISITION,
  tgcDb: [...DEFAULT_ACQUISITION.tgcDb],
  ...over,
});

/** The gain causes as they read before the transmit power existed: kept word for word at full power. */
const OVER_GAIN: CausalExplanation = {
  code: 'over-gain',
  cause: 'Ganancia global excesiva: se amplifica también el ruido electrónico.',
  effect:
    'La sangre se aclara hacia el gris del miocardio y el borde endocárdico se pierde: las paredes parecen más gruesas y la cavidad más pequeña.',
  remedy:
    'Baja la ganancia hasta que la cavidad quede gris oscura, claramente más oscura que el miocardio, y ajusta la TGC por profundidad.',
};
const UNDER_GAIN: CausalExplanation = {
  code: 'under-gain',
  cause: 'Ganancia insuficiente: los ecos débiles del miocardio quedan bajo el umbral de la escala.',
  effect: 'Las paredes se ven oscuras y discontinuas; los bordes son difíciles de seguir.',
  remedy: 'Sube la ganancia o la TGC en la zona oscura.',
};

/** Server rendering reads a zustand store's initial state (its server snapshot): stage a state there for one render. */
function staged<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
  const initial = store.getInitialState();
  const saved: Partial<T> = {};
  for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
  Object.assign(initial, patch);
  try {
    run();
  } finally {
    Object.assign(initial, saved);
  }
}

describe('Causal explanation of the gain, with the transmit power (decision 361)', () => {
  it('the finding’s pair, power −6 dB with gain +6 dB on a dark image, names the power and never says to lower the gain', () => {
    // The gain check read the myocardium dark: the hint said «Sube la ganancia» while «Por qué», which decided from the
    // gain's sign, said «Ganancia global excesiva… Baja la ganancia». Both now follow the image and name the power
    const s = settings({ powerDb: -6, gainDb: 6 });
    assert.ok(bmodeEchoGain(s) < 1, 'the default console transmits less at −6 dB');
    const v = analysed(s, false, true);
    assert.equal(v.reducedPowerDb, -6);
    const causes = explainAnalysis(v, s);
    assert.deepEqual(
      causes.map((c) => c.code),
      ['reduced-power'],
    );
    const [power] = causes;
    assert.match(power!.cause, /^Potencia de transmisión reducida \(−6 dB\)/);
    assert.match(power!.cause, /THI/, 'with harmonics the harmonic echo falls twice as much');
    assert.equal(
      power!.remedy,
      'Por ALARA, sube primero la ganancia o la TGC en la zona oscura; si el miocardio sigue cerca del ruido, sube la potencia.',
    );
    const hint = gainHint(false, true, v.reducedPowerDb);
    assert.equal(
      hint,
      'Potencia reducida (−6 dB): el miocardio se ve oscuro. Sube primero la ganancia o la TGC (ALARA); si sigue cerca del ruido, sube la potencia.',
    );
    for (const text of [hint, power!.cause, power!.effect, power!.remedy])
      assert.doesNotMatch(text, /[Bb]aja la ganancia/);
    // without harmonics the cause does not speak of them
    const fundamental = settings({ powerDb: -6, gainDb: 6, harmonics: false });
    const plain = explainAnalysis(analysed(fundamental, false, true), fundamental);
    assert.equal(plain[0]!.code, 'reduced-power');
    assert.doesNotMatch(plain[0]!.cause, /THI|armónic/);
  });

  it('at full power the gain causes read as before, and follow the image rather than the gain’s sign', () => {
    for (const powerDb of [0, undefined]) {
      // the image decides: a dark image at a positive gain (TGC −10, gain +3) is under-gain, as its hint says
      const up = settings({ powerDb, gainDb: 3 });
      const down = settings({ powerDb, gainDb: -3 });
      assert.deepEqual(explainAnalysis(analysed(up, false, true), up), [UNDER_GAIN]);
      assert.deepEqual(explainAnalysis(analysed(down, true, false), down), [OVER_GAIN]);
      assert.deepEqual(explainAnalysis(analysed(up, true, true), up), [OVER_GAIN]);
      // an analysis from a saved report carries no flags: the gain's sign decides, as it always did
      assert.deepEqual(explainAnalysis(gainFailing({}), up), [OVER_GAIN]);
      assert.deepEqual(explainAnalysis(gainFailing({}), down), [UNDER_GAIN]);
    }
    // a passing gain explains nothing, whatever the power
    const fine = gainFailing({ overgain: true, darkMyocardium: true, reducedPowerDb: -20 });
    fine.components = { ...fine.components, gain: 0.7 };
    assert.deepEqual(explainAnalysis(fine, settings({ powerDb: -20 })), []);
  });

  it('the power is the analysed frame’s, so the explanation says what the hint of that frame says', () => {
    // the learner has just moved the slider: the live console is at −6 dB, the analysis still of a full-power frame
    const live = settings({ powerDb: -6, gainDb: 3 });
    assert.deepEqual(explainAnalysis(gainFailing({ overgain: false, darkMyocardium: true }), live), [UNDER_GAIN]);
    // and the other way round: a frame at −6 dB, the console back at full power
    const back = settings({ powerDb: 0, gainDb: 3 });
    const causes = explainAnalysis(
      gainFailing({ overgain: false, darkMyocardium: true, reducedPowerDb: -6 }),
      back,
    );
    assert.equal(causes[0]!.code, 'reduced-power');
    // the cause prints the power as the hint does, decimal comma included (a power from an older session)
    for (const db of [-6, -6.5, -12.25]) {
      const [cause] = explainAnalysis(gainFailing({ overgain: false, darkMyocardium: true, reducedPowerDb: db }), back);
      assert.ok(cause!.cause.startsWith(`Potencia de transmisión reducida (${powerDbText(db)}):`), cause!.cause);
      assert.ok(gainHint(false, true, db).startsWith(`Potencia reducida (${powerDbText(db)}):`));
    }
    assert.equal(powerDbText(-12.25), '−12,3 dB');
  });

  it('with the echo near the noise (cavity bright, myocardium dark) the remedy is the power, then the gain', () => {
    const s = settings({ powerDb: -20, gainDb: 20 });
    const noisy = analysed(s, true, true);
    const causes = explainAnalysis(noisy, s);
    assert.deepEqual(
      causes.map((c) => c.code),
      ['reduced-power'],
    );
    assert.match(causes[0]!.cause, /^Potencia de transmisión reducida \(−20 dB\): el eco del miocardio queda cerca del ruido/);
    assert.match(causes[0]!.remedy, /^Sube la potencia hasta que el miocardio se separe del ruido; luego baja la ganancia/);
    assert.equal(
      gainHint(true, true, noisy.reducedPowerDb),
      'Potencia reducida (−20 dB): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia y luego baja la ganancia.',
    );
    // a bright cavity over a myocardium that is not dark is too much gain for the echo there, power or not: lowering
    // the gain is the ALARA step
    const bright = analysed(s, true, false);
    assert.deepEqual(explainAnalysis(bright, s), [OVER_GAIN]);
    assert.equal(
      gainHint(true, false, bright.reducedPowerDb),
      'Exceso de ganancia: la sangre se aclara hacia el gris del miocardio. Baja la ganancia o ajusta TGC.',
    );
  });

  it('a power cut the output limits absorb is no cause of a dark image', () => {
    // where Track 3 already holds the full drive (a low frequency with a mid focus), −1 dB asks for more than the limit
    // lets out: the drive, hence the image, is the full-power one
    let absorbed: AcquisitionSettings | null = null;
    for (let focusCm = 6; focusCm <= 16 && !absorbed; focusCm += 0.5) {
      const s = settings({ frequencyMHz: 1.5, harmonics: true, depthCm: 24, focusCm, powerDb: -1 });
      if (bmodeEchoGain(s) === 1) absorbed = s;
    }
    assert.ok(absorbed, 'no configuration where the limiter absorbs −1 dB: revisit this fixture');
    assert.equal(echoWeakeningPowerDb(absorbed), null);
    const v = analysed(absorbed, false, true);
    assert.deepEqual(explainAnalysis(v, absorbed), [UNDER_GAIN]);
    assert.equal(gainHint(false, true, v.reducedPowerDb), 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.');
    // a deeper cut goes under the limit and weakens the echo: then it is named
    const deeper = { ...absorbed, powerDb: -10 };
    assert.ok(bmodeEchoGain(deeper) < 1);
    assert.equal(explainAnalysis(analysed(deeper, false, true), deeper)[0]!.code, 'reduced-power');
  });

  it('a trivial power cut beside a low gain or TGC leaves the cause and the hint to the gain', () => {
    // The finding: at gain −20 dB a 1 dB cut (2 dB of harmonic echo) replaced «Ganancia insuficiente» with «Potencia de
    // transmisión reducida (−1 dB)», though the gain score was the same as at full power
    for (const over of [{ gainDb: -20 }, { gainDb: -12 }, { gainDb: 6, tgcDb: Array<number>(8).fill(-12) }]) {
      const s = settings({ ...over, powerDb: -1 });
      assert.ok(bmodeEchoGain(s) < 1, 'the cut weakens the echo, by 2 dB');
      const v = analysed(s, false, true);
      assert.equal(v.reducedPowerDb, undefined, JSON.stringify(over));
      assert.deepEqual(explainAnalysis(v, s), [UNDER_GAIN]);
      assert.equal(gainHint(false, true, v.reducedPowerDb), 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.');
    }
    // a cut that takes as much echo as the gain and TGC take amplification is named: 6 dB against a TGC 6 dB short
    const both = settings({ gainDb: 6, tgcDb: Array<number>(8).fill(-12), powerDb: -3 });
    assert.equal(explainAnalysis(analysed(both, false, true), both)[0]!.code, 'reduced-power');
  });

  it('in PW, TDI and CW the cause names «Potencia 2D», the slider that darkens the 2D; elsewhere the one «Potencia»', () => {
    const s = settings({ powerDb: -6, gainDb: 6 });
    const dark = analysed(s, false, true);
    const noisy = analysed(s, true, true);
    for (const modality of ['pw', 'tdi', 'cw'] as const) {
      const [power] = explainAnalysis(dark, s, modality);
      assert.match(power!.cause, /^Potencia 2D reducida \(−6 dB\): el pulso es más débil/);
      assert.equal(
        power!.remedy,
        'Por ALARA, sube primero la ganancia o la TGC en la zona oscura; si el miocardio sigue cerca del ruido, sube la potencia 2D.',
      );
      const [near] = explainAnalysis(noisy, s, modality);
      assert.match(near!.cause, /^Potencia 2D reducida \(−6 dB\): el eco del miocardio queda cerca del ruido/);
      assert.match(near!.remedy, /^Sube la potencia 2D hasta que el miocardio se separe del ruido; luego baja la ganancia/);
      // the hint of the same frame says the same
      assert.match(gainHint(false, true, dark.reducedPowerDb, modality), /^Potencia 2D reducida \(−6 dB\):.*sube la potencia 2D\.$/);
    }
    for (const modality of ['2d', 'm-mode', 'cmm', 'color', undefined] as const) {
      const [power] = explainAnalysis(dark, s, modality);
      assert.match(power!.cause, /^Potencia de transmisión reducida \(−6 dB\)/);
      assert.equal(
        power!.remedy,
        'Por ALARA, sube primero la ganancia o la TGC en la zona oscura; si el miocardio sigue cerca del ruido, sube la potencia.',
      );
    }
    // the gain causes do not depend on the modality
    for (const modality of ['2d', 'pw', 'cw'] as const) {
      assert.deepEqual(explainAnalysis(analysed(settings({ gainDb: 3 }), false, true), settings({ gainDb: 3 }), modality), [UNDER_GAIN]);
      assert.deepEqual(explainAnalysis(analysed(settings({ gainDb: -3 }), true, false), settings({ gainDb: -3 }), modality), [OVER_GAIN]);
    }
  });

  it('the guidance panel explains with the modality of the image analysed, live or frozen', () => {
    const sim = useSimStore.getInitialState();
    const v = gainFailing({ overgain: false, darkMyocardium: true, reducedPowerDb: -6 });
    const hud = (frozen: boolean, modality: ImagingModality) =>
      ({ view: v, frozen, acquisition: { modality, settings: sim.settings } }) as unknown as SimOutput;
    /** The «Por qué» block, where the causes are. */
    const why = () => {
      const html = renderToStaticMarkup(createElement(GuidancePanel));
      return /<details class="adv causes">(.*?)<\/details>/.exec(html)?.[1] ?? '';
    };
    const ui = { ...sim.ui, showHints: true };
    // live PW: the 2D power is «Potencia 2D»
    staged(useSimStore, { modality: 'pw', mode: 'sandbox', ui }, () =>
      staged(useHudStore, { hud: hud(false, 'pw') }, () => {
        assert.match(why(), /Potencia 2D reducida \(−6 dB\): el pulso es más débil/);
        assert.match(why(), /si el miocardio sigue cerca del ruido, sube la potencia 2D\./);
      }),
    );
    // a frozen PW frame over a console gone back to 2D: the frame's modality, as for its settings
    staged(useSimStore, { modality: '2d', mode: 'sandbox', ui }, () =>
      staged(useHudStore, { hud: hud(true, 'pw') }, () => assert.match(why(), /Potencia 2D reducida \(−6 dB\)/)),
    );
    // live 2D: the one «Potencia»
    staged(useSimStore, { modality: '2d', mode: 'sandbox', ui }, () =>
      staged(useHudStore, { hud: hud(false, '2d') }, () => {
        assert.match(why(), /Potencia de transmisión reducida \(−6 dB\)/);
        assert.doesNotMatch(why(), /potencia 2D|Potencia 2D/);
      }),
    );
  });

  it('in the simulator, the hint and the explanation of a dark A4C agree: they name a −6 dB power, as «Potencia 2D» in PW, and not a 1 dB cut beside a −20 dB gain', () => {
    // The finding's case on the default console (THI): −6 dB takes 12 dB off the echo, and +6 dB of gain does not
    // bring the myocardium back; before, the hint said «Sube la ganancia» next to an over-gain cause
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low' });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    try {
      const probe = canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax);
      const look = (over: Partial<AcquisitionSettings>, modality: ImagingModality = inp.modality) => {
        const s = { ...inp.settings, ...over };
        core.setInput({ ...inp, modality, probe, settings: s });
        for (let i = 0; i < 6; i++) core.step(0.1);
        const v = core.lastView!;
        assert.equal(v.bestViewId, 'a4c');
        return {
          v,
          causes: explainAnalysis(v, s, modality),
          gainHints: v.hints.filter((h) => /anancia|otencia/.test(h)),
        };
      };
      const reduced = look({ powerDb: -6, gainDb: 6 });
      assert.ok(reduced.v.components.gain < 0.7, `gain component ${reduced.v.components.gain}`);
      assert.equal(reduced.v.overgain, false);
      assert.equal(reduced.v.darkMyocardium, true);
      assert.equal(reduced.v.reducedPowerDb, -6);
      assert.deepEqual(reduced.gainHints, [
        'Potencia reducida (−6 dB): el miocardio se ve oscuro. Sube primero la ganancia o la TGC (ALARA); si sigue cerca del ruido, sube la potencia.',
      ]);
      const codes = reduced.causes.map((c) => c.code);
      assert.ok(codes.includes('reduced-power') && !codes.includes('over-gain'), codes.join(', '));

      // at full power the analysis records no power, and both the hint and «Por qué» name the lowered TGC
      // (gain +3 dB, every band −10 dB) instead of blaming global gain
      const full = look({ powerDb: 0, gainDb: 3, tgcDb: inp.settings.tgcDb.map(() => -10) });
      assert.ok(full.v.components.gain < 0.7, `gain component ${full.v.components.gain}`);
      assert.equal(full.v.reducedPowerDb, undefined);
      assert.ok(!('reducedPowerDb' in full.v), 'absent at full power');
      assert.ok((full.v.lvTgcDb ?? 0) <= -9, `expected lvTgcDb <= -9, got ${full.v.lvTgcDb}`);
      assert.deepEqual(full.gainHints, []);
      assert.ok(
        full.v.hints.includes('Miocardio oscuro: la TGC está bajada a esa profundidad. Sube esas bandas o pulsa Reset en TGC.'),
        full.v.hints.join(' | '),
      );
      const fullCauses = full.causes.filter((c) => /gain|power/.test(c.code));
      assert.equal(fullCauses.length, 1);
      assert.equal(fullCauses[0]!.code, 'under-gain');
      assert.match(fullCauses[0]!.cause, /La TGC está bajada/);
      assert.match(fullCauses[0]!.remedy, /Sube las bandas de TGC.*Reset en TGC/);

      // the finding's dark A4C at gain −20 dB: a 1 dB cut (2 dB of echo) is not what darkens it, and is not named
      const trivial = look({ powerDb: -1, gainDb: -20 });
      assert.ok(trivial.v.components.gain < 0.7, `gain component ${trivial.v.components.gain}`);
      assert.ok(bmodeEchoGain({ ...inp.settings, powerDb: -1 }) < 1, 'the cut weakens the echo');
      assert.ok(!('reducedPowerDb' in trivial.v), 'a trivial cut is not recorded');
      assert.deepEqual(trivial.gainHints, ['Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.']);
      assert.deepEqual(
        trivial.causes.filter((c) => /gain|power/.test(c.code)),
        [UNDER_GAIN],
      );

      // in PW the simulator hands the analysis its modality: the hint and the cause name «Potencia 2D»
      const pw = look({ powerDb: -6, gainDb: 6 }, 'pw');
      assert.equal(pw.v.reducedPowerDb, -6);
      assert.deepEqual(pw.gainHints, [
        'Potencia 2D reducida (−6 dB): el miocardio se ve oscuro. Sube primero la ganancia o la TGC (ALARA); si sigue cerca del ruido, sube la potencia 2D.',
      ]);
      const pwPower = pw.causes.find((c) => c.code === 'reduced-power');
      assert.ok(pwPower, pw.causes.map((c) => c.code).join(', '));
      assert.match(pwPower.cause, /^Potencia 2D reducida \(−6 dB\)/);
      assert.match(pwPower.remedy, /sube la potencia 2D\.$/);
    } finally {
      core.dispose();
    }
  });

  it('catches noise-limited contrast collapse under reduced power via explicit noiseLimitedPower without altering overgain-only frames', () => {
    const s = settings({ powerDb: -16, gainDb: 18 });
    // Explicit noiseLimitedPower routes to reduced-power-with-noise wording even when overgain/darkMyocardium are false
    for (const [over, dark] of [
      [false, false],
      [false, true],
      [true, false],
    ] as const) {
      const v = gainFailing({ overgain: over, darkMyocardium: dark, reducedPowerDb: -16, noiseLimitedPower: true });
      const [cause] = explainAnalysis(v, s);
      assert.equal(cause?.code, 'reduced-power', `over=${over} dark=${dark}`);
      assert.match(cause!.cause, /^Potencia de transmisión reducida \(−16 dB\): el eco del miocardio queda cerca del ruido/);
      assert.match(cause!.remedy, /^Sube la potencia hasta que el miocardio se separe del ruido; luego baja la ganancia/);
      assert.equal(
        gainHint(over, dark, -16, '2d', s, 0, true),
        'Potencia reducida (−16 dB): el eco del miocardio está cerca del ruido y la ganancia aclara la sangre hacia el gris del miocardio. Sube la potencia y luego baja la ganancia.',
      );
    }
    // In PW, names Potencia 2D; and under a shadow, does not strip «no subas la ganancia» because remedy lowers gain
    const pwNoise = gainFailing({
      overgain: false,
      darkMyocardium: false,
      reducedPowerDb: -16,
      noiseLimitedPower: true,
    });
    const [pwCause] = explainAnalysis(pwNoise, s, 'pw');
    assert.match(pwCause!.cause, /^Potencia 2D reducida \(−16 dB\): el eco del miocardio queda cerca del ruido/);
    assert.match(pwCause!.remedy, /^Sube la potencia 2D/);
    const withShadow = explainAnalysis({ ...pwNoise, shadowFraction: 0.4 }, s);
    assert.match(withShadow.find((c) => c.code === 'shadowing')!.remedy, /; no subas la ganancia\.$/);

    // Without noiseLimitedPower, overgain=true & darkMyocardium=false at reduced power stays OVER_GAIN
    const overOnly = gainFailing({ overgain: true, darkMyocardium: false, reducedPowerDb: -16 });
    assert.deepEqual(explainAnalysis(overOnly, s), [OVER_GAIN]);
  });

  it('in the simulator, snowstorm contrast collapse fires reduced-power-with-noise while ALARA step 1, clutter, DR 90, mild −3 dB, full power and poor contact have zero false positives', () => {
    const run = (caseId: string, over: Partial<AcquisitionSettings>, pressure = 0.5) => {
      const inp = baseInput({ rendererBackend: 'procedural', quality: 'low' });
      const core = new SimulatorCore(loadCaseById(caseId), inp);
      try {
        const probe = { ...canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax), pressure };
        const s = { ...inp.settings, ...over };
        core.setInput({ ...inp, probe, settings: s });
        for (let i = 0; i < 6; i++) core.step(0.1);
        const v = core.lastView!;
        const causes = explainAnalysis(v, s, '2d', inp.patient);
        return { v, causes };
      } finally {
        core.dispose();
      }
    };

    // True snowstorms: including tamponade −16/+15 where neither overgain nor darkMyocardium tripped before
    for (const [cid, over] of [
      ['normal-excellent-window', { powerDb: -20, gainDb: 18 }],
      ['normal-excellent-window', { powerDb: -16, gainDb: 18 }],
      ['pericardial-effusion-tamponade', { powerDb: -16, gainDb: 15 }],
    ] as const) {
      const { v, causes } = run(cid, over);
      assert.equal(v.noiseLimitedPower, true, `${cid} ${JSON.stringify(over)} should set noiseLimitedPower`);
      assert.ok(v.components.gain < 0.7, `${cid} gain=${v.components.gain}`);
      assert.ok(
        v.hints.some((h) => /Sube la potencia y luego baja la ganancia\./.test(h)),
        `${cid} hints: ${v.hints.join(' | ')}`,
      );
      const rp = causes.find((c) => c.code === 'reduced-power');
      assert.ok(rp && /^Sube la potencia hasta que el miocardio se separe del ruido/.test(rp.remedy), `${cid} cause: ${rp?.remedy}`);
    }

    // Zero false positives across ALARA step 1, mild −3 dB, full power, fundamental clutter, DR 90, and poor contact
    for (const [label, over, pressure] of [
      ['ALARA step 1 (−6/+6)', { powerDb: -6, gainDb: 6 }, 0.5],
      ['ALARA step 1 (−6/−3)', { powerDb: -6, gainDb: -3 }, 0.5],
      ['compensated ALARA (−6/+9)', { powerDb: -6, gainDb: 9 }, 0.5],
      ['mild −3 dB', { powerDb: -3, gainDb: -3 }, 0.5],
      ['full power +18 dB', { powerDb: 0, gainDb: 18 }, 0.5],
      ['fundamental clutter (−3/THI off/+3)', { powerDb: -3, harmonics: false, gainDb: 3 }, 0.5],
      ['fundamental clutter (−6/THI off/+6)', { powerDb: -6, harmonics: false, gainDb: 6 }, 0.5],
      ['wide DR 90 (−3/−3)', { powerDb: -3, dynamicRangeDb: 90, gainDb: -3 }, 0.5],
      ['wide DR 90 (−6/+3)', { powerDb: -6, dynamicRangeDb: 90, gainDb: 3 }, 0.5],
      ['poor contact (−3)', { powerDb: -3, gainDb: -3 }, 0.15],
      ['poor contact (−16/+18)', { powerDb: -16, gainDb: 18 }, 0.15],
    ] as const) {
      const { v, causes } = run('normal-excellent-window', over, pressure);
      assert.equal(v.noiseLimitedPower, undefined, `${label} must not set noiseLimitedPower`);
      assert.ok(!('noiseLimitedPower' in v), `${label} must omit noiseLimitedPower when false`);
      if (over.harmonics === false) {
        assert.ok(
          v.hints.some((h) => h.startsWith('Sin armónicos, el clutter aclara la cavidad: activa THI')),
          `${label} should keep THI clutter hint: ${v.hints.join(' | ')}`,
        );
        assert.ok(causes.some((c) => c.code === 'over-gain' && c.remedy.startsWith('Activa THI')));
      }
    }
  });
});

describe('Apical foreshortening: one rule for the hint, the cause and the «acort.» label', () => {
  /** A recognised view whose only reading is `foreshorteningDeg`, the angle each window stores there. */
  function reading(window: ViewAnalysis['window'], bestViewId: string, deg: number): ViewAnalysis {
    return {
      ...gainFailing({}),
      window,
      bestViewId,
      components: { plane: 1, landmarks: 1, geometry: 1, centering: 1, depth: 1, gain: 1, artifacts: 1 },
      foreshorteningDeg: deg,
    };
  }
  /** The guidance panel's header line («ventana: … · acort. N°») for an analysis. */
  function header(v: ViewAnalysis): string {
    const sim = useSimStore.getInitialState();
    let html = '';
    staged(useSimStore, { mode: 'sandbox', ui: { ...sim.ui, showHints: true } }, () =>
      staged(useHudStore, { hud: { view: v, frozen: false } as unknown as SimOutput }, () => {
        html = renderToStaticMarkup(createElement(GuidancePanel));
      }),
    );
    return /ventana: [^<]*/.exec(html)?.[0] ?? '';
  }
  const named = (v: ViewAnalysis) => explainAnalysis(v, settings()).some((c) => c.code === 'foreshortening');

  it('names it only in the apical window past 15°: not for short-axis obliquity, nor the A5C preset’s 10–12°', () => {
    // the PSAX-MV preset sits 21–26° off the short axis by design: that obliquity is no apex foreshortening
    for (const [window, id, deg, expected] of [
      ['parasternal', 'psax-mv', 24, false],
      ['parasternal', 'plax', 20, false],
      ['subcostal', 'subcostal-ivc', 30, false],
      ['suprasternal', 'suprasternal-arch', 30, false],
      ['apical', 'a5c', 12, false],
      ['apical', 'rv-focused', 11, false],
      ['apical', 'a4c', 12, false],
      ['apical', 'a4c', 24, true],
      ['apical', 'a2c', 16, true],
    ] as const) {
      const v = reading(window, id, deg);
      assert.equal(named(v), expected, `${id} at ${deg}°`);
      assert.equal(header(v).includes('acort.'), expected, `${id} at ${deg}°: ${header(v)}`);
    }
    assert.match(header(reading('apical', 'a4c', 24)), /ventana: apical · acort\. 24°/);
  });

  it('in the simulator, the PSAX-MV preset is not told its apex is foreshortened, and an A4C two centimetres high is', () => {
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low' });
    const core = new SimulatorCore(loadCaseById('aortic-stenosis-severe'), inp);
    try {
      const look = (viewId: string, dv: number) => {
        const res = core.request({ kind: 'canonicalControl', viewId });
        assert.equal(res?.kind, 'canonicalControl');
        const preset = (res as { control: typeof inp.probe }).control;
        core.setInput({ ...inp, probe: { ...preset, v: preset.v + dv } });
        for (let i = 0; i < 6; i++) core.step(0.05);
        const v = core.lastView!;
        return {
          v,
          cause: named(v),
          hint: v.hints.some((h) => h.startsWith('El ápex está acortado')),
          texts: [...v.hints, ...explainAnalysis(v, settings()).map((c) => c.remedy)],
          label: header(v).includes('acort.'),
        };
      };
      const psax = look('psax-mv', 0);
      assert.equal(psax.v.bestViewId, 'psax-mv');
      assert.ok(psax.v.foreshorteningDeg > 15, `short-axis obliquity ${psax.v.foreshorteningDeg}`);
      assert.deepEqual([psax.cause, psax.hint, psax.label], [false, false, false]);
      const high = look('a4c', 2);
      assert.equal(high.v.window, 'apical');
      assert.ok(high.v.foreshorteningDeg > 15, `foreshortening ${high.v.foreshorteningDeg}`);
      assert.deepEqual([high.cause, high.hint, high.label], [true, true, true]);
      // one remedy for the hint and the cause, which show together: they gave «hacia la base» and «hacia arriba»
      const remedy = explainAnalysis(high.v, settings()).find((c) => c.code === 'foreshortening')!.remedy;
      assert.ok(high.v.hints.some((h) => h.startsWith('El ápex está acortado') && h.endsWith(remedy)));
      assert.ok(high.texts.every((t) => !/\bangula\b/.test(t)), high.texts.join(' | '));
    } finally {
      core.dispose();
    }
  });
});

describe('Shadow causes that fit the window: ribs only between the ribs', () => {
  /** Rib, intercostal or expiration advice, the negation «no hay costillas» aside. */
  const ribAdvice = (text: string) => /costilla|intercostal|espiración/.test(text.replace(/no hay costillas/g, ''));
  const shadowed = (window: ViewAnalysis['window']): CausalExplanation => {
    const v: ViewAnalysis = { ...gainFailing({}), window, shadowFraction: 0.3 };
    v.components = { ...v.components, gain: 1 };
    const [cause] = explainAnalysis(v, settings());
    assert.equal(cause?.code, 'shadowing');
    return cause;
  };

  it('blames a rib or the lung between the ribs, and diffuse loss below the xiphoid and above the sternum', () => {
    for (const window of ['parasternal', 'apical'] as const) {
      const c = shadowed(window);
      assert.match(c.cause, /costilla/);
      assert.match(c.remedy, /espacio intercostal vecino/);
    }
    for (const window of ['subcostal', 'suprasternal'] as const) {
      const c = shadowed(window);
      assert.ok(!ribAdvice([c.cause, c.effect, c.remedy].join(' ')), `${window}: ${c.cause} ${c.remedy}`);
      assert.match(c.remedy, /Penetración/);
      assert.match(c.cause, /30 % en sombra/);
    }
  });

  it('between the ribs, names DLI in supine and expiration only while the patient breathes in', () => {
    const remedy = (window: 'parasternal' | 'apical', patient: PatientState) => {
      const v: ViewAnalysis = { ...gainFailing({}), window, shadowFraction: 0.3 };
      v.components = { ...v.components, gain: 1 };
      return explainAnalysis(v, settings(), undefined, patient).find((c) => c.code === 'shadowing')!.remedy;
    };
    const at = (position: PatientState['position'], respiration: PatientState['respiration']): PatientState => ({
      position,
      respiration,
      headElevationDeg: 0,
    });
    for (const window of ['parasternal', 'apical'] as const) {
      const supine = remedy(window, at('supine', 'expiration'));
      assert.match(supine, /DLI/);
      // the sternum and the ribs shadow in supine too: the intercostal move stays
      assert.match(supine, /espacio intercostal/);
      assert.doesNotMatch(supine, /espiración/);
      for (const r of ['expiration', 'breath-hold'] as const) {
        const held = remedy(window, at('left-lateral', r));
        assert.match(held, /espacio intercostal vecino/);
        assert.doesNotMatch(held, /espiración|DLI/);
      }
      for (const r of ['inspiration', 'free-breathing'] as const)
        assert.match(remedy(window, at('left-lateral', r)), /pide espiración/);
    }
  });

  it('under a shadow, «no subas la ganancia» only while the lit heart passes the gain check', () => {
    const supine = { position: 'supine', respiration: 'expiration' } as PatientState;
    for (const patient of [undefined, supine]) {
      const v: ViewAnalysis = { ...gainFailing({ overgain: false, darkMyocardium: true }), shadowFraction: 0.6 };
      const dark = explainAnalysis(v, settings({ gainDb: -12 }), undefined, patient);
      assert.deepEqual(dark.map((c) => c.code), ['shadowing', 'under-gain']);
      assert.doesNotMatch(dark[0]!.remedy, /ganancia/);
      assert.match(dark[0]!.remedy, /intercostal vecino[^;]*\.$/);
      // a lowered power that the gain should answer first is a raise as well
      const power = explainAnalysis({ ...v, reducedPowerDb: -10 }, settings({ powerDb: -10 }), undefined, patient);
      assert.doesNotMatch(power.find((c) => c.code === 'shadowing')!.remedy, /no subas/);
      const lit = explainAnalysis({ ...v, components: { ...v.components, gain: 1 } }, settings(), undefined, patient);
      assert.match(lit.find((c) => c.code === 'shadowing')!.remedy, /; no subas la ganancia\.$/);
    }
  });

  it('does not ask for Penetración once it is in use', () => {
    const at = (window: ViewAnalysis['window'], frequencyMHz: number) => {
      const v: ViewAnalysis = { ...gainFailing({}), window, shadowFraction: 0.3 };
      v.components = { ...v.components, gain: 1 };
      return explainAnalysis(v, { ...settings(), frequencyMHz }).find((c) => c.code === 'shadowing');
    };
    // subcostal: no rib to dodge and the frequency already low, nothing left to advise
    assert.equal(at('subcostal', 1.75), undefined);
    assert.match(at('subcostal', 2.5)?.remedy ?? '', /Penetración/);
    // the arch keeps the contact advice alone
    const arch = at('suprasternal', 1.75);
    assert.ok(arch && !/Penetración/.test(arch.remedy), arch?.remedy);
    assert.match(arch.remedy, /escotadura/);
  });

  it('in the simulator, the HFrEF cava preset names Penetración and no rib, intercostal space or expiration', () => {
    const inp0 = baseInput({ rendererBackend: 'procedural', quality: 'low' });
    const view = getViewTarget('subcostal-ivc');
    const inp = {
      ...inp0,
      patient: { ...inp0.patient, position: 'subcostal-supine' as const, respiration: 'expiration' as const },
      settings: { ...inp0.settings, depthCm: Math.round((view.recommendedDepthRangeCm[0] + view.recommendedDepthRangeCm[1]) / 2) },
    };
    const core = new SimulatorCore(loadCaseById('hfref-severe-mr'), inp);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'subcostal-ivc' });
      assert.equal(res?.kind, 'canonicalControl');
      core.setInput({ ...inp, probe: (res as { control: typeof inp.probe }).control });
      for (let i = 0; i < 10; i++) core.step(0.033);
      const v = core.lastView!;
      assert.equal(v.window, 'subcostal');
      // 27 % of the cava preset reads as shadow at 2.5 MHz THI: the cause fires there in every analysis
      const causes = explainAnalysis(v, inp.settings);
      const shadow = causes.find((c) => c.code === 'shadowing');
      assert.ok(shadow, `shadow ${v.shadowFraction}`);
      assert.match(shadow.remedy, /Penetración/);
      const text = [...v.hints, ...causes.flatMap((c) => [c.cause, c.effect, c.remedy])].join(' ');
      assert.ok(!ribAdvice(text), text);
    } finally {
      core.dispose();
    }
  });
});

describe('Poor probe contact: named in place of the shadow and the dark myocardium it causes', () => {
  it('replaces the shadow and the under-gain causes, and leaves an overgain to the gain', () => {
    const light: ViewAnalysis = { ...gainFailing({ overgain: false, darkMyocardium: true }), shadowFraction: 0.4, poorContact: true };
    const codes = explainAnalysis(light, settings()).map((c) => c.code);
    assert.ok(codes.includes('poor-contact'), codes.join());
    assert.ok(!codes.includes('shadowing') && !codes.includes('under-gain'), codes.join());
    const bright = explainAnalysis({ ...light, overgain: true, darkMyocardium: false }, settings()).map((c) => c.code);
    assert.ok(bright.includes('poor-contact') && bright.includes('over-gain'), bright.join());
    // saved reports carry no flag: their causes read as before
    const { poorContact: _, ...saved } = light;
    assert.deepEqual(explainAnalysis(saved, settings()).map((c) => c.code), ['shadowing', 'under-gain']);
  });

  it('in the simulator, the A4C preset pressed lightly is told to press (W), not to move off a rib or raise the gain', () => {
    // at pressure 0.15 (four presses of S) every line couples at 43 %: the hint said rib or lung and «Sube la ganancia»
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low' });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(res?.kind === 'canonicalControl');
      const at = (pressure: number) => {
        core.setInput({ ...inp, probe: { ...res.control, pressure } });
        for (let i = 0; i < 11; i++) core.step(0.033);
        const v = core.lastView!;
        return { v, causes: explainAnalysis(v, inp.settings).map((c) => c.code) };
      };
      const light = at(0.15);
      assert.equal(light.v.poorContact, true);
      assert.equal(light.v.hints[0], 'Poco contacto: apoya la sonda con más presión (W).');
      assert.ok(!light.v.hints.some((h) => /costilla|ganancia/.test(h)), light.v.hints.join(' / '));
      assert.ok(light.causes.includes('poor-contact') && !light.causes.includes('shadowing'), light.causes.join());
      const usual = at(0.55);
      assert.equal(usual.v.poorContact, undefined);
      assert.ok(!usual.v.hints.some((h) => /contacto/.test(h)), usual.v.hints.join(' / '));
      assert.ok(!usual.causes.includes('poor-contact'));
    } finally {
      core.dispose();
    }
  });
});

describe('Diffuse loss between the ribs and the console setting behind the greys: one remedy', () => {
  const PENETRATION = 'Usa Penetración (frecuencia más baja).';
  const held: PatientState = { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 };
  const dimmed = (over: Partial<ViewAnalysis> = {}): ViewAnalysis => ({
    ...gainFailing({ overgain: false, darkMyocardium: true }),
    shadowFraction: 0.3,
    ...over,
  });

  it('a shadow with no obstacle in front names the depth and the myocardium, and «Penetración» alone', () => {
    for (const window of ['parasternal', 'apical'] as const) {
      for (const frequencyMHz of [2.5, 3.5]) {
        const causes = explainAnalysis(dimmed({ window, diffuseShadow: true }), settings({ frequencyMHz }), '2d', held);
        assert.deepEqual(causes.map((c) => c.code), ['shadowing'], `${window} ${frequencyMHz}`);
        assert.equal(causes[0]!.cause, 'La profundidad y el miocardio atenúan el haz (30 % en sombra).');
        assert.equal(causes[0]!.remedy, PENETRATION);
        const text = causes.flatMap((c) => [c.cause, c.effect, c.remedy]).join(' ');
        assert.doesNotMatch(text, /costilla|pulmón|intercostal|ganancia/);
      }
    }
    // already at the penetration frequency: nothing left to advise on the shadow, and the gain keeps its own cause
    const pen = explainAnalysis(dimmed({ diffuseShadow: true }), settings({ frequencyMHz: 1.75 }), '2d', held);
    assert.deepEqual(pen, [UNDER_GAIN]);
    // a bright cavity is still the gain's
    const bright = explainAnalysis(dimmed({ diffuseShadow: true, overgain: true, darkMyocardium: false }), settings(), '2d', held);
    assert.deepEqual(bright.map((c) => c.code), ['shadowing', 'over-gain']);
    // in DLI the breath does not change it: free breathing and inspiration read as diffuse too
    for (const respiration of ['inspiration', 'free-breathing'] as const) {
      const causes = explainAnalysis(dimmed({ diffuseShadow: true }), settings(), '2d', { ...held, respiration });
      assert.deepEqual(causes.map((c) => c.code), ['shadowing'], respiration);
      assert.equal(causes[0]!.remedy, PENETRATION);
    }
    // a real obstacle in inspiration keeps the rib wording and asks for expiration
    const ribIn = explainAnalysis(dimmed(), settings(), '2d', { ...held, respiration: 'inspiration' });
    assert.match(ribIn[0]!.cause, /costilla/);
    assert.match(ribIn[0]!.remedy, /pide espiración/);
    // supine, or with no patient known: the posture comes first, as before
    for (const patient of [{ ...held, position: 'supine' as const }, undefined]) {
      const causes = explainAnalysis(dimmed({ diffuseShadow: true }), settings(), '2d', patient);
      assert.deepEqual(causes.map((c) => c.code), ['shadowing', 'under-gain']);
      assert.match(causes[0]!.cause, /costilla/);
    }
  });

  it('a shadow with an obstacle, or from a saved report, keeps the rib wording', () => {
    for (const v of [dimmed(), dimmed({ diffuseShadow: false })]) {
      const causes = explainAnalysis(v, settings(), '2d', held);
      assert.deepEqual(causes.map((c) => c.code), ['shadowing', 'under-gain']);
      assert.equal(causes[0]!.cause, 'Una costilla, el pulmón o una calcificación bloquea parte del sector (30 % en sombra).');
    }
    // below the xiphoid the diffuse flag changes nothing
    const sub = explainAnalysis(dimmed({ window: 'subcostal', diffuseShadow: true }), settings(), '2d', held);
    assert.match(sub[0]!.cause, /^Aquí no hay costillas/);
  });

  it('THI off names the harmonics; a frequency above the default names «Penetración»; the defaults read as before', () => {
    const over = gainFailing({ overgain: true, darkMyocardium: false });
    const dark = gainFailing({ overgain: false, darkMyocardium: true });
    const fundamental = settings({ harmonics: false });
    const [thi] = explainAnalysis(over, fundamental);
    assert.equal(thi!.code, 'over-gain');
    assert.equal(thi!.remedy, 'Activa THI.');
    assert.match(thi!.cause, /THI apagado/);
    assert.equal(
      gainHint(true, false, null, '2d', fundamental),
      'Sin armónicos, el clutter aclara la cavidad: activa THI.',
    );
    // THI off at +3 dB: THI alone clears it; above, THI on still leaves too much gain, so one line names both
    assert.equal(gainHint(true, false, null, '2d', settings({ harmonics: false, gainDb: 3 })), 'Sin armónicos, el clutter aclara la cavidad: activa THI.');
    const loud = settings({ harmonics: false, gainDb: 9 });
    assert.equal(gainHint(true, false, null, '2d', loud), 'Sin armónicos, el clutter aclara la cavidad: activa THI y baja la ganancia.');
    assert.equal(explainAnalysis(over, loud)[0]!.remedy, 'Activa THI y baja la ganancia.');
    assert.equal(explainAnalysis(over, settings({ harmonics: false, gainDb: 3 }))[0]!.remedy, 'Activa THI.');
    for (const frequencyMHz of [3.5, 5]) {
      const s = settings({ frequencyMHz });
      const [att] = explainAnalysis(dark, s);
      assert.equal(att!.code, 'under-gain');
      assert.equal(att!.remedy, PENETRATION);
      assert.match(att!.cause, new RegExp(`^A ${String(frequencyMHz).replace('.', ',')} MHz el haz se atenúa más`));
      assert.equal(
        gainHint(false, true, null, '2d', s),
        `Miocardio oscuro: a ${String(frequencyMHz).replace('.', ',')} MHz el haz se atenúa más. Usa Penetración (frecuencia más baja).`,
      );
    }
    // the default console: today's texts, word for word
    assert.deepEqual(explainAnalysis(over, settings()), [OVER_GAIN]);
    assert.deepEqual(explainAnalysis(dark, settings()), [UNDER_GAIN]);
    assert.equal(
      gainHint(true, false, null, '2d', settings()),
      'Exceso de ganancia: la sangre se aclara hacia el gris del miocardio. Baja la ganancia o ajusta TGC.',
    );
    assert.equal(gainHint(false, true, null, '2d', settings()), 'Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.');
    // a lowered transmit power keeps its precedence over both
    const low = settings({ powerDb: -10, frequencyMHz: 3.5, harmonics: false });
    assert.match(gainHint(false, true, echoWeakeningPowerDb(low), '2d', low), /^Potencia reducida/);
    assert.equal(explainAnalysis(analysed(low, false, true), low)[0]!.code, 'reduced-power');
  });

  it('in the simulator: HOCM A4C and a raised frequency read as diffuse loss, the sternum and costal cartilage as a rib', () => {
    const at = (caseId: string, viewId: string, frequencyMHz: number, dv = 0, du = 0) => {
      const input = baseInput({ rendererBackend: 'procedural', quality: 'low' });
      const [lo, hi] = getViewTarget(viewId).recommendedDepthRangeCm;
      const s = { ...input.settings, depthCm: Math.round((lo + hi) / 2), frequencyMHz };
      const core = new SimulatorCore(loadCaseById(caseId), { ...input, settings: s });
      try {
        core.step(0.02);
        const res = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(res?.kind === 'canonicalControl');
        core.setInput({ ...input, settings: s, probe: { ...res.control, v: res.control.v + dv, u: res.control.u + du } });
        for (let i = 0; i < 10; i++) core.step(0.033);
        const v = core.lastView!;
        const causes = explainAnalysis(v, s, '2d', input.patient);
        return { v, causes, shadow: causes.find((c) => c.code === 'shadowing'), codes: causes.map((c) => c.code) };
      } finally {
        core.dispose();
      }
    };
    // hypertrophied walls at the defaults: 2 % of the shadow lies behind an obstacle (high tier); gone at 1.75 MHz
    const hocm = at('hocm-sam', 'a4c', 2.5);
    assert.equal(hocm.v.diffuseShadow, true);
    assert.match(hocm.shadow?.cause ?? '', /^La profundidad y el miocardio atenúan el haz/);
    assert.equal(hocm.shadow?.remedy, PENETRATION);
    assert.ok(!hocm.v.hints.some((h) => /costilla|pulmón/.test(h)), hocm.v.hints.join(' / '));
    assert.equal(at('hocm-sam', 'a4c', 1.75).shadow, undefined);
    // the normal A4C at 3.5 MHz: one remedy, «Penetración», in the panel and in the hints
    const high = at('normal-excellent-window', 'a4c', 3.5);
    assert.equal(high.v.diffuseShadow, true);
    assert.equal(high.shadow?.remedy, PENETRATION);
    assert.ok(!high.codes.includes('under-gain'), high.codes.join());
    assert.ok(high.v.hints.includes('Miocardio oscuro: a 3,5 MHz el haz se atenúa más. Usa Penetración (frecuencia más baja).'), high.v.hints.join(' / '));
    const said = [...high.v.hints, ...high.causes.map((c) => c.remedy)].join(' ');
    assert.doesNotMatch(said, /[Ss]ube la ganancia|no subas la ganancia/);
    // the probe on the sternum, and costal cartilage in the path at 3.5 MHz: the rib wording, unchanged
    for (const [dv, du, f] of [[0, -2.8, 2.5], [-1.3, 0, 3.5]] as const) {
      const rib = at('normal-excellent-window', 'plax', f, dv, du);
      assert.equal(rib.v.diffuseShadow, undefined);
      assert.equal(rib.shadow?.cause.startsWith('Una costilla, el pulmón o una calcificación bloquea parte del sector'), true);
      assert.ok(
        rib.v.hints.includes(
          'Gran parte del corazón está en sombra: probablemente hay costilla o pulmón en el trayecto. Desplaza la sonda al espacio intercostal.',
        ),
        rib.v.hints.join(' / '),
      );
    }
  });
});

describe('Depth and plane causes follow the recognised view', () => {
  const at = (bestViewId: string | null, depth: number, depthCm: number, plane = 1): CausalExplanation[] =>
    explainAnalysis(
      { ...gainFailing({}), bestViewId, components: { plane, landmarks: 1, geometry: 1, centering: 1, depth, gain: 1, artifacts: 1 } },
      settings({ depthCm }),
    );
  const depthCause = (cs: CausalExplanation[]) => cs.find((c) => c.code === 'depth')?.cause;

  it('reads the direction from the view’s recommended range, as the hint does', () => {
    // PSAX apex 10-14 cm: 17 cm is too deep, as its hint says (a fixed 18 cm called it insufficient)
    assert.equal(depthCause(at('psax-apex', 0.63, 17)), 'Profundidad excesiva para la vista.');
    assert.equal(depthCause(at('subcostal-4c', 0.6, 16)), 'Profundidad insuficiente para la vista.');
    assert.equal(depthCause(at('a4c', 0.5, 22)), 'Profundidad excesiva para la vista.');
  });

  it('names neither the depth nor the plane when no view is recognised', () => {
    const codes = at(null, 0, 16, 0).map((c) => c.code);
    assert.ok(!codes.includes('depth') && !codes.includes('oblique-plane'), codes.join());
  });

  it('names the missing landmarks by their labels; by id on analyses from saved reports', () => {
    const v: ViewAnalysis = {
      ...gainFailing({}),
      components: { plane: 1, landmarks: 0.4, geometry: 1, centering: 1, depth: 1, gain: 1, artifacts: 1 },
      missingLandmarks: ['pap-pm'],
    };
    const cause = (a: ViewAnalysis) => explainAnalysis(a, settings()).find((c) => c.code === 'missing-landmarks')?.cause;
    assert.equal(cause({ ...v, landmarkLabels: { 'pap-pm': 'Papilar posteromedial' } }), 'Faltan referencias de la vista: Papilar posteromedial.');
    assert.equal(cause(v), 'Faltan referencias de la vista: pap-pm.');
  });

  it('names the sector as the remedy only when a narrowed sector alone left the landmarks out, and splits partial subsets', () => {
    const v: ViewAnalysis = {
      ...gainFailing({}),
      components: { plane: 1, landmarks: 0.4, geometry: 1, centering: 1, depth: 1, gain: 1, artifacts: 1 },
      missingLandmarks: ['tv', 'ra', 'rv'],
      landmarkLabels: { tv: 'Válvula tricúspide', ra: 'Aurícula derecha', rv: 'Ventrículo derecho' },
    };
    const remedy = (a: ViewAnalysis) => explainAnalysis(a, settings()).find((c) => c.code === 'missing-landmarks')?.remedy;
    assert.equal(
      remedy({ ...v, sectorLimitedLandmarks: ['tv', 'ra', 'rv'] }),
      'Amplía el sector hasta incluirlas; estrecharlo solo sube el frame rate.',
    );
    // Proper subset with 1 remaining shadowed landmark -> singular «quede»
    assert.equal(
      remedy({ ...v, sectorLimitedLandmarks: ['tv', 'ra'] }),
      'Amplía el sector para incluir Válvula tricúspide, Aurícula derecha; para Ventrículo derecho, ajusta la profundidad y el ángulo y comprueba que no quede bajo una sombra.',
    );
    // Proper subset with 2 remaining shadowed landmarks -> plural «queden»
    assert.equal(
      remedy({ ...v, sectorLimitedLandmarks: ['ra'] }),
      'Amplía el sector para incluir Aurícula derecha; para Válvula tricúspide, Ventrículo derecho, ajusta la profundidad y el ángulo y comprueba que no queden bajo una sombra.',
    );
    assert.match(remedy(v) ?? '', /^Ajusta la profundidad y el ángulo/);
  });
});

describe('Tutor TGC coherence between hints and «Por qué»', () => {
  it('diagnoses lowered and raised TGC bands coherently in gainHint and explainAnalysis without blaming global gain', () => {
    const def = settings({ gainDb: -3 });
    // Lowered TGC over LV myocardium: both hint and «Por qué» name TGC, never global gain
    const lowTgcV = gainFailing({ overgain: false, darkMyocardium: true, lvTgcDb: -8 });
    const [lowCause] = explainAnalysis(lowTgcV, def, '2d');
    assert.equal(lowCause!.code, 'under-gain');
    assert.match(lowCause!.cause, /La TGC está bajada/);
    assert.match(lowCause!.remedy, /Sube las bandas de TGC.*Reset en TGC/);
    assert.doesNotMatch(lowCause!.cause, /Ganancia insuficiente/);
    assert.equal(
      gainHint(false, true, null, '2d', def, -8),
      'Miocardio oscuro: la TGC está bajada a esa profundidad. Sube esas bandas o pulsa Reset en TGC.',
    );

    // Raised TGC over LV cavity: both hint and «Por qué» name TGC, never global gain
    const highTgcV = gainFailing({ overgain: true, darkMyocardium: false, lvBloodTgcDb: 10 });
    const [highCause] = explainAnalysis(highTgcV, def, '2d');
    assert.equal(highCause!.code, 'over-gain');
    assert.match(highCause!.cause, /La TGC está subida/);
    assert.match(highCause!.remedy, /Baja las bandas de TGC.*Reset en TGC/);
    assert.doesNotMatch(highCause!.cause, /Ganancia global excesiva/);
    assert.equal(
      gainHint(true, false, null, '2d', def, 0, false, 10),
      'Sobreganancia por profundidad: la TGC está subida en la cavidad. Baja esas bandas o pulsa Reset en TGC.',
    );

    // When global gain is the larger cut/boost, global gain stays the cause
    assert.deepEqual(
      explainAnalysis(gainFailing({ overgain: false, darkMyocardium: true, lvTgcDb: -4 }), settings({ gainDb: -15 }), '2d'),
      [UNDER_GAIN],
    );
    assert.deepEqual(
      explainAnalysis(gainFailing({ overgain: true, darkMyocardium: false, lvBloodTgcDb: 4 }), settings({ gainDb: 15 }), '2d'),
      [OVER_GAIN],
    );

    // Non-2D modalities (no TGC sliders on console) keep the standard gain wording
    for (const modality of ['color', 'pw', 'm-mode'] as const) {
      assert.deepEqual(explainAnalysis(lowTgcV, def, modality), [UNDER_GAIN]);
      assert.deepEqual(explainAnalysis(highTgcV, def, modality), [OVER_GAIN]);
      assert.equal(
        gainHint(true, false, null, modality, def, 0, false, 10),
        'Exceso de ganancia: la sangre se aclara hacia el gris del miocardio. Baja la ganancia o ajusta TGC.',
      );
    }

    // THI off and raised frequency keep precedence over TGC
    assert.match(explainAnalysis(highTgcV, settings({ harmonics: false }), '2d')[0]!.cause, /THI apagado/);
    assert.match(explainAnalysis(lowTgcV, settings({ frequencyMHz: 3.5 }), '2d')[0]!.cause, /3,5 MHz/);
  });

  it('in the simulator, lowered and raised TGC bands expose lvTgcDb/lvBloodTgcDb and keep hints and «Por qué» aligned', () => {
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low' });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(res?.kind === 'canonicalControl');

      // 1. Lowered TGC over near/mid LV
      const lowSettings = { ...inp.settings, gainDb: -3, tgcDb: [-12, -12, -12, -6, 0, 0, 0, 0] };
      core.setInput({ ...inp, probe: res.control, settings: lowSettings });
      for (let i = 0; i < 10; i++) core.step(0.033);
      const lowV = core.lastView!;
      assert.ok((lowV.lvTgcDb ?? 0) <= -3, `expected lvTgcDb <= -3, got ${lowV.lvTgcDb}`);
      assert.ok(lowV.hints.some((h) => /TGC está bajada/.test(h)), lowV.hints.join(' | '));
      const lowCause = explainAnalysis(lowV, lowSettings, '2d', inp.patient).find((c) => c.code === 'under-gain');
      assert.ok(lowCause && /TGC está bajada/.test(lowCause.cause), JSON.stringify(lowCause));

      // 2. Raised focal TGC over LV cavity
      const highSettings = { ...inp.settings, gainDb: 3, tgcDb: [0, 15, 15, 15, 15, 0, 0, 0] };
      core.setInput({ ...inp, probe: res.control, settings: highSettings });
      for (let i = 0; i < 10; i++) core.step(0.033);
      const highV = core.lastView!;
      assert.ok((highV.lvBloodTgcDb ?? 0) >= 6, `expected lvBloodTgcDb >= 6, got ${highV.lvBloodTgcDb}`);
      assert.ok(highV.hints.some((h) => /TGC está subida/.test(h)), highV.hints.join(' | '));
      const highCause = explainAnalysis(highV, highSettings, '2d', inp.patient).find((c) => c.code === 'over-gain');
      assert.ok(highCause && /TGC está subida/.test(highCause.cause), JSON.stringify(highCause));
    } finally {
      core.dispose();
    }
  });
});

describe('Fundamental clutter-limited contrast tutor (no gain/THI infinite loop)', () => {
  it('directs the learner to enable THI instead of raising gain when clutterLimitedFundamental is set', () => {
    const fundamental = settings({ harmonics: false, gainDb: -14 });
    const v = gainFailing({ overgain: false, darkMyocardium: true, clutterLimitedFundamental: true });

    const hint = gainHint(false, true, null, '2d', fundamental, 0, false, 0, true);
    assert.match(hint, /activa THI/i);
    assert.doesNotMatch(hint, /[Ss]ube la ganancia\./);

    const [cause] = explainAnalysis(v, fundamental, '2d');
    assert.equal(cause?.code, 'under-gain');
    assert.equal(cause?.remedy, 'Activa THI.');
    assert.match(cause?.cause ?? '', /THI apagado/);
    assert.doesNotMatch(cause?.remedy ?? '', /[Ss]ube la ganancia/);

    // Under a shadow, does not strip «; no subas la ganancia» because the remedy is THI, not raising gain
    const withShadow = explainAnalysis({ ...v, shadowFraction: 0.4 }, fundamental, '2d');
    assert.match(withShadow.find((c) => c.code === 'shadowing')!.remedy, /; no subas la ganancia\.$/);

    // Reduced transmit power keeps precedence over clutterLimitedFundamental
    const lowPower = settings({ harmonics: false, powerDb: -10, gainDb: -3 });
    const [rp] = explainAnalysis({ ...v, reducedPowerDb: -10 }, lowPower, '2d');
    assert.equal(rp?.code, 'reduced-power');
    assert.match(gainHint(false, true, -10, '2d', lowPower, 0, false, 0, true), /^Potencia reducida/);

    // Without clutterLimitedFundamental (or with THI already on), UNDER_GAIN stays unchanged
    assert.deepEqual(explainAnalysis(gainFailing({ overgain: false, darkMyocardium: true }), fundamental, '2d'), [UNDER_GAIN]);
    assert.deepEqual(explainAnalysis(v, settings({ harmonics: true }), '2d'), [UNDER_GAIN]);
  });

  it('in the simulator, fundamental mode after Auto-Opt directs to THI while severe −20 dB undergain still asks to raise gain', () => {
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low' });
    for (const caseId of ['normal-excellent-window', 'hfref-severe-mr'] as const) {
      const core = new SimulatorCore(loadCaseById(caseId), inp);
      try {
        const a4c = canonicalControl(getViewTarget('a4c'), core.models.heart, core.models.thorax);
        const s0 = { ...inp.settings, harmonics: false };
        core.setInput({ ...inp, probe: a4c, settings: s0 });
        for (let i = 0; i < 6; i++) core.step(0.05);
        const opt = core.request({ kind: 'autoOpt' });
        assert.ok(opt?.kind === 'autoOpt');

        const sAuto = { ...s0, gainDb: opt.gainDb, tgcDb: opt.tgcDb };
        core.setInput({ ...inp, probe: a4c, settings: sAuto });
        for (let i = 0; i < 6; i++) core.step(0.05);
        const vAuto = core.lastView!;
        assert.equal(vAuto.overgain, false, `${caseId} autoOpt overgain`);
        assert.equal(vAuto.darkMyocardium, true, `${caseId} autoOpt darkMyocardium`);
        assert.equal(vAuto.clutterLimitedFundamental, true, `${caseId} autoOpt clutterLimitedFundamental`);
        assert.ok(
          vAuto.hints.some((h) => /activa THI/i.test(h)),
          `${caseId} hints: ${JSON.stringify(vAuto.hints)}`,
        );
        assert.ok(
          !vAuto.hints.some((h) => /Sube la ganancia\./.test(h)),
          `${caseId} must not loop back to Sube la ganancia: ${JSON.stringify(vAuto.hints)}`,
        );
        const autoCause = explainAnalysis(vAuto, sAuto, '2d', inp.patient).find((c) => c.code === 'under-gain');
        assert.equal(autoCause?.remedy, 'Activa THI.', `${caseId} cause: ${JSON.stringify(autoCause)}`);

        // Severe genuine undergain (−20 dB) keeps standard «Ganancia insuficiente»
        const sLow = { ...s0, gainDb: -20 };
        core.setInput({ ...inp, probe: a4c, settings: sLow });
        for (let i = 0; i < 6; i++) core.step(0.05);
        const vLow = core.lastView!;
        assert.equal(vLow.clutterLimitedFundamental, undefined, `${caseId} −20 dB must not set clutterLimitedFundamental`);
        assert.ok(
          vLow.hints.includes('Ganancia insuficiente: el miocardio se ve oscuro. Sube la ganancia.'),
          `${caseId} −20 dB hints: ${JSON.stringify(vLow.hints)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
