import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement, isValidElement, type ReactNode } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import { constrainAcquisition } from '@/simulator/core/acquisitionInput';
import {
  acquisitionOutput,
  type AcquisitionOutput,
  type OutputPart,
} from '@/simulator/core/acousticOutputModes';
import type { SimOutput } from '@/simulator/core/protocol';
import { TRACK3_ISPTA3_MW_PER_CM2, type OutputLimit } from '@/simulator/renderer/acoustic/acousticOutput';
import { isSpectralModality } from '@/simulator/renderer/modality';
import { ImageHud } from '../ImageHud';
import { Slider } from '../controls';
import { formatOutputIndex } from '../format';
import {
  AcousticOutputCard,
  AcousticOutputView,
  outputAnnouncement,
  outputNotes,
  outputTiles,
  powerHandlers,
  thermalTimeLimitMin,
  tileName,
  type AcousticOutputViewProps,
} from './AcousticOutputCard';

/** A made-up output: the card's rules are checked on the values it displays, not on the acoustic model's numbers. */
function output(o: Partial<AcquisitionOutput> = {}): AcquisitionOutput {
  return {
    mi: 0.5,
    tis: 0.5,
    tib: 0.5,
    isptaMWcm2: 100,
    stationary: false,
    limited: false,
    limitedBy: [],
    parts: [],
    ...o,
  };
}

/** One listed component; only the fields the card reads. */
function part(
  label: string,
  kind: OutputPart['kind'],
  mi: number,
  tis: number,
  tib: number,
  limitedBy: OutputLimit[] = [],
): OutputPart {
  return { label, kind, mi, tis, tib, isptaMWcm2: 50, limited: limitedBy.length > 0, limitedBy } as OutputPart;
}

/** The output of a made-up set of parts, its indices summed as the model sums them (the MI the largest). */
function combined(parts: OutputPart[], o: Partial<AcquisitionOutput> = {}): AcquisitionOutput {
  const limitedBy = (['mi', 'ispta', 'ti'] as const).filter((l) => parts.some((p) => p.limitedBy.includes(l)));
  return output({
    mi: Math.max(...parts.map((p) => p.mi)),
    tis: parts.reduce((s, p) => s + p.tis, 0),
    tib: parts.reduce((s, p) => s + p.tib, 0),
    stationary: parts.some((p) => p.kind !== 'bmode' && p.kind !== 'color'),
    limited: limitedBy.length > 0,
    limitedBy,
    parts,
    ...o,
  });
}

/** The TIB values the TIB tile's tooltip lists for each component, and the tile's value. */
function renderedTib(html: string): { parts: number[]; tile: number | null } {
  const tipText = /data-tip="([^"]*)"[^>]*>\s*<span class="ao-head"><span class="ao-label">TIB</.exec(html)?.[1] ?? '';
  const listed = /Aportes \(cada uno redondeado\): ([^.]*(?:\.\d[^.]*)*)\./.exec(tipText)?.[1] ?? '';
  const tile = /ao-label">TIB<\/span>.*?<span class="ao-value">([^<]+)</.exec(html)?.[1];
  return {
    parts: [...listed.matchAll(/ (\d+\.\d)/g)].map((m) => Number(m[1])),
    tile: tile === undefined ? null : Number(tile),
  };
}

const training = (t: string) => t;
/** Exam mode: the teaching tooltips are dropped (useTip). */
const exam = (): string | undefined => undefined;

function props(o: Partial<AcousticOutputViewProps> = {}): AcousticOutputViewProps {
  return {
    out: output(),
    frozen: false,
    spectralMode: false,
    power2dDb: 0,
    powerDopplerDb: 0,
    onPower2d: () => {},
    onPowerDoppler: () => {},
    tip: training,
    ...o,
  };
}

const render = (p: AcousticOutputViewProps) => renderToStaticMarkup(createElement(AcousticOutputView, p));

interface SliderProps {
  label: string;
  value: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}

/** The power sliders of the card with their props: the view is a pure function of its props, so its tree is read. */
function sliders(p: AcousticOutputViewProps): SliderProps[] {
  const found: SliderProps[] = [];
  const walk = (n: ReactNode): void => {
    if (Array.isArray(n)) {
      n.forEach(walk);
      return;
    }
    if (!isValidElement<{ children?: ReactNode }>(n)) return;
    if (n.type === Slider) found.push(n.props as unknown as SliderProps);
    walk(n.props.children);
  };
  walk(AcousticOutputView(p));
  return found;
}

/** The tile markup of one index, from its group to the next tile. */
function tileHtml(html: string, label: string): string {
  const start = html.indexOf(`<span class="ao-label">${label}</span>`);
  assert.ok(start >= 0, `tile ${label} rendered`);
  const open = html.lastIndexOf('<div class="ao-tile', start);
  const next = html.indexOf('<div class="ao-tile', start);
  return html.slice(open, next < 0 ? html.indexOf('</div></div>', start) + 6 : next);
}

/**
 * Server rendering reads a zustand store's initial state (its server snapshot), so a state to render is staged there and
 * put back afterwards. Each test file runs in its own process.
 */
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

describe('Salida acústica · ALARA card', () => {
  it('in PW, TDI and CW offers a 2D and a Doppler power, each bound to its own setting', () => {
    const calls: string[] = [];
    const p = props({
      spectralMode: true,
      power2dDb: -10,
      powerDopplerDb: -6,
      onPower2d: (v) => calls.push(`2d ${v}`),
      onPowerDoppler: (v) => calls.push(`doppler ${v}`),
    });
    const s = sliders(p);
    assert.deepEqual(
      s.map((x) => [x.label, x.value]),
      [
        ['Potencia 2D', -10],
        ['Potencia Doppler', -6],
      ],
    );
    s[0]!.onChange(-3);
    s[1]!.onChange(-12);
    assert.deepEqual(calls, ['2d -3', 'doppler -12']);
    const html = render(p);
    assert.match(html, /aria-label="Potencia 2D"[^>]*value="-10"/);
    assert.match(html, /aria-label="Potencia Doppler"[^>]*value="-6"/);
    assert.match(html, /<span class="val">−10 dB<\/span>/);
    assert.match(html, /<span class="val">−6 dB<\/span>/);
    // the Doppler tip no longer promises a lower MI on the card: the MI shown is usually the duplex 2D one
    assert.match(html, /El MI de la tarjeta es el mayor de los componentes, casi siempre el del 2D/);
    assert.doesNotMatch(html, /bajarla reduce MI y TI y la señal espectral/);
  });

  it('in 2D, colour and M-mode offers one power, the 2D setting', () => {
    const calls: number[] = [];
    const s = sliders(props({ power2dDb: -4, onPower2d: (v) => calls.push(v), onPowerDoppler: () => calls.push(NaN) }));
    assert.deepEqual(
      s.map((x) => [x.label, x.value]),
      [['Potencia', -4]],
    );
    s[0]!.onChange(-5);
    assert.deepEqual(calls, [-5]);
  });

  it('prints the I_SPTA.3 unit in the tile, also in exam mode where the tooltips are gone', () => {
    const html = render(props({ tip: exam, out: output({ isptaMWcm2: 503.4 }) }));
    assert.doesNotMatch(html, /data-tip=/);
    const tile = tileHtml(html, 'I_SPTA.3');
    assert.match(tile, /<span class="ao-value">503<\/span><span class="ao-unit">mW\/cm²<\/span>/);
    // MI and the thermal indices are dimensionless
    assert.doesNotMatch(tileHtml(html, 'MI'), /ao-unit/);
  });

  it('asks for nothing at the usual values: the MI and I_SPTA.3 the console holds, a TIS up to 2', () => {
    // the default colour A4C reads MI 1.4 and TIS 1.1: no level, no note (it said «vigilar» twice and two sentences)
    const usual = output({ mi: 1.4, tis: 1.1, isptaMWcm2: 74 });
    assert.ok(outputTiles(usual).every((t) => t.lvl === 'ok' && t.word === ''), JSON.stringify(outputTiles(usual)));
    assert.deepEqual(outputNotes(usual), []);
    assert.equal(outputAnnouncement(usual), '');
    assert.doesNotMatch(render(props({ out: usual })), /ao-notes|ao-level/);
    // the MI and I_SPTA.3 stay ok up to the limits the console holds them to
    assert.ok(outputTiles(output({ mi: 1.9, isptaMWcm2: 719 })).every((t) => t.lvl === 'ok'));
  });

  it('times the study by the displayed TIS (AIUM): an hour or less above 2', () => {
    // 2.04 shows as 2.0: not above 2, whatever the unrounded value
    const below = output({ tis: 2.04 });
    assert.equal(outputTiles(below).find((t) => t.label === 'TIS')?.text, '2.0');
    assert.equal(thermalTimeLimitMin(2), null);
    assert.deepEqual(outputNotes(below), []);
    // 2.06 shows as 2.1: the band's time, with the prose's decimal comma
    const above = output({ tis: 2.06 });
    const tis = outputTiles(above).find((t) => t.label === 'TIS')!;
    assert.equal(tis.lvl, 'warn');
    assert.equal(tis.word, 'hasta 60 min');
    assert.deepEqual(outputNotes(above), ['TIS 2,1: explora hasta 60 min (AIUM) o baja la potencia.']);
    // the bands of AIUM Table 2
    assert.deepEqual(
      [1, 1.9, 2.1, 2.5, 2.6, 3, 3.1, 4.1, 5.1].map(thermalTimeLimitMin),
      [null, null, 60, 60, 15, 15, 4, 1, 0.25],
    );
    assert.equal(outputTiles(output({ tis: 3.1 })).find((t) => t.label === 'TIS')?.lvl, 'bad');
    assert.equal(outputTiles(output({ tis: 5.2 })).find((t) => t.label === 'TIS')?.word, 'hasta 15 s');
    // with a Doppler beam the Doppler power is the one to lower
    const pwHot = output({
      stationary: true,
      tis: 2.3,
      tib: 4,
      parts: [part('2D', 'bmode', 1.4, 0.2, 0.2), part('PW', 'pulsed', 0.5, 2.1, 3.8)],
    });
    assert.deepEqual(outputNotes(pwHot), ['TIS 2,3: explora hasta 60 min (AIUM) o baja la potencia Doppler.']);
    // the TIB counts with bone at the focus, which a transthoracic beam does not meet: no level, no note
    const pw = output({
      stationary: true,
      tis: 1.3,
      tib: 2.94,
      parts: [part('2D', 'bmode', 1.4, 0.2, 0.2), part('PW', 'pulsed', 0.5, 1.1, 2.7)],
    });
    assert.equal(outputTiles(pw).find((t) => t.label === 'TIB')?.lvl, 'ok');
    assert.deepEqual(outputNotes(pw), []);
    assert.match(outputTiles(pw).find((t) => t.label === 'TIB')!.tip, /se vigila el TIS/);
    // TIB only with a stationary beam
    assert.deepEqual(
      outputTiles(output()).map((t) => t.label),
      ['MI', 'TIS', 'I_SPTA.3'],
    );
    assert.deepEqual(
      outputTiles(pw).map((t) => t.label),
      ['MI', 'TIS', 'TIB', 'I_SPTA.3'],
    );
  });

  it('says a level in words, in the tile and in its accessible name, not by colour alone', () => {
    const html = render(props({ out: output({ tis: 2.6 }) }));
    const tis = tileHtml(html, 'TIS');
    assert.match(tis, /class="ao-tile warn" role="group" aria-label="TIS 2\.6, hasta 15 min"/);
    assert.match(tis, /<span class="ao-level">hasta 15 min<\/span>/);
    // an ok tile has no word
    const ok = outputTiles(output()).find((t) => t.label === 'MI')!;
    assert.equal(tileName(ok), 'MI 0.5');
    assert.doesNotMatch(tileHtml(render(props()), 'MI'), /ao-level/);
  });

  it('keeps changing numbers out of live regions; each component\u2019s share sits in its index\u2019s tooltip', () => {
    const pw = output({
      stationary: true,
      tis: 2.3,
      tib: 2.9,
      mi: 1.4,
      parts: [part('2D', 'bmode', 1.4, 0.2, 0.2), part('PW', 'pulsed', 0.5, 2.1, 2.7)],
    });
    const html = render(props({ out: pw, spectralMode: true }));
    // the visible notes are static text
    assert.match(html, /<p class="ao-notes">TIS 2,3:/);
    // the only live region carries threshold states, no measured value
    const live = [...html.matchAll(/role="status"[^>]*>([^<]*)</g)].map((m) => m[1]);
    assert.deepEqual(live, ['Exploración recomendada de hasta 60 minutos.']);
    assert.equal(outputAnnouncement(pw), outputAnnouncement({ ...pw, tis: 2.4, tib: 2.2, mi: 1.2 }));
    assert.notEqual(outputAnnouncement(pw), outputAnnouncement({ ...pw, tis: 1.6, tib: 0.9 }));
    // a limit engaging is a state too, named without a value
    assert.match(
      outputAnnouncement({ ...pw, limited: true, limitedBy: ['ispta'] }),
      /^Potencia limitada por la I SPTA\.3\. Exploración recomendada/,
    );
    // no breakdown under the tiles: each tile's tooltip lists its components
    assert.doesNotMatch(html, /ao-parts/);
    assert.match(tileHtml(html, 'MI'), /Aportes \(cada uno redondeado\): 2D 1\.4 · PW 0\.5\./);
    assert.match(tileHtml(html, 'TIS'), /Aportes \(cada uno redondeado\): 2D 0\.2 · PW 2\.1\./);
    assert.match(tileHtml(html, 'TIB'), /Aportes \(cada uno redondeado\): 2D 0\.2 · PW 2\.7\./);
    // one component: nothing to break down
    assert.doesNotMatch(render(props()), /Aportes/);
    // the card's text classes are its own: the global .small (12 px, --muted) would override them
    assert.doesNotMatch(html, /class="[^"]*\bsmall\b/);
  });

  it('calls the MI an indicator, not a probability', () => {
    const tip = outputTiles(output()).find((t) => t.label === 'MI')!.tip;
    assert.match(tip, /indicador adimensional \(no una probabilidad\) del riesgo de efectos mecánicos/);
    assert.doesNotMatch(tip, /probabilidad de efectos/);
  });

  it('labels the indices of a frozen image as such', () => {
    const html = render(props({ frozen: true }));
    assert.match(html, /<p class="ao-frozen">Índices de la imagen congelada\.<\/p>/);
    assert.match(html, /aria-label="Índices de salida acústica de la imagen congelada"/);
    assert.doesNotMatch(render(props()), /ao-frozen/);
  });

  it('names the limit that held a component, and its part of a shared limit, never a maximum the tiles do not show', () => {
    // The finding's corner: in TDI the 2D held to its part of the I_SPTA.3 (its share of the transmit time) while the
    // tiles read MI 1.8 and 260 mW/cm². The card said «recortó la salida al máximo regulatorio»: the output is not at
    // the limit, one component is at its part of it
    const tdi = combined([part('2D', 'bmode', 1.83, 0.3, 0.3, ['ispta']), part('TDI', 'pulsed', 0.4, 0.2, 0.6)], {
      isptaMWcm2: 259.8,
    });
    const notes = outputNotes(tdi);
    assert.equal(
      notes[0],
      'Límite FDA Track 3, I_SPTA.3 ≤ 720 mW/cm²: el equipo limitó la potencia del 2D a su parte del límite, repartido entre los componentes.',
    );
    assert.doesNotMatch(notes.join(' '), /máximo|recort/);
    assert.match(outputAnnouncement(tdi), /^Potencia limitada por la I SPTA\.3\.$/);
    assert.doesNotMatch(outputAnnouncement(tdi), /máximo|recort/);
    // the MI limit holds each component (no part of it to share); several limits each get their note, in the model's
    // order, naming the components they hold
    const cmm = combined([
      part('2D', 'bmode', 1.9, 0.2, 0.2, ['mi']),
      part('Modo M', 'mline', 1.9, 0.2, 0.4, ['mi']),
      part('Color M', 'colorLine', 1.1, 0.6, 1.5, ['ispta']),
    ]);
    assert.deepEqual(outputNotes(cmm).slice(0, 2), [
      'Límite FDA Track 3, MI ≤ 1,9: el equipo limitó la potencia del 2D y del modo M.',
      'Límite FDA Track 3, I_SPTA.3 ≤ 720 mW/cm²: el equipo limitó la potencia del color M a su parte del límite, repartido entre los componentes.',
    ]);
    assert.match(outputAnnouncement(cmm), /^Potencia limitada por el MI y la I SPTA\.3\.$/);
    // the TI ceiling is the console's design, not Track 3
    const hprf = combined([part('2D', 'bmode', 1.4, 0.2, 0.2), part('PW', 'pulsed', 0.9, 3.1, 5.8, ['ti'])]);
    const [tiNote] = outputNotes(hprf);
    assert.equal(
      tiNote,
      'Límite de diseño, TIS y TIB ≤ 6 (la FDA pide justificar un TI mayor): el equipo limitó la potencia del PW a su parte del límite, repartido entre los componentes.',
    );
    assert.doesNotMatch(tiNote!, /Track 3/);
    assert.match(outputAnnouncement(hprf), /^Potencia limitada por el tope de diseño del TI\. Exploración recomendada de hasta 4 minutos\.$/);
    // one component alone: nothing to share and no component to name
    const alone = combined([part('2D', 'bmode', 1.9, 0.8, 0.8, ['mi'])]);
    assert.equal(outputNotes(alone)[0], 'Límite FDA Track 3, MI ≤ 1,9: el equipo limitó la potencia.');
    // no limit, no note and no announcement of one
    const free = combined([part('2D', 'bmode', 1.4, 0.2, 0.2), part('PW', 'pulsed', 0.6, 0.9, 2.2)]);
    assert.ok(!outputNotes(free).some((n) => /Límite|limitó/.test(n)), outputNotes(free).join(' '));
    assert.doesNotMatch(outputAnnouncement(free), /limitada/);
  });

  it('lists every part’s TIB in the TIB tooltip while the tile shows their sum', () => {
    // The scanned 2D of a duplex has a TIB (its TIS) that the tile adds: unlisted, the parts fell short of the tile
    // (the default PW: tile 2.4, listed 2.2)
    const pw = combined([part('2D', 'bmode', 1.4, 0.206, 0.206), part('PW', 'pulsed', 0.6, 0.89, 2.2)]);
    assert.deepEqual(renderedTib(render(props({ out: pw, spectralMode: true }))), { parts: [0.2, 2.2], tile: 2.4 });
    // no stationary beam, no TIB tile
    const colour = combined([part('2D', 'bmode', 1.4, 0.245, 0.245), part('Color', 'color', 1.1, 0.888, 0.888)]);
    assert.doesNotMatch(render(props({ out: colour })), /TIB/);
    // exam mode drops the tooltips, and with them the breakdown
    assert.doesNotMatch(render(props({ out: pw, spectralMode: true, tip: exam })), /Aportes/);
  });
});

describe('AcousticOutputCard on the stores', () => {
  const sim = useSimStore.getInitialState();
  const live = {
    settings: sim.settings,
    color: sim.color,
    spectral: sim.spectral,
    modality: sim.modality,
    gateDepthCm: sim.gateDepthCm,
  };
  const card = () => renderToStaticMarkup(createElement(AcousticOutputCard));
  const hud = () => renderToStaticMarkup(createElement(ImageHud));
  /** The HUD's «MI x · TIS y» and the card's tiles must read the same numbers. */
  const hudIndices = (html: string) => /MI (\d+\.\d) · TIS (\d+\.\d)/.exec(html)?.slice(1);
  const cardIndices = (html: string) =>
    ['MI', 'TIS'].map((l) => new RegExp(`ao-label">${l}</span>.*?<span class="ao-value">([^<]+)<`).exec(html)?.[1]);

  it('live, computes the console output and shows one power in 2D', () => {
    const html = card();
    const expected = acquisitionOutput(live);
    assert.deepEqual(cardIndices(html), [formatOutputIndex(expected.mi), formatOutputIndex(expected.tis)]);
    assert.deepEqual(hudIndices(hud()), cardIndices(html));
    assert.equal((html.match(/type="range"/g) ?? []).length, live.modality === '2d' ? 1 : 2);
    assert.doesNotMatch(html, /ao-frozen/);
  });

  it('live in PW, the 2D slider edits the settings power and the Doppler slider the spectral one', () => {
    staged(
      useSimStore,
      {
        modality: 'pw',
        settings: { ...sim.settings, powerDb: -8 },
        spectral: { ...sim.spectral, powerDb: -5 },
      },
      () => {
        const html = card();
        assert.match(html, /aria-label="Potencia 2D"[^>]*value="-8"/);
        assert.match(html, /aria-label="Potencia Doppler"[^>]*value="-5"/);
      },
    );
  });

  it('wires «Potencia 2D» to the console power and «Potencia Doppler» to the spectral power, on the store', () => {
    // Server rendering never moves a slider: the wiring the card passes its sliders is driven here on the live store
    const saved = { settings: useSimStore.getState().settings, spectral: useSimStore.getState().spectral };
    try {
      useSimStore.setState({
        settings: { ...saved.settings, powerDb: 0 },
        spectral: { ...saved.spectral, powerDb: 0 },
      });
      const { onPower2d, onPowerDoppler } = powerHandlers(useSimStore.getState());
      onPower2d(-7);
      assert.equal(useSimStore.getState().settings.powerDb, -7);
      assert.equal(useSimStore.getState().spectral.powerDb, 0, 'the 2D slider leaves the Doppler power');
      onPowerDoppler(-11);
      assert.equal(useSimStore.getState().spectral.powerDb, -11);
      assert.equal(useSimStore.getState().settings.powerDb, -7, 'the Doppler slider leaves the 2D power');
    } finally {
      useSimStore.setState(saved);
    }
    assert.equal(useSimStore.getState().settings, saved.settings);
  });

  it('on the model, a component held to its part of the I_SPTA.3 under a lower sum is told so', () => {
    // with the 2D power lowered, a later component keeps the part of the 720 mW/cm² the 2D leaves it at full power: it
    // can be held there while the tile reads well under 720, where «al máximo regulatorio» was false
    let found: AcquisitionOutput | null = null;
    search: for (const modality of ['cw', 'pw', 'tdi', 'cmm', 'm-mode', 'color'] as const)
      for (const frequencyMHz of [1.5, 2, 2.5, 3])
        for (const focusCm of [2, 4])
          for (const harmonics of [true, false])
            for (const powerDb of [-3, -6, -10]) {
              const out = acquisitionOutput(
                constrainAcquisition({
                  ...live,
                  modality,
                  settings: { ...live.settings, frequencyMHz, depthCm: 6, sectorDeg: 30, focusCm, harmonics, powerDb },
                }),
              );
              if (out.limitedBy.includes('ispta') && out.isptaMWcm2 < TRACK3_ISPTA3_MW_PER_CM2 - 50) {
                found = out;
                break search;
              }
            }
    assert.ok(found, 'no component held to its I_SPTA.3 part under a lower sum: revisit this fixture');
    const held = found.parts.filter((p) => p.limitedBy.includes('ispta'));
    assert.ok(held.length > 0 && held.every((p) => p.limited));
    const note = outputNotes(found).find((n) => n.includes('I_SPTA.3'));
    assert.ok(note, outputNotes(found).join(' '));
    assert.match(note, /: el equipo limitó la potencia del .* a su parte del límite, repartido entre los componentes\.$/);
    assert.doesNotMatch(outputNotes(found).join(' '), /máximo|recort/);
    assert.ok(Number(outputTiles(found).find((t) => t.label === 'I_SPTA.3')!.text) < TRACK3_ISPTA3_MW_PER_CM2);
  });

  it('at the console defaults, the TIB each part lists adds up to the TIB tile within rounding', () => {
    for (const modality of ['m-mode', 'cmm', 'pw', 'tdi', 'cw'] as const) {
      const out = acquisitionOutput(constrainAcquisition({ ...live, modality }));
      assert.ok(out.stationary && out.parts.length > 1, modality);
      const tib = renderedTib(render(props({ out, spectralMode: isSpectralModality(modality) })));
      assert.equal(tib.parts.length, out.parts.length, `${modality}: one TIB per part`);
      const listed = tib.parts.reduce((s, x) => s + x, 0);
      // each listed value and the tile lie within 0.05 of the unrounded ones
      assert.ok(
        Math.abs(listed - tib.tile!) <= 0.05 * (out.parts.length + 1) + 1e-9,
        `${modality}: listed ${listed} vs tile ${tib.tile}`,
      );
    }
  });

  it('at the console defaults no mode asks for anything', () => {
    for (const modality of ['2d', 'color', 'm-mode', 'cmm', 'pw', 'tdi', 'cw'] as const) {
      const out = acquisitionOutput(constrainAcquisition({ ...live, modality }));
      assert.deepEqual(outputNotes(out), [], modality);
      assert.ok(outputTiles(out).every((t) => t.lvl === 'ok'), `${modality}: ${JSON.stringify(outputTiles(out))}`);
    }
  });

  it('frozen, shows the frame it was acquired with, as the HUD does, while the sliders stay on the console', () => {
    // a PW frame acquired at lower powers than the console holds now
    const frozenAcq = {
      ...live,
      modality: 'pw' as const,
      settings: { ...live.settings, powerDb: -10 },
      spectral: { ...live.spectral, powerDb: -12 },
    };
    const frozenOut = acquisitionOutput(frozenAcq);
    const liveOut = acquisitionOutput({ ...live, modality: 'pw' });
    // the test means something only if the two acquisitions read differently
    assert.notEqual(formatOutputIndex(frozenOut.tis), formatOutputIndex(liveOut.tis));
    const hudState = {
      frozen: true,
      acquisition: frozenAcq,
      heartRateBpm: 60,
      simulatedFps: 50,
      stats: {},
    } as unknown as SimOutput;
    staged(useSimStore, { modality: 'pw' }, () =>
      staged(useHudStore, { hud: hudState }, () => {
        const html = card();
        assert.match(html, /Índices de la imagen congelada\./);
        assert.deepEqual(cardIndices(html), [formatOutputIndex(frozenOut.mi), formatOutputIndex(frozenOut.tis)]);
        assert.match(html, new RegExp(`ao-label">TIB</span>.*?<span class="ao-value">${formatOutputIndex(frozenOut.tib)}<`));
        // the sliders still edit the live console, at its full power
        assert.match(html, /aria-label="Potencia 2D"[^>]*value="0"/);
        assert.match(html, /aria-label="Potencia Doppler"[^>]*value="0"/);
        // the HUD over the frozen frame prints the same indices and both powers of that frame
        const h = hud();
        assert.deepEqual(hudIndices(h), cardIndices(html));
        assert.match(h, /DR \d+ · Pot 2D −10 dB<\/span><span>Pot Doppler −12 dB<\/span>/);
      }),
    );
  });
});
