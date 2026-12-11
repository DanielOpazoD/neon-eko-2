import { useMemo } from 'react';
import { useShallow } from 'zustand/shallow';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import {
  acquisitionOutput,
  type AcquisitionOutput,
  type OutputPart,
} from '@/simulator/core/acousticOutputModes';
import {
  clampPowerDb,
  POWER_DB_MAX,
  POWER_DB_MIN,
  TI_DESIGN_MAX,
  TRACK3_ISPTA3_MW_PER_CM2,
  TRACK3_MI_MAX,
  type OutputLimit,
} from '@/simulator/renderer/acoustic/acousticOutput';
import { isSpectralModality } from '@/simulator/renderer/modality';
import { Section, Slider } from '../controls';
import { formatOutputIndex, formatPowerDb } from '../format';
import { useTip } from './useTip';

export type OutputLevel = 'ok' | 'warn' | 'bad';

/** Level of an index on the card: within the comfortable range, to watch, or high. */
function level(x: number, watch: number, high: number): OutputLevel {
  return x > high ? 'bad' : x > watch ? 'warn' : 'ok';
}

/** The level said in words, so it never rests on colour alone: shown in the tile and read in its name. */
const LEVEL_WORD: Readonly<Record<OutputLevel, string>> = { ok: '', warn: 'vigilar', bad: 'alto' };

/** One index tile as the card draws it. */
export interface OutputTile {
  label: string;
  /** The name a voice reads (the underscore of «I_SPTA.3» is notation, not something to spell out). */
  spokenLabel: string;
  /** The value as displayed, in the scanner's style: a point and one decimal (I_SPTA.3 in whole mW/cm²). */
  text: string;
  unit: string | null;
  spokenUnit: string | null;
  /** Share of the meter (0..1): the displayed value against its limit or scale end. */
  fill: number;
  lvl: OutputLevel;
  /** Teaching tooltip (the card drops it in exam mode). */
  tip: string;
}

/**
 * The indices judged on the values as displayed: a TI printed as 1.0 is never called above 1, and the tile levels,
 * the notes and the announcement all agree with the numbers on screen.
 */
function shownIndices(out: AcquisitionOutput) {
  const mi = Number(formatOutputIndex(out.mi));
  const tis = Number(formatOutputIndex(out.tis));
  const tib = Number(formatOutputIndex(out.tib));
  const ispta = Math.round(out.isptaMWcm2);
  // the thermal index to heed: the bone one when a stationary beam makes it the larger
  const bone = out.stationary && tib > tis;
  return {
    mi,
    tis,
    tib,
    ispta,
    thermal: bone ? tib : tis,
    thermalLabel: bone ? 'TIB' : 'TIS',
    thermalText: formatOutputIndex(bone ? out.tib : out.tis),
  };
}

/** The tiles of an output: MI, TIS, TIB with a stationary beam only, and I_SPTA.3 with its unit. */
export function outputTiles(out: AcquisitionOutput): OutputTile[] {
  const v = shownIndices(out);
  const f = formatOutputIndex;
  const tiles: OutputTile[] = [
    {
      label: 'MI',
      spokenLabel: 'MI',
      text: f(out.mi),
      unit: null,
      spokenUnit: null,
      fill: v.mi / TRACK3_MI_MAX,
      lvl: level(v.mi, 0.7, 1.5),
      tip: 'Índice mecánico = p_r.3/√f: indicador adimensional (no una probabilidad) del riesgo de efectos mecánicos (cavitación). Límite FDA: 1,9.',
    },
    {
      label: 'TIS',
      spokenLabel: 'TIS',
      text: f(out.tis),
      unit: null,
      spokenUnit: null,
      fill: v.tis / 3,
      lvl: level(v.tis, 1, 2),
      tip: 'Índice térmico de tejido blando: aumento de temperatura estimado (°C) en el peor caso razonable.',
    },
  ];
  if (out.stationary)
    tiles.push({
      label: 'TIB',
      spokenLabel: 'TIB',
      text: f(out.tib),
      unit: null,
      spokenUnit: null,
      fill: v.tib / 3,
      lvl: level(v.tib, 1, 2),
      tip: 'Índice térmico óseo con hueso en el foco: el haz estacionario (Doppler espectral, modo M) concentra el calor.',
    });
  tiles.push({
    label: 'I_SPTA.3',
    spokenLabel: 'I SPTA.3',
    // the only index with a unit: printed in the tile, since exam mode drops the tooltips
    text: String(v.ispta),
    unit: 'mW/cm²',
    spokenUnit: 'milivatios por centímetro cuadrado',
    fill: v.ispta / TRACK3_ISPTA3_MW_PER_CM2,
    lvl: level(v.ispta, 360, 600),
    tip: 'Intensidad pico espacial promediada en el tiempo, reducida 0,3 dB/cm/MHz. Límite FDA: 720 mW/cm².',
  });
  return tiles;
}

/** The accessible name of a tile: index, value, unit and the level in words. */
export function tileName(t: OutputTile): string {
  const word = LEVEL_WORD[t.lvl];
  return `${t.spokenLabel} ${t.text}${t.spokenUnit ? ` ${t.spokenUnit}` : ''}${word ? `, ${word}` : ''}`;
}

/** A Doppler beam (PW, TDI, CW) is part of the acquisition: its power carries most of the thermal index. */
function hasDopplerBeam(out: AcquisitionOutput): boolean {
  return out.parts.some((p) => p.kind === 'pulsed' || p.kind === 'cw');
}

/** A number in the prose's style, with the decimal comma. */
const comma = (x: number): string => String(x).replace('.', ',');

/** A Spanish list: «a», «a y b», «a, b y c». */
function joinEs(items: string[]): string {
  return items.length < 2 ? (items[0] ?? '') : `${items.slice(0, -1).join(', ')} y ${items[items.length - 1]}`;
}

/** A component as the prose names it: its breakdown label, lower-cased where it is a word («color M», «modo M»). */
function partName(p: Pick<OutputPart, 'label'>): string {
  return /^[A-Z][a-z]/.test(p.label) ? p.label.charAt(0).toLowerCase() + p.label.slice(1) : p.label;
}

/**
 * The output limits as the card names them (decision 361): the MI and the I_SPTA.3 of FDA Track 3, and the console's
 * design ceiling of the thermal indices (FDA asks the maker to justify a TI above it). The MI holds each component; the
 * I_SPTA.3 and the TI hold the sum of a combined mode, each component kept to its part of the limit (what the 2D's share
 * of the transmit time, or the components before it at full power, leave it: acousticOutputModes.ts). A component can
 * therefore sit at its part while the sum on the tile is below the limit, so the card never says the output is at it.
 */
const LIMITS: Readonly<Record<OutputLimit, { name: string; spoken: string; shared: boolean }>> = {
  mi: { name: `Límite FDA Track 3, MI ≤ ${comma(TRACK3_MI_MAX)}`, spoken: 'el MI', shared: false },
  ispta: {
    name: `Límite FDA Track 3, I_SPTA.3 ≤ ${TRACK3_ISPTA3_MW_PER_CM2} mW/cm²`,
    spoken: 'la I SPTA.3',
    shared: true,
  },
  ti: {
    name: `Límite de diseño, TIS y TIB ≤ ${TI_DESIGN_MAX} (la FDA pide justificar un TI mayor)`,
    spoken: 'el tope de diseño del TI',
    shared: true,
  },
};

/**
 * One note per limit that held a drive (`limitedBy`): which limit, and that the console lowered the drive of the
 * components it held below the power asked (to their part of it, for a shared limit). Named from the parts it holds.
 */
function limitNotes(out: AcquisitionOutput): string[] {
  const combined = out.parts.length > 1;
  return out.limitedBy.map((limit) => {
    const { name, shared } = LIMITS[limit];
    if (!combined) return `${name}: el equipo limitó la potencia.`;
    const held = out.parts.filter((p) => p.limitedBy.includes(limit)).map((p) => `del ${partName(p)}`);
    return `${name}: el equipo limitó la potencia ${held.length ? joinEs(held) : 'de un componente'}${
      shared ? ' a su parte del límite, repartido entre los componentes' : ''
    }.`;
  });
}

/** Tenths of an index as displayed. */
const tenths = (x: number): number => Math.round(Number(formatOutputIndex(x)) * 10);

/**
 * The breakdown rounds each component's TIS and TIB to a tenth, the tiles their unrounded sum: the listed values can add
 * up to a tenth or two off the tile (the default M-mode lists TIB 0.6 and 0.4 under a TIB of 1.1). Said when it happens,
 * so that a learner adding them up knows why.
 */
function partsRoundingNote(out: AcquisitionOutput): string | null {
  if (out.parts.length < 2) return null;
  const off = (total: number, of: (p: OutputPart) => number) =>
    out.parts.reduce((sum, p) => sum + tenths(of(p)), 0) !== tenths(total);
  return off(out.tis, (p) => p.tis) || (out.stationary && off(out.tib, (p) => p.tib))
    ? 'Cada aporte está redondeado por separado: por eso su suma no coincide con el total.'
    : null;
}

/** The notes under the tiles, in Spanish prose (decimal comma), judged on the displayed values. */
export function outputNotes(out: AcquisitionOutput): string[] {
  const v = shownIndices(out);
  const notes: string[] = limitNotes(out);
  notes.push(
    v.thermal > 1
      ? `${v.thermalLabel} ${v.thermalText.replace('.', ',')}: el tejido podría calentarse más de 1 °C. Acorta el tiempo en este modo y ${
          hasDopplerBeam(out)
            ? 'baja la potencia Doppler si el espectro lo permite.'
            : 'baja la potencia si la imagen lo permite.'
        }`
      : 'TI ≤ 1: calentamiento estimado de 1 °C o menos.',
  );
  if (v.mi > 0.7)
    notes.push('MI > 0,7: con contraste de microburbujas hay riesgo de cavitación; el contraste se adquiere con MI bajo.');
  const rounding = partsRoundingNote(out);
  if (rounding) notes.push(rounding);
  return notes;
}

/**
 * What a screen reader is told: the threshold states only, never a value, so it changes (and is announced) when a
 * threshold is crossed or a limit engages, not at every step of a slider. The visible notes carry the numbers.
 */
export function outputAnnouncement(out: AcquisitionOutput): string {
  const v = shownIndices(out);
  return [
    out.limitedBy.length ? `Potencia limitada por ${joinEs(out.limitedBy.map((l) => LIMITS[l].spoken))}.` : '',
    v.thermal > 1 ? 'TI por encima de 1.' : 'TI de 1 o menos.',
    v.mi > 0.7 ? 'MI por encima de 0,7.' : 'MI de 0,7 o menos.',
  ]
    .filter(Boolean)
    .join(' ');
}

const SECTION_TIP =
  'ALARA: la menor potencia y el menor tiempo que den un estudio diagnóstico. MI estima el riesgo mecánico (cavitación) y TI el aumento de temperatura en °C; el equipo los calcula con una atenuación de 0,3 dB/cm/MHz (IEC 62359). En los modos combinados, el MI es el mayor de los componentes y cada TI, la suma de los suyos.';
const POWER_TIP =
  'Presión transmitida (2D, modo M y color): bajarla reduce MI y TI y el eco frente al ruido; con THI el eco armónico cae el doble. La ganancia amplifica eco y ruido por igual.';
const POWER_2D_TIP =
  'Presión transmitida en la imagen 2D del dúplex: bajarla reduce el MI y el TI del 2D y su eco frente al ruido (con THI, el doble); la ganancia amplifica eco y ruido por igual. Casi siempre es la que fija el MI de la tarjeta.';
const POWER_DOPPLER_TIP =
  'Presión transmitida por el haz Doppler: bajarla reduce el MI y el TI del Doppler (su línea en el desglose) y la señal espectral frente al ruido, que la ganancia no recupera. El MI de la tarjeta es el mayor de los componentes, casi siempre el del 2D, que baja con «Potencia 2D».';

function IndexTile({ tile, tip }: { tile: OutputTile; tip?: string }) {
  const word = LEVEL_WORD[tile.lvl];
  return (
    // a group, so the tile can carry a name: value, unit and level in words, never the colour alone
    <div className={`ao-tile ${tile.lvl}`} role="group" aria-label={tileName(tile)} data-tip={tip}>
      <span className="ao-head">
        <span className="ao-label">{tile.label}</span>
        {word ? <span className="ao-level">{word}</span> : null}
      </span>
      <span className="ao-reading">
        <span className="ao-value">{tile.text}</span>
        {tile.unit ? <span className="ao-unit">{tile.unit}</span> : null}
      </span>
      <span className="ao-meter" aria-hidden="true">
        <i style={{ width: `${Math.max(2, Math.min(100, tile.fill * 100))}%` }} />
      </span>
    </div>
  );
}

export interface AcousticOutputViewProps {
  /** The output whose indices the card shows: the frozen frame's while frozen, the live console's otherwise. */
  out: AcquisitionOutput;
  /** The indices are those of the frozen image (or of the cine frame scrolled to), not of the live console. */
  frozen: boolean;
  /** The live console is in PW, TDI or CW: the duplex 2D and the Doppler beam have a power each. */
  spectralMode: boolean;
  /** Live console powers (dB re the full drive), which the sliders edit even while the image is frozen. */
  power2dDb: number;
  powerDopplerDb: number;
  onPower2d: (db: number) => void;
  onPowerDoppler: (db: number) => void;
  /** Teaching tooltips: the text in training, undefined in exam mode. */
  tip: (t: string) => string | undefined;
}

/** The card itself, free of the stores. */
export function AcousticOutputView(props: AcousticOutputViewProps) {
  const { out, frozen, tip } = props;
  const f = formatOutputIndex;
  return (
    <Section title="Salida acústica · ALARA" tour="acoustic-output" tip={tip(SECTION_TIP)}>
      {props.spectralMode ? (
        <>
          <Slider
            label="Potencia 2D"
            value={props.power2dDb}
            min={POWER_DB_MIN}
            max={POWER_DB_MAX}
            step={1}
            format={formatPowerDb}
            onChange={props.onPower2d}
            title={tip(POWER_2D_TIP)}
          />
          <Slider
            label="Potencia Doppler"
            value={props.powerDopplerDb}
            min={POWER_DB_MIN}
            max={POWER_DB_MAX}
            step={1}
            format={formatPowerDb}
            onChange={props.onPowerDoppler}
            title={tip(POWER_DOPPLER_TIP)}
          />
        </>
      ) : (
        <Slider
          label="Potencia"
          value={props.power2dDb}
          min={POWER_DB_MIN}
          max={POWER_DB_MAX}
          step={1}
          format={formatPowerDb}
          onChange={props.onPower2d}
          title={tip(POWER_TIP)}
        />
      )}
      {frozen ? (
        // nothing transmits while frozen: the indices are those the frame was acquired with, as the HUD shows them
        <p className="ao-frozen">
          Imagen congelada: índices con que se adquirió. Los cambios de potencia se aplican al descongelar.
        </p>
      ) : null}
      <div
        className="ao-indices"
        role="group"
        aria-label={frozen ? 'Índices de salida acústica de la imagen congelada' : 'Índices de salida acústica'}
      >
        {outputTiles(out).map((t) => (
          <IndexTile key={t.label} tile={t} tip={tip(t.tip)} />
        ))}
      </div>
      {out.parts.length > 1 && (
        <div className="ao-parts" role="group" aria-label="Aporte de cada componente">
          {out.parts.map((p) => (
            <span key={p.label}>
              {p.label}: MI {f(p.mi)} · TIS {f(p.tis)}
              {/* every part's TIB while the TIB tile shows their sum, the scanned 2D's (its TIS) included */}
              {out.stationary ? ` · TIB ${f(p.tib)}` : ''}
            </span>
          ))}
        </div>
      )}
      {/* static text: no live region here, or every step of a slider would re-read the changing TI */}
      <p className="ao-notes">{outputNotes(out).join(' ')}</p>
      <p className="ao-sr" role="status">
        {outputAnnouncement(out)}
      </p>
    </Section>
  );
}

/**
 * The power sliders' wiring, apart from the card so that it can be checked on the store: «Potencia» and «Potencia 2D»
 * set the console power of the 2D, M-mode and colour pulses (`AcquisitionSettings.powerDb`), «Potencia Doppler» that of
 * the spectral line (`SpectralSettings.powerDb`).
 */
export function powerHandlers(
  store: Pick<SimStore, 'setSettings' | 'setSpectral'>,
): Pick<AcousticOutputViewProps, 'onPower2d' | 'onPowerDoppler'> {
  return {
    onPower2d: (db) => store.setSettings({ powerDb: db }),
    onPowerDoppler: (db) => store.setSpectral({ powerDb: db }),
  };
}

/**
 * «Salida acústica · ALARA» (decision 361): the transmit power of the active mode, the MI and thermal indices it gives
 * (acousticOutputModes.ts), each component's share in combined modes, and what the values mean for the patient. While
 * the image is frozen the indices are the frozen frame's, the same the HUD prints; the sliders keep editing the console.
 */
export function AcousticOutputCard() {
  const s = useSimStore(
    useShallow((st) => ({
      settings: st.settings,
      color: st.color,
      spectral: st.spectral,
      modality: st.modality,
      gateDepthCm: st.gateDepthCm,
      setSettings: st.setSettings,
      setSpectral: st.setSpectral,
    })),
  );
  // the acquisition of what is on screen, as ImageHud takes it
  const frozenAcq = useHudStore((h) => (h.hud?.frozen ? (h.hud.acquisition ?? null) : null));
  const tip = useTip();
  const src = frozenAcq ?? s;
  const out = useMemo(
    () =>
      acquisitionOutput({
        settings: src.settings,
        color: src.color,
        spectral: src.spectral,
        modality: src.modality,
        gateDepthCm: src.gateDepthCm,
      }),
    [src.settings, src.color, src.spectral, src.modality, src.gateDepthCm],
  );
  return (
    <AcousticOutputView
      out={out}
      frozen={frozenAcq !== null}
      spectralMode={isSpectralModality(s.modality)}
      power2dDb={clampPowerDb(s.settings.powerDb)}
      powerDopplerDb={clampPowerDb(s.spectral.powerDb)}
      // the handlers as powerHandlers names them (tested on the store), spread so they cannot be crossed here
      {...powerHandlers(s)}
      tip={tip}
    />
  );
}
