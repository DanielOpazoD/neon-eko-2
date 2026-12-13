import { rangeFlag, rangeText, type Sex } from '@/clinical/guidelines/normalRanges';
import { REPORT_PRECISION } from '@/clinical/reference-values';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import {
  getMeasurementSpec,
  MEASUREMENT_SPECS,
  type MeasurementSpec,
} from '@/simulator/measurements/protocol';
import type { Measurement, MeasurementKind } from '@/simulator/measurements/types';
import { trAcquisitionView } from '@/simulator/windows/viewLabels';
import { getFinding } from './impression';
import { aggregateProtocolMeasurement, aggregateValidProtocolMeasurement } from './multiBeat';
import type { DerivedRow } from './report';

/**
 * The report as an echocardiographer writes it (presentation only): one value per parameter, grouped in the usual
 * order of a transthoracic report, with Spanish decimals and the precision of spec 55. The data strings of
 * `buildEducationalReport` are unchanged; this layer only reads them.
 */

/** Decimal comma for the report: «4.75 cm» → «4,75 cm». Text without decimals is returned unchanged. */
export function esDecimal(text: string): string {
  return text.replace(/(\d)\.(\d)/g, '$1,$2');
}

/**
 * Sub-centimetre or squared diameters keep two decimals: a vena contracta or a PISA radius rounded to the millimetre
 * can cross a grading threshold, and the LVOT diameter is squared into the area the report prints next to it.
 */
const FINE_LINEAR_IDS = new Set(['lvot-diameter', 'mr-vena-contracta', 'ar-vena-contracta', 'mr-pisa-radius']);

/** The precision family of each unit (an integral in cm is a VTI, below). */
const UNIT_FAMILY: Record<string, string> = {
  cm: 'linearCm',
  mm: 'linearMm',
  'm/s': 'velocityMps',
  'cm/s': 'velocityCmps',
  'cm²': 'areaCm2',
  mL: 'volumeMl',
  ms: 'timeMs',
  mmHg: 'gradientMmHg',
  '%': 'percent',
};

/** Decimals the report prints for a value (REPORT_PRECISION, spec 55); two for a unit it does not know. */
export function reportDecimals(units: string, kind?: MeasurementKind, id?: string | null): number {
  if (id && FINE_LINEAR_IDS.has(id)) return 2;
  const k = kind ?? (id ? getMeasurementSpec(id)?.kind : undefined);
  const family = k === 'vti' ? 'vtiCm' : UNIT_FAMILY[units];
  return (family ? REPORT_PRECISION[family]?.decimals : undefined) ?? 2;
}

/** A value as the report prints it, and the rounded number the reader sees (the range flag is read on it). */
export function formatReportValue(
  value: number,
  units: string,
  id?: string | null,
  kind?: MeasurementKind,
): { text: string; shown: number } {
  const fixed = value.toFixed(reportDecimals(units, kind, id));
  return { text: esDecimal(fixed) + (units ? ' ' + units : ''), shown: Number(fixed) };
}

/**
 * A protocol value as the report prints it, with its range flag. The flag is read on the shown number, and when the
 * rounding hides the value's own flag (septal e′ 5.5 → «6 cm/s» against a limit of 6) up to two more decimals are
 * printed, until the shown number carries the flag the value has: «5,5 cm/s · bajo». A value two decimals do not
 * part from the limit (e′ 5.996) keeps the base precision: «6,00» says no more than «6».
 */
export function formatFlaggedReportValue(
  value: number,
  units: string,
  id: string,
  kind: MeasurementKind | undefined,
  sex: Sex | null,
  ageYears?: number,
): { text: string; shown: number; flag: 'alto' | 'bajo' | null } {
  if (!sex) return { ...formatReportValue(value, units, id, kind), flag: null };
  const own = reportFlag(id, sex, value, ageYears);
  const base = reportDecimals(units, kind, id);
  let fixed = value.toFixed(base);
  for (let extra = 1; extra <= 2 && reportFlag(id, sex, Number(fixed), ageYears) !== own; extra++)
    fixed = value.toFixed(base + extra);
  if (reportFlag(id, sex, Number(fixed), ageYears) !== own) fixed = value.toFixed(base);
  const shown = Number(fixed);
  return {
    text: esDecimal(fixed) + (units ? ' ' + units : ''),
    shown,
    flag: reportFlag(id, sex, shown, ageYears),
  };
}

/**
 * A derived report value formatted with its range flag. Base decimals and unit/comment suffix are read from `d.value`
 * (derived units such as `mL/m²`, `g/m²`, dimensionless ratios, and 1-decimal mitral gradients are not all in
 * `UNIT_FAMILY`); when exact `d.num` is finite and rounding would flip `reportFlag`, up to two extra decimals are shown
 * so the printed number and its pill agree.
 */
export function formatFlaggedDerivedValue(
  d: DerivedRow,
  rangeId: string | undefined,
  sex: Sex | null,
  ageYears?: number,
): { text: string; shown: number; flag: 'alto' | 'bajo' | null } {
  const fallbackText = esDecimal(d.value);
  const parsed = Number.parseFloat(d.value.replace(',', '.'));
  if (!sex || !rangeId) return { text: fallbackText, shown: parsed, flag: null };
  const exact = d.num;
  if (exact === undefined || !Number.isFinite(exact)) {
    return {
      text: fallbackText,
      shown: parsed,
      flag: Number.isFinite(parsed) ? reportFlag(rangeId, sex, parsed, ageYears) : null,
    };
  }
  const own = reportFlag(rangeId, sex, exact, ageYears);
  const m = /^(-?\d+(?:[.,](\d+))?)(.*)$/.exec(d.value.trim());
  if (!m) return { text: fallbackText, shown: exact, flag: own };
  const base = m[2]?.length ?? 0;
  const suffix = esDecimal(m[3]!);
  let fixed = exact.toFixed(base);
  for (let extra = 1; extra <= 2 && reportFlag(rangeId, sex, Number(fixed), ageYears) !== own; extra++)
    fixed = exact.toFixed(base + extra);
  if (reportFlag(rangeId, sex, Number(fixed), ageYears) !== own) fixed = exact.toFixed(base);
  const shown = Number(fixed);
  return {
    text: esDecimal(fixed) + suffix,
    shown,
    flag: reportFlag(rangeId, sex, shown, ageYears),
  };
}

/** Only an abnormal value is flagged: a normal one keeps its range text and no pill. */
export function reportFlag(
  id: string,
  sex: Sex,
  shown: number,
  ageYears?: number,
): 'alto' | 'bajo' | null {
  const f = rangeFlag(id, sex, shown, ageYears);
  return f === 'high' ? 'alto' : f === 'low' ? 'bajo' : null;
}

export type ReportSectionId = 'lv' | 'la' | 'aorta' | 'mitral' | 'right' | 'pressures' | 'other';

export const REPORT_SECTION_TITLES: Record<ReportSectionId, string> = {
  lv: 'Ventrículo izquierdo',
  la: 'Aurícula izquierda',
  aorta: 'Aorta y válvula aórtica',
  mitral: 'Válvula mitral y diástole',
  right: 'Corazón derecho',
  pressures: 'Presiones',
  other: 'Otras mediciones',
};
const SECTION_ORDER = Object.keys(REPORT_SECTION_TITLES) as ReportSectionId[];

function sectionOfSpec(spec: MeasurementSpec): ReportSectionId {
  switch (spec.group) {
    case 'lv':
      return 'lv';
    case 'atria':
      return 'la';
    case 'lvot-av':
      return 'aorta';
    case 'diastole':
      return 'mitral';
    case 'right':
      return 'right';
    case 'valves':
      return spec.id.startsWith('ar-') ? 'aorta' : 'mitral';
    case 'pericardium':
      return 'other';
  }
}

const DERIVED_SECTION: Record<string, ReportSectionId> = {
  'lv-edv-biplane': 'lv', 'lv-esv-biplane': 'lv', 'ef-biplane': 'lv', 'sv-biplane': 'lv',
  'ef-simpson': 'lv', 'sv-simpson': 'lv', 'lv-edv-index': 'lv', 'lv-fs': 'lv', 'lv-rwt': 'lv', 'lv-mass': 'lv', 'lv-mass-index': 'lv',
  'la-volume-biplane': 'la', 'la-volume-index': 'la',
  'lvot-area': 'aorta', 'sv-doppler': 'aorta', 'sv-index': 'aorta', 'cardiac-output': 'aorta', 'ava-continuity': 'aorta', 'velocity-ratio': 'aorta',
  'lvot-dynamic-gradient': 'aorta', 'av-peak-gradient': 'aorta', 'av-mean-gradient': 'aorta',
  'mr-peak-gradient': 'mitral', 'mr-eroa-pisa': 'mitral', 'mr-rvol-pisa': 'mitral', 'mr-rvol-volumetric': 'mitral',
  'mr-rf': 'mitral', 'mitral-mean-gradient': 'mitral',
  'mva-pht': 'mitral', 'pv-sd-ratio': 'mitral', 'e-a': 'mitral', 'mitral-e-variation': 'mitral', 'e-eprime': 'mitral',
  'e-vp': 'mitral',
  'ef-rv': 'right', 'sv-rv': 'right', 'rv-fac': 'right', 'rv-lv-basal-ratio': 'right',
  'rap-ivc': 'pressures', rvsp: 'pressures',
};

/** The biplane value stands for its parameter: the single-plane one it combines leaves the report. */
const REPLACES: Record<string, string> = {
  'lv-edv-biplane': 'lv-edv-simpson',
  'lv-esv-biplane': 'lv-esv-simpson',
  'la-volume-biplane': 'la-volume',
  'ef-biplane': 'ef-simpson',
  'sv-biplane': 'sv-simpson',
};

export interface ReportLine {
  /** Protocol id, derived id, or the id of a free measurement. */
  id: string;
  source: 'measurement' | 'derived';
  label: string;
  value: string;
  range: string | null;
  flag: 'alto' | 'bajo' | null;
  modality: string | null;
  /** Null in the exam until it is finished (decision 154). */
  view: string | null;
  /** Newest beat with a stored trace, for «Ver trazado». */
  traceId: string | null;
  technique: 'ok' | 'warn' | 'invalid' | null;
  /** Derived values: formula and inputs (tooltip), inputs alone, and the quality note. */
  tip: string | null;
  inputs: string | null;
  note: string | null;
}

export interface ReportSection {
  id: ReportSectionId;
  title: string;
  lines: ReportLine[];
}

function techniqueLevel(m: Measurement): ReportLine['technique'] {
  const f = m.technique?.findings;
  if (!f) return null;
  return f.some((x) => x.level === 'invalid') ? 'invalid' : f.some((x) => x.level === 'warn') ? 'warn' : 'ok';
}

/** Report sections in reading order, each parameter once (the beat average when several beats were measured). */
export function reportSections(
  measurements: Measurement[],
  derived: readonly DerivedRow[],
  truth: Pick<StructuredEchoTruth, 'sex' | 'ageYears'> | null,
  hideTruth: boolean,
): ReportSection[] {
  const sex = truth?.sex ?? null;
  const age = truth?.ageYears;
  const lines = new Map<ReportSectionId, ReportLine[]>(SECTION_ORDER.map((id) => [id, []]));
  const derivedIds = new Set(derived.map((d) => d.id));
  const replaced = new Set([...derivedIds].flatMap((id) => (REPLACES[id] ? [REPLACES[id]!] : [])));
  const replacedTraces = new Map<string, string | null>();
  const origin = (m: Measurement) => ({
    modality: m.modality,
    view: hideTruth ? null : m.trComparison ? trAcquisitionView(m.trComparison.window) : m.sourceViewId,
    technique: hideTruth ? null : techniqueLevel(m),
  });

  // protocol order within a section; an id the protocol does not know keeps the order it was measured in
  const protocolOrder = (id: string) => {
    const i = MEASUREMENT_SPECS.findIndex((s) => s.id === id);
    return i < 0 ? MEASUREMENT_SPECS.length : i;
  };
  const protocolIds = [...new Set(measurements.flatMap((m) => (m.measurementId ? [m.measurementId] : [])))]
    .sort((a, b) => protocolOrder(a) - protocolOrder(b));
  for (const id of protocolIds) {
    const spec = getMeasurementSpec(id);
    // the current study's beat average; a parameter with no usable beat still shows its latest value
    const agg = aggregateProtocolMeasurement(measurements, id);
    const latest = agg?.latest ?? measurements.findLast((m) => m.measurementId === id)!;
    const shown = formatFlaggedReportValue(agg?.value ?? latest.value, latest.units, id, latest.kind, sex, age);
    const line: ReportLine = {
      id,
      source: 'measurement',
      label: (spec?.label ?? latest.label) + (agg?.isAveraged ? ` (${agg.beatCount} lat.)` : ''),
      value: shown.text,
      range: sex ? rangeText(id, sex, age) : null,
      flag: shown.flag,
      ...origin(latest),
      traceId: (agg?.beats ?? [latest]).findLast((m) => m.evidence)?.id ?? null,
      tip: null,
      inputs: null,
      note: null,
    };
    if (replaced.has(id)) replacedTraces.set(id, line.traceId);
    else lines.get(spec ? sectionOfSpec(spec) : 'other')!.push(line);
  }
  for (const m of measurements) {
    if (m.measurementId) continue;
    lines.get('other')!.push({
      id: m.id, source: 'measurement', label: m.label,
      value: formatReportValue(m.value, m.units, null, m.kind).text,
      range: null, flag: null, ...origin(m),
      traceId: m.evidence ? m.id : null, tip: null, inputs: null, note: null,
    });
  }
  for (const d of derived) {
    if (d.id.startsWith('avg-') || replaced.has(d.id)) continue;
    // a biplane value takes the normal range of the one it replaces (the ASE ranges are biplane) and its trace; a
    // septal or lateral E/e′ (no `num`) takes its own site's limit, 15 or 13, not the average's 14
    const replacedId = REPLACES[d.id];
    const rangeId =
      replacedId ??
      (d.id === 'e-eprime' && d.num === undefined
        ? d.label.endsWith('septal')
          ? 'e-eprime-septal'
          : 'e-eprime-lateral'
        : d.id);
    const formatted = formatFlaggedDerivedValue(d, rangeId, sex, age);
    lines.get(DERIVED_SECTION[d.id] ?? 'other')!.push({
      id: d.id,
      source: 'derived',
      label: d.label,
      value: formatted.text,
      range: sex && rangeId ? rangeText(rangeId, sex, age) : null,
      flag: formatted.flag,
      modality: null,
      view: null,
      technique: null,
      traceId: (replacedId && replacedTraces.get(replacedId)) || null,
      tip: esDecimal(`${d.formula} (${d.inputs})`),
      inputs: esDecimal(d.inputs),
      note: d.qualityNote ? esDecimal(d.qualityNote) : null,
    });
  }
  return SECTION_ORDER.flatMap((id) => {
    const l = lines.get(id)!;
    return l.length ? [{ id, title: REPORT_SECTION_TITLES[id], lines: l }] : [];
  });
}

/** The sections as plain text, for «Copiar texto». */
export function sectionsText(sections: readonly ReportSection[]): string[] {
  const out: string[] = [];
  for (const s of sections) {
    out.push(s.title);
    for (const l of s.lines) {
      out.push(`- ${l.label}: ${l.value}${l.flag ? ` (${l.flag})` : ''}`);
      if (l.note) out.push(`  ${l.note}`);
    }
    out.push('');
  }
  return out;
}

/** The value a derived row reads, without its inline comment: «0,44 (concéntrico)» → «0,44». */
function quantity(row: DerivedRow | undefined): string | null {
  return row ? esDecimal(row.value.replace(/\s*\(.*\)\s*$/, '').split(' · ')[0]!) : null;
}

/** One line under the title instead of a wall of tiles: «FEVI 63 % · VS 79 mL · E/e′ prom. 6,4 · PSVD 27 mmHg». */
export function reportHeadline(derived: readonly DerivedRow[]): string {
  const by = (id: string) => derived.find((d) => d.id === id);
  const ef = by('ef-biplane') ?? by('ef-simpson');
  const sv = by('sv-biplane') ?? by('sv-simpson') ?? by('sv-doppler');
  const ee = by('e-eprime');
  const rvsp = by('rvsp');
  return [
    ef && `FEVI ${quantity(ef)}`,
    sv && `VS ${quantity(sv)}`,
    ee && `${ee.label.replace('promedio', 'prom.')} ${quantity(ee)}`,
    rvsp && `PSVD ${quantity(rvsp)}`,
  ]
    .filter(Boolean)
    .join(' · ');
}

/** The learner's own value behind a conclusion, when the study has it, printed as the report's table prints it. */
function supportingValue(
  id: string,
  derived: readonly DerivedRow[],
  measurements: Measurement[],
  truth: Pick<StructuredEchoTruth, 'sex' | 'ageYears'> | null,
): string | null {
  const by = (d: string) => derived.find((r) => r.id === d);
  const flaggedMeasure = (mid: string) => {
    const a = aggregateValidProtocolMeasurement(measurements, mid);
    return a ? formatFlaggedReportValue(a.value, a.units, mid, a.kind, truth?.sex ?? null, truth?.ageYears) : null;
  };
  const measured = (mid: string) => flaggedMeasure(mid)?.text ?? null;
  /** The learner's value only when its report flag is the abnormal one: a normal value never supports a finding. */
  const abnormal = (mid: string, flag: 'alto' | 'bajo') => {
    const v = flaggedMeasure(mid);
    return v?.flag === flag ? v.text : null;
  };
  /**
   * A derived row flagged as the report's table flags it (a septal or lateral E/e′ against its own site's limit). The
   * ranges read here (PSVD, E/e′, IVAI) are the same for both sexes, so a study without a patient reads them too.
   */
  const derivedHigh = (row: DerivedRow | undefined, rangeId: string) => {
    const shown = row ? Number.parseFloat(row.value) : NaN;
    return Number.isFinite(shown) && reportFlag(rangeId, truth?.sex ?? 'male', shown, truth?.ageYears) === 'alto'
      ? quantity(row)
      : null;
  };
  const named = (name: string, v: string | null) => (v ? `${name} ${v}` : null);
  if (id === 'ef-normal') return quantity(by('ef-biplane') ?? by('ef-simpson'));
  if (id.startsWith('ef-')) return named('FEVI', quantity(by('ef-biplane') ?? by('ef-simpson')));
  if (id === 'rv-dysfunction') return named('TAPSE', measured('tapse'));
  if (id === 'la-dilated') return quantity(by('la-volume-index'));
  // the PSVD needs the cava; the peak TR velocity is the key echo variable (ESC/ERS 2022, ASE 2025)
  if (id === 'ph-probable') return named('PSVD', derivedHigh(by('rvsp'), 'rvsp')) ?? named('IT', abnormal('tr-vmax', 'alto'));
  if (id === 'lv-dilated') return named('DTDVI', abnormal('lv-edd', 'alto'));
  if (id === 'diastolic-dysfunction')
    return named('e′ septal', abnormal('e-prime-septal', 'bajo')) ?? named('e′ lateral', abnormal('e-prime-lateral', 'bajo'));
  // the first positive LAP criterion in the algorithm's order (ASE 2025); E/A ≥ 2 counts only with reduced e′, so it is
  // not quoted
  if (id === 'filling-pressure-elevated') {
    const ee = by('e-eprime');
    const eeRange =
      ee?.num === undefined && ee ? (ee.label.endsWith('septal') ? 'e-eprime-septal' : 'e-eprime-lateral') : 'e-eprime';
    return (
      named('E/e′', derivedHigh(ee, eeRange)) ??
      named('IT', abnormal('tr-vmax', 'alto')) ??
      named('IVAI', derivedHigh(by('la-volume-index'), 'la-volume-index'))
    );
  }
  if (id === 'lvh') return named('IMVI', quantity(by('lv-mass-index')));
  if (id === 'as-mild' || id === 'as-moderate' || id === 'as-severe')
    return named('AVA', quantity(by('ava-continuity'))) ?? named('Vmáx', measured('av-vmax'));
  if (id === 'mr-mild' || id === 'mr-moderate' || id === 'mr-severe')
    return named('FR', quantity(by('mr-rf'))) ?? named('ORE', quantity(by('mr-eroa-pisa')));
  // the colour sign ASE 2017 reads first, then the load-dependent PHT; the grade itself rests on the model's orifice,
  // volume and fraction, never on a VC, which is that orifice again (valveGrading.ts)
  if (id === 'ar-mild' || id === 'ar-moderate' || id === 'ar-severe')
    return named('VC', measured('ar-vena-contracta')) ?? named('PHT', measured('ar-pht'));
  if (id === 'ms-present') return named('AVM', quantity(by('mva-pht')));
  if (id === 'lvot-obstruction') return named('gradiente pico', quantity(by('lvot-dynamic-gradient')));
  if (id === 'asymmetric-septal-hypertrophy') return named('SIV', measured('ivsd'));
  if (id === 'rv-dilated') return named('diámetro basal', measured('rv-basal'));
  if (id === 'effusion') return measured('pericardial-effusion');
  if (id === 'tamponade') return named('variación E mitral', quantity(by('mitral-e-variation')));
  return null;
}

/**
 * A ticked finding as the report's conclusion reads it: the wording without the checklist's criterion, and the
 * learner's own supporting value when it was measured, «FEVI conservada (63 %)».
 */
export function conclusionLine(
  id: string,
  derived: readonly DerivedRow[],
  measurements: Measurement[],
  truth: Pick<StructuredEchoTruth, 'sex' | 'ageYears'> | null = null,
): string {
  const f = getFinding(id);
  const label = f?.reportLabel ?? f?.label ?? id;
  const value = supportingValue(id, derived, measurements, truth);
  return value ? `${label} (${value})` : label;
}
