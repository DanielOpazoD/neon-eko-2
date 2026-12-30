import { PISA_SEVERE, pisaTargetFor } from '@/clinical/pisa';
import { restrictedMitralInflow } from '@/clinical/guidelines/diastolicAssessment';
import { NORMAL_RANGES, rangeFlag, rangeText, type Sex } from '@/clinical/guidelines/normalRanges';
import { efCategory, LOW_FLOW_SVI_ML_M2, MILD_AS_MIN_VMAX_MPS, mitralSevereThresholds } from '@/clinical/guidelines/valveGrading';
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
import { aggregateProtocolMeasurement, aggregateValidProtocolMeasurement, currentStudy } from './multiBeat';
import { diastolicExclusions } from './modelInterpretation';
import { clinicalMeasurements } from './rvVolumeStudy';
import { blindReportMeasurement, type DerivedRow } from './report';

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
const FINE_LINEAR_IDS = new Set(['epss', 'lvot-diameter', 'mr-vena-contracta', 'ar-vena-contracta']);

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
  if (id && (FINE_LINEAR_IDS.has(id) || pisaTargetFor(id))) return 2;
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
  const hides = (rounded: number) => reportFlag(id, sex, rounded, ageYears) !== own ||
    (id === 'tapse' && rounded === NORMAL_RANGES.tapse![sex].low && rounded !== value);
  for (let extra = 1; extra <= 2 && hides(Number(fixed)); extra++)
    fixed = value.toFixed(base + extra);
  if (hides(Number(fixed))) fixed = value.toFixed(base);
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
  // Preserve the exact side of both the RV reference and the LAP decision limits.
  const hides = (rounded: number) => reportFlag(rangeId, sex, rounded, ageYears) !== own ||
    (rounded !== exact && ((rangeId === 'rvsp' && rounded === 35) ||
      (rangeId === 'rv-fac' && rounded === NORMAL_RANGES['rv-fac']![sex].low)));
  for (let extra = 1; extra <= 2 && hides(Number(fixed)); extra++)
    fixed = exact.toFixed(base + extra);
  if (hides(Number(fixed))) fixed = exact.toFixed(base);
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
  'ao-desc-reversal': 'aorta', 'ao-abd-reversal': 'aorta', 'pv-ar-minus-a': 'mitral',
  'hv-sd-ratio': 'right', 'hv-d-variation': 'right',
  'lv-edv-biplane': 'lv', 'lv-esv-biplane': 'lv', 'ef-biplane': 'lv', 'sv-biplane': 'lv',
  'ef-simpson': 'lv', 'sv-simpson': 'lv', 'lv-edv-index': 'lv', 'lv-esv-index': 'lv', 'lv-geometry': 'lv', 'simpson-quality': 'lv', 'lv-fs': 'lv', 'lv-rwt': 'lv', 'lv-mass': 'lv', 'lv-mass-index': 'lv',
  'la-volume-biplane': 'la', 'la-volume-index': 'la',
  'lvot-area': 'aorta', 'sv-doppler': 'aorta', 'sv-index': 'aorta', 'cardiac-output': 'aorta', 'ava-continuity': 'aorta', 'velocity-ratio': 'aorta',
  'lvot-dynamic-gradient': 'aorta', 'av-peak-gradient': 'aorta', 'av-mean-gradient': 'aorta',
  'tr-eroa-pisa': 'right', 'tr-rvol-pisa': 'right',
  'ar-eroa-pisa': 'aorta', 'ar-rvol-pisa': 'aorta',
  'mr-peak-gradient': 'mitral', 'mr-eroa-pisa': 'mitral', 'mr-rvol-pisa': 'mitral', 'mr-rvol-volumetric': 'mitral',
  'mr-rf': 'mitral', 'mitral-mean-gradient': 'mitral',
  'mva-pht': 'mitral', 'pv-sd-ratio': 'mitral', 'e-a': 'mitral', 'mitral-e-variation': 'mitral', 'e-eprime': 'mitral',
  'e-vp': 'mitral', 'diastolic-assessment': 'mitral',
  'rv-eda': 'right', 'rv-esa': 'right', 'rv-fac': 'right', 'rv-lv-basal-ratio': 'right', 'tricuspid-e-variation': 'right',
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
  const clinical = clinicalMeasurements(currentStudy(measurements));
  const studyMs = hideTruth ? clinical.map(blindReportMeasurement) : clinical;
  const protocolIds = [...new Set(studyMs.flatMap((m) => (m.measurementId ? [m.measurementId] : [])))]
    .sort((a, b) => protocolOrder(a) - protocolOrder(b));
  for (const id of protocolIds) {
    const spec = getMeasurementSpec(id);
    // the current study's beat average; a parameter with no usable beat still shows its latest value
    const agg = aggregateProtocolMeasurement(studyMs, id);
    // A stored gradient is represented by the clinical gradient row. Never
    // fall back to a raw capture from a different CW window.
    if (id === 'av-mean-gradient' && derivedIds.has(id)) continue;
    if (!agg && (id === 'av-vti' || id === 'av-vmax' || id === 'av-mean-gradient')) continue;
    const latest = agg?.latest ?? studyMs.findLast((m) => m.measurementId === id)!;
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
  for (const m of studyMs) {
    if (m.measurementId) continue;
    lines.get('other')!.push({
      id: m.id, source: 'measurement', label: m.label,
      value: formatReportValue(m.value, m.units, null, m.kind).text,
      range: null, flag: null, ...origin(m),
      traceId: m.evidence ? m.id : null, tip: null, inputs: null, note: null,
    });
  }
  for (const d of derived) {
    if (d.id.startsWith('avg-') || replaced.has(d.id) || d.id === 'ef-rv' || d.id === 'sv-rv') continue;
    if ((d.id === 'rv-eda' || d.id === 'rv-esa') && protocolIds.includes(d.id)) continue;
    if (hideTruth && (d.id === 'diastolic-assessment' || d.id === 'lv-geometry')) continue;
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

function stripComment(text: string): string {
  return text.replace(/\s*\(.*\)\s*$/, '').split(' · ')[0]!;
}

/** The value a derived row reads, without its inline comment: «0,44 (concéntrico)» → «0,44». */
function quantity(row: DerivedRow | undefined): string | null {
  return row ? stripComment(esDecimal(row.value)) : null;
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

export type ConclusionTruth = Pick<StructuredEchoTruth, 'sex' | 'ageYears'> & {
  rhythm?: string;
} & Partial<Pick<StructuredEchoTruth, 'lv' | 'mitral' | 'regurgitation' | 'rightHeart'>>;

/** The learner's own value behind a conclusion, when the study has it and it agrees with the finding. */
function supportingValue(
  id: string,
  derived: readonly DerivedRow[],
  measurements: Measurement[],
  truth: ConclusionTruth | null,
): string | null {
  const sex: Sex = truth?.sex ?? 'male';
  const age = truth?.ageYears;
  const by = (d: string) => derived.find((r) => r.id === d);
  const validMeasure = (mid: string) => aggregateValidProtocolMeasurement(measurements, mid);
  const flaggedMeasure = (mid: string) => {
    const a = validMeasure(mid);
    return a ? formatFlaggedReportValue(a.value, a.units, mid, a.kind, sex, age) : null;
  };
  /** The learner's value only when its report flag is the abnormal one: a normal value never supports a finding. */
  const abnormal = (mid: string, flag: 'alto' | 'bajo') => {
    const v = flaggedMeasure(mid);
    return v?.flag === flag ? v.text : null;
  };
  /** Valid protocol measurement when it satisfies an explicit clinical threshold. */
  const measureIf = (mid: string, pred: (v: number) => boolean) => {
    const a = validMeasure(mid);
    if (!a || !Number.isFinite(a.value) || !pred(a.value)) return null;
    return formatFlaggedReportValue(a.value, a.units, mid, a.kind, sex, age).text;
  };
  const derivedExact = (row: DerivedRow | undefined): number => {
    if (!row) return NaN;
    if (row.num !== undefined && Number.isFinite(row.num)) return row.num;
    return Number.parseFloat(row.value.replace(',', '.'));
  };
  /** Derived value formatted with report pill precision, returned only when its flag matches the abnormal direction. */
  const derivedFlagged = (row: DerivedRow | undefined, rangeId: string, flag: 'alto' | 'bajo') => {
    if (!row) return null;
    const v = formatFlaggedDerivedValue(row, rangeId, sex, age);
    return v.flag === flag ? stripComment(v.text) : null;
  };
  /** Derived value formatted with optional pill precision, returned only when its exact value satisfies `pred`. */
  const derivedIf = (row: DerivedRow | undefined, pred: (v: number) => boolean, rangeId?: string) => {
    if (!row) return null;
    const exact = derivedExact(row);
    if (!Number.isFinite(exact) || !pred(exact)) return null;
    return stripComment(formatFlaggedDerivedValue(row, rangeId, sex, age).text);
  };
  const named = (name: string, v: string | null) => (v ? `${name} ${v}` : null);

  const ef = by('ef-biplane') ?? by('ef-simpson');
  if (id === 'ef-normal') return derivedIf(ef, (v) => efCategory(v, sex) === 'normal', 'ef-simpson');
  if (id === 'ef-mild' || id === 'ef-moderate' || id === 'ef-severe')
    return named('FEVI', derivedIf(ef, (v) => efCategory(v, sex) === id.slice(3), 'ef-simpson'));
  if (id === 'rv-dysfunction')
    return (
      named('TAPSE', abnormal('tapse', 'bajo')) ??
      named('S′', abnormal('rv-s-prime', 'bajo')) ??
      named('CAF', derivedFlagged(by('rv-fac'), 'rv-fac', 'bajo'))
    );
  if (id === 'la-dilated') return derivedFlagged(by('la-volume-index'), 'la-volume-index', 'alto');
  // the PSVD needs the cava; the peak TR velocity is the key echo variable (ESC/ERS 2022, ASE 2025)
  if (id === 'ph-probable')
    return (
      named('PSVD', derivedFlagged(by('rvsp'), 'rvsp', 'alto')) ??
      named('IT', abnormal('tr-vmax', 'alto'))
    );
  if (id === 'lv-dilated')
    return (
      named('DTDVI', abnormal('lv-edd', 'alto')) ??
      named('VTDVI', derivedFlagged(by('lv-edv-index'), 'lv-edv-index', 'alto'))
    );
  if (id === 'diastolic-dysfunction')
    return (
      named('e′ septal', abnormal('e-prime-septal', 'bajo')) ??
      named('e′ lateral', abnormal('e-prime-lateral', 'bajo'))
    );
  // the first positive LAP criterion in the algorithm's order (ASE 2025); E/A ≥ 2 counts only with reduced e′, so it is
  // not quoted; LAVI is excluded in AF and in moderate/severe MR (not mild MR such as HOCM)
  if (id === 'filling-pressure-elevated') {
    const ee = by('e-eprime');
    const lap = by('diastolic-assessment')?.fillingPressure;
    const { lv, mitral, regurgitation, rightHeart } = truth ?? {};
    if (mitral && regurgitation && rightHeart &&
        Object.values(diastolicExclusions({ lv, mitral, regurgitation, rightHeart })).some(Boolean)) return null;
    if ((lap && lap !== 'elevated') ||
        restrictedMitralInflow(validMeasure('mva-planimetry')?.value, derivedExact(by('mva-pht')),
          derivedExact(by('mitral-mean-gradient')))) return null;
    if (truth?.rhythm === 'atrial-fibrillation') {
      // ASE 2025 Figure 8 (AF LAP): septal E/e′ > 11, E ≥ 1.0 m/s, TR > 2.8 m/s, DT ≤ 160 ms (LAVI excluded).
      const eVal = validMeasure('mitral-e')?.value;
      const esVal = validMeasure('e-prime-septal')?.value;
      const septalEeRaw = eVal !== undefined && esVal !== undefined && esVal > 0
          ? (eVal * 100) / esVal
          : ee && ee.label.endsWith('septal')
            ? derivedExact(ee)
            : NaN;
      const formatAbove = (v: number, limit: number) => {
        if (!Number.isFinite(v) || v <= limit) return null;
        let fixed = v.toFixed(1);
        if (Number(fixed) <= limit) {
          const two = v.toFixed(2);
          if (Number(two) > limit) fixed = two;
        }
        return esDecimal(fixed);
      };
      return (
        named('E/e′ septal', formatAbove(septalEeRaw, 11)) ??
        named('E', measureIf('mitral-e', (v) => v >= 1.0)) ??
        named('IT', measureIf('tr-vmax', v => v > 2.8)) ??
        named('TD', measureIf('mitral-dt', (v) => v > 0 && v <= 160))
      );
    }
    const eeRange =
      ee?.num === undefined && ee ? (ee.label.endsWith('septal') ? 'e-eprime-septal' : 'e-eprime-lateral') : 'e-eprime';
    const mrRf = derivedExact(by('mr-rf'));
    const mrEroa = derivedExact(by('mr-eroa-pisa'));
    const mrVc = validMeasure('mr-vena-contracta')?.value;
    const hasQuantMr = Number.isFinite(mrRf) || Number.isFinite(mrEroa);
    const significantMr =
      (Number.isFinite(mrRf) && mrRf >= 30) ||
      (Number.isFinite(mrEroa) && mrEroa >= 0.2) ||
      (!hasQuantMr && mrVc !== undefined && Number.isFinite(mrVc) && mrVc >= 0.5);
    const laReliable = !significantMr;
    return (
      named('E/e′', derivedFlagged(ee, eeRange, 'alto')) ??
      named('IT', abnormal('tr-vmax', 'alto')) ??
      (laReliable ? named('IVAI', derivedFlagged(by('la-volume-index'), 'la-volume-index', 'alto')) : null)
    );
  }
  if (id === 'lvh')
    return named('IMVI', derivedFlagged(by('lv-mass-index'), 'lv-mass-index', 'alto'));
  if (id === 'as-mild')
    return (
      named('AVA', derivedIf(by('ava-continuity'), (v) => v > 1.5 && v <= 2.0, 'ava-continuity')) ??
      named('Vmáx', measureIf('av-vmax', (v) => v >= MILD_AS_MIN_VMAX_MPS && v < 3.0))
    );
  if (id === 'as-moderate')
    return (
      named('AVA', derivedIf(by('ava-continuity'), (v) => v > 1.0 && v <= 1.5, 'ava-continuity')) ??
      named('gradiente medio', derivedIf(by('av-mean-gradient'), (v) => v >= 20 && v < 40, 'av-mean-gradient')) ??
      named('Vmáx', measureIf('av-vmax', (v) => v >= 3.0 && v < 4.0))
    );
  if (id === 'as-severe')
    return (
      named('AVA', derivedIf(by('ava-continuity'), (v) => v > 0 && v <= 1.0, 'ava-continuity')) ??
      named('gradiente medio', derivedIf(by('av-mean-gradient'), (v) => v >= 40, 'av-mean-gradient')) ??
      named('Vmáx', measureIf('av-vmax', (v) => v >= 4.0))
    );
  if (id === 'mr-mild' || id === 'mr-moderate' || id === 'mr-severe') {
    // Each candidate must support the selected band. A discordant measurement
    // cannot supply the parenthesis, but another independent one can.
    const band = (v: number, min: number, moderate: number, severe: number) =>
      id === 'mr-mild' ? v >= min && v < moderate : id === 'mr-moderate' ? v >= moderate && v < severe : v >= severe;
    // Clinical mechanism is unavailable in a blind exam. Use the learner's own flow index.
    const limits = mitralSevereThresholds({
      secondary: truth?.regurgitation?.mr?.secondary,
      lowFlow: derivedExact(by('sv-index')) < LOW_FLOW_SVI_ML_M2,
    });
    const volume = (v: number) => v > 0 && band(v, 0, 30, limits.regurgitantVolumeMl);
    return (
      named('FR', derivedIf(by('mr-rf'), v => band(v, 10, 30, 50))) ??
      named('ORE', derivedIf(by('mr-eroa-pisa'), v => band(v, 0.1, 0.2, limits.eroaCm2))) ??
      named('VR', derivedIf(by('mr-rvol-volumetric'), volume)) ??
      named('VR', derivedIf(by('mr-rvol-pisa'), volume)) ??
      named('VC', measureIf('mr-vena-contracta', v => v > 0 && band(v, 0, 0.3, 0.7)))
    );
  }
  if (id === 'tr-significant')
    return named('ORE', derivedIf(by('tr-eroa-pisa'), v => v >= 0.2)) ??
      named('VR', derivedIf(by('tr-rvol-pisa'), v => v >= 30));
  if (id === 'ar-mild' || id === 'ar-moderate' || id === 'ar-severe') {
    const band = (v: number, moderate: number, severe: number) => id === 'ar-mild'
      ? v > 0 && v < moderate : id === 'ar-moderate' ? v >= moderate && v < severe : v >= severe;
    return (
      named('ORE', derivedIf(by('ar-eroa-pisa'), v => band(v, 0.1, PISA_SEVERE.ar.eroaCm2))) ??
      named('VR', derivedIf(by('ar-rvol-pisa'), v => band(v, 30, PISA_SEVERE.ar.rvolMl))) ??
      named('VC', measureIf('ar-vena-contracta', v =>
        id === 'ar-mild' ? v > 0 && v < 0.3 : id === 'ar-moderate' ? v >= 0.3 && v <= 0.6 : v > 0.6)) ??
      named('PHT', measureIf('ar-pht', v =>
        id === 'ar-mild' ? v > 500 : id === 'ar-moderate' ? v >= 200 && v <= 500 : v > 0 && v < 200))
    );
  }
  if (id === 'ms-present')
    return (
      named('AVM por planimetría', measureIf('mva-planimetry', (v) => v > 0 && v <= 1.5)) ??
      named('AVM', derivedIf(by('mva-pht'), (v) => v <= 1.5, 'mva-pht')) ??
      named('gradiente medio', derivedIf(by('mitral-mean-gradient'), (v) => v >= 5, 'mitral-mean-gradient'))
    );
  if (id === 'lvot-obstruction')
    return named('gradiente pico', derivedFlagged(by('lvot-dynamic-gradient'), 'lvot-dynamic-gradient', 'alto'));
  if (id === 'asymmetric-septal-hypertrophy') {
    const ivs = validMeasure('ivsd');
    const pw = validMeasure('lvpwd');
    if (!ivs || ivs.value < 1.5) return null;
    if (pw && pw.value > 0 && ivs.value / pw.value < 1.3) return null;
    return named('SIV', flaggedMeasure('ivsd')?.text ?? null);
  }
  if (id === 'rv-dilated')
    return (
      named('diámetro basal', abnormal('rv-basal', 'alto')) ??
      named('VD/VI', derivedFlagged(by('rv-lv-basal-ratio'), 'rv-lv-basal-ratio', 'alto'))
    );
  if (id === 'effusion') return measureIf('pericardial-effusion', (v) => v > 0);
  if (id === 'tamponade')
    return (
      named('variación E mitral', derivedFlagged(by('mitral-e-variation'), 'mitral-e-variation', 'alto')) ??
      named('variación E tricuspídea', derivedFlagged(by('tricuspid-e-variation'), 'tricuspid-e-variation', 'alto'))
    );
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
  truth: ConclusionTruth | null = null,
): string {
  const f = getFinding(id);
  const label = f?.reportLabel ?? f?.label ?? id;
  const value = supportingValue(id, derived, measurements, truth);
  return value ? `${label} (${value})` : label;
}
