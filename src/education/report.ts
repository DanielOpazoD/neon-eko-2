import { PISA, PISA_TARGETS, PISA_SEVERE, pisaDirection } from '@/clinical/pisa';
import { assessDiastolic, mitralAnnularRatio, restrictedMitralInflow, type FillingPressureAssessment } from '@/clinical/guidelines/diastolicAssessment';
import { describeLvotPw, describeLvotWindows } from '@/simulator/measurements/lvotSurveyFormat';
import { sameAcquisitionStudy, sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { stripTimeAtX } from '@/simulator/measurements/stripPoint';
import { respiratoryDepth } from '@/simulator/cardiac-cycle/respiration';
import { FREE_BREATHING_EXPIRATORY_DEPTH_MAX, FREE_BREATHING_INSPIRATORY_DEPTH_MIN } from '@/simulator/measurements/autoIvc';
import { trAcquisitionView } from '@/simulator/windows/viewLabels';
import { diastolicExclusions, modelDiastolicAssessment, modelPulmonaryAssessment } from './modelInterpretation';
import { NORMAL_RANGES, rangeFlag, rangeText } from '@/clinical/guidelines/normalRanges';
import { gradeAorticRegurgitation, gradeMitralRegurgitation } from '@/clinical/guidelines/valveGrading';
import { blindDopplerLabel, type Measurement } from '@/simulator/measurements/types';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { RIGHT_HEART_RULES } from '@/clinical/reference-values';
import { clinicalMeasurements, rvAreaStudy } from './rvVolumeStudy';
import { LVOT_PW_BEFORE_SAM } from './technique';
import { biplaneVolume, lvAxisNote, lvSimpsonStudy } from './simpsonStudy';
export { biplaneVolume } from './simpsonStudy';
import {
  aggregateAorticMeanGradient,
  aggregateProtocolMeasurement,
  aggregateValidProtocolMeasurement,
  currentStudy,
  distinctBeats,
  hasInvalidTechnique,
  lvotVtiForFlow,
  formatAggregateValue,
  multiBeatAverages,
  type MeasurementAggregate,
} from './multiBeat';
export {
  aggregateProtocolMeasurement,
  aggregateValidProtocolMeasurement,
  lvotVtiForFlow,
  multiBeatAverages,
  type MeasurementAggregate,
};
import {
  cardiacOutput,
  fractionalAreaChange,
  fractionalShorteningPct,
  lvMassDevereuxG,
  mvaFromPht,
  colorPisaAliasingVelocityMps,
  pisaFlowRateMlps,
  relativeWallThickness,
  rvspFromTr,
  simplifiedBernoulli,
} from '@/clinical/formulas';

/**
 * Educational report assembly (spec 26). Deterministic; the learner's values and the calculations derived from them.
 * The comparison with the model is the score table's (`scoreRowCells`, `modelComparisonRows`), once corrected.
 */
export interface ReportRow {
  id: string;
  label: string;
  value: string;
  modality: string;
  view: string | null;
  viewScore: number | null;
  /** Normal range for the patient's sex and where the value sits (decision 175); null without a range. */
  range: string | null;
  rangeFlag: 'low' | 'normal' | 'high' | null;
  /** technique grade (0..100) and its non-ok findings; null for free measurements */
  technique: { score: number; level: 'ok' | 'warn' | 'invalid'; notes: string[] } | null;
}

/** Calculations derived from the user's own protocol measurements (never from the truth). */
export interface DerivedRow {
  id: string;
  label: string;
  value: string;
  formula: string;
  inputs: string;
  qualityNote?: string;
  /** The practice synthesis, so conclusions need not parse the displayed Spanish. */
  fillingPressure?: FillingPressureAssessment;
  /** Exact numeric value on ranged/compared derived rows; omitted on single-site septal/lateral E/e′. */
  num?: number;
}

export interface EducationalReport {
  rows: ReportRow[];
  derived: DerivedRow[];
}

/** Use the measured column rather than the respiration of the sector above the strip. */
function hepaticBreath(m: Measurement): 'expiration' | 'inspiration' | undefined {
  const state = m.acquisition?.patient?.respiration;
  if (state === 'inspiration' || state === 'expiration') return state;
  if (state === 'breath-hold') return 'expiration';
  if (state !== 'free-breathing' || !m.captureStrip || !m.geometry[0]) return;
  const time = stripTimeAtX(m.captureStrip, m.geometry[0].x);
  if (time === null) return;
  const depth = respiratoryDepth(time);
  if (depth <= FREE_BREATHING_EXPIRATORY_DEPTH_MAX) return 'expiration';
  if (depth >= FREE_BREATHING_INSPIRATORY_DEPTH_MIN) return 'inspiration';
}

function isPwVelocity(m: Measurement): boolean {
  return m.modality === 'pw' && m.kind === 'velocity' && m.units === 'm/s' && Number.isFinite(m.value);
}

function hepaticFlowRows(study: Measurement[], rows: DerivedRow[], feedback: boolean): void {
  const valid = study.filter(m => isPwVelocity(m) && !hasInvalidTechnique(m));
  // In the subcostal hepatic window antegrade flow to the RA is away
  // from the transducer. Display inversion is already removed at capture.
  const s = valid.findLast(m => m.measurementId === 'hv-s');
  const ds = valid.filter(m => m.measurementId === 'hv-d');
  const d = ds.at(-1);
  if (s && (s.value > 0 || (d && d.value < 0))) {
    const ratio = s.value <= 0 && d && d.value < 0 ? s.value / d.value : undefined;
    rows.push({
      id: 'hv-sd-ratio', label: 'Flujo sistólico venoso hepático',
      value: ratio === undefined ? 'S invertida' : 'S/D ' + ratio.toFixed(2),
      formula: 'Dirección de S y relación S/D',
      inputs: 'S ' + s.value.toFixed(2) + ' m/s' + (d ? ', D ' + d.value.toFixed(2) + ' m/s' : ''),
      qualityNote: !feedback ? undefined : s.value > 0
        ? 'La inversión sistólica apoya IT grave. Integrar con el resto del estudio.'
        : ratio !== undefined && ratio < 1 ? 'Onda S atenuada respecto a D.' : undefined,
    });
  }
  const exp = ds.findLast(m => hepaticBreath(m) === 'expiration');
  const insp = ds.findLast(m => hepaticBreath(m) === 'inspiration');
  const reversal = exp && exp.value > 0 ? exp : d && d.value > 0 ? d : undefined;
  const reduced = exp && insp && exp.value <= 0 && exp.value > insp.value;
  if (reversal || reduced) {
    const expiratory = reversal === exp;
    rows.push({
      id: 'hv-d-variation', label: 'Flujo diastólico venoso hepático',
      value: reversal ? 'D invertida' + (expiratory ? ' en espiración' : '') : 'D menor en espiración',
      formula: 'Dirección de D y variación respiratoria',
      inputs: reversal ? 'D ' + reversal.value.toFixed(2) + ' m/s'
        : 'D insp. ' + insp!.value.toFixed(2) + ' m/s, esp. ' + exp!.value.toFixed(2) + ' m/s',
      qualityNote: feedback && expiratory && reversal
        ? 'La inversión diastólica espiratoria puede acompañar al taponamiento.' : undefined,
    });
  }
}

/** Present blind Auto traces as free signals. Keeping their protocol IDs would also
 * reveal their target through reference ranges, formulas and supporting findings. */
export function blindReportMeasurement(m: Measurement): Measurement {
  const label = blindDopplerLabel(m);
  return label ? { ...m, label, measurementId: null } : m;
}

export function buildEducationalReport(
  measurements: Measurement[],
  truth: StructuredEchoTruth | null,
  hideTruth: boolean,
): EducationalReport {
  const sex = truth?.sex ?? null;
  const visible = hideTruth ? measurements.map(blindReportMeasurement) : measurements;
  const rows: ReportRow[] = clinicalMeasurements(visible).map((m) => {
    // until the exam is finished the report names no view and grades no technique: both say which view the image
    // shows, which is part of what the exam asks (decision 154)
    const tq =
      m.technique && !hideTruth
        ? {
            score: Math.round(m.technique.score * 100),
            level: m.technique.findings.some((f) => f.level === 'invalid')
              ? ('invalid' as const)
              : m.technique.findings.some((f) => f.level === 'warn')
                ? ('warn' as const)
                : ('ok' as const),
            notes: m.technique.findings.filter((f) => f.level !== 'ok').map((f) => f.message),
          }
        : null;
    return {
      id: m.id,
      label: m.label,
      value: `${m.value.toFixed(m.kind === 'time' || m.kind === 'volume' ? 0 : 2)} ${m.units}`,
      modality: m.modality,
      view: hideTruth ? null : m.trComparison ? trAcquisitionView(m.trComparison.window) : m.sourceViewId,
      viewScore: hideTruth ? null : m.viewScore,
      // the patient's sex is a demographic, not the truth: the range is shown in the exam too (decision 175)
      range: sex && m.measurementId ? rangeText(m.measurementId, sex, truth?.ageYears) : null,
      rangeFlag:
        sex && m.measurementId ? rangeFlag(m.measurementId, sex, m.value, truth?.ageYears) : null,
      technique: tq,
    };
  });
  const derived = deriveCalculations(visible, truth?.bsaM2 ?? null, !hideTruth, reportContext(truth, hideTruth));
  return { rows, derived };
}

/** Average validated mitral tracings within the most recently used window. */
export function measuredMitralGradient(ms: Measurement[]) {
  // Resolve corrections per window before rejecting unknown timing. Otherwise a duplicate
  // Auto of that beat can silently supply the very gradient the edit invalidated.
  const hasGradient = (m: Measurement) => m.mitralCwRhythm && Number.isFinite(m.rrS) && m.rrS! > 0 &&
    Number.isFinite(m.derived?.meanGradientMmHg) && m.derived!.meanGradientMmHg! >= 0;
  const traces = currentStudy(ms).filter(m => m.measurementId === 'mitral-vti' && m.modality === 'cw' &&
    !hasInvalidTechnique(m) && (m.userEdited || hasGradient(m)));
  const verified = distinctBeats(traces, true).filter(hasGradient);
  const last = verified.at(-1);
  if (!last) return null;
  // Repeated measures of the same beat count once. Keep one acoustic window and rhythm.
  const group = verified.filter(m => m.sourceViewId === last.sourceViewId && m.mitralCwRhythm === last.mitralCwRhythm)
    .map(m => ({...m, value: m.derived!.meanGradientMmHg!, units: 'mmHg'}));
  return aggregateProtocolMeasurement(group, 'mitral-vti');
}

/**
 * Aortic mean gradient (ASE/EACVI severe AS: ≥ 40 mmHg) averaged over the traced aortic VTI beats, each of which stores
 * the mean of 4v² over its envelope. Report-only: apical CW in severe AS reads 41-43 mmHg against a model 50 mmHg.
 */
export function measuredAorticMeanGradient(ms: Measurement[]) {
  return aggregateAorticMeanGradient(ms);
}

/** A gradient belongs to the single CW beat whose subaortic crest was verified and marked. */
export function measuredDynamicLvot(ms: readonly Measurement[]): Measurement | null {
  const inStudy = currentStudy(ms);
  for (let i = inStudy.length - 1; i >= 0; i--) {
    const m = inStudy[i]!;
    if (
      m.measurementId !== 'lvot-peak-velocity' ||
      m.modality !== 'cw' ||
      !Number.isFinite(m.value) ||
      !(m.value > 0) ||
      (!Number.isFinite(m.derived?.peakEjectionFraction) && !Number.isFinite(m.derived?.signedMps)) ||
      hasInvalidTechnique(m)
    )
      continue;
    return m;
  }
  return null;
}

/** Latest technically valid protocol measurement in the current study by id. */
function latestValid(ms: readonly Measurement[], id: string): Measurement | null {
  const inStudy = currentStudy(ms);
  for (let i = inStudy.length - 1; i >= 0; i--) {
    const m = inStudy[i]!;
    if (m.measurementId === id && !hasInvalidTechnique(m)) return m;
  }
  return null;
}

/** PSVD requires two measured phases of the cava from the same study. */
export function measuredRightAtrialPressure(
  ms: readonly Measurement[],
  reference?: Measurement['acquisition'],
): ReturnType<typeof rightAtrialPressure> | null {
  const exp = latestValid(ms, 'ivc-diameter'),
    insp = latestValid(ms, 'ivc-diameter-inspiration');
  if (
    !exp ||
    !insp ||
    !Number.isFinite(exp.value) ||
    !Number.isFinite(insp.value) ||
    !(exp.value > 0) ||
    !(insp.value > 0)
  )
    return null;
  const a = exp.acquisition,
    b = insp.acquisition;
  const aResp = a?.patient?.respiration;
  const bResp = b?.patient?.respiration;
  const freeBreathingPair = aResp === 'free-breathing' || bResp === 'free-breathing';
  // Explicit valid respiratory pairings:
  // - held expiration/breath-hold + held inspiration (classic sniff test)
  // - free-breathing + free-breathing (expiratory max + inspiratory nadir within same study)
  // - free-breathing + held inspiration (never held expiration + free-breathing inspiration)
  const validRespPair =
    aResp && bResp
      ? ((aResp === 'expiration' || aResp === 'breath-hold') && bResp === 'inspiration') ||
        (aResp === 'free-breathing' && (bResp === 'free-breathing' || bResp === 'inspiration'))
      : (!aResp || aResp === 'expiration' || aResp === 'breath-hold' || aResp === 'free-breathing') &&
        (!bResp || bResp === 'inspiration' || bResp === 'free-breathing');
  // Allow modest caliper noise (~1 mm / 5 %) on plethoric non-collapsing IVCs (e.g. tamponade 2.52 vs 2.56 cm)
  // while rejecting true inverted pairs (e.g. 1.2 vs 1.8 cm) in free breathing.
  const maxInspNoiseCm = Math.max(0.1, exp.value * 0.05);
  if (
    !sameAcquisitionStudy(a, b) || !sameAcquisitionStudy(a, reference) || !sameAcquisitionStudy(b, reference) ||
    (a && b && (a.windowDifficulty ?? 'case') !== (b.windowDifficulty ?? 'case')) ||
    (a?.patient &&
      b?.patient &&
      (a.patient.position !== b.patient.position ||
        Math.abs(a.patient.headElevationDeg - b.patient.headElevationDeg) > 1)) ||
    !validRespPair ||
    (freeBreathingPair && insp.value > exp.value + maxInspNoiseCm) ||
    (a?.probe && b?.probe && !sameCineProbePosition(a.probe, b.probe))
  )
    return null;
  // Legacy pairs have no maneuver metadata. Keep the historical threshold
  // but distinguish that assumption from a captured sniff.
  const maneuver = bResp === 'inspiration' ? 'sniff' : freeBreathingPair ? 'quiet' : 'unknown';
  return rightAtrialPressure(exp.value, insp.value, maneuver);
}

/** Upper limit of the normal LA volume index, both sexes (mL/m², ASE/EACVI 2015). */
const LA_VOLUME_INDEX_MAX = NORMAL_RANGES['la-volume-index']!.male.high!;

/** Only demographics and eligibility enter the worksheet. Never substitute model Doppler data. */
export function reportContext(t: StructuredEchoTruth | null, hideTruth: boolean) {
  if (!t || hideTruth || !t.mitral || !t.rightHeart || !t.regurgitation) return undefined;
  return {
    sex: t.sex, ageYears: t.ageYears, rhythm: t.rhythm, bmiKgM2: t.bmiKgM2,
    exclusions: diastolicExclusions(t), aorticRegurgitation: !!t.regurgitation.ar,
  };
}

/** The screen for stenosis is not a general conversion of every short E-wave downslope.
 * ASE rheumatic disease Table 2: above 2.5 cm², do not report a stenotic valve area. */
export function mitralPhtArea(ms?: number | null): number | undefined {
  if (ms == null || !Number.isFinite(ms) || ms <= 0) return undefined;
  const area = mvaFromPht(ms);
  return area <= 2.5 ? area : undefined;
}

/**
 * Composite calculations from the user's measurements (spec 26.3): each row states its formula and inputs. The body
 * surface area is a demographic of the patient, like the sex, and indexes the atrial volume.
 */
export function deriveCalculations(
  ms: Measurement[],
  bsaM2: number | null = null,
  showViewFeedback = true,
  context?: ReturnType<typeof reportContext>,
): DerivedRow[] {
  const rows: DerivedRow[] = [];
  const studyMs = currentStudy(ms);
  const agg = (id: string) => aggregateValidProtocolMeasurement(ms, id);
  const v = (id: string) => agg(id)?.value ?? null;
  const beatNote = (a: MeasurementAggregate | null) =>
    !a?.isAveraged ? '' : ` (${a.respiratoryVariationPct !== undefined ? 'espiración,' : 'prom.'} ${a.beatCount} lat.)`;
  const lv = lvSimpsonStudy(ms);
  const lengths = (b: { a4cLongAxisCm: number; a2cLongAxisCm: number }) =>
    showViewFeedback
      ? `Eje A4C ${b.a4cLongAxisCm.toFixed(1)} cm, A2C ${b.a2cLongAxisCm.toFixed(1)} cm`
      : `Ejes de ${b.a4cLongAxisCm.toFixed(1)} y ${b.a2cLongAxisCm.toFixed(1)} cm`;
  const discFormula = 'Σ π/4 · a·b · L/20 (discos elípticos, L la mayor)';
  for (const [id, label, volume, phase] of [
    ['lv-edv-biplane', 'VTD biplano', lv.edBiplane, 'telediástole'],
    ['lv-esv-biplane', 'VTS biplano', lv.esBiplane, 'telesístole'],
  ] as const) {
    if (volume) rows.push({
      id, label, value: `${volume.volumeMl.toFixed(0)} mL`, num: volume.volumeMl, formula: discFormula,
      inputs: lengths(volume),
      qualityNote: showViewFeedback ? lvAxisNote(volume, phase) : undefined,
    });
  }
  if (lv.biplane) {
    const { edvMl, esvMl, efPct } = lv.biplane;
    const inputs = `VTD ${edvMl.toFixed(0)} mL, VTS ${esvMl.toFixed(0)} mL`;
    rows.push(
      { id: 'ef-biplane', label: 'FEVI (Simpson biplano)', value: `${efPct.toFixed(0)} %`, num: efPct,
        formula: '(VTD − VTS) / VTD, biplanos', inputs, qualityNote: showViewFeedback ? lv.poseNote : undefined },
      { id: 'sv-biplane', label: 'Volumen sistólico (Simpson biplano)', value: `${(edvMl - esvMl).toFixed(0)} mL`,
        num: edvMl - esvMl, formula: 'VTD − VTS, biplanos', inputs },
    );
  }
  if (lv.single) {
    const { ed, es, efPct, view } = lv.single;
    const method = showViewFeedback ? `Simpson monoplano ${view.toUpperCase()}` : 'Simpson monoplano';
    const inputs = `VTD ${ed.value.toFixed(0)} mL, VTS ${es.value.toFixed(0)} mL`;
    rows.push(
      { id: 'ef-simpson', label: `FEVI (${method})`, value: `${efPct.toFixed(0)} %`, num: efPct,
        formula: '(VTD − VTS) / VTD', inputs, qualityNote: showViewFeedback && !lv.biplane ? lv.poseNote : undefined },
      { id: 'sv-simpson', label: `Volumen sistólico (${method})`, value: `${(ed.value - es.value).toFixed(0)} mL`,
        num: ed.value - es.value, formula: 'VTD − VTS', inputs },
    );
  }
  if (showViewFeedback && !lv.single && lv.poseNote) rows.push({
    id: 'simpson-quality', label: 'Simpson', value: 'Repetir trazados',
    formula: 'VTD y VTS del mismo plano y latido', inputs: 'Sin pareja válida', qualityNote: lv.poseNote,
  });
  const lvEdv = lv.edBiplane?.volumeMl ?? lv.single?.ed.value ?? v('lv-edv-simpson');
  if (lvEdv !== null && lvEdv > 0 && bsaM2 !== null && bsaM2 > 0) {
    const index = lvEdv / bsaM2;
    rows.push({
      id: 'lv-edv-index',
      label: 'Índice de volumen telediastólico del VI (VTDVI)',
      value: `${index.toFixed(0)} mL/m²`,
      num: index,
      formula: 'VTD / SC',
      inputs: `${lv.edBiplane ? 'biplano' : 'monoplano'} ${lvEdv.toFixed(0)} mL / ${bsaM2.toFixed(2)} m²`,
    });
  }
  const lvEsv = lv.esBiplane?.volumeMl ?? lv.single?.es.value ?? v('lv-esv-simpson');
  if (lvEsv !== null && lvEsv > 0 && bsaM2 !== null && bsaM2 > 0) {
    const index = lvEsv / bsaM2;
    rows.push({
      id: 'lv-esv-index', label: 'Índice de volumen telesistólico del VI (VTSVI)',
      value: `${index.toFixed(0)} mL/m²`, num: index, formula: 'VTS / SC',
      inputs: `${lv.esBiplane ? 'biplano' : 'monoplano'} ${lvEsv.toFixed(0)} mL / ${bsaM2.toFixed(2)} m²`,
    });
  }
  const laBi = biplaneVolume(ms, 'la-volume');
  if (laBi)
    rows.push({
      id: 'la-volume-biplane',
      label: 'Volumen de la AI (biplano)',
      value: `${laBi.volumeMl.toFixed(0)} mL`,
      formula: discFormula,
      // the two atrial lengths should agree within 5 mm (ASE/EACVI 2015)
      inputs: lengths(laBi) + (showViewFeedback && Math.abs(laBi.a4cLongAxisCm - laBi.a2cLongAxisCm) > 0.5
        ? ' — longitudes dispares: revisa el acortamiento' : ''),
    });
  const laVolume = laBi?.volumeMl ?? v('la-volume');
  if (laVolume !== null && bsaM2 !== null && bsaM2 > 0) {
    const index = laVolume / bsaM2;
    rows.push({
      id: 'la-volume-index',
      label: 'Índice de volumen de la AI',
      // «alto» is the report's range flag, as for every other value
      value: `${index.toFixed(0)} mL/m²`,
      num: index,
      formula: `V / SC (normal ≤ ${LA_VOLUME_INDEX_MAX} mL/m²)`,
      inputs: `${laBi ? 'biplano' : 'monoplano'} ${laVolume.toFixed(0)} mL / ${bsaM2.toFixed(2)} m²`,
    });
  }
  const lvEddAgg = agg('lv-edd'),
    lvEsdAgg = agg('lv-esd'),
    ivsdAgg = agg('ivsd'),
    lvpwdAgg = agg('lvpwd');
  const lvEdd = lvEddAgg?.value ?? null,
    lvEsd = lvEsdAgg?.value ?? null,
    ivsd = ivsdAgg?.value ?? null,
    lvpwd = lvpwdAgg?.value ?? null;
  if (lvEdd !== null && lvEsd !== null && lvEdd > 0) {
    rows.push({
      id: 'lv-fs',
      label: 'Fracción de acortamiento (VI)',
      value: `${fractionalShorteningPct(lvEdd, lvEsd).toFixed(0)} %`,
      formula: '(DTDVI − DTSVI) / DTDVI',
      inputs: `DTDVI ${lvEdd.toFixed(2)} cm${beatNote(lvEddAgg)}, DTSVI ${lvEsd.toFixed(2)} cm${beatNote(lvEsdAgg)}`,
    });
  }
  if (lvEdd !== null && lvpwd !== null && lvEdd > 0 && lvpwd > 0) {
    const rwt = relativeWallThickness(lvEdd, lvpwd);
    rows.push({
      id: 'lv-rwt',
      label: 'Grosor parietal relativo (GPR)', num: rwt,
      value: `${rwt.toFixed(2)}${rwt > 0.42 ? ' (concéntrico)' : ''}`,
      formula: '2·PPd / DTDVI (normal ≤ 0,42)',
      inputs: `PPd ${lvpwd.toFixed(2)} cm${beatNote(lvpwdAgg)}, DTDVI ${lvEdd.toFixed(2)} cm${beatNote(lvEddAgg)}`,
    });
  }
  if (lvEdd !== null && ivsd !== null && lvpwd !== null && lvEdd > 0 && ivsd > 0 && lvpwd > 0) {
    const massG = lvMassDevereuxG(lvEdd, ivsd, lvpwd);
    rows.push({
      id: 'lv-mass',
      label: 'Masa del VI (Devereux)',
      value: `${massG.toFixed(0)} g`,
      formula: '0,8·1,04·[(DTD + SIV + PP)³ − DTD³] + 0,6',
      inputs: `DTD ${lvEdd.toFixed(2)}, SIV ${ivsd.toFixed(2)}, PP ${lvpwd.toFixed(2)} cm`,
    });
    if (bsaM2 !== null && bsaM2 > 0) {
      const massIndex = massG / bsaM2;
      rows.push({
        id: 'lv-mass-index',
        label: 'Índice de masa del VI (IMVI)',
        value: `${massIndex.toFixed(0)} g/m²`,
        num: massIndex,
        formula: 'Masa VI / SC',
        inputs: `${massG.toFixed(0)} g / ${bsaM2.toFixed(2)} m²`,
      });
      if (showViewFeedback && context) {
        const rwt = relativeWallThickness(lvEdd, lvpwd);
        const concentric = rangeFlag('lv-rwt', context.sex, rwt) === 'high';
        const lvh = rangeFlag('lv-mass-index', context.sex, massIndex) === 'high';
        const geometry = lvh ? (concentric ? 'HVI concéntrica' : 'HVI excéntrica')
          : (concentric ? 'Remodelado concéntrico' : 'Normal');
        rows.push({
          id: 'lv-geometry', label: 'Geometría del VI', value: geometry,
          formula: 'IMVI según sexo y GPR (Lang 2015)',
          inputs: `IMVI ${massIndex.toFixed(1)} g/m², GPR ${rwt.toFixed(2)}`,
        });
      }
    }
  }
  const lvotDAgg = agg('lvot-diameter'),
    lvotVtiAgg = agg('lvot-vti');
  const lvotD = lvotDAgg?.value ?? null,
    lvotVti = lvotVtiAgg?.value ?? null;
  // a measurement graded invalid assesses nothing: a stray «VC IAo» on an MR jet, no aortic neck seen, dropped the MR
  // volume and fraction of a severe MR study
  const assessed = (prefix: string) => studyMs.some((m) => m.measurementId?.startsWith(prefix) &&
    !hasInvalidTechnique(m) && agg(m.measurementId) !== null);
  // A dynamic LVOT obstruction (CW gradient, LVOT Vmax of an obstruction, a PW sample before the SAM) leaves no reliable
  // LVOT flow. An LVOT Vmax recorded to exclude obstruction (0.67-0.73 m/s, 2 mmHg, in HFrEF and MVP) used to drop the
  // volumetric MR rows: it counts from the 30 mmHg of the 'lvot-obstruction' finding.
  const lvotPeak = measuredDynamicLvot(ms);
  const obstructed = simplifiedBernoulli(lvotPeak?.value ?? agg('lvot-peak-velocity')?.value ?? 0) >= 30 ||
    lvotVtiAgg?.beats.some((m) => m.technique?.findings.some((f) => f.message === LVOT_PW_BEFORE_SAM));
  let reversedThroughout = false;
  for (const site of ['ao-desc', 'ao-abd'] as const) {
    const edv = agg(site + '-edv');
    if (!edv || !edv.beats.every(isPwVelocity)) continue;
    const abdominal = site === 'ao-abd';
    const forward = edv.latest.derived?.antegradeSign ?? (abdominal ? 1 : -1);
    if (!(edv.value * forward < 0)) continue;
    const sustained = edv.beats.every(m => m.derived?.holodiastolicReversal === 1);
    reversedThroughout ||= sustained;
    const strong = abdominal || Math.abs(edv.value) >= 0.2;
    rows.push({
      id: site + '-reversal', label: abdominal ? 'Flujo en aorta abdominal' : 'Flujo en aorta descendente',
      value: sustained ? 'Inversión holodiastólica' : 'Inversión telediastólica',
      formula: 'Dirección al inicio del QRS respecto a la eyección',
      inputs: 'VTD ' + edv.value.toFixed(2) + ' m/s' + beatNote(edv),
      qualityNote: !showViewFeedback ? undefined : sustained
        ? strong ? 'Hallazgo que apoya IAo grave.' : 'Integrar con los demás signos de IAo.'
        : 'Confirma el flujo inverso durante toda la diástole antes de valorar la gravedad de la IAo.',
    });
  }
  const arPresent = assessed('ar-') || reversedThroughout || (showViewFeedback && context?.aorticRegurgitation);
  let lvotArea: number | null = null;
  if (lvotD !== null) {
    lvotArea = Math.PI * (lvotD / 2) * (lvotD / 2);
    rows.push({
      id: 'lvot-area',
      label: 'Área del TSVI',
      value: `${lvotArea.toFixed(2)} cm²`,
      formula: 'π·(D/2)²',
      inputs: `D ${lvotD.toFixed(2)} cm${beatNote(lvotDAgg)}`,
      qualityNote: showViewFeedback && lvotDAgg?.beats.some(m => m.lvotDiameterPlane === 'single')
        ? 'El diámetro del TSVI incluye una medición en un solo plano. Confirma el centrado antes de interpretar el área y los cálculos de flujo.'
        : showViewFeedback && lvotDAgg?.beats.some(m => m.lvotDiameterPlane === 'partial')
          ? 'El TSVI solo se comparó hacia un lado. Completa el barrido para confirmar el área y los cálculos de flujo.' : undefined,
    });
  }
  if (lvotArea !== null && lvotVti !== null) {
    // the LVOT carries the aortic regurgitant volume too: AR reads total systolic, not net forward, flow
    const arFlowNote = arPresent ? 'Incluye el volumen regurgitante aórtico.' : undefined;
    rows.push({
      id: 'sv-doppler',
      label: arPresent ? 'Volumen sistólico anterógrado del TSVI' : 'Volumen sistólico (Doppler)',
      value: `${(lvotArea * lvotVti).toFixed(0)} mL`,
      num: lvotArea * lvotVti,
      formula: 'Área TSVI × VTI TSVI',
      inputs: `${lvotArea.toFixed(2)} cm² × ${lvotVti.toFixed(1)} cm${beatNote(lvotVtiAgg)}`,
      qualityNote: arFlowNote,
    });
    // ASE/EACVI 2017 uses SVi for the flow step of AS grading. Exclude dynamic obstruction.
    if (!obstructed) {
      const sv = lvotArea * lvotVti;
      const bsa = bsaM2 !== null && bsaM2 > 0 ? bsaM2 : null;
      if (bsa)
        rows.push({
          id: 'sv-index',
          label: arPresent ? 'Índice de volumen sistólico anterógrado del TSVI' : 'Índice de volumen sistólico',
          num: sv / bsa,
          value: `${(sv / bsa).toFixed(0)} mL/m²`,
          formula: 'VS Doppler / SC (flujo bajo < 35 mL/m²)',
          inputs: `${sv.toFixed(0)} mL / ${bsa.toFixed(2)} m²`,
          qualityNote: arFlowNote,
        });
      // Only output depends on cycle length. An isolated VTI still measures stroke volume.
      const rr = lvotVtiAgg?.beats.flatMap(m => m.rrS && m.rrS > 0 && Number.isFinite(m.rrS) ? [m.rrS] : []) ?? [];
      if (rr.length) {
        const hr = (60 * rr.length) / rr.reduce((a, b) => a + b, 0);
        const co = cardiacOutput(sv, hr);
        rows.push({
          id: 'cardiac-output',
          label: arPresent ? 'Gasto anterógrado del TSVI' : 'Gasto cardíaco',
          value: `${co.toFixed(1)} L/min`,
          formula: 'VS Doppler × FC',
          inputs: `VS ${sv.toFixed(0)} mL × FC ${hr.toFixed(0)} lpm${bsa ? ` · IC ${(co / bsa).toFixed(1)} L/min/m²` : ''}`,
          qualityNote: arFlowNote,
        });
      }
    }
  }
  const avVtiAgg = agg('av-vti');
  const avVti = avVtiAgg?.value ?? null;
  if (!obstructed && lvotVti !== null && avVti !== null && avVti > 0) {
    if (lvotArea !== null) {
      rows.push({
        id: 'ava-continuity',
        label: 'AVA por continuidad',
        value: `${((lvotArea * lvotVti) / avVti).toFixed(2)} cm²`,
        num: (lvotArea * lvotVti) / avVti,
        formula: 'Área TSVI × VTI TSVI / VTI VAo',
        inputs: `${lvotArea.toFixed(2)} cm² × ${lvotVti.toFixed(1)} cm${beatNote(lvotVtiAgg)} / ${avVti.toFixed(1)} cm${beatNote(avVtiAgg)}`,
      });
    }
    const vRatio = lvotVti / avVti;
    rows.push({
      id: 'velocity-ratio',
      label: 'Índice de velocidades (VTI)',
      value: vRatio.toFixed(2),
      num: vRatio,
      formula: 'VTI TSVI / VTI VAo',
      inputs: `${lvotVti.toFixed(1)}${beatNote(lvotVtiAgg)} / ${avVti.toFixed(1)}${beatNote(avVtiAgg)}`,
    });
  }
  if (lvotPeak) {
    const survey = lvotPeak.lvotSurvey;
    const location =
      showViewFeedback && lvotPeak.sourceViewId ? ' · ' + lvotPeak.sourceViewId.toUpperCase() : '';
    const windows = survey && showViewFeedback ? describeLvotWindows(survey) : '';
    const pw = survey && showViewFeedback ? ' · PW ' + describeLvotPw(survey.pw) : '';
    const gradient = simplifiedBernoulli(lvotPeak.value);
    const peak = lvotPeak.derived?.peakEjectionFraction;
    rows.push({
      id: 'lvot-dynamic-gradient',
      label: 'Gradiente pico dinámico del TSVI',
      value: gradient.toFixed(0) + ' mmHg',
      num: gradient,
      qualityNote: showViewFeedback && gradient >= 30 ? 'Obstrucción dinámica del TSVI. La continuidad aórtica y el índice de velocidades no son fiables.' : undefined,
      formula: '4 × Vmáx TSVI²',
      inputs:
        'Vmáx TSVI ' +
        lvotPeak.value.toFixed(2) +
        ' m/s' +
        location +
        (peak === undefined ? ' · pico manual' : ` · pico al ${(100 * peak).toFixed(0)} % de la eyección`) +
        pw +
        (windows ? ' · Comparación ' + windows : ''),
    });
  }
  const avVmaxAgg = agg('av-vmax');
  const avVmax = avVmaxAgg?.value ?? null;
  if (avVmax !== null)
    rows.push({
      id: 'av-peak-gradient',
      label: 'Gradiente pico aórtico',
      value: `${(4 * avVmax * avVmax).toFixed(0)} mmHg`,
      formula: '4·Vmax²',
      inputs: `Vmax ${avVmax.toFixed(2)} m/s${beatNote(avVmaxAgg)}`,
    });
  const avMg = measuredAorticMeanGradient(ms);
  if (avMg)
    rows.push({
      id: 'av-mean-gradient',
      label: 'Gradiente medio aórtico',
      value: `${avMg.value.toFixed(0)} mmHg`,
      num: avMg.value,
      formula: 'Integral de 4v² / tiempo de eyección',
      inputs: [showViewFeedback ? avMg.latest.sourceViewId?.toUpperCase() : '',
        avMg.beatCount + (avMg.beatCount === 1 ? ' latido' : ' latidos')].filter(Boolean).join(' · '),
    });
  const mrVmaxAgg = agg('mr-vmax');
  const mrVmax = mrVmaxAgg?.value ?? null;
  if (mrVmax !== null)
    rows.push({
      id: 'mr-peak-gradient',
      label: 'Gradiente pico IM (VI–AI)',
      value: `${(4 * mrVmax * mrVmax).toFixed(0)} mmHg`,
      formula: '4·Vmax²',
      inputs: `Vmax IM ${mrVmax.toFixed(2)} m/s${beatNote(mrVmaxAgg)}`,
    });
  // Average the instantaneous flows, not radii or colour scales from different beats.
  for (const target of PISA_TARGETS) {
    const radius = agg(`${target}-pisa-radius`);
    if (!radius) continue;
    const peak = target === 'mr' ? mrVmaxAgg : agg(`${target}-vmax`);
    if (!peak || !Number.isFinite(peak.value) || peak.value <= 0 ||
        !peak.beats.every(m => m.modality === 'cw') ||
        !radius.beats.every(m => m.modality === 'color' && sameAcquisitionStudy(m.acquisition, peak.latest.acquisition))) continue;

    const shells = radius.beats.map(m => ({
      radius: m.value,
      va: m.derived?.aliasingVelocityMps ?? (m.acquisition?.color
        ? colorPisaAliasingVelocityMps(m.acquisition.color, target, pisaDirection(target, m.sourceViewId))
        : 0.4),
      assumed: m.derived?.aliasingVelocityMps === undefined && !m.acquisition?.color,
    }));
    if (!shells.length || shells.some(s => !Number.isFinite(s.radius) || s.radius <= 0 || !Number.isFinite(s.va) || s.va <= 0)) continue;
    const flow = shells.reduce((sum, s) => sum + pisaFlowRateMlps(s.radius, s.va), 0) / shells.length;
    const { label } = PISA[target];
    const limits = target === 'mr' ? null : PISA_SEVERE[target];
    // Squaring a radius obtained via sqrt can undershoot an inclusive limit by a few ULPs.
    const atLimit = (x: number, limit?: number) =>
      limit && Math.abs(x - limit) <= 4 * Number.EPSILON * limit ? limit : x;
    const eroa = atLimit(flow / (100 * peak.value), limits?.eroaCm2);
    const note = target === 'mr'
      ? 'PISA supone una hemiesfera sobre un plano de 180°. En IM no holosistólica, una ORE instantánea puede sesgar el volumen. Contrastar con el método volumétrico.'
      : 'PISA supone una semiesfera. Integrar con los demás hallazgos.';
    const quality = (severe: boolean) => severe && showViewFeedback
      ? `Criterio cuantitativo de ${label} severa. ${note}` : note;
    const inputs = shells.map(s => `r ${s.radius.toFixed(2)} cm, v_a ${s.va.toFixed(2)} m/s${s.assumed ? ' (escala histórica asumida)' : ''}`);
    rows.push({
      id: `${target}-eroa-pisa`,
      label: `ORE de la ${label} (PISA)`,
      value: `${eroa.toFixed(2)} cm²`,
      num: eroa, qualityNote: quality(!!limits && eroa >= limits.eroaCm2),
      formula: shells.length === 1 ? `2π·r²·v_a / Vmax ${label}` : `Promedio de 2π·r²·v_a por latido / Vmax ${label}`,
      inputs: inputs.join(' · ') + ` · Vmax ${peak.value.toFixed(2)} m/s${beatNote(peak)}`,
    });

    // Only an actual regurgitant CW trace can supply VTI. Forward VTI, peak and model truth cannot.
    const vti = agg(`${target}-vti`);
    if (!vti || !vti.beats.every(m => m.kind === 'vti' && m.modality === 'cw' && m.units === 'cm' &&
      Number.isFinite(m.value) && m.value > 0 && sameAcquisitionStudy(m.acquisition, peak.latest.acquisition))) continue;
    const volume = atLimit(eroa * vti.value, limits?.rvolMl);
    rows.push({
      id: `${target}-rvol-pisa`,
      label: `Volumen regurgitante ${label} (PISA)`,
      value: `${volume.toFixed(0)} mL`,
      formula: `ORE × VTI ${label}`, num: volume, qualityNote: quality(!!limits && volume >= limits.rvolMl),
      inputs: `ORE ${eroa.toFixed(2)} cm² × VTI ${vti.value.toFixed(0)} cm${beatNote(vti)}`,
    });
  }
  // Volumetric MR needs a valid pair and reliable forward flow, without concomitant AR.
  const totalSv = lv.biplane ? lv.biplane.edvMl - lv.biplane.esvMl : lv.single ? lv.single.ed.value - lv.single.es.value : null;
  const forwardSv = lvotArea !== null && lvotVti !== null ? lvotArea * lvotVti : null;
  if (totalSv !== null && forwardSv !== null && totalSv > forwardSv && assessed('mr-') && !arPresent && !obstructed) {
    const rvol = totalSv - forwardSv;
    const rf = (100 * rvol) / totalSv;
    rows.push(
      { id: 'mr-rvol-volumetric', label: 'Volumen regurgitante IM (volumétrico)', value: `${rvol.toFixed(0)} mL`,
        num: rvol, formula: 'VS Simpson − VS Doppler',
        inputs: `VS Simpson ${totalSv.toFixed(0)} mL − VS Doppler ${forwardSv.toFixed(0)} mL` },
      { id: 'mr-rf', label: 'Fracción regurgitante IM', value: `${rf.toFixed(0)} %`, num: rf,
        formula: 'VR / VS Simpson', inputs: `VR ${rvol.toFixed(0)} mL / VS Simpson ${totalSv.toFixed(0)} mL` },
    );
  }
  const mitral = measuredMitralGradient(ms);
  if (mitral) {
    const seconds = mitral.beats.reduce((sum, m) => sum + m.rrS!, 0);
    const rate = Math.round(60 * mitral.beatCount / seconds);
    const rhythm = mitral.latest.mitralCwRhythm === 'atrial-fibrillation' ? 'FA' : 'sinusal';
    rows.push({id: 'mitral-mean-gradient', label: 'Gradiente medio transmitral (CW)',
      value: mitral.value.toFixed(1) + ' mmHg', num: mitral.value, formula: 'Integral de 4v² / tiempo de llenado',
      inputs: [rate + ' lpm', showViewFeedback ? rhythm : '', showViewFeedback ? mitral.latest.sourceViewId?.toUpperCase() : '',
        mitral.beatCount + (mitral.beatCount === 1 ? ' latido' : ' latidos')].filter(Boolean).join(' · ')});
  }
  const mitralPhtAgg = agg('mitral-pht');
  const mitralPht = mitralPhtAgg?.value ?? null;
  // E/e′ does not estimate filling pressure across a stenotic mitral valve (ASE 2016/2025), the case text says so too.
  // Keep anatomical planimetry separate from PHT and continuity (effective areas).
  const mva = mitralPhtArea(mitralPht);
  const mitralStenosis = restrictedMitralInflow(agg('mva-planimetry')?.value, mva, mitral?.value);
  if (mva !== undefined && mitralPht !== null) {
    rows.push({
      id: 'mva-pht',
      label: 'Área valvular mitral (PHT)',
      value: `${mva.toFixed(2)} cm²`,
      num: mva,
      formula: '220 / PHT',
      inputs: `PHT ${mitralPht.toFixed(0)} ms${beatNote(mitralPhtAgg)}`,
    });
  }
  const pvSAgg = agg('pv-s'),
    pvDAgg = agg('pv-d');
  const pvS = pvSAgg?.value ?? null,
    pvD = pvDAgg?.value ?? null;
  // New S values carry physiological polarity. For unsigned archived captures,
  // compare S against D only within one acquisition (same display inversion).
  const wave = (id: string) =>
    studyMs.findLast((x) => x.measurementId === id && !hasInvalidTechnique(x) && x.captureStrip && x.geometry[0]);
  const displaySign = (m: Measurement) => {
    const strip = m.captureStrip!;
    return Math.sign(strip.topValue + ((m.geometry[0]!.y - strip.y) / strip.height) * (strip.bottomValue - strip.topValue));
  };
  const pvSWave = wave('pv-s'),
    pvDWave = wave('pv-d');
  const sReversed = (pvS !== null && pvS < 0) || (
    pvSWave !== undefined && pvDWave !== undefined &&
    pvSWave.captureStrip!.acquisitionId !== undefined &&
    pvSWave.captureStrip!.acquisitionId === pvDWave.captureStrip!.acquisitionId &&
    displaySign(pvSWave) * displaySign(pvDWave) < 0);
  if (pvS !== null && pvD !== null && pvD > 0)
    rows.push({
      id: 'pv-sd-ratio',
      label: 'Relación S/D venosa pulmonar',
      value: sReversed ? 'S invertida' : (pvS / pvD).toFixed(2),
      formula: 'S / D',
      inputs: `S ${pvS.toFixed(2)} m/s${beatNote(pvSAgg)}, D ${pvD.toFixed(2)} m/s${beatNote(pvDAgg)}`,
    });
  hepaticFlowRows(studyMs, rows, showViewFeedback);
  const arDuration = agg('pv-ar-duration'), aDuration = agg('mv-a-duration');
  if (arDuration && aDuration && [arDuration, aDuration].every(a =>
      a.beats.every(b => b.kind === 'time' && b.modality === 'pw' && b.units === 'ms' && b.value > 0 && Number.isFinite(b.value))) &&
      context?.rhythm !== 'atrial-fibrillation' && context?.rhythm !== 'sinus-tachycardia') {
    // Subtracting two sweep time differences can put an exact 30 ms just over
    // the threshold. Discard sub-nanosecond floating point noise only.
    const delta = Math.round((arDuration.value - aDuration.value) * 1e6) / 1e6;
    rows.push({
      id: 'pv-ar-minus-a', label: 'Duración de Ar pulmonar − A mitral',
      value: delta.toFixed(0) + ' ms', num: delta, formula: 'Duración Ar − duración A',
      inputs: `Ar ${arDuration.value.toFixed(0)} ms${beatNote(arDuration)}, A ${aDuration.value.toFixed(0)} ms${beatNote(aDuration)}`,
      qualityNote: showViewFeedback && delta > 30
        ? 'Ar − A > 30 ms sugiere presión telediastólica elevada del VI.' : undefined,
    });
  }
  const eAgg = agg('mitral-e'),
    aAgg = agg('mitral-a');
  const e = eAgg?.value ?? null,
    a = aAgg?.value ?? null;
  if (e !== null && a !== null && a > 0)
    rows.push({
      id: 'e-a',
      label: 'Relación E/A',
      value: (e / a).toFixed(2),
      formula: 'E / A',
      inputs: `E ${e.toFixed(2)} m/s${beatNote(eAgg)}, A ${a.toFixed(2)} m/s${beatNote(aAgg)}`,
    });
  // the inspiratory fall of E the tamponade case asks for (> 25-30 %, ASE 2013 pericardial): 35 % there, 16 % normal
  if (eAgg?.respiratoryVariationPct !== undefined)
    rows.push({
      id: 'mitral-e-variation',
      label: 'Variación respiratoria E mitral',
      value: `${eAgg.respiratoryVariationPct.toFixed(0)} %`,
      num: eAgg.respiratoryVariationPct,
      formula: '(E esp − E insp) / E esp',
      inputs: `E ${eAgg.max.toFixed(2)} → ${eAgg.min.toFixed(2)} m/s (${eAgg.beatCount} lat.)`,
    });
  // tricuspid E inspiratory rise (> 60 % supports tamponade, ASE pericardial / TTE 2019): 68 % there, 20 % normal
  const trEAgg = agg('tricuspid-e');
  if (trEAgg?.respiratoryVariationPct !== undefined)
    rows.push({
      id: 'tricuspid-e-variation',
      label: 'Variación respiratoria E tricuspídea',
      value: `${trEAgg.respiratoryVariationPct.toFixed(0)} %`,
      num: trEAgg.respiratoryVariationPct,
      formula: '(E insp − E esp) / E esp',
      inputs: `E ${trEAgg.min.toFixed(2)} → ${trEAgg.max.toFixed(2)} m/s (${trEAgg.beatCount} lat.)`,
    });
  const esAgg = agg('e-prime-septal'),
    elAgg = agg('e-prime-lateral');
  const es = esAgg?.value ?? null,
    el = elAgg?.value ?? null;
  const ratio = mitralAnnularRatio(e, es, el, mitralStenosis);
  if (e !== null && ratio) {
    const ep = ratio.prime;
    const epNote =
      esAgg?.isAveraged || elAgg?.isAveraged
        ? ` (prom. ${Math.max(esAgg?.beatCount ?? 0, elAgg?.beatCount ?? 0)} lat.)`
        : '';
    rows.push({
      id: 'e-eprime',
      label: `E/e′ ${ratio.site}`,
      value: ratio.value.toFixed(1),
      // the model's E/e′ is the average: a septal or lateral ratio has none to compare with
      ...(ratio.site === 'promedio' ? { num: ratio.value } : {}),
      formula: 'E / e′',
      inputs: `E ${(e * 100).toFixed(0)} cm/s${beatNote(eAgg)}, e′ ${ep.toFixed(1)} cm/s${epNote}`,
    });
  }
  // E/Vp ≥ 2.5 reads a raised filling pressure (Garcia 1997, Nagueh 2009): a report row only, no input to the
  // impression or the LAP algorithm (ASE 2025 drops Vp). As E/e′, not across a stenotic mitral valve. The model's Vp is
  // 6·e′ septal, so its E/Vp is E/e′ septal over 6: 1.2 normal, 4.0 HFrEF.
  const vpAgg = agg('cmm-vp');
  const vp = vpAgg?.value ?? null;
  if (e !== null && vp !== null && vp > 0 && !mitralStenosis)
    rows.push({
      id: 'e-vp',
      label: 'E/Vp', num: (e * 100) / vp,
      value: ((e * 100) / vp).toFixed(1),
      formula: 'E / Vp',
      inputs: `E ${(e * 100).toFixed(0)} cm/s${beatNote(eAgg)}, Vp ${vp.toFixed(0)} cm/s${beatNote(vpAgg)}`,
    });
  const ivcExp = latestValid(ms, 'ivc-diameter')?.value ?? null;
  const ivcInsp = latestValid(ms, 'ivc-diameter-inspiration')?.value ?? null;
  // An isolated expiration warrants a provisional RAP only. Never feed the default into RVSP or LAP.
  const pairedRap = measuredRightAtrialPressure(ms);
  const isolatedExp = ivcExp !== null && Number.isFinite(ivcExp) && ivcExp > 0 &&
    !studyMs.some(m => m.measurementId === 'ivc-diameter-inspiration');
  const rap = pairedRap ?? (isolatedExp ? rightAtrialPressure(ivcExp, null) : null);
  if (rap && ivcExp !== null && ivcExp > 0) {
    const collapsePct = ivcInsp !== null ? Math.max(0, (1 - ivcInsp / ivcExp) * 100) : null;
    rows.push({
      id: 'rap-ivc',
      label: 'PAD estimada (VCI)',
      value: `${rap.rapMmHg} mmHg${collapsePct !== null ? ` · colapso ${collapsePct.toFixed(0)} %` : ''}`,
      formula: isolatedExp ? 'PAD intermedia provisional' :
        'ASE 2025 · VCI ≤ 2,1 cm y colapso ≥ 50 % con sniff o ≥ 20 % en respiración tranquila → 3 mmHg. Ambos anormales → 15. Discordancia → 8.',
      qualityNote: isolatedExp ? 'Falta la captura inspiratoria. Completar el par antes de estimar la PSVD.' : undefined,
      inputs: rap.basis,
    });
  }
  const trAgg = agg('tr-vmax');
  const tr = trAgg?.value ?? null;
  if (tr !== null && pairedRap && rap && measuredRightAtrialPressure(ms, trAgg?.latest.acquisition)) {
    const window = trAgg?.latest.trComparison?.window;
    const rvsp = rvspFromTr(tr, rap.rapMmHg);
    rows.push({
      id: 'rvsp',
      label: `PSVD estimada (PAD ${rap.rapMmHg} mmHg)`,
      value: `${rvsp.toFixed(0)} mmHg`,
      num: rvsp,
      formula: '4·Vmax IT² + PAD',
      inputs: `Vmax IT ${tr.toFixed(2)} m/s${showViewFeedback && window ? ' · ' + (window === 'apical' ? 'apical' : 'paraesternal') : ''}${beatNote(trAgg)}, PAD ${rap.rapMmHg} mmHg (${rap.basis})`,
    });
  }
  if (showViewFeedback && context && e !== null && mitralAnnularRatio(e, es, el)) {
    const num = (id: string) => rows.find(row => row.id === id)?.num;
    const ea = a !== null && a > 0 ? e / a : null;
    const af = context.rhythm === 'atrial-fibrillation';
    const significantMr = sReversed || (num('mr-rf') ?? 0) >= 30 || (num('mr-eroa-pisa') ?? 0) >= 0.2 ||
      (v('mr-vena-contracta') ?? 0) >= 0.5;
    const ef = lv.biplane?.efPct ?? lv.single?.efPct;
    const mi = num('lv-mass-index');
    const disease = (ef !== undefined && ef < 50) ||
      (mi !== undefined && rangeFlag('lv-mass-index', context.sex, mi) === 'high');
    const lavi = num('la-volume-index');
    const dt = v('mitral-dt');
    const pv = !sReversed && pvS !== null && pvD !== null && pvD > 0 ? pvS / pvD : null;
    const ivrt = v('ivrt');
    const pasp = num('rvsp');
    const d = assessDiastolic({
      ageYears: context.ageYears, rhythm: context.rhythm, bmiKgM2: context.bmiKgM2,
      eMps: e, eOverA: ea, septalEPrimeCmps: es, lateralEPrimeCmps: el,
      laSizeReliable: !significantMr && !af, laviMlM2: lavi, trMps: tr, paspMmHg: pasp,
      decelerationTimeMs: dt, pulmonaryVeinSd: significantMr ? null : pv, ivrtMs: ivrt,
      myocardialDisease: disease, ...context.exclusions,
      mitralStenosis: mitralStenosis || context.exclusions.mitralStenosis,
    });
    const pressure = { normal: 'normal', elevated: 'elevada', indeterminate: 'indeterminada', 'not-assessed': 'no valorada' };
    // Figure 2 screens without TR. Figure 8 can settle LAP with three positive criteria.
    const incomplete = af
      ? d.fillingPressure === 'indeterminate' && (!(es && es > 0) || !dt || (!tr && !pasp))
      : !d.dysfunctionPresent && (!ea || (!significantMr && !lavi));
    const details = [
      ratio && `${ratio.label} ${ratio.value.toFixed(1)}`,
      !af && ea && `E/A ${ea.toFixed(2)}`,
      pasp ? `PSAP ${pasp.toFixed(0)} mmHg` : tr && `IT ${tr.toFixed(2)} m/s`,
      !af && !significantMr && lavi && `IVAI ${lavi.toFixed(1)} mL/m²`,
      !significantMr && pv !== null && `S/D ${pv.toFixed(2)}`,
      af && dt && `TD ${dt.toFixed(0)} ms`, !af && ivrt && `TRIV ${ivrt.toFixed(0)} ms`,
    ].filter(Boolean).join(' · ');
    const diagnosis = af ? '' : d.dysfunctionPresent
      ? `Disfunción diastólica${d.grade ? ' grado ' + d.grade : ''} · ` : 'Sin criterios de disfunción · ';
    rows.push({
      id: 'diastolic-assessment', label: 'Diástole y presión auricular izquierda',
      fillingPressure: incomplete ? 'not-assessed' : d.fillingPressure,
      value: d.exclusion ? 'Algoritmo no aplicable' : incomplete ? 'Mediciones incompletas' :
        `${diagnosis}PAI ${pressure[d.fillingPressure]}`,
      formula: af ? 'ASE 2025 · FA (fig. 8)' : 'ASE 2025 · Ritmo sinusal (figs. 2 y 3)',
      inputs: d.exclusion ?? details,
      qualityNote: d.exclusion ? `Exclusión por ${d.exclusion}.` :
        af ? 'Promediar ciclos representativos de FA.' : undefined,
    });
  }
  // RV/LV basal ratio > 1.0 (ESC/ERS 2022, ASE 2025): both diameters from A4C in one study. The RV-focused view cuts
  // the LV short (MS read 1.02 there) and a PLAX DTDVI is another geometry (tamponade 0.71 against 0.80 in A4C)
  // only valid calipers: an LV caliper on the end-systolic frame read normal 1.08, MS 1.20 and HOCM 1.06, all «alto»
  const a4cBasal = (id: string) =>
    aggregateValidProtocolMeasurement(studyMs.filter((m) => m.sourceViewId === 'a4c'), id);
  const rvBasalAgg = a4cBasal('rv-basal'),
    lvBasalAgg = a4cBasal('lv-basal-a4c');
  if (rvBasalAgg && lvBasalAgg && lvBasalAgg.value > 0 &&
      sameAcquisitionStudy(rvBasalAgg.latest.acquisition, lvBasalAgg.latest.acquisition)) {
    const ratio = rvBasalAgg.value / lvBasalAgg.value;
    rows.push({
      id: 'rv-lv-basal-ratio',
      label: 'Relación VD/VI basal',
      value: ratio.toFixed(2),
      num: ratio,
      formula: 'VD basal / VI basal (A4C)',
      inputs: `VD ${rvBasalAgg.value.toFixed(2)} cm${beatNote(rvBasalAgg)}, VI ${lvBasalAgg.value.toFixed(2)} cm${beatNote(lvBasalAgg)}`,
    });
  }
  // Native traces and legacy contours contribute their measured areas only.
  const rv = rvAreaStudy(ms).pair;
  if (rv) {
    for (const m of [rv.ed, rv.es]) {
      rows.push({
        id: m.measurementId!, label: m.label, value: `${m.value.toFixed(1)} cm²`, num: m.value,
        formula: 'Planimetría del VD', inputs: m === rv.ed ? 'Telediástole' : 'Telesístole',
      });
    }
    const fac = fractionalAreaChange(rv.ed.value, rv.es.value);
    rows.push({
      id: 'rv-fac', label: 'Cambio de área fraccional del VD (FAC)',
      value: `${fac.toFixed(0)} %`, num: fac,
      formula: '(ATD − ATS) / ATD × 100 (normal > 35 %)',
      inputs: `ATD ${rv.ed.value.toFixed(1)} cm², ATS ${rv.es.value.toFixed(1)} cm²`,
    });
  }
  // Surface explicit multi-beat ASE average rows whenever >= 2 distinct beats were measured for any protocol ID
  for (const mb of multiBeatAverages(ms)) {
    const expiratory = mb.respiratoryVariationPct !== undefined;
    rows.push({
      id: `avg-${mb.measurementId}`,
      label: `${mb.label} (${expiratory ? 'espiración,' : 'prom.'} ${mb.beatCount} lat.)`,
      value: `${formatAggregateValue(mb.kind, mb.units, mb.value)} ${mb.units}`,
      formula: expiratory
        ? `${mb.measurementId === 'tricuspid-e' ? 'Mínimo' : 'Máximo'} de ${mb.beatCount} latidos en respiración libre`
        : `Promedio ASE (${mb.beatCount} latidos)`,
      inputs: `rango ${formatAggregateValue(mb.kind, mb.units, mb.min)}–${formatAggregateValue(mb.kind, mb.units, mb.max)} ${mb.units}`,
    });
  }
  return rows;
}

/** ASE 2025, Figure 3. A quiet respiratory pair has its own variation threshold. */
export function rightAtrialPressure(
  expiratoryCm: number | null,
  inspiratoryCm: number | null,
  maneuver: 'sniff' | 'quiet' | 'unknown' = 'sniff',
): { rapMmHg: number; basis: string } {
  const r = RIGHT_HEART_RULES.rapFromIvc.value;
  if (expiratoryCm === null || !Number.isFinite(expiratoryCm) || expiratoryCm <= 0)
    return { rapMmHg: r.intermediate.rapMmHg, basis: 'Sin VCI medida, valor intermedio' };
  if (inspiratoryCm === null || !Number.isFinite(inspiratoryCm))
    return { rapMmHg: r.intermediate.rapMmHg, basis: `VCI ${expiratoryCm.toFixed(1)} cm sin colapso medido, valor intermedio` };
  const quiet = maneuver === 'quiet';
  const threshold = quiet ? r.normal.quietCollapsePct : r.normal.collapsePct;
  const label = quiet ? 'respiración tranquila' : maneuver === 'sniff' ? 'sniff' : 'maniobra sin registrar, se asume sniff';
  // Compare diameters before division so e.g. 1.6 / 2.0 meets the exact 20% threshold.
  const collapses = inspiratoryCm <= expiratoryCm * (1 - threshold / 100);
  const small = expiratoryCm <= r.normal.ivcMaxCm;
  const collapsePct = Math.max(0, (1 - inspiratoryCm / expiratoryCm) * 100);
  return {
    rapMmHg: small && collapses ? r.normal.rapMmHg :
      !small && !collapses ? r.high.rapMmHg : r.intermediate.rapMmHg,
    basis: `VCI ${expiratoryCm.toFixed(2)} cm, colapso ${collapsePct.toFixed(0)} % (${label}, umbral ${threshold} %)`,
  };
}

/** Educational impression lines for the modelled pathologies (thresholds: ASE/EACVI, see docs/REFERENCES.md). */
export function pathologyImpressions(t: StructuredEchoTruth): string[] {
  const out: string[] = [];
  if (t.lv.efPct < 41)
    out.push(
      `Disfunción sistólica ${t.lv.efPct < 30 ? 'severa' : 'moderada'} del VI (FEVI ${t.lv.efPct.toFixed(0)} %).`,
    );
  if (t.wallMotion.abnormalSegments.length) out.push(`${t.wallMotion.description}.`);
  const mr = t.regurgitation.mr;
  if (mr) {
    // graded on the EROA, regurgitant volume and fraction the line cites (valveGrading.ts, ASE 2017). It cites neither a
    // vena contracta nor a PISA radius: both are the EROA restated (as a width, and at a 40 cm/s aliasing velocity for
    // the jet's own peak), and the radius of a mild orifice (0.47–0.62 cm in the AF, artifact and HCM cases) sits in the
    // guideline's intermediate band, so the line read «leve (… radio PISA@40 0.62 cm)» against its own grade, as it had
    // with «VC 0.44 cm»
    const grade = { none: 'trivial', mild: 'leve', moderate: 'moderada', severe: 'severa' }[
      gradeMitralRegurgitation(mr)
    ];
    out.push(
      `Insuficiencia mitral ${grade} (ORE ${mr.eroaCm2.toFixed(2)} cm², volumen regurgitante ${mr.regurgitantVolumeMl.toFixed(0)} mL, fracción ${mr.regurgitantFractionPct.toFixed(0)} %)${Math.abs(mr.jetDirectionDeg) > 15 ? ', chorro excéntrico' : ''}.`,
    );
  }
  const ar = t.regurgitation.ar;
  if (ar) {
    // the grade the impression expects (two of three, valveGrading.ts), not the EROA alone
    const grade = { mild: 'leve', moderate: 'moderada', severe: 'severa' }[gradeAorticRegurgitation(ar)];
    out.push(
      `Insuficiencia aórtica ${grade} (ORE ${ar.eroaCm2.toFixed(2)} cm², PHT ${ar.phtMs.toFixed(0)} ms, volumen regurgitante ${ar.regurgitantVolumeMl.toFixed(0)} mL).`,
    );
  }
  if (t.mitral.effectiveAreaCm2 <= 1.5 && t.mitral.decelerationTimeMs >= 350) {
    const phtMs = t.mitral.decelerationTimeMs * 0.29;
    const grade = t.mitral.effectiveAreaCm2 <= 1.0 ? 'muy severa' : 'severa';
    const ePeakMps = t.mitral.ePeakEndExpiratoryMps ?? t.mitral.ePeakMps;
    out.push(
      `Estenosis mitral ${grade} (AVM ${t.mitral.effectiveAreaCm2.toFixed(2)} cm², PHT ${phtMs.toFixed(0)} ms, onda E ${ePeakMps.toFixed(2)} m/s).`,
    );
  }
  if (t.lvot.peakGradientMmHg >= 30)
    out.push(
      `Obstrucción ${t.lvot.dynamicObstruction ? 'dinámica' : 'fija'} del TSVI con gradiente pico ${t.lvot.peakGradientMmHg.toFixed(0)} mmHg${t.lvot.peakGradientMmHg >= 50 ? ' (significativa)' : ''}.`,
    );
  if (t.lv.ivsdCm >= 1.5 && t.lv.ivsdCm / Math.max(0.5, t.lv.lvpwdCm) >= 1.3)
    out.push(
      `Hipertrofia septal asimétrica (SIV ${t.lv.ivsdCm.toFixed(1)} cm, SIV/PP ${(t.lv.ivsdCm / t.lv.lvpwdCm).toFixed(1)}).`,
    );
  if (t.rightHeart.rvspMmHg !== null && t.rightHeart.rvspMmHg > 34)
    out.push(`Presión sistólica del VD estimada ${t.rightHeart.rvspMmHg.toFixed(0)} mmHg.`);
  if (modelPulmonaryAssessment(t).suggestive)
    out.push(
      'Hallazgos ecográficos sugestivos de hipertensión pulmonar; la confirmación es hemodinámica invasiva.',
    );
  if (t.rv.basalDiameterCm >= 4.1)
    out.push(
      `Ventrículo derecho dilatado (diámetro basal ${t.rv.basalDiameterCm.toFixed(1)} cm)${t.rv.septalFlattening > 0.3 ? ' con septo aplanado (sobrecarga de presión)' : ''}${t.rightHeart.tapseCm <= 1.7 ? `; TAPSE reducido (${t.rightHeart.tapseCm.toFixed(1)} cm)` : ''}.`,
    );
  if (t.pericardium.effusionCm > 0) {
    const size =
      t.pericardium.effusionCm >= 2
        ? 'severo'
        : t.pericardium.effusionCm >= 1
          ? 'moderado'
          : 'leve';
    out.push(
      `Derrame pericárdico ${size} (${t.pericardium.effusionCm.toFixed(1)} cm)${t.pericardium.tamponade > 0.3 ? ' con signos de taponamiento (colapso del VD y de la AD, corazón oscilante)' : ''}.`,
    );
  }
  if (t.rhythm === 'atrial-fibrillation')
    out.push(
      'Fibrilación auricular: sin onda A; integrar E, E/e′ septal, IT/PASP y desaceleración, promediando ciclos representativos; el tamaño de la AI no basta para estimar presión.',
    );
  const diastolic = modelDiastolicAssessment(t);
  if (diastolic.dysfunctionPresent)
    out.push('Criterios del modelo compatibles con disfunción diastólica.');
  // a normal study stays silent: the pressure is named when it is abnormal or uncertain, or normal with dysfunction
  const fp = diastolic.fillingPressure;
  if (
    fp === 'elevated' ||
    fp === 'indeterminate' ||
    (fp === 'normal' && diastolic.dysfunctionPresent)
  ) {
    const label = { elevated: 'elevada', normal: 'normal', indeterminate: 'indeterminada' }[fp];
    const algorithm = t.rhythm === 'atrial-fibrillation' ? 'de FA' : 'de ritmo sinusal';
    out.push(
      `Presión de llenado izquierda ${label} según el algoritmo ${algorithm} (ASE 2025), sobre valores nominales del modelo.`,
    );
  }
  if (t.la.volumeIndexMlM2 > 34)
    out.push(`Aurícula izquierda dilatada (${t.la.volumeIndexMlM2.toFixed(0)} mL/m²).`);
  return out;
}
