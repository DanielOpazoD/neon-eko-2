import { restrictedMitralInflow } from '@/clinical/guidelines/diastolicAssessment';
import { describeLvotPw, describeLvotWindows } from '@/simulator/measurements/lvotSurvey';
import { sameAcquisitionStudy, sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { trAcquisitionView } from '@/simulator/windows/viewLabels';
import { modelDiastolicAssessment, modelPulmonaryAssessment } from './modelInterpretation';
import { NORMAL_RANGES, rangeFlag, rangeText } from '@/clinical/guidelines/normalRanges';
import { gradeAorticRegurgitation, gradeMitralRegurgitation } from '@/clinical/guidelines/valveGrading';
import type { Measurement } from '@/simulator/measurements/types';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { RIGHT_HEART_RULES } from '@/clinical/reference-values';
import { rvVolumeStudy } from './rvVolumeStudy';
import { LVOT_PW_BEFORE_SAM } from './technique';
import { biplaneVolume, lvAxisNote, lvSimpsonStudy } from './simpsonStudy';
export { biplaneVolume } from './simpsonStudy';
import {
  aggregateProtocolMeasurement,
  aggregateValidProtocolMeasurement,
  currentStudy,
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
  /** Exact numeric value on ranged/compared derived rows; omitted on single-site septal/lateral E/e′. */
  num?: number;
}

export interface EducationalReport {
  rows: ReportRow[];
  derived: DerivedRow[];
}

export function buildEducationalReport(
  measurements: Measurement[],
  truth: StructuredEchoTruth | null,
  hideTruth: boolean,
): EducationalReport {
  const sex = truth?.sex ?? null;
  const rows: ReportRow[] = measurements.map((m) => {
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
  const derived = deriveCalculations(measurements, truth?.bsaM2 ?? null, !hideTruth);
  return { rows, derived };
}

/** Average validated mitral tracings within the most recently used window. */
export function measuredMitralGradient(ms: Measurement[]) {
  const verified = currentStudy(ms).filter(m => m.measurementId === 'mitral-vti' && m.modality === 'cw' &&
    m.mitralCwRhythm && m.rrS && Number.isFinite(m.derived?.meanGradientMmHg) &&
    !hasInvalidTechnique(m));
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
  const traced = currentStudy(ms)
    .filter(m => m.measurementId === 'av-vti' && Number.isFinite(m.derived?.meanGradientMmHg) && !hasInvalidTechnique(m))
    .map(m => ({...m, value: m.derived!.meanGradientMmHg!, units: 'mmHg'}));
  return aggregateProtocolMeasurement(traced, 'av-vti');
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
      !Number.isFinite(m.derived?.peakEjectionFraction) ||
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
    (a?.patient &&
      b?.patient &&
      (a.patient.position !== b.patient.position ||
        Math.abs(a.patient.headElevationDeg - b.patient.headElevationDeg) > 1)) ||
    !validRespPair ||
    (freeBreathingPair && insp.value > exp.value + maxInspNoiseCm) ||
    (a?.probe && b?.probe && !sameCineProbePosition(a.probe, b.probe))
  )
    return null;
  return rightAtrialPressure(exp.value, insp.value);
}

/** Upper limit of the normal LA volume index, both sexes (mL/m², ASE/EACVI 2015). */
const LA_VOLUME_INDEX_MAX = NORMAL_RANGES['la-volume-index']!.male.high!;

/**
 * Composite calculations from the user's measurements (spec 26.3): each row states its formula and inputs. The body
 * surface area is a demographic of the patient, like the sex, and indexes the atrial volume.
 */
export function deriveCalculations(
  ms: Measurement[],
  bsaM2: number | null = null,
  showViewFeedback = true,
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
  const lvEdv = lv.edBiplane?.volumeMl ?? v('lv-edv-simpson');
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
      label: 'Grosor parietal relativo (GPR)',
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
  const obstructed = lvotPeak !== null || simplifiedBernoulli(agg('lvot-peak-velocity')?.value ?? 0) >= 30 ||
    lvotVtiAgg?.beats.some((m) => m.technique?.findings.some((f) => f.message === LVOT_PW_BEFORE_SAM));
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
    const arFlowNote = assessed('ar-') ? 'Incluye el volumen regurgitante aórtico.' : undefined;
    rows.push({
      id: 'sv-doppler',
      label: 'Volumen sistólico (Doppler)',
      value: `${(lvotArea * lvotVti).toFixed(0)} mL`,
      num: lvotArea * lvotVti,
      formula: 'Área TSVI × VTI TSVI',
      inputs: `${lvotArea.toFixed(2)} cm² × ${lvotVti.toFixed(1)} cm${beatNote(lvotVtiAgg)}`,
      qualityNote: arFlowNote,
    });
    // SVi is the flow step of the AS grading (< 35 mL/m² low flow, ASE/EACVI 2017), and output the heart rate of the
    // LVOT beats away: their recorded RR reads the case HR within 2 %, the output the model's within 2.5 %. Perfect
    // study: AS 41 mL/m², 5.3 L/min (normal-flow severe AS); HFrEF 20 mL/m², IC 1.8. Not across an obstruction.
    const rr = lvotVtiAgg?.beats.flatMap((m) => (m.rrS && m.rrS > 0 ? [m.rrS] : [])) ?? [];
    if (!obstructed && rr.length) {
      const sv = lvotArea * lvotVti;
      const hr = (60 * rr.length) / rr.reduce((a, b) => a + b, 0);
      const co = cardiacOutput(sv, hr);
      const bsa = bsaM2 !== null && bsaM2 > 0 ? bsaM2 : null;
      if (bsa)
        rows.push({
          id: 'sv-index',
          label: 'Índice de volumen sistólico',
          value: `${(sv / bsa).toFixed(0)} mL/m²`,
          formula: 'VS Doppler / SC (flujo bajo < 35 mL/m²)',
          inputs: `${sv.toFixed(0)} mL / ${bsa.toFixed(2)} m²`,
          qualityNote: arFlowNote,
        });
      rows.push({
        id: 'cardiac-output',
        label: 'Gasto cardíaco',
        value: `${co.toFixed(1)} L/min`,
        formula: 'VS Doppler × FC',
        inputs: `VS ${sv.toFixed(0)} mL × FC ${hr.toFixed(0)} lpm${bsa ? ` · IC ${(co / bsa).toFixed(1)} L/min/m²` : ''}`,
        qualityNote: arFlowNote,
      });
    }
  }
  const avVtiAgg = agg('av-vti');
  const avVti = avVtiAgg?.value ?? null;
  if (lvotVti !== null && avVti !== null && avVti > 0) {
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
    const pw = survey ? ' · PW ' + describeLvotPw(survey.pw) : '';
    const gradient = simplifiedBernoulli(lvotPeak.value);
    rows.push({
      id: 'lvot-dynamic-gradient',
      label: 'Gradiente pico dinámico del TSVI',
      value: gradient.toFixed(0) + ' mmHg',
      num: gradient,
      formula: '4 × Vmáx TSVI²',
      inputs:
        'Vmáx TSVI ' +
        lvotPeak.value.toFixed(2) +
        ' m/s' +
        location +
        ' · pico al ' +
        (100 * lvotPeak.derived!.peakEjectionFraction!).toFixed(0) +
        ' % de la eyección' +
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
  const mrPisaAgg = agg('mr-pisa-radius');
  const shells = mrPisaAgg?.beats.map(m => ({
    radius: m.value,
    va: m.derived?.aliasingVelocityMps ?? (m.acquisition?.color ? colorPisaAliasingVelocityMps(m.acquisition.color) : 0.4),
    assumed: m.derived?.aliasingVelocityMps === undefined && !m.acquisition?.color,
  }));
  if (shells?.length && shells.every(s => Number.isFinite(s.radius) && s.radius > 0 && Number.isFinite(s.va) && s.va > 0)
      && mrVmax !== null && Number.isFinite(mrVmax) && mrVmax > 0
      && mrPisaAgg?.beats.every(m => sameAcquisitionStudy(m.acquisition, mrVmaxAgg?.latest.acquisition))) {
    const flow = shells.reduce((sum, s) => sum + pisaFlowRateMlps(s.radius, s.va), 0) / shells.length;
    const eroa = flow / (100 * mrVmax);
    const inputs = shells.map(s => `r ${s.radius.toFixed(2)} cm, v_a ${s.va.toFixed(2)} m/s${s.assumed ? ' (escala histórica asumida)' : ''}`);
    rows.push({
      id: 'mr-eroa-pisa',
      label: 'ORE de la IM (PISA)',
      value: `${eroa.toFixed(2)} cm²`,
      num: eroa,
      formula: shells.length === 1 ? '2π·r²·v_a / Vmax IM' : 'Promedio de 2π·r²·v_a por latido / Vmax IM',
      inputs: inputs.join(' · ') + ` · Vmax ${mrVmax.toFixed(2)} m/s${beatNote(mrVmaxAgg)}`,
    });
    const mrVtiAgg = agg('mr-vti');
    const mrVti = mrVtiAgg?.value ?? null;
    if (mrVti !== null && mrVti > 0 && sameAcquisitionStudy(mrVtiAgg?.latest.acquisition, mrVmaxAgg?.latest.acquisition)) {
      rows.push({
        id: 'mr-rvol-pisa',
        label: 'Volumen regurgitante IM (PISA)',
        value: `${(eroa * mrVti).toFixed(0)} mL`,
        formula: 'ORE × VTI IM',
        inputs: `ORE ${eroa.toFixed(2)} cm² × VTI ${mrVti.toFixed(0)} cm${beatNote(mrVtiAgg)}`,
      });
    }
  }
  // Volumetric MR (ASE 2017): the total stroke volume (Simpson) less the forward one (LVOT) is the regurgitant volume,
  // and its share of the total the fraction, a criterion the MR grade votes on. Auto Simpson biplane, PLAX LVOT and A5C
  // PW give MVP 117 − 41 = 76 mL, 65 % (model 78 mL, 65 %) and HFrEF 59 − 40 = 19 mL, 32 % (25 mL, 38 %). Only where MR
  // was assessed: severe AS without MR read 6 mL, 8 %. Not with AR, whose volume swells the Simpson total the fraction
  // divides by, nor with a dynamic LVOT obstruction (above).
  const totalSv = lv.biplane ? lv.biplane.edvMl - lv.biplane.esvMl : lv.single ? lv.single.ed.value - lv.single.es.value : null;
  const forwardSv = lvotArea !== null && lvotVti !== null ? lvotArea * lvotVti : null;
  if (totalSv !== null && forwardSv !== null && totalSv > forwardSv && assessed('mr-') && !assessed('ar-') && !obstructed) {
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
  const mva = mitralPht !== null && mitralPht > 0 ? mvaFromPht(mitralPht) : undefined;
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
  // Values are unsigned. The saved point on the strip keeps the sign: S opposite to D is systolic flow reversal,
  // specific for severe MR (ASE 2017). Invert and baseline start a new acquisition, so compare within one only.
  const wave = (id: string) =>
    studyMs.findLast((x) => x.measurementId === id && !hasInvalidTechnique(x) && x.captureStrip && x.geometry[0]);
  const displaySign = (m: Measurement) => {
    const strip = m.captureStrip!;
    return Math.sign(strip.topValue + ((m.geometry[0]!.y - strip.y) / strip.height) * (strip.bottomValue - strip.topValue));
  };
  const pvSWave = wave('pv-s'),
    pvDWave = wave('pv-d');
  const sReversed =
    pvSWave !== undefined && pvDWave !== undefined &&
    pvSWave.captureStrip!.acquisitionId !== undefined &&
    pvSWave.captureStrip!.acquisitionId === pvDWave.captureStrip!.acquisitionId &&
    displaySign(pvSWave) * displaySign(pvDWave) < 0;
  if (pvS !== null && pvD !== null && pvD > 0)
    rows.push({
      id: 'pv-sd-ratio',
      label: 'Relación S/D venosa pulmonar',
      value: sReversed ? 'S invertida' : (pvS / pvD).toFixed(2),
      formula: 'S / D',
      inputs: `S ${pvS.toFixed(2)} m/s${beatNote(pvSAgg)}, D ${pvD.toFixed(2)} m/s${beatNote(pvDAgg)}`,
    });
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
  if (e !== null && (es !== null || el !== null) && !mitralStenosis) {
    const average = es !== null && el !== null;
    const ep = average ? (es + el) / 2 : (es ?? el)!;
    const epNote =
      esAgg?.isAveraged || elAgg?.isAveraged
        ? ` (prom. ${Math.max(esAgg?.beatCount ?? 0, elAgg?.beatCount ?? 0)} lat.)`
        : '';
    rows.push({
      id: 'e-eprime',
      label: `E/e′ ${average ? 'promedio' : es !== null ? 'septal' : 'lateral'}`,
      value: ((e * 100) / ep).toFixed(1),
      // the model's E/e′ is the average: a septal or lateral ratio has none to compare with
      ...(average ? { num: (e * 100) / ep } : {}),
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
      label: 'E/Vp',
      value: ((e * 100) / vp).toFixed(1),
      formula: 'E / Vp',
      inputs: `E ${(e * 100).toFixed(0)} cm/s${beatNote(eAgg)}, Vp ${vp.toFixed(0)} cm/s${beatNote(vpAgg)}`,
    });
  const ivcExp = latestValid(ms, 'ivc-diameter')?.value ?? null;
  const ivcInsp = latestValid(ms, 'ivc-diameter-inspiration')?.value ?? null;
  const rap = measuredRightAtrialPressure(ms);
  if (rap && ivcExp !== null && ivcExp > 0) {
    const collapsePct = ivcInsp !== null ? Math.max(0, (1 - ivcInsp / ivcExp) * 100) : null;
    rows.push({
      id: 'rap-ivc',
      label: 'PAD estimada (VCI)',
      value: `${rap.rapMmHg} mmHg${collapsePct !== null ? ` · colapso ${collapsePct.toFixed(0)} %` : ''}`,
      formula: 'ASE: ≤2,1 cm y >50 % → 3 · >2,1 cm y <50 % → 15 · resto → 8 mmHg',
      inputs: rap.basis,
    });
  }
  const trAgg = agg('tr-vmax');
  const tr = trAgg?.value ?? null;
  if (tr !== null && rap && measuredRightAtrialPressure(ms, trAgg?.latest.acquisition)) {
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
  // FEVD, stroke volume and FAC need both phases of one beat and acquisition. Unpaired traces stay in the rows.
  const rvPair = rvVolumeStudy(ms).pair;
  const rvEdvM = rvPair?.ed,
    rvEsvM = rvPair?.es;
  if (rvEdvM && rvEsvM && rvEdvM.value > 0) {
    const rvSv = rvEdvM.value - rvEsvM.value;
    const rvEf = (rvSv / rvEdvM.value) * 100;
    rows.push({
      id: 'ef-rv',
      label: 'FEVD estimada (2D)',
      value: `${rvEf.toFixed(0)} %`,
      formula: '(VTD VD − VTS VD) / VTD VD',
      inputs: `VTD VD ${rvEdvM.value.toFixed(0)} mL, VTS VD ${rvEsvM.value.toFixed(0)} mL`,
    });
    rows.push({
      id: 'sv-rv',
      label: 'Volumen sistólico del VD (2D)',
      value: `${rvSv.toFixed(0)} mL`,
      formula: 'VTD VD − VTS VD',
      inputs: `VTD VD ${rvEdvM.value.toFixed(0)} mL, VTS VD ${rvEsvM.value.toFixed(0)} mL`,
    });
  }
  const areas = rvVolumeStudy(ms, 'area').pair;
  const edA = areas ? areas.ed.value : rvEdvM?.derived?.areaCm2;
  const esA = areas ? areas.es.value : rvEsvM?.derived?.areaCm2;
  if (edA !== undefined && esA !== undefined && edA > 0) {
    const fac = fractionalAreaChange(edA, esA);
    rows.push({
      id: 'rv-fac',
      label: 'Cambio de área fraccional del VD (CAF)',
      value: `${fac.toFixed(0)} %`,
      num: fac,
      formula: '(ATD − ATS) / ATD (normal ≥ 35 %)',
      inputs: `ATD ${edA.toFixed(1)} cm², ATS ${esA.toFixed(1)} cm²`,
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

/**
 * Right atrial pressure from the inferior vena cava (decision 233), as the ASE estimates it: a cava of at most 2.1 cm that
 * collapses more than 50 % with a sniff gives 3 mmHg, a wider one that collapses less gives 15, anything else 8. The report
 * used to assume 3 whatever the cava: a pulmonary hypertension with a dilated, barely collapsing cava read 53 mmHg for 72.
 * Without the inspiratory diameter the collapse is unknown and the intermediate value applies.
 */
export function rightAtrialPressure(
  expiratoryCm: number | null,
  inspiratoryCm: number | null,
): { rapMmHg: number; basis: string } {
  const r = RIGHT_HEART_RULES.rapFromIvc.value;
  if (expiratoryCm === null || expiratoryCm <= 0)
    return { rapMmHg: r.intermediate.rapMmHg, basis: 'sin VCI medida: valor intermedio' };
  if (inspiratoryCm === null)
    return {
      rapMmHg: r.intermediate.rapMmHg,
      basis: `VCI ${expiratoryCm.toFixed(1)} cm sin colapso medido: valor intermedio`,
    };
  const collapsePct = (1 - inspiratoryCm / expiratoryCm) * 100;
  const small = expiratoryCm <= r.normal.ivcMaxCm;
  // more than half collapses and less than half does not: a cava that collapses exactly half is in neither branch
  const rapMmHg =
    small && collapsePct > r.normal.collapsePct
      ? r.normal.rapMmHg
      : !small && collapsePct < r.normal.collapsePct
        ? r.high.rapMmHg
        : r.intermediate.rapMmHg;
  // the diameter to the tenth of a millimetre the rule was decided on (2.14 cm is above 2.1), and a cava wider in
  // inspiration than in expiration does not collapse
  return {
    rapMmHg,
    basis: `VCI ${expiratoryCm.toFixed(2)} cm, colapso ${Math.max(0, collapsePct).toFixed(0)} %`,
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
  if (t.rightHeart.rvspMmHg !== null && t.rightHeart.rvspMmHg >= 36)
    out.push(`Presión sistólica del VD estimada ${t.rightHeart.rvspMmHg.toFixed(0)} mmHg.`);
  if (modelPulmonaryAssessment(t).suggestive)
    out.push(
      'Hallazgos ecográficos sugestivos de hipertensión pulmonar; la confirmación es hemodinámica invasiva.',
    );
  if (t.rv.basalDiameterCm > 4.1)
    out.push(
      `Ventrículo derecho dilatado (diámetro basal ${t.rv.basalDiameterCm.toFixed(1)} cm)${t.rv.septalFlattening > 0.3 ? ' con septo aplanado (sobrecarga de presión)' : ''}${t.rightHeart.tapseCm < 1.7 ? `; TAPSE reducido (${t.rightHeart.tapseCm.toFixed(1)} cm)` : ''}.`,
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
