import { PISA, pisaDirection, pisaTargetFor } from '@/clinical/pisa';
import type { Measurement } from '@/simulator/measurements/types';
import { isSignedVelocity } from '@/simulator/measurements/stripPoint';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { sampleTable } from '@/simulator/cardiac-cycle/tableSample';
import type { CaseDefinition } from '@/cases/schema';
import { aggregateProtocolMeasurement, currentStudy } from '../multiBeat';
import { biplanePlanes, biplaneVolume } from '../simpsonStudy';
import { colorPisaAliasingVelocityMps, pisaRadiusCm } from '@/clinical/formulas';

/**
 * Transparent, modular scoring (spec 28). Acquisition scores come from the ViewQualityEngine
 * (best score reached per required view during the session); measurement scores compare each
 * user measurement with the model truth using per-measurement tolerances and penalise technique
 * (low view quality) even when the number happens to be right. Deterministic and auditable.
 */
export interface ViewProgress {
  [viewId: string]: number; // best score 0..100 reached in the session
}

export interface AcquisitionScore {
  total: number; // 0..100
  perView: { viewId: string; required: number; achieved: number; ok: boolean }[];
}

export function scoreAcquisition(
  caseDef: CaseDefinition,
  progress: ViewProgress,
): AcquisitionScore {
  const perView = caseDef.requiredViews.map((rv) => {
    const achieved = progress[rv.viewId] ?? 0;
    return { viewId: rv.viewId, required: rv.minScore, achieved, ok: achieved >= rv.minScore };
  });
  if (perView.length === 0) return { total: 100, perView };
  const total =
    perView.reduce((s, v) => s + Math.min(100, (v.achieved / Math.max(1, v.required)) * 100), 0) /
    perView.length;
  return { total: Math.round(Math.min(100, total)), perView };
}

/** The model's value of a protocol measurement and what can capture it: its kind and units, in one of its modalities. */
export interface MeasurementTruth {
  value: number;
  units: string;
  kind: Measurement['kind'];
  label: string;
  modalities: readonly string[];
  views: readonly string[];
}

/**
 * Map a required measurement id to the truth value and the measurement kind that can capture it. The protocol registry
 * is the single source: a hand-kept list here once dropped seven required measurements from every score (Simpson
 * volumes, TAPSE, e′, LA AP, PW thickness, LVOT velocity) without a trace.
 */
export function truthFor(id: string, t: StructuredEchoTruth): MeasurementTruth | null {
  const spec = getMeasurementSpec(id);
  if (!spec) return null;
  const value = spec.truth(t);
  // a truth that does not exist in this case (no TR jet, no A wave in AF) can be neither scored nor compared with
  if (value === null || !Number.isFinite(value) || value === 0 || (value < 0 && !isSignedVelocity(id))) return null;
  return {
    value,
    units: spec.units,
    kind: spec.kind,
    label: spec.label,
    modalities: spec.modalities,
    views: spec.views,
  };
}

/**
 * PISA depends on instantaneous flow and the aliasing velocity at capture.
 * Sample the same bin-centred Q(t) as Color. The peak-velocity frame remains
 * the fallback for old records without phase or flow samples (phase 0 was
 * the default). Without a recorded scale use the protocol's 0.40 m/s.
 */
export function truthForMeasurement(
  id: string,
  m: Measurement,
  t: StructuredEchoTruth,
): (MeasurementTruth & { aliasingVelocityMps?: number }) | null {
  const truth = truthFor(id, t);
  const target = pisaTargetFor(id);
  if (!truth || !target) return truth;
  const valve = t.regurgitation[target];
  if (!valve?.vmaxMps || !(valve.vmaxMps > 0)) return truth;
  const captured = m.derived?.aliasingVelocityMps ?? (m.acquisition?.color
    ? colorPisaAliasingVelocityMps(m.acquisition.color, target, pisaDirection(target, m.sourceViewId))
    : undefined);
  const va = captured !== undefined && Number.isFinite(captured) && captured > 0 ? captured : undefined;
  const q = m.phase > 0 && m.phase < 1
    ? m.pisaFlowMlps ?? (valve.pisaFlowMlps?.length ? sampleTable(valve.pisaFlowMlps, m.phase) : undefined)
    : undefined;
  if (q !== undefined) {
    if (!(q > 0) || !Number.isFinite(q)) return null;
    return { ...truth, value: Math.sqrt(q / (2 * Math.PI * 100 * (va ?? 0.4))), aliasingVelocityMps: va };
  }
  if (va === undefined) return truth;
  const area = target === 'mr' ? t.regurgitation.mr?.pisaEroaCm2 ?? valve.eroaCm2 : valve.eroaCm2;
  return { ...truth, value: pisaRadiusCm(area, valve.vmaxMps, va), aliasingVelocityMps: va };
}

export interface MeasurementScoreRow {
  measurementId: string;
  label: string;
  truth: number;
  units: string;
  measured: number | null;
  errorPct: number | null;
  tolerancePct: number;
  viewScore: number | null;
  technicallyValid: boolean;
  points: number; // 0..100
  comment: string;
  /**
   * The measurement the row scored, for «Ver trazado»: of a protocol item, the newest beat with a stored trace, the one
   * the report's own row opens (else its latest), but of an averaged one its traced beat that lost the most technique
   * points when one did, the beat the note speaks of; the free measurement that stood for it; null when unmeasured.
   * Absent in exam results archived before it.
   */
  sourceId?: string | null;
  /**
   * Why a measured row lost points besides its error, in one line for the score table: its first invalid technique
   * finding, else its first warning (the cos θ of a misaligned beam), else a view too poor to measure on. An unmeasured
   * exam row says that a free measurement does not score, when one could have been this item.
   */
  note: string | null;
}

export interface MeasurementScore {
  total: number;
  rows: MeasurementScoreRow[];
}

const MIN_VIEW_SCORE_FOR_VALID = 50;

export interface MeasurementScoringOptions {
  /** Free measurements may stand for required ones (`modePolicy(mode).freeMeasurementsScored`); default true. */
  freeMeasurements?: boolean;
  /** They will once the impression is corrected (practice): the unmatched rows say so instead of «No medida». */
  freeMeasurementsPending?: boolean;
}

export interface ExamScoringOptions extends MeasurementScoringOptions {
  /** A blank impression scores 0 and keeps its 20 % (`modePolicy(mode).impressionRequired`); default false. */
  impressionRequired?: boolean;
}

/** Volumes the report replaces with their A4C + A2C biplane value (`REPLACES` in reportSections). */
const BIPLANE_IDS = new Set(['lv-edv-simpson', 'lv-esv-simpson', 'la-volume']);

/**
 * The technique and view of a biplane volume: its worse plane. Scored with the last plane's alone, a foreshortened A4C
 * went into the number without penalty when A2C was traced after it, and was penalised when traced last.
 */
function biplaneQuality(planes: Measurement[]): Pick<Measurement, 'technique' | 'viewScore'> {
  const techs = planes.map((m) => m.technique).filter((tq): tq is NonNullable<Measurement['technique']> => Boolean(tq));
  const findings = techs.flatMap((tq) => tq.findings).filter((f) => f.level !== 'ok');
  const viewScores = planes.map((m) => m.viewScore).filter((v): v is number => v !== null && Number.isFinite(v));
  return {
    technique: techs.length
      ? {
          score: Math.min(...techs.map((tq) => tq.score)),
          findings: findings.filter((f, i) => findings.findIndex((g) => g.message === f.message) === i),
        }
      : null,
    viewScore: viewScores.length ? Math.min(...viewScores) : null,
  };
}

/**
 * Pick the plane a biplane score row opens for «Ver trazado»: the penalized plane across all planes (lowest
 * `technique.score < 1`, or without technique lowest `viewScore < 50`, breaking ties by `evidence` then newest),
 * falling back to the newest traced plane only when neither plane lost points.
 */
function biplaneSourceId(
  planes: Measurement[],
  quality: Pick<Measurement, 'technique' | 'viewScore'>,
  fallback: string,
): string {
  const pickWorst = (candidates: Measurement[], metric: (m: Measurement) => number): Measurement | undefined =>
    candidates.reduce<Measurement | undefined>((worst, m) => {
      if (!worst) return m;
      const diff = metric(m) - metric(worst);
      if (diff < 0) return m;
      if (diff > 0) return worst;
      return m.evidence || !worst.evidence ? m : worst;
    }, undefined);
  const techPenalized = planes.filter((p) => p.technique && p.technique.score < 1);
  const worstTech = pickWorst(techPenalized, (p) => p.technique!.score);
  if (worstTech) return worstTech.id;
  if (!quality.technique && (quality.viewScore ?? 0) < MIN_VIEW_SCORE_FOR_VALID) {
    const viewPenalized = planes.filter(
      (p) => p.viewScore !== null && Number.isFinite(p.viewScore) && p.viewScore < MIN_VIEW_SCORE_FOR_VALID,
    );
    const worstView = pickWorst(viewPenalized, (p) => p.viewScore!);
    if (worstView) return worstView.id;
  }
  return planes.findLast((p) => p.evidence)?.id ?? planes[planes.length - 1]?.id ?? fallback;
}

/**
 * Matching user measurement: by semantic id when the protocol panel was used (the last one taken
 * wins, as on a real machine); otherwise, when free measurements are scored, the closest free
 * measurement that can be this one: the same kind and units, taken in one of its modalities. By kind
 * alone a free CW velocity of 5.0 m/s stood for the septal e′ of the AF case (TDI, 5.5 cm/s): 100 points.
 */
function bestMatch(
  id: string,
  truth: MeasurementTruth,
  ms: Measurement[],
  freeMeasurements: boolean,
): { measurement: Measurement; beatCount: number; sourceId: string; biplane?: boolean; beats?: Measurement[] } | null {
  const agg = aggregateProtocolMeasurement(ms, id);
  if (agg) {
    const sourceId = (agg.beats.length ? agg.beats : [agg.latest]).findLast((b) => b.evidence)?.id ?? agg.latest.id;
    // with A4C and A2C traced, the biplane volume the report shows stands for the parameter, whichever plane was last.
    // Prefer a valid biplane pair (matching the report) before falling back to includeInvalid.
    const validBiplane = BIPLANE_IDS.has(id) ? biplaneVolume(ms, id) : null;
    const biplane = validBiplane ?? (BIPLANE_IDS.has(id) ? biplaneVolume(ms, id, { includeInvalid: true }) : null);
    if (biplane) {
      const traceMap = biplanePlanes(ms, id, { includeInvalid: !validBiplane });
      const planes = [traceMap.a4c, traceMap.a2c]
        .filter((m): m is Measurement => m !== null)
        .sort((a, b) => ms.lastIndexOf(a) - ms.lastIndexOf(b));
      const quality = biplaneQuality(planes);
      return {
        measurement: { ...agg.latest, ...quality, value: biplane.volumeMl },
        beatCount: 1,
        sourceId: biplaneSourceId(planes, quality, sourceId),
        biplane: true,
      };
    }
    if (!agg.isAveraged) return { measurement: agg.latest, beatCount: 1, sourceId };
    const viewScores = agg.beats
      .map((b) => b.viewScore)
      .filter((v): v is number => v !== null && Number.isFinite(v));
    const avgViewScore = viewScores.length
      ? Math.round(viewScores.reduce((s, x) => s + x, 0) / viewScores.length)
      : agg.latest.viewScore;
    const techs = agg.beats
      .map((b) => b.technique)
      .filter((tq): tq is NonNullable<Measurement['technique']> => Boolean(tq));
    // the note and «Ver trazado» come from the beat that cost the points, as a biplane volume takes its worse plane: from
    // the last beat, a misaligned first beat lowered the score with no reason line. On a tie, a traced beat, then the
    // newest, so that the note and the trace opened are one beat's whenever a traced beat can say it
    const worse = (b: Measurement, w: Measurement | undefined) =>
      !!b.technique &&
      (!w ||
        b.technique.score < w.technique!.score ||
        (b.technique.score === w.technique!.score && (!!b.evidence || !w.evidence)));
    const worstOf = (beats: Measurement[]) =>
      beats.reduce<Measurement | undefined>((w, b) => (worse(b, w) ? b : w), undefined);
    const worst = worstOf(agg.beats);
    const worstTraced = worstOf(agg.beats.filter((b) => b.evidence));
    const avgTech = worst?.technique
      ? { score: techs.reduce((s, tq) => s + tq.score, 0) / techs.length, findings: worst.technique.findings }
      : agg.latest.technique;
    return {
      measurement: {
        ...agg.latest,
        value: agg.value,
        viewScore: avgViewScore,
        technique: avgTech,
      },
      beatCount: agg.beatCount,
      beats: agg.beats,
      sourceId: worstTraced && worstTraced.technique!.score < 1 ? worstTraced.id : sourceId,
    };
  }
  if (!freeMeasurements) return null;
  let best: Measurement | null = null;
  for (const m of currentStudy(ms)) {
    if (!canStandFor(m, truth)) continue;
    if (!best || Math.abs(m.value - truth.value) < Math.abs(best.value - truth.value)) best = m;
  }
  return best ? { measurement: best, beatCount: 1, sourceId: best.id } : null;
}

/** A free measurement that could be this item: its kind and units, taken in one of its modalities and views. */
function canStandFor(m: Measurement, truth: MeasurementTruth): boolean {
  if (m.measurementId || m.kind !== truth.kind || m.units !== truth.units) return false;
  if (!truth.modalities.includes(m.modality)) return false;
  // a free measurement from a view that does not show this item stands for something else: with CW valid for E,
  // a free A5C aortic Vmax took the HFrEF E row (0.83 against 0.74 m/s, 98 points)
  return !m.sourceViewId || truth.views.includes(m.sourceViewId);
}

/**
 * The exam scores no free measurement (decision 235), and its table said nothing of it: every required item of the ten
 * cases taken with a free tool at the model value read «— · 0», with a reason on 0 of 37 rows. The note says what
 * counts, not what the learner did: the free value may have been meant for another item of the same kind.
 */
const EXAM_FREE_NOTE = 'En el examen solo puntúa la medida de la lista del protocolo.';

export function scoreMeasurements(
  caseDef: CaseDefinition,
  truth: StructuredEchoTruth,
  measurements: Measurement[],
  { freeMeasurements = true, freeMeasurementsPending = false }: MeasurementScoringOptions = {},
): MeasurementScore {
  const studyMs = currentStudy(measurements);
  const rows: MeasurementScoreRow[] = [];
  for (const req of caseDef.requiredMeasurements) {
    let t = truthFor(req.measurementId, truth);
    if (!t) continue;
    const matched = bestMatch(req.measurementId, t, studyMs, freeMeasurements);
    if (!matched) {
      rows.push({
        measurementId: req.measurementId,
        label: t.label,
        truth: t.value,
        units: t.units,
        measured: null,
        errorPct: null,
        tolerancePct: req.tolerancePct,
        viewScore: null,
        technicallyValid: false,
        points: 0,
        sourceId: null,
        // the exam only: practice before «Corregir» scores no free value either, but will
        note:
          !freeMeasurements && !freeMeasurementsPending && studyMs.some((m) => canStandFor(m, t!))
            ? EXAM_FREE_NOTE
            : null,
        comment: freeMeasurements
          ? 'No medida.'
          : freeMeasurementsPending
            ? 'No medida desde la lista del protocolo (una medición libre se compara al corregir).'
            : 'No medida desde la lista del protocolo (en el examen una medición libre no cuenta).',
      });
      continue;
    }
    const { measurement: m, beatCount, sourceId, biplane } = matched;
    const pisa = pisaTargetFor(req.measurementId);
    if (pisa) {
      // A mean of radii needs a mean of matching references, not a single
      // radius at the latest beat's phase and velocity scale.
      const beats = matched.beats ?? [m];
      const radii = beats.map(b => truthForMeasurement(req.measurementId, b, truth)?.value ?? 0);
      if (radii.includes(0)) {
        const note = `Sin flujo regurgitante en la válvula ${PISA[pisa].valve} en la fase seleccionada.`;
        rows.push({
          measurementId: req.measurementId, label: t.label, truth: 0, units: t.units,
          measured: m.value, errorPct: null, tolerancePct: req.tolerancePct, viewScore: m.viewScore,
          technicallyValid: false, points: 0, sourceId, note, comment: note,
        });
        continue;
      }
      t = { ...t, value: radii.reduce((sum, r) => sum + r, 0) / beats.length };
    }
    const errorPct = (Math.abs(m.value - t.value) / Math.abs(t.value)) * 100;
    // e′ is read to about 0.5 cm/s between observers: more than 12 % of a low e′ (4 cm/s on the HFrEF septum)
    const tolerancePct = Math.max(req.tolerancePct, req.measurementId.startsWith('e-prime-') ? 50 / t.value : 0);
    let points = errorPct <= tolerancePct ? 100 : Math.max(0, 100 - (errorPct - tolerancePct) * 3);
    let comment =
      errorPct <= tolerancePct
        ? 'Dentro de tolerancia.'
        : `Error ${errorPct.toFixed(0)} % (tolerancia ${String(+tolerancePct.toFixed(1)).replace('.', ',')} %).`;
    if (beatCount >= 2) {
      comment += ` Promedio ASE (${beatCount} latidos).`;
    }
    if (biplane) comment += ' Biplano.';
    let technicallyValid: boolean;
    let note: string | null = null;
    if (m.technique) {
      // technique-graded measurement: the number only counts as much as the technique allows
      const findings = m.technique.findings;
      technicallyValid = !findings.some((f) => f.level === 'invalid');
      points *= m.technique.score;
      const problems = findings.filter((f) => f.level !== 'ok').map((f) => f.message);
      if (problems.length) comment += ' Técnica: ' + problems.join(' ');
      note = (findings.find((f) => f.level === 'invalid') ?? findings.find((f) => f.level === 'warn'))?.message ?? null;
    } else {
      technicallyValid = (m.viewScore ?? 0) >= MIN_VIEW_SCORE_FOR_VALID;
      if (!technicallyValid) {
        points *= 0.4;
        comment +=
          ' Medición tomada con una vista de baja calidad: técnicamente inválida aunque el número coincida.';
        note = 'Vista de baja calidad: medición no válida.';
      }
    }
    rows.push({
      measurementId: req.measurementId,
      label: t.label,
      truth: t.value,
      units: t.units,
      measured: m.value,
      errorPct,
      tolerancePct,
      viewScore: m.viewScore,
      technicallyValid,
      points: Math.round(points),
      comment,
      note,
      sourceId,
    });
  }
  const total = rows.length
    ? Math.round(rows.reduce((s, r) => s + r.points, 0) / rows.length)
    : 100;
  return { total, rows };
}

export interface ExamSummary {
  total: number;
  acquisition: AcquisitionScore;
  measurements: MeasurementScore;
  /** structured impression score (0..100) when the learner submitted one; null otherwise */
  impression: number | null;
}

export function buildExamSummary(
  caseDef: CaseDefinition,
  truth: StructuredEchoTruth,
  progress: ViewProgress,
  measurements: Measurement[],
  submittedImpression: number | null = null,
  options: ExamScoringOptions = {},
): ExamSummary {
  const acquisition = scoreAcquisition(caseDef, progress);
  const ms = scoreMeasurements(caseDef, truth, measurements, options);
  // in the exam a blank impression is a wrong one: 0 of its 20 %, never a reweighting that rewards not answering
  const impression =
    submittedImpression === null && options.impressionRequired === true ? 0 : submittedImpression;
  // acquisition 40 % · measurements 40 % · impression 20 % (50/50 in practice when no impression was corrected)
  const total =
    impression === null
      ? Math.round(acquisition.total * 0.5 + ms.total * 0.5)
      : Math.round(acquisition.total * 0.4 + ms.total * 0.4 + impression * 0.2);
  return { total, acquisition, measurements: ms, impression };
}
