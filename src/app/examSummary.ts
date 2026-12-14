import { loadCaseById } from '@/cases';
import { lvMassDevereuxG } from '@/clinical/formulas';
import { expectedFindings, scoreImpression } from '@/education/impression';
import type { DerivedRow } from '@/education/report';
import { esDecimal, reportDecimals } from '@/education/reportSections';
import { buildExamSummary, type ExamSummary, type ViewProgress } from '@/education/scoring/scoring';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import type { Measurement } from '@/simulator/measurements/types';
import { modePolicy, type ProductMode } from './modePolicy';
import { firstImpressionScore, type ProgressState } from '@/education/progress';
import { modelDiastolicAssessment } from '@/education/modelInterpretation';

export interface ExamInputs {
  caseId: string;
  mode: ProductMode;
  truth: StructuredEchoTruth | null;
  viewProgress: ViewProgress;
  measurements: Measurement[];
  impressionSelection: string[];
  impressionChecked: boolean;
}

/**
 * Whether the impression has been corrected (decision 257): in practice when the learner pressed «Corregir», in the exam
 * when it was finished. Until then nothing says which findings are right — no colours, no score, no model impression —
 * and the sheet stays open; afterwards it is closed until «Rehacer».
 */
export function impressionCorrected(s: {
  mode: ProductMode;
  examFinished: boolean;
  impressionChecked: boolean;
}): boolean {
  return s.mode === 'exam' ? s.examFinished : s.impressionChecked;
}

/**
 * Whether the score table shows the model's value of a required measurement. Those values are the answer key (decision
 * 257): in practice the table listed them for every required measurement before «Corregir», measured or not, so the
 * severe stenosis gave away its Vmax and its VTIs before the learner had measured anything. A value the learner has
 * measured is compared at once; the others wait for the correction, which in the exam is the finish, the only time its
 * table is shown.
 */
export function showsScoredTruth(row: { measured: number | null }, corrected: boolean): boolean {
  return corrected || row.measured !== null;
}

/**
 * The impression score the curriculum sees: none until the impression is corrected, so that a task cannot complete
 * while the learner toggles findings until it does — that would tell which ones are right (decision 257). In practice it
 * is the first impression ever corrected on the case: «Corregir» reveals the key and «Rehacer» clears the sheet, so a
 * second attempt copied the key and completed the task.
 */
export function correctedImpressionScore(
  s: Pick<ExamInputs, 'caseId' | 'truth' | 'impressionSelection' | 'mode' | 'impressionChecked'> & {
    examFinished: boolean;
    progress: ProgressState;
  },
): number | null {
  if (!s.truth || !s.impressionSelection.length || !impressionCorrected(s)) return null;
  if (s.mode !== 'exam') return firstImpressionScore(s.progress, s.caseId);
  return scoreImpression(s.impressionSelection, expectedFindings(s.truth)).score;
}

/**
 * The exam summary of the learner's session, the one the report shows and the one `finishExam` records (decision 236).
 * Each computed its own: the report left the impression out when none was marked (acquisition and measurements 50/50)
 * and the record scored the empty impression as 0 (40/40/20), so the teacher's record read 48 where the learner saw 60.
 * Both now score a blank exam impression as 0 (`modePolicy(mode).impressionRequired`).
 */
export function examSummaryOf(s: ExamInputs): ExamSummary | null {
  if (!s.truth) return null;
  // the exam scores the sheet it is finished with; practice only once the learner asked for the correction (decision 257)
  const impression =
    s.impressionSelection.length && (s.mode === 'exam' || s.impressionChecked)
      ? scoreImpression(s.impressionSelection, expectedFindings(s.truth)).score
      : null;
  return buildExamSummary(
    loadCaseById(s.caseId),
    s.truth,
    s.viewProgress,
    s.measurements,
    impression,
    {
      // a free caliper stands for the required measurement closest to its true value: matched before «Corregir», it was
      // an oracle, since the row it took showed the model's value, the error and the points (move it until «Dentro de
      // tolerancia»). In practice it is compared once the impression is corrected, when the key is shown anyway
      freeMeasurements: modePolicy(s.mode).freeMeasurementsScored && s.impressionChecked,
      freeMeasurementsPending: modePolicy(s.mode).freeMeasurementsScored && !s.impressionChecked,
      impressionRequired: modePolicy(s.mode).impressionRequired,
    },
  );
}

/** A row of the score table: a scored measurement, or a calculation compared with the model (`points` null). */
export interface ComparedRow {
  measurementId: string;
  units: string;
  truth: number;
  measured: number | null;
  points: number | null;
  tolerancePct?: number;
  note?: string | null;
  /** Decimals the report prints the value with; by default those of its units and id (spec 55). */
  decimals?: number;
}

/** Spanish decimal with a typographic minus: «−12», «+4,5». */
const signed = (v: number, decimals: number) => {
  const text = esDecimal(Math.abs(v).toFixed(decimals));
  return Number(text.replace(',', '.')) === 0 ? text : `${v < 0 ? '\u2212' : '+'}${text}`;
};

/**
 * The cells of a score-table row as the learner reads them. Both values get one more decimal when half a printed unit
 * would be more than 2 % of the model value: a PPd of 1,14 against 1,10 cm printed «1,1 | 1,1 | 4 %», an e′ of 4,6
 * against 4,0 cm/s «5 | 4 | 15 %». The Δ is signed, under- and over-estimation read apart, with a decimal only when it
 * rounds to the tolerance. A row that lost points says why in one line: its technique note (the cos θ of a misaligned
 * beam, a poor view), else that it is out of tolerance. An unmeasured row has none, its «—» says it, but in the exam
 * that a free measurement does not score.
 */
export function scoreRowCells(row: ComparedRow): {
  measured: string;
  model: string;
  delta: string;
  note: string | null;
} {
  let decimals = row.decimals ?? reportDecimals(row.units, undefined, row.measurementId);
  if (0.5 * 10 ** -decimals > 0.02 * Math.abs(row.truth)) decimals += 1;
  const value = (v: number) => esDecimal(v.toFixed(decimals)) + (row.units ? ' ' + row.units : '');
  const model = value(row.truth);
  if (row.measured === null) return { measured: '—', model, delta: '—', note: row.note ?? null };
  const deltaPct = ((row.measured - row.truth) / row.truth) * 100;
  const tol = row.tolerancePct;
  const near = tol !== undefined && Math.round(Math.abs(deltaPct)) === Math.round(tol);
  const lost = row.points !== null && row.points < 100;
  const outside = tol !== undefined && Math.abs(deltaPct) > tol;
  const fallback = outside ? `Fuera de tolerancia (±${esDecimal(String(+tol.toFixed(1)))} %)` : null;
  return {
    measured: value(row.measured),
    model,
    delta: `${signed(deltaPct, near ? 1 : 0)} %`,
    note: lost ? (row.note ?? fallback) : null,
  };
}

interface ModelValue {
  units: string;
  decimals: number;
  truth: (t: StructuredEchoTruth) => number | null;
}

/** The calculations an echocardiographer reports, with the model value each is compared with. */
const MODEL_VALUES: Record<string, ModelValue> = {
  'ef-biplane': { units: '%', decimals: 0, truth: (t) => t.lv.efPct },
  'ef-simpson': { units: '%', decimals: 0, truth: (t) => t.lv.efPct },
  'lv-edv-index': { units: 'mL/m²', decimals: 0, truth: (t) => (t.bsaM2 > 0 ? t.lv.edvMl / t.bsaM2 : null) },
  'lv-mass-index': {
    units: 'g/m²',
    decimals: 0,
    truth: (t) => (t.bsaM2 > 0 ? lvMassDevereuxG(t.lv.eddCm, t.lv.ivsdCm, t.lv.lvpwdCm) / t.bsaM2 : null),
  },
  'sv-biplane': { units: 'mL', decimals: 0, truth: (t) => t.lv.strokeVolumeMl },
  'sv-simpson': { units: 'mL', decimals: 0, truth: (t) => t.lv.strokeVolumeMl },
  'sv-doppler': { units: 'mL', decimals: 0, truth: (t) => t.lvot.strokeVolumeMl },
  'ava-continuity': { units: 'cm²', decimals: 2, truth: (t) => t.aorticValve.continuityAvaCm2 },
  'av-mean-gradient': { units: 'mmHg', decimals: 0, truth: (t) => t.aorticValve.meanGradientMmHg },
  'e-eprime': { units: '', decimals: 1, truth: (t) => t.mitral.eOverEPrimeAvg },
  rvsp: { units: 'mmHg', decimals: 0, truth: (t) => t.rightHeart.rvspMmHg },
  'la-volume-index': { units: 'mL/m²', decimals: 0, truth: (t) => t.la.volumeIndexMlM2 },
  // the fraction and not the volumetric RVol: with right technique the HFrEF RVol read −24 % (19 against 25 mL, Simpson
  // under-reads the total SV by 9 %), loud for a method whose limit it is
  'mr-rf': { units: '%', decimals: 0, truth: (t) => t.regurgitation.mr?.regurgitantFractionPct ?? null },
};

/**
 * «Otras medidas» of the score table, once the impression is corrected: the learner's FEVI, VS (Simpson and Doppler),
 * AVA, aortic mean gradient, E/e′ promedio, PSVD, IVAI and MR regurgitant fraction beside the model's, unscored. The
 * biplane FEVI and VS stand for the single-plane ones, as in the report; a septal or lateral E/e′ has no model value
 * (its row has no `num`).
 */
export function modelComparisonRows(
  derived: readonly DerivedRow[],
  truth: StructuredEchoTruth,
): (ComparedRow & { label: string })[] {
  const by = (id: string) => derived.find((d) => d.id === id && d.num !== undefined);
  const picked = [
    by('ef-biplane') ?? by('ef-simpson'),
    by('lv-edv-index'),
    by('lv-mass-index'),
    by('sv-biplane') ?? by('sv-simpson'),
    by('sv-doppler'),
    by('ava-continuity'),
    by('av-mean-gradient'),
    // the model's own algorithm does not read E/e′ in mitral stenosis: its 19.1 there is no filling pressure
    modelDiastolicAssessment(truth).fillingPressure === 'not-assessed' ? undefined : by('e-eprime'),
    by('rvsp'),
    by('la-volume-index'),
    by('mr-rf'),
  ];
  return picked.flatMap((d) => {
    const spec = d && MODEL_VALUES[d.id];
    const value = spec ? spec.truth(truth) : null;
    if (!d || !spec || value === null || !Number.isFinite(value) || value <= 0) return [];
    return [
      {
        measurementId: d.id,
        label: d.label,
        units: spec.units,
        decimals: spec.decimals,
        truth: value,
        measured: d.num!,
        points: null,
      },
    ];
  });
}
