import {
  modelDiastolicAssessment,
  modelLaSizeReliable,
  modelMyocardialDisease,
  modelPulmonaryAssessment,
} from './modelInterpretation';
import { lvMassDevereuxG } from '@/clinical/formulas';
import { AORTIC_STENOSIS_RULES } from '@/clinical/reference-values';
import { annularRelaxationLimits, NORMAL_RANGES, rangeFlag } from '@/clinical/guidelines/normalRanges';
import {
  efCategory,
  gradeAorticRegurgitation,
  gradeAorticStenosis,
  gradeMitralRegurgitation,
  LOW_FLOW_SVI_ML_M2,
  MILD_AS_MIN_VMAX_MPS,
  mitralSevereThresholds,
} from '@/clinical/guidelines/valveGrading';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';

/**
 * Structured impression (spec 26, 28.4): the learner selects findings from a fixed catalogue instead
 * of free text; the expected findings are derived from the model truth with guideline thresholds, so
 * the comparison is deterministic and explainable. Scored as F1 between selected and expected sets.
 */
export type FindingDomain =
  'lv' | 'valves' | 'right' | 'atria' | 'pericardium' | 'rhythm-diastole' | 'global';

export interface Finding {
  id: string;
  label: string;
  domain: FindingDomain;
  /** ids that contradict this one (only one of the group can be true) */
  exclusive?: string;
  /** The conclusion's wording when the checklist label carries its criterion: «FEVI conservada», not «(≥ 52 % …)». */
  reportLabel?: string;
}

export const FINDINGS: Finding[] = [
  { id: 'normal-study', label: 'Estudio dentro de límites normales', domain: 'global' },
  {
    id: 'ef-normal',
    label: 'FEVI conservada (≥ 52 % hombres, ≥ 54 % mujeres)',
    reportLabel: 'FEVI conservada',
    domain: 'lv',
    exclusive: 'ef',
  },
  {
    id: 'ef-mild',
    label: 'Disfunción sistólica leve (41 % hasta el límite normal)',
    reportLabel: 'Disfunción sistólica leve del VI',
    domain: 'lv',
    exclusive: 'ef',
  },
  {
    id: 'ef-moderate',
    label: 'Disfunción sistólica moderada (30–40 %)',
    reportLabel: 'Disfunción sistólica moderada del VI',
    domain: 'lv',
    exclusive: 'ef',
  },
  {
    id: 'ef-severe',
    label: 'Disfunción sistólica severa (< 30 %)',
    reportLabel: 'Disfunción sistólica severa del VI',
    domain: 'lv',
    exclusive: 'ef',
  },
  { id: 'lv-dilated', label: 'Ventrículo izquierdo dilatado', domain: 'lv' },
  { id: 'lvh', exclusive: 'lv-hypertrophy', label: 'Hipertrofia ventricular izquierda', domain: 'lv' },
  { id: 'asymmetric-septal-hypertrophy', exclusive: 'lv-hypertrophy', label: 'Hipertrofia septal asimétrica', domain: 'lv' },
  { id: 'rwma', label: 'Alteración segmentaria de la motilidad', domain: 'lv' },
  { id: 'lvot-obstruction', label: 'Obstrucción dinámica del TSVI', domain: 'valves' },
  {
    id: 'as-none',
    label: 'Sin estenosis aórtica significativa',
    domain: 'valves',
    exclusive: 'as',
  },
  {
    id: 'as-mild',
    label: 'Estenosis aórtica leve',
    domain: 'valves',
    exclusive: 'as',
  },
  { id: 'as-moderate', label: 'Estenosis aórtica moderada', domain: 'valves', exclusive: 'as' },
  { id: 'as-severe', label: 'Estenosis aórtica severa', domain: 'valves', exclusive: 'as' },
  {
    id: 'mr-none',
    label: 'Sin insuficiencia mitral significativa',
    domain: 'valves',
    exclusive: 'mr',
  },
  { id: 'mr-mild', label: 'Insuficiencia mitral leve', domain: 'valves', exclusive: 'mr' },
  { id: 'mr-moderate', label: 'Insuficiencia mitral moderada', domain: 'valves', exclusive: 'mr' },
  { id: 'mr-severe', label: 'Insuficiencia mitral severa', domain: 'valves', exclusive: 'mr' },
  { id: 'mvp', label: 'Prolapso mitral', domain: 'valves' },
  // graded like the MR, without a «none» item: AR exists only in its own case, so no other case's expected set changes
  { id: 'ar-mild', label: 'Insuficiencia aórtica leve', domain: 'valves', exclusive: 'ar' },
  { id: 'ar-moderate', label: 'Insuficiencia aórtica moderada', domain: 'valves', exclusive: 'ar' },
  { id: 'ar-severe', label: 'Insuficiencia aórtica severa', domain: 'valves', exclusive: 'ar' },
  {
    id: 'ms-present',
    label: 'Estenosis mitral severa (AVM ≤ 1,5 cm²)',
    reportLabel: 'Estenosis mitral severa',
    domain: 'valves',
  },
  { id: 'rv-dilated', label: 'Ventrículo derecho dilatado', domain: 'right' },
  {
    id: 'rv-dysfunction',
    label: 'Disfunción sistólica del VD (TAPSE ≤ 1,7 cm)',
    reportLabel: 'Disfunción sistólica del VD',
    domain: 'right',
  },
  {
    id: 'ph-probable',
    label: 'Hallazgos ecográficos sugestivos de hipertensión pulmonar',
    domain: 'right',
  },
  { id: 'tr-significant', label: 'Insuficiencia tricuspídea moderada o mayor', domain: 'right' },
  {
    id: 'la-dilated',
    label: 'Aurícula izquierda dilatada (> 34 mL/m²)',
    reportLabel: 'Aurícula izquierda dilatada',
    domain: 'atria',
  },
  { id: 'effusion', label: 'Derrame pericárdico', domain: 'pericardium' },
  { id: 'tamponade', label: 'Signos de taponamiento', domain: 'pericardium' },
  { id: 'af', label: 'Fibrilación auricular', domain: 'rhythm-diastole' },
  {
    id: 'diastolic-dysfunction',
    label: 'Disfunción diastólica',
    domain: 'rhythm-diastole',
  },
  // the filling pressure is concluded with the algorithm of the case's rhythm (`assessDiastolic`: sinus or AF, ASE 2025),
  // and the sheet is the same for every case: a label naming one algorithm («algoritmo FA») was the expected answer of
  // three sinus-rhythm cases (HFrEF, severe AS, MVP), and would name the rhythm, itself a finding, if it followed the case
  {
    id: 'filling-pressure-elevated',
    label: 'Presión de llenado izquierda elevada',
    domain: 'rhythm-diastole',
    exclusive: 'filling-pressure',
  },
  {
    id: 'filling-pressure-indeterminate',
    label: 'Presión de llenado izquierda indeterminada',
    domain: 'rhythm-diastole',
    exclusive: 'filling-pressure',
  },
];

export function getFinding(id: string): Finding | undefined {
  return FINDINGS.find((f) => f.id === id);
}

/** What the aortic stenosis grading reads from the truth: the forward stroke volume index is the flow. */
export function aorticStenosisInput(t: StructuredEchoTruth) {
  const av = t.aorticValve;
  return {
    vmaxMps: av.vmaxMps,
    meanGradientMmHg: av.meanGradientMmHg,
    avaCm2: av.continuityAvaCm2,
    strokeVolumeIndexMlM2: t.lvot.strokeVolumeMl / t.bsaM2,
    efPct: t.lv.efPct,
    velocityRatio: av.velocityRatio,
  };
}

function isAsymmetricSeptalHypertrophy(t: StructuredEchoTruth): boolean {
  return t.lv.ivsdCm >= 1.5 && t.lv.ivsdCm / Math.max(0.5, t.lv.lvpwdCm) >= 1.3;
}

function lvMassIndexGm2(t: StructuredEchoTruth): number {
  return lvMassDevereuxG(t.lv.eddCm, t.lv.ivsdCm, t.lv.lvpwdCm) / t.bsaM2;
}

/** Expected findings for a case, derived from its structured truth with the thresholds of the guidelines used in the app. */
export function expectedFindings(t: StructuredEchoTruth): string[] {
  const out = new Set<string>();
  // the lower normal limit is 52 % in men and 54 % in women (ASE/EACVI 2015)
  out.add(`ef-${efCategory(t.lv.efPct, t.sex)}`);
  // the upper limits of the reference ranges for the patient's sex (decision 175): EDV index 74 (men) or 61 (women)
  // mL/m², end-diastolic diameter 5.8 or 5.2 cm; the male limits applied to everyone
  const edviHigh = t.sex === 'female' ? 61 : 74;
  if (t.lv.edvMl / t.bsaM2 > edviHigh || rangeFlag('lv-edd', t.sex, t.lv.eddCm) === 'high')
    out.add('lv-dilated');
  if (isAsymmetricSeptalHypertrophy(t)) out.add('asymmetric-septal-hypertrophy');
  // ASE/EACVI 2015 chamber quantification: LVH by indexed Devereux LV mass (> 115 g/m² men, > 95 g/m² women)
  else if (rangeFlag('lv-mass-index', t.sex, lvMassIndexGm2(t)) === 'high') out.add('lvh');
  if (t.wallMotion.abnormalSegments.length) out.add('rwma');
  if (t.lvot.peakGradientMmHg >= 30) out.add('lvot-obstruction');
  // integrative grading (valveGrading.ts): the flow decides a discordant stenosis, and two of three criteria the regurgitation
  out.add(`as-${gradeAorticStenosis(aorticStenosisInput(t)).grade}`);
  const mr = t.regurgitation.mr;
  out.add(`mr-${mr ? gradeMitralRegurgitation(mr) : 'none'}`);
  if (t.mitral.prolapse) out.add('mvp');
  if (t.regurgitation.ar) out.add(`ar-${gradeAorticRegurgitation(t.regurgitation.ar)}`);
  if (t.mitral.effectiveAreaCm2 <= 1.5 && t.mitral.decelerationTimeMs >= 350) out.add('ms-present');
  if (t.rv.basalDiameterCm >= 4.1) out.add('rv-dilated');
  if (t.rightHeart.tapseCm <= 1.7) out.add('rv-dysfunction');
  if (modelPulmonaryAssessment(t).suggestive) out.add('ph-probable');
  if ((t.regurgitation.tr?.eroaCm2 ?? 0) >= 0.2) out.add('tr-significant');
  if (t.la.volumeIndexMlM2 > 34) out.add('la-dilated');
  if (t.pericardium.effusionCm > 0) out.add('effusion');
  if (t.pericardium.tamponade > 0.3) out.add('tamponade');
  if (t.rhythm === 'atrial-fibrillation') out.add('af');
  const diastolic = modelDiastolicAssessment(t);
  if (diastolic.dysfunctionPresent) out.add('diastolic-dysfunction');
  if (diastolic.fillingPressure === 'elevated') out.add('filling-pressure-elevated');
  if (diastolic.fillingPressure === 'indeterminate') out.add('filling-pressure-indeterminate');
  // a study with only the "normal/none" statements is a normal study
  const abnormal = [...out].filter((id) => !['ef-normal', 'as-none', 'mr-none'].includes(id));
  if (abnormal.length === 0) out.add('normal-study');
  return [...out];
}

export interface ImpressionScore {
  score: number; // 0..100 (F1)
  correct: string[];
  missed: string[];
  wrong: string[];
}

/** F1 between the learner's selection and the expected findings; "normal/none" statements count like any other. */
export function scoreImpression(
  selected: readonly string[],
  expected: readonly string[],
): ImpressionScore {
  const sel = new Set(selected);
  const exp = new Set(expected);
  // Older selections could include both the generic finding and its specific subtype.
  if (exp.has('asymmetric-septal-hypertrophy') && sel.has('asymmetric-septal-hypertrophy')) sel.delete('lvh');
  const correct = [...sel].filter((id) => exp.has(id));
  const wrong = [...sel].filter((id) => !exp.has(id));
  const missed = [...exp].filter((id) => !sel.has(id));
  if (exp.size === 0) return { score: sel.size === 0 ? 100 : 0, correct, missed, wrong };
  const precision = sel.size ? correct.length / sel.size : 0;
  const recall = correct.length / exp.size;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return { score: Math.round(f1 * 100), correct, missed, wrong };
}

type Cut = readonly ['>' | '≥' | '<' | '≤', number];
const holds = (x: number, [op, c]: Cut) =>
  op === '>' ? x > c : op === '≥' ? x >= c : op === '<' ? x < c : x <= c;
const es = (x: number | string) => String(x).replace('.', ',');
/**
 * x with d decimals, one or two more when the rounded number would land on a cut x is not on, or on its other side
 * (EDVi 73.5 against > 74 reads «73,5», not «74»), as formatFlaggedReportValue does for the report.
 */
function num(x: number, d: number, ...cuts: Cut[]): string {
  const hides = (f: string) =>
    cuts.some((c) => holds(Number(f), c) !== holds(x, c) || (Number(f) === c[1] && x !== c[1]));
  let f = x.toFixed(d);
  for (let k = 1; k <= 2 && hides(f); k++) f = x.toFixed(d + k);
  return es(f);
}
/** « → yes» when the finding holds, « → no» when it does not. */
const then = (holds: boolean, yes: string, no: string) => ` → ${holds ? yes : no}`;
const GRADE_WORD = { none: 'sin estenosis', mild: 'leve', moderate: 'moderada', severe: 'severa' } as const;
const VERDICT = { elevated: 'elevada', normal: 'normal', indeterminate: 'indeterminada', 'not-assessed': 'no valorada' };
const AF_CRITERION: Record<string, string> = {
  'mitral-e': 'E ≥ 1 m/s',
  'septal-e-over-e-prime': 'E/e′ septal > 11',
  'tr-or-pasp': 'IT > 2,8 m/s o PSVD > 35',
  'deceleration-time': 'TD ≤ 160 ms',
};

/** The three ASE 2017 criteria of a regurgitation, counted with the comparisons of valveGrading.ts. */
function regurgitationBasis(
  m: { eroaCm2: number; regurgitantVolumeMl: number; regurgitantFractionPct: number },
  grade: 'none' | 'mild' | 'moderate' | 'severe',
  severeEroa: number,
  mildEroa: number,
  severeVolume = 60,
): string {
  if (grade === 'none') return `ORE ${num(m.eroaCm2, 2, ['<', 0.1])} cm² (< 0,10: trivial)`;
  const vals = `ORE ${num(m.eroaCm2, 2, ['≥', severeEroa], ['<', mildEroa])} cm² · VR ${num(m.regurgitantVolumeMl, 0, ['≥', severeVolume], ['<', 30])} mL · FR ${num(m.regurgitantFractionPct, 0, ['≥', 50], ['<', 30])} %`;
  const nS = Number(m.eroaCm2 >= severeEroa) + Number(m.regurgitantVolumeMl >= severeVolume) + Number(m.regurgitantFractionPct >= 50);
  const nM = Number(m.eroaCm2 < mildEroa) + Number(m.regurgitantVolumeMl < 30) + Number(m.regurgitantFractionPct < 30);
  const why =
    grade === 'severe' ? `${nS} de 3 severos` : grade === 'mild' ? `${nM} de 3 leves` : `${nS} de 3 severos · ${nM} de 3 leves`;
  return `${vals}: ${why} → ${GRADE_WORD[grade]}`;
}

/**
 * Why a finding is or is not expected, in one short line of model values and the cut-off that decided (shown under a
 * missed or wrongly ticked item once the impression is corrected). Built from the predicates `expectedFindings` uses, so
 * it never contradicts the key; a value that rounds onto the other side of its cut-off gets one or two more decimals.
 * Null where no single value decides: tamponade, AF, prolapse and the normal study.
 */
export function findingBasis(id: string, t: StructuredEchoTruth): string | null {
  const female = t.sex === 'female';
  if (id.startsWith('ef-')) {
    const lln = female ? 54 : 52;
    const word = { normal: 'normal', mild: 'leve', moderate: 'moderada', severe: 'severa' }[efCategory(t.lv.efPct, t.sex)];
    return `FEVI ${num(t.lv.efPct, 0, ['≥', lln], ['≥', 41], ['≥', 30])} % (normal ≥ ${lln}; leve ≥ 41; moderada ≥ 30) → ${word}`;
  }
  if (id === 'lv-dilated') {
    const vi = female ? 61 : 74;
    const dd = female ? 5.2 : 5.8;
    const dilated = t.lv.edvMl / t.bsaM2 > vi || rangeFlag('lv-edd', t.sex, t.lv.eddCm) === 'high';
    return `VTDVI ${num(t.lv.edvMl / t.bsaM2, 0, ['>', vi])} mL/m² (> ${vi}) · DTDVI ${num(t.lv.eddCm, 1, ['>', dd])} cm (> ${es(dd)})${then(dilated, 'dilatado', 'normal')}`;
  }
  if (id === 'lvh') {
    const lim = NORMAL_RANGES['lv-mass-index']![t.sex].high!;
    const imvi = lvMassIndexGm2(t);
    const val = `IMVI ${num(imvi, 0, ['>', lim])} g/m² (> ${lim})`;
    if (isAsymmetricSeptalHypertrophy(t)) {
      const ratio = t.lv.ivsdCm / Math.max(0.5, t.lv.lvpwdCm);
      return `${val} · SIV/PP ${num(ratio, 1, ['≥', 1.3])} → hipertrofia septal asimétrica`;
    }
    return `${val}${then(imvi > lim, 'HVI', 'normal')}`;
  }
  if (id === 'asymmetric-septal-hypertrophy') {
    const ratio = t.lv.ivsdCm / Math.max(0.5, t.lv.lvpwdCm);
    const asym = isAsymmetricSeptalHypertrophy(t);
    return `SIV ${num(t.lv.ivsdCm, 1, ['≥', 1.5])} cm (≥ 1,5) · SIV/PP ${num(ratio, 1, ['≥', 1.3])} (≥ 1,3)${then(asym, 'asimétrica', 'no asimétrica')}`;
  }
  if (id === 'rwma') {
    const w = t.wallMotion;
    const index = `índice ${num(w.wmsi, 2)}`;
    if (w.abnormalSegments.length) return `${w.abnormalSegments.length} segmentos alterados (${index})`;
    return w.wmsi > 1 ? `Hipocinesia global, no segmentaria (${index})` : 'Motilidad segmentaria normal';
  }
  if (id === 'lvot-obstruction')
    return `Gradiente pico TSVI ${num(t.lvot.peakGradientMmHg, 0, ['≥', 30])} mmHg (≥ 30)${then(t.lvot.peakGradientMmHg >= 30, 'obstrucción', 'sin obstrucción')}`;
  if (id.startsWith('as-')) {
    const a = t.aorticValve;
    const R = AORTIC_STENOSIS_RULES;
    const g = gradeAorticStenosis(aorticStenosisInput(t));
    const vals = `Vmax ${num(a.vmaxMps, 2, ['≥', R.severeVmax.value], ['≥', R.moderateVmax.value.lo], ['≥', MILD_AS_MIN_VMAX_MPS])} m/s · GM ${num(a.meanGradientMmHg, 0, ['≥', R.severeMeanGradient.value], ['≥', R.moderateMeanGradient.value.lo])} mmHg · AVA ${num(a.continuityAvaCm2, 2, ['≤', R.severeAva.value], ['≤', R.moderateAva.value.hi], ['>', 2])} cm²`;
    if (g.pattern === 'high-gradient') return `${vals} (severa: ≥ 4 m/s o ≥ 40 mmHg)`;
    if (g.pattern) {
      const svi = t.lvot.strokeVolumeMl / t.bsaM2;
      const flow = svi < LOW_FLOW_SVI_ML_M2 ? 'bajo flujo' : 'flujo normal';
      return `${vals} · VSi ${num(svi, 0, ['<', LOW_FLOW_SVI_ML_M2])} mL/m²: ${GRADE_WORD[g.grade]}, ${flow}`;
    }
    if (g.grade === 'moderate') return `${vals} (moderada: 3–3,9 m/s o 20–39 mmHg)`;
    if (g.grade === 'mild') return `${vals} (leve: 2,6–2,9 m/s)`;
    if (a.vmaxMps >= MILD_AS_MIN_VMAX_MPS) return `${vals} (alto flujo sin estenosis: AVA > 2,0 cm²)`;
    return `${vals} (estenosis: Vmax ≥ 2,6)`;
  }
  if (id.startsWith('mr-')) {
    const m = t.regurgitation.mr;
    if (!m) return 'Sin chorro de IM';
    const severe = mitralSevereThresholds(m);
    return regurgitationBasis(m, gradeMitralRegurgitation(m), severe.eroaCm2, 0.2, severe.regurgitantVolumeMl);
  }
  if (id.startsWith('ar-')) {
    const m = t.regurgitation.ar;
    return m ? regurgitationBasis(m, gradeAorticRegurgitation(m), 0.3, 0.1) : 'Sin chorro de IAo';
  }
  if (id === 'ms-present') {
    const small = t.mitral.effectiveAreaCm2 <= 1.5;
    const area = `AVM ${num(t.mitral.effectiveAreaCm2, 2, ['≤', 1.5])} cm² (≤ 1,5)`;
    const dt = small ? ` · TD ${num(t.mitral.decelerationTimeMs, 0, ['≥', 350])} ms (≥ 350)` : '';
    return `${area}${dt}${then(small && t.mitral.decelerationTimeMs >= 350, 'severa', 'no severa')}`;
  }
  if (id === 'rv-dilated')
    return `Diámetro basal VD ${num(t.rv.basalDiameterCm, 1, ['≥', 4.1])} cm (≥ 4,1)${then(t.rv.basalDiameterCm >= 4.1, 'dilatado', 'normal')}`;
  if (id === 'rv-dysfunction')
    return `TAPSE ${num(t.rightHeart.tapseCm, 1, ['≤', 1.7])} cm (≤ 1,7)${then(t.rightHeart.tapseCm <= 1.7, 'disfunción', 'normal')}`;
  if (id === 'ph-probable') {
    const p = modelPulmonaryAssessment(t);
    const tr = t.rightHeart.trVmaxMps;
    if (!p.applicable || tr === null) return 'IT no valorable';
    const signs = p.adjunctiveSigns.map((x) => (x === 'dilated-ivc' ? ' · VCI dilatada' : ' · VD dilatado'));
    return `IT ${num(tr, 2, ['≥', 2.9], ['≥', 2.8])} m/s (≥ 2,9; o ≥ 2,8 con 2 signos)${signs.join('')}${then(p.suggestive, 'sugestiva', 'no sugestiva')}`;
  }
  if (id === 'tr-significant') {
    const tr = t.regurgitation.tr;
    return tr
      ? `ORE IT ${num(tr.eroaCm2, 2, ['≥', 0.2])} cm² (≥ 0,20)${then(tr.eroaCm2 >= 0.2, 'significativa', 'no significativa')}`
      : 'Sin chorro de IT';
  }
  if (id === 'la-dilated')
    return `IVAI ${num(t.la.volumeIndexMlM2, 0, ['>', 34])} mL/m² (> 34)${then(t.la.volumeIndexMlM2 > 34, 'dilatada', 'normal')}`;
  if (id === 'effusion')
    return t.pericardium.effusionCm > 0 ? `Derrame ${num(t.pericardium.effusionCm, 1)} cm` : 'Sin derrame';
  if (id !== 'diastolic-dysfunction' && !id.startsWith('filling-pressure-')) return null;

  const d = modelDiastolicAssessment(t);
  if (d.exclusion) return `No aplica: ${d.exclusion}`;
  const ePeakMps = t.mitral.ePeakEndExpiratoryMps ?? t.mitral.ePeakMps;
  if (id === 'diastolic-dysfunction') {
    // ASE 2025 Figure 2: myocardial disease is dysfunction; otherwise 1 marker with reduced e′, 2 with a normal one
    const lim = annularRelaxationLimits(t.ageYears);
    const ePrime = `e′ ${d.reducedRelaxation ? 'reducida' : 'normal'} ${num(t.mitral.ePrimeSeptalCmps, 1, ['<', lim.septal])}/${num(t.mitral.ePrimeLateralCmps, 1, ['<', lim.lateral])} cm/s`;
    const verdict = then(d.dysfunctionPresent, 'disfunción', 'normal');
    const myo = modelMyocardialDisease(t);
    if (myo) return `${ePrime} · ${myo}${verdict}`;
    const avg = (t.mitral.ePrimeSeptalCmps + t.mitral.ePrimeLateralCmps) / 2;
    const value: Record<string, string> = {
      'average-e-over-e-prime': `E/e′ ${num((100 * ePeakMps) / avg, 1, ['>', 14])}`,
      'mitral-e-over-a': `E/A ${num(t.mitral.eOverA ?? 0, 1, ['≤', 0.8], ['≥', 2])}`,
      'la-volume': `IVAI ${num(t.la.volumeIndexMlM2, 0, ['>', 34])}`,
      'la-reservoir-strain': 'strain AI',
    };
    const found = d.dysfunctionMarkers.map((x) => value[x] ?? x);
    const markers = `${found.length} de ${d.reducedRelaxation ? 1 : 2} marcadores${found.length ? ` (${found.join(', ')})` : ''}`;
    return `${ePrime} · ${markers}${modelLaSizeReliable(t) ? '' : ' · IVAI no válida (IM)'}${verdict}`;
  }
  const verdict = VERDICT[d.fillingPressure];
  if (t.rhythm === 'atrial-fibrillation')
    return `${d.pressureEvidence.map((x) => AF_CRITERION[x] ?? x).join(' · ') || 'Ningún criterio FA'} → ${verdict}`;
  const ee = (100 * ePeakMps) / ((t.mitral.ePrimeSeptalCmps + t.mitral.ePrimeLateralCmps) / 2);
  const tr = t.rightHeart.trVmaxMps;
  const pasp = t.rightHeart.rvspMmHg;
  const core = ['reduced-relaxation', 'average-e-over-e-prime', 'tr-or-pasp'];
  const positive = d.pressureEvidence.filter(x => core.includes(x)).length;
  const parts = [
    d.reducedRelaxation ? 'e′ reducida' : 'e′ normal',
    `E/e′ ${num(ee, 1, ['≥', 14])}`,
    pasp !== null ? `PSAP ${num(pasp, 0, ['≥', 35])}` :
      tr !== null ? `IT ${num(tr, 2, ['≥', 2.8])}` : 'IT ausente',
  ];
  if (!d.dysfunctionPresent) return `${parts.join(' · ')} · sin disfunción → ${verdict}`;
  if (d.pressureEvidence.includes('la-volume')) parts.push(`IVAI ${num(t.la.volumeIndexMlM2, 0, ['>', 34])}`);
  else if (d.pressureEvidence.includes('pulmonary-vein-sd')) parts.push('S/D ≤ 0,67');
  else if (d.pressureEvidence.includes('ivrt')) parts.push('TRIV ≤ 70');
  return `${parts.join(' · ')}: ${positive} de ${pasp !== null || tr !== null ? 3 : 2} positivos → ${verdict}`;
}

/**
 * The basis shown under a finding once corrected: under a missed item, or a wrongly ticked one whose group has no missed
 * item (the reason is shown once per group). A «Sin …» item the learner left blank, group and all, stays silent.
 */
export function correctionBasis(
  id: string,
  selected: readonly string[],
  expected: readonly string[],
  t: StructuredEchoTruth,
): string | null {
  const f = getFinding(id);
  if (!f) return null;
  if (id === 'lvh' && expected.includes('asymmetric-septal-hypertrophy'))
    return selected.includes('lvh') && !selected.includes('asymmetric-septal-hypertrophy') ? findingBasis(id, t) : null;
  const checked = selected.includes(id);
  const isExpected = expected.includes(id);
  if (checked === isExpected) return null;
  const group = f.exclusive ? FINDINGS.filter((g) => g.exclusive === f.exclusive) : [f];
  if (!checked && id.endsWith('-none') && !group.some((g) => selected.includes(g.id))) return null;
  if (checked && group.some((g) => !selected.includes(g.id) && expected.includes(g.id))) return null;
  return findingBasis(id, t);
}
