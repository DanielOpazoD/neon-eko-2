import { PISA_SEVERE } from '@/clinical/pisa';
import { DIASTOLIC_RULES, RIGHT_HEART_RULES } from '@/clinical/reference-values';
/**
 * Normal ranges of the protocol's measurements by sex (decision 175), for the report and the impression. Values from the
 * chamber quantification recommendations (`ase-eacvi-chamber-2015`: 2D linear LV dimensions, wall thickness, biplane
 * volumes, LA diameter, sinus of Valsalva, RV basal diameter) and the diastolic and right-heart ones
 * (`ase-diastolic-2025`, `ase-right-heart-2025`: e′, TR velocity, TAPSE, IVC). A bound left out is not a criterion.
 * The report's derived values (FEVI, IVAI, E/e′, PSVD, CAF) take their range here under their derived id.
 */
export type Sex = 'male' | 'female';

export interface NormalRange {
  low?: number;
  high?: number;
  /** When true, values equal to `low` are flagged low (`value <= low`, range text `> low`). */
  lowExclusive?: boolean;
  /** When true, values equal to `high` are flagged high (`value >= high`, range text `< high`). */
  highExclusive?: boolean;
  referenceId: string;
  /** Decimals the range text keeps, when the guideline writes the limit with them («≤ 1,0»). */
  decimals?: number;
}

const same = (r: NormalRange): Record<Sex, NormalRange> => ({ male: r, female: r });
const CHAMBER = 'ase-eacvi-chamber-2015';
const AS = 'ase-eacvi-aortic-stenosis-2017';

export const NORMAL_RANGES: Readonly<Record<string, Record<Sex, NormalRange>>> = {
  'lv-edd': {
    male: { low: 4.2, high: 5.8, referenceId: CHAMBER },
    female: { low: 3.8, high: 5.2, referenceId: CHAMBER },
  },
  'lv-esd': {
    male: { low: 2.5, high: 4.0, referenceId: CHAMBER },
    female: { low: 2.2, high: 3.5, referenceId: CHAMBER },
  },
  ivsd: {
    male: { low: 0.6, high: 1.0, referenceId: CHAMBER },
    female: { low: 0.6, high: 0.9, referenceId: CHAMBER },
  },
  lvpwd: {
    male: { low: 0.6, high: 1.0, referenceId: CHAMBER },
    female: { low: 0.6, high: 0.9, referenceId: CHAMBER },
  },
  'la-ap': {
    male: { low: 3.0, high: 4.0, referenceId: CHAMBER },
    female: { low: 2.7, high: 3.8, referenceId: CHAMBER },
  },
  'lv-edv-simpson': {
    male: { low: 62, high: 150, referenceId: CHAMBER },
    female: { low: 46, high: 106, referenceId: CHAMBER },
  },
  'lv-esv-simpson': {
    male: { low: 21, high: 61, referenceId: CHAMBER },
    female: { low: 14, high: 42, referenceId: CHAMBER },
  },
  // ASE/EACVI 2015 chamber quantification: LV end-diastolic volume index (mL/m²)
  'lv-edv-index': {
    male: { low: 34, high: 74, referenceId: CHAMBER },
    female: { low: 29, high: 61, referenceId: CHAMBER },
  },
  'lv-esv-index': {
    male: { low: 11, high: 31, referenceId: CHAMBER },
    female: { low: 8, high: 24, referenceId: CHAMBER },
  },
  'lv-rwt': same({ high: 0.42, referenceId: CHAMBER }),
  'sv-index': same({ low: 35, referenceId: AS }),
  // Ancillary Doppler ratio, outside the ASE 2025 LAP algorithm.
  'e-vp': same({ high: 2.5, highExclusive: true, referenceId: 'ase-diastolic-2016' }),
  // mean + 2 SD of the sinus of Valsalva (3.4 ± 0.3 cm in men, 3.0 ± 0.3 cm in women)
  'aortic-root': {
    male: { high: 4.0, referenceId: CHAMBER },
    female: { high: 3.6, referenceId: CHAMBER },
  },
  'rv-mid': same({ high: 3.5, referenceId: CHAMBER }),
  'rv-long': same({ high: 8.3, referenceId: CHAMBER }),
  epss: same({ high: 0.7, highExclusive: true, referenceId: 'ase-tte-2019' }),
  'mva-planimetry': same({ low: 1.5, lowExclusive: true, referenceId: 'ase-rheumatic-2023' }),
  'rv-basal': same({ high: 4.1, highExclusive: true, referenceId: 'ase-right-heart-2025' }),
  tapse: same({ low: 1.7, lowExclusive: true, referenceId: 'ase-right-heart-2025' }),
  // lateral MAPSE under 1.0 cm is abnormal (Hu 2013); under 0.8 cm suggests an EF under 50 % (Matos 2012)
  mapse: same({ low: 1.0, referenceId: CHAMBER }),
  'ivc-diameter': same({ high: 2.1, referenceId: 'ase-right-heart-2025' }),
  'e-prime-septal': same({
    low: DIASTOLIC_RULES.septalEPrimeAbnormal.value,
    referenceId: 'ase-diastolic-2025',
  }),
  'e-prime-lateral': same({
    low: DIASTOLIC_RULES.lateralEPrimeAbnormal.value,
    referenceId: 'ase-diastolic-2025',
  }),
  'tr-vmax': same({ high: 2.8, highExclusive: true, referenceId: 'ase-right-heart-2025' }),
  // colour M-mode Vp > 50 cm/s is normal (Nagueh 2009, Garcia 1998); the 2025 algorithm does not use Vp, so it is
  // filed under the current diastolic document. The model's Vp is 6·e′ septal: 66 normal, 24 HFrEF, 30-36 in the
  // cases with a reduced e′
  'cmm-vp': same({ low: 50, referenceId: 'ase-diastolic-2025' }),
  // Derived values and the right-heart systolic indices. A perfect study flags exactly the cases expecting the finding:
  // FEVI in HFrEF 29 % and RWMA 46 %; IMVI in the three 'lvh' cases (severe AS 130, severe AR 129, MVP 102 g/m²) and
  // HOCM (143 g/m²); IVAI in the five 'la-dilated' cases (37-60 mL/m²); PSVD, and the RVOT acceleration time
  // (71-100 ms), in the 'ph-probable' ones; S′ in the two 'rv-dysfunction' ones (9 and 7 cm/s).
  'ef-simpson': {
    male: { low: 52, referenceId: CHAMBER },
    female: { low: 54, referenceId: CHAMBER },
  },
  'lv-mass-index': {
    male: { high: 115, referenceId: CHAMBER },
    female: { high: 95, referenceId: CHAMBER },
  },
  'la-volume-index': same({ high: 34, referenceId: CHAMBER }),
  // Wave 50 uses strict single-site cutoffs (>15 septal, >13 lateral) and
  // the inclusive Figure 3 cutoff for the average (≥14).
  'e-eprime': same({ high: 14, highExclusive: true, referenceId: 'ase-diastolic-2025' }),
  'e-eprime-septal': same({ high: 15, referenceId: 'ase-diastolic-2025' }),
  'e-eprime-lateral': same({ high: 13, referenceId: 'ase-diastolic-2025' }),
  'pv-ar-minus-a': same({ high: 30, referenceId: 'ase-diastolic-2025' }),
  // In the absence of outflow obstruction, RVSP estimates PASP.
  pasp: same({ high: 34, referenceId: 'ase-right-heart-2025' }),
  rvsp: same({ high: 34, referenceId: 'ase-right-heart-2025' }),
  // RV/LV basal ratio in A4C > 1.0 (ESC/ERS 2022 PH sign): calipers on the rendered A4C at ED read PH 1.24, the other
  // nine 0.53-0.87 (MS)
  'rv-lv-basal-ratio': same({ high: 1.0, referenceId: 'ase-right-heart-2025', decimals: 1 }),
  'rv-fac': same({ low: RIGHT_HEART_RULES.facAbnormal.value, lowExclusive: true, referenceId: 'ase-right-heart-2025' }),
  'rv-s-prime': same({ low: RIGHT_HEART_RULES.sPrimeAbnormal.value, lowExclusive: true, referenceId: 'ase-right-heart-2025' }),
  // ≤ 105 ms is a pulmonary hypertension sign (ESC/ERS 2022, ASE 2025)
  'rvot-acceleration-time': same({ low: 105, lowExclusive: true, referenceId: 'ase-right-heart-2025' }),
  // RA area < 19 cm² (A4C, end-systole; ASE 2025 right heart): PH reads 22.7, the other nine 15.1-18.9
  'ra-area': same({ high: 19, highExclusive: true, referenceId: 'ase-right-heart-2025' }),
  // Valve and LVOT values: the guideline severity cut-offs, not population normals. A perfect study flags only AS,
  // MS and HOCM. The Vmax limit is SCLEROSIS_MAX_VMAX_MPS (valveGrading.ts imports this file, so it stays a literal);
  // exclusive bounds render `< 20`, `< 5`, `< 30`, `> 1,5`, `> 0,5` so values on the cut-off flag directly.
  'tr-eroa-pisa': same({ high: PISA_SEVERE.tr.eroaCm2, highExclusive: true, decimals: 2, referenceId: 'ase-scmr-regurgitation-2017' }),
  'tr-rvol-pisa': same({ high: PISA_SEVERE.tr.rvolMl, highExclusive: true, referenceId: 'ase-scmr-regurgitation-2017' }),
  'ar-eroa-pisa': same({ high: PISA_SEVERE.ar.eroaCm2, highExclusive: true, decimals: 2, referenceId: 'ase-scmr-regurgitation-2017' }),
  'ar-rvol-pisa': same({ high: PISA_SEVERE.ar.rvolMl, highExclusive: true, referenceId: 'ase-scmr-regurgitation-2017' }),
  'av-vmax': same({ high: 2.5, referenceId: AS }),
  'av-mean-gradient': same({ high: 20, highExclusive: true, referenceId: AS }),
  'ava-continuity': same({ low: 1.5, lowExclusive: true, referenceId: AS }),
  'velocity-ratio': same({ low: 0.5, lowExclusive: true, referenceId: AS }),
  'mva-pht': same({ low: 1.5, lowExclusive: true, referenceId: 'ase-rheumatic-2023' }),
  'mitral-mean-gradient': same({ high: 5, highExclusive: true, referenceId: 'ase-rheumatic-2023' }),
  // LVOT obstruction ≥ 30 mmHg at rest; 4 × 2.73² = 29.8 < 30 and 4 × 2.74² = 30.03 ≥ 30, so the velocity row
  // («< 2,74») and the gradient row («< 30») pill from the same beat
  'lvot-peak-velocity': same({ high: 2.74, highExclusive: true, referenceId: 'ase-hcm-2022' }),
  'lvot-dynamic-gradient': same({ high: 30, highExclusive: true, referenceId: 'ase-hcm-2022' }),
  // mitral E respiratory fall: > 25 % sensitive, > 30 % specific for tamponade; the model gives 35 % there, 16 % elsewhere
  'mitral-e-variation': same({ high: 25, referenceId: 'ase-tte-2019' }),
  // tricuspid E inspiratory rise: > 60 % supports tamponade (ASE pericardial / TTE 2019); model gives 68 % there, 20 % normal
  'tricuspid-e-variation': same({ high: 60, referenceId: 'ase-tte-2019' }),
};

/** ASE 2025 Table 6 uses strict '<' limits by age. Without age use its all-age Key Point 2 limits.
 * This differs deliberately from the inclusive all-age cutoffs drawn in Figure 2.
 */
export function annularRelaxationLimits(ageYears?: number) {
  if (ageYears !== undefined && Number.isFinite(ageYears) && ageYears > 0 && ageYears < 40)
    return { septal: 7, lateral: 10, average: 9 };
  if (ageYears !== undefined && Number.isFinite(ageYears) && ageYears >= 40 && ageYears <= 65)
    return { septal: 6, lateral: 8, average: 7 };
  return {
    septal: DIASTOLIC_RULES.septalEPrimeAbnormal.value,
    lateral: DIASTOLIC_RULES.lateralEPrimeAbnormal.value,
    average: 6.5,
  };
}

function rangeFor(id: string, sex: Sex, ageYears?: number): NormalRange | undefined {
  const base = NORMAL_RANGES[id]?.[sex];
  if (id === 'e-prime-septal') return { ...base!, low: annularRelaxationLimits(ageYears).septal };
  if (id === 'e-prime-lateral') return { ...base!, low: annularRelaxationLimits(ageYears).lateral };
  return base;
}

/** Where a value sits against the normal range of a measurement for a sex; null when the measurement has none. */
export function rangeFlag(
  id: string,
  sex: Sex,
  value: number,
  ageYears?: number,
): 'low' | 'normal' | 'high' | null {
  const r = rangeFor(id, sex, ageYears);
  if (!r) return null;
  if (r.low !== undefined && (r.lowExclusive ? value <= r.low : value < r.low)) return 'low';
  if (r.high !== undefined && (r.highExclusive ? value >= r.high : value > r.high)) return 'high';
  return 'normal';
}

/** The range as the report prints it: «3,8–5,2», «< 4,1», «< 20», «> 1,7», «> 1,5»; null without a range. */
export function rangeText(id: string, sex: Sex, ageYears?: number): string | null {
  const r = rangeFor(id, sex, ageYears);
  if (!r) return null;
  const f = (v: number) =>
    v.toLocaleString('es-ES', { minimumFractionDigits: r.decimals ?? 0, maximumFractionDigits: Math.max(2, r.decimals ?? 0) });
  if (r.low !== undefined && r.high !== undefined) return `${f(r.low)}–${f(r.high)}`;
  if (r.high !== undefined) return `${r.highExclusive ? '<' : '≤'} ${f(r.high)}`;
  return `${r.lowExclusive ? '>' : '≥'} ${f(r.low!)}`;
}
