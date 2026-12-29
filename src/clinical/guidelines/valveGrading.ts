import { AORTIC_STENOSIS_RULES } from '@/clinical/reference-values';
import { rangeFlag, type Sex } from './normalRanges';

/**
 * Integrative grading of the valve lesions the cases model (ASE/EACVI 2017: Baumgartner for aortic stenosis, Zoghbi for
 * native valvular regurgitation). The report and the expected findings each graded on their own, and on one criterion:
 * aortic stenosis was severe when any single sign was (an AVA of 1.0 alone made it severe whatever the gradient and the
 * flow), and mitral regurgitation followed the orifice alone, so a case with a 64 % regurgitant fraction read moderate.
 */

export type ValveGrade = 'none' | 'mild' | 'moderate' | 'severe';

export interface AorticStenosisInput {
  vmaxMps: number;
  meanGradientMmHg: number;
  /** Continuity-equation valve area (cm²). */
  avaCm2: number;
  /** Forward stroke volume index (mL/m²), the flow the gradients depend on. */
  strokeVolumeIndexMlM2: number;
  efPct: number;
  /** LVOT VTI / aortic VTI (dimensionless index); optional. */
  velocityRatio?: number;
}

export type AorticStenosisPattern =
  | 'high-gradient'
  | 'classic-low-flow-low-gradient'
  | 'paradoxical-low-flow-low-gradient'
  | 'normal-flow-low-gradient'
  | 'low-flow-moderate'
  | null;

export interface AorticStenosisGrade {
  grade: ValveGrade;
  pattern: AorticStenosisPattern;
  /** One sentence, in the report's Spanish, saying why. */
  rationale: string;
}

/** Below 35 mL/m² the flow is low and the gradients underestimate the stenosis (ASE/EACVI 2017). */
export const LOW_FLOW_SVI_ML_M2 = 35;

/** Highest aortic Vmax of sclerosis without stenosis (ASE/EACVI 2017); mild stenosis starts above it. */
export const SCLEROSIS_MAX_VMAX_MPS = 2.5;
export const MILD_AS_MIN_VMAX_MPS = 2.6;

export function gradeAorticStenosis(a: AorticStenosisInput): AorticStenosisGrade {
  const R = AORTIC_STENOSIS_RULES;
  const highGradient =
    a.vmaxMps >= R.severeVmax.value || a.meanGradientMmHg >= R.severeMeanGradient.value;
  if (highGradient)
    return {
      grade: 'severe',
      pattern: 'high-gradient',
      rationale: `Estenosis aórtica severa de alto gradiente (Vmax ≥ ${R.severeVmax.value} m/s o gradiente medio ≥ ${R.severeMeanGradient.value} mmHg).`,
    };
  // discordant: a severe area with a gradient that is not — the flow decides how to read it
  if (a.avaCm2 <= R.severeAva.value) {
    if (a.strokeVolumeIndexMlM2 < LOW_FLOW_SVI_ML_M2) {
      const classic = a.efPct < 50;
      return {
        grade: 'severe',
        pattern: classic ? 'classic-low-flow-low-gradient' : 'paradoxical-low-flow-low-gradient',
        rationale: `AVA ≤ ${R.severeAva.value} cm² con gradiente bajo y bajo flujo (VSi < ${LOW_FLOW_SVI_ML_M2} mL/m²): estenosis severa de bajo flujo y bajo gradiente ${classic ? 'clásica (FEVI < 50 %); confirmar con ecocardiografía de estrés con dobutamina' : 'paradójica (FEVI conservada); confirmar con calcio valvular por TC'}.`,
      };
    }
    return {
      grade: 'moderate',
      pattern: 'normal-flow-low-gradient',
      rationale: `AVA ≤ ${R.severeAva.value} cm² con gradiente bajo y flujo normal: discordancia que suele ser moderada; revisar el diámetro del TSVI y la alineación del CW.`,
    };
  }
  // a moderate area (≤ 1.5 cm²) and index (≤ 0.5) whose gradients low flow keeps under the moderate band: the area and
  // the index are what the flow does not change, so it is moderate (ASE/EACVI 2017 integrates them when gradients and
  // area disagree)
  if (
    a.avaCm2 <= R.moderateAva.value.hi &&
    a.velocityRatio !== undefined &&
    a.velocityRatio <= 0.5 &&
    a.strokeVolumeIndexMlM2 < LOW_FLOW_SVI_ML_M2 &&
    a.vmaxMps < R.moderateVmax.value.lo
  )
    return {
      grade: 'moderate',
      pattern: 'low-flow-moderate',
      rationale: `Estenosis aórtica moderada con gradientes bajos por bajo flujo (AVA ≤ ${R.moderateAva.value.hi} cm², índice adimensional ≤ 0,5, VSi < ${LOW_FLOW_SVI_ML_M2} mL/m²).`,
    };
  if (a.vmaxMps >= R.moderateVmax.value.lo || a.meanGradientMmHg >= R.moderateMeanGradient.value.lo)
    return {
      grade: 'moderate',
      pattern: null,
      rationale: `Estenosis aórtica moderada (Vmax ${R.moderateVmax.value.lo}–${R.moderateVmax.value.hi} m/s o gradiente medio ${R.moderateMeanGradient.value.lo}–${R.moderateMeanGradient.value.hi} mmHg).`,
    };
  // ASE/EACVI 2017 (Baumgartner, Table 3): aortic sclerosis reaches 2.5 m/s, mild stenosis is 2.6–2.9 m/s with a mean
  // gradient under 20 mmHg. High flow across a normal valve (e.g. severe AR, anaemia) can push Vmax above 2.5 m/s with
  // a wide AVA (> 2.0 cm²) and high dimensionless index (> 0.65): return early as high-flow non-stenotic rather than
  // grading mild stenosis or falling through to the 2.0–2.5 m/s sclerosis rationale.
  if (a.vmaxMps >= MILD_AS_MIN_VMAX_MPS) {
    const stenotic =
      !Number.isFinite(a.avaCm2) ||
      a.avaCm2 <= 2.0 ||
      (a.velocityRatio !== undefined && a.velocityRatio <= 0.65);
    if (stenotic)
      return {
        grade: 'mild',
        pattern: null,
        rationale: 'Estenosis aórtica leve (Vmax 2,6–2,9 m/s, gradiente medio < 20 mmHg).',
      };
    return {
      grade: 'none',
      pattern: null,
      rationale: 'Vmax aórtica > 2,5 m/s por flujo aumentado sin estenosis significativa (AVA > 2,0 cm²).',
    };
  }
  if (a.vmaxMps > SCLEROSIS_MAX_VMAX_MPS)
    return {
      grade: 'none',
      pattern: null,
      rationale: 'Vmax aórtica limítrofe, inferior al umbral de estenosis leve de 2,6 m/s.',
    };
  if (a.vmaxMps >= 2.0)
    return {
      grade: 'none',
      pattern: null,
      rationale:
        'Vmax aórtica 2,0–2,5 m/s sin estenosis significativa: esclerosis aórtica o flujo aumentado.',
    };
  return { grade: 'none', pattern: null, rationale: 'Sin estenosis aórtica significativa.' };
}

/** The three quantitative criteria of ASE 2017: the lesion, the volume it lets back and its share of the stroke volume. */
interface RegurgitationQuantities {
  /** Effective regurgitant orifice area (cm²). */
  eroaCm2: number;
  regurgitantVolumeMl: number;
  regurgitantFractionPct: number;
}

export interface MitralRegurgitationInput extends RegurgitationQuantities {
  secondary?: boolean;
  ellipticalOrifice?: boolean;
  lowFlow?: boolean;
}

/**
 * Zoghbi 2017 Table 8 and ESC/EACTS 2021 Table 7. The two exceptions for
 * secondary MR are independent. Low flow alone does not establish the shape
 * of the orifice, and an elliptical orifice does not establish low flow.
 */
export function mitralSevereThresholds(m: Pick<MitralRegurgitationInput, 'secondary' | 'ellipticalOrifice' | 'lowFlow'>) {
  return {
    eroaCm2: m.secondary && m.ellipticalOrifice ? 0.30 : 0.40,
    regurgitantVolumeMl: m.secondary && m.lowFlow ? 45 : 60,
  };
}

/**
 * The quantitative step of the ASE 2017 algorithm for chronic MR (`ase-scmr-regurgitation-2017`, Zoghbi: Table 8 and
 * Figure 18): severe with EROA ≥ 0.40 cm², regurgitant volume ≥ 60 mL, regurgitant fraction ≥ 50 %; mild below
 * 0.20 cm², 30 mL, 30 %; moderate between. The grade two of the three agree on wins, moderate otherwise; a jet below
 * 0.10 cm² is trace.
 *
 * The vena contracta does not vote. The guideline reads it in the algorithm's first step, among the signs specific for
 * mild (< 0.3 cm) or severe (≥ 0.7 cm) MR that settle the grade only four at a time, each measured on its own; the
 * model's is the width of its round orifice, 2·√(EROA/π) (venaContractaFromEroaCm), the EROA a second time.
 * Counted as a fourth criterion it raised the majority to 3 of 4 and gave the orifice two votes: 0.30 cm² / 62 mL / 52 %
 * read moderate (a VC of 0.62 cm against the volume and the fraction) and 0.42 cm² / 45 mL / 40 % severe (the EROA and
 * its own 0.73 cm); over EROA 0.10–0.60 cm², 10–100 mL and 10–80 % it changed the grade of one combination in four.
 * Its mild cut-off was out of reach: VC < 0.3 cm is an EROA below 0.07 cm², under trace.
 */
export function gradeMitralRegurgitation(m: MitralRegurgitationInput): ValveGrade {
  if (m.eroaCm2 < 0.1) return 'none';
  const limits = mitralSevereThresholds(m);
  const severe =
    Number(m.eroaCm2 >= limits.eroaCm2) +
    Number(m.regurgitantVolumeMl >= limits.regurgitantVolumeMl) +
    Number(m.regurgitantFractionPct >= 50);
  if (severe >= 2) return 'severe';
  const mild =
    Number(m.eroaCm2 < 0.2) + Number(m.regurgitantVolumeMl < 30) + Number(m.regurgitantFractionPct < 30);
  return mild >= 2 ? 'mild' : 'moderate';
}

/** The same three criteria for the aortic jet. */
export type AorticRegurgitationInput = RegurgitationQuantities;

/**
 * The quantitative step of ASE 2017 (Zoghbi) for chronic AR, two of three as for MR: severe with EROA ≥ 0.30 cm²,
 * regurgitant volume ≥ 60 mL, regurgitant fraction ≥ 50 %; mild below 0.10 cm², 30 mL, 30 %; moderate between. The
 * severe AR case reads 0.47 cm², 68 mL, 52 %: severe on all three.
 */
export function gradeAorticRegurgitation(a: AorticRegurgitationInput): Exclude<ValveGrade, 'none'> {
  const severe =
    Number(a.eroaCm2 >= 0.3) + Number(a.regurgitantVolumeMl >= 60) + Number(a.regurgitantFractionPct >= 50);
  if (severe >= 2) return 'severe';
  const mild =
    Number(a.eroaCm2 < 0.1) + Number(a.regurgitantVolumeMl < 30) + Number(a.regurgitantFractionPct < 30);
  return mild >= 2 ? 'mild' : 'moderate';
}

/** EF categories of ASE/EACVI 2015 chamber quantification, which put the lower normal limit at 52 % in men and 54 % in women. */
export function efCategory(efPct: number, sex: Sex): 'normal' | 'mild' | 'moderate' | 'severe' {
  if (efPct >= (sex === 'female' ? 54 : 52)) return 'normal';
  if (efPct >= 41) return 'mild';
  if (efPct >= 30) return 'moderate';
  return 'severe';
}

/** Septal or posterior wall above the sex's upper normal limit (ASE/EACVI 2015: 1.0 cm in men, 0.9 cm in women). */
export function wallThickened(ivsdCm: number, lvpwdCm: number, sex: Sex): boolean {
  return rangeFlag('ivsd', sex, ivsdCm) === 'high' || rangeFlag('lvpwd', sex, lvpwdCm) === 'high';
}
