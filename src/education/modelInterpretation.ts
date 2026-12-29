import { assessDiastolic } from '@/clinical/guidelines/diastolicAssessment';
import { pulmonaryHypertensionEvidence } from '@/clinical/guidelines/pulmonaryHypertension';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import { gradeMitralRegurgitation, wallThickened } from '@/clinical/guidelines/valveGrading';

/**
 * The model's LA size is a valid filling-pressure criterion: AF and a significant (moderate or worse) mitral
 * regurgitation enlarge the LA independently of filling pressure; a mild jet does not, and excluding it took LAVI from
 * the HCM case.
 */
export function modelLaSizeReliable(t: StructuredEchoTruth): boolean {
  return (
    t.rhythm !== 'atrial-fibrillation' &&
    (!t.regurgitation.mr || ['none', 'mild'].includes(gradeMitralRegurgitation(t.regurgitation.mr)))
  );
}

/** The model's myocardial disease that implies diastolic dysfunction whatever the markers: the first reason, or null. */
export function modelMyocardialDisease(
  t: StructuredEchoTruth,
): 'FEVI < 50 %' | 'alteración segmentaria' | 'paredes engrosadas' | null {
  if (t.lv.efPct < 50) return 'FEVI < 50 %';
  if (t.wallMotion.abnormalSegments.length > 0) return 'alteración segmentaria';
  if (t.lv.ivsdCm >= 1.5 || wallThickened(t.lv.ivsdCm, t.lv.lvpwdCm, t.sex)) return 'paredes engrosadas';
  return null;
}

/** Clinical applicability is separate from the Doppler values used by either assessment. */
export function diastolicExclusions(
  t: Pick<StructuredEchoTruth, 'mitral' | 'regurgitation' | 'rightHeart'> & Partial<Pick<StructuredEchoTruth, 'lv'>>,
) {
  const mr = t.regurgitation.mr;
  return {
    mitralStenosis: t.mitral.effectiveAreaCm2 <= 1.5 && t.mitral.decelerationTimeMs >= 350,
    severePrimaryMr: !!(t.mitral.prolapse && t.lv && t.lv.efPct >= 50 && mr && gradeMitralRegurgitation(mr) === 'severe'),
    preCapillaryPh: t.rightHeart.preCapillaryPh === true,
  };
}

/** Nominal synthetic truth, not measurements acquired and averaged by the learner. */
export function modelDiastolicAssessment(t: StructuredEchoTruth) {
  return assessDiastolic({
    ageYears: t.ageYears,
    rhythm: t.rhythm,
    eMps: t.mitral.ePeakEndExpiratoryMps ?? t.mitral.ePeakMps,
    eOverA: t.mitral.eOverA,
    septalEPrimeCmps: t.mitral.ePrimeSeptalCmps,
    lateralEPrimeCmps: t.mitral.ePrimeLateralCmps,
    laviMlM2: t.la.volumeIndexMlM2,
    laSizeReliable: modelLaSizeReliable(t),
    trMps: t.rightHeart.trVmaxMps,
    paspMmHg: t.rightHeart.rvspMmHg,
    decelerationTimeMs: t.mitral.decelerationTimeMs,
    pulmonaryVeinSd: t.pulmonaryVein.sdRatio,
    bmiKgM2: t.bmiKgM2,
    myocardialDisease: modelMyocardialDisease(t) !== null,
    ivrtMs: t.mitral.ivrtMs,
    ...diastolicExclusions(t),
  });
}

export function modelPulmonaryAssessment(t: StructuredEchoTruth) {
  return pulmonaryHypertensionEvidence({
    trVelocityMps: t.rightHeart.trVmaxMps,
    rvBasalDiameterCm: t.rv.basalDiameterCm,
    ivcDiameterCm: t.rightHeart.ivcCm,
  });
}
