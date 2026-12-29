import { annularRelaxationLimits } from './normalRanges';

/** Guard both console and report against interpreting E/e′ or E/Vp across a restricted valve. */
export function restrictedMitralInflow(
  planimetryCm2?: number, phtAreaCm2?: number, meanGradientMmHg?: number,
): boolean {
  return [planimetryCm2, phtAreaCm2].some(a => a !== undefined && a > 0 && a <= 1.5) ||
    (meanGradientMmHg !== undefined && Number.isFinite(meanGradientMmHg) && meanGradientMmHg >= 5);
}

type Sample = number | null | undefined;
const positive = (v: Sample): v is number => v != null && Number.isFinite(v) && v > 0;
const available = (v: Sample): v is number => v != null && Number.isFinite(v) && v >= 0;

/** Only a measured, positive site can contribute to the denominator or its label. */
export function mitralAnnularRatio(eMps: Sample, septal: Sample, lateral: Sample, restricted = false) {
  if (restricted || !positive(eMps)) return null;
  const both = positive(septal) && positive(lateral);
  const prime = both ? (septal + lateral) / 2 : positive(septal) ? septal : lateral;
  if (!positive(prime)) return null;
  const value = (100 * eMps) / prime;
  if (!Number.isFinite(value)) return null;
  const site = both ? 'promedio' : positive(septal) ? 'septal' : 'lateral';
  const label = both ? 'E/e′ prom' : positive(septal) ? 'E/e′ sept' : 'E/e′ lat';
  const elevated = both ? value >= 14 : positive(septal) ? value > 15 : value > 13;
  return { value, site, label, prime, elevated };
}

export interface DiastolicInputs {
  ageYears?: number;
  rhythm: string;
  eMps: number;
  eOverA: number | null;
  septalEPrimeCmps?: number | null;
  lateralEPrimeCmps?: number | null;
  laviMlM2?: number | null;
  laSizeReliable: boolean;
  trMps?: number | null;
  paspMmHg?: number | null;
  decelerationTimeMs?: number | null;
  pulmonaryVeinSd?: number | null;
  ivrtMs?: number | null;
  bmiKgM2?: number;
  laReservoirStrainPct?: number;
  myocardialDisease?: boolean;
  mitralStenosis?: boolean;
  severePrimaryMr?: boolean;
  preCapillaryPh?: boolean;
}
export type FillingPressureAssessment = 'elevated' | 'normal' | 'indeterminate' | 'not-assessed';

/** Nagueh et al., JASE 2025, Fig. 8. The AF cutoffs differ from those in sinus rhythm. */
function afPressure(i: DiastolicInputs, evidence: string[]): FillingPressureAssessment {
  const septal = mitralAnnularRatio(i.eMps, i.septalEPrimeCmps, null);
  const pulmonary = positive(i.trMps) || positive(i.paspMmHg);
  if (i.eMps >= 1) evidence.push('mitral-e');
  if (septal && septal.value > 11) evidence.push('septal-e-over-e-prime');
  if ((positive(i.trMps) && i.trMps > 2.8) || (positive(i.paspMmHg) && i.paspMmHg > 35))
    evidence.push('tr-or-pasp');
  if (positive(i.decelerationTimeMs) && i.decelerationTimeMs <= 160) evidence.push('deceleration-time');
  if (evidence.length >= 3) return 'elevated';
  if (!septal || !positive(i.decelerationTimeMs) || !pulmonary) return 'indeterminate';
  if (evidence.length <= 1) return 'normal';
  const extra = [
    available(i.laReservoirStrainPct) ? i.laReservoirStrainPct < 18 : null,
    available(i.pulmonaryVeinSd) ? i.pulmonaryVeinSd < 1 : null,
    positive(i.bmiKgM2) ? i.bmiKgM2 > 30 : null,
  ];
  if (extra.filter(Boolean).length >= 2) return 'elevated';
  return extra.every(v => v === false) ? 'normal' : 'indeterminate';
}

/** ASE 2025, Figures 2 and 3. Keep the DD screen separate from LAP and its grade. */
export function assessDiastolic(i: DiastolicInputs) {
  const sept = i.septalEPrimeCmps, lat = i.lateralEPrimeCmps;
  const ratio = mitralAnnularRatio(i.eMps, sept, lat);
  if (!ratio) throw new RangeError('Diastolic assessment requires E and at least one finite positive e′');
  const cut = annularRelaxationLimits(i.ageYears);
  const reducedRelaxation = (positive(sept) && sept < cut.septal) ||
    (positive(lat) && lat < cut.lateral) || (ratio.site === 'promedio' && ratio.prime < cut.average);
  const dysfunctionMarkers: string[] = [];
  const pressureEvidence: string[] = [];
  const af = i.rhythm === 'atrial-fibrillation';
  const ea = available(i.eOverA) && !af ? i.eOverA : null;
  const exclusion = i.mitralStenosis ? 'estenosis mitral' : i.severePrimaryMr ? 'IM primaria severa'
    : i.preCapillaryPh ? 'hipertensión pulmonar precapilar' : null;
  const reliableLa = i.laSizeReliable && !af && !exclusion;
  const lavi = reliableLa && positive(i.laviMlM2) ? i.laviMlM2 > 34 : null;
  const strain = available(i.laReservoirStrainPct) ? i.laReservoirStrainPct <= 18 : null;
  // Figure 2 uses >14 for its remodeling screen. Figure 3 uses ≥14 for pressure.
  if (!exclusion && !af) {
    if (ratio.site === 'promedio' && ratio.value > 14) dysfunctionMarkers.push('average-e-over-e-prime');
    if (ea !== null && (ea <= 0.8 || ea >= 2)) dysfunctionMarkers.push('mitral-e-over-a');
    if (lavi) dysfunctionMarkers.push('la-volume');
    if (strain) dysfunctionMarkers.push('la-reservoir-strain');
  }
  const dysfunctionPresent = !exclusion &&
    (i.myocardialDisease === true || dysfunctionMarkers.length >= (reducedRelaxation ? 1 : 2));
  const result = (fillingPressure: FillingPressureAssessment, grade: 1 | 2 | 3 | null = null) => ({
    dysfunctionPresent, reducedRelaxation, dysfunctionMarkers, fillingPressure, pressureEvidence,
    grade, exclusion, referenceId: 'ase-diastolic-2025',
  });
  if (exclusion) return result('not-assessed');
  if (af) return result(afPressure(i, pressureEvidence));
  if (!dysfunctionPresent) return result('normal');

  // PASP takes precedence when RAP is available. TR and PASP never cast two votes.
  const pulmonary = positive(i.paspMmHg) ? i.paspMmHg >= 35 : positive(i.trMps) ? i.trMps >= 2.8 : null;
  if (reducedRelaxation) pressureEvidence.push('reduced-relaxation');
  if (ratio.elevated) pressureEvidence.push(ratio.site === 'promedio' ? 'average-e-over-e-prime'
    : ratio.site === 'septal' ? 'septal-e-over-e-prime' : 'lateral-e-over-e-prime');
  if (pulmonary) pressureEvidence.push('tr-or-pasp');
  const elevated = () => result('elevated', ea === null ? null : ea >= 2 ? 3 : 2);
  if (pressureEvidence.length === 3) return elevated();
  if (pressureEvidence.length === 0 && pulmonary !== null) return result('normal');
  const isolatedRelaxation = reducedRelaxation && !ratio.elevated && pulmonary === false;
  if (isolatedRelaxation && ea !== null && ea <= 0.8) return result('normal', 1);

  // Discordant or incomplete core. A missing supplementary measurement is not a negative.
  const pv = reliableLa && available(i.pulmonaryVeinSd) ? i.pulmonaryVeinSd <= 0.67 : null;
  const ivrt = positive(i.ivrtMs) ? i.ivrtMs <= 70 : null;
  if (lavi) pressureEvidence.push('la-volume');
  if (strain) pressureEvidence.push('la-reservoir-strain');
  if (pv) pressureEvidence.push('pulmonary-vein-sd');
  if (ivrt) pressureEvidence.push('ivrt');
  if (lavi || strain || pv || ivrt) return elevated();
  if ([lavi, strain, pv, ivrt].every(v => v === null)) return result('indeterminate');
  return result('normal', reducedRelaxation ? 1 : null);
}
