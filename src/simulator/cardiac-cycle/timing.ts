import type { PhysiologyConfig, RhythmConfig } from '@/cases/schema';

/**
 * Cardiac cycle timing model. Phase 0 = QRS onset. Times in seconds from
 * QRS, with the A wave continuing into the following beat through MVC.
 * Ejection time follows an empirical linear HR dependence (LVET ≈ 0.413 − 0.0017·HR s, clamped),
 * documented in docs/DECISIONS.md as an approximation.
 */
export interface CycleTimings {
  rrS: number;
  /** Valve closures after QRS onset (s), also the beginning of each IVCT. */
  mvcS: number;
  tvcS: number;
  ejectionStartS: number; // aortic valve opening: the pre-ejection period after QRS onset
  ejectionEndS: number; // aortic valve closure
  /** Pulmonary valve opening and closure (decision 162): before the aortic valve opens, after it closes. */
  pulmonaryOpenS: number;
  pulmonaryCloseS: number;
  /** Tricuspid valve opening (decision 162): before the mitral one, the right ventricle relaxing in a shorter time. */
  tricuspidOpenS: number;
  mitralOpenS: number; // end of IVRT
  eAccelS: number; // E-wave acceleration time
  eDecelS: number; // E-wave deceleration time
  eEndS: number;
  aStartS: number; // atrial contraction onset (mechanical); NaN when no organized atrial activity
  aEndS: number; // unwrapped to the next mitral closure (RR + mvcS), NaN in AF
  pOnsetS: number; // ECG P-wave onset; NaN in AF
  hasAWave: boolean;
}

/**
 * Pre-ejection period (s), QRS onset to aortic valve opening, at a heart rate (decision 162): Weissler's regression for
 * men, 131 − 0.4·HR ms, the companion of the ejection time `ejectionTimeS` uses (413 − 1.7·HR ms), so the electromechanical
 * systole QS2 comes out at its own regression, 546 − 2.1·HR ms. It was a fixed 60 ms, 40–50 ms short at rest: the
 * aortic valve opened at 60 ms and the whole of systole ran early against the ECG.
 */
export function preEjectionPeriodS(heartRateBpm: number): number {
  return Math.min(0.13, Math.max(0.07, 0.131 - 0.0004 * heartRateBpm));
}
/**
 * Right-sided valve events against the left-sided ones (decision 162). The right ventricle contracts and relaxes
 * against a fifth of the left one's pressure: its isovolumic periods are shorter, so the pulmonary valve opens before the
 * aortic one and closes after it (the physiological splitting of the second heart sound, P2 after A2 by 20–40 ms), the
 * tricuspid valve opens before the mitral one and closes after it (T1 after M1). They used to follow the left side one
 * hundredth of the beat apart in the same direction for every event, which closed the pulmonary valve before the aortic
 * one and opened the tricuspid after the mitral.
 */
export const PULMONARY_LEAD_S = 0.015;
export const PULMONARY_SPLIT_S = 0.025;
export const TRICUSPID_LEAD_S = 0.02;
export const TRICUSPID_LAG_S = 0.02;
export const PR_INTERVAL_S = 0.16;
/** Model assumptions relative to the simulated ECG (R peak at 26 ms). */
export const SYSTOLIC_CLOSURE_S = 0.030;
export const P_TO_A_DELAY_S = 0.060;
export const A_WAVE_DURATION_S = PR_INTERVAL_S + SYSTOLIC_CLOSURE_S - P_TO_A_DELAY_S;

export function ejectionTimeS(heartRateBpm: number, contractility = 1): number {
  const et = 0.413 - 0.0017 * heartRateBpm;
  const adj = et * (1 - 0.08 * (contractility - 1));
  return Math.min(0.36, Math.max(0.16, adj));
}

/**
 * Cycle timings of a beat of length `rrS`. The ejection time follows the heart rate of `ejectionRrS`: the beat's own RR in a
 * regular rhythm, and in atrial fibrillation the RR before it, whose filling the ventricle ejects (decision 107).
 */
export function computeCycleTimings(
  rrS: number,
  physiology: PhysiologyConfig,
  rhythm: RhythmConfig,
  ejectionRrS = rrS,
): CycleTimings {
  const et = Math.min(ejectionTimeS(60 / ejectionRrS, physiology.contractility), rrS * 0.55);
  const ejectionStartS = preEjectionPeriodS(60 / rrS);
  const ejectionEndS = ejectionStartS + et;
  const ivrt = physiology.ivrtMs / 1000;
  const mitralOpenS = Math.min(ejectionEndS + ivrt, rrS - 0.05);
  const eAccelS = Math.min(0.085, Math.max(0.045, 0.032 + physiology.decelerationTimeMs / 4800));
  const eDecelS = physiology.decelerationTimeMs / 1000;
  const eEndS = Math.min(mitralOpenS + eAccelS + eDecelS, rrS);
  const hasAWave = rhythm.type !== 'atrial-fibrillation' && physiology.aPeakMps > 0;
  const pOnsetS = hasAWave ? rrS - PR_INTERVAL_S : Number.NaN;
  const mvcS = SYSTOLIC_CLOSURE_S;
  const tvcS = mvcS + TRICUSPID_LAG_S;
  const aStartS = hasAWave ? Math.max(mitralOpenS + 0.02, pOnsetS + P_TO_A_DELAY_S) : Number.NaN;
  const aEndS = hasAWave ? rrS + mvcS : Number.NaN;
  return {
    rrS,
    mvcS,
    tvcS,
    ejectionStartS,
    ejectionEndS,
    pulmonaryOpenS: ejectionStartS - PULMONARY_LEAD_S,
    pulmonaryCloseS: Math.min(ejectionEndS + PULMONARY_SPLIT_S, mitralOpenS - TRICUSPID_LEAD_S),
    tricuspidOpenS: mitralOpenS - TRICUSPID_LEAD_S,
    mitralOpenS,
    eAccelS,
    eDecelS,
    eEndS,
    aStartS,
    aEndS,
    pOnsetS,
    hasAWave,
  };
}

/**
 * Aortic flow during ejection (u = 0 at opening and 1 at closure). The default template
 * rounds with stenosis, with a mean-to-peak gradient ratio ranging from 0.50 to 0.62.
 * A case can specify its own acceleration time while retaining this rounded contour.
 */
export function ejectionShape(u: number, stenosis = 0, peakFraction?: number): number {
  if (u <= 0 || u >= 1) return 0;
  const s = Math.min(1, Math.max(0, stenosis));
  const rise = 0.9 - 0.3 * s;
  const fall = 1.35 - 0.7 * s;
  if (peakFraction !== undefined) {
    // Stretch each limb to the case's acceleration time, retaining the template crest and the valve-event endpoints.
    const templatePeak = rise / (rise + fall);
    u = u < peakFraction
      ? templatePeak * u / peakFraction
      : templatePeak + (1 - templatePeak) * (u - peakFraction) / (1 - peakFraction);
  }
  return Math.pow(u, rise) * Math.pow(1 - u, fall);
}

/** How stenotic an effective aortic valve area (cm²) is for the ejection shape: 0 from 1.5 cm², 1 at 0.9 cm² and below. */
export function aorticStenosisSeverity(effectiveAreaCm2: number): number {
  return Math.min(1, Math.max(0, (1.5 - effectiveAreaCm2) / 0.6));
}

/**
 * Normalized transmitral E-wave shape: brisk rapid-suction upstroke (~65–75 ms normal AT),
 * followed by a crisp near-linear deceleration matching true deceleration time (DT) without
 * artificial convex bulging.
 */
export function eWaveFlowShape(tS: number, accelS: number, decelS: number): number {
  if (tS <= 0) return 0;
  if (tS < accelS) {
    return Math.pow(Math.sin((Math.PI / 2) * (tS / accelS)), 1.25);
  }
  const d = (tS - accelS) / decelS;
  return d >= 1 ? 0 : Math.pow(1 - d, 1.06);
}

/** Spectral E velocity. Even an area-neutral correction changes the discrete
 * filling integral, so keep it out of the chamber and venous flow tables. */
export function eWaveShape(tS: number, accelS: number, decelS: number): number {
  if (tS >= accelS + decelS) return 0;
  const fall = eWaveFlowShape(tS, accelS, decelS);
  if (tS <= accelS) return fall;
  const d = (tS - accelS) / decelS;
  // Round the summit over the first part of deceleration. The correction
  // cancels the initial slope, rejoins with zero slope, and has zero area
  // (∫₀¹ u(1−u)³(1−3u) du = 0), preserving the VTI and the late DT line.
  const u = (tS - accelS) / Math.min(accelS, 0.5 * decelS);
  return u >= 1 ? fall : fall + 1.06 * d * (1 - u) ** 3 * (1 - 3 * u);
}

/**
 * Normalized atrial contraction (A-wave) on u∈[0,1]. Keep a brisk onset
 * and a steeper fall as ventricular pressure rises. Both limbs have
 * zero slope at the unit summit and the valve endpoints.
 */
export function aWaveShape(u: number): number {
  if (u <= 0 || u >= 1) return 0;
  return Math.pow(Math.sin(Math.PI * u), u < 0.5 ? 1.35 : 3);
}
