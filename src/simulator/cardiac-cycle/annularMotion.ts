import type { PhysiologyConfig } from '@/cases/schema';
import type { ChainedBeat } from './cycleState';
import { aWaveShape, type CycleTimings } from './timing';

/** Time constant (s) of the annuli following the contraction through ejection. */
const SYSTOLIC_TAU_S = 0.03;
/** Tighter systolic coupling (s) for the tricuspid annulus so TAPSE peaks sharply at pulmonary closure without a flat mesa. */
const RV_SYSTOLIC_TAU_S = 0.012;
/** Time constant (s) of the annuli following the atrial contraction. */
const ATRIAL_TAU_S = 0.035;
/** Faster recoil while atrial contraction overlaps the E-wave summit. */
const LV_FUSED_ATRIAL_TAU_S = 0.015;
/** Slightly crisper RV atrial-kick coupling (s) during tachycardic E/A fusion (matches SYSTOLIC_TAU_S). */
const RV_FUSED_ATRIAL_TAU_S = 0.03;

/**
 * Normalized monotonic RV systolic displacement ramp on u ∈ [0, 1] whose velocity envelope
 * v(u) ∝ sin^p(π·u^0.72) peaks physiologically in early-mid systole (u ≈ 0.38, matching RV
 * pulmonary acceleration & TDI S′) and completes 100% of its ascent right at pulmonary closure
 * (u = 1) with zero early flat plateau.
 */
const RV_SYS_RAMP_STEPS = 64;
const RV_SYS_RAMP_SKEW = 0.72;
function buildRvSysRamp(p: number, out: Float64Array): void {
  out[0] = 0;
  let total = 0;
  for (let k = 0; k < RV_SYS_RAMP_STEPS; k++) {
    const u = (k + 0.5) / RV_SYS_RAMP_STEPS;
    const v = Math.pow(Math.sin(Math.PI * Math.pow(u, RV_SYS_RAMP_SKEW)), p);
    total += v;
    out[k + 1] = total;
  }
  const inv = total > 1e-12 ? 1 / total : 1;
  for (let k = 1; k <= RV_SYS_RAMP_STEPS; k++) out[k] = out[k]! * inv;
}
function sampleRvSysRamp(ramp: Float64Array, u: number): number {
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  const f = u * RV_SYS_RAMP_STEPS;
  const k = Math.floor(f);
  const lo = ramp[k] ?? 0;
  return lo + ((ramp[k + 1] ?? 1) - lo) * (f - k);
}

/**
 * Share of its filling the A wave has delivered by u ∈ [0, 1] of its course: the running integral of its shape
 * (aWaveShape), the tempo the annulus of a fused E/A beat recoils at through the atrial contraction (solveAnnularMotion).
 */
const A_WAVE_STEPS = 256;
const A_WAVE_DELIVERED = ((): Float64Array => {
  const delivered = new Float64Array(A_WAVE_STEPS + 1);
  for (let k = 0; k < A_WAVE_STEPS; k++)
    delivered[k + 1] = (delivered[k] ?? 0) + aWaveShape((k + 0.5) / A_WAVE_STEPS);
  const total = delivered[A_WAVE_STEPS] ?? 1;
  for (let k = 1; k <= A_WAVE_STEPS; k++) delivered[k] = (delivered[k] ?? 0) / total;
  return delivered;
})();
function atrialShareDelivered(u: number): number {
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  const f = u * A_WAVE_STEPS;
  const k = Math.floor(f);
  const below = A_WAVE_DELIVERED[k] ?? 0;
  return below + ((A_WAVE_DELIVERED[k + 1] ?? 1) - below) * (f - k);
}

export interface AnnularMotionInput {
  n: number;
  dt: number;
  rrS: number;
  timings: CycleTimings;
  physiology: PhysiologyConfig;
  vol: Float32Array;
  mrFlow: Float32Array;
  edvRef: number;
  esvRef: number;
  minV: number;
  rvVolumeChangeMl?: Float32Array;
  pulmonaryStrokeVolumeMl?: number;
  rvNominalStrokeVolumeMl?: number;
  af?: ChainedBeat;
}

export interface AnnularMotionResult {
  endSystoleS: number;
  longitudinal: Float32Array;
  longitudinalVelocity: Float32Array;
  rvLongitudinal: Float32Array;
  rvLongitudinalVelocity: Float32Array;
}

/** A velocity limb x^p·(1+p−px), with x running from either foot to the
 * crest, has unit peak, zero slope at the crest and area 2/(2+p).
 * Solve p from the required displacement and duration. The two limbs can
 * have different lengths without changing the peak or total excursion. */
function rvPulse(t: number, duration: number, crest: number, distance: number, peak: number, recoil = false) {
  if (t <= 0 || distance === 0) return { position: 0, rate: 0 };
  if (t >= duration) return { position: distance, rate: 0 };
  const p = Math.max(0.5, 2 * (duration * peak / distance - 1));
  const rising = t < crest;
  const limb = rising ? crest : duration - crest;
  const x = (rising ? t : duration - t) / limb;
  const xp = x ** p;
  // A short fused filling interval may require a higher peak to return
  // the whole stroke. Derive speed and displacement from the same pulse.
  const speed = distance * (p + 2) / (2 * duration);
  // A broader recoil crest with the same peak and TAPSE. Subtract
  // c·x^(p+1)·(1−x)³ from displacement and differentiate the same term.
  // The recoil durations below imply p ≤ 2. Cap c at 0.66 so the
  // foot remains monotone even if a longer limb is supplied later.
  const u = 1 - x;
  const shoulder = recoil ? Math.min(0.66, 0.11 * p * (p + 1)) * u * u : 0;
  const area = speed * limb * x * xp * (1 - p * x / (p + 2) - shoulder * u);
  const rate = speed * xp * (1 + p * u + shoulder * (3 - (4 + p) * u));
  return { position: rising ? area : distance - area, rate };
}

/** The cases specify tricuspid S′ only. Approximate the two recoil
 * speeds relative to that RV velocity, independently of the LV stroke. */
function tricuspidRecoil(ph: PhysiologyConfig) {
  return { early: 1.18 * ph.sPrimeTricuspidCmps, atrial: 0.88 * ph.sPrimeTricuspidCmps };
}

/** The periodic TAPSE stroke starts and stops at the pulmonary valve
 * events. Tricuspid filling sets the E/A share of the return. A p=2
 * pulse has smooth feet and mean speed half its peak. Allow truncation
 * when the atrial kick or the next beat limits the available time. */
export function rvMaterialStroke(
  tm: CycleTimings, ph: PhysiologyConfig, inflow: Float32Array, fillMl: number,
) {
  const n = inflow.length, dt = tm.rrS / n;
  const rvLongitudinal = new Float32Array(n), rvLongitudinalVelocity = new Float32Array(n);
  const systole = tm.pulmonaryCloseS - tm.pulmonaryOpenS;
  const split = tm.hasAWave ? tm.aStartS : tm.rrS;
  let atrialMl = 0;
  for (let i = Math.round(split / dt); i < n; i++) atrialMl += inflow[i]! * dt;
  const atrial = Math.min(1, atrialMl / Math.max(fillMl, 1e-6));
  const s = ph.sPrimeTricuspidCmps / ph.tapseCm;
  // Keep the peak of the original sin(π·u^skew) stroke at normal S′.
  // Weaker RV shortening loses part of that early systolic lead.
  const lead = 0.5 - 0.5 ** (1 / RV_SYS_RAMP_SKEW);
  const crest = systole * (0.5 - lead * Math.min(1, ph.sPrimeTricuspidCmps / 13));
  const recoil = tricuspidRecoil(ph);
  const e = recoil.early / ph.tapseCm, a = recoil.atrial / ph.tapseCm;
  const de = Math.min(split - tm.tricuspidOpenS, 2 * (1 - atrial) / e);
  const da = Math.min(tm.rrS - split, 2 * atrial / a);
  // A brisk a′ upstroke keeps the annulus close to the volume-driven
  // atrial kick. Move the crest within the pulse so the same analytic
  // limbs still deliver the full return at the prescribed peak speed.
  const atrialCrest = 0.22 * da;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) * dt;
    if (t < tm.tricuspidOpenS) {
      const m = rvPulse(t - tm.pulmonaryOpenS, systole, crest, 1, s);
      rvLongitudinal[i] = m.position;
      rvLongitudinalVelocity[i] = m.rate;
    } else {
      const early = t < split;
      const m = early
        ? rvPulse(t - tm.tricuspidOpenS, de, Math.min(tm.eAccelS, de / 3), 1 - atrial, e, true)
        : rvPulse(t - split, da, atrialCrest, atrial, a, true);
      rvLongitudinal[i] = (early ? 1 : atrial) - m.position;
      rvLongitudinalVelocity[i] = -m.rate;
    }
  }
  return { rvLongitudinal, rvLongitudinalVelocity };
}

/**
 * Solves mitral and tricuspid longitudinal annular displacements and velocities across one beat
 * (decisions 106, 114, 162, 245) so tissue Doppler reproduces the case's septal e′, a′ = A·e′/E,
 * and tricuspid S′ while stopping systolic shortening at aortic closure.
 */
export function solveAnnularMotion(input: AnnularMotionInput): AnnularMotionResult {
  const {
    n,
    dt,
    rrS,
    timings,
    physiology,
    vol,
    mrFlow,
    edvRef,
    esvRef,
    minV,
    rvVolumeChangeMl,
    pulmonaryStrokeVolumeMl,
    rvNominalStrokeVolumeMl,
    af,
  } = input;
  // Longitudinal annular displacement: follows the contraction fraction with a first-order lag — close in systole and
  // during atrial contraction, limited by relaxation in early diastole. The early-diastolic time constant is solved so
  // that the annulus recoils at the case's e′ (peak MAPSE·d(long)/dt), because tissue Doppler reads this very curve.
  // It used to be 0.09·(10/e′) s, which in the normal heart (e′ 11 cm/s) recoiled at 4.6 cm/s and kept 86% of the
  // systolic descent at mid-E: every diastolic frame showed the base too apical and tissue Doppler measured e′ 4.7.
  // the annuli shorten with the ejection and stop at aortic closure: a regurgitant mitral valve keeps emptying the ventricle
  // through isovolumic relaxation, but the myocardium is no longer shortening, and an annulus that followed that volume
  // drew post-systolic shortening on tissue Doppler (decision 245). Their course reaches its full excursion at aortic closure.
  const atClosure = vol[Math.min(n - 1, Math.floor(timings.ejectionEndS / dt))] ?? esvRef;
  const esvAnnulus = esvRef + Math.max(0, atClosure - minV);
  const contraction = new Float32Array(n);
  for (let i = 0; i < n; i++)
    contraction[i] = Math.min(
      1,
      (edvRef - (vol[i] ?? edvRef)) / Math.max(edvRef - esvAnnulus, 1e-6),
    );
  // Right ventricular contraction driven by RV volume change (pulmonary + TR outflow minus tricuspid inflow),
  // anchored to nominal RV stroke volume in systole and the beat's effective diastolic filling peak in diastole
  // so inspiratory RV preload augmentation never collapses TAPSE with the LV, beats returning from an inspiratory
  // surge still relax fully to end-diastole, and rvContraction never saturates at 0 before atrial contraction.
  const useRvCurve = Boolean(rvVolumeChangeMl && rvVolumeChangeMl.length >= n);
  const rvContraction = new Float32Array(n);
  if (useRvCurve) {
    const closeIdx = Math.min(n - 1, Math.floor(timings.pulmonaryCloseS / dt));
    // Volume is tabulated relative to QRS. The end-diastolic reference
    // includes the tricuspid A-wave tail between QRS and TVC.
    const rvAtEd = rvVolumeChangeMl![Math.round(timings.tvcS / dt) - 1] ?? 0;
    const rvAtClose = rvVolumeChangeMl![closeIdx] ?? -(pulmonaryStrokeVolumeMl ?? 0);
    const rvBeatOutflow = Math.max(rvAtEd - rvAtClose, pulmonaryStrokeVolumeMl ?? 0, 1e-6);
    let rvPeakAboveEsv = 0;
    for (let i = closeIdx; i < n; i++) {
      const above = rvBeatOutflow - rvAtEd + (rvVolumeChangeMl![i] ?? 0);
      if (above > rvPeakAboveEsv) rvPeakAboveEsv = above;
    }
    const rvRefStroke = Math.max(rvNominalStrokeVolumeMl ?? rvBeatOutflow, 1e-6);
    const rvSysScale = Math.max(rvRefStroke, rvBeatOutflow);
    const rvDiaScale = Math.max(rvPeakAboveEsv, 1e-6);
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) * dt;
      const rvAboveEsv = Math.max(0, rvBeatOutflow - rvAtEd + (rvVolumeChangeMl![i] ?? 0));
      const scale = t <= timings.pulmonaryCloseS ? rvSysScale : rvDiaScale;
      rvContraction[i] = Math.min(1, Math.max(0, 1 - rvAboveEsv / scale));
    }
  }
  const longitudinal = new Float32Array(n);
  const longVel = new Float32Array(n);
  const eWaveEnd = timings.mitralOpenS + timings.eAccelS + timings.eDecelS;
  const rvEWaveEnd = timings.tricuspidOpenS + timings.eAccelS + timings.eDecelS;
  // without atrial contraction (AF) the recoil runs with the filling until the next beat
  const earlyEnd = timings.hasAWave ? timings.aStartS : rrS;
  const curveAt = (curve: Float32Array, time: number): number => {
    const f = (((time / dt - 0.5) % n) + n) % n;
    const i0 = Math.floor(f);
    const w = f - i0;
    return (curve[i0] ?? 0) * (1 - w) + (curve[(i0 + 1) % n] ?? 0) * w;
  };
  // atrialSpeed > 1 compresses the course during atrial contraction the same way (decision 162), solved below for a′
  let atrialSpeed = 1;
  // speed > 1 compresses the early-diastolic course in time: a healthy annulus recoils ahead of the filling it drives
  // (e′ precedes E), so it can move faster than the volume curve alone allows
  // sysSpeed compresses the ejection course the same way (decision 106): the tricuspid annulus reaches its excursion
  // earlier in systole than the volume curve when its case S′ asks for it
  // the ventricle shortens until its volume is least: at aortic closure, or with a regurgitant mitral valve at its opening,
  // the ventricle still emptying into the atrium through isovolumic relaxation (decision 245)
  let shortenEndS = timings.ejectionEndS;
  {
    // only a regurgitant mitral valve empties the ventricle past aortic closure: a volume that drifts by a few thousandths
    // of a mL through isovolumic relaxation (the periodicity correction) is not a later end-systole
    let regurgitates = false;
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) * dt;
      if (t > timings.ejectionEndS && t < timings.mitralOpenS && (mrFlow[i] ?? 0) > 0.5)
        regurgitates = true;
    }
    let least = Infinity;
    if (regurgitates)
      for (let i = 0; i < n; i++) {
        const t = (i + 0.5) * dt;
        if (t < timings.ejectionStartS || t > timings.mitralOpenS) continue;
        if ((vol[i] ?? 0) < least - 1e-6) {
          least = vol[i] ?? 0;
          shortenEndS = Math.max(timings.ejectionEndS, t);
        }
      }
  }
  // the early course is compressed over the E wave, holding the diastasis value once it is reached (never running into
  // atrial filling); a fused E/A beat that cannot reach e′ that way lifts the cap below
  let earlyCap = Math.min(eWaveEnd, earlyEnd);
  // Treat atrial onset on the upstroke or within 20 ms of the E peak as
  // fusion. The early recoil and atrial course then share the same crest.
  let fused = timings.hasAWave && timings.aStartS < timings.mitralOpenS + timings.eAccelS + 0.020;
  let fallBack = 0;
  let steadiness = 0;
  // Independent RV diastolic parameters used when `useRvCurve` is active so LV inspiratory E-drop
  // never inflates tricuspid e′/a′ velocity or triggers spurious fused-E/A overdrive on the right heart.
  let rvAtrialSpeed = 1;
  let rvEarlyCap = Math.min(rvEWaveEnd, earlyEnd);
  let rvFused = timings.hasAWave && timings.aStartS < timings.tricuspidOpenS + timings.eAccelS;
  let rvFallBack = 0;
  let rvSteadiness = 0;
  const rvSysRampBuf = new Float64Array(RV_SYS_RAMP_STEPS + 1);
  const simulate = (
    tauE: number,
    speed: number,
    sysParam = 1,
    into: Float32Array = longitudinal,
  ): void => {
    const isRv = into !== longitudinal;
    const rvDriven = isRv && useRvCurve;
    const curve = rvDriven ? rvContraction : contraction;
    const ejStart = rvDriven ? timings.pulmonaryOpenS : timings.ejectionStartS;
    const ejEnd = rvDriven ? timings.pulmonaryCloseS : timings.ejectionEndS;
    // Right ventricular longitudinal shortening climbs smoothly across pulmonary ejection along
    // a non-saturating sin^p(π·u) ramp peaking in mid-systole (TDI S′) and reaching 1.0 right at ejEnd.
    const rvSysStart = ejStart;
    if (isRv) buildRvSysRamp(sysParam, rvSysRampBuf);
    const rvSysC1 = isRv ? curveAt(curve, ejEnd) : 1;
    const openS = rvDriven ? timings.tricuspidOpenS : timings.mitralOpenS;
    const cap = rvDriven ? rvEarlyCap : earlyCap;
    const isFused = rvDriven ? rvFused : fused;
    const aSpeed = rvDriven ? rvAtrialSpeed : atrialSpeed;
    const fb = rvDriven ? rvFallBack : fallBack;
    const st = rvDriven ? rvSteadiness : steadiness;
    const start = af ? (isRv ? af.startRvLongitudinal : af.startLongitudinal) : 0;
    let l = start;
    const earlyReach = Math.min(cap, openS + (earlyEnd - openS) * speed);
    const reached = curveAt(curve, earlyReach);
    const filled = af ? curve[n - 1]! : curveAt(curve, timings.aEndS);
    const aDur = timings.aEndS - timings.aStartS;
    const aCrest = timings.aStartS + aDur / 2;
    let atOnset = start;
    let rvSysStartL = start;
    // two passes for periodic steady state; a beat of atrial fibrillation runs once from where the previous one ended
    for (let pass = 0; pass < (af ? 1 : 2); pass++) {
      for (let i = 0; i < n; i++) {
        const t = (i + 0.5) * dt;
        const early = t > openS && t <= earlyEnd;
        const ejecting = isRv ? t >= rvSysStart && t < ejEnd : t >= ejStart && t < ejEnd;
        const rvIvrt = isRv && t >= ejEnd && t <= openS && openS - ejEnd > 0.015;
        const atrialKick = timings.hasAWave && t > timings.aStartS;
        const third = isFused && atrialKick ? Math.min(1, (3 * (t - timings.aStartS)) / aDur) : 0;
        const handover = third * third * (3 - 2 * third);
        let target: number;
        if (early) {
          // Tricuspid annular early-diastolic recoil precedes E inflow, skipping the slow quadratic
          // onset of the E-wave volume integral so TAPSE drops sharply after peak systole instead
          // of lingering on a broad post-systolic shoulder.
          const rvEarlyLead = isRv
            ? 0.45 *
              timings.eAccelS *
              Math.min(1, (t - openS) / Math.max(0.02, 0.55 * timings.eAccelS))
            : 0;
          target = curveAt(curve, Math.min(cap, openS + (t - openS) * speed + rvEarlyLead));
        } else if (ejecting) {
          if (isRv) {
            const uSys = (t - rvSysStart) / Math.max(1e-3, ejEnd - rvSysStart);
            target = rvSysStartL + (rvSysC1 - rvSysStartL) * sampleRvSysRamp(rvSysRampBuf, uSys);
          } else {
            target = curveAt(curve, Math.min(ejEnd, ejStart + (t - ejStart) * sysParam));
          }
        } else if (rvIvrt) {
          // Gentle early isovolumic untwist (~4.5% roll-off) starting smoothly at pulmonary closure
          // so RV IVRT (PH/HFrEF/Tamponade) avoids a flat mesa without stealing early-diastolic e′.
          const uIvrt = Math.min(1, Math.max(0, (t - ejEnd) / Math.max(0.015, openS - ejEnd)));
          target = rvSysC1 - 0.045 * (rvSysC1 - rvSysStartL) * uIvrt;
        } else if (atrialKick && isFused) {
          const from = reached + (atOnset - reached) * fb;
          target =
            reached +
            (from - reached) * handover +
            (filled - from) *
              ((1 - st) * atrialShareDelivered(0.5 + ((t - aCrest) * aSpeed) / aDur) +
                st * Math.min(1, (t - timings.aStartS) / aDur));
        } else if (atrialKick)
          target = curveAt(
            curve,
            Math.min(timings.aEndS, timings.aStartS + (t - timings.aStartS) * aSpeed),
          );
        else target = curve[i] ?? 0;
        const aTau = isFused ? (isRv ? RV_FUSED_ATRIAL_TAU_S : LV_FUSED_ATRIAL_TAU_S) : ATRIAL_TAU_S;
        const tau =
          t < ejEnd
            ? isRv
              ? t < rvSysStart
                ? aTau +
                  (RV_SYSTOLIC_TAU_S - aTau) *
                    Math.min(1, (2 * t) / Math.max(1e-3, rvSysStart))
                : RV_SYSTOLIC_TAU_S
              : SYSTOLIC_TAU_S
            : t > earlyEnd
              ? isFused
                ? tauE + (aTau - tauE) * handover
                : aTau
              : tauE;
        // past semilunar closure the annulus only recoils: the myocardium has stopped shortening, and a follower still short of
        // its target kept shortening through isovolumic relaxation and into early diastole (7–14 % of s′ in every case,
        // 22 % with a regurgitant mitral valve, decision 245)
        const step = ((target - l) * dt) / tau;
        if (t < ejEnd || step < 0) l += step;
        into[i] = l;
        if (isRv && t < rvSysStart) rvSysStartL = l;
        if (isFused && t <= timings.aStartS) atOnset = l;
      }
    }
  };
  const peakRecoilCmps = (): number => {
    let peak = 0;
    for (let i = 1; i < n - 1; i++) {
      const t = (i + 0.5) * dt;
      // both neighbours of the central difference inside the window: at its edge it reads the next phase (decision 162).
      // In a fused beat e′ crests at atrial onset, so the difference that straddles the onset is its crest and is read.
      if (t - dt < timings.mitralOpenS || (fused ? t : t + dt) > earlyEnd) continue;
      peak = Math.max(
        peak,
        (-((longitudinal[i + 1] ?? 0) - (longitudinal[i - 1] ?? 0)) / (2 * dt)) *
          physiology.mapseCm,
      );
    }
    return peak;
  };
  // recoil speed falls monotonically as τ grows and rises with the time compression
  const ePrime = physiology.ePrimeSeptalCmps;
  let tauEarly = 0.03,
    earlySpeed = 1;
  const solveEarly = (): void => {
    tauEarly = 0.03;
    earlySpeed = 1;
    simulate(0.03, 1);
    if (peakRecoilCmps() < ePrime) {
      let lo = 1,
        hi = 3;
      for (let it = 0; it < 20; it++) {
        const mid = (lo + hi) / 2;
        simulate(0.03, mid);
        if (peakRecoilCmps() < ePrime) lo = mid;
        else hi = mid;
      }
      earlySpeed = hi;
    } else {
      let lo = 0.03,
        hi = 1.5;
      for (let it = 0; it < 24; it++) {
        const mid = Math.sqrt(lo * hi);
        simulate(mid, 1);
        if (peakRecoilCmps() > ePrime) lo = mid;
        else hi = mid;
      }
      tauEarly = hi;
    }
    simulate(tauEarly, earlySpeed);
  };
  solveEarly();
  // Fused E/A: with tachycardia the atria contract before the E wave ends, and the filling up to their contraction can be
  // too little for the annulus to reach e′ before it. The tamponade at 108 bpm leaves 49 ms: even at the fastest
  // compression it read septal e′ 6.3 cm/s for 11 there, below its a′, the pattern of impaired relaxation. Only then
  // does the course run over the whole E wave, as it did before the cap, into the atrial filling fused with it: the
  // annulus recoils ahead of the filling it drives. Never past the beat, which would read the next systole.
  // Such a beat is fused even if the atria contract past the E crest.
  if (timings.hasAWave && earlyCap < eWaveEnd && peakRecoilCmps() < 0.99 * ePrime) {
    earlyCap = Math.min(eWaveEnd, rrS);
    fused = true;
    solveEarly();
  }
  // a′ (decision 162): atrial contraction moves the annulus back towards the atrium by what the atrial filling adds to
  // the ventricle, but over its volume course the tissue Doppler read 3.9 cm/s in the normal heart, where adults show
  // 8–10. The annulus is solved to move ahead of that filling, as it recoils ahead of the early one for e′, until it
  // reaches a′ = A·e′/E: the assumption that tissue and blood keep one ratio in both filling waves (7.6 cm/s here).
  if (timings.hasAWave && physiology.ePeakMps > 0) {
    const aPrimeTarget = (physiology.aPeakMps * physiology.ePrimeSeptalCmps) / physiology.ePeakMps;
    const peakAtrialCmps = (): number => {
      let peak = 0;
      for (let i = 1; i < n - 1; i++) {
        const t = (i + 0.5) * dt;
        if (t - dt < timings.aStartS || t + dt > timings.aEndS) continue;
        peak = Math.max(
          peak,
          (-((longitudinal[i + 1] ?? 0) - (longitudinal[i - 1] ?? 0)) / (2 * dt)) *
            physiology.mapseCm,
        );
      }
      return peak;
    };
    // In a fused beat the window opens on the falling e′: a′ is the largest recoil past the trough that follows it. The
    // recoil rises past the trough only where it grows: two equal differences of the stored displacement are not a rise.
    const peakPastTroughCmps = (): number => {
      let peak = 0,
        previous = Infinity,
        falling = true;
      for (let i = 1; i < n - 1; i++) {
        const t = (i + 0.5) * dt;
        if (t - dt < timings.aStartS || t + dt > timings.aEndS) continue;
        const v =
          (-((longitudinal[i + 1] ?? 0) - (longitudinal[i - 1] ?? 0)) / (2 * dt)) *
          physiology.mapseCm;
        if (v > previous) falling = false;
        if (!falling) peak = Math.max(peak, v);
        previous = v;
      }
      return peak;
    };
    if (!fused && peakAtrialCmps() < aPrimeTarget) {
      let lo = 1,
        hi = 6;
      for (let it = 0; it < 20; it++) {
        atrialSpeed = (lo + hi) / 2;
        simulate(tauEarly, earlySpeed);
        if (peakAtrialCmps() < aPrimeTarget) lo = atrialSpeed;
        else hi = atrialSpeed;
      }
      atrialSpeed = hi;
      simulate(tauEarly, earlySpeed);
    }
    // A fused beat first gives back the lead of its early course, then compresses its atrial course about the A crest;
    // one whose a′ is already past its target spreads the course instead. Either way a′ is read past the trough.
    if (fused) {
      const drive = (d: number): void => {
        steadiness = Math.max(0, -d);
        fallBack = Math.min(1, Math.max(0, d));
        atrialSpeed = Math.max(1, d);
        simulate(tauEarly, earlySpeed);
      };
      const above = peakPastTroughCmps() >= aPrimeTarget;
      let lo = above ? -1 : 0,
        hi = above ? 0 : 6;
      for (let it = 0; it < 24; it++) {
        const mid = (lo + hi) / 2;
        drive(mid);
        if (peakPastTroughCmps() < aPrimeTarget) lo = mid;
        else hi = mid;
      }
      drive(hi);
    }
  }
  // A beat that repeats is differentiated periodically. A chained beat starts where the previous one ended and ends elsewhere
  // (decision 114): before its first sample comes the displacement it started from, and its last sample has no next one.
  // Differentiated across that seam, the first sample read up to -625 MAPSE per second, a tissue Doppler spike at every QRS.
  const derivative = (from: Float32Array, to: Float32Array, start: number | undefined): void => {
    for (let i = 0; i < n; i++) {
      if (start !== undefined && i === 0) to[i] = ((from[1] ?? 0) - start) / (2 * dt);
      else if (start !== undefined && i === n - 1)
        to[i] = ((from[n - 1] ?? 0) - (from[n - 2] ?? 0)) / dt;
      else to[i] = ((from[(i + 1) % n] ?? 0) - (from[(i - 1 + n) % n] ?? 0)) / (2 * dt);
    }
  };
  derivative(longitudinal, longVel, af?.startLongitudinal);

  // Tricuspid annulus (decision 106): the right ventricle shortens along the same course, relaxes like the left one and
  // reaches its systolic peak velocity at the case S′ for its TAPSE, by compressing its ejection course in time. The tissue
  // Doppler of the right ventricle used to read the left ventricular curve scaled by MAPSE (5.3 cm/s at the free wall of
  // the normal heart for an S′ of 13), while the tricuspid annulus of the image moved with TAPSE.
  const rvLongitudinal = new Float32Array(n);
  const rvLongVel = new Float32Array(n);
  const peakSystolicCmps = (): number => {
    derivative(rvLongitudinal, rvLongVel, af?.startRvLongitudinal);
    const rvStart = useRvCurve ? timings.pulmonaryOpenS : timings.ejectionStartS;
    const rvEnd = useRvCurve ? timings.pulmonaryCloseS : timings.ejectionEndS;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) * dt;
      if (t >= rvStart && t <= rvEnd)
        peak = Math.max(peak, (rvLongVel[i] ?? 0) * physiology.tapseCm);
    }
    return peak;
  };
  if (!useRvCurve) {
    let lo = 0.08,
      hi = 6.0;
    for (let it = 0; it < 26; it++) {
      const mid = Math.sqrt(lo * hi);
      simulate(tauEarly, earlySpeed, mid, rvLongitudinal);
      if (peakSystolicCmps() < physiology.sPrimeTricuspidCmps) lo = mid;
      else hi = mid;
    }
    simulate(tauEarly, earlySpeed, Math.sqrt(lo * hi), rvLongitudinal);
    derivative(rvLongitudinal, rvLongVel, af?.startRvLongitudinal);
  } else {
    // 1. Solve RV systolic ramp exponent independently for S′ over pulmonary ejection
    // (sin^p(π·u) keeps peak S′ in mid-systole while reaching 100% excursion right at pulmonary closure)
    let lo = 0.08,
      hi = 6.0;
    for (let it = 0; it < 26; it++) {
      const mid = Math.sqrt(lo * hi);
      simulate(0.03, 1, mid, rvLongitudinal);
      if (peakSystolicCmps() < physiology.sPrimeTricuspidCmps) lo = mid;
      else hi = mid;
    }
    const rvSysSpeed = Math.sqrt(lo * hi);

    // 2. Match the same RV recoil speeds as a periodic beat while allowing
    // a chained beat's filling and terminal displacement to vary with preload.
    const { early: rvEPrimeTarget, atrial: rvAPrimeTarget } = tricuspidRecoil(physiology);
    const peakRvRecoilCmps = (): number => {
      let peak = 0;
      for (let i = 1; i < n - 1; i++) {
        const t = (i + 0.5) * dt;
        if (t - dt < timings.tricuspidOpenS || (rvFused ? t : t + dt) > earlyEnd) continue;
        peak = Math.max(
          peak,
          (-((rvLongitudinal[i + 1] ?? 0) - (rvLongitudinal[i - 1] ?? 0)) / (2 * dt)) *
            physiology.tapseCm,
        );
      }
      return peak;
    };
    let rvTauEarly = 0.03,
      rvEarlySpeed = 1;
    const solveRvEarly = (): void => {
      rvTauEarly = 0.03;
      rvEarlySpeed = 1;
      simulate(0.03, 1, rvSysSpeed, rvLongitudinal);
      if (peakRvRecoilCmps() < rvEPrimeTarget) {
        let eLo = 1,
          eHi = 3;
        for (let it = 0; it < 20; it++) {
          const mid = (eLo + eHi) / 2;
          simulate(0.03, mid, rvSysSpeed, rvLongitudinal);
          if (peakRvRecoilCmps() < rvEPrimeTarget) eLo = mid;
          else eHi = mid;
        }
        rvEarlySpeed = eHi;
      } else {
        let tLo = 0.03,
          tHi = 1.5;
        for (let it = 0; it < 24; it++) {
          const mid = Math.sqrt(tLo * tHi);
          simulate(mid, 1, rvSysSpeed, rvLongitudinal);
          if (peakRvRecoilCmps() > rvEPrimeTarget) tLo = mid;
          else tHi = mid;
        }
        rvTauEarly = tHi;
      }
      simulate(rvTauEarly, rvEarlySpeed, rvSysSpeed, rvLongitudinal);
    };
    solveRvEarly();
    if (timings.hasAWave && rvEarlyCap < rvEWaveEnd && peakRvRecoilCmps() < 0.99 * rvEPrimeTarget) {
      rvEarlyCap = Math.min(rvEWaveEnd, rrS);
      rvFused = true;
      solveRvEarly();
    }

    // 3. Solve RV atrial recoil independently.
    if (timings.hasAWave) {
      const peakRvAtrialCmps = (): number => {
        let peak = 0;
        for (let i = 1; i < n - 1; i++) {
          const t = (i + 0.5) * dt;
          if (t - dt < timings.aStartS || t + dt > timings.aEndS) continue;
          peak = Math.max(
            peak,
            (-((rvLongitudinal[i + 1] ?? 0) - (rvLongitudinal[i - 1] ?? 0)) / (2 * dt)) *
              physiology.tapseCm,
          );
        }
        return peak;
      };
      const peakRvPastTroughCmps = (): number => {
        let peak = 0,
          previous = Infinity,
          falling = true;
        for (let i = 1; i < n - 1; i++) {
          const t = (i + 0.5) * dt;
          if (t - dt < timings.aStartS || t + dt > timings.aEndS) continue;
          const v =
            (-((rvLongitudinal[i + 1] ?? 0) - (rvLongitudinal[i - 1] ?? 0)) / (2 * dt)) *
            physiology.tapseCm;
          if (v > previous) falling = false;
          if (!falling) peak = Math.max(peak, v);
          previous = v;
        }
        return peak;
      };
      if (!rvFused && peakRvAtrialCmps() < rvAPrimeTarget) {
        let aLo = 1,
          aHi = 6;
        for (let it = 0; it < 20; it++) {
          rvAtrialSpeed = (aLo + aHi) / 2;
          simulate(rvTauEarly, rvEarlySpeed, rvSysSpeed, rvLongitudinal);
          if (peakRvAtrialCmps() < rvAPrimeTarget) aLo = rvAtrialSpeed;
          else aHi = rvAtrialSpeed;
        }
        rvAtrialSpeed = aHi;
        simulate(rvTauEarly, rvEarlySpeed, rvSysSpeed, rvLongitudinal);
      }
      if (rvFused) {
        const driveRv = (d: number): void => {
          rvSteadiness = Math.max(0, -d);
          rvFallBack = Math.min(1, Math.max(0, d));
          rvAtrialSpeed = Math.max(1, d);
          simulate(rvTauEarly, rvEarlySpeed, rvSysSpeed, rvLongitudinal);
        };
        const above = peakRvPastTroughCmps() >= rvAPrimeTarget;
        let aLo = above ? -1 : 0,
          aHi = above ? 0 : 6;
        for (let it = 0; it < 24; it++) {
          const mid = (aLo + aHi) / 2;
          driveRv(mid);
          if (peakRvPastTroughCmps() < rvAPrimeTarget) aLo = mid;
          else aHi = mid;
        }
        driveRv(aHi);
      }
    }
    derivative(rvLongitudinal, rvLongVel, af?.startRvLongitudinal);
  }

  return {
    endSystoleS: shortenEndS,
    longitudinal,
    longitudinalVelocity: longVel,
    rvLongitudinal,
    rvLongitudinalVelocity: rvLongVel,
  };
}
