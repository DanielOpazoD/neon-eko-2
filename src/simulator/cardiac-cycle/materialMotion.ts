import type { PhysiologyConfig } from '@/cases/schema';
import type { AnnularMotionResult } from './annularMotion';
import type { BeatTables, ChainedBeat } from './cycleState';
import type { CycleTimings } from './timing';

/** Monotone cubic tangents for the volume-driven radial motion. Zero slope
 * at an extremum preserves EDV and ESV, hence the original EF. */
export function volumeSlopes(vol: Float32Array, rrS: number, chained: boolean) {
  const n = vol.length;
  const slopes = new Float32Array(n);
  for (let i = chained ? 1 : 0; i < n - (chained ? 1 : 0); i++) {
    const a = vol[i]! - vol[(i + n - 1) % n]!;
    const b = vol[(i + 1) % n]! - vol[i]!;
    if (a * b > 0) slopes[i] = (2 * a * b * n) / ((a + b) * rrS);
  }
  return slopes;
}

/** Positions are tabulated at bin centres. The two Hermite polynomials below
 * are a single curve and its derivative in seconds, including the RR seam.
 * A chained beat has different neighbours, so extrapolate the two half bins
 * with the solver's one-sided slopes instead of interpolating across beats. */
export function materialSpline(
  x: Float32Array | Float64Array, v: Float32Array | Float64Array,
  rrS: number, phase: number, chained = false,
) {
  const n = x.length, dt = rrS / n;
  const f = (chained && phase === 1 ? 1 : ((phase % 1) + 1) % 1) * n - 0.5;
  const k = Math.floor(f);
  if (chained && (k < 0 || k >= n - 1)) {
    const i = k < 0 ? 0 : n - 1;
    return { position: x[i]! + (f - i) * dt * v[i]!, rate: v[i]! };
  }
  const i = k < 0 ? n - 1 : k, j = (i + 1) % n, u = f - k;
  const secant = (x[j]! - x[i]!) / dt;
  const a = v[i]! + v[j]! - 2 * secant;
  const b = 3 * secant - 2 * v[i]! - v[j]!;
  return {
    position: x[i]! + dt * u * (v[i]! + u * (b + u * a)),
    rate: v[i]! + u * (2 * b + 3 * u * a),
  };
}

/** Two polynomial limbs meet at a horizontal tangent 40% into ejection.
 * In local time x (foot → crest), F(0)=0, F(1)=1, F′(1)=7/4 and
 * F″(1)=0. F‴=−(18+672x⁵)/60 < 0, so neither flank can form a shelf.
 * Each limb contributes exactly its own duration fraction to the stroke. */
function lvEjection(u: number, duration: number, from: number, to: number) {
  const peak = 0.4;
  const rising = u < peak;
  const span = rising ? peak : 1 - peak;
  const x = (rising ? u : 1 - u) / span;
  const x6 = x ** 6;
  const area = span * x * x * (65 - 3 * x - 2 * x6) / 60;
  return {
    position: from + (to - from) * (rising ? area : 1 - area),
    rate: (to - from) * x * (130 - 9 * x - 16 * x6) / (60 * duration),
  };
}

/** Fraction of the active longitudinal stroke. A delayed fibre finishes
 * after AVC, before the shared filling recoil. No extrapolation into a new
 * beat, even for a configured delay longer than the available IVRT. */
export function lvActivation(tm: CycleTimings, phase: number, delayPhase = 0) {
  const duration = tm.ejectionEndS - tm.ejectionStartS;
  const lag = Math.max(0, Math.min(delayPhase * tm.rrS, tm.mitralOpenS - tm.ejectionEndS));
  const u = (phase * tm.rrS - tm.ejectionStartS - lag) / duration;
  return lvEjection(Math.max(0, Math.min(1, u)), duration, 0, 1);
}

/** A limb with speed V − (V − B)·|u|^p returns duration·(pV+B)/(p+1).
 * Solve its integral for one MAPSE. In long diastoles shorten both
 * parabolic pulses together. In short diastoles let E and A overlap:
 * a positive speed B at their junction avoids a stop and restart. */
function recoilProfile(tm: CycleTimings, ph: PhysiologyConfig, plane: AnnularMotionResult) {
  const early = ph.ePrimeSeptalCmps / ph.mapseCm;
  const atrial = tm.hasAWave ? early * ph.aPeakMps / ph.ePeakMps : 0;
  const onset = tm.hasAWave ? tm.aStartS : tm.rrS;
  const capacity = early * (onset - tm.mitralOpenS) + atrial * (tm.rrS - onset);
  const width = Math.min(1, 1.5 / capacity);
  // With dominant E, the trough may follow atrial onset by up to a
  // quarter of the A window. Keep at least 20% relief between crests.
  const delay = early > atrial ? Math.min((tm.rrS - onset) / 4,
    Math.max(0, 1.5 - capacity) / (early - atrial)) : 0;
  const split = onset + delay;
  let de = width * (split - tm.mitralOpenS), da = width * (tm.rrS - split);
  if (width < 1 && atrial > 0) {
    // When both parabolas fit, keep the filling solver's residual stroke
    // at atrial onset. This anchors diastasis without copying its velocity.
    const remaining = materialSpline(
      plane.longitudinal, plane.longitudinalVelocity, tm.rrS, onset / tm.rrS,
    ).position;
    const eDuration = 1.5 * (1 - remaining) / early;
    const aDuration = 1.5 * remaining / atrial;
    if (eDuration > 0 && eDuration <= onset - tm.mitralOpenS && aDuration > 0 && aDuration <= tm.rrS - onset) {
      de = eDuration;
      da = aDuration;
    }
  }
  const eRise = Math.min(de / 2, tm.eAccelS, onset - tm.mitralOpenS);
  const aRise = 0.4 * da;
  // A slow recoil can stretch the falling limb several times longer
  // than the upstroke. Increase curvature near its crest by subtracting
  // c·u²(1−u)³ from the normalized velocity. Its integral is c/60.
  // On a parabolic limb the normalized drop's derivative divided by u
  // is 2 + c·(1−u)²(2−5u), with positive minimum 2 − 0.16c for c ≤ 6.
  const curve = Math.min(6, Math.max(0, ((de - eRise) / Math.max(1e-6, eRise)) ** 2 - 4));
  // Spend available diastasis first, then solve the shared trough for
  // the missing area when E′ runs into A′.
  de = Math.min(split - tm.mitralOpenS, eRise + (de - eRise) / (1 - curve / 40));
  const full = early * de + atrial * da;
  const junction = de - eRise + aRise;
  const loss = curve * (de - eRise) / 60;
  const trough = Math.min(0.8 * Math.min(early, atrial),
    Math.max(0, 3 - 2 * full + 3 * loss * early) / (junction + 3 * loss));
  const target = 1 + loss * (early - trough);
  // A custom RR may be too short to deliver MAPSE at the declared speeds.
  // Limit flattening on fused beats and normalize both position and rate.
  const power = Math.min(2.4, (target - trough * junction) / Math.max(1e-6, full - target));
  const integral = (power * full + trough * junction) / (power + 1) - loss * (early - trough);
  const eArea = (power * early * de + trough * (de - eRise)) / (power + 1) - loss * (early - trough);
  return { split, early, atrial, de, da, eRise, aRise, trough, power, integral, eArea, curve };
}

function lvRecoil(t: number, tm: CycleTimings, r: ReturnType<typeof recoilProfile>) {
  const e = t < r.split;
  const elapsed = t - (e ? tm.mitralOpenS : r.split);
  const rise = e ? r.eRise : r.aRise;
  const rising = elapsed < rise;
  const span = rising ? rise : (e ? r.de : r.da) - rise;
  const peak = e ? r.early : r.atrial;
  const base = rising === e ? 0 : r.trough;
  const u = Math.min(1, Math.abs(elapsed - rise) / span);
  let drop = (peak - base) * u ** r.power;
  let area = span * u * (peak - drop / (r.power + 1));
  // Spread the recoil crest into its shoulders without moving the peak
  // or the E′/A′ split. The added area u^(p+1)·(1−u²)³ vanishes at both
  // ends. A prolonged early limb already has its own curvature correction.
  if (!e || !r.curve) {
    const shoulder = 0.58 * drop * (1 - u * u) ** 2;
    area += span * shoulder * u * (1 - u * u) / (r.power + 1);
    drop -= shoulder * (1 - u * u * (r.power + 7) / (r.power + 1));
  }
  if (e && !rising && r.curve) {
    const knee = (peak - base) * r.curve * u * u;
    drop += knee * (1 - u) ** 3;
    area -= span * knee * u * (1 / 3 - u * (3 / 4 - u * (3 / 5 - u / 6)));
  }
  const crest = (e ? 0 : r.eArea) + rise * (r.power * peak + (e ? 0 : r.trough)) / (r.power + 1);
  return {
    position: 1 - (rising ? crest - area : crest + area) / r.integral,
    rate: -(peak - drop) / r.integral,
  };
}

type LvStroke = {
  from: number;
  to: number;
  recoil: ReturnType<typeof recoilProfile> | null;
};

/** Evaluate valve events at their actual instants, even between knots.
 * The chained filling solver supplies the return when no periodic curve
 * can describe consecutive beats with different end volumes. */
function lvMotionAt(
  tm: CycleTimings, stroke: LvStroke, phase: number,
  x: Float64Array, v: Float64Array,
) {
  const { from, to, recoil } = stroke;
  const { rrS, ejectionStartS: start, ejectionEndS: end } = tm;
  const t = phase * rrS;
  if (t <= start) return { position: from, rate: 0 };
  if (t < end) return lvEjection((t - start) / (end - start), end - start, from, to);
  if (!recoil) {
    const first = Math.ceil(end / rrS * x.length - 0.5);
    if (phase * x.length <= first + 0.5) return { position: to, rate: 0 };
    return materialSpline(x, v, rrS, phase, true);
  }
  if (t <= tm.mitralOpenS) return { position: to, rate: 0 };
  return lvRecoil(t, tm, recoil);
}

/** The fibrous plane still follows chamber volume (including MR and AR).
 * The myocardial reference fibre completes its own stroke at AVC. */
export function lvMaterialStroke(
  plane: AnnularMotionResult, tm: CycleTimings, ph: PhysiologyConfig, chain?: ChainedBeat,
) {
  const n = plane.longitudinal.length;
  const longitudinal = Float64Array.from(plane.longitudinal);
  const longitudinalVelocity = Float64Array.from(plane.longitudinalVelocity);
  const first = Math.ceil(tm.ejectionEndS / tm.rrS * n - 0.5);
  const lvStroke = {
    from: chain?.startLongitudinal ?? 0,
    to: chain ? longitudinal[first]! : 1,
    recoil: chain ? null : recoilProfile(tm, ph, plane),
  };
  for (let i = 0; i < (chain ? first + 1 : n); i++) {
    const m = lvMotionAt(tm, lvStroke, (i + 0.5) / n, longitudinal, longitudinalVelocity);
    longitudinal[i] = m.position;
    longitudinalVelocity[i] = m.rate;
  }
  return { lvStroke, longitudinal, longitudinalVelocity };
}

/** Isovolumic reshaping has zero net displacement. Its derivative gives
 * the two opposed lobes of each transient, timed to that side's valves. */
export function isovolumicMotion(t: number, tm: CycleTimings, referenceCmps: number, rv: boolean) {
  const close = rv ? tm.pulmonaryCloseS : tm.ejectionEndS;
  const relax = t > close;
  const start = relax ? close + 0.002 : rv ? tm.tvcS : tm.mvcS;
  // Keep the LV relaxation margin. Allow the RV free wall to move
  // closer to tricuspid opening so its last lobe joins early recoil.
  const opening = relax ? (rv ? tm.tricuspidOpenS : tm.mitralOpenS)
    : (rv ? tm.pulmonaryOpenS : tm.ejectionStartS);
  const end = opening - (relax && !rv ? 0.006 : 0.002);
  if (t <= start || t >= end || end - start < (rv ? 0.014 : 0.016))
    return { position: 0, rate: 0 };
  // Pressure transients persist even with slow longitudinal recoil. A
  // residual speed plus a contractile component keeps both lobes visible.
  // Normalize by max |sin(2u) sin(u)^(p−2)| at sin²(u)=(p−1)/p.
  const reference = Math.min(1, referenceCmps / (rv ? 13 : 11));
  const peak = relax ? -(1.85 + 0.65 * reference) : 0.94 + 2.85 * reference;
  // Brisk shortening leads the pressure reversal. Slow recoil delays
  // it and widens the initial lobe. Warp the displacement and include
  // the chain rule in the velocity so both lobes still cancel exactly.
  const x = (t - start) / (end - start);
  const skew = (relax ? -0.32 : 0.36) * (reference - 0.68);
  const u = Math.PI * (x + skew * x * (1 - x));
  const exponent = (rv ? 2.12 : 2.24) + 0.28 * (1 - reference);
  const amplitude = peak * Math.sqrt(exponent) / (2 * (1 - 1 / exponent) ** ((exponent - 1) / 2));
  return {
    position: 2 * amplitude * (end - start) * Math.sin(u) ** exponent / (Math.PI * exponent),
    rate: amplitude * Math.sin(2 * u) * Math.sin(u) ** (exponent - 2) * (1 + skew * (1 - 2 * x)),
  };
}

export function annularKinematics(t: BeatTables, phase: number) {
  const p = t.chained && phase === 1 ? 1 : ((phase % 1) + 1) % 1;
  const mitral = materialSpline(t.mitralPlane, t.mitralPlaneVelocity, t.rrS, p, t.chained);
  const lv = lvMotionAt(t.timings, t.lvStroke, p, t.longitudinal, t.longitudinalVelocity);
  const rv = materialSpline(t.rvLongitudinal, t.rvLongitudinalVelocity, t.rrS, p, t.chained);
  const volume = materialSpline(t.lvVolumeMl, t.volumeSlopes, t.rrS, p, t.chained);
  const span = Math.max(1e-6, t.edvMl - t.esvMl);
  const iso = isovolumicMotion(p * t.rrS, t.timings, t.septalRecoilCmps, false);
  const rvIso = isovolumicMotion(p * t.rrS, t.timings, t.tricuspidPeakCmps, true);
  return {
    lv, mitral, rv, iso, rvIso, volume,
    phase: p, timings: t.timings, stroke: t.lvStroke.to - t.lvStroke.from,
    // Only the annuli need a differentiable diameter. The cavity and
    // blood flow retain the original time interpolation of their volumes.
    ringContraction: (t.edvMl - volume.position) / span,
    ringRate: -volume.rate / span,
  };
}

export type MaterialMotion = ReturnType<typeof annularKinematics>;
