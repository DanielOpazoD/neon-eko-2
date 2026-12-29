import type { PhysiologyConfig, RhythmConfig, HemodynamicConfig } from '@/cases/schema';
import { smoothstep } from '@/core/vec3';
import { lvMaterialStroke, volumeSlopes } from './materialMotion';
import { rvMaterialStroke, solveAnnularMotion } from './annularMotion';
import {
  aorticPulse,
  meanPulmonaryPressureMmHg,
  pulmonaryAccelerationTimeS,
  type BeatOptions,
  type BeatTables,
} from './cycleState';
import { lvotNarrowing, solveLvotObstruction } from './outflow';
import { tricuspidRegurgitation } from './rightHeartFlow';
import {
  aorticStenosisSeverity,
  aWaveShape,
  computeCycleTimings,
  ejectionShape,
  eWaveFlowShape,
  eWaveShape,
} from './timing';

export {
  aorticPressureFraction,
  cycleStateAt,
  DIASTASIS_OPENING,
  meanPulmonaryPressureMmHg,
  pulmonaryAccelerationTimeS,
  sampleTable,
  valveEventTimes,
  type BeatOptions,
  type BeatTables,
  type ChainedBeat,
  type CycleState,
} from './cycleState';

/** Left atrial pressure (mmHg) under a regurgitant mitral valve: the 15 the model has always assumed, not a case value. */
const MR_LA_PRESSURE_MMHG = 15;
/** The least a beat ejects forward (mL), the floor the forward stroke volume always had. */
const MIN_FORWARD_ML = 5;
/** Fraction of the prolapse orifice still guided by the initial leaflet slit. */
export const PROLAPSE_SLIT_FRACTION = 0.5;
/**
 * Time constant (s) of isovolumic relaxation: a typical normal value of the monoexponential τ (some 30–50 ms), taken as an
 * assumption for every case (decision 245). It shapes the fall of the regurgitant jet's speed; where it ends, at mitral
 * opening, is the case's own.
 */
const LV_RELAXATION_TAU_S = 0.045;

const BEAT_TABLES_CACHE = new Map<string, BeatTables>();
const BEAT_TABLES_CACHE_MAX = 64;

export function buildBeatTables(
  rrS: number,
  physiology: PhysiologyConfig,
  rhythm: RhythmConfig,
  hemo: HemodynamicConfig,
  opts: BeatOptions = {},
): BeatTables {
  const n = opts.n ?? 512;
  const preload = opts.preloadFactor ?? 1;
  const af = opts.chain;
  const cacheKey = af
    ? null
    : JSON.stringify([
        rrS,
        physiology,
        rhythm,
        hemo,
        n,
        preload,
        opts.aWave ?? null,
        opts.outflow ?? null,
        Boolean(opts.atrialVolumeReference),
      ]);
  if (cacheKey !== null) {
    const cached = BEAT_TABLES_CACHE.get(cacheKey);
    if (cached) {
      BEAT_TABLES_CACHE.delete(cacheKey);
      BEAT_TABLES_CACHE.set(cacheKey, cached);
      return cached;
    }
  }
  const timings = computeCycleTimings(
    rrS,
    physiology,
    { ...rhythm, type: opts.aWave === false ? 'atrial-fibrillation' : rhythm.type },
    af?.previousRrS ?? rrS,
  );
  const svNominal = physiology.edvMl - physiology.esvMl;
  // in atrial fibrillation a beat ejects what the diastole before it filled, from the case's end-systolic volume
  const edv = af ? physiology.esvMl + af.ejectMl : physiology.edvMl * (0.85 + 0.15 * preload);
  const svTotal = af ? af.ejectMl : svNominal * preload; // EDV − ESV: everything that leaves the LV in systole (forward + regurgitant)
  const dt = rrS / n;

  // Regurgitant jets (spec 63): velocity from the simplified Bernoulli pressure difference, volume = ERO × VTI.
  // AR decays through diastole with the case's pressure half-time. MR runs from mitral closure to mitral opening, driven
  // by the left ventricle's pressure over the atrium's (decision 245): it used to follow the ejection ±20 ms at a speed
  // set by the arterial pressure alone, so it lasted 314–339 ms instead of the 400–475 ms from closure to opening, and in
  // the obstructive cardiomyopathy it read 5.24 m/s where the ventricle pushes against a 64 mmHg outflow gradient too.
  const mrFlow = new Float32Array(n);
  const mrVelocity = new Float32Array(n);
  const arFlow = new Float32Array(n);
  const mr = hemo.regurgitation.mr;
  const ar = hemo.regurgitation.ar;
  // Peak AR velocity develops during relaxation after aortic closure, then
  // decays exponentially at the case's pressure half-time.
  const arDrivingMmHg =
    hemo.diastolicBpMmHg + 0.35 * (hemo.systolicBpMmHg - hemo.diastolicBpMmHg) - 12;
  const arVmax = ar && ar.eroaCm2 > 0 ? Math.sqrt(Math.max(1, arDrivingMmHg) / 4) : 0;
  const arPht = ar?.phtMs ?? 450;
  const et = timings.ejectionEndS - timings.ejectionStartS;
  // left ventricular pressure (mmHg) at time t of the beat, with an outflow gradient during ejection
  const lap = MR_LA_PRESSURE_MMHG;
  const dbp = hemo.diastolicBpMmHg,
    sbp = hemo.systolicBpMmHg;
  const ivr = Math.max(0.01, timings.mitralOpenS - timings.ejectionEndS);
  const lvPressure = (t: number, gradient: (t: number) => number): number => {
    if (t < timings.mvcS || t >= timings.mitralOpenS) return lap;
    if (t < timings.ejectionStartS) {
      // isovolumic contraction: from the atrium's pressure to the aorta's diastolic one
      const x =
        (t - timings.mvcS) / Math.max(1e-3, timings.ejectionStartS - timings.mvcS);
      return lap + (dbp - lap) * 0.5 * (1 - Math.cos(Math.PI * x));
    }
    if (t < timings.ejectionEndS) {
      const u = (t - timings.ejectionStartS) / et;
      return dbp + (sbp - dbp) * aorticPulse(u) + gradient(t);
    }
    // isovolumic relaxation: an exponential fall from the end-systolic pressure, reaching the atrium's at mitral opening
    const pEs = dbp + (sbp - dbp) * aorticPulse(1);
    const s = t - timings.ejectionEndS;
    const tail = Math.exp(-ivr / LV_RELAXATION_TAU_S);
    return lap + ((pEs - lap) * (Math.exp(-s / LV_RELAXATION_TAU_S) - tail)) / (1 - tail);
  };
  // Fraction of the case's orifice open at time t (decision 297). A holosystolic jet leaks from mitral closure to
  // opening through the whole orifice. A jet made by systolic anterior motion leaks only while the leaflet is drawn into
  // the outflow tract, with the late-peaking narrowing of the dynamic obstruction: through all of systole it carried 30 mL
  // (RF 42 %) for an orifice of 0.15 cm² the case calls mild, and left a forward stroke volume index of 20 mL/m².
  // A functional jet (tethered leaflets) is widest early and late in systole and narrowest at the pressure peak, when the
  // ventricle's own force closes it best (Schwammenthal 1994; Hung 1999).
  const samJet = mr?.timing === 'sam';
  const functionalJet = mr?.timing === 'functional';
  const prolapseJet = !opts.atrialVolumeReference && mr?.timing === 'late-systolic';
  // The P2 scallop still coapts during IVCT and the first part of ejection.
  // Separate the initial slit from the later, much larger billowing orifice.
  // Express both relative to ejection, so their timing follows the beat.
  const prolapseOnsetS = timings.ejectionStartS + 0.22 * et;
  const mrSpanS = Math.max(1e-3, timings.mitralOpenS - timings.mvcS);
  const orificeOpen = (t: number): number => {
    if (prolapseJet) {
      // The initial slit and the late billow each recruit half of a single
      // maximum area. Integrate this opening over the actual CW envelope.
      // Refunding the coapted interval's missing volume later in the beat
      // formerly more than doubled the orifice at the end of ejection.
      const u = (t - timings.ejectionStartS) / et;
      const open = PROLAPSE_SLIT_FRACTION * smoothstep(0.22, 0.33, u)
        + (1 - PROLAPSE_SLIT_FRACTION) * smoothstep(0.34, 0.84, u);
      // Leave one float32 spacing below full opening so the independently
      // rounded Q and velocity samples still satisfy Q / (100·v) ≤ EROA.
      return Math.min(open, 1 - 2 ** -23) * smoothstep(0, 0.025, timings.mitralOpenS - t);
    }
    if (functionalJet) {
      const x = Math.min(1, Math.max(0, (t - timings.mvcS) / mrSpanS));
      // Severe tethering persists even at peak closing force. The 25%
      // modulation is a model assumption (0.315–0.42 cm² in the HFrEF case).
      return 1 - 0.25 * Math.sin(Math.PI * x);
    }
    if (!samJet) return 1;
    if (t <= timings.ejectionStartS || t >= timings.ejectionEndS) return 0;
    return opts.outflow?.dynamicObstruction
      ? lvotNarrowing(1, true, (t - timings.ejectionStartS) / et)
      : 1;
  };
  let mrVmax = 0,
    mrVti = 0,
    mrEffVti = 0; // ∫ open fraction · v dt (cm): regurgitant volume = ERO × this
  const fillMr = (gradient: (t: number) => number): void => {
    mrVmax = 0;
    mrVti = 0;
    mrEffVti = 0;
    if (!mr || mr.eroaCm2 <= 0) return;
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) * dt;
      const f = orificeOpen(t);
      const pressureSpeed = Math.sqrt(Math.max(0, lvPressure(t, gradient) - lap) / 4);
      // Pressure sets an upper bound on jet speed. In the prolapsing valve
      // the first narrow slit dissipates part of that head. The developed
      // jet reaches Bernoulli speed as the scallop loses leaflet support.
      const v = prolapseJet
        ? pressureSpeed * (
            0.64 * smoothstep(prolapseOnsetS, timings.ejectionStartS + 0.30 * et, t) +
            0.36 * smoothstep(prolapseOnsetS, timings.ejectionStartS + 0.65 * et, t)
          )
        : f > 0 ? pressureSpeed : 0;
      mrFlow[i] = v * 100 * mr.eroaCm2 * f;
      mrVelocity[i] = v;
      mrVti += v * 100 * dt;
      mrEffVti += f * v * 100 * dt;
      mrVmax = Math.max(mrVmax, v);
    }
  };
  // first without the outflow gradient, which needs the forward flow the regurgitation leaves; then with it
  fillMr(() => 0);
  let arVti = 0;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) * dt;
    if (arVmax > 0) {
      const tDia =
        t >= timings.ejectionEndS ? t - timings.ejectionEndS : t + rrS - timings.ejectionEndS; // time since AV closure
      // Build the reverse pressure gradient over IVRT and extinguish it
      // during the next IVCT. The half-pressure clock starts at the crest
      // and runs continuously through the R wave.
      const rise = opts.atrialVolumeReference ? 0 : Math.min(LV_RELAXATION_TAU_S, 0.6 * ivr);
      const remaining = rrS - et - tDia;
      const gate = rise > 0
        ? Math.sin(Math.PI / 2 * Math.min(1, tDia / rise)) * smoothstep(0, 0.022, remaining)
        : Number(remaining > 0);
      const v = gate * arVmax * Math.pow(2, -Math.max(0, tDia - rise) / ((2 * arPht) / 1000));
      arFlow[i] = v * 100 * ar!.eroaCm2;
      arVti += v * 100 * dt;
    }
  }
  // Use the nominal forward pulse for the pressure gradient that sets the
  // regurgitant load. A late leak redistributes the remaining stroke below.
  const stenosis = aorticStenosisSeverity(hemo.avEffectiveAreaCm2);
  const aorticShape = (u: number) => ejectionShape(u, stenosis, hemo.aorticPeakEjectionFraction);
  let shapeInt = 0;
  for (let i = 0; i < 400; i++) shapeInt += aorticShape((i + 0.5) / 400) * (et / 400);
  if (mr && mr.eroaCm2 > 0) {
    const kFirst = Math.max(5, svTotal - mr.eroaCm2 * mrEffVti) / shapeInt;
    const aorticFirst = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) * dt;
      if (t > timings.ejectionStartS && t < timings.ejectionEndS)
        aorticFirst[i] = kFirst * aorticShape((t - timings.ejectionStartS) / et);
    }
    const obstruction = opts.outflow
      ? solveLvotObstruction(
          { n, rrS, timings, aorticFlowMlps: aorticFirst },
          opts.outflow.lvotAreaCm2,
          hemo.lvotPeakGradientMmHg,
          opts.outflow.dynamicObstruction,
        )
      : null;
    // the valvular and the subaortic gradients are in series and add
    fillMr((t) => {
      const q = aorticFirst[Math.min(n - 1, Math.floor(t / dt))] ?? 0;
      if (q <= 0) return 0;
      const vAv = q / hemo.avEffectiveAreaCm2 / 100;
      let g = 4 * vAv * vAv;
      if (obstruction && opts.outflow) {
        const u = (t - timings.ejectionStartS) / et;
        const area =
          opts.outflow.lvotAreaCm2 * (1 - lvotNarrowing(obstruction.fMax, obstruction.dynamic, u));
        const vL = q / Math.max(0.05, area) / 100;
        g += 4 * vL * vL;
      }
      return g;
    });
  }
  // A beat cannot regurgitate more than it ejects. A short, underfilled
  // chained beat develops less pressure. At fixed loading and pressure,
  // constrain the effective area instead. In particular, opening the entire
  // late prolapse orifice holosystolically would consume more than one SV.
  if (mrVmax > 0 && mr!.eroaCm2 * mrEffVti > svTotal - MIN_FORWARD_ML) {
    const k = Math.max(0, svTotal - MIN_FORWARD_ML) / (mr!.eroaCm2 * mrEffVti);
    for (let i = 0; i < n; i++) {
      mrFlow[i] = (mrFlow[i] ?? 0) * k;
      if (af) mrVelocity[i] = (mrVelocity[i] ?? 0) * k;
    }
    mrEffVti *= k;
    if (af) {
      mrVti *= k;
      mrVmax *= k;
    }
  }
  const rvolMr = mrVmax > 0 ? mr!.eroaCm2 * mrEffVti : 0;
  const rvolAr = arVmax > 0 ? ar!.eroaCm2 * arVti : 0;
  // forward (aortic) ejection = total − MR; mitral inflow = total − AR (the AR volume enters through the aorta)
  const sv = Math.max(MIN_FORWARD_ML, svTotal - rvolMr);
  const svMitral = Math.max(5, svTotal - rvolAr);

  // Ejection: Q_ao = k·shape(u), ∫ = SV
  const kAo = sv / shapeInt;

  // Filling: E and A shapes with peak velocities; solve mitral flow area A_mv so ∫Q_mv = SV. The velocity integral is
  // taken on this table, where the next beat cuts an E wave that has not ended (decision 95): integrating the whole wave
  // left the tamponade inflow 3.2 mL (6.4%) short of its stroke volume, and the closing correction hid it.
  const eCm = physiology.ePeakMps * 100 * Math.sqrt(preload);
  const aCm = timings.hasAWave ? physiology.aPeakMps * 100 : 0;
  const aDur = timings.hasAWave ? timings.aEndS - timings.aStartS : 0;
  const aPeakTime = timings.hasAWave ? timings.aStartS + 0.5 * aDur : 0;
  const isStenoticMv = hemo.mvEffectiveAreaCm2 !== undefined && hemo.mvEffectiveAreaCm2 < 2.2;
  // Evaluate both filling waves on the same unwrapped clock. TV opens
  // earlier and the right atrial pulse finishes at its own later closure.
  const fillTime = (t: number, rv = false) =>
    timings.hasAWave && t < (rv ? timings.tvcS : timings.mvcS) ? t + rrS : t;
  const aShapeAt = (t: number, rv = false): number => {
    if (!timings.hasAWave) return 0;
    const a = aWaveShape((t - timings.aStartS) / aDur);
    // A fixed stenotic orifice carries a large residual E gradient into
    // presystole. Give its combined pulse a shorter hydraulic fall than
    // the mechanical leaflet return, preserving VTI and the CW gradient.
    return isStenoticMv && !rv && t > aPeakTime ? a ** 5 : a;
  };
  // The end of atrial contraction closes the valve: an E wave still running then decays with the second half of the A
  // wave and nothing enters after it (decision 101). Cut only by the next beat, it kept entering through the last 10 ms of
  // the beat (0.33 m/s in tamponade) and the flow and the leaflets stopped at once with the R wave.
  const tvLag = timings.tvcS - timings.mvcS;
  const eAt = (t: number, shape = eWaveFlowShape, rv = false): number => {
    const open = rv ? timings.tricuspidOpenS : timings.mitralOpenS;
    if (t <= open) return 0;
    const e = eCm * shape(t - open, timings.eAccelS, timings.eDecelS);
    const ta = rv ? t - tvLag : t;
    if (!timings.hasAWave || ta <= aPeakTime) return e;
    return e * aShapeAt(ta, rv);
  };
  // The case E and A are the peaks a Doppler trace shows, and the A wave is measured from the baseline over whatever E
  // flow is still running (decision 97). Solve `aScale` directly at `aPeakTime` (where `aShapeAt === 1`) so a decaying
  // E tail in HFrEF never erases the atrial crest. In severe rheumatic MS (sinus rhythm), preserve clear presystolic
  // accentuation above the persistent holodiastolic gradient.
  const eAtAPeak = timings.hasAWave ? eAt(aPeakTime) : 0;
  // With the later atrial peak the residual E is smaller. Preserve
  // the stenotic presystolic accentuation after VTI normalization.
  const aTargetCm =
    isStenoticMv && aCm > 0
      ? Math.max(aCm, Math.min(eCm * 0.94, eAtAPeak + 0.345 * aCm))
      : aCm;
  let aScale =
    timings.hasAWave && aCm > 0
      ? Math.max(0, Math.min(1, (aTargetCm - eAtAPeak) / aCm))
      : 0;
  // Never let fused E + A exceed the primary E peak when E > A (e.g., tachycardia E/A fusion in tamponade).
  if (aCm > 0 && eCm > aTargetCm && aScale > 0) {
    const windowMax = (scale: number): number => {
      let peak = 0;
      for (let i = 0; i < n; i++) {
        const t = fillTime((i + 0.5) * dt);
        const aShape = aShapeAt(t);
        if (aShape > 0) peak = Math.max(peak, eAt(t) + scale * aCm * aShape);
      }
      return peak;
    };
    if (windowMax(aScale) > eCm * 1.002) {
      let lo = 0,
        hi = aScale;
      for (let it = 0; it < 24; it++) {
        const mid = 0.5 * (lo + hi);
        if (windowMax(mid) > eCm * 1.002) hi = mid;
        else lo = mid;
      }
      aScale = lo;
    }
  }
  // respiration scales the early waves of each inflow and leaves atrial contraction as the case measured it (decision 108)
  const mitralEFactor = af?.mitralEFactor ?? 1;
  const tricuspidEFactor = af?.tricuspidEFactor ?? 1;
  const tr = tricuspidRegurgitation(hemo, timings, rrS, n);
  const mvVelocity = new Float32Array(n); // cm/s
  const mitralSpectral = new Float32Array(n);
  const tvVelocity = new Float32Array(n); // cm/s, with its own inflow area
  let velIntegralCm = 0; // cm (VTI of mitral inflow)
  let tvIntegralCm = 0;
  // When a forced mitral orifice area elevates transmitral E (mitral stenosis), keep tricuspid
  // inflow velocity physiological (~0.65 m/s) rather than copying the stenotic mitral velocity.
  const tvVelocityScale = hemo.mvEffectiveAreaCm2
    ? Math.min(1, 0.65 / Math.max(0.1, physiology.ePeakMps))
    : 1;
  for (let i = 0; i < n; i++) {
    const sampleTime = (i + 0.5) * dt;
    const t = fillTime(sampleTime);
    const atrial = aScale * aCm * aShapeAt(t);
    const v = eAt(t) * mitralEFactor + atrial;
    mvVelocity[i] = v;
    const spectralE = eAt(t, eWaveShape) * mitralEFactor;
    // A is a peak above baseline, including residual E. While atrial
    // contraction takes over, cross-fade the falling E into that peak.
    // Adding the full residual throughout the upslope creates an earlier,
    // higher crest on short RR beats. Do not reshape a fused or stenotic
    // signal or change the flow integral used to solve chamber volumes.
    const overlap = !isStenoticMv && eAtAPeak > 0 && aScale > 0 && t < aPeakTime
      ? aShapeAt(t) * Math.max(0, spectralE - eAtAPeak * mitralEFactor)
      : 0;
    mitralSpectral[i] = spectralE + atrial - overlap;
    const tvTime = fillTime(sampleTime, true);
    const tvAtrial = aScale * aCm * aShapeAt(tvTime - tvLag, true);
    tvVelocity[i] = (eAt(tvTime, eWaveFlowShape, true) * tricuspidEFactor + tvAtrial) * tvVelocityScale;
    // End the final interpolation interval at zero by closure. Apply
    // this before VTI normalization so no filling volume is discarded.
    if (sampleTime < timings.mvcS && sampleTime + dt > timings.mvcS)
      mvVelocity[i] = mitralSpectral[i] = 0;
    if (sampleTime < timings.tvcS && sampleTime + dt > timings.tvcS) tvVelocity[i] = 0;
    velIntegralCm += mvVelocity[i]! * dt;
    tvIntegralCm += tvVelocity[i]! * dt;
  }
  // a beat of atrial fibrillation fills through the case's orifice for as long as its diastole lasts (decision 107)
  const mvArea = af
    ? af.mvAreaCm2
    : (hemo.mvEffectiveAreaCm2 ?? svMitral / Math.max(velIntegralCm, 1e-6));
  const scaleMv =
    !af && hemo.mvEffectiveAreaCm2 ? svMitral / Math.max(mvArea * velIntegralCm, 1e-6) : 1; // enforce ∫=SV if area forced

  // Right ventricular ejection (decision 105): the forward stroke volume with a skewed shape peaking at the acceleration
  // time of the case's mean pulmonary pressure (it used to copy the aortic flow, whose peak at 0.4 of ejection gave 121 ms
  // in the normal heart and 108 ms at 72 mmHg), over the right ventricle's own ejection period (decision 162): from the
  // pulmonary opening, before the aortic one, to the pulmonary closure, after it.
  // In severe pre-capillary pulmonary hypertension (mPAP > 36 mmHg), reflected arterial pressure waves carve a
  // characteristic mid-systolic deceleration notch ("flying-W" contour) while preserving early-systolic AT and RV SV.
  const etRv = timings.pulmonaryCloseS - timings.pulmonaryOpenS;
  const mPapMmHg = meanPulmonaryPressureMmHg(hemo.paspMmHg);
  const pulmonaryAccelerationS = Math.min(
    0.6 * etRv,
    Math.max(0.12 * etRv, pulmonaryAccelerationTimeS(mPapMmHg)),
  );

  const phNotch = Math.min(1, Math.max(0, (mPapMmHg - 36) / 14));
  // Both curves share the same ejection window, pressure and acceleration
  // time. Keep the calibrated cusp excursion: the low-resistance bed sustains
  // a broader flow dome, and the high-pressure reflection affects flow more
  // than leaflet motion. Offset the incident PH wave by 3 ms at full reflection
  // to compensate for the earlier peak of the combined wave.
  const pulmonaryPulse = (mode: 'flow' | 'leaflets') => {
    const flow = mode === 'flow';
    const lowResistance = flow && !opts.atrialVolumeReference ? 1 - smoothstep(20, 36, mPapMmHg) : 0;
    const peakU = (pulmonaryAccelerationS + (flow ? 0.003 * phNotch : 0)) / etRv;
    const notchCenterU = Math.min(0.62, peakU + 0.25);
    const reboundCenterU = Math.min(0.84, notchCenterU + 0.22);
    const pvWarp = Math.log(0.5) / Math.log(Math.max(0.08, Math.min(0.85, peakU)));
    const pvExp = 2 + 0.25 * phNotch - 0.6 * lowResistance;
    const betaPeak = Math.max(1e-6, Math.pow(peakU, pvExp * peakU) * Math.pow(1 - peakU, pvExp * (1 - peakU)));
    return (u: number): number => {
      if (u <= 0 || u >= 1) return 0;
      const w = Math.pow(u, pvWarp);
      const dome = Math.pow(Math.sin(Math.PI * w), 1.6 - 0.75 * lowResistance);
      const beta = Math.pow(u, pvExp * peakU) * Math.pow(1 - u, pvExp * (1 - peakU));
      const base = 0.65 * dome + 0.35 * (beta / betaPeak);
      if (phNotch <= 0) return base;
      const width = flow ? 0.078 : 0.085;
      const dip = 1 - (flow ? 0.63 : 0.56) * phNotch * Math.exp(-0.5 * ((u - notchCenterU) / width) ** 2);
      const rebound = 1 + (flow ? 0.50 : 0.44) * phNotch * Math.exp(-0.5 * ((u - reboundCenterU) / 0.11) ** 2);
      return base * dip * rebound;
    };
  };
  const pvShape = pulmonaryPulse('flow');
  const pvDrive = pulmonaryPulse('leaflets');
  const pvAreaFraction = new Float32Array(n);
  let peakArea = 1e-6;
  let pvInt = 0;
  for (let i = 0; i < 400; i++) pvInt += pvShape((i + 0.5) / 400) * (etRv / 400);
  const forwardMl = Math.max(5, af?.rvEjectMl ?? sv - rvolAr);
  const kPv = forwardMl / pvInt;
  // Nominal periodic balance: TV inflow = pulmonary forward volume + TR volume.
  // Chained beats reuse their own nominal orifice so respiratory/AF filling is not normalized away.
  const tvArea = af?.tvAreaCm2 ?? (forwardMl + tr.volumeMl) / Math.max(tvIntegralCm, 1e-6);

  const aorticFlow = new Float32Array(n);
  const pulmonaryFlow = new Float32Array(n);
  const mitralFlow = new Float32Array(n);
  const tricuspidFlow = new Float32Array(n);
  let tricuspidFillMl = 0;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) * dt;
    if (t > timings.ejectionStartS && t < timings.ejectionEndS) {
      aorticFlow[i] = kAo * aorticShape((t - timings.ejectionStartS) / et);
    }
    const tp = (((t - timings.pulmonaryOpenS) % rrS) + rrS) % rrS;
    if (tp < etRv) {
      pulmonaryFlow[i] = kPv * pvShape(tp / etRv);
      pvAreaFraction[i] = pvDrive(tp / etRv);
      peakArea = Math.max(peakArea, pvAreaFraction[i]!);
    }
    mitralFlow[i] = (mvVelocity[i] ?? 0) * mvArea * scaleMv;
    mitralSpectral[i] = mitralSpectral[i]! * mvArea * scaleMv;
    tricuspidFlow[i] = (tvVelocity[i] ?? 0) * tvArea;
    tricuspidFillMl += tricuspidFlow[i]! * dt;
  }
  if (prolapseJet && rvolMr > 0) {
    // Before P2 loses coaptation the aorta is the only outlet. For nominal
    // cumulative ejection F, let the remaining forward fraction be (1-F)^k.
    // k = total / forward restores the full initial ejection slope, then
    // tapers forward flow as MR recruits. Difference the cumulative volumes
    // so the bins deliver exactly one forward stroke without changing MR.
    const nominalMl = aorticFlow.reduce((sum, q) => sum + q * dt, 0);
    const k = 1 + rvolMr / sv;
    let ejectedMl = 0, remainingMl = sv;
    for (let i = 0; i < n; i++) {
      if (aorticFlow[i]! <= 0) continue;
      ejectedMl += aorticFlow[i]! * dt;
      const nextMl = sv * (1 - ejectedMl / nominalMl) ** k;
      aorticFlow[i] = (remainingMl - nextMl) / dt;
      remainingMl = nextMl;
    }
  }
  // Normalize pulmonary discretization to the requested forward volume; no hidden RV closing correction.
  const pvSampledMl = pulmonaryFlow.reduce((sum, q) => sum + q * dt, 0);
  const rvVolumeChangeMl = new Float32Array(n);
  let pulmonaryStrokeVolumeMl = 0,
    rvEndVolumeChangeMl = 0;
  for (let i = 0; i < n; i++) {
    pvAreaFraction[i] = pvAreaFraction[i]! / peakArea;
    pulmonaryFlow[i] = (pulmonaryFlow[i]! * forwardMl) / Math.max(pvSampledMl, 1e-6);
    pulmonaryStrokeVolumeMl += pulmonaryFlow[i]! * dt;
    rvEndVolumeChangeMl += (tricuspidFlow[i]! - pulmonaryFlow[i]! - tr.flowMlps[i]!) * dt;
    rvVolumeChangeMl[i] = rvEndVolumeChangeMl;
  }
  // EDV is reached at MVC, after the final inflow bins of the previous A
  // wave. Count them exactly once, including for chained sinus beats.
  let terminalFillMl = 0;
  for (let i = 0; (i + 0.5) * dt < timings.mvcS; i++)
    terminalFillMl += mitralFlow[i]! * dt;
  const vol = new Float32Array(n);
  let v = edv - terminalFillMl;
  for (let i = 0; i < n; i++) {
    v += ((mitralFlow[i] ?? 0) + (arFlow[i] ?? 0) - (aorticFlow[i] ?? 0) - (mrFlow[i] ?? 0)) * dt;
    vol[i] = v;
  }
  const drift = v + terminalFillMl - edv;
  // a beat of atrial fibrillation does not close on itself: what it filled beyond what it ejected starts the next one
  if (!af) for (let i = 0; i < n; i++) vol[i] = (vol[i] ?? 0) - (drift * (i + 1)) / n;
  let minV = Infinity,
    maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    minV = Math.min(minV, vol[i] ?? 0);
    maxV = Math.max(maxV, vol[i] ?? 0); // with AR the LV keeps filling until the aortic valve opens
  }
  // contraction, wall thickening and annular motion of fibrillating beats share the case's volumes, so they run on
  // across beats that eject and fill different volumes
  const edvRef = af ? physiology.edvMl : edv;
  const esvRef = af ? physiology.esvMl : minV;

  // Chained beats (free-breathing ventricular interdependence and atrial fibrillation) drive tricuspid
  // excursion from RV volume so inspiratory RV preload augmentation never collapses TAPSE with the LV.
  // Unchained resting beats keep the nominal steady-state calibration (preserving exact Rodero CT hashes).
  const annular = solveAnnularMotion({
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
    ...(af
      ? {
          rvVolumeChangeMl,
          pulmonaryStrokeVolumeMl,
          rvNominalStrokeVolumeMl: af.rvNominalStrokeVolumeMl,
        }
      : {}),
    af,
  });

  // A chained beat carries its terminal preload into the next beat.
  // A periodic beat can solve the entire displacement with both ends known.
  const rv = af ? annular : rvMaterialStroke(timings, physiology, tricuspidFlow, tricuspidFillMl);
  const result: BeatTables = {
    n,
    timings,
    rrS,
    edvMl: af ? edvRef : maxV,
    esvMl: af ? esvRef : minV,
    strokeVolumeMl: maxV - minV,
    lvVolumeMl: vol,
    volumeSlopes: volumeSlopes(vol, rrS, !!af),
    volumeCorrectionMl: af ? 0 : drift,
    endVolumeMl: v + terminalFillMl,
    endSystoleS: annular.endSystoleS,
    endLongitudinal: annular.longitudinal[n - 1] ?? 0,
    endRvLongitudinal: rv.rvLongitudinal[n - 1] ?? 0,
    aorticFlowMlps: aorticFlow,
    aorticFlowSlopes: volumeSlopes(aorticFlow, rrS, !!af),
    aorticStenosis: stenosis,
    mitralStenosis: isStenoticMv ? 1 - smoothstep(1.1, 2.2, mvArea) : 0,
    pulmonaryFlowMlps: pulmonaryFlow,
    pvAreaFraction,
    pulmonaryAccelerationS,
    mitralFlowMlps: mitralFlow,
    mitralSpectralMlps: mitralSpectral,
    tricuspidFlowMlps: tricuspidFlow,
    tricuspidFillMl,
    tvEffectiveAreaCm2: tvArea,
    pulmonaryStrokeVolumeMl,
    rvVolumeChangeMl,
    rvEndVolumeChangeMl,
    trVelocityMps: tr.velocityMps,
    trFlowMlps: tr.flowMlps,
    // Preserve forced effective mitral orifice area (e.g. mitral stenosis); mass conservation
    // ∫Q_mv dt = svMitral is already carried by scaleMv inside mitralFlowMlps.
    mvEffectiveAreaCm2: mvArea,
    mrFlowMlps: mrFlow,
    mrVelocityMps: mrVelocity,
    arFlowMlps: arFlow,
    regurgitation: {
      mrVolumeMl: rvolMr,
      mrVmaxMps: mrVmax,
      mrVtiCm: mrVti,
      arVolumeMl: rvolAr,
      arVmaxMps: arVmax,
      arVtiCm: arVti,
      arPhtMs: arPht,
      trVolumeMl: tr.volumeMl,
      trVtiCm: tr.vtiCm,
      trVmaxMps: tr.vmaxMps,
    },
    chained: !!af,
    ...lvMaterialStroke(annular, timings, physiology, af),
    septalRecoilCmps: physiology.ePrimeSeptalCmps,
    tricuspidPeakCmps: physiology.sPrimeTricuspidCmps,
    mitralPlane: annular.longitudinal,
    mitralPlaneVelocity: annular.longitudinalVelocity,
    rvRegistration: {
      rvLongitudinal: annular.rvLongitudinal,
      rvLongitudinalVelocity: annular.rvLongitudinalVelocity,
    },
    rvLongitudinal: rv.rvLongitudinal,
    rvLongitudinalVelocity: rv.rvLongitudinalVelocity,
    ivcCollapse: af?.ivcCollapse ?? null,
    ivcBreath: af?.ivcBreath,
  };
  if (cacheKey !== null) {
    if (BEAT_TABLES_CACHE.size >= BEAT_TABLES_CACHE_MAX) {
      const oldest = BEAT_TABLES_CACHE.keys().next().value;
      if (oldest !== undefined) BEAT_TABLES_CACHE.delete(oldest);
    }
    BEAT_TABLES_CACHE.set(cacheKey, result);
  }
  return result;
}
