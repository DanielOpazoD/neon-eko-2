import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import type { CaseDefinition } from '@/cases/schema';
import { smoothstep } from '@/core/vec3';
import { ROOT_EXCURSION } from '@/simulator/anatomy/heartFrame';

/**
 * Shared jet profile, convergence sink, and inflow-wave propagation math used across
 * all hemodynamic Doppler flow primitives (mitral, tricuspid, LVOT/AV, RVOT, regurgitant jets, pulmonary veins).
 */
export interface FlowSample {
  vx: number;
  vy: number;
  vz: number;
  /** Fractional velocity dispersion (0 laminar … 1 fully turbulent). */
  dispersion: number;
  /** Longitudinal RMS spread (m/s) of the unresolved blood velocities in a developing shear layer. */
  mixingWidthMps?: number;
  /** 1 if inside a flow primitive, 0 otherwise. */
  present: number;
}

/** Signed projections of the filling and regurgitant components on one received Doppler ray. */
export interface DiastolicRay {
  dx: number;
  dy: number;
  dz: number;
  mitral: number;
  aorticRegurgitation: number;
  /** Magnitude (m/s) of the AR jet vector at the sampled point, isolated from overlapping mitral inflow. */
  arSpeed?: number;
}

/**
 * Colour M-mode flow propagation velocity (cm/s) of a case. The guideline cut-offs for raised filling pressure are a septal
 * E/e′ above 15 and an E/Vp of 2.5 or more (Nagueh et al., J Am Soc Echocardiogr 2009; 22:107–133), so at that pressure
 * Vp = 6·e′ septal; the proportion is kept at every e′ as a declared assumption. It gives 66 cm/s for the normal e′ of
 * 11 cm/s (normal Vp above 50 cm/s) and 36 cm/s for an impaired-relaxation e′ of 6 cm/s.
 */
export function flowPropagationCmps(c: CaseDefinition): number {
  return Math.min(120, Math.max(15, 6 * c.physiology.ePrimeSeptalCmps));
}

/**
 * Length (cm) of the inflow core beyond the annulus through the open mitral leaflet tips so both
 * early (E) and late-diastolic (A, after annular recoil) inflow preserve full orifice velocity at
 * the standard ASE leaflet-tip PW sampling plane.
 */
export const INFLOW_CORE_CM = 1.8;

/**
 * Distance (cm) beyond the tips over which the inflow core falls to half its velocity. The conventional Vp follows the
 * contour at half the maximal inflow velocity for 4 cm into the ventricle (Garcia et al., J Am Coll Cardiol 1998; 32:865–875,
 * as described by Chakraborty et al. 2019), so the core keeps ≥ 0.55·vTips at +4 cm even in short ventricles
 * (8.0–8.5 cm LV in severe AS / PH) after accounting for annular recoil.
 */
const INFLOW_DECAY_CM = 7.4;

/** Fraction of the core velocity left `zr` cm beyond the annulus, fading gently before the apex (longer fade for stenotic jets). */
export function inflowAxial(zr: number, lengthNow: number, isStenotic = false): number {
  const apexFade = isStenotic
    ? smoothstep(0.12, 1.0, lengthNow - zr)
    : smoothstep(0.2, 0.85, lengthNow - zr);
  return apexFade / (1 + Math.max(0, zr - INFLOW_CORE_CM) / INFLOW_DECAY_CM);
}

const SHEAR_ORIFICE_CM = 0.25;
const SHEAR_GROWTH = 0.25;

/**
 * Shear layer of a regurgitant or stenotic jet: ~1.1 mm wide at its orifice, feathering organically downstream.
 */
export const FAST_JET_SHEAR = { orifice: 0.11, growth: 0.085 } as const;
/** Stenotic mitral inflow shear beyond the restricted leaflet tips. */
const MS_INFLOW_SHEAR = { orifice: 0.14, growth: 0.23 } as const;
const ANNULAR_SPEED_FRACTION = 0.76;
const MS_GATE_RADIUS_CM = 0.32;

// The receive volume straddles the annulus. Blood accelerates through the
// throat even where d(Q/A)/dz of the atrial hemisphere alone reaches zero.
function throatSpread(speed: number, re: number, zr: number): number {
  return speed * (1 / ANNULAR_SPEED_FRACTION - 1) * Math.min(1, 2 * MS_GATE_RADIUS_CM / re) *
    fadeOut(Math.abs(zr), 0.25, 0.5);
}

export const SLOW_SHEAR = { orifice: SHEAR_ORIFICE_CM, growth: SHEAR_GROWTH } as const;
export type Shear = { orifice: number; growth: number };

/** Logistic fall of a jet's velocity at `rho` from its axis, with ½ at `rHalf` over a layer `w` wide. */
function logisticFall(rho: number, rHalf: number, w: number): number {
  return 1 / (1 + Math.exp((3 * (rho - rHalf)) / w));
}

/**
 * Centreline speed of a jet, as a fraction of its orifice speed, at distance x from an orifice of diameter d (decision
 * 240): a round turbulent jet decays as U_c/U_J = B/(x/d) with B = 5.8 (Pope, Turbulent Flows, 2000, eq. 5.6, on the
 * measurements of Hussein, Capp & George 1994), so it keeps its speed over its first B·d.
 */
export const JET_DECAY_B = 5.8;
export function freeJetCentreline(x: number, dCm: number): number {
  return x <= JET_DECAY_B * dCm ? 1 : (JET_DECAY_B * dCm) / x;
}

/** Where the SAM–septal contact narrows the outflow tract (cm along the aortic axis from the valve) and over what length. */
export const LVOT_OBSTRUCTION_T = -0.6;
export const LVOT_OBSTRUCTION_SIGMA_CM = 0.45;

export function jetProfile(
  rho: number,
  rHalf: number,
  s: number,
  shear: Shear = SLOW_SHEAR,
): number {
  const w = shear.orifice + shear.growth * Math.max(0, s);
  if (rho >= rHalf + 3 * w) return 0;
  return logisticFall(rho, rHalf, w) / logisticFall(0, rHalf, w);
}

/** Distance from the axis beyond which a jet carries no velocity (0.01 % of its core). */
export function jetReach(rHalf: number, s: number, shear: Shear = SLOW_SHEAR): number {
  return rHalf + 3 * (shear.orifice + shear.growth * Math.max(0, s));
}

/**
 * A Gaussian velocity exp(-r²/(2σ²)) has squared-velocity integral πσ². Integrate
 * the orifice profile once per case to match that momentum as its core mixes.
 */
export function jetMomentumRadius(neckHalf: number): number {
  if (neckHalf <= 0) return 0;
  const step = jetReach(neckHalf, 0, FAST_JET_SHEAR) / 64;
  let integral = 0;
  for (let i = 0; i < 64; i++) {
    const r = (i + 0.5) * step;
    const speed = jetProfile(r, neckHalf, 0, FAST_JET_SHEAR);
    integral += 2 * r * speed * speed * step;
  }
  return Math.sqrt(integral);
}

/** 1 before `from`, 0 after `to`: the end of a jet or of a convergence zone. */
export function fadeOut(s: number, from: number, to: number): number {
  return 1 - smoothstep(from, to, s);
}

const FUNNEL_FADE_FROM_CM = 2;
export const FUNNEL_FADE_TO_CM = 3;

export const LVOT_ENTRANCE_T = -0.8;
/**
 * Weight (0..1) of the apex→valve line in the outflow velocity DIRECTION at `stationCm` along the
 * aortic axis and `radial` (distance from that axis / LVOT radius). Ejected blood reaches the tract
 * from the apex and turns onto the aortic axis, which it follows from the annulus on (0 at t >= 0,
 * 1 from 1.2 cm below). The bend is carried by the core: toward the septum and the anterior
 * mitral leaflet the streamlines run along the tract walls (0 from 0.8 of the radius). Where the
 * entrance corridor fades into the basal LV, beneath the mitral leaflets, blood converges on the
 * tract from the side and the tract axis is kept (back to 0 at 2.4 cm).
 */
export function lvotApexBlend(stationCm: number, radial: number): number {
  return (
    smoothstep(0, -1.2, stationCm) *
    (1 - smoothstep(-1.5, -2.4, stationCm)) *
    (1 - smoothstep(0.4, 0.8, radial))
  );
}

/**
 * In an unobstructed tract the turn is distributed along the streamlines.
 * The centre follows the valve axis through the cusps; neighbouring streamlines
 * keep some of the incoming apical momentum as far as the sinuses. A turn
 * completed simultaneously across the full section causes a transverse
 * velocity trough at the annulus. Leave the wall-aligned layer unchanged.
 */
export function openTractApexBlend(stationCm: number, radial: number): number {
  const turn = fadeOut(stationCm, -0.85, 0.28);
  const delayed = 0.46 * smoothstep(0, 0.13, radial) * fadeOut(stationCm, 0.65, 2.55);
  return (turn + delayed * (1 - turn)) * fadeOut(radial, 0.76, 0.85);
}
/** Longitudinal extent of the dynamic SAM convergence. Upstream the open conduit
 * carries stroke volume; at the obstruction its effective area sets the CW peak. */
export function samAreaLossAt(peakLoss: number, stationCm: number): number {
  const distance = (stationCm - LVOT_OBSTRUCTION_T) / LVOT_OBSTRUCTION_SIGMA_CM;
  const entrance = smoothstep(LVOT_ENTRANCE_T - LVOT_OBSTRUCTION_SIGMA_CM, LVOT_ENTRANCE_T, stationCm);
  return peakLoss * Math.exp(-0.5 * distance * distance) * entrance;
}

export const LVOT_SINK_FADE_FROM_CM = 1.1;
export const LVOT_SINK_FADE_TO_CM = 2.3;

export const LVOT_SINK_COS_FROM = 0.65;
export const LVOT_SINK_COS_TO = 0.88;
const FUNNEL_COS_FROM = 0.3;
const FUNNEL_COS_TO = 0.6;

/**
 * Weight of a convergence zone at `rho` from the axis and `upstream` cm before an orifice of radius `r`: whole over the
 * orifice, fading beside it toward the plane of the orifice, where the jet it feeds does not reach (decision 166).
 */
export function convergenceWeight(
  rho: number,
  upstream: number,
  r: number,
  cosFrom = FUNNEL_COS_FROM,
  cosTo = FUNNEL_COS_TO,
): number {
  if (upstream <= 0) return 0;
  return smoothstep(cosFrom, cosTo, upstream / Math.hypot(Math.max(0, rho - r), upstream));
}

/**
 * Maximum duration (s) of late-cycle distal inflow dissipation, matching `lvVortexState`'s
 * 60 ms pre-QRS roll-off so delayed mid/apical inflow smoothly dissipates before phase 1 → 0 wrap.
 */
export const INFLOW_TAIL_FADE_MAX_S = 0.06;

/**
 * Minimum post-horizon cycle margin (s) required to preserve both an exact +4 cm Vp reading and
 * smooth pre-QRS dissipation; narrower margins (extreme tachycardia / short AF beats where
 * `solveInflowWave` sits on the rrS discontinuity) fall back to a diastole-anchored roll-off.
 */
const MIN_VP_TAIL_FADE_S = 0.008;

/** Diastole-anchored fallback dissipation window (s), guaranteed >= 17.5 ms by `mitralOpenS <= rrS - 0.05`. */
function inflowDiastoleFallbackS(tables: BeatTables): number {
  const openS = tables.timings.mitralOpenS;
  if (!Number.isFinite(openS)) return 0;
  const diastoleS = Math.max(0, tables.rrS - openS);
  return Math.min(0.025, 0.35 * diastoleS);
}

/**
 * O(1) conservative phase-duration cap for late-cycle distal inflow dissipation when callers invoke
 * `inflowFlow` directly without a precomputed per-beat horizon cap from `inflowTailFadeCapPhase`.
 */
function defaultInflowTailFadeCapPhase(tables: BeatTables, waveCmps: number): number {
  if (!(tables.rrS > 0) || !Number.isFinite(tables.rrS)) return 0;
  const tm = tables.timings;
  const approxHorizonS = tm.mitralOpenS + 0.85 * tm.eAccelS + 4.1 / Math.max(5, waveCmps);
  const remS = tables.rrS - approxHorizonS;
  const capS =
    Number.isFinite(remS) && remS >= MIN_VP_TAIL_FADE_S
      ? Math.min(INFLOW_TAIL_FADE_MAX_S, remS)
      : inflowDiastoleFallbackS(tables);
  return Math.max(0, capS) / tables.rrS;
}

/**
 * Inflow (mL/s) that left the leaflet tips when the filling wave now `zr` cm beyond an atrioventricular annulus was there
 * (decision 102): the wave takes (zr − INFLOW_CORE_CM)/speed to arrive. Zero for a wave that would have left before the
 * beat began, when the ventricle already contracts. Beyond `INFLOW_CORE_CM`, delayed distal flow smoothly dissipates to 0
 * over the final `fadePhase` before phase wraps 1 → 0 so colour M-mode never exhibits a beat-boundary vertical cliff, while
 * preserving leaflet-tip inflow (`zr <= INFLOW_CORE_CM`) and the 4 cm Vp measurement horizon identically.
 */
export function inflowFlow(
  tables: BeatTables,
  phase: number,
  zr: number,
  waveCmps: number,
  table: Float32Array = tables.mitralFlowMlps,
  maxFadePhase?: number,
): number {
  const p = ((phase % 1) + 1) % 1;
  if (!Number.isFinite(p) || !Number.isFinite(zr)) return 0;
  const distCm = zr - INFLOW_CORE_CM;
  if (distCm <= 0) return sampleTable(table, p);
  if (!(waveCmps > 0) || !Number.isFinite(waveCmps) || !(tables.rrS > 0) || !Number.isFinite(tables.rrS)) {
    return 0;
  }
  const delayS = distCm / waveCmps;
  const delayed = p - delayS / tables.rrS;
  // Only pulses launched since the opening of this beat can reach the
  // distal chamber. The terminal A-wave bins after QRS still belong to
  // the previous beat and close at the valve without a new wavefront.
  const openS = table === tables.tricuspidFlowMlps
    ? tables.timings.tricuspidOpenS : tables.timings.mitralOpenS;
  if (delayed * tables.rrS < openS - tables.rrS / table.length) return 0;
  const q = sampleTable(table, delayed);
  if (q <= 0) return 0;
  const capPhase =
    maxFadePhase !== undefined && Number.isFinite(maxFadePhase)
      ? Math.max(0, maxFadePhase)
      : defaultInflowTailFadeCapPhase(tables, waveCmps);
  if (capPhase <= 1e-6) return q;
  // Shallower depths (distCm < 4 cm) finish their E-wave crossing at least (4 - distCm)/waveCmps earlier than the
  // +4 cm Vp horizon, so they retain a wider smooth fade budget even at 100 bpm without touching any Vp station.
  const localCapPhase = capPhase + Math.max(0, 4 / waveCmps - delayS) / tables.rrS;
  const fadePhase = Math.min(localCapPhase,
    Math.max(MIN_VP_TAIL_FADE_S, Math.min(INFLOW_TAIL_FADE_MAX_S, delayS)) / tables.rrS);
  if (fadePhase <= 1e-6 || p <= 1 - fadePhase) return q;
  // Zero first and second derivatives at the seam keep a strong late
  // tricuspid pulse smooth even when only a few columns remain.
  const u = (1 - p) / fadePhase;
  return q * u ** 3 * (10 - 15 * u + 6 * u ** 2);
}

/**
 * Filling through an atrioventricular valve (decision 166): the atrial convergence toward the orifice and the jet beyond it.
 * `zr` is the distance beyond the annulus, `r` the orifice radius. The filling wave reaches a point of the jet after the
 * distance from the orifice centre, so its front is a hemisphere around the orifice rather than a plane across the jet.
 */
export function inflowJet(
  tables: BeatTables,
  table: Float32Array,
  phase: number,
  waveCmps: number,
  dx: number,
  dy: number,
  zr: number,
  r: number,
  areaCm2: number,
  axial: (zr: number) => number,
  turbulence: number,
  out: FlowSample,
  maxFadePhase?: number,
): void {
  const rho = Math.hypot(dx, dy);
  const re = Math.sqrt(areaCm2 / Math.PI);
  const mitral = table === tables.mitralFlowMlps || table === tables.mitralSpectralMlps;
  const isStenoticAv = mitral && areaCm2 < 2.2;
  if (zr < 0) {
    // Smooth atrial convergence funnel meeting the wide mitral/tricuspid annulus continuously at 0.76x tip speed
    // so there is zero horizontal seam or premature aliasing line at zr = 0.
    const up = -zr;
    const d = Math.hypot(rho, up);
    if (d >= FUNNEL_FADE_TO_CM) return;
    const q = inflowFlow(tables, phase, 0, waveCmps, table, maxFadePhase);
    if (q <= 1) return;
    const vOrifice = q / areaCm2 / 100;
    // A restricted mitral inlet draws from a hemisphere centred on the
    // annulus. Resolve the finite receiving disk near the plane itself:
    // turn axially and match the downstream profile without a point sink.
    const msWeight = isStenoticAv ? smoothstep(2.2, 1.3, areaCm2) : 0;
    if (msWeight > 0) {
      // Outside a thin turning layer the shell speed follows Q/(2πd²).
      // Its direction turns more gradually toward the finite inlet.
      const radial = smoothstep(0, 0.3 * re, up);
      // Q matches both the annular disk at reduced speed and the hemisphere
      // one effective radius upstream (area 2πre²). Interpolate area, so
      // axial speed rises continuously as the stream contracts.
      const areaRatio = 1 / ANNULAR_SPEED_FRACTION + (2 - 1 / ANNULAR_SPEED_FRACTION) * (up / re) ** 2;
      const peak = vOrifice / areaRatio;
      const hemi = Math.min(peak, q / (200 * Math.PI * d * d)) *
        fadeOut(d, 1.45, FUNNEL_FADE_TO_CM) * convergenceWeight(rho, up, r, 0.15, 0.45);
      const disk = peak * jetProfile(rho, re * Math.sqrt(areaRatio), up, MS_INFLOW_SHEAR);
      const speed = msWeight * (disk + radial * (hemi - disk));
      const normal = up + 1.5 * r * fadeOut(up, 1.6 * re, 1.4 * r);
      if (speed > 0.01) {
        const gain = speed / Math.hypot(rho * radial, normal);
        out.vx -= dx * radial * gain;
        out.vy -= dy * radial * gain;
        out.vz += normal * gain;
        // The unresolved acceleration across the receive volume
        // broadens the lag even for laminar flow. Use |dv/du| from Q/A(u)
        // near the disk, leaving the outer PISA hemisphere coherent.
        // This keeps moving blood detectable through a full phase wrap.
        const gradient = speed * 2 * (2 - 1 / ANNULAR_SPEED_FRACTION) * up / (areaRatio * re * re);
        const width = Math.hypot(throatSpread(speed, re, zr),
          Math.min(MS_GATE_RADIUS_CM, re) * gradient * fadeOut(up, 0.5 * re, 1.05 * re));
        out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, width);
        out.dispersion = Math.max(out.dispersion, Math.min(turbulence, 0.08));
        out.present = 1;
      }
      if (msWeight === 1) return;
    }
    const rFunnel = re * 0.96 * (1 + 0.36 * up);
    const rNorm = Math.min(1.5, rho / Math.max(0.25, rFunnel));
    const radialCore = 1 / (1 + 0.48 * rNorm * rNorm);
    // Streamlines approach a finite disk, not a point sink. A broad
    // unobstructed annulus collects flow from a wider atrial cross section.
    const dEff = !isStenoticAv
      ? Math.hypot(0.52 * rho, 0.79 * re + 0.56 * up)
      : Math.hypot(0.72 * rho, 0.79 * re + up);
    const baseMag =
      vOrifice *
      Math.min(ANNULAR_SPEED_FRACTION, (0.48 * re * re) / (dEff * dEff)) *
      radialCore *
      fadeOut(d, FUNNEL_FADE_FROM_CM, FUNNEL_FADE_TO_CM) *
      convergenceWeight(rho, up + 0.24, r * 0.98, 0.18, 0.52);
    const mag = baseMag * (1 - msWeight);
    if (mag <= 0.01) return;
    const sx = -dx * 0.65,
      sy = -dy * 0.65,
      sz = r + up;
    const n = Math.hypot(sx, sy, sz);
    out.vx += (sx / n) * mag;
    out.vy += (sy / n) * mag;
    out.vz += (sz / n) * mag;
    out.dispersion = Math.max(out.dispersion, Math.min(turbulence, 0.08));
    out.present = 1;
    return;
  }
  // Sculpted transmitral/tricuspid filling flame: accelerates physiologically from the wider annulus (0.76x at
  // zr = 0) to full orifice speed at the leaflet tips (zr >= 0.65 cm), preserving exact E/A/DT/VTI/Vp at the
  // leaflet-tip PW sampling plane while rounding off outer margins smoothly.
  // A restricted inlet limits entrainment. Let the initial spread saturate
  // in the basal LV and contract gently toward the apex while retaining
  // the central column through the 4 cm propagation measurement.
  const tipU = isStenoticAv ? smoothstep(5.3, 7.5, zr) : 0;
  const downstream = Math.min(2.5, Math.max(0, zr - INFLOW_CORE_CM));
  const annulusAccel = ANNULAR_SPEED_FRACTION + (1 - ANNULAR_SPEED_FRACTION) * smoothstep(0, 0.65, zr);
  const baseRHalf = isStenoticAv
    ? re / Math.sqrt(annulusAccel) + 0.31 * smoothstep(0.65, 2.3, zr)
    : re + 0.16 * downstream;
  // Limit the roll-up to the free shear layer, preserving the propagating
  // inner column even when the interrogating ray is slightly eccentric.
  const rim = smoothstep(0.55, 0.95, rho / baseRHalf);
  let rHalf = baseRHalf * (1 - 0.68 * tipU);
  let eddy = 0;
  if (zr > 0.9 && rim > 0) {
    const phi = Math.atan2(dy, dx);
    const beat = 2 * Math.PI * phase;
    const edge = smoothstep(0.9, 2.1, zr) * rim;
    // An eccentric roll-up travels down the shear layer. The odd azimuthal
    // mode displaces opposing flanks in the same direction, avoiding rings.
    eddy = edge * (0.65 * Math.sin(2.4 * zr - 2 * beat + phi) +
      0.35 * Math.cos(3.8 * zr - 3 * beat - 2 * phi + 0.8));
    const narrowing = isStenoticAv ? 0.12 * smoothstep(1.8, 2.8, zr) * edge * fadeOut(zr, 3.35, 5.2) : 0;
    rHalf *= 1 - narrowing + (isStenoticAv ? 0.18 * fadeOut(zr, 3.9, 5.2) : 0.1) * eddy;
  }
  // The stenotic jet is confined between the leaflets until it reaches tip speed.
  // Growing its free shear layer from the annulus attenuated an off-axis tip sample
  // more than the downstream jet, advancing the 50% propagation contour in CMM.
  const development = isStenoticAv ? smoothstep(0.65, INFLOW_CORE_CM + 0.3, zr) : 1;
  const shearS = (isStenoticAv ? Math.min(zr, 2.05) : zr) * development * (1 - 0.62 * tipU);
  const jetShear = isStenoticAv ? MS_INFLOW_SHEAR : SLOW_SHEAR;
  if (rho >= jetReach(rHalf, shearS, jetShear)) return;
  const q = inflowFlow(tables, phase, Math.hypot(zr, rho), waveCmps, table, maxFadePhase);
  if (q <= 1) return;
  const rNorm = Math.min(1.5, rho / Math.max(0.25, rHalf));
  const rNorm2 = rNorm * rNorm;
  const distalTaper = 0.18 + 0.6 * smoothstep(INFLOW_CORE_CM, INFLOW_CORE_CM + 2.2, zr);
  // Off-axis laminar-to-turbulent roll-off past the stenotic leaflet tips (strictly = 1.00 on centerline rho = 0,
  // preserving PW E/A/PHT, CW mean gradient, CMM Vp, and distal flame width while softening cylindrical borders).
  const msCoreFall = isStenoticAv
    ? 0.55 * smoothstep(INFLOW_CORE_CM * 0.6, INFLOW_CORE_CM + 2.2, zr)
    : 0;
  // A developed mixing layer rounds the plug core toward a quadratic profile,
  // without changing the centreline velocity or enlarging the distal rim.
  const radialCore = isStenoticAv
    ? 1 / (1 + msCoreFall * rNorm2 * (rNorm2 + Math.max(0, 1 - rNorm2) ** 2) + 1.5 * tipU * rNorm2)
    : mitral
      ? 1 / (1 + distalTaper * rNorm2 * (rNorm2 * (1 - rim) + rim * (1 + 0.6 * smoothstep(2, 5, zr))))
      : 1 / (1 + distalTaper * rNorm2 * rNorm2);
  const profile = jetProfile(rho, rHalf, shearS, jetShear);
  // Between the open leaflets the shear layer grows from the rim, not
  // through the potential core. Preserve the central column as the
  // annulus recoils past a stationary PW gate. Leave the free jet,
  // stenotic throat and centreline propagation (Vp) unchanged.
  const throatSpeed = (q / areaCm2 / 100) * annulusAccel;
  let localSpeed = throatSpeed * radialCore * profile;
  if (mitral && !isStenoticAv && zr < INFLOW_CORE_CM + 0.8) {
    // Retain a radial gradient even centrally so a translating heart
    // changes the velocity sampled by a fixed CW or PW ray.
    const plug = 0.85 * smoothstep(0, 0.3, zr) * fadeOut(rNorm, 0.60, 0.88) *
      fadeOut(zr, INFLOW_CORE_CM, INFLOW_CORE_CM + 0.8);
    localSpeed += plug * (throatSpeed - localSpeed);
  }
  const speed = localSpeed * axial(zr);
  out.vz += speed;
  if (isStenoticAv && zr < 0.5)
    out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, throatSpread(speed, re, zr));
  // Subtle transmitral/tricuspid vortex-ring roll-up during E deceleration stays well inside the laminar
  // regime so healthy leaflets never trigger false green variance turbulence.
  let decelShear = 0;
  if (mitral || table === tables.tricuspidFlowMlps) {
    const tm = tables.timings;
    const tBeat = (((phase % 1) + 1) % 1) * tables.rrS;
    const ePeakT = tm.mitralOpenS + tm.eAccelS;
    const eEndT = Math.min(tables.rrS, ePeakT + tm.eDecelS * 1.1);
    if (tBeat > ePeakT && tBeat < eEndT && tm.eDecelS > 0.02) {
      const u = Math.min(1, (tBeat - ePeakT) / tm.eDecelS);
      decelShear = 0.03 * Math.sin(Math.PI * u);
    }
  }
  // Post-stenotic turbulence blooms downstream of the leaflet tips while the proximal LA convergence
  // and annular acceleration neck remain laminar (unchanged when turbulence <= 0.08).
  const turbNow =
    Math.min(turbulence, 0.08) + Math.max(0, turbulence - 0.08) * smoothstep(0.35, 0.95, zr);
  out.dispersion = Math.max(out.dispersion, turbNow + decelShear + 0.05 * Math.min(1, rho / r));
  if (isStenoticAv && zr > 0.35 && turbulence > 0.14) {
    // Couple spectral broadening to the fraction of jet blood in the
    // receiving volume. A constant width out to jetReach gives stationary
    // blood the full variance of the shear layer well past its outer edge.
    const msMix = (0.38 + 0.04 * eddy) * smoothstep(0.35, 0.95, zr) *
      (0.55 + 0.45 * Math.min(1, rNorm)) * (q / areaCm2 / 100) * smoothstep(0.16, 0.46, profile);
    out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, msMix);
  }
  out.present = 1;
}

/** Time constant (s) over which the diastolic LV vortex ring loses its circulation in diastasis (Fase C). */
export const LV_VORTEX_DECAY_S = 0.22;
/** The same for the smaller ring the atrial contraction rolls up: a shorter, weaker jet. */
const LV_VORTEX_A_DECAY_S = 0.12;
/** Time constant (s) of the ring's travel from the leaflet tips toward the mid cavity. */
const LV_VORTEX_TRAVEL_S = 0.11;

/**
 * Circulation of the diastolic LV vortex ring (0–1 of its peak) at time `t` (s) of the beat, and how far its core has
 * travelled from the leaflet tips toward the mid cavity (0–1). The ring rolls up at the edge of the early filling jet
 * from the middle of E acceleration, is complete in mid deceleration, then loses its circulation through diastasis; the
 * atrial contraction rolls up a second, weaker one (`aShare` of the first); by the QRS what is left has been handed to
 * the outflow tract (Kilner et al., Nature 2000;404:759-761; Pedrizzetti et al., Nat Rev Cardiol 2014;11:545-553).
 */
export function lvVortexState(
  tm: BeatTables['timings'],
  rrS: number,
  t: number,
  aShare: number,
  openSOverride?: number,
): { strength: number; travel: number } {
  const tt = t < tm.ejectionStartS ? t + rrS : t;
  const openS = openSOverride !== undefined && Number.isFinite(openSOverride) ? openSOverride : tm.mitralOpenS;
  const t0 = openS + 0.35 * tm.eAccelS;
  const t1 = openS + tm.eAccelS + 0.55 * tm.eDecelS;
  if (!(tt > t0) || !(t1 > t0)) return { strength: 0, travel: 0 };
  let s = smoothstep(t0, t1, tt) * Math.exp(-Math.max(0, tt - t1) / LV_VORTEX_DECAY_S);
  if (tm.hasAWave && aShare > 0 && Number.isFinite(tm.aStartS)) {
    const a0 = tm.aStartS < t0 ? tm.aStartS + rrS : tm.aStartS;
    const a1 = a0 + 0.6 * Math.max(0.02, tm.aEndS - tm.aStartS);
    s = Math.max(
      s,
      aShare * smoothstep(a0, a1, tt) * Math.exp(-Math.max(0, tt - a1) / LV_VORTEX_A_DECAY_S),
    );
  }
  // gone by the QRS: the isovolumic contraction and the ejection carry their own outflow, and a lingering low-velocity
  // outflow-tract stream would run into the ejection's CW/PW envelope and stretch its mean gradient
  s *= 1 - smoothstep(rrS - 0.06, rrS, tt);
  return {
    strength: Math.max(0, Math.min(1, s)),
    travel: 1 - Math.exp(-(tt - t0) / LV_VORTEX_TRAVEL_S),
  };
}

/**
 * Physiological LV diastolic vortex (Fase C; Kilner, Pedrizzetti, Sengupta): a ring rolled up at the shear layer of the
 * transmitral jet, with a Lamb–Oseen core, that travels from the leaflet tips toward the mid cavity and keeps turning
 * through diastasis — inward behind the core, apically along the jet's flank, outward ahead of it and back toward the base
 * along the walls. Asymmetric as the anterior leaflet makes it: the lobe under it, toward the outflow tract, is the larger
 * and stronger and carries the returning blood along the anteroseptal wall toward the aortic valve (`avAxis`), priming the
 * outflow tract for ejection. Inside the jet's core (the leaflet-tip PW plane, the colour M-mode line) the ring adds
 * nothing, so E, A, DT, VTI and Vp stay exact.
 */
export function sampleLvDiastolicVortex(
  tables: BeatTables,
  phase: number,
  x: number,
  y: number,
  z: number,
  zAnn: number,
  lengthNow: number,
  mvCenter: { x: number; y: number; z: number },
  avCenter: { x: number; y: number; z: number },
  avAxis: { x: number; y: number; z: number },
  ePeakMps: number,
  ePrimeSeptalCmps: number,
  out: FlowSample,
  mvAreaCm2 = 4,
  aPeakMps = 0,
  lvotAreaCm2 = Math.PI,
): void {
  const zr = z - zAnn;
  if (zr < 0.1 || zr > lengthNow - 0.25) return;

  const rr = tables.rrS;
  const t = (((phase % 1) + 1) % 1) * rr;
  const aShare = ePeakMps > 0 ? Math.min(0.75, 0.6 * (aPeakMps / ePeakMps)) : 0;
  const { strength, travel } = lvVortexState(tables.timings, rr, t, aShare);
  if (strength < 0.02) return;

  // Unit horizontal axis from mitral inflow center toward the anterior/septal LVOT (PLAX / A3C / A5C plane)
  const ox = avCenter.x - mvCenter.x;
  const oy = avCenter.y - mvCenter.y;
  const oLen = Math.hypot(ox, oy) || 1;
  const ux = ox / oLen;
  const uy = oy / oLen;

  const dx = x - mvCenter.x;
  const dy = y - mvCenter.y;
  const sOut = dx * ux + dy * uy;
  const sPerp = -dx * uy + dy * ux;
  const zeta = zr / Math.max(4, lengthNow);
  // weaker and shorter-lived where relaxation is impaired (low e′)
  const vPeak =
    Math.min(0.44, 0.36 * (ePeakMps / 0.8)) *
    Math.min(1.15, Math.max(0.45, ePrimeSeptalCmps / 9));

  let added = false;
  let lvotShare = 0;

  // 1. Anteroseptal / LVOT basal return limb (strictly anterior to the open anterior mitral leaflet, sOut > 0.85 cm)
  const wPerp = Math.exp(-(sPerp * sPerp) / (2 * 1.35 * 1.35));
  if (sOut > 0.85 && sOut < 3.4 && wPerp >= 0.04 && zeta > 0.03 && zeta < 0.86) {
    const wSide = smoothstep(0.85, 1.45, sOut) * fadeOut(sOut, 2.4, 3.4);
    const wZ = smoothstep(0.03, 0.15, zeta) * fadeOut(zeta, 0.62, 0.86);
    lvotShare = wSide * wZ * wPerp;
    const revBlend = strength * lvotShare;
    const vRet = vPeak * revBlend;
    if (vRet > 0.015) {
      // Anterior mitral leaflet separates the LVOT corridor from transmitral inflow:
      // smoothly redirect anteroseptal outflow streamlines along avAxis toward the aortic valve.
      const keep = 1 - Math.min(0.92, revBlend * 1.15);
      out.vz *= keep;
      out.vx += avAxis.x * vRet;
      out.vy += avAxis.y * vRet;
      out.vz += avAxis.z * vRet;
      out.dispersion = Math.min(out.dispersion, 0.09);
      added = true;
    }
  }

  // 2. The ring: Lamb–Oseen core at the jet's shear layer, travelling apically, larger and stronger toward the LVOT
  const re = Math.sqrt(Math.max(0.5, mvAreaCm2) / Math.PI);
  const rho = Math.hypot(dx, dy);
  const mJet = smoothstep(0.8 * re, 1.15 * re, rho);
  if (mJet > 0) {
    const wAnt = 0.5 + 0.5 * (sOut / rho);
    const rhoC = re + 0.3;
    const zNear = 0.9;
    const zFar = Math.max(zNear + 0.5, Math.min(4.2, 0.48 * lengthNow));
    const zc = zNear + (zFar - zNear) * travel;
    const core = 0.45 + 0.4 * wAnt;
    const dRho = rho - rhoC;
    const dZ = zr - zc;
    const d = Math.hypot(dRho, dZ);
    if (d > 1e-4 && d < 3.4) {
      const sc = d / core;
      // Lamb–Oseen azimuthal velocity, 1 at its peak (sc = 1.121)
      const lamb = (1 - Math.exp(-sc * sc)) / sc / 0.6382;
      const v =
        vPeak *
        strength *
        (0.35 + 0.65 * wAnt) *
        lamb *
        mJet *
        fadeOut(d, 2.4, 3.4) *
        fadeOut(zr, 0.8 * lengthNow, lengthNow - 0.25);
      if (v > 0.01) {
        // inward behind the core, apical on its inner side, outward ahead, basal on its outer side;
        // partition cleanly with the LVOT redirection limb so basal return in the anteroseptal corridor is not double-counted
        const vRho = ((v * dZ) / d) * (1 - 0.55 * lvotShare);
        const vzScale = dRho > 0 ? 1 - lvotShare : 1;
        out.vx += (vRho * dx) / rho;
        out.vy += (vRho * dy) / rho;
        out.vz += ((-v * dRho) / d) * vzScale;
        added = true;
      }
    }
  }

  if (added) {
    // The returning limb slows against the closed valve. Follow the moving
    // annulus across the LVOT/LV cavity boundary and retain only a small
    // washout in the subaortic corridor. The ring deeper in the ventricle
    // and the central transmitral inflow keep their original velocities.
    const ax = x - avCenter.x, ay = y - avCenter.y, az = z - avCenter.z - zAnn * ROOT_EXCURSION;
    const station = ax * avAxis.x + ay * avAxis.y + az * avAxis.z;
    const radialSq = ax * ax + ay * ay + az * az - station * station;
    const radiusSq = lvotAreaCm2 / Math.PI;
    const subaortic = smoothstep(-2.5, -1.6, station) * smoothstep(0.9, 1.45, sOut) *
      fadeOut(radialSq, radiusSq, 1.5 ** 2 * radiusSq);
    if (subaortic > 0) {
      const speedSq = out.vx ** 2 + out.vy ** 2 + out.vz ** 2;
      const washout = 1 / Math.sqrt(1 + speedSq / 0.06 ** 2);
      const scale = 1 - subaortic * (1 - washout);
      out.vx *= scale;
      out.vy *= scale;
      out.vz *= scale;
    }
    out.dispersion = Math.max(out.dispersion, 0.06);
    out.present = 1;
  }
}

/**
 * Physiological RV diastolic vortex ring rolled up at the shear layer of the tricuspid inflow jet
 * during E/A filling and diastasis: travels gently apically along the RV inflow flank and curves
 * basally along the RV free wall / toward the RVOT. Strictly masked outside the tricuspid leaflet-tip
 * core (`rho > 0.85 * rTv`) so tricuspid PW E/A velocities remain 100% invariant.
 */
export function sampleRvDiastolicVortex(
  tables: BeatTables,
  phase: number,
  dx: number,
  dy: number,
  zr: number,
  rvLengthCm: number,
  tvAreaCm2: number,
  out: FlowSample,
): void {
  if (zr < 0.25 || zr > rvLengthCm - 0.35) return;

  const rr = tables.rrS;
  const t = (((phase % 1) + 1) % 1) * rr;
  const tvOpenS = tables.timings.tricuspidOpenS;
  if (!Number.isFinite(tvOpenS) || rr <= 0) return;
  // Derive RV vortex circulation from tricuspid opening (`tricuspidOpenS`, preserving physiological ~20 ms TV lead)
  const { strength, travel } = lvVortexState(tables.timings, rr, t, 0.35, tvOpenS);
  if (strength < 0.04) return;

  const rho = Math.hypot(dx, dy);
  const re = Math.sqrt(Math.max(1.2, tvAreaCm2) / Math.PI);
  // Strictly clear of the central tricuspid inflow jet core (preserves TV PW E/A exact)
  const mJet = smoothstep(0.88 * re, 1.25 * re, rho);
  if (mJet <= 0) return;

  // Mildly stronger anteriorly (+y, toward RVOT) and laterally (-x, RV free wall)
  const wRvot = 0.5 + 0.5 * (dy / Math.max(1e-4, rho));
  const rhoC = re + 0.35;
  const zNear = 0.95;
  const zFar = Math.max(zNear + 0.4, Math.min(3.6, 0.48 * rvLengthCm));
  const zc = zNear + (zFar - zNear) * travel;
  const core = 0.52 + 0.25 * wRvot;
  const dRho = rho - rhoC;
  const dZ = zr - zc;
  const d = Math.hypot(dRho, dZ);
  if (d <= 1e-4 || d >= 3.0) return;

  const sc = d / core;
  const lamb = (1 - Math.exp(-sc * sc)) / sc / 0.6382;
  const vPeak = 0.22; // gentle low-pressure RV vortex recirculation (~15-22 cm/s)
  const v =
    vPeak *
    strength *
    (0.45 + 0.55 * wRvot) *
    lamb *
    mJet *
    fadeOut(d, 2.0, 3.0) *
    fadeOut(zr, 0.76 * rvLengthCm, rvLengthCm - 0.35);
  if (v > 0.015) {
    const vRho = (v * dZ) / d;
    out.vx += (vRho * dx) / rho;
    out.vy += (vRho * dy) / rho;
    out.vz += (-v * dRho) / d;
    out.dispersion = Math.max(out.dispersion, 0.05);
    out.present = 1;
  }
}

function analyzeConventionalPropagation(
  tables: BeatTables,
  mapseCm: number,
  lvLengthCm: number,
  mvAreaCm2: number,
  waveCmps: number,
  maxFadePhase: number,
): { vpCmps: number; horizonS: number } {
  const tm = tables.timings;
  const velocity = (z: number, t: number): number => {
    const phase = t / tables.rrS;
    const zAnn = mapseCm * sampleTable(tables.mitralPlane, phase);
    const zr = z - zAnn;
    if (zr < 0) return 0;
    return (
      (inflowFlow(tables, phase, zr, waveCmps, tables.mitralFlowMlps, maxFadePhase) /
        mvAreaCm2 /
        100) *
      inflowAxial(zr, lvLengthCm - zAnn, mvAreaCm2 < 2.2)
    );
  };
  const t0 = tm.mitralOpenS;
  const eEnd = Math.min(
    tables.rrS,
    t0 + 0.5,
    tm.hasAWave ? Math.max(tm.aStartS, t0 + tm.eAccelS + 0.05) : Infinity,
  );
  const tEnd = tables.rrS;
  const tips = mapseCm * sampleTable(tables.mitralPlane, t0 / tables.rrS) + INFLOW_CORE_CM;
  let vMax = 0;
  let tPeak = t0;
  for (let t = t0; t < eEnd; t += 0.001) {
    const v = velocity(tips, t);
    if (v > vMax) {
      vMax = v;
      tPeak = t;
    }
  }
  let n = 0,
    st = 0,
    sd = 0,
    stt = 0,
    std = 0,
    horizonS = tPeak;
  for (let d = 0; d <= 4.0001; d += 0.25) {
    let reached = -1;
    for (let t = t0; t < tEnd; t += 0.001)
      if (velocity(tips + d, t) >= 0.5 * vMax) {
        reached = t;
        break;
      }
    if (reached < 0) return { vpCmps: Number.NaN, horizonS: Number.NaN };
    if (reached > horizonS) horizonS = reached;
    n++;
    st += reached;
    sd += d;
    stt += reached * reached;
    std += reached * d;
  }
  return { vpCmps: (n * std - st * sd) / (n * stt - st * st), horizonS };
}

/**
 * Safe phase-duration cap for late-cycle distal inflow dissipation: leaves peak E at the tips and
 * every station along the 4 cm Vp measurement horizon strictly before fade onset, falling back to a
 * bounded pre-QRS roll-off when extreme tachycardia ends the beat before the wave reaches +4 cm.
 */
export function inflowTailFadeCapPhase(
  tables: BeatTables,
  mapseCm: number,
  lvLengthCm: number,
  mvAreaCm2: number,
  waveCmps: number,
): number {
  if (!(tables.rrS > 0) || !Number.isFinite(tables.rrS) || !(waveCmps > 0) || !Number.isFinite(waveCmps)) {
    return 0;
  }
  const { horizonS } = analyzeConventionalPropagation(
    tables,
    mapseCm,
    lvLengthCm,
    mvAreaCm2,
    waveCmps,
    0,
  );
  if (Number.isFinite(horizonS)) {
    const remS = tables.rrS - horizonS;
    if (remS >= MIN_VP_TAIL_FADE_S) {
      return Math.min(INFLOW_TAIL_FADE_MAX_S, Math.max(0, remS - 1e-4)) / tables.rrS;
    }
  }
  return inflowDiastoleFallbackS(tables) / tables.rrS;
}

/**
 * Conventional colour M-mode slope (cm/s) of an inflow wave travelling at `waveCmps`, on the inflow axis at a fixed
 * position as an M-mode line sees it: from the leaflet tips at valve opening to 4 cm beyond them, the first time the
 * velocity reaches half the early-filling maximum at the tips, fitted against depth.
 */
export function conventionalPropagation(
  tables: BeatTables,
  mapseCm: number,
  lvLengthCm: number,
  mvAreaCm2: number,
  waveCmps: number,
  maxFadePhase?: number,
): number {
  const cap =
    maxFadePhase ?? inflowTailFadeCapPhase(tables, mapseCm, lvLengthCm, mvAreaCm2, waveCmps);
  return analyzeConventionalPropagation(tables, mapseCm, lvLengthCm, mvAreaCm2, waveCmps, cap)
    .vpCmps;
}

/** Filling-wave speed (cm/s) at which the conventional slope reads `targetCmps`; the fastest tried when none is fast enough. */
export function solveInflowWave(
  tables: BeatTables,
  mapseCm: number,
  lvLengthCm: number,
  mvAreaCm2: number,
  targetCmps: number,
): number {
  let lo = Math.log(5),
    hi = Math.log(5000);
  const read = (logSpeed: number) => analyzeConventionalPropagation(
    tables, mapseCm, lvLengthCm, mvAreaCm2, Math.exp(logSpeed), 0,
  );
  const reads = (logSpeed: number) => read(logSpeed).vpCmps;
  if (!(reads(hi) > targetCmps)) return Math.exp(hi);
  for (let it = 0; it < 24; it++) {
    const mid = 0.5 * (lo + hi);
    if (reads(mid) > targetCmps) hi = mid;
    else lo = mid;
  }
  // Near the end of a short beat the last half-height crossing can
  // coincide with terminal dissipation. Within the velocity resolution
  // of the model, prefer a complete 4 cm wavefront to a truncated one.
  const solved = 0.5 * (lo + hi);
  const last = tables.rrS - MIN_VP_TAIL_FADE_S;
  const measured = read(solved);
  if (measured.horizonS > last && measured.vpCmps < 1.02 * targetCmps) {
    lo = solved;
    hi = solved + Math.log(1.02);
    if (read(hi).horizonS <= last) {
      for (let it = 0; it < 12; it++) {
        const mid = 0.5 * (lo + hi);
        if (read(mid).horizonS <= last) hi = mid;
        else lo = mid;
      }
      return Math.exp(hi);
    }
  }
  return Math.exp(solved);
}

/**
 * Pulmonary venous velocities (spec 63): S follows the annular descent (LA reservoir), blunts in
 * moderate MR and reverses during the actual regurgitant pulse in severe MR.
 * D mirrors mitral E (conduit) and Ar is atrial reversal (absent in AF).
 */
export function pulmonaryVeinPeaks(c: CaseDefinition): {
  sMps: number;
  dMps: number;
  arMps: number;
  arMinusAS: number;
} {
  const mrEro = c.hemodynamics.regurgitation.mr?.eroaCm2 ?? 0;
  const sBase = 0.55 * Math.min(1.3, c.physiology.mapseCm / 1.3);
  const s =
    mrEro <= 0.3
      ? sBase * (1 - 0.85 * (mrEro / 0.32))
      : sBase * (1 - 0.85 * (0.3 / 0.32)) - 0.52 * Math.min(1.2, (mrEro - 0.3) / 0.15);
  const mvArea = c.hemodynamics.mvEffectiveAreaCm2;
  const msConduitScale = mvArea !== undefined && mvArea < 2.5 ? Math.min(1, mvArea / 3.4) : 1;
  // Preserve the compressed atrium's nominal expiratory D peak (~47 cm/s
  // at 0.8 tamponade) independently of how much E and A overlap. Beatwise
  // respiratory modulation still comes from the actual transmitral E.
  const compressionScale = 1 - 0.17 * c.anatomy.pericardium.tamponade;
  const d = 0.58 * (c.physiology.ePeakMps / 0.8) * msConduitScale * compressionScale;
  // The cases do not supply LVEDP. Use average E/e′ as a smooth filling-load
  // proxy, excluding obstructed transmitral flow and severe primary MR.
  // The interpolation is a simulation assumption, not a pressure estimator.
  // High load gives both Ar >35 cm/s and Ar−A >30 ms (ASE 2025, Table 4).
  const ph = c.physiology;
  const organized = c.rhythm.type !== 'atrial-fibrillation' && ph.aPeakMps > 0;
  const primaryMr = mrEro >= 0.4 && c.hemodynamics.regurgitation.mr?.timing === 'late-systolic';
  const eOverEPrime = 200 * ph.ePeakMps / (ph.ePrimeSeptalCmps + ph.ePrimeLateralCmps);
  const load = msConduitScale < 1 || primaryMr ? 0 : smoothstep(8, 16, eOverEPrime);
  return {
    sMps: s, dMps: d,
    arMps: organized ? 0.24 + 0.16 * load : 0,
    arMinusAS: organized ? -0.010 + 0.055 * load : 0,
  };
}
