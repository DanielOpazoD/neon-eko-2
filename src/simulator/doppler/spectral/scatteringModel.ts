import { SPEED_OF_SOUND_MPS } from '@/core/units';
import {
  beamHalfWidthCm,
  FOCUS_HALF_APERTURE_MM,
  FOCUS_WAIST_LATERAL_MM,
  focusingGain,
  sliceHalfWidthCm,
} from '@/simulator/renderer/acoustic/acoustics';
import { DUPLEX_BMODE_SHARE, pulsedAcquisition } from '@/simulator/renderer/pulseTiming';

export { sliceHalfWidthCm };

/** Reference transmit fundamental (MHz) against which Rayleigh scattering gain is normalised. */
export const RAYLEIGH_REF_MHZ = 2.5;

/**
 * Relative backscatter intensity scaling with transmit fundamental f0.
 * Erythrocytes (a << lambda) lie in the Rayleigh regime (sigma_b ~ f0^4), whereas myocardial
 * parenchyma (TDI) exhibits a weaker frequency slope (~ f0^1.4).
 */
export function rayleighBackscatterGain(frequencyMHz: number, isTissue = false): number {
  const ratio = Math.max(0.25, frequencyMHz / RAYLEIGH_REF_MHZ);
  if (isTissue) return Math.min(3.0, Math.max(0.35, Math.pow(ratio, 1.4)));
  return Math.min(6.0, Math.max(0.15, Math.pow(ratio, 4)));
}

/**
 * Two-way acoustic sensitivity weight of a scatterer at axial offset `drCm` and transverse offsets
 * `(duCm, dvCm)` from the cursor ray at depth `depthCm`. Combines focal waist sensitivity,
 * depth-dependent lateral/elevational Gaussian beam profiles, and (for PW/TDI) the rounded axial
 * transmit-pulse/receive-gate sensitivity envelope.
 */
export function sampleVolumeWeight(
  depthCm: number,
  focusCm: number,
  drCm: number,
  duCm: number,
  dvCm: number,
  gateLengthCm: number | null,
): number {
  const wl = Math.max(0.05, beamHalfWidthCm(depthCm, focusCm));
  const we = Math.max(0.05, sliceHalfWidthCm(depthCm));
  const focal = focusingGain(depthCm, focusCm);
  const transverse = Math.exp(-2 * ((duCm * duCm) / (wl * wl) + (dvCm * dvCm) / (we * we)));
  const axial =
    gateLengthCm !== null && gateLengthCm > 0
      ? Math.exp(-2 * (drCm / (0.6 * gateLengthCm)) ** 2)
      : 1;
  return focal * focal * transverse * axial;
}

/** PW cell volume relative to a 4 mm reference gate at the two focal waists.
 * The Jacobian belongs to the integral, independently of the pressure sensitivity.
 * A change in the number of quadrature points must not change receiver gain.
 */
export function pulsedCellVolume(
  depth: number, focus: number, gate: number, lateralSpan: number, elevationSpan: number,
): number {
  return (gate / 0.4) * (lateralSpan / 1.15) * (elevationSpan / 1.05) *
    (beamHalfWidthCm(depth, focus) / 0.2) * (sliceHalfWidthCm(depth) / 0.2);
}

/** Centroids of the two halves of the phased array, in cm. */
const HALF_SPACING_CM = FOCUS_HALF_APERTURE_MM / 20;

/** Power sensitivity of the two subapertures steered to a common focus.
 * At defocus their individual lateral axes separate by 2d. Each half
 * aperture has twice the diffraction waist. Elevation uses the common lens.
 */
export function cwOverlapWidthSq(depth: number, focus: number): number {
  const d = HALF_SPACING_CM * (1 - depth / Math.max(1, focus));
  const waist = FOCUS_WAIST_LATERAL_MM / 5;
  return waist * waist + d * d;
}

export function cwOverlapWeight(depth: number, focus: number, u: number, v: number): number {
  const d = HALF_SPACING_CM * (1 - depth / Math.max(1, focus));
  const w2 = cwOverlapWidthSq(depth, focus);
  const tx = (u - d) ** 2 / w2;
  const rx = (u + d) ** 2 / w2;
  const elevation = v / sliceHalfWidthCm(depth);
  // The growing axial station area cancels the lateral and elevational
  // focusing loss for a uniform blood pool. The two beam centres still
  // separate away from focus, reducing the shared insonified volume.
  return Math.exp(-tx - rx - 2 * elevation * elevation);
}

/** Equivalent axial velocity, v·(uTx + uRx)/2. Multiplication by 2 f₀/c
 * in the baseband estimator then gives the bistatic Doppler shift.
 */
export function cwProjectedVelocity(
  depth: number, u: number, v: number, axial: number, lateral: number, elevation: number,
): number {
  const z2 = depth * depth + v * v;
  const common = depth * axial + v * elevation;
  const tx = u + HALF_SPACING_CM;
  const rx = u - HALF_SPACING_CM;
  return 0.5 * ((common + tx * lateral) / Math.sqrt(z2 + tx * tx) +
    (common + rx * lateral) / Math.sqrt(z2 + rx * rx));
}

/**
 * Characteristic residence (transit) time (s) of a scatterer crossing the finite acoustic sample
 * volume at depth `depthCm` with axial speed `vAxialMps` and cross-beam speed `vPerpMps`.
 * In CW (`gateLengthCm === null`), axial transit is unbounded and only lateral beam crossing acts.
 */
export function scattererTransitTimeS(
  vAxialMps: number,
  vPerpMps: number,
  depthCm: number,
  focusCm: number,
  gateLengthCm: number | null,
): number {
  const axialRate =
    gateLengthCm !== null && gateLengthCm > 0
      ? Math.abs(vAxialMps) / Math.max(5e-4, gateLengthCm / 100)
      : 0;
  const beamDiamM = Math.max(1e-3, (2 * beamHalfWidthCm(depthCm, focusCm)) / 100);
  const lateralRate = Math.abs(vPerpMps) / beamDiamM;
  const rate = Math.hypot(axialRate, lateralRate);
  return rate > 1e-4 ? 1 / rate : Infinity;
}

/**
 * Intrinsic transit-time spectral broadening standard deviation (m/s) caused by finite scatterer
 * dwell time inside the sample volume (Newhouse et al. 1980 / Evans & McDicken):
 *   sigma_v = (lambda / (2 * sqrt(2*pi))) / tau_transit.
 */
export function transitBroadeningMps(
  vAxialMps: number,
  vPerpMps: number,
  depthCm: number,
  focusCm: number,
  frequencyMHz: number,
  gateLengthCm: number | null,
): number {
  const tau = scattererTransitTimeS(vAxialMps, vPerpMps, depthCm, focusCm, gateLengthCm);
  if (!Number.isFinite(tau) || tau <= 0) return 0;
  const lambdaM = SPEED_OF_SOUND_MPS / Math.max(1e5, frequencyMHz * 1e6);
  return lambdaM / (2 * Math.sqrt(2 * Math.PI) * tau);
}

/** Depth-dependent pulsed Doppler timing and Nyquist ceiling (conventional or HPRF). */
export interface DepthPulsedAcquisition {
  effectiveScaleMps: number;
  maxScaleMps: number;
  prfHz: number;
  maxPrfHz: number;
  nyquistHz: number;
  depthLimited: boolean;
  effectiveDepthCm: number;
  /** True when High-PRF mode is actively firing above the unambiguous round-trip PRF. */
  hprfActive: boolean;
  /** Shallower range-ambiguity ghost sample-volume depths (cm) sampled concurrently in HPRF. */
  ghostDepthsCm: number[];
}

/** Maximum physical HPRF repetition rate (Hz) on clinical cardiac phased-array scanners. */
const HPRF_MAX_HZ = 26000;
/** Maximum HPRF multiplier over unambiguous round-trip PRF (primary + up to 2 shallower ghost gates). */
const HPRF_MAX_MULT = 3;

/**
 * Computes the physical depth-dependent PRF and Nyquist ceiling for a PW/TDI gate centred at
 * `gateDepthCm` with axial length `gateLengthCm`. Moving the gate deeper increases round-trip echo
 * time 2*(z + L_g/2)/c, reducing maxPrfHz and forcing aliasing at progressively lower velocities.
 *
 * When `hprf = true` and `requestedScaleMps` exceeds the unambiguous depth limit, High-PRF fires
 * up to 3× faster (capped at 26 kHz) at the physical cost of range ambiguity: shallower ghost
 * sample volumes appear at `gateDepthCm - k * c / (2 * prfHz)` (`k = 1, 2`).
 */
export function depthLimitedPulsedAcquisition(
  gateDepthCm: number,
  gateLengthCm: number,
  frequencyMHz: number,
  requestedScaleMps: number,
  activeFraction = 1 - DUPLEX_BMODE_SHARE,
  hprf = false,
): DepthPulsedAcquisition {
  const effectiveDepthCm = Math.max(0.5, gateDepthCm + Math.max(0, gateLengthCm) / 2);
  const acq = pulsedAcquisition(effectiveDepthCm, frequencyMHz, requestedScaleMps, activeFraction);
  if (!hprf) {
    return {
      effectiveScaleMps: acq.scaleMps,
      maxScaleMps: acq.maxScaleMps,
      prfHz: acq.prfHz,
      maxPrfHz: acq.maxPrfHz,
      nyquistHz: acq.prfHz / 2,
      depthLimited: requestedScaleMps > acq.maxScaleMps + 1e-4,
      effectiveDepthCm,
      hprfActive: false,
      ghostDepthsCm: [],
    };
  }
  const f0Hz = Math.max(1e5, frequencyMHz * 1e6);
  const hprfCapHz = Math.max(acq.maxPrfHz, Math.min(HPRF_MAX_HZ, acq.maxPrfHz * HPRF_MAX_MULT));
  const maxScaleMps = (hprfCapHz * SPEED_OF_SOUND_MPS) / (4 * f0Hz);
  // Even when HPRF is enabled, stay in single-gate mode until the requested scale exceeds unambiguous PRF,
  // while still reporting the expanded HPRF maxScaleMps so the Escala slider unlocks immediately at any depth.
  if (requestedScaleMps <= acq.maxScaleMps + 1e-4) {
    return {
      effectiveScaleMps: acq.scaleMps,
      maxScaleMps,
      prfHz: acq.prfHz,
      maxPrfHz: hprfCapHz,
      nyquistHz: acq.prfHz / 2,
      depthLimited: false,
      effectiveDepthCm,
      hprfActive: false,
      ghostDepthsCm: [],
    };
  }
  const reqPrfHz = (4 * f0Hz * requestedScaleMps) / SPEED_OF_SOUND_MPS;
  const prfHz = Math.min(reqPrfHz, hprfCapHz);
  const effectiveScaleMps = (prfHz * SPEED_OF_SOUND_MPS) / (4 * f0Hz);
  const rUnambigCm = (SPEED_OF_SOUND_MPS * 100) / (2 * prfHz);
  const ghostDepthsCm: number[] = [];
  for (let k = 1; k < HPRF_MAX_MULT; k++) {
    const rGhost = gateDepthCm - k * rUnambigCm;
    if (rGhost >= 1.2) ghostDepthsCm.push(rGhost);
  }
  return {
    effectiveScaleMps,
    maxScaleMps,
    prfHz,
    maxPrfHz: hprfCapHz,
    nyquistHz: prfHz / 2,
    depthLimited: requestedScaleMps > maxScaleMps + 1e-4,
    effectiveDepthCm,
    hprfActive: prfHz > acq.maxPrfHz + 1e-3,
    ghostDepthsCm,
  };
}

/** Fifth-order high-pass on the live receiver. Use reciprocal powers on
 * the passband to keep the response bounded even with a tiny cutoff. */
export function wallFilterPower(velocityMps: number, cutoffMps: number): number {
  if (!(cutoffMps > 0)) return 1;
  const v = Math.abs(velocityMps);
  const stop = v < cutoffMps;
  const r = stop ? v / cutoffMps : cutoffMps / v;
  const r2 = r * r, r4 = r2 * r2;
  const r10 = r4 * r4 * r2;
  return (stop ? r10 : 1) / (1 + r10);
}

/**
 * Smooth 2nd-order high-pass clutter (wall) filter power response |H(v)|^2.
 * Preserves a strict stop-band below `0.8 * wallFilterMps` to suppress stationary myocardium/valve
 * clutter while transitioning smoothly (-3 dB at `wallFilterMps`) instead of carving a hard stripe.
 */
export function clutterFilterPowerResponse(velocityMps: number, wallFilterMps: number): number {
  if (!(wallFilterMps > 0)) return 1;
  const r = Math.abs(velocityMps) / wallFilterMps;
  if (r < 0.8) return 0;
  const u = Math.min(1, (r - 0.8) / 0.2);
  const ramp = u * u * (3 - 2 * u);
  const r4 = r * r * r * r;
  return ramp * (r4 / (1 + r4));
}

/**
 * Signed Doppler shift frequency (Hz) after optional discrete-time PRF aliasing.
 * - CW (`aliasing === false`): unaliased 2*f0*v/c.
 * - PW/TDI (`aliasing === true`): wrapped modulo `prfHz` into `[-prfHz/2, +prfHz/2]`.
 */
export function aliasedDopplerShiftHz(
  velocityMps: number,
  f0Hz: number,
  prfHz: number,
  aliasing: boolean,
): number {
  const fd = (2 * f0Hz * velocityMps) / SPEED_OF_SOUND_MPS;
  if (!aliasing || !(prfHz > 0)) return fd;
  const half = prfHz / 2;
  return ((((fd + half) % prfHz) + prfHz) % prfHz) - half;
}

/**
 * Relative acoustic SNR factor from column peak power so deeply attenuated or poorly coupled gates
 * show a genuinely noisier baseline rather than normalising thermal noise to full display white.
 */
export function acousticSnrScale(columnPeakPower: number): number {
  if (!(columnPeakPower > 0)) return 0;
  // Soft saturation: strong cardiac flows (>= 0.15) keep full contrast; deep/attenuated weak flows
  // (< 0.02) progressively drop closer to the thermal noise floor.
  return columnPeakPower / (columnPeakPower + 0.015);
}
