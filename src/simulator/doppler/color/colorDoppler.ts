import { smoothstep } from '@/core/vec3';
import {
  ATTEN_NP_PER_DB,
  ELEVATION_FOCUS_CM,
  FOCUS_HALF_ELEVATION_MM,
  FOCUS_WAIST_ELEVATION_MM,
  elementPhaseK,
  SOFT_TISSUE_ATTEN_DB,
  softTissueTransmission,
  steeringGain,
} from '@/simulator/renderer/acoustic/acoustics';
import { aliasVelocity } from '@/clinical/formulas';
import { Tissue } from '@/simulator/anatomy/tissue';
import type { PolarFrame } from '@/simulator/renderer/types';
import { LUT_EDGE_COV_MAX, type ScanLut } from '@/simulator/renderer/scanConvert';
import {
  COLOR_BLEND,
  COLOR_DARK_CHROMA_BOOST,
  COLOR_DARK_LUM_HI,
  COLOR_DARK_LUM_LO,
  COLOR_EDGE_W_HI,
  COLOR_EDGE_W_LO,
  COLOR_PALETTE_DEFAULT,
  COLOR_TISSUE_PRIO_HI,
  COLOR_TISSUE_PRIO_LO,
  COLOR_VEL_ALPHA_BASE,
  COLOR_VEL_ALPHA_HI,
  COLOR_VEL_ALPHA_LO,
  COLOR_WRAP_EPS_RAD,
  colorMap,
  type ColorPaletteId,
} from '@/simulator/renderer/postprocess/colorMap';
import { untintGreenLuminance, type TintMapId } from '@/simulator/renderer/postprocess/tintMap';
import {
  CLUTTER_BLOOD_RATIO_POW,
  CLUTTER_JITTER_RAD,
  CLUTTER_SIGMA_V_MPS,
  COLOR_PACKET,
  COLOR_TURBULENT_WIDTH_K,
  COLOR_PSF_SIGMA_L0_CM,
  COLOR_PSF_SIGMA_L_SLOPE,
  colorScratch,
  colorSpectralWidthMps,
  KASAI_QUAD_BASIS,
  kasaiEstimate,
  colorPacketStrength2d,
  VALVE_CLUTTER_RATIO_POW,
  type ColorEstimate,
} from './kasaiEstimator';
import {
  adaptiveTemporalStep,
  applyColorSpatialFilter,
  colorPowerConfidence,
  DEFAULT_COLOR_SMOOTHING,
  encodeColorBreakthroughPower,
  ST_POW_ALPHA_MIN,
  type TemporalStepInput,
  type TemporalStepOutput,
} from './spatiotemporalFilter';
import { colorGainNoiseAt, colorGainNoiseProbability, type ColorNoiseCell } from './colorGainNoise';

export {
  CLUTTER_BLOOD_RATIO_POW,
  CLUTTER_JITTER_RAD,
  CLUTTER_SIGMA_V_MPS,
  VALVE_CLUTTER_RATIO_POW,
  COLOR_PACKET,
  COLOR_TURBULENT_WIDTH_K,
  colorSpectralWidthMps,
  DEFAULT_COLOR_SMOOTHING,
  KASAI_QUAD_BASIS,
  type ColorEstimate,
};

export interface ColorSettings {
  boxThetaMinRad: number;
  boxThetaMaxRad: number;
  boxRMinCm: number;
  boxRMaxCm: number;
  scaleMps: number; // Nyquist
  baselineShiftMps: number;
  /**
   * Wall filter −3 dB cutoff as asked (m/s). What filters is this request bounded to what the 8-pulse packet allows at
   * the acquired scale (`colorWallFilterCutoffMps`), so a scale lowered and raised again gives the asked filter back.
   */
  wallFilterMps: number;
  gainDb: number;
  persistence: number;
  /** Spatiotemporal adaptive smoothing strength in [0, 1] (0 = off, 0.6 = clinical default). */
  smoothing: number;
  /** Two receive lines share each colour transmit ensemble. Missing in older, single-line acquisitions. */
  parallelReceive?: boolean;
  showVariance: boolean;
  invert: boolean;
  /** Clinical Color Doppler LUT palette (presentation-only; never invalidates Kasai acquisition). */
  palette?: ColorPaletteId;
  /** Frozen only (`resolveFrozenColorSettings`): the live invert differs from the acquired one, so paint −v. */
  flipSign?: boolean;
}

export interface ColorBoxBounds {
  boxThetaMinRad: number;
  boxThetaMaxRad: number;
  boxRMinCm: number;
  boxRMaxCm: number;
}

export const COLOR_GAIN_MAX_DB = 20;

/** Radial blood-blooming dilation radius (polar samples) driven by console colour gain. */
export function colorBloomSamples(gainDb: number): number {
  return Math.max(0, Math.round((gainDb - 2) * 0.6));
}

export const DEFAULT_COLOR: ColorSettings = {
  boxThetaMinRad: -0.32,
  boxThetaMaxRad: 0.32,
  boxRMinCm: 5,
  boxRMaxCm: 13,
  scaleMps: 0.68,
  baselineShiftMps: 0,
  // the filter the default always had, now labelled with its real cutoff: the old "6 cm/s" removed mean + trend + 55 % of
  // the quadratic and cut at 0.205 m/s, which keeps 6–8 cm/s myocardium out of the colour at 0 dB
  wallFilterMps: 0.2,
  gainDb: 0,
  persistence: 0.35,
  smoothing: DEFAULT_COLOR_SMOOTHING,
  parallelReceive: true,
  showVariance: true,
  invert: false,
  palette: COLOR_PALETTE_DEFAULT,
};

/**
 * Anatomically fitted default Color Doppler ROI bounds per canonical TTE view at standard depth (`depthCm <= 16`).
 * Derived from the polar footprint of each view's target chambers/valves/great vessels, capped at 15.5 cm depth so
 * 2.5 MHz Color PRF sustains the default 0.68 m/s Nyquist limit; `colorBoxForView` extends `boxRMaxCm` smoothly
 * when `depthCm > 16` for dilated hearts.
 */
export const VIEW_COLOR_BOX_PRESETS: Readonly<Record<string, ColorBoxBounds>> = {
  plax: { boxRMinCm: 4.2, boxRMaxCm: 13.8, boxThetaMinRad: -0.38, boxThetaMaxRad: 0.64 },
  'psax-av': { boxRMinCm: 4.0, boxRMaxCm: 12.2, boxThetaMinRad: -0.44, boxThetaMaxRad: 0.62 },
  'psax-mv': { boxRMinCm: 3.2, boxRMaxCm: 11.4, boxThetaMinRad: -0.52, boxThetaMaxRad: 0.28 },
  'psax-pm': { boxRMinCm: 2.2, boxRMaxCm: 9.6, boxThetaMinRad: -0.5, boxThetaMaxRad: 0.34 },
  'psax-apex': { boxRMinCm: 3.2, boxRMaxCm: 8.4, boxThetaMinRad: -0.36, boxThetaMaxRad: 0.34 },
  a4c: { boxRMinCm: 2.6, boxRMaxCm: 14.8, boxThetaMinRad: -0.52, boxThetaMaxRad: 0.38 },
  a5c: { boxRMinCm: 3.5, boxRMaxCm: 15.5, boxThetaMinRad: -0.3, boxThetaMaxRad: 0.46 },
  a2c: { boxRMinCm: 3.5, boxRMaxCm: 14.6, boxThetaMinRad: -0.36, boxThetaMaxRad: 0.38 },
  a3c: { boxRMinCm: 3.5, boxRMaxCm: 15.5, boxThetaMinRad: -0.36, boxThetaMaxRad: 0.4 },
  'rv-focused': { boxRMinCm: 4.2, boxRMaxCm: 15.2, boxThetaMinRad: -0.45, boxThetaMaxRad: 0.18 },
  'subcostal-4c': { boxRMinCm: 5.0, boxRMaxCm: 14.4, boxThetaMinRad: -0.46, boxThetaMaxRad: 0.52 },
  'subcostal-ivc': { boxRMinCm: 5.6, boxRMaxCm: 13.0, boxThetaMinRad: -0.62, boxThetaMaxRad: 0.4 },
  'suprasternal-arch': {
    boxRMinCm: 3.6,
    boxRMaxCm: 15.2,
    boxThetaMinRad: -0.5,
    boxThetaMaxRad: 0.48,
  },
};

/**
 * Resolve anatomically framed Color ROI bounds for a canonical view, safely clamped to the
 * active sector width and imaging depth so the box always stays inside the display sector.
 */
export function colorBoxForView(
  viewId: string | null | undefined,
  depthCm = 16,
  sectorRad = (80 * Math.PI) / 180,
  plaxOffsetDeg = 0,
  rvBasalDiameterCm?: number,
): ColorBoxBounds {
  const shift = viewId === 'plax' ? plaxOffsetDeg * Math.PI / 180 : 0;
  const base = (viewId ? VIEW_COLOR_BOX_PRESETS[viewId] : undefined) ?? DEFAULT_COLOR;
  const maxR = Math.max(3.2, depthCm - 0.5);
  // Extend boxRMaxCm smoothly for deeper dilated-heart imaging.
  const deepExtension = Math.max(0, depthCm - 16) * 0.85;
  const boxRMaxCm = Math.max(3.2, Math.min(maxR, base.boxRMaxCm + deepExtension));
  const boxRMinCm = Math.max(1.2, Math.min(boxRMaxCm - 2.0, base.boxRMinCm));
  const half = Math.max(0.18, sectorRad / 2 - 0.04);
  // The septal hinge stays medial. Project the excess basal width over the
  // near RV free wall (~7 cm), splitting it across both edges when the RV
  // is already centred. Without anatomy, allow half a cm per extra cm of
  // survey depth at the tricuspid plane (~10 cm).
  const widening = rvBasalDiameterCm === undefined
    ? Math.atan2(Math.max(0, depthCm - 16) * 0.5, 10)
    : Math.atan2(Math.max(0, rvBasalDiameterCm - 3.4), 7);
  // Wider PLAX sectors include the ascending aorta past the STJ.
  // Keep the standard 80° rays and track the physical edge on steering.
  const right = viewId === 'plax' ? Math.max(0, sectorRad / 2 - 40 * Math.PI / 180)
    : viewId === 'rv-focused' ? widening / 2 : 0;
  const left = viewId === 'a4c' ? widening : viewId === 'rv-focused' ? right : 0;
  let boxThetaMinRad = Math.max(-half, Math.min(half - 0.12, base.boxThetaMinRad - shift - left));
  let boxThetaMaxRad = Math.min(half, Math.max(-half + 0.12, base.boxThetaMaxRad - shift + right));
  if (boxThetaMaxRad - boxThetaMinRad < 0.24) {
    const mid = 0.5 * (boxThetaMinRad + boxThetaMaxRad);
    boxThetaMinRad = Math.max(-half, mid - 0.12);
    boxThetaMaxRad = Math.min(half, mid + 0.12);
  }
  return { boxRMinCm, boxRMaxCm, boxThetaMinRad, boxThetaMaxRad };
}

/** Acquisition the colour field was formed with: the expected tissue attenuation depends on it. */
export interface ColorAcquisition {
  frequencyMHz: number;
  /** B-mode metadata only. Color always transmits and receives at frequencyMHz. */
  harmonics: boolean;
  /**
   * Factor the console's transmit power puts on the colour echo power against the receiver noise: the square of the
   * colour pulses' relative drive (`colorSignalPowerGain`, exactly 1 at full power). Absent = 1. Each sample takes it
   * through its headroom (`colorSignalPowerAt`, `colorPowerHeadroom`).
   */
  signalPower?: number;
}

/** Below this fraction of the expected transmission a sample lies in an acoustic shadow: no Doppler signal at any gain. */
export const DOPPLER_SHADOW_TRANSMISSION = 0.02;

/** Depth (cm) beyond which uncompensated blood-to-thermal-noise attenuation begins reducing Color SNR. */
export const COLOR_DEPTH_SNR_KNEE_CM = 6.0;
/** Residual Color Doppler depth SNR rolloff (dB/cm at 2.5 MHz) beyond COLOR_DEPTH_SNR_KNEE_CM. */
export const COLOR_DEPTH_SNR_DB_PER_CM = 0.22;

/**
 * Physical depth-dependent Color Doppler SNR attenuation factor (shared identically by CPU 2D Color,
 * GPU Pass D1, and Colour M-mode): preserves full sensitivity in proximal/mid chambers (<= 6 cm)
 * while gently reducing deep-chamber SNR with depth and frequency so deep LA jets respond authentically
 * to probe frequency and depth controls.
 */
export function colorDepthSnrFactor(depthCm: number, attenFreqMHz: number): number {
  const excessCm = Math.max(0, depthCm - COLOR_DEPTH_SNR_KNEE_CM);
  const lossDb = excessCm * COLOR_DEPTH_SNR_DB_PER_CM * (attenFreqMHz / 2.5);
  return Math.pow(10, -lossDb / 10);
}

/**
 * Incoherent blood power before the depth-SNR roll-off and the two-way directivity.
 * The number of independent scatterers grows with the physical cell volume:
 * axial width is fixed, lateral sigma grows with range and the lens sets elevation.
 * Normalize to the minimum widths and cap at the calibrated receiver level. Shadow
 * detection still uses raw T11. Mirrored in glslDoppler.ts, independent of grid pitch.
 */
export function colorCellVolumeRatio(depthCm: number): number {
  const lateral = (COLOR_PSF_SIGMA_L0_CM + COLOR_PSF_SIGMA_L_SLOPE * depthCm) / COLOR_PSF_SIGMA_L0_CM;
  const taper = (1 - depthCm / ELEVATION_FOCUS_CM) * FOCUS_HALF_ELEVATION_MM / FOCUS_WAIST_ELEVATION_MM;
  return lateral * Math.sqrt(1 + taper * taper);
}

export function colorBloodPower(relTrans: number, depthCm: number): number {
  return Math.min(1, relTrans * relTrans * colorCellVolumeRatio(depthCm));
}

/**
 * Processing gain of an eight-pulse coherent receive aperture. Only a resolved
 * narrow blood spectrum can build up coherently across pulses. Limit recovery
 * to the unsaturated fraction of the cell and apply the path shadow gate first.
 * This is a 2D receiver calibration, before directivity and the power control.
 */
export function colorEnsemblePower(echo: number, v: number, sigma: number): number {
  const narrow = 1 - smoothstep(0.10, 0.14, sigma / Math.max(0.01, Math.abs(v)));
  const gain = (COLOR_PACKET - 1) * narrow;
  return echo * (1 + gain) / (1 + gain * echo);
}

/**
 * Two-way transmission of a frame sample relative to what soft tissue (0.5 dB/cm/MHz) would leave at its depth for the
 * acquisition that formed the frame (decisions 87 and 96): depth alone does not make a shadow.
 */
export function relativeTransmission(
  transmission: number,
  depthCm: number,
  acquisition: ColorAcquisition,
): number {
  return transmission / softTissueTransmission(depthCm, acquisition.frequencyMHz, false);
}

/**
 * Reference path for the power control. With the independent fundamental path,
 * a 2.5 MHz soft-tissue echo reaches the receiver calibration level at 13.5 cm.
 * This is a simulator calibration. Keeping f0 × R
 * constant preserves the penetration advantage of lower transmit frequencies.
 */
export const COLOR_POWER_REF_DEPTH_CM = 13.5;
export const COLOR_POWER_REF_FREQ_MHZ = 2.5;

export function colorPowerRefDepthCm(attenFreqMHz: number): number {
  return (COLOR_POWER_REF_DEPTH_CM * COLOR_POWER_REF_FREQ_MHZ) / attenFreqMHz;
}

/**
 * Power available above the calibrated receiver level. Cancel the part of the
 * round-trip loss already paid by colorDepthSnrFactor. For a path through blood
 * reserve the first 3 dB of excess for the clipped resolution-cell response;
 * larger surpluses still contribute as pressure squared. Shadow rejection and
 * the packet at full power are independent of this reserve. Mirrors Pass D1.
 */
export function colorPowerHeadroom(relTrans: number, depthCm: number, attenFreqMHz: number): number {
  const refCm = colorPowerRefDepthCm(attenFreqMHz);
  const path = Math.exp(2 * ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * attenFreqMHz * (refCm - depthCm));
  const behindBlood = Math.max(1, 0.5 * relTrans * relTrans);
  const snr = colorDepthSnrFactor(refCm, attenFreqMHz) / colorDepthSnrFactor(depthCm, attenFreqMHz);
  return Math.max(1, behindBlood * path * snr);
}

/**
 * Factor the console's transmit power puts on a sample's calibrated colour echo power (decision 361): the power gain
 * (`colorSignalPowerGain`) up to the sample's headroom (colorPowerHeadroom), min(1, signalPower · headroom). Exactly 1 at
 * full power, so the calibrated full-power colour is unchanged. Mirrored in Pass D1 (glslDoppler.ts).
 */
export function colorSignalPowerAt(signalPower: number, headroom: number): number {
  return signalPower >= 1 ? 1 : Math.min(1, signalPower * headroom);
}

/** Per-sample colour result buffers (polar). vel in m/s after aliasing, NaN where no colour. */
export interface ColorField {
  vel: Float32Array;
  variance: Float32Array;
  power: Float32Array;
  /** Pre-spatial temporally filtered history buffers (prevents recursive spatial blur drift across frames). */
  rawVel?: Float32Array;
  rawVariance?: Float32Array;
  rawPower?: Float32Array;
  /** Velocity scale, baseline and inversion the field was formed with: its phases mean nothing under other ones. */
  scaleMps: number;
  baselineShiftMps: number;
  invert: boolean;
}

/**
 * The deferred flow upload and its three diagnostic planes store float32.
 * Project the same inputs on the direct path so replaying a swept box
 * cannot change the estimated width by an additional rounding step.
 */
export function colorGateWidthMps(v: number, disp: number, perp: number, depth: number, mixing = 0): number {
  return colorSpectralWidthMps(Math.fround(v), Math.fround(disp), Math.fround(perp), depth, Math.fround(mixing));
}

/** Hemodynamic and wall velocities at one receive cell, before packet estimation. */
export interface ColorVelocitySample {
  v: number;
  disp: number;
  present: number;
  vPerp?: number;
  vWall?: number;
  mixingWidthMps?: number;
}

/** Display threshold of the colour power (after gain). */
export const COLOR_THRESHOLD = 0.25;
/** Eight float32 ULPs at full receiver scale. Snap only threshold ties before the binary D2 write. */
export const COLOR_POWER_TIE = COLOR_PACKET * 2 ** -23;

export function allocColorField(n: number): ColorField {
  return {
    vel: new Float32Array(n).fill(NaN),
    variance: new Float32Array(n),
    power: new Float32Array(n),
    rawVel: new Float32Array(n).fill(NaN),
    rawVariance: new Float32Array(n),
    rawPower: new Float32Array(n),
    scaleMps: 0,
    baselineShiftMps: 0,
    invert: false,
  };
}

/**
 * Compute colour for samples inside the box. `axialVelocity(idx)` returns the projected velocity
 * (m/s, +toward) and dispersion for a polar sample, computed by the caller from the flow field.
 * Blooming: gain above 0 extends colour into adjacent non-blood samples (dilation).
 * The Doppler packet follows the acoustic path relative to soft tissue at this depth. A shadow below
 * 2% of expected transmission blocks colour at any gain. Wall-filtered power, the retained fraction
 * and lag-one coherence determine the write strength of measured blood echoes (colorPacketStrength2d).
 * The transmit power (`acquisition.signalPower`) scales the blood and clutter echoes against the receiver noise of the
 * packet, through each sample's headroom over the calibration (colorSignalPowerAt): a lower power thins the colour from
 * the far end, as attenuation does; the shadow test stays on the transmission alone.
 * Persistence blends each coloured sample with `prev`, the field of the previous update, as the lag-one autocorrelation
 * the velocity comes from: power-weighted phasors at the Doppler phase of each velocity, whose angle is the blended
 * velocity. Averaging aliased velocities linearly turned two flows on either side of Nyquist into a false slow flow.
 * Over +8 dB of colour gain the receiver noise passes the gate in some of the box's empty cells outside blood and
 * acoustic shadow (colorGainNoise.ts), drawn anew every update.
 * `prev` must be a different buffer from `out`, which is cleared first.
 */
export function computeColorField(
  frame: PolarFrame,
  s: ColorSettings,
  prev: ColorField | null,
  axialVelocity: (
    idx: number,
    li: number,
    si: number,
    out: ColorVelocitySample,
  ) => void,
  out: ColorField,
  acquisition: ColorAcquisition,
  estimate: ColorEstimate,
): { colorLines: number } {
  const { lines, samples, sectorRad, depthCm } = frame.spec;
  const tmp: ColorVelocitySample = {
    v: 0,
    disp: 0,
    present: 0,
    vPerp: 0,
    vWall: 0,
  };
  const half = sectorRad / 2;
  const liMin = Math.max(0, Math.floor(((s.boxThetaMinRad + half) / sectorRad) * lines));
  const liMax = Math.min(lines - 1, Math.ceil(((s.boxThetaMaxRad + half) / sectorRad) * lines));
  const siMin = Math.max(0, Math.floor((s.boxRMinCm / depthCm) * samples));
  const siMax = Math.min(samples - 1, Math.ceil((s.boxRMaxCm / depthCm) * samples));
  const totalSamples = lines * samples;
  if (!out.rawVel || out.rawVel.length !== totalSamples) {
    out.rawVel = new Float32Array(totalSamples);
    out.rawVariance = new Float32Array(totalSamples);
    out.rawPower = new Float32Array(totalSamples);
  }
  out.vel.fill(NaN);
  out.power.fill(0);
  out.variance.fill(0);
  out.rawVel.fill(NaN);
  out.rawPower!.fill(0);
  out.rawVariance!.fill(0);
  out.scaleMps = s.scaleMps;
  out.baselineShiftMps = s.baselineShiftMps;
  out.invert = s.invert;
  // a history formed under another scale, baseline or inversion is not blended: its velocities are other phases
  const history =
    prev &&
    prev.scaleMps === s.scaleMps &&
    prev.baselineShiftMps === s.baselineShiftMps &&
    prev.invert === s.invert
      ? prev
      : null;
  const histVel = history ? (history.rawVel ?? history.vel) : null;
  const histVar = history ? (history.rawVariance ?? history.variance) : null;
  const histPow = history ? (history.rawPower ?? history.power) : null;
  const smoothing = s.smoothing ?? DEFAULT_COLOR_SMOOTHING;
  const gainLin = Math.pow(10, s.gainDb / 20);
  const bloomSamples = colorBloomSamples(s.gainDb); // dilation radius grows with gain
  const nL = Math.max(0, liMax - liMin + 1);
  const nS = Math.max(0, siMax - siMin + 1);
  // the packets are sent and heard by the same steered elements as the 2D: a line's echo power falls with the square of
  // its two-way directivity (acoustics.ts steeringGain; Doppler transmits and receives at the fundamental)
  const steerK = elementPhaseK(acquisition.frequencyMHz);
  // Every renderer supplies T11. Legacy single-path phantoms supply their fundamental in transmission.
  const transmission = frame.dopplerTransmission ?? frame.transmission;
  const attenFreqMHz = acquisition.frequencyMHz;
  const lineSteerPow = (li: number): number => {
    const g = steeringGain(Math.fround(Math.sin(-half + (sectorRad * (li + 0.5)) / lines)), steerK, steerK);
    return g * g;
  };
  // the console's power on the echoes, not on the noise (decision 361), as far as each sample's headroom over the
  // calibration; ×1 at full power leaves the field bit-identical
  const signalPower = acquisition.signalPower ?? 1;
  // pass 1: what reaches the receiver at each sample of the box — moving blood (class 1.0) or moving
  // myocardial/valve tissue clutter (class 0.5) over the shadow threshold
  const cellV = colorScratch('cellV', nL * nS).fill(NaN);
  const cellSigmaV = colorScratch('cellSigmaV', nL * nS).fill(0);
  const cellRel = colorScratch('cellRel', nL * nS).fill(0);
  const bloodMask = colorScratch('bloodMask', nL * nS).fill(0);
  const cellClass = colorScratch('cellClass', nL * nS).fill(0);
  for (let li = liMin; li <= liMax; li++) {
    const steerPow = lineSteerPow(li);
    for (let si = siMin; si <= siMax; si++) {
      const idx = li * samples + si;
      const tissue = frame.tissue[idx];
      const trans = transmission[idx] ?? 0;
      const r = ((si + 0.5) / samples) * depthCm;
      const relTrans = relativeTransmission(trans, r, acquisition);
      if (relTrans < DOPPLER_SHADOW_TRANSMISSION) continue; // acoustic shadow: no Doppler signal at any gain
      const depthSnr = colorDepthSnrFactor(r, attenFreqMHz);
      let isBlood = tissue === Tissue.Blood;
      if (!isBlood && bloomSamples > 0) {
        // blooming: colour bleeds onto adjacent tissue when gain is high (bounded per scan line, matching glslDoppler.ts)
        for (let d = 1; d <= bloomSamples && !isBlood; d++) {
          if (
            (si >= d && frame.tissue[idx - d] === Tissue.Blood) ||
            (si + d < samples && frame.tissue[idx + d] === Tissue.Blood)
          )
            isBlood = true;
        }
        if (!isBlood && li > 0 && frame.tissue[idx - samples] === Tissue.Blood) isBlood = true;
        if (!isBlood && li < lines - 1 && frame.tissue[idx + samples] === Tissue.Blood) isBlood = true;
      }
      const isClutterTissue = tissue === Tissue.Myocardium || tissue === Tissue.Valve;
      if (!isBlood && !isClutterTissue) continue;
      tmp.v = 0;
      tmp.disp = 0;
      tmp.present = 0;
      tmp.vPerp = 0;
      tmp.mixingWidthMps = 0;
      tmp.vWall = 0;
      axialVelocity(idx, li, si, tmp);
      const g = (li - liMin) * nS + (si - siMin);
      const powerAt =
        signalPower >= 1 ? 1 : colorSignalPowerAt(signalPower, colorPowerHeadroom(relTrans, r, attenFreqMHz));
      if (isBlood && tmp.present) {
        const vSigned = s.invert ? -tmp.v : tmp.v;
        cellV[g] = vSigned;
        cellSigmaV[g] = colorGateWidthMps(vSigned, tmp.disp, tmp.vPerp ?? 0, r, tmp.mixingWidthMps);
        const echo = colorBloodPower(relTrans, r);
        cellRel[g] = colorEnsemblePower(echo, cellV[g]!, cellSigmaV[g]!) * depthSnr * steerPow * powerAt;
        bloodMask[g] = 1;
        cellClass[g] = 1;
      } else if (isClutterTissue && Math.abs(tmp.vWall ?? 0) > 1e-4) {
        const vWall = tmp.vWall ?? 0;
        const vSigned = s.invert ? -vWall : vWall;
        const clutterPow = tissue === Tissue.Valve ? VALVE_CLUTTER_RATIO_POW : CLUTTER_BLOOD_RATIO_POW;
        cellV[g] = vSigned;
        cellSigmaV[g] = CLUTTER_SIGMA_V_MPS;
        cellRel[g] = Math.min(1, relTrans * relTrans) * depthSnr * clutterPow * steerPow * powerAt;
        bloodMask[g] = 0;
        cellClass[g] = 0.5;
      }
    }
  }
  // the estimate of this update (decision 300): a packet of echoes per sample, 3-basis Legendre wall-filtered and autocorrelated
  const kasai =
    nL > 0 && nS > 0
      ? kasaiEstimate(
          cellV,
          cellSigmaV,
          cellRel,
          liMin,
          siMin,
          nL,
          nS,
          s.scaleMps,
          s.wallFilterMps,
          estimate,
          cellClass,
          { samples, lines, depthCm, sectorRad, frequencyMHz: acquisition.frequencyMHz, invert: s.invert },
        )
      : null;

  const tIn: TemporalStepInput = {
    isBloodValid: false,
    hasCurr: false,
    vCurr: 0,
    varCurr: 0,
    powCurr: 0,
    hasPrev: false,
    vPrev: 0,
    varPrev: 0,
    powPrev: 0,
    scaleMps: s.scaleMps,
    baselineShiftMps: s.baselineShiftMps,
    persistence: s.persistence,
    smoothing,
    colorThreshold: COLOR_THRESHOLD,
  };
  const tOut: TemporalStepOutput = { valid: false, vel: NaN, variance: 0, power: 0 };

  for (let li = liMin; li <= liMax; li++) {
    for (let si = siMin; si <= siMax; si++) {
      const g = (li - liMin) * nS + (si - siMin);
      const cls = cellClass[g]!;
      if (cls < 0.25) continue;
      const vTrue = cellV[g]!;
      if (Number.isNaN(vTrue)) continue;
      const isClutter = cls < 0.75;

      const idx = li * samples + si;
      let hasCurr = false;
      let power = 0;
      let vEstimate = 0;
      let variance = 0;

      if (kasai) {
        const kv = kasai.velocity[g]!;
        if (!Number.isNaN(kv)) {
          power = colorPacketStrength2d(
            kasai.power[g]!,
            kasai.coherence[g]!,
            gainLin,
            kasai.passband[g]!,
            COLOR_THRESHOLD,
          );
          vEstimate = kv;
          variance = kasai.variance[g]!;
          if (Math.abs(power - COLOR_THRESHOLD) <= COLOR_POWER_TIE) power = COLOR_THRESHOLD;
          hasCurr = power >= COLOR_THRESHOLD;
        }
      }

      // Tissue/valve clutter skips temporal persistence & hysteresis decay (no smear trails on moving walls)
      const pv = !isClutter && histVel ? (histVel[idx] ?? NaN) : NaN;
      const pp = !isClutter && histPow ? (histPow[idx] ?? 0) : 0;
      const hasPrev = !isClutter && !Number.isNaN(pv) && pp > 0;
      if (!hasCurr && !hasPrev) continue;

      tIn.isBloodValid = true;
      tIn.hasCurr = hasCurr;
      tIn.vCurr = hasCurr ? aliasVelocity(vEstimate, s.scaleMps, s.baselineShiftMps) : 0;
      tIn.varCurr = variance;
      tIn.powCurr = power;
      tIn.passband = kasai?.passband[g] ?? 0;
      tIn.hasPrev = hasPrev;
      tIn.vPrev = hasPrev ? pv : 0;
      tIn.varPrev = hasPrev ? (histVar![idx] ?? 0) : 0;
      tIn.powPrev = pp;

      adaptiveTemporalStep(tIn, tOut);
      if (tOut.valid) {
        out.rawVel[idx] = tOut.vel;
        out.rawVariance![idx] = tOut.variance;
        out.rawPower![idx] = tOut.power;
      }
    }
  }

  // Pass 3 (CPU mirror of GPU Pass D3): class-isolated coherence- & variance-adaptive circular spatial filter
  applyColorSpatialFilter({
    samples,
    liMin,
    liMax,
    siMin,
    siMax,
    scaleMps: s.scaleMps,
    baselineShiftMps: s.baselineShiftMps,
    smoothing,
    bloodMask,
    cellClass,
    gainDb: s.gainDb,
    srcVel: out.rawVel,
    srcVar: out.rawVariance!,
    srcPow: out.rawPower!,
    dstVel: out.vel,
    dstVar: out.variance,
    dstPow: out.power,
  });

  // Pass 4 (CPU mirror of Pass D3's emptyCell): overgain receiver noise in the cells the filter left empty, after it so
  // the despeckle does not remove it and outside the raw history so no persistence holds it. Blood is left out: the
  // readings of the colour (visibleMitralNeck) count only the cavities' blood, which the noise thus never reaches.
  const noiseShare = colorGainNoiseProbability(s.gainDb);
  if (noiseShare > 0) {
    const cell: ColorNoiseCell = { phase: 0, variance: 0 };
    const noisePower = encodeColorBreakthroughPower(1, false, s.gainDb);
    for (let li = liMin; li <= liMax; li++) {
      for (let si = siMin; si <= siMax; si++) {
        const idx = li * samples + si;
        if (!Number.isNaN(out.vel[idx]!) || frame.tissue[idx] === Tissue.Blood) continue;
        const r = ((si + 0.5) / samples) * depthCm;
        const relTrans = relativeTransmission(transmission[idx] ?? 0, r, acquisition);
        if (relTrans < DOPPLER_SHADOW_TRANSMISSION) continue;
        if (!colorGainNoiseAt(li, si, noiseShare, estimate, cell)) continue;
        out.vel[idx] = s.baselineShiftMps + (s.scaleMps * cell.phase) / Math.PI;
        out.variance[idx] = cell.variance;
        out.power[idx] = noisePower;
      }
    }
  }

  // Clear clutter samples from pre-spatial temporal history (mirroring GPU Pass D2 outHist = vec4(0.0) on clutter)
  for (let li = liMin; li <= liMax; li++) {
    const row = li * samples;
    const gRow = (li - liMin) * nS;
    for (let si = siMin; si <= siMax; si++) {
      const cls = cellClass[gRow + (si - siMin)]!;
      if (cls > 0.25 && cls < 0.75) {
        const idx = row + si;
        out.rawVel[idx] = NaN;
        out.rawVariance![idx] = 0;
        out.rawPower![idx] = 0;
      }
    }
  }

  return { colorLines: Math.max(0, liMax - liMin + 1) };
}

export { colorMap } from '@/simulator/renderer/postprocess/colorMap';

/**
 * Blend a polar colour field over a scan-converted grey image inside the colour box using
 * bilinear circular interpolation in the baseline-centered Nyquist complex plane
 * (`e^{i·π·(v − baseline)/scale}`) so aliased transitions across `baseline ± scale` (including
 * shifted PISA aliasing shells) never produce false zero-velocity bands or spurious wraps,
 * with smooth power-modulated jet boundaries and clinical tissue write priority over leaflets/walls.
 * The GPU present pass (gpu/glslImage.ts) evaluates the same math.
 */
export function overlayColorField(
  rgba: Uint8ClampedArray,
  lut: ScanLut,
  vel: Float32Array,
  variance: Float32Array,
  c: ColorSettings,
  power?: Float32Array,
  tintMap?: TintMapId,
  polarGray?: Uint8Array | Uint8ClampedArray,
  tissue?: Uint8Array | null,
): void {
  const rgb: [number, number, number] = [0, 0, 0];
  const S = lut.samples;
  const maxL = lut.lines - 1;
  const maxS = S - 1;
  const n = lut.idx.length;
  const scale = Math.max(1e-3, c.scaleMps);
  const baseline = c.baselineShiftMps;
  const kPhi = Math.PI / scale;
  const invPiScale = scale / Math.PI;
  // a frozen field inverted live: the stored velocities carry the acquired sign
  const sgn = c.flipSign ? -1 : 1;
  const powAlphaAt = (idx: number): number => {
    if (!power) return 1;
    const conf = colorPowerConfidence(power[idx] ?? 1, COLOR_THRESHOLD);
    return ST_POW_ALPHA_MIN + (1 - ST_POW_ALPHA_MIN) * conf;
  };
  const breakthroughAt = (idx: number): number => {
    if (!power) return 0;
    const pw = power[idx] ?? 0;
    return pw > 1 ? Math.min(1, pw - 1) : 0;
  };
  for (let p = 0, o = 0; p < n; p++, o += 4) {
    const i0 = lut.idx[p] ?? -1;
    if (i0 < 0) continue;
    const r = lut.rCm[p] ?? 0;
    if (r < c.boxRMinCm || r > c.boxRMaxCm) continue;
    const th = lut.theta[p] ?? 0;
    if (th < c.boxThetaMinRad || th > c.boxThetaMaxRad) continue;

    const l0 = (i0 / S) | 0;
    const s0 = i0 - l0 * S;
    const dl = l0 < maxL ? S : 0;
    const ds = s0 < maxS ? 1 : 0;
    const v00 = vel[i0]!;
    const v10 = vel[i0 + dl]!;
    const v01 = vel[i0 + ds]!;
    const v11 = vel[i0 + dl + ds]!;
    const near = lut.li[p]! * S + lut.si[p]!;
    if (v00 !== v00 && v10 !== v10 && v01 !== v01 && v11 !== v11) continue;

    // The GPU uses the same ten-bit weights as the B-mode scan converter.
    const fl = Math.floor((lut.wl[p] ?? 0) * 1024) / 1024;
    const fs = Math.floor((lut.ws[p] ?? 0) * 1024) / 1024;
    const w00 = (1 - fl) * (1 - fs);
    const w10 = fl * (1 - fs);
    const w01 = (1 - fl) * fs;
    const w11 = fl * fs;

    let re = 0;
    let im = 0;
    let varAcc = 0;
    let powAcc = 0;
    let btAcc = 0;
    let wSum = 0;
    if (v00 === v00) {
      const ph = (sgn * v00 - baseline) * kPhi;
      re += w00 * Math.cos(ph);
      im += w00 * Math.sin(ph);
      varAcc += w00 * (variance[i0] ?? 0);
      powAcc += w00 * powAlphaAt(i0);
      btAcc += w00 * breakthroughAt(i0);
      wSum += w00;
    }
    if (v10 === v10) {
      const ph = (sgn * v10 - baseline) * kPhi;
      re += w10 * Math.cos(ph);
      im += w10 * Math.sin(ph);
      varAcc += w10 * (variance[i0 + dl] ?? 0);
      powAcc += w10 * powAlphaAt(i0 + dl);
      btAcc += w10 * breakthroughAt(i0 + dl);
      wSum += w10;
    }
    if (v01 === v01) {
      const ph = (sgn * v01 - baseline) * kPhi;
      re += w01 * Math.cos(ph);
      im += w01 * Math.sin(ph);
      varAcc += w01 * (variance[i0 + ds] ?? 0);
      powAcc += w01 * powAlphaAt(i0 + ds);
      btAcc += w01 * breakthroughAt(i0 + ds);
      wSum += w01;
    }
    if (v11 === v11) {
      const ph = (sgn * v11 - baseline) * kPhi;
      re += w11 * Math.cos(ph);
      im += w11 * Math.sin(ph);
      varAcc += w11 * (variance[i0 + dl + ds] ?? 0);
      powAcc += w11 * powAlphaAt(i0 + dl + ds);
      btAcc += w11 * breakthroughAt(i0 + dl + ds);
      wSum += w11;
    }
    if (wSum <= COLOR_EDGE_W_LO) continue;

    // Match aliasVelocity's half-open interval when two wrapped gates
    // interpolate to ±π, independent of the last bit of the imaginary lag.
    // A uniform return close to Nyquist still has a resolved sign.
    const wrap = re < 0 && -re < (1 - COLOR_WRAP_EPS_RAD) * wSum &&
      Math.abs(im) <= -re * COLOR_WRAP_EPS_RAD;
    const v = wrap ? baseline - scale : baseline + invPiScale * Math.atan2(im, re);
    const vari = varAcc / wSum;
    const powAlpha = powAcc / wSum;
    const breakthrough = btAcc / wSum;
    colorMap(v, scale, vari, c.showVariance, rgb, baseline, c.palette);

    const edgeT = Math.min(
      1,
      Math.max(0, (wSum - COLOR_EDGE_W_LO) / (COLOR_EDGE_W_HI - COLOR_EDGE_W_LO)),
    );
    let edgeAlpha = edgeT * edgeT * (3 - 2 * edgeT);
    const r0 = rgba[o] ?? 0;
    const g0 = rgba[o + 1] ?? 0;
    const b0 = rgba[o + 2] ?? 0;
    const covQ = lut.edgeCov ? lut.edgeCov[p]! : LUT_EDGE_COV_MAX;
    const edgeCov = covQ >= LUT_EDGE_COV_MAX ? 1 : covQ / LUT_EDGE_COV_MAX;
    // Pre-tint, pre-AA grayscale luminance matching GPU GLSL_PRESENT_FRAG (`float lum = g;`):
    // use exact pre-AA polar grayscale when available on AA sector rims or non-gray tints,
    // falling back to lossless untintGreenLuminance / Rec.601 luminance for standalone callers.
    const lum =
      polarGray && (covQ < LUT_EDGE_COV_MAX || (tintMap && tintMap !== 'gray'))
        ? w00 * (polarGray[i0] ?? 0) +
          w10 * (polarGray[i0 + dl] ?? 0) +
          w01 * (polarGray[i0 + ds] ?? 0) +
          w11 * (polarGray[i0 + dl + ds] ?? 0)
        : tintMap && tintMap !== 'gray'
          ? untintGreenLuminance(covQ < LUT_EDGE_COV_MAX && edgeCov > 0 ? g0 / edgeCov : g0, tintMap)
          : (() => {
              const rawLum = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
              return covQ < LUT_EDGE_COV_MAX && edgeCov > 0 ? rawLum / edgeCov : rawLum;
            })();
    // Luminance remains the fallback for unregistered (legacy) fields.
    const tpU = Math.min(
      1,
      Math.max(0, (lum - COLOR_TISSUE_PRIO_LO) / (COLOR_TISSUE_PRIO_HI - COLOR_TISSUE_PRIO_LO)),
    );
    let bloodFraction = 1;
    let tissuePrio = 1 - tpU * tpU * (3 - 2 * tpU);
    // Gentle low-velocity opacity feathering on laminar margins while protecting turbulent mosaic zero-crossings
    const velU = Math.min(
      1,
      Math.max(0, (Math.abs(v) / scale - COLOR_VEL_ALPHA_LO) / (COLOR_VEL_ALPHA_HI - COLOR_VEL_ALPHA_LO)),
    );
    const velAlphaRaw = COLOR_VEL_ALPHA_BASE + (1 - COLOR_VEL_ALPHA_BASE) * velU * velU * (3 - 2 * velU);
    const turbU = Math.min(1, Math.max(0, (vari - 0.18) / 0.27));
    const turbKeep = turbU * turbU * (3 - 2 * turbU);
    // Protect wrapped zeroes only where power and angular coverage
    // support the broadband return. Preserve the velocity ramp in shear.
    const occupied = tissue ? wSum * powAlpha : 1;
    const velAlpha = velAlphaRaw + (1 - velAlphaRaw) * turbKeep * occupied;
    if (tissue) {
      // Registered blood fraction is independent of color validity. A bright
      // specular echo can cross the lumen, a dark wall is still a wall.
      if (tissue[near] === Tissue.Blood) {
        const t00 = tissue[i0], t10 = tissue[i0 + dl], t01 = tissue[i0 + ds], t11 = tissue[i0 + dl + ds];
        bloodFraction =
          (t00 === Tissue.Blood ? w00 : 0) + (t10 === Tissue.Blood ? w10 : 0) +
          (t01 === Tissue.Blood ? w01 : 0) + (t11 === Tissue.Blood ? w11 : 0);
        // A narrow oblique orifice can leave only two opposite blood
        // samples. If both were detected, their combined area is the
        // coverage. Do not charge the valve's area again as missing flow.
        const slit = (v00 === v00 && v11 === v11 && t00 === Tissue.Blood && t11 === Tissue.Blood &&
          t10 === Tissue.Valve && t01 === Tissue.Valve) ||
          (v10 === v10 && v01 === v01 && t10 === Tissue.Blood && t01 === Tissue.Blood &&
          t00 === Tissue.Valve && t11 === Tissue.Valve);
        if (slit) {
          edgeAlpha = 1;
          bloodFraction = 1;
        }
        const support = Math.min(1, bloodFraction * 1.5) * powAlpha * velAlpha;
        tissuePrio += (1 - tissuePrio) * support;
      } else {
        // Only an independently detected flash at this gate can break through.
        if (!power || !(power[near]! > 1) || !Number.isFinite(vel[near])) continue;
        tissuePrio = 0;
      }
    }
    const effTwp = tissuePrio + (1 - tissuePrio) * breakthrough;
    // Dark-cavity chroma boost: deep anechoic blood pools render with crisp Vivid/EPIQ saturation while
    // smoothly relaxing to COLOR_BLEND over mid-gray SEC/tissue so subtle speckle breathes through.
    const darkU = Math.min(
      1,
      Math.max(0, (lum - COLOR_DARK_LUM_LO) / (COLOR_DARK_LUM_HI - COLOR_DARK_LUM_LO)),
    );
    const darkT = 1 - darkU * darkU * (3 - 2 * darkU);
    // In Vel-Var the broadband energy contributes even at a wrapped zero.
    // Keep the power/edge gates authoritative, including at the wall.
    let effBlend = COLOR_BLEND + COLOR_DARK_CHROMA_BOOST * darkT;
    if (tissue && c.showVariance && (c.palette ?? COLOR_PALETTE_DEFAULT) === 'vivid') {
      effBlend += (1 - effBlend) * 0.5 * turbKeep * occupied;
    }
    let alpha = effBlend * edgeAlpha * powAlpha * velAlpha * effTwp;
    if (tissue && tissue[near] === Tissue.Blood) {
      // A specular PSF halo is bright even on the blood side of a cusp.
      // Preserve chroma only at independently detected blood returns.
      const halo = smoothstep(COLOR_TISSUE_PRIO_HI, 185, lum);
      alpha += (1 - alpha) * 0.9 * halo * smoothstep(0.06, 0.56, alpha);
      // Apodize the last millimetre inside the acquired box and suppress
      // abrupt cutoffs at an oblique blood/tissue interface. No color is
      // extrapolated beyond the measured range or the last insonated ray.
      const boxDistance = Math.min(r - c.boxRMinCm, c.boxRMaxCm - r,
        r * Math.min(th - c.boxThetaMinRad, c.boxThetaMaxRad - th));
      const bloodArea = bloodFraction * bloodFraction;
      alpha *= wSum * smoothstep(0, 0.10, boxDistance) * (0.2 + 0.8 * bloodArea * bloodArea);
    }
    // Premultiplied AA composition over black: edgeCov * (alpha * C + (1 - alpha) * B) = (alpha * edgeCov) * C + (1 - alpha) * (edgeCov * B)
    const colorBlend = alpha * edgeCov;
    const inv = 1 - alpha;
    rgba[o] = Math.round(rgb[0] * colorBlend + r0 * inv);
    rgba[o + 1] = Math.round(rgb[1] * colorBlend + g0 * inv);
    rgba[o + 2] = Math.round(rgb[2] * colorBlend + b0 * inv);
  }
}
