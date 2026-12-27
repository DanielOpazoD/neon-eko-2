import {
  DEFAULT_ACQUISITION,
  type AcquisitionSettings,
  type PolarFrame,
  type PolarFrameSpec,
} from '../types';
import { smoothstep } from '@/core/vec3';
import { hash3 } from '@/core/random';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import {
  axialFwhmMm,
  buildNoiseKernels,
  ENVELOPE_NORM,
  filterComplex,
  sectorLineCos,
  type PsfKernels,
} from '../acoustic/psf';
import {
  COMPOUND_LOOKS,
  ELEVATION_FOCUS_CM,
  HARMONIC_ATTEN_FACTOR,
  RECEIVER_CONSTANTS,
  elevationFocusRatio,
  lateralFocusRatio,
} from '../acoustic/acoustics';
import { bmodeEchoGain } from '../acoustic/acousticOutput';
import { applySriPolar } from './sriFilter';
import { applyNeuralRefinerPolar } from './neuralRefiner';

/**
 * Console post-processing (spec 7.7): linear envelope amplitude → displayed polar intensity 0..255.
 * Steps: local SNR rejection and complex detection with input and output noise → compensation,
 * user TGC and gain → log compression / dynamic range → edge enhancement → persistence → gray
 * map. Axial and lateral resolution are not console effects: the renderer forms them with the PSF before
 * envelope detection (decision 52). Pure CPU, deterministic per (frameIndex, seed). The GPU console
 * (gpu/glslImage.ts, decision 54) evaluates the same steps with the same compensation
 * table, noise hashes, kernels and constants.
 */
export interface ConsoleState {
  prev: Float32Array | null; // persistence buffer of the CPU console (0..1)
  /** Previous frame's pre-refiner (post-SRI/log) polar intensity for EchoRealNet-GL v10 temporal coherence. */
  prevPreRef?: Float32Array | null;
  /** True while the GPU console's history texture holds the previous output of this state (decision 54). */
  gpuHistory: boolean;
  frameIndex: number;
  seed: number;
}

/**
 * Reference mean envelope per look (amplitude units). M-mode retains its pulse-independent
 * detection. B-mode uses this reference for the local SNR estimate and for both noise sources.
 */
export const NOISE_FLOOR = 0.00045;
/**
 * Smooth temporal cross-fade stride (frames) between consecutive complex receiver-noise epochs on 2D/duplex B-mode
 * frames (mirrored in GLSL_NOISE_AXIAL_FRAG within float32 ulp). Because cos²θ + sin²θ ≡ 1, every frame preserves
 * exact second-moment noise power E|n|² = NOISE_RMS², exact spatial PSF autocorrelation, and bit-for-bit identity at
 * frameIndex = 0, while removing harsh 15–69 Hz TV-static flicker in the far field and cardiac cavities across 2D and
 * duplex B-mode sectors (Color, PW, CW, TDI, M-mode sector; M-mode strip columns opt out via temporalSmooth = false).
 */
export const NOISE_TEMPORAL_STRIDE = 96;
/** Live, smoothly blended receiver realizations. At a fixed acquisition time
 * advancing the display counter cannot move the noise. Legacy captures and
 * standalone noise calibration may still address a realization by index.
 */
const RECEIVER_NOISE_INTERVAL_S = 6.4;
export function receiverNoisePosition(timeS: number | undefined, frameIndex: number): number {
  if (timeS === undefined) return frameIndex >>> 0;
  return Math.fround(Math.max(0, timeS) * (NOISE_TEMPORAL_STRIDE / RECEIVER_NOISE_INTERVAL_S));
}
/** Far-field receiver-noise rejection ("scanner reject") floor & knee multiplier (mirrored in GLSL_LOG_FRAG). */
export const REJECT_FLOOR = 0.62;
export const REJECT_KNEE_SCALE = 1.05;
/** Noise-gated 2D endocardial edge enhancement parameters (mirrored in GLSL_CONSOLE_FRAG). */
export const EDGE_GATE_LO = 0.18;
export const EDGE_GATE_HI = 0.34;
export const EDGE_AXIAL_WEIGHT = 0.325;
export const EDGE_LATERAL_WEIGHT = 0.175;
/**
 * RMS of the white complex receiver noise before the receive response (decision 91). The response has unit energy, so it
 * keeps E|n|², and a complex Gaussian detects to a mean envelope of √π/2 times its RMS: noise alone reads NOISE_FLOOR.
 * Compounding averages the looks' noise as it averages their speckle (decision 145): the noise of one frame is that of
 * one look over √COMPOUND_LOOKS (the console adds it once, to the compounded envelope).
 */
export const NOISE_RMS = (NOISE_FLOOR * ENVELOPE_NORM) / Math.sqrt(COMPOUND_LOOKS);
const {
  RX_INPUT_SCALE, RX_FRONT_POWER, RX_REJECT_SHARE, RX_OUTPUT_POWER, RX_LOOK_SHARE, RX_LOCAL_POWER_SHARE, RX_LOCAL_RESIDUAL, RX_AXIAL_WEIGHT,
  RX_RELEASE_START, RX_RELEASE_END, RX_OPEN_SCALE, RX_HALF_POWER_SNR, RX_RMS_CORRECTION, RX_COHERENT_SNR, RX_SPECULAR_POWER,
  RX_PULSE_EXPONENT, RX_OVERLAP_LO, RX_OVERLAP_HI,
} = RECEIVER_CONSTANTS;

/** Pressure of the Gaussian pulse at the midpoint between adjacent range bins.
 * When their −10 dB footprints no longer overlap, do not transfer neighbouring
 * power into the second look. This avoids broadening under-sampled interfaces. */
export function receiverPulseOverlap(stepMm: number, fwhmMm: number): number {
  const q = stepMm / Math.max(1e-6, fwhmMm);
  return smoothstep(RX_OVERLAP_LO, RX_OVERLAP_HI, Math.exp(-RX_PULSE_EXPONENT * q * q));
}

/**
 * Linear B-mode detector. The simulator knows the echo before adding electronics noise,
 * so estimate its local power directly, after TX, over three axial bins. The centre
 * sample supplies the measured look. The local estimate also supplies the expected
 * signal power for the remaining looks, which have independent speckle.
 *
 * The input noise follows the rejected signal through automatic depth compensation.
 * Refer the downstream noise back to the input by dividing by that compensation alone.
 * Circular Gaussians with the same receive response add in power, so one filtered I/Q
 * draw suffices. Approximate compounded detection by averaging one measured power with
 * the conditional mean of the remaining looks. Gain and manual TGC scale the entire
 * output. At high manual drive the reject progressively opens, exposing the original
 * input noise with the weak echoes. Automatic compensation alone cannot open it.
 */
export function bmodeReceiverEnvelope(
  sig: number, prev: number, next: number, noiseRe: number, noiseIm: number, invDepthGain: number,
  comp: number, overlap: number,
): number {
  const s2 = sig * sig;
  const localPower = (1 - 2 * RX_AXIAL_WEIGHT) * s2 + RX_AXIAL_WEIGHT * (prev * prev + next * next);
  const knee = RX_HALF_POWER_SNR * NOISE_RMS * NOISE_RMS;
  const confidence = localPower * localPower / (localPower * localPower + knee * knee);
  const rej = REJECT_FLOOR +
    (1 - REJECT_FLOOR) * (s2 / (s2 + REJECT_KNEE_SCALE * NOISE_FLOOR * NOISE_FLOOR));
  const closed = rej * (RX_LOCAL_RESIDUAL + (1 - RX_LOCAL_RESIDUAL) * confidence);
  const u = Math.max(0, Math.min(1, (comp * invDepthGain - RX_RELEASE_START) / (RX_RELEASE_END - RX_RELEASE_START)));
  const release = u * u * (3 - 2 * u);
  const weight = closed + (1 - closed) * release;
  const inputScale = closed * (RX_INPUT_SCALE + (1 - RX_INPUT_SCALE) * confidence);
  const inputNoise = inputScale + (RX_OPEN_SCALE - inputScale) * release;
  // Input-referred noise. Model gain-tracking rejection as a saturating
  // power response G²/(1 + share·(G²−1)). The untracked front-end term
  // inputNoise still sees the entire ramp, rising above reject at depth.
  // The small downstream contribution follows the variable-gain stage bias.
  const invPower = invDepthGain * invDepthGain;
  const tracked = RX_FRONT_POWER * invPower / (RX_REJECT_SHARE + (1 - RX_REJECT_SHARE) * invPower);
  const downstream = RX_OUTPUT_POWER / (1 + invPower);
  const noisePower = inputNoise * inputNoise + tracked * (1 - release) + downstream * invPower;
  const noiseScale = Math.sqrt(noisePower);
  // Strong reflectors retain their own amplitude and axial resolution.
  // The automatic ramp can make deep specular returns bright even at modest
  // input SNR. Limit the diffuse correction in either domain, before user gain.
  const coherentPower = Math.min(RX_COHERENT_SNR * NOISE_RMS * NOISE_RMS, RX_SPECULAR_POWER * invDepthGain * invDepthGain);
  const snr = s2 / Math.max(1e-12, coherentPower);
  const diffuse = 1 / (1 + snr * snr);
  const echo = sig * weight * (1 + RX_RMS_CORRECTION * confidence * diffuse);
  const x = echo + noiseRe * noiseScale;
  const y = noiseIm * noiseScale;
  const meanPower = echo * echo + RX_LOCAL_POWER_SHARE * overlap * diffuse * weight * weight * (localPower - s2) + noisePower * NOISE_RMS * NOISE_RMS;
  return Math.sqrt(RX_LOOK_SHARE * (x * x + y * y) + (1 - RX_LOOK_SHARE) * meanPower) * comp;
}
/**
 * White point: envelope amplitude 10^(REF_DB/20) maps to full white at 0 dB gain. 12 dB under the 8 it was since decision
 * 52, set with the clinical grey map and the complex receiver noise against CAMUS Good (decision 91).
 */
export const REF_DB = -4;
/**
 * Pivot of the dynamic range, dB re REF_DB: the echo level that stays at mid grey (compressed level 0.5) whatever the
 * dynamic range. The range opens and closes about it, y = 0.5 + (dB − DR_PIVOT_DB) / DR, so a lower DR darkens the weak
 * echoes and brightens the strong ones, as on a scanner. With white fixed at REF_DB, a lower DR darkened every level
 * and acted as a second gain knob (DR 40 put the A4C walls near black). At 70 dB, the calibrated default, both read
 * (dB + 70) / 70.
 */
export const DR_PIVOT_DB = -35;
/**
 * Offset of the log compression, y = (dB + offset) / DR = 0.5 + (dB − DR_PIVOT_DB) / DR. Exactly 70 at 70 dB, so the
 * default image keeps the earlier (dB + 70) / 70 bit for bit (the GPU log pass evaluates the same expression).
 */
export function dynamicRangeOffsetDb(dynamicRangeDb: number): number {
  return 0.5 * dynamicRangeDb - DR_PIVOT_DB;
}
/**
 * Convexity C of the clinical grey map, grey = ((1 + C)^y − 1) / C of the compressed level y (decision 91): exponential
 * in dB, it expands the bright end, as the grey std of CAMUS Good images grows with grey level (decision 90).
 */
export const CLINICAL_GREY_CURVE = 3.5;
/** Low-level clinical toe, after persistence. The mid-grey pivot and shoulder stay fixed. */
export function clinicalToe(y: number): number {
  return 0.37 + 0.63 * smoothstep(0.03, 0.12, y);
}
const CLINICAL_GREY_LOG = Math.log1p(CLINICAL_GREY_CURVE);
/** S-curve grey map: smoothstep weighted against the identity. */
export const S_CURVE_MIX = 0.85;
/** High-contrast grey map exponent. */
export const HIGH_CONTRAST_GAMMA = 1.6;
/** Vivid HD tonal curve transition bounds (deep anechoic cavity toe → expanded myocardial midtones). */
export const VIVID_TOE_LO = 0.26;
export const VIVID_TOE_HI = 0.76;
/** Floor added before the log so a zero envelope compresses to −∞ dB without NaN. */
export const LOG_FLOOR = 1e-6;
/** Soft-knee highlight roll-off start (normalized log 0..1) and input span (Y_WHITE = 1.22, GPU-calibrated vs. CAMUS p99). */
export const LOG_KNEE_START = 0.81;
export const LOG_KNEE_SPAN = 0.41;

/** Reserve highlight headroom on paths enhanced by serous fluid. This C¹
 * shoulder acts after detail processing, before edge overshoot can clip.
 * Neither the measured envelope nor the refiner history is changed. */
export function fluidHighlight(y: number): number {
  if (y <= 0.94) return y;
  const d = (y - 0.94) / 0.06;
  return 0.94 + 0.06 * d / Math.sqrt(1 + d * d);
}
/**
 * Physical pericardial / diaphragmatic / pleural mirror-image artifact parameters shared identically
 * between CPU `applyConsole` and GPU `GLSL_LOG_FRAG` (pre-noise linear envelope domain).
 */
export const MIRROR_MIN_DEPTH_CM = 4.5;
export const MIRROR_MAX_RANGE_CM = 5.5;
export const MIRROR_DIAPH_LOOK_CM = 0.6;
export const MIRROR_REFL_LO = 0.2;
export const MIRROR_REFL_HI = 0.95;
export const MIRROR_BASE_LEVEL = 0.08;
export const MIRROR_ART_GAIN = 0.36;
export const MIRROR_THI_FACTOR = 0.72;
export const MIRROR_DECAY_BASE_CM = 3.0;
export const MIRROR_PERI_BASE_SHARE = 0.55;

/** True when `st` lies inside the cardiac chambers/walls/effusion (never overwritten by an anterior pericardial mirror). */
export function isCardiacInteriorStructure(st: number): boolean {
  return (
    (st >= Structure.LvCavity && st <= Structure.PapillaryMuscle) ||
    st === Structure.PericardialEffusion ||
    (st >= Structure.InteratrialSeptum && st <= Structure.RvPapillary) ||
    st === Structure.EpicardialFat ||
    st === Structure.RaAppendage ||
    st === Structure.AortomitralCurtain
  );
}

/**
 * Smooth amplitude transfer weight of an acoustic mirror echo appearing `distCm` beyond a specular
 * boundary (posterior pericardium, diaphragm–lung dome, or deep pleura). Uses intrinsic local
 * reflectance (`localRefl = amp / transmission`). The distance taper models loss of
 * specular alignment. The additional tissue attenuation is applied in mirrorEnvelope.
 */
export function mirrorEchoWeight(
  distCm: number,
  localRefl: number,
  mirrorTrans: number,
  isAirMirror: number,
  mirrorArt: number,
  harm: number,
): number {
  if (distCm <= 0 || distCm >= MIRROR_MAX_RANGE_CM) return 0;
  const r = Math.max(
    0,
    Math.min(1, (localRefl - MIRROR_REFL_LO) / (MIRROR_REFL_HI - MIRROR_REFL_LO)),
  );
  const sRefl = r * r * (3 - 2 * r);
  const t = Math.max(0, Math.min(1, (mirrorTrans - 0.001) / 0.012));
  const sTrans = t * t * (3 - 2 * t);
  const art = Math.max(0, Math.min(1, mirrorArt));
  const harmScale = harm > 0.5 ? MIRROR_THI_FACTOR : 1;
  const base = MIRROR_BASE_LEVEL * harmScale * (isAirMirror > 0.5 ? 1 : MIRROR_PERI_BASE_SHARE);
  const gain = base + MIRROR_ART_GAIN * art;
  const decayCm = MIRROR_DECAY_BASE_CM + 2.5 * art;
  const fade = Math.max(0, Math.min(1, (MIRROR_MAX_RANGE_CM - distCm) / 1.0));
  return gain * sRefl * sTrans * fade * Math.exp(-distCm / decayCm);
}

/**
 * A source at s seen through a reflector at k returns at 2k−s. Its direct echo
 * already includes the round trip to s. Two extra round trips across [s,k]
 * each cost T(k)/T(s). A finite-aperture estimate may rise with depth, so
 * constrain the segment to passive transmission. Unknown relative phase
 * after detection means adding powers. TGC applies at the arrival time only.
 */
export function mirrorEnvelope(
  direct: number, source: number, sourceTr: number, mirrorTr: number, weight: number, sourceTissue: number,
): number {
  // The transducer–pleura train is already in the beam. Never reflect a
  // proximal skin echo, an air return or its shadow back into that train.
  if (sourceTissue === Tissue.None || sourceTissue === Tissue.Skin || sourceTissue === Tissue.Lung ||
      !(sourceTr > 0) || !(mirrorTr > 0) || !(weight > 0)) return direct;
  const segment = Math.min(1, mirrorTr / sourceTr);
  const reflected = source * weight * segment * segment;
  return Math.sqrt(direct * direct + reflected * reflected);
}

/**
 * Returns 1 if sample `k` is an air-backed mirror interface (diaphragm–lung dome or deep pleural entry),
 * 0 if it is the outer edge of the posterior pericardium, or -1 if it is not a mirror interface.
 */
function mirrorInterfaceAir(
  tissue: Uint8Array,
  structure: Uint8Array,
  base: number,
  k: number,
  samples: number,
  diaphLook: number,
): number {
  const tiK = tissue[base + k] ?? 0;
  const stK = structure[base + k] ?? 0;
  const tiNext = tissue[base + k + 1] ?? 0;
  const stNext = structure[base + k + 1] ?? 0;
  // When the pleura directly abuts the sac, only the air boundary reflects.
  if (tiK === Tissue.Pericardium && tiNext !== Tissue.Pericardium && tiNext !== Tissue.Lung &&
      !isCardiacInteriorStructure(stNext)) {
    return 0;
  }
  if (stK === Structure.Diaphragm && stNext !== Structure.Diaphragm) {
    const hi = Math.min(samples - 1, k + diaphLook);
    for (let j = k + 1; j <= hi; j++) {
      if ((tissue[base + j] ?? 0) === Tissue.Lung) return 1;
    }
  }
  if (tiK === Tissue.Lung && (tissue[base + k - 1] ?? 0) !== Tissue.Lung) {
    const lo = Math.max(0, k - diaphLook);
    for (let j = k - 1; j >= lo; j--) {
      if ((structure[base + j] ?? 0) === Structure.Diaphragm) return -1;
    }
    return 1;
  }
  return -1;
}

/**
 * C¹-continuous monotonic soft-knee highlight compression on normalized log echo `y = 0.5 + (db − DR_PIVOT_DB) / DR`.
 * Exact identity on [0, LOG_KNEE_START] (cavity blood, clutter, and normal myocardium stay untouched) and
 * a cubic Hermite shoulder over [LOG_KNEE_START, LOG_KNEE_START + LOG_KNEE_SPAN] so hyper-reflective
 * pericardium, fibrous trigones, and calcified valves retain internal tonal gradation instead of flat clipping.
 */
export function softKneeCompress(y: number): number {
  if (y <= 0) return 0;
  if (y <= LOG_KNEE_START) return y;
  const w = LOG_KNEE_SPAN;
  if (y >= LOG_KNEE_START + w) return 1;
  const h = 1 - LOG_KNEE_START;
  const m = w / h;
  const t = (y - LOG_KNEE_START) / w;
  return LOG_KNEE_START + h * t * (m + (3 - 2 * m) * t + (m - 2) * t * t);
}
/**
 * Round off the low end of the B-mode log detector instead of clipping all
 * subthreshold noise to zero. Match both value and slope at the join. Taper
 * just the weak background in the last 1.5% of the aperture and last 3 mm
 * of the receive gate. Strong interfaces retain their full sector coverage.
 */
export function bmodeToe(y: number, borderFraction: number, rangeLeftCm: number): number {
  if (y >= 0.24) return y;
  const level = y < 0.04 ? 0.04 / (2 - y / 0.04) : y;
  const window = 0.5 + 0.5 * smoothstep(0, 1, Math.min(borderFraction / 0.015, rangeLeftCm / 0.3));
  return level * (window + (1 - window) * smoothstep(0.13, 0.24, level));
}
/** 20 / ln(10): exact multiplier to compute 20*log10(x) via faster Math.log(x). */
const LOG10E_20 = 20 / Math.LN10;
/** 4096-entry LUTs for clinical & high-contrast gray curves (< 0.0001 max error vs exact expm1/pow). */
export const GRAY_LUT_SIZE = 4096;
function clinicalGrayLut(pulses = 0): Uint8Array {
  // Averaging n detected pulses retains the noise pedestal while
  // removing 1 - 1/n of its variance. Raise the low-level reject
  // progressively as the pedestal becomes distinguishable from speckle.
  const floor = pulses ? 0.28 * Math.sqrt(1 - 1 / pulses) : 0;
  return Uint8Array.from({ length: GRAY_LUT_SIZE + 1 }, (_, i) => {
    const y = i / GRAY_LUT_SIZE;
    const g = Math.expm1(y * CLINICAL_GREY_LOG) / CLINICAL_GREY_CURVE;
    const toe = pulses ? 0.14 + 0.86 * smoothstep(floor, floor + 0.23, y) : clinicalToe(y);
    return Math.round(toe * g * 255);
  });
}
const CLINICAL_GRAY_LUT = clinicalGrayLut();
// Beyond 32 pulses the remaining variance falls below 3.2%.
const MMODE_CLINICAL_GRAY_LUT = Array.from({ length: 32 }, (_, i) => clinicalGrayLut(i + 1));
// A single M-mode pulse still uses a different toe from a 2D acquisition.
function clinicalPulseCount(mmodePulses?: number): number {
  return mmodePulses ? Math.min(MMODE_CLINICAL_GRAY_LUT.length, Math.max(1, Math.round(mmodePulses))) : 0;
}
function clinicalLutFor(mmodePulses?: number): Uint8Array {
  const pulses = clinicalPulseCount(mmodePulses);
  return pulses ? MMODE_CLINICAL_GRAY_LUT[pulses - 1]! : CLINICAL_GRAY_LUT;
}
const HIGH_CONTRAST_LUT = Uint8Array.from({ length: GRAY_LUT_SIZE + 1 }, (_, i) => {
  const y = i / GRAY_LUT_SIZE;
  return Math.round(Math.pow(y, HIGH_CONTRAST_GAMMA) * 255);
});
/**
 * Strictly monotonic C¹ Vivid HD tonal transfer curve (GE Vivid / Philips EPIQ cardiac style):
 * suppresses washed-out blood-pool noise below VIVID_TOE_LO into rich dark charcoal, lifts myocardial
 * mid-low contrast steeply across grey 73–120, and transitions smoothly to linear highlight headroom above
 * VIVID_TOE_HI so bright septa and calcific/pericardial highlights retain internal texture without clipping.
 */
export function vividGrayCurve(y: number): number {
  const c = y <= 0 ? 0 : y >= 1 ? 1 : y;
  const t = Math.max(0, Math.min(1, (c - VIVID_TOE_LO) / (VIVID_TOE_HI - VIVID_TOE_LO)));
  const w = t * t * (3 - 2 * t);
  const toe = c * c;
  return toe + (c - toe) * w;
}
const S_CURVE_LUT = Uint8Array.from({ length: GRAY_LUT_SIZE + 1 }, (_, i) => {
  const y = i / GRAY_LUT_SIZE;
  return Math.round((y * y * (3 - 2 * y) * S_CURVE_MIX + y * (1 - S_CURVE_MIX)) * 255);
});
const VIVID_GRAY_LUT = Uint8Array.from({ length: GRAY_LUT_SIZE + 1 }, (_, i) => {
  return Math.round(vividGrayCurve(i / GRAY_LUT_SIZE) * 255);
});
/** Grey byte of one compressed level y (0..1) under a grey map, exactly as step 7 of `applyConsole` writes it. */
export function grayMapByte(y: number, grayMap: AcquisitionSettings['grayMap'], mmodePulses?: number): number {
  const c = y <= 0 ? 0 : y >= 1 ? 1 : y;
  const lut =
    grayMap === 'vivid'
      ? VIVID_GRAY_LUT
      : grayMap === 'clinical'
        ? clinicalLutFor(mmodePulses)
        : grayMap === 's-curve'
          ? S_CURVE_LUT
          : grayMap === 'high-contrast'
            ? HIGH_CONTRAST_LUT
            : null;
  return lut ? lut[(c * GRAY_LUT_SIZE + 0.5) | 0]! : (c * 255 + 0.5) | 0;
}
/**
 * Receiver-noise magnitude table: the Rayleigh tail is truncated at this fraction of the CDF (3.3 RMS), the
 * magnitude comes from the high 16 bits of the hash and the phase from its low 10 bits (decision 91).
 */
export const NOISE_TAIL = 0.999999;
export const NOISE_MAGNITUDE_BINS = 65536;
export const NOISE_PHASE_BINS = 1024;

/**
 * Persistence weight of a frame that arrives `elapsedS` after the previous one, for a scanner whose frame interval is
 * `intervalS` (decision 94, external audit F12). The setting is the weight of the history per acquired frame, so over
 * any stretch of time the history keeps persistence^(elapsed / interval): a frame the renderer could not produce on time
 * still counts as elapsed time, and the image does not smear longer on a slow device. A frame that follows the previous
 * one by less than a quarter of the interval (a late step followed by an early one) weighs as a quarter, so it still
 * contributes.
 */
export function persistenceOverTime(
  persistence: number,
  elapsedS: number,
  intervalS: number,
): number {
  if (!(persistence > 0) || !(intervalS > 0)) return 0;
  return Math.pow(persistence, Math.max(0.25, elapsedS / intervalS));
}

export function createConsoleState(seed: number): ConsoleState {
  return { prev: null, prevPreRef: null, gpuHistory: false, frameIndex: 0, seed };
}

const scratchA = { buf: new Float32Array(0) };
const scratchB = { buf: new Float32Array(0) };
const scratchComp = { buf: new Float64Array(0) };
const scratchInvDepthGain = { buf: new Float32Array(0) };
const scratchNoiseRe = { buf: new Float32Array(0) };
const scratchNoiseIm = { buf: new Float32Array(0) };
const scratchTmpRe = { buf: new Float32Array(0) };
const scratchTmpIm = { buf: new Float32Array(0) };
const scratchLineCos = { buf: new Float32Array(0) };
const noiseKernelCache = new Map<string, PsfKernels>();
/**
 * One 32-bit hash per noise sample: its high 16 bits draw the magnitude (Rayleigh, E|z|² = NOISE_RMS², tail truncated at
 * 3.3 RMS, where |z|² exceeds it with probability 1.5·10⁻⁵) and its low 10 bits the phase; the GPU passes evaluate the
 * same expressions on the same bits.
 */
const NOISE_MAGNITUDE = Float32Array.from(
  { length: NOISE_MAGNITUDE_BINS },
  (_, i) => NOISE_RMS * Math.sqrt(-Math.log(1 - NOISE_TAIL * (i / NOISE_MAGNITUDE_BINS))),
);
const NOISE_COS = Float32Array.from({ length: NOISE_PHASE_BINS }, (_, i) =>
  Math.cos((2 * Math.PI * i) / NOISE_PHASE_BINS),
);
const NOISE_SIN = Float32Array.from({ length: NOISE_PHASE_BINS }, (_, i) =>
  Math.sin((2 * Math.PI * i) / NOISE_PHASE_BINS),
);

/** Receive response of the noise for a frame or M-mode line geometry (a few geometries alternate: frames and lines). */
function noiseKernels(spec: PolarFrameSpec, settings: AcquisitionSettings): PsfKernels {
  const key = `${spec.lines}x${spec.samples}|${spec.depthCm}|${spec.sectorRad}|${spec.focusCm}|${settings.frequencyMHz}|${settings.harmonics ? 1 : 0}`;
  let k = noiseKernelCache.get(key);
  if (!k) {
    if (noiseKernelCache.size >= 8) noiseKernelCache.clear();
    k = buildNoiseKernels(spec, settings.frequencyMHz, settings.harmonics);
    noiseKernelCache.set(key, k);
  }
  return k;
}

/**
 * Receiver noise of one frame or pulse, in place in `re`/`im` (decision 91): white complex Gaussian samples per line,
 * sample, frame index and seed, filtered by the receive response. On 2D/duplex B-mode frames (`temporalSmooth = true`),
 * cross-fades smoothly between consecutive keyframe epochs (`cos(θ)·w₀ + sin(θ)·w₁`, preserving exact E|n|² = NOISE_RMS²
 * and post-filter Gaussian statistics) without harsh per-frame TV-static interference; M-mode strip columns pass
 * `temporalSmooth = false` so consecutive columns remain pulse-independent with zero horizontal streaking.
 */
export function receiverNoise(
  k: PsfKernels,
  lines: number,
  samples: number,
  frameIndex: number,
  seed: number,
  re: Float32Array,
  im: Float32Array,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
  lineCos?: Float32Array,
  temporalSmooth = true,
): void {
  const fiU = temporalSmooth ? frameIndex : frameIndex >>> 0;
  const epoch = temporalSmooth ? Math.floor(fiU / NOISE_TEMPORAL_STRIDE) : fiU;
  const rem = temporalSmooth ? fiU - epoch * NOISE_TEMPORAL_STRIDE : 0;
  if (rem === 0) {
    for (let li = 0; li < lines; li++)
      for (let si = 0; si < samples; si++) {
        const h = hash3(li, si, epoch, seed) * 4294967296;
        const r = NOISE_MAGNITUDE[h >>> 16]!,
          q = h & (NOISE_PHASE_BINS - 1);
        re[li * samples + si] = r * NOISE_COS[q]!;
        im[li * samples + si] = r * NOISE_SIN[q]!;
      }
  } else {
    const u = rem / NOISE_TEMPORAL_STRIDE;
    const s = u * u * (3 - 2 * u);
    const theta = 0.5 * Math.PI * s;
    const c0 = Math.cos(theta);
    const c1 = Math.sin(theta);
    const epoch1 = (epoch + 1) >>> 0;
    for (let li = 0; li < lines; li++)
      for (let si = 0; si < samples; si++) {
        const h0 = hash3(li, si, epoch, seed) * 4294967296;
        const r0 = NOISE_MAGNITUDE[h0 >>> 16]!,
          q0 = h0 & (NOISE_PHASE_BINS - 1);
        const h1 = hash3(li, si, epoch1, seed) * 4294967296;
        const r1 = NOISE_MAGNITUDE[h1 >>> 16]!,
          q1 = h1 & (NOISE_PHASE_BINS - 1);
        re[li * samples + si] = c0 * r0 * NOISE_COS[q0]! + c1 * r1 * NOISE_COS[q1]!;
        im[li * samples + si] = c0 * r0 * NOISE_SIN[q0]! + c1 * r1 * NOISE_SIN[q1]!;
      }
  }
  filterComplex(re, im, lines, samples, k, tmpRe, tmpIm, lineCos);
}

/** A view of n samples on a scratch buffer that only grows: frames and M-mode lines alternate without reallocating. */
function ensure(s: { buf: Float32Array }, n: number): Float32Array {
  if (s.buf.length < n) s.buf = new Float32Array(n);
  return s.buf.length === n ? s.buf : s.buf.subarray(0, n);
}

/**
 * Default depth compensation of the (fictional) console, dB per cm and MHz of the two-way path. 0.38 until the heart was
 * moved behind the chest wall (decision 66), then 0.45: the extra 1.2 cm of wall on the path attenuated more than the
 * compensation returned and myocardial grey fell from 100+ to 94 at 0 dB gain. A scanner's own curve assumes the
 * soft-tissue attenuation of ~0.5 dB/cm/MHz each way, 1.0 dB/cm/MHz two-way, whatever lies on the path; the case's
 * `AcquisitionSettings.depthCompensationDbPerCmMHz` overrides it (the clinical console sweep varies it, decision 144).
 * 0.7 since the beam has its focusing profile and the receiver its lower noise floor (decision 144): the sweep against
 * CAMUS Good over cavity, myocardium, atrium, contrast and the surroundings of the ventricle scored 0.64 at 0.7 dB/cm/MHz
 * with the clinical map at 70 dB and 0 dB gain, against 0.71 at 0.45.
 */
export const DEPTH_COMPENSATION_DB_PER_CM_MHZ = 0.7;

/**
 * Depth (cm) at which the console's default compensation reads the beam's lateral spreading: the default transmit
 * focus, the depth the elevation lens also has (ELEVATION_FOCUS_CM). Read at the live transmit focus, the correction
 * cancelled the on-axis loss beyond any focus exactly, and the unit-energy PSF let the coherent echoes of a wider beam
 * gain on top: a shallow focus brightened the whole far field and a deep one darkened its own focal zone (normal A4C
 * myocardium at 14-16 cm, median grey 152 at focus 4, 139 at 9, 133 at 14). A scanner's default curve stays put when
 * the focus marker moves, so the focal zone is the brightest band and the field beyond a shallow focus falls.
 */
const CONSOLE_DIFFRACTION_FOCUS_CM = DEFAULT_ACQUISITION.focusCm;

/**
 * Default part of the console's depth compensation at depth `r` (cm), dB: the baseline curve plus the diffraction
 * correction, which gives back what the beam loses by widening beyond its focus and nothing of what it loses in front
 * of it — a scanner's near gain leaves the chest wall to fall (decision 144). Both directions are read at fixed
 * depths, whatever the transmit focus: the lateral width beyond CONSOLE_DIFFRACTION_FOCUS_CM, the elevation beyond the
 * lens's ELEVATION_FOCUS_CM (decision 252, 9 cm both). Read at the transmit focus, the elevation term gave any focus
 * but 9 cm its loss at that depth over the whole field in front of it (+3.1 dB at focus 4 or 14; A4C myocardium at
 * 2-6 cm, median grey 90 at focus 9 and 99 at 14), and the lateral term made the far field follow the focus the wrong
 * way round (CONSOLE_DIFFRACTION_FOCUS_CM). At the default focus, 9 cm, the curve is unchanged bit for bit.
 */
function defaultCompensationDb(baselineDbPerCm: number, r: number): number {
  const lateral = lateralFocusRatio(Math.max(r, CONSOLE_DIFFRACTION_FOCUS_CM), CONSOLE_DIFFRACTION_FOCUS_CM);
  const elevation = elevationFocusRatio(Math.max(r, ELEVATION_FOCUS_CM));
  return baselineDbPerCm * r - 20 * Math.log10(Math.sqrt(lateral * elevation));
}

/**
 * Ceiling of the default depth compensation, dB: what it reaches at the bottom of the calibrated default image
 * (DEFAULT_ACQUISITION, 16 cm, about 37 dB). The receiver noise is amplified with the echo, and the default image sets
 * its far background against CAMUS Good (NOISE_FLOOR). Uncapped, the curve reached 60 dB at 5 MHz and 16 cm, or at
 * 24 cm, and turned the far field into white snow brighter than the heart: higher
 * frequency gave a brighter deep field instead of less penetration. Capped, the far field fades to the calibrated noise
 * background; the user's TGC and gain still raise it on top.
 */
export const DEFAULT_COMPENSATION_CAP_DB = defaultCompensationDb(
  (DEFAULT_ACQUISITION.depthCompensationDbPerCmMHz ?? DEPTH_COMPENSATION_DB_PER_CM_MHZ) *
    DEFAULT_ACQUISITION.frequencyMHz,
  DEFAULT_ACQUISITION.depthCm,
);

/**
 * Depth (cm) over the chest wall where 2nd-harmonic energy builds up in THI: below this depth fundamental and THI
 * share the same near-field baseline compensation, and beyond it fundamental uses `1 / HARMONIC_ATTEN_FACTOR` of the
 * THI slope so deep echoes are not over-amplified while mid-cavity fundamental clutter keeps its calibrated contrast.
 */
const HARMONIC_BUILDUP_CM = 2.0;

/**
 * Per-sample amplification of the console: default depth compensation (up to DEFAULT_COMPENSATION_CAP_DB) plus the
 * TGC curve, capped at 60 dB, times the overall gain. The optional second row is the inverse
 * automatic ramp only. Both rows are shared with the GPU via the compensation texture.
 */
export function consoleCompensation(
  settings: AcquisitionSettings,
  spec: PolarFrameSpec,
  out: Float32Array | Float64Array,
  invDepthGain?: Float32Array,
): void {
  const dr = spec.depthCm / spec.samples;
  const baselineDbPerCm =
    (settings.depthCompensationDbPerCmMHz ?? DEPTH_COMPENSATION_DB_PER_CM_MHZ) *
    settings.frequencyMHz;
  const fundSlopeDiff = settings.harmonics ? 0 : baselineDbPerCm * (1 - 1 / HARMONIC_ATTEN_FACTOR);
  const gainLin = Math.pow(10, settings.gainDb / 20);
  for (let si = 0; si < spec.samples; si++) {
    const r = (si + 0.5) * dr;
    const rawDb =
      defaultCompensationDb(baselineDbPerCm, r) - fundSlopeDiff * Math.max(0, r - HARMONIC_BUILDUP_CM);
    const defaultDb = Math.min(rawDb, DEFAULT_COMPENSATION_CAP_DB);
    if (invDepthGain) invDepthGain[si] = Math.pow(10, -defaultDb / 20);
    const compDb = defaultDb + tgcAtDepth(settings, r);
    out[si] = Math.pow(10, Math.min(compDb, 60) / 20) * gainLin;
  }
}

export function tgcAtDepth(
  settings: Pick<AcquisitionSettings, 'tgcDb' | 'depthCm'>,
  r: number,
): number {
  const bands = settings.tgcDb;
  const pos = (r / settings.depthCm) * (bands.length - 1);
  const i0 = Math.max(0, Math.min(bands.length - 1, Math.floor(pos)));
  const i1 = Math.min(bands.length - 1, i0 + 1);
  const t = pos - i0;
  return (bands[i0] ?? 0) * (1 - t) + (bands[i1] ?? 0) * t;
}

/**
 * The pre-knee compressed level each grey byte of a map stands for: the middle of the levels the map writes as that
 * byte, with the soft knee undone. Bytes the map never writes take their neighbours' level.
 */
const greyByteLevelCache = new Map<string, Float32Array>();
function greyByteLevels(grayMap: AcquisitionSettings['grayMap'], mmodePulses?: number): Float32Array {
  const pulses = grayMap === 'clinical' ? clinicalPulseCount(mmodePulses) : 0;
  const key = `${grayMap}:${pulses}`;
  const cached = greyByteLevelCache.get(key);
  if (cached) return cached;
  const lo = new Float32Array(256).fill(NaN);
  const hi = new Float32Array(256);
  for (let i = 0; i <= GRAY_LUT_SIZE; i++) {
    const y = i / GRAY_LUT_SIZE;
    const b = grayMapByte(y, grayMap, pulses);
    if (Number.isNaN(lo[b]!)) lo[b] = y;
    hi[b] = y;
  }
  const levels = new Float32Array(256).fill(NaN);
  for (let b = 0; b < 256; b++) {
    if (Number.isNaN(lo[b]!)) continue;
    const knee = (lo[b]! + hi[b]!) / 2;
    if (knee <= LOG_KNEE_START) {
      levels[b] = knee;
      continue;
    }
    let a = LOG_KNEE_START;
    let c = LOG_KNEE_START + LOG_KNEE_SPAN;
    for (let it = 0; it < 32; it++) {
      const m = (a + c) / 2;
      if (softKneeCompress(m) < knee) a = m;
      else c = m;
    }
    levels[b] = (a + c) / 2;
  }
  for (let b = 0; b < 256; b++) {
    if (!Number.isNaN(levels[b]!)) continue;
    let l = b - 1;
    while (l >= 0 && Number.isNaN(levels[l]!)) l--;
    let r = b + 1;
    while (r < 256 && Number.isNaN(levels[r]!)) r++;
    levels[b] = l < 0 ? levels[r]! : r > 255 ? levels[l]! : (levels[l]! + levels[r]!) / 2;
  }
  greyByteLevelCache.set(key, levels);
  return levels;
}

let lastGreyRemap: { key: string; lut: Uint8Array } | null = null;

/**
 * Grey re-display of a stored 2D frame at the console's gain, dynamic range, grey map and TGC now, as raw-data scanners
 * re-display a frozen loop. Each stored byte goes back to its compressed level (inverse grey map and soft knee), shifts by
 * the change of gain and TGC over the acquired range, opens or closes about mid grey for a new range, and is written with
 * the grey map now. Speckle reduction, edge enhancement and persistence act on the compressed level before the grey map
 * and nearly commute with the shift: against the console run at the new setting with the same noise, a core A4C frame
 * reads within a mean 0.30 grey at +6 dB, 0.35 at +12, 0.21 at −12, 0.44 at DR 50, 0.24 at DR 90 and 0.28 with the TGC
 * [0,0,6,10,10,4,0,−6], with ≤ 0.23 % of the samples more than 3 grey off (≤ 0.59 % with a persistence history: speckle
 * nulls are clamped before the blend). Black and saturated bytes keep what they lost. Mirrored echoes follow
 * the TGC at their displayed depth in both live and frozen frames. Depth compensation,
 * frequency and power stay the acquisition's. A LUT indexed by byte, or by sample × 256 + byte when
 * the shift varies with depth (TGC); null when nothing changed.
 */
/**
 * Per-sample linear console compensation evaluated at arbitrary physical depths `depthsCm` (cm).
 * Used by Adjustable Anatomical M-Mode (AMM) so both echo and receiver noise follow each sample's
 * true transducer depth `rBeam`, and frozen AMM TGC remaps match live AMM TGC identically.
 */
export function consoleCompensationAtDepths(
  settings: AcquisitionSettings,
  depthsCm: ArrayLike<number>,
  count: number,
  out: Float32Array | Float64Array,
): void {
  const baselineDbPerCm =
    (settings.depthCompensationDbPerCmMHz ?? DEPTH_COMPENSATION_DB_PER_CM_MHZ) *
    settings.frequencyMHz;
  const fundSlopeDiff = settings.harmonics ? 0 : baselineDbPerCm * (1 - 1 / HARMONIC_ATTEN_FACTOR);
  const gainLin = Math.pow(10, settings.gainDb / 20);
  for (let si = 0; si < count; si++) {
    const r = depthsCm[si]!;
    const rawDb =
      defaultCompensationDb(baselineDbPerCm, r) - fundSlopeDiff * Math.max(0, r - HARMONIC_BUILDUP_CM);
    const defaultDb = Math.min(rawDb, DEFAULT_COMPENSATION_CAP_DB);
    const compDb = defaultDb + tgcAtDepth(settings, r);
    out[si] = Math.pow(10, Math.min(compDb, 60) / 20) * gainLin;
  }
}

export function frozenGreyRemap(
  acq: AcquisitionSettings,
  now: AcquisitionSettings,
  spec: PolarFrameSpec,
  depthsCm?: ArrayLike<number>,
  depthsKey?: string,
  mmodePulses?: number,
): Uint8Array | null {
  const unchanged =
    now.gainDb === acq.gainDb &&
    now.dynamicRangeDb === acq.dynamicRangeDb &&
    now.grayMap === acq.grayMap &&
    now.tgcDb.length === acq.tgcDb.length &&
    now.tgcDb.every((db, i) => db === acq.tgcDb[i]);
  if (unchanged) return null;
  const key = [
    acq.gainDb, acq.dynamicRangeDb, acq.grayMap, acq.tgcDb.join(','), acq.depthCm, acq.frequencyMHz,
    acq.harmonics ? 1 : 0, acq.depthCompensationDbPerCmMHz, now.gainDb, now.dynamicRangeDb, now.grayMap, now.tgcDb.join(','),
    spec.samples, spec.depthCm, spec.focusCm, clinicalPulseCount(mmodePulses),
    ...(depthsCm ? [depthsKey ?? 'custom-depths'] : []),
  ].join('|');
  if (lastGreyRemap?.key === key) return lastGreyRemap.lut;
  const { samples } = spec;
  const acquired = new Float64Array(samples);
  const shifted = new Float64Array(samples);
  if (depthsCm && depthsCm.length >= samples) {
    consoleCompensationAtDepths(acq, depthsCm, samples, acquired);
    consoleCompensationAtDepths({ ...acq, gainDb: now.gainDb, tgcDb: now.tgcDb }, depthsCm, samples, shifted);
  } else {
    consoleCompensation(acq, spec, acquired);
    consoleCompensation({ ...acq, gainDb: now.gainDb, tgcDb: now.tgcDb }, spec, shifted);
  }
  const shiftDb = new Float64Array(samples);
  let uniform = true;
  for (let si = 0; si < samples; si++) {
    shiftDb[si] = 20 * Math.log10(shifted[si]! / acquired[si]!);
    if (Math.abs(shiftDb[si]! - shiftDb[0]!) > 1e-6) uniform = false;
  }
  const levels = greyByteLevels(acq.grayMap, mmodePulses);
  const rows = uniform ? 1 : samples;
  const lut = new Uint8Array(rows * 256);
  for (let r = 0; r < rows; r++) {
    const shift = shiftDb[r]!;
    for (let b = 0; b < 256; b++) {
      const y = 0.5 + ((levels[b]! - 0.5) * acq.dynamicRangeDb + shift) / now.dynamicRangeDb;
      lut[r * 256 + b] = grayMapByte(softKneeCompress(y), now.grayMap, mmodePulses);
    }
  }
  lastGreyRemap = { key, lut };
  return lut;
}

/** Writes `src` (lines × samples grey bytes) through a `frozenGreyRemap` LUT into `out`. */
export function remapGrey(
  src: Uint8ClampedArray,
  lut: Uint8Array,
  samples: number,
  out: Uint8ClampedArray,
): void {
  if (lut.length === 256) {
    for (let i = 0; i < src.length; i++) out[i] = lut[src[i]!]!;
    return;
  }
  for (let base = 0; base < src.length; base += samples)
    for (let si = 0; si < samples; si++) out[base + si] = lut[si * 256 + src[base + si]!]!;
}

/**
 * Case-configurable artifacts (spec 12, case 12): intensities 0..1. The console applies only the mirror: the image beyond
 * a strong specular interface (pericardium/lung) repeats the shallower image. Beam width and side lobes belong to the
 * renderer PSF (the first widens the lateral beam away from the focus, the second raises its side lobes, decision 155)
 * and are carried here only for completeness.
 */
export interface ArtifactSettings {
  sideLobe: number;
  mirror: number;
  beamWidth: number;
}
export const NO_ARTIFACTS: ArtifactSettings = { sideLobe: 0, mirror: 0, beamWidth: 0 };

/**
 * Options of an M-mode column (decision 84): `noisePulses` pulses of one column, each detected with its own receiver noise
 * and averaged per sample (decision 91), `edgeStep` samples between the centre and the neighbours of the edge enhancement
 * (a line finer than a frame keeps the frame's enhancement length), and no persistence history.
 */
export interface ConsoleLineOptions {
  noisePulses: number;
  edgeStep: number;
  /** Optional per-sample linear console compensation override (e.g., AMM true transducer depth `rBeam`). */
  compensationOverride?: Float64Array;
}

export function applyConsole(
  frame: PolarFrame,
  settings: AcquisitionSettings,
  state: ConsoleState,
  outU8: Uint8ClampedArray,
  artifacts: ArtifactSettings = NO_ARTIFACTS,
  line: ConsoleLineOptions | null = null,
): void {
  const { lines, samples, depthCm } = frame.spec;
  const n = lines * samples;
  const dr = depthCm / samples;
  const dr_ = settings.dynamicRangeDb;
  const overlap = line ? 0 : receiverPulseOverlap(10 * dr, axialFwhmMm(settings.frequencyMHz, settings.harmonics));
  const a = ensure(scratchA, n);
  const b = ensure(scratchB, n);
  const fi = state.frameIndex;
  const invDepthGain = line ? undefined : ensure(scratchInvDepthGain, samples);
  let compensation: Float64Array;
  if (line?.compensationOverride && line.compensationOverride.length >= samples) {
    compensation = line.compensationOverride;
  } else {
    if (scratchComp.buf.length < samples) scratchComp.buf = new Float64Array(samples);
    compensation = scratchComp.buf;
    consoleCompensation(settings, frame.spec, compensation, invDepthGain);
  }
  const pulses = line ? Math.max(1, Math.round(line.noisePulses)) : 1;
  // 0) the console's transmit power scales the echo, not the receiver noise (decision 361): 1 at full power
  const tx = bmodeEchoGain(settings, line !== null);
  // 1) receiver noise joins the echo before detection (decision 91). Adding its envelope to the detected echo, as before,
  // filled every speckle null with a positive offset; white noise per sample drew a grain finer than the resolution.
  // |A + n| with n complex has the distribution of |A·e^{iθ} + n| for any echo phase θ, so the detected echo serves as
  // A. The pulses of an M-mode column average their detected envelopes. Amplification follows, for noise and echo alike.
  const k = noiseKernels(frame.spec, settings);
  const nRe = ensure(scratchNoiseRe, n),
    nIm = ensure(scratchNoiseIm, n),
    tRe = ensure(scratchTmpRe, n),
    tIm = ensure(scratchTmpIm, n);
  const lineCos =
    lines > 1 ? sectorLineCos(lines, frame.spec.sectorRad, ensure(scratchLineCos, lines)) : undefined;
  if (line) {
    a.fill(0);
    for (let p = 0; p < pulses; p++) {
      receiverNoise(k, lines, samples, fi + p, state.seed, nRe, nIm, tRe, tIm, lineCos, false);
      for (let i = 0; i < n; i++) {
        const x = (frame.amplitude[i] ?? 0) * tx + nRe[i]!,
          y = nIm[i]!;
        a[i]! += Math.sqrt(x * x + y * y);
      }
    }
    // Short ensembles leave a broad distribution around the Rayleigh
    // pedestal. Its variance falls as 1/N. At the long-ensemble limit
    // the clinical grey map already rejects the residual floor.
    const reject = 0.73 * smoothstep(1 / MMODE_CLINICAL_GRAY_LUT.length, 1 / 6, 1 / pulses);
    for (let si = 0; si < samples; si++) {
      const g = (compensation[si] ?? 1) / pulses;
      for (let li = 0; li < lines; li++) {
        const i = li * samples + si;
        // Reject before depth compensation, preserving resolved echoes.
        // The decorrelated pleural coda already includes the noise floor.
        const snr = frame.amplitude[i]! * tx / NOISE_RMS;
        a[i]! *= frame.tissue[i] === Tissue.Lung ? g : g * (1 - reject * (1 - smoothstep(0, 1.6, snr)));
      }
    }
  } else {
    receiverNoise(k, lines, samples, receiverNoisePosition(frame.timeS, fi), state.seed, nRe, nIm, tRe, tIm, lineCos);
    // 1b) physical pericardial / diaphragmatic / pleural mirror-image echo (pre-noise, TGC-consistent,
    // mirrored 1:1 on GPU in GLSL_LOG_FRAG)
    const minSi = Math.floor(MIRROR_MIN_DEPTH_CM / dr);
    const maxSpan = Math.ceil(MIRROR_MAX_RANGE_CM / dr);
    const diaphLook = Math.max(2, Math.floor(MIRROR_DIAPH_LOOK_CM / dr + 0.5));
    const mirrorArt = artifacts.mirror;
    const harmFlag = settings.harmonics ? 1 : 0;
    for (let li = 0; li < lines; li++) {
      const base = li * samples;
      let mirrorK = -1;
      let mirrorAir = 0;
      let mirrorPeakAmp = 0;
      let mirrorTr = 0;
      for (let si = 0; si < samples; si++) {
        const idx = base + si;
        const km = si - 1;
        if (km >= minSi && km >= 1 && km + 1 < samples) {
          const matchAir = mirrorInterfaceAir(
            frame.tissue,
            frame.structure,
            base,
            km,
            samples,
            diaphLook,
          );
          if (matchAir >= 0) {
            mirrorK = km;
            mirrorAir = matchAir;
            mirrorPeakAmp = Math.max(
              frame.amplitude[base + km - 1] ?? 0,
              frame.amplitude[base + km] ?? 0,
              frame.amplitude[base + km + 1] ?? 0,
            );
            mirrorTr = Math.max(
              frame.transmission[base + km] ?? 0,
              frame.transmission[base + km - 1] ?? 0,
            );
          }
        }
        let ampEff = frame.amplitude[idx] ?? 0;
        if (
          mirrorK >= 0 &&
          si - mirrorK <= maxSpan &&
          !isCardiacInteriorStructure(frame.structure[idx] ?? 0)
        ) {
          const src = 2 * mirrorK - si;
          if (src >= 0) {
            const localRefl = mirrorPeakAmp / Math.max(mirrorTr, 1e-4);
            const wMir = mirrorEchoWeight(
              (si - mirrorK) * dr,
              localRefl,
              mirrorTr,
              mirrorAir,
              mirrorArt,
              harmFlag,
            );
            if (wMir > 0) {
              const i = base + src;
              ampEff = mirrorEnvelope(ampEff, frame.amplitude[i]!, frame.transmission[i]!, mirrorTr, wMir, frame.tissue[i]!);
            }
          }
        }
        a[idx] = bmodeReceiverEnvelope(
          ampEff * tx,
          frame.amplitude[si > 0 ? idx - 1 : idx]! * tx,
          frame.amplitude[si + 1 < samples ? idx + 1 : idx]! * tx,
          nRe[idx]!, nIm[idx]!, invDepthGain![si]!, compensation[si]!, overlap,
        );
      }
    }
  }
  // 2) axial resolution is formed by the renderer PSF (decision 52)
  // 3) log compression / dynamic range with C¹ soft-knee highlight shoulder → 0..1 (in-place on `a`)
  // the range spans DR about DR_PIVOT_DB (mid grey)
  const invDr = 1 / dr_;
  const drOffset = dynamicRangeOffsetDb(dr_);
  for (let li = 0; li < lines; li++) {
    const border = Math.min(li + 0.5, lines - li - 0.5) / lines;
    for (let si = 0; si < samples; si++) {
      const i = li * samples + si;
      const db = Math.log(a[i]! + LOG_FLOOR) * LOG10E_20 - REF_DB;
      const y = (db + drOffset) * invDr;
      a[i] = softKneeCompress(line ? y : bmodeToe(y, border, (samples - si - 0.5) * dr));
    }
  }
  // 4) structure-oriented anisotropic speckle reduction (SRI / XRES-style) on 2D frames
  const sri = !line ? (settings.sri ?? 0) : 0;
  let cur = a;
  let tmp = b;
  if (sri > 0 && lines >= 3 && samples >= 3) {
    applySriPolar(cur, tmp, lines, samples, sri);
    cur = b;
    tmp = a;
  }
  // 4b) polar-domain EchoRealNet-GL v10 multiscale temporal micro-refiner (2D frames only; skipped on M-mode/AMM lines)
  const neuralRefiner = !line ? (settings.neuralRefiner ?? 0) : 0;
  const useRefPrev =
    !line &&
    settings.persistence > 0 &&
    state.prevPreRef !== null &&
    state.prevPreRef !== undefined &&
    state.prevPreRef.length === n;
  if (neuralRefiner > 0 && lines >= 3 && samples >= 3) {
    applyNeuralRefinerPolar(
      cur,
      tmp,
      lines,
      samples,
      neuralRefiner,
      useRefPrev ? state.prevPreRef : null,
      settings.neuralStyle ?? 'vivid',
    );
    // Keep the raw network and its recurrent input unchanged. This display
    // composition is fused into the output write of R6 on WebGL2.
    if (settings.harmonics) {
      for (let i = 0; i < n; i++) tmp[i] = harmonicDetail(cur[i]!, tmp[i]!);
    }
    // Preserve current pre-refiner buffer for the next consecutive frame BEFORE swapping `cur` with refined `tmp`.
    if (state.prevPreRef && state.prevPreRef.length === n) {
      state.prevPreRef.set(cur.subarray(0, n));
    } else {
      state.prevPreRef = new Float32Array(cur.subarray(0, n));
    }
    const swap = cur;
    cur = tmp;
    tmp = swap;
  } else if (!line) {
    if (state.prevPreRef && state.prevPreRef.length === n) {
      state.prevPreRef.set(cur.subarray(0, n));
    } else {
      state.prevPreRef = new Float32Array(cur.subarray(0, n));
    }
  }
  // 5) edge enhancement (noise-gated mild 2D 4-neighbor unsharp on 2D frames; 1D axial on M-mode columns)
  const hasFluid = !line && frame.tissue.includes(Tissue.Fluid);
  if (settings.edgeEnhance > 0) {
    const e = settings.edgeEnhance * 0.8;
    if (line) {
      const k = Math.max(1, Math.round(line.edgeStep));
      for (let li = 0; li < lines; li++) {
        const base = li * samples;
        for (let si = k; si < samples - k; si++) {
          const c = cur[base + si]!;
          const m = (cur[base + si - k]! + cur[base + si + k]!) * 0.5;
          const v = c + (c - m) * e;
          tmp[base + si] = v <= 0 ? 0 : v >= 1 ? 1 : v;
        }
        for (let si = 0; si < k; si++) {
          tmp[base + si] = cur[base + si]!;
          tmp[base + samples - 1 - si] = cur[base + samples - 1 - si]!;
        }
      }
    } else {
      const invSpan = 1 / (EDGE_GATE_HI - EDGE_GATE_LO);
      const lastLine = lines - 1;
      for (let li = 0; li < lines; li++) {
        const base = li * samples;
        const prevBase = (li > 0 ? li - 1 : 0) * samples;
        const nextBase = (li < lastLine ? li + 1 : lastLine) * samples;
        if (samples > 0) {
          tmp[base] = cur[base]!;
          tmp[base + samples - 1] = cur[base + samples - 1]!;
        }
        for (let si = 1; si < samples - 1; si++) {
          const c = cur[base + si]!;
          const m =
            EDGE_AXIAL_WEIGHT * (cur[base + si - 1]! + cur[base + si + 1]!) +
            EDGE_LATERAL_WEIGHT * (cur[prevBase + si]! + cur[nextBase + si]!);
          const gt = c <= EDGE_GATE_LO ? 0 : c >= EDGE_GATE_HI ? 1 : (c - EDGE_GATE_LO) * invSpan;
          const gate = gt * gt * (3 - 2 * gt);
          const v = c + (c - m) * e * gate;
          tmp[base + si] = v <= 0 ? 0 : v >= 1 && !hasFluid ? 1 : v;
        }
      }
    }
    const swap = cur;
    cur = tmp;
    tmp = swap;
  }
  if (hasFluid) {
    for (let base = 0; base < n; base += samples) {
      let seenFluid = false;
      for (let i = base; i < base + samples; i++) {
        if (cur[i]! > 0.94) cur[i] = seenFluid ? fluidHighlight(cur[i]!) : Math.min(1, cur[i]!);
        if (frame.tissue[i] === Tissue.Fluid) seenFluid = true;
      }
    }
  }
  // 6) persistence (reuse `state.prev` in-place to avoid per-frame TypedArray allocation)
  const p = line ? 0 : settings.persistence;
  if (line) {
    // an M-mode column has no history: each column is its own instant
  } else if (state.prev && state.prev.length === n && p > 0) {
    const prev = state.prev;
    const oneMinusP = 1 - p;
    for (let i = 0; i < n; i++) {
      const y = cur[i]! * oneMinusP + prev[i]! * p;
      cur[i] = y;
      prev[i] = y;
    }
  } else if (state.prev && state.prev.length === n) {
    state.prev.set(cur);
  } else {
    state.prev = new Float32Array(cur);
  }
  // 7) gray map (O(1) 4096-entry LUT for non-linear curves)
  const gm = settings.grayMap;
  if (gm === 'vivid') {
    for (let i = 0; i < n; i++) outU8[i] = VIVID_GRAY_LUT[(cur[i]! * GRAY_LUT_SIZE + 0.5) | 0]!;
  } else if (gm === 'clinical') {
    const lut = clinicalLutFor(line ? pulses : undefined);
    for (let i = 0; i < n; i++) outU8[i] = lut[(cur[i]! * GRAY_LUT_SIZE + 0.5) | 0]!;
  } else if (gm === 's-curve') {
    for (let i = 0; i < n; i++) outU8[i] = S_CURVE_LUT[(cur[i]! * GRAY_LUT_SIZE + 0.5) | 0]!;
  } else if (gm === 'high-contrast') {
    for (let i = 0; i < n; i++) outU8[i] = HIGH_CONTRAST_LUT[(cur[i]! * GRAY_LUT_SIZE + 0.5) | 0]!;
  } else {
    for (let i = 0; i < n; i++) outU8[i] = (cur[i]! * 255 + 0.5) | 0;
  }
  state.gpuHistory = false;
  state.frameIndex++;
}

/**
 * Preserve angular contrast in the midtones of the THI log image. The optional
 * refiner predates harmonic formation and can lift a dim wall by >10 grey levels.
 * Use a bounded blend in log space, independent of labels, case and view. This
 * smooth window preserves the toe and shoulder of the display curve. Both inputs are in [0,1].
 */
export function harmonicDetail(physical: number, refined: number): number {
  const mid = 4 * physical * (1 - physical);
  return physical + (refined - physical) * (1 - 0.8 * mid * mid * mid);
}
