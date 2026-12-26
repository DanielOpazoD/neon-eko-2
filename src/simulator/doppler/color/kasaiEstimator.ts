import { smoothstep } from '@/core/vec3';
import { hash3 } from '@/core/random';
import { APERTURE_MM } from '@/simulator/probe/transducer';

/**
 * The colour field as a scanner estimates it (decision 116). Each update the velocity comes from the autocorrelation of a short
 * packet of echoes and the power from the same echoes of moving blood, so both scatter: the power of the blood's speckle
 * (exponential, averaged over the packet and the sample volume) decides whether a sample passes the display threshold,
 * and the velocity estimate scatters around the velocity, more with a broad spectrum and with a weak echo. Both are
 * correlated over about two samples and two lines (the resolution cell) and new at every update, as the blood moves on.
 * Declared values: no measured colour Doppler texture was found to calibrate against.
 */
export interface ColorEstimate {
  /** Index of the colour update: every update draws a new realization. */
  realization: number;
  seed: number;
}

export interface KasaiResult {
  velocity: Float32Array;
  power: Float32Array;
  variance: Float32Array;
  coherence: Float32Array;
  /** Fraction of received packet energy retained by the wall filter, over the same resolution cell as R0. */
  passband: Float32Array;
}

/** Pulses per colour line: the packet of the frame-rate model (decision 178). */
export const COLOR_PACKET = 8;

/**
 * Receiver noise power, relative to the echo of blood at the transmission soft tissue would leave, and the pulse-to-pulse
 * phase jitter of a laminar flow (rad): the transit of the scatterers through the sample volume and the beam's
 * geometric broadening. Declared values, set so a strong laminar flow scatters by a few per cent of Nyquist; no measured
 * colour texture was found to calibrate against. The jitter is white from pulse to pulse: it keeps e^(−0.16) of the echo
 * coherent and spreads the other 15 % flat over the PRF, where no wall filter removes it, so filtered slow blood keeps a
 * floor near −9 dB and reads fast just above the cutoff (16×16 cells, 6 updates: +4 to +8 % at twice the cutoff, 0 to
 * +4 % without jitter). A drift correlated over the packet with the same lag-one coherence does worse (a random walk:
 * floor −4 to −5 dB, +5 to +17 % at twice the cutoff): 0.4 rad per pulse is far more decorrelation than transit through
 * a real beam gives slow laminar flow. The physical model, a transit decorrelation that grows with speed, would move the
 * variance map and the noise gate with it, so the white jitter stays.
 */
export const NOISE_POWER = 0.02;
export const TRANSIT_JITTER_RAD = 0.4;
/** Low-speed coherent blood transit jitter floor (rad): ramps smoothly with |v|/scale up to TRANSIT_JITTER_RAD. */
export const TRANSIT_JITTER_FLOOR_RAD = 0.22;
/**
 * Phase-jitter floor (rad) below which spectral dispersion stays resolution-cell correlated (`+2..8`),
 * keeping laminar flow, geometric broadening, laminar RV/LV PISA, and tissue clutter bit-identical while
 * routing excess broadband turbulent variance (`turbulent > TURB_DECOUPLE_FLOOR_RAD`) to per-cell
 * independent Gaussians (`+10..16`) with exact total variance conservation (`corr² + indep² = base² + turb²`).
 */
export const TURB_DECOUPLE_FLOOR_RAD = 0.85;
/** Lag-one coherence below which thermal noise and a broad blood spectrum need a power test. */
export const NOISE_COHERENCE = 0.5;
export const NOISE_POWER_GATE = 2.5;
/** Net post-filter blood power, relative to the receiver noise floor, for the colour write envelope. */
export const BLOOD_SNR_KNEE = 6;
export const BLOOD_SNR_RELIABLE = 10;
/**
 * 2D Color Doppler turbulent soft-entry bounds (mirrored 1:1 in `GLSL_DOPPLER_SHADE_FRAG`):
 * broadband turbulent jets lose ~3/8 of packet power in the 3-basis Legendre wall filter and drop
 * below `NOISE_COHERENCE`, so a hard cutoff at `BLOOD_SNR_RELIABLE * NOISE_POWER` (0.20) punches
 * holes in the jet core. High-passband turbulent blood (`passband` across `[0.55, 0.65]`, effectively
 * requiring `passband > 0.60` to reach `COLOR_THRESHOLD` at 0 dB) enters smoothly across
 * `BLOOD_SNR_KNEE * NOISE_POWER` (0.12) to `TURB_SOFT_SNR_HI * NOISE_POWER` (0.16), gated on a
 * pre-gain echo floor (`TURB_SOFT_RAW_FLOOR_SNR..BLOOD_SNR_KNEE`) so thermal noise stays zero even
 * at +20 dB and stationary/slow tissue clutter (`passband = 0`) is strictly unaffected.
 */
export const TURB_SOFT_PASSBAND_LO = 0.55;
export const TURB_SOFT_PASSBAND_HI = 0.65;
export const TURB_SOFT_SNR_HI = 8;
export const TURB_SOFT_RAW_FLOOR_SNR = 4;

/** Receiver write strength from measured lag-zero power (already noise-subtracted) and lag-one coherence. */
export function colorPacketStrength(
  rawPower: number,
  coherence: number,
  gain: number,
  passband: number,
  threshold: number,
): number {
  // Below the wall filter's transition (-6 to -3 dB) use the original power rejection for clutter.
  // In the passband, a broad spectrum can lose coherence despite substantial energy above receiver noise.
  const pass = smoothstep(0.25, 0.5, passband);
  const linear = gain * rawPower;
  const clutterGate = NOISE_POWER_GATE * threshold;
  // The incoherent-blood gate sits in raw-power units, fixed against the post-gain write as the clutter gate is, so colour
  // gain lowers the effective SNR threshold of a weak turbulent jet as it does a laminar flow's. Noise in blood stays out
  // at any gain: rawPower is noise-subtracted, so passing at +20 dB still needs R0 >= 2·N.
  const noiseGate = BLOOD_SNR_RELIABLE * NOISE_POWER;
  if (coherence < NOISE_COHERENCE && linear < clutterGate + pass * (noiseGate - clutterGate)) return 0;
  const reliable = pass * smoothstep(BLOOD_SNR_KNEE * NOISE_POWER, BLOOD_SNR_RELIABLE * NOISE_POWER, rawPower);
  // The display uses amplitude gain. Enter the RMS envelope smoothly only for passband echoes above noise.
  return Math.min(1, gain * (rawPower + reliable * (Math.sqrt(rawPower) - rawPower)));
}

/**
 * 2D Color Doppler receiver write strength (CPU mirror of `GLSL_DOPPLER_SHADE_FRAG`'s `colorPacketStrength2d`).
 * Identical to `colorPacketStrength` for coherent flow (`coherence >= NOISE_COHERENCE`), tissue/valve clutter
 * (`passband = 0`), wall-filtered slow blood (`passband <= TURB_SOFT_PASSBAND_LO`), and strong echoes
 * (`gain * rawPower >= gate`), while replacing the discontinuous step at `rawPower = 0.20` with a smooth
 * turbulent entry for high-passband broadband blood jets.
 */
export function colorPacketStrength2d(
  rawPower: number,
  coherence: number,
  gain: number,
  passband: number,
  threshold: number,
): number {
  const safeRaw = Math.max(0, rawPower);
  const pass = smoothstep(0.25, 0.5, passband);
  const linear = gain * safeRaw;
  const clutterGate = NOISE_POWER_GATE * threshold;
  const noiseGate = BLOOD_SNR_RELIABLE * NOISE_POWER;
  const gate = clutterGate + pass * (noiseGate - clutterGate);
  const reliable =
    pass * smoothstep(BLOOD_SNR_KNEE * NOISE_POWER, BLOOD_SNR_RELIABLE * NOISE_POWER, safeRaw);
  const env = Math.min(1, gain * (safeRaw + reliable * (Math.sqrt(safeRaw) - safeRaw)));
  if (coherence < NOISE_COHERENCE && linear < gate) {
    const turbPass = smoothstep(TURB_SOFT_PASSBAND_LO, TURB_SOFT_PASSBAND_HI, passband);
    const soft =
      turbPass *
      smoothstep(BLOOD_SNR_KNEE * NOISE_POWER, TURB_SOFT_SNR_HI * NOISE_POWER, linear) *
      smoothstep(TURB_SOFT_RAW_FLOOR_SNR * NOISE_POWER, BLOOD_SNR_KNEE * NOISE_POWER, safeRaw);
    return env * soft;
  }
  return env;
}

/** 1 − |R1|/R0 of a strong laminar flow: the transit jitter and the receiver noise alone. */
export const LAMINAR_DECORRELATION =
  1 - Math.exp(-(TRANSIT_JITTER_RAD ** 2)) / (1 + NOISE_POWER);

/**
 * Speed-dependent blood transit-time pulse-to-pulse phase jitter (rad): slow laminar blood
 * traverses less of the resolution cell during the 8-pulse packet and stays highly coherent
 * (reducing white jitter leakage through the regression wall filter), while fast flow decorrelates
 * toward TRANSIT_JITTER_RAD (and up to 1.25× above Nyquist).
 */
export function colorTransitJitterRad(vMps: number, scaleMps: number): number {
  const speedFrac = Math.min(1.25, Math.abs(vMps) / Math.max(1e-3, scaleMps));
  return TRANSIT_JITTER_FLOOR_RAD + (TRANSIT_JITTER_RAD - TRANSIT_JITTER_FLOOR_RAD) * speedFrac;
}

/** Active transducer aperture in cm (shared with spectral Doppler geometric broadening). */
const APERTURE_CM = APERTURE_MM / 10;
const INV_SQRT12 = 1 / Math.sqrt(12);
/** Turbulent spectral-width factor (same 0.9 * disp * |v| calibration as `spectrum.ts`). */
export const COLOR_TURBULENT_WIDTH_K = 0.9;

/**
 * Absolute Doppler spectral velocity width σ_v (m/s) combining turbulent dispersion and
 * transverse aperture geometric broadening (Newhouse et al. 1980: v_perp · D / (r · √12)),
 * matching `spectrum.ts` so near-90° transverse flow retains geometric broadening even as v_axial → 0.
 */
export function colorSpectralWidthMps(
  vAxialMps: number,
  disp: number,
  vPerpMps: number,
  depthCm: number,
  mixingWidthMps = 0,
): number {
  let turb = COLOR_TURBULENT_WIDTH_K * disp * Math.abs(vAxialMps);
  if (mixingWidthMps > 0) {
    // Model a developing jet with transverse RMS 0.8 of the longitudinal
    // RMS. Project the covariance on the beam, including cross-flow views.
    const axial2 = vAxialMps * vAxialMps;
    const total2 = axial2 + vPerpMps * vPerpMps;
    const cos2 = total2 > 0 ? axial2 / total2 : 0;
    turb = Math.max(turb, mixingWidthMps * Math.sqrt(0.64 + 0.36 * cos2));
  }
  const geom =
    vPerpMps > 0 && depthCm > 0.25
      ? (Math.abs(vPerpMps) * APERTURE_CM * INV_SQRT12) / Math.max(1.0, depthCm)
      : 0;
  return geom > 0 ? Math.hypot(turb, geom) : turb;
}

/** Effective post-RF-compression clutter-to-blood power ratio (+8 dB ≈ 6.31×) for compact myocardium. */
export const CLUTTER_BLOOD_RATIO_POW = 6.31;
/**
 * Partial-volume clutter-to-blood power ratio for thin (~0.8 mm) fibrous valve leaflets inside a
 * ~3–4 mm Color Doppler sample cell (~−15 dB below compact myocardium), suppressing spurious
 * neon leaflet-closure stripes at clinical wall filter (20 cm/s) and nominal gain while still
 * permitting flash under strong overgain or minimum wall filter.
 */
export const VALVE_CLUTTER_RATIO_POW = 0.2;
/** Narrowband coherent spectral width (m/s) of solid myocardial/valve tissue clutter. */
export const CLUTTER_SIGMA_V_MPS = 0.02;
/** Low pulse-to-pulse phase jitter (rad) of rigid myocardial/valve scatterers over a ~1.5 ms packet. */
export const CLUTTER_JITTER_RAD = 0.04;
/**
 * Physical fundamental-frequency Color Doppler autocorrelation PSF widths (cm), calibrated on
 * Vertex AI A100 against held-out real human GE Vivid native polar beamspace clips (EchoXFlow)
 * and phased-array diffraction physics. Shared identically by CPU `kasaiEstimate` and GPU Pass D2
 * (`GLSL_DOPPLER_SHADE_FRAG`) so Color Doppler resolution stays physically tier-invariant across
 * LOW / MEDIUM / HIGH / Write-Zoom without smearing across tissue/blood boundaries.
 */
export const COLOR_PSF_SIGMA_R_CM = 0.068;
export const COLOR_PSF_SIGMA_L0_CM = 0.052;
export const COLOR_PSF_SIGMA_L_SLOPE = 0.0115;
export const COLOR_PSF_STEER_BROADEN = 0.45;
/** Discrete sample-spacing floor so coarse synthetic grids keep >= [1 2 1] autocorrelation support. */
export const COLOR_PSF_GRID_FLOOR = 0.70710678;

/** Optional polar acquisition geometry enabling the physical depth/steering-aware Color PSF. */
export interface ColorPolarGeometry {
  samples: number;
  lines: number;
  depthCm: number;
  sectorRad: number;
}

/** Precomputed orthonormal linear Legendre basis (P1) over the fixed packet length COLOR_PACKET. */
export const KASAI_LIN_BASIS = (() => {
  const lin = new Float64Array(COLOR_PACKET);
  let normSq = 0;
  for (let p = 0; p < COLOR_PACKET; p++) {
    lin[p] = p - (COLOR_PACKET - 1) / 2;
    normSq += lin[p]! * lin[p]!;
  }
  const invNorm = 1 / Math.sqrt(normSq);
  for (let p = 0; p < COLOR_PACKET; p++) lin[p]! *= invNorm;
  return lin;
})();
const LIN_BASIS = KASAI_LIN_BASIS;

/** Precomputed orthonormal quadratic Legendre basis (P2) over COLOR_PACKET, orthogonal to P0 and P1. */
export const KASAI_QUAD_BASIS = (() => {
  const quad = new Float64Array(COLOR_PACKET);
  const mid = (COLOR_PACKET - 1) / 2;
  let meanU2 = 0;
  for (let p = 0; p < COLOR_PACKET; p++) {
    const u = p - mid;
    meanU2 += u * u;
  }
  meanU2 /= COLOR_PACKET;
  let normSq = 0;
  for (let p = 0; p < COLOR_PACKET; p++) {
    const u = p - mid;
    const q = u * u - meanU2;
    quad[p] = q;
    normSq += q * q;
  }
  const invNorm = 1 / Math.sqrt(normSq);
  for (let p = 0; p < COLOR_PACKET; p++) quad[p]! *= invNorm;
  return quad;
})();
const QUAD_BASIS = KASAI_QUAD_BASIS;

/**
 * Share of a unit tone's packet power that lies on the Legendre components P0 (mean), P1 and P2, for a tone turning by
 * `w` rad per pulse (π·v/Nyquist). A regression filter that removes the share s_k of each component leaves the tone
 * 1 − Σ (2·s_k − s_k²)·a_k of its power: the filter's response, computed instead of guessed.
 */
function legendreTonePower(w: number, out: Float64Array): Float64Array {
  let r0 = 0;
  let i0 = 0;
  let r1 = 0;
  let i1 = 0;
  let r2 = 0;
  let i2 = 0;
  for (let p = 0; p < COLOR_PACKET; p++) {
    const c = Math.cos(w * p);
    const s = Math.sin(w * p);
    r0 += c;
    i0 += s;
    r1 += c * LIN_BASIS[p]!;
    i1 += s * LIN_BASIS[p]!;
    r2 += c * QUAD_BASIS[p]!;
    i2 += s * QUAD_BASIS[p]!;
  }
  out[0] = (r0 * r0 + i0 * i0) / (COLOR_PACKET * COLOR_PACKET);
  out[1] = (r1 * r1 + i1 * i1) / COLOR_PACKET;
  out[2] = (r2 * r2 + i2 * i2) / COLOR_PACKET;
  return out;
}

const TONE_POWER = new Float64Array(3);

/** Shares of the packet's mean (P0), linear trend (P1) and quadratic (P2) a regression wall filter removes. */
export interface WallFilterShares {
  mean: number;
  trend: number;
  quad: number;
}

/** What a tone with Legendre powers `a` keeps through a filter removing these shares: 1 − Σ (2·s_k − s_k²)·a_k. */
function keptPower(a: Float64Array, s: WallFilterShares): number {
  return Math.max(
    0,
    1 -
      (2 * s.mean - s.mean * s.mean) * a[0]! -
      (2 * s.trend - s.trend * s.trend) * a[1]! -
      (2 * s.quad - s.quad * s.quad) * a[2]!,
  );
}

/**
 * Expected share of its power a laminar flow at `vMps` keeps through the regression wall filter with these shares: the
 * response of the 8-pulse packet to a tone turning by π·v/Nyquist per pulse. It acts on the sampled phase, so it is
 * periodic in the PRF (a flow aliasing to near zero is rejected as a slow one) and even in v. The estimator's power
 * follows it above the cutoff; below, the transit jitter keeps a floor near −9 dB (`TRANSIT_JITTER_RAD`).
 */
export function wallFilterPowerResponse(
  vMps: number,
  scaleMps: number,
  shares: WallFilterShares,
): number {
  return keptPower(legendreTonePower((Math.PI * vMps) / Math.max(1e-3, scaleMps), TONE_POWER), shares);
}

/**
 * −3 dB cutoff, as a fraction of Nyquist, of the regression wall filter with these shares: the first speed at which a
 * tone keeps half its power (scanned by 0.01 Nyquist, then bisected). 0 when a tone at rest keeps half already, a
 * filter that by this measure cuts nothing (a partial mean removal under 1 − √½ = 29 %).
 */
export function wallFilterCutoffNyquist(shares: WallFilterShares): number {
  const kept = (c: number) => keptPower(legendreTonePower(Math.PI * c, TONE_POWER), shares);
  if (kept(0) >= 0.5) return 0;
  let lo = 0;
  let hi = 0.01;
  while (hi < 1 && kept(hi) < 0.5) {
    lo = hi;
    hi += 0.01;
  }
  for (let it = 0; it < 60; it++) {
    const mid = 0.5 * (lo + hi);
    if (kept(mid) < 0.5) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/**
 * Range of the colour wall filter's −3 dB cutoff, as fractions of Nyquist, that an 8-pulse packet allows. The lower bound
 * is physics: a filter that cancels stationary echo and amplifies nothing passes at most what the mean removal passes
 * (|F·x|² = |F·(x − x̄)|² ≤ |x − x̄|²), so no such filter cuts below the mean removal's −3 dB, 0.1115 Nyquist. The upper
 * bound is the steepest filter here, mean + trend + quadratic removed, 0.321 Nyquist; a higher cutoff would need a longer
 * packet or a higher-order regression. What filters is bounded to this range (`colorWallFilterCutoffMps`).
 */
export const WF_MIN_NYQUIST = wallFilterCutoffNyquist({ mean: 1, trend: 0, quad: 0 });
export const WF_MAX_NYQUIST = wallFilterCutoffNyquist({ mean: 1, trend: 1, quad: 1 });

/** The −3 dB cutoffs (m/s) the colour wall filter can have at a Nyquist scale: 7.6 to 21.8 cm/s at 0.68 m/s. */
export function colorWallFilterRangeMps(scaleMps: number): { min: number; max: number } {
  const scale = Math.max(1e-3, scaleMps);
  return { min: WF_MIN_NYQUIST * scale, max: WF_MAX_NYQUIST * scale };
}

/**
 * The −3 dB cutoff (m/s) the colour wall filter has for a requested one at the Nyquist it acquires with: bounded to what
 * the packet allows, 0 = off. The request is what the store and the review reports keep (`ColorSettings.wallFilterMps`);
 * each consumer bounds it here: the estimator's shares (CPU 2D, GPU Pass D1, and colour M-mode, via `wallFilterShares`)
 * and the console's readout. Bounded where it was kept, a lowered scale lowered it for good: back at
 * 0.68 m/s after 0.35 the 20 cm/s default stayed 11.2 cm/s, and the moving myocardium of an A4C (CPU, 44 frames) went
 * from 112 coloured samples to 7073.
 */
export function colorWallFilterCutoffMps(wallFilterMps: number, scaleMps: number): number {
  if (!(wallFilterMps > 0)) return 0;
  const scale = Math.max(1e-3, scaleMps);
  return Math.min(WF_MAX_NYQUIST * scale, Math.max(WF_MIN_NYQUIST * scale, wallFilterMps));
}

/** Share s of a component holding power `ak` at the cutoff whose removal takes `taken` of it: (2s − s²)·ak = taken. */
function shareTaking(taken: number, ak: number): number {
  return 1 - Math.sqrt(1 - Math.min(1, Math.max(0, taken / Math.max(1e-12, ak))));
}

/**
 * Shares of the packet's mean, linear trend and quadratic the regression wall filter removes so that its −3 dB point
 * falls on the requested cutoff, bounded to what the packet allows (`colorWallFilterCutoffMps`): the mean always whole,
 * then the trend, then the quadratic, each solved in closed form from the tone powers at the cutoff. One function for the
 * CPU estimator, the GPU pass (a uniform) and the colour M-mode, so all three filter alike. Through the estimator
 * (jitter and noise included; uniform laminar flow, 16×16 cells, 6 updates, scales 0.3–1 m/s) the power is −2.4 to
 * −2.9 dB at the cutoff and the velocity reads +4 to +8 % fast at twice it: the edge of any filter reads fast, the more
 * so over the jitter's floor (`TRANSIT_JITTER_RAD`). The shares used to be ramps in WF/Nyquist never checked against
 * the response: the default 6 cm/s at 0.68 m/s removed mean + trend + 55 % of the quadratic and cut at 0.205 m/s, 3.4
 * times the label, read 0.15 m/s as 0.32, and every setting from 8 cm/s up gave the same filter.
 */
export function wallFilterShares(
  wallFilterMps: number,
  scaleMps: number,
  out: WallFilterShares = { mean: 0, trend: 0, quad: 0 },
): WallFilterShares {
  out.mean = 0;
  out.trend = 0;
  out.quad = 0;
  const cutMps = colorWallFilterCutoffMps(wallFilterMps, scaleMps);
  if (cutMps <= 0) return out;
  const a = legendreTonePower((Math.PI * cutMps) / Math.max(1e-3, scaleMps), TONE_POWER);
  // a tone at the cutoff must lose half its power: the mean takes a0, the trend and the quadratic what is left
  out.mean = 1;
  if (a[0]! + a[1]! >= 0.5) {
    out.trend = shareTaking(0.5 - a[0]!, a[1]!);
  } else {
    out.trend = 1;
    out.quad = shareTaking(0.5 - a[0]! - a[1]!, a[2]!);
  }
  return out;
}

const WF_SHARES: WallFilterShares = { mean: 0, trend: 0, quad: 0 };

/** Module-level scratch buffers reused across every packet evaluation (zero per-update heap churn). */
const XR_BUF = new Float64Array(COLOR_PACKET);
const XI_BUF = new Float64Array(COLOR_PACKET);
const JIT_LOCAL = new Float64Array(COLOR_PACKET);
const PAIR_TMP = { a: 0, b: 0 };
/** Stream offsets matching GPU Pass D1 (`glslDoppler.ts`): zSpec, zSpec2, and 4 laminar-correlated jitter pairs (8 pulses). */
const CORR_STREAM_OFFSETS = [0, 40, 2, 4, 6, 8] as const;
const INV_SQRT2 = Math.SQRT1_2;

/**
 * Scratch buffers reused across colour updates (decision 304): an update allocated ~18 typed arrays the size of the colour
 * box. Each name keeps one buffer, grown when a box needs more; the views returned are only valid until the next update.
 */
const scratchPool = new Map<string, Float32Array>();

export function colorScratch(name: string, n: number): Float32Array {
  let b = scratchPool.get(name);
  if (!b || b.length < n) {
    b = new Float32Array(Math.max(n, Math.ceil((b?.length ?? 0) * 1.5)));
    scratchPool.set(name, b);
  }
  return b.subarray(0, n);
}

let maskScratch = new Uint8Array(0);
function getCornerMask(n: number): Uint8Array {
  if (maskScratch.length < n)
    maskScratch = new Uint8Array(Math.max(n, Math.ceil(maskScratch.length * 1.5)));
  return maskScratch.subarray(0, n);
}

/**
 * Single-row hash memo for sequential 1-line calls (Color M-Mode): column `li` shares row `li - 1`
 * with column `li - 1`, halving Box–Muller evaluations while staying bit-exact identical to a fresh call.
 */
let cachedRowLi = NaN;
let cachedRowSiMin = 0;
let cachedRowNS = 0;
let cachedRowStream = 0;
let cachedRowSeed = 0;
let cachedRowMask = new Uint8Array(0);
let cachedRowPairs = new Float32Array(0);

/** A pair of independent unit Gaussians from the same two hashes (both outputs of Box–Muller), into `out`. */
function hashGaussianPair(
  li: number,
  si: number,
  stream: number,
  seed: number,
  out: { a: number; b: number },
): void {
  const u1 = hash3(li, si, stream, seed);
  const u2 = hash3(li, si, stream + 1, seed);
  const r = Math.sqrt(-2 * Math.log(Math.max(1e-12, u1)));
  const ang = 2 * Math.PI * u2;
  out.a = r * Math.cos(ang);
  out.b = r * Math.sin(ang);
}

/**
 * The colour estimate of one update (decision 300), as a scanner forms it — shared by 2D Color Doppler,
 * GPU Pass D1/D2 (`glslDoppler.ts`), and Color M-Mode (`cmmColumn.ts`). Each sample receives a packet of
 * `COLOR_PACKET` echoes: a 2-look complex Gaussian speckle amplitude correlated over a 2×2 resolution cell
 * (`0.5 * sum` of 4 corner `hashGaussianPair` draws, unit variance everywhere including `nL = 1`), turning
 * by π·v/Nyquist per pulse with correlated pulse-to-pulse transit + turbulent phase jitter plus receiver noise.
 * A 3-basis orthonormal Legendre regression wall filter removes the packet's mean, linear trend, and quadratic
 * (−3 dB at the bounded cutoff from `wallFilterShares`), acting on the sampled phase so it is periodic in the PRF.
 * Lag-zero and lag-one autocorrelations R0 and R1 are averaged with [1 2 1] weights over the resolution cell
 * strictly within the same class (blood vs tissue clutter) to produce velocity, noise-subtracted power, coherence,
 * and normalized spectral variance.
 */
export function kasaiEstimate(
  cellV: Float32Array,
  cellSigmaV: Float32Array,
  cellRel: Float32Array,
  liMin: number,
  siMin: number,
  nL: number,
  nS: number,
  scaleMps: number,
  wallFilterMps: number,
  estimate: ColorEstimate,
  cellClass?: Float32Array,
  polarGeom?: ColorPolarGeometry,
): KasaiResult {
  const n = nL * nS;
  const velocity = colorScratch('velocity', n).fill(NaN);
  const power = colorScratch('power', n).fill(0);
  const variance = colorScratch('variance', n).fill(0);
  const coherence = colorScratch('coherence', n).fill(0);
  const passband = colorScratch('passband', n).fill(0);
  if (n <= 0) return { velocity, power, variance, coherence, passband };

  const gL = nL + 1;
  const gS = nS + 1;
  const gN = gL * gS;
  const mask = getCornerMask(gN);
  mask.fill(0);

  const valid = colorScratch('valid', n);
  valid.fill(0);
  let validCount = 0;
  for (let l = 0; l < nL; l++) {
    const row = l * nS;
    const mRow0 = l * gS;
    const mRow1 = (l + 1) * gS;
    for (let k = 0; k < nS; k++) {
      const g = row + k;
      const v = cellV[g]!;
      if (v !== v) continue;
      const cls = cellClass ? cellClass[g]! : 1;
      if (cls < 0.25) continue;
      valid[g] = cls;
      validCount++;
      mask[mRow0 + k] = 1;
      mask[mRow0 + k + 1] = 1;
      mask[mRow1 + k] = 1;
      mask[mRow1 + k + 1] = 1;
    }
  }
  if (validCount === 0) return { velocity, power, variance, coherence, passband };

  // Sparse 2×2 corner hash evaluation (6 correlated Gaussian pairs = 12 floats per active corner),
  // matching GPU Pass D1 `correlatedGaussianPair` stream-for-stream: 2-look blood amplitude speckle plus
  // resolution-cell-correlated laminar transit jitter (`jitCorr`). Excess broadband turbulent phase dispersion
  // (`turbulent > TURB_DECOUPLE_FLOOR_RAD`) uses an independent per-cell Gaussian stream (`+10..16`) so turbulent mosaic grain
  // matches Pass D2's physical 3×5 PSF without 2×2 camo blobbing while keeping laminar/venous flow exact.
  const rawPairs = colorScratch('rawPairs', gN * 12);
  const baseStream = (estimate.realization * 64) >>> 0;
  const seed = estimate.seed >>> 0;
  const reusePrevRow =
    nL === 1 &&
    liMin - 1 === cachedRowLi &&
    siMin === cachedRowSiMin &&
    nS === cachedRowNS &&
    baseStream === cachedRowStream &&
    seed === cachedRowSeed;

  for (let gl = 0; gl < gL; gl++) {
    const li = liMin + gl - 1;
    const mRow = gl * gS;
    const canReuse = reusePrevRow && gl === 0;
    for (let gk = 0; gk < gS; gk++) {
      const mi = mRow + gk;
      if (!mask[mi]) continue;
      const base = mi * 12;
      if (canReuse && cachedRowMask[gk]) {
        const srcBase = gk * 12;
        for (let c = 0; c < 12; c++) rawPairs[base + c] = cachedRowPairs[srcBase + c]!;
        continue;
      }
      const si = siMin + gk - 1;
      for (let st = 0; st < 6; st++) {
        hashGaussianPair(li, si, (baseStream + CORR_STREAM_OFFSETS[st]!) >>> 0, seed, PAIR_TMP);
        rawPairs[base + st * 2] = PAIR_TMP.a;
        rawPairs[base + st * 2 + 1] = PAIR_TMP.b;
      }
    }
  }

  if (nL === 1) {
    if (cachedRowMask.length < gS) {
      cachedRowMask = new Uint8Array(gS);
      cachedRowPairs = new Float32Array(gS * 12);
    }
    const row1MaskOff = gS;
    const row1PairOff = gS * 12;
    for (let gk = 0; gk < gS; gk++) {
      const active = mask[row1MaskOff + gk]!;
      cachedRowMask[gk] = active;
      if (active) {
        const dst = gk * 12;
        const src = row1PairOff + dst;
        for (let c = 0; c < 12; c++) cachedRowPairs[dst + c] = rawPairs[src + c]!;
      }
    }
    cachedRowLi = liMin;
    cachedRowSiMin = siMin;
    cachedRowNS = nS;
    cachedRowStream = baseStream;
    cachedRowSeed = seed;
  }

  const N = COLOR_PACKET;
  const scale = Math.max(1e-3, scaleMps);
  // 3-basis orthonormal Legendre regression wall filter (P0 mean + P1 linear + P2 quadratic), its −3 dB point on the
  // requested cutoff (`wallFilterShares`)
  const { mean: meanShare, trend: trendShare, quad: quadShare } = wallFilterShares(
    wallFilterMps,
    scale,
    WF_SHARES,
  );
  const noiseAmp = Math.sqrt(NOISE_POWER * 0.5);
  const r0 = colorScratch('r0', n);
  const inputPower = colorScratch('inputPower', n);
  const r1r = colorScratch('r1r', n);
  const r1i = colorScratch('r1i', n);

  for (let l = 0; l < nL; l++) {
    const li = liMin + l;
    const row = l * nS;
    const mRow0 = l * gS;
    const mRow1 = (l + 1) * gS;
    for (let k = 0; k < nS; k++) {
      const g = row + k;
      const cls = valid[g]!;
      if (cls < 0.25) continue;
      const si = siMin + k;
      const v = cellV[g]!;
      const isClutter = cls < 0.75;
      const b00 = (mRow0 + k) * 12;
      const b01 = (mRow0 + k + 1) * 12;
      const b10 = (mRow1 + k) * 12;
      const b11 = (mRow1 + k + 1) * 12;

      const amp = Math.sqrt(cellRel[g]!) * INV_SQRT2;
      const z1r = 0.5 * (rawPairs[b00]! + rawPairs[b01]! + rawPairs[b10]! + rawPairs[b11]!) * amp;
      const z1i =
        0.5 * (rawPairs[b00 + 1]! + rawPairs[b01 + 1]! + rawPairs[b10 + 1]! + rawPairs[b11 + 1]!) * amp;
      const z2r =
        0.5 * (rawPairs[b00 + 2]! + rawPairs[b01 + 2]! + rawPairs[b10 + 2]! + rawPairs[b11 + 2]!) * amp;
      const z2i =
        0.5 * (rawPairs[b00 + 3]! + rawPairs[b01 + 3]! + rawPairs[b10 + 3]! + rawPairs[b11 + 3]!) * amp;
      const p1 = z1r * z1r + z1i * z1i;
      const p2 = z2r * z2r + z2i * z2i;
      const lookBoost = Math.sqrt(0.5 * (1 + p2 / Math.max(1e-8, p1)));
      const ar = z1r * lookBoost;
      const ai = z1i * lookBoost;

      const phi = (Math.PI * v) / scale;
      const turbulent = ((Math.PI * cellSigmaV[g]!) / scale) * INV_SQRT2;
      const baseJitter = isClutter ? CLUTTER_JITTER_RAD : colorTransitJitterRad(v, scale);
      const turbCorr = Math.min(turbulent, TURB_DECOUPLE_FLOOR_RAD);
      const corrJitter = Math.hypot(baseJitter, turbCorr);
      const turbIndep =
        turbulent > TURB_DECOUPLE_FLOOR_RAD
          ? Math.sqrt(Math.max(0, turbulent * turbulent - turbCorr * turbCorr))
          : 0;

      for (let j = 0; j < N; j++) {
        const off = 4 + j;
        JIT_LOCAL[j] =
          corrJitter *
          0.5 *
          (rawPairs[b00 + off]! + rawPairs[b01 + off]! + rawPairs[b10 + off]! + rawPairs[b11 + off]!);
      }
      if (turbIndep > 0) {
        for (let pair = 0; pair < 4; pair++) {
          hashGaussianPair(li, si, (baseStream + 10 + 2 * pair) >>> 0, seed, PAIR_TMP);
          JIT_LOCAL[2 * pair]! += turbIndep * PAIR_TMP.a;
          JIT_LOCAL[2 * pair + 1]! += turbIndep * PAIR_TMP.b;
        }
      }

      let receivedEnergy = 0;
      for (let p = 0; p < N; p++) {
        const ph = p * phi + JIT_LOCAL[p]!;
        const c = Math.cos(ph);
        const sn = Math.sin(ph);
        hashGaussianPair(li, si, (baseStream + 24 + 2 * p) >>> 0, seed, PAIR_TMP);
        XR_BUF[p] = ar * c - ai * sn + noiseAmp * PAIR_TMP.a;
        XI_BUF[p] = ar * sn + ai * c + noiseAmp * PAIR_TMP.b;
        receivedEnergy += XR_BUF[p]! ** 2 + XI_BUF[p]! ** 2;
      }

      // 3-basis orthonormal Legendre regression wall filter (P0, P1, P2)
      if (meanShare > 0) {
        let mr = 0;
        let mi = 0;
        for (let p = 0; p < N; p++) {
          mr += XR_BUF[p]!;
          mi += XI_BUF[p]!;
        }
        mr = (mr / N) * meanShare;
        mi = (mi / N) * meanShare;
        for (let p = 0; p < N; p++) {
          XR_BUF[p]! -= mr;
          XI_BUF[p]! -= mi;
        }
        if (trendShare > 0) {
          let pr = 0;
          let pi = 0;
          for (let p = 0; p < N; p++) {
            pr += XR_BUF[p]! * LIN_BASIS[p]!;
            pi += XI_BUF[p]! * LIN_BASIS[p]!;
          }
          pr *= trendShare;
          pi *= trendShare;
          for (let p = 0; p < N; p++) {
            XR_BUF[p]! -= pr * LIN_BASIS[p]!;
            XI_BUF[p]! -= pi * LIN_BASIS[p]!;
          }
          if (quadShare > 0) {
            let qr = 0;
            let qi = 0;
            for (let p = 0; p < N; p++) {
              qr += XR_BUF[p]! * QUAD_BASIS[p]!;
              qi += XI_BUF[p]! * QUAD_BASIS[p]!;
            }
            qr *= quadShare;
            qi *= quadShare;
            for (let p = 0; p < N; p++) {
              XR_BUF[p]! -= qr * QUAD_BASIS[p]!;
              XI_BUF[p]! -= qi * QUAD_BASIS[p]!;
            }
          }
        }
      }

      let a0 = 0;
      let a1r = 0;
      let a1i = 0;
      for (let p = 0; p < N; p++) a0 += XR_BUF[p]! * XR_BUF[p]! + XI_BUF[p]! * XI_BUF[p]!;
      for (let p = 0; p + 1 < N; p++) {
        // x[p+1] · conj(x[p])
        a1r += XR_BUF[p + 1]! * XR_BUF[p]! + XI_BUF[p + 1]! * XI_BUF[p]!;
        a1i += XI_BUF[p + 1]! * XR_BUF[p]! - XR_BUF[p + 1]! * XI_BUF[p]!;
      }
      inputPower[g] = receivedEnergy / N;
      r0[g] = a0 / N;
      r1r[g] = a1r / (N - 1);
      r1i[g] = a1i / (N - 1);
    }
  }

  // Averaged over the physical fundamental Color Doppler resolution cell (depth- and steering-aware
  // Gaussian autocorrelation PSF on a fixed deterministic 3x5 stencil when `polarGeom` is provided,
  // with radial line-of-sight blocking across intervening tissue/invalid cells so opposing flows
  // never bleed across 1-texel valve leaflets even at 2x zoom; legacy [1 2 1] when geometry omitted).
  const usePhysicalPsf =
    polarGeom !== undefined &&
    polarGeom.samples > 0 &&
    polarGeom.lines > 0 &&
    polarGeom.depthCm > 0 &&
    polarGeom.sectorRad > 0;
  const drCm = usePhysicalPsf ? polarGeom!.depthCm / polarGeom!.samples : 0;
  const dTheta = usePhysicalPsf ? polarGeom!.sectorRad / polarGeom!.lines : 0;
  const halfSector = usePhysicalPsf ? 0.5 * polarGeom!.sectorRad : 0;
  const effSigmaRCm = Math.max(COLOR_PSF_SIGMA_R_CM, COLOR_PSF_GRID_FLOOR * drCm);
  const inv2Sr2 = 0.5 / (effSigmaRCm * effSigmaRCm);

  for (let l = 0; l < nL; l++) {
    const li = liMin + l;
    const steerFactor = usePhysicalPsf
      ? 1 +
        COLOR_PSF_STEER_BROADEN *
          (1 / Math.max(0.75, Math.cos(-halfSector + (li + 0.5) * dTheta)) - 1)
      : 1;
    for (let k = 0; k < nS; k++) {
      const g = l * nS + k;
      const cls = valid[g]!;
      if (cls < 0.25) continue;
      let s0 = 0;
      let received = 0;
      let sr = 0;
      let sii = 0;
      let w = 0;
      if (usePhysicalPsf) {
        const si = siMin + k;
        const rCm = (si + 0.5) * drCm;
        const dlCm = Math.max(0.03, rCm * dTheta);
        const sigmaLCm = Math.max(
          (COLOR_PSF_SIGMA_L0_CM + COLOR_PSF_SIGMA_L_SLOPE * rCm) * steerFactor,
          COLOR_PSF_GRID_FLOOR * dlCm,
        );
        const inv2Sl2 = 0.5 / (sigmaLCm * sigmaLCm);
        for (let dl = -1; dl <= 1; dl++) {
          const ll = l + dl;
          if (ll < 0 || ll >= nL) continue;
          const distL = dl * dlCm;
          const wl = Math.exp(-distL * distL * inv2Sl2);
          const lRow = ll * nS;
          // Line-of-sight barrier on adjacent beam: skip off-beam taps when the beam's own center cell
          // at k is blocked by another class/tissue, preventing cross-valve leakage at oblique angles.
          const beamCenterOk =
            dl === 0 || (valid[lRow + k]! >= 0.25 && Math.abs(valid[lRow + k]! - cls) < 0.25);
          for (let dk = -2; dk <= 2; dk++) {
            const kk = k + dk;
            if (kk < 0 || kk >= nS) continue;
            if (dk === -2) {
              const midCls = valid[lRow + k - 1]!;
              if (midCls < 0.25 || Math.abs(midCls - cls) >= 0.25) continue;
              if (!beamCenterOk) continue;
            } else if (dk === 2) {
              const midCls = valid[lRow + k + 1]!;
              if (midCls < 0.25 || Math.abs(midCls - cls) >= 0.25) continue;
              if (!beamCenterOk) continue;
            } else if (dl !== 0 && dk !== 0 && !beamCenterOk) {
              const radMidCls = valid[l * nS + kk]!;
              if (radMidCls < 0.25 || Math.abs(radMidCls - cls) >= 0.25) continue;
            }
            const h = lRow + kk;
            const nCls = valid[h]!;
            if (nCls < 0.25 || Math.abs(nCls - cls) >= 0.25) continue;
            const distS = dk * drCm;
            const wt = wl * Math.exp(-distS * distS * inv2Sr2);
            s0 += wt * r0[h]!;
            received += wt * inputPower[h]!;
            sr += wt * r1r[h]!;
            sii += wt * r1i[h]!;
            w += wt;
          }
        }
      } else {
        for (let dl = -1; dl <= 1; dl++) {
          const ll = l + dl;
          if (ll < 0 || ll >= nL) continue;
          const wl = dl === 0 ? 2 : 1;
          for (let dk = -1; dk <= 1; dk++) {
            const kk = k + dk;
            if (kk < 0 || kk >= nS) continue;
            const h = ll * nS + kk;
            const nCls = valid[h]!;
            if (nCls < 0.25 || Math.abs(nCls - cls) >= 0.25) continue;
            const wt = wl * (dk === 0 ? 2 : 1);
            s0 += wt * r0[h]!;
            received += wt * inputPower[h]!;
            sr += wt * r1r[h]!;
            sii += wt * r1i[h]!;
            w += wt;
          }
        }
      }
      const p0 = s0 / w;
      if (p0 <= 0) continue;
      const m1r = sr / w;
      const m1i = sii / w;
      velocity[g] = (scale * (Math.abs(m1r) + Math.abs(m1i) > 1e-12 ? Math.atan2(m1i, m1r) : 0)) / Math.PI;
      // the noise is part of what the receiver measures: subtract its expected share, as a scanner's power estimate does
      power[g] = Math.max(0, p0 - NOISE_POWER);
      // the variance over what a laminar flow already shows through transit and noise: laminar flow reads 0, as on a
      // scanner whose variance map starts at the system's own decorrelation
      coherence[g] = Math.hypot(m1r, m1i) / p0;
      if (cls >= 0.75) passband[g] = Math.min(1, s0 / Math.max(1e-8, received));
      const raw = 1 - coherence[g]!;
      variance[g] = Math.min(
        1,
        Math.max(0, (raw - LAMINAR_DECORRELATION) / (1 - LAMINAR_DECORRELATION)),
      );
    }
  }
  return { velocity, power, variance, coherence, passband };
}
