import {
  COLOR_PALETTE_DEFAULT,
  type ColorPaletteId,
} from '@/simulator/renderer/postprocess/colorMap';

/** Default clinical spatiotemporal smoothing strength (mirrored in spatiotemporalFilter.ts). */
const DEFAULT_COLOR_SMOOTHING_VALUE = 0.45;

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
  smoothing: DEFAULT_COLOR_SMOOTHING_VALUE,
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
  const shift = viewId === 'plax' ? (plaxOffsetDeg * Math.PI) / 180 : 0;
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
  const widening =
    rvBasalDiameterCm === undefined
      ? Math.atan2(Math.max(0, depthCm - 16) * 0.5, 10)
      : Math.atan2(Math.max(0, rvBasalDiameterCm - 3.4), 7);
  // Wider PLAX sectors include the ascending aorta past the STJ.
  // Keep the standard 80° rays and track the physical edge on steering.
  const right =
    viewId === 'plax'
      ? Math.max(0, sectorRad / 2 - (40 * Math.PI) / 180)
      : viewId === 'rv-focused'
        ? widening / 2
        : 0;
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

/** Pulses per colour line: the packet of the frame-rate model (decision 178). */
export const COLOR_PACKET = 8;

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
    r1 += c * KASAI_LIN_BASIS[p]!;
    i1 += s * KASAI_LIN_BASIS[p]!;
    r2 += c * KASAI_QUAD_BASIS[p]!;
    i2 += s * KASAI_QUAD_BASIS[p]!;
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

/**
 * For unit white input the filtered covariance is FFᵀ = I − Σ s(2−s) bbᵀ.
 * Return its lag-one sum divided by its trace (same normalization as the packet sums).
 * Compute this once per acquisition, including partial projections, for CPU and D1.
 */
export function wallLagBias({ mean, trend, quad }: WallFilterShares): number {
  const dc = mean * (2 - mean);
  const lin = trend * (2 - trend);
  const sq = quad * (2 - quad);
  let lag = 0;
  for (let i = 1; i < COLOR_PACKET; i++) {
    lag -=
      dc / COLOR_PACKET +
      lin * KASAI_LIN_BASIS[i]! * KASAI_LIN_BASIS[i - 1]! +
      sq * KASAI_QUAD_BASIS[i]! * KASAI_QUAD_BASIS[i - 1]!;
  }
  return lag / (COLOR_PACKET - dc - lin - sq);
}
