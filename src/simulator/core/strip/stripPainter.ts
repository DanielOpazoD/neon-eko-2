import { smoothstep } from '@/core/vec3';
import { Tissue } from '@/simulator/anatomy/tissue';
import {
  COLOR_THRESHOLD,
  colorMap,
  type ColorSettings,
} from '@/simulator/doppler/color/colorDoppler';
import {
  colorPowerConfidence,
  ST_POW_ALPHA_MIN,
} from '@/simulator/doppler/color/spatiotemporalFilter';
import {
  SPECTRAL_BINS,
  spectralDisplayLevel,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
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
} from '@/simulator/renderer/postprocess/colorMap';
import {
  tintGrayByte,
  type ResolvedStripTint,
} from '@/simulator/renderer/postprocess/tintMap';
import type { RowMap } from '../mmodeStrip';

let stripPreTintGray = new Float32Array(0);

/**
 * Paint one column of the displayed M-mode (and optional Colour M-mode) strip RGBA buffer. A frozen strip passes `grey`,
 * a `frozenGreyRemap` LUT over the line's samples (by byte, or by sample × 256 + byte): each stored byte is re-displayed
 * at the console's grey settings now before the row taps, and the stored strip stays as acquired.
 * Optional `tissue` supplies per-sample `Tissue` IDs matching `cmm` (`F * cols`, indexed `s * cols + col`, or a single
 * column of length `F`) so CMM matches 2D Vivid Color tissue-mask bleed suppression over myocardium and valve walls.
 */
export function paintMmodeStripColumn(
  col: number,
  img: Uint8ClampedArray,
  map: RowMap,
  strip: Uint8ClampedArray,
  cols: number,
  samples: number,
  tint: ResolvedStripTint | undefined,
  cmm: Float32Array | null,
  color: ColorSettings | undefined,
  cmmVar?: Float32Array | null,
  cmmPow?: Float32Array | null,
  grey?: Uint8Array | null,
  tissue?: Uint8Array | null,
): void {
  if (map.samples !== samples) return;
  const byByte = grey?.length === 256;
  const { rows, taps, first, weights } = map;
  if (cmm && color && stripPreTintGray.length < rows) stripPreTintGray = new Float32Array(rows);
  const rgbGray: [number, number, number] = [0, 0, 0];
  const customTint = tint && tint !== 'gray' && tint !== 'neutral-gray';
  for (let y = 0; y < rows; y++) {
    let g = 0;
    const i0 = first[y]!;
    for (let k = 0; k < taps; k++) {
      const w = weights[y * taps + k]!;
      if (!(w > 0 && i0 + k < samples)) continue;
      const b = strip[(i0 + k) * cols + col]!;
      g += w * (grey ? grey[byByte ? b : (i0 + k) * 256 + b]! : b);
    }
    if (cmm && color) stripPreTintGray[y] = g;
    const o = (y * cols + col) * 4;
    if (customTint) {
      tintGrayByte(Math.round(g), tint, rgbGray);
      img[o] = rgbGray[0];
      img[o + 1] = rgbGray[1];
      img[o + 2] = rgbGray[2];
    } else {
      img[o] = g;
      img[o + 1] = g;
      img[o + 2] = g;
    }
    img[o + 3] = 255;
  }
  if (cmm && color) {
    const F = cmm.length / cols;
    const scale = Math.max(1e-3, color.scaleMps);
    const baseline = color.baselineShiftMps;
    const kPhi = Math.PI / scale;
    const invPiScale = scale / Math.PI;
    // a frozen strip inverted live: the stored velocities carry the acquired sign
    const sgn = color.flipSign ? -1 : 1;
    const isVividVelVar =
      color.showVariance && (color.palette ?? COLOR_PALETTE_DEFAULT) === 'vivid';
    const hasTissue = Boolean(tissue && (tissue.length === cmm.length || tissue.length === F));
    const tissueStride = hasTissue && tissue!.length === cmm.length ? cols : 1;
    const tissueColOff = hasTissue && tissue!.length === cmm.length ? col : 0;
    const rgb: [number, number, number] = [0, 0, 0];
    const powAlphaAt = (idx: number): number => {
      if (!cmmPow) return 1;
      const conf = colorPowerConfidence(cmmPow[idx] ?? 1, COLOR_THRESHOLD);
      return ST_POW_ALPHA_MIN + (1 - ST_POW_ALPHA_MIN) * conf;
    };
    const breakthroughAt = (idx: number): number => {
      if (!cmmPow) return 0;
      const pw = cmmPow[idx] ?? 0;
      return pw > 1 ? Math.min(1, pw - 1) : 0;
    };
    for (let y = 0; y < rows; y++) {
      const sf = ((y + 0.5) / rows) * F - 0.5;
      const s0 = Math.max(0, Math.min(F - 1, Math.floor(sf)));
      const s1 = Math.min(F - 1, s0 + 1);
      const f1 = Math.max(0, Math.min(1, sf - s0));
      const f0 = 1 - f1;
      const i0 = s0 * cols + col;
      const i1 = s1 * cols + col;
      const v0 = cmm[i0]!;
      const v1 = cmm[i1]!;
      if (v0 !== v0 && v1 !== v1) continue;

      let re = 0;
      let im = 0;
      let varAcc = 0;
      let powAcc = 0;
      let btAcc = 0;
      let wSum = 0;
      if (v0 === v0) {
        const ph = (sgn * v0 - baseline) * kPhi;
        re += f0 * Math.cos(ph);
        im += f0 * Math.sin(ph);
        varAcc += f0 * (cmmVar ? (cmmVar[i0] ?? 0) : 0);
        powAcc += f0 * powAlphaAt(i0);
        btAcc += f0 * breakthroughAt(i0);
        wSum += f0;
      }
      if (v1 === v1) {
        const ph = (sgn * v1 - baseline) * kPhi;
        re += f1 * Math.cos(ph);
        im += f1 * Math.sin(ph);
        varAcc += f1 * (cmmVar ? (cmmVar[i1] ?? 0) : 0);
        powAcc += f1 * powAlphaAt(i1);
        btAcc += f1 * breakthroughAt(i1);
        wSum += f1;
      }
      if (wSum <= COLOR_EDGE_W_LO) continue;

      // Match 2D overlayColorField & aliasVelocity's half-open [baseline - scale, baseline + scale)
      // interval when two wrapped gates interpolate to ±π, independent of floating-point sign noise.
      const wrap =
        re < 0 &&
        -re < (1 - COLOR_WRAP_EPS_RAD) * wSum &&
        Math.abs(im) <= -re * COLOR_WRAP_EPS_RAD;
      const v = wrap ? baseline - scale : baseline + invPiScale * Math.atan2(im, re);
      const vari = varAcc / wSum;
      const powAlpha = powAcc / wSum;
      const breakthrough = btAcc / wSum;
      colorMap(v, scale, vari, color.showVariance, rgb, baseline, color.palette);

      const edgeT = Math.min(
        1,
        Math.max(0, (wSum - COLOR_EDGE_W_LO) / (COLOR_EDGE_W_HI - COLOR_EDGE_W_LO)),
      );
      const edgeAlpha = edgeT * edgeT * (3 - 2 * edgeT);
      const o = (y * cols + col) * 4;
      const r0 = img[o] ?? 0;
      const g0 = img[o + 1] ?? 0;
      const b0 = img[o + 2] ?? 0;
      // Pre-tint interpolated grayscale so CMM TWP and dark-cavity chroma stay invariant across amber/sepia/blue tints.
      const lum = stripPreTintGray[y]!;
      // Clinical tissue write priority: preserves bright specular leaflet excursion lines through color plumes,
      // relaxed only when real clutter flash or extreme overgain carries breakthrough > 0.
      const tpU = Math.min(
        1,
        Math.max(0, (lum - COLOR_TISSUE_PRIO_LO) / (COLOR_TISSUE_PRIO_HI - COLOR_TISSUE_PRIO_LO)),
      );
      let bloodFraction = 1;
      let tissuePrio = 1 - tpU * tpU * (3 - 2 * tpU);
      const velU = Math.min(
        1,
        Math.max(
          0,
          (Math.abs(v) / scale - COLOR_VEL_ALPHA_LO) / (COLOR_VEL_ALPHA_HI - COLOR_VEL_ALPHA_LO),
        ),
      );
      const velAlphaRaw =
        COLOR_VEL_ALPHA_BASE + (1 - COLOR_VEL_ALPHA_BASE) * velU * velU * (3 - 2 * velU);
      const turbU = Math.min(1, Math.max(0, (vari - 0.18) / 0.27));
      const turbKeep = turbU * turbU * (3 - 2 * turbU);
      const occupied = hasTissue ? wSum * powAlpha : 1;
      const velAlpha = velAlphaRaw + (1 - velAlphaRaw) * turbKeep * occupied;
      let nearIsBlood = false;
      if (hasTissue) {
        const sNear = f1 < 0.5 ? s0 : s1;
        const iNear = sNear * cols + col;
        const tNear = tissue![sNear * tissueStride + tissueColOff]!;
        if (tNear === Tissue.Blood) {
          nearIsBlood = true;
          const t0 = tissue![s0 * tissueStride + tissueColOff]!;
          const t1 = tissue![s1 * tissueStride + tissueColOff]!;
          bloodFraction = (t0 === Tissue.Blood ? f0 : 0) + (t1 === Tissue.Blood ? f1 : 0);
          const support = Math.min(1, bloodFraction * 1.5) * powAlpha * velAlpha;
          tissuePrio += (1 - tissuePrio) * support;
        } else {
          // Only an independently detected clutter/overgain flash at this gate can break through non-blood walls.
          if (!cmmPow || !(cmmPow[iNear]! > 1) || !Number.isFinite(cmm[iNear])) continue;
          tissuePrio = 0;
        }
      }
      const effTwp = tissuePrio + (1 - tissuePrio) * breakthrough;
      const darkU = Math.min(
        1,
        Math.max(0, (lum - COLOR_DARK_LUM_LO) / (COLOR_DARK_LUM_HI - COLOR_DARK_LUM_LO)),
      );
      const darkT = 1 - darkU * darkU * (3 - 2 * darkU);
      // Mirror 2D Vivid Vel-Var broadband chroma boost at turbulent/wrapped mosaic returns.
      let effBlend = COLOR_BLEND + COLOR_DARK_CHROMA_BOOST * darkT;
      if (isVividVelVar) {
        effBlend += (1 - effBlend) * 0.5 * turbKeep * occupied;
      }
      let blend = effBlend * edgeAlpha * powAlpha * velAlpha * effTwp;
      if (nearIsBlood) {
        // Mirror 2D overlayColorField: preserve chroma over blood-side specular PSF halo and soften blood/wall cutoffs.
        const halo = smoothstep(COLOR_TISSUE_PRIO_HI, 185, lum);
        blend += (1 - blend) * 0.9 * halo * smoothstep(0.06, 0.56, blend);
        const bloodArea = bloodFraction * bloodFraction;
        blend *= wSum * (0.2 + 0.8 * bloodArea * bloodArea);
      }
      const inv = 1 - blend;
      img[o] = Math.round(rgb[0] * blend + r0 * inv);
      img[o + 1] = Math.round(rgb[1] * blend + g0 * inv);
      img[o + 2] = Math.round(rgb[2] * blend + b0 * inv);
    }
  }
}

/**
 * Postprocess spectral display tone curve: zeroes low-level background snow at or below `reject`,
 * remaps the surviving span cleanly to [0, 1], and applies a clinical dark-room S-curve that keeps
 * thermal floor quiet while sharpening dense modal ridges without altering the envelope buffer.
 */
export function applySpectralRejectCurve(v: number, reject: number): number {
  const x = Math.max(0, Math.min(1, v));
  const r = Math.max(0, Math.min(0.6, reject));
  if (x <= r) return 0;
  const u = (x - r) / (1 - r);
  const s = u * u * (3 - 2 * u);
  return 0.54 * u + 0.46 * s;
}

/** Precomputed vertical resampling table mapping display rows to adjacent spectral bins. */
export interface SpectralRowMap {
  rows: number;
  b0: Uint16Array;
  b1: Uint16Array;
  fy: Float64Array;
  fy0: Float64Array;
}

/** Build the vertical bin-interpolation map for a spectral strip of `rows` pixels height. */
export function buildSpectralRowMap(rows: number): SpectralRowMap {
  const b0 = new Uint16Array(rows);
  const b1 = new Uint16Array(rows);
  const fy = new Float64Array(rows);
  const fy0 = new Float64Array(rows);
  const maxBin = SPECTRAL_BINS - 1;
  for (let y = 0; y < rows; y++) {
    const bf = ((y + 0.5) / rows) * SPECTRAL_BINS - 0.5;
    const lo = Math.max(0, Math.min(maxBin, Math.floor(bf)));
    const hi = Math.min(maxBin, lo + 1);
    const f = Math.max(0, Math.min(1, bf - lo));
    b0[y] = lo;
    b1[y] = hi;
    fy[y] = f;
    fy0[y] = 1 - f;
  }
  return { rows, b0, b1, fy, fy0 };
}

const spectralLutCache = new Map<string, Uint8Array>();

function spectralRgbLut(tintMap?: ResolvedStripTint): Uint8Array {
  const key = tintMap ?? 'gray';
  let lut = spectralLutCache.get(key);
  if (lut) return lut;
  lut = new Uint8Array(256 * 3);
  const rgb: [number, number, number] = [0, 0, 0];
  const neutral = tintMap === 'neutral-gray';
  const customTint = tintMap && tintMap !== 'gray' && tintMap !== 'neutral-gray';
  for (let g = 0; g < 256; g++) {
    const o = g * 3;
    if (neutral) {
      lut[o] = g;
      lut[o + 1] = g;
      lut[o + 2] = g;
    } else if (customTint) {
      tintGrayByte(g, tintMap, rgb);
      lut[o] = rgb[0];
      lut[o + 1] = rgb[1];
      lut[o + 2] = rgb[2];
    } else {
      lut[o] = g;
      lut[o + 1] = Math.round(g * 0.93);
      lut[o + 2] = Math.round(g * 0.8);
    }
  }
  spectralLutCache.set(key, lut);
  return lut;
}

/** Hairline zero-velocity baseline alpha blend (lets valve clicks/crossings breathe through while preserving ≥3.5:1 dark-room contrast). */
export const SPECTRAL_BASELINE_ALPHA = 0.58;
const SPECTRAL_BASELINE_RGB: readonly [number, number, number] = [108, 192, 108];

function blendSpectralBaselinePixel(buf: Uint8ClampedArray, offset: number): void {
  const a = SPECTRAL_BASELINE_ALPHA;
  const inv = 1 - a;
  buf[offset] = Math.round(SPECTRAL_BASELINE_RGB[0] * a + buf[offset]! * inv);
  buf[offset + 1] = Math.round(SPECTRAL_BASELINE_RGB[1] * a + buf[offset + 1]! * inv);
  buf[offset + 2] = Math.round(SPECTRAL_BASELINE_RGB[2] * a + buf[offset + 2]! * inv);
  buf[offset + 3] = 255;
}

/**
 * Paint a single column of the cached spectral strip RGBA buffer (`cols × map.rows`) at the spectral gain `gainDb`.
 * Produces bit-exact pixels matching `renderSpectralStripRgba` when `cols === W`.
 */
export function paintSpectralStripColumn(
  col: number,
  img: Uint8ClampedArray,
  map: SpectralRowMap,
  stripDisplay: Float32Array,
  cols: number,
  reject: number,
  ybRel: number,
  tintMap?: ResolvedStripTint,
  gainDb = 0,
): void {
  const { rows, b0, b1, fy, fy0 } = map;
  const r = Math.max(0, Math.min(0.6, reject));
  const lut = spectralRgbLut(tintMap);
  const base = col * SPECTRAL_BINS;
  for (let y = 0; y < rows; y++) {
    const o = (y * cols + col) * 4;
    const v0 = spectralDisplayLevel(stripDisplay[base + b0[y]!] ?? 0, gainDb);
    const v1 = spectralDisplayLevel(stripDisplay[base + b1[y]!] ?? 0, gainDb);
    const v = applySpectralRejectCurve(v0 * fy0[y]! + v1 * fy[y]!, r);
    const l = Math.round(v * 255) * 3;
    img[o] = lut[l]!;
    img[o + 1] = lut[l + 1]!;
    img[o + 2] = lut[l + 2]!;
    img[o + 3] = 255;
    if (y === ybRel) blendSpectralBaselinePixel(img, o);
  }
}

/**
 * Rasterize the displayed spectral Doppler strip with gain, bilinear resampling, reject/S-curve, baseline, and tint map.
 * `rejectOverride` and `gainOverride` are the live console's (they post-process a frozen strip too).
 */
export function renderSpectralStripRgba(
  rgba: Uint8ClampedArray,
  W: number,
  H: number,
  y0: number,
  h: number,
  stripDisplay: Float32Array,
  cols: number,
  spectral: SpectralSettings,
  tintMap?: ResolvedStripTint,
  headCol?: number,
  rejectOverride?: number,
  gainOverride?: number,
): { vMin: number; vMax: number } {
  const { vMin, vMax } = spectralRange(spectral);
  const reject = Math.max(0, Math.min(0.6, rejectOverride ?? spectral.reject ?? 0));
  const gainDb = gainOverride ?? spectral.gainDb;
  const level = (i: number): number => spectralDisplayLevel(stripDisplay[i] ?? 0, gainDb);
  const lut = spectralRgbLut(tintMap);
  const seamCol = headCol !== undefined && cols > 1 ? ((headCol % cols) + cols) % cols : -1;
  const maxBin = SPECTRAL_BINS - 1;
  const maxCol = Math.max(0, cols - 1);

  for (let y = 0; y < h; y++) {
    const bf = ((y + 0.5) / h) * SPECTRAL_BINS - 0.5;
    const b0 = Math.max(0, Math.min(maxBin, Math.floor(bf)));
    const b1 = Math.min(maxBin, b0 + 1);
    const fy = Math.max(0, Math.min(1, bf - b0));
    const fy0 = 1 - fy;
    const rowOff = (y0 + y) * W;

    for (let x = 0; x < W; x++) {
      const cf = ((x + 0.5) / W) * cols - 0.5;
      let c0 = Math.max(0, Math.min(maxCol, Math.floor(cf)));
      let c1 = Math.min(maxCol, c0 + 1);
      let fx = Math.max(0, Math.min(1, cf - c0));
      // Do not blend across the sweep-head discontinuity between the newest column and stale data.
      if (seamCol >= 0 && c0 !== c1 && c1 === seamCol) {
        if (fx < 0.5) {
          c1 = c0;
          fx = 0;
        } else {
          c0 = c1;
          fx = 0;
        }
      }
      const fx0 = 1 - fx;
      const base0 = c0 * SPECTRAL_BINS;
      const base1 = c1 * SPECTRAL_BINS;
      const v0 = level(base0 + b0) * fx0 + level(base1 + b0) * fx;
      const v1 = level(base0 + b1) * fx0 + level(base1 + b1) * fx;
      const v = applySpectralRejectCurve(v0 * fy0 + v1 * fy, reject);
      const l = Math.round(v * 255) * 3;
      const o = (rowOff + x) * 4;
      rgba[o] = lut[l]!;
      rgba[o + 1] = lut[l + 1]!;
      rgba[o + 2] = lut[l + 2]!;
      rgba[o + 3] = 255;
    }
  }
  const yb = y0 + Math.round((vMax / (vMax - vMin)) * h);
  if (yb >= y0 && yb < Math.min(H, y0 + h)) {
    for (let x = 0; x < W; x++) {
      blendSpectralBaselinePixel(rgba, (yb * W + x) * 4);
    }
  }
  return { vMin, vMax };
}

/**
 * Smoothly feather dark contrast behind the right-edge strip velocity/depth tick column so PW, CW,
 * TDI, M-mode, and CMM rulers remain legible over bright pericardium or bright color bands without
 * cutting a hard vertical seam. Operates on the composite RGBA buffer only (never the ring buffer),
 * leaving calipers, sweep time, and cursor coordinates untouched.
 * Pass `y0` when shading a strip subregion inside a full-frame RGBA buffer, or omit (`y0 = 0`) for
 * a standalone strip RGBA buffer or subarray.
 */
export function shadeStripScale(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  scaleWidthPx: number,
  maxDarken = 0.72,
  y0 = 0,
): void {
  if (width <= 0 || height <= 0 || scaleWidthPx <= 0) return;
  const darken = Math.max(0, Math.min(1, maxDarken));
  if (darken <= 0) return;
  const bandWidth = Math.min(Math.floor(scaleWidthPx), Math.floor(width / 5));
  if (bandWidth <= 0) return;
  const startY = Math.max(0, Math.floor(y0));
  const maxRows = Math.floor(rgba.length / (width * 4)) - startY;
  const rows = Math.max(0, Math.min(height, maxRows));
  if (rows <= 0) return;
  const xStart = width - bandWidth;
  for (let i = 0; i < bandWidth; i++) {
    const t = Math.min(1, (2 * i) / bandWidth);
    const gain = 1 - darken * t * t * (3 - 2 * t);
    const x = xStart + i;
    for (let y = 0; y < rows; y++) {
      const o = ((startY + y) * width + x) * 4;
      rgba[o] = rgba[o]! * gain;
      rgba[o + 1] = rgba[o + 1]! * gain;
      rgba[o + 2] = rgba[o + 2]! * gain;
    }
  }
}

/**
 * Reserve contrast for the velocity ruler over dense CW spectra. Feather
 * into the existing 72 px ruler column, leaving the trace faintly visible
 * under the scale. Do this on the composite only, never in the ring buffer:
 * calipers, sweep time and the cursor keep their original x coordinates.
 */
export function shadeCwScale(
  rgba: Uint8ClampedArray,
  W: number,
  y0: number,
  h: number,
): void {
  shadeStripScale(rgba, W, h, 72, 0.92, y0);
}

/** Draw the vertical green sweep-head bar and clinical dark wipe gap ahead of it over the active strip region. */
export function drawSweepMarker(
  rgba: Uint8ClampedArray,
  W: number,
  y0: number,
  h: number,
  head: number,
  gap = Math.max(6, Math.round(0.025 * W)),
): void {
  if (W <= 0 || h <= 0) return;
  const x = Math.min(W - 1, Math.max(0, head));
  const wipeCols = Math.min(gap, Math.max(0, W - 2));
  for (let y = 0; y < h; y++) {
    const row = (y0 + y) * W;
    const o = (row + x) * 4;
    rgba[o] = 128;
    rgba[o + 1] = 214;
    rgba[o + 2] = 136;
    for (let k = 1; k <= wipeCols; k++) {
      const wx = (x + k) % W;
      const wo = (row + wx) * 4;
      rgba[wo] = 0;
      rgba[wo + 1] = 0;
      rgba[wo + 2] = 0;
    }
  }
}
