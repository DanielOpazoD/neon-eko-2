import { CALIBRATED_SPEC, type PolarFrameSpec } from '../types';
import {
  beamHalfWidthCm,
  SCATTER_FREQ,
  SCATTER_FREQ_RATIO,
  sliceHalfWidthCm,
} from './acoustics';

export { sliceHalfWidthCm };

/**
 * Point spread function and envelope detection (acoustic image formation, decision 52).
 *
 * The scene samplers (CPU tracer and WebGL2 port) produce, per polar sample, a complex signal: tissue
 * backscatter σ times a complex scatterer phasor anchored in tissue coordinates (incoherent), plus the
 * coherent specular amplitude, all multiplied by the two-way transmission. The system response is a
 * separable PSF applied to that complex signal — the axial pulse envelope along samples and the two-way
 * lateral beam profile across lines, whose width follows depth, transmit focus, frequency and harmonic
 * imaging — followed by envelope detection. Speckle statistics (Rayleigh) and its anisotropic cell that
 * grows with depth emerge here instead of being painted with noise.
 *
 * Each Gaussian weight integrates the pulse over a finite range or azimuth cell. The kernels have unit
 * energy (Σw² = 1) for diffuse scattering. Before mixing, the coherent echo of a thin membrane is calibrated
 * to unit mean axial peak and still gains with its lateral extent. Both renderers read the same Float32 table.
 */
export const MAX_AXIAL_RADIUS = 4;
/** Radius cap (lines) of the Gaussian main lobe, as before the side lobes (decision 155). */
export const MAIN_LOBE_MAX_RADIUS = 8;
/** Radius cap (lines) of the whole lateral kernel: main lobe and side lobes (decision 155). */
export const MAX_LATERAL_RADIUS = 32;
export const LATERAL_TAPS = 2 * MAX_LATERAL_RADIUS + 1;
/** The PSF and noise passes loop over ±radius taps centred on column MAX_LATERAL_RADIUS of the kernel table. */
export function psfDefinesGlsl(): string {
  return [
    `#define PSF_AXIAL_RADIUS ${MAX_AXIAL_RADIUS}`,
    `#define PSF_LATERAL_RADIUS ${MAX_LATERAL_RADIUS}`,
  ].join('\n');
}
/** Mean envelope of a unit-power circular complex Gaussian is √π/2: scaling by its inverse keeps mean(envelope) ≈ σ. */
export const ENVELOPE_NORM = 2 / Math.sqrt(Math.PI);
import { APERTURE_MM } from '@/simulator/probe/transducer';
export { APERTURE_MM };
const FWHM_TO_SIGMA = 1 / (2 * Math.sqrt(2 * Math.log(2)));

/**
 * Scale of the resolution cell against the diffraction formulas below. Decision 145 lengthened the pulse 1.35× to give
 * the myocardium the speckle cell of CAMUS Good taken along the image's axes (2.1 × 1.7 mm). Decision 317 fitted it to
 * the texture's autocorrelation along the beam instead, which is what the pulse sets: in the myocardium of 57 CAMUS Good
 * four-chamber end-diastolic frames it falls to 0.71, 0.30 and 0.11 at 0.5, 1 and 1.5 mm, and 0.95 gives 0.72, 0.33 and
 * 0.13 (1.35 gave 0.78, 0.41 and 0.15). The vertical cell of a wall seen 20-30° off its beam also holds lateral
 * correlation.
 */
export const PSF_AXIAL_SCALE = 0.95;
export const PSF_LATERAL_SCALE = 1;

/** Pulse-envelope stretch under wideband cardiac Tissue Harmonic Imaging (shared with `colePsf.ts`). */
export const HARMONIC_AXIAL_STRETCH = 1.04;

/** Axial resolution (FWHM of the pulse envelope, mm): about two cycles; wideband cardiac THI preserves crisp axial grain. */
export function axialFwhmMm(frequencyMHz: number, harmonics: boolean): number {
  return 0.77 * (2.5 / frequencyMHz) * (harmonics ? HARMONIC_AXIAL_STRETCH : 1) * PSF_AXIAL_SCALE;
}

/**
 * Two-way lateral FWHM (mm) at depth r: dynamic receive focusing limited to F-number ≥ 1, times a fixed
 * transmit focus modelled as a Gaussian beam (waist at the focus, Rayleigh range from the waist). Harmonic
 * imaging narrows the beam; the case artifact "beam width" widens it away from the focus.
 */
export function lateralFwhmMm(
  rCm: number,
  focusCm: number,
  frequencyMHz: number,
  harmonics: boolean,
  beamWidthBoost = 0,
): number {
  const lambda = 1.54 / frequencyMHz;
  const rMm = Math.max(1, rCm * 10);
  const fMm = Math.max(10, focusCm * 10);
  const rx = 1.02 * lambda * Math.max(rMm / APERTURE_MM, 1);
  const w0 = 1.02 * lambda * (fMm / APERTURE_MM);
  const zR = (Math.PI * (w0 / 1.177) ** 2) / lambda;
  const tx = w0 * Math.sqrt(1 + ((rMm - fMm) / zR) ** 2);
  const twoWay = 1 / Math.sqrt(1 / (tx * tx) + 1 / (rx * rx));
  return (
    twoWay *
    (harmonics ? 0.8 : 1) *
    PSF_LATERAL_SCALE *
    (1 + 1.6 * beamWidthBoost * Math.min(1, Math.abs(rCm - focusCm) / 6))
  );
}

/** Peak pressure of the effective apodized side lobe relative to the main lobe. */
export const SIDE_LOBE_DB = -35;
/**
 * The case and laboratory artifact «side lobes» (0–1) raises the lobes by up to this many dB: at 1 the first lobe sits
 * 15 dB under the main lobe, the leak the console patch drew until decision 155 (18 % of a strong reflector's amplitude
 * into ±3 lines), now on the GPU as well because both renderers read the same kernel table.
 */
export const SIDE_LOBE_ARTIFACT_DB = 20;

/** Level (dB under the main-lobe peak) of the first side lobe for the case artifact `sideLobe` (0–1). */
export function sideLobeLevelDb(sideLobe = 0): number {
  return SIDE_LOBE_DB + SIDE_LOBE_ARTIFACT_DB * Math.min(1, Math.max(0, sideLobe));
}

/**
 * Chest-wall phase aberration strength from acoustic window quality (0..1), mitigated by Tissue
 * Harmonic Imaging (THI generates the 2nd harmonic distal to the anterior chest wall).
 */
export function chestWallAberration(windowAttenuation = 0, harmonics = false): number {
  const wa = Math.min(1, Math.max(0, windowAttenuation));
  return wa * (harmonics ? 0.45 : 1);
}

/**
 * Effective off-focus lateral beam-width boost combining explicit lab/case artifact and
 * chest-wall phase aberration (zero change on excellent acoustic windows).
 */
export function effectiveBeamWidthBoost(
  beamWidthArtifact = 0,
  windowAttenuation = 0,
  harmonics = false,
): number {
  return Math.min(
    1.2,
    Math.max(0, beamWidthArtifact) + 0.24 * chestWallAberration(windowAttenuation, harmonics),
  );
}

/**
 * Effective first side-lobe level (dB) combining explicit artifact and chest-wall phase aberration
 * (+5.5 dB worst-case fundamental, +2.5 dB THI; zero change when windowAttenuation === 0).
 */
export function effectiveSideLobeDb(
  sideLobeArtifact = 0,
  windowAttenuation = 0,
  harmonics = false,
): number {
  return sideLobeLevelDb(sideLobeArtifact) + 5.5 * chestWallAberration(windowAttenuation, harmonics);
}

/** Angular scale (rad) for the off-axis response: λ/D of the aperture, narrowed by harmonic imaging like the main lobe. */
export function sideLobePeriodRad(frequencyMHz: number, harmonics: boolean): number {
  return (1.54 / frequencyMHz / APERTURE_MM) * (harmonics ? 0.8 : 1);
}

export interface PsfKernels {
  key: string;
  axialRadius: number;
  /** Axial weights for offsets −R..R. */
  axial: Float32Array;
  /** Per sample index: radius (lines) of its lateral kernel. */
  lateralRadius: Uint8Array;
  /** Per sample index: LATERAL_TAPS weights centred on MAX_LATERAL_RADIUS (zeros beyond its radius). */
  lateral: Float32Array;
  /**
   * Per sample index: incoherent speckle amplitude scale relative to `CALIBRATED_SPEC` (HIGH d=16, z=1, medDens),
   * preventing coherent scatterer-phasor summation drift when `dr` or `r·dθ` falls below the scatterer cell.
   */
  speckleScale: Float32Array;
  /** Inverse mean peak of an axially unresolved interface. Noise and measured kernels keep unity. */
  coherentPeakScale?: number;
}

/**
 * Φ(z) − ½, z ≥ 0. Integrating the normal density gives
 * φ(z) (z + z³/3 + z⁵/15 + …). All terms are positive and the omitted tail at 8σ is < 7e−16.
 * Evaluate once per shared cell boundary when building the CPU/WebGL2 kernel texture, never per pixel.
 */
function normalHalfMass(z: number): number {
  if (z >= 8) return 0.5;
  let term = z, sum = z;
  for (let n = 3; term > sum * 1e-14; n += 2) {
    term *= (z * z) / n;
    sum += term;
  }
  return (sum * Math.exp(-0.5 * z * z)) / Math.sqrt(2 * Math.PI);
}

/** Unit-energy cell integrals Φ((j+½)/σ) − Φ((j−½)/σ), with σ in cells. */
function gaussianTaps(sigma: number, maxRadius: number, out: Float32Array, centre: number): number {
  const s = Math.max(Number.EPSILON, sigma);
  const R = Math.min(maxRadius, Math.max(1, Math.ceil(3 * s)));
  let left = normalHalfMass(0.5 / s);
  out[centre] = 2 * left;
  let e = out[centre]! ** 2;
  for (let j = 1; j <= R; j++) {
    const right = normalHalfMass((j + 0.5) / s);
    const w = Math.max(0, right - left);
    out[centre - j] = out[centre + j] = w;
    e += 2 * w * w;
    left = right;
  }
  const k = 1 / Math.sqrt(e);
  for (let j = -R; j <= R; j++) out[centre + j] = (out[centre + j] ?? 0) * k;
  return R;
}

/**
 * Cache key of a kernel table. `sideLobeDb` is the level of the first side lobe, or null for a response without side
 * lobes (the receiver noise's, `buildNoiseKernels`).
 */
export function psfKey(
  spec: PolarFrameSpec,
  frequencyMHz: number,
  harmonics: boolean,
  beamWidthBoost: number,
  sideLobeDb: number | null = SIDE_LOBE_DB,
): string {
  return `${spec.lines}x${spec.samples}|e${spec.elevationSamples}|${spec.depthCm}|${spec.sectorRad.toFixed(5)}|${spec.focusCm}|${frequencyMHz}|${harmonics ? 1 : 0}|${beamWidthBoost.toFixed(3)}|${sideLobeDb === null ? 'none' : sideLobeDb.toFixed(2)}`;
}

/**
 * Wideband effective off-axis response. In azimuth, finite bandwidth and phase
 * errors wash out the repeated narrowband zeros. Approximate the signed skirt
 * by a single shoulder and a broader, weaker return. Its scale follows λ/D
 * with a smooth defocus-dependent spread. A polar row maps to an arc on scan
 * conversion. No random realization is drawn per frame.
 *
 * Integrate the derivative of a tapered x² exp(-x/s) over each angular cell.
 * The boundary values at both ends vanish, so the added taps sum to zero even
 * with a truncated aperture. A uniform coherent wall keeps its DC response
 * before unit-energy normalization. Both backends upload this same table.
 */
export function addSideLobes(
  out: Float32Array,
  centre: number,
  mainRadius: number,
  diffractionLines: number,
  peak: number,
  defocusCm: number,
): number {
  const span = Math.min(MAX_LATERAL_RADIUS - mainRadius, 4 * diffractionLines);
  const count = Math.ceil(span);
  if (count < 2) return mainRadius;
  const spread = 0.6 + 0.16 * defocusCm ** 2 / (9 + defocusCm ** 2);
  let prev = 0, maxTap = 0;
  for (let j = 1; j <= count; j++) {
    const x = j / diffractionLines;
    const taper = Math.max(0, 1 - (j / span) ** 2);
    const next = x * x * Math.exp(-x / spread) * taper * taper;
    const tap = next - prev;
    maxTap = Math.max(maxTap, Math.abs(tap));
    // Keep the original symmetric profile on the opposite side until scaling.
    out[centre + mainRadius + j] = tap;
    prev = next;
  }
  if (!(maxTap > 0)) return mainRadius;
  const scale = peak / maxTap;
  for (let j = mainRadius + 1; j <= mainRadius + count; j++) {
    const w = out[centre - j]! + scale * out[centre + j]!;
    out[centre + j] = out[centre - j] = w;
  }
  return mainRadius + count;
}

const PSF_KERNELS_CACHE = new Map<string, PsfKernels>();
const PSF_KERNELS_CACHE_MAX = 32;

export function buildPsfKernels(
  spec: PolarFrameSpec,
  frequencyMHz: number,
  harmonics: boolean,
  beamWidthBoost = 0,
  sideLobeDb: number | null = SIDE_LOBE_DB,
  computeSpeckleScale = true,
): PsfKernels {
  const key = psfKey(spec, frequencyMHz, harmonics, beamWidthBoost, sideLobeDb);
  const cacheKey = `${key}|s${computeSpeckleScale ? 1 : 0}`;
  const cached = PSF_KERNELS_CACHE.get(cacheKey);
  if (cached) {
    PSF_KERNELS_CACHE.delete(cacheKey);
    PSF_KERNELS_CACHE.set(cacheKey, cached);
    return cached;
  }
  const dr = spec.depthCm / spec.samples;
  const dTheta = spec.sectorRad / spec.lines;
  const axial = new Float32Array(2 * MAX_AXIAL_RADIUS + 1);
  const axialSigma = (axialFwhmMm(frequencyMHz, harmonics) / 10 / dr) * FWHM_TO_SIGMA;
  const axialRadius = gaussianTaps(axialSigma, MAX_AXIAL_RADIUS, axial, MAX_AXIAL_RADIUS);
  const lateral = new Float32Array(spec.samples * LATERAL_TAPS);
  const lateralRadius = new Uint8Array(spec.samples);
  const lobePeriod = sideLobePeriodRad(frequencyMHz, harmonics) / dTheta;
  const lobeRatio = sideLobeDb === null ? 0 : Math.pow(10, sideLobeDb / 20);
  for (let si = 0; si < spec.samples; si++) {
    const r = (si + 0.5) * dr;
    const sigmaLines =
      (lateralFwhmMm(r, spec.focusCm, frequencyMHz, harmonics, beamWidthBoost) /
        10 /
        (r * dTheta)) *
      FWHM_TO_SIGMA;
    const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
    const mainRadius = gaussianTaps(sigmaLines, MAIN_LOBE_MAX_RADIUS, lateral, centre);
    if (sideLobeDb === null) {
      lateralRadius[si] = mainRadius;
      continue;
    }
    const R = addSideLobes(lateral, centre, mainRadius, lobePeriod, lateral[centre]! * lobeRatio, r - spec.focusCm);
    // back to unit energy: the lobes hold a fraction of a per cent of it, so the main lobe keeps its level
    let e = 0;
    for (let j = -R; j <= R; j++) e += lateral[centre + j]! ** 2;
    const k = 1 / Math.sqrt(e);
    for (let j = -R; j <= R; j++) lateral[centre + j] = lateral[centre + j]! * k;
    lateralRadius[si] = R;
  }
  // shift the axial taps so index 0 is offset −R (compact)
  const compact = axial.slice(MAX_AXIAL_RADIUS - axialRadius, MAX_AXIAL_RADIUS + axialRadius + 1);
  // Per-depth incoherent speckle amplitude scale relative to the calibrated HIGH grid (d=16, z=1, medDens),
  // compensating coherent summation of neighbouring value-noise phasors when dr or r·dθ < 2/SCATTER_FREQ.
  const speckleScale = new Float32Array(spec.samples);
  const refDr = CALIBRATED_SPEC.depthCm / CALIBRATED_SPEC.samples;
  const refDTheta = CALIBRATED_SPEC.sectorRad / CALIBRATED_SPEC.lines;
  if (
    !computeSpeckleScale ||
    spec.lines <= 1 ||
    (Math.abs(dr - refDr) <= 1e-9 && Math.abs(dTheta - refDTheta) <= 1e-9)
  ) {
    speckleScale.fill(1);
  } else {
    const refAxialBuf = new Float32Array(2 * MAX_AXIAL_RADIUS + 1);
    const refAxialSigma = (axialFwhmMm(frequencyMHz, harmonics) / 10 / refDr) * FWHM_TO_SIGMA;
    const refAxialRadius = gaussianTaps(
      refAxialSigma,
      MAX_AXIAL_RADIUS,
      refAxialBuf,
      MAX_AXIAL_RADIUS,
    );
    const refAxial = refAxialBuf.subarray(
      MAX_AXIAL_RADIUS - refAxialRadius,
      MAX_AXIAL_RADIUS + refAxialRadius + 1,
    );
    const pAxRef = filteredScattererPower(refAxial, refDr);
    const pAx = filteredScattererPower(compact, dr);
    const refLatBuf = new Float32Array(LATERAL_TAPS);
    const refLobePeriod = sideLobePeriodRad(frequencyMHz, harmonics) / refDTheta;
    for (let si = 0; si < spec.samples; si++) {
      const r = (si + 0.5) * dr;
      const R = lateralRadius[si]!;
      const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
      const pLat = filteredScattererPower(
        lateral.subarray(centre - R, centre + R + 1),
        r * dTheta,
      );
      refLatBuf.fill(0);
      const refSigmaLines =
        (lateralFwhmMm(r, spec.focusCm, frequencyMHz, harmonics, beamWidthBoost) /
          10 /
          (r * refDTheta)) *
        FWHM_TO_SIGMA;
      let refR = gaussianTaps(refSigmaLines, MAIN_LOBE_MAX_RADIUS, refLatBuf, MAX_LATERAL_RADIUS);
      if (sideLobeDb !== null) {
        refR = addSideLobes(refLatBuf, MAX_LATERAL_RADIUS, refR, refLobePeriod, refLatBuf[MAX_LATERAL_RADIUS]! * lobeRatio, r - spec.focusCm);
        let e = 0;
        for (let j = -refR; j <= refR; j++) e += refLatBuf[MAX_LATERAL_RADIUS + j]! ** 2;
        const inv = 1 / Math.sqrt(e);
        for (let j = -refR; j <= refR; j++)
          refLatBuf[MAX_LATERAL_RADIUS + j] = refLatBuf[MAX_LATERAL_RADIUS + j]! * inv;
      }
      const pLatRef = filteredScattererPower(
        refLatBuf.subarray(MAX_LATERAL_RADIUS - refR, MAX_LATERAL_RADIUS + refR + 1),
        r * refDTheta,
      );
      const rawScale = Math.sqrt((pAxRef * pLatRef) / (pAx * pLat));
      // Keep LOW/MEDIUM default grids (elevationSamples < 3) at their calibrated baseline (<= 1.0)
      // while attenuating oversampling drift across all tiers and normalizing HIGH bidirectionally.
      speckleScale[si] = spec.elevationSamples >= 3 ? rawScale : Math.min(1, rawScale);
    }
  }
  // The SDF tent deposits 1−u and u at adjacent samples. At a uniformly random offset the
  // distance to the nearer sample is uniform in [0, ½]. Its expected peak is ¾ w₀ + ¼ w₁.
  // Correct that scalar before adding the diffuse phasor. No gain on extended walls or tails.
  const meanPeak = 0.75 * compact[axialRadius]! + 0.25 * compact[axialRadius + 1]!;
  const result: PsfKernels = {
    key,
    axialRadius,
    axial: compact,
    coherentPeakScale: Math.fround(1 / meanPeak),
    lateralRadius,
    lateral,
    speckleScale,
  };
  if (PSF_KERNELS_CACHE.size >= PSF_KERNELS_CACHE_MAX) {
    const oldest = PSF_KERNELS_CACHE.keys().next().value;
    if (oldest !== undefined) PSF_KERNELS_CACHE.delete(oldest);
  }
  PSF_KERNELS_CACHE.set(cacheKey, result);
  return result;
}

/** Axial filter of one line of complex samples (clamped at the ends) into tmp arrays. */
function axialPass(
  re: Float32Array,
  im: Float32Array,
  base: number,
  samples: number,
  k: PsfKernels,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
): void {
  const R = k.axialRadius;
  const w = k.axial;
  const last = samples - 1;
  for (let si = 0; si < samples; si++) {
    let sr = 0,
      sm = 0;
    for (let j = -R; j <= R; j++) {
      const q = si + j;
      const idx = base + (q < 0 ? 0 : q > last ? last : q);
      const wj = w[j + R]!;
      sr += wj * re[idx]!;
      sm += wj * im[idx]!;
    }
    tmpRe[base + si] = sr;
    tmpIm[base + si] = sm;
  }
}

/** cos θ of each polar scanline (stored in float32, matching the GPU's line trig table). */
export function sectorLineCos(lines: number, sectorRad: number, out?: Float32Array): Float32Array {
  const arr = out && out.length === lines ? out : new Float32Array(lines);
  for (let li = 0; li < lines; li++) {
    arr[li] = Math.cos(-sectorRad / 2 + (sectorRad * (li + 0.5)) / lines);
  }
  return arr;
}

/** Separable PSF on a full frame of complex samples followed by envelope detection into `outAmp`. */
export function formEnvelope(
  re: Float32Array,
  im: Float32Array,
  lines: number,
  samples: number,
  k: PsfKernels,
  outAmp: Float32Array,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
  lineCos?: Float32Array,
): void {
  for (let li = 0; li < lines; li++) axialPass(re, im, li * samples, samples, k, tmpRe, tmpIm);
  const lastLine = lines - 1;
  for (let si = 0; si < samples; si++) {
    const R = k.lateralRadius[si]!;
    const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
    const w0 = k.lateral[centre]!;
    for (let li = 0; li < lines; li++) {
      const at = li * samples + si;
      if (lineCos) {
        // the steered aperture is foreshortened by cos θ, widening the lateral beam by 1/cos θ; renormalising by the
        // discrete tap energy keeps unit energy (Σw² = 1) at every depth and tier, matching pass D (glslPasses.ts)
        const c = lineCos[li]!;
        const R2 = Math.min(MAX_LATERAL_RADIUS, Math.trunc((R + 1) / c));
        let sr = w0 * tmpRe[at]!,
          sm = w0 * tmpIm[at]!,
          e = w0 * w0;
        for (let j = 1; j <= R2; j++) {
          const x = j * c;
          const i0 = Math.floor(x);
          const f = x - i0;
          const wa = i0 <= R ? k.lateral[centre + i0]! : 0;
          const wb = i0 + 1 <= R ? k.lateral[centre + i0 + 1]! : 0;
          const wj = wa + (wb - wa) * f;
          e += 2 * wj * wj;
          const lo = (li - j < 0 ? 0 : li - j) * samples + si,
            hi = (li + j > lastLine ? lastLine : li + j) * samples + si;
          sr += wj * (tmpRe[lo]! + tmpRe[hi]!);
          sm += wj * (tmpIm[lo]! + tmpIm[hi]!);
        }
        const inv = e > 1e-12 ? 1 / Math.sqrt(e) : 1;
        outAmp[at] = Math.sqrt(sr * sr + sm * sm) * inv * ENVELOPE_NORM;
        continue;
      }
      let sr = w0 * tmpRe[at]!,
        sm = w0 * tmpIm[at]!;
      // the taps are symmetric: one product per pair of lines at ±j (the side lobes made the kernel up to 65 taps wide)
      for (let j = 1; j <= R; j++) {
        const lo = (li - j < 0 ? 0 : li - j) * samples + si,
          hi = (li + j > lastLine ? lastLine : li + j) * samples + si;
        const wj = k.lateral[centre + j]!;
        sr += wj * (tmpRe[lo]! + tmpRe[hi]!);
        sm += wj * (tmpIm[lo]! + tmpIm[hi]!);
      }
      outAmp[at] = Math.sqrt(sr * sr + sm * sm) * ENVELOPE_NORM;
    }
  }
}

/** Axial radius cap of an M-mode line kernel: the line is sampled several times finer than a frame (decision 84). */
export const MAX_LINE_AXIAL_RADIUS = 16;

/**
 * Normalised autocorrelation of value noise with smoothstep interpolation at a lag of `u` lattice cells, averaged over
 * the position inside the cell: ∫φ(t)φ(t+u)dt / ∫φ²(t)dt with φ(t) = 1 − 3t² + 2|t|³ on |t| ≤ 1 (zero from two cells).
 * Closed-form piecewise degree-7 polynomial (exact integral divided by ∫φ² = 26/35).
 */
export function valueNoiseCorrelation(u: number): number {
  const a = Math.abs(u);
  if (a >= 2) return 0;
  if (a >= 1) {
    const t = 2 - a;
    const t2 = t * t;
    return (t2 * t2 * t * (21 - 14 * t + 2 * t2)) / 52;
  }
  const a2 = a * a;
  const a4 = a2 * a2;
  return (52 - 84 * a2 + a4 * (70 - 21 * a - 14 * a2 + 6 * a * a2)) / 52;
}

/**
 * Lattice cells crossed per scatterer cell along an M-mode line, per lattice axis (decision 84). The across-beam lattice
 * coordinates are nearly constant along a line, and value noise is not stationary inside a cell (its variance halves
 * between lattice points), so a line at a fixed across-beam position would carry a constant gain of up to ±3 dB. Sweeping
 * them along the beam by irrational fractions of the along-beam coordinate averages that out within the pulse.
 */
export const LINE_LATTICE_PATH: readonly [number, number, number] = [1, 0.618034, 0.381966];

/**
 * Mean power of the axially filtered scatterer phasor when its two lattices (SCATTER_FREQ and ×SCATTER_FREQ_RATIO) are
 * sampled every `dr` cm along a path crossing `path` cells per axis per scatterer cell: Σᵢ Σⱼ wᵢ wⱼ ρ((i−j)·dr), with the
 * lattice correlation the product over the axes. It is 1 when the samples are independent (a frame: 0.71 mm against a
 * 0.4 mm cell) and grows when they are finer than the cell, because neighbouring phasors then add coherently (+4.25 dB at
 * 0.18 mm along one axis). A Monte Carlo over the lattice agreed with the axis-aligned value within 0.05 dB for every
 * oblique material direction tried, so a frame line needs no direction.
 */
export function filteredScattererPower(
  axial: Float32Array,
  drCm: number,
  path: readonly number[] = [1, 0, 0],
): number {
  const n = axial.length;
  const corr = (cells: number): number => {
    let c = 1;
    for (const a of path) c *= a === 0 ? 1 : valueNoiseCorrelation(cells * a);
    return c;
  };
  let p = 0;
  for (let lag = -(n - 1); lag <= n - 1; lag++) {
    const tau = Math.abs(lag) * drCm;
    const rho = 0.5 * (corr(tau * SCATTER_FREQ) + corr(tau * SCATTER_FREQ * SCATTER_FREQ_RATIO));
    if (rho === 0) continue;
    let s = 0;
    for (let i = Math.max(0, -lag); i < n && i + lag < n; i++) s += axial[i]! * axial[i + lag]!;
    p += rho * s;
  }
  return p;
}

/**
 * Kernels of one M-mode line (decision 84). The line is the same beam as a frame line, sampled finer than the frame so
 * the scatterer field is resolved and an echo can move by less than a frame sample; its levels stay those of a frame line
 * without the lateral pass:
 *  - incoherent contributions are scaled by √(P_frame / P_line), the ratio of the filtered scatterer powers
 *    (`filteredScattererPower`), so the mean speckle level does not depend on the sampling: `incoherent` for the tissue
 *    phasor, which follows `LINE_LATTICE_PATH`, and `incoherentAxial` for clutter and lung reverberation, whose lattices
 *    run along one axis with depth (3.76 against 3.00 dB of gain at 0.2 mm);
 *  - a coherent echo keeps the peak it has on a frame line: deposited on the two samples an interface window covers
 *    (w₀ + w₁ of each kernel), on one sample (pleural line, w₀) or spread over many (ring-down, Σw).
 * `lateralCells` and `elevationCells` are the lattice frequencies (cells/cm) of a phasor whose cell across the beam is
 * the beam width, so tissue sliding across the beam decorrelates over a beam width and not over a scatterer cell.
 */
export interface LineKernels extends PsfKernels {
  samples: number;
  /** Retain the 2D weights for the energy of repeated receive taps at a sector edge. */
  reference: PsfKernels;
  /** Radial sample spacing (cm) of the reference 2D frame. */
  frameDr: number;
  incoherent: number;
  incoherentAxial: number;
  /** Per M-mode sample: incoherent speckle scale matching 2D calibrated axial × lateral scatterer power. */
  incoherentAt: Float32Array;
  /** Per M-mode sample: 2D lateral coherent PSF gain Σ w_lat(r) for coherent echoes (specular, grain, ringDown, pleura). */
  lateralCoherent: Float32Array;
  /** Per M-mode sample: 2D frame speckleScale interpolated to M-mode depth (applied only to parenchymal grainScale). */
  speckleScaleAt: Float32Array;
  specular: number;
  single: number;
  smooth: number;
  lateralCells: Float32Array;
  elevationCells: Float32Array;
}

export function lineKernelKey(
  frame: PolarFrameSpec,
  samples: number,
  frequencyMHz: number,
  harmonics: boolean,
  beamWidthBoost: number,
): string {
  return `line${samples}|${psfKey(frame, frequencyMHz, harmonics, beamWidthBoost)}`;
}

const LINE_KERNELS_CACHE = new Map<string, LineKernels>();
const LINE_KERNELS_CACHE_MAX = 24;

export function buildLineKernels(
  frame: PolarFrameSpec,
  samples: number,
  frequencyMHz: number,
  harmonics: boolean,
  beamWidthBoost = 0,
): LineKernels {
  const key = lineKernelKey(frame, samples, frequencyMHz, harmonics, beamWidthBoost);
  const cached = LINE_KERNELS_CACHE.get(key);
  if (cached) {
    LINE_KERNELS_CACHE.delete(key);
    LINE_KERNELS_CACHE.set(key, cached);
    return cached;
  }
  const ref = buildPsfKernels(frame, frequencyMHz, harmonics, beamWidthBoost);
  const drFrame = frame.depthCm / frame.samples;
  const dThetaFrame = frame.sectorRad / frame.lines;
  const dr = frame.depthCm / samples;
  const taps = new Float32Array(2 * MAX_LINE_AXIAL_RADIUS + 1);
  const sigma = (axialFwhmMm(frequencyMHz, harmonics) / 10 / dr) * FWHM_TO_SIGMA;
  const axialRadius = gaussianTaps(sigma, MAX_LINE_AXIAL_RADIUS, taps, MAX_LINE_AXIAL_RADIUS);
  const axial = taps.slice(
    MAX_LINE_AXIAL_RADIUS - axialRadius,
    MAX_LINE_AXIAL_RADIUS + axialRadius + 1,
  );
  const peak = (k: Float32Array, R: number, width: number): number => {
    let s = 0;
    for (let j = 0; j < width && R + j < k.length; j++) s += k[R + j]!;
    return s;
  };
  const sum = (k: Float32Array): number => k.reduce((a, b) => a + b, 0);
  const pAxFrame = filteredScattererPower(ref.axial, drFrame);
  const pLinePath = filteredScattererPower(axial, dr, LINE_LATTICE_PATH);
  const pLineAxial = filteredScattererPower(axial, dr);
  // Precompute per-frame-sample lateral coherent sum Σ w_lat(r) and calibrated 2D speckle power (P_ax·P_lat·speckleScale²)
  const refLatSum = new Float32Array(frame.samples);
  const refSpecPower = new Float32Array(frame.samples);
  for (let k = 0; k < frame.samples; k++) {
    const r = (k + 0.5) * drFrame;
    const R = ref.lateralRadius[k]!;
    const centre = k * LATERAL_TAPS + MAX_LATERAL_RADIUS;
    let sLat = 0;
    for (let j = -R; j <= R; j++) sLat += ref.lateral[centre + j]!;
    refLatSum[k] = sLat;
    const pLat = filteredScattererPower(
      ref.lateral.subarray(centre - R, centre + R + 1),
      r * dThetaFrame,
    );
    const sc = ref.speckleScale[k]!;
    refSpecPower[k] = pAxFrame * pLat * sc * sc;
  }
  const lateralCells = new Float32Array(samples);
  const elevationCells = new Float32Array(samples);
  const lateralCoherent = new Float32Array(samples);
  const speckleScaleAt = new Float32Array(samples);
  const incoherentAt = new Float32Array(samples);
  const focusFwhm = lateralFwhmMm(
    frame.focusCm,
    frame.focusCm,
    frequencyMHz,
    harmonics,
    beamWidthBoost,
  );
  for (let si = 0; si < samples; si++) {
    const r = (si + 0.5) * dr;
    const fwhm = lateralFwhmMm(r, frame.focusCm, frequencyMHz, harmonics, beamWidthBoost);
    // Near-field phased-array beam floor: prevents lateralCells from blowing up to 18-20 cells/cm
    // at r = 1-2 cm, eliminating RV anterior wall systolic speckle flicker on M-mode strips.
    const effFwhm = Math.max(fwhm, focusFwhm, 0.35 * beamHalfWidthCm(r, frame.focusCm) * 20);
    lateralCells[si] = 10 / effFwhm;
    elevationCells[si] = 1 / (2 * sliceHalfWidthCm(r));
    const pos = r / drFrame - 0.5;
    const i0 = Math.max(0, Math.min(frame.samples - 1, Math.floor(pos)));
    const i1 = Math.min(frame.samples - 1, i0 + 1);
    const t = Math.max(0, Math.min(1, pos - i0));
    lateralCoherent[si] = refLatSum[i0]! + (refLatSum[i1]! - refLatSum[i0]!) * t;
    speckleScaleAt[si] =
      ref.speckleScale[i0]! + (ref.speckleScale[i1]! - ref.speckleScale[i0]!) * t;
    const p2d = refSpecPower[i0]! + (refSpecPower[i1]! - refSpecPower[i0]!) * t;
    incoherentAt[si] = Math.sqrt(p2d / pLinePath);
  }
  const result: LineKernels = {
    key,
    samples,
    reference: ref,
    frameDr: drFrame,
    axialRadius,
    axial,
    lateralRadius: new Uint8Array(0),
    lateral: new Float32Array(0),
    speckleScale: new Float32Array(0),
    incoherent: Math.sqrt(pAxFrame / pLinePath),
    incoherentAxial: Math.sqrt(pAxFrame / pLineAxial),
    incoherentAt,
    lateralCoherent,
    speckleScaleAt,
    specular: peak(ref.axial, ref.axialRadius, 2) / peak(axial, axialRadius, 2),
    single: peak(ref.axial, ref.axialRadius, 1) / peak(axial, axialRadius, 1),
    smooth: sum(ref.axial) / sum(axial),
    lateralCells,
    elevationCells,
  };
  if (LINE_KERNELS_CACHE.size >= LINE_KERNELS_CACHE_MAX) {
    const oldest = LINE_KERNELS_CACHE.keys().next().value;
    if (oldest !== undefined) LINE_KERNELS_CACHE.delete(oldest);
  }
  LINE_KERNELS_CACHE.set(key, result);
  return result;
}

/** Single scanline (M-mode): axial PSF and envelope only; the lateral beam enters through `LineKernels` (decision 84). */
export function formEnvelopeLine(
  re: Float32Array,
  im: Float32Array,
  samples: number,
  k: PsfKernels,
  outAmp: Float32Array,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
): void {
  axialPass(re, im, 0, samples, k, tmpRe, tmpIm);
  for (let si = 0; si < samples; si++) {
    const a = tmpRe[si]!,
      b = tmpIm[si]!;
    outAmp[si] = Math.sqrt(a * a + b * b) * ENVELOPE_NORM;
  }
}

/**
 * Progressive far-field lateral width scale for electronic receiver noise (`buildNoiseKernels`).
 *
 * Receiver thermal noise joins the receive chain after the transducer elements on each scanline
 * acquisition and is not broadened by two-way transmit divergence in the far field. Reusing the
 * full two-way lateral FWHM past the focal zone stretches receiver noise across 10+ horizontal
 * pixels as polar scanlines fan apart ("combed" far-field background). Anchoring the smooth C¹
 * taper to `max(8, focusCm)` and flooring at 0.58 prevents shallow transmit focus (4–5 cm) from
 * collapsing mid-field LV noise and keeps the kernel well-sampled across all quality tiers while
 * preserving exact unit L2 energy Σw² = 1 on both CPU and WebGL2.
 */
export function noiseLateralScale(rCm: number, focusCm: number): number {
  const refFocus = Math.max(8, focusCm);
  const lo = 0.65 * refFocus;
  const hi = 1.45 * refFocus;
  const u = Math.max(0, Math.min(1, (rCm - lo) / (hi - lo)));
  const s = u * u * (3 - 2 * u);
  return 1 - 0.42 * s;
}

/** Electronics contribute one independent draw per receive line. Sampling the
 * response at those lines avoids integrating an extra tissue cell across
 * each draw, which broadens the far-field noise as the lines fan apart. */
function receiveLineTaps(sigma: number, out: Float32Array, centre: number): number {
  const radius = Math.min(MAIN_LOBE_MAX_RADIUS, Math.max(1, Math.ceil(3 * sigma)));
  let energy = 0;
  for (let j = -radius; j <= radius; j++) {
    const w = Math.exp(-0.5 * (j / sigma) ** 2);
    out[centre + j] = w;
    energy += w * w;
  }
  const gain = 1 / Math.sqrt(energy);
  for (let j = -radius; j <= radius; j++) out[centre + j] = out[centre + j]! * gain;
  return radius;
}

/**
 * Kernels of the receiver noise (decision 91). Thermal noise joins the echo after the transducer, so the receive chain
 * filters it and the transmitted pulse and beam do not. A frame uses the axial receive pulse and a side-lobe-free
 * lateral receive response whose width tapers smoothly beyond the focal zone (`noiseLateralScale`) with a 0.55-line
 * sampling floor, keeping exact unit L2 energy (Σw² = 1) so E|n|² and NOISE_FLOOR statistics stay unchanged on both
 * CPU and WebGL2. An M-mode line has no neighbours and takes the axial response at its own finer sampling (decision 84).
 */
export function buildNoiseKernels(
  spec: PolarFrameSpec,
  frequencyMHz: number,
  harmonics: boolean,
): PsfKernels {
  const key = `noise|${psfKey(spec, frequencyMHz, harmonics, 0, null)}`;
  const dr = spec.depthCm / spec.samples;
  // the receive response without side lobes (decision 155), with progressive far-field lateral narrowing
  if (spec.lines > 1) {
    const dTheta = spec.sectorRad / spec.lines;
    const axial = new Float32Array(2 * MAX_AXIAL_RADIUS + 1);
    const axialSigma = (axialFwhmMm(frequencyMHz, harmonics) / 10 / dr) * FWHM_TO_SIGMA;
    const axialRadius = gaussianTaps(axialSigma, MAX_AXIAL_RADIUS, axial, MAX_AXIAL_RADIUS);
    const lateral = new Float32Array(spec.samples * LATERAL_TAPS);
    const lateralRadius = new Uint8Array(spec.samples);
    for (let si = 0; si < spec.samples; si++) {
      const r = (si + 0.5) * dr;
      const rawSigma =
        (lateralFwhmMm(r, spec.focusCm, frequencyMHz, harmonics, 0) / 10 / (r * dTheta)) *
        FWHM_TO_SIGMA;
      const scale = noiseLateralScale(r, spec.focusCm);
      const sigmaLines = rawSigma >= 0.55 ? Math.max(0.55, rawSigma * scale) : rawSigma;
      const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
      lateralRadius[si] = receiveLineTaps(sigmaLines, lateral, centre);
    }
    const speckleScale = new Float32Array(spec.samples);
    speckleScale.fill(1);
    return {
      key,
      axialRadius,
      axial: axial.slice(MAX_AXIAL_RADIUS - axialRadius, MAX_AXIAL_RADIUS + axialRadius + 1),
      lateralRadius,
      lateral,
      speckleScale,
    };
  }
  const taps = new Float32Array(2 * MAX_LINE_AXIAL_RADIUS + 1);
  const axialRadius = gaussianTaps(
    (axialFwhmMm(frequencyMHz, harmonics) / 10 / dr) * FWHM_TO_SIGMA,
    MAX_LINE_AXIAL_RADIUS,
    taps,
    MAX_LINE_AXIAL_RADIUS,
  );
  return {
    key,
    axialRadius,
    axial: taps.slice(MAX_LINE_AXIAL_RADIUS - axialRadius, MAX_LINE_AXIAL_RADIUS + axialRadius + 1),
    lateralRadius: new Uint8Array(0),
    lateral: new Float32Array(0),
    speckleScale: new Float32Array(0),
  };
}

/** Separable filter of a frame of complex samples, in place in `re`/`im`: the axial pass, then the lateral one when the frame has more than one line. */
export function filterComplex(
  re: Float32Array,
  im: Float32Array,
  lines: number,
  samples: number,
  k: PsfKernels,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
  lineCos?: Float32Array,
): void {
  for (let li = 0; li < lines; li++) axialPass(re, im, li * samples, samples, k, tmpRe, tmpIm);
  if (lines === 1) {
    re.set(tmpRe.subarray(0, samples));
    im.set(tmpIm.subarray(0, samples));
    return;
  }
  const lastLine = lines - 1;
  for (let si = 0; si < samples; si++) {
    const R = k.lateralRadius[si]!;
    const centre = si * LATERAL_TAPS + MAX_LATERAL_RADIUS;
    const w0 = k.lateral[centre]!;
    for (let li = 0; li < lines; li++) {
      const at = li * samples + si;
      if (lineCos) {
        // receive beamformer aperture foreshortening (1/cos θ) with exact discrete unit-energy normalisation,
        // matching GLSL_NOISE_LATERAL_FRAG (glslImage.ts)
        const c = lineCos[li]!;
        const R2 = Math.min(MAX_LATERAL_RADIUS, Math.trunc((R + 1) / c));
        let sr = w0 * tmpRe[at]!,
          sm = w0 * tmpIm[at]!,
          e = w0 * w0;
        for (let j = 1; j <= R2; j++) {
          const x = j * c;
          const i0 = Math.floor(x);
          const f = x - i0;
          const wa = i0 <= R ? k.lateral[centre + i0]! : 0;
          const wb = i0 + 1 <= R ? k.lateral[centre + i0 + 1]! : 0;
          const wj = wa + (wb - wa) * f;
          e += 2 * wj * wj;
          const lo = (li - j < 0 ? 0 : li - j) * samples + si,
            hi = (li + j > lastLine ? lastLine : li + j) * samples + si;
          sr += wj * (tmpRe[lo]! + tmpRe[hi]!);
          sm += wj * (tmpIm[lo]! + tmpIm[hi]!);
        }
        const inv = e > 1e-12 ? 1 / Math.sqrt(e) : 1;
        re[at] = sr * inv;
        im[at] = sm * inv;
        continue;
      }
      let sr = w0 * tmpRe[at]!,
        sm = w0 * tmpIm[at]!;
      // the taps are symmetric: one product per pair of lines at ±j
      for (let j = 1; j <= R; j++) {
        const lo = (li - j < 0 ? 0 : li - j) * samples + si,
          hi = (li + j > lastLine ? lastLine : li + j) * samples + si;
        const wj = k.lateral[centre + j]!;
        sr += wj * (tmpRe[lo]! + tmpRe[hi]!);
        sm += wj * (tmpIm[lo]! + tmpIm[hi]!);
      }
      re[at] = sr;
      im[at] = sm;
    }
  }
}
