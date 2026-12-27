/**
 * Clinical Color Doppler LUT palettes, shared between the CPU overlay (`overlayColorField`),
 * CMM strip painter (`paintMmodeStripColumn`), color bar legend (`drawColorBar`), and the
 * WebGL2 present pass (`GLSL_PRESENT_FRAG`).
 *
 * All palette constants live here as a single source of truth and are emitted into GLSL via
 * `colorMapDefinesGlsl()` / `colorMapGlsl()`, guaranteeing bit-consistent CPU↔GPU parity.
 */
export type ColorPaletteId = 'vivid' | 'classic' | 'variance' | 'ice-fire';

export const COLOR_PALETTE_DEFAULT: ColorPaletteId = 'vivid';

export const COLOR_PALETTE_IDS = ['vivid', 'classic', 'variance', 'ice-fire'] as const;

export const COLOR_PALETTE_OPTIONS: readonly { id: ColorPaletteId; label: string }[] = [
  { id: 'vivid', label: 'Vivid' },
  { id: 'classic', label: 'Clásica' },
  { id: 'variance', label: 'Varianza' },
  { id: 'ice-fire', label: 'Fuego' },
];

export function colorPaletteIndex(palette: ColorPaletteId | undefined): number {
  switch (palette) {
    case 'classic':
      return 1;
    case 'variance':
      return 2;
    case 'ice-fire':
      return 3;
    default:
      return 0;
  }
}

export interface ColorPaletteParams {
  /** Base level and range of the dominant channel (toward=red, away=blue). */
  readonly DOMINANT_BASE: number;
  readonly DOMINANT_RANGE: number;
  readonly DOMINANT_GAIN: number;
  /** Green channel curve brightening toward Nyquist (yellow/cyan). */
  readonly GREEN_BASE_TOWARD: number;
  readonly GREEN_BASE_AWAY: number;
  readonly GREEN_RANGE_TOWARD: number;
  readonly GREEN_RANGE_AWAY: number;
  readonly GREEN_KNEE: number;
  readonly GREEN_GAIN: number;
  /** Baseline quiet channel plus optional high-velocity hot-tip boost (for ice-fire white-gold / ice-white). */
  readonly QUIET: number;
  readonly QUIET_BOOST_TOWARD: number;
  readonly QUIET_BOOST_AWAY: number;
  /** Variance display parameters: laminar purity below VARIANCE_MIN, turbulence mosaic above. */
  readonly VARIANCE_MIN: number;
  readonly VARIANCE_GAIN: number;
  readonly VARIANCE_GREEN: number;
  readonly VARIANCE_FADE: number;
}

/** Default BART constants (Vivid palette). */
export const COLOR_MAP = {
  /** Base level and range of the dominant channel (deep crimson/midnight-navy near zero -> saturated red/royal-blue). */
  DOMINANT_BASE: 50,
  DOMINANT_RANGE: 205,
  DOMINANT_GAIN: 1.25,
  /** Green channel: pure red/blue at low speeds, brightening smoothly to luminous gold/cerulean at Nyquist. */
  GREEN_BASE_TOWARD: 6,
  GREEN_BASE_AWAY: 22,
  GREEN_RANGE_TOWARD: 216,
  GREEN_RANGE_AWAY: 210,
  GREEN_KNEE: 0.60,
  GREEN_GAIN: 2.4,
  /** Keep the opposite Doppler sign completely out of the Vivid map. */
  QUIET: 0,
  /**
   * Variance display: keeps normal laminar valves pure BART while giving turbulent jets authentic
   * GE Vivid E95 crimson/gold/emerald/cobalt autocorrelation mosaics (draining neon yellow-cyan glare).
   */
  VARIANCE_MIN: 0.24,
  VARIANCE_GAIN: 2.02,
  VARIANCE_GREEN: 188,
  VARIANCE_FADE: 0.56,
  /** Vivid only. DC and green onset are fractions of the signed Nyquist span. */
  DC_WIDTH: 0.008,
  SPREAD_TOE: 0.005,
  GREEN_TOE: 0.35,
  /** Signed endpoints and extra green at full spread (8-bit RGB). */
  VARIANCE_RED: 160,
  VARIANCE_BLUE: 128,
  VARIANCE_KNEE_GAIN: 1.2,
  VARIANCE_GREEN_LIFT: 16,
  VARIANCE_GREEN_PEAK: 44,
  VARIANCE_GREEN_AWAY: 30,
} as const;

export const COLOR_PALETTES: Record<ColorPaletteId, ColorPaletteParams> = {
  vivid: {
    ...COLOR_MAP,
    QUIET_BOOST_TOWARD: 0,
    QUIET_BOOST_AWAY: 0,
  },
  /** Traditional GE/Philips high-contrast dark-baseline BART: deeper black center, ruby-gold / cobalt-cyan. */
  classic: {
    DOMINANT_BASE: 10,
    DOMINANT_RANGE: 245,
    DOMINANT_GAIN: 1.08,
    GREEN_BASE_TOWARD: 2,
    GREEN_BASE_AWAY: 8,
    GREEN_RANGE_TOWARD: 245,
    GREEN_RANGE_AWAY: 238,
    GREEN_KNEE: 0.56,
    GREEN_GAIN: 2.3,
    QUIET: 4,
    QUIET_BOOST_TOWARD: 0,
    QUIET_BOOST_AWAY: 0,
    VARIANCE_MIN: 0.22,
    VARIANCE_GAIN: 2.8,
    VARIANCE_GREEN: 196,
    VARIANCE_FADE: 0.52,
  },
  /** Enhanced Vel-Var diagnostic palette: earlier, stronger emerald-lime turbulence mosaic on regurgitant jets. */
  variance: {
    DOMINANT_BASE: 22,
    DOMINANT_RANGE: 224,
    DOMINANT_GAIN: 1.18,
    GREEN_BASE_TOWARD: 4,
    GREEN_BASE_AWAY: 12,
    GREEN_RANGE_TOWARD: 185,
    GREEN_RANGE_AWAY: 190,
    GREEN_KNEE: 0.72,
    GREEN_GAIN: 2.4,
    QUIET: 14,
    QUIET_BOOST_TOWARD: 0,
    QUIET_BOOST_AWAY: 0,
    VARIANCE_MIN: 0.12,
    VARIANCE_GAIN: 3.4,
    VARIANCE_GREEN: 242,
    VARIANCE_FADE: 0.58,
  },
  /** High-luminance Fire/Ice perceptual map: burnt amber→white-gold toward, indigo→ice-white away. */
  'ice-fire': {
    DOMINANT_BASE: 36,
    DOMINANT_RANGE: 219,
    DOMINANT_GAIN: 1.38,
    GREEN_BASE_TOWARD: 14,
    GREEN_BASE_AWAY: 26,
    GREEN_RANGE_TOWARD: 236,
    GREEN_RANGE_AWAY: 224,
    GREEN_KNEE: 0.34,
    GREEN_GAIN: 1.55,
    QUIET: 12,
    QUIET_BOOST_TOWARD: 185,
    QUIET_BOOST_AWAY: 195,
    VARIANCE_MIN: 0.19,
    VARIANCE_GAIN: 3.0,
    VARIANCE_GREEN: 253,
    VARIANCE_FADE: 0.26,
  },
};

/** Colour over grey inside the colour box: lets subtle chamber speckle texture breathe through. */
export const COLOR_BLEND = 0.66;
/**
 * Extra chroma opacity inside dark anechoic blood pools (`lum <= COLOR_DARK_LUM_LO`), smoothly
 * returning to `COLOR_BLEND` over mid-gray SEC/myocardium (`lum >= COLOR_DARK_LUM_HI`).
 * Preserves vivid saturation inside dark chambers while letting subtle B-mode blood speckle breathe through.
 */
export const COLOR_DARK_CHROMA_BOOST = 0.08;
export const COLOR_DARK_LUM_LO = 18;
export const COLOR_DARK_LUM_HI = 56;
/**
 * Clinical tissue write-priority luminance window (0..255), shared between CPU `overlayColorField`,
 * Color M-mode `paintMmodeStripColumn`, and GPU `GLSL_PRESENT_FRAG`. Keeps full color over dark blood
 * (`lum <= LO`) while letting bright valve cusps, calcified leaflets, and crisp endocardium cut cleanly
 * through color plumes (`lum >= HI`), relaxed only by clutter flash / overgain breakthrough.
 */
export const COLOR_TISSUE_PRIO_LO = 76;
export const COLOR_TISSUE_PRIO_HI = 146;
/** Maximum axial thickness of a leaflet unresolved within one Color packet. */
export const COLOR_PARTIAL_LEAFLET_CM = 0.21;
/** Two phase-aligned returns can resolve convergence through a thickened
 * tip within two axial gate lengths. Exclude extended oblique leaflet runs. */
export const COLOR_CONVERGENCE_LEAFLET_CM = 0.27;
/** Resolve only mixed phasors within 16 µrad of the Nyquist seam.
 * Leave a resolved positive lag on the warm side, even very close to π. */
export const COLOR_WRAP_EPS_RAD = 2 ** -16;
/**
 * Shared Color Doppler / CMM boundary-feathering and low-velocity opacity ramp constants,
 * single-sourced across CPU `overlayColorField`, CMM `paintMmodeStripColumn`, and GPU `GLSL_PRESENT_FRAG`.
 * Span [0.12..0.56] covers the real post-wall-filter laminar margin (0.15–0.38 m/s at 0.66 m/s Nyquist)
 * so slow laminar borders dissolve organically instead of forming a hard painted edge, while turbulent
 * mosaic cores retain their opacity across aliased zero crossings when power and coverage agree.
 */
export const COLOR_EDGE_W_LO = 0.14;
export const COLOR_EDGE_W_HI = 0.92;
export const COLOR_VEL_ALPHA_BASE = 0.34;
export const COLOR_VEL_ALPHA_LO = 0.12;
export const COLOR_VEL_ALPHA_HI = 0.56;

/**
 * Base share (0..1) of the palette's variance green before high-speed (`|t| → 1`) peak tempering in `colorMap`:
 * 0 up to VARIANCE_MIN, ramping linearly at VARIANCE_GAIN to 1 once saturated.
 */
export function colorVarianceBlend(
  variance: number,
  palette: ColorPaletteId = COLOR_PALETTE_DEFAULT,
): number {
  const M = COLOR_PALETTES[palette] ?? COLOR_PALETTES.vivid;
  return variance > M.VARIANCE_MIN ? Math.min(1, (variance - M.VARIANCE_MIN) * M.VARIANCE_GAIN) : 0;
}

/**
 * Velocity → RGB using the selected clinical palette (`vivid` default).
 * When `baselineShift !== 0`, positive velocities saturate at `scale + baselineShift` and negative
 * velocities saturate at `baselineShift - scale` while zero velocity remains the dark baseline reference.
 */
export function colorMap(
  v: number,
  scale: number,
  variance: number,
  showVariance: boolean,
  out: [number, number, number],
  baselineShift = 0,
  palette: ColorPaletteId = COLOR_PALETTE_DEFAULT,
): void {
  const M = COLOR_PALETTES[palette] ?? COLOR_PALETTES.vivid;
  const posSpan = Math.max(1e-3, scale + baselineShift);
  const negSpan = Math.max(1e-3, scale - baselineShift);
  const t = v >= 0 ? Math.min(1, v / posSpan) : -Math.min(1, -v / negSpan);
  const a = Math.abs(t);
  // Smooth C1 dominant saturation curve: velvety dark crimson/midnight navy near baseline,
  // rounding organically to full ruby/cobalt without a hard slope corner at 1 / DOMINANT_GAIN.
  // Near cancellation of opposing velocities a broad spectrum still carries
  // energy. Lift only the low-speed shoulder, keeping the baseline and fast
  // aliases fixed and the laminar transfer function unchanged.
  const gBase = showVariance ? colorVarianceBlend(variance, palette) : 0;
  const spread = Math.min(1, 3 * gBase);
  const lift = palette === 'vivid' && showVariance
    ? 0.65 * spread * a / (a + COLOR_MAP.SPREAD_TOE) * Math.max(0, 1 - 1.48 * a)
    : 0;
  const uDom = Math.min(1, (a + lift) * M.DOMINANT_GAIN);
  const domFactor = 0.45 * uDom + 0.55 * (uDom * uDom * (3 - 2 * uDom));
  // A narrow DC null and a longer green toe keep both sides of the
  // variance strip pure as the signed channel first rises out of black.
  const dc = palette === 'vivid' ? Math.min(1, a / COLOR_MAP.DC_WIDTH) : 1;
  const toe = palette === 'vivid' ? Math.min(1, a / COLOR_MAP.GREEN_TOE) : 1;
  const dominant = (M.DOMINANT_BASE + M.DOMINANT_RANGE * domFactor) * dc;
  // C2 smootherstep (6u^5 - 15u^4 + 10u^3) green highlight onset: eliminates the sharp Mach-band
  // kink at GREEN_KNEE while keeping low/mid laminar speeds pure crimson/royal-blue and preserving
  // rich gold-yellow / electric-cyan Nyquist peaks across all four palettes.
  const gStart = Math.max(0.16, M.GREEN_KNEE - 0.14);
  const gSpan = Math.max(0.15, Math.min(1 - gStart, 1 / Math.max(0.5, M.GREEN_GAIN) + 0.16));
  const gU = Math.min(1, Math.max(0, (a - gStart) / gSpan));
  const gCurve = gU * gU * gU * (gU * (gU * 6 - 15) + 10);
  const ht = Math.min(1, Math.max(0, (a - 0.72) / 0.28));
  const hotTip = ht * ht * (3 - 2 * ht);
  if (t >= 0) {
    out[0] = dominant;
    out[1] = Math.min(255, M.GREEN_BASE_TOWARD * toe * toe + M.GREEN_RANGE_TOWARD * gCurve);
    out[2] = Math.min(255, M.QUIET + M.QUIET_BOOST_TOWARD * hotTip);
  } else {
    out[0] = Math.min(255, M.QUIET + M.QUIET_BOOST_AWAY * hotTip);
    out[1] = Math.min(255, M.GREEN_BASE_AWAY * toe * toe + M.GREEN_RANGE_AWAY * gCurve);
    out[2] = dominant;
  }
  if (gBase > 0) {
    // A short amplitude ramp, squared for power. Its nonzero initial slope
    // keeps broad low-mean packets visible while preserving a dark DC null.
    const zU = Math.min(1, a / (palette === 'vivid' ? 0.41 : 0.18));
    const zeroTaper = palette === 'vivid' ? zU * (2 - zU) : zU * zU * (3 - 2 * zU);
    const peakKeep = Math.min(1, Math.max(0, (a - 0.58) / 0.42));
    const g = gBase * (palette === 'vivid' ? zeroTaper * zeroTaper : zeroTaper) * (1 - 0.56 * peakKeep);
    if (palette === 'vivid') {
      // Bend the signed channel toward lime or turquoise only once.
      // Restore full red/blue near Nyquist and never dim the green tip.
      const u = Math.min(1, COLOR_MAP.VARIANCE_KNEE_GAIN * g);
      const w = u * u * (3 - 2 * u) * (1 - peakKeep * peakKeep);
      const tone = Math.max(0, 2 * gBase - 1);
      const target = M.VARIANCE_GREEN + COLOR_MAP.VARIANCE_GREEN_LIFT * tone * tone
        + COLOR_MAP.VARIANCE_GREEN_PEAK * peakKeep
        + (t < 0 ? COLOR_MAP.VARIANCE_GREEN_AWAY * tone * (1 - peakKeep) : 0);
      out[1] += Math.max(0, target - out[1]) * gBase * zeroTaper * zeroTaper;
      if (t >= 0) out[0] += (COLOR_MAP.VARIANCE_RED - out[0]) * w;
      else out[2] += (COLOR_MAP.VARIANCE_BLUE - out[2]) * w;
    } else {
      out[1] = out[1] * (1 - g) + M.VARIANCE_GREEN * g;
      out[0] = out[0] * (1 - g * M.VARIANCE_FADE);
      out[2] = out[2] * (1 - g * M.VARIANCE_FADE);
    }
  }
}

const glslFloat = (v: number): string => (Number.isInteger(v) ? `${v}.0` : `${v}`);

/** `#define CM_<NAME>` for default colour-map constants plus `COLOR_BLEND`, tissue write-priority, and edge/velocity feathering bounds. */
export function colorMapDefinesGlsl(): string {
  return [
    ...Object.entries(COLOR_MAP).map(([k, v]) => `#define CM_${k} ${glslFloat(v)}`),
    `#define COLOR_BLEND ${glslFloat(COLOR_BLEND)}`,
    `#define COLOR_DARK_CHROMA_BOOST ${glslFloat(COLOR_DARK_CHROMA_BOOST)}`,
    `#define COLOR_DARK_LUM_LO ${glslFloat(COLOR_DARK_LUM_LO)}`,
    `#define COLOR_DARK_LUM_HI ${glslFloat(COLOR_DARK_LUM_HI)}`,
    `#define COLOR_PARTIAL_LEAFLET_CM ${glslFloat(COLOR_PARTIAL_LEAFLET_CM)}`,
    `#define COLOR_CONVERGENCE_LEAFLET_CM ${glslFloat(COLOR_CONVERGENCE_LEAFLET_CM)}`,
    `#define COLOR_WRAP_EPS_RAD ${glslFloat(COLOR_WRAP_EPS_RAD)}`,
    `#define COLOR_TISSUE_PRIO_LO ${glslFloat(COLOR_TISSUE_PRIO_LO)}`,
    `#define COLOR_TISSUE_PRIO_HI ${glslFloat(COLOR_TISSUE_PRIO_HI)}`,
    `#define COLOR_EDGE_W_LO ${glslFloat(COLOR_EDGE_W_LO)}`,
    `#define COLOR_EDGE_W_HI ${glslFloat(COLOR_EDGE_W_HI)}`,
    `#define COLOR_VEL_ALPHA_BASE ${glslFloat(COLOR_VEL_ALPHA_BASE)}`,
    `#define COLOR_VEL_ALPHA_LO ${glslFloat(COLOR_VEL_ALPHA_LO)}`,
    `#define COLOR_VEL_ALPHA_HI ${glslFloat(COLOR_VEL_ALPHA_HI)}`,
  ].join('\n');
}

function glslPaletteBranch(idx: number, p: ColorPaletteParams): string {
  const f = glslFloat;
  return `  ${idx === 0 ? 'if' : 'else if'} (paletteId == ${idx}) {
    domBase = ${f(p.DOMINANT_BASE)}; domRange = ${f(p.DOMINANT_RANGE)}; domGain = ${f(p.DOMINANT_GAIN)};
    gBaseT = ${f(p.GREEN_BASE_TOWARD)}; gBaseA = ${f(p.GREEN_BASE_AWAY)};
    gRangeT = ${f(p.GREEN_RANGE_TOWARD)}; gRangeA = ${f(p.GREEN_RANGE_AWAY)};
    gKnee = ${f(p.GREEN_KNEE)}; gGain = ${f(p.GREEN_GAIN)};
    quiet = ${f(p.QUIET)}; qBoostT = ${f(p.QUIET_BOOST_TOWARD)}; qBoostA = ${f(p.QUIET_BOOST_AWAY)};
    varMin = ${f(p.VARIANCE_MIN)}; varGain = ${f(p.VARIANCE_GAIN)};
    varGreen = ${f(p.VARIANCE_GREEN)}; varFade = ${f(p.VARIANCE_FADE)};
  }`;
}

/** Matching multi-palette GLSL `colorMap()` generated directly from `COLOR_PALETTES`. */
export function colorMapGlsl(): string {
  const branches = COLOR_PALETTE_IDS.map((id, i) => glslPaletteBranch(i, COLOR_PALETTES[id])).join(
    '\n',
  );
  return /* glsl */ `
// postprocess/colorMap.ts colorMap
vec3 colorMap(float v, float scale, float variance, bool showVariance, float baselineShift, int paletteId) {
  float domBase = CM_DOMINANT_BASE;
  float domRange = CM_DOMINANT_RANGE;
  float domGain = CM_DOMINANT_GAIN;
  float gBaseT = CM_GREEN_BASE_TOWARD;
  float gBaseA = CM_GREEN_BASE_AWAY;
  float gRangeT = CM_GREEN_RANGE_TOWARD;
  float gRangeA = CM_GREEN_RANGE_AWAY;
  float gKnee = CM_GREEN_KNEE;
  float gGain = CM_GREEN_GAIN;
  float quiet = CM_QUIET;
  float qBoostT = 0.0;
  float qBoostA = 0.0;
  float varMin = CM_VARIANCE_MIN;
  float varGain = CM_VARIANCE_GAIN;
  float varGreen = CM_VARIANCE_GREEN;
  float varFade = CM_VARIANCE_FADE;
${branches}
  float posSpan = max(1e-3, scale + baselineShift);
  float negSpan = max(1e-3, scale - baselineShift);
  float t = v >= 0.0 ? min(1.0, v / posSpan) : -min(1.0, -v / negSpan);
  float a = abs(t);
  float gBase = showVariance ? clamp((variance - varMin) * varGain, 0.0, 1.0) : 0.0;
  float spread = min(1.0, 3.0 * gBase);
  float lift = paletteId == 0 && showVariance ? 0.65 * spread * a / (a + CM_SPREAD_TOE) * max(0.0, 1.0 - 1.48 * a) : 0.0;
  float uDom = min(1.0, (a + lift) * domGain);
  float domFactor = 0.45 * uDom + 0.55 * (uDom * uDom * (3.0 - 2.0 * uDom));
  float dc = paletteId == 0 ? min(1.0, a / CM_DC_WIDTH) : 1.0;
  float toe = paletteId == 0 ? min(1.0, a / CM_GREEN_TOE) : 1.0;
  float dominant = (domBase + domRange * domFactor) * dc;
  float gStart = max(0.16, gKnee - 0.14);
  float gSpan = max(0.15, min(1.0 - gStart, 1.0 / max(0.5, gGain) + 0.16));
  float gU = clamp((a - gStart) / gSpan, 0.0, 1.0);
  float gCurve = gU * gU * gU * (gU * (gU * 6.0 - 15.0) + 10.0);
  float ht = clamp((a - 0.72) / 0.28, 0.0, 1.0);
  float hotTip = ht * ht * (3.0 - 2.0 * ht);
  vec3 c = t >= 0.0
    ? vec3(dominant, min(255.0, gBaseT * toe * toe + gRangeT * gCurve), min(255.0, quiet + qBoostT * hotTip))
    : vec3(min(255.0, quiet + qBoostA * hotTip), min(255.0, gBaseA * toe * toe + gRangeA * gCurve), dominant);
  if (gBase > 0.0) {
    float zU = min(1.0, a / (paletteId == 0 ? 0.41 : 0.18));
    float zeroTaper = paletteId == 0 ? zU * (2.0 - zU) : zU * zU * (3.0 - 2.0 * zU);
    float peakKeep = clamp((a - 0.58) / 0.42, 0.0, 1.0);
    float g = gBase * (paletteId == 0 ? zeroTaper * zeroTaper : zeroTaper) * (1.0 - 0.56 * peakKeep);
    if (paletteId == 0) {
      float u = min(1.0, CM_VARIANCE_KNEE_GAIN * g);
      float w = u * u * (3.0 - 2.0 * u) * (1.0 - peakKeep * peakKeep);
      float tone = max(0.0, 2.0 * gBase - 1.0);
      float target = varGreen + CM_VARIANCE_GREEN_LIFT * tone * tone
        + CM_VARIANCE_GREEN_PEAK * peakKeep
        + (t < 0.0 ? CM_VARIANCE_GREEN_AWAY * tone * (1.0 - peakKeep) : 0.0);
      c.g += max(0.0, target - c.g) * gBase * zeroTaper * zeroTaper;
      if (t >= 0.0) c.r += (CM_VARIANCE_RED - c.r) * w;
      else c.b += (CM_VARIANCE_BLUE - c.b) * w;
    } else {
      c.g = c.g * (1.0 - g) + varGreen * g;
      c.r = c.r * (1.0 - g * varFade);
      c.b = c.b * (1.0 - g * varFade);
    }
  }
  return c;
}
`;
}
