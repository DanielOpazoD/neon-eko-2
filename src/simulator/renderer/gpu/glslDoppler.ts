import { Tissue } from '@/simulator/anatomy/tissue';
import {
  COLOR_DEPTH_SNR_DB_PER_CM,
  COLOR_DEPTH_SNR_KNEE_CM,
  COLOR_POWER_REF_DEPTH_CM,
  COLOR_POWER_REF_FREQ_MHZ,
  COLOR_THRESHOLD,
  COLOR_POWER_TIE,
  DOPPLER_SHADOW_TRANSMISSION,
} from '@/simulator/doppler/color/colorDoppler';
import {
  BLOOD_SNR_KNEE,
  BLOOD_SNR_RELIABLE,
  CLUTTER_BLOOD_RATIO_POW,
  CLUTTER_JITTER_RAD,
  CLUTTER_SIGMA_V_MPS,
  COLOR_GATE_ANGLE_RAD,
  COLOR_GATE_CORE_RECOVERY,
  COLOR_GATE_CORE_SPREAD,
  COLOR_GATE_JITTER_RELIEF,
  COLOR_GATE_MIX_SPREAD,
  COLOR_GATE_PHASE_RAD,
  COLOR_LINE_PHASE_RAD,
  COLOR_GATE_RANGE_CM,
  COLOR_GATE_SHEAR_SPREAD,
  COLOR_PACKET,
  COLOR_PSF_GRID_FLOOR,
  COLOR_PSF_SIGMA_L0_CM,
  COLOR_PSF_SIGMA_L_SLOPE,
  COLOR_PSF_SIGMA_R_CM,
  COLOR_PSF_STEER_BROADEN,
  KASAI_LIN_BASIS,
  KASAI_QUAD_BASIS,
  LAMINAR_DECORRELATION,
  NOISE_COHERENCE,
  NOISE_POWER,
  NOISE_POWER_GATE,
  TRANSIT_JITTER_FLOOR_RAD,
  TRANSIT_JITTER_RAD,
  TURB_DECOUPLE_FLOOR_RAD,
  TURB_SOFT_PASSBAND_HI,
  TURB_SOFT_PASSBAND_LO,
  TURB_SOFT_RAW_FLOOR_SNR,
  TURB_SOFT_SNR_HI,
  VALVE_CLUTTER_RATIO_POW,
} from '@/simulator/doppler/color/kasaiEstimator';
import { spatiotemporalDefinesGlsl } from '@/simulator/doppler/color/spatiotemporalFilter';
import { colorGainNoiseDefinesGlsl } from '@/simulator/doppler/color/colorGainNoise';
import { GLSL_GENERATED } from './glslGenerated';
import {
  ATTEN_NP_PER_DB,
  ELEVATION_FOCUS_CM,
  FOCUS_HALF_ELEVATION_MM,
  FOCUS_WAIST_ELEVATION_MM,
  glslFloat,
  SOFT_TISSUE_ATTEN_DB,
} from '../acoustic/acoustics';

/**
 * Shared GLSL physical constants for the deferred Color Doppler pipeline.
 * Every numeric constant is imported directly from the TypeScript acoustic and Doppler
 * modules so CPU (`computeColorField` / `kasaiEstimate` / `spatiotemporalFilter`) and GPU deferred passes stay locked in sync.
 */
export function dopplerDefinesGlsl(): string {
  const linBasisLiterals = Array.from(KASAI_LIN_BASIS, (v) => glslFloat(v)).join(', ');
  const quadBasisLiterals = Array.from(KASAI_QUAD_BASIS, (v) => glslFloat(v)).join(', ');
  return [
    `#define T_BLOOD ${Tissue.Blood}`,
    `#define T_MYOCARDIUM ${Tissue.Myocardium}`,
    `#define T_VALVE ${Tissue.Valve}`,
    `#define ELEVATION_FOCUS_CM ${glslFloat(ELEVATION_FOCUS_CM)}`,
    `#define FOCUS_HALF_ELEVATION_MM ${glslFloat(FOCUS_HALF_ELEVATION_MM)}`,
    `#define FOCUS_WAIST_ELEVATION_MM ${glslFloat(FOCUS_WAIST_ELEVATION_MM)}`,
    `#define ATTEN_NP_PER_DB ${glslFloat(ATTEN_NP_PER_DB)}`,
    `#define SOFT_TISSUE_ATTEN_DB ${glslFloat(SOFT_TISSUE_ATTEN_DB)}`,
    `#define DOPPLER_SHADOW_TRANSMISSION ${glslFloat(DOPPLER_SHADOW_TRANSMISSION)}`,
    `#define COLOR_DEPTH_SNR_KNEE_CM ${glslFloat(COLOR_DEPTH_SNR_KNEE_CM)}`,
    `#define COLOR_DEPTH_SNR_DB_PER_CM ${glslFloat(COLOR_DEPTH_SNR_DB_PER_CM)}`,
    `#define COLOR_POWER_REF_DEPTH_CM ${glslFloat(COLOR_POWER_REF_DEPTH_CM)}`,
    `#define COLOR_POWER_REF_FREQ_MHZ ${glslFloat(COLOR_POWER_REF_FREQ_MHZ)}`,
    `#define COLOR_THRESHOLD ${glslFloat(COLOR_THRESHOLD)}`,
    `#define COLOR_POWER_TIE ${glslFloat(COLOR_POWER_TIE)}`,
    `#define COLOR_PACKET ${COLOR_PACKET}`,
    `#define COLOR_GATE_ANGLE_RAD ${glslFloat(COLOR_GATE_ANGLE_RAD)}`,
    `#define COLOR_GATE_RANGE_CM ${glslFloat(COLOR_GATE_RANGE_CM)}`,
    `#define COLOR_LINE_PHASE_RAD ${glslFloat(COLOR_LINE_PHASE_RAD)}`,
    `#define COLOR_GATE_PHASE_RAD ${glslFloat(COLOR_GATE_PHASE_RAD)}`,
    `#define COLOR_GATE_CORE_RECOVERY ${glslFloat(COLOR_GATE_CORE_RECOVERY)}`,
    `#define COLOR_GATE_JITTER_RELIEF ${glslFloat(COLOR_GATE_JITTER_RELIEF)}`,
    `#define COLOR_GATE_CORE_SPREAD ${glslFloat(COLOR_GATE_CORE_SPREAD)}`,
    `#define COLOR_GATE_SHEAR_SPREAD ${glslFloat(COLOR_GATE_SHEAR_SPREAD)}`,
    `#define COLOR_GATE_MIX_SPREAD ${glslFloat(COLOR_GATE_MIX_SPREAD)}`,
    `#define NOISE_POWER ${glslFloat(NOISE_POWER)}`,
    `#define TRANSIT_JITTER_RAD ${glslFloat(TRANSIT_JITTER_RAD)}`,
    `#define TRANSIT_JITTER_FLOOR_RAD ${glslFloat(TRANSIT_JITTER_FLOOR_RAD)}`,
    `#define TURB_DECOUPLE_FLOOR_RAD ${glslFloat(TURB_DECOUPLE_FLOOR_RAD)}`,
    `#define CLUTTER_BLOOD_RATIO_POW ${glslFloat(CLUTTER_BLOOD_RATIO_POW)}`,
    `#define VALVE_CLUTTER_RATIO_POW ${glslFloat(VALVE_CLUTTER_RATIO_POW)}`,
    `#define CLUTTER_SIGMA_V_MPS ${glslFloat(CLUTTER_SIGMA_V_MPS)}`,
    `#define CLUTTER_JITTER_RAD ${glslFloat(CLUTTER_JITTER_RAD)}`,
    `#define BLOOD_SNR_KNEE ${glslFloat(BLOOD_SNR_KNEE)}`,
    `#define BLOOD_SNR_RELIABLE ${glslFloat(BLOOD_SNR_RELIABLE)}`,
    `#define TURB_SOFT_PASSBAND_LO ${glslFloat(TURB_SOFT_PASSBAND_LO)}`,
    `#define TURB_SOFT_PASSBAND_HI ${glslFloat(TURB_SOFT_PASSBAND_HI)}`,
    `#define TURB_SOFT_SNR_HI ${glslFloat(TURB_SOFT_SNR_HI)}`,
    `#define TURB_SOFT_RAW_FLOOR_SNR ${glslFloat(TURB_SOFT_RAW_FLOOR_SNR)}`,
    `#define NOISE_COHERENCE ${glslFloat(NOISE_COHERENCE)}`,
    `#define NOISE_POWER_GATE ${glslFloat(NOISE_POWER_GATE)}`,
    `#define LAMINAR_DECORRELATION ${glslFloat(LAMINAR_DECORRELATION)}`,
    `#define COLOR_PSF_SIGMA_R_CM ${glslFloat(COLOR_PSF_SIGMA_R_CM)}`,
    `#define COLOR_PSF_SIGMA_L0_CM ${glslFloat(COLOR_PSF_SIGMA_L0_CM)}`,
    `#define COLOR_PSF_SIGMA_L_SLOPE ${glslFloat(COLOR_PSF_SIGMA_L_SLOPE)}`,
    `#define COLOR_PSF_STEER_BROADEN ${glslFloat(COLOR_PSF_STEER_BROADEN)}`,
    `#define COLOR_PSF_GRID_FLOOR ${glslFloat(COLOR_PSF_GRID_FLOOR)}`,
    spatiotemporalDefinesGlsl(),
    colorGainNoiseDefinesGlsl(),
    `const float KASAI_LIN_BASIS[COLOR_PACKET] = float[COLOR_PACKET](${linBasisLiterals});`,
    `const float KASAI_QUAD_BASIS[COLOR_PACKET] = float[COLOR_PACKET](${quadBasisLiterals});`,
  ].join('\n');
}

/**
 * A function of the generated GLSL mirrors (glslGenerated.ts), spliced into a standalone Doppler shader: one source, which
 * cpuGpuParity.test.ts verifies against its TypeScript original, instead of a hand-kept copy.
 */
function generatedGlsl(name: string): string {
  const m = new RegExp(`float ${name}\\([^)]*\\) \\{[\\s\\S]*?\\n\\}`).exec(GLSL_GENERATED);
  if (!m) throw new Error(`glslGenerated.ts has no ${name}`);
  return m[0];
}

// Some ANGLE backends approximate sin/cos too coarsely for a nearly cancelling
// complex lag. Reduce to ±π/4 using a split π/2 (the first product is exact)
// and evaluate the sine/cosine series to below float32 resolution on this interval.
// Same cos/sin pair as the CPU packet, including Box–Muller and beam steering.
const GLSL_PACKET_PHASE = /* glsl */ `
vec2 packetPhase(float x) {
  float q = floor(x * 0.6366197723675814 + 0.5);
  float r = (x - q * 1.5703125) - q * 0.00048382679489661923;
  float t = r * r;
  float s = r * (1.0 + t * (-0.16666666666667 + t * (0.00833333333333 + t * (-0.00019841269841 + t * 0.00000275573192))));
  float c = 1.0 + t * (-0.5 + t * (0.0416666666667 + t * (-0.00138888888889 + t * (0.00002480158730 - t * 0.00000027557319))));
  int quadrant = int(q) & 3;
  vec2 pair = (quadrant & 1) == 0 ? vec2(c, s) : vec2(-s, c);
  return quadrant < 2 ? pair : -pair;
}
float packetSin(float x) { return packetPhase(x).y; }
`;

const GLSL_DOPPLER_HASH = /* glsl */ `
// Identical 32-bit integer hash to core/random.ts hash3
uint hash3u(uint x, uint y, uint z, uint seed) {
  uint h = (x * 0x8da6b343u) ^ (y * 0xd8163841u) ^ (z * 0xcb1ab31fu) ^ seed;
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  return h ^ (h >> 16u);
}

// Pair of independent unit Gaussians via Box-Muller transform
vec2 hashGaussianPair(int li, int si, uint stream, uint seed) {
  float u1 = float(hash3u(uint(li), uint(si), stream, seed)) * (1.0 / 4294967296.0);
  float u2 = float(hash3u(uint(li), uint(si), stream + 1u, seed)) * (1.0 / 4294967296.0);
  float r = sqrt(-2.0 * log(max(1e-12, u1)));
  float ang = 6.283185307179586 * u2;
  return r * packetPhase(ang);
}

// Resolution-cell spatially correlated unit-variance Gaussian pair (2x2 box: Var = 4 * 0.25 = 1.0)
vec2 correlatedGaussianPair(int li, int si, uint stream, uint seed) {
  int l0 = li - 1;
  int s0 = si - 1;
  return 0.5 * (
    hashGaussianPair(li, si, stream, seed) +
    hashGaussianPair(l0, si, stream, seed) +
    hashGaussianPair(li, s0, stream, seed) +
    hashGaussianPair(l0, s0, stream, seed)
  );
}
`;

/**
 * The console's transmit power on a colour sample (decision 361), as computeColorField takes it: the echo power's headroom
 * over its calibration and the power the sample's echoes keep through it. Each function is annotated with the TypeScript
 * it mirrors (colorDoppler.ts), which cpuGpuParity.test.ts evaluates it against.
 */
const GLSL_DOPPLER_SIGNAL_POWER = /* glsl */ `
// src/simulator/doppler/color/colorDoppler.ts: colorDepthSnrFactor
float colorDepthSnrFactor(float depthCm, float attenFreqMHz) {
  float excessCm = max(0.0, depthCm - COLOR_DEPTH_SNR_KNEE_CM);
  float lossDb = excessCm * COLOR_DEPTH_SNR_DB_PER_CM * (attenFreqMHz / 2.5);
  return pow(10.0, -lossDb / 10.0);
}

// src/simulator/doppler/color/colorDoppler.ts: colorCellVolumeRatio
float colorCellVolumeRatio(float depthCm) {
  float lateral = (COLOR_PSF_SIGMA_L0_CM + COLOR_PSF_SIGMA_L_SLOPE * depthCm) / COLOR_PSF_SIGMA_L0_CM;
  float taper = (1.0 - depthCm / ELEVATION_FOCUS_CM) * FOCUS_HALF_ELEVATION_MM / FOCUS_WAIST_ELEVATION_MM;
  return lateral * sqrt(1.0 + taper * taper);
}

// src/simulator/doppler/color/colorDoppler.ts: colorBloodPower
float colorBloodPower(float relTrans, float depthCm) {
  return min(1.0, relTrans * relTrans * colorCellVolumeRatio(depthCm));
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorPacketPhaseOffset
float colorPacketPhaseOffset(float speed, float gate, float line) {
  return clamp(speed * 1.5, -1.0, 1.0) * (COLOR_GATE_PHASE_RAD * gate + COLOR_LINE_PHASE_RAD * line);
}

// src/simulator/doppler/color/colorDoppler.ts: colorEnsemblePower
float colorEnsemblePower(float echo, float v, float sigma) {
  float narrow = 1.0 - smoothstep(0.10, 0.14, sigma / max(0.01, abs(v)));
  float gain = float(COLOR_PACKET - 1) * narrow;
  return echo * (1.0 + gain) / (1.0 + gain * echo);
}

// src/simulator/doppler/color/colorDoppler.ts: colorPowerRefDepthCm
float colorPowerRefDepthCm(float attenFreqMHz) {
  return (COLOR_POWER_REF_DEPTH_CM * COLOR_POWER_REF_FREQ_MHZ) / attenFreqMHz;
}

// src/simulator/doppler/color/colorDoppler.ts: colorPowerHeadroom
float colorPowerHeadroom(float relTrans, float depthCm, float attenFreqMHz) {
  float refCm = colorPowerRefDepthCm(attenFreqMHz);
  float path = exp(2.0 * ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * attenFreqMHz * (refCm - depthCm));
  float behindBlood = max(1.0, 0.5 * relTrans * relTrans);
  float snr = colorDepthSnrFactor(refCm, attenFreqMHz) / colorDepthSnrFactor(depthCm, attenFreqMHz);
  return max(1.0, behindBlood * path * snr);
}

// src/simulator/doppler/color/colorDoppler.ts: colorSignalPowerAt
float colorSignalPowerAt(float signalPower, float headroom) {
  return signalPower >= 1.0 ? 1.0 : min(1.0, signalPower * headroom);
}
`;

/**
 * The overgain colour noise (colorGainNoise.ts) as computeColorField draws it: each function is annotated with the
 * TypeScript it mirrors, which cpuGpuParity.test.ts evaluates it against.
 */
const GLSL_DOPPLER_GAIN_NOISE = /* glsl */ `
// src/simulator/doppler/color/colorGainNoise.ts: colorGainNoiseProbability
float colorGainNoiseProbability(float gainDb) {
  return smoothstep(COLOR_NOISE_GAIN_ONSET_DB, COLOR_NOISE_GAIN_FULL_DB, gainDb) * COLOR_NOISE_MAX_SHARE;
}

// src/simulator/doppler/color/colorGainNoise.ts: colorGainNoisePhase
float colorGainNoisePhase(float u) {
  return 3.141592653589793 * (2.0 * u - 1.0);
}

// src/simulator/doppler/color/colorGainNoise.ts: colorGainNoiseVariance
float colorGainNoiseVariance(float u) {
  return COLOR_NOISE_MIN_VARIANCE + (1.0 - COLOR_NOISE_MIN_VARIANCE) * u;
}
`;

/**
 * Deferred Doppler Pass D1 — Polar G-Buffer Gate, Acoustic Shadowing, Gain Blooming &
 * Kasai 8-Pulse Complex Echo Packet Autocorrelation.
 *
 * Reads the GPU-resident Polar G-Buffer produced independently by B-mode reconstruction
 * (`uGbufEnv` transmission + `uGbufIds` tissue IDs) plus sparse ROI-only hemodynamic flow (`uFlowRaw`).
 * Executed strictly inside a scissor-clipped Color ROI box so mid-range GPUs shade only ~15-25% of texels.
 *
 * Output (`RGBA32F`): filtered R0/R1 and pre-filter R0 for blood. The fourth channel is negative for clutter and zero for invalid cells.
 */
export const GLSL_DOPPLER_AUTOCORR_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uGbufEnv;   // Polar G-Buffer: envelope (r), fundamental two-way amplitude T11 (b)
uniform sampler2D uGbufIds;   // Polar G-Buffer: structure/255 (r), tissue/255 (g)
uniform ivec4 uBoxBounds;    // inclusive ROI, before raster alignment
uniform sampler2D uFlowRaw;   // Sparse ROI flow: axial v m/s (r), absolute sigmaVMps (g), present (b)
uniform int uSamples;
uniform int uLines;
uniform float uDepthCm;
uniform float uAttenFreqMHz;
uniform float uSectorRad;    // the sector's width: each line's steering angle
uniform float uSteerK;       // π·w/λ of the elements at the Doppler frequency (acoustics.ts elementPhaseK)
uniform float uSignalPower;  // transmit power on the echo power against the noise (colorSignalPowerGain); 1 at full power
uniform float uScaleMps;
uniform float uGateTravelCm; // signed half-packet displacement at Nyquist
uniform float uWallCutoffNyquist;
uniform float uWallLagBias;  // sum of lag-one entries of FFᵀ / trace(FFᵀ)
uniform vec3 uWallShares;     // shares of P0, P1, P2 the wall filter removes: kasaiEstimator.ts wallFilterShares
uniform int uBloomSamples;
uniform int uInvert;
uniform uint uRealization;
uniform uint uSeed;

layout(location = 0) out vec4 outCorr;

const float PI = 3.141592653589793;
const float INV_SQRT2 = 0.7071067811865476;
${dopplerDefinesGlsl()}
${GLSL_PACKET_PHASE}
${GLSL_DOPPLER_HASH}
${generatedGlsl('steeringGain').replaceAll('sin(', 'packetSin(')}
${GLSL_DOPPLER_SIGNAL_POWER}

vec2 polarGaussianPair(int li, int si, uint stream, float wl, float wr) {
  vec2 z = hashGaussianPair(li, si, stream, uSeed)
         + wl * hashGaussianPair(li - 1, si, stream, uSeed)
         + wr * hashGaussianPair(li, si - 1, stream, uSeed)
         + wl * wr * hashGaussianPair(li - 1, si - 1, stream, uSeed);
  return z / sqrt((1.0 + wl * wl) * (1.0 + wr * wr));
}

vec2 colorScatterWeights(float width) {
  float u = smoothstep(0.24, 1.95, width);
  float mixPower = 0.765 * u * u;
  return vec2(0.9 * u - mixPower, mixPower);
}

float gateDraw(float l, float r, uint stream) {
  uint i = uint(int(floor(l))), j = uint(int(floor(r)));
  float a = fract(l), b = fract(r);
  float lo = (1.0 - a) * float(hash3u(i, j, stream, uSeed)) + a * float(hash3u(i + 1u, j, stream, uSeed));
  float hi = (1.0 - a) * float(hash3u(i, j + 1u, stream, uSeed)) + a * float(hash3u(i + 1u, j + 1u, stream, uSeed));
  float norm = (1.0 - 2.0 * a * (1.0 - a)) * (1.0 - 2.0 * b * (1.0 - b));
  return (((1.0 - b) * lo + b * hi) * (1.0 / 4294967296.0) - 0.5) * sqrt(12.0 / norm);
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorJetCoreShare
float colorJetCoreShare(float speed, float width, float cutoff) {
  float axial = smoothstep(0.8, 1.8, speed) * smoothstep(0.35, 1.25, speed / max(1e-3, width));
  if (axial == 0.0 || cutoff <= 0.0 || width <= 0.35) return axial;
  float alias = abs(speed - 2.0 * floor(0.5 * speed + 0.5));
  float notch = 1.0 - smoothstep(0.25, 1.65, alias / cutoff);
  return axial * (1.0 - notch * smoothstep(0.35, 0.6, width));
}

vec2 rotateEcho(vec2 z, float angle) {
  vec2 cs = packetPhase(angle);
  return vec2(z.x * cs.x - z.y * cs.y, z.x * cs.y + z.y * cs.x);
}

int tissueAt(int si, int li) {
  return int(floor(texelFetch(uGbufIds, ivec2(si, li), 0).g * 255.0 + 0.5));
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  if (si > uBoxBounds.z || si < 0 || si >= uSamples || li < 0 || li >= uLines) {
    outCorr = vec4(0.0);
    return;
  }

  // 1. Acoustic shadow gate against the Polar G-Buffer's exact two-way transmission
  float trans = texelFetch(uGbufEnv, ivec2(si, li), 0).b;
  float rCm = ((float(si) + 0.5) / float(uSamples)) * uDepthCm;
  float expectedTrans = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * uAttenFreqMHz * rCm);
  float relTrans = trans / max(1e-12, expectedTrans);
  if (relTrans < DOPPLER_SHADOW_TRANSMISSION) {
    outCorr = vec4(0.0);
    return;
  }

  // 2. Tissue gate & gain-driven blooming dilation on the Polar G-Buffer
  int tId = tissueAt(si, li);
  bool isBlood = tId == T_BLOOD;
  if (!isBlood && uBloomSamples > 0) {
    int maxBloom = min(uBloomSamples, 12);
    for (int d = 1; d <= 12; d++) {
      if (d > maxBloom || isBlood) break;
      if (si - d >= 0 && tissueAt(si - d, li) == T_BLOOD) isBlood = true;
      if (!isBlood && si + d < uSamples && tissueAt(si + d, li) == T_BLOOD) isBlood = true;
    }
    if (!isBlood && li > 0 && tissueAt(si, li - 1) == T_BLOOD) isBlood = true;
    if (!isBlood && li < uLines - 1 && tissueAt(si, li + 1) == T_BLOOD) isBlood = true;
  }
  bool isClutterTissue = (tId == T_MYOCARDIUM || tId == T_VALVE);
  if (!isBlood && !isClutterTissue) {
    outCorr = vec4(0.0);
    return;
  }

  // 3. Raw hemodynamic velocity (r,g,b) or myocardial/valve clutter velocity (a) inside the Color ROI box
  vec4 raw = texelFetch(uFlowRaw, ivec2(si, li), 0);
  bool useBlood = isBlood && raw.b >= 0.5;
  bool useClutter = !useBlood && isClutterTissue && abs(raw.a) > 1e-4;
  if (!useBlood && !useClutter) {
    outCorr = vec4(0.0);
    return;
  }

  float v = useBlood
    ? (uInvert != 0 ? -raw.r : raw.r)
    : (uInvert != 0 ? -raw.a : raw.a);
  float sigmaV = useBlood ? raw.g : CLUTTER_SIGMA_V_MPS;
  // colorDepthSnrFactor(rCm, uAttenFreqMHz), written out as the calibrated full-power colour has always evaluated it
  float depthSnr = pow(
    10.0,
    -max(0.0, rCm - COLOR_DEPTH_SNR_KNEE_CM) * COLOR_DEPTH_SNR_DB_PER_CM * (uAttenFreqMHz / 2.5) * 0.1
  );
  float clutterPow = (tId == T_VALVE) ? VALVE_CLUTTER_RATIO_POW : CLUTTER_BLOOD_RATIO_POW;
  float rel = useBlood ? colorEnsemblePower(colorBloodPower(relTrans, rCm), v, sigmaV) * depthSnr : min(1.0, relTrans * relTrans) * depthSnr * clutterPow;
  // the packets are sent and heard by the steered elements: power falls with the square of the two-way directivity
  float steer = steeringGain(packetSin(-0.5 * uSectorRad + uSectorRad * (float(li) + 0.5) / float(uLines)), uSteerK, uSteerK);
  rel *= steer * steer;
  // the console's transmit power scales the echoes, not the receiver noise (decision 361), as far as the sample's
  // headroom over the calibration, so the colour thins from the far end (colorDoppler.ts computeColorField); ×1 at full power
  rel *= colorSignalPowerAt(uSignalPower, colorPowerHeadroom(relTrans, rCm, uAttenFreqMHz));

  // 4. Kasai 8-pulse complex echo packet synthesis + 3-basis Legendre regression wall filter
  float scale = max(1e-3, uScaleMps);
  uint baseStream = uRealization * 64u;
  float amp = sqrt(rel);
  vec2 zSpec = correlatedGaussianPair(li, si, baseStream, uSeed) * (amp * INV_SQRT2);
  vec2 zSpec2 = correlatedGaussianPair(li, si, baseStream + 40u, uSeed) * (amp * INV_SQRT2);
  float lookBoost = sqrt(0.5 * (1.0 + dot(zSpec2, zSpec2) / max(1e-8, dot(zSpec, zSpec))));

  float speed = v / scale;
  float phi = PI * v / scale;
  float width = (PI * sigmaV) / scale;
  float jet = useBlood ? colorJetCoreShare(abs(speed), sigmaV / scale, uWallCutoffNyquist) : 0.0;
  float dr = uDepthCm / float(uSamples);
  float dTheta = uSectorRad / float(uLines);
  float rr = (float(si) + 0.5) * dr;
  float theta = -0.5 * uSectorRad + (float(li) + 0.5) * dTheta;
  if (useBlood) {
    float gateRange = (rr + speed * uGateTravelCm) / COLOR_GATE_RANGE_CM;
    float offset = gateDraw(theta / COLOR_GATE_ANGLE_RAD, gateRange, baseStream + 44u);
    float line = gateDraw(float(li), gateRange * 0.5, baseStream + 46u);
    phi += colorPacketPhaseOffset(speed, offset, line);
  }
  float turbulent = (PI * sigmaV) / scale * INV_SQRT2;
  float speedFrac = min(1.25, abs(v) / scale);
  float baseJitter = useBlood
    ? (TRANSIT_JITTER_FLOOR_RAD + (TRANSIT_JITTER_RAD - TRANSIT_JITTER_FLOOR_RAD) * speedFrac)
    : CLUTTER_JITTER_RAD;

  // Independent complex core, shear and mixing echoes. The power-weighted
  // shear/core offset is zero. Each sampled frequency lasts the whole packet.
  vec2 weights = colorScatterWeights(useBlood ? width : 0.0);
  float shearPower = weights.x;
  float mixPower = weights.y * (1.0 - COLOR_GATE_CORE_RECOVERY * jet);
  float corePower = 1.0 - shearPower - mixPower;
  vec2 core = zSpec * lookBoost * sqrt(corePower);
  vec2 shear = vec2(0.0), mixing = vec2(0.0);
  float corePhi = phi, shearPhi = phi, mixPhi = phi;
  if (shearPower > 0.0) {
    float dl = max(0.03, rr * dTheta);
    float steerFactor = 1.0 + COLOR_PSF_STEER_BROADEN * (1.0 / max(0.75, packetPhase(theta).x) - 1.0);
    float sl = max((COLOR_PSF_SIGMA_L0_CM + COLOR_PSF_SIGMA_L_SLOPE * rr) * steerFactor, COLOR_PSF_GRID_FLOOR * dl);
    float sr = max(COLOR_PSF_SIGMA_R_CM, COLOR_PSF_GRID_FLOOR * dr);
    float wl = exp(-0.5 * dl * dl / (sl * sl));
    float wr = exp(-0.5 * dr * dr / (sr * sr));
    shear = polarGaussianPair(li, si, baseStream + 18u, wl, wr) * (amp * INV_SQRT2 * sqrt(shearPower));
    mixing = polarGaussianPair(li, si, baseStream + 20u, wl, wr) * (amp * INV_SQRT2 * sqrt(mixPower));
    vec2 offsets = polarGaussianPair(li, si, baseStream + 22u, wl, wr);
    float shift = 0.65 * min(min(width, abs(phi)), 1.95) * sign(phi);
    corePhi += shearPower * shift + COLOR_GATE_CORE_SPREAD * min(width - 0.24, 1.5) * offsets.x;
    shearPhi += -corePower * shift + COLOR_GATE_SHEAR_SPREAD * width * offsets.y;
    mixPhi += COLOR_GATE_MIX_SPREAD * width * polarGaussianPair(li, si, baseStream + 42u, wl, wr).x;
  }
  float turbCorr = min(turbulent, TURB_DECOUPLE_FLOOR_RAD);
  float corrJitter = length(vec2(baseJitter, turbCorr * (1.0 - COLOR_GATE_JITTER_RELIEF * jet)));
  float turbIndep = turbulent > TURB_DECOUPLE_FLOOR_RAD
    ? sqrt(max(0.0, turbulent * turbulent - turbCorr * turbCorr))
    : 0.0;
  float jit[COLOR_PACKET];
  vec2 jp0 = correlatedGaussianPair(li, si, baseStream + 2u, uSeed) * corrJitter;
  vec2 jp1 = correlatedGaussianPair(li, si, baseStream + 4u, uSeed) * corrJitter;
  vec2 jp2 = correlatedGaussianPair(li, si, baseStream + 6u, uSeed) * corrJitter;
  vec2 jp3 = correlatedGaussianPair(li, si, baseStream + 8u, uSeed) * corrJitter;
  jit[0] = jp0.x; jit[1] = jp0.y;
  jit[2] = jp1.x; jit[3] = jp1.y;
  jit[4] = jp2.x; jit[5] = jp2.y;
  jit[6] = jp3.x; jit[7] = jp3.y;

  float mixJit[COLOR_PACKET];
  if (turbIndep > 0.0) {
    jp0 += hashGaussianPair(li, si, baseStream + 10u, uSeed) * turbIndep;
    jp1 += hashGaussianPair(li, si, baseStream + 12u, uSeed) * turbIndep;
    jp2 += hashGaussianPair(li, si, baseStream + 14u, uSeed) * turbIndep;
    jp3 += hashGaussianPair(li, si, baseStream + 16u, uSeed) * turbIndep;
  }
  mixJit[0] = jp0.x; mixJit[1] = jp0.y;
  mixJit[2] = jp1.x; mixJit[3] = jp1.y;
  mixJit[4] = jp2.x; mixJit[5] = jp2.y;
  mixJit[6] = jp3.x; mixJit[7] = jp3.y;

  float noiseAmp = sqrt(NOISE_POWER * 0.5);

  float xr[COLOR_PACKET];
  float xi[COLOR_PACKET];
  float receivedEnergy = 0.0;
  for (int p = 0; p < COLOR_PACKET; p++) {
    vec2 echo = rotateEcho(core, float(p) * corePhi + jit[p]);
    if (shearPower > 0.0) {
      echo += rotateEcho(shear, float(p) * shearPhi + jit[p])
            + rotateEcho(mixing, float(p) * mixPhi + mixJit[p]);
    }
    vec2 nz = hashGaussianPair(li, si, baseStream + 24u + 2u * uint(p), uSeed);
    xr[p] = echo.x + noiseAmp * nz.x;
    xi[p] = echo.y + noiseAmp * nz.y;
    receivedEnergy += xr[p] * xr[p] + xi[p] * xi[p];
  }

  // 3-basis orthonormal Legendre regression wall filter (P0 mean + P1 linear + P2 quadratic), its -3 dB point on the
  // requested cutoff: the shares are solved once per update on the CPU by the same function the CPU estimator uses
  float meanShare = uWallShares.x;
  float trendShare = uWallShares.y;
  float quadShare = uWallShares.z;
  if (meanShare > 0.0) {
    float mr = 0.0;
    float mi = 0.0;
    for (int p = 0; p < COLOR_PACKET; p++) {
      mr += xr[p];
      mi += xi[p];
    }
    mr = (mr / float(COLOR_PACKET)) * meanShare;
    mi = (mi / float(COLOR_PACKET)) * meanShare;
    for (int p = 0; p < COLOR_PACKET; p++) {
      xr[p] -= mr;
      xi[p] -= mi;
    }
    if (trendShare > 0.0) {
      float pr = 0.0;
      float pi = 0.0;
      for (int p = 0; p < COLOR_PACKET; p++) {
        pr += xr[p] * KASAI_LIN_BASIS[p];
        pi += xi[p] * KASAI_LIN_BASIS[p];
      }
      pr *= trendShare;
      pi *= trendShare;
      for (int p = 0; p < COLOR_PACKET; p++) {
        xr[p] -= pr * KASAI_LIN_BASIS[p];
        xi[p] -= pi * KASAI_LIN_BASIS[p];
      }
      if (quadShare > 0.0) {
        float qr = 0.0;
        float qi = 0.0;
        for (int p = 0; p < COLOR_PACKET; p++) {
          qr += xr[p] * KASAI_QUAD_BASIS[p];
          qi += xi[p] * KASAI_QUAD_BASIS[p];
        }
        qr *= quadShare;
        qi *= quadShare;
        for (int p = 0; p < COLOR_PACKET; p++) {
          xr[p] -= qr * KASAI_QUAD_BASIS[p];
          xi[p] -= qi * KASAI_QUAD_BASIS[p];
        }
      }
    }
  }

  // Lag-0 and lag-1 complex autocorrelations R0, R1
  float a0 = 0.0;
  float a1r = 0.0;
  float a1i = 0.0;
  for (int p = 0; p < COLOR_PACKET; p++) {
    a0 += xr[p] * xr[p] + xi[p] * xi[p];
  }
  for (int p = 0; p < COLOR_PACKET - 1; p++) {
    a1r += xr[p + 1] * xr[p] + xi[p + 1] * xi[p];
    a1i += xi[p + 1] * xr[p] - xr[p + 1] * xi[p];
  }

  float diffuse = useBlood ? 1.0 - exp(-0.5 * width * width) : 0.0;
  a1r -= uWallLagBias * diffuse * a0;
  int last = COLOR_PACKET - 1;
  float startEnergy = a0 - xr[last] * xr[last] - xi[last] * xi[last];
  float endEnergy = a0 - xr[0] * xr[0] - xi[0] * xi[0];
  float weight = (a0 / float(COLOR_PACKET)) / sqrt(max(1e-20, startEnergy * endEnergy));
  outCorr = vec4(
    a0 / float(COLOR_PACKET),
    a1r * weight,
    a1i * weight,
    (useBlood ? receivedEnergy : -receivedEnergy) / float(COLOR_PACKET)
  );
}
`;

/**
 * Deferred Doppler Pass D2 — Resolution-Cell Autocorrelation Averaging, Coherence & Power Gating,
 * Nyquist Phase Aliasing & GPU-Native Flow-Regime-Adaptive Circular Temporal Persistence
 * (asymmetric attack/decay + blood-safe hysteresis decay on momentary stochastic drop-outs).
 *
 * Outputs MRT (`RGBA32F`):
 *  - location 0 (`outShade`): `(cos(phi_base), sin(phi_base), variance, powOut)` fed into Pass D3.
 *  - location 1 (`outHist`): `(cos(phi_base) * powOut, sin(phi_base) * powOut, variance, powOut)`
 *    ping-ponged across Doppler updates (pre-spatial, preventing recursive spatial blur drift).
 */
export const GLSL_DOPPLER_SHADE_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uCorr;     // Pass D1 output: filtered moments, positive input power for blood or negative for clutter
uniform sampler2D uHist;     // Previous ping-pong circular phasor history (RGBA32F)
uniform ivec4 uBoxBounds;    // (siMin, liMin, siMax, liMax) inclusive
uniform int uSamples;
uniform int uLines;
uniform float uDepthCm;
uniform float uSectorRad;
uniform float uScaleMps;
uniform float uBaselineMps;
uniform float uGainLin;
uniform float uTrendShare;
uniform float uPersist;
uniform float uSmoothing;
uniform int uUseHistory;

layout(location = 0) out vec4 outShade;
layout(location = 1) out vec4 outHist;

const float PI = 3.141592653589793;
${dopplerDefinesGlsl()}

${GLSL_PACKET_PHASE}

float aliasVelocity(float v, float scale, float baseline) {
  float span = 2.0 * scale;
  float lo = baseline - scale;
  float x = mod(v - lo, span);
  if (x < 0.0) x += span;
  return x + lo;
}

float safeAtan2(float y, float x) {
  return (abs(x) + abs(y) > 1e-12) ? atan(y, x) : 0.0;
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorLagVelocity
float colorLagVelocity(float re, float im, float scale) {
  return scale * safeAtan2(im, re) / PI;
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorLocalLook
float colorLocalLook(float coherence) {
  return 0.055 + 0.13 * (1.0 - smoothstep(0.2, 0.65, coherence));
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorClutterPass
float colorClutterPass(float retained, float trendShare) {
  return 1.0 - trendShare * (1.0 - smoothstep(0.27, 0.4, retained));
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorNormalizedSpread
float colorNormalizedSpread(float coherence, float signalPower) {
  float noise = NOISE_POWER / clamp(signalPower, NOISE_POWER, 1.0);
  float reference = (1.0 - LAMINAR_DECORRELATION) * (1.0 + NOISE_POWER) / (1.0 + noise);
  float rho = clamp(coherence / reference, 1e-6, 1.0);
  return min(1.0, sqrt(-2.0 * log(rho)) / PI);
}

// src/simulator/doppler/color/kasaiEstimator.ts: colorPacketStrength2d
float colorPacketStrength2d(float rawPower, float coherence, float gain, float passband, float threshold) {
  float safeRaw = max(0.0, rawPower);
  float pass = smoothstep(0.25, 0.5, passband);
  float linear = gain * safeRaw;
  float clutterGate = NOISE_POWER_GATE * threshold;
  float noiseGate = BLOOD_SNR_RELIABLE * NOISE_POWER;
  float gate = mix(clutterGate, noiseGate, pass);
  float reliable = pass * smoothstep(BLOOD_SNR_KNEE * NOISE_POWER, BLOOD_SNR_RELIABLE * NOISE_POWER, safeRaw);
  float stopband = passband > 0.0 ? smoothstep(0.12, 0.28, passband) : 1.0;
  float env = min(1.0, gain * mix(safeRaw, sqrt(safeRaw), reliable)) * stopband;
  if (coherence < NOISE_COHERENCE && linear < gate) {
    float broad = 1.0 - smoothstep(0.12, 0.3, coherence);
    float turbPass = smoothstep(TURB_SOFT_PASSBAND_LO, TURB_SOFT_PASSBAND_HI, passband + 0.05 * broad);
    float soft =
      turbPass *
      smoothstep(BLOOD_SNR_KNEE * NOISE_POWER, TURB_SOFT_SNR_HI * NOISE_POWER, linear) *
      smoothstep(TURB_SOFT_RAW_FLOOR_SNR * NOISE_POWER, BLOOD_SNR_KNEE * NOISE_POWER, safeRaw);
    return env * soft;
  }
  return env;
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);

  if (si > uBoxBounds.z) {
    outShade = vec4(0.0);
    outHist = vec4(0.0);
    return;
  }
  // Shadowed or non-Doppler sample: cut immediately so moving structures never carry stale trails
  vec4 center = texelFetch(uCorr, ivec2(si, li), 0);
  if (center.a == 0.0) {
    outShade = vec4(0.0);
    outHist = vec4(0.0);
    return;
  }
  bool isClutter = center.a < 0.0;

  float scale = max(1e-3, uScaleMps);
  bool hasCurr = false;
  float power = 0.0;
  float vEstimate = 0.0;
  float variance = 0.0;
  float passband = 0.0;

  // Physical depth- and steering-aware fundamental Color Doppler autocorrelation PSF on a fixed
  // deterministic 3x5 stencil with line-of-sight blocking across intervening tissue/invalid cells
  // (exact mirror of CPU kasaiEstimate; zero float32 tap-count cliffs and zero cross-valve bleed).
  float sumR0 = 0.0;
  float sumInputPower = 0.0;
  float sumR1r = 0.0;
  float sumR1i = 0.0;
  float wSum = 0.0;
  float drCm = uDepthCm / float(max(1, uSamples));
  float dTheta = uSectorRad / float(max(1, uLines));
  float rCm = (float(si) + 0.5) * drCm;
  float theta = -0.5 * uSectorRad + (float(li) + 0.5) * dTheta;
  float steerFactor = 1.0 + COLOR_PSF_STEER_BROADEN * (1.0 / max(0.75, packetPhase(theta).x) - 1.0);
  float dlCm = max(0.03, rCm * dTheta);
  float effSigmaRCm = max(COLOR_PSF_SIGMA_R_CM, COLOR_PSF_GRID_FLOOR * drCm);
  float sigmaLCm = max((COLOR_PSF_SIGMA_L0_CM + COLOR_PSF_SIGMA_L_SLOPE * rCm) * steerFactor, COLOR_PSF_GRID_FLOOR * dlCm);
  float inv2Sr2 = 0.5 / (effSigmaRCm * effSigmaRCm);
  float inv2Sl2 = 0.5 / (sigmaLCm * sigmaLCm);
  float centerSign = sign(center.a);
  for (int dl = -1; dl <= 1; dl++) {
    int ll = li + dl;
    if (ll < uBoxBounds.y || ll > uBoxBounds.w) continue;
    float distL = float(dl) * dlCm;
    float wl = exp(-distL * distL * inv2Sl2);
    bool beamCenterOk = (dl == 0) || (sign(texelFetch(uCorr, ivec2(si, ll), 0).a) == centerSign);
    for (int ds = -2; ds <= 2; ds++) {
      int ss = si + ds;
      if (ss < uBoxBounds.x || ss > uBoxBounds.z) continue;
      if (ds == -2) {
        if (!beamCenterOk || sign(texelFetch(uCorr, ivec2(si - 1, ll), 0).a) != centerSign) continue;
      } else if (ds == 2) {
        if (!beamCenterOk || sign(texelFetch(uCorr, ivec2(si + 1, ll), 0).a) != centerSign) continue;
      } else if (dl != 0 && ds != 0 && !beamCenterOk) {
        if (sign(texelFetch(uCorr, ivec2(ss, li), 0).a) != centerSign) continue;
      }
      vec4 tap = texelFetch(uCorr, ivec2(ss, ll), 0);
      if (sign(tap.a) != centerSign) continue;
      float distS = float(ds) * drCm;
      float wt = wl * exp(-distS * distS * inv2Sr2);
      sumR0 += wt * tap.r;
      sumInputPower += wt * abs(tap.a);
      sumR1r += wt * tap.g;
      sumR1i += wt * tap.b;
      wSum += wt;
    }
  }
  // Same local look in decorrelated blood as kasaiEstimate.
  if (!isClutter && sumR0 > 0.0) {
    float local = wSum * colorLocalLook(length(vec2(sumR1r, sumR1i)) / sumR0);
    sumR0 += local * center.r;
    sumInputPower += local * abs(center.a);
    sumR1r += local * center.g;
    sumR1i += local * center.b;
    wSum += local;
  }
  if (wSum > 0.0) {
    float R0 = sumR0 / wSum;
    if (R0 > 0.0) {
      float R1r = sumR1r / wSum;
      float R1i = sumR1i / wSum;
      vEstimate = colorLagVelocity(R1r, R1i, scale);
      float retained = min(1.0, sumR0 / max(1e-8, sumInputPower));
      float clutterPass = isClutter ? colorClutterPass(retained, uTrendShare) : 1.0;
      float rawPow = max(0.0, R0 - NOISE_POWER) * clutterPass;
      float coherence = min(1.0, length(vec2(R1r, R1i)) / R0);
      passband = isClutter ? 0.0 : retained;
      power = colorPacketStrength2d(rawPow, coherence, uGainLin, passband, COLOR_THRESHOLD);
      variance = colorNormalizedSpread(coherence, rawPow);
      if (abs(power - COLOR_THRESHOLD) <= COLOR_POWER_TIE) power = COLOR_THRESHOLD;
      hasCurr = power >= COLOR_THRESHOLD;
    }
  }

  float pBase = clamp(uPersist, 0.0, 0.95);
  float sm = clamp(uSmoothing, 0.0, 1.0);
  // Tissue/valve clutter never uses temporal persistence or hysteresis (avoids trails on moving myocardium)
  vec4 prev = (!isClutter && uUseHistory != 0) ? texelFetch(uHist, ivec2(si, li), 0) : vec4(0.0);
  bool hasPrev = (!isClutter && uUseHistory != 0) && prev.a > 0.0;

  if (hasCurr) {
    float v = aliasVelocity(vEstimate, scale, uBaselineMps);
    float a1 = (PI * (v - uBaselineMps)) / scale;
    vec2 ph1 = packetPhase(a1);
    vec2 phOut = ph1;
    float varOut = variance;
    float powOut = power;

    if (hasPrev && pBase > 0.0) {
      float prevMag = max(1e-6, length(prev.rg));
      vec2 ph0 = prev.rg / prevMag;
      float cosDelta = clamp(dot(ph1, ph0), -1.0, 1.0);
      float phaseDelta = acos(cosDelta);
      float phaseJump = smoothstep(0.45, ST_PHASE_JUMP_REF_RAD, phaseDelta);
      float steadyPhase = 1.0 - phaseJump;
      float maxVar = max(variance, prev.b);
      float turbCue = smoothstep(0.0, 0.6, maxVar);
      float laminarCue = (1.0 - turbCue) * steadyPhase;

      float rise = clamp((power - prev.a - 0.08) / 0.35, 0.0, 1.0);
      float attackScale = 1.0 - (1.0 - ST_ATTACK_PERSIST_SCALE) * rise * sm;
      float dynamicCue = max(turbCue, phaseJump);
      float pRegime = pBase + sm * (
        ST_LAMINAR_PERSIST_BOOST * laminarCue * (1.0 - pBase) -
        (1.0 - ST_TURB_PERSIST_SCALE) * dynamicCue * pBase
      );
      float release = max(smoothstep(0.18, 0.42, prev.b - variance),
                          smoothstep(0.28, 0.62, prev.a - power));
      float hold = 1.0 - min(1.0, sm * 4.0) * release;
      float pEff = clamp(pRegime * attackScale, 0.0, 0.92) * hold;

      vec2 blended = (1.0 - pEff) * power * ph1 + pEff * prev.rg;
      float bLen = length(blended);
      phOut = bLen > 1e-6 ? blended / bLen : ph1;

      float pVar = clamp(pEff + 0.12 * sm * laminarCue * hold, 0.0, 0.92);
      varOut = variance * (1.0 - pVar) + prev.b * pVar;
      powOut = power * (1.0 - pEff) + prev.a * pEff;
    }

    outShade = vec4(phOut, varOut, powOut);
    outHist = isClutter ? vec4(0.0) : vec4(phOut * powOut, varOut, powOut);
    return;
  }

  // Momentary stochastic drop-out over valid blood: smooth hysteresis decay instead of binary blink
  if (hasPrev && pBase > 0.0 && sm > 0.0) {
    float decay = min(
      pBase * (1.0 + sm * ST_LAMINAR_PERSIST_BOOST * (1.0 - pBase)),
      (ST_DROPOUT_DECAY_BASE + ST_DROPOUT_DECAY_PERSIST * pBase) * (0.75 + 0.25 * sm)
    );
    float expired = smoothstep(0.15, 0.42, prev.b);
    float stopband = 1.0 - smoothstep(0.12, 0.28, passband);
    float decayedPow = prev.a * decay * (1.0 - expired * stopband);
    if (decayedPow >= COLOR_THRESHOLD * ST_HYSTERESIS_RATIO) {
      float prevMag = max(1e-6, length(prev.rg));
      vec2 ph0 = prev.rg / prevMag;
      outShade = vec4(ph0, prev.b, decayedPow);
      outHist = vec4(ph0 * decayedPow, prev.b, decayedPow);
      return;
    }
  }

  outShade = vec4(0.0);
  outHist = vec4(0.0);
}
`;

/**
 * Deferred Doppler Pass D3 — Coherence- & Variance-Adaptive Circular Spatial Filter
 * (isolated-speckle rejection, blood-safe pinhole closure, edge-preserving circular bilateral
 * smoothing, and laminar-vs-turbulent variance contrast enhancement), then the overgain receiver noise in the cells it
 * leaves empty (`emptyCell`, reading the Polar G-Buffer's tissue and transmission as Pass D1 does).
 *
 * Output (`RGBA32F`, location 0 `outDisplay`):
 *  `(cos(phi_base), sin(phi_base), variance, 0.5 + 0.5 * powConf)` ready for direct zero-readback
 *  binding to `GLSL_PRESENT_FRAG`'s `uColor` sampler.
 */
export const GLSL_DOPPLER_SPATIAL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uShade;    // Pass D2 output (RGBA32F): cos(phi), sin(phi), var, power
uniform sampler2D uCorr;     // Pass D1: sign(.a) = +1 blood, -1 tissue/valve clutter, 0 invalid
uniform sampler2D uGbufEnv;  // Polar G-Buffer: fundamental two-way amplitude T11 (b), the noise's shadow gate
uniform sampler2D uGbufIds;  // Polar G-Buffer: tissue/255 (g), the noise's blood gate
uniform ivec4 uBoxBounds;    // (siMin, liMin, siMax, liMax) inclusive
uniform int uSamples;        // Total polar sample count per scanline (depth-aware lateral weighting)
uniform float uDepthCm;
uniform float uAttenFreqMHz;
uniform float uSmoothing;    // [0..1]
uniform float uGainDb;       // Color gain (dB) for overgain breakthrough (> 4 dB) and noise (> 8 dB)
uniform uint uRealization;   // the update's estimate, as Pass D1's: the noise is drawn anew every update
uniform uint uSeed;

layout(location = 0) out vec4 outDisplay;

${dopplerDefinesGlsl()}
${GLSL_PACKET_PHASE}
${GLSL_DOPPLER_HASH}
${GLSL_DOPPLER_GAIN_NOISE}

float colorPowerConf(float p) {
  return smoothstep(COLOR_THRESHOLD * ST_HYSTERESIS_RATIO, COLOR_THRESHOLD + 0.30, p);
}

// src/simulator/doppler/color/spatiotemporalFilter.ts: colorSpatialMix
float colorSpatialMix(float smoothing, float laminarFactor) {
  float weight = 0.5 * ST_SHARED_GATE_FRACTION +
    (1.0 - ST_SHARED_GATE_FRACTION) * laminarFactor * (0.35 + 0.65 * smoothstep(0.0, 0.7, smoothing));
  return smoothing * (ST_SPATIAL_TURB_MIX + (ST_SPATIAL_LAMINAR_MIX - ST_SPATIAL_TURB_MIX) * weight);
}

// src/simulator/doppler/color/spatiotemporalFilter.ts: colorTurbulentVariance
float colorTurbulentVariance(float center, float average, float local, float smoothing, float coherence) {
  float confirmed = smoothstep(0.18, 0.45, local);
  return clamp(center + (average - center) * smoothing * (0.3 - 0.85 * confirmed) +
    smoothing * ST_TURB_VAR_BOOST * confirmed * (1.0 - coherence), 0.0, 1.0);
}

float encodeDisplayAlpha(float powVal, bool isClutter) {
  float bt = isClutter
    ? smoothstep(0.25, 0.90, powVal)
    : smoothstep(4.0, 12.0, uGainDb) * 0.45;
  if (bt > 0.0) return 1.0 + bt;
  return 0.5 + 0.5 * colorPowerConf(powVal);
}

// What a cell of the box left empty shows, as computeColorField's pass 4 (colorDoppler.ts): nothing, or over +8 dB the
// receiver noise outside blood and acoustic shadow (colorGainNoise.ts colorGainNoiseAt): one draw per 2x2 resolution
// cell and update, never written to the history, so it flickers
vec4 emptyCell(int si, int li) {
  float p = colorGainNoiseProbability(uGainDb);
  if (p <= 0.0) return vec4(0.0);
  if (int(floor(texelFetch(uGbufIds, ivec2(si, li), 0).g * 255.0 + 0.5)) == T_BLOOD) return vec4(0.0);
  float trans = texelFetch(uGbufEnv, ivec2(si, li), 0).b;
  float rCm = ((float(si) + 0.5) / float(uSamples)) * uDepthCm;
  float expectedTrans = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * uAttenFreqMHz * rCm);
  if (trans / max(1e-12, expectedTrans) < DOPPLER_SHADOW_TRANSMISSION) return vec4(0.0);
  uint cl = uint(li) >> 1u;
  uint cs = uint(si) >> 1u;
  uint stream = uRealization * 64u + uint(COLOR_NOISE_STREAM);
  if (float(hash3u(cl, cs, stream, uSeed)) * (1.0 / 4294967296.0) >= p) return vec4(0.0);
  float phi = colorGainNoisePhase(float(hash3u(cl, cs, stream + 1u, uSeed)) * (1.0 / 4294967296.0));
  float variance = colorGainNoiseVariance(float(hash3u(cl, cs, stream + 2u, uSeed)) * (1.0 / 4294967296.0));
  return vec4(cos(phi), sin(phi), variance, encodeDisplayAlpha(1.0, false));
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);

  if (si > uBoxBounds.z) {
    outDisplay = vec4(0.0);
    return;
  }
  vec4 c = texelFetch(uShade, ivec2(si, li), 0);
  float centerClass = sign(texelFetch(uCorr, ivec2(si, li), 0).a);
  bool isClutter = centerClass < 0.0;
  float sm = clamp(uSmoothing, 0.0, 1.0);

  if (sm <= 0.0) {
    if (c.a <= 0.0) {
      outDisplay = emptyCell(si, li);
    } else {
      outDisplay = vec4(c.rg, c.b, encodeDisplayAlpha(c.a, isClutter));
    }
    return;
  }

  float targetClass = (c.a <= 0.0) ? 1.0 : centerClass;
  int nCount = 0;
  int diagonals = 0;
  int ortho = 0;
  float nGeomW = 0.0;
  float nPowSum = 0.0;
  float nVarPowSum = 0.0;
  vec2 nPhSum = vec2(0.0);

  for (int dl = -1; dl <= 1; dl++) {
    int ll = li + dl;
    if (ll < uBoxBounds.y || ll > uBoxBounds.w) continue;
    float wl = (dl == 0) ? 2.0 : 1.0;
    for (int ds = -1; ds <= 1; ds++) {
      if (dl == 0 && ds == 0) continue;
      int ss = si + ds;
      if (ss < uBoxBounds.x || ss > uBoxBounds.z) continue;
      vec4 tap = texelFetch(uShade, ivec2(ss, ll), 0);
      if (tap.a <= 0.0) continue;
      float tapClass = sign(texelFetch(uCorr, ivec2(ss, ll), 0).a);
      if (tapClass != targetClass) continue;
      float wGeom = wl * ((ds == 0) ? 2.0 : 1.0);
      float wp = wGeom * tap.a;
      nCount++;
      if (dl != 0 && ds != 0) diagonals |= 1 << (dl + (ds + 1) / 2 + 1);
      else if (dl == 0) ortho |= (ds < 0) ? 1 : 2;
      else ortho |= (dl < 0) ? 4 : 8;
      nGeomW += wGeom;
      nPowSum += wp;
      nVarPowSum += wp * tap.b;
      nPhSum += wp * tap.rg;
    }
  }

  // Case 1: Center uncolored -> safe blood-pool pinhole closure strictly on blood (uCorr.a > 0)
  if (c.a <= 0.0) {
    int minPinhole = (sm >= 0.5) ? ST_PINHOLE_MIN_COUNT : 6;
    if (centerClass > 0.0 && sm >= 0.25 && nCount >= minPinhole && nGeomW >= 7.0 && nPowSum > 1e-6) {
      float meanPow = nPowSum / nGeomW;
      if (meanPow >= ST_PINHOLE_MIN_POWER) {
        float phLen = length(nPhSum);
        vec2 phFill = phLen > 1e-6 ? (nPhSum / phLen) : vec2(1.0, 0.0);
        float varFill = nVarPowSum / nPowSum;
        float powFill = min(1.0, meanPow * (0.65 + 0.25 * sm));
        outDisplay = vec4(phFill, varFill, encodeDisplayAlpha(powFill, false));
        return;
      }
    }
    outDisplay = emptyCell(si, li);
    return;
  }

  // Case 2: Center colored -> isolated-speckle flicker rejection
  bool isolatedSingle = sm >= 0.2 && nCount == 0;
  bool isolatedWeakPair =
    sm >= 0.4 &&
    (nCount < ST_MIN_NEIGHBOR_COUNT || nGeomW < ST_MIN_NEIGHBOR_WEIGHT * sm) &&
    c.a < 0.72;
  if (isolatedSingle || isolatedWeakPair) {
    outDisplay = emptyCell(si, li);
    return;
  }

  // Local circular phase coherence & laminar/turbulent regime classification
  float cWeight = 4.0 * c.a;
  float allPowSum = nPowSum + cWeight;
  vec2 allPh = nPhSum + cWeight * c.rg;
  float spatialCoherence = allPowSum > 1e-6 ? min(1.0, length(allPh) / allPowSum) : 1.0;
  float varLocal = allPowSum > 1e-6 ? (nVarPowSum + cWeight * c.b) / allPowSum : c.b;
  float varLaminar = 1.0 - smoothstep(0.0, 0.6, varLocal);
  float cohLaminar = smoothstep(0.45, 0.92, spatialCoherence);
  float laminarFactor = varLaminar * cohLaminar;

  // Edge-preserving circular phase-similarity bilateral gather (strictly within the same class).
  // Lateral weight rises gently with depth to reflect broader distal Color Doppler beam width.
  float latDepthBoost = 1.0 + ST_DEPTH_LATERAL_GAIN * ((float(si) + 0.5) / float(max(1, uSamples)));
  float bCenterW = 2.0 * c.a;
  vec2 bPh = bCenterW * c.rg;
  float bVar = bCenterW * c.b;
  float bW = bCenterW;
  float bPow = 2.0 * c.a;
  float bGeomW = 2.0;

  for (int dl = -1; dl <= 1; dl++) {
    int ll = li + dl;
    if (ll < uBoxBounds.y || ll > uBoxBounds.w) continue;
    float wl = (dl == 0) ? 2.0 : latDepthBoost;
    for (int ds = -1; ds <= 1; ds++) {
      if (dl == 0 && ds == 0) continue;
      int ss = si + ds;
      if (ss < uBoxBounds.x || ss > uBoxBounds.z) continue;
      vec4 tap = texelFetch(uShade, ivec2(ss, ll), 0);
      if (tap.a <= 0.0) continue;
      float tapClass = sign(texelFetch(uCorr, ivec2(ss, ll), 0).a);
      if (tapClass != centerClass) continue;
      float wGeom = wl * ((ds == 0) ? 2.0 : 1.0);
      float cosDiff = clamp(dot(tap.rg, c.rg), -1.0, 1.0);
      float wPhase = exp(-(1.0 - cosDiff) * ST_PHASE_BILATERAL_K);
      float wBilat = wGeom * tap.a * wPhase;
      bPh += wBilat * tap.rg;
      bVar += wBilat * tap.b;
      bW += wBilat;
      bPow += wGeom * wPhase * tap.a;
      bGeomW += wGeom * wPhase;
    }
  }

  float bLen = length(bPh);
  vec2 fPh = bLen > 1e-6 ? (bPh / bLen) : c.rg;
  float velMix = colorSpatialMix(sm, laminarFactor);
  vec2 outPhRaw = mix(c.rg, fPh, velMix);
  float outLen = length(outPhRaw);
  vec2 outPh = outLen > 1e-6 ? (outPhRaw / outLen) : c.rg;

  float varSmooth = bW > 1e-6 ? (bVar / bW) : c.b;
  float varLamBase = mix(c.b, varSmooth, min(1.0, sm * 0.85));
  float varLaminarClean =
    varLamBase * (1.0 - sm * ST_LAMINAR_VAR_CLEANUP * laminarFactor * clamp(1.0 - varSmooth / 0.42, 0.0, 1.0));

  float varTurb = colorTurbulentVariance(c.b, varSmooth, varLocal, sm, spatialCoherence);
  float varOut = mix(varTurb, varLaminarClean, laminarFactor);

  float powSmooth = bGeomW > 1e-6 ? (bPow / bGeomW) : c.a;
  float powMix = sm * (0.25 + 0.45 * laminarFactor);
  float support = smoothstep(5.5, 12.0, nGeomW);
  bool through = nGeomW - float(nCount) <= 2.0 && ((diagonals & 9) == 9 || (diagonals & 6) == 6 || ortho == 3 || ortho == 12);
  float powOut = min(isClutter || through ? 1.0 : 0.22 + 0.78 * support * support,
    clamp(mix(c.a, powSmooth, powMix), 0.0, 1.0));

  outDisplay = vec4(outPh, varOut, encodeDisplayAlpha(powOut, isClutter));
}
`;

