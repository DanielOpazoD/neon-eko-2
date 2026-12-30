import {
  CLINICAL_GREY_CURVE,
  DR_PIVOT_DB,
  EDGE_AXIAL_WEIGHT,
  EDGE_GATE_HI,
  EDGE_GATE_LO,
  EDGE_LAT_DEPTH_HI,
  EDGE_LAT_DEPTH_LO,
  EDGE_LAT_NEAR_SCALE,
  EDGE_LATERAL_WEIGHT,
  GRAY_LUT_SIZE,
  HIGH_CONTRAST_GAMMA,
  LOG_FLOOR,
  LOG_KNEE_SPAN,
  LOG_KNEE_START,
  MIRROR_ART_GAIN,
  MIRROR_BASE_LEVEL,
  MIRROR_DECAY_BASE_CM,
  MIRROR_DIAPH_LOOK_CM,
  MIRROR_MAX_RANGE_CM,
  MIRROR_MIN_DEPTH_CM,
  MIRROR_PERI_BASE_SHARE,
  MIRROR_REFL_HI,
  MIRROR_REFL_LO,
  MIRROR_THI_FACTOR,
  NOISE_FLOOR,
  NOISE_MAGNITUDE_BINS,
  NOISE_PHASE_BINS,
  NOISE_RMS,
  NOISE_TAIL,
  NOISE_TEMPORAL_STRIDE,
  REF_DB,
  REJECT_FLOOR,
  REJECT_KNEE_SCALE,
  S_CURVE_MIX,
  VIVID_TOE_HI,
  VIVID_TOE_LO,
} from '../postprocess/consolePipeline';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { colorMapDefinesGlsl, colorMapGlsl } from '../postprocess/colorMap';
import { sriDefinesGlsl } from '../postprocess/sriFilter';
import { tintMapGlsl } from '../postprocess/tintMap';
import { psfDefinesGlsl } from '../acoustic/psf';
import { glslFloat, RECEIVER_CONSTANTS } from '../acoustic/acoustics';
import { DOPPLER_DELTA_MAX, DOPPLER_ESCAPE, STRUCTURE_STRIDE, TISSUE_STRIDE, TRANS_K } from '../transmissionCode';
import { ST_POW_ALPHA_MIN } from '@/simulator/doppler/color/spatiotemporalFilter';

/**
 * GPU image chain after envelope detection (decision 54), mirroring the CPU code step by step:
 *  - receiver noise passes (consolePipeline.ts `receiverNoise`, decision 91): white complex noise from the same
 *    integer hash per line, sample, frame and seed, filtered along the beam and then across lines by the same
 *    kernel table the CPU builds (`buildNoiseKernels`), in two passes into a float texture.
 *  - log pass (`GLSL_LOG_FRAG`): local SNR reject + complex detection × compensation → log compression ONCE
 *    per sample into R32F (avoiding redundant sqrt/log calls during spatial filtering).
 *  - SRI pass (`GLSL_SRI_FRAG`): 2-scale structure-oriented anisotropic speckle reduction (SRI) into R32F,
 *    dispatched only when uSri > 0 and grid ≥ 3×3 (skipped at sri === 0 with zero extra cost).
 *  - optional R6 combines refined detail with the physical THI level before edge enhancement.
 *  - console pass (`GLSL_CONSOLE_FRAG`): noise-gated 2D edge enhancement on that field → persistence
 *    against history → grey map → packed RGBA8 (grey, banked structure and tissue IDs, B-mode log transmission).
 *  - present pass (`GLSL_PRESENT_FRAG`): integer bilinear gather of the scan-conversion LUT, plus complex-plane
 *    bilinear Color Doppler interpolation (aliasing-safe e^{i·π·v/scale}) with smooth jet edges & tissue priority.
 */
const GLSL_HASH = /* glsl */ `
// core/random.ts hash3: identical 32-bit integer mixing
uint hash3u(uint x, uint y, uint z, uint seed) {
  uint h = (x * 0x8da6b343u) ^ (y * 0xd8163841u) ^ (z * 0xcb1ab31fu) ^ seed;
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  return h ^ (h >> 16u);
}
`;

/** Receiver noise, first pass: white complex samples filtered along the beam (row 0 of the kernel table, centre 8). */
export const GLSL_NOISE_AXIAL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uKernels;  // buildNoiseKernels: row 0 axial taps, row 1 + sample lateral taps, radius in .g of the centre
uniform int uSamples;
uniform uint uSeed;
uniform float uNoisePosition;
layout(location = 0) out vec4 outNoise;  // re, 0, im, 1
#define NOISE_RMS ${glslFloat(NOISE_RMS)}
#define NOISE_TAIL ${glslFloat(NOISE_TAIL)}
#define NOISE_MAGNITUDE_BINS ${NOISE_MAGNITUDE_BINS}
#define NOISE_PHASE_BINS ${NOISE_PHASE_BINS}
#define NOISE_TEMPORAL_STRIDE ${NOISE_TEMPORAL_STRIDE}u
${psfDefinesGlsl()}
${GLSL_HASH}
// consolePipeline.ts receiverNoise: magnitude from the high 16 bits of one hash, phase from its low 10 bits,
// smoothly cross-faded across consecutive temporal epochs (cos^2 + sin^2 = 1 preserves exact E|n|^2 = NOISE_RMS^2).
// Epoch and (c0, c1) are computed once per fragment in main() rather than per axial tap.
vec2 whiteEpoch(int li, int si, uint epoch) {
  uint h = hash3u(uint(li), uint(si), epoch, uSeed);
  float r = NOISE_RMS * sqrt(-log(1.0 - NOISE_TAIL * (float(h >> 16u) / float(NOISE_MAGNITUDE_BINS))));
  float phi = 6.283185307179586 * (float(h & uint(NOISE_PHASE_BINS - 1)) / float(NOISE_PHASE_BINS));
  return vec2(r * cos(phi), r * sin(phi));
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int R = int(texelFetch(uKernels, ivec2(PSF_LATERAL_RADIUS, 0), 0).g + 0.5);
  int last = uSamples - 1;
  uint epoch = uint(floor(uNoisePosition / float(NOISE_TEMPORAL_STRIDE)));
  float rem = uNoisePosition - float(epoch * NOISE_TEMPORAL_STRIDE);
  bool blend = rem != 0.0;
  float c0 = 1.0;
  float c1 = 0.0;
  if (blend) {
    float u = rem / float(NOISE_TEMPORAL_STRIDE);
    float s = u * u * (3.0 - 2.0 * u);
    float theta = 1.5707963267948966 * s;
    c0 = cos(theta);
    c1 = sin(theta);
  }
  vec2 acc = vec2(0.0);
  for (int j = -PSF_AXIAL_RADIUS; j <= PSF_AXIAL_RADIUS; j++) {
    if (j < -R || j > R) continue;
    int sClamped = clamp(si + j, 0, last);
    vec2 w = blend
      ? c0 * whiteEpoch(li, sClamped, epoch) + c1 * whiteEpoch(li, sClamped, epoch + 1u)
      : whiteEpoch(li, sClamped, epoch);
    acc += texelFetch(uKernels, ivec2(PSF_LATERAL_RADIUS + j, 0), 0).r * w;
  }
  outNoise = vec4(acc.x, 0.0, acc.y, 1.0);
}
`;

/** Receiver noise, second pass: the axial result filtered across lines (row 1 + sample of the kernel table), stretched by 1/cos θ for steered aperture foreshortening. */
export const GLSL_NOISE_LATERAL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uNoiseAx;
uniform sampler2D uKernels;
uniform int uLines;
uniform float uSectorRad;
layout(location = 0) out vec4 outNoise;  // re, 0, im, 1
${psfDefinesGlsl()}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int R = int(texelFetch(uKernels, ivec2(PSF_LATERAL_RADIUS, si + 1), 0).g + 0.5);
  int last = uLines - 1;
  float theta = -0.5 * uSectorRad + (uSectorRad * (float(li) + 0.5)) / float(uLines);
  float cl = cos(theta);
  int R2 = min(PSF_LATERAL_RADIUS, int(float(R + 1) / cl));
  vec4 acc = vec4(0.0);
  float e = 0.0;
  for (int j = -PSF_LATERAL_RADIUS; j <= PSF_LATERAL_RADIUS; j++) {
    if (j < -R2 || j > R2) continue;
    float x = float(j < 0 ? -j : j) * cl;
    int i0 = int(floor(x));
    float f = x - float(i0);
    float wa = i0 <= R ? texelFetch(uKernels, ivec2(PSF_LATERAL_RADIUS + i0, si + 1), 0).r : 0.0;
    float wb = i0 + 1 <= R ? texelFetch(uKernels, ivec2(PSF_LATERAL_RADIUS + i0 + 1, si + 1), 0).r : 0.0;
    float w = wa + (wb - wa) * f;
    e += w * w;
    acc += w * texelFetch(uNoiseAx, ivec2(si, clamp(li + j, 0, last)), 0);
  }
  float inv = inversesqrt(max(e, 1e-12));
  outNoise = vec4(acc.x * inv, 0.0, acc.z * inv, 1.0);
}
`;

/** Console pass 1: physical mirror-image echo + detection with receiver noise + depth/TGC amplification + log compression → 0..1. */
export const GLSL_LOG_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uEnv;    // pass D: envelope amplitude (r), transmission (g)
uniform sampler2D uComp;   // row 0: net amplification, row 1: inverse automatic depth gain
uniform sampler2D uNoise;  // receiver noise passes: re (r), im (b)
uniform sampler2D uIds;    // pass B ids: structure / 255 (r), tissue / 255 (g)
uniform int uSamples;
uniform float uDepthCm;
uniform float uDynRange;   // dB
uniform float uMirror;     // case/lab mirror artifact boost 0..1
uniform float uHarm;       // 1.0 harmonics, 0.0 fundamental
uniform float uPulseFwhmMm;
uniform float uTxGain;     // transmit power on the echo, before the receiver noise (acousticOutput.ts bmodeEchoGain)
layout(location = 0) out vec4 outLog;
#define REF_DB ${glslFloat(REF_DB)}
#define DR_PIVOT_DB ${glslFloat(DR_PIVOT_DB)}
#define LOG_FLOOR ${glslFloat(LOG_FLOOR)}
#define NOISE_FLOOR ${glslFloat(NOISE_FLOOR)}
#define NOISE_RMS ${glslFloat(NOISE_RMS)}
${Object.entries(RECEIVER_CONSTANTS).map(([key, value]) => `#define ${key} ${glslFloat(value)}`).join('\n')}
#define REJECT_FLOOR ${glslFloat(REJECT_FLOOR)}
#define REJECT_KNEE_SCALE ${glslFloat(REJECT_KNEE_SCALE)}
#define LOG_KNEE_START ${glslFloat(LOG_KNEE_START)}
#define LOG_KNEE_SPAN ${glslFloat(LOG_KNEE_SPAN)}
#define MIRROR_MIN_DEPTH_CM ${glslFloat(MIRROR_MIN_DEPTH_CM)}
#define MIRROR_MAX_RANGE_CM ${glslFloat(MIRROR_MAX_RANGE_CM)}
#define MIRROR_DIAPH_LOOK_CM ${glslFloat(MIRROR_DIAPH_LOOK_CM)}
#define MIRROR_REFL_LO ${glslFloat(MIRROR_REFL_LO)}
#define MIRROR_REFL_HI ${glslFloat(MIRROR_REFL_HI)}
#define MIRROR_BASE_LEVEL ${glslFloat(MIRROR_BASE_LEVEL)}
#define MIRROR_ART_GAIN ${glslFloat(MIRROR_ART_GAIN)}
#define MIRROR_THI_FACTOR ${glslFloat(MIRROR_THI_FACTOR)}
#define MIRROR_DECAY_BASE_CM ${glslFloat(MIRROR_DECAY_BASE_CM)}
#define MIRROR_PERI_BASE_SHARE ${glslFloat(MIRROR_PERI_BASE_SHARE)}
#define T_NONE ${Tissue.None}
#define T_SKIN ${Tissue.Skin}
#define T_PERI ${Tissue.Pericardium}
#define T_LUNG ${Tissue.Lung}
#define S_LV_CAV ${Structure.LvCavity}
#define S_PAP ${Structure.PapillaryMuscle}
#define S_EFFUSION ${Structure.PericardialEffusion}
#define S_IAS ${Structure.InteratrialSeptum}
#define S_RV_PAP ${Structure.RvPapillary}
#define S_DIAPH ${Structure.Diaphragm}
#define S_EPI_FAT ${Structure.EpicardialFat}
#define S_RAA ${Structure.RaAppendage}
#define S_AM_CURTAIN ${Structure.AortomitralCurtain}

// src/simulator/renderer/postprocess/consolePipeline.ts: receiverPulseOverlap
float receiverPulseOverlap(float stepMm, float fwhmMm) {
  float q = stepMm / max(1e-6, fwhmMm);
  return smoothstep(RX_OVERLAP_LO, RX_OVERLAP_HI, exp(-RX_PULSE_EXPONENT * q * q));
}

// src/simulator/renderer/postprocess/consolePipeline.ts: bmodeReceiverEnvelope
float bmodeReceiverEnvelope(float sig, float prev, float next, float noiseRe, float noiseIm, float invDepthGain, float comp, float overlap) {
  float s2 = sig * sig;
  float localPower = (1.0 - 2.0 * RX_AXIAL_WEIGHT) * s2 + RX_AXIAL_WEIGHT * (prev * prev + next * next);
  float knee = RX_HALF_POWER_SNR * NOISE_RMS * NOISE_RMS;
  float confidence = localPower * localPower / (localPower * localPower + knee * knee);
  float rej = REJECT_FLOOR + (1.0 - REJECT_FLOOR) * (s2 / (s2 + REJECT_KNEE_SCALE * NOISE_FLOOR * NOISE_FLOOR));
  float closed = rej * (RX_LOCAL_RESIDUAL + (1.0 - RX_LOCAL_RESIDUAL) * confidence);
  float u = clamp((comp * invDepthGain - RX_RELEASE_START) / (RX_RELEASE_END - RX_RELEASE_START), 0.0, 1.0);
  float release = u * u * (3.0 - 2.0 * u);
  float weight = closed + (1.0 - closed) * release;
  float inputScale = closed * (RX_INPUT_SCALE + (1.0 - RX_INPUT_SCALE) * confidence);
  float inputNoise = inputScale + (RX_OPEN_SCALE - inputScale) * release;
  float invPower = invDepthGain * invDepthGain;
  float tracked = RX_FRONT_POWER * invPower / (RX_REJECT_SHARE + (1.0 - RX_REJECT_SHARE) * invPower);
  float downstream = RX_OUTPUT_POWER / (1.0 + invPower);
  float noisePower = inputNoise * inputNoise + tracked * (1.0 - release) + downstream * invPower;
  float noiseScale = sqrt(noisePower);
  // Strong reflectors retain their own amplitude and axial resolution.
  // The automatic ramp can make deep specular returns bright even at modest
  // input SNR. Limit the diffuse correction in either domain, before user gain.
  float coherentPower = min(RX_COHERENT_SNR * NOISE_RMS * NOISE_RMS, RX_SPECULAR_POWER * invDepthGain * invDepthGain);
  float snr = s2 / max(1e-12, coherentPower);
  float diffuse = 1.0 / (1.0 + snr * snr);
  float echo = sig * weight * (1.0 + RX_RMS_CORRECTION * confidence * diffuse);
  float x = echo + noiseRe * noiseScale;
  float y = noiseIm * noiseScale;
  float meanPower = echo * echo + RX_LOCAL_POWER_SHARE * overlap * diffuse * weight * weight * (localPower - s2) + noisePower * NOISE_RMS * NOISE_RMS;
  return sqrt(RX_LOOK_SHARE * (x * x + y * y) + (1.0 - RX_LOOK_SHARE) * meanPower) * comp;
}

// src/simulator/renderer/postprocess/consolePipeline.ts: bmodeToe
float bmodeToe(float y, float borderFraction, float rangeLeftCm) {
  if (y >= 0.24) return y;
  float level = y < 0.04 ? 0.04 / (2.0 - y / 0.04) : y;
  float coverage = 0.5 + 0.5 * smoothstep(0.0, 1.0, min(borderFraction / 0.015, rangeLeftCm / 0.3));
  return level * (coverage + (1.0 - coverage) * smoothstep(0.13, 0.24, level));
}

// src/simulator/renderer/postprocess/consolePipeline.ts: softKneeCompress
float softKneeCompress(float y) {
  if (y <= 0.0) return 0.0;
  if (y <= LOG_KNEE_START) return y;
  float w = LOG_KNEE_SPAN;
  if (y >= LOG_KNEE_START + w) return 1.0;
  float h = 1.0 - LOG_KNEE_START;
  float m = w / h;
  float t = (y - LOG_KNEE_START) / w;
  return LOG_KNEE_START + h * t * (m + (3.0 - 2.0 * m) * t + (m - 2.0) * t * t);
}

// src/simulator/renderer/postprocess/consolePipeline.ts: isCardiacInteriorStructure
bool isCardiacInteriorStructure(int st) {
  return (st >= S_LV_CAV && st <= S_PAP) ||
    st == S_EFFUSION ||
    (st >= S_IAS && st <= S_RV_PAP) ||
    st == S_EPI_FAT ||
    st == S_RAA ||
    st == S_AM_CURTAIN;
}

// src/simulator/renderer/postprocess/consolePipeline.ts: mirrorEchoWeight
float mirrorEchoWeight(float distCm, float localRefl, float mirrorTrans, float isAirMirror, float mirrorArt, float harm) {
  if (distCm <= 0.0 || distCm >= MIRROR_MAX_RANGE_CM) return 0.0;
  float r = clamp((localRefl - MIRROR_REFL_LO) / (MIRROR_REFL_HI - MIRROR_REFL_LO), 0.0, 1.0);
  float sRefl = r * r * (3.0 - 2.0 * r);
  float t = clamp((mirrorTrans - 0.001) / 0.012, 0.0, 1.0);
  float sTrans = t * t * (3.0 - 2.0 * t);
  float art = clamp(mirrorArt, 0.0, 1.0);
  float harmScale = harm > 0.5 ? MIRROR_THI_FACTOR : 1.0;
  float base = MIRROR_BASE_LEVEL * harmScale * (isAirMirror > 0.5 ? 1.0 : MIRROR_PERI_BASE_SHARE);
  float gain = base + MIRROR_ART_GAIN * art;
  float decayCm = MIRROR_DECAY_BASE_CM + 2.5 * art;
  float fade = clamp((MIRROR_MAX_RANGE_CM - distCm) / 1.0, 0.0, 1.0);
  return gain * sRefl * sTrans * fade * exp(-distCm / decayCm);
}

// src/simulator/renderer/postprocess/consolePipeline.ts: mirrorEnvelope
float mirrorEnvelope(float direct, float source, float sourceTr, float mirrorTr, float weight, int sourceTissue) {
  if (sourceTissue == T_NONE || sourceTissue == T_SKIN || sourceTissue == T_LUNG ||
      !(sourceTr > 0.0) || !(mirrorTr > 0.0) || !(weight > 0.0)) return direct;
  float segment = min(1.0, mirrorTr / sourceTr);
  float reflected = source * weight * segment * segment;
  return sqrt(direct * direct + reflected * reflected);
}

int mirrorInterfaceAir(int li, int k, int diaphLook) {
  vec4 idK = texelFetch(uIds, ivec2(k, li), 0);
  vec4 idNext = texelFetch(uIds, ivec2(k + 1, li), 0);
  int stK = int(idK.r * 255.0 + 0.5);
  int tiK = int(idK.g * 255.0 + 0.5);
  int stNext = int(idNext.r * 255.0 + 0.5);
  int tiNext = int(idNext.g * 255.0 + 0.5);
  if (tiK == T_PERI && tiNext != T_PERI && tiNext != T_LUNG && !isCardiacInteriorStructure(stNext)) {
    return 0;
  }
  if (stK == S_DIAPH && stNext != S_DIAPH) {
    int hi = min(uSamples - 1, k + diaphLook);
    for (int j = k + 1; j <= hi; j++) {
      int tiJ = int(texelFetch(uIds, ivec2(j, li), 0).g * 255.0 + 0.5);
      if (tiJ == T_LUNG) return 1;
    }
  }
  if (tiK == T_LUNG) {
    int tiPrev = int(texelFetch(uIds, ivec2(k - 1, li), 0).g * 255.0 + 0.5);
    if (tiPrev != T_LUNG) {
      int lo = max(0, k - diaphLook);
      for (int j = k - 1; j >= lo; j--) {
        int stJ = int(texelFetch(uIds, ivec2(j, li), 0).r * 255.0 + 0.5);
        if (stJ == S_DIAPH) return -1;
      }
      return 1;
    }
  }
  return -1;
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  float amp = texelFetch(uEnv, ivec2(si, li), 0).r;
  float compSi = texelFetch(uComp, ivec2(si, 0), 0).r;
  float dr = uDepthCm / float(uSamples);
  int minSi = int(floor(MIRROR_MIN_DEPTH_CM / dr));
  int stSi = int(texelFetch(uIds, ivec2(si, li), 0).r * 255.0 + 0.5);
  if (si > minSi && !isCardiacInteriorStructure(stSi)) {
    int maxSpan = int(ceil(MIRROR_MAX_RANGE_CM / dr));
    int diaphLook = max(2, int(floor(MIRROR_DIAPH_LOOK_CM / dr + 0.5)));
    int mirrorK = -1;
    float mirrorAir = 0.0;
    for (int step = 1; step <= maxSpan; step++) {
      int k = si - step;
      if (k < minSi || k < 1 || k + 1 >= uSamples) break;
      int mAir = mirrorInterfaceAir(li, k, diaphLook);
      if (mAir >= 0) {
        mirrorK = k;
        mirrorAir = float(mAir);
        break;
      }
    }
    if (mirrorK >= 0) {
      int src = 2 * mirrorK - si;
      if (src >= 0) {
        vec2 ePrev = texelFetch(uEnv, ivec2(mirrorK - 1, li), 0).rg;
        vec2 eCur = texelFetch(uEnv, ivec2(mirrorK, li), 0).rg;
        float eNext = texelFetch(uEnv, ivec2(mirrorK + 1, li), 0).r;
        float peakAmp = max(ePrev.r, max(eCur.r, eNext));
        float trK = max(eCur.g, ePrev.g);
        float localRefl = peakAmp / max(trK, 1e-4);
        float wMir = mirrorEchoWeight(float(si - mirrorK) * dr, localRefl, trK, mirrorAir, uMirror, uHarm);
        if (wMir > 0.0) {
          vec2 srcEcho = texelFetch(uEnv, ivec2(src, li), 0).rg;
          int srcTissue = int(texelFetch(uIds, ivec2(src, li), 0).g * 255.0 + 0.5);
          amp = mirrorEnvelope(amp, srcEcho.r, srcEcho.g, trK, wMir, srcTissue);
        }
      }
    }
  }
  vec4 nz = texelFetch(uNoise, ivec2(si, li), 0);
  float prev = texelFetch(uEnv, ivec2(max(0, si - 1), li), 0).r;
  float next = texelFetch(uEnv, ivec2(min(uSamples - 1, si + 1), li), 0).r;
  float invDepthGain = texelFetch(uComp, ivec2(si, 1), 0).r;
  float a = bmodeReceiverEnvelope(amp * uTxGain, prev * uTxGain, next * uTxGain,
                                  nz.r, nz.b, invDepthGain, compSi, receiverPulseOverlap(10.0 * dr, uPulseFwhmMm));
  float db = 20.0 * log(a + LOG_FLOOR) * 0.4342944819032518 - REF_DB;
  // as applyConsole: the range spans uDynRange about DR_PIVOT_DB (mid grey); at 70 dB the offset is exactly 70
  float lines = float(textureSize(uEnv, 0).y);
  float border = min(float(li) + 0.5, lines - float(li) - 0.5) / lines;
  float level = (db + (0.5 * uDynRange - DR_PIVOT_DB)) / uDynRange;
  float y = softKneeCompress(bmodeToe(level, border, (float(uSamples - si) - 0.5) * dr));
  outLog = vec4(y, 0.0, 0.0, 1.0);
}
`;

/** Console pass 1b: 2-scale structure-oriented anisotropic speckle reduction (SRI) into R32F. */
export const GLSL_SRI_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;    // log pass: compressed level 0..1 (r)
uniform int uSamples;
uniform int uLines;
uniform float uSri;        // structure-oriented anisotropic speckle reduction 0..1
layout(location = 0) out vec4 outSri;
${sriDefinesGlsl()}

float logAt(int si, int li) {
  return texelFetch(uLog, ivec2(si, li), 0).r;
}

void sriHomogAdd(float v, float cc, inout float wSum, inout float vSum) {
  float w = exp(-(v - cc) * (v - cc) * SRI_INV_2_HOMOG_SIGMA2);
  wSum += w;
  vSum += w * v;
}

float sriAt(int si, int li, float strength) {
  float cc = logAt(si, li);
  if (!(strength > 0.0) || si <= 0 || si >= uSamples - 1 || li <= 0 || li >= uLines - 1) return cc;
  strength = min(1.0, strength);
  float nw = logAt(si - 1, li - 1);
  float nn = logAt(si, li - 1);
  float ne = logAt(si + 1, li - 1);
  float ww = logAt(si - 1, li);
  float ee = logAt(si + 1, li);
  float sw = logAt(si - 1, li + 1);
  float ss = logAt(si, li + 1);
  float se = logAt(si + 1, li + 1);

  // 4-quadrant 2×2 structure tensor J = Σ ∇q ∇qᵀ (preserves thin bright leaflets/endocardium without Sobel cancellation)
  float ds0 = 0.5 * (nn - nw + cc - ww), dl0 = 0.5 * (ww - nw + cc - nn);
  float ds1 = 0.5 * (ne - nn + ee - cc), dl1 = 0.5 * (cc - nn + ee - ne);
  float ds2 = 0.5 * (cc - ww + ss - sw), dl2 = 0.5 * (sw - ww + ss - cc);
  float ds3 = 0.5 * (ee - cc + se - ss), dl3 = 0.5 * (ss - cc + se - ee);
  float jss = ds0 * ds0 + ds1 * ds1 + ds2 * ds2 + ds3 * ds3;
  float jll = dl0 * dl0 + dl1 * dl1 + dl2 * dl2 + dl3 * dl3;
  float jsl = ds0 * dl0 + ds1 * dl1 + ds2 * dl2 + ds3 * dl3;

  bool hasCoarse = si >= 2 && si < uSamples - 2 && li >= 2 && li < uLines - 2;
  float nw2 = 0.0, nn2 = 0.0, ne2 = 0.0, ww2 = 0.0, ee2 = 0.0, sw2 = 0.0, ss2 = 0.0, se2 = 0.0;
  if (hasCoarse) {
    nw2 = logAt(si - 2, li - 2);
    nn2 = logAt(si, li - 2);
    ne2 = logAt(si + 2, li - 2);
    ww2 = logAt(si - 2, li);
    ee2 = logAt(si + 2, li);
    sw2 = logAt(si - 2, li + 2);
    ss2 = logAt(si, li + 2);
    se2 = logAt(si + 2, li + 2);
    float cds0 = 0.5 * (nn2 - nw2 + cc - ww2), cdl0 = 0.5 * (ww2 - nw2 + cc - nn2);
    float cds1 = 0.5 * (ne2 - nn2 + ee2 - cc), cdl1 = 0.5 * (cc - nn2 + ee2 - ne2);
    float cds2 = 0.5 * (cc - ww2 + ss2 - sw2), cdl2 = 0.5 * (sw2 - ww2 + ss2 - cc);
    float cds3 = 0.5 * (ee2 - cc + se2 - ss2), cdl3 = 0.5 * (ss2 - cc + se2 - ee2);
    jss = 0.65 * jss + 0.35 * (cds0 * cds0 + cds1 * cds1 + cds2 * cds2 + cds3 * cds3);
    jll = 0.65 * jll + 0.35 * (cdl0 * cdl0 + cdl1 * cdl1 + cdl2 * cdl2 + cdl3 * cdl3);
    jsl = 0.65 * jsl + 0.35 * (cds0 * cdl0 + cds1 * cdl1 + cds2 * cdl2 + cds3 * cdl3);
  }

  float tr = jss + jll;
  float diff = jss - jll;
  float rad = length(vec2(diff, 2.0 * jsl));
  float coh = rad / (tr + SRI_TENSOR_EPS);
  float mag = 4.0 * sqrt(rad);
  float energyConf = min(1.0, mag / SRI_EDGE_REF);
  float edgeConf = energyConf * (0.15 + 0.85 * coh * coh);
  vec2 nrm = vec2(1.0, 0.0);
  if (rad > 1e-8) {
    float c2 = diff / rad;
    nrm = vec2(sqrt(max(0.0, 0.5 * (1.0 + c2))), (jsl < 0.0 ? -1.0 : 1.0) * sqrt(max(0.0, 0.5 * (1.0 - c2))));
  }
  vec2 tng = vec2(-nrm.y, nrm.x);

  float wt0 = tng.x * tng.x; wt0 *= wt0;
  float wt1 = tng.y * tng.y; wt1 *= wt1;
  float dT2 = (tng.x + tng.y) * 0.7071067811865476; float wt2 = dT2 * dT2; wt2 *= wt2;
  float dT3 = (tng.x - tng.y) * 0.7071067811865476; float wt3 = dT3 * dT3; wt3 *= wt3;

  float wn0 = nrm.x * nrm.x; wn0 *= wn0;
  float wn1 = nrm.y * nrm.y; wn1 *= wn1;
  float dN2 = (nrm.x + nrm.y) * 0.7071067811865476; float wn2 = dN2 * dN2; wn2 *= wn2;
  float dN3 = (nrm.x - nrm.y) * 0.7071067811865476; float wn3 = dN3 * dN3; wn3 *= wn3;

  float dirScale = 0.2 + 0.8 * edgeConf;
  float isoFloor = SRI_ISO_FLOOR * (1.0 - edgeConf);
  float g0 = wt0 * dirScale + isoFloor;
  float g1 = wt1 * dirScale + isoFloor;
  float g2 = wt2 * dirScale + isoFloor;
  float g3 = wt3 * dirScale + isoFloor;

  float we  = g0 * exp(-(ee - cc) * (ee - cc) * SRI_INV_2_SIGMA2);
  float w_w = g0 * exp(-(ww - cc) * (ww - cc) * SRI_INV_2_SIGMA2);
  float ws  = g1 * exp(-(ss - cc) * (ss - cc) * SRI_INV_2_SIGMA2);
  float wn  = g1 * exp(-(nn - cc) * (nn - cc) * SRI_INV_2_SIGMA2);
  float wse = g2 * exp(-(se - cc) * (se - cc) * SRI_INV_2_SIGMA2);
  float wnw = g2 * exp(-(nw - cc) * (nw - cc) * SRI_INV_2_SIGMA2);
  float wne = g3 * exp(-(ne - cc) * (ne - cc) * SRI_INV_2_SIGMA2);
  float wsw = g3 * exp(-(sw - cc) * (sw - cc) * SRI_INV_2_SIGMA2);

  float tangW1 = we + w_w + ws + wn + wse + wnw + wne + wsw + SRI_CENTER_WEIGHT;
  float tangMean = (we * ee + w_w * ww + ws * ss + wn * nn + wse * se + wnw * nw + wne * ne + wsw * sw + SRI_CENTER_WEIGHT * cc) / tangW1;

  float normW = 2.0 * (wn0 + wn1 + wn2 + wn3);
  float normMean = normW > 1e-6 ? (wn0 * (ee + ww) + wn1 * (ss + nn) + wn2 * (se + nw) + wn3 * (ne + sw)) / normW : cc;

  if (hasCoarse) {
    we  = g0 * exp(-(ee2 - cc) * (ee2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    w_w = g0 * exp(-(ww2 - cc) * (ww2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    ws  = g1 * exp(-(ss2 - cc) * (ss2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    wn  = g1 * exp(-(nn2 - cc) * (nn2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    wse = g2 * exp(-(se2 - cc) * (se2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    wnw = g2 * exp(-(nw2 - cc) * (nw2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    wne = g3 * exp(-(ne2 - cc) * (ne2 - cc) * SRI_INV_2_COARSE_SIGMA2);
    wsw = g3 * exp(-(sw2 - cc) * (sw2 - cc) * SRI_INV_2_COARSE_SIGMA2);

    float tangW2 = we + w_w + ws + wn + wse + wnw + wne + wsw + SRI_CENTER_WEIGHT;
    float tangMean2 = (we * ee2 + w_w * ww2 + ws * ss2 + wn * nn2 + wse * se2 + wnw * nw2 + wne * ne2 + wsw * sw2 + SRI_CENTER_WEIGHT * cc) / tangW2;
    tangMean = (1.0 - SRI_COARSE_SHARE) * tangMean + SRI_COARSE_SHARE * tangMean2;

    float loC = cc - 0.28, hiC = cc + 0.28;
    float normMean2 = normW > 1e-6
      ? (wn0 * (clamp(ee2, loC, hiC) + clamp(ww2, loC, hiC)) +
         wn1 * (clamp(ss2, loC, hiC) + clamp(nn2, loC, hiC)) +
         wn2 * (clamp(se2, loC, hiC) + clamp(nw2, loC, hiC)) +
         wn3 * (clamp(ne2, loC, hiC) + clamp(sw2, loC, hiC))) / normW
      : cc;
    normMean = 0.75 * normMean + 0.25 * normMean2;
  }

  float smoothMix = strength * (SRI_SMOOTH_BASE + SRI_SMOOTH_COH * edgeConf);
  float smoothed = cc + (tangMean - cc) * smoothMix;
  float sharp = (cc - normMean) * (strength * SRI_SHARP_GAIN * (1.0 + SRI_SHARP_COH_BOOST * coh) * edgeConf);
  float y = smoothed + sharp;
  // above the default, the homogeneity term of applySriPolar, over the same 16 neighbours in the same order
  if (hasCoarse && strength > SRI_DEFAULT) {
    float wSum = 1.0, vSum = cc;
    sriHomogAdd(nw, cc, wSum, vSum); sriHomogAdd(nn, cc, wSum, vSum); sriHomogAdd(ne, cc, wSum, vSum);
    sriHomogAdd(ww, cc, wSum, vSum); sriHomogAdd(ee, cc, wSum, vSum); sriHomogAdd(sw, cc, wSum, vSum);
    sriHomogAdd(ss, cc, wSum, vSum); sriHomogAdd(se, cc, wSum, vSum);
    sriHomogAdd(nw2, cc, wSum, vSum); sriHomogAdd(nn2, cc, wSum, vSum); sriHomogAdd(ne2, cc, wSum, vSum);
    sriHomogAdd(ww2, cc, wSum, vSum); sriHomogAdd(ee2, cc, wSum, vSum); sriHomogAdd(sw2, cc, wSum, vSum);
    sriHomogAdd(ss2, cc, wSum, vSum); sriHomogAdd(se2, cc, wSum, vSum);
    float flatness = (1.0 - edgeConf) * (1.0 - edgeConf);
    y += (vSum / wSum - y) * flatness * (strength - SRI_DEFAULT) / (1.0 - SRI_DEFAULT);
  }
  return clamp(y, 0.0, 1.0);
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  outSri = vec4(sriAt(si, li, uSri), 0.0, 0.0, 1.0);
}
`;

/** Console pass 2: noise-gated 2D edge enhancement (on post-SRI or log field) + persistence + grey map. */
export const GLSL_CONSOLE_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uLog;    // Compressed level after optional SRI and R6 detail composition, 0..1 (r)
uniform sampler2D uEnv;    // pass D: transmission (g)
uniform sampler2D uIds;    // pass B ids: structure / 255 (r), tissue / 255 (g)
uniform sampler2D uHist;   // previous console output before the grey map (r)
uniform sampler2D uPath;   // pass L: dead + 0.25 if fluid precedes the sample
uniform int uSamples;
uniform int uLines;
uniform float uEdge;       // edge enhancement strength (edgeEnhance · 0.8)
uniform float uPersist;    // weight of the history (0 without history)
uniform int uGrayMap;      // 0 linear, 1 s-curve, 2 high-contrast, 3 clinical, 4 vivid
layout(location = 0) out vec4 outHist;
layout(location = 1) out vec4 outPacked;
#define TRANS_K ${glslFloat(TRANS_K)}
#define GREY_C ${glslFloat(CLINICAL_GREY_CURVE)}
#define GREY_LOG ${glslFloat(Math.log1p(CLINICAL_GREY_CURVE))}
#define GRAY_LUT_SIZE ${glslFloat(GRAY_LUT_SIZE)}
#define S_CURVE_MIX ${glslFloat(S_CURVE_MIX)}
#define HIGH_CONTRAST_GAMMA ${glslFloat(HIGH_CONTRAST_GAMMA)}
#define VIVID_TOE_LO ${glslFloat(VIVID_TOE_LO)}
#define VIVID_TOE_HI ${glslFloat(VIVID_TOE_HI)}
#define EDGE_GATE_LO ${glslFloat(EDGE_GATE_LO)}
#define EDGE_GATE_HI ${glslFloat(EDGE_GATE_HI)}
#define EDGE_AXIAL_WEIGHT ${glslFloat(EDGE_AXIAL_WEIGHT)}
#define EDGE_LATERAL_WEIGHT ${glslFloat(EDGE_LATERAL_WEIGHT)}
#define EDGE_LAT_NEAR_SCALE ${glslFloat(EDGE_LAT_NEAR_SCALE)}
#define EDGE_LAT_DEPTH_LO ${glslFloat(EDGE_LAT_DEPTH_LO)}
#define EDGE_LAT_DEPTH_HI ${glslFloat(EDGE_LAT_DEPTH_HI)}

// src/simulator/renderer/postprocess/consolePipeline.ts: edgeLateralWeight
float edgeLateralWeight(float uDepth) {
  float latScale = EDGE_LAT_NEAR_SCALE + (1.0 - EDGE_LAT_NEAR_SCALE) * smoothstep(EDGE_LAT_DEPTH_LO, EDGE_LAT_DEPTH_HI, uDepth);
  return EDGE_LATERAL_WEIGHT * latScale;
}

// src/simulator/renderer/postprocess/consolePipeline.ts: clinicalToe
float clinicalToe(float y) {
  return 0.37 + 0.63 * smoothstep(0.03, 0.12, y);
}

float logAt(int si, int li) {
  return texelFetch(uLog, ivec2(si, li), 0).r;
}

// src/simulator/renderer/postprocess/consolePipeline.ts: fluidHighlight
float fluidHighlight(float y) {
  if (y <= 0.94) return y;
  float d = (y - 0.94) / 0.06;
  return 0.94 + 0.06 * d / sqrt(1.0 + d * d);
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  float c = logAt(si, li);
  float y = c;
  if (uEdge > 0.0 && si > 0 && si < uSamples - 1) {
    int liPrev = max(0, li - 1);
    int liNext = min(uLines - 1, li + 1);
    float wl = edgeLateralWeight(float(si) / float(max(1, uSamples - 1)));
    float wa = 0.5 - wl;
    float m = wa * (logAt(si - 1, li) + logAt(si + 1, li))
            + wl * (logAt(si, liPrev) + logAt(si, liNext));
    float gate = smoothstep(EDGE_GATE_LO, EDGE_GATE_HI, c);
    y = max(c + (c - m) * uEdge * gate, 0.0);
  }
  if (y > 0.94) {
    float flags = texelFetch(uPath, ivec2(si, li), 0).r;
    y = fract(flags) > 0.125 ? fluidHighlight(y) : min(1.0, y);
  }
  if (uPersist > 0.0) y = y * (1.0 - uPersist) + texelFetch(uHist, ivec2(si, li), 0).r * uPersist;
  outHist = vec4(y, 0.0, 0.0, 1.0);
  // The CPU samples nonlinear grey curves at the nearest LUT entry.
  float g = uGrayMap == 0 ? y : floor(y * GRAY_LUT_SIZE + 0.5) / GRAY_LUT_SIZE;
  if (uGrayMap == 1) g = g * g * (3.0 - 2.0 * g) * S_CURVE_MIX + g * (1.0 - S_CURVE_MIX);
  else if (uGrayMap == 2) g = pow(g, HIGH_CONTRAST_GAMMA);
  else if (uGrayMap == 3) g = clinicalToe(g) * ((exp(g * GREY_LOG) - 1.0) / GREY_C);
  else if (uGrayMap == 4) {
    float vt = clamp((g - VIVID_TOE_LO) / (VIVID_TOE_HI - VIVID_TOE_LO), 0.0, 1.0);
    float vw = vt * vt * (3.0 - 2.0 * vt);
    float vtoe = g * g;
    g = vtoe + (g - vtoe) * vw;
  }
  vec4 ids = texelFetch(uIds, ivec2(si, li), 0);
  float path = clamp(texelFetch(uEnv, ivec2(si, li), 0).g, 1e-4, 1.0);
  float code = clamp(floor(-log(path) / TRANS_K * 255.0 + 0.5), 0.0, 255.0);
  int delta = int(code) - int(ids.b * 255.0 + 0.5);
  int bank = delta >= 0 ? (delta <= ${DOPPLER_DELTA_MAX} ? delta : ${DOPPLER_ESCAPE})
                        : min(${DOPPLER_ESCAPE}, ${DOPPLER_DELTA_MAX} - delta);
  vec2 banks = vec2((bank & 3) * ${STRUCTURE_STRIDE}, (bank >> 2) * ${TISSUE_STRIDE});
  outPacked = vec4(floor(g * 255.0 + 0.5) / 255.0, ids.rg + banks / 255.0, code / 255.0);
}
`;

export const GLSL_PRESENT_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
uniform sampler2D uPacked;  // console output: grey (r)
uniform usampler2D uLut;    // scanConvert.ts packScanLutTexels, top row first
uniform sampler2D uColor;   // pre-encoded colour phasor per polar sample: (cos(phi), sin(phi), variance, valid)
uniform sampler2D uPolar;   // the LUT's polar coordinates per pixel: r in cm (r), theta in rad (g), top row first
uniform int uHeightPx;
uniform int uLines;
uniform int uSamples;
uniform int uColorOn;
uniform int uTintMap;       // 0 gray, 1 cool-blue, 2 sepia, 3 amber
uniform vec4 uBox;          // rMin, rMax, thetaMin, thetaMax
uniform vec3 uColorMap;     // scale (m/s), show variance (0/1), baselineShift (m/s)
uniform int uColorPalette;  // 0 vivid, 1 classic, 2 variance, 3 ice-fire
out vec4 outColor;
${colorMapDefinesGlsl()}
${tintMapGlsl()}

float greyF(int s, int l) { return floor(texelFetch(uPacked, ivec2(s, l), 0).r * 255.0 + 0.5); }
${colorMapGlsl()}

// The blue byte holds the tissue ID and a transmission delta bank.
int colorTissue(ivec2 cell) {
  return int(texelFetch(uPacked, cell, 0).b * 255.0 + 0.5) % ${TISSUE_STRIDE};
}

void main() {
  int x = int(gl_FragCoord.x);
  int y = uHeightPx - 1 - int(gl_FragCoord.y);
  uvec4 L = texelFetch(uLut, ivec2(x, y), 0);
  if ((L.b & 2048u) == 0u) {
    outColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }
  int l0 = int(L.r);
  int s0 = int(L.g);
  uint lt = L.b & 1023u;
  uint st = L.a & 1023u;
  int dl = int((L.b >> 10u) & 1u);
  int ds = int((L.a >> 10u) & 1u);
  uint covQ = (L.a >> 11u) & 31u;
  float edgeCov = covQ >= 31u ? 1.0 : float(covQ) * (1.0 / 31.0);
  float fl = float(lt) * (1.0 / 1024.0);
  float fs = float(st) * (1.0 / 1024.0);

  // Clamped Catmull-Rom 4x4 bicubic gather matching CPU scanConvertLut
  int maxS = uSamples - 1;
  int maxL = uLines - 1;
  int sm1 = max(0, s0 - 1);
  int s1 = min(maxS, s0 + 1);
  int s2 = min(maxS, s0 + 2);
  int lm1 = max(0, l0 - 1);
  int l1 = min(maxL, l0 + 1);
  int l2 = min(maxL, l0 + 2);

  float fs2 = fs * fs;
  float fs3 = fs2 * fs;
  vec4 ws = vec4(-0.5 * fs + fs2 - 0.5 * fs3, 1.0 - 2.5 * fs2 + 1.5 * fs3, 0.5 * fs + 2.0 * fs2 - 1.5 * fs3, -0.5 * fs2 + 0.5 * fs3);

  float c0 = dot(vec4(greyF(sm1, lm1), greyF(s0, lm1), greyF(s1, lm1), greyF(s2, lm1)), ws);
  float v00 = greyF(s0, l0);
  float v01 = greyF(s1, l0);
  float c1 = dot(vec4(greyF(sm1, l0), v00, v01, greyF(s2, l0)), ws);
  float v10 = greyF(s0, l1);
  float v11 = greyF(s1, l1);
  float c2 = dot(vec4(greyF(sm1, l1), v10, v11, greyF(s2, l1)), ws);
  float c3 = dot(vec4(greyF(sm1, l2), greyF(s0, l2), greyF(s1, l2), greyF(s2, l2)), ws);

  float fl2 = fl * fl;
  float fl3 = fl2 * fl;
  vec4 wl = vec4(-0.5 * fl + fl2 - 0.5 * fl3, 1.0 - 2.5 * fl2 + 1.5 * fl3, 0.5 * fl + 2.0 * fl2 - 1.5 * fl3, -0.5 * fl2 + 0.5 * fl3);
  float lo = min(min(v00, v10), min(v01, v11));
  float hi = max(max(v00, v10), max(v01, v11));
  float g = clamp(dot(vec4(c0, c1, c2, c3), wl), lo, hi);
  vec3 rgb = applyTintMap(g, uTintMap);
  if (covQ < 31u) rgb = floor(rgb * edgeCov + 0.5);
  if (uColorOn == 1) {
    vec2 rt = texelFetch(uPolar, ivec2(x, y), 0).rg;
    if (rt.x >= uBox.x && rt.x <= uBox.y && rt.y >= uBox.z && rt.y <= uBox.w) {
      int cl1 = min(uLines - 1, l0 + dl);
      int cs1 = min(uSamples - 1, s0 + ds);
      vec4 d00 = texelFetch(uColor, ivec2(s0, l0), 0);
      vec4 d10 = texelFetch(uColor, ivec2(s0, cl1), 0);
      vec4 d01 = texelFetch(uColor, ivec2(cs1, l0), 0);
      vec4 d11 = texelFetch(uColor, ivec2(cs1, cl1), 0);
      ivec2 nearest = ivec2(fs >= 0.5 ? cs1 : s0, fl >= 0.5 ? cl1 : l0);
      // The CPU has the rounded display byte for grey and the original
      // polar grey on tinted or antialiased pixels.
      float lum = g;
      if (uTintMap != 0 || covQ < 31u) lum = mix(mix(v00, v10, fl), mix(v01, v11, fl), fs);
      else lum = floor(lum + 0.5);
      int material = colorTissue(nearest);
      float v00 = step(0.5, d00.a);
      float v10 = step(0.5, d10.a);
      float v01 = step(0.5, d01.a);
      float v11 = step(0.5, d11.a);
      float w00 = (1.0 - fl) * (1.0 - fs) * v00;
      float w10 = fl * (1.0 - fs) * v10;
      float w01 = (1.0 - fl) * fs * v01;
      float w11 = fl * fs * v11;
      float wSum = w00 + w10 + w01 + w11;
      if (wSum > COLOR_EDGE_W_LO) {
        vec2 ph = d00.rg * w00 + d10.rg * w10 + d01.rg * w01 + d11.rg * w11;
        float vari = (d00.b * w00 + d10.b * w10 + d01.b * w01 + d11.b * w11) / wSum;
        float p00 = mix(${glslFloat(ST_POW_ALPHA_MIN)}, 1.0, clamp((d00.a - 0.5) * 2.0, 0.0, 1.0));
        float p10 = mix(${glslFloat(ST_POW_ALPHA_MIN)}, 1.0, clamp((d10.a - 0.5) * 2.0, 0.0, 1.0));
        float p01 = mix(${glslFloat(ST_POW_ALPHA_MIN)}, 1.0, clamp((d01.a - 0.5) * 2.0, 0.0, 1.0));
        float p11 = mix(${glslFloat(ST_POW_ALPHA_MIN)}, 1.0, clamp((d11.a - 0.5) * 2.0, 0.0, 1.0));
        float powAlpha = (p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11) / wSum;
        float bt00 = clamp(d00.a - 1.0, 0.0, 1.0);
        float bt10 = clamp(d10.a - 1.0, 0.0, 1.0);
        float bt01 = clamp(d01.a - 1.0, 0.0, 1.0);
        float bt11 = clamp(d11.a - 1.0, 0.0, 1.0);
        float breakthrough = (bt00 * w00 + bt10 * w10 + bt01 * w01 + bt11 * w11) / wSum;
        float scale = max(1e-3, uColorMap.x);
        float baseline = uColorMap.z;
        bool wrap = ph.x < 0.0 && -ph.x < (1.0 - COLOR_WRAP_EPS_RAD) * wSum
                 && abs(ph.y) <= -ph.x * COLOR_WRAP_EPS_RAD;
        float v = wrap ? baseline - scale
                       : baseline + (scale / 3.141592653589793) * ((abs(ph.x) + abs(ph.y) > 1e-12) ? atan(ph.y, ph.x) : 0.0);
        float edgeAlpha = smoothstep(COLOR_EDGE_W_LO, COLOR_EDGE_W_HI, wSum);
        float tissuePrio = 1.0 - smoothstep(COLOR_TISSUE_PRIO_LO, COLOR_TISSUE_PRIO_HI, lum);
        float velAlphaRaw = COLOR_VEL_ALPHA_BASE + (1.0 - COLOR_VEL_ALPHA_BASE) * smoothstep(COLOR_VEL_ALPHA_LO, COLOR_VEL_ALPHA_HI, abs(v) / scale);
        float occupied = wSum * powAlpha;
        float velAlpha = mix(velAlphaRaw, 1.0, smoothstep(0.18, 0.45, vari));
        velAlpha = mix(velAlphaRaw, velAlpha, occupied);
        float bloodFraction = 1.0;
        bool diagSlit = false;
        bool axisSlit = false;
        if (material == ${Tissue.Blood}) {
          int t00 = colorTissue(ivec2(s0, l0)), t10 = colorTissue(ivec2(s0, cl1));
          int t01 = colorTissue(ivec2(cs1, l0)), t11 = colorTissue(ivec2(cs1, cl1));
          bloodFraction =
            (t00 == ${Tissue.Blood} ? (1.0 - fl) * (1.0 - fs) : 0.0) +
            (t10 == ${Tissue.Blood} ? fl * (1.0 - fs) : 0.0) +
            (t01 == ${Tissue.Blood} ? (1.0 - fl) * fs : 0.0) +
            (t11 == ${Tissue.Blood} ? fl * fs : 0.0);
          diagSlit = (v00 * v11 > 0.0 && t00 == ${Tissue.Blood} && t11 == ${Tissue.Blood} && t10 == ${Tissue.Valve} && t01 == ${Tissue.Valve})
            || (v10 * v01 > 0.0 && t10 == ${Tissue.Blood} && t01 == ${Tissue.Blood} && t00 == ${Tissue.Valve} && t11 == ${Tissue.Valve});
          axisSlit = (v00 * v01 > 0.0 && t00 == ${Tissue.Blood} && t01 == ${Tissue.Blood} && t10 == ${Tissue.Valve} && t11 == ${Tissue.Valve})
            || (v10 * v11 > 0.0 && t10 == ${Tissue.Blood} && t11 == ${Tissue.Blood} && t00 == ${Tissue.Valve} && t01 == ${Tissue.Valve})
            || (v00 * v10 > 0.0 && t00 == ${Tissue.Blood} && t10 == ${Tissue.Blood} && t01 == ${Tissue.Valve} && t11 == ${Tissue.Valve})
            || (v01 * v11 > 0.0 && t01 == ${Tissue.Blood} && t11 == ${Tissue.Blood} && t00 == ${Tissue.Valve} && t10 == ${Tissue.Valve});
          if (diagSlit) {
            edgeAlpha = 1.0;
            bloodFraction = 1.0;
          } else if (axisSlit) {
            edgeAlpha = 1.0;
            bloodFraction = max(bloodFraction, 0.84);
          }
          float support = min(1.0, bloodFraction * 1.5) * powAlpha * velAlpha;
          tissuePrio += (1.0 - tissuePrio) * support;
        } else {
          if (texelFetch(uColor, nearest, 0).a <= 1.0) breakthrough = 0.0;
          tissuePrio = 0.0;
        }
        float effTwp = mix(tissuePrio, 1.0, breakthrough);
        float darkT = 1.0 - smoothstep(COLOR_DARK_LUM_LO, COLOR_DARK_LUM_HI, lum);
        float effBlend = COLOR_BLEND + COLOR_DARK_CHROMA_BOOST * darkT;
        if (uColorMap.y > 0.5 && uColorPalette == 0)
          effBlend += (1.0 - effBlend) * 0.5 * smoothstep(0.18, 0.45, vari) * occupied;
        float alpha = effBlend * edgeAlpha * powAlpha * velAlpha * effTwp;
        if (material == ${Tissue.Blood}) {
          float halo = smoothstep(COLOR_TISSUE_PRIO_HI, 185.0, lum);
          alpha += (1.0 - alpha) * 0.9 * halo * smoothstep(0.06, 0.56, alpha);
          float boxDistance = min(min(rt.x - uBox.x, uBox.y - rt.x),
            rt.x * min(rt.y - uBox.z, uBox.w - rt.y));
          float bloodArea = bloodFraction * bloodFraction;
          float slitWeight = diagSlit ? max(wSum, 0.88) : (axisSlit ? max(wSum, 0.76) : wSum);
          alpha *= slitWeight * smoothstep(0.0, 0.10, boxDistance) * (0.2 + 0.8 * bloodArea * bloodArea);
        }
        rgb = floor(colorMap(v, scale, vari, uColorMap.y > 0.5, baseline, uColorPalette) * (alpha * edgeCov) + rgb * (1.0 - alpha) + 0.5);
      }
    }
  }
  outColor = vec4(rgb / 255.0, 1.0);
}
`;
