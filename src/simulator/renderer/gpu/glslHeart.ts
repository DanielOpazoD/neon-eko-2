import { BASAL_ANNULAR_CUFF_CM, LV_CUFF_CM, LV_LONG_TETHER_SHARE } from '@/simulator/anatomy/basalMotion';
import { CHORD_SEGMENTS, CHORD_STRIDE, CHORD_SUPPORT_CM, PAP_AXIS_COUNT, PAP_AXIS_STRIDE, REGISTERED_SEGMENTS } from '@/simulator/anatomy/chordae';
/**
 * GLSL port of `classifyHeart` (heartModel.ts). Mirrors the CPU classifier block by block; the
 * equivalence test (e2e/gpu-equivalence.spec.ts) compares both on the canonical views.
 *
 * Modularized into domain chunks:
 * - `glslHeartConstants.ts` — projected TS anatomical constants & `Sample` struct
 * - `glslHeartValves.ts` — skirts, mitral apparatus, aortic root/cusps, pulmonary cusps, AHA segments
 * - `glslHeartChambers.ts` — LV/RV geometry, aortic extension, pulmonary trunk, veins, coronary sinus
 * - `glslHeart.ts` — `classifyHeart` assembly
 */
import { GLSL_HEART_CONSTANTS } from './glslHeartConstants';
import { GLSL_HEART_VALVES } from './glslHeartValves';
import { GLSL_RV_BAND_RADII } from './glslRvBandRadii';
import { GLSL_HEART_CHAMBERS as chamberSource } from './glslHeartChambers';

// Compose the analytic fields once, before the normal probes and the sac
// call them. A moved or duplicated anchor must fail at shader construction.
function chamberField(source: string, anchor: string, replacement: string) {
  const at = source.indexOf(anchor);
  if (at < 0 || source.lastIndexOf(anchor) !== at) throw new Error(`Ambiguous chamber field: ${anchor}`);
  return source.slice(0, at) + replacement + source.slice(at + anchor.length);
}

const cavalField = `
// The respiratory radius in the texture includes the cardiac pulse.
float cavalRadius() {
  if (FINE_ANATOMY < 0.5 || IVC_R >= 1.16) return IVC_R;
  float congestion = smoothstep(2.9, 3.4, LV_RMAX_ED) * smoothstep(3.4, 3.9, RV_T);
  float recoil = smoothstep(0.40, 0.75, IVC_R) * (1.0 - smoothstep(0.88, 1.0, IVC_R));
  return IVC_R + 0.05 * recoil + 0.68 * congestion * (1.16 - IVC_R);
}
`;
// Keep the same caval lip in the venous and atrial queries.
const cavalLip = chamberField(chamberSource, 'float lenE = 0.72;', 'float lenE = min(0.29, 0.29 * IVC_R);');
const cavalArch = chamberField(cavalLip, '0.08 * sin(3.141592653589793 * tAlong)', '0.05 * sin(3.141592653589793 * tAlong)');
const cavalFold = chamberField(cavalArch, '0.048 - 0.018 * tAlong', '0.028 - 0.018 * tAlong');
const leftField = chamberField(cavalFold, 'float dProf = lvCavitySdf(xEval, yEval, z, n0);', `
  float dProf = lvCavitySdf(xEval, yEval, z, n0);
  if (FINE_ANATOMY > 0.5 && SEPTAL_SHIFT > 0.56 && levelFrac > 0.28 && levelFrac < 0.85) {
    float loadRV = smoothstep(0.56, 0.83, SEPTAL_SHIFT) * smoothstep(0.28, 0.43, levelFrac)
      * (1.0 - smoothstep(0.65, 0.85, levelFrac));
    float oval = lvCavitySdf(x, y, z, n0);
    float plane = -0.8 * x + 0.6 * y - 0.54 * LV_RMAX;
    float w = clamp(0.5 + (plane - oval) / 1.5, 0.0, 1.0);
    dProf += loadRV * (smax(oval, plane, 0.75) - dProf);
    n0 = mix(n0, vec3(-0.8, 0.6, 0.0), loadRV * w);
  }`);
const apicalField = chamberField(leftField, 'crestLoss = tFull - wallT;', `
  crestLoss = tFull - wallT;
  if (FINE_ANATOMY > 0.5) {
    float taper = smoothstep(0.70, 0.86, levelFrac) * (1.0 - smoothstep(0.9, 1.0, levelFrac));
    float edTaper = 0.027 * smoothstep(-0.6, 1.0, x - 0.4 * y);
    wallT *= 1.0 - (edTaper + (0.13 - edTaper) * smoothstep(0.2, 0.9, CONTRACTION)) * (1.0 - smoothstep(1.05, 1.35, LV_IVSD)) * taper;
  }`);
const rightField = chamberField(apicalField, 'rvc = rvCrescent(p, az);', `
  rvc = rvCrescent(p, az);
  float tvPlane = TV_CZ + TVZ, cap = RV_APEX_FRAC * LV_LEN;
  float width = rvc.z - rvc.y;
  if (FINE_ANATOMY > 0.5 && width > 0.0 && p.z > tvPlane && p.z < cap) {
    float level = (p.z - tvPlane) / (cap - tvPlane);
    float material = (p.z - ZANN) / (LV_LEN - ZANN);
    float side = smoothstep(0.0, 0.48, width);
    float loadRV = RV_T > 4.1 ? smoothstep(4.1, 4.9, RV_T) * (1.0 - smoothstep(0.0, 0.5, sin(az))) : 0.0;
    float body = smoothstep(0.2, 0.39, level) * (1.0 - smoothstep(0.47, 0.61, material));
    float apical = smoothstep(0.75, 0.84, material) * (1.0 - smoothstep(0.9, 1.0, level));
    float gain = side * (loadRV * body * 1.3 + apical * (0.05 + 0.24 * CONTRACTION));
    float inset = side * (0.10 * apical + loadRV * body * 0.34);
    if (gain > 0.0) {
      float r = length(p.xy);
      rvc.y -= inset;
      rvc.z += gain;
      rvc.x = max(max(rvc.y - r, r - rvc.z), max(p.z - cap, tvPlane - p.z));
    }
  }`);
const wallFields = chamberField(rightField, 'return smin(dRvU, dRvot, RV_OUTFLOW_BLEND_CM);', `
  float cavity = smin(dRvU, dRvot, RV_OUTFLOW_BLEND_CM);
  if (FINE_ANATOMY > 0.5 && p.y > 0.0 && p.x < 0.0 && p.z > tvPlane && p.z < cap && width > 0.0) {
    float level = (p.z - tvPlane) / (cap - tvPlane);
    float angle = (az - 2.12) / 0.52;
    float anterior = max(0.0, 1.0 - angle * angle);
    float shoulder = smoothstep(0.34, 0.64, level) * (1.0 - smoothstep(0.89, 1.0, level));
    float freeSide = smoothstep(0.0, 0.85, length(p.xy) - rvc.y);
    float gain = smoothstep(0.18, 0.88, CONTRACTION) * anterior * anterior * shoulder * freeSide * smoothstep(0.15, 0.85, width);
    float wall = rvFreeWallNow(RV_FW, CONTRACTION);
    cavity += 0.16 * gain * (1.0 - smoothstep(0.0, wall, cavity));
  }
  if (FINE_ANATOMY > 0.5 && RV_COLLAPSE > 0.0) {
    float axial = (p.z - tvPlane - 0.26 * LV_LEN) / (0.21 * LV_LEN);
    float dent = max(0.0, 1.0 - axial * axial);
    float freeSide = smoothstep(-0.25, 0.55, length(p.xy) - rvc.y);
    cavity += 0.50 * RV_COLLAPSE * dent * dent * freeSide;
  }
  return cavity;`);
const GLSL_HEART_CHAMBERS = cavalField + wallFields
  .replaceAll('IVC_R', 'cavalRadius()')
  // Distinct names allow the base library and the clinical fields to be
  // compiled and evaluated together, including both gradient stencils.
  .replace(/\b(lvWallFields|rvWallFields|lvEpicardialNormal|rvSurfaceNormal|eustachianValveDistance)\b/g, '$1Clinical');

export { GLSL_HEART_CONSTANTS, GLSL_HEART_VALVES, GLSL_HEART_CHAMBERS };

const GLSL_HEART_PROLOGUE = `${GLSL_HEART_CONSTANTS}${GLSL_HEART_VALVES}${GLSL_HEART_CHAMBERS}
${GLSL_RV_BAND_RADII}
// rightVentricle.ts rvMuscles. Apply the fillet to occupied muscle only,
// keeping the chamber labels and the registered geometry unchanged.
void rvMuscles(vec3 p, float az, vec3 rvc, float endo, float cavity, bool wall, inout Sample s) {
  if (p.x >= 0.0 || (wall && endo >= 0.12)) return;
  vec3 a = vec3(P(RVPAP_BASE), P(RVPAP_BASE + 1), P(RVPAP_BASE + 2));
  vec3 b = vec3(P(RVPAP_BASE + 3), P(RVPAP_BASE + 4), P(RVPAP_BASE + 5));
  float ra = P(RVPAP_BASE + 6), rb = P(RVPAP_BASE + 7);
  float rIn = rvc.y, rOut = rvc.z;
  float span = max(0.1, rOut - rIn);
  float r = length(p.xy);
  float fraction = (r - rIn) / span;
  float station = clamp(fraction, 0.0, 1.0);
  float extension = fraction - station;
  float falloff = 1.0 / (1.0 + 8.0 * abs(extension));
  float u = station + extension * falloff;
  float sn = sin(RV_PAP_AZ);
  float y0 = -0.06 + u * (0.06 + rOut * sn);
  float arch = 4.0 * u * (1.0 - u);
  float level = 0.64 + 0.07 * u + 0.022 * arch;
  float z0 = ZANN + (LV_LEN - ZANN) * level;
  float fan = max(0.0, TV_R - 1.7);
  float spread = fan * (1.2 + 0.4 * u);
  float w = 0.39 + 0.26 * u;
  float height = 0.195 + 0.025 * u - 0.024 * arch;
  float thin = 1.0 + 0.75 * spread / w;
  float t = (p.y - y0 - spread) / (w + spread);
  float h = (p.z - z0) / height * thin;
  float rho = length(vec2(t, h));
  float band = 0.18 * (rho - 1.0);
  float pap = sdRoundCone(p, a, b, ra, rb);
  if (!wall && min(band, pap) >= 0.0) return;
  float muscle = smin(band, pap, 0.06);
  float mural = wall ? s.sdf : -endo;
  if (wall && muscle >= 0.08) return;
  float bandShare = 1.0 - smoothstep(0.0, 0.06, band);
  float papShare = (1.0 - bandShare) * (1.0 - smoothstep(0.0, 0.08, pap));
  float bandWeight = clamp(0.5 + (pap - band) / 0.12, 0.0, 1.0);
  vec3 n = vec3(0.0), m = vec3(0.0);
  if (bandWeight > 0.0 || bandShare > 0.0) {
    float dt = -(0.06 + rOut * sn + 0.4 * fan + t * (0.26 + 0.4 * fan)) / (w + spread);
    float dArch = 4.0 - 8.0 * u;
    float dThin = 0.75 * (0.4 * fan * w - 0.26 * spread) / (w * w);
    float dh = -(LV_LEN - ZANN) * (0.07 + 0.022 * dArch) * thin / height
      + h * (dThin / thin - (0.025 - 0.024 * dArch) / height);
    float du = (t * dt + h * dh) * falloff * falloff / span;
    float widthTerm = rOut - rIn > 0.1 ? fraction * du : 0.0;
    float inner = widthTerm - du, outer = -widthTerm - t * u * sn / (w + spread);
    vec4 slopes = rvBandRadiiGradient(az, p.z, rIn, rOut);
    float da = (inner * slopes.x + outer * slopes.z) * rvBandAzSlope(p.x, p.y);
    float dr = du / max(1e-6, r);
    float k = 0.18 / max(1e-6, rho);
    n = k * vec3(dr * p.x - da * p.y, dr * p.y + da * p.x + t / (w + spread),
                 inner * slopes.y + outer * slopes.w + h * thin / height);
    float ri = P(RV_REST_BASE), ro = P(RV_REST_BASE + 1);
    float radial = ri + u * (ro - ri);
    float my = -0.06 + u * (0.06 + ro * sn) + spread + t * (w + spread);
    m = bandShare * vec3(-sqrt(max(0.0, radial * radial - my * my)), my, LV_LEN * level + h * height / thin);
  }
  if (bandWeight < 1.0 || papShare > 0.0) {
    vec3 axis = b - a, v = p - a;
    float len2 = max(1e-12, dot(axis, axis));
    float f = dot(v, axis) / len2;
    vec3 rv = v - axis * f;
    float radius = length(rv), taper = ra - rb;
    float foot = clamp(f - radius * taper / sqrt(max(1e-12, len2 * (len2 - taper * taper))), 0.0, 1.0);
    vec3 g = v - axis * foot;
    float len = length(g);
    float k = len > 1e-6 ? (1.0 - bandWeight) / len : 0.0;
    n = n * bandWeight + k * g;
    if (papShare > 0.0) {
      vec3 root = vec3(P(RV_REST_BASE + 2), P(RV_REST_BASE + 3), P(RV_REST_BASE + 4));
      vec3 ed = vec3(P(RV_REST_BASE + 5), P(RV_REST_BASE + 6), P(RV_REST_BASE + 7)) - root;
      float al = sqrt(len2), bl = length(ed);
      float ar = length(axis.yz), br = length(ed.yz);
      float scale = (0.42 * 0.9) / ra;
      float side = scale * (axis.y * v.z - axis.z * v.y) / ar;
      float forward = scale * rv.x * al / ar;
      float station = clamp(f, 0.0, 1.0);
      float along = station + (f - station) * scale * al / bl;
      m += papShare * (root + along * ed + vec3(forward * br / bl,
        -side * ed.z / br - forward * ed.x * ed.y / (br * bl),
        side * ed.y / br - forward * ed.x * ed.z / (br * bl)));
    }
  }
  float keep = wall ? 1.0 - smoothstep(0.02, 0.12, endo) : 1.0;
  float weight = keep * clamp(0.5 + (mural - muscle) / 0.16, 0.0, 1.0);
  if (weight < 1.0) {
    if (!wall) s.n = rvSurfaceNormalClinical(p, endo == cavity ? -1.0 : 0.0, s.n);
    n = n * weight + s.n * (1.0 - weight);
  }
  float len = length(n);
  if (len <= 1e-6) n = vec3(0.0, 1.0, 0.0);
  float d = smin(muscle, mural, 0.08);
  if (wall) {
    float wWall = 1.0 - keep * (bandShare + papShare);
    s.myo.m = wWall * s.myo.m + keep * m;
    s.m = wWall * s.m + keep * m;
    s.sdf += keep * (d - s.sdf);
    s.n = n / (len > 1e-6 ? len : 1.0);
  } else {
    setSample(s, T_MYO, d, n, m, 0.0, band < 0.0 ? S_MOD_BAND : S_RV_PAP);
  }
}

float tricuspidRingDistance(vec3 p, vec3 center) {
  vec2 dq = p.xy - center.xy;
  float phi = dot(dq, dq) > 1e-12 ? atan(dq.y, dq.x) : 0.0;
  return sdTorusZ(vec3(center.xy + dq * tvWarpScale(dq), p.z - annulusOffset(phi, TVS_SADDLE_PHI, TVS_SADDLE, TVS_TILTC, TVS_TILTS, TVS_LIFT)), center, TV_RING_R,
                  0.09 * (1.0 + (0.16 - 0.13 * TVS_CLOSED) * clamp(-dq.x / TV_RING_R, 0.0, 1.0)));
}
float laEllipsoidZ(float z, float cz, float rz) {
  float w = clamp((cz - z) / rz, 0.0, 1.0);
  return z + rz * LA_ROOF_SHOULDER * w * w * (1.0 - w);
}
// atriaVessels.ts, used by the lumen, ostial fillet and wall normal queries.
float venousSegmentDistance(vec3 p, float r, bool hepatic, out vec3 n) {
  vec3 ia = vec3(IVC_AX, IVC_AY, IVC_AZ), ib = vec3(IVC_BX, IVC_BY, IVC_BZ);
  vec3 ha = vec3(HV_AX, HV_AY, HV_AZ), hb = vec3(HV_BX, HV_BY, HV_BZ);
  vec3 uAxis = hepatic ? hb - ha : ib - ia;
  vec3 vAxis = hepatic ? ib - ia : hb - ha;
  vec3 pa = p - (hepatic ? ha : ia);
  float uu = dot(uAxis, uAxis);
  vec3 bow = vAxis - uAxis * (dot(uAxis, vAxis) / uu);
  float axial = dot(pa, uAxis) / uu;
  float h = clamp(axial, 0.0, hepatic ? 1.54 : 1.82);
  float t = min(1.0, h * (hepatic ? 1.0 : 4.0));
  float flare = 1.0 - t * t * (3.0 - 2.0 * t);
  float span = hepatic ? 1.04 : 1.17;
  float v = clamp((h - (hepatic ? 0.5 : 0.65)) / span, 0.0, 1.0);
  float turn = v * v * (3.0 - 2.0 * v);
  float lift = -0.055 * r;
  float dr = hepatic ? 0.06 : 0.12 * r;
  float taper = hepatic ? max(0.30 * r, r - 0.32) : 0.11 * r;
  float bend = hepatic ? -0.02 * (1.0 - flare) + 0.02 * turn : lift * flare - 0.18 * turn;
  vec3 d = pa - h * uAxis - bend * bow;
  float len = length(d);
  float df = (hepatic ? 6.0 : 24.0) * t * (1.0 - t);
  float dv = 6.0 * v * (1.0 - v) / span;
  float dbDh = hepatic ? -0.02 * df + 0.02 * dv : -lift * df - 0.18 * dv;
  float drDh = dr * df + taper * dv;
  float slope = (drDh * len - dbDh * dot(d, bow)) / uu;
  n = d + slope * uAxis;
  return len - r - dr * flare + taper * turn;
}
bool classifyInferiorCava(vec3 p, float dIvc, inout Sample s) {
    float rIvc = cavalRadius();
    float wall = FINE_ANATOMY > 0.5 ? 0.12 + 0.04 * (1.0 - smoothstep(0.55, 0.8, rIvc)) : 0.12;
    float rHv = FINE_ANATOMY > 0.5 ? min(0.54, max(0.32, 0.50 * rIvc)) : min(0.40, max(0.24, 0.56 * rIvc));
    vec3 nHepatic;
    float dHv = FINE_ANATOMY > 0.5 ? venousSegmentDistance(p, rHv, true, nHepatic) : LA_FREE_WALL_CURVE < 0.5
      ? sdCapsule(p, vec3(HV_AX, HV_AY, HV_AZ), vec3(HV_BX, HV_BY, HV_BZ), 0.4)
      : sdRoundCone(p, vec3(HV_AX, HV_AY, HV_AZ), vec3(HV_BX, HV_BY, HV_BZ), 0.45, 0.35);
      float dCavaJoin = FINE_ANATOMY > 0.5 ? hepaticConfluence(dIvc, dHv)
        : LA_FREE_WALL_CURVE < 0.5 ? min(dIvc, dHv) : smin(dIvc, dHv, 0.16);
      if (FINE_ANATOMY > 0.5 && dCavaJoin >= 0.0 && abs(dIvc - dHv) < 0.58 + wall) {
        float outer = hepaticConfluence(dIvc - wall, dHv - 0.03);
        if (outer >= 0.0) return false;
        bool inner = dCavaJoin < -outer;
        float delta = dIvc - dHv - (inner ? 0.0 : wall - 0.03);
        float w = clamp(0.5 + delta / 1.16, 0.0, 1.0);
        vec3 ni;
        venousSegmentDistance(p, rIvc, false, ni);
        vec3 grad = normalize(ni) * (1.0 - w) + normalize(nHepatic) * w;
        setSample(s, delta <= 0.0 ? T_VESSEL : T_LIVER, max(-dCavaJoin, outer),
          grad * (inner ? -1.0 : 1.0), p, 0.0, delta <= 0.0 ? S_IVC : S_HV);
        return true;
      }
      bool inHvConfluence = LA_FREE_WALL_CURVE >= 0.5 && dCavaJoin < 0.0 && dIvc >= 0.0 && dHv >= 0.0;
      if (dIvc < 0.0 || (dIvc < wall && dHv >= 0.0 && !inHvConfluence)) {
        if (LA_FREE_WALL_CURVE >= 0.5 && dIvc < 0.0) {
          vec3 nEust;
          float memEust;
          float dEust = eustachianValveDistanceClinical(p, nEust, memEust);
          if (dEust < 0.0) {
            setSample(s, T_VALVE, dEust, nEust, p, 0.0, S_RA_WALL);
            s.membraneCm = memEust;
            return true;
          }
        }
        vec3 ivcA = vec3(IVC_AX, IVC_AY, IVC_AZ);
        vec3 ivcB = vec3(IVC_BX, IVC_BY, IVC_BZ);
        vec3 ivcC = ivcB + vec3(IVC_HEPATIC_X, IVC_HEPATIC_Y, IVC_HEPATIC_Z);
        vec3 nIvc;
        if (FINE_ANATOMY > 0.5) venousSegmentDistance(p, rIvc, false, nIvc);
        else nIvc = sdCapsule(p, ivcA, ivcB, 0.0) <= sdCapsule(p, ivcB, ivcC, 0.0)
          ? capsuleNormal(p, ivcA, ivcB, vec3(0.0, 0.0, 1.0))
          : capsuleNormal(p, ivcB, ivcC, vec3(0.0, 0.0, 1.0));
        if (dIvc < 0.0) { setSample(s, T_BLOOD, dIvc, nIvc, p, 0.0, S_IVC); return true; }
        setSample(s, T_VESSEL, -min(dIvc, wall - dIvc), nIvc, p, 0.0, S_IVC);
        return true;
      }
      if (dHv < 0.03 || inHvConfluence) {
        vec3 nHv = FINE_ANATOMY > 0.5 ? nHepatic : capsuleNormal(p, vec3(HV_AX, HV_AY, HV_AZ), vec3(HV_BX, HV_BY, HV_BZ), vec3(0.0, 0.0, 1.0));
        if (dHv < 0.0 || inHvConfluence) { setSample(s, T_BLOOD, min(dHv, dCavaJoin), nHv, p, 0.0, S_HV); return true; }
        setSample(s, T_LIVER, -min(dHv, 0.03 - dHv), nHv, p, 0.0, S_HV);
        return true;
      }
  return false;
}
`;

// Keep the order of the CPU classifier in the source. The shared atrial fields
// must be declared before the classifier calls them in the assembled shader.
const GLSL_BEFORE_ATRIA = /* glsl */ `
bool classifyHeart(vec3 p0, out Sample s) {
  s.mineralFraction = 0.0;
  s.segment = 0; s.scar = 0.0; s.membraneCm = 0.0; s.isLaaWall = false;
  s.thinCm = 0.0;
  s.sdf = FAR_FROM_HEART_CM;
  if (classifyAorticExtension(p0, s)) return true;
  float vascularDistance = s.sdf;
  // the point after the swing, the bounding sphere and the posterior column, which classify.ts computes before its
  // blocks (cpuGpuParity.test.ts runs both)
  // src/simulator/anatomy/classify.ts: classifyChambers
  vec3 p = vec3(p0.x - SWING_X, p0.y, p0.z);
  float x = p.x, y = p.y, z = p.z;
  vec3 bd = p - vec3(BOUND_CX, BOUND_CY, BOUND_CZ);
  if (dot(bd, bd) > BOUND_R * BOUND_R) { s.sdf = vascularDistance; return false; }
  // the descending aorta and the vertebral body, which the heart yields to (decision 273)
  float colDist = posteriorColumnDistance(p0.x, p0.y, p0.z, COL_UX, COL_UY, COL_UZ, COL_AX, COL_AY, COL_AZ, COL_SX, COL_SY, COL_SZ, LA_PNX, LA_PNY, LA_PNZ);
  float zAnn = ZANN;
  // end of classifyChambers

  // ---------- aortic root coordinates ----------
  // src/simulator/anatomy/classify/root.ts: rootCoordinates
  float rootT = -99.0, rootRr = 0.0, rootR = 0.0, rootPhi = 0.0;
  vec3 rootQ = vec3(0.0);
  vec3 avC = vec3(AV_CX, AV_CY, AV_CZ);
  vec3 ax = vec3(AV_AXX, AV_AXY, AV_AXZ);
  {
    float czz = avC.z + zAnn * ROOT_EXCURSION;
    vec3 d = vec3(x - avC.x, y - avC.y, z - czz);
    float t = dot(d, ax);
    if (t > -1.6 && t < AO_ROOT_END) {
      float bend = rootBend(t);
      rootQ = d - ax * t - vec3(AV_BX, AV_BY, AV_BZ) * bend;
      rootRr = length(rootQ);
      rootT = t;
      float ey = dot(rootQ, vec3(AV_E2X, AV_E2Y, AV_E2Z));
      float ex = dot(rootQ, vec3(AV_E1X, AV_E1Y, AV_E1Z));
      rootPhi = FINE_ANATOMY > 0.5 ? fastAtan2(ey, ex) : atan(ey, ex);
      rootR = rootRadiusAt(t, rootPhi);
    }
  }
  float rootCuspR = rootR;
  if (rootT > -1.6 && FINE_ANATOMY > 0.5) rootR += aorticWallOffsetCm(AV_R, SINUS_R, CUSP_COUNT, rootT, rootPhi);
  bool inRootLumen = rootT >= -0.05 && rootRr < rootR;
  bool inOutflowLumen = rootT > -1.6 && rootRr < rootR;
  // end of rootCoordinates

  // ---------- valves ----------
  // src/simulator/anatomy/classify/valves.ts: classifyValves
  {
  s.thinCm = 0.0;
  s.sheetGap = SHEET_MARGIN_CM;
  s.cordMask = 0;
  {
    float dM, fr, qM, padding;
    int lf;
    vec3 nM;
    vec2 inset;
    float t = mitralDistance(p, dM, fr, lf, qM, nM, inset, padding);
    nearSheet(s, dM - (t - padding), t - padding, nM);
    if (dM < t) {
      s.thinCm = 2.0 * (t - padding);
      s.sheetGap = dM - (t - padding);
      // Speckle follows the unloaded material even as SAM stretches the open profile.
      float fibreLength = lf == 0 ? MVL_A_REST_CM : MVL_P_REST_CM;
      vec2 hinge = vec2(MV_CX, MV_CY) + (p.xy - vec2(MVL_CX, MVL_CY) - inset) * (MV_R / MVL_R);
      float calcium = mitralLeafletCalcium(MV_CALC, fr, float(lf), MV_CALC_BASAL, qM);
      setSample(s, T_VALVE, dM - t, nM, vec3(hinge, fibreLength * fr), calcium, lf == 0 ? S_MV_ANT : S_MV_POST);
      if (MV_CALC > 0.0) {
        float core = padding > 0.0 ? smoothstep(0.0, 2.0 * padding, t - dM) : 1.0;
        if (MV_CALC_BASAL <= 0.5) {
          s.mineralFraction = 0.85 * MV_CALC * core * mitralCalciumPatch(fr, qM, float(lf));
        } else if (lf == 1) {
          float bf = clamp((fr - 0.08) / 0.40, 0.0, 1.0);
          float basalPatch = 1.0 - bf * bf * (3.0 - 2.0 * bf);
          float aq = clamp((abs(qM) - 0.55) / 0.40, 0.0, 1.0);
          float basalArc = 1.0 - aq * aq * (3.0 - 2.0 * aq);
          s.mineralFraction = min(1.0, 1.15 * MV_CALC * core * basalPatch * basalArc);
        }
      }
      return true;
    }
  }
  float sweep = CUSP_COUNT == 3.0 && rootT > 0.0 && rootRr < AV_R && LA_FREE_WALL_CURVE > 0.5
    ? aorticLunuleSweep(rootRr / AV_R, AVC_OPEN, aorticStiffness(CUSP_T)) : 0.0;
  float cuspPhi = rootPhi - sweep;
  if (rootT > -0.5 && rootRr < rootCuspR + 0.02) {
    float dA, frA, signedOutA, aqA;
    vec2 nA, rest;
    float hA = aorticCuspDistance(rootT, rootRr, cuspPhi, dA, frA, nA, rest, signedOutA, aqA);
    float deposit = AV_CALC > 0.0 && hA > 0.0 ? cuspCalciumPatch(frA, rootPhi, CUSP_COUNT) : 0.0;
    float stiff = aorticStiffness(CUSP_T);
    float uOpen = clamp((AVC_OPEN - 0.14) / 0.16, 0.0, 1.0);
    float sOpen = stiff * uOpen * uOpen * (3.0 - 2.0 * uOpen);
    float outCone =
      signedOutA > 0.0 ? clamp((signedOutA / max(1e-4, dA) - 0.35) / 0.65, 0.0, 1.0) : 0.0;
    float sinusFloor = sOpen * clamp((rootT - 0.24) / 0.24, 0.0, 1.0) * 0.72;
    float nodFrac = max(frA, sinusFloor);
    float rawNodule =
      AV_CALC > 0.0 && stiff > 0.0 && hA > 0.0 && outCone > 0.0
        ? aorticOutwardNodule(nodFrac, rootPhi, CUSP_COUNT, aqA)
        : 0.0;
    float outNodule = rawNodule * min(1.0, signedOutA / 0.04) * outCone;
    float uCommA = clamp((aqA - 0.45) / 0.4, 0.0, 1.0);
    float commAnchor = uCommA * uCommA * (3.0 - 2.0 * uCommA);
    float outReach = min(1.0, outNodule * (1.0 + 0.65 * sOpen));
    float belly = LA_FREE_WALL_CURVE < 0.5 ? 0.0 : (1.0 - stiff) * (1.0 - smoothstep(0.0, 0.12, AVC_OPEN))
      * smoothstep(0.08, 0.30, frA) * (1.0 - smoothstep(0.65, 0.94, frA));
    hA *= 1.0 - 0.105 * belly;
    hA += 0.09 * AV_CALC * deposit + (0.30 + (0.28 + 0.62 * commAnchor) * sOpen) * AV_CALC * stiff * outReach;
    if (hA > 0.0 && dA - hA < s.sheetGap)
      nearSheet(s, dA - hA, hA, rootQ * (nA.x / max(rootRr, 1e-6)) + ax * nA.y);
    if (dA < hA) {
      s.thinCm = 2.0 * hA;
      vec3 u = rootQ / max(rootRr, 1e-6);
      float calBase = 0.26 - 0.24 * sOpen;
      float commOpen = sOpen * clamp((aqA - 0.55) / 0.3, 0.0, 1.0);
      float outerOpen = sOpen * clamp((signedOutA - 0.12) / 0.12, 0.0, 1.0);
      float depScale = 1.0 - 0.56 * max(commOpen, outerOpen);
      float mottle = sOpen > 0.0 ? aorticPlaqueMottle(rootRr, rootPhi, frA) : 1.0;
      float brightNod = rawNodule * min(1.0, signedOutA / 0.04);
      float openNod = brightNod * (1.0 - sOpen + sOpen * (0.28 + 0.72 * mottle));
      float nodScale = 0.84 + 0.10 * sOpen;
      float nodSignal = max(depScale * deposit, nodScale * openNod);
      setSample(s, T_VALVE, dA - hA, u * nA.x + ax * nA.y, avC + u * rest.x + ax * rest.y, AV_CALC * (calBase + (1.0 - calBase) * nodSignal), S_AV);
      if (stiff > 0.0 && AV_CALC > 0.0) {
        float nodule = aorticOutwardNodule(frA, rootPhi, CUSP_COUNT, aqA);
        s.mineralFraction = aorticMineralFraction(AV_CALC, stiff, deposit, nodule, signedOutA);
        float closedThickCm = 2.0 * hA;
        float stromaFloor = 0.068 + 0.072 * outerOpen;
        float focal = min(1.0, nodSignal * 2.5) * (0.28 + 0.72 * mottle);
        float openContrastCm = stromaFloor + 0.52 * focal;
        s.membraneCm = closedThickCm + (openContrastCm - closedThickCm) * sOpen;
      }
      return true;
    }
  }
  if (AVC_OPEN < 1.0 && rootT > 0.0 && rootT < AVC_HCOMM && rootRr < rootCuspR * 0.97) {
    vec2 band, rest;
    float coaptOv = 0.0;
    float coaptHalf = 0.0;
    float coaptNod = 0.0;
    float stiff = aorticStiffness(CUSP_T);
    float axialDistance = 1e3;
    if (aorticContactBand(rootT, rootRr, cuspPhi, band, rest, coaptOv)) {
      coaptNod = stiff > 0.0 && AV_CALC > 0.0 ? aorticCoaptNodule(rest.x / max(1e-4, rootCuspR), rootPhi, CUSP_COUNT) : 0.0;
      float rim = CUSP_COUNT == 3.0 && LA_FREE_WALL_CURVE > 0.5 ? 0.016 * (1.0 - stiff) * coaptOv
        * smoothstep(0.2, 0.8, ZANN) * smoothstep(0.65, 1.15, rootT) : 0.0;
      coaptHalf = aorticCoaptHalf(CUSP_T, coaptOv) * (1.0 + 1.05 * stiff * AV_CALC * coaptNod) + rim;
      axialDistance = max(max(band.x - rootT, rootT - band.y), 0.0);
    }
    if (axialDistance < coaptHalf + SHEET_MARGIN_CM) {
      float n = CUSP_COUNT;
      float per = TWO_PI / n;
      float dphi = mod(mod(cuspPhi - 0.5 - PI / n, per) + per, per);
      if (dphi > PI / n) dphi = per - dphi;
      float dist = length(vec2(rootRr * sin(dphi), axialDistance));
      nearSheet(s, dist - coaptHalf, coaptHalf, cross(ax, rootQ));
      if (dist < coaptHalf) {
        s.thinCm = 2.0 * coaptHalf;
        vec3 u = rootQ / max(rootRr, 1e-6);
        float coaptPatch = cuspCalciumPatch(0.45 * (rest.x / max(1e-4, rootCuspR)), rootPhi, n);
        float coaptCalc = AV_CALC > 0.0
          ? AV_CALC * coaptOv * (0.2 + 0.55 * max(coaptPatch, 0.78 * stiff * coaptNod))
          : 0.0;
        setSample(s, T_VALVE, dist - coaptHalf, cross(ax, u), avC + u * rest.x + ax * rest.y, coaptCalc, S_AV);
        s.mineralFraction = aorticMineralFraction(AV_CALC, stiff, max(coaptPatch, coaptNod), 0.0, 0.0);
        s.membraneCm = 2.0 * coaptHalf;
        return true;
      }
    }
  }
  bool outsideAorticRoot = rootT <= -1.6 || rootRr > rootR + 0.22;
  if (outsideAorticRoot && sdCapsule(p, vec3(RVOT_BX, RVOT_BY, RVOT_BZ + PV_Z), vec3(PA_EX, PA_EY, PA_EZ), PA_R + 0.02) < 0.0) {
    for (int i = 0; i < 3; i++) {
      vec3 w = vec3(P(PV_W_BASE + i * 3), P(PV_W_BASE + i * 3 + 1), P(PV_W_BASE + i * 3 + 2));
      float fr;
      float dd = sdCuspChain(p, PV_SEGS_BASE + i * 12, PV_SEGLEN, w, PV_HALF, 0.75, fr);
      float t = PV_T * (1.0 - 0.3 * fr) * 0.5 + (MVL_REF > 0.5 ? 0.03 : 0.025);
      if (dd < t + SHEET_MARGIN_CM) {
        int o = PV_SEGS_BASE + i * 12 + min(1, int(floor(fr * 2.0))) * 6;
        vec3 d = vec3(P(o + 3), P(o + 4), P(o + 5));
        if (dd >= t) {
          nearSheet(s, dd - t, t, cross(d, w));
          continue;
        }
        s.thinCm = 2.0 * t;
        setSample(s, T_VALVE, dd - t, cross(d, w), vec3(p.x, p.y, p.z - PV_Z), 0.0, S_PV);
        return true;
      }
    }
  }
  {
    vec3 q = vec3(TV_RING_X, TV_RING_Y, TV_RING_Z);
    float dT = tricuspidRingDistance(p, q);
    if (dT < 0.0) {
      // Evaluate one copy of the tube per offset. Inlining six copies exhausts LLVM's
      // local stack on some software WebGL implementations.
      vec3 n = vec3(0.0);
      for (int i = 0; i < 6; ++i) {
        int axis = i / 2;
        float signOffset = i % 2 == 0 ? 1.0 : -1.0;
        vec3 offset = vec3(0.0);
        offset[axis] = signOffset * 0.01;
        n[axis] += signOffset * tricuspidRingDistance(p + offset, q);
      }
      vec3 material = vec3(TV_CX, TV_CY, TV_CZ) + (p-q)*vec3(vec2(TV_R/TVS_R), 1.0);
      setSample(s, T_FIBROUS, dT, n, material, 0.0, S_TV_ANN);
      return true;
    }
  }
  {
    float dS, fr;
    int zn;
    vec3 nS;
    vec3 c = vec3(TVS_CX, TVS_CY, TVS_CZ);
    float t = skirtDistance(p, c, TVS_R, TVS_ZONES_BASE, TVS_PROF_BASE, int(TVS_NZ + 0.5), TVS_CLOSED, TVS_BLEND, TVS_T, TVS_SADDLE, dS, fr, zn, nS);
    nearSheet(s, dS - t, t, nS);
    if (dS < t) {
      s.thinCm = 2.0 * t;
      vec3 tvMat = vec3(TV_CX, TV_CY, TV_CZ) + (p - c) * vec3(vec2(TV_R / TVS_R), 1.0);
      setSample(s, T_VALVE, dS - t, nS, tvMat, 0.0, int(P(TVS_ZONES_BASE + zn * 6 + 5) + 0.5));
      return true;
    }
  }
  {
    vec3 ringNormal;
    float macShellCm;
    float dR = mvAnnulusDistance(p, MITRAL_ANNULUS_RADIUS_CM, ringNormal, macShellCm);
    if (dR < 0.0) {
      vec2 hinge = vec2(MV_CX, MV_CY) + (p.xy - vec2(MVL_CX, MVL_CY)) * (MV_R / MVL_R);
      vec2 dm = p.xy - vec2(MVL_CX, MVL_CY);
      float vM = dot(dm, vec2(MVL_UX, MVL_UY));
      float uM = -dm.x * MVL_UY + dm.y * MVL_UX;
      float rhoM = max(1e-6, length(vec2(uM, vM)));
      float mural = max(0.0, -(vM / rhoM));
      float annCalc = MVL_REF > 0.5
        ? MITRAL_ANNULUS_CALCIUM_SHARE * MV_CALC
        : mitralAnnulusCalcium(MV_CALC, MV_CALC_BASAL, mural, uM / rhoM);
      setSample(s, T_FIBROUS, dR, ringNormal, vec3(hinge, ringNormal.z), annCalc, S_MV_ANN);
      if (MVL_REF <= 0.5) {
        s.mineralFraction = mitralAnnulusMineralFraction(mural, macShellCm);
      }
      return true;
    }
  }
  int bound = CHORD_BOUNDS_BASE;
  if (p.x >= P(bound) && p.y >= P(bound+1) && p.z >= P(bound+2) &&
      p.x <= P(bound+3) && p.y <= P(bound+4) && p.z <= P(bound+5)) {
    bool cordHit = false;
    for (int i = 0; i < ${CHORD_SEGMENTS}; i++) {
      if (i >= ${REGISTERED_SEGMENTS} && FINE_ANATOMY < 0.5) break;
      int o = CHORDAE_BASE + i * ${CHORD_STRIDE};
      vec3 ca = vec3(P(o), P(o + 1), P(o + 2)), cb = vec3(P(o + 3), P(o + 4), P(o + 5));
      float d = sdCapsule(p, ca, cb, P(o + 6));
      if (d < ${CHORD_SUPPORT_CM}) s.cordMask |= 1 << i;
      if (d < 0.0 && !cordHit) {
        cordHit = true;
        s.thinCm = 2.0 * P(o + 6);
        setSample(s, T_CHORDAE, d, cb - ca, p, chordExtraReflect(i, MV_CHORD_BOOST), S_CHORDAE);
      }
    }
    if (cordHit) return true;
  }
  }
  // end of classifyValves

  // ---------- LV cavity & wall ----------
  // the azimuth exactly, where the CPU reads it with fastAtan2 (0.005 rad at most): what follows it mirrors
  // classify/leftVentricle.ts from the azimuth on (cpuGpuParity.test.ts runs both at the CPU's)
  float az = atan(y, x);
  // src/simulator/anatomy/classify/leftVentricle.ts: classifyLeftVentricle
  vec3 n0;
  float levelFrac, motion, profileDist, dInflow, wallT, crestLoss, zHinge;
  float dEllR = lvWallFieldsClinical(p, az, vec3(rootT, rootRr, rootR), levelFrac, n0, motion, profileDist, dInflow, wallT, crestLoss, zHinge);
  bool inRootTube = rootT > -1.6 && rootRr < rootR + 0.2;
  float rs = RADIAL_SCALE, ls = LONG_SCALE;
  // the wall's own radial scale, so that its speckle and trabeculae stay with the tissue (leftVentricle.ts)
  float rsWall = rs + (1.0 - motion) * (1.0 - rs);
  vec3 mWall = vec3(x / rsWall, y / rsWall, (z - LV_LEN) / ls);
  float inward = LV_LEN - LV_APEX_Z;
  mWall.z += inward / ls;
  float twistFrac = clamp((1.0 - rsWall) / LV_TWIST_REF_RADIAL_STRAIN, 0.0, 1.5);
  float twistRad = twistFrac * (LV_TWIST_BASE_RAD + (LV_TWIST_APEX_RAD - LV_TWIST_BASE_RAD) * levelFrac);
  float trab = 0.0;
  if (levelFrac > 0.45) {
    if (FINE_ANATOMY > 0.5) {
      float az0 = (x * x + y * y > 1e-12 ? atan(y, x) : 0.0) - twistRad;
      float coarse = lat(vec3(4.8 * cos(az0) + 11.3, 4.8 * sin(az0) + 2.9, mWall.z * 1.1 + 6.1), 3) - 0.5;
      float bundleAz = az0 - 0.26 * (1.0 - smoothstep(0.24, 0.30, LV_LVPWD / LV_RMAX_ED));
      trab = lvApicalTaper(az0, levelFrac, rsWall) + rsWall * lvTrabecularRelief(bundleAz, mWall.z, levelFrac, coarse);
      if (trab > 0.0 && LV_IVSD - LV_LVPWD > 0.25) {
        float crowding = smoothstep(0.25, 0.95, LV_IVSD - LV_LVPWD) * septalShare(az0, RV_AZA, RV_AZP);
        trab *= 1.0 - 0.65 * crowding * smoothstep(0.0, 0.03 * rsWall, trab);
      }
    } else {
      trab = lvReferenceTrabecularRelief(az, mWall.z, levelFrac, lat(vec3(mWall.x * 2.6 + 11.3, mWall.y * 2.6 + 2.9, mWall.z * 1.1 + 6.1), 3) - 0.5);
    }
  }
  float dCavR = smax(profileDist + trab, zAnn - z, FINE_ANATOMY > 0.5 ? 0.6 * rsWall : 0.6);
  float dLvBlood = smin(dCavR, dInflow, 0.3);
  if (dLvBlood < 0.0) {
    float dPa = sdRoundCone(p, vec3(P(PAPS_BASE), P(PAPS_BASE + 1), P(PAPS_BASE + 2)), vec3(P(PAPS_BASE + 3), P(PAPS_BASE + 4), P(PAPS_BASE + 5)), P(PAPS_BASE + 6), P(PAPS_BASE + 7));
    float dPm = sdRoundCone(p, vec3(P(PAPS_BASE + 8), P(PAPS_BASE + 9), P(PAPS_BASE + 10)), vec3(P(PAPS_BASE + 11), P(PAPS_BASE + 12), P(PAPS_BASE + 13)), P(PAPS_BASE + 14), P(PAPS_BASE + 15));
    if (FINE_ANATOMY > 0.5 && dPm < 0.85) {
      vec3 foot = vec3(P(PAPS_BASE + 8), P(PAPS_BASE + 9), P(PAPS_BASE + 10));
      vec3 tip = vec3(P(PAPS_BASE + 11), P(PAPS_BASE + 12), P(PAPS_BASE + 13));
      float inv = 1.0 / max(0.1, length(foot.xy));
      vec2 tangent = vec2(-foot.y, foot.x) * inv;
      float branch = sdRoundCone(p, foot + vec3(0.18 * tangent, 0.0), tip + vec3(0.54 * tangent, 0.14),
        0.86 * P(PAPS_BASE + 14), 0.91 * P(PAPS_BASE + 15));
      dPm = smin(dPm, branch, 0.09);
    }
    if (FINE_ANATOMY > 0.5 && z > P(PAPS_BASE + 5) && z < P(PAPS_BASE + 10)) {
      for (int j = 2; j < ${PAP_AXIS_COUNT}; j++) {
        int i = PAPS_BASE + j * ${PAP_AXIS_STRIDE};
        float branch = sdRoundCone(p, vec3(P(i), P(i+1), P(i+2)), vec3(P(i+3), P(i+4), P(i+5)), P(i+6), P(i+7));
        if (j < 4) dPa = smin(dPa, branch, 0.08);
        else dPm = smin(dPm, branch, 0.08);
      }
    }
    float papZ = FINE_ANATOMY > 0.5 ? mWall.z + LV_LEN : z / ls;
    float rawPap = min(dPa, dPm) + papillaryFluting(x / rs, y / rs, papZ);
    if (FINE_ANATOMY > 0.5 && rawPap < 0.55) {
      int i = dPa < dPm ? PAPS_BASE : PAPS_BASE + 8;
      vec2 foot = vec2(P(i), P(i + 1));
      float tangent = (y * foot.x - x * foot.y) / max(0.1, length(foot));
      rawPap -= rsWall * papillaryShoulder(levelFrac, -dLvBlood / rsWall, tangent / rsWall);
      float u = clamp((P(i + 2) - z) / (P(i + 2) - P(i + 5)), 0.0, 1.0);
      float tip = (P(i + 4) * foot.x - P(i + 3) * foot.y) / max(0.1, length(foot));
      float belly = smoothstep(0.0, 0.19, u) * (1.0 - smoothstep(0.44, 0.85, u));
      float shaft = smoothstep(0.41, 0.69, u) * (1.0 - smoothstep(0.80, 0.94, u));
      rawPap += 0.15 * rsWall * shaft;
      float across = (tangent - u * tip - (i == PAPS_BASE ? 0.08 : 0.22)) / P(i + 6);
      float ridge = max(0.0, 1.0 - (i == PAPS_BASE ? 0.88 : 0.32) * across * across);
      rawPap -= belly * rsWall * ((i == PAPS_BASE ? 0.36 : 0.38) * ridge - 0.06);
      float split = (tangent - u * tip - (i == PAPS_BASE ? -0.09 : 0.09 + 0.18 * u)) / P(i + 6);
      float cleft = max(0.0, 1.0 - 5.0 * split * split);
      rawPap += (u + 0.52 * belly) * (cleft * cleft * (i == PAPS_BASE ? 0.08 * u : 0.18) - 0.035);
    }
    float dPap = LA_FREE_WALL_CURVE < 0.5 ? rawPap : smin(rawPap, -dLvBlood, PAP_MURAL_FILLET_CM);
    if (dPap < 0.0) {
      setSample(s, T_MYO, dPap, vec3(x, y, 0.0), vec3(x / rs, y / rs, papZ), 0.0, S_PAP);
      return true;
    }
    setSample(s, T_BLOOD, dLvBlood, n0, vec3(x / rs, y / rs, mWall.z), 0.0, (dCavR >= 0.0 && z < zHinge) ? S_LA_CAV : S_LV_CAV);
    return true;
  }
  // apical to the hinge at this azimuth, not to the mean annular plane (decision 327)
  if ((dEllR + trab >= 0.0 || (LA_FREE_WALL_CURVE >= 0.5 && z >= zAnn)) && dEllR < wallT && z >= zHinge - LV_WALL_BASAL_OVERHANG_CM && !inOutflowLumen) {
    float dWall = max(0.0, dEllR);
    // the wall label follows the AHA wall of the segment, bounded by the RV insertions (lvSegments.ts, decision 154)
    float segCode = lvSegmentCode(az, levelFrac, RV_AZA, RV_AZP);
    int wall = int(lvWallKind(segCode) + 0.5);
    int structure = wall == 1 ? S_LV_SEPT : wall == 2 ? S_LV_ANT : wall == 3 ? S_LV_INF : S_LV_LAT;
    if (z > LV_LEN - 0.6) structure = S_LV_APEX;
    bool nearEpi = wallT - dWall < dWall;
    // Keep the classifier distance for the coherent epicardium (decision 144).
    // Pass A infers endocardial microfacet depth from wallT and transmural.
    float dIn = nearEpi ? -(wallT - dWall) : -wallT;
    float sg = nearEpi ? 1.0 : -1.0;
    float ct = myoCos(twistRad), st = myoSin(twistRad);
    // Preserve the original classifier output separately from the acoustic frame.
    float cLegacy = cos(twistRad), sLegacy = sin(twistRad);
    vec3 mWallTwist = vec3(mWall.x * cLegacy + mWall.y * sLegacy, -mWall.x * sLegacy + mWall.y * cLegacy, mWall.z);
    setSample(s, T_MYO, dIn, sg * n0, mWallTwist, 0.0, structure);
    if (nearEpi) s.n = lvEpicardialNormalClinical(p, s.n);
    s.transmural = clamp(dWall / wallT, 0.0, 1.0);
    float twistPerCm = twistFrac * (LV_TWIST_APEX_RAD - LV_TWIST_BASE_RAD) / LV_LEN;
    float materialZ = mWall.z;
    if (BASAL_MOTION > 0.5 && z < LV_APEX_Z) {
      vec2 delta = p.xy - vec2(MV_CX, MV_CY);
      float rho = length(delta);
      float lateral = rho > 1e-6 ? 0.5 * (1.0 + delta.x / rho) : 0.5;
      float refShare = BASAL_SEPTAL_SHARE + (BASAL_LATERAL_SHARE - BASAL_SEPTAL_SHARE) * lateral;
      float floorShare = ${LV_LONG_TETHER_SHARE.toFixed(8)};
      float level = longitudinalLevel(z, zAnn, LV_APEX_Z, ${BASAL_ANNULAR_CUFF_CM.toFixed(8)});
      float share = floorShare + (1.0 - floorShare) * clamp(lvMotionAt(fastAtan2(y, x), level), 0.0, 1.0);
      float excursion = (BASAL_LV + BASAL_DELTA * lateral) * min(1.0, share / refShare)
        + longitudinalLag(fastAtan2(y, x), level, lateral);
      float u = max(0.0, 1.0 + (z - LV_APEX_Z) / max(0.1, 0.6 - inward));
      materialZ = myocardialZ(z + inward * u * u, 0.0, LV_LEN, excursion, ${LV_CUFF_CM.toFixed(8)}) - LV_LEN;
    }
    lvMaterialFrame(s, dEllR, vec3(mWall.xy, materialZ), rsWall, ls, motion, ct, st, twistPerCm, n0);
    s.segment = int(segCode + 0.5);
    // chronic scar where the wall has lost its motion (leftVentricle.ts)
    s.scar = clamp((0.5 - motion) / 0.4, 0.0, 1.0);
    return true;
  }
  bool inAnnularRegion = dEllR < 0.0 && z < zAnn && !inRootLumen;
  if (inAnnularRegion) {
    if (mvInsideOutline(p.xy) && (LA_FREE_WALL_CURVE < 0.5 || !inRootTube)) {
      setSample(s, T_BLOOD, -0.3, vec3(0.0, 0.0, 1.0), p, 0.0, S_LA_CAV);
      return true;
    }
  }
  // end of classifyLeftVentricle

  // ---------- aortic root / LVOT ----------
  // src/simulator/anatomy/classify/aorticRoot.ts: classifyAorticRoot
  if (rootT > -1.6) {
    float wall = 0.2;
    if (rootRr < rootR) {
      setSample(s, T_BLOOD, rootRr - rootR, rootQ / rootRr, vec3(x, y, z - zAnn * ROOT_EXCURSION), 0.0, rootT < 0.0 ? S_LVOT : S_AO_ROOT);
      return true;
    }
    if (rootRr < rootR + wall) {
      float dIn = -min(rootRr - rootR, rootR + wall - rootRr);
      setSample(s, T_VESSEL, dIn, rootQ / rootRr, p, 0.0, S_AO_ROOT);
      s.n = rootSurfaceNormal(p, rootRr - rootR < rootR + wall - rootRr ? -1.0 : 1.0, s.n);
      return true;
    }
  }
  // basal of the hinge at this azimuth only in front of the atrium's septal corner, the curtain itself (decision 327)
  // the curtain in front of the corner's bound is a sheet with its own faces and normal (decision 328)
  float inFront = (x - MVL_CX) * MVL_UX + (y - MVL_CY) * MVL_UY - (MVL_D + LA_CORNER_ANTERIOR_MARGIN_CM);
  float latU = -(x - MVL_CX) * MVL_UY + (y - MVL_CY) * MVL_UX;
  bool inCurtainSpan = LA_FREE_WALL_CURVE < 0.5 || latU * latU <= max(0.0, MVL_R * MVL_R - MVL_D * MVL_D);
  if (inAnnularRegion && z > zAnn - 1.2) {
    if (inFront > 0.0 && rootT > -90.0 && inCurtainSpan) {
      float toLumen = rootRr - rootR - AORTIC_ROOT_WALL_CM;
      setSample(s, T_FIBROUS, -max(0.0, min(inFront, toLumen)), vec3(MVL_UX, MVL_UY, 0.0), p, 0.0, S_AM_CURTAIN);
      return true;
    }
    if (z >= zHinge - LV_WALL_BASAL_OVERHANG_CM) {
      float dShelf = min(0.15, z - (zHinge - LV_WALL_BASAL_OVERHANG_CM));
      setSample(s, T_FIBROUS, -dShelf, vec3(0.0, 0.0, 1.0), p, 0.0, S_AM_CURTAIN);
      return true;
    }
  }
  // end of classifyAorticRoot

`;

const GLSL_ATRIAL_FIELDS = /* glsl */ `
// A wall query uses the same distance as a central sample. It stops before
// material classification and never crosses over to a neighbouring label.
bool atrialFields(vec3 p, float az, vec3 root, float colDist, float vascularDistance,
                  float dEllR, float wallT, float crestLoss, float zHinge,
                  vec3 la, vec3 lr, int face, inout Sample s, out int atrialFace,
                  out float raSleeve, out float raBody, out float laEpi, out float raaEpi, out float raColumn) {
  int query = abs(face);
  atrialFace = 0;
  float x = p.x, y = p.y, z = p.z, zAnn = ZANN;
  float rootT = root.x, rootRr = root.y, rootR = root.z;
  // the base the ventricle vacated as the annulus descended, atrium now (decision 133); read again by the pericardium
  raSleeve = 1e3;
  raBody = 1e3;
  // the left atrium's epicardium, read by the pericardium (decision 273)
  laEpi = 1e3;
  // decision 323
  raaEpi = 1e3;
  // decision 379
  raColumn = 1e3;
  vec3 ra = vec3(RA_CX, RA_CY, RA_CZ);
  vec3 rar = vec3(RA_RX, RA_RY, RA_RZ);
  float bo = atrialScale(LA_BOOSTER, LA_RESERVOIR, CONTRACTION);
  // the right atrium's own (decision 330)
  float boR = atrialScale(LA_BOOSTER, RA_RESERVOIR, CONTRACTION) * RA_BODY_SCALE;
  float czL, rzL, czR, rzR;
  {
    bool fineAtria = FINE_ANATOMY > 0.5;
    float freeRoof = 1.0 / (1.0 + 2.0 * EFFUSION);
    float domeFreedom = freeRoof * freeRoof;
    float reshape = fineAtria ? domeFreedom : 0.0;
    float emptyShare = 1.0 - CONTRACTION;
    float overload = clamp((-IAS_BOW_BIAS - 0.05) / 0.11, 0.0, 1.0);
    float dilation = clamp((lr.x - 1.9) / 1.1, 0.0, 1.0);
    float ringLoad = smoothstep(0.80, 1.0, CONTRACTION) * smoothstep(1.56, 1.79, MV_R);
    float dilationLoad = reshape * smoothstep(2.32, 2.45, lr.y)
      * max(ringLoad, smoothstep(0.18, 0.24, MVL_T));
    float roofTether = 1.2 * dilation * (1.0 - dilation) + 0.4 * max(0.0, SINUS_R - 1.7);
    float reservoirSpan = laReservoirSpan((y - la.y) / lr.y, dilation);
    float lift = 0.23 * dilationLoad * smoothstep(0.55, 1.60, zAnn - z) + reshape * (0.20 * (1.0 - dilation) * reservoirSpan + (0.12 + 0.01 * smoothstep(0.0, 0.4, dilation)) * emptyShare + overload * (0.33 - 0.10 * emptyShare)
                         - 0.15 * dilation - roofTether * CONTRACTION);
    float zTop = la.z - lr.z - lift;
    float zBottom = zAnn + 0.25;
    czL = (zTop + zBottom) / 2.0;
    rzL = (zBottom - zTop) / 2.0;
    float veinZ = czL + 0.5 * lift, veinR = rzL - 0.5 * lift;
    // decision 369: the fossa follows the base down and the septum bows toward the right atrium as the left fills
    float fo = length(vec2((y - FOSSA_Y) / 0.6, (z - FOSSA_Z - IAS_FOSSA_DESCENT_SHARE * zAnn) / 0.7));
    float iasBias = LA_FREE_WALL_CURVE > 0.5 ? IAS_BOW_BIAS - 0.12 * reshape * overload + 0.25 * dilationLoad : 0.0;
    float xIas = IAS_X - iasBow(fo, CONTRACTION, iasBias);
    float cavalRoof = ra.z - rar.z + RA_ROOF_DESCENT_SHARE * TVZ;
    float recoil = reshape * emptyShare * (1.0 - overload) * (1.0 - dilation);
    float roll = clamp((cavalRoof + 0.6 - z) / 0.6, 0.0, 1.0);
    float tIas = iasThicknessFor(fo, mix(IAS_FOSSA_REF_CM, IAS_FOSSA_CM, LA_FREE_WALL_CURVE), mix(IAS_MUSCULAR_CM, IAS_MUSCULAR_ANALYTIC_CM, LA_FREE_WALL_CURVE)) + (0.04 + 0.06 * dilation) * recoil * roll * roll * (3.0 - 2.0 * roll);
    // the septum's left face is flat; the fossa shapes its right side (decision 327)
    float xFace = xIas + IAS_LEFT_FACE_CM;
    // decision 341: beside the aortic root the body keeps its end-systolic size
    float compression = 1.0 - freeRoof;
    vec2 uDome = (p.xy - la.xy) / lr.xy;
    float posterior = clamp((0.4 - uDome.y) / 0.6, 0.0, 1.0);
    float shoulderShare = fineAtria ? posterior * posterior * (3.0 - 2.0 * posterior) : 0.0;
    float effArch = fineAtria && compression <= 0.0 ? domeFreedom : 0.0;
    float postUyArch = min(0.0, uDome.y);
    float arch = dot(vec2(LA_DOME_TRANSVERSE + 0.10 * effArch * posterior, LA_DOME_AP - 0.02 * reshape), uDome*uDome)
      + 0.14 * effArch * postUyArch * postUyArch
      - 0.45 * shoulderShare * laRoofShoulder(uDome.x, uDome.y);
    float roofTop = zTop + 0.10 * rzL * compression * (arch - 0.17);
    // The venous roof rounds with reservoir filling. In a dilated
    // chamber keep its height and distribute expansion at the equator.
    float compactLa = 1.0 - smoothstep(2.10, 2.40, lr.x);
    float rounding = compactLa * CONTRACTION;
    float roofBlend = (0.4 - 0.07 * compactLa + 0.44 * rounding) * effArch * smoothstep(0.0, 0.85, x - xFace) +
      (compression > 0.0 ? 0.39 : 0.44) * (0.12 + 0.88 * domeFreedom) + 0.055 * (1.0 - dilation) * reshape * (0.12 + 0.88 * domeFreedom);
    float rootOuter = rootRr - rootR - AORTIC_ROOT_WALL_CM;
    float boL = bo + (1.0 - bo) * laRootHold(rootT, rootOuter, x - (IAS_X + IAS_LEFT_FACE_CM));
    float laShoulder = fineAtria && compression <= 0.0 ? 0.75 - 0.30 * domeFreedom * posterior : 0.75;
    bool laFlatRoof = !fineAtria || compression > 0.0 || domeFreedom < 0.5;
    float wEllZ = clamp((czL - z) / rzL, 0.0, 1.0);
    vec3 bodyP = vec3(p.xy, z + rzL * laShoulder * wEllZ * wEllZ * (1.0 - wEllZ));
    float dEllLa = sdEllipsoid(bodyP, vec3(la.x, la.y, czL), vec3(lr.x * boL, lr.y * boL, rzL));
    float dFreeLaP = smax(dEllLa, la.y - LA_POSTERIOR_RATIO * lr.y * boL - y, 0.6);
    float dFreeLa = laFlatRoof ? smax(dFreeLaP, roofTop + 0.15 * rzL - z, 0.5) : dFreeLaP;
    // the body at the scale of the moment, without the hold: what the right atrium's release reads (decision 341)
    float dFreeLaNowP = boL == bo ? dFreeLaP : smax(sdEllipsoid(bodyP, vec3(la.x, la.y, czL), vec3(lr.x * bo, lr.y * bo, rzL)), la.y - LA_POSTERIOR_RATIO * lr.y * bo - y, 0.6);
    float dFreeLaNow = boL == bo ? dFreeLa : (laFlatRoof ? smax(dFreeLaNowP, roofTop + 0.15 * rzL - z, 0.5) : dFreeLaNowP);
    float laaWallT = LA_FREE_WALL_CURVE < 0.5 ? LAA_WALL_CM : LA_WALL_ANALYTIC_CM;
    float spread = LA_FREE_WALL_CURVE < 0.5 ? 0.0 : bo * (clamp(1.85 * (lr.x - 1.90), 0.0, 1.18) - max(0.0, 1.75 - lr.x) * 2.0);
    float dAppSmooth = leftAppendageDistance(p, la, lr, veinZ, bo, 0.0);
    float lipOffset = 0.0;
    if (spread != 0.0) {
      float medial = leftAppendageDistance(p + vec3(spread, 0.0, 0.0), la, lr, veinZ, bo, 0.0);
      float lipBlend = abs(spread);
      lipOffset = spread * clamp(0.5 + 0.5 * (dAppSmooth - medial) / lipBlend, 0.0, 1.0);
      dAppSmooth = smin(dAppSmooth, medial, lipBlend);
    }
    // Equal changes in both cone radii translate the distance by -lob.
    float appLob = (LA_FREE_WALL_CURVE < 0.5 ? 0.04 : 0.015) * (lat(vec3(x * 2.3 + 1.7, y * 2.3 + 4.2, z * 2.3 + 8.8), 3) - 0.5);
    float dApp = dAppSmooth - appLob;
    if (query == FACE_LAA) {
      s.sdf = face < 0 ? -dApp : dApp - laaWallT;
      return false;
    }
    laEpi = dAppSmooth - laaWallT; // the body's face below (decision 378)
    // the septal corner above the annulus belongs to the atrium (decision 318)
    // only toward the septum, where the atrium's own section reaches at this height
    vec3 pc = vec3(la.x, y, laEllipsoidZ(z, czL, rzL));
    float dCross = smax(smax(sdEllipsoid(pc, vec3(la.x, la.y, czL), vec3(lr.x * boL, lr.y * boL, rzL)), la.y - LA_POSTERIOR_RATIO * lr.y * boL - y, 0.6), zTop + 0.15 * rzL - z, 0.5);
    float retroZRaw = LA_FREE_WALL_CURVE < 0.5 ? 0.0 : clamp((AV_CZ - 0.55 - z) / 0.55, 0.0, 1.0);
    float retroZ = retroZRaw * retroZRaw * (3.0 - 2.0 * retroZRaw);
    float retroXRaw = clamp((la.x - x) / max(0.4, la.x - xFace), 0.0, 1.0);
    float retroW = retroZ * retroXRaw * retroXRaw * (3.0 - 2.0 * retroXRaw);
    float boFlat = boL + retroW * (1.0 - boL);
    float uLFlat = (y - la.y) / (lr.y * boFlat);
    float uL = (y - la.y) / (lr.y * boL);
    float wL = (pc.z - czL) / rzL;
    float gap = la.x - lr.x * boFlat * sqrt(max(0.0, 1.0 - uLFlat * uLFlat - wL * wL)) - xFace;
    // in the corner the atrium keeps, down to the hinge at this azimuth, the section it has LA_CORNER_HEIGHT_CM above the
    // annulus (decision 327)
    float zRef = zAnn - LA_CORNER_HEIGHT_CM;
    float zRefBody = laEllipsoidZ(zRef, czL, rzL);
    float wRef = (zRefBody - czL) / rzL;
    float gapRef = la.x - lr.x * boL * sqrt(max(0.0, 1.0 - uL * uL - wRef * wRef)) - xFace;
    float cornerOff = laMedialFaceOffset(gapRef, LA_CORNER_FLAT_CM);
    // the base keeps the body's full sections (decision 330)
    float dCrossRef = smax(smax(sdEllipsoid(vec3(la.x, y, zRefBody), vec3(la.x, la.y, czL), vec3(lr.x, lr.y, rzL)), la.y - LA_POSTERIOR_RATIO * lr.y - y, 0.6), zTop + 0.15 * rzL - zRef, 0.5);
    float zHingeA = zHinge;
    // and in front it ends at the aortomitral curtain, the straight anterior edge of the annulus (decision 222)
    float rootClearFaceLine = (xFace - MVL_CX) * MVL_UX + (y - MVL_CY) * MVL_UY - (MVL_D + LA_CORNER_ANTERIOR_MARGIN_CM);
    // and the base flares from the hinge all around the annulus (decision 328)
    float xRead = max(xFace, x - LA_BASE_BOUND_READ_CM);
    float rootClearBaseLine = (xRead - MVL_CX) * MVL_UX + (y - MVL_CY) * MVL_UY - (MVL_D + LA_CORNER_ANTERIOR_MARGIN_CM);
    // decision 222: the right atrium's release, read at the curtain's straight bound
    float qRel = clamp((max(dFreeLaNow, rootClearFaceLine) - RA_SEPTAL_RELEASE_LA_CM) / RA_SEPTAL_RELEASE_RAMP_CM, 0.0, 1.0);
    float relL = qRel * qRel * (3.0 - 2.0 * qRel);
    // decision 335: above the annulus, near the round root, the atrium comes up to a wall of its outer wall, giving up the
    // ground as the right atrium is released
    bool atSinuses = rootT >= 0.0 && rootT <= LA_ROOT_TOP_CM;
    float rootWallRaw = atSinuses ? max(LA_WALL_CM + LA_ROOT_GAP_CM - rootOuter, rootOuter - LA_ROOT_NEAR_CM) + LA_ROOT_RELEASE_CM * relL : 1e3;
    float rootWall = LA_FREE_WALL_CURVE >= 0.5 && rootWallRaw > 0.0 && rootClearBaseLine > 0.0 ? rootWallRaw * (1.0 + 2.2 * min(1.0, rootClearBaseLine / 0.3)) : rootWallRaw;
    float rootClearFace = min(rootClearFaceLine, rootWall);
    float rootClearBase = min(rootClearBaseLine, rootWall);
    float dCrossEq = smax(smax(sdEllipsoid(vec3(la.x, y, czL), vec3(la.x, la.y, czL), vec3(lr.x, lr.y, rzL)), la.y - LA_POSTERIOR_RATIO * lr.y - y, 0.6), zTop + 0.15 * rzL - czL, 0.5);
    float dCorner = laBaseSdf(x, la.x, xFace, cornerOff, z, zRef, zHingeA, dCrossRef, dCrossEq, rootClearBase, mvOutlineSdf(p.xy), laBaseLateralShare(x - MVL_CX, y - MVL_CY));
    // and over the fossa ovalis it meets the septum (decision 319)
    // the fossa fill reads the body's full section (decision 330)
    float dCrossFull = smax(smax(sdEllipsoid(pc, vec3(la.x, la.y, czL), vec3(lr.x, lr.y, rzL)), la.y - LA_POSTERIOR_RATIO * lr.y - y, 0.6), zTop + 0.15 * rzL - z, 0.5);
    float dFossaLa = max(max(xFace - x, x - la.x), max(dCrossFull, (fo - FOSSA_REACH) * 0.6));
    // and wherever its body comes close to the septal plane (decision 327)
    float faceOff = laMedialFaceOffset(gap, LA_SEPTAL_FLAT_CM);
    float dFlat = max(max(xFace + faceOff - x, x - la.x), dCross + retroW * (dCrossFull - dCross));
    // the body with its fills, before the septal clip
    // Round the posterior free wall and keep its contact patch and atrioventricular groove.
    vec3 pn = vec3(LA_PNX, LA_PNY, LA_PNZ);
    float lateral = HF_OX + dot(p, vec3(HF_EXX, HF_EYX, HF_EZX)) - DESC_AORTA_X;
    float body = LA_FREE_WALL_CURVE * smoothstep(LA_POSTERIOR_GROOVE_HOLD_CM,
      LA_POSTERIOR_GROOVE_HOLD_CM + LA_POSTERIOR_GROOVE_BLEND_CM, zAnn - z);
    float across = max(0.0, abs(lateral) - (0.70 - 0.16 * body) * DESC_AORTA_MAX_OUTER_R);
    float height = dot(p - la, vec3(HF_EXY, HF_EYY, HF_EZY));
    float vertical = max(0.0, abs(height) - 0.10 * lr.z);
    float flank = 0.25 + 0.75 * smoothstep(0.0, LA_POSTERIOR_AORTIC_RELEASE_CM, across);
    float transverse = mix(LA_POSTERIOR_GROOVE_CURVATURE, 0.20, body);
    float curve = (transverse * across * across + body * flank * 0.28 * vertical * vertical) / lr.y;
    float bend = curve / (1.0 + (1.0 - body) * 2.0 * curve / lr.y);
    float remodel = effArch * smoothstep(2.24, 2.55, lr.y) * smoothstep(0.0, 1.1, x - xFace);
    float postLevel = (z - czL) / rzL;
    float equator = max(0.0, 1.0 - postLevel * postLevel);
    float fullness = remodel * equator * equator;
    float tPost = dot(p, pn) - LA_PD + domeFreedom * bend - (0.16 + 0.08 * dilationLoad) * fullness;
    float dome = roofTop + rzL * (laFlatRoof ? 0.15 + domeFreedom * arch : 0.125 + effArch * (arch - 0.02)) - z;
    float sPost = dot(p - vec3(la.x, la.y, czL), pn);
    float sFront = dot(p.xy - la.xy, pn.xy);
    // in front of the prism's front by more than the union's blend plus the body's distance the prism cannot change it
    float shoulder = clamp((czL - z) / rzL, 0.0, 1.0);
    float laWallT = mix(LA_WALL_CM, LA_WALL_ANALYTIC_CM, LA_FREE_WALL_CURVE);
    bool effAnalytic = LA_FREE_WALL_CURVE > 0.5 && compression > 0.0;
    float hLatLa = zHinge - z;
    float annT = clamp((hLatLa - 0.08) / 0.27, 0.0, 1.0);
    float laWallHere = laWallT + 0.018 * reshape * annT + (LA_WALL_CM - laWallT) * (1.0 - annT * annT * (3.0 - 2.0 * annT));
    float postW = clamp(sFront / 0.8, 0.0, 1.0);
    float dPost;
    if (-sFront >= max(dFreeLa, 0.0) + 0.6) dPost = dFreeLa + 0.6;
    else {
      vec3 pSil = p - sPost * pn;
      float fp = laFootprintScale(bo);
      float dSil = sdEllipsoid(vec3(pSil.x, max(pSil.y, la.y), min(pSil.z, czL)), vec3(la.x, la.y, czL), vec3(lr.x * fp, lr.y * fp, rzL));
      float shoulderSilhouette = dSil * (1.0 - 0.75 * compression * shoulder);
      float hingeFloor = z - (zHinge - 0.5 * LA_WALL_CM);
      float releaseK = effArch * smoothstep(1.2, 1.8, zAnn - z);
      float dPostA = releaseK > 0.0
        ? smax(smax(tPost, shoulderSilhouette, 0.55 * releaseK), max(-sFront, hingeFloor), 0.46 * releaseK)
        : max(max(max(tPost, -sFront), shoulderSilhouette), hingeFloor);
      float apSpan = lr.y * (1.0 + LA_POSTERIOR_RATIO) + LA_POSTERIOR_FLOOR_DROP_CM;
      float side = smoothstep(0.35, 0.85, uDome.x);
      float fixedFloor = smoothstep(0.0, 0.4, -uDome.x) * (1.0 - smoothstep(0.5, 1.0, dilation));
      float release = apSpan > 3.8 ? (1.0 - fixedFloor) * smoothstep(0.4, 2.8 - 1.2 * side, hLatLa) : 1.0;
      float zPostCurve = max(0.0, (czL - 0.35 * rzL - z) / rzL);
      float postUy = min(0.0, uDome.y);
      float floorZ = max(0.0, (czL + 0.12 * rzL - z) / (1.12 * rzL));
      float floorGate = smoothstep(0.10, 0.48, floorZ) * (1.0 - 0.35 * smoothstep(4.1, 4.9, apSpan));
      float barrelZ = (z - czL) / max(0.5, rzL);
      float barrelGate = smoothstep(0.35, 1.15, hLatLa) * (1.0 - 0.45 * smoothstep(4.1, 4.9, apSpan));
      float floorCurve =
        reshape * 0.16 * lr.y * floorGate * (0.30 * uDome.x * uDome.x + 0.70 * floorZ * floorZ) +
        reshape * 0.14 * lr.y * floorGate * uDome.x * uDome.x +
        reshape * 0.14 * lr.y * barrelGate * barrelZ * barrelZ;
      float dPostFloor = LA_FLOOR_Y_CM - y + floorCurve + reshape * 0.55 * (3.8 - apSpan) * release + effArch * (0.42 * zPostCurve * zPostCurve);
      float kPostFloor = 0.3 + (0.22 * reshape + 0.08 * effArch) * floorGate +
        0.34 * releaseK;
      float kPostRoof = 0.5 + 0.18 * reshape + 0.08 * effArch;
      float dPostMid = smax(dPostA, dPostFloor, kPostFloor);
      float dPostRoof = roofTop + rzL * (laFlatRoof ? 0.15 : 0.115 + effArch * (0.16 * uDome.x * uDome.x + 0.15 * uDome.y * uDome.y + 0.13 * postUy * postUy)) - z;
      dPost = smax(dPostMid, dPostRoof, kPostRoof);
      if (LA_FREE_WALL_CURVE >= 0.5 && !effAnalytic && dPost > 0.0) {
        float h1 = max(0.0, 1.0 - abs(dPostA - dPostFloor) / kPostFloor);
        float w1 = 0.5 * h1;
        float g1 = sqrt((1.0 - w1) * (1.0 - w1) + w1 * w1);
        float h2 = max(0.0, 1.0 - abs(dPostMid - dPostRoof) / kPostRoof);
        float w2 = 0.5 * h2;
        float g2 = sqrt((1.0 - w2) * (1.0 - w2) + w2 * w2);
        float clampW = max(clamp((la.y - pSil.y) / 0.3, 0.0, 1.0), clamp((pSil.z - czL) / 0.3, 0.0, 1.0));
        float silDom = clamp((shoulderSilhouette - max(tPost, -sFront) + 0.15) / 0.3, 0.0, 1.0);
        float gSil = 1.0 - (1.0 - sqrt(max(0.45, 1.0 - pn.x * pn.x))) * clampW * silDom;
        dPost /= max(0.55, g1 * g2 * gSil);
      }
    }
    // in front of the curtain the body keeps RA_LA_MIN_CM from the septal plane (decision 330)
    float raReach = min(1.0, RA_SEPTAL_RELEASE_CM * relL / tIas);
    float frontRelGate = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : max(clamp((z - (AV_CZ - 0.2)) / 0.35, 0.0, 1.0), clamp((y - (AV_CY - 0.9)) / 0.35, 0.0, 1.0));
    float holdShare = atSinuses && rootOuter < LA_ROOT_NEAR_CM ? raReach : frontRelGate;
    float frontClear = min(rootClearFaceLine, xFace + (LA_FREE_WALL_CURVE < 0.5 ? RA_LA_MIN_CM : min(tIas, RA_LA_MIN_CM)) * holdShare - x);
    float faceKeep = rootClearFaceLine > 0.0 ? xFace - x : -1e3;
    // decision 366: the lateral wall stands on the lateral hinge; above its top it adds nothing (decision 381)
    float antNeed = LA_FREE_WALL_CURVE < 0.5 ? 0.0 : clamp((AV_CY + 0.22 - (la.y + lr.y)) / 0.5, 0.0, 1.0) * domeFreedom;
    float vestibule = LA_BOOSTER * antNeed * reshape * smoothstep(-LAA_OSTIUM_BLEND_CM, 0.0, dAppSmooth);
    float recoilLa = vestibule * (0.18 - 0.20 * (1.0 - bo)) * smoothstep(0.0, 0.8, hLatLa);
    float wLatLa = (czL - z) / rzL;
    float shelfT = clamp((hLatLa - 0.08) / 0.62, 0.0, 1.0);
    float shelfRise = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : shelfT * shelfT * (3.0 - 2.0 * shelfT);
    float shoulderL = shoulderShare * domeFreedom * atrialShoulderOffset(wLatLa, hLatLa);
    float latTopLa = LA_LATERAL_WALL_TOP;
    float waist = effArch * smoothstep(0.2, 1.15, hLatLa);
    float arcRoll = waist * (0.18 + 0.31 * dilationLoad * equator - 0.33 * wLatLa * wLatLa + (-0.1 + 0.2 * recoil * compactLa + 0.23 * smoothstep(1.92, 2.48, lr.x)) * equator * equator);
    float dLatWall = max(laLateralWallSdf(x, y, hLatLa + (LA_WALL_CM - laWallT), wLatLa, la.x,
      MVL_CX + MVL_R + LA_LATERAL_HINGE_CM * shelfRise + arcRoll - 0.7 * recoilLa * smoothstep(0.1, 1.2, -y) + shoulderL,
      MVL_CY + LA_LATERAL_WALL_AHEAD_CM + recoilLa, LA_LATERAL_WALL_HOLD + 0.09 * reshape * reservoirSpan - 0.08 * waist, latTopLa,
      LA_LATERAL_WALL_FRONT_CM + LA_FREE_WALL_CURVE * LA_LATERAL_WALL_FRONT_FREE_CM * domeFreedom - recoilLa), czL - latTopLa * rzL - z);
    float dAntLa = 1e3;
    if (antNeed > 0.05) {
      float antBo = min(1.06, max(0.45, bo));
      float antCx = MVL_CX + MVL_R + 0.34 - 0.26 * vestibule;
      float antRx = (min(0.46, max(0.42, 0.23 * lr.x)) + 0.76 * vestibule) * antBo;
      float antBackY = min(la.y + lr.y * min(1.0, bo) + 0.12, min(la.y + lr.y - 0.05, AV_CY - 0.65));
      float antSpanY = max(0.0, AV_CY + 0.25 - antBackY) * domeFreedom;
      float antRy = (min(0.54, 0.5 * antSpanY) + 0.21 * vestibule) * antBo;
      float antCy = antBackY + antRy + vestibule * (LA_BOOSTER - antBackY - antRy);
      float antCz = czL + (0.12 - 0.08 * vestibule) * rzL;
      float antRz = min(0.84, 0.45 * rzL) + 0.70 * vestibule;
      float dAntClip = max(max(z - (zHinge - 0.45), czL - (0.26 + 0.50 * vestibule) * rzL - z), x - (MVL_CX + MVL_R + 0.56));
      dAntLa = smax(sdEllipsoid(p, vec3(antCx, antCy, antCz), vec3(antRx, antRy, antRz)), dAntClip, 0.16);
      float dRootAntClear = max(rootT >= -0.6 && rootT <= LA_ROOT_TOP_CM + 1.5 ? LA_WALL_CM + LA_ROOT_GAP_CM - rootOuter : -1e3, LA_WALL_CM + LA_ROOT_GAP_CM - vascularDistance);
      if (dRootAntClear > -2.0) dAntLa = smax(dAntLa, dRootAntClear, 0.2);
    }
    float shrinkW = clamp((1.05 - bo) / 0.07, 0.0, 1.0);
    float postBlend = (0.45 + 1.65 * shrinkW) * postW;
    float latRoofFade = clamp((z - (czL - 0.45 * rzL)) / (0.4 * rzL), 0.0, 1.0);
    float latOrganic = LA_FREE_WALL_CURVE < 0.5 || effAnalytic ? 0.0 : 0.12 * clamp((zHinge - z - 0.3) / 0.4, 0.0, 1.0) * latRoofFade;
    float lateralBlend = laLateralWallBlend(zHinge - z) + latOrganic + (effAnalytic ? compression * max(postBlend + (1.1 - min(1.1, postBlend)) * shoulder, postBlend) : 1.1 * compression * shoulder);
    float transfer = vestibule * (0.135 + 0.09 * (1.0 - bo) + (0.05 * overload - 0.025) * CONTRACTION) * smoothstep(0.5, 1.25, -y)
      * smoothstep(0.55, 1.15, hLatLa) * smoothstep(1.5, 1.8, x - xFace);
    float dBodyPost = smin(smin(dFreeLa, dPost, 0.6), dLatWall, lateralBlend) + transfer;
    float cornerK = effAnalytic ? 0.45 * compression * postW : (LA_FREE_WALL_CURVE < 0.5 ? 0.0 : 0.12 + 0.27 * waist * smoothstep(-0.3, 0.85, x - xFace));
    float dBodyCorner = cornerK > 0.0 ? smin(dBodyPost, dCorner, cornerK) : min(dBodyPost, dCorner);
    float dLaPreRoof = min(dBodyCorner, min(dFossaLa, dFlat));
    float dLaRoof = smax(dLaPreRoof, dome, roofBlend);
    float postClipK = LA_FREE_WALL_CURVE < 0.5 || effAnalytic ? 0.0 : (fineAtria ? 0.68 - 0.10 * dilation + 0.26 * rounding * (1.0 - dilation) - 0.24 * recoil * compactLa : 0.24 - 0.11 * dilation);
    float dLaClip = postClipK > 0.0 ? smax(dLaRoof, tPost, postClipK) : max(dLaRoof, tPost);
    float dLaBodyBase = max(max(dLaClip, frontClear), faceKeep);
    float dAntLaClear = antNeed > 0.05 ? max(max(dAntLa, frontClear), faceKeep) : 1e3;
    float antBlend = fineAtria && !effAnalytic ? 0.54 : 0.14;
    float dLaBody = antNeed > 0.05 ? smin(dLaBodyBase, dAntLaClear, antBlend) : dLaBodyBase;
    float laaBlend = LA_FREE_WALL_CURVE < 0.5 || effAnalytic ? 0.0 : (fineAtria ? 1.0 : LAA_OSTIUM_BLEND_CM);
    float dLaBodyApp = laaBlend > 0.0 ? smin(dLaBody, dAppSmooth, laaBlend) : dLaBody;
    float hRoofG = LA_FREE_WALL_CURVE < 0.5 || effAnalytic ? 0.0 : max(0.0, 1.0 - abs(dLaPreRoof - dome) / max(1e-4, roofBlend));
    float wRoofG = 0.5 * hRoofG;
    float gRoof = sqrt((1.0 - wRoofG) * (1.0 - wRoofG) + wRoofG * wRoofG);
    float antWeight = fineAtria && antNeed > 0.05
      ? clamp(0.5 + (dLaBodyBase - dAntLaClear) / (2.0 * antBlend), 0.0, 1.0) : 0.0;
    float outerGradient = antWeight > 0.0 ? length(vec2(gRoof * (1.0 - antWeight), antWeight)) : gRoof;
    laEpi = min(laEpi, dLaBody - (fineAtria && !effAnalytic ? laWallHere * outerGradient : LA_WALL_CM));
    // negative where a fill leaves the atrium within LA_TOUCH_CM of the plane
    float laTouch = min(max(dCross + retroZ * (dCrossFull - dCross), faceOff - LA_TOUCH_CM), min(max(max(max(dCrossRef, rootClearFace), cornerOff - LA_TOUCH_CM), max(zRef - z, z - zHingeA)), max(dCrossFull, (fo - FOSSA_REACH) * 0.6)));
    bool nearLa = laTouch < 0.0 || (rootClearFace < 0.0 && sdEllipsoid(vec3(xIas, y, z), vec3(la.x, la.y, czL), vec3(lr.x * bo, lr.y * bo, rzL)) < 0.45);
    float sepBlend = LA_FREE_WALL_CURVE < 0.5 ? 0.3 : 0.18;
    float dBodyPostSep = smax(dBodyPost, xFace - x, sepBlend);
    float dBodySepCorner = cornerK > 0.0 ? smin(dBodyPostSep, dCorner, cornerK) : min(dBodyPostSep, dCorner);
    float dLaSepRoof = smax(min(min(dBodySepCorner, dFossaLa), dFlat), dome, roofBlend);
    float dLaSepClip = postClipK > 0.0 ? smax(dLaSepRoof, tPost, postClipK) : max(dLaSepRoof, tPost);
    float dBase = max(max(dLaSepClip, frontClear), faceKeep);
    float d = antNeed > 0.05 ? smin(dBase, dAntLaClear, antBlend) : dBase;
    float dLaApp = laaBlend > 0.0 ? smin(d, dAppSmooth, laaBlend) : d;
    // decision 335: and wherever the body with its fills comes within LA_TOUCH_CM of its face beside the point
    bool nearRoot = atSinuses && rootOuter < LA_ROOT_NEAR_CM;
    bool nearLaBody = nearLa || (nearRoot && x <= xFace && d < tIas + LA_TOUCH_CM);
    if (query == 0 && (d < 0.0 || (laaBlend > 0.0 && dLaApp < 0.0 && dAppSmooth >= 0.0))) {
      float laBlood = d < 0.0 ? d : dLaApp;
      setSample(s, T_BLOOD, fineAtria ? max(-0.3, laBlood) : laBlood, vec3((x - la.x) / lr.x, (y - la.y) / lr.y, (z - czL) / rzL), p, 0.0, S_LA_CAV);
      return true;
    }
    // decision 321
    float dCs = coronarySinusDistance(p, la, lr, bo, veinZ, veinR, zAnn, d);
    laEpi = min(laEpi, dCs - CS_WALL_CM);
    // Left inferior pulmonary venous reflection, vein index 3.
    if (fineAtria) {
      float kz = sqrt(1.0 - PV_INF_Z * PV_INF_Z);
      float ea = lr.x * bo * kz, eb = lr.y * bo * kz;
      float pz = veinZ + PV_INF_Z * veinR;
      float angle = veinOstiumAngle(PV_LEFT_INF_T, la, ea, eb, pz);
      vec3 o = vec3(la.x + ea * cos(angle), la.y - eb * sin(angle), pz);
      vec3 e = o + vec3(PV_COURSE[9], PV_COURSE[10], PV_COURSE[11]);
      float sleeve = sdCapsule(p, o, o + 0.7 * (e - o), PV_RADIUS + PV_WALL_CM);
      laEpi = smin(laEpi, sleeve, PV_OSTIUM_FLARE_CM);
    }
    // decision 320
    float laaWallCut = fineAtria && !effAnalytic ? laaBlend : LAA_OSTIUM_WALL_CUTOFF_CM;
    float dLaWallBase = laaBlend > 0.0 && dLaBody < laaWallCut && dAppSmooth >= 0.0 ? max(0.0, dLaBodyApp) : dLaBodyBase;
    float dLaWallRaw = laaBlend > 0.0 && dLaBody < laaWallCut && dAppSmooth >= 0.0 ? dLaWallBase : (antNeed > 0.05 ? min(dLaWallBase, max(0.0, dLaBody)) : dLaWallBase);
    float dLaWallSdf = LA_FREE_WALL_CURVE >= 0.5 && dLaWallRaw > 0.0 ? dLaWallRaw / outerGradient : dLaWallRaw;
    float dMedLaWall = LA_FREE_WALL_CURVE >= 0.5 && d > 0.0 ? d / gRoof : d;
    if (query == FACE_LA || query == FACE_MEDIAL) {
      float depth = query == FACE_LA ? dLaWallSdf : dMedLaWall;
      s.sdf = face < 0 ? -depth : depth - laWallHere;
      return false;
    }
    float mouthLumen = 1.0;
    if (query == 0 && ((dLaWallSdf < laWallHere && x > xFace) || (x <= xFace && x >= xFace - tIas && dCs >= 0.0) || (LA_FREE_WALL_CURVE >= 0.5 && dMedLaWall < laWallHere && x <= xFace && dCs >= 0.0))) {
      mouthLumen = min(dApp, leftAtrialMouthLumen(p, la, lr, bo, veinZ, veinR, colDist, compression, d));
    }
    if (query == 0 && dLaWallSdf < laWallHere && x > xFace && mouthLumen >= 0.0) {
      atrialFace = dLaWallSdf < laWallHere - dLaWallSdf ? -FACE_LA : FACE_LA;
      vec3 laN = vec3((x - la.x) / lr.x, (y - la.y) / lr.y, (z - czL) / rzL);
      float laNl = length(laN);
      if (laNl > 1e-6) laN /= laNl;
      float wRoof = clamp(1.0 - (dLaWallSdf - dome) / 0.06, 0.0, 1.0);
      laN = mix(laN, vec3(0.0, 0.0, -1.0), wRoof);
      float wPost = clamp(1.0 - (dLaWallSdf - tPost) / 0.06, 0.0, 1.0);
      laN = mix(laN, pn, wPost);
      float wFree = clamp(1.0 - abs(dFreeLa - dLaWallSdf) / 0.15, 0.0, 1.0) * (1.0 - max(wPost, wRoof));
      float laMatScale = 1.0 + (boL - 1.0) * wFree;
      setSample(s, T_MYO, -min(dLaWallSdf, laWallHere - dLaWallSdf), laN, laWallMaterial(p, la, laMatScale, zTop, zBottom), 0.0, S_LA_WALL);
      return true;
    }
    float xRaFace = xFace - tIas;
    float crowded = CONTRACTION * max(dilation, overload);
    float tether = smoothstep(0.0, 0.8 * rar.x, x - ra.x) * smoothstep(0.0, 0.8 * rar.y, ra.y - y);
    float mobile = recoil * (1.0 - tether);
    float compactR = (0.30 + 0.05 * compactLa) * mobile + reshape * (0.16 * crowded + (0.26 + 0.47 * dilation) * emptyShare) * (1.0 - 0.75 * overload);
    float zTopR = cavalRoof + compactR;
    float aspectR = 1.0 + 0.08 * recoil + reshape * (0.04 * crowded + 0.22 * emptyShare + 0.14 * (1.0 - overload) * smoothstep(0.45, 0.85, CONTRACTION) + (0.055 + 0.31 * emptyShare) * dilation - (0.04 + 0.05 * emptyShare) * overload);
    float raDepth = rar.y * boR * aspectR * (1.0 - (fineAtria ? 0.41 * RA_COLLAPSE * smoothstep(0.0, 1.5, z - zTopR) : 0.0));
    // the atrium ends at the annulus (decision 64): mirrors classifyHeart
    float tvOff = tvOffsetAt(p.xy);
    float zBotR = TV_CZ + TVZ + tvOff + 0.03;
    czR = (zTopR + zBotR) / 2.0;
    rzR = (zBotR - zTopR) / 2.0;
    float lateralR = (ra.x - x) / rar.x * (fineAtria ? 1.22 : 1.0);
    float indent = raFreeWallDisplacement(RA_COLLAPSE + (fineAtria ? 2.65 * RA_COLLAPSE : 0.0), lateralR,
      (y - ra.y) / (1.2 * rar.y), (z - czR) / rzR * (fineAtria ? 1.66 : 1.0));
    float freeX = x + 0.20 * mobile * smoothstep(0.0, rzR, zBotR - z) - (LA_FREE_WALL_CURVE < 0.5 ? 1.65 / 2.05 : 1.0) * indent;
    float raLevel = (z - czR) / rzR;
    float raBend = effArch * raDepth * (0.30 * raLevel * raLevel + 0.018);
    float dEllRa = sdEllipsoid(vec3(freeX, y, z), vec3(ra.x, ra.y, czR), vec3(rar.x * boR, raDepth, rzR));
    float dFreeRa = smax(dEllRa, ra.y - 0.8 * raDepth - y + raBend, fineAtria ? 0.78 : 0.6);
    // decision 367: the lateral wall rises from the lateral tricuspid hinge (the ring shortens about its septal edge)
    float tvLat = TVS_CX - TVS_R - mix(RA_LATERAL_HINGE_REF_CM, RA_LATERAL_HINGE_CM, LA_FREE_WALL_CURVE);
    float wLatR = (czR - z) / rzR;
    float yArcR = TVS_CY - 0.35 * LA_FREE_WALL_CURVE;
    float shoulderR = fineAtria ? domeFreedom * atrialShoulderOffset(wLatR, zBotR - z) : 0.0;
    float latTopRa = RA_LATERAL_WALL_TOP;
    float dLatR = smax(laLateralWallSdf(-freeX, y, zBotR - z, wLatR, -ra.x, -tvLat + shoulderR, yArcR, RA_LATERAL_WALL_HOLD, latTopRa, 0.0), czR - latTopRa * rzR - z, fineAtria ? 0.42 : 0.001);
    float blendR = laLateralWallBlend(zBotR - z) + 0.13 * effArch * smoothstep(0.15, 0.90, zBotR - z);
    float bodyR = dFreeRa;
    dFreeRa = smin(bodyR, dLatR, blendR);
    raBody = dFreeRa;
    if (fineAtria && indent > 0.0 && lateralR < 0.72 && dFreeRa > 0.0) {
      float u = lateralR / 0.72;
      float slope = 6.0 * (1.0 - u) / (u * (3.0 - 2.0 * u));
      raBody = dFreeRa / (1.0 + indent * slope * 1.22 / (0.72 * rar.x));
    }
    // Mirror the exterior normal projection on the tricuspid return.
    float arcDistance = LA_LATERAL_WALL_HALF_AP_CM - abs(y - yArcR);
    if (fineAtria && !effAnalytic && dFreeRa > 0.0 && arcDistance > 0.0 && dLatR < bodyR + blendR) {
      float span = latTopRa - RA_LATERAL_WALL_HOLD;
      float u = clamp((wLatR - RA_LATERAL_WALL_HOLD) / span, 0.0, 1.0);
      float side = smoothstep(0.0, LA_LATERAL_WALL_ROUND_CM, arcDistance);
      float share = min(1.0, 0.5 + (bodyR - dLatR) / (2.0 * blendR));
      float slope = 6.0 * u * (1.0 - u) * (ra.x - tvLat) * side * share / (span * rzR);
      raBody = dFreeRa / sqrt(1.0 + slope * slope);
    }
    // decision 218
    vec3 amFrom = ra + vec3(RA_ANTEROMEDIAL_FROM_X, RA_ANTEROMEDIAL_FROM_Y, RA_ANTEROMEDIAL_FROM_Z);
    vec3 amTo = vec3(AV_CX + RA_ANTEROMEDIAL_TO_X, AV_CY + RA_ANTEROMEDIAL_TO_Y, AV_CZ + zAnn * ROOT_EXCURSION + RA_ANTEROMEDIAL_TO_Z);
    dFreeRa = smin(dFreeRa, sdCapsule(p, amFrom, amTo, RA_ANTEROMEDIAL_R_CM * boR), RA_ANTEROMEDIAL_BLEND_CM);
    // decision 222
    vec3 msTo = vec3(AV_CX + RA_MEMBRANOUS_TO_X, AV_CY + RA_MEMBRANOUS_TO_Y, AV_CZ + zAnn * ROOT_EXCURSION + RA_MEMBRANOUS_TO_Z);
    float dMs = smax(sdCapsule(p, amTo, msTo, RA_MEMBRANOUS_R_CM * boR), z - zBotR, 0.1);
    dMs = smax(dMs, -max(dEllR - wallT - 0.05, zAnn - 0.25 - z), 0.1);
    dFreeRa = smin(dFreeRa, dMs, 0.3);
    float zTvAnn = TV_CZ + TVZ + tvOff;
    float raWallT = mix(RA_WALL_CM, RA_WALL_ANALYTIC_CM, LA_FREE_WALL_CURVE);
    float hRaAnn = zTvAnn - z;
    float raAnnT = clamp((hRaAnn - 0.08) / 0.27, 0.0, 1.0);
    float raWallHere = raWallT + 0.032 * reshape * raAnnT + (RA_WALL_CM - raWallT) * (1.0 - raAnnT * raAnnT * (3.0 - 2.0 * raAnnT));
    float raaWallT = mix(LAA_WALL_CM, RA_WALL_ANALYTIC_CM, LA_FREE_WALL_CURVE);
    float colX = LA_FREE_WALL_CURVE < 0.5 ? x : x + (freeX - x) * clamp((zTvAnn - z) / max(0.5, zTvAnn - czR), 0.0, 1.0);
    vec2 dOC = vec2(colX - TVS_CX, y - TVS_CY);
    float rhoCol = length(dOC);
    float tvRingDist = rhoCol - TVS_R / tvWarpScale(dOC);
    if (abs(tvRingDist) < 1e-6) tvRingDist = 0.0;
    float riseR = clamp(hRaAnn / max(0.5, zTvAnn - czR), 0.0, 1.0);
    tvRingDist += reshape * riseR * riseR * max(0.0, dFreeRa - tvRingDist);
    float dColumn = max(tvRingDist, czR - z);
    raColumn = max(dColumn, z - zTvAnn);
    float boA = appendageScale(LA_BOOSTER, RA_RESERVOIR, CONTRACTION);
    vec3 raaTipOff = mix(vec3(RAA_TIP_FROM_AV_REF_X, RAA_TIP_FROM_AV_REF_Y, RAA_TIP_FROM_AV_REF_Z), vec3(RAA_TIP_FROM_AV_X, RAA_TIP_FROM_AV_Y, RAA_TIP_FROM_AV_Z), LA_FREE_WALL_CURVE);
    float dRaa = sdRoundCone(p, vec3(RAA_BX, RAA_BY, RAA_BZ), vec3(AV_CX, AV_CY, AV_CZ) + raaTipOff, mix(RAA_BASE_R_REF_CM, RAA_BASE_R_CM, LA_FREE_WALL_CURVE) * boA, mix(RAA_TIP_R_REF_CM, RAA_TIP_R_CM, LA_FREE_WALL_CURVE) * boA);
    dRaa = max(max(smax(dRaa, z - (zBotR - RAA_ABOVE_FLOOR_CM), 0.2), LAA_WALL_CM - vascularDistance), rootT > -90.0 ? LAA_WALL_CM - rootOuter : -1e3);
    raaEpi = dRaa - LAA_WALL_CM;
    if (query == FACE_COLUMN || query == FACE_RAA) {
      float depth = query == FACE_COLUMN ? dColumn : dRaa;
      s.sdf = face < 0 ? -depth : depth - (query == FACE_COLUMN ? raWallHere : raaWallT);
      return false;
    }
    float svc = min(sdCapsule(p, vec3(SVC_AX, SVC_AY, SVC_AZ), vec3(SVC_MX, SVC_MY, SVC_MZ), SVC_R), sdCapsule(p, vec3(SVC_MX, SVC_MY, SVC_MZ), vec3(SVC_BX, SVC_BY, SVC_BZ), SVC_R));
    vec3 cavalNormal;
    vec3 ivcA = vec3(IVC_AX, IVC_AY, IVC_AZ), ivcB = vec3(IVC_BX, IVC_BY, IVC_BZ);
    vec3 ivcEnd = ivcB + vec3(IVC_HEPATIC_X, IVC_HEPATIC_Y, IVC_HEPATIC_Z);
    float dIvc = fineAtria ? venousSegmentDistance(p, cavalRadius(), false, cavalNormal)
      : min(sdCapsule(p, ivcA, ivcB, cavalRadius()), sdCapsule(p, ivcB, ivcEnd, cavalRadius()));
    if (crestLoss > 0.0) {
      float dEpiC = dEllR - wallT;
      dFreeRa -= crestLoss * clamp(dEpiC / 0.05, 0.0, 1.0) * clamp(1.0 - dEpiC / RA_CREST_REACH_CM, 0.0, 1.0);
    }
    float raSleeveWall = 1e3;
    if (TVZ > 0.05) {
      float azN = az < 0.0 ? az + TWO_PI : az;
      float u0 = (azN - RV_AZA) / (RV_AZP - RV_AZA);
      if (u0 > 0.0 && u0 < 1.0) {
        // decision 220
        vec2 dT = vec2(x - TVS_CX, y - TVS_CY);
        float rhoT = length(dT);
        float tvAtt = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : min(1.0, rhoT / max(0.1, 0.35 * TVS_R));
        float tvOffEd = tvOff - (TVS_LIFT + (rhoT > 1e-6 ? TVS_TILTC * (x - TVS_CX) / rhoT : TVS_TILTC)) * tvAtt;
        float zFloorEd = rvFloorZ(TV_CZ, 0.0, 0.0, u0, tvOffEd);
        float zFloorEs = rvFloorZ(TV_CZ, TVZ, PV_Z, u0, tvOff);
        float dSleeveFloor = max(max(zFloorEd - z, z - zFloorEs), rhoT * tvWarpScale(dT) - (TVS_R + RA_SLEEVE_MARGIN_CM));
        float sleeveCutoff = max(max(dFreeRa, raBody), max(raColumn, raaEpi + 0.4)) + 0.5;
        if (dSleeveFloor <= sleeveCutoff) {
          vec4 rr0 = rvRadii(az, z, 0.0, 0.0, 0.0);
          float r0 = length(p.xy);
          raSleeve = max(max(rr0.x + 0.1 - r0, r0 - (rr0.z - RV_FW)), dSleeveFloor);
          if (LA_FREE_WALL_CURVE > 0.5) {
            float antF = clamp((y - (TVS_CY + 0.8)) / 0.5, 0.0, 1.0) * clamp((0.45 - z) / 0.25, 0.0, 1.0);
            if (antF > 0.0) {
              float dClip = dFreeRa - max(0.0, z - zFloorEd);
              if (dClip > raSleeve) raSleeve += antF * (dClip - raSleeve);
            }
          }
          if (z >= zFloorEd || (fineAtria && x < TVS_CX && z >= zFloorEd - raWallHere) || (effAnalytic && dFreeRa >= raWallHere && y <= TVS_CY - 0.5)) raSleeveWall = raSleeve;
        }
      }
    }
    float dFreeRaNoSleeve = dFreeRa;
    dFreeRa = min(dFreeRa, raSleeve);
    // decision 320
    // decision 330: over the fossa the membrane stands between the right atrium and the veins' mouths
    float rVeinDist = rightVeinDistance(p, la, lr, bo, veinZ, veinR, compression);
    float rightVeinClear = min(RA_RIGHT_VEIN_CLEARANCE_CM - rVeinDist, (fo - FOSSA_REACH) * 0.6);
    dFreeRa = smax(dFreeRa, rightVeinClear, 0.2);
    float dFreeRaWall = LA_FREE_WALL_CURVE < 0.5 ? dFreeRa : smax(min(min(dFreeRaNoSleeve, raBody), raSleeveWall), rightVeinClear, 0.2);
    // decision 222
    float sepLaClearRaw = clamp((dLaBody - 0.05) / 0.35, 0.0, 1.0);
    float sepLaClear = sepLaClearRaw * sepLaClearRaw * (3.0 - 2.0 * sepLaClearRaw);
    float sepReleaseGate = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : max(clamp((z - (AV_CZ - 0.2)) / 0.35, 0.0, 1.0), clamp((y - (AV_CY - 0.9)) / 0.35, 0.0, 1.0)) * sepLaClear;
    float septumPlane = x - xRaFace - RA_SEPTAL_RELEASE_CM * relL * sepReleaseGate;
    // the right atrium meets its face of the septum wherever its body comes close (decision 327)
    float uR = (y - ra.y) / raDepth;
    float wR = (z - czR) / rzR;
    float xRaGapRef = LA_FREE_WALL_CURVE < 0.5 ? xRaFace : xFace - IAS_MUSCULAR_ANALYTIC_CM;
    float gapR = xRaGapRef - (ra.x + rar.x * boR * sqrt(max(0.0, 1.0 - uR * uR - wR * wR)));
    float dCrossRa = smax(sdEllipsoid(vec3(ra.x, y, z), vec3(ra.x, ra.y, czR), vec3(rar.x * boR, raDepth, rzR)), ra.y - 0.8 * raDepth - y + raBend, 0.6);
    float raSepBox = max(max(dCrossRa, ra.y - 0.55 * rar.y - y), max(y - (AV_CY - 1.15), z - (AV_CZ - 0.45)));
    float raSepTouch = LA_FREE_WALL_CURVE < 0.5 ? laTouch : min(laTouch, raSepBox);
    float dMedRa = x - (xRaFace - laMedialFaceOffset(gapR, LA_SEPTAL_FLAT_CM));
    float dFlatRa = max(max(max(dMedRa, ra.x - x), max(dCrossRa, raSepTouch)), rightVeinClear);
    // and never within the septum's thickness of the left atrial blood (decision 327)
    float raLaMin = min(tIas, RA_LA_MIN_CM);
    float dR = max(min(smax(dFreeRa, septumPlane, sepBlend), dFlatRa), raLaMin - d);
    // and not where the septum stands (decision 327)
    float iasZMax = LA_FREE_WALL_CURVE < 0.5 ? zAnn + 0.4 : max(zAnn + 0.4, zTvAnn + 0.15);
    float raEllIas = sdEllipsoid(vec3(LA_FREE_WALL_CURVE < 0.5 ? xIas : xRaFace, y, z), vec3(ra.x, ra.y, czR), vec3(rar.x * boR, raDepth, rzR));
    float phIasReach = fineAtria ? overload : 0.0;
    bool raNearForIas = raEllIas < (fineAtria ? 0.55 + 0.20 * phIasReach : 0.45)
      || dFreeRa < 0.28 + 0.16 * phIasReach
      || dFlatRa < 0.25 + 0.12 * phIasReach;
    bool nearRaSept = LA_FREE_WALL_CURVE >= 0.5 && z < iasZMax && raNearForIas && (relL < 0.5 || z < AV_CZ - 0.4);
    bool atCavalRim = fineAtria && svc < RA_WALL_CM && z >= cavalRoof && rVeinDist > 0.0;
    bool iasLaAllowed = nearLaBody && (LA_FREE_WALL_CURVE < 0.5 || raNearForIas || nearRoot || atCavalRim);
    bool inSeptum = x <= xFace && x >= xFace - tIas && (iasLaAllowed || nearRaSept);
    float dRaWithRaa = LA_FREE_WALL_CURVE < 0.5 ? dR : smin(dR, dRaa, 0.22);
    float cavalRim = smax(y - ra.y + 0.66, min(SVC_MX - x - 0.54, svc + 0.4), 0.18);
    float dSvcMouth = max(max(svc, cavalRim), PV_SVC_CLEARANCE_CM - rVeinDist);
    if (fineAtria && query == 0 && !inSeptum && dR >= 0.0 && dIvc >= 0.0 && dIvc < 0.82 && dRaa >= 0.0 && d > raLaMin) {
      float mouth = smin(dR, dIvc, 0.82);
      if (mouth < 0.0) {
        setSample(s, T_BLOOD, mouth, vec3((x - ra.x) / rar.x, (y - ra.y) / rar.y, (z - czR) / rzR), p, 0.0, S_IVC);
        return true;
      }
    }
    if (fineAtria && query == 0 && !inSeptum && dR >= 0.0 && dSvcMouth >= 0.0 && dSvcMouth < 0.22 && dRaa >= 0.0 && d > raLaMin && septumPlane < 0.0) {
      float mouth = svcRoofLumenFillet(dR, dSvcMouth);
      if (mouth < 0.0) {
        setSample(s, T_BLOOD, mouth, vec3((x - ra.x) / rar.x, (y - ra.y) / rar.y, (z - czR) / rzR), p, 0.0, S_SVC);
        return true;
      }
    }
    if (query == 0 && (dR < 0.0 || (LA_FREE_WALL_CURVE >= 0.5 && dRaWithRaa < 0.0 && dRaa >= 0.0 && d > raLaMin)) && !inSeptum) {
      if (LA_FREE_WALL_CURVE >= 0.5) {
        vec3 nEust;
        float memEust;
        float dEust = eustachianValveDistanceClinical(p, nEust, memEust);
        if (dEust < 0.0) {
          setSample(s, T_VALVE, dEust, nEust, p, 0.0, S_RA_WALL);
          s.membraneCm = memEust;
          return true;
        }
      }
      setSample(s, T_BLOOD, dR < 0.0 ? dR : dRaWithRaa, vec3((x - ra.x) / rar.x, (y - ra.y) / rar.y, (z - czR) / rzR), p, 0.0, S_RA_CAV);
      return true;
    }
    float tGapR = LA_FREE_WALL_CURVE < 0.5 ? 0.0 : clamp((gapR - LA_SEPTAL_FLAT_CM) / LA_SEPTAL_TAPER_CM, 0.0, 1.0);
    float medGrad = 1.0 + 12.0 * tGapR * (1.0 - tGapR);
    if (fineAtria && wR < -0.55 && gapR > LA_SEPTAL_FLAT_CM) {
      float wIn = wR + 0.12 * smoothstep(0.55, 0.82, -wR) / rzR;
      float gapIn = xRaGapRef - (ra.x + rar.x * boR * sqrt(max(0.0, 1.0 - uR * uR - wIn * wIn)));
      float innerFace = xRaFace - laMedialFaceOffset(gapIn, LA_SEPTAL_FLAT_CM);
      medGrad = max(medGrad, (dMedRa - (x - innerFace)) / raWallHere);
    }
    float raSepTouchWall = LA_FREE_WALL_CURVE >= 0.5 && !effAnalytic && raSepTouch > 0.0 ? raSepTouch * 0.45 : raSepTouch;
    float dFlatRaWall = max(max(max(dMedRa / medGrad, ra.x - x), max(dCrossRa, raSepTouchWall)), rightVeinClear);
    if (LA_FREE_WALL_CURVE >= 0.5) {
      if (fineAtria) raBody = min(raBody, max(x - xFace, dFlatRaWall));
      else if (dFlatRaWall < RA_WALL_CM) raBody = min(raBody, dFlatRaWall);
      if (dFreeRaNoSleeve < RA_WALL_CM) raBody = min(raBody, dFreeRaNoSleeve);
    }
    float sepS = clamp((dOC.x / max(1e-6, rhoCol) - RA_VESTIBULE_SEPTAL_COS) / RA_VESTIBULE_SEPTAL_RAMP, 0.0, 1.0);
    float vestibuleBlend = 1e-3 + RA_VESTIBULE_UNION_CM * sepS;
    if (fineAtria) {
      raBody = max(raBody - 0.26, smin(raBody, dIvc, 0.82));
      raBody = smin(raBody, raColumn, vestibuleBlend);
      raBody = max(raBody - 0.16, smin(raBody, svc, 0.32));
    }
    if (query == FACE_EPI) return false;
    bool flatRaWall = LA_FREE_WALL_CURVE >= 0.5 && z > zTopR - 0.45 && z < zBotR + raWallHere && dFlatRaWall < dFreeRaWall;
    float dRaWallBase = flatRaWall ? dFlatRaWall : dFreeRaWall;
    float dRaAppendageWall = LA_FREE_WALL_CURVE >= 0.5 && dRaWallBase < raWallHere + 0.04 && dRaa >= 0.0 ? max(0.0, smin(dRaWallBase, dRaa, 0.22)) : dRaWallBase;
    float dRaWallIvc = fineAtria ? max(dRaAppendageWall - 0.26, smin(dRaAppendageWall, dIvc, 0.82)) : dRaAppendageWall;
    float dSvc = fineAtria ? max(svc, smin(cavalRim, raWallHere - dRaWallIvc, 0.08)) : svc;
    float dSvcRoof = max(dSvc, PV_SVC_CLEARANCE_CM - rVeinDist);
    float dRaWall = fineAtria ? svcRoofWallFillet(dRaWallIvc, dSvcRoof, raWallHere) : dRaWallIvc;
    if (query == FACE_RA) {
      s.sdf = face < 0 ? -dRaWall : dRaWall - raWallHere;
      return false;
    }
    if (!inSeptum && dRaWall < raWallHere && (dFreeRaWall < raWallHere || d > raLaMin) && septumPlane < 0.0 && dSvc >= 0.0 && dIvc >= 0.0 && dCs >= 0.0 && dRaa >= 0.0) {
      if (dFreeRaWall < raWallHere && z > czR && smin(dFreeRaWall, tvRingDist, vestibuleBlend) < (fineAtria ? -0.12 * compression * sepS : 0.0) && d > raLaMin) {
        setSample(s, T_BLOOD, dFreeRaWall - raWallHere, vec3((x - ra.x) / rar.x, (y - ra.y) / rar.y, (z - czR) / rzR), p, 0.0, z > TV_CZ + TVZ + tvOff ? S_RV_CAV : S_RA_CAV);
        return true;
      }
      atrialFace = dRaWall < raWallHere - dRaWall ? -FACE_RA : FACE_RA;
      float rnx = flatRaWall ? (dMedRa / medGrad > dCrossRa ? 1.0 : 0.0) : (x - ra.x) / rar.x;
      setSample(s, T_MYO, -min(dRaWall, raWallHere - dRaWall), vec3(rnx, (y - ra.y) / rar.y, (z - czR) / rzR), raWallMaterial(p, ra, freeX, boR, zTopR, zBotR), 0.0, S_RA_WALL);
      return true;
    }
    if (!inSeptum && z > czR - raWallHere && z <= zTvAnn && septumPlane < 0.0 && dSvc >= 0.0 && dIvc >= 0.0 && dCs >= 0.0 && dRaa >= 0.0 && d > raLaMin) {
      if (dColumn < 0.0) {
        setSample(s, T_BLOOD, dColumn, vec3((x - ra.x) / rar.x, (y - ra.y) / rar.y, (z - czR) / rzR), p, 0.0, S_RA_CAV);
        return true;
      }
      if (dColumn < raWallHere) {
        atrialFace = dColumn < raWallHere - dColumn ? -FACE_COLUMN : FACE_COLUMN;
        setSample(s, T_MYO, -min(dColumn, raWallHere - dColumn), vec3(dOC, 0.0), raWallMaterial(p, ra, freeX, boR, zTopR, zBotR), 0.0, S_RA_WALL);
        return true;
      }
    }
    // the right atrial appendage (decision 323)
    // decision 335: the appendage keeps out of the septum and off the left atrial blood
    if (dRaa < 0.0 && !(nearRoot && (inSeptum || d <= raLaMin))) {
      vec3 nRaa = capsuleNormal(p, vec3(RAA_BX, RAA_BY, RAA_BZ), vec3(AV_CX, AV_CY, AV_CZ) + raaTipOff, vec3(0.0, 1.0, 0.0));
      setSample(s, T_BLOOD, dRaa, nRaa, p, 0.0, S_RAA);
      return true;
    }
    if (dRaa < raaWallT) {
      atrialFace = dRaa < raaWallT - dRaa ? -FACE_RAA : FACE_RAA;
      vec3 nRaa = capsuleNormal(p, vec3(RAA_BX, RAA_BY, RAA_BZ), vec3(AV_CX, AV_CY, AV_CZ) + raaTipOff, vec3(0.0, 1.0, 0.0));
      setSample(s, T_MYO, -min(dRaa, raaWallT - dRaa), nRaa, p, 0.0, S_RA_WALL);
      return true;
    }
    if (x <= xFace && x >= xFace - tIas && z < iasZMax && dCs >= 0.0 && ((LA_FREE_WALL_CURVE >= 0.5 && x < xRaFace + (fineAtria ? 0.22 : 0.15)) || mouthLumen >= 0.0)) {
      bool nearRa = LA_FREE_WALL_CURVE < 0.5 ? raEllIas < 0.45 : raNearForIas;
      if (iasLaAllowed || (nearRa && (relL < 0.5 || (LA_FREE_WALL_CURVE >= 0.5 && z < AV_CZ - 0.4)))) {
        float side = xFace - x <= x - xRaFace ? 1.0 : -1.0;
        float iny = 0.0, inz = 0.0;
        if (fo > 1e-4) {
          float rim = side > 0.0 ? 0.0 : iasThicknessSlope(fo, mix(IAS_FOSSA_REF_CM, IAS_FOSSA_CM, LA_FREE_WALL_CURVE), mix(IAS_MUSCULAR_CM, IAS_MUSCULAR_ANALYTIC_CM, LA_FREE_WALL_CURVE));
          float slope = side * (iasBowSlope(fo, CONTRACTION, iasBias) + rim) / fo;
          iny = slope * ((y - FOSSA_Y) / 0.36);
          inz = slope * ((z - FOSSA_Z - IAS_FOSSA_DESCENT_SHARE * zAnn) / 0.49);
        }
        if (side < 0.0 && recoil > 0.0) inz += (0.4 + 0.6 * dilation) * recoil * roll * (1.0 - roll);
        setSample(s, T_MYO, -min(xFace - x, x - (xFace - tIas)), vec3(side, iny, inz), vec3(x + IAS_X - xIas, y, z), 0.0, S_IAS);
        return true;
      }
    }
    if (LA_FREE_WALL_CURVE >= 0.5 && dMedLaWall < laWallHere && x <= xFace && dCs >= 0.0 && mouthLumen >= 0.0) {
      atrialFace = dMedLaWall < laWallHere - dMedLaWall ? -FACE_MEDIAL : FACE_MEDIAL;
      setSample(s, T_MYO, -min(dMedLaWall, laWallHere - dMedLaWall), vec3(-1.0, (y - la.y) / lr.y, (z - czL) / rzL), laWallMaterial(p, la, boL, zTop, zBottom), 0.0, S_LA_WALL);
      return true;
    }
    // appendage
    {
      if (dApp < laaWallT) {
        bool isRefLaa = LA_FREE_WALL_CURVE < 0.5;
        vec3 a0 = vec3(la.x + lr.x * bo * LAA_BASE_X_FRAC, la.y + lr.y * bo * LAA_BASE_Y_FRAC, veinZ + LAA_BASE_Z_OFF_CM);
        vec3 a1 = vec3(a0.x + lr.x * (isRefLaa ? LAA_TIP_DX_FRAC : LAA_TIP_DX_ANALYTIC_FRAC), a0.y + (isRefLaa ? LAA_TIP_DY_CM : LAA_TIP_DY_ANALYTIC_CM), veinZ + LAA_TIP_Z_OFF_CM);
        vec3 nApp = capsuleNormal(p + vec3(lipOffset, 0.0, 0.0), a0, a1, vec3(0.0, 1.0, 0.0));
        if (dApp < 0.0) {
          setSample(s, T_BLOOD, dApp, nApp, p, 0.0, S_LAA);
          return true;
        }
        atrialFace = dApp < laaWallT - dApp ? -FACE_LAA : FACE_LAA;
        setSample(s, T_MYO, -min(dApp, laaWallT - dApp), nApp, p, 0.0, S_LA_WALL);
        s.isLaaWall = true;
        return true;
      }
    }
    // pulmonary veins: towards the hila from the lateral wall (left) and the posteromedial corner (right); mirror of
    // pulmonaryVeins.ts (decision 143)
    for (int i = 0; i < 4; i++) {
      float sx = (i == 0 || i == 2) ? -1.0 : 1.0;
      bool sup = i < 2;
      float dzN = sup ? PV_SUP_Z : PV_INF_Z;
      float kz = sqrt(1.0 - dzN * dzN);
      float t = sx > 0.0 ? (sup ? PV_LEFT_SUP_T : PV_LEFT_INF_T) : PV_RIGHT_T;
      float ea = lr.x * bo * kz, eb = lr.y * bo * kz;
      float pz = veinZ + dzN * veinR;
      if (sx > 0.0) t = veinOstiumAngle(t, la, ea, eb, pz);
      // decisions 330 and 337: a left vein's ostium stays on the atrium in front of the posterior wall plane (pulmonaryVeinSegment)
      float ox = sx < 0.0 && LA_FREE_WALL_CURVE > 0.5
        ? rightVeinOstiumX(la.x, ea, t, IAS_X + IAS_LEFT_FACE_CM + PV_RIGHT_IAS_MIN_OFFSET_CM)
        : la.x + sx * ea * cos(t);
      if (i == 2 && fineAtria) ox = rightInferiorVeinX(ox, IAS_X + IAS_LEFT_FACE_CM);
      vec3 o = vec3(ox, la.y - eb * sin(t), pz);
      float pvX = pulmonaryVeinCourseX(i, compression);
      float pvY = pulmonaryVeinCourseY(i, compression);
      vec3 ePv = o + vec3(pvX, pvY, PV_COURSE[3 * i + 2]);
      float dPv = venousMouthDistance(smax(sdCapsule(p, o, ePv, PV_RADIUS), 0.12 - colDist, 0.2), d);
      if (dPv < PV_WALL_CM) {
        vec3 nPv = capsuleNormal(p, o, ePv, vec3(0.0, -1.0, 0.0));
        if (dPv < 0.0) {
          setSample(s, T_BLOOD, dPv, nPv, p, 0.0, S_PVEIN);
          return true;
        }
        // decision 370: the wall scatters as the atrial wall it continues
        setSample(s, T_MYO, -min(dPv, PV_WALL_CM - dPv), nPv, p, 0.0, S_PVEIN);
        return true;
      }
    }
    // venae cavae and hepatic vein
    {
      // decision 370: the cava's lumen keeps clear of the right pulmonary veins' by both walls
      float dSvcLumen = max(dSvc, PV_SVC_CLEARANCE_CM - rVeinDist);
      if (dSvcLumen < 0.12) {
        vec3 sA = vec3(SVC_AX, SVC_AY, SVC_AZ);
        vec3 sM = vec3(SVC_MX, SVC_MY, SVC_MZ);
        vec3 sB = vec3(SVC_BX, SVC_BY, SVC_BZ);
        vec3 nSvc = sdCapsule(p, sA, sM, SVC_R) <= sdCapsule(p, sM, sB, SVC_R)
          ? capsuleNormal(p, sA, sM, vec3(0.0, 0.0, -1.0))
          : capsuleNormal(p, sM, sB, vec3(0.0, 0.0, -1.0));
        if (dSvcLumen < 0.0) { setSample(s, T_BLOOD, dSvcLumen, nSvc, p, 0.0, S_SVC); return true; }
        setSample(s, T_VESSEL, -min(dSvcLumen, 0.12 - dSvcLumen), nSvc, p, 0.0, S_SVC);
        return true;
      }
      if (classifyInferiorCava(p, dIvc, s)) return true;
    }
    // coronary sinus (decision 321)
    if (dCs < CS_WALL_CM) {
      vec3 nCs = coronarySinusNormal(p, la, lr, veinZ, veinR, zAnn);
      if (dCs < 0.0) {
        setSample(s, T_BLOOD, dCs, nCs, p, 0.0, S_CS);
        return true;
      }
      setSample(s, T_VESSEL, -min(dCs, CS_WALL_CM - dCs), nCs, p, 0.0, S_CS);
      return true;
    }
  }
  return false;
}

float visceralRelief(float atria, float rawEpi) {
  return FINE_ANATOMY > 0.5 && EFFUSION <= 0.0 ? 0.04 * max(0.0, 1.0 - 3.0 * (atria - rawEpi)) : 0.0;
}

float rvLateralThickening(vec3 p) {
  if (p.x >= 0.0 || FINE_ANATOMY < 0.5) return 0.0;
  float level = (p.z - TV_CZ - TVZ) / max(0.5, RV_APEX_FRAC * LV_LEN - TV_CZ - TVZ);
  float lateral = smoothstep(0.7, 2.1, -p.x) * (1.0 - smoothstep(1.0, 3.4, p.y))
    * smoothstep(0.08, 0.32, level) * (1.0 - smoothstep(0.76, 0.97, level));
  float gain = 0.04 + 0.14 * smoothstep(0.27, 0.62, level);
  return gain * smoothstep(0.05, 1.0, CONTRACTION) * lateral / (1.0 + 3.0 * EFFUSION);
}
float atrialSacField(vec3 q, int face, float vascularDistance) {
  int surface = abs(face);
  vec3 still = q + vec3(SWING_X, 0.0, 0.0);
  float col = posteriorColumnDistance(still.x, still.y, still.z, COL_UX, COL_UY, COL_UZ, COL_AX, COL_AY, COL_AZ, COL_SX, COL_SY, COL_SZ, LA_PNX, LA_PNY, LA_PNZ);
  float side = face < 0 ? -1.0 : 1.0;
  if (surface == FACE_PAR) return side * parietalSdf(parietalSacDistance(still.x, still.y, still.z), col);
  float az = fastAtan2(q.y, q.x);
  vec3 root = rootProbe(q), n0;
  float frac, motion, profileDist, inflow, wallT, crestLoss, hinge;
  float d = lvWallFieldsClinical(q, az, root, frac, n0, motion, profileDist, inflow, wallT, crestLoss, hinge);
  float atria = 1e3;
  if (surface != FACE_VENTRICLES) {
    Sample probe;
    probe.sdf = 0.0;
    int unusedFace;
    float raSleeve, raBody, laEpi, raaEpi, raColumn;
    atrialFields(q, az, root, col, vascularDistance, d, wallT, crestLoss, hinge, vec3(LA_CX, LA_CY, LA_CZ),
                 vec3(LA_RX, LA_RY, LA_RZ), face, probe, unusedFace, raSleeve, raBody, laEpi, raaEpi, raColumn);
    if (surface != FACE_EPI) return probe.sdf;
    atria = smin(laEpi, rightAtrialEpi(raSleeve, raBody, raaEpi, raColumn), 0.8);
  }
  vec3 rvc, rvotB;
  float off, dRvU, outflow, rawEpi;
  float rv = rvWallFieldsClinical(q, az, rvc, off, dRvU, outflow, rvotB);
  float paEpi = (EFFUSION > 0.0 && LA_FREE_WALL_CURVE > 0.5)
    ? min(
        sdRoundCone(q, vec3(RVOT_BX, RVOT_BY, RVOT_BZ), vec3(PA_SX, PA_SY, PA_SZ), PA_ROOT_R + PA_WALL_CM, PA_R + PA_WALL_CM),
        sdCapsule(q, vec3(PA_SX, PA_SY, PA_SZ), mix(vec3(PA_SX, PA_SY, PA_SZ), vec3(PA_EX, PA_EY, PA_EZ), 0.46), PA_R + PA_WALL_CM)
      )
    : pulmonaryTrunkEpiDist(q);
  float epi = epicardialDistance(q, root, d, wallT, crestLoss, hinge, rv - rvLateralThickening(q), atria, paEpi, col, rawEpi);
  return face < 0 ? -epi : epi + visceralRelief(atria, rawEpi);
}

vec3 atrialSacGradient(vec3 p, int face, float vascularDistance) {
  vec3 g = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    vec3 v = stencilCorner(i);
    g += v * atrialSacField(p + v * SURFACE_STEP_CM, face, vascularDistance);
  }
  return g;
}
vec3 atrialSacNormal(vec3 p, int face, float vascularDistance, vec3 fallback) {
  return surfaceUnit(atrialSacGradient(p, face, vascularDistance), fallback);
}
`;

export const GLSL_HEART = `${GLSL_HEART_PROLOGUE}${GLSL_ATRIAL_FIELDS}${GLSL_BEFORE_ATRIA}
  // the atria and what they leave the pericardium (cpuGpuParity.test.ts runs both)
  // src/simulator/anatomy/classify/atria.ts: classifyAtria
  // ---------- atria ----------
  vec3 la = vec3(LA_CX, LA_CY, LA_CZ);
  vec3 lr = vec3(LA_RX, LA_RY, LA_RZ);
  int atrialFace;
  float raSleeve, raBody, laEpi, raaEpi, raColumn;
  if (atrialFields(p, az, vec3(rootT, rootRr, rootR), colDist, vascularDistance, dEllR, wallT, crestLoss,
                   zHinge, la, lr, 0, s, atrialFace, raSleeve, raBody, laEpi, raaEpi, raColumn)) {
    if (atrialFace != 0) s.n = atrialSacNormal(p, atrialFace, vascularDistance, s.n);
    return true;
  }
  // end of classifyAtria

  // ---------- RV ----------
  // src/simulator/anatomy/classify/rightVentricle.ts: classifyRightVentricle
  vec3 rvc, rvotB;
  float tvOffRv, dRvU, dRvot;
  // Differentiate the same azimuth that drives the two crescent radii.
  // Preserve the registered path's original azimuth and the preceding LV cut.
  float rvAz = FINE_ANATOMY > 0.5 ? fastAtan2(y, x) : az;
  float dCavRv = rvWallFieldsClinical(p, rvAz, rvc, tvOffRv, dRvU, dRvot, rvotB);
  {
    float dRv = rvc.x;
    float sc = CONTRACTION;
    float fw = rvFreeWallAt(RV_FW, sc, z, TV_CZ + TVZ, RV_APEX_FRAC * LV_LEN, FINE_ANATOMY > 0.5);
    float dTrunk = pulmonaryTrunkDist(p);
    vec3 v = p - rvotB;
    if (dTrunk < 0.0) {
      bool ventricular = dot(v, vec3(PA_DX, PA_DY, PA_DZ)) < 0.0;
      setSample(s, T_BLOOD, dTrunk, v, p, 0.0, ventricular ? S_RVOT : S_PA);
      return true;
    }
    if (dTrunk < PA_WALL_CM && dRvot > 0.0 && dRvU > 0.0 && (LA_FREE_WALL_CURVE < 0.5 || dCavRv > 0.0)) {
      setSample(s, T_VESSEL, -min(dTrunk, PA_WALL_CM - dTrunk), v, p, 0.0, S_PA);
      if (FINE_ANATOMY > 0.5) {
        float side = dTrunk < PA_WALL_CM - dTrunk ? -1.0 : 1.0;
        vec3 g = vec3(0.0);
        for (int i = 0; i < 4; i++) {
          vec3 corner = stencilCorner(i);
          g += corner * (side * pulmonaryTrunkDist(p + corner * SURFACE_STEP_CM));
        }
        s.n = surfaceUnit(g, s.n);
      }
      return true;
    }
    float sc3 = 1.0 - 0.3 * sc;
    fw += rvLateralThickening(p);
    float endo = dCavRv;
    bool hitRv = true;
    bool fine = FINE_ANATOMY > 0.5;
    if (dCavRv < 0.0) {
      bool rvTrab = false;
      if (fine) {
        endo = rvEndocardium(p, rvAz, rvc, dCavRv, dRvU);
        rvTrab = endo > 0.0;
      }
      if (!fine && dRv < 0.0) {
        float L = LV_LEN;
        float rIn = rvc.y, rOut = rvc.z;
        vec3 b0 = vec3(-(rIn + 0.12), -0.2, L * 0.6);
        float rB = rOut - fw * 1.2;
        vec3 b1 = vec3(rB * cos(RV_PAP_AZ), rB * sin(RV_PAP_AZ), L * 0.68);
        float dBand = sdCapsule(p, b0, b1, 0.31);
        if (dBand < 0.0) {
          setSample(s, T_MYO, dBand, vec3(0.0, 0.0, 1.0), p, 0.0, S_MOD_BAND);
          return true;
        }
        float dRp = sdRoundCone(p, vec3(P(RVPAP_BASE), P(RVPAP_BASE + 1), P(RVPAP_BASE + 2)), vec3(P(RVPAP_BASE + 3), P(RVPAP_BASE + 4), P(RVPAP_BASE + 5)), P(RVPAP_BASE + 6), P(RVPAP_BASE + 7));
        if (dRp < 0.0) {
          setSample(s, T_MYO, dRp, vec3(x, y, 0.0), p, 0.0, S_RV_PAP);
          return true;
        }
        float trabDepth = rvReferenceTrabecularDepth(z, L, az);
        rvTrab = trabDepth > 0.0 && length(p.xy) > rIn + 0.12 && dRv + trabDepth > 0.0;
      }
      float rr = length(p.xy); if (rr == 0.0) rr = 1.0;
      // the supraventricular crest between the atrial inflow column and the outflow tract (decision 334)
      float zAnnulus = TV_CZ + TVZ + tvOffRv;
      if (dRvot >= dRvU && dRv >= 0.0 && z <= zAnnulus && dRvot < fw) {
        setSample(s, T_MYO, -min(fw - dRvot, dRvot - dRvU), vec3(x / rr, y / rr, 0.0), p, 0.0, S_RV_WALL);
        rvMaterialFrame(s, p, rvWallMaterialZ(z), dRvot, fw);
        return true;
      }
      setSample(s, rvTrab ? T_MYO : T_BLOOD, rvTrab ? (fine ? -smin(endo, fw - dCavRv, 0.04) : -fw) : endo, vec3(x / rr, y / rr, 0.0), vec3(x / sc3, y / sc3, rvTrab ? rvWallMaterialZ(z) : z), 0.0, rvTrab ? S_RV_WALL : (dRvot < dRvU ? S_RVOT : ((dRv >= 0.0 && z <= zAnnulus) ? S_RA_CAV : S_RV_CAV)));
      if (rvTrab && fine) s.n = rvSurfaceNormalClinical(p, 0.0, s.n);
    } else {
      // decision 367: the free wall ends at its tricuspid hinge
      float ringH = length(p.xy - vec2(TVS_CX, TVS_CY)) - TVS_R;
      bool aboveHinge = z < TV_CZ + TVZ + tvOffRv - LV_WALL_BASAL_OVERHANG_CM && dRvot >= fw + (LA_FREE_WALL_CURVE < 0.5 ? 0.0 : 0.35) && ringH > -RV_HINGE_INNER_CM && ringH < RV_HINGE_REACH_CM && (LA_FREE_WALL_CURVE < 0.5 || y <= TVS_CY + 1.8);
      hitRv = dCavRv < fw && !aboveHinge;
      if (hitRv) {
        float rr = length(p.xy); if (rr == 0.0) rr = 1.0;
        endo = rvEndocardium(p, rvAz, rvc, dCavRv, dRvU);
        setSample(s, T_MYO, -min(endo, fw - dCavRv), vec3(x / rr, y / rr, 0.0), vec3(x / sc3, y / sc3, rvWallMaterialZ(z)), 0.0, S_RV_WALL);
        s.n = rvSurfaceNormalClinical(p, endo < fw - dCavRv ? -1.0 : 1.0, s.n);
      }
    }
    if (hitRv) {
      bool wall = s.structure == S_RV_WALL;
      if (wall) rvMaterialFrame(s, p, s.m.z, dCavRv, fw);
      if (fine && (wall || dRv < 0.0)) rvMuscles(p, rvAz, rvc, endo, dCavRv, wall, s);
      return true;
    }
  }
  // end of classifyRightVentricle

  // ---------- pericardium & effusion ----------
  // the block classify/pericardium.ts mirrors, given what the earlier blocks leave (cpuGpuParity.test.ts runs both)
  // src/simulator/anatomy/classify/pericardium.ts: classifyPericardium
  {
    float dPaEpi = (EFFUSION > 0.0 && LA_FREE_WALL_CURVE > 0.5)
      ? min(
          sdRoundCone(p, vec3(RVOT_BX, RVOT_BY, RVOT_BZ), vec3(PA_SX, PA_SY, PA_SZ), PA_ROOT_R + PA_WALL_CM, PA_R + PA_WALL_CM),
          sdCapsule(p, vec3(PA_SX, PA_SY, PA_SZ), mix(vec3(PA_SX, PA_SY, PA_SZ), vec3(PA_EX, PA_EY, PA_EZ), 0.46), PA_R + PA_WALL_CM)
        )
      : pulmonaryTrunkEpiDist(p), rawEpi;
    float atria = smin(laEpi, rightAtrialEpi(raSleeve, raBody, raaEpi, raColumn), 0.8);
    float dEpi = epicardialDistance(p, vec3(rootT, rootRr, rootR), dEllR, wallT, crestLoss, zHinge, dCavRv - rvLateralThickening(p), atria, dPaEpi, colDist, rawEpi);
    int surface = atria - rawEpi > AV_GROOVE_BLEND_CM + 0.1 ? FACE_VENTRICLES : FACE_EPI;
    // over an effusion the parietal layer is the fixed sac (pericardium.ts ParietalSac), read before the swing, thin
    // still parietal sac (ParietalSac already incorporates oblique sinus thinning and motion clearance)
    float par = EFFUSION > 0.0 ? parietalSdf(parietalSacDistance(p0.x, p0.y, p0.z), colDist) : 1e3;
    vec3 nEpi = n0;
    if (dEpi < 0.0) {
      setSample(s, T_FAT, dEpi, nEpi, p, 0.0, S_EPI_FAT);
      return true;
    }
    float visceral = PERICARDIUM_CM - visceralRelief(atria, rawEpi);
    if (dEpi < visceral) {
      float de = max(dEpi, 0.0);
      setSample(s, T_PERI, -min(de, visceral - de), nEpi, p, 0.0, S_PERI);
      s.n = atrialSacNormal(p, dEpi < visceral - dEpi ? -surface : surface, vascularDistance, s.n);
      return true;
    }
    if (par < 0.0) {
      if (LA_FREE_WALL_CURVE > 0.5 && par < -PERICARDIUM_CM) {
        float cuff = max(pulmonaryTrunkDist(p) - PA_WALL_CM - 0.23, par + PERICARDIUM_CM);
        if (cuff < 0.0) {
          setSample(s, T_FAT, cuff, nEpi, p, 0.0, S_EPI_FAT);
          return true;
        }
      }
      setSample(s, T_FLUID, max(par, visceral - dEpi), nEpi, p, 0.0, S_EFFUSION);
      return true;
    }
    if (par < PERICARDIUM_CM) {
      setSample(s, T_PERI, -min(par, PERICARDIUM_CM - par), nEpi, p0, 0.0, S_PERI);
      s.n = atrialSacNormal(p, par < PERICARDIUM_CM - par ? -FACE_PAR : FACE_PAR, vascularDistance, s.n);
      return true;
    }
    // outside the sac: distance beyond the parietal pericardium or the wall of the ascending aorta (decision 144)
    float dSac = min(dEpi - visceral, par - PERICARDIUM_CM);
    float dRoot = rootT > -90.0 ? rootRr - rootR - 0.2 : dSac;
    float dContact = rootT > -90.0 && FINE_ANATOMY > 0.5 && EFFUSION <= 0.0
      ? smin(dSac, dRoot, 0.2) : min(dSac, dRoot);
    // decision 336: in front of the pulmonary trunk the mediastinum's fat stands between the trunk and the lung
    float dTrunkFront = trunkFrontDist(p, dPaEpi);
    s.sdf = min(min(dContact, vascularDistance), dTrunkFront);
  }
  return false;
}
`;
