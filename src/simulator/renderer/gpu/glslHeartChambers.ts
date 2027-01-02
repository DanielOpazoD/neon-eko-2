import { BASAL_ANNULAR_CUFF_CM } from '@/simulator/anatomy/basalMotion';
import { Surface, SURFACE_STEP_CM } from '@/simulator/anatomy/classify/surfaceGradient';
import {
  AORTIC_ARCH_SEGMENTS_END,
  AORTIC_ASCENDING_SEGMENTS,
  AORTIC_BRANCH_WALL_CM,
  AORTIC_EXTENSION_SEGMENTS,
  AORTIC_EXTENSION_WALL_CM,
  AORTIC_OSTIUM_BLEND_CM,
} from '@/simulator/anatomy/aorticExtension';
import { VASCULAR_JOIN_EPS_CM } from '@/simulator/anatomy/vascularTube';
import { ROOT_TUBE_END_T } from '@/simulator/anatomy/classify/root';
import { LPA_LUMEN_SHARE, PA_BIFURCATION_BLEND_CM, PA_WALL_CM, RPA_DISTAL_SCALE } from '@/simulator/anatomy/greatVessels';
import { SCAR_WALL_THIN_FRAC, WALL_MODULATION_GAIN } from '@/simulator/anatomy/lvWall';
import { WALL_MOTION_BORDER_DEG, WALL_MOTION_BORDER_LEVEL } from '@/simulator/anatomy/lvGeometry';
import { G_TAB } from '@/simulator/anatomy/lvShape';
import { MYO_COS_SERIES, MYO_SINC_SERIES } from '@/simulator/anatomy/myoFrame';
import { PV_LEFT_SUP_Y_ANALYTIC, PV_RIGHT_SUP_X_ANALYTIC } from '@/simulator/anatomy/pulmonaryVeins';

function rotationPolynomial(series: readonly number[]): string {
  return series.map(v => v.toExponential(16)).reduceRight((sum, v) => `(${v} + t * ${sum})`);
}

// Both fields use exactly the same AHA ring interpolation. The delay
// field is the precomputed longitudinal position difference for this frame.
function regionalField(suffix: '' | 'Lag', base: string) {
  return /* glsl */ `
float wall${suffix}MotionSegment(float id) {
  return min(1.0, P(${base} + int(id + 0.5)));
}
// lvGeometry.ts ringMotion: n segments from id first, blended by a smoothstep over the borders
float wall${suffix}MotionRing(float deg, float n, float offsetDeg, float first) {
  float span = 360.0 / n;
  float u = (deg + offsetDeg) / span;
  float k = floor(u);
  float f = u - k;
  float hw = ${WALL_MOTION_BORDER_DEG.toFixed(8)} / span;
  float here = wall${suffix}MotionSegment(first + (k - 1.0 - n * floor((k - 1.0) / n)));
  if (f < hw) {
    float prev = wall${suffix}MotionSegment(first + (k - 2.0 - n * floor((k - 2.0) / n)));
    return prev + (here - prev) * smoothstep(-hw, hw, f);
  }
  if (f > 1.0 - hw) {
    float next = wall${suffix}MotionSegment(first + (k - n * floor(k / n)));
    return here + (next - here) * smoothstep(1.0 - hw, 1.0 + hw, f);
  }
  return here;
}
// lvGeometry.ts lvRegionalMotion: basal, mid and apical rings blended across the level borders, the cap (17) at the end
${suffix ? '' : '// src/simulator/anatomy/lvGeometry.ts: lvRegionalMotion'}
float lvRegional${suffix}Motion(float az, float levelFrac) {
  float raw = (az - (RV_AZA + RV_AZP) * 0.5) * 180.0 / PI + 180.0;
  float deg = raw - 360.0 * floor(raw / 360.0);
  float h = ${WALL_MOTION_BORDER_LEVEL.toFixed(8)};
${suffix ? `  if (levelFrac < 1.0 / 3.0 + h) {
    float basal = wall${suffix}MotionRing(deg, 6.0, 0.0, 1.0);
    if (levelFrac <= 1.0 / 3.0 - h) return basal;
    float mid = wall${suffix}MotionRing(deg, 6.0, 0.0, 7.0);
    return basal + (mid - basal) * smoothstep(1.0 / 3.0 - h, 1.0 / 3.0 + h, levelFrac);
  }
  if (levelFrac < 2.0 / 3.0 + h) {
    float mid = wall${suffix}MotionRing(deg, 6.0, 0.0, 7.0);
    if (levelFrac <= 2.0 / 3.0 - h) return mid;
    float apical = wall${suffix}MotionRing(deg, 4.0, 45.0, 13.0);
    return mid + (apical - mid) * smoothstep(2.0 / 3.0 - h, 2.0 / 3.0 + h, levelFrac);
  }` : `  if (levelFrac < 2.0 / 3.0 + h) {
    float basal = wallMotionRing(deg, 6.0, 0.0, 1.0);
    if (levelFrac <= 1.0 / 3.0 - h) return basal;
    float free = wallMotionRing(deg, 6.0, 0.0, 7.0);
    float scar = smoothstep(0.0, 0.04, basal) * (1.0 - smoothstep(0.10, 0.32, basal))
      * (1.0 - smoothstep(0.10, 0.30, free));
    float restraint = scar * max(0.0, free - basal)
      * (0.07 + 1.02 * smoothstep(0.10, 0.18, free));
    float mid = free - restraint * (1.0 - 3.27 * smoothstep(0.47, 0.65, levelFrac));
    if (levelFrac < 1.0 / 3.0 + h)
      return basal + (mid - basal) * smoothstep(1.0 / 3.0 - h, 1.0 / 3.0 + h, levelFrac);
    if (levelFrac <= 2.0 / 3.0 - h) return mid;
    float apical = wallMotionRing(deg, 4.0, 45.0, 13.0);
    float s = smoothstep(2.0 / 3.0 - h, 2.0 / 3.0 + h, levelFrac);
    return mid + (apical - mid) * s;
  }`}
  float apical = wall${suffix}MotionRing(deg, 4.0, 45.0, 13.0);
  if (levelFrac <= 1.0 - h) return apical;
  float t = smoothstep(1.0 - h, 1.0, levelFrac);
  return apical * (1.0 - t) + wall${suffix}MotionSegment(17.0) * t;
}
`;
}

/**
 * GLSL chamber & great-vessel geometry helpers (LV bullet profile, wall thickness, RV crescent
 * & inflow, aortic extension, pulmonary trunk, pulmonary veins, and coronary sinus).
 * Extracted verbatim from `glslHeart.ts`.
 */
export const GLSL_HEART_CHAMBERS = /* glsl */ `
vec3 laWallMaterial(vec3 p, vec3 la, float scale, float top, float bottom) {
  float basal = clamp((p.z - top) / (bottom - top), 0.0, 1.0);
  return vec3(la.xy + (p.xy - la.xy) / scale, p.z - ZANN * basal);
}
vec3 raWallMaterial(vec3 p, vec3 ra, float freeX, float scale, float top, float bottom) {
  float basal = clamp((p.z - top) / (bottom - top), 0.0, 1.0);
  return vec3(ra.xy + (vec2(freeX, p.y) - ra.xy) / scale, p.z - TVZ * mix(RA_ROOF_DESCENT_SHARE, 1.0, basal));
}
vec3 capsuleNormal(vec3 p, vec3 a, vec3 b, vec3 fb) {
  vec3 d = b - a;
  float len2 = dot(d, d);
  float t = len2 > 1e-8 ? clamp(dot(p - a, d) / len2, 0.0, 1.0) : 0.0;
  vec3 n = p - (a + t * d);
  return dot(n, n) > 1e-10 ? n : fb;
}
float rvWallMaterialZ(float z) {
  float apex = RV_APEX_FRAC * LV_LEN;
  return z - TVZ * clamp((apex - z) / max(0.5, apex - TV_CZ - TVZ), 0.0, 1.0);
}
// src/simulator/anatomy/myoFrame.ts: myoCos
float myoCos(float angle) {
  float t = angle * angle;
  return ${rotationPolynomial(MYO_COS_SERIES)};
}
// src/simulator/anatomy/myoFrame.ts: myoSin
float myoSin(float angle) {
  float t = angle * angle;
  return angle * ${rotationPolynomial(MYO_SINC_SERIES)};
}
// Material basis and the normalized action of F and cof(F) (myoFrame.ts).
void transportMyoFrameDeg(out MyoFrame h, float u, vec3 m, float ct, float st,
                          float circumStretch, float longStretch, float shear, float slope, float slope0, float helixDeg) {
  h.u = u;
  h.m = m;
  float r = length(m.xy);
  vec2 er0 = r > 1e-7 ? m.xy / r : vec2(1.0, 0.0);
  vec2 er = vec2(ct * er0.x - st * er0.y, st * er0.x + ct * er0.y);
  float alpha = (helixDeg * PI) / 180.0;
  float a = myoCos(alpha), b = myoSin(alpha);
  float z0 = 1.0 / sqrt(1.0 + slope0 * slope0);
  h.n0 = vec3(er0, -slope0) * z0;
  h.f0 = vec3(a * vec2(-er0.y, er0.x) + b * z0 * slope0 * er0, b * z0);
  h.s0 = cross(h.n0, h.f0);
  float z = 1.0 / sqrt(1.0 + slope * slope);
  h.n = vec3(er, -slope) * z;
  float p = circumStretch * a + shear * b, q = longStretch * b;
  h.f = vec3(p * vec2(-er.y, er.x) + q * z * slope * er, q * z) / sqrt(p * p + q * q);
  h.s = cross(h.n, h.f);
}
void transportMyoFrame(out MyoFrame h, float u, vec3 m, float ct, float st,
                       float circumStretch, float longStretch, float shear, float slope, float slope0) {
  float helixDeg = MYO_HELIX_ENDO_DEG + (MYO_HELIX_EPI_DEG - MYO_HELIX_ENDO_DEG) * u;
  transportMyoFrameDeg(h, u, m, ct, st, circumStretch, longStretch, shear, slope, slope0, helixDeg);
}
// src/simulator/anatomy/lvWall.ts: wallStretch
float wallStretch(float thickK, float motion) {
  return max(0.6, 1.0 + (thickK - 1.0) * motion);
}
// src/simulator/anatomy/basalMotion.ts
float longitudinalLevel(float z, float plane, float apex, float cuff) {
  return clamp((z - plane - cuff) / max(1.0, apex - plane - cuff), 0.0, 1.0);
}
float myocardialZ(float z, float base, float apex, float excursion, float cuff) {
  return z - excursion * (1.0 - longitudinalLevel(z, base + excursion, apex, cuff));
}
// TAPSE-corrected RV free-wall chart (rv.ts).
void rvMaterialFrame(inout Sample s, vec3 p, float z0, float d, float fw) {
  float r = length(p.xy);
  float u = clamp(d / fw, 0.0, 1.0);
  float r0 = LV_RMAX_ED + LV_IVSD + 0.5 * RV_T + (d / fw) * RV_FW;
  float apex = RV_APEX_FRAC * LV_LEN;
  if (BASAL_MOTION > 0.5) z0 = myocardialZ(p.z, TV_CZ, apex, BASAL_RV, ${BASAL_ANNULAR_CUFF_CM.toFixed(8)});
  float span = max(0.5, apex - TV_CZ - TVZ);
  float ls = p.z > apex - span && p.z < apex ? span / max(0.5, span + TVZ) : 1.0;
  float nr = dot(s.n.xy, p.xy) / max(1e-7, r);
  float slope = -s.n.z * nr / max(0.01, nr * nr);
  float scale = r0 / max(1e-7, r);
  float helixDeg = FINE_ANATOMY > 0.5 ? rvHelixDeg(u) : MYO_HELIX_ENDO_DEG + (MYO_HELIX_EPI_DEG - MYO_HELIX_ENDO_DEG) * u;
  transportMyoFrameDeg(s.myo, u, vec3(p.xy * scale, z0), 1.0, 0.0, max(1e-7, r / r0),
                       ls * sqrt(1.0 + slope * slope), 0.0, slope, 0.0, helixDeg);
}
// ---- LV bullet profile (lvShape.ts) ----
float lvReferenceProfile(float zeta) {
  if (zeta < 0.0) {
    float v = zeta / LV_ZETATOP;
    return v >= 1.0 ? 0.0 : LV_G0 * sqrt(1.0 - v * v);
  }
  if (zeta <= LV_ZETAMAX) {
    float u = 1.0 - zeta / LV_ZETAMAX;
    return max(0.0, 1.0 - (1.0 - LV_G0) * u * u);
  }
  if (zeta >= 1.0) return 0.0;
  float s = (zeta - LV_ZETAMAX) / (1.0 - LV_ZETAMAX);
  return sqrt(max(0.0, 1.0 - pow(s, LV_N)));
}
float lvReferenceSlope(float zeta) {
  if (zeta < 0.0) {
    float v = zeta / LV_ZETATOP;
    if (v >= 0.999) return 6.0;
    return -LV_G0 * v / LV_ZETATOP / sqrt(1.0 - v * v);
  }
  if (zeta <= LV_ZETAMAX) {
    float u = 1.0 - zeta / LV_ZETAMAX;
    return 2.0 * (1.0 - LV_G0) * u / LV_ZETAMAX;
  }
  if (zeta >= 1.0) return -6.0;
  float s = (zeta - LV_ZETAMAX) / (1.0 - LV_ZETAMAX);
  float sn = pow(s, LV_N);
  float d = -((LV_N / 2.0) * pow(s, LV_N - 1.0)) / sqrt(max(1e-9, 1.0 - sn)) / (1.0 - LV_ZETAMAX);
  return max(-6.0, d);
}
// src/simulator/anatomy/lvShape.ts: lvApicalTaper
float lvApicalTaper(float az, float level, float radialScale) {
  float u = (level - 0.76) / 0.23;
  float w = max(0.0, 1.0 - u * u);
  float apical = apicalBundleWeight(az);
  float lateral = cos(az - 0.42);
  return radialScale * w * w * (((0.20 + 0.15 * smoothstep(0.66, 0.86, level)) + 0.22 * apical * lateral * lateral) * u - 0.038 * cos(az + 0.57));
}
// src/simulator/anatomy/lvShape.ts: lvProfileGExact
float lvProfileG(float zeta) {
  return lvReferenceProfile(zeta);
}
// src/simulator/anatomy/lvShape.ts: lvProfileDGExact
float lvProfileDG(float zeta) {
  return lvReferenceSlope(zeta);
}
// src/simulator/anatomy/lvShape.ts: lvCavityRadius
float lvCavityRadius(float az, float z) {
  float zeta = (z - ZANN) / max(LENGTH_NOW, 1e-3);
  // decision 226
  float w = lvNeckWeight(zeta);
  float S = 1.0 + LV_NECK_K * w, ox = LV_NECK_X * w;
  float rho = LV_RMAX * lvProfileG(zeta);
  float c = cos(az), sn = sin(az) / LV_RATIO;
  float a = c * c * S * S + sn * sn, b = c * ox * S * S;
  return (b + sqrt(max(0.0, b * b - a * (ox * ox * S * S - rho * rho)))) / a;
}
// src/simulator/anatomy/lvShape.ts: lvRadialOffsetFactor
float lvRadialOffsetFactor(float az, float z) {
  float zeta = (z - ZANN) / max(LENGTH_NOW, 1e-3);
  float drdz = LV_RMAX * lvProfileDG(zeta) * ellipseFactor(LV_RATIO, az) / max(LENGTH_NOW, 1e-3);
  return sqrt(1.0 + min(9.0, drdz * drdz));
}
// signed distance to the tabulated cavity surface (polar table from the centre LV_PZC); writes the normal
// src/simulator/anatomy/lvShape.ts: lvCavitySdf
float lvCavitySdf(float xs, float y, float z, out vec3 n) {
  // decision 226
  float level = (z - ZANN) / max(LENGTH_NOW, 1e-3);
  float w = lvNeckWeight(level);
  float sx = 1.0 + LV_NECK_K * w;
  float xr = xs - LV_NECK_X * w;
  float xn = xr * sx;
  float ys = y / LV_RATIO;
  float rho2 = xn * xn + ys * ys;
  float rho = sqrt(rho2);
  float dz = z - LV_PZC;
  float phi = rho > 1e-9 ? atan(rho, dz) : (dz >= 0.0 ? 0.0 : PI);
  float rad = sqrt(rho2 + dz * dz);
  float nb = float(LV_PROF_BINS - 1);
  // up to the table's last interval, as lvShape.ts (N − 1.0001 for N bins): nb − 1.0001 stopped one bin short and held
  // the last 1.9° about the basal pole (the axis through the mitral orifice) at the second-to-last bin, 0.09-0.16 mm off
  float fk = clamp(phi / PI * nb, 0.0, nb - 0.0001);
  int k = int(floor(fk));
  float t = fk - float(k);
  float R = P(LV_PROF_R_BASE + k) + (P(LV_PROF_R_BASE + k + 1) - P(LV_PROF_R_BASE + k)) * t;
  float S = P(LV_PROF_S_BASE + k) + (P(LV_PROF_S_BASE + k + 1) - P(LV_PROF_S_BASE + k)) * t;
  float sinP = rad > 1e-9 ? rho / rad : 0.0;
  float cosP = rad > 1e-9 ? dz / rad : 1.0;
  float slope = FINE_ANATOMY > 0.5 && level > 0.82 && rad > R
    ? S * (1.0 - smoothstep(0.0, 0.2, LV_LEN - LV_APEX_Z) * smoothstep(0.82, 1.0, level) * cosP * cosP * (1.0 - R / rad)) : S;
  float f = 1.0 / sqrt(1.0 + slope * slope);
  float nr = sinP - slope * cosP, nz = cosP + slope * sinP;
  float ir = rho > 1e-9 ? 1.0 / rho : 0.0;
  n = vec3(nr * xn * ir * sx, nr * ys * ir / LV_RATIO, nz);
  float q = rho2 > 1e-12 ? sqrt((xr * xr + LV_RATIO * LV_RATIO * ys * ys) / rho2) : 1.0;
  float corr = 1.0 - (1.0 - q) * sinP * sinP;
  return (rad - R) * f * corr;
}

// ---- regional wall motion (lvGeometry.ts), continuous across the AHA segment borders ----
${regionalField('', 'SEG_AMP_BASE')}
${regionalField('Lag', 'SEG_LAG_BASE')}
// src/simulator/anatomy/basalMotion.ts: longitudinalLag
float longitudinalLag(float az, float level, float lat) {
  return LV_LAG_CM != 0.0 ? (LV_LAG_CM + LV_LAG_DELTA_CM * lat) * lvRegionalLagMotion(az, level) : 0.0;
}
// the field, or 1 without reading it when the case has no regional abnormality: SEG_AMP[0], which no AHA id uses, holds
// the heart's regionalMeanFrac (paramLayout.ts), 0 exactly when the field is 1 everywhere
float lvMotionAt(float az, float levelFrac) {
  return P(SEG_AMP_BASE) > 0.0 ? lvRegionalMotion(az, levelFrac) : 1.0;
}
// lvGeometry.ts regionalCavityOffset: an akinetic wall keeps its end-diastolic radius, a dyskinetic one bulges past it
// src/simulator/anatomy/lvGeometry.ts: regionalCavityOffset
float regionalCavityOffset(float az, float levelFrac, float motion) {
  return motion < 1.0 ? (1.0 - motion) * (LV_RMAX_ED - LV_RMAX) * lvProfileG(levelFrac) * ellipseFactor(LV_RATIO, az) : 0.0;
}

// lvWall.ts wallThicknessAt: ivsd between the RV insertions, lvpwd on the free wall (septalShare); the wall gains the share
// of the normal thickening that it makes of the normal excursion (motion)
// src/simulator/anatomy/lvWall.ts: wallThicknessAt
float wallThicknessAt(float az, float levelFrac, float motion) {
  float sep = septalShare(az, RV_AZA, RV_AZP);
  float tBase = LV_LVPWD + (LV_IVSD - LV_LVPWD) * sep;
  float cap = FINE_ANATOMY > 0.5 ?
    0.06 * max(0.0, min(LV_IVSD, LV_LVPWD) - 1.0) * smoothstep(0.85, 1.0, levelFrac) : 0.0;
  float apicalThin = FINE_ANATOMY > 0.5
    ? 1.0 - 0.24 * (1.0 - sep) * smoothstep(0.76, 0.84, levelFrac) * (1.0 - smoothstep(0.92, 0.98, levelFrac))
    : 1.0;
  float midOrg = FINE_ANATOMY > 0.5
    ? 1.0 + (0.025 * sin(3.0 * az) + 0.015 * sin(6.0 * az)) * smoothstep(0.51, 0.64, levelFrac) * (1.0 - smoothstep(0.74, 0.88, levelFrac))
    : 1.0;
  float tED = tBase * axialWallFactor(levelFrac, APEX_T / tBase) * apicalThin * midOrg + cap;
  float wallMod = 1.0 + ${WALL_MODULATION_GAIN.toFixed(8)} * (lat(vec3(cos(az) * 1.6 + 7.3, sin(az) * 1.6 + 2.1, levelFrac * 2.4), 3) - 0.5) * (1.0 - levelFrac * levelFrac);
  float scar = (LA_FREE_WALL_CURVE >= 0.5 && SCAR_IB_DB > 0.0) ? clamp((0.5 - motion) / 0.4, 0.0, 1.0) : 0.0;
  return tED * max(0.6, 1.0 + (LV_THICK_K - 1.0) * motion) * wallMod * (1.0 - ${SCAR_WALL_THIN_FRAC.toFixed(8)} * scar);
}

// Embed layers at a fixed untwisted material label in the ED profile (lvGeometry.ts).
void lvMaterialFrame(inout Sample s, float d, vec3 uv, float rs, float ls, float motion,
                     float ct, float st, float twistPerCm, vec3 normal) {
  vec2 xy = vec2(uv.x * ct + uv.y * st, -uv.x * st + uv.y * ct);
  float baseRadius = length(xy);
  float radius = rs * baseRadius;
  float az0 = baseRadius > 1e-7 ? atan(xy.y, xy.x) : 0.0;
  float level = clamp(1.0 + uv.z / LV_LEN, 0.0, 1.0);
  float motion0 = lvMotionAt(az0, level);
  float stretch = wallStretch(LV_THICK_K, motion);
  float z0 = uv.z > 0.0 ? uv.z * ls / stretch : uv.z;
  float d0 = d < 0.0 ? d / stretch :
    s.transmural * wallThicknessAt(az0, level, motion0) / wallStretch(LV_THICK_K, motion0)
    * septalCrestFactor(az0, z0 + LV_LEN);
  float layerRadius = LV_RMAX_ED * ellipseFactor(LV_RATIO, az0) + d0;
  float layerLength = LV_LEN + d0;
  float t = max(0.0, (LV_LEN + z0) / layerLength);
  float r0 = layerRadius * lvReferenceProfile(t);
  float slope0 = layerRadius * lvReferenceSlope(t) / layerLength;
  if (level < LV_NECK_ZETA) {
    float h = 1.0 + z0 / LV_LEN;
    float w = lvNeckWeight(h);
    float dw = -2.0 * sqrt(w) / (LV_NECK_ZETA * LV_LEN);
    float k = 1.0 + LV_NECK_K_ED * w, ox = LV_NECK_X_ED * w;
    float c = cos(az0), sn = sin(az0) / LV_RATIO;
    float a = c * c * k * k + sn * sn, b = c * ox * k * k;
    float rho = LV_RMAX_ED * lvReferenceProfile(h);
    float root = sqrt(max(0.0, b * b - a * (ox * ox * k * k - rho * rho)));
    float neck = (b + root) / a, xr = neck * c - ox;
    float dr = (rho * LV_RMAX_ED * lvReferenceSlope(h) / LV_LEN
      - k * xr * (LV_NECK_K_ED * xr - k * LV_NECK_X_ED) * dw) / max(1e-6, root);
    float blend = 1.0 - smoothstep(0.5 * LV_NECK_ZETA, LV_NECK_ZETA, level);
    slope0 += blend * (dr - slope0);
    r0 += blend * (neck + d0 * sqrt(1.0 + dr * dr) - r0);
  }
  float slope = -normal.z / max(1e-6, length(normal.xy));
  float arc = sqrt(1.0 + slope * slope), arc0 = sqrt(1.0 + slope0 * slope0);
  float scale = baseRadius > 1e-7 ? r0 / baseRadius : 1.0;
  float circumStretch = r0 > 1e-7 ? radius / r0 : rs;
  transportMyoFrame(s.myo, s.transmural, vec3(xy * scale, z0), ct, st, circumStretch,
                    ls * arc / arc0, radius * twistPerCm / arc0, slope, slope0);
}

// The mid-apical RV field and its Jacobian must use the same piecewise
// linear profile as rv.ts. Return g, dg and their two axial derivatives.
vec4 rvBodyProfile(float level) {
  float bins = ${G_TAB}.0;
  float f = (level - LV_ZETATOP) / (1.0 - LV_ZETATOP) * bins;
  int i = int(min(bins - 1.0, floor(f)));
  vec2 v = vec2(P(RV_PROFILE_G_BASE + i), P(RV_PROFILE_DG_BASE + i));
  vec2 delta = vec2(P(RV_PROFILE_G_BASE + i + 1), P(RV_PROFILE_DG_BASE + i + 1)) - v;
  return vec4(v + delta * (f - float(i)), delta * (bins / ((1.0 - LV_ZETATOP) * LENGTH_NOW)));
}

// Septal half of the D-chord: the flattened septum gives it to the ventricle, whose free wall stays.
// src/simulator/anatomy/lvWall.ts: septalDChordGapCm
float septalDChordGapCm(float shiftCm, float az, float levelFrac) {
  if (shiftCm <= 0.36 || levelFrac <= 0.30 || levelFrac >= 0.96) return 0.0;
  float dSepRaw = az - 2.35;
  float dSep = dSepRaw - TWO_PI * floor(dSepRaw / TWO_PI + 0.5);
  if (abs(dSep) >= 0.75) return 0.0;
  float zw = smoothstep(0.30, 0.42, levelFrac) * (1.0 - smoothstep(0.86, 0.96, levelFrac));
  float edGain = smoothstep(0.36, 0.50, shiftCm);
  float esFade = 1.0 - 0.68 * smoothstep(0.62, 0.86, shiftCm);
  float u = 1.0 - (dSep / 0.75) * (dSep / 0.75);
  return 0.62 * edGain * esFade * u * u * zw;
}

// src/simulator/anatomy/lvWall.ts: septalDChordRadialCm
float septalDChordRadialCm(float shiftCm, float az, float levelFrac) {
  if (shiftCm <= 0.36 || levelFrac <= 0.30 || levelFrac >= 0.96) return 0.0;
  float zw = smoothstep(0.30, 0.42, levelFrac) * (1.0 - smoothstep(0.86, 0.96, levelFrac));
  if (zw <= 0.0) return 0.0;
  float edGain = smoothstep(0.36, 0.50, shiftCm);
  float esFade = 1.0 - 0.68 * smoothstep(0.62, 0.86, shiftCm);
  float midAz = 0.5 * (RV_AZA + RV_AZP);
  float dMidRaw = az - midAz;
  float dMid = dMidRaw - TWO_PI * floor(dMidRaw / TWO_PI + 0.5);
  float c2 = -cos(2.0 * dMid);
  float oval = c2 > 0.0 ? (0.26 * edGain * (0.65 + 0.35 * esFade)) * c2 * c2 : 0.0;
  return septalDChordGapCm(shiftCm, az, levelFrac) - oval * zw;
}

// src/simulator/anatomy/classify/rightVentricle.ts: rvFreeWallAt
float rvFreeWallAt(float freeWallCm, float contraction, float z, float tvPlane, float zApex, bool fine) {
  float base = rvFreeWallNow(freeWallCm, contraction);
  if (!fine) return base;
  float apQ = (z - tvPlane) / max(0.5, zApex - tvPlane);
  return base * (1.0 - 0.62 * contraction * (2.0 - contraction) * smoothstep(0.60, 0.92, apQ));
}

// [rIn, u, rOut, t] without trabecular noise
// src/simulator/anatomy/rv.ts: rvRadii
vec4 rvRadii(float az, float z, float contraction, float tvZ, float rvCollapse) {
  float L = LV_LEN;
  float azN = az < 0.0 ? az + TWO_PI : az;
  float u = (azN - RV_AZA) / (RV_AZP - RV_AZA);
  float levelFrac = clamp((z - ZANN) / max(LENGTH_NOW, 1.0), 0.0, 1.0);
  // the LV epicardium as the classifier draws it, regional offset of the endocardium included (rv.ts)
  float motion = lvMotionAt(az, levelFrac);
  float radialFactor, rCav;
  if (FINE_ANATOMY > 0.5 && levelFrac >= LV_NECK_ZETA && levelFrac < 1.0) {
    vec4 profile = rvBodyProfile(levelFrac);
    float e = ellipseFactor(LV_RATIO, az);
    float drdz = LV_RMAX * profile.y * e / LENGTH_NOW;
    radialFactor = sqrt(1.0 + min(9.0, drdz * drdz));
    float offset = (1.0 - motion) * (LV_RMAX_ED - LV_RMAX) * profile.x * e;
    rCav = LV_RMAX * profile.x * e + offset * radialFactor;
  } else {
    radialFactor = lvRadialOffsetFactor(az, LA_FREE_WALL_CURVE < 0.5 ? z : max(z, ZANN - 0.09 * LENGTH_NOW));
    rCav = lvCavityRadius(az, z) + regionalCavityOffset(az, levelFrac, motion) * radialFactor;
  }
  // decision 223: the crest's lost thickness goes to the cavity below the tricuspid plane, the free wall stays
  float wFull = wallThicknessAt(az, levelFrac, motion) * radialFactor;
  float below = clamp((z - (TV_CZ + tvZ - 0.6)) / 0.3, 0.0, 1.0);
  float crestLossR = wFull * (1.0 - septalCrestFactor(az, z - ZANN)) * below * below * (3.0 - 2.0 * below);
  float rEpi = rCav + wFull - crestLossR;
  float shift = septalShiftAt(SEPTAL_SHIFT, az, levelFrac);
  float rIn = rEpi - shift - (FINE_ANATOMY > 0.5 ? septalShoulder(shift, az) + septalApicalShift(SEPTAL_SHIFT, az, levelFrac) + septalDChordRadialCm(SEPTAL_SHIFT, az, levelFrac) : 0.0) + 0.05;
  if (u <= 1e-6 || u >= 1.0 - 1e-6) return vec4(rIn, u, rIn, 0.0);
  float tvPlane = TV_CZ + tvZ;
  float sRad = rvRadialState(tvZ, RV_TAPSE, contraction);
  float rcU = rvRadialContraction(u);
  float hingeS = sRad;
  float zApex = RV_APEX_FRAC * L;
  float apQ = (z - tvPlane) / max(0.5, zApex - tvPlane);
  if (LA_FREE_WALL_CURVE < 0.5) {
    float sRef = clamp((u - 0.15) / 0.35, 0.0, 1.0);
    rcU = 0.15 + 0.75 * sRef * sRef * (3.0 - 2.0 * sRef);
    hingeS = 0.0;
  } else if (FINE_ANATOMY > 0.5) {
    rcU *= 1.0 - 0.42 * smoothstep(0.73, 0.93, apQ);
  }
  float chordGap = FINE_ANATOMY > 0.5 ? septalDChordGapCm(SEPTAL_SHIFT, az, levelFrac) : 0.0;
  float azP = rvAzProfile(RV_AZA, RV_AZP, u);
  float phGlob = (FINE_ANATOMY > 0.5 && RV_T >= 4.5)
    ? 1.0 + (0.25 + 0.10 * sRad) * smoothstep(0.38, 0.62, apQ) * (1.0 - smoothstep(0.70, 0.88, apQ))
    : 1.0;
  float t = RV_T * azP * rvAxialTaper(tvPlane, zApex, z) * phGlob * (1.0 - rcU * sRad * RV_RADIAL_SCALE);
  if (FINE_ANATOMY > 0.5) {
    float widening = 0.5 * (1.0 - LENGTH_NOW / (L - ZANN)) * rCav;
    t -= t * widening / max(1.0, rIn + chordGap + t);
  }
  if (LA_FREE_WALL_CURVE >= 0.5 && sRad > 0.0) {
    float zBas = clamp((TV_CZ + 1.35 - z) / 1.48, 0.0, 1.0);
    float uAnt = clamp(u / 0.28, 0.0, 1.0);
    float uBas = clamp((0.84 - u) / 0.32, 0.0, 1.0);
    t += 1.18 * azP * sRad * RV_RADIAL_SCALE * (zBas * zBas * (3.0 - 2.0 * zBas)) * (uAnt * uAnt * (3.0 - 2.0 * uAnt)) * (uBas * uBas * (3.0 - 2.0 * uBas));
  }
  // decision 243: the free wall hangs from the annulus, which shortens about its septal edge
  float tvR = TV_R * (1.0 - tvShortening(contraction, RV_RADIAL_SCALE));
  float tvCx = TV_CX + (TV_R - tvR);
  float rc = length(vec2(tvCx, TV_CY));
  float dAz = az - atan(TV_CY, tvCx);
  dAz = abs(dAz - TWO_PI * floor(dAz / TWO_PI + 0.5));
  float wH = rvHingeWeight(dAz, asin(min(1.0, tvR / rc)), z - tvPlane, hingeS);
  if (wH > 0.0) {
    float delta = rvHingeRadius(rc, tvR, dAz) - rIn - chordGap - crestLossR - t;
    t += wH * (FINE_ANATOMY > 0.5 ? smax(0.0, delta, 0.14) : max(0.0, delta));
  }
  if (rvCollapse > 0.0) {
    float freeWall = sin(PI * u);
    float h = (z - tvPlane - 0.22 * L) / (0.38 * L);
    t *= 1.0 - 0.74 * rvCollapse * freeWall * max(0.0, 1.0 - h * h);
  }
  return vec4(rIn, u, rIn + chordGap + t + crestLossR, chordGap + t + crestLossR);
}
// annulus offset above a point, by its azimuth around the tricuspid centre
// src/simulator/anatomy/valveSkirt.ts: skirtOffsetAt
float tvOffsetAt(vec2 q) {
  vec2 d = q - vec2(TVS_CX, TVS_CY);
  float rho = length(d);
  float phi = FINE_ANATOMY > 0.5 ? fastAtan2(d.y, d.x) : (rho > 1e-6 ? atan(d.y, d.x) : 0.0);
  float off = annulusOffset(phi, TVS_SADDLE_PHI, TVS_SADDLE, TVS_TILTC, TVS_TILTS, TVS_LIFT);
  return LA_FREE_WALL_CURVE < 0.5 ? off : off * min(1.0, rho / max(0.1, 0.35 * TVS_R));
}
// tricuspid inflow column: annular circle narrowing below the hinges, closed on the atrial side
// src/simulator/anatomy/valveSkirt.ts: tvInflowSdf
float tvInflowSdf(vec3 p) {
  vec2 d = p.xy - vec2(TVS_CX, TVS_CY);
  d *= tvWarpScale(d);
  float r2 = dot(d, d);
  float rho = sqrt(r2);
  float phi = FINE_ANATOMY > 0.5 ? fastAtan2(d.y, d.x) : (r2 > 1e-12 ? atan(d.y, d.x) : 0.0);
  float h = p.z - (TVS_CZ + annulusOffset(phi, TVS_SADDLE_PHI, TVS_SADDLE, TVS_TILTC, TVS_TILTS, TVS_LIFT));
  float bulge = TV_INFLOW_BULGE_CM * 0.5 * (1.0 - cos(phi - P(TVS_ZONES_BASE + 6)));
  return rho - TVS_R + 0.04 + tvInflowTaper(h, 0.25 + 0.3 * TVZ, bulge);
}
// RV crescent: returns [signed distance, rIn, rOut]
// src/simulator/anatomy/rv.ts: rvCrescent
vec3 rvCrescent(vec3 p, float az) {
  float L = LV_LEN;
  float zApex = RV_APEX_FRAC * L;
  float r = length(p.xy);
  float azN = az < 0.0 ? az + TWO_PI : az;
  float u0 = (azN - RV_AZA) / (RV_AZP - RV_AZA);
  bool outside = u0 <= 1e-6 || u0 >= 1.0 - 1e-6;
  float dAngA = abs(azN - RV_AZA);
  if (dAngA > PI) dAngA = TWO_PI - dAngA;
  float dAngP = abs(azN - RV_AZP);
  if (dAngP > PI) dAngP = TWO_PI - dAngP;
  bool isA = dAngA <= dAngP;
  float azEval = outside && LA_FREE_WALL_CURVE >= 0.5 ? (isA ? RV_AZA + 1e-4 : RV_AZP - 1e-4) : az;
  vec4 rr = rvRadii(azEval, p.z, CONTRACTION, TVZ, RV_COLLAPSE);
  float rIn = rr.x, u = rr.y;
  if (outside) {
    if (LA_FREE_WALL_CURVE < 0.5) return vec3(1e3, rIn, rIn);
    float tvOff = tvOffsetAt(p.xy);
    float wT = p.z > 0.25 * L ? min(1.0, (p.z - 0.25 * L) / (0.35 * L)) : 0.0;
    float apicalTaper = 0.12 * wT * wT;
    float dAng = isA ? dAngA : dAngP;
    float rOutE = rIn + max(0.0, rr.w - apicalTaper);
    float dRad = max(max(rIn - r, r - rOutE), 0.0);
    float arc = max(r, rIn) * dAng;
    float dAz = arc + 2.5 * min(arc, 0.35);
    float zBaseTip = isA ? TV_CZ + max(0.25 * PV_Z, PV_Z) - 0.95 : max(TV_CZ + tvOff + 0.25 * PV_Z, TV_CZ + TVZ + tvOff);
    float dZ = max(0.0, max(zBaseTip - p.z, p.z - zApex));
    return vec3(max(length(vec2(dRad, dAz)), length(vec2(dZ, dAz))), rIn, rIn);
  }
  float offTv = tvOffsetAt(p.xy);
  float zBase;
  if (LA_FREE_WALL_CURVE < 0.5) {
    zBase = u >= 0.35 ? TV_CZ + TVZ + offTv : TV_CZ + PV_Z + (TVZ + offTv - PV_Z) * (u / 0.35) - 2.6 * (1.0 - u / 0.35);
  } else {
    offTv *= 1.0 - smoothstep(1.0, 3.0, p.y - TV_CY - TV_R);
    float sRadFloor = rvRadialState(TVZ, RV_TAPSE, CONTRACTION);
    float wdFloor = clamp((u - 0.45) / 0.22, 0.0, 1.0);
    float descentFloor = PV_Z + (TVZ - PV_Z) * wdFloor * wdFloor * (3.0 - 2.0 * wdFloor);
    float uInfFloor = 0.35 + 0.20 * sRadFloor;
    float zFloorAnalytic = u >= uInfFloor ? TV_CZ + descentFloor + offTv : TV_CZ + descentFloor + offTv * (u / uInfFloor) - min(0.95, 2.6 * (1.0 - u / uInfFloor));
    float zFloorEd = u >= 0.35 ? TV_CZ + offTv : TV_CZ + offTv * (u / 0.35) - min(0.95, 2.6 * (1.0 - u / 0.35));
    zBase = max(zFloorEd + 0.25 * PV_Z, zFloorAnalytic);
  }
  float t = rr.w;
  if (p.z > 0.25 * L) {
    float w = min(1.0, (p.z - 0.25 * L) / (0.35 * L));
    if (LA_FREE_WALL_CURVE < 0.5) {
      float rs = 1.0 - 0.3 * CONTRACTION;
      float n = lat(vec3((p.x / rs) * 1.4 + 3.1, (p.y / rs) * 1.4 + 9.7, p.z * 0.9 + 5.3), 3) - 0.5;
      t += (0.25 + 0.25 * w) * n - 0.12 * w * w;
    } else {
      t -= 0.12 * w * w;
    }
  }
  float rOut = rIn + max(0.0, t);
  float d = max(max(rIn - r, r - rOut), max(zBase - p.z, p.z - zApex));
  return vec3(d, rIn, rOut);
}

// Same packed tube geometry as the CPU and navigator.
const float AO_JOIN_EPS = ${VASCULAR_JOIN_EPS_CM.toFixed(8)};
const int AO_SEGMENTS = ${AORTIC_EXTENSION_SEGMENTS};
const int AO_ASCENDING = ${AORTIC_ASCENDING_SEGMENTS};
const int AO_ARCH_END = ${AORTIC_ARCH_SEGMENTS_END};
const float AO_WALL = ${AORTIC_EXTENSION_WALL_CM.toFixed(8)};
const float AO_BRANCH_WALL = ${AORTIC_BRANCH_WALL_CM.toFixed(8)};
const float AO_OSTIUM_BLEND = ${AORTIC_OSTIUM_BLEND_CM.toFixed(8)};
const float AO_ROOT_END = ${ROOT_TUBE_END_T.toFixed(8)};
// src/simulator/anatomy/vascularTube.ts: vascularParentWeight
float vascularParentWeight(float parent, float branch, float width) {
  return clamp(0.5 + 0.5 * (branch - parent) / width, 0.0, 1.0);
}
bool classifyAorticExtension(vec3 p, inout Sample s) {
  vec3 start = vec3(P(AO_JOIN_BASE), P(AO_JOIN_BASE+1), P(AO_JOIN_BASE+2));
  vec3 axis = vec3(P(AO_JOIN_BASE+3), P(AO_JOIN_BASE+4), P(AO_JOIN_BASE+5));
  vec3 mn = vec3(P(AO_BOUNDS_BASE), P(AO_BOUNDS_BASE+1), P(AO_BOUNDS_BASE+2));
  vec3 mx = vec3(P(AO_BOUNDS_BASE+3), P(AO_BOUNDS_BASE+4), P(AO_BOUNDS_BASE+5));
  if (any(lessThan(p,mn)) || any(greaterThan(p,mx))) return false;
  float best = FAR_FROM_HEART_CM;
  vec3 normal = vec3(0.0, 0.0, 1.0);
  int segment = 0;
  float parent = FAR_FROM_HEART_CM;
  int parentSegment = 0;
  vec3 parentNormal = normal;
  for (int i=0; i<AO_SEGMENTS; i++) {
    if (i == AO_ARCH_END && FINE_ANATOMY > 0.5) {
      parent = best;
      parentSegment = segment;
      parentNormal = normal;
      best = FAR_FROM_HEART_CM;
    }
    int j=AO_TUBES_BASE+i*8;
    vec3 a=vec3(P(j),P(j+1),P(j+2)), b=vec3(P(j+4),P(j+5),P(j+6));
    float ra=P(j+3), rb=P(j+7);
    vec3 delta=b-a;
    float len2=dot(delta,delta);
    float raw=len2>1e-12 ? dot(p-a,delta)/len2 : 0.0;
    float u=clamp(raw,0.0,1.0);
    vec3 r=p-a-u*delta;
    float radial=length(r), dist=FINE_ANATOMY > 0.5 ? radial-ra-u*(rb-ra) : radial-mix(ra,rb,u);
    if (dist>=best) continue;
    best=dist; segment=i;
    float taper=raw>0.0 && raw<1.0 ? (rb-ra)/len2 : 0.0;
    normal=(radial>1e-8 ? r/radial : vec3(0.0))-taper*delta;
  }
  float outer = best - (segment >= AO_ARCH_END ? AO_BRANCH_WALL : AO_WALL);
  if (FINE_ANATOMY > 0.5) {
    float lumen = smin(parent, best, AO_OSTIUM_BLEND);
    outer = smin(parent - AO_WALL, best - AO_BRANCH_WALL, AO_OSTIUM_BLEND);
    bool useOuter = lumen > -outer;
    float w = vascularParentWeight(useOuter ? parent - AO_WALL : parent,
                                   useOuter ? best - AO_BRANCH_WALL : best, AO_OSTIUM_BLEND);
    normal += w * (parentNormal - normal);
    if (lumen >= 0.0 && !useOuter) normal = -normal;
    if (parent <= best) segment = parentSegment;
    best = lumen;
  }
  if (segment < AO_ASCENDING && dot(p-start, axis) < -AO_JOIN_EPS) return false;
  if (outer>=0.0) { s.sdf=min(s.sdf,outer); return false; }
  float n=length(normal);
  setSample(s, best<0.0 ? T_BLOOD : T_VESSEL, best<0.0 ? best : -min(best,-outer), n>0.0 ? normal/n : vec3(0.0), p, 0.0, int(P(AO_IDS_BASE+segment)));
  return true;
}
const float PA_WALL_CM = ${PA_WALL_CM.toFixed(8)};
const float RPA_DISTAL_SCALE = ${RPA_DISTAL_SCALE.toFixed(8)};
const float LPA_LUMEN_SHARE = ${LPA_LUMEN_SHARE.toFixed(8)};
const float PA_BIFURCATION_BLEND_CM = ${PA_BIFURCATION_BLEND_CM.toFixed(8)};
/** Signed distance to the lumen of the pulmonary trunk and its branches (greatVessels.ts pulmonaryTrunkDistance). */
// src/simulator/anatomy/greatVessels.ts: pulmonaryTrunkDistance
float pulmonaryTrunkDist(vec3 p) {
  vec3 rvotB = vec3(RVOT_BX, RVOT_BY, RVOT_BZ + PV_Z);
  vec3 paStj = vec3(PA_SX, PA_SY, PA_SZ + PV_Z);
  vec3 paEnd = vec3(PA_EX, PA_EY, PA_EZ);
  float dPa = min(sdRoundCone(p, rvotB, paStj, PA_ROOT_R, PA_R), sdCapsule(p, paStj, paEnd, PA_R));
  float dRpa = sdRoundCone(p, paEnd, vec3(RPA_EX, RPA_EY, RPA_EZ), RPA_R, RPA_R * RPA_DISTAL_SCALE);
  vec3 armTurn = paEnd + vec3(0.0, -2.1 * RPA_R, -0.25 * RPA_R);
  vec3 armEnd = paEnd + 0.40 * (vec3(RPA_EX, RPA_EY, RPA_EZ) - paEnd);
  float arm = min(
    sdRoundCone(p, paEnd, armTurn, 0.5 * RPA_R, 0.45 * RPA_R),
    sdRoundCone(p, armTurn, armEnd, 0.45 * RPA_R, 0.6 * RPA_R));
  vec3 lpaTip = paEnd + LPA_LUMEN_SHARE * (vec3(LPA_EX, LPA_EY, LPA_EZ) - paEnd);
  float dLpa = sdCapsule(p, paEnd, lpaTip, LPA_R);
  return smin(dPa, min(smin(dRpa, arm, 0.2), dLpa), PA_BIFURCATION_BLEND_CM);
}
/** Distance beyond the epicardium of the pulmonary trunk (greatVessels.ts pulmonaryTrunkEpiDistance). */
// src/simulator/anatomy/greatVessels.ts: pulmonaryTrunkEpiDistance
float pulmonaryTrunkEpiDist(vec3 p) {
  vec3 rvotB = vec3(RVOT_BX, RVOT_BY, RVOT_BZ);
  vec3 paStj = vec3(PA_SX, PA_SY, PA_SZ);
  vec3 paEnd = vec3(PA_EX, PA_EY, PA_EZ);
  return min(sdRoundCone(p, rvotB, paStj, PA_ROOT_R + PA_WALL_CM, PA_R + PA_WALL_CM), sdCapsule(p, paStj, paEnd, PA_R + PA_WALL_CM));
}
// signed distance to the full-effusion sac, tabulated around the bounding sphere's centre (pericardium.ts
// parietalSacDistance, which pericardium.test.ts evaluates this text against): read at the point before the swing
// src/simulator/anatomy/classify/pericardium.ts: parietalSacDistance
float parietalSacDistance(float x, float y, float z) {
  float dx = x - BOUND_CX, dy = y - BOUND_CY, dz = z - BOUND_CZ;
  float rho = sqrt(dx * dx + dy * dy);
  float rad = sqrt(rho * rho + dz * dz);
  float th = rho > 1e-6 ? atan(dy, dx) : 0.0;
  float phi = atan(rho, dz);
  float fi = ((th < 0.0 ? th + TWO_PI : th) * float(SAC_AZ_BINS)) / TWO_PI;
  float fj = (phi * float(SAC_POLAR_BINS - 1)) / PI;
  int i0 = min(SAC_AZ_BINS - 1, int(floor(fi)));
  int i1 = i0 == SAC_AZ_BINS - 1 ? 0 : i0 + 1;
  int j0 = min(SAC_POLAR_BINS - 2, int(floor(fj)));
  float u = fi - float(i0), v = fj - float(j0);
  int row0 = SAC_R_BASE + j0 * SAC_AZ_BINS, row1 = row0 + SAC_AZ_BINS;
  float r00 = P(row0 + i0), r10 = P(row0 + i1), r01 = P(row1 + i0), r11 = P(row1 + i1);
  float r0 = r00 + (r10 - r00) * u, r1 = r01 + (r11 - r01) * u;
  float mid = v - 0.5, bend0 = 0.0, bend1 = 0.0;
  if (mid < 0.0 && j0 > 0) {
    int previous = row0 - SAC_AZ_BINS;
    bend0 = P(previous + i0) - 2.0 * r00 + r01;
    bend1 = P(previous + i1) - 2.0 * r10 + r11;
  } else if (mid >= 0.0 && j0 + 2 < SAC_POLAR_BINS) {
    int next = row1 + SAC_AZ_BINS;
    bend0 = r00 - 2.0 * r01 + P(next + i0);
    bend1 = r10 - 2.0 * r11 + P(next + i1);
  }
  bend0 = min(0.0, bend0);
  bend1 = min(0.0, bend1);
  float weight = 0.5 * mid * mid, bend = bend0 + (bend1 - bend0) * u;
  float R = r0 + (r1 - r0) * v + weight * bend;
  float sa = ((r10 - r00 + (r11 - r01 - r10 + r00) * v + weight * (bend1 - bend0)) * float(SAC_AZ_BINS)) / TWO_PI / (R * max(rho / max(rad, 1e-6), 1e-3));
  float sp = ((r1 - r0 + mid * bend) * float(SAC_POLAR_BINS - 1)) / PI / R;
  return (rad - R) / sqrt(1.0 + min(9.0, sa * sa + sp * sp));
}
/** Beyond the mediastinal fat in front of the pulmonary trunk (greatVessels.ts trunkFrontDistance, decision 336). */
// src/simulator/anatomy/greatVessels.ts: trunkFrontDistance
float trunkFrontDist(vec3 p, float dPaEpi) {
  vec3 tm = p - 0.5 * (vec3(RVOT_BX, RVOT_BY, RVOT_BZ) + vec3(PA_SX, PA_SY, PA_SZ));
  float tl = length(tm);
  float front = tl > 1e-6 ? dot(tm, vec3(HF_EXZ, HF_EYZ, HF_EZZ)) / tl : 0.0;
  return dPaEpi - PERICARDIUM_CM - PA_ANTERIOR_FAT_CM * max(0.0, front);
}

// Shared RV distance for the pericardium block (recomputed; cheap)
// decision 320: distance to the lumen of the pulmonary veins and the appendage, which the atrial wall and septum leave open
// decision 330: a left vein's ostium the posterior wall plane would leave behind it moves in front of the plane;
// decision 337: it turns forward along the atrial section (mirror of pulmonaryVeinSegment), staying on the atrium
float veinOstiumAngle(float t, vec3 la, float a, float b, float oz) {
  float lim = LA_PD - PV_OSTIUM_AHEAD_CM - LA_PNX * la.x - LA_PNY * la.y - LA_PNZ * oz;
  float ca = LA_PNX * a, cb = -LA_PNY * b;
  if (ca * cos(t) + cb * sin(t) <= lim) return t;
  float rr = length(vec2(ca, cb));
  return rr > abs(lim) ? atan(cb, ca) - acos(lim / rr) : t;
}
const float PV_RIGHT_SUP_X_ANALYTIC = ${PV_RIGHT_SUP_X_ANALYTIC.toFixed(8)};
const float PV_LEFT_SUP_Y_ANALYTIC = ${PV_LEFT_SUP_Y_ANALYTIC.toFixed(8)};
// Mirrors pulmonaryVeinCourseX (pulmonaryVeins.ts); verified via classifyAtria block parity
float pulmonaryVeinCourseX(int i, float compression) {
  float baseX = PV_COURSE[3 * i];
  if (i != 0 || LA_FREE_WALL_CURVE < 0.5) return baseX;
  float effW = clamp(2.0 * compression, 0.0, 1.0);
  return effW >= 1.0 ? baseX : PV_RIGHT_SUP_X_ANALYTIC + (baseX - PV_RIGHT_SUP_X_ANALYTIC) * effW;
}
// Mirrors pulmonaryVeinCourseY (pulmonaryVeins.ts); verified via classifyAtria block parity
float pulmonaryVeinCourseY(int i, float compression) {
  float baseY = PV_COURSE[3 * i + 1];
  if (i != 1 || LA_FREE_WALL_CURVE < 0.5) return baseY;
  float effW = clamp(2.0 * compression, 0.0, 1.0);
  return effW >= 1.0 ? baseY : PV_LEFT_SUP_Y_ANALYTIC + (baseY - PV_LEFT_SUP_Y_ANALYTIC) * effW;
}
float leftAppendageDistance(vec3 p, vec3 la, vec3 lr, float czL, float bo, float lobe) {
  float x0 = la.x + lr.x * bo * LAA_BASE_X_FRAC;
  float y0 = la.y + lr.y * bo * LAA_BASE_Y_FRAC;
  if (LA_FREE_WALL_CURVE < 0.5) {
    return sdCapsule(
      p,
      vec3(x0, y0, czL + LAA_BASE_Z_OFF_CM),
      vec3(x0 + lr.x * LAA_TIP_DX_FRAC, y0 + LAA_TIP_DY_CM, czL + LAA_TIP_Z_OFF_CM),
      LAA_R_REF_CM * bo + lobe
    );
  }
  return sdRoundCone(
    p,
    vec3(x0, y0, czL + LAA_BASE_Z_OFF_CM),
    vec3(x0 + lr.x * LAA_TIP_DX_ANALYTIC_FRAC, y0 + LAA_TIP_DY_ANALYTIC_CM, czL + LAA_TIP_Z_OFF_CM),
    LAA_BASE_R_CM * bo + lobe,
    LAA_TIP_R_CM * bo + lobe
  );
}
float venousMouthDistance(float vein, float atrium) {
  return FINE_ANATOMY > 0.5 ? max(vein - PV_OSTIUM_FLARE_CM, smin(vein, atrium, 2.0 * PV_OSTIUM_FLARE_CM)) : vein;
}

float leftAtrialMouthLumen(vec3 p, vec3 la, vec3 lr, float bo, float czL, float rzL, float colDist, float compression, float atrium) {
  float x = p.x, y = p.y, z = p.z;
  float lobAmp = LA_FREE_WALL_CURVE < 0.5 ? 0.04 : 0.015;
  float d = leftAppendageDistance(p, la, lr, czL, bo, lobAmp * (lat(vec3(x * 2.3 + 1.7, y * 2.3 + 4.2, z * 2.3 + 8.8), 3) - 0.5));
  for (int i = 0; i < 4; i++) {
    float sx = (i == 0 || i == 2) ? -1.0 : 1.0;
    bool sup = i < 2;
    float dzN = sup ? PV_SUP_Z : PV_INF_Z;
    float kz = sqrt(1.0 - dzN * dzN);
    float t = sx > 0.0 ? (sup ? PV_LEFT_SUP_T : PV_LEFT_INF_T) : PV_RIGHT_T;
    float ea = lr.x * bo * kz, eb = lr.y * bo * kz;
    float pz = czL + dzN * rzL;
    if (sx > 0.0) t = veinOstiumAngle(t, la, ea, eb, pz);
    // decisions 330 and 337: a left vein's ostium stays on the atrium in front of the posterior wall plane
    float ox = sx < 0.0 && LA_FREE_WALL_CURVE > 0.5
      ? rightVeinOstiumX(la.x, ea, t, IAS_X + IAS_LEFT_FACE_CM + PV_RIGHT_IAS_MIN_OFFSET_CM)
      : la.x + sx * ea * cos(t);
    if (i == 2 && FINE_ANATOMY > 0.5) ox = rightInferiorVeinX(ox, IAS_X + IAS_LEFT_FACE_CM);
    vec3 o = vec3(ox, la.y - eb * sin(t), pz);
    float pvX = pulmonaryVeinCourseX(i, compression);
    float pvY = pulmonaryVeinCourseY(i, compression);
    float vein = smax(sdCapsule(p, o, o + vec3(pvX, pvY, PV_COURSE[3 * i + 2]), PV_RADIUS), 0.12 - colDist, 0.2);
    d = min(d, venousMouthDistance(vein, atrium));
  }
  return d;
}

// decision 320: distance to the lumen of the right pulmonary veins, which the right atrium leaves room for
float rightVeinCapsule(int i, vec3 p, vec3 la, vec3 lr, float bo, float czL, float rzL, float compression) {
  float dzN = i < 2 ? PV_SUP_Z : PV_INF_Z;
  float kz = sqrt(1.0 - dzN * dzN);
  float ea = lr.x * bo * kz, eb = lr.y * bo * kz;
  float px = LA_FREE_WALL_CURVE > 0.5
    ? rightVeinOstiumX(la.x, ea, PV_RIGHT_T, IAS_X + IAS_LEFT_FACE_CM + PV_RIGHT_IAS_MIN_OFFSET_CM)
    : la.x - ea * cos(PV_RIGHT_T);
  if (i == 2 && FINE_ANATOMY > 0.5) px = rightInferiorVeinX(px, IAS_X + IAS_LEFT_FACE_CM);
  float py0 = la.y - eb * sin(PV_RIGHT_T);
  float pz = czL + dzN * rzL;
  vec3 o = vec3(px, py0, pz);
  return sdCapsule(p, o, o + vec3(pulmonaryVeinCourseX(i, compression), pulmonaryVeinCourseY(i, compression), PV_COURSE[3 * i + 2]), PV_RADIUS);
}
float rightVeinDistance(vec3 p, vec3 la, vec3 lr, float bo, float czL, float rzL, float compression) {
  return min(rightVeinCapsule(0, p, la, lr, bo, czL, rzL, compression), rightVeinCapsule(2, p, la, lr, bo, czL, rzL, compression));
}

// decision 321: the coronary sinus along the posterior groove above the mitral annulus, opening into the right atrium
float laPosteriorY(float x, float z, vec3 la, float rx, float ry, float cz, float rz) {
  float u = (x - la.x) / rx, w = (z - cz) / rz;
  return max(la.y - ry * sqrt(max(0.0, 1.0 - u * u - w * w)), la.y - LA_POSTERIOR_RATIO * ry);
}
// decision 330: lowest y of the sinus's axis at (x, z) that keeps its wall in front of the posterior wall plane
float csWallFloor(float x, float z) {
  return (LA_PD - CS_R - CS_WALL_CM - x * LA_PNX - z * LA_PNZ) / LA_PNY;
}
float coronarySinusDistance(vec3 p, vec3 la, vec3 lr, float bo, float czL, float rzL, float zAnn, float laCav) {
  // in the groove, under the body's full posterior surface (decision 330)
  float rx = lr.x, ry = lr.y;
  float zs = zAnn - CS_ABOVE_ANNULUS_CM;
  float x0 = IAS_X + CS_CRUX_FROM_IAS_CM;
  float x1 = min(CS_LATERAL_X_CM, la.x + 0.85 * rx);
  float xc = min(x1, max(x0, p.x));
  float csOstR = CS_OSTIUM_RADIUS_CM * (CS_R / CS_RADIUS_CM);
  float grooveOff = LA_WALL_CM + CS_WALL_CM + CS_R - (FINE_ANATOMY > 0.5 ?
    (0.20 - 0.14 * clamp((lr.x - 1.9) / 1.1, 0.0, 1.0)) / (1.0 + 2.0 * EFFUSION) : 0.0);
  float annulusOff = 0.15 + CS_WALL_CM + CS_R;
  // under the atrium's floor at the back and in front of the posterior wall plane (decision 330)
  float yc = max(min(laPosteriorY(max(xc, la.x), zs, la, rx, ry, czL, rzL) - LA_POSTERIOR_FLOOR_DROP_CM - grooveOff, MVL_CY - sqrt(max(0.0, MVL_R * MVL_R - (xc - MVL_CX) * (xc - MVL_CX))) - annulusOff), csWallFloor(xc, zs));
  float body = length(vec3(p.x - xc, p.y - yc, p.z - zs)) - CS_R;
  vec3 a = vec3(x0, max(laPosteriorY(max(x0, la.x), zs, la, rx, ry, czL, rzL) - LA_POSTERIOR_FLOOR_DROP_CM - grooveOff, csWallFloor(x0, zs)), zs);
  vec3 b = vec3(IAS_X - CS_OSTIUM_FROM_IAS_CM, CS_OSTIUM_Y_CM, zAnn - CS_OSTIUM_ABOVE_ANNULUS_CM);
  float ostium = sdRoundCone(p, a, b, CS_R, csOstR);
  return max(min(body, ostium), LA_WALL_CM + CS_WALL_CM - laCav);
}
vec3 coronarySinusNormal(vec3 p, vec3 la, vec3 lr, float czL, float rzL, float zAnn) {
  float rx = lr.x, ry = lr.y;
  float zs = zAnn - CS_ABOVE_ANNULUS_CM;
  float x0 = IAS_X + CS_CRUX_FROM_IAS_CM;
  float x1 = min(CS_LATERAL_X_CM, la.x + 0.85 * rx);
  float xc = min(x1, max(x0, p.x));
  float csOstR = CS_OSTIUM_RADIUS_CM * (CS_R / CS_RADIUS_CM);
  float grooveOff = LA_WALL_CM + CS_WALL_CM + CS_R - (FINE_ANATOMY > 0.5 ?
    (0.20 - 0.14 * clamp((lr.x - 1.9) / 1.1, 0.0, 1.0)) / (1.0 + 2.0 * EFFUSION) : 0.0);
  float annulusOff = 0.15 + CS_WALL_CM + CS_R;
  float yc = max(min(laPosteriorY(max(xc, la.x), zs, la, rx, ry, czL, rzL) - LA_POSTERIOR_FLOOR_DROP_CM - grooveOff, MVL_CY - sqrt(max(0.0, MVL_R * MVL_R - (xc - MVL_CX) * (xc - MVL_CX))) - annulusOff), csWallFloor(xc, zs));
  float body = length(vec3(p.x - xc, p.y - yc, p.z - zs)) - CS_R;
  vec3 a = vec3(x0, max(laPosteriorY(max(x0, la.x), zs, la, rx, ry, czL, rzL) - LA_POSTERIOR_FLOOR_DROP_CM - grooveOff, csWallFloor(x0, zs)), zs);
  vec3 b = vec3(IAS_X - CS_OSTIUM_FROM_IAS_CM, CS_OSTIUM_Y_CM, zAnn - CS_OSTIUM_ABOVE_ANNULUS_CM);
  float ostium = sdRoundCone(p, a, b, CS_R, csOstR);
  if (body <= ostium) {
    vec3 nb = vec3(p.x - xc, p.y - yc, p.z - zs);
    return dot(nb, nb) > 1e-10 ? nb : vec3(0.0, -1.0, 0.0);
  }
  return capsuleNormal(p, a, b, vec3(0.0, -1.0, 0.0));
}
float eustachianValveDistance(vec3 p, out vec3 nOut, out float membraneCm) {
  nOut = vec3(0.0, 1.0, 0.0);
  membraneCm = 0.0;
  vec3 ivcA = vec3(IVC_AX, IVC_AY, IVC_AZ);
  vec3 d0 = p - ivcA;
  if (dot(d0, d0) > 5.0) return 1e3;
  vec3 iVec = vec3(IVC_BX, IVC_BY, IVC_BZ) - ivcA;
  float iLen = length(iVec);
  vec3 iDir = iLen > 0.0 ? iVec / iLen : vec3(0.0, -1.0, 0.0);
  vec3 pn = vec3(LA_PNX, LA_PNY, LA_PNZ);
  float antDot = -dot(pn, iDir);
  vec3 apRaw = -pn - antDot * iDir;
  float apLen = length(apRaw);
  vec3 ap = apLen > 0.0 ? apRaw / apLen : vec3(0.0, 0.0, 1.0);
  vec3 lat = cross(iDir, ap);
  vec3 e0 = ivcA + ap * (IVC_R * 0.96);
  vec3 uRaw = -0.82 * iDir - 0.57 * ap;
  float uLen = length(uRaw);
  vec3 uAx = uLen > 0.0 ? uRaw / uLen : -iDir;
  vec3 nrm = cross(lat, uAx);
  vec3 dp = p - e0;
  float wAxis = dot(dp, uAx);
  float wNorm = dot(dp, nrm);
  float wLat = dot(dp, lat);
  float lenE = 0.72;
  float tAlong = clamp(wAxis / lenE, 0.0, 1.0);
  float dEnd = wAxis < 0.0 ? -wAxis : max(0.0, wAxis - lenE);
  float arch = 0.08 * sin(3.141592653589793 * tAlong);
  float halfSpan = 0.52 * IVC_R * sqrt(max(0.15, 1.0 - 0.55 * tAlong));
  float dLat = max(0.0, abs(wLat) - halfSpan);
  float halfThick = 0.048 - 0.018 * tAlong;
  nOut = nrm;
  membraneCm = 2.0 * halfThick;
  return length(vec3(wNorm - arch, dLat, dEnd)) - halfThick;
}

// Four offsets of the active distance field, only on wall hits. Their signed
// sum is proportional to the gradient; no neighbouring material is classified.
const float SURFACE_STEP_CM = ${SURFACE_STEP_CM};
const int FACE_LA = ${Surface.Left};
const int FACE_MEDIAL = ${Surface.Medial};
const int FACE_RA = ${Surface.Right};
const int FACE_COLUMN = ${Surface.Column};
const int FACE_RAA = ${Surface.RightAppendage};
const int FACE_LAA = ${Surface.LeftAppendage};
const int FACE_EPI = ${Surface.Epicardium};
const int FACE_VENTRICLES = ${Surface.Ventricles};
const int FACE_PAR = ${Surface.Parietal};
vec3 stencilCorner(int i) {
  float a = i < 2 ? 1.0 : -1.0, b = i == 0 || i == 2 ? 1.0 : -1.0;
  return vec3(a, b, a * b);
}
vec3 surfaceUnit(vec3 g, vec3 fallback) {
  float n = length(g);
  return n > 1e-7 ? g / n : fallback;
}
// Use the same polynomial azimuth at all four offsets as on CPU.
vec3 rootProbe(vec3 p) {
  vec3 ax = vec3(AV_AXX, AV_AXY, AV_AXZ);
  vec3 d = p - vec3(AV_CX, AV_CY, AV_CZ + ZANN * ROOT_EXCURSION);
  float t = dot(d, ax);
  if (t <= -1.6 || t >= AO_ROOT_END) return vec3(-99.0, 0.0, 0.0);
  vec3 q = d - ax * t - vec3(AV_BX, AV_BY, AV_BZ) * rootBend(t);
  float phi = fastAtan2(dot(q, vec3(AV_E2X, AV_E2Y, AV_E2Z)), dot(q, vec3(AV_E1X, AV_E1Y, AV_E1Z)));
  float radius = rootRadiusAt(t, phi);
  if (FINE_ANATOMY > 0.5) radius += aorticWallOffsetCm(AV_R, SINUS_R, CUSP_COUNT, t, phi);
  return vec3(t, length(q), radius);
}
vec3 rootSurfaceNormal(vec3 p, float side, vec3 fallback) {
  vec3 g = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    vec3 v = stencilCorner(i);
    vec3 root = rootProbe(p + v * SURFACE_STEP_CM);
    g += v * (side * (root.y - root.z));
  }
  return surfaceUnit(g, fallback);
}

// lvWallFields: smooth profile, regional offset, inflow and crest, before trabeculae.
float lvWallFields(vec3 p, float az, vec3 root, out float levelFrac, out vec3 n0,
                   out float motion, out float profileDist, out float dInflow,
                   out float wallT, out float crestLoss, out float zHinge) {
  float x = p.x, y = p.y, z = p.z, zAnn = ZANN;
  levelFrac = clamp((z - zAnn) / max(LENGTH_NOW, 1.0), 0.0, 1.0);
  float septalShift = septalShiftAt(SEPTAL_SHIFT, az, levelFrac);
  float xs = x - septalShift - (FINE_ANATOMY > 0.5 ? septalShoulder(septalShift, az) + septalApicalShift(SEPTAL_SHIFT, az, levelFrac) : 0.0);
  float dChord = FINE_ANATOMY > 0.5 ? septalDChordRadialCm(SEPTAL_SHIFT, az, levelFrac) : 0.0;
  float xEval = dChord != 0.0 ? xs + dChord * cos(az) : xs;
  float yEval = dChord != 0.0 ? y + dChord * sin(az) : y;
  float dProf = lvCavitySdf(xEval, yEval, z, n0);
  // regional wall motion, continuous across the segment borders (lvRegionalMotion, as on the CPU): an akinetic wall keeps
  // its end-diastolic radius and thickness
  motion = lvMotionAt(az, levelFrac);
  float regional = regionalCavityOffset(az, levelFrac, motion);
  float tFull = wallThicknessAt(az, levelFrac, motion);
  // decision 223
  wallT = tFull * septalCrestFactor(az, z - zAnn);
  crestLoss = tFull - wallT;
  // mitral inflow: cavity and wall are the smooth union of the profile with the narrowing annular outline
  bool inRootTube = root.x > -1.6 && root.y < root.z + 0.2;
  zHinge = mvHingeZ(p.xy);
  float inflowZ = z + levelFrac * (LV_LEN - LV_APEX_Z);
  dInflow = inRootTube ? 1e3 : mvOutlineSdf(p.xy) + 0.04 + mvInflowTaper(inflowZ - zHinge);
  profileDist = dProf - regional;
  if (FINE_ANATOMY > 0.5 && levelFrac < 0.42) {
    float v = (sqrt(3.0) * y - x) / (2.0 * max(0.1, length(p.xy)));
    float gain = 0.5 * ((1.0 + v) * LV_BASAL_SEPTAL + (1.0 - v) * LV_BASAL_LATERAL);
    float basal = gain * (2.0 * v * v - 1.0) * smoothstep(0.08, 0.18, levelFrac) * (1.0 - smoothstep(0.28, 0.42, levelFrac));
    float shell = profileDist + (1.0 - motion) * basal;
    profileDist += basal;
    return smin(shell, dInflow, 0.3);
  }
  return smin(profileDist, dInflow, 0.3);
}
vec3 lvEpicardialNormal(vec3 p, vec3 fallback) {
  vec3 g = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    vec3 v = stencilCorner(i), q = p + v * SURFACE_STEP_CM, n0;
    float frac, motion, profileDist, inflow, wallT, crestLoss, hinge;
    float d = lvWallFields(q, fastAtan2(q.y, q.x), rootProbe(q), frac, n0, motion, profileDist, inflow, wallT, crestLoss, hinge);
    g += v * (d - wallT);
  }
  return surfaceUnit(g, fallback);
}

float rvWallFields(vec3 p, float az, out vec3 rvc, out float tvOffRv, out float dRvU, out float dRvot, out vec3 rvotB) {
  rvc = rvCrescent(p, az);
  float dRv = rvc.x;
  tvOffRv = tvOffsetAt(p.xy);
  // decision 243: the inflow column inside the free wall below the hinges (rv.ts rvInflowSdf)
  float dIn = max(tvInflowSdf(p), length(p.xy) - rvc.z - rvInflowSlack(p.z - (TVS_CZ + tvOffRv)));
  dRvU = smin(dRv, dIn, 0.3);
  float sc = CONTRACTION;
  float sEff = rvRadialState(TVZ, RV_TAPSE, sc) * RV_RADIAL_SCALE;
  float kB = rvOutflowScale(sc);
  float cA = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : rvotContractionScale(sEff, RVOT_INWARD_A);
  float cM = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : rvotContractionScale(sEff, RVOT_INWARD_M);
  float kA = LA_FREE_WALL_CURVE < 0.5 ? kB : rvotContractionScale(sEff, RVOT_RADIAL_A);
  float kM = LA_FREE_WALL_CURVE < 0.5 ? kB : rvotContractionScale(sEff, RVOT_RADIAL_M);
  float colA = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : 1.0 - 0.22 * RV_COLLAPSE;
  float colM = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : 1.0 - 0.16 * RV_COLLAPSE;
  float colRa = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : 1.0 - 0.18 * RV_COLLAPSE;
  float colRm = LA_FREE_WALL_CURVE < 0.5 ? 1.0 : 1.0 - 0.12 * RV_COLLAPSE;
  // the outflow tract and the pulmonary root move with the base; proximal/mid muscular infundibulum contracts inward with the RV free wall
  vec3 rvotA = vec3(RVOT_AX * cA, RVOT_AY * cA * colA, RVOT_AZ + PV_Z);
  vec3 rvotM = vec3(RVOT_MX * cM, RVOT_MY * cM * colM, RVOT_MZ + PV_Z);
  rvotB = vec3(RVOT_BX, RVOT_BY, RVOT_BZ + PV_Z);
  float dRvotA = sdRoundCone(p, rvotA, rvotM, RVOT_RA * kA * colRa, RVOT_RM * kM * colRm);
  float dRvotB = sdRoundCone(p, rvotM, rvotB, RVOT_RM * kM * colRm, RVOT_R * kB);
  dRvot = LA_FREE_WALL_CURVE < 0.5 ? min(dRvotA, dRvotB) : smin(dRvotA, dRvotB, 0.06);
  return smin(dRvU, dRvot, RV_OUTFLOW_BLEND_CM);
}
float rvEndocardium(vec3 p, float az, vec3 rvc, float d, float dRvU) {
  float mz = rvWallMaterialZ(p.z);
  float width = rvc.z - rvc.y;
  if (mz <= 0.24 * LV_LEN || width <= 0.0 || FINE_ANATOMY < 0.5) return d;
  float e = rvRadialState(TVZ, RV_TAPSE, CONTRACTION) * RV_RADIAL_SCALE;
  float r = length(p.xy);
  float spread = 1.6 * max(0.0, TV_R - 1.7);
  float u = ((p.y * P(RVPAP_BASE) - p.x * P(RVPAP_BASE + 1)) / max(0.1, r) + spread) / (0.65 + spread);
  float v = (p.z - P(RVPAP_BASE + 2)) / 0.85;
  float foot = p.x < 0.0 ? max(0.0, 1.0 - u * u - v * v) : 0.0;
  float inset = rvTrabecularInset(mz, LV_LEN, az, width, e) * (1.0 - 0.48 * foot * foot);
  float septal = rvSeptomarginalInset(mz / LV_LEN, az, width);
  float free = r - rvc.z + inset - dRvU;
  if (free > 0.0) {
    float k = rvc.z / max(0.1, r);
    float inlet = tvInflowSdf(vec3(p.xy * k, p.z));
    free += smin(0.0, max(0.0, inlet), 0.3);
    free *= smoothstep(0.0, 0.075, mz - 0.36 * LV_LEN);
  }
  return d + max(0.0, max(min(width, free), septal - (rvc.x - (rvc.y - r))));
}
vec3 rvSurfaceNormal(vec3 p, float side, vec3 fallback) {
  vec3 g = vec3(0.0);
  bool ridge = side == 0.0;
  for (int i = 0; i < 6; i++) {
    if (!ridge && i >= 4) break;
    vec3 v = stencilCorner(i);
    if (ridge) {
      float sg = i % 2 == 0 ? 1.0 : -1.0;
      v = i < 2 ? vec3(sg, 0.0, 0.0) : (i < 4 ? vec3(0.0, sg, 0.0) : vec3(0.0, 0.0, sg));
    }
    vec3 q = p + v * (ridge ? 0.001 : SURFACE_STEP_CM), rvc, rvotB;
    float off, inflow, outflow;
    float az = fastAtan2(q.y, q.x);
    float d = rvWallFields(q, az, rvc, off, inflow, outflow, rvotB);
    float field = side > 0.0 ? d : -rvEndocardium(q, az, rvc, d, inflow);
    float fwQ = rvFreeWallAt(RV_FW, CONTRACTION, q.z, TV_CZ + TVZ, RV_APEX_FRAC * LV_LEN, FINE_ANATOMY > 0.5);
    g += v * (ridge ? -smin(-field, fwQ - d, 0.04) : field);
  }
  return surfaceUnit(g, fallback);
}

float rightAtrialEpi(float raSleeve, float raBody, float raaEpi, float raColumn) {
  float compression = FINE_ANATOMY > 0.5 ? min(1.0, EFFUSION / 2.0) : 0.0;
  float t = RA_WALL_CM - (RA_WALL_CM - RA_WALL_ANALYTIC_CM) * compression;
  return min(min(min(raSleeve + mix(t, -t, LA_FREE_WALL_CURVE), raBody - t), raaEpi), raColumn - t);
}
float epicardialDistance(vec3 p, vec3 root, float dEllR, float wallT, float crestLoss, float zHinge,
                         float dCavRv, float atria, float dPaEpi, float colDist, out float rawEpi) {
  float z = p.z;
  float dLvEpi = dEllR - wallT - crestLoss;
  // decision 380: the ventricle's epicardium ends at its base, but around the root
  float rootGap = root.x > -90.0 ? root.y - root.z : 1e3;
  float dLvSac = smax(dLvEpi, min(zHinge - LV_SAC_ABOVE_HINGE_CM - z, rootGap - LV_SAC_ROOT_KEEP_CM), 0.2);
  float fw = RV_FW;
  // the outer face of the free wall as the RV block draws it now (pericardium.ts)
  float dRvEpi = dCavRv - rvFreeWallAt(fw, CONTRACTION, z, TV_CZ + TVZ, RV_APEX_FRAC * LV_LEN, FINE_ANATOMY > 0.5);
  // the sac around the outflow tract and the trunk stays where the pericardium is anchored (decision 111),
  // indenting inward over the proximal RVOT during early-diastolic tamponade collapse
  float rvCol = LA_FREE_WALL_CURVE < 0.5 ? 0.0 : RV_COLLAPSE;
  vec3 rvotA = vec3(RVOT_AX, RVOT_AY * (1.0 - 0.18 * rvCol), RVOT_AZ);
  vec3 rvotB = vec3(RVOT_BX, RVOT_BY, RVOT_BZ);
  float dRvotEpi = sdCapsule(p, rvotA, rvotB, RVOT_RA * (1.0 - 0.15 * rvCol) + fw);
  // decision 387: the atrioventricular groove's blend narrows above the groove
  float outBlend = LA_FREE_WALL_CURVE > 0.5 ? 0.5 : 0.8;
  rawEpi = smin(smin(smin(dLvSac, dRvEpi, 0.8), atria, avGrooveBlend(zHinge - z) * (FINE_ANATOMY > 0.5 && EFFUSION <= 0.0 ? 0.55 : 1.0)), smin(dRvotEpi, dPaEpi, outBlend), outBlend);
  return smax(rawEpi, PERICARDIUM_CM - colDist, 0.2);
}
`;
