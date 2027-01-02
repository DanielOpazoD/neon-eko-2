import { WALL_MOTION_BORDER_DEG, WALL_MOTION_BORDER_LEVEL } from '@/simulator/anatomy/lvGeometry';
import { SCAR_WALL_THIN_FRAC, WALL_MODULATION_GAIN } from '@/simulator/anatomy/lvWall';

// Analytic mid-apical Jacobian in classify/rvBandRadii.ts. Each vec2
// stores the first derivatives with respect to (azimuth, z).
export const GLSL_RV_BAND_RADII = /* glsl */ `
float bandRingSlope(float deg, float n, float first) {
  float span = 360.0 / n, b = floor(deg / span + 0.5);
  float border = 2.0 * ${WALL_MOTION_BORDER_DEG.toFixed(8)};
  float t = 0.5 + (deg - b * span) / border;
  if (t <= 0.0 || t >= 1.0) return 0.0;
  float a0 = wallMotionSegment(first + mod(b + n - 2.0, n));
  float a1 = wallMotionSegment(first + mod(b + n - 1.0, n));
  return (a1 - a0) * 6.0 * t * (1.0 - t) * 180.0 / (border * PI);
}

vec4 rvBandRadiiGradient(float az, float z, float ri, float ro) {
  float level = (z - ZANN) / LENGTH_NOW;
  float sn = sin(az), cs = cos(az), e = ellipseFactor(LV_RATIO, az);
  float eLogA = sn * cs * (1.0 - 1.0 / (LV_RATIO * LV_RATIO)) * e * e;
  vec4 profile = rvBodyProfile(level);
  float g = profile.x, dg = profile.y, gz = profile.z, dgz = profile.w;
  float slope = LV_RMAX * dg * e / LENGTH_NOW;
  float radial = sqrt(1.0 + min(9.0, slope * slope));
  float k = abs(slope) < 3.0 ? slope / (radial * radial) : 0.0;
  vec2 radialD = k * vec2(slope * eLogA, LV_RMAX * dgz * e / LENGTH_NOW);

  float azN = az < 0.0 ? az + TWO_PI : az;
  float off = azN - (RV_AZA + RV_AZP) * 0.5;
  float motion = 1.0;
  vec2 motionD = vec2(0.0);
  if (P(SEG_AMP_BASE) > 0.0) {
    float deg = off * 180.0 / PI + 180.0;
    float border = 2.0 * ${WALL_MOTION_BORDER_LEVEL.toFixed(8)};
    float t = clamp(0.5 + (level - 2.0 / 3.0) / border, 0.0, 1.0);
    float mid = wallMotionRing(deg, 6.0, 0.0, 7.0), apical = wallMotionRing(deg, 4.0, 45.0, 13.0);
    float midA = bandRingSlope(deg, 6.0, 7.0), apicalA = bandRingSlope(deg + 45.0, 4.0, 13.0);
    motion = mid + (apical - mid) * t * t * (3.0 - 2.0 * t);
    motionD.x = midA + (apicalA - midA) * t * t * (3.0 - 2.0 * t);
    motionD.y = (apical - mid) * 6.0 * t * (1.0 - t) / (border * LENGTH_NOW);
  }
  float withheld = (LV_RMAX_ED - LV_RMAX) * radial;
  float amplitude = (LV_RMAX + (1.0 - motion) * withheld) * e;
  float cav = amplitude * g;
  vec2 cavD = vec2(cav * eLogA, amplitude * gz) + g * e * withheld * ((1.0 - motion) * radialD - motionD);

  vec3 pt = vec3(cs * 1.6 + 7.3, sn * 1.6 + 2.1, level * 2.4);
  vec3 f = fract(pt), u = f * f * (3.0 - 2.0 * f);
  vec3 du = vec3(-1.6 * sn, 1.6 * cs, 2.4 / LENGTH_NOW) * 6.0 * f * (1.0 - f);
  float noise = -0.5;
  vec2 noiseD = vec2(0.0);
  for (int j = 0; j < 8; j++) {
    ivec3 corner = ivec3(j & 1, (j >> 1) & 1, j >> 2);
    float v = texelFetch(uNoise, ivec3(floor(pt)) + corner, 0)[3];
    vec3 weight = mix(1.0 - u, u, vec3(corner));
    vec3 dw = (2.0 * vec3(corner) - 1.0) * du;
    noise += v * weight.x * weight.y * weight.z;
    noiseD.x += v * (dw.x * weight.y + weight.x * dw.y) * weight.z;
    noiseD.y += v * weight.x * weight.y * dw.z;
  }
  float gain = ${WALL_MODULATION_GAIN.toFixed(8)} * (1.0 - level * level);
  float modulation = 1.0 + gain * noise;
  float stretch = 1.0 + (LV_THICK_K - 1.0) * motion;
  float scar = SCAR_IB_DB > 0.0 ? (0.5 - motion) / 0.4 : 0.0;
  float thin = ${SCAR_WALL_THIN_FRAC.toFixed(8)};
  float motionLog = (stretch > 0.6 ? (LV_THICK_K - 1.0) / stretch : 0.0)
    + (scar > 0.0 && scar < 1.0 ? thin / (0.4 * (1.0 - thin * scar)) : 0.0);
  float span = RV_AZP - RV_AZA;
  float border = clamp((span * 0.5 + 0.2 - abs(off)) / 0.4, 0.0, 1.0);
  float sep = border * border * (3.0 - 2.0 * border);
  float sepA = -6.0 * border * (1.0 - border) * sign(off) / 0.4;
  float base = LV_LVPWD + (LV_IVSD - LV_LVPWD) * sep;
  float baseA = (LV_IVSD - LV_LVPWD) * sepA;
  float taper = 2.0 * level - 1.0, ed = base + (APEX_T - base) * taper * taper;
  float apUpT = clamp((level - 0.76) / 0.08, 0.0, 1.0);
  float apDnT = clamp((level - 0.92) / 0.06, 0.0, 1.0);
  float apUp = apUpT * apUpT * (3.0 - 2.0 * apUpT), apDn = 1.0 - apDnT * apDnT * (3.0 - 2.0 * apDnT);
  float apEnv = apUp * apDn;
  float apScale = 1.0 - sep;
  float apThin = 1.0 - 0.24 * apScale * apEnv;
  float apThinA = 0.24 * sepA * apEnv;
  float apThinZ = -0.24 * apScale * ((6.0 * apUpT * (1.0 - apUpT) / (0.08 * LENGTH_NOW)) * apDn - apUp * (6.0 * apDnT * (1.0 - apDnT) / (0.06 * LENGTH_NOW)));
  float mUpT = clamp((level - 0.51) / 0.13, 0.0, 1.0);
  float mDnT = clamp((level - 0.74) / 0.14, 0.0, 1.0);
  float mUp = mUpT * mUpT * (3.0 - 2.0 * mUpT), mDn = 1.0 - mDnT * mDnT * (3.0 - 2.0 * mDnT);
  float mEnv = mUp * mDn;
  float mEnvZ = (6.0 * mUpT * (1.0 - mUpT) / (0.13 * LENGTH_NOW)) * mDn - mUp * (6.0 * mDnT * (1.0 - mDnT) / (0.14 * LENGTH_NOW));
  float mHarm = 0.025 * sin(3.0 * az) + 0.015 * sin(6.0 * az);
  float mHarmA = 0.075 * cos(3.0 * az) + 0.090 * cos(6.0 * az);
  float midOrg = 1.0 + mHarm * mEnv;
  float shift = septalShiftAt(SEPTAL_SHIFT, az, level);
  float apShift = septalApicalShift(SEPTAL_SHIFT, az, level);
  float dChord = septalDChordRadialCm(SEPTAL_SHIFT, az, level);
  float wall = ri - 0.05 - cav + shift + septalShoulder(shift, az) + apShift + dChord;
  vec2 modulationD = gain * noiseD - vec2(0.0, 2.0 * ${WALL_MODULATION_GAIN.toFixed(8)} * level * noise / LENGTH_NOW);
  vec2 edD = vec2(baseA * (1.0 - taper * taper), 4.0 * taper * (APEX_T - base) / LENGTH_NOW);
  vec2 innerD = cavD + wall * (radialD + motionLog * motionD + modulationD / modulation + edD / ed + vec2(apThinA / apThin + mHarmA * mEnv / midOrg, apThinZ / apThin + mHarm * mEnvZ / midOrg));
  if (shift > 0.0) {
    float blend = clamp((SEPTAL_SHIFT - 0.44) / 0.30, 0.0, 1.0);
    float axial = (level - 0.45) / 0.45, q = -cs;
    float uSep = max(0.0, (cos(az - 2.30) - 0.70) / 0.30);
    float u3 = uSep * uSep * uSep;
    float s = clamp((shift - 0.55) / 0.39, 0.0, 1.0);
    float s2 = clamp((shift - 0.36) / 0.22, 0.0, 1.0);
    float te = clamp((shift - 0.68) / 0.26, 0.0, 1.0);
    float s1v = s * s * (3.0 - 2.0 * s), s2v = s2 * s2 * (3.0 - 2.0 * s2);
    float esTame = 1.0 - 0.62 * te * te * (3.0 - 2.0 * te);
    float dEsTame = -0.62 * 6.0 * te * (1.0 - te) / 0.26;
    float sh1 = 0.72 * (1.0 - q) - 0.036, sh2 = 0.48 * (1.0 - q);
    float ds = 1.0
      + 6.0 * s * (1.0 - s) * (q * q * sh1 + 0.38 * esTame * u3) / 0.39
      + 6.0 * s2 * (1.0 - s2) * (q * q * sh2 + 0.36 * esTame * u3) / 0.22
      + (0.38 * s1v + 0.36 * s2v) * dEsTame * u3;
    innerD.x -= ds * shift * sn * (2.0 / q - 1.28 * blend / (1.0 + 1.28 * blend * (1.0 - q)))
      + s1v * (sn * q * (2.0 * sh1 - 0.72 * q) - (1.14 / 0.30) * esTame * uSep * uSep * sin(az - 2.30))
      + s2v * (sn * q * (2.0 * sh2 - 0.48 * q) - (1.08 / 0.30) * esTame * uSep * uSep * sin(az - 2.30));
    innerD.y += ds * shift * 2.0 * axial / (0.45 * LENGTH_NOW * (1.0 - axial * axial));
  }
  if (apShift > 0.0) {
    float blend = min(1.0, (SEPTAL_SHIFT - 0.44) / 0.30);
    float q = -cs, apT = (level - 0.58) / 0.38;
    innerD.x -= apShift * sn * (2.0 / q - 1.28 * blend / (1.0 + 1.28 * blend * (1.0 - q)));
    innerD.y -= apShift * (2.0 - 3.0 * apT) / (apT * (1.0 - apT) * 0.38 * LENGTH_NOW);
  }
  vec2 gapD = vec2(0.0);
  if (SEPTAL_SHIFT > 0.36) {
    float zUpT = clamp((level - 0.30) / 0.12, 0.0, 1.0);
    float zDnT = clamp((level - 0.86) / 0.10, 0.0, 1.0);
    float zUp = zUpT * zUpT * (3.0 - 2.0 * zUpT), zDn = 1.0 - zDnT * zDnT * (3.0 - 2.0 * zDnT);
    float zw = zUp * zDn;
    float dZw = (6.0 * zUpT * (1.0 - zUpT) / 0.12) * zDn - zUp * (6.0 * zDnT * (1.0 - zDnT) / 0.10);
    float edGain = smoothstep(0.36, 0.50, SEPTAL_SHIFT);
    float esFade = 1.0 - 0.68 * smoothstep(0.62, 0.86, SEPTAL_SHIFT);
    float dSepRaw = az - 2.35;
    float dSep = dSepRaw - TWO_PI * floor(dSepRaw / TWO_PI + 0.5);
    float sepC = 0.0, dSepC = 0.0;
    if (abs(dSep) < 0.75) {
      float invS2 = 1.0 / (0.75 * 0.75);
      float uS = 1.0 - dSep * dSep * invS2;
      float kS = 0.62 * edGain * esFade;
      sepC = kS * uS * uS;
      dSepC = kS * (-4.0 * uS * dSep * invS2);
    }
    float midAz = 0.5 * (RV_AZA + RV_AZP);
    float dMidRaw = az - midAz;
    float dMid = dMidRaw - TWO_PI * floor(dMidRaw / TWO_PI + 0.5);
    float c2 = -cos(2.0 * dMid);
    float ovalC = 0.0, dOvalC = 0.0;
    if (c2 > 0.0) {
      float kO = 0.26 * edGain * (0.65 + 0.35 * esFade);
      ovalC = kO * c2 * c2;
      dOvalC = kO * 4.0 * c2 * sin(2.0 * dMid);
    }
    innerD.x -= (dSepC - dOvalC) * zw;
    innerD.y -= (sepC - ovalC) * dZw / LENGTH_NOW;
    gapD = vec2(dSepC * zw, sepC * dZw / LENGTH_NOW);
  }
  if (ro <= ri) return vec4(innerD, innerD);
  float groove = (azN - RV_AZA) / span;
  float sine = sin(PI * groove), cosine = cos(PI * groove);
  float delta = groove - (PI + 0.04 - RV_AZA) / span;
  float inflow = 0.15 * exp(-delta * delta / (2.0 * 0.18 * 0.18));
  float shapeA = ((sine < 0.75 ? 0.7 * PI * cosine / sine : 0.0)
    - delta * inflow / (0.18 * 0.18 * (0.85 + inflow))) / span;
  float sRad = rvRadialState(TVZ, RV_TAPSE, CONTRACTION);
  float contraction = sRad * RV_RADIAL_SCALE;
  float plane = TV_CZ + TVZ, apex = RV_APEX_FRAC * LV_LEN, height = max(0.5, apex - plane);
  float apU = clamp(((z - plane) / height - 0.73) / 0.20, 0.0, 1.0);
  float apRelax = 1.0 - 0.42 * apU * apU * (3.0 - 2.0 * apU);
  float dApRelaxZ = -0.42 * 6.0 * apU * (1.0 - apU) / (0.20 * height);
  float rcBase = rvRadialContraction(groove);
  float radialScale = 1.0 - rcBase * apRelax * contraction;
  float r = min(1.0, 2.0 * groove);
  float scaleA = -12.0 * (RV_BODY_RADIAL_CONTRACTION - RV_INFUNDIBULAR_RADIAL_CONTRACTION) * r * (1.0 - r) * apRelax * contraction / span;
  float scaleZ = -rcBase * dApRelaxZ * contraction;
  float qAx = (z - plane) / height;
  float a = max(0.0, (qAx - 0.25) / 0.75), a4 = a * a * a * a;
  float phGlob = 1.0, phGlobZ = 0.0;
  if (RV_T >= 4.5) {
    float gUpT = clamp((qAx - 0.38) / 0.24, 0.0, 1.0);
    float gDnT = clamp((qAx - 0.70) / 0.18, 0.0, 1.0);
    float gUp = gUpT * gUpT * (3.0 - 2.0 * gUpT), gDn = 1.0 - gDnT * gDnT * (3.0 - 2.0 * gDnT);
    float gain = 0.25 + 0.10 * sRad;
    phGlob = 1.0 + gain * gUp * gDn;
    phGlobZ = gain * ((6.0 * gUpT * (1.0 - gUpT) / (0.24 * height)) * gDn - gUp * (6.0 * gDnT * (1.0 - gDnT) / (0.18 * height)));
  }
  float width = RV_T * rvAzProfile(RV_AZA, RV_AZP, groove) * rvAxialTaper(plane, apex, z) * phGlob * radialScale;
  vec2 widthD = vec2(width * (shapeA + scaleA / radialScale),
    width * (-(0.55 / (1.0 - 0.55 * a) + 2.5 * a4 / (1.0 - a4 * a)) / (0.75 * height) + phGlobZ / phGlob + scaleZ / radialScale));
  float den = ri + septalDChordGapCm(SEPTAL_SHIFT, az, level) + width;
  float kArea = 0.5 * (1.0 - LENGTH_NOW / (LV_LEN - ZANN)) / den;
  float area = 1.0 - kArea * cav;
  vec2 d = area * widthD - width * kArea * (cavD - cav * (innerD + gapD + widthD) / den);
  float h = (z - plane - 0.22 * LV_LEN) / (0.38 * LV_LEN);
  if (RV_COLLAPSE > 0.0 && abs(h) < 1.0) {
    float factor = 0.74 * RV_COLLAPSE, remaining = 1.0 - factor * sine * (1.0 - h * h);
    d.x = d.x * remaining - width * area * factor * PI * cosine * (1.0 - h * h) / span;
    d.y = d.y * remaining + width * area * factor * sine * 2.0 * h / (0.38 * LV_LEN);
  }
  return vec4(innerD, innerD + gapD + d);
}
`;
