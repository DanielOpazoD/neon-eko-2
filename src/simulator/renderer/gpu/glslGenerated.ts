// Pure scalar geometry/acoustic helper functions mirrored from TypeScript for WebGL2 GLSL shaders.
// Despite the file's name nothing generates them: each is written by hand after the TypeScript export its
// `// src/...: fnName` line names, and must keep that line. `cpuGpuParity.test.ts` translates every annotated
// function back to JavaScript (shaderMirrors.ts) and evaluates it against its original on sampled inputs, so a
// coefficient, branch or constant changed on one side only fails `npm test`.

import { REGISTERED_SEGMENTS, TRICUSPID_CHORD_START } from '@/simulator/anatomy/chordae';

/** Pure scalar functions shared by the CPU tracer and the WebGL2 shaders. */
export const GLSL_GENERATED = /* glsl */ `
// src/core/acousticTrig.ts: acousticTrig
float acousticTrig(float x, float shift) {
  float halfTurns = floor(x * 0.3183098861837907 + 0.5 + shift);
  float n = halfTurns - shift;
  float t = (x - n * 3.140625) - n * 0.00096765358979323846;
  float u = t * t;
  float p = 1.0 / 6227020800.0;
  p = p * u - 1.0 / 39916800.0;
  p = p * u + 1.0 / 362880.0;
  p = p * u - 1.0 / 5040.0;
  p = p * u + 1.0 / 120.0;
  p = p * u - 1.0 / 6.0;
  float s = t + t * u * p;
  return halfTurns - 2.0 * floor(0.5 * halfTurns) > 0.5 ? -s : s;
}
// src/core/acousticTrig.ts: acousticSin
float acousticSin(float x) { return acousticTrig(x, 0.0); }
// src/core/acousticTrig.ts: acousticCos
float acousticCos(float x) { return acousticTrig(x, 0.5); }
// src/core/noise.ts: fastAtan2
float fastAtan2(float y, float x) {
  float ax = abs(x), ay = abs(y);
  float a = min(ax, ay) / (max(ax, ay) + 1e-12);
  float s = a * a;
  float r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a;
  if (ay > ax) r = 1.57079637 - r;
  if (x < 0.0) r = 3.14159274 - r;
  if (y < 0.0) r = -r;
  return r;
}
// src/simulator/anatomy/thoraxModel.ts: contactSlope
float contactSlope(float a, float b, float x) {
  if (x <= a || x >= b) return 0.0;
  float t = (x - a) / (b - a);
  return 6.0 * t * (1.0 - t) / (b - a);
}
// src/simulator/anatomy/valveSkirt.ts: annulusOffset
float annulusOffset(float phi, float saddlePhi, float saddle, float tiltC, float tiltS, float lift) {
  float sn = sin(phi - saddlePhi);
  float anterior = max(0.0, sin(phi));
  return saddle * (sn * sn - 0.5) + tiltC * cos(phi) + tiltS * sin(phi) + lift
    + tiltS * pow(anterior, 6.0) * smoothstep(-0.42, 0.0, tiltC) * (0.88 - 0.65 * cos(phi));
}
// src/simulator/anatomy/valveSkirt.ts: tvInflowTaper
float tvInflowTaper(float h, float close, float bulge) {
  if (h < -close) {
    return 2.0 * (-h - close);
  }
  if (h <= 0.0) {
    return 0.0;
  }
  float past = max(0.0, h - 1.6);
  return -bulge * min(1.0, h / 0.8) + 0.25 * past + 0.25 * past * past;
}
// src/simulator/anatomy/valveSkirt.ts: tvShortening
float tvShortening(float contraction, float rvRadialScale) {
  return TV_SYSTOLIC_SHORTENING * contraction * min(1.0, rvRadialScale);
}
// src/simulator/anatomy/lvShape.ts: ellipseFactor
float ellipseFactor(float ratio, float az) {
  float c = cos(az);
  float s = sin(az) / ratio;
  return 1.0 / sqrt(c * c + s * s);
}
// src/simulator/anatomy/lvShape.ts: axialWallFactor
float axialWallFactor(float zeta, float apexFrac) {
  if (zeta <= 0.5) {
    return 1.0;
  }
  float u = min(1.0, (zeta - 0.5) / 0.5);
  return 1.0 - (1.0 - apexFrac) * u * u;
}
// src/simulator/anatomy/lvShape.ts: lvNeckWeight
float lvNeckWeight(float zeta) {
  if (zeta >= LV_NECK_ZETA) {
    return 0.0;
  }
  if (zeta <= 0.0) {
    return 1.0;
  }
  float u = 1.0 - zeta / LV_NECK_ZETA;
  return u * u;
}
// src/simulator/anatomy/rv.ts: rvAxialTaper
float rvAxialTaper(float tvPlane, float zApex, float z) {
  if (z <= tvPlane) {
    float a = min(1.0, (tvPlane - z) / 1.5);
    return 1.0 - 0.15 * a * a * (3.0 - 2.0 * a);
  }
  float q = min(1.0, (z - tvPlane) / max(0.5, zApex - tvPlane));
  float s = max(0.0, (q - 0.25) / 0.75);
  return (1.0 - 0.55 * s) * sqrt(max(0.0, 1.0 - s * s * s * s * s));
}
// src/simulator/anatomy/rv.ts: rvAzProfile
float rvAzProfile(float rvAzA, float rvAzP, float u) {
  float sn = sin(PI * u);
  float uIn = (PI + 0.04 - rvAzA) / (rvAzP - rvAzA);
  float inflow = exp(-((u - uIn) * (u - uIn)) / (2.0 * 0.18 * 0.18));
  return pow(min(1.0, max(0.0, sn) / 0.75), 0.7) * (0.85 + 0.15 * inflow);
}
// src/simulator/anatomy/rv.ts: rvFloorZ
float rvFloorZ(float tvCz, float tvZ, float pvZ, float u, float off) {
  float uInf = 0.35;
  float wd = min(1.0, max(0.0, (u - 0.2) / 0.4));
  float descent = pvZ + (tvZ - pvZ) * wd * wd * (3.0 - 2.0 * wd);
  if (u >= uInf) {
    return tvCz + descent + off;
  }
  float w = u / uInf;
  return tvCz + descent + off * w - 2.6 * (1.0 - w);
}
// src/simulator/anatomy/rv.ts: rvRadialContraction
float rvRadialContraction(float u) {
  float s = min(1.0, max(0.0, u / 0.5));
  return RV_INFUNDIBULAR_RADIAL_CONTRACTION + (RV_BODY_RADIAL_CONTRACTION - RV_INFUNDIBULAR_RADIAL_CONTRACTION) * s * s * (3.0 - 2.0 * s);
}
// src/simulator/anatomy/rv.ts: rvRadialState
float rvRadialState(float tvZ, float tapseCm, float contraction) {
  return tapseCm > 0.0 ? min(contraction, max(0.0, tvZ / tapseCm)) : contraction;
}
// src/simulator/anatomy/rv.ts: rvHingeWeight
float rvHingeWeight(float dAz, float halfAz, float h, float sRad) {
  float sc = min(1.0, max(0.0, sRad));
  float fade = RV_HINGE_FADE_RAD + 0.35 * sc;
  float plateau = RV_HINGE_PLATEAU_CM * (1.0 - 0.75 * sc);
  float ramp = RV_HINGE_CM * (1.0 - 0.3333333333333333 * sc);
  float a = min(1.0, max(0.0, (halfAz + fade - dAz) / fade));
  float g = min(1.0, max(0.0, (h - plateau) / ramp));
  return a * a * (3.0 - 2.0 * a) * (1.0 - g * g * (3.0 - 2.0 * g));
}
// src/simulator/anatomy/rv.ts: rvHingeRadius
float rvHingeRadius(float rc, float R, float dAz) {
  float sn = rc * sin(dAz);
  return rc * cos(dAz) + sqrt(max(0.0, R * R - sn * sn));
}
// src/simulator/anatomy/rv.ts: rvInflowSlack
float rvInflowSlack(float h) {
  return 1.5 * max(0.0, RV_INFLOW_REACH_CM - h);
}
// src/simulator/anatomy/lvWall.ts: septalShiftAt
float septalShiftAt(float shiftCm, float az, float levelFrac) {
  if (shiftCm <= 0.0) {
    return 0.0;
  }
  float c = -cos(az);
  if (c <= 0.0) {
    return 0.0;
  }
  float zw = 1.0 - (((levelFrac - 0.45) / 0.45) * ((levelFrac - 0.45) / 0.45));
  if (zw <= 0.0) {
    return 0.0;
  }
  float flatBlend = min(1.0, max(0.0, (shiftCm - 0.44) / 0.30));
  return shiftCm * c * c * (1.0 + 1.28 * flatBlend * (1.0 - c)) * zw;
}
// src/simulator/anatomy/lvWall.ts: septalApicalShift
float septalApicalShift(float shiftCm, float az, float levelFrac) {
  if (shiftCm <= 0.44 || levelFrac <= 0.40 || levelFrac >= 0.96) return 0.0;
  float c = -cos(az);
  if (c <= 0.0) return 0.0;
  float flatBlend = min(1.0, max(0.0, (shiftCm - 0.44) / 0.30));
  float s2 = 1.0 - c * c;
  float pmWin = smoothstep(0.40, 0.48, levelFrac) * (1.0 - smoothstep(0.55, 0.61, levelFrac));
  float esShoulder = smoothstep(0.62, 0.84, shiftCm) * 1.15 * pmWin * c * c * s2;
  float apExtra = 0.0;
  if (levelFrac > 0.58) {
    float apT = (levelFrac - 0.58) / 0.38;
    apExtra = shiftCm * c * c * (1.0 + 1.28 * flatBlend * (1.0 - c)) * 1.52 * flatBlend * apT * apT * (1.0 - apT);
  }
  return esShoulder + apExtra;
}
// src/simulator/anatomy/lvWall.ts: septalShoulder
float septalShoulder(float shift, float az) {
  if (shift <= 0.36) return 0.0;
  float c = max(0.0, -cos(az));
  float uSep = max(0.0, (cos(az - 2.30) - 0.70) / 0.30);
  float u3 = uSep * uSep * uSep;
  float esTame = 1.0 - 0.62 * smoothstep(0.68, 0.94, shift);
  return
    smoothstep(0.55, 0.94, shift) * (c * c * (0.72 * (1.0 - c) - 0.036) + 0.38 * esTame * u3) +
    smoothstep(0.36, 0.58, shift) * (c * c * (0.48 * (1.0 - c)) + 0.36 * esTame * u3);
}
// src/simulator/anatomy/lvWall.ts: septalCrestFactor
float septalCrestFactor(float az, float zRel) {
  float da = abs(az - SEPTAL_CREST_AZ);
  if (da > PI) {
    da = 2.0 * PI - da;
  }
  if (da >= SEPTAL_CREST_HALF_WIDTH) {
    return 1.0;
  }
  float cw = cos((da / SEPTAL_CREST_HALF_WIDTH) * (PI / 2.0));
  float d = zRel - SEPTAL_CREST_Z_CM;
  float f = 1.0;
  if (d <= 0.0) {
    f = 0.2;
  } else {
    if (d < 0.1) {
      f = 0.2 + 1.1 * d;
    } else {
      if (d < 0.2) {
        f = 0.31 + 1.2 * (d - 0.1);
      } else {
        if (d < 0.5) {
          f = 0.43 + 0.7 * (d - 0.2);
        } else {
          if (d < 1.0) {
            f = 0.64 + 0.72 * (d - 0.5);
          }
        }
      }
    }
  }
  return 1.0 - cw * cw * (1.0 - f);
}
// src/simulator/anatomy/lvWall.ts: septalShare
float septalShare(float az, float rvAzA, float rvAzP) {
  float d = az - (rvAzA + rvAzP) * 0.5;
  float off = abs(d - 2.0 * PI * floor(d / (2.0 * PI) + 0.5));
  float t = min(1.0, max(0.0, ((rvAzP - rvAzA) * 0.5 + 0.2 - off) / 0.4));
  return t * t * (3.0 - 2.0 * t);
}
// src/simulator/anatomy/lvSegments.ts: lvSegmentCode
float lvSegmentCode(float azimuthRad, float levelFrac, float rvAzA, float rvAzP) {
  float septal = (rvAzA + rvAzP) * 0.5;
  float raw = ((azimuthRad - septal) * 180.0) / PI + 180.0;
  float deg = raw - 360.0 * floor(raw / 360.0);
  if (deg >= 360.0) {
    deg = 0.0;
  }
  float quadrant = 15.0;
  if (deg < 45.0 || deg >= 315.0) {
    quadrant = 16.0;
  } else {
    if (deg < 135.0) {
      quadrant = 13.0;
    } else {
      if (deg < 225.0) {
        quadrant = 14.0;
      }
    }
  }
  if (levelFrac >= 1.0) {
    return quadrant + 4.0;
  }
  if (levelFrac >= 2.0 / 3.0) {
    return quadrant;
  }
  float base = levelFrac < 1.0 / 3.0 ? 0.0 : 6.0;
  if (deg < 60.0) {
    return base + 6.0;
  }
  if (deg < 120.0) {
    return base + 1.0;
  }
  if (deg < 180.0) {
    return base + 2.0;
  }
  if (deg < 240.0) {
    return base + 3.0;
  }
  if (deg < 300.0) {
    return base + 4.0;
  }
  return base + 5.0;
}
// src/simulator/anatomy/lvSegments.ts: lvWallKind
float lvWallKind(float code) {
  float c = code >= 17.0 ? code - 4.0 : code;
  if (c == 2.0 || c == 3.0 || c == 8.0 || c == 9.0 || c == 14.0) {
    return 1.0;
  }
  if (c == 1.0 || c == 7.0 || c == 13.0) {
    return 2.0;
  }
  if (c == 4.0 || c == 5.0 || c == 10.0 || c == 11.0 || c == 15.0) {
    return 3.0;
  }
  return 0.0;
}
// src/simulator/anatomy/classify/root.ts: rootBend
float rootBend(float t) {
  float u = max(0.0, min(1.0, (t - 1.33) / 0.67));
  return u * u * (3.0 - 2.0 * u);
}
// src/simulator/anatomy/classify/pericardium.ts: avGrooveBlend
float avGrooveBlend(float h) {
  float t = min(1.0, max(0.0, (h - AV_GROOVE_BLEND_TOP_CM) / AV_GROOVE_BLEND_FADE_CM));
  return max(AV_GROOVE_BLEND_MIN_CM, AV_GROOVE_BLEND_CM * (1.0 - t));
}
// src/simulator/anatomy/thoraxModel.ts: posteriorMediastinumDistance
float posteriorMediastinumDistance(float x, float y, float z) {
  if (y > 0.2 || z < DESC_AORTA_Z) {
    return 1.0;
  }
  float rx = DESC_AORTA_MAX_OUTER_R;
  float rz = DESC_AORTA_R + DESC_AORTA_WALL;
  float ax = (x - DESC_AORTA_X) / rx;
  float zClamped = min(max(z - DESC_AORTA_Z, 0.0), 2.0);
  float az = (z - DESC_AORTA_Z - zClamped) / (rz * 0.85);
  return ax * ax + az * az - 1.0;
}
// src/simulator/anatomy/thoraxModel.ts: superiorMediastinumDistance
float superiorMediastinumDistance(float x, float y, float z) {
  float u = min(1.0, max(0.0, (y - 4.2) / 1.8));
  float arch = smoothstep(5.3, 6.5, y) * smoothstep(2.8, 4.4, -z);
  float neck = smoothstep(7.1, 10.0, y) * smoothstep(-15.5, -10.2, z);
  float shoulder = smoothstep(5.5, 7.0, y) * (1.0 - smoothstep(-0.6, 1.2, x));
  float halfWidth = (1.8 + 0.65 * arch + 1.05 * neck + 1.35 * shoulder) * u * u * (3.0 - 2.0 * u);
  float superior = 1.0;
  if (halfWidth > 0.05) {
    float sx = (x - 1.2) / halfWidth;
    float postZ = 10.0 - 0.6 * smoothstep(6.5, 8.0, y);
    float sz = (z + 5.8) / (z < -5.8 ? postZ + neck : 4.8 + 0.45 * shoulder);
    superior = sx * sx + sz * sz - 1.0;
  }
  float rise = 0.8 * smoothstep(9.0, 11.0, -z);
  float v = min(1.0, max(0.0, (y - 2.2 - rise) / 1.2));
  float w = min(1.0, max(0.0, (y - 5.4) / 0.4));
  float radius = (1.15 + 0.7 * smoothstep(4.35, 5.2, y)) *
    v * v * (3.0 - 2.0 * v) * (1.0 - w * w * (3.0 - 2.0 * w));
  float bridge = 1.0;
  if (radius > 0.05) {
    float bx = 0.5 + (DESC_AORTA_X - 1.7) * smoothstep(4.35, 5.2, y);
    float bz = DESC_AORTA_Z + 8.3;
    float t = min(1.0, max(0.0, ((x - 1.2) * bx + (z + 8.3) * bz) / (bx * bx + bz * bz)));
    float dx = (x - 1.2 - t * bx) / radius;
    float dz = (z + 8.3 - t * bz) / radius;
    bridge = dx * dx + dz * dz - 1.0;
  }
  return min(superior, bridge);
}
// src/simulator/anatomy/thoraxModel.ts: mediastinumDistance
float mediastinumDistance(float x, float y, float z) {
  return min(posteriorMediastinumDistance(x, y, z), superiorMediastinumDistance(x, y, z));
}
// src/simulator/anatomy/classify/atriaVessels.ts: atrialScale
float atrialScale(float booster, float reservoir, float contraction) {
  return booster * (reservoir + (1.0 - reservoir) * contraction);
}
// src/simulator/anatomy/classify/atriaVessels.ts: raFreeWallDisplacement
float raFreeWallDisplacement(float collapse, float lateral, float transverse, float axial) {
  if (collapse <= 0.0 || lateral <= 0.0) return 0.0;
  float side = min(1.0, lateral / 0.72);
  float t = 0.68 * transverse;
  float patchWeight = max(0.0, 1.0 - t * t - 0.85 * axial * axial);
  return 1.48 * collapse * side * side * (3.0 - 2.0 * side) * patchWeight * patchWeight;
}
// src/simulator/anatomy/classify/atriaVessels.ts: appendageScale
float appendageScale(float booster, float reservoir, float contraction) {
  float res = 1.0 - (1.0 - reservoir) * RAA_PASSIVE_SHARE;
  return (1.0 - (1.0 - booster) * RAA_BOOSTER_GAIN) * (res + (1.0 - res) * contraction);
}
// src/simulator/anatomy/mitralValve.ts: mitralSegOpenness
float mitralSegOpenness(float open, float sam, float q, float seg) {
  float segW = seg < 0.5 ? 0.18 : (seg < 1.5 ? 0.64 : 1.0);
  float uPos = clamp((q - 0.30) / 0.26, 0.0, 1.0);
  float share = max(0.0, 1.0 - q * q) * (1.0 - uPos * uPos * (3.0 - 2.0 * uPos));
  return max(open, sam * share * segW);
}
// src/simulator/anatomy/mitralValve.ts: mitralClosedArchCm
float mitralClosedArchCm(float tent, float seg) {
  if (seg >= 1.5) return 0.0;
  if (tent < 0.0) return tent * (seg < 0.5 ? 1.12 : 2.05);
  if (tent > 0.61) return (tent - 0.61) * (seg < 0.5 ? 1.15 : 1.98);
  return 0.0;
}
// src/simulator/anatomy/mitralValve.ts: mitralAnnulusMacThickCm
float mitralAnnulusMacThickCm(float calc, float basal, float mural, float uNorm) {
  if (basal < 0.5 || calc <= 0.0 || mural <= 0.18) return 0.0;
  float t = min(1.0, (mural - 0.18) / 0.54);
  float arc = t * t * (3.0 - 2.0 * t);
  float macScale = min(1.0, calc / 0.3);
  float nod = 0.72 + 0.28 * cos(3.2 * uNorm + 1.25);
  return 0.13 * macScale * arc * nod;
}
// src/simulator/anatomy/mitralValve.ts: mitralAnnulusCalcium
float mitralAnnulusCalcium(float calc, float basal, float mural, float uNorm) {
  float base = MITRAL_ANNULUS_CALCIUM_SHARE * calc;
  if (basal < 0.5 || calc <= 0.0 || mural <= 0.18) return base;
  float t = min(1.0, (mural - 0.18) / 0.54);
  float arc = t * t * (3.0 - 2.0 * t);
  float macScale = min(1.0, calc / 0.3);
  float nod = 0.72 + 0.28 * cos(3.2 * uNorm + 1.25);
  return min(0.85, base + 0.68 * sqrt(macScale) * arc * nod);
}
// src/simulator/anatomy/aorticValve.ts: aorticStiffness
float aorticStiffness(float thickness) {
  return max(0.0, min(1.0, (thickness - 0.14) / 0.1));
}
// src/simulator/anatomy/aorticValve.ts: aorticCoaptHalf
float aorticCoaptHalf(float thickness, float overlap) {
  float ov = max(0.0, min(1.0, overlap));
  float stiff = aorticStiffness(thickness);
  return AV_COAPT_HALF + 0.028 * stiff * ov * ov;
}
// src/simulator/anatomy/laGeometry.ts: iasThickness
float iasThickness(float fo, float fossaCm) {
  float t = min(1.0, max(0.0, (fo - IAS_FOSSA_EDGE_FROM) / (IAS_FOSSA_EDGE_TO - IAS_FOSSA_EDGE_FROM)));
  return fossaCm + (IAS_MUSCULAR_CM - fossaCm) * t * t * (3.0 - 2.0 * t);
}
// src/simulator/anatomy/laGeometry.ts: iasThicknessFor
float iasThicknessFor(float fo, float fossaCm, float muscularCm) {
  float t = min(1.0, max(0.0, (fo - IAS_FOSSA_EDGE_FROM) / (IAS_FOSSA_EDGE_TO - IAS_FOSSA_EDGE_FROM)));
  return fossaCm + (muscularCm - fossaCm) * t * t * (3.0 - 2.0 * t);
}
// src/simulator/anatomy/laGeometry.ts: iasThicknessSlope
float iasThicknessSlope(float fo, float fossaCm, float muscularCm) {
  float span = IAS_FOSSA_EDGE_TO - IAS_FOSSA_EDGE_FROM;
  float t = clamp((fo - IAS_FOSSA_EDGE_FROM) / span, 0.0, 1.0);
  return (muscularCm - fossaCm) * 6.0 * t * (1.0 - t) / span;
}
// src/simulator/anatomy/laGeometry.ts: iasBow
float iasBow(float fo, float contraction, float biasCm) {
  float reach = biasCm < 0.0 ? IAS_BOW_REACH * 2.35 : IAS_BOW_REACH;
  float t = min(1.0, fo / reach);
  float swing = biasCm < 0.0 ? IAS_BOW_CM * 0.35 : IAS_BOW_CM;
  return (swing * contraction + biasCm) * (1.0 - t * t * (3.0 - 2.0 * t));
}
// src/simulator/anatomy/laGeometry.ts: iasBowSlope
float iasBowSlope(float fo, float contraction, float biasCm) {
  float reach = biasCm < 0.0 ? IAS_BOW_REACH * 2.35 : IAS_BOW_REACH;
  if (fo <= 0.0 || fo >= reach) return 0.0;
  float t = fo / reach;
  float swing = biasCm < 0.0 ? IAS_BOW_CM * 0.35 : IAS_BOW_CM;
  return (-6.0 * (swing * contraction + biasCm) * t * (1.0 - t)) / reach;
}
// src/simulator/anatomy/classify/atriaVessels.ts: hepaticConfluence
float hepaticConfluence(float ivc, float hv) {
  return smin(ivc, hv, 0.58);
}
// src/simulator/anatomy/classify/atriaVessels.ts: svcRoofLumenFillet
float svcRoofLumenFillet(float dRa, float dSvcMouth) {
  return smin(dRa, dSvcMouth, 0.22);
}
// src/simulator/anatomy/classify/atriaVessels.ts: svcRoofWallFillet
float svcRoofWallFillet(float dRaWall, float dSvcRoof, float raWallCm) {
  float w = max(1e-4, raWallCm);
  float outerShift = max(0.0, raWallCm - 0.12) * clamp(dRaWall / w, 0.0, 1.0);
  return max(dRaWall - 0.12, smin(dRaWall, dSvcRoof + outerShift, 0.22));
}
// src/simulator/anatomy/pulmonaryVeins.ts: rightVeinOstiumX
float rightVeinOstiumX(float laX, float a, float t, float xMin) {
  return max(laX - a * cos(t), xMin);
}
// src/simulator/anatomy/pulmonaryVeins.ts: rightInferiorVeinX
float rightInferiorVeinX(float ox, float septalFace) {
  return smax(ox, septalFace + 0.39, 0.18);
}
// src/simulator/anatomy/laGeometry.ts: laMedialFaceOffset
float laMedialFaceOffset(float gap, float flatCm) {
  float t = min(1.0, max(0.0, (gap - flatCm) / LA_SEPTAL_TAPER_CM));
  return gap * t * t * (3.0 - 2.0 * t);
}
// src/simulator/anatomy/laGeometry.ts: laBaseShelf
float laBaseShelf(float dz) {
  return (LA_BASE_SHELF_CM * min(1.0, max(0.0, (dz - LA_BASE_SHELF_RISE_CM) / (LA_BASE_SHELF_FULL_CM - LA_BASE_SHELF_RISE_CM))));
}
// src/simulator/anatomy/laGeometry.ts: laBaseSdf
float laBaseSdf(float x, float laX, float xFace, float cornerOff, float z, float zRef, float zHinge, float dCrossRef, float dCrossEq, float rootClearBase, float outlineSdf, float lateralShare) {
  float dz = zHinge - z;
  float shared = max(max(max(xFace + cornerOff - x, zRef - z), -dz), rootClearBase);
  float t = min(1.0, max(0.0, dz / (zHinge - zRef)));
  float bound = (dCrossEq - LA_BASE_SECTION_SLACK_CM) * (1.0 - t) + dCrossRef * t;
  float flare = max(min(LA_BASE_FLARE * dz, LA_BASE_SHELF_CM + (1.0 - lateralShare) * LA_BASE_FLARE_RELEASE_CM), laBaseShelf(dz) * lateralShare);
  return min(max(max(shared, dCrossRef), x - laX), max(max(shared, bound), outlineSdf - flare));
}
// src/simulator/anatomy/laGeometry.ts: laBaseLateralShare
float laBaseLateralShare(float dx, float dy) {
  float c = dx / max(0.000001, sqrt(dx * dx + dy * dy));
  float t = min(1.0, max(0.0, (c - LA_SHELF_COS_FROM) / (LA_SHELF_COS_FULL - LA_SHELF_COS_FROM)));
  return t * t * (3.0 - 2.0 * t);
}
// src/simulator/anatomy/laGeometry.ts: atrialShoulderOffset
float atrialShoulderOffset(float w, float h) {
  float t = clamp(w / 0.72, -1.0, 1.0);
  float e = 1.0 - t * t;
  float u = clamp((h - 0.16) / 0.6, 0.0, 1.0);
  return 0.3 * t * e * e * u * u * (3.0 - 2.0 * u);
}
// src/simulator/anatomy/laGeometry.ts: laReservoirSpan
float laReservoirSpan(float uy, float dilation) {
  float u = (uy - 0.39 + 0.5 * dilation) / 0.65;
  float span = max(0.0, 1.0 - u * u);
  return (1.0 - dilation) * (span * span - 0.30 + 0.61 * dilation);
}
// src/simulator/anatomy/laGeometry.ts: laRoofShoulder
float laRoofShoulder(float ux, float uy) {
  float r2 = ux * ux + 0.7 * uy * uy;
  return 0.075 * r2 * (r2 - 0.75) / (1.0 + r2 * r2);
}
// src/simulator/anatomy/laGeometry.ts: laLateralWallSdf
float laLateralWallSdf(float x, float y, float h, float w, float laX, float xLat, float yArc, float hold, float top, float front) {
  float t = min(1.0, max(0.0, (w - hold) / (top - hold)));
  float xWall = xLat + (laX - xLat) * t * t * (3.0 - 2.0 * t);
  float r = LA_LATERAL_WALL_ROUND_CM;
  float f = min(1.0, max(0.0, (x - laX) / LA_LATERAL_WALL_FRONT_RAMP_CM));
  float fy = (front * f * f * (3.0 - 2.0 * f)) / 2.0;
  float qx = x - xWall + r;
  float qy = abs(y - yArc - fy) - LA_LATERAL_WALL_HALF_AP_CM - fy + r;
  float dXY = sqrt(max(qx, 0.0) * max(qx, 0.0) + max(qy, 0.0) * max(qy, 0.0)) + min(max(qx, qy), 0.0) - r;
  return max(max(dXY, LA_BASE_SHELF_RISE_CM - h), laX - x);
}
// src/simulator/anatomy/laGeometry.ts: laLateralWallBlend
float laLateralWallBlend(float h) {
  return max(LA_LATERAL_WALL_BLEND_MIN_CM, LA_LATERAL_WALL_BLEND_CM * min(1.0, max(0.0, (h - LA_BASE_SHELF_RISE_CM) / LA_LATERAL_WALL_BLEND_CM)));
}
// src/simulator/anatomy/laGeometry.ts: laFootprintScale
float laFootprintScale(float bo) {
  return 0.5 * (1.0 + bo);
}
// src/simulator/anatomy/laGeometry.ts: laRootHold
float laRootHold(float rootT, float rootOuter, float lateralCm) {
  if (rootT < -LA_ROOT_HOLD_T_FADE_CM || rootT > LA_ROOT_HOLD_T_MAX_CM) {
    return 0.0;
  }
  float sx = min(1.0, max(0.0, lateralCm / LA_ROOT_HOLD_SEPTAL_CM - 1.0));
  float q = min(1.0, max(0.0, (rootOuter - LA_ROOT_HOLD_NEAR_CM) / (LA_ROOT_HOLD_FAR_CM - LA_ROOT_HOLD_NEAR_CM)));
  float a = min(1.0, max(0.0, (rootT + LA_ROOT_HOLD_T_FADE_CM) / LA_ROOT_HOLD_T_FADE_CM));
  float b = min(1.0, max(0.0, (LA_ROOT_HOLD_T_MAX_CM - rootT) / LA_ROOT_HOLD_T_FADE_CM));
  return ((1.0 - q * q * (3.0 - 2.0 * q)) * a * a * (3.0 - 2.0 * a) * b * b * (3.0 - 2.0 * b) * sx * sx * (3.0 - 2.0 * sx));
}
// src/simulator/anatomy/classify/pericardium.ts: parietalSdf
float parietalSdf(float dSac, float colDist) {
  return smax(dSac, PERICARDIUM_CM - colDist, PARIETAL_COLUMN_BLEND_CM);
}
// src/simulator/anatomy/classify/pericardium.ts: posteriorColumnDistance
float posteriorColumnDistance(float x, float y, float z, float ux, float uy, float uz, float ax, float ay, float az, float sx, float sy, float sz, float pnx, float pny, float pnz) {
  float dax = x - ax;
  float day = y - ay;
  float daz = z - az;
  float ta = dax * ux + day * uy + daz * uz;
  float dA = sqrt(max(0.0, dax * dax + day * day + daz * daz - ta * ta)) - DESC_AORTA_MAX_OUTER_R;
  float dsx = x - sx;
  float dsy = y - sy;
  float dsz = z - sz;
  float ts = dsx * ux + dsy * uy + dsz * uz;
  float dS = sqrt(max(0.0, dsx * dsx + dsy * dsy + dsz * dsz - ts * ts)) - SPINE_R;
  float ezOff = ESOPHAGUS_Z - SPINE_Z;
  float dex = x - (sx - ezOff * pnx);
  float dey = y - (sy - ezOff * pny);
  float dez = z - (sz - ezOff * pnz);
  float te = dex * ux + dey * uy + dez * uz;
  float pex = dex - te * ux;
  float pey = dey - te * uy;
  float pez = dez - te * uz;
  float ezProj = pex * pnx + pey * pny + pez * pnz;
  float ex2 = max(0.0, pex * pex + pey * pey + pez * pez - ezProj * ezProj);
  float nx2 = ex2 / (ESOPHAGUS_RX * ESOPHAGUS_RX);
  float nz2 = (ezProj * ezProj) / (ESOPHAGUS_RZ * ESOPHAGUS_RZ);
  float k0 = sqrt(nx2 + nz2);
  float k1 = sqrt(nx2 / (ESOPHAGUS_RX * ESOPHAGUS_RX) + nz2 / (ESOPHAGUS_RZ * ESOPHAGUS_RZ));
  float dE = k0 > 1e-6 ? (k0 * (k0 - 1.0)) / k1 : -ESOPHAGUS_RZ;
  return min(dA, min(dS, dE));
}
// src/simulator/anatomy/classify/rightVentricle.ts: rvBandAzSlope
float rvBandAzSlope(float x, float y) {
  float hi = max(abs(x), abs(y)) + 1e-12;
  float a = min(abs(x), abs(y)) / hi;
  float s = a * a;
  return (((-7.0 * 0.0464964749 * s + 5.0 * 0.15931422) * s - 3.0 * 0.327622764) * s + 1.0) / (hi * hi);
}
// src/simulator/anatomy/classify/rightVentricle.ts: rvFreeWallNow
float rvFreeWallNow(float freeWallCm, float contraction) {
  return freeWallCm * (1.0 + 0.25 * contraction);
}
// src/simulator/anatomy/classify/rightVentricle.ts: rvOutflowScale
float rvOutflowScale(float contraction) {
  return 0.85 + 0.15 * (1.0 - contraction);
}
// src/simulator/anatomy/classify/rightVentricle.ts: rvotContractionScale
float rvotContractionScale(float sEff, float factor) {
  return 1.0 - factor * max(0.0, min(1.2, sEff));
}
// src/simulator/renderer/acoustic/acoustics.ts: arterialWallGain
float arterialWallGain(float incidence, float pulmonary) {
  float t = smoothstep(0.0, 0.7, incidence);
  return pulmonary > 0.5 ? 0.49 + 0.37 * t : 0.32 + 0.68 * t;
}
// src/simulator/renderer/acoustic/acoustics.ts: myoFibreGain
float myoFibreGain(float beamDotFibre) {
  float p0 = MYO_ANISO_FLOOR * MYO_ANISO_FLOOR;
  float across = max(0.0, 1.0 - beamDotFibre * beamDotFibre);
  return sqrt(p0 + (1.0 - p0) * pow(across, MYO_POWER_Q));
}
// src/simulator/renderer/acoustic/acoustics.ts: myoHelixGain
float myoHelixGain(float dphi, float dz, float u) {
  float alpha = ((MYO_HELIX_ENDO_DEG + (MYO_HELIX_EPI_DEG - MYO_HELIX_ENDO_DEG) * u) * PI) / 180.0;
  float c = cos(alpha) * dphi + sin(alpha) * dz;
  return myoFibreGain(c);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvProjectionGain
float lvProjectionGain(float incidence, float longAxisCos, float septal, float u) {
  float grazing = 1.0 - smoothstep(0.02, 0.64, incidence);
  float longitudinal = smoothstep(0.6, 0.95, abs(longAxisCos));
  float compact = smoothstep(0.0, 0.32, u) * (1.0 - smoothstep(0.68, 1.0, u));
  float edge = (1.0 - longitudinal) * (1.0 - smoothstep(0.0, 0.17, u));
  return (1.0 - 0.40 * edge) * (1.0 - grazing * (0.14 + longitudinal * (0.26 - 0.40 * septal)) +
    (0.26 + 0.14 * septal) * longitudinal * compact);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvLocalTransmission
float lvLocalTransmission(float incidence, float longAxisCos, float u, float lateral, float fromApex,
                          float patchValue, float relativeThickness) {
  float grazing = 1.0 - smoothstep(0.04, 0.61, incidence);
  float axial = smoothstep(0.65, 0.94, abs(longAxisCos));
  float compact = smoothstep(0.24, 0.33, relativeThickness);
  float spread = 0.18 - (-0.12 + 0.45 * compact) * smoothstep(0.23, 0.46, fromApex);
  float inner = 1.0 - smoothstep(0.04, 0.42, u);
  float endo = inner * (1.0 - smoothstep(0.25, 0.59, patchValue));
  float trab = inner * (1.0 - compact * smoothstep(0.4, 0.6, fromApex));
  return (1.0 + spread * lateral * axial * grazing) * (1.0 - 0.22 * grazing * endo) *
    (1.0 + (0.42 + 2.35 * (1.0 - compact)) * trab * axial * grazing);
}
// src/simulator/renderer/acoustic/acoustics.ts: endocardialFacetGain
float endocardialFacetGain(float grain) {
  return 0.08 + 0.84 * smoothstep(0.5, 0.85, grain);
}
// src/simulator/renderer/acoustic/acoustics.ts: myoSheetGain
float myoSheetGain(float g, float cosine, float wallIb, float scar, float lvDepth) {
  float disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, wallIb);
  float mu2 = min(1.0, cosine * cosine);
  float sheet = (0.16 + 0.23 * mu2) * (1.0 - disorder);
  float fibrosis = clamp(scar, 0.0, 1.0) * (0.22 + 0.94 * mu2);
  float fill = lvDepth < 0.0 ? 1.0 : 0.67 + 0.33 * smoothstep(0.0, 0.17, lvDepth);
  return fill * sqrt(g * g * (1.0 + sheet) + fibrosis);
}
// src/simulator/renderer/acoustic/acoustics.ts: myoBundleGain
float myoBundleGain(float patchValue, float wallIb) {
  float disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, wallIb);
  return (0.89 + 0.32 * clamp(patchValue - 0.5, -0.5, 0.5)) * (1.0 - 0.42 * disorder);
}
// src/simulator/renderer/acoustic/acoustics.ts: myoScarGain
float myoScarGain(float scarDb, float scar, float u) {
  float layer = smoothstep(0.0, 0.3, u) * (1.0 - smoothstep(0.45, 0.9, u));
  return pow(10.0, scarDb * scar * (1.0 + 0.45 * layer) / 20.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: myoPatch
float myoPatch(float laminar, float granular, float u, float wallIb, float scar) {
  float disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, wallIb);
  float trab = 1.0 - smoothstep(0.0, MYO_TRABEC_DEPTH, u);
  float fine = 0.66 * trab + (1.0 - 0.66 * trab) * 0.84 * disorder;
  float organised = sqrt(1.0 - fine * fine);
  float strength = (1.25 - 0.50 * disorder - 0.35 * scar) * (1.0 - 0.18 * smoothstep(0.8, 1.0, u));
  return 0.5 + strength * (organised * laminar + fine * (granular - 0.5));
}
// src/simulator/renderer/acoustic/scatterers.ts: myoLaminarNoise
float myoLaminarNoise(vec3 m, vec3 f0, vec3 s0) {
  vec3 p = m / MYO_CELL_CM + HETERO_OFFSET;
  vec3 d = MYO_TAP_STEP * s0;
  float sum = 0.0;
  for (int i = -2; i <= 2; i++) {
    float weight = i == 0 ? 1.0 : abs(i) == 1 ? MYO_FIBRE_INNER : MYO_FIBRE_OUTER;
    vec3 v = p + (float(i) * MYO_TAP_STEP) * f0;
    float sides = lat(v - d, 2) + lat(v + d, 2);
    sum += weight * (lat(v, 2) - 0.5 + MYO_SHEET_SIDE * (sides - 1.0));
  }
  return MYO_KERNEL_NORM * sum;
}
// src/simulator/renderer/acoustic/acoustics.ts: lvCircumferentialDropout
float lvCircumferentialDropout(float gMyo, float dphi) {
  if (!(gMyo >= 0.0)) return 0.0;
  float a = abs(dphi);
  if (!(a >= 0.0)) return gMyo;
  float c = a < 1.0 ? a : 1.0;
  float d2 = c * c;
  float blend = MYO_CIRC_GRAZE_BLEND * d2 * d2;
  return gMyo + (MYO_CIRC_GRAZE_TARGET - gMyo) * blend;
}
// src/simulator/renderer/acoustic/acoustics.ts: papillaryFibreGain
float papillaryFibreGain(float dz) {
  return MYO_ANISO_FLOOR + (1.0 - MYO_ANISO_FLOOR) * (1.0 - dz * dz);
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralDiffuseModulation
float pleuralDiffuseModulation(float rCm, float entryCm, float modulation, float harm) {
  if (harm <= 0.5 || rCm <= entryCm) return modulation;
  float delay = (rCm - entryCm) / REVERB_DIFFUSE_DECAY_CM;
  return modulation * exp(-delay * smoothstep(0.0, 2.0, delay));
}
// src/simulator/renderer/acoustic/pleuralBoundary.ts: pleuralRayWeight
float pleuralRayWeight(float offset, float halfLines) {
  float u = offset / (max(0.0, halfLines) + 0.5);
  return exp(-4.0 * u * u);
}
// src/simulator/renderer/acoustic/pleuralBoundary.ts: pleuralNormalCos
float pleuralNormalCos(float lateralDelta, float elevationDelta, float span) {
  return span / sqrt(span * span + lateralDelta * lateralDelta + elevationDelta * elevationDelta);
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralMultiple
float pleuralMultiple(float rCm, float entryCm, float pathT, float coherence) {
  if (entryCm <= 0.0 || rCm < 2.0 * entryCm - 4.0 * REVERB_WIDTH_CM) return 0.0;
  float reflection = REVERB_GAIN * sqrt(clamp(coherence, 0.0, 1.0));
  float roundTrip = REVERB_GAIN * REVERB_DECAY * clamp(pathT, 0.0, 1.0);
  if (roundTrip <= 0.0) return 0.0;
  float n = max(2.0, floor(rCm / entryCm));
  float u = (rCm - n * entryCm) / REVERB_WIDTH_CM;
  float v = (rCm - (n + 1.0) * entryCm) / REVERB_WIDTH_CM;
  return reflection * pow(roundTrip, n - 1.0) * (exp(-u * u) + roundTrip * exp(-v * v));
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralApertureEcho
float pleuralApertureEcho(float rCm, float entryCm, float pathT, float coherence, float sinTheta, float screenIm) {
  float oblique = min(1.0, sinTheta * sinTheta);
  float walk = oblique * (1.0 - 0.65 * clamp(coherence, 0.0, 1.0));
  float rough = min(1.0, abs(screenIm));
  float extra = max(0.0, rCm - entryCm);
  float shift = 0.085 * walk * (0.6 + rough) * extra * extra / max(0.1, rCm);
  float spread = 0.25 * entryCm * entryCm * oblique * (1.0 - clamp(coherence, 0.0, 1.0));
  float overlap = exp(-1.8 * walk - 1.2 * rough - spread);
  return pleuralMultiple(rCm + shift, entryCm, pathT * overlap, coherence);
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralSupport
float pleuralSupport(int structure, float grazing) {
  if (structure == S_SUP_MEDIAST) return 0.9;
  return structure == S_CHEST || structure == S_PERI_FAT || structure == S_DIAPH ? grazing : 0.0;
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralRecessPressure
float pleuralRecessPressure(float rCm, float t, float modulation, float fAtten, float coverage, float notchCm) {
  float soft = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * rCm);
  float weak = 1.0 - smoothstep(0.006, 0.016, t);
  float displaced = smoothstep(0.0, 1.0, notchCm);
  float late = (0.0035 + 0.0045 * displaced +
    (0.032 - 0.012 * displaced) * smoothstep(10.5, 14.5, rCm)) * soft * weak;
  float adjacent = (0.0027 - 0.0004 * displaced) * coverage * sqrt(soft);
  return min(max(0.0, t), (late + adjacent) * (0.25 + modulation));
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralHaze
float pleuralHaze(float rCm, float entryCm, float t, float coherence, float modulation, float longAxisCos) {
  float delay = rCm - entryCm;
  float axis = abs(longAxisCos);
  float oblique = smoothstep(0.5, 0.75, axis) * (1.0 - smoothstep(0.87, 0.97, axis));
  float build = smoothstep(0.3 + 0.5 * oblique, 1.6 + 1.4 * oblique, delay) * (1.0 - smoothstep(11.0, 16.0, rCm));
  float rough = (1.0 - coherence) * smoothstep(0.2, 1.25, modulation);
  float weak = 1.0 - smoothstep(0.006, 0.016, t);
  float basal = 0.25 + 0.75 * smoothstep(0.0, 0.4, -longAxisCos);
  return 0.24 * weak * basal * build * rough / (1.0 + 120.0 * max(0.0, t));
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralCoda
float pleuralCoda(float rCm, float entryCm, float early, float modulation, float attenFrequencyMHz) {
  float d = rCm - entryCm;
  if (d <= 0.0) return 0.0;
  float path = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * attenFrequencyMHz * d);
  float late = 0.024 * exp(-d / 6.5) * min(2.5, modulation * modulation * sqrt(path));
  float far = smoothstep(PLEURA_FAR_START_CM, PLEURA_FAR_START_CM + REVERB_DIFFUSE_DECAY_CM, rCm);
  return (1.0 - 0.9 * far) * (path * REVERB_DIFFUSE * exp(-d / REVERB_DIFFUSE_DECAY_CM) * early + late);
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralReverberation
float pleuralReverberation(float rCm, float entryCm, float transmission, float modulation, float coherence, float attenFrequencyMHz) {
  if (rCm <= entryCm) return 0.0;
  return transmission * (pleuralMultiple(rCm, entryCm, transmission, coherence) +
    pleuralCoda(rCm, entryCm, modulation, 0.0, attenFrequencyMHz));
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralIncidenceCos
float pleuralIncidenceCos(float dEntryCm, float arcCm) {
  return arcCm / sqrt(arcCm * arcCm + dEntryCm * dEntryCm);
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralPressure
float pleuralPressure(float coherence) {
  float floorPower = PLEURA_DIFFUSE_FLOOR * PLEURA_DIFFUSE_FLOOR;
  return sqrt(floorPower + (1.0 - floorPower) * clamp(coherence, 0.0, 1.0));
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralCoherence
float pleuralCoherence(float c) {
  return c * c * c * c;
}
// src/simulator/renderer/acoustic/acoustics.ts: mineralAttenNp
float mineralAttenNp(float thicknessCm, float frequencyMHz) {
  float raw = MINERAL_NP_PER_DB * CALCIUM_ATTEN_DB * frequencyMHz * thicknessCm;
  if (raw <= 5.2) return raw;
  float ex = raw - 5.2;
  return 5.2 + (2.0 * ex) / (2.0 + ex);
}
// src/simulator/renderer/acoustic/acoustics.ts: mineralRayWeight
float mineralRayWeight(float offset, float radius) {
  return max(0.0, 1.0 + max(1.0, radius) - abs(offset));
}
// src/simulator/renderer/acoustic/acoustics.ts: calciumAttenDb
float calciumAttenDb(float extraReflect) {
  float share = max(0.0, (extraReflect - CALCIUM_ATTEN_THRESHOLD) / (1.0 - CALCIUM_ATTEN_THRESHOLD));
  return min(1.0, share) * CALCIUM_ATTEN_DB;
}
// src/simulator/renderer/acoustic/acoustics.ts: beamHalfWidthCm
float beamHalfWidthCm(float rCm, float focusCm) {
  float taper = 1.0 - rCm / max(1.0, focusCm);
  return (sqrt(FOCUS_HALF_APERTURE_MM * FOCUS_HALF_APERTURE_MM * taper * taper + FOCUS_WAIST_LATERAL_MM * FOCUS_WAIST_LATERAL_MM) / 10.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: focusingGain
float focusingGain(float rCm, float focusCm) {
  float wl = beamHalfWidthCm(rCm, focusCm) * 10.0;
  float taper = 1.0 - rCm / ELEVATION_FOCUS_CM;
  float we = sqrt(FOCUS_HALF_ELEVATION_MM * FOCUS_HALF_ELEVATION_MM * taper * taper + FOCUS_WAIST_ELEVATION_MM * FOCUS_WAIST_ELEVATION_MM);
  return sqrt((FOCUS_WAIST_LATERAL_MM / wl) * (FOCUS_WAIST_ELEVATION_MM / we));
}
// src/simulator/renderer/acoustic/acoustics.ts: harmonicStep
vec2 harmonicStep(float h1, float h2, float a1, float a2, float source) {
  float t1 = exp(-a1);
  if (a2 == 2.0 * a1) return vec2(h1 * t1, (h2 + source * h1 * h1) * t1 * t1);
  float x = abs(a2 - 2.0 * a1);
  float phi = x < 0.01 ? 1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)) : (1.0 - exp(-x)) / x;
  float generated = source * h1 * h1 * exp(-min(2.0 * a1, a2)) * phi;
  return vec2(h1 * t1, h2 * exp(-a2) + generated);
}
// src/simulator/renderer/acoustic/acoustics.ts: harmonicSource
float harmonicSource(float pathCm, float focusCm, float frequencyMHz) {
  float aperture = FOCUS_HALF_APERTURE_MM / FOCUS_WAIST_LATERAL_MM;
  float zR = max(1.0, focusCm) / aperture;
  float interaction = zR * (atan(max(0.0, pathCm) / zR - aperture) + atan(aperture));
  return THI_COUPLING_PER_CM_MHZ * frequencyMHz * interaction;
}
// src/simulator/renderer/acoustic/acoustics.ts: harmonicEchoGain
float harmonicEchoGain(float pencil, float pathCm, float focusCm, float frequencyMHz) {
  float a1 = -log(max(TRANSMISSION_FLOOR, pencil)) / (2.0 * HARMONIC_ATTEN_FACTOR);
  vec2 h = harmonicStep(1.0, 0.0, a1, 2.0 * a1, harmonicSource(pathCm, focusCm, frequencyMHz));
  float leakage = THI_RX_LEAKAGE * h.x;
  return THI_RX_SENSITIVITY * h.y / sqrt(h.y * h.y + leakage * leakage + THI_RX_FLOOR * THI_RX_FLOOR);
}
// src/simulator/renderer/acoustic/acoustics.ts: steeringGain
float steeringGain(float sinTheta, float kTx, float kRx) {
  float c = sqrt(max(0.0, 1.0 - sinTheta * sinTheta));
  float ob = 0.5 + 0.5 * c;
  float ut = kTx * sinTheta;
  float ur = kRx * sinTheta;
  float et = max(0.0, abs(ut) < 1e-6 ? 1.0 : sin(ut) / ut);
  float er = max(0.0, abs(ur) < 1e-6 ? 1.0 : sin(ur) / ur);
  return max(0.0, ob * ob * et * er);
}
// src/simulator/renderer/acoustic/acoustics.ts: chestWallSource
float chestWallSource(int structure, float specular) {
  return structure == S_CHEST || structure == S_RIB || structure == S_STERNUM ? specular : 0.0;
}
// src/simulator/renderer/acoustic/acoustics.ts: chestWallPathSurvival
float chestWallPathSurvival(float rCm, float harm) {
  float path = max(0.0, rCm / CLUTTER_PATH_THI_CM);
  float excess = max(0.0, path - 2.0);
  return harm > 0.5 ? exp(-path - excess * excess) : 1.0;
}
// src/simulator/renderer/acoustic/acoustics.ts: delayedWallSurvival
float delayedWallSurvival(float rCm, float harm, float fraction) {
  float fixedPath = chestWallPathSurvival(rCm, harm);
  if (harm <= 0.5 || fraction <= 0.0) return fixedPath;
  float path = rCm / 7.0;
  float wall = CLUTTER_BOUNCE_RATIO * fraction * exp(-path * path);
  return sqrt(fixedPath * fixedPath + wall * wall);
}
// src/simulator/renderer/acoustic/acoustics.ts: chestWallMultiples
float chestWallMultiples(float rCm, float harm, float second, float third) {
  if (rCm <= 0.0 || rCm >= CLUTTER_MAX_CM) return 0.0;
  float gain = harm > 0.5 ? CLUTTER_ARC_THI_GAIN : CLUTTER_ARC_FUND_GAIN;
  float fade = smoothstep(0.0, CLUTTER_DECAY_CM, CLUTTER_MAX_CM - rCm);
  return gain * fade * exp(-rCm / CLUTTER_ARC_DECAY_CM) *
    (second / 2.0 + CLUTTER_BOUNCE_RATIO * third / 3.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: chestWallDiffuseHaze
float chestWallDiffuseHaze(float rCm, float chestWallCm, float harm) {
  float wall = max(0.1, chestWallCm);
  float delay = max(0.0, rCm - wall);
  float loss = harm > 0.5 ? CLUTTER_HAZE_THI_LOSS : 0.36;
  float envelope = 1.0 - loss * delay / (wall + delay);
  if (harm <= 0.5) return CLUTTER_HAZE * envelope;
  float knee = 0.05;
  float excess = max(0.0, envelope - (CLUTTER_HAZE_THI_CAP - knee));
  return CLUTTER_HAZE * (envelope - excess * excess / (knee + excess));
}

// src/simulator/renderer/acoustic/acoustics.ts: chestWallNearEnvelope
float chestWallNearEnvelope(float rCm, float chestWallCm, float harm) {
  if (rCm <= 0.0 || rCm >= CLUTTER_MAX_CM) {
    return 0.0;
  }
  float period = max(0.72, min(1.45, 0.42 * chestWallCm));
  float cyc = rCm / period;
  float u = abs(cyc - floor(cyc + 0.5));
  float ramp = max(0.0, min(1.0, (rCm - 0.35 * period) / (0.4 * period)));
  float sRamp = ramp * ramp * (3.0 - 2.0 * ramp);
  float fade = max(0.0, min(1.0, (CLUTTER_MAX_CM - rCm) / 0.8));
  float uw = u / CLUTTER_ARC_WIDTH;
  float arc = sRamp * fade * exp(-(uw * uw));
  bool isHarm = harm > 0.5;
  float baseScale = isHarm ? CLUTTER_THI_NEAR_SCALE : CLUTTER_FUND_NEAR_SCALE;
  float arcGain = isHarm ? CLUTTER_ARC_THI_GAIN : CLUTTER_ARC_FUND_GAIN;
  return exp(-rCm / CLUTTER_DECAY_CM) * baseScale + exp(-rCm / CLUTTER_ARC_DECAY_CM) * arcGain * arc;
}
// src/simulator/renderer/acoustic/acoustics.ts: softMitralAnnulusShare
float softMitralAnnulusShare(float calcification) {
  return 1.0 - clamp(calcification / MITRAL_SOFT_ANNULUS_CALC_THRESHOLD, 0.0, 1.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: mitralInsertionShare
float mitralInsertionShare(float distanceCm) {
  float basal = 1.0 - smoothstep(0.0, 1.0, distanceCm);
  return basal * smoothstep(-MITRAL_ANNULUS_RADIUS_CM, MITRAL_ANNULUS_RADIUS_CM, distanceCm);
}
// src/simulator/renderer/acoustic/acoustics.ts: mitralAnnulusBackscatter
float mitralAnnulusBackscatter(float sdf, float muscle, float fibrous) {
  float core = clamp(-sdf / MITRAL_ANNULUS_RADIUS_CM, 0.0, 1.0);
  return muscle + core * (fibrous - muscle);
}
// src/simulator/renderer/acoustic/acoustics.ts: membraneWeight
float membraneWeight(float normalDotPlane, float sliceHalfWidthCm) {
  float along = abs(normalDotPlane);
  return MEMBRANE_CM / (MEMBRANE_CM + 2.0 * sliceHalfWidthCm * along);
}

// src/simulator/renderer/acoustic/acoustics.ts: sheetCdf
float sheetCdf(float x) {
  if (x == 0.0) return 0.5;
  float t = 1.0 / (1.0 + 0.2316419 * abs(x));
  float series = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  float tail = 0.3989422804014327 * exp(-0.5 * x * x) * series;
  return x < 0.0 ? tail : 1.0 - tail;
}
// src/simulator/renderer/acoustic/acoustics.ts: membraneOccupancy
float membraneOccupancy(float d, float h, float sigmaN) {
  if (h <= 0.0) return 0.0;
  float inv = 1.0 / max(1e-6, sigmaN);
  float offset = abs(d);
  return max(0.0, min(1.0, sheetCdf((0.5 * h - offset) * inv) - sheetCdf((-0.5 * h - offset) * inv)));
}
// src/simulator/renderer/acoustic/acoustics.ts: membraneSigma
float membraneSigma(float ne, float nb, float dr, float dl, float elevSigma) {
  float lateral2 = max(0.0, 1.0 - nb * nb - ne * ne);
  float subcell = (nb * nb * dr * dr + lateral2 * dl * dl) / 12.0;
  return sqrt(subcell + ne * ne * elevSigma * elevSigma);
}
// src/simulator/renderer/acoustic/acoustics.ts: membraneFaceGain
float membraneFaceGain(float deltaR, float k) {
  float phase = 2.0 * k * deltaR;
  // 1 − a cos φ = (1 − a) + 2a sin²(φ/2). Evaluating the difference
  // directly loses the near-null return in float32. Range-reduce the
  // half phase modulo π and use the same odd series on both backends.
  if (abs(phase) >= 36.0) return 1.0;
  float pi = 3.141592653589793;
  float x = 0.5 * phase - pi * floor(0.5 + 0.5 * phase / pi);
  float z = x * x;
  float sine = x * (1.0 + z * (-1.0 / 6.0 + z * (1.0 / 120.0 + z * (-1.0 / 5040.0 +
    z * (1.0 / 362880.0 + z * (-1.0 / 39916800.0 + z / 6227020800.0))))));
  float u = phase * phase / 32.0;
  float a = exp(-u);
  float loss = u < 0.01 ? u * (1.0 - u * (0.5 - u * (1.0 / 6.0 - u / 24.0))) : 1.0 - a;
  return sqrt(max(0.0, loss + 2.0 * a * sine * sine));
}
// src/simulator/renderer/acoustic/acoustics.ts: cordOccupancy
float cordOccupancy(float sdf, float diameter, float ne, float elevSigma) {
  float radius = 0.5 * diameter;
  float offset = max(0.0, radius + sdf);
  float section = 2.0 * sqrt(max(0.0, radius * radius - offset * offset));
  float excursion = elevSigma * ne;
  float projected = sqrt(max(0.0, 1.0 - ne * ne) * diameter * diameter /
    max(1e-12, diameter * diameter + excursion * excursion));
  return projected * membraneOccupancy(0.0, section, elevSigma);
}
// src/simulator/renderer/acoustic/acoustics.ts: cordAngularGain
float cordAngularGain(float nb, float diameter, float k) {
  float along = min(1.0, abs(nb));
  float phase = min(1.5707963267948966, 0.5 * abs(k * diameter)) * along;
  return (1.0 - along * along) * exp(-2.0 * phase * phase);
}
// src/simulator/anatomy/chordae.ts: chordExtraReflect
float chordExtraReflect(int segment, float mitralBoost) {
  return segment >= ${TRICUSPID_CHORD_START} && segment < ${REGISTERED_SEGMENTS} ? 0.0 : mitralBoost;
}
// src/simulator/renderer/acoustic/acoustics.ts: cordScatterPower
float cordScatterPower(float power, int segment, float mitralBoost) {
  float gain = 1.0 + chordExtraReflect(segment, mitralBoost);
  return power * gain * gain;
}
// src/simulator/renderer/acoustic/acoustics.ts: cordBeamPower
float cordBeamPower(float px, float py, float pz, float dx, float dy, float dz,
                    float diameter, float dr, float dl, float lens, float k, float contraction) {
  float span = dx * dx + dy * dy;
  if (span < 1e-10 || diameter <= 0.0) return 0.0;
  float t = min(1.0, max(0.0, (px * dx + py * dy) / span));
  float rx = px - t * dx, ry = py - t * dy;
  float gap = sqrt(rx * rx + ry * ry);
  float pitch = sqrt((dx * dx * dl * dl + dy * dy * dr * dr) / span);
  float width = 0.886226925452758 * diameter;
  float overlap = min(min(width, pitch), 0.5 * (width + pitch) - gap);
  if (overlap <= 0.0) return 0.0;
  float fill = (overlap / pitch) * membraneOccupancy(pz - t * dz, width, lens);
  float inv = 1.0 / sqrt(span + dz * dz);
  float broadside = cordAngularGain(dx * inv, diameter, k);
  float slope = dz * inv * lens / diameter;
  float tension = smoothstep(0.0, 0.8, contraction);
  float grazing = (0.31 + 0.16 * tension) * (1.0 - 0.75 * smoothstep(0.65, 0.90, t));
  float directional = (0.31 + 0.23 * tension) * sqrt(fill);
  float gain = (grazing + (directional - grazing) * broadside) * exp(-21.0 * slope * slope * slope * slope);
  return fill * gain * gain;
}
// src/simulator/renderer/acoustic/acoustics.ts: coaptationWeight
float coaptationWeight(float thickness, float elevation, float normalElevation, float normalBeam, float axialPitch, float lateralPitch) {
  float lateral = sqrt(max(0.0, 1.0 - normalElevation * normalElevation - normalBeam * normalBeam));
  float projected = elevation * abs(normalElevation) + axialPitch * abs(normalBeam) + lateralPitch * lateral;
  return thickness / (thickness + projected);
}
// src/simulator/renderer/acoustic/acoustics.ts: cordWeight
float cordWeight(float axisDotPlane, float sliceHalfWidthCm) {
  float inPlane = sqrt(max(0.0, 1.0 - axisDotPlane * axisDotPlane));
  float effPlane = max(inPlane, 0.85);
  return CORD_CM / (CORD_CM + 2.0 * sliceHalfWidthCm * effPlane);
}
// src/simulator/renderer/acoustic/acoustics.ts: cordAlignment
float cordAlignment(float axisDotBeam) {
  return sqrt(max(0.0, 1.0 - axisDotBeam * axisDotBeam));
}
// src/simulator/anatomy/lvWall.ts: lvCrest
float lvCrest(float angle, float axial, float invWidth) {
  float d = angle - 2.0 * PI * floor(angle / (2.0 * PI) + 0.5);
  float x = d * invWidth;
  float v = max(0.0, 1.0 - axial * axial);
  float core = max(0.0, 1.0 - x * x);
  float skirt = max(0.0, 1.0 - 0.16 * x * x);
  return v * v * (core * core - 0.4 * skirt * skirt);
}
// src/simulator/anatomy/lvShape.ts: apicalBundleWeight
float apicalBundleWeight(float az) {
  return smoothstep(-0.99, -0.93, cos(az));
}
// src/simulator/anatomy/lvWall.ts: lvTrabecularRelief
float lvTrabecularRelief(
  float az, float mz, float levelFrac, float coarseCentered
) {
  if (levelFrac <= 0.45 || levelFrac >= 0.98) return 0.0;
  float apical = smoothstep(2.0 / 3.0, 0.76, levelFrac) * apicalBundleWeight(az);
  float w = smoothstep(0.54, 0.70, levelFrac) * (1.0 - smoothstep(0.895, 0.98, levelFrac));
  float ridges =
    0.23 * lvCrest(az + 0.09 - 0.14 * (mz + 3.4), (mz + 2.94) / 1.69, 3.2) +
    0.19 * lvCrest(az + 2.75 + 0.23 * (mz + 3.4), (mz + 3.19) / 1.37, 4.6) +
    0.36 * lvCrest(az - 0.11 + 0.25 * (mz + 1.2), (mz + 1.24) / 1.34, 3.3) +
    0.27 * lvCrest(az + 1.14 - 0.12 * (mz + 1.6), (mz + 1.63) / 1.57, 4.1) +
    0.22 * lvCrest(az - 1.20 - 0.29 * (mz + 1.9), (mz + 1.91) / 1.58, 3.65) -
    0.36 * lvCrest(az + 2.17 - 0.055 * (mz + 1.9), (mz + 1.9) / 1.3, 3.4) +
    0.13 * lvCrest(az - 2.52 + 0.18 * (mz + 1.7), (mz + 1.73) / 1.88, 3.15);
  float forks =
    0.25 * lvCrest(az - 0.30 - 0.30 * (mz + 3.4), (mz + 2.79) / 1.44, 5.1) +
    0.24 * lvCrest(az + 1.76 - 0.24 * (mz + 3.3), (mz + 2.85) / 1.28, 4.9) +
    0.29 * lvCrest(az + 1.76 + 0.31 * (mz + 3.3), (mz + 2.68) / 1.4, 5.3) +
    0.23 * lvCrest(az + 0.20 + 0.55 * (mz + 1.4), (mz + 1.49) / 1.08, 5.8) +
    0.27 * lvCrest(az - 1.07 - 0.51 * (mz + 1.0), (mz + 1.10) / 1.02, 4.8) +
    0.24 * lvCrest(az - 3.07 - 0.43 * (mz + 1.8), (mz + 1.82) / 1.26, 5.2);
  float h = (levelFrac - 0.68) * 8.0;
  float bridges =
    0.22 * lvCrest(az + 0.10 + 0.36 * (h + 0.72), (h + 0.72) / 1.33, 3.9) +
    0.14 * lvCrest(az - 1.16 - 0.44 * (h + 0.45), (h + 0.45) / 1.26, 3.5) +
    0.30 * lvCrest(az + 2.12 - 0.34 * (h + 0.85), (h + 0.85) / 1.02, 3.9) +
    0.27 * lvCrest(az - 3.19 - 0.32 * (h + 0.28), (h + 0.28) / 1.18, 3.3) +
    0.31 * lvCrest(az + 1.08 + 0.41 * (h + 0.08), (h + 0.08) / 1.15, 3.9) +
    0.18 * lvCrest(az - 2.10 + 0.47 * (h - 0.23), (h - 0.23) / 1.20, 4.2);
  float braid = smoothstep(0.465, 0.57, levelFrac) * bridges;
  float distal =
    0.41 * lvCrest(az - 3.18 + 0.43 * (h - 0.76), (h - 0.85) / 1.13, 3.8) +
    0.31 * lvCrest(az + 2.18 - 0.12 * (h - 1.16), (h - 1.22) / 1.22, 2.85) +
    0.34 * lvCrest(az - 1.03 + 0.28 * h, (h - 0.15) / 1.02, 3.7) +
    0.36 * lvCrest(az + 0.05 - 0.30 * (h + 0.10), (h - 0.12) / 1.24, 4.0);
  return 1.14 * braid + w * (smoothstep(0.65, 0.74, levelFrac) * distal + (1.0 + 0.27 * apical) * ridges + 1.12 * apical * forks + 0.145 * coarseCentered);
}
// src/simulator/anatomy/lvWall.ts: papillaryShoulder
float papillaryShoulder(float level, float depth, float tangent) {
  float axial = smoothstep(0.36, 0.55, level) * (1.0 - smoothstep(0.59, 0.72, level));
  float mural = 1.0 - smoothstep(0.02, 0.53, depth);
  return axial * mural * (0.15 + 0.06 * max(-1.0, min(1.0, 2.0 * tangent)));
}
// src/simulator/anatomy/lvWall.ts: lvReferenceTrabecularRelief
float lvReferenceTrabecularRelief(float az, float mz, float levelFrac, float coarseCentered) {
  float u = clamp((levelFrac - 0.45) / 0.36, 0.0, 1.0);
  if (u <= 0.0) return 0.0;
  float w = u * u * (3.0 - 2.0 * u);
  float freeShare = 1.0 - min(1.0, abs(az) * 0.3183098861837907);
  float freeWeight = 0.72 + 0.46 * (freeShare + 0.48 * w * (1.0 - freeShare));
  float a = az * 0.15915494309189535;
  float t1 = 6.0 * a + mz * 0.22 - 0.25;
  float u1 = abs(t1 - floor(t1 + 0.5)) * 2.0;
  float t2 = 10.0 * a - mz * 0.28 + 0.14;
  float u2 = abs(t2 - floor(t2 + 0.5)) * 2.0;
  float t3 = 14.0 * a + mz * 0.19 - 0.33;
  float u3 = abs(t3 - floor(t3 + 0.5)) * 2.0;
  float ridge = 0.128 * (1.0 - 2.0 * u1 * u1 * (3.0 - 2.0 * u1))
    + 0.074 * w * (1.0 - 2.0 * u2 * u2 * (3.0 - 2.0 * u2))
    + 0.044 * w * (1.0 - 2.0 * u3 * u3 * (3.0 - 2.0 * u3));
  float capT = clamp((levelFrac - 0.88) / 0.12, 0.0, 1.0);
  float capKeep = 1.0 - 0.55 * capT * capT * (3.0 - 2.0 * capT);
  return w * capKeep * freeWeight * (0.26 * coarseCentered + ridge);
}
// src/simulator/anatomy/lvWall.ts: papillaryFluting
float papillaryFluting(float mx, float my, float mz) {
  float tSide = clamp((-0.35 - my) / 0.7, 0.0, 1.0);
  float sideBias = tSide * tSide * (3.0 - 2.0 * tSide);
  float az = mx * mx + my * my > 1e-12 ? atan(my, mx) : 0.0;
  float a = az * 0.15915494309189535;
  float t1 = (10.0 + 4.0 * sideBias) * a + mz * 0.22 - 0.15 + 0.32 * sideBias;
  float u1 = abs(t1 - floor(t1 + 0.5)) * 2.0;
  float primary = 1.0 - 2.0 * u1 * u1 * (3.0 - 2.0 * u1);
  float t2 = (18.0 + 6.0 * sideBias) * a - mz * 0.26 + 0.24 * sideBias;
  float u2 = abs(t2 - floor(t2 + 0.5)) * 2.0;
  float bifid = 1.0 - 2.0 * u2 * u2 * (3.0 - 2.0 * u2);
  return (0.036 + 0.01 * sideBias) * primary + (0.016 + 0.008 * sideBias) * bifid - 0.024;
}
// src/simulator/anatomy/rv.ts: rvHelixDeg
float rvHelixDeg(float u) {
  return -12.0 + 56.0 * (1.0 - u) * (1.0 - u);
}
// src/simulator/anatomy/rv.ts: rvStrand
float rvStrand(float k, float d, float f) {
  float seed = k * (k + 4.0) + 7.0;
  float a = seed * 0.037;
  float b = seed * 0.083;
  float c = seed * 0.053;
  float u = a - floor(a) - 0.5;
  float v = b - floor(b) - 0.5;
  float w = c - floor(c) - 0.5;
  float axial = (f - 0.71 - 0.29 * v) / (0.31 + 0.10 * w);
  float lateral = (d - 0.28 * u - 0.14 * w * axial) / (0.71 + 0.13 * v);
  float core = max(0.0, 1.0 - lateral * lateral);
  float tip = max(0.0, 1.0 - axial * axial);
  return (1.0 + 0.28 * u) * core * core * tip * tip;
}
// src/simulator/anatomy/rv.ts: rvStrandPair
float rvStrandPair(float az, float f, float pitch, float count) {
  float n = max(1.0, count);
  float angle = az * 0.15915494309189535 * n + pitch * (f - 0.6);
  float i = floor(angle);
  float k = i - n * floor(i / n);
  float d = angle - i;
  return rvStrand(k, d, f) + rvStrand(k + 1.0 == n ? 0.0 : k + 1.0, d - 1.0, f);
}
// src/simulator/anatomy/rv.ts: rvBundle
float rvBundle(float phase) {
  float u = 2.75 * (phase - floor(phase + 0.5));
  float h = max(0.0, 1.0 - u * u);
  return h * h;
}
// src/simulator/anatomy/rv.ts: rvTrabecularDepth
float rvTrabecularDepth(float mz, float lengthCm, float az) {
  float f = mz / max(1.0, lengthCm);
  if (f <= 0.36) return 0.0;
  float x = min(1.0, (f - 0.36) / 0.34);
  float w = x * x * (3.0 - 2.0 * x);
  float a = rvStrandPair(az - 0.196, f, 4.85, 15.0);
  float b = rvStrandPair(az - 0.13, f, -6.65, 21.0);
  float fan = rvStrandPair(az + 0.91, f, -2.8, 11.0);
  float apical = smoothstep(0.57, 0.69, f) * apicalBundleWeight(az);
  float base = 0.014 + 0.26 * a + 0.196 * b + apical * (0.12 * a * b + 0.10 * fan - 0.08 * a - 0.06 * b);
  float angle = az * 0.15915494309189535;
  float transverse = rvBundle(9.0 * angle + 11.8 * (f - 0.64) + 0.18 * a + 0.45);
  float oblique = rvBundle(14.0 * angle - 8.3 * (f - 0.62) - 0.13 * b + 0.27);
  float mesh = (0.335 + 0.08 * b) * transverse + (0.18 + 0.08 * fan) * oblique;
  return w * (base + smoothstep(0.49, 0.67, f) * (0.89 - 0.77 * apicalBundleWeight(az)) * (mesh - 0.78 * base));
}
// src/simulator/anatomy/rv.ts: rvTrabecularInset
float rvTrabecularInset(float mz, float lengthCm, float az, float width, float e) {
  if (width <= 0.0) return 0.0;
  float apCalm = 1.0 - 0.55 * smoothstep(0.70, 0.90, mz / max(1.0, lengthCm));
  float depth = rvTrabecularDepth(mz, lengthCm, az) * (1.0 + e * apCalm * (0.24 + 0.84 * e * e));
  float maxShare = 0.68 - 0.22 * (1.0 - apCalm) * smoothstep(0.25, 0.75, e);
  return smin(depth, maxShare * width, 0.08 * width);
}
// src/simulator/anatomy/rv.ts: rvSeptomarginalInset
float rvSeptomarginalInset(float f, float az, float width) {
  if (width <= 0.0) return 0.0;
  float u = ((az < 0.0 ? az + PI : az - PI) - 0.04 + 0.15 * (f - 0.60)) / 0.12;
  float v = (f - 0.56) / 0.32;
  float cu = max(0.0, 1.0 - u * u), cv = max(0.0, 1.0 - v * v);
  return smin(0.19 * cu * cu * cv * cv, 0.20 * width, 0.02 * width);
}
// src/simulator/anatomy/mitralJunction.ts: mitralCurtainReach
float mitralCurtainReach(float a, float mid, float b, float w) {
  float left = w < 0.5 ? a : mid, right = w < 0.5 ? mid : b;
  float u = w < 0.5 ? 2.0 * w : 2.0 * w - 1.0;
  float v = left > right ? u : 1.0 - u;
  float v3 = v * v * v;
  return max(left, right) - abs(right - left) * v3 * v3;
}
// src/simulator/anatomy/rv.ts: rvReferenceTrabecularDepth
float rvReferenceTrabecularDepth(float z, float lengthCm, float az) {
  float L = max(1.0, lengthCm);
  float w = clamp((z - 0.36 * L) / (0.34 * L), 0.0, 1.0);
  float a = az * 0.15915494309189535;
  float t1 = 5.0 * a + z * 0.24 - 0.25;
  float u1 = abs(t1 - floor(t1 + 0.5)) * 2.0;
  float t2 = 8.0 * a - z * 0.29 + 0.15;
  float u2 = abs(t2 - floor(t2 + 0.5)) * 2.0;
  float t3 = 13.0 * a + z * 0.19 - 0.35;
  float u3 = abs(t3 - floor(t3 + 0.5)) * 2.0;
  float c1 = 1.0 - 2.0 * u1 * u1 * (3.0 - 2.0 * u1);
  float m2 = 1.0 - u2 * u2 * (3.0 - 2.0 * u2);
  float m3 = 1.0 - u3 * u3 * (3.0 - 2.0 * u3);
  return w * (0.28 * max(0.0, c1) + 0.18 * w * m2 + 0.08 * w * m3);
}
// src/simulator/anatomy/mitralValve.ts: mitralCalciumPatch
float mitralCalciumPatch(float frac, float q, float leaflet) {
  float f = clamp(frac, 0.0, 1.0);
  float qc = clamp(q, -1.0, 1.0);
  float aq = abs(qc);
  float isPost = leaflet > 0.5 ? 1.0 : 0.0;
  float commSpan = (aq - 0.80) / 0.15;
  float commQ = max(0.0, 1.0 - commSpan * commSpan);
  float commFrac = 0.7 + 0.3 * clamp((f - 0.06) / 0.45, 0.0, 1.0);
  float commAsym = 0.82 + 0.18 * sin(1.9 * qc + 0.7 * isPost);
  float commissure = commQ * commQ * commFrac * commAsym;
  float ph = isPost * 1.85;
  float tipEnv = clamp((f - 0.72) / 0.24, 0.0, 1.0);
  float tipSmooth = tipEnv * tipEnv * (3.0 - 2.0 * tipEnv);
  float tipWave1 = 0.5 + 0.5 * cos(4.6 * qc + 0.35 + ph + 0.45 * sin(5.2 * f));
  float tipWave2 = 0.5 + 0.5 * cos(7.2 * qc - 1.1 - 0.8 * ph + 3.8 * f);
  float w1 = tipWave1 * tipWave1;
  float w2 = tipWave2 * tipWave2;
  float tipNodule = tipSmooth * (0.14 + 0.86 * max(w1 * w1, 0.85 * w2 * w2));
  float midF = (f - (0.34 + 0.1 * isPost)) / 0.22;
  float midEnv = max(0.0, 1.0 - midF * midF);
  float n1q = (qc - (-0.32 + 0.68 * isPost)) / (isPost > 0.5 ? 0.20 : 0.28);
  float n1f = (f - (0.38 + 0.08 * isPost)) / 0.16;
  float n1 = max(0.0, 1.0 - n1q * n1q - n1f * n1f);
  float n2q = (qc - (0.28 - 0.14 * isPost)) / 0.18;
  float n2f = (f - (0.26 + 0.18 * isPost)) / 0.15;
  float n2 = max(0.0, 1.0 - n2q * n2q - n2f * n2f);
  float midPlaque = 0.9 * max(n1 * n1, 0.82 * n2 * n2) * (0.65 + 0.35 * midEnv);
  return min(1.0, max(commissure, max(tipNodule, midPlaque)));
}
// src/simulator/anatomy/mitralValve.ts: mitralLeafletCalcium
float mitralLeafletCalcium(float amount, float fraction, float leaflet, float basal, float q) {
  if (basal <= 0.5) return amount * (0.17 + 0.83 * mitralCalciumPatch(fraction, q, leaflet));
  float fade = clamp((fraction - 0.10) / 0.67, 0.0, 1.0);
  float basalWeight = 1.0 - fade * fade * (3.0 - 2.0 * fade);
  float posteriorWeight = 0.55 + 0.45 * leaflet;
  return amount * posteriorWeight * (0.12 + 0.88 * basalWeight);
}
// src/simulator/anatomy/mitralValve.ts: mitralFanWeight
float mitralFanWeight(float q, float frac, float tension, float freedom) {
  float load = clamp(tension, 0.0, 1.0);
  float seam = smoothstep(0.90 + 0.04 * freedom, 1.0, abs(q));
  float belly = smoothstep(0.18, 0.52, frac) * (1.0 - smoothstep(0.76, 1.0, frac));
  return 1.0 - seam * (1.0 - load) - 0.32 * load * belly * (1.0 - smoothstep(0.43, 0.74, abs(q)));
}
// src/simulator/anatomy/mitralValve.ts: mitralHalfThickness
float mitralHalfThickness(float thickness, float frac, float w) {
  float f = clamp(frac, 0.0, 1.0);
  float h = max(0.0, 1.0 - f / 0.16);
  float u = clamp((f - 0.58) / 0.42, 0.0, 1.0);
  float profile = 0.52 + 0.2 * h * h + 0.58 * u * u * (3.1 - 2.1 * u);
  return (thickness * profile * 0.5 + 0.032) * (0.4 + 0.6 * w);
}
// src/simulator/anatomy/mitralValve.ts: mitralTipFeatherScale
float mitralTipFeatherScale(float thickness, float frac) {
  float f = clamp(frac, 0.0, 1.0);
  float thickNorm = clamp((thickness - 0.14) / 0.08, 0.0, 1.0);
  float e = clamp((f - 0.90) / 0.10, 0.0, 1.0);
  return 1.0 - 0.27 * (1.0 - thickNorm) * e * e * (3.0 - 2.0 * e);
}
// src/simulator/anatomy/mitralValve.ts: mitralCommissuralFusionCm
float mitralCommissuralFusionCm(float thickness, float q, float open) {
  if (thickness < 0.2 || open <= 0.1) return 0.0;
  float aq = abs(q);
  float s = (aq - 0.81) / 0.21;
  float lobe = max(0.0, 1.0 - s * s);
  float tOpen = min(1.0, (open - 0.1) / 0.3);
  float tThick = min(1.0, (thickness - 0.2) / 0.04);
  return (0.084 + 0.026 * q) * tThick * tOpen * lobe * lobe;
}
// src/simulator/anatomy/aorticValve.ts: cuspHalfThickness
float cuspHalfThickness(float thickness, float frac, float w, float aq, bool registration) {
  float f = clamp(frac, 0.0, 1.0);
  float a = abs(aq);
  float uTip = clamp((f - 0.7) / 0.3, 0.0, 1.0);
  float uCen = max(0.0, 1.0 - (a / 0.34) * (a / 0.34));
  float arantius = 0.022 * uTip * uTip * (3.0 - 2.0 * uTip) * uCen * uCen;
  float stiff = aorticStiffness(thickness);
  float commFloor = 0.4 + 0.4 * stiff;
  float base = min(1.0, f / 0.15);
  float reduction = 0.008 - 0.004 * base * base * (3.0 - 2.0 * base);
  float support = registration ? 0.011 : 0.011 - reduction * (1.0 - stiff) * (1.0 - uTip);
  return (thickness * (0.64 + 0.28 * f) * 0.5 + support + arantius) * (commFloor + (1.0 - commFloor) * w);
}
// src/simulator/renderer/acoustic/acoustics.ts: interfaceEcho
float interfaceEcho(float absSdf, float nd, float dr) {
  float c = clamp(nd, 0.0, 1.0);
  float w = max(c, SPECULAR_WINDOW_MIN) * max(1e-6, dr);
  float tent = absSdf >= 0.0 ? max(0.0, 1.0 - absSdf / w) * SPECULAR_TENT_NORM : 0.0;
  float c2 = c * c;
  return tent * ((1.0 - SPECULAR_SKIRT_SHARE) * c2 * c2 + SPECULAR_SKIRT_SHARE * c * sqrt(c));
}
// src/simulator/renderer/acoustic/acoustics.ts: laminarDiffuseGain
float laminarDiffuseGain(float incidence, float residual, float aligned) {
  float sheet = aligned * clamp(incidence, 0.0, 1.0);
  return sqrt(residual * residual + sheet * sheet);
}
// src/simulator/renderer/acoustic/acoustics.ts: fossaEchoGain
float fossaEchoGain(float dy, float dz, float incidence) {
  float y = dy / 0.6, z = dz / 0.7;
  float membrane = 1.0 - smoothstep(IAS_FOSSA_EDGE_FROM, IAS_FOSSA_EDGE_TO, sqrt(y * y + z * z));
  return 1.0 - 0.768 * membrane * (1.0 - smoothstep(0.04, 0.15, incidence));
}
// src/simulator/renderer/acoustic/acoustics.ts: pericardialProjectionGain
float pericardialProjectionGain(float incidence) {
  return 0.62 + 0.38 * smoothstep(0.15, 0.94, incidence);
}
// src/simulator/renderer/acoustic/acoustics.ts: venousSleeveGain
float venousSleeveGain(float mz) {
  return 1.0 - 0.82 * smoothstep(2.65, 4.2, -mz);
}
// src/simulator/renderer/acoustic/acoustics.ts: atrialDiffuseGain
float atrialDiffuseGain(int structure, float incidence) {
  float mu2 = clamp(incidence, 0.0, 1.0);
  if (structure == S_IAS) {
    float projected = mu2 / (IAS_LOBE_WIDTH + (1.0 - IAS_LOBE_WIDTH) * mu2);
    return laminarDiffuseGain(projected, IAS_DIFFUSE_FLOOR, IAS_LAMINAR_GAIN);
  }
  float floor2 = ATRIAL_DIFFUSE_FLOOR * ATRIAL_DIFFUSE_FLOOR;
  float gain = structure == S_LAA ? 1.0 : structure == S_RA_WALL ? RA_DIFFUSE_RMS : LA_DIFFUSE_RMS;
  return gain * sqrt(floor2 + (1.0 - floor2) * mu2);
}
// src/simulator/renderer/acoustic/acoustics.ts: wallRoughnessCm
float wallRoughnessCm(int tissue, int structure) {
  if (tissue == T_PERI || structure == S_DIAPH) return PERI_RMS_CM;
  if (tissue == T_VESSEL && structure == S_DESC_AO) return ATRIAL_RMS_CM;
  if (tissue != T_MYO) return 0.0;
  if (structure == S_IAS) return IAS_RMS_CM;
  if (structure == S_RA_WALL || structure == S_LA_WALL) return ATRIAL_RMS_CM;
  return 0.0;
}
// src/simulator/renderer/acoustic/acoustics.ts: wallInterfaceEcho
float wallInterfaceEcho(float absSdf, float nd, float dr, float kh) {
  if (!(kh > 0.0)) return interfaceEcho(absSdf, nd, dr);
  float mu = min(1.0, abs(nd));
  float width = max(mu, SPECULAR_WINDOW_MIN) * max(1e-6, dr);
  if (!(absSdf >= 0.0 && absSdf < width)) return 0.0;
  float mu2 = mu * mu;
  float phase = kh * mu;
  return (1.0 - absSdf / width) * SPECULAR_TENT_NORM * mu2 * mu2 * mu2 * exp(-2.0 * phase * phase);
}
// src/simulator/renderer/acoustic/acoustics.ts: sliceHalfWidthCm
float sliceHalfWidthCm(float rCm) {
  float taper = 1.0 - rCm / ELEVATION_FOCUS_CM;
  return (sqrt(FOCUS_HALF_ELEVATION_MM * FOCUS_HALF_ELEVATION_MM * taper * taper + FOCUS_WAIST_ELEVATION_MM * FOCUS_WAIST_ELEVATION_MM) / 10.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: elevSideWeightAt
float elevSideWeightAt(float harm, float rCm) {
  if (harm <= 0.5) return ELEV_SIDE_WEIGHT_FUND;
  float t = clamp((rCm - ELEV_THI_RAMP_LO_CM) / (ELEV_THI_RAMP_HI_CM - ELEV_THI_RAMP_LO_CM), 0.0, 1.0);
  float s = t * t * (3.0 - 2.0 * t);
  return ELEV_SIDE_WEIGHT_THI_NEAR + (ELEV_SIDE_WEIGHT_THI - ELEV_SIDE_WEIGHT_THI_NEAR) * s;
}
// src/simulator/renderer/acoustic/acoustics.ts: myoCvibAniso
float myoCvibAniso(float longAxisCos) {
  float a = abs(longAxisCos);
  float c = a > 0.0 ? (a < 1.0 ? a : 1.0) : 0.0;
  return 1.0 - (1.0 - MYO_CVIB_APICAL_RETAIN) * c * c;
}
// src/simulator/renderer/acoustic/acoustics.ts: retroAtrialGain
float retroAtrialGain(float t, float soft, float longAxisCos, float rCm, float coherentShare) {
  if (!(t > soft && soft > 0.0)) return 1.0;
  float axial = smoothstep(0.97, 0.99, abs(longAxisCos));
  return 1.0 + (sqrt(soft / t) - 1.0) * coherentShare * axial * smoothstep(11.5, 13.5, rCm);
}
// src/simulator/renderer/acoustic/acoustics.ts: atrialMyoShadowGain
float atrialMyoShadowGain(float transmission, float softTransmission, float longAxisCos, float lungShare, float membraneGain) {
  if (!(transmission > ATRIAL_SHADOW_TR_MIN) || !(softTransmission > transmission) || !(lungShare < ATRIAL_SHADOW_LUNG_MAX)) {
    return 1.0;
  }
  float a = abs(longAxisCos);
  float c = a > 0.0 ? (a < 1.0 ? a : 1.0) : 0.0;
  float endOn = smoothstep(0.85, 0.98, c);
  float apical = endOn + (1.0 - endOn) * c * c * c * c;
  if (apical <= 0.0) return 1.0;
  float tGate = min(1.0, (transmission - ATRIAL_SHADOW_TR_MIN) / ATRIAL_SHADOW_TR_SPAN);
  float smoothGate = tGate * tGate * (3.0 - 2.0 * tGate);
  float lungGate = 1.0 - max(0.0, lungShare) / ATRIAL_SHADOW_LUNG_MAX;
  float power = ATRIAL_SHADOW_EXP + (1.0 - ATRIAL_SHADOW_EXP) * endOn;
  float raw = min(ATRIAL_SHADOW_MAX_GAIN, pow(softTransmission / transmission, power));
  return 1.0 + (raw - 1.0) * apical * smoothGate * lungGate * membraneGain;
}
// src/simulator/renderer/acoustic/acoustics.ts: lvLongitudinalGain
float lvLongitudinalGain(float transmission, float softRef, float longAxisCos) {
  if (!(transmission > 0.0) || !(softRef > 0.0)) return 1.0;
  float axial = smoothstep(0.71, 0.95, abs(longAxisCos));
  float x = 2.75 * transmission / softRef;
  float correction = 1.86 / sqrt(sqrt(1.0 + x * x * x * x));
  float keep = smoothstep(0.001, 0.004, transmission);
  return 1.0 + keep * axial * (correction - 1.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvBloodEnhanceGain
float lvBloodEnhanceGain(float transmission, float softRef, float longAxisCos) {
  if (!(transmission > softRef) || !(softRef > 0.0)) {
    return 1.0;
  }
  float a = abs(longAxisCos);
  if (!(a >= 0.0)) return 1.0;
  float c = a < 1.0 ? a : 1.0;
  float t = 1.0 - c * c;
  float trans = t * t;
  if (trans <= 0.0) return 1.0;
  float raw = max(LV_BLOOD_ENHANCE_MIN_GAIN, pow(softRef / transmission, LV_BLOOD_ENHANCE_EXP));
  return 1.0 + (raw - 1.0) * trans;
}
// src/simulator/renderer/acoustic/acoustics.ts: periBloodEnhanceGain
float periBloodEnhanceGain(float transmission, float softRef, float longAxisCos) {
  if (!(transmission > softRef) || !(softRef > 0.0)) {
    return 1.0;
  }
  float a = abs(longAxisCos);
  if (!(a >= 0.0)) return 1.0;
  float u = clamp((a - 0.55) / 0.32, 0.0, 1.0);
  float trans = 1.0 - u * u * (3.0 - 2.0 * u);
  if (trans <= 0.0) return 1.0;
  float raw = max(PERI_BLOOD_ENHANCE_MIN_GAIN, pow(softRef / transmission, PERI_BLOOD_ENHANCE_EXP));
  return 1.0 + (raw - 1.0) * trans;
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuralBloodEnhanceGain
float pleuralBloodEnhanceGain(float transmission, float softRef, float longAxisCos, float rCm, float focusCm) {
  float a = abs(longAxisCos);
  if (!(a >= 0.0)) return 1.0;
  float u = clamp((a - 0.55) / 0.32, 0.0, 1.0);
  float trans = 1.0 - u * u * (3.0 - 2.0 * u);
  if (trans <= 0.0) return 1.0;
  float farF = (rCm > focusCm && focusCm > 0.0)
    ? min(1.0, focusingGain(rCm, focusCm) / max(1e-6, focusingGain(focusCm, focusCm)))
    : 1.0;
  float focusTerm = 1.0 + (farF - 1.0) * trans;
  return periBloodEnhanceGain(transmission, softRef, longAxisCos) * focusTerm;
}
// src/simulator/renderer/acoustic/acoustics.ts: effusionEnhanceCap
float effusionEnhanceCap(float transmission, float softRef) {
  if (!(transmission > 0.0) || !(softRef > 0.0)) return 1.0;
  float ratio = transmission / softRef;
  if (!(ratio > EFFUSION_ENHANCE_KNEE)) return 1.0;
  return pow(EFFUSION_ENHANCE_KNEE / ratio, 1.0 - EFFUSION_ENHANCE_SLOPE);
}
// src/simulator/renderer/acoustic/acoustics.ts: pericardiumRegionalGain
float pericardiumRegionalGain(float mz, float lengthNowCm, float effusionCm, float longAxisCos) {
  float a = abs(longAxisCos);
  if (!(a > 0.6)) return 1.0;
  float uBeam = min(1.0, (a - 0.6) / 0.25);
  float beamW = uBeam * uBeam * (3.0 - 2.0 * uBeam);
  float L = max(4.0, lengthNowCm);
  float uApex = clamp((mz - 0.62 * L) / (0.24 * L), 0.0, 1.0);
  float sApex = uApex * uApex * (3.0 - 2.0 * uApex);
  float uAtr = clamp((-2.4 - mz) / 1.0, 0.0, 1.0);
  float sAtr = uAtr * uAtr * (3.0 - 2.0 * uAtr);
  float dry = (1.0 - (1.0 - PERI_APEX_GAIN) * sApex) * (1.0 - (1.0 - PERI_ATRIAL_GAIN) * sAtr);
  float uEff = clamp((effusionCm - 0.15) / 0.35, 0.0, 1.0);
  float effKeep = uEff * uEff * (3.0 - 2.0 * uEff);
  float target = dry + (1.0 - dry) * effKeep;
  return 1.0 + (target - 1.0) * beamW;
}
// src/simulator/renderer/acoustic/acoustics.ts: pleuraFarAberration
float pleuraFarAberration(float rCm) {
  if (!(rCm > PLEURA_FAR_START_CM)) return 1.0;
  float u = min(1.0, (rCm - PLEURA_FAR_START_CM) / PLEURA_FAR_SPAN_CM);
  return 1.0 - (1.0 - PLEURA_FAR_FLOOR) * u * u * (3.0 - 2.0 * u);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvApicalSheetGain
float lvApicalSheetGain(float longAxisCos) {
  float a = abs(longAxisCos);
  float c = a > 0.0 ? (a < 1.0 ? a : 1.0) : 0.0;
  return pow(10.0, (MYO_LONG_SHEET_DB * c * c) / 20.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: myoCvibGain
float myoCvibGain(float contraction, float segMotion) {
  float c = clamp(contraction, 0.0, 1.0);
  float m = clamp(segMotion, 0.0, 1.0);
  float db = MYO_CVIB_DB * (0.5 - c) * m;
  return pow(10.0, db / 20.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvWallDisarrayIb
float lvWallDisarrayIb(float myoIb, float ivsdCm, float lvpwdCm, float isSeptum) {
  if (!(myoIb > 1.0) || !(lvpwdCm > 0.0)) return myoIb;
  float ratio = ivsdCm / lvpwdCm;
  if (ratio <= 1.3) return myoIb;
  float asym = min(1.0, (ratio - 1.3) / 0.4);
  float s = asym * asym * (3.0 - 2.0 * asym);
  if (isSeptum > 0.5) return myoIb * (1.0 + 0.2 * s);
  return 1.0 + (myoIb - 1.0) * (1.0 - 0.42 * s);
}
// src/simulator/renderer/acoustic/acoustics.ts: septalDisarrayDb
float septalDisarrayDb(float myoIb, float wallIb, float u, float domain) {
  if (myoIb <= MYO_DISARRAY_IB_MIN || wallIb <= myoIb) return 0.0;
  float asymmetry = smoothstep(0.0, 0.2, wallIb / myoIb - 1.0);
  float disorder = smoothstep(MYO_DISARRAY_IB_MIN, MYO_DISARRAY_IB_FULL, myoIb);
  float layer = smoothstep(0.1, 0.38, u) * (1.0 - smoothstep(0.62, 0.9, u));
  return asymmetry * disorder * layer * 23.0 * (domain - 0.52);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvMyoHeteroDb
float lvMyoHeteroDb(float myoIb) {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return HETERO_DB_LV_MYO;
  float r = min(1.0, (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN));
  float blend = r * r * (3.0 - 2.0 * r);
  return HETERO_DB_LV_MYO + (HETERO_DB_MYO - HETERO_DB_LV_MYO) * blend;
}
// src/simulator/renderer/acoustic/acoustics.ts: lvMyoFineDb
float lvMyoFineDb(float myoIb) {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_FINE_DB;
  float r = min(1.0, (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN));
  float blend = r * r * (3.0 - 2.0 * r);
  return MYO_FINE_DB * (1.0 - blend);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvMyoMacroDb
float lvMyoMacroDb(float myoIb) {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_MACRO_DB;
  float r = min(1.0, (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN));
  float blend = r * r * (3.0 - 2.0 * r);
  return MYO_MACRO_DB * (1.0 - blend);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvEndoTrabecularDb
float lvEndoTrabecularDb(float transmural, float myoIb) {
  if (!(transmural >= 0.0 && transmural < MYO_TRABEC_DEPTH)) return 0.0;
  float t = 1.0 - transmural / MYO_TRABEC_DEPTH;
  float w = t * t * (3.0 - 2.0 * t);
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_TRABEC_DB * w;
  float r = min(1.0, (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN));
  float blend = r * r * (3.0 - 2.0 * r);
  return MYO_TRABEC_DB * w * (1.0 - 0.6 * blend);
}
// src/simulator/renderer/acoustic/acoustics.ts: lvMyoGrainScale
float lvMyoGrainScale(float myoIb) {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return MYO_GRAIN_SCALE;
  float r = min(1.0, (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN));
  float blend = r * r * (3.0 - 2.0 * r);
  return MYO_GRAIN_SCALE + (MYO_GRAIN_DISARRAY_SCALE - MYO_GRAIN_SCALE) * blend;
}
// src/simulator/renderer/acoustic/acoustics.ts: lungClutterDecay
float lungClutterDecay(float rCm, float entryCm, float steerG) {
  return steerG * exp(-max(0.0, rCm - entryCm) / LUNG_CLUTTER_DECAY_CM);
}
// src/simulator/renderer/acoustic/acoustics.ts: myoDisarrayGain
float myoDisarrayGain(float myoIb, float heteroNoise, float transmural) {
  if (myoIb <= MYO_DISARRAY_IB_MIN) return myoIb;
  float r = min(1.0, (myoIb - MYO_DISARRAY_IB_MIN) / (MYO_DISARRAY_IB_FULL - MYO_DISARRAY_IB_MIN));
  float blend = r * r * (3.0 - 2.0 * r);
  float u = clamp((heteroNoise - 0.25) / 0.6, 0.0, 1.0);
  float modG = 0.55 + 0.9 * u * u * (3.0 - 2.0 * u);
  float mid = transmural >= 0.0 ? max(0.0, 1.0 - 4.0 * (transmural - 0.5) * (transmural - 0.5)) : 0.5;
  float tw = 0.78 + 0.52 * mid;
  float patchy = 1.0 + (myoIb - 1.0) * modG * tw;
  return myoIb + (patchy - myoIb) * blend;
}
// src/simulator/renderer/acoustic/acoustics.ts: transducerRingdown
float transducerRingdown(float rCm) {
  if (rCm < 0.0 || rCm >= RINGDOWN_CM) return 0.0;
  float fade = 1.0 - rCm / RINGDOWN_CM;
  float env = exp(-rCm / RINGDOWN_DECAY_CM) * fade * fade;
  float wave = cos((PI * rCm) / RINGDOWN_PERIOD_CM);
  return RINGDOWN_GAIN * env * (0.28 + 0.72 * wave * wave);
}
// src/simulator/renderer/acoustic/acoustics.ts: ringdownMod
float ringdownMod(float harm, float lateralFrac) {
  float f = min(1.0, abs(lateralFrac));
  return (harm > 0.5 ? RINGDOWN_THI_SCALE : 1.0) * (1.0 - RINGDOWN_EDGE_TAPER * f * f);
}
// src/simulator/renderer/acoustic/acoustics.ts: reverbEnvMod
float reverbEnvMod(float fineNoise, float streamerNoise) {
  float fine = REVERB_MOD_BASE + REVERB_MOD_AMP * clamp(fineNoise, 0.0, 1.0);
  float u = clamp((streamerNoise - 0.24) / 0.52, 0.0, 1.0);
  float s = u * u * (3.0 - 2.0 * u);
  return fine * (REVERB_STREAM_BASE + REVERB_STREAM_AMP * s);
}
// src/simulator/renderer/acoustic/acoustics.ts: windowClutterMod
float windowClutterMod(float angNoise) {
  return 1.0 + CLUTTER_WIN_DEPTH * (2.0 * clamp(angNoise, 0.0, 1.0) - 1.0);
}
// src/simulator/renderer/acoustic/acoustics.ts: harmonicMineralFill
float harmonicMineralFill(float fraction, float incidence) {
  float grazing = max(0.0, 1.0 - incidence * incidence);
  return fraction * (1.0 + (0.22 + 0.62 * grazing) * (1.0 - fraction));
}
// src/simulator/renderer/acoustic/acoustics.ts: calciumNodule
float calciumNodule(float noise) {
  float u = clamp((noise - 0.22) / 0.56, 0.0, 1.0);
  return u * u * (3.0 - 2.0 * u);
}
// src/simulator/renderer/acoustic/acoustics.ts: calciumFacetGain
float calciumFacetGain(float fine) {
  float facet = calciumNodule(fine);
  return 0.05 + 2.3 * facet * facet;
}
`;
