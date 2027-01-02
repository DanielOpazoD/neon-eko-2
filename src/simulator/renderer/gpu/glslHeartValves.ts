/**
 * GLSL valve apparatus & AHA segment helpers (skirts, mitral apparatus, aortic root & cusps,
 * pulmonary cusp chain, and AHA 17-segment mapping). Extracted verbatim from `glslHeart.ts`.
 */
export const GLSL_HEART_VALVES = /* glsl */ `
// ---- profile helpers (skirts) ----
float profAt(int base, int i) { return P(base + i); }
// tricuspid annulus extension (valveSkirt.ts skirtBumpAt / skirtWarpScale, decision 224)
float tvBumpAt(float phi) {
  float f = (phi - TV_BUMP_PHI0) / TV_BUMP_STEP_RAD;
  if (f <= 0.0 || f >= float(TV_BUMP_N - 1)) return 0.0;
  int i = int(floor(f));
  return mix(P(TVS_BUMP_BASE + i), P(TVS_BUMP_BASE + i + 1), f - float(i));
}
float tvWarpScale(vec2 d) {
  float b = dot(d, d) > 1e-12 ? tvBumpAt(atan(d.y, d.x)) : 0.0;
  return b > 0.0 ? TVS_R / (TVS_R + b) : 1.0;
}

// AV-valve skirt: minimum over leaflet zones (radial revolution or parallel-fibre sheets); writes distance, frac, zone, normal
float skirtDistance(vec3 p, vec3 c, float R, int zonesBase, int profBase, int nz, float closed, float blend, float thickness, float saddle, out float dOut, out float fracOut, out int zoneOut, out vec3 nOut) {
  vec2 dRaw = p.xy - c.xy;
  float w0 = tvWarpScale(dRaw);
  bool warped = LA_FREE_WALL_CURVE < 0.5;
  float invW = warped ? 1.0 : 1.0 / w0;
  float rEff = R * invW;
  vec2 d = warped ? dRaw * w0 : dRaw;
  float zr0 = p.z - c.z;
  float rho = length(d);
  zoneOut = 0;
  nOut = vec3(0.0, 0.0, 1.0);
  if (zr0 > SKIRT_ABOVE_CM || zr0 < -(FINE_ANATOMY > 0.5 ? 4.5 : SKIRT_BELOW_CM) || (warped ? rho : rho * w0) > R + SKIRT_RADIAL_MARGIN_CM) { dOut = 1e3; fracOut = 0.0; return 0.0; }
  float phi = dot(d, d) > 1e-12 ? atan(d.y, d.x) : 0.0;
  // the annulus offset weighs by the distance from the centre, where the closed leaflets meet (valveSkirt.ts, decision 148)
  float hinge = annulusOffset(phi, TVS_SADDLE_PHI, saddle, TVS_TILTC, TVS_TILTS, TVS_LIFT);
  float zr = zr0 - hinge * min(1.0, rho / rEff);
  float best = 1e9, bestFrac = 0.0, bestW = 0.0;
  int bestZone = 0;
  float bestEx = 0.0, bestEz = 1.0, bestCa = 1.0, bestSa = 0.0, bestKind = 0.0;
  for (int zi = 0; zi < 3; zi++) {
    if (zi >= nz) break;
    int zb = zonesBase + zi * 6;
    float zphi = P(zb), zhalf = P(zb + 1), zkind = P(zb + 2), zlobes = P(zb + 3), zc = P(zb + 4);
    float w, rhoS, s;
    float ca = cos(zphi), sa = sin(zphi);
    if (zkind > 0.5) {
      float v = warped ? (d.x * ca + d.y * sa) : (d.x * ca + d.y * sa) * w0;
      float u = warped ? (-d.x * sa + d.y * ca) : (-d.x * sa + d.y * ca) * w0;
      float t = abs(u) / R;
      if (t >= SKIRT_FIBRE_CLIP) continue;
      float vAtt = sqrt(R * R - u * u);
      rhoS = (R - (vAtt - v)) * invW;
      float tw = (t - SKIRT_TAPER_START) / SKIRT_TAPER_WIDTH;
      w = tw <= 0.0 ? 1.0 : 1.0 - tw * tw * (3.0 - 2.0 * tw);
      float sc = sqrt(1.0 - t * t) * (1.0 + zc * t * t);
      if (zlobes > 0.0) sc *= 1.0 + zlobes * cos(TWO_PI * t / SKIRT_LOBE_PERIOD);
      s = 1.0 + (sc - 1.0) * closed;
    } else {
      float dphi = abs(phi - zphi);
      if (dphi > PI) dphi = TWO_PI - dphi;
      float tw = (dphi - (zhalf - blend)) / (2.0 * blend);
      w = tw <= 0.0 ? 1.0 : (tw >= 1.0 ? 0.0 : 1.0 - tw * tw * (3.0 - 2.0 * tw));
      if (w <= 0.0) continue;
      rhoS = rho;
      float q = dphi / zhalf;
      s = 1.0 - zc * q * q * closed;
    }
    int pb = profBase + zi * 8;
    for (int i = 0; i < 3; i++) {
      float ax = (R + (P(pb + i * 2) - R) * s) * invW, az = P(pb + i * 2 + 1) * s;
      float bx = (R + (P(pb + i * 2 + 2) - R) * s) * invW, bz = P(pb + i * 2 + 3) * s;
      float ex = bx - ax, ez = bz - az;
      float l2 = ex * ex + ez * ez;
      float uu = l2 > 0.0 ? ((rhoS - ax) * ex + (zr - az) * ez) / l2 : 0.0;
      uu = clamp(uu, 0.0, 1.0);
      float qx = ax + ex * uu - rhoS;
      float qz = az + ez * uu - zr;
      float dd = sqrt(qx * qx + qz * qz);
      if (dd < best) { best = dd; bestFrac = (float(i) + uu) / 3.0; bestW = w; bestZone = zi; bestEx = ex; bestEz = ez; bestCa = ca; bestSa = sa; bestKind = zkind; }
    }
  }
  dOut = best;
  fracOut = bestFrac;
  zoneOut = bestZone;
  // surface normal from the profile edge (like the mitral valve and the CPU skirt): the edge
  // direction in the (rho, z) plane is (ex, ez), so the outward normal is (-ez, ex) rotated into
  // 3D by the radial direction at this point. For radial zones the radial direction is (dx, dy)/rho;
  // for parallel zones it is the zone's perpendicular (-sa, ca).
  float rx, ry;
  if (bestKind > 0.5) {
    rx = -bestSa;
    ry = bestCa;
  } else {
    rx = rho > 1e-6 ? d.x / rho : bestCa;
    ry = rho > 1e-6 ? d.y / rho : bestSa;
  }
  nOut = vec3(-bestEz * rx, -bestEz * ry, bestEx);
  if (FINE_ANATOMY > 0.5 && d.y > 0.0 && rho > 0.0 && zr0 < hinge) {
    float azimuth = (0.34 * d.x + 0.94 * d.y) / rho;
    float u = clamp((azimuth - 0.66) / 0.29, 0.0, 1.0);
    float span = u * u * (3.0 - 2.0 * u) * max(0.0, c.z + hinge + 0.96)
      * closed * (3.0 - closed * (3.0 - closed));
    if (span > 0.01) {
      float t = min(1.0, (hinge - zr0) / span);
      float bow = 0.17 * span;
      float radial = rho - rEff - bow * t * (1.0 - t);
      float dist = length(vec2(radial, zr0 - hinge + t * span));
      if (dist < best) {
        dOut = dist;
        bestFrac = 0.0;
        fracOut = 0.0;
        bestW = u;
        nOut = vec3(d / rho, 0.17 * (1.0 - 2.0 * t));
      }
    }
  }
  return (thickness * (SKIRT_THICK_BASE + SKIRT_THICK_EDGE * bestFrac) * 0.5 + (FINE_ANATOMY < 0.5 ? 0.035 : SKIRT_THICK_FLOOR_CM)) * (SKIRT_THICK_COMMISSURE + SKIRT_THICK_BODY * bestW)
    * (FINE_ANATOMY > 0.5 ? 1.0 - 0.22 * (1.0 - closed) * bestFrac : 1.0);
}

void nearSheet(inout Sample s, float gap, float halfWidth, vec3 normal) {
  if (!(halfWidth > 0.0 && gap >= 0.0 && gap < s.sheetGap)) return;
  float len = length(normal);
  s.thinCm = 2.0 * halfWidth;
  s.sheetGap = gap;
  s.sheetN = len > 0.0 ? normal / len : normal;
}

// src/simulator/anatomy/valveMineral.ts: calcificRelief
float calcificRelief(float x, float y, float z) {
  float a = 1.4 * x + 1.8 * y - 1.1 * z + 0.37;
  float b = 3.7 * x - 2.1 * y + 2.6 * z + 0.12;
  float c = 2.6 * x + 6.3 * y + 5.2 * z + 0.71;
  return 1.0 + 0.28 * (4.0 * abs(fract(a) - 0.5) - 1.0)
    + 0.17 * (4.0 * abs(fract(b) - 0.5) - 1.0)
    + 0.09 * (4.0 * abs(fract(c) - 0.5) - 1.0);
}
// ---- mitral apparatus (mitralValve.ts) ----
// src/simulator/anatomy/mitralValve.ts: mitralMacShellCm
float mitralMacShellCm(float hinge, float uNorm, float radial, float axial) {
  if (hinge <= 0.0) return 0.0;
  float k = 0.18 / max(1e-6, sqrt(radial * radial + axial * axial));
  float shell = min(1.95 * hinge, 0.08 + 0.8 * hinge);
  return shell * calcificRelief(1.45 * uNorm, radial * k, axial * k);
}
// src/simulator/anatomy/mitralValve.ts: mitralAnnulusMineralFraction
float mitralAnnulusMineralFraction(float mural, float shell) {
  if (shell <= 0.0) return 0.0;
  float radius = MITRAL_ANNULUS_RADIUS_CM * (1.0 - 0.30 * mural * mural);
  float core = radius / (radius + shell);
  return 1.0 - core * core;
}

float mvBin(int tab, int col, float f) {
  float xx = clamp(f - 0.5, 0.0, float(MV_BINS - 1));
  int i = min(MV_BINS - 2, int(floor(xx)));
  float w = xx - float(i);
  int o = tab + col * MV_BINS + i;
  float a = P(o), b = P(o + 1);
  if (MVL_REF > 0.5 || MVL_T >= 0.2 || MVL_SAM >= 1.0) return a * (1.0 - w) + b * w;
  float left = i == 0 ? 0.0 : 0.5 * (b - P(o - 1));
  float right = i == MV_BINS - 2 ? 0.0 : 0.5 * (P(o + 2) - a);
  float cubic = a + w * (left + w * (3.0 * (b - a) - 2.0 * left - right + w * (left + right - 2.0 * (b - a))));
  return mix(cubic, a * (1.0 - w) + b * w, smoothstep(0.0, 1.0, MVL_SAM));
}
// annulus height above the hinge plane at (u, v) around the valve centre: saddle and curtain lift
float mvHingeHeight(float u, float v) {
  float theta = atan(abs(u), v);
  float thetaC = atan(sqrt(MVL_R * MVL_R - MVL_D * MVL_D), MVL_D) + AML_ARC_EXTENSION;
  float onCurtain = clamp((thetaC - theta) / AML_ARC_EXTENSION, 0.0, 1.0);
  float r2 = u * u + v * v;
  return MVL_SADDLE * (u * u / (r2 > 0.0 ? r2 : 1.0)) + MVL_LIFT * onCurtain;
}
float mvHingeZ(vec2 p) {
  vec2 d = p - vec2(MVL_CX, MVL_CY);
  return MVL_CZ + mvHingeHeight(-d.x * MVL_UY + d.y * MVL_UX, d.x * MVL_UX + d.y * MVL_UY);
}
float mvOutlineSdf(vec2 p) {
  vec2 d = p - vec2(MVL_CX, MVL_CY);
  return max(length(d) - MVL_R, dot(d, vec2(MVL_UX, MVL_UY)) - MVL_D);
}
bool mvInsideOutline(vec2 p) {
  vec2 d = p - vec2(MVL_CX, MVL_CY);
  return dot(d, d) < MVL_R * 0.98 * (MVL_R * 0.98) && dot(d, vec2(MVL_UX, MVL_UY)) < MVL_D * 0.98;
}
float mvInflowTaper(float h) {
  float beyond = h - MVL_INFLOW_DEPTH;
  return h < 0.0
    ? (h < -0.25 ? 2.0 * (-h - 0.25) : 0.0)
    : MVL_INFLOW_SLOPE * h + (beyond > 0.0 ? 3.0 * beyond * beyond : 0.0);
}
float mvAnnulusDistance(vec3 p, float tube, out vec3 normal, out float macShellCm) {
  vec2 d = p.xy - vec2(MVL_CX, MVL_CY);
  float v = dot(d, vec2(MVL_UX, MVL_UY));
  float u = -d.x * MVL_UY + d.y * MVL_UX;
  float uc = sqrt(MVL_R * MVL_R - MVL_D * MVL_D);
  float rho = length(vec2(u, v));
  if (rho == 0.0) rho = 1e-6;
  float qu = u / rho * MVL_R, qv = v / rho * MVL_R;
  float su = clamp(u, -uc, uc);
  if (qv > MVL_D || (u - su) * (u - su) + (v - MVL_D) * (v - MVL_D) < (u - qu) * (u - qu) + (v - qv) * (v - qv)) {
    qu = su;
    qv = MVL_D;
  }
  float dPlane = length(vec2(u - qu, v - qv));
  float dzz = p.z - (MVL_CZ + mvHingeHeight(qu, qv));
  normal = vec3((v - qv) * MVL_UX - (u - qu) * MVL_UY,
                (v - qv) * MVL_UY + (u - qu) * MVL_UX, dzz);
  float duT = abs(qu) - uc;
  float dvT = qv - MVL_D;
  float trig = max(0.0, 1.0 - (duT * duT + dvT * dvT) / 0.25);
  float mural = max(0.0, -qv / MVL_R);
  float hinge = MVL_REF > 0.5 ? 0.0 : mitralAnnulusMacThickCm(MV_CALC, MV_CALC_BASAL, mural, qu / MVL_R);
  macShellCm = mitralMacShellCm(hinge, qu / MVL_R, rho - MVL_R, dzz);
  return sqrt(dPlane * dPlane + dzz * dzz) - (tube * (1.0 - 0.30 * mural * mural) + 0.048 * trig * trig + macShellCm);
}
// src/simulator/anatomy/mitralValve.ts: posteriorTipFraction
float posteriorTipFraction(float q) {
  float offset = (abs(q) - 0.48) / 0.23;
  float shoulder = max(0.0, 1.0 - offset * offset);
  return 1.0 - 0.54 * shoulder * shoulder;
}
// Control polygon in the meridian plane; CPU analogue: meridianHandles.
void mvHandles(int tab, int prof, bool anterior, float f, float q, out vec2 p1, out vec2 p2, out vec2 p3) {
  float sam = !anterior ? 0.0 : (MVL_REF > 0.5 ? MVL_SAM : min(1.0, MVL_SAM));
  float tipOp = mitralSegOpenness(MVL_OPEN, sam, q, 2.0);
  float rot = tipOp > 0.0 ? mvBin(tab, 4, f) : 0.0;
  float uPos = clamp((q - 0.30) / 0.26, 0.0, 1.0);
  float drag = MVL_REF > 0.5 ? 0.0 : sam * max(0.0, 1.0 - q * q) * (1.0 - uPos * uPos * (3.0 - 2.0 * uPos));
  if (drag > 0.0) {
    float restraint = clamp((0.44 - MVL_CZ) / 0.17, 0.0, 1.0);
    float shoulder = q * q / (q * q + 0.0025) * restraint;
    rot += drag * (0.8 * (1.0 - sam) * (1.0 - sam) + 0.30 * shoulder);
  }
  float cr = cos(rot), sr = sin(rot);
  float slackScale = 0.55 + 0.45 * sqrt(max(0.0, 1.0 - q * q));
  float spread = (anterior ? 0.0 : MVL_FAN_TENSION) * smoothstep(0.2, 0.48, abs(q));
  float openScale = slackScale + (1.02 - slackScale) * spread;
  float reach = mvBin(tab, 1, f);
  float tent = mvBin(tab, 2, f);
  float tipFraction = anterior ? 1.0 : posteriorTipFraction(q);
  tipFraction += (1.0 - tipFraction) * (MVL_FAN_TENSION * 0.82);
  float baseLoad = min(0.218, MVL_PRELOAD);
  float mobile = MVL_PRELOAD - baseLoad;
  float posteriorLoad = baseLoad * clamp(2.0 - 4.0 * q * q, 0.0, 1.0) +
    min(0.252, mobile) * clamp(2.0 - 12.0 * q * q, 0.0, 1.0);
  for (int i = 0; i < 3; i++) {
    float segOpen = mitralSegOpenness(MVL_OPEN, sam, q, float(i));
    float sArc = clamp(segOpen, 0.0, 1.0);
    float uArc = clamp((sArc - 0.3) / 0.7, 0.0, 1.0);
    float arcBump = uArc * uArc * (1.0 - uArc) * (1.0 - uArc);
    float zOpen = MVL_REF > 0.5
      ? segOpen
      : (anterior ? segOpen + 1.6 * (1.0 - drag) * arcBump + 0.16 * MVL_AXIAL_ARC : segOpen + 5.8 * arcBump + 0.26 * MVL_AXIAL_ARC);
    vec2 vtx = vec2(P(prof + i * 2), P(prof + i * 2 + 1));
    if (!anterior && i == 2) {
      vec2 base = vec2(P(prof + 2), P(prof + 3));
      vtx = base + tipFraction * (vtx - base);
    }
    vec2 ov = vtx * openScale;
    float czClosed = tent * MV_CLOSED_DEPTH[i] + (MVL_REF > 0.5 ? 0.0 : mitralClosedArchCm(tent, float(i)));
    float c = 1.0 - segOpen;
    float load = anterior
      ? (i == 2 ? MVL_PRELOAD : baseLoad) * (1.0 - segOpen * segOpen * segOpen * segOpen * segOpen)
      : posteriorLoad * c * c;
    vec2 na = vec2(
      reach * MV_CLOSED_REACH[i] * c + (ov.x * cr + ov.y * sr) * segOpen,
      czClosed * (1.0 - zOpen) + (ov.y * cr - ov.x * sr) * zOpen + load * MV_CLOSED_DEPTH[i]
    );
    if (i == 0) p1 = na;
    else if (i == 1) p2 = na;
    else p3 = na;
  }
  if (MVL_REF <= 0.5 && MVL_OPEN < 0.48 && tent > 0.0) {
    float apposition = smoothstep(0.20, 0.53, MVL_CZ) * (1.0 - smoothstep(0.0, 0.48, MVL_OPEN))
      * (1.0 - min(1.0, MVL_SAM)) * (anterior ? smoothstep(0.37, 0.58, tent) : smoothstep(0.0, 0.16, tent));
    float basal = anterior ? 0.26 : -0.12 * smoothstep(0.12, 0.38, abs(q));
    p1 = mix(p1, vec2(reach * 0.66, basal * p3.y), apposition);
    p2 = mix(p2, vec2(reach * 1.035, (anterior ? 0.38 : 0.18) * p3.y), apposition);
  }
  if (FINE_ANATOMY > 0.5 && tent > 1.0 && MVL_OPEN < 0.32) {
    float taut = smoothstep(1.0, 1.35, tent) * (1.0 - smoothstep(0.0, 0.32, MVL_OPEN));
    p1 = mix(p1, vec2(0.43 * reach, 0.19 * p3.y), taut);
    p2 = mix(p2, vec2(0.78 * reach, 0.56 * p3.y), taut);
  }
  if (FINE_ANATOMY > 0.5 && !anterior && MVL_OPEN < 0.48) {
    float loadP = smoothstep(0.54, 0.86, MVL_CZ) * (1.0 - smoothstep(0.0, 0.48, MVL_OPEN)) * (1.0 - q*q) * (1.0 - q*q);
    p1 -= vec2(0.10 * loadP * reach, 0.12 * loadP);
    p2.y -= 0.055 * loadP;
  }
  if (MVL_FAN_TENSION > 0.0) {
    float fan = abs(q);
    float flex = MVL_FAN_TENSION * (1.0 - q * q) * (1.0 - q * q);
    float shoulder = MVL_FAN_TENSION * smoothstep(0.40, 0.70, fan) * (1.0 - smoothstep(0.83, 1.0, fan));
    p1.x += shoulder * (anterior ? 0.085 : 0.075) + flex * (anterior ? 0.19 : 0.08);
    p2.x += shoulder * (anterior ? 0.035 : -0.015) + flex * (anterior ? 0.0 : -0.035);
    float pull = MVL_FAN_TENSION * (1.0 - smoothstep(0.69, 0.95, fan));
    float lateral = smoothstep(0.20, 0.72, fan);
    float flank = MVL_FAN_TENSION * smoothstep(0.15, 0.42, fan) * (1.0 - smoothstep(0.58, 0.84, fan));
    p2.x += pull * (anterior ? 0.08 - 0.10 * lateral : 0.04 * lateral - 0.06)
      + flank * (anterior ? 0.05 : 0.04);
    p3.x += pull * (anterior ? 0.19 * lateral - 0.02 : 0.22 - 0.05 * lateral)
      + flank * (anterior ? 0.06 : 0.05);
    if (!anterior) p3.y += MVL_FAN_TENSION * (0.085 + 0.09 * smoothstep(1.48, 1.66, MVL_R) * (1.0 - smoothstep(0.01, 0.12, MVL_INFLOW_SLOPE))
      + 0.115 * smoothstep(0.48, 0.88, fan)
      + 0.105 * smoothstep(1.43, 1.65, MVL_R) * (1.0 - posteriorTipFraction(q)));
    float uSq = q * q;
    float j = clamp((fan - 0.72) / 0.28, 0.0, 1.0);
    float seam = MVL_FAN_TENSION * j * j * j * (10.0 + j * (6.0 * j - 15.0));
    float focus = anterior ? MVL_A_FOCUS : MVL_P_FOCUS;
    float axis = anterior ? MVL_A_AXIS : MVL_P_AXIS;
    float span = anterior ? MVL_A_HALF : MVL_P_HALF;
    float endV = MVL_D * cos(AML_ARC_EXTENSION) - sqrt(MVL_R * MVL_R - MVL_D * MVL_D) * sin(AML_ARC_EXTENSION);
    float radius = (endV - focus) / (axis * cos(span));
    float slope = -0.5 * span * radius / tan(span);
    float support = smoothstep(0.10, 0.20, MVL_INFLOW_SLOPE);
    float earlyBow = 0.20 * smoothstep(0.96, 1.16, MVL_CZ);
    float centre = (endV - focus) * axis + MVL_R * ((anterior ? 0.655 : 0.58)
      - (0.8 + 0.21 * support) * (1.0 - MVL_FAN_TENSION) * smoothstep(0.0, 0.5, MVL_FAN_TENSION)
      - 0.07 * (1.0 - smoothstep(1.29, 1.34, MVL_R))
      + (0.08 + earlyBow) * support * (1.0 - smoothstep(1.40, 1.65, MVL_R)) * MVL_FAN_TENSION);
    float target = centre + uSq * ((2.0 - uSq) * (radius - centre) - (1.0 - uSq) * slope);
    float recoil = (1.0 - smoothstep(0.64, 0.74, MVL_CZ)) * (1.0 - smoothstep(1.43, 1.65, MVL_R));
    float bias = anterior ? 0.28 + (1.0 - MVL_FAN_TENSION) : 0.72 * (1.0 - recoil) + 0.35 * (1.0 - MVL_FAN_TENSION);
    float shape = MVL_FAN_TENSION * (bias + (1.0 - bias) * smoothstep(0.08 + 0.26 * recoil, 0.86 - 0.03 * recoil, fan));
    float hinge = mvBin(tab, 0, f);
    p1.x = mix(p1.x, hinge - target, mix(shape * 0.76, 1.0, seam));
    p2.x = mix(p2.x, hinge - target, mix(shape, 1.0, seam));
    p1.y = mix(p1.y, 0.54, seam);
    p2.y = mix(p2.y, 1.08, seam);
    p3 = mix(p3, vec2(hinge - radius, 1.62), MVL_FAN_TENSION * smoothstep(0.86, 0.99, fan));
    float restAngle = anterior ? 0.65 : 0.80;
    float inset = 0.23 * MVL_FAN_TENSION * smoothstep(0.72, 0.98, fan)
      * smoothstep(restAngle, restAngle + 0.15, rot);
    p1.x += inset;
    p2.x += 0.40 * inset;
  }
  if (anterior && MVL_FAN_TENSION > 0.0) {
    float roll = MVL_FAN_TENSION * smoothstep(0.65, 0.9, MVL_FAN_TENSION) * (1.0 - smoothstep(0.44, 0.72, abs(q)))
      * (1.0 - smoothstep(1.43, 1.65, MVL_R)) * (1.0 - smoothstep(0.24, 0.29, MVL_INFLOW_SLOPE));
    float lateral = MVL_FAN_TENSION * smoothstep(0.06, 0.48, -q) * (1.0 - smoothstep(0.65, 0.96, -q))
      * (1.0 - smoothstep(1.42, 1.64, MVL_R));
    float compact = 1.0 - smoothstep(1.29, 1.37, MVL_R);
    float shoulder = compact * MVL_FAN_TENSION * smoothstep(0.02, 0.40, -q) * (1.0 - smoothstep(0.53, 0.90, -q));
    p1.x = p1.x + 0.14 * roll - (0.31 + 0.42 * compact) * lateral;
    p2.x = p2.x - 0.046 * roll + (0.10 + 0.16 * compact) * lateral - 0.50 * shoulder;
  }
  if (MVL_DOME_TENSION > 0.0) {
    float fan = abs(q);
    float pull = MVL_DOME_TENSION * (1.0 - smoothstep(0.62, 0.98, fan));
    float central = 1.0 - smoothstep(0.25, 0.60, fan);
    float bow = 1.0 - smoothstep(0.95, 1.24, MVL_CZ);
    p1.x += pull * (anterior ? -0.06 - 0.12 * bow : 0.06);
    p2.x += pull * (anterior ? -0.11 - 0.20 * bow : 0.13 + 0.05 * central);
    p3.x += pull * (anterior ? -0.07 + 0.03 * bow : 0.03 + 0.07 * central);
    float dome = pull * smoothstep(0.56, 0.81, MVL_CZ);
    if (anterior) p1.x -= 0.24 * dome;
    p2.x += (anterior ? -0.04 : 0.11) * dome * central;
    if (!anterior) p3.y += MVL_DOME_TENSION * (-0.09 + 0.12 * smoothstep(0.0, 0.16, fan));
  }
  if (MVL_REF <= 0.5 && !anterior && tent < 0.0) {
    float recurve = 0.3 * smoothstep(0.72, 1.00, MVL_CZ) + 0.7 * smoothstep(1.12, 1.35, MVL_CZ);
    float hood = smoothstep(0.0, 0.40, -tent) * (1.0 - MVL_OPEN) * recurve;
    p1.x = mix(p1.x, -0.08 * reach, hood);
    p2.x = mix(p2.x, 0.97 * reach, hood);
    p1.y -= 0.17 * hood;
    p2.y -= 0.36 * hood * tent;
    p3.y -= (1.28 + 0.64 * smoothstep(0.48, 0.66, reach / MVL_R)) * hood * tent;
  }
  if (anterior && MVL_OVERHANG < 0.0) {
    p1 += MVL_OVERHANG * vec2(0.58 * reach, -0.42);
    p2 += MVL_OVERHANG * vec2(0.68 * reach, -0.86);
  }
  if (anterior && MVL_OVERHANG > 0.0) {
    p2.x += MVL_OVERHANG * ((1.0 - tipOp) * (1.0 - tipOp)) * reach;
  }
  if (FINE_ANATOMY > 0.5 && MVL_SAM > 0.0 && !anterior) {
    float follow = min(1.0, MVL_SAM) * (1.0 - smoothstep(0.28, 0.84, abs(q)));
    p1.x += 0.24 * follow;
    p2 += vec2(0.38, -0.17) * follow;
    p3 += vec2(0.42, -0.19) * follow;
  }
  if (drag > 0.0) {
    float tension = 0.8 * drag * clamp(1.0 - (MVL_CZ - 0.4) * 1.8, 0.0, 1.0);
    float bend = (MVL_CZ - 0.49) / 0.11;
    float slack = max(0.0, 1.0 - bend * bend);
    float bow = 0.19 + 0.30 * slack * slack;
    p2 += tension * ((2.0 / 3.0) * p3 + vec2(bow * reach, 0.0) - p2);
    p1 += tension * (0.5 * p2 - p1);
    p1 = mix(p1, vec2(1.23 * reach, 0.43 * p3.y), drag);
    p2 = mix(p2, vec2(0.65 * reach, 0.81 * p3.y), drag);
  }
}
// Integral of smoothly blended fibre directions. xy = position, zw = derivative.
vec4 mvMeridian(vec2 p1, vec2 p2, vec2 p3, float s) {
  vec2 da = p2 - 2.0 * p1, db = p3 - 2.0 * p2 + p1;
  float t = s / 3.0;
  float a = min(1.0, s * 0.5), b = max(0.0, (s - 1.0) * 0.5);
  float h1 = 0.55 * (a * a * a * (2.0 - a) + max(0.0, s - 2.0)) + 0.45 * t * t * (3.0 - t);
  float h2 = 0.55 * b * b * b * (2.0 - b) + 0.45 * t * t * t;
  float d1 = 0.55 * a * a * (3.0 - 2.0 * a) + 0.45 * t * (2.0 - t);
  float d2 = 0.55 * b * b * (3.0 - 2.0 * b) + 0.45 * t * t;
  vec2 pos = s == 3.0 ? p3 : s * p1 + h1 * da + h2 * db;
  return vec4(pos, p1 + d1 * da + d2 * db);
}
// Heart-frame offset of the same material point on a neighbouring mitral fibre.
vec3 mvPointAtFan(float q, float along, bool anterior, out vec4 curve) {
  int tab = anterior ? MVL_A_TAB_BASE : MVL_P_TAB_BASE;
  int prof = anterior ? MVL_A_PROF_BASE : MVL_P_PROF_BASE;
  float psi = q * (anterior ? MVL_A_HALF : MVL_P_HALF);
  float f = (q + 1.0) * 0.5 * float(MV_BINS);
  vec2 p1, p2, p3;
  mvHandles(tab, prof, anterior, f, q, p1, p2, p3);
  float s = clamp(along, 0.0, 1.0) * 3.0;
  vec2 point;
  if (MVL_REF > 0.5) {
    float i = min(2.0, floor(s));
    vec2 a = i == 0.0 ? vec2(0.0) : (i == 1.0 ? p1 : p2);
    vec2 b = i == 0.0 ? p1 : (i == 1.0 ? p2 : p3);
    point = a + (b - a) * (s - i);
    curve = vec4(point, b - a);
  } else {
    curve = mvMeridian(p1, p2, p3, s);
    point = curve.xy;
  }
  float radius = mvBin(tab, 0, f) - point.x;
  float v = (anterior ? MVL_A_FOCUS : MVL_P_FOCUS) + radius * cos(psi) * (anterior ? MVL_A_AXIS : MVL_P_AXIS);
  float u = radius * sin(psi);
  return vec3(v*MVL_UX-u*MVL_UY, v*MVL_UY+u*MVL_UX, mvBin(tab, 3, f) + point.y);
}
// one leaflet (fan of fibres from its focus): updates the nearest hit
void mvLeaflet(float v, float u, float zr0, int tab, int prof, float focusV, float axisSign, float halfSpan, int leaflet,
               inout float best, inout float bestFrac, inout int bestLeaflet, inout float bestW, inout float bestQ, inout vec3 bestN, inout vec2 inset) {
  float dv = v - focusV;
  float rho = length(vec2(dv, u));
  if (rho < 1e-6) return;
  float q = atan(u, dv * axisSign) / halfSpan;
  if (q <= -1.0 || q >= 1.0) return;
  float f = (q + 1.0) * 0.5 * float(MV_BINS);
  float hingeS = mvBin(tab, 0, f);
  float zr = zr0 - mvBin(tab, 3, f);
  vec2 p1, p2, p3;
  mvHandles(tab, prof, leaflet == 0, f, q, p1, p2, p3);
  vec2 target = vec2(hingeS - rho, zr);
  vec2 inward = vec2(-(dv * MVL_UX - u * MVL_UY), -(dv * MVL_UY + u * MVL_UX)) / rho;
  vec4 p;
  float minD2 = 1e9, pos = 0.0;
  vec2 a = vec2(0.0);
  for (int i = 0; i < 3; i++) {
    vec2 b = i == 0 ? p1 : (i == 1 ? p2 : p3);
    vec2 e = b - a;
    float t = clamp(dot(target - a, e) / max(1e-10, dot(e, e)), 0.0, 1.0);
    vec2 err = a + e * t - target;
    float d2 = dot(err, err);
    if (d2 < minD2) {
      minD2 = d2;
      pos = float(i) + t;
      if (MVL_REF > 0.5) p = vec4(a + e * t, e);
    }
    a = b;
  }
  for (int j = 0; j <= 3 && MVL_REF <= 0.5; j++) {
    p = mvMeridian(p1, p2, p3, pos);
    if (j == 3) break;
    float delta = dot(target - p.xy, p.zw) / max(1e-10, dot(p.zw, p.zw));
    float nextPos = clamp(pos + delta, 0.0, 3.0);
    if (abs(nextPos - pos) < 1e-7) break;
    pos = nextPos;
  }
  vec2 err = p.xy - target;
  float d = length(err);
  vec3 tangent = vec3(0.0);
  float freedom = MVL_REF > 0.5 || MVL_T >= 0.2 ? 0.0 : 1.0 - smoothstep(0.0, 1.0, MVL_SAM);
  bool refine = freedom > 0.0;
  if (d < (refine ? 0.28 : 0.48)) {
    float deltaQ = (1.0 - 0.5 * freedom) / float(MV_BINS);
    float lo = max(-1.0, q - deltaQ), hi = min(1.0, q + deltaQ);
    vec4 curve;
    vec3 left = mvPointAtFan(lo, pos / 3.0, leaflet == 0, curve);
    vec3 right = mvPointAtFan(hi, pos / 3.0, leaflet == 0, curve);
    tangent = right - left;
    if (refine) {
      float radial = dot(inward, tangent.xy);
      float aa = dot(tangent, tangent);
      float ab = radial * p.z + tangent.z * p.w;
      float bb = dot(p.zw, p.zw);
      float ra = radial * err.x + tangent.z * err.y, rb = dot(p.zw, err);
      float ds = (ab * ra - aa * rb) / max(1e-12, aa * bb - ab * ab);
      float nextPos = clamp(pos + freedom * clamp(ds, -0.35, 0.35), 0.0, 3.0);
      float dq = -(ra + ab * (nextPos - pos)) / max(1e-12, aa);
      float fan = clamp(q + freedom * (hi - lo) * clamp(dq, -2.0, 2.0), -1.0, 1.0);
      vec3 candidate = mvPointAtFan(fan, nextPos / 3.0, leaflet == 0, curve);
      float trial = length(candidate - vec3(MVL_UX*v - MVL_UY*u, MVL_UY*v + MVL_UX*u, zr0));
      if (trial < d) {
        d = trial;
        pos = nextPos;
        q = fan;
        float ca = axisSign * cos(q * halfSpan), sa = sin(q * halfSpan);
        inward = -vec2(MVL_UX*ca - MVL_UY*sa, MVL_UY*ca + MVL_UX*sa);
        p = curve;
      }
    }
  }
  if (d >= best) return;
  best = d;
  bestFrac = pos / 3.0;
  bestLeaflet = leaflet;
  bestW = mitralFanWeight(q, bestFrac, MVL_FAN_TENSION, freedom);
  bestQ = q;
  bestN = vec3(-p.w * inward, p.z);
  inset = inward * p.x;
  vec2 az = vec2(inward.y, -inward.x);
  float den = dot(az, tangent.xy);
  if (abs(den) > 1e-6) bestN.xy -= az * (dot(bestN, tangent) / den);
}
float mvTransverseStrain(float z) {
  float slack = 0.48 * (1.0 - smoothstep(0.24, 0.35, MVL_INFLOW_SLOPE)) * (1.0 - MVL_FAN_TENSION);
  return MVL_FAN_TENSION * (0.32 + slack - 0.13 * smoothstep(0.04, 0.29, MVL_INFLOW_SLOPE)
    - 0.04 * smoothstep(0.26, 0.32, MVL_INFLOW_SLOPE))
    * smoothstep(0.30, 1.05, z) * (1.0 - smoothstep(1.55, 2.25, z));
}
// distance to the mitral leaflets; returns the local half thickness
float mitralDistance(vec3 p, out float dOut, out float fracOut, out int leafletOut, out float qOut, out vec3 nOut, out vec2 inset, out float padding) {
  padding = 0.0;
  dOut = 1e3;
  fracOut = 0.0;
  leafletOut = 0;
  qOut = 0.0;
  nOut = vec3(0.0, 0.0, 1.0);
  inset = vec2(0.0);
  float dx = p.x - MVL_CX, dy = p.y - MVL_CY;
  float zr0 = p.z - MVL_CZ;
  if (zr0 > 3.5 || zr0 < -2.5 || dx * dx + dy * dy > (MVL_R + 2.2) * (MVL_R + 2.2)) return 0.0;
  float v = dx * MVL_UX + dy * MVL_UY;
  float across = -dx * MVL_UY + dy * MVL_UX;
  float spread = mvTransverseStrain(zr0);
  float pivot = MVL_R * (0.29 * smoothstep(0.0, 0.18, MVL_INFLOW_SLOPE)
    + 0.27 * smoothstep(0.18, 0.29, MVL_INFLOW_SLOPE) + 0.28 * (1.0 - smoothstep(1.27, 1.36, MVL_R)));
  float u = (across + pivot * spread) / (1.0 + spread);
  float best = 1e9, bestFrac = 0.0, bestW = 1.0, bestQ = 0.0;
  int bestLeaflet = 0;
  vec3 bestN = vec3(0.0, 0.0, 1.0);
  mvLeaflet(v, u, zr0, MVL_A_TAB_BASE, MVL_A_PROF_BASE, MVL_A_FOCUS, MVL_A_AXIS, MVL_A_HALF, 0, best, bestFrac, bestLeaflet, bestW, bestQ, bestN, inset);
  mvLeaflet(v, u, zr0, MVL_P_TAB_BASE, MVL_P_PROF_BASE, MVL_P_FOCUS, MVL_P_AXIS, MVL_P_HALF, 1, best, bestFrac, bestLeaflet, bestW, bestQ, bestN, inset);
  if (best >= 1e8) return 0.0;
  if (spread > 0.0 && best < 0.5) {
    inset += vec2(-MVL_UY, MVL_UX) * (across - u);
    float nu = (MVL_UX * bestN.y - MVL_UY * bestN.x) / (1.0 + spread);
    bestN.xy += vec2(MVL_UY, -MVL_UX) * spread * nu;
    float slope = (mvTransverseStrain(zr0 + 0.001) - mvTransverseStrain(zr0 - 0.001)) * 500.0;
    bestN.z -= slope * (u - pivot) * nu;
  }
  dOut = best;
  fracOut = bestFrac;
  leafletOut = bestLeaflet;
  qOut = bestQ;
  float halfWidth = mitralHalfThickness(MVL_T, bestFrac, bestW)
    * (MVL_REF > 0.5 ? 1.0 : mitralTipFeatherScale(MVL_T, bestFrac))
    + (MVL_REF > 0.5 ? 0.0 : mitralCommissuralFusionCm(MVL_T, bestQ, MVL_OPEN));
  if (FINE_ANATOMY > 0.5 && best < 0.35) {
    float belly = smoothstep(0.0, 0.16, bestFrac) * (1.0 - smoothstep(0.32, 0.82, bestFrac));
    float load = bestLeaflet == 1 ? smoothstep(0.54, 0.86, MVL_CZ) * (1.0 - MVL_OPEN) : 0.0;
    float basal = 1.0 - smoothstep(0.15, 0.43, bestFrac);
    float support = bestLeaflet == 0 ? (0.047 - 0.027 * smoothstep(1.56, 1.79, MVL_R)) * MVL_FAN_TENSION * basal
      : (0.046 * load + 0.024 * min(1.0, MVL_SAM)) * belly;
    float tip = (0.018 * smoothstep(0.26, 0.46, abs(bestQ)) - 0.003)
      * MVL_DOME_TENSION * smoothstep(0.50, 0.85, bestFrac);
    halfWidth = halfWidth + support + tip + belly * 0.012 * MVL_FAN_TENSION;
  }
  if (best < halfWidth + SHEET_MARGIN_CM) {
    padding = MVL_REF > 0.5 ? 0.0 : mitralHalfThickness(0.0, bestFrac, bestW) * mitralTipFeatherScale(MVL_T, bestFrac);
  }
  nOut = bestN;
  return halfWidth;
}

// src/simulator/anatomy/aorticValve.ts: aorticStenoticRimOffsetCm
float aorticStenoticRimOffsetCm(float phi, float aq, float cuspCount) {
  float w = 1.0 - aq * aq;
  float s = cuspCount / 3.0;
  float fuseLobe = max(0.0, cos(phi * s - 3.67) - 0.55) / 0.45;
  float commFuse = -0.15 * aq * aq * fuseLobe * fuseLobe;
  if (w <= 0.0) return commFuse;
  float asym = 0.145 * cos(phi - 2.25) - 0.068 * cos(phi - 4.71);
  float fb = max(0.0, cos(phi * s - 3.05));
  float focalBend = -0.085 * (fb * fb * fb - 0.14);
  float scallop =
    0.058 * sin(4.0 * s * phi - 0.8) +
    0.042 * cos(5.0 * s * phi + 0.9) +
    0.028 * sin(7.0 * s * phi - 0.4);
  return commFuse + w * clamp(asym + focalBend + scallop, -0.22, 0.22);
}

// src/simulator/anatomy/aorticValve.ts: aorticLunuleSweep
float aorticLunuleSweep(float radius, float opening, float stiffness) {
  float r = clamp(radius / 0.24, 0.0, 1.0);
  float closed = max(0.0, 1.0 - 4.0 * opening);
  return 0.18 * (1.0 - stiffness) * closed * closed * (1.0 - r * r * (3.0 - 2.0 * r));
}
// src/simulator/anatomy/aorticValve.ts: aorticCoaptNodule
float aorticCoaptNodule(float rFrac, float phi, float cuspCount) {
  float rf = clamp(rFrac, 0.0, 1.0);
  float s = cuspCount / 3.0;
  float hub = max(0.0, 1.0 - rf / 0.4);
  float hubMass = hub * hub * (0.72 + 0.28 * acousticCos(phi * s - 1.1));
  float b1 = max(0.0, 1.0 - abs(rf - 0.54) / 0.32) * (0.58 + 0.42 * acousticCos(phi * s - 0.4));
  float b2 = max(0.0, 1.0 - abs(rf - 0.78) / 0.26) * (0.52 + 0.48 * acousticSin(2.0 * s * phi + 0.9));
  float crag = 0.76 + 0.24 * acousticSin(7.5 * rf + 2.0 * s * phi - 0.7);
  float relief = calcificRelief(rf * acousticCos(phi), rf * acousticSin(phi), rf);
  return min(1.0, max(hubMass, max(b1, 0.88 * b2)) * crag * relief);
}

// src/simulator/anatomy/aorticValve.ts: aorticOutwardNodule
float aorticOutwardNodule(float frac, float phi, float cuspCount, float aq) {
  if (frac <= 0.22) return 0.0;
  float uLo = clamp((frac - 0.22) / 0.16, 0.0, 1.0);
  float env = uLo * uLo * (3.0 - 2.0 * uLo);
  float s = cuspCount / 3.0;
  float d1 = max(0.0, acousticCos(phi * s - 2.95) - 0.30) / 0.70;
  float f1 = max(0.0, 1.0 - abs(frac - 0.84) / 0.50);
  float m1 = d1 * d1 * f1 * 1.18;

  float d2 = max(0.0, acousticCos(phi * s - 4.82) - 0.34) / 0.66;
  float f2 = max(0.0, 1.0 - abs(frac - 0.86) / 0.48);
  float m2 = d2 * d2 * f2 * 1.12;

  float d3 = max(0.0, acousticCos(phi * s - 0.55) - 0.38) / 0.62;
  float f3 = max(0.0, 1.0 - abs(frac - 0.78) / 0.48);
  float m3 = d3 * d3 * f3 * 1.04;

  float uComm = clamp((aq - 0.38) / 0.42, 0.0, 1.0);
  float commEnv = uComm * uComm * (3.0 - 2.0 * uComm);
  float cA = max(0.0, acousticCos(phi * s - 3.65) - 0.16) / 0.84;
  float cB = max(0.0, acousticCos(phi * s - 5.75) - 0.20) / 0.80;
  float cC = max(0.0, acousticCos(phi * s - 1.55) - 0.24) / 0.76;
  float commBoss = commEnv * max(1.18 * cA * cA, max(1.08 * cB * cB, 0.94 * cC * cC));

  float crag = 0.78 + 0.22 * acousticSin(5.0 * s * phi + 6.5 * frac - 1.1) * acousticCos(2.0 * s * phi - 3.2 * frac);
  float relief = calcificRelief(acousticCos(phi), acousticSin(phi), 1.6 * frac);
  return min(1.0, env * max(max(m1, m2), max(m3, commBoss)) * crag * relief);
}

// src/simulator/anatomy/aorticValve.ts: aorticBellyOffsetCm
float aorticBellyOffsetCm(float bow, float phi) {
  int quarter = 12868;
  // Wrap the angular index before narrowing it to a signed integer.
  int phase = int(mod(abs(floor(phi * 8192.0) - AV_PHI0 * 8192.0), 4.0 * float(quarter)));
  int angle = min(phase, 4 * quarter - phase);
  int x = (min(angle, 2 * quarter - angle) * 32768 + quarter / 2) / quarter;
  int x2 = (x * x + 16384) >> 15;
  int weight = (32768 - x2) * (32768 - ((7373 * x2 + 16384) >> 15));
  return bow * ((angle > quarter ? -1.0 : 1.0) * float(weight >> 7) / 8388608.0);
}

// src/simulator/anatomy/aorticValve.ts: aorticOpenCuspRadius
float aorticOpenCuspRadius(float wallR, float hangR, float aq, float count, float stiff) {
  float a = min(1.0, abs(aq));
  float centreWeight = 1.0 - a * a;
  float roArch = min(wallR, wallR + (hangR - wallR) * centreWeight);
  if (count != 3.0) return roArch;
  float wallLimit = wallR + AV_OPEN_WALL_GAP * 0.75 * a * a;
  float chordAngle = a * (PI / 3.0) * 0.93;
  float rChord = hangR / cos(chordAngle);
  float k = 0.09 + 0.23 * a * a;
  float diff = rChord - wallLimit;
  float roTri = 0.5 * (rChord + wallLimit - sqrt(diff * diff + k * k));
  float roCurved = roTri + (wallLimit - roTri) * (0.06 + 0.18 * a * a * (1.0 - a * a));
  return roCurved + (roArch - roCurved) * stiff;
}

// src/simulator/anatomy/aorticValve.ts: aorticPlaqueMottle
float aorticPlaqueMottle(float rr, float phi, float frac) {
  float x = rr * cos(phi);
  float y = rr * sin(phi);
  float g1 = 0.5 + 0.5 * cos(4.6 * x + 3.1 * y + 1.4 * frac - 0.8);
  float g2 = 0.5 + 0.5 * sin(3.4 * x - 5.1 * y + 2.2 * frac + 0.9);
  float g3 = 0.5 + 0.5 * cos(6.2 * x - 2.3 * y - 1.1);
  float peak = g1 * g1 * 0.48 + g2 * g2 * 0.42 + g3 * g3 * 0.28;
  float ridges = 0.16 * sin(27.0 * x + 18.0 * y - 9.0 * frac) + 0.11 * cos(13.0 * x - 33.0 * y + 16.0 * frac);
  float u = clamp((peak + ridges - 0.3) / 0.52, 0.0, 1.0);
  return u * u * (3.0 - 2.0 * u);
}

// src/simulator/anatomy/aorticValve.ts: aorticMineralFraction
float aorticMineralFraction(float calcium, float stiff, float deposit, float nodule, float signedOut) {
  float face = clamp(0.4 + signedOut / 0.2, 0.0, 1.0);
  float plaque = max(deposit, nodule * face);
  float depth = max(0.0, signedOut) / (0.12 + 0.08 * max(deposit, nodule));
  return calcium * stiff * (0.11 + 0.56 * plaque) / (1.0 + depth * depth);
}

// src/simulator/anatomy/aorticValve.ts: cuspCalciumPatch
float cuspCalciumPatch(float frac, float phi, float cuspCount) {
  float axial = (frac - 0.38) / 0.29;
  float belly = max(0.0, 1.0 - axial * axial);
  if (belly <= 0.0) return 0.0;
  float env = belly * (2.0 - belly);
  float p = cuspCount * (phi - AV_PHI0);
  float a1 = 0.5 + 0.5 * cos(p + 0.45 * sin(phi + 0.4));
  float f1 = 0.5 + 0.5 * cos(12.5 * frac - 2.4 + 0.6 * sin(phi));
  float a2 = 0.5 + 0.5 * cos(2.0 * p - 1.2 + 0.5 * cos(phi - 0.7));
  float f2 = 0.5 + 0.5 * cos(16.5 * frac - 6.6 - 0.5 * cos(phi));
  float a3 = 0.5 + 0.5 * cos(p + 2.1 - 0.6 * sin(2.0 * phi));
  float f3 = 0.5 + 0.5 * cos(14.0 * frac - 4.7 + 0.4 * sin(2.0 * phi));
  float peak = max(a1 * f1 * f1, max(0.92 * a2 * f2 * f2, 0.85 * a3 * f3 * f3));
  float cuspBias = 0.85 + 0.15 * cos(phi - 0.3);
  return min(1.0, env * peak * cuspBias * 1.15);
}

// ---- aortic root profile and cusps (aorticValve.ts) ----
float rootRadiusAt(float t, float phi) {
  float sinusMax = SINUS_R * (1.0 + 0.06 * cos(CUSP_COUNT * (phi - AV_PHI0)) * ((t > 0.0 && t < ROOT_STJ_T) ? sin(PI * t / ROOT_STJ_T) : 0.0));
  float stjR = min(ASC_R, SINUS_R * 0.88);
  if (t < 0.0) { float u = min(1.0, -t / LVOT_TAPER_CM); return AV_R * 0.95 + (LVOT_D / 2.0 - AV_R * 0.95) * u * u * (3.0 - 2.0 * u); }
  if (t < ROOT_SINUS_T) return AV_R + (sinusMax - AV_R) * sin((PI / 2.0) * (t / ROOT_SINUS_T));
  if (t < ROOT_STJ_T) return stjR + (sinusMax - stjR) * 0.5 * (1.0 + cos(PI * (t - ROOT_SINUS_T) / (ROOT_STJ_T - ROOT_SINUS_T)));
  if (t < ROOT_ASC_T) return stjR + (ASC_R - stjR) * 0.5 * (1.0 - cos(PI * (t - ROOT_STJ_T) / (ROOT_ASC_T - ROOT_STJ_T)));
  return ASC_R;
}
// src/simulator/anatomy/aorticValve.ts: aorticWallOffsetCm
float aorticWallOffsetCm(float avR, float sinusR, float count, float t, float phi) {
  if (t < -LVOT_TAPER_CM) {
    float u = min(1.0, (-t - LVOT_TAPER_CM) / (1.6 - LVOT_TAPER_CM));
    return 0.12 * avR * u * u * (3.0 - 2.0 * u);
  }
  if (t < 0.0) {
    float rise = (PI / 2.0) * (sinusR - avR) / ROOT_SINUS_T;
    float span = min(0.24, 0.14 * avR / max(1e-6, rise));
    if (t <= -span) return 0.0;
    float u = 1.0 + t / span;
    float slope = span * rise;
    return u * u * (0.05 * avR * (3.0 - 2.0 * u) + slope * (u - 1.0));
  }
  if (count != 3.0 || t >= ROOT_STJ_T) return 0.0;
  float lobe = cos(3.0 * (phi - AV_PHI0));
  float skew = 0.009 + 0.004 * cos(2.0 * phi + 0.4);
  float axial = t < ROOT_SINUS_T
    ? sin((PI / 2.0) * (t / ROOT_SINUS_T))
    : 0.5 * (1.0 + cos((PI * (t - ROOT_SINUS_T)) / (ROOT_STJ_T - ROOT_SINUS_T)));
  return sinusR * axial * sin(PI * t / ROOT_STJ_T) * skew * lobe;
}
// coaptation band on the line to a commissure: [bottom, top]
vec2 aorticBand(float rn) {
  float r = clamp(rn, 0.0, 1.0);
  float margin = CUSP_COUNT == 3.0 ? r * r * r : pow(r, 1.5);
  float topBase = AVC_EH + (AVC_HCOMM - AVC_EH) * margin;
  if (CUSP_COUNT != 3.0) return vec2(topBase - (AVC_CH * (1.0 - r) + 0.1 * r), topBase);
  bool inner = r <= AV_LATERAL_PROFILE_RADIUS;
  float u = inner ? r / AV_LATERAL_PROFILE_RADIUS : (r - AV_LATERAL_PROFILE_RADIUS) / (1.0 - AV_LATERAL_PROFILE_RADIUS);
  float blend = u * u * (3.0 - 2.0 * u);
  float height = inner ? AVC_CH + (AV_LATERAL_COAPTATION_HEIGHT - AVC_CH) * blend : AV_LATERAL_COAPTATION_HEIGHT + (0.1 - AV_LATERAL_COAPTATION_HEIGHT) * blend;
  float bottom = topBase - height;
  float topClosedBase = 1.24 + 0.20 * smoothstep(0.05, 0.14, AVC_OPEN);
  float topClosed = topClosedBase + (AVC_HCOMM - topClosedBase) * pow(r, 1.25);
  float top = topBase + (max(topBase, topClosed) - topBase) * (1.0 - aorticStiffness(CUSP_T));
  return vec2(bottom, top);
}
bool aorticContactBand(float t, float r, float phi, out vec2 band, out vec2 rest, out float overlapOut) {
  float closed = 1.0 - AVC_OPEN;
  overlapOut = 0.0;
  if (closed <= 0.0) return false;
  float hingeT = AVC_HCOMM - 0.1;
  float hingeR = rootRadiusAt(hingeT, phi) - 0.05;
  float restT = (t - AVC_OPEN * hingeT) / closed;
  float restR = (r - AVC_OPEN * hingeR) / closed;
  if (restR < 0.0) return false;
  restT = max(0.0, restT);
  float wallR = rootRadiusAt(restT, phi);
  if (restR >= wallR * 0.97) return false;
  rest = vec2(restR, restT);
  float fusion = aorticStiffness(CUSP_T) * smoothstep(0.24, 0.36, AVC_OPEN)
    * smoothstep(0.03, 0.23, restR / wallR);
  if (fusion > 0.0) {
    band = vec2(hingeT - 0.5 * fusion, hingeT);
    overlapOut = fusion;
    return true;
  }
  if (t < AVC_OPEN * hingeT) return false;
  float openGate = max(0.0, 1.0 - AVC_OPEN / 0.24);
  if (openGate <= 0.0) return false;
  float sepRef = min(0.11, CUSP_T);
  float separation = 2.0 * AVC_OPEN * max(0.0, hingeR - restR) * sin(PI / CUSP_COUNT);
  float overlap = openGate * max(0.0, 1.0 - separation / max(1e-6, sepRef));
  if (overlap <= 0.0) return false;
  overlapOut = overlap;
  vec2 apposed = aorticBand(restR / wallR);
  float lift = CUSP_COUNT == 3.0 && LA_FREE_WALL_CURVE > 0.5
    ? (1.0 - aorticStiffness(CUSP_T)) * smoothstep(0.28, 1.35, ZANN) : 0.0;
  apposed.y += 0.80 * lift * (AVC_HCOMM - apposed.y);
  apposed.y = mix(apposed.x, apposed.y, overlap * overlap * (3.0 - 2.0 * overlap));
  band = closed * apposed + AVC_OPEN * hingeT;
  return true;
}
float avSlope(float a, float b) {
  return a * b > 0.0 ? 2.0 * a * b / (a + b) : 0.0;
}
// Same monotone cubic on the moving and closed material coordinates.
vec4 avMeridian(vec2 p0, vec2 p1, vec2 p2, vec2 p3, float pos, float stiff) {
  float i = min(2.0, floor(pos)), u = pos - i;
  vec2 a = i == 0.0 ? p0 : (i == 1.0 ? p1 : p2);
  vec2 b = i == 0.0 ? p1 : (i == 1.0 ? p2 : p3);
  vec2 sec = b - a;
  vec2 prev = a - (i == 1.0 ? p0 : p1), next = (i == 0.0 ? p2 : p3) - b;
  vec2 left = i == 0.0 ? sec : vec2(avSlope(prev.x, sec.x), avSlope(prev.y, sec.y));
  vec2 right = i == 2.0 ? sec : vec2(avSlope(sec.x, next.x), avSlope(sec.y, next.y));
  vec2 c = 3.0 * sec - 2.0 * left - right, d = left + right - 2.0 * sec;
  float blend = 14.0 * stiff * u * u * (1.0 - u) * (1.0 - u);
  float rate = 28.0 * stiff * u * (1.0 - u) * (1.0 - 2.0 * u);
  vec2 curve = left + u * (c + u * d);
  vec2 value = u == 1.0 ? b : a + u * (curve + blend * (sec - curve));
  vec2 tangent = left + u * (2.0 * c + 3.0 * u * d);
  return vec4(value, tangent + blend * (sec - tangent) + rate * u * (sec - curve));
}
float aorticCuspDistance(float t, float rr, float phi, out float dOut, out float fracOut, out vec2 nOut, out vec2 rest, out float signedOutOut, out float aqOut) {
  dOut = 1e3;
  fracOut = 0.0;
  nOut = vec2(0.0, 1.0);
  rest = vec2(0.0);
  signedOutOut = 0.0;
  aqOut = 0.0;
  if (t < -0.5 || t > AVC_HCOMM + 0.3) return 0.0;
  float per = TWO_PI / CUSP_COUNT;
  float psi = mod(phi - AV_PHI0, per);
  if (psi > per / 2.0) psi -= per;
  float q = psi / (per / 2.0);
  float aq = min(1.0, abs(q));
  float k = 1.0 - sqrt(max(0.0, 1.0 - pow(aq, AV_CROWN_EXPONENT)));
  float tAtt = (AVC_HCOMM - 0.1) * k;
  float rw = rootRadiusAt(tAtt, phi) - 0.02;
  float stiff = aorticStiffness(CUSP_T);
  float tTopOpen = max(tAtt, AVC_HCOMM - 0.35 - 0.32 * stiff + (0.25 - 0.14 * stiff) * aq * aq);
  float wallTop = rootRadiusAt(tTopOpen, phi) - AV_OPEN_WALL_GAP;
  float hangTop = AV_R * AV_OPEN_EDGE_FRACTION;
  float roTop = aorticOpenCuspRadius(wallTop, hangTop, aq, CUSP_COUNT, stiff);
  float tipR = roTop * AVC_OPEN;
  float uO = min(1.0, AVC_OPEN / 0.35);
  float sOpen = stiff * uO * uO * (3.0 - 2.0 * uO);
  float rimOff = sOpen > 0.0 ? sOpen * aorticStenoticRimOffsetCm(phi, aq, CUSP_COUNT) : 0.0;
  float best = 1e9, bestFrac = 0.0, bestSignedOut = 0.0;
  vec2 bestN = vec2(0.0, 1.0);
  vec2 a = vec2(0.0), lastRest = vec2(0.0);
  vec2 p0, p1, p2, r0, r1, r2;
  float bend = AVC_BOW_CM != 0.0 ? aorticBellyOffsetCm(AVC_BOW_CM, phi) : 0.0;
  float closedCurve = (1.0 - stiff) * max(0.0, 1.0 - AVC_OPEN / 0.15);
  float sagClosed = AVC_SAG + 0.035 * closedCurve;
  float dilSmooth = (CUSP_COUNT == 3.0 && stiff == 0.0 && AVC_OPEN > 0.5)
    ? 0.22 * clamp((SINUS_R / max(0.5, AV_R) - 1.35) / 0.25, 0.0, 1.0) * smoothstep(0.5, 0.9, AVC_OPEN)
    : 0.0;
  float arGate = (1.0 - stiff) * smoothstep(0.06, 0.16, AVC_OPEN) * (1.0 - smoothstep(0.39, 0.44, AVC_OPEN));
  float suspension = arGate * smoothstep(0.36, 0.84, aq);
  float arArc = arGate * (1.0 - 0.30 * aq * aq) * smoothstep(0.08, 0.48, aq);
  float asCloseLift = stiff * 0.56 * smoothstep(0.06, 0.32, AVC_OPEN) * (1.0 - smoothstep(0.34, 0.42, AVC_OPEN));
  float oT = min(1.0, AVC_OPEN + asCloseLift);
  for (int i = 0; i < 4; i++) {
    float rn = i == 0 ? 1.0 : (i == 1 ? AV_LATERAL_PROFILE_RADIUS : (i == 2 ? 0.29 : 0.0));
    float tMid = (AVC_EH - AVC_CH) * (1.0 - rn) - sagClosed * sin(PI * rn) * (1.0 - aq);
    float edge = aorticBand(rn).x;
    float rc = rw * rn, tc = tMid + (edge - tMid) * k;
    float fo = float(i) / 3.0;
    float fT = fo - 0.6 * stiff * fo * (1.0 - fo);
    float to = tAtt + (tTopOpen - tAtt) * fT;
    float wallR = rootRadiusAt(to, phi) - AV_OPEN_WALL_GAP;
    float hangR = AV_R * (1.0 - (1.0 - AV_OPEN_EDGE_FRACTION) * fo);
    if (i == 1 && dilSmooth > 0.0) wallR -= dilSmooth * max(0.0, wallR - hangR);
    float ro = aorticOpenCuspRadius(wallR, hangR, aq, CUSP_COUNT, stiff);
    float rb = rc + (ro - rc) * AVC_OPEN;
    if (i == 1 || i == 2) rb += bend;
    if (sOpen > 0.0 && i == 2) rb = rb + (min(rb, tipR + 0.005) - rb) * (0.95 * sOpen);
    if (sOpen > 0.0 && i == 1) rb += (min(rb, tipR + 0.14) - rb) * (0.62 * sOpen);
    if (i == 1 || i == 2) {
      float foldOpen = (1.0 - stiff) * smoothstep(0.80, 0.95, AVC_OPEN);
      rb += foldOpen * (min(wallR, rw) - rb) * (i == 1 ? 0.76 : 0.52);
    }
    if (rimOff != 0.0 && i >= 1) rb = max(0.05, rb + rimOff * (i == 3 ? 0.31 : fo));
    float height = tc + (to - tc) * oT + (i == 3 ? 0.66 * arArc : 0.0);
    float z = height + (AVC_HCOMM - 0.10 - height) * suspension;
    if (i == 0 && suspension > 0.0) rb = rootRadiusAt(z, phi) - 0.02;
    vec2 b = vec2(rb, z);
    if (i > 0) {
      vec2 e = b - a;
      float l2 = dot(e, e);
      float sg = l2 > 0.0 ? clamp(dot(vec2(rr, t) - a, e) / l2, 0.0, 1.0) : 0.0;
      vec2 qv = (sg == 1.0 ? b : a + e * sg) - vec2(rr, t);
      float dd = length(qv);
      if (dd < best) {
        best = dd;
        bestFrac = (float(i - 1) + sg) / 3.0;
        rest = mix(lastRest, vec2(rc, tc), sg);
        float l = sqrt(l2);
        if (l == 0.0) l = 1.0;
        vec2 nSeg = vec2(-e.y / l, e.x / l);
        bestN = nSeg;
        bestSignedOut = dot(qv, nSeg);
      }
    }
    a = b;
    lastRest = vec2(rc, tc);
    if (i == 0) { p0 = b; r0 = lastRest; }
    if (i == 1) { p1 = b; r1 = lastRest; }
    if (i == 2) { p2 = b; r2 = lastRest; }
  }
  if (MVL_REF <= 0.5) {
    float pos = bestFrac * 3.0, best2 = 1e9;
    for (int j = 0; j <= 3; j++) {
      vec4 point = avMeridian(p0, p1, p2, a, pos, stiff);
      vec2 err = point.xy - vec2(rr, t);
      float d2 = dot(err, err), l2 = dot(point.zw, point.zw);
      if (d2 >= best2 || l2 < 1e-14) break;
      best2 = d2;
      best = sqrt(d2);
      bestFrac = pos / 3.0;
      bestN = vec2(-point.w, point.z) / sqrt(l2);
      bestSignedOut = dot(err, bestN);
      float delta = clamp(dot(err, point.zw) / l2, -0.5, 0.5);
      float nextPos = clamp(pos - delta, 0.0, 3.0);
      if (abs(nextPos - pos) < 1e-7) break;
      pos = nextPos;
    }
    rest = avMeridian(r0, r1, r2, lastRest, bestFrac * 3.0, stiff).xy;
  }
  dOut = best;
  fracOut = bestFrac;
  nOut = bestN;
  signedOutOut = bestSignedOut;
  aqOut = aq;
  float tw = (aq - 0.85) / 0.15;
  float w = aq < 0.85 ? 1.0 : 1.0 - tw * tw * (3.0 - 2.0 * tw);
  float baseHalf = cuspHalfThickness(CUSP_T, bestFrac, w, aq, MVL_REF > 0.5);
  if (MVL_REF > 0.5) return baseHalf;
  float support = smoothstep(0.05, 0.28, AVC_OPEN) * (1.0 - smoothstep(0.42, 0.62, AVC_OPEN));
  float shoulder = smoothstep(0.30, 0.80, aq);
  float fold = support * shoulder * (1.0 - stiff) * (1.0 - smoothstep(0.78, 1.0, bestFrac));
  float posts = (0.24 * shoulder + 0.65 * smoothstep(0.89, 0.99, aq)
    * (1.0 - smoothstep(1.08, 1.40, rr))) * smoothstep(0.42, 0.53, AVC_OPEN);
  float recruitment = 1.0 - smoothstep(0.35, 0.42, AVC_OPEN) * (1.0 - posts);
  float bridge = stiff * recruitment * smoothstep(0.14, 0.32, AVC_OPEN)
    * smoothstep(0.03, 0.25, rr - min(a.x, 0.76 * AV_R))
    * smoothstep(0.24, 0.62, t) * (1.0 - smoothstep(1.16, 1.58, t));
  float taut = (1.0 - stiff) * smoothstep(0.5, 0.9, AVC_OPEN)
    * smoothstep(0.12, 0.40, bestFrac) * (1.0 - smoothstep(0.76, 1.0, bestFrac));
  return baseHalf - 0.011 * taut + 0.026 * fold + bridge * (0.11 + 0.25 * shoulder);
}

// distance to a 2-segment cusp chain with tapered width
float sdCuspChain(vec3 p, int segBase, float segLen, vec3 w, float halfW, float taper, out float fracOut) {
  float best = 1e9;
  float bestFrac = 0.0;
  for (int i = 0; i < 2; i++) {
    float hw = halfW * (1.0 - taper * (float(i) + 0.5) / 2.0);
    int o = segBase + i * 6;
    vec3 s0 = vec3(P(o), P(o + 1), P(o + 2));
    vec3 d = vec3(P(o + 3), P(o + 4), P(o + 5));
    vec3 r = p - s0;
    float a = clamp(dot(r, d), 0.0, segLen);
    float b = clamp(dot(r, w), -hw, hw);
    vec3 q = s0 + d * a + w * b - p;
    float dd = length(q);
    if (dd < best) { best = dd; bestFrac = (float(i) + a / segLen) / 2.0; }
  }
  fracOut = bestFrac;
  return best;
}

// AHA 17 id of the tissue at (az, levelFrac): the shared segment code (lvSegments.ts), the apical cap codes 17–20 read as 17
int ahaSegment(float az, float levelFrac) {
  int code = int(lvSegmentCode(az, levelFrac, RV_AZA, RV_AZP) + 0.5);
  return code > 16 ? 17 : code;
}
`;
