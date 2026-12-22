/**
 * GLSL of the heart read from a label volume (decision 353): the mirror of `anatomy/volumeHeart.ts` for pass A, compiled
 * into a variant of it (`VOLUME_HEART`) when the scene carries the volume. The backward map of the motion (decision 350)
 * takes each frame's numbers from the CPU (`motionParams`), the geometry and every constant come as uniforms, and the
 * volume, its fields and the slice tables as textures, so no number of the anatomy is written twice. The leaflets and
 * chords are the analytic heart's of the frame (`classifyHeart`, called once: a shader with two inlined copies of the
 * classifier fails under SwiftShader). Shipped with the volume's code, outside the WebGL2 chunk.
 */
import { ROOT_WALL } from '@/simulator/anatomy/volume/volumeFields';
import { ROOT_EXCURSION } from '@/simulator/anatomy/heartFrame';
import { ROOT_STJ_T, ROOT_ASC_T } from '@/simulator/anatomy/aorticValve';
import { CT_IVC_OSTIUM_FADE_CM, CT_IVC_OSTIUM_FOLLOW_CM, CT_PULMONARY_FRONT, CT_PULMONARY_RADII, CT_PULMONARY_STEP, CT_ROOT_RADII, MITRAL_SECTORS } from '@/simulator/anatomy/volumeHeart';

export const GLSL_VOLUME_HEART = /* glsl */ `
uniform highp usampler3D uVolLabel; // labels (R8UI)
uniform highp sampler3D uVolField;  // epicardial distance (mm) or negative septal weight, interface distance (mm), octahedral normal
uniform highp sampler2D uVolSlices; // per slice: LV cx, cy, RV cx, cy, radius, endocardial and epicardial sector radii
uniform ivec2 uVolMap[64];          // tissue, structure of labels 0–63 (tissue −1: not heart)
uniform ivec2 uVolFat;              // tissue, structure of the groove fat
uniform int uVolFatLabel;
uniform uvec2 uVolHosts;            // labels that may hold the analytic leaflets (bit l of x for l < 32, of y for l − 32)
uniform uvec2 uVolLeftAtrium, uVolRightAtrium; // each atrium's labels
uniform ivec3 uVolDims;
uniform vec3 uVolGridO;
uniform float uVolVox;
uniform vec3 uVolMO, uVolMX, uVolMY, uVolMZ;
uniform float uVolFar;
uniform vec3 uVolFO, uVolFX, uVolFY, uVolFZ;
uniform float uVolK, uVolL, uVolHand;
uniform vec2 uVolApicalRamp;        // where the stretch's ramp starts (the cavity's tip) and ends (the apex), cm
uniform int uVolNSlices, uVolSectors;
uniform float uVolSliceCm;
uniform vec4 uVolAtria[2];          // cx, cy, reach, present
uniform float uVolPeri;             // pericardium (cm)
uniform vec4 uVolTwistProfile;      // base and apex (deg), LV fade (cm), apical share of the length
uniform vec4 uVolRvShape;           // descent from, to (cm); RV reach fade from, to (over its radius)
uniform vec4 uVolAorticHinge;
uniform vec3 uVolAorticAxis;
uniform vec4 uVolPulmonaryHinge;
uniform vec3 uVolPulmonaryAxis;
uniform float uVolSP;
uniform vec4 uVolRvInlet;           // ED tricuspid centre (x, y, z), RV tip (z), cm
uniform vec4 uVolBand;              // LV taper above the annulus (−1, 0), atrial band (0.5, −0.5) (cm)
// the frame's motion
uniform int uVolMotion;
uniform int uVolApparatus;
uniform int uVolAoLabel;             // the root's blood label where the analytic cusps are drawn, -1 for none (decision 373)
uniform int uVolAoSeam;
uniform vec3 uVolAoC, uVolAoN, uVolAoO; // the CT's valve plane: centre and axis (reference frame), and the map's offset
uniform mat3 uVolAoM;                // the map of a reference point onto the analytic valve
uniform vec2 uVolAoReach;            // reach of the cusps along the axis (cm)
uniform int uVolPvLabel;             // the trunk's blood label where the analytic pulmonary cusps are drawn, -1 for none (375)
uniform vec4 uVolIvcOffset;
uniform vec2 uVolRightMotion; // ventricular free-wall inversion and septal displacement (cm)
uniform vec3 uVolPvC, uVolPvN, uVolPvO; // the CT's pulmonary valve plane and the map's offset
uniform mat3 uVolPvM;                // the map of a reference point onto the analytic pulmonary valve
uniform int uVolMvOn;                // the mitral leaflets carried onto the CT's annulus (decision 374)
uniform uvec2 uVolLeftHosts;         // the left hosts, where they are carried
uniform uvec2 uVolRightHosts;        // the right hosts, where tricuspid leaflets are carried (Ronda 80)
uniform vec4 uVolMv[${MITRAL_SECTORS}];             // per sector: CT hinge radius and height, analytic radius and height (cm)
uniform vec4 uVolMvC;                // the CT's centre (x, y) and the analytic valve's now
uniform vec2 uVolMvCentreZ;           // mean native and analytic hinge heights at the axis
uniform vec2 uVolMvFade;             // depth below the hinge over which the map fades (cm)
uniform int uVolTvOn;                // tricuspid leaflets carried onto the CT's annulus (Ronda 80)
uniform vec4 uVolTvCt;               // CT tricuspid centre (x, y, z) and radial scale
uniform vec3 uVolTvAn;               // analytic tricuspid centre (x, y, z, incl. swingX)
uniform vec2 uVolTvFade;             // depth fade below CT tricuspid ring (cm)
uniform float uVolSL, uVolSR, uVolCapLambda, uVolAlpha, uVolTwist, uVolRoof, uVolRvRatio;
uniform float uVolSwingX;            // lateral pericardial tamponade swing (cm)
uniform vec2 uVolAtrialScale;
uniform vec2 uVolRaInversion; // phase-dependent amplitude, mid-atrial height (cm)
uniform vec2 uVolRegional;    // x: 1/meanRegionalMotion (0 = uniform), y: rwmaLzCoupling
uniform int uVolSubVoxelSdf;  // 1: sub-voxel tangent-plane interface distance (HIGH-tier specular recovery)

bool volHas(uvec2 set, int l) {
  if (l < 0 || l >= 64) return false;
  uint bit = 1u << uint(l & 31);
  return ((l < 32 ? set.x : set.y) & bit) != 0u;
}
float volSmooth(float e0, float e1, float x) {
  float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
float volCol(int col, int row) { return texelFetch(uVolSlices, ivec2(col, row), 0).r; }
float volSlice(float z, int col) {
  float f = clamp(z / uVolSliceCm, 0.0, float(uVolNSlices - 1));
  int i0 = int(floor(f));
  int i1 = min(uVolNSlices - 1, i0 + 1);
  float a = volCol(col, i0);
  return a + (volCol(col, i1) - a) * (f - float(i0));
}
float volSector(float z, float th, int base) {
  float f = clamp(z / uVolSliceCm, 0.0, float(uVolNSlices - 1));
  int i0 = int(floor(f));
  int i1 = min(uVolNSlices - 1, i0 + 1);
  float S = float(uVolSectors);
  float dth = 2.0 * PI / S;
  float g = mod((th + PI) / dth - 0.5 + S, S);
  int t0 = int(floor(g));
  int t1 = (t0 + 1) % uVolSectors;
  float ft = g - float(t0);
  float a0 = volCol(base + t0, i0), b0 = volCol(base + t1, i0);
  float a1 = volCol(base + t0, i1), b1 = volCol(base + t1, i1);
  float v0 = a0 + (b0 - a0) * ft, v1 = a1 + (b1 - a1) * ft;
  return v0 + (v1 - v0) * (f - float(i0));
}
/** The grid position (voxels, fractional) of an anatomical point (mm of the mesh). */
vec3 volGrid(vec3 a) {
  return (uVolMO + a.x * uVolMX + a.y * uVolMY + a.z * uVolMZ - uVolGridO) / uVolVox;
}
int volLabelAtGrid(ivec3 c) {
  if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, uVolDims))) return -1;
  return int(texelFetch(uVolLabel, c, 0).r);
}
int volLabelAtAnat(float x, float y, float z) {
  return volLabelAtGrid(ivec3(floor(volGrid(vec3(x, y, z) / uVolK))));
}
float volAtrialWeight(float z, float d, float r) {
  return volSmooth(uVolBand.z, uVolBand.w, z) * (1.0 - volSmooth(1.0, 1.0 + 1.0 / r, d));
}
vec2 volAtrialBack(int ai, float px, float py, float zr) {
  vec4 a = uVolAtria[ai];
  float d = length(vec2(px - a.x, py - a.y)) / a.z;
  float w = volAtrialWeight(zr, d, a.z);
  float sc = 1.0 + (uVolAtrialScale[ai] - 1.0) * w;
  vec2 q = a.xy + (vec2(px, py) - a.xy) / sc;
  if (ai == 1 && uVolRaInversion.x > 0.0)
    q.x -= raFreeWallDisplacement(uVolRaInversion.x, (a.x-q.x)/a.z, (q.y-a.y)/a.z,
      (zr-uVolRaInversion.y)/max(0.8, abs(uVolRaInversion.y)));
  return q;
}
/** The cavity's longitudinal stretch for a base descent s0: the LV's end stays at L (decision 362). */
float volCavityLambda(float s0) {
  float zR = uVolApicalRamp.x, zT = uVolApicalRamp.y, w = zT - zR;
  return (uVolL - s0 - uVolCapLambda * (0.5 * w + (uVolL - zT))) / (zR + 0.5 * w);
}
/** The longitudinal stretch at reference height zr: the cavity's lc, then the apical cap's ramp (decision 362). */
float volStretchAt(float zr, float lc) {
  float zR = uVolApicalRamp.x, zT = uVolApicalRamp.y;
  return zr <= zR ? lc : zr >= zT ? uVolCapLambda : lc + (uVolCapLambda - lc) * (zr - zR) / (zT - zR);
}
/** Where a point now at height z (between the base, descended by s0, and L) lay: the inverse of the stretch's integral. */
float volLongBack(float z, float s0, float lc) {
  float zR = uVolApicalRamp.x, zT = uVolApicalRamp.y, w = zT - zR, la = uVolCapLambda;
  float u = z - s0, u1 = lc * zR, u2 = u1 + 0.5 * (lc + la) * w;
  if (u <= u1) return u / lc;
  if (u >= u2) return zT + (u - u2) / la;
  float a = (la - lc) / (2.0 * w), c = u1 - u;
  return zR - 2.0 * c / (lc + sqrt(lc * lc - 4.0 * a * c));
}
/** Where the tissue now at anatomical point (x, y, z) (cm) lay at end diastole; the twist that carried it in .w. */
vec4 volBackward(float x, float y, float z, bool leafletInterior) {
  float sL = uVolSL, sR = uVolSR, L = uVolL, roof = uVolRoof;
  float s0 = sL + (sR - sL) * volSmooth(uVolRvShape.x, uVolRvShape.y, x);
  float lc = volCavityLambda(s0);
  float zr = z >= L || z <= roof ? z : z >= s0 ? volLongBack(z, s0, lc) : (z - s0) / (1.0 + s0 / -roof);
  float rootZ = z - ${ROOT_EXCURSION} * sL, radius = uVolAorticHinge.w;
  vec3 delta = vec3(x,y,rootZ) - uVolAorticHinge.xyz;
  float aorticWeight = 0.0;
  if (radius > 0.0 && abs(delta.z) < ${ROOT_ASC_T.toFixed(1)} + ${CT_ROOT_RADII[1]}*radius && abs(delta.x) < ${ROOT_ASC_T.toFixed(1)} + ${CT_ROOT_RADII[1]}*radius) {
    float axial = dot(delta,uVolAorticAxis);
    if (axial > -radius && axial < ${ROOT_ASC_T.toFixed(1)} + radius) {
      float radial2 = max(0.0,dot(delta,delta)-axial*axial)/(radius*radius);
      aorticWeight = (1.0-volSmooth(${CT_ROOT_RADII[0] ** 2},${CT_ROOT_RADII[1] ** 2},radial2)) * volSmooth(-radius,0.0,axial)
        * (1.0-volSmooth(${ROOT_STJ_T.toFixed(1)},${ROOT_ASC_T.toFixed(1)}+radius,axial));
      zr = mix(zr,rootZ,aorticWeight);
    }
  }
  float pulmonaryRadius = uVolPulmonaryHinge.w;
  if (pulmonaryRadius > 0.0 && aorticWeight < 1.0) {
    float pulmonaryZ = z - uVolSP;
    vec3 p = (vec3(x, y, pulmonaryZ) - uVolPulmonaryHinge.xyz) / pulmonaryRadius;
    float axial = dot(p, uVolPulmonaryAxis);
    if (axial > ${CT_PULMONARY_STEP[0]} && axial < ${CT_PULMONARY_STEP[3]} && p.y > ${CT_PULMONARY_FRONT[0]}) {
      float radial2 = max(0.0, dot(p,p) - axial*axial);
      float weight = (1.0 - volSmooth(${CT_PULMONARY_RADII[0] ** 2}, ${CT_PULMONARY_RADII[1] ** 2}, radial2))
        * volSmooth(${CT_PULMONARY_STEP[0]}, ${CT_PULMONARY_STEP[1]}, axial)
        * (1.0 - volSmooth(${CT_PULMONARY_STEP[2]}, ${CT_PULMONARY_STEP[3]}, axial));
      float front = volSmooth(${CT_PULMONARY_FRONT[0]}, ${CT_PULMONARY_FRONT[1]}, p.y);
      zr = mix(zr, pulmonaryZ, (1.0 - aorticWeight) * front * weight);
    }
  }
  float lz = volStretchAt(zr, volCavityLambda(sL)); // the LV's stretch: the radial step's area times height (decision 363)
  if(uVolRightMotion.y>0.0 && zr>0.0 && zr<L) {
    float cx=volSlice(zr,0), cy=volSlice(zr,1), radius=max(0.7,volSector(zr,PI,5));
    float v=(zr/L-0.45)/0.45, displacement=uVolRightMotion.y*max(0.0,1.0-v*v);
    float rNow=radius*sqrt(max(0.16,1.0-uVolAlpha)/lz);
    float outerWeight=1.0-volSmooth(1.4,2.6,length(vec2(x-cx,y-cy))/rNow);
    y=cy+(y-cy)/(1.0+0.34*displacement*outerWeight/rNow);
    float ap=(y-cy)/rNow, strip=max(0.0,1.0-ap*ap);
    x-=displacement*strip*strip*(1.0-volSmooth(-0.7,0.25,(x-cx)/rNow))*outerWeight;
  }
  float px = x, py = y, rot = 0.0, lvReach = 0.0;
  float wz = volSmooth(uVolBand.x, uVolBand.y, zr);
  if (wz > 0.0) {
    float cx = volSlice(zr, 0), cy = volSlice(zr, 1);
    float dx = x - cx, dy = y - cy;
    float rNow = length(vec2(dx, dy));
    float th0 = atan(dy, dx);
    float re = volSector(zr, th0, 5), rp = volSector(zr, th0, 5 + uVolSectors);
    float alphaLoc = uVolAlpha;
    float lzLoc = lz;
    if (uVolRegional.x > 0.0) {
      float levelFrac = clamp(zr / max(uVolApicalRamp.x, 1.0), 0.0, 1.0);
      float mLoc = lvMotionAt(th0, levelFrac);
      alphaLoc = clamp(uVolAlpha * mLoc * uVolRegional.x, -0.35, 0.90);
      lzLoc = max(0.55, 1.0 + (lz - 1.0) * (1.0 - uVolRegional.y + uVolRegional.y * mLoc));
    }
    float A = alphaLoc * re * re;
    float rEpiNow = sqrt(max(0.0, rp * rp - A) / lzLoc);
    lvReach = 1.0 - volSmooth(rEpiNow, rEpiNow + uVolTwistProfile.z, rNow);
    float w = wz * lvReach;
    if (w > 0.0) {
      float remaining = max(1e-6, 1.0 - alphaLoc);
      float referenceRadius = (leafletInterior || alphaLoc < 0.0) && lzLoc * rNow * rNow < remaining * re * re
        ? rNow * sqrt(lzLoc / remaining) : sqrt(max(0.0, lzLoc * rNow * rNow + A));
      float r = rNow + (referenceRadius - rNow) * w;
      float zeta = clamp(zr / L, 0.0, 1.0);
      rot = -uVolTwist * (uVolTwistProfile.x + (uVolTwistProfile.y - uVolTwistProfile.x) * zeta) * w;
      float th = atan(dy, dx) + rot;
      float f = rNow > 1e-9 ? r : 0.0;
      px = cx + f * cos(th);
      py = cy + f * sin(th);
    }
  }
  if (wz > 0.0 && (uVolRvRatio != 1.0 || uVolRightMotion.x > 0.0) && lvReach < 1.0) {
    float rcx = volSlice(zr, 2), rcy = volSlice(zr, 3), rr = volSlice(zr, 4);
    if (rr > 0.0) {
      float d = length(vec2(px - rcx, py - rcy)) / rr;
      float w = wz * (1.0 - lvReach) * (1.0 - volSmooth(uVolRvShape.z, uVolRvShape.w, d));
      if (w > 0.0) {
        float fromRingY = py - uVolRvInlet.y;
        float inflow = 1.0 - volSmooth(0.0, rr, fromRingY);
        float body = volSmooth(uVolRvInlet.z, mix(uVolRvInlet.z, uVolRvInlet.w, 0.45), zr);
        float mobile = 1.0 - inflow * (1.0 - body);
        float scale = 1.0 + (uVolRvRatio - 1.0) * w * mobile;
        float anchored = inflow * (1.0 - volSmooth(uVolRvInlet.z, uVolRvInlet.w, zr));
        float inletY = uVolRvInlet.y + fromRingY * (1.0 - volSmooth(0.0, 0.5 * rr, fromRingY));
        vec2 pivot = mix(vec2(rcx, rcy), vec2(uVolRvInlet.x, inletY), anchored);
        if (uVolRightMotion.x > 0.0) {
          float side = volSmooth(-0.70, 0.35, ((rcx-px) + 0.32*(py-rcy)) / rr);
          float base = volSmooth(-0.08, 0.10, zr/L) * (1.0 - volSmooth(0.43, 0.78, zr/L));
          float collapse = 1.0 - 0.45 * uVolRightMotion.x * w * side * base * mobile;
          px = rcx + (px-rcx) / collapse;
          py = rcy + (py-rcy) / collapse;
        }
        px = pivot.x + (px - pivot.x) / scale;
        py = pivot.y + (py - pivot.y) / scale;
      }
    }
  }
  float wa = volSmooth(uVolBand.z, uVolBand.w, zr);
  if (wa > 0.0 && (uVolAtria[0].w > 0.0 || uVolAtria[1].w > 0.0)) {
    bool chosen = false;
    vec2 c = vec2(px, py);
    for (int ai = 0; ai < 2 && !chosen; ai++) {
      if (uVolAtria[ai].w <= 0.0) continue;
      vec2 b = volAtrialBack(ai, px, py, zr);
      if (volHas(ai == 0 ? uVolLeftAtrium : uVolRightAtrium, volLabelAtAnat(b.x, b.y, zr))) {
        c = b;
        chosen = true;
      }
    }
    if (!chosen) {
      float best = 1e30;
      int bi = 0;
      for (int a = 0; a < 2; a++) {
        if (uVolAtria[a].w <= 0.0) continue;
        float d = length(vec2(px - uVolAtria[a].x, py - uVolAtria[a].y)) / uVolAtria[a].z;
        if (d < best) { best = d; bi = a; }
      }
      c = volAtrialBack(bi, px, py, zr);
    }
    px = c.x;
    py = c.y;
  }
  return vec4(px, py, zr, rot);
}
/** A gradient in mesh axes turned into the heart frame by the twist that carried the tissue, unit. */
vec3 volToHeart(vec3 g, float twist) {
  float a0 = dot(g, uVolMX), a1 = dot(g, uVolMY), a2 = dot(g, uVolMZ);
  float ct = cos(twist), st = sin(twist);
  vec3 a = vec3(a0 * ct - a1 * st, a0 * st + a1 * ct, a2);
  vec3 n = a.x * uVolFX + a.y * uVolFY + a.z * uVolFZ;
  float l = length(n);
  return l > 0.0 ? n / l : vec3(0.0, 0.0, 1.0);
}
vec3 volOcta(vec2 e) {
  if (abs(e.x) + abs(e.y) > 1.5) return vec3(0.0);
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return n;
}
float volEpi(ivec3 c) { return max(0.0, texelFetch(uVolField, clamp(c, ivec3(0), uVolDims - 1), 0).r); }
/** A left-heart point taken onto the analytic mitral apparatus (volumeHeart.ts mitralWarpPoint, decision 374). */
vec3 volMitralWarp(vec3 r, vec3 h) {
  vec2 d = r.xy - uVolMvC.xy;
  float f = (atan(d.y, d.x) + PI) / (2.0 * PI) * float(${MITRAL_SECTORS}) - 0.5;
  float i0 = floor(f);
  float fr = f - i0;
  int a = int(mod(i0, float(${MITRAL_SECTORS})));
  int b = (a + 1) % ${MITRAL_SECTORS};
  vec4 sct = mix(uVolMv[a], uVolMv[b], fr);
  float r2 = min(1.0, dot(d, d) / (sct.x * sct.x));
  vec2 hingeZ = mix(uVolMvCentreZ, sct.yw, r2 * (2.0 - r2));
  float depth = r.z - hingeZ.x;
  float wt = depth <= uVolMvFade.x ? 1.0 : depth >= uVolMvFade.y ? 0.0 : (uVolMvFade.y - depth) / (uVolMvFade.y - uVolMvFade.x);
  vec3 q = vec3(uVolMvC.zw + d * (sct.z / sct.x), r.z + hingeZ.y - hingeZ.x);
  return wt * q + (1.0 - wt) * h;
}
/** A right-heart point taken onto the analytic tricuspid apparatus (volumeWarps.ts tricuspidWarpPoint, Ronda 80). */
vec3 volTricuspidWarp(vec3 r, vec3 h) {
  float depth = r.z - uVolTvCt.z;
  float wt = depth <= uVolTvFade.x ? 1.0 : depth >= uVolTvFade.y ? 0.0 : (uVolTvFade.y - depth) / (uVolTvFade.y - uVolTvFade.x);
  vec3 q = vec3(uVolTvAn.xy + (r.xy - uVolTvCt.xy) * uVolTvCt.w, uVolTvAn.z + (r.z - uVolTvCt.z));
  return wt * q + (1.0 - wt) * h;
}
/** The analytic heart's great vessels alone (greatVessels.ts classifyGreatVessels, decision 372). */
bool classifyGreatVessels(vec3 p, inout Sample s) {
  if (classifyAorticExtension(p, s)) return true;
  float d = pulmonaryTrunkDist(p);
  if (d < PA_WALL_CM) {
    s.segment = 0; s.scar = 0.0; s.membraneCm = 0.0;
    s.transmural = -1.0;
    setSample(s, d < 0.0 ? T_BLOOD : T_VESSEL, d < 0.0 ? d : -min(d, PA_WALL_CM - d), p - vec3(RVOT_BX, RVOT_BY, RVOT_BZ + PV_Z), p, 0.0, S_PA);
    return true;
  }
  // the lung keeps off the trunk and the mediastinal fat in front of it (decision 375)
  s.sdf = min(s.sdf, min(d - PA_WALL_CM, trunkFrontDist(p, pulmonaryTrunkEpiDist(p))));
  return false;
}

vec4 volReference(vec3 pH, bool leafletInterior) {
  if (uVolMotion != 1) return vec4(pH, 0.0);
  vec3 d = pH - uVolFO;
  vec4 b = volBackward(dot(d, uVolFX), dot(d, uVolFY), dot(d, uVolFZ), leafletInterior);
  return vec4(uVolFO + b.x * uVolFX + b.y * uVolFY + b.z * uVolFZ, -b.w);
}
bool classifyVolumeHeart(vec3 pH, inout Sample s) {
  s.segment = 0; s.scar = 0.0; s.membraneCm = 0.0;
  s.transmural = -1.0;
  vec3 pBody = vec3(pH.x - uVolSwingX, pH.y, pH.z);
  vec4 native = volReference(pBody, false);
  vec3 ref = native.xyz;
  float normalTwist = native.w;
  vec3 dr = ref - uVolFO;
  vec3 a = vec3(dot(dr, uVolFX), dot(dr, uVolFY), dot(dr, uVolFZ)) / uVolK;
  vec3 f = volGrid(a);
  ivec3 c = ivec3(floor(f));
  bool outside = any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, uVolDims));
  int l = outside ? 0 : int(texelFetch(uVolLabel, c, 0).r);
  vec4 fld = outside ? vec4(0.0) : texelFetch(uVolField, c, 0);
  if (uVolApparatus == 1 && uVolIvcOffset.w > 0.0 && (l==0 || l==uVolFatLabel || l==4 || l==17 || l==24)) {
    vec3 p = pH - uVolIvcOffset.xyz;
    vec3 a = vec3(IVC_AX, IVC_AY, IVC_AZ), b = vec3(IVC_BX, IVC_BY, IVC_BZ);
    float station = dot(p - a, normalize(b - a));
    float follow = 1.0 - volSmooth(${CT_IVC_OSTIUM_FOLLOW_CM}, ${CT_IVC_OSTIUM_FADE_CM}, station);
    p += follow * (ref - pH);
    float d = min(sdCapsule(p, a, b, IVC_R), sdCapsule(p, b, b + vec3(IVC_HEPATIC_X, IVC_HEPATIC_Y, IVC_HEPATIC_Z), IVC_R));
    if(classifyInferiorCava(p,d,s)) return true;
    if(l==17 || l==24) {s.sdf=0.12;return false;}
  }
  bool rootWall = uVolAoSeam == 1 && l == ${ROOT_WALL};
  float de = 0.0;
  if (l == 0) {
    // beyond the grid: its margin plus the way out to it; inside it, the distance beyond the epicardium
    vec3 o = max(max(vec3(0.0), -f), f - vec3(uVolDims));
    de = outside ? (volEpi(c) + length(o) * uVolVox) * uVolK : fld.r * uVolK;
  }
  if (l == 0 || rootWall) {
    s.sdf = l == 0 ? de - uVolPeri : FAR_FROM_HEART_CM;
    if (uVolApparatus == 1 && classifyGreatVessels(pH, s) &&
        (l == 0 || (s.structure == S_ASC_AO && s.tissue == T_BLOOD))) {
      if (rootWall) s.structure = S_AO_ROOT;
      return true;
    }
  }
  if (l == 0) {
    if (outside || de >= uVolPeri) {
      if (uVolApparatus == 0 || EFFUSION <= 0.0) return false;
      float column = posteriorColumnDistance(pH.x, pH.y, pH.z, COL_UX, COL_UY, COL_UZ, COL_AX, COL_AY, COL_AZ,
        COL_SX, COL_SY, COL_SZ, LA_PNX, LA_PNY, LA_PNZ);
      float par = parietalSdf(parietalSacDistance(pH.x,pH.y,pH.z),column);
      s.sdf = min(de,par)-uVolPeri;
      if (par >= uVolPeri) return false;
      vec3 d = pH-vec3(BOUND_CX,BOUND_CY,BOUND_CZ);
      vec3 n = d/max(length(d),1e-6);
      if (par < 0.0) setSample(s,T_FLUID,max(par,uVolPeri-de),n,pH,0.0,S_EFFUSION);
      else setSample(s,T_PERI,-min(par,uVolPeri-par),n,pH,0.0,S_PERI);
      return true;
    }
    vec3 g = vec3(
      volEpi(c + ivec3(1, 0, 0)) - volEpi(c - ivec3(1, 0, 0)),
      volEpi(c + ivec3(0, 1, 0)) - volEpi(c - ivec3(0, 1, 0)),
      volEpi(c + ivec3(0, 0, 1)) - volEpi(c - ivec3(0, 0, 1)));
    setSample(s, T_PERI, -min(de, uVolPeri - de), volToHeart(g, normalTwist), ref, 0.0, S_PERI);
    return true;
  }
  // the analytic leaflets and chords where the analytic heart has them now (decision 353); in the root over the CT's
  // annulus, the analytic cusps carried onto it (decision 373): one call of the classifier for both
  float tAo = dot(ref - uVolAoC, uVolAoN);
  bool aortic = uVolApparatus == 1 && l == uVolAoLabel && tAo >= uVolAoReach.x && tAo <= uVolAoReach.y;
  // in the trunk over the CT's pulmonary valve plane, the analytic pulmonary cusps (decision 375)
  float tPv = dot(ref - uVolPvC, uVolPvN);
  bool pulmonary = uVolApparatus == 1 && l == uVolPvLabel && tPv >= uVolAoReach.x && tPv <= uVolAoReach.y;
  if (aortic || pulmonary || (uVolApparatus == 1 && volHas(uVolHosts, l))) {
    Sample s2;
    s2.segment = 0; s2.scar = 0.0; s2.membraneCm = 0.0;
    s2.transmural = -1.0;
    // the mitral and tricuspid leaflets and their chords carried onto the CT's annuli
    vec3 qp = aortic ? uVolAoM * ref + uVolAoO
      : pulmonary ? uVolPvM * ref + uVolPvO
      : uVolMvOn == 1 && volHas(uVolLeftHosts, l) ? volMitralWarp(volReference(pBody, true).xyz, pH)
      : uVolTvOn == 1 && volHas(uVolRightHosts, l) ? volTricuspidWarp(ref, pH) : pH;
    if (classifyHeart(qp, s2) &&
        (aortic ? s2.structure == S_AV
                : pulmonary ? s2.structure == S_PV
                : (s2.structure == S_MV_ANT || s2.structure == S_MV_POST || s2.structure == S_TV || s2.structure == S_CHORDAE))) {
      s = s2;
      if (aortic || pulmonary) {
        vec3 n = transpose(aortic ? uVolAoM : uVolPvM) * s2.n;
        float scale = max(1e-6, length(n));
        s.n = n / scale;
        s.membraneCm /= scale;
      }
      return true;
    }
  }
  ivec2 ts = l == uVolFatLabel ? uVolFat : l < 64 ? uVolMap[l] : ivec2(-1, 0);
  if (ts.x < 0) { s.sdf = uVolPeri; return false; }
  int structure = ts.y;
  if (l == 1) {
    // the LV wall by its sector around the long axis, the apex beyond its share of the length
    float phi = dot(a.xy, a.xy) > 1e-12 ? atan(a.y, a.x) : 0.0;
    structure = a.z > uVolTwistProfile.w * uVolFar ? S_LV_APEX
      : abs(phi) < PI / 4.0 ? S_LV_LAT
      : abs(phi) > 3.0 * PI / 4.0 ? S_LV_SEPT
      : phi > 0.0 ? S_LV_ANT : S_LV_INF;
  }
  float calcium = structure == S_MV_ANN ? MITRAL_ANNULUS_CALCIUM_SHARE * MV_CALC : 0.0;
  vec3 rawN = volOcta(fld.ba);
  float dIfMm = fld.g;
  if (uVolSubVoxelSdf == 1 && dIfMm <= 2.1 * uVolVox) {
    float nLen = length(rawN);
    if (nLen > 1e-6) {
      vec3 delta = f - (vec3(c) + 0.5);
      float proj = dot(delta, rawN) / nLen;
      float fade = 1.0 - volSmooth(1.5 * uVolVox, 2.1 * uVolVox, dIfMm);
      dIfMm = max(0.0, dIfMm + fade * (dIfMm <= uVolVox ? -uVolVox * proj : uVolVox * proj));
    }
  }
  setSample(s, ts.x, -dIfMm * uVolK, volToHeart(rawN, normalTwist), ref, calcium, structure);
  if (l == 3) s.ctSeptalWeight = max(0.0, -fld.r);
  if (l == 1) {
    float z = a.z * uVolK;
    vec2 d = a.xy * uVolK - vec2(volSlice(z, 0), volSlice(z, 1));
    float angle = dot(d, d) > 1e-12 ? atan(d.y, d.x) : 0.0;
    float inner = volSector(z, angle, 5);
    float thickness = volSector(z, angle, 5 + uVolSectors) - inner;
    if (thickness > 0.0) {
      float depth = (length(d) - inner) / thickness;
      s.transmural = clamp(depth, 0.0, 1.0);
    }
    float levelFrac = clamp(z / max(uVolApicalRamp.x, 1.0), 0.0, 1.0);
    s.segment = int(lvSegmentCode(angle, levelFrac, RV_AZA, RV_AZP) + 0.5);
    float motion = lvMotionAt(angle, levelFrac);
    s.scar = clamp((0.5 - motion) / 0.4, 0.0, 1.0);
  }
  return true;
}
`;
