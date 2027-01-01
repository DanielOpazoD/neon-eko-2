import { PLEURAL_BISECTIONS, PLEURAL_NORMAL_RANGE_CM, PLEURAL_NORMAL_STEP_CM } from '../acoustic/pleuralBoundary';
import {
  STERNUM_DEPTH_FRACTION,
  STERNUM_HALF_WIDTH_CM,
  STERNUM_THICKNESS_CM,
  STERNOCOSTAL_RIM_CM,
  ANTERIOR_CORRIDOR_CM,
  ANTERIOR_CORRIDOR_BLEND_CM,
  ANTERIOR_CORRIDOR_FAT_BOOST_CM,
  DIAPHRAGM_THICKNESS_CM,
  DIAPHRAGM_CONTACT_BAND_CM,
  DIAPHRAGM_CONTACT_Z_CM,
  DIAPHRAGM_GRAD_STEP_CM,
  GASTRIC_FUNDUS_CENTER_CM,
  GASTRIC_FUNDUS_RADII_CM,
  PORTAL_TRIAD_CUFF_CM,
  PORTAL_TRIADS_CM,
  FASCIA_HALF_CM,
  FAT_FRACTION,
  PERICARDIAL_FAT_CM,
  SKIN_CM,
  COSTAL_BLEND_START_CM,
  COSTAL_BLEND_END_CM,
  COSTAL_LEFT_START_CM,
  COSTAL_LEFT_END_CM,
  PLEURAL_RECESS_MEDIAL_X_CM,
  PLEURAL_RECESS_LATERAL_X_CM,
  PLEURAL_RECESS_POSTERIOR_Y_CM,
  PLEURAL_RECESS_ANTERIOR_Y_CM,
  PLEURAL_RECESS_VENTRICULAR_FRACTION,
  PLEURAL_RECESS_APEX_START,
  PLEURAL_RECESS_APEX_END,
  PLEURAL_RECESS_DIAPHRAGM_CUTOFF,
  LIVER_LEFT_EXTENT_CM,
  DIAPHRAGM_MAP_N,
  DIAPHRAGM_MAP_NONE_CM,
  UNDERSIDE_FAT_CM,
  CARDIOPHRENIC_SUPPORT_CM,
  CARDIOPHRENIC_MEDIAL_BLEND_CM,
  CARDIOPHRENIC_DEPTH_BLEND_CM,
} from '@/simulator/anatomy/thoraxModel';

const f = (v: number): string => (Number.isInteger(v) ? `${v}.0` : `${v}`);

/** GLSL port of thoraxModel.ts (skinZ, isAnteriorLung, classifyThorax). */
export const GLSL_THORAX = /* glsl */ `
const float PERICARDIAL_FAT_CM = ${f(PERICARDIAL_FAT_CM)};
const float ANTERIOR_CORRIDOR_CM = ${f(ANTERIOR_CORRIDOR_CM)};
const float ANTERIOR_CORRIDOR_BLEND_CM = ${f(ANTERIOR_CORRIDOR_BLEND_CM)};
const float ANTERIOR_CORRIDOR_FAT_BOOST_CM = ${f(ANTERIOR_CORRIDOR_FAT_BOOST_CM)};
const float DIAPHRAGM_THICKNESS_CM = ${f(DIAPHRAGM_THICKNESS_CM)};
const float DIAPHRAGM_GRAD_STEP_CM = ${f(DIAPHRAGM_GRAD_STEP_CM)};
const vec3 GASTRIC_FUNDUS_CENTER_CM = vec3(${f(GASTRIC_FUNDUS_CENTER_CM.x)}, ${f(GASTRIC_FUNDUS_CENTER_CM.y)}, ${f(GASTRIC_FUNDUS_CENTER_CM.z)});
const vec3 GASTRIC_FUNDUS_RADII_CM = vec3(${f(GASTRIC_FUNDUS_RADII_CM.x)}, ${f(GASTRIC_FUNDUS_RADII_CM.y)}, ${f(GASTRIC_FUNDUS_RADII_CM.z)});
const float PORTAL_TRIAD_CUFF_CM = ${f(PORTAL_TRIAD_CUFF_CM)};
const vec3 PORTAL_TRIAD_A[${PORTAL_TRIADS_CM.length}] = vec3[${PORTAL_TRIADS_CM.length}](${PORTAL_TRIADS_CM.map((t) => `vec3(${f(t[0])}, ${f(t[1])}, ${f(t[2])})`).join(', ')});
const vec3 PORTAL_TRIAD_B[${PORTAL_TRIADS_CM.length}] = vec3[${PORTAL_TRIADS_CM.length}](${PORTAL_TRIADS_CM.map((t) => `vec3(${f(t[3])}, ${f(t[4])}, ${f(t[5])})`).join(', ')});
const float PORTAL_TRIAD_R[${PORTAL_TRIADS_CM.length}] = float[${PORTAL_TRIADS_CM.length}](${PORTAL_TRIADS_CM.map((t) => f(t[6])).join(', ')});
const float SKIN_CM = ${f(SKIN_CM)};
const float FAT_FRACTION = ${f(FAT_FRACTION)};
const float FASCIA_HALF_CM = ${f(FASCIA_HALF_CM)};
const int DM_N = ${DIAPHRAGM_MAP_N};
const float DM_NONE = ${f(DIAPHRAGM_MAP_NONE_CM)};
const float UNDERSIDE_FAT_CM = ${f(UNDERSIDE_FAT_CM)};
float skinZ(float x, float y) {
  float ax = min(abs(x) / TH_AW, 0.999);
  float inner = 1.0 - pow(ax, TH_N);
  float z = -TH_BDEPTH * (1.0 - pow(inner, 1.0 / TH_N));
  if (y > 8.0) z -= 0.12 * (y - 8.0) * (y - 8.0);
  if (y < -8.0) z -= TH_ABD * (-8.0 - y);
  return z;
}
// Curved anterior chest-wall outward normal (mirrors thoraxModel.ts skinNormal)
vec3 skinNormal(float x, float y) {
  float h = 0.05;
  float dzdx = (skinZ(x + h, y) - skinZ(x - h, y)) / (2.0 * h);
  float dzdy = (skinZ(x, y + h) - skinZ(x, y - h)) / (2.0 * h);
  return normalize(vec3(-dzdx, -dzdy, 1.0));
}
float liverDomeY(float x, float z) {
  float ex = (x + 2.0) / 7.0, ez = (z + 7.0) / 8.0;
  return -8.5 + 3.5 * max(0.0, 1.0 - ex * ex - ez * ez) + TH_DIAPH;
}
// the diaphragm under the right heart, bilinear in its grid (thoraxModel.ts diaphragmMapY, decision 229)
float diaphragmMapY(float x, float z) {
  float fx = x - DM_X0, fz = z - DM_Z0;
  float nm = float(DM_N - 1);
  if (!(fx >= 0.0 && fz >= 0.0 && fx < nm && fz < nm)) return DM_NONE;
  int i = int(floor(fx)), j = int(floor(fz));
  float u = fx - float(i), v = fz - float(j);
  int k = DM_H_BASE + j * DM_N + i;
  float a = P(k), b = P(k + 1), c = P(k + DM_N), d = P(k + DM_N + 1);
  return mix(mix(a, b, u), mix(c, d, u), v);
}
float cardiacDiaphragmY(float x, float z, float dome) {
  float contact = diaphragmMapY(x, z);
  if (contact <= dome || x <= ${f(COSTAL_LEFT_START_CM)}) return contact;
  float clearance = skinZ(x, contact) - z - TH_CHESTWALL;
  float lateral = smoothstep(${f(COSTAL_LEFT_START_CM)}, ${f(COSTAL_LEFT_END_CM)}, x);
  float fade = lateral * (1.0 - smoothstep(${f(COSTAL_BLEND_START_CM)}, ${f(COSTAL_BLEND_END_CM)}, clearance));
  return contact - fade * (contact - dome);
}
float diaphragmY(float x, float z) {
  float dome = liverDomeY(x, z);
  return max(dome, cardiacDiaphragmY(x, z, dome));
}
float leftPosteriorPleuralRecess(vec3 pH) {
  float axial = pH.z / LV_LEN;
  return smoothstep(${f(PLEURAL_RECESS_MEDIAL_X_CM)}, ${f(PLEURAL_RECESS_LATERAL_X_CM)}, pH.x)
    * (1.0 - smoothstep(${f(PLEURAL_RECESS_POSTERIOR_Y_CM)}, ${f(PLEURAL_RECESS_ANTERIOR_Y_CM)}, pH.y))
    * smoothstep(0.0, ${f(PLEURAL_RECESS_VENTRICULAR_FRACTION)}, axial)
    * (1.0 - smoothstep(${f(PLEURAL_RECESS_APEX_START)}, ${f(PLEURAL_RECESS_APEX_END)}, axial));
}
// src/simulator/anatomy/thoraxModel.ts: cruralSupport
float cruralSupport(float x, float y, float z) {
  float u = (x + 3.3) / 3.2;
  float v = (y + 7.5) / 5.2;
  float w = (z + 14.3) / 5.6;
  return 1.0 - u*u - v*v - w*w;
}
bool isUnderHeart(float x, float y, float z, float recess, float medialMargin, float insideDepth) {
  if (recess >= ${f(PLEURAL_RECESS_DIAPHRAGM_CUTOFF)}) return false;
  float dome = liverDomeY(x, z);
  float contact = cardiacDiaphragmY(x, z, dome);
  if (x > ${f(LIVER_LEFT_EXTENT_CM)} && y < max(dome, contact)) return false;
  float floorY = x <= ${f(LIVER_LEFT_EXTENT_CM)} && z > -14.0 ? max(dome, contact) : contact;
  float medial = smoothstep(0.0, ${f(CARDIOPHRENIC_MEDIAL_BLEND_CM)}, medialMargin);
  float anterior = 1.0 - smoothstep(${f(CARDIOPHRENIC_DEPTH_BLEND_CM[0])}, ${f(CARDIOPHRENIC_DEPTH_BLEND_CM[1])}, insideDepth);
  float fat = UNDERSIDE_FAT_CM + ${f(CARDIOPHRENIC_SUPPORT_CM)} * medial * anterior;
  return y < floorY + fat * (1.0 - recess);
}
float leftLungBorderX(float y) {
  float base = 2.4 + max(0.0, 3.5 - y) * 0.75;
  float wNotch = smoothstep(0.0, 3.0, 2.0 - y);
  float effExtra = max(0.0, TH_APICAL_NOTCH - 1.2) * smoothstep(-3.4, -1.8, y);
  return min(9.0, max(2.0, base)) - TH_LUNGSHIFT + (min(1.2, TH_APICAL_NOTCH) + effExtra) * wNotch;
}
float rightLungBorderX() { return -1.8 + TH_LUNGSHIFT * 0.3; }
// src/simulator/anatomy/thoraxModel.ts: rightPleuralTurn
float rightPleuralTurn(float y, float behindWall) {
  float inferior = smoothstep(0.55, 4.8, -y);
  return 0.18 * inferior * (1.0 - smoothstep(0.2, 2.8, behindWall));
}
float ribSpacingAt(float x) { return TH_RIBSP * (1.0 + 0.03 * abs(x)); }
float ribCenterY(float k, float x) { return TH_RIB2Y - (k - 2.0) * ribSpacingAt(x) + TH_RIBSLOPE * abs(x); }
float ribRadiusAt(float x) { return TH_RIBR * (1.0 - 0.45 * min(1.0, abs(x) / 8.0)); }

bool isAnteriorLung(vec3 p) {
  float depth = skinZ(p.x, p.y) - p.z;
  if (depth <= TH_CHESTWALL) return false;
  float border = leftLungBorderX(p.y);
  float thick = 0.0;
  if (p.x > border) {
    thick = min(5.0, (p.x - border) * 1.3 + 0.4);
  } else {
    float rb = rightLungBorderX() - rightPleuralTurn(p.y, depth - TH_CHESTWALL);
    if (p.x < rb) {
      thick = min(5.0, (rb - p.x) * 1.3 + 0.4);
    } else {
      return false;
    }
  }
  if (depth >= TH_CHESTWALL + thick) return false;
  if (p.x <= ${f(LIVER_LEFT_EXTENT_CM)} && p.z > -14.0 && p.y < diaphragmY(p.x, p.z)) return false;
  return true;
}

// src/simulator/anatomy/thoraxModel.ts: airwayDistance
float airwayDistance(float x, float y, float z) {
  vec3 p = vec3(x, y, z);
  return min(
    sdCapsule(p, vec3(-0.35, 10.5, -10.2), vec3(0.15, 3.75, -11.65), 0.78),
    sdCapsule(p, vec3(0.15, 3.75, -11.65), vec3(3.7, 1.2, -12.65), 0.47));
}

// heartDist: distance beyond the pericardial sac that classifyHeart leaves in s.sdf on a miss (decision 144)
bool classifyThorax(vec3 p, vec3 pH, out Sample s, float heartDist, float recess) {
  float x = p.x, y = p.y, z = p.z;
  float zs = skinZ(x, y);
  float depth = zs - z;
  s.m = p; s.extra = 0.0; s.n = vec3(0.0, 0.0, 1.0); s.transmural = -1.0; s.segment = 0; s.scar = 0.0; s.membraneCm = 0.0; s.isLaaWall = false;
  s.mineralFraction = 0.0; s.thinCm = 0.0;
  if (depth < 0.0) { s.tissue = T_NONE; s.structure = S_NONE; s.sdf = -depth; return false; }
  if (depth < SKIN_CM) { s.tissue = T_SKIN; s.structure = S_CHEST; s.sdf = -min(depth, SKIN_CM - depth); return true; }
  float T = TH_CHESTWALL;
  float sternalDepth = (depth - T * ${f(STERNUM_DEPTH_FRACTION)}) / ${f(STERNUM_THICKNESS_CM)};
  if (abs(x) < ${f(STERNUM_HALF_WIDTH_CM)} &&
      y > -5.0 && y < 9.5 && sternalDepth > 0.0 && sternalDepth < 1.0) {
    s.tissue = abs(x) > ${f(STERNUM_HALF_WIDTH_CM - STERNOCOSTAL_RIM_CM)} ? T_CART : T_BONE;
    s.structure = S_STERNUM; s.sdf = -0.3; return true;
  }
  if (abs(x) >= 1.6 && abs(x) < TH_AW * 0.95) {
    float kf = (TH_RIB2Y + TH_RIBSLOPE * abs(x) - y) / ribSpacingAt(x) + 2.0;
    float k = floor(kf + 0.5);
    if (k >= 2.0 && k <= 9.0) {
      float ry = ribCenterY(k, x);
      float rDepth = T * 0.7;
      float rr = ribRadiusAt(x);
      float dy = y - ry, dd = depth - rDepth;
      float dist = sqrt(dy * dy + dd * dd) - rr;
      if (dist < 0.0) {
        s.tissue = abs(x) < 5.0 ? T_CART : T_BONE; s.structure = S_RIB; s.sdf = dist;
        s.n = vec3(0.0, dy / (rr + 1e-6), -dd / (rr + 1e-6));
        return true;
      }
    }
  }
  if (depth < T) {
    // skin, subcutaneous fat, the superficial fascia as a thin coherent sheet, muscle (decision 144)
    float fasciaDepth = T * FAT_FRACTION;
    if (abs(depth - fasciaDepth) < FASCIA_HALF_CM) { s.tissue = T_FIBROUS; s.structure = S_CHEST; s.sdf = -(FASCIA_HALF_CM - abs(depth - fasciaDepth)); return true; }
    s.tissue = depth < fasciaDepth ? T_FAT : T_MUSCLE; s.structure = S_CHEST;
    s.sdf = depth < fasciaDepth ? -min(depth - SKIN_CM, fasciaDepth - FASCIA_HALF_CM - depth) : -min(depth - fasciaDepth - FASCIA_HALF_CM, T - depth);
    return true;
  }
  if (recess < ${f(PLEURAL_RECESS_DIAPHRAGM_CUTOFF)} && x <= ${f(LIVER_LEFT_EXTENT_CM)}) {
    float yDome = diaphragmY(x, z);
    if (y < yDome && z > -14.0) {
      float dDome = yDome - y;
      float dSurf = dDome;
      if (heartDist > 1e-4) {
        float contact = smoothstep(${f(DIAPHRAGM_CONTACT_Z_CM[0])}, ${f(DIAPHRAGM_CONTACT_Z_CM[1])}, z) *
          (1.0 - smoothstep(${f(DIAPHRAGM_CONTACT_BAND_CM[0])}, ${f(DIAPHRAGM_CONTACT_BAND_CM[1])}, dDome));
        dSurf = min(dDome, heartDist + DIAPHRAGM_THICKNESS_CM * (1.0 - contact));
      }
      bool fibrous = dSurf < DIAPHRAGM_THICKNESS_CM;
      vec3 gastric = (vec3(x, y - TH_DIAPH, z) - GASTRIC_FUNDUS_CENTER_CM) / GASTRIC_FUNDUS_RADII_CM;
      bool fundus = !fibrous && dot(gastric, gastric) < 1.0;
      if (!fibrous && !fundus && x >= -3.6 && x <= 3.7 && z >= -7.6 && z <= -2.9) {
        float yl = y - TH_DIAPH;
        if (yl >= -11.7 && yl <= -6.3) {
          float bestD = PORTAL_TRIAD_CUFF_CM;
          vec3 bestN = vec3(0.0, 1.0, 0.0);
          vec3 pl = vec3(x, yl, z);
          for (int i = 0; i < ${PORTAL_TRIADS_CM.length}; i++) {
            vec3 ba = PORTAL_TRIAD_B[i] - PORTAL_TRIAD_A[i];
            vec3 pa = pl - PORTAL_TRIAD_A[i];
            float bb = dot(ba, ba);
            float h = bb > 0.0 ? clamp(dot(pa, ba) / bb, 0.0, 1.0) : 0.0;
            vec3 rv = pa - ba * h;
            float len = length(rv);
            float d = len - PORTAL_TRIAD_R[i];
            if (d < bestD) {
              bestD = d;
              bestN = len > 1e-6 ? rv / len : vec3(0.0, 1.0, 0.0);
            }
          }
          if (bestD < PORTAL_TRIAD_CUFF_CM) {
            s.m.y = y - TH_DIAPH_DY;
            s.structure = S_LIVER;
            s.n = bestN;
            if (bestD < 0.0) {
              s.tissue = T_BLOOD;
              s.sdf = bestD;
            } else {
              s.tissue = T_FIBROUS;
              s.sdf = -min(bestD, PORTAL_TRIAD_CUFF_CM - bestD);
            }
            return true;
          }
        }
      }
      s.tissue = fibrous ? T_FIBROUS : (fundus ? T_LUNG : T_LIVER); s.structure = fibrous ? S_DIAPH : (fundus ? S_STOMACH : S_LIVER); s.sdf = fibrous ? -min(dSurf, DIAPHRAGM_THICKNESS_CM - dSurf) : -1.0;
      if (fibrous) {
        float dh = DIAPHRAGM_GRAD_STEP_CM;
        vec3 g = vec3(
          -(diaphragmY(x + dh, z) - yDome) + (diaphragmY(x - dh, z) - yDome),
          2.0 * dh,
          -(diaphragmY(x, z + dh) - yDome) + (diaphragmY(x, z - dh) - yDome)
        ) / (2.0 * dh);
        if (dSurf < dDome) {
          int face = EFFUSION > 0.0 ? FACE_PAR : FACE_EPI;
          vec3 heartG = atrialSacGradient(pH - vec3(SWING_X, 0.0, 0.0), face, FAR_FROM_HEART_CM) / (4.0 * SURFACE_STEP_CM);
          vec3 sacG = heartG.x * vec3(HF_EXX, HF_EXY, HF_EXZ) + heartG.y * vec3(HF_EYX, HF_EYY, HF_EYZ)
            + heartG.z * vec3(HF_EZX, HF_EZY, HF_EZZ);
          float wd = DIAPHRAGM_THICKNESS_CM * smoothstep(${f(DIAPHRAGM_CONTACT_Z_CM[0])}, ${f(DIAPHRAGM_CONTACT_Z_CM[1])}, z)
            * contactSlope(${f(DIAPHRAGM_CONTACT_BAND_CM[0])}, ${f(DIAPHRAGM_CONTACT_BAND_CM[1])}, dDome);
          float wz = DIAPHRAGM_THICKNESS_CM * (1.0 - smoothstep(${f(DIAPHRAGM_CONTACT_BAND_CM[0])}, ${f(DIAPHRAGM_CONTACT_BAND_CM[1])}, dDome))
            * contactSlope(${f(DIAPHRAGM_CONTACT_Z_CM[0])}, ${f(DIAPHRAGM_CONTACT_Z_CM[1])}, z);
          if (dot(sacG, sacG) > 1e-10) g = wd * g + vec3(0.0, 0.0, wz) - sacG;
        }
        s.n = (dSurf < DIAPHRAGM_THICKNESS_CM - dSurf ? 1.0 : -1.0) * surfaceUnit(g, vec3(0.0, 1.0, 0.0));
      } else {
        s.n = vec3(0.0, 1.0, 0.0);
      }
      if (!fundus) s.m.y = y - TH_DIAPH_DY;
      return true;
    }
  }
  float posteriorMd = posteriorMediastinumDistance(x, y, z - TH_COL_SHIFT);
  float superiorMd = superiorMediastinumDistance(x, y, z - TH_COL_SHIFT);
  bool outsideMediastinum = min(posteriorMd, superiorMd) > 0.0;
  if (y <= TH_DA_TOP) {
    float ra = DESC_AORTA_R * TH_DA_SCALE;
    float dx = x - DESC_AORTA_X, dz = z - DESC_AORTA_Z - TH_COL_SHIFT;
    float rho = sqrt(dx * dx + dz * dz);
    float d = rho - ra;
    if (d < 0.0) { s.tissue = T_BLOOD; s.structure = S_DESC_AO; s.sdf = d; s.n = vec3(dx / ra, 0.0, dz / ra); return true; }
    if (d < DESC_AORTA_WALL) {
      s.tissue = T_VESSEL; s.structure = S_DESC_AO; s.sdf = -min(d, DESC_AORTA_WALL - d);
      s.n = vec3(dx, 0.0, dz) * ((d < DESC_AORTA_WALL - d ? -1.0 : 1.0) / rho);
      return true;
    }
  }
  if (!outsideMediastinum) {
    float dx = x, dz = z - SPINE_Z - TH_COL_SHIFT;
    float d = sqrt(dx * dx + dz * dz) - SPINE_R;
    if (d < 0.0) { s.tissue = T_SPINE; s.structure = S_SPINE; s.sdf = d; return true; }
    float ex = (x - ESOPHAGUS_X) / ESOPHAGUS_RX, ez = (z - ESOPHAGUS_Z - TH_COL_SHIFT) / ESOPHAGUS_RZ;
    float e = sqrt(ex * ex + ez * ez);
    if (e < 1.0) {
      s.tissue = T_MUSCLE; s.structure = S_ESOPH;
      s.sdf = (e - 1.0) * ESOPHAGUS_RZ;
      vec2 gr = vec2(ex / ESOPHAGUS_RX, ez / ESOPHAGUS_RZ);
      float gl = length(gr);
      s.n = gl > 0.0 ? vec3(gr.x / gl, 0.0, gr.y / gl) : vec3(0.0, 0.0, 1.0);
      return true;
    }
  }
  if (x < 0.0 && y < -2.0 && z - TH_COL_SHIFT < -8.0 &&
      cruralSupport(x, y - TH_DIAPH_DY, z - TH_COL_SHIFT) > 0.0) {
    s.tissue = T_FAT; s.structure = S_NONE; s.sdf = -1.0; s.m.y = y - TH_DIAPH_DY;
    return true;
  }
  float medialMargin = min(leftLungBorderX(y) - x, x - rightLungBorderX() + rightPleuralTurn(y, depth - T));
  float anteriorCorridor = x < 0.5 && y > 3.8 && heartDist > 1.0 ? 0.4 : ANTERIOR_CORRIDOR_CM;
  float corridorEnd = T + anteriorCorridor;
  float corridorFade = smoothstep(0.0, 1.5, x) * smoothstep(-2.5, -1.0, y) * (1.0 - smoothstep(corridorEnd, corridorEnd + ANTERIOR_CORRIDOR_BLEND_CM, depth));
  float basalPad = 0.03 * smoothstep(0.2, 1.6, y) * smoothstep(6.0, 8.0, depth - T) *
    (1.0 - smoothstep(3.0, 4.2, y));
  bool aroundHeart = depth > corridorEnd &&
    heartDist > (PERICARDIAL_FAT_CM + ANTERIOR_CORRIDOR_FAT_BOOST_CM * corridorFade + basalPad) * (1.0 - recess);
  bool preAorticFat =
    (y > 3.12 && y < 4.5 && z - TH_COL_SHIFT > -6.75 && z - TH_COL_SHIFT < -3.6 &&
      x > -0.85 && x < 2.1 && heartDist < 1.2) ||
    (y > 2.30 && y < 3.65 && z - TH_COL_SHIFT > -7.85 && z - TH_COL_SHIFT < -3.6 &&
      x > -0.22 && x < 2.1 && heartDist < 1.4);
  bool airway = superiorMd < 0.0 && y > 2.2 && z - TH_COL_SHIFT < -9.0 && airwayDistance(x, y, z - TH_COL_SHIFT) < 0.0;
  if (airway || (!preAorticFat && (medialMargin < 0.0 || aroundHeart) && outsideMediastinum &&
      !isUnderHeart(x, y, z, recess, medialMargin, depth - T))) { s.tissue = T_LUNG; s.structure = S_LUNG; s.sdf = -1.0; s.n = vec3(0.0, 0.0, 1.0); return true; }
  // the soft tissue left, named by region (thoraxModel.ts): the mediastinum proper, or the pericardial fat
  s.tissue = T_FAT; s.structure = outsideMediastinum ? S_PERI_FAT : (superiorMd < posteriorMd ? S_SUP_MEDIAST : S_POST_MEDIAST); s.sdf = -1.0;
  return true;
}
`;

/** Only linked into the one-texel-per-ray program. Use the same heart miss distance,
 * effusion cap and thorax classifier as the central plane. */
export const GLSL_PLEURAL_RANGE = /* glsl */ `
bool lungAt(vec3 p) {
  if (isAnteriorLung(p)) return true;
  vec3 d = p - vec3(HF_OX, HF_OY, HF_OZ);
  vec3 h = vec3(dot(d, vec3(HF_EXX, HF_EXY, HF_EXZ)), dot(d, vec3(HF_EYX, HF_EYY, HF_EYZ)),
    dot(d, vec3(HF_EZX, HF_EZY, HF_EZZ)));
  Sample s;
  if (classifyHeart(h, s)) {
    if (EFFUSION <= 0.0 || (s.structure != S_EFFUSION && s.structure != S_PERI)) return false;
    float gap = TH_CHESTWALL * EFFUSION_CHEST_WALL_SHARE - (skinZ(p.x, p.y) - p.z) * skinNormal(p.x, p.y).z;
    if (gap <= 0.0) return false;
    s.sdf = gap;
  }
  float heartDist = s.sdf;
  return classifyThorax(p, h, s, heartDist, leftPosteriorPleuralRecess(h)) && s.tissue == T_LUNG;
}

vec2 pleuralIntersection(vec3 origin, vec3 dir, vec3 lateral, vec3 elevation, float r, float dr) {
  const float h = ${f(PLEURAL_NORMAL_STEP_CM)}, d = ${f(PLEURAL_NORMAL_RANGE_CM)};
  float rp = r;
  vec4 side = vec4(0.0);
  // One classifier call site. First locate the centre, then bracket the same
  // interface on four parallel rays in a small transverse neighbourhood.
  for (int j = 0; j < 5; j++) {
    float hi = j == 0 ? r : rp + d;
    float lo = max(0.0, hi - (j == 0 ? dr : 2.0 * d));
    vec3 offset = j == 0 ? vec3(0.0) : (j <= 2 ? lateral : elevation) * (j % 2 == 1 ? h : -h);
    for (int i = 0; i < ${PLEURAL_BISECTIONS}; i++) {
      float mid = 0.5 * (lo + hi);
      if (lungAt(origin + dir * mid + offset)) hi = mid;
      else lo = mid;
    }
    if (j == 0) rp = 0.5 * (lo + hi);
    else side[j - 1] = 0.5 * (lo + hi);
  }
  return vec2(rp, pleuralNormalCos(side.x - side.y, side.z - side.w, 2.0 * h));
}
`;
