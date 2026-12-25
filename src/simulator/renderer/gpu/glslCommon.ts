import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { paramDefinesGlsl } from './paramLayout';
import { acousticDefinesGlsl } from '../acoustic/acoustics';
import { ENVELOPE_NORM, psfDefinesGlsl } from '../acoustic/psf';
import { GLSL_GENERATED } from './glslGenerated';
import {
  LA_BASE_BOUND_READ_CM,
  LA_BASE_FLARE,
  LA_BASE_FLARE_RELEASE_CM,
  LA_BASE_SHELF_CM,
  LA_BASE_SHELF_FULL_CM,
  LA_BASE_SHELF_RISE_CM,
  LA_LATERAL_WALL_BLEND_CM,
  LA_LATERAL_WALL_BLEND_MIN_CM,
  LA_LATERAL_WALL_FRONT_CM,
  LA_LATERAL_WALL_FRONT_FREE_CM,
  LA_LATERAL_WALL_FRONT_RAMP_CM,
  LA_LATERAL_WALL_HALF_AP_CM,
  LA_LATERAL_WALL_HOLD,
  IAS_MUSCULAR_CM,
  IAS_FOSSA_CM,
  IAS_FOSSA_REF_CM,
  IAS_FOSSA_EDGE_FROM,
  IAS_FOSSA_EDGE_TO,
  IAS_BOW_CM,
  IAS_BOW_REACH,
  IAS_FOSSA_DESCENT_SHARE,
  LA_LATERAL_WALL_ROUND_CM,
  LA_LATERAL_WALL_TOP,
  LA_SHELF_COS_FROM,
  LA_SHELF_COS_FULL,
  LA_ROOT_HOLD_FAR_CM,
  LA_ROOT_HOLD_NEAR_CM,
  LA_ROOT_HOLD_SEPTAL_CM,
  LA_ROOT_HOLD_T_FADE_CM,
  LA_ROOT_HOLD_T_MAX_CM,
  LA_BASE_SECTION_SLACK_CM,
  LA_SEPTAL_TAPER_CM,
} from '@/simulator/anatomy/laGeometry';
import {
  DESC_AORTA_MAX_OUTER_R,
  DESC_AORTA_R,
  DESC_AORTA_SLEEVE,
  DESC_AORTA_SLEEVE_REACH,
  DESC_AORTA_WALL,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  EFFUSION_CHEST_WALL_SHARE,
  ESOPHAGUS_MUCOSA,
  ESOPHAGUS_RX,
  ESOPHAGUS_RZ,
  ESOPHAGUS_X,
  ESOPHAGUS_Z,
  POSTERIOR_MEDIASTINUM_Z,
  SUPERIOR_MEDIASTINUM_FROM_Y,
  SUPERIOR_MEDIASTINUM_RISE_CM,
  SUPERIOR_MEDIASTINUM_FADE_FROM_Y,
  SUPERIOR_MEDIASTINUM_FADE_CM,
  SPINE_R,
  SPINE_Z,
} from '@/simulator/anatomy/thoraxModel';
import {
  RV_BODY_RADIAL_CONTRACTION,
  RV_INFUNDIBULAR_RADIAL_CONTRACTION,
  RV_INFLOW_REACH_CM,
  RV_HINGE_CM,
  RV_HINGE_PLATEAU_CM,
  RV_HINGE_FADE_RAD,
} from '@/simulator/anatomy/rv';
import { TV_SYSTOLIC_SHORTENING } from '@/simulator/anatomy/valveSkirt';
import { AORTIC_ROOT_WALL_CM, AV_COAPT_HALF } from '@/simulator/anatomy/aorticValve';
import { RAA_BOOSTER_GAIN, RAA_PASSIVE_SHARE } from '@/simulator/anatomy/classify/atria';
import { PAP_MURAL_FILLET_CM } from '@/simulator/anatomy/classify/leftVentricle';
import {
  LA_WALL_ANALYTIC_CM,
  LA_WALL_CM,
  RA_WALL_ANALYTIC_CM,
  RA_WALL_CM,
  LAA_WALL_CM,
  PARIETAL_COLUMN_BLEND_CM,
  PERICARDIUM_CM,
  PA_ANTERIOR_FAT_CM,
  LV_SAC_ABOVE_HINGE_CM,
  LV_SAC_ROOT_KEEP_CM,
  AV_GROOVE_BLEND_CM,
  AV_GROOVE_BLEND_TOP_CM,
  AV_GROOVE_BLEND_FADE_CM,
  AV_GROOVE_BLEND_MIN_CM,
} from '@/simulator/anatomy/classify/pericardium';
import { LV_NECK_ZETA } from '@/simulator/anatomy/lvShape';
import {
  SEPTAL_CREST_AZ,
  SEPTAL_CREST_HALF_WIDTH,
  SEPTAL_CREST_Z_CM,
} from '@/simulator/anatomy/lvWall';

const gf = (v: number): string => (Number.isInteger(v) ? `${v}.0` : `${v}`);

/** GLSL defines for the tissue and structure ids used by the shaders (kept in sync with tissue.ts). */
export function enumDefinesGlsl(): string {
  const T: Record<string, number> = {
    T_NONE: Tissue.None,
    T_BLOOD: Tissue.Blood,
    T_MYO: Tissue.Myocardium,
    T_VALVE: Tissue.Valve,
    T_PERI: Tissue.Pericardium,
    T_FAT: Tissue.Fat,
    T_MUSCLE: Tissue.Muscle,
    T_BONE: Tissue.Bone,
    T_CART: Tissue.Cartilage,
    T_LUNG: Tissue.Lung,
    T_FLUID: Tissue.Fluid,
    T_VESSEL: Tissue.VesselWall,
    T_CALC: Tissue.Calcium,
    T_SKIN: Tissue.Skin,
    T_LIVER: Tissue.Liver,
    T_SPINE: Tissue.Spine,
    T_FIBROUS: Tissue.Fibrous,
    T_CHORDAE: Tissue.Chordae,
  };
  const S: Record<string, number> = {
    S_NONE: Structure.None,
    S_LV_CAV: Structure.LvCavity,
    S_LV_SEPT: Structure.LvWallSeptal,
    S_LV_LAT: Structure.LvWallLateral,
    S_LV_ANT: Structure.LvWallAnterior,
    S_LV_INF: Structure.LvWallInferior,
    S_LV_APEX: Structure.LvApex,
    S_PAP: Structure.PapillaryMuscle,
    S_RV_CAV: Structure.RvCavity,
    S_RV_WALL: Structure.RvWall,
    S_RVOT: Structure.Rvot,
    S_LA_CAV: Structure.LaCavity,
    S_LA_WALL: Structure.LaWall,
    S_RA_CAV: Structure.RaCavity,
    S_RA_WALL: Structure.RaWall,
    S_MV_ANT: Structure.MitralAnterior,
    S_MV_POST: Structure.MitralPosterior,
    S_TV: Structure.TricuspidValve,
    S_AV: Structure.AorticValve,
    S_AO_ROOT: Structure.AorticRoot,
    S_ASC_AO: Structure.AscendingAorta,
    S_AO_ARCH: Structure.AorticArch,
    S_BCA: Structure.BrachiocephalicArtery,
    S_LCCA: Structure.LeftCommonCarotid,
    S_LSA: Structure.LeftSubclavian,
    S_LVOT: Structure.Lvot,
    S_PV: Structure.PulmonaryValve,
    S_IAS: Structure.InteratrialSeptum,
    S_MV_ANN: Structure.MitralAnnulus,
    S_TV_ANN: Structure.TricuspidAnnulus,
    S_CHORDAE: Structure.Chordae,
    S_PERI: Structure.Pericardium,
    S_EFFUSION: Structure.PericardialEffusion,
    S_MOD_BAND: Structure.ModeratorBand,
    S_LAA: Structure.LaAppendage,
    S_RAA: Structure.RaAppendage,
    S_AM_CURTAIN: Structure.AortomitralCurtain,
    S_ESOPH: Structure.Esophagus,
    S_POST_MEDIAST: Structure.PosteriorMediastinum,
    S_SUP_MEDIAST: Structure.SuperiorMediastinum,
    S_PERI_FAT: Structure.PericardialFat,
    S_PVEIN: Structure.PulmonaryVein,
    S_CS: Structure.CoronarySinus,
    S_PA: Structure.PulmonaryArtery,
    S_RV_PAP: Structure.RvPapillary,
    S_SVC: Structure.Svc,
    S_IVC: Structure.Ivc,
    S_HV: Structure.HepaticVein,
    S_DIAPH: Structure.Diaphragm,
    S_EPI_FAT: Structure.EpicardialFat,
    S_CHEST: Structure.ChestWall,
    S_STERNUM: Structure.Sternum,
    S_RIB: Structure.Rib,
    S_LIVER: Structure.Liver,
    S_STOMACH: Structure.Stomach,
    S_SPINE: Structure.Spine,
    S_DESC_AO: Structure.DescendingAorta,
    S_LUNG: Structure.Lung,
  };
  return [...Object.entries(T), ...Object.entries(S)]
    .map(([k, v]) => `#define ${k} ${v}`)
    .join('\n');
}

/** Lightweight preamble for passes (L, C, D) that only read packed parameters/defines without SDFs or anatomy mirrors. */
export const GLSL_PREAMBLE = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler3D;
precision highp sampler2D; // float textures (compensation, envelope) need full precision on GPUs that honour lowp
uniform sampler2D uParams;   // RGBA32F, 4 floats per texel
uniform sampler3D uNoise;    // RGBA8 128^3: latA, latB, latC, wallNoise
float P(int i) { return texelFetch(uParams, ivec2(i >> 2, 0), 0)[i & 3]; }
${paramDefinesGlsl()}
${enumDefinesGlsl()}
${acousticDefinesGlsl(ENVELOPE_NORM)}
${psfDefinesGlsl()}
`;

/** Shared GLSL: parameter access, lattice noise, signed-distance primitives. */
export const GLSL_COMMON = /* glsl */ `${GLSL_PREAMBLE}
const float PI = 3.14159265358979;
const float TWO_PI = 6.28318530717959;
// descending aorta (thoraxModel.ts, decision 213): read by the generated mediastinumDistance and by the thorax block
const float DESC_AORTA_X = ${gf(DESC_AORTA_X)};
const float DESC_AORTA_Z = ${gf(DESC_AORTA_Z)};
const float DESC_AORTA_R = ${gf(DESC_AORTA_R)};
const float DESC_AORTA_WALL = ${gf(DESC_AORTA_WALL)};
const float DESC_AORTA_SLEEVE = ${gf(DESC_AORTA_SLEEVE)};
const float DESC_AORTA_SLEEVE_REACH = ${gf(DESC_AORTA_SLEEVE_REACH)};
const float DESC_AORTA_MAX_OUTER_R = ${gf(DESC_AORTA_MAX_OUTER_R)};
// left atrial and pericardial layers against the posterior column (classify/pericardium.ts, decision 273)
const float LA_WALL_CM = ${gf(LA_WALL_CM)};
const float LA_WALL_ANALYTIC_CM = ${gf(LA_WALL_ANALYTIC_CM)};
const float RA_WALL_CM = ${gf(RA_WALL_CM)};
const float RA_WALL_ANALYTIC_CM = ${gf(RA_WALL_ANALYTIC_CM)};
const float LAA_WALL_CM = ${gf(LAA_WALL_CM)};
// the right atrial appendage's own emptying (decision 389): read by the generated appendageScale
const float RAA_PASSIVE_SHARE = ${gf(RAA_PASSIVE_SHARE)};
const float RAA_BOOSTER_GAIN = ${gf(RAA_BOOSTER_GAIN)};
const float PERICARDIUM_CM = ${gf(PERICARDIUM_CM)};
const float EFFUSION_CHEST_WALL_SHARE = ${gf(EFFUSION_CHEST_WALL_SHARE)};
const float PA_ANTERIOR_FAT_CM = ${gf(PA_ANTERIOR_FAT_CM)};
// the left ventricle's epicardium ends at its base for the sac (decision 380)
const float LV_SAC_ABOVE_HINGE_CM = ${gf(LV_SAC_ABOVE_HINGE_CM)};
const float LV_SAC_ROOT_KEEP_CM = ${gf(LV_SAC_ROOT_KEEP_CM)};
// the atrioventricular groove's blend narrows above the groove (decision 387): read by the generated avGrooveBlend
const float AV_GROOVE_BLEND_CM = ${gf(AV_GROOVE_BLEND_CM)};
const float AV_GROOVE_BLEND_TOP_CM = ${gf(AV_GROOVE_BLEND_TOP_CM)};
const float AV_GROOVE_BLEND_FADE_CM = ${gf(AV_GROOVE_BLEND_FADE_CM)};
const float AV_GROOVE_BLEND_MIN_CM = ${gf(AV_GROOVE_BLEND_MIN_CM)};
// vertebral body, esophagus and posterior mediastinum (thoraxModel.ts)
const float SPINE_Z = ${gf(SPINE_Z)};
const float SPINE_R = ${gf(SPINE_R)};
const float ESOPHAGUS_X = ${gf(ESOPHAGUS_X)};
const float ESOPHAGUS_Z = ${gf(ESOPHAGUS_Z)};
const float ESOPHAGUS_RX = ${gf(ESOPHAGUS_RX)};
const float ESOPHAGUS_RZ = ${gf(ESOPHAGUS_RZ)};
const float ESOPHAGUS_MUCOSA = ${gf(ESOPHAGUS_MUCOSA)};
const float POSTERIOR_MEDIASTINUM_Z = ${gf(POSTERIOR_MEDIASTINUM_Z)};
const float SUPERIOR_MEDIASTINUM_FROM_Y = ${gf(SUPERIOR_MEDIASTINUM_FROM_Y)};
const float SUPERIOR_MEDIASTINUM_RISE_CM = ${gf(SUPERIOR_MEDIASTINUM_RISE_CM)};
const float SUPERIOR_MEDIASTINUM_FADE_FROM_Y = ${gf(SUPERIOR_MEDIASTINUM_FADE_FROM_Y)};
const float SUPERIOR_MEDIASTINUM_FADE_CM = ${gf(SUPERIOR_MEDIASTINUM_FADE_CM)};
// right ventricular body & infundibular radial contraction (rv.ts): read by the generated rvRadialContraction
const float RV_INFUNDIBULAR_RADIAL_CONTRACTION = ${gf(RV_INFUNDIBULAR_RADIAL_CONTRACTION)};
const float RV_BODY_RADIAL_CONTRACTION = ${gf(RV_BODY_RADIAL_CONTRACTION)};
// free wall hung from the tricuspid annulus and reach of the inflow column (rv.ts, decision 243)
const float RV_HINGE_PLATEAU_CM = ${gf(RV_HINGE_PLATEAU_CM)};
const float RV_HINGE_CM = ${gf(RV_HINGE_CM)};
const float RV_HINGE_FADE_RAD = ${gf(RV_HINGE_FADE_RAD)};
const float TV_SYSTOLIC_SHORTENING = ${gf(TV_SYSTOLIC_SHORTENING)};
const float AV_COAPT_HALF = ${gf(AV_COAPT_HALF)};
const float PAP_MURAL_FILLET_CM = ${gf(PAP_MURAL_FILLET_CM)};
const float PARIETAL_COLUMN_BLEND_CM = ${gf(PARIETAL_COLUMN_BLEND_CM)};
const float LA_SEPTAL_TAPER_CM = ${gf(LA_SEPTAL_TAPER_CM)};
const float LA_BASE_FLARE = ${gf(LA_BASE_FLARE)};
const float LA_BASE_SHELF_CM = ${gf(LA_BASE_SHELF_CM)};
const float LA_BASE_FLARE_RELEASE_CM = ${gf(LA_BASE_FLARE_RELEASE_CM)};
const float LA_BASE_SHELF_RISE_CM = ${gf(LA_BASE_SHELF_RISE_CM)};
const float LA_BASE_SHELF_FULL_CM = ${gf(LA_BASE_SHELF_FULL_CM)};
const float LA_SHELF_COS_FULL = ${gf(LA_SHELF_COS_FULL)};
const float LA_SHELF_COS_FROM = ${gf(LA_SHELF_COS_FROM)};
const float LA_LATERAL_WALL_HALF_AP_CM = ${gf(LA_LATERAL_WALL_HALF_AP_CM)};
const float LA_LATERAL_WALL_FRONT_CM = ${gf(LA_LATERAL_WALL_FRONT_CM)};
const float LA_LATERAL_WALL_FRONT_FREE_CM = ${gf(LA_LATERAL_WALL_FRONT_FREE_CM)};
const float LA_LATERAL_WALL_FRONT_RAMP_CM = ${gf(LA_LATERAL_WALL_FRONT_RAMP_CM)};
const float LA_LATERAL_WALL_HOLD = ${gf(LA_LATERAL_WALL_HOLD)};
const float IAS_MUSCULAR_CM = ${gf(IAS_MUSCULAR_CM)};
const float IAS_FOSSA_CM = ${gf(IAS_FOSSA_CM)};
const float IAS_FOSSA_REF_CM = ${gf(IAS_FOSSA_REF_CM)};
const float IAS_FOSSA_EDGE_FROM = ${gf(IAS_FOSSA_EDGE_FROM)};
const float IAS_FOSSA_EDGE_TO = ${gf(IAS_FOSSA_EDGE_TO)};
const float IAS_BOW_CM = ${gf(IAS_BOW_CM)};
const float IAS_BOW_REACH = ${gf(IAS_BOW_REACH)};
const float IAS_FOSSA_DESCENT_SHARE = ${gf(IAS_FOSSA_DESCENT_SHARE)};
const float LA_LATERAL_WALL_TOP = ${gf(LA_LATERAL_WALL_TOP)};
const float LA_LATERAL_WALL_ROUND_CM = ${gf(LA_LATERAL_WALL_ROUND_CM)};
const float LA_LATERAL_WALL_BLEND_CM = ${gf(LA_LATERAL_WALL_BLEND_CM)};
const float LA_LATERAL_WALL_BLEND_MIN_CM = ${gf(LA_LATERAL_WALL_BLEND_MIN_CM)};
const float LA_ROOT_HOLD_NEAR_CM = ${gf(LA_ROOT_HOLD_NEAR_CM)};
const float LA_ROOT_HOLD_FAR_CM = ${gf(LA_ROOT_HOLD_FAR_CM)};
const float LA_ROOT_HOLD_T_MAX_CM = ${gf(LA_ROOT_HOLD_T_MAX_CM)};
const float LA_ROOT_HOLD_T_FADE_CM = ${gf(LA_ROOT_HOLD_T_FADE_CM)};
const float LA_ROOT_HOLD_SEPTAL_CM = ${gf(LA_ROOT_HOLD_SEPTAL_CM)};
const float AORTIC_ROOT_WALL_CM = ${gf(AORTIC_ROOT_WALL_CM)};
const float LA_BASE_BOUND_READ_CM = ${gf(LA_BASE_BOUND_READ_CM)};
const float LA_BASE_SECTION_SLACK_CM = ${gf(LA_BASE_SECTION_SLACK_CM)};
const float RV_INFLOW_REACH_CM = ${gf(RV_INFLOW_REACH_CM)};
// septal crest (lvWall.ts, decision 223): read by the generated septalCrestFactor
const float SEPTAL_CREST_AZ = ${gf(SEPTAL_CREST_AZ)};
const float SEPTAL_CREST_HALF_WIDTH = ${gf(SEPTAL_CREST_HALF_WIDTH)};
const float SEPTAL_CREST_Z_CM = ${gf(SEPTAL_CREST_Z_CM)};
// lateral neck of the LV (lvShape.ts, decision 226): read by the generated lvNeckWeight
const float LV_NECK_ZETA = ${gf(LV_NECK_ZETA)};

// value noise on a 128^3 lattice with smoothstep weights (same as core/noise.ts latticeNoise3)
float lat(vec3 p, int ch) {
  vec3 p0 = floor(p);
  vec3 f = p - p0;
  vec3 u = f * f * (3.0 - 2.0 * f);
  ivec3 i0 = ivec3(p0) & 127;
  ivec3 i1 = (i0 + 1) & 127;
  float c000 = texelFetch(uNoise, ivec3(i0.x, i0.y, i0.z), 0)[ch];
  float c100 = texelFetch(uNoise, ivec3(i1.x, i0.y, i0.z), 0)[ch];
  float c010 = texelFetch(uNoise, ivec3(i0.x, i1.y, i0.z), 0)[ch];
  float c110 = texelFetch(uNoise, ivec3(i1.x, i1.y, i0.z), 0)[ch];
  float c001 = texelFetch(uNoise, ivec3(i0.x, i0.y, i1.z), 0)[ch];
  float c101 = texelFetch(uNoise, ivec3(i1.x, i0.y, i1.z), 0)[ch];
  float c011 = texelFetch(uNoise, ivec3(i0.x, i1.y, i1.z), 0)[ch];
  float c111 = texelFetch(uNoise, ivec3(i1.x, i1.y, i1.z), 0)[ch];
  float x00 = mix(c000, c100, u.x);
  float x10 = mix(c010, c110, u.x);
  float x01 = mix(c001, c101, u.x);
  float x11 = mix(c011, c111, u.x);
  float y0 = mix(x00, x10, u.y);
  float y1 = mix(x01, x11, u.y);
  return mix(y0, y1, u.z);
}

// src/simulator/anatomy/sdf.ts: sdEllipsoid
float sdEllipsoid(vec3 p, vec3 c, vec3 r) {
  vec3 d = (p - c) / r;
  float k0 = length(d);
  float k1 = length(d / r);
  return k1 < 1e-9 ? -min(r.x, min(r.y, r.z)) : k0 * (k0 - 1.0) / k1;
}
// src/simulator/anatomy/sdf.ts: sdCapsule
float sdCapsule(vec3 p, vec3 a, vec3 b, float r) {
  vec3 pa = p - a, ba = b - a;
  float bb = dot(ba, ba);
  float h = bb > 0.0 ? clamp(dot(pa, ba) / bb, 0.0, 1.0) : 0.0;
  return length(pa - ba * h) - r;
}
// src/simulator/anatomy/sdf.ts: sdRoundCone
float sdRoundCone(vec3 p, vec3 a, vec3 b, float r1, float r2) {
  vec3 ba = b - a;
  float l2 = dot(ba, ba);
  float rr = r1 - r2;
  float a2 = l2 - rr * rr;
  float il2 = 1.0 / l2;
  vec3 pa = p - a;
  float y = dot(pa, ba);
  float z = y - l2;
  vec3 x = pa * l2 - ba * y;
  float x2 = dot(x, x);
  float y2 = y * y * l2;
  float z2 = z * z * l2;
  float k = sign(rr) * rr * rr * x2;
  return sign(z) * a2 * z2 > k
    ? sqrt(x2 + z2) * il2 - r2
    : (sign(y) * a2 * y2 < k ? sqrt(x2 + y2) * il2 - r1 : (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1);
}
// src/simulator/anatomy/sdf.ts: sdTorusZ
float sdTorusZ(vec3 p, vec3 c, float R, float r) {
  float q = length(p.xy - c.xy) - R;
  float dz = p.z - c.z;
  return sqrt(q * q + dz * dz) - r;
}
// src/simulator/anatomy/sdf.ts: smin
float smin(float a, float b, float k) {
  float h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}
// src/simulator/anatomy/sdf.ts: smax
float smax(float a, float b, float k) { return -smin(-a, -b, k); }
${GLSL_GENERATED}
`;
