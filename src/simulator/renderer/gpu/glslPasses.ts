import { CHORD_SEGMENTS, CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { TRANS_K } from '../transmissionCode';
import { glslFloat, LV_WALL_CLUTTER_DECAY_CM } from '../acoustic/acoustics';
import { SPECKLE_CARRIER_GAIN, SPECKLE_MODES, SPECKLE_RESIDUAL_GAIN } from '../acoustic/speckleTime';
import { CURTAIN_HALF_BINS, MITRAL_JUNCTION_SECTORS } from '@/simulator/anatomy/mitralJunction';
import { ANTERIOR_CORRIDOR_CM } from '@/simulator/anatomy/thoraxModel';
import {
  AORTIC_CUFF_ECHO_MIN,
  AORTIC_CUFF_HEIGHT_BLEND_CM,
  AORTIC_CUFF_REAR_BLEND_CM,
  AORTIC_CUFF_EDGE_BLEND,
  CORRIDOR_ECHO_EDGE_CM,
  CORRIDOR_ECHO_MIN,
  CORRIDOR_ECHO_NOTCH_BLEND_CM,
  CORRIDOR_ECHO_Y_HI_CM,
  FAT_SUPPORT_ECHO_BLEND_CM,
  RIGHT_PLEURAL_SUPPORT,
  FAT_SUPPORT_ECHO_MIN,
  SUP_MED_ECHO_MIN,
  SUP_MED_Y_LO_CM,
  SUP_MED_Y_HI_CM,
  SUP_MED_EDGE_BLEND,
} from '../acoustic/pleuralBoundary';

/**
 * WebGL2 image formation, mirroring ProceduralSliceRenderer and acoustic/psf.ts (decision 52):
 *  - pass A (per line × sample, parallel): classify the sample, incoherent backscatter σ, coherent specular
 *    echo, tissue-anchored scatterer phasor, local attenuation (Np), mineral fraction and lung flag;
 *  - passes L and P: integrate the pencil paths, then average transmitted pressure across the aperture;
 *  - pass R: locate the first pleural crossing and its surface normal once per line;
 *  - pass B: two-way transmission, lung dead
 *    zone with reverberation, slice-thickness mean, near-field clutter → complex signal (re, im);
 *  - pass C: axial PSF along samples; pass D: lateral PSF across lines and envelope detection.
 * The PSF taps come from the same Float32 kernel table as the CPU renderer (uPsf).
 */
export const GLSL_VERT = /* glsl */ `#version 300 es
void main() {
  // full-screen triangle
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

/**
 * What pass A and its elevation side planes share, held once (they were two hand-kept copies): the tissue table, the
 * backscatter and specular echo of a classified sample, the beam geometry of the fragment, the classification, and the
 * incidence and slice weights. Inserted as text into both programs, so each compiles exactly the code it did.
 */
const GLSL_PASS_A_SHARED = /* glsl */ `
// Refine only a sample classified as chamber blood by the intrinsic heart.
void joinMitralHinge(vec3 p, inout Sample s) {
  if (s.structure != S_LV_CAV && s.structure != S_LA_CAV) return;
  if (abs(p.z - MVL_CZ) > abs(MVL_LIFT) + MVL_SADDLE + LV_WALL_BASAL_OVERHANG_CM) return;
  vec2 d = p.xy - vec2(MVL_CX, MVL_CY);
  float r = length(d);
  if (r == 0.0) return;
  vec2 dir = d / r;
  float v = dot(dir, vec2(MVL_UX, MVL_UY)), u = dot(dir, vec2(-MVL_UY, MVL_UX));
  float hinge = v > 0.0 ? min(MVL_R, MVL_D / v) : MVL_R;
  float dist = r - hinge;
  if (dist <= 0.0 || dist >= MVL_R) return;
  float slope = MVL_SADDLE / MVL_R;
  float h = p.z - mvHingeZ(p.xy) + slope * dist;
  if (abs(h) >= LV_WALL_BASAL_OVERHANG_CM) return;
  const int bins = ${MITRAL_JUNCTION_SECTORS};
  float f = (atan(u, v) / 6.28318530718 + 1.0) * float(bins);
  int i = int(floor(f));
  float a = P(MV_JUNCTION_BASE + i % bins), b = P(MV_JUNCTION_BASE + (i + 1) % bins), w = fract(f);
  float reach = mix(a, b, w);
  const int halfBins = ${CURTAIN_HALF_BINS};
  int middle = i - bins + halfBins;
  if (FINE_ANATOMY > 0.5 && middle >= 0 && middle < 2 * halfBins) {
    float mid = P(MV_JUNCTION_BASE + bins + middle);
    reach = mitralCurtainReach(a, mid, b, w);
  }
  if (dist > reach) return;
  bool front = hinge < MVL_R;
  float theta = atan(abs(u), v), corner = acos(MVL_D / MVL_R);
  float lift = theta > corner && theta < corner + AML_ARC_EXTENSION ? -sign(u) * MVL_LIFT / AML_ARC_EXTENSION : 0.0;
  float dRing = front ? MVL_D * u / (v * v) : 0.0;
  float tangent = (2.0 * MVL_SADDLE * u * v + lift + slope * dRing) / r;
  float sg = h < 0.0 ? -1.0 : 1.0;
  setSample(s, front ? T_FIBROUS : T_MYO, abs(h) - LV_WALL_BASAL_OVERHANG_CM,
    sg * vec3(slope * dir + tangent * vec2(dir.y, -dir.x), 1.0), vec3(d * MV_R / MVL_R, h), 0.0, front ? S_AM_CURTAIN : S_LA_WALL);
}
uniform vec4 uTissue[20]; // reflect, specular, attenuation, grain per tissue id
uniform float uElevK;     // elevation plane: -1 / 0 / +1 (slice-thickness passes)

// src/simulator/renderer/procedural/sliceRenderer.ts: cordMaskPower
float cordMaskPower(int mask, vec3 pH, vec3 dirH, vec3 perpH, vec3 nrm, float dr, float dl, float lens, float k) {
  float power = 0.0;
  for (int i = 0; i < ${CHORD_SEGMENTS}; i++) {
    if ((mask & (1 << i)) == 0) continue;
    int o = CHORDAE_BASE + i * ${CHORD_STRIDE};
    vec3 a = vec3(P(o), P(o + 1), P(o + 2));
    vec3 v = vec3(P(o + 3), P(o + 4), P(o + 5)) - a;
    vec3 p = pH - vec3(SWING_X, 0.0, 0.0) - a;
    float fibre = cordBeamPower(
      dot(p, dirH), dot(p, perpH), dot(p, nrm),
      dot(v, dirH), dot(v, perpH), dot(v, nrm),
      2.0 * P(o + 6), dr, dl, lens, k, CONTRACTION);
    power += cordScatterPower(fibre, i, MV_CHORD_BOOST);
  }
  return power;
}

float heteroDb(int t) {
  if (t == T_MYO) return HETERO_DB_MYO;
  if (t == T_LIVER) return HETERO_DB_LIVER;
  if (t == T_MUSCLE) return HETERO_DB_MUSCLE;
  if (t == T_FAT) return HETERO_DB_FAT;
  return 0.0;
}

/** A grain field above its threshold, 0–1 (decision 145). */
float grainAbove(float g) { return g > GRAIN_THRESHOLD ? (g - GRAIN_THRESHOLD) / (1.0 - GRAIN_THRESHOLD) : 0.0; }

// As in sliceRenderer.wallLook, reserve the instantaneous frame for incidence.
float wallLook(MyoFrame wall, vec3 m, vec3 beam, float u, bool lv, float scar) {
  vec2 radial = wall.u >= 0.0 ? wall.n.xy : m.xy;
  float rr = length(radial);
  float dphi = rr > MYO_ANISO_RADIAL_EPS ? dot(beam.xy, vec2(-radial.y, radial.x)) / rr : 0.0;
  float gMyo = wall.u >= 0.0 ? myoFibreGain(dot(beam, wall.f)) : myoHelixGain(dphi, beam.z, u);
  if (lv) gMyo = lvCircumferentialDropout(gMyo, dphi);
  if (wall.u < 0.0) return gMyo;
  return myoSheetGain(gMyo, dot(beam, wall.n), lv ? MYO_IB : 1.0, SCAR_IB_DB > 0.0 ? scar : 0.0, lv ? wall.u : -1.0);
}

// incoherent backscatter σ and coherent interface echo of a classified sample, before attenuation
void acoustic(int tissue, int structure, bool inHeart, float sdf, float extra, float nd, float ndP, float ndM, vec3 sn, vec3 m, MyoFrame wall, vec3 dirH, vec3 dirHP, vec3 dirHM, float transmural, float scar, float sc, bool isCoapt, bool isLaaWall, out float sigma, out float specular, out float bundle, out float iasGain) {
  bundle = 1.0;
  iasGain = 1.0;
  vec4 props = uTissue[tissue];
  sigma = props.x;
  bool applyMyoIb = false;
  if (tissue == T_BLOOD && HARM > 0.5) sigma *= BLOOD_HARMONIC_SIGMA;
  if (tissue == T_FIBROUS && structure == S_LIVER) sigma *= PORTAL_CUFF_DIFFUSE;
  if (tissue == T_MYO) {
    if ((structure >= S_LV_SEPT && structure <= S_LV_APEX) || structure == S_RV_WALL) {
      bool isLvCompact = structure >= S_LV_SEPT && structure <= S_LV_APEX;
      float trm = transmural >= 0.0 ? transmural : 0.5;
      float gMyo = wallLook(wall, m, dirH, trm, isLvCompact, scar);
      if (sc > 0.0) {
        gMyo = 0.5 * gMyo + 0.25 * wallLook(wall, m, dirHP, trm, isLvCompact, scar)
          + 0.25 * wallLook(wall, m, dirHM, trm, isLvCompact, scar);
      }
      if (structure == S_LV_SEPT && transmural > 0.5)
        gMyo += (RIGHT_WALL_DIFFUSE - gMyo) * RV_SEPTAL_DIFFUSE_SHARE * smoothstep(0.5, RV_SEPTAL_DIFFUSE_DEPTH, transmural);
      if (isLvCompact) {
        float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        gMyo *= lvProjectionGain(incidence, dirH.z, structure == S_LV_SEPT ? 1.0 : 0.0, transmural);
      }
      if (structure == S_RV_WALL) {
        float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        gMyo = sqrt(gMyo * gMyo + RV_CROSS_FIBRE_POWER * max(0.0, 1.0 - incidence));
      }
      sigma *= gMyo;
      if (structure != S_RV_WALL) applyMyoIb = true;
      // old infarct: the fibrotic, akinetic compact myocardium scatters more (sliceRenderer.ts acoustic)
      if (SCAR_IB_DB > 0.0 && scar > 0.0) sigma *= myoScarGain(SCAR_IB_DB, scar, transmural);
    } else if (structure == S_PAP || structure == S_RV_PAP) {
      float gPap = papillaryFibreGain(dirH.z);
      if (sc > 0.0) gPap = 0.5 * gPap + 0.25 * papillaryFibreGain(dirHP.z) + 0.25 * papillaryFibreGain(dirHM.z);
      sigma *= gPap;
      if (structure == S_PAP) applyMyoIb = true;
    } else if (structure != S_LA_WALL && structure != S_RA_WALL && structure != S_IAS && structure != S_PVEIN) {
      float nd2 = sc > 0.0 ? 0.5 * nd * nd + 0.25 * ndP * ndP + 0.25 * ndM * ndM : nd * nd;
      sigma *= MYO_ANISO_FLOOR + (1.0 - MYO_ANISO_FLOOR) * nd2;
    }
  }
  // The PLAX root caliper uses the displayed lumen/wall transition within S_AO_ROOT.
  bool isAscAo = structure == S_ASC_AO;
  bool vascular = tissue == T_VESSEL && structure != S_AO_ROOT;
  bool connective = inHeart && (tissue == T_VALVE || (vascular && !isAscAo) || tissue == T_FIBROUS);
  bool rvWall = structure == S_RV_WALL;
  bool annulus = structure == S_MV_ANN;
  if (inHeart && (rvWall || tissue == T_VALVE || annulus)) {
    float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
    // The posterior leaflet inserts in the mural annulus. Its soft basal tissue scatters
    // diffusely even when the laminar free leaflet turns away from the beam.
    if (structure == S_MV_POST || (uElevK == 0.0 && structure == S_MV_ANT))
      incidence = mix(incidence, 1.0, mitralInsertionShare(m.z) * softMitralAnnulusShare(MV_CALC));
    float grazing = max(0.0, 1.0 - incidence);
    float g2 = grazing * grazing;
    float avOpenRaw = clamp(AV_OPEN, 0.0, 1.0);
    float avGrazing = uElevK == 0.0 && structure == S_AV
      ? AV_GRAZING_DIFFUSE_BOOST * (isCoapt ? max(AV_CLOSED_GRAZING_FLOOR * g2, avOpenRaw * g2 * g2) : avOpenRaw * g2 * g2) : 0.0;
    float mvGrazing = uElevK == 0.0 && (structure == S_MV_ANT || structure == S_MV_POST)
      ? MV_GRAZING_DIFFUSE_BOOST * max(MV_CLOSED_GRAZING_FLOOR, clamp(MVL_OPEN, 0.0, 1.0)) * g2 * g2 : 0.0;
    float tvGrazing = uElevK == 0.0 && structure == S_TV
      ? TV_GRAZING_DIFFUSE_BOOST * g2 : 0.0;
    float pvGrazing = uElevK == 0.0 && structure == S_PV
      ? PV_GRAZING_DIFFUSE_BOOST * g2 : 0.0;
    sigma *= rvWall ? RIGHT_WALL_DIFFUSE + RIGHT_WALL_OBLIQUE * grazing
                    : mix(LEAFLET_DIFFUSE_FLOOR, 1.0, incidence) + avGrazing + mvGrazing + tvGrazing + pvGrazing;
    // Projected overlap of apposed lunules (sliceRenderer.ts).
    if (structure == S_AV && isCoapt) sigma *= 1.0 - 0.40 * g2 * (1.0 - avOpenRaw);
    if (uElevK == 0.0 && structure == S_MV_POST) {
      float openPost = smoothstep(0.15, 0.55, clamp(MVL_OPEN, 0.0, 1.0)) * (1.0 - smoothstep(0.25, 0.45, MV_CALC));
      sigma *= 1.0 - MV_POST_OPEN_ATTEN * openPost;
    }
    if (annulus) {
      float soft = softMitralAnnulusShare(MV_CALC);
      sigma = mix(sigma, mitralAnnulusBackscatter(sdf, uTissue[T_MYO].x, props.x), soft);
      props.y = mix(props.y, MITRAL_ANNULUS_BLOOD_SPECULAR, soft);
    }
  }
  if (inHeart && tissue == T_MYO && (structure == S_RA_WALL || structure == S_LA_WALL || structure == S_IAS)) {
    float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
    sigma *= atrialDiffuseGain(isLaaWall ? S_LAA : structure, incidence);
    if (structure == S_IAS) {
      iasGain = fossaEchoGain(m.y - FOSSA_Y, m.z - FOSSA_Z - IAS_FOSSA_DESCENT_SHARE * ZANN, incidence);
      sigma *= iasGain;
      props.y *= iasGain;
    }
  }
  if (inHeart && ((tissue == T_MYO && structure == S_PVEIN) || (vascular && structure == S_SVC))) {
    float sleeve = venousSleeveGain(m.z);
    sigma *= sleeve;
    props.y *= sleeve;
  }
  if (vascular && (inHeart || structure == S_DESC_AO)) {
    float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
    float vesselInc = GREAT_VESSEL_GRAZING_FLOOR + (1.0 - GREAT_VESSEL_GRAZING_FLOOR) * incidence;
    if (structure == S_BCA || structure == S_LCCA || structure == S_LSA) {
      sigma *= ARCH_BRANCH_DIFFUSE_SCALE * vesselInc;
      props.y *= ARCH_BRANCH_SPECULAR_SCALE;
    } else if (structure == S_ASC_AO) {
      float ascInc = 0.84 + 0.16 * incidence;
      sigma *= 0.96 * ascInc;
      props.y *= 0.85;
    } else if (structure == S_AO_ARCH) {
      sigma *= GREAT_VESSEL_DIFFUSE_SCALE * vesselInc;
      props.y *= GREAT_VESSEL_SPECULAR_SCALE;
    } else if (structure == S_IVC) {
      sigma *= 0.8 + 0.2 * vesselInc;
      props.y *= IVC_SPECULAR_SCALE;
    } else if (structure == S_DESC_AO) {
      sigma *= arterialWallGain(incidence, 0.0);
    } else if (structure == S_PA) {
      sigma *= GREAT_VESSEL_DIFFUSE_SCALE * arterialWallGain(incidence, 1.0);
      props.y *= GREAT_VESSEL_SPECULAR_SCALE;
    } else if (structure == S_SVC) {
      sigma *= GREAT_VESSEL_DIFFUSE_SCALE;
      props.y *= GREAT_VESSEL_SPECULAR_SCALE;
    }
  }
  if (tissue == T_PERI) {
    float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
    sigma *= laminarDiffuseGain(sqrt(incidence), PERI_DIFFUSE_FLOOR, PERI_LAMINAR_GAIN);
    float periReg = pericardiumRegionalGain(m.z, LENGTH_NOW, EFFUSION, dirH.z);
    sigma *= periReg;
    sigma *= pericardialProjectionGain(incidence);
    props.y *= periReg;
  } else if (!inHeart && structure == S_DIAPH) {
    float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
    sigma *= DIAPHRAGM_DIFFUSE_SCALE * laminarDiffuseGain(incidence, PERI_DIFFUSE_FLOOR, DIAPHRAGM_LAMINAR_GAIN);
    props.y = DIAPHRAGM_SPECULAR;
  } else if (inHeart && tissue == T_CHORDAE) {
    float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
    sigma *= CHORD_DIFFUSE_FLOOR + (1.0 - CHORD_DIFFUSE_FLOOR) * incidence;
  }
  bool isLvMyo = tissue == T_MYO && structure >= S_LV_SEPT && structure <= S_LV_APEX;
  float het = connective ? HETERO_DB_CARDIAC_FIBROUS : isLvMyo ? lvMyoHeteroDb(MYO_IB) : heteroDb(tissue);
  float interfaceGain = 1.0;
  if (het > 0.0) {
    bool framed = (isLvMyo || rvWall) && wall.u >= 0.0;
    float wallIb = applyMyoIb ? lvWallDisarrayIb(MYO_IB, LV_IVSD, LV_LVPWD, structure == S_LV_SEPT ? 1.0 : 0.0) : 1.0;
    vec3 hm = framed ? wall.m : m;
    if (!framed && isLvMyo) {
      hm = MYO_SHEET_TANG_SCALE * m + (MYO_SHEET_NORM_SCALE - MYO_SHEET_TANG_SCALE) * dot(m, sn) * sn;
    }
    float patchValue;
    if (framed) {
      float laminar = myoLaminarNoise(wall.m, wall.f0, wall.s0);
      float granular = lat(wall.m * MYO_DISORDER_FREQ, 1);
      patchValue = myoPatch(laminar, granular, wall.u, wallIb, SCAR_IB_DB > 0.0 ? scar : 0.0);
      bundle = myoBundleGain(patchValue, wallIb);
    } else {
      patchValue = lat(hm * HETERO_FREQ + HETERO_OFFSET, 2);
    }
    float contrastDb = (patchValue - 0.5) * het + (connective ? FIBROUS_CENTRE_DB : 0.0);
    float diffuseExtraDb = 0.0;
    if (tissue == T_LIVER) {
      bundle = LIVER_GRAIN_SCALE;
      float fineValue = lat(hm * LIVER_FINE_FREQ + LIVER_FINE_OFFSET, 1);
      contrastDb += (fineValue - 0.5) * LIVER_FINE_DB;
      diffuseExtraDb += (lat(hm * LIVER_LOBULAR_FREQ, 0) - 0.5) * LIVER_LOBULAR_DB;
    } else if (isLvMyo) {
      if (wallIb > MYO_IB) {
        float db = septalDisarrayDb(MYO_IB, wallIb, transmural, lat(hm * SEPTAL_DISARRAY_FREQ, 0));
        diffuseExtraDb += db;
        bundle += SEPTAL_GLINT_PER_DB * max(0.0, db);
      }
      float fineDb = lvMyoFineDb(MYO_IB);
      if (fineDb > 0.0) {
        float fineValue = lat(hm * MYO_FINE_FREQ + MYO_FINE_OFFSET, 1);
        contrastDb += (fineValue - 0.5) * fineDb;
      }
      float macroDb = lvMyoMacroDb(MYO_IB);
      if (macroDb > 0.0) {
        float macroValue = lat(hm * MYO_MACRO_FREQ + MYO_MACRO_OFFSET, 0);
        diffuseExtraDb += (macroValue - 0.5) * macroDb;
        float incidence = sc > 0.0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        float local = lvLocalTransmission(incidence, dirH.z, transmural,
          structure == S_LV_LAT ? 1.0 : 0.0, -m.z / LV_LEN, macroValue, LV_LVPWD / LV_RMAX_ED);
        sigma *= local;
        props.y *= local;
      }
      float trabDb = lvEndoTrabecularDb(transmural, MYO_IB);
      if (trabDb > 0.0) {
        float trabValue = lat((framed ? wall.m : m) * MYO_TRABEC_FREQ + MYO_TRABEC_OFFSET, 2);
        diffuseExtraDb += (trabValue - 0.5) * trabDb;
        sdf *= transmural;
        props.y *= endocardialFacetGain(trabValue);
      }
    } else if (!inHeart && (tissue == T_FAT || tissue == T_MUSCLE)) {
      vec3 fm = vec3(m.x * FASCIA_LAT_SCALE, m.y * FASCIA_LAT_SCALE, m.z * FASCIA_DEPTH_SCALE);
      float fascia = lat(fm * FAT_FASCIA_FREQ + FAT_FASCIA_OFFSET, 0);
      if (structure == S_SUP_MEDIAST) diffuseExtraDb += (patchValue - 0.5) * 5.0 - 2.0;
      if (structure == S_NONE && tissue == T_FAT) diffuseExtraDb += CRURAL_DIFFUSE_DB;
      float fasciaScale = structure == S_SUP_MEDIAST ? SUP_MEDIAST_FASCIA_SCALE : 1.0;
      diffuseExtraDb += (fascia - 0.5) * fasciaScale * (tissue == T_FAT ? FAT_FASCIA_DB : MUSCLE_FASCIA_DB);
    }
    float materialGain = pow(10.0, contrastDb / 20.0);
    sigma *= pow(10.0, (contrastDb + diffuseExtraDb) / 20.0);
    if (applyMyoIb) {
      sigma *= myoDisarrayGain(wallIb, patchValue, transmural);
    }
    if (inHeart && (connective || tissue == T_MYO)) interfaceGain = materialGain;
  } else if (applyMyoIb) {
    sigma *= lvWallDisarrayIb(MYO_IB, LV_IVSD, LV_LVPWD, structure == S_LV_SEPT ? 1.0 : 0.0);
  }
  if (tissue == T_CHORDAE) {
    sigma *= 1.0 + extra;
    props.y *= 1.0 + extra;
  } else if (extra > 0.0) {
    float strength = structure == S_AV && isCoapt ? sqrt(extra) : extra;
    float facets = calciumFacetGain(lat((m + sdf * sn) * CALCIUM_FACET_FREQ, 2));
    sigma += strength * CALCIUM_GAIN * facets * (CALCIUM_BASE + CALCIUM_AMP * calciumNodule(lat(m * CALCIUM_FREQ + CALCIUM_OFFSET, 1)));
  }
  specular = 0.0;
  if (props.y > 0.0) {
    float dr = DEPTH / SAMPLES;
    float sScale = props.y * interfaceGain * SPECULAR_GAIN;
    float absSdf = abs(sdf);
    float kh = RX_K_CM * wallRoughnessCm(tissue, structure);
    float sp0 = sScale * wallInterfaceEcho(absSdf, nd, dr, kh);
    if (sc > 0.0) {
      float spP = sScale * wallInterfaceEcho(absSdf, ndP, dr, kh);
      float spM = sScale * wallInterfaceEcho(absSdf, ndM, dr, kh);
      specular = 0.5 * sp0 + 0.25 * spP + 0.25 * spM;
    } else {
      specular = sp0;
    }
  }
}
`;

/** The fragment's beam geometry and the classification of its sample, opening the main of both pass A programs. */
const GLSL_PASS_A_CLASSIFY = /* glsl */ `
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  float dr = DEPTH / SAMPLES;
  float ct = P(LINE_TRIG_BASE + 2 * li), sn = P(LINE_TRIG_BASE + 2 * li + 1);
  vec3 bF = vec3(B_FX, B_FY, B_FZ), bL = vec3(B_LX, B_LY, B_LZ), bN = vec3(B_NX, B_NY, B_NZ);
  vec3 dirT = bF * ct + bL * sn;           // torso-frame line direction
  vec3 perpT = -bF * sn + bL * ct;
  vec3 ex = vec3(HF_EXX, HF_EXY, HF_EXZ), ey = vec3(HF_EYX, HF_EYY, HF_EYZ), ez = vec3(HF_EZX, HF_EZY, HF_EZZ);
  vec3 dirH = vec3(dot(dirT, ex), dot(dirT, ey), dot(dirT, ez));
  vec3 perpH = vec3(dot(perpT, ex), dot(perpT, ey), dot(perpT, ez));
  float sc = SPATIAL_COMP;
  float scAlpha = sc * COMPOUND_STEER_RAD;
  float scCos = cos(scAlpha), scSin = sin(scAlpha);
  vec3 dirTP = dirT * scCos + perpT * scSin;
  vec3 dirTM = dirT * scCos - perpT * scSin;
  vec3 dirHP = dirH * scCos + perpH * scSin;
  vec3 dirHM = dirH * scCos - perpH * scSin;
  float r = (float(si) + 0.5) * dr;
  // slice thickness: the side passes sample the planes at ±sliceHalfWidthCm (elevation beam width, acoustic/psf.ts)
  float e = sliceHalfWidthCm(r);
  vec3 pT = vec3(B_OX, B_OY, B_OZ) + dirT * r + bN * (ELEV_OFFSET + uElevK * e);
  vec3 hfO = vec3(HF_OX, HF_OY, HF_OZ);
  vec3 pH = vec3(dot(pT - hfO, ex), dot(pT - hfO, ey), dot(pT - hfO, ez));
  Sample s;
  s.segment = 0; s.scar = 0.0; s.membraneCm = 0.0; s.mineralFraction = 0.0;
  s.transmural = -1.0;
  s.thinCm = 0.0;
  s.isLaaWall = false;
  bool inHeart = false;
  bool inBody = true;
  float recess = 0.0;
  if (isAnteriorLung(pT)) {
    s.tissue = T_LUNG; s.structure = S_LUNG; s.sdf = -1.0; s.n = vec3(0.0, 0.0, 1.0); s.m = pT; s.extra = 0.0;
  } else {
    inHeart = classifyHeart(pH, s);
    if (inHeart) joinMitralHinge(pH - vec3(SWING_X, 0.0, 0.0), s);
    if (inHeart && EFFUSION > 0.0 && (s.structure == S_EFFUSION || s.structure == S_PERI)) {
      float wallCap = TH_CHESTWALL * EFFUSION_CHEST_WALL_SHARE;
      vec3 skinN = skinNormal(pT.x, pT.y);
      float dSkin = (skinZ(pT.x, pT.y) - pT.z) * skinN.z;
      if (dSkin < wallCap) {
        s.sdf = wallCap - dSkin;
        inHeart = false;
      } else if (s.structure == S_EFFUSION && dSkin < wallCap + PERICARDIUM_CM) {
        float tWall = dSkin - wallCap;
        s.tissue = T_PERI;
        s.structure = S_PERI;
        s.sdf = -min(tWall, PERICARDIUM_CM - tWall);
        s.n = vec3(dot(skinN, ex), dot(skinN, ey), dot(skinN, ez));
        s.m = pH;
      }
    }
    if (!inHeart) {
      float heartDist = s.sdf;
      recess = leftPosteriorPleuralRecess(pH);
      inBody = classifyThorax(pT, pH, s, heartDist, recess);
    }
  }
  if (!inHeart || s.tissue != T_MYO) s.myo.u = -1.0;
`;

/**
 * The sample's incidence on the beam (and on the compounding look's two steered beams), its backscatter σ and specular
 * echo, and the share of the slice a leaflet or a cord fills: what both pass A programs form once the sample is in the body.
 */
const GLSL_PASS_A_ECHO = /* glsl */ `
  float nd = abs(inHeart ? dot(s.n, dirH) : dot(s.n, dirT));
  if (s.tissue == T_CHORDAE) nd = cordAlignment(nd);
  float ndP = nd, ndM = nd;
  if (sc > 0.0) {
    ndP = abs(inHeart ? dot(s.n, dirHP) : dot(s.n, dirTP));
    ndM = abs(inHeart ? dot(s.n, dirHM) : dot(s.n, dirTM));
    if (s.tissue == T_CHORDAE) { ndP = cordAlignment(ndP); ndM = cordAlignment(ndM); }
  }
  float sigma, specular, bundle, iasGain;
  bool mv = s.structure == S_MV_ANT || s.structure == S_MV_POST;
  float echoGap = mv && s.thinCm > 0.0 ? s.sheetGap : s.sdf;
  acoustic(s.tissue, s.structure, inHeart, echoGap, s.extra, nd, ndP, ndM, s.n, s.m, s.myo, dirH, dirHP, dirHM, s.transmural, s.segment > 0 ? s.scar : 0.0, sc, s.membraneCm > 0.0, s.isLaaWall, sigma, specular, bundle, iasGain);
  if (mv && echoGap > s.sdf) specular *= 0.5;
  // the plane's normal in the sample's frame: the slice thickness runs along it (decision 99)
  vec3 nrm = inHeart ? vec3(dot(bN, ex), dot(bN, ey), dot(bN, ez)) : bN;
  // a leaflet is a membrane thinner than the slice: it reads by the fraction of the slice it fills (decision 147)
  bool cord = s.tissue == T_CHORDAE;
  bool leaflet = s.tissue == T_VALVE && s.structure != S_RA_WALL;
  bool adjacent = s.tissue == T_BLOOD && s.thinCm > 0.0;
  bool hepatic = s.tissue == T_LIVER && s.structure == S_HV;
  float h = hepatic ? 0.03 : s.thinCm;
  if (inHeart && h > 0.0 && (cord || leaflet || adjacent || hepatic)) {
    float lens = e * LENS_SIGMA_RATIO;
    vec3 normal = adjacent ? s.sheetN : s.n;
    float ne = dot(normal, nrm);
    float nb = dot(normal, dirH);
    if (cord) {
      float fill = cordOccupancy(s.sdf, h, ne, lens);
      float gain = cordAngularGain(nb, h, RX_K_CM);
      sigma *= (uElevK == 0.0 ? sqrt(fill) : fill) * gain;
      specular *= fill * gain;
    } else {
      float gap = adjacent ? s.sheetGap : echoGap;
      bool local = uElevK != 0.0 || (adjacent && ELEV_N > 1.0);
      float width = membraneSigma(ne, nb, dr, r * SECTOR / LINES, local ? e / sqrt(12.0) : lens);
      float fill = membraneOccupancy(gap + 0.5 * h, h, width);
      float strength = min(1.0, h / CUSP_REFERENCE_CM);
      if (adjacent) {
        float envelope = 1.0 - smoothstep(0.0, min(SHEET_MARGIN_CM, dr + 0.5 * h), gap);
        float scatter = uTissue[T_VALVE].x * LEAFLET_DIFFUSE_FLOOR * envelope * strength;
        sigma = sqrt(sigma * sigma + fill * scatter * scatter);
      } else {
        float gain = s.structure == S_AV ? strength : 1.0;
        if (mv && uElevK != 0.0 && MV_CALC == 0.0) {
          float cell = max(h, sqrt(12.0) * membraneSigma(ne, nb, dr, r * SECTOR / LINES, 0.0));
          gain = 1.0 - smoothstep(cell, 2.0 * cell, e * abs(ne));
        }
        float projected = leaflet && s.extra == 0.0 ? 0.75 + 0.25 * abs(nb) : 1.0;
        float diffusePower = s.structure == S_AV ? gain : gain * gain;
        if (mv) {
          float opening = smoothstep(0.15, 0.55, MVL_OPEN);
          diffusePower *= 1.0 - opening * softMitralAnnulusShare(MV_CALC) * (1.0 - fill * projected);
        } else if (s.structure == S_AV && s.extra == 0.0) {
          float opening = smoothstep(0.15, 0.85, AV_OPEN);
          float pressure = 1.0 - 0.25 * opening * (1.0 - fill * projected);
          diffusePower *= pressure * pressure;
          gain *= pressure;
        }
        sigma *= sqrt(diffusePower * fill * projected);
        specular *= gain * fill * membraneFaceGain(h * nb, RX_K_CM);
      }
    }
  } else if (s.tissue == T_VALVE) {
    float nn = dot(s.n, nrm);
    float wm = s.membraneCm > 0.0
      ? coaptationWeight(s.membraneCm, 2.0 * e, nn, dot(s.n, dirH), dr, r * SECTOR / LINES)
      : membraneWeight(nn, e);
    // A central leaflet sample substitutes for the elevation sum. Independent scatterer
    // powers add in its occupied volume, including mineral scatter. Coherent echoes scale with fill.
    bool centralMitral = uElevK == 0.0 && (s.structure == S_MV_ANT || s.structure == S_MV_POST);
    float diffuseFill = centralMitral
      ? mix(wm, sqrt(wm), mitralInsertionShare(s.m.z)) : wm;
    sigma *= diffuseFill;
    specular *= wm;
  }
  // and a cord by the fraction it fills (decision 227); center elevation plane scales incoherent scatter by sqrt(wc)
  if (s.tissue == T_CHORDAE && !(s.thinCm > 0.0)) {
    float wc = cordWeight(dot(s.n, nrm), e);
    sigma *= uElevK == 0.0 ? sqrt(wc) : wc;
    specular *= wc;
  }
  if (inHeart && uElevK == 0.0 && (cord || s.structure == S_LV_CAV || s.structure == S_RV_CAV) && s.cordMask != 0) {
    float power = cordMaskPower(s.cordMask, pH, dirH, perpH, nrm, dr, r * SECTOR / LINES, e * LENS_SIGMA_RATIO, RX_K_CM);
    float scatter = uTissue[T_CHORDAE].x;
    float partialPower = min(1.0, power) * scatter * scatter;
    sigma = sqrt(cord ? max(sigma * sigma, partialPower) : sigma * sigma + partialPower);
  }
`;

const GLSL_BOUNDARY_WEIGHT = /* glsl */ `
// Matches lungBoundaryEchoWeight on the CPU. Only the coherent echo uses it.
// src/simulator/renderer/acoustic/pleuralBoundary.ts: retrocardiacEchoWeight
float retrocardiacEchoWeight(float x, float y, float z) {
  float posterior = smoothstep(8.0, 10.0, -z) * (1.0 - smoothstep(2.5, 4.2, y));
  float veins = smoothstep(-2.0, -0.5, y) * (1.0 - smoothstep(1.25, 1.65, abs(x + 2.35)));
  float flank = smoothstep(0.85, 1.15, abs(x - DESC_AORTA_X)) *
    (1.0 - smoothstep(1.36, 1.68, abs(x - DESC_AORTA_X)));
  float pad = smoothstep(-3.2, -1.9, y) * flank * (1.0 - smoothstep(0.04, 0.48, abs(z - DESC_AORTA_Z)));
  return 1.0 - 0.90 * posterior * max(veins, pad);
}
float aorticCuffEchoWeight(vec3 p) {
  float height = p.y - TH_DA_TOP;
  float rear = DESC_AORTA_Z + TH_COL_SHIFT - p.z;
  if (height <= 0.0 || rear <= 0.0) return 1.0;
  float radius = DESC_AORTA_R + DESC_AORTA_WALL + DESC_AORTA_SLEEVE;
  float dx = (p.x - DESC_AORTA_X) / radius;
  float dz = rear / radius;
  float edge = abs(dx * dx + dz * dz - 1.0);
  float cuff = smoothstep(0.0, ${AORTIC_CUFF_HEIGHT_BLEND_CM}, height)
    * smoothstep(0.0, ${AORTIC_CUFF_REAR_BLEND_CM}, rear) * (1.0 - smoothstep(0.0, ${AORTIC_CUFF_EDGE_BLEND}, edge));
  return 1.0 - (1.0 - ${AORTIC_CUFF_ECHO_MIN}) * cuff;
}
float superiorMediastinumEchoWeight(vec3 p) {
  if (p.y <= ${glslFloat(SUP_MED_Y_LO_CM)}) return 1.0;
  float edge = abs(superiorMediastinumDistance(p.x, p.y, p.z - TH_COL_SHIFT));
  if (edge >= ${glslFloat(SUP_MED_EDGE_BLEND)}) return 1.0;
  float seam = smoothstep(${glslFloat(SUP_MED_Y_LO_CM)}, ${glslFloat(SUP_MED_Y_HI_CM)}, p.y)
    * (1.0 - smoothstep(0.0, ${glslFloat(SUP_MED_EDGE_BLEND)}, edge));
  return 1.0 - (1.0 - ${glslFloat(SUP_MED_ECHO_MIN)}) * seam;
}
float anteriorCorridorEchoWeight(vec3 p) {
  if (p.y >= ${glslFloat(CORRIDOR_ECHO_Y_HI_CM)}) return 1.0;
  float depth = skinZ(p.x, p.y) - p.z;
  float behind = depth - TH_CHESTWALL;
  float gap = p.x - rightLungBorderX();
  float turn = rightPleuralTurn(p.y, behind);
  float notch = min(leftLungBorderX(p.y) - p.x, gap + turn);
  float rim = 1.0 - smoothstep(0.04, 0.24, abs(gap + turn));
  float posterior = smoothstep(4.0, 7.0, behind) * smoothstep(0.0, 0.65, notch) *
    (1.0 - smoothstep(4.0, 7.0, abs(p.x))) * smoothstep(-3.2, -1.9, p.y) * (1.0 - smoothstep(0.8, 1.9, p.y));
  float rightEcho = min(1.0 - (1.0 - ${glslFloat(FAT_SUPPORT_ECHO_MIN)}) * rim * smoothstep(0.0, 0.018, turn),
    1.0 - 0.5 * posterior);
  if (notch <= 0.0) return rightEcho;
  float dist = abs(depth - (TH_CHESTWALL + ${glslFloat(ANTERIOR_CORRIDOR_CM)}));
  if (dist >= ${glslFloat(CORRIDOR_ECHO_EDGE_CM)}) return rightEcho;
  float seam = smoothstep(0.0, ${glslFloat(CORRIDOR_ECHO_NOTCH_BLEND_CM)}, notch)
    * (1.0 - smoothstep(0.0, ${glslFloat(CORRIDOR_ECHO_EDGE_CM)}, dist))
    * (1.0 - smoothstep(${glslFloat(CORRIDOR_ECHO_Y_HI_CM - 1.0)}, ${glslFloat(CORRIDOR_ECHO_Y_HI_CM)}, p.y));
  return min(rightEcho, 1.0 - (1.0 - ${glslFloat(CORRIDOR_ECHO_MIN)}) * seam);
}
float lungBoundaryEchoWeight(vec3 p, float recess) {
  float cuffEcho = min(min(aorticCuffEchoWeight(p), superiorMediastinumEchoWeight(p)), anteriorCorridorEchoWeight(p));
  cuffEcho = min(cuffEcho, retrocardiacEchoWeight(p.x, p.y, p.z - TH_COL_SHIFT));
  float rightGap = rightLungBorderX() - p.x;
  float notchClearance = min(leftLungBorderX(p.y) - p.x, -rightGap);
  float behindWall = rightGap > 0.0 && rightGap < ${RIGHT_PLEURAL_SUPPORT.lateralEndCm[1]} ?
    skinZ(p.x, p.y) - p.z - TH_CHESTWALL : 0.0;
  if (notchClearance <= 0.0 && behindWall <= ${RIGHT_PLEURAL_SUPPORT.depthBehindWallCm[0].toFixed(1)}) return cuffEcho;
  float residualFat = 1.0 - recess;
  float dome = liverDomeY(p.x, p.z);
  float contactY = cardiacDiaphragmY(p.x, p.z, dome);
  float marginClearance = p.y - contactY - UNDERSIDE_FAT_CM * residualFat;
  float blend = ${FAT_SUPPORT_ECHO_BLEND_CM};
  float lateral = notchClearance > 0.0 ? smoothstep(0.0, blend, notchClearance) :
    smoothstep(0.0, ${RIGHT_PLEURAL_SUPPORT.lateralRampCm}, rightGap) *
    (1.0 - smoothstep(${RIGHT_PLEURAL_SUPPORT.lateralEndCm.join(', ')}, rightGap)) *
    smoothstep(${RIGHT_PLEURAL_SUPPORT.depthBehindWallCm.map(n => n.toFixed(1)).join(', ')}, behindWall) *
    smoothstep(${RIGHT_PLEURAL_SUPPORT.liftedDomeCm.join(', ')}, contactY - dome);
  float support = residualFat * lateral * (1.0 - smoothstep(0.0, blend, marginClearance));
  return min(cuffEcho, 1.0 - (1.0 - ${FAT_SUPPORT_ECHO_MIN}) * support);
}

`;

export const GLSL_PASS_A_MAIN = /* glsl */ `${GLSL_PASS_A_SHARED}
uniform sampler2D uMineralLeft;
uniform sampler2D uMineralRight;
layout(location = 0) out vec4 outA; // echo, soft Np, +1 lung or negative mineral fraction, region
layout(location = 1) out vec4 outB; // structure/255, tissue/255, extra, LV segment code/255 (decision 152)
layout(location = 2) out vec4 outC; // specular echo, scatterer phasor re, im, grain coefficient (0–1)
layout(location = 3) out vec4 outD; // second look re/im, LV travel / valve cell / IAS gain, superficial pressure

// acoustic/speckleTime.ts. Mode generation is shared by both backends in packScene.
vec4 speckleResidual(vec3 material) {
  vec3 q = material * SCATTER_FREQ;
  ivec3 cell = ivec3(floor(q));
  vec3 f = fract(q);
  vec4 sum = vec4(0.0);
  float power = 0.0;
  for (int c = 0; c < 8; c++) {
    ivec3 d = ivec3(c & 1, (c >> 1) & 1, c >> 2);
    ivec3 p = cell + d;
    uint h = (uint(p.x) * 0x8da6b343u) ^ (uint(p.y) * 0xd8163841u) ^ (uint(p.z) * 0xcb1ab31fu);
    int mode = int((h >> 8u) & ${SPECKLE_MODES - 8}u) | (p.x & 1) | ((p.y & 1) << 1) | ((p.z & 1) << 2);
    vec3 w = mix(1.0 - f, f, vec3(d));
    float weight = w.x * w.y * w.z * (h >= 0x80000000u ? -1.0 : 1.0);
    sum += weight * texelFetch(uParams, ivec2(MYO_OU_BASE / 4 + mode, 0), 0);
    power += weight * weight;
  }
  return sum / sqrt(power);
}

${GLSL_BOUNDARY_WEIGHT}
void main() {
${GLSL_PASS_A_CLASSIFY}
  if (!inBody) {
    outA = vec4(0.0);
    outB = vec4(0.0);
    outC = vec4(0.0);
    outD = vec4(0.0);
    return;
  }
  vec4 props = uTissue[s.tissue];
${GLSL_PASS_A_ECHO}
  vec3 matSc = s.myo.u >= 0.0 ? s.myo.m : s.m;
  bool parenchyma = s.tissue == T_MYO || s.tissue == T_MUSCLE || (s.tissue == T_LIVER && s.structure == S_LIVER);
  if (s.structure == S_AV && AV_CALC > 0.0 && s.membraneCm > 0.0) matSc += s.sdf * s.n;
  // complex scatterer phasor anchored in tissue coordinates (moves with the tissue); across the plane its lattice cell is
  // the slice thickness (decision 99), as in the CPU renderer
#ifdef SCATTER_FIELD
  // point scatterers of the sample's neighbourhood on the probe's axes in the material frame (decision 354), on the
  // central plane only (the side planes give σ and the specular echo); one look, so the second stays empty. Flowing
  // blood is a new realization in every frame, shifted along x as the lattice is (decision 163)
  float zr = 0.0, zi = 0.0, zr1 = 0.0, zi1 = 0.0;
  if (uElevK == 0.0) {
    vec3 fa = inHeart ? vec3(dot(bF, ex), dot(bF, ey), dot(bF, ez)) : bF;
    vec3 la = inHeart ? vec3(dot(bL, ex), dot(bL, ey), dot(bL, ez)) : bL;
    vec3 sm = matSc;
    if (s.tissue == T_BLOOD) sm.x += BLOOD_SHIFT / SCATTER_FREQ;
    vec2 z = scatterPhasor(vec3(dot(sm, fa), dot(sm, la), dot(sm, nrm)), ct, sn, r, dr, r * (SECTOR / LINES), e * uScatElev, parenchyma ? uScatStrong : 0.0, bundle);
    zr = z.x;
    zi = z.y;
  }
#else
  float carrierHalfWidth = s.myo.u >= 0.0 ? MYO_CARRIER_HALF_CM : e;
  float scatterElevFreq = 1.0 / (2.0 * carrierHalfWidth * SCATTER_ELEVATION_SCALE);
  vec3 q = matSc * SCATTER_FREQ - (SCATTER_FREQ - scatterElevFreq) * dot(matSc, nrm) * nrm;
  // flowing blood is a new realization in every frame (decision 163)
  if (s.tissue == T_BLOOD) q.x += BLOOD_SHIFT;
  float zr = (lat(q, 0) + lat(q * SCATTER_FREQ_RATIO + PHASOR_RE_B, 1) - 1.0) * PHASOR_NORM;
  float zi = (lat(q + PHASOR_IM_A, 2) + lat(q * SCATTER_FREQ_RATIO + PHASOR_IM_B, 0) - 1.0) * PHASOR_NORM;
  // the second compounding look: the same scene on a shifted lattice (decision 145)
  vec3 q1 = q + LOOK_SHIFT_1;
  float zr1 = (lat(q1, 0) + lat(q * SCATTER_FREQ_RATIO + PHASOR_RE_B + LOOK_SHIFT_1, 1) - 1.0) * PHASOR_NORM;
  float zi1 = (lat(q1 + PHASOR_IM_A, 2) + lat(q * SCATTER_FREQ_RATIO + PHASOR_IM_B + LOOK_SHIFT_1, 0) - 1.0) * PHASOR_NORM;
#endif
  if (s.myo.u >= 0.0) {
    vec4 mixed = ${glslFloat(SPECKLE_CARRIER_GAIN)} * vec4(zr, zi, zr1, zi1) +
      ${glslFloat(SPECKLE_RESIDUAL_GAIN)} * speckleResidual(matSc);
    zr = mixed.x;
    zi = mixed.y;
#ifndef SCATTER_FIELD
    zr1 = mixed.z;
    zi1 = mixed.w;
#endif
  }
  // bright grains of the parenchyma (decision 145): the coefficient (0–1) of a sparse coherent component, the same in
  // every look, scaled by σ in pass B. Its lattice is anchored in tissue coordinates at the tissue's grain frequency;
  // across the plane its cell is the slice thickness where that is coarser, as for the scatterer phasor
  float gcoef = 0.0;
#ifndef SCATTER_FIELD
  // Point scatterers use their own strong population instead of the grain lattice (decision 356).
  if (parenchyma) {
    float gf = props.w;
    vec3 gMat = matSc;
    if (s.myo.u < 0.0 && s.tissue == T_MYO && s.structure >= S_LV_SEPT && s.structure <= S_LV_APEX) {
      gMat = MYO_SHEET_TANG_SCALE * s.m + (MYO_SHEET_NORM_SCALE - MYO_SHEET_TANG_SCALE) * dot(s.m, s.n) * s.n;
    }
    vec3 gq = gMat * gf - (gf - min(gf, scatterElevFreq)) * dot(gMat, nrm) * nrm + GRAIN_OFFSET;
    // the slice holds two or three grain cells across, whose coherent echoes add: the mean (¼ ½ ¼) of three
    // independent grain fields, as in the CPU renderer (grainCoef)
    gcoef = 0.25 * grainAbove(lat(gq, 0)) + 0.5 * grainAbove(lat(gq, 1)) + 0.25 * grainAbove(lat(gq, 2));
    gcoef *= bundle;
  }
#endif
  float lungFlag = s.tissue == T_LUNG ? 1.0 : 0.0;
  // two-way amplitude loss integrated over the sample's length for every tissue, bone and habitus chest-wall excess included
  float wallExtraDb = (!inHeart && (s.tissue == T_FAT || s.tissue == T_MUSCLE)) ? CHEST_WALL_ATTEN_DB * WINDOW_ATTEN : 0.0;
  float loss = s.structure == S_STERNUM && s.tissue == T_CART ? STERNOCOSTAL_ATTEN_DB : props.z + wallExtraDb;
  float attenNp = ATTEN_NP_PER_DB * loss * F_ATTEN * dr;
  float mineralFill = s.mineralFraction;
  float txFill = s.mineralFraction;
  if (ELEV_N > 1.0 && (AV_CALC > 0.0 || MV_CALC > 0.0)) {
    // Side plane z: negative wall detachment, [0, 0.25] mineral, 1 lung.
    float left = texelFetch(uMineralLeft, ivec2(si, li), 0).z;
    float right = texelFetch(uMineralRight, ivec2(si, li), 0).z;
    float wSide = elevSideWeightAt(HARM, r);
    float txSide = elevSideWeightAt(0.0, r);
    txFill *= 1.0 - 2.0 * txSide;
    if (left > 0.0 && left <= 0.25) txFill += txSide * (4.0 * left);
    if (right > 0.0 && right <= 0.25) txFill += txSide * (4.0 * right);
    mineralFill *= 1.0 - 2.0 * wSide;
    if (left > 0.0 && left <= 0.25) mineralFill += wSide * (4.0 * left);
    if (right > 0.0 && right <= 0.25) mineralFill += wSide * (4.0 * right);
  }
  if (HARM > 0.5 && mineralFill > 0.0) {
    float incidence = s.mineralFraction > 0.0 && (s.structure == S_AV || s.structure == S_MV_ANN)
      ? dot(s.n, dirH) : 1.0;
    mineralFill = harmonicMineralFill(mineralFill, incidence);
  }
  // Pack the fundamental mineral fill into the unused half-unit below each region.
  // The body [0.5,1] and cardiac [1.5,2] tests in L/P/B remain disjoint.
  float region = (inHeart ? 2.0 : 1.0) - 0.5 * txFill;
  float echo = lungFlag > 0.5 ? (s.structure == S_LUNG ? lungBoundaryEchoWeight(pT, recess) : 1.0) : sigma;
  outA = vec4(echo, attenNp, lungFlag > 0.5 ? 1.0 : -mineralFill, region);
  outB = vec4(float(s.structure) / 255.0, float(s.tissue) / 255.0, s.extra, float(s.segment) / 255.0);
  outC = vec4(specular, zr, zi, gcoef);
  float wallMotion = 0.0;
  if (s.structure >= S_LV_SEPT && s.structure <= S_LV_APEX) {
    vec3 reference = s.m;
    reference.z += LV_LEN; // analytic myocardial material is measured from the apex
    wallMotion = dot(pH - reference, dirH);
  }
  float wallSource = chestWallSource(s.structure, specular);
  if (wallSource > 0.0) wallSource *= focusingGain(r, FOCUS);
  outD = vec4(zr1, zi1, wallMotion, wallSource);
  // Pass L only indexes .z for LV walls. IAS samples carry membrane pressure for recovery in B.
  if (s.tissue == T_VALVE) outD.z = s.membraneCm > 0.0 ? 1.0 : 0.0;
  if (s.structure == S_IAS) outD.z = iasGain;
}
`;

/**
 * Lightweight elevation side-plane pass A (uElevK = ±1): evaluates anatomy classification and local
 * backscatter σ + specular echo only, skipping all scatterer phasor/grain noise lookups and second-look
 * computations. Writes one RGBA16F target. z holds 1 for lung, a quarter of mineral fill or a negative wall displacement.
 */
export const GLSL_PASS_A_SIDE_MAIN = /* glsl */ `${GLSL_PASS_A_SHARED}
layout(location = 0) out vec4 outSide; // sigma, specular, mineral/lung/displaced wall, region

void main() {
${GLSL_PASS_A_CLASSIFY}
  if (!inBody) {
    outSide = vec4(0.0);
    return;
  }
  if (s.tissue == T_LUNG) {
    outSide = vec4(0.0, 0.0, 1.0, 1.0);
    return;
  }
${GLSL_PASS_A_ECHO}
  // For a laminar root wall, compare elevation parallax against one on-plane resolution cell; for en-face
  // out-of-plane walls (smoothstep(0.5, 0.68, |n · nrm|)), tag outSide.w so Pass B suppresses each pair strictly
  // without cross-coupling:
  //   sideTag = 2.0: S_AO_ROOT vessel wall -> consumed by S_AO_ROOT / S_LVOT / S_LAA
  //   sideTag = 3.0: S_LA_WALL myocardium -> consumed by S_LA_CAV / S_LAA
  //   sideTag = 4.0: S_RA_WALL myocardium -> consumed by S_RA_CAV
  //   sideTag = 5.0: S_ASC_AO vessel wall -> consumed by S_ASC_AO
  //   sideTag = 6.0: S_RV_WALL myocardium -> consumed by S_RV_CAV / S_RVOT
  float detached = 0.0;
  float sideTag = inHeart ? 2.0 : 1.0;
  if (inHeart && s.structure == S_AO_ROOT && s.tissue == T_VESSEL) {
    float axial = dr * dot(s.n, dirH);
    float lateral = max(r * SECTOR / LINES, beamHalfWidthCm(r, FOCUS)) * dot(s.n, perpH);
    float cell = max(0.0001, length(vec2(axial, lateral)));
    vec3 rootAxis = vec3(P(AO_JOIN_BASE + 3), P(AO_JOIN_BASE + 4), P(AO_JOIN_BASE + 5));
    float alongRoot = dot(dirH, rootAxis);
    // Only the end-on lumen is vulnerable to a second sinus rim. A transverse beam resolves its two wall transitions.
    float endOn = smoothstep(0.5, 0.75, alongRoot * alongRoot);
    detached = endOn * smoothstep(cell, 2.0 * cell, e * abs(dot(s.n, nrm)));
  } else if (inHeart && s.structure == S_ASC_AO && s.tissue == T_VESSEL) {
    detached = smoothstep(0.5, 0.68, abs(dot(s.n, nrm)));
    sideTag = 5.0;
  } else if (inHeart && s.structure == S_LA_WALL && s.tissue == T_MYO) {
    detached = smoothstep(0.5, 0.68, abs(dot(s.n, nrm)));
    sideTag = 3.0;
  } else if (inHeart && s.structure == S_RA_WALL && s.tissue == T_MYO) {
    detached = smoothstep(0.5, 0.68, abs(dot(s.n, nrm)));
    sideTag = 4.0;
  } else if (inHeart && s.structure == S_RV_WALL && s.tissue == T_MYO) {
    detached = smoothstep(0.5, 0.68, abs(dot(s.n, nrm)));
    sideTag = 6.0;
  }
  outSide = vec4(sigma, specular, s.mineralFraction > 0.0 ? 0.25 * s.mineralFraction : -detached, sideTag);
}
`;

/** Shared beam attenuation half-window in lines for Pass P and Pass B (mirrors beamMarch.ts beamWindowHalfLines). */
const GLSL_BEAM_WINDOW_FN = /* glsl */ `
int beamWindowHalfLines(float r, float dTheta) {
  const int kMax = int(BEAM_ATTEN_MAX_LINES);
  int baseK = min(kMax, min(int(floor(BEAM_ATTEN_MAX_HALF_ANGLE_RAD / dTheta + 0.5)),
                            int(floor(beamHalfWidthCm(r, FOCUS) / max(BEAM_ATTEN_MIN_ARC_CM, r * dTheta) + 0.5))));
  return min(kMax, int(floor(float(baseK) * (1.0 + 0.55 * TX_APERTURE_SPREAD) + 0.5)));
}
`;

/** One fragment per scan line. Cache the sub-sample geometry and the two distinct
 * propagation factors once, independently of the number of delayed samples. */
export const GLSL_PASS_R_MAIN = /* glsl */ `
uniform sampler2D uPassA; // P
uniform sampler2D uPassB; // A ids
uniform sampler2D uDead;
uniform sampler2D uMineral;
uniform sampler2D uPencilMineral;
layout(location = 0) out vec4 outRay;  // range, coherence, boundary weight, pencil pressure
layout(location = 1) out vec4 outPath; // index, aperture transmission, soft reference, wall
${GLSL_BOUNDARY_WEIGHT}
void main() {
  int li = int(gl_FragCoord.y);
  int last = int(SAMPLES) - 1;
  vec4 end = texelFetch(uDead, ivec2(last, li), 0);
  int k = end.x > 0.5 ? int(end.z + 0.5) : last;
  ivec2 loc = ivec2(k, li);
  vec4 a = texelFetch(uPassA, loc, 0);
  outRay = vec4(0.0);
  outPath = vec4(-1.0);
  if (a.z < 0.5 || a.w < 0.5) return;
  float dr = DEPTH / SAMPLES;
  float ct = P(LINE_TRIG_BASE + 2 * li), sn = P(LINE_TRIG_BASE + 2 * li + 1);
  vec3 fwd = vec3(B_FX, B_FY, B_FZ), latDir = vec3(B_LX, B_LY, B_LZ), elev = vec3(B_NX, B_NY, B_NZ);
  vec3 origin = vec3(B_OX, B_OY, B_OZ) + elev * ELEV_OFFSET;
  vec3 dir = fwd * ct + latDir * sn;
  vec2 hit = pleuralIntersection(origin, dir, latDir * ct - fwd * sn, elev, (float(k) + 0.5) * dr, dr);
  vec3 p = origin + dir * hit.x;
  float echo = 1.0;
  if (int(texelFetch(uPassB, loc, 0).x * 255.0 + 0.5) == S_LUNG) {
    vec3 v = p - vec3(HF_OX, HF_OY, HF_OZ);
    vec3 h = vec3(dot(v, vec3(HF_EXX, HF_EXY, HF_EXZ)), dot(v, vec3(HF_EYX, HF_EYY, HF_EYZ)),
      dot(v, vec3(HF_EZX, HF_EZY, HF_EZZ)));
    echo = lungBoundaryEchoWeight(p, leftPosteriorPleuralRecess(h));
  }
  vec4 pencil = texelFetch(uDead, loc, 0);
  float pathT = pencil.y * texelFetch(uPencilMineral, loc, 0).x;
  float drop = P(LINE_DROP_BASE + li);
  float stepT = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * F_ATTEN * dr);
  float t = drop, wall = -1.0, soft = drop;
  for (int j = 0; j < k; j++) {
    vec4 q = texelFetch(uPassA, ivec2(j, li), 0);
    if (q.w < 0.5) continue;
    t = max(TRANSMISSION_FLOOR, drop * q.y);
    if (q.w > 1.0 && wall < 0.0) wall = min(1.0, t / soft);
    soft = max(TRANSMISSION_FLOOR, soft * stepT);
    t *= texelFetch(uMineral, ivec2(j, li), 0).x;
  }
  float softRef = max(TRANSMISSION_FLOOR, wall > 0.0 ? soft * wall : soft);
  // Negative marks fluid, zero an entirely extracardiac path.
  outPath = vec4(float(k), t, pencil.x > 0.125 ? -softRef : (wall > 0.0 ? softRef : 0.0), wall);
  outRay = vec4(hit.x, pleuralCoherence(hit.y), echo, pathT);
}
`;

export const GLSL_PASS_B_MAIN = /* glsl */ `
uniform sampler2D uPleuralRay;
uniform sampler2D uPleuralPath;
uniform sampler2D uPassA;
uniform sampler2D uPassB;
uniform sampler2D uPassC;
uniform sampler2D uSideA;   // pass A side (sigma, specular, lungFlag, inBody) on elevation plane −e
uniform sampler2D uSideB;   // pass A side (sigma, specular, lungFlag, inBody) on elevation plane +e
uniform sampler2D uMineral; // pass P: B-mode mineral ratio and complete T11
uniform sampler2D uDead;    // pass L: (dead, pencil, lungEntryK or negative LV wall index, bodyCountBeforeSi)
uniform sampler2D uPassD;   // second look, LV travel / valve cell / IAS gain, chest-wall interface pressure
uniform sampler2D uPsf;     // centre of row 1 + si: .b diffuse scale, .a coherent axial peak scale
layout(location = 0) out vec4 outSig;   // first look re, transmission, im, Doppler transmission
layout(location = 1) out vec4 outIds;   // structure, tissue, fundamental transmission code, LV segment (all /255)
layout(location = 2) out vec4 outSig2;  // complex signal of the second look re, im, 0, 1
${GLSL_BEAM_WINDOW_FN}

// src/simulator/renderer/acoustic/acoustics.ts: secVentricularGain
float secVentricularGain(float lvApex) {
  float inflowFade = smoothstep(0.0, 0.14, lvApex);
  float filling = inflowFade * (0.2 + 0.8 * clamp(lvApex / 0.70, 0.0, 1.0));
  return filling * (1.0 - 0.45 * smoothstep(0.48, 0.87, lvApex));
}

// src/simulator/renderer/acoustic/acoustics.ts: secFilaments
float secFilaments(float x, float y, float z, float bend, int chamber) {
  bool lv = chamber == S_LV_CAV;
  float roll = x + 0.65 * acousticCos(y - 0.33 * z) + 2.1 * bend;
  float eddy = (lv ? 0.72 : 0.68) * z - 1.1 * acousticSin(roll) + 0.45 * acousticCos(y - 0.46 * z) + 6.1 * bend;
  float stream = roll + (lv ? 1.25 : 1.45) * acousticSin(eddy) + 1.5 * bend;
  float shear = acousticCos(y - x + 1.16 * z);
  float coarse = lv ? 0.43 - 0.27 * acousticCos(stream) : 0.39 + 0.32 * acousticSin(stream);
  float middle = acousticCos(3.0 * stream + 2.0 * y - 1.42 * z - 1.25 * shear);
  float fine = acousticSin(7.0 * stream - 3.0 * y + 1.57 * z + 2.1 * shear);
  float density = clamp(coarse + 0.075 * middle + 0.068 * fine + 0.22 * bend, 0.0, 1.0);
  return SEC_BASE_FLOOR + (1.0 - SEC_BASE_FLOOR) * density * density;
}

float txCode(float tx) {
  return clamp(floor(-log(clamp(tx, 1e-4, 1.0)) / ${glslFloat(TRANS_K)} * 255.0 + 0.5), 0.0, 255.0) / 255.0;
}

vec2 lungEntryTransmission(int lineIdx, int entryK, float lineDrop) {
  for (int k = entryK - 1; k >= 0; k--) {
    vec4 ap = texelFetch(uPassA, ivec2(k, lineIdx), 0);
    if (ap.w >= 0.5) {
      vec2 paths = texelFetch(uMineral, ivec2(k, lineIdx), 0).rg;
      return vec2(max(TRANSMISSION_FLOOR, lineDrop * ap.y) * paths.x, paths.y);
    }
  }
  return vec2(lineDrop);
}

float pleuraReflect(int li, float r, float entryT, float coh, float steerG) {
  return steerG * entryT * (PLEURA_BASE + PLEURA_AMP * lat(vec3(float(li) * PLEURA_LINE_FREQ, r * PLEURA_DEPTH_FREQ, PLEURA_Z), 0)) * pleuralPressure(coh) * pleuraFarAberration(r);
}

vec4 reverbPhasors(int li, float r) {
  float px2 = float(li) * REVERB_PHASOR_LINE_FREQ, pr = r * SCATTER_FREQ;
  vec3 rp = vec3(px2, pr, REVERB_PHASOR_RE_A_Z);
  float zr2 = (lat(rp, 0) + lat(vec3(px2, pr * SCATTER_FREQ_RATIO, 0.0) + REVERB_PHASOR_RE_B, 1) - 1.0) * PHASOR_NORM;
  float zi2 = (lat(vec3(px2, pr, 0.0) + REVERB_PHASOR_IM_A, 2) + lat(vec3(px2, pr * SCATTER_FREQ_RATIO, 0.0) + REVERB_PHASOR_IM_B, 0) - 1.0) * PHASOR_NORM;
  float zr3 = (lat(rp + LOOK_SHIFT_1, 0) + lat(vec3(px2, pr * SCATTER_FREQ_RATIO, 0.0) + REVERB_PHASOR_RE_B + LOOK_SHIFT_1, 1) - 1.0) * PHASOR_NORM;
  float zi3 = (lat(vec3(px2, pr, 0.0) + REVERB_PHASOR_IM_A + LOOK_SHIFT_1, 2) + lat(vec3(px2, pr * SCATTER_FREQ_RATIO, 0.0) + REVERB_PHASOR_IM_B + LOOK_SHIFT_1, 0) - 1.0) * PHASOR_NORM;
  return vec4(zr2, zi2, zr3, zi3);
}

float reverbMod(int li, float r) {
  float theta = -0.5 * SECTOR + SECTOR * (float(li) + 0.5) / max(1.0, LINES);
  float fine = lat(vec3(float(li) * REVERB_MOD_LINE_FREQ, r * REVERB_MOD_DEPTH_FREQ, REVERB_MOD_Z), 2);
  float streamer = lat(vec3(theta * REVERB_STREAM_ANGLE_FREQ, r * REVERB_STREAM_DEPTH_FREQ, REVERB_STREAM_Z), 1);
  return reverbEnvMod(fine, streamer);
}

float windowClutterAt(int li) {
  float theta = -0.5 * SECTOR + SECTOR * (float(li) + 0.5) / max(1.0, LINES);
  float n = lat(vec3(B_OX * CLUTTER_WIN_ORIGIN_FREQ + theta * CLUTTER_WIN_ANGLE_FREQ, (B_OY + B_OZ) * CLUTTER_WIN_ORIGIN_FREQ, CLUTTER_WIN_OFFSET_Z), 0);
  return windowClutterMod(n);
}

// Mirrors beamMarch.ts. Pass A classifies behind lung, where the CPU stops tracing.
float wallEchoAt(int li, int si, float order, int entryK) {
  float x = (float(si) + 0.5) / order - 0.5;
  int k = int(floor(x));
  float a = k < entryK ? texelFetch(uPassD, ivec2(k, li), 0).w : 0.0;
  float b = k + 1 < entryK ? texelFetch(uPassD, ivec2(k + 1, li), 0).w : 0.0;
  return mix(a, b, x - float(k));
}

float chestWallReverbAt(int li, int si, float r, int entryK) {
  if (si < 2 || r >= CLUTTER_MAX_CM) return 0.0;
  float second = wallEchoAt(li, si, 2.0, entryK);
  float third = wallEchoAt(li, si, 3.0, entryK);
  if (second == 0.0 && third == 0.0) return 0.0;
  return chestWallMultiples(r, HARM, second, third) * windowClutterAt(li) * CLUTTER;
}

// Unresolved source before path loss. Arcs come only from the measured wall above.
float chestWallClutter(int li, float r) {
  float cm = 0.0;
  if (r < CLUTTER_MAX_CM) {
    float nearScale = HARM > 0.5 ? CLUTTER_THI_NEAR_SCALE : CLUTTER_FUND_NEAR_SCALE;
    float fade = smoothstep(0.0, CLUTTER_DECAY_CM, CLUTTER_MAX_CM - r);
    cm = fade * exp(-r / CLUTTER_DECAY_CM) * nearScale * (CLUTTER_BASE + CLUTTER_AMP * lat(vec3(B_OX * CLUTTER_MOD_FREQ + float(li) * CLUTTER_MOD_LINE_FREQ, B_OY * CLUTTER_MOD_FREQ + B_OZ * CLUTTER_MOD_FREQ, r * CLUTTER_MOD_DEPTH_FREQ), 2));
  }
  // decision 296: texture comes from the incoherent phasors and receive PSF, not coarse image-plane spots;
  // windowClutterAt applies purely 1D angular intercostal variation (constant along r, unit mean).
  cm += chestWallDiffuseHaze(r, TH_CHESTWALL, HARM);
  return cm * windowClutterAt(li) * CLUTTER;
}

// src/simulator/renderer/acoustic/acoustics.ts: interfaceTailSource
float interfaceTailSource(float specular, float extraReflect) {
  float sp = max(0.0, specular - SPEC_TAIL_THRESHOLD) * SPEC_TAIL_GAIN;
  float ca = max(0.0, (extraReflect - CALCIUM_ATTEN_THRESHOLD) / (1.0 - CALCIUM_ATTEN_THRESHOLD)) * CALC_TAIL_GAIN;
  return sp + min(CALC_TAIL_GAIN, ca);
}

float valveSnapAt(int sid) {
  if (sid == S_MV_ANT || sid == S_MV_POST) return MV_SNAP;
  if (sid == S_AV) return AV_SNAP;
  if (sid == S_TV) return TV_SNAP;
  if (sid == S_PV) return PV_SNAP;
  return 0.0;
}

float lineDhzAt(int lineIdx) {
  float ctL = P(LINE_TRIG_BASE + 2 * lineIdx), snL = P(LINE_TRIG_BASE + 2 * lineIdx + 1);
  vec3 dirL = vec3(B_FX, B_FY, B_FZ) * ctL + vec3(B_LX, B_LY, B_LZ) * snL;
  return dot(dirL, vec3(HF_EZX, HF_EZY, HF_EZZ));
}

float pleuralGrazingAt(int li) {
  float dz = B_FZ * P(LINE_TRIG_BASE + 2 * li) + B_LZ * P(LINE_TRIG_BASE + 2 * li + 1);
  return 1.0 - smoothstep(0.14, 0.36, abs(dz));
}

// Same fractional impulse and delayed PSF integral as drawLungFrame.
// A received look has a common random phase, while each pencil carries its
// own depth, incidence and round-trip loss. Do not average ranges.
vec4 lungSignal(int li, int si, float r, float dr, float steerG, bool dead) {
  int K = beamWindowHalfLines(r, SECTOR / LINES);
  float weight = 0.0, specReturn = 0.0, diffuse = 0.0;
  vec4 centre = texelFetch(uPleuralRay, ivec2(0, li), 0);
  float lungEntryR = centre.x;
  float longAxisCos = lineDhzAt(li);
  float sinT = P(LINE_TRIG_BASE + 2 * li + 1);
  float screenIm = P(LINE_SCREEN_BASE + 2 * li + 1);
  float modulation = reverbMod(li, r);
  float late = reverbMod(li, r - lungEntryR);
  float rough = sqrt(late);
  for (int j = -K; j <= K; j++) {
    int q = li + j;
    if (q < 0 || q >= int(LINES)) continue;
    vec4 path = texelFetch(uPleuralPath, ivec2(0, q), 0);
    int k = int(path.x);
    if ((k < 0 || k > si) && texelFetch(uPassA, ivec2(si, q), 0).w < 0.5) continue;
    float w = pleuralRayWeight(float(j), float(K));
    weight += w;
    if (k < 0 || k > si + 1) continue;
    vec4 ray = texelFetch(uPleuralRay, ivec2(0, q), 0);
    float qEntryR = ray.x, qEntryT = path.y, qSoftRef = abs(path.z);
    float qPlGain = 1.0, qRevGain = 1.0;
    if (path.z > 0.0) {
      float dhz = lineDhzAt(q);
      qPlGain = pleuralBloodEnhanceGain(qEntryT, qSoftRef, dhz, qEntryR, FOCUS);
      qPlGain *= retroAtrialGain(qEntryT, qSoftRef, dhz, qEntryR, 0.85);
      qRevGain = sqrt(periBloodEnhanceGain(qEntryT, qSoftRef, dhz));
    } else if (path.z < 0.0) {
      qPlGain = effusionEnhanceCap(qEntryT, qSoftRef);
      qRevGain = sqrt(qPlGain);
    }
    if (si <= k) {
      float fraction = k == 0 ? 1.0 : max(0.0, 1.0 - abs(r - qEntryR) / dr);
      float peakScale = texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS, si + 1), 0).a;
      specReturn += peakScale * w * fraction * ray.z * pleuraReflect(li, qEntryR, qEntryT, ray.y, steerG) * qPlGain;
    } else {
      float gain = w * steerG * qEntryT * qRevGain;
      float early = pleuralDiffuseModulation(r, qEntryR, modulation, HARM);
      float multiple = gain * pleuralApertureEcho(r, qEntryR, ray.w, ray.y * ray.z, sinT, screenIm);
      specReturn += 0.8 * multiple;
      float scatter = 4.2 * (1.0 - ray.y) * abs(sinT);
      float feedback = 0.5 + 0.25 * ray.y * max(0.0, path.w);
      float delayed = min(3.0, (late * feedback + rough * scatter) / (1.0 + 0.8 * abs(screenIm)));
      diffuse += 0.6 * multiple + gain * (pleuralCoda(r, qEntryR, sqrt(0.5) * early, delayed, F_ATTEN)
        + pleuralHaze(r, qEntryR, qEntryT / P(LINE_DROP_BASE + q), ray.y, late, longAxisCos));
    }
  }
  specReturn /= weight;
  diffuse /= weight;
  if (dead) {
    vec4 path = texelFetch(uPleuralPath, ivec2(0, li), 0);
    float drop = P(LINE_DROP_BASE + li);
    float grazing = pleuralGrazingAt(li);
    float latHz = dot(vec3(B_LX, B_LY, B_LZ), vec3(HF_EZX, HF_EZY, HF_EZZ));
    float broad = max(smoothstep(0.7, 0.95, abs(latHz)), smoothstep(5.3, 6.5, B_OY));
    float axis = abs(longAxisCos);
    float recessLength = max(0.85 * smoothstep(0.5, 0.7, axis), broad * (0.5 + 0.5 * smoothstep(0.1, 0.4, axis)));
    float aperture = (steerG + 0.4 * grazing * (1.0 - steerG)) * recessLength;
    float tail = late + 0.3 * (1.0 - grazing) * (modulation - late);
    diffuse += smoothstep(3.0, 4.0, lungEntryR) * smoothstep(0.05, 0.9, r - lungEntryR) * aperture * drop *
      pleuralRecessPressure(r, path.y / drop, tail, F_ATTEN, 0.33 * grazing, TH_APICAL_NOTCH);
    if (CLUTTER > 0.0) {
      int lungEntryK = int(path.x);
      float softR = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * F_ATTEN * r);
      float loss = (path.w < 0.0 ? min(softR, path.y) : drop * softR * path.w)
        * lungClutterDecay(r, lungEntryR, steerG);
      diffuse += chestWallClutter(li, r) * chestWallPathSurvival(r, HARM) * loss;
      specReturn += chestWallReverbAt(li, si, r, lungEntryK) * loss;
    }
  }
  return vec4(specReturn, 0.0, specReturn, 0.0) + diffuse * reverbPhasors(li, r);
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  float dr = DEPTH / SAMPLES;
  float drop = P(LINE_DROP_BASE + li);
  float steerG = steeringGain(P(LINE_TRIG_BASE + 2 * li + 1), STEER_K_TX, STEER_K_RX);
  vec4 dL = texelFetch(uDead, ivec2(si, li), 0);
  vec4 a = texelFetch(uPassA, ivec2(si, li), 0);
  vec4 b = texelFetch(uPassB, ivec2(si, li), 0);
  float r = (float(si) + 0.5) * dr;
  bool dead = dL.x > 0.5;
  bool seenFluid = (dL.x - (dead ? 1.0 : 0.0)) > 0.125;
  if (dead || (a.w > 0.5 && a.z > 0.5)) {
    vec4 signal = lungSignal(li, si, r, dr, steerG, dead);
    float tr = dead ? 0.0 : texelFetch(uPleuralPath, ivec2(0, li), 0).y;
    float tx = dead ? 0.0 : lungEntryTransmission(li, si, drop).y;
    outSig = vec4(signal.x, tr, signal.y, tx);
    outSig2 = vec4(signal.zw, 0.0, 1.0);
    outIds = dead ? vec4(float(S_LUNG) / 255.0, float(T_LUNG) / 255.0, 1.0, 0.0) : vec4(b.xy, txCode(tx), b.w);
    return;
  }
  // O(1) soft-tissue transmission from pass L's body-sample count before si (or before lung entry)
  float softStep = exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * F_ATTEN * dr);
  float softTransmission = max(TRANSMISSION_FLOOR, drop * pow(softStep, dL.w));
  if (a.w < 0.5) {
    vec2 tr = lungEntryTransmission(li, si, drop);
    outSig = vec4(0.0, tr.x, 0.0, tr.y);
    outSig2 = vec4(0.0, 0.0, 0.0, 1.0);
    outIds = vec4(0.0, 0.0, txCode(tr.y), 0.0);
    return;
  }
  float transmission = max(TRANSMISSION_FLOOR, drop * a.y);
  float clutterWall = -1.0;
  {
    int stIdWall = int(b.x * 255.0 + 0.5);
    int tidWall = int(b.y * 255.0 + 0.5);
    bool needHeartWall = CLUTTER > 0.0 || (tidWall == T_MYO && stIdWall >= S_LV_SEPT && stIdWall <= S_LV_APEX) || seenFluid ||
      a.z > 0.5 || tidWall == T_PERI || stIdWall == S_PERI_FAT || stIdWall == S_POST_MEDIAST || stIdWall == S_DESC_AO || stIdWall == S_LA_WALL;
    if (needHeartWall && a.w > 0.5) {
      float st = drop;
      for (int k = 0; k < 1024; k++) {
        if (k >= si) break;
        vec4 ap = texelFetch(uPassA, ivec2(k, li), 0);
        if (ap.w < 0.5) continue;
        float tr = max(TRANSMISSION_FLOOR, drop * ap.y);
        if (ap.w > 1.0) { clutterWall = min(1.0, tr / st); break; }
        st = max(TRANSMISSION_FLOOR, st * softStep);
      }
    }
  }
  vec4 c = texelFetch(uPassC, ivec2(si, li), 0);
  vec4 d = texelFetch(uPassD, ivec2(si, li), 0);
  float sigma = a.x;
  float specular = c.x;
  // a valve membrane takes no elevation average: the side planes miss it (decision 147)
  int tid = int(b.y * 255.0 + 0.5);
  if (ELEV_N > 1.0 && tid != T_VALVE && tid != T_CHORDAE) { // three elevation samples (high tier); one otherwise
    // slice thickness: weighted mean of σ and specular over the three elevation planes (0.25/0.50/0.25 fundamental;
    // THI ramps 0.10/0.80/0.10 near -> 0.15/0.70/0.15 far); side samples outside the body or in lung are dropped.
    // A side-plane wall seen through blood contributes only where its return overlaps the resolution cell.
    vec4 sa = texelFetch(uSideA, ivec2(si, li), 0);
    vec4 sb = texelFetch(uSideB, ivec2(si, li), 0);
    int sid = int(b.x * 255.0 + 0.5);
    if (tid == T_BLOOD) {
      if (sid == S_AO_ROOT || sid == S_LVOT) {
        vec2 central = vec2(sigma, specular);
        if (sa.w < 2.5) sa.xy = mix(sa.xy, central, max(0.0, -sa.z));
        if (sb.w < 2.5) sb.xy = mix(sb.xy, central, max(0.0, -sb.z));
      } else if (sid == S_LA_CAV) {
        vec2 central = vec2(sigma, specular);
        if (sa.w > 2.5 && sa.w < 3.5) sa.xy = mix(sa.xy, central, max(0.0, -sa.z));
        if (sb.w > 2.5 && sb.w < 3.5) sb.xy = mix(sb.xy, central, max(0.0, -sb.z));
      } else if (sid == S_LAA) {
        vec2 central = vec2(sigma, specular);
        if (sa.w < 3.5) sa.xy = mix(sa.xy, central, max(0.0, -sa.z));
        if (sb.w < 3.5) sb.xy = mix(sb.xy, central, max(0.0, -sb.z));
      } else if (sid == S_RA_CAV) {
        vec2 central = vec2(sigma, specular);
        if (sa.w > 3.5 && sa.w < 4.5) sa.xy = mix(sa.xy, central, max(0.0, -sa.z));
        if (sb.w > 3.5 && sb.w < 4.5) sb.xy = mix(sb.xy, central, max(0.0, -sb.z));
      } else if (sid == S_ASC_AO) {
        vec2 central = vec2(sigma, specular);
        if (sa.w > 4.5 && sa.w < 5.5) sa.xy = mix(sa.xy, central, max(0.0, -sa.z));
        if (sb.w > 4.5 && sb.w < 5.5) sb.xy = mix(sb.xy, central, max(0.0, -sb.z));
      } else if (sid == S_RV_CAV || sid == S_RVOT) {
        vec2 central = vec2(sigma, specular);
        if (sa.w > 5.5) sa.xy = mix(sa.xy, central, max(0.0, -sa.z));
        if (sb.w > 5.5) sb.xy = mix(sb.xy, central, max(0.0, -sb.z));
      }
    }
    float wSide = elevSideWeightAt(HARM, r);
    float wCenter = 1.0 - 2.0 * wSide;
    float accS = sigma * wCenter, accP = specular * wCenter, wsum = wCenter;
    if (sa.w > 0.5 && sa.z < 0.5) { accS += wSide * sa.x; accP += wSide * sa.y; wsum += wSide; }
    if (sb.w > 0.5 && sb.z < 0.5) { accS += wSide * sb.x; accP += wSide * sb.y; wsum += wSide; }
    sigma = accS / wsum;
    specular = accP / wsum;
  }
  // Spontaneous echo contrast ("smoke" / SEC) in low-flow stasis chambers (computed here in lightweight Pass B
  // rather than Pass A / Pass A Side to keep Pass A's SwiftShader footprint untouched).
  if (tid == T_BLOOD && (SEC_LA > 0.0 || SEC_LV > 0.0)) {
    int sid = int(b.x * 255.0 + 0.5);
    float ct = P(LINE_TRIG_BASE + 2 * li), sn = P(LINE_TRIG_BASE + 2 * li + 1);
    vec3 dirT = vec3(B_FX, B_FY, B_FZ) * ct + vec3(B_LX, B_LY, B_LZ) * sn;
    vec3 pT = vec3(B_OX, B_OY, B_OZ) + dirT * r + vec3(B_NX, B_NY, B_NZ) * ELEV_OFFSET;
    vec3 dp = pT - vec3(HF_OX, HF_OY, HF_OZ);
    vec3 pH = vec3(
      dot(dp, vec3(HF_EXX, HF_EXY, HF_EXZ)),
      dot(dp, vec3(HF_EYX, HF_EYY, HF_EYZ)),
      dot(dp, vec3(HF_EZX, HF_EZY, HF_EZZ))
    );
    float sec = 0.0;
    if (sid == S_LA_CAV) {
      sec = SEC_LA;
    } else if (sid == S_LAA) {
      sec = min(1.0, SEC_LA * SEC_LAA_BOOST);
    } else if (sid == S_LV_CAV && SEC_LV > 0.0) {
      float lvApex = (pH.z - ZANN) / max(1.0, LENGTH_NOW);
      sec = SEC_LV * secVentricularGain(lvApex);
    }
    if (sec > 0.0) {
      // fresh blood the mitral inflow brings has not aggregated: cleared about the orifice (atrium) or the inflow axis
      vec2 dm = pH.xy - vec2(MVL_CX + SWING_X, MVL_CY);
      float dmz = sid == S_LV_CAV ? 0.0 : pH.z - ZANN;
      float keep = 1.0 - SEC_ORIFICE_CLEAR * SEC_SHEAR * exp(-(dot(dm, dm) + dmz * dmz) / (2.0 * SEC_ORIFICE_SIGMA_CM * SEC_ORIFICE_SIGMA_CM));
      float sx = (sid == S_LV_CAV ? -pH.x : pH.x) * SEC_FREQ + (sid == S_LV_CAV ? SEC_SHIFT * SEC_DRIFT_X : SEC_SHIFT * SEC_DRIFT_Y);
      float sy = pH.y * SEC_FREQ - SEC_SHIFT * SEC_DRIFT_Y;
      float bend = lat(pH * 0.45 + 0.25 * vec3(acousticCos(sy), acousticSin(sx), 0.0), 2) - 0.5;
      sigma += sec * keep * SEC_GAIN * secFilaments(sx, sy, pH.z * SEC_FREQ, bend, sid);
    }
  }
  // Sub-frame valve motion softening during rapid opening/closing snaps (mirrors sliceRenderer.ts)
  if (tid == T_VALVE) {
    float vSnap = valveSnapAt(int(b.x * 255.0 + 0.5));
    if (vSnap > 0.0) {
      specular *= 1.0 - VALVE_SNAP_SPEC_DROP * vSnap;
      sigma *= 1.0 + VALVE_SNAP_DIFFUSE_BOOST * vSnap;
    }
  }
  // Myocardial Cyclic Variation of Integrated Backscatter (CVIB): Mottley-Miller angular anisotropy
  // (full perpendicular to LV long axis in PLAX/PSAX, blunted along long axis in apical views) & akinetic segments;
  // Atrial walls & PV myocardial sleeves (LaWall/RaWall/IAS/PV) fill during ventricular systole and are excluded.
  if (tid == T_MYO) {
    int stId = int(b.x * 255.0 + 0.5);
    if (stId != S_LA_WALL && stId != S_RA_WALL && stId != S_IAS && stId != S_PVEIN) {
      int segId = int(b.w * 255.0 + 0.5);
      float segMotion = (segId >= 1 && segId <= 17 && P(SEG_AMP_BASE) > 0.0)
        ? min(1.0, P(SEG_AMP_BASE + segId))
        : 1.0;
      bool isLvWall = stId >= S_LV_SEPT && stId <= S_LV_APEX;
      if (isLvWall) {
        float ctC = P(LINE_TRIG_BASE + 2 * li), snC = P(LINE_TRIG_BASE + 2 * li + 1);
        vec3 dirTC = vec3(B_FX, B_FY, B_FZ) * ctC + vec3(B_LX, B_LY, B_LZ) * snC;
        float dhzC = dot(dirTC, vec3(HF_EZX, HF_EZY, HF_EZZ));
        sigma *= myoCvibGain(CONTRACTION, segMotion * myoCvibAniso(dhzC)) * lvApicalSheetGain(dhzC);
      } else {
        sigma *= myoCvibGain(CONTRACTION, segMotion);
      }
    }
  }
  // the beam's on-axis sensitivity at this depth: wide near the face, narrowest at the focus (decision 144), and the
  // elements' directivity as the line is steered (acoustics.ts steeringGain)
  float fg = focusingGain(r, FOCUS) * steerG;
  sigma *= fg;
  specular *= fg;
  // Same Float32 table as acoustic/psf.ts. Exclude leaflets already integrated by coaptationWeight.
  vec2 psfScale = texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS, si + 1), 0).ba;
  if ((tid == T_VALVE && d.z < 0.5) || tid == T_CHORDAE) specular *= psfScale.y;
  // short-range axial micro-reverberation (layer ringdown / comet-tail) behind strong specular & calcific reflectors,
  // plus subtle axial motion-blur trail behind rapidly snapping valve leaflets
  float td1 = exp(-dr / SPEC_TAIL_DECAY_CM), td = td1, tail = 0.0;
  for (int k = 1; k <= 3; k++) {
    int sk = si - k;
    if (sk < 0) break;
    vec4 pbK = texelFetch(uPassB, ivec2(sk, li), 0);
    float spK = texelFetch(uPassC, ivec2(sk, li), 0).x;
    float tSrc = interfaceTailSource(spK, pbK.z);
    if (int(pbK.y * 255.0 + 0.5) == T_VALVE) {
      tSrc += VALVE_SNAP_TRAIL_GAIN * valveSnapAt(int(pbK.x * 255.0 + 0.5)) * spK;
    }
    tail += tSrc * td;
    td *= td1;
  }
  if (tail > 0.0) {
    float tScaled = tail * fg;
    sigma += 0.65 * tScaled;
    specular += 0.35 * tScaled;
  }
  // Per-depth grid-density speckle scale (uPsf .b): normalizes coherent summation of neighbouring scatterer
  // phasors relative to the calibrated HIGH grid without altering specular interfaces or receiver noise.
  sigma *= psfScale.x;
  // the parenchymal grains: their coefficient from pass A over the σ of the slice (decision 145)
  int stIdG = int(b.x * 255.0 + 0.5);
  bool isLvMyoG = tid == T_MYO && stIdG >= S_LV_SEPT && stIdG <= S_LV_APEX;
  float grain = sigma * GRAIN_GAIN * (isLvMyoG ? lvMyoGrainScale(MYO_IB) : 1.0) * c.w;
  // Unit-drive H2, evaluated on the exclusive pencil prefix already available from pass L.
  float thiGain = HARM > 0.5 ? harmonicEchoGain(dL.y, dL.w * dr, FOCUS, F_ATTEN / HARMONIC_ATTEN_FACTOR) : 1.0;
  // Coherent multiples and unresolved multipath see the same chest-wall transmission.
  if (a.w > 1.0 && clutterWall < 0.0) clutterWall = min(1.0, transmission / softTransmission);
  float cm = 0.0, sourceClutter = 0.0, wallReturn = 0.0;
  if (CLUTTER > 0.0) {
    sourceClutter = chestWallClutter(li, r);
    // the wall's reverberation pays the wall's loss, at most the soft-tissue one, and past the heart's surface carries on
    // with the soft-tissue loss from what it had there (decision 312)
    float loss = (clutterWall < 0.0 ? min(transmission, softTransmission) : softTransmission * clutterWall) * min(1.0, thiGain);
    cm = sourceClutter * loss;
    wallReturn = chestWallReverbAt(li, si, r, si) * steerG * loss;
  }
  vec3 cc = vec3(B_OX * CLUTTER_FREQ + float(li) * CLUTTER_LINE_FREQ, B_OY * CLUTTER_FREQ + B_OZ * CLUTTER_FREQ, r * SCATTER_FREQ);
  float latFrac = LINES > 1.0 ? (float(li) / (LINES - 1.0)) * 2.0 - 1.0 : 0.0;
  float ringDown = transducerRingdown(r) * ringdownMod(HARM, latFrac); // concentric near-field transducer ring-down
  // one complex signal per compounding look: the scatterer and clutter phasors differ, the coherent echoes (specular,
  // grain, ring-down) do not (decision 145)
  // The chest-wall phase screen acts on both looks before lateral beamforming.
  // Ring-down is generated at the face and never crosses the wall.
  float screenRe = P(LINE_SCREEN_BASE + 2 * li), screenIm = P(LINE_SCREEN_BASE + 2 * li + 1);
  mat2 screen = mat2(screenRe, screenIm, -screenIm, screenRe);
  vec2 echo1 = screen * (sigma * c.yz + vec2(specular, 0.0) + vec2(grain, 0.0));
  vec2 echo2 = screen * (sigma * d.xy + vec2(specular, 0.0) + vec2(grain, 0.0));
  float sRe = echo1.x * thiGain + ringDown;
  float sIm = echo1.y * thiGain;
  float sRe2 = echo2.x * thiGain + ringDown;
  float sIm2 = echo2.y * thiGain;
  float echoGain = 1.0;
  if (stIdG == S_LA_WALL || stIdG == S_RA_WALL || stIdG == S_IAS) {
    float ctA = P(LINE_TRIG_BASE + 2 * li), snA = P(LINE_TRIG_BASE + 2 * li + 1);
    vec3 dirTA = vec3(B_FX, B_FY, B_FZ) * ctA + vec3(B_LX, B_LY, B_LZ) * snA;
    float dhzA = dot(dirTA, vec3(HF_EZX, HF_EZY, HF_EZZ));
    echoGain = atrialMyoShadowGain(transmission, softTransmission, dhzA, max(0.0, -a.z), stIdG == S_IAS ? d.z : 1.0);
    if (stIdG == S_IAS && softTransmission > transmission && transmission > 0.0003) {
      float lsIas = max(0.0, -a.z);
      float dhzIas = abs(dhzA);
      if (dhzIas > 0.7 && lsIas < 0.25 && transmission < 0.0022) {
        float uDeep = clamp((0.0022 - transmission) / 0.0014, 0.0, 1.0);
        float uFloor = min(1.0, (transmission - 0.0003) / 0.0004);
        float uAp = min(1.0, (dhzIas - 0.7) / 0.2);
        echoGain *= 1.0 + 1.35 * (uDeep * uDeep * (3.0 - 2.0 * uDeep)) * (uFloor * uFloor * (3.0 - 2.0 * uFloor)) * (uAp * uAp * (3.0 - 2.0 * uAp)) * (1.0 - lsIas / 0.25) * d.z;
      }
    }
    if (stIdG == S_LA_WALL && clutterWall > 0.0 && !seenFluid) {
      float softRef = max(TRANSMISSION_FLOOR, softTransmission * clutterWall);
      echoGain *= lvBloodEnhanceGain(transmission, softRef, dhzA);
      echoGain *= retroAtrialGain(transmission, softRef, dhzA, r, 0.55);
    }
  } else if (tid == T_VESSEL && (stIdG == S_AO_ROOT || stIdG == S_ASC_AO)) {
    float ctA = P(LINE_TRIG_BASE + 2 * li), snA = P(LINE_TRIG_BASE + 2 * li + 1);
    vec3 dirTA = vec3(B_FX, B_FY, B_FZ) * ctA + vec3(B_LX, B_LY, B_LZ) * snA;
    float dhzAbs = abs(dot(dirTA, vec3(HF_EZX, HF_EZY, HF_EZZ)));
    float ls = max(0.0, -a.z);
    if (dhzAbs > 0.6 && softTransmission > transmission && transmission > 0.00005 && ls < 0.25) {
      float uAp = min(1.0, (dhzAbs - 0.6) / 0.25);
      float apicalAo = uAp * uAp * (3.0 - 2.0 * uAp);
      float uTr = min(1.0, (transmission - 0.00005) / 0.00013);
      float trGate = uTr * uTr * (3.0 - 2.0 * uTr);
      float lungGate = 1.0 - ls / 0.25;
      float rawAo = min(12.0, pow((2.2 * softTransmission) / max(transmission, 0.00012), 0.9));
      echoGain = 1.0 + (rawAo - 1.0) * apicalAo * trGate * lungGate;
    }
  } else if (isLvMyoG) {
    float ctA = P(LINE_TRIG_BASE + 2 * li), snA = P(LINE_TRIG_BASE + 2 * li + 1);
    vec3 dirTA = vec3(B_FX, B_FY, B_FZ) * ctA + vec3(B_LX, B_LY, B_LZ) * snA;
    float dhzA = dot(dirTA, vec3(HF_EZX, HF_EZY, HF_EZZ));
    float softRef = max(TRANSMISSION_FLOOR, clutterWall > 0.0 ? softTransmission * clutterWall : softTransmission);
    echoGain = lvBloodEnhanceGain(transmission, softRef, dhzA) * lvLongitudinalGain(transmission, softRef, dhzA);
  } else if (clutterWall > 0.0 && !seenFluid && (tid == T_PERI || stIdG == S_PERI_FAT || stIdG == S_POST_MEDIAST || stIdG == S_DIAPH || stIdG == S_DESC_AO)) {
    float softRef = max(TRANSMISSION_FLOOR, softTransmission * clutterWall);
    echoGain = periBloodEnhanceGain(transmission, softRef, lineDhzAt(li));
    if (tid == T_PERI || stIdG == S_PERI_FAT)
      echoGain *= retroAtrialGain(transmission, softRef, lineDhzAt(li), r, 0.55);
  }
  if (seenFluid && tid != T_FLUID && tid != T_BLOOD) {
    float effSoftRef = max(TRANSMISSION_FLOOR, clutterWall > 0.0 ? softTransmission * clutterWall : softTransmission);
    echoGain = min(echoGain, max(echoGain, 1.0) * effusionEnhanceCap(transmission, effSoftRef));
  }
  // Apply after tissue-only recovery. Neither the floor nor posterior enhancement can reverse mineral loss.
  vec2 mineral = texelFetch(uMineral, ivec2(si, li), 0).rg;
  float dopplerTr = mineral.y;
  transmission *= mineral.x;
  float trEcho = transmission * echoGain;
  float sigRe1 = sRe * trEcho + wallReturn;
  float sigIm1 = sIm * trEcho;
  float sigRe2 = sRe2 * trEcho + wallReturn;
  float sigIm2 = sIm2 * trEcho;
  if (cm > 0.0) {
    vec3 cf = vec3(cc.x * SCATTER_FREQ_RATIO, cc.y, cc.z * SCATTER_FREQ_RATIO);
    vec2 secondary = vec2(lat(cf + vec3(CLUTTER_RE_B, 0.0), 1), lat(cf + CLUTTER_IM_B, 0)) - 0.5;
    vec2 secondary2 = vec2(lat(cf + vec3(CLUTTER_RE_B, 0.0) + LOOK_SHIFT_1, 1), lat(cf + CLUTTER_IM_B + LOOK_SHIFT_1, 0)) - 0.5;
    // Two independent complex fields. Only a delayed path reaching the LV through its wall
    // follows that reflector. See lvWallClutterMix for the receive phase and power normalization.
    float fixedGain = 1.0, fraction = 0.0;
    if (dL.z <= -2.0 && int(b.x * 255.0 + 0.5) == S_LV_CAV) {
      int wall = int(-dL.z - 2.0);
      float travel = float(si - wall) * dr;
      fraction = exp(-travel / ${LV_WALL_CLUTTER_DECAY_CM.toFixed(1)}) * chestWallDiffuseHaze(r, TH_CHESTWALL, HARM) * windowClutterAt(li) * CLUTTER / sourceClutter;
      float phase = texelFetch(uPassD, ivec2(wall, li), 0).z * (2.0 * RX_K_CM);
      float cosine = cos(phase), sine = sin(phase);
      float cr = 1.0 + fraction * (cosine - 1.0), ci = fraction * sine;
      fixedGain = sqrt(max(1.0, 2.0 - cr * cr - ci * ci));
      mat2 mixture = mat2(cr, ci, -ci, cr);
      secondary = mixture * secondary;
      secondary2 = mixture * secondary2;
    }
    cm *= delayedWallSurvival(r, HARM, fraction);
    sigRe1 += cm * (fixedGain * (lat(vec3(cc.x + CLUTTER_RE_A_X, cc.y, cc.z), 0) - 0.5) + secondary.x) * PHASOR_NORM;
    sigIm1 += cm * (fixedGain * (lat(cc + CLUTTER_IM_A, 2) - 0.5) + secondary.y) * PHASOR_NORM;
    sigRe2 += cm * (fixedGain * (lat(vec3(cc.x + CLUTTER_RE_A_X, cc.y, cc.z) + LOOK_SHIFT_1, 0) - 0.5) + secondary2.x) * PHASOR_NORM;
    sigIm2 += cm * (fixedGain * (lat(cc + CLUTTER_IM_A + LOOK_SHIFT_1, 2) - 0.5) + secondary2.y) * PHASOR_NORM;
  }
  float grazing = pleuralGrazingAt(li);
  float coverage = pleuralSupport(stIdG, grazing);
  if (coverage > 0.0 && r > 4.0) {
    float side = (1.0 - 0.3 * grazing) * coverage * smoothstep(4.0, 7.0, r) * sqrt(steerG) * drop *
      pleuralRecessPressure(r, transmission / drop, reverbMod(li, r), F_ATTEN, coverage, TH_APICAL_NOTCH);
    vec4 sideSignal = side * reverbPhasors(li, r);
    sigRe1 += sideSignal.x;
    sigIm1 += sideSignal.y;
    sigRe2 += sideSignal.z;
    sigIm2 += sideSignal.w;
  }
  // The first sub-sample impulse can begin in the last open bin.
  if (a.z < 0.0 || (si + 1 < int(SAMPLES) && texelFetch(uPassA, ivec2(si + 1, li), 0).z != 0.0)) {
    vec4 signal = lungSignal(li, si, r, dr, steerG, false);
    sigRe1 += signal.x;
    sigIm1 += signal.y;
    sigRe2 += signal.z;
    sigIm2 += signal.w;
  }
  outSig = vec4(sigRe1, transmission, sigIm1, dopplerTr);
  outSig2 = vec4(sigRe2, sigIm2, 0.0, 1.0);
  outIds = vec4(b.xy, txCode(dopplerTr), b.w);
}
`;

/**
 * Beam transmission (decisions 144 and 299), mirror of `beamMarch` in the CPU renderer. Pass L marches each line's own
 * pencil: the transmission reaching each sample through the body-tissue samples before it, without the contact drop-out,
 * and whether the line has already entered lung. Pass P averages the pencils of the lines within the beam's half-width at
 * that depth (`beamHalfWidthCm`, the aperture tapering to the focus), over the body-tissue samples among them;
 * outside-body, lung and behind-the-pleura samples (which the CPU march never classifies) neither pay nor count. Pass B
 * scales each echo by that mean times its own line's contact. The CPU's prefix sums are a window loop here.
 */
export const GLSL_PASS_L_MAIN = /* glsl */ `
uniform sampler2D uPassA;
uniform sampler2D uPassB;
uniform vec4 uTissue[20];
layout(location = 1) out vec4 outMineral; // B mineral, T11 soft, T11 mineral, unused
layout(location = 0) out vec4 outDead;   // (dead, pencil, lungEntryK or negative LV wall index, bodyCountBeforeSi)

// src/simulator/renderer/acoustic/acoustics.ts: tissueSpeedRel
float tissueSpeedRel(int tissue) {
  if (tissue == T_FAT) return 1.45;
  if (tissue == T_FLUID) return 1.48;
  if (tissue == T_BLOOD) return 1.57;
  if (tissue == T_MYO) return 1.59;
  if (tissue == T_MUSCLE || tissue == T_LIVER || tissue == T_SKIN) return 1.58;
  if (tissue == T_VESSEL || tissue == T_PERI || tissue == T_FIBROUS || tissue == T_CART) return 1.65;
  return 0.0;
}

// src/simulator/renderer/acoustic/acoustics.ts: refractionEdgeLossNp
float refractionEdgeLossNp(int tCur, int tLeft, int tRight, float drCm, float spatialCompound) {
  float c0 = tissueSpeedRel(tCur);
  if (c0 <= 0.0) return 0.0;
  float cL = tissueSpeedRel(tLeft);
  float cR = tissueSpeedRel(tRight);
  float dL = cL > 0.0 ? abs(c0 - cL) : 0.0;
  float dR = cR > 0.0 ? abs(c0 - cR) : 0.0;
  float dc = min(REFRACT_MAX_DELTA, max(dL, dR));
  if (dc <= 0.0) return 0.0;
  float comp = clamp(spatialCompound, 0.0, 1.0);
  return REFRACT_EDGE_NP_PER_CM * dc * drCm * (1.0 - REFRACT_COMP_SUPPRESS * comp);
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int lastLine = int(LINES) - 1;
  int liL = li > 0 ? li - 1 : 0;
  int liR = li < lastLine ? li + 1 : lastLine;
  float dr = DEPTH / SAMPLES;
  float dead = 0.0;
  bool seenFluid = false;
  float pencil = 1.0;
  float mineralCm = 0.0;
  float txPencil = 1.0;
  float txMineralCm = 0.0;
  float refAcc = 0.0;
  float refCap = REFRACT_MAX_TOTAL_NP * (1.0 - REFRACT_COMP_SUPPRESS * TX_APERTURE_SPREAD);
  float lungEntryK = -1.0;
  float bodyCount = 0.0;
  int lastLvWall = -1;
  bool deadL = false;
  bool deadR = false;
  for (int k = 0; k < 1024; k++) {
    if (k >= si) break;
    vec4 a = texelFetch(uPassA, ivec2(k, li), 0);
    vec4 aL = texelFetch(uPassA, ivec2(k, liL), 0);
    vec4 aR = texelFetch(uPassA, ivec2(k, liR), 0);
    if (aL.w >= 0.5 && aL.z > 0.5) deadL = true;
    if (aR.w >= 0.5 && aR.z > 0.5) deadR = true;
    if (a.w < 0.5) { lastLvWall = -1; continue; } // no acoustic path across an exterior gap
    if (a.z > 0.5) { dead = 1.0; lungEntryK = float(k); break; }
    vec2 ids = texelFetch(uPassB, ivec2(k, li), 0).xy;
    int structure = int(ids.x * 255.0 + 0.5);
    int tCur = int(ids.y * 255.0 + 0.5);
    if (tCur == T_FLUID) seenFluid = true;
    if (structure >= S_LV_SEPT && structure <= S_LV_APEX) lastLvWall = k;
    else if (structure != S_LV_CAV) lastLvWall = -1;
    int tLeft = deadL ? T_LUNG : (aL.w < 0.5 ? T_NONE : int(texelFetch(uPassB, ivec2(k, liL), 0).y * 255.0 + 0.5));
    int tRight = deadR ? T_LUNG : (aR.w < 0.5 ? T_NONE : int(texelFetch(uPassB, ivec2(k, liR), 0).y * 255.0 + 0.5));
    float refNp = refractionEdgeLossNp(tCur, tLeft, tRight, dr, TX_APERTURE_SPREAD);
    float refStep = 0.0;
    if (refNp > 0.0) {
      refStep = min(refNp, max(0.0, refCap - refAcc));
      refAcc += refStep;
    } else if (refAcc > 0.0) {
      refAcc = max(0.0, refAcc - REFRACT_DECAY_NP_PER_CM * dr);
    }
    // Same fetch and exclusive prefix as the base attenuation. No second depth scan.
    mineralCm += max(0.0, -a.z) * dr;
    // A.y is the B-mode loss in half precision. Integrate the fundamental directly
    // from the classifier, so THI cannot affect T11 through rounding or the floor.
    float extraDb = a.w <= 1.0 && (tCur == T_FAT || tCur == T_MUSCLE) ? CHEST_WALL_ATTEN_DB * WINDOW_ATTEN : 0.0;
    float txLoss = structure == S_STERNUM && tCur == T_CART ? STERNOCOSTAL_ATTEN_DB : uTissue[tCur].z + extraDb;
    float txNp = ATTEN_NP_PER_DB * txLoss * F_DOPPLER * dr;
    txPencil = max(TRANSMISSION_FLOOR, txPencil * exp(-(txNp + refStep)));
    txMineralCm += 2.0 * (ceil(a.w) - a.w) * dr;
    pencil *= exp(-(a.y + refStep));
    if (pencil < TRANSMISSION_FLOOR) pencil = TRANSMISSION_FLOOR;
    bodyCount += 1.0;
  }
  // Only one index can apply: lung entry on a dead ray, otherwise the last contiguous LV wall, or -1.
  // Encode seenFluid as +0.25 in outDead.x so every dead check (> 0.5) stays exact in float32.
  float pathIndex = dead > 0.5 ? lungEntryK : -2.0 - float(lastLvWall);
  outDead = vec4(dead + (seenFluid ? 0.25 : 0.0), pencil, pathIndex, bodyCount);
  float bMineral = mineralCm > 0.0 ? exp(-mineralAttenNp(mineralCm, F_ATTEN)) : 1.0;
  float txMineral = txMineralCm > 0.0 ? exp(-mineralAttenNp(txMineralCm, F_DOPPLER)) : 1.0;
  outMineral = vec4(bMineral, txPencil, txMineral, 0.0);
}
`;

export const GLSL_PASS_P_MAIN = /* glsl */ `
uniform sampler2D uPassA;
uniform sampler2D uPencilMineral;
layout(location = 1) out vec2 outMineral;
uniform sampler2D uDead;   // pass L: samples behind a pleural entry on their own line, which the CPU march never classifies
layout(location = 0) out vec4 outA;   // σ, beam-averaged transmission (or lungShare on dead), lung flag (±lungShare encoded), in-body flag
${GLSL_BEAM_WINDOW_FN}

// src/simulator/renderer/procedural/beamMarch.ts: mineralApertureRadius
float mineralApertureRadius(float r, float focusCm, float dTheta, float kLines) {
  float halfCm = beamHalfWidthCm(min(r, focusCm), focusCm);
  float cap = halfCm / max(BEAM_ATTEN_MIN_ARC_CM, r * dTheta);
  return max(1.0, min(kLines, cap));
}

// Two half-depth integrals of the steered path, read from the pencil prefix transmissions.
float obliqueTransmission(int si, int qNear, int qFar, float central) {
  if (qNear < 0 || qNear >= int(LINES) || qFar < 0 || qFar >= int(LINES)) return central;
  int split = si / 2;
  vec4 nearMid = texelFetch(uDead, ivec2(split, qNear), 0);
  vec4 farMid = texelFetch(uDead, ivec2(split, qFar), 0);
  vec4 farEnd = texelFetch(uDead, ivec2(si, qFar), 0);
  vec4 aNear = texelFetch(uPassA, ivec2(split, qNear), 0);
  vec4 aMid = texelFetch(uPassA, ivec2(split, qFar), 0);
  vec4 aEnd = texelFetch(uPassA, ivec2(si, qFar), 0);
  if (aNear.w < 0.5 || aMid.w < 0.5 || aEnd.w < 0.5) return central;
  if (nearMid.x > 0.5 || aNear.z > 0.5) return 0.0;
  // A blocked prefix carries no information about transmission beyond that occluder.
  if (farMid.x > 0.5 || aMid.z > 0.5 || farMid.y <= TRANSMISSION_FLOOR * 1.01) return central;
  if (farEnd.x > 0.5 || aEnd.z > 0.5) return 0.0;
  return nearMid.y * min(1.0, farEnd.y / farMid.y);
}

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  vec4 a = texelFetch(uPassA, ivec2(si, li), 0);
  vec4 dSelf = texelFetch(uDead, ivec2(si, li), 0);
  outMineral = vec2(1.0);
  bool myDead = dSelf.x > 0.5;
  bool myPleura = !myDead && a.w >= 0.5 && a.z > 0.5;
  if (!myDead && a.w < 0.5) { outA = a; return; }
  float dr = DEPTH / SAMPLES;
  float r = (float(si) + 0.5) * dr;
  float dTheta = SECTOR / LINES;
  const int kMax = int(BEAM_ATTEN_MAX_LINES);
  int K = beamWindowHalfLines(r, dTheta);
  int last = int(LINES) - 1;
  float sum = 0.0;
  float nBody = 0.0;
  float nLung = 0.0, totalWeight = 0.0, coveredWeight = 0.0;
  float txSum = 0.0;
  vec2 mineralSum = vec2(0.0);
  vec2 mineralWeight = vec2(0.0);
  bool calcified = AV_CALC > 0.0 || MV_CALC > 0.0;
  int radius = calcified ? max(1, K) : K;
  float mineralR = calcified ? mineralApertureRadius(r, FOCUS, dTheta, float(K)) : float(K);
  for (int j = -kMax; j <= kMax; j++) {
    if (j < -radius || j > radius) continue;
    int q = li + j;
    if (q < 0 || q > last) continue;
    vec4 b = texelFetch(uPassA, ivec2(si, q), 0);
    vec4 d = texelFetch(uDead, ivec2(si, q), 0);
    bool qDead = d.x > 0.5;
    if (!qDead && b.w < 0.5) continue;
    vec3 paths = texelFetch(uPencilMineral, ivec2(si, q), 0).rgb;
    if (calcified && !qDead && b.z < 0.5) {
      float rw = mineralRayWeight(float(j), mineralR);
      if (rw > 0.0) {
        vec2 w = vec2(d.y, paths.y) * rw;
        mineralSum += w * paths.xz;
        mineralWeight += w;
      }
    }
    if (abs(j) > K) continue;
    nBody += 1.0;
    float weight = pleuralRayWeight(float(j), float(K));
    totalWeight += weight;
    if (qDead || b.z > 0.5) {
      coveredWeight += weight;
      nLung += 1.0;
    } else {
      sum += d.y;
      txSum += paths.y;
    }
  }
  float lungShare = totalWeight > 0.0 ? coveredWeight / totalWeight : ((myDead || myPleura) ? 1.0 : 0.0);
  if (myDead) {
    outA = vec4(a.x, lungShare, a.z, a.w);
  } else if (myPleura) {
    outA = vec4(a.x, a.y, 1.0 + lungShare, a.w);
  } else {
    float tr = nBody > nLung ? sum / (nBody - nLung) * (1.0 - lungShare) : dSelf.y;
    if (SPATIAL_COMP > 0.0 && a.w > 2.5 && si > 1 && nBody > nLung) {
      float slope = min(tan(COMPOUND_STEER_RAD * SPATIAL_COMP), 0.1 * FOCUS_HALF_APERTURE_MM / r);
      int nearLines = int(floor(atan(3.0 * slope) / dTheta + 0.5));
      int farLines = int(floor(atan(slope / 3.0) / dTheta + 0.5));
      if (nearLines > 0) {
        float left = obliqueTransmission(si, li - nearLines, li - farLines, dSelf.y);
        float right = obliqueTransmission(si, li + nearLines, li + farLines, dSelf.y);
        tr = 0.5 * tr + 0.25 * (1.0 - lungShare) * (left + right);
      }
    }
    if (mineralWeight.x > 0.0) outMineral = mineralSum / mineralWeight;
    float txSoft = nBody > nLung ? txSum / (nBody - nLung) * (1.0 - lungShare) : 0.0;
    outMineral.y *= max(TRANSMISSION_FLOOR, P(LINE_DROP_BASE + li) * txSoft);
    outA = vec4(a.x, tr, -lungShare, a.w);
  }
}
`;

/** Axial PSF along samples (row 0 of uPsf: taps centred on column MAX_LATERAL_RADIUS, radius in .g). */
export const GLSL_PASS_C_MAIN = /* glsl */ `
uniform sampler2D uSig;
uniform sampler2D uSig2;   // the second compounding look
uniform sampler2D uPsf;
layout(location = 0) out vec4 outSig;
layout(location = 1) out vec4 outSig2;

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int R = int(texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS, 0), 0).g + 0.5);
  int last = int(SAMPLES) - 1;
  float sr = 0.0, sm = 0.0, sr2 = 0.0, sm2 = 0.0;
  for (int j = -PSF_AXIAL_RADIUS; j <= PSF_AXIAL_RADIUS; j++) {
    if (j < -R || j > R) continue;
    ivec2 at = ivec2(clamp(si + j, 0, last), li);
    vec4 v = texelFetch(uSig, at, 0);
    vec4 v2 = texelFetch(uSig2, at, 0);
    float w = texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS + j, 0), 0).r;
    sr += w * v.x;
    sm += w * v.z;
    sr2 += w * v2.x;
    sm2 += w * v2.y;
  }
  vec2 paths = texelFetch(uSig, ivec2(si, li), 0).yw;
  outSig = vec4(sr, paths.x, sm, paths.y);
  outSig2 = vec4(sr2, sm2, 0.0, 1.0);
}
`;

/** Lateral PSF across lines (row 1 + sample of uPsf) and envelope detection. */
export const GLSL_PASS_D_MAIN = /* glsl */ `
uniform sampler2D uAx;
uniform sampler2D uAx2;   // the second compounding look
uniform sampler2D uPsf;
uniform float uLooks;     // the looks averaged: COMPOUND_LOOKS, or the scene's image formation's (decision 354)
layout(location = 0) out vec4 outAmp;   // amplitude, B-mode transmission, Doppler transmission, 1

void main() {
  int si = int(gl_FragCoord.x);
  int li = int(gl_FragCoord.y);
  int R = int(texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS, si + 1), 0).g + 0.5);
  int last = int(LINES) - 1;
  // the steered aperture is foreshortened by cos θ, widening the lateral beam by 1/cos θ; renormalising by the
  // discrete tap energy keeps unit energy (Σw² = 1) at every depth and tier, matching formEnvelope (acoustic/psf.ts)
  float cl = P(LINE_TRIG_BASE + 2 * li);
  int R2 = min(PSF_LATERAL_RADIUS, int(float(R + 1) / cl));
  float sr = 0.0, sm = 0.0, sr2 = 0.0, sm2 = 0.0, e = 0.0;
  for (int j = -PSF_LATERAL_RADIUS; j <= PSF_LATERAL_RADIUS; j++) {
    if (j < -R2 || j > R2) continue;
    ivec2 at = ivec2(si, clamp(li + j, 0, last));
    vec4 v = texelFetch(uAx, at, 0);
    vec4 v2 = texelFetch(uAx2, at, 0);
    float x = float(j < 0 ? -j : j) * cl;
    int i0 = int(floor(x));
    float f = x - float(i0);
    float wa = i0 <= R ? texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS + i0, si + 1), 0).r : 0.0;
    float wb = i0 + 1 <= R ? texelFetch(uPsf, ivec2(PSF_LATERAL_RADIUS + i0 + 1, si + 1), 0).r : 0.0;
    float w = wa + (wb - wa) * f;
    e += w * w;
    sr += w * v.x;
    sm += w * v.z;
    sr2 += w * v2.x;
    sm2 += w * v2.y;
  }
  float inv = inversesqrt(max(e, 1e-12));
  // the looks are detected one by one and their envelopes averaged (compounding, decision 145)
  float env = sqrt(sr * sr + sm * sm) * inv * ENVELOPE_NORM;
  if (uLooks > 1.0) env = (env + sqrt(sr2 * sr2 + sm2 * sm2) * inv * ENVELOPE_NORM) / uLooks;
  outAmp = vec4(env, texelFetch(uAx, ivec2(si, li), 0).yw, 1.0);
}
`;
