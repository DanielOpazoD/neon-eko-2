import type { AcousticWindowConfig, BodyHabitusConfig } from '@/cases/schema';
import { makeSample, Structure, Tissue, type TissueSample } from './tissue';
import { sdCapsule } from './sdf';
import type { Vec3 } from '@/core/vec3';
import { normalize, smoothstep, v3 } from '@/core/vec3';
import { inspiredHeartOrigin } from '@/simulator/cardiac-cycle/respiration';
import {
  EFFUSION_POSTERIOR_SHIFT_RATIO,
  effusionPosteriorShiftCm,
} from './anatomyConstants';

export { EFFUSION_POSTERIOR_SHIFT_RATIO, effusionPosteriorShiftCm };

/**
 * Simplified thorax (spec 23, 58, 76). TORSO FRAME (cm): origin on the skin over the sternum at
 * the 4th intercostal level; +x patient's left, +y superior, +z anterior. The anterior chest is a
 * superellipse; ribs are tubes following the surface; lungs are air outside the cardiac notch.
 */
export interface PatientState {
  position: 'left-lateral' | 'supine' | 'subcostal-supine';
  /** Free breathing uses expiration as the static reference. The scene applies motion at acquisition time. */
  respiration: 'inspiration' | 'expiration' | 'breath-hold' | 'free-breathing';
  headElevationDeg: number;
}

export interface ThoraxModel {
  habitus: BodyHabitusConfig;
  window: AcousticWindowConfig;
  aw: number; // half width
  bDepth: number; // anterior half-depth used for surface curvature
  n: number; // superellipse exponent
  chestWall: number;
  ribRadius: number;
  ribSpacing: number;
  rib2Y: number;
  ribSlope: number;
  lungShiftCm: number; // extra medial shift of the left lung border (inspiration, hyperinflation)
  apicalNotchCm: number; // outward displacement by the dilated LV at end diastole
  heartOffset: Vec3; // torso-frame displacement of the heart due to position/respiration
  /** How fast the abdominal wall recedes below the costal margin (cm per cm; relaxed abdomen recedes less). */
  abdomenSlope: number;
  /** Extra height of the liver dome / diaphragm (cm): the heart rests on it in the subcostal position. */
  diaphragmRiseCm: number;
  /** Signed respiratory motion relative to this posture's expiratory liver texture. */
  diaphragmTravelCm: number;
  /** IVC diameter reduction 0..1 for the respiratory state (the sniff collapses a normal IVC). */
  ivcCollapse: number;
  /** The diaphragm under the right heart (decision 229), fitted to the heart by `buildCaseModels`; none until then. */
  diaphragmMap: DiaphragmMap;
  /**
   * Systolic expansion of the descending aorta's lumen area over its diastolic one (decision 272), set from the patient's
   * age by `buildCaseModels`; 0, a still aorta, until then.
   */
  descAortaAreaStrain: number;
  /** Cranial join to the arch in torso cm; assigned by the shared case builder. */
  descAortaTopY: number;
  /**
   * Torso-z shift (cm, negative backwards) of the posterior column — vertebral body, descending aorta and posterior
   * mediastinum — from where decisions 150 and 213 placed it for the normal case's chest wall (decision 273).
   */
  columnShiftCm: number;
  /** Postural/respiratory share of `columnShiftCm` relative to left-lateral expiration (0 in left-lateral expiration). */
  posturalColumnShiftCm: number;
  /** Left-atrial anteroposterior dilation share of `columnShiftCm` (cm, >= 0) so aorticArch & Rodero recover true column depth. */
  laDilationColumnShiftCm: number;
}

/**
 * Heights (torso y, cm) of the diaphragm under the right heart (decision 229, `diaphragm.ts`): a grid of
 * `DIAPHRAGM_MAP_N` × `DIAPHRAGM_MAP_N` nodes 1 cm apart from (`x0`, `z0`), row-major in z, sampled bilinearly;
 * `DIAPHRAGM_MAP_NONE_CM` where the heart does not reach.
 */
export interface DiaphragmMap {
  x0: number;
  z0: number;
  h: Float32Array;
  /** Local rise of the dome at the anterior right-ventricular contact. */
  motion?: { lift: Float32Array; rvScaleEd: number; rvScaleEs: number };
}
export const DIAPHRAGM_MAP_N = 20;
export const DIAPHRAGM_MAP_NONE_CM = -100;
export const NO_DIAPHRAGM_MAP: DiaphragmMap = {
  x0: 0,
  z0: 0,
  h: new Float32Array(DIAPHRAGM_MAP_N * DIAPHRAGM_MAP_N).fill(DIAPHRAGM_MAP_NONE_CM),
};
/**
 * Fat, not lung, this far above the diaphragm under the heart (cm): the pericardial and cardiophrenic fat where the
 * interpolated diaphragm dips below the heart between the grid's nodes, or the heart rises from it in systole.
 */
export const UNDERSIDE_FAT_CM = 0.6;
// The anterior medial attachment of the pericardium to the diaphragm leaves
// soft tissue along the central tendon as the contracting heart pulls away.
// Leave the lateral pleural recesses and the posterior lung against the LV.
export const CARDIOPHRENIC_SUPPORT_CM = 0.75;
export const CARDIOPHRENIC_MEDIAL_BLEND_CM = 1;
export const CARDIOPHRENIC_DEPTH_BLEND_CM = [3.25, 4.5] as const;
// The fitted contact recedes near the left costal wall. Let it reach the
// anterior dome centrally, where the subcostal beam enters through the liver.
export const COSTAL_BLEND_START_CM = 0.45;
export const COSTAL_BLEND_END_CM = 1.65;
export const COSTAL_LEFT_START_CM = 3.5;
export const COSTAL_LEFT_END_CM = 5.5;

// The left pleural recess reaches the inferolateral LV in the cardiac frame.
export const PLEURAL_RECESS_MEDIAL_X_CM = 0.2;
export const PLEURAL_RECESS_LATERAL_X_CM = 0.65;
export const PLEURAL_RECESS_POSTERIOR_Y_CM = -1.8;
export const PLEURAL_RECESS_ANTERIOR_Y_CM = -0.9;
export const PLEURAL_RECESS_VENTRICULAR_FRACTION = 0.07;
// As the apical myocardium tapers, restore its soft-tissue support over
// the distal 12% of the LV. The pleural recess then closes gradually
// over the cap instead of clipping the outer pericardial surface.
export const PLEURAL_RECESS_APEX_START = 0.88;
export const PLEURAL_RECESS_APEX_END = 1;
/** Recess weight above which the left pleural recess replaces subdiaphragmatic liver/diaphragm behind the LV. */
export const PLEURAL_RECESS_DIAPHRAGM_CUTOFF = 0.15;
/** Far-left lateral torso limit of the liver lobe (cm left of midline): beyond this lies left pleural recess/lung. */
export const LIVER_LEFT_EXTENT_CM = 8.5;

/**
 * How much further lateral the left lung's cardiac notch reaches in the left lateral decubitus position (cm). Turning onto
 * the left side moves the left ventricle toward the lateral chest wall — 1.1 cm laterally and 1.3 cm anteriorly by
 * cardiac MRI in 20 healthy adults (Gottlieb et al., Physiol Rep 2021;9:e15022) — and the apex that comes to rest against
 * the wall displaces the lingula: that is why echocardiography is done in this position. The apical window sits where the
 * left ventricular long axis leaves the chest, 9.7-10.6 cm from the midline in the eleven cases with a lung-free window,
 * lateral to the 9.0 cm the notch reaches supine; a lingula over it hid 30-35% of the ventricular wall in the two- and
 * five-chamber views (decision 139).
 */
export const LLD_NOTCH_WIDENING_CM = 1.6;

/**
 * Posterior shift (cm) applied to the heart and posterior column when a pericardial effusion expands the parietal sac,
 * paired with `EFFUSION_CHEST_WALL_SHARE` (the inner chest-wall face behind which the parietal effusion sac stops in
 * `sceneClassifier.ts` / `glslPasses.ts`). Together they restore the anterior chest wall and ribs in parasternal and
 * apical windows (and its two-way attenuation) while preserving a prominent anterior & posterior circumferential
 * effusion, heart-to-column geometry (decision 273), and zero change for non-effusion cases.
 */
export const EFFUSION_CHEST_WALL_SHARE = 0.85;

/**
 * Posterior column accommodation (cm) for left atrial anteroposterior enlargement beyond 4.0 cm:
 * shifts the retrocardiac descending aorta/spine plane posteriorly together with `laPostD` so dilated atria
 * (MS, HFrEF, HFpEF, MVP, HOCM, AS) expand organically in PLAX/A4C/A2C instead of clipping flat at 3.8 cm.
 */
export const LA_DILATION_REF_AP_CM = 4.0;
export const LA_DILATION_COLUMN_SHARE = 0.35;
export function laDilationColumnShiftCm(laApDiameterCm: number): number {
  return Math.max(0, laApDiameterCm - LA_DILATION_REF_AP_CM) * LA_DILATION_COLUMN_SHARE;
}

export function createThoraxModel(
  habitus: BodyHabitusConfig,
  window: AcousticWindowConfig,
  patient: PatientState,
  ivcCollapsePct = 0,
  effusionCm = 0,
  laApDiameterCm = 3.5,
): ThoraxModel {
  const ribRadius = Math.max(0.35, (habitus.ribSpacingCm - habitus.intercostalWidthCm) / 2);
  let lungShift = window.lungOverlapCm;
  const heartOffset = inspiredHeartOrigin(v3(), patient.respiration === 'inspiration' ? 1 : 0);
  let abdomenSlope = 0.18;
  let diaphragmRise = 0;
  let ivcCollapse = 0;
  if (patient.respiration === 'inspiration') {
    lungShift += 1.4;
    diaphragmRise -= 0.6; // the diaphragm descends
    ivcCollapse = ivcCollapsePct / 100;
  } else if (patient.respiration === 'breath-hold') {
    lungShift += 0.4;
  }
  const diaphragmTravelCm = diaphragmRise;
  if (patient.position === 'supine') {
    heartOffset.z -= 0.9; // heart falls back, more lung interposition
    lungShift += 0.6;
  } else if (patient.position === 'left-lateral') {
    heartOffset.x += 0.6;
    heartOffset.z += 0.4;
    lungShift -= LLD_NOTCH_WIDENING_CM;
  } else if (patient.position === 'subcostal-supine') {
    // supine with the knees bent: the abdomen relaxes and the liver dome rises against the heart
    heartOffset.z -= 0.6;
    lungShift += 0.5;
    abdomenSlope = 0.08;
    diaphragmRise += 0.8;
  }
  heartOffset.y += window.cardiacRotationDeg * 0.02;
  // a thicker chest wall pushes the heart deeper (the anatomy is defined for a 2 cm wall)
  const chestWall = habitus.chestWallThicknessCm * (1 + 0.8 * window.obesityAttenuation);
  // The heart must sit BEHIND the chest wall. With a threshold of 2.0 cm it was only pushed back when the
  // wall was thicker than that, so in the normal case (2.08 cm of wall) it moved 0.08 cm and intruded 1.96 cm
  // into the wall in systole — in the 3D navigator the epicardial fat came out through the chest, and in the
  // PLAX only 0.36 cm of tissue preceded the heart in diastole and none in systole, so the RV free wall
  // started at the sector apex and could only be told apart when contraction pulled it away. Both were
  // reported from the app by a cardiologist ("the heart is too anterior", "the near field is missing").
  const effShift = effusionPosteriorShiftCm(effusionCm);
  const laShift = laDilationColumnShiftCm(laApDiameterCm);
  const posturalColumnShiftCm = heartOffset.z - COLUMN_REFERENCE_HEART_Z_CM;
  heartOffset.z -= Math.max(0, chestWall - 0.8) + effShift;
  // the same thicker wall, anterior effusion expansion, LA AP dilation, and postural/respiratory shift move the posterior column with the heart (decision 273)
  const baseColumnShiftCm = -(
    Math.max(0, chestWall - 0.8) - Math.max(0, COLUMN_REFERENCE_CHEST_WALL_CM - 0.8) + effShift + laShift
  );
  const columnShiftCm =
    posturalColumnShiftCm === 0 ? baseColumnShiftCm : baseColumnShiftCm + posturalColumnShiftCm;
  return {
    habitus,
    window,
    aw: habitus.chestWidthCm / 2,
    bDepth: habitus.chestDepthCm / 2,
    n: 2.5,
    chestWall,
    ribRadius,
    ribSpacing: habitus.ribSpacingCm,
    rib2Y: 5.2,
    ribSlope: 0.15,
    lungShiftCm: lungShift,
    apicalNotchCm: 0,
    heartOffset,
    abdomenSlope,
    diaphragmRiseCm: diaphragmRise,
    diaphragmTravelCm,
    ivcCollapse,
    diaphragmMap: NO_DIAPHRAGM_MAP,
    descAortaAreaStrain: 0,
    descAortaTopY: 6,
    columnShiftCm,
    posturalColumnShiftCm,
    laDilationColumnShiftCm: laShift,
  };
}

/** Upper surface (y) of the liver dome at (x, z): a paraboloid peaking under the right heart. */
export function liverDomeY(t: ThoraxModel, x: number, z: number): number {
  const ex = (x + 2) / 7,
    ez = (z + 7) / 8;
  return -8.5 + 3.5 * Math.max(0, 1 - ex * ex - ez * ez) + t.diaphragmRiseCm;
}

/** Height of the diaphragm under the right heart at (x, z), bilinear in its grid (decision 229). */
export function diaphragmMapY(m: DiaphragmMap, x: number, z: number): number {
  const N = DIAPHRAGM_MAP_N;
  const fx = x - m.x0,
    fz = z - m.z0;
  if (!(fx >= 0 && fz >= 0 && fx < N - 1 && fz < N - 1)) return DIAPHRAGM_MAP_NONE_CM;
  const i = Math.floor(fx),
    j = Math.floor(fz);
  const u = fx - i,
    v = fz - j;
  const a = m.h[j * N + i]!,
    b = m.h[j * N + i + 1]!,
    c = m.h[(j + 1) * N + i]!,
    d = m.h[(j + 1) * N + i + 1]!;
  return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
}

export function cardiacDiaphragmY(t: ThoraxModel, x: number, z: number, dome: number): number {
  const contact = diaphragmMapY(t.diaphragmMap, x, z);
  if (contact <= dome || x <= COSTAL_LEFT_START_CM) return contact;
  // At the left costal insertion, the dome falls away from the inferior
  // cardiac contact instead of carrying its full height up beside the apex.
  const clearance = skinZ(t, x, contact) - z - t.chestWall;
  const lateral = smoothstep(COSTAL_LEFT_START_CM, COSTAL_LEFT_END_CM, x);
  const fade = lateral * (1 - smoothstep(COSTAL_BLEND_START_CM, COSTAL_BLEND_END_CM, clearance));
  return contact - fade * (contact - dome);
}

/** Upper surface (y) of the diaphragm: the costal dome and the contact under the heart. */
export function diaphragmY(t: ThoraxModel, x: number, z: number): number {
  const dome = liverDomeY(t, x, z);
  return Math.max(dome, cardiacDiaphragmY(t, x, z, dome));
}

/** Fraction of the fitted fat support open to the pleura at a heart-frame point. */
export function leftPosteriorPleuralRecess(hx: number, hy: number, hz: number, lvLengthCm: number): number {
  const axial = hz / lvLengthCm;
  return smoothstep(PLEURAL_RECESS_MEDIAL_X_CM, PLEURAL_RECESS_LATERAL_X_CM, hx) *
    (1 - smoothstep(PLEURAL_RECESS_POSTERIOR_Y_CM, PLEURAL_RECESS_ANTERIOR_Y_CM, hy)) *
    smoothstep(0, PLEURAL_RECESS_VENTRICULAR_FRACTION, axial) *
    (1 - smoothstep(PLEURAL_RECESS_APEX_START, PLEURAL_RECESS_APEX_END, axial));
}

/** Crural soft tissue continuing behind the hepatic dome at the caval hiatus.
 * Elliptic support in torso cm, tapering laterally into the pleural recess.
 * The liver, diaphragm sheet, venous walls and spine take precedence. */
export function cruralSupport(x: number, y: number, z: number): number {
  const u = (x + 3.3) / 3.2;
  const v = (y + 7.5) / 5.2;
  const w = (z + 14.3) / 5.6;
  return 1 - u * u - v * v - w * w;
}

/** True under the cardiac contact or its residual fat support. */
export function isUnderHeart(
  t: ThoraxModel, x: number, y: number, z: number, recess = 0,
  medialMarginCm = 0, insideDepthCm = 0,
): boolean {
  if (recess >= PLEURAL_RECESS_DIAPHRAGM_CUTOFF) return false;
  const dome = liverDomeY(t, x, z);
  const contact = cardiacDiaphragmY(t, x, z, dome);
  if (x > LIVER_LEFT_EXTENT_CM && y < Math.max(dome, contact)) return false;
  const floorY = x <= LIVER_LEFT_EXTENT_CM && z > -14 ? Math.max(dome, contact) : contact;
  const medial = smoothstep(0, CARDIOPHRENIC_MEDIAL_BLEND_CM, medialMarginCm);
  const anterior = 1 - smoothstep(...CARDIOPHRENIC_DEPTH_BLEND_CM, insideDepthCm);
  const fat = UNDERSIDE_FAT_CM + CARDIOPHRENIC_SUPPORT_CM * medial * anterior;
  return y < floorY + fat * (1 - recess);
}

/** Anterior skin surface height z_s(x, y). */
export function skinZ(t: ThoraxModel, x: number, y: number): number {
  const ax = Math.min(Math.abs(x) / t.aw, 0.999);
  const inner = 1 - Math.pow(ax, t.n);
  let z = -t.bDepth * (1 - Math.pow(inner, 1 / t.n));
  z += neckSkinZ(y);
  if (y < -8) z -= t.abdomenSlope * (-8 - y); // below the costal margin the abdomen recedes
  return z;
}

/** The suprasternal notch: the skin over the midline at this height (cm), where the suprasternal window is searched. */
export const NOTCH_V_CM = 10.5;

/** How far the skin recedes over the midline toward the neck and the suprasternal notch, above y = 8 (cm, ≤ 0). */
export function neckSkinZ(y: number): number {
  return y > 8 ? -0.12 * (y - 8) * (y - 8) : 0;
}

export function skinNormal(t: ThoraxModel, x: number, y: number): Vec3 {
  const h = 0.05;
  const dzdx = (skinZ(t, x + h, y) - skinZ(t, x - h, y)) / (2 * h);
  const dzdy = (skinZ(t, x, y + h) - skinZ(t, x, y - h)) / (2 * h);
  return normalize(v3(-dzdx, -dzdy, 1)); // outward
}

/** Left lung medial border (cardiac notch) as a function of y; x beyond it is lung. */
export function leftLungBorderX(t: ThoraxModel, y: number): number {
  const base = 2.4 + Math.max(0, 3.5 - y) * 0.75;
  const wNotch = smoothstep(0, 3, 2 - y);
  const effExtra = Math.max(0, t.apicalNotchCm - 1.2) * smoothstep(-3.4, -1.8, y);
  return Math.min(9.0, Math.max(2.0, base)) - t.lungShiftCm + (Math.min(1.2, t.apicalNotchCm) + effExtra) * wNotch;
}
export function rightLungBorderX(t: ThoraxModel): number {
  return -1.8 + t.lungShiftCm * 0.3;
}

/** The inferior right pleural reflection turns laterally over the
 * cardiophrenic pad. A vertical cut at the sternum made a long planar
 * reflector where the anterior chest meets the lateral RV. Keep the same
 * upper notch and posterior pleura, and carry this turn through both tests
 * for lung (before and after testing the heart). */
export function rightPleuralTurn(y: number, behindWall: number): number {
  const inferior = smoothstep(0.55, 4.8, -y);
  return 0.18 * inferior * (1 - smoothstep(0.2, 2.8, behindWall));
}

/** Intercostal spacing widens laterally (ribs diverge from the sternum toward the axilla). */
export function ribSpacingAt(t: ThoraxModel, x: number): number {
  return t.ribSpacing * (1 + 0.03 * Math.abs(x));
}

export function ribCenterY(t: ThoraxModel, k: number, x: number): number {
  return t.rib2Y - (k - 2) * ribSpacingAt(t, x) + t.ribSlope * Math.abs(x);
}

/** Rib tube radius: ribs thin out laterally, so intercostal spaces widen toward the apex region. */
export function ribRadiusAt(t: ThoraxModel, x: number): number {
  return t.ribRadius * (1 - 0.45 * Math.min(1, Math.abs(x) / 8));
}

/** Depth of the rib centre line below the skin. */
export function ribDepth(t: ThoraxModel): number {
  return t.chestWall * 0.7;
}

/** Fractional index of the rib at height y and lateral position x: ribs k and k+1 bound the space at floor(). */
export function ribIndexAt(t: ThoraxModel, x: number, y: number): number {
  return (t.rib2Y + t.ribSlope * Math.abs(x) - y) / ribSpacingAt(t, x) + 2;
}

/** Snap a skin point to the centre of the intercostal space it falls in (or the nearest one). */
export function snapToIntercostal(t: ThoraxModel, u: number, v: number): { u: number; v: number } {
  const kAbove = Math.floor(ribIndexAt(t, u, v));
  const yAbove = ribCenterY(t, kAbove, u);
  const yBelow = ribCenterY(t, kAbove + 1, u);
  return { u, v: (yAbove + yBelow) / 2 };
}

/**
 * Keep a skin point inside the rib-free band of the intercostal space it falls in, `marginCm` from each rib surface (the
 * half-height of the probe face across the ribs); the space centre when the band is narrower than the face. Lateral
 * spaces are wide (2.9 cm between the rib surfaces at 10 cm from the midline): a sonographer holds the probe where the
 * view needs it within the space, not on its centre line.
 */
export function clampToIntercostal(
  t: ThoraxModel,
  u: number,
  v: number,
  marginCm: number,
): { u: number; v: number } {
  const kAbove = Math.floor(ribIndexAt(t, u, v));
  const yAbove = ribCenterY(t, kAbove, u);
  const yBelow = ribCenterY(t, kAbove + 1, u);
  const r = ribRadiusAt(t, u);
  const hi = yAbove - r - marginCm,
    lo = yBelow + r + marginCm;
  if (lo >= hi) return { u, v: (yAbove + yBelow) / 2 };
  return { u, v: Math.min(hi, Math.max(lo, v)) };
}

/**
 * Anterior lung interposition: lateral to the cardiac notch the lingula/lung lies BETWEEN the chest
 * wall and the heart, thicker the further lateral. Checked before the heart so it occludes it
 * (spec 23, 57): sliding medially, expiration and a lower intercostal space reduce it.
 */
export function isAnteriorLung(t: ThoraxModel, x: number, y: number, z: number): boolean {
  const depth = skinZ(t, x, y) - z;
  if (depth <= t.chestWall) return false;
  const border = leftLungBorderX(t, y);
  let thick = 0;
  if (x > border) {
    thick = Math.min(5, (x - border) * 1.3 + 0.4);
  } else {
    const rb = rightLungBorderX(t) - rightPleuralTurn(y, depth - t.chestWall);
    if (x < rb) {
      thick = Math.min(5, (rb - x) * 1.3 + 0.4);
    } else {
      return false;
    }
  }
  if (depth >= t.chestWall + thick) return false;
  if (x <= LIVER_LEFT_EXTENT_CM && z > -14 && y < diaphragmY(t, x, z)) return false;
  return true;
}

/**
 * The pleural cavities wrap the pericardium (decision 144). Until then lung existed only lateral to the cardiac notch
 * border and behind z = −10.5, and everything else around the heart was one homogeneous «mediastinal fat»: in the apical
 * images the far background measured a flat grey 76 (99th percentile 164) where CAMUS Good shows 107 with bright
 * pleural and pericardial interfaces up to 243, and the band outside the lateral wall 65 against 122. A point outside
 * the heart is lung when it lies beyond the pericardial fat pad, outside the mediastinum (`mediastinumDistance`: a rounded
 * posterior column and a superior one above the base since decision 150, a straight slab until then) and deeper than the
 * corridor between chest wall and heart, where the anterior lung border rules (`isAnteriorLung`, the acoustic windows).
 */
export const PERICARDIAL_FAT_CM = 0.15;

/**
 * Chest wall layers (decision 144): skin, subcutaneous fat (hypoechoic), the superficial (pectoral) fascia as a thin
 * fibrous sheet that reflects coherently, and muscle down to the thickness of the wall. In CAMUS Good images the wall
 * reads 119–138 grey with a bright line or two; a wall of fat over muscle with no interface was one flat band.
 */
export const SKIN_CM = 0.15;
export const FAT_FRACTION = 0.45;
export const FASCIA_HALF_CM = 0.04;

/**
 * The sternum: half width (cm), its span from the xiphoid to the notch (cm, torso y), depth of its front as a fraction
 * of the chest wall, and thickness (cm).
 */
export const STERNUM_HALF_WIDTH_CM = 1.6;
export const STERNOCOSTAL_RIM_CM = 0.34;
export const STERNUM_BOTTOM_Y_CM = -5;
export const STERNUM_TOP_Y_CM = 9.5;
export const STERNUM_DEPTH_FRACTION = 0.3;
export const STERNUM_THICKNESS_CM = 1.0;

/**
 * Descending thoracic aorta (decision 213): a vertical tube left-anterolateral to the vertebral body, behind the left atrium
 * near the atrioventricular groove, where the parasternal long axis shows it in cross-section (Goldstein et al., JASE
 * 2015;28:119-182) and against the posterior atrial wall (MRI, 2.8 mm between the inner walls, Hopman et al., Radiol
 * Cardiothorac Imaging 2022;4:e210192). The modeled diastolic lumen is
 * 17 mm, with a 1.5 mm media. PLAX cuts the descending column obliquely.
 */
export const DESC_AORTA_X = 2.6;
export const DESC_AORTA_Z = -14.5;
export const DESC_AORTA_R = 0.85;
export const DESC_AORTA_WALL = 0.15;
// Preserve the calibrated posterior clearance envelope (including the
// perivascular sleeve) independently of the visible lumen and media.
export const DESC_AORTA_MAX_OUTER_R = Math.sqrt(1.33) + 0.2;
/**
 * Chest wall (cm, with its obesity term) of the normal case, for which decisions 150 and 213 placed the posterior column
 * (decision 273). A thicker wall pushes the heart back (`createThoraxModel`), and it used to leave the vertebral body and
 * the aorta where they were: in the difficult window the left atrium, its veins and the inferior wall of the ventricle ran
 * through the aorta.
 */
export const COLUMN_REFERENCE_CHEST_WALL_CM = 2.08;
/** Reference anterior-posterior heart offset (cm) in left-lateral decubitus at expiration before chest-wall/effusion shifts. */
export const COLUMN_REFERENCE_HEART_Z_CM = 0.4;
/** Vertebral body: a vertical cylinder in the midline. */
export const SPINE_Z = -17.3;
export const SPINE_R = 2.2;
/** Centre (torso z) of the posterior mediastinal column behind the left atrium (decision 150). */
export const POSTERIOR_MEDIASTINUM_Z = -15.5;
/**
 * Around the root and the ascending aorta the superior mediastinum widens from nothing at torso y =
 * SUPERIOR_MEDIASTINUM_FROM_Y to its full half width SUPERIOR_MEDIASTINUM_RISE_CM higher, and above them, from
 * SUPERIOR_MEDIASTINUM_FADE_FROM_Y over SUPERIOR_MEDIASTINUM_FADE_CM, returns to the taper of decision 150 (decision 386).
 * That taper rose from y = 2 to y = 6, and beside the root and the ascending aorta, which leave the heart at y = 1.5-4,
 * the lung came within 2 mm of the aortic wall in every case but the tamponade: its pleural face followed the vessel's
 * contour and the five-chamber view showed it under the aortic valve as a second, brighter valve. At its full width up to
 * y = 6 the mediastinum let the beam reach the arch from 6 cm beside the suprasternal notch (18 % of its samples).
 */
export const SUPERIOR_MEDIASTINUM_FROM_Y = 1;
export const SUPERIOR_MEDIASTINUM_RISE_CM = 2;
export const SUPERIOR_MEDIASTINUM_FADE_FROM_Y = 3.25;
export const SUPERIOR_MEDIASTINUM_FADE_CM = 0.75;
/**
 * The esophagus (decision 377): a collapsed muscular tube in the posterior mediastinum, behind the left atrium and in
 * front of the vertebral body, right of the descending aorta. Its centre (torso x, z, cm, carried with the posterior
 * column) and lateral and anteroposterior half-axes (cm; collapsed, 2.0 × 1.5 cm).
 * The apposed mucosa shares the heterogeneous muscle return. Between the left atrium's pericardium (12.5 cm deep in the normal) and the vertebral
 * body (15.1) the posterior mediastinum was 2.3 cm of fat with no name, brighter than muscle: the reviewer read it as an
 * artefact; a dilated atrium flattens it, as in life.
 */
export const ESOPHAGUS_X = 0;
export const ESOPHAGUS_Z = -13.9;
export const ESOPHAGUS_RX = 1.0;
export const ESOPHAGUS_RZ = 0.75;
/**
 * Posterior mediastinal fat around the descending aorta, reaching forward to the pericardium behind the left atrium: the
 * lung wraps the aorta laterally and behind, and does not come between it and the atrium (the oesophagus and fat lie
 * there). In the transverse plane, the aorta's disk widened by `DESC_AORTA_SLEEVE` and drawn forward by
 * `DESC_AORTA_SLEEVE_REACH`, as wide as the aorta all the way (decision 273). It was an ellipse shifted forward that
 * narrowed in front of the aorta, and the lung came in at its sides: tongues of lung 2–5 mm thick lay between the
 * pericardium and the aorta in the long axis and, a gas interface, hid a quarter of the aorta's circle behind them.
 * The retroaortic support extends to a 1.5 cm radius. A narrower vessel leaves more room for fat inside that
 * same pleural boundary.
 */
export const DESC_AORTA_SLEEVE = 1.5 - (DESC_AORTA_R + DESC_AORTA_WALL);
export const DESC_AORTA_SLEEVE_REACH = 2.5;
/**
 * Area strain of the proximal descending aorta, (Amax − Amin)/Amin, by decade of age (MRI in 100 healthy subjects,
 * Redheuil et al., Hypertension 2010;55:319-326, table 1): 33 ± 8 % in the twenties and 31 ± 12 % in the thirties, falling
 * to 13–14 % after sixty as the wall stiffens. [age at the middle of the decade, strain]
 */
const DESC_AORTA_AREA_STRAIN_BY_AGE: readonly (readonly [number, number])[] = [
  [25, 0.33],
  [35, 0.31],
  [45, 0.19],
  [55, 0.18],
  [65, 0.13],
  [75, 0.14],
];

/** Area strain of the descending aorta at an age, interpolated between the decades (decision 272). */
export function descendingAortaAreaStrain(ageYears: number): number {
  const tab = DESC_AORTA_AREA_STRAIN_BY_AGE;
  if (ageYears <= tab[0]![0]) return tab[0]![1];
  for (let i = 1; i < tab.length; i++) {
    const [a1, s1] = tab[i]!;
    if (ageYears <= a1) {
      const [a0, s0] = tab[i - 1]!;
      return s0 + ((s1 - s0) * (ageYears - a0)) / (a1 - a0);
    }
  }
  return tab[tab.length - 1]![1];
}

/**
 * Scale of the descending aorta's lumen radius at a fraction of the pulse pressure (decision 272): the area grows by the
 * strain at the systolic peak from its diastolic size, `DESC_AORTA_R`.
 */
export function descAortaScale(
  t: Pick<ThoraxModel, 'descAortaAreaStrain'>,
  aorticPressure: number,
): number {
  return Math.sqrt(1 + t.descAortaAreaStrain * aorticPressure);
}
export const ANTERIOR_CORRIDOR_CM = 2.5;
/** Smooth transition width (cm) and peak extra fat clearance (cm) at the anterior corridor edge to prevent a flat lung shelf. */
export const ANTERIOR_CORRIDOR_BLEND_CM = 1.0;
export const ANTERIOR_CORRIDOR_FAT_BOOST_CM = 0.65;
/** Diaphragmatic fibrous capsule thickness (cm), smooth subcardiac pericardial-contact fade bands (cm), and gradient step (cm). */
export const DIAPHRAGM_THICKNESS_CM = 0.25;
export const DIAPHRAGM_CONTACT_BAND_CM = [1.05, 1.2] as const;
export const DIAPHRAGM_CONTACT_Z_CM = [-8.5, -7.5] as const;
export const DIAPHRAGM_GRAD_STEP_CM = 0.003;

export function contactSlope(a: number, b: number, x: number): number {
  if (x <= a || x >= b) return 0;
  const t = (x - a) / (b - a);
  return 6 * t * (1 - t) / (b - a);
}
/**
 * Gastric gas pocket posterior to the left liver lobe. A bounded ovoid in torso
 * coordinates gives a curved air interface independent of chest-wall depth.
 * Its height follows the respiratory and positional shift of the liver dome.
 */
export const GASTRIC_FUNDUS_CENTER_CM = v3(5.3, -8.7, -10.1);
export const GASTRIC_FUNDUS_RADII_CM = v3(3.2, 3.5, 2.7);
/**
 * Compact deterministic intrahepatic portal triads distributed across both the right/anterior liver
 * parenchyma (subcostal-IVC above and below the cava) and the left hepatic lobe (subcostal-4C near-field
 * acoustic window), in torso cm with y relative to `diaphragmRiseCm` so they move with respiration.
 * Each tuple is `[ax, ay, az, bx, by, bz, lumenRadiusCm]`, surrounded by a bright fibrous Glisson cuff
 * (`PORTAL_TRIAD_CUFF_CM`), maintaining >= 0.75 cm 3D clearance from the IVC and hepatic vein across
 * all cases, postures, and respiratory phases.
 */
// Crisp anatomical Glisson portal sheath without overly thick target-ring halos.
export const PORTAL_TRIAD_CUFF_CM = 0.098;
export const PORTAL_TRIADS_CM: readonly (readonly [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
])[] = [
  [-2.8, -7.2, -4.3, -1.25, -7.5, -4.6, 0.2],
  [-2.8, -9.4, -4.9, -1.25, -9.1, -5.3, 0.22],
  // Keep the medial tip below the hepatic vein through the respiratory cycle.
  [-3.2, -8.5, -5.7, -1.25, -8.5, -5.94, 0.18],
  [-2.9, -7.7, -3.5, -1.25, -7.9, -3.8, 0.18],
  [-2.6, -10.8, -6.8, -1.1, -10.4, -7.2, 0.19],
  [-2.7, -11.3, -5.2, -1.0, -10.9, -5.6, 0.17],
  [-3.3, -6.8, -3.6, -2.0, -7.0, -4.0, 0.16],
  [2.2, -6.7, -3.5, 3.3, -6.9, -3.9, 0.16],
  [2.2, -6.7, -3.5, 2.74, -7.31, -3.21, 0.115],
];

/**
 * Signed distance-like measure of the mediastinum around the heart (decision 150): negative inside. Beside the heart
 * the lungs meet the pericardial fat pad; the mediastinum proper is a posterior column behind the left atrium
 * (oesophagus, descending aorta, the front of the spine: an ellipse in the transverse plane, centred 1.5 cm right of the
 * midline and 15.5 cm deep, 1.8 cm across and 4.0 cm deep, running the whole height) and a superior one around the great
 * vessels that widens from nothing at the heart's base (torso y = 2 cm) to 2.5 cm on either side by y = 6, and around the
 * root and the ascending aorta from y = 1 to y = 3, fading above y = 3.25 (decision 386). Until then the mediastinum was a straight slab 5 cm wide from front to back at every height
 * and the posterior lung began at a plane 10.5 cm deep: their faces are pleural interfaces, and they crossed the
 * parasternal and apical sectors as straight bright lines. A third region is the fat around the descending aorta
 * (decision 213).
 */
export function mediastinumDistance(x: number, y: number, z: number): number {
  return Math.min(posteriorMediastinumDistance(x, y, z), superiorMediastinumDistance(x, y, z));
}

/**
 * The posterior part of `mediastinumDistance`: the tight anterior retro-atrial contact pad immediately in front of
 * the descending thoracic aorta at cardiac level. Its lateral half-width matches `DESC_AORTA_MAX_OUTER_R` so lung
 * air does not intrude ahead of the systolic aortic flanks in PLAX, while its anterior extent stays tied to the
 * diastolic outer radius (`DESC_AORTA_R + DESC_AORTA_WALL`) so everything behind LA, behind Ao desc, and in
 * A4C/A2C/A3C far fields stays occluded by lung air.
 */
export function posteriorMediastinumDistance(x: number, y: number, z: number): number {
  if (y > 0.2 || z < DESC_AORTA_Z) return 1;
  const rx = DESC_AORTA_MAX_OUTER_R;
  const rz = DESC_AORTA_R + DESC_AORTA_WALL;
  const ax = (x - DESC_AORTA_X) / rx;
  const zClamped = Math.min(Math.max(z - DESC_AORTA_Z, 0), 2.0);
  const az = (z - DESC_AORTA_Z - zClamped) / (rz * 0.85);
  return ax * ax + az * az - 1;
}

/**
 * The superior part of `mediastinumDistance`: confined to the suprasternal aortic-arch visceral window (above the
 * cardiac base and centered on the arch) plus its narrow arch-to-descending-aorta sleeve, so lung air wraps tightly
 * around the ascending aorta and aortic root in PLAX, A2C, A3C, and A5C.
 */
export function superiorMediastinumDistance(x: number, y: number, z: number): number {
  const u = Math.min(1, Math.max(0, (y - 4.2) / 1.8));
  // Widen around the branch origins above the aortopulmonary window.
  // Carry the clavicular fat into the posterior reflection gradually,
  // retaining the narrow paraoesophageal sleeve below the arch.
  const arch = smoothstep(5.3, 6.5, y) * smoothstep(2.8, 4.4, -z);
  const neck = smoothstep(7.1, 10, y) * smoothstep(-15.5, -10.2, z);
  const shoulder = smoothstep(5.5, 7, y) * (1 - smoothstep(-0.6, 1.2, x));
  const halfWidth = (1.8 + 0.65 * arch + 1.05 * neck + 1.35 * shoulder) * u * u * (3 - 2 * u);
  let superior = 1;
  if (halfWidth > 0.05) {
    const sx = (x - 1.2) / halfWidth;
    const postZ = 10.0 - 0.6 * smoothstep(6.5, 8.0, y);
    const sz = (z + 5.8) / (z < -5.8 ? postZ + neck : 4.8 + 0.45 * shoulder);
    superior = sx * sx + sz * sz - 1;
  }
  // The posterior reflection rises above the atrial dome before the
  // periaortic bridge reaches the descending limb.
  const rise = 0.8 * smoothstep(9, 11, -z);
  const v = Math.min(1, Math.max(0, (y - 2.2 - rise) / 1.2));
  const w = Math.min(1, Math.max(0, (y - 5.4) / 0.4));
  const radius = (1.15 + 0.7 * smoothstep(4.35, 5.2, y)) *
    v * v * (3 - 2 * v) * (1 - w * w * (3 - 2 * w));
  let bridge = 1;
  if (radius > 0.05) {
    // The inferior neck of the bridge follows the paraoesophageal column.
    // It turns laterally only above the LA roof, under the arch.
    const bx = 0.5 + (DESC_AORTA_X - 1.7) * smoothstep(4.35, 5.2, y);
    const bz = DESC_AORTA_Z + 8.3;
    const t = Math.min(1, Math.max(0, ((x - 1.2) * bx + (z + 8.3) * bz) / (bx * bx + bz * bz)));
    const dx = (x - 1.2 - t * bx) / radius;
    const dz = (z + 8.3 - t * bz) / radius;
    bridge = dx * dx + dz * dz - 1;
  }
  return Math.min(superior, bridge);
}

/** Gas behind the pulmonary bifurcation. Only the lateral edge of the
 * distal trachea and the left main bronchus enter the arch section. */
export function airwayDistance(x: number, y: number, z: number): number {
  return Math.min(
    sdCapsule(x, y, z, -0.35, 10.5, -10.2, 0.15, 3.75, -11.65, 0.78),
    sdCapsule(x, y, z, 0.15, 3.75, -11.65, 3.7, 1.2, -12.65, 0.47),
  );
}

const ribProbe = makeSample();
/** True inside a rib, as `classifyThorax` draws it: for window searches that must keep the ventricle out of bone shadow. */
export function isInRib(t: ThoraxModel, x: number, y: number, z: number): boolean {
  return classifyThorax(t, x, y, z, ribProbe) && ribProbe.structure === Structure.Rib;
}

/**
 * Classify a torso-frame point that is NOT inside the heart. Returns false for air outside the body. `heartDistCm` is
 * the distance from the point to the outside of the pericardial sac (what `classifyHeart` leaves in `out.sdf` on a
 * miss); without it the lungs keep their borders and nothing wraps the heart. `recess` is the fraction open to the
 * left pleura at this point in the cardiac frame.
 */
export function classifyThorax(
  t: ThoraxModel,
  x: number,
  y: number,
  z: number,
  out: TissueSample,
  heartDistCm = 0,
  daScale = 1,
  recess = 0,
  contactGradient?: (out: TissueSample) => void,
): boolean {
  const zs = skinZ(t, x, y);
  const depth = zs - z; // depth below skin along z
  out.mineralFraction = 0;
  if (depth < 0) {
    out.tissue = Tissue.None;
    out.structure = Structure.None;
    out.sdf = -depth;
    return false;
  }
  out.mx = x;
  out.my = y;
  out.mz = z;
  out.extraReflect = 0;
  out.nx = 0;
  out.ny = 0;
  out.nz = 1;
  if (depth < SKIN_CM) {
    out.tissue = Tissue.Skin;
    out.structure = Structure.ChestWall;
    out.sdf = -Math.min(depth, SKIN_CM - depth);
    return true;
  }
  const T = t.chestWall;
  // Lateral sternocostal cartilage admits a partial return on grazing
  // rays. Preserve the footprint and the acoustic shadow of the bone.
  const sternalDepth = (depth - T * STERNUM_DEPTH_FRACTION) / STERNUM_THICKNESS_CM;
  if (
    Math.abs(x) < STERNUM_HALF_WIDTH_CM &&
    y > STERNUM_BOTTOM_Y_CM &&
    y < STERNUM_TOP_Y_CM &&
    sternalDepth > 0 && sternalDepth < 1
  ) {
    out.tissue = Math.abs(x) > STERNUM_HALF_WIDTH_CM - STERNOCOSTAL_RIM_CM ? Tissue.Cartilage : Tissue.Bone;
    out.structure = Structure.Sternum;
    out.sdf = -0.3;
    return true;
  }
  // Ribs: nearest rib index by y at this x
  if (Math.abs(x) >= 1.6 && Math.abs(x) < t.aw * 0.95) {
    // nearest rib with the spacing it has here: dividing by the sternal spacing (until decision 139) picked the wrong
    // rib lateral to ~5 cm, where the spaces widen, and ribs 5-7 were never drawn over the apical window
    const k = Math.round(ribIndexAt(t, x, y));
    if (k >= 2 && k <= 9) {
      const ry = ribCenterY(t, k, x);
      const rDepth = ribDepth(t);
      const rr = ribRadiusAt(t, x);
      const dy = y - ry,
        dd = depth - rDepth;
      const dist = Math.sqrt(dy * dy + dd * dd) - rr;
      if (dist < 0) {
        out.tissue = Math.abs(x) < 5 ? Tissue.Cartilage : Tissue.Bone;
        out.structure = Structure.Rib;
        out.sdf = dist;
        out.ny = dy / (rr + 1e-6);
        out.nz = -dd / (rr + 1e-6);
        return true;
      }
    }
  }
  if (depth < T) {
    const fasciaDepth = T * FAT_FRACTION;
    if (Math.abs(depth - fasciaDepth) < FASCIA_HALF_CM) {
      out.tissue = Tissue.Fibrous;
      out.structure = Structure.ChestWall;
      out.sdf = -(FASCIA_HALF_CM - Math.abs(depth - fasciaDepth));
      return true;
    }
    out.tissue = depth < fasciaDepth ? Tissue.Fat : Tissue.Muscle;
    out.structure = Structure.ChestWall;
    out.sdf =
      depth < fasciaDepth
        ? -Math.min(depth - SKIN_CM, fasciaDepth - FASCIA_HALF_CM - depth)
        : -Math.min(depth - fasciaDepth - FASCIA_HALF_CM, T - depth);
    return true;
  }
  // Below the diaphragm: the liver dome (highest to the right of the midline, under the right heart) with the
  // diaphragm as a bright fibrous layer on top, raised to meet the right heart that rests on it (decision 229); the
  // subcostal window images the heart through it. Behind the LV inferolateral wall (left posterior pleural recess)
  // and far left of the liver lobe, the left lung reflection replaces liver/diaphragm so PLAX shows only lung.
  if (recess < PLEURAL_RECESS_DIAPHRAGM_CUTOFF && x <= LIVER_LEFT_EXTENT_CM) {
    const yDome = diaphragmY(t, x, z);
    if (y < yDome && z > -14) {
      const dDome = yDome - y;
      let dSurf = dDome;
      if (heartDistCm > 1e-4) {
        const contact =
          smoothstep(...DIAPHRAGM_CONTACT_Z_CM, z) *
          (1 - smoothstep(...DIAPHRAGM_CONTACT_BAND_CM, dDome));
        dSurf = Math.min(dDome, heartDistCm + DIAPHRAGM_THICKNESS_CM * (1 - contact));
      }
      const fibrous = dSurf < DIAPHRAGM_THICKNESS_CM;
      const gx = (x - GASTRIC_FUNDUS_CENTER_CM.x) / GASTRIC_FUNDUS_RADII_CM.x;
      const gy = (y - t.diaphragmRiseCm - GASTRIC_FUNDUS_CENTER_CM.y) / GASTRIC_FUNDUS_RADII_CM.y;
      const gz = (z - GASTRIC_FUNDUS_CENTER_CM.z) / GASTRIC_FUNDUS_RADII_CM.z;
      const fundus = !fibrous && gx * gx + gy * gy + gz * gz < 1;
      if (!fibrous && !fundus && x >= -3.6 && x <= 3.7 && z >= -7.6 && z <= -2.9) {
        const yl = y - t.diaphragmRiseCm;
        if (yl >= -11.7 && yl <= -6.3) {
          let bestD = PORTAL_TRIAD_CUFF_CM;
          let bestNx = 0,
            bestNy = 1,
            bestNz = 0;
          for (let i = 0; i < PORTAL_TRIADS_CM.length; i++) {
            const tr = PORTAL_TRIADS_CM[i]!;
            const bax = tr[3] - tr[0],
              bay = tr[4] - tr[1],
              baz = tr[5] - tr[2];
            const pax = x - tr[0],
              pay = yl - tr[1],
              paz = z - tr[2];
            const bb = bax * bax + bay * bay + baz * baz;
            let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
            if (h < 0) h = 0;
            else if (h > 1) h = 1;
            const rx = pax - bax * h,
              ry = pay - bay * h,
              rz = paz - baz * h;
            const len = Math.sqrt(rx * rx + ry * ry + rz * rz);
            const d = len - tr[6];
            if (d < bestD) {
              bestD = d;
              if (len > 1e-6) {
                const inv = 1 / len;
                bestNx = rx * inv;
                bestNy = ry * inv;
                bestNz = rz * inv;
              } else {
                bestNx = 0;
                bestNy = 1;
                bestNz = 0;
              }
            }
          }
          if (bestD < PORTAL_TRIAD_CUFF_CM) {
            out.my = y - t.diaphragmTravelCm;
            out.structure = Structure.Liver;
            out.nx = bestNx;
            out.ny = bestNy;
            out.nz = bestNz;
            if (bestD < 0) {
              out.tissue = Tissue.Blood;
              out.sdf = bestD;
            } else {
              out.tissue = Tissue.Fibrous;
              out.sdf = -Math.min(bestD, PORTAL_TRIAD_CUFF_CM - bestD);
            }
            return true;
          }
        }
      }
      out.tissue = fibrous ? Tissue.Fibrous : fundus ? Tissue.Lung : Tissue.Liver;
      out.structure = fibrous ? Structure.Diaphragm : fundus ? Structure.Stomach : Structure.Liver;
      out.sdf = fibrous ? -Math.min(dSurf, DIAPHRAGM_THICKNESS_CM - dSurf) : -1;
      if (fibrous) {
        const h = DIAPHRAGM_GRAD_STEP_CM;
        // -∇dDome, then -∇(heartDist + thickness · (1 - contact))
        // where the pericardial surface wins the minimum.
        let nx = (-(diaphragmY(t, x + h, z) - yDome) + (diaphragmY(t, x - h, z) - yDome)) / (2 * h);
        let ny = 1;
        let nz = (-(diaphragmY(t, x, z + h) - yDome) + (diaphragmY(t, x, z - h) - yDome)) / (2 * h);
        if (dSurf < dDome && contactGradient) {
          contactGradient(out);
          const wd = DIAPHRAGM_THICKNESS_CM * smoothstep(...DIAPHRAGM_CONTACT_Z_CM, z)
            * contactSlope(...DIAPHRAGM_CONTACT_BAND_CM, dDome);
          const wz = DIAPHRAGM_THICKNESS_CM * (1 - smoothstep(...DIAPHRAGM_CONTACT_BAND_CM, dDome))
            * contactSlope(...DIAPHRAGM_CONTACT_Z_CM, z);
          if (out.nx * out.nx + out.ny * out.ny + out.nz * out.nz > 1e-10) {
            nx = wd * nx - out.nx;
            ny = wd * ny - out.ny;
            nz = wd * nz + wz - out.nz;
          }
        }
        const length = Math.hypot(nx, ny, nz);
        const inv = (dSurf < DIAPHRAGM_THICKNESS_CM - dSurf ? 1 : -1) / (length || 1);
        out.nx = nx * inv;
        out.ny = ny * inv;
        out.nz = nz * inv;
      } else {
        out.ny = 1;
        out.nz = 0;
      }
      // The dome, hepatic texture and portal triads share a material
      // frame. Keep world coordinates until after contactGradient.
      if (!fundus) out.my = y - t.diaphragmTravelCm;
      return true;
    }
  }
  const zc = z - t.columnShiftCm;
  const posteriorMd = posteriorMediastinumDistance(x, y, zc);
  const superiorMd = superiorMediastinumDistance(x, y, zc);
  const outsideMediastinum = Math.min(posteriorMd, superiorMd) > 0;
  // Descending aorta (behind the left atrium, left of the spine)
  if (y <= t.descAortaTopY) {
    // the lumen expands with the pulse (decision 272); the posterior mediastinal fat around it stays put
    const r = DESC_AORTA_R * daScale;
    const dx = x - DESC_AORTA_X,
      dz = z - DESC_AORTA_Z - t.columnShiftCm;
    const rho = Math.sqrt(dx * dx + dz * dz);
    const d = rho - r;
    if (d < 0) {
      out.tissue = Tissue.Blood;
      out.structure = Structure.DescendingAorta;
      out.sdf = d;
      out.nx = dx / r;
      out.nz = dz / r;
      return true;
    }
    if (d < DESC_AORTA_WALL) {
      out.tissue = Tissue.VesselWall;
      out.structure = Structure.DescendingAorta;
      out.sdf = -Math.min(d, DESC_AORTA_WALL - d);
      const inv = (d < DESC_AORTA_WALL - d ? -1 : 1) / rho;
      out.nx = dx * inv;
      out.ny = 0;
      out.nz = dz * inv;
      return true;
    }
  }
  // Spine and esophagus only inside an acoustic mediastinal window; outside the mediastinum the retro-atrial
  // far field is occluded by lung air so vertical posterior bands do not project to the bottom of the sector.
  if (!outsideMediastinum) {
    const dx = x,
      dz = z - SPINE_Z - t.columnShiftCm;
    const d = Math.sqrt(dx * dx + dz * dz) - SPINE_R;
    if (d < 0) {
      out.tissue = Tissue.Spine;
      out.structure = Structure.Spine;
      out.sdf = d;
      return true;
    }
    const ex = (x - ESOPHAGUS_X) / ESOPHAGUS_RX,
      ez = (z - ESOPHAGUS_Z - t.columnShiftCm) / ESOPHAGUS_RZ;
    const e = Math.sqrt(ex * ex + ez * ez);
    if (e < 1) {
      out.tissue = Tissue.Muscle;
      out.structure = Structure.Esophagus;
      out.sdf = (e - 1) * ESOPHAGUS_RZ;
      const gx = ex / ESOPHAGUS_RX,
        gz = ez / ESOPHAGUS_RZ;
      const gl = Math.sqrt(gx * gx + gz * gz);
      if (gl > 0) {
        out.nx = gx / gl;
        out.nz = gz / gl;
      }
      return true;
    }
  }
  if (x < 0 && y < -2 && zc < -8 && cruralSupport(x, y - t.diaphragmTravelCm, zc) > 0) {
    // Retroperitoneal fat outside the thin diaphragm echo.
    out.tissue = Tissue.Fat;
    out.structure = Structure.None;
    out.sdf = -1;
    out.my = y - t.diaphragmTravelCm;
    return true;
  }
  // Lungs: lateral to the cardiac notch borders (the acoustic windows), and everywhere beyond the pericardial fat pad and
  // the corridor under the chest wall that is not mediastinum (decision 150), except under the heart, which rests on the
  // diaphragm (decision 229). Above the cardiac base (y > 3.2) far from the heart, the anterior pleural margins meet
  // right behind the chest wall.
  const medialMargin = Math.min(leftLungBorderX(t, y) - x, x - rightLungBorderX(t) + rightPleuralTurn(y, depth - T));
  const anteriorCorridor = x < 0.5 && y > 3.8 && heartDistCm > 1.0 ? 0.4 : ANTERIOR_CORRIDOR_CM;
  const corridorEnd = T + anteriorCorridor;
  const corridorFade =
    smoothstep(0, 1.5, x) *
    smoothstep(-2.5, -1.0, y) *
    (1 - smoothstep(corridorEnd, corridorEnd + ANTERIOR_CORRIDOR_BLEND_CM, depth));
  // The subpleural fat widens from 1.5 to 1.8 mm behind the great
  // vessels, merging with the superior mediastinum above the base.
  const basalPad = 0.03 * smoothstep(0.2, 1.6, y) * smoothstep(6, 8, depth - T) *
    (1 - smoothstep(3, 4.2, y));
  const aroundHeart =
    depth > corridorEnd &&
    heartDistCm > (PERICARDIAL_FAT_CM + ANTERIOR_CORRIDOR_FAT_BOOST_CM * corridorFade + basalPad) * (1 - recess);
  // Pre-aortic thymic/anterior mediastinal fat immediately anterior to the proximal ascending aorta:
  // clears the tiny right-lung tongue over arch[4..8] so PLAX & A3C retain continuous anterior and
  // posterior ascending aorta walls while keeping x <= -0.48 untouched for the PLAX pleural reflection.
  const preAorticFat =
    (y > 3.12 && y < 4.5 && zc > -6.75 && zc < -3.6 && x > -0.85 && x < 2.1 && heartDistCm < 1.2) ||
    (y > 2.30 && y < 3.65 && zc > -7.85 && zc < -3.6 && x > -0.22 && x < 2.1 && heartDistCm < 1.4);
  const airway = superiorMd < 0 && y > 2.2 && zc < -9 && airwayDistance(x, y, zc) < 0;
  if (airway || (!preAorticFat && (medialMargin < 0 || aroundHeart) && outsideMediastinum &&
      !isUnderHeart(t, x, y, z, recess, medialMargin, depth - T))) {
    out.tissue = Tissue.Lung;
    out.structure = Structure.Lung;
    out.sdf = -1;
    // normal facing anteriorly at the pleural surface
    out.nz = 1;
    return true;
  }
  // what is left is soft tissue, named by region (decision 377; one «grasa del mediastino» until then): the mediastinum
  // proper, posterior or superior, or else the pericardial fat in front of the heart, over the diaphragm and on the sac
  out.tissue = Tissue.Fat;
  out.structure = outsideMediastinum
    ? Structure.PericardialFat
    : superiorMd < posteriorMd
      ? Structure.SuperiorMediastinum
      : Structure.PosteriorMediastinum;
  out.sdf = -1;
  return true;
}
