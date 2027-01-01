import {
  atrialScaleForVolume,
  sizedLeftAtrium,
  IAS_X,
  FOSSA_Y,
  FOSSA_Z,
  LA_RESERVOIR_MIN,
} from './laGeometry';
import { buildAorticArch, type AorticArchGeometry } from './aorticArch';
import type { CycleState } from '@/simulator/cardiac-cycle/cycleModel';
import { fitOccupiedAtrium } from './laNormalization';
import { makeSample, Structure } from './tissue';
import type { TissueSample } from './tissue';
import { lvCavityRadius, lvProfileG } from './lvShape';
import { RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD } from './lvSegments';
import { rvRadialScale } from './rv';
import {
  AV_AXIS,
  MITRAL_CENTRE_X,
  MITRAL_CENTRE_Y,
  MITRAL_SHORT_AXIS_CM,
  heartToTorso,
  torsoToHeart,
} from './heartFrame';
import {
  DESC_AORTA_MAX_OUTER_R,
  DESC_AORTA_R,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  SPINE_Z,
} from './thoraxModel';
import { buildParietalSac, LA_WALL_CM, PERICARDIUM_CM, type ParietalSac } from './classify/pericardium';
import { ctx as classifyCtx } from './classify/context';
import { placeVascularNeighbours } from './vascularPlacement';
import { computeChamberPose, type ChamberPose } from './heartPose';
import { classifyChambers } from './classify';
import type { HeartModel } from './heartModel';
import type { Vec3 } from '@/core/vec3';
import { add, cross, dot, normalize, scale, sub, v3 } from '@/core/vec3';

// ---- Fixed anatomical anchor points (heart frame, ED), scaled by LV size where sensible ----
/**
 * Where and how the superior vena cava joins the right atrium (decision 324). Its junction was set at the basal pole of the
 * atrium in the heart frame, which in the torso points right and back more than up: the cava joined the atrium 2.4 cm
 * below the aortic valve in the normal case and rose through the apical four-chamber plane, where it drew a circle beyond
 * the atrium (1.2 % of the sector). Over twenty healthy hearts of a four-chamber CT atlas (Rodero et al., PLoS Comput Biol
 * 2021) the cava 3 cm from the atrium lies 3.8 cm right of the aortic valve, 1.3 cm above it and 1.0 cm behind, and its
 * direction there (the normal of the ring where the atlas cut it) is up and back, (0.08, 0.62, −0.78) in the torso.
 * The junction is now the atrium's surface in the torso direction SVC_JUNCTION_TORSO from its centre (superior-posterior
 * roof), SVC_JUNCTION_INSET_CM inside it; an entry segment SVC_ENTRY_CM long leaves up and back along SVC_ENTRY_TORSO
 * (close to the Rodero CT atlas direction) before rising vertically along `tSup`, keeping the cava clear of the apical
 * five-chamber plane without a sharp elbow.
 */
export const SVC_JUNCTION_TORSO: readonly [number, number, number] = [-0.3, 0.62, -0.73];
export const SVC_JUNCTION_INSET_CM = 1.0;
export const SVC_ENTRY_TORSO: readonly [number, number, number] = [0.08, 0.55, -0.83];
export const SVC_ENTRY_CM = 1.5;
const SVC_JUNCTION_REF_TORSO: readonly [number, number, number] = [-0.15, 1, -0.15];
const SVC_ENTRY_REF_TORSO: readonly [number, number, number] = [0.08, 0.62, -0.78];
/**
 * The right atrial appendage leaves the atrium's anterosuperior face (decisions 323-324), in front of the cava's junction,
 * the crista terminalis between them: its base is the atrium's surface in the torso direction RAA_BASE_TORSO from its
 * centre, RAA_BASE_INSET_CM inside it. Set at first along the heart frame's anterior axis, which in the torso points
 * mostly up, the base sat on the atrial roof where the cava joins, and the cava opened into the appendage.
 */
export const RAA_BASE_TORSO: readonly [number, number, number] = [-0.15, 0.55, 0.82];
export const RAA_BASE_INSET_CM = 0.6;

/**
 * The intrahepatic inferior vena cava below the capsule `ivcA`–`ivcB` (heart frame, cm; PR 173, named in decision 338):
 * a second capsule of the same radius from `ivcB`, 4.1 cm long, that in the torso runs on downwards and backwards
 * (1.4 cm to the right, 3.1 cm down, 2.4 cm back), as the cava does in its groove behind the liver. It draws the cava
 * across the subcostal IVC view and the A2C's far field (37,064 of the canonical planes' samples) instead of ending in
 * the liver 5 cm below the atrium.
 */
export const IVC_HEPATIC_SEGMENT_CM: readonly [number, number, number] = [-0.5, -4.0, -1.0];

export interface Anchors {
  mvCenter: Vec3;
  mvR: number;
  avCenter: Vec3;
  avAxis: Vec3;
  avR: number;
  sinusR: number;
  ascR: number;
  laCenter: Vec3;
  laR: Vec3;
  /** Centroid of the left atrial blood the volume fit counted (body and posterior prism, decision 330): where the
   * cavity is, which the body's centre is not once the prism carries blood back to the column. */
  laCentroid: Vec3;
  raCenter: Vec3;
  raR: Vec3;
  rvCenter: Vec3;
  rvR: Vec3;
  /** RV crescent: maximal thickness (A4C basal diameter), azimuth span (rad, through π) and apex level (fraction of L). */
  rvT: number;
  /** Radial contraction of the RV free wall relative to a normal heart, from the case's TAPSE (decision 220). */
  rvRadialScale: number;
  /** TAPSE of the case (cm): the free wall's radial state is its annulus's excursion over it (decision 243). */
  rvTapseCm: number;
  rvAzA: number;
  rvAzP: number;
  rvApexFrac: number;
  tvCenter: Vec3;
  tvR: number;
  rvotA: Vec3; // infundibulum entry (RV anterior base)
  rvotM: Vec3; // outflow mid point (bowed anteriorly over the aortic root)
  rvotB: Vec3; // pulmonary valve plane
  rvotRa: number; // proximal (infundibular) radius
  rvotRm: number;
  rvotR: number; // distal radius at the valve
  paDir: Vec3;
  paEnd: Vec3; // bifurcation of the trunk
  paR: number;
  paStj: Vec3; // sinotubular junction: the trunk widens from the root radius at the valve to its own radius here
  paRootR: number;
  rpaEnd: Vec3; // right pulmonary artery (runs to the patient's right, behind the ascending aorta)
  rpaR: number;
  lpaEnd: Vec3;
  lpaR: number;
  pvR: number; // pulmonary annulus radius
  /** RV anterior papillary muscle (moderator-band insertion): azimuth and level fractions of root and tip. */
  rvPapAz: number;
  rvPapZetaBase: number;
  rvPapZetaTip: number;
  /** Minimal radial fraction of the left atrial body (end-diastole): a dilated, remodelled atrium empties less. */
  laReservoir: number;
  /** The same for the right atrium (decision 149's value, kept apart in decision 330). */
  raReservoir: number;
  /**
   * Tangent plane of the posterior left atrial wall, fixed in the thorax beside the descending aorta at its systolic
   * maximum plus the pericardium and the atrial wall. The atrial body curves anteriorly away from this plane.
   * `laPostN` is the unit normal in the heart frame, toward the torso's posterior.
   */
  laPostN: Vec3;
  laPostD: number;
  /** Interatrial septal plane (x) and fossa ovalis centre (y, z). */
  iasX: number;
  fossaY: number;
  fossaZ: number;
  /** Venae cavae and a hepatic vein as capsules (heart frame; directions follow the patient's torso). */
  svcA: Vec3;
  /** Centre of the right atrial appendage's base (decision 324). */
  raaBase: Vec3;
  /** End of the superior vena cava's entry segment, where it turns upward (decision 324). */
  svcM: Vec3;
  svcB: Vec3;
  svcR: number;
  ivcA: Vec3;
  ivcB: Vec3;
  ivcR: number;
  /** Calibrated reference IVC endpoints preserved only for `atrialVolumeReference` RA volume calibration. */
  ivcRefA?: Vec3;
  ivcRefB?: Vec3;
  hvA: Vec3;
  hvB: Vec3;
  /** Papillary root azimuths, reference tethering geometry and muscle radius. */
  papAzAL: number;
  papAzPM: number;
  papZetaBase: number;
  papZetaTip: number;
  papTipFrac: number;
  papR: number;
}

/** AL and PM columns in the end-diastolic LV. The view landmarks and
 * moving chordal origins use the same oblique muscle axes. */
export const PAPILLARY_AXES = [
  { rootLevel: 0.60, tipLevel: 0.28, tipTurn: 0, tipRadiusFrac: 0.56, referenceAz: -0.5 },
  { rootLevel: 0.625, tipLevel: 0.32, tipTurn: 0.42, tipRadiusFrac: 0.75, referenceAz: -2.4 },
] as const;

/** Commissure registration about the flow axis, shared by valve, sinuses and Doppler. */
export const AV_CUSP_AZIMUTH_RAD = 0.45;

/** Keep the reference collar and heavily calcified stenotic annulus fixed on AV_AXIS
 * (preserving PSAX-AV perpendicularity and axial planimetry within ±2% of GOA), while
 * allowing effusion hearts full posterior STJ mobility so A5C keeps tubular ascending aorta. */
function rootMobility(m: HeartModel): number {
  if (m.atrialVolumeReference || m.calibratingChambers) return 0;
  return Math.max(0, 1 - 1.25 * m.anatomy.aorticValve.calcification);
}

/** Anatomical anchors; LA size is normalized against the actual clipped body and nominal annular excursion. */
export function anchors(m: HeartModel): Anchors {
  const mobility = rootMobility(m);
  const a = m.anatomy;
  const L = m.lv.lengthCm;
  // Atria: ellipsoids scaled from the case volume (maximal volume, end-systole) with the proportions of a
  // normal LA (AP < transverse < long) and RA; the long axis follows the annulus (reservoir stretch).
  const laK = atrialScaleForVolume(a.la.volumeMl, m.physiology.mapseCm, a.la.apDiameterCm);
  // the posterior wall of the left atrium, on the descending aorta (decision 330): the torso's posterior in the heart
  // frame, and the plane tangent to the aorta at its systolic maximum plus the pericardium and the atrial wall
  const laPostN = normalize(v3(-m.frame.ex.z, -m.frame.ey.z, -m.frame.ez.z));
  const laPostD = dot(
    torsoToHeart(
      m.frame,
      v3(
        DESC_AORTA_X,
        0,
        DESC_AORTA_Z + m.columnShiftCm + DESC_AORTA_MAX_OUTER_R + PERICARDIUM_CM + LA_WALL_CM,
      ),
    ),
    laPostN,
  );
  // Anchor the anterior LA center to the mitral hinge plane while the posterior prism expands into laCenterShift
  const laCenterShift = m.atrialVolumeReference ? 0 : (m.laDilationColumnShiftCm ?? 0);
  const laWall = { nx: laPostN.x, ny: laPostN.y, nz: laPostN.z, d: laPostD - 1.45 * laCenterShift };
  const { center: laCenter, radii: laR } = sizedLeftAtrium(laK, a.la.apDiameterCm, laWall);
  const raK = Math.cbrt(a.ra.volumeMl / 44);
  const raRx = 2.15 * raK,
    raRy = 1.93 * raK,
    raRz = 1.86 * raK;
  const rvR = a.rv.basalDiameterCm / 2;
  // both atria overlap the interatrial plane by 0.35 cm and are clipped flat against it (classifyChambers)
  const iasX = IAS_X;
  const raCenter = v3(iasX + 0.35 - raRx, -0.5 - raRx * 0.1, -raRz * 0.72 + 0.05);
  // LV hypertrophy must not crush the right heart: the RV/RVOT anchors move with the septal thickness
  const dWall = (a.lv.ivsdCm - 0.9) * 1.5;
  // The subpulmonary infundibulum winds across the FRONT of the aortic root and the pulmonary annulus sits
  // about 1.5 cm above the aortic one, pointing posteriorly, superiorly and to the left. Both semilunar
  // valves therefore fall close to one oblique plane, which is what makes the parasternal short axis of the
  // great vessels possible at all. Until 2026-09-12 the pulmonary valve sat 4.65 cm anterior and 2.35 cm
  // superior to the aortic one (centres 5.3 cm apart, against 2.5-3 cm in the adult): the PSAX-AV plane then
  // missed it by 3.73 cm, the trunk by 6.25 cm and the infundibular mid point by 2.31 cm, so that view showed
  // the aorta floating with no outflow tract, no pulmonary valve and no trunk. The root reaches y ~ 2.85,
  // so the infundibulum still passes in front of it.
  // Septal hypertrophy pushes the right heart forward, but not uniformly: the infundibular inlet sits on the
  // septum and takes the whole displacement, while the pulmonary annulus is tethered to the fibrous skeleton
  // and the trunk and barely moves. Applying dWall whole along the outflow tract separated the semilunar
  // valves by 4.51 cm in the HOCM case and 3.54 in severe aortic stenosis (2.88 in the normal heart, adult
  // reference 2.5-3.0) — caught by the new av-pv-distance measure, not by eye.
  // Placed from TORSO coordinates, not from the heart frame: the pulmonary valve sits ~1.5 cm cranial,
  // ~1.5 cm anterior and ~1.0 cm to the patient's left of the aortic one (it points at the left shoulder).
  // The first attempt at this put those 1.5 cm along the heart's base-apex axis, which is tilted with
  // respect to the body, and left the valve 2.78 cm cranial, 0.53 cm to the RIGHT and barely anterior —
  // the plane through the three valve centres then sat 64° from the aortic root axis instead of under 30°,
  // which is why no probe angle could show a round aorta ringed by the other valves.
  const rvotB = v3(-0.48, 3.57 + dWall * 0.2, 0.47);
  // torso directions in the heart frame: the pulmonary branches run horizontally in the patient
  const f = m.frame;
  const dirH = (d: Vec3): Vec3 => v3(dot(d, f.ex), dot(d, f.ey), dot(d, f.ez));
  // The trunk leaves the pulmonary valve backward, upward and to the left, around the left side of the ascending aorta
  // to its bifurcation behind it, so the great arteries cross. Given along the heart's axes it ran straight up and back in
  // the torso (−0.01, 0.83, −0.56), with no leftward course, 46° from the root axis (decision 86): the great-vessel short
  // axis cut it obliquely and never the pulmonary valve. The only measured crossing angle found is fetal (78 ± 10°,
  // 59–97°, smaller with gestational age); no adult value was found, so the 79° this direction gives is an assumption.
  const paRef = normalize(dirH(v3(0.4, 0.5, -0.77)));
  // Cross the aorta more transversely, so the distal trunk and the
  // bifurcation are continuous with the valve in the great-vessel plane.
  const paDir = m.atrialVolumeReference || m.calibratingChambers
    ? paRef : normalize(add(paRef, scale(AV_AXIS, -0.12)));
  const paEnd = add(rvotB, scale(paDir, 3.6));
  const tRight = dirH(v3(-1, 0, 0)),
    tLeft = dirH(v3(1, 0, 0)),
    tPost = dirH(v3(0, 0, -1)),
    tAnt = dirH(v3(0, 0, 1)),
    tSup = dirH(v3(0, 1, 0)),
    tInf = dirH(v3(0, -1, 0));
  // venae cavae: SVC from the RA's top (decision 324), IVC from the posterior RA floor downward and back
  const tvZ0 = 0.7;
  // the cava joins the atrium at its top in the torso, and leaves it up and back before it rises (decision 324)
  const svcJuncTorso = m.atrialVolumeReference ? SVC_JUNCTION_REF_TORSO : SVC_JUNCTION_TORSO;
  const svcEntryTorso = m.atrialVolumeReference ? SVC_ENTRY_REF_TORSO : SVC_ENTRY_TORSO;
  const svcUp = normalize(dirH(v3(...svcJuncTorso)));
  const svcReach =
    1 / Math.hypot(svcUp.x / raRx, svcUp.y / raRy, svcUp.z / raRz) - SVC_JUNCTION_INSET_CM;
  const svcRoot = add(raCenter, scale(svcUp, svcReach));
  const svcElbow = add(svcRoot, scale(normalize(dirH(v3(...svcEntryTorso))), SVC_ENTRY_CM));
  const live = !m.atrialVolumeReference && !m.calibratingChambers;
  // The superior cava joins the posterior wall and then rises behind
  // the caval rim. A dilated RA carries its elbow posteriorly. Displace
  // the bend laterally as the sac fills to clear the right pulmonary veins.
  // Keep the registered superior endpoint and CT/calibration chart.
  const stretch = Math.max(0, raRy - 1.95);
  const shift = Math.min(1, a.pericardium.effusionCm);
  const svcA = live
    ? add(svcRoot, v3(-0.45 + 0.3 * shift, -1.10 + 0.25 * shift, 0.27 - 0.2 * shift))
    : svcRoot;
  const svcM = live
    ? add(svcElbow, v3(-0.16 - 1.75 * shift, -0.92 - stretch - 0.1 * shift, 0.86 - stretch - 0.7 * shift))
    : svcElbow;
  const raaU = normalize(dirH(v3(...RAA_BASE_TORSO)));
  const raaBase = add(
    raCenter,
    scale(raaU, 1 / Math.hypot(raaU.x / raRx, raaU.y / raRy, raaU.z / raRz) - RAA_BASE_INSET_CM),
  );
  // Shift the IVC ostium basally and rightward into the true inferior-posterior RA (aligned with the
  // Rodero CT cavo-atrial ostium) so the closed tricuspid leaflet never projects across the IVC–RA
  // ostium in subcostal-ivc, keeping ivcB - ivcA parallel and volumeHeart ivcOffset self-consistent.
  const ivcA = v3(raCenter.x - 0.6, raCenter.y - 0.45 * raRy, tvZ0 - 1.05);
  const ivcDir = normalize(add(tInf, scale(tPost, 0.25)));
  const hvA = add(ivcA, scale(ivcDir, 2.4));
  const ivcRefA = m.atrialVolumeReference
    ? v3(raCenter.x + 0.3, raCenter.y - 0.45 * raRy, tvZ0 + 0.25 - 0.4)
    : undefined;
  const ivcRefB = ivcRefA ? add(ivcRefA, scale(ivcDir, 5.0)) : undefined;
  return {
    mvCenter: v3(MITRAL_CENTRE_X, MITRAL_CENTRE_Y, 0),
    mvR: a.mitral.annulusDiameterCm / 2,
    avCenter: v3(-0.7, 1.35, -0.25),
    // Set the direction at the annulus rather than shearing the cusps.
    // In the mobile root the outflow runs slightly more septally (~31°
    // from the ventricular axis). Keep the fixed registration and calcified AS axis intact.
    avAxis: mobility ? normalize(add(AV_AXIS, scale(v3(-0.086, -0.064, -0.052), mobility))) : AV_AXIS,
    avR: a.aorta.annulusCm / 2,
    sinusR: a.aorta.sinusCm / 2,
    ascR: a.aorta.ascendingCm / 2,
    // both atria hang from the interatrial plane (x ≈ −2.3) so that enlarging one never swallows the septum
    laCenter,
    laR,
    laCentroid: laCenter,
    raCenter,
    raR: v3(raRx, raRy, raRz),
    // RV modelled as a large ellipsoid carved by the LV epicardium → crescent wrapping the septum;
    // it reaches medially (RV/LV basal ratio ≈ 0.6 in A4C) and its apex sits ~0.85 of the LV length
    // RV as a crescent wrapped around the septum between the interventricular grooves (see rvCrescent);
    // rvCenter/rvR only bound it (ghost overlay, coarse tools)
    rvCenter: v3(-(m.lv.rMax + a.lv.ivsdCm + 1.1 * rvR), -0.1, L * 0.4),
    rvR: v3(1.1 * rvR + 0.4, 1.1 * rvR + 1.6, L * 0.46),
    rvT: a.rv.basalDiameterCm,
    rvRadialScale: rvRadialScale(m.physiology.tapseCm),
    rvTapseCm: m.physiology.tapseCm,
    rvAzA: RV_GROOVE_ANTERIOR_RAD,
    rvAzP: RV_GROOVE_INFERIOR_RAD,
    rvApexFrac: Math.min(0.9, Math.max(0.7, (a.rv.lengthCm + 0.8) / L)),
    // tricuspid annulus: its medial edge sits on the RV side of the septum, whatever the LV size or wall thickness
    // the tricuspid annulus is ~0.7 cm more apical than the mitral (normal apical offset 0.5–1 cm)
    tvCenter: v3(
      -(
        m.lv.rMax * lvProfileG(m.lv.shape, 0.12) +
        a.lv.ivsdCm +
        0.25 +
        a.tricuspid.annulusDiameterCm / 2
      ),
      -0.2,
      0.7,
    ),
    tvR: a.tricuspid.annulusDiameterCm / 2,
    // the inlet sits deep in the anterior RV: pulling the whole tract up to the repositioned pulmonary valve
    // shortened it from 4.3 to 2.6 cm and cost the right ventricle 13% of its volume (162 -> 141 mL in the
    // pulmonary hypertension case), because the outflow tract is part of the chamber
    rvotA: v3(-3.25, 3.05 + dWall, 1.25),
    rvotM: v3(-1.7, 3.95 + dWall * 0.55, 0.4),
    rvotB,
    rvotRa:
      1.3 *
      (m.atrialVolumeReference
        ? 1
        : 1 + Math.min(0.1, (0.35 * Math.max(0, a.pulmonaryArtery.trunkDiameterCm / 2 - 1.15)) / 1.15)),
    rvotRm:
      1.2 *
      (m.atrialVolumeReference
        ? 1
        : 1 + Math.min(0.1, (0.35 * Math.max(0, a.pulmonaryArtery.trunkDiameterCm / 2 - 1.15)) / 1.15)),
    rvotR:
      1.1 *
      (m.atrialVolumeReference
        ? 1
        : 1 + Math.min(0.1, (0.35 * Math.max(0, a.pulmonaryArtery.trunkDiameterCm / 2 - 1.15)) / 1.15)),
    paDir,
    paEnd,
    // the trunk of the case, and branches that dilate with it (decision 109): it was 2.3 cm in every case. It leaves the
    // valve with the radius of the root (the cusps hinge 1 mm inside it) and reaches its own at the sinotubular junction,
    // at the height of the commissures: 19.4 ± 2.0 mm by CT in 50 adults (Jelenc et al., ICVTS 2024;39:ivae206), sinus
    // heights of 15-19 mm in 182 autopsied hearts (Lis et al., Clin Anat 2023;36:234-41). Starting at the valve with its
    // full radius, the trunk of 3.2 cm left the cusps 5.5 mm from its wall and its rounded end widened the outflow tract
    // 8 mm below the valve from a radius of 0.83 to 1.39 cm.
    paR: a.pulmonaryArtery.trunkDiameterCm / 2,
    paStj: add(rvotB, scale(paDir, 1.9)),
    paRootR: m.atrialVolumeReference
      ? 1.15
      : Math.min(1.38, 1.15 + 0.45 * Math.max(0, a.pulmonaryArtery.trunkDiameterCm / 2 - 1.15)),
    rpaEnd: add(paEnd, scale(normalize(add(tRight, scale(tPost, 0.45))), 4.4)),
    rpaR: (m.atrialVolumeReference || m.calibratingChambers ? 0.8 : 0.94) * (a.pulmonaryArtery.trunkDiameterCm / 2.3),
    lpaEnd: add(paEnd, scale(normalize(add(add(tLeft, scale(tPost, 0.6)), scale(tSup, 0.2))), 3.0)),
    lpaR: 0.75 * (a.pulmonaryArtery.trunkDiameterCm / 2.3),
    pvR: m.atrialVolumeReference
      ? 1.05
      : Math.min(1.28, 1.05 + 0.45 * Math.max(0, a.pulmonaryArtery.trunkDiameterCm / 2 - 1.15)),
    // Root the anterior papillary muscle where the oblique septomarginal
    // trabecula reaches the free wall. Follow the septal rotation as
    // the crescent rounds in pressure overload, so the head stays clear
    // of the inflow chord. Preserve the registered CT chart.
    rvPapAz: m.atrialVolumeReference || m.calibratingChambers
      ? 2.35 : 3.055 + 0.15 * a.rv.septalFlattening,
    rvPapZetaBase: 0.68,
    rvPapZetaTip: 0.46,
    laReservoir: LA_RESERVOIR_MIN + 0.1 * Math.min(1, Math.max(0, (a.la.volumeMl - 60) / 60)),
    // the right atrium keeps the radial fraction of decision 149: the left one's changed with its fixed posterior wall
    // (decision 330), and shared, it shrank the right atrium and opened a seam between it and its appendage
    raReservoir: 0.84 + 0.1 * Math.min(1, Math.max(0, (a.ra.volumeMl - 60) / 60)),
    laPostN,
    laPostD,
    iasX,
    fossaY: FOSSA_Y,
    fossaZ: FOSSA_Z,
    svcA,
    raaBase,
    svcM,
    svcB: add(svcElbow, scale(tSup, 4.2 - SVC_ENTRY_CM)),
    svcR: m.atrialVolumeReference ? 0.9 : 0.76,
    ivcA,
    ivcB: add(ivcA, scale(ivcDir, 5.0)),
    ivcR: a.ivc.diameterCm / 2,
    ...(ivcRefA && ivcRefB ? { ivcRefA, ivcRefB } : {}),
    hvA,
    // The middle hepatic vein courses anteriorly, inferiorly and about
    // 5 mm to the left within the liver. Preserve the CT fit. Both
    // classifiers read these same packed endpoints.
    hvB: add(
      hvA,
      scale(
        normalize(
          add(
            add(
              scale(tAnt, m.atrialVolumeReference ? 0.65 : 0.63),
              scale(tLeft, m.atrialVolumeReference ? 0.3 : 0.2),
            ),
            scale(tInf, m.atrialVolumeReference ? 0.65 : 0.72),
          ),
        ),
        2.5,
      ),
    ),
    // The inferior root sits closer to the posterior wall than the
    // original tethering reference. Keep the reference chart fixed.
    papAzAL: m.atrialVolumeReference ? PAPILLARY_AXES[0].referenceAz : 0.26,
    papAzPM: m.atrialVolumeReference || m.calibratingChambers ? PAPILLARY_AXES[1].referenceAz : -1.96,
    papZetaBase: 0.6,
    papZetaTip: 0.33,
    papTipFrac: 0.5,
    papR: m.atrialVolumeReference ? 0.55 : 0.64,
  };
}

/** Landmark used by the view-recognition engine (heart frame at ED). */
export interface Landmark {
  id: string;
  label: string;
  p: Vec3; // heart frame
  radius: number; // tolerance radius for "in plane" tests (cm)
}

const restArchCache = new WeakMap<HeartModel, AorticArchGeometry>();

/** The aortic arch at rest (end diastole), heart frame: the path the landmarks and the suprasternal plane are read from. */
export function restAorticArch(m: HeartModel): AorticArchGeometry {
  let geometry = restArchCache.get(m);
  if (!geometry) {
    geometry = buildAorticArch(
      m,
      computeChamberPose(m, extremeState(m, false)),
      m.atrialVolumeReference ? 1 : DESC_AORTA_R,
      anchorsCached(m),
    );
    restArchCache.set(m, geometry);
  }
  return geometry;
}

/** Centre of a papillary column 40% of the way from wall to tip at ED. */
export function papillaryLandmark(m: HeartModel, side: 0 | 1): Vec3 {
  const A = anchorsCached(m), L = m.lv.lengthCm;
  const axis = m.atrialVolumeReference || m.calibratingChambers ? undefined : PAPILLARY_AXES[side];
  const az = side === 0 ? A.papAzAL : A.papAzPM;
  const tipAz = az + (axis?.tipTurn ?? 0);
  const zb = (axis?.rootLevel ?? A.papZetaBase) * L,
    zt = (axis?.tipLevel ?? A.papZetaTip) * L;
  const rb = lvCavityRadius(m.lv.shape, m.lv.edProfile, az, zb) + 0.25,
    rt = lvCavityRadius(m.lv.shape, m.lv.edProfile, tipAz, zt) * (axis?.tipRadiusFrac ?? A.papTipFrac);
  const root = v3(rb * Math.cos(az), rb * Math.sin(az), zb);
  const tip = v3(rt * Math.cos(tipAz), rt * Math.sin(tipAz), zt);
  return add(scale(root, 0.6), scale(tip, 0.4));
}

export function heartLandmarks(m: HeartModel): Landmark[] {
  const A = anchorsCached(m);
  const arch = restAorticArch(m).arch;
  const L = m.lv.lengthCm;
  const a = m.lv.rMax * lvProfileG(m.lv.shape, 0.45) + 0.45, // mid-wall radius at the mid level
    b = a * m.lv.shape.ratio;
  // the same at the level of the mitral short axis
  const zB = MITRAL_SHORT_AXIS_CM;
  const aB = m.lv.rMax * lvProfileG(m.lv.shape, zB / L) + 0.45,
    bB = aB * m.lv.shape.ratio;
  const rvc = A.rvCenter;
  return [
    {
      id: 'aortic-arch-crest',
      label: 'Cayado aórtico',
      p: arch[32]!.p,
      radius: arch[32]!.radiusCm,
    },
    {
      id: 'arch-descending-junction',
      label: 'Aorta descendente proximal',
      p: arch[48]!.p,
      radius: arch[48]!.radiusCm,
    },
    { id: 'lv-apex', label: 'Ápex VI', p: v3(0, 0, L - 0.3), radius: 0.8 },
    { id: 'lv-apical-cavity', label: 'Cavidad apical VI', p: v3(0, 0, L * 0.8), radius: 0.9 },
    { id: 'lv-mid', label: 'Cavidad VI (mitad)', p: v3(0, 0, L * 0.5), radius: 1.2 },
    { id: 'mv', label: 'Válvula mitral', p: v3(A.mvCenter.x, A.mvCenter.y, 0.7), radius: 1.2 },
    { id: 'av', label: 'Válvula aórtica', p: A.avCenter, radius: 1.0 },
    { id: 'lvot', label: 'TSVI', p: add(A.avCenter, scale(A.avAxis, -0.55)), radius: 0.9 },
    {
      id: 'aortic-root',
      label: 'Raíz aórtica',
      p: add(A.avCenter, scale(A.avAxis, 1.8)),
      radius: 1.1,
    },
    // the centroid of the blood the volume fit counted, with the radius of the sphere of the declared volume (decision
    // 330): the body's centre is not where the cavity is once the prism carries blood back to the column and the base
    // flares to the annulus (0.6 cm lateral and 1 cm basal of it in the normal case), and a fixed 1.5 cm sphere reached
    // 1.28 cm from the plane, which the long-axis planes passed by 0.02-0.23 cm and the aortic short axis, which cuts the
    // atrium's roof, by 1.3-1.4 cm from the centroid
    {
      id: 'la',
      label: 'Aurícula izquierda',
      p: A.laCentroid,
      radius: Math.cbrt((3 * m.anatomy.la.volumeMl) / (4 * Math.PI)),
    },
    { id: 'ra', label: 'Aurícula derecha', p: A.raCenter, radius: 1.4 },
    { id: 'rv', label: 'Ventrículo derecho (entrada)', p: v3(rvc.x, -0.35, L * 0.35), radius: 1.3 },
    { id: 'pa', label: 'Tronco pulmonar', p: add(A.rvotB, scale(A.paDir, 1.5)), radius: 1.0 },
    { id: 'pa-bifurcation', label: 'Bifurcación pulmonar', p: A.paEnd, radius: 1.0 },
    {
      id: 'rv-anterior',
      label: 'Ventrículo derecho (anterior)',
      p: v3((a + 0.6) * Math.cos(2.1), (b + 0.6) * Math.sin(2.1) + 0.5, L * 0.35),
      radius: 0.9,
    },
    // derived from the infundibular anchor instead of fixed coordinates: pinned at (-1.7, 4.7, -1.2) it was
    // left behind in the pericardium the moment the outflow tract moved (decision 62)
    { id: 'rvot', label: 'TSVD', p: A.rvotM, radius: 1.0 },
    // RV inflow near the inferior (diaphragmatic) wall: what the subcostal window cuts first
    {
      id: 'rv-inferior',
      label: 'Ventrículo derecho (inferior)',
      p: v3(-(a + 1.8) * 0.94, -(a + 1.8) * 0.35 - 0.2, L * 0.3),
      radius: 1.2,
    },
    {
      id: 'tv',
      label: 'Válvula tricúspide',
      p: v3(A.tvCenter.x, A.tvCenter.y, A.tvCenter.z + 0.7),
      radius: 1.2,
    },
    {
      id: 'ivs-anteroseptal',
      label: 'Septum anteroseptal',
      p: v3(-a * 0.5, b * 0.87, L * 0.45),
      radius: 0.9,
    },
    {
      id: 'ivs-inferoseptal',
      label: 'Septum inferoseptal',
      p: v3(-a * 1.0, -b * 0.1, L * 0.45),
      radius: 0.9,
    },
    {
      id: 'wall-inferolateral',
      label: 'Pared inferolateral',
      p: v3(a * 0.5, -b * 0.87, L * 0.45),
      radius: 0.9,
    },
    // the basal walls and the RV inflow the mitral short axis cuts; the mid-level ones lie 0.8-1.7 cm toward the apex
    // (1.6-2.5 at the 1.4 cm level before decision 368)
    {
      id: 'ivs-inferoseptal-basal',
      label: 'Septum inferoseptal basal',
      p: v3(-aB * 1.0, -bB * 0.1, zB),
      radius: 0.9,
    },
    {
      id: 'wall-inferolateral-basal',
      label: 'Pared inferolateral basal',
      p: v3(aB * 0.5, -bB * 0.87, zB),
      radius: 0.9,
    },
    { id: 'rv-basal', label: 'Ventrículo derecho (basal)', p: v3(rvc.x, -0.35, zB), radius: 1.3 },
    // the leaflet tips at the same level, where they open in diastole (decision 368): the valve's own landmark sits in its
    // body, 0.7 cm from the annulus, which the mitral short axis no longer reaches
    {
      id: 'mv-tips',
      label: 'Velos mitrales (puntas)',
      p: v3(A.mvCenter.x, A.mvCenter.y, zB),
      radius: 1.2,
    },
    {
      id: 'wall-anterolateral',
      label: 'Pared anterolateral',
      p: v3(a * 1.0, b * 0.1, L * 0.45),
      radius: 0.9,
    },
    // A2C walls lie 60° from the A4C plane (AHA: anterior at 90°, anterolateral at 30°; here A4C is at 2°)
    {
      id: 'wall-anterior',
      label: 'Pared anterior',
      p: v3(a * 0.469, b * 0.883, L * 0.45),
      radius: 0.9,
    },
    {
      id: 'wall-inferior',
      label: 'Pared inferior',
      p: v3(-a * 0.469, -b * 0.883, L * 0.45),
      radius: 0.9,
    },
    { id: 'pap-al', label: 'Papilar anterolateral', p: papillaryLandmark(m, 0), radius: 0.7 },
    // a thorax structure: the point of its axis at the height of the posterior mitral annulus, behind the atrioventricular
    // groove where the long axis shows it (decision 213); it used to be a fixed heart-frame point 1.5 cm from the tube
    {
      id: 'desc-aorta',
      label: 'Aorta descendente',
      p: torsoToHeart(
        m.frame,
        v3(
          DESC_AORTA_X,
          heartToTorso(m.frame, v3(A.mvCenter.x, A.mvCenter.y - A.mvR, A.mvCenter.z)).y,
          DESC_AORTA_Z + m.columnShiftCm,
        ),
      ),
      radius: DESC_AORTA_R,
    },
    { id: 'pap-pm', label: 'Papilar posteromedial', p: papillaryLandmark(m, 1), radius: 0.7 },
    { id: 'ias', label: 'Septum interauricular', p: v3(A.iasX, -1.6, -2.2), radius: 1.0 },
    {
      id: 'svc',
      label: 'Vena cava superior',
      p: add(A.svcA, scale(sub(A.svcB, A.svcA), 0.4)),
      radius: A.svcR,
    },
    {
      id: 'ivc',
      label: 'Vena cava inferior',
      p: add(A.ivcA, scale(sub(A.ivcB, A.ivcA), 0.4)),
      radius: 0.9,
    },
    {
      id: 'hepatic-vein',
      label: 'Vena hepática',
      p: add(A.hvA, scale(sub(A.hvB, A.hvA), 0.5)),
      radius: 0.7,
    },
  ];
}

export interface AnchorsCached extends Anchors {
  avE1: Vec3;
  avE2: Vec3;
  /** unit direction (⊥ root axis) of the ascending aorta's curvature */
  avBend: Vec3;
  /** basis ⊥ the pulmonary trunk axis (pulmonary cusps) */
  pvE1: Vec3;
  pvE2: Vec3;
  /**
   * The posterior column in the heart frame (decision 273): the torso's vertical as a unit vector, and a point on the axis
   * of the descending aorta and of the vertebral body.
   */
  colU: Vec3;
  colAorta: Vec3;
  colSpine: Vec3;
  /**
   * The fibrous pericardium over an effusion, still while the heart beats and swings inside it (classify/pericardium.ts):
   * built last, from the final anchors and the end-diastolic heart; null without an effusion and while the anchors are
   * fitted.
   */
  parietal: ParietalSac | null;
}

type AnchoredHeart = HeartModel & { _anchors?: AnchorsCached };

/** Refit the calibrated profile from the case dimensions and its own adjoining structures. */
export function atrialReferenceHeart(m: HeartModel): HeartModel {
  const { _anchors, ...dimensions } = m as AnchoredHeart;
  const laShift = m.atrialVolumeReference ? 0 : (m.laDilationColumnShiftCm ?? 0);
  return {
    ...dimensions,
    columnShiftCm: m.columnShiftCm + laShift,
    laDilationColumnShiftCm: 0,
    atrialVolumeReference: true,
  };
}

const ANCHORS_CACHE = new Map<string, AnchorsCached>();
const ANCHORS_CACHE_MAX = 64;

export function heartAnchorsKey(m: HeartModel): string {
  const reg = m.referenceBeat?.regurgitation;
  return JSON.stringify([
    m.seed,
    m.anatomy,
    m.physiology,
    m.frame.origin,
    m.frame.ex,
    m.frame.ey,
    m.frame.ez,
    m.lv.lengthCm,
    m.lv.rMax,
    m.lv.shape.g0,
    m.lv.shape.zetaMax,
    m.lv.shape.n,
    m.lv.shape.ratio,
    m.lv.shape.zetaC,
    m.lv.shape.I,
    m.lv.shape.zetaTop,
    m.lv.ivsd,
    m.lv.lvpwd,
    m.lv.apexT,
    m.lv.wallVolumeMl,
    m.lv.liveWallVolumeMl,
    m.boundCenter,
    m.boundRadius,
    m.ivcCollapse,
    m.columnShiftCm,
    m.posturalColumnShiftCm ?? 0,
    m.laDilationColumnShiftCm ?? 0,
    m.raBodyScale ?? 1,
    m.iasBowBiasCm ?? 0,
    m.csRadiusCm ?? 0,
    m.descAortaAreaStrain,
    m.aorticOpening,
    m.aorticClosureOpening,
    Boolean(m.atrialVolumeReference),
    Boolean(m.calibratingChambers),
    m.regionalMeanFrac,
    Array.from(m.segAmp),
    m.referenceBeat?.rrS ?? 0,
    m.referenceBeat?.timings.ejectionEndS ?? 0,
    reg?.mrVolumeMl ?? 0,
    reg?.mrVtiCm ?? 0,
    reg?.trVolumeMl ?? 0,
    reg?.trVtiCm ?? 0,
    m.rvReferenceEjection?.strokeMl ?? 0,
    m.rvReferenceEjection?.state.contraction ?? 0,
    m.rvReferenceEjection?.state.lvVolumeMl ?? 0,
  ]);
}

export function anchorsCached(m: HeartModel): AnchorsCached {
  const heart = m as AnchoredHeart;
  let a = heart._anchors;
  if (!a) {
    const cacheKey = heartAnchorsKey(m);
    const cached = ANCHORS_CACHE.get(cacheKey);
    if (cached) {
      ANCHORS_CACHE.delete(cacheKey);
      ANCHORS_CACHE.set(cacheKey, cached);
      heart._anchors = cached;
      return cached;
    }
    const base = anchors(m);
    const ax = base.avAxis;
    const helper = Math.abs(ax.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0);
    const e1 = normalize(cross(helper, ax));
    const e2 = cross(ax, e1);
    // The sinus axis eases posteriorly into the tubular aorta (rootBend === 0 for t <= 1.33 cm,
    // so LVOT, annulus, cusps, and sinus belly remain unchanged while STJ and proximal ascending
    // aorta stay aligned with PLAX, A3C, and A5C across dilated and effusion cases).
    // Keep the registration and chamber-fitting reference straight, as in the original atlas.
    const deflection = m.atrialVolumeReference || m.calibratingChambers
      ? 0 : Math.min(0.62, Math.max(0, 2.13 - base.ascR));
    const mobility = rootMobility(m);
    // Register the commissures about the flow axis, independently of the
    // posterior bend. The valve, sinuses and velocity field use one frame.
    const cos = Math.cos(AV_CUSP_AZIMUTH_RAD), sin = Math.sin(AV_CUSP_AZIMUTH_RAD);
    const avBend = scale(e2, -deflection * mobility);
    const helperP = Math.abs(base.paDir.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0);
    const pvE1 = normalize(cross(helperP, base.paDir));
    const pvE2 = cross(base.paDir, pvE1);
    const cs = m.columnShiftCm;
    const colAorta = torsoToHeart(m.frame, v3(DESC_AORTA_X, 0, DESC_AORTA_Z + cs));
    const colSpine = torsoToHeart(m.frame, v3(0, 0, SPINE_Z + cs));
    const colU = normalize(
      sub(torsoToHeart(m.frame, v3(DESC_AORTA_X, 1, DESC_AORTA_Z + cs)), colAorta),
    );
    a = {
      ...base,
      avE1: add(scale(e1, cos), scale(e2, sin)),
      avE2: add(scale(e2, cos), scale(e1, -sin)),
      avBend,
      pvE1,
      pvE2,
      colU,
      colAorta,
      colSpine,
      parietal: null,
    };
    heart._anchors = a;
    fitOccupiedAtrium(m, a, extremeState(m, true));
    placePulmonaryRoot(m, a);
    // Bound root descent and both directions of the tamponade swing independently.
    const extremePoses = [false, true].flatMap((systole) =>
      [0, 0.25, 0.75].map((phase) =>
        computeChamberPose(m, { ...extremeState(m, systole), phase }),
      ),
    );
    placeVascularNeighbours(m, a, extremePoses);
    if (m.anatomy.pericardium.effusionCm > 0) {
      const leaveSac = new Set<number>([
        Structure.AscendingAorta,
        Structure.AorticArch,
        Structure.BrachiocephalicArtery,
        Structure.LeftCommonCarotid,
        Structure.LeftSubclavian,
        Structure.PulmonaryArtery,
        Structure.PulmonaryVein,
        Structure.Svc,
        Structure.Ivc,
        Structure.HepaticVein,
        Structure.DescendingAorta,
      ]);
      const sacTmp = makeSample();
      const epicardiumAt = (hp: ChamberPose, x0: number, y: number, z: number): number => {
        classifyCtx.rawEpi = NaN;
        const hit = classifyChambers(m, hp, x0, y, z, sacTmp);
        if (!Number.isNaN(classifyCtx.rawEpi)) return classifyCtx.rawEpi;
        if (hit && !leaveSac.has(sacTmp.structure)) return -0.5;
        return Infinity;
      };
      a.parietal = buildParietalSac(m, a, extremePoses[0]!, extremePoses, epicardiumAt);
    }
    if (ANCHORS_CACHE.size >= ANCHORS_CACHE_MAX) {
      const oldest = ANCHORS_CACHE.keys().next().value;
      if (oldest !== undefined) ANCHORS_CACHE.delete(oldest);
    }
    ANCHORS_CACHE.set(cacheKey, a);
  }
  return a;
}

/** A frame of the beat without tables: end-diastole or end-systole of the case (for placing anchors against the walls). */
export function extremeState(m: HeartModel, systole: boolean): CycleState {
  const { edvMl, esvMl } = m.physiology;
  const k = systole ? 1 : 0;
  return {
    phase: 0,
    timeInBeatS: 0,
    rrS: 1,
    lvVolumeMl: systole ? esvMl : edvMl,
    contraction: k,
    mvOpen: 0,
    avOpen: 0,
    tvOpen: 0,
    pvOpen: 0,
    longitudinal: k,
    rvLongitudinal: k,
    atrialContraction: 0,
    atrialHold: 0,
    mitralFlowMlps: 0,
    aorticFlowMlps: 0,
    edvMl,
    esvMl,
    aorticPressure: k,
  };
}

/**
 * The pulmonary root stands beside the aortic root (decision 112). The valve is placed from torso coordinates (decision
 * 62: ~1.0 cm left, 1.5 cm cranial and 1.5 cm anterior of the aortic valve), which put its centre 2.3 cm from the aortic
 * one in every case, closer than the two roots allow: the aortic sinus and, over a dilated or thickened ventricle, the
 * anterior LV wall filled a quarter to two fifths of the pulmonary root and up to half of the ring where the cusps hinge.
 * Keeping its bearing around the aortic root, the root (valve, root, trunk and branches) moves out from the aortic axis
 * by the least distance that leaves its lumen, from the valve plane to the sinotubular junction, clear of every other
 * structure at end-diastole and at end-systole (the aortic root descends with the base more than the pulmonary root).
 */
function placePulmonaryRoot(m: HeartModel, A: AnchorsCached): void {
  const poses = [
    computeChamberPose(m, extremeState(m, false)),
    computeChamberPose(m, extremeState(m, true)),
  ];
  const rel = sub(A.rvotB, A.avCenter);
  const u = normalize(sub(rel, scale(A.avAxis, dot(rel, A.avAxis))));
  const base = {
    rvotB: A.rvotB,
    paStj: A.paStj,
    paEnd: A.paEnd,
    rpaEnd: A.rpaEnd,
    lpaEnd: A.lpaEnd,
  };
  const smp = makeSample();
  const e1 = A.pvE1,
    e2 = A.pvE2,
    d = A.paDir;
  const moveTo = (off: number): void => {
    const o = scale(u, off);
    A.rvotB = add(base.rvotB, o);
    A.paStj = add(base.paStj, o);
    A.paEnd = add(base.paEnd, o);
    A.rpaEnd = add(base.rpaEnd, o);
    A.lpaEnd = add(base.lpaEnd, o);
  };
  const inLumen = (s: Structure): boolean =>
    s === Structure.PulmonaryArtery ||
    s === Structure.PulmonaryValve ||
    s === Structure.Rvot ||
    s === Structure.RvCavity;
  const conflicts = (off: number): number => {
    moveTo(off);
    let bad = 0;
    for (const hp of poses) {
      const cx = A.rvotB.x,
        cy = A.rvotB.y,
        cz = A.rvotB.z + hp.pvZ;
      for (let i = 0; i <= 10; i++) {
        const t = (1.9 * i) / 10;
        const r = A.paRootR + ((A.paR - A.paRootR) * t) / 1.9 - 0.05;
        for (let k = 0; k < 24; k++) {
          const ang = (k / 24) * 2 * Math.PI;
          const c = Math.cos(ang) * r,
            sn = Math.sin(ang) * r;
          const x = cx + d.x * t + e1.x * c + e2.x * sn,
            y = cy + d.y * t + e1.y * c + e2.y * sn,
            z = cz + d.z * t + e1.z * c + e2.z * sn;
          if (!classifyChambers(m, hp, x + hp.swingX, y, z, smp) || !inLumen(smp.structure)) bad++;
        }
      }
    }
    return bad;
  };
  if (conflicts(0) === 0) {
    moveTo(0);
    return;
  }
  // coarse steps outward, then halve the last interval
  let lo = 0,
    hi = -1;
  for (let off = 0.25; off <= 2.5 + 1e-9; off += 0.25) {
    if (conflicts(off) === 0) {
      hi = off;
      break;
    }
    lo = off;
  }
  if (hi < 0) {
    moveTo(2.5);
    return;
  }
  for (let it = 0; it < 5; it++) {
    const mid = (lo + hi) / 2;
    if (conflicts(mid) === 0) hi = mid;
    else lo = mid;
  }
  moveTo(hi + 0.05);
}

/** Anchor points of the model (heart frame at ED) for measurement and debugging tools. */
export function heartAnchors(m: HeartModel): Readonly<AnchorsCached> {
  return anchorsCached(m);
}
export type HeartAnchors = Readonly<AnchorsCached>;

/** Aortic root axis (heart frame, unit) — the reference axis for the AV short-axis view. */
export function heartRootAxis(m: HeartModel): Vec3 {
  return anchorsCached(m).avAxis;
}
