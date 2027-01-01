import { fastAtan2 } from '@/core/noise';
import { basalDisplacement } from './basalMotion';
import { branchPapillaryHeads, buildChordae, PAP_AXIS_COUNT, PAP_AXIS_STRIDE } from './chordae';
import { radiusPreservingSeptalVolume } from './septalVolume';
import { buildAorticExtension, type AorticExtension } from './aorticExtension';
import { cycleStateAt, type CycleState } from '@/simulator/cardiac-cycle/cycleModel';
import { RV_COLLAPSE_INSPIRATORY_REDUCTION } from '@/simulator/cardiac-cycle/respiration';
import { Structure } from './tissue';
import { smin } from './sdf';
import { fitOpenRotation, openProfile } from './openLeafletFit';
import {
  allocLvProfileTable,
  axialWallFactor,
  buildLvProfile,
  lvCavityRadius,
  lvCavitySdf,
  lvNeckGain,
  lvRadialOffsetFactor,
  solveThickening,
  type LvProfileTable,
} from './lvShape';
import {
  AORTIC_ROOT_WALL_CM,
  aorticBendCm,
  buildAorticValve,
  hocmAorticNotch,
  rootRadiusAt,
  type AorticValve,
  type RootProfile,
} from './aorticValve';
import { ROOT_TUBE_END_T, rootBend } from './classify/root';
import {
  arLeafletFlutter,
  buildMitralValve,
  fitOpenLeaflets,
  rheumaticDomingFactor,
  mitralInflowSdf,
  mitralProlapseLoad,
  MV_SYSTOLIC_SHORTENING,
  papillaryTether,
  type MitralValve,
} from './mitralValve';
import { MITRAL_CENTRE_X, ROOT_EXCURSION, PV_ROOT_EXCURSION } from './heartFrame';
import {
  TWO_PI,
  buildCuspChains,
  buildProfile,
  skirtOffset,
  skirtOffsetAt,
  skirtBumpAt,
  TV_BUMP_N,
  TV_BUMP_PHI0,
  TV_BUMP_STEP_RAD,
  SKIRT_THICK_FLOOR_CM,
  type SkirtDesc,
  TV_SYSTOLIC_SHORTENING,
  tvShortening,
} from './valveSkirt';
import { apicalThickeningCm, meanWallThicknessCm, septalCrestFactor, septalShiftAt, septalShoulder, wallThicknessAt } from './lvWall';
import { lvRegionalMotion, regionalCavityOffset } from './lvGeometry';
import { rvFloorZ, rvInflowSdf, rvRadialState, rvRadii } from './rv';
import { anchorsCached, PAPILLARY_AXES, type AnchorsCached } from './anchors';
import type { HeartModel } from './heartModel';

/** Scratch for the RV radii queried by the pose solver (single-threaded). */
const rvRad = new Float64Array(4);

export { TV_SYSTOLIC_SHORTENING };
export const HEART_SWING_CM = 0.45;
/**
 * Shape of the tricuspid annulus (decision 138). It is a saddle whose high, most atrial points lie at the anteroseptal
 * commissure and the posterolateral region and whose low points are anterolateral and posteroseptal, about 5 mm from
 * high to low (`fukuda-ta-2006`, `malinowski-ta-2019`, `muraru-ta-2022` in docs/REFERENCES.md).
 * Until decision 138 the model's saddle was 1.5 mm high with its high points anterior and posterior. Azimuths are around
 * the annulus centre in the heart frame: 0 septal (+x), π/2 anterior (+y).
 */
export const TV_SADDLE_CM = 0.5;
export const TV_SADDLE_PHI = Math.PI / 4;
/**
 * Tilt of the tricuspid annulus (decision 148): its anterior rim lies TV_ANTERIOR_TILT_CM more atrial than the centre
 * and its posterior rim, on the diaphragmatic surface, as much more apical, so the anterior half reaches toward the
 * level of the aortic root, where the anteroseptal commissure meets the membranous septum. The septal and lateral
 * points keep their height, and with them the apical offset of the septal hinge in the four-chamber view.
 */
export const TV_ANTERIOR_TILT_CM = 0.6;

/**
 * The septal and anteroseptal annulus lies on the septum (decision 224). The septal leaflet hinges on the right face of
 * the septum and, at the anteroseptal commissure, crosses the membranous septum beneath the aortic root; the model's
 * annulus was a circle, which left the ring 0.4-1.9 cm off the septum from 10° to 40° of its azimuth (the membranous
 * septum lies at ~15°, the four-chamber plane at 0°), filled with right ventricular wall and later with atrium. Each
 * pose extends the ring there to TV_BUMP_CLEAR_CM off the right ventricle's septal boundary (its inner radius), up to
 * TV_BUMP_MAX_CM, full from 10° to 40° and half at 50°; the free wall does not move. Since decision 226 the septal hinge
 * of the four-chamber view (0°) and the posteroseptal annulus down to −20° (half) reach the septum too: the neck of the
 * ventricle, narrowed into the mitral annulus, moved the septum 0.18 cm away from them at their level, and they already
 * stood 0.28 cm of ventricle off it; the septal border of the annulus now runs along the septum.
 */
export const TV_BUMP_CLEAR_CM = 0.1;
export const TV_BUMP_MAX_CM = 1.8;
// −30° … 80°
const TV_BUMP_WINDOW = [0, 0.5, 1, 1, 1, 1, 1, 1, 0.5, 0, 0, 0];

/**
 * Closed tricuspid leaflets: depth of the central coaptation below the hinges (cm) and the profile's vertex fractions.
 * PR 173 moved the inner vertices toward the coaptation and up (reach 0.36/0.71 → 0.38/0.74, depth 0.30/0.62 →
 * 0.27/0.59): up to 0.6 mm, on 1,658 samples of the canonical planes (decision 338). Neither profile has a reference.
 */
const TV_TENTING_CM = 0.3;
const TV_CLOSED_REACH = [0.38, 0.74, 1];
const TV_CLOSED_DEPTH = [0.27, 0.59, 1];

/** Per-frame deformation parameters derived from the cycle state (computed once per frame). */
export interface HeartPose extends ChamberPose {
  aorta: AorticExtension;
}

/** Mechanics and valves before the neighbouring vessels are placed. */
export interface ChamberPose {
  state: CycleState;
  basal?: ReturnType<typeof basalDisplacement>;
  zAnn: number; // annulus displacement toward apex (cm)
  /** Maximal cavity radius now (lateral) and the polar table of the cavity surface (lvShape.ts). */
  rMax: number;
  prof: LvProfileTable;
  /** Systolic wall-thickening factor from wall-volume conservation (1 at end diastole). */
  thickK: number;
  lengthNow: number;
  radialScale: number; // rMax / rMax at ED
  longScale: number; // lengthNow / length at ED
  /** Papillary muscles as round cones [ax,ay,az,bx,by,bz,ra,rb] (AL and PM columns, then their secondary heads), current frame. */
  paps: Float64Array;
  /** RV anterior papillary muscle (round cone, 8 floats), current frame. */
  rvPap: Float64Array;
  /** Resting band attachment radii, then the ED papillary root and tip in heart space. */
  rvRest: Float64Array;
  mvAngleAnt: number; // anterior leaflet angle (rad) in y–z plane from +z toward −y
  mvAnglePost: number;
  tvAngleAnt: number;
  tvAnglePost: number;
  rvScale: number;
  rvRadialTvZ?: number; // navigator-only damping of RV radial contraction
  tvZ: number; // tricuspid annulus displacement (TAPSE)
  pvZ: number; // outflow tract and pulmonary root displacement along the heart axis (decision 111)
  ivcCollapse: number; // inferior vena cava respiratory collapse this frame (fraction of its diameter; follows free breathing, decision 113)
  ivcWallCollapse: number; // effective IVC lumen diameter collapse combining respiratory collapse + physiological cardiac venous x/y pulsatility
  /** Scene-time caval and hepatic anchors, absent during breath holds. */
  respiratoryAnchors?: AnchorsCached;
  laBooster: number; // atrial contraction radial scale (1 = none)
  effusion: number;
  /** Tamponade signs this frame: RV free-wall inward collapse (0..1), RA collapse (0..1) and heart swing (cm, x). */
  rvCollapse: number;
  raCollapse: number;
  swingX: number;
  /** Interventricular septal flattening amplitude (cm) toward the LV. */
  septalShiftCm: number;
  /** Precomputed per-frame valve geometry (avoids trig per sample). */
  valves: ValveGeometry;
}

export interface ValveGeometry {
  /** Mitral apparatus: D-shaped annulus on the aortomitral curtain, a fan of fibres per leaflet (decision 76). */
  mitral: MitralValve;
  /**
   * Tricuspid leaflets as revolution "skirts" hanging from the annulus ring: a 2D profile (ρ, z) polyline per leaflet
   * zone blended by azimuth around the ring, so long-axis views cut hinged leaflets and short-axis views the orifice.
   */
  tv: SkirtDesc;
  /** Aortic cusps as pockets on the sinus wall (decision 79), and the root profile they hang from. */
  aortic: AorticValve;
  root: RootProfile;
  cuspCount: number;
  /** Chord segments and their enclosing AABB, in heart-local centimetres. */
  chordae: Float64Array;
  chordaeBounds: number[];
  /** Fractional echo pressure increase in the mitral fans only. */
  mitralChordBoost: number;
  /** Pulmonary cusps: three 2-segment chains on the trunk axis (same layout as the aortic ones). */
  pvSegs: Float64Array;
  pvWidths: Float64Array;
  pvHalf: number;
  pvSegLen: number;
  pvThickness: number;
  /** Tricuspid annulus ring (torus, axis z): [cx,cy,cz,R]. */
  tvRing: [number, number, number, number];
}

/**
 * Late-diastolic / early-systolic RA inversion window (tamponade, Gillam et al. / ASE 2013):
 * peaks right at QRS (`phase = 0.02`) and sustains concave RA inversion through early ventricular
 * systole (~1/3 of the cardiac cycle) while receding to < 1% well before end-systolic RA planimetry.
 * Keeps the legacy symmetric `sigma = 0.06` pulse under `atrialVolumeReference` for Rodero CT invariance.
 */
function raCollapseWindow(state: CycleState, reference: boolean): number {
  const p = state.phase;
  if (reference) {
    const d = Math.min(Math.abs(p - 0.02), Math.abs(p - 1.02));
    return Math.exp(-(d * d) / (2 * 0.06 * 0.06));
  }
  let signed = p - 0.02;
  if (signed > 0.5) signed -= 1;
  else if (signed < -0.5) signed += 1;
  const sigma = signed >= 0 ? 0.135 : 0.065;
  return Math.exp(-(signed * signed) / (2 * sigma * sigma));
}

/**
 * Signed distance (cm, negative inside) of the cavity the open mitral leaflets are kept inside (fitOpenLeaflets): the
 * ventricle and its inflow column. The open leaflets swing apically into the ventricle, so the annular plane that clips
 * the profile is not a wall here; the septum is where the classifier puts it, flattened toward the LV by a
 * pressure-loaded RV. The papillary muscles were walls too, 3.5 mm thick (decision 225): a muscle tip just inward of a
 * fibre's wall-limited position split its clear rotations in two and the free edge hopped between them, up to 2.3 cm per
 * 1/256 of the cycle (openLeafletFit.ts), and the leaflets still entered the muscles in four cases, up to 3.5 mm. Kept
 * off the wall alone, no leaflet reaches a muscle in ten cases; the free edges of the pulmonary hypertension case and of
 * the elongated anterior leaflet of the HOCM case touch the tip of the posteromedial muscle, where their chordae insert,
 * 0.3 and 1.8 mm deep.
 */
export function lvInflowCavitySdf(
  m: HeartModel,
  hp: Pick<ChamberPose, 'prof' | 'zAnn' | 'lengthNow' | 'septalShiftCm'>,
  mv: MitralValve,
  x: number,
  y: number,
  z: number,
): number {
  const xs =
    x -
    septalShiftAt(
      hp.septalShiftCm,
      Math.atan2(y, x),
      Math.min(1, Math.max(0, (z - hp.zAnn) / Math.max(hp.lengthNow, 1))),
    );
  return smin(lvCavitySdf(hp.prof, m.lv.shape.ratio, xs, y, z), mitralInflowSdf(x, y, z, mv), 0.3);
}

/**
 * Physiological cardiac venous pulsatility of the inferior vena cava (`x` systolic descent + `y` early-diastolic
 * descent synchronized with right atrial emptying, returning to full end-diastolic caliber at `phase = 0`).
 * Scaled by caval compliance (`collapsePct / 50`) so a compliant normal IVC pulses visibly (~11%) even during
 * breath-hold while a plethoric high-RAP IVC (PH/tamponade) stays stiff (~2%). Strictly 0 at `phase = 0` and
 * on reference hearts so end-diastolic IVC calipers and Rodero CT stay invariant.
 */
export function ivcCardiacPulse(phase: number, collapsePct: number): number {
  if (!(collapsePct > 0)) return 0;
  const p = ((phase % 1) + 1) % 1;
  if (p <= 0.04 || p >= 0.88) return 0;
  const compliance = Math.min(1.15, collapsePct / 50);
  const ux = Math.max(0, Math.min(1, (p - 0.06) / 0.38));
  const xDip = ux > 0 && ux < 1 ? Math.sin(Math.PI * ux) ** 2 : 0;
  const uy = Math.max(0, Math.min(1, (p - 0.46) / 0.40));
  const yDip = uy > 0 && uy < 1 ? Math.sin(Math.PI * uy) ** 2 : 0;
  return compliance * (0.115 * xDip + 0.085 * yDip);
}

export function computeHeartPose(m: HeartModel, state: CycleState, beatIndex = 0): HeartPose {
  const pose = computeChamberPose(m, state, beatIndex);
  return { ...pose, aorta: buildAorticExtension(m, pose) };
}

export function heartSwingX(m: HeartModel, phase: number): number {
  return m.anatomy.pericardium.tamponade * HEART_SWING_CM * Math.sin(TWO_PI * phase);
}

/** Cavity radius (cm) of the volume over the length, every wall normal: V = π·ratio·R0²·L·∫g² over the bullet profile. */
function lvVolumeRadius(m: HeartModel, volumeMl: number, lengthNow: number): number {
  const sh = m.lv.shape;
  return Math.sqrt(Math.max(volumeMl, 5) / (Math.PI * sh.ratio * Math.max(lengthNow, 1) * sh.I));
}

/**
 * Radius (cm) of the walls that move normally when the cavity of every wall normal would have radius `r0`: regional
 * wall-motion abnormalities hold their walls toward the end-diastolic radius, and the remaining segments contract more
 * (compensatory hyperkinesia) so that the cavity volume still follows the tables, R²·(1 − F) + F·R_ED² = R0², F the
 * area-weighted share of the excursion withheld (regionalMeanFraction). `r0` itself when there is none.
 */
function compensatedLvRadius(m: HeartModel, r0: number): number {
  const F = Math.min(0.6, m.regionalMeanFrac);
  const rEd = m.lv.rMax;
  return r0 < rEd && F > 0
    ? Math.max(0.5, Math.sqrt(Math.max(0.25, (r0 * r0 - F * rEd * rEd) / (1 - F))))
    : r0;
}

/**
 * Dynamic RV pressure-overload septal flattening (D-sign): residual diastolic flattening
 * intensifies during systole as RV pressure peaks (`contraction` 0 -> 1), while LV cavity volume
 * stays conserved via `radiusPreservingSeptalVolume`. Automatically synced to GPU via `SEPTAL_SHIFT`.
 */
export function dynamicSeptalShiftCm(septalFlattening: number, contraction: number): number {
  if (!(septalFlattening > 0)) return 0;
  return septalFlattening * 0.90 * (0.72 + 0.52 * Math.max(0, Math.min(1, contraction)));
}

// Shared by the pose solver and the material derivative. Avoid constructing
// valves, chordae or great vessels for the two neighbouring tissue samples.
export function ventricularShell(
  m: HeartModel, state: Pick<CycleState, 'longitudinal' | 'lvVolumeMl' | 'contraction'>,
  domain?: LvProfileTable,
) {
  const { lv } = m;
  const sh = lv.shape;
  const long = state.longitudinal;
  const zAnn = m.physiology.mapseCm * long;
  const septalShiftCm = dynamicSeptalShiftCm(m.anatomy.rv.septalFlattening, state.contraction);
  const annulusRadius =
    (m.anatomy.mitral.annulusDiameterCm / 2) * (1 - MV_SYSTOLIC_SHORTENING * state.contraction);
  const tBase = meanWallThicknessCm(lv.ivsd, lv.lvpwd);
  const tMean = (zeta: number): number => tBase * axialWallFactor(zeta, lv.apexT / tBase);
  // The traced cavity includes blood among trabeculae. Compaction adds
  // apparent wall volume on top of the incompressible compact myocardium.
  const live = !m.atrialVolumeReference && !m.calibratingChambers;
  const wallMl = live ? lv.liveWallVolumeMl : lv.wallVolumeMl;
  const shellMl = wallMl * (1 + 0.12 * state.contraction);
  let prof = allocLvProfileTable();
  let previousOffsetCm: number | undefined;
  function solveAtLength(length: number) {
    const r0 = compensatedLvRadius(m, lvVolumeRadius(m, state.lvVolumeMl, length));
    const radius = radiusPreservingSeptalVolume(
      sh, r0, length, annulusRadius, MITRAL_CENTRE_X, septalShiftCm, previousOffsetCm,
    );
    previousOffsetCm = radius - r0;
    buildLvProfile(sh, radius, length, zAnn, prof, lvNeckGain(sh, radius, annulusRadius), MITRAL_CENTRE_X);
    return solveThickening(prof, sh.ratio, tMean, shellMl, live ? prof : domain, live);
  }
  // Tether the epicardial pole. The cap grows toward the annulus, so
  // re-solve both the radius and the shell on the shorter cavity. The
  // CT registration and chamber calibration retain their original axis.
  let lengthNow = lv.lengthCm - zAnn;
  let thickK = solveAtLength(lengthNow);
  const inflow = prof;
  // Two fixed-point corrections keep the polar residual below 0.2 mm in the case library.
  for (let i = 0; live && i < 2 && thickK > 1 && state.contraction > 0; i++) {
    if (i === 0) prof = allocLvProfileTable();
    const apexInwardCm = Math.max(0, apicalThickeningCm(m, thickK));
    lengthNow = lv.lengthCm - apexInwardCm - zAnn;
    thickK = solveAtLength(lengthNow);
  }
  prof.capInwardCm = live ? Math.max(0, lv.lengthCm - (zAnn + lengthNow)) : 0;
  const rMax = prof.rMax;
  const radialScale = rMax / lv.rMax;
  const longScale = lengthNow / lv.lengthCm;
  return { zAnn, lengthNow, rMax, prof, inflow, thickK, radialScale, longScale, septalShiftCm };
}

// Conserve the basal anteroseptal–inferolateral diameter as well as
// volume. Measure the stretch of each half of the resting 2 cm ring
// before and after the cap solve, including the neck and septal motion.
// This is geometry only: no rendered image or case-specific gain.
function registerBasalRing(
  m: HeartModel, ref: LvProfileTable, now: LvProfileTable, shift: number, swing: number, mv: MitralValve,
) {
  const level = 2 / m.lv.lengthCm, z = ref.zAnn + level * ref.length;
  const edge = (side: number) => {
    const dx = -0.5 * side, dy = Math.sqrt(3) / 2 * side;
    const distance = (tab: LvProfileTable, x: number, y: number) => {
      const az = fastAtan2(y, x);
      const motion = m.regionalMeanFrac > 0 ? lvRegionalMotion(m.segAmp, az, level) : 1;
      const offset = septalShiftAt(shift, az, level);
      const xs = x - offset - septalShoulder(offset, az);
      return lvCavitySdf(tab, m.lv.shape.ratio, xs, y, tab.zAnn + level * tab.length) -
        regionalCavityOffset(m.lv, tab.rMax, az, level, motion);
    };
    let r = ref.rMax;
    for (let i = 0; i < 6; i++) {
      const x = r * dx - swing, y = r * dy;
      r -= smin(distance(ref, x, y), mitralInflowSdf(x, y, z, mv), 0.3);
    }
    const x = r * dx - swing, y = r * dy;
    const v = (Math.sqrt(3) * y - x) / (2 * Math.hypot(x, y));
    return { v, gain: (distance(ref, x, y) - distance(now, x, y)) / (2 * v * v - 1) };
  };
  // Even with pendular motion the caliper remains in the same plane.
  const a = edge(1), b = edge(-1);
  const slope = (a.gain - b.gain) / (a.v - b.v);
  now.basalSeptalCm = a.gain + slope * (1 - a.v);
  now.basalLateralCm = b.gain - slope * (1 + b.v);
}

export function computeChamberPose(m: HeartModel, state: CycleState, beatIndex = 0): ChamberPose {
  if (m.atrialVolumeReference && m.registrationBeat && state.registration)
    state = cycleStateAt(m.registrationBeat, state.phase);
  if ((m.atrialVolumeReference || m.calibratingChambers) && state.registration)
    state = { ...state, ...state.registration, material: undefined };
  const { lv } = m;
  const sh = lv.shape;
  const tamp = m.anatomy.pericardium.tamponade;
  const { zAnn, lengthNow, rMax, prof, inflow, thickK, radialScale, longScale, septalShiftCm } =
    ventricularShell(m, state);
  const open = state.mvOpen;
  const maxOpen = (m.anatomy.mitral.maxOpeningDeg * Math.PI) / 180;
  const sam = m.anatomy.mitral.samSeverity;
  const openScale = maxOpen / 1.22;
  // Mitral leaflets as 3-segment chains. Closed: bodies bow toward the LA, tips point apically to the
  // coaptation. Open: the anterior leaflet whips toward the septum, the posterior toward the wall.
  const samShift = sam * 0.9 * state.contraction; // SAM: anterior leaflet drifts outward (toward the LVOT/septum) in systole
  // angles from +z (apical) toward inward (−ρ); positive = pointing to the orifice centre
  const antClosed = [1.2 - samShift, 1.1 - samShift, 0.8 - samShift];
  const antOpen = [-0.61 * openScale, -0.7 * openScale, -0.79 * openScale];
  const prol = m.anatomy.mitral.prolapse * mitralProlapseLoad(state.ejectionProgress);
  // prolapse: the closed leaflet body billows beyond the annular plane into the LA (angles beyond π/2 point basally)
  const postClosed = [1.05 + 1.1 * prol, 0.85 + 1.5 * prol, 0.6 + 1.7 * prol];
  const postOpen = [-0.61 * openScale, -0.79 * openScale, -0.96 * openScale];
  const mvAngleAnt = antClosed[1]! + (antOpen[1]! - antClosed[1]!) * open;
  const mvAnglePost = postClosed[1]! + (postOpen[1]! - postClosed[1]!) * open;
  const tvAngleAnt = -1.0 + (0.6 + 1.0) * state.tvOpen;
  const tvAnglePost = 0.8 + (-0.7 - 0.8) * state.tvOpen;
  const A = anchorsCached(m);
  const cusps = m.anatomy.aorticValve.bicuspid ? 2 : 3;
  const tvZ = m.physiology.tapseCm * state.rvLongitudinal;
  const pvZ = PV_ROOT_EXCURSION * zAnn;
  // This single pose parameter drives the CPU and WebGL RV radii.
  // Held inspiration uses the patient state, free breathing the beat clock.
  const heldInspiration = state.ivcCollapse === undefined && m.ivcCollapse > 0;
  const rvCollapse = tamp * (state.rvRelaxationWindow ?? 0) *
    (heldInspiration ? 1 - RV_COLLAPSE_INSPIRATORY_REDUCTION : 1);
  // Mitral opening and chordal reach are calibrated against the basal
  // envelope before the apical cap thickens. Keep that mechanical limit
  // independent of the extra cavity shortening and wider volume radius.
  const papTip = (paz: number): [number, number, number] => {
    const zt = zAnn + A.papZetaTip * inflow.length;
    const rt = lvCavityRadius(sh, inflow, paz, zt) * A.papTipFrac;
    return [rt * Math.cos(paz), rt * Math.sin(paz), zt];
  };
  // Tether length uses the same reference axis as the fitted valve.
  const tetherTipPM = papTip(PAPILLARY_AXES[1].referenceAz);
  // papillary muscles: mural muscular columns rooted inside the actual local LV wall (including
  // regional cavity offset so akinetic walls never detach their papillary muscle in systole) with
  // physiological systolic thickening; keep reference baking invariant under atrialVolumeReference.
  const paps = new Float64Array(PAP_AXIS_COUNT * PAP_AXIS_STRIDE);
  const papAz = [A.papAzAL, A.papAzPM];
  // A flattened septum and a dominant RV leave a smaller LV bed for
  // both columns. Scale the core and its daughter heads together so
  // their chordal origins stay embedded when the ventricle fills.
  const crowding = Math.min(0.25, m.anatomy.rv.septalFlattening *
    Math.max(0, m.anatomy.rv.basalDiameterCm / m.anatomy.lv.eddCm - 1));
  for (let i = 0; i < 2; i++) {
    const paz = papAz[i]!;
    const axis = m.atrialVolumeReference || m.calibratingChambers ? undefined : PAPILLARY_AXES[i];
    const pm = i === 1 && axis !== undefined;
    const baseLevel = axis?.rootLevel ?? A.papZetaBase;
    const zb = zAnn + baseLevel * lengthNow;
    if (m.atrialVolumeReference) {
      const rb = lvCavityRadius(sh, prof, paz, zb) + 0.25;
      const tip = i === 0 ? papTip(A.papAzAL) : tetherTipPM;
      const grow = 0.9 + 0.3 * state.contraction;
      paps.set(
        [
          rb * Math.cos(paz),
          rb * Math.sin(paz),
          zb,
          tip[0],
          tip[1],
          tip[2],
          A.papR * grow,
          A.papR * 0.65 * grow,
        ],
        i * 8,
      );
    } else {
      // The smaller posteromedial head rises more obliquely, close to the
      // inferior wall. Keep the chordal origins on the actual heads. The
      // tethering reference above is independent of this muscle geometry.
      const tipAz = paz + (axis?.tipTurn ?? 0);
      const tipLevel = axis?.tipLevel ?? A.papZetaTip;
      const motionB = m.regionalMeanFrac > 0 ? lvRegionalMotion(m.segAmp, paz, baseLevel) : 1;
      const motionT = m.regionalMeanFrac > 0 ? lvRegionalMotion(m.segAmp, tipAz, tipLevel) : 1;
      const longScale = pm && m.regionalMeanFrac > 0 ? Math.max(0, Math.min(1, motionB)) : 1;
      const zbPap = baseLevel * m.lv.lengthCm + longScale * (zb - baseLevel * m.lv.lengthCm);
      const tipZ =
        tipLevel * m.lv.lengthCm +
        longScale * (zAnn + tipLevel * inflow.length - tipLevel * m.lv.lengthCm);
      const regB = regionalCavityOffset(lv, rMax, paz, baseLevel, motionB);
      const regT = regionalCavityOffset(lv, inflow.rMax, tipAz, tipLevel, motionT);
      const rb = lvCavityRadius(sh, prof, paz, zbPap) + regB + 0.25;
      // As the inferior wall thickens, its broad papillary base thickens
      // with it. Keep the oblique PM tip just clear of the compact wall
      // at full contraction so the two heads remain distinct. Akinetic
      // segments retain their diastolic profile.
      const active = state.contraction * Math.max(0, motionB);
      const tipFrac = (axis?.tipRadiusFrac ?? 0.56) + (pm ? 0.16 * active : 0);
      const rt = (lvCavityRadius(sh, inflow, tipAz, tipZ) + regT) * tipFrac;
      // Active shortening recovers part of the diastolic taper.
      const grow = m.calibratingChambers ? 0.78 + 0.10 * active
        : (0.78 + (0.14 - 0.10 * septalShiftCm) * active) * (1 - crowding * (1 - 0.6 * active));
      paps.set(
        [
          rb * Math.cos(paz),
          rb * Math.sin(paz),
          zbPap,
          rt * Math.cos(tipAz),
          rt * Math.sin(tipAz),
          tipZ,
          A.papR * (pm ? 0.83 * grow + 0.04 * active : grow),
          A.papR * (pm ? 0.56 : 0.67) * grow,
        ],
        i * 8,
      );
    }
  }
  if (!m.atrialVolumeReference && !m.calibratingChambers) branchPapillaryHeads(paps, state.mvOpen, septalShiftCm);
  // the curtain (anterior annulus) is fibrous continuity with the aortic root, which descends a little less than the
  // ventricular base: the anterior hinge follows it so the anterior leaflet stays attached to the root through the cycle.
  // Each papillary muscle whose tip lies beyond the reach of its chordae pulls the coaptation apically, measured to the
  // anterior (fibrous) annulus, as the tethering distance of functional mitral regurgitation is (decision 225).
  const toAv = Math.hypot(A.avCenter.x - A.mvCenter.x, A.avCenter.y - A.mvCenter.y);
  const antAnnX = A.mvCenter.x + (A.mvR * (A.avCenter.x - A.mvCenter.x)) / toAv,
    antAnnY = A.mvCenter.y + (A.mvR * (A.avCenter.y - A.mvCenter.y)) / toAv,
    antAnnZ = ROOT_EXCURSION * zAnn;
  const tetherTipAL = papTip(PAPILLARY_AXES[0].referenceAz);
  const arBase = m.atrialVolumeReference
    ? 0
    : Math.min(1, Math.max(0, ((m.aorticClosureOpening ?? 0) - 0.15) / 0.2));
  const arImpingement = arBase + arLeafletFlutter(arBase, open, state.phase, state.rrS, beatIndex);
  const ringContraction = state.material?.ringContraction ?? state.contraction;
  const mr = m.referenceBeat?.regurgitation;
  const mitral = buildMitralValve(
    A.mvCenter.x,
    A.mvCenter.y,
    zAnn,
    A.mvR,
    A.avCenter.x - A.mvCenter.x,
    A.avCenter.y - A.mvCenter.y,
    m.anatomy.mitral,
    open,
    ringContraction,
    -(1 - ROOT_EXCURSION) * zAnn,
    papillaryTether(tetherTipAL[0], tetherTipAL[1], tetherTipAL[2], antAnnX, antAnnY, antAnnZ, m.anatomy.mitral),
    papillaryTether(tetherTipPM[0], tetherTipPM[1], tetherTipPM[2], antAnnX, antAnnY, antAnnZ, m.anatomy.mitral),
    state.ejectionProgress,
    state.mrEffectiveAreaCm2,
    Boolean(m.atrialVolumeReference),
    arImpingement,
    Boolean(m.calibratingChambers),
    mr && mr.mrVtiCm > 0 ? mr.mrVolumeMl / mr.mrVtiCm : 0,
  );
  {
    // inflow below the annulus: from the outline where it lies farthest outside the cavity profile, straight to just
    // inside the profile at its widest level
    const hMax = sh.zetaMax * inflow.length;
    let worst = 0,
      worstAz = -Math.PI / 2;
    for (let i = 0; i <= 36; i++) {
      const az = -Math.PI + (i / 36) * Math.PI;
      const c = Math.cos(az),
        sn = Math.sin(az);
      // exit radius of the ray from the long axis through the annular outline
      const ox = -mitral.cx,
        oy = -mitral.cy;
      const b = ox * c + oy * sn;
      const r = -b + Math.sqrt(Math.max(0, b * b - (ox * ox + oy * oy) + mitral.R * mitral.R));
      const gap = r - lvCavityRadius(sh, inflow, az, zAnn);
      if (gap > worst) {
        worst = gap;
        worstAz = az;
      }
    }
    const c = Math.cos(worstAz),
      sn = Math.sin(worstAz);
    const b = -mitral.cx * c - mitral.cy * sn;
    const rOut =
      -b +
      Math.sqrt(
        Math.max(0, b * b - (mitral.cx * mitral.cx + mitral.cy * mitral.cy) + mitral.R * mitral.R),
      );
    mitral.inflowDepth = hMax;
    mitral.inflowSlope = Math.max(
      0,
      (rOut - lvCavityRadius(sh, inflow, worstAz, zAnn + hMax) + 0.15) / hMax,
    );
    const cavity = { prof: inflow, zAnn, lengthNow: inflow.length, septalShiftCm };
    fitOpenLeaflets(
      mitral,
      (px, py, pz) => lvInflowCavitySdf(m, cavity, mitral, px, py, pz),
      !mitral.reference && !m.calibratingChambers && !rheumaticDomingFactor(m.anatomy.mitral.maxOpeningDeg),
    );
  }
  const swingX = heartSwingX(m, state.phase);
  if (prof.capInwardCm) registerBasalRing(m, inflow, prof, septalShiftCm, swingX, mitral);
  // Tricuspid valve: three radial leaflets — anterior (largest), septal (hanging along the septum, the +x side
  // of the RV inflow) and posterior (inferior) — whose closed tips converge toward the orifice centre. The annulus
  // shortens in systole with its septal edge fixed (TV_SYSTOLIC_SHORTENING); leaflet lengths do not change.
  const tvOpen = state.tvOpen;
  const tvRNow = A.tvR * (1 - tvShortening(ringContraction, A.rvRadialScale));
  // The septal hinge hangs from the crux with the mitral one and descends with it; TAPSE is the excursion of the lateral
  // hinge (decision 220). The whole annulus used to descend by TAPSE, so the septal offset between the tricuspid and the
  // mitral hinges grew from 0.70 cm at end-diastole to 1.57-1.93 cm in systole, past the Ebstein threshold.
  const septalLag = (zAnn - tvZ) / 2;

  const root: RootProfile = {
    avR: A.avR,
    sinusR: A.sinusR,
    ascR: A.ascR,
    lvotR: m.anatomy.aorta.lvotDiameterCm / 2,
    count: cusps,
  };
  const tv: SkirtDesc = {
    cx: A.tvCenter.x + (A.tvR - tvRNow),
    cy: A.tvCenter.y,
    cz: A.tvCenter.z + tvZ,
    R: tvRNow,
    blend: 0.25,
    thickness: 0.09,
    saddle: TV_SADDLE_CM,
    saddlePhi: TV_SADDLE_PHI,
    // the anterior rim toward the level of the aortic root (decision 148); the septal hinge lags the lateral one by
    // TAPSE − MAPSE (decision 220)
    tiltC: septalLag,
    tiltS: -TV_ANTERIOR_TILT_CM,
    lift: septalLag,
    closed: 1 - tvOpen,
    zones: [],
    bump: new Float64Array(TV_BUMP_N),
  };
  // the ring reaches the septum from 10° to 50° of its azimuth (decision 224): marched out to the right ventricle's septal
  // boundary, the LV epicardium with the septal crest and the septal shift, as `rvRadii` draws it, or to the outer
  // surface of the aortic root, as `rootCoordinates` and the root classifier draw it
  const rootCz = A.avCenter.z + zAnn * ROOT_EXCURSION;
  const bumpClear = m.atrialVolumeReference ? TV_BUMP_CLEAR_CM : 0.03;
  for (let kb = 1; kb < TV_BUMP_N - 1; kb++) {
    const win = TV_BUMP_WINDOW[kb]!;
    if (win <= 0) continue;
    const ang = TV_BUMP_PHI0 + kb * TV_BUMP_STEP_RAD;
    const zb = tv.cz + skirtOffset(tv, ang);
    const levelFrac = Math.min(1, Math.max(0, (zb - zAnn) / Math.max(lengthNow, 1)));
    const ca = Math.cos(ang),
      sa = Math.sin(ang);
    let gap = 0;
    for (let t = 0; t <= TV_BUMP_MAX_CM; t += 0.05) {
      const px = tv.cx + (tv.R + t) * ca,
        py = tv.cy + (tv.R + t) * sa;
      const az = Math.atan2(py, px);
      const motion = m.regionalMeanFrac > 0 ? lvRegionalMotion(m.segAmp, az, levelFrac) : 1;
      const rIn =
        lvCavityRadius(sh, prof, az, zb) +
        (regionalCavityOffset(lv, rMax, az, levelFrac, motion) +
          wallThicknessAt(m, thickK, az, levelFrac, motion) * septalCrestFactor(az, zb - zAnn)) *
          lvRadialOffsetFactor(sh, prof, az, zb) -
        septalShiftAt(septalShiftCm, az, levelFrac) +
        0.05;
      if (Math.hypot(px, py) <= rIn + bumpClear) break;
      const dx = px - A.avCenter.x,
        dy = py - A.avCenter.y,
        dz = zb - rootCz;
      const ta = dx * A.avAxis.x + dy * A.avAxis.y + dz * A.avAxis.z;
      if (ta > -0.3 && ta < ROOT_TUBE_END_T) {
        const bend = rootBend(ta);
        const qx = dx - A.avAxis.x * ta - A.avBend.x * bend,
          qy = dy - A.avAxis.y * ta - A.avBend.y * bend,
          qz = dz - A.avAxis.z * ta - A.avBend.z * bend;
        const rootOut =
          rootRadiusAt(
            root,
            ta,
            Math.atan2(
              qx * A.avE2.x + qy * A.avE2.y + qz * A.avE2.z,
              qx * A.avE1.x + qy * A.avE1.y + qz * A.avE1.z,
            ),
          ) + AORTIC_ROOT_WALL_CM;
        if (Math.hypot(qx, qy, qz) <= rootOut + bumpClear) break;
      }
      gap = t;
    }
    tv.bump[kb] = gap * win;
  }
  {
    // Each leaflet opens by the same angles turned inward just enough to stay 2.5 mm off the ventricular wall: with
    // shared angles the septal leaflet opened into the septum and the anterior one through the free wall.
    // Contiguous 3-leaflet sectors (anterior, septal, posterior) meeting evenly across `blend = 0.25` without double sheets;
    // keep the calibrated CT reference sectors when `m.atrialVolumeReference` aligns the Rodero mesh frame (`atlasMarks`).
    // Analytic tricuspid leaflets open straight/axially along the RV inflow (eliminating the
    // -37° outward flare over the lateral annulus / TAPSE beam while preserving full ED RV inflow area).
    const zoneDefs: [number, number, number, number[]][] = m.atrialVolumeReference
      ? [
          [Math.PI / 2, 1.45, 1.35, [-0.5, -0.6, -0.7]],
          [0, 0.85, 1.0, [-0.45, -0.55, -0.65]],
          [-2.0, 1.05, 1.0, [-0.5, -0.65, -0.8]],
        ]
      : [
          [1.68, 1.18, 1.35, [-0.22, -0.26, -0.3]],
          [0.0, 0.85, 1.0, [-0.3, -0.38, -0.46]],
          [-1.98, 1.18, 1.0, [-0.22, -0.26, -0.3]],
        ];
    // The systolic dome deepens as the annulus dilates. A quantified TR leaves
    // an opening even at maximal closure. The beat has constant EROA = RVol/VTI.
    // Offset the profile by the rounded free edge so the *blood* radius, not
    // the tissue midline, carries that area. Chordal insertions follow the tips.
    const tr = m.referenceBeat?.regurgitation;
    const registered = m.atrialVolumeReference || m.calibratingChambers;
    const residual = !registered && tr && tr.trVtiCm > 0 && tr.trVolumeMl > 0
      ? Math.sqrt(tr.trVolumeMl / (Math.PI * tr.trVtiCm)) + tv.thickness * 0.5 + SKIRT_THICK_FLOOR_CM
      : 0;
    const phTent = m.atrialVolumeReference ? 0 : Math.min(0.54, Math.max(0, A.tvR - 1.78) * 1.35);
    const tvTentCm = TV_TENTING_CM + phTent;
    const closedProf = new Float64Array(8);
    closedProf[0] = tvRNow;
    const tvClosedCurve = m.atrialVolumeReference
      ? TV_CLOSED_DEPTH
      : phTent > 0
        ? [0.46, 0.84, 1]
        : TV_CLOSED_DEPTH;
    for (let i = 0; i < 3; i++) {
      // Preserve the registered CT radius down to the binary64 rounding order.
      const reach = (registered ? 0.97 : 1) * TV_CLOSED_REACH[i]!;
      closedProf[2 + i * 2] = tvRNow * (1 - reach) + residual * reach;
      closedProf[3 + i * 2] = tvTentCm * tvClosedCurve[i]!;
    }
    const blendProfiles = (open: Float64Array): Float64Array =>
      open.map((v, i) => closedProf[i]! + (v - closedProf[i]!) * tvOpen);
    const rvCavity = (px: number, py: number, pz: number): number => {
      rvRadii(
        m,
        A,
        prof,
        thickK,
        zAnn,
        lengthNow,
        tvZ,
        state.contraction,
        septalShiftCm,
        rvCollapse,
        Math.atan2(py, px),
        pz,
        rvRad,
      );
      let d = 1e3;
      const u = rvRad[1]!;
      if (u > 0 && u < 1) {
        const zBase = rvFloorZ(A.tvCenter.z, tvZ, pvZ, u, skirtOffsetAt(tv, px, py, !m.atrialVolumeReference));
        const r = Math.hypot(px, py);
        d = Math.max(rvRad[0]! - r, r - rvRad[2]!, zBase - pz, pz - A.rvApexFrac * m.lv.lengthCm);
      }
      return smin(d, rvInflowSdf(px, py, pz, tv, tvZ, rvRad[2]!, !m.atrialVolumeReference), 0.3);
    };
    // zones first (the saddle and the inflow column refer to zone 0), then each open profile fitted
    for (const [phi, halfSpan, lenFrac, opened] of zoneDefs)
      tv.zones.push({
        phi,
        halfSpan,
        prof: blendProfiles(buildProfile(tvRNow, opened, (A.tvR * lenFrac) / 3)),
        kind: 0,
        lobes: 0,
        c: 0,
        structure: Structure.TricuspidValve,
      });
    // each zone's profile is fitted at three azimuths across it, with the mitral fibres' fitter (openLeafletFit.ts): its
    // points in real coordinates are the circle's radius stretched by the annulus extension (decision 224) and the hinge
    // on the annulus surface
    const rots: number[] = [];
    const azimuths = new Float64Array(12);
    for (let zi = 0; zi < zoneDefs.length; zi++) {
      const [phi, halfSpan, lenFrac, opened] = zoneDefs[zi]!;
      let rot = 0;
      if (tvOpen > 0) {
        for (let n = 0; n < 3; n++) {
          const ang = phi + (n - 1) * 0.6 * halfSpan;
          azimuths[n * 4] = Math.cos(ang);
          azimuths[n * 4 + 1] = Math.sin(ang);
          azimuths[n * 4 + 2] = 1 + skirtBumpAt(tv, ang) / tv.R;
          azimuths[n * 4 + 3] = skirtOffset(tv, ang);
        }
        rot = fitOpenRotation(openProfile(opened, (A.tvR * lenFrac) / 3), (a, zz) => {
          const rho = tvRNow - a;
          let d = -Infinity;
          for (let n = 0; n < 12; n += 4) {
            const rr = rho * azimuths[n + 2]!;
            d = Math.max(
              d,
              rvCavity(
                tv.cx + rr * azimuths[n]!,
                tv.cy + rr * azimuths[n + 1]!,
                tv.cz + zz + azimuths[n + 3]! * Math.min(1, rho / tv.R),
              ),
            );
          }
          return d;
        });
      }
      rots.push(rot);
    }
    // adjacent leaflets meet at their commissures: a plane crossing near one showed the neighbour's differently turned
    // sheet as a separate fragment, so no leaflet turns more than 0.2 rad less than its neighbours
    const maxRot = Math.max(...rots);
    for (let zi = 0; zi < zoneDefs.length; zi++) {
      const [, , lenFrac, opened] = zoneDefs[zi]!;
      const rot = Math.max(rots[zi]!, maxRot - 0.2);
      tv.zones[zi]!.prof = blendProfiles(
        buildProfile(
          tvRNow,
          opened.map((a) => a + rot),
          (A.tvR * lenFrac) / 3,
        ),
      );
    }
  }
  // aortic cusps: pockets on the sinus wall (decision 79) opening by the cycle's opening times the case's peak, the one
  // whose orifice gives the Doppler's effective area
  const closureOpening = m.aorticClosureOpening ?? 0;
  const avOpenRaw = Math.max(0, Math.min(1, state.avOpen));
  const avNotch = m.atrialVolumeReference
    ? 0
    : hocmAorticNotch(m.anatomy.mitral.samSeverity, state.ejectionProgress ?? Number.NaN, avOpenRaw);
  const aortic = buildAorticValve(
    cusps,
    closureOpening + avOpenRaw * (1 - avNotch) * (m.aorticOpening - closureOpening),
    m.anatomy.aorticValve.cuspThicknessCm,
    m.atrialVolumeReference ? 0 : aorticBendCm(state.ejectionProgress ?? 0, state.timeInBeatS,
      avNotch, m.anatomy.aorticValve.cuspThicknessCm),
  );
  // pulmonary valve: three cusps hinged at the outflow–trunk junction on the trunk axis, opening with RV ejection
  const pvSegs = new Float64Array(36);
  const pvWidths = new Float64Array(9);
  const pvSegLen = buildCuspChains(
    A.rvotB.x,
    A.rvotB.y,
    A.rvotB.z + pvZ,
    A.paDir,
    A.pvE1,
    A.pvE2,
    A.pvR,
    Math.max(0, Math.min(1, state.pvOpen)),
    3,
    pvSegs,
    pvWidths,
    0.2,
  );
  // RV anterior papillary muscle: cone from the free wall at the moderator-band insertion toward the tricuspid
  const rvPap = new Float64Array(8);
  const rvRest = new Float64Array(8);
  {
    const zb = zAnn + A.rvPapZetaBase * inflow.length;
    const zt = zAnn + A.rvPapZetaTip * inflow.length;
    rvRadii(
      m,
      A,
      prof,
      thickK,
      zAnn,
      lengthNow,
      tvZ,
      state.contraction,
      septalShiftCm,
      rvCollapse,
      A.rvPapAz,
      zb,
      rvRad,
    );
    const rb = rvRad[2]! + 0.15;
    // Keep the septomarginal insertion fixed. The head angles forward
    // along the free wall except as the septum flattens and the papillary
    // base rotates. The chordae use this same tip.
    const tipAz = A.rvPapAz + (m.atrialVolumeReference || m.calibratingChambers
      ? 0.1 : -0.18 + 0.175 * m.anatomy.rv.septalFlattening + 0.03 * tamp);
    rvRadii(
      m,
      A,
      prof,
      thickK,
      zAnn,
      lengthNow,
      tvZ,
      state.contraction,
      septalShiftCm,
      rvCollapse,
      tipAz,
      zt,
      rvRad,
    );
    const rt = rvRad[0]! + (m.atrialVolumeReference || m.calibratingChambers ? 0.5 : 0.72) * (rvRad[2]! - rvRad[0]!);
    const grow = 0.9 + 0.3 * state.contraction;
    rvPap.set([
      rb * Math.cos(A.rvPapAz),
      rb * Math.sin(A.rvPapAz),
      zb,
      rt * Math.cos(tipAz),
      rt * Math.sin(tipAz),
      zt,
      0.42 * grow,
      0.28 * grow,
    ]);
    if (!m.atrialVolumeReference && !m.calibratingChambers) {
      // Independent of the phase at which the cine starts. Use the same attachment
      // rules as the live cone, including the offset into the anterior wall.
      const L = lv.lengthCm;
      const atRest = (az: number, f: number) => rvRadii(m, A, lv.edProfile, 1, 0, L, 0, 0,
        dynamicSeptalShiftCm(m.anatomy.rv.septalFlattening, 0), 0, az, f * L, rvRad);
      atRest(Math.PI, 0.64);
      rvRest[0] = rvRad[0]!;
      atRest(A.rvPapAz, 0.71);
      rvRest[1] = rvRad[2]! - 0.12; // full apical taper of rvCrescent
      atRest(A.rvPapAz, A.rvPapZetaBase);
      const root = rvRad[2]! + 0.15;
      atRest(tipAz, A.rvPapZetaTip);
      const tip = rvRad[0]! + 0.72 * (rvRad[2]! - rvRad[0]!);
      rvRest.set([root * Math.cos(A.rvPapAz), root * Math.sin(A.rvPapAz), A.rvPapZetaBase * L,
        tip * Math.cos(tipAz), tip * Math.sin(tipAz), A.rvPapZetaTip * L], 2);
    }
  }
  const lvCavityPose = { prof: inflow, zAnn, lengthNow: inflow.length, septalShiftCm };
  const restriction = rheumaticDomingFactor(m.anatomy.mitral.maxOpeningDeg);
  const chordae = buildChordae(
    mitral,
    tv,
    paps,
    rvPap,
    restriction,
    (px, py, pz) => {
      const base = lvInflowCavitySdf(m, lvCavityPose, mitral, px, py, pz);
      if (!(m.regionalMeanFrac > 0)) return base;
      const az = Math.atan2(py, px);
      const levelFrac = Math.min(1, Math.max(0, (pz - zAnn) / Math.max(inflow.length, 1)));
      const motion = lvRegionalMotion(m.segAmp, az, levelFrac);
      return base - regionalCavityOffset(m.lv, inflow.rMax, az, levelFrac, motion);
    },
    // Preserve the wall attachment at its original longitudinal station.
    mitral.registeredProfile ? undefined : zAnn + 0.38 * inflow.length + 0.42,
    state.contraction,
  );
  const valves: ValveGeometry = {
    mitral,
    tv,
    aortic,
    root,
    cuspCount: cusps,
    chordae: chordae.segments,
    chordaeBounds: chordae.bounds,
    // A stronger collagen return, capped by construction at +24% pressure,
    // below the 0.28 calcium shadow/tail threshold. Keep CT and fitting inert.
    mitralChordBoost: mitral.registeredProfile ? 0 : 0.16 * restriction + 0.08 * m.anatomy.mitral.calcification,
    pvSegs,
    pvWidths,
    pvHalf: A.pvR * Math.sin(Math.PI / 3) * 0.95,
    pvSegLen,
    pvThickness: 0.075,
    tvRing: [tv.cx, tv.cy, tv.cz, tv.R * 0.98],
  };
  return {
    state,
    basal: state.material && basalDisplacement(m, state.material),
    zAnn,
    rMax,
    prof,
    thickK,
    lengthNow,
    radialScale,
    longScale,
    paps,
    rvPap,
    rvRest,
    mvAngleAnt,
    mvAnglePost,
    tvAngleAnt,
    tvAnglePost,
    // The CT free wall follows the same case-dependent shortening and recoil as the analytic RV.
    rvScale: 1 - 0.3 * A.rvRadialScale * rvRadialState(tvZ, A.rvTapseCm, state.contraction),
    // the displacement the leaflets hang from (RV longitudinal table, decision 106): returning the LV curve here left the
    // classifier's tricuspid plane up to 3.8 mm from the leaflets in mid-systole (decision 110)
    tvZ,
    pvZ,
    ivcCollapse: Math.min(0.95, Math.max(0, state.ivcCollapse ?? m.ivcCollapse)),
    ivcWallCollapse: (() => {
      const resp = Math.min(0.95, Math.max(0, state.ivcCollapse ?? m.ivcCollapse));
      const pulse = m.atrialVolumeReference ? 0 : ivcCardiacPulse(state.phase, m.anatomy.ivc.collapsePct);
      return Math.min(0.95, Math.max(0, resp + (1 - resp) * pulse));
    })(),
    laBooster: 1 - 0.06 * Math.max(state.atrialContraction, state.atrialHold),
    effusion: m.anatomy.pericardium.effusionCm,
    rvCollapse,
    raCollapse: tamp * raCollapseWindow(state, Boolean(m.atrialVolumeReference)),
    swingX,
    septalShiftCm,
    valves,
  };
}
