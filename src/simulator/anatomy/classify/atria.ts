import { smoothstep } from '@/core/vec3';
import {
  IAS_FOSSA_CM,
  IAS_FOSSA_REF_CM,
  IAS_LEFT_FACE_CM,
  IAS_MUSCULAR_CM,
  IAS_MUSCULAR_ANALYTIC_CM,
  iasThicknessFor,
  iasThicknessSlope,
  iasBow,
  iasBowSlope,
  IAS_FOSSA_DESCENT_SHARE,
  LA_CORNER_ANTERIOR_MARGIN_CM,
  LA_CORNER_HEIGHT_CM,
  LA_BASE_BOUND_READ_CM,
  laBaseLateralShare,
  laBaseSdf,
  atrialShoulderOffset,
  laRoofShoulder,
  laReservoirSpan,
  laLateralWallSdf,
  LA_LATERAL_WALL_HOLD,
  LA_LATERAL_WALL_HALF_AP_CM,
  LA_LATERAL_WALL_ROUND_CM,
  LA_LATERAL_WALL_TOP,
  LA_LATERAL_HINGE_CM,
  LA_LATERAL_WALL_AHEAD_CM,
  LA_LATERAL_WALL_FRONT_CM,
  LA_LATERAL_WALL_FRONT_FREE_CM,
  laLateralWallBlend,
  LA_CORNER_FLAT_CM,
  LA_FLOOR_Y_CM,
  LA_DOME_TRANSVERSE,
  laEllipsoidZ,
  LA_DOME_AP,
  LA_POSTERIOR_GROOVE_CURVATURE,
  LA_POSTERIOR_TRANSVERSE_CURVATURE,
  LA_POSTERIOR_VERTICAL_CURVATURE,
  LA_POSTERIOR_GROOVE_HOLD_CM,
  LA_POSTERIOR_GROOVE_BLEND_CM,
  LA_POSTERIOR_AORTIC_RELEASE_CM,
  LA_POSTERIOR_CONTACT_HALF_HEIGHT,
  laFootprintScale,
  laRootHold,
  LA_SEPTAL_FLAT_CM,
  LA_SEPTAL_TAPER_CM,
  LA_TOUCH_CM,
  laMedialFaceOffset,
  leftAtrialFreeSdf,
  RA_LA_MIN_CM,
} from '../laGeometry';
import { latticeNoise3 } from '@/core/noise';
import { DESC_AORTA_X, DESC_AORTA_MAX_OUTER_R } from '../thoraxModel';
import { Structure, Tissue } from '../tissue';
import { sdCapsule, sdEllipsoid, smax, smin } from '../sdf';
import { ROOT_EXCURSION } from '../heartFrame';
import { mitralOutlineSdf } from '../mitralValve';
import { rvFloorZ, rvRadii } from '../rv';
import { skirtOffsetAt, skirtWarpScale } from '../valveSkirt';
import { setSurfaceNormal, Surface } from './surfaceGradient';
import { rootCoordinates } from './root';
import { lvWallFields } from './leftVentricle';
import { setSample, type ClassifyCtx } from './context';
import { AORTIC_ROOT_WALL_CM } from '../aorticValve';
import {
  PV_OSTIUM_FLARE_CM,
  PV_RADIUS,
  PV_WALL_CM,
  pulmonaryVeinCourseX,
  pulmonaryVeinCourseY,
} from '../pulmonaryVeins';
import {
  LA_WALL_ANALYTIC_CM,
  LA_WALL_CM,
  LAA_WALL_CM,
  RA_WALL_ANALYTIC_CM,
  RA_WALL_CM,
} from '../laGeometry';
import {
  LAA_OSTIUM_BLEND_CM,
  LAA_OSTIUM_WALL_CUTOFF_CM,
  leftAppendageDistance,
} from '../atrialAppendages';
import {
  appendageScale,
  atrialPoseCache,
  atrialScale,
  capsuleNormal,
  classifyAtrialVessels,
  coronarySinusDistance,
  CS_WALL_CM,
  EUST_VALVE_OUT,
  eustachianValveDistance,
  FOSSA_REACH,
  cavalRadius,
  ivcDistance,
  LA_ROOT_GAP_CM,
  LA_ROOT_NEAR_CM,
  LA_ROOT_RELEASE_CM,
  LA_ROOT_TOP_CM,
  leftAtrialMouthLumen,
  PV_SVC_CLEARANCE_CM,
  RA_ANTEROMEDIAL_BLEND_CM,
  RA_ANTEROMEDIAL_FROM,
  RA_ANTEROMEDIAL_R_CM,
  RA_ANTEROMEDIAL_TO,
  RA_CREST_REACH_CM,
  RA_LATERAL_HINGE_CM,
  RA_LATERAL_HINGE_REF_CM,
  RA_LATERAL_WALL_HOLD,
  RA_LATERAL_WALL_TOP,
  RA_MEMBRANOUS_R_CM,
  RA_MEMBRANOUS_TO,
  RA_RIGHT_VEIN_CLEARANCE_CM,
  RA_ROOF_DESCENT_SHARE,
  RA_SEPTAL_RELEASE_CM,
  RA_SEPTAL_RELEASE_LA_CM,
  RA_SEPTAL_RELEASE_RAMP_CM,
  RA_SLEEVE_MARGIN_CM,
  RA_VESTIBULE_SEPTAL_COS,
  RA_VESTIBULE_SEPTAL_RAMP,
  RA_VESTIBULE_UNION_CM,
  RAA_ABOVE_FLOOR_CM,
  RAA_TIP_FROM_AV,
  RAA_TIP_FROM_AV_REF,
  raFreeWallDisplacement,
  rightAppendageDistance,
  rightVeinDistance,
  SVC_ROOF_FILLET_CM,
  svcDistance,
  svcRoofLumenFillet,
  svcRoofWallFillet,
} from './atriaVessels';

export { iasThickness, LA_CORNER_HEIGHT_CM } from '../laGeometry';
export {
  appendageScale,
  atrialScale,
  coronarySinusDistance,
  CS_ABOVE_ANNULUS_CM,
  CS_ANNULUS_OFFSET_CM,
  CS_CRUX_FROM_IAS_CM,
  CS_GROOVE_OFFSET_CM,
  CS_LATERAL_X_CM,
  CS_OSTIUM_ABOVE_ANNULUS_CM,
  CS_OSTIUM_FROM_IAS_CM,
  CS_OSTIUM_RADIUS_CM,
  CS_OSTIUM_Y_CM,
  CS_RADIUS_CM,
  CS_WALL_CM,
  FOSSA_REACH,
  ivcDistance,
  LA_ROOT_GAP_CM,
  LA_ROOT_NEAR_CM,
  LA_ROOT_RELEASE_CM,
  LA_ROOT_TOP_CM,
  laWallOf,
  leftAtrialMouthLumen,
  PV_SVC_CLEARANCE_CM,
  RA_ANTEROMEDIAL_BLEND_CM,
  RA_ANTEROMEDIAL_FROM,
  RA_ANTEROMEDIAL_R_CM,
  RA_ANTEROMEDIAL_TO,
  RA_CREST_REACH_CM,
  RA_LATERAL_HINGE_CM,
  RA_LATERAL_HINGE_REF_CM,
  RA_LATERAL_WALL_HOLD,
  RA_LATERAL_WALL_TOP,
  RA_MEMBRANOUS_R_CM,
  RA_MEMBRANOUS_TO,
  RA_RIGHT_VEIN_CLEARANCE_CM,
  RA_ROOF_DESCENT_SHARE,
  RA_SEPTAL_RELEASE_CM,
  RA_SEPTAL_RELEASE_LA_CM,
  RA_SEPTAL_RELEASE_RAMP_CM,
  RA_SLEEVE_MARGIN_CM,
  RA_VESTIBULE_SEPTAL_COS,
  RA_VESTIBULE_SEPTAL_RAMP,
  RA_VESTIBULE_UNION_CM,
  RAA_ABOVE_FLOOR_CM,
  RAA_BASE_R_CM,
  RAA_BASE_R_REF_CM,
  RAA_BOOSTER_GAIN,
  RAA_PASSIVE_SHARE,
  RAA_TIP_FROM_AV,
  RAA_TIP_FROM_AV_REF,
  RAA_TIP_R_CM,
  RAA_TIP_R_REF_CM,
  raFreeWallDisplacement,
  rightAppendageDistance,
  rightVeinDistance,
  SVC_ROOF_FILLET_CM,
  svcDistance,
  svcRoofLumenFillet,
  svcRoofWallFillet,
} from './atriaVessels';

/** Transport the wall grain with reservoir expansion and mitral annular descent. */
function laWallMaterial(c: ClassifyCtx, radiusScale: number, top: number, bottom: number) {
  const { x: cx, y: cy } = c.A.laCenter;
  const basal = Math.max(0, Math.min(1, (c.z - top) / (bottom - top)));
  c.out.mx = cx + (c.x - cx) / radiusScale;
  c.out.my = cy + (c.y - cy) / radiusScale;
  c.out.mz = c.z - c.hp.zAnn * basal;
}

/** Transport the wall grain with reservoir expansion, local indentation and tricuspid excursion. */
function raWallMaterial(c: ClassifyCtx, freeX: number, radiusScale: number, top: number, bottom: number) {
  const { x: cx, y: cy } = c.A.raCenter;
  const basal = Math.max(0, Math.min(1, (c.z - top) / (bottom - top)));
  c.out.mx = cx + (freeX - cx) / radiusScale;
  c.out.my = cy + (c.y - cy) / radiusScale;
  c.out.mz = c.z - c.hp.tvZ * (RA_ROOF_DESCENT_SHARE + (1 - RA_ROOF_DESCENT_SHARE) * basal);
}

/**
 * Atria (lengthen in systole as the annulus descends), interatrial septum, left atrial appendage, pulmonary veins,
 * venae cavae with the hepatic vein, and the coronary sinus. True when the point is one of them.
 */
export function classifyAtria(c: ClassifyCtx): boolean {
  c.atrialFace = Surface.Sample;
  const hit = atrialFields(c, Surface.Sample);
  if (hit && c.atrialFace !== Surface.Sample) setSurfaceNormal(c, atrialDistance, c.atrialFace);
  return hit;
}

function atrialDistance(q: ClassifyCtx, face: number): number {
  rootCoordinates(q);
  lvWallFields(q);
  atrialFields(q, face);
  return q.out.sdf;
}

/**
 * One geometry for classification, the sac and its local derivatives. For a
 * gradient query stop as soon as the requested field exists, before any
 * competing lumen, valve or opening can replace its distance.
 */
export function atrialFields(c: ClassifyCtx, face: number): boolean {
  const query = Math.abs(face);
  const { m, hp, A, x, y, z, out } = c;
  const fine = !m.atrialVolumeReference && !m.calibratingChambers;
  const zAnn = hp.zAnn;
  const V = hp.valves;
  const la = A.laCenter,
    lr = A.laR;
  // Round the mobile roof independently of the posterior aortic tangent.
  const free = 1 / (1 + 2 * m.anatomy.pericardium.effusionCm);
  const domeFreedom = free * free;
  const shape = fine ? domeFreedom : 0;
  const empty = 1 - hp.state.contraction;
  const overload = Math.min(1, Math.max(0, (-(m.iasBowBiasCm ?? 0) - 0.05) / 0.11));
  const dilation = Math.min(1, Math.max(0, (lr.x - 1.9) / 1.1));
  // A stretched ring recruits the reservoir late in systole. With fused
  // leaflets the dilation persists through filling. Taper roof motion
  // before the hinge and keep the pulmonary vein insertions fixed.
  const ringLoad = smoothstep(0.80, 1.0, hp.state.contraction) * smoothstep(1.56, 1.79, A.mvR);
  const dilationLoad = shape * smoothstep(2.32, 2.45, lr.y)
    * Math.max(ringLoad, smoothstep(0.18, 0.24, V.mitral.thickness));
  const roofTether = 1.2 * dilation * (1 - dilation) + 0.4 * Math.max(0, A.sinusR - 1.7);
  const span = laReservoirSpan((y - la.y) / lr.y, dilation);
  const lift = 0.23 * dilationLoad * smoothstep(0.55, 1.60, zAnn - z) + shape * (
    0.20 * (1 - dilation) * span +
    (0.12 + 0.01 * smoothstep(0.0, 0.4, dilation)) * empty + overload * (0.33 - 0.10 * empty) - 0.15 * dilation - roofTether * hp.state.contraction
  );
  const zTop = la.z - lr.z - lift;
  const zBottom = zAnn + 0.25;
  const czL = (zTop + zBottom) / 2,
    rzL = (zBottom - zTop) / 2;
  // reservoir / conduit / booster: radial size follows LV contraction (maximal at end-systole); the atrial
  // kick and its hold until ejection shrink it further (laBooster)
  const bo = atrialScale(hp.laBooster, A.laReservoir, hp.state.contraction);
  // the right atrium's own (decision 330)
  const boR = atrialScale(hp.laBooster, A.raReservoir, hp.state.contraction) * (m.raBodyScale ?? 1);
  // The venous insertions, appendage and sinus keep their registered pose,
  // shared with the flow sampler, as the intervening free wall rounds out.
  const veinZ = czL + 0.5 * lift, veinR = rzL - 0.5 * lift;
  atrialPoseCache(c, la, lr, bo, veinZ, veinR);
  // interatrial septum: muscular septum ~0.55 cm thinning to the fossa ovalis membrane. Its left face is flat (decision
  // 327): the fossa sinks on the right atrial side only. The fossa follows the base down, and the septum bows toward the
  // right atrium as the left fills (decision 369)
  const fo = Math.hypot(
    (y - A.fossaY) / 0.6,
    (z - A.fossaZ - IAS_FOSSA_DESCENT_SHARE * zAnn) / 0.7,
  );
  const iasBias = m.atrialVolumeReference ? 0 : (m.iasBowBiasCm ?? 0) - 0.12 * shape * overload + 0.25 * dilationLoad;
  const xIas = A.iasX - iasBow(fo, hp.state.contraction, iasBias);
  const ra = A.raCenter,
    rr = A.raR;
  const cavalRoof = ra.z - rr.z + RA_ROOF_DESCENT_SHARE * hp.tvZ;
  const recoil = shape * empty * (1 - overload) * (1 - dilation);
  // The upper muscular rim merges with the caval wall. During emptying
  // it rolls onto the right face, leaving the fossa and LA face fixed.
  const roll = Math.max(0, Math.min(1, (cavalRoof + 0.6 - z) / 0.6));
  const tIas =
    iasThicknessFor(
      fo,
      m.atrialVolumeReference ? IAS_FOSSA_REF_CM : IAS_FOSSA_CM,
      m.atrialVolumeReference ? IAS_MUSCULAR_CM : IAS_MUSCULAR_ANALYTIC_CM,
    ) +
    (0.04 + 0.06 * dilation) * recoil * roll * roll * (3 - 2 * roll);
  const xFace = xIas + IAS_LEFT_FACE_CM;
  // LA: ellipsoid flattened against the septum (medial clip), against the oesophagus / descending aorta
  // (posterior clip) and under the pulmonary bifurcation (roof clip)
  // beside the aortic root the body keeps its end-systolic size (decision 341): the scale at this point
  const compression = 1 - free;
  // Keep superior PVs (RSPV index 0 directed superior-posteriorly in heart +x clear of SVC; LSPV index 1
  // less anterior behind LaWall) in analytic non-effusion hearts while preserving Rodero CT & effusion geometry.
  c.veinSeg[3] = c.veinSeg[0]! + pulmonaryVeinCourseX(0, Boolean(m.atrialVolumeReference), compression);
  c.veinSeg[10] = c.veinSeg[7]! + pulmonaryVeinCourseY(1, Boolean(m.atrialVolumeReference), compression);
  const ux = (x - la.x) / lr.x, uy = (y - la.y) / lr.y;
  // The anterior portion is tethered to the aortomitral curtain. Confine the
  // redistribution to the posterolateral body and its turn into the septum.
  const posterior = Math.min(1, Math.max(0, (0.4 - uy) / 0.6));
  const shoulderShare = fine ? posterior * posterior * (3 - 2 * posterior) : 0;
  // True organic ovoid LA dome: lift central roof pole while curving transverse & AP shoulders smoothly inward,
  // preserving full anterior LA volume for A5C, LAA ostium, and MVP Coanda wall jet tangency.
  const effArch = fine && compression <= 0 ? domeFreedom : 0;
  const postUyArch = Math.min(0, uy);
  const arch =
    (LA_DOME_TRANSVERSE + 0.10 * effArch * posterior) * ux * ux +
    (LA_DOME_AP - 0.02 * shape) * uy * uy +
    0.14 * effArch * postUyArch * postUyArch -
    0.45 * shoulderShare * laRoofShoulder(ux, uy);
  const roofTop = zTop + 0.10 * rzL * compression * (arch - 0.17);
  // The venous roof rounds with reservoir filling. In a dilated
  // chamber keep its height and distribute expansion at the equator.
  const compactLa = 1.0 - smoothstep(2.10, 2.40, lr.x);
  const rounding = compactLa * hp.state.contraction;
  const roofBlend = (0.4 - 0.07 * compactLa + 0.44 * rounding) * effArch * smoothstep(0.0, 0.85, x - xFace) +
    (compression > 0 ? 0.39 : 0.44) * (0.12 + 0.88 * domeFreedom) + 0.055 * (1.0 - dilation) * shape * (0.12 + 0.88 * domeFreedom);
  const rootOuter = c.rootRr - c.rootR - AORTIC_ROOT_WALL_CM;
  const boL = bo + (1 - bo) * laRootHold(c.rootT, rootOuter, x - (A.iasX + IAS_LEFT_FACE_CM));
  const laShoulder = fine && compression <= 0 ? 0.75 - 0.30 * domeFreedom * posterior : 0.75;
  const laFlatRoof = !fine || compression > 0 || domeFreedom < 0.5;
  const dFreeLa = leftAtrialFreeSdf(x, y, z, la.x, la.y, czL, lr.x * boL, lr.y * boL, rzL, roofTop, laShoulder, laFlatRoof);
  // the body at the scale of the moment, without the hold: what the right atrium's release reads (decision 222), which
  // the hold would otherwise keep from the membranous septum beside the root
  const dFreeLaNow =
    boL === bo
      ? dFreeLa
      : leftAtrialFreeSdf(x, y, z, la.x, la.y, czL, lr.x * bo, lr.y * bo, rzL, roofTop, laShoulder, laFlatRoof);
  // the atrium's epicardium, for the pericardial sac: the outer face of the appendage's wall here, and of the body's below,
  // once its clips are known (decision 273)
  const laaWallT = m.atrialVolumeReference ? LAA_WALL_CM : LA_WALL_ANALYTIC_CM;
  if (query === Surface.LeftAppendage) {
    const lobAmp = m.atrialVolumeReference ? 0.04 : 0.015;
    const lob = lobAmp * (latticeNoise3(x * 2.3 + 1.7, y * 2.3 + 4.2, z * 2.3 + 8.8, m.wallNoise) - 0.5);
    const dApp = leftAppendageDistance(la, lr, veinZ, bo, lob, x, y, z, Boolean(m.atrialVolumeReference));
    out.sdf = face < 0 ? -dApp : dApp - laaWallT;
    return false;
  }
  const dAppSmooth = leftAppendageDistance(la, lr, veinZ, bo, 0, x, y, z, Boolean(m.atrialVolumeReference));
  c.laEpi = dAppSmooth - laaWallT;
  // The corner between the septum and the annulus belongs to the atrium (decision 318)
  const dCrossLa = leftAtrialFreeSdf(
    la.x,
    y,
    z,
    la.x,
    la.y,
    czL,
    lr.x * boL,
    lr.y * boL,
    rzL,
    zTop,
  );
  // the gap between the plane and the ellipsoid's medial chord at this (y, z) (decision 327).
  // Strictly at the retro-aortic outer septal pole (z < avCenter.z - 0.55, fading smoothly to 0 at x = la.x),
  // hold the septal-face chord toward ES size so AD and AI stay joined across the IAS at ED with zero step at x = la.x
  // and zero change in PLAX or Rodero CT reference hearts.
  const retroZRaw = m.atrialVolumeReference
    ? 0
    : Math.min(1, Math.max(0, (A.avCenter.z - 0.55 - z) / 0.55));
  const retroZ = retroZRaw * retroZRaw * (3 - 2 * retroZRaw);
  const retroXRaw = Math.min(1, Math.max(0, (la.x - x) / Math.max(0.4, la.x - xFace)));
  const retroW = retroZ * retroXRaw * retroXRaw * (3 - 2 * retroXRaw);
  const boFlat = boL + retroW * (1 - boL);
  const uLFlat = (y - la.y) / (lr.y * boFlat),
    uL = (y - la.y) / (lr.y * boL),
    wL = (laEllipsoidZ(z, czL, rzL) - czL) / rzL;
  const gap = la.x - lr.x * boFlat * Math.sqrt(Math.max(0, 1 - uLFlat * uLFlat - wL * wL)) - xFace;
  const zRef = zAnn - LA_CORNER_HEIGHT_CM;
  const wRef = (laEllipsoidZ(zRef, czL, rzL) - czL) / rzL;
  const gapRef = la.x - lr.x * boL * Math.sqrt(Math.max(0, 1 - uL * uL - wRef * wRef)) - xFace;
  const cornerOff = laMedialFaceOffset(gapRef, LA_CORNER_FLAT_CM);
  const dCrossRef = leftAtrialFreeSdf(la.x, y, zRef, la.x, la.y, czL, lr.x, lr.y, rzL, zTop);
  const zHingeHere = c.zHinge;
  const mvA = V.mitral;
  const rootClearFaceLine =
    (xFace - mvA.cx) * mvA.ux + (y - mvA.cy) * mvA.uy - (mvA.D + LA_CORNER_ANTERIOR_MARGIN_CM);
  const xRead = Math.max(xFace, x - LA_BASE_BOUND_READ_CM);
  const rootClearBaseLine =
    (xRead - mvA.cx) * mvA.ux + (y - mvA.cy) * mvA.uy - (mvA.D + LA_CORNER_ANTERIOR_MARGIN_CM);
  // the right atrium is released from the septal plane in front of the left atrium (decision 222): by how much
  const qRel = Math.min(
    1,
    Math.max(
      0,
      (Math.max(dFreeLaNow, rootClearFaceLine) - RA_SEPTAL_RELEASE_LA_CM) /
        RA_SEPTAL_RELEASE_RAMP_CM,
    ),
  );
  const relL = qRel * qRel * (3 - 2 * qRel);
  const atSinuses = c.rootT >= 0 && c.rootT <= LA_ROOT_TOP_CM;
  const rootWallRaw = atSinuses
    ? Math.max(LA_WALL_CM + LA_ROOT_GAP_CM - rootOuter, rootOuter - LA_ROOT_NEAR_CM) +
      LA_ROOT_RELEASE_CM * relL
    : 1e3;
  // Ahead of the aortomitral curtain where rootWall > 0 (no LA cavity), steepen its positive slope so
  // it never spawns detached wall-only LaWall islands beside the aortic root in A5C while leaving cavity unchanged.
  const rootWall =
    !m.atrialVolumeReference && rootWallRaw > 0 && rootClearBaseLine > 0
      ? rootWallRaw * (1 + 2.2 * Math.min(1, rootClearBaseLine / 0.3))
      : rootWallRaw;
  const rootClearFace = Math.min(rootClearFaceLine, rootWall);
  const rootClearBase = Math.min(rootClearBaseLine, rootWall);
  const dCrossEq = leftAtrialFreeSdf(la.x, y, czL, la.x, la.y, czL, lr.x, lr.y, rzL, zTop);
  const dCorner = laBaseSdf(
    x,
    la.x,
    xFace,
    cornerOff,
    z,
    zRef,
    zHingeHere,
    dCrossRef,
    dCrossEq,
    rootClearBase,
    mitralOutlineSdf(x, y, mvA),
    laBaseLateralShare(x - mvA.cx, y - mvA.cy),
  );
  const dCrossLaFull = leftAtrialFreeSdf(la.x, y, z, la.x, la.y, czL, lr.x, lr.y, rzL, zTop);
  const dFossaLa = Math.max(xFace - x, x - la.x, dCrossLaFull, (fo - FOSSA_REACH) * 0.6);
  const faceOff = laMedialFaceOffset(gap, LA_SEPTAL_FLAT_CM);
  const dFlat = Math.max(
    xFace + faceOff - x,
    x - la.x,
    dCrossLa + retroW * (dCrossLaFull - dCrossLa),
  );
  const pn = A.laPostN;
  // The posterior wall rounds organically away from a small retro-aortic contact patch into a curved
  // ovoid dome (eliminating the flat horizontal box shelf in A4C/A2C/A3C/PLAX while keeping oblique sinus safe).
  const frame = m.frame;
  const lateral = frame.origin.x + x * frame.ex.x + y * frame.ey.x + z * frame.ez.x - DESC_AORTA_X;
  const u = Math.min(1, Math.max(0, (zAnn - z - LA_POSTERIOR_GROOVE_HOLD_CM) / LA_POSTERIOR_GROOVE_BLEND_CM));
  const body = m.atrialVolumeReference ? 0 : u * u * (3 - 2 * u);
  const across = Math.max(0, Math.abs(lateral) - (0.70 - 0.16 * body) * DESC_AORTA_MAX_OUTER_R);
  const height = (x - la.x) * frame.ex.y + (y - la.y) * frame.ey.y + (z - la.z) * frame.ez.y;
  const vertical = Math.max(0, Math.abs(height) - 0.10 * lr.z);
  const v = Math.min(1, across / LA_POSTERIOR_AORTIC_RELEASE_CM);
  const flank = 0.25 + 0.75 * v * v * (3 - 2 * v);
  const transverse =
    LA_POSTERIOR_GROOVE_CURVATURE +
    body * (0.20 - LA_POSTERIOR_GROOVE_CURVATURE);
  const curve = (
    transverse * across * across + body * flank * 0.28 * vertical * vertical
  ) / lr.y;
  const bend = curve / (1 + (1 - body) * 2 * curve / lr.y);
  // In an enlarged reservoir let the posterior equator bulge between
  // the tethered venous roof, annulus and septal insertion.
  const remodel = effArch * smoothstep(2.24, 2.55, lr.y) * smoothstep(0.0, 1.1, x - xFace);
  const equator = Math.max(0, 1 - ((z - czL) / rzL) ** 2);
  const fullness = remodel * equator * equator;
  const tPost = x * pn.x + y * pn.y + z * pn.z - A.laPostD + domeFreedom * bend - (0.16 + 0.08 * dilationLoad) * fullness;
  const dome = roofTop + rzL * (laFlatRoof ? 0.15 + domeFreedom * arch : 0.125 + effArch * (arch - 0.02)) - z;
  const sPost = (x - la.x) * pn.x + (y - la.y) * pn.y + (z - czL) * pn.z;
  const sFront = (x - la.x) * pn.x + (y - la.y) * pn.y;
  const shoulder = Math.max(0, Math.min(1, (czL - z) / rzL));
  const laWallT = m.atrialVolumeReference ? LA_WALL_CM : LA_WALL_ANALYTIC_CM;
  const effAnalytic = !m.atrialVolumeReference && compression > 0;
  // Smoothly taper LA wall from LA_WALL_CM at the mitral annular insertion (h <= 0.08 cm) to sleek laWallT by h = 0.35 cm,
  // keeping the basal LA-LV annular junction watertight while thinning the entire atrial free wall & roof uniformly.
  const hLatLa = c.zHinge - z;
  const annT = Math.min(1, Math.max(0, (hLatLa - 0.08) / 0.27));
  const laWallHere = laWallT + 0.018 * shape * annT + (LA_WALL_CM - laWallT) * (1 - annT * annT * (3 - 2 * annT));
  // Restrict the basal effusion relief to the posterior LA (sFront > 0) where dPost meets dCorner/dLatWall,
  // avoiding anterior expansion behind the aortic root (preserving PLAX LA-AP).
  const postW = Math.min(1, Math.max(0, sFront / 0.8));
  let dPost: number;
  if (-sFront >= Math.max(dFreeLa, 0) + 0.6) dPost = dFreeLa + 0.6;
  else {
    const fp = laFootprintScale(bo);
    const pSilY = y - sPost * pn.y;
    const pSilZ = z - sPost * pn.z;
    const dSil = sdEllipsoid(
      x - sPost * pn.x,
      Math.max(pSilY, la.y),
      Math.min(pSilZ, czL),
      la.x,
      la.y,
      czL,
      lr.x * fp,
      lr.y * fp,
      rzL,
    );
    const shoulderSilhouette = dSil * (1 - 0.75 * compression * shoulder);
    const hingeFloor = z - (c.zHinge - 0.5 * LA_WALL_CM);
    // Round the posterolateral shoulder away from the tethered hinge.
    // The leaflet plane uses the basal margin as a physical landmark.
    const releaseK = effArch * smoothstep(1.2, 1.8, zAnn - z);
    const dPostA = releaseK > 0
      ? smax(smax(tPost, shoulderSilhouette, 0.55 * releaseK), Math.max(-sFront, hingeFloor), 0.46 * releaseK)
      : Math.max(tPost, -sFront, shoulderSilhouette, hingeFloor);
    // The dilated posterior wall expands away from the tethered mitral
    // hinge. Keep the floor at the groove and release it into the body.
    const apSpan = m.anatomy.la.apDiameterCm;
    // The inferolateral wall leaves the groove earlier than the septal
    // margin. Follow the posterolateral radius without widening the waist.
    const side = smoothstep(0.35, 0.85, ux);
    // The coronary sinus anchors the posteroseptal floor. Keep this part
    // of the wall off the ventricular base until marked transverse dilation
    // stretches the attachment too.
    const fixed = smoothstep(0, 0.4, -ux) * (1 - smoothstep(0.5, 1, dilation));
    const release = apSpan > 3.8 ? (1 - fixed) * smoothstep(0.4, 2.8 - 1.2 * side, hLatLa) : 1;
    const zPostCurve = Math.max(0, (czL - 0.35 * rzL - z) / rzL);
    const postUy = Math.min(0, uy);
    const floorZ = Math.max(0, (czL + 0.12 * rzL - z) / (1.12 * rzL));
    const floorGate = smoothstep(0.10, 0.48, floorZ) * (1 - 0.35 * smoothstep(4.1, 4.9, apSpan));
    const barrelZ = (z - czL) / Math.max(0.5, rzL);
    const barrelGate = smoothstep(0.35, 1.15, hLatLa) * (1 - 0.45 * smoothstep(4.1, 4.9, apSpan));
    const floorCurve =
      shape * 0.16 * lr.y * floorGate * (0.30 * ux * ux + 0.70 * floorZ * floorZ) +
      shape * 0.14 * lr.y * floorGate * ux * ux +
      shape * 0.14 * lr.y * barrelGate * barrelZ * barrelZ;
    const dPostFloor = LA_FLOOR_Y_CM - y + floorCurve + shape * 0.55 * (3.8 - apSpan) * release + effArch * (0.42 * zPostCurve * zPostCurve);
    const kPostFloor = 0.3 + (0.22 * shape + 0.08 * effArch) * floorGate +
      0.34 * releaseK;
    const kPostRoof = 0.5 + 0.18 * shape + 0.08 * effArch;
    const dPostMid = smax(dPostA, dPostFloor, kPostFloor);
    const dPostRoof = roofTop + rzL * (laFlatRoof ? 0.15 : 0.115 + effArch * (0.16 * ux * ux + 0.15 * uy * uy + 0.13 * postUy * postUy)) - z;
    dPost = smax(dPostMid, dPostRoof, kPostRoof);
    if (!m.atrialVolumeReference && !effAnalytic && dPost > 0) {
      // Restore unit SDF gradient outside the posterior cavity where clamped dSil and orthogonal smax corners compress |grad|.
      const h1 = Math.max(0, 1 - Math.abs(dPostA - dPostFloor) / kPostFloor);
      const w1 = 0.5 * h1;
      const g1 = Math.sqrt((1 - w1) * (1 - w1) + w1 * w1);
      const h2 = Math.max(0, 1 - Math.abs(dPostMid - dPostRoof) / kPostRoof);
      const w2 = 0.5 * h2;
      const g2 = Math.sqrt((1 - w2) * (1 - w2) + w2 * w2);
      const clampW = Math.max(
        Math.min(1, Math.max(0, (la.y - pSilY) / 0.3)),
        Math.min(1, Math.max(0, (pSilZ - czL) / 0.3)),
      );
      const silDom = Math.min(1, Math.max(0, (shoulderSilhouette - Math.max(tPost, -sFront) + 0.15) / 0.3));
      const gSil = 1 - (1 - Math.sqrt(Math.max(0.45, 1 - pn.x * pn.x))) * clampW * silDom;
      dPost /= Math.max(0.55, g1 * g2 * gSil);
    }
  }
  const raReach = Math.min(1, (RA_SEPTAL_RELEASE_CM * relL) / tIas);
  const frontRelGate = m.atrialVolumeReference
    ? 1
    : Math.max(
        Math.min(1, Math.max(0, (z - (A.avCenter.z - 0.2)) / 0.35)),
        Math.min(1, Math.max(0, (y - (A.avCenter.y - 0.9)) / 0.35)),
      );
  const holdShare = atSinuses && rootOuter < LA_ROOT_NEAR_CM ? raReach : frontRelGate;
  const frontClear = Math.min(
    rootClearFaceLine,
    xFace + (m.atrialVolumeReference ? RA_LA_MIN_CM : Math.min(tIas, RA_LA_MIN_CM)) * holdShare - x,
  );
  const faceKeep = rootClearFaceLine > 0 ? xFace - x : -1e3;
  // Trade some posterolateral fullness for an anterior shoulder where
  // the LA would otherwise end behind the outflow tract. Preserve the
  // mitral hinge, septal face, effusion compression and calibration fit.
  const antNeed = m.atrialVolumeReference
    ? 0
    : Math.min(1, Math.max(0, (A.avCenter.y + 0.22 - (la.y + lr.y)) / 0.5)) * domeFreedom;
  // Keep the existing ostial funnel where the appendage opens into
  // the vestibule. Let the shoulder expand smoothly without pinching an A2C notch.
  const vestibule = hp.laBooster * antNeed * shape * smoothstep(-LAA_OSTIUM_BLEND_CM, 0, dAppSmooth);
  const recoilLa = vestibule * (0.18 - 0.20 * (1.0 - bo)) * smoothstep(0.0, 0.8, hLatLa);
  const wLatLa = (czL - z) / rzL;
  const shelfT = Math.min(1, Math.max(0, (hLatLa - 0.08) / 0.62));
  const shelfRise = m.atrialVolumeReference ? 1 : shelfT * shelfT * (3 - 2 * shelfT);
  const latTopLa = LA_LATERAL_WALL_TOP;
  // A broad equator rolls into the dome. The annular insertion and
  // the fixed septal and venous landmarks keep their original positions.
  const waist = effArch * smoothstep(0.2, 1.15, hLatLa);
  const arcRoll = waist * (0.18 + 0.31 * dilationLoad * equator - 0.33 * wLatLa * wLatLa + (-0.1 + 0.2 * recoil * compactLa + 0.23 * smoothstep(1.92, 2.48, lr.x)) * equator * equator);
  const dLatWall = Math.max(
    laLateralWallSdf(
      x,
      y,
      hLatLa + (LA_WALL_CM - laWallT),
      wLatLa,
      la.x,
      mvA.cx + mvA.R + LA_LATERAL_HINGE_CM * shelfRise + arcRoll - 0.7 * recoilLa * smoothstep(0.1, 1.2, -y) +
        shoulderShare * domeFreedom * atrialShoulderOffset(wLatLa, hLatLa),
      mvA.cy + LA_LATERAL_WALL_AHEAD_CM + recoilLa,
      LA_LATERAL_WALL_HOLD + 0.09 * shape * span - 0.08 * waist,
      latTopLa,
      LA_LATERAL_WALL_FRONT_CM +
        (m.atrialVolumeReference ? 0 : LA_LATERAL_WALL_FRONT_FREE_CM * domeFreedom) - recoilLa,
    ),
    czL - latTopLa * rzL - z,
  );
  // The anterolateral chamber wraps around the sinus wall. Tether its
  // centre to the anterior mitral hinge as the reservoir empties, so it
  // stays in continuity with the body during ejection. Keep the actual
  // sinuses and ascending aorta clear, including at maximum root motion.
  let dAntLa = 1e3;
  if (antNeed > 0.05) {
    const antBo = Math.min(1.06, Math.max(0.45, bo));
    // Preserve full A5C anterolateral LA vestibule while clipping runaway lateral (SC-4C pouch)
    // and anterior (A2C second lobule) overhang smoothly within the anatomical LA envelope.
    const antCx = mvA.cx + mvA.R + 0.34 - 0.26 * vestibule;
    const antRx = (Math.min(0.46, Math.max(0.42, 0.23 * lr.x)) + 0.76 * vestibule) * antBo;
    const antBackY = Math.min(
      la.y + lr.y * Math.min(1, bo) + 0.12,
      Math.min(la.y + lr.y - 0.05, A.avCenter.y - 0.65),
    );
    const antSpanY = Math.max(0, A.avCenter.y + 0.25 - antBackY) * domeFreedom;
    const antRy = (Math.min(0.54, 0.5 * antSpanY) + 0.21 * vestibule) * antBo;
    const antCy = antBackY + antRy + vestibule * (hp.laBooster - antBackY - antRy);
    const antCz = czL + (0.12 - 0.08 * vestibule) * rzL;
    const antRz = Math.min(0.84, 0.45 * rzL) + 0.70 * vestibule;
    const dAntClip = Math.max(
      z - (c.zHinge - 0.45),
      czL - (0.26 + 0.50 * vestibule) * rzL - z,
      x - (mvA.cx + mvA.R + 0.56),
    );
    dAntLa = smax(
      sdEllipsoid(x, y, z, antCx, antCy, antCz, antRx, antRy, antRz),
      dAntClip,
      0.16,
    );
    const dRootAntClear = Math.max(
      c.rootT >= -0.6 && c.rootT <= LA_ROOT_TOP_CM + 1.5
        ? LA_WALL_CM + LA_ROOT_GAP_CM - rootOuter
        : -1e3,
      LA_WALL_CM + LA_ROOT_GAP_CM - c.aaOuter,
    );
    if (dRootAntClear > -2) dAntLa = smax(dAntLa, dRootAntClear, 0.2);
  }
  // When the compressed LA contracts/empties below end-systolic size (bo < 1.05), widen the posterior
  // dLatWall↔dPost blend so PLAX never pinches into a detached lower cavity/LaWall spur while keeping
  // the end-systolic envelope (ParietalSac and PLAX LA-AP) completely unchanged.
  const shrinkW = Math.min(1, Math.max(0, (1.05 - bo) / 0.07));
  const postBlend = (0.45 + 1.65 * shrinkW) * postW;
  const latRoofFade = Math.min(1, Math.max(0, (z - (czL - 0.45 * rzL)) / (0.4 * rzL)));
  const latOrganic =
    m.atrialVolumeReference || effAnalytic
      ? 0
      : 0.12 * Math.min(1, Math.max(0, (c.zHinge - z - 0.3) / 0.4)) * latRoofFade;
  const lateralBlend =
    laLateralWallBlend(c.zHinge - z) +
    latOrganic +
    (effAnalytic
      ? compression * Math.max(postBlend + (1.1 - Math.min(1.1, postBlend)) * shoulder, postBlend)
      : 1.1 * compression * shoulder);
  // The posterior reservoir takes up less of the chamber as the
  // vestibule opens. Right-sided loading already lifts its dome.
  const transfer = vestibule * (0.135 + 0.09 * (1.0 - bo) + (0.05 * overload - 0.025) * hp.state.contraction) * smoothstep(0.5, 1.25, -y)
    * smoothstep(0.55, 1.15, hLatLa) * smoothstep(1.5, 1.8, x - xFace);
  const dBodyPost = smin(smin(dFreeLa, dPost, 0.6), dLatWall, lateralBlend) + transfer;
  // Round the lateral corner only. Beside the septum a wider union would push the
  // vestibule under the fossa and thicken its echo against the limbus.
  const cornerK = effAnalytic ? 0.45 * compression * postW : m.atrialVolumeReference ? 0
    : 0.12 + 0.27 * waist * smoothstep(-0.3, 0.85, x - xFace);
  const dBodyCorner = cornerK > 0 ? smin(dBodyPost, dCorner, cornerK) : Math.min(dBodyPost, dCorner);
  const dLaPreRoof = Math.min(dBodyCorner, dFossaLa, dFlat);
  const dLaRoof = smax(dLaPreRoof, dome, roofBlend);
  const postClipK = m.atrialVolumeReference || effAnalytic ? 0 : (fine ? 0.68 - 0.10 * dilation + 0.26 * rounding * (1.0 - dilation) - 0.24 * recoil * compactLa : 0.24 - 0.11 * dilation);
  const dLaClip = postClipK > 0 ? smax(dLaRoof, tPost, postClipK) : Math.max(dLaRoof, tPost);
  const dLaBodyBase = Math.max(dLaClip, frontClear, faceKeep);
  const dAntLaClear = antNeed > 0.05 ? Math.max(dAntLa, frontClear, faceKeep) : 1e3;
  const antBlend = fine && !effAnalytic ? 0.54 : 0.14;
  const dLaBody = antNeed > 0.05 ? smin(dLaBodyBase, dAntLaClear, antBlend) : dLaBodyBase;
  // Dilation moves the ostium with the chamber but does not widen its
  // fillet. A radius that grows with the atrium carries appendage lumen
  // into the A5C section and pulls that cut onto the anterior leaflet.
  const laaBlend = m.atrialVolumeReference || effAnalytic ? 0 : (fine ? 1.0 : LAA_OSTIUM_BLEND_CM);
  const dLaBodyApp = laaBlend > 0 ? smin(dLaBody, dAppSmooth, laaBlend) : dLaBody;
  const hRoofG =
    m.atrialVolumeReference || effAnalytic
      ? 0
      : Math.max(0, 1 - Math.abs(dLaPreRoof - dome) / Math.max(1e-4, roofBlend));
  const wRoofG = 0.5 * hRoofG;
  const gRoof = Math.sqrt((1 - wRoofG) * (1 - wRoofG) + wRoofG * wRoofG);
  // At the vestibule the lateral and anterior faces meet obliquely.
  // Normalize the smooth union as for the roof, including the outer sheet.
  const antWeight = fine && antNeed > 0.05
    ? Math.min(1, Math.max(0, 0.5 + (dLaBodyBase - dAntLaClear) / (2 * antBlend))) : 0;
  const outerGradient = antWeight > 0
    ? Math.hypot(gRoof * (1 - antWeight), antWeight) : gRoof;
  c.laEpi = Math.min(c.laEpi, dLaBody - (fine && !effAnalytic ? laWallHere * outerGradient : LA_WALL_CM));
  const laTouch = Math.min(
    Math.max(dCrossLa + retroZ * (dCrossLaFull - dCrossLa), faceOff - LA_TOUCH_CM),
    Math.max(dCrossRef, zRef - z, z - zHingeHere, cornerOff - LA_TOUCH_CM, rootClearFace),
    Math.max(dCrossLaFull, (fo - FOSSA_REACH) * 0.6),
  );
  const nearLa =
    laTouch < 0 ||
    (rootClearFace < 0 &&
      sdEllipsoid(xIas, y, z, la.x, la.y, czL, lr.x * bo, lr.y * bo, rzL) < 0.45);
  const sepBlend = m.atrialVolumeReference ? 0.3 : 0.18;
  const dBodyPostSep = smax(dBodyPost, xFace - x, sepBlend);
  const dBodySepCorner =
    cornerK > 0 ? smin(dBodyPostSep, dCorner, cornerK) : Math.min(dBodyPostSep, dCorner);
  const dLaSepRoof = smax(Math.min(dBodySepCorner, dFossaLa, dFlat), dome, roofBlend);
  const dLaSepClip = postClipK > 0 ? smax(dLaSepRoof, tPost, postClipK) : Math.max(dLaSepRoof, tPost);
  const dBase = Math.max(dLaSepClip, frontClear, faceKeep);
  const d = antNeed > 0.05 ? smin(dBase, dAntLaClear, antBlend) : dBase;
  const dLaApp = laaBlend > 0 ? smin(d, dAppSmooth, laaBlend) : d;
  c.laCav = d;
  const nearRoot = atSinuses && rootOuter < LA_ROOT_NEAR_CM;
  const nearLaBody = nearLa || (nearRoot && x <= xFace && d < tIas + LA_TOUCH_CM);
  if (!query && (d < 0 || (laaBlend > 0 && dLaApp < 0 && dAppSmooth >= 0))) {
    setSample(
      out,
      Tissue.Blood,
      // Match the 3 mm interior band of the contiguous mitral blood
      // column in classifyLeftVentricle. Keep the true surface distance.
      fine ? Math.max(-0.3, d < 0 ? d : dLaApp) : (d < 0 ? d : dLaApp),
      (x - la.x) / lr.x,
      (y - la.y) / lr.y,
      (z - czL) / rzL,
      x,
      y,
      z,
      0,
      Structure.LaCavity,
    );
    return true;
  }
  // the coronary sinus, which the pericardial sac wraps with the atrium (decision 321)
  const dCs = coronarySinusDistance(c, x, y, z);
  c.laEpi = Math.min(c.laEpi, dCs - CS_WALL_CM);
  // The left inferior vein crosses the posterior AV groove. Reflect the
  // visceral sheet onto its proximal sleeve where the curved wall recedes,
  // leaving the distal hilar segment outside the sac. Vein index 3.
  if (fine) {
    const g = c.veinSeg;
    const sleeve = sdCapsule(
      x, y, z, g[18]!, g[19]!, g[20]!,
      g[18]! + 0.7 * (g[21]! - g[18]!),
      g[19]! + 0.7 * (g[22]! - g[19]!),
      g[20]! + 0.7 * (g[23]! - g[20]!),
      PV_RADIUS + PV_WALL_CM,
    );
    c.laEpi = smin(c.laEpi, sleeve, PV_OSTIUM_FLARE_CM);
  }
  // not across the mouths of the pulmonary veins and the appendage (decision 320)
  const laaWallCut = fine && !effAnalytic ? laaBlend : LAA_OSTIUM_WALL_CUTOFF_CM;
  const dLaWallBase =
    laaBlend > 0 && dLaBody < laaWallCut && dAppSmooth >= 0
      ? Math.max(0, dLaBodyApp)
      : dLaBodyBase;
  const dLaWallRaw =
    laaBlend > 0 && dLaBody < laaWallCut && dAppSmooth >= 0
      ? dLaWallBase
      : antNeed > 0.05
        ? Math.min(dLaWallBase, Math.max(0, dLaBody))
        : dLaWallBase;
  const dLaWallSdf = !m.atrialVolumeReference && dLaWallRaw > 0 ? dLaWallRaw / outerGradient : dLaWallRaw;
  const dMedLaWall = !m.atrialVolumeReference && d > 0 ? d / gRoof : d;
  if (query === Surface.Left || query === Surface.Medial) {
    const depth = query === Surface.Left ? dLaWallSdf : dMedLaWall;
    out.sdf = face < 0 ? -depth : depth - laWallHere;
    return false;
  }
  if (!query && dLaWallSdf < laWallHere && x > xFace && leftAtrialMouthLumen(c, x, y, z, la, lr, bo, veinZ) >= 0) {
    c.atrialFace = dLaWallSdf < laWallHere - dLaWallSdf ? -Surface.Left : Surface.Left;
    let lnx = (x - la.x) / lr.x;
    let lny = (y - la.y) / lr.y;
    let lnz = (z - czL) / rzL;
    const lnl = Math.hypot(lnx, lny, lnz);
    if (lnl > 1e-6) {
      lnx /= lnl;
      lny /= lnl;
      lnz /= lnl;
    }
    const wRoof = Math.max(0, Math.min(1, 1 - (dLaWallSdf - dome) / 0.06));
    lnx *= 1 - wRoof;
    lny *= 1 - wRoof;
    lnz = lnz * (1 - wRoof) - wRoof;
    const wPost = Math.max(0, Math.min(1, 1 - (dLaWallSdf - tPost) / 0.06));
    lnx = lnx * (1 - wPost) + pn.x * wPost;
    lny = lny * (1 - wPost) + pn.y * wPost;
    lnz = lnz * (1 - wPost) + pn.z * wPost;
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(dLaWallSdf, laWallHere - dLaWallSdf),
      lnx,
      lny,
      lnz,
      x,
      y,
      z,
      0,
      Structure.LaWall,
    );
    const wFree =
      Math.max(0, Math.min(1, 1 - Math.abs(dFreeLa - dLaWallSdf) / 0.15)) * (1 - Math.max(wPost, wRoof));
    const laMatScale = 1 + (boL - 1) * wFree;
    laWallMaterial(c, laMatScale, zTop, zBottom);
    return true;
  }
  // RA: rounder, flattened against the septum and posteriorly
  const xRaFace = xFace - tIas;
  // Trade longitudinal shortening for AP depth during emptying. The full
  // reservoir recovers its roof beside the septum unless either atrium
  // remains distended. Preserve the caval and annular attachments.
  const crowded = hp.state.contraction * Math.max(dilation, overload);
  // The posteromedial floor remains tethered at the caval inflow. Moving
  // it with the free shoulder would pull the liver off the RA at end-diastole.
  const tether = smoothstep(0, 0.8 * rr.x, x - ra.x) * smoothstep(0, 0.8 * rr.y, ra.y - y);
  const mobile = recoil * (1 - tether);
  const compact = (0.30 + 0.05 * compactLa) * mobile +
    shape * (0.16 * crowded + (0.26 + 0.47 * dilation) * empty) * (1 - 0.75 * overload);
  const zTopR = cavalRoof + compact;
  const aspect = 1 + 0.08 * recoil + shape * (0.04 * crowded + 0.22 * empty +
    0.14 * (1 - overload) * smoothstep(0.45, 0.85, hp.state.contraction) +
    (0.055 + 0.31 * empty) * dilation - (0.04 + 0.05 * empty) * overload);
  // The pressure wave also flattens the anterolateral body. A
  // displacement in x alone misses oblique cuts through the free wall.
  const raDepth = rr.y * boR * aspect * (1 - (fine ? 0.41 * hp.raCollapse * smoothstep(0, 1.5, z - zTopR) : 0));
  const tvOff = skirtOffsetAt(V.tv, x, y, !m.atrialVolumeReference);
  const zBotR = A.tvCenter.z + hp.tvZ + tvOff + 0.03;
  const czR = (zTopR + zBotR) / 2,
    rzR = (zBotR - zTopR) / 2;
  // A finite-width indentation between the caval and tricuspid
  // attachments. Keep its peak off the annulus as the atrium empties.
  const buckle = fine ? hp.raCollapse : 0;
  const lateralR = (ra.x - x) / rr.x * (fine ? 1.22 : 1);
  const indent = raFreeWallDisplacement(
    hp.raCollapse + 2.65 * buckle, lateralR,
    (y - ra.y) / (1.2 * rr.y), (z - czR) / rzR * (fine ? 1.66 : 1),
  );
  const freeX = x + 0.20 * mobile * smoothstep(0, rzR, zBotR - z) -
    (m.atrialVolumeReference ? 1.65 / 2.05 : 1) * indent;
  // Ease the posterior caval floor into the atrial body at both poles.
  const raLevel = (z - czR) / rzR;
  const raBend = effArch * raDepth * (0.30 * raLevel * raLevel + 0.018);
  const dEllRa = sdEllipsoid(freeX, y, z, ra.x, ra.y, czR, rr.x * boR, raDepth, rzR);
  let dFreeRa = smax(dEllRa, ra.y - 0.8 * raDepth - y + raBend, fine ? 0.78 : 0.6);
  // the lateral wall rises from the lateral tricuspid hinge as the left atrium's does from the mitral one (decision 367)
  {
    const tvLat =
      V.tv.cx - V.tv.R - (m.atrialVolumeReference ? RA_LATERAL_HINGE_REF_CM : RA_LATERAL_HINGE_CM);
    const hR = zBotR - z;
    const wLatR = (czR - z) / rzR;
    const yArc = m.atrialVolumeReference ? V.tv.cy : V.tv.cy - 0.35;
    const latTopRa = RA_LATERAL_WALL_TOP;
    const dLatR = smax(
      laLateralWallSdf(
        -freeX,
        y,
        hR,
        wLatR,
        -ra.x,
        -tvLat + (fine ? domeFreedom * atrialShoulderOffset(wLatR, hR) : 0),
        yArc,
        RA_LATERAL_WALL_HOLD,
        latTopRa,
        0,
      ),
      czR - latTopRa * rzR - z,
      fine ? 0.42 : 0.001,
    );
    const blend = laLateralWallBlend(hR) + 0.13 * effArch * smoothstep(0.15, 0.90, hR);
    const body = dFreeRa;
    dFreeRa = smin(body, dLatR, blend);
    c.raBody = dFreeRa;
    // The invagination stretches material coordinates across the thin
    // return. Divide exterior clearance by the lateral derivative of
    // freeX so the moving sac and the echo share one wall thickness.
    if (fine && indent > 0 && lateralR < 0.72 && dFreeRa > 0) {
      const u = lateralR / 0.72;
      const slope = 6 * (1 - u) / (u * (3 - 2 * u));
      c.raBody = dFreeRa / (1 + indent * slope * 1.22 / (0.72 * rr.x));
    }
    // The return from the tricuspid hinge measures lateral clearance. At ED
    // its steep cubic taper can squeeze the wall and sac into a single sample.
    // Project only the exterior distance onto the normal, weighting the slope
    // by the lateral face's share of the smooth union and its rounded corners.
    const arcDistance = LA_LATERAL_WALL_HALF_AP_CM - Math.abs(y - yArc);
    if (fine && !effAnalytic && dFreeRa > 0 && arcDistance > 0 && dLatR < body + blend) {
      const span = latTopRa - RA_LATERAL_WALL_HOLD;
      const u = Math.min(1, Math.max(0, (wLatR - RA_LATERAL_WALL_HOLD) / span));
      const side = smoothstep(0, LA_LATERAL_WALL_ROUND_CM, arcDistance);
      const share = Math.min(1, 0.5 + (body - dLatR) / (2 * blend));
      const slope = 6 * u * (1 - u) * (ra.x - tvLat) * side * share / (span * rzR);
      c.raBody = dFreeRa / Math.sqrt(1 + slope * slope);
    }
  }
  // the anteromedial atrium beside the right side of the aortic root (decision 218)
  {
    const av = A.avCenter;
    const f = RA_ANTEROMEDIAL_FROM,
      t = RA_ANTEROMEDIAL_TO;
    const dAm = sdCapsule(
      x,
      y,
      z,
      ra.x + f[0],
      ra.y + f[1],
      ra.z + f[2],
      av.x + t[0],
      av.y + t[1],
      av.z + zAnn * ROOT_EXCURSION + t[2],
      RA_ANTEROMEDIAL_R_CM * boR,
    );
    dFreeRa = smin(dFreeRa, dAm, RA_ANTEROMEDIAL_BLEND_CM);
    const m2 = RA_MEMBRANOUS_TO;
    const zr = zAnn * ROOT_EXCURSION;
    let dMs = sdCapsule(
      x,
      y,
      z,
      av.x + t[0],
      av.y + t[1],
      av.z + zr + t[2],
      av.x + m2[0],
      av.y + m2[1],
      av.z + zr + m2[2],
      RA_MEMBRANOUS_R_CM * boR,
    );
    dMs = smax(dMs, z - zBotR, 0.1);
    dMs = smax(dMs, -Math.max(c.dEllR - c.wallT - 0.05, zAnn - 0.25 - z), 0.1);
    dFreeRa = smin(dFreeRa, dMs, 0.3);
  }
  const zTvAnn = A.tvCenter.z + hp.tvZ + tvOff;
  const raWallT = m.atrialVolumeReference ? RA_WALL_CM : RA_WALL_ANALYTIC_CM;
  // Smoothly taper RA wall from RA_WALL_CM at the tricuspid annular insertion (hRaAnn <= 0.08 cm)
  // to sleek raWallT (0.16 cm) by hRaAnn = 0.35 cm, matching laWallHere so basal TV-RV junctions
  // & A4C TAPSE stay watertight while the entire RA free wall and vestibule thin uniformly.
  const hRaAnn = zTvAnn - z;
  const raAnnT = Math.min(1, Math.max(0, (hRaAnn - 0.08) / 0.27));
  const raWallHere = raWallT + 0.032 * shape * raAnnT + (RA_WALL_CM - raWallT) * (1 - raAnnT * raAnnT * (3 - 2 * raAnnT));
  const raaWallT = m.atrialVolumeReference ? LAA_WALL_CM : RA_WALL_ANALYTIC_CM;
  const colX = m.atrialVolumeReference
    ? x
    : x + (freeX - x) * Math.min(1, Math.max(0, (zTvAnn - z) / Math.max(0.5, zTvAnn - czR)));
  const oxT = colX - V.tv.cx,
    oyT = y - V.tv.cy;
  const rhoCol = Math.hypot(oxT, oyT);
  // A point on the mathematical ring belongs to the wall on both
  // backends. Roundoff in hypot versus length can flip its sign.
  const clearance = rhoCol - V.tv.R / skirtWarpScale(V.tv, oxT, oyT);
  const ring = Math.abs(clearance) < 1e-6 ? 0 : clearance;
  // Carry the full tricuspid opening at the hinge and blend into the body
  // before the vestibule ends, avoiding a horizontal lip at the equator.
  const rise = Math.min(1, Math.max(0, hRaAnn / Math.max(0.5, zTvAnn - czR)));
  const dOrifice = ring + shape * rise * rise * Math.max(0, dFreeRa - ring);
  const dColumn = Math.max(dOrifice, czR - z);
  c.raColumn = Math.max(dColumn, z - zTvAnn);
  const boA = appendageScale(hp.laBooster, A.raReservoir, hp.state.contraction);
  const dRaa = Math.max(
    smax(rightAppendageDistance(c, boA, x, y, z), z - (zBotR - RAA_ABOVE_FLOOR_CM), 0.2),
    LAA_WALL_CM - c.aaOuter,
    c.rootT > -90 ? LAA_WALL_CM - rootOuter : -1e3,
  );
  c.raaEpi = dRaa - LAA_WALL_CM;
  if (query === Surface.Column || query === Surface.RightAppendage) {
    const depth = query === Surface.Column ? dColumn : dRaa;
    out.sdf = face < 0 ? -depth : depth - (query === Surface.Column ? raWallHere : raaWallT);
    return false;
  }
  const svc = svcDistance(A, x, y, z);
  const rIvc = cavalRadius(c);
  const dIvc = ivcDistance(A, hp.ivcWallCollapse, x, y, z, Boolean(m.atrialVolumeReference), m.calibratingChambers, rIvc);
  // where the atrium borders the septal crest it takes the thickness the crest gave up (decision 223)
  if (c.crestLoss > 0) {
    const dEpi = c.dEllR - c.wallT;
    const w =
      Math.min(1, Math.max(0, dEpi / 0.05)) *
      Math.min(1, Math.max(0, 1 - dEpi / RA_CREST_REACH_CM));
    dFreeRa -= c.crestLoss * w;
  }
  let dSleeve = 1e3;
  let dSleeveWall = 1e3;
  if (hp.tvZ > 0.05) {
    // Exact pre-check of crescent span `u`, sleeve floor bounds, and radial collar BEFORE calling rvRadii.
    const azN = c.az < 0 ? c.az + 2 * Math.PI : c.az;
    const uPre = (azN - A.rvAzA) / (A.rvAzP - A.rvAzA);
    if (uPre > 0 && uPre < 1) {
      const rhoT = Math.hypot(x - V.tv.cx, y - V.tv.cy);
      const tvAtt = m.atrialVolumeReference ? 1 : Math.min(1, rhoT / Math.max(0.1, 0.35 * V.tv.R));
      const tvOffEd =
        tvOff - (V.tv.lift + (rhoT > 1e-6 ? (V.tv.tiltC * (x - V.tv.cx)) / rhoT : V.tv.tiltC)) * tvAtt;
      const zFloorEd = rvFloorZ(A.tvCenter.z, 0, 0, uPre, tvOffEd);
      const zFloorEs = rvFloorZ(A.tvCenter.z, hp.tvZ, hp.pvZ, uPre, tvOff);
      const dSleeveRadial =
        rhoT * skirtWarpScale(V.tv, x - V.tv.cx, y - V.tv.cy) - (V.tv.R + RA_SLEEVE_MARGIN_CM);
      const dSleeveFloor = Math.max(zFloorEd - z, z - zFloorEs, dSleeveRadial);
      // Since dSleeve >= dSleeveFloor, if dSleeveFloor already exceeds every competing RA/epicardial
      // distance plus wall margin, dSleeve cannot affect dFreeRa, dFreeRaWall, or rightAtrialEpi.
      const sleeveCutoff = Math.max(dFreeRa, c.raBody, c.raColumn, c.raaEpi + 0.4) + 0.5;
      if (dSleeveFloor <= sleeveCutoff) {
        const rad = c.sleeveRad;
        rvRadii(m, A, hp.prof, hp.thickK, zAnn, hp.lengthNow, 0, 0, hp.septalShiftCm, 0, c.az, z, rad);
        const r = Math.hypot(x, y);
        dSleeve = Math.max(
          rad[0]! + 0.1 - r,
          r - (rad[2]! - m.anatomy.rv.freeWallThicknessCm),
          dSleeveFloor,
        );
        if (!m.atrialVolumeReference) {
          // Taper only the anterior vacated-annulus sleeve (y > V.tv.cy + 0.5) smoothly from dFreeRa at
          // z = zFloorEd so it never projects a detached 9 o'clock wing/island in PSAX-AV while leaving
          // the lateral tricuspid annulus (A4C TAPSE, including dilated PH) 100% untouched & watertight.
          const antF =
            Math.min(1, Math.max(0, (y - (V.tv.cy + 0.8)) / 0.5)) *
            Math.min(1, Math.max(0, (0.45 - z) / 0.25));
          if (antF > 0) {
            const dClip = dFreeRa - Math.max(0, z - zFloorEd);
            if (dClip > dSleeve) dSleeve += antF * (dClip - dSleeve);
          }
        }
        // Wrap the lateral return of the sleeve past its basal edge. Keep
        // the anterior roof clear where the outflow tract crosses the hinge.
        if (
          z >= zFloorEd ||
          (fine && x < V.tv.cx && z >= zFloorEd - raWallHere) ||
          (effAnalytic && dFreeRa >= raWallHere && y <= V.tv.cy - 0.5)
        ) {
          dSleeveWall = dSleeve;
        }
      }
    }
  }
  c.raSleeve = dSleeve;
  const dFreeRaNoSleeve = dFreeRa;
  dFreeRa = Math.min(dFreeRa, dSleeve);
  const rVeinDist = rightVeinDistance(c, x, y, z);
  const rightVeinClear = Math.min(
    RA_RIGHT_VEIN_CLEARANCE_CM - rVeinDist,
    (fo - FOSSA_REACH) * 0.6,
  );
  dFreeRa = smax(dFreeRa, rightVeinClear, 0.2);
  // Keep dSleeve's lateral wall and apical annular edge watertight for z >= zFloorEd while excluding its
  // horizontal basal roof cap (z < zFloorEd), eliminating the 9 o'clock PSAX-AV wing and stationary basal-roof
  // echo without shifting the end-systolic lateral tricuspid annulus in A4C TAPSE.
  const dFreeRaWall = m.atrialVolumeReference
    ? dFreeRa
    : smax(Math.min(dFreeRaNoSleeve, c.raBody, dSleeveWall), rightVeinClear, 0.2);
  const sepLaClearRaw = Math.min(1, Math.max(0, (dLaBody - 0.05) / 0.35));
  const sepLaClear = sepLaClearRaw * sepLaClearRaw * (3 - 2 * sepLaClearRaw);
  const sepReleaseGate = m.atrialVolumeReference
    ? 1
    : Math.max(
        Math.min(1, Math.max(0, (z - (A.avCenter.z - 0.2)) / 0.35)),
        Math.min(1, Math.max(0, (y - (A.avCenter.y - 0.9)) / 0.35)),
      ) * sepLaClear;
  const septumPlane = x - xRaFace - RA_SEPTAL_RELEASE_CM * relL * sepReleaseGate;
  const uR = (y - ra.y) / raDepth,
    wR = (z - czR) / rzR;
  const xRaGapRef = m.atrialVolumeReference ? xRaFace : xFace - IAS_MUSCULAR_ANALYTIC_CM;
  const gapR = xRaGapRef - (ra.x + rr.x * boR * Math.sqrt(Math.max(0, 1 - uR * uR - wR * wR)));
  const dCrossRa = smax(
    sdEllipsoid(ra.x, y, z, ra.x, ra.y, czR, rr.x * boR, raDepth, rzR),
    ra.y - 0.8 * raDepth - y + raBend,
    0.6,
  );
  // In A5C behind the aortic root (z < avCenter.z - 0.45, matching nearRaSept's z < avCenter.z - 0.4),
  // LA is pushed right of xFace so laTouch turns positive; keep RA smoothly flush against the interatrial
  // septum using purely continuous heart-frame bounds so AD has a crisp septal boundary with zero leaks.
  const raSepBox = Math.max(
    dCrossRa,
    y - (A.avCenter.y - 1.15),
    ra.y - 0.55 * rr.y - y,
    z - (A.avCenter.z - 0.45),
  );
  const raSepTouch = m.atrialVolumeReference ? laTouch : Math.min(laTouch, raSepBox);
  const dMedRa = x - (xRaFace - laMedialFaceOffset(gapR, LA_SEPTAL_FLAT_CM));
  const dFlatRa = Math.max(dMedRa, ra.x - x, dCrossRa, raSepTouch, rightVeinClear);
  const raLaMin = Math.min(tIas, RA_LA_MIN_CM);
  const dR = Math.max(Math.min(smax(dFreeRa, septumPlane, sepBlend), dFlatRa), raLaMin - c.laCav);
  const iasZMax = m.atrialVolumeReference ? zAnn + 0.4 : Math.max(zAnn + 0.4, zTvAnn + 0.15);
  const raEllIas = sdEllipsoid(
    m.atrialVolumeReference ? xIas : xRaFace,
    y,
    z,
    ra.x,
    ra.y,
    czR,
    rr.x * boR,
    raDepth,
    rzR,
  );
  const phIasReach = fine ? overload : 0;
  const raNearForIas =
    raEllIas < (fine ? 0.55 + 0.20 * phIasReach : 0.45) ||
    dFreeRa < 0.28 + 0.16 * phIasReach ||
    dFlatRa < 0.25 + 0.12 * phIasReach;
  const nearRaSept =
    !m.atrialVolumeReference &&
    z < iasZMax &&
    raNearForIas &&
    (relL < 0.5 || z < A.avCenter.z - 0.4);
  // Where the caval mouth replaces the right atrial body at the roof,
  // carry the muscular rim up to that junction while it still abuts LA.
  // Terminate the rim at the right pulmonary vein sleeve.
  const atCavalRim = fine && svc < RA_WALL_CM && z >= cavalRoof && rVeinDist > 0;
  const iasLaAllowed = nearLaBody && (m.atrialVolumeReference || raNearForIas || nearRoot || atCavalRim);
  const inSeptum = x <= xFace && x >= xFace - tIas && (iasLaAllowed || nearRaSept);
  const dRaWithRaa = m.atrialVolumeReference ? dR : smin(dR, dRaa, 0.22);
  // The posterior caval orifice is bounded anteriorly by the atrial
  // rim and laterally by the right atrial wall beside the caval bend.
  const cavalRim = smax(y - ra.y + 0.66, Math.min(A.svcM.x - x - 0.54, svc + 0.4), 0.18);
  const dSvcMouth = Math.max(svc, cavalRim, PV_SVC_CLEARANCE_CM - rVeinDist);
  // Round the inner corner where the inferior caval wall enters the atrium.
  // The fillet belongs to the vein, keeping the annular trace and RA volume
  // independent of the caval diameter and respiratory collapse.
  if (fine && !query && !inSeptum && dR >= 0 && dIvc >= 0 && dIvc < 0.82 && dRaa >= 0 && c.laCav > raLaMin) {
    const mouth = smin(dR, dIvc, 0.82);
    if (mouth < 0) {
      setSample(out, Tissue.Blood, mouth, (x - ra.x) / rr.x, (y - ra.y) / rr.y, (z - czR) / rzR,
        x, y, z, 0, Structure.Ivc);
      return true;
    }
  }
  // Round the inner roof corner where the superior caval wall enters the atrium.
  // The fillet belongs to the vein so RA cavity volume remains unchanged.
  if (
    fine &&
    !query &&
    !inSeptum &&
    dR >= 0 &&
    dSvcMouth >= 0 &&
    dSvcMouth < SVC_ROOF_FILLET_CM &&
    dRaa >= 0 &&
    c.laCav > raLaMin &&
    septumPlane < 0
  ) {
    const mouth = svcRoofLumenFillet(dR, dSvcMouth);
    if (mouth < 0) {
      setSample(out, Tissue.Blood, mouth, (x - ra.x) / rr.x, (y - ra.y) / rr.y, (z - czR) / rzR,
        x, y, z, 0, Structure.Svc);
      return true;
    }
  }
  if (!query && (dR < 0 || (!m.atrialVolumeReference && dRaWithRaa < 0 && dRaa >= 0 && c.laCav > raLaMin)) && !inSeptum) {
    if (!m.atrialVolumeReference) {
      const dEust = eustachianValveDistance(A, rIvc, x, y, z);
      if (dEust < 0) {
        setSample(out, Tissue.Valve, dEust, EUST_VALVE_OUT[0]!, EUST_VALVE_OUT[1]!, EUST_VALVE_OUT[2]!, x, y, z, 0, Structure.RaWall);
        out.membraneCm = EUST_VALVE_OUT[3]!;
        return true;
      }
    }
    setSample(
      out,
      Tissue.Blood,
      dR < 0 ? dR : dRaWithRaa,
      (x - ra.x) / rr.x,
      (y - ra.y) / rr.y,
      (z - czR) / rzR,
      x,
      y,
      z,
      0,
      Structure.RaCavity,
    );
    return true;
  }
  // Normalize only the medial-face term inside the cubic septal taper (tGapR in [0, 1]) where
  // |grad(laMedialFaceOffset)| peaks, leaving all other faces (dCrossRa, raSepTouch, rightVeinClear)
  // strictly unit-gradient so posterior RaWall stays thin (<= 0.22 cm) with zero pericardial protrusion.
  const tGapR = m.atrialVolumeReference
    ? 0
    : Math.min(1, Math.max(0, (gapR - LA_SEPTAL_FLAT_CM) / LA_SEPTAL_TAPER_CM));
  let medGrad = 1 + 12 * tGapR * (1 - tGapR);
  // Near the caval roof the elliptical chord also shortens steeply.
  // Bound the change in the medial face over the inner 1.2 mm of the
  // rim so it never collapses to a subpixel membrane beside the septum.
  if (fine && wR < -0.55 && gapR > LA_SEPTAL_FLAT_CM) {
    const wIn = wR + 0.12 * smoothstep(0.55, 0.82, -wR) / rzR;
    const gapIn = xRaGapRef - (ra.x + rr.x * boR * Math.sqrt(Math.max(0, 1 - uR * uR - wIn * wIn)));
    const innerFace = xRaFace - laMedialFaceOffset(gapIn, LA_SEPTAL_FLAT_CM);
    medGrad = Math.max(medGrad, (dMedRa - (x - innerFace)) / raWallHere);
  }
  const raSepTouchWall =
    !m.atrialVolumeReference && !effAnalytic && raSepTouch > 0 ? raSepTouch * 0.45 : raSepTouch;
  const dFlatRaWall = Math.max(dMedRa / medGrad, ra.x - x, dCrossRa, raSepTouchWall, rightVeinClear);
  if (!m.atrialVolumeReference) {
    // The sac spans the interatrial groove beyond the muscular wall.
    // Keep the tapered medial distance continuous up to the LA face so
    // the pericardial blend does not drop out at the RA wall thickness.
    if (fine) c.raBody = Math.min(c.raBody, Math.max(x - xFace, dFlatRaWall));
    else if (dFlatRaWall < RA_WALL_CM) c.raBody = Math.min(c.raBody, dFlatRaWall);
    if (dFreeRaNoSleeve < RA_WALL_CM) c.raBody = Math.min(c.raBody, dFreeRaNoSleeve);
  }
  const toward = oxT / Math.max(1e-6, rhoCol);
  const septalSide = Math.min(
    1,
    Math.max(0, (toward - RA_VESTIBULE_SEPTAL_COS) / RA_VESTIBULE_SEPTAL_RAMP),
  );
  const vestibuleBlend = 1e-3 + RA_VESTIBULE_UNION_CM * septalSide;
  // Reflect the visceral sac over both caval mouths and around the
  // septal tricuspid vestibule using the same fillets as the lumen.
  if (fine) {
    c.raBody = Math.max(c.raBody - 0.26, smin(c.raBody, dIvc, 0.82));
    c.raBody = smin(c.raBody, c.raColumn, vestibuleBlend);
    c.raBody = Math.max(c.raBody - 0.16, smin(c.raBody, svc, 0.32));
  }
  if (query === Surface.Epicardium) return false;
  const flatRaWall =
    !m.atrialVolumeReference && z > zTopR - 0.45 && z < zBotR + raWallHere && dFlatRaWall < dFreeRaWall;
  const dRaWallBase = flatRaWall ? dFlatRaWall : dFreeRaWall;
  const dRaAppendageWall =
    !m.atrialVolumeReference && dRaWallBase < raWallHere + 0.04 && dRaa >= 0
      ? Math.max(0, smin(dRaWallBase, dRaa, 0.22))
      : dRaWallBase;
  // Follow both caval ostial fillets with the muscular sleeve, limited so
  // each distal vein keeps its own thin vessel wall.
  const dRaWallIvc = fine
    ? Math.max(dRaAppendageWall - 0.26, smin(dRaAppendageWall, dIvc, 0.82))
    : dRaAppendageWall;
  const dSvc = fine ? Math.max(svc, smin(cavalRim, raWallHere - dRaWallIvc, 0.08)) : svc;
  const dSvcRoof = Math.max(dSvc, PV_SVC_CLEARANCE_CM - rVeinDist);
  const dRaWall = fine ? svcRoofWallFillet(dRaWallIvc, dSvcRoof, raWallHere) : dRaWallIvc;
  if (query === Surface.Right) {
    out.sdf = face < 0 ? -dRaWall : dRaWall - raWallHere;
    return false;
  }
  if (
    !inSeptum &&
    dRaWall < raWallHere &&
    (dFreeRaWall < raWallHere || c.laCav > raLaMin) &&
    septumPlane < 0 &&
    dSvc >= 0 &&
    dIvc >= 0 &&
    dCs >= 0 &&
    dRaa >= 0
  ) {
    if (
      dFreeRaWall < raWallHere &&
      z > czR &&
      // During collapse the inner vestibular fillet recedes with the wall.
      smin(dFreeRaWall, dOrifice, vestibuleBlend) < (fine ? -0.12 * compression * septalSide : 0) &&
      c.laCav > raLaMin
    ) {
      const past = z > A.tvCenter.z + hp.tvZ + tvOff;
      setSample(
        out,
        Tissue.Blood,
        dFreeRaWall - raWallHere,
        (x - ra.x) / rr.x,
        (y - ra.y) / rr.y,
        (z - czR) / rzR,
        x,
        y,
        z,
        0,
        past ? Structure.RvCavity : Structure.RaCavity,
      );
      return true;
    }
    c.atrialFace = dRaWall < raWallHere - dRaWall ? -Surface.Right : Surface.Right;
    const rnx = flatRaWall ? (dMedRa / medGrad > dCrossRa ? 1 : 0) : (x - ra.x) / rr.x;
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(dRaWall, raWallHere - dRaWall),
      rnx,
      (y - ra.y) / rr.y,
      (z - czR) / rzR,
      x,
      y,
      z,
      0,
      Structure.RaWall,
    );
    raWallMaterial(c, freeX, boR, zTopR, zBotR);
    return true;
  }
  if (
    !inSeptum &&
    z > czR - raWallHere &&
    z <= zTvAnn &&
    septumPlane < 0 &&
    dSvc >= 0 &&
    dIvc >= 0 &&
    dCs >= 0 &&
    dRaa >= 0 &&
    c.laCav > raLaMin
  ) {
    if (dColumn < 0) {
      setSample(
        out,
        Tissue.Blood,
        dColumn,
        (x - ra.x) / rr.x,
        (y - ra.y) / rr.y,
        (z - czR) / rzR,
        x,
        y,
        z,
        0,
        Structure.RaCavity,
      );
      return true;
    }
    if (dColumn < raWallHere) {
      c.atrialFace = dColumn < raWallHere - dColumn ? -Surface.Column : Surface.Column;
      setSample(
        out,
        Tissue.Myocardium,
        -Math.min(dColumn, raWallHere - dColumn),
        oxT,
        oyT,
        0,
        x,
        y,
        z,
        0,
        Structure.RaWall,
      );
      raWallMaterial(c, freeX, boR, zTopR, zBotR);
      return true;
    }
  }
  const raaTip = m.atrialVolumeReference ? RAA_TIP_FROM_AV_REF : RAA_TIP_FROM_AV;
  if (dRaa < 0 && !(nearRoot && (inSeptum || c.laCav <= raLaMin))) {
    const nRaa = capsuleNormal(
      x,
      y,
      z,
      A.raaBase.x,
      A.raaBase.y,
      A.raaBase.z,
      A.avCenter.x + raaTip[0],
      A.avCenter.y + raaTip[1],
      A.avCenter.z + raaTip[2],
      0,
      1,
      0,
    );
    setSample(out, Tissue.Blood, dRaa, nRaa[0]!, nRaa[1]!, nRaa[2]!, x, y, z, 0, Structure.RaAppendage);
    return true;
  }
  if (dRaa < raaWallT) {
    c.atrialFace = dRaa < raaWallT - dRaa ? -Surface.RightAppendage : Surface.RightAppendage;
    const nRaa = capsuleNormal(
      x,
      y,
      z,
      A.raaBase.x,
      A.raaBase.y,
      A.raaBase.z,
      A.avCenter.x + raaTip[0],
      A.avCenter.y + raaTip[1],
      A.avCenter.z + raaTip[2],
      0,
      1,
      0,
    );
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(dRaa, raaWallT - dRaa),
      nRaa[0]!,
      nRaa[1]!,
      nRaa[2]!,
      x,
      y,
      z,
      0,
      Structure.RaWall,
    );
    return true;
  }
  // interatrial septum: slab between the clipped atria wherever either atrium reaches the septal plane
  if (x <= xFace && x >= xFace - tIas && z < iasZMax) {
    const nearRa = m.atrialVolumeReference ? raEllIas < 0.45 : raNearForIas;
    if (
      (iasLaAllowed || (nearRa && (relL < 0.5 || (!m.atrialVolumeReference && z < A.avCenter.z - 0.4)))) &&
      dCs >= 0 &&
      // The ostium can flare into the LA lip but cannot cross the septum.
      ((!m.atrialVolumeReference && x < xRaFace + (fine ? 0.22 : 0.15)) ||
        leftAtrialMouthLumen(c, x, y, z, la, lr, bo, veinZ) >= 0)
    ) {
      // d = max(x - xFace, xFace - thickness - x). Only the right face
      // includes the slope of the rim around the fossa.
      const side = xFace - x <= x - xRaFace ? 1 : -1;
      let iny = 0,
        inz = 0;
      if (fo > 1e-4) {
        const rim =
          side > 0
            ? 0
            : iasThicknessSlope(
                fo,
                m.atrialVolumeReference ? IAS_FOSSA_REF_CM : IAS_FOSSA_CM,
                m.atrialVolumeReference ? IAS_MUSCULAR_CM : IAS_MUSCULAR_ANALYTIC_CM,
              );
        const slope = side * (iasBowSlope(fo, hp.state.contraction, iasBias) + rim) / fo;
        iny = slope * ((y - A.fossaY) / 0.36);
        inz = slope * ((z - A.fossaZ - IAS_FOSSA_DESCENT_SHARE * zAnn) / 0.49);
      }
      if (side < 0 && recoil > 0) inz += (0.4 + 0.6 * dilation) * recoil * roll * (1 - roll);
      setSample(
        out,
        Tissue.Myocardium,
        -Math.min(xFace - x, x - (xFace - tIas)),
        side,
        iny,
        inz,
        x + A.iasX - xIas,
        y,
        z,
        0,
        Structure.InteratrialSeptum,
      );
      return true;
    }
  }
  if (
    !m.atrialVolumeReference &&
    dMedLaWall < laWallHere &&
    x <= xFace &&
    dCs >= 0 &&
    leftAtrialMouthLumen(c, x, y, z, la, lr, bo, veinZ) >= 0
  ) {
    c.atrialFace = dMedLaWall < laWallHere - dMedLaWall ? -Surface.Medial : Surface.Medial;
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(dMedLaWall, laWallHere - dMedLaWall),
      -1,
      (y - la.y) / lr.y,
      (z - czL) / rzL,
      x,
      y,
      z,
      0,
      Structure.LaWall,
    );
    laWallMaterial(c, boL, zTop, zBottom);
    return true;
  }
  return classifyAtrialVessels(c, la, lr, bo, veinZ, dSvc, dIvc, dCs);
}
