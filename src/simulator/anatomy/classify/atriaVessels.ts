import { smoothstep } from '@/core/vec3';
import { Surface } from './surfaceGradient';
import { LA_POSTERIOR_FLOOR_DROP_CM, LA_POSTERIOR_RATIO } from '../laGeometry';
import { Structure, Tissue, type TissueSample } from '../tissue';
import { sdCapsule, sdRoundCone, smax, smin } from '../sdf';
import { latticeNoise3 } from '@/core/noise';
import { setSample, type ClassifyCtx } from './context';
import { LA_WALL_ANALYTIC_CM, LA_WALL_CM, LAA_WALL_CM } from '../laGeometry';
import { IVC_HEPATIC_SEGMENT_CM, type AnchorsCached } from '../anchors';
import { PV_OSTIUM_FLARE_CM, PV_RADIUS, PV_WALL_CM, pulmonaryVeinSegment } from '../pulmonaryVeins';
import {
  LAA_BASE_X_FRAC,
  LAA_BASE_Y_FRAC,
  LAA_BASE_Z_OFF_CM,
  LAA_TIP_DX_ANALYTIC_FRAC,
  LAA_TIP_DX_FRAC,
  LAA_TIP_DY_CM,
  LAA_TIP_DY_ANALYTIC_CM,
  LAA_TIP_Z_OFF_CM,
  RAA_TIP_FROM_AV_REF,
  leftAppendageDistance,
  rightAppendageLumen,
} from '../atrialAppendages';

export {
  RAA_BASE_R_CM,
  RAA_BASE_R_REF_CM,
  RAA_TIP_FROM_AV,
  RAA_TIP_FROM_AV_REF,
  RAA_TIP_R_CM,
  RAA_TIP_R_REF_CM,
} from '../atrialAppendages';

/** Scratch for the pulmonary vein segment of the sample being classified (no allocation per sample). */
const PV_SEG = new Float64Array(6);
const CAPSULE_N = new Float64Array(3);
const LAA_LIP_OFFSET = new Float64Array(1);

/** Outward radial normal of a capsule/tube segment (a -> b) at (x, y, z); writes into shared scratch. */
export function capsuleNormal(
  x: number,
  y: number,
  z: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  fbX: number,
  fbY: number,
  fbZ: number,
): Float64Array {
  const dx = bx - ax,
    dy = by - ay,
    dz = bz - az;
  const len2 = dx * dx + dy * dy + dz * dz;
  const t =
    len2 > 1e-8
      ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / len2))
      : 0;
  const nx = x - (ax + t * dx),
    ny = y - (ay + t * dy),
    nz = z - (az + t * dz);
  if (nx * nx + ny * ny + nz * nz > 1e-10) {
    CAPSULE_N[0] = nx;
    CAPSULE_N[1] = ny;
    CAPSULE_N[2] = nz;
  } else {
    CAPSULE_N[0] = fbX;
    CAPSULE_N[1] = fbY;
    CAPSULE_N[2] = fbZ;
  }
  return CAPSULE_N;
}

/** The posterior wall plane of the anchors, in the shape the vein placement takes (decision 330). */
export function laWallOf(A: AnchorsCached): { nx: number; ny: number; nz: number; d: number } {
  return { nx: A.laPostN.x, ny: A.laPostN.y, nz: A.laPostN.z, d: A.laPostD };
}

/**
 * Share of the tricuspid annular descent the right atrial roof follows (decision 149). With the roof fixed the atrium
 * lengthened by the whole TAPSE of the free wall, 2.15 cm in the normal case, and measured 4.5 cm at end-diastole and
 * 6.7 at end-systole against a normal 3.5–4 and 4.5–5.3: the annular centre descends less than its lateral hinge, the
 * septal part being tied to the fibrous skeleton, and the atrium's upper wall follows the base a little. Half the TAPSE
 * is the effective elongation that brings the maximal volume to the case's declared one (47 against 45 mL in the normal
 * case) with a total emptying fraction of 38–43 % in sinus rhythm.
 */
export const RA_ROOF_DESCENT_SHARE = 0.5;

/**
 * The right atrium's lateral wall (decision 367), the left atrium's of decision 366 on the tricuspid side: it stands
 * RA_LATERAL_HINGE_CM beyond the lateral tricuspid hinge, over the top of the ventricle's free wall, from the shelf up to
 * RA_LATERAL_WALL_HOLD (a fraction of the body's half length about its centre, below it) and eases back into the body
 * by RA_LATERAL_WALL_TOP, above which it adds nothing.
 */
export const RA_LATERAL_HINGE_CM = 0.0;
/** Calibrated lateral overhang (cm) preserved for `atrialVolumeReference` (Rodero CT atrial volume fit). */
export const RA_LATERAL_HINGE_REF_CM = 0.5;
export const RA_LATERAL_WALL_HOLD = -0.3;
export const RA_LATERAL_WALL_TOP = 0.9;

/**
 * The base the right ventricle vacates in systole becomes atrium only over the tricuspid orifice and a vestibule of
 * this width around it (decision 149).
 */
export const RA_SLEEVE_MARGIN_CM = 0.5;

/**
 * The vestibule opens onto the septal side of the tricuspid orifice (decision 226): the orifice column and the cavity
 * are joined with a smooth minimum of RA_VESTIBULE_UNION_CM where the direction from the orifice centre points toward the
 * septum (its cosine above RA_VESTIBULE_SEPTAL_COS, full RA_VESTIBULE_SEPTAL_RAMP beyond), and with a sharp one on the
 * free-wall side, which keeps its vestibule wall down to the annulus.
 */
export const RA_VESTIBULE_UNION_CM = 0.6;
export const RA_VESTIBULE_SEPTAL_COS = 0.2;
export const RA_VESTIBULE_SEPTAL_RAMP = 0.3;

/**
 * The anteromedial right atrium (decision 218): the atrial wall that wraps the right side of the aortic root.
 */
export const RA_ANTEROMEDIAL_FROM: readonly [number, number, number] = [0.6, 0.6, 0.4];
export const RA_ANTEROMEDIAL_TO: readonly [number, number, number] = [-2.1, -0.2, -0.3];
export const RA_ANTEROMEDIAL_R_CM = 0.8;
export const RA_ANTEROMEDIAL_BLEND_CM = 0.6;

/**
 * The atrium beside the membranous septum (decision 222).
 */
export const RA_SEPTAL_RELEASE_LA_CM = 0.6;
export const RA_SEPTAL_RELEASE_RAMP_CM = 0.6;

/**
 * Out to which fossa radius (1 = its rim, 1.3 = the limbus's outer edge) the left atrium meets the septum (decision 319).
 */
export const FOSSA_REACH = 1.0;

/** How far past the interatrial plane (cm) the released atrium may reach: its own shape bounds it. */
export const RA_SEPTAL_RELEASE_CM = 4;
export const RA_MEMBRANOUS_TO: readonly [number, number, number] = [-1.45, -0.85, 0.05];
export const RA_MEMBRANOUS_R_CM = 0.5;
/** Reach (cm) from the ventricular epicardium over which the atrium follows the septal crest (decision 223). */
export const RA_CREST_REACH_CM = 1.5;

/** Smooth anatomical fillet radius (cm) at the SVC–RA roof junction (analytic hearts only). */
export const SVC_ROOF_FILLET_CM = 0.22;
/** Maximum outward sleeve reach (cm) of the muscular RA roof wall onto the SVC ostium. */
export const SVC_ROOF_SLEEVE_CM = 0.12;
/** Superior vena cava vessel wall thickness (cm). */
export const SVC_WALL_CM = 0.12;

/** Distance to the superior vena cava, which enters the roof of the atrium from above (decision 219). */
export function svcDistance(A: AnchorsCached, x: number, y: number, z: number): number {
  // its entry segment and the rest that rises (decision 324)
  return Math.min(
    sdCapsule(x, y, z, A.svcA.x, A.svcA.y, A.svcA.z, A.svcM.x, A.svcM.y, A.svcM.z, A.svcR),
    sdCapsule(x, y, z, A.svcM.x, A.svcM.y, A.svcM.z, A.svcB.x, A.svcB.y, A.svcB.z, A.svcR),
  );
}

/** Smooth inner ostial corner where the superior vena cava enters the RA roof (cm). Shared with GLSL. */
export function svcRoofLumenFillet(dRa: number, dSvcMouth: number): number {
  return smin(dRa, dSvcMouth, SVC_ROOF_FILLET_CM);
}

/**
 * Smoothly fillets the muscular RA roof wall onto the SVC ostium so its outer boundary tapers
 * tangentially into the 1.2 mm SVC vessel wall while its inner boundary stays congruent with
 * `svcRoofLumenFillet`. Shared with GLSL.
 */
export function svcRoofWallFillet(dRaWall: number, dSvcRoof: number, raWallCm: number): number {
  const w = Math.max(1e-4, raWallCm);
  const outerShift = Math.max(0, raWallCm - SVC_WALL_CM) * Math.min(1, Math.max(0, dRaWall / w));
  return Math.max(dRaWall - SVC_ROOF_SLEEVE_CM, smin(dRaWall, dSvcRoof + outerShift, SVC_ROOF_FILLET_CM));
}

/**
 * Use one 9.1 cm caval axis (h = 1 at the 5 cm landmark). Flare only
 * the atrial end. Keep the caliper bed straight and turn the distal vein
 * posteriorly, with zero slope at both ends. The hepatic vein flares into the
 * confluence and bows within the cylinder that `sampleIvcHepaticFlow` perfuses:
 * any lumen outside it would stay black in Color and silent in PW.
 * Differentiate the shift and radius for the same normal on both engines.
 */
function venousSegmentDistance(
  A: AnchorsCached, r: number, hepatic: boolean, x: number, y: number, z: number,
  normal?: Float64Array,
): number {
  const a = hepatic ? A.hvA : A.ivcA, b = hepatic ? A.hvB : A.ivcB;
  const c = hepatic ? A.ivcA : A.hvA, d = hepatic ? A.ivcB : A.hvB;
  const ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
  const vx = d.x - c.x, vy = d.y - c.y, vz = d.z - c.z;
  const px = x - a.x, py = y - a.y, pz = z - a.z;
  const uu = ux * ux + uy * uy + uz * uz;
  const proj = (ux * vx + uy * vy + uz * vz) / uu;
  const bx = vx - ux * proj, by = vy - uy * proj, bz = vz - uz * proj;
  const axial = (px * ux + py * uy + pz * uz) / uu;
  const end = hepatic ? 1.54 : 1.82;
  const h = Math.min(end, Math.max(0, axial));
  const t = Math.min(1, h * (hepatic ? 1 : 4));
  const flare = 1 - t * t * (3 - 2 * t);
  const span = hepatic ? 1.04 : 1.17;
  const v = Math.min(1, Math.max(0, (h - (hepatic ? 0.5 : 0.65)) / span));
  const turn = v * v * (3 - 2 * v);
  const lift = -0.055 * r;
  const dr = hepatic ? 0.06 : 0.12 * r;
  // Limit distal calibre while preserving the wider congested confluence.
  const taper = hepatic ? Math.max(0.30 * r, r - 0.32) : 0.11 * r;
  const bend = hepatic ? -0.02 * (1 - flare) + 0.02 * turn : lift * flare - 0.18 * turn;
  const dx = px - h * ux - bend * bx;
  const dy = py - h * uy - bend * by;
  const dz = pz - h * uz - bend * bz;
  const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
  if (normal) {
    const df = (hepatic ? 6 : 24) * t * (1 - t);
    const dv = 6 * v * (1 - v) / span;
    const dbDh = hepatic ? -0.02 * df + 0.02 * dv : -lift * df - 0.18 * dv;
    const drDh = dr * df + taper * dv;
    const slope = (drDh * len - dbDh * (dx * bx + dy * by + dz * bz)) / uu;
    normal[0] = dx + slope * ux;
    normal[1] = dy + slope * uy;
    normal[2] = dz + slope * uz;
  }
  return len - r - dr * flare + taper * turn;
}

/** Limit inspiratory narrowing in the dilated biventricular phenotype.
 * The packed radius already includes the small atrial pressure pulse. Keep
 * that waveform and the resting diameter above the compliant range. */
export function cavalRadius(c: ClassifyCtx): number {
  const { A, m, hp } = c;
  const radius = A.ivcR * (1 - hp.ivcWallCollapse);
  if (m.atrialVolumeReference || m.calibratingChambers || radius >= 1.16) return radius;
  const congestion = smoothstep(2.9, 3.4, m.lv.rMax) * smoothstep(3.4, 3.9, A.rvT);
  const recoil = smoothstep(0.40, 0.75, radius) * (1 - smoothstep(0.88, 1, radius));
  return radius + 0.05 * recoil + 0.68 * congestion * (1.16 - radius);
}

/** Distance to the inferior vena cava and its intrahepatic segment, narrowed by its respiratory collapse (decision 113). */
export function ivcDistance(
  A: AnchorsCached,
  ivcCollapse: number,
  x: number,
  y: number,
  z: number,
  useRef = false,
  calibrating = false,
  rI = A.ivcR * (1 - ivcCollapse),
): number {
  const a = useRef && A.ivcRefA ? A.ivcRefA : A.ivcA;
  const b = useRef && A.ivcRefB ? A.ivcRefB : A.ivcB;
  if (!useRef && !calibrating) return venousSegmentDistance(A, rI, false, x, y, z);
  const first = sdCapsule(x, y, z, a.x, a.y, a.z, b.x, b.y, b.z, rI);
  const second = sdCapsule(x, y, z, b.x, b.y, b.z,
    b.x + IVC_HEPATIC_SEGMENT_CM[0], b.y + IVC_HEPATIC_SEGMENT_CM[1], b.z + IVC_HEPATIC_SEGMENT_CM[2], rI);
  return Math.min(first, second);
}

/** Blend the pulmonary venous sleeve into the LA. Limit the flare to the rim
 * so it cannot label a distant part of the atrial wall as pulmonary vein. */
function venousMouthDistance(c: ClassifyCtx, vein: number): number {
  return c.m.atrialVolumeReference || c.m.calibratingChambers
    ? vein
    : Math.max(vein - PV_OSTIUM_FLARE_CM, smin(vein, c.laCav, 2 * PV_OSTIUM_FLARE_CM));
}

/**
 * Distance to the lumen of the veins and the appendage that open into the left atrium (decision 320), negative inside one
 * of them.
 */
export function leftAtrialMouthLumen(
  c: ClassifyCtx,
  x: number,
  y: number,
  z: number,
  la: { x: number; y: number; z: number },
  lr: { x: number; y: number; z: number },
  bo: number,
  czL: number,
): number {
  const lobAmp = c.m.atrialVolumeReference ? 0.04 : 0.015;
  let d = leftAppendageDistance(
    la,
    lr,
    czL,
    bo,
    lobAmp * (latticeNoise3(x * 2.3 + 1.7, y * 2.3 + 4.2, z * 2.3 + 8.8, c.m.wallNoise) - 0.5),
    x,
    y,
    z,
    Boolean(c.m.atrialVolumeReference),
  );
  const g = c.veinSeg;
  for (let i = 0; i < 24; i += 6) {
    const dPv = venousMouthDistance(c, smax(
      sdCapsule(x, y, z, g[i]!, g[i + 1]!, g[i + 2]!, g[i + 3]!, g[i + 4]!, g[i + 5]!, PV_RADIUS),
      0.12 - c.colDist,
      0.2,
    ));
    d = Math.min(d, dPv);
  }
  return d;
}

/**
 * Clearance (cm) the right atrial cavity keeps from the lumen of the right pulmonary veins (decision 320).
 */
export const RA_RIGHT_VEIN_CLEARANCE_CM = PV_WALL_CM + 0.22;

/**
 * Clearance (cm) the superior vena cava's lumen keeps from the right pulmonary veins' (decision 370).
 */
export const PV_SVC_CLEARANCE_CM = PV_WALL_CM + 0.12;

/** Distance to the lumen of the right pulmonary veins (decision 320), from the per-pose vein segments. */
export function rightVeinDistance(c: ClassifyCtx, x: number, y: number, z: number): number {
  const g = c.veinSeg;
  return Math.min(
    sdCapsule(x, y, z, g[0]!, g[1]!, g[2]!, g[3]!, g[4]!, g[5]!, PV_RADIUS),
    sdCapsule(x, y, z, g[12]!, g[13]!, g[14]!, g[15]!, g[16]!, g[17]!, PV_RADIUS),
  );
}

/**
 * Fill the per-pose atrial cache (decisions 320-321): the vein segments and the coronary sinus course depend only on the
 * pose and the anchors, and computing them per sample cost a quarter of the CPU tracer's time.
 */
export function atrialPoseCache(
  c: ClassifyCtx,
  la: { x: number; y: number; z: number },
  lr: { x: number; y: number; z: number },
  bo: number,
  czL: number,
  rzL: number,
): void {
  const csR = csRadiusForHeart(c.m);
  if (c.atrialHp === c.hp && c.atrialA === c.A && c.csGeo[14] === csR) return;
  c.atrialHp = c.hp;
  c.atrialA = c.A;
  const wall = laWallOf(c.A);
  const atrialRef = Boolean(c.m.atrialVolumeReference);
  for (let i = 0; i < 4; i++) {
    pulmonaryVeinSegment(i, la, lr, bo, czL, rzL, PV_SEG, wall, atrialRef, 0, c.m.calibratingChambers);
    c.veinSeg.set(PV_SEG, 6 * i);
  }
  const zAnn = c.hp.zAnn;
  const mv = c.hp.valves.mitral;
  const grooveOff = coronarySinusGrooveOffset(c.m, c.A.laR.x, csR);
  // the sinus lies in the groove, under the body's full posterior surface, whatever the radial scale (decision 330)
  const rx = lr.x,
    ry = lr.y;
  const zs = zAnn - CS_ABOVE_ANNULUS_CM;
  const x0 = c.A.iasX + CS_CRUX_FROM_IAS_CM;
  const g = c.csGeo;
  g[0] = zs;
  g[1] = x0;
  g[2] = Math.min(CS_LATERAL_X_CM, la.x + 0.85 * rx);
  g[3] = rx;
  g[4] = ry;
  g[5] = czL;
  g[6] = rzL;
  g[7] = Math.max(
    laPosteriorY(Math.max(x0, la.x), zs, la, rx, ry, czL, rzL) -
      LA_POSTERIOR_FLOOR_DROP_CM -
      grooveOff,
    csWallFloor(c, x0, zs, csR),
  );
  g[8] = c.A.iasX - CS_OSTIUM_FROM_IAS_CM;
  g[9] = CS_OSTIUM_Y_CM;
  g[10] = zAnn - CS_OSTIUM_ABOVE_ANNULUS_CM;
  g[11] = mv.cx;
  g[12] = mv.cy;
  g[13] = mv.R;
  g[14] = csR;
}

/**
 * The coronary sinus (decision 321) runs in the posterior atrioventricular groove on the atrial side of the mitral annulus.
 */
export const CS_ABOVE_ANNULUS_CM = 0.5;
export const CS_LATERAL_X_CM = 2.2;
export const CS_CRUX_FROM_IAS_CM = 0.4;
export const CS_OSTIUM_FROM_IAS_CM = 1.2;
export const CS_OSTIUM_Y_CM = -1.2;
export const CS_OSTIUM_ABOVE_ANNULUS_CM = 0.4;
export const CS_RADIUS_CM = 0.33;

export const CS_OSTIUM_RADIUS_CM = 0.5;
/** Maximum coronary sinus dilation increment (cm) at severely elevated RAP (≥ 16 mmHg). */
export const CS_RAP_DILATION_MAX_CM = 0.16;

/**
 * Coronary sinus lumen radius (cm) scaled physiologically with right atrial pressure (RAP):
 * holds exact `CS_RADIUS_CM` (6.6 mm diameter) at normal RAP (<= 5 mmHg) and engorges smoothly
 * to ~9.5–9.8 mm diameter in severe PH / tamponade (RAP 15–16 mmHg).
 */
export function csRadiusFromRap(rapMmHg: number): number {
  if (!Number.isFinite(rapMmHg)) return CS_RADIUS_CM;
  const u = Math.max(0, Math.min(1, (rapMmHg - 5) / 11));
  return CS_RADIUS_CM + CS_RAP_DILATION_MAX_CM * u;
}

/** Active coronary sinus radius (cm) for a heart model (Rodero CT reference always holds `CS_RADIUS_CM`). */
export function csRadiusForHeart(m: { atrialVolumeReference?: boolean; csRadiusCm?: number }): number {
  if (m.atrialVolumeReference) return CS_RADIUS_CM;
  const r = m.csRadiusCm;
  return r !== undefined && Number.isFinite(r) && r > 0 ? r : CS_RADIUS_CM;
}

/**
 * Above the annulus the left atrium comes up to the root's outer wall less its own wall and this gap (cm), within
 * LA_ROOT_NEAR_CM of the root (decision 335).
 */
export const LA_ROOT_GAP_CM = 0.05;
export const LA_ROOT_NEAR_CM = 1.2;
/** Up to how far above the annulus, along the root's axis, the septum's anterior rim rests on the root: the sinuses (cm). */
export const LA_ROOT_TOP_CM = 1.5;
/** How fast the right atrium's release takes the root's ground back from the left atrium (cm per unit of release). */
export const LA_ROOT_RELEASE_CM = RA_SEPTAL_RELEASE_CM;
export const CS_WALL_CM = 0.1;
/** From the atrium's posterior surface to the sinus's axis: the atrial wall, the sinus's wall and its radius (cm). */
export const CS_GROOVE_OFFSET_CM = LA_WALL_CM + CS_WALL_CM + CS_RADIUS_CM;
/** From the posterior mitral annulus to the sinus's axis (cm): the ring, the sinus's wall and its radius. */
export const CS_ANNULUS_OFFSET_CM = 0.15 + CS_WALL_CM + CS_RADIUS_CM;

/** Shared with Doppler. The sinus follows the posterior groove while the
 * annulus and ostium remain fixed. Distension reduces the anterior shift. */
export function coronarySinusGrooveOffset(m: ClassifyCtx['m'], laRx: number, radius: number): number {
  const base = LA_WALL_CM + CS_WALL_CM + radius;
  if (m.calibratingChambers || m.atrialVolumeReference) return base;
  const dilation = Math.min(1, Math.max(0, (laRx - 1.9) / 1.1));
  return base - (0.20 - 0.14 * dilation) / (1 + 2 * m.anatomy.pericardium.effusionCm);
}

/** Lowest y the sinus's axis may take at (x, z) to stay its wall in front of the posterior wall plane (decision 330). */
function csWallFloor(c: ClassifyCtx, x: number, z: number, csR = CS_RADIUS_CM): number {
  const n = c.A.laPostN;
  return (c.A.laPostD - csR - CS_WALL_CM - x * n.x - z * n.z) / n.y;
}

/** Posterior surface (y) of the left atrial cavity at (x, z), the flattened ellipsoid of `leftAtrialFreeSdf`. */
function laPosteriorY(
  x: number,
  z: number,
  la: { x: number; y: number },
  rx: number,
  ry: number,
  cz: number,
  rz: number,
): number {
  const u = (x - la.x) / rx,
    w = (z - cz) / rz;
  const q = Math.max(0, 1 - u * u - w * w);
  return Math.max(la.y - ry * Math.sqrt(q), la.y - LA_POSTERIOR_RATIO * ry);
}

/**
 * Distance to the coronary sinus lumen (decision 321). Far from its course it may return a lower bound (the distance to
 * the box that holds it) where that already decides every use of it.
 */
export function coronarySinusDistance(c: ClassifyCtx, x: number, y: number, z: number): number {
  const g = c.csGeo;
  const zs = g[0]!,
    x0 = g[1]!,
    x1 = g[2]!;
  const csR = csRadiusForHeart(c.m);
  const csOstR = CS_OSTIUM_RADIUS_CM * (csR / CS_RADIUS_CM);
  const grooveOff = coronarySinusGrooveOffset(c.m, c.A.laR.x, csR);
  const annulusOff = 0.15 + CS_WALL_CM + csR;
  // the lumen lies within max(csR, csOstR) + 0.1 cm of zs + 0.05 and between the ostium and the lateral end
  const far = Math.max(
    Math.abs(z - zs - 0.05) - (Math.max(csR, csOstR) + 0.1),
    g[8]! - csOstR - x,
    x - x1 - csR,
  );
  // a lower bound is enough where it already decides every use: the wall and lumen tests, and the sac's minimum
  if (far > 0.3 && far - CS_WALL_CM >= c.laEpi) return far;
  const la = c.A.laCenter;
  const xc = Math.min(x1, Math.max(x0, x));
  const yc = Math.max(
    Math.min(
      laPosteriorY(Math.max(xc, la.x), zs, la, g[3]!, g[4]!, g[5]!, g[6]!) -
        LA_POSTERIOR_FLOOR_DROP_CM -
        grooveOff,
      g[12]! - Math.sqrt(Math.max(0, g[13]! * g[13]! - (xc - g[11]!) ** 2)) - annulusOff,
    ),
    csWallFloor(c, xc, zs, csR),
  );
  const body = Math.hypot(x - xc, y - yc, z - zs) - csR;
  const ostium = sdRoundCone(
    x,
    y,
    z,
    x0,
    g[7]!,
    zs,
    g[8]!,
    g[9]!,
    g[10]!,
    csR,
    csOstR,
  );
  // clear of the left atrial cavity by both walls, so the sinus is never unroofed into it
  return Math.max(Math.min(body, ostium), LA_WALL_CM + CS_WALL_CM - c.laCav);
}

/** Shared scratch `[nx, ny, nz, membraneCm]` populated by `eustachianValveDistance` (zero per-sample allocation). */
export const EUST_VALVE_OUT = new Float64Array(4);

/**
 * Signed distance (cm) to the delicate crescentic Eustachian valve fold anchored along the
 * anterior-inferior lip of the IVC–RA ostium and curving gently ~7 mm into the right atrial mouth.
 * Strictly gated off on `atrialVolumeReference` (Rodero CT) and strictly on the RA side of `ivcA`
 * (> 1.8 cm clear of the intrahepatic IVC measurement zone). Mirrored 1:1 in `glslHeartChambers.ts`.
 */
export function eustachianValveDistance(
  A: AnchorsCached,
  rIvc: number,
  x: number,
  y: number,
  z: number,
): number {
  const ax = A.ivcA.x,
    ay = A.ivcA.y,
    az = A.ivcA.z;
  const dx0 = x - ax,
    dy0 = y - ay,
    dz0 = z - az;
  if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 > 5.0) return 1e3;
  const ix0 = A.ivcB.x - ax,
    iy0 = A.ivcB.y - ay,
    iz0 = A.ivcB.z - az;
  const iLen = Math.hypot(ix0, iy0, iz0) || 1;
  const ix = ix0 / iLen,
    iy = iy0 / iLen,
    iz = iz0 / iLen;
  const pn = A.laPostN;
  const antDot = -(pn.x * ix + pn.y * iy + pn.z * iz);
  const apx0 = -pn.x - antDot * ix;
  const apy0 = -pn.y - antDot * iy;
  const apz0 = -pn.z - antDot * iz;
  const apLen = Math.hypot(apx0, apy0, apz0) || 1;
  const apx = apx0 / apLen,
    apy = apy0 / apLen,
    apz = apz0 / apLen;
  const lx = iy * apz - iz * apy;
  const ly = iz * apx - ix * apz;
  const lz = ix * apy - iy * apx;
  const ex0 = ax + apx * (rIvc * 0.96);
  const ey0 = ay + apy * (rIvc * 0.96);
  const ez0 = az + apz * (rIvc * 0.96);
  const ux0 = -0.82 * ix - 0.57 * apx;
  const uy0 = -0.82 * iy - 0.57 * apy;
  const uz0 = -0.82 * iz - 0.57 * apz;
  const uLen = Math.hypot(ux0, uy0, uz0) || 1;
  const ux = ux0 / uLen,
    uy = uy0 / uLen,
    uz = uz0 / uLen;
  const nx = ly * uz - lz * uy;
  const ny = lz * ux - lx * uz;
  const nz = lx * uy - ly * ux;
  const px = x - ex0,
    py = y - ey0,
    pz = z - ez0;
  const wAxis = px * ux + py * uy + pz * uz;
  const wNorm = px * nx + py * ny + pz * nz;
  const wLat = px * lx + py * ly + pz * lz;
  // The fold lies against the caval lip. A long uniform ribbon projects
  // into the atrial blood pool even in sections that miss the ostium.
  const lenE = Math.min(0.29, 0.29 * rIvc);
  const tAlong = Math.max(0, Math.min(1, wAxis / lenE));
  const dEnd = wAxis < 0 ? -wAxis : Math.max(0, wAxis - lenE);
  const arch = 0.05 * Math.sin(Math.PI * tAlong);
  const halfSpan = 0.52 * rIvc * Math.sqrt(Math.max(0.15, 1 - 0.55 * tAlong));
  const dLat = Math.max(0, Math.abs(wLat) - halfSpan);
  const halfThick = 0.028 - 0.018 * tAlong;
  EUST_VALVE_OUT[0] = nx;
  EUST_VALVE_OUT[1] = ny;
  EUST_VALVE_OUT[2] = nz;
  EUST_VALVE_OUT[3] = 2 * halfThick;
  return Math.hypot(wNorm - arch, dLat, dEnd) - halfThick;
}

/**
 * Height (cm) over the atrial floor below which the right atrial appendage does not reach (decision 324); its tip and
 * radii are in atrialAppendages.ts (decisions 323, 388, 389).
 */
export const RAA_ABOVE_FLOOR_CM = 0.5;

/**
 * The appendage's own emptying (decision 389).
 */
export const RAA_PASSIVE_SHARE = 0.5;
export const RAA_BOOSTER_GAIN = 3.5;

/** The appendage's radial scale from its atrium's booster and reservoir (decision 389). Shared with GLSL. */
export function appendageScale(booster: number, reservoir: number, contraction: number): number {
  const res = 1 - (1 - reservoir) * RAA_PASSIVE_SHARE;
  return (1 - (1 - booster) * RAA_BOOSTER_GAIN) * (res + (1 - res) * contraction);
}

/** Distance to the right atrial appendage's lumen (decision 323). */
export function rightAppendageDistance(
  c: ClassifyCtx,
  bo: number,
  x: number,
  y: number,
  z: number,
): number {
  return rightAppendageLumen(c.A.raaBase, c.A.avCenter, bo, x, y, z, Boolean(c.m.atrialVolumeReference));
}

/** Radial scale of the atria: reservoir/conduit/booster with the LV contraction, shrunk by the atrial kick and its hold. */
export function atrialScale(booster: number, reservoir: number, contraction: number): number {
  return booster * (reservoir + (1 - reservoir) * contraction);
}

/** Backward displacement of the free wall (cm). Normalized transverse and axial distances
 * taper the indentation to zero before the caval ostia and annulus. The septal side is fixed. */
export function raFreeWallDisplacement(collapse: number, lateral: number, transverse: number, axial: number): number {
  if (collapse <= 0 || lateral <= 0) return 0;
  const side = Math.min(1, lateral / 0.72);
  const t = 0.68 * transverse;
  const patch = Math.max(0, 1 - t * t - 0.85 * axial * axial);
  return 1.48 * collapse * side * side * (3 - 2 * side) * patch * patch;
}

/**
 * Classifies the left atrial appendage, four pulmonary veins, superior/inferior venae cavae, hepatic vein,
 * and coronary sinus once the atrial chambers and interatrial septum have been evaluated.
 */
export function classifyAtrialVessels(
  c: ClassifyCtx,
  la: { x: number; y: number; z: number },
  lr: { x: number; y: number; z: number },
  bo: number,
  czL: number,
  dSvc: number,
  dIvc: number,
  dCs: number,
): boolean {
  const { m, A, x, y, z, out } = c;
  // left atrial appendage: lobulated pouch on the anterolateral LA, pointing anteriorly (A2C/PSAX-AV)
  {
    const ref = Boolean(m.atrialVolumeReference);
    const lob =
      (ref ? 0.04 : 0.015) * (latticeNoise3(x * 2.3 + 1.7, y * 2.3 + 4.2, z * 2.3 + 8.8, m.wallNoise) - 0.5);
    const dApp = leftAppendageDistance(la, lr, czL, bo, lob, x, y, z, ref, LAA_LIP_OFFSET);
    const laaWallT = ref ? LAA_WALL_CM : LA_WALL_ANALYTIC_CM;
    if (dApp < laaWallT) {
      const ax0 = la.x + lr.x * bo * LAA_BASE_X_FRAC;
      const ay0 = la.y + lr.y * bo * LAA_BASE_Y_FRAC;
      const nApp = capsuleNormal(
        x + LAA_LIP_OFFSET[0]!,
        y,
        z,
        ax0,
        ay0,
        czL + LAA_BASE_Z_OFF_CM,
        ax0 + lr.x * (ref ? LAA_TIP_DX_FRAC : LAA_TIP_DX_ANALYTIC_FRAC),
        ay0 + (ref ? LAA_TIP_DY_CM : LAA_TIP_DY_ANALYTIC_CM),
        czL + LAA_TIP_Z_OFF_CM,
        0,
        1,
        0,
      );
      if (dApp < 0) {
        setSample(out, Tissue.Blood, dApp, nApp[0]!, nApp[1]!, nApp[2]!, x, y, z, 0, Structure.LaAppendage);
        return true;
      }
      c.atrialFace = dApp < laaWallT - dApp ? -Surface.LeftAppendage : Surface.LeftAppendage;
      setSample(
        out,
        Tissue.Myocardium,
        -Math.min(dApp, laaWallT - dApp),
        nApp[0]!,
        nApp[1]!,
        nApp[2]!,
        x,
        y,
        z,
        0,
        Structure.LaWall,
      );
      out.isLaaWall = true;
      return true;
    }
  }
  // pulmonary veins: towards the hila from the lateral wall (left) and the posteromedial corner (right); the
  // geometry lives in pulmonaryVeins.ts, shared with the venous flow sampler (decision 143)
  for (let i = 0; i < 24; i += 6) {
    const g = c.veinSeg;
    // the veins pass beside the descending aorta and the vertebral body, not through them (decision 273)
    const dPv = venousMouthDistance(c, smax(
      sdCapsule(x, y, z, g[i]!, g[i + 1]!, g[i + 2]!, g[i + 3]!, g[i + 4]!, g[i + 5]!, PV_RADIUS),
      0.12 - c.colDist,
      0.2,
    ));
    if (dPv < PV_WALL_CM) {
      const nPv = capsuleNormal(x, y, z, g[i]!, g[i + 1]!, g[i + 2]!, g[i + 3]!, g[i + 4]!, g[i + 5]!, 0, -1, 0);
      if (dPv < 0) {
        setSample(out, Tissue.Blood, dPv, nPv[0]!, nPv[1]!, nPv[2]!, x, y, z, 0, Structure.PulmonaryVein);
        return true;
      }
      // the wall scatters as the atrial wall it continues (decision 370)
      setSample(
        out,
        Tissue.Myocardium,
        -Math.min(dPv, PV_WALL_CM - dPv),
        nPv[0]!,
        nPv[1]!,
        nPv[2]!,
        x,
        y,
        z,
        0,
        Structure.PulmonaryVein,
      );
      return true;
    }
  }
  // venae cavae: the superior enters the RA roof from above (torso superior), the inferior its floor from
  // below and behind through the liver, joined by a hepatic vein (subcostal views); the IVC narrows with the sniff
  {
    // the superior vena cava's lumen keeps clear of the right pulmonary veins' by both walls (decision 370)
    const dSvcLumen = Math.max(dSvc, PV_SVC_CLEARANCE_CM - rightVeinDistance(c, x, y, z));
    if (dSvcLumen < SVC_WALL_CM) {
      const dS1 = sdCapsule(x, y, z, A.svcA.x, A.svcA.y, A.svcA.z, A.svcM.x, A.svcM.y, A.svcM.z, A.svcR);
      const dS2 = sdCapsule(x, y, z, A.svcM.x, A.svcM.y, A.svcM.z, A.svcB.x, A.svcB.y, A.svcB.z, A.svcR);
      const nSvc =
        dS1 <= dS2
          ? capsuleNormal(x, y, z, A.svcA.x, A.svcA.y, A.svcA.z, A.svcM.x, A.svcM.y, A.svcM.z, 0, 0, -1)
          : capsuleNormal(x, y, z, A.svcM.x, A.svcM.y, A.svcM.z, A.svcB.x, A.svcB.y, A.svcB.z, 0, 0, -1);
      if (dSvcLumen < 0) {
        setSample(out, Tissue.Blood, dSvcLumen, nSvc[0]!, nSvc[1]!, nSvc[2]!, x, y, z, 0, Structure.Svc);
        return true;
      }
      setSample(
        out,
        Tissue.VesselWall,
        -Math.min(dSvcLumen, SVC_WALL_CM - dSvcLumen),
        nSvc[0]!,
        nSvc[1]!,
        nSvc[2]!,
        x,
        y,
        z,
        0,
        Structure.Svc,
      );
      return true;
    }
    if (classifyInferiorCava(A, dIvc, x, y, z, out, Boolean(m.atrialVolumeReference),
      cavalRadius(c), c.m.calibratingChambers)) return true;
  }
  // coronary sinus: in the posterior atrioventricular groove above the mitral annulus, into the RA (decision 321)
  {
    if (dCs < CS_WALL_CM) {
      const g = c.csGeo;
      const zs = g[0]!,
        x0 = g[1]!,
        x1 = g[2]!;
      const csR = csRadiusForHeart(c.m);
      const csOstR = CS_OSTIUM_RADIUS_CM * (csR / CS_RADIUS_CM);
      const grooveOff = coronarySinusGrooveOffset(c.m, c.A.laR.x, csR);
      const annulusOff = 0.15 + CS_WALL_CM + csR;
      const xc = Math.min(x1, Math.max(x0, x));
      const yc = Math.max(
        Math.min(
          laPosteriorY(Math.max(xc, la.x), zs, la, g[3]!, g[4]!, g[5]!, g[6]!) -
            LA_POSTERIOR_FLOOR_DROP_CM -
            grooveOff,
          g[12]! - Math.sqrt(Math.max(0, g[13]! * g[13]! - (xc - g[11]!) ** 2)) - annulusOff,
        ),
        csWallFloor(c, xc, zs, csR),
      );
      const body = Math.hypot(x - xc, y - yc, z - zs) - csR;
      const ostium = sdRoundCone(
        x,
        y,
        z,
        x0,
        g[7]!,
        zs,
        g[8]!,
        g[9]!,
        g[10]!,
        csR,
        csOstR,
      );
      let cnx: number, cny: number, cnz: number;
      if (body <= ostium) {
        cnx = x - xc;
        cny = y - yc;
        cnz = z - zs;
        if (cnx * cnx + cny * cny + cnz * cnz <= 1e-10) {
          cnx = 0;
          cny = -1;
          cnz = 0;
        }
      } else {
        const nOst = capsuleNormal(x, y, z, x0, g[7]!, zs, g[8]!, g[9]!, g[10]!, 0, -1, 0);
        cnx = nOst[0]!;
        cny = nOst[1]!;
        cnz = nOst[2]!;
      }
      if (dCs < 0) {
        setSample(out, Tissue.Blood, dCs, cnx, cny, cnz, x, y, z, 0, Structure.CoronarySinus);
        return true;
      }
      setSample(
        out,
        Tissue.VesselWall,
        -Math.min(dCs, CS_WALL_CM - dCs),
        cnx,
        cny,
        cnz,
        x,
        y,
        z,
        0,
        Structure.CoronarySinus,
      );
      return true;
    }
  }
  return false;
}

/** Both faces must turn at the branch. Rounding the lumen alone leaves a
 * straight caval wall crossing the first few millimetres of the tributary. */
export function hepaticConfluence(ivc: number, hv: number): number {
  return smin(ivc, hv, 0.58);
}

/** Shared intrahepatic lumen, hepatic confluence and thin walls for both anatomies. */
export function classifyInferiorCava(
  A: AnchorsCached,
  dIvc: number,
  x: number,
  y: number,
  z: number,
  out: TissueSample,
  useRef = false,
  rIvc = A.ivcR,
  calibratingChambers = false,
): boolean {
  const fine = !useRef && !calibratingChambers;
  const rHv = fine ? Math.min(0.54, Math.max(0.32, 0.50 * rIvc)) : Math.min(0.40, Math.max(0.24, 0.56 * rIvc));
  const dHv = fine ? venousSegmentDistance(A, rHv, true, x, y, z) : useRef
    ? sdCapsule(x, y, z, A.hvA.x, A.hvA.y, A.hvA.z, A.hvB.x, A.hvB.y, A.hvB.z, 0.4)
    : sdRoundCone(x, y, z, A.hvA.x, A.hvA.y, A.hvA.z, A.hvB.x, A.hvB.y, A.hvB.z, 0.45, 0.35);
  // As the vena cava narrows, let the wall thicken outwards by up to
  // 0.4 mm. Preserve the inner caliper and blend the outer face into the
  // same hepatic junction so the near wall stays visible in M-mode.
  const wall = fine ? 0.12 + 0.04 * (1 - smoothstep(0.55, 0.8, rIvc)) : 0.12;
  const dCavaJoin = fine ? hepaticConfluence(dIvc, dHv)
    : useRef ? Math.min(dIvc, dHv) : smin(dIvc, dHv, 0.16);
  if (fine && dCavaJoin >= 0 && Math.abs(dIvc - dHv) < 0.58 + wall) {
    const outer = hepaticConfluence(dIvc - wall, dHv - 0.03);
    if (outer >= 0) return false;
    // Differentiate the nearer face of the smooth union. The confluence
    // is on the first caval segment, 2.4 cm from its atrial endpoint.
    const inner = dCavaJoin < -outer;
    const delta = dIvc - dHv - (inner ? 0 : wall - 0.03);
    const w = Math.min(1, Math.max(0, 0.5 + delta / 1.16));
    const n = CAPSULE_N;
    venousSegmentDistance(A, rIvc, false, x, y, z, n);
    const fi = (1 - w) / Math.hypot(n[0]!, n[1]!, n[2]!);
    const ix = n[0]! * fi, iy = n[1]! * fi, iz = n[2]! * fi;
    venousSegmentDistance(A, rHv, true, x, y, z, n);
    const fh = w / Math.hypot(n[0]!, n[1]!, n[2]!);
    const side = inner ? -1 : 1;
    setSample(out, delta <= 0 ? Tissue.VesselWall : Tissue.Liver, Math.max(-dCavaJoin, outer),
      side * (ix + fh * n[0]!), side * (iy + fh * n[1]!), side * (iz + fh * n[2]!),
      x, y, z, 0, delta <= 0 ? Structure.Ivc : Structure.HepaticVein);
    return true;
  }
  const inHvConfluence = !useRef && dCavaJoin < 0 && dIvc >= 0 && dHv >= 0;
  if (dIvc < 0 || (dIvc < wall && dHv >= 0 && !inHvConfluence)) {
    if (!useRef && dIvc < 0) {
      const dEust = eustachianValveDistance(A, rIvc, x, y, z);
      if (dEust < 0) {
        setSample(out, Tissue.Valve, dEust, EUST_VALVE_OUT[0]!, EUST_VALVE_OUT[1]!, EUST_VALVE_OUT[2]!, x, y, z, 0, Structure.RaWall);
        out.membraneCm = EUST_VALVE_OUT[3]!;
        return true;
      }
    }
    const nIvc = CAPSULE_N;
    if (fine) venousSegmentDistance(A, rIvc, false, x, y, z, nIvc);
    else {
      const a = useRef && A.ivcRefA ? A.ivcRefA : A.ivcA;
      const b = useRef && A.ivcRefB ? A.ivcRefB : A.ivcB;
      const cx = b.x + IVC_HEPATIC_SEGMENT_CM[0];
      const cy = b.y + IVC_HEPATIC_SEGMENT_CM[1];
      const cz = b.z + IVC_HEPATIC_SEGMENT_CM[2];
      if (sdCapsule(x, y, z, a.x, a.y, a.z, b.x, b.y, b.z, 0) <= sdCapsule(x, y, z, b.x, b.y, b.z, cx, cy, cz, 0))
        capsuleNormal(x, y, z, a.x, a.y, a.z, b.x, b.y, b.z, 0, 0, 1);
      else capsuleNormal(x, y, z, b.x, b.y, b.z, cx, cy, cz, 0, 0, 1);
    }
    if (dIvc < 0) {
      setSample(out, Tissue.Blood, dIvc, nIvc[0]!, nIvc[1]!, nIvc[2]!, x, y, z, 0, Structure.Ivc);
      return true;
    }
    // nor the caval wall across the mouth of the hepatic vein (it drew 0.14 cm there)
    setSample(
      out,
      Tissue.VesselWall,
      -Math.min(dIvc, wall - dIvc),
      nIvc[0]!,
      nIvc[1]!,
      nIvc[2]!,
      x,
      y,
      z,
      0,
      Structure.Ivc,
    );
    return true;
  }
  if (dHv < 0.03 || inHvConfluence) {
    const nHv = capsuleNormal(x, y, z, A.hvA.x, A.hvA.y, A.hvA.z, A.hvB.x, A.hvB.y, A.hvB.z, 0, 0, 1);
    if (fine) venousSegmentDistance(A, rHv, true, x, y, z, nHv);
    if (dHv < 0 || inHvConfluence) {
      setSample(out, Tissue.Blood, Math.min(dHv, dCavaJoin), nHv[0]!, nHv[1]!, nHv[2]!, x, y, z, 0, Structure.HepaticVein);
      return true;
    }
    setSample(
      out,
      Tissue.Liver,
      -Math.min(dHv, 0.03 - dHv),
      nHv[0]!,
      nHv[1]!,
      nHv[2]!,
      x,
      y,
      z,
      0,
      Structure.HepaticVein,
    );
    return true;
  }
  return false;
}
