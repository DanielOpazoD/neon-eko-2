import { ROOT_EXCURSION, type HeartPose } from '@/simulator/anatomy/heartModel';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { smoothstep, type Vec3 } from '@/core/vec3';
import { mitralFreeEdge } from '@/simulator/anatomy/mitralValve';
import { aorticCuspTip } from '@/simulator/anatomy/aorticValve';
import { atrialScale } from '@/simulator/anatomy/classify/atria';
import {
  FLOW_MASK_ALL,
  FLOW_MASK_AR_JET,
  FLOW_MASK_AR_PISA,
  FLOW_MASK_MR_JET,
  FLOW_MASK_MR_PISA,
  type FlowFieldParams,
} from './flowField';
import {
  convergenceWeight,
  fadeOut,
  FAST_JET_SHEAR,
  JET_DECAY_B,
  freeJetCentreline,
  jetProfile,
  jetReach,
  type FlowSample,
  type DiastolicRay,
} from './jetProfiles';

export { samplePulmonaryVeins } from './pulmonaryVeinsFlow';
export {
  lvIsoTransientCmps,
  prepareClutterContext,
  RA_VESTIBULE_CM,
  rvIsoTransientCmps,
  sampleClutterAxialVelocity,
  sampleLeafletVelocity,
  sampleTissueVelocity,
  type ClutterContext,
} from './tissueClutterVelocity';

/**
 * Initial 3D unit direction (heart frame, into the LA) of a mitral regurgitant jet from its
 * declared eccentricity angle `mrJetDirRad`:
 * - `|angle| < 0.05`: symmetric central jet `(0, 0, -1)` (functional MR).
 * - `angle < 0` (posterior leaflet prolapse): anteromedial (`-x` septal, `+y` anterior toward aortic root).
 * - `angle > 0` (SAM-related MR): posterolateral (`+x` lateral, `-y` posterior toward posterior LA wall).
 * Preserves exact `z = -cos(angle)` so apical CW alignment stays consistent with the declared angle.
 */
export function mrJetInitialDirection(mrJetDirRad: number): { x: number; y: number; z: number } {
  const theta = Math.abs(mrJetDirRad);
  if (theta < 0.05) return { x: 0, y: 0, z: -1 };
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  if (mrJetDirRad < 0) {
    // Posterior P2 leaflet prolapse: anteromedial toward the aortic root (+y) and IAS (-x), aligned
    // closely with the canonical PLAX long-axis plane so the vena contracta bridges continuously to the Coanda jet.
    return { x: -0.55 * sinT, y: 0.835165 * sinT, z: -cosT };
  }
  // SAM-related MR: posterolateral toward the posterior LA wall (-y) and lateral wall (+x)
  return { x: 0.64 * sinT, y: -0.768375 * sinT, z: -cosT };
}

/** The slit spans a fixed fraction of the annular diameter, so gap height
 * scales with EROA/R. Once it exceeds the leaflet-guided thickness, the
 * wider stream has a smaller transverse kinetic-energy fraction (sin² θ).
 * Preserve the pressure speed and the direction of the eccentric turn. */
export function mitralJetAngle(p: FlowFieldParams, hp: HeartPose): number {
  const area = hp.state.mrEffectiveAreaCm2 ?? 0;
  if (!p.mrProlapseGapCm || area <= 0) return p.mrJetDirRad;
  const guided = p.mrProlapseGapCm * hp.valves.mitral.R / area;
  return guided >= 1 ? p.mrJetDirRad : Math.asin(Math.sin(p.mrJetDirRad) * Math.sqrt(guided));
}

/**
 * Intersection and tangential path of an eccentric MR jet on the active anatomy's
 * blood boundary at this phase. The stored radial samples register the arc to that wall.
 */
interface MrWallFrame {
  radialScale: Float64Array;
  /** Body centre and radii (cm), heart frame. */
  cx: number;
  cy: number;
  cz: number;
  rx: number;
  ry: number;
  rz: number;
  /** Mean radius (cm): arc lengths and lateral distances on the wall. */
  rm: number;
  /** Distance along the jet's initial direction from the orifice to the wall (cm). */
  hitAlong: number;
  /** Impact point on the unit sphere of the body's normalized coordinates, the tangent the jet leaves it along, binormal. */
  hx: number;
  hy: number;
  hz: number;
  tx: number;
  ty: number;
  tz: number;
  bx: number;
  by: number;
  bz: number;
}

/** Wall-jet decay length (cm): U(s) = U₀·(s0 / (s + s0))^½ along the wall (Glauert's plane wall jet). */
const MR_WALL_S0_CM = 1.0;
/** Direction of the wall jet at the last sample (unit, heart frame): no allocation per sample. */
const MR_WALL_DIR = { x: 0, y: 0, z: 0, attachment: 0 };

const WALL_STEP_CM = 0.5;
// Anterior P2 leakage turns towards the septal wall as the free shear layer
// entrains blood. Use a transverse slope in the annular plane, perpendicular
// to the launch axis, so distance projected on that axis stays unchanged.
// Limit the turn to ~17° in the annular plane. A 1:2 slope carried
// the core too far medially before the wall took over at the aortic ridge.
const SEPTAL_TURN = 0.3;
const TURN_START_CM = 0.5;
const TURN_END_CM = 1.5;
const TURN_CENTRE_CM = (TURN_START_CM + TURN_END_CM) / 2;
const wallFrames = new WeakMap<HeartPose, { flow: FlowFieldParams; wall: MrWallFrame | null }>();
type BloodAt = (x: number, y: number, z: number) => boolean;

/** First exit from connected atrial blood along the ray, refined to submillimetre accuracy. */
function wallExit(
  blood: BloodAt,
  x: number,
  y: number,
  z: number,
  dx: number,
  dy: number,
  dz: number,
  inside: number,
  max: number,
): number | null {
  const at = (r: number) => blood(x + r * dx, y + r * dy, z + r * dz);
  let lo = inside;
  if (!at(lo)) return null;
  for (let hi = lo + 0.3; hi <= max + 0.3; hi += 0.3) {
    if (at(hi)) {
      lo = hi;
      continue;
    }
    let outer = hi;
    for (let i = 0; i < 5; i++) {
      const mid = (lo + outer) / 2;
      if (at(mid)) lo = mid;
      else outer = mid;
    }
    return (lo + outer) / 2;
  }
  return null;
}

function mrWallFrame(
  p: FlowFieldParams,
  hp: HeartPose,
  ox: number,
  oy: number,
  oz: number,
  dir: Vec3,
) {
  const saved = wallFrames.get(hp);
  if (saved?.flow === p) return saved.wall;
  const wall = buildMrWallFrame(p, hp, ox, oy, oz, dir);
  wallFrames.set(hp, { flow: p, wall });
  return wall;
}

function buildMrWallFrame(
  p: FlowFieldParams,
  hp: HeartPose,
  ox: number,
  oy: number,
  oz: number,
  dir: { x: number; y: number; z: number },
): MrWallFrame | null {
  const pv = p.pulmonaryVeins;
  const la = pv.laCenter,
    lr = pv.laR;
  const zTop = la.z - lr.z;
  const zBottom = hp.zAnn + 0.25;
  const bo = atrialScale(hp.laBooster, pv.laReservoir, hp.state.contraction);
  let rx = lr.x * bo,
    ry = lr.y * bo,
    rz = (zBottom - zTop) / 2;
  const blood = p.atrialBloodAt?.(hp);
  if (!blood) return null;
  if (dir.x < 0) {
    // Beyond the turn the integrated smoothstep is s - TURN_CENTRE_CM.
    // Intersect that same line with the measured wall, not the launch ray.
    const tx = -dir.y * SEPTAL_TURN, ty = dir.x * SEPTAL_TURN;
    ox -= tx * TURN_CENTRE_CM;
    oy -= ty * TURN_CENTRE_CM;
    dir = { x: dir.x + tx, y: dir.y + ty, z: dir.z };
  }
  let start = 0.2;
  while (start < 2.5 && !blood(ox + start * dir.x, oy + start * dir.y, oz + start * dir.z))
    start += 0.15;
  const hit = wallExit(blood, ox, oy, oz, dir.x, dir.y, dir.z, start, 5.8);
  if (hit === null || hit < 0.6 || hit > 5.7) return null;
  let cx = la.x,
    cy = la.y,
    cz = (zTop + zBottom) / 2;
  if (!blood(cx, cy, cz)) {
    const inner = (start + hit) / 2;
    cx = ox + inner * dir.x;
    cy = oy + inner * dir.y;
    cz = oz + inner * dir.z;
  }
  const hx = ox + hit * dir.x - cx,
    hy = oy + hit * dir.y - cy,
    hz = oz + hit * dir.z - cz;
  const fit = Math.hypot(hx / rx, hy / ry, hz / rz);
  rx *= fit;
  ry *= fit;
  rz *= fit;
  if (!(rx > 0.3 && ry > 0.3 && rz > 0.3)) return null;
  // Parameterize the local arc through the measured impact. Each point on the arc is then
  // placed on the actual blood boundary; the radii only set its angular parameterization.
  const qdx = dir.x / rx,
    qdy = dir.y / ry,
    qdz = dir.z / rz;
  const a = qdx * qdx + qdy * qdy + qdz * qdz;
  const ux = hx / rx,
    uy = hy / ry,
    uz = hz / rz;
  // the tangent the jet keeps at the wall: its direction (normalized coordinates) less the wall-normal part, or toward
  // the roof when it meets the wall head on
  const dl = Math.sqrt(a);
  let tx = qdx / dl,
    ty = qdy / dl,
    tz = qdz / dl;
  const dn = tx * ux + ty * uy + tz * uz;
  tx -= dn * ux;
  ty -= dn * uy;
  tz -= dn * uz;
  let tl = Math.hypot(tx, ty, tz);
  if (tl < 0.15) {
    // toward the roof (−z), less its wall-normal part
    tx = uz * ux;
    ty = uz * uy;
    tz = -1 + uz * uz;
    tl = Math.hypot(tx, ty, tz);
    if (tl < 1e-6) {
      tx = 1 - ux*ux; ty = -ux*uy; tz = -ux*uz;
      tl = Math.hypot(tx, ty, tz);
    }
  }
  tx /= tl;
  ty /= tl;
  tz /= tl;
  const rm = Math.cbrt(rx * ry * rz);
  const radialScale = new Float64Array(14);
  for (let i = 0; i < radialScale.length; i++) {
    const phi = (i * WALL_STEP_CM) / rm,
      c = Math.cos(phi),
      sn = Math.sin(phi);
    const gx = (ux * c + tx * sn) * rx,
      gy = (uy * c + ty * sn) * ry,
      gz = (uz * c + tz * sn) * rz;
    const radius = Math.hypot(gx, gy, gz);
    const r = wallExit(
      blood,
      cx,
      cy,
      cz,
      gx / radius,
      gy / radius,
      gz / radius,
      0,
      Math.max(8, radius + 2),
    );
    if (r === null) return null;
    radialScale[i] = r / radius;
  }
  return {
    radialScale,
    cx,
    cy,
    cz,
    rx,
    ry,
    rz,
    rm,
    hitAlong: hit,
    hx: ux,
    hy: uy,
    hz: uz,
    tx,
    ty,
    tz,
    bx: uy * tz - uz * ty,
    by: uz * tx - ux * tz,
    bz: ux * ty - uy * tx,
  };
}

/**
 * Speed (m/s) of the MR wall jet at (x, y, z), its direction left in MR_WALL_DIR: a Glauert wall jet past the impact,
 * its centre `dc` off the wall in a sheet of half-thickness `delta`, spreading along the wall over a lateral half-width
 * `b` that fans out fastest near impact, decaying as (s0 / (s + s0))^½ around the dome.
 */
function wallSegment(w: MrWallFrame, s: number): number {
  return Math.min(w.radialScale.length - 2, Math.max(0, Math.floor(s / WALL_STEP_CM)));
}
function wallScale(w: MrWallFrame, i: number, s: number): number {
  const t = Math.max(0, Math.min(1, s / WALL_STEP_CM - i));
  return w.radialScale[i]! * (1 - t) + w.radialScale[i + 1]! * t;
}

/** The wall-normal velocity maximum stays within a few mm of the atrial endocardium. */
function wallStandOff(s: number): number {
  return 0.22 + 0.025 * Math.max(0, s);
}

function sampleMrWallJet(
  w: MrWallFrame,
  x: number,
  y: number,
  z: number,
  vImpact: number,
  rImpact: number,
): number {
  const qx = (x - w.cx) / w.rx,
    qy = (y - w.cy) / w.ry,
    qz = (z - w.cz) / w.rz;
  const rn = Math.hypot(qx, qy, qz);
  if (rn < 0.1) return 0;
  const px = qx / rn,
    py = qy / rn,
    pz = qz / rn;
  const along = px * w.tx + py * w.ty + pz * w.tz;
  const toward = px * w.hx + py * w.hy + pz * w.hz;
  const phi = Math.atan2(along, toward);
  const s = phi * w.rm;
  if (s < -0.4 || s > 5.6) return 0;
  const sp = Math.max(0, s);
  // distance to the wall along the body's radius through the point, and across the jet's plane on the wall
  const radial = Math.hypot(x - w.cx, y - w.cy, z - w.cz);
  const k = wallSegment(w, sp),
    factor = wallScale(w, k, sp);
  const dWall = (factor / rn - 1) * radial;
  if (dWall < 0) return 0;
  const off = Math.asin(Math.max(-1, Math.min(1, px * w.bx + py * w.by + pz * w.bz))) * w.rm;
  const delta = 0.47 + 0.08 * sp;
  const dc = wallStandOff(sp);
  // Rapid lateral deflection at impact, then a bounded sheet on the curved
  // atrial wall. Linear widening can re-enter the section far past impact.
  const b = Math.max(0.35, rImpact) + 1.55 * (1 - Math.exp(-1.6 * sp));
  const fn = Math.exp(-((dWall - dc) * (dWall - dc)) / (delta * delta));
  const fl = Math.exp(-(off * off) / (b * b));
  const v =
    vImpact *
    Math.sqrt(MR_WALL_S0_CM / (sp + MR_WALL_S0_CM)) *
    fn *
    fl *
    smoothstep(-0.4, 0.2, s) *
    fadeOut(sp, 3.5, 5.6);
  if (v <= 0.03) return 0;
  // the great ellipse's tangent at the point, back to the heart frame
  const sinP = Math.sin(phi),
    cosP = Math.cos(phi);
  const slope = ((w.radialScale[k + 1]! - w.radialScale[k]!) * w.rm) / WALL_STEP_CM;
  const gx = ((-w.hx * sinP + w.tx * cosP) * factor + (w.hx * cosP + w.tx * sinP) * slope) * w.rx,
    gy = ((-w.hy * sinP + w.ty * cosP) * factor + (w.hy * cosP + w.ty * sinP) * slope) * w.ry,
    gz = ((-w.hz * sinP + w.tz * cosP) * factor + (w.hz * cosP + w.tz * sinP) * slope) * w.rz;
  const gl = Math.hypot(gx, gy, gz) || 1;
  MR_WALL_DIR.x = gx / gl;
  MR_WALL_DIR.y = gy / gl;
  MR_WALL_DIR.z = gz / gl;
  MR_WALL_DIR.attachment = fn * fl * smoothstep(0, 0.7, s);
  return v;
}

/**
 * The centre of the MR wall jet `s` cm along the wall past its impact (heart frame), the inward-facing... outward wall
 * normal there (unit), and where the free jet met the wall: null for a central jet or one that never reaches the wall.
 * For tests and teaching overlays.
 */
export function mrWallJetCentre(
  p: FlowFieldParams,
  hp: HeartPose,
  s: number,
): {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
  hitAlong: number;
} | null {
  const angle = mitralJetAngle(p, hp);
  if (smoothstep(0.18, 0.55, Math.abs(angle)) <= 0) return null;
  const dir = mrJetInitialDirection(angle);
  const o = mitralRegurgitantOrigin(p, hp);
  const w = mrWallFrame(p, hp, o.x, o.y, o.z, dir);
  if (!w) return null;
  const phi = s / w.rm;
  const ux = w.hx * Math.cos(phi) + w.tx * Math.sin(phi),
    uy = w.hy * Math.cos(phi) + w.ty * Math.sin(phi),
    uz = w.hz * Math.cos(phi) + w.tz * Math.sin(phi);
  const gx = ux * w.rx,
    gy = uy * w.ry,
    gz = uz * w.rz;
  const gl = Math.hypot(gx, gy, gz);
  const i = wallSegment(w, s);
  const k = wallScale(w, i, s) - wallStandOff(s) / gl;
  // Normal of the fitted sheet. Its longitudinal tangent includes the change in
  // measured wall radius along the arc.
  const factor = wallScale(w, i, s),
    slope = ((w.radialScale[i + 1]! - w.radialScale[i]!) * w.rm) / WALL_STEP_CM;
  const tx = ((-w.hx * Math.sin(phi) + w.tx * Math.cos(phi)) * factor + ux * slope) * w.rx;
  const ty = ((-w.hy * Math.sin(phi) + w.ty * Math.cos(phi)) * factor + uy * slope) * w.ry;
  const tz = ((-w.hz * Math.sin(phi) + w.tz * Math.cos(phi)) * factor + uz * slope) * w.rz;
  const dot =
    ((ux / w.rx) * tx + (uy / w.ry) * ty + (uz / w.rz) * tz) / (tx * tx + ty * ty + tz * tz || 1);
  const nx = ux / w.rx - dot * tx,
    ny = uy / w.ry - dot * ty,
    nz = uz / w.rz - dot * tz;
  const nl = Math.hypot(nx, ny, nz) || 1;
  return {
    x: w.cx + gx * k,
    y: w.cy + gy * k,
    z: w.cz + gz * k,
    nx: nx / nl,
    ny: ny / nl,
    nz: nz / nl,
    hitAlong: w.hitAlong,
  };
}

const orifices = new WeakMap<HeartPose, { prolapse: boolean; point: Vec3 }>();

/** Effective opening between the facing A2/P2 free edges in the flow sampler's unswung coordinates. */
export function mitralRegurgitantOrigin(p: FlowFieldParams, hp: HeartPose): Vec3 {
  const prolapse = !!p.mrProlapseGapCm;
  const cached = orifices.get(hp);
  if (cached?.prolapse === prolapse) return cached.point;
  const tips = ([0, 1] as const).map((l) => {
    const point: [number, number, number] = [0, 0, 0];
    mitralFreeEdge(hp.valves.mitral, l, 0, point);
    point[0] += hp.swingX;
    return point;
  });
  const a = tips[0]!,
    b = tips[1]!;
  const samBlend = hp.valves.mitral.samBlend;
  let point: Vec3;
  if (prolapse) {
    // The initial slit recruits on the anterolateral half of P2. As the
    // full scallop opens, its centre returns to the midline. Follow the
    // same quadratic coaptation arc as the finite-aperture Color sampler.
    const mv = hp.valves.mitral;
    const u = hp.state.ejectionProgress ?? 1;
    const slit = smoothstep(0.22, 0.33, u);
    const side = 0.20 * mv.R * slit * (1 - smoothstep(0.33, 0.39, u));
    const arch = 0.31 * side * side / mv.R;
    // The raised posterior margin guides the stream. Keep the focus
    // inside the measured gap as P2 separates from the stationary A2.
    point = {
      x: (a[0] + b[0]) * 0.5 - hp.swingX + side * mv.uy + arch * mv.ux,
      y: (a[1] + b[1]) * 0.5 - side * mv.ux + arch * mv.uy,
      z: (a[2] + b[2]) * 0.5 + (b[2] - a[2]) * 0.18 * slit,
    };
  } else if (samBlend > 0) {
    // During SAM, the anterior leaflet tip swings anteriorly/apically into the LVOT while the
    // posterior coaptation leak stays anchored near the posterior leaflet tip / annular plane.
    const samW = Math.min(1, samBlend);
    const wPostXY = 0.5 + 0.12 * samW;
    const wPostZ = 0.5 + 0.22 * samW;
    point = {
      x: a[0] * (1 - wPostXY) + b[0] * wPostXY - hp.swingX,
      y: a[1] * (1 - wPostXY) + b[1] * wPostXY,
      z: Math.min(hp.zAnn + 0.85, a[2] * (1 - wPostZ) + b[2] * wPostZ),
    };
  } else {
    point = {
      x: (a[0] + b[0]) * 0.5 - hp.swingX,
      y: (a[1] + b[1]) * 0.5,
      z: (a[2] + b[2]) * 0.5,
    };
  }
  orifices.set(hp, { prolapse, point });
  return point;
}

/** Across the annular chamber-label seam, follow the leak. The anterior
 * leaflet moves towards the LVOT during SAM, away from this tract. */
export function inMitralPocket(hp: HeartPose, dx: number, dy: number, dz: number): boolean {
  if (Math.abs(dz) >= 1.1) return false;
  const mv = hp.valves.mitral;
  if (mv.samBlend <= 0) return dx * dx + dy * dy < 0.75 ** 2;
  const posterior = Math.max(0, -dz) * 0.62;
  const ap = dx * mv.ux + dy * mv.uy;
  const lateral = dy * mv.ux - dx * mv.uy;
  return (ap + posterior) ** 2 + lateral ** 2 < 0.49 ** 2;
}

/** Posterior clearance at the annular plane, in vena contracta radii. */
const P2_CLEARANCE = 0.70;

/** Occlusion at the ventricular entrance to the coaptation pocket. The posterior
 * scallop of a prolapsing valve shields the back of the sink. Project the finite
 * orifice onto the mitral AP axis and reopen the cone beyond the annulus. During
 * SAM it is the anterior leaflet that separates convergence from the LVOT. */
export function mitralInletWeight(hp: HeartPose, o: Vec3, dx: number, dy: number, dz: number, prolapse: boolean): number {
  const mv = hp.valves.mitral;
  const ap = dx * mv.ux + dy * mv.uy;
  if (mv.samBlend > 0) return 1 - smoothstep(0.24, 0.48, ap);
  if (!prolapse && o.z >= hp.zAnn) return 1;
  const radius = Math.sqrt((hp.state.mrEffectiveAreaCm2 ?? 0) / Math.PI);
  if (radius === 0) return 0;
  // The P2 margin shields the posterior saddle even when the effective
  // opening is still apical to the annular plane during slit recruitment.
  const depth = Math.max(prolapse ? mv.saddle : 0, hp.zAnn - o.z);
  const opening = 0.28 + (P2_CLEARANCE - 0.28) * smoothstep(0.55 * depth, depth, dz);
  const clearance = ap + radius * opening + 0.32 * Math.max(0, dz - depth);
  return smoothstep(0, 0.09 * radius, clearance);
}

export interface AorticFlowFrame {
  centre: Vec3;
  axis: Vec3;
}
/** Half-speed radius of the vena contracta inside the finite cusp shear layer,
 * as a fraction of the circular-equivalent opening. */
export const AR_NECK_SCALE = 0.8;
const aorticTips = new WeakMap<HeartPose, { flow: FlowFieldParams; frame: AorticFlowFrame | null }>();

/** The free margins bound the residual orifice. The flow sampler uses unswung coordinates. */
export function aorticRegurgitantFrame(flow: FlowFieldParams, pose: HeartPose): AorticFlowFrame | null {
  const cached = aorticTips.get(pose);
  if (cached?.flow === flow) return cached.frame;
  const t = aorticCuspTip(pose.valves.aortic, pose.valves.root, 0).t;
  const axis = flow.avAxis;
  const frame: AorticFlowFrame = {
    axis,
    centre: {
      x: flow.avCenter.x + t * axis.x,
      y: flow.avCenter.y + t * axis.y,
      z: flow.avCenter.z + ROOT_EXCURSION * pose.zAnn + t * axis.z,
    },
  };
  aorticTips.set(pose, { flow, frame });
  return frame;
}

/**
 * Per-pose boundary-registered geometry for the diastolic AR jet in the active LVOT/LV cavity:
 * caches the transverse AML–IVS unit vector `bu` (+bu anterior/IVS, −bu posterior/AML),
 * the instantaneous 3D open AML free-edge coordinates `(amlTipAlong, amlTipD)`, and the
 * measured anterior (IVS) and posterior (AML/LV) blood boundaries along `bu`.
 */
interface ArCoandaFrame {
  /** Unit transverse vector perpendicular to `avAxis`, pointing anteriorly (+y) toward IVS. */
  bux: number;
  buy: number;
  buz: number;
  /** Binormal unit vector perpendicular to both `avAxis` and `bu`. */
  latX: number;
  latY: number;
  latZ: number;
  /** Instantaneous open anterior mitral leaflet free-edge tip in AR frame (cm). */
  amlTipAlong: number;
  amlTipD: number;
  /** Protrusion weight [0, 1] when the open AML tip rises into the central AR jet path. */
  amlProtrusion: number;
  /** Measured anterior (+bu, IVS) and posterior (−bu, AML/LV wall) blood limits at 0.5 cm steps (0..6 cm). */
  wallPos: Float64Array | null;
  wallNeg: Float64Array | null;
}

const AR_WALL_STEP_CM = 0.5;
const AR_WALL_SAMPLES = 13; // 0.0 .. 6.0 cm
const AR_AML_SLOPE_PROX = 0.148;
const AR_AML_TURN_START = 0.45;
const AR_AML_TURN_END = 1.65;
const AR_AML_TURN_MID = 0.5 * (AR_AML_TURN_START + AR_AML_TURN_END);
const AR_AML_TURN_SPAN = AR_AML_TURN_END - AR_AML_TURN_START;
// Across the mitral-tip inflow interface (1.8..3.1 cm) the open AML & oncoming filling stream
// gently moderate the posterior slope (keeping slope <= 0 monotonically) before resuming distally.
const AR_AML_INFLOW_DIP = 0.130;
const AR_AML_DIP_START = 1.75;
const AR_AML_DIP_END = 2.35;
const AR_AML_DIP_MID = 0.5 * (AR_AML_DIP_START + AR_AML_DIP_END);
const AR_AML_DIP_SPAN = AR_AML_DIP_END - AR_AML_DIP_START;
const AR_AML_DISTAL_RESUME = 0.160;
const AR_AML_DISTAL_START = 3.02;
const AR_AML_DISTAL_END = 3.82;
const AR_AML_DISTAL_MID = 0.5 * (AR_AML_DISTAL_START + AR_AML_DISTAL_END);
const AR_AML_DISTAL_SPAN = AR_AML_DISTAL_END - AR_AML_DISTAL_START;
const AR_WALL_S0_CM = 1.2;

const arCoandaFrames = new WeakMap<HeartPose, { flow: FlowFieldParams; frame: ArCoandaFrame }>();
const AR_TRAJ_TMP = { shift: 0, slope: 0, wallAttach: 0, wallDirSign: 0 };
const AR_AML_TIP_SCRATCH: [number, number, number] = [0, 0, 0];

/** Smooth C¹ soft minimum of (a, b) with blend radius k > 0. */
function softMinVal(a: number, b: number, k: number): number {
  const h = Math.max(0, k - Math.abs(a - b)) / k;
  return Math.min(a, b) - 0.25 * k * h * h;
}

/** Exact derivative blend weight wB ∈ [0, 1] of softMinVal(a, b, k): d/ds = (1 - wB)*a' + wB*b'. */
function softMinWeightB(a: number, b: number, k: number): number {
  return Math.max(0, Math.min(1, 0.5 + (a - b) / (2 * k)));
}

/** Smooth C¹ soft maximum of (a, b) with blend radius k > 0. */
function softMaxVal(a: number, b: number, k: number): number {
  return -softMinVal(-a, -b, k);
}

/** Exact derivative blend weight wB ∈ [0, 1] of softMaxVal(a, b, k): d/ds = (1 - wB)*a' + wB*b'. */
function softMaxWeightB(a: number, b: number, k: number): number {
  return Math.max(0, Math.min(1, 0.5 + (b - a) / (2 * k)));
}

/** Sample a 1D wall boundary table and its finite-difference slope at coordinate `s` (cm). */
function sampleWall1D(
  tab: Float64Array,
  stepCm: number,
  s: number,
): { val: number; slope: number } {
  const maxIdx = tab.length - 1;
  const f = Math.max(0, Math.min(maxIdx - 1e-6, s / stepCm));
  const i = Math.min(maxIdx - 1, Math.floor(f));
  const t = f - i;
  const v0 = tab[i]!;
  const v1 = tab[i + 1]!;
  const val = v0 + (v1 - v0) * t;
  // Smooth central difference across neighbouring stations so wall tangent stays C⁰/C¹ smooth
  const iPrev = Math.max(0, i - 1);
  const iNext = Math.min(maxIdx, i + 2);
  const s0 = (tab[Math.min(maxIdx, i + 1)]! - tab[iPrev]!) / ((Math.min(maxIdx, i + 1) - iPrev) * stepCm);
  const s1 = (tab[iNext]! - tab[i]!) / ((iNext - i) * stepCm);
  return { val, slope: s0 + (s1 - s0) * t };
}

function getArCoandaFrame(p: FlowFieldParams, hp: HeartPose, af: AorticFlowFrame): ArCoandaFrame {
  const cached = arCoandaFrames.get(hp);
  if (cached?.flow === p) return cached.frame;
  const ax = af.axis;
  const bx0 = -ax.x * ax.y;
  const by0 = 1 - ax.y * ax.y;
  const bz0 = -ax.z * ax.y;
  const bLen = Math.hypot(bx0, by0, bz0) || 1;
  const bux = bx0 / bLen;
  const buy = by0 / bLen;
  const buz = bz0 / bLen;
  // Right-handed binormal perpendicular to (-ax) and bu
  const latX = -ax.y * buz + ax.z * buy;
  const latY = -ax.z * bux + ax.x * buz;
  const latZ = -ax.x * buy + ax.y * bux;

  // Instantaneous 3D anterior mitral leaflet free-edge tip (unswung heart coordinates)
  mitralFreeEdge(hp.valves.mitral, 0, 0, AR_AML_TIP_SCRATCH);
  const tx = AR_AML_TIP_SCRATCH[0] - af.centre.x;
  const ty = AR_AML_TIP_SCRATCH[1] - af.centre.y;
  const tz = AR_AML_TIP_SCRATCH[2] - af.centre.z;
  const amlTipAlong = -(tx * ax.x + ty * ax.y + tz * ax.z);
  const amlTipD = tx * bux + ty * buy + tz * buz;
  const amlProtrusion = smoothstep(-0.15, 0.55, amlTipD);

  let wallPos: Float64Array | null = null;
  let wallNeg: Float64Array | null = null;
  const blood = p.lvBloodAt?.(hp);
  if (blood) {
    wallPos = new Float64Array(AR_WALL_SAMPLES);
    wallNeg = new Float64Array(AR_WALL_SAMPLES);
    let lastPos = 1.1;
    let lastNeg = -1.1;
    for (let i = 0; i < AR_WALL_SAMPLES; i++) {
      const s = i * AR_WALL_STEP_CM;
      const cx = af.centre.x - ax.x * s;
      const cy = af.centre.y - ax.y * s;
      const cz = af.centre.z - ax.z * s;
      // Seed inside blood near axis (fallback slightly anterior if open AML occupies d=0)
      let seedD = 0;
      if (!blood(cx, cy, cz)) {
        for (const tryD of [0.35, -0.35, 0.75, -0.75, 1.1]) {
          if (blood(cx + tryD * bux, cy + tryD * buy, cz + tryD * buz)) {
            seedD = tryD;
            break;
          }
        }
      }
      const sx = cx + seedD * bux;
      const sy = cy + seedD * buy;
      const sz = cz + seedD * buz;
      const hitPos = wallExit(blood, sx, sy, sz, bux, buy, buz, 0, 3.6);
      const hitNeg = wallExit(blood, sx, sy, sz, -bux, -buy, -buz, 0, 3.6);
      if (hitPos !== null) lastPos = seedD + hitPos;
      if (hitNeg !== null) lastNeg = seedD - hitNeg;
      wallPos[i] = lastPos;
      wallNeg[i] = lastNeg;
    }
  }

  const frame: ArCoandaFrame = {
    bux,
    buy,
    buz,
    latX,
    latY,
    latZ,
    amlTipAlong,
    amlTipD,
    amlProtrusion,
    wallPos,
    wallNeg,
  };
  arCoandaFrames.set(hp, { flow: p, frame });
  return frame;
}

/**
 * Compute AR centerline displacement `shift` (cm along +bu: anterior/IVS positive, posterior/AML negative),
 * exact C¹ slope `d(shift)/d(along)`, and wall-attachment fraction at station `along` (cm).
 * Strictly zero for `along <= 0.45 cm` so proximal vena contracta width and alignment stay invariant.
 */
function evalArTrajectory(
  p: FlowFieldParams,
  cf: ArCoandaFrame,
  along: number,
  out: typeof AR_TRAJ_TMP,
): void {
  out.shift = 0;
  out.slope = 0;
  out.wallAttach = 0;
  out.wallDirSign = 0;
  if (along <= AR_AML_TURN_START) return;

  const dirRad = p.arJetDirRad ?? 0;
  const isEccentric = Math.abs(dirRad) > 0.08;
  let shiftFree: number;
  let slopeFree: number;

  if (!isEccentric) {
    // Natural central-to-AML diastolic Coandă deflection (NO diastolic mitral.open self-cancellation!):
    // curves smoothly posteriorly toward the AML outflow face through the LVOT (0.45..2.0 cm),
    // rides alongside the mitral-tip inflow shear interface (2.0..3.4 cm) without invading the
    // lateral E-wave PW core, then resumes its posterior sweep deep into the mid-LV (3.4..5.5 cm).
    const u1 = Math.min(1, Math.max(0, (along - AR_AML_TURN_START) / AR_AML_TURN_SPAN));
    const d1 = u1 * u1 * (3 - 2 * u1);
    const v1 = u1 === 1 ? along - AR_AML_TURN_MID : AR_AML_TURN_SPAN * u1 * u1 * u1 * (1 - 0.5 * u1);
    const u2 = Math.min(1, Math.max(0, (along - AR_AML_DIP_START) / AR_AML_DIP_SPAN));
    const d2 = u2 * u2 * (3 - 2 * u2);
    const v2 = u2 === 1 ? along - AR_AML_DIP_MID : AR_AML_DIP_SPAN * u2 * u2 * u2 * (1 - 0.5 * u2);
    const u3 = Math.min(1, Math.max(0, (along - AR_AML_DISTAL_START) / AR_AML_DISTAL_SPAN));
    const d3 = u3 * u3 * (3 - 2 * u3);
    const v3 = u3 === 1 ? along - AR_AML_DISTAL_MID : AR_AML_DISTAL_SPAN * u3 * u3 * u3 * (1 - 0.5 * u3);
    shiftFree = -AR_AML_SLOPE_PROX * v1 + AR_AML_INFLOW_DIP * v2 - AR_AML_DISTAL_RESUME * v3;
    slopeFree = -AR_AML_SLOPE_PROX * d1 + AR_AML_INFLOW_DIP * d2 - AR_AML_DISTAL_RESUME * d3;
  } else {
    // Eccentric AR (positive = anterior toward IVS, negative = posterior toward AML/LV wall):
    // turns cleanly past the collimated VC neck (0.45 cm) at the declared eccentricity angle.
    const eccEnd = 1.35;
    const eccSpan = eccEnd - AR_AML_TURN_START;
    const eccMid = 0.5 * (AR_AML_TURN_START + eccEnd);
    const targetSlope = Math.tan(Math.max(-0.95, Math.min(0.95, dirRad)));
    const u = Math.min(1, Math.max(0, (along - AR_AML_TURN_START) / eccSpan));
    const deriv = u * u * (3 - 2 * u);
    const val = u === 1 ? along - eccMid : eccSpan * u * u * u * (1 - 0.5 * u);
    shiftFree = targetSlope * val;
    slopeFree = targetSlope * deriv;
    out.wallDirSign = dirRad > 0 ? 1 : -1;
  }

  let shift = shiftFree;
  let slope = slopeFree;

  // Boundary-registered Coandă clamping against the active LVOT/LV endocardial walls so the jet
  // glides along IVS (+bu) or AML/posterior LV (−bu) without cutting into myocardium.
  if (isEccentric && dirRad > 0 && cf.wallPos) {
    const wall = sampleWall1D(cf.wallPos, AR_WALL_STEP_CM, along);
    const bound = wall.val - 0.34;
    const k = 0.55;
    const wB = softMinWeightB(shift, bound, k);
    shift = softMinVal(shift, bound, k);
    slope = (1 - wB) * slope + wB * wall.slope;
    out.wallAttach = wB;
  } else if (cf.wallNeg && (isEccentric ? dirRad < 0 : along > AR_AML_TURN_START)) {
    const wall = sampleWall1D(cf.wallNeg, AR_WALL_STEP_CM, along);
    // For central AR, only clamp if the cavity wall actually closes within 0.35 cm of centerline
    // (leaves normal/dilated AR free-jet momentum conservation untouched while guarding narrow LVs).
    const standOff = isEccentric ? 0.34 : 0.35;
    const bound = wall.val + standOff;
    if (isEccentric || shift < bound + 0.35) {
      const k = isEccentric ? 0.55 : 0.35;
      const wB = softMaxWeightB(shift, bound, k);
      shift = softMaxVal(shift, bound, k);
      slope = (1 - wB) * slope + wB * wall.slope;
      if (isEccentric) out.wallAttach = wB;
    }
  }

  out.shift = shift;
  out.slope = slope;
}

/**
 * 3D centerline point and wall-attachment state of the diastolic AR jet at distance `along` (cm)
 * into the LVOT/LV (unswung heart coordinates). Exported for tests and verification.
 */
export function arJetCentre(
  p: FlowFieldParams,
  hp: HeartPose,
  along: number,
): {
  x: number;
  y: number;
  z: number;
  shiftCm: number;
  slope: number;
  wallAttach: number;
  amlTipAlong: number;
  amlTipD: number;
} | null {
  if (!(p.arEroCm2 > 0)) return null;
  const af = aorticRegurgitantFrame(p, hp);
  if (!af) return null;
  const cf = getArCoandaFrame(p, hp, af);
  evalArTrajectory(p, cf, Math.max(0, along), AR_TRAJ_TMP);
  return {
    x: af.centre.x - af.axis.x * along + cf.bux * AR_TRAJ_TMP.shift,
    y: af.centre.y - af.axis.y * along + cf.buy * AR_TRAJ_TMP.shift,
    z: af.centre.z - af.axis.z * along + cf.buz * AR_TRAJ_TMP.shift,
    shiftCm: AR_TRAJ_TMP.shift,
    slope: AR_TRAJ_TMP.slope,
    wallAttach: AR_TRAJ_TMP.wallAttach,
    amlTipAlong: cf.amlTipAlong,
    amlTipD: cf.amlTipD,
  };
}

/**
 * Per-pose boundary-registered RA endocardial geometry for systolic TR jets (IAS medial wall and
 * lateral RA free wall, measured once per `HeartPose` from `p.raBloodAt` via `wallExit`).
 */
export interface TrWallFrame {
  ox: number;
  oy: number;
  oz: number;
  /** Medial (IAS, +x) and lateral (−x) RA blood limits at 0.5 cm steps along −z (dzj = 0..6 cm). */
  xIas: Float64Array;
  xLat: Float64Array;
  /** Maximum dzj (cm) where RA cavity blood remains present near the jet corridor. */
  roofDzj: number;
}

const TR_WALL_STEP_CM = 0.5;
const TR_WALL_SAMPLES = 13; // dzj = 0.0 .. 6.0 cm
const trWallFrames = new WeakMap<HeartPose, { flow: FlowFieldParams; wall: TrWallFrame | null }>();

export interface TrCoandaState {
  centerX: number;
  slopeX: number;
  wallAttach: number;
  /** Active RA wall coordinate (IAS or lateral) and its local slope dx/d(dzj). */
  wallX: number;
  wallSlope: number;
  /** +1 when hugging IAS (+x), −1 when hugging lateral RA wall (−x), 0 for trace/central. */
  wallSide: number;
  hasWall: boolean;
}

export const TR_COANDA_TMP: TrCoandaState = {
  centerX: 0,
  slopeX: 0,
  wallAttach: 0,
  wallX: 0,
  wallSlope: 0,
  wallSide: 0,
  hasWall: false,
};

export function trWallFrame(
  p: FlowFieldParams,
  hp: HeartPose,
  ox: number,
  oy: number,
  oz: number,
): TrWallFrame | null {
  const saved = trWallFrames.get(hp);
  if (
    saved?.flow === p &&
    (saved.wall === null ||
      (saved.wall.ox === ox && saved.wall.oy === oy && saved.wall.oz === oz))
  ) {
    return saved.wall;
  }
  const blood = p.raBloodAt?.(hp);
  if (!blood) {
    trWallFrames.set(hp, { flow: p, wall: null });
    return null;
  }
  const xIas = new Float64Array(TR_WALL_SAMPLES);
  const xLat = new Float64Array(TR_WALL_SAMPLES);
  let lastIas = ox + 2.6;
  let lastLat = ox - 2.0;
  let roofDzj = 0;
  let seedX = ox;
  for (let i = 0; i < TR_WALL_SAMPLES; i++) {
    const dzj = i * TR_WALL_STEP_CM;
    const z = oz - dzj;
    let sx = seedX;
    let found = blood(sx, oy, z);
    if (!found) {
      for (const tryDx of [0, 0.4, -0.4, 0.8, 1.2, -0.8, 1.6, 2.0]) {
        if (blood(ox + tryDx, oy, z)) {
          sx = ox + tryDx;
          found = true;
          break;
        }
      }
    }
    if (found) {
      const hitPos = wallExit(blood, sx, oy, z, 1, 0, 0, 0, 4.8);
      const hitNeg = wallExit(blood, sx, oy, z, -1, 0, 0, 0, 4.8);
      if (hitPos !== null) lastIas = sx + hitPos;
      if (hitNeg !== null) lastLat = sx - hitNeg;
      seedX = 0.5 * (lastIas + lastLat);
      roofDzj = dzj;
    } else if (i > 2 && roofDzj > 0) {
      // Past the RA roof: pull bounds gently toward the roof midpoint so distal clamping stays inside RA
      lastIas = lastIas * 0.75 + seedX * 0.25;
      lastLat = lastLat * 0.75 + seedX * 0.25;
    }
    xIas[i] = lastIas;
    xLat[i] = lastLat;
  }
  if (roofDzj < 1.5) {
    trWallFrames.set(hp, { flow: p, wall: null });
    return null;
  }
  for (let i = 0; i < 3; i++) {
    const z = oz - i * TR_WALL_STEP_CM;
    if (!blood(ox, oy, z)) {
      xIas[i] = xIas[2]!;
      xLat[i] = xLat[2]!;
    }
  }
  const wall: TrWallFrame = { ox, oy, oz, xIas, xLat, roofDzj };
  trWallFrames.set(hp, { flow: p, wall });
  return wall;
}

const TR_VC_HOLD_CM = 0.45;

/**
 * Evaluate the boundary-registered Coandă trajectory of a systolic TR jet at atrial depth `dzj` (cm).
 * - Strictly straight along −z (`centerX = ox, slopeX = 0`) for `dzj <= 0.45 cm` (preserves VC & CW peak).
 * - Moderate-severe functional TR (`trEro >= 0.20`) and IAS-eccentric TR (`trJetDirRad >= 0`) curve smoothly
 *   medially (+x) toward the interatrial septum, attaching smoothly along `xIas(dzj)` and curving inward
 *   with the RA roof without bleeding outside the RA cavity.
 * - Lateral-eccentric TR (`trJetDirRad < -0.08`) curves toward and attaches along `xLat(dzj)`.
 */
export function evalTrCoanda(
  p: FlowFieldParams,
  hp: HeartPose,
  ox: number,
  oy: number,
  oz: number,
  dzj: number,
  trEro: number,
  out: TrCoandaState = TR_COANDA_TMP,
  tentCm = 0,
): TrCoandaState {
  out.centerX = ox;
  out.slopeX = 0;
  out.wallAttach = 0;
  out.wallX = ox + 2.8;
  out.wallSlope = 0;
  out.wallSide = 0;
  out.hasWall = false;
  if (trEro <= 0 || dzj <= TR_VC_HOLD_CM) return out;

  const dirRad = p.trJetDirRad ?? 0;
  const isLateralEcc = dirRad < -0.08;
  const isMedialEcc = dirRad > 0.08;
  const wall = trWallFrame(p, hp, ox, oy, oz);
  out.hasWall = wall !== null;

  let shiftFree: number;
  let slopeFree: number;

  if (isLateralEcc) {
    // Eccentric lateral-wall TR (−x): turns past VC neck toward the RA free wall
    const span = 0.95;
    const mid = TR_VC_HOLD_CM + 0.5 * span;
    const targetSlope = Math.tan(Math.max(-0.95, dirRad));
    const u = Math.min(1, Math.max(0, (dzj - TR_VC_HOLD_CM) / span));
    const deriv = u * u * (3 - 2 * u);
    const val = u === 1 ? dzj - mid : span * u * u * u * (1 - 0.5 * u);
    shiftFree = targetSlope * val;
    slopeFree = targetSlope * deriv;
    out.wallSide = -1;
  } else {
    // Functional IAS-curving TR (or explicitly IAS-eccentric TR):
    // Keep the proximal transannular CW core (through the tenting funnel + 0.55 cm into the RA)
    // gently aligned along −z so A4C vs RV-focused CW envelopes stay anatomically distinct, then
    // sweep smoothly and decisively toward the IAS (+x) across the mid-to-distal RA cavity.
    const sev = smoothstep(0.15, 0.28, trEro);
    const s1 = trEro >= 0.2 ? 0.055 : 0.035;
    const span1 = 1.75; // 0.45 -> 2.20 cm
    const mid1 = TR_VC_HOLD_CM + 0.5 * span1;
    const u1 = Math.min(1, Math.max(0, (dzj - TR_VC_HOLD_CM) / span1));
    const d1 = u1 * u1 * (3 - 2 * u1);
    const v1 = u1 === 1 ? dzj - mid1 : span1 * u1 * u1 * u1 * (1 - 0.5 * u1);

    const eccBoost = isMedialEcc ? Math.tan(Math.min(0.95, dirRad)) : 0;
    const s2 = 0.84 * sev + eccBoost;
    const start2 = isMedialEcc ? 0.65 : 1.24 + Math.max(0, tentCm);
    const span2 = isMedialEcc ? 1.0 : 1.22;
    const mid2 = start2 + 0.5 * span2;
    const u2 = Math.min(1, Math.max(0, (dzj - start2) / span2));
    const d2 = u2 * u2 * (3 - 2 * u2);
    const v2 = u2 === 1 ? dzj - mid2 : span2 * u2 * u2 * u2 * (1 - 0.5 * u2);

    shiftFree = s1 * v1 + s2 * v2;
    slopeFree = s1 * d1 + s2 * d2;
    out.wallSide = 1;
  }

  let centerX = ox + shiftFree;
  let slopeX = slopeFree;

  if (wall) {
    if (out.wallSide > 0) {
      const ias = sampleWall1D(wall.xIas, TR_WALL_STEP_CM, dzj);
      out.wallX = ias.val;
      out.wallSlope = ias.slope;
      const standOff = isMedialEcc ? 0.36 : 0.56;
      const bound = ias.val - standOff;
      const k = 0.75;
      const wB = softMinWeightB(centerX, bound, k);
      centerX = softMinVal(centerX, bound, k);
      slopeX = (1 - wB) * slopeX + wB * ias.slope;
      out.wallAttach = wB;
    } else if (out.wallSide < 0) {
      const lat = sampleWall1D(wall.xLat, TR_WALL_STEP_CM, dzj);
      out.wallX = lat.val;
      out.wallSlope = lat.slope;
      const standOff = 0.36;
      const bound = lat.val + standOff;
      const k = 0.65;
      const wB = softMaxWeightB(centerX, bound, k);
      centerX = softMaxVal(centerX, bound, k);
      slopeX = (1 - wB) * slopeX + wB * lat.slope;
      out.wallAttach = wB;
    }
  }

  out.centerX = centerX;
  out.slopeX = slopeX;
  return out;
}

/**
 * 3D centerline point and IAS/wall-attachment state of the systolic TR jet at atrial depth `dzj` (cm)
 * (unswung heart coordinates). Exported for tests and verification.
 */
export function trJetCentre(
  p: FlowFieldParams,
  hp: HeartPose,
  ox: number,
  oy: number,
  oz: number,
  dzj: number,
  annZ = oz - 0.3,
): {
  x: number;
  y: number;
  z: number;
  shiftXCm: number;
  slopeX: number;
  wallAttach: number;
  wallX: number;
  hasWall: boolean;
} {
  const trEro = p.trEroCm2 ?? 0;
  const dilated = smoothstep(0.15, 0.3, trEro) * smoothstep(1.6, 2.2, p.tvR);
  const tent = dilated * Math.max(0, oz - annZ - 0.3);
  const st = evalTrCoanda(p, hp, ox, oy, oz, Math.max(0, dzj), trEro, TR_COANDA_TMP, tent);
  return {
    x: st.centerX,
    y: oy,
    z: oz - dzj,
    shiftXCm: st.centerX - ox,
    slopeX: st.slopeX,
    wallAttach: st.wallAttach,
    wallX: st.wallX,
    hasWall: st.hasWall,
  };
}

/**
 * Azimuthal angle (rad) of transverse offset `(qx, qy, qz)` around unit jet axis `(ax, ay, az)`.
 * Uses a deterministic tangent basis perpendicular to the jet axis with zero allocations.
 */
function jetAzimuth(
  ax: number,
  ay: number,
  az: number,
  qx: number,
  qy: number,
  qz: number,
): number {
  let u1x: number, u1y: number, u1z: number;
  if (Math.abs(ax) < 0.85) {
    u1x = 1 - ax * ax;
    u1y = -ax * ay;
    u1z = -ax * az;
  } else {
    u1x = -ay * ax;
    u1y = 1 - ay * ay;
    u1z = -ay * az;
  }
  const u1Len = Math.hypot(u1x, u1y, u1z) || 1;
  u1x /= u1Len;
  u1y /= u1Len;
  u1z /= u1Len;
  const u2x = ay * u1z - az * u1y;
  const u2y = az * u1x - ax * u1z;
  const u2z = ax * u1y - ay * u1x;
  return Math.atan2(qx * u2x + qy * u2y + qz * u2z, qx * u1x + qy * u1y + qz * u1z);
}

const TWO_PI = 2 * Math.PI;

/** Smooth beat-periodic outer plume radius eddy in [-1, 1] (zero azimuthal mean, modes m=1,2). */
export function jetRadiusEddy(along: number, phase: number, phi: number): number {
  const ph2 = TWO_PI * phase;
  return (
    0.58 * Math.sin(2.5 * along - ph2 + phi) +
    0.42 * Math.cos(3.9 * along - 2 * ph2 - 2 * phi + 0.7)
  );
}

/** Beat-periodic shear fluctuations with zero azimuthal mean. The shorter
 * modes resolve millimetric variations across neighbouring Doppler gates. */
export function jetVelocityEddy(along: number, phase: number, phi: number, rhoNorm: number): number {
  const ph2 = TWO_PI * phase;
  return (
    0.33 * Math.sin(3.1 * along - 2 * ph2 + 3 * phi + 2.9 * rhoNorm) +
    0.25 * Math.cos(4.7 * along - 3 * ph2 - 4 * phi - 3.4 * rhoNorm + 1.3) +
    0.24 * Math.sin(13 * along - 4 * ph2 + 7 * phi - 8.2 * rhoNorm) +
    0.18 * Math.cos(21 * along - 6 * ph2 - 11 * phi + 12.5 * rhoNorm)
  );
}

/**
 * Converging blood turns through a finite valve opening. As in the tricuspid
 * model, blend the upstream Q/(2πd²) hemisphere into a collimated stream
 * inside one orifice diagonal. This removes the point-sink singularity at
 * the coaptation line without changing the outer isovelocity shell.
 */
function sampleInlet(
  out: FlowSample,
  dx: number, dy: number, dz: number,
  nx: number, ny: number, nz: number,
  upstream: number, rho: number,
  q: number, vj: number, rVc: number,
  rMax: number, aperture: number, neckScale: number,
  posteriorHood = false,
): void {
  const d = Math.hypot(rho, upstream);
  if (d <= 1e-6 || d >= rMax || aperture <= 0) return;
  const radial = 1 - fadeOut(upstream, 0, rVc) * fadeOut(d, rVc, Math.SQRT2 * rVc);
  // A prolapsing P2 shields part of the convergence hemisphere. Approximate
  // the hood by its annular edge at clearance b. The exposed spherical zone
  // has area πd(d+b) for b < d. Redistribute the blocked flux there, returning
  // to the full hemisphere one diameter upstream of the orifice.
  let areaFraction = 1;
  if (posteriorHood && d < 2 * rVc) {
    const b = P2_CLEARANCE * rVc;
    areaFraction -= 0.5 * Math.max(0, 1 - b / d) * fadeOut(d, Math.SQRT2 * rVc, 2 * rVc);
  }
  const hemi = Math.min(vj, q / (200 * Math.PI * d * d * areaFraction)) *
    convergenceWeight(rho, upstream, 1.1 * rVc, 0.12, 0.38);
  const neck = radial < 1 ? vj * jetProfile(rho, neckScale * rVc, 0, FAST_JET_SHEAR) : 0;
  const v = (radial * hemi + (1 - radial) * neck) * fadeOut(d, rMax * 0.78, rMax) * aperture;
  // Even a small recruiting orifice draws slow blood along its axis.
  // Keep the weak lateral cutoff outside that footprint only.
  if (v <= 0 || (v <= 0.03 && rho > rVc)) return;
  const turn = (1 - radial) * d;
  const scale = v / (radial === 1 ? d : Math.hypot(radial * rho, radial * upstream + turn));
  out.vx -= (radial * dx + turn * nx) * scale;
  out.vy -= (radial * dy + turn * ny) * scale;
  out.vz -= (radial * dz + turn * nz) * scale;
  out.dispersion = Math.max(out.dispersion, 0.06);
  out.present = 1;
}

// At the throat of a collimated jet a fixed 1.1 mm shear layer on each
// flank would contribute most of a small SAM vena contracta on Color.
// Transition from 0.3 mm to the free shear layer over the first 8 mm.
const MR_COLLIMATED_SHEAR = { orifice: 0.03, growth: FAST_JET_SHEAR.growth };
const MR_SHEAR_OFFSET_CM = (FAST_JET_SHEAR.orifice - MR_COLLIMATED_SHEAR.orifice) / FAST_JET_SHEAR.growth;

/** Regurgitant jets (MR in systole into the LA, AR in diastole into the LV) with proximal flow convergence (PISA). */
export function sampleRegurgitantJets(
  p: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  out: FlowSample,
  mask = FLOW_MASK_ALL,
  ray?: DiastolicRay,
): void {
  // ---- MR jet (vena contracta neck + 3D eccentric Coanda LA jet + hemispheric LV PISA) ----
  const allowMrJet = (mask & FLOW_MASK_MR_JET) !== 0;
  const allowMrPisa = (mask & FLOW_MASK_MR_PISA) !== 0;
  if ((allowMrJet || allowMrPisa) && p.enabled['mr-jet'] !== false && p.mrEroCm2 > 0) {
    const q = sampleTable(tables.mrFlowMlps, phase);
    if (q > 1) {
      const vj = Math.max(1e-3, sampleTable(tables.mrVelocityMps, phase));
      const areaEff = Math.min(p.mrEroCm2, q / vj / 100);
      // True orifice radius: 2·rVc equals the circular-equivalent vena contracta width
      const rVc = Math.sqrt(areaEff / Math.PI);
      const neckScale = 0.84;
      const origin = mitralRegurgitantOrigin(p, hp);
      const { x: ox, y: oy, z: oz } = origin;
      const angle = mitralJetAngle(p, hp);
      const dir = mrJetInitialDirection(angle);
      const dx = x - ox,
        dy = y - oy,
        dz = z - oz;
      const along = dx * dir.x + dy * dir.y + dz * dir.z; // initial projection into the LA
      const ecc = smoothstep(0.18, 0.55, Math.abs(angle));
      // An eccentric jet meets the atrial wall and runs along it (Coandă, Fase C): where the free jet reaches the wall
      const wall = ecc > 0 && allowMrJet ? mrWallFrame(p, hp, ox, oy, oz, dir) : null;
      const hitAlong = wall ? wall.hitAlong : Infinity;
      // Use the same decay on either side of impact. Confinement along the
      // anteromedial wall delays dilution by about one wall-jet stand-off.
      const decayStart = wall && dir.x < 0 ? 3.8 : 3.6;
      const mrTurb = p.turbulence['mr-jet'] ?? 0.3;
      let fvx = 0,
        fvy = 0,
        fvz = 0,
        fDisp = 0,
        fMixWidth = 0,
        fSpeed = 0;
      if (dz <= 0.06 && allowMrJet && along >= -0.06 && along < Math.min(5.8, hitAlong + 0.5)) {
        const alongPos = Math.max(0, along);
        // Smoothly turn the developed P2 jet toward the septal wall. Integrate
        // the slope so the core and its velocity tangent follow the same arc.
        const turn = wall && dir.x < 0 ? SEPTAL_TURN : 0;
        const u = Math.min(1, Math.max(0, (alongPos - TURN_START_CM) / (TURN_END_CM - TURN_START_CM)));
        const slope = turn * u * u * (3 - 2 * u);
        const offset = turn * (u === 1
          ? alongPos - TURN_CENTRE_CM
          : (TURN_END_CM - TURN_START_CM) * u * u * u * (1 - 0.5 * u));
        const coandaU = ecc > 0 && !wall ? smoothstep(1.0, 3.6, alongPos) : 0;
        const bend = ecc * 0.42 * coandaU * Math.max(0, alongPos - 1.0);
        const sHoriz = alongPos - bend;
        const cx = ox + dir.x * sHoriz - dir.y * offset;
        const cy = oy + dir.y * sHoriz + dir.x * offset;
        const cz = oz + dir.z * alongPos - 0.14 * bend;
        const rx = x - cx,
          ry = y - cy,
          rz = z - cz;
        const rho = Math.hypot(rx, ry, rz);

        // Vena contracta neck (first 0.35 cm beyond coaptation): collimated core matching rVc before
        // organic free-jet / Coanda shear expansion into the LA (central functional MR fans slightly wider).
        const expandAlong = Math.max(0, alongPos - 0.35);
        const baseSlope = ecc < 0.25 ? 0.33 - 0.05 * (ecc / 0.25) : 0.28;
        const spreadSlope = baseSlope * (1 - 0.055 * Math.min(4, expandAlong));
        const coandaBroaden = 1 + 0.26 * ecc * (wall ? 0 : 1) * smoothstep(1.2, 3.5, alongPos);
        const throat = fadeOut(alongPos, 0.35, 0.8);
        // On a leaflet-guided turn the moving P2 edge clips the stream on
        // one side. Resolve its broader free flank before it fans out.
        const turnWidth = p.mrProlapseGapCm ? 0.52 * throat * ecc ** 3 * rVc : 0;
        const baseRHalf = (neckScale * (rVc + expandAlong * spreadSlope) + turnWidth) * coandaBroaden;
        // Shear-layer eddy modulation strictly gated past along > 0.45 cm so VC neck stays 100% invariant.
        const shearRamp = smoothstep(0.45, 1.4, alongPos);
        const distalPinch = 1 - 0.16 * smoothstep(3.6, 5.6, alongPos);
        let phi = 0;
        let rHalf = baseRHalf * distalPinch;
        if (shearRamp > 0) {
          phi = rho > 1e-5 ? jetAzimuth(dir.x, dir.y, dir.z, rx, ry, rz) : 0;
          rHalf *= 1 + 0.17 * shearRamp * jetRadiusEddy(alongPos, phase, phi);
        }
        const insideNeckSeam = dz <= 0 || rho < rVc * 1.15;
        const shearLayerProfile = p.mrProlapseGapCm ? FAST_JET_SHEAR : MR_COLLIMATED_SHEAR;
        const shearDistance = expandAlong + (p.mrProlapseGapCm ? 0 : (1 - throat) * MR_SHEAR_OFFSET_CM);
        if (insideNeckSeam && rho < jetReach(rHalf, shearDistance, shearLayerProfile)) {
          const rhoNorm = rho / Math.max(0.08, rHalf);
          const prof = jetProfile(rho, rHalf, shearDistance, shearLayerProfile);
          const wallFade = wall ? fadeOut(alongPos, hitAlong - 0.25, hitAlong + 0.45) : 1;
          const centreDecay = freeJetCentreline(alongPos, 2 * rVc) * wallFade;
          const centreSpeed = vj * centreDecay * fadeOut(alongPos, decayStart, 5.6);
          // Parabolic rounded distal plume taper (outer flank fades ahead of axis, zero flat horizontal cutoff)
          const rPar = Math.min(1, rhoNorm);
          const alongEff = alongPos + 1.3 * shearRamp * rPar * rPar;
          const decay = centreDecay * fadeOut(alongEff, decayStart, 5.6);
          const vBase = vj * prof * decay;
          let v = vBase;
          const shearLayer = shearRamp > 0 ? smoothstep(0.92, 0.55, prof) : 0;
          // Off-center shear-layer eddy modulation breaks Nyquist zebra bands while keeping the potential core
          // and Bernoulli peak (v <= centreSpeed <= vj) strictly uninflated.
          if (shearRamp > 0 && rhoNorm > 0.05) {
            const offCore = smoothstep(0.05, 0.35, rhoNorm);
            if (shearLayer > 0) {
              const eddyV = jetVelocityEddy(along, phase, phi, rhoNorm);
              const mod =
                1 + 0.22 * shearRamp * offCore * shearLayer * (0.3 + 0.7 * Math.min(1, rhoNorm)) * eddyV;
              v = Math.min(centreSpeed, vBase * mod);
            }
          }
          // Local tangent follows the Coanda wall curve toward the LA roof (central-wall roll only without a wall jet)
          const roll = wall ? 0 : ecc * smoothstep(1.0, 3.2, along);
          const hSlope = Math.max(0.18, 1 - 0.58 * roll);
          let txRaw = dir.x * hSlope - dir.y * slope;
          let tyRaw = dir.y * hSlope + dir.x * slope;
          let tzRaw = dir.z - 0.14 * roll;
          // The turning P2 jet draws slower blood inward across its shear layer.
          // Bound the inward slope by the jet's radial spread and weight it by
          // the speed deficit. The core and wall impact stay on the same arc.
          if (turn > 0 && shearLayer > 0 && rho > 0) {
            const entrainment = neckScale * spreadSlope * shearRamp * shearLayer * (1 - prof) / rho;
            txRaw -= rx * entrainment;
            tyRaw -= ry * entrainment;
            tzRaw -= rz * entrainment;
          }
          // Central MR LA-roof impingement fanning (strictly deep in LA past along > 2.0 cm so VC, PISA,
          // and CW centerline stay 100% untouched): outer streamlines deflect radially along the posterior LA roof.
          if (!wall && ecc < 0.25 && along > 2.0 && rho > 0.12) {
            const roofU = (1 - ecc / 0.25) * smoothstep(2.0, 3.8, along) * smoothstep(0.15, 0.75, rhoNorm);
            if (roofU > 0.01) {
              const fan = 0.52 * roofU;
              txRaw += (rx / rho) * fan;
              tyRaw += (ry / rho) * fan;
              tzRaw *= 1 - 0.35 * roofU;
            }
          }
          const tLen = Math.hypot(txRaw, tyRaw, tzRaw) || 1;
          fvx = (txRaw / tLen) * v;
          fvy = (tyRaw / tLen) * v;
          fvz = (tzRaw / tLen) * v;
          fSpeed = v;
          // Laminar core inside the vena contracta, ramping smoothly into turbulent variance distally
          const neckBlend = smoothstep(0.15, 0.7, along);
          const baseTurb = mrTurb * (0.35 + 0.65 * neckBlend);
          fDisp = baseTurb + 0.22 * neckBlend * Math.min(1, rho / Math.max(0.08, rHalf / neckScale));
          // Developing shear-layer spectral broadening (mirroring AR): computed from unmodulated mean speed vBase
          const diameter = 2 * rVc;
          const shear = smoothstep(0, 2 * diameter, expandAlong);
          if (shear > 0 && mrTurb > 0 && vBase > 0) {
            const variance = Math.min(1, 2 * mrTurb) * shear * vBase * Math.max(0, centreSpeed - vBase);
            const correlatedShare = smoothstep(0, mrTurb * centreSpeed, vBase);
            fMixWidth = Math.sqrt(variance * correlatedShare);
          }
          // An eccentric leak turns abruptly between the tilted coaptation faces.
          // Its angular spread persists for roughly one neck diameter. Unlike a
          // uniform transverse stream it has a finite Doppler spectrum at 90°.
          if (ecc > 0 && mrTurb > 0 && alongPos < 2 * diameter) {
            const turn = Math.sin(Math.abs(angle)) * fadeOut(alongPos, 0.5 * diameter, 2 * diameter);
            fMixWidth = Math.hypot(fMixWidth, 0.27 * turn * vBase);
          }
        }
      }
      if (wall && dz <= 0) {
        // the wall jet: along the atrial wall past the impact, thin off the wall and spreading along it
        const rImpact =
          neckScale *
          (rVc +
            Math.max(0, wall.hitAlong - 0.35) *
              0.28 *
              (1 - 0.055 * Math.min(4, Math.max(0, wall.hitAlong - 0.35))));
        const vImpact =
          vj * freeJetCentreline(wall.hitAlong, 2 * rVc) * fadeOut(wall.hitAlong, decayStart, 5.6);
        const w = sampleMrWallJet(wall, x, y, z, vImpact, rImpact);
        if (w > 0) {
          // In the attached sheet the wall turns momentum even when the continuation
          // of the ideal free-jet profile would have a larger wall-normal velocity.
          const share = Math.max(
            smoothstep(0.55, 1, w / Math.max(0.03, fSpeed)),
            smoothstep(0.12, 0.83, MR_WALL_DIR.attachment),
          );
          fvx += share * (MR_WALL_DIR.x * w - fvx);
          fvy += share * (MR_WALL_DIR.y * w - fvy);
          fvz += share * (MR_WALL_DIR.z * w - fvz);
          fSpeed = Math.hypot(fvx, fvy, fvz);
          fDisp += share * (mrTurb + 0.2 - fDisp);
          const wallMix =
            mrTurb > 0
              ? Math.sqrt(
                  Math.min(1, 2 * mrTurb) *
                    w *
                    Math.max(0, vImpact - w) *
                    smoothstep(0, mrTurb * vImpact, w),
                )
              : 0;
          fMixWidth += share * (wallMix - fMixWidth);
        }
      }
      if (fSpeed > 0.03) {
        const ambientSpeed2 = out.vx * out.vx + out.vy * out.vy + out.vz * out.vz;
        const velocityShare = ambientSpeed2 > 0 ? fSpeed / Math.sqrt(fSpeed * fSpeed + ambientSpeed2) : 1;
        out.vx += fvx;
        out.vy += fvy;
        out.vz += fvz;
        out.dispersion = Math.max(out.dispersion, fDisp);
        // SAM adds transverse fluctuations to the free and attached
        // regurgitant streams. Recruit them over one orifice diameter.
        if (p.lvotObstruction?.dynamic && mrTurb > 0) {
          const shear = smoothstep(0, 2 * rVc, along) * Math.min(1, hp.valves.mitral.samBlend);
          fMixWidth = Math.hypot(fMixWidth, shear * mrTurb * fSpeed);
        }
        if (fMixWidth > 0) {
          out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, fMixWidth * velocityShare);
        }
        out.present = 1;
      } else if (dz > 0 && allowMrPisa) {
        // Proximal Isovelocity Surface Area (PISA): hemispheric continuity v(d) = Q / (2·π·d²·100)
        // on the LV side (dz > 0) of the anatomical mitral coaptation plane, even for eccentric jets.
        const rShell30 = Math.sqrt(q / (2 * Math.PI * 30)); // radius where v = 0.30 m/s
        const rMax = Math.min(2.6, Math.max(1.8, rShell30 * 1.9));
        if (dx * dx + dy * dy + dz * dz < rMax * rMax) {
          // Convergence normal to the coaptation plane can only carry the normal
          // component of a tilted jet, particularly under anterior leaflet drag.
          sampleInlet(out, dx, dy, dz, 0, 0, 1, dz, Math.hypot(dx, dy), q, -dir.z * vj, rVc, rMax,
            mitralInletWeight(hp, origin, dx, dy, dz, !!p.mrProlapseGapCm), neckScale, !!p.mrProlapseGapCm && oz < hp.zAnn);
        }
      }
    }
  }
  // ---- AR jet (vena contracta neck + anterior-mitral-directed LVOT jet + 3D aortic-side PISA) ----
  const allowArJet = (mask & FLOW_MASK_AR_JET) !== 0;
  const allowArPisa = (mask & FLOW_MASK_AR_PISA) !== 0;
  if ((allowArJet || allowArPisa) && p.enabled['ar-jet'] !== false && p.arEroCm2 > 0) {
    const q = sampleTable(tables.arFlowMlps, phase);
    if (q > 1) {
      const vj = q / p.arEroCm2 / 100;
      const rVc = Math.sqrt(p.arEroCm2 / Math.PI);
      const frame = aorticRegurgitantFrame(p, hp);
      if (!frame) return;
      const ax = frame.axis;
      const dx = x - frame.centre.x,
        dy = y - frame.centre.y,
        dz = z - frame.centre.z;
      const t = dx * ax.x + dy * ax.y + dz * ax.z; // along the root axis (negative = into the LV)
      const along = -t;
      if (along >= 0 && allowArJet && along < 6) {
        const cf = getArCoandaFrame(p, hp, frame);
        evalArTrajectory(p, cf, along, AR_TRAJ_TMP);
        const shiftD = AR_TRAJ_TMP.shift;
        const slopeD = AR_TRAJ_TMP.slope;
        // Transverse displacement in the plane perpendicular to the valve axis (+bu anterior/IVS, −bu posterior/AML).
        const txPerp = dx - ax.x * t;
        const tyPerp = dy - ax.y * t;
        const tzPerp = dz - ax.z * t;
        const dCoord = txPerp * cf.bux + tyPerp * cf.buy + tzPerp * cf.buz;
        const qx = txPerp - cf.bux * shiftD,
          qy = tyPerp - cf.buy * shiftD,
          qz = tzPerp - cf.buz * shiftD;
        const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
        // The core and entrained layer carry the same integrated axial momentum when
        // measured separately. Transfer momentum between them as the potential core decays.
        const expandAlong = Math.max(0, along - 0.35);
        const neckScale = AR_NECK_SCALE;
        const neckHalf = neckScale * rVc;
        const spreadSlope = 0.3 * (1 - 0.05 * Math.min(4, expandAlong));
        const baseRHalf = neckScale * (rVc + expandAlong * spreadSlope);
        // Shear-layer eddy modulation gated past along > 0.45 cm (gentler outer radius wave on AR so
        // mitral-tip AR dodge stays faithful); distal radius pinch gated past 4.3 cm to preserve momentum <= 4 cm.
        const shearRamp = smoothstep(0.45, 1.4, along);
        const tipPinch = 1 - 0.26 * smoothstep(4.3, 5.9, along);
        let phi = 0;
        let radiusScale = tipPinch;
        if (shearRamp > 0) {
          phi = rho > 1e-5 ? jetAzimuth(-ax.x, -ax.y, -ax.z, qx, qy, qz) : 0;
          radiusScale *= 1 + 0.11 * shearRamp * jetRadiusEddy(along, phase, phi);
        }
        const rHalf = baseRHalf * radiusScale;
        const velocityRatio = neckHalf / baseRHalf;
        const rhoEff = rho / radiusScale;
        const neckRho = rhoEff * velocityRatio;
        const diameter = 2 * rVc;
        const coreLength = JET_DECAY_B * diameter;
        const mixing = smoothstep(2 * diameter, coreLength, expandAlong);
        const gaussianWeight = smoothstep(0, coreLength, expandAlong);
        const gaussianHalf = baseRHalf - 0.5 * neckScale * FAST_JET_SHEAR.growth * expandAlong;
        const gaussianRatio = neckHalf / gaussianHalf;
        const developingWeight = (1 - gaussianWeight) * velocityRatio * velocityRatio;
        const mixedWeight = gaussianWeight * gaussianRatio * gaussianRatio;
        const centreDecay = fadeOut(along, 4.0, 5.9);
        const centreTaper = centreDecay * Math.sqrt(centreDecay);
        const centreSpeed =
          vj * Math.sqrt(1 - mixing + mixing * (developingWeight + mixedWeight)) * centreTaper;

        let vBase = 0;
        let v = 0;
        let coreEnergy = 0;
        let developingEnergy = 0;
        let gaussianEnergy = 0;
        let mixedEnergy = 0;
        let taper = centreTaper;
        let rhoNorm = rho / Math.max(0.08, rHalf);
        let vxDir = -ax.x + slopeD * cf.bux;
        let vyDir = -ax.y + slopeD * cf.buy;
        let vzDir = -ax.z + slopeD * cf.buz;

        if (neckRho < Math.max(jetReach(neckHalf, 0, FAST_JET_SHEAR), 4.3 * p.arMomentumRadiusCm)) {
          // Stretch only the shear layer just beyond the neck. Its inner edge
          // joins the fast core with unit slope; the outer blood spreads sooner.
          const shearWidth = FAST_JET_SHEAR.orifice;
          const innerRadius = Math.max(0, neckHalf - shearWidth / 3);
          let sampledRadius = rhoEff;
          let areaJacobian = 1;
          if (rhoEff > innerRadius && expandAlong > 0) {
            const distanceFromCore = rhoEff - innerRadius;
            const inverseStretch = shearWidth / (shearWidth + baseRHalf - neckHalf);
            const nearCore = shearWidth / (shearWidth + 3 * distanceFromCore);
            sampledRadius = innerRadius + distanceFromCore * (inverseStretch + (1 - inverseStretch) * nearCore);
            const radialDerivative = inverseStretch + (1 - inverseStretch) * nearCore * nearCore;
            // The area ratio (r0/r)·dr0/dr preserves the integral of velocity² over the section.
            areaJacobian = (sampledRadius / rhoEff) * radialDerivative;
          }
          const rPar = Math.min(1, rhoNorm);
          // Beyond the momentum-matched section the dilute outer stream is
          // entrained first. Give every streamline a smooth decay from 4 cm;
          // shifting its station instead concentrated the loss in 4 mm.
          // Lose the entrained layer over a longer distance than the
          // original abrupt outer cutoff. Dissipate residual momentum
          // progressively rather than ending on a single cross-section.
          const mixingEnd = 5.9 - 0.90 * rPar * rPar;
          const decay = fadeOut(along, 4.0, mixingEnd);
          taper = decay * Math.sqrt(decay);
          const core = jetProfile(sampledRadius, neckHalf, 0, FAST_JET_SHEAR);
          coreEnergy = (1 - mixing) * core * core * areaJacobian;
          // The entrained flow approaches a momentum-matched Gaussian as the
          // fast core decays. Its mean-speed radius is half a growing shear
          // thickness inside the outer layer. Normalize each profile at its own radius.
          const developing = jetProfile(neckRho, neckHalf, 0, FAST_JET_SHEAR);
          const radial = rhoEff * gaussianRatio / p.arMomentumRadiusCm;
          developingEnergy = mixing * developingWeight * developing * developing;
          gaussianEnergy = mixing * mixedWeight * Math.exp(-radial * radial);
          mixedEnergy = developingEnergy + gaussianEnergy;
          vBase = vj * Math.sqrt(coreEnergy + mixedEnergy) * taper;
          v = vBase;
          if (vBase > 0 && shearRamp > 0 && rhoNorm > 0.05) {
            const offCore = smoothstep(0.05, 0.35, rhoNorm);
            const profRatio = centreSpeed > 1e-6 ? vBase / centreSpeed : 0;
            const shearLayer = smoothstep(0.92, 0.55, profRatio);
            if (shearLayer > 0) {
              const eddyV = jetVelocityEddy(along, phase, phi, rhoNorm);
              const mod =
                1 + 0.22 * shearRamp * offCore * shearLayer * (0.3 + 0.7 * Math.min(1, rhoNorm)) * eddyV;
              v = Math.min(centreSpeed, vBase * mod);
            }
          }
        }

        // Diastolic open-AML outflow-face Coandă glide: when the anterior mitral leaflet swings wide
        // open across the central AR axis (amlProtrusion > 0, peak E-wave filling), impinging blood
        // glides over the leaflet's outflow surface and clears its tip smoothly instead of severing
        // the PLAX blood column (zero when AML is closed/diastatic, preserving free-jet momentum).
        const qLat = txPerp * cf.latX + tyPerp * cf.latY + tzPerp * cf.latZ;
        if (
          cf.amlProtrusion > 0 &&
          AR_TRAJ_TMP.wallDirSign === 0 &&
          along > cf.amlTipAlong - 1.05 &&
          along < cf.amlTipAlong + 1.15
        ) {
          const envS =
            smoothstep(cf.amlTipAlong - 1.05, cf.amlTipAlong - 0.2, along) *
            fadeOut(along, cf.amlTipAlong + 0.15, cf.amlTipAlong + 1.15);
          if (envS > 0.01) {
            // Glide surface rides smoothly along the outflow face toward the open tip, then wraps past it
            const uTip = Math.min(1, Math.max(0, (along - (cf.amlTipAlong - 0.9)) / 0.9));
            const tipArch = cf.amlTipD + 0.22 - 0.42 * (1 - uTip) * (1 - uTip);
            const deltaG = 0.36;
            const fn = Math.exp(-((dCoord - tipArch) * (dCoord - tipArch)) / (deltaG * deltaG));
            const fl = Math.exp(-(qLat * qLat) / (0.78 * 0.78));
            const vGlide = 0.62 * cf.amlProtrusion * centreSpeed * envS * fn * fl;
            if (vGlide > 0.05 && vGlide > v) {
              const share = smoothstep(0.55, 1.0, vGlide / Math.max(0.05, v));
              const glideSlope = 0.24 * (1 - uTip) - 0.18 * smoothstep(cf.amlTipAlong - 0.05, cf.amlTipAlong + 0.5, along);
              const sBlend = slopeD + share * (glideSlope - slopeD);
              vxDir = -ax.x + sBlend * cf.bux;
              vyDir = -ax.y + sBlend * cf.buy;
              vzDir = -ax.z + sBlend * cf.buz;
              v = vGlide;
              if (vBase < vGlide) {
                vBase = vGlide;
                rhoNorm = Math.min(1, Math.abs(dCoord - tipArch) / deltaG);
              }
            }
          }
        }

        // Eccentric AR boundary-registered Glauert Coandă wall sheet along IVS (+bu) or AML/posterior LV (−bu)
        if (AR_TRAJ_TMP.wallAttach > 0.05 && AR_TRAJ_TMP.wallDirSign !== 0 && along > 0.7) {
          const wallTab = AR_TRAJ_TMP.wallDirSign > 0 ? cf.wallPos : cf.wallNeg;
          if (wallTab) {
            const wSample = sampleWall1D(wallTab, AR_WALL_STEP_CM, along);
            const dWall = AR_TRAJ_TMP.wallDirSign > 0 ? wSample.val - dCoord : dCoord - wSample.val;
            if (dWall >= 0 && dWall < 1.35) {
              const sWall = Math.max(0, along - 1.2);
              const dc = 0.24 + 0.02 * sWall;
              const deltaW = 0.42 + 0.06 * sWall;
              const bLat = Math.max(0.45, baseRHalf) + 0.55 * (1 - Math.exp(-1.2 * sWall));
              const fn = Math.exp(-((dWall - dc) * (dWall - dc)) / (deltaW * deltaW));
              const fl = Math.exp(-(qLat * qLat) / (bLat * bLat));
              const vWall =
                centreSpeed *
                AR_TRAJ_TMP.wallAttach *
                Math.sqrt(AR_WALL_S0_CM / (sWall + AR_WALL_S0_CM)) *
                fn *
                fl *
                fadeOut(along, 4.2, 5.9);
              if (vWall > 0.04) {
                const share = Math.max(
                  smoothstep(0.55, 1, vWall / Math.max(0.04, v)),
                  smoothstep(0.15, 0.8, fn * fl * AR_TRAJ_TMP.wallAttach),
                );
                const sBlend = slopeD + share * (wSample.slope - slopeD);
                vxDir = -ax.x + sBlend * cf.bux;
                vyDir = -ax.y + sBlend * cf.buy;
                vzDir = -ax.z + sBlend * cf.buz;
                v = Math.max(v, vWall);
                vBase = Math.max(vBase, vWall);
              }
            }
          }
        }

        if (vBase <= 0) return;
        const ambVx = out.vx;
        const ambVy = out.vy;
        const ambVz = out.vz;
        const ambientSpeed2 = ambVx * ambVx + ambVy * ambVy + ambVz * ambVz;
        // A vanishing jet cannot broaden the spectrum of an unrelated crossing stream.
        const velocityShare = ambientSpeed2 > 0 ? v / Math.sqrt(v * v + ambientSpeed2) : 1;
        const vLen = Math.hypot(vxDir, vyDir, vzDir) || 1;
        const arVx = (vxDir / vLen) * v;
        const arVy = (vyDir / vLen) * v;
        const arVz = (vzDir / vLen) * v;
        if (ray) {
          ray.aorticRegurgitation =
            (-(vxDir * ray.dx + vyDir * ray.dy + vzDir * ray.dz) * v) / vLen;
          ray.arSpeed = v;
        }
        out.vx += arVx;
        out.vy += arVy;
        out.vz += arVz;
        // A receive cell in the developing shear layer or AR+mitral collision zone contains distinct
        // counter-streaming velocity populations plus developed 3D core turbulence, preventing artificial
        // zero-axial wall-filter notches in oblique PLAX cuts while leaving VC neck & CW Vmax invariant.
        const turbulence = p.turbulence['ar-jet'] ?? 0.38;
        const shear = smoothstep(0, 2 * diameter, expandAlong);
        let mixVarSq = 0;
        // An oblique beam spans converging flow at the edge of the
        // orifice even when the axial mean is near zero.
        if (along < diameter && turbulence > 0) {
          const turn = smoothstep(0.05, 0.55, rhoNorm) * fadeOut(along, Math.min(0.35, rVc), diameter);
          mixVarSq += (0.4 * turbulence * turn * vBase) ** 2;
        }
        if (shear > 0 && turbulence > 0) {
          const variance = Math.min(1, 2 * turbulence) * shear * vBase * Math.max(0, centreSpeed - vBase);
          // In the dilute Gaussian tail the coherent spectral contribution
          // fades when the local mean falls below the turbulent velocity scale.
          const correlatedShare = smoothstep(0, turbulence * centreSpeed, vBase);
          const totalEnergy = coreEnergy + mixedEnergy;
          const coherentShare =
            totalEnergy > 1e-12
              ? (coreEnergy + developingEnergy + gaussianEnergy * correlatedShare) / totalEnergy
              : correlatedShare;
          mixVarSq += variance * coherentShare;
          // Developed 3D core turbulent RMS fluctuations past the laminar vena contracta neck
          const coreTurb = 0.24 * turbulence * shear * vBase;
          mixVarSq += coreTurb * coreTurb;
        }
        if (ambientSpeed2 > 0.01 && v > 0 && along > 0.15) {
          // Unresolved two-stream variance when oblique diastolic AR collides with mitral inflow
          const dv2 = (arVx - ambVx) ** 2 + (arVy - ambVy) ** 2 + (arVz - ambVz) ** 2;
          const wColl = velocityShare * (1 - velocityShare) * smoothstep(0.15, 0.65, along) *
            smoothstep(0, 0.24, v);
          mixVarSq += 0.55 * wColl * dv2;
        }
        if (mixVarSq > 0) {
          out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, Math.sqrt(mixVarSq));
        }
        const neckBlend = smoothstep(0.15, 0.7, along);
        const baseTurb = turbulence * (0.35 + 0.65 * neckBlend);
        const jetDispersion = baseTurb + 0.22 * neckBlend * Math.min(1, rho / Math.max(0.08, rHalf / neckScale));
        out.dispersion = Math.max(out.dispersion, jetDispersion * velocityShare * taper);
        out.present = 1;
      } else if (along < 0 && allowArPisa) {
        // 3D hemispheric aortic-side PISA conserving Q_AR = 2·π·d²·v
        const rShell30 = Math.sqrt(q / (2 * Math.PI * 30));
        const rMax = Math.min(2.4, Math.max(1.6, rShell30 * 1.9));
        if (dx * dx + dy * dy + dz * dz < rMax * rMax) {
          const qx = dx - ax.x * t,
            qy = dy - ax.y * t,
            qz = dz - ax.z * t;
          const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
          sampleInlet(out, dx, dy, dz, ax.x, ax.y, ax.z, t, rho, q, vj, rVc, rMax, 1, AR_NECK_SCALE);
        }
      }
    }
  }
}
