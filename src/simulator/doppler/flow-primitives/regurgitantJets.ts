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
    // Posterior leaflet prolapse: anteromedial toward the aortic root (+y) and IAS (-x)
    return { x: -0.72 * sinT, y: 0.693974 * sinT, z: -cosT };
  }
  // SAM-related MR: posterolateral toward the posterior LA wall (-y) and lateral wall (+x)
  return { x: 0.64 * sinT, y: -0.768375 * sinT, z: -cosT };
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
  let start = 0.2;
  while (start < 2.5 && !blood(ox + start * dir.x, oy + start * dir.y, oz + start * dir.z))
    start += 0.15;
  const hit = wallExit(blood, ox, oy, oz, dir.x, dir.y, dir.z, start, 5.8);
  if (hit === null || hit < 0.6 || hit > 5.7) return null;
  const atlas = p.anatomy?.leftAtrialCentre;
  let cx = atlas?.[0] ?? la.x,
    cy = atlas?.[1] ?? la.y,
    cz = atlas?.[2] ?? (zTop + zBottom) / 2;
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
 * `b` that grows five times faster than the sheet thickens, decaying as (s0 / (s + s0))^½ and gone 6 cm round the dome.
 */
function wallSegment(w: MrWallFrame, s: number): number {
  return Math.min(w.radialScale.length - 2, Math.max(0, Math.floor(s / WALL_STEP_CM)));
}
function wallScale(w: MrWallFrame, i: number, s: number): number {
  const t = Math.max(0, Math.min(1, s / WALL_STEP_CM - i));
  return w.radialScale[i]! * (1 - t) + w.radialScale[i + 1]! * t;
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
  if (s < -0.4 || s > 6.2) return 0;
  const sp = Math.max(0, s);
  // distance to the wall along the body's radius through the point, and across the jet's plane on the wall
  const radial = Math.hypot(x - w.cx, y - w.cy, z - w.cz);
  const k = wallSegment(w, sp),
    factor = wallScale(w, k, sp);
  const dWall = (factor / rn - 1) * radial;
  if (dWall < 0) return 0;
  const off = Math.asin(Math.max(-1, Math.min(1, px * w.bx + py * w.by + pz * w.bz))) * w.rm;
  const delta = 0.34 + 0.07 * sp;
  const dc = 0.3 + 0.05 * sp;
  const b = Math.max(0.35, rImpact) + 0.38 * sp;
  const fn = Math.exp(-((dWall - dc) * (dWall - dc)) / (delta * delta));
  const fl = Math.exp(-(off * off) / (b * b));
  const v =
    vImpact *
    Math.sqrt(MR_WALL_S0_CM / (sp + MR_WALL_S0_CM)) *
    fn *
    fl *
    smoothstep(-0.4, 0.2, s) *
    fadeOut(sp, 4.2, 6.2);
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
  if (smoothstep(0.18, 0.55, Math.abs(p.mrJetDirRad)) <= 0) return null;
  const dir = mrJetInitialDirection(p.mrJetDirRad);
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
  const k = wallScale(w, i, s) - (0.3 + 0.05 * Math.max(0, s)) / gl;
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

const orifices = new WeakMap<HeartPose, { anatomy: FlowFieldParams['anatomy']; point: Vec3 }>();

/** Midpoint of the facing A2/P2 free edges in the displayed anatomy, in the flow sampler's unswung coordinates. */
export function mitralRegurgitantOrigin(p: FlowFieldParams, hp: HeartPose): Vec3 {
  const cached = orifices.get(hp);
  if (cached && cached.anatomy === p.anatomy) return cached.point;
  const tips = ([0, 1] as const).map((l) => {
    const point: [number, number, number] = [0, 0, 0];
    mitralFreeEdge(hp.valves.mitral, l, 0, point);
    point[0] += hp.swingX;
    return p.anatomy?.mitralImagingPoint(hp, point) ?? point;
  });
  const a = tips[0]!,
    b = tips[1]!;
  const samBlend = hp.valves.mitral.samBlend;
  let point: Vec3;
  if (samBlend > 0 && !p.anatomy) {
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
  orifices.set(hp, { anatomy: p.anatomy, point });
  return point;
}

export interface AorticFlowFrame {
  centre: Vec3;
  axis: Vec3;
}
const aorticTips = new WeakMap<HeartPose, { flow: FlowFieldParams; frame: AorticFlowFrame | null }>();

/** The free margins bound the residual orifice. The flow sampler uses unswung coordinates. */
export function aorticRegurgitantFrame(flow: FlowFieldParams, pose: HeartPose): AorticFlowFrame | null {
  const cached = aorticTips.get(pose);
  if (cached?.flow === flow) return cached.frame;
  const t = aorticCuspTip(pose.valves.aortic, pose.valves.root, 0).t;
  let frame: AorticFlowFrame | null;
  if (flow.anatomy?.aorticTipFrame) {
    const native = flow.anatomy.aorticTipFrame(pose, t);
    frame = native && { centre: { ...native.centre, x: native.centre.x - pose.swingX }, axis: native.axis };
  } else {
    const axis = flow.avAxis;
    frame = { axis, centre: {
      x: flow.avCenter.x + t * axis.x,
      y: flow.avCenter.y + t * axis.y,
      z: flow.avCenter.z + ROOT_EXCURSION * pose.zAnn + t * axis.z,
    } };
  }
  aorticTips.set(pose, { flow, frame });
  return frame;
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

/** Smooth beat-periodic internal velocity eddy in [-1, 1] (zero azimuthal mean, modes m=3,4 orthogonal to eddyR). */
export function jetVelocityEddy(along: number, phase: number, phi: number, rhoNorm: number): number {
  const ph2 = TWO_PI * phase;
  return (
    0.56 * Math.sin(3.1 * along - 2 * ph2 + 3 * phi + 2.9 * rhoNorm) +
    0.44 * Math.cos(4.7 * along - 3 * ph2 - 4 * phi - 3.4 * rhoNorm + 1.3)
  );
}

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
      const r0 = rVc * 1.1;
      const { x: ox, y: oy, z: oz } = mitralRegurgitantOrigin(p, hp);
      const dir = mrJetInitialDirection(p.mrJetDirRad);
      const dx = x - ox,
        dy = y - oy,
        dz = z - oz;
      const along = dx * dir.x + dy * dir.y + dz * dir.z; // initial projection into the LA
      const ecc = smoothstep(0.18, 0.55, Math.abs(p.mrJetDirRad));
      // An eccentric jet meets the atrial wall and runs along it (Coandă, Fase C): where the free jet reaches the wall
      const wall = ecc > 0 && allowMrJet ? mrWallFrame(p, hp, ox, oy, oz, dir) : null;
      const hitAlong = wall ? wall.hitAlong : Infinity;
      const mrTurb = p.turbulence['mr-jet'] ?? 0.3;
      let fvx = 0,
        fvy = 0,
        fvz = 0,
        fDisp = 0,
        fMixWidth = 0,
        fSpeed = 0;
      if (dz <= 0 && allowMrJet && along >= 0 && along < Math.min(5.8, hitAlong + 0.5)) {
        // Before the wall the eccentric jet is a straight free jet; a central jet that never reaches it keeps the gentle
        // Coanda roll toward the roof of decision-era jets.
        const coandaU = ecc > 0 && !wall ? smoothstep(1.0, 3.6, along) : 0;
        const bend = ecc * 0.42 * coandaU * Math.max(0, along - 1.0);
        const sHoriz = along - bend;
        const cx = ox + dir.x * sHoriz;
        const cy = oy + dir.y * sHoriz;
        const cz = oz + dir.z * along - 0.14 * bend;
        const rx = x - cx,
          ry = y - cy,
          rz = z - cz;
        const rho = Math.hypot(rx, ry, rz);

        // Vena contracta neck (first 0.35 cm beyond coaptation): collimated core matching rVc before
        // organic free-jet / Coanda shear expansion into the LA.
        const expandAlong = Math.max(0, along - 0.35);
        const spreadSlope = 0.28 * (1 - 0.055 * Math.min(4, expandAlong));
        const coandaBroaden = 1 + 0.26 * ecc * (wall ? 0 : 1) * smoothstep(1.2, 3.5, along);
        const baseRHalf = 0.84 * (rVc + expandAlong * spreadSlope) * coandaBroaden;
        // Shear-layer eddy modulation strictly gated past along > 0.45 cm so VC neck stays 100% invariant.
        const shearRamp = smoothstep(0.45, 1.4, along);
        const distalPinch = 1 - 0.16 * smoothstep(3.6, 5.6, along);
        let phi = 0;
        let rHalf = baseRHalf * distalPinch;
        if (shearRamp > 0) {
          phi = rho > 1e-5 ? jetAzimuth(dir.x, dir.y, dir.z, rx, ry, rz) : 0;
          rHalf *= 1 + 0.17 * shearRamp * jetRadiusEddy(along, phase, phi);
        }
        if (rho < jetReach(rHalf, expandAlong, FAST_JET_SHEAR)) {
          const rhoNorm = rho / Math.max(0.08, rHalf);
          const prof = jetProfile(rho, rHalf, expandAlong, FAST_JET_SHEAR);
          const wallFade = wall ? fadeOut(along, hitAlong - 0.25, hitAlong + 0.45) : 1;
          const centreDecay = freeJetCentreline(along, 2 * rVc) * wallFade;
          const centreSpeed = vj * centreDecay * fadeOut(along, 3.6, 5.6);
          // Parabolic rounded distal plume taper (outer flank fades ahead of axis, zero flat horizontal cutoff)
          const rPar = Math.min(1, rhoNorm);
          const alongEff = along + 1.3 * shearRamp * rPar * rPar;
          const decay = centreDecay * fadeOut(alongEff, 3.6, 5.6);
          const vBase = vj * prof * decay;
          let v = vBase;
          // Off-center shear-layer eddy modulation breaks Nyquist zebra bands while keeping the potential core
          // and Bernoulli peak (v <= centreSpeed <= vj) strictly uninflated.
          if (shearRamp > 0 && rhoNorm > 0.05) {
            const offCore = smoothstep(0.05, 0.35, rhoNorm);
            const shearLayer = smoothstep(0.92, 0.55, prof);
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
          let txRaw = dir.x * hSlope;
          let tyRaw = dir.y * hSlope;
          let tzRaw = dir.z - 0.14 * roll;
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
          fDisp = baseTurb + 0.22 * neckBlend * Math.min(1, rho / Math.max(0.08, rHalf / 0.84));
          // Developing shear-layer spectral broadening (mirroring AR): computed from unmodulated mean speed vBase
          const diameter = 2 * rVc;
          const shear = smoothstep(0, 2 * diameter, expandAlong);
          if (shear > 0 && mrTurb > 0 && vBase > 0) {
            const variance = Math.min(1, 2 * mrTurb) * shear * vBase * Math.max(0, centreSpeed - vBase);
            const correlatedShare = smoothstep(0, mrTurb * centreSpeed, vBase);
            fMixWidth = Math.sqrt(variance * correlatedShare);
          }
        }
      }
      if (wall && dz <= 0) {
        // the wall jet: along the atrial wall past the impact, thin off the wall and spreading along it
        const rImpact =
          0.84 *
          (rVc +
            Math.max(0, wall.hitAlong - 0.35) *
              0.28 *
              (1 - 0.055 * Math.min(4, Math.max(0, wall.hitAlong - 0.35))));
        const vImpact =
          vj * freeJetCentreline(wall.hitAlong, 2 * rVc) * fadeOut(wall.hitAlong, 3.6, 5.6);
        const w = sampleMrWallJet(wall, x, y, z, vImpact, rImpact);
        if (w > 0) {
          // In the attached sheet the wall turns momentum even when the continuation
          // of the ideal free-jet profile would have a larger wall-normal velocity.
          const share = w >= fSpeed ? 1 : smoothstep(0.12, 0.83, MR_WALL_DIR.attachment);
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
        if (fMixWidth > 0) {
          out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, fMixWidth * velocityShare);
        }
        out.present = 1;
      } else if (dz > 0 && allowMrPisa) {
        // Proximal Isovelocity Surface Area (PISA): hemispheric continuity v(d) = Q / (2·π·d²·100)
        // on the LV side (dz > 0) of the anatomical mitral coaptation plane, even for eccentric jets.
        const d = Math.hypot(dx, dy, dz);
        const rShell30 = Math.sqrt(q / (2 * Math.PI * 30)); // radius where v = 0.30 m/s
        const rMax = Math.min(2.6, Math.max(1.8, rShell30 * 1.9));
        if (d < rMax && d > 0.05) {
          const vHemisphere = q / (2 * Math.PI * d * d * 100);
          const rhoAnn = Math.hypot(dx, dy);
          // Gentler equatorial roll-off than inflow funnels so the 0.35–0.45 m/s shell forms a clean hemisphere
          const hemiWeight = convergenceWeight(rhoAnn, dz, r0, 0.12, 0.38);
          const v = Math.min(vj * 0.85, vHemisphere) * fadeOut(d, rMax * 0.78, rMax) * hemiWeight;
          if (v > 0.03) {
            out.vx += (-dx / d) * v;
            out.vy += (-dy / d) * v;
            out.vz += (-dz / d) * v;
            // Proximal convergence is laminar (low spectral variance until the orifice)
            out.dispersion = Math.max(out.dispersion, 0.06);
            out.present = 1;
          }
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
      const r0 = rVc * 1.1;
      const frame = aorticRegurgitantFrame(p, hp);
      if (!frame) return;
      const ax = frame.axis;
      const dx = x - frame.centre.x,
        dy = y - frame.centre.y,
        dz = z - frame.centre.z;
      const t = dx * ax.x + dy * ax.y + dz * ax.z; // along the root axis (negative = into the LV)
      const along = -t;
      if (along >= 0 && allowArJet && along < 6) {
        // Past the collimated vena contracta neck (0..0.35 cm), AR jets drift subtly posteriorly (-y)
        // along the anterior mitral leaflet toward the LV inflow while keeping orifice alignment exact.
        const amlBend = 0.11 * smoothstep(0.35, 2.2, along);
        const shiftY = -amlBend * Math.max(0, along - 0.35);
        // Bend within the transverse plane. Subtracting a world-y shift directly
        // also shifts the evaluation plane along an oblique valve axis.
        const bendX = -ax.x * ax.y, bendY = 1 - ax.y * ax.y, bendZ = -ax.z * ax.y;
        const qx = dx - ax.x * t - bendX * shiftY,
          qy = dy - ax.y * t - bendY * shiftY,
          qz = dz - ax.z * t - bendZ * shiftY;
        const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
        // The core and entrained layer carry the same integrated axial momentum when
        // measured separately. Transfer momentum between them as the potential core decays.
        const expandAlong = Math.max(0, along - 0.35);
        const neckScale = 0.84;
        const neckHalf = neckScale * rVc;
        const spreadSlope = 0.3 * (1 - 0.05 * Math.min(4, expandAlong));
        const baseRHalf = neckScale * (rVc + expandAlong * spreadSlope);
        // Shear-layer eddy modulation gated past along > 0.45 cm (gentler outer radius wave on AR so
        // mitral-tip AR dodge stays faithful); distal radius pinch gated past 4.3 cm to preserve momentum <= 4 cm.
        const shearRamp = smoothstep(0.45, 1.4, along);
        const tipPinch = 1 - 0.12 * smoothstep(4.3, 5.9, along);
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
          const diameter = 2 * rVc;
          const coreLength = JET_DECAY_B * diameter;
          const mixing = smoothstep(2 * diameter, coreLength, expandAlong);
          const rhoNorm = rho / Math.max(0.08, rHalf);
          const rPar = Math.min(1, rhoNorm);
          // Parabolic rounded distal plume taper: rounds off outer plume well ahead of axis
          // while preserving exact axial momentum conservation for along <= 4.0 cm.
          const tipBlend = smoothstep(4.0, 4.4, along);
          const taper = fadeOut(along + 1.15 * tipBlend * rPar * rPar, 4.0, 5.9);
          const core = jetProfile(sampledRadius, neckHalf, 0, FAST_JET_SHEAR);
          const coreEnergy = (1 - mixing) * core * core * areaJacobian;
          // The entrained flow approaches a momentum-matched Gaussian as the
          // fast core decays. Its mean-speed radius is half a growing shear
          // thickness inside the outer layer. Normalize each profile at its own radius.
          const developing = jetProfile(neckRho, neckHalf, 0, FAST_JET_SHEAR);
          const gaussianWeight = smoothstep(0, coreLength, expandAlong);
          const gaussianHalf = baseRHalf - 0.5 * neckScale * FAST_JET_SHEAR.growth * expandAlong;
          const gaussianRatio = neckHalf / gaussianHalf;
          const radial = rhoEff * gaussianRatio / p.arMomentumRadiusCm;
          const developingWeight = (1 - gaussianWeight) * velocityRatio * velocityRatio;
          const mixedWeight = gaussianWeight * gaussianRatio * gaussianRatio;
          const developingEnergy = mixing * developingWeight * developing * developing;
          const gaussianEnergy = mixing * mixedWeight * Math.exp(-radial * radial);
          const mixedEnergy = developingEnergy + gaussianEnergy;
          const vBase = vj * Math.sqrt(coreEnergy + mixedEnergy) * taper;
          if (vBase <= 0) return;
          const centreTaper = fadeOut(along, 4.0, 5.9);
          const centreSpeed =
            vj * Math.sqrt(1 - mixing + mixing * (developingWeight + mixedWeight)) * centreTaper;
          let v = vBase;
          if (shearRamp > 0 && rhoNorm > 0.05) {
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
          const ambVx = out.vx;
          const ambVy = out.vy;
          const ambVz = out.vz;
          const ambientSpeed2 = ambVx * ambVx + ambVy * ambVy + ambVz * ambVz;
          // A vanishing jet cannot broaden the spectrum of an unrelated crossing stream.
          const velocityShare = ambientSpeed2 > 0 ? v / Math.sqrt(v * v + ambientSpeed2) : 1;
          const vxRaw = -ax.x - amlBend * bendX;
          const vyRaw = -ax.y - amlBend * bendY;
          const vzRaw = -ax.z - amlBend * bendZ;
          const vLen = Math.hypot(vxRaw, vyRaw, vzRaw) || 1;
          const arVx = (vxRaw / vLen) * v;
          const arVy = (vyRaw / vLen) * v;
          const arVz = (vzRaw / vLen) * v;
          if (ray) {
            ray.aorticRegurgitation =
              (-(vxRaw * ray.dx + vyRaw * ray.dy + vzRaw * ray.dz) * v) / vLen;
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
          if (shear > 0 && turbulence > 0) {
            const variance = Math.min(1, 2 * turbulence) * shear * vBase * Math.max(0, centreSpeed - vBase);
            // In the dilute Gaussian tail the coherent spectral contribution
            // fades when the local mean falls below the turbulent velocity scale.
            const correlatedShare = smoothstep(0, turbulence * centreSpeed, vBase);
            const coherentEnergy = coreEnergy + developingEnergy + gaussianEnergy * correlatedShare;
            mixVarSq += (variance * coherentEnergy) / (coreEnergy + mixedEnergy);
            // Developed 3D core turbulent RMS fluctuations past the laminar vena contracta neck
            const coreTurb = 0.24 * turbulence * shear * vBase;
            mixVarSq += coreTurb * coreTurb;
          }
          if (ambientSpeed2 > 0.01 && v > 0.12 && along > 0.15) {
            // Unresolved two-stream variance when oblique diastolic AR collides with mitral inflow
            const dv2 = (arVx - ambVx) ** 2 + (arVy - ambVy) ** 2 + (arVz - ambVz) ** 2;
            const wColl = velocityShare * (1 - velocityShare) * smoothstep(0.15, 0.65, along);
            mixVarSq += 0.55 * wColl * dv2;
          }
          if (mixVarSq > 0) {
            out.mixingWidthMps = Math.max(out.mixingWidthMps ?? 0, Math.sqrt(mixVarSq));
          }
          const neckBlend = smoothstep(0.15, 0.7, along);
          const baseTurb = turbulence * (0.35 + 0.65 * neckBlend);
          const jetDispersion = baseTurb + 0.22 * neckBlend * Math.min(1, rho / Math.max(0.08, rHalf / neckScale));
          out.dispersion = Math.max(out.dispersion, jetDispersion * velocityShare);
          out.present = 1;
        }
      } else if (along < 0 && allowArPisa) {
        // 3D hemispheric aortic-side PISA conserving Q_AR = 2·π·d²·v
        const d = Math.hypot(dx, dy, dz);
        const rShell30 = Math.sqrt(q / (2 * Math.PI * 30));
        const rMax = Math.min(2.4, Math.max(1.6, rShell30 * 1.9));
        if (d > 0.05 && d < rMax) {
          const qx = dx - ax.x * t,
            qy = dy - ax.y * t,
            qz = dz - ax.z * t;
          const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
          const vHemisphere = q / (2 * Math.PI * d * d * 100);
          const hemiWeight = convergenceWeight(rho, -along, r0, 0.12, 0.38);
          const v = Math.min(vj * 0.85, vHemisphere) * fadeOut(d, rMax * 0.78, rMax) * hemiWeight;
          if (v > 0.03) {
            out.vx += (-dx / d) * v;
            out.vy += (-dy / d) * v;
            out.vz += (-dz / d) * v;
            out.dispersion = Math.max(out.dispersion, 0.06);
            out.present = 1;
          }
        }
      }
    }
  }
}
