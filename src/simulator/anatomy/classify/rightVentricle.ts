import { rvBandRadiiGradient } from './rvBandRadii';
import { setSurfaceNormal } from './surfaceGradient';
import { fastAtan2 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import { Structure, Tissue } from '../tissue';
import { sdCapsule, sdRoundCone, smin } from '../sdf';
import { skirtOffsetAt, tvInflowSdf } from '../valveSkirt';
import {
  rvCrescent, rvInflowSdf, rvMaterialFrame, rvRadialState, rvReferenceTrabecularDepth,
  rvSeptomarginalInset, rvTrabecularInset,
} from '../rv';
import { ctx, setSample, type ClassifyCtx } from './context';
import { LV_WALL_BASAL_OVERHANG_CM } from '../heartFrame';
import { PA_WALL_CM, pulmonaryTrunkDistance } from '../greatVessels';

function pulmonarySurface(q: ClassifyCtx, side: number): number {
  return side * pulmonaryTrunkDistance(q.A, q.hp.pvZ, q.x, q.y, q.z);
}

/** Thicken just the compact layer (4 → 5 mm normal, 7 → 8.75 mm in PH).
 * Endocardial trabeculae and the external sac have their own boundaries. */
export function rvFreeWallNow(freeWallCm: number, contraction: number): number {
  return freeWallCm * (1 + 0.25 * contraction);
}

/**
 * The apical RV free wall gives back its systolic thickening toward the thin distal apex
 * (`apQ` 0.60 -> 0.92), so `PSAX-Apex ES` keeps a lumen instead of a solid grey cap. It acts with the
 * contraction only, most of it by mid-systole: the end-diastolic wall, and the sac, the diaphragm and the PLAX contrast fitted
 * on it, stay as they were. Basal & mid thickness (`apQ <= 0.60`, PLAX/Subcostal/A4C calipers) is
 * bit-identical. Shared 1:1 with `pericardium.ts`, `glslHeart.ts`, and `glslHeartChambers.ts`.
 */
export function rvFreeWallAt(
  freeWallCm: number,
  contraction: number,
  z: number,
  tvPlane: number,
  zApex: number,
  fine: boolean,
): number {
  const base = rvFreeWallNow(freeWallCm, contraction);
  if (!fine) return base;
  const apQ = (z - tvPlane) / Math.max(0.5, zApex - tvPlane);
  return base * (1 - 0.62 * contraction * (2 - contraction) * smoothstep(0.60, 0.92, apQ));
}

/**
 * Blend (cm) of the smooth union between the RV body and the outflow cones (decision 214): the inflow sinus narrows into
 * the infundibulum without a boundary (Ho and Nihoyannopoulos, Heart 2006). A plain union left a crease between the two
 * lumens, and in systole, when the body pulled in, a band of wall a centimetre thick between them in the long axis.
 */
export const RV_OUTFLOW_BLEND_CM = 0.6;
/** Systolic inward radial shift (XY center fraction) & lumen shortening of the muscular proximal/mid RVOT cones. */
export const RVOT_INWARD_A = 0.08;
export const RVOT_INWARD_M = 0.05;
export const RVOT_RADIAL_A = 0.18;
export const RVOT_RADIAL_M = 0.14;

/**
 * Where the free wall stops at the annulus plane (decision 367): from RV_HINGE_INNER_CM inside the tricuspid ring to
 * RV_HINGE_REACH_CM outside it, over the hinge and the groove beside it, never under the infundibulum, which rises above
 * the plane. Deeper inside the ring the crescent's wall still closes the atrium's floor where the atrium's body does not
 * reach it: cut there too, the atrium of the HFrEF case opened onto epicardial fat 0.6 radii behind the ring's centre.
 */
export const RV_HINGE_INNER_CM = 0.5;
export const RV_HINGE_REACH_CM = 1.5;

/** Radial scale of the outflow tract and pulmonary root with the contraction. */
export function rvOutflowScale(contraction: number): number {
  return 0.85 + 0.15 * (1 - contraction);
}

/** Homogeneous systolic scale factor (center inward shift or lumen shortening) for the muscular proximal/mid RVOT. */
export function rvotContractionScale(sEff: number, factor: number): number {
  return 1 - factor * Math.max(0, Math.min(1.2, sEff));
}

/** Invert longitudinal shortening from the moving tricuspid hinge to the fixed apex. */
function rvWallMaterialZ(c: ClassifyCtx) {
  const apex = c.A.rvApexFrac * c.m.lv.lengthCm;
  const basal = Math.max(0, Math.min(1, (apex - c.z) / Math.max(0.5, apex - c.A.tvCenter.z - c.hp.tvZ)));
  return c.z - c.hp.tvZ * basal;
}

/** Cavity + inflow + outflow used by both the wall and the smooth epicardial union. */
export function rvWallFields(c: ClassifyCtx): void {
  const { m, hp, A, x, y, z, az } = c;
  const V = hp.valves;
  const s = hp.state.contraction;
  const rvTmp = c.rvSdf;
  rvCrescent(m, hp, A, x, y, z, az, rvTmp);
  // Carry the septal insertion with the apical LV shell. Keep the two
  // groove tips and the polar cap fixed. The pressure-loaded free wall
  // expands over a broad mid-ventricular arc, clear of the annular hinge.
  const fine = !m.atrialVolumeReference && !m.calibratingChambers;
  const tvPlane = A.tvCenter.z + hp.tvZ;
  const cap = A.rvApexFrac * m.lv.lengthCm;
  const width = rvTmp[2]! - rvTmp[1]!;
  if (fine && width > 0 && z > tvPlane && z < cap) {
    const level = (z - tvPlane) / (cap - tvPlane);
    // The band and its Jacobian use the unmodified crescent. Protect the
    // entire bowed ellipse (0.64–0.71 plus both half-heights) in its own
    // moving coordinate, independent of tricuspid excursion.
    const material = (z - hp.zAnn) / (m.lv.lengthCm - hp.zAnn);
    const side = smoothstep(0, 0.48, width);
    // Widen the inflow side only. Fade out towards the anterior
    // infundibulum so that the pulmonary outflow keeps its own motion.
    const load = A.rvT > 4.1 ? smoothstep(4.1, 4.9, A.rvT) * (1 - smoothstep(0, 0.5, Math.sin(az))) : 0;
    const body = smoothstep(0.2, 0.39, level) * (1 - smoothstep(0.47, 0.61, material));
    const apical = smoothstep(0.75, 0.84, material) * (1 - smoothstep(0.9, 1, level));
    const gain = side * (load * body * 1.3 + apical * (0.05 + 0.24 * s));
    const inset = side * (0.10 * apical + load * body * 0.34);
    if (gain > 0) {
      const r = Math.hypot(x, y);
      rvTmp[1] = rvTmp[1]! - inset;
      rvTmp[2] = rvTmp[2]! + gain;
      rvTmp[0] = Math.max(rvTmp[1]! - r, r - rvTmp[2]!, z - cap, tvPlane - z);
    }
  }
  const dRv = rvTmp[0]!;
  const dRvU = smin(dRv, rvInflowSdf(x, y, z, V.tv, hp.tvZ, rvTmp[2]!, !m.atrialVolumeReference), 0.3);
  const sEff = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, s) * A.rvRadialScale;
  const kB = rvOutflowScale(s);
  const cA = m.atrialVolumeReference ? 1 : rvotContractionScale(sEff, RVOT_INWARD_A);
  const cM = m.atrialVolumeReference ? 1 : rvotContractionScale(sEff, RVOT_INWARD_M);
  const kA = m.atrialVolumeReference ? kB : rvotContractionScale(sEff, RVOT_RADIAL_A);
  const kM = m.atrialVolumeReference ? kB : rvotContractionScale(sEff, RVOT_RADIAL_M);
  // Early-diastolic tamponade buckling also indents the anterior infundibular RVOT wall inward
  // behind the anterior effusion; zero at ED/ES and on all non-tamponade hearts.
  const colA = m.atrialVolumeReference ? 1 : 1 - 0.22 * hp.rvCollapse;
  const colM = m.atrialVolumeReference ? 1 : 1 - 0.16 * hp.rvCollapse;
  const colRa = m.atrialVolumeReference ? 1 : 1 - 0.18 * hp.rvCollapse;
  const colRm = m.atrialVolumeReference ? 1 : 1 - 0.12 * hp.rvCollapse;
  // outflow: infundibulum → subpulmonary region as two tapering segments bowed anteriorly over the aortic root
  // the outflow tract and the pulmonary root move with the base (pvZ, decision 111); proximal/mid muscular
  // infundibulum (rvotA/rvotM) contracts homogeneously inward with the anterior RV free wall while rvotB stays
  // anchored to the fibrous pulmonary annulus and trunk.
  const pvZ = hp.pvZ;
  const zo = z - pvZ;
  const dRvotA = sdRoundCone(
    x,
    y,
    zo,
    A.rvotA.x * cA,
    A.rvotA.y * cA * colA,
    A.rvotA.z,
    A.rvotM.x * cM,
    A.rvotM.y * cM * colM,
    A.rvotM.z,
    A.rvotRa * kA * colRa,
    A.rvotRm * kM * colRm,
  );
  const dRvotB = sdRoundCone(
    x,
    y,
    zo,
    A.rvotM.x * cM,
    A.rvotM.y * cM * colM,
    A.rvotM.z,
    A.rvotB.x,
    A.rvotB.y,
    A.rvotB.z,
    A.rvotRm * kM * colRm,
    A.rvotR * kB,
  );
  const dRvot = m.atrialVolumeReference ? Math.min(dRvotA, dRvotB) : smin(dRvotA, dRvotB, 0.06);
  c.rvBody = dRv;
  c.rvInflow = dRvU;
  c.rvOutflow = dRvot;
  let cavity = smin(dRvU, dRvot, RV_OUTFLOW_BLEND_CM);
  // Round the anterior return of the crescent into the infundibulum.
  // Recruit the inner muscle through systole. Fade through the compact
  // wall to keep the epicardial contour and the septal insertion stable.
  if (fine && y > 0 && x < 0 && z > tvPlane && z < cap && width > 0) {
    const level = (z - tvPlane) / (cap - tvPlane);
    const anterior = Math.max(0, 1 - ((az - 2.12) / 0.52) ** 2);
    const shoulder = smoothstep(0.34, 0.64, level) * (1 - smoothstep(0.89, 1, level));
    const free = smoothstep(0, 0.85, Math.hypot(x, y) - rvTmp[1]!);
    const gain = smoothstep(0.18, 0.88, s) * anterior * anterior * shoulder * free * smoothstep(0.15, 0.85, width);
    const wall = rvFreeWallNow(m.anatomy.rv.freeWallThicknessCm, s);
    cavity += 0.16 * gain * (1 - smoothstep(0, wall, cavity));
  }
  // External pressure acts on the combined wall, including the inflow
  // column and the proximal infundibulum, not just the underlying crescent.
  if (fine && hp.rvCollapse > 0) {
    const r = Math.hypot(x, y);
    const axial = (z - tvPlane - 0.26 * m.lv.lengthCm) / (0.21 * m.lv.lengthCm);
    const patch = Math.max(0, 1 - axial * axial);
    const free = smoothstep(-0.25, 0.55, r - rvTmp[1]!);
    cavity += 0.50 * hp.rvCollapse * patch * patch * free;
  }
  rvTmp[0] = cavity;
}

/** Extra compact muscle on the lateral arc. The pericardial envelope
 * and the wall sample the same thickness, leaving the blood pool intact. */
export function rvLateralThickening(c: ClassifyCtx): number {
  const { x, y, z, m, A, hp } = c;
  if (x >= 0 || m.atrialVolumeReference || m.calibratingChambers) return 0;
  const level = (z - A.tvCenter.z - hp.tvZ) / Math.max(0.5, A.rvApexFrac * m.lv.lengthCm - A.tvCenter.z - hp.tvZ);
  const lateral = smoothstep(0.7, 2.1, -x) * (1 - smoothstep(1, 3.4, y))
    * smoothstep(0.08, 0.32, level) * (1 - smoothstep(0.76, 0.97, level));
  // Limit the increase at the basal caliper and recruit the mid wall.
  const gain = 0.04 + 0.14 * smoothstep(0.27, 0.62, level);
  return gain * smoothstep(0.05, 1, hp.state.contraction) * lateral / (1 + 3 * m.anatomy.pericardium.effusionCm);
}

/** Offset the two radial faces independently. Offsetting all four faces
 * with a shared cutoff also grew an isolated strip parallel to the septum.
 * Leave rvSdf[0] smooth for epicardium, pericardium and wall transport. */
function rvEndocardium(c: ClassifyCtx): number {
  const { m, hp, A, x, y, az, rvSdf } = c;
  const d = rvSdf[0]!;
  const mz = rvWallMaterialZ(c);
  const width = rvSdf[2]! - rvSdf[1]!;
  if (mz <= 0.24 * m.lv.lengthCm || width <= 0 || m.atrialVolumeReference || m.calibratingChambers) return d;
  const e = rvRadialState(hp.rvRadialTvZ ?? hp.tvZ, A.rvTapseCm, hp.state.contraction) * A.rvRadialScale;
  const r = Math.hypot(x, y);
  // A ridge merges into the moving anterior papillary base. Avoid
  // superimposing its full height where the muscle already fills the
  // footprint. Use the same taper along the entire radial line.
  const p = hp.rvPap;
  // The septomarginal insertion fans out with the annulus (u=1 in
  // dBand below). Share that footprint with the trabecular relief,
  // otherwise a second ridge crosses the band during contraction.
  const spread = 1.6 * Math.max(0, A.tvR - 1.7);
  const u = ((y * p[0]! - x * p[1]!) / Math.max(0.1, r) + spread) / (0.65 + spread);
  const v = (c.z - p[2]!) / 0.85;
  const foot = x < 0 ? Math.max(0, 1 - u * u - v * v) : 0;
  const inset = rvTrabecularInset(mz, m.lv.lengthCm, az, width, e) * (1 - 0.48 * foot * foot);
  const septal = rvSeptomarginalInset(mz / m.lv.lengthCm, az, width);
  // The tricuspid inlet can approach the free wall from the outside.
  // Carry its blend at the ridge's foot along the whole radial line.
  // Sampling it at each depth can split a ridge off the compact wall.
  let free = r - rvSdf[2]! + inset - c.rvInflow;
  if (free > 0) {
    const k = rvSdf[2]! / Math.max(0.1, r);
    const inlet = tvInflowSdf(x * k, y * k, c.z, hp.valves.tv, hp.tvZ);
    free += smin(0, Math.max(0, inlet), 0.3);
    // Fade in at the start of the trabecular chart over the maximum
    // displacement of the smooth union (0.3 / 4 cm).
    free *= smoothstep(0, 0.075, mz - 0.36 * m.lv.lengthCm);
  }
  return d + Math.max(0, Math.min(width, free), septal - (c.rvBody - (rvSdf[1]! - r)));
}

function rvSurface(q: ClassifyCtx, face: number): number {
  q.az = fastAtan2(q.y, q.x);
  rvWallFields(q);
  return face < 0 ? -rvEndocardium(q) : q.rvSdf[0]!;
}

// In the overlap with the tricuspid inlet, a diagonal tetrahedral probe can
// cross the inflow limiter at only one corner. Sample opposing axes 10 µm
// apart from the centre on protruding ridges, keeping the compact-wall path.
const ridgeProbe: ClassifyCtx = { ...ctx, rvSdf: new Float64Array(3) };
function setRvRidgeNormal(c: ClassifyCtx): void {
  const q = ridgeProbe;
  q.m = c.m;
  q.hp = c.hp;
  q.A = c.A;
  const fine = !c.m.atrialVolumeReference && !c.m.calibratingChambers;
  const tvPlane = c.A.tvCenter.z + c.hp.tvZ;
  const zApex = c.A.rvApexFrac * c.m.lv.lengthCm;
  const fwBase = c.m.anatomy.rv.freeWallThicknessCm;
  const contr = c.hp.state.contraction;
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < 6; i++) {
    const sign = i % 2 === 0 ? 1 : -1;
    q.x = c.x + (i < 2 ? sign * 0.001 : 0);
    q.y = c.y + (i >= 2 && i < 4 ? sign * 0.001 : 0);
    q.z = c.z + (i >= 4 ? sign * 0.001 : 0);
    const inner = rvSurface(q, -1);
    const fwQ = rvFreeWallAt(fwBase, contr, q.z, tvPlane, zApex, fine);
    // Round the medial-axis switch deep inside coarse bundles. This
    // leaves both zero surfaces fixed and avoids a step in the normal.
    const value = -sign * smin(-inner, fwQ - q.rvSdf[0]!, 0.04);
    if (i < 2) nx += value;
    else if (i < 4) ny += value;
    else nz += value;
  }
  const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
  if (len > 1e-7) {
    c.out.nx = nx / len;
    c.out.ny = ny / len;
    c.out.nz = nz / len;
  }
}

// The two wall radii depend on azimuth and height, even across the thin band.
// Differentiate the same fastAtan2 polynomial that indexes the crescent.
export function rvBandAzSlope(x: number, y: number): number {
  const hi = Math.max(Math.abs(x), Math.abs(y)) + 1e-12;
  const a = Math.min(Math.abs(x), Math.abs(y)) / hi;
  const s = a * a;
  return (((-7 * 0.0464964749 * s + 5 * 0.15931422) * s - 3 * 0.327622764) * s + 1) / (hi * hi);
}

const radiusSlopes = new Float64Array(4);

/**
 * Acoustic union within the occupied myocardium. The masks keep their calibrated
 * volumes and label priority. The acoustic distance and its normal extend through
 * the insertion on BOTH sides, so there is no reflecting face inside the muscle.
 * Extend the muscle chart through the attachment, fading to the native wall
 * chart within 1.2 mm. The free span never samples the wall cylinder.
 */
function rvMuscles(c: ClassifyCtx, endo: number, wall: boolean): void {
  const { x, y, z, hp, A, out, rvSdf } = c;
  if (x >= 0 || (wall && endo >= 0.12)) return;
  const P = hp.rvPap, rest = hp.rvRest;
  const L = c.m.lv.lengthCm;
  const rIn = rvSdf[1]!, rOut = rvSdf[2]!;
  const span = Math.max(0.1, rOut - rIn);
  const r = Math.hypot(x, y);
  // A hard clamp at the bare septum would drop du/dr to zero on the
  // wall side. Continue the end tangent briefly inside the socket only.
  const fraction = (r - rIn) / span;
  const station = Math.min(1, Math.max(0, fraction));
  const extension = fraction - station;
  const falloff = 1 / (1 + 8 * Math.abs(extension));
  const u = station + extension * falloff;
  const sn = Math.sin(A.rvPapAz);
  const y0 = -0.06 + u * (0.06 + rOut * sn);
  const arch = 4 * u * (1 - u);
  const level = 0.64 + 0.07 * u + 0.022 * arch;
  const z0 = hp.zAnn + (L - hp.zAnn) * level;
  const fan = Math.max(0, A.tvR - 1.7);
  const spread = fan * (1.2 + 0.4 * u);
  const w = 0.39 + 0.26 * u;
  const height = 0.195 + 0.025 * u - 0.024 * arch;
  const thin = 1 + 0.75 * spread / w;
  const t = (y - y0 - spread) / (w + spread);
  const h = (z - z0) / height * thin;
  const rho = Math.hypot(t, h);
  const band = 0.18 * (rho - 1);
  const pap = sdRoundCone(x, y, z, P[0]!, P[1]!, P[2]!, P[3]!, P[4]!, P[5]!, P[6]!, P[7]!);
  if (!wall && Math.min(band, pap) >= 0) return;
  const muscle = smin(band, pap, 0.06);
  const mural = wall ? out.sdf : -endo;
  if (wall && muscle >= 0.08) return;
  // Keep each material label stable on its own side of the insertion.
  const bandShare = 1 - smoothstep(0, 0.06, band);
  const papShare = (1 - bandShare) * (1 - smoothstep(0, 0.08, pap));
  const bandWeight = Math.min(1, Math.max(0, 0.5 + (pap - band) / 0.12));
  let nx = 0, ny = 0, nz = 0, mx = 0, my = 0, mz = 0;
  if (bandWeight > 0 || bandShare > 0) {
    // Chain rule for .18 (||(t,h)|| - 1). Include both taper derivatives,
    // the bow, the annular fan and the motion of the chart's two faces.
    const dt = -(0.06 + rOut * sn + 0.4 * fan + t * (0.26 + 0.4 * fan)) / (w + spread);
    const dArch = 4 - 8 * u;
    const dThin = 0.75 * (0.4 * fan * w - 0.26 * spread) / (w * w);
    const dh = -(L - hp.zAnn) * (0.07 + 0.022 * dArch) * thin / height
      + h * (dThin / thin - (0.025 - 0.024 * dArch) / height);
    const du = (t * dt + h * dh) * falloff * falloff / span;
    const widthTerm = rOut - rIn > 0.1 ? fraction * du : 0;
    const inner = widthTerm - du;
    const outer = -widthTerm - t * u * sn / (w + spread);
    rvBandRadiiGradient(c, radiusSlopes);
    const da = (inner * radiusSlopes[0]! + outer * radiusSlopes[2]!) * rvBandAzSlope(x, y);
    const dr = du / Math.max(1e-6, r);
    const k = 0.18 / Math.max(1e-6, rho);
    nx = k * (dr * x - da * y);
    ny = k * (dr * y + da * x + t / (w + spread));
    nz = k * (inner * radiusSlopes[1]! + outer * radiusSlopes[3]! + h * thin / height);
    // Reconstruct the same station at rest. Both elliptical radii already
    // have their ED values because they depend only on station and case.
    const radial = rest[0]! + u * (rest[1]! - rest[0]!);
    const sy = -0.06 + u * (0.06 + rest[1]! * sn) + spread + t * (w + spread);
    mx = -bandShare * Math.sqrt(Math.max(0, radial * radial - sy * sy));
    my = bandShare * sy;
    mz = bandShare * (L * level + h * height / thin);
  }
  if (bandWeight < 1 || papShare > 0) {
    const ax = P[3]! - P[0]!, ay = P[4]! - P[1]!, az = P[5]! - P[2]!;
    const px = x - P[0]!, py = y - P[1]!, pz = z - P[2]!;
    const len2 = Math.max(1e-12, ax * ax + ay * ay + az * az);
    const f = (px * ax + py * ay + pz * az) / len2;
    const rx = px - ax * f, ry = py - ay * f, rz = pz - az * f;
    const radius = Math.sqrt(rx * rx + ry * ry + rz * rz);
    const taper = P[6]! - P[7]!;
    // Tangency point on the generator of sdRoundCone, including its two
    // spherical caps. The centre of the tangent sphere lags the axial foot.
    const foot = Math.min(1, Math.max(0, f - radius * taper /
      Math.sqrt(Math.max(1e-12, len2 * (len2 - taper * taper)))));
    const gx = px - ax * foot, gy = py - ay * foot, gz = pz - az * foot;
    const len = Math.sqrt(gx * gx + gy * gy + gz * gz);
    const k = len > 1e-6 ? (1 - bandWeight) / len : 0;
    nx = nx * bandWeight + k * gx;
    ny = ny * bandWeight + k * gy;
    nz = nz * bandWeight + k * gz;
    if (papShare > 0) {
      // Rotate each transverse section back to the ED axis. Use projected
      // +X and its orthogonal in both frames (the axis always points basally).
      const bx = rest[5]! - rest[2]!, by = rest[6]! - rest[3]!, bz = rest[7]! - rest[4]!;
      const al = Math.sqrt(len2), bl = Math.sqrt(bx * bx + by * by + bz * bz);
      const ar = Math.sqrt(ay * ay + az * az), br = Math.sqrt(by * by + bz * bz);
      const scale = (0.42 * 0.9) / P[6]!;
      const side = scale * (ay * pz - az * py) / ar;
      const forward = scale * rx * al / ar;
      const station = Math.min(1, Math.max(0, f));
      const along = station + (f - station) * scale * al / bl;
      mx += papShare * (rest[2]! + along * bx + forward * br / bl);
      my += papShare * (rest[3]! + along * by - side * bz / br - forward * bx * by / (br * bl));
      mz += papShare * (rest[4]! + along * bz + side * by / br - forward * bx * bz / (br * bl));
    }
  }
  const keep = wall ? 1 - smoothstep(0.02, 0.12, endo) : 1;
  const weight = keep * Math.min(1, Math.max(0, 0.5 + (mural - muscle) / 0.16));
  if (weight < 1) {
    if (!wall) {
      // Match the wall's own normal probe on each side of the insertion.
      if (endo === rvSdf[0]) setSurfaceNormal(c, rvSurface, -1);
      else setRvRidgeNormal(c);
    }
    nx = nx * weight + out.nx * (1 - weight);
    ny = ny * weight + out.ny * (1 - weight);
    nz = nz * weight + out.nz * (1 - weight);
  }
  const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
  if (len <= 1e-6) { nx = 0; ny = 1; nz = 0; }
  const d = smin(muscle, mural, 0.08);
  if (wall) {
    // Wall scatterers read myo.m, while other modes read the sample directly.
    const wWall = 1 - keep * (bandShare + papShare);
    const m = out.myo!.m;
    m[0] = wWall * m[0] + keep * mx;
    m[1] = wWall * m[1] + keep * my;
    m[2] = wWall * m[2] + keep * mz;
    out.mx = wWall * out.mx + keep * mx;
    out.my = wWall * out.my + keep * my;
    out.mz = wWall * out.mz + keep * mz;
    out.sdf += keep * (d - out.sdf);
    out.nx = nx / (len > 1e-6 ? len : 1);
    out.ny = ny / (len > 1e-6 ? len : 1);
    out.nz = nz / (len > 1e-6 ? len : 1);
  } else {
    setSample(out, Tissue.Myocardium, d, nx, ny, nz, mx, my, mz, 0,
      band < 0 ? Structure.ModeratorBand : Structure.RvPapillary);
  }
}

/**
 * RV: crescent around the septum, infundibulum, outflow, pulmonary trunk and branches. Leaves c.rvSdf[0] as the
 * distance to the RV cavity united with the tricuspid inflow and the outflow tract, the cavity its wall is drawn around,
 * which the pericardium reads. True when the point is one of these.
 */
export function classifyRightVentricle(c: ClassifyCtx): boolean {
  const { m, hp, A, x, y, z, out, az } = c;
  const V = hp.valves, s = hp.state.contraction, pvZ = hp.pvZ, zo = z - pvZ;
  rvWallFields(c);
  const { rvSdf: rvTmp, rvBody: dRv, rvInflow: dRvU, rvOutflow: dRvot } = c;
  const dCavRv = rvTmp[0]!;
  const fineFw = !m.atrialVolumeReference && !m.calibratingChambers;
  let fw = rvFreeWallAt(
    m.anatomy.rv.freeWallThicknessCm,
    s,
    z,
    A.tvCenter.z + hp.tvZ,
    A.rvApexFrac * m.lv.lengthCm,
    fineFw,
  );
  // pulmonary trunk from the valve to the bifurcation; right branch behind the ascending aorta, left branch
  const dTrunk = pulmonaryTrunkDistance(A, pvZ, x, y, z);
  const vx = x - A.rvotB.x,
    vy = y - A.rvotB.y,
    vz = zo - A.rvotB.z;
  if (dTrunk < 0) {
    // The rounded root cap overlaps the infundibulum. Keep its continuous blood
    // surface, but separate the two flow domains at the moving pulmonary annulus.
    const ventricular = vx * A.paDir.x + vy * A.paDir.y + vz * A.paDir.z < 0;
    setSample(out, Tissue.Blood, dTrunk, vx, vy, vz, x, y, z, 0,
      ventricular ? Structure.Rvot : Structure.PulmonaryArtery);
    return true;
  }
  if (dTrunk < PA_WALL_CM && dRvot > 0 && dRvU > 0 && (m.atrialVolumeReference || dCavRv > 0)) {
    setSample(
      out,
      Tissue.VesselWall,
      -Math.min(dTrunk, PA_WALL_CM - dTrunk),
      vx,
      vy,
      vz,
      x,
      y,
      z,
      0,
      Structure.PulmonaryArtery,
    );
    // Follow the local intima/adventitia over the valve-to-trunk transition
    // and through the bifurcation, including the taper of the right branch.
    if (!m.atrialVolumeReference && !m.calibratingChambers)
      setSurfaceNormal(c, pulmonarySurface, dTrunk < PA_WALL_CM - dTrunk ? -1 : 1);
    return true;
  }
  // tricuspid inflow: the RV cavity and its wall reach the whole annulus. The crescent is closed at the tricuspid
  // plane, so its wall ran as a floor 0.5-1.5 cm thick across the orifice, and in systole its free wall pulled in
  // while the annulus stayed put: the lateral hinge sat outside the heart in 6-10 of 10 frames of eleven cases.
  const fine = !m.atrialVolumeReference && !m.calibratingChambers;
  fw += rvLateralThickening(c);
  let endo = dCavRv;
  if (dCavRv < 0) {
    const sc3 = 1 - 0.3 * s;
    let rvTrab = false;
    // The smooth union can extend beyond the unblended crescent. Carry the
    // same endocardial surface all the way to the tricuspid inlet.
    if (fine) {
      endo = rvEndocardium(c);
      rvTrab = endo > 0;
    }
    if (!fine && dRv < 0) {
      // Keep the registered capsule, cone and their original acoustic samples.
      const L = m.lv.lengthCm, rIn = rvTmp[1]!, rOut = rvTmp[2]!;
      const rB = rOut - fw * 1.2;
      const dBand = sdCapsule(x, y, z, -(rIn + 0.12), -0.2, L * 0.6,
        rB * Math.cos(A.rvPapAz), rB * Math.sin(A.rvPapAz), L * 0.68, 0.31);
      if (dBand < 0) {
        setSample(out, Tissue.Myocardium, dBand, 0, 0, 1, x, y, z, 0, Structure.ModeratorBand);
        return true;
      }
      const P = hp.rvPap;
      const dRp = sdRoundCone(x, y, z, P[0]!, P[1]!, P[2]!, P[3]!, P[4]!, P[5]!, P[6]!, P[7]!);
      if (dRp < 0) {
        setSample(out, Tissue.Myocardium, dRp, x, y, 0, x, y, z, 0, Structure.RvPapillary);
        return true;
      }
      // coarse RV endocardial trabecular meshwork along the free wall and RV apex (clear of septal gap)
      const trabDepth = rvReferenceTrabecularDepth(z, L, az);
      rvTrab = trabDepth > 0 && Math.hypot(x, y) > rIn + 0.12 && dRv + trabDepth > 0;
    }
    const rr = Math.hypot(x, y) || 1;
    // the supraventricular crest (decision 334): above the annulus the inflow column is atrium, and between it and the
    // outflow tract stands the muscular fold that parts the tricuspid orifice from the pulmonary one (Ho and
    // Nihoyannopoulos, Heart 2006). The smooth union of decision 214 joined them: right atrial blood against the
    // infundibulum's over 0.2-1.4 cm² in every case. The column keeps a free wall's thickness from the outflow tract.
    const zAnnulus = A.tvCenter.z + hp.tvZ + skirtOffsetAt(V.tv, x, y, !m.atrialVolumeReference);
    if (dRvot >= dRvU && dRv >= 0 && z <= zAnnulus && dRvot < fw) {
      setSample(
        out,
        Tissue.Myocardium,
        // both positive where the crest stands
        -Math.min(fw - dRvot, dRvot - dRvU),
        x / rr,
        y / rr,
        0,
        x,
        y,
        z,
        0,
        Structure.RvWall,
      );
      rvMaterialFrame(out, m, hp, A, x, y, z, rvWallMaterialZ(c), dRvot, fw);
      return true;
    }
    setSample(
      out,
      rvTrab ? Tissue.Myocardium : Tissue.Blood,
      rvTrab ? (fine ? -smin(endo, fw - dCavRv, 0.04) : -fw) : endo,
      x / rr,
      y / rr,
      0,
      x / sc3,
      y / sc3,
      rvTrab ? rvWallMaterialZ(c) : z,
      0,
      rvTrab
        ? Structure.RvWall
        : dRvot < dRvU
          ? Structure.Rvot
          : // the inflow column above the annulus is atrium (the annulus level itself since decisions 133 and 138)
            dRv >= 0 && z <= zAnnulus
            ? Structure.RaCavity
            : Structure.RvCavity,
    );
    if (rvTrab && fine) setRvRidgeNormal(c);
  } else if (dCavRv < fw) {
    // the free wall ends at its tricuspid hinge (decision 367), as the left ventricle's ends at its mitral one (decision
    // 327): above the annulus, around the ring and clear of the outflow tract, the atrium and the groove take its place
    const zHingeT = A.tvCenter.z + hp.tvZ + skirtOffsetAt(V.tv, x, y, !m.atrialVolumeReference) - LV_WALL_BASAL_OVERHANG_CM;
    const ring = Math.hypot(x - V.tv.cx, y - V.tv.cy) - V.tv.R;
    if (
      z < zHingeT &&
      dRvot >= (m.atrialVolumeReference ? fw : fw + 0.35) &&
      ring > -RV_HINGE_INNER_CM &&
      ring < RV_HINGE_REACH_CM &&
      (m.atrialVolumeReference || y <= V.tv.cy + 1.8)
    )
      return false;
    const rr = Math.hypot(x, y) || 1;
    endo = rvEndocardium(c);
    setSample(
      out,
      Tissue.Myocardium,
      -Math.min(endo, fw - dCavRv),
      x / rr,
      y / rr,
      0,
      x / (1 - 0.3 * s),
      y / (1 - 0.3 * s),
      rvWallMaterialZ(c),
      0,
      Structure.RvWall,
    );
    setSurfaceNormal(c, rvSurface, endo < fw - dCavRv ? -1 : 1);
  } else return false;
  const wall = out.structure === Structure.RvWall;
  if (wall) rvMaterialFrame(out, m, hp, A, x, y, z, out.mz, dCavRv, fw);
  if (fine && (wall || dRv < 0)) rvMuscles(c, endo, wall);
  return true;
}
