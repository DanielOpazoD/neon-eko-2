import type { Vec3 } from '@/core/vec3';
import { smoothstep } from '@/core/vec3';
import { AORTIC_BRANCH_SUBSEGS, buildAorticArch, type AorticArchGeometry } from '@/simulator/anatomy/aorticArch';
import { anchorsCached } from '@/simulator/anatomy/anchors';
import {
  AORTIC_ARCH_SEGMENTS_END,
  AORTIC_EXTENSION_SEGMENTS,
  type AorticExtension,
} from '@/simulator/anatomy/aorticExtension';
import { heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import { heartSwingX } from '@/simulator/anatomy/heartPose';
import {
  vascularTubeDistance,
  type TubeDistance,
  type VascularPathPoint,
} from '@/simulator/anatomy/vascularTube';
import {
  DESC_AORTA_R,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  descAortaScale,
  diaphragmY,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt, sampleTable, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { FlowSample } from './flowField';

/** Edge index of the descending thoracic aorta continuation in `AorticNetwork.edges`. */
export const AORTIC_DESCENDING_EDGE = AORTIC_EXTENSION_SEGMENTS;
/** Continuation from the aortic hiatus to the distal abdominal reservoir. */
export const AORTIC_ABDOMINAL_EDGE = AORTIC_DESCENDING_EDGE + 1;
export const ABDOMINAL_LENGTH_CM = 12;
const DISTAL_OUTLET = 3;
const VISCERAL_OUTLET = 4;

/** Signed distance caudal to the transverse section through the centre of the hiatus. */
export function abdominalAortaDepthCm(thorax: ThoraxModel, torsoY: number): number {
  return diaphragmY(thorax, DESC_AORTA_X, DESC_AORTA_Z + thorax.columnShiftCm) - torsoY;
}

/** First sub-segment edge index in `AorticNetwork.edges` for supra-aortic branch `branch` (0=BCA, 1=LCCA, 2=LSA). */
export function aorticBranchEdgeStart(branch: number): number {
  return AORTIC_ARCH_SEGMENTS_END + branch * AORTIC_BRANCH_SUBSEGS;
}

/** Reduced incompressible network: dV/dt + Qout - Qin = 0 on each material edge.
 * This solves continuity with prescribed wall motion, not momentum or pulse-wave propagation.
 * See DOI 10.1098/rsif.2020.0881, eq. 2.1; the missing momentum equation is an explicit limitation.
 */
type Edge = readonly [VascularPathPoint, VascularPathPoint];
export interface AorticNetwork {
  edges: Edge[];
  before: Edge[];
  after: Edge[];
  dtS: number;
  storageMlps: Float64Array;
  startMlps: Float64Array;
  /** Signed terminal flows: three supra-aortic branches, distal aorta, visceral bed. */
  outletsMlps: Float64Array;
  inflowMlps: number;
  /** Branch junction's main-edge index and material coordinate. */
  junctions: { segment: number; u: number; branch: number }[];
}
function length(e: Edge): number {
  return Math.hypot(e[1].p.x - e[0].p.x, e[1].p.y - e[0].p.y, e[1].p.z - e[0].p.z);
}
/** Volume of the swept 1-D frustum, not a voxel union of overlapping junctions. cm³ = mL. */
export function vascularEdgeVolume(e: Edge, u = 1): number {
  const r = e[0].radiusCm,
    d = e[1].radiusCm - r;
  return Math.PI * length(e) * (r * r * u + r * d * u * u + (d * d * u * u * u) / 3);
}
type AorticContinuation = (pose: HeartPose) => AorticExtension;

function edgesAt(heart: HeartModel, thorax: ThoraxModel, g: AorticArchGeometry, pressure: number): Edge[] {
  const edges: Edge[] = [];
  for (const path of [g.arch, ...g.branches])
    for (let i = 1; i < path.length; i++) edges.push([path[i - 1]!, path[i]!]);
  const end = g.arch.at(-1)!,
    z = DESC_AORTA_Z + thorax.columnShiftCm;
  const y = diaphragmY(thorax, DESC_AORTA_X, z);
  const radiusCm = DESC_AORTA_R * descAortaScale(thorax, pressure);
  const hiatus = { p: torsoToHeart(heart.frame, { x: DESC_AORTA_X, y, z }), radiusCm };
  edges.push([end, hiatus], [hiatus, {
    p: torsoToHeart(heart.frame, { x: DESC_AORTA_X, y: y - ABDOMINAL_LENGTH_CM, z }),
    radiusCm,
  }]);
  return edges;
}
function projection(e: Edge, p: Vec3): number {
  const a = e[0].p,
    b = e[1].p,
    dx = b.x - a.x,
    dy = b.y - a.y,
    dz = b.z - a.z;
  return Math.max(
    0,
    Math.min(
      1,
      ((p.x - a.x) * dx + (p.y - a.y) * dy + (p.z - a.z) * dz) / (dx * dx + dy * dy + dz * dz),
    ),
  );
}
function radiusAt(e: Edge, u: number): number {
  return e[0].radiusCm + (e[1].radiusCm - e[0].radiusCm) * u;
}
export function buildAorticNetwork(
  heart: HeartModel,
  thorax: ThoraxModel,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  continuation?: AorticContinuation,
): AorticNetwork {
  const p = ((phase % 1) + 1) % 1,
    h = 1 / tables.n;
  // One-sided at the beat boundary: never borrow geometry from the opposite end of an irregular beat.
  const lo = Math.max(0, p - h),
    hi = Math.min(1 - 1e-8, p + h),
    dtS = (hi - lo) * tables.rrS;
  const poseEdges = (pose: HeartPose) =>
    edgesAt(heart, thorax, (continuation?.(pose) ?? pose.aorta).geometry, pose.state.aorticPressure);
  const adjacentEdges = (phase: number) => {
    const state = cycleStateAt(tables, phase);
    if (continuation || heart.atrialVolumeReference || heart.calibratingChambers)
      return poseEdges(computeHeartPose(heart, state));
    // The arch uses the fixed root profile, annular translation, swing and
    // pressure. Its two derivative samples need no leaflet fit or tissue mesh.
    const arch = buildAorticArch(heart, {
      state, valves: hp.valves, zAnn: heart.physiology.mapseCm * state.longitudinal,
      swingX: heartSwingX(heart, state.phase),
    }, DESC_AORTA_R * descAortaScale(heart, state.aorticPressure), anchorsCached(heart));
    return edgesAt(heart, thorax, arch, state.aorticPressure);
  };
  const edges = poseEdges(hp), before = adjacentEdges(lo), after = adjacentEdges(hi);
  const storageMlps = Float64Array.from(
    edges,
    (_, i) => (vascularEdgeVolume(after[i]!) - vascularEdgeVolume(before[i]!)) / dtS,
  );
  const qAo = sampleTable(tables.aorticFlowMlps, p);
  const qAr = sampleTable(tables.arFlowMlps, p);
  const tm = tables.timings;
  const rr = tables.rrS;
  const dtSinceClose = (p * rr - tm.ejectionEndS + rr) % rr;
  const diaDur = rr + tm.ejectionStartS - tm.ejectionEndS;
  // Elastic Windkessel recoil of the pressurized aortic root & proximal ascending aorta sustains
  // continuous antegrade diastolic peripheral runoff into the arch, cerebral branches, and descending
  // thoracic aorta when the aortic valve is competent (superseded by retrograde runoff in AR).
  let qWindkessel = 0;
  if (qAo <= 1 && qAr <= 1 && tables.pulmonaryStrokeVolumeMl > 1) {
    if (diaDur > 0.08 && dtSinceClose < diaDur) {
      const uDia = dtSinceClose / diaDur;
      // Exponential Windkessel decay (tau = 0.55·diaDur, mean factor 0.4607) discharging ~32% of forward SV
      const qMeanDia = (0.32 * tables.pulmonaryStrokeVolumeMl) / diaDur;
      const env =
        smoothstep(0, 0.035, dtSinceClose) * (1 - smoothstep(diaDur - 0.025, diaDur, dtSinceClose));
      qWindkessel = (qMeanDia / 0.4607) * Math.exp(-uDia / 0.55) * env;
    }
  }
  const inflowMlps = qAo - qAr + qWindkessel;
  // The thoracic solver supplies a prescribed flux at the hiatus. Account for the
  // compliance of the added segment downstream only, preserving arch flow and EDV.
  const available = inflowMlps - storageMlps.subarray(0, AORTIC_ABDOMINAL_EDGE).reduce((a, b) => a + b, 0);
  // Poiseuille r⁴ weights in antegrade systole using proximal trunk caliber (just distal to ostial flare)
  // vs descending thoracic aorta. During severe AR, let the larger distal
  // reservoir supply a growing share of late runoff (about 81→88% in the
  // reference case). Redistribute the available flux without adding blood
  // or changing the valve's prescribed regurgitant volume and pressure decay.
  const trunkIdx = (b: number) => aorticBranchEdgeStart(b) + Math.min(1, AORTIC_BRANCH_SUBSEGS - 1);
  const weights = [trunkIdx(0), trunkIdx(1), trunkIdx(2), AORTIC_DESCENDING_EDGE].map(
    (i) => edges[i]![0].radiusCm ** 4,
  );
  if (available < 0) {
    const rf = tables.regurgitation.arVolumeMl / Math.max(1, tables.strokeVolumeMl);
    const lateReturn = qAr > 0 ? smoothstep(0.30, 0.50, rf) * smoothstep(0.35, 0.75, dtSinceClose / diaDur) : 0;
    const branchWeight = 0.35 - 0.15 * lateReturn;
    for (let i = 0; i < 3; i++) weights[i] = weights[i]! * branchWeight;
  }
  const sum = weights.reduce((a, b) => a + b, 0);
  const outletsMlps = new Float64Array(VISCERAL_OUTLET + 1);
  for (let i = 0; i < 3; i++) outletsMlps[i] = (available * weights[i]!) / sum;
  const startMlps = new Float64Array(edges.length);
  const junctions: { segment: number; u: number; branch: number }[] = [];
  for (let branch = 0; branch < 3; branch++) {
    const base = aorticBranchEdgeStart(branch);
    const point = edges[base]![0].p;
    let best = Infinity,
      segment = 0,
      u = 0;
    for (let i = 0; i < AORTIC_ARCH_SEGMENTS_END; i++) {
      const e = edges[i]!,
        v = projection(e, point),
        a = e[0].p,
        b = e[1].p;
      const d = Math.hypot(
        point.x - a.x - v * (b.x - a.x),
        point.y - a.y - v * (b.y - a.y),
        point.z - a.z - v * (b.z - a.z),
      );
      if (d < best) {
        best = d;
        segment = i;
        u = v;
      }
    }
    junctions.push({ segment, u, branch });
    let qb = outletsMlps[branch]!;
    for (let k = AORTIC_BRANCH_SUBSEGS - 1; k >= 0; k--) {
      qb += storageMlps[base + k]!;
      startMlps[base + k] = qb;
    }
  }
  let q = inflowMlps;
  for (let i = 0; i < AORTIC_ARCH_SEGMENTS_END; i++) {
    startMlps[i] = q;
    q -= storageMlps[i]!;
    for (const j of junctions) if (j.segment === i) q -= startMlps[aorticBranchEdgeStart(j.branch)]!;
  }
  startMlps[AORTIC_DESCENDING_EDGE] = q;
  const hiatusFlow = q - storageMlps[AORTIC_DESCENDING_EDGE]!;
  startMlps[AORTIC_ABDOMINAL_EDGE] = hiatusFlow;
  // Lump the celiac and mesenteric beds into one outlet. The one-third
  // share is a model assumption, with both distal reservoirs contributing
  // to retrograde flow during AR. Neither changes the prescribed valve flux.
  const runoff = hiatusFlow - storageMlps[AORTIC_ABDOMINAL_EDGE]!;
  outletsMlps[VISCERAL_OUTLET] = runoff / 3;
  outletsMlps[DISTAL_OUTLET] = runoff - outletsMlps[VISCERAL_OUTLET]!;
  return { edges, before, after, dtS, storageMlps, startMlps, outletsMlps, inflowMlps, junctions };
}
export function aorticSectionFlow(n: AorticNetwork, edge: number, u: number): number {
  let q =
    n.startMlps[edge]! -
    (vascularEdgeVolume(n.after[edge]!, u) - vascularEdgeVolume(n.before[edge]!, u)) / n.dtS;
  if (edge < AORTIC_ARCH_SEGMENTS_END)
    for (const j of n.junctions)
      if (j.segment === edge && u >= j.u) q -= n.startMlps[aorticBranchEdgeStart(j.branch)]!;
  // Distribute the side outflow smoothly over the first visceral ostia.
  if (edge === AORTIC_ABDOMINAL_EDGE)
    q -= smoothstep(1, 4, u * ABDOMINAL_LENGTH_CM) * n.outletsMlps[VISCERAL_OUTLET]!;
  return q;
}
/** Normalized pulsatile aortic (Womersley-like blunt) profile: disk average = ∫₀¹ 2r·(4/3)(1−r⁶) dr = 1,
 * no slip at the moving wall, realistic peak-to-mean ratio (~1.33) instead of steady parabolic Poiseuille (2.0).
 */
export function aorticVelocityProfile(relativeRadius: number, reversal = false): number {
  if (relativeRadius >= 1) return 0;
  const r2 = relativeRadius * relativeRadius;
  // Use a developed laminar return profile in the reversing aortic trunk. Both
  // profiles integrate to the same section flux and vanish at the moving wall.
  if (reversal) return 2 * (1 - r2);
  return (4 / 3) * (1 - r2 * r2 * r2);
}

/** Proximal descending aorta, 1 cm beyond the left subclavian ostium.
 * A suprasternal beam sees retrograde flow towards the probe (positive). */
export function descendingAortaReversalMps(n: AorticNetwork): number {
  const subclavian = n.junctions.find(j => j.branch === 2);
  if (!subclavian || n.inflowMlps >= 0) return 0;
  let distance = 1 + subclavian.u * length(n.edges[subclavian.segment]!);
  for (let i = subclavian.segment; i < AORTIC_ARCH_SEGMENTS_END; i++) {
    const e = n.edges[i]!;
    const span = length(e);
    if (distance <= span) {
      const u = distance / span;
      const area = Math.PI * radiusAt(e, u) ** 2;
      return Math.max(0, -aorticSectionFlow(n, i, u)) * aorticVelocityProfile(0, true) / (area * 100);
    }
    distance -= span;
  }
  return 0;
}
const cache = new WeakMap<
  HeartPose,
  { tables: BeatTables; thorax: ThoraxModel; phase: number; aorta: AorticExtension; network: AorticNetwork }
>();
const hit: TubeDistance = { distance: Infinity, nx: 0, ny: 0, nz: 1, segment: -1 };
export function sampleAorticNetwork(
  heart: HeartModel,
  thorax: ThoraxModel,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  x: number,
  y: number,
  z: number,
  out: FlowSample,
  continuation?: AorticContinuation,
): boolean {
  const point = { x, y, z },
    aorta = continuation?.(hp) ?? hp.aorta,
    g = aorta.geometry,
    start = g.arch[0]!.p,
    axis = aorta.joinAxis;
  let segment = -1;
  if (
    (x - start.x) * axis.x + (y - start.y) * axis.y + (z - start.z) * axis.z >= 0 &&
    vascularTubeDistance(aorta.tube, x, y, z, hit) &&
    hit.distance < 0
  )
    segment = hit.segment;
  else {
    const p = heartToTorso(heart.frame, point),
      az = DESC_AORTA_Z + thorax.columnShiftCm;
    const r = DESC_AORTA_R * descAortaScale(thorax, hp.state.aorticPressure);
    if (p.y <= g.descendingTopTorsoY && Math.hypot(p.x - DESC_AORTA_X, p.z - az) < r) {
      // Use one plane across the lumen, shared by both material edges.
      const depth = abdominalAortaDepthCm(thorax, p.y);
      if (depth <= 0) segment = AORTIC_DESCENDING_EDGE;
      else if (depth <= ABDOMINAL_LENGTH_CM) segment = AORTIC_ABDOMINAL_EDGE;
    }
  }
  if (segment < 0) return false;
  let saved = cache.get(hp);
  if (!saved || saved.tables !== tables || saved.thorax !== thorax || saved.phase !== phase || saved.aorta !== aorta) {
    saved = { tables, thorax, phase, aorta, network: buildAorticNetwork(heart, thorax, tables, hp, phase, continuation) };
    cache.set(hp, saved);
  }
  const n = saved.network,
    e = n.edges[segment]!,
    u = projection(e, point),
    a = e[0].p,
    b = e[1].p,
    L = length(e),
    r = radiusAt(e, u);
  const dx = b.x - a.x,
    dy = b.y - a.y,
    dz = b.z - a.z;
  const radial = Math.hypot(x - a.x - u * dx, y - a.y - u * dy, z - a.z - u * dz);
  const q = aorticSectionFlow(n, segment, u);
  const reversal = q < 0 && n.inflowMlps < 0 &&
    (segment < AORTIC_ARCH_SEGMENTS_END || segment >= AORTIC_DESCENDING_EDGE);
  const velocity = (q / (Math.PI * r * r * 100)) * aorticVelocityProfile(radial / r, reversal);
  // Flux is relative to a moving material section. Doppler receives absolute velocity:
  // centre motion, radial expansion, and minimal rotation of the section (no imposed twist).
  const before = n.before[segment]!,
    after = n.after[segment]!;
  const lb = length(before),
    la = length(after);
  const td = {
    x: ((after[1].p.x - after[0].p.x) / la - (before[1].p.x - before[0].p.x) / lb) / n.dtS,
    y: ((after[1].p.y - after[0].p.y) / la - (before[1].p.y - before[0].p.y) / lb) / n.dtS,
    z: ((after[1].p.z - after[0].p.z) / la - (before[1].p.z - before[0].p.z) / lb) / n.dtS,
  };
  const omega = {
    x: (dy * td.z - dz * td.y) / L,
    y: (dz * td.x - dx * td.z) / L,
    z: (dx * td.y - dy * td.x) / L,
  };
  const rv = { x: x - a.x - u * dx, y: y - a.y - u * dy, z: z - a.z - u * dz };
  const expansion = (radiusAt(after, u) - radiusAt(before, u)) / (n.dtS * r);
  const centreVelocity = (key: keyof Vec3) =>
    (after[0].p[key] +
      u * (after[1].p[key] - after[0].p[key]) -
      (before[0].p[key] + u * (before[1].p[key] - before[0].p[key]))) /
    n.dtS;
  out.vx =
    (velocity * dx) / L +
    (centreVelocity('x') + expansion * rv.x + omega.y * rv.z - omega.z * rv.y) / 100;
  out.vy =
    (velocity * dy) / L +
    (centreVelocity('y') + expansion * rv.y + omega.z * rv.x - omega.x * rv.z) / 100;
  out.vz =
    (velocity * dz) / L +
    (centreVelocity('z') + expansion * rv.z + omega.x * rv.y - omega.y * rv.x) / 100;
  // Unresolved shear increases with radius for the parabolic reverse
  // profile. Branch mouths broaden the packet locally without changing
  // the section flux, the absolute velocity or its Doppler sign.
  out.dispersion = 0;
  if (reversal) {
    const wall = Math.min(1, radial / r);
    let ostium = 0;
    for (const junction of n.junctions) {
      const mouth = n.edges[aorticBranchEdgeStart(junction.branch)]![0]!;
      const d2 = (x - mouth.p.x) ** 2 + (y - mouth.p.y) ** 2 + (z - mouth.p.z) ** 2;
      ostium = Math.max(ostium, 1 / (1 + d2 / (mouth.radiusCm ** 2)));
    }
    out.dispersion = 0.035 + 0.065 * wall + 0.06 * ostium;
  }
  out.present = 1;
  return true;
}
