import { distance, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { ROOT_EXCURSION, type HeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import type { FlowFieldParams } from './flow-primitives/flowField';

import { lvotNarrowing } from '@/simulator/cardiac-cycle/outflow';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { LVOT_OBSTRUCTION_T, samAreaLossAt } from './flow-primitives/jetProfiles';

export const LVOT_GATE_LENGTH_CM = 0.3;

/** Geometry of the displayed hinge. The caller supplies a point in the heart frame and
 * independently checks its ventricular blood label to distinguish the subannular
 * station from the rest of the chamber and from surrounding tissue. */
export function lvotSectionAt(flow: FlowFieldParams, pose: HeartPose, p: Vec3) {
  if (flow.anatomy?.lvotSection) return flow.anatomy.lvotSection(pose)?.(p.x, p.y, p.z) ?? null;
  const d = flow.avAxis;
  const x = p.x - pose.swingX - flow.avCenter.x,
    y = p.y - flow.avCenter.y,
    z = p.z - flow.avCenter.z - pose.zAnn * ROOT_EXCURSION;
  const axialCm = x * d.x + y * d.y + z * d.z;
  return {
    axialCm,
    radialCm: Math.hypot(x - axialCm * d.x, y - axialCm * d.y, z - axialCm * d.z),
    radiusCm: Math.sqrt(flow.lvotAreaCm2 / Math.PI),
  };
}

/** Longitudinal station in the flow field, which can run obliquely through the imaged annulus. */
function outflowStation(flow: FlowFieldParams, pose: HeartPose, point: Vec3): number {
  return (
    (point.x - pose.swingX - flow.avCenter.x) * flow.avAxis.x +
    (point.y - flow.avCenter.y) * flow.avAxis.y +
    (point.z - pose.zAnn * ROOT_EXCURSION - flow.avCenter.z) * flow.avAxis.z
  );
}

/** A 10% local area loss implies an 11% speed increase from continuity. Use the far edge
 * of the gate so a sample straddling the neck is not counted as pre-obstruction stroke volume. */
export function gateInSamAcceleration(
  flow: FlowFieldParams,
  tables: BeatTables,
  pose: HeartPose,
  phase: number,
  point: Vec3,
  gateLengthCm: number,
): boolean {
  const o = flow.lvotObstruction;
  if (!o?.dynamic) return false;
  const { ejectionStartS, ejectionEndS } = tables.timings;
  const u = (phase * tables.rrS - ejectionStartS) / (ejectionEndS - ejectionStartS);
  if (u < 0 || u > 1) return false;
  const distal = outflowStation(flow, pose, point) + gateLengthCm / 2;
  return samAreaLossAt(lvotNarrowing(o.fMax, true, u), Math.min(distal, LVOT_OBSTRUCTION_T)) > 0.1;
}

/** Intersection margin of the PW footprint with the emerging MR jet near coaptation.
 * The first centimetre contains the collimated neck and its initial free shear layer. */
export function mitralJetOverlapCm(
  point: Vec3,
  footprintCm: number,
  jet: { centre: Vec3; radius: number },
  direction: Vec3,
): number {
  const delta = sub(point, jet.centre);
  const along = Math.max(0, Math.min(1, dot(delta, direction)));
  const toAxis = distance(delta, scale(direction, along));
  const jetRadius = jet.radius + 0.28 * Math.max(0, along - 0.35);
  return Math.max(0, footprintCm + jetRadius - toAxis);
}

export function ventricularBlood(label: number | undefined) {
  return label === Structure.LvCavity || label === Structure.Lvot;
}

/** Allow the upstream end of the visible subaortic tract when measuring before a dynamic obstruction. */
export function insideLvot(section: ReturnType<typeof lvotSectionAt>, dynamic = false) {
  return (
    section !== null &&
    section.axialCm < 0 &&
    section.axialCm >= (dynamic ? -2.2 : -1.6) &&
    section.radialCm <= section.radiusCm
  );
}
