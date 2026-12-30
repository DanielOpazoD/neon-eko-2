import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import type { ProbeControl } from '@/simulator/probe/pose';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';

type Study = Pick<FrameAcquisition, 'caseId' | 'sessionEpoch' | 'anatomy'>;

/** Historical acquisitions may omit identifiers. Reject conflicting known studies or anatomical models. */
export function sameAcquisitionStudy(a?: Study, b?: Study): boolean {
  return (
    !(a?.caseId && b?.caseId && a.caseId !== b.caseId) &&
    !(a?.anatomy && b?.anatomy && a.anatomy !== b.anatomy) &&
    !(a?.sessionEpoch !== undefined && b?.sessionEpoch !== undefined && a.sessionEpoch !== b.sessionEpoch)
  );
}

/** Probe stability tolerance used to select frames within a single 2D cine. */
export function sameCineProbePosition(a: ProbeControl, b: ProbeControl, stationary = false): boolean {
  const d = probeAngleDifferences(a, b);
  // A legacy rotation dial can cross +180°/−180° while the probe moves only a few degrees.
  const rotation = d.twist % 360;
  const twist = Math.min(rotation, 360 - rotation);
  if (stationary) return Math.hypot(a.u - b.u, a.v - b.v) <= 0.025 &&
    Math.hypot(twist, d.fan, d.rock) <= 0.25 && Math.abs(a.pressure - b.pressure) <= 0.02;
  return Math.abs(a.u - b.u) <= 0.15 && Math.abs(a.v - b.v) <= 0.15 &&
    twist <= 3 + 1e-9 && d.fan <= 2 + 1e-9 && d.rock <= 2 + 1e-9;
}

/** Select frames acquired in the same 2D or color sector and physical probe window. */
type AcquisitionPose = Pick<FrameAcquisition, 'modality' | 'probe' | 'settings' | 'windowDifficulty'>;
export function sameAcquisitionPose(a: AcquisitionPose, b: AcquisitionPose): boolean {
  if (a.modality !== '2d' && a.modality !== 'color') return false;
  if (a.modality !== b.modality || (a.windowDifficulty ?? 'case') !== (b.windowDifficulty ?? 'case')) return false;
  if (Math.abs(a.settings.depthCm - b.settings.depthCm) > 0.25) return false;
  if (Math.abs(a.settings.sectorDeg - b.settings.sectorDeg) > 1) return false;
  return sameCineProbePosition(a.probe, b.probe);
}

/** Restrict phase selection to the uninterrupted acquisition containing the displayed frame.
 * Returning to a previous depth or pose must not borrow a better-matching phase from the earlier visit. */
export function chamberCineRun(cine: CineBuffer, reference: CineFrame, stationary = false): (f: CineFrame) => boolean {
  const anchor = cine.findFrameOffset(reference.frameId);
  if (!anchor) return () => false;
  const matches = (f: CineFrame) =>
    f.acquisition.modelVersion === reference.acquisition.modelVersion &&
    f.acquisition.sessionEpoch === reference.acquisition.sessionEpoch &&
    f.formation.anatomy === reference.formation.anatomy &&
    f.acquisition.settings.zoom === reference.acquisition.settings.zoom &&
    sameAcquisitionPose(f.acquisition, reference.acquisition) &&
    (!stationary || sameCineProbePosition(f.acquisition.probe, reference.acquisition.probe, true));
  let first = anchor.offset;
  let last = anchor.offset;
  while (first > 1 - cine.length && matches(cine.select(first - 1)!)) first--;
  while (last < 0 && matches(cine.select(last + 1)!)) last++;
  const firstId = cine.select(first)!.frameId, lastId = cine.select(last)!.frameId;
  return f => f.frameId >= firstId && f.frameId <= lastId;
}
