import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { sameAcquisitionPose } from './acquisitionPose';

export interface WallMotionBeat {
  caseId: string;
  sessionEpoch: number;
  beatIndex: number;
  ed: { frameId: number; timeS: number; phase: number };
  es: { frameId: number; timeS: number; phase: number };
}

/** Same tolerance as the 2D chamber contours. TD must precede TS within one beat, including in AF. */
const PHASE_TOLERANCE = 0.09;

function beatPair(ed: CineFrame | undefined, es: CineFrame | undefined): WallMotionBeat | null {
  if (!ed || !es || ed.beatIndex !== es.beatIndex || ed.timeS >= es.timeS || ed.frameId >= es.frameId) return null;
  const { caseId, sessionEpoch } = ed.acquisition;
  if (caseId === undefined || sessionEpoch === undefined) return null;
  const point = (f: CineFrame) => ({ frameId: f.frameId, timeS: f.timeS, phase: f.phase });
  return { caseId, sessionEpoch, beatIndex: ed.beatIndex, ed: point(ed), es: point(es) };
}

export function wallMotionBeat(
  cine: CineBuffer, ref: CineFrame | undefined, frozen: boolean,
): WallMotionBeat | null {
  if (!ref || ref.acquisition.modality !== '2d') return null;
  const { caseId, sessionEpoch } = ref.acquisition;
  const anchor = cine.findFrameOffset(ref.frameId);
  if (caseId === undefined || sessionEpoch === undefined || !anchor) return null;
  const sameCut = (f: CineFrame) =>
    f.acquisition.caseId === caseId && f.acquisition.sessionEpoch === sessionEpoch &&
    f.acquisition.modelVersion === ref.acquisition.modelVersion &&
    f.formation.anatomy === ref.formation.anatomy &&
    Math.abs(f.acquisition.probe.pressure - ref.acquisition.probe.pressure) <= 0.05 &&
    sameAcquisitionPose(f.acquisition, ref.acquisition);

  // In frozen review, include both phases of the displayed beat even if the cursor is on TD.
  let start = anchor.offset;
  while (frozen && start < 0) {
    const next = cine.select(start + 1)!;
    if (next.beatIndex !== ref.beatIndex || !sameCut(next)) break;
    start++;
  }
  let es: CineFrame | undefined;
  let ed: CineFrame | undefined;
  let currentBeat = cine.select(start)!.beatIndex;
  for (let offset = start; offset > -cine.length; offset--) {
    const f = cine.select(offset)!;
    if (!sameCut(f)) break;
    if (f.beatIndex !== currentBeat) {
      const result = beatPair(ed, es);
      if (result || frozen) return result;
      currentBeat = f.beatIndex;
      ed = es = undefined;
    }
    if (f.phase <= PHASE_TOLERANCE && (!ed || f.phase < ed.phase)) ed = f;
    const target = f.acquisition.phaseMarks.endSystole;
    const distance = Math.abs(f.phase - target);
    if (distance <= PHASE_TOLERANCE && (!es || distance < Math.abs(es.phase - target))) es = f;
  }
  return beatPair(ed, es);
}
