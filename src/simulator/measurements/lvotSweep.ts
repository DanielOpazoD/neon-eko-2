import { acquisitionSettingsKey, patientKey } from '@/simulator/core/acquisitionKeys';
import type { CineBuffer, CineFrame } from '@/simulator/core/cineBuffer';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import { qConjugate, qMul } from '@/core/quat';
import { shaftAtSkin, stepProbe, type ProbeControl } from '@/simulator/probe/pose';
import { sameCineProbePosition } from './acquisitionPose';

/** Bounds of actual inner-edge readings in different beats of one stationary cut. */
export interface LvotCut {
  acquisitionKey: string;
  minCm: number;
  maxCm: number;
  lowerRepeatCm: number;
  upperRepeatCm: number;
  measuredCm: number;
  cellCm: number;
  minRrS: number;
  maxRrS: number;
  beats: number;
  probe: ProbeControl;
}

function comparisonKey(f: CineFrame): string {
  const a = f.acquisition;
  return JSON.stringify([a.caseId, a.sessionEpoch, a.modelVersion, a.modality, a.anatomy,
    f.formation.anatomy, f.formation.imagen, f.spec.lines, f.spec.samples,
    patientKey(a.patient), acquisitionSettingsKey(a.settings)]);
}

export interface LvotSweep {
  status: 'single' | 'partial' | 'compared' | 'eccentric';
  cut: LvotCut;
  lowerTilt?: boolean;
  higherTilt?: boolean;
  /** Available only when two beats support a measurably wider neighbouring cut. */
  wider?: LvotCut;
}

/**
 * The handle tilt (degrees) from `a` to `b` when they are cuts of one fan, else null: read on the dials, or on the shaft
 * where a dial limit read the dials again between the two (`stepProbe`).
 */
function fanTilt(a: ProbeControl, b: ProbeControl): number | null {
  if (Math.hypot(a.u - b.u, a.v - b.v) > 0.10 || Math.abs(a.pressure - b.pressure) > 0.025) return null;
  const turn = qMul(qConjugate(shaftAtSkin(a)), shaftAtSkin(b));
  const shaftTilt = (2 * Math.atan2(Math.sign(turn.w || 1) * turn.x, Math.abs(turn.w)) * 180) / Math.PI;
  for (const tilt of [b.tiltDeg - a.tiltDeg, shaftTilt]) {
    if (Math.abs(tilt) > 9) continue;
    // Electronic in-plane steering means a pure handle tilt can include apparent twist in sector coordinates.
    const residual = probeAngleDifferences(stepProbe(a, { tiltDeg: tilt }), b);
    const twist = residual.twist % 360;
    if (Math.hypot(Math.min(twist, 360 - twist), residual.rock, residual.fan) <= 0.8) return tilt;
  }
  return null;
}

export function comparableLvotCuts(a: LvotCut, b: LvotCut): boolean {
  return a.acquisitionKey === b.acquisitionKey && a.beats >= 2 && b.beats >= 2 && Math.abs(fanTilt(a.probe, b.probe) ?? 0) >= 2 &&
    Math.min(a.minRrS, b.minRrS) >= 0.88 * Math.max(a.maxRrS, b.maxRrS);
}

/** Two beats on either side of the difference, a resolvable separation, and a short caliper on this actual frame. */
export function widerLvotCut(peer: LvotCut, current: LvotCut): boolean {
  return comparableLvotCuts(peer, current) &&
    peer.lowerRepeatCm - Math.max(current.upperRepeatCm, current.measuredCm) >
      Math.max(0.16, 1.5 * Math.max(peer.cellCm, current.cellCm), 0.10 * peer.lowerRepeatCm);
}

/** Keep a comparison even if the older images leave the short cine during an automatic survey. */
export function compareLvotCuts(sweep: LvotSweep, peers: LvotCut[]): LvotSweep {
  let {lowerTilt, higherTilt, wider} = sweep;
  for (const peer of peers) {
    if (!comparableLvotCuts(peer, sweep.cut)) continue;
    if (fanTilt(peer.probe, sweep.cut.probe)! > 0) lowerTilt = true;
    else higherTilt = true;
    if (widerLvotCut(peer, sweep.cut) && (!wider || peer.lowerRepeatCm > wider.lowerRepeatCm)) wider = peer;
  }
  const status = wider ? 'eccentric' : lowerTilt && higherTilt ? 'compared' : lowerTilt || higherTilt ? 'partial' : 'single';
  return {status, cut:sweep.cut, lowerTilt, higherTilt, wider};
}

function midDistance(f: CineFrame): number {
  const marks = f.acquisition.phaseMarks;
  if (!marks || marks.ejectionEnd <= marks.ejectionStart) return Infinity;
  return Math.abs((f.phase - marks.ejectionStart) / (marks.ejectionEnd - marks.ejectionStart) - 0.42);
}

type Read = (f: CineFrame) => { lengthCm: number; a: { x: number; y: number }; b: { x: number; y: number } } | null;

function sampleCut(frames: CineFrame[], read: Read, reference: CineFrame, measured?: ReturnType<Read>): LvotCut | undefined {
  const beats = new Map<number, CineFrame>();
  if (measured) beats.set(reference.beatIndex, reference);
  for (const f of frames) {
    const distance = midDistance(f);
    if (distance > 0.18 || Math.abs(f.rrS - reference.rrS) > 0.12 * reference.rrS) continue;
    if (measured && f.beatIndex === reference.beatIndex) continue;
    const best = beats.get(f.beatIndex);
    if ((!best && beats.size < 3) || (best && distance < midDistance(best))) beats.set(f.beatIndex, f);
  }
  if (!measured && beats.size < 2) return undefined;
  const values: number[] = [], intervals: number[] = [];
  let cellCm = 0, first: CineFrame | undefined;
  for (const f of beats.values()) {
    const seg = f === reference && measured ? measured : read(f);
    if (!seg) continue;
    first ??= f;
    const x = (seg.a.x + seg.b.x) / 2, y = (seg.a.y + seg.b.y) / 2, depth = Math.hypot(x, y);
    const dx = (seg.b.x - seg.a.x) / seg.lengthCm, dy = (seg.b.y - seg.a.y) / seg.lengthCm;
    const radial = (dx * x + dy * y) / depth, tangent = (dx * y - dy * x) / depth;
    const pitch = Math.hypot(radial * f.spec.depthCm / f.spec.samples, tangent * depth * f.spec.sectorRad / f.spec.lines);
    cellCm = Math.max(cellCm, pitch);
    values.push(seg.lengthCm);
    intervals.push(f.rrS);
  }
  if (!first) return undefined;
  values.sort((a, b) => a - b);
  return {
    acquisitionKey: comparisonKey(first), probe: first.acquisition.probe, beats: values.length, cellCm,
    minCm: values[0]!, maxCm: values[values.length - 1]!,
    lowerRepeatCm: values[Math.max(0, values.length - 2)]!, upperRepeatCm: values[Math.min(1, values.length - 1)]!,
    measuredCm: measured?.lengthCm ?? values[Math.floor(values.length / 2)]!,
    minRrS: Math.min(...intervals), maxRrS: Math.max(...intervals),
  };
}

/** Compare cuts the learner actually held in the same uninterrupted fan, up to the frame being reviewed. */
export function assessLvotSweep(cine: CineBuffer, displayed: CineFrame, mid: CineFrame, measured: NonNullable<ReturnType<Read>>, read: Read): LvotSweep {
  const ref = mid.acquisition;
  const groups: CineFrame[][] = [];
  const scope = comparisonKey(mid);
  const anchor = cine.findFrameOffset(displayed.frameId);
  for (let i = anchor?.offset ?? -cine.length; i > -cine.length; i--) {
    const f = cine.select(i)!;
    const a = f.acquisition;
    if (comparisonKey(f) !== scope || fanTilt(a.probe, ref.probe) === null) break;
    const group = groups.at(-1);
    if (group && sameCineProbePosition(group[0]!.acquisition.probe, a.probe, true)) group.push(f);
    else groups.push([f]);
  }
  const current = groups.find(g => g.some(f => f.frameId === mid.frameId));
  const comparablePhase = midDistance(mid) <= 0.18 && ref.patient.respiration !== 'free-breathing';
  const cut = sampleCut(comparablePhase ? current ?? [] : [], read, mid, measured)!;
  const result: LvotSweep = {status:'single', cut};
  if (!current || cut.beats < 2) return result;
  const peers: LvotCut[] = [];
  for (const group of groups) {
    const g = group[0]!.acquisition.probe;
    if (group === current || group.length < 3 || Math.abs(fanTilt(g, cut.probe) ?? cut.probe.tiltDeg - g.tiltDeg) < 2) continue;
    const peer = sampleCut(group, read, mid);
    if (peer) peers.push(peer);
  }
  return compareLvotCuts(result, peers);
}
