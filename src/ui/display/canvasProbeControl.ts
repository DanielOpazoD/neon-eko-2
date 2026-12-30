import { examClosed } from '@/app/modePolicy';
import type { SimStore } from '@/app/store';
import type { ProbeControl } from '@/simulator/probe/pose';
import { WHEEL_BURST_MS, wheelDeltaPx, wheelStepFraction } from './wheelMath';

export const SEGMENT_CLICK_MAX_PX = 4;
export const PROBE_PILL_MS = 450;

export interface ProbePill {
  text: string;
  expires: number;
}

type Context = Pick<SimStore, 'mode' | 'examFinished' | 'frozen' | 'activeTool' | 'modality'> & {
  ui: Pick<SimStore['ui'], 'reviewMode'>;
};
type Point = Pick<MouseEvent, 'clientX' | 'clientY'>;
type Modifiers = Pick<MouseEvent, 'shiftKey' | 'altKey'>;
type Wheel = Modifiers & Pick<WheelEvent, 'ctrlKey' | 'metaKey' | 'deltaMode' | 'deltaX' | 'deltaY' | 'timeStamp'>;

export type ProbeAction =
  | { kind: 'angle'; delta: { tiltDeg: number; rockDeg: number } }
  | { kind: 'slide'; delta: { u: number; v: number } }
  | { kind: 'rotate'; delta: { rotationDeg: number } }
  | { kind: 'pressure'; delta: { pressure: number } }
  | { kind: 'depth' | 'cine'; step: number };

export interface ProbeDrag {
  button: 0 | 2;
  start: Point;
  last: Point;
  travel: number;
  /** Null once committed. Zero defers a press on the segment layer that missed the LV. */
  segment: number | null;
}

function canMove(st: Context) {
  return !st.frozen && !examClosed(st) && st.activeTool === 'none' && !st.ui.reviewMode;
}

export function probeContextChanged(next: SimStore, prev: SimStore): boolean {
  return next.frozen !== prev.frozen || next.modality !== prev.modality ||
    next.caseId !== prev.caseId || next.sessionEpoch !== prev.sessionEpoch ||
    next.mode !== prev.mode || next.examFinished !== prev.examFinished ||
    next.activeTool !== prev.activeTool || next.ui.reviewMode !== prev.ui.reviewMode ||
    next.ui.imageSegments !== prev.ui.imageSegments || next.ui.segmentModel !== prev.ui.segmentModel;
}

export function startProbeDrag(
  st: Context, e: Point & { button: number }, inSector: boolean, segment: number | null = null,
): ProbeDrag | null {
  const { button, clientX, clientY } = e;
  if (!inSector || !canMove(st)) return null;
  if (button !== 2 && (button !== 0 || st.modality !== '2d')) return null;
  const start = { clientX, clientY };
  return { button, start, last: start, travel: 0, segment: button === 0 ? segment : null };
}

/** Accumulate CSS path length, including a return to the press. On commitment replay the initial displacement once. */
export function moveProbeDrag(drag: ProbeDrag, e: Point & Modifiers): { drag: ProbeDrag; action: ProbeAction | null } {
  const { clientX, clientY } = e;
  const last = { clientX, clientY };
  if (drag.segment !== null) {
    const travel = drag.travel + Math.hypot(clientX - drag.last.clientX, clientY - drag.last.clientY);
    if (travel < SEGMENT_CLICK_MAX_PX) return { drag: { ...drag, last, travel }, action: null };
  }
  const from = drag.segment === null ? drag.last : drag.start;
  const dx = clientX - from.clientX;
  const dy = clientY - from.clientY;
  // Match the keyboard: up increases tilt and v, right increases rock and u.
  let action: ProbeAction | null = null;
  if (e.altKey) {
    if (dx) action = { kind: 'rotate', delta: { rotationDeg: dx * 0.35 } };
  } else if (dx || dy) {
    action = e.shiftKey
      ? { kind: 'slide', delta: { u: dx * 0.015, v: -dy * 0.015 } }
      : { kind: 'angle', delta: { tiltDeg: -dy * 0.22, rockDeg: dx * 0.22 } };
  }
  return { drag: { ...drag, last, segment: null }, action };
}

export interface WheelBurst {
  kind: 'rotate' | 'coarse' | 'pressure' | 'depth' | 'cine';
  time: number;
  remainder: number;
}

/** A consumed fractional depth/cine tick still blocks page zoom. Never carry it across controls or idle gaps. */
export function probeWheel(
  st: Context, e: Wheel, pendingPoints: number, previous: WheelBurst | null,
): { burst: WheelBurst; action: ProbeAction | null } | null {
  if (st.frozen ? st.ui.reviewMode || pendingPoints !== 0 : !canMove(st)) return null;
  const px = wheelDeltaPx(e);
  if (!px) return null;
  const kind = st.frozen ? 'cine' : e.ctrlKey || e.metaKey ? 'depth' :
    e.altKey ? 'pressure' : e.shiftKey ? 'coarse' : 'rotate';
  const dt = previous?.kind === kind ? e.timeStamp - previous.time : Infinity;
  const fraction = wheelStepFraction(px, dt);
  const burst: WheelBurst = { kind, time: e.timeStamp, remainder: 0 };
  if (kind === 'depth' || kind === 'cine') {
    const total = fraction + (previous && dt < WHEEL_BURST_MS ? previous.remainder : 0);
    const step = Math.trunc(total + Math.sign(total) * 1e-9);
    burst.remainder = total - step;
    return { burst, action: step ? { kind, step } : null };
  }
  if (kind === 'pressure') return { burst, action: { kind, delta: { pressure: fraction * 0.05 } } };
  return { burst, action: { kind: 'rotate', delta: { rotationDeg: fraction * (kind === 'coarse' ? 10 : 3) } } };
}

function signed(value: number, digits = 0) {
  const n = Math.abs(value).toFixed(digits);
  return (Number(n) === 0 ? '' : value < 0 ? '−' : '+') + n.replace('.', ',');
}

/** Only the actual dials after store constraints. No recognition or anatomy data enters the pill. */
export function probeTelemetry(kind: ProbeAction['kind'], probe: ProbeControl, depthCm: number): string {
  switch (kind) {
    case 'angle': return `Tilt ${signed(probe.tiltDeg)}° · Rock ${signed(probe.rockDeg)}°`;
    case 'slide': return `Deslizar ${signed(probe.u, 1)} · ${signed(probe.v, 1)} cm`;
    case 'rotate': return `Rot ${Math.round(probe.rotationDeg)}°`;
    case 'pressure': return `Presión ${Math.round(probe.pressure * 100)}%`;
    case 'depth': return `Prof. ${depthCm} cm`;
    case 'cine': return '';
  }
}
