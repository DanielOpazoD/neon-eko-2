import {
  advanceStrainKnots,
  finalizeBeatStrainFromTrajectories,
  measureSegmentLengths,
  type BeatStrainResult,
  type KnotPt,
  type StrainApicalView,
} from './echoStrainFlow';

export type StrainWorkerRequest =
  | {
      type: 'start';
      generation: number;
      ctxKey: string;
      frameId: number;
      view: StrainApicalView;
      ejectionEnd: number;
      phase: number;
      aspectX: number;
      knots0: KnotPt[];
      frame96: Float32Array;
    }
  | {
      type: 'step';
      generation: number;
      ctxKey: string;
      frameId: number;
      phase: number;
      frame96: Float32Array;
    }
  | {
      type: 'finish';
      generation: number;
      ctxKey: string;
      frameId: number;
      phase: number;
      frame96: Float32Array;
    }
  | {
      type: 'reset';
      generation: number;
    };

export type StrainWorkerResponse =
  | {
      type: 'started';
      generation: number;
      ctxKey: string;
      frameId: number;
      recycledBuf: Float32Array | null;
    }
  | {
      type: 'stepped';
      generation: number;
      ctxKey: string;
      frameId: number;
      knots: KnotPt[];
      segPct: [number, number, number, number, number, number];
      sampleCount: number;
      recycledBuf: Float32Array;
    }
  | {
      type: 'finished';
      generation: number;
      ctxKey: string;
      frameId: number;
      result: BeatStrainResult | null;
      recycledBuf: Float32Array;
    };

interface ActiveWorkerBeat {
  generation: number;
  ctxKey: string;
  view: StrainApicalView;
  ejectionEnd: number;
  aspectX: number;
  prev96: Float32Array;
  rawKnots: KnotPt[][];
  len0: [number, number, number, number, number, number];
  phases: number[];
}

let active: ActiveWorkerBeat | null = null;

function computeLiveSegPct(
  knots: readonly KnotPt[],
  len0: readonly [number, number, number, number, number, number],
  aspectX: number,
): [number, number, number, number, number, number] {
  const curLens = measureSegmentLengths(knots, aspectX);
  const out: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  for (let s = 0; s < 6; s++) {
    const l0 = len0[s]!;
    out[s] = l0 > 1e-3 ? Math.max(-45, Math.min(20, ((curLens[s]! - l0) / l0) * 100)) : 0;
  }
  return out;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<StrainWorkerRequest>) => void) | null;
  postMessage: (msg: StrainWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = (ev: MessageEvent<StrainWorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === 'reset') {
    active = null;
    return;
  }

  if (msg.type === 'start') {
    const recycled = active ? active.prev96 : null;
    const len0 = measureSegmentLengths(msg.knots0, msg.aspectX);
    active = {
      generation: msg.generation,
      ctxKey: msg.ctxKey,
      view: msg.view,
      ejectionEnd: msg.ejectionEnd,
      aspectX: msg.aspectX,
      prev96: msg.frame96,
      rawKnots: [msg.knots0],
      len0,
      phases: [msg.phase],
    };
    const transfer: Transferable[] = recycled ? [recycled.buffer] : [];
    workerScope.postMessage(
      {
        type: 'started',
        generation: msg.generation,
        ctxKey: msg.ctxKey,
        frameId: msg.frameId,
        recycledBuf: recycled,
      },
      transfer,
    );
    return;
  }

  if (!active || active.generation !== msg.generation || active.ctxKey !== msg.ctxKey) {
    // Stale request: return buffer immediately for main-thread recycling without running CNN
    workerScope.postMessage(
      {
        type: 'finished',
        generation: msg.generation,
        ctxKey: msg.ctxKey,
        frameId: msg.frameId,
        result: null,
        recycledBuf: msg.frame96,
      },
      [msg.frame96.buffer],
    );
    return;
  }

  const prev96 = active.prev96;
  const curKnots = active.rawKnots[active.rawKnots.length - 1]!;
  // Never transfer net.flow (reused internally); advanceStrainKnots returns a fresh 37-knot array.
  const nextKnots = advanceStrainKnots(curKnots, prev96, msg.frame96);

  if (msg.type === 'step') {
    active.rawKnots.push(nextKnots);
    active.phases.push(msg.phase);
    active.prev96 = msg.frame96;
    const segPct = computeLiveSegPct(nextKnots, active.len0, active.aspectX);
    workerScope.postMessage(
      {
        type: 'stepped',
        generation: msg.generation,
        ctxKey: msg.ctxKey,
        frameId: msg.frameId,
        knots: nextKnots,
        segPct,
        sampleCount: active.rawKnots.length,
        recycledBuf: prev96,
      },
      [prev96.buffer],
    );
    return;
  }

  // msg.type === 'finish'
  active.rawKnots.push(nextKnots);
  active.phases.push(msg.phase);
  const result = finalizeBeatStrainFromTrajectories(
    active.rawKnots,
    active.phases,
    active.view,
    true,
    active.aspectX,
    active.ejectionEnd,
  );
  // Keep msg.frame96 inside worker? No, beat is done: recycle prev96 now and clear active.
  active = null;
  workerScope.postMessage(
    {
      type: 'finished',
      generation: msg.generation,
      ctxKey: msg.ctxKey,
      frameId: msg.frameId,
      result,
      recycledBuf: prev96,
    },
    [prev96.buffer],
  );
};
