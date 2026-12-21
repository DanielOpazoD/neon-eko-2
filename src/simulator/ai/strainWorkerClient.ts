import {
  FLOW_INPUT_SIZE,
  advanceStrainKnots,
  finalizeBeatStrainFromTrajectories,
  measureSegmentLengths,
  type BeatStrainResult,
  type KnotPt,
  type StrainApicalView,
} from './echoStrainFlow';
import type { StrainWorkerRequest, StrainWorkerResponse } from './echoStrain.worker';

const S2 = FLOW_INPUT_SIZE * FLOW_INPUT_SIZE; // 9,216 floats = 36 KiB

export interface StrainWorkerCallbacks {
  onStepped: (ev: {
    ctxKey: string;
    frameId: number;
    knots: KnotPt[];
    segPct: [number, number, number, number, number, number];
    sampleCount: number;
  }) => void;
  onFinished: (ev: { ctxKey: string; frameId: number; result: BeatStrainResult | null }) => void;
}

interface PendingJob {
  type: 'step' | 'finish';
  generation: number;
  ctxKey: string;
  frameId: number;
  phase: number;
  frame96: Float32Array;
}

interface SyncBeatState {
  ctxKey: string;
  view: StrainApicalView;
  aspectX: number;
  prev96: Float32Array;
  rawKnots: KnotPt[][];
  len0: [number, number, number, number, number, number];
  phases: number[];
}

/**
 * Off-main-thread EchoFlowNet client (`start -> step -> finish -> reset`) with:
 *  - Lazily spawned dedicated WebWorker in browsers, exact synchronous fallback in Node/tests
 *  - Strict `generation` + `ctxKey` + `frameId` guards so stale late replies never paint
 *  - At most 1 in-flight request + 1 pending recyclable 36 KiB frame buffer
 *  - Explicit `dispose()` calling `worker.terminate()` cleanly on component unmount
 */
export class StrainWorkerClient {
  private worker: Worker | null = null;
  private workerBroken = false;
  private useWorker: boolean;
  private workerFactory: (() => Worker) | null;
  private generation = 0;
  private activeCtxKey = '';
  private inFlightCount = 0;
  private pending: PendingJob | null = null;
  private pool: Float32Array[] = [];
  private callbacks: StrainWorkerCallbacks | null = null;
  private syncBeat: SyncBeatState | null = null;

  constructor(opts?: { preferWorker?: boolean; workerFactory?: () => Worker }) {
    this.workerFactory = opts?.workerFactory ?? null;
    this.useWorker = (opts?.preferWorker ?? true) && (Boolean(this.workerFactory) || typeof Worker !== 'undefined');
  }

  setCallbacks(cb: StrainWorkerCallbacks | null): void {
    this.callbacks = cb;
  }

  isUsingWorker(): boolean {
    return this.useWorker && !this.workerBroken;
  }

  isBusy(): boolean {
    return this.inFlightCount > 0;
  }

  private allocBuf(): Float32Array {
    const b = this.pool.pop();
    if (b && b.length === S2 && b.buffer.byteLength === S2 * 4) return b;
    return new Float32Array(S2);
  }

  private recycleBuf(buf: Float32Array | null | undefined): void {
    if (!buf || buf.length !== S2 || buf.buffer.byteLength !== S2 * 4) return;
    if (this.pool.length < 3) this.pool.push(buf);
  }

  private ensureWorker(): Worker | null {
    if (!this.useWorker || this.workerBroken) return null;
    if (this.worker) return this.worker;
    try {
      const w = this.workerFactory
        ? this.workerFactory()
        : new Worker(new URL('./echoStrain.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev: MessageEvent<StrainWorkerResponse>) => this.handleMessage(ev.data);
      w.onerror = () => {
        const failedCtx = this.activeCtxKey;
        const hadWork = this.inFlightCount > 0 || this.pending !== null;
        this.workerBroken = true;
        this.disposeWorkerOnly();
        // Resolve any active recording/finish cleanly so overlay never stalls in `finishing: true`
        if (hadWork && failedCtx) {
          this.callbacks?.onFinished({ ctxKey: failedCtx, frameId: -1, result: null });
        }
      };
      this.worker = w;
      return w;
    } catch {
      this.workerBroken = true;
      return null;
    }
  }

  private disposeWorkerOnly(): void {
    if (this.worker) {
      this.worker.onmessage = null;
      this.worker.onerror = null;
      this.worker.terminate();
      this.worker = null;
    }
    this.inFlightCount = 0;
    if (this.pending) {
      this.recycleBuf(this.pending.frame96);
      this.pending = null;
    }
  }

  private handleMessage(msg: StrainWorkerResponse): void {
    this.recycleBuf(msg.recycledBuf);
    this.inFlightCount = Math.max(0, this.inFlightCount - 1);

    const valid = msg.generation === this.generation && msg.ctxKey === this.activeCtxKey;
    if (valid && this.callbacks) {
      if (msg.type === 'stepped') {
        this.callbacks.onStepped({
          ctxKey: msg.ctxKey,
          frameId: msg.frameId,
          knots: msg.knots,
          segPct: msg.segPct,
          sampleCount: msg.sampleCount,
        });
      } else if (msg.type === 'finished') {
        this.callbacks.onFinished({
          ctxKey: msg.ctxKey,
          frameId: msg.frameId,
          result: msg.result,
        });
      }
    }

    // Strictly enforce max 1 in-flight worker job: only drain pending once ALL prior FIFO replies arrived
    if (this.inFlightCount > 0) return;
    const next = this.pending;
    this.pending = null;
    if (next) {
      if (next.generation === this.generation && next.ctxKey === this.activeCtxKey) {
        this.dispatchToWorker(next);
      } else {
        this.recycleBuf(next.frame96);
      }
    }
  }

  private dispatchToWorker(job: PendingJob): void {
    const w = this.ensureWorker();
    if (!w) {
      this.recycleBuf(job.frame96);
      return;
    }
    this.inFlightCount++;
    const req: StrainWorkerRequest =
      job.type === 'finish'
        ? {
            type: 'finish',
            generation: job.generation,
            ctxKey: job.ctxKey,
            frameId: job.frameId,
            frame96: job.frame96,
          }
        : {
            type: 'step',
            generation: job.generation,
            ctxKey: job.ctxKey,
            frameId: job.frameId,
            phase: job.phase,
            frame96: job.frame96,
          };
    w.postMessage(req, [job.frame96.buffer]);
  }

  start(params: {
    ctxKey: string;
    frameId: number;
    view: StrainApicalView;
    phase: number;
    aspectX: number;
    knots0: KnotPt[];
    frame96: Float32Array;
  }): void {
    this.generation++;
    this.activeCtxKey = params.ctxKey;
    if (this.pending) {
      this.recycleBuf(this.pending.frame96);
      this.pending = null;
    }
    const copy = this.allocBuf();
    copy.set(params.frame96.subarray(0, S2));

    const w = this.ensureWorker();
    if (w) {
      this.syncBeat = null;
      this.inFlightCount++;
      const req: StrainWorkerRequest = {
        type: 'start',
        generation: this.generation,
        ctxKey: params.ctxKey,
        frameId: params.frameId,
        view: params.view,
        phase: params.phase,
        aspectX: params.aspectX,
        knots0: params.knots0.map((p) => ({ x: p.x, y: p.y })),
        frame96: copy,
      };
      w.postMessage(req, [copy.buffer]);
      return;
    }

    // Exact synchronous fallback (Node / tests)
    this.syncBeat = {
      ctxKey: params.ctxKey,
      view: params.view,
      aspectX: params.aspectX,
      prev96: copy,
      rawKnots: [params.knots0.map((p) => ({ x: p.x, y: p.y }))],
      len0: measureSegmentLengths(params.knots0, params.aspectX),
      phases: [params.phase],
    };
  }

  step(params: { ctxKey: string; frameId: number; phase: number; frame96: Float32Array }): void {
    if (params.ctxKey !== this.activeCtxKey) return;
    const copy = this.allocBuf();
    copy.set(params.frame96.subarray(0, S2));

    const w = this.ensureWorker();
    if (w) {
      const job: PendingJob = {
        type: 'step',
        generation: this.generation,
        ctxKey: params.ctxKey,
        frameId: params.frameId,
        phase: params.phase,
        frame96: copy,
      };
      if (this.inFlightCount > 0) {
        // Keep a queued finish intact; otherwise replace stale pending step with newest frame
        if (this.pending?.type === 'finish') {
          this.recycleBuf(copy);
        } else {
          if (this.pending) this.recycleBuf(this.pending.frame96);
          this.pending = job;
        }
      } else {
        this.dispatchToWorker(job);
      }
      return;
    }

    // Synchronous fallback
    const sb = this.syncBeat;
    if (!sb || sb.ctxKey !== params.ctxKey) {
      this.recycleBuf(copy);
      return;
    }
    const prev = sb.prev96;
    const nextKnots = advanceStrainKnots(sb.rawKnots[sb.rawKnots.length - 1]!, prev, copy);
    sb.rawKnots.push(nextKnots);
    sb.phases.push(params.phase);
    sb.prev96 = copy;
    this.recycleBuf(prev);
    const curLens = measureSegmentLengths(nextKnots, sb.aspectX);
    const segPct: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
    for (let s = 0; s < 6; s++) {
      const l0 = sb.len0[s]!;
      segPct[s] = l0 > 1e-3 ? Math.max(-45, Math.min(20, ((curLens[s]! - l0) / l0) * 100)) : 0;
    }
    this.callbacks?.onStepped({
      ctxKey: params.ctxKey,
      frameId: params.frameId,
      knots: nextKnots,
      segPct,
      sampleCount: sb.rawKnots.length,
    });
  }

  finish(params: { ctxKey: string; frameId: number; frame96: Float32Array }): void {
    if (params.ctxKey !== this.activeCtxKey) return;
    const copy = this.allocBuf();
    copy.set(params.frame96.subarray(0, S2));

    const w = this.ensureWorker();
    if (w) {
      const job: PendingJob = {
        type: 'finish',
        generation: this.generation,
        ctxKey: params.ctxKey,
        frameId: params.frameId,
        phase: 1.0,
        frame96: copy,
      };
      if (this.inFlightCount > 0) {
        if (this.pending) this.recycleBuf(this.pending.frame96);
        this.pending = job;
      } else {
        this.dispatchToWorker(job);
      }
      return;
    }

    // Synchronous fallback
    const sb = this.syncBeat;
    this.syncBeat = null;
    if (!sb || sb.ctxKey !== params.ctxKey) {
      this.recycleBuf(copy);
      this.callbacks?.onFinished({ ctxKey: params.ctxKey, frameId: params.frameId, result: null });
      return;
    }
    const prev = sb.prev96;
    const lastKnots = advanceStrainKnots(sb.rawKnots[sb.rawKnots.length - 1]!, prev, copy);
    sb.rawKnots.push(lastKnots);
    sb.phases.push(1.0);
    const result = finalizeBeatStrainFromTrajectories(sb.rawKnots, sb.phases, sb.view, true, sb.aspectX);
    this.recycleBuf(prev);
    this.recycleBuf(copy);
    this.callbacks?.onFinished({ ctxKey: params.ctxKey, frameId: params.frameId, result });
  }

  reset(): void {
    this.generation++;
    this.activeCtxKey = '';
    this.syncBeat = null;
    if (this.pending) {
      this.recycleBuf(this.pending.frame96);
      this.pending = null;
    }
    if (this.worker) {
      this.worker.postMessage({ type: 'reset', generation: this.generation } satisfies StrainWorkerRequest);
    }
  }

  /** Terminate the worker and drop in-flight/pending jobs; preserves registered callbacks so React remounts keep working. */
  dispose(): void {
    this.generation++;
    this.activeCtxKey = '';
    this.syncBeat = null;
    if (this.pending) {
      this.recycleBuf(this.pending.frame96);
      this.pending = null;
    }
    this.pool = [];
    this.disposeWorkerOnly();
  }
}
