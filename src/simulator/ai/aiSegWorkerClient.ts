import { AI_INPUT_SIZE, type SectorArcGeometry, type SectorCropBox } from './aiConstants';
import type {
  AiSegWorkerNavOptions,
  AiSegWorkerRequest,
  AiSegWorkerResponse,
} from '../../workers/aiSeg.worker';

const S2 = AI_INPUT_SIZE * AI_INPUT_SIZE; // 16,384 floats = 64 KiB

export type AiSegWorkerResultPayload = Extract<AiSegWorkerResponse, { type: 'result' }>;

export interface AiSegWorkerCallbacks<TMeta> {
  onResult: (payload: AiSegWorkerResultPayload, meta: TMeta) => void;
  onError?: () => void;
}

export interface AiSegSubmitParams {
  gray128: Float32Array;
  crop: SectorCropBox;
  pxPerCm: number;
  invertLR: boolean;
  sectorCoverage: number;
  sectorArc?: SectorArcGeometry;
  nav: AiSegWorkerNavOptions;
}

interface PendingSegJob<TMeta> {
  req: AiSegWorkerRequest;
  meta: TMeta;
}

/**
 * Off-main-thread MobileEchoUNet + PlaxKeypointHead + EchoNavNet WebWorker client with:
 *  - Lazily spawned dedicated ES module WebWorker in browsers (never instantiated when `typeof Worker === 'undefined'`)
 *  - Zero-copy transferable `Float32Array(128*128)` input buffer pooling (64 KiB, zero per-frame GC churn)
 *  - Strictly max 1 in-flight request + at most 1 freshest pending slot (stale queued frames dropped & recycled)
 *  - Monotonic `generation` counter so late replies from old views, geometries, or frozen frames are cleanly discarded
 *  - Explicit `dispose()` calling `worker.terminate()` cleanly on component unmount
 */
export class AiSegWorkerClient<TMeta = unknown> {
  private worker: Worker | null = null;
  private workerBroken = false;
  private useWorker: boolean;
  private workerFactory: (() => Worker) | null;
  private generation = 0;
  private nextReqId = 1;
  private inFlightCount = 0;
  private pending: PendingSegJob<TMeta> | null = null;
  private metaByReqId = new Map<number, { generation: number; meta: TMeta }>();
  private pool: Float32Array[] = [];
  private callbacks: AiSegWorkerCallbacks<TMeta> | null = null;

  constructor(opts?: { preferWorker?: boolean; workerFactory?: () => Worker }) {
    this.workerFactory = opts?.workerFactory ?? null;
    this.useWorker =
      (opts?.preferWorker ?? true) && (Boolean(this.workerFactory) || typeof Worker !== 'undefined');
  }

  setCallbacks(cb: AiSegWorkerCallbacks<TMeta> | null): void {
    this.callbacks = cb;
  }

  isUsingWorker(): boolean {
    return this.useWorker && !this.workerBroken;
  }

  isBusy(): boolean {
    return this.inFlightCount > 0 || this.pending !== null;
  }

  getGeneration(): number {
    return this.generation;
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
        : new Worker(new URL('../../workers/aiSeg.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev: MessageEvent<AiSegWorkerResponse>) => this.handleMessage(ev.data);
      w.onerror = () => {
        const hadWork = this.inFlightCount > 0 || this.pending !== null;
        this.workerBroken = true;
        this.disposeWorkerOnly();
        if (hadWork) this.callbacks?.onError?.();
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
    this.metaByReqId.clear();
    if (this.pending) {
      this.recycleBuf(this.pending.req.gray128);
      this.pending = null;
    }
  }

  private handleMessage(msg: AiSegWorkerResponse): void {
    this.recycleBuf(msg.recycledBuf);
    this.inFlightCount = Math.max(0, this.inFlightCount - 1);

    const entry = this.metaByReqId.get(msg.reqId);
    this.metaByReqId.delete(msg.reqId);

    if (
      msg.type === 'result' &&
      entry !== undefined &&
      msg.generation === this.generation &&
      entry.generation === this.generation &&
      this.callbacks
    ) {
      this.callbacks.onResult(msg, entry.meta);
    }

    // Strictly enforce max 1 in-flight request before draining freshest pending frame
    if (this.inFlightCount > 0) return;
    const next = this.pending;
    this.pending = null;
    if (next) {
      if (next.req.generation === this.generation) {
        this.dispatchToWorker(next);
      } else {
        this.recycleBuf(next.req.gray128);
      }
    }
  }

  private dispatchToWorker(job: PendingSegJob<TMeta>): boolean {
    const w = this.ensureWorker();
    if (!w) {
      this.recycleBuf(job.req.gray128);
      return false;
    }
    this.inFlightCount++;
    this.metaByReqId.set(job.req.reqId, { generation: job.req.generation, meta: job.meta });
    try {
      w.postMessage(job.req, [job.req.gray128.buffer]);
      return true;
    } catch {
      this.workerBroken = true;
      this.disposeWorkerOnly();
      this.callbacks?.onError?.();
      return false;
    }
  }

  /**
   * Submit a 128×128 grayscale frame for off-thread inference.
   * Returns `true` when accepted by the worker, or `false` if no worker is available (caller runs sync fallback).
   */
  submit(params: AiSegSubmitParams, meta: TMeta): boolean {
    const w = this.ensureWorker();
    if (!w) return false;

    const copy = this.allocBuf();
    copy.set(params.gray128.subarray(0, S2));
    const req: AiSegWorkerRequest = {
      type: 'infer',
      generation: this.generation,
      reqId: this.nextReqId++,
      gray128: copy,
      crop: params.crop,
      pxPerCm: params.pxPerCm,
      invertLR: params.invertLR,
      sectorCoverage: params.sectorCoverage,
      sectorArc: params.sectorArc,
      nav: params.nav,
    };
    const job: PendingSegJob<TMeta> = { req, meta };

    if (this.inFlightCount > 0) {
      // Drop and recycle any stale queued frame so latency never piles up
      if (this.pending) this.recycleBuf(this.pending.req.gray128);
      this.pending = job;
      return true;
    }
    return this.dispatchToWorker(job);
  }

  /** Advance generation and drop any queued frame so stale in-flight worker replies are discarded cleanly. */
  invalidate(): void {
    this.generation++;
    this.metaByReqId.clear();
    if (this.pending) {
      this.recycleBuf(this.pending.req.gray128);
      this.pending = null;
    }
  }

  /** Alias for `invalidate()` matching `StrainWorkerClient.reset()`. */
  reset(): void {
    this.invalidate();
  }

  /** Terminate the worker and drop in-flight/pending jobs; preserves registered callbacks across remounts. */
  dispose(): void {
    this.generation++;
    this.metaByReqId.clear();
    if (this.pending) {
      this.recycleBuf(this.pending.req.gray128);
      this.pending = null;
    }
    this.pool = [];
    this.disposeWorkerOnly();
  }
}
