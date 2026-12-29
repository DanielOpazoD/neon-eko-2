import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { AI_INPUT_SIZE } from './aiConstants';
import { AiSegWorkerClient } from './aiSegWorkerClient';
import type { AiSegWorkerRequest, AiSegWorkerResponse } from '../../workers/aiSeg.worker';
import {
  disposeAiStrainOverlayIfLoaded,
  drawAiSegLayerLazy,
  resetAiSegOverlayIfLoaded,
} from '@/ui/display/aiOverlayBridge';
import type { SimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';

const S2 = AI_INPUT_SIZE * AI_INPUT_SIZE;

function makeParams() {
  return {
    gray128: new Float32Array(S2).fill(0.25),
    crop: { sx: 0, sy: 0, sw: 128, sh: 128 },
    pxPerCm: 20,
    invertLR: false,
    sectorCoverage: 0.9,
    nav: {
      enabled: false,
      targetViewId: null,
      studyKey: 's1',
      lastNavKey: '',
      due: false,
      canDebounce: false,
      stableViewClass: null,
      pendingViewClass: null,
      pendingViewStreak: 0,
    },
  };
}

function makeFakeResult(req: AiSegWorkerRequest): AiSegWorkerResponse {
  return {
    type: 'result',
    generation: req.generation,
    reqId: req.reqId,
    result: {
      mask: new Uint8Array(S2),
      crop: req.crop,
      viewClass: 'a4c',
      viewConfidence: 0.95,
      segMode: 'apical',
      imageQuality01: 0.9,
      confidence: 0.92,
      lvAreaCm2: 32,
      rvAreaCm2: 18,
      laAreaCm2: 15,
      raAreaCm2: 14,
      lvLengthCm: 7.5,
      lvVolumeMl: 105,
      lvEpiAreaCm2: 50,
      plaxCalipers: null,
    } as never,
    contours: null,
    navOutcome: 'clear',
    navKey: '',
    rawNav: null,
    recycledBuf: req.gray128,
  };
}

describe('AiSegWorkerClient', () => {
  it('enforces max 1 in-flight, replaces stale pending, discards old generations, and handles onerror + postMessage throws', () => {
    const sent: AiSegWorkerRequest[] = [];
    let onmessage: ((ev: MessageEvent<AiSegWorkerResponse>) => void) | null = null;
    let onerror: ((ev: ErrorEvent) => void) | null = null;
    let terminated = 0;
    let throwNext = false;

    const fakeWorker = {
      set onmessage(fn: typeof onmessage) {
        onmessage = fn;
      },
      get onmessage() {
        return onmessage;
      },
      set onerror(fn: typeof onerror) {
        onerror = fn;
      },
      get onerror() {
        return onerror;
      },
      postMessage(req: AiSegWorkerRequest) {
        if (throwNext) throw new Error('simulated postMessage failure');
        sent.push(req);
      },
      terminate() {
        terminated++;
      },
    } as unknown as Worker;

    const client = new AiSegWorkerClient<string>({
      preferWorker: true,
      workerFactory: () => fakeWorker,
    });
    const delivered: string[] = [];
    let errorCount = 0;
    client.setCallbacks({
      onResult: (_payload, meta) => delivered.push(meta),
      onError: () => errorCount++,
    });

    assert.equal(client.submit(makeParams(), 'frame-1'), true);
    assert.equal(client.submit(makeParams(), 'frame-2-stale'), true);
    assert.equal(client.submit(makeParams(), 'frame-3-fresh'), true);
    assert.equal(sent.length, 1, 'max 1 request in flight at a time');

    // Reply to frame-1 -> drains frame-3-fresh (frame-2-stale dropped)
    onmessage!({ data: makeFakeResult(sent[0]!) } as MessageEvent<AiSegWorkerResponse>);
    assert.deepEqual(delivered, ['frame-1']);
    assert.equal(sent.length, 2);

    // Invalidate generation before frame-3-fresh returns -> late reply discarded
    client.invalidate();
    onmessage!({ data: makeFakeResult(sent[1]!) } as MessageEvent<AiSegWorkerResponse>);
    assert.deepEqual(delivered, ['frame-1']);

    // Worker async onerror notifies onError when work is in flight and disables worker
    assert.equal(client.submit(makeParams(), 'frame-4'), true);
    onerror!({} as ErrorEvent);
    assert.equal(errorCount, 1);
    assert.equal(client.isUsingWorker(), false);
    assert.equal(client.isBusy(), false);
    assert.equal(terminated, 1);

    // Synchronous postMessage throw triggers onError, clears busy state, and returns false
    throwNext = true;
    const client2 = new AiSegWorkerClient<string>({
      preferWorker: true,
      workerFactory: () => fakeWorker,
    });
    let errorCount2 = 0;
    client2.setCallbacks({
      onResult: () => {},
      onError: () => errorCount2++,
    });
    assert.equal(client2.submit(makeParams(), 'frame-throw'), false);
    assert.equal(errorCount2, 1);
    assert.equal(client2.isBusy(), false);
    assert.equal(client2.isUsingWorker(), false);
    client2.dispose();
  });
});

describe('aiOverlayBridge', () => {
  it('blocks exam mode and preserves onLoaded callback across unmount/remount while import is pending', async () => {
    const mockCtx = {
      save() {},
      restore() {},
      measureText: () => ({ width: 80 }),
      beginPath() {},
      rect() {},
      arc() {},
      fill() {},
      stroke() {},
      fillText() {},
      canvas: null,
    } as unknown as CanvasRenderingContext2D;

    const hud = {
      width: 400,
      height: 300,
      frozen: true,
      frameId: 1,
      sector: { x: 0, y: 0, width: 400, height: 280, apexX: 200, apexY: 10, depthCm: 16, pxPerCm: 15, sectorRad: 1.2 },
    } as unknown as SimOutput;

    const baseState = {
      mode: 'exam',
      ui: { imageAiSeg: true, imageStrain: false, minimal: false, showEcg: false },
      settings: { tgcDb: [0, 0, 0, 0, 0, 0], dynamicRangeDb: 54 },
    } as unknown as SimStore;

    let examLoaded = 0;
    drawAiSegLayerLazy(mockCtx, null, hud, baseState, '2d', () => examLoaded++);
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(examLoaded, 0, 'exam mode must never trigger lazy AI load or redraw callback');

    // Simulate StrictMode / route unmount -> remount while dynamic import is in flight
    const practiceState = { ...baseState, mode: 'practice' } as unknown as SimStore;
    let firstMountCb = 0;
    let remountCb = 0;
    drawAiSegLayerLazy(mockCtx, null, hud, practiceState, '2d', () => firstMountCb++);
    disposeAiStrainOverlayIfLoaded();
    drawAiSegLayerLazy(mockCtx, null, hud, practiceState, '2d', () => remountCb++);

    await new Promise((r) => setTimeout(r, 80));
    assert.equal(firstMountCb, 0, 'stale unmounted callback must not fire');
    assert.equal(remountCb, 1, 'remounted callback must still fire when in-flight import resolves');

    resetAiSegOverlayIfLoaded();
    disposeAiStrainOverlayIfLoaded();
  });
});
