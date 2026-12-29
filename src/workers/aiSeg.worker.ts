import {
  aiSegModeForView,
  type AiViewClass,
  type SectorArcGeometry,
  type SectorCropBox,
} from '@/simulator/ai/aiConstants';
import { downsample128To96 } from '@/simulator/ai/echoStrainMath';
import {
  isNavSupportedView,
  NAV_INPUT_SIZE,
  predictProbeNavigation,
  type EchoNavPrediction,
  type EchoNavViewId,
} from '@/simulator/ai/echoNavNet';
import {
  extractAiContours,
  segmentGrayscale128,
  type AiSegmentationResult,
  type AiSmoothContours,
} from '@/simulator/ai/mobileEchoUnet';

export interface AiSegWorkerNavOptions {
  enabled: boolean;
  targetViewId: string | null;
  studyKey: string;
  lastNavKey: string;
  due: boolean;
  canDebounce: boolean;
  stableViewClass: AiViewClass | null;
  pendingViewClass: AiViewClass | null;
  pendingViewStreak: number;
}

export interface AiSegWorkerRequest {
  type: 'infer';
  generation: number;
  reqId: number;
  gray128: Float32Array;
  crop: SectorCropBox;
  pxPerCm: number;
  invertLR: boolean;
  sectorCoverage: number;
  sectorArc?: SectorArcGeometry;
  nav: AiSegWorkerNavOptions;
}

export type AiSegWorkerResponse =
  | {
      type: 'result';
      generation: number;
      reqId: number;
      result: AiSegmentationResult;
      contours: AiSmoothContours | null;
      navOutcome: 'clear' | 'ran' | 'keep';
      navKey: string;
      rawNav: EchoNavPrediction | null;
      recycledBuf: Float32Array;
    }
  | {
      type: 'error';
      generation: number;
      reqId: number;
      recycledBuf: Float32Array;
    };

const workerNavBuf96 = new Float32Array(NAV_INPUT_SIZE * NAV_INPUT_SIZE);

function resolveDebouncedViewForNav(
  rawRes: AiSegmentationResult,
  nav: AiSegWorkerNavOptions,
): AiViewClass {
  if (
    !nav.canDebounce ||
    !nav.stableViewClass ||
    rawRes.viewClass === nav.stableViewClass ||
    rawRes.segMode === 'view-only'
  ) {
    return rawRes.viewClass;
  }
  const nextStreak =
    rawRes.viewClass === nav.pendingViewClass ? nav.pendingViewStreak + 1 : 1;
  const sameApicalBi =
    (nav.stableViewClass === 'a4c' && rawRes.viewClass === 'a5c') ||
    (nav.stableViewClass === 'a5c' && rawRes.viewClass === 'a4c');
  const samePsax =
    aiSegModeForView(nav.stableViewClass) === 'psax' && rawRes.segMode === 'psax';
  const needed = sameApicalBi ? 3 : 2;
  return (sameApicalBi || samePsax) && nextStreak < needed
    ? nav.stableViewClass
    : rawRes.viewClass;
}

function resolveWorkerNavTarget(
  targetViewId: string | null,
  effectiveViewClass: AiViewClass,
  viewConfidence: number,
): EchoNavViewId | null {
  if (targetViewId) {
    return isNavSupportedView(targetViewId) ? targetViewId : null;
  }
  if (viewConfidence >= 0.45 && isNavSupportedView(effectiveViewClass)) {
    return effectiveViewClass;
  }
  return null;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<AiSegWorkerRequest>) => void) | null;
  postMessage: (msg: AiSegWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = (ev: MessageEvent<AiSegWorkerRequest>) => {
  const msg = ev.data;
  if (msg.type !== 'infer') return;
  try {
    const result = segmentGrayscale128(
      msg.gray128,
      msg.crop,
      msg.pxPerCm,
      msg.invertLR,
      msg.sectorCoverage,
      msg.sectorArc,
    );
    const contours =
      result.segMode === 'view-only' ? null : extractAiContours(result.mask, msg.crop);

    let navOutcome: 'clear' | 'ran' | 'keep' = 'clear';
    let navKey = '';
    let rawNav: EchoNavPrediction | null = null;
    if (msg.nav.enabled && result.imageQuality01 >= 0.28) {
      const effectiveView = resolveDebouncedViewForNav(result, msg.nav);
      const navTargetView = resolveWorkerNavTarget(
        msg.nav.targetViewId,
        effectiveView,
        result.viewConfidence,
      );
      if (navTargetView) {
        navKey = `${msg.nav.studyKey}|${navTargetView}`;
        if (navKey !== msg.nav.lastNavKey || msg.nav.due) {
          downsample128To96(msg.gray128, workerNavBuf96);
          rawNav = predictProbeNavigation(workerNavBuf96, navTargetView, msg.invertLR);
          navOutcome = 'ran';
        } else {
          navOutcome = 'keep';
        }
      }
    }

    workerScope.postMessage(
      {
        type: 'result',
        generation: msg.generation,
        reqId: msg.reqId,
        result,
        contours,
        navOutcome,
        navKey,
        rawNav,
        recycledBuf: msg.gray128,
      },
      [msg.gray128.buffer, result.mask.buffer],
    );
  } catch {
    workerScope.postMessage(
      {
        type: 'error',
        generation: msg.generation,
        reqId: msg.reqId,
        recycledBuf: msg.gray128,
      },
      [msg.gray128.buffer],
    );
  }
};
