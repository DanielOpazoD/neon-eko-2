import { imageAiSegOn, imageStrainOn, type SimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import type { ImagingModality } from '@/simulator/renderer/types';
import { canvasFont } from '../canvasFonts';
import { ecgLayoutOf } from '../ecgTrace';
import { computeGrayscaleBarGeometry } from './grayscaleBar';
import type * as AiSegOverlayModule from './aiSegOverlay';
import type * as AiStrainOverlayModule from './aiStrainOverlay';

let segMod: typeof AiSegOverlayModule | null = null;
let segPromise: Promise<void> | null = null;
let segRequested = false;
let segNeedsReset = false;
let segOnLoaded: (() => void) | null = null;
let segRequestEpoch = -1;
let segRetryAfterMs = 0;

let strainMod: typeof AiStrainOverlayModule | null = null;
let strainPromise: Promise<void> | null = null;
let strainRequested = false;
let strainNeedsReset = false;
let strainOnLoaded: (() => void) | null = null;
let strainRequestEpoch = -1;
let strainRetryAfterMs = 0;

let bridgeEpoch = 0;
const IMPORT_RETRY_COOLDOWN_MS = 2000;

function clockNowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function drawLoadingPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
): void {
  ctx.save();
  ctx.font = canvasFont(10.5, 'mono');
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const padL = 20;
  const padR = 10;
  const h = 22;
  const w = Math.ceil(padL + ctx.measureText(text).width + padR);

  ctx.fillStyle = 'rgba(8, 12, 20, 0.80)';
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') ctx.roundRect(x, y, w, h, 6);
  else ctx.rect(x, y, w, h);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#38bdf8';
  ctx.beginPath();
  ctx.arc(x + 10, y + h / 2, 3, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#cbd5e1';
  ctx.fillText(text, x + padL, y + h / 2 + 0.5);
  ctx.restore();
}

function drawSegLoadingPill(
  ctx: CanvasRenderingContext2D,
  hud: SimOutput,
  st: SimStore,
): void {
  const m = hud.sector;
  if (m.width < 32 || m.height < 32) return;
  const acq = hud.frozen && hud.acquisition ? hud.acquisition : null;
  const settings = acq?.settings ?? st.settings;
  const h = 22;

  // Zero-reflow top-left safe placement (reads inline CSS var if available, never forces layout)
  let y = st.ui.minimal ? 76 : m.height < 260 ? 44 : 48;
  const tlRaw = ctx.canvas?.parentElement?.style?.getPropertyValue('--hud-tl-h');
  if (tlRaw) {
    const tlPx = Number.parseFloat(tlRaw);
    if (Number.isFinite(tlPx) && tlPx > 0) {
      y = Math.max(y, Math.round(tlPx + 48));
    }
  }
  y = Math.min(Math.max(4, m.height - h - 4), y);

  let x = 10;
  const tgcActive = settings.tgcDb.some((db) => db !== 0);
  const gbar = computeGrayscaleBarGeometry(m, hud.width, m.height, tgcActive, settings.dynamicRangeDb);
  if (gbar.visible && y + h > gbar.by - 6 && y < gbar.by + gbar.bh + 22) {
    const inDrLabelBand = y + h > gbar.by + gbar.bh - 2;
    const clearance = inDrLabelBand ? Math.max(gbar.bw + 12, 34) : gbar.bw + 12;
    x = Math.max(10, Math.ceil(gbar.bx + clearance));
  } else if (tgcActive && y + h > 84 && y < m.height - 60) {
    x = 34;
  }

  drawLoadingPill(ctx, 'IA · Cargando modelo…', x, y);
}

function drawStrainLoadingPill(
  ctx: CanvasRenderingContext2D,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
): void {
  const m = hud.sector;
  if (m.width < 32 || m.height < 32) return;
  const ecg = st.ui.showEcg ? ecgLayoutOf(hud, modality) : null;
  const ecgTop = ecg ? ecg.y : hud.height - 8;
  const frozenClear = hud.frozen ? 44 : 8;
  const bottomY = Math.max(30, Math.min(m.y + m.height - 6, ecgTop - frozenClear));
  const y = Math.max(6, bottomY - 22);
  drawLoadingPill(ctx, 'Strain · Cargando…', 10, y);
}

/**
 * Lazily load and invoke `drawAiSegLayer` on first activation without bundling MobileEchoUNet,
 * PlaxKeypointHead, or EchoNavNet weights into the main application chunk.
 */
export function drawAiSegLayerLazy(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
  onLoaded?: () => void,
): void {
  if (!imageAiSegOn(st) || st.mode === 'exam') {
    resetAiSegOverlayIfLoaded();
    return;
  }
  if (segMod) {
    segNeedsReset = true;
    segMod.drawAiSegLayer(ctx, sourceCanvas, hud, st, modality);
    return;
  }
  segRequested = true;
  segRequestEpoch = bridgeEpoch;
  if (onLoaded) segOnLoaded = onLoaded;
  if (!segPromise && clockNowMs() >= segRetryAfterMs) {
    segPromise = import('./aiSegOverlay')
      .then((mod) => {
        segMod = mod;
        segPromise = null;
        segRetryAfterMs = 0;
        const cb = segOnLoaded;
        segOnLoaded = null;
        if (segRequested && segRequestEpoch === bridgeEpoch) {
          cb?.();
        }
      })
      .catch(() => {
        segPromise = null;
        segOnLoaded = null;
        segRetryAfterMs = clockNowMs() + IMPORT_RETRY_COOLDOWN_MS;
      });
  }
  drawSegLoadingPill(ctx, hud, st);
}

/** Zero-cost idempotent reset of `aiSegOverlay` when loaded; complete no-op when never loaded or already reset. */
export function resetAiSegOverlayIfLoaded(): void {
  segRequested = false;
  segRequestEpoch = -1;
  segOnLoaded = null;
  if (!segMod || !segNeedsReset) return;
  segNeedsReset = false;
  segMod.resetAiSegOverlay();
}

/**
 * Lazily load and invoke `drawAiStrainLayer` on first activation without bundling EchoFlowNet
 * or MobileEchoUNet weights into the main application chunk.
 */
export function drawAiStrainLayerLazy(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
  onLoaded?: () => void,
): void {
  if (!imageStrainOn(st) || st.mode === 'exam') {
    resetAiStrainOverlayIfLoaded();
    return;
  }
  if (strainMod) {
    strainNeedsReset = true;
    strainMod.drawAiStrainLayer(ctx, sourceCanvas, hud, st, modality);
    return;
  }
  strainRequested = true;
  strainRequestEpoch = bridgeEpoch;
  if (onLoaded) strainOnLoaded = onLoaded;
  if (!strainPromise && clockNowMs() >= strainRetryAfterMs) {
    strainPromise = import('./aiStrainOverlay')
      .then((mod) => {
        strainMod = mod;
        strainPromise = null;
        strainRetryAfterMs = 0;
        const cb = strainOnLoaded;
        strainOnLoaded = null;
        if (strainRequested && strainRequestEpoch === bridgeEpoch) {
          cb?.();
        }
      })
      .catch(() => {
        strainPromise = null;
        strainOnLoaded = null;
        strainRetryAfterMs = clockNowMs() + IMPORT_RETRY_COOLDOWN_MS;
      });
  }
  drawStrainLoadingPill(ctx, hud, st, modality);
}

/** Zero-cost idempotent reset of `aiStrainOverlay` when loaded; complete no-op when never loaded or already reset. */
export function resetAiStrainOverlayIfLoaded(): void {
  strainRequested = false;
  strainRequestEpoch = -1;
  strainOnLoaded = null;
  if (!strainMod || !strainNeedsReset) return;
  strainNeedsReset = false;
  strainMod.resetAiStrainOverlay();
}

/** Terminate the AI Segmentation worker & HUD observer if `aiSegOverlay` was loaded. */
export function disposeAiSegOverlayIfLoaded(): void {
  segRequested = false;
  segRequestEpoch = -1;
  segOnLoaded = null;
  if (!segMod) return;
  segNeedsReset = false;
  segMod.disposeAiSegOverlay();
}

/** Terminate both the Auto-Strain and AI Segmentation WebWorkers (if loaded) on `DisplayCanvas` unmount. */
export function disposeAiStrainOverlayIfLoaded(): void {
  bridgeEpoch++;
  segRequested = false;
  segRequestEpoch = -1;
  segOnLoaded = null;
  strainRequested = false;
  strainRequestEpoch = -1;
  strainOnLoaded = null;
  if (strainMod) {
    strainNeedsReset = false;
    strainMod.disposeAiStrainOverlay();
  }
  if (segMod) {
    segNeedsReset = false;
    segMod.disposeAiSegOverlay();
  }
}
