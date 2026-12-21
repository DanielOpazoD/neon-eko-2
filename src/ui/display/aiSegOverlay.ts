import { patientKey, probeKey } from '@/simulator/core/acquisitionKeys';
import {
  AI_CLASS_LA,
  AI_CLASS_LV,
  AI_CLASS_MYO,
  AI_CLASS_RA,
  AI_CLASS_RV,
  AI_INPUT_SIZE,
  AI_VIEW_LABELS,
  AiBeatTracker,
  AiBiplaneCache,
  AiFacTracker,
  aiSegModeForView,
  sectorCropBox,
  sectorVisibleFraction,
  segmentGrayscale128,
  type AiBeatSummary,
  type AiBiplaneSummary,
  type AiFacSummary,
  type AiPlaxKeypoints,
  type AiSegmentationResult,
  type PlaxCaliperLine,
  type SectorCropBox,
} from '@/simulator/ai/mobileEchoUnet';
import {
  AiPlaxBeatTracker,
  type AiPlaxBeatSummary,
} from '@/simulator/ai/plaxKeypointHead';
import { downsample128To96 } from '@/simulator/ai/echoStrainFlow';
import { clearLiveAiSnapshot, publishLiveAiSnapshot } from '@/ui/aiLiveSnapshots';
import {
  EchoNavSmoother,
  isNavSupportedView,
  NAV_INPUT_SIZE,
  predictProbeNavigation,
  type EchoNavPrediction,
  type EchoNavViewId,
} from '@/simulator/ai/echoNavNet';
import type { SimOutput } from '@/simulator/core/protocol';
import type { AcquisitionSettings, ImagingModality } from '@/simulator/renderer/types';
import { imageAiSegOn, type SimStore } from '@/app/store';
import { canvasFont } from '../canvasFonts';
import { computeGrayscaleBarGeometry } from './grayscaleBar';

const S = AI_INPUT_SIZE;
const LIVE_INFERENCE_INTERVAL_MS = 90;
const LIVE_NAV_INTERVAL_MS = 180;
const FORESHORTENING_WARN_DEG = 12;
const FORESHORTENING_WARN_A5C_DEG = 16;

export interface AiPoint {
  x: number;
  y: number;
}

export interface AiSmoothContours {
  lvEndo: AiPoint[];
  lvEpi: AiPoint[];
  laEndo: AiPoint[];
  rvEndo: AiPoint[];
  raEndo: AiPoint[];
}

export interface AiReadoutBadge {
  /** Complete single-line clinical summary (backwards-compatible string). */
  text: string;
  /** Compact first line (`IA · Vista · 98%`) for 2-line stacked layout when horizontal space is tight. */
  header: string;
  /** Optional progressive metric tokens (`['VI 95 mL', 'FE ~60%', 'AI 12,1 cm²', 'VD 14,3 cm²']`) for line 2. */
  metrics: string[];
  tone: 'high' | 'mid' | 'low';
}

interface AiOverlayState {
  inCanvas: HTMLCanvasElement | null;
  inCtx: CanvasRenderingContext2D | null;
  inBuf: Float32Array;
  navBuf96: Float32Array;
  outCanvas: HTMLCanvasElement | null;
  outCtx: CanvasRenderingContext2D | null;
  outImg: ImageData | null;
  lastRunMs: number;
  lastNavMs: number;
  lastHud: SimOutput | null;
  lastFrameKey: string;
  lastGeomKey: string;
  lastFacCtxKey: string;
  lastResult: AiSegmentationResult | null;
  lastNav: EchoNavPrediction | null;
  lastNavKey: string;
  lastContours: AiSmoothContours | null;
  lastBeat: AiBeatSummary | null;
  lastFac: AiFacSummary | null;
  lastPlaxBeat: AiPlaxBeatSummary | null;
  foreshortenedCtxKey: string;
  foreshortenedStreak: number;
  stableViewCtxKey: string;
  stableViewClass: AiSegmentationResult['viewClass'] | null;
  pendingViewClass: AiSegmentationResult['viewClass'] | null;
  pendingViewStreak: number;
  tracker: AiBeatTracker;
  facTracker: AiFacTracker;
  plaxTracker: AiPlaxBeatTracker;
  biplaneCache: AiBiplaneCache;
  navSmoother: EchoNavSmoother;
}

const aiState: AiOverlayState = {
  inCanvas: null,
  inCtx: null,
  inBuf: new Float32Array(S * S),
  navBuf96: new Float32Array(NAV_INPUT_SIZE * NAV_INPUT_SIZE),
  outCanvas: null,
  outCtx: null,
  outImg: null,
  lastRunMs: -Infinity,
  lastNavMs: -Infinity,
  lastHud: null,
  lastFrameKey: '',
  lastGeomKey: '',
  lastFacCtxKey: '',
  lastResult: null,
  lastNav: null,
  lastNavKey: '',
  lastContours: null,
  lastBeat: null,
  lastFac: null,
  lastPlaxBeat: null,
  foreshortenedCtxKey: '',
  foreshortenedStreak: 0,
  stableViewCtxKey: '',
  stableViewClass: null,
  pendingViewClass: null,
  pendingViewStreak: 0,
  tracker: new AiBeatTracker(),
  facTracker: new AiFacTracker(),
  plaxTracker: new AiPlaxBeatTracker(),
  biplaneCache: new AiBiplaneCache(),
  navSmoother: new EchoNavSmoother(),
};

/** Reset cached AI inference state and rolling beat EF/FAC/PLAX-TD/biplane/navigation history (e.g., when toggled off or entering exam mode). */
export function resetAiSegOverlay(): void {
  aiState.lastRunMs = -Infinity;
  aiState.lastNavMs = -Infinity;
  aiState.lastHud = null;
  aiState.lastFrameKey = '';
  aiState.lastGeomKey = '';
  aiState.lastFacCtxKey = '';
  aiState.lastResult = null;
  aiState.lastNav = null;
  aiState.lastNavKey = '';
  aiState.lastContours = null;
  aiState.lastBeat = null;
  aiState.lastFac = null;
  aiState.lastPlaxBeat = null;
  aiState.foreshortenedCtxKey = '';
  aiState.foreshortenedStreak = 0;
  aiState.stableViewCtxKey = '';
  aiState.stableViewClass = null;
  aiState.pendingViewClass = null;
  aiState.pendingViewStreak = 0;
  aiState.tracker.reset();
  aiState.facTracker.reset();
  aiState.plaxTracker.reset();
  aiState.biplaneCache.reset();
  aiState.navSmoother.reset();
  clearLiveAiSnapshot('seg');
}

function ensureCanvases(): boolean {
  if (typeof document === 'undefined') return false;
  if (!aiState.inCanvas) {
    const c = document.createElement('canvas');
    c.width = S;
    c.height = S;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;
    aiState.inCanvas = c;
    aiState.inCtx = ctx;
  }
  if (!aiState.outCanvas) {
    const c = document.createElement('canvas');
    c.width = S;
    c.height = S;
    const ctx = c.getContext('2d');
    if (!ctx) return false;
    aiState.outCanvas = c;
    aiState.outCtx = ctx;
    aiState.outImg = new ImageData(S, S);
  }
  return Boolean(aiState.inCtx && aiState.outCtx && aiState.outImg);
}

/**
 * Resolve which target view EchoNavNet should guide toward.
 * - If the learner explicitly selected a target view (`targetViewId`), honor it strictly: return null
 *   for unsupported views (`subcostal-ivc`, `psax-apex`, `suprasternal-arch`) rather than hijacking
 *   guidance toward a neighboring recognized view.
 * - In free scanning (`!targetViewId`), fall back to pixel-only `res.viewClass` only when confidence >= 0.45.
 */
export function resolveNavTargetView(
  targetViewId: string | null | undefined,
  res: Pick<AiSegmentationResult, 'viewClass' | 'viewConfidence'> | null,
): EchoNavViewId | null {
  if (targetViewId) {
    return isNavSupportedView(targetViewId) ? targetViewId : null;
  }
  if (res && res.viewConfidence >= 0.45 && isNavSupportedView(res.viewClass)) {
    return res.viewClass;
  }
  return null;
}

/** Paint silky translucent all-chamber fills onto the 128×128 offscreen surface (sharp borders are vector splines). */
function paintSoftFillToSurface(mask: Uint8Array, img: ImageData): void {
  const data = img.data;
  data.fill(0);
  for (let i = 0; i < S * S; i++) {
    const cls = mask[i]!;
    if (cls === 0) continue;
    const o = i * 4;
    if (cls === AI_CLASS_LV) {
      data[o] = 56;
      data[o + 1] = 189;
      data[o + 2] = 248;
      data[o + 3] = 24;
    } else if (cls === AI_CLASS_MYO) {
      data[o] = 52;
      data[o + 1] = 211;
      data[o + 2] = 153;
      data[o + 3] = 20;
    } else if (cls === AI_CLASS_LA) {
      data[o] = 251;
      data[o + 1] = 191;
      data[o + 2] = 36;
      data[o + 3] = 20;
    } else if (cls === AI_CLASS_RV) {
      data[o] = 167;
      data[o + 1] = 139;
      data[o + 2] = 250;
      data[o + 3] = 22;
    } else if (cls === AI_CLASS_RA) {
      data[o] = 251;
      data[o + 1] = 113;
      data[o + 2] = 133;
      data[o + 3] = 18;
    }
  }
}

/**
 * Extract the dominant closed boundary loop of a binary region on the 128×128 mask using oriented
 * pixel-grid edges (with deterministic rightmost-turn saddle resolution), map into display coordinates,
 * and apply 3-pass closed Laplacian smoothing so contours render as smooth clinical splines.
 */
export function extractSmoothContour(
  mask: Uint8Array,
  inside: (cls: number) => boolean,
  crop: SectorCropBox,
): AiPoint[] {
  const stride = S + 1;
  const edges = new Map<number, number[]>();
  const addEdge = (a: number, b: number) => {
    const list = edges.get(a);
    if (list) list.push(b);
    else edges.set(a, [b]);
  };
  const at = (x: number, y: number): boolean =>
    x >= 0 && x < S && y >= 0 && y < S && inside(mask[y * S + x]!);

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      if (!at(x, y)) continue;
      if (!at(x, y - 1)) addEdge(y * stride + x, y * stride + (x + 1));
      if (!at(x + 1, y)) addEdge(y * stride + (x + 1), (y + 1) * stride + (x + 1));
      if (!at(x, y + 1)) addEdge((y + 1) * stride + (x + 1), (y + 1) * stride + x);
      if (!at(x - 1, y)) addEdge((y + 1) * stride + x, y * stride + x);
    }
  }

  /** At a 2-edge saddle vertex, pick the sharpest right turn (keeping inside on the right) to prevent figure-8 merges. */
  const pickNext = (prevKey: number, currKey: number, outs: number[]): number => {
    if (outs.length === 1) return outs.pop()!;
    const py = Math.floor(prevKey / stride),
      px = prevKey - py * stride;
    const cy = Math.floor(currKey / stride),
      cx = currKey - cy * stride;
    const idx0 = cx - px,
      idy0 = cy - py;
    const rx = -idy0,
      ry = idx0;
    for (let i = 0; i < outs.length; i++) {
      const nk = outs[i]!;
      const ny = Math.floor(nk / stride),
        nx = nk - ny * stride;
      if (nx - cx === rx && ny - cy === ry) {
        outs.splice(i, 1);
        return nk;
      }
    }
    return outs.pop()!;
  };

  let bestLoop: number[] = [];
  for (const [startKey, outs] of edges) {
    while (outs.length > 0) {
      const loop: number[] = [startKey];
      let prev = startKey;
      let curr = outs.pop()!;
      let guard = 0;
      while (curr !== startKey && guard++ < S * S * 4) {
        loop.push(curr);
        const nextList = edges.get(curr);
        if (!nextList || nextList.length === 0) break;
        const nxt = pickNext(prev, curr, nextList);
        prev = curr;
        curr = nxt;
      }
      if (curr === startKey && loop.length > bestLoop.length) {
        bestLoop = loop;
      }
    }
  }

  if (bestLoop.length < 6) return [];

  const sx = crop.sw / S;
  const sy = crop.sh / S;
  let pts: AiPoint[] = bestLoop.map((k) => {
    const gy = Math.floor(k / stride);
    const gx = k - gy * stride;
    return { x: crop.sx + gx * sx, y: crop.sy + gy * sy };
  });

  for (let pass = 0; pass < 3; pass++) {
    const n = pts.length;
    const next: AiPoint[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const prev = pts[(i - 1 + n) % n]!;
      const cur = pts[i]!;
      const nxt = pts[(i + 1) % n]!;
      next[i] = {
        x: 0.25 * prev.x + 0.5 * cur.x + 0.25 * nxt.x,
        y: 0.25 * prev.y + 0.5 * cur.y + 0.25 * nxt.y,
      };
    }
    pts = next;
  }
  return pts;
}

/** Extract smoothed LV, epicardial, LA, RV, and RA vector contours from a 128×128 mask. */
export function extractAiContours(mask: Uint8Array, crop: SectorCropBox): AiSmoothContours {
  return {
    lvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LV, crop),
    lvEpi: extractSmoothContour(mask, (c) => c === AI_CLASS_LV || c === AI_CLASS_MYO, crop),
    laEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_LA, crop),
    rvEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_RV, crop),
    raEndo: extractSmoothContour(mask, (c) => c === AI_CLASS_RA, crop),
  };
}

function strokeSmoothLoop(
  ctx: CanvasRenderingContext2D,
  pts: readonly AiPoint[],
  color: string,
  lineWidth: number,
  dash?: readonly number[],
): void {
  if (pts.length < 6) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(pts[0]!.x, pts[0]!.y);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i]!.x, pts[i]!.y);
  ctx.closePath();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  if (dash) ctx.setLineDash([...dash]);
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.52)';
  ctx.lineWidth = lineWidth + 1.5;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  ctx.restore();
}

const fmtArea = (cm2: number): string => cm2.toFixed(1).replace('.', ',');

/** Build the concise Spanish clinical badge purely from pixel-only MobileEchoUNet v4.1 output. */
export function formatAiReadout(
  res: AiSegmentationResult | null,
  beat: AiBeatSummary | null,
  modality: ImagingModality,
  fac: AiFacSummary | null = null,
  biplane: AiBiplaneSummary | null = null,
  bsaM2: number | null = null,
  plaxBeat: AiPlaxBeatSummary | null = null,
): AiReadoutBadge {
  if (modality === 'color' || modality === 'cmm') {
    const header = 'IA · Solo en B-mode 2D';
    return { text: header, header, metrics: [], tone: 'low' };
  }
  if (!res) {
    const header = 'IA · Analizando…';
    return { text: header, header, metrics: [], tone: 'low' };
  }
  const viewConfPct = Math.round(res.viewConfidence * 100);
  const segConfPct = Math.round(res.confidence * 100);
  const viewLabel = AI_VIEW_LABELS[res.viewClass] ?? 'Vista';

  if (res.viewClass === 'other' || res.viewConfidence < 0.45) {
    const header = `IA · Conf ${viewConfPct}%`;
    return { text: header, header, metrics: [], tone: 'low' };
  }

  // Non-segmented acoustic views (PLAX with v4.1 pixel-only TD/MS ASE calipers; PSAX Ao, Subcostal, Supraesternal view-only)
  if (res.segMode === 'view-only') {
    const isPlax = res.viewClass === 'plax';
    const kp = isPlax ? res.plaxKeypoints : null;
    const tdLocked = isPlax && plaxBeat?.phaseTag === 'TD';
    const header = tdLocked
      ? `IA · ${viewLabel} · TD · ${viewConfPct}%`
      : `IA · ${viewLabel} · ${viewConfPct}%`;
    if (isPlax && (plaxBeat || kp)) {
      const mm = (cm: number) => `${Math.round(cm * 10)} mm`;
      const ivsd = plaxBeat ? plaxBeat.ivsdCm : (kp?.ivsd?.cm ?? null);
      const lvedd = plaxBeat ? plaxBeat.lveddCm : (kp?.lvedd?.cm ?? null);
      const lvpwd = plaxBeat ? plaxBeat.lvpwdCm : (kp?.lvpwd?.cm ?? null);
      const ao = plaxBeat ? plaxBeat.aoRootCm : (kp?.aoRoot?.cm ?? null);
      const lvot = plaxBeat ? plaxBeat.lvotCm : (kp?.lvot?.cm ?? null);
      const metrics: string[] = [];
      if (ivsd !== null && lvedd !== null && lvpwd !== null) {
        metrics.push(`SIV ${Math.round(ivsd * 10)}`, `VI ${Math.round(lvedd * 10)}`, `PP ${Math.round(lvpwd * 10)} mm`);
      } else {
        if (ivsd !== null) metrics.push(`SIV ${mm(ivsd)}`);
        if (lvedd !== null) metrics.push(`VI ${mm(lvedd)}`);
        if (lvpwd !== null) metrics.push(`PP ${mm(lvpwd)}`);
      }
      if (lvot !== null) {
        metrics.push(plaxBeat?.lvotPhaseTag === 'MS' ? `TSVI ${mm(lvot)} MS` : `TSVI ${mm(lvot)}`);
      }
      if (ao !== null) metrics.push(`Ao ${mm(ao)}`);
      else if (lvedd !== null) metrics.push('Ao no visible');
      if (metrics.length > 0) {
        const prefix = tdLocked ? `IA · ${viewLabel} · TD` : `IA · ${viewLabel}`;
        return {
          text: [prefix, ...metrics, `${viewConfPct}%`].join(' · '),
          header,
          metrics,
          tone: res.viewConfidence >= 0.75 ? 'high' : 'mid',
        };
      }
    }
    return {
      text: header,
      header,
      metrics: [],
      tone: res.viewConfidence >= 0.75 ? 'high' : 'mid',
    };
  }

  if (res.confidence < 0.5) {
    const header = `IA · ${viewLabel} · Conf ${segConfPct}%`;
    return { text: header, header, metrics: [], tone: 'low' };
  }

  const fsThreshold =
    res.viewClass === 'a5c' ? FORESHORTENING_WARN_A5C_DEG : FORESHORTENING_WARN_DEG;
  const foreshortened =
    res.foreshorteningDeg !== null && res.foreshorteningDeg >= fsThreshold;
  const laTruncated = res.laTruncated || Boolean(beat?.laTruncated);
  const segTone: 'high' | 'mid' = res.confidence >= 0.75 ? 'high' : 'mid';
  const apicalTone: 'high' | 'mid' =
    res.confidence >= 0.75 && !foreshortened && !laTruncated ? 'high' : 'mid';
  const header = `IA · ${viewLabel} · ${segConfPct}%`;

  if (res.segMode === 'rv-focused' && res.rvAreaCm2 !== null) {
    const metrics: string[] = [`VD ${fmtArea(res.rvAreaCm2)} cm²`];
    if (fac) metrics.push(`FAC ~${Math.round(fac.facPct)}%`);
    const raArea = fac?.esRaAreaCm2 ?? res.raAreaCm2;
    if (raArea !== null) metrics.push(`AD ${fmtArea(raArea)} cm²`);
    return {
      text: [`IA · ${viewLabel}`, ...metrics, `${segConfPct}%`].join(' · '),
      header,
      metrics,
      tone: segTone,
    };
  }

  if (res.segMode === 'psax' && res.lvAreaCm2 !== null) {
    const metrics: string[] = [`VI ${fmtArea(res.lvAreaCm2)} cm²`];
    if (fac) metrics.push(`FAC ~${Math.round(fac.facPct)}%`);
    return {
      text: [`IA · ${viewLabel}`, ...metrics, `${segConfPct}%`].join(' · '),
      header,
      metrics,
      tone: segTone,
    };
  }

  if (res.lvVolumeMl !== null) {
    const validBsa = bsaM2 !== null && Number.isFinite(bsaM2) && bsaM2 > 0.5 && bsaM2 < 3.5;
    const isBiplaneView = res.viewClass === 'a4c' || res.viewClass === 'a2c';
    const useBiplane = isBiplaneView && biplane !== null && !foreshortened;
    const metrics: string[] = [`VI ${Math.round(res.lvVolumeMl)} mL`];
    if (useBiplane) {
      metrics.push(`FEbi ~${Math.round(biplane!.efPct)}%`);
    } else if (beat) {
      metrics.push(`FE ~${Math.round(beat.efPct)}%`);
    }
    if (foreshortened) {
      metrics.push('Acort.');
    }
    if (laTruncated) {
      metrics.push('AI cort.');
    } else if (useBiplane && biplane!.laviMlM2 !== null) {
      metrics.push(`LAVIbi ${Math.round(biplane!.laviMlM2)} mL/m²`);
    } else if (beat?.esLaVolMl !== null && beat?.esLaVolMl !== undefined && validBsa) {
      metrics.push(`LAVI ${Math.round(beat.esLaVolMl / bsaM2!)} mL/m²`);
    } else if (res.laAreaCm2 !== null) {
      metrics.push(`AI ${fmtArea(res.laAreaCm2)} cm²`);
    }
    if (res.viewClass === 'a4c' && res.rvAreaCm2 !== null && metrics.length < 4) {
      metrics.push(`VD ${fmtArea(res.rvAreaCm2)} cm²`);
    }
    return {
      text: [`IA · ${viewLabel}`, ...metrics, `${segConfPct}%`].join(' · '),
      header,
      metrics,
      tone: apicalTone,
    };
  }

  const fallback = `IA · ${viewLabel} · ${viewConfPct}%`;
  return { text: fallback, header: fallback, metrics: [], tone: 'mid' };
}

/** Fit progressive metric tokens (`['VI 95 mL', 'FE ~60%', ...]`) cleanly within `maxTextW` px. */
function fitTokensToWidth(
  ctx: CanvasRenderingContext2D,
  tokens: readonly string[],
  maxTextW: number,
): string {
  for (let keep = tokens.length; keep >= 1; keep--) {
    const s = tokens.slice(0, keep).join(' · ');
    if (ctx.measureText(s).width <= maxTextW) return s;
  }
  return truncateToWidth(ctx, tokens[0] ?? '', maxTextW);
}

function truncateToWidth(ctx: CanvasRenderingContext2D, text: string, maxTextW: number): string {
  if (ctx.measureText(text).width <= maxTextW) return text;
  let end = text.length;
  while (end > 4 && ctx.measureText(`${text.slice(0, end)}…`).width > maxTextW) end--;
  return `${text.slice(0, end)}…`;
}

function drawAiBadge(
  ctx: CanvasRenderingContext2D,
  badge: AiReadoutBadge,
  hud: SimOutput,
  minimal: boolean,
  settings: AcquisitionSettings,
  navPred?: EchoNavPrediction | null,
): void {
  const padL = 20;
  const padR = 9;
  const padMetricX = 9;
  const singleH = 22;
  const stackedH = 38;
  const r = 6;

  // Measure live DOM top-left (.img-seg) and top-right (.hud-tr) obstacles in canvas coordinates
  let x = 10;
  let y = minimal ? 76 : hud.sector.height < 260 ? 44 : 48;
  let hudTrLeft = hud.width - 10;
  let hudTrBottom = 0;

  if (typeof document !== 'undefined') {
    const segEl = document.querySelector('.img-seg');
    const wrapEl = segEl?.closest('.display-wrap');
    if (segEl && wrapEl) {
      const sr = segEl.getBoundingClientRect();
      const wr = wrapEl.getBoundingClientRect();
      if (wr.height > 0 && wr.width > 0 && sr.height > 0) {
        const bottomCanvasY = ((sr.bottom - wr.top) / wr.height) * hud.height;
        if (Number.isFinite(bottomCanvasY) && bottomCanvasY > 20) {
          y = Math.round(bottomCanvasY + 6);
        }
        const trEl = wrapEl.querySelector('.hud-tr');
        if (trEl) {
          const tr = trEl.getBoundingClientRect();
          if (tr.width > 0 && tr.height > 0) {
            hudTrLeft = ((tr.left - wr.left) / wr.width) * hud.width;
            hudTrBottom = ((tr.bottom - wr.top) / wr.height) * hud.height;
          }
        }
      }
    }
  }

  ctx.save();
  ctx.font = canvasFont(10.5, 'mono');
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';

  // Compute safe right ceiling: stay strictly clear of the blue probe orientation dot at sector apex AND .hud-tr
  const checkBudget = (boxX: number, boxY: number, boxH: number): number => {
    let rightLimit = hud.width - 10;
    if (boxY < hudTrBottom + 6) {
      rightLimit = Math.min(rightLimit, hudTrLeft - 10);
    }
    const nearApexDot =
      hud.sector.apexX > boxX + 120 &&
      boxY < hud.sector.apexY + 34 &&
      boxY + boxH > hud.sector.apexY - 12;
    if (nearApexDot) {
      rightLimit = Math.min(rightLimit, hud.sector.apexX - 22);
    }
    return Math.max(116, rightLimit - boxX);
  };

  // Avoid left grayscale calibration wedge / active TGC strip whenever wrapped .img-seg pushes badge downward
  const tgcActive = settings.tgcDb.some((db) => db !== 0);
  const gbar = computeGrayscaleBarGeometry(
    hud.sector,
    hud.width,
    hud.sector.height,
    tgcActive,
    settings.dynamicRangeDb,
  );
  const shiftForLeftRail = (boxY: number, boxH: number): number => {
    if (gbar.visible && boxY + boxH > gbar.by - 6 && boxY < gbar.by + gbar.bh + 22) {
      // Below the grayscale bar, the "70 dB" / "60 dB" DR caption extends ~34 px right of gbar.bx
      const inDrLabelBand = boxY + boxH > gbar.by + gbar.bh - 2;
      const clearance = inDrLabelBand ? Math.max(gbar.bw + 12, 34) : gbar.bw + 12;
      return Math.max(10, Math.ceil(gbar.bx + clearance));
    }
    if (tgcActive && boxY + boxH > 84 && boxY < hud.sector.height - 60) {
      return 34;
    }
    return 10;
  };

  // Decide single-line vs compact 2-line clinical glass card
  const singleTextW = ctx.measureText(badge.text).width;
  const singleBoxW = Math.ceil(padL + singleTextW + padR);
  const singleX = shiftForLeftRail(y, singleH);
  const singleMaxW = checkBudget(singleX, y, singleH);
  const useStacked = badge.metrics.length > 0 && singleBoxW > singleMaxW;

  const h = useStacked ? stackedH : singleH;
  // Clamp vertically inside the active sector band without ever jumping back up onto .img-seg
  y = Math.min(Math.max(4, hud.sector.height - h - 4), y);
  x = shiftForLeftRail(y, h);
  const maxW = checkBudget(x, y, h);

  let line1 = '';
  let line2 = '';
  let w = 0;

  if (useStacked) {
    line1 = truncateToWidth(ctx, badge.header, Math.max(60, maxW - padL - padR));
    ctx.font = canvasFont(10, 'mono');
    line2 = fitTokensToWidth(ctx, badge.metrics, Math.max(60, maxW - padMetricX * 2));
    const w2 = ctx.measureText(line2).width + padMetricX * 2;
    ctx.font = canvasFont(10.5, 'mono');
    const w1 = padL + ctx.measureText(line1).width + padR;
    w = Math.min(maxW, Math.ceil(Math.max(w1, w2)));
  } else {
    line1 = truncateToWidth(ctx, badge.text, Math.max(60, maxW - padL - padR));
    w = Math.min(maxW, Math.ceil(padL + ctx.measureText(line1).width + padR));
  }

  ctx.fillStyle = 'rgba(8, 12, 20, 0.80)';
  ctx.strokeStyle =
    badge.tone === 'high'
      ? 'rgba(56, 189, 248, 0.38)'
      : badge.tone === 'mid'
        ? 'rgba(251, 191, 36, 0.36)'
        : 'rgba(148, 163, 184, 0.24)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
  ctx.fill();
  ctx.stroke();

  const row1Y = useStacked ? y + 11.5 : y + h / 2;
  ctx.fillStyle = badge.tone === 'high' ? '#34d399' : badge.tone === 'mid' ? '#fbbf24' : '#94a3b8';
  ctx.beginPath();
  ctx.arc(x + 10, row1Y, 3, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = canvasFont(10.5, 'mono');
  ctx.fillStyle = badge.tone === 'low' ? '#cbd5e1' : '#f1f5f9';
  ctx.fillText(line1, x + padL, row1Y + 0.5);

  if (useStacked && line2) {
    ctx.font = canvasFont(10, 'mono');
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(line2, x + padMetricX, y + 27.5);
  }

  // Minimalist pixel-only 6-DoF probe guidance copilot pill (EchoNavNet v5) directly below IA badge
  if (navPred) {
    const navH = 21;
    const navY = y + h + 5;
    if (navY + navH <= hud.sector.height - 10) {
      const navX = shiftForLeftRail(navY, navH);
      const navMaxW = checkBudget(navX, navY, navH);
      const targetTag = AI_VIEW_LABELS[navPred.targetView] ?? navPred.targetView.toUpperCase();
      const isOk = navPred.cue.axis === 'ok';
      const isAdjust = navPred.cue.axis === 'adjust';
      const isForeshortened = navPred.cue.axis === 'foreshortened';
      const rawText = isOk
        ? `✓ ${targetTag} · Plano óptimo`
        : isForeshortened
          ? `⚠ ${navPred.cue.label} · ${targetTag}`
          : `${navPred.cue.label} · ${targetTag}`;
      ctx.font = canvasFont(10, 'mono');
      const barSpace = isOk || isAdjust || isForeshortened ? 0 : 24;
      const textFitted = truncateToWidth(ctx, rawText, Math.max(60, navMaxW - 18 - barSpace));
      const navW = Math.min(navMaxW, Math.ceil(16 + ctx.measureText(textFitted).width + barSpace));

      ctx.fillStyle = 'rgba(8, 12, 20, 0.80)';
      ctx.strokeStyle = isOk
        ? 'rgba(52, 211, 153, 0.42)'
        : isAdjust || isForeshortened
          ? 'rgba(251, 191, 36, 0.38)'
          : 'rgba(56, 189, 248, 0.36)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (typeof ctx.roundRect === 'function') ctx.roundRect(navX, navY, navW, navH, 5);
      else ctx.rect(navX, navY, navW, navH);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isOk ? '#34d399' : isAdjust || isForeshortened ? '#fbbf24' : '#38bdf8';
      ctx.fillText(textFitted, navX + 8, navY + navH / 2 + 0.5);

      // Subtle 3-step distance indicator bar when a directional cue is active
      if (!isOk && !isAdjust && !isForeshortened && navW >= 80) {
        const bars = navPred.cue.magnitude01 >= 0.65 ? 3 : navPred.cue.magnitude01 >= 0.38 ? 2 : 1;
        const bx0 = navX + navW - 22;
        const by0 = navY + navH / 2 - 3;
        for (let bi = 0; bi < 3; bi++) {
          ctx.fillStyle = bi < bars ? '#38bdf8' : 'rgba(148, 163, 184, 0.25)';
          ctx.fillRect(bx0 + bi * 5, by0, 3.2, 6);
        }
      }
    }
  }
  ctx.restore();
}

/**
 * Draw real-time, strictly pixel-only MobileEchoUNet v3 multi-chamber contours & 14-view readout over the 2D sector.
 * Reads ONLY the rendered B-mode display canvas pixels (never `hud.structure` or simulator ground truth).
 */
export interface PlaxCaliperLabelBox {
  id: 'ivsd' | 'lvedd' | 'lvpwd' | 'lvot' | 'aoRoot';
  text: string;
  color: string;
  line: PlaxCaliperLine;
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Compute collision-free, sector-clamped micro-label positions for the 5 MobileEchoUNet v4 PLAX ASE
 * calipers (`SIV`, `VI`, `PP`, `TSVI`, `Ao`). Each pill is pushed off its own dashed caliper line,
 * keeps `TSVI` and `Ao` on opposite sides in both standard and `invertLR` orientations, clamps
 * strictly inside `sector`, and resolves any residual box overlaps deterministically.
 */
export function computePlaxCaliperLabelLayouts(
  kp: AiPlaxKeypoints,
  sector: Pick<SimOutput['sector'], 'x' | 'y' | 'width' | 'height'>,
  invertLR: boolean,
  measureWidth?: (text: string) => number,
): PlaxCaliperLabelBox[] {
  const estWidth = measureWidth ?? ((t: string) => t.length * 6.0);
  const h = 14;
  const padX = 4;
  const margin = 4;
  const minX = sector.x + margin;
  const maxX = sector.x + sector.width - margin;
  const minY = sector.y + margin;
  const maxY = sector.y + sector.height - margin;

  // Determine canonical horizontal separation between LVOT and Ao Root dynamically
  const lvotMidX = kp.lvot ? 0.5 * (kp.lvot.ax + kp.lvot.bx) : null;
  const aoMidX = kp.aoRoot ? 0.5 * (kp.aoRoot.ax + kp.aoRoot.bx) : null;
  const lvSign: -1 | 1 = invertLR ? 1 : -1; // toward LV apex (left in standard PLAX, right when flipped)
  const lvotSign: -1 | 1 =
    lvotMidX !== null && aoMidX !== null ? (lvotMidX <= aoMidX ? -1 : 1) : lvSign;
  const aoSign: -1 | 1 = (lvotSign === -1 ? 1 : -1);

  const specs: readonly {
    id: PlaxCaliperLabelBox['id'];
    line: PlaxCaliperLine | null;
    label: string;
    color: string;
    xDir: -1 | 1;
  }[] = [
    { id: 'ivsd', line: kp.ivsd, label: 'SIV', color: '#34d399', xDir: lvSign },
    { id: 'lvedd', line: kp.lvedd, label: 'VI', color: '#38bdf8', xDir: lvSign },
    { id: 'lvpwd', line: kp.lvpwd, label: 'PP', color: '#34d399', xDir: lvSign },
    { id: 'lvot', line: kp.lvot, label: 'TSVI', color: '#fbbf24', xDir: lvotSign },
    { id: 'aoRoot', line: kp.aoRoot, label: 'Ao', color: '#c084fc', xDir: aoSign },
  ];

  const boxes: PlaxCaliperLabelBox[] = [];
  for (const s of specs) {
    const ln = s.line;
    if (!ln) continue;
    const len = Math.hypot(ln.bx - ln.ax, ln.by - ln.ay);
    if (len < 3) continue;
    const text = `${s.label} ${Math.round(ln.cm * 10)}`;
    const w = Math.ceil(estWidth(text) + padX * 2);
    const mx = 0.5 * (ln.ax + ln.bx);
    const my = 0.5 * (ln.ay + ln.by);
    // Offset cleanly beside the caliper line (half box width + 8 px clearance so it never covers the line)
    const offset = w * 0.5 + 8;
    const cx = mx + s.xDir * offset;
    const x = Math.max(minX, Math.min(maxX - w, cx - w * 0.5));
    const y = Math.max(minY, Math.min(maxY - h, my - h * 0.5));
    boxes.push({ id: s.id, text, color: s.color, line: ln, x, y, w, h });
  }

  // Deterministic anti-overlap pass (handles tight PLAX frames where short calipers sit close together)
  const overlaps = (a: PlaxCaliperLabelBox, b: PlaxCaliperLabelBox) =>
    a.x < b.x + b.w + 2 && a.x + a.w + 2 > b.x && a.y < b.y + b.h + 2 && a.y + a.h + 2 > b.y;
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i]!;
        const b = boxes[j]!;
        if (!overlaps(a, b)) continue;
        // Prefer vertical separation when horizontally aligned, keeping strictly within sector bounds
        const pushDown = b.y >= a.y;
        const targetY = pushDown ? a.y + a.h + 3 : a.y - b.h - 3;
        if (targetY >= minY && targetY + b.h <= maxY) {
          b.y = targetY;
        } else {
          const altY = pushDown ? a.y - b.h - 3 : a.y + a.h + 3;
          b.y = Math.max(minY, Math.min(maxY - b.h, altY));
        }
      }
    }
  }
  return boxes;
}

/** Paint subtle, crisp pixel-only MobileEchoUNet v4 PLAX ASE calipers (SIV, VI, PP, TSVI, Ao) over the 2D sector. */
function drawPlaxKeypointsOverlay(
  ctx: CanvasRenderingContext2D,
  kp: AiPlaxKeypoints,
  sector: SimOutput['sector'],
): void {
  ctx.save();
  ctx.beginPath();
  ctx.rect(sector.x, sector.y, sector.width, sector.height);
  ctx.clip();
  ctx.font = canvasFont(9.5, 'mono');
  ctx.textBaseline = 'middle';

  const layouts = computePlaxCaliperLabelLayouts(kp, sector, Boolean(sector.invertLR), (t) => ctx.measureText(t).width);

  for (const it of layouts) {
    const ln = it.line;
    const dx = ln.bx - ln.ax;
    const dy = ln.by - ln.ay;
    const len = Math.hypot(dx, dy);
    const nx = -dy / len;
    const ny = dx / len;
    const tick = 4;

    ctx.strokeStyle = it.color;
    ctx.lineWidth = 1.45;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(ln.ax, ln.ay);
    ctx.lineTo(ln.bx, ln.by);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.moveTo(ln.ax - nx * tick, ln.ay - ny * tick);
    ctx.lineTo(ln.ax + nx * tick, ln.ay + ny * tick);
    ctx.moveTo(ln.bx - nx * tick, ln.by - ny * tick);
    ctx.lineTo(ln.bx + nx * tick, ln.by + ny * tick);
    ctx.stroke();

    ctx.fillStyle = it.color;
    ctx.beginPath();
    ctx.arc(ln.ax, ln.ay, 2.0, 0, Math.PI * 2);
    ctx.arc(ln.bx, ln.by, 2.0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = 'rgba(8, 12, 20, 0.80)';
    ctx.beginPath();
    if (typeof ctx.roundRect === 'function') ctx.roundRect(it.x, it.y, it.w, it.h, 3);
    else ctx.rect(it.x, it.y, it.w, it.h);
    ctx.fill();
    ctx.textAlign = 'center';
    ctx.fillStyle = it.color;
    ctx.fillText(it.text, it.x + it.w * 0.5, it.y + it.h * 0.5 + 0.5);
  }
  ctx.restore();
}

export function drawAiSegLayer(
  ctx: CanvasRenderingContext2D,
  sourceCanvas: HTMLCanvasElement | null,
  hud: SimOutput,
  st: SimStore,
  modality: ImagingModality,
): void {
  if (!imageAiSegOn(st)) {
    resetAiSegOverlay();
    return;
  }
  // Drop stale in-flight frames belonging to a previous case/session/anatomy before running neural inference
  if (
    hud.acquisition &&
    ((hud.acquisition.caseId !== undefined && hud.acquisition.caseId !== st.caseId) ||
      (hud.acquisition.sessionEpoch !== undefined && hud.acquisition.sessionEpoch !== st.sessionEpoch) ||
      (hud.acquisition.anatomy !== undefined && hud.acquisition.anatomy !== st.anatomy))
  ) {
    resetAiSegOverlay();
    return;
  }

  const acq = hud.frozen && hud.acquisition ? hud.acquisition : null;
  const settings = acq?.settings ?? st.settings;

  if (modality === 'color' || modality === 'cmm') {
    resetAiSegOverlay();
    const badge = formatAiReadout(null, null, modality, null);
    drawAiBadge(ctx, badge, hud, st.ui.minimal, settings);
    return;
  }

  const m = hud.sector;
  if (m.width < 32 || m.height < 32) return;
  const crop: SectorCropBox = sectorCropBox(m);
  const sectorCov = sectorVisibleFraction(m, crop);
  const geomKey = `${st.caseId}|${st.sessionEpoch}|${m.invertLR ? 1 : 0}|${modality}|${crop.sx},${crop.sy},${crop.sw},${crop.sh}|${m.pxPerCm.toFixed(2)}`;
  const frameKey = `${geomKey}|${hud.frameId}`;
  const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const geomChanged = geomKey !== aiState.lastGeomKey;
  const frameChanged = frameKey !== aiState.lastFrameKey;
  const paintedNewHud = hud !== aiState.lastHud;
  const shouldInfer =
    Boolean(sourceCanvas) &&
    sourceCanvas!.width >= crop.sx + crop.sw &&
    sourceCanvas!.height >= crop.sy + crop.sh &&
    (aiState.lastResult === null ||
      geomChanged ||
      (hud.frozen && (frameChanged || paintedNewHud)) ||
      (!hud.frozen && frameChanged && nowMs - aiState.lastRunMs >= LIVE_INFERENCE_INTERVAL_MS));

  const probe = acq?.probe ?? st.probe;
  const patient = acq?.patient ?? st.patient;
  // Exclude invertLR (mirror-invariant in v3) so flipping L/R while live or frozen preserves rolling EF/FAC;
  // include anatomy & patientKey so analytic/rodero or position/respiration changes reset trackers/biplane cleanly.
  const studyKey = `${st.caseId}|${st.sessionEpoch}|${st.anatomy}`;
  const baseCtxKey = `${studyKey}|${probeKey(probe)}|${patientKey(patient)}|${settings.depthCm}|${settings.sectorDeg}|${st.settings.zoom.toFixed(2)}|${modality}`;
  const bsaM2 = st.truth?.bsaM2 && st.truth.bsaM2 > 0 ? st.truth.bsaM2 : null;

  // Unconditionally drop navigation smoother state on freeze, modality switch, or glide even between inference ticks
  if (modality !== '2d' || hud.frozen || Boolean(st.presetAnim)) {
    aiState.lastNav = null;
    aiState.lastNavKey = '';
    aiState.navSmoother.reset();
  }

  if (shouldInfer && ensureCanvases()) {
    const inCtx = aiState.inCtx!;
    inCtx.imageSmoothingEnabled = true;
    inCtx.clearRect(0, 0, S, S);
    inCtx.drawImage(sourceCanvas!, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, S, S);
    const rgba = inCtx.getImageData(0, 0, S, S).data;
    const buf = aiState.inBuf;
    for (let i = 0; i < S * S; i++) {
      const o = i * 4;
      buf[i] = (0.299 * rgba[o]! + 0.587 * rgba[o + 1]! + 0.114 * rgba[o + 2]!) / 255;
    }
    const rawRes = segmentGrayscale128(buf, crop, m.pxPerCm, Boolean(m.invertLR), sectorCov, {
      apexX: (m.x ?? 0) + m.apexX,
      apexY: (m.y ?? 0) + m.apexY,
      depthCm: m.depthCm,
      pxPerCm: m.pxPerCm,
    });

    // Stationary-probe view-label debounce restricted strictly to mask/mode-compatible sibling pairs
    // ({a4c, a5c} and {psax-mv, psax-pm, psax-apex}); resets immediately on probe, patient, depth, zoom, or case change.
    let res = rawRes;
    if (hud.frozen || baseCtxKey !== aiState.stableViewCtxKey) {
      aiState.stableViewCtxKey = baseCtxKey;
      aiState.stableViewClass = rawRes.viewClass;
      aiState.pendingViewClass = null;
      aiState.pendingViewStreak = 0;
    } else if (aiState.stableViewClass && rawRes.viewClass !== aiState.stableViewClass) {
      if (rawRes.viewClass === aiState.pendingViewClass) {
        aiState.pendingViewStreak++;
      } else {
        aiState.pendingViewClass = rawRes.viewClass;
        aiState.pendingViewStreak = 1;
      }
      const sameApicalBi =
        (aiState.stableViewClass === 'a4c' && rawRes.viewClass === 'a5c') ||
        (aiState.stableViewClass === 'a5c' && rawRes.viewClass === 'a4c');
      const samePsax =
        aiSegModeForView(aiState.stableViewClass) === 'psax' && rawRes.segMode === 'psax';
      const compatibleDebounce = sameApicalBi || samePsax;
      const needed = sameApicalBi ? 3 : 2;
      if (!compatibleDebounce || aiState.pendingViewStreak >= needed) {
        aiState.stableViewClass = rawRes.viewClass;
        aiState.pendingViewClass = null;
        aiState.pendingViewStreak = 0;
      } else if (rawRes.segMode !== 'view-only') {
        res = { ...rawRes, viewClass: aiState.stableViewClass };
      }
    } else {
      aiState.pendingViewClass = null;
      aiState.pendingViewStreak = 0;
    }

    aiState.lastResult = res;
    aiState.lastContours = res.segMode === 'view-only' ? null : extractAiContours(res.mask, crop);
    aiState.lastHud = hud;
    aiState.lastGeomKey = geomKey;
    aiState.lastFrameKey = frameKey;
    aiState.lastRunMs = nowMs;

    // Track consecutive foreshortening confirmations (2 inferences in live mode)
    const fsThr =
      rawRes.viewClass === 'a5c' ? FORESHORTENING_WARN_A5C_DEG : FORESHORTENING_WARN_DEG;
    const isApicalFs =
      (rawRes.segMode === 'apical-bi' || rawRes.segMode === 'apical-lv') &&
      rawRes.foreshorteningDeg !== null &&
      rawRes.foreshorteningDeg >= fsThr;
    if (baseCtxKey !== aiState.foreshortenedCtxKey) {
      aiState.foreshortenedCtxKey = baseCtxKey;
      aiState.foreshortenedStreak = isApicalFs ? 1 : 0;
    } else if (!hud.frozen) {
      aiState.foreshortenedStreak = isApicalFs ? aiState.foreshortenedStreak + 1 : 0;
    }
    const foreshortenedConfirmed = hud.frozen ? isApicalFs : aiState.foreshortenedStreak >= 2;

    // Pixel-only 5-axis probe guidance copilot (EchoNavNet-Int8 v6 · 13/13 views): live 2D only, 180 ms cadence,
    // zero extra canvas readbacks (reuses aiState.inBuf -> navBuf96), strictly hidden when frozen,
    // gliding, or when acoustic image quality drops below threshold.
    const navTargetView = resolveNavTargetView(st.targetViewId, res);
    const navKey = navTargetView ? `${studyKey}|${navTargetView}` : '';
    const navCtxChanged = navKey !== aiState.lastNavKey;
    if (modality !== '2d' || hud.frozen || Boolean(st.presetAnim) || res.imageQuality01 < 0.28 || !navTargetView) {
      aiState.lastNav = null;
      aiState.lastNavKey = '';
      aiState.navSmoother.reset();
    } else if (navCtxChanged || nowMs - aiState.lastNavMs >= LIVE_NAV_INTERVAL_MS) {
      downsample128To96(buf, aiState.navBuf96);
      const rawNav = predictProbeNavigation(aiState.navBuf96, navTargetView, Boolean(m.invertLR));
      aiState.lastNav = aiState.navSmoother.update(navKey, rawNav);
      aiState.lastNavKey = navKey;
      aiState.lastNavMs = nowMs;
    }

    // Pixel-only PLAX TD / MS beat tracker (retains SIV/VI/PP/Ao at TD together + TSVI at MS independently)
    const plaxKey = `${baseCtxKey}|plax`;
    if (res.viewClass === 'plax' && res.viewConfidence >= 0.45 && res.plaxKeypoints) {
      aiState.lastPlaxBeat = hud.frozen
        ? aiState.plaxTracker.summary(plaxKey)
        : aiState.plaxTracker.push(plaxKey, hud.timeS, res.plaxKeypoints, res.systolicPhase01);
    } else if (!hud.frozen && res.viewClass !== 'plax') {
      aiState.lastPlaxBeat = null;
    }

    // Key LV beat tracker strictly on baseCtxKey so transient dips never wipe 2.4 s EF / ES LA history
    const beatVol =
      res.segMode === 'apical-bi' || res.segMode === 'apical-lv' ? res.lvVolumeMl : null;
    aiState.lastBeat = hud.frozen
      ? aiState.tracker.summary(baseCtxKey)
      : aiState.tracker.push(baseCtxKey, hud.timeS, beatVol, res.confidence, {
          lvSimpson: res.lvSimpson,
          laVolumeMl: res.laVolumeMl,
          laSimpson: res.laSimpson,
          laTruncated: res.laTruncated,
          raAreaCm2: res.raAreaCm2,
        });

    // Gate biplane recording on un-debounced rawRes.viewClass & non-foreshortened apex
    if (
      !hud.frozen &&
      !foreshortenedConfirmed &&
      rawRes.viewClass === res.viewClass &&
      (rawRes.viewClass === 'a4c' || rawRes.viewClass === 'a2c')
    ) {
      aiState.biplaneCache.record(
        studyKey,
        rawRes.viewClass,
        hud.timeS,
        aiState.lastBeat,
        rawRes.confidence,
        rawRes.foreshorteningDeg,
      );
    }

    // Key FAC tracker by baseCtxKey + mode (rv-focused vs psax), keeping active FAC key on transient view-only dips
    if (res.segMode === 'rv-focused' || res.segMode === 'psax') {
      const facKey = `${baseCtxKey}|${res.segMode}`;
      aiState.lastFacCtxKey = facKey;
      const facArea = res.segMode === 'rv-focused' ? res.rvAreaCm2 : res.lvAreaCm2;
      const facRa = res.segMode === 'rv-focused' ? res.raAreaCm2 : null;
      aiState.lastFac = hud.frozen
        ? aiState.facTracker.summary(facKey)
        : aiState.facTracker.push(facKey, hud.timeS, facArea, res.confidence, facRa);
    } else if (aiState.lastFacCtxKey.startsWith(`${baseCtxKey}|`)) {
      aiState.lastFac = hud.frozen
        ? aiState.facTracker.summary(aiState.lastFacCtxKey)
        : aiState.facTracker.push(aiState.lastFacCtxKey, hud.timeS, null, 0, null);
    } else {
      aiState.lastFacCtxKey = '';
      aiState.lastFac = null;
    }

    // Publish valid live snapshot for the 1-click "+ Informe" bridge (strictly excluded in exam, preset glide & anatomy mismatch)
    const frameAnatomy = hud.acquisition?.anatomy ?? st.anatomy;
    if (st.mode !== 'exam' && modality === '2d' && !st.presetAnim && frameAnatomy === st.anatomy) {
      const reportStudyKey = `${st.caseId}|${st.sessionEpoch}|${frameAnatomy}`;
      if (res.viewClass === 'plax' && res.viewConfidence >= 0.55) {
        clearLiveAiSnapshot('chambers');
        const pb = aiState.lastPlaxBeat;
        const kp = res.plaxKeypoints;
        // In live mode wait for TD beat lock before offering "+ Informe" so systolic/transition frames never overwrite TD
        if (pb || hud.frozen) {
          const ivsdCm = pb ? pb.ivsdCm : (kp?.ivsd?.cm ?? null);
          const lveddCm = pb ? pb.lveddCm : (kp?.lvedd?.cm ?? null);
          const lvpwdCm = pb ? pb.lvpwdCm : (kp?.lvpwd?.cm ?? null);
          const aoCm = pb ? pb.aoRootCm : (kp?.aoRoot?.cm ?? null);
          const lvotCm = pb ? pb.lvotCm : (kp?.lvot?.cm ?? null);
          if (ivsdCm !== null || lveddCm !== null || lvpwdCm !== null || aoCm !== null || lvotCm !== null) {
            publishLiveAiSnapshot({
              kind: 'plax',
              studyKey: reportStudyKey,
              sessionEpoch: st.sessionEpoch,
              phaseTag: pb?.phaseTag ?? 'live',
              ivsdMm: ivsdCm !== null ? Math.round(ivsdCm * 10) : null,
              lveddMm: lveddCm !== null ? Math.round(lveddCm * 10) : null,
              lvpwdMm: lvpwdCm !== null ? Math.round(lvpwdCm * 10) : null,
              aoRootMm: aoCm !== null ? Math.round(aoCm * 10) : null,
              lvotMm: lvotCm !== null ? Math.round(lvotCm * 10) : null,
              lvotPhaseTag: lvotCm !== null ? (pb?.lvotPhaseTag ?? 'live') : null,
              viewConfidence: Math.round(res.viewConfidence * 100) / 100,
              modelVersion: 'MobileEchoUNet v4.1',
              capturedAt: new Date().toISOString(),
            });
          } else {
            clearLiveAiSnapshot('plax');
          }
        } else {
          clearLiveAiSnapshot('plax');
        }
      } else if (res.segMode !== 'view-only' && res.confidence >= 0.55 && !foreshortenedConfirmed) {
        clearLiveAiSnapshot('plax');
        const bp = aiState.biplaneCache.get(studyKey, hud.timeS, bsaM2);
        const validBsa = bsaM2 !== null && Number.isFinite(bsaM2) && bsaM2 > 0.5 && bsaM2 < 3.5;
        const isBiView = res.viewClass === 'a4c' || res.viewClass === 'a2c';
        const useBi = isBiView && bp !== null;
        const efPct = useBi ? Math.round(bp!.efPct) : aiState.lastBeat ? Math.round(aiState.lastBeat.efPct) : null;
        const efKind: 'biplane' | 'single' | null =
          efPct !== null ? (useBi ? 'biplane' : 'single') : null;
        const laviMlM2 =
          !res.laTruncated && !aiState.lastBeat?.laTruncated
            ? useBi && bp!.laviMlM2 !== null
              ? Math.round(bp!.laviMlM2)
              : aiState.lastBeat?.esLaVolMl != null && validBsa
                ? Math.round(aiState.lastBeat.esLaVolMl / bsaM2!)
                : null
            : null;
        const laviKind: 'biplane' | 'single' | null =
          laviMlM2 !== null ? (useBi && bp!.laviMlM2 !== null ? 'biplane' : 'single') : null;
        const facPct = aiState.lastFac ? Math.round(aiState.lastFac.facPct) : null;
        // Phase-selected right-heart metrics strictly from beat trackers (ASE): ES peak RA area; ED RV area on RV-focused
        const raAreaCm2 = aiState.lastFac?.esRaAreaCm2 ?? aiState.lastBeat?.esRaAreaCm2 ?? null;
        const rvAreaCm2 = res.segMode === 'rv-focused' ? (aiState.lastFac?.edaCm2 ?? null) : null;
        if (efPct !== null || laviMlM2 !== null || facPct !== null || rvAreaCm2 !== null || raAreaCm2 !== null) {
          publishLiveAiSnapshot({
            kind: 'chambers',
            studyKey: reportStudyKey,
            sessionEpoch: st.sessionEpoch,
            viewLabel: AI_VIEW_LABELS[res.viewClass] ?? res.viewClass.toUpperCase(),
            efPct,
            efKind,
            edvMl: useBi ? Math.round(bp!.edvMl) : aiState.lastBeat ? Math.round(aiState.lastBeat.edvMl) : null,
            esvMl: useBi ? Math.round(bp!.esvMl) : aiState.lastBeat ? Math.round(aiState.lastBeat.esvMl) : null,
            laviMlM2,
            laviKind,
            laAreaCm2: res.laAreaCm2 !== null ? Math.round(res.laAreaCm2 * 10) / 10 : null,
            rvAreaCm2: rvAreaCm2 !== null ? Math.round(rvAreaCm2 * 10) / 10 : null,
            facPct,
            raAreaCm2: raAreaCm2 !== null ? Math.round(raAreaCm2 * 10) / 10 : null,
            confidence: Math.round(res.confidence * 100) / 100,
            modelVersion: 'MobileEchoUNet v4.1',
            capturedAt: new Date().toISOString(),
          });
        } else {
          clearLiveAiSnapshot('chambers');
        }
      } else {
        clearLiveAiSnapshot('seg');
      }
    } else if (st.presetAnim || st.mode === 'exam' || modality !== '2d') {
      clearLiveAiSnapshot('seg');
    }

    paintSoftFillToSurface(res.mask, aiState.outImg!);
    aiState.outCtx!.putImageData(aiState.outImg!, 0, 0);
  }

  const res = aiState.lastResult;
  const contours = aiState.lastContours;
  if (res && res.segMode !== 'view-only' && aiState.outCanvas && res.confidence >= 0.25) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.x, m.y, m.width, m.height);
    ctx.clip();
    const alpha =
      res.confidence >= 0.5
        ? 0.94
        : Math.max(0.22, 0.22 + 0.72 * ((res.confidence - 0.25) / 0.25));
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(aiState.outCanvas, res.crop.sx, res.crop.sy, res.crop.sw, res.crop.sh);
    if (contours) {
      strokeSmoothLoop(ctx, contours.lvEpi, 'rgba(52, 211, 153, 0.78)', 1.5, [5, 3]);
      strokeSmoothLoop(ctx, contours.raEndo, 'rgba(251, 113, 133, 0.86)', 1.6);
      strokeSmoothLoop(ctx, contours.rvEndo, 'rgba(167, 139, 250, 0.92)', 1.75);
      strokeSmoothLoop(ctx, contours.laEndo, 'rgba(251, 191, 36, 0.88)', 1.65);
      strokeSmoothLoop(ctx, contours.lvEndo, 'rgba(56, 189, 248, 0.96)', 1.9);
    }
    ctx.restore();
  } else if (
    res &&
    res.viewClass === 'plax' &&
    res.plaxKeypoints &&
    res.viewConfidence >= 0.45 &&
    res.crop.sx === crop.sx &&
    res.crop.sy === crop.sy &&
    res.crop.sw === crop.sw &&
    res.crop.sh === crop.sh
  ) {
    drawPlaxKeypointsOverlay(ctx, res.plaxKeypoints, m);
  }

  const beat = hud.frozen ? aiState.tracker.summary(baseCtxKey) : aiState.lastBeat;
  const plaxBeat = hud.frozen ? aiState.plaxTracker.summary(`${baseCtxKey}|plax`) : aiState.lastPlaxBeat;
  const facKey =
    res && (res.segMode === 'rv-focused' || res.segMode === 'psax')
      ? `${baseCtxKey}|${res.segMode}`
      : aiState.lastFacCtxKey.startsWith(`${baseCtxKey}|`)
        ? aiState.lastFacCtxKey
        : '';
  const fac = hud.frozen ? (facKey ? aiState.facTracker.summary(facKey) : null) : aiState.lastFac;
  const biplane = aiState.biplaneCache.get(studyKey, hud.timeS, bsaM2);
  const badge = formatAiReadout(res, beat, modality, fac, biplane, bsaM2, plaxBeat);
  const expectedNavTarget = resolveNavTargetView(st.targetViewId, res);
  const fsWarnConfirmed = aiState.foreshortenedStreak >= 2;
  let activeNav =
    modality === '2d' &&
    !hud.frozen &&
    !st.presetAnim &&
    expectedNavTarget !== null &&
    aiState.lastNav &&
    aiState.lastNavKey.startsWith(`${studyKey}|`) &&
    aiState.lastNav.targetView === expectedNavTarget
      ? aiState.lastNav
      : null;
  // Suppress "Plano óptimo" on foreshortened apical views and show "Ápex acortado" when no strong corrective axis dominates
  if (
    activeNav &&
    fsWarnConfirmed &&
    (activeNav.cue.axis === 'ok' || activeNav.cue.axis === 'adjust')
  ) {
    activeNav = {
      ...activeNav,
      cue: {
        axis: 'foreshortened',
        sign: 0,
        label: 'Ápex acortado',
        symbol: '⚠',
        magnitude01: 0.5,
      },
    };
  }
  drawAiBadge(ctx, badge, hud, st.ui.minimal, settings, activeNav);
}
