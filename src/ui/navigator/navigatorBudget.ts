import type { PatientState } from '@/simulator/anatomy/thoraxModel';

/**
 * Pure render-budget and invalidation helpers for the 3D torso navigator (`TorsoView`).
 * Keeps software-WebGL throttling, visibility gating, and selective store invalidation
 * decoupled from Three.js so they can be verified deterministically in Node unit tests.
 */

export const SOFTWARE_WEBGL_RE =
  /swiftshader|llvmpipe|softpipe|mesa offscreen|microsoft basic render|angle.*google.*swiftshader/i;

export function isSoftwareWebglRenderer(rendererName: string): boolean {
  return SOFTWARE_WEBGL_RE.test(rendererName);
}

/** Probe the active WebGL2 renderer string from an already-created context. */
export function isSoftwareWebglContext(gl: WebGLRenderingContext | WebGL2RenderingContext): boolean {
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const raw = ext
    ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)
    : gl.getParameter(gl.RENDERER);
  return isSoftwareWebglRenderer(String(raw ?? ''));
}

/**
 * The order the 16 heart phases are asked for, coarse to fine: end-diastole and end-systole first, then the widest
 * gaps, so the heart can beat (in a few steps) long before the last phase is built. Phase 0 stays first: the worker
 * extracts the thoracic aorta only with its first request.
 */
export const MESH_PHASE_ORDER: readonly number[] = [0, 5, 10, 2, 13, 7, 3, 12, 8, 15, 1, 11, 4, 14, 6, 9];

/** Filled phase slots the 3D heart needs before it beats, stepping between the nearest ones until the rest arrive. */
export const MIN_BEATING_PHASES = 4;

/** The slot of cycle phase `phase` (0–1) among `count` evenly spaced phase slots. */
export function phaseSlot(phase: number, count: number): number {
  return ((Math.round(phase * count) % count) + count) % count;
}

/** The filled slot nearest to `slot` around the cycle (on a tie the earlier one), or -1 when none is filled. */
export function nearestFilledSlot(slot: number, filled: readonly boolean[], count: number): number {
  for (let d = 0; d <= count / 2; d++) {
    const before = (((slot - d) % count) + count) % count;
    if (filled[before]) return before;
    const after = (slot + d) % count;
    if (filled[after]) return after;
  }
  return -1;
}

export interface NavigatorFrameBudgetInput {
  hidden: boolean;
  width: number;
  height: number;
  hasThorax: boolean;
  anatomy: boolean;
  dirty: boolean;
  /** The phase slot the heart would show now (the nearest filled one), and the one drawn last. */
  phaseIdx: number;
  shownPhaseIdx: number;
  /** Phase slots filled so far, now and at the last draw. */
  phasesReady: number;
  shownPhasesReady: number;
  totalPhases: number;
  nowMs: number;
  lastRenderAtMs: number;
  lastCostMs: number;
  softwareGl: boolean;
  /** True after a genuine canvas resize so the newly cleared WebGL framebuffer repaints immediately. */
  forceImmediate?: boolean;
}

export interface NavigatorFrameDecision {
  shouldRender: boolean;
  minIntervalMs: number;
  nextDirty: boolean;
}

/** Minimum ms between consecutive 3D navigator frames given recent render cost and backend. */
export function computeNavigatorMinIntervalMs(lastCostMs: number, softwareGl: boolean): number {
  if (softwareGl) return Math.max(350, Math.min(1200, lastCostMs * 5));
  return lastCostMs > 25 ? Math.min(500, lastCostMs * 4) : 0;
}

/**
 * Decide whether the 3D navigator should render on the current rAF tick.
 * - Never renders while the tab is hidden or the container is collapsed (`<= 0` px).
 * - Before `thorax` arrives, renders only when `dirty` (eliminates 60 Hz empty renders).
 * - Only marks phase updates dirty when heart anatomy is visible, enough mesh phases are loaded to beat
 *   (`MIN_BEATING_PHASES`, or all of them if fewer) and the slot shown actually changes.
 * - Never performs idle keepalive renders when nothing changed.
 */
export function shouldRenderNavigatorFrame(
  inp: NavigatorFrameBudgetInput,
): NavigatorFrameDecision {
  const minIntervalMs = computeNavigatorMinIntervalMs(inp.lastCostMs, inp.softwareGl);
  if (inp.hidden || inp.width <= 0 || inp.height <= 0) {
    return { shouldRender: false, minIntervalMs, nextDirty: inp.dirty };
  }
  let dirty = inp.dirty;
  if (inp.hasThorax) {
    const phasesChanged = inp.phasesReady !== inp.shownPhasesReady;
    const canBeat =
      inp.anatomy && inp.phasesReady >= Math.min(inp.totalPhases, MIN_BEATING_PHASES);
    if (phasesChanged || (canBeat && inp.phaseIdx !== inp.shownPhaseIdx)) {
      dirty = true;
    }
  }
  if (!dirty) {
    return { shouldRender: false, minIntervalMs, nextDirty: false };
  }
  const elapsed = inp.nowMs - inp.lastRenderAtMs;
  if (!inp.forceImmediate && inp.lastRenderAtMs > 0 && elapsed < minIntervalMs) {
    return { shouldRender: false, minIntervalMs, nextDirty: true };
  }
  return { shouldRender: true, minIntervalMs, nextDirty: false };
}

/** Minimal slice of `useSimStore` state that affects the 3D torso navigator. */
export interface NavigatorStoreSlice {
  probe: unknown;
  mode: unknown;
  frozen: boolean;
  patient?: { respiration: PatientState['respiration'] };
  settings: { depthCm: number; sectorDeg: number };
  reviewMarkers: unknown;
  reviewSelectedId: unknown;
  ui: {
    showSkeleton: boolean;
    navSkin: boolean;
    navHeart: boolean;
    navChambers: boolean;
    navValves: boolean;
    navVessels: boolean;
    navSegments: boolean;
    navWindows: boolean;
    navAxes: boolean;
    navCut: boolean;
    navCutMode?: 'off' | 'half' | 'slab';
    navSplit: boolean;
    navLabels: boolean;
    segmentModel: unknown;
    selectedSegment: unknown;
    reviewMode: boolean;
    /** «Ayudas de vista»: shows the intercostal tag beside the probe. */
    showHints: boolean;
  };
}

/** Returns true only when a navigator-visible store slice changed (ignores `fpsUi`, HUD counters, etc.). */
export function navigatorStoreChanged(
  prev: NavigatorStoreSlice,
  next: NavigatorStoreSlice,
): boolean {
  if (
    prev.probe !== next.probe ||
    prev.mode !== next.mode ||
    prev.frozen !== next.frozen ||
    prev.patient?.respiration !== next.patient?.respiration ||
    prev.settings.depthCm !== next.settings.depthCm ||
    prev.settings.sectorDeg !== next.settings.sectorDeg ||
    prev.reviewMarkers !== next.reviewMarkers ||
    prev.reviewSelectedId !== next.reviewSelectedId
  ) {
    return true;
  }
  const a = prev.ui;
  const b = next.ui;
  if (a === b) return false;
  return (
    a.showSkeleton !== b.showSkeleton ||
    a.navSkin !== b.navSkin ||
    a.navHeart !== b.navHeart ||
    a.navChambers !== b.navChambers ||
    a.navValves !== b.navValves ||
    a.navVessels !== b.navVessels ||
    a.navSegments !== b.navSegments ||
    a.navWindows !== b.navWindows ||
    a.navAxes !== b.navAxes ||
    a.navCut !== b.navCut ||
    a.navCutMode !== b.navCutMode ||
    a.navSplit !== b.navSplit ||
    a.navLabels !== b.navLabels ||
    a.segmentModel !== b.segmentModel ||
    a.selectedSegment !== b.selectedSegment ||
    a.reviewMode !== b.reviewMode ||
    a.showHints !== b.showHints
  );
}

/** Minimal slice of `useHudStore` that can invalidate the 3D navigator on frozen toggle or frozen cine scrub. */
export interface NavigatorHudSlice {
  hud: { frozen: boolean; frameId: number } | null;
}

/**
 * Returns true only when frozen state toggles or a new frozen cine frame arrives — zero extra redraws during live
 * playback (live heart motion is already driven by `shouldRenderNavigatorFrame` phase slots).
 */
export function navigatorHudChanged(
  prev: NavigatorHudSlice,
  next: NavigatorHudSlice,
): boolean {
  const prevFrozen = prev.hud?.frozen ?? false;
  const nextFrozen = next.hud?.frozen ?? false;
  if (nextFrozen !== prevFrozen) return true;
  return nextFrozen && next.hud?.frameId !== prev.hud?.frameId;
}

/**
 * The patient state the 3D scene is built for, which keys its rebuild. Free breathing keeps the expiratory anatomy
 * (`createThoraxModel` has no branch for it; only the inflows vary breath by breath), so it gets the expiratory scene
 * and switching between them no longer tears down and rebuilds the torso and the heart.
 */
export function navigatorScenePatient(p: PatientState): PatientState {
  return p.respiration === 'free-breathing' ? { ...p, respiration: 'expiration' } : p;
}
