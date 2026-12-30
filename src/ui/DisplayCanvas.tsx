import { frameBus } from '@/app/frameBus';
import { examClosed, modePolicy } from '@/app/modePolicy';
import type { LassoPoint } from '@/app/reviewRegion';
import {
  imageAiSegOn,
  imageSegmentsOn,
  imageStructureHoverOn,
  outlinedStructure,
  useSegmentHover,
  useSimStore,
  useStructureHover,
  type SimStore,
} from '@/app/store';
import { acquisitionLimits } from '@/simulator/core/acquisitionInput';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import {
  ammAngleFromDrag,
  ammEndpointsPx,
  hitTestAmmHandle,
  pixelToSectorCm,
  type AmmHandleId,
  type SectorPointCm,
} from '@/simulator/core/anatomicalMmode';
import type { SimOutput } from '@/simulator/core/protocol';
import { adaptSpectralWallFilterMps, type SpectralModality } from '@/simulator/doppler/spectral/spectralSettings';
import { reprojectGeometry } from '@/simulator/measurements/geometry';
import { hasCursorDepth, isStripModality } from '@/simulator/renderer/modality';
import { pixelToPolar, polarToPixel } from '@/simulator/renderer/scanConvert';
import type { ImagingModality } from '@/simulator/renderer/types';
import { paintedFrames } from '@/app/measurementEvidence';
import { useCallback, useEffect, useRef } from 'react';
import { cineOffsetAtX, cineOffsetOnEcg, ecgLayoutOf } from './ecgTrace';
import { ChamberPhaseBar } from './ChamberPhaseBar';
import { ImageHud } from './ImageHud';
import { SegmentImageToggle } from './SegmentImageToggle';
import { sampleIndexAt, segmentCss, segmentIdOf, segmentNames } from './segmentMap';
import { imageHoverAt } from './cutMap';
import { coverageText } from './segmentCoverage';
import {
  finalizePendingMeasurement,
  freeSlopePhtSpec,
  handleMeasurementToolClick,
  slopeSeedMeasurement,
  type PendingMeasurement,
} from './display/measurementTools';
import { ColorBoxNotice, useColorBoxFeedback } from './display/ColorBoxNotice';
import { FrozenMeasureStrip } from './display/FrozenMeasureStrip';
import {
  centerColorBoxAt,
  colorBoxHandleCursor,
  hitTestColorBoxHandle,
  moveColorBox,
  resizeColorBoxFromHandle,
  type ColorBoxHandleId,
} from './display/colorBoxHandles';
import {
  colorBaselineFromDrag,
  colorScaleFromDrag,
  dopplerScaleCursor,
  hitTestDopplerScaleControl,
  readHudTopClearY,
  spectralBaselineFromDrag,
  spectralScaleFromDrag,
  type ActiveDopplerControl,
  type DopplerScaleControlId,
  type DopplerScaleHit,
} from './display/dopplerScaleHandles';
import {
  deleteAutoVtiKnot, hitTestMeasurementVertex, insertAutoVtiKnot, recomputeEditedMeasurement,
  type MeasurementHandle, type RecomputeEditOptions,
} from './display/measurementEdit';
import { computeLivePreview } from './display/measurementPreview';
import { disposeAiStrainOverlayIfLoaded, resetAiSegOverlayIfLoaded } from './display/aiOverlayBridge';
import {
  disposeBottomLeftOverlayCache,
  drawOverlay,
  hitTestMeasurementChipDelete,
  registerOverlayRedraw,
  type MeasurementChipDeleteTarget,
} from './display/overlayDraw';
import { frameSizeForBox } from './display/frameSize';
import { bindCanvasProbe } from './display/bindCanvasProbe';
import { pendingAcquisitionKey, pendingStripPoints } from './display/measurementPlacement';
import { pendingSession } from './display/pendingSession';
import { isCompatMouseEvent, isTouchLikePointer, tapCount, touchHitRadiusPx } from './display/pointerInput';
import {
  commitReviewLasso,
  identifyReviewMarker,
  placeReviewMarker,
  reviewFieldsAt,
  reviewMarkerAt,
} from './display/reviewTools';

/**
 * Ultrasound display: draws the composite frame from the simulator and the overlays (depth scale,
 * orientation marker, focus, TGC curve, ECG, colour box, Doppler cursor/gate, calipers). Direct
 * manipulation of box/cursor/gate/calipers happens here (spec 29.3).
 */
export interface DisplayHandle {
  pushFrame: (out: SimOutput) => void;
}

/**
 * Reconciles pending in-progress measurement points against the current frame/tool context:
 * - Includes the stable seed measurement id when `activeTool === 'slope'` so deleting `mitral-e`
 *   or `ar-vmax` clears any ghost seed immediately, while Backspace keeps it dropped.
 * - Uses `!pending.captureStrip && (caliper || simpson)` for `pendingAcquisitionKey` so scrubbing
 *   2D cine frames never wipes an in-progress M-mode strip caliper, while preserving transitions
 *   between sector and strip on the same frame.
 */
export function syncPendingMeasurementContext(
  pending: PendingMeasurement,
  state: Pick<SimStore, 'caseId' | 'modality' | 'activeTool' | 'activeMeasurementId' | 'measurements'>,
  out: SimOutput,
): void {
  const slopeSeed =
    state.activeTool === 'slope'
      ? slopeSeedMeasurement(state.activeMeasurementId, state.measurements, out)
      : null;
  const baseContext = [
    state.caseId,
    state.modality,
    state.activeTool,
    state.activeMeasurementId ?? '',
    slopeSeed?.id ?? '',
  ].join('|');
  const isSectorPending =
    !pending.captureStrip && (state.activeTool === 'caliper' || state.activeTool === 'simpson' || state.activeTool === 'area');
  const context = `${baseContext}|${pendingAcquisitionKey(out, isSectorPending)}`;
  if (pending.context !== context) {
    if (
      state.activeTool === 'caliper' &&
      pending.points.length > 0 &&
      ((pending.captureStrip &&
        pending.context === `${baseContext}|${pendingAcquisitionKey(out, true)}`) ||
        (pending.captureSector &&
          !pending.captureStrip &&
          pending.context === `${baseContext}|${pendingAcquisitionKey(out, false)}`))
    ) {
      pending.context = context;
      return;
    }
    // TD E / PHT start at the peak already measured on this strip; Backspace drops it, and it does not come back
    // until the context changes
    pending.points = slopeSeed ? [slopeSeed.point] : [];
    pending.captureSector = undefined;
    pending.captureStrip = slopeSeed ? { ...out.strip } : undefined;
    pending.context = context;
  }
}

type Handle = Pick<MeasurementHandle, 'measurementId' | 'vertexIndex'>;

function canEditFrozen(st: SimStore, hud: SimOutput): boolean {
  return st.frozen && hud.frozen && st.activeTool === 'none' && !st.teachingPointerOn &&
    !st.ui.reviewMode && !examClosed(st);
}

function editOptions(st: SimStore, hud: SimOutput, shiftKey = false): RecomputeEditOptions {
  return {
    shiftKey,
    phaseMarks: hud.acquisition?.phaseMarks ?? st.phaseMarks,
    lvLengthCm: st.lvLengthCm,
    mapseCm: st.truth?.lv.mapseCm,
    color: hud.acquisition?.color ? resolveFrozenColorSettings(hud.acquisition.color, st.color) : st.color,
  };
}

export function DisplayCanvas(props: { onSize: (s: { width: number; height: number }) => void }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLCanvasElement>(null);
  const ovRef = useRef<HTMLCanvasElement>(null);
  const lastSizeRef = useRef<{ width: number; height: number } | null>(null);
  const pendingRef = useRef<PendingMeasurement>({ points: [] });
  /** Pointer coordinates over the canvas while a measurement tool is armed (ref-only: zero React re-renders). */
  const hoverPtRef = useRef<{ x: number; y: number } | null>(null);
  /** Hovered or dragged measurement caliper vertex on a frozen frame (ref-only: zero React re-renders). */
  const hoveredHandleRef = useRef<Handle | null>(null);
  const selectedKnotRef = useRef<Handle | null>(null);
  /** Hovered or dragged Color Doppler ROI corner handle (ref-only: zero React re-renders). */
  const hoveredColorHandleRef = useRef<ColorBoxHandleId | 'move' | null>(null);
  /** Hovered or dragged Adjustable Anatomical M-Mode (AMM) handle (ref-only). */
  const hoveredAmmHandleRef = useRef<AmmHandleId | null>(null);
  /** Hovered or dragged Doppler baseline / velocity scale control (ref-only). */
  const hoveredDopplerRef = useRef<DopplerScaleHit | null>(null);
  /** Cleanup closure for active window-level mouse listeners during edge-safe Doppler drags. */
  const cleanupWindowDragRef = useRef<(() => void) | null>(null);
  /** Screen-space hitboxes of the × delete buttons on visible measurement value chips. */
  const chipDeleteTargetsRef = useRef<MeasurementChipDeleteTarget[]>([]);
  /** Measurement id whose on-screen × delete button is currently hovered (ref-only). */
  const hoveredDeleteIdRef = useRef<string | null>(null);
  /** Ephemeral teaching arrow currently being dragged on a frozen frame (ref-only). */
  const arrowDraftRef = useRef<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const lastOutRef = useRef<SimOutput | null>(null);
  const probeRef = useRef<ReturnType<typeof bindCanvasProbe> | null>(null);
  /** the overlay redraw of the drawing effect, so tool clicks refresh the overlay without waiting for a frame */
  const redrawOverlayRef = useRef<() => void>(() => {});
  const dragRef = useRef<{
    kind:
      | 'box-move'
      | 'box-resize'
      | 'box-handle'
      | 'amm-rotate'
      | 'amm-move'
      | 'cursor'
      | 'marker'
      | 'cine'
      | 'lasso'
      | 'measure-vertex'
      | 'teach-arrow'
      | 'spectral-baseline'
      | 'spectral-scale'
      | 'color-baseline'
      | 'color-scale'
      | 'none';
    startX: number;
    startY: number;
    box?: { t0: number; t1: number; r0: number; r1: number };
    handleId?: ColorBoxHandleId;
    ammHandle?: 'p0' | 'p1';
    ammCenter?: SectorPointCm;
    dopplerStartScale?: number;
    dopplerStartBaseline?: number;
    dopplerBarSpanPx?: number;
    dopplerHorizontal?: boolean;
    dopplerModality?: ImagingModality;
    /** review marker being dragged (decision 135) and whether it has moved */
    markerId?: string;
    /** measurement vertex being dragged on a frozen image */
    measureId?: string;
    vertexIndex?: number;
    moved?: boolean;
  }>({ kind: 'none', startX: 0, startY: 0 });
  /** the lasso being drawn in review mode (decision 340), polar */
  const lassoRef = useRef<LassoPoint[]>([]);
  /** the finger or pen pressed on the image (pointer path), and when its last press or lift was handled */
  const touchPointerRef = useRef<number | null>(null);
  const lastTouchAtRef = useRef<number | null>(null);
  /** the last finger or pen tap (CSS px), for the double tap that finishes a trace */
  const lastTapRef = useRef<{ t: number; x: number; y: number } | null>(null);
  const reviewMode = useSimStore((s) => s.ui.reviewMode);
  const reviewTool = useSimStore((s) => s.ui.reviewTool);
  const frozen = useSimStore((s) => s.frozen);
  const armed = useSimStore((s) => s.activeTool !== 'none');
  const pointerOn = useSimStore((s) => s.teachingPointerOn);
  const segTipRef = useRef<HTMLDivElement>(null);
  const onSize = props.onSize;
  const { notice: colorNotice, inspect: inspectColorBox } = useColorBoxFeedback();

  function removeKnot(handle: Handle | null): boolean {
    const hud = lastOutRef.current;
    const st = useSimStore.getState();
    if (!handle || !hud || !canEditFrozen(st, hud) || dragRef.current.kind !== 'none') return false;
    const ms = st.measurements.find(m => m.id === handle.measurementId);
    if (!ms?.editKnots || ms.modality !== (hud.acquisition?.modality ?? st.modality)) return false;
    const edit = deleteAutoVtiKnot(ms, handle.vertexIndex, hud, editOptions(st, hud));
    if (!edit) return false;
    selectedKnotRef.current = hoveredHandleRef.current = null;
    st.updateMeasurement(ms.id, edit.patch, edit.linkedPeak);
    return true;
  }

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      // the frame keeps the box's proportions: the canvases stretch over the box, and must stretch alike in x and y
      const next = frameSizeForBox(r.width, r.height);
      const prev = lastSizeRef.current;
      if (prev && prev.width === next.width && prev.height === next.height) return;
      lastSizeRef.current = next;
      onSize(next);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [onSize]);

  // Imperative drawing: image on every frame, overlay on every frame and on relevant store changes.
  useEffect(() => {
    const hostEl = wrapRef.current;
    let cachedImgCanvas: HTMLCanvasElement | null = null;
    let cachedImgCtx: CanvasRenderingContext2D | null = null;
    const drawImage = (out: SimOutput) => {
      const canvas = imgRef.current;
      if (!canvas) return;
      if (canvas.width !== out.width || canvas.height !== out.height) {
        canvas.width = out.width;
        canvas.height = out.height;
      }
      if (cachedImgCanvas !== canvas) {
        cachedImgCanvas = canvas;
        cachedImgCtx = canvas.getContext('2d');
      }
      const ctx = cachedImgCtx;
      if (!ctx) return;
      if (out.bitmap) {
        // formed on the GPU (decision 54): a texture copy, then release the bitmap's GPU memory
        ctx.drawImage(out.bitmap, 0, 0);
        out.bitmap.close();
      } else
        ctx.putImageData(
          new ImageData(new Uint8ClampedArray(out.rgba), out.width, out.height),
          0,
          0,
        );
      paintedFrames.set(canvas, out);
      inspectColorBox(canvas, out);
    };
    const redrawOverlay = () => {
      const out = lastOutRef.current;
      const canvas = ovRef.current;
      if (!out || !canvas) return;
      const state = useSimStore.getState();
      // the ↔ of the ECG strip goes with the scrub: live again, a tool or review mode, before the pointer moves
      const keepColorCursor =
        !out.frozen &&
        state.modality === 'color' &&
        (hoveredColorHandleRef.current !== null ||
          dragRef.current.kind === 'box-handle' ||
          dragRef.current.kind === 'box-move');
      const keepAmmCursor =
        !out.frozen &&
        state.modality === 'm-mode' &&
        state.anatomicalMmode.enabled &&
        (hoveredAmmHandleRef.current !== null ||
          dragRef.current.kind === 'amm-rotate' ||
          dragRef.current.kind === 'amm-move');
      const keepDopplerCursor =
        state.activeTool === 'none' &&
        !state.ui.reviewMode &&
        !examClosed(state) &&
        !(out.frozen && state.teachingPointerOn) &&
        (hoveredDopplerRef.current !== null ||
          dragRef.current.kind === 'spectral-baseline' ||
          dragRef.current.kind === 'spectral-scale' ||
          dragRef.current.kind === 'color-baseline' ||
          dragRef.current.kind === 'color-scale');
      const keepDeleteCursor =
        hoveredDeleteIdRef.current !== null &&
        !state.ui.reviewMode &&
        !examClosed(state) &&
        pendingRef.current.points.length === 0;
      if (
        canvas.style.cursor &&
        !keepDeleteCursor &&
        (state.activeTool !== 'none' ||
          state.ui.reviewMode ||
          state.teachingPointerOn ||
          (!out.frozen && !keepColorCursor && !keepAmmCursor && !keepDopplerCursor))
      )
        canvas.style.cursor = '';
      const pending = pendingRef.current;
      syncPendingMeasurementContext(pending, state, out);
      pendingSession.setCount(pending.points.length);
      const pendingReproj = pending.captureStrip
        ? pendingStripPoints(pending.points, pending.captureStrip, out.strip)
        : reprojectGeometry(pending.points, pending.captureSector, out.sector);
      // the free slope reads as the PHT it will be stored as, so the number under the cursor does not change on the click
      const previewSpecId = state.activeMeasurementId ?? (state.activeTool === 'slope'
        ? (freeSlopePhtSpec(out, out.acquisition?.modality ?? state.modality, modePolicy(state.mode).showViewFeedback)?.id ?? null)
        : null);
      const livePreview = computeLivePreview(
        state.activeTool,
        previewSpecId,
        pendingReproj,
        hoverPtRef.current,
        out,
        state.modality,
        state,
      );
      const focus = hoveredHandleRef.current ?? selectedKnotRef.current;
      const activeHandle = canEditFrozen(state, out)
          ? dragRef.current.kind === 'measure-vertex' &&
            dragRef.current.measureId !== undefined &&
            dragRef.current.vertexIndex !== undefined
            ? {
                measurementId: dragRef.current.measureId,
                vertexIndex: dragRef.current.vertexIndex,
                dragging: true,
              }
            : focus
              ? { ...focus, dragging: false }
              : null
          : null;
      const activeColorHover =
        !out.frozen && state.modality === 'color' && state.activeTool === 'none' && !state.ui.reviewMode
          ? dragRef.current.kind === 'box-handle' && dragRef.current.handleId
            ? dragRef.current.handleId
            : dragRef.current.kind === 'box-move'
              ? 'move'
              : hoveredColorHandleRef.current
          : null;
      const activeAmmHover: AmmHandleId | null =
        !out.frozen &&
        state.modality === 'm-mode' &&
        state.anatomicalMmode.enabled &&
        state.activeTool === 'none' &&
        !state.ui.reviewMode
          ? dragRef.current.kind === 'amm-rotate' && dragRef.current.ammHandle
            ? dragRef.current.ammHandle
            : dragRef.current.kind === 'amm-move'
              ? 'center'
              : hoveredAmmHandleRef.current
          : null;
      const canInteractDoppler =
        state.activeTool === 'none' &&
        !state.ui.reviewMode &&
        !examClosed(state) &&
        !(out.frozen && state.teachingPointerOn);
      const dragKind = dragRef.current.kind;
      const activeDopplerControl: ActiveDopplerControl | null = !canInteractDoppler
        ? null
        : dragKind === 'spectral-baseline' ||
            dragKind === 'spectral-scale' ||
            dragKind === 'color-baseline' ||
            dragKind === 'color-scale'
          ? { id: dragKind, dragging: true }
          : hoveredDopplerRef.current
            ? { id: hoveredDopplerRef.current.id, dragging: false }
            : null;
      drawOverlay(
        canvas,
        out,
        state,
        pendingReproj,
        lassoRef.current.map((q) => polarToPixel(out.sector, q.rCm, q.thetaRad)),
        livePreview,
        activeHandle,
        activeColorHover,
        arrowDraftRef.current,
        hoveredDeleteIdRef.current,
        chipDeleteTargetsRef.current,
        activeAmmHover,
        activeDopplerControl,
        imgRef.current,
        probeRef.current?.pill,
      );
    };
    if (ovRef.current) {
      probeRef.current = bindCanvasProbe(
        ovRef.current,
        () => !lastOutRef.current || touchPointerRef.current !== null || dragRef.current.kind !== 'none',
        () => pendingRef.current.points.length,
        redrawOverlay,
      );
    }
    const unsubFrame = frameBus.subscribe((out) => {
      const t0 = performance.now();
      drawImage(out);
      const t1 = performance.now();
      frameBus.latest = null;
      frameBus.recycle(out.rgba);
      lastOutRef.current = out;
      redrawOverlay();
      frameBus.diag.drawMs = t1 - t0;
      frameBus.diag.overlayMs = performance.now() - t1;
      frameBus.diag.frames++;
    });
    redrawOverlayRef.current = redrawOverlay;
    const unregisterRedraw = registerOverlayRedraw(redrawOverlay);
    pendingSession.register({
      deleteKnot: () => removeKnot(hoveredHandleRef.current ?? selectedKnotRef.current),
      undo: () => {
        if (pendingRef.current.points.length > 0) {
          pendingRef.current.points.pop();
          pendingSession.setCount(pendingRef.current.points.length);
          redrawOverlay();
        }
      },
      finish: () => {
        const out = lastOutRef.current;
        if (!out) return;
        finalizePendingMeasurement(out, pendingRef.current, redrawOverlay);
        pendingSession.setCount(pendingRef.current.points.length);
      },
    });
    const unsubStore = useSimStore.subscribe((next, prev) => {
      if (next.frozen !== prev.frozen || next.modality !== prev.modality || next.activeTool !== prev.activeTool ||
          next.examFinished !== prev.examFinished || next.sessionEpoch !== prev.sessionEpoch ||
          next.ui.reviewMode !== prev.ui.reviewMode || next.teachingPointerOn !== prev.teachingPointerOn) {
        selectedKnotRef.current = hoveredHandleRef.current = null;
        if (dragRef.current.kind === 'measure-vertex') dragRef.current = { kind: 'none', startX: 0, startY: 0 };
      }
      // a tool armed, the segment layer on or the map hidden: the map no longer names what the pointer is on
      if (!imageStructureHoverOn(next, false)) useStructureHover.getState().setHover(null, 'image');
      if (
        next.mode === prev.mode &&
        next.examFinished === prev.examFinished &&
        next.caseId === prev.caseId &&
        next.modality === prev.modality &&
        next.frozen === prev.frozen &&
        next.cineOffset === prev.cineOffset &&
        next.settings === prev.settings &&
        next.color === prev.color &&
        next.spectral === prev.spectral &&
        next.cursorThetaRad === prev.cursorThetaRad &&
        next.gateDepthCm === prev.gateDepthCm &&
        next.anatomicalMmode === prev.anatomicalMmode &&
        next.activeTool === prev.activeTool &&
        next.activeMeasurementId === prev.activeMeasurementId &&
        next.measurements === prev.measurements &&
        next.reviewMarkers === prev.reviewMarkers &&
        next.reviewSelectedId === prev.reviewSelectedId &&
        next.teachingPointerOn === prev.teachingPointerOn &&
        next.teachingArrows === prev.teachingArrows &&
        next.ui === prev.ui
      ) {
        return;
      }
      redrawOverlay();
      // While frozen, DOM toggles that change .img-seg height (.hud-tl / 17-16 model pill) commit on the next frame
      if (
        next.frozen &&
        imageAiSegOn(next) &&
        (next.ui.minimal !== prev.ui.minimal || next.ui.imageSegments !== prev.ui.imageSegments)
      ) {
        requestAnimationFrame(redrawOverlay);
      }
    });
    // the segment under the pointer in another view (cut map, 3D heart, polar map) is highlighted here too
    const unsubHover = useSegmentHover.subscribe(redrawOverlay);
    // the structure under the pointer on the cut map is outlined here (decision 202); pointing at the image itself
    // only lights the map, so its changes do not redraw the overlay
    const unsubStructHover = useStructureHover.subscribe((next, prev) => {
      if (outlinedStructure(next) !== outlinedStructure(prev)) redrawOverlay();
    });
    return () => {
      probeRef.current?.dispose();
      probeRef.current = null;
      cleanupWindowDragRef.current?.();
      cleanupWindowDragRef.current = null;
      disposeBottomLeftOverlayCache(hostEl);
      resetAiSegOverlayIfLoaded();
      disposeAiStrainOverlayIfLoaded();
      pendingSession.register(null);
      pendingSession.setCount(0);
      unsubFrame();
      unsubStore();
      unsubHover();
      unsubStructHover();
      unregisterRedraw();
      useStructureHover.getState().setHover(null, 'image');
    };
  }, []);

  const toLocal = useCallback((e: React.MouseEvent): { x: number; y: number } => {
    const r = ovRef.current!.getBoundingClientRect();
    const out = lastOutRef.current;
    const sx = (out?.width ?? r.width) / r.width;
    const sy = (out?.height ?? r.height) / r.height;
    // a captured touch drag keeps reporting past the canvas edge; a mouse drag ends on mouseleave, so this is a no-op
    // for it
    const x = Math.max(0, Math.min(r.width, e.clientX - r.left));
    const y = Math.max(0, Math.min(r.height, e.clientY - r.top));
    return { x: x * sx, y: y * sy };
  }, []);

  const toLocalUnclamped = useCallback(
    (clientX: number, clientY: number): { x: number; y: number } => {
      const r = ovRef.current!.getBoundingClientRect();
      const out = lastOutRef.current;
      const sx = (out?.width ?? r.width) / (r.width || 1);
      const sy = (out?.height ?? r.height) / (r.height || 1);
      return { x: (clientX - r.left) * sx, y: (clientY - r.top) * sy };
    },
    [],
  );

  const isDopplerDragKind = (kind: string): kind is DopplerScaleControlId =>
    kind === 'spectral-baseline' ||
    kind === 'spectral-scale' ||
    kind === 'color-baseline' ||
    kind === 'color-scale';

  const setDopplerHover = (next: DopplerScaleHit | null) => {
    const prev = hoveredDopplerRef.current;
    const changed =
      (next?.id ?? null) !== (prev?.id ?? null) ||
      Boolean(next?.horizontal) !== Boolean(prev?.horizontal);
    hoveredDopplerRef.current = next;
    if (changed) redrawOverlayRef.current();
  };

  const stopWindowDopplerDrag = () => {
    cleanupWindowDragRef.current?.();
    cleanupWindowDragRef.current = null;
  };

  const applyDopplerDrag = (p: { x: number; y: number }) => {
    const hud = lastOutRef.current;
    const d = dragRef.current;
    if (!hud || !isDopplerDragKind(d.kind)) return;
    const st = useSimStore.getState();
    if (examClosed(st)) return;
    const dx = p.x - d.startX;
    const dy = p.y - d.startY;
    const startScale = d.dopplerStartScale ?? 1;
    const startBaseline = d.dopplerStartBaseline ?? 0;

    if (d.kind === 'spectral-baseline') {
      if (hud.frozen) return;
      const mod = (d.dopplerModality ?? st.modality) as SpectralModality;
      const nextBase = spectralBaselineFromDrag(
        mod,
        startBaseline,
        dy,
        hud.strip.height,
        startScale,
      );
      if (nextBase !== st.spectral.baselineShiftMps) {
        st.setSpectral({ baselineShiftMps: nextBase });
      }
      return;
    }

    if (d.kind === 'spectral-scale') {
      if (hud.frozen) return;
      const mod = (d.dopplerModality ?? st.modality) as SpectralModality;
      const limits = acquisitionLimits(st);
      const next = spectralScaleFromDrag(
        mod,
        startScale,
        startBaseline,
        dy,
        limits.spectral.maxScaleMps,
        Boolean(st.spectral.hprf),
      );
      if (
        next.scaleMps !== st.spectral.scaleMps ||
        next.baselineShiftMps !== st.spectral.baselineShiftMps
      ) {
        const wf = adaptSpectralWallFilterMps(
          mod,
          next.scaleMps,
          st.spectral.wallFilterMps,
          st.spectral.scaleMps,
        );
        st.setSpectral(wf !== st.spectral.wallFilterMps ? { ...next, wallFilterMps: wf } : next);
      }
      return;
    }

    if (d.kind === 'color-baseline') {
      const horizontal = Boolean(d.dopplerHorizontal);
      const nextBase = colorBaselineFromDrag(
        startBaseline,
        horizontal ? dx : dy,
        d.dopplerBarSpanPx ?? 100,
        startScale,
        horizontal,
      );
      if (nextBase !== st.color.baselineShiftMps) {
        st.setColor({ baselineShiftMps: nextBase });
      }
      return;
    }

    if (d.kind === 'color-scale') {
      if (hud.frozen) return;
      const horizontal = Boolean(d.dopplerHorizontal);
      const limits = acquisitionLimits(st);
      const next = colorScaleFromDrag(
        startScale,
        startBaseline,
        horizontal ? dx : dy,
        limits.color.maxScaleMps,
        horizontal,
      );
      if (
        next.scaleMps !== st.color.scaleMps ||
        next.baselineShiftMps !== st.color.baselineShiftMps
      ) {
        st.setColor(next);
      }
    }
  };

  const startWindowDopplerDrag = () => {
    stopWindowDopplerDrag();
    const onWinMove = (ev: MouseEvent) => {
      if (isCompatMouseEvent(performance.now(), lastTouchAtRef.current)) return;
      if (!ovRef.current) return;
      applyDopplerDrag(toLocalUnclamped(ev.clientX, ev.clientY));
    };
    const onWinUp = (ev: MouseEvent) => {
      stopWindowDopplerDrag();
      const r = ovRef.current?.getBoundingClientRect();
      const outside =
        !r ||
        ev.clientX < r.left ||
        ev.clientX > r.right ||
        ev.clientY < r.top ||
        ev.clientY > r.bottom;
      if (outside) {
        hoveredDopplerRef.current = null;
        if (ovRef.current) ovRef.current.style.cursor = '';
      }
      onMouseUp();
    };
    window.addEventListener('mousemove', onWinMove);
    window.addEventListener('mouseup', onWinUp);
    cleanupWindowDragRef.current = () => {
      window.removeEventListener('mousemove', onWinMove);
      window.removeEventListener('mouseup', onWinUp);
    };
  };

  /**
   * A press on the image. `detail` is the click count (2 finishes a trace: a mouse double click or a finger double tap);
   * `hitRadiusPx` widens the caliper-vertex and colour-box grab for a finger.
   */
  const onPress = (e: React.MouseEvent, detail: number, hitRadiusPx?: number) => {
    const hud = lastOutRef.current;
    if (!hud) return;
    const p = toLocal(e);
    const st = useSimStore.getState();
    const m = hud.sector;
    const inSector = p.y < m.height;
    // review mode (decision 134): a plain click marks the image, a click on a marker selects it and drags it
    // (decision 135); Shift keeps the ordinary behaviour
    if (st.ui.reviewMode && st.activeTool === 'none' && !e.shiftKey) {
      const hit = reviewMarkerAt(p, hud, st.reviewMarkers);
      if (hit) {
        st.selectReviewMarker(hit.id);
        // a lasso keeps its outline where it was drawn: its number selects it, it does not drag
        if (!hit.lasso)
          dragRef.current = {
            kind: 'marker',
            startX: p.x,
            startY: p.y,
            markerId: hit.id,
            moved: false,
          };
      } else if (st.ui.reviewTool === 'lasso' && inSector) {
        // the pencil (decision 340): press, draw the outline, release to close it
        lassoRef.current = [pixelToPolar(m, p.x, p.y)];
        dragRef.current = { kind: 'lasso', startX: p.x, startY: p.y };
      } else {
        // Alt+click with a marker selected, or the armed «+ secundario», links the new point to that primary
        const sel = st.reviewMarkers.find((x) => x.id === st.reviewSelectedId);
        const parent = st.reviewLinkParentId ?? (e.altKey && sel ? (sel.parentId ?? sel.id) : null);
        placeReviewMarker(p, hud, imgRef.current, parent);
      }
      return;
    }
    if (selectedKnotRef.current) {
      selectedKnotRef.current = null;
      redrawOverlayRef.current();
    }
    // Clicking the × button on any saved measurement value chip deletes it immediately
    if (!st.ui.reviewMode && !examClosed(st) && pendingRef.current.points.length === 0) {
      const deleteId = hitTestMeasurementChipDelete(p, chipDeleteTargetsRef.current);
      if (deleteId) {
        hoveredDeleteIdRef.current = null;
        if (hoveredHandleRef.current?.measurementId === deleteId) hoveredHandleRef.current = null;
        if (ovRef.current) ovRef.current.style.cursor = '';
        st.removeMeasurement(deleteId);
        return;
      }
    }
    if (st.activeTool !== 'none') {
      handleMeasurementToolClick(p, detail, hud, pendingRef.current, () =>
        redrawOverlayRef.current(),
      );
      pendingSession.setCount(pendingRef.current.points.length);
      return;
    }
    // frozen teaching pointer: drag anywhere on the sector or strip to draw an ephemeral callout arrow
    if (hud.frozen && st.teachingPointerOn && !examClosed(st) && st.mode !== 'exam') {
      arrowDraftRef.current = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
      dragRef.current = { kind: 'teach-arrow', startX: p.x, startY: p.y };
      redrawOverlayRef.current();
      return;
    }
    // frozen, dragging any caliper/velocity/time/manual-contour vertex edits the measurement live
    if (canEditFrozen(st, hud)) {
      const handle = hitTestMeasurementVertex(p, st.measurements, hud, st.modality, hitRadiusPx);
      if (detail === 2 && !handle && hud.strip.kind === 'spectral' && p.y >= hud.strip.y) {
        for (let i = st.measurements.length - 1; i >= 0; i--) {
          const ms = st.measurements[i]!;
          if (!ms.editKnots || ms.modality !== (hud.acquisition?.modality ?? st.modality)) continue;
          const edit = insertAutoVtiKnot(ms, p, hud, editOptions(st, hud));
          if (!edit) continue;
          selectedKnotRef.current = hoveredHandleRef.current = { measurementId: ms.id, vertexIndex: edit.vertexIndex };
          st.updateMeasurement(ms.id, edit.patch, edit.linkedPeak);
          return;
        }
      }
      if (handle) {
        if (st.measurements.some(m => m.id === handle.measurementId && m.editKnots)) selectedKnotRef.current = handle;
        dragRef.current = {
          kind: 'measure-vertex',
          startX: p.x,
          startY: p.y,
          measureId: handle.measurementId,
          vertexIndex: handle.vertexIndex,
        };
        hoveredHandleRef.current = {
          measurementId: handle.measurementId,
          vertexIndex: handle.vertexIndex,
        };
        if (ovRef.current) ovRef.current.style.cursor = 'grabbing';
        redrawOverlayRef.current();
        return;
      }
    }
    // frozen, a press on the ECG strip picks the cine frame at that instant and a drag scrubs (decision 190)
    const cineOffset = cineOffsetOnEcg(p, hud, st);
    if (cineOffset !== null) {
      st.setCineOffset(cineOffset);
      dragRef.current = { kind: 'cine', startX: p.x, startY: p.y };
      return;
    }
    // Direct drag of Doppler zero baseline & velocity scale (Spectral strip and Color/CMM bar)
    if (!examClosed(st)) {
      const dopplerHit = hitTestDopplerScaleControl(
        p,
        hud,
        st.modality,
        st.color,
        readHudTopClearY(ovRef.current),
        hitRadiusPx,
      );
      if (dopplerHit) {
        if (detail === 2 && dopplerHit.id === 'spectral-baseline') {
          st.setSpectral({ baselineShiftMps: 0 });
          return;
        }
        if (detail === 2 && dopplerHit.id === 'color-baseline') {
          st.setColor({ baselineShiftMps: 0 });
          return;
        }
        const acq = hud.frozen && hud.acquisition ? hud.acquisition : null;
        const resolvedColor = acq ? resolveFrozenColorSettings(acq.color, st.color) : st.color;
        const resolvedModality = acq ? acq.modality : st.modality;
        const isColorCtrl =
          dopplerHit.id === 'color-baseline' || dopplerHit.id === 'color-scale';
        const barSpanPx = dopplerHit.bar
          ? dopplerHit.horizontal
            ? dopplerHit.bar.bw
            : dopplerHit.bar.bh
          : 100;
        dragRef.current = {
          kind: dopplerHit.id,
          startX: p.x,
          startY: p.y,
          dopplerStartScale: isColorCtrl ? resolvedColor.scaleMps : st.spectral.scaleMps,
          dopplerStartBaseline: isColorCtrl
            ? resolvedColor.baselineShiftMps
            : st.spectral.baselineShiftMps,
          dopplerBarSpanPx: barSpanPx,
          dopplerHorizontal: dopplerHit.horizontal,
          dopplerModality: resolvedModality,
        };
        hoveredDopplerRef.current = dopplerHit;
        if (hoveredColorHandleRef.current !== null) hoveredColorHandleRef.current = null;
        if (ovRef.current) ovRef.current.style.cursor = dopplerScaleCursor(dopplerHit);
        if (touchPointerRef.current === null) startWindowDopplerDrag();
        redrawOverlayRef.current();
        return;
      }
    }
    if (!hud.frozen && st.modality === 'color' && inSector) {
      const { rCm, thetaRad } = pixelToPolar(m, p.x, p.y);
      const c = st.color;
      const box = { t0: c.boxThetaMinRad, t1: c.boxThetaMaxRad, r0: c.boxRMinCm, r1: c.boxRMaxCm };
      const corner = hitTestColorBoxHandle(p, m, box, hitRadiusPx);
      if (corner) {
        dragRef.current = {
          kind: 'box-handle',
          handleId: corner,
          startX: p.x,
          startY: p.y,
          box,
        };
        hoveredColorHandleRef.current = corner;
        if (ovRef.current) ovRef.current.style.cursor = colorBoxHandleCursor(corner, m.invertLR);
        redrawOverlayRef.current();
        return;
      }
      const inside =
        rCm >= c.boxRMinCm &&
        rCm <= c.boxRMaxCm &&
        thetaRad >= c.boxThetaMinRad &&
        thetaRad <= c.boxThetaMaxRad;
      dragRef.current = {
        kind: inside && !e.shiftKey ? 'box-move' : 'box-resize',
        startX: p.x,
        startY: p.y,
        box,
      };
      if (!inside && !e.shiftKey) {
        // start a new box centred on the click, clamped cleanly inside the sector
        st.setColor(centerColorBoxAt({ rCm, thetaRad }, 0.25, 3, m));
        dragRef.current.kind = 'none';
      }
      return;
    }
    if (!hud.frozen && st.modality === 'm-mode' && st.anatomicalMmode.enabled && inSector) {
      const hit = hitTestAmmHandle(p, m, st.anatomicalMmode, hitRadiusPx);
      const { resolved } = ammEndpointsPx(m, st.anatomicalMmode);
      if (hit === 'p0' || hit === 'p1') {
        dragRef.current = {
          kind: 'amm-rotate',
          startX: p.x,
          startY: p.y,
          ammHandle: hit,
          ammCenter: resolved.center,
        };
        hoveredAmmHandleRef.current = hit;
        if (ovRef.current) ovRef.current.style.cursor = 'grabbing';
        redrawOverlayRef.current();
        return;
      }
      if (hit === 'center' || hit === 'body') {
        dragRef.current = {
          kind: 'amm-move',
          startX: p.x,
          startY: p.y,
          ammCenter: resolved.center,
        };
        hoveredAmmHandleRef.current = hit;
        if (ovRef.current) ovRef.current.style.cursor = 'grabbing';
        redrawOverlayRef.current();
        return;
      }
      const cm = pixelToSectorCm(m, p.x, p.y);
      st.setAnatomicalMmode({ xCm: cm.xCm, yCm: cm.yCm });
      const clampedAmm = useSimStore.getState().anatomicalMmode;
      dragRef.current = {
        kind: 'amm-move',
        startX: p.x,
        startY: p.y,
        ammCenter: { xCm: clampedAmm.xCm, yCm: clampedAmm.yCm },
      };
      return;
    }
    if (!hud.frozen && isStripModality(st.modality) && inSector) {
      const { rCm, thetaRad } = pixelToPolar(m, p.x, p.y);
      st.setCursor(
        Math.max(-m.sectorRad / 2, Math.min(m.sectorRad / 2, thetaRad)),
        hasCursorDepth(st.modality) ? Math.max(1, Math.min(m.depthCm - 0.5, rCm)) : undefined,
      );
      dragRef.current = { kind: 'cursor', startX: p.x, startY: p.y };
      return;
    }
    // A live mouse click is resolved on release, against the segment on the frame that was pressed.
    if (st.modality === '2d' && inSector) {
      const k = sampleIndexAt(hud.polar, m, p.x, p.y);
      if (k < 0) return;
      const segment = !imageSegmentsOn(st) ? null :
        hud.segment.length === hud.polar.lines * hud.polar.samples
          ? segmentIdOf(hud.segment[k] ?? 0, st.ui.segmentModel) : 0;
      if (!st.frozen && touchPointerRef.current === null) {
        if (!hud.frozen && probeRef.current?.press(e.nativeEvent, true, segment)) clearHover();
      } else if (segment) st.setUi({ selectedSegment: segment });
    }
  };

  /** Name of the LV segment under the pointer, when the image shows the segments (decision 153). */
  const updateSegmentTip = (e: React.MouseEvent | null) => {
    const tip = segTipRef.current;
    const hud = lastOutRef.current;
    const st = useSimStore.getState();
    const hide = () => {
      if (tip) tip.style.display = 'none';
      useSegmentHover.getState().setHover(null, 'image');
    };
    if (!e || !tip || !hud || !imageSegmentsOn(st)) return hide();
    const p = toLocal(e);
    const m = hud.sector;
    const p0 = hud.polar;
    if (p.y >= m.height || hud.segment.length !== p0.lines * p0.samples) return hide();
    const k = sampleIndexAt(p0, m, p.x, p.y);
    const id = k >= 0 ? segmentIdOf(hud.segment[k] ?? 0, st.ui.segmentModel) : 0;
    if (id <= 0) return hide();
    const names = segmentNames(id, st.ui.segmentModel);
    const view = hud.view?.segments;
    const cov = (st.ui.segmentModel === 'LV_AHA17' ? view?.aha17 : view?.lv16)?.find(
      (c) => c.segmentId === id,
    );
    const swatch = tip.children[0] as HTMLElement;
    const title = tip.children[1] as HTMLElement;
    const sub = tip.children[2] as HTMLElement;
    swatch.style.background = segmentCss(id);
    title.textContent = `${id} · ${names.es}`;
    sub.textContent = `${names.en} · ${coverageText(cov)}`;
    const wrap = wrapRef.current!.getBoundingClientRect();
    const x = e.clientX - wrap.left,
      y = e.clientY - wrap.top;
    tip.style.display = 'grid';
    // beside the pointer, flipped to its left near the right edge of the image
    const left = x + 16 + 260 > wrap.width ? x - 16 - tip.offsetWidth : x + 16;
    tip.style.left = `${Math.max(4, left)}px`;
    tip.style.top = `${Math.max(4, y + 14)}px`;
    useSegmentHover.getState().setHover(id, 'image');
  };

  /** The structure under the pointer, lit and named on the cut map («¿qué es esto que veo?»); the image stays clean. */
  const updateStructureHover = (e: React.MouseEvent | null) => {
    const hud = lastOutRef.current;
    let id: number | null = null;
    let bone = 0;
    if (e && hud && imageStructureHoverOn(useSimStore.getState(), dragRef.current.kind !== 'none')) {
      const p = toLocal(e);
      const p0 = hud.polar;
      const k =
        p.y < hud.sector.height && hud.structure.length === p0.lines * p0.samples
          ? sampleIndexAt(p0, hud.sector, p.x, p.y)
          : -1;
      // the grey behind air too: the map lights that region and names it as reverberation
      const h = k >= 0 ? imageHoverAt(hud.structure, p0.samples, k, p0.lines) : null;
      if (h && h.id > 0) ({ id, bone } = h);
    }
    useStructureHover.getState().setHover(id, 'image', bone);
  };

  const onMouseDown = (e: React.MouseEvent) => {
    if (isCompatMouseEvent(performance.now(), lastTouchAtRef.current)) return;
    if (probeRef.current?.dragging || touchPointerRef.current !== null) return;
    if (e.button === 0) return onPress(e, e.detail);
    const hud = lastOutRef.current;
    if (e.button !== 2 || !hud || hud.frozen) return;
    // The secondary button never goes through ROI, gate, scale or measurement hit tests.
    const p = toLocal(e);
    const inSector = p.y < hud.sector.height && sampleIndexAt(hud.polar, hud.sector, p.x, p.y) >= 0;
    if (probeRef.current?.press(e.nativeEvent, inSector, null)) clearHover();
  };

  const onMouseMove = (e: React.MouseEvent) => {
    const hud = lastOutRef.current;
    updateStructureHover(e);
    if (dragRef.current.kind === 'none') {
      updateSegmentTip(e);
      const st = useSimStore.getState();
      const p = hud ? toLocal(e) : null;
      // Hover state for on-screen measurement chip × delete buttons
      if (hud && p && !st.ui.reviewMode && !examClosed(st) && pendingRef.current.points.length === 0) {
        const hitDelete = hitTestMeasurementChipDelete(p, chipDeleteTargetsRef.current);
        if (hitDelete !== hoveredDeleteIdRef.current) {
          hoveredDeleteIdRef.current = hitDelete;
          if (hitDelete && hoveredHandleRef.current !== null) hoveredHandleRef.current = null;
          redrawOverlayRef.current();
        }
        if (hitDelete) {
          setDopplerHover(null);
          if (ovRef.current) ovRef.current.style.cursor = 'pointer';
          return;
        }
      } else if (hoveredDeleteIdRef.current !== null) {
        hoveredDeleteIdRef.current = null;
        redrawOverlayRef.current();
      }
      if (hud && p && st.activeTool !== 'none') {
        setDopplerHover(null);
        hoverPtRef.current = p;
        if (hud.frozen) redrawOverlayRef.current();
      } else if (hoverPtRef.current !== null) {
        hoverPtRef.current = null;
      }
      // Highlight draggable caliper handles (and frozen Color/CMM baseline) on frozen images (zero React re-renders)
      if (
        hud &&
        p &&
        hud.frozen &&
        st.activeTool === 'none' &&
        !st.teachingPointerOn &&
        !st.ui.reviewMode &&
        !examClosed(st)
      ) {
        const handle = hitTestMeasurementVertex(p, st.measurements, hud, st.modality);
        const prev = hoveredHandleRef.current;
        const changed =
          (handle?.measurementId ?? null) !== (prev?.measurementId ?? null) ||
          (handle?.vertexIndex ?? null) !== (prev?.vertexIndex ?? null);
        hoveredHandleRef.current = handle
          ? { measurementId: handle.measurementId, vertexIndex: handle.vertexIndex }
          : null;
        if (changed) redrawOverlayRef.current();
        const onEcg = !handle && cineOffsetOnEcg(p, hud, st) !== null;
        const dopplerHit =
          !handle && !onEcg
            ? hitTestDopplerScaleControl(
                p,
                hud,
                st.modality,
                st.color,
                readHudTopClearY(ovRef.current),
              )
            : null;
        setDopplerHover(dopplerHit);
        if (ovRef.current) {
          ovRef.current.style.cursor = handle
            ? 'grab'
            : onEcg
              ? 'ew-resize'
              : dopplerScaleCursor(dopplerHit);
        }
        return;
      }
      if (hoveredHandleRef.current !== null) {
        hoveredHandleRef.current = null;
        redrawOverlayRef.current();
      }
      // Highlight draggable Doppler baseline & velocity scale controls on live frames (takes priority over ROI/cursor)
      if (
        hud &&
        p &&
        !hud.frozen &&
        st.activeTool === 'none' &&
        !st.ui.reviewMode &&
        !examClosed(st)
      ) {
        const dopplerHit = hitTestDopplerScaleControl(
          p,
          hud,
          st.modality,
          st.color,
          readHudTopClearY(ovRef.current),
        );
        setDopplerHover(dopplerHit);
        if (dopplerHit) {
          if (hoveredColorHandleRef.current !== null) {
            hoveredColorHandleRef.current = null;
            redrawOverlayRef.current();
          }
          if (hoveredAmmHandleRef.current !== null) {
            hoveredAmmHandleRef.current = null;
            redrawOverlayRef.current();
          }
          if (ovRef.current) ovRef.current.style.cursor = dopplerScaleCursor(dopplerHit);
          return;
        }
      } else {
        setDopplerHover(null);
      }
      // Highlight draggable Color Doppler ROI box corners and body on live color frames
      if (
        hud &&
        p &&
        !hud.frozen &&
        st.modality === 'color' &&
        st.activeTool === 'none' &&
        !st.ui.reviewMode &&
        p.y < hud.sector.height
      ) {
        const m = hud.sector;
        const c = st.color;
        const box = { t0: c.boxThetaMinRad, t1: c.boxThetaMaxRad, r0: c.boxRMinCm, r1: c.boxRMaxCm };
        const corner = hitTestColorBoxHandle(p, m, box);
        let nextColorHover: ColorBoxHandleId | 'move' | null = corner;
        if (!nextColorHover) {
          const { rCm, thetaRad } = pixelToPolar(m, p.x, p.y);
          const inside =
            rCm >= c.boxRMinCm &&
            rCm <= c.boxRMaxCm &&
            thetaRad >= c.boxThetaMinRad &&
            thetaRad <= c.boxThetaMaxRad;
          if (inside) nextColorHover = 'move';
        }
        if (nextColorHover !== hoveredColorHandleRef.current) {
          hoveredColorHandleRef.current = nextColorHover;
          redrawOverlayRef.current();
        }
        if (ovRef.current) {
          ovRef.current.style.cursor =
            nextColorHover && nextColorHover !== 'move'
              ? colorBoxHandleCursor(nextColorHover, m.invertLR)
              : nextColorHover === 'move'
                ? 'move'
                : '';
        }
        return;
      }
      if (hoveredColorHandleRef.current !== null) {
        hoveredColorHandleRef.current = null;
        redrawOverlayRef.current();
      }
      // Highlight draggable AMM rotation handles and pivot on live M-mode frames
      if (
        hud &&
        p &&
        !hud.frozen &&
        st.modality === 'm-mode' &&
        st.anatomicalMmode.enabled &&
        st.activeTool === 'none' &&
        !st.ui.reviewMode &&
        p.y < hud.sector.height
      ) {
        const hit = hitTestAmmHandle(p, hud.sector, st.anatomicalMmode);
        if (hit !== hoveredAmmHandleRef.current) {
          hoveredAmmHandleRef.current = hit;
          redrawOverlayRef.current();
        }
        if (ovRef.current) {
          ovRef.current.style.cursor =
            hit === 'p0' || hit === 'p1' ? 'grab' : hit === 'center' || hit === 'body' ? 'move' : '';
        }
        return;
      }
      if (hoveredAmmHandleRef.current !== null) {
        hoveredAmmHandleRef.current = null;
        redrawOverlayRef.current();
      }
      // the strip says it can be scrubbed; an armed tool keeps its crosshair from the stylesheet
      if (hud && p && ovRef.current)
        ovRef.current.style.cursor = cineOffsetOnEcg(p, hud, st) !== null ? 'ew-resize' : '';
      return;
    }
    if (!hud) return;
    if (isDopplerDragKind(dragRef.current.kind)) {
      if (cleanupWindowDragRef.current !== null) return;
      applyDopplerDrag(toLocalUnclamped(e.clientX, e.clientY));
      return;
    }
    const p = toLocal(e);
    const st = useSimStore.getState();
    const m = hud.sector;
    if (
      dragRef.current.kind === 'measure-vertex' &&
      dragRef.current.measureId !== undefined &&
      dragRef.current.vertexIndex !== undefined
    ) {
      const ms = st.measurements.find((x) => x.id === dragRef.current.measureId);
      if (ms && canEditFrozen(st, hud)) {
        const d = dragRef.current;
        // A click selects the knot without re-integrating an untouched trace.
        if (ms.editKnots && !d.moved && Math.hypot(p.x - d.startX, p.y - d.startY) < 1) return;
        d.moved = true;
        const edited = recomputeEditedMeasurement(ms, d.vertexIndex!, p, hud, editOptions(st, hud, e.shiftKey));
        if (edited) {
          dragRef.current.vertexIndex = edited.vertexIndex;
          hoveredHandleRef.current = {
            measurementId: ms.id,
            vertexIndex: edited.vertexIndex,
          };
          st.updateMeasurement(ms.id, edited.patch, edited.linkedPeak);
        }
      }
      return;
    }
    if (dragRef.current.kind === 'teach-arrow') {
      arrowDraftRef.current = {
        x0: dragRef.current.startX,
        y0: dragRef.current.startY,
        x1: p.x,
        y1: p.y,
      };
      redrawOverlayRef.current();
      return;
    }
    if (dragRef.current.kind === 'box-handle' && dragRef.current.box && dragRef.current.handleId) {
      const b = pixelToPolar(m, p.x, Math.min(p.y, m.height - 1));
      st.setColor(resizeColorBoxFromHandle(dragRef.current.handleId, dragRef.current.box, b, m));
      return;
    }
    if (dragRef.current.kind === 'cine') {
      const layout = ecgLayoutOf(hud, hud.acquisition?.modality ?? st.modality);
      st.setCineOffset(cineOffsetAtX(p.x, layout, hud.cineWindow, hud.cineLength));
      return;
    }
    if (dragRef.current.kind === 'lasso') {
      const q = pixelToPolar(m, p.x, Math.min(p.y, m.height - 1));
      const last = lassoRef.current[lassoRef.current.length - 1];
      const step = last
        ? Math.hypot(
            q.rCm * Math.sin(q.thetaRad) - last.rCm * Math.sin(last.thetaRad),
            q.rCm * Math.cos(q.thetaRad) - last.rCm * Math.cos(last.thetaRad),
          )
        : Infinity;
      if (step >= 0.05) {
        lassoRef.current.push(q);
        redrawOverlayRef.current();
      }
      return;
    }
    if (dragRef.current.kind === 'marker') {
      const f = reviewFieldsAt(p, hud);
      if (f && dragRef.current.markerId) {
        st.updateReviewMarker(dragRef.current.markerId, { ...f, point: null });
        dragRef.current.moved = true;
      }
      return;
    }
    if (dragRef.current.kind === 'amm-rotate' && dragRef.current.ammCenter && dragRef.current.ammHandle) {
      const cm = pixelToSectorCm(m, p.x, Math.min(p.y, m.height - 1));
      const nextAngle = ammAngleFromDrag(dragRef.current.ammCenter, cm, dragRef.current.ammHandle);
      if (nextAngle !== null) st.setAnatomicalMmode({ angleDeg: nextAngle });
      return;
    }
    if (dragRef.current.kind === 'amm-move' && dragRef.current.ammCenter) {
      const a = pixelToSectorCm(m, dragRef.current.startX, dragRef.current.startY);
      const b = pixelToSectorCm(m, p.x, Math.min(p.y, m.height - 1));
      st.setAnatomicalMmode({
        xCm: dragRef.current.ammCenter.xCm + (b.xCm - a.xCm),
        yCm: dragRef.current.ammCenter.yCm + (b.yCm - a.yCm),
      });
      return;
    }
    if (dragRef.current.kind === 'cursor') {
      const { rCm, thetaRad } = pixelToPolar(m, p.x, Math.min(p.y, m.height - 1));
      st.setCursor(
        Math.max(-m.sectorRad / 2, Math.min(m.sectorRad / 2, thetaRad)),
        hasCursorDepth(st.modality) ? Math.max(1, Math.min(m.depthCm - 0.5, rCm)) : undefined,
      );
    } else if (dragRef.current.kind === 'box-move' && dragRef.current.box) {
      const a = pixelToPolar(m, dragRef.current.startX, dragRef.current.startY);
      const b = pixelToPolar(m, p.x, p.y);
      const dt = b.thetaRad - a.thetaRad,
        dr = b.rCm - a.rCm;
      st.setColor(moveColorBox(dragRef.current.box, dt, dr, m));
    } else if (dragRef.current.kind === 'box-resize' && dragRef.current.box) {
      const b = pixelToPolar(m, p.x, p.y);
      st.setColor(resizeColorBoxFromHandle('br', dragRef.current.box, b, m));
    }
  };

  const onMouseUp = () => {
    stopWindowDopplerDrag();
    const d = dragRef.current;
    if (isDopplerDragKind(d.kind)) {
      dragRef.current = { kind: 'none', startX: 0, startY: 0 };
      if (ovRef.current) ovRef.current.style.cursor = dopplerScaleCursor(hoveredDopplerRef.current);
      redrawOverlayRef.current();
      return;
    }
    if (d.kind === 'marker' && d.moved && d.markerId) {
      // moved: ask the worker again for what lies under the new position, and outline the piece there
      const mk = useSimStore.getState().reviewMarkers.find((m) => m.id === d.markerId);
      if (mk) identifyReviewMarker(mk.id, mk.rCm, mk.thetaRad, lastOutRef.current, imgRef.current);
    }
    if (d.kind === 'lasso') {
      const drawn = lassoRef.current;
      lassoRef.current = [];
      redrawOverlayRef.current();
      commitReviewLasso(drawn, lastOutRef.current, imgRef.current);
    }
    if (d.kind === 'teach-arrow') {
      const draft = arrowDraftRef.current;
      arrowDraftRef.current = null;
      dragRef.current = { kind: 'none', startX: 0, startY: 0 };
      if (draft && Math.hypot(draft.x1 - draft.x0, draft.y1 - draft.y0) >= 8) {
        const hud = lastOutRef.current;
        const onStrip = hud ? draft.y0 >= hud.sector.height && draft.y1 >= hud.sector.height : false;
        useSimStore.getState().addTeachingArrow({
          x0: draft.x0,
          y0: draft.y0,
          x1: draft.x1,
          y1: draft.y1,
          onStrip,
          ...(hud && !onStrip ? { captureSector: hud.sector } : {}),
        });
      }
      redrawOverlayRef.current();
      return;
    }
    if (d.kind === 'box-handle' || d.kind === 'amm-rotate' || d.kind === 'amm-move') {
      dragRef.current = { kind: 'none', startX: 0, startY: 0 };
      redrawOverlayRef.current();
      return;
    }
    if (d.kind === 'measure-vertex') {
      dragRef.current = { kind: 'none', startX: 0, startY: 0 };
      if (ovRef.current) ovRef.current.style.cursor = hoveredHandleRef.current ? 'grab' : '';
      redrawOverlayRef.current();
      return;
    }
    dragRef.current = { kind: 'none', startX: 0, startY: 0 };
  };

  /** Hover aids (segment and structure names, live preview, highlighted handles) off once the pointer is gone. */
  const clearHover = () => {
    updateSegmentTip(null);
    updateStructureHover(null);
    if (hoverPtRef.current !== null) {
      hoverPtRef.current = null;
      if (useSimStore.getState().activeTool !== 'none') redrawOverlayRef.current();
    }
    if (hoveredHandleRef.current !== null) {
      hoveredHandleRef.current = null;
      redrawOverlayRef.current();
    }
    if (hoveredColorHandleRef.current !== null) {
      hoveredColorHandleRef.current = null;
      redrawOverlayRef.current();
    }
    if (hoveredAmmHandleRef.current !== null) {
      hoveredAmmHandleRef.current = null;
      redrawOverlayRef.current();
    }
    if (hoveredDopplerRef.current !== null) {
      hoveredDopplerRef.current = null;
      redrawOverlayRef.current();
    }
    if (hoveredDeleteIdRef.current !== null) {
      hoveredDeleteIdRef.current = null;
      redrawOverlayRef.current();
    }
  };

  // Finger and pen: a touch drag fires no mousemove (the page panned instead), so they take pointer events with
  // capture. The mouse returns at once and keeps its handlers above.
  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isTouchLikePointer(e.pointerType) || !e.isPrimary) return;
    e.preventDefault(); // no compatibility mousedown for the same press
    if (probeRef.current?.dragging || touchPointerRef.current !== null) return;
    // the capture fails for a pointer already lifted (a very short tap): the press still counts
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* no active pointer */
    }
    touchPointerRef.current = e.pointerId;
    lastTouchAtRef.current = performance.now();
    const r = e.currentTarget.getBoundingClientRect();
    const frameFromCss = (lastOutRef.current?.width ?? r.width) / (r.width || 1);
    const tap = { t: lastTouchAtRef.current, x: e.clientX, y: e.clientY };
    const count = tapCount(tap, lastTapRef.current);
    // a third tap starts a new pair, as a mouse's triple click does not finish twice
    lastTapRef.current = count === 2 ? null : tap;
    onPress(e, count, touchHitRadiusPx(e.pointerType, frameFromCss));
  };
  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    // a hovering pen (no press) is served by its compatibility mouse events
    if (e.pointerId !== touchPointerRef.current) return;
    onMouseMove(e);
  };
  const onPointerEnd = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.pointerId !== touchPointerRef.current) return;
    touchPointerRef.current = null;
    lastTouchAtRef.current = performance.now();
    onMouseUp();
    // no mouseleave follows a lifted finger
    clearHover();
  };

  return (
    <div className={`display-wrap${frozen ? ' frozen' : ''}`} ref={wrapRef}>
      {/* imgRef dimensions are updated exclusively inside drawImage(out) right before painting so
          layout/resize events never clear the ultrasound canvas to black before the next frame arrives. */}
      <canvas ref={imgRef} aria-label="Imagen ecográfica simulada" />
      <canvas
        ref={ovRef}
        className={`overlay${reviewMode ? ' review' : ''}${reviewMode && reviewTool === 'lasso' ? ' lasso' : ''}${armed ? ' armed' : ''}${pointerOn ? ' pointer' : ''}`}
        style={{ width: '100%', height: '100%' }}
        onMouseDown={onMouseDown}
        onContextMenu={e => {
          const hud = lastOutRef.current;
          const st = useSimStore.getState();
          if (e.button !== 2 || !hud || !canEditFrozen(st, hud) || probeRef.current?.dragging) return;
          const hit = hitTestMeasurementVertex(toLocal(e), st.measurements, hud, st.modality);
          if (
            hit &&
            st.measurements.some(
              m =>
                m.id === hit.measurementId &&
                m.editKnots &&
                hit.vertexIndex > 0 &&
                hit.vertexIndex < m.editKnots.length - 1,
            )
          ) {
            e.preventDefault();
            removeKnot(hit);
          }
        }}
        onMouseMove={(e) => {
          if (!probeRef.current?.dragging && !isCompatMouseEvent(performance.now(), lastTouchAtRef.current)) onMouseMove(e);
        }}
        onMouseUp={(e) => {
          if (e.button !== 0 || probeRef.current?.dragging || touchPointerRef.current !== null) return;
          if (!isCompatMouseEvent(performance.now(), lastTouchAtRef.current)) onMouseUp();
        }}
        onMouseLeave={() => {
          if (cleanupWindowDragRef.current !== null || probeRef.current?.dragging) return;
          onMouseUp();
          clearHover();
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerEnd}
        onPointerCancel={onPointerEnd}
        aria-label="Superposiciones y herramientas de medición"
      />
      <ImageHud />
      {colorNotice && <ColorBoxNotice notice={colorNotice} />}
      <SegmentImageToggle />
      <ChamberPhaseBar />
      <FrozenMeasureStrip />
      <div className="seg-tip" ref={segTipRef} role="status" aria-live="polite">
        <i className="seg-tip-swatch" />
        <b />
        <span />
      </div>
    </div>
  );
}
