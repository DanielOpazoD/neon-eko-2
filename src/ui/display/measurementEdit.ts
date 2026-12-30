import { pisaDirection, pisaTargetFor } from '@/clinical/pisa';
import { evaluateCapture, specFor } from '@/app/measurementCapture';
import { circularArea, rvVolumeFromAreaMl } from '@/clinical/formulas';
import { mitralPhtArea } from '@/education/report';
import type { FrameAcquisition, PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import { polygonAreaCm2 } from '@/simulator/measurements/contourMath';
import { evidenceColumn, signedVelocityMps, velocityEvidence, velocityReadingMps } from '@/simulator/measurements/stripPoint';
import { discProfileFromContour, lvReferenceLengthCm, openAnnularTrace, volumeFromProfileMl } from '@/simulator/measurements/simpson';
import type { Measurement } from '@/simulator/measurements/types';
import type { ImagingModality } from '@/simulator/renderer/types';
import { editedVtiCurve, vtiDeltaS } from './autoVti';
import { estimateStripBeatIndex, stripColumnBeforeMove, stripColumnPhase, stripYForValue, wrapStripX } from './measurementGeometry';
import { measurementGeometryOn } from './measurementPlacement';
import {
  colorPisaAliasingVelocityMps,
  computeDecelerationTime,
  computeLinearCm,
  computeMModeExcursionCm,
  computeMModeSlopeCmps,
  isPhtMeasurementId,
  stripDeltaS,
  stripVelocityAtY,
  summarizeManualVti,
} from './measurementTools';

export interface MeasurementHandle {
  measurementId: string;
  vertexIndex: number;
  point: { x: number; y: number };
  space: 'sector' | 'strip';
}

export interface RecomputeEditOptions {
  phaseMarks: PhaseMarks | null;
  lvLengthCm: number | null;
  mapseCm?: number;
  shiftKey?: boolean;
  color: { scaleMps: number; baselineShiftMps: number; invert?: boolean };
}

export interface RecomputeEditResult {
  patch: Partial<Measurement>;
  /** Only applied to an explicitly linked, still automatic peak in the same store transaction. */
  linkedPeak?: Partial<Measurement>;
  /** Index in editKnots for Auto-VTI, otherwise in geometry. */
  vertexIndex: number;
}

/** Whether a saved measurement belongs to the modality currently drawn on screen. */
function measurementMatchesModality(ms: Measurement, displayedModality: ImagingModality): boolean {
  return (
    ms.modality === displayedModality ||
    (ms.modality === '2d' && displayedModality === 'color') ||
    (ms.modality === 'color' && displayedModality === '2d')
  );
}

/**
 * Whether a saved contour measurement (`volume` or `area`) is a smooth auto-traced endocardial contour
 * (`Simpson`, `Área AI`, `Área AD`, `FAC VD`) rather than a manual vertex-by-vertex polygon.
 * Auto-traced contours (`userAssisted: true`, >= 5 pts) render smoothly with translucent fill and 3
 * anatomical landmarks even after Douglas-Peucker simplification (e.g. 11-vertex RA at 22 cm low),
 * while free area polygons stay vertex-editable regardless of their resolution.
 */
export function isDenseAutoContour(
  ms: Pick<Measurement, 'kind' | 'geometry' | 'userAssisted'>,
): boolean {
  return (
    (ms.kind === 'volume' || ms.kind === 'area') &&
    ((Boolean(ms.userAssisted) && ms.geometry.length >= 5) || (ms.kind === 'volume' && ms.geometry.length > 20))
  );
}

/**
 * Number of directly draggable vertices for a saved measurement.
 * Auto-VTI exposes only its control knots. Dense legacy envelopes remain locked and 3-point
 * deceleration slopes expose only the peak (0) and slope (1) points because point 2 is derived.
 */
export function editableVertexCount(ms: Measurement): number {
  if (isDenseAutoContour(ms)) return 0;
  if (ms.kind === 'vti' && ms.editKnots) return ms.editKnots.length;
  if (ms.kind === 'vti' && (ms.geometry.length > 24 || (ms.userAssisted && ms.mitralCwRhythm))) return 0;
  if (ms.kind === 'velocity' && ms.modality === 'cw' && (
    (ms.measurementId === 'tr-vmax' && ms.trComparison?.beats.length) ||
    (ms.measurementId === 'lvot-peak-velocity' && Number.isFinite(ms.derived?.peakEjectionFraction))
  )) return 0;
  if (ms.kind === 'time' && ms.geometry.length === 3) return 2;
  return ms.geometry.length;
}

/** Clamp a dragged screen point inside its legal ultrasound display region (sector or strip). */
export function clampEditPoint(
  p: { x: number; y: number },
  space: 'sector' | 'strip',
  hud: Pick<SimOutput, 'width' | 'sector' | 'strip'>,
): { x: number; y: number } {
  if (space === 'strip') {
    const s = hud.strip;
    // Stay strictly inside the open strip interval so periodic wrap at c = 0 / c = columns never
    // aliases one screen edge onto the opposite boundary across pre-move columns.
    const edgeEps =
      s.columns > 0 && s.width > 0 ? Math.min(s.width * 0.25, (1e-3 / s.columns) * s.width) : 0;
    let x = Math.max(s.x + edgeEps, Math.min(s.x + s.width - edgeEps, p.x));
    const y = Math.max(s.y, Math.min(s.y + s.height, p.y));
    if (
      stripColumnBeforeMove(s, x) &&
      s.positionSinceS !== undefined &&
      s.headTimeS !== undefined &&
      s.columns > 0 &&
      s.width > 0 &&
      s.secondsPerColumn > 0
    ) {
      const validCols = (s.headTimeS - s.positionSinceS) / s.secondsPerColumn + 0.5;
      if (validCols >= 0 && validCols < s.columns) {
        // Pull edges slightly inward so floating-point round-trip through stripTimeAtX never wraps into pre-move columns.
        const eps = Math.min(1e-3, validCols * 0.5);
        const cHead = (((s.headColumn - eps) % s.columns) + s.columns) % s.columns;
        const cSince = (((s.headColumn - (validCols - eps)) % s.columns) + s.columns) % s.columns;
        const xHead = s.x + (cHead / s.columns) * s.width;
        const xSince = s.x + (cSince / s.columns) * s.width;
        x = Math.abs(x - xSince) <= Math.abs(x - xHead) ? xSince : xHead;
      }
    }
    return { x, y };
  }
  return {
    x: Math.max(2, Math.min(hud.width - 2, p.x)),
    y: Math.max(2, Math.min(Math.max(2, hud.sector.height - 2), p.y)),
  };
}

/**
 * Find the closest editable vertex of any measurement currently displayed on a frozen frame.
 * Pure & fast (zero allocations beyond reprojected coordinates), safe to run on pointer hover.
 */
export function hitTestMeasurementVertex(
  p: { x: number; y: number },
  measurements: readonly Measurement[],
  hud: SimOutput,
  liveModality: ImagingModality,
  radiusPx = 11,
): MeasurementHandle | null {
  if (!hud.frozen || !measurements.length) return null;
  const displayedModality = hud.acquisition?.modality ?? liveModality;
  const maxD2 = radiusPx * radiusPx;
  let best: MeasurementHandle | null = null;
  let bestD2 = maxD2;

  // Iterate newest-first so the topmost painted caliper wins on overlapping vertices.
  for (let i = measurements.length - 1; i >= 0; i--) {
    const ms = measurements[i]!;
    const count = editableVertexCount(ms);
    if (count === 0) continue;
    if (!measurementMatchesModality(ms, displayedModality)) continue;
    const pts = measurementGeometryOn(ms, hud, ms.editKnots);
    if (!pts || pts.length < count) continue;
    for (let vi = 0; vi < count; vi++) {
      const q = pts[vi]!;
      const d2 = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
      // The linked CW peak sits on the crest. Give that knot priority in either save order.
      if (d2 < bestD2 || (d2 === bestD2 && (!best || ms.editKnots))) {
        bestD2 = d2;
        best = {
          measurementId: ms.id,
          vertexIndex: vi,
          point: q,
          space: ms.captureStrip ? 'strip' : 'sector',
        };
      }
    }
  }
  return best;
}

/**
 * Recompute a saved measurement live when one of its vertices is dragged on a frozen image.
 * Uses the exact same clinical formulas and `evaluateCapture` grading as initial placement.
 */
export function recomputeEditedMeasurement(
  ms: Measurement,
  vertexIndex: number,
  nextScreenPt: { x: number; y: number },
  hud: SimOutput,
  opts: RecomputeEditOptions,
): RecomputeEditResult | null {
  if (!hud.frozen) return null;
  const editable = editableVertexCount(ms);
  if (vertexIndex < 0 || vertexIndex >= editable) return null;
  const currentPts = measurementGeometryOn(ms, hud, ms.editKnots);
  if (!currentPts || currentPts.length < editable) return null;

  const space: 'sector' | 'strip' = ms.captureStrip ? 'strip' : 'sector';
  const clamped = clampEditPoint(nextScreenPt, space, hud);
  if (space === 'strip' && stripColumnBeforeMove(hud.strip, clamped.x)) return null;
  const pts = currentPts.map((q) => ({ ...q }));
  if (ms.kind === 'vti' && ms.editKnots) {
    if (opts.shiftKey && (vertexIndex === 0 || vertexIndex === pts.length - 1)) {
      clamped.y = stripYForValue(0, hud.strip);
    }
    const prev = pts[vertexIndex]!;
    if (Math.hypot(prev.x - clamped.x, prev.y - clamped.y) < 1e-6) return null;
    // Crossing the write head swaps newest and oldest data even for a tiny drag.
    // The screen-edge wrap, in contrast, stays continuous in acquisition time.
    if (Math.abs(vtiDeltaS(prev, clamped, hud.strip)) > hud.strip.columns * hud.strip.secondsPerColumn / 2) return null;
    pts[vertexIndex] = clamped;
    return reshapeAutoVti(ms, pts, vertexIndex, hud, opts);
  }
  pts[vertexIndex] = clamped;

  const spec = specFor(ms.measurementId ?? null);
  const acquiredMode = hud.acquisition?.modality ?? ms.modality;
  const marks = hud.acquisition?.phaseMarks ?? opts.phaseMarks;
  const stripGrade = (geometry: typeof pts) => {
    if (!spec) return {};
    const timed = spec.tool === 'velocity' || spec.tool === 'time' || hud.strip.kind === 'm-mode';
    const phase = timed ? stripColumnPhase(hud, geometry[0]!.x) ?? undefined : undefined;
    return {
      ...(phase !== undefined ? { phase } : {}),
      technique: evaluateCapture(spec, hud, acquiredMode, marks, {
        phase, stripPoints: geometry, userAssisted: ms.userAssisted,
      }),
    };
  };

  // 1. Sector linear caliper (2D / Color)
  if (!ms.captureStrip && ms.kind === 'linear' && pts.length === 2) {
    const [a, b] = pts as [{ x: number; y: number }, { x: number; y: number }];
    const cm = computeLinearCm(a, b, hud.sector.pxPerCm);
    let derived = ms.derived;
    let acquisition: FrameAcquisition | undefined;
    if (spec?.id === 'lvot-diameter') derived = { ...derived, areaCm2: circularArea(cm) };
    const target = pisaTargetFor(spec?.id);
    if (target) {
      const direction = pisaDirection(target, ms.sourceViewId ?? hud.view?.bestViewId);
      derived = { ...derived, aliasingVelocityMps: colorPisaAliasingVelocityMps(opts.color, target, direction) };
      const baseAcq = ms.acquisition ?? hud.acquisition;
      if (baseAcq?.color) {
        acquisition = {
          ...baseAcq,
          color: {
            ...baseAcq.color,
            scaleMps: opts.color.scaleMps,
            baselineShiftMps: opts.color.baselineShiftMps,
            ...(opts.color.invert !== undefined ? { invert: opts.color.invert } : {}),
          },
        };
      }
    }
    const technique = evaluateCapture(spec, hud, acquiredMode, marks, {
      segment: [a, b],
      userAssisted: ms.userAssisted,
    });
    return {
      vertexIndex,
      patch: {
        geometry: [a, b],
        captureSector: { ...hud.sector },
        value: cm,
        technique,
        ...(ms.lvotDiameterPlane ? {lvotDiameterPlane: 'single' as const} : {}),
        ...(derived ? { derived } : {}),
        ...(acquisition ? { acquisition } : {}),
      },
    };
  }

  if (!ms.captureStrip && ms.kind === 'area' && pts.length >= 3) {
    return { vertexIndex, patch: { geometry: pts, captureSector: { ...hud.sector },
      value: polygonAreaCm2(pts, hud.sector.pxPerCm),
      technique: evaluateCapture(spec, hud, acquiredMode, marks, { contour: pts, userAssisted: ms.userAssisted }),
    } };
  }

  // 2. Manual Simpson / 2D chamber volume contour
  if (!ms.captureStrip && ms.kind === 'volume' && pts.length >= 5) {
    const contour = [...openAnnularTrace(pts)];
    const prof = discProfileFromContour(contour, hud.sector.pxPerCm, 20, spec?.id === 'la-volume' ? 'annular-normal' : 'apex');
    if (!prof) return null;
    const isRv = spec?.id === 'rv-edv' || spec?.id === 'rv-esv';
    const areaCm2 = polygonAreaCm2(contour, hud.sector.pxPerCm);
    const vol = isRv && areaCm2 > 0 ? rvVolumeFromAreaMl(areaCm2) : volumeFromProfileMl(prof);
    const trueL = isRv || spec?.id === 'la-volume'
      ? undefined : lvReferenceLengthCm(opts.lvLengthCm, opts.mapseCm, spec?.phase);
    const technique = evaluateCapture(spec, hud, acquiredMode, marks, {
      contour,
      longAxisCm: prof.longAxisCm,
      trueLongAxisCm: trueL,
      userAssisted: ms.userAssisted,
    });
    return {
      vertexIndex: Math.min(vertexIndex, contour.length - 1),
      patch: {
        geometry: contour,
        captureSector: { ...hud.sector },
        value: vol,
        derived: {
          ...ms.derived,
          longAxisCm: prof.longAxisCm,
          discs: prof.diametersCm.length,
          ...(areaCm2 > 0 ? { areaCm2 } : {}),
        },
        technique,
      },
    };
  }

  // 3. M-mode linear caliper (vertical, phase-graded) or multi-column excursion (TAPSE / MAPSE)
  if (ms.captureStrip && ms.kind === 'linear' && pts.length === 2 && hud.strip.kind === 'm-mode') {
    const vertical = spec ? spec.tool === 'caliper' : ms.label === 'Distancia (modo M)';
    if (vertical) pts[1 - vertexIndex]!.x = clamped.x;
    const [a, b] = pts as [{ x: number; y: number }, { x: number; y: number }];
    const cm = computeMModeExcursionCm(a, b, hud.strip);
    return {
      vertexIndex,
      patch: {
        geometry: [a, b],
        captureStrip: { ...hud.strip },
        beatIndex: estimateStripBeatIndex(hud, [a, b]),
        value: cm,
        ...stripGrade([a, b]),
      },
    };
  }

  // 3b. Colour M-mode Vp: slope of the aliasing front between the two points
  if (ms.captureStrip && ms.kind === 'velocity' && pts.length === 2 && hud.strip.kind === 'm-mode') {
    const [a, b] = pts as [{ x: number; y: number }, { x: number; y: number }];
    const vp = computeMModeSlopeCmps(a, b, hud.strip);
    if (vp === null) return null;
    return {
      vertexIndex,
      patch: {
        geometry: [a, b],
        captureStrip: { ...hud.strip },
        beatIndex: estimateStripBeatIndex(hud, [a, b]),
        value: vp,
        ...stripGrade([a, b]),
      },
    };
  }

  // 4. Spectral velocity peak (single point)
  if (ms.captureStrip && ms.kind === 'velocity' && pts.length >= 1 && hud.strip.kind === 'spectral') {
    const pt = pts[0]!;
    const signedMps = signedVelocityMps(hud, pt.y);
    const vMps = velocityReadingMps(ms.measurementId, signedMps);
    const scale = ms.units === 'cm/s' ? 100 : 1;
    const { gradientMmHg: _oldGradient, ...derived } = ms.derived ?? {};
    Object.assign(derived, velocityEvidence(hud, ms.measurementId, ms.modality, pt.x, signedMps));
    return {
      vertexIndex: 0,
      patch: {
        geometry: [pt],
        captureStrip: { ...hud.strip },
        beatIndex: estimateStripBeatIndex(hud, [pt]),
        value: vMps * scale,
        ...(ms.autoVtiId ? { autoVtiId: undefined, userEdited: true } : {}),
        derived,
        ...stripGrade([pt]),
      },
    };
  }

  // 5. Strip time interval (2 points)
  if (ms.captureStrip && ms.kind === 'time' && pts.length === 2 && hud.strip.kind !== null) {
    const [a, b] = pts as [{ x: number; y: number }, { x: number; y: number }];
    const msVal = Math.abs(stripDeltaS(a, b, hud.strip)) * 1000;
    let derived = ms.derived;
    if (ms.measurementId === 'rvot-acceleration-time' && hud.strip.kind === 'spectral') {
      const { vtiCm: _staleVti, ...restDerived } = ms.derived ?? {};
      const vmaxMps = Math.max(
        Math.abs(stripVelocityAtY(a.y, hud.strip)),
        Math.abs(stripVelocityAtY(b.y, hud.strip)),
      );
      derived = { ...restDerived, vmaxMps };
    }
    return {
      vertexIndex,
      patch: {
        geometry: [a, b],
        captureStrip: { ...hud.strip },
        beatIndex: estimateStripBeatIndex(hud, [a, b]),
        value: msVal,
        ...stripGrade([a, b]),
        ...(derived !== ms.derived ? { derived } : {}),
      },
    };
  }

  // 6. Spectral deceleration time / PHT slope (peak + slope -> extrapolated intercept)
  if (ms.captureStrip && ms.kind === 'time' && pts.length === 3 && hud.strip.kind === 'spectral') {
    const a = pts[0]!;
    const b = pts[1]!;
    const dt = computeDecelerationTime(a, b, hud.strip, ms.measurementId);
    if (!dt) return null;
    const isPht = isPhtMeasurementId(ms.measurementId);
    const value = dt.valueMs;
    const nextGeom = [a, b, dt.intercept];
    let derived: Record<string, number>;
    if (ms.measurementId === 'mitral-pht') {
      const { meanGradientMmHg: _staleMg, mvaCm2: _staleArea, ...restDerived } = ms.derived ?? {};
      const mvaCm2 = mitralPhtArea(value);
      derived = {
        ...restDerived,
        peakMps: dt.peakMps,
        dtMs: dt.dtMs,
        ...(mvaCm2 != null ? { mvaCm2 } : {}),
      };
    } else if (isPht) {
      derived = { ...ms.derived, peakMps: dt.peakMps, dtMs: dt.dtMs };
    } else {
      derived = { ...ms.derived, peakMps: dt.peakMps };
    }
    return {
      vertexIndex,
      patch: {
        geometry: nextGeom,
        ...stripGrade(nextGeom),
        captureStrip: { ...hud.strip },
        beatIndex: estimateStripBeatIndex(hud, nextGeom, 'time'),
        value,
        derived,
      },
    };
  }

  // 7. Manual VTI polyline (2..24 vertices)
  if (ms.captureStrip && ms.kind === 'vti' && pts.length >= 2 && hud.strip.kind === 'spectral') {
    const movedRef = pts[vertexIndex]!;
    const { sorted, summary } = summarizeManualVti(pts, hud.strip, ms.measurementId === 'mitral-vti');
    const nextIdx = Math.max(0, sorted.indexOf(movedRef));
    return {
      vertexIndex: nextIdx,
      patch: {
        geometry: sorted,
        captureStrip: { ...hud.strip },
        beatIndex: estimateStripBeatIndex(hud, sorted, 'vti'),
        value: summary.vtiCm,
        derived: {
          ...ms.derived,
          vmaxMps: summary.vmaxMps,
          meanGradientMmHg: summary.meanGradientMmHg,
          peakGradientMmHg: summary.peakGradientMmHg,
        },
        ...stripGrade(sorted),
      },
    };
  }

  return null;
}

type Point = Measurement['geometry'][number];

/** One edit transaction for a drag, insertion or deletion. Never sort a knot past
 * a neighbour or let the sweep head turn a short drag into a second beat. */
function reshapeAutoVti(
  ms: Measurement, knots: Point[], vertexIndex: number, hud: SimOutput, opts: RecomputeEditOptions,
): RecomputeEditResult | null {
  const { strip, stripEvidence } = hud;
  if (!hud.frozen || !ms.captureStrip || strip.kind !== 'spectral' || !ms.editKnots ||
      ms.kind !== 'vti' || knots.length < 3 || knots.length > 20 ||
      !(strip.columns > 0 && strip.width > 0 && strip.secondsPerColumn > 0) ||
      (hud.acquisition && hud.acquisition.modality !== ms.modality)) return null;
  for (const [i, point] of knots.entries()) {
    if (stripColumnBeforeMove(strip, point.x) ||
        (i && !(vtiDeltaS(knots[i - 1]!, point, strip) > 1e-6))) return null;
  }
  const mitral = ms.measurementId === 'mitral-vti';
  const curve = editedVtiCurve(knots, strip, mitral);
  if (!curve) return null;
  const { geometry, summary, peak, durationS } = curve;
  const { vtiCm, ...derived } = summary;
  const marks = hud.acquisition?.phaseMarks ?? opts.phaseMarks;
  const beatAt = (p: Point) => stripEvidence?.beatIndex[evidenceColumn(hud, p.x)];
  const first = knots[0]!, last = knots.at(-1)!;
  // An edit within the original interval keeps the worker's exact beat even
  // when the frozen cine cursor is on a different RR. Never infer a new rhythm.
  const prior = measurementGeometryOn(ms, hud, ms.editKnots);
  if (!prior) return null;
  const within = vtiDeltaS(prior[0]!, first, strip) >= -1e-8 &&
    vtiDeltaS(last, prior.at(-1)!, strip) >= -1e-8;
  const beatIndex = beatAt(peak) ?? (within ? ms.beatIndex : undefined) ??
    estimateStripBeatIndex(hud, [first, last], 'vti');
  const sameBeat = beatIndex === ms.beatIndex && (stripEvidence
    ? beatAt(first) === beatIndex && beatAt(last) === beatIndex
    : within);
  const shared = {
    captureStrip: { ...strip }, beatIndex, rrS: sameBeat ? ms.rrS : undefined,
    userEdited: true, userAssisted: true,
  };
  const peakId = ms.measurementId === 'av-vti' ? 'av-vmax' : ms.measurementId === 'mr-vti' ? 'mr-vmax' : null;
  const phase = stripColumnPhase(hud, peak.x) ?? ms.phase;
  const verifiedMitralEnvelope = mitral && sameBeat && ms.mitralCwRhythm !== undefined;
  const evalHud =
    sameBeat && ms.sourceViewId !== null && hud.view
      ? { ...hud, view: { ...hud.view, bestViewId: ms.sourceViewId, score: ms.viewScore ?? hud.view.score } }
      : hud;
  const preservedLvotView =
    sameBeat && (ms.sourceViewId === 'a5c' || ms.sourceViewId === 'a3c') ? ms.sourceViewId : undefined;
  return {
    vertexIndex,
    patch: {
      ...shared, geometry, editKnots: knots, value: vtiCm,
      derived: { ...derived, ...(mitral ? { fillingTimeS: durationS } : {}) },
      technique: evaluateCapture(specFor(ms.measurementId ?? null), evalHud, ms.modality, marks,
        { stripPoints: geometry, userAssisted: true, verifiedMitralEnvelope, lvotView: preservedLvotView }),
      mitralCwRhythm: mitral && sameBeat ? ms.mitralCwRhythm : undefined,
      trComparison: undefined, lvotSurvey: undefined,
    },
    linkedPeak: peakId ? {
      ...shared, phase, geometry: [peak], value: derived.vmaxMps,
      derived: velocityEvidence(hud, peakId, ms.modality, peak.x, signedVelocityMps(hud, peak.y)),
      technique: evaluateCapture(specFor(peakId), evalHud, ms.modality, marks,
        { phase, stripPoints: [peak], userAssisted: true, lvotView: preservedLvotView }),
    } : undefined,
  };
}

export function deleteAutoVtiKnot(
  ms: Measurement, index: number, hud: SimOutput, opts: RecomputeEditOptions,
): RecomputeEditResult | null {
  if (!ms.editKnots || ms.editKnots.length <= 3 || index <= 0 || index >= ms.editKnots.length - 1) return null;
  const knots = measurementGeometryOn(ms, hud, ms.editKnots);
  if (!knots) return null;
  return reshapeAutoVti(ms, knots.filter((_, i) => i !== index), Math.min(index, knots.length - 2), hud, opts);
}

// Frozen hover and cine redraws can reuse a trace in its original coordinates.
const displayPaths = new WeakMap<Measurement, Point[]>();

/** Draw the same smooth path before and after the first edit. Only an explicit edit
 * replaces the dense geometry and the original numerical summary in the store. */
export function autoVtiPathOn(ms: Measurement, hud: SimOutput): Point[] | null {
  if (!ms.editKnots || ms.userEdited || !ms.captureStrip) return measurementGeometryOn(ms, hud);
  let path = displayPaths.get(ms);
  if (!path) {
    path = editedVtiCurve(ms.editKnots, ms.captureStrip, ms.measurementId === 'mitral-vti')?.geometry ?? ms.geometry;
    displayPaths.set(ms, path);
  }
  return measurementGeometryOn(ms, hud, path);
}

/** Project the double click onto the painted contour, never the flyback between screen edges. */
export function insertAutoVtiKnot(
  ms: Measurement, p: Point, hud: SimOutput, opts: RecomputeEditOptions, radius = 6,
): RecomputeEditResult | null {
  if (!ms.editKnots || ms.editKnots.length >= 20 || hud.strip.kind !== 'spectral') return null;
  const knots = measurementGeometryOn(ms, hud, ms.editKnots);
  const line = autoVtiPathOn(ms, hud);
  if (!knots || !line) return null;
  const { strip } = hud;
  let best: Point | undefined, distance = radius;
  for (let i = 1; i < line.length; i++) {
    const a = line[i - 1]!, b = line[i]!;
    const dx = b.x - a.x + (b.x < a.x ? strip.width : 0), dy = b.y - a.y;
    const px = p.x - a.x + (b.x < a.x && p.x < strip.x + strip.width / 2 ? strip.width : 0);
    const t = Math.min(1, Math.max(0, (px * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy)));
    const d = Math.hypot(px - t * dx, p.y - a.y - t * dy);
    if (d < distance) {
      best = { x: wrapStripX(a.x + t * dx, strip), y: a.y + t * dy };
      distance = d;
    }
  }
  if (!best) return null;
  const minGap = Math.min(radius, 1.5);
  if (
    knots.some(k => {
      const dx = Math.abs(k.x - best!.x);
      return Math.hypot(Math.min(dx, strip.width - dx), k.y - best!.y) < minGap;
    })
  ) return null;
  const index = knots.findIndex(k => vtiDeltaS(best!, k, strip) > 0);
  if (index <= 0) return null;
  const next = [...knots];
  next.splice(index, 0, best);
  return reshapeAutoVti(ms, next, index, hud, opts);
}
