import { pisaDirection, pisaTargetFor } from '@/clinical/pisa';
import { evaluateCapture, specFor } from '@/app/measurementCapture';
import { circularArea, rvVolumeFromAreaMl } from '@/clinical/formulas';
import { mitralPhtArea } from '@/education/report';
import type { FrameAcquisition, PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import { polygonAreaCm2 } from '@/simulator/measurements/contourMath';
import { signedVelocityMps, velocityEvidence, velocityReadingMps } from '@/simulator/measurements/stripPoint';
import { discProfileFromContour, lvReferenceLengthCm, openAnnularTrace, volumeFromProfileMl } from '@/simulator/measurements/simpson';
import type { Measurement } from '@/simulator/measurements/types';
import type { ImagingModality } from '@/simulator/renderer/types';
import { estimateStripBeatIndex, stripColumnBeforeMove, stripColumnPhase } from './measurementGeometry';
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
  color: { scaleMps: number; baselineShiftMps: number; invert?: boolean };
}

export interface RecomputeEditResult {
  patch: Partial<Measurement>;
  /** Updated vertex index in `patch.geometry` (can shift when manual VTI vertices reorder along x). */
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
 * Dense auto-traced contours/envelopes return 0 (no individual point dragging), and 3-point
 * deceleration slopes expose only the peak (0) and slope (1) points because point 2 is derived.
 */
export function editableVertexCount(ms: Measurement): number {
  if (isDenseAutoContour(ms)) return 0;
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
    const pts = measurementGeometryOn(ms, hud);
    if (!pts || pts.length < count) continue;
    for (let vi = 0; vi < count; vi++) {
      const q = pts[vi]!;
      const d2 = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
      if (d2 <= bestD2) {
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
  const currentPts = measurementGeometryOn(ms, hud);
  if (!currentPts || currentPts.length < editable) return null;

  const space: 'sector' | 'strip' = ms.captureStrip ? 'strip' : 'sector';
  const clamped = clampEditPoint(nextScreenPt, space, hud);
  if (space === 'strip' && stripColumnBeforeMove(hud.strip, clamped.x)) return null;
  const pts = currentPts.map((q) => ({ ...q }));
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
