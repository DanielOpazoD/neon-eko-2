import { pisaDirection, pisaTargetFor } from '@/clinical/pisa';
import { loadCaseById } from '@/cases';
import { circularArea, rvVolumeFromAreaMl } from '@/clinical/formulas';
import { frameBus } from '@/app/frameBus';
import { evaluateCapture, specFor, type CaptureExtras } from '@/app/measurementCapture';
import { useHudStore, useSimStore } from '@/app/store';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import type { SimOutput, StripInfo } from '@/simulator/core/protocol';
import { Structure } from '@/simulator/anatomy/tissue';
import { polygonAreaCm2 } from '@/simulator/measurements/contourMath';
import { reprojectGeometry } from '@/simulator/measurements/geometry';
import { signedVelocityMps, velocityEvidence, velocityReadingMps } from '@/simulator/measurements/stripPoint';
import { discProfileFromContour, lvReferenceLengthCm, openAnnularTrace, volumeFromProfileMl } from '@/simulator/measurements/simpson';
import { OBLIQUE_A2C, showsAorticOutflow } from '@/simulator/measurements/simpsonPlane';
import type { Measurement } from '@/simulator/measurements/types';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import { MODALITIES } from '@/simulator/renderer/modality';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import { MEASUREMENT_SPECS, type MeasurementSpec } from '@/simulator/measurements/protocol';
import {
  CMM_VP_ID,
  colorPisaAliasingVelocityMps,
  computeDecelerationTime,
  computeLinearCm,
  computeMModeExcursionCm,
  computeMModeSlopeCmps,
  envelopePeakIndex,
  estimateStripBeatIndex,
  isPhtMeasurementId,
  OBLIQUE_BLIND_MESSAGE,
  resampleManualVti,
  resolveAutoVtiRange,
  stripColumnPhase,
  stripDeltaS,
  stripVelocityAtY,
  summarizeManualVti,
  toolActsAt,
  type StripSweep,
} from './measurementGeometry';

import { autoVtiGeometry } from './autoVti';
import { outflowWarning } from './autoMeasurementRunners';
import { measuredOnImage, nextChainSpecId } from '../console/measureContext';
import { pendingStripPoints, reprojectStripGeometry } from './measurementPlacement';
import { examClosed, modePolicy } from '@/app/modePolicy';
import type { ImagingModality } from '@/simulator/renderer/types';

export {
  CMM_VP_ID,
  colorPisaAliasingVelocityMps,
  computeDecelerationTime,
  computeLinearCm,
  computeMModeExcursionCm,
  computeMModeSlopeCmps,
  isPhtMeasurementId,
  OBLIQUE_BLIND_MESSAGE,
  PHT_FROM_DT_FACTOR,
  pressureHalfTimeFromDtMs,
  resampleManualVti,
  resolveAutoVtiRange,
  splitWrappedStripSegments,
  stripDeltaS,
  stripVelocityAtY,
  stripYForValue,
  summarizeManualVti,
  toolActsAt,
} from './measurementGeometry';
export {
  commitAutoChamberVolume,
  commitAutoIvc,
  commitAutoLaVolume,
  commitAutoPlax,
  runAutoChamberVolume,
  runAutoDopplerTarget,
  runAutoIvc,
  runAutoLaVolume,
  runAutoRaArea,
  runAutoLvotGate,
  runAutoPlax,
  runAutoSpectralVti,
  runAutoStripMeasure,
} from './autoMeasurementRunners';

export interface PendingMeasurement {
  points: { x: number; y: number }[];
  captureSector?: SectorMapping;
  /** The strip the points of a strip tool were placed on: redrawn at another size, they follow their seconds and m/s. */
  captureStrip?: StripInfo;
  context?: string;
}

/**
 * After a labelled measurement, arm the next one of its sequence not yet taken on this image (E → A → TD E), or put the
 * tool down. The view narrows the sequence only where the mode shows it, so the exam's sequence does not name the view.
 */
function advanceMeasureChain(specId: string, modality: ImagingModality, hud: SimOutput): void {
  const st = useSimStore.getState();
  const onImage = st.measurements.filter((ms) => measuredOnImage(ms, hud));
  const viewId = modePolicy(st.mode).showViewFeedback ? (hud.view?.bestViewId ?? null) : null;
  st.setActiveMeasurement(nextChainSpecId(specId, modality, onImage, viewId));
}

/** The peak a slope spec starts from: TD E and mitral PHT from E, AR PHT from AR Vmax. */
const SLOPE_PEAK_SPEC: Readonly<Record<string, string>> = {
  'mitral-dt': 'mitral-e',
  'mitral-pht': 'mitral-e',
  'ar-pht': 'ar-vmax',
};

/**
 * The peak measurement (id + reprojected point) an armed slope spec starts from when already measured
 * on this frozen strip. Returning the measurement id lets `DisplayCanvas` invalidate a stale seed if
 * the learner deletes `mitral-e` or `ar-vmax` while the slope tool stays armed.
 */
export function slopeSeedMeasurement(
  specId: string | null,
  measurements: readonly Measurement[],
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'strip' | 'frameId' | 'cineWindow'>,
): { id: string; point: { x: number; y: number } } | null {
  const peakId = specId ? SLOPE_PEAK_SPEC[specId] : undefined;
  if (!peakId || !hud.frozen || hud.strip.kind !== 'spectral') return null;
  for (let i = measurements.length - 1; i >= 0; i--) {
    const m = measurements[i]!;
    if (m.measurementId !== peakId || !m.captureStrip || !m.geometry[0] || !measuredOnImage(m, hud)) continue;
    const point = reprojectStripGeometry([m.geometry[0]], m.captureStrip, hud.strip)?.[0];
    if (point) return { id: m.id, point };
  }
  return null;
}

/**
 * The first point of an armed slope spec when its peak is already measured on this frozen strip: the newest E (or AR
 * Vmax) moved onto the strip on screen. After E and A the sequence armed TD E and asked for the E peak again (strip
 * clicks for E/A/TD 4, AR Vmax + PHT 3); seeded, the learner clicks only the slope end (3 and 2), and DT is read from
 * the same beat as E. Null when that peak is not on this strip.
 */
export function slopeSeedPoint(
  specId: string | null,
  measurements: readonly Measurement[],
  hud: Pick<SimOutput, 'frozen' | 'acquisition' | 'strip' | 'frameId' | 'cineWindow'>,
): { x: number; y: number } | null {
  return slopeSeedMeasurement(specId, measurements, hud)?.point ?? null;
}

/**
 * The protocol PHT a free «TD / PHT» slope on a CW strip stands for: AR PHT when the cursor line crosses the aortic
 * valve or root, mitral PHT when it crosses the mitral leaflets or the left atrium instead, if that spec fits the
 * recognised view (mitral PHT at A4C/A3C, AR PHT at A5C/A3C). Stored as a free DT, a right slope was compared with the
 * PHT truth at «Corregir» (MS: DT 690 ms vs PHT 200 ms, 245 % off, 0 points) and the report gave no MVA. The left
 * ventricle is on every apical line, so it names neither: at A3C a mitral inflow line was taken for AR. Only where the
 * mode shows the view, so the exam does not name it.
 */
export function freeSlopePhtSpec(
  hud: Pick<SimOutput, 'view' | 'gate'>,
  acquiredMode: ImagingModality,
  showViewFeedback: boolean,
): MeasurementSpec | undefined {
  const viewId = hud.view?.bestViewId;
  const line = hud.gate?.lineStructures;
  if (!showViewFeedback || acquiredMode !== 'cw' || !viewId || !line) return undefined;
  const crosses = (structures: Structure[]) => structures.some((s) => line.includes(s));
  const id = crosses(AORTIC_PHT_LINE) ? 'ar-pht' : crosses(MITRAL_PHT_LINE) ? 'mitral-pht' : undefined;
  return MEASUREMENT_SPECS.find(
    (s) => s.id === id && s.tool === 'slope' && s.modalities.includes('cw') && s.views.includes(viewId),
  );
}

/** Structures that make a CW line an aortic one; a mitral line through the orifice crosses neither. */
const AORTIC_PHT_LINE = [Structure.AorticValve, Structure.AorticRoot];
/** Structures that make a CW line a mitral one, once it is not aortic (an apical AR line may reach the atrium behind the root). */
const MITRAL_PHT_LINE = [Structure.MitralAnterior, Structure.MitralPosterior, Structure.LaCavity];

/** The PW sample volume of a mitral inflow (the `mitral-dt` placement): where a free PW slope is an E deceleration. */
const MITRAL_PW_GATE: readonly number[] = [Structure.LvCavity, Structure.MitralAnterior, Structure.MitralPosterior];

/**
 * Whether a slope measures the mitral E deceleration (TD E, mitral PHT, or a free slope on a mitral PW or CW strip),
 * which falls far below three quarters of E within diastole. An AR slope does not: a mild AR with a PHT of 600 ms is
 * still at about 75 % of its Vmax at the end of a 500 ms diastole.
 */
export function mitralSlope(
  specId: string | null | undefined,
  hud: Pick<SimOutput, 'gate'>,
  acquiredMode: ImagingModality,
): boolean {
  if (specId) return specId === 'mitral-dt' || specId === 'mitral-pht';
  const g = hud.gate;
  if (!g) return false;
  if (acquiredMode === 'cw')
    return !g.lineStructures.some((x) => AORTIC_PHT_LINE.includes(x)) && g.lineStructures.some((x) => MITRAL_PHT_LINE.includes(x));
  return acquiredMode === 'pw' && MITRAL_PW_GATE.includes(g.structure);
}

/**
 * A slope end too close to the peak to extrapolate: the line to the baseline runs over a velocity drop of a few
 * percent, and a re-clicked E gave a DT of 1–3 s. Any slope must fall below 90 % of its peak; a mitral one below 75 %.
 * Only a falling end after the peak: any other end is no slope at all, and the first point is not kept for it (a stray
 * first click near the baseline would otherwise stay for good).
 */
export function slopeEndTooHigh(
  a: { x: number; y: number },
  b: { x: number; y: number },
  strip: Pick<StripInfo, 'y' | 'height' | 'topValue' | 'bottomValue'> & StripSweep,
  mitral: boolean,
): boolean {
  const v0 = Math.abs(stripVelocityAtY(a.y, strip));
  const v1 = Math.abs(stripVelocityAtY(b.y, strip));
  return v1 < v0 && stripDeltaS(a, b, strip) > 0 && v1 > (mitral ? 0.75 : 0.9) * v0;
}

function rejectObliqueSimpson(hud: SimOutput, pend: PendingMeasurement, redraw: () => void): boolean {
  const st = useSimStore.getState();
  const id = st.activeMeasurementId;
  if (id && id !== 'lv-edv-simpson' && id !== 'lv-esv-simpson') return false;
  const msg = modePolicy(st.mode).showViewFeedback ? OBLIQUE_A2C.message : OBLIQUE_BLIND_MESSAGE;
  if (hud.view?.bestViewId === 'a2c' && showsAorticOutflow(hud.structure, hud.polar)) {
    pend.points = [];
    st.setError(msg);
    redraw();
    return true;
  }
  if (st.error === OBLIQUE_A2C.message || st.error === OBLIQUE_BLIND_MESSAGE) st.setError(null);
  return false;
}

/** Handles clicks on the ultrasound canvas when any measurement tool is armed. */
export function handleMeasurementToolClick(
  p: { x: number; y: number },
  detail: number,
  hud: SimOutput,
  pend: PendingMeasurement,
  redrawOverlay: () => void,
): void {
  const st = useSimStore.getState();
  // a click where the armed tool does not measure does nothing, as before
  if (!toolActsAt(st.activeTool, p, hud)) return;
  // calipers go on a frozen image, as on a scanner: a click on the live image freezes it, and the points go on the frame
  // it froze on. Live, each end of a two-click tool landed on another frame or another sweep, and the measurement
  // recorded the frame and phase of the second
  if (!hud.frozen) {
    if (!st.frozen) st.toggleFreeze();
    return;
  }
  const m = hud.sector;
  const strip = hud.strip;
  // a caliper on the M-mode trace is a strip measurement: a vertical caliper read in depth on the column clicked
  const onTrace = st.activeTool === 'caliper' && strip.kind === 'm-mode' && p.y >= strip.y;
  // both ends go on the same image: a second click on the other one starts the caliper there
  if (st.activeTool === 'caliper' && pend.points.length === 1 && (pend.captureSector === undefined) !== onTrace)
    pend.points = [];
  const sectorTool = (st.activeTool === 'caliper' && !onTrace) || st.activeTool === 'simpson' || st.activeTool === 'area';
  if (sectorTool) {
    pend.points = reprojectGeometry(pend.points, pend.captureSector, m);
    pend.captureSector = { ...m };
    pend.captureStrip = undefined;
  } else {
    // the image bar wrapping after the first click, or a rotated tablet, redraws the strip at another size
    if (pend.captureStrip) pend.points = pendingStripPoints(pend.points, pend.captureStrip, strip);
    pend.captureSector = undefined;
    pend.captureStrip = { ...strip };
  }
  const acquiredMode = hud.acquisition?.modality ?? st.modality;
  const armedSpec = specFor(st.activeMeasurementId);
  const spec =
    armedSpec ??
    (st.activeTool === 'slope'
      ? freeSlopePhtSpec(hud, acquiredMode, modePolicy(st.mode).showViewFeedback)
      : undefined);
  // Preserve 'color' for Color-specific protocol specs (vena contracta, PISA); collapse to '2d' for 2D/free measurements.
  const modality =
    acquiredMode === 'color' && spec?.modalities.includes('color')
      ? 'color'
      : acquiredMode === 'color'
        ? '2d'
        : acquiredMode;
  const redraw = () => {
    redrawOverlay();
    useHudStore.getState().setHud({ ...hud });
  };
  const record = (
    ms: Omit<
      Measurement,
      | 'id'
      | 'createdAt'
      | 'frameId'
      | 'phase'
      | 'timeS'
      | 'sourceViewId'
      | 'viewScore'
      | 'imageQualityScore'
      | 'userAssisted'
      | 'referenceGuidelineIds'
      | 'measurementId'
      | 'technique'
    >,
    extras: CaptureExtras = {},
    as: MeasurementSpec | undefined = spec,
    replaceId?: string,
  ) => {
    // pending points go before the store update: the store subscription redraws the overlay synchronously, and
    // with the points still pending their cyan crosses covered the measurement's yellow ones until the next frozen
    // frame (80 ms), which the caliper E2E read as a crosshair drawn elsewhere
    pend.points = [];
    pend.captureSector = undefined;
    pend.captureStrip = undefined;
    const id = replaceId ?? `m${Date.now().toString(36)}${Math.floor(Math.random() * 1e4)}`;
    const saved: Measurement = {
      ...ms,
      captureSector: sectorTool ? { ...m } : undefined,
      captureStrip: sectorTool ? undefined : { ...strip },
      acquisition: pisaTargetFor(as?.id) && hud.acquisition?.color
        ? { ...hud.acquisition, color: resolveFrozenColorSettings(hud.acquisition.color, st.color) }
        : hud.acquisition,
      beatIndex:
        ms.beatIndex ?? (sectorTool ? hud.beatIndex : estimateStripBeatIndex(hud, ms.geometry, ms.kind)),
      rrS: hud.rrS,
      ...(as?.id === 'mitral-vti' && ms.modality === 'cw'
        ? { mitralCwRhythm: loadCaseById(hud.acquisition?.caseId ?? st.caseId).rhythm.type } : {}),
      label: as ? as.label : ms.label,
      measurementId: as ? as.id : null,
      technique: evaluateCapture(
        as,
        hud,
        acquiredMode,
        hud.acquisition?.phaseMarks ?? st.phaseMarks,
        extras,
      ),
      id,
      createdAt: new Date().toISOString(),
      frameId: hud.frameId,
      phase: extras.phase ?? hud.phase,
      timeS: hud.timeS,
      sourceViewId: hud.view?.bestViewId ?? null,
      viewScore: hud.view?.score ?? null,
      imageQualityScore: hud.view ? Math.round(hud.view.components.gain * 100) : null,
      userAssisted: extras.userAssisted ?? false,
      referenceGuidelineIds: as ? as.referenceIds : ['ase-tte-2019'],
    };
    if (replaceId) st.updateMeasurement(replaceId, saved);
    else st.addMeasurement(saved);
    return id;
  };
  const commit = (ms: Parameters<typeof record>[0], extras: CaptureExtras = {}) => {
    record(ms, extras);
    // a free tool read as a protocol measurement stays armed, for the next beat
    if (armedSpec) advanceMeasureChain(armedSpec.id, modality, hud);
  };
  const velocityUnits = MODALITIES[modality].velocityUnits;
  const velocityScale = velocityUnits === 'cm/s' ? 100 : 1;

  if (onTrace) {
    pend.points.push(pend.points.length ? { x: pend.points[0]!.x, y: p.y } : p);
    if (pend.points.length === 2) {
      const [a, b] = pend.points as [{ x: number; y: number }, { x: number; y: number }];
      commit(
        { kind: 'linear', label: 'Distancia (modo M)', value: computeMModeExcursionCm(a, b, strip), units: 'cm', modality,
          geometry: [a, b] },
        // ED/ES are judged on the column measured, not on the frozen frame
        { phase: stripColumnPhase(hud, a.x) ?? undefined, stripPoints: [a, b] },
      );
    }
    redraw();
    return;
  }
  if (st.activeTool === 'caliper') {
    if (p.y >= m.height) return;
    pend.points.push(p);
    if (pend.points.length === 2) {
      const [a, b] = pend.points as [{ x: number; y: number }, { x: number; y: number }];
      const cm = computeLinearCm(a, b, m.pxPerCm);
      // the frozen colour map re-wraps at the live baseline: read v_a where the drawn aliasing boundary is
      const colorAcq = hud.frozen && hud.acquisition?.color
        ? resolveFrozenColorSettings(hud.acquisition.color, st.color)
        : (hud.acquisition?.color ?? st.color);
      const target = pisaTargetFor(spec?.id);
      const derived: Record<string, number> | undefined =
        target
          ? { aliasingVelocityMps: colorPisaAliasingVelocityMps(colorAcq, target, pisaDirection(target, hud.view?.bestViewId)) }
          : spec?.id === 'lvot-diameter'
            ? { areaCm2: circularArea(cm) }
            : undefined;
      commit(
        {
          kind: 'linear',
          label: 'Distancia',
          value: cm,
          units: 'cm',
          modality,
          geometry: [a, b],
          ...(target && hud.pisaFlowMlps ? { pisaFlowMlps: hud.pisaFlowMlps[target] } : {}),
          ...(derived ? { derived } : {}),
        },
        { segment: [a, b] },
      );
    }
    redraw();
    return;
  }
  if (st.activeTool === 'velocity') {
    if (strip.kind !== 'spectral' || p.y < strip.y) return;
    const signedMps = signedVelocityMps(hud, p.y);
    const v = velocityReadingMps(spec?.id, signedMps);
    commit(
      {
        kind: 'velocity',
        label: 'Velocidad',
        value: v * velocityScale,
        units: velocityUnits,
        modality,
        geometry: [p],
        derived: velocityEvidence(hud, spec?.id, modality, p.x, signedMps),
      },
      { stripPoints: [p], phase: stripColumnPhase(hud, p.x) ?? undefined },
    );
    return;
  }
  if (st.activeTool === 'time') {
    if (strip.kind === null || p.y < strip.y) return;
    pend.points.push(p);
    if (pend.points.length === 2) {
      const [a, b] = pend.points as [{ x: number; y: number }, { x: number; y: number }];
      const ms = Math.abs(stripDeltaS(a, b, strip)) * 1000;
      commit({
        kind: 'time',
        label: 'Tiempo',
        value: ms,
        units: 'ms',
        modality,
        geometry: [a, b],
      }, { stripPoints: [a, b], phase: stripColumnPhase(hud, a.x) ?? undefined });
    }
    redraw();
    return;
  }
  if (st.activeTool === 'slope') {
    // deceleration time: first click on the peak, second on the slope; extrapolated to the baseline
    if (strip.kind !== 'spectral' || p.y < strip.y) return;
    pend.points.push(p);
    if (pend.points.length === 2) {
      const [a, b] = pend.points as [{ x: number; y: number }, { x: number; y: number }];
      if (slopeEndTooHigh(a, b, strip, mitralSlope(spec?.id, hud, acquiredMode))) {
        // a click that barely leaves the peak: the first point (the seeded E) stays, and the learner clicks lower
        pend.points = [a];
        redraw();
        return;
      }
      const dt = computeDecelerationTime(a, b, strip, spec?.id);
      if (dt) {
        const isPht = isPhtMeasurementId(spec?.id);
        commit({
          kind: 'time',
          label: isPht ? 'Tiempo de hemipresión (PHT)' : 'Tiempo de desaceleración',
          value: dt.valueMs,
          units: 'ms',
          modality,
          geometry: [a, b, dt.intercept],
          derived: isPht ? { peakMps: dt.peakMps, dtMs: dt.dtMs } : { peakMps: dt.peakMps },
        });
      } else pend.points = [];
    }
    redraw();
    return;
  }
  if (st.activeTool === 'tapse') {
    if (strip.kind !== 'm-mode' || p.y < strip.y) return;
    pend.points.push(p);
    if (pend.points.length === 2) {
      const [a, b] = pend.points as [{ x: number; y: number }, { x: number; y: number }];
      if (spec?.id === CMM_VP_ID) {
        // Vp: the same two clicks, read as the slope of the aliasing front
        const vp = computeMModeSlopeCmps(a, b, strip);
        if (vp !== null)
          commit({ kind: 'velocity', label: 'Vp', value: vp, units: 'cm/s', modality, geometry: [a, b] });
        else pend.points = [];
        redraw();
        return;
      }
      const cm = computeMModeExcursionCm(a, b, strip);
      commit({
        kind: 'linear',
        label: 'Excursión (modo M)',
        value: cm,
        units: 'cm',
        modality,
        geometry: [a, b],
      }, { stripPoints: [a, b], phase: stripColumnPhase(hud, a.x) ?? undefined });
    }
    redraw();
    return;
  }
  if (st.activeTool === 'simpson' || st.activeTool === 'area') {
    if (p.y >= m.height) return;
    if (st.activeTool === 'simpson' && !pend.points.length && rejectObliqueSimpson(hud, pend, redrawOverlay)) return;
    if (detail >= 2 && pend.points.length >= (st.activeTool === 'area' ? 3 : 5)) {
      finalizePendingMeasurement(hud, pend, redrawOverlay);
      return;
    }
    pend.points.push(p);
    redraw();
    return;
  }
  if (st.activeTool === 'auto-vti') {
    if (strip.kind !== 'spectral' || p.y < strip.y) return;
    pend.points.push(p);
    if (pend.points.length === 2) {
      const [a, b] = pend.points as [{ x: number; y: number }, { x: number; y: number }];
      pend.points = [];
      pend.captureSector = undefined;
      pend.captureStrip = undefined;
      const range = resolveAutoVtiRange(a, b, strip);
      if (range.crossesHead || !(range.dtS > 0)) {
        redraw();
        return;
      }
      const x0 = Math.round(range.start.x - strip.x);
      const x1 = Math.round(range.end.x - strip.x);
      void frameBus
        .request({
          kind: 'autoTrace',
          outflow: spec?.id === 'mr-vti' ? 'mitral-regurgitation' :
            spec?.id === 'av-vti' ? 'aortic' : spec?.id === 'lvot-vti' ? 'lvot' : undefined,
          x0,
          x1,
        })
        .then((res) => {
          const now = useSimStore.getState();
          if (
            !res ||
            res.kind !== 'autoTrace' ||
            now.sessionEpoch !== st.sessionEpoch ||
            now.activeMeasurementId !== st.activeMeasurementId ||
            now.activeTool !== st.activeTool ||
            !now.frozen ||
            now.mode !== st.mode || examClosed(now) ||
            hud.strip.headTimeS !== useHudStore.getState().hud?.strip.headTimeS ||
            hud.acquisition?.stripAcquisitionId !==
              useHudStore.getState().hud?.acquisition?.stripAcquisitionId
          )
            return;
          if (res.failure) {
            useSimStore.getState().setError(outflowWarning(res.failure, st.mode === 'exam'));
            return;
          }
          const trace = autoVtiGeometry(res, strip);
          if (!trace) return;
          const s = summarizeEnvelope(res.velocitiesMps, res.secondsPerColumn);
          const beatIndex = estimateStripBeatIndex(hud, trace.geometry, 'vti');
          const autoVtiId = record(
            {
              kind: 'vti',
              label: 'VTI auto',
              value: s.vtiCm,
              units: 'cm',
              modality,
              ...trace,
              beatIndex,
              derived: {
                vmaxMps: s.vmaxMps,
                meanGradientMmHg: s.meanGradientMmHg,
                peakGradientMmHg: s.peakGradientMmHg,
              },
            },
            { userAssisted: true },
          );
          // Repair an orphaned automatic peak after re-tracing the same frozen beat.
          // Never rebind a caliper the learner placed or adjusted independently.
          const peakId = spec?.id === 'av-vti' ? 'av-vmax' : spec?.id === 'mr-vti' ? 'mr-vmax' : null;
          const vmaxSpec = specFor(peakId);
          if (modality === 'cw' && vmaxSpec) {
            const { measurements } = useSimStore.getState();
            const prior = measurements.find(ms => ms.measurementId === peakId &&
              ms.beatIndex === beatIndex && measuredOnImage(ms, hud));
            if (!prior || (prior.userAssisted && !prior.userEdited && prior.autoVtiId &&
                prior.frameId === hud.frameId && prior.captureStrip?.headTimeS === strip.headTimeS &&
                !measurements.some(m => m.id === prior.autoVtiId))) {
              record(
                { kind: 'velocity', label: vmaxSpec.label, value: s.vmaxMps * velocityScale, units: velocityUnits, modality,
                  geometry: [trace.geometry[envelopePeakIndex(res.velocitiesMps)]!], beatIndex, autoVtiId,
                  derived: { gradientMmHg: s.peakGradientMmHg } },
                { userAssisted: true },
                vmaxSpec, prior?.id,
              );
            }
          }
          // Return the frozen canvas to direct manipulation, including after free Auto.
          if (armedSpec) advanceMeasureChain(armedSpec.id, modality, hud);
          else now.setActiveTool('none');
          redraw();
        })
        .catch((e: unknown) => {
          // a dead or reloaded worker rejects (client.ts): the measurement is simply not taken
          console.warn('auto-trace request failed', e instanceof Error ? e.message : e);
        });
    }
    redraw();
    return;
  }
  if (st.activeTool === 'vti') {
    if (strip.kind !== 'spectral' || p.y < strip.y) return;
    if (detail >= 2 && pend.points.length >= 2) {
      finalizePendingMeasurement(hud, pend, redrawOverlay);
      return;
    }
    pend.points.push(p);
    redraw();
  }
}

/**
 * Commit an open multi-point trace (`simpson` ≥ 5 points, or manual `vti` ≥ 2 points) from
 * double-click, the Enter key, or the "Finalizar" button through one single code path.
 */
export function finalizePendingMeasurement(
  hud: SimOutput,
  pend: PendingMeasurement,
  redrawOverlay: () => void,
): boolean {
  const st = useSimStore.getState();
  if (!hud.frozen) return false;
  const spec = specFor(st.activeMeasurementId);
  const acquiredMode = hud.acquisition?.modality ?? st.modality;
  const modality =
    acquiredMode === 'color' && spec?.modalities.includes('color')
      ? 'color'
      : acquiredMode === 'color'
        ? '2d'
        : acquiredMode;
  const m = hud.sector;
  const strip = hud.strip;

  const commitMulti = (
    sectorTool: boolean,
    ms: Omit<
      Measurement,
      | 'id'
      | 'createdAt'
      | 'frameId'
      | 'phase'
      | 'timeS'
      | 'sourceViewId'
      | 'viewScore'
      | 'imageQualityScore'
      | 'userAssisted'
      | 'referenceGuidelineIds'
      | 'measurementId'
      | 'technique'
    >,
    extras: CaptureExtras = {},
  ) => {
    pend.points = [];
    pend.captureSector = undefined;
    pend.captureStrip = undefined;
    st.addMeasurement({
      ...ms,
      captureSector: sectorTool ? { ...m } : undefined,
      captureStrip: sectorTool ? undefined : { ...strip },
      acquisition: hud.acquisition,
      beatIndex:
        ms.beatIndex ?? (sectorTool ? hud.beatIndex : estimateStripBeatIndex(hud, ms.geometry, ms.kind)),
      rrS: hud.rrS,
      ...(spec?.id === 'mitral-vti' && ms.modality === 'cw'
        ? { mitralCwRhythm: loadCaseById(hud.acquisition?.caseId ?? st.caseId).rhythm.type } : {}),
      label: spec ? spec.label : ms.label,
      measurementId: spec ? spec.id : null,
      technique: evaluateCapture(
        spec,
        hud,
        acquiredMode,
        hud.acquisition?.phaseMarks ?? st.phaseMarks,
        extras,
      ),
      id: `m${Date.now().toString(36)}${Math.floor(Math.random() * 1e4)}`,
      createdAt: new Date().toISOString(),
      frameId: hud.frameId,
      phase: extras.phase ?? hud.phase,
      timeS: hud.timeS,
      sourceViewId: hud.view?.bestViewId ?? null,
      viewScore: hud.view?.score ?? null,
      imageQualityScore: hud.view ? Math.round(hud.view.components.gain * 100) : null,
      userAssisted: extras.userAssisted ?? false,
      referenceGuidelineIds: spec ? spec.referenceIds : ['ase-tte-2019'],
    });
    if (spec) advanceMeasureChain(spec.id, modality, hud);
    redrawOverlay();
    useHudStore.getState().setHud({ ...hud });
  };

  if ((st.activeTool === 'area' || spec?.id === 'ra-area') && pend.points.length >= (st.activeTool === 'area' ? 3 : 5)) {
    const pts = reprojectGeometry(pend.points, pend.captureSector, m);
    const area = polygonAreaCm2(pts, m.pxPerCm);
    if (!(area > 0)) return false;
    commitMulti(true, { kind: 'area', label: 'Área', value: area, units: 'cm²', modality, geometry: pts }, { contour: pts });
    return true;
  }
  if (st.activeTool === 'simpson' && pend.points.length >= 5) {
    if (rejectObliqueSimpson(hud, pend, redrawOverlay)) return false;
    const pts = [...openAnnularTrace(reprojectGeometry(pend.points, pend.captureSector, m))];
    const prof = discProfileFromContour(pts, m.pxPerCm, 20, spec?.id === 'la-volume' ? 'annular-normal' : 'apex');
    if (!prof) {
      pend.points = [];
      redrawOverlay();
      return false;
    }
    const isRv = spec?.id === 'rv-edv' || spec?.id === 'rv-esv';
    const areaCm2 = polygonAreaCm2(pts, m.pxPerCm);
    const vol = isRv && areaCm2 > 0 ? rvVolumeFromAreaMl(areaCm2) : volumeFromProfileMl(prof);
    const trueL = isRv || spec?.id === 'la-volume'
      ? undefined : lvReferenceLengthCm(st.lvLengthCm, st.truth?.lv.mapseCm, spec?.phase);
    commitMulti(
      true,
      {
        kind: 'volume',
        label: isRv ? 'Volumen VD (2D)' : 'Volumen VI (Simpson monoplano)',
        value: vol,
        units: 'mL',
        modality,
        geometry: pts,
        derived: {
          longAxisCm: prof.longAxisCm,
          discs: prof.diametersCm.length,
          ...(areaCm2 > 0 ? { areaCm2 } : {}),
        },
      },
      { contour: pts, longAxisCm: prof.longAxisCm, trueLongAxisCm: trueL },
    );
    return true;
  }

  const vtiPts =
    st.activeTool === 'vti' && pend.captureStrip
      ? pendingStripPoints(pend.points, pend.captureStrip, strip)
      : pend.points;
  if (st.activeTool === 'vti' && strip.kind === 'spectral' && vtiPts.length >= 2) {
    const { sorted, summary: s } = summarizeManualVti(vtiPts, strip, spec?.id === 'mitral-vti');
    commitMulti(
      false,
      {
        kind: 'vti',
        label: 'VTI',
        value: s.vtiCm,
        units: 'cm',
        modality,
        geometry: sorted,
        derived: {
          vmaxMps: s.vmaxMps,
          meanGradientMmHg: s.meanGradientMmHg,
          peakGradientMmHg: s.peakGradientMmHg,
        },
      },
      { stripPoints: sorted },
    );
    return true;
  }

  return false;
}
