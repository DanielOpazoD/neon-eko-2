import type { SimStore } from '@/app/store';
import { colorPisaAliasingVelocityMps, pisaEroaCm2, pisaFlowRateMlps } from '@/clinical/formulas';
import { pisaDirection, pisaTargetFor, type PisaTarget } from '@/clinical/pisa';
import { aggregateValidProtocolMeasurement } from '@/education/multiBeat';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import { sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import type { SimOutput } from '@/simulator/core/protocol';
import { polygonAreaCm2 } from '@/simulator/measurements/contourMath';
import type { MeasurementTool } from '@/simulator/measurements/protocol';
import { isSignedVelocity, signedVelocityMps, velocityReadingMps } from '@/simulator/measurements/stripPoint';
import { discProfileFromContour, volumeFromProfileMl } from '@/simulator/measurements/simpson';
import { MODALITIES } from '@/simulator/renderer/modality';
import type { ImagingModality } from '@/simulator/renderer/types';
import {
  CMM_VP_ID,
  computeDecelerationTime,
  computeLinearCm,
  computeMModeExcursionCm,
  computeMModeSlopeCmps,
  isPhtMeasurementId,
  mitralSlope,
  resolveAutoVtiRange,
  slopeEndTooHigh,
  stripDeltaS,
  stripVelocityAtY,
  summarizeManualVti,
  toolActsAt,
} from './measurementTools';

export interface LivePreview {
  /** Preview shape rendered on the overlay canvas in cyan. */
  shape: 'line' | 'ray' | 'guide' | 'span' | 'polyline' | 'contour';
  /** Upstream half of the isovelocity shell, in displayed sector pixels. */
  hemisphere?: { radiusPx: number; startRad: number; endRad: number };
  /** Geometry vertices for the preview shape. */
  points: { x: number; y: number }[];
  /** Live clinical readout chip drawn near the cursor. */
  label: string;
  /** Anchor pixel for the live readout chip. */
  anchor: { x: number; y: number };
  /** Horizontal `[x0, x1]` bands for `span` previews (2 bands when wrapping across `W → 0`). */
  spans?: readonly [number, number][];
  /** True when the live selection is invalid (e.g. crossing `headColumn`) and will not commit. */
  invalid?: boolean;
}

type PreviewState = Pick<SimStore, 'mode' | 'color' | 'measurements'>;
type PreviewFrame = Pick<SimOutput, 'sector' | 'acquisition'> & Partial<Pick<SimOutput, 'view'>>;
type Point = { x: number; y: number };

/** The guide depends only on the learner's endpoints, never the model's orifice or flow. */
export function pisaPreview(target: PisaTarget, p0: Point, p1: Point, hud: PreviewFrame, state?: PreviewState): LivePreview {
  const radiusPx = Math.hypot(p1.x - p0.x, p1.y - p0.y);
  const cm = computeLinearCm(p0, p1, hud.sector.pxPerCm);
  const axis = Math.atan2(p1.y - p0.y, p1.x - p0.x);
  const decimal = (v: number) => v.toFixed(2).replace('.', ',');
  let label = `${decimal(cm)} cm`;
  const color = hud.acquisition?.color && state
    ? resolveFrozenColorSettings(hud.acquisition.color, state.color) : hud.acquisition?.color ?? state?.color;
  if (state?.mode !== 'exam' && color && Number.isFinite(cm) && cm > 0) {
    const va = colorPisaAliasingVelocityMps(color, target, pisaDirection(target, hud.view?.bestViewId));
    if (Number.isFinite(va) && va > 0) {
      label += ` · Va ${Math.round(va * 100)} · Q ${Math.round(pisaFlowRateMlps(cm, va))} mL/s`;
      const peak = state && aggregateValidProtocolMeasurement(state.measurements, `${target}-vmax`);
      if (peak && Number.isFinite(peak.value) && peak.value > 0 &&
          peak.beats.every(m => m.modality === 'cw' && sameAcquisitionStudy(m.acquisition, hud.acquisition))) {
        label += ` · ORE ${decimal(pisaEroaCm2(cm, va, peak.value))} cm²`;
      }
    }
  }
  return {
    shape: 'line', points: [p0, p1], anchor: p1, label,
    hemisphere: { radiusPx, startRad: axis - Math.PI / 2, endRad: axis + Math.PI / 2 },
  };
}

/**
 * Pure real-time rubber-band preview & clinical readout while the pointer moves over a frozen
 * ultrasound display with an armed measurement tool. Uses the exact same clinical formulas as
 * `measurementTools.ts` so the live readout matches the committed value.
 */
export function computeLivePreview(
  tool: MeasurementTool | 'none',
  activeMeasurementId: string | null,
  pending: readonly { x: number; y: number }[],
  cursor: { x: number; y: number } | null,
  hud: PreviewFrame & Pick<SimOutput, 'frozen' | 'strip'> & Partial<Pick<SimOutput, 'gate'>>,
  liveModality: ImagingModality,
  state?: PreviewState,
): LivePreview | null {
  if (!hud.frozen || !cursor || tool === 'none') return null;
  if (!toolActsAt(tool, cursor, hud)) return null;

  const m = hud.sector;
  const strip = hud.strip;
  const modality = hud.acquisition?.modality ?? liveModality;

  if (tool === 'caliper') {
    if (pending.length !== 1) return null;
    const a = pending[0]!;
    const onTrace = (q: { y: number }) => strip.kind === 'm-mode' && q.y >= strip.y;
    if (onTrace(a) !== onTrace(cursor)) return null;
    if (onTrace(a)) {
      const cm = computeMModeExcursionCm(a, cursor, strip);
      return { shape: 'line', points: [a, { x: a.x, y: cursor.y }], label: `${cm.toFixed(2)} cm`, anchor: cursor };
    }
    const target = pisaTargetFor(activeMeasurementId);
    if (target && modality === 'color') return pisaPreview(target, a, cursor, hud, state);
    const cm = computeLinearCm(a, cursor, m.pxPerCm);
    return {
      shape: 'line',
      points: [a, cursor],
      label: `${cm.toFixed(2)} cm`,
      anchor: cursor,
    };
  }

  if (tool === 'tapse') {
    if (pending.length !== 1) return null;
    const a = pending[0]!;
    if (activeMeasurementId === CMM_VP_ID) {
      const vp = computeMModeSlopeCmps(a, cursor, strip);
      return {
        shape: 'line',
        points: [a, cursor],
        label: vp === null ? 'Vp' : `Vp ${Math.round(vp)} cm/s`,
        anchor: cursor,
      };
    }
    const cm = computeMModeExcursionCm(a, cursor, strip);
    return {
      shape: 'line',
      points: [a, { x: a.x, y: cursor.y }],
      label: `${cm.toFixed(2)} cm`,
      anchor: cursor,
    };
  }

  if (tool === 'time') {
    if (pending.length !== 1) return null;
    const a = pending[0]!;
    const ms = Math.abs(stripDeltaS(a, cursor, strip)) * 1000;
    return {
      shape: 'line',
      points: [a, { x: cursor.x, y: a.y }],
      label: `${Math.round(ms)} ms`,
      anchor: cursor,
    };
  }

  if (tool === 'velocity') {
    const vMps = velocityReadingMps(activeMeasurementId, signedVelocityMps(hud, cursor.y));
    const units = MODALITIES[modality].velocityUnits;
    const label =
      units === 'cm/s'
        ? `${Math.round(vMps * 100)} cm/s`
        : isSignedVelocity(activeMeasurementId)
        ? `${vMps.toFixed(2)} m/s`
        : `${vMps.toFixed(2)} m/s · ΔP ${(4 * vMps * vMps).toFixed(0)} mmHg`;
    return {
      shape: 'guide',
      points: [
        { x: strip.x, y: cursor.y },
        { x: strip.x + strip.width, y: cursor.y },
      ],
      label,
      anchor: cursor,
    };
  }

  if (tool === 'slope') {
    if (pending.length === 0) {
      const vMps = Math.abs(stripVelocityAtY(cursor.y, strip));
      return {
        shape: 'guide',
        points: [
          { x: strip.x, y: cursor.y },
          { x: strip.x + strip.width, y: cursor.y },
        ],
        label: `Pico ${vMps.toFixed(2)} m/s`,
        anchor: cursor,
      };
    }
    if (pending.length === 1) {
      const a = pending[0]!;
      const dt = computeDecelerationTime(a, cursor, strip, activeMeasurementId);
      // an end the click would ignore (too close to the peak) reads as one, not as a DT that is never saved
      if (!dt || slopeEndTooHigh(a, cursor, strip, mitralSlope(activeMeasurementId, { gate: hud.gate ?? null }, modality))) {
        return {
          shape: 'line',
          points: [a, cursor],
          label: 'Marca un punto más bajo y a la derecha',
          anchor: cursor,
        };
      }
      const isPht = isPhtMeasurementId(activeMeasurementId);
      return {
        shape: 'ray',
        points: [a, cursor, dt.intercept],
        label: `${isPht ? 'PHT' : 'TD'} ${Math.round(dt.valueMs)} ms`,
        anchor: cursor,
      };
    }
    return null;
  }

  if (tool === 'auto-vti') {
    if (pending.length !== 1) return null;
    const a = pending[0]!;
    const range = resolveAutoVtiRange(a, cursor, strip);
    if (range.crossesHead) {
      return {
        shape: 'span',
        points: [
          { x: a.x, y: strip.y },
          { x: cursor.x, y: strip.y + strip.height },
        ],
        label: 'No cruces la barra de barrido',
        anchor: cursor,
        invalid: true,
      };
    }
    const ms = range.dtS * 1000;
    const spans: [number, number][] = range.wrapped
      ? [
          [range.start.x, strip.x + strip.width],
          [strip.x, range.end.x],
        ]
      : [[range.start.x, range.end.x]];
    return {
      shape: 'span',
      points: [
        { x: range.start.x, y: strip.y },
        { x: range.end.x, y: strip.y + strip.height },
      ],
      spans,
      label: `Ventana ${Math.round(ms)} ms`,
      anchor: cursor,
    };
  }

  if (tool === 'vti') {
    if (pending.length === 0) {
      const vMps = Math.abs(stripVelocityAtY(cursor.y, strip));
      return {
        shape: 'guide',
        points: [
          { x: strip.x, y: cursor.y },
          { x: strip.x + strip.width, y: cursor.y },
        ],
        label: `${vMps.toFixed(2)} m/s`,
        anchor: cursor,
      };
    }
    const pts = [...pending, cursor];
    const { summary } = summarizeManualVti(pts, strip, activeMeasurementId === 'mitral-vti');
    return {
      shape: 'polyline',
      points: [pending[pending.length - 1]!, cursor],
      label: `VTI ${summary.vtiCm.toFixed(1)} cm (${pending.length} ptos)`,
      anchor: cursor,
    };
  }

  if (tool === 'simpson' || tool === 'area') {
    if (pending.length === 0) return null;
    const pts = [...pending, cursor];
    let label = `${pending.length} ${pending.length === 1 ? 'pto' : 'ptos'}`;
    if ((tool === 'area' || activeMeasurementId === 'ra-area') && pts.length >= 3) {
      label = polygonAreaCm2(pts, m.pxPerCm).toFixed(2) + ' cm²';
    } else if (pts.length >= 5 && (activeMeasurementId === 'rv-edv' || activeMeasurementId === 'rv-esv')) {
      label = polygonAreaCm2(pts, m.pxPerCm).toFixed(1) + ' cm²';
    } else if (pts.length >= 5) {
      const prof = discProfileFromContour(pts, m.pxPerCm, 20, activeMeasurementId === 'la-volume' ? 'annular-normal' : 'apex');
      if (prof) label = `${Math.round(volumeFromProfileMl(prof))} mL`;
    }
    return {
      shape: 'contour',
      points: [pending[pending.length - 1]!, cursor, pending[0]!],
      label,
      anchor: cursor,
    };
  }

  return null;
}

/** Minimum pending points needed before a multi-point trace can be closed with Enter or "Finalizar". */
export function minPointsToFinish(tool: MeasurementTool | 'none'): number {
  if (tool === 'area') return 3;
  if (tool === 'simpson') return 5;
  if (tool === 'vti') return 2;
  return Infinity;
}

/** Concise, user-centric step prompt for the on-canvas bar and active capture card. */
export function captureStepPrompt(
  tool: MeasurementTool | 'none',
  pendingCount: number,
  frozen: boolean,
  modalityOk: boolean,
  suggestedModalityLabel: string | null,
  activeMeasurementId: string | null = null,
  modality: ImagingModality | null = null,
): string {
  if (!modalityOk && suggestedModalityLabel) {
    return `Cambia a ${suggestedModalityLabel} para capturar esta medida.`;
  }
  if (!frozen) {
    return 'Congela en el instante deseado (Espacio o clic sobre la imagen).';
  }
  switch (tool) {
    case 'caliper':
      if (pisaTargetFor(activeMeasurementId)) return pendingCount === 0
        ? 'Paso 1/2 · Marca el orificio regurgitante.'
        : 'Paso 2/2 · Marca el primer borde de aliasing.';
      return pendingCount === 0
        ? `Paso 1/2: marca el primer extremo en ${modality === 'm-mode' || modality === 'cmm' ? 'el modo M' : 'la imagen 2D'}.`
        : 'Paso 2/2: marca el segundo extremo para completar.';
    case 'tapse':
      if (activeMeasurementId === CMM_VP_ID)
        return pendingCount === 0
          ? 'Paso 1/2: clic en el borde de aliasing en las puntas de los velos mitrales.'
          : 'Paso 2/2: clic en el mismo borde unos 4 cm hacia el ápex.';
      return pendingCount === 0
        ? 'Paso 1/2: marca el valle telediastólico en el modo M.'
        : 'Paso 2/2: marca el pico telesistólico del anillo.';
    case 'time':
      return pendingCount === 0
        ? 'Paso 1/2: marca el inicio del intervalo en la tira.'
        : 'Paso 2/2: marca el fin del intervalo.';
    case 'slope':
      return pendingCount === 0
        ? 'Paso 1/2: haz clic en el pico de la onda.'
        : 'Paso 2/2: haz clic más abajo sobre la pendiente de caída.';
    case 'velocity':
      return 'Haz clic sobre el pico del espectro Doppler.';
    case 'auto-vti':
      return pendingCount === 0
        ? 'Paso 1/2: marca el inicio del flujo en el espectro.'
        : 'Paso 2/2: marca el fin del flujo para trazar automáticamente.';
    case 'vti':
      return pendingCount < 2
        ? `Traza la envolvente punto a punto (${pendingCount} ptos).`
        : `${pendingCount} ptos · doble clic, Enter o «Finalizar» para cerrar.`;
    case 'area':
      return pendingCount < 3
        ? `Traza el borde interno (${pendingCount}/3 ptos mín.).`
        : `${pendingCount} ptos · doble clic, Enter o «Finalizar» para cerrar.`;
    case 'simpson':
      return pendingCount < 5
        ? `Traza el endocardio de anillo a anillo (${pendingCount}/5 ptos mín.).`
        : `${pendingCount} ptos · doble clic, Enter o «Finalizar» para cerrar.`;
    default:
      return '';
  }
}
