import { autoMeasureMitralGradient } from './autoMeasureMitralGradient';
import { autoMeasureDynamicLvot } from './autoMeasureLvot';
import { recommendStripScale } from './autoScale';
import type { AnnularDepthAt } from '@/simulator/measurements/tapseCine';
import type { PhaseMarks, SimRequest, SimResponse } from '../protocol';
import {
  autoMeasureArPht,
  autoMeasureMitralInflow,
  autoMeasureMitralPht,
  autoMeasureRvotAt,
  autoMeasureRvSPrime,
  autoMeasureTapse,
  autoMeasureTdiEPrime,
  autoMeasureTrVmax,
  type AutoStripMeasureResult,
  type AutoStripMeasureTarget,
} from './autoMeasureStrip';
import { checkAorticEnvelope, checkMitralRegurgitationEnvelope, CwSite, type CwOrigins, type SpectralTraceTarget } from './outflowQuality';
import {
  autoTraceBestSystolicBeat,
  autoTraceSpectralEnvelope,
  detectSpectralAliasing,
  lvotAliasFailure,
  type AutoTraceBeatFailure,
} from './autoTrace';
import { SPECTRAL_BINS } from '@/simulator/doppler/spectral/spectrum';
import { effectiveSpectralSettings, type AcquiredStripCalibration } from './stripCalibration';

export interface StripRequestState {
  cwOrigins?: CwOrigins;
  velocityRanges?: Float32Array;
  stripKind: 'spectral' | 'm-mode' | null;
  acquired: AcquiredStripCalibration | null;
  stripSpectral: Float32Array | null;
  stripDisplay?: Float32Array | null;
  stripMmode: Uint8ClampedArray | null;
  mmodeSamples: number;
  stripCols: number;
  displayCols: number;
  stripHead: number;
  stripPhase: Float32Array;
  stripBeatIndex: Uint32Array;
  stripSampleTime: Float64Array;
  anatomical?: boolean;
}

type SpectralMeasureTarget = Exclude<AutoStripMeasureTarget, 'tapse'>;
type SpectralAutoMeasurer = (
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  settings: ReturnType<typeof effectiveSpectralSettings>,
  phaseMarks: PhaseMarks,
  modality: AcquiredStripCalibration['modality'],
  display?: Float32Array | null,
  origins?: CwOrigins,
) => AutoStripMeasureResult;

const SPECTRAL_AUTO_MEASURERS: Record<SpectralMeasureTarget, SpectralAutoMeasurer> = {
  'mitral-inflow': autoMeasureMitralInflow,
  'tdi-e-prime': autoMeasureTdiEPrime,
  'rv-s-prime': autoMeasureRvSPrime,
  'rvot-at': autoMeasureRvotAt,
  'tr-vmax': autoMeasureTrVmax,
  'lvot-peak-velocity': autoMeasureDynamicLvot,
  'ar-pht': autoMeasureArPht,
  'mitral-pht': autoMeasureMitralPht,
  'mitral-mean-gradient': autoMeasureMitralGradient,
};

function stripWindowAliased(
  state: StripRequestState,
  marks: PhaseMarks,
  target: Parameters<typeof recommendStripScale>[0],
  start?: number,
  end?: number,
): boolean {
  const strip = state.stripSpectral;
  const acq = state.acquired;
  if (!strip || !acq || state.stripCols < 2 || strip.length < state.stripCols * SPECTRAL_BINS) return false;
  const spectral = effectiveSpectralSettings(acq);
  const explicitRange = start !== undefined && end !== undefined;
  const cols = state.stripCols;
  const headCol = ((state.stripHead % cols) + cols) % cols;
  const fullStrip = start === undefined && end === undefined;
  const colStart = fullStrip ? (headCol + 2) % cols : start !== undefined ? Math.max(0, Math.min(cols - 1, start)) : 0;
  const colEnd = fullStrip ? (headCol - 1 + cols) % cols : end !== undefined ? Math.max(0, Math.min(cols - 1, end)) : cols - 1;
  const totalCols = fullStrip ? Math.max(0, cols - 2) : colStart <= colEnd ? colEnd - colStart + 1 : cols - colStart + colEnd + 1;
  const filterPhase = acq.modality !== 'tdi' && target !== 'all';
  const diastolic =
    target === 'mitral-inflow' ||
    target === 'mitral-pht' ||
    target === 'mitral-mean-gradient' ||
    target === 'ar-pht';
  // For LVOT PW, trim 0.02 off each systolic boundary so severe diastolic AR jets bleeding
  // at valve opening/closure edges never falsely flag LVOT ejection as aliased.
  const lvotTrim = target === 'lvot' && marks.ejectionEnd - marks.ejectionStart > 0.06 ? 0.02 : 0;
  const from = diastolic
    ? target === 'ar-pht'
      ? marks.ejectionEnd
      : marks.mitralOpen
    : marks.ejectionStart + lvotTrim;
  const to = diastolic ? 1 : marks.ejectionEnd - lvotTrim;
  let newest = 0;
  if (!explicitRange) {
    for (let k = 0; k < totalCols; k++) {
      const t = state.stripSampleTime[(colStart + k) % cols] ?? 0;
      if (t > newest) newest = t;
    }
  }
  let runStartCol = -1;
  let runLen = 0;
  for (let k = 0; k <= totalCols; k++) {
    const inBounds = k < totalCols;
    const c = inBounds ? (colStart + k) % cols : -1;
    const t = inBounds ? (state.stripSampleTime[c] ?? 0) : 0;
    const atSweep = inBounds && (c === headCol || c === (headCol + 1) % cols);
    const ph = inBounds ? (state.stripPhase[c] ?? 0) : -1;
    const active =
      inBounds &&
      t > 0 &&
      (explicitRange || newest - t <= 2.5) &&
      !atSweep &&
      (!filterPhase || (ph >= from && ph <= to));
    if (active) {
      if (runStartCol < 0) {
        runStartCol = c;
        runLen = 1;
      } else {
        runLen++;
      }
    } else if (runStartCol >= 0) {
      const runEndCol = (runStartCol + runLen - 1) % cols;
      if (runLen >= 2 && detectSpectralAliasing(strip, cols, runStartCol, runEndCol, spectral)) {
        return true;
      }
      runStartCol = -1;
      runLen = 0;
    }
  }
  return false;
}

function scaleOnStrip(
  state: StripRequestState,
  marks: PhaseMarks | undefined,
  target: Parameters<typeof recommendStripScale>[0],
  start?: number,
  end?: number,
  hprfOverride?: boolean,
) {
  if (!state.acquired || !state.velocityRanges || !marks) return null;
  const acq =
    hprfOverride !== undefined &&
    state.acquired.modality === 'pw' &&
    Boolean(state.acquired.spectral.hprf) !== hprfOverride
      ? { ...state.acquired, spectral: { ...state.acquired.spectral, hprf: hprfOverride } }
      : state.acquired;
  const setup = recommendStripScale(
    target,
    acq,
    state.velocityRanges,
    state.stripPhase,
    state.stripSampleTime,
    marks,
    start,
    end,
    state.cwOrigins,
  );
  if (
    state.acquired.aliasing &&
    setup?.currentFits &&
    state.stripSpectral &&
    stripWindowAliased(state, marks, target, start, end)
  ) {
    return (
      recommendStripScale(
        target,
        acq,
        state.velocityRanges,
        state.stripPhase,
        state.stripSampleTime,
        marks,
        start,
        end,
        state.cwOrigins,
        true,
      ) ?? { ...setup, currentFits: false }
    );
  }
  return setup;
}

function outflowModalityFailure(
  outflow: SpectralTraceTarget,
  modality?: AcquiredStripCalibration['modality'],
): AutoTraceBeatFailure | null {
  if (modality === (outflow === 'lvot' ? 'pw' : 'cw')) return null;
  return {
    ok: false,
    reason: 'wrong-modality',
    message: outflow === 'mitral-regurgitation' ? 'Adquiere un CW del chorro de insuficiencia mitral.' :
      outflow === 'aortic'
        ? 'Adquiere un CW aórtico para medir el VTI de la válvula.'
        : 'Adquiere un PW en el TSVI para medir su VTI.',
  };
}

function checkOutflowInterval(
  target: SpectralTraceTarget,
  state: StripRequestState,
  phaseMarks: PhaseMarks | undefined,
  trace: Extract<SimResponse, { kind: 'autoTrace' }>,
  spectral: ReturnType<typeof effectiveSpectralSettings>,
): AutoTraceBeatFailure | null {
  const modality = outflowModalityFailure(target, state.acquired?.modality);
  if (modality) return modality;
  const cols = state.stripCols;
  const start = Math.floor(trace.x0 / trace.pixelsPerColumn);
  const len = trace.velocitiesMps.length;
  const end = (start + Math.max(0, len - 1)) % cols;
  const head = ((state.stripHead % cols) + cols) % cols;
  const beat = state.stripBeatIndex[start];
  let ejectionSignal = 0,
    totalSignal = 0;
  for (let i = 0; i < len; i++) {
    const col = (start + i) % cols;
    if (
      state.stripBeatIndex[col] !== beat ||
      !(state.stripSampleTime[col]! > 0) ||
      col === head ||
      col === (head + 1) % cols
    ) {
      return {
        ok: false,
        reason: 'incomplete-beat',
        message: target === 'mitral-regurgitation' ? 'Marca la señal sistólica de un solo latido.' : 'Marca el inicio y el fin de una sola eyección completa en la tira.',
      };
    }
    const speed = Math.abs(trace.velocitiesMps[i]!);
    totalSignal += speed;
    const phase = state.stripPhase[col]!;
    if (phaseMarks) {
      const mitralOpen = state.cwOrigins?.[col]?.[CwSite.MitralOpenPhase] || phaseMarks.mitralOpen;
      const validPhase = target === 'mitral-regurgitation' ? phase <= mitralOpen
        : phase >= phaseMarks.ejectionStart - 0.03 && phase <= phaseMarks.ejectionEnd + 0.06;
      if (validPhase) ejectionSignal += speed;
    }
  }
  if (!totalSignal || ejectionSignal < 0.9 * totalSignal) {
    return {
      ok: false,
      reason: 'no-flow',
      message: target === 'mitral-regurgitation' ? 'Selecciona la regurgitación durante la sístole mitral.' : 'Selecciona el flujo de eyección sistólica para medir este VTI.',
    };
  }
  if (target !== 'lvot') {
    const check = target === 'aortic' ? checkAorticEnvelope : checkMitralRegurgitationEnvelope;
    return check(
      state.stripSpectral!,
      state.cwOrigins ?? [],
      start,
      trace.velocitiesMps,
      spectral,
      trace.secondsPerColumn,
    );
  }
  return scaleOnStrip(state, phaseMarks, target, start, end)?.currentFits === false ||
    detectSpectralAliasing(state.stripSpectral!, state.stripCols, start, end, spectral)
    ? lvotAliasFailure
    : null;
}

/** Answer on-demand strip auto-trace and auto-measure requests against the acquired strip buffers. */
export function handleStripRequest(
  state: StripRequestState,
  req: SimRequest,
  phaseMarks?: PhaseMarks,
  annulus?: AnnularDepthAt,
): SimResponse | null {
  if (req.kind === 'autoStripScale') {
    const setup = scaleOnStrip(state, phaseMarks, req.target, undefined, undefined, req.hprf);
    return { kind: 'autoStripScale', setup };
  }
  if (req.kind === 'autoTrace') {
    const strip = state.stripSpectral;
    if (!strip || state.stripKind !== 'spectral' || !state.acquired) return null;
    const spectral = effectiveSpectralSettings(state.acquired);
    const trace = autoTraceSpectralEnvelope(
      strip,
      state.stripCols,
      state.displayCols,
      spectral,
      req.x0,
      req.x1,
      state.acquired.aliasing,
    );
    if (!req.outflow) {
      // Generic VTI has no outflow check: reject intervals containing any visible column
      // from an earlier ray (`stripSampleTime === 0` yet spectral samples exist in the buffer),
      // while still allowing full-strip traces over an initial sweep with blank trailing columns.
      const start = Math.floor(trace.x0 / trace.pixelsPerColumn);
      let hasValid = false;
      for (let k = 0; k < trace.velocitiesMps.length; k++) {
        const col = (start + k) % state.stripCols;
        if (state.stripSampleTime[col]! > 0) {
          hasValid = true;
          continue;
        }
        const off = col * SPECTRAL_BINS;
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          if (strip[off + b]! > 0) return null;
        }
      }
      return hasValid ? trace : null;
    }
    const failure = checkOutflowInterval(req.outflow, state, phaseMarks, trace, spectral);
    return failure ? { ...trace, failure, velocitiesMps: [] } : trace;
  }
  if (req.kind === 'autoTraceBeat') {
    const strip = state.stripSpectral;
    if (req.outflow) {
      const failure = outflowModalityFailure(req.outflow, state.acquired?.modality);
      if (failure) return { kind: 'autoTraceBeat', result: failure };
    }
    if (!strip || state.stripKind !== 'spectral' || !state.acquired || !phaseMarks) {
      return {
        kind: 'autoTraceBeat',
        result: {
          ok: false,
          reason: 'wrong-modality',
          message: 'Adquiere una tira espectral para calcular el VTI automático.',
        },
      };
    }
    const result = autoTraceBestSystolicBeat(
      strip,
      state.stripCols,
      state.displayCols,
      state.stripHead,
      state.stripPhase,
      state.stripBeatIndex,
      state.stripSampleTime,
      effectiveSpectralSettings(state.acquired),
      phaseMarks,
      state.acquired.aliasing,
      req.outflow === 'mitral-regurgitation' ? 'holosystolic' : (req.window ?? 'ejection'),
      req.outflow,
      state.cwOrigins ?? [],
    );
    if (result.ok && req.outflow === 'lvot') {
      const start = Math.floor(result.x0 / result.pixelsPerColumn);
      const end = (start + result.velocitiesMps.length - 1) % state.stripCols;
      if (
        scaleOnStrip(state, phaseMarks, 'lvot', start, end)?.currentFits === false
      )
        return { kind: 'autoTraceBeat', result: lvotAliasFailure };
    }
    return { kind: 'autoTraceBeat', result };
  }
  if (req.kind === 'autoMeasureStrip') {
    if (!state.acquired || !phaseMarks) {
      return {
        kind: 'autoMeasureStrip',
        result: {
          ok: false,
          target: req.target,
          reason: 'wrong-modality',
          message: 'Activa la modalidad Doppler o Modo M correspondiente para medir automáticamente.',
        },
      };
    }
    if (req.target === 'tapse') {
      if (state.anatomical) {
        return {
          kind: 'autoMeasureStrip',
          result: {
            ok: false,
            target: 'tapse',
            reason: 'wrong-modality',
            message: 'Desactiva el Modo M anatómico (AMM) para medir TAPSE automático en el haz radial.',
          },
        };
      }
      if (state.stripKind !== 'm-mode' || !state.stripMmode) {
        return {
          kind: 'autoMeasureStrip',
          result: {
            ok: false,
            target: 'tapse',
            reason: 'wrong-modality',
            message: 'Activa Modo M sobre el anillo tricuspídeo lateral para medir TAPSE automáticamente.',
          },
        };
      }
      return {
        kind: 'autoMeasureStrip',
        result: autoMeasureTapse(
          state.stripMmode,
          state.mmodeSamples,
          state.stripCols,
          state.displayCols,
          state.stripHead,
          state.acquired.depthCm,
          state.acquired.gateDepthCm,
          state.stripPhase,
          state.stripSampleTime,
          phaseMarks,
          state.acquired.modality,
          annulus,
          state.stripBeatIndex,
        ),
      };
    }
    const strip = state.stripSpectral;
    if (!strip || state.stripKind !== 'spectral') {
      return {
        kind: 'autoMeasureStrip',
        result: {
          ok: false,
          target: req.target,
          reason: 'wrong-modality',
          message: 'Activa Doppler espectral (PW, CW o TDI) para esta medición automática.',
        },
      };
    }
    const eff = effectiveSpectralSettings(state.acquired);
    const measure = SPECTRAL_AUTO_MEASURERS[req.target];
    const result = measure(
      strip,
      state.stripCols,
      state.displayCols,
      state.stripHead,
      state.stripPhase,
      state.stripBeatIndex,
      state.stripSampleTime,
      eff,
      phaseMarks,
      state.acquired.modality,
      state.stripDisplay,
      state.cwOrigins ?? [],
    );
    if (result.ok && req.checkScale && scaleOnStrip(state, phaseMarks, req.target)?.currentFits === false) {
      const cw = state.acquired.modality === 'cw';
      return {
        kind: 'autoMeasureStrip',
        result: {
          ok: false,
          target: req.target,
          reason: cw ? 'no-signal' : 'aliased',
          message: cw
            ? 'La envolvente excede la escala CW adquirida. Vuelve al directo para reajustarla.'
            : 'El pico supera la ventana de velocidades adquirida. Repite con la escala PW o tisular ajustada.',
        },
      };
    }
    return { kind: 'autoMeasureStrip', result };
  }
  return null;
}
