import { SPECTRAL_BINS, spectralRange, type SpectralSettings } from '@/simulator/doppler/spectral/spectrum';
import { denseBandVelocity, denseWaveRim, supportedWavePeak } from './denseWavePeak';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type { AutoStripMeasureResult } from './autoMeasureStrip';
import { findSpectralBeatSpans, type BeatSpan } from './stripBeatSpans';

interface TdiPeakHit {
  beatIndex: number;
  xPx: number;
  velocityMps: number;
}

/** Locate the peak dense annular velocity on its own acquired time column. */
function findTdiPeak(
  strip: Float32Array,
  display: Float32Array | null | undefined,
  candidates: readonly BeatSpan[],
  phase: Float32Array,
  spectral: SpectralSettings,
  pixelsPerColumn: number,
  start: number,
  end: number,
  direction: number,
  minimum: number,
  /** Columns past `end` the crest may lean on: a wave cut by the next one can crest on the window's last column. */
  overrun = 0,
  /** Report the velocity of the dense band at the crest column (`denseBandVelocity`) instead of its rim. */
  band = false,
): TdiPeakHit | null {
  const { vMin, vMax } = spectralRange(spectral);
  for (const beat of candidates) {
    let first = beat.c0,
      last = beat.c1;
    while (first <= last && phase[first]! < start) first++;
    while (last >= first && phase[last]! > end) last--;
    if (last - first < 4) continue;
    // the peak needs a column on each side (supportedWavePeak): one past the end lets the last column of a cut wave
    // stand as its crest, and cannot be marked itself
    const lean = Math.min(overrun, beat.c1 - last);
    last += lean;
    // Tissue Doppler has a narrow high-power band and broad low-power spectral skirts.
    const sign = spectral.invert ? -direction : direction;
    const rim = denseWaveRim(strip, display, first, last, spectral, sign, true);
    const index = supportedWavePeak(rim, 0, rim.length - 1 - lean, (vMax - vMin) / SPECTRAL_BINS);
    if (index >= 0 && Math.abs(rim[index]!) >= minimum)
      return {
        beatIndex: beat.beatIndex,
        xPx: (first + index + 0.5) * pixelsPerColumn,
        velocityMps: band ? denseBandVelocity(strip, first + index, spectral, sign) : rim[index]!,
      };
  }
  return null;
}

/** Pure strip-signal detector for early-diastolic myocardial relaxation wave e′ on a TDI strip. */
export function autoMeasureTdiEPrime(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  display?: Float32Array | null,
): AutoStripMeasureResult {
  if (modality !== 'tdi') {
    return {
      ok: false,
      target: 'tdi-e-prime',
      reason: 'wrong-modality',
      message: 'Activa Doppler tisular (TDI) sobre el anillo mitral para medir e′ automáticamente.',
    };
  }
  if (cols < 16 || strip.length < cols * SPECTRAL_BINS) {
    return {
      ok: false,
      target: 'tdi-e-prime',
      reason: 'incomplete-beat',
      message: 'Aún no hay suficientes datos TDI para detectar un latido completo.',
    };
  }

  const pixelsPerColumn = (displayCols || cols) / cols;
  const spans = findSpectralBeatSpans(cols, head, stripPhase, stripBeatIndex, stripSampleTime);
  const reqEnd = Math.min(phaseMarks.aStart, phaseMarks.eEnd, 0.98);
  const candidates = spans
    .filter((sp) => sp.minPhase <= phaseMarks.mitralOpen + 0.03 && sp.maxPhase >= reqEnd)
    .sort((a, b) => b.maxTimeS - a.maxTimeS);

  if (!candidates.length) {
    return {
      ok: false,
      target: 'tdi-e-prime',
      reason: 'incomplete-beat',
      message: 'Espera ~1 s en TDI para registrar una onda e′ completa en la tira.',
    };
  }

  const wStart = Math.max(0.25, phaseMarks.mitralOpen);
  const wEnd = Math.min(phaseMarks.aStart, phaseMarks.eEnd, 0.98);
  // When atrial contraction starts before the early wave ends (a fused filling, as in tamponade), e′ can crest on the
  // last column before atrial onset; without a column beyond it, the crest had no right neighbour and the reading fell
  // 4–8 ms earlier on its rising side, 26 % low on the tamponade's lateral wall.
  const cutByAtrium = phaseMarks.aStart < phaseMarks.eEnd;
  // The rim picks the crest column; e′ is read on the dense band there. On the rim it read +11 to +15 % on the low e′ of
  // HFrEF and pulmonary hypertension (septal 4.45 for 4, 6.80 for 6 cm/s); on the band, within ±3 % but for the
  // tamponade's sharp fused crest, which its three columns round 5–9 % low. The RV s′ keeps its rim: it read −7 to +5 %
  // there, the band lower still.
  const hit = findTdiPeak(
    strip,
    display,
    candidates,
    stripPhase,
    spectral,
    pixelsPerColumn,
    wStart,
    wEnd,
    -1,
    0.022,
    cutByAtrium ? 1 : 0,
    true,
  );
  if (hit) {
    return {
      ok: true,
      target: 'tdi-e-prime',
      beatIndex: hit.beatIndex,
      ePrime: { xPx: hit.xPx, velocityMps: hit.velocityMps },
    };
  }
  return {
    ok: false,
    target: 'tdi-e-prime',
    reason: 'no-signal',
    message: 'No se detectó señal tisular e′ clara; verifica que el gate TDI esté en el anillo mitral.',
  };
}

/** Pure strip-signal detector for systolic lateral tricuspid annular TDI velocity (S′ VD). */
export function autoMeasureRvSPrime(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modality: ImagingModality,
  display?: Float32Array | null,
): AutoStripMeasureResult {
  if (modality !== 'tdi') {
    return {
      ok: false,
      target: 'rv-s-prime',
      reason: 'wrong-modality',
      message: 'Activa Doppler tisular (TDI) sobre el anillo tricuspídeo lateral para medir S′ VD.',
    };
  }
  if (cols < 16 || strip.length < cols * SPECTRAL_BINS) {
    return {
      ok: false,
      target: 'rv-s-prime',
      reason: 'incomplete-beat',
      message: 'Aún no hay suficientes datos TDI para detectar una sístole completa.',
    };
  }

  const pixelsPerColumn = (displayCols || cols) / cols;
  const spans = findSpectralBeatSpans(cols, head, stripPhase, stripBeatIndex, stripSampleTime);
  const wStart = phaseMarks.ejectionStart;
  const wEnd = phaseMarks.ejectionEnd;
  const candidates = spans
    .filter((sp) => sp.minPhase <= wStart + 0.02 && sp.maxPhase >= wEnd - 0.02)
    .sort((a, b) => b.maxTimeS - a.maxTimeS);

  if (!candidates.length) {
    return {
      ok: false,
      target: 'rv-s-prime',
      reason: 'incomplete-beat',
      message: 'Espera ~1 s en TDI para registrar una onda sistólica S′ completa en la tira.',
    };
  }

  const hit = findTdiPeak(
    strip,
    display,
    candidates,
    stripPhase,
    spectral,
    pixelsPerColumn,
    wStart,
    wEnd,
    1,
    0.025,
  );
  if (hit) {
    return {
      ok: true,
      target: 'rv-s-prime',
      beatIndex: hit.beatIndex,
      sPrime: { xPx: hit.xPx, velocityMps: hit.velocityMps },
    };
  }
  return {
    ok: false,
    target: 'rv-s-prime',
    reason: 'no-signal',
    message:
      'No se detectó señal sistólica S′ clara; verifica que el gate TDI esté en el anillo tricuspídeo lateral.',
  };
}
