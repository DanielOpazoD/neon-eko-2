import { aseSweepDurationS } from '@/clinical/formulas';
import { SPECTRAL_BINS, spectralRange, type SpectralSettings } from '@/simulator/doppler/spectral/spectrum';
import { denseBandVelocity, denseWaveRim, supportedWavePeak } from './denseWavePeak';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type { AutoStripMeasureResult } from './autoMeasureStrip';
import { STRIP_MM_WIDTH } from './autoTrace';
import { findSpectralBeatSpans, spanColAt, spanLength, type BeatSpan } from './stripBeatSpans';

interface TdiPeakHit {
  beatIndex: number;
  xPx: number;
  velocityMps: number;
}

/** Locate the peak dense annular velocity on its own acquired time column. */
function findTdiPeak(
  strip: Float32Array,
  cols: number,
  candidates: readonly BeatSpan[],
  phase: Float32Array,
  spectral: SpectralSettings,
  pixelsPerColumn: number,
  spc: number,
  start: number,
  end: number,
  direction: number,
  minimum: number,
  /** Columns past `end` the crest may lean on: a wave cut by the next one can crest on the window's last column. */
  overrun = 0,
  /** Report the velocity of the dense band at the crest column (`denseBandVelocity`) instead of its rim. */
  band = false,
  /** At slow sweep (`25 mm/s`) on a narrow atrial-cut wave, read the crest column alone instead of 3-col averaging. */
  singleColBand = false,
): TdiPeakHit | null {
  const { vMin, vMax } = spectralRange(spectral);
  const safeSpc = Math.max(1e-6, spc);
  const minSpanCols = Math.max(2, Math.round(0.02 / safeSpc));
  const maxDropFrac = Math.min(0.45, 0.18 * Math.max(1, safeSpc / 0.005));
  // Prioritize contiguous windows. At slow sweep a fused crest can fall
  // between columns. Prefer the beat sampled closest to atrial onset from
  // the early side, independent of amplitude. Otherwise use the newest.
  const windows = candidates
    .flatMap((beat) => {
      const totalLen = spanLength(beat, cols);
      let firstOff = 0,
        lastOff = totalLen - 1;
      while (firstOff <= lastOff && phase[spanColAt(beat, firstOff, cols)]! < start) firstOff++;
      while (lastOff >= firstOff && phase[spanColAt(beat, lastOff, cols)]! > end) lastOff--;
      if (lastOff - firstOff < minSpanCols) return [];
      // the peak needs a column on each side (supportedWavePeak): one past the end lets the last column of a cut wave
      // stand as its crest, and cannot be marked itself
      const lean = Math.min(overrun, totalLen - 1 - lastOff);
      const gap = singleColBand ? end - phase[spanColAt(beat, lastOff, cols)]! : 0;
      lastOff += lean;
      const firstCol = spanColAt(beat, firstOff, cols);
      const lastCol = spanColAt(beat, lastOff, cols);
      return [{ beat, lean, firstCol, lastCol, gap, winWrapped: firstCol > lastCol }];
    })
    .sort((a, b) => Number(a.winWrapped) - Number(b.winWrapped) || a.gap - b.gap || b.beat.maxTimeS - a.beat.maxTimeS);

  for (const { beat, lean, firstCol, lastCol } of windows) {
    // Use the acquired power for both crest time and velocity. Coherent speckle can
    // shift the brightest pixel on the display even if the tissue velocity is fixed.
    const sign = spectral.invert ? -direction : direction;
    const rim = denseWaveRim(strip, null, firstCol, lastCol, spectral, sign, true);
    const last = rim.length - 1 - lean;
    const dv = (vMax - vMin) / SPECTRAL_BINS;
    let index = supportedWavePeak(rim, 0, last, dv, maxDropFrac);
    // A crest cut off just before atrial onset can be half a column
    // later than the last sample. Its rising shoulder can then be up to
    // 1.5 columns away. Still require the usual support on the other side.
    if (lean && Math.abs(rim[last]!) > Math.abs(rim[index] ?? 0) &&
        Math.abs(rim[last + 1]!) >= (1 - maxDropFrac) * Math.abs(rim[last]!) &&
        supportedWavePeak(rim, last, last, dv, 1.5 * maxDropFrac) === last) index = last;
    if (index >= 0 && Math.abs(rim[index]!) >= minimum) {
      const crestCol = (firstCol + index) % cols;
      // At an E/A boundary the atrial-side column can support a peak
      // without contributing its velocity to the preceding e′.
      const atCut = lean > 0 && index === last;
      return {
        beatIndex: beat.beatIndex,
        xPx: (crestCol + 0.5) * pixelsPerColumn,
        velocityMps: band
          ? denseBandVelocity(strip, crestCol, spectral, sign, singleColBand || atCut ? 0 : 1, beat.wrapped ? cols : 0)
          : rim[index]!,
      };
    }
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
  _display?: Float32Array | null,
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
  const spc = aseSweepDurationS(spectral.sweepSpeedMmPerS, STRIP_MM_WIDTH) / cols;
  const spans = findSpectralBeatSpans(cols, head, stripPhase, stripBeatIndex, stripSampleTime);
  const hasA = phaseMarks.hasAWave !== false && phaseMarks.aStart > phaseMarks.mitralOpen;
  const aBound = hasA ? phaseMarks.aStart : 0.98;
  const reqEnd = Math.min(aBound, phaseMarks.eEnd, 0.98);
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
  const wEnd = Math.min(aBound, phaseMarks.eEnd, 0.98);
  // When atrial contraction starts before the early wave ends (a fused filling, as in tamponade), e′ can crest on the
  // last column before atrial onset; without a column beyond it, the crest had no right neighbour and the reading fell
  // 4–8 ms earlier on its rising side, 26 % low on the tamponade's lateral wall.
  const cutByAtrium = hasA && aBound < phaseMarks.eEnd;
  // The rim picks the crest column; e′ is read on the dense band there. On the rim it read +11 to +15 % on the low e′ of
  // HFrEF and pulmonary hypertension (septal 4.45 for 4, 6.80 for 6 cm/s). The three-column average
  // is restricted to e′. The RV S′ keeps its outer rim.
  const hit = findTdiPeak(
    strip,
    cols,
    candidates,
    stripPhase,
    spectral,
    pixelsPerColumn,
    spc,
    wStart,
    wEnd,
    -1,
    0.022,
    cutByAtrium ? 1 : 0,
    true,
    cutByAtrium && spc > 0.007,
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
  _display?: Float32Array | null,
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
  const spc = aseSweepDurationS(spectral.sweepSpeedMmPerS, STRIP_MM_WIDTH) / cols;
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
    cols,
    candidates,
    stripPhase,
    spectral,
    pixelsPerColumn,
    spc,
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
