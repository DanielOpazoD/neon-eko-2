import {
  SPECTRAL_BINS,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import { meanGradientOnSegment } from '@/simulator/measurements/vti';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type { AutoMitralGradientSuccess, AutoStripMeasureFailure } from './autoMeasureStrip';
import { autoTraceSpectralEnvelope } from './autoTrace';
import { CwSite, type CwOrigins } from './outflowQuality';
import { findSpectralBeatSpans, spanColAt, spanLength } from './stripBeatSpans';

export function autoMeasureMitralGradient(
  strip: Float32Array,
  cols: number,
  width: number,
  head: number,
  phases: Float32Array,
  beats: Uint32Array,
  times: Float64Array,
  settings: SpectralSettings,
  _marks: PhaseMarks,
  modality: ImagingModality,
  _display?: Float32Array | null,
  origins: CwOrigins = [],
): AutoMitralGradientSuccess | AutoStripMeasureFailure {
  const target = 'mitral-mean-gradient';
  const fail = (reason: AutoStripMeasureFailure['reason'], cause: string): AutoStripMeasureFailure => ({
    ok: false,
    target,
    reason,
    message: 'Gradiente mitral no estimable. ' + cause,
  });
  if (modality !== 'cw') return fail('wrong-modality', 'Adquiere el llenado en Doppler continuo.');
  const spans = findSpectralBeatSpans(cols, head, phases, beats, times);
  const pixel = (width || cols) / cols;
  const { vMin, vMax } = spectralRange(settings);
  const bin = (vMax - vMin) / SPECTRAL_BINS;
  const sign = settings.invert ? -1 : 1;
  // Prioritize beats whose filling window [first..last] is contiguous (first <= last, newest first),
  // falling back to wrapped filling windows only when no contiguous window exists.
  const candidates = spans
    .flatMap((span) => {
      const totalLen = spanLength(span, cols);
      if (totalLen < 9 || span.maxPhase <= span.minPhase) return [];
      const rrS = (times[span.c1]! - times[span.c0]!) / (span.maxPhase - span.minPhase);
      const dPhase = (span.maxPhase - span.minPhase) / (totalLen - 1);
      const open = origins[span.c0]?.[CwSite.MitralOpenPhase];
      if (open === undefined || span.minPhase > open + dPhase || span.maxPhase < 1 - 1.6 * dPhase)
        return [];
      let firstOff = 0;
      while (firstOff < totalLen - 1 && phases[spanColAt(span, firstOff, cols)]! < open) firstOff++;
      const lastOff = totalLen - 1;
      if (lastOff - firstOff < 7) return [];
      const first = spanColAt(span, firstOff, cols);
      const last = spanColAt(span, lastOff, cols);
      return [{ span, rrS, first, last, winWrapped: first > last }];
    })
    .sort((a, b) => Number(a.winWrapped) - Number(b.winWrapped) || b.span.maxTimeS - a.span.maxTimeS);

  for (const { span, rrS, first, last } of candidates) {
    const trace = autoTraceSpectralEnvelope(
      strip,
      cols,
      width,
      settings,
      (first + 0.5) * pixel,
      (last + 0.5) * pixel,
      false,
    );
    const speeds = trace.velocitiesMps.map((v) => Math.max(0, sign * v));
    const peak = Math.max(...speeds);
    const tissueFloor = Math.max(settings.wallFilterMps, 2 * bin);
    let corePeak = 0,
      arCols = 0,
      visible = 0,
      missingRun = 0,
      maxMissing = 0;
    let supportedPressure = 0,
      crestPressure = 0;
    const crestFloor = Math.max(tissueFloor, 0.4 * peak);
    for (const [i, v] of speeds.entries()) {
      const site = origins[(first + i) % cols];
      const mv = site?.[CwSite.Mitral + 1] ?? 0;
      const ar = site?.[CwSite.AorticRegurgitation + 1] ?? 0;
      corePeak = Math.max(corePeak, mv);
      if (ar > Math.max(tissueFloor, 0.45 * mv, 0.4 * v)) arCols++;
      if (v >= crestFloor) {
        visible++;
        // Weight evidence by its contribution to the pressure integral. Weak, delayed
        // ventricular returns after a well-supported E crest can occupy many columns.
        crestPressure += v * v;
        if (mv >= 0.62 * v && v + 2 * bin >= 0.7 * mv) supportedPressure += v * v;
        const signed = sign * v;
        if (signed <= vMin + bin || signed >= vMax - bin)
          return fail('no-signal', 'La envolvente alcanza el borde de la escala CW.');
      }
      missingRun = mv > Math.max(tissueFloor * 1.5, 0.3 * peak) && v < 0.45 * mv ? missingRun + 1 : 0;
      maxMissing = Math.max(maxMissing, missingRun);
    }
    if (arCols >= Math.max(2, Math.ceil(0.035 / trace.secondsPerColumn)))
      return fail(
        'aortic-regurgitation',
        'El haz recoge insuficiencia aórtica. Separa ambos flujos con color.',
      );
    if (
      corePeak <= Math.max(tissueFloor, 0.62 * peak) ||
      peak <= tissueFloor ||
      visible < 4 ||
      supportedPressure < 0.6 * crestPressure ||
      maxMissing * trace.secondsPerColumn > 0.035
    )
      return fail(
        'unconfirmed-mitral',
        'La envolvente no sigue el llenado de las puntas mitrales. Reorienta el haz en color.',
      );
    // Integrate across the whole filling period, including low velocities and diastasis.
    // A linear spectral segment has mean squared speed (a² + ab + b²)/3.
    let gradientTime = 0,
      distance = 0;
    for (let i = 1; i < speeds.length; i++) {
      const a = speeds[i - 1]!,
        b = speeds[i]!,
        dt = times[(first + i) % cols]! - times[(first + i - 1) % cols]!;
      distance += 0.5 * (a + b) * dt;
      gradientTime += meanGradientOnSegment(a, b) * dt;
    }
    const fillingTimeS = times[last]! - times[first]!;
    return {
      ok: true,
      target,
      beatIndex: span.beatIndex,
      rrS,
      fillingTimeS,
      meanGradientMmHg: gradientTime / fillingTimeS,
      vtiCm: 100 * distance,
      x0: trace.x0,
      pixelsPerColumn: trace.pixelsPerColumn,
      velocitiesMps: speeds.map((v) => sign * v),
    };
  }
  return fail(
    'incomplete-beat',
    'Espera un llenado completo, desde la apertura hasta el cierre mitral.',
  );
}
