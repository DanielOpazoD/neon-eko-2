import { simplifiedBernoulli } from '@/clinical/formulas';
import {
  SPECTRAL_BINS,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import type { ImagingModality } from '@/simulator/renderer/types';
import type { PhaseMarks } from '../protocol';
import type { AutoStripMeasureFailure, AutoStripMeasureResult } from './autoMeasureStrip';
import { autoTraceBestSystolicBeat } from './autoTrace';
import { CwSite, type CwOrigins } from './outflowQuality';

/** Locate the visible ejection crest first, then verify the source and timing of that same CW return. */
export function autoMeasureDynamicLvot(
  strip: Float32Array,
  cols: number,
  width: number,
  head: number,
  phases: Float32Array,
  beats: Uint32Array,
  times: Float64Array,
  settings: SpectralSettings,
  marks: PhaseMarks,
  modality: ImagingModality,
  _display?: Float32Array | null,
  origins: CwOrigins = [],
): AutoStripMeasureResult {
  const target = 'lvot-peak-velocity' as const;
  const failure = (
    reason: AutoStripMeasureFailure['reason'],
    message: string,
  ): AutoStripMeasureFailure => ({ ok: false, target, reason, message });
  if (modality !== 'cw') return failure('wrong-modality', 'Adquiere el pico subaórtico en CW.');
  const trace = autoTraceBestSystolicBeat(
    strip,
    cols,
    width,
    head,
    phases,
    beats,
    times,
    settings,
    marks,
    false,
  );
  if (!trace.ok)
    return failure(trace.reason === 'incomplete-beat' ? 'incomplete-beat' : 'no-signal', trace.message);
  const first = Math.floor(trace.x0 / trace.pixelsPerColumn);
  const { vMin, vMax } = spectralRange(settings);
  const bin = (vMax - vMin) / SPECTRAL_BINS;
  let peakIndex = 0,
    crestCols = 0,
    subvalvular = 0,
    atrial = 0,
    aortic = 0,
    aligned = 0;
  let supportedIndex = -1,
    mixedCrest = false;
  for (const [i, v] of trace.velocitiesMps.entries()) {
    if (Math.abs(v) > Math.abs(trace.velocitiesMps[peakIndex]!)) peakIndex = i;
  }
  const peak = Math.abs(trace.velocitiesMps[peakIndex]!);
  const peakCol = (first + peakIndex) % cols;
  for (const [i, v] of trace.velocitiesMps.entries()) {
    const speed = Math.abs(v);
    if (speed < 0.67 * peak) continue;
    if (v <= vMin + 1.25 * bin || v >= vMax - 1.25 * bin)
      return failure(
        'no-signal',
        'Gradiente del TSVI no estimable. El pico alcanza el borde de la escala CW.',
      );
    const col = (first + i) % cols;
    const at = origins[col];
    const dir = (settings.invert ? -v : v) < 0 ? 0 : 1;
    const local = at?.[CwSite.Proximal + dir] ?? 0;
    const goodAngle = at?.[CwSite.AlignedLvot + dir] ?? 0;
    const ao = at?.[CwSite.Aorta + dir] ?? 0;
    const mr = at?.[CwSite.LeftAtrium + dir] ?? 0;
    const supports = (source: number) => source >= 0.78 * speed && speed >= 0.78 * source;
    crestCols++;
    if (supports(local)) subvalvular++;
    if (supports(goodAngle)) aligned++;
    // Spectral smoothing and binning can produce a near-flat crest. Mark its highest actual
    // sample with a proven aligned return, within one bin and 18 ms of the spectral maximum.
    if (
      supports(goodAngle) &&
      supports(local) &&
      peak - speed <= bin &&
      Math.abs(times[col]! - times[peakCol]!) <= 0.018 &&
      (supportedIndex < 0 || speed > Math.abs(trace.velocitiesMps[supportedIndex]!))
    )
      supportedIndex = i;
    if (mr >= 1.5 && mr >= 0.78 * speed && mr >= 0.78 * local) {
      atrial++;
      if (i === peakIndex) mixedCrest = true;
    }
    if (supports(ao) && local < 0.75 * speed) aortic++;
  }
  if (!crestCols)
    return failure('no-signal', 'Gradiente del TSVI no estimable. Sin cresta sistólica medible.');
  const majority = Math.ceil(crestCols / 2);
  if (mixedCrest || atrial >= majority)
    return failure(
      'mixed-lvot',
      'Gradiente del TSVI no estimable. La línea CW recoge insuficiencia mitral en la aurícula izquierda.',
    );
  if (aortic >= majority)
    return failure(
      'mixed-lvot',
      'Gradiente del TSVI no estimable. El pico procede del flujo aórtico y no se confirma bajo la válvula.',
    );
  if (subvalvular < majority)
    return failure(
      'no-signal',
      'Gradiente del TSVI no estimable. El haz no identifica una envolvente subvalvular.',
    );
  const measuredIndex = supportedIndex < 0 ? peakIndex : supportedIndex;
  const measuredCol = (first + measuredIndex) % cols;
  const peakFraction =
    (phases[measuredCol]! - marks.ejectionStart) / (marks.ejectionEnd - marks.ejectionStart);
  if (peak < 1.5 || peakFraction < 0.55 || peakFraction > 1)
    return failure(
      'no-dynamic-pattern',
      'Sin patrón de aceleración dinámica subvalvular en esta adquisición.',
    );
  if (supportedIndex < 0 || aligned < Math.max(2, majority))
    return failure(
      'no-signal',
      'Gradiente del TSVI no estimable. Reorienta el haz hacia la aceleración subvalvular.',
    );
  const velocityMps = trace.velocitiesMps[measuredIndex]!;
  return {
    ok: true,
    target,
    beatIndex: trace.beatIndex,
    peakFraction,
    vmax: {
      xPx: (measuredCol + 0.5) * trace.pixelsPerColumn,
      velocityMps,
      peakGradientMmHg: simplifiedBernoulli(velocityMps),
    },
  };
}
