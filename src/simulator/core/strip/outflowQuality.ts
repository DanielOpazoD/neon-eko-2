import {
  cwEnvelopeThreshold,
  isClickColumn,
  spectralRange,
  SPECTRAL_BINS,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import type { AutoTraceBeatFailure } from './autoTrace';

export type OutflowTarget = 'lvot' | 'aortic';
export type SpectralTraceTarget = OutflowTarget | 'mitral-regurgitation';

// Pairs hold the strongest projected blood speed away from / towards the probe at each site.
export const enum CwSite {
  Aorta = 0,
  Proximal = 2,
  LeftAtrium = 4,
  Tricuspid = 6,
  AlignedTricuspid = 8,
  AlignedLvot = 10,
  Mitral = 12,
  AorticRegurgitation = 14,
  // Single timing value for the acquired beat, also when a different beat is on screen.
  MitralOpenPhase = 16,
}
export type CwOrigins = ReadonlyArray<Float32Array | undefined>;

/** Check the selected CW edge against its calibrated display and the blood actually sampled by that beam. */
export function checkAorticEnvelope(
  strip: Float32Array,
  origins: CwOrigins,
  start: number,
  velocities: readonly number[],
  settings: SpectralSettings,
  secondsPerColumn: number,
): AutoTraceBeatFailure | null {
  const { vMin, vMax } = spectralRange(settings);
  const bin = (vMax - vMin) / SPECTRAL_BINS;
  const vmax = velocities.reduce((peak, v) => Math.max(peak, Math.abs(v)), 0);
  const minRun = Math.max(2, Math.ceil(0.01 / secondsPerColumn));
  const minCrestColumns = Math.max(3, Math.ceil(0.02 / secondsPerColumn));
  const edgeFloor = cwEnvelopeThreshold(0, settings);
  let borderRun = 0;
  let lastProximalCrest = -2;
  let crestRun = 0;
  let sustainedProximalCrest = false;
  let apexCount = 0,
    proximalCount = 0,
    atrialCount = 0,
    unsupportedCount = 0;
  const cols = Math.floor(strip.length / SPECTRAL_BINS);
  for (let i = 0; i < velocities.length; i++) {
    const v = velocities[i]!;
    const col = cols > 0 ? (start + i) % cols : start + i;
    const signal = strip.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
    if (!v || isClickColumn(signal, settings, true)) {
      borderRun = 0;
      continue;
    }
    const border = v > 0 ? 0 : SPECTRAL_BINS - 1;
    const atBorder = Math.abs(v - (v > 0 ? vMax : vMin)) <= bin && signal[border]! > edgeFloor;
    borderRun = atBorder ? borderRun + 1 : 0;
    if (borderRun >= minRun)
      return {
        ok: false,
        reason: 'clipped-envelope',
        message:
          'La envolvente CW alcanza el borde de la tira. Amplía la escala de velocidad o desplaza la línea de base y adquiere otro latido.',
      };
    if (Math.abs(v) < 0.82 * vmax) continue;
    const source = origins[col];
    if (!source) continue;
    const direction = (settings.invert ? -v : v) < 0 ? 0 : 1;
    const aorta = source[CwSite.Aorta + direction]!;
    const proximal = source[CwSite.Proximal + direction]!;
    const atrium = source[CwSite.LeftAtrium + direction]!;
    const speed = Math.abs(v);
    apexCount++;
    // A material competing jet must support the measured high-velocity edge over several samples.
    if (proximal >= 1.5 && proximal >= 0.75 * speed && proximal >= 0.8 * aorta) {
      proximalCount++;
      // A broad aortic shoulder can surround a short crest shared with the LVOT. Clicks, gaps
      // and samples on the other side of the baseline cannot establish continuous support.
      if (speed >= 0.9 * vmax) {
        const consecutive = i === lastProximalCrest + 1 && v * velocities[i - 1]! > 0;
        crestRun = consecutive ? crestRun + 1 : 1;
        lastProximalCrest = i;
        if (crestRun >= minCrestColumns) sustainedProximalCrest = true;
      }
    }
    if (atrium >= 1.5 && atrium >= 0.75 * speed && atrium >= 0.8 * aorta) atrialCount++;
    if (aorta < 0.55 * speed) unsupportedCount++;
  }
  const needed = Math.max(2, Math.ceil(apexCount / 2));
  if (atrialCount >= needed)
    return {
      ok: false,
      reason: 'mixed-jet',
      message:
        'La línea CW recoge un chorro sistólico en la aurícula izquierda. Comprueba el origen con color y reorienta el cursor por la válvula aórtica.',
    };
  if (proximalCount >= needed || sustainedProximalCrest)
    return {
      ok: false,
      reason: 'subvalvular-flow',
      message:
        'El flujo ya está acelerado en el TSVI. No se puede atribuir el gradiente CW solo a la válvula aórtica. Localiza la aceleración con PW escalonado.',
    };
  if (apexCount < 2 || unsupportedCount >= needed)
    return {
      ok: false,
      reason: 'unconfirmed-aortic-flow',
      message:
        'El pico de la tira no se identifica en el flujo que atraviesa la aorta. Revisa la alineación con color y vuelve a adquirir el CW.',
    };
  return null;
}

/** Attribute a systolic CW envelope to the atrial jet using samples from the same received
 * beam, beat and Doppler direction. Mixed aortic, subaortic and tricuspid edges remain ambiguous. */
export function checkMitralRegurgitationEnvelope(
  strip: Float32Array,
  origins: CwOrigins,
  start: number,
  velocities: readonly number[],
  settings: SpectralSettings,
  secondsPerColumn: number,
): AutoTraceBeatFailure | null {
  const { vMin, vMax } = spectralRange(settings);
  const bin = (vMax - vMin) / SPECTRAL_BINS;
  const peak = velocities.reduce((p, v) => Math.max(p, Math.abs(v)), 0);
  let evaluable = 0,
    supported = 0,
    clipped = 0;
  const cols = Math.floor(strip.length / SPECTRAL_BINS);
  for (let j = 0; j < velocities.length; j++) {
    const v = velocities[j]!,
      speed = Math.abs(v),
      col = cols > 0 ? (start + j) % cols : start + j;
    const signal = strip.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
    if (!v || isClickColumn(signal, settings, true)) {
      clipped = 0;
      continue;
    }
    const limit = v < 0 ? vMin : vMax,
      border = v < 0 ? SPECTRAL_BINS - 1 : 0;
    clipped =
      Math.abs(v - limit) <= bin && signal[border]! > cwEnvelopeThreshold(0, settings)
        ? clipped + 1
        : 0;
    if (clipped >= Math.max(2, Math.ceil(0.01 / secondsPerColumn)))
      return {
        ok: false,
        reason: 'clipped-envelope',
        message: 'El CW alcanza el borde de la escala. Reajusta la escala y registra otro latido.',
      };
    if (speed < 0.75 * peak) continue;
    evaluable++;
    // The three apical MR windows see regurgitation travelling away from the probe.
    const src = origins[col];
    if (!src || (settings.invert ? -v : v) >= 0) continue;
    const atrial = src[CwSite.LeftAtrium]!;
    const competing = Math.max(src[CwSite.Aorta]!, src[CwSite.Proximal]!, src[CwSite.Tricuspid]!);
    if (atrial >= Math.max(0.55, 0.65 * speed) && competing < Math.max(1.0, 0.8 * atrial))
      supported++;
  }
  if (supported >= Math.max(3, Math.ceil(0.6 * evaluable))) return null;
  return {
    ok: false,
    reason: 'unconfirmed-mitral-regurgitation',
    message:
      'El CW no identifica con claridad un chorro sistólico hacia la aurícula izquierda. Localiza el cuello con color y vuelve a alinear el haz.',
  };
}
