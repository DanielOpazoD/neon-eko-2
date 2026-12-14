import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import {
  PW_HPRF_MAX_SCALE_MPS,
  SPECTRAL_BINS,
  SPECTRAL_SCALE_RANGE,
  type SpectralModality,
  type VelocitySample,
} from '@/simulator/doppler/spectral/spectrum';
import type { PhaseMarks } from '../protocol';
import type { AutoStripMeasureTarget } from './autoMeasureStrip';
import { CwSite, type CwOrigins } from './outflowQuality';
import { effectiveSpectralSettings, type AcquiredStripCalibration } from './stripCalibration';

export type ScaleTarget = 'all' | 'aortic' | 'lvot' | AutoStripMeasureTarget;
export interface AutoStripScale {
  scaleMps: number;
  baselineShiftMps: number;
  frequencyMHz: number;
  fits: boolean;
  currentFits: boolean;
}

// Unfolded velocities of returning scatterers in this actual beam, before sampling and display limits.
// These values set the acquisition controls. The measurement itself comes from the new, calibrated strip.
export function receivedVelocityRange(
  samples: readonly VelocitySample[],
  modal = false,
): readonly [number, number] {
  if (modal && samples.length) {
    // The PW measurement follows the dense band. A few weak taps across a nearby stenotic valve
    // must not set the PRF for a sample volume containing mainly proximal LVOT blood.
    const sorted = samples.slice().sort((a, b) => a.v - b.v);
    const tail = sorted.reduce((sum, s) => sum + s.weight, 0) * 0.08;
    let i = 0,
      j = sorted.length - 1,
      weight = 0;
    while (i < j && weight + sorted[i]!.weight <= tail) weight += sorted[i++]!.weight;
    weight = 0;
    while (j > i && weight + sorted[j]!.weight <= tail) weight += sorted[j--]!.weight;
    return [Math.min(0, sorted[i]!.v), Math.max(0, sorted[j]!.v)];
  }
  let power = 0,
    low = 0,
    high = 0;
  for (const s of samples) power = Math.max(power, s.weight);
  for (const s of samples) {
    if (!(s.weight > 0) || s.weight < 0.005 * power) continue;
    low = Math.min(low, s.v);
    high = Math.max(high, s.v);
  }
  return [low, high];
}

export function scaleForRange(
  mode: SpectralModality,
  below: number,
  above: number,
  acq: AcquiredStripCalibration,
  measuredSide: 'both' | 'above' | 'below' = 'both',
): AutoStripScale | null {
  if (!(Math.max(below, above) > acq.spectral.wallFilterMps)) return null;
  const padding = mode === 'tdi' ? 0.012 : 0.075;
  const neg = 1.25 * below + padding,
    pos = 1.25 * above + padding;
  const needed = Math.max((neg + pos) / 2, Math.max(neg, pos) / 1.78);
  const step = mode === 'tdi' ? 0.02 : 0.05;
  const range = SPECTRAL_SCALE_RANGE[mode];
  const hprf = mode === 'pw' && Boolean(acq.spectral.hprf);
  const maxAllowed = hprf ? PW_HPRF_MAX_SCALE_MPS : range.max;
  let frequencyMHz = acq.frequencyMHz;
  let maxScale = maxAllowed;
  if (mode !== 'cw') {
    // Keep the sample volume at the chosen depth. When HPRF is on, honor its expanded PRF ceiling
    // first, and cap the f0 step-down target at maxAllowed so unachievable jets never waste f0 drops
    // once maxScale has already reached the slider cap.
    const limitAt = (mhz: number) =>
      Math.min(
        maxAllowed,
        depthLimitedPulsedAcquisition(
          acq.gateDepthCm,
          acq.spectral.gateLengthCm,
          mhz,
          needed,
          undefined,
          hprf,
        ).maxScaleMps,
      );
    maxScale = limitAt(frequencyMHz);
    const targetScale = Math.min(needed, maxAllowed);
    while (maxScale < targetScale && frequencyMHz > 1.5) {
      frequencyMHz = Math.max(1.5, frequencyMHz - 0.25);
      maxScale = limitAt(frequencyMHz);
    }
  }
  const scaleMps = Math.min(maxScale, Math.max(range.min, Math.ceil(needed / step - 1e-8) * step));
  const shift = Math.max(-0.78 * scaleMps, Math.min(0.78 * scaleMps, (pos - neg) / 2));
  const baselineShiftMps = Math.round(shift * 1000) / 1000;
  const current = effectiveSpectralSettings(acq);
  const bin = (2 * current.scaleMps) / SPECTRAL_BINS;
  // Keep returns on both sides in the recommended display. A transmitral CW
  // tracing only requires the incoming side to fit, including when inverted.
  // For pulsed modes, require a 4-bin interior margin matching detectSpectralAliasing's
  // 4 Nyquist edge bins so near-Nyquist flows do not deadlock with currentFits=true.
  const slack = mode === 'cw' ? bin : -4 * bin;
  const within = (negativeLimit: number, positiveLimit: number, margin = 1) =>
    (measuredSide === 'above' || below * margin <= negativeLimit) &&
    (measuredSide === 'below' || above * margin <= positiveLimit);
  const currentFits = within(
    current.scaleMps - current.baselineShiftMps + slack,
    current.scaleMps + current.baselineShiftMps + slack,
  );
  return {
    scaleMps,
    baselineShiftMps,
    frequencyMHz,
    currentFits,
    fits: within(scaleMps - baselineShiftMps, scaleMps + baselineShiftMps, 1.03),
  };
}

export function recommendStripScale(
  target: ScaleTarget,
  acq: AcquiredStripCalibration,
  ranges: Float32Array,
  phases: Float32Array,
  times: Float64Array,
  marks: PhaseMarks,
  start = 0,
  end = times.length - 1,
  origins?: CwOrigins,
): AutoStripScale | null {
  const mode = acq.modality;
  if (mode !== 'pw' && mode !== 'cw' && mode !== 'tdi') return null;
  const lows: number[] = [],
    highs: number[] = [];
  const newest = times.reduce((a, b) => Math.max(a, b), 0);
  const aorticCw = mode === 'cw' && target === 'aortic';
  const arCw = mode === 'cw' && target === 'ar-pht';
  const rootSpeed: [number, number] = [0, 0];
  const regurgitation: [number, number] = [0, 0];
  let rootColumns = 0;
  const margin = 0.2 * (marks.ejectionEnd - marks.ejectionStart);
  for (let i = start; i <= end; i++) {
    if (!times[i] || newest - times[i]! > 2.5) continue;
    const ph = phases[i]!;
    const source = (aorticCw || arCw) && origins?.[i];
    if (source) {
      // Determine ejection direction from mid-systolic root blood, away from valve transitions.
      const central = ph >= marks.ejectionStart + margin && ph <= marks.ejectionEnd - margin;
      for (const side of [0, 1] as const) {
        if (aorticCw && central) rootSpeed[side] += source[CwSite.Aorta + side] ?? 0;
        if (ph >= marks.ejectionEnd)
          regurgitation[side] = Math.max(regurgitation[side], source[CwSite.AorticRegurgitation + side] ?? 0);
      }
      if (aorticCw && central && Math.max(source[CwSite.Aorta]!, source[CwSite.Aorta + 1]!) > acq.spectral.wallFilterMps)
        rootColumns++;
    }
    if (mode !== 'tdi' && target !== 'all') {
      const diastolic = target === 'mitral-inflow' || target === 'mitral-pht' || target === 'mitral-mean-gradient' || target === 'ar-pht';
      const from = diastolic
        ? target === 'ar-pht'
          ? marks.ejectionEnd
          : marks.mitralOpen
        : marks.ejectionStart;
      const to = diastolic ? 1 : marks.ejectionEnd;
      if (ph < from || ph > to) continue;
    }
    const lo = ranges[2 * i]!,
      hi = ranges[2 * i + 1]!;
    lows.push(acq.spectral.invert ? hi : -lo);
    highs.push(acq.spectral.invert ? -lo : hi);
  }
  if (lows.length < 5) return null;
  // One anomalous column cannot set the acquisition range; for full-cycle Auto-Optimize ('all'),
  // trim the top ~3% of columns (min 2) so brief valve clicks never inflate display scale.
  const peak = (v: number[]) => {
    const sorted = v.slice().sort((a, b) => b - a);
    const idx =
      target === 'all' ? Math.min(sorted.length - 1, Math.max(2, Math.floor(sorted.length * 0.03))) : 1;
    return sorted[idx]!;
  };
  const forward = rootSpeed[0] >= rootSpeed[1] ? 0 : 1;
  const reverse = forward === 0 ? 1 : 0;
  if (rootColumns >= 3 && rootSpeed[forward] > 2 * rootSpeed[reverse] &&
      regurgitation[reverse] > acq.spectral.wallFilterMps) {
    // Keep all systolic velocities on the forward side, including competing LVOT and atrial jets.
    // An independently sampled reverse AR jet must not size the display or invalidate its fit.
    const below = (forward === 0) !== acq.spectral.invert;
    return scaleForRange(mode, below ? peak(lows) : 0, below ? 0 : peak(highs), acq, below ? 'below' : 'above');
  }
  if (arCw) {
    const arSide: 0 | 1 = regurgitation[0] >= regurgitation[1] ? 0 : 1;
    const other: 0 | 1 = arSide === 0 ? 1 : 0;
    if (regurgitation[arSide] > acq.spectral.wallFilterMps && regurgitation[arSide] > 2 * regurgitation[other]) {
      // Size and validate strictly on the diastolic AR jet side so an opposite systolic tail at ejectionEnd
      // (e.g. mixed AS+AR) never inflates scale or invalidates fit.
      const below = (arSide === 0) !== acq.spectral.invert;
      return scaleForRange(mode, below ? peak(lows) : 0, below ? 0 : peak(highs), acq, below ? 'below' : 'above');
    }
  }
  const mitralCw = mode === 'cw' && (target === 'mitral-mean-gradient' || target === 'mitral-pht');
  const measuredSide = mitralCw ? (acq.spectral.invert ? 'below' : 'above') : 'both';
  return scaleForRange(mode, peak(lows), peak(highs), acq, measuredSide);
}
