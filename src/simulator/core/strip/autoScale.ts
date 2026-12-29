import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import {
  PW_HPRF_MAX_SCALE_MPS,
  recommendedSpectralWallFilterMps,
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
  /** Scale-proportional wall filter (m/s) so narrowed CW/PW spectra connect cleanly to baseline 0. */
  wallFilterMps?: number;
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

const PULSED_EDGE_BINS = 4;
const TDI_AUTO_MIN_SCALE_MPS = 0.16;
const TDI_AUTO_HEADROOM = 2.0;

export function scaleForRange(
  mode: SpectralModality,
  below: number,
  above: number,
  acq: AcquiredStripCalibration,
  measuredSide: 'both' | 'above' | 'below' = 'both',
): AutoStripScale | null {
  const peak = Math.max(below, above);
  if (!(peak > acq.spectral.wallFilterMps)) return null;
  const neg = 1.25 * below + 0.075,
    pos = 1.25 * above + 0.075;
  // In pulsed modes, reserve the same 4-bin interior margin on each Nyquist edge that
  // detectSpectralAliasing checks (4 * 2*scale/SPECTRAL_BINS = 8/SPECTRAL_BINS * scale)
  // consistently across scale sizing, baseline shift, fits, and currentFits so fits => currentFits.
  const edgeFrac = mode === 'cw' ? 0 : (2 * PULSED_EDGE_BINS) / SPECTRAL_BINS;
  // Frame both annular directions around zero. Keep small waves small even at full auto zoom.
  const needed = mode === 'tdi'
    ? Math.max(TDI_AUTO_MIN_SCALE_MPS, TDI_AUTO_HEADROOM * peak)
    : Math.max((neg + pos) / (2 * (1 - edgeFrac)), Math.max(neg, pos) / (1.78 - edgeFrac));
  const step = mode === 'tdi' ? 0.02 : 0.05;
  const range = SPECTRAL_SCALE_RANGE[mode];
  const hprf = mode === 'pw' && Boolean(acq.spectral.hprf);
  const maxAllowed = hprf ? PW_HPRF_MAX_SCALE_MPS : range.max;
  // Always start from at least 2.5 MHz so CW, TDI, and unaliased PW recover crisp 2.5 MHz imaging
  // after a previous high-velocity PW step-down (e.g. MS mitral PW or HOCM LVOT survey at 1.5 MHz).
  let frequencyMHz = Math.max(2.5, acq.frequencyMHz);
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
  // A Float32 TDI peak on a step boundary (e.g. 14 cm/s) can round just above it.
  const stepTolerance = mode === 'tdi' ? 1e-6 : 1e-8;
  const scaleMps = Math.min(maxScale, Math.max(range.min, Math.ceil(needed / step - stepTolerance) * step));
  const recSlack = mode === 'cw' ? 0 : -edgeFrac * scaleMps;
  let shift = mode === 'tdi' ? 0 : Math.max(-0.78 * scaleMps, Math.min(0.78 * scaleMps, (pos - neg) / 2));
  if (mode === 'pw') {
    // Keep shift inside the feasible 4-bin interior window whenever one exists at this scaleMps,
    // so clamping at ±0.78*scaleMps never pushes the opposite side past its 4-bin Nyquist margin.
    const usable = scaleMps + recSlack;
    const minShift =
      measuredSide === 'below' ? -0.78 * scaleMps : Math.max(-0.78 * scaleMps, above * 1.03 - usable);
    const maxShift =
      measuredSide === 'above' ? 0.78 * scaleMps : Math.min(0.78 * scaleMps, usable - below * 1.03);
    if (minShift <= maxShift) shift = Math.max(minShift, Math.min(maxShift, shift));
  }
  const baselineShiftMps = Math.round(shift * 1000) / 1000;
  const current = effectiveSpectralSettings(acq);
  const bin = (2 * current.scaleMps) / SPECTRAL_BINS;
  // Keep returns on both sides in the recommended display. A transmitral CW
  // tracing only requires the incoming side to fit, including when inverted.
  const curSlack = mode === 'cw' ? bin : -PULSED_EDGE_BINS * bin;
  const within = (negativeLimit: number, positiveLimit: number, margin = 1) =>
    (measuredSide === 'above' || below * margin <= negativeLimit) &&
    (measuredSide === 'below' || above * margin <= positiveLimit);
  const currentFits = within(
    current.scaleMps - current.baselineShiftMps + curSlack,
    current.scaleMps + current.baselineShiftMps + curSlack,
  );
  const fits = within(
    scaleMps - baselineShiftMps + recSlack,
    scaleMps + baselineShiftMps + recSlack,
    1.03,
  );
  const wallFilterMps = recommendedSpectralWallFilterMps(mode, scaleMps);
  return {
    scaleMps,
    baselineShiftMps,
    frequencyMHz,
    wallFilterMps,
    currentFits,
    fits,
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
  aliased = false,
): AutoStripScale | null {
  const mode = acq.modality;
  if (mode !== 'pw' && mode !== 'cw' && mode !== 'tdi') return null;
  const lows: number[] = [],
    highs: number[] = [];
  const oppDiaLows: number[] = [],
    oppDiaHighs: number[] = [];
  const newest = times.reduce((a, b) => Math.max(a, b), 0);
  const aorticCw = mode === 'cw' && target === 'aortic';
  const arCw = mode === 'cw' && target === 'ar-pht';
  const trCw = mode === 'cw' && target === 'tr-vmax';
  const rootSpeed: [number, number] = [0, 0];
  const regurgitation: [number, number] = [0, 0];
  let rootColumns = 0;
  const margin = 0.2 * (marks.ejectionEnd - marks.ejectionStart);
  const cols = times.length;
  const c0 = cols > 0 ? Math.max(0, Math.min(cols - 1, start)) : 0;
  const c1 = cols > 0 ? Math.max(0, Math.min(cols - 1, end)) : -1;
  const count = cols > 0 && c1 >= 0 ? (c0 <= c1 ? c1 - c0 + 1 : cols - c0 + c1 + 1) : 0;
  const recent = (i: number) => Boolean(times[i]) && newest - times[i]! <= 2.5;
  for (let k = 0; k < count; k++) {
    const i = (c0 + k) % cols;
    if (!recent(i)) continue;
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
      if (ph < from || ph > to) {
        // In TR CW, also record opposite-side diastolic tricuspid inflow so the baseline reserves
        // clean headroom instead of flat-topping physiologic E/A filling at the display edge.
        if (trCw && ph >= (marks.tricuspidOpen ?? marks.mitralOpen)) {
          const loD = ranges[2 * i]!,
            hiD = ranges[2 * i + 1]!;
          oppDiaLows.push(acq.spectral.invert ? hiD : -loD);
          oppDiaHighs.push(acq.spectral.invert ? -loD : hiD);
        }
        continue;
      }
    }
    let lo = ranges[2 * i]!,
      hi = ranges[2 * i + 1]!;
    if (mode === 'tdi') {
      // Keep the velocity supported by two consecutive columns, even across column 0.
      // A lone spike or a pair straddling the sweep head cannot set the scale.
      const prev = (i + cols - 1) % cols;
      const paired = (k > 0 || count === cols) && recent(prev) && times[prev]! < times[i]!;
      lo = paired ? Math.max(lo, ranges[2 * prev]!) : 0;
      hi = paired ? Math.min(hi, ranges[2 * prev + 1]!) : 0;
    }
    lows.push(acq.spectral.invert ? hi : -lo);
    highs.push(acq.spectral.invert ? -lo : hi);
  }
  if (lows.length < 5) return null;
  const peak = (v: number[]) => {
    // All TDI targets retain narrow s′ and a′ crests regardless of sweep length.
    if (mode === 'tdi') return Math.max(...v);
    const sorted = v.slice().sort((a, b) => b - a);
    const idx = target === 'all' ? Math.min(sorted.length - 1, Math.max(2, Math.floor(sorted.length * 0.03))) : 1;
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
  const below = peak(lows);
  const above = peak(highs);
  if (trCw) {
    if (!(Math.max(below, above) > acq.spectral.wallFilterMps)) return null;
    const trBelow = below >= above;
    const oppSamples = trBelow ? oppDiaHighs : oppDiaLows;
    const oppInflow = oppSamples.length >= 3 ? Math.min(1.15, Math.max(0, peak(oppSamples))) : 0;
    const recBelow = trBelow ? below : Math.max(below, oppInflow);
    const recAbove = trBelow ? Math.max(above, oppInflow) : above;
    return scaleForRange(mode, recBelow, recAbove, acq, trBelow ? 'below' : 'above');
  }
  const measuredSide = mitralCw ? (acq.spectral.invert ? 'below' : 'above') : 'both';
  if (aliased && mode !== 'cw') {
    // The rendered strip aliased even though the unfolded range fit marginally inside Nyquist:
    // expand the aliased-side envelope beyond the current Nyquist limit (+18%) so the new setup
    // genuinely widens scaleMps and/or shifts the baseline toward the wrapped flow.
    const cur = effectiveSpectralSettings(acq);
    const negCap = Math.max(0, cur.scaleMps - cur.baselineShiftMps);
    const posCap = Math.max(0, cur.scaleMps + cur.baselineShiftMps);
    const negFrac = negCap > 1e-6 ? below / negCap : 0;
    const posFrac = posCap > 1e-6 ? above / posCap : 0;
    const expBelow = (negFrac >= 0.65 * posFrac ? Math.max(below, negCap) : below) * 1.18;
    const expAbove = (posFrac >= 0.65 * negFrac ? Math.max(above, posCap) : above) * 1.18;
    const expanded = scaleForRange(mode, expBelow, expAbove, acq, measuredSide);
    return expanded ? { ...expanded, currentFits: false } : null;
  }
  return scaleForRange(mode, below, above, acq, measuredSide);
}
