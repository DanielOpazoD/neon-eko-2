import { aseSweepDurationS } from '@/clinical/formulas';
import {
  CLICK_SIGMA_S,
  ENVELOPE_EXPONENT,
  cwEnvelopeThreshold,
  cwJetEnvelopeThreshold,
  envelopeNoiseCeiling,
  envelopeThreshold,
  isClickColumn,
  PW_MODAL_EDGE_FRAC,
  SPECTRAL_BINS,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import { checkAorticEnvelope, checkMitralRegurgitationEnvelope, type CwOrigins, type SpectralTraceTarget } from './outflowQuality';
import { inferNeuralSpectralEnvelope } from '@/simulator/ai/echoDopplerNet';
import { summarizeEnvelope } from '@/simulator/measurements/vti';
import type { PhaseMarks, SimResponse } from '../protocol';
import { findSpectralBeatSpans, spanColAt, spanLength } from './stripBeatSpans';

export const STRIP_MM_WIDTH = 100; // physical width represented by the strip (mm)

/**
 * How far one column of an auto-traced envelope may stand above both of its neighbours before it is
 * taken for a line and not a flow (decision 232). A flow rises steeply — up to 0.47 m/s per column
 * (6.3 ms) in the jet of the severe stenosis and 0.75 at the onset of the severe regurgitation —
 * but keeps rising or falls back over several columns; it does not gain and lose half a metre per
 * second within one.
 */
const SPIKE_MPS = 0.5;

/**
 * Estimate the quieter side's p90 and flag bilateral snow. A null level keeps
 * the exact classical trace. A raised floor (p10) catches dense snow. Uniform 0.22·U snow
 * has nearly the same p10 as clean receiver noise, but produces many isolated
 * peaks above its calibrated ceiling. Require bilateral evidence to switch
 * to neural inference, including a threshold crossing on each side.
 */
function spectralSnowLevel(
  strip: Float32Array,
  colAt: (k: number) => number,
  colCount: number,
  click: readonly boolean[],
  vMax: number,
  span: number,
  spectral: SpectralSettings,
  detectionThreshold: number,
) {
  const ceiling = envelopeNoiseCeiling(spectral);
  const baseBin = Math.max(0, Math.min(SPECTRAL_BINS, (vMax / span) * SPECTRAL_BINS));
  const evalPass = (skipClicks: boolean) => {
    const side = () => ({ hist: new Uint32Array(101), total: 0, peaks: 0, detectable: false });
    const pos = side();
    const neg = side();
    const sample = (s: typeof pos, base: number, from: number, to: number) => {
      const stride = colCount < 8 || to - from < 36 ? 1 : 4;
      for (let b = from; b < to; b += stride) {
        const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (Math.abs(vBin) <= spectral.wallFilterMps) continue;
        const level = strip[base + b] ?? 0;
        const idx = Number.isFinite(level) ? Math.max(0, Math.min(100, Math.floor(level * 100))) : 0;
        s.hist[idx] = s.hist[idx]! + 1;
        s.total++;
        if (level > detectionThreshold) s.detectable = true;
        if (level > ceiling && b > from && b + 1 < to) {
          const neighbor = Math.max(strip[base + b - 1]!, strip[base + b + 1]!);
          if (level - neighbor > ceiling / 8) s.peaks++;
        }
      }
    };
    let colsUsed = 0;
    const strideCol = Math.max(1, Math.floor(colCount / 24));
    for (let i = 0; i < colCount; i += strideCol) {
      if (skipClicks && click[i]) continue;
      colsUsed++;
      const base = colAt(i) * SPECTRAL_BINS;
      sample(pos, base, 0, Math.floor(baseBin));
      sample(neg, base, Math.ceil(baseBin), SPECTRAL_BINS);
    }
    const quantile = (s: typeof pos, fraction: number) => {
      const target = Math.ceil(s.total * fraction);
      let acc = 0;
      for (let h = 0; h < s.hist.length; h++) {
        acc += s.hist[h]!;
        if (acc >= target) return h / 100;
      }
      return 1;
    };
    const noisy = (s: typeof pos) =>
      s.total >= 12 && s.detectable && (quantile(s, 0.1) >= 0.10 || s.peaks >= 0.05 * s.total);
    const bilateral = noisy(pos) && noisy(neg);
    // A very short or heavily shifted strip can have few samples on one side.
    // Strong broadband snow on the wider side warrants a contrast check only.
    const wide = pos.total >= neg.total ? pos : neg;
    const narrow = wide === pos ? neg : pos;
    const limited = narrow.total < 128 && wide.detectable && wide.peaks >= 0.10 * wide.total;
    // If the entire opposite side lies inside the wall filter, a real jet can
    // dominate the wide side's p90. Bound it by the uniform snow estimate 4·p25.
    const level = bilateral || limited
      ? Math.min(quantile(wide, 0.9), narrow.total ? quantile(narrow, 0.9) : 4 * quantile(wide, 0.25))
      : null;
    return { level, bilateral, colsUsed };
  };
  // Under severe snow the click detector can mask the entire selection.
  const first = evalPass(true);
  return first.colsUsed >= 6 ? first : evalPass(false);
}

/**
 * EchoDopplerNet predicts velocities without a confidence channel. Verify
 * sustained contrast in the measured bins under its signed contour before
 * accepting a trace. Require three adjacent bright bins in four consecutive
 * columns (all columns for shorter classical traces) since even pure thermal
 * snow can produce isolated bright pairs.
 */
function hasJetSupport(
  strip: Float32Array,
  colAt: (k: number) => number,
  candidate: readonly number[],
  vMax: number,
  binWidth: number,
  spectral: SpectralSettings,
  snowLevel: number,
): boolean {
  const threshold = snowLevel + envelopeNoiseCeiling(spectral);
  let run = 0;
  for (let i = 0; i < candidate.length; i++) {
    const v = candidate[i]!;
    if (Math.abs(v) <= spectral.wallFilterMps) {
      run = 0;
      continue;
    }
    const wall = Math.sign(v) * spectral.wallFilterMps;
    const from = Math.max(0, Math.floor((vMax - Math.max(v, wall)) / binWidth));
    const to = Math.min(SPECTRAL_BINS, Math.ceil((vMax - Math.min(v, wall)) / binWidth));
    const base = colAt(i) * SPECTRAL_BINS;
    let brightBins = 0;
    for (let b = from; b < to; b++) {
      brightBins = strip[base + b]! > threshold ? brightBins + 1 : 0;
      if (brightBins >= 3) break;
    }
    run = brightBins >= 3 ? run + 1 : 0;
    if (run >= Math.min(4, candidate.length)) return true;
  }
  return false;
}

/**
 * Direct neural spectral envelope tracing powered by `EchoDopplerNet-Int8 v3` (noise- and valve-click-immune).
 * Selects the dominant flow polarity (above vs below baseline) and returns the same `autoTrace` contract.
 */
export function autoTraceSpectralEnvelopeNeural(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  spectral: SpectralSettings,
  reqX0: number,
  reqX1: number,
): Extract<SimResponse, { kind: 'autoTrace' }> {
  if (
    !Number.isFinite(cols) ||
    cols <= 0 ||
    !Number.isFinite(reqX0) ||
    !Number.isFinite(reqX1)
  ) {
    return {
      kind: 'autoTrace',
      velocitiesMps: [],
      secondsPerColumn: 0,
      x0: 0,
      pixelsPerColumn: 1,
    };
  }
  const safeDisplayCols = Number.isFinite(displayCols) && displayCols > 0 ? displayCols : cols;
  const pixelsPerColumn = safeDisplayCols / cols;
  const secondsShown = aseSweepDurationS(spectral.sweepSpeedMmPerS, STRIP_MM_WIDTH);
  const spc = secondsShown / cols;
  const c0 = Math.max(0, Math.min(cols - 1, Math.floor(reqX0 / pixelsPerColumn)));
  const c1 = Math.max(0, Math.min(cols - 1, Math.floor(reqX1 / pixelsPerColumn)));
  const wrapped = reqX0 > reqX1 && c0 > c1;
  const colCount = wrapped ? cols - c0 + (c1 + 1) : Math.max(0, c1 - c0) + 1;
  const { posMps, negMps } = inferNeuralSpectralEnvelope(strip, cols, c0, colCount, wrapped, spectral);
  let sumPos = 0;
  let sumNeg = 0;
  for (let i = 0; i < colCount; i++) {
    sumPos += posMps[i]!;
    sumNeg -= negMps[i]!;
  }
  const chosen = sumPos >= sumNeg ? posMps : negMps;
  return {
    kind: 'autoTrace',
    velocitiesMps: Array.from(chosen),
    secondsPerColumn: spc,
    x0: (c0 + 0.5) * pixelsPerColumn,
    pixelsPerColumn,
  };
}

/**
 * Auto-trace the spectral velocity envelope between two display x coordinates, bridging valve
 * clicks and suppressing single-column click-tail spikes.
 *
 * Per ASE 2019 / Quiñones et al. (JASE 2002):
 * - PW/TDI (`modal = true`): traces the outer edge of the dense modal velocity ridge (-3 dB half-power
 *   threshold `PW_MODAL_EDGE_FRAC * peak`), excluding low-intensity spectral broadening fringes.
 * - CW (`modal = false`): traces the outer edge of the filled spectral jet.
 */
export function autoTraceSpectralEnvelope(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  spectral: SpectralSettings,
  reqX0: number,
  reqX1: number,
  modal: boolean | 'pw-outer' = false,
  clicks: 'standard' | 'bilateral-cw' = 'standard',
): Extract<SimResponse, { kind: 'autoTrace' }> {
  const isPulsed = modal === true || modal === 'pw-outer';
  const useOuterEdge = modal === false || modal === 'pw-outer';
  const { vMin, vMax } = spectralRange(spectral);
  const span = vMax - vMin;
  const binWidthMps = span / SPECTRAL_BINS;
  const pixelsPerColumn = (displayCols || cols) / cols;
  const secondsShown = aseSweepDurationS(spectral.sweepSpeedMmPerS, STRIP_MM_WIDTH);
  const spc = cols ? secondsShown / cols : 0;
  // Contract: reqX0 <= reqX1 traces contiguous [c0..c1]; reqX0 > reqX1 (with c0 > c1) traces
  // chronologically across the circular strip wrap boundary [c0..cols-1, 0..c1].
  const c0 = Math.max(0, Math.min(cols - 1, Math.floor(reqX0 / pixelsPerColumn)));
  const c1 = Math.max(0, Math.min(cols - 1, Math.floor(reqX1 / pixelsPerColumn)));
  const wrapped = reqX0 > reqX1 && c0 > c1;
  const colCount = wrapped ? cols - c0 + (c1 + 1) : Math.max(0, c1 - c0) + 1;
  const colAt = (k: number) => (wrapped ? (c0 + k) % cols : c0 + k);
  const baselineBin = Math.max(0, Math.min(SPECTRAL_BINS, (vMax / span) * SPECTRAL_BINS));
  const binScale = Math.max(1, Math.round(SPECTRAL_BINS / 128));
  const maxGap = (isPulsed ? 1 : 2) * binScale;
  const wallMargin = (isPulsed ? 0.5 : 1) * binScale * binWidthMps;

  /** Envelope velocity (m/s) of column x on one side of the baseline; 0 without signal there. */
  const edgeOn = (x: number, above: boolean): number => {
    const base = x * SPECTRAL_BINS;
    const wallCut = spectral.wallFilterMps + wallMargin;
    let max = 0;
    let modalMinVel = wallCut;
    if (isPulsed) {
      // Compute PW/TDI peak amplitude strictly on the traced side outside the wall-filter band so
      // opposite-side myocardial wall-thump clutter never raises detectThr above real blood flow.
      // For blood-velocity PW (scale >= 0.40 m/s, excluding TDI), also shield against +25 dB
      // same-side near-baseline annular/wall motion (< 0.18 m/s) whenever >= 2 contiguous bins
      // of real blood flow exist above 0.18 m/s.
      const noiseThr = envelopeThreshold(0, spectral);
      const clutterCut = spectral.scaleMps > 0.4 ? Math.max(wallCut, 0.18) : wallCut;
      let flowMax = 0;
      let flowRun = 0;
      let hasBloodFlow = false;
      if (above) {
        for (let b = Math.floor(baselineBin) - 1; b >= 0; b--) {
          const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
          if (vBin <= wallCut) continue;
          const val = strip[base + b] ?? 0;
          if (val > max) max = val;
          if (clutterCut > wallCut && vBin >= clutterCut) {
            if (val > flowMax) flowMax = val;
            if (val > noiseThr) {
              if (++flowRun >= 2) hasBloodFlow = true;
            } else {
              flowRun = 0;
            }
          }
        }
      } else {
        for (let b = Math.ceil(baselineBin); b < SPECTRAL_BINS; b++) {
          const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
          if (-vBin <= wallCut) continue;
          const val = strip[base + b] ?? 0;
          if (val > max) max = val;
          if (clutterCut > wallCut && -vBin >= clutterCut) {
            if (val > flowMax) flowMax = val;
            if (val > noiseThr) {
              if (++flowRun >= 2) hasBloodFlow = true;
            } else {
              flowRun = 0;
            }
          }
        }
      }
      if (hasBloodFlow) {
        max = flowMax;
        modalMinVel = clutterCut;
      }
    } else {
      for (let b = 0; b < SPECTRAL_BINS; b++) max = Math.max(max, strip[base + b] ?? 0);
    }
    const detectThr = useOuterEdge ? cwEnvelopeThreshold(max, spectral) : envelopeThreshold(max, spectral);
    // Bin b is centred at (b + 0.5); linearly interpolate the exact sub-bin threshold crossing.
    let edgeBin = baselineBin;
    if (useOuterEdge) {
      // CW ASE outer-envelope detector: scan inward from the highest-velocity edge for the
      // outermost contiguous spectral jet body (>= 2 consecutive bins above threshold, rejecting
      // independent single-bin noise while resolving razor-sharp HOCM SAM dagger tips at 256 bins).
      const minRun = 2;
      const highVelCutoff = Math.max(1.1, spectral.wallFilterMps + 0.5);
      const binThr = (b: number, jetThr: number): number => {
        const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        return Math.abs(vBin) >= highVelCutoff ? jetThr : detectThr;
      };
      if (above) {
        const limit = Math.floor(baselineBin) - 1;
        let highVelMax = 0;
        for (let b = 0; b <= limit; b++) {
          const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
          if (vBin >= highVelCutoff) highVelMax = Math.max(highVelMax, strip[base + b] ?? 0);
        }
        const jetThr = cwJetEnvelopeThreshold(max, highVelMax, spectral);
        let run = 0;
        let outerBin = -1;
        for (let b = 0; b <= limit; b++) {
          if ((strip[base + b] ?? 0) > binThr(b, jetThr)) {
            if (++run >= minRun) {
              outerBin = b - minRun + 1;
              break;
            }
          } else {
            run = 0;
          }
        }
        if (outerBin >= 0) {
          const thrEdge = binThr(outerBin, jetThr);
          if (outerBin > 0) {
            const vIn = strip[base + outerBin] ?? thrEdge;
            const vOut = strip[base + outerBin - 1] ?? 0;
            const frac = Math.max(0, Math.min(1, (vIn - thrEdge) / Math.max(1e-6, vIn - vOut)));
            edgeBin = outerBin + 0.5 - frac;
          } else {
            edgeBin = 0.5;
          }
        }
      } else {
        const limit = Math.ceil(baselineBin);
        let highVelMax = 0;
        for (let b = SPECTRAL_BINS - 1; b >= limit; b--) {
          const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
          if (-vBin >= highVelCutoff) highVelMax = Math.max(highVelMax, strip[base + b] ?? 0);
        }
        const jetThr = cwJetEnvelopeThreshold(max, highVelMax, spectral);
        let run = 0;
        let outerBin = -1;
        for (let b = SPECTRAL_BINS - 1; b >= limit; b--) {
          if ((strip[base + b] ?? 0) > binThr(b, jetThr)) {
            if (++run >= minRun) {
              outerBin = b + minRun - 1;
              break;
            }
          } else {
            run = 0;
          }
        }
        if (outerBin >= 0) {
          const thrEdge = binThr(outerBin, jetThr);
          if (outerBin < SPECTRAL_BINS - 1) {
            const vIn = strip[base + outerBin] ?? thrEdge;
            const vOut = strip[base + outerBin + 1] ?? 0;
            const frac = Math.max(0, Math.min(1, (vIn - thrEdge) / Math.max(1e-6, vIn - vOut)));
            edgeBin = outerBin + 0.5 + frac;
          } else {
            edgeBin = SPECTRAL_BINS - 0.5;
          }
        }
      }
    } else if (above) {
      // PW/TDI modal ridge: walk outward from the brightest flow bin outside the wall-filter band
      // so near-baseline myocardial wall clutter never hijacks a hollow laminar PW spectrum.
      let peak = -1;
      let peakVal = detectThr;
      for (let b = Math.floor(baselineBin) - 1; b >= 0; b--) {
        const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (vBin <= modalMinVel) continue;
        const val = strip[base + b] ?? 0;
        if (val > peakVal) {
          peakVal = val;
          peak = b;
        }
      }
      const traceThr = Math.max(detectThr, PW_MODAL_EDGE_FRAC * peakVal);
      let lastBin = -1;
      let gap = 0;
      for (let b = peak; peak >= 0 && b >= 0; b--) {
        if ((strip[base + b] ?? 0) > traceThr) {
          lastBin = b;
          gap = 0;
        } else if (++gap > maxGap) break;
      }
      if (lastBin >= 0) {
        if (lastBin > 0) {
          const vIn = strip[base + lastBin] ?? traceThr;
          const vOut = strip[base + lastBin - 1] ?? 0;
          const frac = Math.max(0, Math.min(1, (vIn - traceThr) / Math.max(1e-6, vIn - vOut)));
          edgeBin = lastBin + 0.5 - frac;
        } else {
          edgeBin = 0.5;
        }
      }
    } else {
      let peak = -1;
      let peakVal = detectThr;
      for (let b = Math.ceil(baselineBin); b < SPECTRAL_BINS; b++) {
        const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (-vBin <= modalMinVel) continue;
        const val = strip[base + b] ?? 0;
        if (val > peakVal) {
          peakVal = val;
          peak = b;
        }
      }
      const traceThr = Math.max(detectThr, PW_MODAL_EDGE_FRAC * peakVal);
      let lastBin = -1;
      let gap = 0;
      for (let b = peak; peak >= 0 && b < SPECTRAL_BINS; b++) {
        if ((strip[base + b] ?? 0) > traceThr) {
          lastBin = b;
          gap = 0;
        } else if (++gap > maxGap) break;
      }
      if (lastBin >= 0) {
        if (lastBin < SPECTRAL_BINS - 1) {
          const vIn = strip[base + lastBin] ?? traceThr;
          const vOut = strip[base + lastBin + 1] ?? 0;
          const frac = Math.max(0, Math.min(1, (vIn - traceThr) / Math.max(1e-6, vIn - vOut)));
          edgeBin = lastBin + 0.5 + frac;
        } else {
          edgeBin = SPECTRAL_BINS - 0.5;
        }
      }
    }
    // A single unresolved line has no resolvable outer flow boundary: its threshold edge includes
    // the width of the acquisition window. Blend smoothly from the power centroid to the outer edge
    // using the noise-immune power-weighted RMS width σ so clinical laminar E-waves (σ ≈ 2.4–2.7)
    // stay smoothly on the outer edge with zero binary span-cutoff chatter while zero-dispersion
    // analytical plugs (PW σ ≈ 2.02, CW σ ≈ 0.50) track their true centre of power.
    if (edgeBin !== baselineBin && spectral.scaleMps > 0.4 && modal !== 'pw-outer') {
      const floor = envelopeThreshold(0, spectral);
      let first = -1, last = -1, weight = 0, moment = 0, m2 = 0;
      const start = above ? 0 : Math.ceil(baselineBin);
      const stop = above ? Math.floor(baselineBin) : SPECTRAL_BINS;
      for (let b = start; b < stop; b++) {
        const level = strip[base + b]!;
        if (level <= floor) continue;
        if (first < 0) first = b;
        if ((last >= 0 && b !== last + 1) || b === 0 || b === SPECTRAL_BINS - 1) {
          weight = 0;
          break;
        }
        last = b;
        const pos = b + 0.5;
        const power = level ** (1 / ENVELOPE_EXPONENT);
        weight += power;
        moment += pos * power;
        m2 += pos * pos * power;
      }
      if (weight > 0) {
        const mu = moment / weight;
        const sigma = Math.sqrt(Math.max(0, m2 / weight - mu * mu));
        const lo = isPulsed ? 2.05 : 0.90;
        const hi = isPulsed ? 2.35 : 1.40;
        const u = Math.max(0, Math.min(1, (sigma - lo) / (hi - lo)));
        const resolved = u * u * (3 - 2 * u);
        edgeBin = mu + resolved * (edgeBin - mu);
      }
    }
    const v = vMax - (edgeBin / SPECTRAL_BINS) * span;
    // An edge inside the band the wall filter removes is not a flow (decision 232)
    return Math.abs(v) <= spectral.wallFilterMps + wallMargin ? 0 : v;
  };

  // Valve clicks have no envelope: across a click the trace joins the columns on either side (decision 103).
  const core = Array.from({ length: colCount }, (_, i) => {
    const col = colAt(i);
    return isClickColumn(
      strip.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS),
      spectral,
      clicks === 'bilateral-cw' ? clicks : !isPulsed,
    );
  });
  // Bridge 2.5 click widths on each side for faint click tails
  const reach = Math.ceil((2.5 * CLICK_SIGMA_S) / Math.max(1e-6, spc));
  const click = core.map((_, i) =>
    core.slice(Math.max(0, i - reach), i + reach + 1).some(Boolean),
  );

  // Pick one side for the whole selection: the side holding more flow outside valve clicks (decision 232)
  const up: number[] = [];
  const down: number[] = [];
  for (let i = 0; i < colCount; i++) {
    const col = colAt(i);
    up.push(edgeOn(col, true));
    down.push(edgeOn(col, false));
  }

  // Suppress isolated single-column spikes (> SPIKE_MPS above both neighbours), single-column noise
  // islands (flanked by 0 on both sides), and single-column mid-flow dropouts.
  for (const side of [up, down]) {
    for (let i = 0; i < side.length; i++) {
      const prev = i > 0 ? side[i - 1]! : side[i + 1];
      const next = i < side.length - 1 ? side[i + 1]! : prev;
      if (prev === undefined || next === undefined) continue;
      if (Math.abs(side[i]!) - Math.max(Math.abs(prev), Math.abs(next)) > SPIKE_MPS) {
        side[i] = (prev + next) / 2;
      } else if (side[i] !== 0 && i > 0 && i < side.length - 1 && prev === 0 && next === 0) {
        side[i] = 0;
      } else if (
        side[i] === 0 &&
        i > 0 &&
        i < side.length - 1 &&
        prev * next > 0 &&
        Math.min(Math.abs(prev), Math.abs(next)) > spectral.wallFilterMps
      ) {
        side[i] = (prev + next) / 2;
      }
    }
  }

  let flowUp = 0;
  let flowDown = 0;
  for (let i = 0; i < up.length; i++) {
    if (click[i]) continue;
    flowUp += up[i]!;
    flowDown -= down[i]!;
  }
  const velocitiesMps = flowUp >= flowDown ? up : down;

  // Interpolate across bridged valve click columns:
  // - Opening click (0 -> flow): flow begins at the click centre (no phantom pre-opening ramp).
  // - Closing click (flow -> 0): flow terminates at the click centre (no phantom post-closing ramp).
  // - Mid-flow click (flow -> flow): linear bridge across the masked span.
  for (let i = 0; i < velocitiesMps.length; i++) {
    if (!click[i]) continue;
    let a = i - 1;
    let b = i + 1;
    while (a >= 0 && click[a]) a--;
    while (b < velocitiesMps.length && click[b]) b++;
    const va = a >= 0 ? velocitiesMps[a]! : 0;
    const vb = b < velocitiesMps.length ? velocitiesMps[b]! : 0;
    let coreSum = 0;
    let coreCount = 0;
    for (let k = a + 1; k < b; k++) {
      if (core[k]) {
        coreSum += k;
        coreCount++;
      }
    }
    const mid = coreCount > 0 ? coreSum / coreCount : (a + b) / 2;
    if (va === 0 && vb !== 0 && b < velocitiesMps.length) {
      const denom = Math.max(1e-6, b - mid);
      for (let k = a + 1; k < b; k++) {
        velocitiesMps[k] = k <= mid ? 0 : (vb * (k - mid)) / denom;
      }
    } else if (va !== 0 && vb === 0 && a >= 0) {
      const denom = Math.max(1e-6, mid - a);
      for (let k = a + 1; k < b; k++) {
        velocitiesMps[k] = k >= mid ? 0 : (va * (mid - k)) / denom;
      }
    } else {
      for (let k = a + 1; k < b; k++) velocitiesMps[k] = va + ((vb - va) * (k - a)) / (b - a);
    }
    i = b - 1;
  }

  const baseFrac = vMax / span;
  const inWindow = baseFrac >= 0.06 - Number.EPSILON && baseFrac <= 0.94 + Number.EPSILON;
  const detectionThreshold = useOuterEdge ? cwEnvelopeThreshold(0, spectral) : envelopeThreshold(0, spectral);
  const snow = span > 1e-4
    ? spectralSnowLevel(strip, colAt, colCount, click, vMax, span, spectral, detectionThreshold)
    : null;
  if (snow?.bilateral && colCount >= 8 && inWindow) {
    const neural = inferNeuralSpectralEnvelope(strip, cols, c0, colCount, wrapped, spectral);
    // Unify polarity selection with classic path: skip isolated valve-click columns unless severe snow saturates clicks
    let nonClickCols = 0;
    for (let i = 0; i < colCount; i++) {
      if (!click[i]) nonClickCols++;
    }
    const useClickMask = nonClickCols >= Math.max(4, Math.ceil(colCount * 0.2));
    let sumPos = 0;
    let sumNeg = 0;
    for (let i = 0; i < colCount; i++) {
      if (useClickMask && click[i]) continue;
      sumPos += neural.posMps[i]!;
      sumNeg -= neural.negMps[i]!;
    }
    const chosen = sumPos >= sumNeg ? neural.posMps : neural.negMps;
    for (let i = 0; i < colCount; i++) velocitiesMps[i] = chosen[i]!;
  }
  // Verify either candidate in snow, even where neural inference is unsafe.
  if (snow?.level != null && !hasJetSupport(strip, colAt, velocitiesMps, vMax, binWidthMps, spectral, snow.level)) {
    velocitiesMps.fill(0);
  }

  return {
    kind: 'autoTrace',
    velocitiesMps,
    secondsPerColumn: spc,
    // Align trace sample i with the painted centre of column ((c0 + i) % cols)
    x0: (c0 + 0.5) * pixelsPerColumn,
    pixelsPerColumn,
  };
}

export type AutoTraceBeatFailureReason =
  | 'wrong-modality'
  | 'incomplete-beat'
  | 'no-flow'
  | 'aliased'
  | 'clipped-envelope'
  | 'mixed-jet'
  | 'subvalvular-flow'
  | 'unconfirmed-aortic-flow'
  | 'accelerating-lvot'
  | 'unconfirmed-mitral-regurgitation';

export type SystolicBeatWindow = 'ejection' | 'holosystolic';

/**
 * Pure strip-signal PW aliasing detector: returns true when >= 2 non-click columns within `[c0, c1]`
 * simultaneously carry strong flow energy at BOTH the top and bottom Nyquist boundaries (away from
 * the baseline clutter band), indicating spectral wrap-around across ±Nyquist.
 */
export function detectSpectralAliasing(
  strip: Float32Array,
  cols: number,
  c0: number,
  c1: number,
  spectral: SpectralSettings,
): boolean {
  const { vMin, vMax } = spectralRange(spectral);
  const span = vMax - vMin;
  if (!(span > 0) || cols <= 0) return false;
  const edgeBins = 4;
  const wfGuard = spectral.wallFilterMps + Math.min(0.15, 0.25 * (span / 2));
  // Verify the window straddles 0 m/s and the far Nyquist edge clears the baseline clutter band;
  // because the loop requires simultaneous hitTop && hitBot with each edge bin clearing the wall
  // filter, unidirectional near-zero clutter and same-sign shifts stay rejected while shifted PW
  // baselines and low-scale TDI (<= 0.16 m/s) detect true wrap-around.
  const vTop = vMax - ((edgeBins - 0.5) / SPECTRAL_BINS) * span;
  const vBot = vMax - ((SPECTRAL_BINS - edgeBins + 0.5) / SPECTRAL_BINS) * span;
  if (!(vTop > 0 && vBot < 0)) return false;
  if (Math.max(Math.abs(vTop), Math.abs(vBot)) <= wfGuard) return false;

  const start = Math.max(0, Math.min(cols - 1, c0));
  const end = Math.max(0, Math.min(cols - 1, c1));
  const len = start <= end ? end - start + 1 : cols - start + end + 1;
  let wrappedCols = 0;
  for (let k = 0; k < len; k++) {
    const c = (start + k) % cols;
    const base = c * SPECTRAL_BINS;
    const slice = strip.subarray(base, base + SPECTRAL_BINS);
    if (isClickColumn(slice, spectral, false)) continue;
    let colMax = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) colMax = Math.max(colMax, slice[b] ?? 0);
    if (!(colMax > 0)) continue;
    const thr = Math.max(envelopeThreshold(colMax, spectral), 0.28 * colMax);
    let hitTop = false;
    for (let b = 0; b < edgeBins; b++) {
      const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (Math.abs(vBin) >= spectral.wallFilterMps && (slice[b] ?? 0) > thr) {
        hitTop = true;
        break;
      }
    }
    if (!hitTop) continue;
    let hitBot = false;
    for (let b = SPECTRAL_BINS - edgeBins; b < SPECTRAL_BINS; b++) {
      const vBin = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (Math.abs(vBin) >= spectral.wallFilterMps && (slice[b] ?? 0) > thr) {
        hitBot = true;
        break;
      }
    }
    if (hitBot && ++wrappedCols >= 2) return true;
  }
  return false;
}

export const lvotAliasFailure: AutoTraceBeatFailure = {
  ok: false,
  reason: 'aliased',
  message:
    'La señal PW del TSVI presenta aliasing. Comprueba la posición de la muestra antes de la aceleración y ajusta la escala o la línea de base antes de repetir.',
};

export interface AutoTraceBeatSuccess {
  ok: true;
  velocitiesMps: number[];
  secondsPerColumn: number;
  x0: number;
  pixelsPerColumn: number;
  beatIndex: number;
  vtiCm: number;
  vmaxMps: number;
  meanGradientMmHg: number;
  peakGradientMmHg: number;
}

export interface AutoTraceBeatFailure {
  ok: false;
  reason: AutoTraceBeatFailureReason;
  message: string;
}

export type AutoTraceBeatResult = AutoTraceBeatSuccess | AutoTraceBeatFailure;

const MIN_AUTO_BEAT_VTI_CM = 2.0;
const MIN_AUTO_BEAT_VMAX_MPS = 0.22;

/**
 * Bounds `[i0, i1]` (inclusive) of the single flow hump around the highest speed found in
 * `[peakFrom, peakTo]`. Walking outward from that peak, each side ends at its deepest point once the
 * speed rises again by more than 0.15·peak from a minimum below 0.35·peak: what follows is another
 * flow on the same side of the baseline (an aliased regurgitant jet, a valve-opening remnant).
 * A side without such a valley-then-rise is kept whole.
 */
export function singleHumpBounds(
  velocities: readonly number[],
  peakFrom: number,
  peakTo: number,
): [number, number] {
  const n = velocities.length;
  const speed = (i: number) => Math.abs(velocities[i]!);
  let p = -1;
  for (let i = Math.max(0, peakFrom); i <= Math.min(n - 1, peakTo); i++) {
    if (p < 0 || speed(i) > speed(p)) p = i;
  }
  if (p < 0 || !(speed(p) > 0)) return [0, n - 1];
  const peak = speed(p);
  const edge = (step: 1 | -1, end: number): number => {
    let low = p;
    for (let i = p + step; i >= 0 && i < n; i += step) {
      if (speed(i) < speed(low)) low = i;
      else if (speed(i) - speed(low) > 0.15 * peak && speed(low) < 0.35 * peak) return low;
    }
    return end;
  };
  return [edge(-1, 0), edge(1, n - 1)];
}

/**
 * Automatically locate the most recent complete non-wrapping systolic beat on the acquired
 * spectral strip and trace its velocity envelope using `autoTraceSpectralEnvelope`.
 * Reads only the rendered spectral history — zero cheating from ground truth.
 */
export function autoTraceBestSystolicBeat(
  strip: Float32Array,
  cols: number,
  displayCols: number,
  head: number,
  stripPhase: Float32Array,
  stripBeatIndex: Uint32Array,
  stripSampleTime: Float64Array,
  spectral: SpectralSettings,
  phaseMarks: PhaseMarks,
  modal: boolean | 'pw-outer',
  window: SystolicBeatWindow = 'ejection',
  outflow?: SpectralTraceTarget,
  origins: CwOrigins = [],
): AutoTraceBeatResult {
  if (cols < 16 || strip.length < cols * SPECTRAL_BINS) {
    return {
      ok: false,
      reason: 'incomplete-beat',
      message: 'Aún no hay suficientes datos espectrales para detectar un latido completo.',
    };
  }

  const pixelsPerColumn = (displayCols || cols) / cols;
  const ejStart = Math.max(0.01, phaseMarks.ejectionStart);
  const ejEnd = Math.min(0.85, Math.max(ejStart + 0.12, phaseMarks.ejectionEnd));
  const holo = window === 'holosystolic';
  const reqMinPhase = holo ? 0.04 : ejStart + 0.01;
  const reqMaxPhase = holo
    ? Math.min(0.82, Math.max(ejEnd + 0.04, phaseMarks.mitralOpen - 0.01))
    : ejEnd + 0.03;

  // Partition written columns in chronological order via findSpectralBeatSpans.
  const spans = findSpectralBeatSpans(cols, head, stripPhase, stripBeatIndex, stripSampleTime);
  const completeSpans = spans.filter((sp) => sp.minPhase <= reqMinPhase && sp.maxPhase >= reqMaxPhase);

  if (!completeSpans.length) {
    return {
      ok: false,
      reason: 'incomplete-beat',
      message: 'Espera ~1 s para registrar al menos un latido sistólico completo en la tira.',
    };
  }

  const winStartPhase = holo ? 0.01 : Math.max(0, ejStart - 0.03);
  const winEndPhase = holo
    ? Math.min(0.88, Math.max(ejEnd + 0.08, phaseMarks.mitralOpen - 0.005))
    : Math.min(0.95, ejEnd + 0.06);

  // Extract systolic window bounds for each candidate beat; prioritize beats whose systolic window
  // is contiguous (`sys0 <= sys1`, newest first), falling back to circularly wrapped systolic
  // windows (`sys0 > sys1`, crossing `cols - 1 -> 0`) when no contiguous systole exists.
  const candidates = completeSpans
    .map((cand) => {
      let sys0 = -1;
      let sys1 = -1;
      let sysLen = 0;
      let ej0 = -1;
      let ej1 = -1;
      let ejLen = 0;
      const totalLen = spanLength(cand, cols);
      for (let k = 0; k < totalLen; k++) {
        const c = spanColAt(cand, k, cols);
        const ph = stripPhase[c] ?? 0;
        if (ph >= winStartPhase && ph <= winEndPhase) {
          if (sys0 < 0) sys0 = c;
          sys1 = c;
          sysLen++;
        }
        if (ph >= ejStart && ph <= ejEnd) {
          if (ej0 < 0) ej0 = c;
          ej1 = c;
          ejLen++;
        }
      }
      return { cand, sys0, sys1, sysLen, ej0, ej1, ejLen, sysWrapped: sys0 > sys1 };
    })
    .filter((w) => w.sys0 >= 0 && w.sysLen >= 5)
    .sort((a, b) => Number(a.sysWrapped) - Number(b.sysWrapped) || b.cand.maxTimeS - a.cand.maxTimeS);

  let rejected: AutoTraceBeatFailure | undefined;
  for (const { cand, sys0, sys1, ej0, ej1, ejLen } of candidates) {

    // For LVOT PW ejection, bound the aliasing check strictly to [ejStart, ejEnd] so post-closure
    // diastolic AR jet bleed inside the +0.06 tracing pad does not falsely reject a clean ejection.
    const boundToEjection = outflow === 'lvot' && !holo && ej0 >= 0 && ejLen > 1;
    const aliasC0 = boundToEjection ? ej0 : sys0;
    const aliasC1 = boundToEjection ? ej1 : sys1;
    if (modal && detectSpectralAliasing(strip, cols, aliasC0, aliasC1, spectral)) {
      if (outflow === 'lvot') { rejected ??= lvotAliasFailure; continue; }
      return {
        ok: false,
        reason: 'aliased',
        message:
          'Señal PW aliaseada (supera el límite de Nyquist): desplaza la línea base, activa HPRF o cambia a Doppler continuo (CW).',
      };
    }

    const traced = autoTraceSpectralEnvelope(
      strip,
      cols,
      displayCols,
      spectral,
      (sys0 + 0.5) * pixelsPerColumn,
      (sys1 + 0.5) * pixelsPerColumn,
      modal,
    );
    const vels = traced.velocitiesMps;
    // Trim leading/trailing zero padding so the displayed curve hugs the systolic envelope cleanly
    let firstNonZero = -1;
    let lastNonZero = -1;
    for (let i = 0; i < vels.length; i++) {
      if (Math.abs(vels[i]!) > 1e-4) {
        if (firstNonZero < 0) firstNonZero = i;
        lastNonZero = i;
      }
    }
    if (firstNonZero < 0 || lastNonZero - firstNonZero < 3) continue;
    let i0 = Math.max(0, firstNonZero - 1);
    let i1 = Math.min(vels.length - 1, lastNonZero + 1);
    if ((outflow === 'lvot' || outflow === 'aortic') && !holo) {
      // Keep only the single systolic ejection hump (whose peak lies in the middle 80 % of ejection)
      // so aliased AR wraps (LVOT PW) or post-closure diastolic clutter/inflow (aortic CW) never
      // attach a protruding tail past aortic valve closure.
      const et = ejEnd - ejStart;
      const lo = ejStart + 0.1 * et;
      const hi = ejEnd - 0.1 * et;
      let from = -1;
      let to = -1;
      for (let i = i0; i <= i1; i++) {
        const ph = stripPhase[(sys0 + i) % cols] ?? 0;
        if (ph > lo && ph < hi) {
          if (from < 0) from = i - i0;
          to = i - i0;
        }
      }
      if (from >= 0) {
        const slice = vels.slice(i0, i1 + 1);
        let [h0, h1] = singleHumpBounds(slice, from, to);
        // Also stop at any complete return to baseline (|v| <= 1e-4) occurring outside [ejStart, ejEnd]
        // so detached low-velocity wall clutter past valve closure (e.g. 0.2 m/s next to 4.3 m/s AS)
        // never re-attaches a floating horizontal tail to the VTI curve.
        let peakLocal = from;
        for (let k = from; k <= to && k < slice.length; k++) {
          if (Math.abs(slice[k]!) > Math.abs(slice[peakLocal]!)) peakLocal = k;
        }
        for (let k = peakLocal + 1; k <= h1; k++) {
          const ph = stripPhase[(sys0 + i0 + k) % cols] ?? 0;
          if (ph >= ejEnd - 0.02 && Math.abs(slice[k]!) <= 1e-4) {
            h1 = k;
            break;
          }
        }
        for (let k = peakLocal - 1; k >= h0; k--) {
          const ph = stripPhase[(sys0 + i0 + k) % cols] ?? 0;
          if (ph <= ejStart + 0.02 && Math.abs(slice[k]!) <= 1e-4) {
            h0 = k;
            break;
          }
        }
        i1 = i0 + h1;
        i0 += h0;
      }
    }
    // The padding helps find the valleys, but a rounded AR tail can reach
    // baseline just before ejection. Integrate only the columns checked for
    // aliasing, also when ejection crosses the circular strip boundary.
    if (boundToEjection) {
      const start = (ej0 - sys0 + cols) % cols;
      i0 = Math.max(i0, start);
      i1 = Math.min(i1, start + ejLen - 1);
      if (i1 - i0 < 3) continue;
    }
    const trimmed = vels.slice(i0, i1 + 1);
    const startCol = (sys0 + i0) % cols;
    const summary = summarizeEnvelope(trimmed, traced.secondsPerColumn);
    if (summary.vtiCm >= MIN_AUTO_BEAT_VTI_CM && summary.vmaxMps >= MIN_AUTO_BEAT_VMAX_MPS) {
      if (outflow === 'aortic' || outflow === 'mitral-regurgitation') {
        const check = outflow === 'aortic' ? checkAorticEnvelope : checkMitralRegurgitationEnvelope;
        const error = check(
          strip,
          origins,
          startCol,
          trimmed,
          spectral,
          traced.secondsPerColumn,
        );
        if (error) {
          rejected ??= error;
          continue;
        }
      }
      return {
        ok: true,
        velocitiesMps: trimmed,
        secondsPerColumn: traced.secondsPerColumn,
        x0: (startCol + 0.5) * traced.pixelsPerColumn,
        pixelsPerColumn: traced.pixelsPerColumn,
        beatIndex: cand.beatIndex,
        vtiCm: summary.vtiCm,
        vmaxMps: summary.vmaxMps,
        meanGradientMmHg: summary.meanGradientMmHg,
        peakGradientMmHg: summary.peakGradientMmHg,
      };
    }
  }

  return rejected ?? {
    ok: false,
    reason: 'no-flow',
    message: 'No se detectó un flujo sistólico claro en la tira; verifica la alineación del cursor o gate.',
  };
}
