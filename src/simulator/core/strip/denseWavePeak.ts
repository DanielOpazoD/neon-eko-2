import {
  envelopeThreshold,
  isClickColumn,
  SPECTRAL_BINS,
  spectralDisplayLevel,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';

/** Locate the connected outer rim of the dense wave actually painted, constrained by the
 * acquired spectrum so logarithmic background, reflected spectra and clicks cannot become peaks.
 * The display is read as painted at 0 dB (clamped per bin), so the rim does not move with the gain. */
export function denseWaveRim(
  signal: Float32Array,
  display: Float32Array | null | undefined,
  first: number,
  last: number,
  settings: SpectralSettings,
  sign: number,
  tissue = false,
  neighborSmooth = true,
): number[] {
  const { vMin, vMax } = spectralRange(settings);
  const dv = (vMax - vMin) / SPECTRAL_BINS;
  const step = sign > 0 ? -1 : 1;
  const cols = Math.floor(signal.length / SPECTRAL_BINS);
  const wrapped = first > last && cols > 0;
  const len = wrapped ? cols - first + last + 1 : last - first + 1;
  const velocities: number[] = [];
  for (let i = 0; i < len; i++) {
    const c = wrapped ? (first + i) % cols : first + i;
    const base = c * SPECTRAL_BINS;
    const col = signal.subarray(base, base + SPECTRAL_BINS);
    if (isClickColumn(col, settings)) {
      velocities.push(0);
      continue;
    }
    let mode = -1,
      power = 0;
    const valid = (b: number) =>
      b >= 0 && b < SPECTRAL_BINS && sign * (vMax - (b + 0.5) * dv) > settings.wallFilterMps;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      if (valid(b) && col[b]! > power) {
        power = col[b]!;
        mode = b;
      }
    }
    // A broad display skirt alone cannot extend the tissue landmark beyond its high-power band.
    const floor = Math.max(envelopeThreshold(power, settings), tissue ? Math.SQRT1_2 * power : 0);
    if (mode < 0 || power <= floor) {
      velocities.push(0);
      continue;
    }
    const intensities = display ?? signal;
    const at = (i: number) => spectralDisplayLevel(intensities[i]!, 0);
    const intensity = (b: number) =>
      (at(base + Math.max(0, b - 1)) + 2 * at(base + b) + at(base + Math.min(SPECTRAL_BINS - 1, b + 1))) / 4;
    let crest = intensity(mode);
    let crestBin = mode;
    // Find the brightest part of this same spectral band, including its baseline side.
    for (const dir of [step, -step]) {
      for (let b = mode + dir; valid(b) && col[b]! >= floor; b += dir) {
        const level = intensity(b);
        if (level > crest) {
          crest = level;
          crestBin = b;
        }
      }
    }
    const threshold = display
      ? Math.max(0.28, (tissue ? 0.82 : 0.65) * crest)
      : Math.max(floor, 0.58 * power);
    // In TDI, a stochastic Rayleigh speckle dip right at `mode` (`intensity(mode) < threshold`)
    // would abort an outward sweep at bin 0 and zero out the column; start from `crestBin` within
    // `col[b] >= floor` and allow crossing a 1-bin dip inside `floor`. Pure noise (`crest < 0.28`)
    // still fails `dense >= threshold` everywhere and returns 0.
    const startBin = tissue && display && intensity(mode) < threshold ? crestBin : mode;
    let outer = -1;
    let gap = 0;
    const hasNeighbors = !tissue && neighborSmooth && display && i > 0 && i < len - 1;
    const prevBase = hasNeighbors ? (wrapped ? (first + i - 1) % cols : c - 1) * SPECTRAL_BINS : 0;
    const nextBase = hasNeighbors ? (wrapped ? (first + i + 1) % cols : c + 1) * SPECTRAL_BINS : 0;
    for (let b = startBin; valid(b); b += step) {
      let dense = intensity(b);
      if (hasNeighbors) {
        // Short holes in a textured PW band can disappear in adjacent pulses. Its
        // outer bin must still carry measured power in the actual marked column.
        dense = (2 * dense + at(prevBase + b) + at(nextBase + b)) / 4;
      }
      const supportedPower = hasNeighbors
        ? (signal[prevBase + b]! + 2 * col[b]! + signal[nextBase + b]!) / 4
        : col[b]!;
      if (col[b]! >= (tissue ? floor : 0.8 * floor) && supportedPower >= floor && dense >= threshold) {
        outer = b;
        gap = 0;
      } else {
        const maxGap = tissue ? (col[b]! >= floor ? 1 : 0) : Math.min(6, Math.ceil(0.04 / dv));
        if (++gap > maxGap) break;
      }
    }
    velocities.push(outer < 0 ? 0 : vMax - (outer + 0.5) * dv);
  }
  return velocities;
}

/**
 * Velocity of the dense tissue band at column `c`, not of its rim: the brightest acquired bin past the wall filter on
 * the `sign` side, averaged over the column and its two neighbours (a click column or one without power is left out).
 * The tissue rim of `denseWaveRim` sits where the 42 dB display falls to 0.82 of its crest, about 7 dB down the band's
 * skirt and 0.3–0.8 cm/s outside the tissue velocity: the automatic e′ read +11 to +15 % on the 4–6 cm/s of the HFrEF
 * and pulmonary hypertension septum.
 */
export function denseBandVelocity(
  signal: Float32Array,
  c: number,
  settings: SpectralSettings,
  sign: number,
  radius = 1,
  wrapCols = 0,
): number {
  const { vMin, vMax } = spectralRange(settings);
  const dv = (vMax - vMin) / SPECTRAL_BINS;
  let sum = 0,
    count = 0;
  for (let d = -radius; d <= radius; d++) {
    const k = wrapCols > 0 ? (((c + d) % wrapCols) + wrapCols) % wrapCols : c + d;
    const base = k * SPECTRAL_BINS;
    if (k < 0 || base + SPECTRAL_BINS > signal.length) continue;
    const col = signal.subarray(base, base + SPECTRAL_BINS);
    if (isClickColumn(col, settings)) continue;
    let mode = -1,
      power = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++)
      if (sign * (vMax - (b + 0.5) * dv) > settings.wallFilterMps && col[b]! > power) {
        power = col[b]!;
        mode = b;
      }
    if (mode < 0) continue;
    sum += vMax - (mode + 0.5) * dv;
    count++;
  }
  return count ? sum / count : 0;
}

/** Return a measured column, never a value borrowed from a neighbour. An isolated spike
 * has no support on the two shoulders. A broad flat crest is marked near its centre. */
export function supportedWavePeak(
  values: readonly number[],
  start: number,
  end: number,
  binWidth: number,
  maxDropFrac = 0.18,
) {
  let best = -1,
    bestValue = 0,
    bestSupport = 0;
  for (let i = Math.max(1, start); i <= Math.min(end, values.length - 2); i++) {
    const v = Math.abs(values[i]!);
    const left = Math.abs(values[i - 1]!),
      right = Math.abs(values[i + 1]!);
    const support = Math.min(left, right);
    if (support <= 0 || v - support > Math.max(3 * binWidth, maxDropFrac * v)) continue;
    if (v > bestValue || (v === bestValue && left + right > bestSupport)) {
      best = i;
      bestValue = v;
      bestSupport = left + right;
    }
  }
  return best;
}
