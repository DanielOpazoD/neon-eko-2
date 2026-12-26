import { hash3 } from '@/core/random';
import { activeSamplesFor, complexFft, continuousWavePacketTiming, hannWindowFor, pulsedPacketTiming } from './pulsedIq';
import { SPECTRAL_BINS, type SpectralSettings } from './spectrum';

const N = SPECTRAL_BINS;
const HOP = N / 2;
const fade = Float64Array.from({ length: N }, (_, i) => Math.sin(Math.PI * i / N));

/**
 * A bank of independent complex Gaussian scatterers on the Doppler frequency
 * grid. In the downconverted frame the highest displayed bin is DC and
 * successive bins have phase -2π b n/N. Using the forward FFT to sum those
 * oscillators evaluates the phase integral at absolute ADC sample n. Flow
 * transfers power between velocity classes, without restarting their phases.
 *
 * Cohorts enter every N/2 samples and crossfade over N/2 (sin² + cos² = 1).
 * This refreshes the scatterers before the DFT repeats. A flat input has
 * E[z(n) z*(n+m)] = δ(m), so the intensity covariance after windowing is
 * exactly |Σ w[n] w[n-m] exp(-2πiqn/N) / Σ w²|². A narrow line retains
 * longer coherence. Only newly acquired samples are synthesized.
 */
export class SpectralPacketStream {
  private readonly i = new Float64Array(N);
  private readonly q = new Float64Array(N);
  private readonly re = new Float64Array(N);
  private readonly im = new Float64Array(N);
  private readonly measured = new Float32Array(N);
  private end = -Infinity;
  private key = '';

  reset(): void {
    this.end = -Infinity;
  }

  /** Borrowed linear power. The caller keeps the expected column for traces and audio. */
  measure(
    expected: Float32Array,
    mode: 'pw' | 'cw',
    s: SpectralSettings,
    frequencyMHz: number,
    timeS: number,
    seed: number,
  ): Float32Array {
    // PW settings already contain the depth-limited Nyquist span. CW is a
    // band-selected complex receiver, not subject to the pulse travel time.
    const fs = mode === 'pw' ? pulsedPacketTiming(s.scaleMps, frequencyMHz).prfHz
      : continuousWavePacketTiming(s.scaleMps, frequencyMHz, N).fsHz;
    const length = activeSamplesFor(fs, mode);
    const { win, power } = hannWindowFor(length);
    const key = [mode, seed, fs, s.baselineShiftMps, s.invert, s.wallFilterMps].join('|');
    const { re, im, i, q, measured } = this;
    if (!Number.isFinite(timeS)) {
      measured.fill(0);
      return measured;
    }
    const end = Math.round(timeS * fs) + Math.floor(length / 2);
    const first = end - length;
    const start = key !== this.key || !(this.end <= end) ? first : Math.max(first, this.end);
    this.key = key;
    this.end = end;
    if (start < end) {
      for (let n = start; n < end; n++) i[n & (N - 1)] = q[n & (N - 1)] = 0;
      for (let block = Math.floor(start / HOP) - 1; block * HOP < end; block++) {
        for (let b = 0; b < N; b++) {
          const p = expected[b]!;
          if (!(p > 0 && Number.isFinite(p))) {
            re[b] = im[b] = 0;
            continue;
          }
          const r = Math.sqrt((-p / N) * Math.log(Math.max(1e-12, hash3(block, b, 71, seed))));
          const phase = 2 * Math.PI * hash3(block, b, 72, seed);
          re[b] = r * Math.cos(phase);
          im[b] = r * Math.sin(phase);
        }
        complexFft(re, im);
        const origin = block * HOP;
        for (let n = Math.max(origin, start); n < Math.min(end, origin + N); n++) {
          const k = n & (N - 1);
          const a = fade[n - origin]!;
          i[k] = i[k]! + a * re[k]!;
          q[k] = q[k]! + a * im[k]!;
        }
      }
    }
    for (let j = 0; j < length; j++) {
      const k = (first + j) & (N - 1);
      re[j] = win[j]! * i[k]!;
      im[j] = win[j]! * q[k]!;
    }
    re.fill(0, length);
    im.fill(0, length);
    complexFft(re, im);
    for (let b = 0; b < N; b++) {
      const k = (-b) & (N - 1);
      measured[b] = (re[k]! ** 2 + im[k]! ** 2) / power;
    }
    return measured;
  }
}
