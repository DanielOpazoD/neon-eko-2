import { hash3 } from '@/core/random';
import { SPEED_OF_SOUND_MPS } from '@/core/units';
import { APERTURE_MM } from '@/simulator/probe/transducer';
import {
  activeSamplesFor, blackmanWindowFor, complexFft, continuousWavePacketTiming, displayPacketSamplesFor, hannWindowFor, pulsedPacketTiming,
} from './pulsedIq';
import { SPECTRAL_BINS, type SpectralSettings } from './spectrum';

const N = SPECTRAL_BINS;
const HOP = N / 2;
const fade = Float64Array.from({ length: N }, (_, i) => Math.sin(Math.PI * i / N));
const cosine = Float64Array.from({ length: N }, (_, i) => Math.cos(2 * Math.PI * i / N));

function cwPhaseSpan(frequencyMHz: number, thetaRad: number): number {
  // CW receives on one half of the array.
  return Math.PI * APERTURE_MM * frequencyMHz * 1000 * Math.sin(thetaRad) / SPEED_OF_SOUND_MPS;
}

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
  readonly cwExchange = new Float32Array(N);
  private readonly cwDensity = new Float32Array(N);
  private readonly pwOverlap = new Float32Array(N);
  private lastPwS = -Infinity;
  // Distinct blood or tissue velocities come from different parts of the gate.
  // Retain their baseband I/Q as well as the common short-window return.
  private readonly layers = new Map<number, { i: Float64Array; q: Float64Array; end: number }>();
  private end = -Infinity;
  private key = '';

  reset(): void {
    this.end = -Infinity;
    this.lastPwS = -Infinity;
    this.layers.clear();
  }

  /** The short PW window hears several adjacent FFT bins. In a sheared
   * pulmonary gate the slow, rapidly changing peripheral blood contributes
   * less coherent power. Repartition the power in the receiver, retaining
   * the long-window estimate for the trace, audio and alias detection. */
  acquirePw(mean: Float32Array, s: SpectralSettings, frequencyMHz: number, timeS: number,
    seed: number, peak: number) {
    const elapsed = timeS - this.lastPwS;
    const shear = peak > 0.1 && Number.isFinite(peak) && Number.isFinite(timeS);
    this.lastPwS = shear ? timeS : -Infinity;
    if (!shear) {
      const measured = this.measure(mean, 'pw', s, frequencyMHz, timeS, seed, 2);
      // Short sample volumes contain fewer scatterers. Compound the
      // neighbouring velocity cells for display like the shear path below.
      if (s.gateLengthCm < 0.3) this.compoundPw(measured);
      return { measured };
    }
    const overlap = elapsed > 0 && elapsed < 0.012 ? Math.exp(-elapsed / 0.005) : 0;
    const dv = 2 * s.scaleMps / N;
    let total = 0, received = 0;
    for (let b = 0; b < N; b++) {
      const v = s.baselineShiftMps + s.scaleMps - (b + 0.5) * dv;
      const ratio = Math.min(1, Math.abs(v) / peak);
      const energy = mean[b]! > 0 && Number.isFinite(mean[b]) ? mean[b]! : 0;
      const power = energy * (0.06 + 0.94 * ratio ** 3);
      total += energy;
      received += power;
      this.re[b] = power;
    }
    const norm = received > 0 ? total / received : 0;
    for (let b = 0; b < N; b++) {
      const density = (6 * this.re[b]! + 4 * (this.re[(b - 1) & (N - 1)]! +
        this.re[(b + 1) & (N - 1)]!) + this.re[(b - 2) & (N - 1)]! + this.re[(b + 2) & (N - 1)]!) / 16;
      this.pwOverlap[b] = overlap * this.pwOverlap[b]! + (1 - overlap) * norm * density;
    }
    const measured = this.measure(this.pwOverlap, 'pw', s, frequencyMHz, timeS, seed, 2);
    this.compoundPw(measured);
    return { density: this.pwOverlap, measured };
  }

  private compoundPw(measured: Float32Array) {
    // Compound neighbouring velocity cells after detection. A local
    // cancellation in both short looks should not punch a hole through
    // the whole resolution element. Preserve power across the PW wrap.
    this.re.set(measured);
    for (let b = 0; b < N; b++) measured[b] = 0.76 * this.re[b]! +
      0.12 * (this.re[(b - 1) & (N - 1)]! + this.re[(b + 1) & (N - 1)]!);
  }

  /** Fresh and phase-cached rays both measure the current pair of overlapping looks. */
  acquireCw(mean: Float32Array, s: SpectralSettings, frequencyMHz: number, timeS: number,
    seed: number, thetaRad: number, exchange: Float32Array) {
    const density = this.cwDensity;
    if (!Number.isFinite(timeS)) {
      return {
        mode: 'cw' as const, looks: 2 as const, density: density.fill(0), measured: this.measured.fill(0),
      };
    }
    // Large eddies exchange power with the coherent core over several
    // packets. Advance in acquisition time even when the ray repeats
    // a cached cardiac phase. Neither the mean nor the trace is mutated.
    const t = timeS / 0.035, j = Math.floor(t), u = t - j;
    const w = u * u * (3 - 2 * u);
    const eddy = 2 * ((1 - w) * hash3(j, 0, 75, seed) + w * hash3(j + 1, 0, 75, seed)) - 1;
    for (let b = 0; b < N; b++) density[b] = mean[b]! + eddy * exchange[b]!;
    return {
      mode: 'cw' as const, looks: 2 as const, density,
      measured: this.measure(density, 'cw', s, frequencyMHz, timeS, seed, 2, thetaRad),
    };
  }

  /** Borrowed linear power. The caller keeps the expected column for traces and audio. */
  measure(
    expected: Float32Array,
    mode: 'pw' | 'cw' | 'tdi',
    s: SpectralSettings,
    frequencyMHz: number,
    timeS: number,
    seed: number,
    looks: 1 | 2 = 1,
    thetaRad = 0,
  ): Float32Array {
    // PW and TDI settings already contain the depth-limited Nyquist span. CW is a
    // band-selected complex receiver, not subject to the pulse travel time.
    const fs = mode !== 'cw' ? pulsedPacketTiming(s.scaleMps, frequencyMHz).prfHz
      : continuousWavePacketTiming(s.scaleMps, frequencyMHz, N).fsHz;
    const welch = looks === 2;
    const length = welch ? displayPacketSamplesFor(fs, mode) : activeSamplesFor(fs, mode);
    const hop = welch ? length / 2 : 0;
    const { win, power } = mode === 'tdi' ? blackmanWindowFor(length) : hannWindowFor(length);
    const key = [mode, seed, fs, length, hop, s.baselineShiftMps, s.invert, s.wallFilterMps, thetaRad].join('|');
    const { re, im, i, q, measured } = this;
    if (!Number.isFinite(timeS)) {
      measured.fill(0);
      return measured;
    }
    const end = Math.round(timeS * fs) + Math.floor((length + hop) / 2);
    const first = end - length - hop;
    const start = key !== this.key || !(this.end <= end) ? first : Math.max(first, this.end);
    if (key !== this.key || end < this.end) this.layers.clear();
    this.key = key;
    this.end = end;
    const locallyStationary = welch || mode === 'tdi';
    if (locallyStationary) {
      // Window unit-power complex innovations, then colour by the instantaneous
      // ensemble PSD. Colouring *before* a second, short convolution would
      // broaden rigid translation twice and drag the ridge through reversals.
      // The same scatterer has a different phase across a steered receiving
      // aperture. Preserve coherence for nearby angles without re-seeding a
      // whole view or replaying identical speckle on two distinct pencils.
      const steering = mode === 'cw' ? cwPhaseSpan(frequencyMHz, thetaRad) : 0;
      for (let n = start; n < end; n++) {
        const k = n & (N - 1);
        const r = Math.sqrt(-Math.log(Math.max(1e-12, hash3(n, 0, 71, seed))));
        const phase = 2 * Math.PI * hash3(n, 0, 72, seed) +
          (steering ? steering * (hash3(n, 0, 73, seed) - 0.5) : 0);
        i[k] = r * Math.cos(phase);
        q[k] = r * Math.sin(phase);
      }
    } else if (start < end) {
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
    // Welch average in linear power. Both periodograms read the same ADC
    // samples in their overlap, including when the sweep advances one column.
    const count = welch ? 2 : 1;
    for (let look = 0; look < count; look++) {
      for (let j = 0; j < length; j++) {
        const k = (first + look * hop + j) & (N - 1);
        re[j] = win[j]! * i[k]!;
        im[j] = win[j]! * q[k]!;
      }
      re.fill(0, length);
      im.fill(0, length);
      complexFft(re, im);
      // The CW receiver already samples most of an FFT per look. Only
      // short pulsed gates need additional velocity resolution channels.
      if (welch && mode !== 'cw') this.addVelocityLayers(first + look * hop, win, expected, seed, mode === 'pw');
      for (let b = 0; b < N; b++) {
        const k = (-b) & (N - 1);
        const local = locallyStationary ? expected[b]! : 1;
        const p = local > 0 && Number.isFinite(local) ? local * (re[k]! ** 2 + im[k]! ** 2) : 0;
        measured[b] = (look ? measured[b]! : 0) + p / (power * count);
      }
    }
    return measured;
  }

  // One independently demodulated channel per resolved velocity cell (two
  // display bins per resolution element). Evaluate its zero-frequency
  // DFT directly. The intermediate bin hears equal power from both
  // neighbours. Mixing the complex returns *before* taking power keeps
  // the same two Welch looks and unit mean across the whole ridge.
  private addVelocityLayers(start: number, win: Float64Array, expected: Float32Array, seed: number, blood: boolean) {
    const { re, im } = this;
    const end = start + win.length;
    // In a low-PRF blood gate the short Hann window correlates many
    // displayed bins. Give resolved velocities independent phase, with
    // unit total power across the common and local complex channels.
    const common = blood ? Math.min(0.6, win.length / N) : 0.6;
    const local = Math.sqrt(1 - common * common);
    for (let b = 0; b < N; b++) {
      if (expected[b]! > 0) {
        const k = (-b) & (N - 1);
        re[k] = re[k]! * common;
        im[k] = im[k]! * common;
      }
    }
    for (let b = 0; b < N; b += 2) {
      if (!(expected[b]! > 0 || expected[(b - 1) & (N - 1)]! > 0 || expected[b + 1]! > 0)) continue;
      let row = this.layers.get(b);
      if (!row) {
        row = { i: new Float64Array(N), q: new Float64Array(N), end: start };
        this.layers.set(b, row);
      }
      for (let n = Math.max(start, row.end); n < end; n++) {
        const r = Math.sqrt(-Math.log(Math.max(1e-12, hash3(n, b, 77, seed))));
        const phase = 2 * Math.PI * hash3(n, b, 78, seed);
        row.i[n & (N - 1)] = r * Math.cos(phase);
        row.q[n & (N - 1)] = r * Math.sin(phase);
      }
      row.end = Math.max(row.end, end);
      let x = 0, y = 0;
      for (let j = 0; j < win.length; j++) {
        const k = (start + j) & (N - 1);
        x += row.i[k]! * win[j]!;
        y += row.q[k]! * win[j]!;
      }
      for (let offset = -1; offset <= 1; offset++) {
        const k = (-b - offset) & (N - 1);
        const weight = offset ? local * Math.SQRT1_2 : local;
        // Restore the phase of the FFT frame, whose time origin advances
        // at every hop. Otherwise every other pulse can interfere destructively.
        const angle = (k * start) & (N - 1);
        const cos = cosine[angle]!, sin = cosine[(angle - N / 4) & (N - 1)]!;
        re[k] = re[k]! + weight * (x * cos - y * sin);
        im[k] = im[k]! + weight * (x * sin + y * cos);
      }
    }
  }
}
