import {
  AUDIO_BANDS,
  computeDopplerAudioFrame,
  dopplerAudioInput,
  type DopplerAudioOptions,
  type DopplerAudioSource,
} from './dopplerAudioModel';

interface FilterBandNode {
  filter: BiquadFilterNode;
  gain: GainNode;
}

/** Gain of the click channel at a click level of 1. */
const CLICK_GAIN = 0.28;
/** Natural bedside stereo crossfeed: equal-power normalized (0.98² + 0.20² ≈ 1.00) eliminating hard-panned ear fatigue. */
export const DOPPLER_STEREO_PRIMARY = 0.98;
export const DOPPLER_STEREO_CROSSFEED = 0.2;
/** Dual-band cardiac valve click acoustic centers: low annular thump + crisp fibrous leaflet closure snap. */
export const VALVE_CLICK_THUMP_HZ = 165;
export const VALVE_CLICK_SNAP_HZ = 920;
/** How long a struck click holds its level (s): about as long as a leaflet's echo lasts (CLICK_SIGMA_S). */
const CLICK_HOLD_S = 0.002;
/** Time constant (s) a struck click then falls with: a tick of a few milliseconds. */
const CLICK_DECAY_S = 0.004;
/** Time constant (s) the click channel follows the newest column with between strikes. */
const CLICK_FOLLOW_S = 0.008;

/** The automation of an AudioParam the click channel uses (an `AudioParam`; a recorder in the tests). */
export interface ClickParam {
  cancelScheduledValues(cancelTime: number): unknown;
  setValueAtTime(value: number, startTime: number): unknown;
  setTargetAtTime(target: number, startTime: number, timeConstant: number): unknown;
}

/**
 * The click channel's gain for one frame. A valve click struck since the previous frame (`strike`, from
 * `stripClickStrike`) is heard once, at its level, falling within a few milliseconds. Without one the channel follows
 * the newest column's click level (`held`) as it did: that column then belongs to no new run, so `held` is 0 unless a
 * broadband run began in an earlier frame and goes on (a jet filling the scale), which keeps its sound.
 * Returns the time of the last strike, to pass back as `struckAt`: two frames delivered back to back (the main thread
 * busy) share one `now`, and the second, following, would otherwise cancel the first's strike before it sounded.
 */
export function scheduleClick(
  param: ClickParam,
  now: number,
  strike: number,
  held: number,
  struckAt = -Infinity,
): number {
  if (strike > 0) {
    param.cancelScheduledValues(now);
    param.setValueAtTime(strike * CLICK_GAIN, now);
    param.setTargetAtTime(0, now + CLICK_HOLD_S, CLICK_DECAY_S);
    return now;
  }
  const from = Math.max(now, struckAt + CLICK_HOLD_S);
  param.cancelScheduledValues(from);
  param.setTargetAtTime(held * CLICK_GAIN, from, CLICK_FOLLOW_S);
  return struckAt;
}

/**
 * Quadrature stochastic blood-scatterer Doppler audio synthesizer.
 * Replaces harsh deterministic oscillators with two uncorrelated Gaussian white-noise streams
 * passed through stereo bandpass filterbanks (Left = toward transducer, Right = away), plus a
 * broadband valve-click transient channel and a soft-limiting dynamics compressor.
 * Driven directly from the active spectral column and depth-limited PRF/Nyquist ceiling.
 */
export class DopplerAudio {
  private ctx: AudioContext | null = null;
  private noiseSource: AudioBufferSourceNode | null = null;
  private towardBands: FilterBandNode[] = [];
  private awayBands: FilterBandNode[] = [];
  private clickThumpFilter: BiquadFilterNode | null = null;
  private clickSnapFilter: BiquadFilterNode | null = null;
  private clickGain: GainNode | null = null;
  private master: GainNode | null = null;
  private enabled = false;
  private targetVolume = 0.5;
  /** When the click channel was last struck, on this context's clock (`scheduleClick`). */
  private clickStruckAt = -Infinity;

  start(): void {
    if (this.ctx) return;
    try {
      this.ctx = new AudioContext();
    } catch {
      return;
    }
    const ctx = this.ctx;
    if (ctx.state === 'suspended') void ctx.resume().catch(() => {});

    // 2-second stereo uncorrelated Gaussian white noise loop (blood scatterer stochastic basis).
    const length = Math.max(4096, Math.round(ctx.sampleRate * 2));
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      // Deterministic LCG + Box-Muller for clean zero-mean unit-variance Gaussian noise.
      let state = (0x9e3779b9 ^ ((ch + 1) * 0x85ebca6b)) >>> 0;
      const nextU = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return (state + 1) / 4294967297;
      };
      for (let i = 0; i < length; i += 2) {
        const u1 = Math.max(1e-7, nextU());
        const u2 = nextU();
        const r = Math.sqrt(-2 * Math.log(u1)) * 0.35;
        const a = 2 * Math.PI * u2;
        data[i] = r * Math.cos(a);
        if (i + 1 < length) data[i + 1] = r * Math.sin(a);
      }
    }

    const noise = ctx.createBufferSource();
    noise.buffer = buffer;
    noise.loop = true;

    const splitter = ctx.createChannelSplitter(2);
    const merger = ctx.createChannelMerger(2);
    noise.connect(splitter);

    // Natural clinical speaker/headphone stereo crossfeed (Left = toward, Right = away, ~20% opposite bleed).
    const towardBus = ctx.createGain();
    towardBus.gain.value = 1;
    const awayBus = ctx.createGain();
    awayBus.gain.value = 1;
    const routeBus = (bus: GainNode, primaryCh: 0 | 1, crossCh: 0 | 1) => {
      const gMain = ctx.createGain();
      gMain.gain.value = DOPPLER_STEREO_PRIMARY;
      const gCross = ctx.createGain();
      gCross.gain.value = DOPPLER_STEREO_CROSSFEED;
      bus.connect(gMain);
      bus.connect(gCross);
      gMain.connect(merger, 0, primaryCh);
      gCross.connect(merger, 0, crossCh);
    };
    routeBus(towardBus, 0, 1);
    routeBus(awayBus, 1, 0);

    const buildChannel = (channelIdx: number, bus: GainNode): FilterBandNode[] => {
      const list: FilterBandNode[] = [];
      for (let i = 0; i < AUDIO_BANDS; i++) {
        const filter = ctx.createBiquadFilter();
        filter.type = 'bandpass';
        filter.frequency.value = 300;
        filter.Q.value = 6;
        const gain = ctx.createGain();
        gain.gain.value = 0;
        splitter.connect(filter, channelIdx);
        filter.connect(gain);
        gain.connect(bus);
        list.push({ filter, gain });
      }
      return list;
    };

    this.towardBands = buildChannel(0, towardBus);
    this.awayBands = buildChannel(1, awayBus);

    // Dual-band cardiac valve click channel: warm 165 Hz annular thump + crisp 920 Hz leaflet closure snap.
    this.clickThumpFilter = ctx.createBiquadFilter();
    this.clickThumpFilter.type = 'bandpass';
    this.clickThumpFilter.frequency.value = VALVE_CLICK_THUMP_HZ;
    this.clickThumpFilter.Q.value = 1.6;
    const clickThumpMix = ctx.createGain();
    clickThumpMix.gain.value = 0.72;

    this.clickSnapFilter = ctx.createBiquadFilter();
    this.clickSnapFilter.type = 'bandpass';
    this.clickSnapFilter.frequency.value = VALVE_CLICK_SNAP_HZ;
    this.clickSnapFilter.Q.value = 2.2;
    const clickSnapMix = ctx.createGain();
    clickSnapMix.gain.value = 0.55;

    this.clickGain = ctx.createGain();
    this.clickGain.gain.value = 0;
    splitter.connect(this.clickThumpFilter, 0);
    this.clickThumpFilter.connect(clickThumpMix);
    clickThumpMix.connect(this.clickGain);
    splitter.connect(this.clickSnapFilter, 1);
    this.clickSnapFilter.connect(clickSnapMix);
    clickSnapMix.connect(this.clickGain);
    this.clickGain.connect(merger, 0, 0);
    this.clickGain.connect(merger, 0, 1);

    // Subtle clinical speaker high-pass + soft compressor so stenotic jets never clip.
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 65;

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -16;
    compressor.knee.value = 14;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.004;
    compressor.release.value = 0.08;

    this.master = ctx.createGain();
    this.master.gain.value = this.targetVolume * 0.55;

    merger.connect(hp);
    hp.connect(compressor);
    compressor.connect(this.master);
    this.master.connect(ctx.destination);

    noise.start();
    this.noiseSource = noise;
    this.enabled = true;
  }

  setVolume(v: number): void {
    this.targetVolume = Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.5));
    if (this.master && this.ctx) {
      const now = this.ctx.currentTime;
      this.master.gain.cancelScheduledValues(now);
      this.master.gain.setTargetAtTime(this.targetVolume * 0.55, now, 0.015);
    }
  }

  /**
   * Update from a frame of the simulator as the app receives it (`dopplerAudioInput`): the newest column of a live strip
   * heard at the Doppler power of its acquisition (decision 361) and the valve click struck since the previous frame,
   * silence on a frozen strip.
   */
  updateFromFrame(out: DopplerAudioSource): void {
    const input = dopplerAudioInput(out);
    this.update(input.column, input.vMin, input.vMax, input.f0Hz, input.opts, input.clickStrike);
  }

  /**
   * Update filterbank from the active spectral column (index 0 = vMax) and acquisition timing. `opts.signalPower` and
   * `opts.gainDb` say how the column was acquired: below full power its flow is heard at the amplitude its echoes have,
   * against a receiver hiss that stays (`computeDopplerAudioFrame`). `clickStrike`: the valve click to strike once
   * (`scheduleClick`); null when no column came since the previous update, which leaves the click channel as it was.
   */
  update(
    column: Float32Array | null,
    vMin: number,
    vMax: number,
    f0Hz: number,
    opts?: DopplerAudioOptions,
    clickStrike: number | null = 0,
  ): void {
    if (!this.ctx || !this.enabled) return;
    if (this.ctx.state === 'suspended') void this.ctx.resume().catch(() => {});
    const now = this.ctx.currentTime;
    const nyquistSafeHz = Math.max(200, this.ctx.sampleRate * 0.45);
    const frame = computeDopplerAudioFrame(column, vMin, vMax, f0Hz, opts);

    for (let i = 0; i < AUDIO_BANDS; i++) {
      const tb = this.towardBands[i];
      const td = frame.toward[i];
      if (tb && td) {
        tb.filter.frequency.setTargetAtTime(Math.min(nyquistSafeHz, td.freqHz), now, 0.015);
        tb.filter.Q.setTargetAtTime(td.q, now, 0.025);
        tb.gain.gain.setTargetAtTime(td.gain, now, 0.018);
      }
      const ab = this.awayBands[i];
      const ad = frame.away[i];
      if (ab && ad) {
        ab.filter.frequency.setTargetAtTime(Math.min(nyquistSafeHz, ad.freqHz), now, 0.015);
        ab.filter.Q.setTargetAtTime(ad.q, now, 0.025);
        ab.gain.gain.setTargetAtTime(ad.gain, now, 0.018);
      }
    }

    if (this.clickGain && clickStrike !== null) {
      // When physical valve-click weights drive strike detection, never sustain the trailing
      // column across a 30 Hz frame boundary: let the 4 ms one-shot click decay cleanly.
      const held = opts?.clickWeight !== undefined ? 0 : frame.clickLevel;
      this.clickStruckAt = scheduleClick(
        this.clickGain.gain,
        now,
        clickStrike,
        held,
        this.clickStruckAt,
      );
    }
  }

  stop(): void {
    this.enabled = false;
    try {
      this.noiseSource?.stop();
    } catch {
      // already stopped
    }
    this.noiseSource = null;
    this.towardBands = [];
    this.awayBands = [];
    this.clickThumpFilter = null;
    this.clickSnapFilter = null;
    this.clickGain = null;
    this.clickStruckAt = -Infinity;
    this.master = null;
    void this.ctx?.close();
    this.ctx = null;
  }
}
