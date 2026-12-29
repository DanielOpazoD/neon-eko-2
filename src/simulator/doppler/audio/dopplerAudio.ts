import { SPEED_OF_SOUND_MPS } from '@/core/units';
import type { SpectrumAudioBatch } from '@/simulator/core/protocol';
import { SPECTRAL_BINS } from '../spectral/spectrum';
import {
  AUDIO_BANDS,
  computeDopplerAudioFrame,
  dopplerAudioInput,
  weightToClickLevel,
  type DopplerAudioOptions,
  type DopplerAudioSource,
} from './dopplerAudioModel';
import {
  adoptSharedAudioContext,
  registerActiveAudioContext,
  unlockSharedAudioContext,
  unregisterActiveAudioContext,
} from './audioGestureUnlock';
import {
  createDopplerWorkletSource,
  DOPPLER_WORKLET_PROCESSOR_NAME,
  type WorkletBatchPayload,
  type WorkletClickEvent,
} from './dopplerWorklet';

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
/** Smooth click-free fade duration (s) for suspend, resume, and stop transitions. */
const FADE_RAMP_S = 0.02;

/** The automation of an AudioParam the click channel uses (an `AudioParam`; a recorder in the tests). */
export interface ClickParam {
  cancelScheduledValues(cancelTime: number): unknown;
  setValueAtTime(value: number, startTime: number): unknown;
  setTargetAtTime(target: number, startTime: number, timeConstant: number): unknown;
}

/**
 * Perceptual volume taper (`v^1.8` scaled to 0.65 headroom) matching human loudness perception across
 * the 0..1 console volume slider so low volumes stay finely controllable without abrupt jumps.
 */
export function perceptualVolumeGain(volume: number): number {
  const v = Math.max(0, Math.min(1, Number.isFinite(volume) ? volume : 0.5));
  return v <= 0 ? 0 : 0.65 * Math.pow(v, 1.8);
}

/**
 * Bounded gentle compressed receiver gain trim (±4.5 dB around 0 dB spectral gain) so adjusting
 * console spectral gain audibly lifts quiet murmurs without clipping loud jets or silencing audio.
 */
export function receiverGainTrim(gainDb: number): number {
  const db = Number.isFinite(gainDb) ? gainDb : 0;
  const compressedDb = 4.5 * Math.tanh(db / 12);
  return Math.pow(10, compressedDb / 20);
}

type AudioContextCtor = typeof AudioContext;

function getAudioContextCtor(): AudioContextCtor | null {
  const g = globalThis as unknown as {
    AudioContext?: AudioContextCtor;
    webkitAudioContext?: AudioContextCtor;
  };
  return g.AudioContext ?? g.webkitAudioContext ?? null;
}

/**
 * Synchronously pre-creates or resumes the active/shared `AudioContext` inside a user gesture handler
 * so Safari/iOS autoplay policies never silently block lazy-loaded `DopplerAudio.start()` or toggles.
 */
export function unlockDopplerAudioGesture(): AudioContext | null {
  return unlockSharedAudioContext();
}

/** Safely ramp an AudioParam (works with both real WebAudio AudioParams and lightweight test mocks). */
function rampAudioParam(param: AudioParam, target: number, now: number, rampS: number): void {
  param.cancelScheduledValues(now);
  const linear = (param as Partial<AudioParam>).linearRampToValueAtTime;
  if (typeof linear === 'function') {
    param.setValueAtTime(param.value, now);
    linear.call(param, target, now + rampS);
  } else {
    param.setTargetAtTime(target, now, Math.max(0.004, rampS / 3));
  }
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
 * Clinical stereo Doppler audio synthesizer.
 * Primary engine: off-main-thread 256-bin Stereo Overlap-Add Complex IFFT `AudioWorklet` (N = 1024,
 * hop = 256 = 5.33 ms at 48 kHz, sqrt(Hann) COLA window, Parseval-exact ENBW, TDI vs PW/CW voicing,
 * 5th-order flow wall filter bypassed by deterministic sample-accurate directional valve clicks,
 * `invert` stereo preservation, and zero-pop ramps).
 * Fallback engine: ENBW-compensated 24-band stereo Biquad filterbank with parallel dual-band valve
 * clicks (165 Hz thump + 920 Hz snap) and dynamic flow-bus high-pass filter when `AudioWorklet` is
 * unavailable or blocked.
 */
export class DopplerAudio {
  private ctx: AudioContext | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private receiverTrim: GainNode | null = null;
  private master: GainNode | null = null;

  // AudioWorklet primary path
  private workletNode: AudioWorkletNode | null = null;
  private workletReady = false;
  private workletInitFailed = false;

  // Biquad fallback path
  private noiseSource: AudioBufferSourceNode | null = null;
  private towardBands: FilterBandNode[] = [];
  private awayBands: FilterBandNode[] = [];
  private flowHp: BiquadFilterNode | null = null;
  private clickThumpFilter: BiquadFilterNode | null = null;
  private clickSnapFilter: BiquadFilterNode | null = null;
  private clickGain: GainNode | null = null;

  private enabled = false;
  private suspended = false;
  private disposed = false;
  private targetVolume = 0.5;
  /** When the click channel was last struck, on this context's clock (`scheduleClick`). */
  private clickStruckAt = -Infinity;
  /** Tracks active modality/invert tuple for soft-mute transition resets (prevents octave siren). */
  private lastModalityKey = '';
  private suspendTimer: ReturnType<typeof setTimeout> | null = null;

  /** True when the off-main-thread OLA-IFFT AudioWorklet processor is active. */
  get isWorkletActive(): boolean {
    return this.workletReady && this.workletNode !== null;
  }

  /** True when audio is smoothly muted and suspended (preserving warm AudioContext for instant resume). */
  get isSuspended(): boolean {
    return this.suspended;
  }

  start(): void {
    if (this.ctx) {
      if (this.suspended) this.resume();
      return;
    }
    const Ctor = getAudioContextCtor();
    if (!Ctor) return;
    let ctx: AudioContext;
    const shared = adoptSharedAudioContext(Ctor);
    if (shared) {
      ctx = shared;
    } else {
      try {
        ctx = new Ctor();
      } catch {
        return;
      }
    }

    this.ctx = ctx;
    registerActiveAudioContext(ctx);
    this.disposed = false;
    this.suspended = false;
    this.workletReady = false;
    this.workletInitFailed = false;
    this.lastModalityKey = '';
    this.clickStruckAt = -Infinity;

    if (ctx.state !== 'closed') void ctx.resume?.().catch(() => {});

    // Shared bedside output stage: soft-limiting compressor -> bounded gain trim -> perceptual master
    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -16;
    compressor.knee.value = 14;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.004;
    compressor.release.value = 0.08;

    const receiverTrim = ctx.createGain();
    receiverTrim.gain.value = 1;

    const master = ctx.createGain();
    master.gain.value = 0;

    compressor.connect(receiverTrim);
    receiverTrim.connect(master);
    master.connect(ctx.destination);

    this.compressor = compressor;
    this.receiverTrim = receiverTrim;
    this.master = master;
    this.enabled = true;

    // Smooth 20 ms fade-in to target perceptual volume (zero startup click)
    rampAudioParam(master.gain, perceptualVolumeGain(this.targetVolume), ctx.currentTime, FADE_RAMP_S);

    const canUseWorklet =
      typeof (ctx as Partial<AudioContext>).audioWorklet?.addModule === 'function' &&
      typeof AudioWorkletNode === 'function' &&
      typeof Blob === 'function' &&
      typeof URL?.createObjectURL === 'function';

    if (canUseWorklet) {
      void this.initWorklet(ctx, compressor);
    } else {
      this.buildBiquadGraph(ctx, compressor);
    }
  }

  private async initWorklet(ctx: AudioContext, destination: AudioNode): Promise<void> {
    let url: string | null = null;
    try {
      const blob = new Blob([createDopplerWorkletSource()], { type: 'application/javascript' });
      url = URL.createObjectURL(blob);
      await ctx.audioWorklet.addModule(url);
    } catch {
      if (this.ctx === ctx && !this.disposed) {
        this.workletInitFailed = true;
        this.buildBiquadGraph(ctx, destination);
      }
      return;
    } finally {
      if (url) URL.revokeObjectURL(url);
    }
    if (this.ctx !== ctx || this.disposed) return;
    try {
      const node = new AudioWorkletNode(ctx, DOPPLER_WORKLET_PROCESSOR_NAME, {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });
      node.connect(destination);
      this.workletNode = node;
      this.workletReady = true;
      if (this.suspended) {
        node.port.postMessage({ type: 'silence' });
      }
    } catch {
      this.workletInitFailed = true;
      this.buildBiquadGraph(ctx, destination);
    }
  }

  /**
   * Builds the Biquad filterbank fallback graph:
   * - 6-second uncorrelated stereo Gaussian white-noise loop (zero perceptible loop periodicity)
   * - 24 bands per stereo ear routed through equal-power 0.98/0.20 stereo crossfeed
   * - Dynamic flow-bus HP filter (28 Hz TDI, tracked wall filter PW/CW) on the flow bus ONLY
   * - Parallel dual-band valve click bus (165 Hz thump + 920 Hz snap) bypassing flow HP
   */
  private buildBiquadGraph(ctx: AudioContext, destination: AudioNode): void {
    if (this.noiseSource || this.ctx !== ctx || this.disposed) return;

    // 6-second stereo uncorrelated Gaussian white noise loop (eliminates 0.5 Hz loop periodicity).
    const length = Math.max(4096, Math.round(ctx.sampleRate * 6));
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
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
    const flowMerger = ctx.createChannelMerger(2);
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
      gMain.connect(flowMerger, 0, primaryCh);
      gCross.connect(flowMerger, 0, crossCh);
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

    // Dynamic flow-bus high-pass filter (28 Hz in TDI, wall-filter tracked in PW/CW).
    // Click bus connects in parallel after flowHp so clicks always keep their 165 Hz annular thump!
    const flowHp = ctx.createBiquadFilter();
    flowHp.type = 'highpass';
    flowHp.frequency.value = 65;
    flowMerger.connect(flowHp);
    flowHp.connect(destination);
    this.flowHp = flowHp;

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

    const clickMerger = ctx.createChannelMerger(2);
    this.clickGain.connect(clickMerger, 0, 0);
    this.clickGain.connect(clickMerger, 0, 1);
    clickMerger.connect(destination);

    noise.start();
    this.noiseSource = noise;
  }

  setVolume(v: number): void {
    this.targetVolume = Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.5));
    if (this.master && this.ctx && !this.suspended) {
      const now = this.ctx.currentTime;
      this.master.gain.cancelScheduledValues(now);
      this.master.gain.setTargetAtTime(perceptualVolumeGain(this.targetVolume), now, 0.015);
    }
  }

  /**
   * Click-free suspend: ramps master gain smoothly to 0 over 20 ms, clears queued spectra,
   * and suspends the AudioContext after the fade finishes while keeping the context & worklet warm.
   */
  suspend(): void {
    if (!this.ctx || this.suspended) return;
    this.suspended = true;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    if (this.master) {
      rampAudioParam(this.master.gain, 0, now, FADE_RAMP_S);
    }
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'silence' });
    } else {
      for (let i = 0; i < this.towardBands.length; i++) {
        this.towardBands[i]!.gain.gain.cancelScheduledValues(now);
        this.towardBands[i]!.gain.gain.setTargetAtTime(0, now, 0.008);
      }
      for (let i = 0; i < this.awayBands.length; i++) {
        this.awayBands[i]!.gain.gain.cancelScheduledValues(now);
        this.awayBands[i]!.gain.gain.setTargetAtTime(0, now, 0.008);
      }
      if (this.clickGain) {
        this.clickGain.gain.cancelScheduledValues(now);
        this.clickGain.gain.setTargetAtTime(0, now, 0.005);
      }
    }
    if (this.suspendTimer !== null) {
      clearTimeout(this.suspendTimer);
      this.suspendTimer = null;
    }
    if (typeof ctx.suspend === 'function') {
      const t = setTimeout(() => {
        this.suspendTimer = null;
        if (this.ctx === ctx && this.suspended && ctx.state === 'running') {
          void ctx.suspend().catch(() => {});
        }
      }, 26);
      (t as unknown as { unref?: () => void }).unref?.();
      this.suspendTimer = t;
    }
  }

  /**
   * Click-free resume from `suspend()`: restores AudioContext and ramps master gain smoothly
   * back up to the current perceptual volume over 20 ms without stale spectrum bursts.
   */
  resume(): void {
    if (!this.ctx) {
      this.start();
      return;
    }
    if (this.suspendTimer !== null) {
      clearTimeout(this.suspendTimer);
      this.suspendTimer = null;
    }
    const ctx = this.ctx;
    if (!this.suspended) {
      if (ctx.state !== 'closed') void ctx.resume?.().catch(() => {});
      return;
    }
    this.suspended = false;
    this.enabled = true;
    this.lastModalityKey = '';
    this.clickStruckAt = -Infinity;
    if (ctx.state !== 'closed') void ctx.resume?.().catch(() => {});
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'resume' });
    }
    if (this.master) {
      rampAudioParam(this.master.gain, perceptualVolumeGain(this.targetVolume), ctx.currentTime, FADE_RAMP_S);
    }
  }

  /**
   * Update from a frame of the simulator as the app receives it (`dopplerAudioInput`): the newest column of a live strip
   * heard at the Doppler power of its acquisition (decision 361) and the valve click struck since the previous frame,
   * silence on a frozen strip.
   */
  updateFromFrame(out: DopplerAudioSource): void {
    const input = dopplerAudioInput(out);
    this.update(
      input.column,
      input.vMin,
      input.vMax,
      input.f0Hz,
      input.opts,
      input.clickStrike,
      input.audioBatch,
    );
  }

  /**
   * Update synthesizer from the active spectral column (index 0 = vMax), optional sub-frame batch,
   * and acquisition timing. `opts.signalPower` and `opts.gainDb` say how the column was acquired.
   */
  update(
    column: Float32Array | null,
    vMin: number,
    vMax: number,
    f0Hz: number,
    opts?: DopplerAudioOptions,
    clickStrike: number | null = 0,
    audioBatch?: SpectrumAudioBatch,
  ): void {
    if (!this.ctx || !this.enabled || this.suspended) return;
    if (this.ctx.state === 'suspended') void this.ctx.resume().catch(() => {});
    const now = this.ctx.currentTime;

    // Gentle bounded receiver gain trim (±4.5 dB compressed curve)
    if (this.receiverTrim) {
      const trim = receiverGainTrim(opts?.gainDb ?? 0);
      this.receiverTrim.gain.cancelScheduledValues(now);
      this.receiverTrim.gain.setTargetAtTime(trim, now, 0.02);
    }

    const modality: 'pw' | 'cw' | 'tdi' =
      opts?.modality ?? (opts?.tissue ? 'tdi' : opts?.aliasing === false ? 'cw' : 'pw');
    const invert = opts?.invert === true;
    const modKey = `${modality}|${opts?.tissue ? 1 : 0}|${invert ? 1 : 0}`;
    const modalitySwitched = this.lastModalityKey !== '' && modKey !== this.lastModalityKey;
    this.lastModalityKey = modKey;

    // Primary path: off-main-thread 256-bin Stereo OLA-IFFT AudioWorklet
    if (this.workletReady && this.workletNode) {
      if (!column) {
        this.workletNode.port.postMessage({ type: 'silence' });
        return;
      }
      const signalPower = opts?.signalPower ?? 1;
      let columns: Float32Array;
      let columnCount: number;
      let columnClickWeights: Float32Array;
      let burstDurationS: number;
      let clicks: WorkletClickEvent[] = [];

      if (
        audioBatch &&
        audioBatch.columnCount > 0 &&
        audioBatch.columns.length >= audioBatch.columnCount * SPECTRAL_BINS &&
        audioBatch.columnClickWeights.length >= audioBatch.columnCount
      ) {
        columns = audioBatch.columns.slice();
        columnCount = audioBatch.columnCount;
        columnClickWeights = audioBatch.columnClickWeights.slice();
        burstDurationS = audioBatch.burstDurationS > 0 ? audioBatch.burstDurationS : 1 / 30;
        if (audioBatch.clicks.length > 0 && !opts?.tissue) {
          clicks = audioBatch.clicks.map((c) => ({
            offsetS: c.offsetS,
            level: weightToClickLevel(c.weight, signalPower),
            direction: c.direction,
          }));
        }
      } else {
        columns = new Float32Array(SPECTRAL_BINS);
        columns.set(column.subarray(0, Math.min(SPECTRAL_BINS, column.length)));
        columnCount = 1;
        columnClickWeights = new Float32Array([opts?.clickWeight ?? 0]);
        burstDurationS = 1 / 30;
        if (clickStrike && clickStrike > 0 && !opts?.tissue) {
          clicks = [{ offsetS: 0, level: clickStrike, direction: 0 }];
        }
      }

      const payload: WorkletBatchPayload = {
        type: 'batch',
        columns,
        columnCount,
        columnClickWeights,
        burstDurationS,
        vMin,
        vMax,
        f0Hz,
        aliasing: opts?.aliasing ?? false,
        prfHz: opts?.prfHz,
        wallFilterMps: opts?.wallFilterMps ?? 0,
        signalPower,
        gainDb: opts?.gainDb ?? 0,
        tissue: Boolean(opts?.tissue),
        invert,
        modality,
        clicks,
        ...(modalitySwitched ? { reset: true } : {}),
      };
      this.workletNode.port.postMessage(payload, [columns.buffer, columnClickWeights.buffer]);
      return;
    }

    // While AudioWorklet is asynchronously initializing, skip building duplicate Biquad nodes
    if (!this.noiseSource && !this.workletInitFailed) return;

    // Fallback path: ENBW-compensated 24-band stereo Biquad filterbank
    const nyquistSafeHz = Math.max(200, this.ctx.sampleRate * 0.45);
    const frame = computeDopplerAudioFrame(column, vMin, vMax, f0Hz, opts);

    // Dynamic flow-bus high-pass filter (clicks bypass this node completely)
    if (this.flowHp) {
      const wfHz =
        Number.isFinite(f0Hz) && f0Hz > 0
          ? (2 * f0Hz * Math.max(0, opts?.wallFilterMps ?? 0)) / SPEED_OF_SOUND_MPS
          : 0;
      const targetHp = opts?.tissue ? 28 : Math.max(65, Math.min(nyquistSafeHz, 0.85 * wfHz));
      this.flowHp.frequency.cancelScheduledValues(now);
      this.flowHp.frequency.setTargetAtTime(targetHp, now, 0.018);
    }

    // ENBW compensation: white noise through bandpass has output RMS ∝ sqrt(freqHz / Q);
    // divide by sqrt(max(150, freqHz) / 1000) (clamped) to remove +22 dB treble shriek.
    const enbwComp = (freqHz: number): number =>
      Math.max(0.35, Math.min(2.2, 1 / Math.sqrt(Math.max(150, freqHz) / 1000)));

    for (let i = 0; i < AUDIO_BANDS; i++) {
      const tb = this.towardBands[i];
      const td = frame.toward[i];
      if (tb && td) {
        const fHz = Math.min(nyquistSafeHz, td.freqHz);
        const gComp = td.gain * enbwComp(fHz);
        tb.filter.frequency.cancelScheduledValues(now);
        tb.filter.Q.cancelScheduledValues(now);
        tb.gain.gain.cancelScheduledValues(now);
        if (modalitySwitched) {
          tb.gain.gain.setValueAtTime(0, now);
          tb.filter.frequency.setValueAtTime(fHz, now);
          tb.filter.Q.setValueAtTime(td.q, now);
        } else {
          tb.filter.frequency.setTargetAtTime(fHz, now, 0.015);
          tb.filter.Q.setTargetAtTime(td.q, now, 0.025);
        }
        tb.gain.gain.setTargetAtTime(gComp, now, 0.018);
      }
      const ab = this.awayBands[i];
      const ad = frame.away[i];
      if (ab && ad) {
        const fHz = Math.min(nyquistSafeHz, ad.freqHz);
        const gComp = ad.gain * enbwComp(fHz);
        ab.filter.frequency.cancelScheduledValues(now);
        ab.filter.Q.cancelScheduledValues(now);
        ab.gain.gain.cancelScheduledValues(now);
        if (modalitySwitched) {
          ab.gain.gain.setValueAtTime(0, now);
          ab.filter.frequency.setValueAtTime(fHz, now);
          ab.filter.Q.setValueAtTime(ad.q, now);
        } else {
          ab.filter.frequency.setTargetAtTime(fHz, now, 0.015);
          ab.filter.Q.setTargetAtTime(ad.q, now, 0.025);
        }
        ab.gain.gain.setTargetAtTime(gComp, now, 0.018);
      }
    }

    if (modalitySwitched) {
      this.clickStruckAt = -Infinity;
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

  /** Click-free final teardown: fades master gain to 0 before stopping sources and closing AudioContext. */
  stop(): void {
    this.enabled = false;
    this.suspended = false;
    this.disposed = true;
    this.workletReady = false;
    this.lastModalityKey = '';
    if (this.suspendTimer !== null) {
      clearTimeout(this.suspendTimer);
      this.suspendTimer = null;
    }

    const ctx = this.ctx;
    unregisterActiveAudioContext(ctx);
    const master = this.master;
    const noise = this.noiseSource;
    const worklet = this.workletNode;

    this.ctx = null;
    this.compressor = null;
    this.receiverTrim = null;
    this.master = null;
    this.workletNode = null;
    this.noiseSource = null;
    this.towardBands = [];
    this.awayBands = [];
    this.flowHp = null;
    this.clickThumpFilter = null;
    this.clickSnapFilter = null;
    this.clickGain = null;
    this.clickStruckAt = -Infinity;

    if (!ctx) return;

    const finishClose = () => {
      try {
        noise?.stop();
      } catch {
        // already stopped
      }
      try {
        worklet?.disconnect();
      } catch {
        // already disconnected
      }
      void ctx.close?.();
    };

    const hasLinearRamp =
      master !== null &&
      typeof (master.gain as Partial<AudioParam>).linearRampToValueAtTime === 'function';

    if (hasLinearRamp && ctx.state === 'running' && master.gain.value > 1e-4) {
      rampAudioParam(master.gain, 0, ctx.currentTime, FADE_RAMP_S);
      worklet?.port.postMessage({ type: 'stop' });
      const t = setTimeout(finishClose, 26);
      (t as unknown as { unref?: () => void }).unref?.();
    } else {
      worklet?.port.postMessage({ type: 'stop' });
      finishClose();
    }
  }
}
