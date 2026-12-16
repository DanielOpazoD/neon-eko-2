import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { FlowFieldParams } from '@/simulator/doppler/flow-primitives/flowField';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { FrameAcquisition, GateInfo, QualityTier } from './protocol';
import type { RendererBackend, Scene } from '@/simulator/renderer/types';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import type { ViewAnalysis } from '@/simulator/view-recognition/viewQuality';

/**
 * How a frame was formed, as its output's stats say it (the HUD's GPU notice, the Dev panel, a review report's tier and
 * backend). Kept with the frame, so that a frozen one is described as it was formed and not by the pipeline that runs
 * meanwhile. Described by that pipeline, a frame the GPU formed at high quality said «Sin GPU · trazador CPU, calidad
 * alta» once the context was lost while frozen, with its console and Doppler on the CPU and no source; one the CPU
 * tracer formed at medium lost its notice when the GPU came back; and a frame scrolled back to in the cine took the
 * newest one's tier and GPU, and the last live frame's timings next to its own render's (51.7 ms of a CPU frame beside
 * the 0.22 ms of the GPU frame shown). Only what composes and presents an output stays live (`stats.compositeMs`,
 * `presentMs`, the worker's), with the GPU port's state now (`stats.gpuLive`).
 */
export interface FrameFormation {
  /**
   * 'ok' with the GPU port there to form it; otherwise only why the CPU tracer did: the start's reason (no WebGL2) or
   * `GPU_LOST`. Not the port's state then («intento 1 de 5»), which the frame cannot keep: it changes after.
   */
  gpu: string;
  tier: QualityTier;
  /** The backend that formed it and the stats of that render (an atlas's name its source). */
  backend: RendererBackend['id'];
  backendStats: Record<string, number | string>;
  /** Where its 2D console and its colour Doppler ran. */
  console: 'gpu' | 'cpu';
  /**
   * GPU colour is read from the presented ROI. If the ROI is unavailable (for example after context loss), the CPU
   * re-estimates it from the same beat on the first frozen display, and the frame says so.
   */
  dopplerPipe: 'gpu-deferred' | 'gpu-deferred (reestimado en CPU)' | 'cpu' | 'off';
  /** The heart and the image formation it was formed with, as the Dev panel names them («cargando…»: not yet there). */
  anatomy: string;
  imagen: string;
  /**
   * What forming it cost (ms): the whole formation, its console, the view analysis it carries and its copy to the cine;
   * and the persistence its console blended with. The whole and the copy are known only once it is kept, so the step
   * that formed it completes them (`SimulatorCore.step`).
   */
  renderFrameMs: number;
  consoleMs: number;
  analysisMs: number;
  cineMs: number;
  persistence: number;
  /** Physical acquisition frame rate (Hz), simulation cadence (Hz), and Color Doppler rate (Hz) of the acquired frame. */
  acquisitionFps: number;
  cadenceHz: number;
  colorFps: number;
}

export interface CineFrame {
  acquisition: FrameAcquisition;
  formation: FrameFormation;
  /** Models are replaced, not mutated, by the core; retain the acquired pose and model references. */
  scene: Scene;
  /**
   * The beat the frame was acquired in, kept by reference like the models: in atrial fibrillation and free breathing the
   * core replaces its tables and flow field every beat and never mutates them. A frozen frame's colour is formed from
   * them, not from the beat that is live when the learner scrolls back: a colour cine spans many beats, and with the live
   * beat a frame in diastasis could fill with another beat's mitral inflow. A full cine keeps at most one context per
   * beat it spans (32 KiB each; 13 beats, 0.4 MiB, in af-diastolic at 10 colour frames/s).
   */
  tables: BeatTables;
  flow: FlowFieldParams;
  gate: GateInfo | null;
  spectrumColumn: Float32Array | null;
  spectralRange: { vMin: number; vMax: number };
  display: Uint8ClampedArray;
  structure: Uint8Array;
  segment: Uint8Array;
  /** Per-frame acoustic shadow mask (1 = shadowed on this frame) so beat Auto-Opt never mixes ED/ES shadows. */
  shadow?: Uint8Array | null;
  spec: PolarFrameSpec;
  frameId: number;
  rrS: number;
  phase: number;
  timeS: number;
  beatIndex: number;
  colorVel: Float32Array | null;
  colorVar: Float32Array | null;
  colorPower?: Float32Array | null;
  /** Noise realization used for this GPU acquisition, for the CPU recovery path. */
  colorRealization?: number;
  /** Compact G-buffer snapshot for lazy CPU Color Doppler reconstruction when scrubbing frozen GPU-deferred cine. */
  colorTissue?: Uint8Array | null;
  colorTransCode?: Uint8Array | null;
  beam: BeamFrame;
  analysis: ViewAnalysis | null;
}

/** Bounded acquisition history. Capture owns its arrays; later renderer reuse cannot rewrite a frame. */
export class CineBuffer {
  private frames: (CineFrame | undefined)[];
  private head = 0;
  private count = 0;

  constructor(private readonly capacity = 96) {
    if (!Number.isInteger(capacity) || capacity < 1)
      throw new RangeError('Cine capacity must be positive');
    this.frames = new Array<CineFrame | undefined>(capacity);
  }

  get length(): number {
    return this.count;
  }
  get oldest(): CineFrame | undefined {
    return this.at(0);
  }
  get newest(): CineFrame | undefined {
    return this.at(this.count - 1);
  }

  private at(index: number): CineFrame | undefined {
    if (index < 0 || index >= this.count) return undefined;
    return this.frames[(this.head - this.count + index + this.capacity) % this.capacity];
  }

  select(offset: number): CineFrame | undefined {
    const safeOffset = Number.isFinite(offset) ? Math.trunc(offset) : 0;
    return this.at(Math.max(0, Math.min(this.count - 1, this.count - 1 + safeOffset)));
  }

  /**
   * The cine offsets of the whole beats in the buffer, R wave to R wave (`beatIndex` turns at phase 0): from the first
   * frame of the oldest beat that starts inside the buffer to the last frame before the newest beat starts. Null without
   * a whole beat of at least two frames. Played over the whole buffer, the loop jumped 90–376 ms of the cycle at every
   * wrap (96 frames are not a whole number of beats) and replayed the partial oldest and newest beats; R to R it jumps
   * 19–44 ms, a frame (20–34 ms) give or take the beat-to-beat variation (five cases, three quality tiers).
   */
  wholeBeatRange(fromOffset?: number): { first: number; last: number } | null {
    // the oldest frame the loop may start from (`fromOffset`, a cine offset): a frozen strip's reviewable frames
    const start = fromOffset === undefined ? 0 : Math.max(0, this.count - 1 + Math.trunc(fromOffset));
    let first = -1;
    for (let i = Math.max(1, start); i < this.count && first < 0; i++)
      if (this.at(i)!.beatIndex !== this.at(i - 1)!.beatIndex) first = i;
    if (first < 0) return null;
    let last = -1;
    for (let i = this.count - 1; i > first && last < 0; i--)
      if (this.at(i)!.beatIndex !== this.at(i - 1)!.beatIndex) last = i - 1;
    if (last <= first) return null;
    return { first: first - (this.count - 1), last: last - (this.count - 1) };
  }

  /**
   * The cine offset of the oldest frame of the newest run of frames that satisfy `predicate`, searched from the newest
   * back to the first that does not; null when the newest does not.
   */
  newestRunStart(predicate: (frame: CineFrame) => boolean): number | null {
    let i = this.count - 1;
    while (i >= 0 && predicate(this.at(i)!)) i--;
    return i === this.count - 1 ? null : i + 1 - (this.count - 1);
  }

  /** Find the cine offset (`-(count-1)..0`) of a specific `frameId`, or null if no longer in the buffer. */
  findFrameOffset(frameId: number): { offset: number; phase: number } | null {
    for (let i = this.count - 1; i >= 0; i--) {
      const f = this.at(i);
      if (f && f.frameId === frameId) {
        return { offset: i - (this.count - 1), phase: f.phase };
      }
    }
    return null;
  }

  /**
   * Find the cine offset (`-(count-1)..0`) closest to `targetPhase` (0..1, circular distance),
   * preferring the most recent cardiac cycle when multiple beats match closely.
   */
  findNearestPhaseOffset(targetPhase: number): { offset: number; phase: number } | null {
    const match = this.findNearestPhaseOffsetMatching(targetPhase, () => true);
    return match ? { offset: match.offset, phase: match.phase } : null;
  }

  /**
   * Find the cine offset closest to `targetPhase` among frames satisfying `predicate`, returning
   * its circular phase distance so callers can reject incomplete cardiac cycles or pose mismatches.
   */
  findNearestPhaseOffsetMatching(
    targetPhase: number | ((frame: CineFrame) => number),
    predicate: (frame: CineFrame) => boolean,
  ): { offset: number; phase: number; distance: number } | null {
    if (this.count === 0) return null;
    let found = false;
    let bestOffset = 0;
    let bestPhase = 0;
    let bestDist = Infinity;
    let bestScore = Infinity;
    // Search newest → oldest; tiny recency tie-breaker (0.012) picks the latest beat's ED/ES cleanly
    for (let i = this.count - 1; i >= 0; i--) {
      const f = this.at(i);
      if (!f || !predicate(f)) continue;
      const target = typeof targetPhase === 'number' ? targetPhase : targetPhase(f);
      const t = ((target % 1) + 1) % 1;
      const dRaw = Math.abs(f.phase - t);
      const d = Math.min(dRaw, 1 - dRaw);
      const agePenalty = ((this.count - 1 - i) / Math.max(1, this.count)) * 0.012;
      const score = d + agePenalty;
      if (score < bestScore) {
        found = true;
        bestScore = score;
        bestDist = d;
        bestOffset = i - (this.count - 1);
        bestPhase = f.phase;
      }
    }
    return found ? { offset: bestOffset, phase: bestPhase, distance: bestDist } : null;
  }

  capture(frame: CineFrame): void {
    const prev = this.frames[this.head];
    const display = reuseU8Clamped(prev?.display, frame.display);
    const structure = reuseU8(prev?.structure, frame.structure);
    const segment = reuseU8(prev?.segment, frame.segment);
    const spectrumColumn = frame.spectrumColumn
      ? reuseF32(prev?.spectrumColumn ?? undefined, frame.spectrumColumn)
      : null;
    const colorVel = frame.colorVel ? reuseF32(prev?.colorVel ?? undefined, frame.colorVel) : null;
    const colorVar = frame.colorVar ? reuseF32(prev?.colorVar ?? undefined, frame.colorVar) : null;
    const colorPower = frame.colorPower
      ? reuseF32(prev?.colorPower ?? undefined, frame.colorPower)
      : null;
    const colorTissue = frame.colorTissue
      ? reuseU8(prev?.colorTissue ?? undefined, frame.colorTissue)
      : null;
    const colorTransCode = frame.colorTransCode
      ? reuseU8(prev?.colorTransCode ?? undefined, frame.colorTransCode)
      : null;
    const shadow = frame.shadow ? reuseU8(prev?.shadow ?? undefined, frame.shadow) : null;

    this.frames[this.head] = {
      ...frame,
      acquisition: {
        ...frame.acquisition,
        probe: { ...frame.acquisition.probe },
        patient: { ...frame.acquisition.patient },
        settings: { ...frame.acquisition.settings, tgcDb: [...frame.acquisition.settings.tgcDb] },
        color: { ...frame.acquisition.color },
        spectral: { ...frame.acquisition.spectral },
        phaseMarks: { ...frame.acquisition.phaseMarks },
      },
      gate: frame.gate ? { ...frame.gate, lineStructures: [...frame.gate.lineStructures] } : null,
      spectrumColumn,
      spectralRange: { ...frame.spectralRange },
      display,
      structure,
      segment,
      shadow,
      spec: { ...frame.spec },
      beam: {
        ...frame.beam,
        origin: { ...frame.beam.origin },
        forward: { ...frame.beam.forward },
        lateral: { ...frame.beam.lateral },
        normal: { ...frame.beam.normal },
      },
      colorVel,
      colorVar,
      colorPower,
      colorTissue,
      colorTransCode,
    };
    this.head = (this.head + 1) % this.capacity;
    this.count = Math.min(this.capacity, this.count + 1);
  }

  /** Forgets every frame: a new session starts with an empty cine. The slots keep their arrays for reuse. */
  clear(): void {
    this.count = 0;
  }
}

function reuseU8Clamped(
  existing: Uint8ClampedArray | undefined,
  src: Uint8ClampedArray,
): Uint8ClampedArray {
  if (existing && existing.length === src.length) {
    existing.set(src);
    return existing;
  }
  return src.slice();
}

function reuseU8(existing: Uint8Array | undefined, src: Uint8Array): Uint8Array {
  if (existing && existing.length === src.length) {
    existing.set(src);
    return existing;
  }
  return src.slice();
}

function reuseF32(existing: Float32Array | undefined, src: Float32Array): Float32Array {
  if (existing && existing.length === src.length) {
    existing.set(src);
    return existing;
  }
  return src.slice();
}

