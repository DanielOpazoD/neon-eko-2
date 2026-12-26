import type { AnnularDepthAt } from '@/simulator/measurements/tapseCine';
import type { CaseDefinition } from '@/cases/schema';
import { aseSweepDurationS } from '@/clinical/formulas';
import { latticeNoise3, sceneLattice } from '@/core/noise';
import type { HeartModel } from '@/simulator/anatomy/heartModel';
import { makeSample } from '@/simulator/anatomy/tissue';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type { FlowFieldParams, FlowSample } from '@/simulator/doppler/flow-primitives/flowField';
import {
  SPECTRAL_BINS,
  SPECTRAL_DISPLAY_FLOOR,
  spectralRange,
  type SpectralSettings,
} from '@/simulator/doppler/spectral/spectrum';
import {
  createSpectralFrameTiming,
  resetSpectralFrameTiming,
  type SpectralFrameTiming,
} from '@/simulator/doppler/dopplerPerf';
import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import type { BeamFrame } from '@/simulator/probe/pose';
import { MODALITIES } from '@/simulator/renderer/modality';
import {
  applyConsole,
  consoleCompensationAtDepths,
  createConsoleState,
  frozenGreyRemap,
  NO_ARTIFACTS,
  NOISE_FLOOR,
} from '@/simulator/renderer/postprocess/consolePipeline';
import {
  resolveStripTint,
  type ResolvedStripTint,
} from '@/simulator/renderer/postprocess/tintMap';
import type { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import type {
  AcquisitionSettings,
  PolarFrame,
  PolarFrameSpec,
  Scene,
  ScenePhysics,
  TintMapId,
} from '@/simulator/renderer/types';
import {
  resolveAnatomicalMmodeSegment,
  type ResolvedAnatomicalMmode,
} from './anatomicalMmode';
import {
  binsToTrace,
  buildRowMap,
  columnSource,
  MmodeLineCache,
  mmodeLineSamples,
  mmodePhaseBins,
  mmodePulsesPerColumn,
  type ColumnSource,
  type MmodeLine,
  type RowMap,
} from './mmodeStrip';
import type { GateInfo, PhaseMarks, SimInput, SimRequest, SimResponse, StripInfo } from './protocol';
import { STRIP_MM_WIDTH } from './strip/autoTrace';
import { writeCmmColumn, type CmmLine } from './strip/cmmColumn';
import { sampleCmmLineVelocity } from './strip/cmmVelocitySampler';
import { SpectralRayCache } from './strip/spectralRayCache';
import { computeGateInfo, type GateFlowCache } from './strip/spectralSampler';
import {
  effectiveColorSettings,
  effectiveSpectralSettings,
  type AcquiredStripCalibration,
} from './strip/stripCalibration';
import {
  buildSpectralRowMap,
  drawSweepMarker,
  paintMmodeStripColumn,
  paintSpectralStripColumn,
  renderSpectralStripRgba,
  type SpectralRowMap,
} from './strip/stripPainter';
import { handleStripRequest } from './strip/stripRequestHandler';
import { StripTimeGrid } from './stripTimeGrid';
import type { StripCoverage } from './stripCineBound';
import { resolveFrozenColorSettings, stripAcquisitionKey } from './acquisitionKeys';
import { colorSignalPowerGain, dopplerSignalPowerGain } from './acousticOutputModes';

/** Core services the strip engine reads per call (the core rebuilds it; mutable state lives on the engine). */
export interface StripCtx {
  input: SimInput;
  caseDef: CaseDefinition;
  heart: HeartModel;
  tables: BeatTables;
  flow: FlowFieldParams;
  timeS: number;
  modelVersion: number;
  tablesVersion: number;
  /** Cycle phase and RR at the moment of the call. */
  phaseNow: number;
  rrS: number;
  procedural: ProceduralSliceRenderer;
  /** Latest 2D polar frame for O(1) acoustic shadowing lookup along Anatomical M-Mode lines. */
  polarFrame?: PolarFrame | null;
  /** Pose/spec/physics stamp of `polarFrame` so AMM never reads or caches against a stale 2D frame. */
  polarFrameKey?: string;
  moment(timeS: number): {
    phase: number;
    beatIndex: number;
    tablesVersion: number;
    tables: BeatTables;
    flow: FlowFieldParams;
    scene: Scene;
  };
  scene(phase: number): Scene;
  physics(): ScenePhysics;
}

/**
 * What the columns of a strip are calibrated in, wherever the cursor and the gate stand: the strip key at a fixed position,
 * plus the effective (depth-limited) scale and baseline on a spectral strip. An M-mode or colour M-mode strip is calibrated
 * in depth, sweep and its colour acquisition only, so walking its M-line keeps the strip as tilting the probe does.
 */
function stripCalibrationKey(inp: SimInput, acquired: AcquiredStripCalibration): string | null {
  const kind = MODALITIES[inp.modality].strip;
  if (kind === 'm-mode') {
    const ammCal =
      inp.modality === 'm-mode' && inp.anatomicalMmode?.enabled
        ? `|amm:${acquired.depthCm.toFixed(2)}`
        : '';
    return `${stripAcquisitionKey({ ...inp, cursorThetaRad: 0, gateDepthCm: 0, anatomicalMmode: undefined })}${ammCal}`;
  }
  if (kind !== 'spectral') return null;
  const eff = effectiveSpectralSettings(acquired);
  // CW signal power can vary with 2D depth under Track 3 / TI budgets at reduced power and depends on the real focus depth.
  const cwSignal = inp.modality === 'cw' ? dopplerSignalPowerGain(inp) : 1;
  return `${stripAcquisitionKey({ ...inp, cursorThetaRad: 0, gateDepthCm: 0, anatomicalMmode: undefined })}|${eff.scaleMps}|${eff.baselineShiftMps}${cwSignal !== 1 ? `|signal${cwSignal}` : ''}`;
}

/**
 * Deterministic pose/spec/physics key identifying the 2D polar frame used by Anatomical M-Mode
 * for O(1) two-way shadowing & lung-curtain lookup. Shared by `SimulatorCore` and `StripEngine`
 * so a probe move or acquisition change can never poison `MmodeLineCache` with a stale 2D frame.
 */
export function polarFrameMatchKey(
  beam: BeamFrame,
  spec: PolarFrameSpec,
  physics: Pick<ScenePhysics, 'frequencyMHz' | 'harmonics' | 'windowAttenuation'>,
  anatomy: string,
  modelVersion: number,
): string {
  const v3 = (v: { x: number; y: number; z: number }): string =>
    `${v.x.toFixed(6)},${v.y.toFixed(6)},${v.z.toFixed(6)}`;
  return [
    v3(beam.origin),
    v3(beam.forward),
    v3(beam.lateral),
    v3(beam.normal),
    beam.contact.toFixed(4),
    spec.lines,
    spec.samples,
    spec.depthCm,
    spec.sectorRad.toFixed(6),
    spec.focusCm,
    physics.frequencyMHz,
    physics.harmonics,
    physics.windowAttenuation.toFixed(4),
    anatomy,
    modelVersion,
  ].join('|');
}

const NO_GREY_REMAP = { key: 'none', lut: null } as const;

/**
 * Continuous-time, axially-bandlimited micro-decorrelation for M-mode envelope columns (`writeMmodeColumn`).
 *
 * Cached phase-bin M-mode lines repeat identically across beats and leave bright static/slow near-field
 * walls (0.5–7 cm) with rigid horizontal "Venetian-blind" stripes because additive thermal receiver noise
 * (~NOISE_FLOOR) sits 40–60 dB below tissue echoes. This unit-mean log-normal modulation uses two
 * phase-staggered continuous-time lattice octaves (half-cell offset on `tFast` / `tSlow` to cancel
 * smoothstep variance ripple), sampled along the monotonic strip coordinate `sCm` (~1.5 mm axial scale)
 * so horizontal Anatomical M-Mode never forms mirror-symmetric slabs, gated smoothly above `NOISE_FLOOR`
 * so dark blood cavities stay untouched, tapered down beyond 6.5 cm (in physical transducer radius) so
 * deep moving landmarks (TAPSE annulus, valves) retain crisp high-SNR leading edges, and disabled on CMM
 * so tissue-write-priority crossings stay at baseline.
 */
export function applyMmodeColumnDecorrelation(
  column: Float32Array,
  samples: number,
  depthCm: number,
  timeS: number,
  seed: number,
  depthsCm?: ArrayLike<number>,
  strength = 1,
): void {
  if (!(strength > 0)) return;
  const dr = depthCm / Math.max(1, samples);
  const lat0 = sceneLattice(seed, 0);
  const lat1 = sceneLattice(seed, 1);
  const knee2 = 2.5 * NOISE_FLOOR * (2.5 * NOISE_FLOOR);
  const tFast = timeS * 3.8;
  const tSlow = timeS * 0.73;
  for (let s = 0; s < samples; s++) {
    const sig = column[s]!;
    if (!(sig > 0)) continue;
    const sCm = (s + 0.5) * dr;
    const r = depthsCm ? depthsCm[s]! : sCm;
    const uFar = Math.max(0, Math.min(1, (r - 6.5) / 2.8));
    const farBlend = uFar * uFar * (3 - 2 * uFar);
    const sigmaLn = (0.19 * (1 - farBlend) + 0.05 * farBlend) * strength;
    const s2 = sig * sig;
    const effSig = sigmaLn * (s2 / (s2 + knee2));
    if (effSig > 1e-4) {
      const rz = sCm * 6.5;
      const g =
        (latticeNoise3(rz, tFast, tSlow, lat0) +
          latticeNoise3(rz * 1.137 + 19.3, tFast + 7.5, tSlow + 11.5, lat1) -
          1) *
        3.81;
      column[s] = sig * Math.exp(effSig * g - 0.5 * effSig * effSig);
    }
  }
}

/**
 * One sweep of a spectral or grey M-mode strip as drawn and read: the live strip, or an earlier sweep kept for review
 * after Freeze (`StripEngine.showSweepAt`). A kept sweep was copied when its last column was written, so its head is a
 * whole number of sweeps (head column 0) and its columns run oldest to newest from left to right.
 */
interface StripSweep {
  spectral: Float32Array | null;
  display: Float32Array | null;
  clickWeights: Float32Array | null;
  mmode: Uint8ClampedArray | null;
  velocityRanges: Float32Array;
  cwOrigins: Array<Float32Array | undefined>;
  phase: Float32Array;
  sampleTime: Float64Array;
  beatIndex: Uint32Array;
  head: number;
  headTimeS: number | undefined;
  positionSinceS: number | undefined;
}

/** Earlier sweeps kept for review: at most 3, within about 5.5 MB (three PW sweeps of 868 columns, 5.3 MB). */
const MAX_KEPT_SWEEPS = 3;
const KEPT_SWEEPS_BYTES = 5.5e6;

function copyInto<T extends Float32Array | Float64Array | Uint32Array | Uint8ClampedArray>(
  dst: T | null,
  src: T,
  make: (n: number) => T,
): T {
  const out = dst && dst.length === src.length ? dst : make(src.length);
  out.set(src);
  return out;
}

/**
 * The strip machinery of the simulator: spectral (PW/CW/TDI) and M-mode/colour-M-mode columns, their displayed
 * image and the gate/auto-trace read-outs over them. Columns are written at their own instants (decision 115);
 * M-mode columns are formed from lines traced per phase bin (decision 84).
 */
export class StripEngine {
  private velocityRanges = new Float32Array(0);
  private cwOrigins: Array<Float32Array | undefined> = [];
  private stripSpectral: Float32Array | null = null;
  /**
   * What the screen shows of the spectral strip (decision 115): the estimate with its grain, at 0 dB and unclamped (the
   * painter applies the live gain); the envelope reads `stripSpectral`.
   */
  private stripDisplay: Float32Array | null = null;
  /** Physical valve-click weights (`valveClickSignal().weight`, unscaled; 0 in TDI) per spectral column. */
  private stripClickWeights: Float32Array | null = null;
  /** colour M-mode: aliased axial velocity per (sample, column), NaN where no flow */
  private stripCmm: Float32Array | null = null;
  private stripCmmVar: Float32Array | null = null;
  private stripCmmPow: Float32Array | null = null;
  private stripMmode: Uint8ClampedArray | null = null;
  private stripCols = 0;
  private stripHead = 0;
  /** The strip head when the sound last took its new columns (`takeNewColumns`). */
  private heardHead = 0;
  private acquisitionId = 0;
  private headTimeS: number | undefined;
  private timeline = new StripTimeGrid();
  private stripSampleTime = new Float64Array(0);
  private stripBeatIndex = new Uint32Array(0);
  private stripTablesVersion = new Uint32Array(0);
  private lastColumn: Float32Array | null = null;
  private lastClickWeight: number | undefined = undefined;
  private stripKind: 'spectral' | 'm-mode' | null = null;
  private acquisitionKey = '';
  /** Calibration belongs to the stored signal, never to pending console input. */
  private acquired: AcquiredStripCalibration | null = null;
  private calibrationKey: string | null = null;
  /** Strip time the cursor or gate took its position, when the strip kept columns from an earlier one (`StripInfo`). */
  private positionSinceS: number | undefined;
  private positionMovePending = false;
  private displayCols = 0;
  private lineAmp = new Float32Array(0);
  private lineSt = new Uint8Array(0);
  private lineTr = new Float32Array(0);
  private lineTi = new Uint8Array(0);
  /** M-mode (decision 84): traced lines per phase bin, line samples, and the strip columns' instants and bin spans. */
  private mmode = new MmodeLineCache();
  private mmodeSamples = 0;
  private mmodeAnatomical: ResolvedAnatomicalMmode | null = null;
  private ammSampleDepths = new Float64Array(0);
  private ammCompTrue = new Float64Array(0);
  private mmodeGreyAmm: ResolvedAnatomicalMmode | null = null;
  private stripPhase = new Float32Array(0);
  private stripSpan = new Uint16Array(0);
  private mmodeColumn = new Float32Array(0);
  private mmodeGrey = new Uint8ClampedArray(0);
  private currentMmodeTimeS = 0;
  private mmodeFrame: PolarFrame | null = null;
  private mmodeConsole = createConsoleState(0);
  /**
   * The console settings the newest M-mode column was written at: a frozen strip is re-displayed from them at the grey
   * settings now (`mmodeGreyRemap`). A live gain, range, map or TGC change does not restart the strip (stripAcquisitionKey),
   * so older columns may have another; the newest is the one the user last set and looked at.
   */
  private mmodeGreyAcq: AcquisitionSettings | null = null;
  private mmodeGreyLut: { cacheKey: string; key: string; lut: Uint8Array | null } | null = null;
  /** The strip as displayed (RGBA, strip rows × columns), repainted one column at a time; its layout key. */
  private stripRgba: Uint8ClampedArray | null = null;
  private stripRgbaKey = '';
  private spectralRgba: Uint8ClampedArray | null = null;
  private spectralRgbaKey = '';
  private spectralRowMap: SpectralRowMap | null = null;
  private lastSpectralReject = 0;
  private lastSpectralGain = 0;
  private lastSpectralYbRel = -1;
  private spectralCache = new SpectralRayCache();
  private lastTintMap: ResolvedStripTint | undefined = undefined;
  private rowMap: RowMap | null = null;
  /** Peak flow vector over the cycle at the last gate position (heart frame), keyed by that position. */
  private gateFlow: GateFlowCache = { key: '', best: 0, bx: 0, by: 0, bz: 0 };
  private flowSample: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  private tissueSample = makeSample();
  private stepTiming: SpectralFrameTiming = createSpectralFrameTiming();
  private cmmColorMs = 0;
  /**
   * Earlier sweeps of this acquisition, oldest first, and buffers for reuse (spectral and grey M-mode only; colour
   * M-mode keeps one sweep, about 5 MB each). Frozen, the sweep holding the cine frame shown is drawn and read
   * (`shown`, null for the live strip), so ← →, the slider, the ECG scrub and Play scroll back the trace with the 2D.
   */
  private kept: StripSweep[] = [];
  private spareSweeps: StripSweep[] = [];
  private shown: StripSweep | null = null;

  /** Reset per-step Doppler timing accumulators at the beginning of a simulation step. */
  resetStepTiming(): void {
    resetSpectralFrameTiming(this.stepTiming);
    this.cmmColorMs = 0;
  }

  get lastStepTiming(): Readonly<SpectralFrameTiming> {
    return this.stepTiming;
  }

  get lastCmmColorMs(): number {
    return this.cmmColorMs;
  }

  get isAnatomical(): boolean {
    return this.stripKind === 'm-mode' && this.mmodeAnatomical !== null;
  }

  /** Reset on a modality or acquisition-calibration change; old columns must not acquire new units. */
  reset(): void {
    this.dropKeptSweeps();
    this.acquisitionId++;
    this.headTimeS = undefined;
    this.positionSinceS = undefined;
    this.positionMovePending = false;
    this.stripHead = 0;
    this.heardHead = 0;
    this.timeline.reset();
    this.stripKind = null;
    this.lastColumn = null;
    this.lastClickWeight = undefined;
    this.acquired = null;
    this.mmodeGreyAcq = null;
    this.mmodeGreyAmm = null;
    this.mmodeGreyLut = null;
    this.spectralRgba = null;
    this.spectralRgbaKey = '';
    this.spectralCache.reset();
    this.mmode.reset('', 0);
    this.mmodeAnatomical = null;
    this.currentMmodeTimeS = 0;
  }

  /**
   * Only the cursor or the gate moved, on the same velocity axis: the strip keeps its columns on screen and the sweep goes
   * on, as a console's does while the sample volume is walked through the LVOT. Each move used to clear it: walking the
   * gate 2 mm every 0.3 s for 2.4 s left 84 of 480 columns on screen (now 480 at 0.8 m/s). The earlier columns lose their
   * instants and beats, so beat spans, the auto-trace and the auto-measures read only the new position, and a new
   * `acquisitionId` drops the measurements and waits taken before the move. A move that changes the depth-limited
   * Nyquist (the PW gate past 10.1 cm at 1 m/s and 2.5 MHz) restarts the strip, as a console does when its PRF must fall.
   * The M-mode and colour M-mode cursor does the same, as tilting the probe already did: a 2 s walk of the M-line used to
   * leave 32 of 640 columns on screen.
   */
  private keepHistoryOnMove(sinceS: number): void {
    // the kept sweeps belong to the position before the move, as the measurements taken on them do
    this.dropKeptSweeps();
    this.acquisitionId++;
    // set to the next column cell once the sweep rate is known (advance): the grid keeps running, so the kept columns
    // stay where the ECG under the strip puts their instant. Restarting it at each move dropped the unwritten part of
    // the current cell, and a 1.5 s cursor drag left the history up to 180 ms off its ECG
    this.positionSinceS = sinceS;
    this.positionMovePending = true;
    this.stripSampleTime.fill(0);
    this.stripBeatIndex.fill(0);
    this.velocityRanges.fill(0);
    this.cwOrigins.fill(undefined);
    this.stripClickWeights?.fill(0);
    this.lastColumn = null;
    this.lastClickWeight = undefined;
    this.spectralCache.reset();
  }

  get historyId(): number {
    return this.acquisitionId;
  }

  /**
   * The strip time the strip can show now: one sweep back from the head, or from the oldest kept sweep's
   * (`stripCineFirst`); null before a column.
   */
  get coverage(): StripCoverage | null {
    if (this.stripKind === null || this.headTimeS === undefined || !this.acquired) return null;
    const endS = this.kept[0]?.headTimeS ?? this.headTimeS;
    return { acquisitionId: this.acquisitionId, startS: this.sweepStartS(endS) };
  }

  /**
   * Where the sweep whose newest column is at `headTimeS` starts: one sweep back, plus half a column, where its time
   * wraps on the sweep marker (`stripTimeAtX`, `ecgX`). An instant up to there sits on the newest column of the sweep
   * before; counted from one sweep back, a frame in that half column was shown on the newer sweep with its playhead
   * beside the marker, and an ECG click there picked that sweep's newest frame.
   */
  private sweepStartS(headTimeS: number): number {
    const span = aseSweepDurationS(this.acquired?.spectral.sweepSpeedMmPerS ?? 50, STRIP_MM_WIDTH);
    return headTimeS - span + (0.5 * span) / Math.max(1, this.stripCols);
  }

  /** The live strip as a sweep view: its own arrays, not a copy. */
  private liveSweep(): StripSweep {
    return {
      spectral: this.stripSpectral,
      display: this.stripDisplay,
      clickWeights: this.stripClickWeights,
      mmode: this.stripMmode,
      velocityRanges: this.velocityRanges,
      cwOrigins: this.cwOrigins,
      phase: this.stripPhase,
      sampleTime: this.stripSampleTime,
      beatIndex: this.stripBeatIndex,
      head: this.stripHead,
      headTimeS: this.headTimeS,
      positionSinceS: this.positionSinceS,
    };
  }

  private view(): StripSweep {
    return this.shown ?? this.liveSweep();
  }

  /** Draw and read the live strip again; its displayed image is repainted whole at the next draw. */
  private showLive(): void {
    if (this.shown === null) return;
    this.shown = null;
    this.stripRgbaKey = '';
    this.spectralRgbaKey = '';
  }

  private dropKeptSweeps(): void {
    this.showLive();
    this.spareSweeps.push(...this.kept);
    this.kept.length = 0;
  }

  /**
   * Frozen, the sweep that holds `timeS` (a cine frame's instant): the live strip when it shows it, else the newest kept
   * sweep that does; undefined, or older than every kept sweep, the live one.
   */
  showSweepAt(timeS: number | undefined): void {
    let next: StripSweep | null = null;
    // a sweep shows the instants after its start (`sweepStartS`); 1 µs of slack for the clock's rounding
    if (timeS !== undefined && this.headTimeS !== undefined && this.kept.length) {
      if (timeS <= this.sweepStartS(this.headTimeS) + 1e-6)
        for (let i = this.kept.length - 1; i >= 0 && !next; i--)
          if (timeS > this.sweepStartS(this.kept[i]!.headTimeS!) + 1e-6) next = this.kept[i]!;
    }
    if (next === this.shown) return;
    this.shown = next;
    this.stripRgbaKey = '';
    this.spectralRgbaKey = '';
  }

  /** How many earlier sweeps this strip keeps: 3 within the memory budget, none in colour M-mode. */
  private keptSweepCapacity(): number {
    if (this.stripCmm) return 0;
    const cols = this.stripCols;
    const perColumn =
      this.stripKind === 'spectral' ? 2 * SPECTRAL_BINS * 4 + 8 + 8 + 4 + 4 + 4 : this.mmodeSamples + 8 + 4 + 4 + 8;
    return Math.min(MAX_KEPT_SWEEPS, Math.floor(KEPT_SWEEPS_BYTES / Math.max(1, perColumn * cols)));
  }

  /** Keep the sweep just completed (the head on a whole sweep), in a reused buffer. */
  private keepSweep(): void {
    const capacity = this.keptSweepCapacity();
    if (capacity <= 0) return;
    const s =
      (this.kept.length >= capacity ? this.kept.shift() : this.spareSweeps.pop()) ??
      ({ cwOrigins: [] as Array<Float32Array | undefined> } as unknown as StripSweep);
    const f32 = (n: number) => new Float32Array(n);
    s.spectral = this.stripSpectral ? copyInto(s.spectral, this.stripSpectral, f32) : null;
    s.display = this.stripDisplay ? copyInto(s.display, this.stripDisplay, f32) : null;
    s.clickWeights = this.stripClickWeights ? copyInto(s.clickWeights ?? null, this.stripClickWeights, f32) : null;
    s.mmode = this.stripMmode ? copyInto(s.mmode, this.stripMmode, (n) => new Uint8ClampedArray(n)) : null;
    s.velocityRanges = copyInto(s.velocityRanges ?? null, this.velocityRanges, f32);
    s.cwOrigins.length = this.cwOrigins.length;
    for (let i = 0; i < this.cwOrigins.length; i++) s.cwOrigins[i] = this.cwOrigins[i];
    s.phase = copyInto(s.phase ?? null, this.stripPhase, f32);
    s.sampleTime = copyInto(s.sampleTime ?? null, this.stripSampleTime, (n) => new Float64Array(n));
    s.beatIndex = copyInto(s.beatIndex ?? null, this.stripBeatIndex, (n) => new Uint32Array(n));
    s.head = this.stripHead;
    s.headTimeS = this.headTimeS;
    s.positionSinceS = this.positionSinceS;
    this.kept.push(s);
  }

  get velocityRange(): { vMin: number; vMax: number } | null {
    return this.acquired && this.stripKind === 'spectral'
      ? spectralRange(effectiveSpectralSettings(this.acquired))
      : null;
  }

  get spectrumColumn(): Float32Array | null {
    return this.lastColumn;
  }

  get spectrumClickWeight(): number | undefined {
    return this.lastClickWeight;
  }

  /**
   * The spectral columns written since the last call, oldest first, as views on the strip, and the column written just
   * before them (null when none), alongside their physical valve-click weights: what the Doppler sound strikes its
   * valve clicks from (`stripClickStrike`), where it follows only the newest column of a frame, one in eight at 480
   * columns and 30 frames/s. None outside a spectral strip. A backlog (the main thread behind) is heard from its newest
   * quarter of the strip, half a second at the default sweep whatever the strip's width: a frame brings about a sixtieth.
   */
  takeNewColumns(): {
    before: Float32Array | null;
    columns: Float32Array[];
    beforeClickWeight: number;
    clickWeights: Float32Array;
  } {
    this.showLive();
    const to = this.stripHead;
    const from = Math.max(this.heardHead, to - Math.floor(this.stripCols / 4));
    this.heardHead = to;
    const data = this.stripSpectral;
    const weights = this.stripClickWeights;
    const columns: Float32Array[] = [];
    if (this.stripKind !== 'spectral' || !data || !weights || from >= to) {
      return { before: null, columns, beforeClickWeight: 0, clickWeights: new Float32Array(0) };
    }
    const view = (head: number): Float32Array => {
      const col = head % this.stripCols;
      return data.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
    };
    const clickWeights = new Float32Array(to - from);
    for (let head = from; head < to; head++) {
      columns.push(view(head));
      clickWeights[head - from] = weights[head % this.stripCols]!;
    }
    const beforeClickWeight = from > 0 ? weights[(from - 1) % this.stripCols]! : 0;
    return { before: from > 0 ? view(from - 1) : null, columns, beforeClickWeight, clickWeights };
  }

  /**
   * The M-mode strip as stored (decision 84): grey levels indexed [sample × columns + column] over `samples` line samples,
   * the cycle phase of each column, the phase bins between the two traced lines it was formed from (1 at full time
   * resolution) and the head (next column to write). Null outside M-mode.
   */
  get mmodeStrip(): {
    samples: number;
    cols: number;
    head: number;
    grey: Uint8ClampedArray;
    phase: Float32Array;
    span: Uint16Array;
    beatIndex: Uint32Array;
    bins: number;
    traced: number;
  } | null {
    if (this.stripKind !== 'm-mode' || !this.stripMmode) return null;
    return {
      samples: this.mmodeSamples,
      cols: this.stripCols,
      head: this.stripHead,
      grey: this.stripMmode,
      phase: this.stripPhase,
      span: this.stripSpan,
      beatIndex: this.stripBeatIndex,
      bins: this.mmode.bins,
      traced: this.mmode.filled,
    };
  }

  /** The spectral strip (SPECTRAL_BINS values per column), the cycle phase each column was sampled at, and the head. */
  get spectralStrip(): {
    data: Float32Array | null;
    display: Float32Array | null;
    clickWeights: Float32Array | null;
    cols: number;
    head: number;
    phase: Float32Array;
    sampleTimeS: Float64Array;
    beatIndex: Uint32Array;
    tablesVersion: Uint32Array;
  } {
    return {
      data: this.stripSpectral,
      display: this.stripDisplay,
      clickWeights: this.stripClickWeights,
      cols: this.stripCols,
      head: this.stripHead,
      phase: this.stripPhase,
      sampleTimeS: this.stripSampleTime,
      beatIndex: this.stripBeatIndex,
      tablesVersion: this.stripTablesVersion,
    };
  }

  /**
   * Synchronize strip calibration, acquisitionId and backing buffers for the upcoming step.
   * Idempotent within a step so `SimulatorCore` can align `historyId` before rendering a fresh
   * 2D polar frame for Anatomical M-Mode.
   */
  syncAcquisition(dt: number, spec: PolarFrameSpec, ctx: StripCtx): void {
    this.showLive();
    const inp = ctx.input;
    const ammSeg =
      inp.modality === 'm-mode' && inp.anatomicalMmode?.enabled
        ? resolveAnatomicalMmodeSegment(inp.anatomicalMmode, spec.depthCm, spec.sectorRad)
        : null;
    const stripDepthCm = ammSeg ? ammSeg.spanCm : spec.depthCm;
    const key = ammSeg
      ? `${stripAcquisitionKey(inp)}|span:${stripDepthCm.toFixed(3)}`
      : stripAcquisitionKey(inp);
    if (key !== this.acquisitionKey || !this.acquired) {
      const next: AcquiredStripCalibration = {
        modality: inp.modality,
        spectral: { ...inp.spectral },
        color: { ...inp.color },
        depthCm: stripDepthCm,
        gateDepthCm: inp.gateDepthCm,
        frequencyMHz: inp.settings.frequencyMHz,
        aliasing: MODALITIES[inp.modality].aliasing,
      };
      const calibration = stripCalibrationKey(inp, next);
      if (this.acquired && this.stripKind !== null && calibration !== null && calibration === this.calibrationKey) {
        this.keepHistoryOnMove(ctx.timeS - dt);
        // the kept columns were stored in the acquired colour convention (sign and baseline wrap), which the strip key
        // leaves out for colour M-mode: the new ones keep it, and the painter applies the live invert and baseline to
        // all alike. Taking the live ones here swapped the flow direction of the kept columns after an invert step.
        // A spectral strip's invert and baseline are in its calibration key, so they are the same on this path
        const prev = this.acquired.color;
        next.color = { ...next.color, invert: prev.invert, baselineShiftMps: prev.baselineShiftMps };
      } else this.reset();
      this.acquisitionKey = key;
      this.acquired = next;
      this.calibrationKey = calibration;
    }
    this.mmodeAnatomical = ammSeg;
    const kind: 'spectral' | 'm-mode' = MODALITIES[inp.modality].strip ?? 'spectral';
    const stripWidth = Math.max(64, inp.display.width);
    const lineSamples = mmodeLineSamples(stripDepthCm);
    const cmm = inp.modality === 'cmm';
    const needMmodeRealloc =
      kind === 'm-mode' &&
      (!this.stripMmode ||
        this.stripMmode.length !== lineSamples * stripWidth ||
        (this.stripCmm !== null) !== cmm ||
        (this.stripCmm !== null && this.stripCmm.length !== spec.samples * stripWidth));
    if (this.stripKind !== kind || this.stripCols !== stripWidth || needMmodeRealloc) {
      this.dropKeptSweeps();
      // other sizes: the spare buffers would never fit again
      this.spareSweeps.length = 0;
      this.acquisitionId++;
      this.headTimeS = undefined;
      this.positionSinceS = undefined;
      this.positionMovePending = false;
      this.stripKind = kind;
      this.velocityRanges = new Float32Array(kind === 'spectral' ? 2 * stripWidth : 0);
      this.cwOrigins = inp.modality === 'cw' || inp.modality === 'pw' ? new Array<Float32Array | undefined>(stripWidth) : [];
      this.stripCols = stripWidth;
      this.stripHead = 0;
      this.heardHead = 0;
      this.stripSpectral =
        kind === 'spectral' ? new Float32Array(SPECTRAL_BINS * stripWidth) : null;
      this.stripDisplay =
        kind === 'spectral' ? new Float32Array(SPECTRAL_BINS * stripWidth).fill(SPECTRAL_DISPLAY_FLOOR) : null;
      this.stripClickWeights = kind === 'spectral' ? new Float32Array(stripWidth) : null;
      this.lastColumn = null;
      this.lastClickWeight = undefined;
      this.stripMmode = kind === 'm-mode' ? new Uint8ClampedArray(lineSamples * stripWidth) : null;
      this.stripCmm = cmm ? new Float32Array(spec.samples * stripWidth).fill(NaN) : null;
      this.stripCmmVar = cmm ? new Float32Array(spec.samples * stripWidth) : null;
      this.stripCmmPow = cmm ? new Float32Array(spec.samples * stripWidth) : null;
      this.timeline.reset();
      this.stripSampleTime = new Float64Array(stripWidth);
      this.stripBeatIndex = new Uint32Array(stripWidth);
      this.stripTablesVersion = new Uint32Array(stripWidth);
      this.stripPhase = new Float32Array(stripWidth);
      this.stripSpan = new Uint16Array(stripWidth);
      this.stripRgba = null;
      this.stripRgbaKey = '';
      this.spectralRgba = null;
      this.spectralRgbaKey = '';
      this.mmodeSamples = lineSamples;
    }
  }

  advance(
    dt: number,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    traceBudgetMs: number,
    ctx: StripCtx,
  ): void {
    this.syncAcquisition(dt, spec, ctx);
    const inp = ctx.input;
    const kind: 'spectral' | 'm-mode' = MODALITIES[inp.modality].strip ?? 'spectral';
    const stripWidth = Math.max(64, inp.display.width);
    const secondsShown = aseSweepDurationS(inp.spectral.sweepSpeedMmPerS, STRIP_MM_WIDTH);
    const cps = stripWidth / secondsShown;
    const cmm = inp.modality === 'cmm';
    if (this.positionMovePending) {
      this.positionMovePending = false;
      this.positionSinceS = this.timeline.nextCellStartS(cps) ?? this.positionSinceS;
    }
    const times = this.timeline.advance(ctx.timeS, dt, cps);
    if (kind === 'm-mode') {
      const tMm = cmm ? performance.now() : 0;
      this.advanceMmode(times, cps, traceBudgetMs, beam, spec, ctx);
      if (cmm) {
        this.cmmColorMs += performance.now() - tMm;
        this.stepTiming.columns += times.length;
      }
      return;
    }
    const theta = Math.max(-spec.sectorRad / 2, Math.min(spec.sectorRad / 2, inp.cursorThetaRad));
    const ct = Math.cos(theta);
    const sn = Math.sin(theta);
    const rayDir = {
      x: beam.forward.x * ct + beam.lateral.x * sn,
      y: beam.forward.y * ct + beam.lateral.y * sn,
      z: beam.forward.z * ct + beam.lateral.z * sn,
    };
    const colDtS = cps > 0 ? 1 / cps : 0;
    for (const timeS of times) {
      const tMoment = performance.now();
      const moment = ctx.moment(timeS);
      this.stepTiming.momentSetupMs += performance.now() - tMoment;
      const phase = moment.phase;
      const col = this.stripHead % this.stripCols;
      const { column: signalColumn, display: signalDisplay, origins, range, clickWeight } = this.spectralCache.sampleColumn(
        beam,
        rayDir,
        spec,
        phase,
        col,
        this.stripHead,
        timeS,
        moment,
        ctx,
        this.flowSample,
        this.tissueSample,
        this.stepTiming,
        colDtS,
      );
      this.velocityRanges.set(range, col * 2);
      if (origins) this.cwOrigins[col] = origins;
      this.stripSpectral!.set(signalColumn, col * SPECTRAL_BINS);
      this.stripDisplay!.set(signalDisplay, col * SPECTRAL_BINS);
      this.stripClickWeights![col] = clickWeight;
      this.lastColumn = signalColumn;
      this.lastClickWeight = clickWeight;
      this.stripPhase[col] = phase;
      this.stripSampleTime[col] = timeS;
      this.stripBeatIndex[col] = moment.beatIndex;
      this.stripTablesVersion[col] = moment.tablesVersion;
      this.headTimeS = timeS;
      this.stripHead++;
      if (this.stripHead % this.stripCols === 0) this.keepSweep();
      if (this.spectralRgba && this.spectralRowMap) {
        const tPaint = performance.now();
        paintSpectralStripColumn(
          col,
          this.spectralRgba,
          this.spectralRowMap,
          this.stripDisplay!,
          this.stripCols,
          this.lastSpectralReject,
          this.lastSpectralYbRel,
          this.lastTintMap,
          this.lastSpectralGain,
        );
        this.stepTiming.stripRasterMs += performance.now() - tPaint;
      }
    }
  }

  /**
   * M-mode columns of this step (decision 84): every column that is due is drawn at its own instant.
   * Lines are traced per phase bin for this probe pose, cursor and imaging settings, as many as the
   * step's budget allows; a column is formed from the traced lines on each side of its instant.
   */
  private advanceMmode(
    times: readonly number[],
    cps: number,
    traceBudgetMs: number,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    ctx: StripCtx,
  ): void {
    const n = times.length;
    if (n <= 0) return;
    const inp = ctx.input;
    const theta = Math.max(-spec.sectorRad / 2, Math.min(spec.sectorRad / 2, inp.cursorThetaRad));
    const cmm = inp.modality === 'cmm';
    const amm = this.mmodeAnatomical;
    // Size phase bins from the case's nominal RR rather than beat-to-beat RR so AF variability never
    // flips bin count between 128 and 256 and wipes the cache on R-waves.
    const nominalRrS = 60 / Math.max(20, ctx.caseDef.rhythm.heartRateBpm);
    const bins = mmodePhaseBins(cps, nominalRrS);
    const ph = ctx.physics();
    const v3 = (v: { x: number; y: number; z: number }): string =>
      `${v.x.toFixed(6)},${v.y.toFixed(6)},${v.z.toFixed(6)}`;
    // Omit ctx.tablesVersion from the cache key: per-bin versioning incrementally refreshes bins on
    // each AF / free-breathing beat without clearing existing bins and causing half-cycle spans.
    const expectedFrameKey = amm
      ? polarFrameMatchKey(beam, spec, ph, inp.anatomy ?? 'analytic', ctx.modelVersion)
      : '';
    const polarMatched =
      Boolean(ctx.polarFrame && ctx.polarFrame.transmission.length > 0) &&
      (ctx.polarFrameKey === undefined || ctx.polarFrameKey === expectedFrameKey);
    const polarForAmm = polarMatched ? ctx.polarFrame! : null;
    const cursorKey = amm
      ? `amm:${amm.p0.xCm.toFixed(3)},${amm.p0.yCm.toFixed(3)},${amm.p1.xCm.toFixed(3)},${amm.p1.yCm.toFixed(3)}:${polarMatched ? 1 : 0}`
      : theta.toFixed(6);
    const key = [
      v3(beam.origin),
      v3(beam.forward),
      v3(beam.lateral),
      v3(beam.normal),
      beam.contact.toFixed(4),
      cursorKey,
      spec.lines,
      spec.samples,
      spec.depthCm,
      spec.sectorRad.toFixed(6),
      spec.focusCm,
      this.mmodeSamples,
      ph.frequencyMHz,
      ph.harmonics,
      ph.clutterLevel.toFixed(4),
      ph.windowAttenuation.toFixed(4),
      (ph.beamWidth ?? 0).toFixed(4),
      cmm,
      inp.anatomy ?? 'analytic',
      ctx.modelVersion,
    ].join('|');
    if (this.mmode.key !== key || this.mmode.bins !== bins) this.mmode.reset(key, bins);
    const phases = new Float64Array(n);
    const beatIndices = new Uint32Array(n);
    const tablesVersions = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      const m = ctx.moment(times[i]!);
      phases[i] = m.phase;
      beatIndices[i] = m.beatIndex;
      tablesVersions[i] = m.tablesVersion;
    }
    const budgetTraces =
      this.mmode.traceMs > 0 ? Math.max(1, Math.floor(traceBudgetMs / this.mmode.traceMs)) : 4;
    // During true cold-start (first ticks after cache reset), trace up to 4 missing bins per tick
    // so Beat-1 never stalls at 1 bin/tick while still bounding total wall-clock work per step.
    let coldMin = 0;
    if (this.mmode.traceMs < 0) {
      coldMin = 4;
    } else if (this.mmode.filled < 16 && budgetTraces < 4) {
      const seen = new Set<number>();
      for (let i = 0; i < n; i++) {
        const b0 = Math.floor((((phases[i]! % 1) + 1) % 1) * bins);
        for (const b of [b0, (b0 + 1) % bins]) {
          if (seen.has(b)) continue;
          seen.add(b);
          if (!this.mmode.get(b)) coldMin++;
        }
      }
      if (coldMin > 4) coldMin = 4;
    }
    const maxTraces = Math.max(budgetTraces, coldMin);
    const loopStart = performance.now();
    const maxLoopMs = Math.max(traceBudgetMs, 16);
    let tracedThisTick = 0;
    for (const b of binsToTrace(this.mmode, phases, maxTraces, ctx.tablesVersion, tablesVersions)) {
      const elapsed = performance.now() - loopStart;
      if (tracedThisTick >= Math.max(1, coldMin) && elapsed >= maxLoopMs) break;
      if (Number.isFinite(traceBudgetMs) && tracedThisTick > 0 && elapsed >= 120) break;
      const t0 = performance.now();
      this.mmode.set(
        b,
        this.traceMmodeLine(beam, spec, b, theta, cmm, ctx, polarForAmm),
        ctx.tablesVersion,
      );
      this.mmode.measure(performance.now() - t0);
      tracedThisTick++;
    }
    const pulses = mmodePulsesPerColumn(cps);
    for (let i = 0; i < n; i++) {
      const src =
        columnSource(this.mmode, phases[i]!, bins >> 2, tablesVersions[i]!) ??
        columnSource(this.mmode, phases[i]!, bins >> 1, tablesVersions[i]!);
      const col = this.stripHead % this.stripCols;
      if (src) {
        this.currentMmodeTimeS = times[i]!;
        this.writeMmodeColumn(col, src, phases[i]!, pulses, spec, ctx);
        this.stripSampleTime[col] = times[i]!;
        this.stripBeatIndex[col] = beatIndices[i]!;
        this.stripTablesVersion[col] = tablesVersions[i]!;
      } else this.blankMmodeColumn(col);
      this.headTimeS = times[i]!;
      this.stripHead++;
      if (this.stripHead % this.stripCols === 0) this.keepSweep();
    }
  }

  /**
   * A due column with no traced line yet (the line cache refilling after a cursor or probe move) is written black, with no
   * instant: skipping it left the column a sweep old under the head, with its old instant.
   */
  private blankMmodeColumn(col: number): void {
    const cols = this.stripCols;
    const strip = this.stripMmode!;
    for (let s = 0; s < this.mmodeSamples; s++) strip[s * cols + col] = 0;
    if (this.stripCmm) for (let s = 0, n = this.stripCmm.length / cols; s < n; s++) this.stripCmm[s * cols + col] = NaN;
    if (this.stripCmmVar) for (let s = 0, n = this.stripCmmVar.length / cols; s < n; s++) this.stripCmmVar[s * cols + col] = 0;
    if (this.stripCmmPow) for (let s = 0, n = this.stripCmmPow.length / cols; s < n; s++) this.stripCmmPow[s * cols + col] = 0;
    this.stripSampleTime[col] = 0;
    this.stripBeatIndex[col] = 0;
    this.stripTablesVersion[col] = 0;
    this.stripSpan[col] = 0;
    if (this.stripRgba && this.rowMap) {
      const o = this.rowMap.rows;
      for (let y = 0; y < o; y++) {
        const k = (y * cols + col) * 4;
        this.stripRgba[k] = this.stripRgba[k + 1] = this.stripRgba[k + 2] = 0;
        this.stripRgba[k + 3] = 255;
      }
    }
  }

  /** Trace the M-mode line at `phase`: the fine line envelope and, in colour M-mode, the axial flow velocity. */
  private traceMmodeLine(
    beam: BeamFrame,
    spec: PolarFrameSpec,
    bin: number,
    theta: number,
    cmm: boolean,
    ctx: StripCtx,
    polarForAmm: PolarFrame | null,
  ): MmodeLine {
    const phase = bin / this.mmode.bins;
    const S = this.mmodeSamples;
    if (this.lineAmp.length !== S) {
      this.lineAmp = new Float32Array(S);
      this.lineSt = new Uint8Array(S);
      this.lineTr = new Float32Array(S);
      this.lineTi = new Uint8Array(S);
    }
    // Cache fills may visit phases in any order. A closed beat samples its
    // material residual at the requested knot, independent of fill timing.
    const phaseScene = ctx.scene(phase);
    const scene = { ...phaseScene, physics: { ...phaseScene.physics, closedBeat: true } };
    const amm = !cmm ? this.mmodeAnatomical : null;
    if (amm) {
      ctx.procedural.renderAnatomicalMmodeLine(
        scene,
        beam,
        spec,
        S,
        amm.p0,
        amm.p1,
        bin,
        polarForAmm,
        this.lineAmp,
        this.lineSt,
        this.lineTr,
        this.lineTi,
      );
    } else {
      ctx.procedural.renderMmodeLine(
        scene,
        beam,
        spec,
        S,
        theta,
        bin,
        this.lineAmp,
        this.lineSt,
        this.lineTr,
        this.lineTi,
      );
    }
    const cmmData = cmm
      ? sampleCmmLineVelocity(
          beam,
          spec,
          phase,
          theta,
          scene,
          S,
          this.lineSt,
          this.lineTr,
          this.lineTi,
          ctx,
          this.flowSample,
        )
      : null;
    // the colour M-mode line keeps its power headroom: the console's power is applied per column (writeCmmColumn)
    const line: CmmLine = {
      amp: this.lineAmp.slice(),
      velocity: cmmData ? cmmData.velocity : null,
      sigmaV: cmmData ? cmmData.sigmaV : null,
      relTrans: cmmData ? cmmData.relTrans : null,
      powerHeadroom: cmmData ? cmmData.powerHeadroom : null,
      wallVelocity: cmmData ? cmmData.wallVelocity : null,
      tissue: cmmData ? cmmData.tissue : null,
      shadowGated: cmmData ? true : undefined,
    };
    return line;
  }

  private fillAmmSampleDepths(amm: ResolvedAnatomicalMmode, samples: number): Float64Array {
    if (this.ammSampleDepths.length !== samples) this.ammSampleDepths = new Float64Array(samples);
    const { p0, p1 } = amm;
    for (let s = 0; s < samples; s++) {
      const frac = (s + 0.5) / samples;
      const x = p0.xCm + (p1.xCm - p0.xCm) * frac;
      const y = p0.yCm + (p1.yCm - p0.yCm) * frac;
      this.ammSampleDepths[s] = Math.hypot(x, y);
    }
    return this.ammSampleDepths;
  }

  /** Form an M-mode column from its traced lines, pass it through the console and store it. */
  private writeMmodeColumn(
    col: number,
    src: ColumnSource,
    phase: number,
    pulses: number,
    spec: PolarFrameSpec,
    ctx: StripCtx,
  ): void {
    const inp = ctx.input;
    const S = this.mmodeSamples;
    if (this.mmodeColumn.length !== S) {
      this.mmodeColumn = new Float32Array(S);
      this.mmodeGrey = new Uint8ClampedArray(S);
    }
    const amm = this.mmodeAnatomical;
    const stripDepthCm = amm ? amm.spanCm : spec.depthCm;
    if (
      !this.mmodeFrame ||
      this.mmodeFrame.spec.samples !== S ||
      this.mmodeFrame.spec.depthCm !== stripDepthCm
    ) {
      this.mmodeFrame = {
        spec: { ...spec, lines: 1, samples: S, depthCm: stripDepthCm },
        amplitude: this.mmodeColumn,
        structure: new Uint8Array(S),
        transmission: new Float32Array(S),
        tissue: new Uint8Array(S),
        segment: new Uint8Array(S),
      };
    }
    const a = src.lo.amp,
      b = src.hi.amp,
      t = src.t;
    const column = this.mmodeColumn;
    for (let s = 0; s < S; s++) column[s] = a[s]! + (b[s]! - a[s]!) * t;
    let compensationOverride: Float64Array | undefined;
    let ammDepths: Float64Array | undefined;
    if (amm) {
      // Pass true-depth console compensation + TGC at each AMM sample's physical transducer range rBeam
      // directly into applyConsole so BOTH echo and receiver noise share the same true-depth amplification.
      ammDepths = this.fillAmmSampleDepths(amm, S);
      if (this.ammCompTrue.length !== S) this.ammCompTrue = new Float64Array(S);
      consoleCompensationAtDepths(inp.settings, ammDepths, S, this.ammCompTrue);
      compensationOverride = this.ammCompTrue;
    }
    if (!this.stripCmm) {
      applyMmodeColumnDecorrelation(
        column,
        S,
        stripDepthCm,
        this.currentMmodeTimeS,
        ctx.caseDef.seed,
        ammDepths,
      );
    }
    const st = this.mmodeConsole;
    st.seed = (ctx.caseDef.seed + this.stripHead) | 0;
    st.frameIndex = 0;
    st.prev = null;
    applyConsole(this.mmodeFrame, inp.settings, st, this.mmodeGrey, NO_ARTIFACTS, {
      noisePulses: pulses,
      edgeStep: S / spec.samples,
      ...(compensationOverride ? { compensationOverride } : {}),
    });
    const cols = this.stripCols;
    const strip = this.stripMmode!;
    const grey = this.mmodeGrey;
    for (let s = 0; s < S; s++) strip[s * cols + col] = grey[s]!;
    this.mmodeGreyAcq = inp.settings;
    this.mmodeGreyAmm = amm;
    const effColor = this.acquired ? effectiveColorSettings(this.acquired) : inp.color;
    // the colour from the nearer of the two traced lines, through the full 8-pulse Kasai estimator
    if (this.stripCmm)
      writeCmmColumn(
        t < 0.5 ? src.lo : src.hi,
        spec.samples,
        effColor,
        this.stripHead,
        { realization: this.acquisitionId, seed: ctx.caseDef.seed },
        col,
        cols,
        this.stripCmm,
        this.stripCmmVar,
        this.stripCmmPow,
        // the live power is the strip's: a power change restarts it (stripAcquisitionKey)
        colorSignalPowerGain(inp),
      );
    this.stripPhase[col] = phase;
    this.stripSpan[col] = Math.min(65535, src.span);
    if (this.stripRgba && this.rowMap) {
      const displayColor = this.stripCmm
        ? resolveFrozenColorSettings(effColor, inp.color)
        : effColor;
      paintMmodeStripColumn(
        col,
        this.stripRgba,
        this.rowMap,
        strip,
        cols,
        S,
        this.lastTintMap,
        this.stripCmm,
        displayColor,
        this.stripCmmVar,
        this.stripCmmPow,
      );
    }
  }

  /** Structures at the Doppler/M-mode cursor and the beam–flow angle at the PW/TDI gate. */
  gateInfo(
    beam: BeamFrame,
    spec: PolarFrameSpec,
    phase: number,
    structure: Uint8Array,
    ctx: StripCtx,
  ): GateInfo {
    const t0 = performance.now();
    const info = computeGateInfo(
      beam,
      spec,
      phase,
      structure,
      ctx,
      this.gateFlow,
      this.flowSample,
      this.tissueSample,
    );
    this.stepTiming.gateInfoMs += performance.now() - t0;
    return info;
  }

  /** Answer an on-demand request (auto-trace between two columns or auto-trace of the newest complete systolic beat). */
  request(req: SimRequest, phaseMarks?: PhaseMarks, annulus?: AnnularDepthAt): SimResponse | null {
    // the sweep on screen: frozen on a kept sweep, the auto-trace and auto-measures read that one
    const v = this.view();
    return handleStripRequest(
      {
        stripKind: this.stripKind,
        acquired: this.acquired,
        stripSpectral: v.spectral,
        stripDisplay: v.display,
        cwOrigins: v.cwOrigins,
        velocityRanges: v.velocityRanges,
        stripMmode: v.mmode,
        mmodeSamples: this.mmodeSamples,
        stripCols: this.stripCols,
        displayCols: this.displayCols,
        stripHead: v.head,
        stripPhase: v.phase,
        stripBeatIndex: v.beatIndex,
        stripSampleTime: v.sampleTime,
        anatomical: this.isAnatomical,
      },
      req,
      phaseMarks,
      annulus,
    );
  }

  /**
   * The LUT re-displaying the frozen M-mode strip at the grey settings `now` (`frozenGreyRemap` on the line's samples), and
   * its key for the strip layout; 'none' and null live or when nothing changed. Kept here: the remap's own one-entry
   * cache would be evicted by the sector's at each frozen composite. Against the strip acquired live at the new setting
   * (PLAX, high tier, same noise) the remapped one reads within a mean 0.34 grey at +12 dB (43.6 unremapped), 0.29 at
   * −12 dB (35.0), 0.50 at DR 50 (12.4) and 0.24 with a TGC curve (15.3), ≤ 1.3 % of the cells more than 3 grey off;
   * on screen (PLAX, medium, 480×400) the strip mean at +12 dB reads 121.1 against 121.2 live (78.8 unremapped).
   */
  private mmodeGreyRemap(now: AcquisitionSettings | undefined): { key: string; lut: Uint8Array | null } {
    const acq = this.mmodeGreyAcq;
    const frame = this.mmodeFrame;
    if (!now || !acq || !frame) return NO_GREY_REMAP;
    const sig = (s: AcquisitionSettings) => `${s.gainDb}|${s.dynamicRangeDb}|${s.grayMap}|${s.tgcDb.join(',')}`;
    const { samples, depthCm, focusCm } = frame.spec;
    const acqKey = `${sig(acq)}|${acq.frequencyMHz}|${acq.depthCompensationDbPerCmMHz}`;
    const amm = this.mmodeGreyAmm ?? this.mmodeAnatomical;
    const ammKey = amm
      ? `|amm:${amm.p0.xCm.toFixed(3)},${amm.p0.yCm.toFixed(3)},${amm.p1.xCm.toFixed(3)},${amm.p1.yCm.toFixed(3)}`
      : '';
    const cacheKey = `${acqKey}>${sig(now)}|${samples}|${depthCm}|${focusCm}${ammKey}`;
    if (this.mmodeGreyLut?.cacheKey !== cacheKey) {
      const depths = amm ? this.fillAmmSampleDepths(amm, samples) : undefined;
      const lut = frozenGreyRemap(acq, now, frame.spec, depths, ammKey || undefined);
      this.mmodeGreyLut = { cacheKey, key: lut ? cacheKey : 'none', lut };
    }
    return this.mmodeGreyLut;
  }

  /** `frozenNow`: the console settings now, given only over a frozen strip, whose M-mode grey is re-displayed at them. */
  drawStrip(
    rgba: Uint8ClampedArray,
    W: number,
    H: number,
    sectorH: number,
    tintMap?: TintMapId,
    liveColor?: ColorSettings,
    liveSpectral?: SpectralSettings,
    frozenNow?: AcquisitionSettings,
  ): StripInfo {
    const acquired = this.acquired;
    this.displayCols = W;
    const stripTint = resolveStripTint(
      liveSpectral?.stripTintMap ?? acquired?.spectral.stripTintMap,
      tintMap,
    );
    this.lastTintMap = stripTint;
    const y0 = sectorH + 2;
    const h = H - y0 - 4;
    const cols = this.stripCols;
    const secondsShown = aseSweepDurationS(
      this.acquired?.spectral.sweepSpeedMmPerS ?? 50,
      STRIP_MM_WIDTH,
    );
    const spc = cols ? secondsShown / W : 0;
    const kind = this.stripKind;
    const v = this.view();
    const head = Math.floor(((v.head % Math.max(1, cols)) / Math.max(1, cols)) * W);
    if (kind === 'm-mode' && v.mmode && acquired && h > 0) {
      const effColor = effectiveColorSettings(acquired);
      const displayColor =
        this.stripCmm && liveColor ? resolveFrozenColorSettings(effColor, liveColor) : effColor;
      const cmmLayout = this.stripCmm
        ? `|${displayColor.palette ?? 'vivid'}|${displayColor.showVariance ? 1 : 0}|${displayColor.baselineShiftMps}|${displayColor.flipSign ? 1 : 0}`
        : '';
      const grey = this.mmodeGreyRemap(frozenNow);
      const layout = `${cols}x${h}|${this.mmodeSamples}|${stripTint ?? 'gray'}${cmmLayout}|${grey.key}`;
      if (this.stripRgbaKey !== layout || !this.stripRgba) {
        this.stripRgba = new Uint8ClampedArray(cols * h * 4);
        this.rowMap = buildRowMap(h, this.mmodeSamples);
        this.stripRgbaKey = layout;
        for (let c = 0; c < cols; c++) {
          paintMmodeStripColumn(
            c,
            this.stripRgba,
            this.rowMap,
            v.mmode,
            cols,
            this.mmodeSamples,
            stripTint,
            this.stripCmm,
            displayColor,
            this.stripCmmVar,
            this.stripCmmPow,
            // the columns not yet written stay black: a black byte reads 22 at +12 dB
            c < v.head ? grey.lut : null,
          );
        }
      }
      if (cols === W) rgba.set(this.stripRgba, y0 * W * 4);
      else {
        for (let y = 0; y < h; y++)
          for (let x = 0; x < W; x++) {
            const src = (y * cols + Math.floor((x * cols) / W)) * 4;
            const dst = ((y0 + y) * W + x) * 4;
            for (let c = 0; c < 4; c++) rgba[dst + c] = this.stripRgba[src + c]!;
          }
      }
      drawSweepMarker(rgba, W, y0, h, head);
      return {
        x: 0,
        y: y0,
        width: W,
        height: h,
        secondsPerColumn: spc,
        acquisitionId: this.acquisitionId,
        headTimeS: v.headTimeS,
        headColumn: head,
        columns: W,
        sweepSpeedMmPerS: acquired.spectral.sweepSpeedMmPerS,
        positionSinceS: v.positionSinceS,
        topValue: 0,
        bottomValue: acquired.depthCm,
        kind: 'm-mode',
        ...(this.mmodeAnatomical
          ? {
              anatomical: true,
              anatomicalAngleDeg: Math.round(this.mmodeAnatomical.angleDeg),
            }
          : {}),
      };
    }
    if (kind === 'spectral' && v.display && acquired) {
      const tRaster = performance.now();
      const effectiveSpectral = effectiveSpectralSettings(acquired);
      const reject = Math.max(
        0,
        Math.min(0.6, liveSpectral?.reject ?? effectiveSpectral.reject ?? 0),
      );
      // the gain post-processes the strip as the reject does, live and frozen (the stored display is at 0 dB)
      const gainDb = liveSpectral?.gainDb ?? effectiveSpectral.gainDb;
      const { vMin, vMax } = spectralRange(effectiveSpectral);
      if (cols === W && h > 0) {
        const ybAbs = y0 + Math.round((vMax / (vMax - vMin)) * h);
        const ybRel = ybAbs >= y0 && ybAbs < Math.min(H, y0 + h) ? ybAbs - y0 : -1;
        const layout = `${cols}x${h}|${stripTint ?? 'gray'}|${reject.toFixed(4)}|${gainDb}|${ybRel}`;
        if (this.spectralRgbaKey !== layout || !this.spectralRgba) {
          this.spectralRgba = new Uint8ClampedArray(cols * h * 4);
          if (!this.spectralRowMap || this.spectralRowMap.rows !== h) {
            this.spectralRowMap = buildSpectralRowMap(h);
          }
          this.spectralRgbaKey = layout;
          this.lastSpectralReject = reject;
          this.lastSpectralGain = gainDb;
          this.lastSpectralYbRel = ybRel;
          for (let c = 0; c < cols; c++) {
            paintSpectralStripColumn(
              c,
              this.spectralRgba,
              this.spectralRowMap,
              v.display,
              cols,
              reject,
              ybRel,
              stripTint,
              gainDb,
            );
          }
        }
        rgba.set(this.spectralRgba, y0 * W * 4);
      } else {
        renderSpectralStripRgba(
          rgba,
          W,
          H,
          y0,
          h,
          v.display,
          cols,
          effectiveSpectral,
          stripTint,
          v.head % Math.max(1, cols),
          reject,
          gainDb,
        );
      }
      drawSweepMarker(rgba, W, y0, h, head);
      this.stepTiming.stripRasterMs += performance.now() - tRaster;
      const hprf = acquired.modality === 'pw' && Boolean(acquired.spectral.hprf);
      const pulsedTiming = acquired.aliasing
        ? depthLimitedPulsedAcquisition(
            acquired.gateDepthCm,
            acquired.spectral.gateLengthCm,
            acquired.frequencyMHz,
            acquired.spectral.scaleMps,
            undefined,
            hprf,
          )
        : null;
      return {
        x: 0,
        y: y0,
        width: W,
        height: h,
        secondsPerColumn: spc,
        acquisitionId: this.acquisitionId,
        headTimeS: v.headTimeS,
        headColumn: head,
        columns: W,
        sweepSpeedMmPerS: acquired.spectral.sweepSpeedMmPerS,
        wallFilterMps: acquired.spectral.wallFilterMps,
        frequencyMHz: acquired.frequencyMHz,
        prfHz: pulsedTiming?.prfHz,
        maxPrfHz: pulsedTiming?.maxPrfHz,
        nyquistMps: pulsedTiming?.effectiveScaleMps,
        gateDepthCm: acquired.aliasing ? acquired.gateDepthCm : undefined,
        aliasing: acquired.aliasing,
        hprfActive: pulsedTiming?.hprfActive,
        positionSinceS: v.positionSinceS,
        estimatorIntervalS: secondsShown / cols,
        topValue: vMax,
        bottomValue: vMin,
        kind: 'spectral',
      };
    }
    return {
      x: 0,
      y: y0,
      width: W,
      height: h,
      secondsPerColumn: spc,
      headColumn: 0,
      columns: 0,
      topValue: 0,
      bottomValue: 0,
      kind: null,
    };
  }
}
