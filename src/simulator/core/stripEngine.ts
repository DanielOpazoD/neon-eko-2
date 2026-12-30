import type { AnnularDepthAt } from '@/simulator/measurements/tapseCine';
import type { CaseDefinition } from '@/cases/schema';
import { aseSweepDurationS } from '@/clinical/formulas';
import { latticeNoise3, sceneLattice } from '@/core/noise';
import { dot } from '@/core/vec3';
import { aorticFlutterPeriodS, aorticStiffness } from '@/simulator/anatomy/aorticValve';
import { arFlutterCycles } from '@/simulator/anatomy/mitralValve';
import type { HeartModel } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type { FlowFieldParams, FlowSample } from '@/simulator/doppler/flow-primitives/flowField';
import {
  envelopeNoiseCeiling,
  isClickColumn,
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
import { valveClickSignal } from '@/simulator/doppler/spectral/valveClicks';
import type { BeamFrame } from '@/simulator/probe/pose';
import { clampCursorTheta, clampGateDepth } from '@/simulator/renderer/beamGeometry';
import { MODALITIES } from '@/simulator/renderer/modality';
import { MMODE_DRIFT_PULSES } from '@/simulator/renderer/pulseTiming';
import { APICAL_BEAM_COS } from '@/simulator/renderer/procedural/mmodeBeam';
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
  buildRowMap,
  MmodePulseCache,
  MMODE_PRF_HZ,
  MMODE_MAX_BRACKET_S,
  mmodeMotionCm,
  mmodeMotionLimitCm,
  mmodeLineSamples,
  mmodePhaseBins,
  mmodePulsesPerColumn,
  type ColumnSource,
  type MmodeLine,
  type RowMap,
} from './mmodeStrip';
import type {
  GateInfo,
  PhaseMarks,
  SimInput,
  SimRequest,
  SimResponse,
  SpectrumAudioClick,
  StripEvidence,
  StripInfo,
} from './protocol';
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
  shadeCwScale,
  shadeStripScale,
  paintMmodeStripColumn,
  paintSpectralStripColumn,
  renderSpectralStripRgba,
  type SpectralRowMap,
} from './strip/stripPainter';
import { handleStripRequest } from './strip/stripRequestHandler';
import { findSpectralBeatSpans } from './strip/stripBeatSpans';
import { computePhaseMarks } from './beatChaining';
import { pulmonaryVeinPeaks } from '@/simulator/doppler/flow-primitives/jetProfiles';
import { StripTimeGrid } from './stripTimeGrid';
import type { CineFrame } from './cineBuffer';
import type { StripCoverage } from './stripCineBound';
import {
  CW_RECEIVE_RANGE_CM,
  patientModelKey,
  probeKey,
  resolveFrozenColorSettings,
  stripAcquisitionKey,
  stripSettingsKey,
} from './acquisitionKeys';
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
  polarAcquisition?: CineFrame;
  moment(timeS: number): {
    phase: number;
    rrS?: number;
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
  const fixed = stripSettingsKey({ ...inp, cursorThetaRad: 0, gateDepthCm: 0, anatomicalMmode: undefined });
  if (kind === 'm-mode') {
    const ammCal =
      inp.modality === 'm-mode' && inp.anatomicalMmode?.enabled
        ? `|amm:${acquired.depthCm.toFixed(2)}`
        : '';
    return `${fixed}${ammCal}`;
  }
  if (kind !== 'spectral') return null;
  const eff = effectiveSpectralSettings(acquired);
  // CW signal power can vary with 2D depth under Track 3 / TI budgets at reduced power and depends on the real focus depth.
  const cwSignal = inp.modality === 'cw' ? dopplerSignalPowerGain(inp) : 1;
  return `${fixed}|${eff.scaleMps}|${eff.baselineShiftMps}${cwSignal !== 1 ? `|signal${cwSignal}` : ''}`;
}

/**
 * Deterministic pose/spec/physics key identifying the 2D polar frame used by Anatomical M-Mode
 * for O(1) two-way shadowing & lung-curtain lookup. Shared by `SimulatorCore` and `StripEngine`
 * to ensure shadowing and strip lines share the same unrounded geometry and physics.
 */
export function polarFrameMatchKey(
  beam: BeamFrame,
  spec: PolarFrameSpec,
  physics: ScenePhysics,
  anatomy: string,
  modelVersion: number,
): string {
  const v3 = (v: { x: number; y: number; z: number }): string =>
    `${v.x},${v.y},${v.z}`;
  return [
    v3(beam.origin),
    v3(beam.forward),
    v3(beam.lateral),
    v3(beam.normal),
    beam.contact,
    spec.lines,
    spec.samples,
    spec.depthCm,
    spec.sectorRad,
    spec.elevationSamples,
    spec.focusCm,
    physics.frequencyMHz,
    physics.harmonics,
    physics.windowAttenuation,
    physics.seed,
    physics.beamWidth,
    physics.sideLobe,
    physics.spatialCompound,
    physics.scatterElevationScale,
    physics.clutterLevel,
    physics.secLa,
    physics.secLv,
    anatomy,
    modelVersion,
  ].join('|');
}

const NO_GREY_REMAP = { key: 'none', lut: null } as const;

/**
 * Continuous-time, axially-bandlimited micro-decorrelation for M-mode envelope columns (`writeMmodeColumn`).
 *
 * Repeating anatomy and fixed scatterers leave bright static/slow near-field
 * walls (0.5–7 cm) with rigid horizontal "Venetian-blind" stripes because additive thermal receiver noise
 * (~NOISE_FLOOR) sits 40–60 dB below tissue echoes. This unit-mean log-normal modulation uses two
 * phase-staggered continuous-time lattice octaves (half-cell offset on `tFast` / `tSlow` to cancel
 * smoothstep variance ripple), sampled along the monotonic strip coordinate `sCm` (~1.5 mm axial scale)
 * so horizontal Anatomical M-Mode never forms mirror-symmetric slabs, gated smoothly above `NOISE_FLOOR`
 * so dark blood cavities stay untouched. Keep a residual at depth in addition to the material shear
 * in mmodeScatter. Taper in physical transducer radius so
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
  codaStart = samples,
): void {
  if (!(strength > 0)) return;
  const dr = depthCm / Math.max(1, samples);
  const lat0 = sceneLattice(seed, 0);
  const lat1 = sceneLattice(seed, 1);
  const knee2 = 2.5 * NOISE_FLOOR * (2.5 * NOISE_FLOOR);
  // The fast envelope decorrelates over a quarter of the thoracic
  // scatterer cycle. Both lattice axes advance in time, independent of sweep speed.
  const tSlow = timeS * 3.8;
  const tFast = timeS * (4 * MMODE_PRF_HZ / MMODE_DRIFT_PULSES);
  for (let s = 0; s < samples; s++) {
    const sig = column[s]!;
    if (!(sig > 0)) continue;
    const sCm = (s + 0.5) * dr;
    const r = depthsCm ? depthsCm[s]! : sCm;
    const uFar = Math.max(0, Math.min(1, (r - 6.5) / 3.0));
    const farBlend = uFar * uFar * (3 - 2 * uFar);
    // Beyond the pleura successive multipath returns lose coherence
    // even when deep tissue echoes would remain phase locked.
    const coda = Math.min(1, Math.max(0, (s - codaStart) * dr / 0.3));
    const sigmaLn = (0.17 * (1 - farBlend) + (0.055 + 0.25 * coda) * farBlend) * strength;
    const s2 = sig * sig;
    const effSig = sigmaLn * (s2 / (s2 + knee2));
    if (effSig > 1e-4) {
      const rz = sCm * 6.5;
      const g =
        (latticeNoise3(rz, tSlow, tFast, lat0) +
          latticeNoise3(rz * 1.137 + 19.3, tSlow + 7.5, tFast + 11.5, lat1) -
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
  marksByBeat: Record<number, PhaseMarks>;
  spectral: Float32Array | null;
  display: Float32Array | null;
  clickWeights: Float32Array | null;
  clickDirs: Float32Array | null;
  mmode: Uint8ClampedArray | null;
  structures: Uint8Array | null;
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

function copyInto<T extends Float32Array | Float64Array | Uint32Array | Uint8ClampedArray | Uint8Array>(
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
 * M-mode uses physical acquisition instants and motion-limited interpolation.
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
  /** Physical valve-click directions (`valveClickSignal().direction`, -1..+1; 0 in TDI) per spectral column. */
  private stripClickDirs: Float32Array | null = null;
  /** Last spectral column duration (s) (`1 / columnsPerSecond`) for sub-frame audio batch timing. */
  private lastColumnDtS = 0;
  private clickPtsScratch: number[] = [];
  /** colour M-mode: aliased axial velocity per (sample, column), NaN where no flow */
  private stripCmm: Float32Array | null = null;
  private stripCmmVar: Float32Array | null = null;
  private stripCmmPow: Float32Array | null = null;
  private stripCmmTissue: Uint8Array | null = null;
  private stripStructures: Uint8Array | null = null;
  private stripMmode: Uint8ClampedArray | null = null;
  private stripCols = 0;
  private stripHead = 0;
  /** The strip head when the sound last took its new columns (`takeNewColumns`). */
  private heardHead = 0;
  private acquisitionId = 0;
  private headTimeS: number | undefined;
  private timeline = new StripTimeGrid();
  private stripSampleTime = new Float64Array(0);
  private marksByBeat: Record<number, PhaseMarks> = {};
  private pulmonarySReversed = false;
  private stripBeatIndex = new Uint32Array(0);
  private stripTablesVersion = new Uint32Array(0);
  private lastColumn: Float32Array | null = null;
  private lastClickWeight: number | undefined = undefined;
  private stripKind: 'spectral' | 'm-mode' | null = null;
  private acquisitionKey = '';
  /** Calibration belongs to the stored signal, never to pending console input. */
  private acquired: (AcquiredStripCalibration & { cursorThetaRad: number }) | null = null;
  private calibrationKey: string | null = null;
  /** Strip time the probe, cursor or gate took its position, when older columns remain visible. */
  private positionSinceS: number | undefined;
  private positionMovePending = false;
  private displayCols = 0;
  private lineAmp = new Float32Array(0);
  private lineSt = new Uint8Array(0);
  private lineTr = new Float32Array(0);
  private lineT11 = new Float32Array(0);
  private lineTi = new Uint8Array(0);
  /** Live M-mode holds only the last, physically time-stamped pulse. */
  private mmode = new MmodePulseCache();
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
  private mmodeGreyPulses = 0;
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
    this.mmodeGreyPulses = 0;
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
   * Only the probe, cursor or gate moved, on the same axis: the strip keeps its columns on screen and the sweep goes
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
    this.stripPhase.fill(NaN);
    this.stripBeatIndex.fill(0);
    this.stripStructures?.fill(0);
    this.velocityRanges.fill(0);
    this.cwOrigins.fill(undefined);
    this.stripClickWeights?.fill(0);
    this.stripClickDirs?.fill(0);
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
      clickDirs: this.stripClickDirs,
      mmode: this.stripMmode,
      structures: this.stripStructures,
      marksByBeat: this.marksByBeat,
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

  /** Grade on the same sweep as the painter, including when reviewing an older beat. */
  frozenEvidence(): StripEvidence | undefined {
    const v = this.view();
    const n = v.phase.length;
    if (!n || !this.acquired || (!v.structures && !v.spectral)) return undefined;
    const phase = v.phase.slice();
    if (v.head < n) phase.fill(NaN, v.head); // unwritten columns have no cardiac phase
    const samples = v.structures?.slice() ?? new Uint8Array(n * SPECTRAL_BINS);
    if (v.spectral) {
      const settings = effectiveSpectralSettings(this.acquired);
      const floor = 1.25 * envelopeNoiseCeiling(settings);
      for (let c = 0; c < Math.min(n, v.head); c++) {
        if (!v.sampleTime[c]) continue;
        const off = c * SPECTRAL_BINS;
        const column = v.spectral.subarray(off, off + SPECTRAL_BINS);
        if (isClickColumn(column, settings, this.acquired.modality === 'cw')) continue;
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          if (column[b]! > floor) samples[off + b] = 1;
        }
      }
    }
    return {
      phase, beatIndex: v.beatIndex.slice(), samples,
      marksByBeat: { ...v.marksByBeat }, pulmonarySReversed: this.pulmonarySReversed,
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
      this.stripKind === 'spectral' ? 2 * SPECTRAL_BINS * 4 + 8 + 8 + 4 + 4 + 4 : 2 * this.mmodeSamples + 8 + 4 + 4 + 8;
    return Math.min(MAX_KEPT_SWEEPS, Math.floor(KEPT_SWEEPS_BYTES / Math.max(1, perColumn * cols)));
  }

  /** Keep the sweep just completed (the head on a whole sweep), in a reused buffer. */
  private keepSweep(): void {
    // Retain landmarks only for the latest complete sweep. The next sweep may
    // share a beat across its seam, and saved sweeps own a separate dictionary.
    const marks: Record<number, PhaseMarks> = {};
    for (const beat of this.stripBeatIndex) {
      if (this.marksByBeat[beat]) marks[beat] = this.marksByBeat[beat]!;
    }
    this.marksByBeat = marks;
    const capacity = this.keptSweepCapacity();
    if (capacity <= 0) return;
    const s =
      (this.kept.length >= capacity ? this.kept.shift() : this.spareSweeps.pop()) ??
      ({ cwOrigins: [] as Array<Float32Array | undefined> } as unknown as StripSweep);
    const f32 = (n: number) => new Float32Array(n);
    s.spectral = this.stripSpectral ? copyInto(s.spectral, this.stripSpectral, f32) : null;
    s.display = this.stripDisplay ? copyInto(s.display, this.stripDisplay, f32) : null;
    s.clickWeights = this.stripClickWeights ? copyInto(s.clickWeights ?? null, this.stripClickWeights, f32) : null;
    s.clickDirs = this.stripClickDirs ? copyInto(s.clickDirs ?? null, this.stripClickDirs, f32) : null;
    s.mmode = this.stripMmode ? copyInto(s.mmode, this.stripMmode, (n) => new Uint8ClampedArray(n)) : null;
    s.structures = this.stripStructures ? copyInto(s.structures ?? null, this.stripStructures, n => new Uint8Array(n)) : null;
    s.velocityRanges = copyInto(s.velocityRanges ?? null, this.velocityRanges, f32);
    s.cwOrigins.length = this.cwOrigins.length;
    for (let i = 0; i < this.cwOrigins.length; i++) s.cwOrigins[i] = this.cwOrigins[i];
    s.phase = copyInto(s.phase ?? null, this.stripPhase, f32);
    s.sampleTime = copyInto(s.sampleTime ?? null, this.stripSampleTime, (n) => new Float64Array(n));
    s.beatIndex = copyInto(s.beatIndex ?? null, this.stripBeatIndex, (n) => new Uint32Array(n));
    s.marksByBeat = { ...marks };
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
    clickDirections: Float32Array;
    columnDtS: number;
    audioColumns: Float32Array;
    audioColumnCount: number;
    audioColumnClickWeights: Float32Array;
    audioClicks: SpectrumAudioClick[];
  } {
    this.showLive();
    const to = this.stripHead;
    const from = Math.max(this.heardHead, to - Math.floor(this.stripCols / 4));
    this.heardHead = to;
    const data = this.stripSpectral;
    const weights = this.stripClickWeights;
    const dirs = this.stripClickDirs;
    const columns: Float32Array[] = [];
    const columnDtS = this.lastColumnDtS;
    if (this.stripKind !== 'spectral' || !data || !weights || !dirs || from >= to) {
      return {
        before: null,
        columns,
        beforeClickWeight: 0,
        clickWeights: new Float32Array(0),
        clickDirections: new Float32Array(0),
        columnDtS,
        audioColumns: new Float32Array(0),
        audioColumnCount: 0,
        audioColumnClickWeights: new Float32Array(0),
        audioClicks: [],
      };
    }
    const view = (head: number): Float32Array => {
      const col = head % this.stripCols;
      return data.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
    };
    const n = to - from;
    const clickWeights = new Float32Array(n);
    const clickDirections = new Float32Array(n);
    for (let head = from; head < to; head++) {
      const idx = head - from;
      const col = head % this.stripCols;
      columns.push(view(head));
      clickWeights[idx] = weights[col]!;
      clickDirections[idx] = dirs[col]!;
    }
    const beforeClickWeight = from > 0 ? weights[(from - 1) % this.stripCols]! : 0;

    // Pack up to 4 evenly spaced columns into standalone transferable buffers for the AudioWorklet
    const audioColumnCount = Math.min(4, n);
    const audioColumns = new Float32Array(audioColumnCount * SPECTRAL_BINS);
    const audioColumnClickWeights = new Float32Array(audioColumnCount);
    for (let k = 0; k < audioColumnCount; k++) {
      const srcIdx = audioColumnCount === 1 ? n - 1 : Math.round((k * (n - 1)) / (audioColumnCount - 1));
      audioColumns.set(columns[srcIdx]!, k * SPECTRAL_BINS);
      audioColumnClickWeights[k] = clickWeights[srcIdx]!;
    }

    // Extract all threshold-crossing directional click runs in the burst with sub-frame timing offsets
    const CLICK_DEADZONE = 0.05;
    const audioClicks: SpectrumAudioClick[] = [];
    let struck = beforeClickWeight >= CLICK_DEADZONE;
    let floor = struck ? beforeClickWeight : 0;
    let runPeakWeight = 0;
    let runPeakIdx = -1;
    const flushRun = () => {
      if (runPeakIdx >= 0 && runPeakWeight >= CLICK_DEADZONE) {
        audioClicks.push({
          offsetS: (runPeakIdx + 0.5) * columnDtS,
          weight: runPeakWeight,
          direction: clickDirections[runPeakIdx]!,
        });
      }
      runPeakWeight = 0;
      runPeakIdx = -1;
    };
    for (let i = 0; i < n; i++) {
      const w = clickWeights[i]!;
      if (!(w >= CLICK_DEADZONE)) {
        flushRun();
        struck = false;
        floor = 0;
      } else {
        if (struck) {
          if (w >= floor * 2.5) struck = false;
          else if (w < floor) floor = w;
        }
        if (!struck && w > runPeakWeight) {
          runPeakWeight = w;
          runPeakIdx = i;
        }
      }
    }
    flushRun();

    return {
      before: from > 0 ? view(from - 1) : null,
      columns,
      beforeClickWeight,
      clickWeights,
      clickDirections,
      columnDtS,
      audioColumns,
      audioColumnCount,
      audioColumnClickWeights,
      audioClicks,
    };
  }

  /**
   * The M-mode strip as stored (decision 84): grey levels indexed [sample × columns + column] over `samples` line samples,
   * the cycle phase and bracketing interval in columns (1 for a direct pulse), and the head (next column to write).
   * `traced` counts direct pulses up to the nominal one-beat capacity `bins`. Null outside M-mode.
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
      const next = {
        modality: inp.modality,
        cursorThetaRad: inp.cursorThetaRad,
        spectral: { ...inp.spectral },
        color: { ...inp.color },
        depthCm: stripDepthCm,
        gateDepthCm: inp.gateDepthCm,
        frequencyMHz: inp.settings.frequencyMHz,
        aliasing: MODALITIES[inp.modality].aliasing,
      };
      const calibration = stripCalibrationKey(inp, next);
      // Discard a ray excluded by a narrower sector even at unchanged PRF. The depth key
      // already resets pulsed strips. A CW focus-only move invalidates the acquisition
      // but preserves visible history, as CW still receives over the same full line.
      if (this.acquired && Math.abs(this.acquired.cursorThetaRad) <= spec.sectorRad / 2 &&
          this.stripKind !== null && calibration !== null && calibration === this.calibrationKey) {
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
      this.pulmonarySReversed = inp.modality === 'pw' && pulmonaryVeinPeaks(ctx.caseDef).sMps < 0;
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
      this.marksByBeat = {};
      this.heardHead = 0;
      this.stripSpectral =
        kind === 'spectral' ? new Float32Array(SPECTRAL_BINS * stripWidth) : null;
      this.stripDisplay =
        kind === 'spectral' ? new Float32Array(SPECTRAL_BINS * stripWidth).fill(SPECTRAL_DISPLAY_FLOOR) : null;
      this.stripClickWeights = kind === 'spectral' ? new Float32Array(stripWidth) : null;
      this.stripClickDirs = kind === 'spectral' ? new Float32Array(stripWidth) : null;
      this.lastColumn = null;
      this.lastClickWeight = undefined;
      this.stripStructures = kind === 'm-mode' ? new Uint8Array(lineSamples * stripWidth) : null;
      this.stripMmode = kind === 'm-mode' ? new Uint8ClampedArray(lineSamples * stripWidth) : null;
      this.stripCmm = cmm ? new Float32Array(spec.samples * stripWidth).fill(NaN) : null;
      this.stripCmmVar = cmm ? new Float32Array(spec.samples * stripWidth) : null;
      this.stripCmmPow = cmm ? new Float32Array(spec.samples * stripWidth) : null;
      this.stripCmmTissue = cmm ? new Uint8Array(spec.samples * stripWidth) : null;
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
    const theta = clampCursorTheta(inp.cursorThetaRad, spec.sectorRad);
    const ct = Math.cos(theta);
    const sn = Math.sin(theta);
    const rayDir = {
      x: beam.forward.x * ct + beam.lateral.x * sn,
      y: beam.forward.y * ct + beam.lateral.y * sn,
      z: beam.forward.z * ct + beam.lateral.z * sn,
    };
    const colDtS = cps > 0 ? 1 / cps : 0;
    this.lastColumnDtS = colDtS;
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
      let clickDir = 0;
      if (clickWeight > 0 && inp.modality !== 'tdi') {
        clickDir = this.computeClickDirection(beam, rayDir, spec, phase, moment, inp, colDtS);
      }
      this.velocityRanges.set(range, col * 2);
      if (origins) this.cwOrigins[col] = origins;
      this.stripSpectral!.set(signalColumn, col * SPECTRAL_BINS);
      this.stripDisplay!.set(signalDisplay, col * SPECTRAL_BINS);
      this.stripClickWeights![col] = clickWeight;
      this.stripClickDirs![col] = clickDir;
      this.lastColumn = signalColumn;
      this.lastClickWeight = clickWeight;
      this.stripPhase[col] = phase;
      this.stripSampleTime[col] = timeS;
      this.stripBeatIndex[col] = moment.beatIndex;
      this.marksByBeat[moment.beatIndex] ??= computePhaseMarks(moment.tables);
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

  /** Compute physical signed valve-click direction (-1..+1) on click-bearing PW/CW columns. */
  private computeClickDirection(
    beam: BeamFrame,
    rayDir: { x: number; y: number; z: number },
    spec: PolarFrameSpec,
    phase: number,
    moment: ReturnType<StripCtx['moment']>,
    inp: SimInput,
    colDtS: number,
  ): number {
    const sc = moment.scene;
    const hf = sc.heart.frame;
    const rayHeartDir = {
      x: rayDir.x * hf.ex.x + rayDir.y * hf.ex.y + rayDir.z * hf.ex.z,
      y: rayDir.x * hf.ey.x + rayDir.y * hf.ey.y + rayDir.z * hf.ey.z,
      z: rayDir.x * hf.ez.x + rayDir.y * hf.ez.y + rayDir.z * hf.ez.z,
    };
    const pts = this.clickPtsScratch;
    pts.length = 0;
    const pushDepth = (r: number) => {
      const px = beam.origin.x + rayDir.x * r - hf.origin.x;
      const py = beam.origin.y + rayDir.y * r - hf.origin.y;
      const pz = beam.origin.z + rayDir.z * r - hf.origin.z;
      pts.push(
        px * hf.ex.x + py * hf.ex.y + pz * hf.ex.z,
        px * hf.ey.x + py * hf.ey.y + pz * hf.ey.z,
        px * hf.ez.x + py * hf.ez.y + pz * hf.ez.z,
      );
    };
    if (inp.modality === 'cw') {
      const cwRangeCm = Math.max(spec.depthCm, CW_RECEIVE_RANGE_CM);
      for (let r = 1.09; r < cwRangeCm; r += 0.36) pushDepth(r);
    } else {
      const gDepth = clampGateDepth(inp.gateDepthCm, spec.depthCm);
      const g = inp.spectral.gateLengthCm;
      pushDepth(gDepth - 0.5 * g);
      pushDepth(gDepth);
      pushDepth(gDepth + 0.5 * g);
    }
    return valveClickSignal(
      sc.heart,
      sc.heartPose,
      moment.tables,
      phase * moment.tables.rrS,
      pts,
      rayHeartDir,
      undefined,
      colDtS,
    ).direction;
  }

  /** Evaluate each cell at its own acquisition time, including the tail of the previous beat. */
  private advanceMmode(
    times: readonly number[],
    cps: number,
    traceBudgetMs: number,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    ctx: StripCtx,
  ): void {
    if (!times.length) return;
    const inp = ctx.input;
    const theta = clampCursorTheta(inp.cursorThetaRad, spec.sectorRad);
    const cmm = inp.modality === 'cmm';
    const amm = this.mmodeAnatomical;
    const bins = mmodePhaseBins(cps, 60 / Math.max(20, ctx.caseDef.rhythm.heartRateBpm));
    const frameKey = polarFrameMatchKey(beam, spec, ctx.physics(), inp.anatomy ?? 'analytic', ctx.modelVersion);
    const cursor = amm
      ? `amm:${amm.p0.xCm},${amm.p0.yCm},${amm.p1.xCm},${amm.p1.yCm}`
      : theta;
    const key = [
      frameKey, cursor, this.mmodeSamples, ctx.caseDef.id, probeKey(inp.probe),
      patientModelKey(inp), inp.modality, inp.imageFormation, cps,
    ].join('|');
    if (this.mmode.key !== key || this.mmode.bins !== bins) this.mmode.reset(key, bins);

    // The B acquisition supplies only transmission and the radial pleural return. Reject
    // stale frames across pose, beat, model, or respiratory phase changes.
    const polar = amm && ctx.polarFrameKey === frameKey ? ctx.polarFrame : null;
    const acquired = ctx.polarAcquisition;
    const breathing = inp.patient.respiration === 'free-breathing';
    const z = ctx.heart.frame.ez;
    const apical = !amm && dot(beam.forward, z) * Math.cos(theta) + dot(beam.lateral, z) * Math.sin(theta) < -APICAL_BEAM_COS;
    const mobileCusps = aorticStiffness(ctx.heart.anatomy.aorticValve.cuspThicknessCm) < 1;
    const due = times.map(timeS => {
      const m = ctx.moment(timeS);
      const tm = m.tables.timings;
      const t = m.phase * m.tables.rrS;
      const et = tm.ejectionEndS - tm.ejectionStartS;
      const flutterCycles = (ctx.heart.aorticClosureOpening ?? 0) > 0.15 && t >= tm.mitralOpenS
        ? arFlutterCycles(m.tables.rrS, m.beatIndex) : 0;
      const notch = ctx.heart.anatomy.mitral.samSeverity >= 0.4 &&
        t > tm.ejectionStartS + 0.43 * et && t < tm.ejectionStartS + 0.86 * et;
      return {
        timeS,
        apical,
        flutterCycles,
        vibrationPeriodS: flutterCycles ? m.tables.rrS / flutterCycles : undefined,
        cuspPeriodS: mobileCusps && t > tm.ejectionStartS && t < tm.ejectionEndS
          ? aorticFlutterPeriodS(et, notch) : undefined,
        respiration: inp.patient.respiration,
        phase: m.phase,
        rrS: m.rrS,
        beatIndex: m.beatIndex,
        tablesVersion: m.tablesVersion,
        tables: m.tables,
        flow: m.flow,
        get scene() {
          return m.scene;
        },
      };
    });
    const pulses = mmodePulsesPerColumn(cps);
    // CMM flow pulses and Infinity-budget calibration/verification trace every column directly;
    // live grey M-mode, AMM, free-breathing and tamponade use motion- and budget-bounded bracketing.
    // At slow sweeps adjacent display cells are already a full coherence
    // interval apart. Direct sampling also avoids load-dependent reuse of
    // a previous beat on opposite sides of a narrow excursion peak.
    const dense = cmm || traceBudgetMs === Infinity || cps * MMODE_MAX_BRACKET_S <= 1;
    this.mmode.acquire(due, dense, m => {
      const frame = polar && acquired && polar.amplitudeAvailable !== false &&
        polar.timeS === acquired.timeS && acquired.scene.physics.timeS === acquired.timeS &&
        acquired.acquisition.modelVersion === ctx.modelVersion &&
        (acquired.scene.referenceHeart ?? acquired.scene.heart) === (m.scene.referenceHeart ?? m.scene.heart) &&
        acquired.scene.imageFormation === m.scene.imageFormation && acquired.tables === m.tables &&
        acquired.beatIndex === m.beatIndex && acquired.rrS === m.rrS &&
        acquired.acquisition.tablesVersion === m.tablesVersion &&
        acquired.acquisition.patient.respiration === inp.patient.respiration &&
        Math.abs(acquired.timeS - m.timeS) <= MMODE_MAX_BRACKET_S &&
        Math.abs(acquired.timeS - m.timeS - acquired.rrS * (acquired.phase - m.phase)) <= 1e-8 &&
        (acquired.timeS === m.timeS || (!breathing && !ctx.heart.anatomy.pericardium.tamponade &&
          mmodeMotionCm(acquired.scene.heartPose, m.scene.heartPose, ctx.heart.anatomy.ivc.diameterCm / 2)
            <= mmodeMotionLimitCm(m.scene.physics)))
        ? polar : null;
      return this.traceMmodeLine(beam, spec, m, theta, cmm, ctx, frame);
    }, (m, src) => {
      const col = this.stripHead % this.stripCols;
      this.currentMmodeTimeS = m.timeS;
      this.writeMmodeColumn(col, src, m.phase, pulses, spec, ctx);
      this.stripSampleTime[col] = m.timeS;
      this.stripBeatIndex[col] = m.beatIndex;
      this.marksByBeat[m.beatIndex] ??= computePhaseMarks(m.tables);
      this.stripTablesVersion[col] = m.tablesVersion;
      this.headTimeS = m.timeS;
      this.stripHead++;
      if (this.stripHead % this.stripCols === 0) this.keepSweep();
    }, traceBudgetMs);
  }

  /** Trace the M-mode line at `phase`: the fine line envelope and, in colour M-mode, the axial flow velocity. */
  private traceMmodeLine(
    beam: BeamFrame,
    spec: PolarFrameSpec,
    moment: ReturnType<StripCtx['moment']> & { timeS: number },
    theta: number,
    cmm: boolean,
    ctx: StripCtx,
    polarForAmm: PolarFrame | null,
  ): MmodeLine {
    const { phase, scene, timeS } = moment;
    const pulse = Math.round(timeS * MMODE_PRF_HZ);
    const S = this.mmodeSamples;
    if (this.lineAmp.length !== S) {
      this.lineAmp = new Float32Array(S);
      this.lineSt = new Uint8Array(S);
      this.lineTr = new Float32Array(S);
      this.lineT11 = new Float32Array(S);
      this.lineTi = new Uint8Array(S);
    }
    const amm = !cmm ? this.mmodeAnatomical : null;
    if (amm) {
      ctx.procedural.renderAnatomicalMmodeLine(
        scene,
        beam,
        spec,
        S,
        amm.p0,
        amm.p1,
        pulse,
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
        pulse,
        this.lineAmp,
        this.lineSt,
        this.lineTr,
        this.lineTi,
        5,
        cmm ? this.lineT11 : undefined,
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
          this.lineT11,
          this.lineTi,
          { ...ctx, heart: scene.heart, tables: moment.tables, flow: moment.flow },
          this.flowSample,
        )
      : null;
    // the colour M-mode line keeps its power headroom: the console's power is applied per column (writeCmmColumn)
    const pleura = amm || cmm ? -1 : this.lineTi.indexOf(Tissue.Lung);
    const aortic = this.lineSt.includes(Structure.AorticRoot) || this.lineSt.includes(Structure.AorticValve);
    const line: CmmLine = {
      amp: this.lineAmp.slice(),
      structure: this.lineSt.slice(),
      aortic,
      leftValve: this.lineSt.includes(Structure.MitralAnterior) || this.lineSt.includes(Structure.MitralPosterior) ||
        this.lineSt.includes(Structure.MitralAnnulus) || aortic,
      codaStart: pleura < 0 ? S : pleura,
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
    // The pleural coda is present only when both source lines cross lung.
    // Reset this reusable one-line frame even when a cached line changes.
    const codaStart = Math.max(src.lo.codaStart ?? S, src.hi.codaStart ?? S);
    this.mmodeFrame.tissue.fill(Tissue.None, 0, codaStart);
    this.mmodeFrame.tissue.fill(Tissue.Lung, codaStart);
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
        1,
        codaStart,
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
    // Discrete tissue IDs cannot be interpolated. Use the closer bracketing pulse, as for CMM.
    const structures = (t < 0.5 ? src.lo : src.hi).structure;
    if (structures) this.stripStructures!.set(structures, col * S);
    const strip = this.stripMmode!;
    const grey = this.mmodeGrey;
    for (let s = 0; s < S; s++) strip[s * cols + col] = grey[s]!;
    this.mmodeGreyAcq = inp.settings;
    this.mmodeGreyPulses = pulses;
    this.mmodeGreyAmm = amm;
    const effColor = this.acquired ? effectiveColorSettings(this.acquired) : inp.color;
    // the colour from the nearer of the two traced lines, through the full 8-pulse Kasai estimator
    if (this.stripCmm) {
      const cmmSrc = t < 0.5 ? src.lo : src.hi;
      writeCmmColumn(
        cmmSrc,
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
      if (this.stripCmmTissue && cmmSrc.tissue) {
        const ti = cmmSrc.tissue;
        const limit = Math.min(spec.samples, ti.length);
        for (let s = 0; s < limit; s++) {
          this.stripCmmTissue[s * cols + col] = ti[s]!;
        }
      }
    }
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
        null,
        this.stripCmmTissue,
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
   * cache would be evicted by the sector's at each frozen composite. The clinical map depends on how many
   * pulses were averaged when acquiring the column, even if the display has since been resized.
   */
  private mmodeGreyRemap(now: AcquisitionSettings | undefined): { key: string; lut: Uint8Array | null } {
    const acq = this.mmodeGreyAcq;
    const frame = this.mmodeFrame;
    if (!now || !acq || !frame) return NO_GREY_REMAP;
    const sig = (s: AcquisitionSettings) => `${s.gainDb}|${s.dynamicRangeDb}|${s.grayMap}|${s.tgcDb.join(',')}`;
    const { samples, depthCm, focusCm } = frame.spec;
    const acqKey = `${sig(acq)}|${acq.frequencyMHz}|${acq.depthCompensationDbPerCmMHz}|${this.mmodeGreyPulses}`;
    const amm = this.mmodeGreyAmm ?? this.mmodeAnatomical;
    const ammKey = amm
      ? `|amm:${amm.p0.xCm.toFixed(3)},${amm.p0.yCm.toFixed(3)},${amm.p1.xCm.toFixed(3)},${amm.p1.yCm.toFixed(3)}`
      : '';
    const cacheKey = `${acqKey}>${sig(now)}|${samples}|${depthCm}|${focusCm}${ammKey}`;
    if (this.mmodeGreyLut?.cacheKey !== cacheKey) {
      const depths = amm ? this.fillAmmSampleDepths(amm, samples) : undefined;
      const lut = frozenGreyRemap(acq, now, frame.spec, depths, ammKey || undefined, this.mmodeGreyPulses);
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
    // Both strips carry the same column clock. A long 2D cine can predate the strip or a gate move.
    const hasCompleteBeat = findSpectralBeatSpans(cols, v.head, v.phase, v.beatIndex, v.sampleTime)
      .some((beat) => beat.minPhase <= 0.04 && beat.maxPhase >= 0.95);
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
            this.stripCmmTissue,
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
      shadeStripScale(rgba, W, h, 46, 0.58, y0);
      drawSweepMarker(rgba, W, y0, h, head, 6);
      return {
        x: 0,
        y: y0,
        width: W,
        height: h,
        secondsPerColumn: spc,
        acquisitionId: this.acquisitionId,
        headTimeS: v.headTimeS,
        hasCompleteBeat,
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
      if (acquired.modality === 'cw') shadeCwScale(rgba, W, y0, h);
      else shadeStripScale(rgba, W, h, 72, 0.62, y0);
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
        hasCompleteBeat,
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
