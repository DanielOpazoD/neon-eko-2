import type { PisaTarget } from '@/clinical/pisa';
import type { LvotSurveyAim, LvotView } from '@/simulator/measurements/lvotSurveyFormat';
import type { TrWindow } from '@/simulator/measurements/types';
import type { TrWindowAim } from '@/simulator/measurements/tricuspidWindow';
import type { EchoSourceId } from '@/simulator/renderer/scenePhysics';
import type { WallMotionBeat } from '@/simulator/measurements/wallMotionBeat';
import type { ProbeControl } from '@/simulator/probe/pose';
import type { PatientState } from '@/simulator/anatomy/thoraxModel';
import type { WindowDifficulty } from '@/simulator/anatomy/windowDifficulty';
import type { AcquisitionSettings, ImagingModality } from '@/simulator/renderer/types';
import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type { DopplerPerfFrame } from '@/simulator/doppler/dopplerPerf';
import type { SpectralSettings } from '@/simulator/doppler/spectral/spectrum';
import type { ViewAnalysis } from '@/simulator/view-recognition/viewQuality';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { CaseDefinition } from '@/cases/schema';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import type { AutoChamberVolumeResult, ChamberId, ChamberView } from '@/simulator/measurements/autoVolume';
import type { AutoIvcResult } from '@/simulator/measurements/autoIvc';
import type { AutoLaVolumeResult, AutoRaAreaResult } from '@/simulator/measurements/autoLaVolume';
import type { AutoPlaxResult } from '@/simulator/measurements/autoPlax';
import type { AutoLvotGateResult } from '@/simulator/measurements/autoLvotGate';
import type {
  AutoDopplerTargetResult,
  DopplerTargetId,
} from '@/simulator/measurements/autoDopplerTarget';
import type { ScaleTarget, AutoStripScale } from './strip/autoScale';
import type { SpectralTraceTarget } from './strip/outflowQuality';
import type { AutoTraceBeatFailure, AutoTraceBeatResult } from './strip/autoTrace';
import type {
  AutoStripMeasureResult,
  AutoStripMeasureTarget,
} from './strip/autoMeasureStrip';

/**
 * The backend the user selects (Dev panel). `atlas` wraps the GPU port when available and the CPU tracer
 * otherwise; `procedural` forces the CPU reference; `webgl2` asks for the port directly. One list for the
 * protocol, the store and the panel (engineering audit, B3).
 */
export const RENDERER_BACKEND_CHOICES = ['atlas', 'procedural', 'webgl2'] as const;
export type RendererBackendChoice = (typeof RENDERER_BACKEND_CHOICES)[number];
/** The heart the frames draw: pure procedural analytic heart model. */
export const ANATOMY_CHOICES = ['analytic'] as const;
export type AnatomyChoice = (typeof ANATOMY_CHOICES)[number];
/**
 * How the frames form the image (decision 354): the lattice phasor in two looks (decisions 52 and 145), or the
 * experimental convolution of point scatterers anchored in tissue with the kernels of a delay-and-sum array (decision
 * 351), in the CPU tracer and the GPU port.
 */
export const IMAGE_FORMATION_CHOICES = ['lattice', 'cole'] as const;
export type ImageFormationChoice = (typeof IMAGE_FORMATION_CHOICES)[number];

export type QualityTier = 'low' | 'medium' | 'high';
/**
 * What the learner picks: a fixed tier, or «auto», the default, which the core resolves to the calibrated tier when the
 * GPU forms the image and to medium on the CPU tracer, ten times slower (`quality.ts`, decision 154).
 */
export type QualityChoice = QualityTier | 'auto';
export const DEFAULT_QUALITY: QualityChoice = 'auto';

/** Adjustable Anatomical M-Mode (AMM) cursor line in sector-plane centimetres (x lateral, y depth). */
export interface AnatomicalMmodeLine {
  enabled: boolean;
  /** Pivot lateral offset from sector centreline (cm; +x toward probe index / +θ). */
  xCm: number;
  /** Pivot depth below transducer apex (cm). */
  yCm: number;
  /** Rotation angle (deg ∈ [-90, +90]): 0° = vertical top→bottom, +° rotates clockwise. */
  angleDeg: number;
  /** Requested scan-line length centred at (xCm, yCm) (cm, clipped to active 2D sector). */
  lengthCm: number;
}

/** Everything the UI can change, sent to the simulator every animation frame. */
export interface SimInput {
  probe: ProbeControl;
  patient: PatientState;
  /** Legacy captures without this field use the case's acoustic window. */
  windowDifficulty?: WindowDifficulty;
  settings: AcquisitionSettings;
  modality: ImagingModality;
  frozen: boolean;
  /** When frozen: 0 = latest frame, negative = older frames. */
  cineOffset: number;
  color: ColorSettings;
  spectral: SpectralSettings;
  /** Doppler / M-mode cursor: angle within the sector (rad) and gate depth (cm, PW/TDI). */
  cursorThetaRad: number;
  gateDepthCm: number;
  /** Adjustable Anatomical M-Mode (AMM) cursor line (optional; disabled when absent). */
  anatomicalMmode?: AnatomicalMmodeLine;
  /** Polar-domain WebGL2 EchoRealNet-GL sim-to-real micro-refiner preference (pure B-mode image postprocess). */
  neuralRealism?: boolean;
  /** Real-scanner FiLM tone/texture profile for EchoRealNet-GL v10 ('vivid' | 'epiq' | 'pocus'). */
  neuralStyle?: AcquisitionSettings['neuralStyle'];
  quality: QualityChoice;
  display: { width: number; height: number };
  rendererBackend: RendererBackendChoice;
  /** The heart the frames draw; the analytic one when absent. */
  anatomy?: AnatomyChoice;
  /** How the frames form the image; the lattice when absent. */
  imageFormation?: ImageFormationChoice;
  /** Artifact laboratory: live overrides of the case artifacts (0..1 each); null = as defined by the case. */
  artifactOverrides: {
    sideLobe: number;
    mirror: number;
    beamWidth: number;
    clutter: number;
  } | null;
  /** True when the UI actively displays LV segment overlays/maps (otherwise GPU only reads segments on analysis frames). */
  needSegments?: boolean;
  /** Request the selected beat's anatomy for frozen 3D review. Disabled in blind exams. */
  needFrozenHeart?: boolean;
  /** True when the main thread needs the per-sample polar structure map (cut map, review mode, measurement tools, frozen). */
  needStructure?: boolean;
  /**
   * The learner's session, renewed by every case load and exam start (`freshSession`). The core stamps it on the frames
   * it acquires and drops a view analysis made before it changed, so a frame still in flight from the session before
   * cannot be scored in the new one. 0 when absent.
   */
  sessionEpoch?: number;
  /**
   * Nobody is looking: the learner is on another screen or the tab is hidden. The simulator stops stepping until an
   * input wakes it, and simulated time stands still meanwhile. It traced, analysed and transferred frames at full
   * cadence while the learner read the report or references, and kept the Doppler audio going.
   */
  paused?: boolean;
  /**
   * The view the manipulation hints lead to: the target view of guided mode, null elsewhere. Absent or null, they refine
   * the view the image is recognised as.
   */
  hintViewId?: string | null;
}

/** Acquisition controls and model versions that produced one image, independent of pending console changes. */
export interface FrameAcquisition {
  /** Heart actually classified on this frame (optional on earlier captures). */
  anatomy?: AnatomyChoice;
  modality: ImagingModality;
  probe: ProbeControl;
  patient: PatientState;
  /** Legacy captures without this field use the case's acoustic window. */
  windowDifficulty?: WindowDifficulty;
  settings: AcquisitionSettings;
  color: ColorSettings;
  spectral: SpectralSettings;
  cursorThetaRad: number;
  gateDepthCm: number;
  /** Adjustable Anatomical M-Mode (AMM) cursor active on this acquired frame (optional). */
  anatomicalMmode?: AnatomicalMmodeLine;
  /** EchoRealNet-GL UI preference active when this frame was acquired (optional). */
  neuralRealism?: boolean;
  /** EchoRealNet-GL scanner profile active when this frame was acquired (optional). */
  neuralStyle?: AcquisitionSettings['neuralStyle'];
  modelVersion: number;
  tablesVersion: number;
  phaseMarks: PhaseMarks;
  stripAcquisitionId: number | null;
  colorTimeS: number | null;
  /**
   * The case and the learner's session (`SimInput.sessionEpoch`) the image was acquired in: what the app checks before
   * it scores the frame's view. Absent on saved reports from earlier versions.
   */
  caseId?: string;
  sessionEpoch?: number;
}

export interface EcgPoint {
  t: number;
  v: number;
}

export interface StripInfo {
  /** Interval between spectral estimates. Not transmit PRF or IQ packet duration. */
  estimatorIntervalS?: number;
  /** Bounded strip history identity and acquisition time of its newest column centre. */
  acquisitionId?: number;
  headTimeS?: number;
  /** One contiguous beat at the current gate, excluding unwritten columns and the sweep gap. */
  hasCompleteBeat?: boolean;
  x: number;
  y: number;
  width: number;
  height: number;
  /** Seconds per pixel column. */
  secondsPerColumn: number;
  /** Acquisition readouts of a populated strip, independent of pending console controls. */
  sweepSpeedMmPerS?: number;
  wallFilterMps?: number;
  /** Transmitted fundamental of the spectral acquisition (not the harmonic receive frequency). */
  frequencyMHz?: number;
  /** Physical pulse repetition frequency and depth-limited Nyquist readout of a pulsed strip. */
  prfHz?: number;
  maxPrfHz?: number;
  nyquistMps?: number;
  gateDepthCm?: number;
  aliasing?: boolean;
  /** True when PW strip is actively running in High-PRF mode (range-ambiguity ghost gates present). */
  hprfActive?: boolean;
  /** First strip time at the current probe, cursor and gate. Earlier columns remain visible but cannot be measured. */
  positionSinceS?: number;
  /**
   * The strip is written as a sweep (decision 231): `headColumn` is the column the next sample goes into, where the
   * sweep marker stands, of `columns`; the newest written column is the one before it. 0 without a strip.
   */
  headColumn: number;
  columns: number;
  /** Spectral: velocity (m/s) at top/bottom rows. M-mode: depth (cm) at top/bottom. */
  topValue: number;
  bottomValue: number;
  kind: 'spectral' | 'm-mode' | null;
  /** True when an M-mode strip was acquired with Adjustable Anatomical M-Mode (AMM). */
  anatomical?: boolean;
  /** Acquired AMM cursor rotation angle (deg ∈ [-90, +90]) when `anatomical` is true. */
  anatomicalAngleDeg?: number;
}

/** What sits at the Doppler/M-mode cursor this frame (for technique evaluation of measurements). */
export interface GateInfo {
  /** Antegrade Doppler sign at a subcostal PW gate in the abdominal aorta. Null on the thoracic segment. */
  abdominalAntegradeSign?: 1 | -1 | null;
  thetaRad: number;
  depthCm: number;
  /** Current annular TDI range along this cursor. depthCm remains its end-diastolic reference. */
  trackedDepthCm?: number;
  /** structure/tissue ids at the PW/TDI sample volume on the displayed frame */
  structure: number;
  tissue: number;
  /** Structure occupied by the PW sample volume at peak blood flow over the cycle (immune to diastolic/end-systolic annular bobbing). */
  peakFlowStructure?: number;
  /** Peak forward PW signal during ejection, with the subannular blood identified on the acquired anatomy. */
  pwEjection?: { structure: number; flowAngleDeg: number | null; samSite?: 'proximal' | 'accelerating' };
  flowPresent: boolean;
  /** beam–flow angle at the gate (deg) when flow is present */
  flowAngleDeg: number | null;
  /** CW and TDI: the angle to the fastest flow (CW, null under 0.6 m/s) or wall motion (TDI, s′ in ejection, e′ after mitral opening) of each half of the beat. */
  phaseAngleDeg?: { systole: number | null; diastole: number | null };
  /** CW: peak diastolic velocity (m/s) inside the mitral leaflet-tip inflow core along the cursor ray (0 when off-core). */
  cwMitralCoreMps?: number;
  /** distinct structure ids crossed by the cursor line (CW, M-mode) */
  lineStructures: number[];
  /**
   * M-mode and colour M-mode: angle (deg) between the cursor line and the LV minor axis in the image plane, from the
   * heart model's long axis. Absent on other modalities and in saves from earlier versions.
   */
  lvAxisObliquityDeg?: number;
  /** M-mode cursor versus the 3D excursion of the lateral tricuspid hinge. */
  annularMotionAngleDeg?: number;
}

/** Frozen sweep only. Columns are in acquisition coordinates, even after a resize.
 * Kept off StripInfo so saved calipers never retain a copy of the whole sweep. */
export interface StripEvidence {
  /** Timing of the acquired beats, which may differ from the selected cine frame. */
  marksByBeat?: Record<number, PhaseMarks>;
  pulmonarySReversed?: boolean;
  phase: Float32Array;
  beatIndex: Uint32Array;
  /** Column-major. Spectral support above receiver noise, or the tissue structure at each M-line sample. */
  samples: Uint8Array;
}

export interface SimOutput {
  stripEvidence?: StripEvidence;
  /** Exact deformation inputs of the selected cine frame, including irregular beats and IVC collapse. */
  frozenHeartState?: import('../cardiac-cycle/cycleState').CycleState;
  /** Frozen colour image, in pixels of its displayed sector. */
  mitralNeck?: import('../measurements/mitralVenaContracta').MitralNeck | null;
  tricuspidNeck?: import('../measurements/mitralVenaContracta').MitralNeck | null;
  /** Scoring reference from the selected beat, never used in readouts. */
  pisaFlowMlps?: Record<PisaTarget, number>;
  aorticNeck?: import('../measurements/mitralVenaContracta').MitralNeck | null;
  /** Present on current acquisitions; optional for saved reports from earlier versions. */
  acquisition?: FrameAcquisition;
  /** Acquisition identity; reviewing cine returns the selected frame, not a new delivery ID. */
  frameId: number;
  width: number;
  height: number;
  /** Composite RGBA, row-major. Empty when the GPU formed the image and it travels as `bitmap`. */
  rgba: ArrayBuffer;
  /** The composite drawn by the GPU present pass (decision 54); the display draws it once and closes it. */
  bitmap?: ImageBitmap | null;
  sector: SectorMapping & { x: number; y: number };
  strip: StripInfo;
  /** Polar geometry of the frame and its per-sample structure map (line-major), for measurement technique checks. */
  polar: { lines: number; samples: number; sectorRad: number; depthCm: number };
  structure: Uint8Array;
  /**
   * Per-sample LV segment code of the same frame (decision 152, `anatomy/lvSegments.ts`): 1–16 AHA, 17–20 the apical cap
   * by quadrant, 0 elsewhere. It is the tissue the beam crosses, never inferred from the view.
   */
  segment: Uint8Array;
  gate: GateInfo | null;
  /** Acquisition time/phase/beat of the selected cine frame when frozen. */
  timeS: number;
  phase: number;
  beatIndex: number;
  heartRateBpm: number;
  rrS: number;
  /** The scanner's frame rate for the console (decision 178): the same in the three quality tiers. */
  simulatedFps: number;
  /**
   * How often the simulator forms a frame (Hz): at most `simulatedFps`, and bounded by the work of the tier. The worker
   * paces itself at it.
   */
  cadenceHz: number;
  /**
   * The ECG of the last seconds as interleaved (time s, amplitude) pairs: a typed array travels to the main thread
   * transferred, where 1200 point objects were cloned in every frame (decision 173).
   */
  ecg: Float64Array;
  ecgHead: number;
  /** Every analysis, as scored. */
  view: ViewAnalysis | null;
  /**
   * The analysis the tutor shows: at a still acquisition, once per beat, the beat's median-score analysis, so the score
   * ring, hints and «Por qué» do not change with the cardiac phase. Absent when it is `view` itself, and in saves from
   * earlier versions. Scoring and the readers of `bestViewId` (measurements, phase bar) keep reading `view`.
   */
  tutorView?: ViewAnalysis | null;
  spectrumColumn: Float32Array | null;
  /**
   * The valve click the Doppler sound strikes with this frame (0..1, `stripClickStrike`): the loudest click run that
   * began among the spectral columns written since the previous frame, 0 when none did. Absent when no spectral column
   * was written since then.
   */
  spectrumClick?: number;
  /**
   * Physical valve-click intensity (`valveClickSignal().weight`, unscaled by transmit power; 0 in TDI) of the newest
   * spectral column (`spectrumColumn`), carried into `dopplerAudioInput(out).opts.clickWeight` so held audio never
   * mistakes broadband turbulent jets for valve clicks. Absent outside a live spectral strip.
   */
  spectrumClickWeight?: number;
  /**
   * Sub-frame spectral columns (up to 4 evenly spaced 256-bin envelope columns) and threshold-crossing directional
   * valve clicks written since the previous frame, transferred zero-copy to the Doppler AudioWorklet.
   */
  spectrumAudioBatch?: SpectrumAudioBatch;
  spectralRange: { vMin: number; vMax: number };
  frozen: boolean;
  cineLength: number;
  cineOffset: number;
  /** While frozen, the cine offsets the playback loops over, R wave to R wave (`CineBuffer.wholeBeatRange`). */
  cineLoop: { first: number; last: number } | null;
  /**
   * Frozen over a Doppler or M-mode strip, the oldest cine offset the strip shows (`stripCineFirst`): the controls, the
   * loop and the TD/TS jumps stay between it and 0. Absent elsewhere (the whole cine is reviewable).
   */
  cineFirst?: number;
  cineFramePhase: number;
  /**
   * The cine buffer on the ECG's clock (decision 190): the times of its oldest and newest frames and of the frame
   * shown, so the ECG strip draws where the frozen frame sits in the beat and the learner can scrub along it.
   * Over a frozen strip bounded by `cineFirst`, `reviewStartS` is the time of the oldest reviewable frame so cine
   * playback paces over the reviewable span without narrowing `startS` (used by `isTimeInCineWindow`).
   */
  cineWindow: { startS: number; endS: number; frameS: number; reviewStartS?: number };
  stats: Record<string, number | string>;
  /** Per-frame Doppler performance breakdown & spectral bottleneck diagnostics (present on Doppler modalities). */
  dopplerPerf?: DopplerPerfFrame;
  colorFps: number;
  probeBeam: {
    origin: [number, number, number];
    forward: [number, number, number];
    lateral: [number, number, number];
    normal: [number, number, number];
  };
}

/** One threshold-crossing valve click within a frame's spectral burst, with sub-frame timing offset. */
export interface SpectrumAudioClick {
  /** Seconds from the start of this frame's column burst. */
  offsetS: number;
  /** Unscaled physical valve-click weight (`valveClickSignal().weight`). */
  weight: number;
  /** Signed physical direction (-1..+1, +1 = toward probe, -1 = away). */
  direction: number;
}

/** Sub-frame spectral batch transferred zero-copy for real-time OLA-IFFT Doppler AudioWorklet synthesis. */
export interface SpectrumAudioBatch {
  /** Up to 4 evenly spaced 256-bin envelope columns (`columnCount * SPECTRAL_BINS` floats). */
  columns: Float32Array;
  /** Number of columns packed in `columns` (1..4). */
  columnCount: number;
  /** Unscaled physical valve-click weight per packed column (length `columnCount`). */
  columnClickWeights: Float32Array;
  /** Duration (s) per source strip column (`1 / columnsPerSecond`). */
  columnDtS: number;
  /** Total duration (s) spanned by all new columns written since the previous frame. */
  burstDurationS: number;
  /** Threshold-crossing directional valve clicks in the burst with sub-frame offsets. */
  clicks: SpectrumAudioClick[];
}

/** Cardiac phase landmarks (fractions of RR) sent with the ready message. */
export interface PhaseMarks {
  mitralClose?: number; // absent from older saved acquisitions
  ejectionStart: number;
  ejectionEnd: number;
  /** The least left ventricular volume (decision 245): aortic closure, or later with mitral regurgitation. */
  endSystole: number;
  mitralOpen: number;
  tricuspidOpen?: number; // absent from older saved acquisitions
  eEnd: number;
  aStart: number;
  aEnd: number;
  hasAWave: boolean;
}

/** On-demand requests answered by the simulator (rare events, not per frame). */
export type SimRequest =
  | { kind: 'measurementSector'; caseId: string; sessionEpoch: number; frameId: number; timeS: number; sector: SectorMapping }
  | { kind: 'wallMotionBeat' }
  | { kind: 'autoStripScale'; target: ScaleTarget; hprf?: boolean }
  | { kind: 'autoTrace'; x0: number; x1: number; outflow?: SpectralTraceTarget }
  /** The probe control that reaches a canonical view from the window, computed on the worker's own models (B7). */
  | { kind: 'canonicalControl'; viewId: string; focus?: 'ra' | 'la' | 'mr' | 'lvot-pw' | 'lvot-pw-intercostal' | 'ar-cw' | 'av-cw' | 'rvot-pw' | 'tr-cw' | 'plax-own-space' }
  | { kind: 'lvotSurvey'; view: LvotView }
  | { kind: 'trWindow'; window: TrWindow }
  /** What the model holds at one point of the displayed frame — polar in the image, or a torso point of the 3D
   *  navigator (review mode, decisions 134 and 135). */
  | {
      kind: 'probePoint';
      rCm?: number;
      thetaRad?: number;
      torso?: { x: number; y: number; z: number };
    }
  /** Where the echo at one point of the displayed frame comes from (review mode, decision 340). */
  | { kind: 'explainPoint'; rCm: number; thetaRad: number }
  /** One-touch Auto-Optimization (iScan): analyzes current polar frame bands to optimize gain & TGC. */
  | { kind: 'autoOpt' }
  /** Jump to the cine frame matching `frameId` (when given) or closest to end-diastole ('ed') / end-systole ('es'). */
  | { kind: 'cinePhaseJump'; target: 'ed' | 'es'; frameId?: number; exact?: boolean }
  /** Automatic 2D endocardial contour tracing, EDV/ESV volume, EF, and RV FAC over the acquired cine loop. */
  | { kind: 'autoChamberVolume'; chamber: ChamberId; expectedView?: ChamberView }
  /** Automatic 2D end-systolic LA contour & Simpson volume (ASE/EACVI) over the acquired apical cine loop. */
  | { kind: 'autoLaVolume' }
  | { kind: 'autoRaArea' }
  /** Automatic 2D PLAX linear dimensions across ED, mid-systole (LVOT), and ES over the acquired cine loop. */
  | { kind: 'autoPlax' }
  /** Automatic 2D subcostal IVC lumen diameter (expiration or sniff inspiration) from the displayed frame. */
  | { kind: 'autoIvc'; respiratoryCine?: boolean }
  /** Locate the optimal ASE LVOT PW gate position from the rendered 2D polar structure map. */
  | { kind: 'autoLvotGate'; ejectionCine?: boolean; upstream?: boolean; excludeGate?: { thetaRad: number; rCm: number } }
  /** Locate a clinical Doppler/M-mode gate or cursor target from the rendered 2D polar structure map. */
  | { kind: 'autoDopplerTarget'; target: DopplerTargetId; ejectionCine?: boolean; forAr?: boolean }
  /** Automatically locate the newest complete systolic beat on the spectral strip and trace its envelope. */
  | { kind: 'autoTraceBeat'; outflow?: SpectralTraceTarget; window?: 'ejection' | 'holosystolic' }
  /** Automatically measure Mitral E/A/TD, TDI e′, TR Vmax, or M-mode TAPSE from the acquired strip. */
  | { kind: 'autoMeasureStrip'; target: AutoStripMeasureTarget; checkScale?: boolean }
  /**
   * Dev hook (`__echotwin.frameBus.request`): lose the GPU port's WebGL context, or restore the one so lost, through
   * WEBGL_lose_context, to check the recovery in a browser (`core/gpuRecovery.ts`).
   */
  | { kind: 'gpuContext'; action: 'lose' | 'restore' };
export type SimResponse =
  | { kind: 'measurementSector'; rgba: Uint8ClampedArray }
  | { kind: 'autoStripScale'; setup: AutoStripScale | null }
  | { kind: 'wallMotionBeat'; beat: WallMotionBeat | null }
  | {
      kind: 'autoTrace';
      failure?: AutoTraceBeatFailure;
      velocitiesMps: number[];
      secondsPerColumn: number;
      /** Display position and spacing of the original acquisition columns. */
      x0: number;
      pixelsPerColumn: number;
    }
  | {
      kind: 'canonicalControl';
      control: ProbeControl;
      minDepthCm?: number;
      cursorThetaRad?: number;
      gateDepthCm?: number;
      gateLengthCm?: number;
      trCw?: { control: ProbeControl; cursorThetaRad: number; gateDepthCm: number };
      mitralCw?: { control: ProbeControl; cursorThetaRad: number; gateDepthCm: number };
      a5c2d?: ProbeControl;
      rvTdi?: { cursorThetaRad: number; gateDepthCm: number };
      a4cTdi?: {
        septal?: { cursorThetaRad: number; gateDepthCm: number };
        lateral?: { cursorThetaRad: number; gateDepthCm: number };
      };
    }
  | { kind: 'lvotSurvey'; aim: LvotSurveyAim }
  | { kind: 'trWindow'; aim: TrWindowAim }
  | { kind: 'probePoint'; point: ProbePointInfo }
  | { kind: 'explainPoint'; explain: PointExplanation }
  | { kind: 'autoOpt'; gainDb: number; tgcDb: number[] }
  | { kind: 'cinePhaseJump'; offset: number; phase: number }
  | { kind: 'autoChamberVolume'; result: AutoChamberVolumeResult }
  | { kind: 'autoLaVolume'; result: AutoLaVolumeResult }
  | { kind: 'autoRaArea'; result: AutoRaAreaResult }
  | { kind: 'autoPlax'; result: AutoPlaxResult }
  | { kind: 'autoIvc'; result: AutoIvcResult }
  | { kind: 'autoLvotGate'; result: AutoLvotGateResult }
  | { kind: 'autoDopplerTarget'; result: AutoDopplerTargetResult }
  | { kind: 'autoTraceBeat'; result: AutoTraceBeatResult; pwEjectionView?: ViewAnalysis }
  | { kind: 'autoMeasureStrip'; result: AutoStripMeasureResult }
  /** Whether there was a live context to lose, or a context lost by the hook to restore. */
  | { kind: 'gpuContext'; ok: boolean };

export type { EchoSourceId };

/**
 * Where the echo at one point of the image comes from (decision 340): the displayed frame re-formed by the CPU tracer in a
 * narrow wedge around the point, once as shown and once without each switchable source; what each one takes away is its
 * share of the echo energy there. Shadowing and the lung are read from the same trace: the two-way transmission down the
 * line and the tissue at the point.
 */
export interface PointExplanation {
  rCm: number;
  thetaRad: number;
  structure: number;
  tissue: number;
  /** The point lies in the lung, behind the pleura: what is drawn there is the pleura's reverberation, not tissue. */
  behindPleura: boolean;
  /** Two-way amplitude transmission reaching the point (dB, 0 = none lost; soft-tissue attenuation included). */
  transmissionDb: number;
  /** The steepest loss on the way down the line, if it shadows the point (≥ 3 dB within 5 mm). */
  shadow: { structure: number; tissue: number; atCm: number; dropDb: number } | null;
  /** Share of the echo energy at the point each switchable source supplies (0–1), and its level in dB. */
  sources: { id: EchoSourceId; share: number; db: number }[];
  /** What is left: the tissue's own echo (backscatter, specular, pleural reverberation, blurred by the PSF). */
  ownShare: number;
  /** The console's mirror artifact is added after the tracer (its level, 0 when off): not measured here. */
  mirrorLevel: number;
}

/** The model at one point of the image: classification and the coordinates the anatomy code reasons in. */
export interface ProbePointInfo {
  /** Polar position relative to the beam (a torso point is projected onto the image plane). */
  rCm: number;
  thetaRad: number;
  /** Distance from the imaging plane (cm, along the elevation normal); 0 for a point of the image. */
  offPlaneCm: number;
  /** Cardiac phase of the frame the point was read on. */
  phase: number;
  torso: { x: number; y: number; z: number };
  /** Heart-frame point (cm). */
  heart: { x: number; y: number; z: number };
  inHeart: boolean;
  structure: number;
  tissue: number;
  /** Signed distance to the structure's interface (cm, negative inside). */
  sdfCm: number;
  /** Azimuth around the LV long axis (rad) and level fraction (0 base → 1 apex), inside the heart. */
  azRad: number | null;
  levelFrac: number | null;
  /** Aortic root coordinates (cm along the axis from the annulus, radial distance) when the point is near the root. */
  rootT: number | null;
  rootR: number | null;
}

export type MainToWorker =
  | { type: 'init'; caseDef: CaseDefinition; input: SimInput; generation?: number }
  | { type: 'input'; input: SimInput }
  | { type: 'recycle'; buffer: ArrayBuffer }
  | { type: 'loadCase'; caseDef: CaseDefinition; input: SimInput; generation?: number }
  | { type: 'request'; id: number; req: SimRequest };

export type WorkerToMain =
  | {
      type: 'ready';
      truth: StructuredEchoTruth;
      caseId: string;
      phaseMarks: PhaseMarks;
      lvLengthCm: number;
      /**
       * The `generation` of the load this core answers, echoed: the client announces only the latest load's core. A case
       * picked while another was still loading got the first one's `ready` too, which put the store back on that case
       * and reloaded it, and the two loads then chased each other for as long as the app was open.
       */
      generation?: number;
    }
  | { type: 'truth'; truth: StructuredEchoTruth; caseId: string }
  | { type: 'frame'; output: SimOutput }
  | { type: 'response'; id: number; res: SimResponse | null }
  | { type: 'error'; message: string };

/**
 * The buffers of a frame that travel to the main thread transferred rather than cloned (decision 173): the image, the
 * bitmap the GPU drew, the per-sample structure and segment maps and the ECG. Each is the frame's own copy. With the
 * two maps and the ECG cloned, 73 KiB were copied per frame at medium quality.
 */
export function frameTransferList(out: SimOutput): Transferable[] {
  const list: Transferable[] = [];
  if (out.rgba.byteLength > 0) list.push(out.rgba);
  if (out.structure.byteLength > 0) list.push(out.structure.buffer);
  if (out.stripEvidence) {
    const { phase, beatIndex, samples } = out.stripEvidence;
    list.push(phase.buffer, beatIndex.buffer, samples.buffer);
  }
  if (out.segment.byteLength > 0) list.push(out.segment.buffer);
  if (out.ecg.byteLength > 0) list.push(out.ecg.buffer);
  if (out.spectrumAudioBatch) {
    if (out.spectrumAudioBatch.columns.byteLength > 0) {
      list.push(out.spectrumAudioBatch.columns.buffer);
    }
    if (out.spectrumAudioBatch.columnClickWeights.byteLength > 0) {
      list.push(out.spectrumAudioBatch.columnClickWeights.buffer);
    }
  }
  if (out.bitmap) list.push(out.bitmap);
  return list;
}

/**
 * Strips the per-segment LV coverage arrays from `tutorView` before structured-cloning a worker frame message:
 * UI consumers of `tutorView` (`ImageHud`, `GuidancePanel`, `App`) never read `tutorView.segments` (all segment
 * overlays read `view.segments`), so cloning both when `tutorView !== view` duplicates ~6.3 KB/frame.
 * Returns `out` untouched when `tutorView` is absent or already empty, and never mutates `out.tutorView`.
 */
export function trimTutorViewForWire(out: SimOutput): SimOutput {
  const tv = out.tutorView;
  if (!tv || (tv.segments.aha17.length === 0 && tv.segments.lv16.length === 0)) return out;
  return {
    ...out,
    tutorView: { ...tv, segments: { aha17: [], lv16: [] } },
  };
}
