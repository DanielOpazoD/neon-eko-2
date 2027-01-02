import type { PisaTarget } from '@/clinical/pisa';
import type { StateCreator } from 'zustand';
import type { WallMotionReading } from '@/education/wallMotionStudy';
import type { ProbeControl } from '@/simulator/probe/pose';
import type { PatientState } from '@/simulator/anatomy/thoraxModel';
import type { WindowDifficulty } from '@/simulator/anatomy/windowDifficulty';
import type { AcquisitionSettings, ImagingModality, NeuralScannerStyle } from '@/simulator/renderer/types';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { ColorBoxBounds, ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import type {
  SpectralModality,
  SpectralSettings,
  SpectralVelocitySetup,
} from '@/simulator/doppler/spectral/spectrum';
import type {
  AnatomicalMmodeLine,
  AnatomyChoice,
  ImageFormationChoice,
  PhaseMarks,
  QualityChoice,
  RendererBackendChoice,
  SimOutput,
} from '@/simulator/core/protocol';
import type { StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import type { Measurement } from '@/simulator/measurements/types';
import type {
  AiReportBlockKind,
  AiReportSnapshot,
  AiStudyReport,
} from '@/simulator/ai/aiReportTypes';
import type { ReviewMarker, ReviewReport } from '../review';
import type { ExamSummary } from '@/education/scoring/scoring';
import type { ProductMode } from '../modePolicy';

export type { ProductMode };

/** Composited ultrasound still saved to the current study via «Guardar» (Store / K). */
export interface StudyCapture {
  id: string;
  dataUrl: string;
  windowDifficulty?: WindowDifficulty;
  modality: ImagingModality;
  /** View recognized at capture time; never rendered in UI during an active exam. */
  viewId: string | null;
  viewScore: number | null;
  phase: number;
  frameId: number;
  frozen: boolean;
  createdAt: string;
}

/** Right-console tabs (PR: tabbed console). Persisted so a reload restores the working context. */
export type ConsoleTab = 'adquirir' | 'imagen' | 'doppler' | 'medir' | 'lab' | 'revisar';

/** 3D heart sectioning mode: intact, classic half cutaway, or thin beating 3D slab straddling the beam. */
export type NavCutMode = 'off' | 'half' | 'slab';

export interface UiPrefs {
  showTorso: boolean;
  showSkeleton: boolean;
  /** 3D navigator layers and aids (spec 4.3): each one can be turned off to read the anatomy underneath. */
  navSkin: boolean;
  navHeart: boolean;
  navChambers: boolean;
  navValves: boolean;
  navVessels: boolean;
  navAxes: boolean;
  navCut: boolean;
  /** 3D heart sectioning mode ('off' = intact, 'half' = classic cutaway, 'slab' = ±0.95 cm thin section). */
  navCutMode: NavCutMode;
  /** Second navigator view under the torso: the heart cut by the imaging plane, seen face-on (decision 137). */
  navSplit: boolean;
  /** Chamber and valve names on the cut face. */
  navLabels: boolean;
  /** Ultrasound-like grayscale palette on the cut map (off = anatomical colour palette). */
  navGray: boolean;
  /** The cut map colours the LV myocardium by segment, numbered (decision 152). */
  navSegments: boolean;
  /** The ultrasound image shows the LV segments of the tissue in it, translucent and numbered (decision 153). */
  imageSegments: boolean;
  /** Live anatomical structure labels overlaid directly on the 2D ultrasound sector (disabled in exam mode). */
  imageAnatomyLabels: boolean;
  /** On-device pixel-only clinical AI LV/Myo/LA segmentation overlay (MobileEchoUNet, disabled in exam mode). */
  imageAiSeg: boolean;
  /** On-device pixel-only 2D speckle-tracking Auto-Strain GLS & 17-segment bull's-eye (EchoFlowNet, disabled in exam mode). */
  imageStrain: boolean;
  /** Polar-domain WebGL2 EchoRealNet-GL sim-to-real micro-refiner (pure B-mode image postprocess, zero anatomy truth). */
  neuralRealism: boolean;
  /** Real-scanner FiLM tone/texture profile for EchoRealNet-GL v10 ('vivid' | 'epiq' | 'pocus'). */
  neuralStyle: NeuralScannerStyle;
  /** The LV segment panel (polar map and inspector) under the navigator. */
  segmentsOpen: boolean;
  /** Segment model shown: the anatomical AHA 17 or the 16-segment wall-motion model. */
  segmentModel: 'LV_AHA17' | 'LV_16';
  /** Segment selected on the cut map or the polar map, shared by both. Not persisted. */
  selectedSegment: number | null;
  /**
   * The view guide (score, hints, details, causes) under the navigator; hidden until asked for (decision 141) and
   * hidden again at every load: it is not persisted (decision 188).
   */
  guidanceOpen: boolean;
  /** The keyboard shortcuts sheet over the simulator («?» or the ⋯ menu, decision 185). Not persisted. */
  shortcutsOpen: boolean;
  /** Rings on the skin where each canonical view is acquired (decision 132). */
  navWindows: boolean;
  showHints: boolean;
  showPhysics: boolean;
  /** Developer mode (off by default): exposes engineering tools (Lab, Rodero anatomy, review mode, DevPanel). */
  devMode: boolean;
  devPanel: boolean;
  /** Review mode (decision 134): clicks on the image place numbered markers for a feedback report. Not persisted. */
  reviewMode: boolean;
  /** Freeze the image when the first marker is placed on a live frame, so the markers keep their frame (decision 135). */
  reviewFreezeOnMark: boolean;
  /** What a press on the image does in review mode (decision 340): a point that identifies, or the hand-drawn lasso. */
  reviewTool: 'point' | 'lasso';
  showEcg: boolean;
  tutorialDone: boolean;
  /** Machine-style telemetry overlay on the image corners (case, vitals, acquisition params). */
  showHud: boolean;
  /** Left navigation rail collapsed to the mini strip (score + expander). */
  railMini: boolean;
  /** The user's own collapse choice, the only rail state saved; absent, the rail follows the width at load. */
  railChoice?: boolean;
  /** Clean-interface mode: the whole left rail hides so only the image and console remain. */
  minimal: boolean;
  /** Room mode (decision 205): the chrome dims and only the image keeps its light, as in a dark echo room. */
  roomMode: boolean;
  consoleTab: ConsoleTab;
  measureSection?: 'medir' | 'motilidad' | 'capturas';
  screen: 'simulator' | 'references' | 'report';
}

export interface PresetAnimationState {
  from: ProbeControl;
  to: ProbeControl;
  startMs: number;
  durationMs: number;
  viewId: string;
  /** Initial lateral TV cursor if M-mode starts during the glide. */
  tapse?: CursorPosition;
}

export interface ArtifactLabOverrides {
  sideLobe: number;
  mirror: number;
  beamWidth: number;
  clutter: number;
}

/** Modalities that position a cursor line or sample-volume gate on the 2D sector. */
export type CursorModality = 'pw' | 'cw' | 'tdi' | 'm-mode' | 'cmm';

/** Saved polar cursor line & sample-volume depth for one modality. */
export interface CursorPosition {
  cursorThetaRad: number;
  gateDepthCm: number;
}

/** A solved ray belongs to a specific probe pose. Apply it without manual preset alignment. */
export interface GuidedPlacement extends CursorPosition {
  probe?: ProbeControl;
  targetViewId?: string | null;
  colorBox?: ColorBoxBounds;
  spectral?: Partial<SpectralSettings>;
  settings?: Partial<Pick<AcquisitionSettings, 'frequencyMHz' | 'depthCm' | 'sectorDeg'>>;
}

export interface AcquisitionSlice {
  probe: ProbeControl;
  patient: PatientState;
  windowDifficulty: WindowDifficulty;
  /** Distinguishes an explicit hold, including expiration, from a fresh case's resting default. */
  respirationSource: 'default' | 'ivc' | 'manual';
  settings: AcquisitionSettings;
  /** Probe pose at which a preset (subcostal or hypertrophic apical) temporarily lowered the default frequency. */
  presetFrequency: { viewId: 'subcostal-4c' | 'subcostal-ivc' | 'a4c' | 'rv-focused' | 'a5c'; pose: ProbeControl } | null;
  /** Depth the last preset set (the A4C overview's, or a pressed preset's range); a depth the learner sets clears it. */
  presetDepthCm: number | null;
  /** Paired 2D framing pose and CW-aligned outflow pose stored by analytic A5C/A3C presets so entering CW aligns with the aortic/AR jet unless the learner moved the probe. */
  a5cFramedPreset: {
    viewId?: 'a5c' | 'a3c';
    framed: ProbeControl;
    /** A5C Color follows more of the ascending aorta than the atrial 2D survey. */
    color?: ProbeControl;
    outflow: ProbeControl;
    cursorThetaRad?: number;
    gateDepthCm?: number;
    /** For reversible A3C 2D <-> CW toggle: true while the probe sits on `outflow`. */
    active?: boolean;
  } | null;
  /** Paired canonical 2D pose and intercostally aligned <20° TR-CW pose (plus continuous RV-focused TDI gate) stored by analytic A4C/RV-focused presets. */
  trCwPreset: {
    viewId: 'a4c' | 'rv-focused';
    base: ProbeControl;
    trAligned: ProbeControl;
    cursorThetaRad: number;
    gateDepthCm: number;
    alignedForTr: boolean;
    mitralCw?: { control: ProbeControl; cursorThetaRad: number; gateDepthCm: number };
    alignedForMitral?: boolean;
    preferredValve?: 'mitral' | 'tricuspid';
    rvTdi?: { cursorThetaRad: number; gateDepthCm: number };
    a4cTdi?: {
      septal?: { cursorThetaRad: number; gateDepthCm: number };
      lateral?: { cursorThetaRad: number; gateDepthCm: number };
    };
  } | null;
  /** Paired canonical 2D pose and on-demand aligned PW outflow pose stored by analytic A5C (LVOT PW) and PSAX-AV (RVOT PW) presets so entering PW aligns <20° unless the learner moved the probe. */
  pwAlignPreset: {
    viewId: 'a5c' | 'psax-av';
    base: ProbeControl;
    aligned: ProbeControl | null;
    cursorThetaRad?: number;
    gateDepthCm?: number;
    active: boolean;
  } | null;
  modality: ImagingModality;
  frozen: boolean;
  cineOffset: number;
  /**
   * The frozen cine replays as a loop (decision 191). Any frame the learner picks by hand, a tool, review mode, the
   * freeze and the modality stop it, so a measurement or a marker never lands on a frame the loop chose (decision 197).
   */
  cinePlaying: boolean;
  /** Playback speed multiplier for frozen cine loops (0.25×, 0.5×, 1×). */
  cineSpeed: 0.25 | 0.5 | 1;
  color: ColorSettings;
  /** Whether the learner manually moved or resized the Color ROI box since the last preset/reset. */
  colorBoxCustom: boolean;
  /** Explicit Color preparation. Null until the learner chooses a valve. */
  pisaTarget: PisaTarget | null;
  /** Compatibility mirror for pre-valve-specific controls. */
  pisaPrepared: boolean;
  /** The spectral settings of the mode on screen; each spectral mode keeps its own velocity window (decision 230). */
  spectral: SpectralSettings;
  /** A manual sweep choice (even 25 or 50) takes precedence over view defaults. */
  sweepManual: boolean;
  /** The velocity settings each spectral mode had when the learner left it, restored on return (decision 230). */
  spectralByMode: Partial<Record<SpectralModality, SpectralVelocitySetup>>;
  cursorThetaRad: number;
  gateDepthCm: number;
  /** Whether the learner manually positioned the active modality's cursor since the last preset/reset. */
  cursorCustom: boolean;
  /** Independent manual cursor position remembered per cursor modality, cleared on view/case reset. */
  cursorByMode: Partial<Record<CursorModality, CursorPosition>>;
  /** Adjustable Anatomical M-Mode (AMM) cursor line. */
  anatomicalMmode: AnatomicalMmodeLine;
  quality: QualityChoice;
  rendererBackend: RendererBackendChoice;
  /** The heart the frames draw (decision 352): the analytic model or the experimental Rodero heart. */
  anatomy: AnatomyChoice;
  /** How the frames form the image (decision 354): the lattice phasor or the experimental convolution. */
  imageFormation: ImageFormationChoice;
  /** Artifact laboratory overrides (null = case defaults). */
  artifactLab: ArtifactLabOverrides | null;
  /** Preset view in progress: the probe is moved continuously to the canonical pose (never teleported). */
  presetAnim: PresetAnimationState | null;
  setProbe: (p: Partial<Omit<ProbeControl, 'grip'>>) => void;
  nudgeProbe: (p: Partial<Omit<ProbeControl, 'grip'>>, options?: { keepColorBox: boolean }) => void;
  setPatient: (p: Partial<PatientState>) => void;
  setWindowDifficulty: (difficulty: WindowDifficulty) => void;
  setSettings: (s: Partial<AcquisitionSettings>) => void;
  setTgc: (band: number, db: number) => void;
  resetTgc: () => void;
  autoOptimize: () => void;
  setModality: (m: ImagingModality, placement?: GuidedPlacement) => void;
  resumePwSample: (measurement: Measurement) => boolean;
  toggleFreeze: () => void;
  setCineOffset: (o: number) => void;
  /** One step of the cine loop: the next frame, the newest wrapping to the oldest; it keeps the loop playing. */
  stepCine: () => void;
  setCinePlaying: (p: boolean) => void;
  setCineSpeed: (sp: 0.25 | 0.5 | 1) => void;
  jumpCinePhase: (target: 'ed' | 'es', frameId?: number, exact?: boolean) => void;
  setColor: (c: Partial<ColorSettings>) => void;
  fitPresetColorBox: (angles: Pick<ColorSettings, 'boxThetaMinRad' | 'boxThetaMaxRad'>) => void;
  /** Re-frame the Color ROI box to the active view's anatomical preset and clear manual override. */
  resetColorBox: () => void;
  /** Prepare Color Doppler for PISA (valve-specific Va; live ROI coverage; postprocess-only when frozen; no-op in exam). */
  preparePisa: (hud?: Pick<SimOutput, 'frozen' | 'acquisition' | 'view'> | null, target?: PisaTarget) => boolean;
  setSpectral: (s: Partial<SpectralSettings>) => void;
  setCursor: (theta: number, depth?: number) => void;
  /** Toggle A4C CW target between mitral (VM) and tricuspid (VT), stepping onto the aligned TR-CW pose when the preset probe is untouched. */
  selectA4cCwValve: (valve: 'mitral' | 'tricuspid') => void;
  selectA4cTdiSide: (side: 'septal' | 'lateral') => void;
  setAnatomicalMmode: (patch: Partial<AnatomicalMmodeLine>) => void;
  resetAnatomicalMmode: () => void;
  setQuality: (q: QualityChoice) => void;
  setBackend: (b: RendererBackendChoice) => void;
  setAnatomy: (a: AnatomyChoice) => void;
  setImageFormation: (f: ImageFormationChoice) => void;
  setArtifactLab: (v: ArtifactLabOverrides | null) => void;
  /**
   * Start moving the probe to a predefined view (disabled in exam mode). `byLearner`: pressed on a view button, which
   * also brings a depth the learner did not choose into the view's recommended range and glides at the full
   * `presetDurationMs`; the auto-measure jumps leave it, and glide in at most `AUTO_PRESET_GLIDE_MAX_MS`.
   */
  startPresetView: (
    viewId: string,
    opts?: { instant?: boolean; aorticOutflow?: boolean; byLearner?: boolean; signal?: AbortSignal },
  ) => void | Promise<void>;
  /**
   * Free practice opens on the canonical parasternal long axis (decision 343): when a case has loaded in sandbox mode and
   * the probe is still at START_PROBE, it goes there at once. Guided practice and the exam keep the imperfect pose the
   * learner starts from.
   */
  openOnStartView: () => void;
  /** Advance the preset animation; called from the animation loop. */
  tickPresetAnimation: (nowMs: number) => void;
  resetProbe: () => void;
}

export interface EducationSlice {
  caseId: string;
  /**
   * The learner's session: renewed by every case load and exam start (`freshSession`), sent to the simulator, and
   * stamped back on the frames acquired in it. Only a frame of this case and this session is scored.
   */
  sessionEpoch: number;
  mode: ProductMode;
  targetViewId: string | null;
  truth: StructuredEchoTruth | null;
  measurements: Measurement[];
  wallMotionReadings: WallMotionReading[];
  /** Independent assisted AI summary (GLS / PLAX TD / Chambers), kept strictly outside `measurements[]` and blocked in exam mode. */
  aiReport: AiStudyReport | null;
  saveAiResult: (snapshot: AiReportSnapshot) => void;
  removeAiResult: (kind?: AiReportBlockKind) => void;
  saveWallMotionReading: (reading: WallMotionReading) => void;
  removeWallMotionReading: (viewId: WallMotionReading['viewId'], segmentId: WallMotionReading['segmentId']) => void;
  /** Ultrasound stills stored into this study via «Guardar» (Store). Cleared on freshSession. */
  captures: StudyCapture[];
  activeTool:
    | 'none'
    | 'caliper'
    | 'velocity'
    | 'vti'
    | 'auto-vti'
    | 'time'
    | 'slope'
    | 'area'
    | 'simpson'
    | 'tapse';
  /** Semantic measurement being captured (protocol id) or null for a free measurement. */
  activeMeasurementId: string | null;
  /** Structured impression selected by the learner for the current case. */
  impressionSelection: string[];
  /** The learner pressed «Corregir» on the impression (practice; the exam corrects it when finished, decision 257). */
  impressionChecked: boolean;
  /** Best view-quality score reached per view id during this case (drives acquisition scoring). */
  viewProgress: Record<string, number>;
  examFinished: boolean;
  /**
   * The exam's summary as it was when the learner finished, the one recorded for the teacher and the one the report shows
   * (decision 236): recomputed from the live session, it drifted from the record as soon as anything changed after.
   */
  examResult: ExamSummary | null;
  toggleFinding: (id: string) => void;
  /** «Corregir»: shows which findings were right; toggling a finding in practice re-opens the sheet for a new check. */
  checkImpression: () => void;
  /** «Rehacer»: an empty sheet, not yet corrected. */
  redoImpression: () => void;
  /** `examCaseId` fixes the case an exam starts on; without it the exam draws one at random (`modePolicy.assignsCase`). */
  setMode: (m: ProductMode, examCaseId?: string) => void;
  setTargetView: (id: string | null) => void;
  /**
   * The truth of the case on screen, from its core's `ready`. It never sets the case: the store's case is the learner's
   * choice, and a `ready` that set it moved the store back to a case already left while it loaded.
   */
  setTruth: (t: StructuredEchoTruth | null) => void;
  /**
   * The simulator's `ready` for a case: its truth, its phase marks and, in free practice, the opening view. Ignored when
   * the case is no longer the store's (picked, then left while it loaded).
   */
  caseReady: (r: {
    truth: StructuredEchoTruth;
    caseId: string;
    phaseMarks: PhaseMarks;
    lvLengthCm: number;
    workerMode: 'worker' | 'inline';
  }) => void;
  addMeasurement: (m: Measurement) => void;
  updateMeasurement: (id: string, patch: Partial<Measurement>, linkedPeak?: Partial<Measurement>) => void;
  removeMeasurement: (id: string) => void;
  clearMeasurements: () => void;
  addCapture: (c: StudyCapture) => void;
  removeCapture: (id: string) => void;
  clearCaptures: () => void;
  setActiveTool: (t: EducationSlice['activeTool']) => void;
  /** Start capturing a protocol measurement: selects its tool and remembers the semantic id. */
  setActiveMeasurement: (id: string | null) => void;
  /** Records the best view-quality score reached for `viewId` in this session. */
  recordViewScore: (viewId: string, score: number) => void;
  finishExam: () => void;
  loadCase: (id: string) => void;
}

export interface ReviewSlice {
  /** Review mode markers and the free note of the report being prepared (decision 134). */
  reviewMarkers: ReviewMarker[];
  reviewNote: string;
  /** Marker highlighted on the image, the model and the panel; Delete removes it (decision 135). */
  reviewSelectedId: string | null;
  /** Removed markers as batches (a primary goes with its secondaries), newest last, restored by undo. */
  reviewUndo: ReviewMarker[][];
  /** Primary marker the next clicks add secondary points to, until Esc (decision 136). */
  reviewLinkParentId: string | null;
  /** Who wrote the report the current markers came from, when they were loaded from one. */
  reviewSource: { author: ReviewReport['author']; createdAt: string } | null;
  armReviewLink: (id: string | null) => void;
  selectReviewMarker: (id: string | null) => void;
  undoReviewRemove: () => void;
  addReviewMarker: (m: ReviewMarker) => void;
  updateReviewMarker: (id: string, patch: Partial<ReviewMarker>) => void;
  removeReviewMarker: (id: string) => void;
  clearReview: () => void;
  setReviewNote: (note: string) => void;
  /** Restore the state a report describes (case, patient, probe, console) and show its markers. */
  loadReviewReport: (r: ReviewReport) => void;
}

/** Ephemeral teaching pointer arrow drawn on a frozen ultrasound frame (never persisted). */
export interface TeachingArrow {
  id: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  captureSector?: SectorMapping;
  onStrip: boolean;
}

export interface UiSlice {
  ui: UiPrefs;
  /** Cardiac phase landmarks and LV length of the loaded case (from the simulator). */
  phaseMarks: PhaseMarks | null;
  lvLengthCm: number | null;
  error: string | null;
  workerMode: 'worker' | 'inline' | 'starting';
  /** The 3D navigator has its model (decision 203): the start screen ticks it off. Not persisted. */
  navigatorReady: boolean;
  fpsUi: number;
  /** Ephemeral frozen-frame teaching pointer mode (disarmed and cleared automatically on unfreeze / exam). */
  teachingPointerOn: boolean;
  /** Ephemeral callout arrows drawn on the current frozen frame (never persisted; auto-cleared on unfreeze). */
  teachingArrows: TeachingArrow[];
  setUi: (u: Partial<UiPrefs>) => void;
  setCycleInfo: (marks: PhaseMarks, lvLengthCm: number) => void;
  setError: (e: string | null) => void;
  setWorkerMode: (m: UiSlice['workerMode']) => void;
  setNavigatorReady: (ready: boolean) => void;
  setFpsUi: (f: number) => void;
  setTeachingPointer: (on: boolean) => void;
  addTeachingArrow: (arrow: Omit<TeachingArrow, 'id'>) => void;
  clearTeachingArrows: () => void;
}

export type SimStore = AcquisitionSlice & EducationSlice & ReviewSlice & UiSlice;

export type SimSliceCreator<T> = StateCreator<SimStore, [], [], T>;

/** The layers the 3D navigator draws: the saved ones, or in exam mode only the skin and the ribs (decision 256). */
export interface NavigatorLayers {
  skin: boolean;
  skeleton: boolean;
  heart: boolean;
  chambers: boolean;
  valves: boolean;
  vessels: boolean;
  cut: boolean;
  cutMode: NavCutMode;
  split: boolean;
  windows: boolean;
  axes: boolean;
}
