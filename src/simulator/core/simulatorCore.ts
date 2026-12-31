import type { CaseDefinition } from '@/cases/schema';
import { distance, dot } from '@/core/vec3';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import {
  computeHeartPose,
  heartLandmarks,
  type HeartModel,
  type HeartPose,
} from '@/simulator/anatomy/heartModel';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { measureFlowPeaks } from '@/simulator/cardiac-cycle/flowPeaks';
import { dopplerAudioInput, stripClickStrike } from '@/simulator/doppler/audio/dopplerAudioModel';
import type { ColorField } from '@/simulator/doppler/color/colorDoppler';
import { buildDopplerPerfFrame, isDopplerModality } from '@/simulator/doppler/dopplerPerf';
import {
  buildFlowParams,
  type FlowFieldParams,
} from '@/simulator/doppler/flow-primitives/flowField';
import { spectralRange } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth, type StructuredEchoTruth } from '@/simulator/hemodynamics/groundTruth';
import {
  beamFrameFromPose,
  contactQuality,
  poseFromControl,
  type BeamFrame,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { AtlasRenderer, AtlasRenderer as AtlasBackend } from '@/simulator/renderer/atlas/atlasRenderer';
import { acquisitionFrameRate, cadenceHz, formingCadenceSpec } from '@/simulator/renderer/frameRate';
import { createWebgl2Renderer, type Webgl2Renderer } from '@/simulator/renderer/gpu/webgl2Renderer';
import { isStripModality } from '@/simulator/renderer/modality';
import {
  applyConsole,
  createConsoleState,
  NO_ARTIFACTS,
  persistenceOverTime,
  type ArtifactSettings,
  type ConsoleState,
} from '@/simulator/renderer/postprocess/consolePipeline';
import { resetRefinerHistory } from '@/simulator/renderer/postprocess/neuralRefiner';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import {
  caseArtifactLevels,
  consoleArtifacts,
  scenePhysicsFor,
  type ArtifactLevels,
} from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  polarSpecFor,
  type AcquisitionSettings,
  type PolarFrame,
  type PolarFrameSpec,
  type RendererBackend,
  type RenderHints,
  type Scene,
  type ScenePhysics,
} from '@/simulator/renderer/types';
import { analyzeView, shadowMask, windowFromSkin, type ViewAnalysis } from '@/simulator/view-recognition/viewQuality';
import { sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { constrainAcquisition } from './acquisitionInput';
import {
  analysisSettingsKey,
  artifactOverridesKey,
  patientModelKey,
  persistenceSettingsKey,
  probeKey,
  refinerHistoryKey,
} from './acquisitionKeys';
import { buildChainedBeatTables, computePhaseMarks } from './beatChaining';
import { BeatHistory } from './beatHistory';
import { CineBuffer, type CineFrame, type FrameFormation } from './cineBuffer';
import { ColorFieldDriver } from './colorFieldDriver';
import { buildColorStepCtx, ensureFrozenColorField, stepLiveColorFrame } from './colorStepRunner';
import {
  buildCoreScene,
  buildStripCtx,
  HeartPoseBinCache,
  type CoreBeatContext,
} from './coreSceneBuilder';
import { EcgRing } from './ecgRing';
import { ExperimentalLoaders } from './experimentalLoaders';
import { FrameCompositor } from './frameCompositor';
import { GPU_LOST, GpuRecovery, type GpuFactory } from './gpuRecovery';
import { populateLvSegmentsFromStructure } from './lvSegmentPopulate';
import { MMODE_TRACE_SHARE, STRIP_TICK_HZ } from './mmodeStrip';
import {
  type PhaseMarks,
  type QualityTier,
  type SimInput,
  type SimOutput,
  type SimRequest,
  type SimResponse,
  type StripInfo,
} from './protocol';
import { resolveQualityTier } from './quality';
import { routeSimRequest } from './requestRouter';
import { polarFrameMatchKey, StripEngine, type StripCtx } from './stripEngine';

const PERSISTENCE_JUMP_COS = Math.cos((7 * Math.PI) / 180);
const PERSISTENCE_JUMP_CM = 0.45;

/**
 * Headless simulator (spec 32 data flow). Runs in a Web Worker in the app and directly in tests.
 * Owns: case models, cardiac clock, renderer backend, console state, cine ring, Doppler strips,
 * ECG ring and view analysis. The UI only sends inputs and draws outputs + overlays.
 */
export class SimulatorCore {
  private readonly sourceCase: CaseDefinition;
  private effectiveCase: CaseDefinition;
  get caseDef(): CaseDefinition { return this.effectiveCase; }
  truth: StructuredEchoTruth;
  truthVersion = 0;
  private thorax: ThoraxModel;
  private heart: HeartModel;
  private tables: BeatTables;
  /** Tables at the case's heart rate: the ground truth and, in atrial fibrillation, the orifice every beat fills through. */
  private nominalTables: BeatTables;
  private tablesBeat = -1;
  /** Input to the current chained beat, for re-sampling when respiration changes mid-beat. */
  private previousBeatTables?: BeatTables;
  private tablesVersion = 0;
  private clock: CardiacClock;
  private flow: FlowFieldParams;
  private beatHistory = new BeatHistory<CoreBeatContext>();
  private procedural = new ProceduralSliceRenderer();
  /** Lazy loader for the experimental Cole convolution image formation (decision 354). */
  private experimental: ExperimentalLoaders;
  /** The CPU tracer of review mode's point explanation (decision 340), made on first use. */
  private explainTracer: ProceduralSliceRenderer | null = null;
  private atlas: AtlasRenderer;
  private backend: RendererBackend;
  /** WebGL2 port of the procedural renderer; null when unavailable (reason in `gpuReason`). */
  private gpu: Webgl2Renderer | null;
  /** 'ok' with the port; otherwise why the CPU tracer forms the frames: the start's reason, or `GPU_LOST` until it is back. */
  private gpuReason: string;
  /** Brings the port back after its context was lost (suspend, GPU process restart) instead of keeping the CPU tracer. */
  private gpuRecovery: GpuRecovery;
  /** The context the `gpuContext` dev request lost, to restore it: WEBGL_lose_context is null on a lost context. */
  private devLostContext: WEBGL_lose_context | null = null;
  private tier: QualityTier = 'medium';
  private consoleState: ConsoleState;
  private artifactLevels: ArtifactLevels = { sideLobe: 0, mirror: 0, beamWidth: 0, clutter: 0 };
  private artifacts: ArtifactSettings = NO_ARTIFACTS;
  private caseArtifacts: ArtifactLevels = this.artifactLevels;
  private input: SimInput;
  /** Counts `setInput` calls: the client sends an input only when one of its fields changed. */
  private inputVersion = 0;
  /**
   * What the frozen frame on screen was composed from (selected frame, input, strip history), '' when none is. While it
   * holds, a frozen tick has nothing new to show: every 80 ms tick composed and transferred the whole frame again while
   * the learner measured on it, 12.5 times a second (5 ms and 3.4 MB a time at 1024×820 in 2D; under 1 µs now).
   */
  private frozenShown = '';
  /** Frames acquired while the main thread still had two to draw, and so not composed (`stats.dropped`). */
  private framesNotPresented = 0;
  private acquisitionModality: SimInput['modality'];
  private displayedFrame: CineFrame | undefined;
  private frame: PolarFrame | null = null;
  private display: Uint8ClampedArray | null = null;
  private colorDriver = new ColorFieldDriver();
  private colorFps = 0;
  private lastAcquisitionFps = 0;
  private displayOnGpu = false;
  private dopplerOnGpu = false;
  private transCodeScratch: Uint8Array = new Uint8Array(0);
  private shadowScratch: Uint8Array = new Uint8Array(0);
  private cine = new CineBuffer();
  private frameId = 0;
  private timeS = 0;
  private frameAccumulator = 0;
  private probeFramePending = false;

  /** A physical movement needs a new B-mode acquisition as soon as the display can accept it. */
  get needsProbeFrame(): boolean { return this.probeFramePending; }
  private frameIntervalS = 1 / 30;
  private lastFrameTimeS = NaN;
  private lastPersistence = 0;
  private prevPersistenceKey = '';
  private prevRefinerKey = '';
  private prevArtifactKey = '';
  private lastAnalysis: ViewAnalysis | null = null;
  private analysisCounter = 0;
  /**
   * The analysis the tutor shows (score ring, hints, «Por qué»). While the acquisition changes it is the newest; at a
   * still one it changes once per beat, to the median-score analysis of the beat just ended: analysed at whatever phase
   * the 5-frame schedule lands on, the HOCM A4C preset swung 79-96 and its hints changed 7 times in 14 analyses. Scoring
   * keeps reading every analysis (`lastAnalysis`).
   */
  private tutorAnalysis: ViewAnalysis | null = null;
  private beatAnalyses: ViewAnalysis[] = [];
  private analysisKey = '';
  private analysisPoseKey = '';
  private analysisBeat = -1;
  private analysisFresh = true;
  private analysisSettling = false;
  /** Experimental assets arrived so far: each changes what the beam meets, so the tutor's analysis starts over. */
  private assetVersion = 0;
  /** The learner's session the frames are acquired in (`SimInput.sessionEpoch`). */
  private sessionEpoch = 0;
  private ecgRing = new EcgRing();
  private strips = new StripEngine();
  /** The strips start a new acquisition at the next live step (`restartStrips`): what the beam meets changed while frozen. */
  private stripsRestartPending = false;
  private poseCache = new HeartPoseBinCache();
  private patientKey = '';
  private compositor = new FrameCompositor();
  private modelVersion = 0;
  /**
   * Session-held preset reference whose clinical framing departs from its canonical pose:
   * `rv-focused` (`focusAnalyticRightVentricle`, turned 6–12° toward the RV).
   * Kept for the matching patient state in this session only; cleared on `newSession`.
   */
  private presetReferences = new Map<string, { control: ProbeControl; patientKey: string }>();
  /**
   * The planes the router last aimed for a one-click chamber measurement, by view, with the patient state they were
   * aimed in: the LA-focused A4C/A2C of the LA volume (`focus: 'la'`) and the RV-focused plane of the RA area
   * (`focus: 'ra'`, 7.2° off the view's preset plane in inferior RWMA and PH). While the probe holds one, the view's
   * manipulation hints do not turn it away (`AnalyzeInput.heldAimViewId`). This session only, as the RV-focused preset.
   */
  private measurementAims = new Map<string, { control: ProbeControl; patientKey: string }>();
  private lastOutputBeam: BeamFrame | null = null;
  private lastSector: (SectorMapping & { x: number; y: number }) | null = null;
  private lastStrip: StripInfo | null = null;
  private timing = {
    renderFrameMs: 0,
    compositeMs: 0,
    analysisMs: 0,
    consoleMs: 0,
    cineMs: 0,
    presentMs: 0,
    overlayColorMs: 0,
  };
  private lastColorStepMs = 0;
  private prevBeam: BeamFrame | null = null;
  private stationaryFrames = 0;
  private frameBudgetMs = 25;
  private disposed = false;
  private artifactKey = 'none';
  private framePoseKey = '';

  constructor(caseDef: CaseDefinition, input: SimInput, options: SimulatorCoreOptions = {}) {
    this.sourceCase = caseDef;
    // An experimental image-formation asset arriving (the Cole kernels) changes what the beam meets:
    // invalidate cached frames and restart strips so every ray reflects the active kernel.
    this.experimental = new ExperimentalLoaders(() => {
      if (this.disposed) return;
      this.assetVersion++;
      this.atlas.invalidate();
      this.resetRefinerHistoryState();
      this.restartStrips(this.input.frozen);
    });
    this.input = constrainAcquisition(input);
    this.acquisitionModality = input.modality;
    this.sessionEpoch = input.sessionEpoch ?? 0;
    const models = buildCaseModels(caseDef, input.patient, input.windowDifficulty);
    this.effectiveCase = models.caseDef;
    this.thorax = models.thorax;
    this.heart = models.heart;
    this.tables = models.tables;
    this.patientKey = patientModelKey(input);
    this.artifactKey = artifactOverridesKey(input.artifactOverrides);
    this.nominalTables = this.tables;
    this.clock = new CardiacClock(caseDef.rhythm, caseDef.seed);
    this.truth = this.clinicalTruth(input.patient);
    this.syncBeatTables(false);
    this.consoleState = createConsoleState(caseDef.seed);
    this.caseArtifacts = caseArtifactLevels(caseDef);
    this.applyArtifactOverrides(input.artifactOverrides);
    const createGpu = options.createGpu ?? createWebgl2Renderer;
    this.gpuRecovery = new GpuRecovery(createGpu, options.now ?? (() => performance.now()));
    const g = createGpu();
    this.gpu = g.renderer;
    this.gpuReason = g.reason;
    this.atlas = new AtlasRenderer(this.gpu ?? this.procedural, caseDef.seed);
    this.backend = this.pickBackend(input.rendererBackend);
    this.flow = this.buildFlow();
    this.rememberBeat();
  }

  private clinicalTruth(patient: SimInput['patient']): StructuredEchoTruth {
    // Descending-aorta reference velocity depends on thoracic geometry. Never
    // grade against the simulated wall thickness, even after toggling breathing.
    const { heart, thorax } = this.caseDef === this.sourceCase
      ? { heart: this.heart, thorax: this.thorax }
      : buildCaseModels(this.sourceCase, patient);
    return computeGroundTruth(this.sourceCase, this.nominalTables, {
      breathing: patient.respiration === 'free-breathing', heart, thorax,
    });
  }

  private applyArtifactOverrides(o: SimInput['artifactOverrides']): void {
    this.artifactLevels = o ?? this.caseArtifacts;
    this.artifacts = consoleArtifacts(this.artifactLevels);
  }

  private pickBackend(kind: SimInput['rendererBackend']): RendererBackend {
    if (kind === 'procedural') return this.procedural;
    if (kind === 'webgl2') return this.gpu ?? this.procedural;
    return this.atlas;
  }

  private syncBeatTables(rebuildFlow = true): void {
    const c = this.clock.current;
    const breathing = this.input.patient.respiration === 'free-breathing';
    if (
      (this.caseDef.rhythm.type !== 'atrial-fibrillation' && !breathing) ||
      c.beatIndex === this.tablesBeat
    )
      return;
    this.previousBeatTables = this.tables;
    this.tables = buildChainedBeatTables(
      this.caseDef,
      c,
      this.timeS,
      breathing,
      this.tables,
      this.nominalTables,
    );
    this.tablesBeat = c.beatIndex;
    this.tablesVersion++;
    if (rebuildFlow) this.flow = this.buildFlow();
  }

  private buildFlow(): FlowFieldParams {
    heartLandmarks(this.heart);
    computeHeartPose(this.heart, cycleStateAt(this.tables, 0));
    const flow = buildFlowParams(this.caseDef, this.heart, this.tables, this.thorax);
    // a breathing (or chained AF) beat: the venous D waves follow its inflow against the nominal beat's peaks
    if (this.tables !== this.nominalTables) flow.venousReferencePeaks = measureFlowPeaks(this.nominalTables);
    return flow;
  }

  private rememberBeat(): void {
    this.beatHistory.remember(this.clock.current, {
      tables: this.tables,
      flow: this.flow,
      tablesVersion: this.tablesVersion,
      heart: this.heart,
      thorax: this.thorax,
    });
  }

  private stripCtx(): StripCtx {
    const c = this.clock.current;
    return {
      ...buildStripCtx({
        input: this.input,
        caseDef: this.caseDef,
        heart: this.heart,
        tables: this.tables,
        flow: this.flow,
        timeS: this.timeS,
        modelVersion: this.modelVersion,
        tablesVersion: this.tablesVersion,
        phaseNow: c.phase,
        rrS: c.rrS,
        procedural: this.procedural,
        beatHistory: this.beatHistory,
        poseCache: this.poseCache,
        sceneAt: (h, hp, th, t) => this.sceneAt(h, hp, th, t),
        scene: (ph) => this.scene(ph),
        physics: () => this.physics(),
      }),
      polarFrame: this.frame,
      polarFrameKey: this.framePoseKey,
      polarAcquisition: this.cine.newest,
    };
  }

  setInput(input: SimInput): void {
    if (input.frozen || input.paused || input.modality !== '2d' || this.input.modality !== '2d') {
      this.probeFramePending = false;
    } else if (input.probe !== this.input.probe && probeKey(input.probe) !== probeKey(this.input.probe)) {
      this.probeFramePending = true;
    }
    const sessionEpoch = input.sessionEpoch ?? 0;
    const newSession = sessionEpoch !== this.sessionEpoch;
    // A frozen console still owns the acquired thorax and strip. A pending
    // window change takes effect on the first live input in the same study.
    if (input.frozen && !newSession && input.windowDifficulty !== this.input.windowDifficulty) {
      input = { ...input, windowDifficulty: this.input.windowDifficulty };
    }
    const windowChanged = (input.windowDifficulty ?? 'case') !== (this.input.windowDifficulty ?? 'case');
    const key = patientModelKey(input);
    if (key !== this.patientKey) {
      const postureChanged = input.patient.position !== this.input.patient.position;
      const models = buildCaseModels(this.sourceCase, input.patient, input.windowDifficulty);
      this.effectiveCase = models.caseDef;
      this.thorax = models.thorax;
      this.heart = models.heart;
      const wasBreathing = this.tables.ivcCollapse !== null;
      const nowBreathing = input.patient.respiration === 'free-breathing';
      if (wasBreathing !== nowBreathing) {
        // Rebuild this RR from the same predecessor. Chaining it onto itself would
        // advance preload twice, and waiting for the next R wave leaves stale AF flow.
        const beat = this.clock.current;
        const af = this.caseDef.rhythm.type === 'atrial-fibrillation';
        const prev = af ? this.previousBeatTables ?? this.nominalTables : this.nominalTables;
        this.tables = af || nowBreathing
          ? buildChainedBeatTables(this.caseDef, beat, this.timeS, nowBreathing, prev, this.nominalTables)
          : this.nominalTables;
        this.tablesBeat = af || nowBreathing ? beat.beatIndex : -1;
        this.tablesVersion++;
        this.truth = this.clinicalTruth(input.patient);
        this.truthVersion++;
      }
      this.flow = this.buildFlow();
      this.rememberBeat();
      this.atlas.invalidate();
      // Reacquire immediately, before any deferred Color pass can reuse an old G-buffer.
      if (windowChanged) this.frame = null;
      if (postureChanged || windowChanged) {
        // Switching physical patient posture (e.g. left-lateral <-> subcostal-supine) invalidates
        // prior-window cine frames so scrubbing Subcostal-IVC/4C never resurrects stale apical/PLAX frames,
        // while keeping expiration + inspiratory sniff frames intact within subcostal-supine.
        this.cine.clear();
        this.displayedFrame = undefined;
        this.lastAnalysis = null;
        this.tutorAnalysis = null;
        this.beatAnalyses = [];
        this.analysisKey = '';
        this.analysisPoseKey = '';
        this.analysisFresh = true;
        this.analysisSettling = false;
        this.analysisCounter = 0;
        this.prevPersistenceKey = '';
        this.prevRefinerKey = '';
        this.prevArtifactKey = '';
        this.resetRefinerHistoryState();
      }
      this.patientKey = key;
      this.modelVersion++;
    }
    if (input.rendererBackend !== this.input.rendererBackend) {
      this.backend = this.pickBackend(input.rendererBackend);
    }
    if ((input.imageFormation ?? 'lattice') !== (this.input.imageFormation ?? 'lattice')) {
      this.atlas.invalidate();
      this.resetRefinerHistoryState();
    }
    const nextArtifactKey = artifactOverridesKey(input.artifactOverrides);
    if (nextArtifactKey !== this.artifactKey) {
      this.artifactKey = nextArtifactKey;
      this.applyArtifactOverrides(input.artifactOverrides);
    }
    if (newSession) {
      // a new session (an exam started on the case in practice, decision 235) acquires from scratch: the view analysed
      // in the last one was still attached to the next frames and scored in the new one (A4C 97 the instant an exam
      // began), and its cine and strips were there to scroll back to and measure
      this.sessionEpoch = sessionEpoch;
      this.lastAnalysis = null;
      this.tutorAnalysis = null;
      this.beatAnalyses = [];
      this.analysisKey = '';
      this.analysisPoseKey = '';
      this.analysisFresh = true;
      this.analysisSettling = false;
      this.analysisCounter = 0;
      this.prevPersistenceKey = '';
      this.prevRefinerKey = '';
      this.prevArtifactKey = '';
      this.resetRefinerHistoryState();
      this.cine.clear();
      this.displayedFrame = undefined;
      // no preset was pressed in the new session (an exam has none): its views are scored against the canonical planes
      this.presetReferences.clear();
      this.measurementAims.clear();
    }
    if (this.input.frozen && !input.frozen && this.input.cineOffset !== 0) {
      // Unfreezing after scrubbing away from the newest cine frame breaks temporal continuity for v11's 4-frame ring.
      this.resetRefinerHistoryState();
    }
    if (newSession || windowChanged || (!input.frozen && input.modality !== this.acquisitionModality)) {
      this.strips.reset();
      this.colorDriver.resetHistory();
      this.gpu?.resetDopplerHistory();
      this.dopplerOnGpu = false;
      this.resetRefinerHistoryState();
      this.acquisitionModality = input.modality;
    }
    this.input = constrainAcquisition(input);
    this.inputVersion++;
  }

  /**
   * What the beam meets changed (an experimental asset arrived, another heart): the strips start a new acquisition, at
   * once when live and at the next live step when frozen, as a change of modality waits for the unfreeze. The frozen strip
   * is what the learner measures on: reset under it, it was drawn no more (0 columns over the frozen frame) and the
   * auto-trace answered nothing until the image was live again. A new session still resets at once: nothing of the last
   * one is measured in it.
   */
  private restartStrips(frozen: boolean): void {
    if (frozen) this.stripsRestartPending = true;
    else this.strips.reset();
  }

  recycle(buffer: ArrayBuffer): void {
    this.compositor.recycle(buffer);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.gpu?.dispose();
    this.gpu = null;
    this.gpuRecovery.dispose();
    this.atlas.invalidate();
    this.compositor.clear();
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  /** Frames acquired but not composed because the main thread had not drawn the ones in flight. */
  get droppedFrames(): number {
    return this.framesNotPresented;
  }

  /**
   * Advance simulation by dt seconds. Returns an output when a new composite frame is ready. `present` false: the main
   * thread has yet to draw the frames in flight, so the acquisition goes on (clock, strips, cine) but nothing is composed
   * — the worker composed such frames, bitmap and all, and then dropped them.
   */
  step(dtS: number, present = true, options?: { render2d?: boolean }): SimOutput | null {
    if (this.disposed) return null;
    const tStepStart = performance.now();
    const inp = this.input;
    const dt = Math.min(0.1, Math.max(0, dtS));
    // A context lost since the last step is seen here, before the tier is resolved: the CPU tracer's first frame is formed
    // at medium («auto»), not at the calibrated tier (about 40 ms instead of 170 in Node; about a second in a browser, as
    // quality.ts says). The port comes back here too, so the frame of the return is at the calibrated tier, and when the
    // browser has restored the context by now the loss costs no CPU frame at all. Nothing to do on a machine without it.
    // Frozen too, though nothing is formed then (the frozen frame is composed on the CPU from the cine): the frozen branch
    // returned first, and a context lost while the learner measured was seen only on unfreezing. The HUD said «gpu ok»
    // meanwhile, a restoration waited for the unfreeze, and the first attempt came a second after it instead of a second
    // after the loss: unfrozen a minute later, a second of CPU-traced frames at medium (20 at 50 ms steps), none now.
    if (this.gpu?.contextLost) this.dropGpu();
    if (!this.gpu) this.recoverGpu();
    if (inp.frozen) return present ? this.frozenOutput() : null;
    if (this.stripsRestartPending) {
      this.stripsRestartPending = false;
      this.strips.reset();
    }
    this.strips.resetStepTiming();
    this.lastColorStepMs = 0;
    const formsOnGpu = this.gpu !== null && this.backend !== this.procedural;
    const tier = resolveQualityTier(inp.quality, formsOnGpu);
    this.tier = tier;
    const spec = polarSpecFor(inp.settings, tier);
    const isStrip = isStripModality(inp.modality);
    // A resident Doppler pass estimates the receive grid in parallel. The transmit packets
    // have already been charged by acquisitionFps; the serial fallback also budgets its CPU work.
    const parallelColor =
      inp.modality === 'color' && this.dopplerOnGpu && this.backend !== this.procedural;
    const serialColorLines =
      inp.modality === 'color' && !parallelColor
        ? Math.round(
            ((inp.color.boxThetaMaxRad - inp.color.boxThetaMinRad) / spec.sectorRad) * spec.lines,
          )
        : 0;
    const acquisitionFps = this.acquisitionFps();
    const fps = cadenceHz(
      formingCadenceSpec(inp.settings, tier, formsOnGpu),
      acquisitionFps,
      serialColorLines,
    );
    this.lastAcquisitionFps = acquisitionFps;
    this.colorFps = inp.modality === 'color' ? acquisitionFps : 0;
    const beam = beamFrameFromPose(
      poseFromControl(this.thorax, inp.probe),
      contactQuality(inp.probe.pressure),
    );
    const pre = this.clock.current;
    const previousTablesVersion = this.tablesVersion;
    this.rememberBeat();
    const post = this.clock.advance(dt);
    this.timeS += dt;
    this.syncBeatTables();
    this.rememberBeat();
    if (this.tablesVersion !== previousTablesVersion) this.atlas.invalidate();
    this.ecgRing.advance(
      pre.timeInBeatS,
      pre.rrS,
      dt,
      this.timeS,
      this.cine.oldest?.timeS,
      this.caseDef.rhythm,
      pre.beatIndex,
      this.caseDef.seed,
      post.beatIndex !== pre.beatIndex ? post : undefined,
    );
    const ammActive = inp.modality === 'm-mode' && Boolean(inp.anatomicalMmode?.enabled);
    const curFrameKey = ammActive
      ? polarFrameMatchKey(beam, spec, this.physics(), inp.anatomy ?? 'analytic', this.modelVersion)
      : '';
    const needAmmFrame = ammActive &&
      (!this.frame || this.frame.amplitudeAvailable === false || this.framePoseKey !== curFrameKey);
    this.frameAccumulator += dt;
    const frameInterval = 1 / fps;
    this.frameIntervalS = frameInterval;
    this.frameBudgetMs = 600 * frameInterval;
    let produced = false;
    let bmodeRenderMs = 0;
    const renderBmode = () => {
      this.frameAccumulator = Math.min(
        frameInterval,
        Math.max(0, this.frameAccumulator - frameInterval),
      );
      const gateBefore = this.strips.lastStepTiming.gateInfoMs;
      const t0 = performance.now();
      this.renderFrame(beam, spec);
      this.timing.renderFrameMs = performance.now() - t0;
      // forming the frame took all of renderFrame, its copy to the cine included: known only now that it is kept, and
      // kept with the rest of how it was formed, so the frozen frame states its own cost and not the last live frame's
      const formed = this.cine.newest!;
      formed.formation = {
        ...formed.formation,
        renderFrameMs: this.timing.renderFrameMs,
        cineMs: this.timing.cineMs,
      };
      const gateInRender = this.strips.lastStepTiming.gateInfoMs - gateBefore;
      bmodeRenderMs = Math.max(0, this.timing.renderFrameMs - this.lastColorStepMs - gateInRender);
      if (present) this.probeFramePending = false;
      produced = true;
    };
    if (needAmmFrame) {
      // Align strip historyId before capturing the fresh 2D frame, then render the 2D polar frame
      // BEFORE AMM traces its pulses so a probe/spec change cannot reuse stale shadowing.
      this.strips.syncAcquisition(dt, spec, this.stripCtx());
      renderBmode();
    }
    // the trace budget is a share of the step, which a strip takes at the 2D cadence or at the strip tick if faster
    if (isStrip)
      this.strips.advance(
        dt,
        beam,
        spec,
        (MMODE_TRACE_SHARE * 1000) / Math.max(fps, STRIP_TICK_HZ),
        this.stripCtx(),
      );
    const due = parallelColor
      ? this.frameAccumulator + 1e-9 >= frameInterval
      : this.frameAccumulator >= frameInterval * 0.85;
    const render2d = options?.render2d !== false || present || !isStrip || needAmmFrame;
    // The strip can advance between B-mode ticks. A new ray needs a matching frame
    // on its first presentation, or the compositor hides the sweep throughout a drag.
    const stripChanged = present && isStrip && this.cine.newest?.acquisition.stripAcquisitionId !== this.strips.historyId;
    const sectorChanged = !this.frame || this.frame.spec.sectorRad !== spec.sectorRad || this.frame.spec.depthCm !== spec.depthCm;
    if (!produced && render2d && (due || sectorChanged || stripChanged || (present && this.probeFramePending))) {
      renderBmode();
    } else if (!produced && !render2d && due) {
      this.frameAccumulator = Math.min(
        frameInterval,
        Math.max(0, this.frameAccumulator - frameInterval),
      );
    }
    // Independent Deferred Doppler Re-shading: if Doppler-only console settings changed between
    // B-mode acquisition ticks, re-shade Doppler directly on GPU against the resident Polar G-Buffer
    // and re-present without re-running B-mode anatomical raymarching.
    let dopplerReshaded = false;
    if (
      !produced &&
      !isStrip &&
      inp.modality === 'color' &&
      this.displayOnGpu &&
      this.dopplerOnGpu &&
      this.gpu?.gbuffer.ready &&
      this.frame
    ) {
      const acquiredPrev = this.cine.newest;
      const phaseUse = acquiredPrev ? acquiredPrev.phase : this.clock.current.phase;
      const beamUse = acquiredPrev ? acquiredPrev.beam : beam;
      const specUse = acquiredPrev ? acquiredPrev.spec : spec;
      const sceneUse = acquiredPrev ? acquiredPrev.scene : this.scene(phaseUse);
      const tReshade = performance.now();
      dopplerReshaded = this.colorDriver.reshadeDeferredGpu(
        buildColorStepCtx({
          frame: this.frame,
          scene: sceneUse,
          heart: sceneUse.heart,
          flow: acquiredPrev?.flow ?? this.flow,
          tables: acquiredPrev?.tables ?? this.tables,
          beam: beamUse,
          spec: specUse,
          phase: phaseUse,
          input: inp,
          modelVersion: this.modelVersion,
          timeS: this.timeS,
          frameIntervalS: this.frameIntervalS,
          seed: this.caseDef.seed,
        }),
        this.gpu,
      );
      if (dopplerReshaded) this.lastColorStepMs += performance.now() - tReshade;
      if (this.gpu.contextLost) this.dropGpu();
    }
    if (!produced && !isStrip && !dopplerReshaded) return null;
    if (!present) {
      this.framesNotPresented++;
      return null;
    }
    const t1 = performance.now();
    const acquired = this.cine.newest;
    const out = this.composite(acquired?.beam ?? beam, acquired?.spec ?? spec, false, acquired);
    this.timing.compositeMs = performance.now() - t1;
    // the sound follows the newest column of the strip; its valve clicks come from every column since the last frame
    if (out && isStrip && this.strips.spectrumClickWeight !== undefined) {
      out.spectrumClickWeight = this.strips.spectrumClickWeight;
    }
    const fresh = out && isStrip ? this.strips.takeNewColumns() : null;
    if (out && fresh?.columns.length) {
      const audio = dopplerAudioInput(out);
      out.spectrumClick = stripClickStrike(fresh, audio.vMin, audio.vMax, audio.f0Hz, audio.opts);
      if (fresh.audioColumnCount > 0) {
        out.spectrumAudioBatch = {
          columns: fresh.audioColumns,
          columnCount: fresh.audioColumnCount,
          columnClickWeights: fresh.audioColumnClickWeights,
          columnDtS: fresh.columnDtS,
          burstDurationS: fresh.columns.length * fresh.columnDtS,
          clicks: fresh.audioClicks,
        };
      }
    }
    if (out && isDopplerModality(inp.modality)) {
      const totalMs = performance.now() - tStepStart;
      const colorDopplerMs =
        this.lastColorStepMs + this.timing.overlayColorMs + this.strips.lastCmmColorMs;
      out.dopplerPerf = buildDopplerPerfFrame({
        frameId: out.frameId,
        modality: inp.modality,
        totalMs,
        spectral: this.strips.lastStepTiming,
        colorDopplerMs,
        bmodeRenderMs,
      });
    }
    return out;
  }

  private acquisitionFps(): number {
    const inp = this.input;
    // the 2D's share of the transmit time in this modality: the schedule the HUD's MI and TI are computed with
    return acquisitionFrameRate(
      inp.settings,
      inp.modality === 'color' ? inp.color : undefined,
      inp.modality,
    );
  }

  /**
   * The port's context was lost: the frames go to the CPU tracer, and the lost renderer to the recovery, which disposes it
   * once replaced or given up. Before, it was only dropped: never disposed (its listener stayed on the canvas) and never
   * rebuilt, so the session kept the CPU tracer, at medium quality, until the case was reloaded.
   */
  /** Invalidate EchoRealNet-GL v11's 4-frame pre-refiner temporal ring across both CPU and GPU paths. */
  private resetRefinerHistoryState(): void {
    if (this.consoleState.refinerHistory) resetRefinerHistory(this.consoleState.refinerHistory);
    this.consoleState.gpuRefinerHistory = false;
    this.prevRefinerKey = '';
  }

  private dropGpu(): void {
    if (this.gpu) this.gpuRecovery.lost(this.gpu);
    this.gpu = null;
    this.gpuReason = GPU_LOST;
    this.resetRefinerHistoryState();
    this.switchBackendSource(this.procedural);
  }

  /** The port is back: a new atlas over it, the calibrated tier from this step on, and the HUD's warning gone. */
  private recoverGpu(): void {
    const renderer = this.gpuRecovery.poll();
    if (!renderer) return;
    this.gpu = renderer;
    this.gpuReason = 'ok';
    this.switchBackendSource(renderer);
  }

  /**
   * The port's state now, apart from how the frame shown was formed (`stats.gpuLive`): 'ok', lost (the attempt next, or
   * given up), or, on a machine without it, why there is none. Part of the frozen key: the HUD over a frozen frame follows
   * the port (the tip over one the CPU tracer formed, the badge over one the GPU formed), the frame's own unchanged.
   */
  private get gpuLive(): string {
    return this.gpu ? 'ok' : (this.gpuRecovery.status ?? this.gpuReason);
  }

  /**
   * The image source changes between the port and the CPU tracer: a fresh atlas over it (no frame cached from the other
   * one), and a colour field that starts again. The deferred Doppler's phasor history died with the lost context, and the
   * CPU field still held whatever it had before the GPU took over: shown as it was on the frames it is not recomputed
   * (every other one), and blended by persistence into the next.
   */
  private switchBackendSource(source: RendererBackend): void {
    this.atlas = new AtlasRenderer(source, this.caseDef.seed);
    this.backend = this.pickBackend(this.input.rendererBackend);
    this.displayOnGpu = false;
    this.dopplerOnGpu = false;
    this.colorDriver.resetHistory();
  }

  private physics(timeS = this.timeS): ScenePhysics {
    return scenePhysicsFor(this.caseDef, this.input.settings, {
      artifacts: this.artifactLevels,
      timeS,
    });
  }

  /** The scene of the frames now: the current beat's heart at `phase`. */
  private scene(phase: number): Scene {
    const state = cycleStateAt(this.tables, phase, this.flow.flowPeaks);
    return this.sceneAt(this.heart, computeHeartPose(this.heart, state, this.clock.current.beatIndex), this.thorax, this.timeS);
  }

  private sceneAt(
    heart: HeartModel,
    heartPose: HeartPose,
    thorax: ThoraxModel,
    timeS: number,
  ): Scene {
    return buildCoreScene(
      heart,
      heartPose,
      thorax,
      timeS,
      this.input,
      this.physics(timeS),
      this.experimental,
    );
  }

  async coleReady(): Promise<void> {
    await this.experimental.coleReady(this.input.imageFormation);
  }

  private renderFrame(beam: BeamFrame, spec: PolarFrameSpec): void {
    const inp = this.input;
    if (
      !this.frame ||
      this.frame.spec.lines !== spec.lines ||
      this.frame.spec.samples !== spec.samples ||
      this.frame.spec.depthCm !== spec.depthCm ||
      this.frame.spec.sectorRad !== spec.sectorRad
    ) {
      this.frame = allocPolarFrame(spec);
      this.display = new Uint8ClampedArray(spec.lines * spec.samples);
      this.consoleState = createConsoleState(this.caseDef.seed);
      this.colorDriver.resize(spec.lines * spec.samples);
      this.lastFrameTimeS = NaN;
      this.prevPersistenceKey = '';
      this.prevRefinerKey = '';
      this.prevArtifactKey = '';
    }
    this.frame.spec = spec;
    const elapsed = Number.isFinite(this.lastFrameTimeS)
      ? this.timeS - this.lastFrameTimeS
      : this.frameIntervalS;
    this.lastFrameTimeS = this.timeS;
    const phase = this.clock.current.phase;
    const scene = this.scene(phase);
    const previous = this.cine.newest;
    // Implicit UI `neuralRealism` only activates on the WebGL2 GPU path (<1 ms); explicit
    // `settings.neuralRefiner` always runs on both GPU and CPU to preserve 1:1 parity in tests/debug.
    const gpuAvailable =
      this.gpu !== null && !this.gpu.contextLost && this.backend !== this.procedural;
    const refinerFromPref = inp.settings.neuralRefiner === undefined && Boolean(inp.neuralRealism);
    const effectiveRefiner =
      inp.settings.neuralRefiner ?? (refinerFromPref && gpuAvailable ? 1 : 0);
    const effectiveNeuralStyle = inp.settings.neuralStyle ?? inp.neuralStyle ?? 'vivid';
    const pKey = persistenceSettingsKey(
      effectiveRefiner !== (inp.settings.neuralRefiner ?? 0) ||
        effectiveNeuralStyle !== (inp.settings.neuralStyle ?? 'vivid')
        ? { ...inp.settings, neuralRefiner: effectiveRefiner, neuralStyle: effectiveNeuralStyle }
        : inp.settings,
    );
    const rKey = refinerHistoryKey(inp.settings);
    const poseFits = Boolean(
      previous &&
        previous.acquisition.modelVersion === this.modelVersion &&
        previous.scene.imageFormation === scene.imageFormation &&
        this.artifactKey === this.prevArtifactKey &&
        distance(previous.beam.origin, beam.origin) <= PERSISTENCE_JUMP_CM &&
        dot(previous.beam.forward, beam.forward) >= PERSISTENCE_JUMP_COS &&
        dot(previous.beam.lateral, beam.lateral) >= PERSISTENCE_JUMP_COS,
    );
    // An abrupt move between windows/presets or a pre-grayMap console/artifact edit must not mix echoes from different planes or calibrations.
    const historyFits = poseFits && pKey === this.prevPersistenceKey;
    const acquiredIntervalS =
      this.lastAcquisitionFps > 0 ? 1 / this.lastAcquisitionFps : this.frameIntervalS;
    // Allow an ordinary unfreeze tick from the 80 ms frozen worker timer (step clamps dt <= 100 ms)
    // without breaking temporal continuity, while resetting on genuine multi-frame B-mode gaps (> 120 ms)
    // or non-positive elapsed time.
    const maxRefinerGapS = Math.max(0.12, 2.5 * Math.max(this.frameIntervalS, acquiredIntervalS));
    const refinerFits =
      poseFits && rKey === this.prevRefinerKey && elapsed > 0 && elapsed <= maxRefinerGapS;
    if (!refinerFits) {
      if (this.consoleState.refinerHistory) resetRefinerHistory(this.consoleState.refinerHistory);
      this.consoleState.gpuRefinerHistory = false;
    }
    this.prevPersistenceKey = pKey;
    this.prevRefinerKey = rKey;
    this.prevArtifactKey = this.artifactKey;
    // The setting weighs the history per acquired frame, not per formed one: at the 27.3 Hz high-tier cadence the history
    // lasted 35 ms instead of the scanner's 14 (68.6 Hz), and leaflets left +14 grey afterimages in the cavity (now +3).
    this.lastPersistence = historyFits
      ? persistenceOverTime(inp.settings.persistence, elapsed, acquiredIntervalS)
      : 0;
    const settings = {
      ...inp.settings,
      persistence: this.lastPersistence,
      ...(effectiveRefiner > 0
        ? { neuralRefiner: effectiveRefiner, neuralStyle: effectiveNeuralStyle }
        : {}),
    };
    const moved = this.prevBeam ? AtlasBackend.poseDistance(this.prevBeam, beam) : Infinity;
    this.stationaryFrames = moved < 0.03 ? this.stationaryFrames + 1 : 0;
    this.prevBeam = beam;
    const breathing = inp.patient.respiration === 'free-breathing';
    if (breathing) this.atlas.invalidate();
    const hints: RenderHints = {
      stationary: !breathing && this.stationaryFrames >= 6,
      budgetMs: this.frameBudgetMs,
      sceneAtPhase: (ph) => this.scene(ph),
    };
    const poseKey = `${probeKey(inp.probe)}#${patientModelKey(inp)}#${inp.modality}#${
      inp.hintViewId ?? ''}#${this.artifactKey}#${inp.anatomy ?? 'analytic'}#${inp.imageFormation ?? 'lattice'}#${
      inp.rendererBackend ?? ''}#${this.tier}#${this.assetVersion}`;
    const key = `${poseKey}#${analysisSettingsKey(inp.settings)}`;
    const beat = this.clock.current.beatIndex;
    if (key !== this.analysisKey) {
      const samePose = poseKey === this.analysisPoseKey && this.tutorAnalysis !== null;
      this.analysisKey = key;
      this.analysisPoseKey = poseKey;
      this.beatAnalyses = [];
      this.analysisBeat = beat;
      this.analysisFresh = true;
      this.analysisSettling = samePose;
      this.analysisCounter = 0;
    } else if (beat !== this.analysisBeat) {
      if (this.beatAnalyses.length) {
        const byScore = [...this.beatAnalyses].sort((a, b) => a.score - b.score);
        this.tutorAnalysis = byScore[byScore.length >> 1]!;
      }
      this.beatAnalyses = [];
      this.analysisBeat = beat;
      this.analysisSettling = false;
    }
    const rrS = this.clock.current.rrS;
    const framesPerBeat =
      Number.isFinite(rrS) && rrS > 0 && Number.isFinite(this.frameIntervalS) && this.frameIntervalS > 0
        ? rrS / this.frameIntervalS
        : 0;
    const stride = Math.max(1, Math.min(5, Math.floor(framesPerBeat / 4)));
    const willAnalyze = this.analysisCounter % stride === 0;
    this.analysisCounter++;
    const needSegments = (inp.needSegments ?? true) || willAnalyze;
    if (this.gpu?.contextLost) this.dropGpu();
    let onGpu = this.formDisplay(
      scene,
      beam,
      spec,
      phase,
      hints,
      settings,
      needSegments,
      refinerFromPref,
    );
    if (this.gpu?.contextLost) {
      this.dropGpu();
      onGpu = this.formDisplay(
        scene,
        beam,
        spec,
        phase,
        hints,
        settings,
        needSegments,
        refinerFromPref,
      );
    }
    this.displayOnGpu = onGpu;
    this.framePoseKey = polarFrameMatchKey(
      beam,
      spec,
      scene.physics,
      inp.anatomy ?? 'analytic',
      this.modelVersion,
    );
    // When GPU renderDisplay skips the second readPixels (non-analysis frames with segment overlay off),
    // reconstruct AHA segment codes from the already-read structure/tissue maps (~0.1 ms, bit-exact)
    // so every captured GPU cine frame carries a valid segment map when frozen or scrubbed.
    if (onGpu && !needSegments) {
      populateLvSegmentsFromStructure(this.frame, scene, beam, spec);
    }
    let colorVel: Float32Array | null = null;
    let colorVar: Float32Array | null = null;
    let colorPower: Float32Array | null = null;
    let colorTissue: Uint8Array | null = null;
    let colorTransCode: Uint8Array | null = null;
    if (inp.modality === 'color') {
      const tColor = performance.now();
      const colorCtx = buildColorStepCtx({
        frame: this.frame,
        scene,
        heart: scene.heart,
        flow: this.flow,
        tables: this.tables,
        beam,
        spec,
        phase,
        input: inp,
        modelVersion: this.modelVersion,
        timeS: this.timeS,
        frameIntervalS: this.frameIntervalS,
        seed: this.caseDef.seed,
      });
      const stepRes = stepLiveColorFrame(
        this.colorDriver,
        colorCtx,
        onGpu,
        this.gpu,
        () => this.dropGpu(),
        this.transCodeScratch,
      );
      this.dopplerOnGpu = stepRes.dopplerOnGpu;
      if (stepRes.dopplerOnGpu) this.gpu?.captureDopplerCine?.(this.frameId + 1);
      this.transCodeScratch = stepRes.transCodeScratch;
      colorVel = stepRes.colorVel;
      colorVar = stepRes.colorVar;
      colorPower = stepRes.colorPower;
      colorTissue = stepRes.colorTissue;
      colorTransCode = stepRes.colorTransCode;
      this.lastColorStepMs += performance.now() - tColor;
    } else {
      this.dopplerOnGpu = false;
    }
    if (willAnalyze) {
      const ta = performance.now();
      this.lastAnalysis = {
        ...analyzeView({
          heart: this.heart,
          // The view's reference pose is the patient's at rest, the thorax the presets are solved against; the breath
          // reaches the analysis through the frame, whose transmission carries the lung sliding over the window. Given
          // the frame's thorax, rebuilt every frame in free breathing, each analysis solved the reference poses again
          // (A4C 29 ms on average, suprasternal 30 ms; 0.37 and 0.30 ms now, as in expiration) and the reference moved
          // with the breath: past half an inspiration the apical window left the axis, and the A4C preset, held still,
          // scored 68-97 instead of 87-97, up to 4.8° and 1.2 cm off its own reference.
          thorax: this.thorax,
          control: inp.probe,
          beam,
          frame: this.frame,
          display: this.display,
          settings: inp.settings,
          // the hints name the 2D's own power control in PW, TDI and CW («Potencia 2D»)
          modality: inp.modality,
          heartPose: scene.heartPose,
          windowAttenuation: scene.physics.windowAttenuation,
          presetReference: this.presetReference(inp.probe),
          hintViewId: inp.hintViewId,
          heldAimViewId: this.heldAimViewId(inp.probe),
          // the shadow hint ends on the remedy the patient lacks (DLI when supine, expiration when breathing in)
          patient: inp.patient,
          // active frame scene for narrowed-sector illumination filtering (`litAtDefaultSector`, only used when sectorDeg < 80)
          scene,
        }),
        // the next frames carry this analysis too, possibly at other poses: the score is this pose's
        probe: { ...inp.probe },
      };
      this.timing.analysisMs = performance.now() - ta;
      this.beatAnalyses.push(this.lastAnalysis);
      if (this.analysisFresh || !this.tutorAnalysis) {
        this.tutorAnalysis = this.lastAnalysis;
        this.analysisFresh = false;
      } else if (this.analysisSettling && this.beatAnalyses.length >= 2) {
        const byScore = [...this.beatAnalyses].sort((a, b) => a.score - b.score);
        this.tutorAnalysis = byScore[byScore.length >> 1]!;
      }
    }
    const tCine = performance.now();
    this.shadowScratch = shadowMask(
      this.frame,
      inp.settings.frequencyMHz,
      inp.settings.harmonics,
      scene.physics.windowAttenuation,
      this.thorax.chestWall,
      this.shadowScratch,
    );
    this.cine.capture({
      formation: this.formation(),
      acquisition: {
        modality: inp.modality,
        probe: inp.probe,
        patient: inp.patient,
        windowDifficulty: inp.windowDifficulty ?? 'case',
        settings: inp.settings,
        color: inp.color,
        spectral: inp.spectral,
        cursorThetaRad: inp.cursorThetaRad,
        gateDepthCm: inp.gateDepthCm,
        ...(inp.anatomicalMmode ? { anatomicalMmode: { ...inp.anatomicalMmode } } : {}),
        ...(inp.neuralRealism !== undefined ? { neuralRealism: inp.neuralRealism } : {}),
        ...(inp.neuralStyle !== undefined ? { neuralStyle: inp.neuralStyle } : {}),
        modelVersion: this.modelVersion,
        tablesVersion: this.tablesVersion,
        phaseMarks: this.phaseMarks(),
        anatomy: 'analytic',
        stripAcquisitionId: isStripModality(inp.modality) ? this.strips.historyId : null,
        colorTimeS:
          inp.modality === 'color' && Number.isFinite(this.colorDriver.lastTimeS)
            ? this.colorDriver.lastTimeS
            : null,
        caseId: this.caseDef.id,
        sessionEpoch: this.sessionEpoch,
      },
      scene,
      tables: this.tables,
      flow: this.flow,
      gate: isStripModality(inp.modality)
        ? this.strips.gateInfo(beam, spec, phase, this.frame.structure, this.stripCtx())
        : null,
      spectrumColumn: this.strips.spectrumColumn,
      spectralRange: this.strips.velocityRange ?? spectralRange(inp.spectral),
      frameId: this.frameId + 1,
      rrS: this.clock.current.rrS,
      structure: this.frame.structure,
      segment: this.frame.segment,
      shadow: this.shadowScratch,
      display: this.display!,
      spec,
      phase,
      timeS: this.timeS,
      beatIndex: this.clock.current.beatIndex,
      colorVel,
      colorVar,
      colorPower,
      colorRealization: this.dopplerOnGpu ? this.colorDriver.version - 1 : undefined,
      colorTissue,
      colorTransCode,
      beam,
      analysis: this.lastAnalysis,
    });
    this.timing.cineMs = performance.now() - tCine;
    this.frameId++;
  }

  private formDisplay(
    scene: Scene,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    phase: number,
    hints: RenderHints,
    settings: AcquisitionSettings,
    needSegments: boolean,
    refinerFromPref = false,
  ): boolean {
    const frame = this.frame!;
    const display = this.display!;
    if (
      this.backend.renderDisplay?.(
        scene,
        beam,
        spec,
        phase,
        frame,
        hints,
        {
          settings, state: this.consoleState, needSegments, mirror: this.artifacts.mirror,
          needAmplitude: this.input.modality === 'm-mode' && this.input.anatomicalMmode?.enabled,
        },
        display,
      ) === true
    ) {
      this.timing.consoleMs = 0;
      return true;
    }
    // If WebGL2 context was lost mid-frame inside renderDisplay, bail out BEFORE falling through
    // to backend.render/applyConsole so renderFrame drops GPU and retries cleanly ONCE on CPU
    // without double-advancing frameIndex or committing stale amplitude into refinerHistory.
    if (this.gpu?.contextLost) return false;
    this.backend.render(scene, beam, spec, phase, frame, hints);
    if (this.gpu?.contextLost) return false;
    frame.amplitudeAvailable = true;
    const tc = performance.now();
    if (this.consoleState.gpuHistory || this.consoleState.gpuRefinerHistory) {
      this.gpu?.restoreCpuHistory(this.consoleState, spec);
      if (this.gpu?.contextLost) return false;
    }
    // If GPU formation fell back to CPU (e.g. AtlasRenderer cache mode or mid-frame context loss),
    // skip the implicit UI preference so CPU fallback never stalls at ~150 ms/frame.
    const cpuSettings =
      refinerFromPref && settings.neuralRefiner
        ? { ...settings, neuralRefiner: 0 }
        : settings;
    applyConsole(frame, cpuSettings, this.consoleState, display, this.artifacts);
    this.timing.consoleMs = performance.now() - tc;
    return false;
  }

  /**
   * Dev hook (`gpuContext` request): lose the port's context, or restore the one it lost, through WEBGL_lose_context, as
   * the browser does on a suspend or a GPU process restart. A context lost this way comes back only on 'restore'; left
   * lost, it exercises the recovery's retries on a new canvas.
   */
  private forceGpuContext(action: 'lose' | 'restore'): SimResponse {
    if (action === 'lose') {
      this.devLostContext = this.gpu?.loseContextExtension() ?? null;
      this.devLostContext?.loseContext();
      return { kind: 'gpuContext', ok: this.devLostContext !== null };
    }
    const ext = this.devLostContext;
    this.devLostContext = null;
    ext?.restoreContext();
    return { kind: 'gpuContext', ok: ext !== null };
  }

  /** Cardiac phase landmarks as fractions of RR (for phase checks in the technique engine). */
  phaseMarks(): PhaseMarks {
    return computePhaseMarks(this.tables);
  }

  /** LV length at end-diastole (cm), the reference for Simpson foreshortening checks. */
  lvLengthCm(): number {
    return this.heart.lv.lengthCm;
  }

  /** Answer an on-demand request (kept async for worker protocol compatibility). */
  async requestForDisplay(req: SimRequest): Promise<SimResponse | null> {
    return this.request(req);
  }

  /** The active window's session-held preset reference, when it matches the patient state. */
  private presetReference(probe: ProbeControl): { viewId: string; control: ProbeControl } | undefined {
    if (windowFromSkin(probe.u, probe.v) !== 'apical') return undefined;
    const p = this.presetReferences.get('rv-focused');
    return p && p.patientKey === this.patientKey
      ? { viewId: 'rv-focused', control: p.control }
      : undefined;
  }

  /** The view whose measurement aim the probe holds, as the app set it (`measurementAims`). */
  private heldAimViewId(probe: ProbeControl): string | undefined {
    for (const [viewId, aim] of this.measurementAims)
      if (aim.patientKey === this.patientKey && sameCineProbePosition(probe, aim.control, true)) return viewId;
    return undefined;
  }

  /** Answer an on-demand request (auto-trace, canonical control, or the model at a point of the image). */
  request(req: SimRequest): SimResponse | null {
    if (req.kind === 'gpuContext') return this.forceGpuContext(req.action);
    const res = this.route(req);
    if (
      req.kind === 'canonicalControl' &&
      (req.focus === 'la' || req.focus === 'ra' || req.focus === 'mr') &&
      res?.kind === 'canonicalControl'
    ) {
      this.measurementAims.set(req.viewId, { control: res.control, patientKey: this.patientKey });
    }
    // Measurement-focused planes («la», «ra», «mr») are not the view's own preset reference.
    if (req.kind === 'canonicalControl' && res?.kind === 'canonicalControl') {
      if (req.viewId === 'rv-focused' && req.focus !== 'ra') {
        this.presetReferences.set(req.viewId, {
          control: res.control,
          patientKey: this.patientKey,
        });
      }
    }
    return res;
  }

  private route(req: SimRequest): SimResponse | null {
    return routeSimRequest(req, {
      flow: this.flow,
      input: this.input,
      displayedFrame: this.displayedFrame,
      display: this.display,
      frame: this.frame,
      heart: this.heart,
      thorax: this.thorax,
      tables: this.tables,
      experimental: this.experimental,
      mirrorLevel: this.artifactLevels.mirror,
      cine: this.cine,
      strips: this.strips,
      prepareFrozenColor: frame => this.prepareFrozenColor(frame),
      phaseMarks: () => this.phaseMarks(),
      sceneAt: phase => this.scene(phase),
      getExplainTracer: () => {
        this.explainTracer ??= new ProceduralSliceRenderer();
        return this.explainTracer;
      },
    });
  }

  private prepareFrozenColor(frame: CineFrame): void {
    ensureFrozenColorField(frame, frame === this.cine.newest, this.dopplerOnGpu, this.gpu, this.colorDriver, this.caseDef.seed);
  }

  private frozenOutput(): SimOutput | null {
    const cf = this.cine.select(this.input.cineOffset);
    if (!cf) return null;
    // frozen, neither the clock, the ECG nor the sweep moves: the composite changes only with the frame selected, the
    // input (cine offset, presentation, display size, maps asked for…), the strip history it overlays (frozen, a strip
    // restart waits for the live image: `restartStrips`) or the port's state in the HUD (lost, each attempt, back)
    const key = `${cf.frameId}|${this.inputVersion}|${this.strips.historyId}|${this.gpuLive}`;
    if (key === this.frozenShown) return null;
    // Materialize the displayed colour only when the frame is reviewed.
    this.prepareFrozenColor(cf);
    const out = this.composite(cf.beam, cf.spec, true, cf);
    this.frozenShown = out ? key : '';
    return out;
  }

  /** How the frames are formed now: what a live output says, and what each frame keeps in the cine to say frozen. */
  private formation(): FrameFormation {
    const inp = this.input;
    const t = this.timing;
    return {
      gpu: this.gpuReason,
      tier: this.tier,
      backend: this.backend.id,
      backendStats: this.backend.stats(),
      console: this.displayOnGpu ? 'gpu' : 'cpu',
      dopplerPipe: inp.modality === 'color' ? (this.dopplerOnGpu ? 'gpu-deferred' : 'cpu') : 'off',
      anatomy: this.experimental.anatomyStatus(),
      imagen: this.experimental.imageFormationStatus(inp.imageFormation),
      renderFrameMs: t.renderFrameMs,
      consoleMs: t.consoleMs,
      analysisMs: t.analysisMs,
      cineMs: t.cineMs,
      persistence: this.lastPersistence,
      acquisitionFps: this.lastAcquisitionFps || this.acquisitionFps(),
      cadenceHz: 1 / this.frameIntervalS,
      colorFps: this.colorFps,
    };
  }

  private composite(
    beam: BeamFrame,
    spec: PolarFrameSpec,
    frozen: boolean,
    cf?: CineFrame,
  ): SimOutput | null {
    const form = frozen && cf ? cf.formation : this.formation();
    const res = this.compositor.composite({
      input: this.input,
      beam,
      spec,
      frozen,
      cf,
      display: this.display,
      frame: this.frame,
      displayOnGpu: this.displayOnGpu,
      dopplerOnGpu: this.dopplerOnGpu,
      gpu: this.gpu,
      onGpuContextLost: () => this.dropGpu(),
      // a frozen frame is described as it was formed, a live one by the pipeline forming it; the port's state goes apart
      // in both, since a frame cannot keep it: it moves on after the capture (an attempt, the return)
      formation: form,
      gpuLive: this.gpuLive,
      colorCurrent: this.colorDriver.current,
      colorVersion: this.colorDriver.version,
      colorFps: form.colorFps,
      strips: this.strips,
      stripCtx: () => this.stripCtx(),
      lastAnalysis: this.lastAnalysis,
      tutorAnalysis: this.tutorAnalysis,
      clockCurrent: this.clock.current,
      timeS: this.timeS,
      frameId: this.frameId,
      frameIntervalS: 1 / form.cadenceHz,
      acquisitionFps: form.acquisitionFps,
      ecgRing: this.ecgRing,
      cine: this.cine,
      timing: this.timing,
    });
    if (!res) return null;
    this.lastOutputBeam = beam;
    this.lastSector = res.sector;
    this.lastStrip = res.strip;
    this.displayedFrame = res.displayedFrame;
    return res.output;
  }

  // ---- accessors for tests / devtools ----
  get models(): { heart: HeartModel; thorax: ThoraxModel; tables: BeatTables } {
    return { heart: this.heart, thorax: this.thorax, tables: this.tables };
  }
  get mmodeStrip(): StripEngine['mmodeStrip'] {
    return this.strips.mmodeStrip;
  }
  get lastView(): ViewAnalysis | null {
    return this.lastAnalysis;
  }
  /** The analysis the tutor shows (`tutorAnalysis`). */
  get tutorView(): ViewAnalysis | null {
    return this.tutorAnalysis;
  }
  get lastBeam(): BeamFrame | null {
    return this.lastOutputBeam;
  }
  get lastFrame(): PolarFrame | null {
    return this.frame;
  }
  get lastColorField(): { field: ColorField | null; version: number } {
    return { field: this.colorDriver.current, version: this.colorDriver.version };
  }
  get currentPhase(): number {
    return this.clock.current.phase;
  }
  get lastSectorMapping(): (SectorMapping & { x: number; y: number }) | null {
    return this.lastSector;
  }
  get lastStripInfo(): StripInfo | null {
    return this.lastStrip;
  }
  get spectralStrip(): StripEngine['spectralStrip'] {
    return this.strips.spectralStrip;
  }
  get refinerHistoryStatus(): { valid: number; epoch: number; gpu: boolean } {
    const h = this.consoleState.refinerHistory;
    return {
      valid: h?.valid ?? 0,
      epoch: h?.epoch ?? 0,
      gpu: Boolean(this.consoleState.gpuRefinerHistory),
    };
  }
  heartPoseNow(): HeartPose {
    return computeHeartPose(
      this.heart,
      cycleStateAt(this.tables, this.clock.current.phase, this.flow.flowPeaks),
      this.clock.current.beatIndex,
    );
  }
}

/** Options of a simulator core: how it builds its GPU port and reads wall-clock time. */
export interface SimulatorCoreOptions {
  /** Builds the GPU port, at start and after a lost context; `createWebgl2Renderer` by default (tests simulate a GL). */
  createGpu?: GpuFactory;
  /** Wall clock (ms) the GPU recovery spaces its attempts by; `performance.now` by default. */
  now?: () => number;
}
